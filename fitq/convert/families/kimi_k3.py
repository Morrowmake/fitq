# SPDX-License-Identifier: Apache-2.0
"""Standalone Kimi K3 / K3.1 Pro streaming decoder."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from fitq.convert.families import (
    FamilyAdapter, RMSNormFP32, _route_sigmoid_group, apply_checkpoint_transforms,
    dispatch_grouped_experts, register_family, topk_lowest,
)
from fitq.convert.families._common import ThreadLocalSlot


def _situ(tc, gu):
    gate, up = gu.float().chunk(2, dim=-1)
    beta, linear_beta = tc.activation_situ_beta, tc.activation_situ_linear_beta
    if linear_beta is not None:
        up = linear_beta * (up / linear_beta).tanh()
    return (beta * (gate / beta).tanh() * gate.sigmoid() * up).to(gu.dtype)


class KimiMLP(nn.Module):
    def __init__(self, tc, width):
        super().__init__()
        self.tc = tc
        self.gate_proj = nn.Linear(tc.hidden_size, width, bias=False)
        self.up_proj = nn.Linear(tc.hidden_size, width, bias=False)
        self.down_proj = nn.Linear(width, tc.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(_situ(self.tc, torch.cat((self.gate_proj(x), self.up_proj(x)), dim=-1)))


class KimiGate(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.top_k = tc.num_experts_per_token
        self.n_group = tc.num_expert_group
        self.topk_group = tc.topk_group
        self.norm_topk_prob = tc.moe_renormalize and self.top_k > 1
        self.routed_scaling_factor = tc.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(tc.num_experts, tc.hidden_size))
        self.e_score_correction_bias = nn.Parameter(torch.empty(tc.num_experts))

    forward = _route_sigmoid_group


class KimiExperts(nn.Module):
    # --clean-dead: h = beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb) or u)
    dead_neuron_gate_rules = ("up", "gate")

    def __init__(self, tc):
        super().__init__()
        self.tc = tc
        self.num_experts = tc.num_experts
        d, i = tc.routed_expert_hidden_size, tc.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(tc.num_experts, 2 * i, d))
        self.down_proj = nn.Parameter(torch.empty(tc.num_experts, d, i))

    def _apply_gate(self, gu):
        return _situ(self.tc, gu)

    def forward(self, x, indices, weights):
        return dispatch_grouped_experts(self, x, indices, weights, accum_dtype=torch.float32)


class KimiMoE(nn.Module):
    def __init__(self, tc):
        super().__init__()
        d, latent = tc.hidden_size, tc.routed_expert_hidden_size
        self.gate = KimiGate(tc)
        self.shared_experts = KimiMLP(tc, tc.num_shared_experts * tc.moe_intermediate_size)
        self.routed_expert_down_proj = nn.Linear(d, latent, bias=False)
        self.experts = KimiExperts(tc)
        self.routed_expert_norm = RMSNormFP32(latent, tc.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(latent, d, bias=False)

    def forward(self, x):
        _, weights, indices = self.gate(x)
        latent = self.routed_expert_down_proj(x).flatten(0, 1)
        y = self.experts(latent, indices, weights)
        y = self.routed_expert_up_proj(self.routed_expert_norm(y))
        return self.shared_experts(x) + y.reshape_as(x)


def _kda_chunk(state, q, k, v, decay, beta):
    """Decay the key axis before the delta update. State is [batch, heads, key, value]."""
    outputs = []
    for t in range(q.shape[1]):
        state = state * decay[:, t, :, :, None]
        kt = k[:, t].unsqueeze(-2)
        error = v[:, t] - (kt @ state).squeeze(-2)
        state = state + kt.transpose(-1, -2) * (beta[:, t, :, None] * error).unsqueeze(-2)
        outputs.append((q[:, t].unsqueeze(-2) @ state).squeeze(-2))
    return state, torch.stack(outputs, dim=1)


class KimiDeltaAttention(nn.Module):
    def __init__(self, tc):
        super().__init__()
        cfg = tc.linear_attn_config
        self.heads, self.dim = cfg["num_heads"], cfg["head_dim"]
        self.lower_bound = cfg["gate_lower_bound"]
        d, width = tc.hidden_size, self.heads * self.dim
        kernel = cfg["short_conv_kernel_size"]
        for name in "qkv":
            setattr(self, name + "_proj", nn.Linear(d, width, bias=False))
            setattr(self, name + "_conv1d", nn.Conv1d(width, width, kernel, groups=width, bias=False))
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.dt_bias = nn.Parameter(torch.empty(width))
        self.f_a_proj = nn.Linear(d, self.dim, bias=False)
        self.f_b_proj = nn.Linear(self.dim, width, bias=False)
        self.b_proj = nn.Linear(d, self.heads, bias=False)
        self.g_proj = nn.Linear(d, width, bias=False)
        self.o_norm = RMSNormFP32(self.dim, tc.rms_norm_eps)
        self.o_proj = nn.Linear(width, d, bias=False)

    def forward(self, x):
        def project(name):
            u = getattr(self, name + "_proj")(x).transpose(1, 2)
            conv = getattr(self, name + "_conv1d")
            u = conv(F.pad(u.float(), (conv.kernel_size[0] - 1, 0)))
            return F.silu(u).to(x.dtype).transpose(1, 2).unflatten(-1, (self.heads, self.dim)).float()

        def normalize(u):
            return u * (u.square().sum(-1, keepdim=True) + 1e-6).rsqrt()

        q = normalize(project("q")) * self.dim ** -0.5
        k, v = normalize(project("k")), project("v")
        f = (self.f_b_proj(self.f_a_proj(x)).float() + self.dt_bias).reshape_as(q)
        decay = (self.lower_bound * (self.A_log.exp()[:, None] * f).sigmoid()).exp()
        beta = self.b_proj(x).float().sigmoid()
        state = q.new_zeros(x.shape[0], self.heads, self.dim, self.dim)
        outputs = []
        # Checkpoint only the recurrence so projection hooks run exactly once during calibration.
        for parts in zip(*(u.split(32, dim=1) for u in (q, k, v, decay, beta))):
            if torch.is_grad_enabled() and x.shape[1] > 32:
                from torch.utils.checkpoint import checkpoint
                state, y = checkpoint(_kda_chunk, state, *parts, use_reentrant=False, preserve_rng_state=False)
            else:
                state, y = _kda_chunk(state, *parts)
            outputs.append(y)
        y = self.o_norm(torch.cat(outputs, dim=1).to(x.dtype).float()).flatten(-2)
        return self.o_proj((y * self.g_proj(x).float().sigmoid()).to(x.dtype))


class KimiIndexer(nn.Module):
    """K3.1 Pro uses a single normalized key per token and no index RoPE."""

    def __init__(self, tc):
        super().__init__()
        cfg = tc.dsa_config
        self.heads, self.dim = cfg["index_num_heads"], cfg["index_head_dim"]
        self.topk = cfg["index_topk"]
        self.wq_b = nn.Linear(tc.q_lora_rank, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(tc.hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=tc.rms_norm_eps)
        self.weights_proj = nn.Linear(tc.hidden_size, self.heads, bias=False)

    @torch.no_grad()
    def forward(self, x, latent):
        q = self.wq_b(latent).unflatten(-1, (self.heads, self.dim))
        return q.float(), self.k_norm(self.wk(x)).float(), self.weights_proj(x).float()

    def mask(self, projections, start, end):
        q, k, weights = projections
        scores = torch.einsum("bqhd,bkd->bqhk", q[:, start:end], k[:, :end])
        scores = torch.einsum("bqhk,bqh->bqk", scores.relu(), weights[:, start:end])
        causal = torch.ones((end - start, end), dtype=torch.bool, device=q.device).tril(start)
        _, ids = topk_lowest(scores.masked_fill(~causal, -torch.inf), min(end, self.topk))
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, True)
        return (causal & selected).unsqueeze(1)


class KimiMLA(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.tc = tc
        d, h = tc.hidden_size, tc.num_attention_heads
        sparse = getattr(tc, "dsa_config", None) is not None
        # K3 uses the original MLA module's default epsilon. K3.1 uses the text config.
        eps = tc.rms_norm_eps if sparse else 1e-6
        self.q_a_proj = nn.Linear(d, tc.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNormFP32(tc.q_lora_rank, eps)
        self.q_b_proj = nn.Linear(tc.q_lora_rank, h * (tc.qk_nope_head_dim + tc.qk_rope_head_dim), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(d, tc.kv_lora_rank + tc.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = RMSNormFP32(tc.kv_lora_rank, eps)
        self.kv_b_proj = nn.Linear(tc.kv_lora_rank, h * (tc.qk_nope_head_dim + tc.v_head_dim), bias=False)
        self.g_proj = nn.Linear(d, h * tc.v_head_dim, bias=False)
        self.o_proj = nn.Linear(h * tc.v_head_dim, d, bias=False)
        self.indexer = KimiIndexer(tc) if sparse else None

    def forward(self, x):
        tc, n = self.tc, x.shape[1]
        latent = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(latent).unflatten(-1, (tc.num_attention_heads, -1)).transpose(1, 2)
        kv, tail = self.kv_a_proj_with_mqa(x).split([tc.kv_lora_rank, tc.qk_rope_head_dim], dim=-1)
        kv = self.kv_b_proj(self.kv_a_layernorm(kv)).unflatten(-1, (tc.num_attention_heads, -1))
        k, v = kv.transpose(1, 2).split([tc.qk_nope_head_dim, tc.v_head_dim], dim=-1)
        k = torch.cat((k, tail[:, None].expand(-1, tc.num_attention_heads, -1, -1)), dim=-1)
        if self.indexer is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            projections = self.indexer(x, latent)
            chunks = []
            for start in range(0, n, 128):
                end = min(start + 128, n)
                mask = self.indexer.mask(projections, start, end)
                chunks.append(F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, :end], v[:, :, :end], attn_mask=mask,
                ))
            y = torch.cat(chunks, dim=2)
        return self.o_proj(y.transpose(1, 2).flatten(2) * self.g_proj(x).sigmoid())


class KimiResidualScore(nn.Module):
    """An exact score vector, including the unused self-attention score of layer zero."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, dim))

    def forward(self, keys):
        return (keys * self.weight.float()).sum(-1)


def _mix(h, blocks, norm, proj):
    values = torch.cat((blocks, h.unsqueeze(-2)), dim=-2).float()
    keys = norm(values)
    logits = proj(keys)
    return (values * logits.softmax(-1).unsqueeze(-1)).sum(-2).to(h.dtype)


class KimiBlock(nn.Module):
    def __init__(self, tc, layer):
        super().__init__()
        d = tc.hidden_size
        self.boundary = layer % tc.attn_res_block_size == 0
        self.self_attention_res_norm = RMSNormFP32(d, tc.rms_norm_eps)
        self.self_attention_res_proj = KimiResidualScore(d)
        self.mlp_res_norm = RMSNormFP32(d, tc.rms_norm_eps)
        self.mlp_res_proj = KimiResidualScore(d)
        self.input_layernorm = RMSNormFP32(d, tc.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFP32(d, tc.rms_norm_eps)
        self.self_attn = (KimiDeltaAttention(tc) if layer + 1 in tc.linear_attn_config["kda_layers"]
                          else KimiMLA(tc))
        if layer < tc.first_k_dense_replace:
            self.mlp = KimiMLP(tc, tc.intermediate_size)
        else:
            self.block_sparse_moe = KimiMoE(tc)

    def forward(self, h, blocks):
        # Read the current partial sum before sealing it at a block boundary.
        x = _mix(h, blocks, self.self_attention_res_norm, self.self_attention_res_proj) if blocks.size(-2) else h
        y = self.self_attn(self.input_layernorm(x))
        if self.boundary:
            blocks = torch.cat((blocks, h.unsqueeze(-2)), dim=-2)
            h = y
        else:
            h = h + y
        x = self.post_attention_layernorm(_mix(h, blocks, self.mlp_res_norm, self.mlp_res_proj))
        return h + (self.mlp(x) if hasattr(self, "mlp") else self.block_sparse_moe(x)), blocks


@register_family("kimi_k3")
class KimiArch(FamilyAdapter):
    """Slot zero holds the active sum. Subsequent slots hold sealed block inputs."""

    CODE_PATH = "kimi_k3"

    def _load_config(self):
        cfg = self.config_json()
        return cfg, cfg["model_type"], SimpleNamespace(**cfg["text_config"])

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = KimiBlock, RMSNormFP32, None

    def _configure_text_config(self):
        tc = self.tc
        cfg = tc.linear_attn_config
        if not (tc.mla_use_nope and tc.mla_use_output_gate and cfg["use_full_rank_gate"]
                and cfg["gate_lower_bound"] < 0 and tc.attn_res_block_size > 0):
            raise ValueError("expected gated NoPE MLA, lower-bounded full-rank KDA and block attention residuals")
        if not (tc.hidden_act == "situ" and tc.moe_router_activation_func == "sigmoid" and tc.moe_layer_freq == 1
                and tc.topk_method == "noaux_tc" and tc.latent_moe_use_norm):
            raise ValueError("expected sigmoid noaux_tc routing with normalized latent SiTU experts")
        if sorted(cfg["kda_layers"] + cfg["full_attn_layers"]) != list(range(1, tc.num_hidden_layers + 1)):
            raise ValueError("KDA and MLA must partition the one-based layer indices")
        dsa = getattr(tc, "dsa_config", None)
        if (dsa is not None) != (self.model_type == "kimi_k31"):
            raise ValueError("dsa_config is required only for K3.1 Pro")
        if dsa is not None and not (
            dsa["dsa_layers"] == cfg["full_attn_layers"] and dsa["index_rope_dim"] == 0
            and dsa["index_k_norm_type"] == "layernorm" and dsa["index_topk_freq"] == 1 and dsa["index_topk"] > 0
        ):
            raise ValueError("expected a NoPE LayerNorm indexer on every K3.1 Pro MLA layer")
        tc.layer_types = ["linear_attention" if i in cfg["kda_layers"] else "full_attention"
                          for i in range(1, tc.num_hidden_layers + 1)]

    def _init_carry(self):
        self.block = self.tc.attn_res_block_size
        self.W = (1 + len(range(0, self.n_layers, self.block))) * self.D
        self._sidecar = ThreadLocalSlot()

    def _load_ends(self):
        super()._load_ends()
        self.output_attn_res_norm = RMSNormFP32(self.D, self.tc.rms_norm_eps)
        self.output_attn_res_proj = KimiResidualScore(self.D)
        for name in ("output_attn_res_proj", "output_attn_res_norm"):
            mod = getattr(self, name)
            mod.load_state_dict({"weight": self.ck.get(self.st.prefix + name + ".weight")})
            mod.requires_grad_(False).to(self.dev, self.dtype)

    def new_layer(self, l):
        return KimiBlock(self.tc, l)

    def read_layer(self, l, pool=None, *, skip_routed_experts=False, skip_names=None):
        raw = super().read_layer(l, pool, skip_routed_experts=skip_routed_experts, skip_names=skip_names)
        name = "self_attn.A_log"
        if name in raw and raw[name].shape == (128,) and self.tc.linear_attn_config["num_heads"] == 96:
            # Native checkpoints pad this FP32 vector up to the head dimension.
            if raw[name].dtype != torch.float32 or raw[name][96:].view(torch.uint8).any():
                raise ValueError(f"layer {l}: invalid A_log padding")
            raw[name] = raw[name][:96]
        return apply_checkpoint_transforms(raw, self.st, l)

    def moe_block(self, layer):
        # H_out must sample the routed result before latent normalization and up-projection.
        return self.experts(layer)

    def history_refs(self, a):
        return {"h": [a], "blocks": list(range(0, a, self.block))}

    def history_pack(self, a, hist):
        refs = self.history_refs(a)
        x = torch.cat([hist[i].to(self.dev) for i in refs["h"] + refs["blocks"]], dim=-1)
        return F.pad(x, (0, self.W - x.shape[-1]))

    def history_out(self, x):
        return x[..., :self.D]

    # -- write-once sidecar carry (fitq.convert.runtime.sidecar) -------------------------------------------------------
    def sidecar_stream_width(self, seq_len: int) -> int:
        """Narrow ping-pong stream width: only the active partial sum ``h`` (``1 * D``)."""
        return self.D

    def sidecar_embed(self, ids: torch.Tensor, seq_len: int) -> torch.Tensor:
        return super().embed(ids)

    def sidecar_plan(self, seq_len: int) -> list:
        """Write-once sidecar plan for sealed AttnRes block summaries ``block_{b:03d}``."""
        from fitq.convert.runtime.sidecar import SidecarSlot

        slots = []
        for b, l in enumerate(range(0, self.n_layers, self.block)):
            readers = tuple(range(l + 1, self.n_layers + 1))
            slots.append(
                SidecarSlot(
                    name=f"block_{b:03d}",
                    width=self.D,
                    produced_at=l,
                    read_at=readers,
                    last_read_at=self.n_layers,
                    kind="block",
                    index=b,
                )
            )
        return slots

    def bind_sidecar(
        self,
        in_tensors: dict[str, torch.Tensor] | None,
        out_box: dict[str, torch.Tensor] | None,
        seq_len: int,
        *,
        valid_mask: torch.Tensor | None = None,
    ):
        slot = getattr(self, "_sidecar", None)
        if slot is None:
            slot = self._sidecar = ThreadLocalSlot()
        return slot.bind({"in": in_tensors or {}, "out": out_box, "valid_mask": valid_mask})

    def embed(self, ids):
        return F.pad(super().embed(ids), (0, self.W - self.D))

    def run_layer(self, layer, l, x, ids=None, app=None):
        sc_slot = getattr(self, "_sidecar", None)
        sc_ctx = sc_slot.get() if sc_slot is not None else None
        if sc_ctx is not None:
            h = x.to(self.dev)
            if h.shape[-1] != self.D:
                raise ValueError(f"kimi_k3 sidecar: expected narrow width {self.D}, got {h.shape[-1]}")
            sc_in, sc_out = sc_ctx["in"], sc_ctx["out"]
            count = len(range(0, l, self.block))
            blocks = (
                torch.stack([sc_in[f"block_{b:03d}"] for b in range(count)], dim=-2)
                if count
                else h.new_zeros(*h.shape[:-1], 0, self.D)
            )
            if sc_out is not None and l % self.block == 0:
                sc_out[f"block_{l // self.block:03d}"] = h
            y, _ = layer(h, blocks)
            return y
        streams = x.to(self.dev).unflatten(-1, (-1, self.D))
        count = len(range(0, l, self.block))
        h, blocks = layer(streams[..., 0, :], streams[..., 1:count + 1, :])
        used = torch.cat((h, blocks.flatten(-2)), dim=-1)
        return F.pad(used, (0, self.W - used.shape[-1]))

    def final(self, x):
        sc_slot = getattr(self, "_sidecar", None)
        sc_ctx = sc_slot.get() if sc_slot is not None else None
        if sc_ctx is not None:
            h = x.to(self.dev)
            if h.shape[-1] != self.D:
                raise ValueError(f"kimi_k3 sidecar final: expected narrow width {self.D}, got {h.shape[-1]}")
            sc_in = sc_ctx["in"]
            count = len(range(0, self.n_layers, self.block))
            blocks = (
                torch.stack([sc_in[f"block_{b:03d}"] for b in range(count)], dim=-2)
                if count
                else h.new_zeros(*h.shape[:-1], 0, self.D)
            )
            return self.norm(_mix(h, blocks, self.output_attn_res_norm, self.output_attn_res_proj))
        streams = x.to(self.dev).unflatten(-1, (-1, self.D))
        return self.norm(_mix(streams[..., 0, :], streams[..., 1:, :],
                              self.output_attn_res_norm, self.output_attn_res_proj))

    def logits(self, h, W):
        return F.linear(h.float(), W.float())

    fp32_eval_logits = logits
