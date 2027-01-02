# SPDX-License-Identifier: Apache-2.0
"""Ling 3.2 / 3.3 Flash text calibration (KDA, MLA with optional CSA sparse indexer, optional bundled draft layer)."""
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from ._common import RMSNormFP32
from .decoder import DecoderArch
from .registry import ROUTER_FUNCTIONS, register_family


def _layer_types(c):
    """Resolve per-layer attention types ('kda' or 'mla') for scalar or list layer_group_size."""
    lgs = c.layer_group_size
    n = int(c.num_hidden_layers)
    if isinstance(lgs, (list, tuple)):
        if len(lgs) != n or any(isinstance(k, bool) or k not in (0, 1) for k in lgs):
            raise ValueError(
                f"layer_group_size list must have {n} entries of 0 (MLA) or 1 (KDA), got len={len(lgs)}"
            )
        return ["kda" if k == 1 else "mla" for k in lgs]
    if isinstance(lgs, bool) or not isinstance(lgs, int) or lgs <= 0:
        raise ValueError(f"layer_group_size must be a positive int or list of 0/1, got {lgs!r}")
    return ["mla" if ((i + 1) % lgs == 0 or (i + 1) == n) else "kda" for i in range(n)]


def _swiglu_limit(limits, index):
    if limits is None or not 0 <= index < len(limits):
        return 0
    return limits[index] or 0


_DELTA_CKPT_CHUNK = 64


def _delta_chunk(state, q_c, k_c, v_c, d_c, b_c):
    rows = []
    for qt, kt, vt, dt, bt in zip(*(t.unbind(1) for t in (q_c, k_c, v_c, d_c, b_c))):
        state = state * dt.unsqueeze(-1)
        error = vt - (kt.unsqueeze(-2) @ state).squeeze(-2)
        state = state + kt.unsqueeze(-1) * (bt.unsqueeze(-1) * error).unsqueeze(-2)
        rows.append((qt.unsqueeze(-2) @ state).squeeze(-2))
    return torch.stack(rows, 1), state


def _delta(q, k, v, decay, beta):
    """Differentiable KDA recurrence. State axes are key channel, value channel."""
    state = q.new_zeros((q.size(0), q.size(2), q.size(3), v.size(-1)))
    seq_len = q.size(1)
    if torch.is_grad_enabled() and seq_len > _DELTA_CKPT_CHUNK and any(
        t.requires_grad for t in (q, k, v, decay, beta)
    ):
        from torch.utils.checkpoint import checkpoint

        chunks = []
        for start in range(0, seq_len, _DELTA_CKPT_CHUNK):
            end = min(start + _DELTA_CKPT_CHUNK, seq_len)
            out_c, state = checkpoint(
                _delta_chunk,
                state,
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                decay[:, start:end],
                beta[:, start:end],
                use_reentrant=False,
                preserve_rng_state=False,
            )
            chunks.append(out_c)
        out = torch.cat(chunks, 1)
    else:
        out, _ = _delta_chunk(state, q, k, v, decay, beta)
    return out * q.size(-1) ** -0.5


class KDA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        width = c.num_attention_heads * c.head_dim
        kernel = c.short_conv_kernel_size
        for name in 'qkv':
            setattr(self, name + '_proj', nn.Linear(c.hidden_size, width, bias=False))
            conv = nn.Conv1d(width, width, kernel, groups=width, padding=kernel - 1, bias=False)
            setattr(self, name + '_conv1d', conv)
        self.f_proj = nn.Linear(c.hidden_size, width, bias=False)
        self.b_proj = nn.Linear(c.hidden_size, c.num_attention_heads, bias=False)
        self.A_log = nn.Parameter(torch.empty(c.num_attention_heads))
        self.dt_bias = nn.Parameter(torch.empty(width))
        self.g_proj = nn.Linear(c.hidden_size, width, bias=False)
        self.o_norm = RMSNormFP32(c.head_dim, eps=c.rms_norm_eps)
        self.o_proj = nn.Linear(width, c.hidden_size, bias=False)

    def forward(self, x):
        c = self.c
        shape = (*x.shape[:2], c.num_attention_heads, c.head_dim)

        def project(name):
            y = getattr(self, name + '_proj')(x)
            z = getattr(self, name + '_conv1d')(y.transpose(1, 2))
            return F.silu(z[..., :x.size(1)].transpose(1, 2)).reshape(shape).float()

        q, k, v = map(project, 'qkv')
        q, k = (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k))
        raw = (self.f_proj(x).float() + self.dt_bias.float()).reshape(shape)
        decay = (c.kda_lower_bound * (raw * self.A_log.float().exp()[:, None]).sigmoid()).exp()
        beta = self.b_proj(x).float().sigmoid()
        y = self.o_norm(_delta(q, k, v, decay, beta))
        return self.o_proj((y.flatten(2) * self.g_proj(x).float().sigmoid()).to(x.dtype))


def _rope_cos_sin(seq_len, dim, theta, device):
    # Text positions are identical on all three M-RoPE axes.
    freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.int64).float() / dim))
    angle = torch.arange(seq_len, device=device, dtype=torch.float32)[:, None] * freq
    return angle.cos(), angle.sin()


def _rotate(x, cos, sin, *, interleave=True):
    if interleave:
        a, b = x[..., ::2].float(), x[..., 1::2].float()
        return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(x.dtype)
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(x.dtype)


class BailingCSAIndexer(nn.Module):
    """Compressed Sparse Attention block-pooling indexer (top-k counts tokens, not blocks)."""

    def __init__(self, c):
        super().__init__()
        self.ratio = int(c.index_compress_ratio)
        self.budget = int(c.index_topk) // self.ratio
        self.heads = int(c.index_n_heads)
        self.dim = int(c.index_head_dim)
        self.rotary_dim = int(c.qk_rope_head_dim)
        self.interleave = bool(getattr(c, "indexer_rope_interleave", True))
        self.wq_b = nn.Linear(c.q_lora_rank or c.hidden_size, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(c.hidden_size, self.dim, bias=False)
        self.weights_proj = nn.Linear(c.hidden_size, self.heads, bias=False)
        k_norm_type = getattr(c, "index_k_norm_type", "LayerNorm")
        eps = getattr(c, "index_k_norm_eps", None) or c.rms_norm_eps
        if k_norm_type == "LayerNorm":
            self.k_norm = nn.LayerNorm(self.dim, eps=eps)
        elif k_norm_type == "RMSNorm":
            self.k_norm = RMSNormFP32(self.dim, eps=eps)
        else:
            raise ValueError(f"Unsupported index_k_norm_type {k_norm_type!r}")
        self.wk_gate = None
        if getattr(c, "index_weighted_pooling", False):
            self.wk_gate = nn.Linear(c.hidden_size, self.dim, bias=False)
            self.wk_gate_ape = nn.Parameter(torch.zeros(self.ratio, self.dim))

    def _rotate_leading(self, x, cos, sin):
        # Indexer applies RoPE to the leading rotary_dim channels, unlike main MLA.
        rot, rest = x[..., :self.rotary_dim], x[..., self.rotary_dim:]
        return torch.cat((_rotate(rot, cos, sin, interleave=self.interleave), rest), dim=-1)

    @torch.no_grad()
    def project_q(self, q_lora):
        return self.wq_b(q_lora)

    @torch.no_grad()
    def project_kw(self, x):
        raw_k = self.wk(x)
        raw_gate = self.wk_gate(x) if self.wk_gate is not None else None
        weights = self.weights_proj(x)
        return raw_k, raw_gate, weights

    @torch.no_grad()
    def select(self, q_raw, raw_k, raw_gate, weights_raw, cos, sin):
        """Return [B, S, S] boolean mask when S >= (budget + 1) * ratio, else None (dense causal)."""
        batch, length = raw_k.shape[:2]
        r = self.ratio
        count = length // r
        if count <= self.budget:
            return None
        stop = count * r
        dev = raw_k.device

        blocks_k = raw_k[:, :stop].view(batch, count, r, self.dim)
        if self.wk_gate is None:
            pooled = blocks_k.float().mean(dim=2)
        else:
            logits = raw_gate[:, :stop].view(batch, count, r, self.dim).float() + self.wk_gate_ape.float()
            pooled = (blocks_k.float() * logits.softmax(dim=2)).sum(dim=2)
        keys = self.k_norm(pooled.to(raw_k.dtype))
        keys = self._rotate_leading(keys, cos[:stop:r], sin[:stop:r]).float()

        queries = q_raw.view(batch, length, self.heads, self.dim).transpose(1, 2)
        queries = self._rotate_leading(queries, cos, sin).float()
        weights = weights_raw.float()

        pos = torch.arange(length, device=dev)
        selected = (pos[None, :] <= pos[:, None]).unsqueeze(0).expand(batch, -1, -1).clone()

        q_blk = 256
        blk_end = torch.arange(count, device=dev) * r + (r - 1)
        for q0 in range(0, length, q_blk):
            q1 = min(length, q0 + q_blk)
            q_rows = pos[q0:q1]
            # Only completely visible blocks compete; trailing incomplete block keeps its causal prefix.
            complete = blk_end[None, :] <= q_rows[:, None]
            raw_scores = torch.einsum("bhqd,bkd->bqhk", queries[:, :, q0:q1], keys)
            scores = (raw_scores.relu() * weights[:, q0:q1, :, None]).sum(dim=2)
            scores.masked_fill_(~complete[None, :, :], -torch.inf)
            top = scores.topk(self.budget, dim=-1).indices
            keep = (~complete)[None, :, :].expand(batch, -1, -1).clone()
            keep.scatter_(2, top, True)
            tokens = selected[:, q0:q1, :stop].view(batch, q1 - q0, count, r)
            selected[:, q0:q1, :stop] = (tokens & keep[..., None]).flatten(2)
        return selected


class MLA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        h, d = c.num_attention_heads, c.hidden_size
        self.q_lora_rank = getattr(c, "q_lora_rank", None)
        qk_head_dim = c.qk_nope_head_dim + c.qk_rope_head_dim
        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(d, h * qk_head_dim, bias=False)
        else:
            self.q_a_proj = nn.Linear(d, self.q_lora_rank, bias=False)
            self.q_a_layernorm = RMSNormFP32(self.q_lora_rank, c.rms_norm_eps)
            self.q_b_proj = nn.Linear(self.q_lora_rank, h * qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(d, c.kv_lora_rank + c.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = RMSNormFP32(c.kv_lora_rank, c.rms_norm_eps)
        self.indexer = None
        if getattr(c, "index_compress_ratio", 1) > 1:
            self.indexer = BailingCSAIndexer(c)
            self.w_kc = nn.Parameter(torch.empty(h, c.qk_nope_head_dim, c.kv_lora_rank))
            self.w_vc = nn.Parameter(torch.empty(h, c.kv_lora_rank, c.v_head_dim))
        else:
            self.kv_b_proj = nn.Linear(c.kv_lora_rank, h * (c.qk_nope_head_dim + c.v_head_dim), bias=False)
        self.g_proj = nn.Linear(d, h, bias=False)
        self.dense = nn.Linear(h * c.v_head_dim, d, bias=False)
        self.scaling = qk_head_dim ** -0.5
        rs = getattr(c, "rope_scaling", None)
        if isinstance(rs, dict) and rs.get("mscale_all_dim"):
            factor = float(rs.get("factor", 1.0))
            if factor > 1.0:
                mscale = 0.1 * float(rs["mscale_all_dim"]) * math.log(factor) + 1.0
                self.scaling = self.scaling * mscale * mscale

    def forward(self, x):
        c = self.c
        h = c.num_attention_heads
        seq_len = x.size(1)
        cos, sin = _rope_cos_sin(seq_len, c.qk_rope_head_dim, c.rope_theta, x.device)
        interleave = bool(getattr(c, "rope_interleave", True))

        if self.q_lora_rank is None:
            q_lora = x
            q_states = self.q_proj(x)
            kv, kr = self.kv_a_proj_with_mqa(x).split((c.kv_lora_rank, c.qk_rope_head_dim), -1)
            if self.indexer is not None:
                idx_k, idx_g, idx_w = self.indexer.project_kw(x)
                idx_q = self.indexer.project_q(q_lora)
            gate = self.g_proj(x)
        else:
            q_a = self.q_a_proj(x)
            kv, kr = self.kv_a_proj_with_mqa(x).split((c.kv_lora_rank, c.qk_rope_head_dim), -1)
            if self.indexer is not None:
                idx_k, idx_g, idx_w = self.indexer.project_kw(x)
            gate = self.g_proj(x)
            q_lora = self.q_a_layernorm(q_a)
            q_states = self.q_b_proj(q_lora)
            if self.indexer is not None:
                idx_q = self.indexer.project_q(q_lora)
        q, qr = q_states.unflatten(-1, (h, -1)).transpose(1, 2).split((c.qk_nope_head_dim, c.qk_rope_head_dim), -1)
        latent = self.kv_a_layernorm(kv)
        qr = _rotate(qr, cos, sin, interleave=interleave)
        kr = _rotate(kr, cos, sin, interleave=interleave)[:, None]

        if self.indexer is not None:
            keep = self.indexer.select(idx_q, idx_k, idx_g, idx_w, cos, sin)
            q_abs = torch.einsum("bhqd,hdr->bhqr", q, self.w_kc)
            query = torch.cat((q_abs, qr), dim=-1)
            key = torch.cat((latent.unsqueeze(1), kr), dim=-1)
            values = latent.unsqueeze(1)
            pos = torch.arange(seq_len, device=x.device)
            q_blk = 256
            parts = []
            for s0 in range(0, seq_len, q_blk):
                s1 = min(seq_len, s0 + q_blk)
                logits = torch.matmul(query[:, :, s0:s1].float(), key[:, :, :s1].float().transpose(-2, -1)) * self.scaling
                if keep is not None:
                    mask = keep[:, None, s0:s1, :s1]
                else:
                    mask = (pos[:s1][None, :] <= pos[s0:s1, None])[None, None]
                logits = logits.masked_fill(~mask, -torch.inf)
                attn_w = logits.softmax(dim=-1).to(query.dtype)
                parts.append(torch.matmul(attn_w, values[:, :, :s1]))
            context = torch.cat(parts, dim=2)
            y = torch.einsum("bhqr,hrd->bqhd", context, self.w_vc)
        else:
            kv_b = self.kv_b_proj(latent)
            k, v = kv_b.unflatten(-1, (h, -1)).transpose(1, 2).split((c.qk_nope_head_dim, c.v_head_dim), -1)
            q = torch.cat((q, qr), -1)
            k = torch.cat((k, kr.expand(-1, h, -1, -1)), -1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling).transpose(1, 2)

        return self.dense((y * gate.float().sigmoid().to(x.dtype)[..., None]).flatten(2))


def _swiglu(g, u, limit):
    gate = F.silu(g)
    if limit:
        gate, u = gate.clamp(max=limit), u.clamp(-limit, limit)
    return gate * u


class MLP(nn.Module):
    def __init__(self, d, width, limit=0):
        super().__init__()
        self.limit = limit
        self.gate_proj = nn.Linear(d, width, bias=False)
        self.up_proj = nn.Linear(d, width, bias=False)
        self.down_proj = nn.Linear(width, d, bias=False)

    def forward(self, x):
        return self.down_proj(_swiglu(self.gate_proj(x), self.up_proj(x), self.limit))


class LingRouter(nn.Module):
    """FamilyAdapter binds the grouped sigmoid router when loading the layer."""
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c.num_experts, c.hidden_size))
        self.expert_bias = nn.Parameter(torch.empty(c.num_experts))
        self.top_k = c.num_experts_per_tok
        self.n_group, self.topk_group = c.n_group, c.topk_group
        self.norm_topk_prob = self.top_k > 1
        self.routed_scaling_factor = c.routed_scaling_factor

    forward = ROUTER_FUNCTIONS["sigmoid_bias_group_topk_scaled"]

    @property
    def e_score_correction_bias(self):
        return self.expert_bias


class Experts(nn.Module):
    # --clean-dead: h = min(silu(g), L) * clamp(u, -L, L), or silu(g) * u without a limit
    dead_neuron_gate_rules = ("up", "gate")

    def __init__(self, c, limit):
        super().__init__()
        self.num_experts = e = c.num_experts
        w, d = c.moe_intermediate_size, c.hidden_size
        self.gate_up_proj = nn.Parameter(torch.empty(e, 2 * w, d))
        self.down_proj = nn.Parameter(torch.empty(e, d, w))
        self.act_fn = F.silu
        self.limit = limit

    def _apply_gate(self, gu):
        return _swiglu(*gu.chunk(2, -1), self.limit)


class MoE(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.gate = LingRouter(c)
        self.experts = Experts(c, _swiglu_limit(getattr(c, "expert_swiglu_limit_list", None), index))
        n_shared = int(getattr(c, "num_shared_experts", 1) or 1)
        self.shared_experts = MLP(
            c.hidden_size,
            c.moe_shared_expert_intermediate_size * n_shared,
            _swiglu_limit(getattr(c, "share_expert_swiglu_limit_list", None), index),
        )

    def forward(self, x):
        flat = x.flatten(0, 1)
        _, weights, indices = self.gate(flat)
        return self.experts(flat, indices, weights).view_as(x) + self.shared_experts(x)


class LingLayer(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        d = c.hidden_size
        self.input_layernorm = RMSNormFP32(d, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFP32(d, c.rms_norm_eps)
        self.draft = index >= c.num_hidden_layers
        is_mla = self.draft or _layer_types(c)[index] == "mla"
        self.attention = MLA(c) if is_mla else KDA(c)
        self.mlp = MLP(d, c.intermediate_size) if index < c.first_k_dense_replace else MoE(c, index)
        if self.draft:
            self.enorm = RMSNormFP32(d, c.rms_norm_eps)
            self.hnorm = RMSNormFP32(d, c.rms_norm_eps)
            self.eh_proj = nn.Linear(2 * d, d, bias=False)
            self.final_layernorm = RMSNormFP32(d, c.rms_norm_eps)

    def forward(self, x, emb=None):
        if self.draft:
            x = self.eh_proj(torch.cat((self.enorm(emb), self.hnorm(x)), -1))
        x = x + self.attention(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return self.final_layernorm(x) if self.draft else x


@register_family("ling3")
class LingArch(DecoderArch):
    CODE_PATH = "ling3"

    def _load_config(self):
        cfg = self.config_json()
        c = SimpleNamespace(**cfg["text_config"])
        if not (c.no_kda_lora and c.kda_safe_gate
                and c.gated_attention_proj_granularity_type == "head_wise" and c.score_function == "sigmoid"):
            raise ValueError("Expected Ling 3.2/3.3 Flash full-rank safe KDA and head-gated MLA")
        if (getattr(c, "use_attention_residual", False)
                or getattr(c, "use_latent_moe", False)
                or getattr(c, "use_power_adaptive_activation", False)):
            raise ValueError("Unsupported Ling 3.x variant (AttnRes, latent MoE, and PowLU are not supported)")
        if getattr(c, "use_qkv_bias", False) or getattr(c, "use_bias", False):
            raise ValueError("Ling 3.2/3.3 bias projections are not supported")
        _layer_types(c)
        ratio = int(getattr(c, "index_compress_ratio", 1) or 1)
        if ratio < 1:
            raise ValueError(f"index_compress_ratio must be >= 1, got {ratio}")
        if ratio > 1:
            topk = getattr(c, "index_topk", None)
            heads = getattr(c, "index_n_heads", None)
            dim = getattr(c, "index_head_dim", None)
            norm_type = getattr(c, "index_k_norm_type", "LayerNorm")
            if not topk or topk < 0 or topk % ratio:
                raise ValueError("index_topk must be a positive multiple of index_compress_ratio")
            if not heads or heads < 1 or (dim or 0) < c.qk_rope_head_dim:
                raise ValueError("CSA requires index_n_heads > 0 and index_head_dim >= qk_rope_head_dim")
            if norm_type not in ("LayerNorm", "RMSNorm"):
                raise ValueError(f"Unsupported index_k_norm_type {norm_type!r}")
        return cfg, cfg["model_type"], c

    def _import_transformers_module(self):
        return None

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = LingLayer, RMSNormFP32, None

    @property
    def layer_types(self):
        return _layer_types(self.tc)

    @property
    def has_mtp(self) -> bool:
        return int(getattr(self.tc, "num_nextn_predict_layers", 1) or 0) > 0 and super().has_mtp

    def layer_kwargs_for(self, l, B, S):
        return {}

    def mtp_layer(self, m):
        return m

    @property
    def mtp_records(self):
        return self.n_layers, ""

    def build_mtp(self):
        if self.check_mtp() != self.layer_prefix(self.n_layers):
            raise ValueError("Expected the draft layer immediately after the decoder stack")
        return self.build_layer(self.n_layers)

    def run_mtp(self, m, h_final, ids):
        return m(h_final[:, :-1].to(self.dev), self.embed(ids[:, 1:]))
