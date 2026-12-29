# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Amazon Ergo (``code_path = 'ergo'``) streaming adapter: hybrid 3:1 SWA/NoPE attention,
gated FP32 residuals, ungated ReLU^2 MoE experts with per-expert output RMSNorm, and
BF16/MXFP8/MXFP4 checkpoint support."""
from __future__ import annotations

import json
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import (
    RMSNormFP32,
    apply_checkpoint_transforms,
    dispatch_grouped_experts,
    topk_lowest,
)
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.registry import register_family, register_router


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x).square()


class ErgoRMSNorm(RMSNormFP32):
    def __init__(self, hidden_size: int, eps: float = 1e-12):
        super().__init__(hidden_size, eps=eps, use_fused=True)


class ErgoResidualGate(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        w = self.weight.float()
        branch_gate = w.sigmoid()
        residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(w))
        return branch_gate * hidden_states.float() + residual_gate * residual.float()


def _rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    return torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).flatten(-2)


def _apply_rotary_interleaved(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    dtype = q.dtype
    qf, kf = q.float(), k.float()
    c, s = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
    return ((qf * c) + (_rotate_half_interleaved(qf) * s)).to(dtype), ((kf * c) + (_rotate_half_interleaved(kf) * s)).to(dtype)


class ErgoRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float = 1_000_000.0):
        super().__init__()
        inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype):
        freqs = position_ids[..., None].double() * self.inv_freq.to(device=position_ids.device, dtype=torch.double)
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class ErgoAttention(nn.Module):
    def __init__(self, tc, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = int(tc.num_attention_heads)
        self.num_kv_heads = int(tc.num_key_value_heads)
        self.head_dim = int(getattr(tc, "head_dim", None) or (tc.hidden_size // self.num_heads))
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        every = int(getattr(tc, "global_attention_every_n_layers", 4) or 4)
        self.is_global = ((layer_idx + 1) % every == 0)
        self.sliding_window = None if self.is_global else int(getattr(tc, "local_attention_window", 512) or 512)
        gscale = getattr(tc, "global_attention_scale", None)
        self.qk_scale = (float(gscale) ** 0.5) if (self.is_global and gscale is not None) else None

        qkv_out = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        self.wqkv = nn.Linear(int(tc.hidden_size), qkv_out, bias=False)
        self.wo = nn.Linear(self.num_heads * self.head_dim, int(tc.hidden_size), bias=False)
        eps = float(getattr(tc, "rms_norm_eps", 1e-12))
        self.q_norm = ErgoRMSNorm(self.head_dim, eps=eps)
        self.k_norm = ErgoRMSNorm(self.head_dim, eps=eps)

    def forward(self, hidden_states: torch.Tensor, position_embeddings, attention_mask):
        bsz, seqlen, _ = hidden_states.shape
        qkv = self.wqkv(hidden_states).view(bsz, seqlen, self.num_heads + 2 * self.num_kv_heads, self.head_dim)
        q, k, v = qkv.split((self.num_heads, self.num_kv_heads, self.num_kv_heads), dim=-2)
        q, k, v = self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), v.transpose(1, 2)
        if position_embeddings is not None:
            q, k = _apply_rotary_interleaved(q, k, *position_embeddings)
        if self.qk_scale is not None:
            sc = torch.tensor(self.qk_scale, dtype=q.dtype, device=q.device)
            q, k = q * sc, k * sc
        if self.num_kv_groups > 1:
            k = k[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seqlen, self.head_dim).reshape(bsz, self.num_heads, seqlen, self.head_dim)
            v = v[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seqlen, self.head_dim).reshape(bsz, self.num_heads, seqlen, self.head_dim)
        out = (
            F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling)
            if attention_mask is None
            else F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, scale=self.scaling)
        )
        return self.wo(out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim))


class ErgoDenseMLP(nn.Module):
    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        inter = int(getattr(tc, "first_dense_intermediate_size", None) or tc.intermediate_size)
        self.up = nn.Linear(d, inter, bias=False)
        self.down = nn.Linear(inter, d, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(_relu2(self.up(hidden_states)))


class ErgoExpertNorm(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, eps: float = 1e-12):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_experts, hidden_size, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor, expert_idx: int) -> torch.Tensor:
        normed = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=self.eps)
        return (normed * self.weight[expert_idx].float()).to(hidden_states.dtype)


@register_router("ergo_sigmoid_topk")
def _route_ergo_sigmoid_topk(self, hidden_states: torch.Tensor):
    """Pinned ErgoTopkRouter forward: fp32 logits, sigmoid scores, top-k of (scores + router_bias)."""
    x = hidden_states.reshape(-1, self.hidden_size)
    logits = F.linear(x.float(), self.weight.to(x.dtype).float())
    scores = logits.sigmoid()
    idx = topk_lowest(scores + self.e_score_correction_bias.float(), self.top_k)[1]
    val = scores.gather(1, idx)
    val = val / (val.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
    return logits, val.to(x.dtype).float(), idx


class ErgoTopkRouter(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.hidden_size = int(tc.hidden_size)
        self.num_experts = int(tc.num_experts)
        self.top_k = int(tc.num_experts_per_tok)
        self.routed_scaling_factor = float(getattr(tc, "moe_routed_scaling_factor", 8.0 ** 0.5))
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, dtype=torch.float32))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))

    forward = _route_ergo_sigmoid_topk


class ErgoExperts(nn.Module):
    """Ergo routed experts: ungated ReLU^2 MLP + per-expert output RMSNorm before routing-weight reduction."""

    _custom_forward = True
    dead_neuron_gate_rules = ("up",)   # --clean-dead: h = relu(u)^2

    def __init__(self, tc):
        super().__init__()
        self.num_experts = int(tc.num_experts)
        d, inter = int(tc.hidden_size), int(tc.moe_intermediate_size)
        eps = float(getattr(tc, "rms_norm_eps", 1e-12))
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, inter, d))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, d, inter))
        self.post_expert_norm = ErgoExpertNorm(self.num_experts, d, eps=eps)
        self.act_fn = _relu2

    def _apply_gate(self, h: torch.Tensor) -> torch.Tensor:
        return _relu2(h)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return dispatch_grouped_experts(
            self, hidden_states, top_k_index, top_k_weights,
            accum_dtype=torch.float32, post_expert_fn=self.post_expert_norm,
        )


class ErgoMoE(nn.Module):
    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        sh_inter = int(getattr(tc, "shared_intermediate_size", d))
        eps = float(getattr(tc, "rms_norm_eps", 1e-12))
        self.experts = ErgoExperts(tc)
        self.gate = ErgoTopkRouter(tc)
        self.shared_up_proj = nn.Linear(d, sh_inter, bias=False)
        self.shared_down_proj = nn.Linear(sh_inter, d, bias=False)
        self.shared_expert_output_norm = ErgoRMSNorm(d, eps=eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        routed = self.experts(hidden_states.reshape(-1, orig_shape[-1]), topk_indices, topk_weights).view(*orig_shape)
        shared = self.shared_expert_output_norm(self.shared_down_proj(_relu2(self.shared_up_proj(hidden_states))))
        return routed + shared


class ErgoDecoderLayer(nn.Module):
    def __init__(self, tc, layer_idx: int):
        super().__init__()
        d = int(tc.hidden_size)
        eps = float(getattr(tc, "rms_norm_eps", 1e-12))
        n_dense = int(getattr(tc, "num_dense_blocks", 1))
        self.attention = ErgoAttention(tc, layer_idx)
        self.feed_forward = ErgoDenseMLP(tc) if layer_idx < n_dense else ErgoMoE(tc)
        self.attention_norm = ErgoRMSNorm(d, eps=eps)
        self.post_attention_norm = ErgoRMSNorm(d, eps=eps)
        self.ffn_norm = ErgoRMSNorm(d, eps=eps)
        self.post_ffn_norm = ErgoRMSNorm(d, eps=eps)
        self.post_attention_residual = ErgoResidualGate(d)
        self.post_ffn_residual = ErgoResidualGate(d)

    def forward(self, hidden_states: torch.Tensor, position_embeddings=None, attention_mask=None) -> torch.Tensor:
        branch_dtype = self.attention.wo.weight.dtype
        residual = hidden_states.float()
        h = self.attention(self.attention_norm(residual).to(branch_dtype), position_embeddings=position_embeddings, attention_mask=attention_mask)
        residual = self.post_attention_residual(self.post_attention_norm(h.float()), residual)
        h = self.feed_forward(self.ffn_norm(residual).to(branch_dtype))
        return self.post_ffn_residual(self.post_ffn_norm(h.float()), residual).to(hidden_states.dtype)


_ERGO_RENAMES = {
    "post_attention_residual.scale": "post_attention_residual.weight",
    "post_ffn_residual.scale": "post_ffn_residual.weight",
    "feed_forward.expert_output_norm.scale": "feed_forward.experts.post_expert_norm.weight",
    "feed_forward.shared_expert_output_norm.scale": "feed_forward.shared_expert_output_norm.weight",
    "feed_forward.router_bias": "feed_forward.gate.e_score_correction_bias",
    "feed_forward.gate_kernel": "feed_forward.gate.weight",
    "feed_forward.shared_up_proj": "feed_forward.shared_up_proj.weight",
    "feed_forward.shared_down_proj": "feed_forward.shared_down_proj.weight",
    "feed_forward.up_proj": "feed_forward.experts.gate_up_proj",
    "feed_forward.down_proj": "feed_forward.experts.down_proj",
}


@register_family("ergo")
class ErgoArch(FamilyAdapter):
    """Amazon Ergo adapter (BF16, MXFP8, and MXFP4 checkpoints), one decoder layer at a time."""

    CODE_PATH = "ergo"
    # BF16 routed experts are served as strided transposed views of the checkpoint's own pages under mmap.
    expert_source_mmap_ok = True
    _FP32_PARAMS = FP32_PARAMS = frozenset({
        "attention_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffn_norm.weight",
        "attention.q_norm.weight", "attention.k_norm.weight",
        "post_attention_residual.weight", "post_ffn_residual.weight",
        "feed_forward.gate.weight", "feed_forward.gate.e_score_correction_bias",
        "feed_forward.experts.post_expert_norm.weight", "feed_forward.shared_expert_output_norm.weight",
    })

    def _load_config(self):
        cfg_raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        return cfg_raw, cfg_raw.get("model_type"), types.SimpleNamespace(**cfg_raw)

    def _import_transformers_module(self):
        return None

    def _resolve_classes(self) -> None:
        self.Layer, self.Norm, self.Rot = ErgoDecoderLayer, ErgoRMSNorm, ErgoRotaryEmbedding

    def _configure_text_config(self) -> None:
        pass

    def _load_ends(self) -> None:
        self.embed_w = self.ck.get(self.st.embedding_name).to(self.dev, self.dtype)
        eps = float(getattr(self.tc, "rms_norm_eps", 1e-12))
        norm = ErgoRMSNorm(self.D, eps=eps).to(self.dev)
        norm.weight.data = self.ck.get(self.st.final_norm_name).to(self.dev, torch.float32)
        self.norm = norm.eval().requires_grad_(False)

    def _init_rotary(self) -> None:
        head_dim = int(getattr(self.tc, "head_dim", None) or (self.D // int(self.tc.num_attention_heads)))
        rope_theta = float(getattr(self.tc, "rope_theta", 1_000_000.0))
        self.rotary = ErgoRotaryEmbedding(head_dim, rope_theta=rope_theta).to(self.dev)

    @property
    def layer_types(self) -> list[str]:
        every = int(getattr(self.tc, "global_attention_every_n_layers", 4) or 4)
        n_l = int(self.tc.num_hidden_layers)
        return ["full_attention" if (i + 1) % every == 0 else "sliding_attention" for i in range(n_l)]

    def new_layer(self, l: int) -> nn.Module:
        return ErgoDecoderLayer(self.tc, l)

    def expert_source_names(self, prefix: str = "") -> tuple[str, ...]:
        """Checkpoint names of routed experts under ``prefix`` (module names differ from checkpoint names)."""
        return (f"{prefix}feed_forward.up_proj", f"{prefix}feed_forward.down_proj")

    def read_layer(
        self,
        l: int,
        pool=None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
    ) -> dict:
        from fitq.format.blockfp_gpu import PackedBlockFP

        base_raw = super().read_layer(l, pool, skip_routed_experts=skip_routed_experts, skip_names=skip_names)
        shared_ex = base_raw.pop("_shared_experts", None)
        preserve = (
            frozenset(self.expert_source_names(""))
            if (not skip_routed_experts and getattr(self, "expert_source", "copy") == "mmap")
            else frozenset()
        )
        raw = apply_checkpoint_transforms(base_raw, self.st, l, preserve_mmap_names=preserve)
        out: dict = {}
        for k, t in raw.items():
            if k == "feed_forward.gate_kernel":
                out["feed_forward.gate.weight"] = t.with_transpose() if isinstance(t, PackedBlockFP) else t.transpose(-2, -1).contiguous()
            else:
                out[_ERGO_RENAMES.get(k, k)] = t
        if shared_ex is not None:
            out["_shared_experts"] = shared_ex
        return out

    def expert_blocks(self, l: int) -> dict:
        return {}

    def layer_kwargs(self, B: int, S: int) -> dict:
        key = (B, S)
        if key not in self._kw:
            pos = torch.arange(S, device=self.dev).view(1, -1).expand(B, -1)
            pe_slide = self.rotary(pos, self.dtype)
            win = int(getattr(self.tc, "local_attention_window", 512) or 512)
            idx = torch.arange(S, device=self.dev)
            diff = idx[:, None] - idx[None, :]
            allow_slide = (diff >= 0) & (diff < win)
            slide_mask = torch.zeros((1, 1, S, S), dtype=self.dtype, device=self.dev).masked_fill(
                ~allow_slide[None, None], float("-inf")
            )
            self._kw = {
                key: {
                    "sliding_attention": dict(position_embeddings=pe_slide, attention_mask=slide_mask),
                    "full_attention": dict(position_embeddings=None, attention_mask=None),
                }
            }
        return self._kw[key]

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return F.linear(h.to(W.dtype).float(), W.float())
