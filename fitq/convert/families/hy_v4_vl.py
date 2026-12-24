# SPDX-License-Identifier: Apache-2.0
"""Tencent Hy4 text decoder. Carry both the iHC streams and the most recent
DSA selection so that re-batching or replaying a shared layer is stateless.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fitq.convert.families._common import CarryStreamLayout, apply_rotary_emb_pairs, topk_lowest
from fitq.convert.families.hy_v4_flash import (
    HyV4FlashArch,
    HyV4FlashAttention,
    HyV4FlashExperts,
    HyV4FlashHCLayer,
    HyV4FlashRMSNorm,
    HyV4FlashSharedExperts,
    HyV4FlashTopKRouter,
)
from fitq.convert.families.registry import register_family


def _rotate_tail(x, freqs):
    # Text positions are identical on all three mRoPE axes.
    r = 2 * freqs.shape[-1]
    return torch.cat((x[..., :-r], apply_rotary_emb_pairs(x[..., -r:], freqs)), dim=-1)


def _pack_indices(indices, dtype):
    # A float cast alone would alias positions above 256 in BF16. Base-256
    # digits represent up to 2**24 positions even through a BF16 disk spill.
    return torch.cat([((indices >> shift) & 255).to(dtype) for shift in (0, 8, 16)], dim=-1)


def _unpack_indices(packed):
    lo, mid, hi = packed.int().chunk(3, dim=-1)
    return lo | (mid << 8) | (hi << 16)


class HyV4Indexer(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.heads = tc.index_n_heads
        self.dim = tc.index_head_dim
        self.topk = tc.index_topk
        self.wq_b = nn.Linear(tc.q_lora_rank, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(tc.hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=tc.rms_norm_eps)
        self.weights_proj = nn.Linear(tc.hidden_size, self.heads, bias=False)

    @torch.no_grad()
    def forward(self, qr, keys, weights, freqs):
        q = self.wq_b(qr).unflatten(-1, (self.heads, self.dim))
        # Always visit all linears for input Hessian collection, even on
        # short sequences where DSA selects the entire causal prefix.
        seq = qr.size(1)
        if seq <= self.topk:
            return None
        k = self.k_norm(keys.to(self.k_norm.weight.dtype)).to(keys.dtype)
        q = _rotate_tail(q, freqs).float()
        k = _rotate_tail(k, freqs).float()
        weights = weights.float() * (self.heads ** -0.5) * (self.dim ** -0.5)
        positions = torch.arange(seq, device=qr.device)
        selected = []
        for start in range(0, seq, 128):
            end = min(start + 128, seq)
            width = max(self.topk, end)
            dots = torch.einsum("bqhd,bkd->bqhk", q[:, start:end], k[:, :width])
            scores = (weights[:, start:end, None, :] @ dots.relu_()).squeeze(-2)
            scores.masked_fill_(positions[:width] > positions[start:end, None], -torch.inf)
            selected.append(topk_lowest(scores, self.topk)[1].int())
        return torch.cat(selected, dim=1)


def _attend(q, k, v, sink, indices, start, scale):
    # Rebuild the mask per chunk in backward too. Early rows have fewer
    # than K visible keys, so intersect the selected slots with causality.
    end = k.size(1)
    pos = torch.arange(end, device=q.device)
    mask = pos <= pos[start:, None]
    if indices is not None:
        keep = torch.zeros((*indices.shape[:2], end), dtype=torch.bool, device=q.device)
        keep.scatter_(-1, indices.long().clamp_max(end - 1), True)
        mask = (keep & mask).unsqueeze(1)
    return HyV4FlashAttention._attend_chunk(q, k, v, sink, mask, scale)


class HyV4Attention(nn.Module):
    def __init__(self, tc, layer_id):
        super().__init__()
        self.heads = tc.num_attention_heads
        self.nope = tc.qk_nope_head_dim
        self.rope = tc.qk_rope_head_dim
        self.v_dim = tc.v_head_dim
        self.kv_rank = tc.kv_lora_rank
        d = tc.hidden_size
        self.q_a_proj = nn.Linear(d, tc.q_lora_rank, bias=False)
        # Hy4's two latent norms use the default RMSNorm epsilon, distinct
        # from the configured decoder and indexer norm epsilon.
        self.q_a_layernorm = HyV4FlashRMSNorm(tc.q_lora_rank, 1e-6)
        self.q_b_proj = nn.Linear(tc.q_lora_rank, self.heads * (self.nope + self.rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(d, self.kv_rank + self.rope, bias=False)
        self.kv_a_layernorm = HyV4FlashRMSNorm(self.kv_rank, 1e-6)
        self.kv_b_proj = nn.Linear(self.kv_rank, self.heads * (self.nope + self.v_dim), bias=False)
        self.linear_gate = nn.Linear(d, self.heads * self.v_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.v_dim, d, bias=False)
        self.learnable_sink_param = nn.Parameter(torch.empty(self.heads))
        self.indexer = HyV4Indexer(tc) if tc.indexer_types[layer_id] == "full" else None

    def forward(self, x, freqs, indices):
        # Group consumers of x and then qr for HessianHooks.
        qa = self.q_a_proj(x)
        kva = self.kv_a_proj_with_mqa(x)
        gate = self.linear_gate(x)
        if self.indexer is not None:
            ik, iw = self.indexer.wk(x), self.indexer.weights_proj(x)
        qr = self.q_a_layernorm(qa)
        q = self.q_b_proj(qr).unflatten(-1, (self.heads, self.nope + self.rope))
        if self.indexer is not None:
            indices = self.indexer(qr, ik, iw, freqs)
        q = _rotate_tail(q, freqs)
        latent, pe = kva.split((self.kv_rank, self.rope), dim=-1)
        kv = self.kv_b_proj(self.kv_a_layernorm(latent)).unflatten(-1, (self.heads, self.nope + self.v_dim))
        k, v = kv.split((self.nope, self.v_dim), dim=-1)
        pe = apply_rotary_emb_pairs(pe, freqs).unsqueeze(2)
        k = torch.cat((k, pe.expand(-1, -1, self.heads, -1)), dim=-1)
        sink = self.learnable_sink_param.float().view(1, self.heads, 1, 1)
        chunks = []
        for start in range(0, x.size(1), 256):
            end = min(start + 256, x.size(1))
            slots = None if indices is None else indices[:, start:end]
            args = (q[:, start:end], k[:, :end], v[:, :end], sink, slots, start, q.size(-1) ** -0.5)
            if q.is_cuda and torch.is_grad_enabled() and q.requires_grad:
                out = checkpoint(_attend, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                out = _attend(*args)
            chunks.append(out)
        y = torch.cat(chunks, dim=1).flatten(2)
        return self.o_proj((y.float() * gate.float().sigmoid()).to(y.dtype)), indices


class HyV4DenseMLP(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.gate_proj = nn.Linear(tc.hidden_size, tc.intermediate_size, bias=False)
        self.up_proj = nn.Linear(tc.hidden_size, tc.intermediate_size, bias=False)
        self.down_proj = nn.Linear(tc.intermediate_size, tc.hidden_size, bias=False)

    def forward(self, x):
        g, u = self.gate_proj(x), self.up_proj(x)
        return self.down_proj((F.silu(g.float()) * u.float()).to(x.dtype))


class HyV4MoE(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.gate = HyV4FlashTopKRouter(tc)
        self.experts = HyV4FlashExperts(tc)
        self.shared_experts = HyV4FlashSharedExperts(tc)

    def forward(self, x):
        flat = x.flatten(0, 1)
        _, weights, ids = self.gate(flat)
        routed = self.experts(flat, ids, weights)
        return routed.view_as(x) + self.shared_experts(x)


class HyV4Block(nn.Module):
    def __init__(self, tc, layer_id):
        super().__init__()
        hc = (tc.hidden_size, tc.hc_mult, tc.rms_norm_eps, tc.hc_eps, tc.hc_magnitude)
        self.hc_attn_layer = HyV4FlashHCLayer(*hc)
        self.hc_mlp_layer = HyV4FlashHCLayer(*hc)
        self.input_layernorm = HyV4FlashRMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.post_attention_layernorm = HyV4FlashRMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.self_attn = HyV4Attention(tc, layer_id)
        self.mlp = HyV4DenseMLP(tc) if tc.mlp_layer_types[layer_id] == "dense" else HyV4MoE(tc)

    def forward(self, h, freqs, indices):
        x, post = self.hc_attn_layer.pre(h)
        a, indices = self.self_attn(self.input_layernorm(x), freqs, indices)
        h = self.hc_attn_layer.post(a, h, post)
        x, post = self.hc_mlp_layer.pre(h)
        y = self.mlp(self.post_attention_layernorm(x))
        return self.hc_mlp_layer.post(y, h, post), indices


@register_family("hy_v4_vl")
class HyV4Arch(HyV4FlashArch):
    """Reuse Hy4-flash's iHC endpoints, fused expert loading and offload."""

    CODE_PATH = "hy_v4_vl"
    _FP32_PARAMS = FP32_PARAMS = frozenset()  # declared by the model profile

    def _resolve_classes(self):
        self.Layer, self.Norm, self.Rot = HyV4Block, HyV4FlashRMSNorm, None

    @property
    def layer_types(self):
        return self.tc.indexer_types

    def _configure_text_config(self):
        tc = self.tc
        if tc.model_type != "hy_v4" or getattr(tc, "engram_layer_ids", None) or hasattr(tc, "routed_expert_hidden_size"):
            raise ValueError("expected the direct MoE Hy4 text decoder")
        for name, expected in (
            ("enable_ihc", True), ("gated_mla", True), ("gating_type", "elementwise"),
            ("learnable_sink", True), ("attention_bias", False), ("hidden_act", "silu"),
        ):
            if getattr(tc, name, expected) != expected:
                raise ValueError(f"unsupported Hy4 configuration: expected {name}={expected!r}")
        if tc.layer_types != ["deepseek_sparse_attention"] * tc.num_hidden_layers:
            raise ValueError("expected uniform Hy4 DSA layers")
        if (not tc.indexer_types or len(tc.indexer_types) != tc.num_hidden_layers
                or tc.indexer_types[0] != "full" or tc.index_topk < 1):
            raise ValueError("invalid Hy4 indexer_types or index_topk (layer 0 must be full)")
        if len(tc.mlp_layer_types) != tc.num_hidden_layers or set(tc.mlp_layer_types) - {"dense", "sparse"}:
            raise ValueError("invalid Hy4 mlp_layer_types")
        if tc.rope_parameters["rope_type"] != "default":
            raise ValueError("unsupported Hy4 rotary scaling")

    def _init_carry(self):
        super()._init_carry()
        self._carry = CarryStreamLayout({"streams": self.W, "indices": 3 * self.tc.index_topk})
        self.W = self._carry.total_width

    def _rope_theta_for(self, is_sliding):
        return float(self.tc.rope_parameters["rope_theta"])

    def new_layer(self, l):
        return HyV4Block(self.tc, l)

    def embed(self, ids):
        streams = super().embed(ids)
        return F.pad(streams, (0, self._carry.widths["indices"]))

    def run_layer(self, layer, l, x, ids=None, app=None):
        seq = x.size(1)
        if seq > 1 << 24:
            raise ValueError("Hy4 index carry exceeds 24-bit positions")
        streams = self._carry.get(x, "streams").unflatten(-1, (self.hc_mult, self.D))
        packed = self._carry.get(x, "indices")
        shared = layer.self_attn.indexer is None
        indices = _unpack_indices(packed) if shared and seq > self.tc.index_topk else None
        h, indices = layer(streams, self._freqs_for(seq, False), indices)
        if not shared and indices is not None:
            packed = _pack_indices(indices, x.dtype)
        return self._carry.pack({"streams": h.flatten(2), "indices": packed.detach()})

    def final(self, x):
        return super().final(self._carry.get(x, "streams"))
