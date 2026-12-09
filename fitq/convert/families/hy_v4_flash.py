# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tencent Hy4-flash (model_type ``hy_v4_flash``) model-family plugin for FITQ.

Implements the exact Hy4-flash text decoder forward contract in pure PyTorch
(zero external ``transformers`` modeling-code dependency) for streaming
layer-by-layer quantization:

  - **4-stream Identity Hyper-Connections (IHC)** in FP32 (``hc_attn_layer``,
    ``hc_mlp_layer``, and final ``model.hc_head`` collapse before ``model.norm``),
    carried between layers in ``x: [B, S, hc_mult * D]``.
  - **Sandwich RMSNorms** after every attention (``self_attn.post_proj_norm``)
    and MLP (``mlp.post_fc2_norm`` on dense layers, ``mlp.combine_output_norm``
    on MoE layers).
  - **Hybrid Gated MLA with Learnable Sinks**:
      * 12 ``deepseek_sparse_attention`` (DSA) layers (32 heads, RoPE base 1e7)
        with gated compressed-key pooling indexer (pool size 4, top-511 prior
        pools + current pool raw = up to 2048 keys).
      * 30 ``sliding_attention`` (SWA) layers (64 heads, RoPE base 1e4,
        sliding window 512).
      * Consecutive-pair (GPTJ-style) RoPE on the trailing ``qk_rope_head_dim``
        slice of queries, keys, and DSA indexer queries/pooled keys.
  - **Host-side Engram n-gram hash tables** at 1-based ``engram_layer_ids``
    (0-based layers 1, 11, 21, 31), preloaded per calibration batch via
    ``ple_cache`` so the ~127 GB tables never enter VRAM.
  - **Bottlenecked Latent MoE** on sparse layers: ``routed_expert_down_proj``
    (D -> latent), 512 fused routed experts (top-16, sigmoid + bias scaled
    router, clamped SwiGLU ``swiglu_limit=10.0``) running at ``latent`` width,
    ``routed_expert_up_proj`` (latent -> D), plus 1 unclamped shared expert.
    Overrides ``moe_block(layer)`` to return ``layer.mlp.experts`` so ``hout.py``
    captures the exact latent-width routed-expert output gradient.
"""
from __future__ import annotations

import contextlib
import json
import math
import threading
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fitq.convert.ckpt import Checkpoint
from fitq.convert.families import (
    BaseArch,
    grouped_experts_forward,
    pin_router,
    refuse_empty_buffers,
    register_family,
    topk_lowest,
)
from fitq.convert.settings import for_model

# Reference Engram RMSNorm leaves eps unset (PyTorch fp32 machine epsilon).
ENGRAM_NORM_EPS = 1.1920929e-07


# ---------------------------------------------------------------------------------------------------- Pure-PyTorch primitives
def _precompute_freqs_cis(dim: int, seqlen: int, base: float, device) -> torch.Tensor:
    freqs = 1.0 / (float(base) ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / float(dim)))
    t = torch.arange(seqlen, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Differentiable consecutive-pair (GPTJ-style) complex rotary embedding."""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if xc.ndim == 3:
        fc = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:
        fc = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)


def _fp8_row_round_trip(rows: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(rows.astype(np.float32, copy=False))
    fmax = float(torch.finfo(torch.float8_e4m3fn).max)
    scale = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / fmax
    out = (t / scale).clamp(-fmax, fmax).to(torch.float8_e4m3fn).float() * scale
    return out.numpy()


def _is_sliding_layer_type(layer_type: str) -> bool:
    return layer_type == "sliding_attention"


# ---------------------------------------------------------------------------------------------------- Engram host hash state
@dataclass(frozen=True)
class _HyV4EngramLayout:
    max_ngram_size: int
    layer_ids: tuple[int, ...]           # 0-based decoder layer indices (config engram_layer_ids are 1-based)
    n_heads_per_ngram: int
    embed_per_ngram: int
    head_dim: int
    pad_id: int
    image_token_id: int | None
    seed: int
    fp8_rows: bool
    head_vocab_sizes: dict[int, tuple[tuple[int, ...], ...]]  # 0-based layer -> tuple over ngram order of head primes

    @property
    def n_cols(self) -> int:
        return (self.max_ngram_size - 1) * self.n_heads_per_ngram

    @property
    def total_embed_dim(self) -> int:
        return (self.max_ngram_size - 1) * self.embed_per_ngram

    @classmethod
    def from_cfg(cls, tc, cfg_raw: dict) -> "_HyV4EngramLayout | None":
        raw_ids = getattr(tc, "engram_layer_ids", None) or ()
        if not raw_ids:
            return None
        layer_ids = tuple(int(i) - 1 for i in raw_ids)
        max_ngram = int(getattr(tc, "engram_max_ngram_size", 3))
        n_heads = int(getattr(tc, "engram_n_head_per_ngram", 8))
        embed_per_ngram = int(getattr(tc, "engram_n_embed_per_ngram", 768))
        if embed_per_ngram % n_heads != 0:
            raise ValueError(
                f"hy_v4_flash: engram_n_embed_per_ngram ({embed_per_ngram}) must be divisible by "
                f"engram_n_head_per_ngram ({n_heads})"
            )
        head_dim = embed_per_ngram // n_heads
        sizes_raw = getattr(tc, "engram_layer_head_vocab_sizes", None) or {}
        head_vocab_sizes: dict[int, tuple[tuple[int, ...], ...]] = {}
        for idx in layer_ids:
            key = str(idx + 1)
            if key not in sizes_raw:
                raise KeyError(
                    f"hy_v4_flash: engram_layer_head_vocab_sizes missing 1-based layer key {key!r}"
                )
            orders = tuple(tuple(int(p) for p in order) for order in sizes_raw[key])
            if len(orders) != max_ngram - 1 or any(len(o) != n_heads for o in orders):
                raise ValueError(
                    f"hy_v4_flash: unexpected engram_layer_head_vocab_sizes layout for layer {idx} "
                    f"(expected {max_ngram - 1} x {n_heads})"
                )
            head_vocab_sizes[idx] = orders
        pad_id = int(getattr(tc, "engram_pad_id", getattr(tc, "pad_token_id", 0)))
        img_id = cfg_raw.get("image_token_id")
        return cls(
            max_ngram_size=max_ngram,
            layer_ids=layer_ids,
            n_heads_per_ngram=n_heads,
            embed_per_ngram=embed_per_ngram,
            head_dim=head_dim,
            pad_id=pad_id,
            image_token_id=int(img_id) if img_id is not None else None,
            seed=int(getattr(tc, "engram_seed", 0)),
            fp8_rows=bool(getattr(tc, "engram_fp8_embedding", False)),
            head_vocab_sizes=head_vocab_sizes,
        )


class _HyV4EngramHasher:
    """Computes exact Hy4-flash n-gram hash table row indices on CPU from token ids."""

    def __init__(self, tc, layout: _HyV4EngramLayout, ck: Checkpoint, layer_prefix_fn):
        self.layout = layout
        vocab_size = int(tc.vocab_size)
        self.token_maps: dict[int, np.ndarray] = {}
        self.pad_mapped: dict[int, int] = {}
        self.primes: dict[int, np.ndarray] = {}
        self.offsets: dict[int, np.ndarray] = {}
        self.multipliers: dict[int, np.ndarray] = {}

        max_long = (1 << 63) - 1
        for lid in layout.layer_ids:
            lt_name = f"{layer_prefix_fn(lid)}engram_layer.lookup_table"
            if ck.has(lt_name):
                tm = ck.get(lt_name).to(torch.int64).cpu().numpy()
            else:
                tm = np.arange(vocab_size, dtype=np.int64)
            pad_val = int(tm[layout.pad_id]) if 0 <= layout.pad_id < len(tm) else 0
            if len(tm) < vocab_size:
                pad_ext = np.full(vocab_size - len(tm), pad_val, dtype=np.int64)
                tm = np.concatenate([tm, pad_ext], axis=0)
            self.token_maps[lid] = tm
            self.pad_mapped[lid] = pad_val

            orders = layout.head_vocab_sizes[lid]
            flat_primes = [p for order in orders for p in order]
            self.primes[lid] = np.array(orders, dtype=np.int64)
            self.offsets[lid] = np.cumsum([0, *flat_primes[:-1]], dtype=np.int64)

            comp_vocab = int(tm.max()) + 1 if len(tm) > 0 else 1
            bound = max(1, (max_long // max(1, comp_vocab)) // 2)
            rng = np.random.default_rng(layout.seed + 10007 * (lid + 1))
            vals = rng.integers(low=0, high=bound, size=(layout.max_ngram_size,), dtype=np.int64)
            self.multipliers[lid] = vals * 2 + 1

    def hash_layer(self, input_ids: torch.Tensor, layer_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (row_ids [B, S, n_cols] int64, keep_mask [B, S] bool) for 0-based `layer_id`."""
        ids_np = input_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        tm = self.token_maps[layer_id]
        pad_val = self.pad_mapped[layer_id]
        in_range = (ids_np >= 0) & (ids_np < len(tm))
        comp = np.where(in_range, tm[np.clip(ids_np, 0, len(tm) - 1)], pad_val)

        keep = ids_np != self.layout.pad_id
        if self.layout.image_token_id is not None:
            keep = keep & (ids_np != self.layout.image_token_id)

        bsz, seqlen = comp.shape
        pos = np.broadcast_to(np.arange(seqlen, dtype=np.int64)[None, :], (bsz, seqlen))
        toks = []
        for shift in range(self.layout.max_ngram_size):
            src = np.take_along_axis(comp, np.maximum(pos - shift, 0), axis=1)
            toks.append(np.where(pos < shift, pad_val, src))
        tokens = np.stack(toks, axis=-1)  # [B, S, max_ngram_size]
        prods = tokens * self.multipliers[layer_id][None, None, :]
        rolling = prods[..., 0]
        hashes = []
        primes = self.primes[layer_id]
        for i in range(1, self.layout.max_ngram_size):
            rolling = np.bitwise_xor(rolling, prods[..., i])
            hashes.append(np.remainder(rolling[..., None], primes[i - 1][None, None, :]))
        row_ids = np.concatenate(hashes, axis=-1) + self.offsets[layer_id][None, None, :]
        return row_ids, keep


# ---------------------------------------------------------------------------------------------------- Layer modules
class HyV4FlashRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        r = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (self.weight.float() * r).to(x.dtype)


class HyV4FlashHCPre(nn.Module):
    """Identity hyper-connection pre/post mixer parameters (``hc_base``, ``hc_fn``, ``hc_scale`` in FP32)."""

    def __init__(self, hidden_size: int, hc_mult: int, rms_norm_eps: float, hc_eps: float, hc_magnitude: float):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.rms_norm_eps = float(rms_norm_eps)
        self.hc_eps = float(hc_eps)
        self.hc_magnitude = float(hc_magnitude)
        self.hc_fn = nn.Parameter(torch.zeros(2 * self.hc_mult, self.hc_mult * self.hidden_size, dtype=torch.float32))
        self.hc_base = nn.Parameter(torch.zeros(2 * self.hc_mult, dtype=torch.float32))
        self.hc_scale = nn.Parameter(torch.ones(2, dtype=torch.float32))

    def forward(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """streams [B, S, H, D] -> (collapsed [B, S, D], post [B, S, H] fp32)."""
        hc = self.hc_mult
        flat = streams.flatten(2).float()
        inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        mix = F.linear(flat, self.hc_fn.float()) * inv
        sc = self.hc_scale.float()
        ba = self.hc_base.float()
        pre = torch.sigmoid(mix[..., :hc] * sc[0] + ba[:hc]) + self.hc_eps
        post = self.hc_magnitude * torch.sigmoid(mix[..., hc:] * sc[1] + ba[hc:]) + self.hc_eps
        collapsed = torch.sum(pre.unsqueeze(-1) * streams.float(), dim=2).to(streams.dtype)
        return collapsed, post


class HyV4FlashHCLayer(nn.Module):
    """Wrapper matching checkpoint hierarchy ``hc_{attn,mlp}_layer.hc_pre.*``."""

    def __init__(self, hidden_size: int, hc_mult: int, rms_norm_eps: float, hc_eps: float, hc_magnitude: float):
        super().__init__()
        self.hc_pre = HyV4FlashHCPre(hidden_size, hc_mult, rms_norm_eps, hc_eps, hc_magnitude)

    def pre(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.hc_pre(streams)

    @staticmethod
    def post(sublayer_out: torch.Tensor, residual: torch.Tensor, post_weights: torch.Tensor) -> torch.Tensor:
        return (residual.float() + post_weights.float().unsqueeze(-1) * sublayer_out.float().unsqueeze(2)).to(
            residual.dtype
        )


class HyV4FlashHCHead(nn.Module):
    """Final IHC stream collapse ``model.hc_head.hc_head_{base,fn,scale}`` before ``model.norm``."""

    def __init__(self, hidden_size: int, hc_mult: int, rms_norm_eps: float, hc_eps: float):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.rms_norm_eps = float(rms_norm_eps)
        self.hc_eps = float(hc_eps)
        self.hc_head_fn = nn.Parameter(torch.zeros(self.hc_mult, self.hc_mult * self.hidden_size, dtype=torch.float32))
        self.hc_head_base = nn.Parameter(torch.zeros(self.hc_mult, dtype=torch.float32))
        self.hc_head_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        flat = streams.flatten(2).float()
        inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        mix = F.linear(flat, self.hc_head_fn.float()) * inv
        pre = torch.sigmoid(mix * self.hc_head_scale.float() + self.hc_head_base.float()) + self.hc_eps
        return torch.sum(pre.unsqueeze(-1) * streams.float(), dim=2).to(streams.dtype)


class HyV4FlashCompressedIndexer(nn.Module):
    """Gated compressed-key pooling indexer for DSA layers (pool size 4, own pool forced raw)."""

    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        q_rank = int(tc.q_lora_rank)
        self.n_heads = int(getattr(tc, "compressed_indexer_num_attention_heads", getattr(tc, "index_n_heads", 16)))
        self.head_dim = int(getattr(tc, "compressed_indexer_head_dim", getattr(tc, "index_head_dim", 128)))
        self.rope_dim = int(tc.qk_rope_head_dim)
        self.compress_ratio = int(getattr(tc, "compressed_indexer_compress_ratio", 4))
        self.topk = int(getattr(tc, "compressed_indexer_candidate_topk", getattr(tc, "index_topk", 2048)))
        self.group_topk = int(getattr(tc, "compressed_indexer_group_topk", max(1, self.topk // self.compress_ratio)))
        self.eps = float(getattr(tc, "rms_norm_eps", 1e-5))

        self.query_projection = nn.Linear(q_rank, self.n_heads * self.head_dim, bias=False)
        self.token_key_projection = nn.Linear(d, self.head_dim, bias=False)
        self.token_key_norm = HyV4FlashRMSNorm(self.head_dim, self.eps)
        self.head_weight_projection = nn.Linear(d, self.n_heads, bias=False)

        # FP32 key-pooling parameters (exact_misc)
        self.key_value_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.key_gate_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.intra_group_ape = nn.Parameter(torch.zeros(self.compress_ratio, self.head_dim, dtype=torch.float32))
        self.key_norm = HyV4FlashRMSNorm(self.head_dim, self.eps)

    def select_mask(
        self,
        q_idx_raw: torch.Tensor,
        ik_raw: torch.Tensor,
        weights_raw: torch.Tensor,
        freqs_cis: torch.Tensor,
    ) -> torch.Tensor | None:
        """Compute [B, S, S] boolean attention mask when S > topk, else None (dense causal).

        Always evaluates key_value_projection and key_gate_projection on token keys so every
        nn.Linear executes deterministically during calibration regardless of sequence length.
        """
        bsz, seqlen, _ = ik_raw.shape
        ik = self.token_key_norm(ik_raw)
        ik_f = ik.float()
        iv = self.key_value_projection(ik_f)
        ig = self.key_gate_projection(ik_f)

        if seqlen <= self.topk:
            return None

        P = self.compress_ratio
        D_i = self.head_dim
        H_i = self.n_heads
        rd = self.rope_dim
        n_pools = seqlen // P

        with torch.no_grad():
            q_idx = q_idx_raw.view(bsz, seqlen, H_i, D_i)
            q_rope = _apply_rotary_emb(q_idx[..., -rd:], freqs_cis)
            q_idx = torch.cat([q_idx[..., :-rd], q_rope], dim=-1)

            dev = q_idx_raw.device
            q_pos = torch.arange(seqlen, device=dev)
            own_start = q_pos - (q_pos % P)
            k_pos = torch.arange(seqlen, device=dev)
            # Own pool (causal portion): own_start <= k_pos <= q_pos
            mask = (k_pos[None, :] >= own_start[:, None]) & (k_pos[None, :] <= q_pos[:, None])
            mask = mask.unsqueeze(0).expand(bsz, -1, -1).clone()

            sel_pools = max(0, self.group_topk - 1)
            if n_pools > 0 and sel_pools > 0:
                val_p = iv[:, : n_pools * P].view(bsz, n_pools, P, D_i)
                gate_p = ig[:, : n_pools * P].view(bsz, n_pools, P, D_i) + self.intra_group_ape.float().view(1, 1, P, D_i)
                pooled = (val_p * gate_p.softmax(dim=2)).sum(dim=2)
                pooled = pooled * torch.rsqrt(pooled.square().mean(dim=-1, keepdim=True) + self.eps)
                pooled = pooled * self.key_norm.weight.float()
                freqs_pool = freqs_cis[: n_pools * P : P]
                p_rope = _apply_rotary_emb(pooled[..., -rd:], freqs_pool)
                pooled = torch.cat([pooled[..., :-rd], p_rope], dim=-1)

                w_scaled = weights_raw.float() * (H_i ** -0.5)
                sc_scale = D_i ** -0.5
                pool_end = torch.arange(n_pools, device=dev) * P + (P - 1)
                k_sel = min(sel_pools, n_pools)

                # Chunk query scoring to bound transient [B, q_blk, H_i, n_pools] memory
                q_blk = 256
                poff = torch.arange(P, device=dev)
                for q0 in range(0, seqlen, q_blk):
                    q1 = min(q0 + q_blk, seqlen)
                    sc = torch.einsum("bqhd,bpd->bqhp", q_idx[:, q0:q1].float(), pooled.float())
                    sc = F.relu(sc * sc_scale)
                    sc = torch.einsum("bqh,bqhp->bqp", w_scaled[:, q0:q1], sc)
                    hidden = pool_end[None, :] >= own_start[q0:q1, None]
                    sc = sc.masked_fill(hidden[None, :, :], float("-inf"))
                    top_sc, top_p = sc.topk(k_sel, dim=-1)
                    valid_p = top_sc > float("-inf")
                    tok_idx = (top_p.unsqueeze(-1) * P + poff.view(1, 1, 1, P)).flatten(2)
                    tok_val = valid_p.unsqueeze(-1).expand(-1, -1, -1, P).flatten(2)
                    mask[:, q0:q1].scatter_(2, tok_idx, mask[:, q0:q1].gather(2, tok_idx) | tok_val)

            return mask


class HyV4FlashAttention(nn.Module):
    """Gated MLA with learnable sinks, supporting both DSA (compressed indexer) and SWA (window 512)."""

    def __init__(self, tc, layer_id: int, is_sliding: bool):
        super().__init__()
        self.layer_id = int(layer_id)
        self.is_sliding = bool(is_sliding)
        self.hidden_size = int(tc.hidden_size)
        self.q_lora_rank = int(tc.q_lora_rank)
        self.kv_lora_rank = int(tc.kv_lora_rank)
        self.rms_norm_eps = float(getattr(tc, "rms_norm_eps", 1e-5))
        self.sliding_window = int(getattr(tc, "sliding_window", 512)) if self.is_sliding else 0

        if self.is_sliding:
            self.num_heads = int(getattr(tc, "swa_num_attention_heads", tc.num_attention_heads))
            self.qk_nope_head_dim = int(getattr(tc, "swa_qk_nope_head_dim", tc.qk_nope_head_dim))
            self.qk_rope_head_dim = int(getattr(tc, "swa_qk_rope_head_dim", tc.qk_rope_head_dim))
            self.v_head_dim = int(getattr(tc, "swa_v_head_dim", tc.v_head_dim))
        else:
            self.num_heads = int(tc.num_attention_heads)
            self.qk_nope_head_dim = int(tc.qk_nope_head_dim)
            self.qk_rope_head_dim = int(tc.qk_rope_head_dim)
            self.v_head_dim = int(tc.v_head_dim)

        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.softmax_scale = self.qk_head_dim ** -0.5

        self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_a_layernorm = HyV4FlashRMSNorm(self.q_lora_rank, self.rms_norm_eps)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = HyV4FlashRMSNorm(self.kv_lora_rank, self.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )

        self.linear_gate = nn.Linear(self.hidden_size, self.num_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=False)
        self.post_proj_norm = HyV4FlashRMSNorm(self.hidden_size, self.rms_norm_eps)
        self.learnable_sink_param = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))

        self.compressed_indexer = None if self.is_sliding else HyV4FlashCompressedIndexer(tc)

    @staticmethod
    def _attend_chunk(q, k, v, sink, mask, scale):
        scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
        scores = scores.masked_fill(~mask, float("-inf"))
        max_s = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
        exp_s = torch.where(mask, torch.exp(scores - max_s), torch.zeros_like(scores))
        denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink - max_s)
        probs = (exp_s / denom).to(v.dtype)
        return torch.einsum("bhqk,bkhd->bqhd", probs, v)

    def _attend_with_sinks(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sel_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Differentiable chunked causal/windowed/DSA attention with per-head learnable sink logit."""
        bsz, seqlen, n_heads, _ = q.shape
        dev = q.device
        sink = self.learnable_sink_param.float().view(1, n_heads, 1, 1)
        scale = self.softmax_scale
        win = self.sliding_window

        q_chunk = 256
        # H_out differentiates a full row. Recompute each query chunk separately so the graph
        # never retains the score and softmax matrices for every chunk at once.
        recompute = q.is_cuda and torch.is_grad_enabled() and q.requires_grad
        out_chunks = []
        for q0 in range(0, seqlen, q_chunk):
            q1 = min(q0 + q_chunk, seqlen)
            k0 = max(0, q0 - win + 1) if (win > 0 and sel_mask is None) else 0
            k1 = q1
            qb = q[:, q0:q1]
            kb = k[:, k0:k1]
            vb = v[:, k0:k1]
            if sel_mask is not None:
                m = sel_mask[:, q0:q1, k0:k1].unsqueeze(1)
            else:
                qp = torch.arange(q0, q1, device=dev)[:, None]
                kp = torch.arange(k0, k1, device=dev)[None, :]
                m = kp <= qp
                if win > 0:
                    m = m & (qp - kp < win)
                m = m.view(1, 1, q1 - q0, k1 - k0)
            args = (qb, kb, vb, sink, m, scale)
            out = (checkpoint(self._attend_chunk, *args, use_reentrant=False, preserve_rng_state=False)
                   if recompute else self._attend_chunk(*args))
            out_chunks.append(out)
        return torch.cat(out_chunks, dim=1) if len(out_chunks) > 1 else out_chunks[0]

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape

        # Call all projections sharing input `x` consecutively so HessianHooks groups them cleanly.
        q_a = self.q_a_proj(x)
        kv_a = self.kv_a_proj_with_mqa(x)
        gate_logits = self.linear_gate(x)
        if self.compressed_indexer is not None:
            ik_raw = self.compressed_indexer.token_key_projection(x)
            idx_w = self.compressed_indexer.head_weight_projection(x)
        else:
            ik_raw = idx_w = None

        # Query path (q_b_proj and indexer.query_projection share `qr` consecutively)
        qr = self.q_a_layernorm(q_a)
        del q_a
        q = self.q_b_proj(qr).view(bsz, seqlen, self.num_heads, self.qk_head_dim)
        q_idx_raw = self.compressed_indexer.query_projection(qr) if self.compressed_indexer is not None else None
        del qr
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_full = torch.cat([q_nope, _apply_rotary_emb(q_pe, freqs_cis)], dim=-1)
        del q, q_nope, q_pe

        # Key/value path
        c_kv, k_pe = kv_a.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        del kv_a
        c_kv = self.kv_a_layernorm(c_kv)
        k_pe = _apply_rotary_emb(k_pe.unsqueeze(2), freqs_cis)
        kv = self.kv_b_proj(c_kv).view(bsz, seqlen, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
        del c_kv
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_full = torch.cat([k_nope, k_pe.expand(-1, -1, self.num_heads, -1)], dim=-1)
        del kv, k_nope, k_pe

        sel_mask = (
            self.compressed_indexer.select_mask(q_idx_raw, ik_raw, idx_w, freqs_cis)
            if self.compressed_indexer is not None
            else None
        )
        del q_idx_raw, ik_raw, idx_w

        attn_out = self._attend_with_sinks(q_full, k_full, v, sel_mask)
        del q_full, k_full, v, sel_mask
        attn_out = attn_out.reshape(bsz, seqlen, self.num_heads * self.v_head_dim)
        attn_gated = (attn_out.float() * torch.sigmoid(gate_logits.float())).to(attn_out.dtype)
        del attn_out, gate_logits
        return self.post_proj_norm(self.o_proj(attn_gated))


class HyV4FlashDenseMLP(nn.Module):
    """Dense SwiGLU MLP with post-norm (layer 0; unclamped)."""

    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        inter = int(tc.intermediate_size)
        eps = float(getattr(tc, "rms_norm_eps", 1e-5))
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)
        self.post_fc2_norm = HyV4FlashRMSNorm(d, eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        return self.post_fc2_norm(self.down_proj((F.silu(g.float()) * u.float()).to(x.dtype)))


class HyV4FlashTopKRouter(nn.Module):
    """Sigmoid + expert correction bias top-k router (matches ``sigmoid_bias_group_topk_scaled``)."""

    def __init__(self, tc):
        super().__init__()
        self.dim = int(tc.hidden_size)
        self.num_experts = int(tc.n_routed_experts)
        self.top_k = int(tc.num_experts_per_tok)
        self.n_group = int(getattr(tc, "n_group", 1))
        self.topk_group = int(getattr(tc, "topk_group", 1))
        self.norm_topk_prob = bool(getattr(tc, "norm_topk_prob", True))
        self.routed_scaling_factor = float(getattr(tc, "routed_scaling_factor", 1.0))
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.dim))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        x = hidden_states.reshape(-1, self.weight.shape[1])
        logits = F.linear(x.float(), self.weight.float())
        scores = logits.sigmoid()
        choice = scores + self.e_score_correction_bias.float()
        if self.n_group > 1:
            g = choice.view(choice.shape[0], self.n_group, -1)
            keep = topk_lowest(g.topk(2, dim=-1)[0].sum(-1), self.topk_group)[1]
            gm = torch.zeros(g.shape[:2], dtype=torch.bool, device=g.device).scatter_(1, keep, True)
            choice = choice.masked_fill(~gm.repeat_interleave(g.shape[2], dim=1), float("-inf"))
        idx = topk_lowest(choice, self.top_k)[1]
        val = scores.gather(1, idx)
        if self.norm_topk_prob:
            val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, val * self.routed_scaling_factor, idx


class HyV4FlashSharedExperts(nn.Module):
    """Unclamped SwiGLU shared expert running at full hidden width."""

    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        inter = int(tc.moe_intermediate_size) * int(getattr(tc, "n_shared_experts", 1))
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        return self.down_proj((F.silu(g.float()) * u.float()).to(x.dtype))


class HyV4FlashExperts(nn.Module):
    """Fused routed experts [E, 2*I, latent] + [E, latent, I] with clamped SwiGLU."""

    def __init__(self, tc):
        super().__init__()
        self.num_experts = int(tc.n_routed_experts)
        latent = int(getattr(tc, "routed_expert_hidden_size", tc.hidden_size))
        inter = int(tc.moe_intermediate_size)
        self.swiglu_limit = float(getattr(tc, "swiglu_limit", 10.0) or 0.0)
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * inter, latent))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, latent, inter))
        self.act_fn = F.silu

    def _apply_gate(self, gu: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() and gu.ndim == 2 and gu.shape[0] > 32768:
            n, i2 = gu.shape
            out = torch.empty((n, i2 // 2), dtype=gu.dtype, device=gu.device)
            lim = self.swiglu_limit
            for r0 in range(0, n, 32768):
                r1 = min(n, r0 + 32768)
                g, u = gu[r0:r1].chunk(2, dim=-1)
                gf, uf = g.float(), u.float()
                if lim > 0:
                    gf.clamp_(max=lim)
                    uf.clamp_(min=-lim, max=lim)
                out[r0:r1] = (F.silu(gf).mul_(uf)).to(gu.dtype)
            return out
        g, u = gu.chunk(2, dim=-1)
        gf, uf = g.float(), u.float()
        if self.swiglu_limit > 0:
            gf = gf.clamp(max=self.swiglu_limit)
            uf = uf.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return (F.silu(gf) * uf).to(gu.dtype)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return grouped_experts_forward(self, hidden_states, top_k_index, top_k_weights)


class HyV4FlashMoE(nn.Module):
    """Bottlenecked latent MoE with shared expert and ``combine_output_norm``."""

    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        latent = int(getattr(tc, "routed_expert_hidden_size", d))
        eps = float(getattr(tc, "rms_norm_eps", 1e-5))
        self.latent_size = latent
        self.gate = HyV4FlashTopKRouter(tc)
        self.routed_expert_down_proj = nn.Linear(d, latent, bias=False)
        self.experts = HyV4FlashExperts(tc)
        self.routed_expert_up_proj = nn.Linear(latent, d, bias=False)
        self.shared_experts = HyV4FlashSharedExperts(tc)
        self.combine_output_norm = HyV4FlashRMSNorm(d, eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, d = x.shape
        # Projections consuming `x` run consecutively so HessianHooks groups them cleanly.
        sh_g = self.shared_experts.gate_proj(x)
        sh_u = self.shared_experts.up_proj(x)
        routed_in = self.routed_expert_down_proj(x)

        shared = self.shared_experts.down_proj((F.silu(sh_g.float()) * sh_u.float()).to(x.dtype))
        _, topk_weights, topk_indices = self.gate(x.reshape(-1, d))
        routed_lat = self.experts(routed_in.reshape(-1, self.latent_size), topk_indices, topk_weights)
        routed = self.routed_expert_up_proj(routed_lat.view(bsz, seqlen, self.latent_size))
        return self.combine_output_norm(routed + shared)


class HyV4FlashEngram(nn.Module):
    """Hy4-flash Engram layer with host-gathered n-gram rows injected via ``set_precomputed``."""

    def __init__(self, tc, layout: _HyV4EngramLayout):
        super().__init__()
        self.dim = int(tc.hidden_size)
        self.hc_mult = int(getattr(tc, "hc_mult", 4))
        self.n_cols = layout.n_cols
        self.head_dim = layout.head_dim
        self.ple_dim = layout.total_embed_dim
        self.eps = ENGRAM_NORM_EPS
        self.clamp_value = 1e-6

        self.lookup_per_head_norms = nn.ModuleList(
            [HyV4FlashRMSNorm(self.head_dim, self.eps) for _ in range(self.n_cols)]
        )
        self.key_projs = nn.ModuleList(
            [nn.Linear(self.ple_dim, self.dim, bias=True) for _ in range(self.hc_mult)]
        )
        self.value_proj = nn.Linear(self.ple_dim, self.dim, bias=True)
        self.norm_key = nn.ModuleList([HyV4FlashRMSNorm(self.dim, self.eps) for _ in range(self.hc_mult)])
        self.norm_query = nn.ModuleList([HyV4FlashRMSNorm(self.dim, self.eps) for _ in range(self.hc_mult)])
        self.unified_pre_gamma = nn.Parameter(torch.ones(self.dim))
        self.unified_per_hc_scales = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.dim)) for _ in range(self.hc_mult)]
        )
        self._tls = threading.local()

    def set_precomputed(self, emb: torch.Tensor | None, keep_mask: torch.Tensor | None = None) -> None:
        self._tls.precomputed = emb
        self._tls.keep_mask = keep_mask

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        pre = getattr(self._tls, "precomputed", None)
        if pre is None:
            raise RuntimeError("Hy4-flash Engram precomputed host lookup was not set (run_layer needs token ids)")
        keep = getattr(self._tls, "keep_mask", None)
        bsz, seqlen, hc, d = h.shape
        raw = pre.to(device=h.device, dtype=h.dtype)  # [B, S, n_cols, head_dim]
        if torch.is_grad_enabled():
            raw = raw.requires_grad_(True)

        # Per-head RMSNorm on each looked-up row
        head_w = torch.stack([m.weight.float() for m in self.lookup_per_head_norms], dim=0)  # [n_cols, head_dim]
        rf = raw.float()
        emb = (rf * torch.rsqrt(rf.square().mean(dim=-1, keepdim=True) + self.eps) * head_w.view(1, 1, self.n_cols, self.head_dim))
        emb = emb.reshape(bsz, seqlen, self.ple_dim).to(h.dtype)

        # Project keys and value consecutively on the exact same `emb` tensor for HessianHooks grouping
        keys = torch.stack([proj(emb) for proj in self.key_projs], dim=2)  # [B, S, H, D]
        value = self.value_proj(emb)                                       # [B, S, D]

        # Key/query per-stream RMSNorms + signed-sqrt dot gate
        k_norm = torch.stack([self.norm_key[i](keys[:, :, i]) for i in range(hc)], dim=2).float()
        q_norm = torch.stack([self.norm_query[i](h[:, :, i]) for i in range(hc)], dim=2).float()
        dot = (q_norm * k_norm).sum(dim=-1) * (self.dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))  # [B, S, H]

        # Value RMSNorm scaled by unified_pre_gamma + per-stream additive branch scales
        vf = value.float()
        signal = vf * torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + self.eps) * self.unified_pre_gamma.float()
        branch = torch.stack([s.float() for s in self.unified_per_hc_scales], dim=0).view(1, 1, hc, d)
        delta = (gate.unsqueeze(-1) + branch) * signal.unsqueeze(2)

        if keep is not None:
            km = keep.to(device=h.device, dtype=torch.float32).view(bsz, seqlen, 1, 1)
            delta = delta * km
        return (h.float() + delta).to(h.dtype)


class HyV4FlashBlock(nn.Module):
    def __init__(self, tc, layer_id: int, is_sliding: bool, is_dense_mlp: bool, engram_layout: _HyV4EngramLayout | None):
        super().__init__()
        self.layer_id = int(layer_id)
        self.dim = int(tc.hidden_size)
        self.hc_mult = int(getattr(tc, "hc_mult", 4))
        self.rms_norm_eps = float(getattr(tc, "rms_norm_eps", 1e-5))
        self.hc_eps = float(getattr(tc, "hc_eps", 1e-6))
        self.hc_magnitude = float(getattr(tc, "hc_magnitude", 2.0))

        self.engram_layer = (
            HyV4FlashEngram(tc, engram_layout)
            if (engram_layout is not None and self.layer_id in engram_layout.layer_ids)
            else None
        )
        self.hc_attn_layer = HyV4FlashHCLayer(self.dim, self.hc_mult, self.rms_norm_eps, self.hc_eps, self.hc_magnitude)
        self.input_layernorm = HyV4FlashRMSNorm(self.dim, self.rms_norm_eps)
        self.self_attn = HyV4FlashAttention(tc, self.layer_id, is_sliding=is_sliding)

        self.hc_mlp_layer = HyV4FlashHCLayer(self.dim, self.hc_mult, self.rms_norm_eps, self.hc_eps, self.hc_magnitude)
        self.post_attention_layernorm = HyV4FlashRMSNorm(self.dim, self.rms_norm_eps)
        self.mlp = HyV4FlashDenseMLP(tc) if is_dense_mlp else HyV4FlashMoE(tc)

    def forward(self, h: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        if self.engram_layer is not None:
            h = self.engram_layer(h)

        residual = h
        x_in, attn_post = self.hc_attn_layer.pre(h)
        y_attn = self.self_attn(self.input_layernorm(x_in), freqs_cis)
        h = self.hc_attn_layer.post(y_attn, residual, attn_post)

        residual = h
        x_in, mlp_post = self.hc_mlp_layer.pre(h)
        y_mlp = self.mlp(self.post_attention_layernorm(x_in))
        h = self.hc_mlp_layer.post(y_mlp, residual, mlp_post)
        return h


# ---------------------------------------------------------------------------------------------------- Model Adapter
@register_family("hy_v4_flash")
class HyV4FlashArch(BaseArch):
    """Tencent Hy4-flash streaming adapter (4-stream IHC carry ``W = hc_mult * D``, host Engram, latent MoE)."""

    CODE_PATH = "hy_v4_flash"

    _FP32_PARAMS = frozenset({
        "hc_attn_layer.hc_pre.hc_base",
        "hc_attn_layer.hc_pre.hc_fn",
        "hc_attn_layer.hc_pre.hc_scale",
        "hc_mlp_layer.hc_pre.hc_base",
        "hc_mlp_layer.hc_pre.hc_fn",
        "hc_mlp_layer.hc_pre.hc_scale",
        "self_attn.learnable_sink_param",
        "self_attn.compressed_indexer.intra_group_ape",
        "self_attn.compressed_indexer.key_gate_projection.weight",
        "self_attn.compressed_indexer.key_value_projection.weight",
        "self_attn.compressed_indexer.key_norm.weight",
        "mlp.gate.e_score_correction_bias",
    })

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):
        self.path = Path(path)
        self.dev, self.dtype = device, dtype
        self.st = st = settings or for_model(path)
        self.ck = Checkpoint(path)
        cfg_raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        self.model_type = cfg_raw.get("model_type")
        if self.model_type not in st.model_types or st.arch["code_path"] != self.CODE_PATH:
            raise ValueError(f"{path}: model_type {self.model_type!r} is not a Hy4-flash model")
        tc_dict = cfg_raw.get("text_config") if isinstance(cfg_raw.get("text_config"), dict) else cfg_raw
        self.tc = types.SimpleNamespace(**tc_dict)
        self.M = None
        self.Layer = HyV4FlashBlock
        self.Norm = HyV4FlashRMSNorm
        self.Rot = None
        self.n_layers = int(self.tc.num_hidden_layers)
        self.D = int(self.tc.hidden_size)
        self.hc_mult = int(getattr(self.tc, "hc_mult", 4))
        self.W = self.hc_mult * self.D
        self.moe = True
        self.tied = bool(cfg_raw.get("tie_word_embeddings", False) or getattr(self.tc, "tie_word_embeddings", False))

        first_k_dense = int(getattr(self.tc, "first_k_dense_replace", 1))
        mlp_types = getattr(self.tc, "mlp_layer_types", None)
        if mlp_types is not None:
            self._mlp_types = list(mlp_types)
        else:
            self._mlp_types = ["dense" if i < first_k_dense else "sparse" for i in range(self.n_layers)]

        self.head_name = st.head_name if self.ck.has(st.head_name) else st.embedding_name
        if not self.ck.has(st.head_name) and not self.tied:
            raise KeyError(f"{path}: no {st.head_name} and config does not tie embeddings")
        # On <=24 GiB cards during FP32 auto_sensitivity, 512 routed experts (3.62B params/layer) exceed 15 GiB in FP32.
        # Keep the BF16 checkpoint weights of embed_tokens and fused routed experts in native BF16 (0 precision loss vs
        # BF16 checkpoint) while promoting per-expert slices and activations to FP32 on the fly.
        self._bf16_experts_for_fp32 = False
        if dtype == torch.float32 and torch.device(device).type == "cuda" and torch.cuda.is_available():
            try:
                _free_b, total_b = torch.cuda.mem_get_info(torch.device(device))
                n_exp = int(getattr(self.tc, "n_routed_experts", 0) or 0)
                inter = int(getattr(self.tc, "moe_intermediate_size", 0) or 0)
                lat = int(getattr(self.tc, "routed_expert_hidden_size", self.D) or self.D)
                exp_fp32_b = n_exp * 3 * inter * lat * 4
                if total_b > 0 and exp_fp32_b > int(total_b * 0.55):
                    self._bf16_experts_for_fp32 = True
            except Exception:
                pass
        embed_dt = torch.bfloat16 if self._bf16_experts_for_fp32 else dtype
        self.embed_w = self.ck.get(st.embedding_name).to(device, embed_dt)

        eps = float(getattr(self.tc, "rms_norm_eps", 1e-5))
        hc_eps = float(getattr(self.tc, "hc_eps", 1e-6))

        # Final IHC stream collapse (model.hc_head.*)
        hc_head = HyV4FlashHCHead(self.D, self.hc_mult, eps, hc_eps).to(device)
        p_hch = f"{st.prefix}hc_head."
        for attr in ("hc_head_base", "hc_head_fn", "hc_head_scale"):
            k = p_hch + attr
            if not self.ck.has(k):
                raise KeyError(f"{path}: missing final IHC tensor {k}")
            t = self.ck.get(k)
            p_param = getattr(hc_head, attr)
            if tuple(t.shape) != tuple(p_param.shape):
                raise ValueError(f"{path}: {k} shape {tuple(t.shape)} != {tuple(p_param.shape)}")
            p_param.data = t.to(device, torch.float32)
        self.hc_head = hc_head.eval().requires_grad_(False)

        norm = HyV4FlashRMSNorm(self.D, eps=eps).to(device)
        norm.weight.data = self.ck.get(st.final_norm_name).to(device, dtype)
        self.norm = norm.eval().requires_grad_(False)

        self.engram_layout = _HyV4EngramLayout.from_cfg(self.tc, cfg_raw)
        self.engram_hasher = (
            _HyV4EngramHasher(self.tc, self.engram_layout, self.ck, self.layer_prefix)
            if self.engram_layout is not None
            else None
        )
        self._engram_row_cache: dict[int, tuple[dict[int, int], np.ndarray]] = {}
        self._freqs_cache: dict[tuple[int, bool], torch.Tensor] = {}
        self.check_layer_types()

    @property
    def layer_types(self) -> list[str]:
        lt = getattr(self.tc, "layer_types", None)
        if lt:
            return list(lt)
        return [self.st.arch["default_layer_type"]] * self.n_layers

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W, hc_mult=self.hc_mult)
        return d

    def moe_block(self, layer):
        """Return ``layer.mlp.experts`` directly so ``hout.py`` captures the latent-width routed gradient."""
        return self.experts(layer)

    def _rope_theta_for(self, is_sliding: bool) -> float:
        rp = getattr(self.tc, "rope_parameters", None) or {}
        if is_sliding:
            params = rp.get("sliding_attention") or {}
            return float(params.get("rope_theta", 10000.0))
        params = rp.get("deepseek_sparse_attention") or rp.get("indexed_attention") or {}
        return float(params.get("rope_theta", 10000000.0))

    def _freqs_for(self, seqlen: int, is_sliding: bool) -> torch.Tensor:
        key = (seqlen, is_sliding)
        if key not in self._freqs_cache:
            rd = int(getattr(self.tc, "swa_qk_rope_head_dim", self.tc.qk_rope_head_dim) if is_sliding else self.tc.qk_rope_head_dim)
            base = self._rope_theta_for(is_sliding)
            self._freqs_cache[key] = _precompute_freqs_cis(rd, seqlen, base, self.dev)
        return self._freqs_cache[key]

    def _read_engram_rows(self, layer_id: int, uniq: np.ndarray) -> np.ndarray:
        name = f"{self.layer_prefix(layer_id)}engram_layer.multi_head_embedding.embedding.weight"
        bfp = self.ck.blockfp(name)
        if bfp is not None:
            uvals = bfp.values(rows=uniq)
        else:
            mm = self.ck.memmap(name)
            raw = np.array(mm[uniq])
            if self.ck.dtype(name) == "BF16":
                uvals = torch.from_numpy(raw).view(torch.bfloat16).float().numpy()
            else:
                uvals = raw.astype(np.float32, copy=False)
        if self.engram_layout.fp8_rows:
            uvals = _fp8_row_round_trip(uvals)
        return uvals

    def _gather_engram_rows(self, layer_id: int, hash_ids: np.ndarray) -> torch.Tensor:
        """Gather [B, S, n_cols, head_dim] float32 Engram embeddings on host (zero full-table load)."""
        flat = hash_ids.reshape(-1)
        cached = self._engram_row_cache.get(layer_id)
        if cached is not None:
            idx_map, table_vals = cached
            pos = np.fromiter((idx_map[int(i)] for i in flat), dtype=np.int64, count=flat.size)
            vals = table_vals[pos]
        else:
            uniq, inv = np.unique(flat, return_inverse=True)
            vals = self._read_engram_rows(layer_id, uniq)[inv]
        bsz, seqlen, n_cols = hash_ids.shape
        return torch.from_numpy(vals.reshape(bsz, seqlen, n_cols, self.engram_layout.head_dim))

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes: int | None = None):
        """Preload unique Engram table rows for ``layers`` over calibration token batches on host."""
        if self.engram_layout is None or self.engram_hasher is None or not ids_list:
            yield
            return
        engram_layers = [int(l) for l in layers if int(l) in self.engram_layout.layer_ids]
        if not engram_layers:
            yield
            return
        added = []
        try:
            for l in engram_layers:
                if l in self._engram_row_cache:
                    continue
                uniq_parts = [np.unique(self.engram_hasher.hash_layer(ids, l)[0]) for ids in ids_list if ids is not None]
                if not uniq_parts:
                    continue
                uniq = np.unique(np.concatenate(uniq_parts))
                uvals = self._read_engram_rows(l, uniq)
                self._engram_row_cache[l] = ({int(r): i for i, r in enumerate(uniq)}, uvals)
                added.append(l)
            yield
        finally:
            for l in added:
                self._engram_row_cache.pop(l, None)

    def new_layer(self, l: int) -> nn.Module:
        is_sliding = _is_sliding_layer_type(self.layer_types[l])
        is_dense = self._mlp_types[l] == "dense"
        return HyV4FlashBlock(self.tc, l, is_sliding=is_sliding, is_dense_mlp=is_dense, engram_layout=self.engram_layout)

    def read_layer(self, l: int, pool=None, *, skip_routed_experts=False) -> dict:
        p = self.layer_prefix(l)
        # Skip giant host-side Engram table and CPU lookup_table (handled host-side in _HyV4EngramHasher).
        skip_suffixes = ("engram_layer.multi_head_embedding.embedding.weight", "engram_layer.lookup_table")
        names = [k for k in self.layer_names(l) if not k.endswith(skip_suffixes)]
        if skip_routed_experts:
            names = [k for k in names if not k.startswith(p + "mlp.experts.")]
        got = self.ck.get_many(names, pool) if pool is not None else [self.ck.get(k) for k in names]
        return {k[len(p) :]: t for k, t in zip(names, got)}

    def build_layer(self, l: int, raw: dict | None = None, *, skip_routed_experts=False) -> nn.Module:
        from fitq.convert.arch import set_module_tensor

        raw = self.read_layer(l, self.read_pool, skip_routed_experts=skip_routed_experts) if raw is None else raw
        with torch.device("meta"):
            layer = self.new_layer(l)
        params = dict(layer.named_parameters()) | dict(layer.named_buffers())
        filled = set()
        for name, t in raw.items():
            if name not in params:
                raise KeyError(f"layer {l}: checkpoint tensor {name} is not a parameter of {type(layer).__name__}")
            p = params[name]
            if tuple(p.shape) != tuple(t.shape):
                raise ValueError(f"layer {l}: {name} shape {tuple(t.shape)} != module {tuple(p.shape)}")
            if name in self._FP32_PARAMS:
                target_dt = torch.float32
            elif self._bf16_experts_for_fp32 and name in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
                target_dt = torch.bfloat16
            else:
                target_dt = self.dtype
            set_module_tensor(layer, name, t.to(self.dev, target_dt))
            filled.add(name)
        missing = [n for n, _ in layer.named_parameters() if n not in filled
                   and not (skip_routed_experts and n.startswith("mlp.experts."))]
        if missing:
            raise KeyError(f"layer {l}: parameters without a checkpoint tensor: {missing}")
        refuse_empty_buffers(layer, f"layer {l}", filled)
        layer.eval().requires_grad_(False)
        ex = self.experts(layer)
        if ex is not None and not skip_routed_experts:
            ex.forward = grouped_experts_forward.__get__(ex)
            pin_router(self.router(layer), self.st.arch["routers"])
            ex.fitq_blocks = self.expert_blocks(l)
        self.patch_layer(layer, l)
        return layer

    def build_dense_rounding_layer(self, l: int) -> nn.Module:
        """Materialize the dense weights for rounding from captured statistics, without the routed expert banks."""
        return self.build_layer(l, skip_routed_experts=True)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        e = F.embedding(ids.to(self.dev), self.embed_w)  # [B, S, D]
        if e.dtype != self.dtype:
            e = e.to(self.dtype)
        return e.unsqueeze(2).repeat(1, 1, self.hc_mult, 1).flatten(2)

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        if layer.engram_layer is not None:
            if ids is None:
                raise ValueError(f"layer {l} (Engram): run_layer needs token ids [B, S]")
            hids, keep_np = self.engram_hasher.hash_layer(ids, l)
            emb = self._gather_engram_rows(l, hids)
            layer.engram_layer.set_precomputed(emb, torch.from_numpy(keep_np))
        h = x.unflatten(-1, (self.hc_mult, self.D))
        freqs = self._freqs_for(seqlen, is_sliding=layer.self_attn.is_sliding)
        try:
            h_out = layer(h, freqs)
        finally:
            if layer.engram_layer is not None:
                layer.engram_layer.set_precomputed(None, None)
        return h_out.flatten(2)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        h = x.to(self.dev).unflatten(-1, (self.hc_mult, self.D))
        return self.norm(self.hc_head(h))

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return F.linear(h.float(), W.float())
