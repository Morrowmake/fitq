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
    ``ple_cache`` (``HostTableCache``) so the ~127 GB tables never enter VRAM.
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
import types
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fitq.convert.ckpt import Checkpoint
from fitq.convert.families._common import (
    HostTableCache,
    RMSNormFP32,
    ThreadLocalSlot,
    apply_rotary_emb_pairs,
    engram_hash_ngrams,
    engram_ngram_multipliers,
    fill_module,
    grouped_experts_forward,
    precompute_freqs_cis,
    read_ckpt_rows_f32,
    read_layer_tensors,
    topk_lowest,
)
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.registry import register_family

# Reference Engram RMSNorm leaves eps unset (PyTorch fp32 machine epsilon).
ENGRAM_NORM_EPS = 1.1920929e-07


# ---------------------------------------------------------------------------------------------------- Pure-PyTorch primitives
def _precompute_freqs_cis(dim: int, seqlen: int, base: float, device) -> torch.Tensor:
    return precompute_freqs_cis(dim, seqlen, base, device)


_apply_rotary_emb = apply_rotary_emb_pairs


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
            self.multipliers[lid] = engram_ngram_multipliers(
                layout.seed + 10007 * (lid + 1), layout.max_ngram_size, comp_vocab
            )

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

        row_ids = engram_hash_ngrams(
            comp, pad_val, self.layout.max_ngram_size,
            self.multipliers[layer_id], self.primes[layer_id], self.offsets[layer_id],
        )
        return row_ids, keep


# ---------------------------------------------------------------------------------------------------- Layer modules
class HyV4FlashRMSNorm(RMSNormFP32):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__(dim, eps=eps, use_fused=False)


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
            out = (
                checkpoint(self._attend_chunk, *args, use_reentrant=False, preserve_rng_state=False)
                if recompute
                else self._attend_chunk(*args)
            )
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
        self._slot = ThreadLocalSlot()

    def set_precomputed(self, emb: torch.Tensor | None, keep_mask: torch.Tensor | None = None) -> None:
        self._slot._tls.val = (emb, keep_mask) if emb is not None else None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        packed = self._slot.get()
        if packed is None:
            raise RuntimeError("Hy4-flash Engram precomputed host lookup was not set (run_layer needs token ids)")
        pre, keep = packed
        bsz, seqlen, hc, d = h.shape
        raw = pre.to(device=h.device, dtype=h.dtype)  # [B, S, n_cols, head_dim]
        if torch.is_grad_enabled():
            raw = raw.requires_grad_(True)

        # Per-head RMSNorm on each looked-up row
        head_w = torch.stack([m.weight.float() for m in self.lookup_per_head_norms], dim=0)  # [n_cols, head_dim]
        rf = raw.float()
        emb = rf * torch.rsqrt(rf.square().mean(dim=-1, keepdim=True) + self.eps) * head_w.view(1, 1, self.n_cols, self.head_dim)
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


class _DFlyAttention(HyV4FlashAttention):
    """Block-local causal attention. FITQ's MTP stream has no recalled target KV."""

    def __init__(self, tc, stage, slots):
        super().__init__(tc, stage, is_sliding=False)
        self.compressed_indexer = None
        self.slots = slots

    def _attend_with_sinks(self, q, k, v, sel_mask):
        # Preserve the [B, S-1] token layout for every linear hook, including a short last block.
        b, n = q.shape[:2]
        pad = -n % self.slots

        def blocks(t):
            return F.pad(t, (0, 0, 0, 0, 0, pad)).reshape(-1, self.slots, *t.shape[2:])

        out = super()._attend_with_sinks(blocks(q), blocks(k), blocks(v), None)
        return out.reshape(b, n + pad, *out.shape[2:])[:, :n]


class _DFlyLayer(nn.Module):
    def __init__(self, tc, stage, slots):
        super().__init__()
        self.input_layernorm = HyV4FlashRMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.post_attention_layernorm = HyV4FlashRMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.self_attn = _DFlyAttention(tc, stage, slots)
        self.mlp = HyV4FlashDenseMLP(tc)
        self.mlp.post_fc2_norm = nn.Identity()

    def forward(self, x, freqs):
        x = x + self.self_attn(self.input_layernorm(x), freqs)
        return x + self.mlp(self.post_attention_layernorm(x))


class _DFly21(nn.Module):
    """Teacher-forced calibration of DFly2.1 using disjoint anchor + mask proposals.

    The shared MTP stream supplies the final target states and token ids only. Use
    block-local attention (no target-layer KV recall) and the true preceding token
    for logit correction. This is a calibration surrogate, not speculative decoding.
    """

    def __init__(self, tc, cfg):
        super().__init__()
        d, eps = tc.hidden_size, cfg["dfly_rms_norm_eps"]
        self.slots = cfg["dfly_block_size"] - 1
        self.mask_id = cfg["dfly_mask_token_id"]
        if (cfg["dfly_mtp_fusion"] != "fuse012" or not cfg["dfly_sample_from_anchor"]
                or not cfg["dfly_attn_causal"] or not cfg["dfly_attn_post_proj_norm"]
                or cfg["dfly_mlp_type"] != "dense" or cfg["dfly_enable_ihc"] or cfg["dfly_has_own_lm_head"]
                or cfg["dfly_enable_hidden_correction"] or not cfg["dfly_confidence_head_with_lc"]
                or self.slots < 3 or self.slots != cfg["dfly_logit_correction_num_slots"]):
            raise ValueError("Unsupported DFly2.1 drafting configuration")
        dt = types.SimpleNamespace(**dict(vars(tc), rms_norm_eps=eps, intermediate_size=cfg["dfly_intermediate_size"]))
        self.depth = cfg["dfly_num_hidden_layers"]
        for stage in range(self.depth):
            self.add_module(str(stage), _DFlyLayer(dt, stage, self.slots))
        self.final_norm = HyV4FlashRMSNorm(d, eps)
        f = self.mtp_fusion = nn.Module()
        f.enorm, f.hnorm = HyV4FlashRMSNorm(d, eps), HyV4FlashRMSNorm(d, eps)
        f.eh_proj = nn.Linear(2 * d, d, bias=False)
        for key in ("gate", "gate1", "gate2"):
            f.register_parameter(key, nn.Parameter(torch.empty(d)))
        c = self.logit_correction = nn.Module()
        rank, width = cfg["dfly_logit_correction_rank"], cfg["dfly_logit_correction_intermediate_size"]
        c.hidden_norm, c.embed_norm = HyV4FlashRMSNorm(d, eps), HyV4FlashRMSNorm(d, eps)
        c.gate_proj = nn.Linear(2 * d, width, bias=False)
        c.up_proj = nn.Linear(2 * d, width, bias=False)
        c.down_proj = nn.Linear(width, rank, bias=False)
        c.slot_scale = nn.Parameter(torch.empty(self.slots))
        # Keep the vocabulary projection and confidence head exact. The former would
        # require a vocab-square H_out and the latter does not contribute to logits.
        c.out_proj = nn.Module()
        c.out_proj.weight = nn.Parameter(torch.empty(tc.vocab_size, rank))
        self.confidence_head = nn.Module()
        self.confidence_head.proj = nn.Module()
        self.confidence_head.proj.weight = nn.Parameter(torch.empty(1, d + rank))
        self.confidence_head.proj.bias = nn.Parameter(torch.empty(1))

    def forward(self, h, ids, embed_w, freqs):
        prev = F.embedding(ids[:, 1:], embed_w)
        pos = torch.arange(prev.shape[1], device=h.device)
        slot = pos % self.slots
        anchor = pos - slot
        f = self.mtp_fusion
        # Repeat anchors to preserve FITQ's token masks on the fusion linear.
        joined = torch.cat((f.enorm(prev[:, anchor]), f.hnorm(h[:, anchor])), dim=-1)
        fused = f.eh_proj(joined)
        gates = torch.stack((f.gate, f.gate1, f.gate2))
        x = torch.where((slot == 0)[:, None], prev, embed_w[self.mask_id])
        x = x + fused * gates[slot.clamp_max(2)] * (slot < 3)[:, None]
        for stage in range(self.depth):
            x = self.get_submodule(str(stage))(x, freqs)
        hidden = self.final_norm(x)
        c = self.logit_correction
        joined = torch.cat((c.hidden_norm(hidden), c.embed_norm(prev)), dim=-1)
        gate, up = c.gate_proj(joined), c.up_proj(joined)
        low = c.down_proj((F.silu(gate.float()) * up.float()).to(x.dtype))
        return hidden, low * c.slot_scale[slot, None], c.out_proj.weight


# ---------------------------------------------------------------------------------------------------- Model Adapter
@register_family("hy_v4_flash")
class HyV4FlashArch(FamilyAdapter):
    """Tencent Hy4-flash streaming adapter (4-stream IHC carry ``W = hc_mult * D``, host Engram, latent MoE)."""

    CODE_PATH = "hy_v4_flash"
    expert_source_mmap_ok = True   # mlp.experts.{gate_up_proj,down_proj} are fused natively in the checkpoint
    _FP32_PARAMS = FP32_PARAMS = frozenset({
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

    def _load_config(self):
        cfg_raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        tc_dict = cfg_raw.get("text_config") if isinstance(cfg_raw.get("text_config"), dict) else cfg_raw
        return cfg_raw, cfg_raw.get("model_type"), types.SimpleNamespace(**tc_dict)

    def _import_transformers_module(self):
        return None

    def _resolve_classes(self) -> None:
        self.Layer, self.Norm, self.Rot = HyV4FlashBlock, HyV4FlashRMSNorm, None

    def _configure_text_config(self) -> None:
        if self.st.drafting:
            self.tc.dfly_num_hidden_layers = self.cfg["dfly_num_hidden_layers"]

    def _init_carry(self) -> None:
        self.hc_mult = int(getattr(self.tc, "hc_mult", 4))
        self.W = self.hc_mult * self.D
        first_k_dense = int(getattr(self.tc, "first_k_dense_replace", 1))
        mlp_types = getattr(self.tc, "mlp_layer_types", None)
        if mlp_types is not None:
            self._mlp_types = list(mlp_types)
        else:
            self._mlp_types = ["dense" if i < first_k_dense else "sparse" for i in range(self.n_layers)]
        self.engram_layout = _HyV4EngramLayout.from_cfg(self.tc, self.cfg)
        self.engram_hasher = (
            _HyV4EngramHasher(self.tc, self.engram_layout, self.ck, self.layer_prefix)
            if self.engram_layout is not None
            else None
        )
        self._engram_row_cache: dict[int, HostTableCache] = {}
        self._freqs_cache: dict[tuple[int, bool], torch.Tensor] = {}

    def _load_ends(self) -> None:
        st = self.st
        self.embed_w = self.ck.get(st.embedding_name).to(self.dev, self.dtype)
        eps = float(getattr(self.tc, "rms_norm_eps", 1e-5))
        hc_eps = float(getattr(self.tc, "hc_eps", 1e-6))

        # Final IHC stream collapse (model.hc_head.*)
        hc_head = HyV4FlashHCHead(self.D, self.hc_mult, eps, hc_eps).to(self.dev)
        p_hch = f"{st.prefix}hc_head."
        for attr in ("hc_head_base", "hc_head_fn", "hc_head_scale"):
            k = p_hch + attr
            if not self.ck.has(k):
                raise KeyError(f"{self.path}: missing final IHC tensor {k}")
            t = self.ck.get(k)
            p_param = getattr(hc_head, attr)
            if tuple(t.shape) != tuple(p_param.shape):
                raise ValueError(f"{self.path}: {k} shape {tuple(t.shape)} != {tuple(p_param.shape)}")
            p_param.data = t.to(self.dev, torch.float32)
        self.hc_head = hc_head.eval().requires_grad_(False)

        norm = HyV4FlashRMSNorm(self.D, eps=eps).to(self.dev)
        norm.weight.data = self.ck.get(st.final_norm_name).to(self.dev, self.dtype)
        self.norm = norm.eval().requires_grad_(False)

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

    def _read_engram_rows_np(self, layer_id: int, uniq: np.ndarray) -> np.ndarray:
        name = f"{self.layer_prefix(layer_id)}engram_layer.multi_head_embedding.embedding.weight"
        uvals = read_ckpt_rows_f32(self.ck, name, uniq)
        if self.engram_layout.fp8_rows:
            uvals = _fp8_row_round_trip(uvals)
        return uvals

    def _fetch_engram_rows(self, layer_id: int, uniq: np.ndarray) -> torch.Tensor:
        if uniq.size == 0:
            return torch.empty((0, self.engram_layout.head_dim), dtype=self.dtype)
        return torch.from_numpy(self._read_engram_rows_np(layer_id, uniq)).to(self.dtype)

    def _gather_engram_rows(self, layer_id: int, hash_ids: np.ndarray) -> torch.Tensor:
        """Gather [B, S, n_cols, head_dim] Engram embeddings on host (zero full-table load)."""
        bsz, seqlen, n_cols = hash_ids.shape
        cached = self._engram_row_cache.get(layer_id)
        if cached is not None:
            fetch_miss = None if cached.exact else (lambda miss: self._fetch_engram_rows(layer_id, miss))
            vals = cached.lookup(hash_ids, fetch_miss=fetch_miss)
            return vals.reshape(bsz, seqlen, n_cols, self.engram_layout.head_dim)
        uniq, inv = np.unique(hash_ids.reshape(-1), return_inverse=True)
        vals = self._read_engram_rows_np(layer_id, uniq)[inv]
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
        per_layer_budget = (
            max(1, int(max_bytes) // len(engram_layers))
            if (max_bytes is not None and int(max_bytes) > 0)
            else None
        )
        row_bytes = int(self.engram_layout.head_dim) * int(torch.empty((), dtype=self.dtype).element_size())
        added = []
        try:
            for l in engram_layers:
                if l in self._engram_row_cache:
                    continue
                parts = [self.engram_hasher.hash_layer(ids, l)[0].reshape(-1) for ids in ids_list if ids is not None]
                if not parts:
                    continue
                all_ids = np.concatenate(parts)
                self._engram_row_cache[l] = HostTableCache.build(
                    all_ids,
                    lambda u, _l=l: self._fetch_engram_rows(_l, u),
                    max_bytes=per_layer_budget,
                    row_bytes=row_bytes,
                )
                added.append(l)
            yield
        finally:
            for l in added:
                self._engram_row_cache.pop(l, None)

    def new_layer(self, l: int) -> nn.Module:
        is_sliding = _is_sliding_layer_type(self.layer_types[l])
        is_dense = self._mlp_types[l] == "dense"
        return HyV4FlashBlock(self.tc, l, is_sliding=is_sliding, is_dense_mlp=is_dense, engram_layout=self.engram_layout)

    def read_layer(
        self,
        l: int,
        pool=None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
    ) -> dict:
        p = self.layer_prefix(l)
        # Skip giant host-side Engram table and CPU lookup_table (handled host-side in _HyV4EngramHasher).
        skip_suffixes = ("engram_layer.multi_head_embedding.embedding.weight", "engram_layer.lookup_table")
        names = [k for k in self.layer_names(l) if not k.endswith(skip_suffixes)]
        if skip_names:
            names = [k for k in names if k not in skip_names]
        if skip_routed_experts:
            names = [k for k in names if not k.startswith(p + "mlp.experts.")]
            return read_layer_tensors(self.ck, p, names, pool=pool)
        shared_ex = self._try_open_shared_experts(l)
        if shared_ex is not None:
            names = [k for k in names if not k.startswith(p + "mlp.experts.")]
            raw = read_layer_tensors(self.ck, p, names, pool=pool)
            raw["_shared_experts"] = shared_ex
            return raw
        use_mmap = getattr(self, "expert_source", "copy") == "mmap"
        mm_sel = set(self.expert_tensor_names(p)) if use_mmap else ()
        if use_mmap and getattr(self, "_expert_source_auto", False):
            ck_blocks = getattr(self.ck, "blocks", ())
            if any(k in ck_blocks for k in mm_sel if k in names):
                mm_sel = ()
        return read_layer_tensors(self.ck, p, names, pool=pool, mmap_names=mm_sel)

    def build_layer(
        self,
        l: int,
        raw: dict | None = None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
        skip_params: set[str] | frozenset[str] | None = None,
    ) -> nn.Module:
        if skip_params:
            return super().build_layer(
                l, raw, skip_routed_experts=skip_routed_experts, skip_names=skip_names, skip_params=skip_params
            )
        if not skip_routed_experts:
            return super().build_layer(l, raw)
        raw = self.read_layer(l, self.read_pool, skip_routed_experts=True) if raw is None else raw
        with torch.device("meta"):
            layer = self.new_layer(l)
        pre_filled = set(self.expert_tensor_names(""))
        layer, _, _ = fill_module(self, layer, raw, f"layer {l}", plan_offload=False, pre_filled=pre_filled)
        self._bind_experts(layer, l, set(), None)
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

    def run_layer(
        self,
        layer: nn.Module,
        l: int,
        x: torch.Tensor,
        ids: torch.Tensor | None = None,
        app: int | None = None,
    ) -> torch.Tensor:
        _, seqlen, _ = x.shape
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

    def mtp_layer(self, m):
        return m

    @property
    def mtp_records(self):
        return -1, ""

    def build_mtp(self):
        pre = self.check_mtp()
        with torch.device("meta"):
            m = _DFly21(self.tc, self.cfg)
        raw = read_layer_tensors(self.ck, pre, self.ck.names(pre), pool=self.read_pool)
        return fill_module(self, m, raw, "MTP", plan_offload=False)[0]

    def run_mtp(self, m, h_final, ids):
        n = ids.shape[1] - 1
        if n < 1:
            raise ValueError("DFly2.1 calibration needs at least two tokens")
        freqs = self._freqs_for(m.slots, is_sliding=False)[torch.arange(n, device=self.dev) % m.slots]
        return m(h_final.to(self.dev, self.dtype), ids.to(self.dev), self.embed_w, freqs)

    def logits(self, h, W: torch.Tensor) -> torch.Tensor:
        if isinstance(h, tuple):
            hidden, low, out = h
            return F.linear(hidden.float(), W.float()) + F.linear(low.float(), out.float())
        return F.linear(h.float(), W.float())

    fp32_eval_logits = logits
