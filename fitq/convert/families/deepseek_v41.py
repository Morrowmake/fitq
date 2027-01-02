# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""DeepSeek-V4.1-Flash (``code_path = 'deepseek_v41'``) streaming adapter:
4-stream Sinkhorn hyper-connections, packed cross-layer KV/indexer carry stream,
host-side Engram n-gram lookup, grouped ``wo_a``, and 384-expert clamped SwiGLU MoE."""
from __future__ import annotations

import contextlib
import json
import os
import re
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import (
    CarryStreamLayout,
    HostTableCache,
    RMSNormFP32,
    ThreadLocalSlot,
    apply_rotary_emb_pairs,
    engram_hash_ngrams,
    engram_ngram_multipliers,
    fill_module,
    grouped_experts_forward,
    materialize_mxfp4_experts,
    next_prime,
    precompute_freqs_cis,
    read_ckpt_rows_f32,
    read_layer_tensors,
    stack_per_expert_tensors,
    topk_lowest,
)
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.registry import register_family, register_router
from fitq.convert.runtime.compat import bmm_f32


_MX_READ_CHUNK = 16


# ---------------------------------------------------------------------------------------------------- Pure-PyTorch primitives
def _precompute_freqs_cis(
    dim: int, seqlen: int, original_seq_len: int, base: float,
    factor: float, beta_fast: float, beta_slow: float, device,
) -> torch.Tensor:
    return precompute_freqs_cis(
        dim, seqlen, base, device,
        original_seq_len=original_seq_len, factor=factor, beta_fast=beta_fast, beta_slow=beta_slow,
    )


_apply_rotary_emb = apply_rotary_emb_pairs


def _hc_split_sinkhorn(
    mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor,
    hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, sc, ba = mixes.float(), hc_scale.float(), hc_base.float()
    pre = torch.sigmoid(m[..., :hc_mult] * sc[0] + ba[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(m[..., hc_mult : 2 * hc_mult] * sc[1] + ba[hc_mult : 2 * hc_mult])
    comb = (m[..., 2 * hc_mult :] * sc[2] + ba[2 * hc_mult :]).unflatten(-1, (hc_mult, hc_mult)).softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(max(0, sinkhorn_iters - 1)):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def _bmm_f32_chunked(a: torch.Tensor, b: torch.Tensor, *, max_batch: int = 65535) -> torch.Tensor:
    """Run ``bmm_f32(a, b)`` respecting CUDA batched GEMM ``gridDim.z <= 65535``."""
    nb = int(a.shape[0])
    if nb <= max_batch:
        return bmm_f32(a, b)
    out = torch.empty((nb, int(a.shape[1]), int(b.shape[2])), dtype=torch.float32, device=a.device)
    for i0 in range(0, nb, max_batch):
        i1 = min(nb, i0 + max_batch)
        out[i0:i1] = bmm_f32(a[i0:i1], b[i0:i1])
    return out


class _RowGatherFn(torch.autograd.Function):
    """Row-wise gather ``kv[b, flat_idx[b, m], :]`` avoiding head_dim-expanded deterministic gather_backward."""

    @staticmethod
    def forward(ctx, kv: torch.Tensor, flat_idx: torch.Tensor) -> torch.Tensor:
        bsz, kv_len, head_dim = kv.shape
        m_len = flat_idx.shape[1]
        ctx.kv_shape = (bsz, kv_len, head_dim)
        if bsz == 0 or m_len == 0:
            ctx.empty = True
            return kv.new_empty((bsz, m_len, head_dim))
        ctx.empty = False
        off = (torch.arange(bsz, device=kv.device, dtype=torch.long) * kv_len).unsqueeze(1)
        gidx = (flat_idx.to(dtype=torch.long) + off).reshape(-1)
        ctx.save_for_backward(gidx)
        return kv.reshape(bsz * kv_len, head_dim).index_select(0, gidx).view(bsz, m_len, head_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        bsz, kv_len, head_dim = ctx.kv_shape
        if ctx.empty:
            return grad_out.new_zeros((bsz, kv_len, head_dim)), None
        (gidx,) = ctx.saved_tensors
        g_flat = grad_out.reshape(-1, head_dim)
        if g_flat.dtype in (torch.float16, torch.bfloat16):
            out = torch.zeros((bsz * kv_len, head_dim), dtype=torch.float32, device=grad_out.device)
            out.index_add_(0, gidx, g_flat.float())
            return out.to(grad_out.dtype).view(bsz, kv_len, head_dim), None
        out = torch.zeros((bsz * kv_len, head_dim), dtype=grad_out.dtype, device=grad_out.device)
        out.index_add_(0, gidx, g_flat)
        return out.view(bsz, kv_len, head_dim), None


def _sparse_attn_chunk(
    q_c: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, idx_c: torch.Tensor, softmax_scale: float,
) -> torch.Tensor:
    bsz, q_len, n_heads, head_dim = q_c.shape
    k_sel = idx_c.shape[-1]
    valid = idx_c >= 0
    flat_idx = idx_c.clamp_min(0).long().reshape(bsz, q_len * k_sel)
    kv_sel = _RowGatherFn.apply(kv, flat_idx).view(bsz, q_len, k_sel, head_dim)
    nb = bsz * q_len
    q_3d = q_c.reshape(nb, n_heads, head_dim)
    kv_3d = kv_sel.reshape(nb, k_sel, head_dim)
    if kv_3d.dtype != q_3d.dtype:
        kv_3d = kv_3d.to(q_3d.dtype)
    need_grad = bool(torch.is_grad_enabled() and (q_c.requires_grad or kv.requires_grad or attn_sink.requires_grad))
    if not need_grad:
        scores = _bmm_f32_chunked(q_3d, kv_3d.transpose(1, 2)).view(bsz, q_len, n_heads, k_sel) * float(softmax_scale)
    else:
        scores = torch.bmm(q_3d.float(), kv_3d.float().transpose(1, 2)).view(bsz, q_len, n_heads, k_sel) * float(softmax_scale)
    valid_m = valid.unsqueeze(2)
    scores = scores.masked_fill(~valid_m, float("-inf"))
    row_max = scores.amax(dim=-1, keepdim=True).clamp_min(-1e30)
    exp_s = torch.where(valid_m, torch.exp(scores - row_max), torch.zeros_like(scores))
    sink_exp = torch.exp(attn_sink.float().view(1, 1, n_heads, 1) - row_max)
    probs = (exp_s / (exp_s.sum(dim=-1, keepdim=True) + sink_exp)).to(q_c.dtype)
    probs_3d = probs.reshape(nb, n_heads, k_sel)
    if not need_grad:
        return _bmm_f32_chunked(probs_3d, kv_3d).to(q_c.dtype).view(bsz, q_len, n_heads, head_dim)
    return torch.bmm(probs_3d, kv_3d).view(bsz, q_len, n_heads, head_dim)


def _sparse_attn_q_chunk(
    bsz: int, seqlen: int, n_heads: int, head_dim: int, k_sel: int, *, device=None, free_vram_override: int | None = None,
) -> int:
    """Choose query chunk length keeping ``_sparse_attn_chunk`` VRAM safe (512 MiB on <=24 GB, up to 2 GiB on >=48 GB)."""
    # Peak per query token across fwd/bwd: kv_sel (2B+4B) + scores/masked/exp_s (3*4B) + probs (2B) ~= bsz*k_sel*(6*D + 14*H).
    per_q = max(1, int(bsz) * int(k_sel) * (6 * int(head_dim) + 14 * int(n_heads)))
    target_b = 512 << 20
    free_b = free_vram_override
    if free_b is None and device is not None:
        try:
            dev_obj = torch.device(device)
            if dev_obj.type == "cuda" and torch.cuda.is_available():
                free_b = int(torch.cuda.mem_get_info(dev_obj)[0])
        except Exception:
            free_b = None
    if free_b is not None and free_b >= (28 << 30):
        target_b = max(512 << 20, min(2048 << 20, int(free_b) // 16))
    return max(1, min(int(seqlen), int(target_b // per_q)))


class _ChunkedSparseAttnFn(torch.autograd.Function):
    """Query-chunked sparse attention with O(q_chunk * k_sel * head_dim) VRAM in both fwd & bwd."""

    @staticmethod
    def forward(
        ctx, q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor, softmax_scale: float, q_chunk: int,
    ) -> torch.Tensor:
        seqlen = q.shape[1]
        out = torch.empty_like(q)
        with torch.no_grad():
            for s0 in range(0, seqlen, q_chunk):
                s1 = min(seqlen, s0 + q_chunk)
                out[:, s0:s1] = _sparse_attn_chunk(q[:, s0:s1], kv, attn_sink, topk_idxs[:, s0:s1], softmax_scale)
        ctx.save_for_backward(q, kv, attn_sink, topk_idxs)
        ctx.softmax_scale = float(softmax_scale)
        ctx.q_chunk = int(q_chunk)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, kv, attn_sink, topk_idxs = ctx.saved_tensors
        need_q, need_kv, need_sink = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        gq = torch.empty_like(q) if need_q else None
        gkv = torch.zeros_like(kv, dtype=torch.float32) if need_kv else None
        gsink = torch.zeros_like(attn_sink, dtype=torch.float32) if need_sink else None
        seqlen = q.shape[1]
        q_chunk = ctx.q_chunk
        scale = ctx.softmax_scale
        for s0 in range(0, seqlen, q_chunk):
            s1 = min(seqlen, s0 + q_chunk)
            q_c = q[:, s0:s1].detach().requires_grad_(need_q)
            kv_c = kv.detach().requires_grad_(need_kv)
            sink_c = attn_sink.detach().requires_grad_(need_sink)
            req = [t for t, flag in ((q_c, need_q), (kv_c, need_kv), (sink_c, need_sink)) if flag]
            if not req:
                continue
            with torch.enable_grad():
                o_c = _sparse_attn_chunk(q_c, kv_c, sink_c, topk_idxs[:, s0:s1], scale)
                grads = torch.autograd.grad(o_c, req, grad_out[:, s0:s1])
            gi = 0
            if need_q:
                gq[:, s0:s1] = grads[gi]
                gi += 1
            if need_kv:
                gkv.add_(grads[gi].float())
                gi += 1
            if need_sink:
                gsink.add_(grads[gi].float())
            del q_c, kv_c, sink_c, o_c, grads
        if gkv is not None and gkv.dtype != kv.dtype:
            gkv = gkv.to(kv.dtype)
        if gsink is not None and gsink.dtype != attn_sink.dtype:
            gsink = gsink.to(attn_sink.dtype)
        return gq, gkv, gsink, None, None, None


def _sparse_attn_pytorch(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float,
    *, q_chunk: int | None = None,
) -> torch.Tensor:
    bsz, seqlen, n_heads, head_dim = q.shape
    k_sel = topk_idxs.shape[-1]
    if k_sel == 0 or seqlen == 0:
        return torch.zeros_like(q)
    qc = (
        int(q_chunk)
        if (q_chunk is not None and int(q_chunk) > 0)
        else _sparse_attn_q_chunk(bsz, seqlen, n_heads, head_dim, k_sel, device=q.device)
    )
    if torch.is_grad_enabled() and (q.requires_grad or kv.requires_grad or attn_sink.requires_grad):
        # Always route autograd through _ChunkedSparseAttnFn (even when qc == seqlen) so saved-tensor count
        # stays invariant across gradient-checkpoint forward vs recomputation when live free VRAM fluctuates.
        return _ChunkedSparseAttnFn.apply(q, kv, attn_sink, topk_idxs, float(softmax_scale), qc)
    if qc >= seqlen:
        return _sparse_attn_chunk(q, kv, attn_sink, topk_idxs, float(softmax_scale))
    out = torch.empty_like(q)
    for s0 in range(0, seqlen, qc):
        s1 = min(seqlen, s0 + qc)
        out[:, s0:s1] = _sparse_attn_chunk(q[:, s0:s1], kv, attn_sink, topk_idxs[:, s0:s1], float(softmax_scale))
    return out


def _get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, device) -> torch.Tensor:
    end = torch.arange(seqlen, device=device).unsqueeze(1)
    idxs = (end - window_size + 1).clamp_min(0) + torch.arange(min(seqlen, window_size), device=device)
    return torch.where(idxs > end, -1, idxs).int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def _select_candidate_blocks(logits: torch.Tensor, compress_lens: torch.Tensor, topk_blocks: int, block_size: int) -> torch.Tensor:
    width = logits.size(-1)
    pad = (-width) % block_size
    scores = F.pad(logits, (0, pad), value=float("-inf")).unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == ((compress_lens - 1) // block_size), float("inf"))
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def _encode_topk_pair(
    idxs: torch.Tensor, index_topk: int, dtype: torch.dtype, *, max_valid_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seqlen, k_cur = idxs.shape
    padded = idxs.new_full((bsz, seqlen, index_topk), -1)
    if k_cur > 0:
        padded[:, :, :k_cur] = idxs[:, :, :index_topk]
    shifted = (padded + 1).clamp_min(0)
    # Skip synchronous GPU->CPU .item() stall when caller statically bounds max index < 16383
    if max_valid_index is None or int(max_valid_index) >= ((1 << 14) - 1):
        if int(shifted.max().item()) >= (1 << 14):
            raise ValueError(f"DeepSeek-V4.1 carry stream supports sequence lengths up to 16382 (got max index {int(padded.max().item())})")
    return (shifted & 0x7F).to(dtype), (shifted >> 7).to(dtype)


def _decode_topk_pair(lo: torch.Tensor, hi: torch.Tensor, k_eff: int) -> torch.Tensor:
    if k_eff <= 0:
        return torch.empty(lo.size(0), lo.size(1), 0, dtype=torch.int32, device=lo.device)
    # Values in [0, 127] are exact integers in BF16/FP16/FP32 -> direct int32 cast avoids FP32 round buffers
    return ((hi[:, :, :k_eff].to(torch.int32) << 7) | lo[:, :, :k_eff].to(torch.int32)) - 1


# ---------------------------------------------------------------------------------------------------- Engram host hash state
@dataclass(frozen=True)
class _EngramLayout:
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    n_heads: int
    head_dim: int

    @classmethod
    def from_tc(cls, tc) -> "_EngramLayout | None":
        layer_ids = tuple(getattr(tc, "engram_layer_ids", ()) or ())
        if not layer_ids:
            return None
        max_ngram_size = int(getattr(tc, "engram_max_ngram_size", 4))
        n_heads = int(getattr(tc, "engram_n_heads", 8))
        vocab_base = int(getattr(tc, "engram_vocab_size", 16000000))
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, cur = [], vocab_base - 1
                for _ in range(n_heads):
                    cur = next_prime(cur, seen)
                    seen.add(cur)
                    sizes.append(cur)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(int(x) for x in getattr(tc, "engram_num_embeddings", ())),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=int(getattr(tc, "engram_head_dim", 256)),
        )


class _EngramHasher:
    """Computes exact DeepSeek-V4.1 n-gram hash table indices on CPU from token ids."""

    def __init__(self, tc, layout: _EngramLayout, model_dir: Path):
        self.layout = layout
        vocab_size = int(tc.vocab_size)
        comp_vocab = int(getattr(tc, "engram_compressed_vocab_size", 0) or vocab_size)
        pad_tok = int(getattr(tc, "engram_pad_token_id", 2))
        if comp_vocab != vocab_size:
            tok_map = self._try_build_compressed_map(model_dir, comp_vocab)
            if tok_map is None:
                raise RuntimeError(
                    f"DeepSeek-V4.1 Engram requires a compressed token map "
                    f"(engram_compressed_vocab_size={comp_vocab} != vocab_size={vocab_size}) "
                    f"from {model_dir / 'tokenizer.json'}, but construction returned None; "
                    f"refusing to silently fall back to uncompressed token ids"
                )
        else:
            tok_map = np.arange(vocab_size, dtype=np.int64)
        self.token_map = tok_map
        self.pad_id = int(self.token_map[pad_tok]) if pad_tok < len(self.token_map) else 0
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        self.offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64)
        self.primes = np.array(layout.primes, dtype=np.int64)
        self.multipliers = np.stack([
            engram_ngram_multipliers(10007 * lid, layout.max_ngram_size, comp_vocab)
            for lid in layout.layer_ids
        ], axis=0)

    @staticmethod
    def _try_build_compressed_map(model_dir: Path, expected_vocab: int) -> np.ndarray:
        try:
            from tokenizers import Regex, Tokenizer, normalizers
        except Exception as e:
            raise RuntimeError(
                f"DeepSeek-V4.1 Engram compressed token map (expected_vocab={expected_vocab}) "
                f"requires the `tokenizers` package: {e}"
            ) from e
        tj = model_dir / "tokenizer.json"
        if not tj.is_file():
            raise RuntimeError(
                f"DeepSeek-V4.1 Engram compressed token map (expected_vocab={expected_vocab}) "
                f"requires {tj}, but the file was not found"
            )
        try:
            backend = Tokenizer.from_file(str(tj))
            v = backend.get_vocab_size(with_added_tokens=True)
            sentinel = "\ue000"
            normalizer = normalizers.Sequence([
                normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
                normalizers.Strip(), normalizers.Replace(sentinel, " "),
            ])
            key_to_new: dict[str, int] = {}
            lookup = np.zeros(v, dtype=np.int64)
            for tid in range(v):
                txt = backend.decode([tid], skip_special_tokens=False)
                key = (backend.id_to_token(tid) or txt) if "\ufffd" in txt else (normalizer.normalize_str(txt) or txt)
                nid = key_to_new.get(key)
                if nid is None:
                    nid = len(key_to_new)
                    key_to_new[key] = nid
                lookup[tid] = nid
        except Exception as e:
            raise RuntimeError(
                f"DeepSeek-V4.1 Engram failed to build compressed token map from {tj} "
                f"(expected_vocab={expected_vocab}): {e}"
            ) from e
        if len(key_to_new) != expected_vocab:
            raise RuntimeError(
                f"DeepSeek-V4.1 Engram compressed token map size mismatch from {tj}: "
                f"got {len(key_to_new)} unique normalized tokens, expected {expected_vocab}"
            )
        return lookup

    def hash_layer(self, input_ids: torch.Tensor, layer_hash_idx: int) -> np.ndarray:
        ids_np = input_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        comp = self.token_map[np.clip(ids_np, 0, len(self.token_map) - 1)]
        return engram_hash_ngrams(
            comp, self.pad_id, self.layout.max_ngram_size,
            self.multipliers[layer_hash_idx], self.primes[layer_hash_idx], self.offsets[layer_hash_idx],
        )


# ---------------------------------------------------------------------------------------------------- Layer modules
class DeepSeekV41RMSNorm(RMSNormFP32):
    def __init__(self, dim: int, eps: float = 1e-20):
        super().__init__(dim, eps=eps, use_fused=False)


class DeepSeekV41GroupedLinear(nn.Linear):
    """Block-diagonal grouped output projection ``wo_a`` ([n_groups * o_lora_rank, group_in])."""

    def __init__(self, n_groups: int, group_in: int, o_lora_rank: int):
        super().__init__(group_in, n_groups * o_lora_rank, bias=False)
        self.n_groups, self.o_lora_rank = n_groups, o_lora_rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.view(self.n_groups, self.o_lora_rank, self.in_features)
        return torch.einsum("bsgd,grd->bsgr", x, w).flatten(2)


class DeepSeekV41Compressor(nn.Module):
    def __init__(self, tc, compress_ratio: int):
        super().__init__()
        self.compress_ratio = int(compress_ratio)
        d, hd = int(tc.hidden_size), int(tc.head_dim)
        self.norm = DeepSeekV41RMSNorm(hd, float(getattr(tc, "rms_norm_eps", 1e-20)))
        self.wkv = nn.Linear(d, hd, bias=False)
        self.wgate = nn.Linear(d, hd, bias=False) if self.compress_ratio > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor | None:
        ratio = self.compress_ratio
        if ratio == 1:
            return self.norm(self.wkv(x))
        seqlen = x.shape[1]
        if seqlen < ratio:
            return None
        xs = x[:, : seqlen - (seqlen % ratio)]
        kv = self.wkv(xs).float().unflatten(1, (-1, ratio))
        sc = self.wgate(xs).float().unflatten(1, (-1, ratio))
        return self.norm((kv * sc.softmax(dim=2)).sum(dim=2).to(x.dtype))


class DeepSeekV41Indexer(nn.Module):
    def __init__(self, tc, layer_id: int, compress_ratio: int, owns_k: bool):
        super().__init__()
        self.owns_k, self.compress_ratio = owns_k, int(compress_ratio)
        cand_src = int(getattr(tc, "candidate_source_layer_id", -1))
        self.is_candidate_source = (layer_id == cand_src)
        self.uses_candidates = (0 <= cand_src < layer_id)
        self.candidate_topk_blocks = int(getattr(tc, "candidate_topk_blocks", 2048))
        self.candidate_block_size = int(getattr(tc, "candidate_block_size", 8))
        self.n_heads = int(getattr(tc, "index_n_heads", 32))
        self.index_head_dim = int(getattr(tc, "index_head_dim", 128))
        self.rope_head_dim = int(getattr(tc, "qk_rope_head_dim", 64))
        self.index_topk = int(getattr(tc, "index_topk", 512))
        self.softmax_scale = self.index_head_dim ** -0.5

        eps = float(getattr(tc, "rms_norm_eps", 1e-20))
        self.wq_b = nn.Linear(int(tc.q_lora_rank), self.n_heads * self.index_head_dim, bias=False)
        self.weights_proj = nn.Linear(int(tc.hidden_size), self.n_heads, bias=False)
        self.wk = nn.Linear(int(tc.head_dim), self.index_head_dim, bias=False) if owns_k else None
        self.k_norm = DeepSeekV41RMSNorm(self.index_head_dim, eps) if owns_k else None

    def forward(
        self, x: torch.Tensor, qr: torch.Tensor, latent: torch.Tensor | None,
        shared_index_k: torch.Tensor, freqs_cis: torch.Tensor, offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = x.shape
        ratio, rd = self.compress_ratio, self.rope_head_dim
        comp_len = seqlen // ratio
        index_k_full = shared_index_k
        if self.owns_k and latent is not None and comp_len > 0:
            freqs = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
            k = self.k_norm(self.wk(latent))
            k = torch.cat([k[..., :-rd], _apply_rotary_emb(k[..., -rd:], freqs)], dim=-1)
            index_k_full = torch.zeros(bsz, seqlen, self.index_head_dim, dtype=x.dtype, device=x.device)
            index_k_full[:, :comp_len] = k

        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.index_head_dim))
        q = torch.cat([q[..., :-rd], _apply_rotary_emb(q[..., -rd:], freqs_cis)], dim=-1)
        weights = self.weights_proj(x) * (self.softmax_scale * (self.n_heads ** -0.5))
        if comp_len == 0:
            return torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device), index_k_full

        # Index selection produces non-differentiable int32 indices; compute scores under no_grad in query chunks
        # using Tensor-Core bmm_f32 (FP32 accumulation) so long sequences never retain multi-GiB buffers.
        with torch.no_grad():
            ik_d = index_k_full[:, :comp_len].detach()
            q_d = q.detach()
            if ik_d.dtype != q_d.dtype:
                ik_d = ik_d.to(q_d.dtype)
            ik_t = ik_d.transpose(1, 2)
            w_d = weights.detach()
            per_q = max(1, int(bsz) * int(self.n_heads) * int(comp_len) * 4)
            q_chk = max(1, min(int(seqlen), int((256 << 20) // per_q)))
            if q_chk >= seqlen:
                dots = bmm_f32(
                    q_d.reshape(bsz, seqlen * self.n_heads, self.index_head_dim), ik_t,
                ).view(bsz, seqlen, self.n_heads, comp_len)
                scores = (dots.relu_() * w_d.float().unsqueeze(-1)).sum(dim=2)
            else:
                scores = torch.empty((bsz, seqlen, comp_len), dtype=torch.float32, device=x.device)
                for s0 in range(0, seqlen, q_chk):
                    s1 = min(seqlen, s0 + q_chk)
                    ql = s1 - s0
                    dots = bmm_f32(
                        q_d[:, s0:s1].reshape(bsz, ql * self.n_heads, self.index_head_dim), ik_t,
                    ).view(bsz, ql, self.n_heads, comp_len)
                    scores[:, s0:s1] = (dots.relu_() * w_d[:, s0:s1].float().unsqueeze(-1)).sum(dim=2)
            compress_lens = (torch.arange(1, seqlen + 1, device=x.device) // ratio).unsqueeze(-1)
            scores = scores.masked_fill(torch.arange(comp_len, device=x.device) >= compress_lens, float("-inf"))
            if self.uses_candidates and comp_len > self.candidate_topk_blocks * self.candidate_block_size:
                scores = scores.masked_fill(
                    ~_select_candidate_blocks(scores, compress_lens, self.candidate_topk_blocks, self.candidate_block_size),
                    float("-inf"),
                )
            idxs = scores.topk(min(self.index_topk, comp_len), dim=-1, sorted=False).indices.sort(dim=-1).values
            out_idxs = torch.where(idxs < compress_lens, idxs + offset, -1).int()
        return out_idxs, index_k_full


class DeepSeekV41Attention(nn.Module):
    def __init__(self, tc, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.dim = int(tc.hidden_size)
        self.n_heads = int(tc.num_attention_heads)
        self.q_lora_rank, self.o_lora_rank = int(tc.q_lora_rank), int(tc.o_lora_rank)
        self.head_dim, self.rope_head_dim = int(tc.head_dim), int(tc.qk_rope_head_dim)
        self.n_groups = int(tc.o_groups)
        self.window_size = int(getattr(tc, "sliding_window", 128))
        ratios = list(getattr(tc, "compress_ratios", [0] * int(tc.num_hidden_layers)))
        self.compress_ratio = int(ratios[layer_id])
        self.eps = float(getattr(tc, "rms_norm_eps", 1e-20))
        self.softmax_scale = self.head_dim ** -0.5

        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False)
        self.q_norm = DeepSeekV41RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False)
        self.kv_norm = DeepSeekV41RMSNorm(self.head_dim, self.eps)
        self.wo_a = DeepSeekV41GroupedLinear(self.n_groups, self.n_heads * self.head_dim // self.n_groups, self.o_lora_rank)
        self.wo_b = nn.Linear(self.n_groups * self.o_lora_rank, self.dim, bias=False)

        self.is_kv_source = layer_id in set(getattr(tc, "kv_source_layer_ids", ()) or ())
        self.is_index_source = layer_id in set(getattr(tc, "index_source_layer_ids", ()) or ())
        self.compressor = DeepSeekV41Compressor(tc, self.compress_ratio) if self.is_kv_source else None
        self.indexer = DeepSeekV41Indexer(tc, layer_id, self.compress_ratio, owns_k=self.is_kv_source) if self.is_index_source else None
        self.index_topk = int(getattr(tc, "index_topk", 512))

    def forward(
        self, x: torch.Tensor, freqs_cis: torch.Tensor,
        shared_kv: torch.Tensor, shared_index_k: torch.Tensor,
        shared_topk_lo: torch.Tensor, shared_topk_hi: torch.Tensor,
    ):
        bsz, seqlen, _ = x.shape
        rd = self.rope_head_dim
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = torch.cat([q[..., :-rd], _apply_rotary_emb(q[..., -rd:], freqs_cis)], dim=-1)
        win_kv = self.kv_norm(self.wkv(x))
        kv = torch.cat([win_kv[..., :-rd], _apply_rotary_emb(win_kv[..., -rd:], freqs_cis)], dim=-1)
        topk_idxs = _get_window_topk_idxs(self.window_size, bsz, seqlen, x.device)
        out_shared_kv, out_shared_ik, out_lo, out_hi = shared_kv, shared_index_k, shared_topk_lo, shared_topk_hi

        if self.compress_ratio > 0:
            ratio = self.compress_ratio
            comp_len = seqlen // ratio
            latent = self.compressor(x) if self.is_kv_source else None
            if self.is_index_source:
                comp_idxs, out_shared_ik = self.indexer(x, qr, latent, shared_index_k, freqs_cis, offset=0)
                out_lo, out_hi = _encode_topk_pair(comp_idxs, self.index_topk, x.dtype, max_valid_index=max(0, comp_len - 1))
            else:
                comp_idxs = _decode_topk_pair(shared_topk_lo, shared_topk_hi, min(self.index_topk, comp_len))
            if latent is not None and comp_len > 0:
                freqs = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
                out_shared_kv = torch.zeros_like(shared_kv)
                out_shared_kv[:, :comp_len] = torch.cat([latent[..., :-rd], _apply_rotary_emb(latent[..., -rd:], freqs)], dim=-1)
            if comp_len > 0:
                kv_offset = kv.size(1)
                comp_idxs_attn = torch.where(comp_idxs >= 0, comp_idxs + kv_offset, comp_idxs)
                kv = torch.cat([kv, out_shared_kv[:, :comp_len]], dim=1)
                topk_idxs = torch.cat([topk_idxs, comp_idxs_attn], dim=-1)

        o = _sparse_attn_pytorch(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        o = torch.cat([o[..., :-rd], _apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)], dim=-1)
        return self.wo_b(self.wo_a(o.view(bsz, seqlen, self.n_groups, -1))), out_shared_kv, out_shared_ik, out_lo, out_hi


@register_router("deepseek_v41_sqrtsoftplus")
def _route_deepseek_v41(self, hidden_states: torch.Tensor):
    x = hidden_states.reshape(-1, self.dim)
    logits = F.linear(x.float(), self.weight.float()) / self.gate_temp
    if self.score_func == "softmax":
        scores = logits.softmax(dim=-1)
    elif self.score_func == "sigmoid":
        scores = logits.sigmoid()
    else:
        scores = F.softplus(logits).sqrt()
    idx = topk_lowest(scores + self.bias.float(), self.top_k)[1]
    val = scores.gather(1, idx)
    if self.norm_topk_prob and self.top_k > 1:
        val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, val * self.route_scale, idx


class DeepSeekV41Gate(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.dim = int(tc.hidden_size)
        self.num_experts = int(tc.n_routed_experts)
        self.top_k = int(tc.num_experts_per_tok)
        self.score_func = str(getattr(tc, "scoring_func", "sqrtsoftplus"))
        self.gate_temp = float(getattr(tc, "gate_temp", 1.0))
        self.norm_topk_prob = bool(getattr(tc, "norm_topk_prob", True))
        self.route_scale = float(getattr(tc, "routed_scaling_factor", 1.5))
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.dim))
        self.bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))
        self.bias_vl = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))

    forward = _route_deepseek_v41


class DeepSeekV41SharedExpert(nn.Module):
    def __init__(self, tc):
        super().__init__()
        d, inter = int(tc.hidden_size), int(tc.moe_intermediate_size)
        self.swiglu_limit = float(getattr(tc, "swiglu_limit", 10.0) or 0.0)
        self.w1 = nn.Linear(d, inter, bias=False)
        self.w2 = nn.Linear(inter, d, bias=False)
        self.w3 = nn.Linear(d, inter, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w1(x).float(), self.w3(x).float()
        if self.swiglu_limit > 0:
            g = g.clamp(max=self.swiglu_limit)
            u = u.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.w2((F.silu(g) * u).to(x.dtype))


class DeepSeekV41Experts(nn.Module):
    """Fused routed experts [E, 2*I, D] (gate=w1, up=w3) + [E, D, I] (down=w2) with clamped SwiGLU."""

    independent_probe_tail = True
    dead_neuron_gate_rules = ("up", "gate")   # --clean-dead: h = silu(min(g, L)) * clamp(u, -L, L)

    def __init__(self, tc):
        super().__init__()
        self.num_experts = int(tc.n_routed_experts)
        d, inter = int(tc.hidden_size), int(tc.moe_intermediate_size)
        self.swiglu_limit = float(getattr(tc, "swiglu_limit", 10.0) or 0.0)
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * inter, d))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, d, inter))
        self.act_fn = F.silu

    def _apply_gate(self, gu: torch.Tensor) -> torch.Tensor:
        g, u = gu.chunk(2, dim=-1)
        gf, uf = g.float(), u.float()
        if self.swiglu_limit > 0:
            gf = gf.clamp(max=self.swiglu_limit)
            uf = uf.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return (F.silu(gf) * uf).to(gu.dtype)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return grouped_experts_forward(self, hidden_states, top_k_index, top_k_weights)


class DeepSeekV41MoE(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.gate = DeepSeekV41Gate(tc)
        self.experts = DeepSeekV41Experts(tc)
        self.shared_experts = DeepSeekV41SharedExpert(tc)

    def forward(self, x: torch.Tensor, *, prepared=None) -> torch.Tensor:
        shape = x.shape
        if prepared is None:
            _, weights, indices = self.gate(x.reshape(-1, shape[-1]))
            prepared = (x.reshape(-1, shape[-1]), indices, weights)
        routed = self.experts(*prepared).view(*shape)
        return routed + self.shared_experts(x)


class DeepSeekV41Engram(nn.Module):
    """Engram layer whose giant embedding table is gathered on host and injected via ``set_precomputed``."""

    def __init__(self, tc, layout: _EngramLayout):
        super().__init__()
        self.dim = int(tc.hidden_size)
        self.hc_mult = int(getattr(tc, "hc_mult", 4))
        self.eps = float(getattr(tc, "rms_norm_eps", 1e-20))
        self.clamp_value = 1e-6
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = nn.Linear(n_hash_cols * layout.head_dim, self.dim * (self.hc_mult + 1), bias=False)
        self.q_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim))
        self.k_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim))
        self._slot = ThreadLocalSlot()

    def set_precomputed(self, emb: torch.Tensor | None) -> None:
        self._slot._tls.val = emb

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        pre = self._slot.get()
        if pre is None:
            raise RuntimeError("DeepSeek-V4.1 Engram precomputed host lookup was not set (run_layer needs token ids)")
        emb = pre.to(device=h.device, dtype=h.dtype)
        if torch.is_grad_enabled():
            emb = emb.requires_grad_(True)
        key, value = self.wkv(emb).split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        hf = h.float()
        rstd = torch.rsqrt(hf.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (hf * (self.q_weight.float() * self.k_weight.float()) * key).sum(-1) * rstd * (self.dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
        return (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)


class DeepSeekV41Block(nn.Module):
    def __init__(self, tc, layer_id: int, engram_layout: _EngramLayout | None):
        super().__init__()
        self.layer_id = layer_id
        self.dim = int(tc.hidden_size)
        self.hc_mult = int(getattr(tc, "hc_mult", 4))
        self.hc_sinkhorn_iters = int(getattr(tc, "hc_sinkhorn_iters", 20))
        self.hc_eps = float(getattr(tc, "hc_eps", 1e-6))
        self.norm_eps = float(getattr(tc, "rms_norm_eps", 1e-20))
        self.attn = DeepSeekV41Attention(tc, layer_id)
        self.ffn = DeepSeekV41MoE(tc)
        self.engram = (
            DeepSeekV41Engram(tc, engram_layout)
            if (engram_layout is not None and layer_id in engram_layout.layer_ids) else None
        )
        self.attn_norm = DeepSeekV41RMSNorm(self.dim, self.norm_eps)
        self.ffn_norm = DeepSeekV41RMSNorm(self.dim, self.norm_eps)
        mix_hc, hc_dim = (2 + self.hc_mult) * self.hc_mult, self.hc_mult * self.dim
        self.hc_attn_fn = nn.Parameter(torch.zeros(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.zeros(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))

    def _hc_mixes(self, h: torch.Tensor, fn: torch.Tensor, sc: torch.Tensor, ba: torch.Tensor):
        flat = h.flatten(2).float()
        mixes = F.linear(flat, fn.float()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        return _hc_split_sinkhorn(mixes, sc, ba, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)

    @staticmethod
    def hc_pre(h: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.float().unsqueeze(-1) * h.float(), dim=2).to(h.dtype)

    @staticmethod
    def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        return (
            post.float().unsqueeze(-1) * x.float().unsqueeze(-2)
            + torch.sum(comb.float().unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)
        ).to(x.dtype)

    def forward(
        self, h: torch.Tensor, pre_mix: torch.Tensor, freqs_cis: torch.Tensor,
        shared_kv: torch.Tensor, shared_index_k: torch.Tensor,
        shared_topk_lo: torch.Tensor, shared_topk_hi: torch.Tensor, *, prepare_hout=False,
    ):
        if self.engram is not None:
            h = self.engram(h)
        residual = h
        attn_pre, attn_post, attn_comb = self._hc_mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x, shared_kv, shared_index_k, shared_topk_lo, shared_topk_hi = self.attn(
            self.attn_norm(self.hc_pre(h, pre_mix)), freqs_cis, shared_kv, shared_index_k, shared_topk_lo, shared_topk_hi
        )
        h = self.hc_post(x, residual, attn_post, attn_comb)
        residual = h
        ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        normalized = self.ffn_norm(self.hc_pre(h, attn_pre))
        if prepare_hout:
            flat = normalized.reshape(-1, normalized.shape[-1])
            _, weights, indices = self.ffn.gate(flat)
            return (normalized.reshape_as(flat), indices, weights), (normalized, residual, ffn_post, ffn_comb, ffn_pre,
                                              shared_kv, shared_index_k, shared_topk_lo, shared_topk_hi)
        ffn_out = self.ffn(normalized)
        del normalized
        h = self.hc_post(ffn_out, residual, ffn_post, ffn_comb)
        return h, ffn_pre, shared_kv, shared_index_k, shared_topk_lo, shared_topk_hi


# ---------------------------------------------------------------------------------------------------- Model Adapter
@register_family("deepseek_v41")
class DeepSeekV41Arch(FamilyAdapter):
    """DeepSeek-V4.1-Flash streaming adapter (packs 4-stream HC + pre_mix + shared KV/indexer into carry width W)."""

    CODE_PATH = "deepseek_v41"
    supports_packed_hout = True
    expert_source_mmap_ok = False   # read_layer restacks / dequantizes per-expert checkpoint tensors
    _FP32_PARAMS = FP32_PARAMS = frozenset({
        "attn.attn_sink", "ffn.gate.bias", "ffn.gate.bias_vl",
        "hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
    })

    def _load_config(self):
        cfg_raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        tc_dict = cfg_raw.get("text_config") if isinstance(cfg_raw.get("text_config"), dict) else cfg_raw
        return cfg_raw, cfg_raw.get("model_type"), types.SimpleNamespace(**tc_dict)

    def _import_transformers_module(self):
        return None

    def _resolve_classes(self) -> None:
        self.Layer, self.Norm, self.Rot = DeepSeekV41Block, DeepSeekV41RMSNorm, None

    def _configure_text_config(self) -> None:
        pass

    def _init_carry(self) -> None:
        self.hc_mult = int(getattr(self.tc, "hc_mult", 4))
        self.head_dim = int(self.tc.head_dim)
        self.index_head_dim = int(getattr(self.tc, "index_head_dim", 128))
        self.index_topk = int(getattr(self.tc, "index_topk", 512))
        self._carry = CarryStreamLayout({
            "h": self.hc_mult * self.D, "pm": self.hc_mult, "kv": self.head_dim,
            "ik": self.index_head_dim, "lo": self.index_topk, "hi": self.index_topk,
        })
        self._s_h, self._s_pm, self._s_kv, self._s_ik, self._s_lo, self._s_hi = (
            self._carry.slices[k] for k in ("h", "pm", "kv", "ik", "lo", "hi")
        )
        self.W = self._carry.total_width
        self.engram_layout = _EngramLayout.from_tc(self.tc)
        self.engram_hasher = _EngramHasher(self.tc, self.engram_layout, self.path) if self.engram_layout is not None else None
        self._engram_row_cache: dict[int, HostTableCache] = {}
        self._freqs_cache: dict[tuple[int, bool], torch.Tensor] = {}

    def _load_ends(self) -> None:
        self.embed_w = self.ck.get(self.st.embedding_name).to(self.dev, self.dtype)
        eps = float(getattr(self.tc, "rms_norm_eps", 1e-20))
        norm = DeepSeekV41RMSNorm(self.D, eps=eps).to(self.dev)
        norm.weight.data = self.ck.get(self.st.final_norm_name).to(self.dev, self.dtype)
        self.norm = norm.eval().requires_grad_(False)

    @property
    def layer_types(self) -> list[str]:
        n_l = int(self.tc.num_hidden_layers)
        ratios = list(getattr(self.tc, "compress_ratios", [0] * n_l))
        return ["compressed_attention" if ratios[i] > 0 else "sliding_attention" for i in range(n_l)]

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W, hc_mult=self.hc_mult)
        return d

    def _freqs_for(self, seqlen: int, is_compressed: bool) -> torch.Tensor:
        key = (seqlen, is_compressed)
        if key not in self._freqs_cache:
            rd = int(self.tc.qk_rope_head_dim)
            if is_compressed:
                rs = getattr(self.tc, "rope_scaling", None) or {}
                orig_sl = int(rs.get("original_max_position_embeddings", 0))
                base = float(getattr(self.tc, "compress_rope_theta", 160000.0))
                factor, bf, bs = float(rs.get("factor", 16.0)), float(rs.get("beta_fast", 32.0)), float(rs.get("beta_slow", 1.0))
            else:
                orig_sl, base, factor, bf, bs = 0, float(getattr(self.tc, "rope_theta", 10000.0)), 1.0, 32.0, 1.0
            self._freqs_cache[key] = _precompute_freqs_cis(rd, seqlen, orig_sl, base, factor, bf, bs, self.dev)
        return self._freqs_cache[key]

    def _fetch_engram_rows_np(self, layer_id: int, uniq: np.ndarray) -> np.ndarray:
        name = f"{self.layer_prefix(layer_id)}engram.embed.weight"
        return read_ckpt_rows_f32(self.ck, name, uniq)

    def _fetch_engram_rows(self, layer_id: int, uniq: np.ndarray) -> torch.Tensor:
        n = int(uniq.size)
        hd = int(self.engram_layout.head_dim)
        if n == 0:
            return torch.empty((0, hd), dtype=self.dtype)
        # Chunk reads to cap transient FP32 dequant peak (~256 MiB instead of full-cache 2x spike).
        chunk = 262_144
        if n <= chunk:
            return torch.from_numpy(self._fetch_engram_rows_np(layer_id, uniq)).to(self.dtype)
        out = torch.empty((n, hd), dtype=self.dtype)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            out[s:e] = torch.from_numpy(self._fetch_engram_rows_np(layer_id, uniq[s:e])).to(self.dtype)
        return out

    eval_engram_lookup = True

    def _gather_engram_rows(self, layer_id: int, hash_ids: np.ndarray) -> torch.Tensor:
        bsz, seqlen, n_cols = hash_ids.shape
        cached = self._engram_row_cache.get(layer_id)
        if cached is not None:
            def _fetch_miss(m_idx: np.ndarray) -> torch.Tensor:
                u, inv = np.unique(m_idx, return_inverse=True)
                return self._fetch_engram_rows(layer_id, u).index_select(0, torch.from_numpy(np.asarray(inv, dtype=np.int64)))

            vals = cached.lookup(hash_ids, fetch_miss=None if getattr(cached, "exact", True) else _fetch_miss)
            return vals.reshape(bsz, seqlen, n_cols * self.engram_layout.head_dim)
        uniq, inv = np.unique(hash_ids.reshape(-1), return_inverse=True)
        vals = self._fetch_engram_rows_np(layer_id, uniq)[inv]
        return torch.from_numpy(vals.reshape(bsz, seqlen, n_cols * self.engram_layout.head_dim))

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes: int | None = None):
        if self.engram_layout is None or self.engram_hasher is None or not ids_list:
            yield
            return
        engram_layers = [int(l) for l in layers if int(l) in self.engram_layout.layer_ids]
        if not engram_layers:
            yield
            return
        if max_bytes is None:
            raw_env = os.environ.get("PLE_CACHE_BYTES", "").strip()
            if raw_env:
                max_bytes = int(raw_env)
        if max_bytes is not None and int(max_bytes) <= 0:
            yield
            return
        per_layer_budget = (
            max(1, int(max_bytes) // len(engram_layers))
            if max_bytes is not None
            else None
        )
        row_bytes = int(self.engram_layout.head_dim) * int(torch.empty((), dtype=self.dtype).element_size())
        added = []
        try:
            for l in engram_layers:
                if l in self._engram_row_cache:
                    continue
                lhi = self.engram_layout.layer_ids.index(l)
                parts = [self.engram_hasher.hash_layer(ids, lhi).reshape(-1) for ids in ids_list if ids is not None]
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
        return DeepSeekV41Block(self.tc, l, self.engram_layout)

    def _dequant_mxfp4_batch(self, data_list: list[np.ndarray], scale_list: list[np.ndarray]) -> torch.Tensor:
        from fitq.format.blockfp_gpu import dequant_mxfp4_batch
        return dequant_mxfp4_batch(data_list, scale_list, device=self.dev, dtype=self.dtype)

    def prepopulate_shared_experts(self, l: int, store, *, compute_device: str = "cpu") -> bool:
        """Pre-populate ``L{l:03d}.bin`` in ``store`` via multi-threaded CPU MXFP4 unpack (0 GPU contention)."""
        if store is None or getattr(self, "offload_experts", "auto") == "never" or store.has_layer(l):
            return False
        p = self.layer_prefix(l)
        rx = re.compile(r"^ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
        mx_handles: dict[str, dict[int, object]] = {}
        for k in self.layer_names(l):
            loc = k[len(p) :]
            m = rx.match(loc)
            if not m:
                continue
            bfp = self.ck.blockfp(k)
            if bfp is None:
                return super().prepopulate_shared_experts(l, store, compute_device=compute_device)
            if bfp.kind != "mxfp4":
                return False
            mx_handles.setdefault(m.group(2), {})[int(m.group(1))] = bfp
        if not {"w1", "w2", "w3"}.issubset(mx_handles):
            return False
        E = len(mx_handles["w2"])
        if E <= 0 or any(sorted(d) != list(range(E)) for d in mx_handles.values()):
            return False

        from concurrent.futures import ThreadPoolExecutor
        import os as _os
        from fitq.convert.shared_experts import SharedTensorSpec
        from fitq.format.blockfp_gpu import dequant_mxfp4

        I, D = int(self.tc.moe_intermediate_size), int(self.D)
        gu_name, dn_name = "ffn.experts.gate_up_proj", "ffn.experts.down_proj"
        specs = [
            SharedTensorSpec(gu_name, (E, 2 * I, D), self.dtype),
            SharedTensorSpec(dn_name, (E, D, I), self.dtype),
        ]
        n_workers = max(1, min(12, (_os.cpu_count() or 2) // 4, E))

        def _populate_cpu(dst: dict[str, torch.Tensor]) -> None:
            gu_dst, dn_dst = dst[gu_name], dst[dn_name]

            def _do_expert(e: int) -> None:
                d1, s1, _ = mx_handles["w1"][e].raw_bytes()
                d3, s3, _ = mx_handles["w3"][e].raw_bytes()
                d2, s2, _ = mx_handles["w2"][e].raw_bytes()
                # Copy FP32 directly into BF16 memmap dst (skips extra per-expert BF16 temp allocation, bit-exact).
                gu_dst[e, :I].copy_(dequant_mxfp4(d1, s1, device=compute_device, dtype=None))
                gu_dst[e, I:].copy_(dequant_mxfp4(d3, s3, device=compute_device, dtype=None))
                dn_dst[e].copy_(dequant_mxfp4(d2, s2, device=compute_device, dtype=None))

            if n_workers <= 1:
                for e in range(E):
                    _do_expert(e)
            else:
                with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="mx-prepop") as ex:
                    for _ in ex.map(_do_expert, range(E)):
                        pass

        _, created = store.get_or_create(f"L{int(l):03d}", specs, _populate_cpu)
        return bool(created)

    def read_layer(
        self,
        l: int,
        pool=None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
    ) -> dict:
        p = self.layer_prefix(l)
        names = [k for k in self.layer_names(l) if not k.endswith("engram.embed.weight")]
        if skip_names:
            names = [k for k in names if k not in skip_names]
        rx = re.compile(r"^ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
        if skip_routed_experts:
            skip_k = set(self.expert_tensor_names(p))
            dense_names = [k for k in names if k not in skip_k and not rx.match(k[len(p) :])]
            return read_layer_tensors(self.ck, p, dense_names, pool=pool)
        shared_ex = None if getattr(self, "_packed_hout", False) else self._try_open_shared_experts(l)
        if shared_ex is not None:
            dense_names = [k for k in names if not rx.match(k[len(p) :])]
            raw = read_layer_tensors(self.ck, p, dense_names, pool=pool)
            raw["_shared_experts"] = shared_ex
            return raw
        mx_names, rest_names = [], []
        for k in names:
            loc = k[len(p) :]
            bfp = self.ck.blockfp(k)
            if rx.match(loc) and bfp is not None and bfp.kind == "mxfp4":
                mx_names.append((loc, bfp))
            else:
                rest_names.append(k)
        raw = read_layer_tensors(self.ck, p, rest_names, pool=pool)
        if mx_names:
            shared_store = getattr(self, "shared_expert_store", None)
            if shared_store is not None or len(mx_names) > 3 * _MX_READ_CHUNK:
                # Keep handles through prefetch. The builder reads at most two ranges,
                # and only the lock winner reads any expert bytes when sharing.
                mx_handles: dict[str, dict[int, object]] = {}
                for loc, bfp in mx_names:
                    m = rx.match(loc)
                    mx_handles.setdefault(m.group(2), {})[int(m.group(1))] = bfp
                if not {"w1", "w2", "w3"}.issubset(mx_handles):
                    raise KeyError(f"layer {l}: mxfp4 ffn.experts missing w1/w2/w3 (got {sorted(mx_handles)})")
                E = len(mx_handles["w2"])
                if any(sorted(d) != list(range(E)) for d in mx_handles.values()):
                    raise KeyError(f"layer {l}: mxfp4 ffn.experts indices are not 0..{E - 1}")
                raw["_mxfp4_experts_lazy"] = {w: [mx_handles[w][e] for e in range(E)] for w in ("w1", "w3", "w2")}
            else:
                def _rd(item):
                    loc, bfp = item
                    d, s, _ = bfp.raw_bytes()
                    return loc, d, s

                items_out = list(pool.map(_rd, mx_names)) if pool is not None else [_rd(it) for it in mx_names]
                mx_parts: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
                for loc, d, s in items_out:
                    m = rx.match(loc)
                    mx_parts.setdefault(m.group(2), {})[int(m.group(1))] = (d, s)
                if not {"w1", "w2", "w3"}.issubset(mx_parts):
                    raise KeyError(f"layer {l}: mxfp4 ffn.experts missing w1/w2/w3 (got {sorted(mx_parts)})")
                E = len(mx_parts["w2"])
                if any(sorted(d) != list(range(E)) for d in mx_parts.values()):
                    raise KeyError(f"layer {l}: mxfp4 ffn.experts indices are not 0..{E - 1}")
                raw["_mxfp4_experts"] = {w: [mx_parts[w][e] for e in range(E)] for w in ("w1", "w3", "w2")}
        stack_per_expert_tensors(raw, "ffn.experts", l, proj_map={"w1": "gate", "w3": "up", "w2": "down"})
        return raw

    def expert_blocks(self, l: int) -> dict:
        return {}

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
            raw = (
                self.read_layer(l, self.read_pool, skip_routed_experts=skip_routed_experts, skip_names=skip_names)
                if raw is None
                else raw
            )
            if "_mxfp4_experts" not in raw and "_mxfp4_experts_lazy" not in raw:
                with torch.device("meta"):
                    layer = self.new_layer(l)
                layer, offload_names, chunk_size = self._plan_and_fill_skipped_layer(
                    layer,
                    l,
                    raw,
                    skip_params,
                    optional_zeros=("ffn.gate.bias_vl",),
                    layer_tag=f"L{int(l):03d}",
                )
                self._bind_experts(layer, l, offload_names, chunk_size)
                self.patch_layer(layer, l)
                return layer
        if skip_routed_experts and not skip_params:
            raw = self.read_layer(l, self.read_pool, skip_routed_experts=True) if raw is None else raw
            with torch.device("meta"):
                layer = self.new_layer(l)
            pre_filled = set(self.expert_tensor_names(""))
            layer, _, _ = fill_module(
                self, layer, raw, f"layer {l}",
                optional_zeros=("ffn.gate.bias_vl",), plan_offload=False,
                pre_filled=pre_filled, layer_tag=f"L{int(l):03d}",
            )
            self._bind_experts(layer, l, set(), None)
            self.patch_layer(layer, l)
            return layer
        raw = self.read_layer(l, self.read_pool) if raw is None else raw
        mx_lazy = raw.get("_mxfp4_experts_lazy")
        mx_exp = mx_lazy if mx_lazy is not None else raw.get("_mxfp4_experts")
        is_lazy = mx_lazy is not None
        shared_pre = raw.get("_shared_experts") if isinstance(raw.get("_shared_experts"), dict) else None
        clean_raw = {k: v for k, v in raw.items() if k not in ("_mxfp4_experts", "_mxfp4_experts_lazy")}
        with torch.device("meta"):
            layer = self.new_layer(l)
        meta_params = dict(layer.named_parameters())
        uninit_dense = (
            {n for n in skip_params if n in meta_params and n not in clean_raw and not (shared_pre and n in shared_pre)}
            if skip_params
            else set()
        )
        if mx_exp is not None:
            E_mx, I_mx = len(mx_exp["w2"]), int(self.tc.moe_intermediate_size)
            plan_raw = {k: v for k, v in clean_raw.items() if k != "_shared_experts"}
            for n in uninit_dense:
                plan_raw[n] = meta_params[n]
            plan_raw["ffn.experts.gate_up_proj"] = torch.empty((E_mx, 2 * I_mx, self.D), device="meta", dtype=self.dtype)
            plan_raw["ffn.experts.down_proj"] = torch.empty((E_mx, self.D, I_mx), device="meta", dtype=self.dtype)
            offload_names, chunk_size = self._plan_layer_offload(plan_raw, f"layer {l}")
        else:
            plan_raw = {k: v for k, v in clean_raw.items() if k != "_shared_experts"}
            if shared_pre:
                plan_raw.update(shared_pre)
            for n in uninit_dense:
                plan_raw[n] = meta_params[n]
            offload_names, chunk_size = self._plan_layer_offload(plan_raw, f"layer {l}")
        pre_filled: set[str] = set()
        pair = {"ffn.experts.gate_up_proj", "ffn.experts.down_proj"}
        if (mx_exp is not None and getattr(self, "_packed_hout", False) and pair <= offload_names
                and chunk_size and self.dtype == torch.bfloat16):
            # Only grouped H_out reads this layer. Leave shape-only parameters on meta.
            from fitq.convert.hout_mxfp4 import PackedExperts
            layer.ffn.experts._packed_source = PackedExperts(
                mx_exp, lazy=is_lazy, inter=int(self.tc.moe_intermediate_size), hidden=self.D,
                count=int(layer.ffn.experts.num_experts), store=getattr(self, "shared_expert_store", None),
                tag=f"L{int(l):03d}",
            )
            pre_filled = pair
        elif mx_exp is not None:
            pre_filled = materialize_mxfp4_experts(
                mx_exp, layer, offload_names, self.dev, self.dtype, self._dequant_mxfp4_batch,
                f"layer {l}", inter_dim=int(self.tc.moe_intermediate_size), hidden_dim=self.D,
                shared_store=getattr(self, "shared_expert_store", None),
                shared_shard=getattr(self, "shared_expert_shard", None),
                layer_tag=f"L{int(l):03d}",
                lazy=is_lazy, read_pool=self.read_pool, chunk_size=_MX_READ_CHUNK,
            )
        uninit_dense -= pre_filled
        layer, _, _ = fill_module(
            self, layer, clean_raw, f"layer {l}",
            optional_zeros=("ffn.gate.bias_vl",), plan_offload=False,
            pre_filled=(pre_filled | uninit_dense), offload_override=(offload_names, chunk_size),
            layer_tag=f"L{int(l):03d}",
        )
        if uninit_dense:
            caps = getattr(getattr(self, "st", None), "caps", None)
            fp32_exact = (caps.fp32_params if caps is not None else frozenset()) | getattr(self, "FP32_PARAMS", frozenset())
            cur_params = dict(layer.named_parameters())
            for n in sorted(uninit_dense):
                p = cur_params[n]
                dst_dt = torch.float32 if n in fp32_exact else self._param_dtype(n, p, None)
                target_dev = torch.device("cpu") if n in offload_names else self.dev
                set_module_tensor(layer, n, torch.empty(p.shape, dtype=dst_dt, device=target_dev))
            layer._fitq_uninit_params = set(uninit_dense)
        self._bind_experts(layer, l, offload_names, chunk_size)
        self.patch_layer(layer, l)
        return layer

    def build_dense_rounding_layer(self, l: int) -> nn.Module:
        """Materialize only dense weights for rounding from captured statistics (skips routed expert banks)."""
        return self.build_layer(l, skip_routed_experts=True)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = ids.shape
        e = F.embedding(ids.to(self.dev), self.embed_w)
        out = e.new_zeros((bsz, seqlen, self.W))
        out[:, :, self._carry.slices["h"]] = e.unsqueeze(2).repeat(1, 1, self.hc_mult, 1).flatten(2)
        pm = e.new_zeros((bsz, seqlen, self.hc_mult))
        pm[:, :, 0] = 1.0
        out[:, :, self._carry.slices["pm"]] = pm
        return out

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None,
                  app: int | None = None, *, prepare_hout=False):
        _, seqlen, _ = x.shape
        if layer.engram is not None:
            if ids is None:
                raise ValueError(f"layer {l} (Engram): run_layer needs token ids [B, S]")
            lhi = self.engram_layout.layer_ids.index(l)
            layer.engram.set_precomputed(self._gather_engram_rows(l, self.engram_hasher.hash_layer(ids, lhi)))
        h = self._carry.get(x, "h").unflatten(-1, (self.hc_mult, self.D))
        freqs = self._freqs_for(seqlen, is_compressed=(layer.attn.compress_ratio > 0))
        try:
            result = layer(
                h, self._carry.get(x, "pm"), freqs,
                self._carry.get(x, "kv"), self._carry.get(x, "ik"),
                self._carry.get(x, "lo"), self._carry.get(x, "hi"),
                **({"prepare_hout": True} if prepare_hout else {}),
            )
        finally:
            if layer.engram is not None:
                layer.engram.set_precomputed(None)
        return result if prepare_hout else self._pack_result(*result)

    def fixed_hout_attention(self, layer, length, total):
        # On large devices restrict windows to rows that fit even the smallest query tile.
        a = layer.attn
        keys = min(length, a.window_size) + (a.index_topk if a.compress_ratio else 0)
        return total < (28 << 30) or length == _sparse_attn_q_chunk(
            1, length, a.n_heads, a.head_dim, keys, free_vram_override=0)

    def replay_hout_row(self, layer, state, prepared):
        x, residual, post, comb, *carry = state
        y = layer.ffn(x, prepared=prepared)
        return self._pack_result(layer.hc_post(y, residual, post, comb), *carry)

    def finish_hout_row(self, layer, state, routed):
        x, residual, post, comb, *carry = state
        y = routed.view(x.shape) + layer.ffn.shared_experts(x)
        return self._pack_result(layer.hc_post(y, residual, post, comb), *carry)

    def _pack_result(self, h_out, pm_out, skv_out, sik_out, slo_out, shi_out):
        return self._carry.pack({
            "h": h_out.flatten(2), "pm": pm_out.to(h_out.dtype), "kv": skv_out.to(h_out.dtype),
            "ik": sik_out.to(h_out.dtype), "lo": slo_out, "hi": shi_out,
        })

    def final(self, x: torch.Tensor) -> torch.Tensor:
        x_dev = x.to(self.dev)
        h = self._carry.get(x_dev, "h").unflatten(-1, (self.hc_mult, self.D))
        return self.norm(DeepSeekV41Block.hc_pre(h, self._carry.get(x_dev, "pm")))

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return F.linear(h.float(), W.float())

    fp32_eval_logits = logits
