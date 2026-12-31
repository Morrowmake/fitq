# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Self-contained Triton grouped BF16/FP16 GEMM with fused A8 ``hi/lo`` FP32 accumulation.

Eliminates two major MoE evaluation bottlenecks on CUDA sm_80+ (especially SM120/SM121/SM89/SM80
where PyTorch's ``F.grouped_mm`` falls back to a CPU-synced serial ``at::mm_out`` loop and rejects
``out_dtype=torch.float32`` for BF16 inputs):
  1. Fuses ``hi @ W_hi.T + lo @ W_hi.T + hi @ W_lo.T`` into ONE Triton kernel launch across all
     active experts in a chunk, reading ``W_hi`` once and accumulating all three products in FP32
     with 64-bit pointer arithmetic and zero intermediate ``[2*M, N]`` allocations.
  2. Provides a single-launch grouped BF16/FP16 GEMM for unquantized (teacher) MoE forward passes
     on GPUs without native CUTLASS ``F.grouped_mm`` (SM80/SM86/SM89/SM120/SM121 and ROCm).
"""
from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from fitq.convert.runtime import compat as _compat

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only / no-triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _triton_arch_ok(dev) -> bool:
    fn = getattr(_compat, "triton_cuda_arch_ok", None)
    if fn is not None:
        return bool(fn(dev))
    if getattr(torch.version, "hip", None):
        return True
    try:
        return int(torch.cuda.get_device_capability(dev)[0]) >= 8
    except Exception:
        return False


def can_triton_grouped_gemm(dev=None) -> bool:
    """True when the Triton grouped GEMM kernel is enabled and supported on ``dev``."""
    if not _HAS_TRITON:
        return False
    flag = os.environ.get("FITQ_TRITON_GROUPED_GEMM", "1").strip().lower()
    if flag in ("0", "off", "false", "no"):
        return False
    try:
        d = torch.device("cuda", torch.cuda.current_device()) if dev is None else torch.device(dev)
    except (TypeError, ValueError, RuntimeError):
        return False
    if d.type != "cuda" or not torch.cuda.is_available():
        return False
    return _triton_arch_ok(d)


def prefer_triton_plain_grouped_mm(dev=None) -> bool:
    """True when Triton grouped GEMM should replace ``F.grouped_mm`` for plain BF16/FP16 inference.

    PyTorch ships native CUTLASS ``bf16bf16_grouped_gemm_impl_sm90_sm100`` only on SM90/SM100; on
    all other CUDA architectures (SM80/SM86/SM89/SM120/SM121) ``F.grouped_mm`` falls back to a
    host-synced serial ``at::mm_out`` loop.
    """
    if not can_triton_grouped_gemm(dev):
        return False
    flag = os.environ.get("FITQ_TRITON_GROUPED_GEMM", "1").strip().lower()
    if flag in ("force", "always"):
        return True
    if getattr(torch.version, "hip", None):
        return True
    try:
        cap_fn = getattr(_compat, "_cuda_device_capability", torch.cuda.get_device_capability)
        cc = tuple(int(x) for x in cap_fn(dev))
    except Exception:
        return False
    return cc not in ((9, 0), (10, 0))


def choose_grouped_gemm_bm(total_tokens: int, active_experts: int) -> int:
    """Pick M tile height ``32`` (small per-expert batches) or ``64`` (medium/large batches)."""
    if total_tokens <= 0 or active_experts <= 0:
        return 32
    return 32 if (total_tokens / float(active_experts)) <= 24.0 else 64


def build_grouped_gemm_tiles(
    counts_t: torch.Tensor,
    offs_t: torch.Tensor,
    bm: int,
    *,
    counts_list: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build compact GPU tile descriptors ``(tile_exp, tile_m0, tile_m1, total_m_tiles)``.

    Empty experts (``counts_t[e] == 0``) emit zero tiles. When ``counts_list`` is supplied (already
    on CPU), passes ``output_size=total_m_tiles`` to ``torch.repeat_interleave`` so tile-table
    construction runs 100% asynchronously with zero CUDA stream synchronizations.
    """
    dev = counts_t.device
    g = int(counts_t.shape[0])
    if g == 0:
        empty = torch.empty((0,), dtype=torch.int32, device=dev)
        return empty, empty, empty, 0
    counts_i32 = counts_t.to(torch.int32)
    offs_i32 = offs_t.to(torch.int32)
    starts_i32 = offs_i32 - counts_i32
    n_tiles = (counts_i32 + (bm - 1)) // bm
    tile_offs = torch.cumsum(n_tiles, 0, dtype=torch.int32)
    if counts_list is not None:
        total_m_tiles = sum((c + bm - 1) // bm for c in counts_list if c > 0)
    else:
        total_m_tiles = int(tile_offs[-1].item())
    if total_m_tiles == 0:
        empty = torch.empty((0,), dtype=torch.int32, device=dev)
        return empty, empty, empty, 0
    e_arange = torch.arange(g, device=dev, dtype=torch.int64)
    tile_exp_i64 = torch.repeat_interleave(e_arange, n_tiles, output_size=total_m_tiles)
    tile_base = torch.repeat_interleave(tile_offs - n_tiles, n_tiles, output_size=total_m_tiles)
    local_tile = torch.arange(total_m_tiles, device=dev, dtype=torch.int32) - tile_base
    tile_m0 = starts_i32.index_select(0, tile_exp_i64) + local_tile * bm
    tile_m1 = offs_i32.index_select(0, tile_exp_i64)
    return tile_exp_i64.to(torch.int32), tile_m0, tile_m1, total_m_tiles


if _HAS_TRITON:

    @triton.jit
    def _grouped_hilo_gemm_kernel(
        A_hi_ptr, A_lo_ptr,
        W_hi_ptr, W_lo_ptr,
        Y_ptr,
        TileExp_ptr, TileM0_ptr, TileM1_ptr,
        N, K,
        stride_ah_m, stride_ah_k,
        stride_al_m, stride_al_k,
        stride_wh_e, stride_wh_n, stride_wh_k,
        stride_wl_e, stride_wl_n, stride_wl_k,
        stride_y_m, stride_y_n,
        HAS_A_LO: tl.constexpr,
        HAS_W_LO: tl.constexpr,
        OUT_FP32: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        # Program axis 0 = N-tile (fastest) so consecutive CTAs share the same A_hi[m0:m1] tile in L2.
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        e = tl.load(TileExp_ptr + pid_m).to(tl.int64)
        m0 = tl.load(TileM0_ptr + pid_m).to(tl.int64)
        m1 = tl.load(TileM1_ptr + pid_m).to(tl.int64)

        offs_m = m0 + tl.arange(0, BM).to(tl.int64)
        offs_n = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        mask_m = offs_m < m1
        mask_n = offs_n < N

        w_hi_base = W_hi_ptr + e * stride_wh_e
        if HAS_W_LO:
            w_lo_base = W_lo_ptr + e * stride_wl_e

        acc = tl.zeros((BM, BN), dtype=tl.float32)

        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK).to(tl.int64)
            mask_k = offs_k < K
            a_mask = mask_m[:, None] & mask_k[None, :]
            w_mask = mask_n[:, None] & mask_k[None, :]

            a_hi = tl.load(
                A_hi_ptr + offs_m[:, None] * stride_ah_m + offs_k[None, :] * stride_ah_k,
                mask=a_mask,
                other=0.0,
            )
            # Load W_hi as [BN, BK] so inner dim K is coalesced, then transpose for dot([BM, BK], [BK, BN]).
            w_hi_nk = tl.load(
                w_hi_base + offs_n[:, None] * stride_wh_n + offs_k[None, :] * stride_wh_k,
                mask=w_mask,
                other=0.0,
            )
            w_hi_kn = tl.trans(w_hi_nk)
            acc = tl.dot(a_hi, w_hi_kn, acc, out_dtype=tl.float32)

            if HAS_A_LO:
                a_lo = tl.load(
                    A_lo_ptr + offs_m[:, None] * stride_al_m + offs_k[None, :] * stride_al_k,
                    mask=a_mask,
                    other=0.0,
                )
                acc = tl.dot(a_lo, w_hi_kn, acc, out_dtype=tl.float32)

            if HAS_W_LO:
                w_lo_nk = tl.load(
                    w_lo_base + offs_n[:, None] * stride_wl_n + offs_k[None, :] * stride_wl_k,
                    mask=w_mask,
                    other=0.0,
                )
                acc = tl.dot(a_hi, tl.trans(w_lo_nk), acc, out_dtype=tl.float32)

        out_mask = mask_m[:, None] & mask_n[None, :]
        y_ptrs = Y_ptr + offs_m[:, None] * stride_y_m + offs_n[None, :] * stride_y_n
        if OUT_FP32:
            tl.store(y_ptrs, acc, mask=out_mask)
        else:
            tl.store(y_ptrs, acc.to(Y_ptr.dtype.element_ty), mask=out_mask)


def _select_grouped_gemm_tile_config(
    bm: int,
    n: int,
    k: int,
    *,
    has_a_lo: bool,
    has_w_lo: bool,
) -> tuple[int, int, int, int]:
    """Select ``(bn, bk, num_warps, num_stages)`` keeping per-CTA SMEM/LDS within hardware limits.

    On AMD ROCm/HIP (64 KiB LDS ceiling), cap ``bk = 32`` whenever ``has_a_lo`` or ``has_w_lo``
    is active so pipelined tile storage stays at <= 32 KiB (leaving headroom for swizzle/epilogue).
    """
    _ = bm
    is_hip = bool(getattr(torch.version, "hip", None))
    if has_a_lo or has_w_lo:
        bn = 64 if n >= 64 else 32
        bk = 32 if (is_hip or k < 64) else 64
    else:
        bn = 128 if (n >= 128 and not is_hip) else (64 if n >= 64 else 32)
        bk = 64 if k >= 64 else 32
    return bn, bk, 4, 2


def grouped_hilo_mm(
    a_hi: torch.Tensor,
    a_lo: torch.Tensor | None,
    w_hi: torch.Tensor,
    w_lo: torch.Tensor | None,
    tiles: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int],
    *,
    bm: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute grouped ``a_hi @ w_hi[e].T + a_lo @ w_hi[e].T + a_hi @ w_lo[e].T`` in FP32 via Triton.

    ``a_hi`` / ``a_lo`` have shape ``[M, K]``, ``w_hi`` / ``w_lo`` have shape ``[G, N, K]``.
    Returns ``[M, N]`` in ``out_dtype`` (``torch.float32``, ``torch.bfloat16``, or ``torch.float16``).
    """
    m, k = int(a_hi.shape[0]), int(a_hi.shape[1])
    n = int(w_hi.shape[1])
    tile_exp, tile_m0, tile_m1, total_m_tiles = tiles
    if m == 0 or n == 0 or total_m_tiles == 0:
        return torch.zeros((m, n), dtype=out_dtype, device=a_hi.device)

    has_a_lo = a_lo is not None
    has_w_lo = w_lo is not None
    out_fp32 = out_dtype == torch.float32
    y = torch.empty((m, n), dtype=out_dtype, device=a_hi.device)

    bn, bk, num_warps, num_stages = _select_grouped_gemm_tile_config(
        bm, n, k, has_a_lo=has_a_lo, has_w_lo=has_w_lo,
    )

    a_lo_arg = a_lo if a_lo is not None else a_hi
    w_lo_arg = w_lo if w_lo is not None else w_hi
    grid = (triton.cdiv(n, bn), total_m_tiles)
    with torch.cuda.device(a_hi.device):
        _grouped_hilo_gemm_kernel[grid](
            a_hi, a_lo_arg,
            w_hi, w_lo_arg,
            y,
            tile_exp, tile_m0, tile_m1,
            n, k,
            a_hi.stride(0), a_hi.stride(1),
            a_lo_arg.stride(0), a_lo_arg.stride(1),
            w_hi.stride(0), w_hi.stride(1), w_hi.stride(2),
            w_lo_arg.stride(0), w_lo_arg.stride(1), w_lo_arg.stride(2),
            y.stride(0), y.stride(1),
            HAS_A_LO=has_a_lo,
            HAS_W_LO=has_w_lo,
            OUT_FP32=out_fp32,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return y


def grouped_mlp_eval_or_torch(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    counts_t: torch.Tensor,
    offs: torch.Tensor,
    gate_fn,
    *,
    counts_list: list[int] | None = None,
    tap_hook=None,
) -> torch.Tensor:
    """Run ``gate_up -> gate_fn -> down`` grouped GEMMs via 1-launch Triton on non-SM90/100 CUDA inference,
    else PyTorch ``F.grouped_mm``."""
    if not torch.is_grad_enabled() and prefer_triton_plain_grouped_mm(x.device):
        active_e = sum(1 for c in counts_list if c > 0) if counts_list is not None else int((counts_t > 0).sum().item())
        bm = choose_grouped_gemm_bm(int(x.shape[0]), active_e)
        tiles = build_grouped_gemm_tiles(counts_t, offs, bm, counts_list=counts_list)
        gu = grouped_hilo_mm(x, None, w_gu, None, tiles, bm=bm, out_dtype=x.dtype)
        h = gate_fn(gu)
        del gu
        if tap_hook is not None:
            tap_hook(x, h)
        return grouped_hilo_mm(h, None, w_dn, None, tiles, bm=bm, out_dtype=h.dtype)

    gu = F.grouped_mm(x, w_gu.transpose(-2, -1), offs=offs)
    h = gate_fn(gu)
    del gu
    if tap_hook is not None:
        tap_hook(x, h)
    return F.grouped_mm(h, w_dn.transpose(-2, -1), offs=offs)
