# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""High-throughput CUDA/Triton kernels and autograd primitives for FITQ 2.0 FP32 ``s_row`` healing.

Key speedups over eager PyTorch:
  1. Fused Triton ``uint8 -> bf16`` weight dequant (single 3 B/elem pass vs 27 B/elem eager FP32 chain).
  2. Fused Triton block-128 A8 quantization + rescale with exact IEEE round-to-nearest-even (``rint``),
     single-pass RHT, zero saved activation tensors for backward, and 1-entry thread-local memoization
     across sibling projections (``q/k/v``, ``gate/up``).
  3. Kronecker-factorized Fast Hadamard transform (``H_{a*b} = H_a (x) H_b`` for ``b > 128``), avoiding
     ``O(b^2)`` dense FP32 GEMMs on ``rot_in = 2048..8192``.
  4. Fast 1-GEMM BF16 Tensor Core forward/backward (``exact_hilo=False`` default, optional 3-GEMM hi/lo)
     that never retains dequantized BF16 weights in ``ctx``, enabling selective layer checkpointing.
  5. Analytic chunked vocabulary KL gradient (zero ``[C, V]`` autograd graph).
"""
from __future__ import annotations

import math
import threading
import weakref
from typing import Any

import torch
import torch.nn.functional as F

from fitq.convert.a8 import _resolve_a8_block_size
from fitq.convert.runtime.compat import mm_f32
from fitq.format.hadamard import RHT, hadamard_matrix

try:
    import triton
    import triton.language as tl
    try:
        from triton.language.extra.cuda import libdevice as _tl_libdevice
    except Exception:
        try:
            from triton.language.extra import libdevice as _tl_libdevice
        except Exception:
            _tl_libdevice = None
    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _tl_libdevice = None
    HAS_TRITON = False

_A8_STE_MEMO = threading.local()


def clear_a8_ste_memo() -> None:
    """Clear the thread-local 1-entry A8-STE forward memo."""
    _A8_STE_MEMO.entry = None


# =============================================================================
# 1. Fused Triton Kernels (always launched under ``with torch.cuda.device(...)``)
# =============================================================================
if HAS_TRITON:

    @triton.jit
    def _u8_to_bf16_kernel(
        q_ptr,
        out_ptr,
        n_elements,
        centre,
        unit,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        q = tl.load(q_ptr + offs, mask=mask, other=0).to(tl.float32)
        w = (q - centre) * unit
        tl.store(out_ptr + offs, w.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _u8_to_bf16_hilo_kernel(
        q_ptr,
        hi_ptr,
        lo_ptr,
        n_elements,
        centre,
        unit,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        q = tl.load(q_ptr + offs, mask=mask, other=0).to(tl.float32)
        w = (q - centre) * unit
        w_hi = w.to(tl.bfloat16)
        w_lo = (w - w_hi.to(tl.float32)).to(tl.bfloat16)
        tl.store(hi_ptr + offs, w_hi, mask=mask)
        tl.store(lo_ptr + offs, w_lo, mask=mask)

    @triton.jit
    def _u8_to_bf16_batched_kernel(
        q_ptr,
        centre_ptr,
        unit_ptr,
        out_ptr,
        stride_e,
        n_per_e,
        BLOCK_SIZE: tl.constexpr,
    ):
        e = tl.program_id(0)
        blk = tl.program_id(1)
        offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_per_e
        base = e * stride_e
        c = tl.load(centre_ptr + e).to(tl.float32)
        u = tl.load(unit_ptr + e).to(tl.float32)
        q = tl.load(q_ptr + base + offs, mask=mask, other=0).to(tl.float32)
        w = (q - c) * u
        tl.store(out_ptr + base + offs, w.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _a8_block_quant_rescale_kernel(
        x_ptr,
        out_ptr,
        n_blocks,
        BLOCK_K: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        OUT_BF16: tl.constexpr,
        USE_RINT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_ids = pid * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
        row_mask = row_ids < n_blocks
        cols = tl.arange(0, BLOCK_K)
        offs = row_ids[:, None] * BLOCK_K + cols[None, :]
        vals = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(vals), axis=1), 1e-8)
        scaled = vals * (127.0 / amax[:, None])
        if USE_RINT:
            q = _tl_libdevice.rint(scaled)
        else:
            q = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        out = q * (amax[:, None] / 127.0)
        if OUT_BF16:
            tl.store(out_ptr + offs, out.to(tl.bfloat16), mask=row_mask[:, None])
        else:
            tl.store(out_ptr + offs, out, mask=row_mask[:, None])


def u8_to_bf16_dequant(q_u8: torch.Tensor, centre: float, unit: float) -> torch.Tensor:
    """Fast single-pass ``((q_u8.float() - centre) * unit).bfloat16()``."""
    if HAS_TRITON and q_u8.is_cuda and q_u8.is_contiguous():
        out = torch.empty(q_u8.shape, dtype=torch.bfloat16, device=q_u8.device)
        n = int(q_u8.numel())
        if n > 0:
            BLOCK = 4096
            grid = ((n + BLOCK - 1) // BLOCK,)
            with torch.cuda.device(q_u8.device):
                _u8_to_bf16_kernel[grid](q_u8, out, n, float(centre), float(unit), BLOCK_SIZE=BLOCK, num_warps=8)
        return out
    return ((q_u8.to(torch.float32) - float(centre)) * float(unit)).to(torch.bfloat16)


def u8_to_bf16_dequant_hilo(
    q_u8: torch.Tensor, centre: float, unit: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``uint8 -> (w_hi_bf16, w_lo_bf16)`` for exact hi/lo mode."""
    if HAS_TRITON and q_u8.is_cuda and q_u8.is_contiguous():
        w_hi = torch.empty(q_u8.shape, dtype=torch.bfloat16, device=q_u8.device)
        w_lo = torch.empty(q_u8.shape, dtype=torch.bfloat16, device=q_u8.device)
        n = int(q_u8.numel())
        if n > 0:
            BLOCK = 4096
            grid = ((n + BLOCK - 1) // BLOCK,)
            with torch.cuda.device(q_u8.device):
                _u8_to_bf16_hilo_kernel[grid](
                    q_u8, w_hi, w_lo, n, float(centre), float(unit), BLOCK_SIZE=BLOCK, num_warps=8
                )
        return w_hi, w_lo
    w_f32 = (q_u8.to(torch.float32) - float(centre)) * float(unit)
    w_hi = w_f32.to(torch.bfloat16)
    w_lo = (w_f32 - w_hi.float()).to(torch.bfloat16)
    return w_hi, w_lo


def u8_to_bf16_dequant_batched(
    q_u8: torch.Tensor, centre: torch.Tensor, unit: torch.Tensor
) -> torch.Tensor:
    """Single-launch 3D batched ``[E, N, K] uint8 -> bf16`` with per-expert ``centre/unit``."""
    if HAS_TRITON and q_u8.is_cuda and q_u8.is_contiguous():
        E = int(q_u8.shape[0])
        n_per_e = int(q_u8.numel() // max(1, E))
        out = torch.empty(q_u8.shape, dtype=torch.bfloat16, device=q_u8.device)
        if E > 0 and n_per_e > 0:
            c_flat = centre.reshape(E).contiguous()
            u_flat = unit.reshape(E).contiguous()
            BLOCK = 4096
            grid = (E, (n_per_e + BLOCK - 1) // BLOCK)
            with torch.cuda.device(q_u8.device):
                _u8_to_bf16_batched_kernel[grid](
                    q_u8, c_flat, u_flat, out, n_per_e, n_per_e, BLOCK_SIZE=BLOCK, num_warps=8
                )
        return out
    return ((q_u8.to(torch.float32) - centre) * unit).to(torch.bfloat16)


def a8_block_quantize_rescale(
    x_rot: torch.Tensor,
    block_size: int | None,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fused symmetric INT8 block-``b_eff`` (or whole-token) quantize + rescale in 1 pass."""
    k_dim = int(x_rot.shape[-1])
    b_eff = _resolve_a8_block_size(k_dim, block_size)
    blk_k = k_dim if b_eff is None else int(b_eff)
    if (
        HAS_TRITON
        and x_rot.is_cuda
        and blk_k > 0
        and (blk_k & (blk_k - 1)) == 0
        and blk_k <= 2048
        and out_dtype in (torch.bfloat16, torch.float32)
    ):
        x_c = x_rot.contiguous()
        n_blocks = int(x_c.numel() // blk_k)
        out = torch.empty(x_c.shape, dtype=out_dtype, device=x_c.device)
        if n_blocks > 0:
            if blk_k <= 128:
                rows_per = 8
                warps = 4
            elif blk_k <= 512:
                rows_per = 4
                warps = 4
            else:
                rows_per = 1
                warps = 8
            grid = ((n_blocks + rows_per - 1) // rows_per,)
            with torch.cuda.device(x_c.device):
                _a8_block_quant_rescale_kernel[grid](
                    x_c,
                    out,
                    n_blocks,
                    BLOCK_K=blk_k,
                    ROWS_PER_PROG=rows_per,
                    OUT_BF16=(out_dtype == torch.bfloat16),
                    USE_RINT=(_tl_libdevice is not None),
                    num_warps=warps,
                )
        return out

    # Exact PyTorch fallback (CPU / non-power-of-two whole-token / blk_k > 2048)
    xf = x_rot.float()
    if b_eff is not None:
        n_blk = k_dim // b_eff
        xb = xf.reshape(*xf.shape[:-1], n_blk, b_eff)
        amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        a_q = torch.round(xb * (127.0 / amax)).clamp(-127.0, 127.0)
        res = (a_q * (amax / 127.0)).reshape_as(xf)
    else:
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        a_q = torch.round(xf * (127.0 / amax)).clamp(-127.0, 127.0)
        res = a_q * (amax / 127.0)
    return res.to(out_dtype)


# =============================================================================
# 2. Kronecker-Factorized Fast Block-Hadamard Transform (exact for all 2^k)
# =============================================================================
def fast_hadamard(x: torch.Tensor, b: int) -> torch.Tensor:
    """Apply normalized Sylvester Hadamard ``Had_b`` along the last dim of ``x``.

    For ``b > 128``, uses the exact Kronecker identity ``H_{b1 * b2} = H_{b1} (x) H_{b2}``
    with ``b1, b2 <= 128`` (when ``b <= 16384``), reducing ``b = 8192`` FLOPs by 43x and
    avoiding large ``H_b`` allocations while matching ``x @ H_b`` to FP32 machine precision.
    """
    if b <= 1:
        return x
    shp = x.shape
    n = int(shp[-1])
    if b <= 128:
        h = hadamard_matrix(b, x.device, x.dtype)
        return (x.reshape(-1, b) @ h).reshape(shp)

    # Exact recursive Kronecker factorization: b = b1 * b2, both powers of 2
    bits = int(b).bit_length() - 1
    b1 = 1 << (bits // 2)
    b2 = b // b1
    # Reshape to [M_blocks, b1, b2]
    m = int(x.numel() // b)
    y = x.reshape(m, b1, b2)
    # Stage 1: right-multiply along b2
    if b2 <= 128:
        h2 = hadamard_matrix(b2, x.device, x.dtype)
        y = (y.reshape(-1, b2) @ h2).reshape(m, b1, b2)
    else:
        y = fast_hadamard(y, b2)
    # Stage 2: left-multiply along b1 -> transpose(-1, -2) puts b1 last
    yt = y.transpose(1, 2).contiguous()  # [m, b2, b1]
    if b1 <= 128:
        h1 = hadamard_matrix(b1, x.device, x.dtype)
        yt = (yt.reshape(-1, b1) @ h1).reshape(m, b2, b1)
    else:
        yt = fast_hadamard(yt, b1)
    return yt.transpose(1, 2).contiguous().reshape(shp)


def fast_rht_fwd(x: torch.Tensor, U: RHT) -> torch.Tensor:
    """Apply ``U x = Had_b(x * s)`` using Kronecker-factorized fast Hadamard."""
    if U.b == 1:
        return x
    if U.signs.device != x.device:
        U.to(x.device)
    return fast_hadamard(x * U._signs_for(x), U.b)


def fast_rht_inv(y: torch.Tensor, U: RHT) -> torch.Tensor:
    """Apply ``U^T y = Had_b(y) * s`` using Kronecker-factorized fast Hadamard."""
    if U.b == 1:
        return y
    if U.signs.device != y.device:
        U.to(y.device)
    return fast_hadamard(y, U.b) * U._signs_for(y)


# =============================================================================
# 3. Fused A8-STE Autograd Functions (Zero Saved Activations + Memoization)
# =============================================================================
class _FusedA8STEFn(torch.autograd.Function):
    """Exact FITQ 2.0 A8-STE with single-pass RHT, fused Triton block quant, and 0 saved activations."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        U: RHT,
        block_size: int | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.U = U
        ctx.in_dtype = x.dtype
        if U.signs.device != x.device:
            U.to(x.device)

        # 1-entry thread-local memoization for sibling projections (q/k/v, gate/up)
        ent = getattr(_A8_STE_MEMO, "entry", None)
        if ent is not None:
            x_id, x_ver, u_id, s_ver, dev_c, blk_c, dt_c, x_ref, u_ref, a_cached = ent
            if (
                x_id == id(x)
                and x_ver == x._version
                and u_id == id(U)
                and s_ver == U.signs._version
                and dev_c == x.device
                and blk_c == block_size
                and dt_c == out_dtype
                and x_ref() is x
                and u_ref() is U
            ):
                # Distinct metadata view so sibling callers get independent autograd nodes with 0 copy
                return a_cached.view_as(a_cached)

        with torch.no_grad():
            x_rot = fast_rht_fwd(x.detach().float(), U)
            a_sc = a8_block_quantize_rescale(x_rot, block_size, out_dtype=out_dtype)

        try:
            _A8_STE_MEMO.entry = (
                id(x),
                x._version,
                id(U),
                U.signs._version,
                x.device,
                block_size,
                out_dtype,
                weakref.ref(x),
                weakref.ref(U),
                a_sc,
            )
        except TypeError:
            _A8_STE_MEMO.entry = None
        return a_sc

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_x = fast_rht_inv(grad_out.float(), ctx.U).to(ctx.in_dtype)
        return grad_x, None, None, None


def quantize_activation_a8_ste(
    x: torch.Tensor,
    U: RHT,
    block_size: int | None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fast FITQ 2.0 A8 activation quantization with exact identity STE."""
    if not torch.is_grad_enabled() or not x.requires_grad:
        if U.signs.device != x.device:
            U.to(x.device)
        ent = getattr(_A8_STE_MEMO, "entry", None)
        if ent is not None:
            x_id, x_ver, u_id, s_ver, dev_c, blk_c, dt_c, x_ref, u_ref, a_cached = ent
            if (
                x_id == id(x)
                and x_ver == x._version
                and u_id == id(U)
                and s_ver == U.signs._version
                and dev_c == x.device
                and blk_c == block_size
                and dt_c == out_dtype
                and x_ref() is x
                and u_ref() is U
            ):
                return a_cached
        x_rot = fast_rht_fwd(x.float(), U)
        a_sc = a8_block_quantize_rescale(x_rot, block_size, out_dtype=out_dtype)
        try:
            _A8_STE_MEMO.entry = (
                id(x),
                x._version,
                id(U),
                U.signs._version,
                x.device,
                block_size,
                out_dtype,
                weakref.ref(x),
                weakref.ref(U),
                a_sc,
            )
        except TypeError:
            _A8_STE_MEMO.entry = None
        return a_sc
    return _FusedA8STEFn.apply(x, U, block_size, out_dtype)


class _FusedPerExpertA8STEFn(torch.autograd.Function):
    """Vectorized per-expert A8-STE for MoE ``down_proj`` inputs with zero saved activation tensors."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        dn_in_signs: torch.Tensor,
        flat_sorted: torch.Tensor,
        had_b: int,
        block_size: int | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.save_for_backward(dn_in_signs, flat_sorted)
        ctx.had_b = int(had_b)
        ctx.in_dtype = h.dtype
        with torch.no_grad():
            h_signed = h.detach().float() * dn_in_signs[flat_sorted].float()
            h_rot = fast_hadamard(h_signed, ctx.had_b)
            a_sc = a8_block_quantize_rescale(h_rot, block_size, out_dtype=out_dtype)
        return a_sc

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dn_in_signs, flat_sorted = ctx.saved_tensors
        g_rot = fast_hadamard(grad_out.float(), ctx.had_b)
        grad_h = (g_rot * dn_in_signs[flat_sorted].float()).to(ctx.in_dtype)
        return grad_h, None, None, None, None, None


def quantize_per_expert_a8_ste(
    h: torch.Tensor,
    dn_in_signs: torch.Tensor,
    flat_sorted: torch.Tensor,
    had_b: int,
    block_size: int | None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fast per-expert A8-STE for MoE ``down_proj``."""
    if not torch.is_grad_enabled() or not h.requires_grad:
        h_signed = h.float() * dn_in_signs[flat_sorted].float()
        h_rot = fast_hadamard(h_signed, int(had_b))
        return a8_block_quantize_rescale(h_rot, block_size, out_dtype=out_dtype)
    return _FusedPerExpertA8STEFn.apply(h, dn_in_signs, flat_sorted, int(had_b), block_size, out_dtype)


# =============================================================================
# 4. Zero-Weight-Save Packed Linear & MoE Matmul Autograd Functions
# =============================================================================
class _PackedLinearScaleMatmulFn(torch.autograd.Function):
    """Fused ``(a_sc @ W^T) * s_eff`` with fast Triton u8->bf16 dequant and ZERO saved BF16 weights.

    Saves only resident ``q_u8`` (0 extra VRAM), BF16 pre-scale output ``z``, and 1D ``s_eff`` so
    selective gradient checkpointing (``ckpt_every > 1``) never pins gigabytes of BF16 weights.
    """

    @staticmethod
    def forward(
        ctx,
        a_sc: torch.Tensor,
        s_eff: torch.Tensor,
        q_u8_ref: torch.Tensor,
        centre: float,
        unit: float,
        exact_hilo: bool,
        offload_q: bool,
    ) -> torch.Tensor:
        dev = a_sc.device
        q_dev = q_u8_ref.to(dev, non_blocking=True) if offload_q else q_u8_ref
        k_dim = int(a_sc.shape[-1])
        a2 = a_sc.reshape(-1, k_dim)
        if exact_hilo and a2.is_cuda:
            w_hi, w_lo = u8_to_bf16_dequant_hilo(q_dev, centre, unit)
            a2_f = a2.float()
            a_hi = a2_f.to(torch.bfloat16)
            a_lo = (a2_f - a_hi.float()).to(torch.bfloat16)
            z2 = mm_f32(a_hi, w_hi.T) + mm_f32(a_lo, w_hi.T) + mm_f32(a_hi, w_lo.T)
            z = z2.reshape(*a_sc.shape[:-1], w_hi.shape[0])
            del w_hi, w_lo
        elif a2.is_cuda:
            w_hi = u8_to_bf16_dequant(q_dev, centre, unit)
            a_bf16 = a2 if a2.dtype == torch.bfloat16 else a2.to(torch.bfloat16)
            # 1-GEMM BF16 Tensor Core linear (returns BF16, 2x less memory traffic than fp32 out)
            z = F.linear(a_bf16, w_hi).reshape(*a_sc.shape[:-1], w_hi.shape[0])
            del w_hi
        else:
            w_f32 = (q_dev.to(torch.float32) - float(centre)) * float(unit)
            z = F.linear(a_sc.float(), w_f32)
            del w_f32

        if offload_q:
            del q_dev

        z_save = z if z.dtype == torch.bfloat16 else z.to(torch.bfloat16)
        ctx.save_for_backward(z_save, s_eff)
        ctx.q_u8_ref = q_u8_ref
        ctx.centre = float(centre)
        ctx.unit = float(unit)
        ctx.offload_q = bool(offload_q)
        ctx.a_dtype = a_sc.dtype
        return z.float() * s_eff

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        z_save, s_eff = ctx.saved_tensors
        dev = grad_y.device
        gy_f32 = grad_y.float()

        # Exact FP32 gradient for s_row
        reduce_dims = tuple(range(gy_f32.ndim - 1))
        grad_s_eff = (gy_f32 * z_save.float()).sum(dim=reduce_dims)

        # Fast 1-GEMM BF16 backward wrt activation
        gz = gy_f32 * s_eff
        q_dev = ctx.q_u8_ref.to(dev, non_blocking=True) if ctx.offload_q else ctx.q_u8_ref
        if dev.type == "cuda":
            w_hi = u8_to_bf16_dequant(q_dev, ctx.centre, ctx.unit)
            gz2 = gz.reshape(-1, gz.shape[-1]).to(torch.bfloat16)
            ga2 = torch.mm(gz2, w_hi)
            grad_a = ga2.reshape(*grad_y.shape[:-1], w_hi.shape[1]).to(ctx.a_dtype)
            del w_hi
        else:
            w_f32 = (q_dev.to(torch.float32) - ctx.centre) * ctx.unit
            gz2 = gz.reshape(-1, gz.shape[-1])
            grad_a = torch.mm(gz2, w_f32).reshape(*grad_y.shape[:-1], w_f32.shape[1]).to(ctx.a_dtype)
            del w_f32
        if ctx.offload_q:
            del q_dev
        return grad_a, grad_s_eff, None, None, None, None, None


class _GroupedPackedScaleMatmulFn(torch.autograd.Function):
    """Fused MoE ``grouped_mm(a_sc, W_e^T) * s_eff[flat_sorted]`` with ZERO saved 3D BF16 weights."""

    @staticmethod
    def forward(
        ctx,
        a_sc: torch.Tensor,
        s_eff: torch.Tensor,
        offs: torch.Tensor,
        flat_sorted: torch.Tensor,
        q_u8_ref: torch.Tensor,
        centre: torch.Tensor,
        unit: torch.Tensor,
        offload_q: bool,
    ) -> torch.Tensor:
        dev = a_sc.device
        q_dev = q_u8_ref.to(dev, non_blocking=True) if offload_q else q_u8_ref
        w_hi = u8_to_bf16_dequant_batched(q_dev, centre, unit)
        if offload_q:
            del q_dev
        a_bf16 = a_sc if a_sc.dtype == torch.bfloat16 else a_sc.to(torch.bfloat16)
        if dev.type == "cuda" and hasattr(torch, "_grouped_mm"):
            z_bf16 = torch._grouped_mm(a_bf16, w_hi.transpose(1, 2), offs=offs)
        else:
            # CPU fallback for unit tests
            E = int(w_hi.shape[0])
            outs = []
            prev = 0
            offs_l = offs.cpu().tolist()
            for e in range(E):
                cur = int(offs_l[e])
                if cur > prev:
                    outs.append(F.linear(a_sc[prev:cur].float(), w_hi[e].float()))
                prev = cur
            z_bf16 = torch.cat(outs, dim=0).to(torch.bfloat16) if outs else torch.empty(
                (0, w_hi.shape[1]), dtype=torch.bfloat16, device=dev
            )
        del w_hi

        ctx.save_for_backward(z_bf16, s_eff, offs, flat_sorted, centre, unit)
        ctx.q_u8_ref = q_u8_ref
        ctx.offload_q = bool(offload_q)
        ctx.a_dtype = a_sc.dtype
        return z_bf16.float() * s_eff[flat_sorted]

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        z_bf16, s_eff, offs, flat_sorted, centre, unit = ctx.saved_tensors
        dev = grad_y.device
        gy_f32 = grad_y.float()

        # Exact FP32 per-expert s_row gradient scatter-add
        grad_s_eff = torch.zeros_like(s_eff, dtype=torch.float32)
        if flat_sorted.numel() > 0:
            grad_s_eff.index_add_(0, flat_sorted, gy_f32 * z_bf16.float())

        gz = (gy_f32 * s_eff[flat_sorted]).to(torch.bfloat16)
        q_dev = ctx.q_u8_ref.to(dev, non_blocking=True) if ctx.offload_q else ctx.q_u8_ref
        w_hi = u8_to_bf16_dequant_batched(q_dev, centre, unit)
        if ctx.offload_q:
            del q_dev
        if dev.type == "cuda" and hasattr(torch, "_grouped_mm"):
            grad_a = torch._grouped_mm(gz, w_hi, offs=offs).to(ctx.a_dtype)
        else:
            E = int(w_hi.shape[0])
            outs = []
            prev = 0
            offs_l = offs.cpu().tolist()
            for e in range(E):
                cur = int(offs_l[e])
                if cur > prev:
                    outs.append(torch.mm(gz[prev:cur].float(), w_hi[e].float()))
                prev = cur
            grad_a = torch.cat(outs, dim=0).to(ctx.a_dtype) if outs else torch.empty(
                (0, w_hi.shape[2]), dtype=ctx.a_dtype, device=dev
            )
        del w_hi
        return grad_a, grad_s_eff, None, None, None, None, None, None


class _Plain8MatmulSTEFn(torch.autograd.Function):
    """Frozen rotated ``plain8`` linear forward (1-GEMM BF16 default, optional 3-GEMM hi/lo) + 1-GEMM BF16 backward."""

    @staticmethod
    def forward(
        ctx,
        a_sc: torch.Tensor,
        w_hi: torch.Tensor,
        w_lo: torch.Tensor | None,
        exact_hilo: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(w_hi)
        ctx.a_dtype = a_sc.dtype
        k_dim = int(a_sc.shape[-1])
        a2 = a_sc.reshape(-1, k_dim)
        if a2.is_cuda and w_hi.dtype == torch.bfloat16:
            if exact_hilo and w_lo is not None:
                a2_f = a2.float()
                a_hi = a2_f.to(torch.bfloat16)
                a_lo = (a2_f - a_hi.float()).to(torch.bfloat16)
                y2 = mm_f32(a_hi, w_hi.T) + mm_f32(a_lo, w_hi.T) + mm_f32(a_hi, w_lo.T)
                return y2.reshape(*a_sc.shape[:-1], w_hi.shape[0])
            a_bf16 = a2 if a2.dtype == torch.bfloat16 else a2.to(torch.bfloat16)
            return F.linear(a_bf16, w_hi).float().reshape(*a_sc.shape[:-1], w_hi.shape[0])
        out = F.linear(a_sc.float(), w_hi.float())
        if exact_hilo and w_lo is not None:
            out = out + F.linear(a_sc.float(), w_lo.float())
        return out

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        (w_hi,) = ctx.saved_tensors
        gy2 = grad_y.reshape(-1, grad_y.shape[-1])
        if gy2.is_cuda and w_hi.dtype == torch.bfloat16:
            ga2 = torch.mm(gy2.to(torch.bfloat16), w_hi)
        else:
            ga2 = torch.mm(gy2.float(), w_hi.float())
        return ga2.reshape(*grad_y.shape[:-1], w_hi.shape[1]).to(ctx.a_dtype), None, None, None


# =============================================================================
# 5. Analytic Chunked Vocabulary KL Gradient (Zero [C, V] Autograd Graph)
# =============================================================================
@torch.no_grad()
def chunked_vocab_kl_grad(
    act: torch.Tensor,
    ref_act: torch.Tensor,
    *,
    arch: Any,
    orig_head: torch.Tensor,
    q_head_hi: torch.Tensor,
    q_head_lo: torch.Tensor | None,
    head_u: RHT | None,
    a8_block_size: int | None,
    total_step_tokens: int,
    loss_type: str = "fwd_kl",
    sign: float = 1.0,
    logit_chunk: int = 512,
    exact_hilo: bool = False,
) -> tuple[torch.Tensor, float, float]:
    """Compute exact analytic ``dL/d(act)`` and ``(fwd_kl_sum, rev_kl_sum)`` with zero ``[C, V]`` autograd graph.

    For ``fwd_kl(p_o || p_q)``, ``d(fwd_kl)/d(ql) = p_q - p_o``.
    For ``mix70 = 0.7 * fwd_kl + 0.3 * rev_kl``, ``d(rev_kl)/d(ql) = p_q * ((lp_q - lp_o) - rev_kl)``.
    """
    dev = act.device
    n_tok = int(act.shape[0])
    act_grad = torch.empty_like(act)
    fwd_sum = 0.0
    rev_sum = 0.0
    inv_tok = float(sign) / float(max(1, int(total_step_tokens)))

    # Detect optional logit scale / softcap / unpadded slicing from arch
    sc_key = getattr(getattr(getattr(arch, "st", None), "caps", None), "logit_scale_key", None)
    logit_scale = getattr(getattr(arch, "tc", None), sc_key, None) if sc_key else None
    cap_key = getattr(getattr(getattr(arch, "st", None), "caps", None), "logit_softcap_key", None)
    softcap = getattr(getattr(arch, "tc", None), cap_key, None) if cap_key else None
    if softcap is None:
        softcap = getattr(getattr(arch, "tc", None), "final_logit_softcapping", None)
    unpadded = getattr(arch, "unpadded", None)
    q_h_hi = q_head_hi[:unpadded] if (unpadded is not None and q_head_hi.shape[0] > int(unpadded)) else q_head_hi
    q_h_lo = (
        q_head_lo[:unpadded]
        if (q_head_lo is not None and unpadded is not None and q_head_lo.shape[0] > int(unpadded))
        else q_head_lo
    )

    # Stage offloaded orig_head ONCE per microbatch instead of once per logit_chunk
    oh_dev = orig_head.to(dev, non_blocking=True) if orig_head.device != dev else orig_head
    head_out_dt = torch.float32 if exact_hilo else torch.bfloat16

    try:
        for c0 in range(0, n_tok, logit_chunk):
            c1 = min(n_tok, c0 + logit_chunk)
            ra = ref_act[c0:c1]
            qa = act[c0:c1].detach()

            ol = arch.logits(ra, oh_dev).float()
            lp_o = F.log_softmax(ol, dim=-1)
            p_o = lp_o.exp()
            del ol

            if head_u is not None:
                a_sc = quantize_activation_a8_ste(qa, head_u, a8_block_size, out_dtype=head_out_dt)
                if exact_hilo and q_h_lo is not None and a_sc.is_cuda:
                    a2 = a_sc.float()
                    a_hi = a2.to(torch.bfloat16)
                    a_lo = (a2 - a_hi.float()).to(torch.bfloat16)
                    ql_raw = mm_f32(a_hi, q_h_hi.T) + mm_f32(a_lo, q_h_hi.T) + mm_f32(a_hi, q_h_lo.T)
                elif a_sc.is_cuda and q_h_hi.dtype == torch.bfloat16:
                    ql_raw = F.linear(a_sc.to(torch.bfloat16), q_h_hi).float()
                else:
                    ql_raw = F.linear(a_sc.float(), q_h_hi.float())
            else:
                ql_raw = F.linear(qa.to(q_h_hi.dtype), q_h_hi).float()

            ql = ql_raw * float(logit_scale) if logit_scale is not None else ql_raw
            if softcap:
                cap_f = float(softcap)
                t_cap = torch.tanh(ql / cap_f)
                ql = t_cap * cap_f
            else:
                t_cap = None

            lp_q = F.log_softmax(ql, dim=-1)
            p_q = lp_q.exp()
            del ql

            fwd_kl = (p_o * (lp_o - lp_q)).sum(dim=-1)
            if not bool(torch.isfinite(fwd_kl).all().item()):
                raise RuntimeError("Non-finite fwd_kl in chunked_vocab_kl_grad")
            fwd_sum += float(fwd_kl.clamp_min(0.0).sum().item())

            if loss_type == "mix70":
                diff = lp_q - lp_o
                rev_kl = (p_q * diff).sum(dim=-1)
                if not bool(torch.isfinite(rev_kl).all().item()):
                    raise RuntimeError("Non-finite rev_kl in chunked_vocab_kl_grad")
                rev_sum += float(rev_kl.clamp_min(0.0).sum().item())
                grad_ql = (0.7 * (p_q - p_o) + 0.3 * p_q * (diff - rev_kl.unsqueeze(-1))) * inv_tok
                del diff, rev_kl
            else:
                grad_ql = (p_q - p_o) * inv_tok

            if t_cap is not None:
                grad_ql = grad_ql * (1.0 - t_cap * t_cap)
                del t_cap
            if logit_scale is not None:
                grad_ql = grad_ql * float(logit_scale)

            del lp_o, p_o, lp_q, p_q, fwd_kl

            if dev.type == "cuda" and q_h_hi.dtype == torch.bfloat16:
                g_a = torch.mm(grad_ql.to(torch.bfloat16), q_h_hi)
            else:
                g_a = torch.mm(grad_ql.float(), q_h_hi.float())
            del grad_ql

            if head_u is not None:
                act_grad[c0:c1] = fast_rht_inv(g_a.float(), head_u).to(act.dtype)
            else:
                act_grad[c0:c1] = g_a.to(act.dtype)
            del g_a
    finally:
        if orig_head.device != dev:
            del oh_dev

    return act_grad, fwd_sum, rev_sum
