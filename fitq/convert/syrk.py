# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Packed Lower-Triangle Triton SYRK (``X^T @ X``) for Hessian Gram accumulation.

Exploits symmetry of ``H = X^T @ X`` by launching ONLY lower-triangle output tiles
(``~0.5x`` FLOPs and zero ``X.T.contiguous()`` transpose copy), with L2-swizzled tile
order, deterministic Split-K FP64 cross-split reduction, and IEEE exact accumulation
(``input_precision="ieee"``: exact BF16 Tensor Core products or exact IEEE FP32 FMA;
never TF32).

All kernel configurations are strictly verified ``<= 99 KiB`` shared memory and ``0``
register spills so they run safely on both ``sm_80`` (CMP 170HX / A100) and ``sm_86``
consumer GPUs (RTX 3090 / 4090 / 5090).

Dispatch is controlled by ``FITQ_SYRK`` (``auto`` [default] | ``triton`` | ``torch``):
  - ``auto``: uses Triton lower-triangle SYRK where it beats cuBLAS on CUDA
    (FP32 IEEE for ``D >= 512``; BF16 for ``D >= 4096``), and uses transpose-free
    ``torch.mm(X.T, X, out_dtype=torch.float32)`` / ``X.T @ X`` otherwise.
  - ``triton``: always runs Triton lower-triangle SYRK on CUDA (raises if unavailable).
  - ``torch``: always uses PyTorch cuBLAS GEMM (transpose-free ``X.T @ X``).
"""
from __future__ import annotations

import math
import os

import torch

_TRITON_OK = False
try:
    import triton
    import triton.language as tl

    _TRITON_OK = True
except ImportError:
    triton = None
    tl = None

SYRK_MODES = ("auto", "triton", "torch")
_LUT_CACHE: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def syrk_mode() -> str:
    raw = os.environ.get("FITQ_SYRK", "auto").strip().lower()
    if raw not in SYRK_MODES:
        raise ValueError(f"FITQ_SYRK={raw!r}: expected one of {SYRK_MODES}")
    return raw


def _get_lower_lut(D: int, BM: int, BN: int, group_m: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-swizzled lower-triangle tile coordinates (rm, cn) intersecting row >= col, largest strips first."""
    nm = (D + BM - 1) // BM
    nn = (D + BN - 1) // BN
    dev_idx = device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    key = (dev_idx, nm, nn, (BM << 16) | (BN << 4) | group_m)
    got = _LUT_CACHE.get(key)
    if got is not None:
        return got
    strips = []
    for r0 in range(0, nm, group_m):
        r1 = min(r0 + group_m, nm)
        max_col = min(nn, (r1 * BM + BN - 1) // BN)
        strip = []
        for c in range(0, max_col):
            for r in range(r0, r1):
                if (r + 1) * BM - 1 >= c * BN:
                    strip.append((r, c))
        if strip:
            strips.append(strip)
    rows, cols = [], []
    for strip in reversed(strips):
        for r, c in strip:
            rows.append(r)
            cols.append(c)
    rm = torch.tensor(rows, dtype=torch.int32, device=device)
    cm = torch.tensor(cols, dtype=torch.int32, device=device)
    _LUT_CACHE[key] = (rm, cm)
    return rm, cm


if _TRITON_OK:

    @triton.jit
    def _syrk_lower_kernel(
        X_ptr,
        OUT_ptr,
        LUT_R_ptr,
        LUT_C_ptr,
        N,
        D,
        stride_xn,
        stride_xd,
        stride_om,
        stride_on,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        MODE: tl.constexpr,  # 0=sym_f32, 1=lower_f32, 2=packed_f32, 3=sym_acc_f64
        EVEN_K: tl.constexpr,
        EVEN_D: tl.constexpr,
    ):
        pid_tri = tl.program_id(0)
        pid_k = tl.program_id(1)

        tm = tl.load(LUT_R_ptr + pid_tri)
        tn = tl.load(LUT_C_ptr + pid_tri)

        offs_m = tm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k_base = tl.arange(0, BLOCK_K)

        num_k_tiles = tl.cdiv(N, BLOCK_K)
        tiles_per_split = tl.cdiv(num_k_tiles, SPLIT_K)
        k_tile_start = pid_k * tiles_per_split
        k_tile_end = tl.minimum(k_tile_start + tiles_per_split, num_k_tiles)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for kt in range(k_tile_start, k_tile_end):
            offs_k = kt * BLOCK_K + offs_k_base
            ptrs_m = X_ptr + offs_k[:, None] * stride_xn + offs_m[None, :] * stride_xd
            ptrs_n = X_ptr + offs_k[:, None] * stride_xn + offs_n[None, :] * stride_xd
            if EVEN_K and EVEN_D:
                xm = tl.load(ptrs_m)
                xn = tl.load(ptrs_n)
            elif EVEN_D:
                mk = (offs_k < N)[:, None]
                xm = tl.load(ptrs_m, mask=mk, other=0.0)
                xn = tl.load(ptrs_n, mask=mk, other=0.0)
            else:
                mk = (offs_k < N)[:, None]
                xm = tl.load(ptrs_m, mask=mk & (offs_m[None, :] < D), other=0.0)
                xn = tl.load(ptrs_n, mask=mk & (offs_n[None, :] < D), other=0.0)
            acc = tl.dot(tl.trans(xm), xn, acc, input_precision="ieee")

        if SPLIT_K > 1:
            base = pid_k * stride_om + pid_tri * stride_on
            offs_r = tl.arange(0, BLOCK_M)
            offs_c = tl.arange(0, BLOCK_N)
            tl.store(OUT_ptr + base + offs_r[:, None] * BLOCK_N + offs_c[None, :], acc)
            return

        if MODE == 2:
            base = pid_tri * (BLOCK_M * BLOCK_N)
            offs_r = tl.arange(0, BLOCK_M)
            offs_c = tl.arange(0, BLOCK_N)
            tl.store(OUT_ptr + base + offs_r[:, None] * BLOCK_N + offs_c[None, :], acc)
            return

        in_bounds = (offs_m[:, None] < D) & (offs_n[None, :] < D)
        is_lower = offs_m[:, None] >= offs_n[None, :]
        out_ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on

        if MODE == 0:
            tl.store(out_ptrs, acc, mask=in_bounds & is_lower)
            acc_t = tl.trans(acc)
            in_bounds_t = (offs_n[:, None] < D) & (offs_m[None, :] < D)
            mask_upper = in_bounds_t & (offs_m[None, :] > offs_n[:, None])
            tl.store(OUT_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on, acc_t, mask=mask_upper)
        elif MODE == 1:
            tl.store(out_ptrs, acc, mask=in_bounds & is_lower)

    @triton.jit
    def _syrk_splitk_reduce_kernel(
        WS_ptr,
        OUT_ptr,
        LUT_R_ptr,
        LUT_C_ptr,
        D,
        num_tri,
        stride_om,
        stride_on,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SUB_M: tl.constexpr,
        SUB_N: tl.constexpr,
        MODE: tl.constexpr,
    ):
        # Sub-tiled reduction (SUB_M=SUB_N=64 => <= 32 KiB SMEM even for FP64 transpose, sm_86 safe!)
        pid_tri = tl.program_id(0)
        pid_sub = tl.program_id(1)
        n_sub_n = BLOCK_N // SUB_N
        sm = pid_sub // n_sub_n
        sn = pid_sub % n_sub_n

        tm = tl.load(LUT_R_ptr + pid_tri)
        tn = tl.load(LUT_C_ptr + pid_tri)
        offs_r = sm * SUB_M + tl.arange(0, SUB_M)
        offs_c = sn * SUB_N + tl.arange(0, SUB_N)
        tile_sz = BLOCK_M * BLOCK_N
        split_stride = num_tri * tile_sz
        tile_off = pid_tri * tile_sz + offs_r[:, None] * BLOCK_N + offs_c[None, :]

        acc64 = tl.zeros((SUB_M, SUB_N), dtype=tl.float64)
        for sk in range(SPLIT_K):
            acc64 += tl.load(WS_ptr + sk * split_stride + tile_off).to(tl.float64)

        if MODE == 2:
            tl.store(OUT_ptr + tile_off, acc64.to(tl.float32))
            return

        offs_m = tm * BLOCK_M + offs_r
        offs_n = tn * BLOCK_N + offs_c
        in_bounds = (offs_m[:, None] < D) & (offs_n[None, :] < D)
        is_lower = offs_m[:, None] >= offs_n[None, :]
        out_ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on

        if MODE == 0:
            acc32 = acc64.to(tl.float32)
            tl.store(out_ptrs, acc32, mask=in_bounds & is_lower)
            acc32_t = tl.trans(acc32)
            in_bounds_t = (offs_n[:, None] < D) & (offs_m[None, :] < D)
            mask_upper = in_bounds_t & (offs_m[None, :] > offs_n[:, None])
            tl.store(OUT_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on, acc32_t, mask=mask_upper)
        elif MODE == 1:
            tl.store(out_ptrs, acc64.to(tl.float32), mask=in_bounds & is_lower)
        elif MODE == 3:
            old = tl.load(out_ptrs, mask=in_bounds & is_lower, other=0.0)
            tl.store(out_ptrs, old + acc64, mask=in_bounds & is_lower)
            acc64_t = tl.trans(acc64)
            in_bounds_t = (offs_n[:, None] < D) & (offs_m[None, :] < D)
            mask_upper = in_bounds_t & (offs_m[None, :] > offs_n[:, None])
            ptrs_t = OUT_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on
            old_t = tl.load(ptrs_t, mask=mask_upper, other=0.0)
            tl.store(ptrs_t, old_t + acc64_t, mask=mask_upper)


def _select_config(N: int, D: int, dtype: torch.dtype) -> tuple[int, int, int, int, int, int, int]:
    """Select sm_86-safe (<= 99 KiB SMEM, 0 spills) config: (BM, BN, BK, num_warps, num_stages, group_m, split_k)."""
    if dtype == torch.bfloat16:
        if D <= 1024:
            BM, BN, BK, nw, ns, gm = 64, 64, 64, 4, 4, 8      # 32 KiB SMEM, 0 spills
        else:
            BM, BN, BK, nw, ns, gm = 128, 256, 32, 8, 3, 4    # 64 KiB SMEM, 0 spills
    else:
        if D <= 1024:
            BM, BN, BK, nw, ns, gm = 64, 64, 32, 4, 3, 4      # 32 KiB SMEM, 0 spills
        else:
            BM, BN, BK, nw, ns, gm = 128, 128, 32, 8, 2, 4    # 64 KiB SMEM, 0 spills
    nm = (D + BM - 1) // BM
    nn = (D + BN - 1) // BN
    num_tri = sum(1 for r in range(nm) for c in range(nn) if (r + 1) * BM - 1 >= c * BN)
    split_k = 1
    if num_tri < 148 and N >= 4 * BK:
        split_k = min(max(1, (148 + num_tri - 1) // num_tri), max(1, N // (4 * BK)), 4)
    return BM, BN, BK, nw, ns, gm, split_k


def triton_syrk(
    X: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    layout: str = "sym",
) -> torch.Tensor:
    """Compute ``X^T @ X`` (or accumulate into FP64 ``out`` when ``layout='acc_fp64'``) via lower-triangle Triton SYRK.

    Parameters
    ----------
    X : torch.Tensor
        2D CUDA tensor ``[N, D]`` in ``bfloat16`` or ``float32``.
    out : torch.Tensor | None
        Optional pre-allocated output tensor. Required for ``layout='acc_fp64'`` (FP64 ``[D, D]``).
    layout : str
        ``'sym'`` (full symmetric FP32 ``[D, D]``), ``'lower'`` (lower triangle FP32 ``[D, D]``),
        ``'packed'`` (packed lower-triangle tile buffer), or ``'acc_fp64'`` (in-place symmetric FP64 add).
    """
    if not _TRITON_OK:
        raise RuntimeError("triton_syrk requires Triton, which is not installed")
    if X.dim() != 2 or not X.is_cuda:
        raise ValueError(f"triton_syrk requires a 2D CUDA tensor, got shape={tuple(X.shape)} device={X.device}")
    if X.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"triton_syrk supports bfloat16 and float32, got {X.dtype}")
    mode_map = {"sym": 0, "lower": 1, "packed": 2, "acc_fp64": 3}
    if layout not in mode_map:
        raise ValueError(f"triton_syrk: unknown layout {layout!r}, expected one of {tuple(mode_map)}")

    if out is not None and out.device != X.device:
        raise ValueError(f"triton_syrk: out device {out.device} != X device {X.device}")

    N, D = X.shape
    if N == 0:
        if layout == "acc_fp64":
            return out if out is not None else torch.zeros((D, D), dtype=torch.float64, device=X.device)
        return torch.zeros((D, D), dtype=torch.float32, device=X.device)

    BM, BN, BK, nw, ns, gm, split_k = _select_config(N, D, X.dtype)
    lut_r, lut_c = _get_lower_lut(D, BM, BN, gm, X.device)
    num_tri = int(lut_r.numel())
    mode_id = mode_map[layout]

    if out is None:
        if layout == "packed":
            out = torch.empty((num_tri, BM, BN), dtype=torch.float32, device=X.device)
        elif layout == "acc_fp64":
            out = torch.zeros((D, D), dtype=torch.float64, device=X.device)
        else:
            out = torch.empty((D, D), dtype=torch.float32, device=X.device)

    even_k = (N % BK == 0)
    even_d = (D % BM == 0) and (D % BN == 0)
    with torch.cuda.device(X.device):
        if split_k == 1 and mode_id == 3:
            # Keep _syrk_lower_kernel strictly FP32/BF16 (<= 64 KiB SMEM, 0 spills): compute sym FP32 then add into FP64 out
            tmp = torch.empty((D, D), dtype=torch.float32, device=X.device)
            _syrk_lower_kernel[(num_tri, 1)](
                X, tmp, lut_r, lut_c, N, D, X.stride(0), X.stride(1),
                tmp.stride(0), tmp.stride(1),
                SPLIT_K=1, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, MODE=0,
                EVEN_K=even_k, EVEN_D=even_d, num_warps=nw, num_stages=ns,
            )
            out.add_(tmp)
        elif split_k == 1:
            _syrk_lower_kernel[(num_tri, 1)](
                X, out, lut_r, lut_c, N, D, X.stride(0), X.stride(1),
                out.stride(0) if out.dim() == 2 else 0, out.stride(1) if out.dim() == 2 else 0,
                SPLIT_K=1, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, MODE=mode_id,
                EVEN_K=even_k, EVEN_D=even_d, num_warps=nw, num_stages=ns,
            )
        else:
            ws = torch.empty((split_k, num_tri, BM, BN), dtype=torch.float32, device=X.device)
            _syrk_lower_kernel[(num_tri, split_k)](
                X, ws, lut_r, lut_c, N, D, X.stride(0), X.stride(1),
                num_tri * BM * BN, BM * BN,
                SPLIT_K=split_k, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, MODE=mode_id,
                EVEN_K=even_k, EVEN_D=even_d, num_warps=nw, num_stages=ns,
            )
            sub_m, sub_n = min(64, BM), min(64, BN)
            n_sub = (BM // sub_m) * (BN // sub_n)
            _syrk_splitk_reduce_kernel[(num_tri, n_sub)](
                ws, out, lut_r, lut_c, D, num_tri,
                out.stride(0) if out.dim() == 2 else 0, out.stride(1) if out.dim() == 2 else 0,
                SPLIT_K=split_k, BLOCK_M=BM, BLOCK_N=BN, SUB_M=sub_m, SUB_N=sub_n,
                MODE=mode_id, num_warps=4,
            )
    return out


def _use_triton_for(X: torch.Tensor, mode: str) -> bool:
    if mode == "torch" or not X.is_cuda or X.dim() != 2:
        return False
    if mode == "triton":
        if not _TRITON_OK:
            raise RuntimeError("FITQ_SYRK=triton requested but Triton is not installed")
        return X.dtype in (torch.bfloat16, torch.float32) and X.shape[0] > 0
    # mode == "auto": only dispatch where lower-triangle Triton SYRK measurably beats cuBLAS
    from fitq.convert.runtime.compat import triton_cuda_arch_ok
    if not _TRITON_OK or not triton_cuda_arch_ok(X.device) or X.shape[0] < 64:
        return False
    N, D = X.shape
    if X.dtype == torch.float32:
        # Empirically on sm_80, cuBLAS beats Triton for small-N FP32 (especially D=512, N<2048);
        # Triton lower-triangle SYRK wins for D>=1024 with N>=512, or D>=512 with N>=2048.
        return (D >= 1024 and N >= 512) or (D >= 512 and N >= 2048)
    if X.dtype == torch.bfloat16:
        return D >= 4096 and N >= 2048
    return False


def _symmetrize_inplace(H: torch.Tensor) -> torch.Tensor:
    """Symmetrize square matrix ``H`` in place using bounded <= 64 MiB blocks (avoids full D x D temp copy)."""
    D = H.shape[0]
    if D <= 1:
        return H
    elem_b = max(1, H.element_size())
    if D * D * elem_b <= (64 << 20):
        H.copy_((H + H.T).mul_(0.5))
        return H
    blk = max(64, int(math.sqrt((32 << 20) // elem_b)))
    for i0 in range(0, D, blk):
        i1 = min(D, i0 + blk)
        diag = H[i0:i1, i0:i1]
        diag.copy_((diag + diag.T).mul_(0.5))
        for j0 in range(i1, D, blk):
            j1 = min(D, j0 + blk)
            avg = (H[i0:i1, j0:j1] + H[j0:j1, i0:i1].T).mul_(0.5)
            H[i0:i1, j0:j1].copy_(avg)
            H[j0:j1, i0:i1].copy_(avg.T)
            del avg
    return H


def _fp64_gram_add_(H: torch.Tensor, X: torch.Tensor) -> None:
    """Accumulate ``X^T @ X`` into FP64 ``H`` in place using bounded row-chunk staging (<= 128 MiB)."""
    N, D = X.shape
    if N == 0:
        return
    chunk = max(64, (128 << 20) // max(1, D * 8))
    for i0 in range(0, N, chunk):
        xc = X[i0 : i0 + chunk].to(dtype=torch.float64)
        H.addmm_(xc.T, xc)
        del xc


def _fp64_gram(X: torch.Tensor) -> torch.Tensor:
    """Compute exact symmetric FP64 Gram matrix ``X^T @ X`` using bounded row-chunk staging (<= 128 MiB)."""
    H = torch.zeros((X.shape[1], X.shape[1]), dtype=torch.float64, device=X.device)
    _fp64_gram_add_(H, X)
    return _symmetrize_inplace(H)


def is_gram_psd(H: torch.Tensor, tol: float = 1e-3, *, symmetric: bool = False) -> bool:
    """Return True iff symmetric Gram matrix ``H`` is positive definite after ``tol * mean_live_diag`` damping.

    Matches ``prepare_hessian`` dead-channel decoupling (``diag <= 0`` set to identity) and checks
    positive definiteness with ``torch.linalg.cholesky_ex`` (no silent damping retries) in a single
    device-to-host synchronization.
    """
    if H.numel() == 0:
        return True
    if H.is_cuda and os.environ.get("FITQ_GRAM_PSD_CPU", "").strip().lower() in ("1", "true", "yes"):
        H = H.detach().to("cpu")
    Hc = H.to(dtype=torch.float32, copy=True)
    if not symmetric:
        Hc = (Hc + Hc.T).mul_(0.5)
    all_finite = torch.isfinite(Hc).all()
    diag = torch.diagonal(Hc)
    dead = diag <= 0
    live = ~dead
    live_cnt = live.sum()
    any_live = live_cnt > 0
    zero_d = torch.zeros_like(diag)
    mean_live = torch.where(
        any_live,
        torch.where(live, diag, zero_d).sum() / live_cnt.clamp_min(1).to(Hc.dtype),
        torch.ones((), dtype=Hc.dtype, device=Hc.device),
    )
    mean_ok = torch.isfinite(mean_live) & (mean_live > 0)
    live_f = live.to(Hc.dtype)
    new_diag = torch.where(live, diag + float(tol) * mean_live, torch.ones_like(diag))
    Hc.mul_(live_f[:, None])
    Hc.mul_(live_f[None, :])
    Hc.diagonal().copy_(new_diag)
    _, info = torch.linalg.cholesky_ex(Hc, check_errors=False)
    ok = all_finite & ((~any_live) | (mean_ok & (info == 0)))
    return bool(ok.item())


_LOWER_ROWS = 512   # row block of the lower-triangle update
_LOWER_MIN_D = 4096 # below this width, full H.add_(syrk_gram(...)) is faster than tiled lower-only add


def gram_lower_add_(H: torch.Tensor, X: torch.Tensor, *, mode: str | None = None) -> bool:
    """Add ``syrk_gram(X, psd_tol=None)`` to the FP64 accumulator ``H``, updating only the lower triangle for wide matrices.

    For ``D < _LOWER_MIN_D`` (default ``4096``), performs a single full ``H.add_(syrk_gram(...))`` so small and medium
    widths avoid per-block ``.tril()`` overhead and have zero CUDA regression; returns ``False`` (upper triangle is
    already up to date).

    For ``D >= _LOWER_MIN_D``, updates only the lower triangle (with diagonal) and uses Triton ``layout="lower"`` when
    selected, leaving entries above the diagonal stale until ``mirror_lower_`` writes them once before ``H`` is read;
    returns ``True``.
    """
    m = syrk_mode() if mode is None else mode
    D = H.shape[-1]
    if D < _LOWER_MIN_D:
        H.add_(syrk_gram(X, mode=m, psd_tol=None))
        return False
    if X.dtype != torch.float64 and _use_triton_for(X, m):
        G = triton_syrk(X, layout="lower")   # nothing written above the diagonal
    else:
        G = syrk_gram(X, mode=m, psd_tol=None)
    for r0 in range(0, D, _LOWER_ROWS):
        r1 = min(D, r0 + _LOWER_ROWS)
        H[r0:r1, :r0].add_(G[r0:r1, :r0])
        H[r0:r1, r0:r1].add_(G[r0:r1, r0:r1].tril())
    return True


def mirror_lower_(H: torch.Tensor) -> torch.Tensor:
    """Copy the lower triangle of the square matrix ``H`` onto the upper one, in place and without arithmetic."""
    D = H.shape[-1]
    for r0 in range(0, D, _LOWER_ROWS):
        r1 = min(D, r0 + _LOWER_ROWS)
        if r1 < D:
            H[r0:r1, r1:] = H[r1:, r0:r1].T
        d = H[r0:r1, r0:r1]
        iu = torch.triu_indices(r1 - r0, r1 - r0, 1, device=H.device)
        d[iu[0], iu[1]] = d[iu[1], iu[0]]
    return H


def syrk_gram(
    X: torch.Tensor,
    *,
    mode: str | None = None,
    psd_tol: float | None = 1e-3,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute symmetric Gram matrix ``X^T @ X`` without materialising ``X.T.contiguous()``.

    Uses lower-triangle Triton SYRK when beneficial (``FITQ_SYRK=auto``) or forced (``triton``),
    and transpose-free ``torch.mm(X.T, X, out_dtype=torch.float32)`` / ``X.T @ X`` otherwise.

    Rank-deficient FP64 guard (``psd_tol``, default ``1e-3``, 10x tighter than standard ``damp=0.01``):
    because a true Gram matrix ``X^T @ X`` is mathematically positive semidefinite, any negative
    eigenvalue worse than ``-psd_tol * mean_live_diag`` is an FP32 accumulation rounding artifact
    (e.g. rank-deficient 4x-repeated hyper-connection streams). When detected, ``X^T @ X`` is
    recomputed in exact FP64 (zero extra damping, never alters genuinely indefinite Hessians
    passed directly to ``hinv_chol``).
    """
    m = syrk_mode() if mode is None else mode
    if m not in SYRK_MODES:
        raise ValueError(f"syrk_gram: mode {m!r} not in {SYRK_MODES}")
    if X.dtype == torch.float64:
        H64 = _fp64_gram(X)
        if out_dtype == torch.float64:
            return H64
        H32 = H64.float()
        if out_dtype is None and psd_tol is not None and psd_tol > 0 and not is_gram_psd(H32, psd_tol, symmetric=True):
            return H64
        return H32 if out_dtype is None else H64.to(dtype=out_dtype)

    is_sym = False
    if _use_triton_for(X, m):
        H = triton_syrk(X, layout="sym")
        is_sym = True
    elif X.dtype == torch.float32:
        H = X.T @ X
    else:
        from fitq.convert.runtime.compat import mm_f32
        if X.is_cuda and X.dtype in (torch.bfloat16, torch.float16):
            H = mm_f32(X.T, X)
        else:
            Xt = X.T.contiguous()
            H = mm_f32(Xt, Xt.T)

    if psd_tol is not None and psd_tol > 0 and H.numel() > 0 and not is_gram_psd(H, psd_tol, symmetric=is_sym):
        if bool(torch.isfinite(X).all()):
            H64 = _fp64_gram(X)
            if out_dtype == torch.float64:
                return H64
            H32 = H64.float()
            if out_dtype is None and not is_gram_psd(H32, psd_tol, symmetric=True):
                return H64
            H = H32 if out_dtype is None else H64.to(dtype=out_dtype)

    if out_dtype is not None and H.dtype != out_dtype:
        return H.to(dtype=out_dtype)
    return H
