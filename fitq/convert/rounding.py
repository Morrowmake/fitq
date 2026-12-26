# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""One-sided block LDLQ (GPTQ with d-column blocks) and its Hessian preparation.

A Hessian that is not positive definite after the stated damping is a hard error (no silent damping retries).

With Hinv = H^-1 = U^T U (U upper triangular), after quantising column block b the optimal (OBS) update of all later
columns is  W[:, rest] -= E_b U_{b,rest},  E_b = (W_b - Q_b) U_bb^-1  (QuIP# LDLQ; QTIP with trellis tiles as blocks).
Updates are applied lazily in batches of `lazy` columns. Per-group scales are fitted on the current, error-updated
weights just before the group's first column (GPTQ semantics).
"""
from __future__ import annotations

from collections.abc import Sequence
import gc
import math
import os
from typing import Any

import torch
from fitq.convert.cholesky import (
    CholeskyFactorCache,
    hinv_chol_batch_cpu_overlapped,
    hinv_chol_cpu_single,
    hinv_onepass_fp64,
    hinv_stock_fp64,
    precompute_ldlq_cpu_single,
    should_use_cpu_cholesky,
    trtri_lower_fp64,
)
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap


class HessianError(RuntimeError):
    pass


def _oom_error_types() -> tuple[type[BaseException], ...]:
    seen: list[type[BaseException]] = []
    for cls in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)):
        if isinstance(cls, type) and cls not in seen:
            seen.append(cls)
    return tuple(seen)


_OOM_ERRORS = _oom_error_types()
_CPU_FALLBACK_MIN_BYTES = 256 << 20   # only check GPU headroom for >= 256 MiB FP64 Hessians
_CUSOLVER_ALLOC_ERR_TOKENS = (
    "cusolverdncreate",
    "cusolver_status_alloc_failed",
    "cusolver_status_internal_error",
)


def is_oom_error(exc: BaseException) -> bool:
    """True if ``exc`` is a PyTorch/CUDA out-of-memory error (never a Cholesky non-PD failure)."""
    if _OOM_ERRORS and isinstance(exc, _OOM_ERRORS):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _is_cusolver_alloc_error(exc: BaseException) -> bool:
    """True if ``exc`` is a cuSOLVER handle/workspace allocation failure (never ``LinAlgError``)."""
    if isinstance(exc, torch.linalg.LinAlgError):
        return False
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(tok in msg for tok in _CUSOLVER_ALLOC_ERR_TOKENS)
    return False


HINV_MODES = ("auto", "fp64", "stock")


def hinv_mode() -> str:
    raw = os.environ.get("FITQ_HINV_MODE", "auto").strip().lower()
    if raw not in HINV_MODES:
        raise ValueError(f"FITQ_HINV_MODE={raw!r}: expected one of {HINV_MODES}")
    return raw


def _hinv_onepass_fp64(H: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Single-pass reverse Cholesky + triangular solve in FP64: U = J @ inv(chol(J H J)) @ J.

    Mathematically identical to upper-Cholesky of H^-1 (2.0x-2.2x faster than 3-pass
    chol -> cholesky_inverse -> chol(upper=True) with ~1e-13 relative error in FP64).
    Frees each FP64 intermediate immediately to keep peak memory bounded.
    """
    return hinv_onepass_fp64(H, out_dtype=out_dtype)


def _hinv_chol_impl(H: torch.Tensor, m: str, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    if m == "stock":
        return hinv_stock_fp64(H, out_dtype=out_dtype)
    if m in ("auto", "fp64"):
        return _hinv_onepass_fp64(H, out_dtype=out_dtype)
    raise ValueError(f"Unhandled mode {m!r}")


def _cuda_avail_bytes(dev: torch.device) -> int:
    free_b, _ = _cap_mem_get_info(dev)
    cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
    return int(free_b) + cached_free


def _lazy_size(n_in: int, d: int, G: int, lazy: int) -> int:
    """Lazy batch width: multiple of d, and either a multiple of G (G <= lazy) or a divisor of G."""
    lazy = max(lazy, d)
    lazy = (lazy // d) * d
    if G <= lazy:
        lazy = math.ceil(lazy / G) * G
    else:
        while G % lazy:
            lazy -= d
            assert lazy > 0
    return min(lazy, n_in)


def prepare_hessian(H: torch.Tensor, W: torch.Tensor, damp: float, *, inplace: bool = False):
    """Dead-input handling (diag <= 0: the input never fires, its weight column is zeroed and H gets 1 there; standard
    GPTQ; counted in the layer stats as dead_in) + relative diagonal damping damp * mean(diag H over live inputs).

    When ``inplace=True`` and ``W`` is contiguous, dead columns are zeroed on ``W`` directly without allocating a clone.
    """
    if H.device == W.device:
        fin_h, fin_w = torch.stack([torch.isfinite(H).all(), torch.isfinite(W).all()]).tolist()
        if not fin_h:
            raise HessianError("prepare_hessian: input Hessian contains NaN or Inf")
        if not fin_w:
            raise HessianError("prepare_hessian: weight matrix contains NaN or Inf")
    else:
        if not bool(torch.isfinite(H).all()):
            raise HessianError("prepare_hessian: input Hessian contains NaN or Inf")
        if not bool(torch.isfinite(W).all()):
            raise HessianError("prepare_hessian: weight matrix contains NaN or Inf")
    # Symmetrization allocates the writable result, so FP64 inputs can be borrowed.
    H = H.to(dtype=torch.float64)
    H = (H + H.T).mul_(0.5)
    diag = torch.diagonal(H)
    dead = diag <= 0
    has_dead = bool(dead.any())
    if has_dead:
        H[dead, :] = 0.0
        H[:, dead] = 0.0
    if not (inplace and W.is_contiguous()):
        W = W.clone()
    if has_dead:
        W[:, dead] = 0
        live = ~dead
        mean_live = diag[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=H.dtype, device=H.device)
    else:
        mean_live = diag.contiguous().mean() if diag.numel() > 0 else torch.tensor(1.0, dtype=H.dtype, device=H.device)
    diag.add_(damp * mean_live)
    if has_dead:
        H[dead, dead] = 1.0
    if not bool(torch.isfinite(H).all()):
        raise HessianError("prepare_hessian: damped Hessian is non-finite")
    return H, W


def _move_cpu_u_to_dev(U_cpu: torch.Tensor, orig_dev: torch.device, out_dtype: torch.dtype | None) -> torch.Tensor:
    if out_dtype is not None and U_cpu.dtype != out_dtype:
        U_cpu = U_cpu.to(dtype=out_dtype)
    if orig_dev.type == "cuda":
        torch.cuda.empty_cache()
    try:
        return U_cpu.to(orig_dev)
    except BaseException as e:
        if orig_dev.type == "cuda" and is_oom_error(e):
            gc.collect()
            torch.cuda.empty_cache()
            return U_cpu.to(orig_dev)
        raise


def hinv_chol(
    H: torch.Tensor,
    what: str = "Hessian",
    *,
    mode: str | None = None,
    out_dtype: torch.dtype | None = None,
    _assume_finite: bool = False,
    cache: CholeskyFactorCache | None = None,
    leader: Any = None,
    use_fingerprint: bool = False,
) -> torch.Tensor:
    """Upper Cholesky factor U of H^-1 in exact FP64. Not positive definite: HessianError (no hidden extra damping).

    Modes (env ``FITQ_HINV_MODE``, default ``auto``):
      - ``auto`` / ``fp64``: exact single-pass FP64 reverse Cholesky + blocked TRTRI
        (1/3 n^3 FLOPs, zero n x n eye allocation, <= 1e-13 relative error in FP64).
      - ``stock``: legacy 3-pass FP64 (chol -> cholesky_inverse -> chol(upper=True)).
    Device routing (env ``FITQ_CHOLESKY_DEVICE``, default ``auto``):
      - Datacenter 1/2-FP64 GPUs stay on GPU (with automatic OOM fallback to exact FP64 CPU).
      - Consumer 1/64-FP64 GPUs auto-route to exact FP64 CPU-BLAS with pinned async H2D/D2H when faster.
    """
    m = hinv_mode() if mode is None else mode
    if m not in HINV_MODES:
        raise ValueError(f"{what}: invalid hinv_chol mode {m!r} (expected one of {HINV_MODES})")
    cache_key: Any = None
    if cache is not None:
        cache_key = cache.make_key(
            H, leader=leader, mode=m, out_dtype=out_dtype, use_fingerprint=use_fingerprint
        )
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
    if not _assume_finite and not bool(torch.isfinite(H).all()):
        raise HessianError(f"{what}: Hessian contains NaN or Inf before Cholesky")
    orig_dev = H.device
    use_cpu_fast = (
        orig_dev.type == "cuda"
        and should_use_cpu_cholesky(
            orig_dev,
            int(H.shape[-1]),
            batch_size=(int(H.shape[0]) if H.dim() == 3 else 1),
        )
    )
    use_cpu_fallback = False
    if orig_dev.type == "cuda" and not use_cpu_fast:
        mat_bytes = int(H.numel()) * 8
        if mat_bytes >= _CPU_FALLBACK_MIN_BYTES:
            # In-place blocked TRTRI cuts peak working set by 1.0x FP64 matrix vs solve_triangular(L, eye).
            if m == "stock":
                extra_mult = 3.5 if H.dtype == torch.float64 else 4.5
            else:
                extra_mult = 2.5 if H.dtype == torch.float64 else 3.5
            need_bytes = int(extra_mult * mat_bytes)
            avail_b = _cuda_avail_bytes(orig_dev)
            if need_bytes > int(0.85 * avail_b):
                torch.cuda.empty_cache()
                avail_b = _cuda_avail_bytes(orig_dev)
            if need_bytes > int(0.85 * avail_b):
                use_cpu_fallback = True
                print(
                    f"  [hinv_chol] {what}: FP64 Cholesky {tuple(H.shape)} (need ~{need_bytes / (1 << 30):.2f} GiB) "
                    f"exceeds free GPU VRAM ({avail_b / (1 << 30):.2f} GiB); running exact FP64 CPU Cholesky",
                    flush=True,
                )
    try:
        if use_cpu_fast:
            U = hinv_chol_cpu_single(H, m, out_dtype=out_dtype)
        elif use_cpu_fallback:
            U_cpu = _hinv_chol_impl(H.detach().cpu(), m, out_dtype=out_dtype)
            U = _move_cpu_u_to_dev(U_cpu, orig_dev, out_dtype)
            del U_cpu
        else:
            try:
                U = _hinv_chol_impl(H, m, out_dtype=out_dtype)
            except BaseException as e:
                if orig_dev.type == "cuda" and (is_oom_error(e) or _is_cusolver_alloc_error(e)):
                    kind = "cuSOLVER handle/alloc error" if _is_cusolver_alloc_error(e) else "OOM"
                    print(
                        f"  [hinv_chol] {what}: GPU FP64 Cholesky {kind} on {tuple(H.shape)}; "
                        f"retrying exact FP64 CPU Cholesky",
                        flush=True,
                    )
                    torch.cuda.empty_cache()
                    U_cpu = _hinv_chol_impl(H.detach().cpu(), m, out_dtype=out_dtype)
                    U = _move_cpu_u_to_dev(U_cpu, orig_dev, out_dtype)
                    del U_cpu
                else:
                    raise
    except BaseException as e:
        if is_oom_error(e):
            raise
        if isinstance(e, (torch.linalg.LinAlgError, RuntimeError)):
            raise HessianError(
                f"{what} is not positive definite after the stated damping (no silent retry; raise the "
                f"damping explicitly or check the statistics): {e}"
            ) from e
        raise
    if not bool(torch.isfinite(U).all()):
        raise HessianError(f"{what}: Cholesky inverse factor U contains NaN or Inf")
    if cache is not None and cache_key is not None:
        cache.put(cache_key, U)
    return U


def _cuda_batch_chunk_size(
    dev: torch.device,
    B: int,
    n: int,
    *,
    extra_mult: float,
    out_bytes_total: int = 0,
    budget_frac: float = 0.65,
) -> int:
    """Choose a memory-safe chunk size ``1 <= chunk_b <= B`` for batched FP64 Hessian work on CUDA."""
    if B <= 1:
        return B
    mat_bytes = max(1, int(n) * int(n) * 8)
    need_per = max(1, int(extra_mult * mat_bytes))
    avail_b = _cuda_avail_bytes(dev)
    usable = int(budget_frac * avail_b) - int(out_bytes_total)
    if need_per * B > usable:
        torch.cuda.empty_cache()
        avail_b = _cuda_avail_bytes(dev)
        usable = int(budget_frac * avail_b) - int(out_bytes_total)
    return max(1, min(B, max(0, usable) // need_per))


def _hinv_chol_batch_try(
    Hs: torch.Tensor,
    m: str,
    out_dtype: torch.dtype | None,
    *,
    assume_finite: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, str | None]:
    """Run batched finite check + FP64 hinv_chol in its own frame so OOM releases temporaries before fallback."""
    if not assume_finite and not bool(torch.isfinite(Hs).all()):
        return None, None, "input_nonfinite"
    B, n, _ = Hs.shape
    dev = Hs.device
    if m == "stock":
        Hd = Hs.double()
        L, info = torch.linalg.cholesky_ex(Hd, check_errors=False)
        if Hd is not Hs:
            del Hd
        if bool((info != 0).any()):
            return None, info, None
        Hinv = torch.cholesky_inverse(L)
        del L
        U, info2 = torch.linalg.cholesky_ex(Hinv, upper=True, check_errors=False)
        del Hinv
        if bool((info2 != 0).any()):
            return None, info2, None
        if out_dtype is not None and U.dtype != out_dtype:
            U = U.to(dtype=out_dtype)
    elif m in ("auto", "fp64"):
        Hrev = Hs.flip(-2, -1) if Hs.dtype == torch.float64 else Hs.flip(-2, -1).double()
        Lrev, info = torch.linalg.cholesky_ex(Hrev, check_errors=False)
        del Hrev
        if bool((info != 0).any()):
            return None, info, None
        try:
            Urev = trtri_lower_fp64(Lrev, inplace=True, assume_lower_zero=True)
        except torch.linalg.LinAlgError:
            del Lrev
            return None, torch.ones((B,), dtype=torch.int32, device=dev), None
        del Lrev
        if out_dtype is not None and out_dtype != torch.float64:
            U = Urev.to(dtype=out_dtype).flip(-2, -1)
        else:
            U = Urev.flip(-2, -1)
        del Urev
    else:
        raise ValueError(f"Unhandled mode {m!r}")
    if not bool(torch.isfinite(U).all()):
        del U
        return None, None, "output_nonfinite"
    return U, None, None


def hinv_chol_batch(
    Hs: torch.Tensor,
    whats: Sequence[str] | None = None,
    *,
    mode: str | None = None,
    out_dtype: torch.dtype | None = None,
    _assume_finite: bool = False,
) -> torch.Tensor:
    """Batched upper Cholesky factor ``U`` of ``H^-1`` in exact FP64 for ``[B, n, n]`` symmetric PD matrices.

    Memory-chunked on CUDA with logged OOM fallback to per-item ``hinv_chol`` (and its exact FP64 CPU fallback).
    On consumer 1/64-FP64 GPUs (or ``FITQ_CHOLESKY_DEVICE=cpu``), executes via overlapped pinned CPU-BLAS FP64.
    Preserves column-major inner strides ``(1, n)`` across singleton, chunked, CPU, and OOM-recovery paths.
    Any non-finite or non-PD element raises the same ``HessianError`` naming the failing tensor (no silent retry).
    """
    if Hs.dim() != 3 or Hs.shape[1] != Hs.shape[2]:
        raise ValueError(f"hinv_chol_batch: expected [B, n, n] tensor, got {tuple(Hs.shape)}")
    B, n, _ = Hs.shape
    if whats is None:
        labels = [f"Hessian[{i}]" for i in range(B)]
    else:
        if len(whats) != B:
            raise ValueError(f"hinv_chol_batch: len(whats)={len(whats)} != batch size {B}")
        labels = list(whats)
    m = hinv_mode() if mode is None else mode
    if m not in HINV_MODES:
        raise ValueError(f"hinv_chol_batch: invalid hinv_chol mode {m!r} (expected one of {HINV_MODES})")
    res_dtype = out_dtype if out_dtype is not None else torch.float64
    if B == 0:
        return torch.empty((0, n, n), dtype=res_dtype, device=Hs.device).transpose(-1, -2)
    if Hs.device.type == "cuda" and should_use_cpu_cholesky(Hs.device, n, batch_size=B):
        return hinv_chol_batch_cpu_overlapped(
            Hs, labels, m, out_dtype, err_cls=HessianError, assume_finite=_assume_finite
        )
    if B == 1 or Hs.device.type != "cuda":
        seq = [hinv_chol(Hs[i], labels[i], mode=m, out_dtype=out_dtype, _assume_finite=_assume_finite) for i in range(B)]
        out = torch.empty((B, n, n), dtype=res_dtype, device=Hs.device).transpose(-1, -2)
        for i, u in enumerate(seq):
            out[i].copy_(u)
        return out

    dev = Hs.device
    elem_bytes = 4 if res_dtype == torch.float32 else 8
    out_bytes = B * n * n * elem_bytes
    if m == "stock":
        extra_mult = 3.5 if Hs.dtype == torch.float64 else 4.5
    else:
        extra_mult = 2.5 if Hs.dtype == torch.float64 else 3.5
    chunk_b = _cuda_batch_chunk_size(dev, B, n, extra_mult=extra_mult, out_bytes_total=out_bytes)

    # Preserve column-major inner stride (1, n) matching single-matrix hinv_chol so downstream
    # cuBLAS GEMMs (e.g. twosided._Job.UoA_all_rev) select the identical kernel.
    out: torch.Tensor | None = None
    for s0 in range(0, B, chunk_b):
        s1 = min(B, s0 + chunk_b)
        sub = Hs[s0:s1]
        if s1 - s0 == 1:
            if out is None:
                out = torch.empty((B, n, n), dtype=res_dtype, device=dev).transpose(-1, -2)
            out[s0].copy_(hinv_chol(sub[0], labels[s0], mode=m, out_dtype=out_dtype, _assume_finite=_assume_finite))
            continue
        oom = False
        U_sub: torch.Tensor | None = None
        bad_info: torch.Tensor | None = None
        nf_kind: str | None = None
        try:
            if _assume_finite:
                U_sub, bad_info, nf_kind = _hinv_chol_batch_try(sub, m, out_dtype, assume_finite=True)
            else:
                U_sub, bad_info, nf_kind = _hinv_chol_batch_try(sub, m, out_dtype)
        except BaseException as e:
            if is_oom_error(e) or _is_cusolver_alloc_error(e):
                oom = True
            else:
                raise
        if oom:
            print(
                f"  [hinv_chol_batch] GPU FP64 Cholesky OOM on chunk {s1 - s0}x({n},{n}); "
                f"falling back to per-item hinv_chol",
                flush=True,
            )
            torch.cuda.empty_cache()
            if out is None:
                out = torch.empty((B, n, n), dtype=res_dtype, device=dev).transpose(-1, -2)
            for k in range(s1 - s0):
                out[s0 + k].copy_(
                    hinv_chol(sub[k], labels[s0 + k], mode=m, out_dtype=out_dtype, _assume_finite=_assume_finite)
                )
            continue
        if nf_kind == "input_nonfinite":
            for k in range(s1 - s0):
                if not bool(torch.isfinite(sub[k]).all()):
                    raise HessianError(f"{labels[s0 + k]}: Hessian contains NaN or Inf before Cholesky")
            raise HessianError(f"{labels[s0]}: Hessian contains NaN or Inf before Cholesky")
        if bad_info is not None:
            bad_idx = int((bad_info != 0).nonzero(as_tuple=False)[0].item())
            # Delegate failing slice to hinv_chol for identical HessianError formatting and no silent retry
            hinv_chol(sub[bad_idx], labels[s0 + bad_idx], mode=m, out_dtype=out_dtype)
            raise HessianError(f"{labels[s0 + bad_idx]} is not positive definite after the stated damping")
        if nf_kind == "output_nonfinite":
            # Delegate per-item to pinpoint the exact failing slice without retaining a chunk allocation
            for k in range(s1 - s0):
                hinv_chol(sub[k], labels[s0 + k], mode=m, out_dtype=out_dtype)
            raise HessianError(f"{labels[s0]}: Cholesky inverse factor U contains NaN or Inf")
        assert U_sub is not None
        # Zero-copy fast path when the entire batch ran in one chunk and already has column-major (1, n) strides.
        if out is None and s0 == 0 and s1 == B and (n <= 1 or (U_sub.stride(-2) == 1 and U_sub.stride(-1) == n)):
            return U_sub
        if out is None:
            out = torch.empty((B, n, n), dtype=res_dtype, device=dev).transpose(-1, -2)
        out[s0:s1].copy_(U_sub)
        del U_sub
    assert out is not None
    return out


def _prepare_hessians_batch_fp64(
    Hs: Sequence[torch.Tensor],
    damp: float,
    whats: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-sized FP64 batch equivalent of ``prepare_hessian`` with scalar-identical dead masking and damping.

    Returns ``(Hc_fp64 [B, n, n], dead [B, n] bool)``.
    """
    B = len(Hs)
    if len(whats) != B:
        raise ValueError(f"_prepare_hessians_batch_fp64: len(whats)={len(whats)} != batch size {B}")
    if B == 0:
        raise ValueError("_prepare_hessians_batch_fp64: empty Hessian batch")
    n = int(Hs[0].shape[0])
    dev = Hs[0].device
    # Allocate one FP64 buffer directly instead of holding a list of converted FP64 copies plus a stack
    Hc = torch.empty((B, n, n), dtype=torch.float64, device=dev)
    for i, H in enumerate(Hs):
        Hc[i].copy_(H)
    in_fin = torch.isfinite(Hc).all()
    Hc = (Hc + Hc.transpose(-1, -2)).mul_(0.5)
    diag = Hc.diagonal(dim1=-2, dim2=-1)
    dead = diag <= 0
    # Single CPU-GPU sync for both input finiteness and dead-channel detection (replaces B+1 sequential syncs).
    fin_ok, has_dead = torch.stack([in_fin, dead.any()]).tolist()
    if not fin_ok:
        for H, w in zip(Hs, whats):
            if not bool(torch.isfinite(H).all()):
                raise HessianError(f"{w}: input Hessian contains NaN or Inf")
        raise HessianError(f"{whats[0]}: input Hessian contains NaN or Inf")
    if has_dead:
        live = ~dead
        # Explicit zero fill avoids signed zeros and Inf*0 -> NaN on extreme off-diagonals
        Hc.masked_fill_(dead.unsqueeze(1) | dead.unsqueeze(2), 0.0)
        live_any = live.any(dim=1).tolist()
        mean_live = torch.empty((B,), dtype=torch.float64, device=dev)
        for i in range(B):
            if live_any[i]:
                mean_live[i] = diag[i][live[i]].mean()
            else:
                mean_live[i] = 1.0
    else:
        # Contiguous 1D slice matches prepare_hessian's diag[live].mean() to 0 ULP with 0 CPU-GPU syncs
        d_c = diag.contiguous()
        mean_live = torch.stack([d_c[i].mean() for i in range(B)])
    diag.add_((damp * mean_live).unsqueeze(1))
    if has_dead:
        diag.masked_fill_(dead, 1.0)
    if not bool(torch.isfinite(Hc).all()):
        for i in range(B):
            if not bool(torch.isfinite(Hc[i]).all()):
                raise HessianError(f"{whats[i]}: damped Hessian is non-finite")
    return Hc, dead


def _precompute_ldlq_chunk_try(
    Hs: Sequence[torch.Tensor],
    damp: float,
    d: int,
    whats: Sequence[str],
    *, _share_batch: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """Run batched prep + FP64 Cholesky + diagonal block inversion for one memory-bounded chunk."""
    B = len(Hs)
    Hc, dead = _prepare_hessians_batch_fp64(Hs, damp, whats)
    Us = hinv_chol_batch(Hc, [f"{w}: input Hessian" for w in whats], out_dtype=torch.float32, _assume_finite=True)
    del Hc
    n_in = int(Us.shape[1])
    Ubinvs: torch.Tensor | None = None
    if d > 1:
        nb = n_in // d
        Ub = Us.view(B, nb, d, nb, d).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
        eye_d = torch.eye(d, device=Us.device, dtype=Us.dtype).expand(B, nb, d, d).contiguous()
        Ubinvs = torch.linalg.solve_triangular(Ub, eye_d, upper=True)
        del Ub, eye_d
        if not bool(torch.isfinite(Ubinvs).all()):
            for i in range(B):
                if not bool(torch.isfinite(Ubinvs[i]).all()):
                    raise HessianError(f"{whats[i]}: triangular block inverse Ubinv contains NaN or Inf")
    return [
        (dead[i].clone(), Us[i] if _share_batch else Us[i].clone(), None if Ubinvs is None else Ubinvs[i].clone())
        for i in range(B)
    ]


def precompute_ldlq_batch(
    Hs: Sequence[torch.Tensor],
    damp: float,
    d: int,
    whats: Sequence[str],
    *, _share_batch: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """Memory-chunked batched equivalent of ``precompute_ldlq`` for same-shape CUDA input Hessians."""
    B = len(Hs)
    if len(whats) != B:
        raise ValueError(f"precompute_ldlq_batch: len(whats)={len(whats)} != batch size {B}")
    if B == 0:
        return []
    if B == 1 or Hs[0].device.type != "cuda":
        return [precompute_ldlq(H, damp, d, w) for H, w in zip(Hs, whats)]

    dev = Hs[0].device
    n = int(Hs[0].shape[0])
    out_bytes = B * n * n * 4
    chunk_b = _cuda_batch_chunk_size(dev, B, n, extra_mult=5.5, out_bytes_total=out_bytes)
    results: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    for s0 in range(0, B, chunk_b):
        s1 = min(B, s0 + chunk_b)
        sub_h = Hs[s0:s1]
        sub_w = whats[s0:s1]
        if s1 - s0 == 1:
            results.append(precompute_ldlq(sub_h[0], damp, d, sub_w[0]))
            continue
        oom = False
        chunk_res = None
        try:
            chunk_res = _precompute_ldlq_chunk_try(sub_h, damp, d, sub_w, _share_batch=_share_batch and chunk_b >= B)
        except BaseException as e:
            if is_oom_error(e) or _is_cusolver_alloc_error(e):
                oom = True
            else:
                raise
        if oom:
            print(
                f"  [precompute_ldlq_batch] GPU OOM on chunk {s1 - s0}x({n},{n}); "
                f"falling back to per-item precompute_ldlq",
                flush=True,
            )
            torch.cuda.empty_cache()
            for H_i, w_i in zip(sub_h, sub_w):
                results.append(precompute_ldlq(H_i, damp, d, w_i))
        else:
            assert chunk_res is not None
            results.extend(chunk_res)
    return results


def precompute_ldlq(
    H: torch.Tensor,
    damp: float,
    d: int,
    what: str = "Hessian",
    *,
    cache: CholeskyFactorCache | None = None,
    leader: Any = None,
    use_fingerprint: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Precompute ``(dead_mask, U, Ubinv)`` once for a shared input Hessian ``H`` (e.g. ``lm_head`` / row-sharded dense).

    Bit-identical to calling ``prepare_hessian`` + ``hinv_chol`` + ``solve_triangular`` inside ``_ldlq_steps``.
    When ``cache`` is supplied, deduplicates redundant Cholesky factorisations by ``(leader, damp, d)`` or
    exact matrix fingerprint (``use_fingerprint=True``).
    """
    cache_key: Any = None
    if cache is not None:
        cache_key = cache.make_key(
            H,
            leader=leader,
            damp=damp,
            d=d,
            mode=hinv_mode(),
            out_dtype=torch.float32,
            use_fingerprint=use_fingerprint,
        )
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
    if H.device.type == "cuda" and should_use_cpu_cholesky(H.device, int(H.shape[-1])):
        res = precompute_ldlq_cpu_single(H, damp, d, what, mode=hinv_mode(), err_cls=HessianError)
        if cache is not None and cache_key is not None:
            cache.put(cache_key, res)
        return res
    Hc = H.to(dtype=torch.float64, copy=True)
    in_fin = torch.isfinite(Hc).all()
    Hc = (Hc + Hc.T).mul_(0.5)
    diag = torch.diagonal(Hc)
    dead = diag <= 0
    fin_ok, has_dead = torch.stack([in_fin, dead.any()]).tolist()
    if not fin_ok:
        raise HessianError(f"{what}: input Hessian contains NaN or Inf")
    if has_dead:
        Hc[dead, :] = 0.0
        Hc[:, dead] = 0.0
        live = ~dead
        mean_live = diag[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=Hc.dtype, device=Hc.device)
    else:
        mean_live = diag.contiguous().mean() if diag.numel() > 0 else torch.tensor(1.0, dtype=Hc.dtype, device=Hc.device)
    diag.add_(damp * mean_live)
    if has_dead:
        Hc[dead, dead] = 1.0
    if not bool(torch.isfinite(Hc).all()):
        raise HessianError(f"{what}: damped Hessian is non-finite")
    U = hinv_chol(Hc, f"{what}: input Hessian", out_dtype=torch.float32, _assume_finite=True)
    del Hc
    n_in = int(U.shape[0])
    Ubinv = None
    if d > 1:
        nb = n_in // d
        Ub = U.view(nb, d, nb, d).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        Ubinv = torch.linalg.solve_triangular(Ub, torch.eye(d, device=U.device, dtype=U.dtype).expand_as(Ub).contiguous(), upper=True)
        if not bool(torch.isfinite(Ubinv).all()):
            raise HessianError(f"{what}: triangular block inverse Ubinv contains NaN or Inf")
    res = (dead, U, Ubinv)
    if cache is not None and cache_key is not None:
        cache.put(cache_key, res)
    return res


def ldlq(
    W: torch.Tensor,
    H: torch.Tensor,
    q,
    damp: float = 0.01,
    lazy: int = 128,
    what: str = "?",
    *,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Block LDLQ (block_cols d). Returns the dequantised weight [out, in] (fp32).

    When ``inplace=True``, callers certify that ``W`` will not be read again after rounding so LDLQ can
    apply error feedback directly on ``W`` without allocating an extra ``[out, in]`` FP32 clone.
    """
    from fitq.convert.enc import pmvit
    from fitq.convert.rounding_fast import can_use_plain_triton, ldlq_plain_triton

    if can_use_plain_triton(W, q, lazy):
        return ldlq_plain_triton(W, H, q, damp, lazy, what, precomputed=precomputed, inplace=inplace)

    with pmvit.deferred_status(every=32, allow_split_microbatch=True):
        steps = _ldlq_steps(W, H, q, damp, lazy, what, precomputed=precomputed, inplace=inplace)
        try:
            wb, col = next(steps)
            while True:
                wb, col = steps.send(q.quantize(wb, col))
        except StopIteration as done:
            return done.value


def _batch_precompute_ldlq_multi(
    jobs,
    damp: float,
) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """Deduplicate and batch same-shape input Hessians in an isolated frame so temporaries release immediately.

    Deduplicates both identical tensor objects and storage-identical views (e.g. row-sharded dense linears
    sharing the same ``H_in``), including when a single unique ``H`` is shared across ``>= 2`` jobs.
    """
    pre_by_key: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
    if len(jobs) <= 1:
        return pre_by_key
    uniq_by_shape: dict[tuple, list[tuple[tuple, torch.Tensor, str]]] = {}
    storage_to_keys: dict[tuple, list[tuple[int, int]]] = {}
    storage_counts: dict[tuple, int] = {}
    for W, H, q, what in jobs:
        d_q = getattr(q, "block_cols", 1)
        if (
            H.dim() != 2
            or H.shape[0] != H.shape[1]
            or W.dim() != 2
            or H.shape[0] != W.shape[1]
            or H.shape[0] % d_q != 0
        ):
            continue
        id_key = (id(H), d_q)
        s_key = (
            int(H.data_ptr()),
            int(H.storage_offset()),
            tuple(int(s) for s in H.shape),
            tuple(int(s) for s in H.stride()),
            H.dtype,
            H.device,
            d_q,
        )
        storage_counts[s_key] = storage_counts.get(s_key, 0) + 1
        keys_list = storage_to_keys.setdefault(s_key, [])
        if id_key not in keys_list:
            keys_list.append(id_key)
        if storage_counts[s_key] == 1:
            uniq_by_shape.setdefault((H.device, int(H.shape[0]), d_q), []).append((s_key, H, what))
    for (dev, _, d_q), entries in uniq_by_shape.items():
        if dev.type == "cuda" and len(entries) >= 2:
            pres = precompute_ldlq_batch(
                [e[1] for e in entries], damp, d_q, [e[2] for e in entries],
                _share_batch=len(entries) == len(jobs) and d_q == 16,
            )
            for (s_key, _, _), pre in zip(entries, pres):
                for id_key in storage_to_keys[s_key]:
                    pre_by_key[id_key] = pre
        else:
            for s_key, H_e, what_e in entries:
                if storage_counts[s_key] >= 2:
                    pre = precompute_ldlq(H_e, damp, d_q, what_e)
                    for id_key in storage_to_keys[s_key]:
                        pre_by_key[id_key] = pre
    return pre_by_key


def ldlq_multi(
    jobs,
    quantize_many,
    damp: float = 0.01,
    lazy: int = 128,
    *,
    inplace: bool | Sequence[bool] = False,
    precomputed_by_id: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] | None = None,
) -> list[torch.Tensor]:
    """Block LDLQ of several matrices in lockstep: column block s of every matrix that has one is quantised
    in one `quantize_many(qs, blocks, cols)` call (one encoder call over all their tiles; each tile is its own
    sequence, so every matrix gets the blocks `ldlq` alone gives it). Each matrix's arithmetic is `ldlq`'s, in the same
    order. jobs: list of (W, H, q, what). Returns the dequantised weights in job order."""
    from fitq.convert.enc import pmvit
    from fitq.convert.rounding_fast import can_batch_onesided_jobs, ldlq_multi_batched

    if isinstance(inplace, bool):
        inplace_flags = [inplace] * len(jobs)
    else:
        inplace_flags = [bool(v) for v in inplace]
        if len(inplace_flags) != len(jobs):
            raise ValueError(f"ldlq_multi: inplace length {len(inplace_flags)} != jobs length {len(jobs)}")
    if precomputed_by_id:
        missing = [j for j in jobs if (id(j[1]), getattr(j[2], "block_cols", 1)) not in precomputed_by_id]
        pre_by_key = _batch_precompute_ldlq_multi(missing, damp) if len(missing) > 1 else {}
        pre_by_key.update(precomputed_by_id)
    else:
        pre_by_key = _batch_precompute_ldlq_multi(jobs, damp)

    if can_batch_onesided_jobs(jobs, quantize_many, lazy):
        batched_res = ldlq_multi_batched(jobs, quantize_many, pre_by_key, damp, lazy, inplace_flags)
        if batched_res is not None:
            return batched_res

    with pmvit.deferred_status(every=32, allow_split_microbatch=True):
        steps = [
            _ldlq_steps(
                W,
                H,
                q,
                damp,
                lazy,
                what,
                precomputed=pre_by_key.get((id(H), getattr(q, "block_cols", 1))),
                inplace=flag,
            )
            for (W, H, q, what), flag in zip(jobs, inplace_flags)
        ]
        pre_by_key.clear()
        qs = [j[2] for j in jobs]
        out: list[torch.Tensor | None] = [None] * len(jobs)
        live = {i: next(g) for i, g in enumerate(steps)}   # i -> (wb, col) awaiting its quantised block
        while live:
            idx = list(live)
            qbs = quantize_many([qs[i] for i in idx], [live[i][0] for i in idx], [live[i][1] for i in idx])
            for i, qb in zip(idx, qbs):
                try:
                    live[i] = steps[i].send(qb)
                except StopIteration as done:
                    out[i] = done.value
                    del live[i]
        return out


def _ldlq_steps(
    W: torch.Tensor,
    H: torch.Tensor,
    q,
    damp: float,
    lazy: int,
    what: str,
    *,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    inplace: bool = False,
):
    """`ldlq`'s body as a generator: yields (block, first column) for every quantisation and receives the dequantised
    block; returns Q (fp32 [out, in])."""
    W_in = W.float()
    # Non-fp32 inputs already produced a private copy via .float(); contiguous buffers can be mutated in place
    # when the caller opted in via inplace=True (never aliasing overlapping/broadcast views).
    owns_w = (inplace or (W_in is not W)) and W_in.is_contiguous()
    n_out, n_in = W_in.shape
    q.fit(W_in, H)
    d = q.block_cols
    refit_fn = getattr(q, "refit_row_scales", None)
    need_ref = callable(refit_fn)
    if precomputed is not None:
        if not torch.isfinite(W_in).all():
            raise ValueError(f"{what}: weight matrix contains non-finite values")
        dead, U, Ubinv = precomputed
        if not torch.isfinite(U).all() or (Ubinv is not None and not torch.isfinite(Ubinv).all()):
            raise ValueError(f"{what}: non-finite precomputed Hessian factor")
        has_dead = bool(dead.any())
        if need_ref:
            if has_dead:
                W_ref = W_in if owns_w else W_in.clone()
                W_ref[:, dead] = 0
                W_work = W_ref.clone()
            else:
                # W_in is untouched during LDLQ; keep it read-only as W_ref and mutate a single working clone.
                W_ref = W_in
                W_work = W_in.clone()
        else:
            W_ref = None
            W_work = W_in if owns_w else W_in.clone()
            if has_dead:
                W_work[:, dead] = 0
    else:
        if need_ref:
            if owns_w and bool(torch.isfinite(H).all()) and bool((torch.diagonal(H) <= 0).any()):
                Hd, W_ref = prepare_hessian(H, W_in, damp, inplace=True)
                W_work = W_ref.clone()
            else:
                Hd, W_work = prepare_hessian(H, W_in, damp, inplace=False)
                W_ref = W_work.clone() if bool((torch.diagonal(H) <= 0).any()) else W_in
        else:
            Hd, W_work = prepare_hessian(H, W_in, damp, inplace=owns_w)
            W_ref = None
        U = hinv_chol(Hd, f"{what}: input Hessian", out_dtype=torch.float32, _assume_finite=True)
        del Hd
        Ubinv = None
        if d > 1:
            nb = n_in // d
            Ub = U.view(nb, d, nb, d).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
            Ubinv = torch.linalg.solve_triangular(Ub, torch.eye(d, device=W_work.device, dtype=U.dtype).expand_as(Ub).contiguous(), upper=True)
            if not torch.isfinite(Ubinv).all():
                raise ValueError(f"{what}: non-finite Hessian inverse factor")
    G = q.group_cols(n_in)
    assert G % d == 0 and n_in % d == 0, (G, d, n_in)
    B = _lazy_size(n_in, d, G, lazy)
    Q = torch.empty_like(W_work)
    use_fused_q = bool(getattr(q, "_supports_ldlq_fused", False) and d == 16 and W_work.is_cuda)
    W1_buf = torch.empty((n_out, B), dtype=W_work.dtype, device=W_work.device)
    E1_buf = torch.empty((n_out, B), dtype=W_work.dtype, device=W_work.device) if B < n_in else None
    for i1 in range(0, n_in, B):
        i2 = min(i1 + B, n_in)
        bw = i2 - i1
        if i1 % G == 0 and G > B:
            q.fit_group(W_work[:, i1:i1 + G], i1)  # all earlier feedback already applied to W_work[:, i1:]
        W1 = W1_buf[:, :bw]
        W1.copy_(W_work[:, i1:i2])
        E1 = E1_buf[:, :bw] if (E1_buf is not None and i2 < n_in) else None
        U1 = U[i1:i2, i1:i2]
        for j in range(0, i2 - i1, d):
            col = i1 + j
            if col % G == 0 and G <= B:
                q.fit_group(W1[:, j:j + G], col)
            wb = W1[:, j:j + d]
            need_fb = (j + d < i2 - i1 or i2 < n_in)
            q_dst = Q[:, col:col + d] if use_fused_q else None
            if use_fused_q:
                q._ldlq_out_dst = q_dst
                q._ldlq_want_diff = need_fb
            qb = yield wb, col
            diff_fb = getattr(q, "last_diff", None) if use_fused_q else None
            if use_fused_q:
                q.last_diff = None
            if qb is not q_dst:
                Q[:, col:col + d] = qb
            if need_fb:
                err = diff_fb if diff_fb is not None else (wb - qb)
                if d == 1:
                    e = err / U1[j, j]
                else:
                    e = err @ Ubinv[col // d]
                if j + d < i2 - i1:
                    W1[:, j + d:] -= e @ U1[j:j + d, j + d:]
                if E1 is not None:
                    E1[:, j:j + d] = e
        if i2 < n_in:
            from fitq.convert.dense_row_shard import sub_mm_row_invariant
            sub_mm_row_invariant(W_work[:, i2:], E1, U[i1:i2, i2:])
    del W_work, U, Ubinv
    if W_ref is not None:
        Q = refit_fn(W_ref, H, Q)
    return Q


def proxy_errors(
    W: torch.Tensor,
    Q: torch.Tensor,
    H: torch.Tensor,
    Ho: torch.Tensor | None = None,
) -> tuple[float, float | None]:
    """Compute relative one-sided ``proxy`` and optional two-sided ``proxy2`` sharing ``dW @ H`` and ``W @ H``.

    Prescales operands by exact powers of two before forming quadratic sums in fp64 so large-magnitude
    weights/Hessians cannot overflow fp32 into inf/inf = NaN. When ``Ho`` is provided (scale-invariant
    original-basis output Hessian), orthogonal invariance guarantees ``tr(Ho dW H dW^T) / tr(Ho W H W^T)``
    matches rotated-basis ``proxy2(V W U^T, V Q U^T, U H U^T, V Ho V^T)`` without storing rotated ``Ho``.
    """
    Wf = W.float()
    dW = Wf - Q.float()
    Hf = H.float()
    w_max = float(torch.maximum(Wf.abs().amax(), dW.abs().amax()).item())
    h_max = float(Hf.abs().amax().item())
    if w_max == 0.0 or h_max == 0.0:
        return 0.0, (0.0 if Ho is not None else None)
    if not (math.isfinite(w_max) and math.isfinite(h_max)):
        return float("nan"), (float("nan") if Ho is not None else None)
    w_scale = math.ldexp(1.0, -math.frexp(w_max)[1])
    h_scale = math.ldexp(1.0, -math.frexp(h_max)[1])
    Ws = Wf * w_scale
    dWs = dW * w_scale
    Hs = Hf * h_scale
    dWH = dWs @ Hs
    WH = Ws @ Hs
    num = (dWH.double() * dWs.double()).sum()
    den = (WH.double() * Ws.double()).sum()
    if float(den.item()) <= 0.0:
        p1 = 0.0 if float(num.item()) <= 0.0 else float("inf")
    else:
        p1 = float((num / den).item())
    p2: float | None = None
    if Ho is not None:
        Hof = Ho.float()
        num2 = (dWH.double() * (Hof @ dWs).double()).sum()
        den2 = (WH.double() * (Hof @ Ws).double()).sum()
        p2 = float((num2 / den2.clamp_min(1e-30)).item())
    return p1, p2


def proxy_error(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> float:
    """Relative Hessian-weighted error tr(dW H dW^T) / tr(W H W^T)."""
    return proxy_errors(W, Q, H, None)[0]
