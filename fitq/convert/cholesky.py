# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Exact FP64 Cholesky helpers, hardware FP64-tier auto-detection, and overlapped CPU-BLAS fast path.

Consumer and workstation GPUs (e.g. compute capabilities 7.5, 8.6, 8.9, 12.0, 12.1) provide 1/64 FP64
throughput relative to FP32, whereas datacenter GPUs (7.0, 8.0, 9.0, 10.x) provide 1/2 FP64.
All Cholesky factorisations and triangular solves here stay in exact FP64 (never downgraded to FP32).
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import os
import threading
import time
from typing import TYPE_CHECKING, Any

from fitq._lazy import lazy_torch

if TYPE_CHECKING:
    import torch
else:
    torch: Any = lazy_torch()

_UNSET = object()
_SCIPY_DTRTRI_UNSET = object()
_SCIPY_DTRTRI: Any = _SCIPY_DTRTRI_UNSET


def _get_scipy_dtrtri() -> Any:
    """Lazily import ``scipy.linalg.lapack.dtrtri`` so CLI commands without SciPy/Torch stay fast."""
    global _SCIPY_DTRTRI
    if _SCIPY_DTRTRI is _SCIPY_DTRTRI_UNSET:
        try:
            from scipy.linalg.lapack import dtrtri as _dtrtri

            _SCIPY_DTRTRI = _dtrtri
        except Exception:
            _SCIPY_DTRTRI = None
    return _SCIPY_DTRTRI

CHOLESKY_DEVICES = ("auto", "cpu", "gpu")

# Datacenter architectures with 1/2-rate FP64 (default stays GPU).
_HIGH_FP64_CAPS = frozenset({(6, 0), (7, 0), (8, 0), (9, 0)})
# Consumer / workstation / inference architectures with 1/64 (or 1/32) FP64.
_LOW_FP64_CAPS = frozenset({(7, 5), (8, 6), (8, 7), (8, 9)})

# Auto CPU-BLAS threshold on 1/64-FP64 consumer/workstation GPUs: small MoE Hessians (D <= 2048) stay on GPU,
# while large dense Hessians (D >= 4096, e.g. 4096..22016) route to exact FP64 CPU-BLAS + async background prefetch.
_AUTO_CPU_MIN_DIM = 4096
# Probe at the actual CPU-routing threshold (4096) so small-matrix PCIe/thread overhead never causes
# false-negative cpu_faster=False on 1/64-FP64 consumer GPUs; step down to 2048 only on very tight VRAM.
_PROBE_DIM = 4096
_PROBE_FALLBACK_DIM = 2048
_PROBE_4096_MIN_FREE_BYTES = 640 << 20
# Blocked recursive exact-FP64 TRTRI leaf sizes (1/3 n^3 FLOPs, zero full n x n eye allocation).
_TRTRI_LEAF_CPU = 128
_TRTRI_LEAF_CUDA = 256
# On CUDA, blocked recursive TRTRI beats single cuBLAS solve_triangular(L, I) only at D >= 5120
# (avoids multi-kernel overhead at D <= 4096 while saving O(n^2) FP64 eye VRAM at large D).
_CUDA_TRTRI_MIN_DIM = 5120
# Cap single-matrix MKL/OpenBLAS FP64 Cholesky threads to avoid cross-CCX/NUMA barrier thrashing on 64+ core hosts.
_SINGLE_CPU_MAX_THREADS = 32
_DEFAULT_PREFETCH_MAX_VRAM_FRAC = 0.45

_CACHE_LOCK = threading.Lock()
_THREADS_LOCK = threading.Lock()
_ACTIVE_THREAD_OVERRIDES = 0
_SAVED_NUM_THREADS: int | None = None
_LOW_FP64_CACHE: dict[int, bool] = {}
_PROBE_CACHE: dict[tuple[int, int, int], dict[str, float | bool]] = {}


def clear_cholesky_cache() -> None:
    """Clear cached hardware FP64-tier detections and micro-probe results (primarily for tests)."""
    with _CACHE_LOCK:
        _LOW_FP64_CACHE.clear()
        _PROBE_CACHE.clear()


def cholesky_device_mode() -> str:
    """Return validated ``FITQ_CHOLESKY_DEVICE`` setting (``auto`` | ``cpu`` | ``gpu``)."""
    raw = os.environ.get("FITQ_CHOLESKY_DEVICE", "auto").strip().lower()
    if raw not in CHOLESKY_DEVICES:
        raise ValueError(f"FITQ_CHOLESKY_DEVICE={raw!r}: expected one of {CHOLESKY_DEVICES}")
    return raw


def _available_cpu_threads() -> int:
    try:
        aff = os.sched_getaffinity(0)
        if aff:
            return max(1, len(aff))
    except (AttributeError, OSError):
        pass
    return max(1, os.cpu_count() or 1)


def _normalize_cuda_device(device: torch.device | str | int | None) -> torch.device | None:
    if device is None:
        if not torch.cuda.is_available():
            return None
        return torch.device("cuda", torch.cuda.current_device())
    dev = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    if dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _classify_compute_capability(major: int, minor: int) -> bool | None:
    """Return True for known 1/64-FP64 consumer/workstation caps, False for 1/2-FP64 datacenter, None if unknown."""
    cap = (int(major), int(minor))
    if cap in _HIGH_FP64_CAPS or major == 10:
        return False
    if cap in _LOW_FP64_CAPS or major == 12 or major < 7:
        return True
    return None


def _trtri_lower_blocked_fp64(L: torch.Tensor, *, leaf: int) -> torch.Tensor:
    """In-place recursive blocked exact-FP64 lower-triangular inverse (1/3 n^3 FLOPs, zero n x n eye).

    Uses two exact-FP64 TRSMs on the off-diagonal block ``X21 = -L22^{-1} L21 L11^{-1}`` before
    recursively inverting the diagonal blocks ``L11`` and ``L22``. Works identically for 2-D
    ``[n, n]`` and batched 3-D ``[B, n, n]`` tensors on both CPU and CUDA while preserving inner
    column-major strides ``(1, n)``.
    """
    n = int(L.shape[-1])
    if n == 0 or L.numel() == 0:
        return L
    if n <= leaf:
        eye = torch.eye(n, dtype=L.dtype, device=L.device).expand_as(L)
        return torch.linalg.solve_triangular(L, eye, upper=False)
    k = ((n // 2) + 63) & ~63
    if k <= 0 or k >= n:
        k = n // 2
    L11 = L[..., :k, :k]
    L21 = L[..., k:, :k]
    L22 = L[..., k:, k:]
    L21.neg_()
    Y = torch.linalg.solve_triangular(L22, L21, upper=False, left=True)
    X21 = torch.linalg.solve_triangular(L11, Y, upper=False, left=False)
    del Y
    L21.copy_(X21)
    del X21
    L11_inv = _trtri_lower_blocked_fp64(L11, leaf=leaf)
    if L11_inv is not L11:
        L11.copy_(L11_inv)
    del L11_inv
    L22_inv = _trtri_lower_blocked_fp64(L22, leaf=leaf)
    if L22_inv is not L22:
        L22.copy_(L22_inv)
    del L22_inv
    return L


def _trtri_lower_scipy_2d(L2d: torch.Tensor) -> torch.Tensor:
    """Exact-FP64 LAPACK ``dtrtri`` on a 2-D CPU tensor (zero-copy in-place when F-contiguous)."""
    dtrtri_fn = _get_scipy_dtrtri()
    assert dtrtri_fn is not None
    arr = L2d.numpy()
    can_overwrite = bool(arr.flags.f_contiguous and arr.flags.writeable)
    inv_np, info = dtrtri_fn(arr, lower=1, unitdiag=0, overwrite_c=int(can_overwrite))
    if int(info) != 0:
        raise torch.linalg.LinAlgError(f"dtrtri: singular lower-triangular factor at diagonal {int(info)}")
    if can_overwrite and inv_np is arr:
        return L2d
    out = torch.from_numpy(inv_np)
    if can_overwrite:
        L2d.copy_(out)
        return L2d
    return out


def trtri_lower_fp64(
    L: torch.Tensor,
    *,
    inplace: bool = False,
    assume_lower_zero: bool = False,
    use_scipy: bool = True,
    leaf: int | None = None,
) -> torch.Tensor:
    """Exact 53-bit FP64 inverse of a lower-triangular matrix ``L`` (``[n, n]`` or ``[B, n, n]``).

    On CPU, uses LAPACK ``scipy.linalg.lapack.dtrtri`` when available and ``use_scipy=True``
    (in-place on Fortran-contiguous Cholesky factors, ``1/3 n^3`` FLOPs, zero ``eye`` allocation),
    falling back to blocked recursive PyTorch ``TRTRI`` (also used inside multi-worker thread pools
    to respect PyTorch intra-op thread caps). On CUDA, runs blocked recursive exact-FP64 ``TRTRI``
    with leaf size 256 (``1/3 n^3`` FLOPs, zero ``n x n`` ``eye`` allocation, preserves ``(1, n)``).
    """
    if L.dim() not in (2, 3) or L.shape[-1] != L.shape[-2]:
        raise ValueError(f"trtri_lower_fp64: expected [n, n] or [B, n, n] tensor, got {tuple(L.shape)}")
    work = L if (inplace and L.dtype == torch.float64) else L.to(dtype=torch.float64, copy=True)
    if not assume_lower_zero:
        work.tril_()
    n = int(work.shape[-1])
    if n == 0 or work.numel() == 0:
        return work
    if work.device.type == "cpu" and use_scipy and _get_scipy_dtrtri() is not None and not work.requires_grad:
        if work.dim() == 2:
            return _trtri_lower_scipy_2d(work)
        B = int(work.shape[0])
        if work.stride(-2) == 1 and work.stride(-1) == n:
            for i in range(B):
                res_i = _trtri_lower_scipy_2d(work[i])
                if res_i is not work[i]:
                    work[i].copy_(res_i)
            return work
        out = torch.empty(work.shape, dtype=torch.float64).transpose(-1, -2)
        for i in range(B):
            out[i].copy_(_trtri_lower_scipy_2d(work[i]))
        return out
    if work.device.type == "cuda" and leaf is None and n < _CUDA_TRTRI_MIN_DIM:
        eye = torch.eye(n, dtype=work.dtype, device=work.device).expand_as(work)
        return torch.linalg.solve_triangular(work, eye, upper=False)
    eff_leaf = int(leaf) if leaf is not None else (_TRTRI_LEAF_CUDA if work.device.type == "cuda" else _TRTRI_LEAF_CPU)
    return _trtri_lower_blocked_fp64(work, leaf=max(1, eff_leaf))


def hinv_onepass_fp64(
    H: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    use_scipy: bool = True,
) -> torch.Tensor:
    """Single-pass exact FP64 reverse Cholesky + blocked TRTRI: ``U = J @ inv(chol(J H J)) @ J``.

    Flips narrow inputs (e.g. FP32) before promoting to FP64, inverts ``Lrev`` via exact FP64
    ``TRTRI`` (``1/3 n^3`` FLOPs, zero ``n x n`` ``eye`` allocation), and casts ``Urev`` to
    ``out_dtype`` before the trailing flip (IEEE-equivalent ``<= 1e-13`` vs ``solve_triangular(L, I)``,
    preserves column-major inner stride ``(1, n)`` on CUDA). Supports 2-D ``[n, n]`` and 3-D ``[B, n, n]``.
    """
    if H.dtype == torch.float64:
        Hrev = H.flip(-2, -1)
    else:
        Hrev = H.flip(-2, -1).double()
    Lrev = torch.linalg.cholesky(Hrev)
    del Hrev
    Urev = trtri_lower_fp64(Lrev, inplace=True, assume_lower_zero=True, use_scipy=use_scipy)
    del Lrev
    if out_dtype is not None and out_dtype != torch.float64:
        U = Urev.to(dtype=out_dtype).flip(-2, -1)
    else:
        U = Urev.flip(-2, -1)
    del Urev
    return U


def hinv_stock_fp64(
    H: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Legacy 3-pass exact FP64 ``chol -> cholesky_inverse -> chol(upper=True)``."""
    Hd = H.double()
    L = torch.linalg.cholesky(Hd)
    if Hd is not H:
        del Hd
    Hinv = torch.cholesky_inverse(L)
    del L
    U = torch.linalg.cholesky(Hinv, upper=True)
    del Hinv
    if out_dtype is not None and U.dtype != out_dtype:
        U = U.to(dtype=out_dtype)
    return U


def _ensure_col_major_gpu(U: torch.Tensor) -> torch.Tensor:
    """Ensure inner matrix strides are column-major ``(1, n)`` matching CUDA ``solve_triangular``."""
    n = U.shape[-1]
    if n <= 1 or (U.stride(-2) == 1 and U.stride(-1) == n):
        return U
    out = torch.empty(U.shape, dtype=U.dtype, device=U.device).transpose(-1, -2)
    out.copy_(U)
    return out


def copy_to_cpu_pinned(
    tensor: torch.Tensor,
    *,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Copy a CUDA tensor into pinned host memory asynchronously and synchronize that copy."""
    if tensor.device.type != "cuda":
        return tensor.detach().cpu()
    dev = tensor.device
    buf = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    cur = torch.cuda.current_stream(dev)
    if stream is None:
        buf.copy_(tensor, non_blocking=True)
        cur.synchronize()
    else:
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            buf.copy_(tensor, non_blocking=True)
        tensor.record_stream(stream)
        stream.synchronize()
    return buf


def copy_to_gpu_pinned(
    tensor_cpu: torch.Tensor,
    device: torch.device,
    *,
    col_major: bool = False,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Copy a CPU tensor to CUDA via pinned memory with optional column-major inner stride ``(1, n)``."""
    if device.type != "cuda":
        out = tensor_cpu.to(device=device)
        if col_major:
            n = out.shape[-1]
            if n > 1 and not (out.stride(-2) == 1 and out.stride(-1) == n):
                cm = torch.empty(out.shape, dtype=out.dtype, device=device).transpose(-1, -2)
                cm.copy_(out)
                return cm
        return out

    if col_major:
        src = tensor_cpu
        n = src.shape[-1]
        if not (src.is_pinned() and src.stride(-2) == 1 and src.stride(-1) == n):
            pin = torch.empty(src.shape, dtype=src.dtype, pin_memory=True).transpose(-1, -2)
            pin.copy_(src)
            src = pin
    else:
        src = tensor_cpu if tensor_cpu.is_pinned() else tensor_cpu.contiguous().pin_memory()

    cur = torch.cuda.current_stream(device)
    if stream is None:
        dst = (
            torch.empty(src.shape, dtype=src.dtype, device=device).transpose(-1, -2)
            if col_major
            else torch.empty(src.shape, dtype=src.dtype, device=device)
        )
        dst.copy_(src, non_blocking=True)
        # Ensure pinned host buffer stays alive until H2D finishes when caller drops src.
        cur.synchronize()
    else:
        # Allocate AND copy on `stream` so CUDACachingAllocator never recycles a block still
        # owned by in-flight kernels on `cur` (fixes cross-stream overwrite race under CholeskyPrefetcher).
        with torch.cuda.stream(stream):
            dst = (
                torch.empty(src.shape, dtype=src.dtype, device=device).transpose(-1, -2)
                if col_major
                else torch.empty(src.shape, dtype=src.dtype, device=device)
            )
            dst.copy_(src, non_blocking=True)
        stream.synchronize()
        dst.record_stream(cur)
    return dst


def _acquire_thread_cap(cap: int) -> bool:
    """Temporarily lower PyTorch intra-op CPU threads to ``cap`` (ref-counted across concurrent workers)."""
    global _ACTIVE_THREAD_OVERRIDES, _SAVED_NUM_THREADS
    with _THREADS_LOCK:
        cur = int(torch.get_num_threads())
        if _ACTIVE_THREAD_OVERRIDES == 0:
            if cur <= cap:
                return False
            _SAVED_NUM_THREADS = cur
            torch.set_num_threads(cap)
        _ACTIVE_THREAD_OVERRIDES += 1
        return True


def _release_thread_cap(entered: bool) -> None:
    global _ACTIVE_THREAD_OVERRIDES, _SAVED_NUM_THREADS
    if not entered:
        return
    with _THREADS_LOCK:
        _ACTIVE_THREAD_OVERRIDES -= 1
        if _ACTIVE_THREAD_OVERRIDES == 0 and _SAVED_NUM_THREADS is not None:
            if int(torch.get_num_threads()) != _SAVED_NUM_THREADS:
                torch.set_num_threads(_SAVED_NUM_THREADS)
            _SAVED_NUM_THREADS = None


def hinv_chol_cpu_single(
    H: torch.Tensor,
    mode: str,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run exact FP64 ``hinv_chol`` on CPU with pinned async D2H/H2D transfers (2-D or 3-D).

    Transfers ``H`` in its input dtype (e.g. FP32 -> half PCIe D2H bandwidth), performs exact FP64
    Cholesky + triangular solve on CPU (capped to <= 32 intra-op threads to prevent cross-NUMA MKL
    barrier thrashing on 64+ core hosts), casts to ``out_dtype`` on CPU before flipping, and returns on
    ``H.device`` with column-major inner stride ``(1, n)``.
    """
    orig_dev = H.device
    if orig_dev.type == "cuda":
        copy_stream = torch.cuda.Stream(device=orig_dev)
        H_cpu = copy_to_cpu_pinned(H.detach(), stream=copy_stream)
    else:
        copy_stream = None
        H_cpu = H.detach()
    entered = _acquire_thread_cap(_SINGLE_CPU_MAX_THREADS)
    try:
        if mode == "stock":
            U_cpu = hinv_stock_fp64(H_cpu, out_dtype=out_dtype)
        elif mode in ("auto", "fp64"):
            U_cpu = hinv_onepass_fp64(H_cpu, out_dtype=out_dtype)
        else:
            raise ValueError(f"Unhandled mode {mode!r}")
    finally:
        _release_thread_cap(entered)
    del H_cpu
    if orig_dev.type != "cuda":
        return U_cpu
    out = copy_to_gpu_pinned(U_cpu, orig_dev, col_major=True, stream=copy_stream)
    del U_cpu
    return out


def precompute_ldlq_cpu_single(
    H: torch.Tensor,
    damp: float,
    d: int,
    what: str,
    *,
    mode: str = "auto",
    err_cls: type[Exception] = RuntimeError,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Stream-isolated exact FP64 CPU-BLAS ``precompute_ldlq`` (avoids 2x FP64 GPU staging spikes on 24 GB GPUs).

    Copies ``H`` in its input dtype (e.g. FP32 -> 2x lower PCIe D2H bytes and zero FP64 VRAM allocation),
    runs symmetrization, dead-channel decoupling, damping, exact FP64 Cholesky inverse, and block-diagonal
    ``Ubinv`` on CPU, and transfers ``(dead, U, Ubinv)`` back via a dedicated CUDA copy stream so
    ``CholeskyPrefetcher`` never serializes behind active GPU LDLQ kernels on the default stream.
    """
    orig_dev = H.device
    is_cuda = orig_dev.type == "cuda"
    copy_stream = torch.cuda.Stream(device=orig_dev) if is_cuda else None
    H_cpu = copy_to_cpu_pinned(H.detach(), stream=copy_stream) if is_cuda else H.detach()
    entered = _acquire_thread_cap(_SINGLE_CPU_MAX_THREADS)
    try:
        Hc = H_cpu.to(dtype=torch.float64, copy=True)
        del H_cpu
        if not bool(torch.isfinite(Hc).all()):
            raise err_cls(f"{what}: input Hessian contains NaN or Inf")
        Hc = (Hc + Hc.T).mul_(0.5)
        diag = torch.diagonal(Hc)
        dead_cpu = diag <= 0
        has_dead = bool(dead_cpu.any())
        if has_dead:
            Hc[dead_cpu, :] = 0.0
            Hc[:, dead_cpu] = 0.0
            live = ~dead_cpu
            mean_live = diag[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=torch.float64)
        else:
            mean_live = diag.contiguous().mean() if diag.numel() > 0 else torch.tensor(1.0, dtype=torch.float64)
        diag.add_(damp * mean_live)
        if has_dead:
            Hc[dead_cpu, dead_cpu] = 1.0
        if not bool(torch.isfinite(Hc).all()):
            raise err_cls(f"{what}: damped Hessian is non-finite")
        U_cpu, info_i, kind = _cpu_hinv_one_ex(Hc, mode, torch.float32, None, assume_finite=True)
        del Hc
        if kind is not None:
            if kind == "non_pd":
                raise err_cls(
                    f"{what}: input Hessian is not positive definite after the stated damping (no silent retry; raise "
                    f"the damping explicitly or check the statistics): leading minor of order {info_i} is not positive definite"
                )
            raise err_cls(f"{what}: input Hessian: Cholesky inverse factor U contains NaN or Inf")
        assert U_cpu is not None
        n_in = int(U_cpu.shape[0])
        Ubinv_cpu = None
        if d > 1:
            nb = n_in // d
            Ub = U_cpu.view(nb, d, nb, d).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
            Ubinv_cpu = torch.linalg.solve_triangular(
                Ub, torch.eye(d, dtype=U_cpu.dtype).expand_as(Ub).contiguous(), upper=True
            )
            if not bool(torch.isfinite(Ubinv_cpu).all()):
                raise err_cls(f"{what}: triangular block inverse Ubinv contains NaN or Inf")
    finally:
        _release_thread_cap(entered)

    if not is_cuda:
        return dead_cpu, U_cpu, Ubinv_cpu
    dead_gpu = copy_to_gpu_pinned(dead_cpu, orig_dev, col_major=False, stream=copy_stream)
    U_gpu = copy_to_gpu_pinned(U_cpu, orig_dev, col_major=True, stream=copy_stream)
    del U_cpu
    Ubinv_gpu = (
        copy_to_gpu_pinned(Ubinv_cpu, orig_dev, col_major=False, stream=copy_stream)
        if Ubinv_cpu is not None
        else None
    )
    return dead_gpu, U_gpu, Ubinv_gpu


def _select_probe_dim(dev: torch.device, requested_dim: int | None = None) -> int:
    """Pick a VRAM-safe probe dimension (default 4096, stepping down to 2048 only on tight free VRAM)."""
    if requested_dim is not None:
        return int(requested_dim)
    dim = _PROBE_DIM
    try:
        from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info

        free_b, _ = _cap_mem_get_info(dev)
        cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
        if int(free_b) + cached_free < _PROBE_4096_MIN_FREE_BYTES:
            dim = _PROBE_FALLBACK_DIM
    except Exception:
        pass
    return dim


def probe_fp64_cholesky_speed(
    device: torch.device | str | int | None = None,
    *,
    dim: int | None = None,
) -> dict[str, float | bool]:
    """One-time cached micro-probe comparing GPU FP64 vs pinned CPU-BLAS FP64 ``hinv_onepass``.

    Defaults to ``dim=_PROBE_DIM`` (4096, stepping down to 2048 if free VRAM < 640 MiB) so small-matrix
    PCIe and thread-launch overhead never causes false-negative ``cpu_faster=False`` on 1/64-FP64 GPUs.
    """
    dev = _normalize_cuda_device(device)
    if dev is None:
        return {"dim": int(_PROBE_DIM if dim is None else dim), "gpu_ms": 0.0, "cpu_ms": 0.0, "cpu_faster": False}
    n = _select_probe_dim(dev, dim)
    # Diagonally dominant SPD matrix constructed cleanly on GPU without RNG state perturbation.
    eye = torch.eye(n, dtype=torch.float32, device=dev)
    H = eye.mul(2.0)
    if n > 1:
        idx = torch.arange(n - 1, device=dev)
        H[idx, idx + 1] = 0.05
        H[idx + 1, idx] = 0.05

    # Short warmup on smaller slice to avoid first-call cuSOLVER init skewing the probe.
    w = min(128, n)
    _ = hinv_onepass_fp64(H[:w, :w], out_dtype=torch.float32)
    _ = hinv_chol_cpu_single(H[:w, :w], "fp64", out_dtype=torch.float32)
    torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    _ = hinv_onepass_fp64(H, out_dtype=torch.float32)
    torch.cuda.synchronize(dev)
    gpu_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    _ = hinv_chol_cpu_single(H, "fp64", out_dtype=torch.float32)
    torch.cuda.synchronize(dev)
    cpu_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "dim": n,
        "gpu_ms": float(gpu_ms),
        "cpu_ms": float(cpu_ms),
        "cpu_faster": bool(cpu_ms < gpu_ms),
    }


def _cached_probe(dev: torch.device, *, dim: int | None = None) -> dict[str, float | bool]:
    probe_dim = _select_probe_dim(dev, dim)
    key = (int(dev.index or 0), int(torch.get_num_threads()), int(probe_dim))
    with _CACHE_LOCK:
        hit = _PROBE_CACHE.get(key)
        if hit is not None:
            return hit
    res = probe_fp64_cholesky_speed(dev, dim=probe_dim)
    with _CACHE_LOCK:
        _PROBE_CACHE[key] = res
    return res


def is_low_fp64_gpu(device: torch.device | str | int | None = None) -> bool:
    """Return True if ``device`` is a 1/64-FP64 consumer/workstation CUDA GPU (False on 1/2-FP64 datacenter/CPU)."""
    dev = _normalize_cuda_device(device)
    if dev is None:
        return False
    idx = int(dev.index or 0)
    with _CACHE_LOCK:
        cached = _LOW_FP64_CACHE.get(idx)
        if cached is not None:
            return cached
    major, minor = torch.cuda.get_device_capability(dev)
    classified = _classify_compute_capability(major, minor)
    if classified is None:
        # Unknown future SM: fall back to fast < 50 ms micro-probe.
        classified = bool(_cached_probe(dev)["cpu_faster"])
    with _CACHE_LOCK:
        _LOW_FP64_CACHE[idx] = classified
    return classified


def should_use_cpu_cholesky(
    device: torch.device | str | int | None,
    n: int,
    batch_size: int = 1,
    *,
    cholesky_device: str | None = None,
    for_async_prefetch: bool = False,
) -> bool:
    """Decide whether exact FP64 Cholesky for shape ``[batch_size, n, n]`` should run on CPU-BLAS.

    In ``auto`` mode:
      - Datacenter 1/2-FP64 GPUs (sm_70/80/90/10x) always stay on GPU.
      - Consumer/workstation 1/64-FP64 GPUs keep small/MoE Hessians (``n < 4096``) on GPU and
        route large dense Hessians (``n >= 4096``) to exact FP64 CPU-BLAS (always enabled for
        ``for_async_prefetch=True`` since background CPU work hides behind concurrent GPU LDLQ,
        and gated by the cached < 50 ms micro-probe for synchronous calls).
    """
    dev = _normalize_cuda_device(device)
    if dev is None:
        return False
    mode = cholesky_device_mode() if cholesky_device is None else cholesky_device.strip().lower()
    if mode not in CHOLESKY_DEVICES:
        raise ValueError(f"cholesky_device={mode!r}: expected one of {CHOLESKY_DEVICES}")
    if mode == "cpu":
        return True
    if mode == "gpu":
        return False
    # mode == "auto"
    if not is_low_fp64_gpu(dev):
        return False
    if int(n) < _AUTO_CPU_MIN_DIM:
        return False
    if for_async_prefetch:
        return True
    return bool(_cached_probe(dev)["cpu_faster"])


def _choose_cpu_batch_workers(B: int, n: int) -> tuple[int, int]:
    """Choose ``(workers, threads_per_worker)`` to parallelize batched CPU FP64 Cholesky without oversubscription."""
    n_cpu = min(_available_cpu_threads(), max(1, int(torch.get_num_threads())))
    if B <= 1 or n_cpu <= 1:
        return 1, max(1, int(torch.get_num_threads()))
    if n <= 1024:
        tpw = 1
    elif n <= 2048:
        tpw = min(2, n_cpu)
    else:
        tpw = min(4, n_cpu)
    workers = min(B, max(1, n_cpu // tpw))
    tpw = max(1, n_cpu // workers)
    return workers, tpw


def _cpu_hinv_one_ex(
    H_cpu: torch.Tensor,
    mode: str,
    out_dtype: torch.dtype | None,
    eye_fp64: torch.Tensor | None = None,
    *,
    assume_finite: bool = False,
    use_scipy: bool = True,
) -> tuple[torch.Tensor | None, int, str | None]:
    """Exact FP64 single-item CPU Cholesky inverse with non-PD / non-finite diagnostics."""
    del eye_fp64  # kept for backward-compatible signature; TRTRI needs no n x n identity matrix
    if not assume_finite and not bool(torch.isfinite(H_cpu).all()):
        return None, 0, "input_nonfinite"
    if mode == "stock":
        Hd = H_cpu.double()
        L, info = torch.linalg.cholesky_ex(Hd, check_errors=False)
        if Hd is not H_cpu:
            del Hd
        info_i = int(info.item())
        if info_i != 0:
            return None, info_i, "non_pd"
        Hinv = torch.cholesky_inverse(L)
        del L
        U, info2 = torch.linalg.cholesky_ex(Hinv, upper=True, check_errors=False)
        del Hinv
        info2_i = int(info2.item())
        if info2_i != 0:
            return None, info2_i, "non_pd"
        if out_dtype is not None and U.dtype != out_dtype:
            U = U.to(dtype=out_dtype)
    elif mode in ("auto", "fp64"):
        Hrev = H_cpu.flip(-2, -1) if H_cpu.dtype == torch.float64 else H_cpu.flip(-2, -1).double()
        Lrev, info = torch.linalg.cholesky_ex(Hrev, check_errors=False)
        del Hrev
        info_i = int(info.item())
        if info_i != 0:
            return None, info_i, "non_pd"
        try:
            Urev = trtri_lower_fp64(Lrev, inplace=True, assume_lower_zero=True, use_scipy=use_scipy)
        except torch.linalg.LinAlgError:
            del Lrev
            return None, 0, "non_pd"
        del Lrev
        if out_dtype is not None and out_dtype != torch.float64:
            U = Urev.to(dtype=out_dtype).flip(-2, -1)
        else:
            U = Urev.flip(-2, -1)
        del Urev
    else:
        raise ValueError(f"Unhandled mode {mode!r}")
    if not bool(torch.isfinite(U).all()):
        return None, 0, "output_nonfinite"
    return U, 0, None


def _staged_ranges(batch, chunk, upload, download):
    """Overlap the next input with compute, fencing output before slot reuse."""
    pending = [None, None]
    ready = upload(0, min(batch, chunk), 0)
    for start in range(0, batch, chunk):
        end = min(start + chunk, batch)
        slot = (start // chunk) % 2
        offset = slot * chunk
        ready.synchronize()
        if end < batch:
            ready = upload(end, min(batch, end + chunk), chunk - offset)
        if pending[slot] is not None:
            pending[slot].synchronize()
        yield start, end
        pending[slot] = download(start, end, offset)


def hinv_chol_batch_cpu_overlapped(
    Hs: torch.Tensor,
    labels: Sequence[str],
    mode: str,
    out_dtype: torch.dtype | None,
    *,
    err_cls: type[Exception] = RuntimeError,
    assume_finite: bool = False,
) -> torch.Tensor:
    """Overlapped 3-stage pinned D2H -> parallel CPU-BLAS FP64 Cholesky -> pinned async H2D pipeline.

    Preserves exact FP64 math, exact per-item error reporting via ``err_cls``, and column-major inner
    stride ``(1, n)`` on the returned CUDA tensor.
    """
    B, n, _ = Hs.shape
    dev = Hs.device
    res_dtype = out_dtype if out_dtype is not None else torch.float64
    if B == 0:
        return torch.empty((0, n, n), dtype=res_dtype, device=dev).transpose(-1, -2)

    is_cuda = dev.type == "cuda"
    workers, tpw = _choose_cpu_batch_workers(B, n)
    # Chunk size balances D2H/CPU/H2D overlap without inflating event overhead.
    chunk = max(1, min(B, workers))

    if is_cuda:
        d2h_stream = torch.cuda.Stream(device=dev)
        h2d_stream = torch.cuda.Stream(device=dev)
        cur_stream = torch.cuda.current_stream(dev)
        d2h_stream.wait_stream(cur_stream)
        capacity = min(B, 2 * chunk)
        h_pin = torch.empty((capacity, n, n), dtype=Hs.dtype, pin_memory=True)
        u_pin = torch.empty((capacity, n, n), dtype=res_dtype, pin_memory=True).transpose(-1, -2)
        with torch.cuda.stream(h2d_stream):
            out = torch.empty((B, n, n), dtype=res_dtype, device=dev).transpose(-1, -2)

        def _input(start, end, off):
            with torch.cuda.stream(d2h_stream):
                h_pin[off:off+end-start].copy_(Hs[start:end], non_blocking=True)
                return d2h_stream.record_event()

        def _output(start, end, off):
            with torch.cuda.stream(h2d_stream):
                out[start:end].copy_(u_pin[off:off+end-start], non_blocking=True)
                return h2d_stream.record_event()

        Hs.record_stream(d2h_stream)
        ranges = _staged_ranges(B, chunk, _input, _output)
    else:
        d2h_stream = None
        h2d_stream = None
        h_pin = Hs.detach()
        u_pin = torch.empty((B, n, n), dtype=res_dtype).transpose(-1, -2)
        out = u_pin
        capacity = B
        ranges = ((s0, min(B, s0 + chunk)) for s0 in range(0, B, chunk))

    # Avoid SciPy OpenBLAS thread oversubscription when running multiple worker threads in parallel;
    # blocked PyTorch TRTRI obeys torch.set_num_threads(tpw) cleanly across workers.
    use_scipy_in_batch = workers <= 1
    err_lock = threading.Lock()
    first_err: list[tuple[int, str, int]] = []  # (idx, kind, info)

    def _run_item(i: int) -> None:
        if first_err:
            return
        H_i = h_pin[i % capacity]
        U_i, info_i, kind = _cpu_hinv_one_ex(
            H_i,
            mode,
            out_dtype,
            None,
            assume_finite=assume_finite,
            use_scipy=use_scipy_in_batch,
        )
        if kind is not None:
            with err_lock:
                first_err.append((i, kind, info_i))
            return
        assert U_i is not None
        u_pin[i % capacity].copy_(U_i)

    global _ACTIVE_THREAD_OVERRIDES, _SAVED_NUM_THREADS
    entered_override = False
    try:
        if workers > 1:
            with _THREADS_LOCK:
                if _ACTIVE_THREAD_OVERRIDES == 0:
                    _SAVED_NUM_THREADS = torch.get_num_threads()
                    if _SAVED_NUM_THREADS != tpw:
                        torch.set_num_threads(tpw)
                _ACTIVE_THREAD_OVERRIDES += 1
                entered_override = True
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for s0, s1 in ranges:
                    futs = [pool.submit(_run_item, i) for i in range(s0, s1)]
                    for f in futs:
                        f.result()
                    if first_err:
                        break
        else:
            for s0, s1 in ranges:
                for i in range(s0, s1):
                    _run_item(i)
                    if first_err:
                        break
                if first_err:
                    break
    finally:
        if entered_override:
            with _THREADS_LOCK:
                _ACTIVE_THREAD_OVERRIDES -= 1
                if _ACTIVE_THREAD_OVERRIDES == 0 and _SAVED_NUM_THREADS is not None:
                    if torch.get_num_threads() != _SAVED_NUM_THREADS:
                        torch.set_num_threads(_SAVED_NUM_THREADS)
                    _SAVED_NUM_THREADS = None
        # Always drain DMA streams before pinned host buffers go out of scope.
        if is_cuda:
            if d2h_stream is not None:
                d2h_stream.synchronize()
            if h2d_stream is not None:
                h2d_stream.synchronize()
                out.record_stream(cur_stream)

    if first_err:
        first_err.sort(key=lambda x: x[0])
        bad_idx, kind, info_i = first_err[0]
        lbl = labels[bad_idx]
        if kind == "input_nonfinite":
            raise err_cls(f"{lbl}: Hessian contains NaN or Inf before Cholesky")
        if kind == "non_pd":
            raise err_cls(
                f"{lbl} is not positive definite after the stated damping (no silent retry; raise the "
                f"damping explicitly or check the statistics): leading minor of order {info_i} is not positive definite"
            )
        raise err_cls(f"{lbl}: Cholesky inverse factor U contains NaN or Inf")

    return out


def _tensor_nbytes(obj: Any) -> int:
    """Recursively estimate total tensor storage bytes held by a cache/prefetch payload."""
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_nbytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_tensor_nbytes(v) for v in obj.values())
    return 0


def hessian_fingerprint(H: torch.Tensor) -> tuple[tuple[int, ...], str, str]:
    """Exact 128-bit BLAKE2b content digest of a Hessian tensor (zero false positives across values)."""
    arr = H.detach().cpu().contiguous().numpy()
    digest = hashlib.blake2b(memoryview(arr).cast("B"), digest_size=16).hexdigest()
    return (tuple(int(s) for s in H.shape), str(H.dtype), digest)


class CholeskyFactorCache:
    """Thread-safe LRU cache deduplicating exact-FP64 Cholesky factors across row-sharded dense linears.

    Supports both O(1) semantic keys (e.g. ``leader=(layer_leader, sign_key)`` + ``damp``) and exact
    128-bit content fingerprints (``use_fingerprint=True``) so row-sharded dense linears never redo
    redundant ``[22016, 22016]`` FP64 Cholesky factorisations.
    """

    def __init__(self, max_entries: int = 8, max_bytes: int | None = None) -> None:
        if int(max_entries) < 1:
            raise ValueError(f"CholeskyFactorCache: max_entries must be >= 1, got {max_entries}")
        if max_bytes is not None and int(max_bytes) < 0:
            raise ValueError(f"CholeskyFactorCache: max_bytes must be >= 0, got {max_bytes}")
        self._max_entries = int(max_entries)
        self._max_bytes = None if max_bytes is None else int(max_bytes)
        self._lock = threading.RLock()
        self._items: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._total_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def make_key(
        self,
        H: torch.Tensor,
        *,
        leader: Any = None,
        damp: float | None = None,
        d: int | None = None,
        mode: str | None = None,
        out_dtype: torch.dtype | None = None,
        use_fingerprint: bool = False,
    ) -> tuple[Any, ...]:
        """Build a collision-free cache key from ``(leader, damp, ...)`` or an exact matrix fingerprint."""
        shape = tuple(int(s) for s in H.shape)
        dtype_s = str(H.dtype)
        dev_s = str(H.device)
        out_s = None if out_dtype is None else str(out_dtype)
        damp_k = None if damp is None else float(damp)
        d_k = None if d is None else int(d)
        if leader is not None:
            return ("leader", leader, damp_k, d_k, mode, out_s, shape, dtype_s, dev_s)
        if use_fingerprint:
            return ("fp", hessian_fingerprint(H), damp_k, d_k, mode, out_s, dev_s)
        return (
            "ptr",
            int(H.data_ptr()),
            int(H.storage_offset()),
            shape,
            tuple(int(s) for s in H.stride()),
            dtype_s,
            dev_s,
            damp_k,
            d_k,
            mode,
            out_s,
        )

    def get(self, key: Any) -> Any | None:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._items.move_to_end(key)
            self._hits += 1
            return entry[0]

    def put(self, key: Any, value: Any, *, nbytes: int | None = None) -> None:
        sz = _tensor_nbytes(value) if nbytes is None else max(0, int(nbytes))
        with self._lock:
            if key in self._items:
                _, old_sz = self._items.pop(key)
                self._total_bytes -= old_sz
            if self._max_bytes is not None and sz > self._max_bytes:
                return
            while self._items and (
                len(self._items) >= self._max_entries
                or (self._max_bytes is not None and self._total_bytes + sz > self._max_bytes)
            ):
                _, (_, ev_sz) = self._items.popitem(last=False)
                self._total_bytes -= ev_sz
                self._evictions += 1
            self._items[key] = (value, sz)
            self._total_bytes += sz

    def get_or_compute(
        self,
        key: Any,
        compute_fn: Callable[[], Any],
        *,
        nbytes: int | None = None,
    ) -> Any:
        hit = self.get(key)
        if hit is not None:
            return hit
        val = compute_fn()
        self.put(key, val, nbytes=nbytes)
        return val

    def invalidate(self, key: Any) -> bool:
        with self._lock:
            entry = self._items.pop(key, None)
            if entry is None:
                return False
            self._total_bytes -= entry[1]
            return True

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._total_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._items),
                "bytes": int(self._total_bytes),
                "hits": int(self._hits),
                "misses": int(self._misses),
                "evictions": int(self._evictions),
            }


class CholeskyPrefetcher:
    """Overlaps background CPU-BLAS exact FP64 Cholesky work with concurrent GPU execution.

    Example::
        with CholeskyPrefetcher() as pf:
            pf.submit("next_h", fn, H_gpu)
            # ... GPU executes current LDLQ / encoding ...
            U_gpu = pf.get("next_h")
    """

    def __init__(self, max_workers: int = 1) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="fitq-chol-pf")
        self._futs: dict[Any, Future] = {}

    def submit(self, key: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        if key in self._futs:
            raise ValueError(f"CholeskyPrefetcher: duplicate key {key!r}")
        self._futs[key] = self._pool.submit(fn, *args, **kwargs)

    def get(self, key: Any) -> Any:
        fut = self._futs.pop(key)
        return fut.result()

    def close(self) -> None:
        self._futs.clear()
        self._pool.shutdown(wait=True)

    def __enter__(self) -> CholeskyPrefetcher:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


@dataclass
class ExpertChunkCholesky:
    """Prefetched exact-FP64 Cholesky factors for an expert chunk ``run_batch[rbi+1]``."""

    Uq: torch.Tensor
    Uop: torch.Tensor | None = None
    dead_q: torch.Tensor | None = None
    Ubinv_q: torch.Tensor | None = None


def _prepare_batch_hessians_cpu_fp64(
    Hs_cpu: torch.Tensor,
    damp: float,
    labels: Sequence[str],
    *,
    err_cls: type[Exception] = RuntimeError,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact-FP64 CPU symmetrization, dead-channel decoupling, and relative damping for ``[B, n, n]``."""
    B, n, _ = Hs_cpu.shape
    Hc = Hs_cpu.to(dtype=torch.float64, copy=True)
    if not bool(torch.isfinite(Hc).all()):
        for i in range(B):
            if not bool(torch.isfinite(Hc[i]).all()):
                raise err_cls(f"{labels[i]}: input Hessian contains NaN or Inf")
        raise err_cls(f"{labels[0]}: input Hessian contains NaN or Inf")
    Hc = (Hc + Hc.transpose(-1, -2)).mul_(0.5)
    diag = Hc.diagonal(dim1=-2, dim2=-1)
    dead = diag <= 0
    has_dead = bool(dead.any())
    if has_dead:
        live = ~dead
        Hc.masked_fill_(dead.unsqueeze(1) | dead.unsqueeze(2), 0.0)
        mean_live = torch.empty((B,), dtype=torch.float64)
        for i in range(B):
            mean_live[i] = diag[i][live[i]].mean() if bool(live[i].any()) else 1.0
    else:
        d_c = diag.contiguous()
        mean_live = torch.stack([d_c[i].mean() for i in range(B)]) if n > 0 else torch.ones((B,), dtype=torch.float64)
    diag.add_((damp * mean_live).unsqueeze(1))
    if has_dead:
        diag.masked_fill_(dead, 1.0)
    if not bool(torch.isfinite(Hc).all()):
        for i in range(B):
            if not bool(torch.isfinite(Hc[i]).all()):
                raise err_cls(f"{labels[i]}: damped Hessian is non-finite")
        raise err_cls(f"{labels[0]}: damped Hessian is non-finite")
    return Hc, dead


def _compute_expert_chunk_cpu(
    Hq_cpu: torch.Tensor,
    Hop_cpu: torch.Tensor | None,
    labels_q: Sequence[str],
    labels_op: Sequence[str] | None,
    *,
    damp: float | None,
    d: int,
    mode: str,
    out_dtype: torch.dtype | None,
    target_device: torch.device | None,
    err_cls: type[Exception],
) -> ExpertChunkCholesky:
    """Worker body for ``AsyncCholeskyPrefetcher.submit_expert_chunk`` (exact FP64 TRTRI on CPU-BLAS)."""
    dead_cpu: torch.Tensor | None = None
    Ubinv_cpu: torch.Tensor | None = None
    if damp is not None:
        Hc_q, dead_cpu = _prepare_batch_hessians_cpu_fp64(Hq_cpu, damp, labels_q, err_cls=err_cls)
        Uq_cpu = hinv_chol_batch_cpu_overlapped(
            Hc_q, labels_q, mode, out_dtype, err_cls=err_cls, assume_finite=True
        )
        del Hc_q
        if d > 1:
            B_q, n_in = int(Uq_cpu.shape[0]), int(Uq_cpu.shape[1])
            nb = n_in // d
            Ub = Uq_cpu.view(B_q, nb, d, nb, d).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
            eye_d = torch.eye(d, dtype=Uq_cpu.dtype).expand(B_q, nb, d, d).contiguous()
            Ubinv_cpu = torch.linalg.solve_triangular(Ub, eye_d, upper=True)
            del Ub, eye_d
            if not bool(torch.isfinite(Ubinv_cpu).all()):
                for i in range(B_q):
                    if not bool(torch.isfinite(Ubinv_cpu[i]).all()):
                        raise err_cls(f"{labels_q[i]}: triangular block inverse Ubinv contains NaN or Inf")
                raise err_cls(f"{labels_q[0]}: triangular block inverse Ubinv contains NaN or Inf")
    else:
        Uq_cpu = hinv_chol_batch_cpu_overlapped(
            Hq_cpu, labels_q, mode, out_dtype, err_cls=err_cls, assume_finite=False
        )

    Uop_cpu: torch.Tensor | None = None
    if Hop_cpu is not None:
        if Hop_cpu.dim() == 4:
            B_o, nb_o, blk_o, _ = Hop_cpu.shape
            flat_op = Hop_cpu.reshape(B_o * nb_o, blk_o, blk_o)
            base_lbls = labels_op if labels_op is not None else [f"Hop[{i}]" for i in range(B_o)]
            flat_lbls = [f"{base_lbls[i]}[blk{b}]" for i in range(B_o) for b in range(nb_o)]
            Uop_cpu = hinv_chol_batch_cpu_overlapped(
                flat_op, flat_lbls, mode, out_dtype, err_cls=err_cls, assume_finite=False
            ).view(B_o, nb_o, blk_o, blk_o)
        else:
            B_o = int(Hop_cpu.shape[0])
            op_lbls = labels_op if labels_op is not None else [f"Hop[{i}]" for i in range(B_o)]
            Uop_cpu = hinv_chol_batch_cpu_overlapped(
                Hop_cpu, op_lbls, mode, out_dtype, err_cls=err_cls, assume_finite=False
            )

    if target_device is None or target_device.type != "cuda":
        return ExpertChunkCholesky(Uq=Uq_cpu, Uop=Uop_cpu, dead_q=dead_cpu, Ubinv_q=Ubinv_cpu)

    copy_stream = torch.cuda.Stream(device=target_device)
    Uq_out = copy_to_gpu_pinned(Uq_cpu, target_device, col_major=True, stream=copy_stream)
    del Uq_cpu
    Uop_out = None
    if Uop_cpu is not None:
        if Uop_cpu.dim() == 4:
            B_o, nb_o, blk_o, _ = Uop_cpu.shape
            Uop_out = copy_to_gpu_pinned(
                Uop_cpu.reshape(B_o * nb_o, blk_o, blk_o), target_device, col_major=True, stream=copy_stream
            ).view(B_o, nb_o, blk_o, blk_o)
        else:
            Uop_out = copy_to_gpu_pinned(Uop_cpu, target_device, col_major=True, stream=copy_stream)
        del Uop_cpu
    dead_out = (
        copy_to_gpu_pinned(dead_cpu, target_device, col_major=False, stream=copy_stream)
        if dead_cpu is not None
        else None
    )
    Ubinv_out = (
        copy_to_gpu_pinned(Ubinv_cpu, target_device, col_major=False, stream=copy_stream)
        if Ubinv_cpu is not None
        else None
    )
    return ExpertChunkCholesky(Uq=Uq_out, Uop=Uop_out, dead_q=dead_out, Ubinv_q=Ubinv_out)


class AsyncCholeskyPrefetcher:
    """Thread-safe, VRAM-bounded (<= 45% cap), 1-slot double-buffer CPU-BLAS TRTRI-Cholesky prefetcher.

    Supports both single dense ``H_in``/``H_out`` matrices and batched expert chunks ``(Hq, Hop)``
    so chunk ``run_batch[rbi + 1]`` executes exact-FP64 CPU-BLAS TRTRI-Cholesky concurrently while
    the GPU runs Viterbi/LDLQ on ``run_batch[rbi]``. Guarantees clean shutdown with zero leaked threads
    and exact exception propagation on non-PD / non-finite inputs.
    """

    def __init__(
        self,
        *,
        max_workers: int = 1,
        max_inflight: int = 1,
        max_vram_frac: float = _DEFAULT_PREFETCH_MAX_VRAM_FRAC,
        device: torch.device | str | int | None = None,
        vram_query_fn: Callable[[torch.device], tuple[int, int]] | None = None,
    ) -> None:
        if int(max_workers) < 1:
            raise ValueError(f"AsyncCholeskyPrefetcher: max_workers must be >= 1, got {max_workers}")
        if int(max_inflight) < 1:
            raise ValueError(f"AsyncCholeskyPrefetcher: max_inflight must be >= 1, got {max_inflight}")
        if not (0.0 < float(max_vram_frac) <= 1.0):
            raise ValueError(f"AsyncCholeskyPrefetcher: max_vram_frac must be in (0, 1], got {max_vram_frac}")
        self._max_inflight = int(max_inflight)
        self._max_vram_frac = float(max_vram_frac)
        self._device = None if device is None else (torch.device(f"cuda:{device}") if isinstance(device, int) else torch.device(device))
        self._vram_query_fn = vram_query_fn
        self._lock = threading.Lock()
        self._closed = False
        self._futs: dict[Any, Future] = {}
        self._est_bytes: dict[Any, int] = {}
        self._pool = ThreadPoolExecutor(
            max_workers=int(max_workers),
            thread_name_prefix="fitq-async-chol-pf",
        )

    @property
    def max_inflight(self) -> int:
        return self._max_inflight

    @property
    def max_vram_frac(self) -> float:
        return self._max_vram_frac

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._futs)

    @property
    def pending_vram_bytes(self) -> int:
        with self._lock:
            return int(sum(self._est_bytes.values()))

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def has(self, key: Any) -> bool:
        with self._lock:
            return key in self._futs

    def _query_vram(self, dev: torch.device | None) -> tuple[int, int] | None:
        if self._vram_query_fn is not None:
            qdev = dev if dev is not None else (self._device if self._device is not None else torch.device("cpu"))
            free_b, total_b = self._vram_query_fn(qdev)
            return int(free_b), int(total_b)
        target = dev if dev is not None else self._device
        if target is None or target.type != "cuda" or not torch.cuda.is_available():
            return None
        from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info

        free_b, total_b = _cap_mem_get_info(target)
        return int(free_b), int(total_b)

    def can_prefetch(self, est_vram_bytes: int = 0, *, device: torch.device | None = None) -> bool:
        """Return True iff adding ``est_vram_bytes`` keeps GPU memory within ``max_vram_frac`` (<= 45%)."""
        info = self._query_vram(device)
        if info is None:
            return True
        free_b, total_b = info
        if total_b <= 0:
            return False
        used_b = max(0, total_b - max(0, free_b))
        cap_b = int(self._max_vram_frac * total_b)
        with self._lock:
            inflight_b = sum(self._est_bytes.values())
        return (used_b + inflight_b + max(0, int(est_vram_bytes))) <= cap_b

    def submit(
        self,
        key: Any,
        fn: Callable[..., Any],
        *args: Any,
        est_vram_bytes: int = 0,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> bool:
        """Submit a background prefetch task into the 1-slot double buffer if slot + VRAM cap allow.

        Returns ``True`` if queued, ``False`` if skipped because the double-buffer slot is occupied or
        VRAM would exceed ``max_vram_frac``. Raises ``ValueError`` on duplicate keys and ``RuntimeError``
        if called after ``close()``.
        """
        est_b = max(0, int(est_vram_bytes))
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncCholeskyPrefetcher: cannot submit after close()")
            if key in self._futs:
                raise ValueError(f"AsyncCholeskyPrefetcher: duplicate key {key!r}")
            if len(self._futs) >= self._max_inflight:
                return False
            info = self._query_vram(device)
            if info is not None:
                free_b, total_b = info
                if total_b <= 0:
                    return False
                used_b = max(0, total_b - max(0, free_b))
                cap_b = int(self._max_vram_frac * total_b)
                if (used_b + sum(self._est_bytes.values()) + est_b) > cap_b:
                    return False
            fut = self._pool.submit(fn, *args, **kwargs)
            self._futs[key] = fut
            self._est_bytes[key] = est_b
            return True

    def _preflight_slot(self, key: Any, est_vram_bytes: int, device: torch.device | None) -> bool:
        """Fast check before staging host copies: raises on closed/duplicate, returns False if full or over VRAM."""
        est_b = max(0, int(est_vram_bytes))
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncCholeskyPrefetcher: cannot submit after close()")
            if key in self._futs:
                raise ValueError(f"AsyncCholeskyPrefetcher: duplicate key {key!r}")
            if len(self._futs) >= self._max_inflight:
                return False
            info = self._query_vram(device)
            if info is not None:
                free_b, total_b = info
                if total_b <= 0:
                    return False
                used_b = max(0, total_b - max(0, free_b))
                cap_b = int(self._max_vram_frac * total_b)
                if (used_b + sum(self._est_bytes.values()) + est_b) > cap_b:
                    return False
            return True

    def submit_dense_hinv(
        self,
        key: Any,
        H: torch.Tensor,
        *,
        what: str = "Hessian",
        mode: str = "fp64",
        out_dtype: Any = _UNSET,
        target_device: torch.device | str | int | None = None,
        err_cls: type[Exception] = RuntimeError,
    ) -> bool:
        """Prefetch exact-FP64 TRTRI Cholesky inverse ``U`` for a single dense ``H_in`` or ``H_out``."""
        eff_out_dtype: torch.dtype | None = torch.float32 if out_dtype is _UNSET else out_dtype
        tdev = (
            H.device
            if target_device is None
            else (torch.device(f"cuda:{target_device}") if isinstance(target_device, int) else torch.device(target_device))
        )
        res_dtype = eff_out_dtype if eff_out_dtype is not None else torch.float64
        elem_b = 4 if res_dtype == torch.float32 else 8
        est_b = int(H.numel()) * elem_b if (tdev.type == "cuda" or self._vram_query_fn is not None) else 0
        if not self._preflight_slot(key, est_b, tdev):
            return False
        H_cpu = copy_to_cpu_pinned(H.detach()) if H.device.type == "cuda" else H.detach().clone()

        def _work() -> torch.Tensor:
            entered = _acquire_thread_cap(_SINGLE_CPU_MAX_THREADS)
            try:
                U_cpu, info_i, kind = _cpu_hinv_one_ex(H_cpu, mode, eff_out_dtype, None, assume_finite=False)
            finally:
                _release_thread_cap(entered)
            if kind is not None:
                if kind == "input_nonfinite":
                    raise err_cls(f"{what}: Hessian contains NaN or Inf before Cholesky")
                if kind == "non_pd":
                    raise err_cls(
                        f"{what} is not positive definite after the stated damping (no silent retry; raise "
                        f"the damping explicitly or check the statistics): leading minor of order {info_i} is not positive definite"
                    )
                raise err_cls(f"{what}: Cholesky inverse factor U contains NaN or Inf")
            assert U_cpu is not None
            if tdev.type != "cuda":
                return U_cpu
            stream = torch.cuda.Stream(device=tdev)
            return copy_to_gpu_pinned(U_cpu, tdev, col_major=True, stream=stream)

        return self.submit(key, _work, est_vram_bytes=est_b, device=tdev)

    def submit_dense_ldlq(
        self,
        key: Any,
        H: torch.Tensor,
        damp: float,
        d: int = 16,
        what: str = "Hessian",
        *,
        mode: str = "fp64",
        target_device: torch.device | str | int | None = None,
        err_cls: type[Exception] = RuntimeError,
    ) -> bool:
        """Prefetch ``(dead, U, Ubinv)`` for a single dense ``H_in`` via exact-FP64 CPU-BLAS TRTRI."""
        tdev = (
            H.device
            if target_device is None
            else (torch.device(f"cuda:{target_device}") if isinstance(target_device, int) else torch.device(target_device))
        )
        n = int(H.shape[-1])
        est_b = (n * n * 4 + n * int(d) * 4 + n) if (tdev.type == "cuda" or self._vram_query_fn is not None) else 0
        if not self._preflight_slot(key, est_b, tdev):
            return False
        H_cpu = copy_to_cpu_pinned(H.detach()) if H.device.type == "cuda" else H.detach().clone()

        def _work() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            dead_c, U_c, Ubinv_c = precompute_ldlq_cpu_single(
                H_cpu, damp, d, what, mode=mode, err_cls=err_cls
            )
            if tdev.type != "cuda":
                return dead_c, U_c, Ubinv_c
            stream = torch.cuda.Stream(device=tdev)
            dead_g = copy_to_gpu_pinned(dead_c, tdev, col_major=False, stream=stream)
            U_g = copy_to_gpu_pinned(U_c, tdev, col_major=True, stream=stream)
            Ubinv_g = (
                copy_to_gpu_pinned(Ubinv_c, tdev, col_major=False, stream=stream)
                if Ubinv_c is not None
                else None
            )
            return dead_g, U_g, Ubinv_g

        return self.submit(key, _work, est_vram_bytes=est_b, device=tdev)

    def submit_expert_chunk(
        self,
        key: Any,
        Hq_batch: torch.Tensor | Sequence[torch.Tensor],
        Hop_batch: torch.Tensor | Sequence[torch.Tensor] | None = None,
        *,
        labels_q: Sequence[str] | None = None,
        labels_op: Sequence[str] | None = None,
        damp: float | None = None,
        d: int = 16,
        mode: str = "fp64",
        out_dtype: Any = _UNSET,
        target_device: torch.device | str | int | None = None,
        err_cls: type[Exception] = RuntimeError,
    ) -> bool:
        """Prefetch exact-FP64 TRTRI Cholesky factors for batched expert chunk ``(Hq, Hop)``."""
        eff_out_dtype: torch.dtype | None = torch.float32 if out_dtype is _UNSET else out_dtype
        Hq_t = Hq_batch if isinstance(Hq_batch, torch.Tensor) else torch.stack(list(Hq_batch), dim=0)
        if Hq_t.dim() != 3 or Hq_t.shape[1] != Hq_t.shape[2]:
            raise ValueError(f"submit_expert_chunk: expected Hq_batch [B, n, n], got {tuple(Hq_t.shape)}")
        B_q, n_q, _ = Hq_t.shape
        lbls_q = [f"Hq[{i}]" for i in range(B_q)] if labels_q is None else list(labels_q)
        if len(lbls_q) != B_q:
            raise ValueError(f"submit_expert_chunk: len(labels_q)={len(lbls_q)} != {B_q}")

        Hop_t: torch.Tensor | None = None
        lbls_op: list[str] | None = None
        if Hop_batch is not None:
            Hop_t = Hop_batch if isinstance(Hop_batch, torch.Tensor) else torch.stack(list(Hop_batch), dim=0)
            if Hop_t.dim() not in (3, 4) or Hop_t.shape[-1] != Hop_t.shape[-2]:
                raise ValueError(
                    f"submit_expert_chunk: expected Hop_batch [B, m, m] or [B, nb, blk, blk], got {tuple(Hop_t.shape)}"
                )
            B_o = int(Hop_t.shape[0])
            lbls_op = [f"Hop[{i}]" for i in range(B_o)] if labels_op is None else list(labels_op)
            if len(lbls_op) != B_o:
                raise ValueError(f"submit_expert_chunk: len(labels_op)={len(lbls_op)} != {B_o}")

        tdev = (
            Hq_t.device
            if target_device is None
            else (torch.device(f"cuda:{target_device}") if isinstance(target_device, int) else torch.device(target_device))
        )
        res_dtype = eff_out_dtype if eff_out_dtype is not None else torch.float64
        elem_b = 4 if res_dtype == torch.float32 else 8
        est_b = 0
        if tdev.type == "cuda" or self._vram_query_fn is not None:
            est_b += int(Hq_t.numel()) * elem_b
            if damp is not None and d > 1:
                est_b += int(B_q) * int(n_q) * int(d) * elem_b + int(B_q) * int(n_q)
            if Hop_t is not None:
                est_b += int(Hop_t.numel()) * elem_b
        if not self._preflight_slot(key, est_b, tdev):
            return False

        Hq_cpu = copy_to_cpu_pinned(Hq_t.detach()) if Hq_t.device.type == "cuda" else Hq_t.detach().clone()
        Hop_cpu = None
        if Hop_t is not None:
            Hop_cpu = copy_to_cpu_pinned(Hop_t.detach()) if Hop_t.device.type == "cuda" else Hop_t.detach().clone()

        return self.submit(
            key,
            _compute_expert_chunk_cpu,
            Hq_cpu,
            Hop_cpu,
            lbls_q,
            lbls_op,
            damp=damp,
            d=d,
            mode=mode,
            out_dtype=eff_out_dtype,
            target_device=tdev,
            err_cls=err_cls,
            est_vram_bytes=est_b,
            device=tdev,
        )

    def get(self, key: Any, *, timeout: float | None = None) -> Any:
        """Wait for ``key``, release its double-buffer slot, and return result (or propagate exception)."""
        with self._lock:
            if key not in self._futs:
                raise KeyError(f"AsyncCholeskyPrefetcher: unknown key {key!r}")
            fut = self._futs.pop(key)
            self._est_bytes.pop(key, None)
        return fut.result(timeout=timeout)

    def cancel(self, key: Any) -> bool:
        """Cancel and drop a pending key if present."""
        with self._lock:
            fut = self._futs.pop(key, None)
            self._est_bytes.pop(key, None)
        if fut is None:
            return False
        return bool(fut.cancel())

    def close(self, *, wait: bool = True) -> None:
        """Idempotent clean shutdown draining active work and guaranteeing zero leaked threads."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._futs.values())
            self._futs.clear()
            self._est_bytes.clear()
        for fut in pending:
            fut.cancel()
        self._pool.shutdown(wait=wait)
        # Drain exceptions from already-finished futures so nothing logs unobserved errors on GC.
        for fut in pending:
            if fut.done() and not fut.cancelled():
                try:
                    fut.exception()
                except Exception:
                    pass

    def __enter__(self) -> AsyncCholeskyPrefetcher:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(wait=True)
