# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Exact FP64 Cholesky helpers, hardware FP64-tier auto-detection, and overlapped CPU-BLAS fast path.

Consumer and workstation GPUs (e.g. compute capabilities 7.5, 8.6, 8.9, 12.0, 12.1) provide 1/64 FP64
throughput relative to FP32, whereas datacenter GPUs (7.0, 8.0, 9.0, 10.x) provide 1/2 FP64.
All Cholesky factorisations and triangular solves here stay in exact FP64 (never downgraded to FP32).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import os
import threading
import time
from typing import TYPE_CHECKING, Any

from fitq._lazy import lazy_torch

if TYPE_CHECKING:
    import torch
else:
    torch: Any = lazy_torch()

CHOLESKY_DEVICES = ("auto", "cpu", "gpu")

# Datacenter architectures with 1/2-rate FP64 (default stays GPU).
_HIGH_FP64_CAPS = frozenset({(6, 0), (7, 0), (8, 0), (9, 0)})
# Consumer / workstation / inference architectures with 1/64 (or 1/32) FP64.
_LOW_FP64_CAPS = frozenset({(7, 5), (8, 6), (8, 7), (8, 9)})

# Auto CPU-BLAS threshold on 1/64-FP64 consumer/workstation GPUs: small MoE Hessians (D <= 2048) stay on GPU,
# while large dense Hessians (D >= 4096, e.g. 4096..22016) route to exact FP64 CPU-BLAS + async background prefetch.
_AUTO_CPU_MIN_DIM = 4096
_PROBE_DIM = 768
# Cap single-matrix MKL/OpenBLAS FP64 Cholesky threads to avoid cross-CCX/NUMA barrier thrashing on 64+ core hosts.
_SINGLE_CPU_MAX_THREADS = 32

_CACHE_LOCK = threading.Lock()
_THREADS_LOCK = threading.Lock()
_ACTIVE_THREAD_OVERRIDES = 0
_SAVED_NUM_THREADS: int | None = None
_LOW_FP64_CACHE: dict[int, bool] = {}
_PROBE_CACHE: dict[tuple[int, int], dict[str, float | bool]] = {}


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


def hinv_onepass_fp64(
    H: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Single-pass exact FP64 reverse Cholesky + triangular solve: ``U = J @ inv(chol(J H J)) @ J``.

    Flips narrow inputs (e.g. FP32) before promoting to FP64 and casts ``Urev`` to ``out_dtype`` before
    the trailing flip (0-bit identical, halves flip memory traffic and peak memory, preserves column-major
    inner stride ``(1, n)`` on CUDA). Supports both 2-D ``[n, n]`` and 3-D ``[B, n, n]`` inputs.
    """
    n = H.shape[-1]
    if H.dtype == torch.float64:
        Hrev = H.flip(-2, -1)
    else:
        Hrev = H.flip(-2, -1).double()
    Lrev = torch.linalg.cholesky(Hrev)
    del Hrev
    eye = torch.eye(n, dtype=torch.float64, device=Lrev.device).expand_as(Lrev)
    Urev = torch.linalg.solve_triangular(Lrev, eye, upper=False)
    del Lrev, eye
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


def probe_fp64_cholesky_speed(
    device: torch.device | str | int | None = None,
    *,
    dim: int = _PROBE_DIM,
) -> dict[str, float | bool]:
    """Fast (< 50 ms) micro-probe comparing GPU FP64 vs pinned CPU-BLAS FP64 ``hinv_onepass``."""
    dev = _normalize_cuda_device(device)
    if dev is None:
        return {"dim": int(dim), "gpu_ms": 0.0, "cpu_ms": 0.0, "cpu_faster": False}
    n = int(dim)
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


def _cached_probe(dev: torch.device) -> dict[str, float | bool]:
    key = (int(dev.index or 0), int(torch.get_num_threads()))
    with _CACHE_LOCK:
        hit = _PROBE_CACHE.get(key)
        if hit is not None:
            return hit
    res = probe_fp64_cholesky_speed(dev, dim=_PROBE_DIM)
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
    eye_fp64: torch.Tensor | None,
    *,
    assume_finite: bool = False,
) -> tuple[torch.Tensor | None, int, str | None]:
    """Exact FP64 single-item CPU Cholesky inverse with non-PD / non-finite diagnostics."""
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
        eye = eye_fp64 if eye_fp64 is not None else torch.eye(Lrev.shape[-1], dtype=torch.float64)
        Urev = torch.linalg.solve_triangular(Lrev, eye, upper=False)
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

    eye_fp64 = torch.eye(n, dtype=torch.float64) if mode in ("auto", "fp64") else None
    err_lock = threading.Lock()
    first_err: list[tuple[int, str, int]] = []  # (idx, kind, info)

    def _run_item(i: int) -> None:
        if first_err:
            return
        H_i = h_pin[i % capacity]
        U_i, info_i, kind = _cpu_hinv_one_ex(H_i, mode, out_dtype, eye_fp64, assume_finite=assume_finite)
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
