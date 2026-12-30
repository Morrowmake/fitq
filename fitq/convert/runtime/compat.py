# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""PyTorch version compatibility helpers (PyTorch 2.3–2.15+).

Centralises the three APIs that changed across PyTorch 2.7–2.9:
  1. ``max_smem_optin(dev)`` — ``DeviceProperties.shared_memory_per_block_optin`` (added in PyTorch 2.7),
     with an architecture-aware compute-capability fallback on PyTorch < 2.7 (never silently swallowing
     ``AttributeError``).
  2. ``set_ieee_fp32`` / ``set_tf32_fp32`` / ``save_fp32_state`` / ``restore_fp32_state`` — unified
     ``fp32_precision`` API on PyTorch >= 2.9, falling back cleanly to ``allow_tf32`` on PyTorch < 2.9
     without ever mixing the two APIs on PyTorch >= 2.9.
  3. ``mm_f32`` / ``bmm_f32`` — fused ``out_dtype=torch.float32`` GEMM on PyTorch >= 2.8 CUDA, cleanly
     cached and falling back to ``torch.mm(a.float(), b.float())`` / ``torch.bmm(a.float(), b.float())``
     on PyTorch < 2.8 (or non-CUDA / non-bf16/fp16 inputs).
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import os
from typing import TYPE_CHECKING, Any

from fitq._lazy import lazy_torch

if TYPE_CHECKING:
    import torch
else:
    torch: Any = lazy_torch()

# Architecture-aware opt-in SMEM per block (bytes) for PyTorch < 2.7 where
# DeviceProperties.shared_memory_per_block_optin is unavailable.
_OPTIN_SMEM_BY_CC: dict[tuple[int, int], int] = {
    (7, 0): 98304,    # V100 / Volta (96 KiB)
    (8, 0): 167936,   # A100 / CMP 170HX (164 KiB; opt-in 166,912..167,936 B)
    (8, 6): 101376,   # RTX 3090 / GA102 (99 KiB)
    (8, 7): 167936,   # Orin (164 KiB)
    (8, 9): 101376,   # RTX 4090 / L40S / Ada (99 KiB)
    (9, 0): 233472,   # H100 / H200 / Hopper (228 KiB)
    (10, 0): 233472,  # B200 / Blackwell datacenter (228 KiB)
    (12, 0): 101376,  # RTX 5090 / RTX PRO 6000 Blackwell (99 KiB)
    (12, 1): 101376,  # GB10 / Blackwell workstation (99 KiB)
}

_MM_OUT_DTYPE_OK: bool | None = None
_BMM_OUT_DTYPE_OK: bool | None = None
_UNIFIED_MEM_CACHE: dict[int, bool] = {}
_CUDA_CC_CACHE: dict[int, tuple[int, int]] = {}
_CUDA_CC_QUERY_FN: Any = None

UNIFIED_CUDA_MEM_FRACTION_DEFAULTS: dict[str, float] = {
    "fisher_sens": 0.55,
    "convert": 0.70,
    "default": 0.65,
}


def all_finite(t: torch.Tensor) -> torch.Tensor:
    """Test finiteness with bounded scratch for large contiguous CPU float tensors."""
    step = 1 << 20
    if (
        t.device.type == "cpu"
        and t.dtype in (torch.float32, torch.float64)
        and t.numel() >= step
        and t.is_contiguous()
        and not t.is_neg()
    ):
        import numpy as np

        flat = t.detach().view(-1).numpy()
        result = all(np.isfinite(flat[i:i + step]).all() for i in range(0, flat.size, step))
        return torch.tensor(result, device=t.device)
    return torch.isfinite(t).all()


def clear_unified_memory_cache() -> None:
    """Clear cached unified-memory device detection results (primarily for tests)."""
    _UNIFIED_MEM_CACHE.clear()


def _alloc_conf_has_key(key: str, env: Mapping[str, str] | None = None) -> bool:
    """True when ``PYTORCH_ALLOC_CONF`` or ``PYTORCH_CUDA_ALLOC_CONF`` sets ``key``."""
    src = os.environ if env is None else env
    want = key.strip().lower()
    for var in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        raw = src.get(var)
        if not raw:
            continue
        for item in raw.split(","):
            tok = item.strip()
            if not tok:
                continue
            if "=" in tok and ":" not in tok:
                parts = [p.strip().lower() for p in tok.split("=", 1)]
            else:
                parts = [p.strip().lower() for p in tok.split(":")]
            if len(parts) >= 2 and (parts[0] == want or (len(parts) >= 3 and parts[1] == want)):
                return True
    return False


def _parse_unified_cuda_mem_fraction_env(env: Mapping[str, str] | None = None) -> tuple[str, float | None]:
    """Parse ``FITQ_UNIFIED_CUDA_MEM_FRACTION`` into ``('auto'|'off'|'override', fraction_or_None)``."""
    src = os.environ if env is None else env
    raw_orig = src.get("FITQ_UNIFIED_CUDA_MEM_FRACTION")
    raw = (raw_orig or "").strip().lower()
    if raw in ("", "auto"):
        return "auto", None
    if raw in ("0", "off", "false", "no", "none", "1", "1.0"):
        return "off", None
    try:
        val = float(raw)
        if not math.isfinite(val) or not (0.0 < val <= 1.0):
            raise ValueError
    except ValueError:
        raise ValueError(
            f"invalid FITQ_UNIFIED_CUDA_MEM_FRACTION={raw_orig!r}: expected float in (0, 1] or 'auto'/'off'"
        ) from None
    return ("off", None) if val == 1.0 else ("override", val)


def configure_unified_cuda_allocator(
    dev=None,
    *,
    stage: str = "default",
    fraction: float | None = None,
    log_fn=None,
) -> float | None:
    """Apply a host-headroom-preserving CUDA caching allocator fraction cap on unified-memory GPUs.

    No-op on CPU/MPS, discrete GPUs, or whenever ``per_process_memory_fraction`` is already configured via
    ``PYTORCH_ALLOC_CONF`` / ``PYTORCH_CUDA_ALLOC_CONF`` or ``torch.cuda.set_per_process_memory_fraction``.
    Honors ``FITQ_UNIFIED_CUDA_MEM_FRACTION=off|<float>``. Returns the applied fraction or ``None`` if unchanged.
    """
    if dev is not None and not isinstance(dev, int):
        try:
            d = torch.device(dev)
        except (TypeError, ValueError, RuntimeError):
            return None
        if d.type != "cuda":
            return None
    else:
        d = None
    if not torch.cuda.is_available():
        return None
    if d is None:
        idx = int(torch.cuda.current_device()) if dev is None else int(dev)
        d = torch.device("cuda", idx)
    elif d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    if not is_unified_memory_device(d):
        return None
    env_mode, env_frac = _parse_unified_cuda_mem_fraction_env()
    if _alloc_conf_has_key("per_process_memory_fraction") or env_mode == "off":
        return None
    emit = log_fn if log_fn is not None else (lambda m: print(m, flush=True))
    get_fn = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    cur_frac: float | None = None
    if get_fn is not None:
        try:
            got = float(get_fn(d))
            if math.isfinite(got):
                cur_frac = got
        except (AttributeError, AssertionError, RuntimeError, TypeError, ValueError):
            cur_frac = None
    if cur_frac is not None and 0.0 < cur_frac < 1.0:
        return None
    if env_mode == "override" and env_frac is not None:
        target_frac, source = float(env_frac), "FITQ_UNIFIED_CUDA_MEM_FRACTION"
    else:
        if cur_frac is None:
            emit(
                "[fitq unified-memory] skipping automatic CUDA allocator cap: "
                "cannot read current per_process_memory_fraction "
                "(set PYTORCH_ALLOC_CONF=per_process_memory_fraction:... or FITQ_UNIFIED_CUDA_MEM_FRACTION=<frac>)"
            )
            return None
        target_frac = float(
            UNIFIED_CUDA_MEM_FRACTION_DEFAULTS.get(stage, UNIFIED_CUDA_MEM_FRACTION_DEFAULTS["default"])
            if fraction is None else fraction
        )
        source = f"default:{stage}"
    set_fn = getattr(torch.cuda, "set_per_process_memory_fraction", None)
    if set_fn is None or not math.isfinite(target_frac) or not (0.0 < target_frac < 1.0):
        return None
    try:
        set_fn(float(target_frac), d)
    except (AttributeError, AssertionError, RuntimeError, TypeError):
        return None
    try:
        total_b = int(torch.cuda.get_device_properties(d).total_memory)
    except Exception:
        total_b = 0
    cap_str = f" (~{(total_b * target_frac) / (1 << 30):.1f}/{total_b / (1 << 30):.1f} GiB)" if total_b > 0 else ""
    emit(
        f"[fitq unified-memory] CUDA allocator cap={target_frac:.2f}{cap_str} ({source}); "
        f"override via PYTORCH_ALLOC_CONF=per_process_memory_fraction:... or FITQ_UNIFIED_CUDA_MEM_FRACTION=off|<frac>"
    )
    return float(target_frac)


def release_unified_cuda_cache(dev=None) -> bool:
    """Release PyTorch's CUDA caching allocator blocks on unified-memory GPUs before large host allocations."""
    if dev is not None and not isinstance(dev, int):
        try:
            if torch.device(dev).type != "cuda":
                return False
        except (TypeError, ValueError, RuntimeError):
            return False
    if not torch.cuda.is_available() or not is_unified_memory_device(dev):
        return False
    torch.cuda.empty_cache()
    return True


def is_unified_memory_device(dev=None) -> bool:
    """True when CUDA device ``dev`` shares unified system memory (e.g. NVIDIA GB10 / DGX Spark, Orin, Thor)."""
    from fitq.convert.runtime.subprocess_orch import is_unified_memory_gpu_name

    if dev is None:
        idx = int(torch.cuda.current_device())
    elif isinstance(dev, int):
        idx = int(dev)
    else:
        d = torch.device(dev)
        if d.type != "cuda":
            return False
        idx = int(torch.cuda.current_device()) if d.index is None else int(d.index)
    cached = _UNIFIED_MEM_CACHE.get(idx)
    if cached is not None:
        return cached
    is_uni = False
    try:
        props = torch.cuda.get_device_properties(idx)
        if bool(getattr(props, "is_integrated", False)):
            is_uni = True
        elif is_unified_memory_gpu_name(str(getattr(props, "name", ""))):
            is_uni = True
    except Exception:
        is_uni = False
    _UNIFIED_MEM_CACHE[idx] = is_uni
    return is_uni


def max_smem_optin(dev=None) -> int:
    """Return the CUDA device's opt-in dynamic shared memory limit per block (bytes).

    Uses ``torch.cuda.get_device_properties(dev).shared_memory_per_block_optin`` on PyTorch >= 2.7,
    and falls back to an architecture-aware lookup by compute capability on PyTorch < 2.7.
    """
    d = torch.cuda.current_device() if dev is None else dev
    props = torch.cuda.get_device_properties(d)
    if getattr(torch.version, "hip", None):
        base = getattr(props, "shared_memory_per_block", None)
        return int(base) if base is not None and int(base) > 0 else 65536
    optin = getattr(props, "shared_memory_per_block_optin", None)
    if optin is not None and int(optin) > 0:
        return int(optin)
    major = getattr(props, "major", None)
    minor = getattr(props, "minor", None)
    if isinstance(major, int) and isinstance(minor, int):
        cc = (major, minor)
    else:
        cc = tuple(int(x) for x in torch.cuda.get_device_capability(d))
    if cc in _OPTIN_SMEM_BY_CC:
        return _OPTIN_SMEM_BY_CC[cc]
    if cc[0] >= 8:
        return 101376
    base = getattr(props, "shared_memory_per_block", None)
    return int(base) if base is not None and int(base) > 0 else 49152


def _has_fp32_precision_api() -> bool:
    """True when PyTorch exposes the >= 2.9 ``fp32_precision`` API across cuBLAS and cuDNN."""
    matmul = getattr(torch.backends.cuda, "matmul", None)
    cudnn = getattr(torch.backends, "cudnn", None)
    conv = getattr(cudnn, "conv", None)
    rnn = getattr(cudnn, "rnn", None)
    return (
        matmul is not None
        and conv is not None
        and rnn is not None
        and hasattr(matmul, "fp32_precision")
        and hasattr(conv, "fp32_precision")
        and hasattr(rnn, "fp32_precision")
    )


def _fp32_mods():
    return (
        ("cuda.matmul", torch.backends.cuda.matmul),
        ("cudnn.conv", torch.backends.cudnn.conv),
        ("cudnn.rnn", torch.backends.cudnn.rnn),
    )


def disable_matmul_tf32() -> None:
    """Request IEEE FP32 matmuls without changing cuDNN convolution or RNN settings."""
    # The public setter synchronizes both generations of cuBLAS precision flags.
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    else:
        torch.backends.cuda.matmul.allow_tf32 = False


def set_ieee_fp32(set_: bool = True) -> dict[str, str]:
    """Set (if ``set_``) and read IEEE FP32 precision state (TF32 off everywhere).

    Uses PyTorch >= 2.9's ``fp32_precision`` API exclusively when available, and cleanly falls back
    to ``allow_tf32`` on PyTorch < 2.9. Always returns ``{"cuda.matmul", "cudnn.conv", "cudnn.rnn"}``
    mapped to ``"ieee"`` (or the live non-IEEE setting).
    """
    if _has_fp32_precision_api():
        mods = _fp32_mods()
        if set_:
            for _, m in mods:
                m.fp32_precision = "ieee"
        return {n: str(m.fp32_precision) for n, m in mods}
    if set_:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    mm_p = "tf32" if bool(torch.backends.cuda.matmul.allow_tf32) else "ieee"
    cd_p = "tf32" if bool(torch.backends.cudnn.allow_tf32) else "ieee"
    return {"cuda.matmul": mm_p, "cudnn.conv": cd_p, "cudnn.rnn": cd_p}


def save_fp32_state() -> dict[str, object]:
    """Capture current cuBLAS/cuDNN FP32 precision settings using the active PyTorch API."""
    if _has_fp32_precision_api():
        return {"_api": "fp32_precision", **{n: m.fp32_precision for n, m in _fp32_mods()}}
    return {
        "_api": "allow_tf32",
        "cuda.matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def set_tf32_fp32() -> dict[str, object]:
    """Enable TF32 for FP32 GEMMs/convs using the active PyTorch API; return saved state for restore."""
    saved = save_fp32_state()
    if getattr(torch.version, "hip", None):
        return saved
    if saved["_api"] == "fp32_precision":
        for _, m in _fp32_mods():
            m.fp32_precision = "tf32"
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return saved


def restore_fp32_state(saved: dict[str, object]) -> None:
    """Restore cuBLAS/cuDNN FP32 precision settings captured by ``save_fp32_state()``."""
    if saved.get("_api") == "fp32_precision":
        for n, m in _fp32_mods():
            m.fp32_precision = saved[n]
    else:
        torch.backends.cuda.matmul.allow_tf32 = bool(saved["cuda.matmul"])
        torch.backends.cudnn.allow_tf32 = bool(saved["cudnn"])


def _cuda_device_capability(dev=None) -> tuple[int, int]:
    """Cached ``torch.cuda.get_device_capability`` per device index (auto-invalidates if monkeypatched)."""
    global _CUDA_CC_QUERY_FN
    fn = torch.cuda.get_device_capability
    if fn is not _CUDA_CC_QUERY_FN:
        _CUDA_CC_CACHE.clear()
        _CUDA_CC_QUERY_FN = fn
    if dev is None:
        try:
            idx = int(torch.cuda.current_device())
        except Exception:
            return tuple(fn(None))
    elif isinstance(dev, int):
        idx = dev
    else:
        d = torch.device(dev)
        if d.index is not None:
            idx = int(d.index)
        else:
            try:
                idx = int(torch.cuda.current_device())
            except Exception:
                return tuple(fn(dev))
    cc = _CUDA_CC_CACHE.get(idx)
    if cc is None:
        cc = tuple(fn(idx))
        _CUDA_CC_CACHE[idx] = cc
    return cc


def triton_cuda_arch_ok(dev=None) -> bool:
    """True when Triton kernels may be auto-dispatched on ``dev`` (AMD HIP or NVIDIA sm_80+).

    Triton 3.3+ dropped Volta (sm_70) codegen and rejects ``tl.bfloat16`` on pre-Ampere CUDA GPUs.
    """
    if getattr(torch.version, "hip", None):
        return True
    try:
        return _cuda_device_capability(dev)[0] >= 8
    except Exception:
        return False


def mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute ``a @ b`` with FP32 output.

    Uses fused ``torch.mm(a, b, out_dtype=torch.float32)`` on CUDA fp16/bf16 when supported
    (PyTorch >= 2.8, sm_80+ or HIP), caching support once and cleanly falling back to
    ``torch.mm(a.float(), b.float())`` on PyTorch < 2.8 (or pre-Ampere / non-CUDA / non-half inputs).
    """
    global _MM_OUT_DTYPE_OK
    if a.dtype == torch.float32 and b.dtype == torch.float32:
        return torch.mm(a, b)
    if (
        a.is_cuda and b.is_cuda and a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16)
        and (getattr(torch.version, "hip", None) or _cuda_device_capability(a.device)[0] >= 8)
    ):
        if _MM_OUT_DTYPE_OK is not False:
            try:
                out = torch.mm(a, b, out_dtype=torch.float32)
                _MM_OUT_DTYPE_OK = True
                return out
            except TypeError as exc:
                if "out_dtype" not in str(exc):
                    raise
                _MM_OUT_DTYPE_OK = False
    return torch.mm(a.float(), b.float())


def bmm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute batched ``a @ b`` with FP32 output.

    Uses fused ``torch.bmm(a, b, out_dtype=torch.float32)`` on CUDA fp16/bf16 when supported
    (PyTorch >= 2.8, sm_80+ or HIP), caching support once and cleanly falling back to
    ``torch.bmm(a.float(), b.float())`` on PyTorch < 2.8 (or pre-Ampere / non-CUDA / non-half inputs).
    """
    global _BMM_OUT_DTYPE_OK
    if a.dtype == torch.float32 and b.dtype == torch.float32:
        return torch.bmm(a, b)
    if (
        a.is_cuda and b.is_cuda and a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16)
        and (getattr(torch.version, "hip", None) or _cuda_device_capability(a.device)[0] >= 8)
    ):
        if _BMM_OUT_DTYPE_OK is not False:
            try:
                out = torch.bmm(a, b, out_dtype=torch.float32)
                _BMM_OUT_DTYPE_OK = True
                return out
            except TypeError as exc:
                if "out_dtype" not in str(exc):
                    raise
                _BMM_OUT_DTYPE_OK = False
    return torch.bmm(a.float(), b.float())


def _amdgpu_card_free(d, hip_total: int | None = None) -> int | None:
    """Free VRAM of the whole card from the amdgpu driver (sysfs), on ROCm; None elsewhere or when unreadable.

    On ROCm (e.g. ROCm 7.2 / gfx1101), hipMemGetInfo counts only this process's allocations and ignores
    VRAM held by other processes (such as a desktop compositor). The driver's mem_info_vram_used counts
    every process on the card."""
    if getattr(torch.version, "hip", None) is None:
        return None
    try:
        pr = torch.cuda.get_device_properties(d)
        base = f"/sys/bus/pci/devices/{int(pr.pci_domain_id):04x}:{int(pr.pci_bus_id):02x}:{int(pr.pci_device_id):02x}.0"
        with open(base + "/mem_info_vram_total") as f:
            tot = int(f.read())
        if hip_total is not None and tot < int(hip_total * 0.9):
            return None
        with open(base + "/mem_info_vram_used") as f:
            used = int(f.read())
        return max(0, tot - used)
    except (AttributeError, AssertionError, OSError, ValueError, RuntimeError):
        return None


def unified_available_bytes() -> int | None:
    """Memory a unified-memory GPU can still get: ``MemAvailable`` minus ``FITQ_UNIFIED_RESERVE_GIB`` (default 0).

    Deliberately not the cgroup headroom: GPU allocations there are not charged to the process's cgroup, so a
    container's memory limit bounds its host memory only. None when ``/proc/meminfo`` cannot be read."""
    from fitq.convert import runner

    try:
        with open(runner._PROC_MEMINFO_PATH, encoding="utf-8") as f:
            avail = next(int(ln.split()[1]) * 1024 for ln in f if ln.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    try:
        reserve = max(0, int(float(os.environ.get("FITQ_UNIFIED_RESERVE_GIB", "")) * (1 << 30)))
    except (ValueError, OverflowError):
        reserve = 0
    return max(0, avail - reserve)


def mem_get_info(dev=None) -> tuple[int, int]:
    """torch.cuda.mem_get_info, honouring unified-memory ``MemAvailable`` and per-process memory-fraction caps.

    On unified-memory CUDA GPUs (such as NVIDIA GB10 / DGX Spark), ``torch.cuda.mem_get_info`` excludes
    reclaimable Linux page cache (often reporting only a few GiB free when >100 GiB is actually available).
    On those devices this queries ``/proc/meminfo`` ``MemAvailable`` (see ``unified_available_bytes``) so host + GPU
    share one accurate memory budget.

    When a caller sets ``torch.cuda.set_per_process_memory_fraction(f)``, PyTorch refuses to allocate past
    ``f * total``, so ``total = f * total`` and ``free = min(free, f * total - memory_reserved)``.
    On ROCm ``free`` is also capped by the card's free VRAM from ``amdgpu`` sysfs (see ``_amdgpu_card_free``).
    """
    if dev is None:
        d = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(dev, int):
        d = torch.device("cuda", dev)
    else:
        d = torch.device(dev)
        if d.type == "cuda" and d.index is None:
            d = torch.device("cuda", torch.cuda.current_device())
    if is_unified_memory_device(d):
        cuda_free, cuda_total = 0, 0
        try:
            cuda_free, cuda_total = torch.cuda.mem_get_info(d)
        except Exception:
            try:
                cuda_total = int(torch.cuda.get_device_properties(d).total_memory)
            except Exception:
                cuda_total = 0
        host_tot: int | None = None
        host_avail: int | None = None
        try:
            from fitq.convert.runner import host_ram_status_bytes

            _, host_tot, host_avail = host_ram_status_bytes()
        except Exception:
            pass
        unified_avail = unified_available_bytes()
        if unified_avail is not None:
            host_avail = unified_avail
        total = int(cuda_total) if int(cuda_total) > 0 else int(host_tot or 0)
        if host_avail is not None:
            free = min(int(host_avail), total) if total > 0 else int(host_avail)
        else:
            free = int(cuda_free)
    else:
        free, total = torch.cuda.mem_get_info(d)
        card_free = _amdgpu_card_free(d, hip_total=total)
        if card_free is not None:
            free = min(free, card_free)
    try:
        frac = float(torch.cuda.get_per_process_memory_fraction(d))
    except (AttributeError, AssertionError, RuntimeError, TypeError):
        frac = 1.0
    if not (0.0 < frac < 1.0):
        return int(free), int(total)
    cap = int(total * frac)
    return int(max(0, min(free, cap - torch.cuda.memory_reserved(d)))), cap

