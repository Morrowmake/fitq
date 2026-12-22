# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Lightweight hardware and environment probe (``fitq probe``).

Detects GPU backend (CUDA / ROCm / Apple Silicon MPS / CPU), GPU names, count, VRAM,
compute capability, FP64 throughput tier (1/2 datacenter vs 1/64 consumer/workstation),
host RAM, ``/dev/shm``, target disk space, optional fast-kernel packages (``fla``,
``causal_conv1d``, ``triton``), and GPU compilers (``nvcc``, ``hipcc``, Metal) in < 2 s
without allocating GPU memory.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

from fitq.convert.runtime.subprocess_orch import (
    is_unified_memory_gpu_name,
    parse_nvidia_smi_mib,
    visible_devices_var,
)


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _probe_disk_usage(path: str | Path) -> tuple[float | None, float | None]:
    p = Path(path).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        du = shutil.disk_usage(p)
        return round(du.total / float(1 << 30), 2), round(du.free / float(1 << 30), 2)
    except OSError:
        return None, None


def _available_cpu_count() -> int:
    try:
        aff = os.sched_getaffinity(0)
        if aff:
            return max(1, len(aff))
    except (AttributeError, OSError):
        pass
    return max(1, os.cpu_count() or 1)


def _probe_host_ram_gib() -> tuple[float | None, float | None]:
    """Return ``(total_gib, avail_gib)`` using runner's single-source RAM helper + macOS sysctl fallback."""
    tot_b: int | None = None
    avail_b: int | None = None
    try:
        from fitq.convert.runner import host_ram_status_bytes

        _, tot_b, avail_b = host_ram_status_bytes()
    except Exception:
        pass
    if tot_b is None and sys.platform == "darwin":
        try:
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2)
            if r.returncode == 0 and r.stdout.strip().isdigit():
                tot_b = int(r.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            pass
    if avail_b is None and sys.platform == "darwin" and tot_b is not None:
        try:
            r = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2)
            if r.returncode == 0:
                page_sz = 16384
                first = r.stdout.splitlines()[0] if r.stdout else ""
                if "page size of" in first:
                    tok = first.split("page size of", 1)[1].strip().split()[0]
                    if tok.isdigit():
                        page_sz = int(tok)
                free_pages = 0
                for ln in r.stdout.splitlines():
                    for key in ("Pages free:", "Pages inactive:", "Pages speculative:", "Pages purgeable:"):
                        if ln.startswith(key):
                            val = ln.split(":", 1)[1].strip().rstrip(".")
                            if val.isdigit():
                                free_pages += int(val)
                if free_pages > 0:
                    avail_b = min(tot_b, free_pages * page_sz)
        except (OSError, subprocess.TimeoutExpired):
            pass
    tot_g = round(tot_b / float(1 << 30), 2) if tot_b is not None else None
    avail_g = round(avail_b / float(1 << 30), 2) if avail_b is not None else None
    return tot_g, avail_g


def _classify_fp64_tier(major: int | None, minor: int | None, *, device_idx: int | None = None) -> tuple[str, bool]:
    """Classify CUDA GPU FP64 throughput tier via ``fitq.convert.cholesky`` without unnecessary CUDA init."""
    from fitq.convert.cholesky import _classify_compute_capability, is_low_fp64_gpu

    if major is not None and minor is not None:
        classified = _classify_compute_capability(int(major), int(minor))
        if classified is True:
            return "1/64", True
        if classified is False:
            return "1/2", False
    # Unknown compute capability: fall back to cholesky.is_low_fp64_gpu only when torch CUDA is ready.
    if device_idx is not None:
        try:
            import torch

            if torch.cuda.is_available():
                low = bool(is_low_fp64_gpu(device_idx))
                return ("1/64" if low else "1/2"), low
        except Exception:
            pass
    return "unknown", False


def _torch_cuda_total_memory_gib(idx_s: str) -> float | None:
    """Fallback total memory query via ``torch.cuda.get_device_properties`` when ``nvidia-smi`` returns ``[N/A]``."""
    if not idx_s.isdigit():
        return None
    try:
        import torch

        if torch.cuda.is_available() and int(idx_s) < torch.cuda.device_count():
            tot_b = int(torch.cuda.get_device_properties(int(idx_s)).total_memory)
            if tot_b > 0:
                return round(tot_b / float(1 << 30), 2)
    except Exception:
        pass
    return None


def _query_nvidia_smi_detailed() -> list[dict[str, Any]]:
    """Query visible NVIDIA GPUs via ``nvidia-smi`` without initializing CUDA.

    Handles unified-memory GPUs (e.g. NVIDIA GB10 / DGX Spark) where ``nvidia-smi`` reports
    ``[N/A]`` for ``memory.total`` / ``memory.free`` by sizing available memory from
    ``/proc/meminfo`` ``MemAvailable`` (with ``torch.cuda.get_device_properties`` total fallback).
    """
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,compute_cap,uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if r.returncode != 0:
        return []
    host_ram_cache: tuple[float | None, float | None] | None = None
    raw_gpus: list[dict[str, Any]] = []
    for ln in r.stdout.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 5:
            continue
        idx_s, name = parts[0], parts[1]
        try:
            tot_mib = parse_nvidia_smi_mib(parts[2])
            free_mib = parse_nvidia_smi_mib(parts[3])
        except ValueError:
            continue
        is_unified = (tot_mib is None) or (free_mib is None) or is_unified_memory_gpu_name(name)
        if is_unified:
            if host_ram_cache is None:
                host_ram_cache = _probe_host_ram_gib()
            host_tot_g, host_avail_g = host_ram_cache
            if tot_mib is not None:
                vram_tot_g: float | None = round(tot_mib / 1024.0, 2)
            elif host_tot_g is not None:
                vram_tot_g = host_tot_g
            else:
                vram_tot_g = _torch_cuda_total_memory_gib(idx_s)
            if host_avail_g is not None:
                vram_free_g: float | None = host_avail_g
            elif free_mib is not None:
                vram_free_g = round(free_mib / 1024.0, 2)
            else:
                vram_free_g = vram_tot_g
        else:
            assert tot_mib is not None and free_mib is not None
            vram_tot_g = round(tot_mib / 1024.0, 2)
            vram_free_g = round(free_mib / 1024.0, 2)
        cc_raw = parts[4]
        uuid_s = parts[5] if len(parts) > 5 else None
        maj: int | None = None
        minr: int | None = None
        if "." in cc_raw:
            cc_p = cc_raw.split(".", 1)
            if cc_p[0].isdigit() and cc_p[1].isdigit():
                maj, minr = int(cc_p[0]), int(cc_p[1])
        fp64_tier, is_low = _classify_fp64_tier(maj, minr)
        raw_gpus.append({
            "id": idx_s,
            "name": name,
            "uuid": uuid_s,
            "vram_total_gib": vram_tot_g,
            "vram_free_gib": vram_free_g,
            "unified_memory": bool(is_unified),
            "compute_capability": f"{maj}.{minr}" if (maj is not None and minr is not None) else None,
            "fp64_tier": fp64_tier,
            "is_low_fp64": is_low,
        })
    cvd = os.environ.get(visible_devices_var())
    if cvd is not None:
        allowed = [t.strip() for t in cvd.split(",") if t.strip()]
        if not allowed:
            return []
        by_id = {g["id"]: g for g in raw_gpus}
        by_uuid: dict[str, dict[str, Any]] = {}
        for g in raw_gpus:
            u = str(g.get("uuid") or "").lower()
            if u:
                by_uuid[u[4:] if u.startswith("gpu-") else u] = g
        filtered = []
        for tok in allowed:
            g = by_id.get(tok)
            if g is None:  # CUDA_VISIBLE_DEVICES pins may be GPU-<uuid>, not an index
                u = tok.lower()
                g = by_uuid.get(u[4:] if u.startswith("gpu-") else u)
            if g is not None:
                filtered.append(g)
        return filtered
    return raw_gpus


def _query_rocm_gpus() -> list[dict[str, Any]]:
    """Detect AMD ROCm GPUs when running on a HIP build or when ``rocm-smi`` is present."""
    is_hip = False
    try:
        import torch

        is_hip = getattr(torch.version, "hip", None) is not None
    except Exception:
        pass
    if not is_hip and shutil.which("rocm-smi") is None:
        return []
    gpus: list[dict[str, Any]] = []
    if is_hip:
        try:
            import torch

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    tot_g = round(props.total_memory / float(1 << 30), 2)
                    try:
                        free_b, _ = torch.cuda.mem_get_info(i)
                        free_g = round(free_b / float(1 << 30), 2)
                    except Exception:
                        free_g = tot_g
                    gpus.append({
                        "id": str(i),
                        "name": str(props.name),
                        "vram_total_gib": tot_g,
                        "vram_free_gib": free_g,
                        "compute_capability": getattr(props, "gcnArchName", None) or None,
                        "fp64_tier": "rocm",
                        "is_low_fp64": False,
                    })
        except Exception:
            pass
    return gpus


def _detect_apple_mps() -> dict[str, Any] | None:
    """Detect Apple Silicon MPS availability without allocating tensors."""
    if sys.platform != "darwin":
        return None
    mps_ok = False
    try:
        import torch

        mps_mod = getattr(torch.backends, "mps", None)
        mps_ok = bool(mps_mod is not None and mps_mod.is_available())
    except Exception:
        pass
    if not mps_ok:
        return None
    chip = platform.processor() or "Apple Silicon"
    try:
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=2)
        if r.returncode == 0 and r.stdout.strip():
            chip = r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    tot_g, avail_g = _probe_host_ram_gib()
    return {
        "id": "mps:0",
        "name": f"{chip} (Apple MPS)",
        "vram_total_gib": tot_g,
        "vram_free_gib": avail_g,
        "unified_memory": True,
        "compute_capability": "metal",
        "fp64_tier": "apple-silicon",
        "is_low_fp64": True,
    }


def _find_compiler(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    if name in ("nvcc", "hipcc"):
        try:
            from fitq.convert.runtime import build as cuda_build

            ch = cuda_build.cuda_home()
            if ch:
                cand = Path(ch) / "bin" / name
                if cand.is_file():
                    return str(cand)
        except Exception:
            for env_k in ("CUDA_HOME", "CUDA_PATH"):
                ch = os.environ.get(env_k)
                if ch:
                    cand = Path(ch) / "bin" / name
                    if cand.is_file():
                        return str(cand)
    return None


def _has_metal_compiler() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        r = subprocess.run(["xcrun", "-f", "metal"], capture_output=True, text=True, timeout=2)
        return r.returncode == 0 and bool(r.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def detect_best_device(*, probe: dict[str, Any] | None = None) -> str:
    """Auto-detect the best available compute device (``cuda`` -> ``mps`` -> ``cpu``)."""
    info = probe if probe is not None else probe_hardware()
    rec = info.get("recommended_device")
    if isinstance(rec, str) and rec in ("cuda", "mps", "cpu"):
        return rec
    backend = str(info.get("backend") or "cpu")
    if backend in ("cuda", "rocm") and int(info.get("gpu_count") or 0) > 0:
        return "cuda"
    if backend == "mps":
        return "mps"
    return "cpu"


def probe_hardware(target_path: str | Path | None = None) -> dict[str, Any]:
    """Probe local hardware, memory, disk, fast-kernel packages, and compilers in < 2 s."""
    rocm_gpus = _query_rocm_gpus()
    cuda_gpus = [] if rocm_gpus else _query_nvidia_smi_detailed()
    mps_gpu = None if (rocm_gpus or cuda_gpus) else _detect_apple_mps()

    if rocm_gpus:
        backend = "rocm"
        gpus = rocm_gpus
    elif cuda_gpus:
        backend = "cuda"
        gpus = cuda_gpus
    elif mps_gpu is not None:
        backend = "mps"
        gpus = [mps_gpu]
    else:
        backend = "cpu"
        gpus = []

    tiers = {str(g.get("fp64_tier") or "unknown") for g in gpus}
    if not gpus:
        fp64_summary = "cpu"
    elif len(tiers) == 1:
        fp64_summary = next(iter(tiers))
    else:
        fp64_summary = "mixed"

    vram_totals = [float(g["vram_total_gib"]) for g in gpus if isinstance(g.get("vram_total_gib"), (int, float))]
    vram_frees = [float(g["vram_free_gib"]) for g in gpus if isinstance(g.get("vram_free_gib"), (int, float))]
    is_unified_mem = any(bool(g.get("unified_memory")) for g in gpus)

    ram_tot, ram_avail = _probe_host_ram_gib()
    shm_path = Path("/dev/shm")
    if shm_path.is_dir() and os.access(shm_path, os.W_OK | os.X_OK):
        shm_tot, shm_free = _probe_disk_usage(shm_path)
    else:
        shm_tot, shm_free = None, None

    disk_target = Path(target_path).expanduser() if target_path is not None else Path.cwd()
    disk_tot, disk_free = _probe_disk_usage(disk_target)

    torch_ver: str | None = None
    torch_cuda_build: str | None = None
    torch_cuda_available: bool = False
    if _module_present("torch"):
        try:
            import torch

            torch_ver = str(getattr(torch, "__version__", "")) or None
            torch_cuda_build = getattr(getattr(torch, "version", None), "cuda", None)
            torch_cuda_available = bool(torch.cuda.is_available())
        except Exception:
            torch_ver = None
            torch_cuda_build = None
            torch_cuda_available = False

    warnings: list[str] = []
    if backend == "cuda" and gpus:
        if torch_ver is None:
            rec_dev = "cpu"
            warnings.append(
                "NVIDIA GPU detected, but PyTorch is not installed (cannot run --device cuda). "
                "Install CUDA PyTorch with: pip install -e '.[cuda]'"
            )
        elif not torch_cuda_available:
            rec_dev = "cpu"
            if torch_cuda_build is None:
                warnings.append(
                    f"NVIDIA GPU detected, but installed PyTorch ({torch_ver}) is CPU-only (no CUDA support). "
                    "Install a CUDA build of PyTorch (e.g. pip install -e '.[cuda]' or "
                    "https://pytorch.org/get-started/locally/)."
                )
            else:
                warnings.append(
                    f"NVIDIA GPU detected, but torch.cuda.is_available() is False "
                    f"(PyTorch {torch_ver}, CUDA {torch_cuda_build}). "
                    "Check your NVIDIA driver, CUDA_VISIBLE_DEVICES, or PyTorch CUDA wheel."
                )
        else:
            rec_dev = "cuda"
    elif backend == "rocm" and gpus:
        rec_dev = "cuda"
    elif backend == "mps":
        rec_dev = "mps"
    else:
        rec_dev = "cpu"

    return {
        "format": "fitq-probe/1",
        "platform": platform.system().lower(),
        "machine": platform.machine(),
        "backend": backend,
        "recommended_device": rec_dev,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "unified_memory": is_unified_mem,
        "gpu_vram_min_gib": min(vram_totals) if vram_totals else None,
        "gpu_vram_total_gib": (
            (round(max(vram_totals), 2) if is_unified_mem else round(sum(vram_totals), 2))
            if vram_totals
            else None
        ),
        "gpu_vram_free_min_gib": min(vram_frees) if vram_frees else None,
        "fp64_tier": fp64_summary,
        "cpu_count": _available_cpu_count(),
        "host_ram_total_gib": ram_tot,
        "host_ram_avail_gib": ram_avail,
        "shm_total_gib": shm_tot,
        "shm_free_gib": shm_free,
        "disk_path": str(disk_target),
        "disk_total_gib": disk_tot,
        "disk_free_gib": disk_free,
        "packages": {
            "fla": _module_present("fla"),
            "causal_conv1d": _module_present("causal_conv1d"),
            "triton": _module_present("triton"),
            "torch": torch_ver,
            "torch_cuda": torch_cuda_available,
        },
        "compilers": {
            "nvcc": _find_compiler("nvcc"),
            "hipcc": _find_compiler("hipcc"),
            "metal": _has_metal_compiler(),
        },
        "warnings": warnings,
    }


def _fp64_label(tier: str) -> str:
    if tier == "1/2":
        return "1/2 FP64 datacenter"
    if tier == "1/64":
        return "1/64 FP64 consumer/workstation (auto CPU-BLAS Cholesky)"
    if tier == "apple-silicon":
        return "Apple Silicon unified memory (MPS)"
    if tier == "rocm":
        return "AMD ROCm"
    if tier == "cpu":
        return "CPU only"
    return tier


def format_probe_table(info: dict[str, Any]) -> str:
    """Render a crisp plain-English hardware summary table."""
    lines = [
        "FITQ Hardware Probe",
        "=" * 70,
        f"  {'Backend:':20s} {str(info['backend']).upper()} (recommended --device {info['recommended_device']})",
        f"  {'FP64 Tier:':20s} {_fp64_label(str(info['fp64_tier']))}",
    ]
    gpus = info.get("gpus") or []
    if gpus:
        lines.append(f"  {'GPUs:':20s} {len(gpus)} visible")
        for g in gpus:
            v_tot = f"{g['vram_total_gib']:.1f}" if isinstance(g.get("vram_total_gib"), (int, float)) else "?"
            v_free = f"{g['vram_free_gib']:.1f}" if isinstance(g.get("vram_free_gib"), (int, float)) else "?"
            cc = f"sm_{g['compute_capability'].replace('.', '')}" if g.get("compute_capability") and "." in str(g["compute_capability"]) else str(g.get("compute_capability") or "")
            cc_s = f" · {cc}" if cc else ""
            uni_s = ", unified" if g.get("unified_memory") else ""
            lines.append(f"    [{g['id']}] {g['name']} ({v_free}/{v_tot} GiB free{uni_s}{cc_s} · {g['fp64_tier']})")
    else:
        lines.append(f"  {'GPUs:':20s} none detected (CPU fallback)")

    ram_t, ram_a = info.get("host_ram_total_gib"), info.get("host_ram_avail_gib")
    ram_s = f"{ram_a:.1f} / {ram_t:.1f} GiB free" if (ram_t is not None and ram_a is not None) else "unknown"
    if info.get("unified_memory") and ram_s != "unknown":
        ram_s += " (shared unified memory with GPU)"
    shm_t, shm_f = info.get("shm_total_gib"), info.get("shm_free_gib")
    shm_s = f"{shm_f:.1f} / {shm_t:.1f} GiB free" if (shm_t is not None and shm_f is not None) else "unavailable"
    d_t, d_f = info.get("disk_total_gib"), info.get("disk_free_gib")
    disk_s = f"{d_f:.1f} / {d_t:.1f} GiB free ({info.get('disk_path', '.')})" if (d_t is not None and d_f is not None) else "unknown"
    pkgs = info.get("packages") or {}
    pkg_bits = [f"{k}={'yes' if pkgs.get(k) else 'no'}" for k in ("fla", "causal_conv1d", "triton")]
    if pkgs.get("torch"):
        tc_tag = ""
        if info.get("backend") == "cuda" and pkgs.get("torch_cuda") is False:
            tc_tag = " (CPU-only / CUDA unavailable)"
        pkg_bits.append(f"torch={pkgs['torch']}{tc_tag}")
    else:
        pkg_bits.append("torch=not installed")
    comp = info.get("compilers") or {}
    comp_bits = [
        f"nvcc={'yes' if comp.get('nvcc') else 'no'}",
        f"hipcc={'yes' if comp.get('hipcc') else 'no'}",
        f"metal={'yes' if comp.get('metal') else 'no'}",
    ]
    lines.extend([
        f"  {'CPU cores:':20s} {info.get('cpu_count', '?')}",
        f"  {'Host RAM:':20s} {ram_s}",
        f"  {'/dev/shm:':20s} {shm_s}",
        f"  {'Target disk:':20s} {disk_s}",
        f"  {'Fast kernels:':20s} {', '.join(pkg_bits)}",
        f"  {'Compilers:':20s} {', '.join(comp_bits)}",
    ])
    for w in info.get("warnings") or ():
        lines.append(f"  {'WARNING:':20s} {w}")
    lines.append("=" * 70)
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq probe",
        description="Detect GPUs, FP64 tier, VRAM, host RAM, /dev/shm, disk space, and fast-kernel packages.",
    )
    p.add_argument("--path", default=None, metavar="DIR", help="Optional target directory to check free disk space on")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    info = probe_hardware(target_path=a.path)
    if a.as_json:
        print(json.dumps(info, indent=2))
    else:
        print(format_probe_table(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
