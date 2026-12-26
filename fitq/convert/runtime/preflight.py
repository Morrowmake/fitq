# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fast plan/preflight guards for ``fitq convert`` / ``fitq quantize`` (zero CUDA init in parent).

Covers:
  1. ``--out`` overwrite guard (refuses existing ``model.fitq``, target ``.fitq``, or orphan ``*.fitq.shard``
     before any model/calibration work, while permitting legitimate crash-resume and post-convert resume).
  2. Fast CUDA/ROCm dev-header & toolchain preflight probe (verifies ``cuda_runtime.h`` and ``cusparse.h``
     across ``CUDA_HOME/include``, ``CPATH``, ``CPLUS_INCLUDE_PATH``, and ``torch.utils.cpp_extension.include_paths``
     plus a lightweight ``< 1 s`` ``nvcc -E`` preprocessor probe when extensions are not already cached).
  3. Portable toolchain metadata collection (``nvcc``, ``cxx``, ``torch``, ``torch_cuda``, ``numpy``, ``python``)
     for plan JSON and run receipts.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from fitq.format.writer import (
    find_existing_checkpoint_files,
    format_checkpoint_overwrite_error,
)

CUDA_REQUIRED_HEADERS: tuple[str, ...] = ("cuda_runtime.h", "cusparse.h")
_TOOL_VER_CACHE: dict[tuple[str, str], str | None] = {}


def _is_post_convert_resume(plan: dict, *, plan_signature_fn: Callable[[dict], str]) -> bool:
    """True when ``pipeline_state.json`` matches ``plan`` and ``out`` belongs to this resumable run.

    Permits:
      - ``convert`` already marked ``done`` in ``pipeline_state.json`` (post-convert verify/eval resume);
      - crash right after ``driver.py`` published ``fitq_manifest.json`` & marked ``state.json`` ``phase='done'``
        before ``quantize.py`` updated ``pipeline_state.json``;
      - crash mid-publish (``state.json`` ``phase='write'`` with uncommitted partial shards and no ``fitq_manifest.json``).
    Never permits overwriting an unrelated checkpoint or a conflicting ``fitq_manifest.json``.
    """
    work = plan.get("work")
    if not work:
        return False
    work_p = Path(work)
    state_path = work_p / "pipeline_state.json"
    if not state_path.is_file():
        return False
    try:
        prev = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(prev, dict) or prev.get("format") != "fitq-pipeline-state/1":
        return False
    if prev.get("signature") != plan_signature_fn(plan):
        return False
    conv_st = ((prev.get("stages") or {}).get("convert") or {}).get("state")
    if conv_st == "done":
        return True
    if conv_st not in ("running", "paused", "failed"):
        return False
    conv_state_p = work_p / "state.json"
    if not conv_state_p.is_file():
        return False
    try:
        cst = json.loads(conv_state_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(cst, dict):
        return False
    out_raw = plan.get("out")
    if not out_raw:
        return False
    out_p = Path(out_raw)
    out_dir = out_p.parent if out_p.name == "fitq_manifest.json" else out_p
    has_manifest = (out_dir / "fitq_manifest.json").is_file()
    phase = cst.get("phase")
    if phase == "done" and has_manifest:
        return True
    if plan.get("also_out") and phase in ("tables", "write") and (cst.get("outputs_done") or []):
        return True
    if plan.get("low_disk") and phase in ("tables", "write"):
        from fitq.convert.runtime.low_disk import publishing
        if publishing(work_p, out_dir):
            return True
    if phase == "write" and not has_manifest:
        return True
    return False


def check_out_overwrite_preflight(plan: dict, *, plan_signature_fn: Callable[[dict], str]) -> None:
    """Refuse overwriting an existing checkpoint under ``plan['out']`` (or ``plan['also_out']``) before running."""
    out_raw = plan.get("out")
    if not out_raw:
        return
    out_path = Path(out_raw)
    clashes = find_existing_checkpoint_files(out_path)
    is_resume = _is_post_convert_resume(plan, plan_signature_fn=plan_signature_fn)
    if clashes and not is_resume:
        raise RuntimeError(format_checkpoint_overwrite_error(out_path, clashes))
    also_list = plan.get("also_out") or ()
    if also_list:
        from fitq.convert.multi_output import already_done_outputs

        work_raw = plan.get("work")
        st_p = Path(work_raw) / "state.json" if work_raw else None
        done_set = already_done_outputs(Path(work_raw)) if (is_resume and work_raw) else set()
        conv_phase_done = False
        if is_resume and st_p is not None and st_p.is_file():
            try:
                conv_phase_done = json.loads(st_p.read_text(encoding="utf-8")).get("phase") == "done"
            except (OSError, json.JSONDecodeError):
                conv_phase_done = False
        elif is_resume:
            conv_phase_done = True
        for idx, entry in enumerate(also_list):
            if (idx + 1) in done_set or conv_phase_done:
                continue
            a_path = Path(entry["out"])
            a_clashes = find_existing_checkpoint_files(a_path)
            if a_clashes and (not is_resume or (a_path / "fitq_manifest.json").is_file()):
                raise RuntimeError(format_checkpoint_overwrite_error(a_path, a_clashes))


def _resolve_compiler_path(is_hip: bool, cuda_home_path: str | None) -> str | None:
    name = "hipcc" if is_hip else "nvcc"
    if cuda_home_path:
        cand = Path(cuda_home_path) / "bin" / name
        if cand.is_file():
            return str(cand)
    return shutil.which(name)


def _probe_compiler_version(exe_path: str | None, flag: str = "--version") -> str | None:
    if not exe_path:
        return None
    key = (exe_path, flag)
    if key in _TOOL_VER_CACHE:
        return _TOOL_VER_CACHE[key]
    out_ver: str | None = None
    try:
        r = subprocess.run([exe_path, flag], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            lines = [ln.strip() for ln in (r.stdout or r.stderr or "").splitlines() if ln.strip()]
            for ln in lines:
                if "release " in ln.lower() or "version" in ln.lower():
                    out_ver = ln
                    break
            if out_ver is None and lines:
                out_ver = lines[0]
    except (OSError, subprocess.TimeoutExpired):
        out_ver = None
    _TOOL_VER_CACHE[key] = out_ver
    return out_ver


def _torch_cuda_include_paths() -> list[str]:
    try:
        from torch.utils import cpp_extension
    except Exception:
        return []
    try:
        return list(cpp_extension.include_paths(device_type="cuda"))
    except TypeError:
        try:
            return list(cpp_extension.include_paths(cuda=True))
        except Exception:
            return []
    except Exception:
        return []


def cuda_include_dirs(*, cuda_home_path: str | None = None, is_hip: bool | None = None) -> list[Path]:
    """Ordered, deduplicated existing include directories searched for CUDA/ROCm dev headers."""
    from fitq.convert.runtime import build as cuda_build

    hip = cuda_build.is_hip() if is_hip is None else bool(is_hip)
    if cuda_home_path is None:
        try:
            cuda_home_path = cuda_build.cuda_home()
        except RuntimeError:
            cuda_home_path = None

    cands: list[Path] = []
    if cuda_home_path:
        ch = Path(cuda_home_path)
        cands.append(ch / "include")
        targets = ch / "targets"
        if targets.is_dir():
            cands.extend(sorted(targets.glob("*/include")))
    for env_key in ("CPATH", "CPLUS_INCLUDE_PATH"):
        raw = os.environ.get(env_key, "")
        for part in raw.split(os.pathsep):
            if part.strip():
                cands.append(Path(part.strip()).expanduser())
    for p in _torch_cuda_include_paths():
        if p:
            cands.append(Path(p))
    if hip:
        try:
            for p in cuda_build.rocm_extra_includes():
                cands.append(Path(p))
        except RuntimeError:
            pass

    out: list[Path] = []
    seen: set[Path] = set()
    for d in cands:
        if d.is_dir():
            try:
                key = d.resolve()
            except OSError:
                key = d
            if key not in seen:
                seen.add(key)
                out.append(d)
    return out


def check_cuda_dev_headers(
    *,
    cuda_home_path: str | None = None,
    include_dirs: list[Path] | None = None,
    is_hip: bool | None = None,
) -> dict[str, str]:
    """Verify required CUDA/ROCm dev headers exist on disk (``< 5 ms``); raise actionable error if missing."""
    from fitq.convert.runtime import build as cuda_build

    hip = cuda_build.is_hip() if is_hip is None else bool(is_hip)
    required = ("hip/hip_runtime.h", *cuda_build.ROCM_NEED_HEADERS) if hip else CUDA_REQUIRED_HEADERS
    dirs = cuda_include_dirs(cuda_home_path=cuda_home_path, is_hip=hip) if include_dirs is None else list(include_dirs)

    found: dict[str, str] = {}
    missing: list[str] = []
    for hdr in required:
        hit = next((d / hdr for d in dirs if (d / hdr).is_file()), None)
        if hit is not None:
            found[hdr] = str(hit)
        else:
            missing.append(hdr)
    if missing:
        searched = ", ".join(str(d) for d in dirs) if dirs else "<none>"
        if hip:
            raise RuntimeError(
                f"missing ROCm development header(s): {', '.join(missing)} (searched: {searched}). "
                f"Install ROCm dev headers or set ROCM_HOME / FITQ_ROCM_INCLUDE / CPATH."
            )
        raise RuntimeError(
            f"missing CUDA development header(s): {', '.join(missing)} (searched: {searched}). "
            f"Install the matching CUDA dev packages (e.g. libcusparse-dev / cuda-toolkit / cuda-cudart-dev) "
            f"or set CUDA_HOME / CPATH / CPLUS_INCLUDE_PATH so JIT CUDA extensions can compile."
        )
    return found


def needed_cuda_extensions(plan: dict | None, arch: tuple[int, int]) -> list[str]:
    """Return the CUDA extension names required to execute ``plan`` on ``arch``."""
    from fitq.convert.runtime import build as cuda_build

    fmt = str((plan or {}).get("fitq_format") or "1.0")
    if fmt in ("2.0", "2.0-dev"):
        return ["fitq2_v16_fused", "fitq2_v8_fused", "fitq2_v4_fused"]
    return [*cuda_build.runtime_kernels(), *cuda_build.arch_kernels(arch)]


def extensions_cached(plan: dict | None, arch: tuple[int, int]) -> bool:
    """True when every required CUDA extension for ``(plan, arch)`` is already compiled and stamp-matched."""
    from fitq.convert.runtime import build as cuda_build

    names = needed_cuda_extensions(plan, arch)
    if not names:
        return True
    try:
        suffix = cuda_build.arch_suffix(arch)
    except RuntimeError:
        return False
    for name in names:
        try:
            bdir = cuda_build.build_dir(name, arch)
        except RuntimeError:
            return False
        mod = f"{name}_{suffix}" if suffix else name
        if not ((bdir / f"{mod}.so").is_file() and cuda_build._stamp_matches(bdir / cuda_build.STAMP)):
            return False
    return True


def run_nvcc_header_probe(nvcc_path: str, include_dirs: list[Path], *, timeout_s: float = 10.0) -> None:
    """Fast (~0.2 s) preprocessor-only ``nvcc -E`` check for ``cuda_runtime.h`` + ``cusparse.h``."""
    with tempfile.TemporaryDirectory(prefix="fitq_nvcc_probe_") as td:
        cu_file = Path(td) / "probe.cu"
        cu_file.write_text("#include <cuda_runtime.h>\n#include <cusparse.h>\n", encoding="utf-8")
        cmd = [nvcc_path, "-E", str(cu_file), "-o", os.devnull]
        for d in include_dirs:
            if d.is_dir():
                cmd.append(f"-I{d}")
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(
                f"CUDA header preflight probe failed while invoking {Path(nvcc_path).name}: {e}"
            ) from None
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "").strip()
            excerpt = "\n".join(err.splitlines()[:6]) if err else f"exit code {r.returncode}"
            raise RuntimeError(
                f"CUDA header preflight probe failed ({Path(nvcc_path).name} -E could not preprocess "
                f"cuda_runtime.h / cusparse.h):\n{excerpt}\n"
                f"Install the matching CUDA development headers (e.g. libcusparse-dev / cuda-toolkit) "
                f"or set CUDA_HOME / CPATH."
            )


def collect_toolchain_metadata(*, cuda_home_path: str | None = None) -> dict:
    """Collect portable toolchain versions (``nvcc``, ``cxx``, ``torch``, ``torch_cuda``, ``numpy``, ``python``)."""
    hip = False
    torch_ver: str | None = None
    torch_cuda: str | None = None
    torch_hip: str | None = None
    try:
        import torch as _torch

        torch_ver = str(_torch.__version__)
        torch_cuda = getattr(_torch.version, "cuda", None)
        torch_hip = getattr(_torch.version, "hip", None)
        hip = torch_hip is not None
    except ImportError:
        pass
    ch = cuda_home_path
    if ch is None:
        try:
            from fitq.convert.runtime import build as cuda_build

            hip = cuda_build.is_hip()
            ch = cuda_build.cuda_home()
        except Exception:
            ch = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or None
    comp_path = _resolve_compiler_path(hip, ch)
    comp_ver = _probe_compiler_version(comp_path) if comp_path else None
    cxx_path = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    cxx_ver = _probe_compiler_version(cxx_path) if cxx_path else None
    meta = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch": torch_ver,
        "torch_cuda": torch_cuda,
        "numpy": str(np.__version__),
        "nvcc": comp_ver or (Path(comp_path).name if comp_path else None),
        "cxx": cxx_ver or (Path(cxx_path).name if cxx_path else None),
    }
    if hip:
        meta["torch_hip"] = torch_hip
    return meta


def check_cuda_preflight(
    *,
    plan: dict | None = None,
    selected_arch: tuple[int, int] | None = None,
    run_nvcc_probe: bool = True,
) -> dict:
    """Validate CUDA/ROCm compiler + dev headers (+ fast ``nvcc -E`` probe on cold cache); return toolchain metadata."""
    from fitq.convert.runtime import build as cuda_build

    hip = cuda_build.is_hip()
    try:
        ch = cuda_build.cuda_home()
    except RuntimeError:
        ch = None

    comp_path = _resolve_compiler_path(hip, ch)
    if not comp_path:
        if hip:
            raise RuntimeError("ROCm compiler 'hipcc' not found (install ROCm or set ROCM_HOME)")
        raise RuntimeError(
            "CUDA compiler 'nvcc' not found (install the CUDA toolkit or set CUDA_HOME "
            "so FITQ CUDA trellis extensions can compile)"
        )

    inc_dirs = cuda_include_dirs(cuda_home_path=ch, is_hip=hip)
    check_cuda_dev_headers(cuda_home_path=ch, include_dirs=inc_dirs, is_hip=hip)

    cached = extensions_cached(plan, selected_arch) if selected_arch is not None else False
    if run_nvcc_probe and not hip and not cached and os.access(comp_path, os.X_OK):
        run_nvcc_header_probe(comp_path, inc_dirs)

    return collect_toolchain_metadata(cuda_home_path=ch)


THP_ENABLED_PATH = "/sys/kernel/mm/transparent_hugepage/enabled"
THP_DEFRAG_PATH = "/sys/kernel/mm/transparent_hugepage/defrag"

_THP_ENABLED_VALUES = frozenset({"", "1", "true", "yes", "on"})

# defrag modes whose reclaim path does synchronous (direct) compaction in the allocation fault
# path — the stall-capable ones. "defer" and "never" keep compaction out of the fault path;
# "defer+madvise" still direct-compacts MADV_HUGEPAGE-marked regions, which is exactly what
# numpy creates when the hugepage env is enabled.
_THP_DEFRAG_DIRECT = ("always", "madvise", "defer+madvise")


def _thp_mode(path: str) -> str | None:
    """Bracketed active-mode token from a THP sysfs file, or None when missing/unreadable/unparsable."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return None
    for tok in text.split():
        if tok.startswith("[") and tok.endswith("]"):
            return tok[1:-1]
    return None


def check_thp_advisory(
    *,
    enabled_path: str = THP_ENABLED_PATH,
    defrag_path: str = THP_DEFRAG_PATH,
    env: dict | None = None,
) -> list[str]:
    """Advisory (never raises) transparent-hugepage warnings for long conversions; empty where THP is not a hazard.

    Reads the host THP state (``/sys/kernel/mm/transparent_hugepage/enabled``; missing or unreadable — e.g.
    non-Linux or a container without the sysfs file — means no advice). Direct-compaction stalls are
    governed jointly by ``enabled`` and ``defrag``, so ``defrag`` gates the warnings:
      - ``[always]``: host-level THP policy. The ``NUMPY_MADVISE_HUGEPAGE=0`` mitigation cannot help under
        this policy; the fix is host-level (madvise/never). Warned only when ``defrag`` permits direct
        compaction (``always``/``madvise``/``defer+madvise``) or ``defrag`` is unreadable.
      - ``[madvise]`` with numpy hugepage MADV enabled (``NUMPY_MADVISE_HUGEPAGE`` unset or truthy): large
        numpy allocations fault huge pages and can stall on direct memory compaction; advise the env=0
        mitigation. Same ``defrag`` gate.
      - ``[never]``, a mitigated env value, an unrecognized env value, or a ``defrag`` of ``defer``/
        ``never``: silent (an advisory must not nag; deferred/absent direct compaction does not stall the
        faulting allocation).
    """
    src = os.environ if env is None else env
    mode = _thp_mode(enabled_path)
    if mode is None:
        return []
    defrag = _thp_mode(defrag_path)
    if defrag is not None and defrag not in _THP_DEFRAG_DIRECT:
        return []
    suffix = f" (defrag is '{defrag}')" if defrag is not None else ""
    if mode == "always":
        return [
            "transparent_hugepage is '[always]': hugepage faults can stall on direct memory compaction and "
            "NUMPY_MADVISE_HUGEPAGE=0 cannot help under this policy; consider 'madvise' or 'never' at the "
            "host level" + suffix
        ]
    if mode == "madvise":
        raw = str(src.get("NUMPY_MADVISE_HUGEPAGE", "")).strip().lower()
        if raw in _THP_ENABLED_VALUES:
            return [
                "transparent_hugepage is '[madvise]' with numpy hugepage MADV enabled: large numpy "
                "allocations can stall on direct memory compaction; set NUMPY_MADVISE_HUGEPAGE=0 to keep "
                "hugepages off numpy allocations" + suffix
            ]
    return []
