# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Subprocess orchestration, GPU probing, parallel shard merging, and streaming hash save utilities."""
from __future__ import annotations

import atexit
from enum import Enum
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal as _sig
import subprocess
import sys
import time
from typing import Any

_PKG_ROOT = Path(__file__).resolve().parents[3]
_ACTIVE_SHM_DIRS: set[Path] = set()


def _cleanup_active_shm_dirs() -> None:
    for p in list(_ACTIVE_SHM_DIRS):
        shutil.rmtree(p, ignore_errors=True)
        _ACTIVE_SHM_DIRS.discard(p)


atexit.register(_cleanup_active_shm_dirs)


class MergeMode(str, Enum):
    """Explicit merge strategy for multi-GPU sharded stages (hout / sensitivity)."""

    BATCH = "batch"
    FOLLOW_CONSUME = "follow_consume"
    SHARED_REDUCE = "shared_reduce"


def _on_rocm() -> bool:
    """True on a PyTorch build for AMD GPUs (does not initialize the GPU runtime)."""
    try:
        import torch
        return getattr(torch.version, "hip", None) is not None
    except Exception:
        return False


def visible_devices_var() -> str:
    """The variable that decides which GPUs a process sees. On ROCm, HIP lets a non-empty HIP_VISIBLE_DEVICES win
    over CUDA_VISIBLE_DEVICES, so it is the one to read when a wrapper has set it. (An empty HIP_VISIBLE_DEVICES,
    as used to hide the cards from CPU-only runs, falls back to CUDA_VISIBLE_DEVICES.)"""
    if _on_rocm() and os.environ.get("HIP_VISIBLE_DEVICES"):
        return "HIP_VISIBLE_DEVICES"
    return "CUDA_VISIBLE_DEVICES"


def gpu_env(gid) -> dict[str, str]:
    """Child environment that pins one GPU: CUDA_VISIBLE_DEVICES, and on ROCm HIP_VISIBLE_DEVICES too (a
    HIP_VISIBLE_DEVICES inherited from a wrapper would otherwise override the pin)."""
    g = str(gid)
    return {"CUDA_VISIBLE_DEVICES": g, **({"HIP_VISIBLE_DEVICES": g} if _on_rocm() else {})}


def detect_visible_gpus() -> list[str]:
    """Detect visible CUDA GPU IDs WITHOUT initializing CUDA in the parent process."""
    cvd = os.environ.get(visible_devices_var())
    if cvd is not None:
        raw = [tok.strip() for tok in cvd.split(",") if tok.strip()]
        return raw if raw else []
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0:
            found = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if found:
                return found
    except OSError:
        pass
    return []


def parse_gpus(spec: str | None, *, error_cls: type[Exception] = ValueError) -> list[str]:
    """Parse ``--gpus`` spec (``0,1,2,3`` or ``auto``) into a deduplicated list of physical/visible GPU IDs."""
    if spec is None:
        return []
    s = str(spec).strip()
    if not s:
        return []

    vvar = visible_devices_var()
    cvd = os.environ.get(vvar)
    if cvd is not None:
        visible = list(dict.fromkeys(t.strip() for t in cvd.split(",") if t.strip()))
        if not visible:
            raise error_cls(
                f"--gpus {spec!r}: {vvar} is empty (no GPUs allocated to this process)"
            )
        if s.lower() == "auto":
            return list(visible)
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if not parts:
            raise error_cls(f"--gpus {spec!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)")
        out: list[str] = []
        seen_logical: set[str] = set()
        seen_mapped: set[str] = set()
        for tok in parts:
            if not tok.isdigit():
                raise error_cls(f"--gpus {spec!r}: invalid GPU ID {tok!r} (expected non-negative integer)")
            if tok in seen_logical:
                raise error_cls(f"--gpus {spec!r}: duplicate GPU ID {tok!r}")
            idx = int(tok)
            if idx < 0 or idx >= len(visible):
                raise error_cls(
                    f"--gpus {spec!r}: logical GPU index {idx} is out of range for "
                    f"{vvar}={cvd!r} (valid logical indices: 0..{len(visible) - 1})"
                )
            mapped = visible[idx]
            if mapped in seen_mapped:
                raise error_cls(f"--gpus {spec!r}: duplicate mapped GPU {mapped!r}")
            seen_logical.add(tok)
            seen_mapped.add(mapped)
            out.append(mapped)
        return out

    if s.lower() == "auto":
        gpus = detect_visible_gpus()
        if not gpus:
            raise error_cls("--gpus auto: no CUDA GPUs detected (pass explicit GPU IDs like --gpus 0,1 or omit --gpus)")
        return gpus
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise error_cls(f"--gpus {spec!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)")
    out = []
    seen: set[str] = set()
    for tok in parts:
        if not tok.isdigit():
            raise error_cls(f"--gpus {spec!r}: invalid GPU ID {tok!r} (expected non-negative integer)")
        if tok in seen:
            raise error_cls(f"--gpus {spec!r}: duplicate GPU ID {tok!r}")
        seen.add(tok)
        out.append(tok)
    return out


_SMI_NA_TOKENS = frozenset({"", "[n/a]", "n/a", "[not supported]", "not supported", "none"})
_UNIFIED_GPU_NAME_RX = re.compile(r"\b(?:gb10|dgx\s*spark|orin|thor)\b", re.IGNORECASE)


def parse_nvidia_smi_mib(raw: str | None) -> float | None:
    """Parse a numeric MiB value from ``nvidia-smi`` CSV, returning ``None`` for ``[N/A]`` / ``N/A``."""
    s = str(raw or "").strip()
    if s.lower() in _SMI_NA_TOKENS:
        return None
    return float(s)


def is_unified_memory_gpu_name(name: str | None) -> bool:
    """True when a CUDA GPU name identifies a unified-memory SoC (e.g. NVIDIA GB10 / DGX Spark, Orin, Thor)."""
    return bool(name and _UNIFIED_GPU_NAME_RX.search(str(name)))


def _unified_cuda_free_bytes(idx_s: str, *, allow_torch_fallback: bool = True) -> int:
    """Resolve available memory on a unified-memory CUDA GPU from ``/proc/meminfo`` ``MemAvailable`` (with optional torch fallback)."""
    try:
        from fitq.convert.runner import available_host_ram_bytes

        avail = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        if avail is not None and int(avail) > 0:
            return int(avail)
    except Exception:
        pass
    if allow_torch_fallback and idx_s.isdigit():
        try:
            import torch

            if torch.cuda.is_available() and int(idx_s) < torch.cuda.device_count():
                return int(torch.cuda.get_device_properties(int(idx_s)).total_memory)
        except Exception:
            pass
    return 0


def query_gpu_total_vram_bytes(gpus: list[str] | tuple[str, ...]) -> list[int]:
    """Query per-GPU total VRAM bytes for physical GPU IDs/UUIDs via ``nvidia-smi`` without initializing CUDA.

    Handles unified-memory GPUs (e.g. NVIDIA GB10 / DGX Spark, Orin, Thor) where ``memory.total``
    is ``[N/A]`` or shared with host RAM by sizing from ``/proc/meminfo`` without touching ``torch.cuda``.
    """
    if not gpus:
        return []
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total,name,uuid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if r.returncode != 0:
        return []
    by_id: dict[str, int] = {}
    by_uuid: dict[str, int] = {}
    for ln in r.stdout.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 3:
            continue
        idx_s, tot_raw, gpu_name = parts[0], parts[1], parts[2]
        uuid_s = parts[3] if len(parts) > 3 else ""
        try:
            tot_mib = parse_nvidia_smi_mib(tot_raw)
        except ValueError:
            continue
        if tot_mib is None or is_unified_memory_gpu_name(gpu_name):
            tot_b = _unified_cuda_free_bytes(idx_s, allow_torch_fallback=False)
            if tot_b <= 0 and tot_mib is not None:
                tot_b = int(tot_mib) * (1 << 20)
        else:
            tot_b = int(tot_mib) * (1 << 20)
        if tot_b > 0:
            by_id[idx_s] = tot_b
            if uuid_s:
                u = uuid_s.lower()
                by_uuid[u] = tot_b
                if u.startswith("gpu-"):
                    by_uuid[u[4:]] = tot_b
    out: list[int] = []
    for gid in gpus:
        g = str(gid).strip()
        v = by_id.get(g)
        if v is None:
            gl = g.lower()
            v = by_uuid.get(gl) or (by_uuid.get(gl[4:]) if gl.startswith("gpu-") else None)
        if v is not None and v > 0:
            out.append(int(v))
    return out


def query_nvidia_smi_gpus() -> dict[str, tuple[int, tuple[int, int]]]:
    """Query physical GPU ``{index_str: (free_bytes, (cc_major, cc_minor))}`` via ``nvidia-smi`` without initializing CUDA.

    Accepts ``[N/A]`` / ``N/A`` memory fields reported on unified-memory GPUs (such as NVIDIA GB10 / DGX Spark)
    and sizes available memory from ``/proc/meminfo`` ``MemAvailable`` (or ``torch.cuda.get_device_properties`` fallback).
    """
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free,compute_cap,name", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode != 0:
            return {}
        out: dict[str, tuple[int, tuple[int, int]]] = {}
        for ln in r.stdout.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) < 3:
                continue
            idx_s = parts[0]
            gpu_name = parts[3] if len(parts) > 3 else ""
            try:
                free_mib = parse_nvidia_smi_mib(parts[1])
                cc_parts = parts[2].split(".")
                cc = (int(cc_parts[0]), int(cc_parts[1]) if len(cc_parts) > 1 else 0)
            except ValueError:
                continue
            if free_mib is None or is_unified_memory_gpu_name(gpu_name):
                free_bytes = _unified_cuda_free_bytes(idx_s)
                if free_bytes <= 0 and free_mib is not None:
                    free_bytes = int(free_mib) * (1 << 20)
            else:
                free_bytes = int(free_mib) * (1 << 20)
            out[idx_s] = (free_bytes, cc)
        return out
    except OSError:
        return {}


def compute_row_ranges(total_rows: int, n_shards: int) -> list[tuple[int, int]]:
    """Evenly partition ``total_rows`` into up to ``n_shards`` contiguous half-open ``[r0, r1)`` slices."""
    n = max(1, int(total_rows))
    k = max(1, min(int(n_shards), n))
    return [(i * n // k, (i + 1) * n // k) for i in range(k)]


def subprocess_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a clean child-process environment preserving repo PYTHONPATH and merging ``extra_env``."""
    env = dict(os.environ)
    env.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    if sys.platform.startswith("linux") and not _on_rocm():
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    pp = [str(_PKG_ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(_PKG_ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(pp)
    if extra_env:
        env.update(extra_env)
        if "CUDA_VISIBLE_DEVICES" in extra_env and (shutil.which("hipcc") is not None or Path("/opt/rocm").is_dir()):
            env["HIP_VISIBLE_DEVICES"] = str(extra_env["CUDA_VISIBLE_DEVICES"])
            env.pop("ROCR_VISIBLE_DEVICES", None)
    return env


def run_stage(modname: str, argv: list[str], *, extra_env: dict[str, str] | None = None) -> int:
    """Execute a pipeline stage module in a clean subprocess (forwards SIGINT/SIGTERM gracefully for crash-resume)."""
    cmd = [sys.executable, "-m", modname, *argv]
    proc = subprocess.Popen(cmd, env=subprocess_env(extra_env))
    try:
        return int(proc.wait())
    except BaseException as exc:
        if proc.poll() is None:
            sig = _sig.SIGINT if isinstance(exc, KeyboardInterrupt) else _sig.SIGTERM
            try:
                proc.send_signal(sig)
            except OSError:
                pass
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                terminate_procs([proc])
        raise


def spawn_stage(modname: str, argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.Popen:
    """Spawn a background child subprocess in its own process group for clean teardown of child worker pools."""
    cmd = [sys.executable, "-m", modname, *argv]
    kw = {"start_new_session": True} if os.name == "posix" else {}
    return subprocess.Popen(cmd, env=subprocess_env(extra_env), **kw)


def terminate_procs(procs: list[subprocess.Popen]) -> None:
    """Gracefully SIGTERM then SIGKILL child subprocesses (and their POSIX process groups)."""
    def _sig_proc(p: subprocess.Popen, sig: int) -> None:
        if os.name == "posix":
            try:
                os.killpg(p.pid, sig)
                return
            except OSError:
                pass
        try:
            if sig == _sig.SIGKILL:
                p.kill()
            else:
                p.terminate()
        except OSError:
            pass

    for p in procs:
        if p.poll() is None:
            _sig_proc(p, _sig.SIGTERM)
    for p in procs:
        if p.poll() is None:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _sig_proc(p, _sig.SIGKILL)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        elif os.name == "posix":
            _sig_proc(p, _sig.SIGKILL)


def free_disk_bytes(path: Path) -> int | None:
    """Return free bytes on the filesystem backing ``path`` (walking up to the nearest existing parent)."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return None


def is_safe_work_dir(
    work_dir: Path,
    out_dir: Path,
    protected_paths: list[Path | str] | None = None,
) -> bool:
    """Refuse to rmtree ``work_dir`` if ``out_dir`` or any input path equals or is nested inside ``work_dir`` (or root)."""
    try:
        w = work_dir.resolve()
        checks = [out_dir.resolve()]
        for p in (protected_paths or ()):
            if p is not None:
                checks.append(Path(p).resolve())
    except OSError:
        return False
    if w == w.parent:
        return False
    for target in checks:
        if w == target or w in target.parents:
            return False
    return True


def has_valid_hout_manifest(out_dir: Path | None) -> bool:
    """Return True iff ``out_dir/manifest.json`` exists on disk and parses as a JSON object."""
    if out_dir is None:
        return False
    man_p = out_dir / "manifest.json"
    if not man_p.is_file():
        return False
    try:
        data = json.loads(man_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict)


def _extract_flag_value(argv: list[str], flag: str, default: str | None = None) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return str(argv[i + 1])
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return default


def _rewrite_flag_value(argv: list[str], flag: str, new_val: str) -> list[str]:
    out: list[str] = []
    i = 0
    replaced = False
    while i < len(argv):
        tok = argv[i]
        if tok == flag and i + 1 < len(argv):
            out.extend([flag, str(new_val)])
            replaced = True
            i += 2
        elif tok.startswith(flag + "="):
            out.append(f"{flag}={new_val}")
            replaced = True
            i += 1
        else:
            out.append(tok)
            i += 1
    if not replaced:
        out.extend([flag, str(new_val)])
    return out


def select_shm_clean_cache_dir(
    requested_dir: Path | str,
    est_cache_bytes: int | None,
    *,
    shm_root: Path = Path("/dev/shm"),
    min_headroom_mult: float = 1.5,
    work_fallback_mult: float = 1.15,
    free_bytes_fn=None,
    avail_ram_fn=None,
) -> Path | None:
    """Return a unique ``/dev/shm/fitq-clean-<hash>`` path when ``shm_root`` fits safely, else ``None``.

    Selects ``shm_root`` when either:
    - ``shm_root`` has ``>= min_headroom_mult`` (default ``1.5x``) free space for ``est_cache_bytes``, OR
    - ``shm_root`` has strictly more free space than the work filesystem containing ``requested_dir`` and
      ``>= work_fallback_mult`` (default ``1.15x``) free space (avoiding dumping onto a smaller SSD),
    provided host/cgroup available RAM (when readable) stays ``>= work_fallback_mult * est_cache_bytes``.
    """
    if os.environ.get("FITQ_SENS_NO_SHM", "").strip().lower() in ("1", "true", "yes"):
        return None
    if est_cache_bytes is None or int(est_cache_bytes) <= 0:
        return None
    root = Path(shm_root)
    if not (root.is_dir() and os.access(root, os.W_OK)):
        return None
    _free = free_disk_bytes if free_bytes_fn is None else free_bytes_fn
    free_b = _free(root)
    if free_b is None:
        return None
    est_b = int(est_cache_bytes)
    shm_free = int(free_b)
    min_fallback_b = int(float(est_b) * float(work_fallback_mult))
    has_std_headroom = shm_free >= int(float(est_b) * float(min_headroom_mult))
    if not has_std_headroom:
        if shm_free < min_fallback_b:
            return None
        work_free = _free(Path(requested_dir))
        if work_free is None or shm_free <= int(work_free):
            return None
    if avail_ram_fn is not None:
        avail_ram = avail_ram_fn()
    else:
        try:
            from fitq.convert.runner import available_host_ram_bytes

            avail_ram = available_host_ram_bytes(fallback=None)
        except Exception:
            avail_ram = None
    if avail_ram is not None and int(avail_ram) < min_fallback_b:
        return None
    from fitq.convert.runtime.ux import make_fitq_shm_dir

    tag = hashlib.sha256(str(Path(requested_dir).resolve()).encode("utf-8")).hexdigest()[:16]
    return make_fitq_shm_dir("clean", tag, shm_root=root)


def _wait_parallel_procs(
    procs: list[tuple[str, subprocess.Popen]],
    *,
    stage_name: str,
    terminate_procs_fn,
) -> int:
    bad_rc = 0
    try:
        pending = list(procs)
        while pending:
            still: list[tuple[str, subprocess.Popen]] = []
            for lbl, proc in pending:
                poll_fn = getattr(proc, "poll", None)
                rc = int(proc.wait()) if poll_fn is None else poll_fn()
                if rc is None:
                    still.append((lbl, proc))
                    continue
                if rc != 0:
                    print(f"[fitq quantize] stage={stage_name} gpu={lbl} exited with code {rc}", file=sys.stderr)
                    bad_rc = bad_rc or int(rc)
                    terminate_procs_fn([p for _, p in procs if p is not proc])
                    return bad_rc
            if not still:
                break
            pending = still
            time.sleep(0.1)
        return bad_rc
    except BaseException:
        terminate_procs_fn([p for _, p in procs])
        raise


def run_parallel_shard_merge(
    stage: dict[str, Any], *, extra_env: dict[str, str] | None = None,
    keep_work: bool = False, error_cls: type[Exception] = ValueError,
    run_stage_fn=None, spawn_stage_fn=None, terminate_procs_fn=None,
    shm_root: Path = Path("/dev/shm"),
    deadline: float | None = None,
) -> int:
    """Run shard subprocesses in parallel (supporting sequential disk-bounded waves for ``hout``), then run merge.

    ``deadline`` (``time.time()`` value, from ``fitq quantize --max-hours``): each hout shard gets the time left as
    ``--max-minutes`` and pauses at its next checkpoint; no new wave starts with under a minute left. A paused shard
    (exit 3) lets the other shards of its wave reach their own pause, then the stage returns 3 (rerun to resume)."""
    _run = run_stage if run_stage_fn is None else run_stage_fn
    _spawn = spawn_stage if spawn_stage_fn is None else spawn_stage_fn
    _term = terminate_procs if terminate_procs_fn is None else terminate_procs_fn

    mg, mod = stage["multi_gpu"], stage["module"]
    raw_waves: list[list[dict]] = mg["waves"] if "waves" in mg else [mg["shards"]]
    waves: list[list[dict]] = [[dict(sh, argv=list(sh.get("argv") or [])) for sh in ws] for ws in raw_waves]
    is_hout = stage.get("name") == "hout"
    is_sens = stage.get("name") in ("sensitivity", "sensitivity_personal")

    merge_argv = list(mg.get("merge_argv") or [])
    merge_out_dir = (
        Path(merge_argv[merge_argv.index("--out") + 1])
        if ("--out" in merge_argv and merge_argv.index("--out") + 1 < len(merge_argv))
        else None
    )

    eff_clean_cache_dir: Path | None = Path(mg["clean_cache_dir"]) if mg.get("clean_cache_dir") else None
    shm_clean_dir: Path | None = None
    clean_argv_eff = list(mg.get("clean_argv") or [])

    fhout_shm_dir: Path | None = None
    if (
        is_sens
        and not keep_work
        and len(waves) == 1
        and len(waves[0]) > 1
        and "--emit-hout" in merge_argv
        and all(_extract_flag_value(sh.get("argv") or [], "--emit-hout") is not None for sh in waves[0])
    ):
        has_existing_disk_hout = any(
            (Path(eh) / "hout_shard_manifest.json").is_file()
            or (sh.get("out") and (Path(sh["out"]) / "chunk_ckpt.json").is_file())
            for sh in waves[0]
            if (eh := _extract_flag_value(sh.get("argv") or [], "--emit-hout")) is not None
        )
        if not has_existing_disk_hout:
            from fitq.budget.fisher_hout import _SHM_SHARD_STAGE_PREFIX, resolve_multigpu_hout_staging_root

            max_ram_raw = _extract_flag_value(waves[0][0].get("argv") or [], "--max-host-ram")
            max_ram_b = (
                int(str(max_ram_raw).strip())
                if (max_ram_raw is not None and str(max_ram_raw).strip().isdigit())
                else None
            )
            shm_base = resolve_multigpu_hout_staging_root(
                len(waves[0]), shm_root=shm_root, max_host_ram_bytes=max_ram_b,
            )
            if shm_base is not None:
                import uuid

                cand_dir = shm_base / f"{_SHM_SHARD_STAGE_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:8]}"
                try:
                    cand_dir.mkdir(parents=True, exist_ok=True)
                    fhout_shm_dir = cand_dir
                    _ACTIVE_SHM_DIRS.add(fhout_shm_dir)
                    for sh_idx, sh in enumerate(waves[0]):
                        sh["argv"] = _rewrite_flag_value(
                            sh["argv"], "--emit-hout", str(fhout_shm_dir / f"shard_{sh_idx}"),
                        )
                except OSError:
                    fhout_shm_dir = None

    from fitq.convert.runtime.ux import shm_signal_guard, write_shm_owner_meta
    if shm_clean_dir is not None:
        write_shm_owner_meta(shm_clean_dir, kind="clean")
    if fhout_shm_dir is not None:
        write_shm_owner_meta(fhout_shm_dir, kind="fhout")
    _guarded_shm = tuple(d for d in (shm_clean_dir, fhout_shm_dir) if d is not None)
    _shm_cm = shm_signal_guard(_guarded_shm)
    _shm_cm.__enter__()
    try:
        if mg.get("clean_argv") and eff_clean_cache_dir is not None and not (eff_clean_cache_dir / "clean_meta.json").is_file():
            clean_gpus = [str(g) for g in (mg.get("gpus") or ["0"])]
            lead_gpu = clean_gpus[0]
            print(f"[fitq quantize] stage={stage['name']} building shared clean cache on GPU {lead_gpu}", flush=True)
            rc_clean = _run(mod, clean_argv_eff, extra_env={**(extra_env or {}), **gpu_env(lead_gpu)})
            if rc_clean != 0:
                return rc_clean

        has_follow_state = bool(is_hout and merge_out_dir is not None and (merge_out_dir / "follow.json").is_file())
        has_legacy_shards = bool(
            is_hout and any(
                sh.get("out") and (
                    (Path(sh["out"]) / "manifest.json").is_file()
                    or (Path(sh["out"]) / "work" / "state.json").is_file()
                )
                for ws in waves for sh in ws
            )
        )
        sr_cfg = mg.get("shared_reduce") if isinstance(mg.get("shared_reduce"), dict) else None
        if (
            is_hout
            and sr_cfg is not None
            and sr_cfg.get("enabled")
            and len(waves) == 1
            and len(waves[0]) > 1
            and not keep_work
            and not has_follow_state
            and not has_legacy_shards
        ):
            from fitq.convert.hout_reduce import run_shared_reduce_orchestrator

            return int(
                run_shared_reduce_orchestrator(
                    stage,
                    extra_env=extra_env,
                    keep_work=keep_work,
                    deadline=deadline,
                    shm_root=shm_root,
                    spawn_stage_fn=spawn_stage_fn,
                    terminate_procs_fn=terminate_procs_fn,
                )
            )
        merge_mode = (
            MergeMode.FOLLOW_CONSUME
            if (has_follow_state or (is_hout and len(waves) == 1 and len(waves[0]) > 1 and not keep_work
                                     and "--merge" in merge_argv and all(sh.get("out") for sh in waves[0])))
            else MergeMode.BATCH
        )
        follow_proc: subprocess.Popen | None = None

        for w_idx, wave_shards in enumerate(waves):
            left_min = None if deadline is None else (deadline - time.time()) / 60.0
            if left_min is not None and left_min < 1.0:
                if follow_proc is not None:
                    _term([follow_proc])
                print(f"[fitq quantize] stage={stage['name']} time budget used up before wave {w_idx + 1}/{len(waves)}: "
                      "paused (exit 3)", file=sys.stderr)
                return 3
            if len(waves) > 1:
                print(f"[fitq quantize] stage={stage['name']} wave={w_idx + 1}/{len(waves)} shards={len(wave_shards)}", flush=True)
            procs: list[tuple[str, dict, subprocess.Popen]] = []
            try:
                for sh in wave_shards:
                    s_out = sh.get("out")
                    if is_hout and s_out and (man_p := Path(s_out) / "manifest.json").is_file():
                        try:
                            man = json.loads(man_p.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError) as e:
                            raise error_cls(f"hout shard {s_out}: unreadable manifest.json ({e})") from None
                        if not isinstance(man, dict):
                            raise error_cls(f"hout shard {s_out}: manifest.json must be a JSON object")
                        rr = sh.get("row_range")
                        if rr and ":" in str(rr):
                            try:
                                want_r0, want_r1 = (int(x) for x in str(rr).split(":", 1))
                                got_r0, got_rows = int(man.get("row0", 0)), int(man.get("rows", -1))
                            except (TypeError, ValueError) as e:
                                raise error_cls(f"hout shard {s_out}: malformed row0/rows in manifest.json ({e})") from None
                            if got_r0 != want_r0 or got_rows != (want_r1 - want_r0):
                                raise error_cls(
                                    f"hout shard {s_out}: existing manifest covers row0={got_r0} rows={got_rows} "
                                    f"but wave plan expects {want_r0}:{want_r1}; use a fresh --work directory"
                                )
                        continue
                    if not is_hout and s_out and sh.get("shard") and "/" in str(sh["shard"]):
                        si_s, sn_s = str(sh["shard"]).split("/", 1)
                        cand_names = (
                            (f"hybrid_shard_{si_s}_of_{sn_s}.json", f"shard_{si_s}_of_{sn_s}.json")
                            if "hybrid" in str(mod)
                            else (f"shard_{si_s}_of_{sn_s}.json", f"hybrid_shard_{si_s}_of_{sn_s}.json")
                        )
                        skip_shard = False
                        for cname in cand_names:
                            sf_p = Path(s_out) / cname
                            if not sf_p.is_file():
                                continue
                            try:
                                sdoc = json.loads(sf_p.read_text(encoding="utf-8"))
                                if (
                                    isinstance(sdoc, dict)
                                    and int(sdoc.get("shard", -1)) == int(si_s)
                                    and int(sdoc.get("num_shards", -1)) == int(sn_s)
                                    and bool(sdoc.get("schema") or sdoc.get("format"))
                                ):
                                    skip_shard = True
                                    break
                            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                                pass
                        if skip_shard:
                            sh_emit_h = _extract_flag_value(sh.get("argv") or [], "--emit-hout")
                            if sh_emit_h and not (Path(sh_emit_h) / "hout_shard_manifest.json").is_file():
                                skip_shard = False
                        if skip_shard:
                            continue
                    env_i = dict(extra_env or {})
                    gid = sh.get("gpu")
                    if gid is not None:
                        env_i.update(gpu_env(gid))
                    sh_argv = (_rewrite_flag_value(sh["argv"], "--max-minutes", f"{max(left_min, 0.01):.2f}")
                               if (is_hout and left_min is not None) else sh["argv"])
                    procs.append((str(gid) if gid is not None else "cpu/default", sh, _spawn(mod, sh_argv, extra_env=env_i or None)))
                if merge_mode == MergeMode.FOLLOW_CONSUME and procs:
                    follow_proc = _spawn(mod, [*merge_argv, "--follow", "--consume", "--poll-sec", "15", "--max-minutes", "0"], extra_env=extra_env)
                bad_rc, paused = 0, False
                pending = list(procs)
                while pending:
                    still: list[tuple[str, dict[str, Any], subprocess.Popen]] = []
                    for lbl, sh_i, proc in pending:
                        poll_fn = getattr(proc, "poll", None)
                        rc = proc.wait() if poll_fn is None else poll_fn()
                        if rc is None:
                            still.append((lbl, sh_i, proc))
                            continue
                        if rc == 3:   # paused at the time budget: the others pause at their own checkpoint, keep them
                            print(f"[fitq quantize] stage={stage['name']} gpu={lbl} paused (exit 3)", file=sys.stderr)
                            paused = True
                        elif rc != 0:
                            print(f"[fitq quantize] stage={stage['name']} gpu={lbl} exited with code {rc}", file=sys.stderr)
                            bad_rc = bad_rc or rc
                            _term([p for _, _, p in procs if p is not proc] + ([follow_proc] if follow_proc else []))
                            return bad_rc
                    if not still:
                        break
                    pending = still
                    time.sleep(0.1)
                if bad_rc != 0:
                    return bad_rc
                if paused:
                    if follow_proc is not None:
                        _term([follow_proc])
                    return 3
            except BaseException:
                _term([p for _, _, p in procs] + ([follow_proc] if follow_proc else []))
                raise
            if is_hout:
                for sh in wave_shards:
                    if (s_out := sh.get("out")) and (Path(s_out) / "work").is_dir() and (Path(s_out) / "manifest.json").is_file():
                        shutil.rmtree(Path(s_out) / "work", ignore_errors=True)

        if follow_proc is not None:
            try:
                merge_rc = int(follow_proc.wait())
            except BaseException:
                _term([follow_proc])
                raise
        elif merge_mode == MergeMode.FOLLOW_CONSUME:
            merge_rc = _run(mod, [*merge_argv, "--follow", "--consume", "--poll-sec", "5", "--max-minutes", "0"], extra_env=extra_env)
        else:
            eff_merge_argv = list(merge_argv)
            if is_hout and not keep_work and "--merge" in eff_merge_argv and "--prune-shards" not in eff_merge_argv:
                eff_merge_argv.append("--prune-shards")
            elif is_sens and not keep_work and "--emit-hout" in eff_merge_argv and "--prune-hout-shards" not in eff_merge_argv:
                eff_merge_argv.append("--prune-hout-shards")
            merge_rc = _run(mod, eff_merge_argv, extra_env=extra_env)

        if merge_rc == 0 and is_hout and has_valid_hout_manifest(merge_out_dir):
            assert merge_out_dir is not None
            merged_res, removed = merge_out_dir.resolve(), 0
            for wave_shards in waves:
                for sh in wave_shards:
                    if not sh.get("out") or not (s_path := Path(sh["out"])).is_dir():
                        continue
                    s_res = s_path.resolve()
                    if s_res != merged_res and s_res not in merged_res.parents:
                        shutil.rmtree(s_path, ignore_errors=True)
                        removed += 1
            if removed:
                print(f"[fitq quantize] cleaned up {removed} merged hout shard dir(s) after verifying {merge_out_dir / 'manifest.json'}", flush=True)
        if merge_rc == 0 and is_sens and merge_out_dir is not None:
            sens_p = merge_out_dir / "sensitivity.json"
            sens_ok = False
            if sens_p.is_file():
                try:
                    sens_doc = json.loads(sens_p.read_text(encoding="utf-8"))
                    sens_ok = isinstance(sens_doc, dict) and bool(sens_doc.get("units"))
                except (OSError, json.JSONDecodeError):
                    sens_ok = False
            merge_emit_h = _extract_flag_value(merge_argv, "--emit-hout")
            hout_emit_ok = (merge_emit_h is None) or has_valid_hout_manifest(Path(merge_emit_h))
            if sens_ok and hout_emit_ok:
                merged_res, removed = merge_out_dir.resolve(), 0
                to_clean: list[Path] = []
                if eff_clean_cache_dir is not None:
                    to_clean.append(eff_clean_cache_dir)
                if mg.get("clean_cache_dir") and Path(mg["clean_cache_dir"]) != eff_clean_cache_dir:
                    to_clean.append(Path(mg["clean_cache_dir"]))
                for wave_shards in waves:
                    for sh in wave_shards:
                        if sh.get("out"):
                            to_clean.append(Path(sh["out"]))
                for c_path in to_clean:
                    if not c_path.is_dir():
                        continue
                    c_res = c_path.resolve()
                    if c_res != merged_res and c_res not in merged_res.parents:
                        shutil.rmtree(c_path, ignore_errors=True)
                        removed += 1
                if removed:
                    print(f"[fitq quantize] cleaned up {removed} sensitivity transient dir(s) after verifying {sens_p}", flush=True)
        return merge_rc
    finally:
        if is_sens or is_hout:
            try:
                from fitq.convert.shared_experts import cleanup_shared_experts_dirs

                shx_dirs = [Path(sh["out"]).parent for ws in waves for sh in ws if sh.get("out")]
                if merge_out_dir is not None:
                    shx_dirs.append(merge_out_dir)
                cleanup_shared_experts_dirs(shx_dirs)
            except Exception:
                pass
        _shm_cm.__exit__(None, None, None)
        if shm_clean_dir is not None:
            shutil.rmtree(shm_clean_dir, ignore_errors=True)
            _ACTIVE_SHM_DIRS.discard(shm_clean_dir)
        if fhout_shm_dir is not None:
            shutil.rmtree(fhout_shm_dir, ignore_errors=True)
            _ACTIVE_SHM_DIRS.discard(fhout_shm_dir)


_IO_CHUNK_BYTES = 256 * 1024
_ENOMEM_MAX_RETRIES = 40
_ENOMEM_BACKOFF_STEP_S = 0.05
_ENOMEM_BACKOFF_MAX_S = 2.0


def _fadvise_dontneed_fh(fh: Any, *, sync: bool = False) -> None:
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED") and hasattr(fh, "fileno")):
        return
    try:
        fd = fh.fileno()
        if sync:
            if hasattr(os, "fdatasync"):
                os.fdatasync(fd)
            else:
                os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except (OSError, AttributeError, io.UnsupportedOperation):
        pass


def _tell_or_none(fh: Any) -> int | None:
    if not hasattr(fh, "tell"):
        return None
    try:
        return int(fh.tell())
    except (io.UnsupportedOperation, AttributeError):
        return None
    except OSError as e:
        if e.errno in (errno.ESPIPE, errno.EINVAL):
            return None
        raise


def _flush_fh_with_retry(fh: Any, *, retries: int = 0) -> int:
    if not hasattr(fh, "flush"):
        return retries
    while True:
        try:
            fh.flush()
            return retries
        except OSError as e:
            if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                retries += 1
                _fadvise_dontneed_fh(fh, sync=True)
                time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                continue
            raise


def _retry_prepare_fh(fh: Any, pos: int | None, *, flush: bool = False, retries: int = 0) -> int:
    if flush:
        retries = _flush_fh_with_retry(fh, retries=retries)
    _fadvise_dontneed_fh(fh, sync=flush)
    if pos is not None:
        if not hasattr(fh, "seek"):
            raise OSError(errno.ESPIPE, "cannot restore stream position after ENOMEM")
        fh.seek(pos)
    return retries


def _sha256_stream(fh: Any) -> str:
    """Compute SHA-256 hex digest of an open binary stream in <=256 KiB chunks with transient ENOMEM retry."""
    h = hashlib.sha256()
    buf = bytearray(_IO_CHUNK_BYTES)
    mv = memoryview(buf)
    base_pos = _tell_or_none(fh)
    total = 0
    retries = 0
    while True:
        try:
            n = fh.readinto(buf)
        except OSError as e:
            if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                retries += 1
                pos = None if base_pos is None else base_pos + total
                retries = _retry_prepare_fh(fh, pos, flush=False, retries=retries)
                time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                continue
            raise
        if not n:
            break
        total += int(n)
        retries = 0
        h.update(mv[:n])
    return h.hexdigest()


class _ChunkedFileProxy:
    """Bounds per-write syscall size to <=256 KiB with transient ENOMEM retry on write and flush.

    Avoids single-syscall allocation failures on bounded-buffer filesystems (such as WSL 9P,
    VirtIO-FS, or network mounts).
    """

    def __init__(self, fh: Any, chunk_bytes: int = _IO_CHUNK_BYTES) -> None:
        self._fh = fh
        self._chunk = max(1, min(int(chunk_bytes), _IO_CHUNK_BYTES))

    def write(self, data: Any) -> int:
        mv = memoryview(data).cast("B")
        base_pos = _tell_or_none(self._fh)
        total = 0
        n = len(mv)
        retries = 0
        while total < n:
            end = min(n, total + self._chunk)
            try:
                got = self._fh.write(mv[total:end])
                if not got:
                    raise OSError(errno.EIO, "short write")
                total += int(got)
                retries = 0
            except OSError as e:
                if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                    retries += 1
                    pos = None if base_pos is None else base_pos + total
                    retries = _retry_prepare_fh(self._fh, pos, flush=True, retries=retries)
                    time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                    continue
                raise
        return total

    def flush(self) -> None:
        _flush_fh_with_retry(self._fh)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self.flush()
        return int(self._fh.seek(offset, whence))

    def close(self) -> None:
        if not getattr(self._fh, "closed", False):
            self.flush()
        if hasattr(self._fh, "close"):
            self._fh.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fh, name)


class _ChunkedFileReader:
    """Seekable streaming reader bounding per-read syscalls to <=256 KiB with transient ENOMEM retry.

    Keeps ``torch.load`` streaming directly from disk without copying the entire file into RAM.
    Deliberately does not expose ``fileno()`` so readers cannot bypass bounded chunked reads.
    """

    def __init__(self, fh: Any, chunk_bytes: int = _IO_CHUNK_BYTES) -> None:
        self._fh = fh
        self._chunk = max(1, min(int(chunk_bytes), _IO_CHUNK_BYTES))

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return hasattr(self._fh, "seek") and (
            not hasattr(self._fh, "seekable") or bool(self._fh.seekable())
        )

    def tell(self) -> int:
        return int(self._fh.tell())

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        return int(self._fh.seek(offset, whence))

    def readinto(self, buf: Any) -> int:
        mv = memoryview(buf).cast("B")
        n = len(mv)
        if n == 0:
            return 0
        base_pos = _tell_or_none(self._fh)
        has_readinto = hasattr(self._fh, "readinto")
        total = 0
        retries = 0
        while total < n:
            end = min(n, total + self._chunk)
            try:
                if has_readinto:
                    got = self._fh.readinto(mv[total:end])
                else:
                    chunk = self._fh.read(end - total)
                    got = len(chunk)
                    if got > 0:
                        mv[total : total + got] = chunk
                if not got:
                    break
                total += int(got)
                retries = 0
            except OSError as e:
                if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                    retries += 1
                    pos = None if base_pos is None else base_pos + total
                    retries = _retry_prepare_fh(self._fh, pos, flush=False, retries=retries)
                    time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                    continue
                raise
        return total

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunks: list[bytes] = []
            scratch = bytearray(self._chunk)
            mv = memoryview(scratch)
            while True:
                got = self.readinto(mv)
                if not got:
                    break
                chunks.append(bytes(mv[:got]))
            return b"".join(chunks)
        if size == 0:
            return b""
        buf = bytearray(size)
        got = self.readinto(buf)
        if got == size:
            return bytes(buf)
        return bytes(memoryview(buf)[:got])

    def readline(self, size: int = -1) -> bytes:
        return self._fh.readline() if size is None or size < 0 else self._fh.readline(size)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        if hasattr(self._fh, "close"):
            self._fh.close()

    @property
    def closed(self) -> bool:
        return bool(getattr(self._fh, "closed", False))

    def __enter__(self) -> "_ChunkedFileReader":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


def atomic_hash_torch_save(
    obj: Any,
    dst_path: Path,
    *,
    tmp_path: Path | None = None,
    fsync: bool = False,
) -> str:
    """Save ``obj`` via ``torch.save`` with bounded <=256 KiB writes, hash via bounded reads, and atomically replace ``dst_path``."""
    import threading
    import torch

    dst = Path(dst_path)
    tmp = (
        Path(tmp_path)
        if tmp_path is not None
        else dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    )
    try:
        with open(tmp, "w+b") as fh:
            proxy = _ChunkedFileProxy(fh)
            torch.save(obj, proxy)
            proxy.flush()
            fh.seek(0)
            digest = _sha256_stream(fh)
            if fsync:
                os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return digest
