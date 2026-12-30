# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CUDA extensions of the converter: one loader for every kernel source, no fallbacks.

Each extension is built from its source file in this package for the architecture of the device it runs on: sm_80
(CMP 170HX = GA100, A100) into `<package>/torch_ext/<name>-<sha12>-<recipe>/`, sm_90 (H100 / H200) into
`<package>/torch_ext/<name>-<sha12>-<recipe>-sm90/` (module `<name>_sm90`), and sm_100 (B200) into
`<package>/torch_ext/<name>-<sha12>-<recipe>-sm100/` (module `<name>_sm100`), where sha12 is the sha256 of the source (an
edited kernel can never be picked up under an old build: kernel-review 11) and recipe the sha256 of the build flags (a
changed flag set rebuilds too: `recipe()`). Same sources and flags for all; the kernels size their shared-memory
layouts from the device's opt-in limit at run time (163 KB on GA100, 227 KB on H100 / B200), with the same stored states by
design. A failed build or an unsupported device architecture is a hard error. Prebuild on the CPU before any
GPU job:
  CUDA_VISIBLE_DEVICES= python -m fitq.convert.runtime.build                 # sm_80 (the default without a visible card)
  CUDA_VISIBLE_DEVICES= python -m fitq.convert.runtime.build --arch sm_90    # or sm_100 / all

Neutral compiled-in paths: the host compiler maps
$HOME, the base Python, the venv, torch, the CUDA home and this package to /home, /python, /venv, /torch, /cuda and
/fitq (`-ffile-prefix-map`, also for nvcc's host-side and device-side preprocessing through -Xcompiler: every
__FILE__, e.g. torch's TORCH_CHECK messages). No -lineinfo: nvcc's device line info (PTX .file lines, the cubin's line
table and working directory, the fat binary's identifier) holds absolute paths and no nvcc / cicc flag maps them; it
does not change generated SASS.

Prebuilt extensions load without a compiler: a build writes `BUILT.json` (torch / CUDA / Python versions) beside its
.so; a later load whose directory holds that .so and a matching BUILT.json imports it directly. The directory name
already fixes the source sha256 and the path-neutral flag recipe, so a prebuilt extension copied to another machine with
the same environment loads as is without triggering torch's JIT ninja rebuild.

The sha256 of every kernel source is part of the file signature (`sources()`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fitq._lazy import lazy_torch

if TYPE_CHECKING:
    import torch
else:
    torch: Any = lazy_torch()

HERE = Path(__file__).resolve().parents[1]
# Well-known compute capabilities -> build suffix ("": sm_80 original names); sm_70 and any major >= 8 are accepted dynamically.
# Keep sm_70 out of ARCHS so `--arch all` stays compatible with CUDA 13+ toolkits that dropped Volta.
ARCHS = {
    (8, 0): "",
    (8, 6): "sm86",
    (8, 9): "sm89",
    (9, 0): "sm90",
    (10, 0): "sm100",
    (12, 0): "sm120",
}
ARCH_NAMES = {f"sm_{maj}{min_}": (maj, min_) for maj, min_ in ARCHS}
_SM_RE = re.compile(r"^sm_(\d+)(\d)$")
KERNELS = {   # name -> source (relative to the package), extra flags
    "fitq2_enc": ("enc/fitq2_viterbi.cu", []),
    "fitq2_v16_fused": ("enc/fitq2_v16_fused.cu", []),
    "fitq2_v8_fused": ("enc/fitq2_v8_fused.cu", []),
    "fitq2_v4_fused": ("enc/fitq2_v4_fused.cu", []),
    "fitq2_fast_cuda": ("enc/fitq2_fast_cuda.cu", []),
}
# Shared CUDA/HIP headers included by kernel sources; hashed into build cache keys and sources().
EXTRA_DEPS: dict[str, tuple[str, ...]] = {
    "fitq2_enc": ("enc/fitq2_common.cuh",),
    "fitq2_v16_fused": ("enc/fitq2_common.cuh", "enc/fitq2_v16_sm12x.cuh"),
    "fitq2_v8_fused": ("enc/fitq2_common.cuh", "enc/fitq2_v8_sm12x.cuh"),
    "fitq2_v4_fused": ("enc/fitq2_common.cuh",),
    "fitq2_fast_cuda": ("enc/fitq2_common.cuh",),
}
# Kernels with their own search kernels for sm_120 / sm_121, selected by -DFITQ2_SM12X (`flags`).
SM12X_KERNELS: frozenset[str] = frozenset({"fitq2_v16_fused", "fitq2_v8_fused"})
# NVIDIA-only kernels (not ported to AMD ROCm / HIP).
# All 4 core FITQ 2.0 compact fused kernels use <= 48 KiB SMEM and are HIP-clean.
CUDA_ONLY_KERNELS: frozenset[str] = frozenset({
    "fitq2_fast_cuda",
})
# Kernels scoped by compute capability (currently none; kept empty for API compatibility).
ARCH_KERNELS: dict = {}
_LOADED: dict = {}
_LOAD_LOCK = threading.Lock()
_KEY_LOCKS: dict[tuple[str, tuple], threading.Lock] = {}
STAMP = "BUILT.json"
NVCC = ["-O3"]   # every kernel: + -arch=sm_XX, the prefix map (host compiler), its own flags
# compiled-in path roots -> neutral prefixes (prefix_map())
MAP = (("home", "/home"), ("python", "/python"), ("venv", "/venv"), ("torch", "/torch"), ("cuda", "/cuda"),
       ("package", "/fitq"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kernel_entry(name: str) -> tuple:
    """(source, extra flags) of kernel `name` (KERNELS or ARCH_KERNELS)."""
    if name in KERNELS:
        return KERNELS[name]
    return ARCH_KERNELS[name][:2]


def runtime_kernels() -> list[str]:
    """Names of KERNELS supported on the active backend (filters CUDA-only kernels on HIP)."""
    if is_hip():
        return [n for n in KERNELS if n not in CUDA_ONLY_KERNELS]
    return list(KERNELS)


def arch_kernels(arch: tuple) -> list:
    """Names of the ARCH_KERNELS built for compute capability `arch`."""
    if is_hip():
        return []
    t = tuple(arch)
    return [n for n, (_, _, archs) in ARCH_KERNELS.items() if t in archs]


def kernel_sha(name: str) -> str:
    """Combined sha256 of kernel `name`'s primary source and all declared header dependencies."""
    src = kernel_entry(name)[0]
    deps = EXTRA_DEPS.get(name, ())
    if not deps:
        return sha(HERE / src)
    h = hashlib.sha256()
    for rel in (src, *deps):
        data = (HERE / rel).read_bytes()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\0")
        h.update(data)
    return h.hexdigest()


def sources() -> dict:
    """{kernel name: sha256 of its source + header deps} (recorded in every output): every kernel of KERNELS,
    plus the visible card's ARCH_KERNELS (if any)."""
    out = {n: kernel_sha(n) for n in KERNELS}
    if torch.cuda.is_available():
        out.update({n: kernel_sha(n) for n in arch_kernels(device_arch())})
    return out


def is_supported_arch(arch: tuple[int, int]) -> bool:
    """Return True for Volta (sm_70) and any Ampere or newer CUDA compute capability (major >= 8)."""
    return (
        isinstance(arch, tuple)
        and len(arch) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in arch)
        and (arch == (7, 0) or (arch[0] >= 8 and 0 <= arch[1] <= 9))
    )


def is_hip() -> bool:
    """True when running on AMD ROCm / HIP PyTorch."""
    return bool(getattr(torch.version, "hip", None))


def check_hip_wave32() -> None:
    """Refuse AMD CDNA Wave64 (warpSize != 32) GPUs loudly before building or launching Wave32 HIP encoders."""
    if is_hip() and torch.cuda.is_available():
        dev = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev)
        ws = getattr(props, "warp_size", None)
        if ws is not None and int(ws) != 32:
            gcn = str(getattr(props, "gcnArchName", "") or "").split(":")[0].strip() or "unknown"
            raise RuntimeError(
                f"FITQ ROCm/HIP encoders require Wave32 (warpSize == 32, RDNA gfx10xx/gfx11xx/gfx12xx), "
                f"but device {dev} ({gcn}) reports warp_size={ws} (CDNA Wave64 GPUs are not supported)"
            )


def rocm_arch() -> str:
    """Return the visible AMD GCN/RDNA target arch (e.g. 'gfx1201')."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        gcn = str(getattr(props, "gcnArchName", "") or "").split(":")[0].strip()
        if gcn:
            return gcn
    return os.environ.get("FITQ_ROCM_ARCH", "gfx1201").split(":")[0].strip()


def arch_suffix(arch: tuple[int, int]) -> str:
    """Build directory / module suffix for compute capability ``arch`` (sm_80 keeps '' for backwards compatibility)."""
    if is_hip():
        return rocm_arch()
    arch = tuple(arch)
    if not is_supported_arch(arch):
        raise RuntimeError(
            f"unsupported CUDA compute capability {arch}: FITQ kernels require Volta (sm_70) or Ampere+ (sm_80+)"
        )
    return ARCHS.get(arch, f"sm{arch[0]}{arch[1]}")


def parse_arch(spec: str) -> tuple[int, int]:
    """Parse an arch string like 'sm_70', 'sm_86', 'sm_89', 'sm_120' into (major, minor)."""
    if spec in ARCH_NAMES:
        return ARCH_NAMES[spec]
    m = _SM_RE.fullmatch(spec)
    if not m:
        raise ValueError(f"invalid architecture {spec!r}: expected sm_<major><minor> (e.g. sm_70, sm_80, sm_86, sm_89, sm_90, sm_120)")
    arch = (int(m.group(1)), int(m.group(2)))
    if not is_supported_arch(arch):
        raise ValueError(f"unsupported architecture {spec!r}: FITQ requires sm_70 or sm_80+")
    return arch


def device_arch() -> tuple:
    """The visible card's compute capability (sm_80 without one: CPU prebuild default); unsupported caps are refused."""
    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else (8, 0)
    if not is_supported_arch(cc):
        raise RuntimeError(
            f"device capability {cc}: FITQ converter kernels require Volta (sm_70) or Ampere+ (sm_80+)"
        )
    return cc


def cuda_home() -> str:
    """Resolve CUDA (or ROCm when running on HIP) toolkit root portably."""
    if is_hip():
        for env_key in ("ROCM_HOME", "ROCM_PATH"):
            v = os.environ.get(env_key)
            if v and Path(v).is_dir():
                return v
        try:
            from torch.utils import cpp_extension
            rh = getattr(cpp_extension, "ROCM_HOME", None)
            if rh and Path(rh).is_dir():
                os.environ["ROCM_HOME"] = str(rh)
                return str(rh)
        except Exception:
            pass
        hipcc = shutil.which("hipcc")
        if hipcc:
            cand = Path(hipcc).resolve().parent.parent
            if cand.is_dir():
                os.environ["ROCM_HOME"] = str(cand)
                return str(cand)
        default_rocm = Path("/opt/rocm")
        if default_rocm.is_dir():
            os.environ["ROCM_HOME"] = str(default_rocm)
            return str(default_rocm)
        raise RuntimeError("ROCm toolkit not found: set ROCM_HOME or ensure hipcc is on PATH")
    env_home = os.environ.get("CUDA_HOME")
    if env_home:
        return env_home
    try:
        from torch.utils import cpp_extension
        torch_home = getattr(cpp_extension, "CUDA_HOME", None)
        if torch_home and Path(torch_home).is_dir():
            os.environ["CUDA_HOME"] = str(torch_home)
            return str(torch_home)
    except Exception:
        pass
    nvcc = shutil.which("nvcc")
    if nvcc:
        cand = Path(nvcc).resolve().parent.parent
        if cand.is_dir():
            os.environ["CUDA_HOME"] = str(cand)
            return str(cand)
    default_cuda = Path("/usr/local/cuda")
    if default_cuda.is_dir():
        os.environ["CUDA_HOME"] = str(default_cuda)
        return str(default_cuda)
    raise RuntimeError(
        "CUDA toolkit not found: set CUDA_HOME, ensure nvcc is on PATH, or install CUDA under /usr/local/cuda"
    )


# Headers torch's HIP extensions need, relative to a ROCm include root; a partial distro ROCm install
# (e.g. /opt/rocm without rocThrust / hipSOLVER) may lack some, supplied via $FITQ_ROCM_INCLUDE.
ROCM_NEED_HEADERS = ("thrust/complex.h", "hipsparse/hipsparse.h", "rocsolver/rocsolver.h", "rocrand/rocrand.h")


def rocm_extra_includes() -> list[str]:
    """Extra include dirs for ROCm builds when the system ROCm tree omits optional headers.

    Set ``$FITQ_ROCM_INCLUDE`` (``os.pathsep``-separated include roots); ``~/.cache/fitq/rocm-ext/opt/rocm/include``
    is also checked as a fallback. Passed via ``$CPATH`` rather than ``extra_include_paths`` because torch's
    hipify step rewrites headers in ``extra_include_paths`` in place."""
    rh = Path(cuda_home()) / "include"
    missing = [h for h in ROCM_NEED_HEADERS if not (rh / h).is_file()]
    if not missing:
        return []
    env_roots = os.environ.get("FITQ_ROCM_INCLUDE", "")
    if env_roots.strip():
        roots = [Path(p).expanduser() for p in env_roots.split(os.pathsep) if p.strip()]
    else:
        roots = [Path.home() / ".cache" / "fitq" / "rocm-ext" / "opt" / "rocm" / "include"]
    out: list[str] = []
    for h in missing:
        for r in roots:
            if (r / h).is_file() and str(r) not in out:
                out.append(str(r))
    return out


def prefix_map() -> list:
    """[(path prefix of this machine, neutral prefix)] for MAP's roots, each also by its real path, shortest first:
    gcc applies the LAST matching -ffile-prefix-map, so a path inside the package becomes /fitq/convert/..., not the home prefix."""
    roots = {"home": os.path.expanduser("~"), "python": sys.base_prefix, "venv": sys.prefix,
             "torch": str(Path(torch.__file__).parent), "cuda": cuda_home(), "package": str(HERE)}
    out = {}
    for key, new in MAP:
        for p in (roots[key], os.path.realpath(roots[key])):
            p = p.rstrip("/")
            if p and p not in out:   # "/" is never mapped
                out[p] = new
    return sorted(out.items(), key=lambda kv: len(kv[0]))


def flags(name: str, arch: tuple, pmap: list) -> tuple:
    """(host C++ flags, nvcc/hipcc flags) of kernel `name` for `arch` with the prefix map `pmap`."""
    host = [f"-ffile-prefix-map={old}={new}" for old, new in pmap]
    if is_hip():
        return host, [*NVCC, f"--offload-arch={rocm_arch()}", "-DOCML_BASIC_ROUNDED_OPERATIONS", *host, *kernel_entry(name)[1]]
    sm12x = ["-DFITQ2_SM12X"] if name in SM12X_KERNELS and tuple(arch) in ((12, 0), (12, 1)) else []
    return host, [*NVCC, f"-arch=sm_{arch[0]}{arch[1]}", *sm12x, *(x for h in host for x in ("-Xcompiler", h)),
                  *kernel_entry(name)[1]]


def recipe(name: str, arch: tuple) -> str:
    """12 hex of the sha256 of `name`'s build flags with every mapped root written as its neutral prefix: the same on
    every machine, new whenever a flag changes (an old build is never reused under other flags)."""
    pmap = [(new, new) for _, new in MAP]
    return hashlib.sha256(json.dumps(flags(name, arch, pmap)).encode()).hexdigest()[:12]


def cache_root() -> Path:
    """Writable cache root for JIT-compiled CUDA extensions (never attempts to write into read-only site-packages).

    Precedence:
      1. ``$FITQ_BUILD_DIR``
      2. ``$FITQ_CACHE_DIR/torch_ext``
      3. ``$TORCH_EXTENSIONS_DIR/fitq``
      4. ``~/.cache/fitq/torch_ext``
    """
    if os.environ.get("FITQ_BUILD_DIR"):
        return Path(os.environ["FITQ_BUILD_DIR"]).expanduser()
    if os.environ.get("FITQ_CACHE_DIR"):
        return Path(os.environ["FITQ_CACHE_DIR"]).expanduser() / "torch_ext"
    if os.environ.get("TORCH_EXTENSIONS_DIR"):
        return Path(os.environ["TORCH_EXTENSIONS_DIR"]).expanduser() / "fitq"
    return Path.home() / ".cache" / "fitq" / "torch_ext"


def _stamp_matches(path: Path) -> bool:
    """True when ``BUILT.json`` exists, is valid JSON, and equals ``stamp()`` (never raises on corrupt/unreadable file)."""
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")) == stamp()
    except (OSError, json.JSONDecodeError, ValueError):
        return False


def build_dir(name: str, arch: tuple = (8, 0)) -> Path:
    """The build directory of kernel `name` for `arch`: <cache_root>/<name>-<sha12>-<recipe>[-<suffix>].

    If a matching prebuilt extension already exists inside the package tree (``HERE / 'torch_ext'``),
    returns that prebuilt directory so deployed lab copies reuse prebuilt ``.so`` files without recompiling
    (falls back to writable ``cache_root()`` when the prebuilt stamp does not match).
    """
    arch = tuple(arch)
    suffix = arch_suffix(arch)
    leaf = f"{name}-{kernel_sha(name)[:12]}-{recipe(name, arch)}" + (f"-{suffix}" if suffix else "")
    prebuilt = HERE / "torch_ext" / leaf
    mod = f"{name}_{suffix}" if suffix else name
    if (prebuilt / f"{mod}.so").is_file() and _stamp_matches(prebuilt / STAMP):
        return prebuilt
    return cache_root() / leaf


def stamp() -> dict:
    """What a built .so depends on beyond its directory name (source sha + flag recipe): the torch / CUDA / Python
    it was built against."""
    out = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": list(sys.version_info[:2])}
    if is_hip():
        out["hip"] = torch.version.hip
    return out


def cuda_fast_ops(device: torch.device):
    """Load the FITQ 2.0 NVIDIA CUDA fast-path kernels (V=4 decode, plain8 LDLQ & refit) on sm_80+."""
    if device.type != "cuda" or is_hip():
        return None
    arch = torch.cuda.get_device_capability(device)
    if not is_supported_arch(arch):
        return None
    with torch.cuda.device(device):
        return load("fitq2_fast_cuda")


def prebuilt_decoder(device):
    """Return a matching byte decoder without compiling anything during evaluation."""
    if device.type != "cuda" or is_hip() or not is_supported_arch(torch.cuda.get_device_capability(device)):
        return None
    with torch.cuda.device(device):
        return load("fitq2_enc", prebuilt_only=True)


def _key_lock(name: str, arch: tuple) -> threading.Lock:
    with _LOAD_LOCK:
        lk = _KEY_LOCKS.get((name, arch))
        if lk is None:
            lk = _KEY_LOCKS[(name, arch)] = threading.Lock()
        return lk


def is_built(name: str, arch: tuple | None = None) -> bool:
    """Return True when extension ``name`` already has a matching ``.so`` and ``BUILT.json`` on disk."""
    dev = device_arch() if arch is None else tuple(arch)
    suffix = arch_suffix(dev)
    mod = f"{name}_{suffix}" if suffix else name
    bdir = build_dir(name, dev)
    return (bdir / f"{mod}.so").is_file() and _stamp_matches(bdir / STAMP)


def missing_kernels(names: list[str] | None = None, arch: tuple | None = None) -> list[str]:
    """Return the subset of ``names`` (default: all runtime+arch kernels) lacking a matching prebuilt ``.so``."""
    target_arch = device_arch() if arch is None else tuple(arch)
    cand = list(names) if names is not None else [*runtime_kernels(), *arch_kernels(target_arch)]
    return [n for n in cand if not is_built(n, target_arch)]


def prebuild_missing(
    names: list[str] | None = None,
    arch: tuple | None = None,
    *,
    max_workers: int | None = None,
    log=None,
) -> list[str]:
    """Compile any missing CUDA/HIP extensions in parallel subprocesses (no-op when cache is warm)."""
    target_arch = device_arch() if arch is None else tuple(arch)
    todo = missing_kernels(names, target_arch)
    if not todo:
        return []
    arch_arg = f"sm_{target_arch[0]}{target_arch[1]}"
    if log is not None:
        log(f"cuda extensions: prebuilding {len(todo)} missing kernel(s) in parallel ({', '.join(todo)})")
    workers = min(len(todo), max(1, int(max_workers) if max_workers is not None else min(4, os.cpu_count() or 1)))

    def _build_one(kname: str) -> str:
        cmd = [sys.executable, "-m", "fitq.convert.runtime.build", "--arch", arch_arg, "--only", kname]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        if is_hip():
            env["FITQ_ROCM_ARCH"] = rocm_arch()
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "").strip()[-400:]
            raise RuntimeError(f"prebuild of {kname} ({arch_arg}) failed (rc={res.returncode}): {err}")
        return kname

    if workers <= 1:
        return [_build_one(n) for n in todo]
    built: list[str] = []
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fitq-nvcc") as ex:
        futs = [ex.submit(_build_one, n) for n in todo]
        for fut in as_completed(futs):
            built.append(fut.result())
    return built


def start_background_prebuild(dev: torch.device | str | None, *, log=None) -> threading.Thread | None:
    """Kick off parallel background compilation of missing CUDA/HIP extensions (returns None if warm/disabled)."""
    raw = os.environ.get("FITQ_PREBUILD_CUDA_EXT", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return None
    if dev is None:
        return None
    dev_t = torch.device(dev)
    if dev_t.type != "cuda" or not torch.cuda.is_available():
        return None
    arch = torch.cuda.get_device_capability(dev_t)
    if not is_supported_arch(arch):
        return None
    todo = missing_kernels(arch=arch)
    if not todo:
        return None

    def _runner() -> None:
        try:
            prebuild_missing(todo, arch, log=log)
        except Exception as exc:
            if log is not None:
                log(f"cuda extensions: background prebuild warning ({exc}); workers will retry on demand")

    t = threading.Thread(target=_runner, name="fitq-ext-prewarm", daemon=True)
    t.start()
    return t


def load(name: str, arch: tuple | None = None, *, prebuilt_only=False):
    """The compiled extension `name` for `arch` (default: the visible device's): a prebuilt one (its .so and a
    BUILT.json equal to `stamp()`) is imported directly, otherwise built first; errors are raised, never swallowed.
    A visible card must match `arch`."""
    if is_hip():
        check_hip_wave32()
        if name in CUDA_ONLY_KERNELS:
            raise RuntimeError(f"{name}: NVIDIA CUDA-only kernel (not supported on AMD ROCm / HIP)")
    dev = device_arch()
    arch = dev if arch is None else tuple(arch)
    if not is_supported_arch(arch):
        raise RuntimeError(
            f"{name}: architecture {arch}, FITQ converter kernels require Volta (sm_70) or Ampere+ (sm_80+)"
        )
    if torch.cuda.is_available() and arch != dev:
        raise RuntimeError(f"{name}: build for sm_{arch[0]}{arch[1]} requested on a device of capability {dev}")
    if name in ARCH_KERNELS and name not in arch_kernels(arch):
        raise RuntimeError(f"{name}: a kernel of {ARCH_KERNELS[name][2]} only, requested for sm_{arch[0]}{arch[1]}")
    if (name, arch) in _LOADED:
        return _LOADED[name, arch]
    with _key_lock(name, arch):
        if (name, arch) in _LOADED:
            return _LOADED[name, arch]
        src = kernel_entry(name)[0]
        suffix = arch_suffix(arch)
        mod = f"{name}_{suffix}" if suffix else name
        build = build_dir(name, arch)
        so, st = build / f"{mod}.so", build / STAMP

        def _import_so():
            import importlib.util
            spec = importlib.util.spec_from_file_location(mod, so)
            ext = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext)
            return ext

        if so.is_file() and _stamp_matches(st):
            ext = _import_so()
            with _LOAD_LOCK:
                _LOADED[name, arch] = ext
            return ext

        if prebuilt_only:
            return None
        build.mkdir(parents=True, exist_ok=True)
        lock_path = build / ".build.lock"
        # M4: Inter-process flock prevents multi-GPU cold-start processes from racing on nvcc/ninja in build_dir!
        import fcntl
        with open(lock_path, "a+") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                if so.is_file() and _stamp_matches(st):
                    ext = _import_so()
                    with _LOAD_LOCK:
                        _LOADED[name, arch] = ext
                    return ext
                from torch.utils import cpp_extension

                with _LOAD_LOCK:
                    if is_hip():
                        cpp_extension.ROCM_HOME = cuda_home()
                    else:
                        cpp_extension.CUDA_HOME = cuda_home()
                    path_parts = os.environ.get("PATH", "").split(":")
                    bindir = str(Path(sys.executable).parent)
                    if bindir and bindir not in path_parts:
                        path_parts.insert(0, bindir)
                    try:
                        import ninja as _ninja  # type: ignore
                        nb = getattr(_ninja, "BIN_DIR", None)
                        if nb and str(nb) not in path_parts:
                            path_parts.insert(0, str(nb))
                    except Exception:
                        pass
                    os.environ["PATH"] = ":".join(p for p in path_parts if p)
                    host, cuda = flags(name, arch, prefix_map())
                    extra_includes = [str((HERE / src).parent), *rocm_extra_includes()] if is_hip() else []
                    if extra_includes:
                        # $CPATH (not extra_include_paths): torch's hipify rewrites headers of the latter in place
                        existing = [p for p in os.environ.get("CPATH", "").split(os.pathsep) if p]
                        os.environ["CPATH"] = os.pathsep.join([*extra_includes, *(p for p in existing if p not in extra_includes)])
                try:
                    ext = cpp_extension.load(name=mod, sources=[str(HERE / src)], extra_cflags=host, extra_cuda_cflags=cuda,
                                             build_directory=str(build), verbose=False)
                except Exception as e:
                    raise RuntimeError(f"CUDA extension {name} ({src}, sm_{arch[0]}{arch[1]}) failed to build or load in {build}: "
                                       f"{e}") from e
                tmp_st = st.with_name(st.name + f".{os.getpid()}.tmp")
                tmp_st.write_text(json.dumps(stamp()) + "\n")
                os.replace(tmp_st, st)
                with _LOAD_LOCK:
                    _LOADED[name, arch] = ext
                return ext
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)


def main(argv=None):
    ap = argparse.ArgumentParser(description="prebuild the converter's CUDA extensions")
    ap.add_argument("--arch", default=None,
                    help="architecture to build (e.g. sm_70, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120, any sm_>=80, or 'all'; "
                         "default: the visible card's, sm_80 without one)")
    ap.add_argument("--only", nargs="+", default=None, help="build only the named kernel extension(s)")
    ap.add_argument("--jobs", type=int, default=None, help="parallel extension builds (default: up to 4)")
    a = ap.parse_args(argv)
    if a.arch is None:
        archs = [device_arch()]
    elif a.arch == "all":
        archs = list(ARCHS)
    else:
        try:
            archs = [parse_arch(a.arch)]
        except ValueError as e:
            ap.error(str(e))
    for arch in archs:
        arch_label = rocm_arch() if is_hip() else f"sm_{arch[0]}{arch[1]}"
        names = list(a.only) if a.only else [*runtime_kernels(), *arch_kernels(arch)]
        if len(names) > 1 and (a.jobs is None or int(a.jobs) > 1):
            prebuild_missing(names, arch, max_workers=a.jobs)
        for n in names:
            load(n, arch)
            print(f"built {n} {arch_label}: {kernel_entry(n)[0]} sha256 {kernel_sha(n)[:16]}",
                  flush=True)


if __name__ == "__main__":
    main()
