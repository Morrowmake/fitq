# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 bot.dev Labs (contributed to FITQ)
"""Apple Silicon Metal trellis encoder backend for FITQ 1.0 and FITQ 2.0-dev (PyTorch MPS).

Provides bit-exact Metal implementations of all three FITQ 1.0 Viterbi encoder
extensions (``hx_pmvit``, ``hx_pmfast32``, and ``hx_pmsplit``) and the unified
FITQ 2.0-dev encoder/decoder extension (``fitq2_enc``, covering all 15 ``fq`` codes).
Extensions are compiled on demand into a writable cache directory keyed by the
SHA-256 of their Objective-C++ wrapper, Metal shaders, and build flags (mirroring
``fitq.convert.runtime.build``), or prebuilt ahead of time with::

    python -m fitq.convert.enc.metal.build
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import sysconfig
import threading
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MACOSX_MIN = "15.0"
STAMP = "BUILT.json"

# logical encoder name -> (pybind11 module name, .mm wrapper, tuple of .metal shaders [primary first])
METAL_KERNELS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "hx_pmvit": ("hx_pmvit_mps", "pm_viterbi_mps.mm", ("pm_viterbi.metal",)),
    "hx_pmfast32": ("hx_pmfast32_mps", "pmfast32_mps.mm", ("pmfast32_mps.metal",)),
    "hx_pmsplit": ("hx_pmsplit_mps", "pmsplit_mps.mm", ("pmsplit.metal", "pmsplit_fast.metal")),
}

# FITQ 2.0-dev Metal kernels (kept separate from FITQ 1.0 METAL_KERNELS contract, mirroring build.DEV_KERNELS).
METAL_DEV_KERNELS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "fitq2_enc": ("fitq2_enc_mps", "fitq2_viterbi_mps.mm", ("fitq2_viterbi.metal",)),
}

ALL_METAL_KERNELS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    **METAL_KERNELS,
    **METAL_DEV_KERNELS,
}

_LOADED: dict[str, object] = {}
_LOAD_LOCK = threading.Lock()


def is_apple_silicon() -> bool:
    """True when running natively on Apple Silicon macOS (Darwin arm64)."""
    return (platform.system(), platform.machine()) == ("Darwin", "arm64")


def is_mps_available() -> bool:
    """True when PyTorch MPS is built and available on this host."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metal_sources() -> dict[str, str]:
    """Return ``{filename: sha256}`` for every FITQ 1.0 Metal wrapper and shader in this backend."""
    out: dict[str, str] = {}
    for _, mm_name, shaders in METAL_KERNELS.values():
        for fname in (mm_name, *shaders):
            if fname not in out:
                out[fname] = _sha_file(HERE / fname)
    return dict(sorted(out.items()))


def metal_dev_sources() -> dict[str, str]:
    """Return ``{filename: sha256}`` for every FITQ 2.0-dev Metal wrapper and shader in this backend."""
    out: dict[str, str] = {}
    for _, mm_name, shaders in METAL_DEV_KERNELS.values():
        for fname in (mm_name, *shaders):
            if fname not in out:
                out[fname] = _sha_file(HERE / fname)
    return dict(sorted(out.items()))


def kernel_hash(name: str) -> str:
    """Combined SHA-256 of the Objective-C++ wrapper and all Metal shaders for ``name``."""
    if name not in ALL_METAL_KERNELS:
        raise ValueError(f"unknown Metal encoder kernel {name!r}; expected one of {sorted(ALL_METAL_KERNELS)}")
    _, mm_name, shaders = ALL_METAL_KERNELS[name]
    h = hashlib.sha256()
    for fname in (mm_name, *shaders):
        h.update(fname.encode("utf-8"))
        h.update(b"\0")
        h.update((HERE / fname).read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def stamp() -> dict:
    """Environment metadata invalidated when PyTorch, Python, or target macOS ABI changes."""
    return {
        "torch": torch.__version__,
        "python": list(sys.version_info[:2]),
        "machine": platform.machine(),
        "macosx_min": MACOSX_MIN,
    }


def _recipe() -> str:
    flags = ["-std=c++20", "-O3", "-fobjc-arc", f"-mmacosx-version-min={MACOSX_MIN}"]
    return hashlib.sha256(json.dumps(flags).encode("utf-8")).hexdigest()[:12]


def cache_root() -> Path:
    """Writable cache directory for compiled Metal extensions (under FITQ's cache root)."""
    from fitq.convert.runtime.build import cache_root as _fitq_cache_root

    return _fitq_cache_root() / "metal"


def _ext_suffix() -> str:
    return sysconfig.get_config_var("EXT_SUFFIX") or ".so"


def build_dir(name: str) -> Path:
    """Per-kernel build directory keyed by source SHA-256 and compile flag recipe."""
    mod, _, _ = ALL_METAL_KERNELS[name]
    return cache_root() / f"{mod}-{kernel_hash(name)[:12]}-{_recipe()}"


def _stamp_matches(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")) == stamp()
    except (OSError, json.JSONDecodeError, ValueError):
        return False


def _compile_extension(name: str, output_path: Path) -> None:
    if not is_apple_silicon():
        raise RuntimeError(
            f"Metal encoder {name} requires Apple Silicon macOS (Darwin arm64); "
            f"got {platform.system()} {platform.machine()}"
        )
    from torch.utils.cpp_extension import include_paths

    _, mm_name, _ = ALL_METAL_KERNELS[name]
    source = HERE / mm_name
    if not source.is_file():
        raise RuntimeError(f"Metal encoder source missing: {source}")

    lib_dir = Path(torch.__file__).resolve().parent / "lib"
    includes = [sysconfig.get_path("include"), *include_paths()]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_name(f"{output_path.name}.{os.getpid()}.tmp")
    cmd = [
        "xcrun",
        "clang++",
        "-std=c++20",
        "-O3",
        "-fobjc-arc",
        f"-mmacosx-version-min={MACOSX_MIN}",
        "-bundle",
        "-undefined",
        "dynamic_lookup",
        *[f"-I{p}" for p in includes if p],
        str(source),
        f"-L{lib_dir}",
        f"-Wl,-rpath,{lib_dir}",
        "-ltorch_python",
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-o",
        str(tmp_out),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.replace(tmp_out, output_path)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Metal encoder {name} build failed: xcrun/clang++ not found (install Xcode Command Line Tools)"
        ) from exc
    except subprocess.CalledProcessError as exc:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        detail = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(f"Metal encoder {name} ({mm_name}) compile failed:\n{detail}") from exc


def _import_so(mod: str, so_path: Path, primary_shader: Path):
    spec = importlib.util.spec_from_file_location(mod, so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to create import spec for Metal extension {mod} at {so_path}")
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    ext.set_metal_path(str(primary_shader))
    return ext


def load_metal(name: str):
    """Load (and JIT-compile on first use) the Metal encoder extension ``name``."""
    if name not in ALL_METAL_KERNELS:
        raise ValueError(f"unknown Metal encoder kernel {name!r}; expected one of {sorted(ALL_METAL_KERNELS)}")
    if name in _LOADED:
        return _LOADED[name]
    with _LOAD_LOCK:
        if name in _LOADED:
            return _LOADED[name]
        if not is_apple_silicon():
            raise RuntimeError(
                f"Metal encoder {name} requires Apple Silicon macOS (Darwin arm64); "
                f"got {platform.system()} {platform.machine()}"
            )
        mod, _, shaders = ALL_METAL_KERNELS[name]
        primary_shader = HERE / shaders[0]
        for sh in shaders:
            if not (HERE / sh).is_file():
                raise RuntimeError(f"Metal shader missing for {name}: {HERE / sh}")

        bdir = build_dir(name)
        so_path = bdir / f"{mod}{_ext_suffix()}"
        st_path = bdir / STAMP
        if so_path.is_file() and _stamp_matches(st_path):
            ext = _import_so(mod, so_path, primary_shader)
            _LOADED[name] = ext
            return ext

        bdir.mkdir(parents=True, exist_ok=True)
        import fcntl

        lock_path = bdir / ".build.lock"
        with open(lock_path, "a+") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                if not (so_path.is_file() and _stamp_matches(st_path)):
                    _compile_extension(name, so_path)
                    tmp_st = st_path.with_name(f"{STAMP}.{os.getpid()}.tmp")
                    tmp_st.write_text(json.dumps(stamp()) + "\n", encoding="utf-8")
                    os.replace(tmp_st, st_path)
                ext = _import_so(mod, so_path, primary_shader)
                _LOADED[name] = ext
                return ext
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)


def clear_workspaces() -> int:
    """Release cached Metal workspace buffers on any already-loaded extensions (never builds/imports)."""
    with _LOAD_LOCK:
        loaded = list(_LOADED.values())
    cleared = 0
    for ext in loaded:
        fn = getattr(ext, "clear_workspace", None)
        if fn is not None:
            fn()
            cleared += 1
    return cleared
