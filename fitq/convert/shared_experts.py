# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-process zero-copy read-only shared expert store for offloaded MoE layers.

Eliminates ``N x`` host RAM duplication across ``--expert-workers`` / ``--worker`` /
``--capture-shards`` processes when routed experts are CPU-offloaded (especially
block-scaled MXFP4/FP8/NVFP4 or per-expert stacked checkpoints).

Protocol:
  - Per-layer blob ``<root>/L{l:03d}.bin`` (or ``MTP.bin``) has a fixed 20-byte prefix
    (magic ``FITQSHX1``, format version, header JSON byte length, CRC32 of header JSON),
    a canonical UTF-8 JSON header, and 4096-byte page-aligned contiguous raw tensor payloads.
  - Created AT MOST ONCE per layer under an exclusive ``fcntl.flock`` lock on ``<tag>.lock``
    using a private temp file + chunked in-place population (zero 2x host double-buffering)
    followed by atomic ``os.replace``.
  - Mapped strictly read-only (``np.memmap(..., mode="r")`` / ``PROT_READ``) by all processes
    so the OS shares ONE physical page-cache / tmpfs copy across all ``N`` workers
    (``~1x`` total physical RAM, ``~0`` expert ``RssAnon``).
  - Placement auto-routes to ``/dev/shm/fitq-ex-<pid>-<hash>`` (registered with
    ``shm_signal_guard`` and ``write_shm_owner_meta``) when ``/dev/shm`` and host RAM have
    safe headroom, falling back cleanly to ``<tdir>/shared_experts`` on disk.
  - Per-layer blobs are unlinked immediately upon ``L{l:03d}.pt`` commit; corrupt or
    mismatched headers raise ``SharedExpertCorruptError`` loudly with zero silent fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
import errno
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import threading
import time
from typing import Any, Callable
import warnings
import zlib

import numpy as np
import torch

from fitq.convert.runner import available_host_ram_bytes
from fitq.convert.runtime.atomic import atomic_write_json, fsync_file, host_tag, tmp_tag
from fitq.convert.runtime.workers import (
    _find_workers_dir,
    _fs_now,
    _remote_heartbeat_fresh,
    file_lock,
    multi_host_enabled,
    pid_alive,
    remote_worker_ttl_min,
)

MAGIC = b"FITQSHX1"
VERSION = 1
PREFIX_FMT = "<8sIII"
PREFIX_SIZE = struct.calcsize(PREFIX_FMT)  # 20 bytes
MAX_HEADER_BYTES = 1 << 20                 # 1 MiB sanity cap
PAGE_ALIGN = 4096

SHM_EXPERTS_PREFIX = "fitq-ex-"
SHM_EXPERTS_HEADROOM_BYTES = 8 << 30       # >= 8 GiB free headroom on /dev/shm
SHM_EXPERTS_RAM_HEADROOM_BYTES = 16 << 30  # >= 16 GiB host RAM headroom
PLACEMENT_FILE = "placement.json"

_TORCH_TO_NP: dict[torch.dtype, Any] = {
    torch.uint8: np.uint8,
    torch.bfloat16: np.uint16,
    torch.float16: np.float16,
    torch.float32: np.float32,
    torch.float64: np.float64,
}
_NAME_TO_TORCH: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
}
_TORCH_TO_NAME: dict[torch.dtype, str] = {v: k for k, v in _NAME_TO_TORCH.items()}
_LAYER_WHERE_RE = re.compile(r"^layer\s+(\d+)\b", re.IGNORECASE)
_TMP_HOST_PID_RE = re.compile(r"\.bin\.([^.]+)\.(\d+)\.\d+\.tmp$")
_TMP_PID_RE = re.compile(r"\.bin\.(\d+)\.\d+\.tmp$")


class SharedExpertCorruptError(ValueError):
    """Raised when a shared expert blob has a corrupt/truncated header, bad CRC, or mismatched metadata."""


class _PopulateSliceError(Exception):
    """Internal wrapper preventing ``FileNotFoundError`` from ``populate_slice_fn`` from triggering stripe retries."""

    def __init__(self, exc: FileNotFoundError) -> None:
        super().__init__(str(exc))
        self.exc = exc


@dataclass(frozen=True)
class SharedTensorSpec:
    """Tensor layout specification for one entry in a shared expert blob."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        if self.dtype not in _TORCH_TO_NP:
            raise ValueError(f"unsupported shared expert dtype: {self.dtype}")
        elem_b = int(torch.empty((), dtype=self.dtype).element_size())
        return int(math.prod(int(s) for s in self.shape)) * elem_b


def _align_up(n: int, align: int = PAGE_ALIGN) -> int:
    return ((int(n) + align - 1) // align) * align


def normalize_layer_tag(layer: int | str) -> str:
    """Canonical blob tag for a decoder layer index or named block (e.g. ``0 -> 'L000'``, ``'MTP' -> 'MTP'``)."""
    if isinstance(layer, int) and not isinstance(layer, bool):
        if layer < 0:
            return "MTP"
        return f"L{layer:03d}"
    s = str(layer).strip()
    if not s or "/" in s or "\\" in s or ".." in s:
        raise ValueError(f"invalid shared expert layer tag: {layer!r}")
    return s


def layer_tag_from_where(where: str) -> str | None:
    """Parse canonical layer tag from a ``fill_module`` location label (e.g. ``'layer 7' -> 'L007'``)."""
    s = str(where or "").strip()
    m = _LAYER_WHERE_RE.match(s)
    if m:
        return f"L{int(m.group(1)):03d}"
    if s.upper().startswith("MTP"):
        return "MTP"
    return None


def is_ro_mmap_tensor(t: Any) -> bool:
    """True when ``t`` is a read-only file-backed/shared mmap CPU tensor (zero-copy immutable)."""
    return bool(isinstance(t, torch.Tensor) and t.device.type == "cpu" and getattr(t, "_fitq_ro_mmap", False))


def estimate_layer_expert_bytes(arch) -> int:
    """Estimate decoded BF16/arch-dtype routed-expert bytes for one MoE layer (0 if non-MoE / unknown)."""
    if not getattr(arch, "moe", False):
        return 0
    st = getattr(arch, "st", None)
    tc = getattr(arch, "tc", None)
    if st is None or tc is None:
        return 0
    try:
        E = int(st.value(tc, "num_experts") or 0)
        I = int(st.value(tc, "expert_width") or 0)
        D = int(st.value(tc, "expert_hidden_size") or st.value(tc, "hidden_size") or 0)
    except Exception:
        return 0
    if E <= 0 or I <= 0 or D <= 0:
        return 0
    caps = getattr(st, "caps", None)
    gated = bool(caps.experts_gated) if caps is not None else True
    elem_b = int(torch.empty((), dtype=getattr(arch, "dtype", torch.bfloat16)).element_size())
    i2 = 2 * I if gated else I
    return int(E) * (int(i2) * int(D) + int(D) * int(I)) * elem_b


def _wrap_memmap_tensor(mm: np.memmap, dtype: torch.dtype, *, readonly: bool) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = torch.from_numpy(mm)
    if dtype == torch.bfloat16:
        t = t.view(torch.bfloat16)
    if readonly:
        t._fitq_ro_mmap = True
        t._fitq_shared_expert = True
    return t


def _preallocate_fd(fd: int, total_bytes: int) -> None:
    """Reserve backing blocks upfront to avoid SIGBUS on tmpfs/disk ENOSPC; falls back to ftruncate."""
    if total_bytes <= 0:
        return
    if hasattr(os, "posix_fallocate"):
        try:
            os.posix_fallocate(fd, 0, total_bytes)
            return
        except OSError as e:
            if e.errno not in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
                raise
    os.ftruncate(fd, total_bytes)


def _flock_ex(lock_fd: int) -> None:
    if os.name == "posix":
        import fcntl
        fcntl.flock(lock_fd, fcntl.LOCK_EX)


def _flock_un(lock_fd: int) -> None:
    if os.name == "posix":
        import fcntl
        fcntl.flock(lock_fd, fcntl.LOCK_UN)


def _validate_and_read_header(
    blob_path: Path,
    *,
    expected_sig: str | None = None,
    expected_layer: str | None = None,
    expected_specs: dict[str, tuple[tuple[int, ...], torch.dtype]] | None = None,
    fh=None,
) -> dict[str, Any]:
    """Read and strictly validate a shared expert blob header; raises ``SharedExpertCorruptError`` on any flaw."""
    def _read_from(f):
        file_size = os.fstat(f.fileno()).st_size
        if file_size < PREFIX_SIZE:
            raise SharedExpertCorruptError(
                f"{blob_path}: truncated shared expert blob ({file_size} < {PREFIX_SIZE} bytes)"
            )
        f.seek(0)
        prefix = f.read(PREFIX_SIZE)
        if len(prefix) != PREFIX_SIZE:
            raise SharedExpertCorruptError(f"{blob_path}: short read on header prefix")
        magic, ver, hdr_len, hdr_crc = struct.unpack(PREFIX_FMT, prefix)
        if magic != MAGIC:
            raise SharedExpertCorruptError(f"{blob_path}: bad magic {magic!r}, expected {MAGIC!r}")
        if ver != VERSION:
            raise SharedExpertCorruptError(f"{blob_path}: unsupported format version {ver}, expected {VERSION}")
        if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES:
            raise SharedExpertCorruptError(
                f"{blob_path}: invalid header length {hdr_len} (limit {MAX_HEADER_BYTES})"
            )
        if PREFIX_SIZE + hdr_len > file_size:
            raise SharedExpertCorruptError(
                f"{blob_path}: truncated header ({PREFIX_SIZE + hdr_len} > file size {file_size})"
            )
        raw_hdr = f.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise SharedExpertCorruptError(f"{blob_path}: short read on header JSON")
        return file_size, hdr_len, hdr_crc, raw_hdr

    try:
        if fh is not None:
            file_size, hdr_len, hdr_crc, raw_hdr = _read_from(fh)
        else:
            with open(blob_path, "rb") as _f:
                file_size, hdr_len, hdr_crc, raw_hdr = _read_from(_f)
    except SharedExpertCorruptError:
        raise
    except OSError as e:
        raise SharedExpertCorruptError(f"{blob_path}: read failure: {e}") from e

    got_crc = zlib.crc32(raw_hdr) & 0xFFFFFFFF
    if got_crc != hdr_crc:
        raise SharedExpertCorruptError(
            f"{blob_path}: header CRC32 mismatch (got 0x{got_crc:08x}, expected 0x{hdr_crc:08x})"
        )
    try:
        meta = json.loads(raw_hdr.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SharedExpertCorruptError(f"{blob_path}: corrupt header JSON: {e}") from e
    if not isinstance(meta, dict):
        raise SharedExpertCorruptError(f"{blob_path}: header JSON is not an object")

    if expected_sig is not None and meta.get("sig") != expected_sig:
        raise SharedExpertCorruptError(
            f"{blob_path}: signature mismatch (blob={meta.get('sig')!r}, expected={expected_sig!r})"
        )
    if expected_layer is not None and meta.get("layer") != expected_layer:
        raise SharedExpertCorruptError(
            f"{blob_path}: layer mismatch (blob={meta.get('layer')!r}, expected={expected_layer!r})"
        )
    total_bytes = meta.get("total_bytes")
    if not isinstance(total_bytes, int) or isinstance(total_bytes, bool) or total_bytes != file_size:
        raise SharedExpertCorruptError(
            f"{blob_path}: file size {file_size} != header total_bytes {total_bytes!r}"
        )

    tensors = meta.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise SharedExpertCorruptError(f"{blob_path}: header missing non-empty tensors list")

    min_off = PREFIX_SIZE + hdr_len
    ranges: list[tuple[int, int, str]] = []
    seen_names: set[str] = set()
    parsed: dict[str, tuple[tuple[int, ...], torch.dtype, int, int]] = {}
    for entry in tensors:
        if not isinstance(entry, dict):
            raise SharedExpertCorruptError(f"{blob_path}: tensor entry is not an object")
        name = entry.get("name")
        dt_name = entry.get("dtype")
        shape_raw = entry.get("shape")
        off = entry.get("offset")
        nb = entry.get("nbytes")
        if not isinstance(name, str) or not name or name in seen_names:
            raise SharedExpertCorruptError(f"{blob_path}: invalid or duplicate tensor name {name!r}")
        if dt_name not in _NAME_TO_TORCH:
            raise SharedExpertCorruptError(f"{blob_path}: unsupported dtype {dt_name!r} for {name}")
        if (
            not isinstance(shape_raw, list)
            or not shape_raw
            or any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in shape_raw)
        ):
            raise SharedExpertCorruptError(f"{blob_path}: invalid shape {shape_raw!r} for {name}")
        if not isinstance(off, int) or isinstance(off, bool) or off < min_off or (off % PAGE_ALIGN) != 0:
            raise SharedExpertCorruptError(f"{blob_path}: invalid/unaligned offset {off!r} for {name}")
        dt = _NAME_TO_TORCH[dt_name]
        shape = tuple(int(s) for s in shape_raw)
        want_nb = int(math.prod(shape)) * int(torch.empty((), dtype=dt).element_size())
        if not isinstance(nb, int) or isinstance(nb, bool) or nb != want_nb:
            raise SharedExpertCorruptError(f"{blob_path}: nbytes {nb!r} != expected {want_nb} for {name}")
        if off + nb > file_size:
            raise SharedExpertCorruptError(f"{blob_path}: tensor {name} range [{off}, {off + nb}) > {file_size}")
        seen_names.add(name)
        ranges.append((off, off + nb, name))
        parsed[name] = (shape, dt, off, nb)

    ranges.sort()
    for i in range(1, len(ranges)):
        if ranges[i][0] < ranges[i - 1][1]:
            raise SharedExpertCorruptError(
                f"{blob_path}: overlapping tensor payloads {ranges[i - 1][2]} and {ranges[i][2]}"
            )

    if expected_specs is not None:
        if set(parsed) != set(expected_specs):
            raise SharedExpertCorruptError(
                f"{blob_path}: tensor set {sorted(parsed)} != expected {sorted(expected_specs)}"
            )
        for name, (want_shape, want_dt) in expected_specs.items():
            got_shape, got_dt, _, _ = parsed[name]
            if got_shape != tuple(want_shape) or got_dt != want_dt:
                raise SharedExpertCorruptError(
                    f"{blob_path}: tensor {name} layout ({got_shape}, {got_dt}) != expected ({want_shape}, {want_dt})"
                )

    return {"meta": meta, "parsed": parsed}


def copy_tensor_chunked(src: torch.Tensor, dst: torch.Tensor, *, chunk_bytes: int = 128 << 20) -> None:
    """Copy ``src`` into ``dst`` along dim 0 in bounded chunks (no full-tensor dtype-cast temporary)."""
    if src.shape != dst.shape:
        raise ValueError(f"copy_tensor_chunked: shape mismatch {tuple(src.shape)} != {tuple(dst.shape)}")
    if src.numel() == 0:
        return
    if src.ndim == 0:
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        return
    n0 = int(src.shape[0])
    per0 = max(1, int(src[0].numel()) * max(int(src.element_size()), int(dst.element_size())))
    step = max(1, int(chunk_bytes) // per0)
    for e0 in range(0, n0, step):
        e1 = min(n0, e0 + step)
        sl = src[e0:e1]
        if sl.device != dst.device or sl.dtype != dst.dtype:
            sl = sl.to(device=dst.device, dtype=dst.dtype)
        dst[e0:e1].copy_(sl)


class SharedExpertStore:
    """Atomic, lock-coordinated, read-only per-layer shared expert blob store across processes."""

    def __init__(
        self,
        root: Path | str,
        *,
        sig: str = "",
        is_shm: bool = False,
        placement_path: Path | None = None,
        is_lead: bool = True,
        log: Callable[[str], None] | None = None,
        max_blobs: int | None = None,
        work_dir: Path | None = None,
    ):
        self.root = Path(root)
        self.sig = str(sig)
        self.is_shm = bool(is_shm)
        self.placement_path = Path(placement_path) if placement_path is not None else None
        self.is_lead = bool(is_lead)
        self.log = log
        self.max_blobs = int(max_blobs) if (max_blobs is not None and int(max_blobs) > 0) else None
        self.work_dir = Path(work_dir) if work_dir is not None else None
        self._tlock = threading.Lock()
        self._cleaned = False
        # Diagnostics counters (per process)
        self.created_count: int = 0
        self.opened_count: int = 0

    def blob_path(self, layer: int | str) -> Path:
        return self.root / f"{normalize_layer_tag(layer)}.bin"

    def lock_path(self, layer: int | str) -> Path:
        return self.root / f"{normalize_layer_tag(layer)}.lock"

    def has_layer(self, layer: int | str) -> bool:
        return self.blob_path(layer).is_file()

    def prune_stale_tmps(self, *, now: float | None = None, work: Path | None = None) -> int:
        """Remove orphaned ``*.bin.[<host>.]<deadpid>.*.tmp`` files left by crashed writers.

        Under ``FITQ_MULTI_HOST=1``, never deletes live remote hosts' in-progress temp files (checks
        worker heartbeats and FS-clock-anchored file mtime against ``remote_worker_ttl_min()``).
        """
        if not self.root.is_dir():
            return 0
        removed = 0
        mh_on = multi_host_enabled()
        ttl_sec = 60.0 * remote_worker_ttl_min()
        my_host = host_tag()
        wdir = _find_workers_dir(self.root, work=(work if work is not None else self.work_dir)) if mh_on else None
        for p in self.root.glob("*.bin.*.tmp"):
            mh = _TMP_HOST_PID_RE.search(p.name)
            if mh:
                host, pid = mh.group(1), int(mh.group(2))
                if host == my_host:
                    reclaim = not pid_alive(pid)
                elif not mh_on:
                    reclaim = False
                else:
                    if _remote_heartbeat_fresh(wdir, host, pid, ttl_sec, now=now):
                        reclaim = False
                    else:
                        try:
                            mt = float(p.stat().st_mtime)
                        except OSError:
                            continue
                        if now is not None:
                            reclaim = (float(now) - mt) >= ttl_sec
                        else:
                            age = time.time() - mt
                            if 0.0 <= age < ttl_sec:
                                reclaim = False
                            else:
                                ref = _fs_now(self.root)
                                reclaim = ((ref if ref is not None else time.time()) - mt) >= ttl_sec
                if reclaim:
                    try:
                        p.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        pass
                continue
            m = _TMP_PID_RE.search(p.name)
            if m:
                pid = int(m.group(1))
                if mh_on:
                    if pid_alive(pid):
                        continue
                    try:
                        mt = float(p.stat().st_mtime)
                    except OSError:
                        continue
                    if now is not None:
                        if (float(now) - mt) < ttl_sec:
                            continue
                    else:
                        age = time.time() - mt
                        if 0.0 <= age < ttl_sec:
                            continue
                        ref = _fs_now(self.root)
                        if ((ref if ref is not None else time.time()) - mt) < ttl_sec:
                            continue
                elif pid_alive(pid):
                    continue
                try:
                    p.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        return removed

    def open_readonly(
        self,
        layer: int | str,
        *,
        expected_specs: dict[str, tuple[tuple[int, ...], torch.dtype]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Validate and map ``<tag>.bin`` read-only (``PROT_READ``), returning zero-copy CPU tensors."""
        tag = normalize_layer_tag(layer)
        bp = self.blob_path(tag)
        with open(bp, "rb") as fh:
            info = _validate_and_read_header(
                bp,
                expected_sig=(self.sig if self.sig else None),
                expected_layer=tag,
                expected_specs=expected_specs,
                fh=fh,
            )
            out: dict[str, torch.Tensor] = {}
            for name, (shape, dt, off, nb) in info["parsed"].items():
                if nb == 0:
                    t = torch.empty(shape, dtype=dt, device="cpu")
                    t._fitq_ro_mmap = True
                    t._fitq_shared_expert = True
                    out[name] = t
                    continue
                mm = np.memmap(fh, dtype=_TORCH_TO_NP[dt], mode="r", offset=off, shape=shape)
                out[name] = _wrap_memmap_tensor(mm, dt, readonly=True)
        self.opened_count += 1
        return out

    def _evict_old_blobs(self, keep_tag: str, *, max_other_override: int | None = None) -> int:
        """Unlink oldest ``*.bin`` blobs so at most ``max_blobs - 1`` other blobs remain before creating ``keep_tag``.

        POSIX ``unlink`` never invalidates existing read-only ``mmap`` views in peer processes;
        the kernel reclaims pages automatically once the last reader closes its mapping.
        """
        if (self.max_blobs is None and max_other_override is None) or not self.root.is_dir():
            return 0
        keep_name = f"{keep_tag}.bin"
        evict_lp = self.root / ".evict.lock"
        freed = 0
        with file_lock(evict_lp, stale_sec=600.0):
            others: list[tuple[float, Path]] = []
            for p in self.root.glob("*.bin"):
                if p.name == keep_name:
                    continue
                try:
                    others.append((float(p.stat().st_mtime), p))
                except OSError:
                    pass
            others.sort(key=lambda x: x[0])
            max_other = max(0, (int(self.max_blobs) - 1) if max_other_override is None else int(max_other_override))
            while len(others) > max_other:
                _, victim = others.pop(0)
                try:
                    freed += int(victim.stat().st_size)
                except OSError:
                    pass
                try:
                    victim.unlink(missing_ok=True)
                except OSError:
                    pass
        return freed

    def evict_standin_blobs(self) -> int:
        """Unlink all ``*_std_*.bin`` stand-in blobs (e.g. at chunk boundaries) to reclaim quota."""
        if not self.root.is_dir():
            return 0
        evict_lp = self.root / ".evict.lock"
        freed = 0
        with file_lock(evict_lp, stale_sec=600.0):
            for p in list(self.root.glob("*_std_*.bin")):
                try:
                    freed += int(p.stat().st_size)
                except OSError:
                    pass
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        return freed

    @staticmethod
    def _allocate_private_cpu(specs: list[SharedTensorSpec]) -> dict[str, torch.Tensor]:
        return {s.name: torch.empty(tuple(int(x) for x in s.shape), dtype=s.dtype, device="cpu") for s in specs}

    def get_or_create(
        self,
        layer: int | str,
        specs: list[SharedTensorSpec],
        populate_fn: Callable[[dict[str, torch.Tensor]], None],
    ) -> tuple[dict[str, torch.Tensor], bool]:
        """Open ``<tag>.bin`` read-only if ready, else create it ONCE atomically under an exclusive lock.

        Returns ``(tensors_ro, created_by_me)``. ``populate_fn(dst_map)`` writes directly into
        writable file-backed tensor views of the temp blob (0 intermediate private copies).
        On ``/dev/shm`` quota/space exhaustion (``EDQUOT``/``ENOSPC``) after evict+retry, falls back
        cleanly to a per-process private CPU buffer rather than crashing.
        """
        if not specs:
            raise ValueError("SharedExpertStore.get_or_create requires at least one tensor spec")
        tag = normalize_layer_tag(layer)
        exp_map = {s.name: (tuple(s.shape), s.dtype) for s in specs}
        bp = self.blob_path(tag)
        for _attempt in range(8):
            try:
                return self.open_readonly(tag, expected_specs=exp_map), False
            except FileNotFoundError:
                pass

            self.root.mkdir(parents=True, exist_ok=True)
            lp = self.lock_path(tag)
            created = False
            fallback_private = False
            with self._tlock:
                with file_lock(lp, stale_sec=600.0):
                    if not bp.is_file():
                        self._evict_old_blobs(tag)
                        try:
                            self._create_locked(tag, bp, specs, populate_fn)
                            created = True
                            self.created_count += 1
                        except OSError as exc:
                            if self.is_shm and exc.errno in (errno.EDQUOT, errno.ENOSPC):
                                warnings.warn(
                                    f"SharedExpertStore: /dev/shm quota/space exhausted on {tag} "
                                    f"(errno={exc.errno}); falling back to private CPU buffer.",
                                    RuntimeWarning,
                                    stacklevel=2,
                                )
                                fallback_private = True
                            else:
                                raise
            if fallback_private:
                priv = self._allocate_private_cpu(specs)
                populate_fn(priv)
                return priv, False
            try:
                return self.open_readonly(tag, expected_specs=exp_map), created
            except FileNotFoundError:
                if _attempt + 1 >= 8:
                    raise
                continue

    def _build_blob_layout(self, tag: str, specs: list[SharedTensorSpec]) -> tuple[bytes, bytes, list[dict[str, Any]], int]:
        entries_base = [
            {
                "name": s.name,
                "shape": [int(x) for x in s.shape],
                "dtype": _TORCH_TO_NAME[s.dtype],
                "offset": 0,
                "nbytes": s.nbytes,
            }
            for s in sorted(specs, key=lambda x: x.name)
        ]
        data_start = PAGE_ALIGN
        while True:
            off = data_start
            entries = []
            for e in entries_base:
                off = _align_up(off, PAGE_ALIGN)
                entries.append(dict(e, offset=off))
                off += int(e["nbytes"])
            total_bytes = _align_up(off, PAGE_ALIGN) if off > data_start else data_start
            meta = {
                "magic": MAGIC.decode("ascii"),
                "version": VERSION,
                "sig": self.sig,
                "layer": tag,
                "tensors": entries,
                "total_bytes": total_bytes,
            }
            hdr_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
            need_start = _align_up(PREFIX_SIZE + len(hdr_bytes), PAGE_ALIGN)
            if need_start <= data_start:
                break
            data_start = need_start
        if len(hdr_bytes) > MAX_HEADER_BYTES:
            raise ValueError(f"shared expert header too large ({len(hdr_bytes)} > {MAX_HEADER_BYTES})")
        hdr_crc = zlib.crc32(hdr_bytes) & 0xFFFFFFFF
        prefix = struct.pack(PREFIX_FMT, MAGIC, VERSION, len(hdr_bytes), hdr_crc)
        return prefix, hdr_bytes, entries, total_bytes

    def _init_blob_file(self, path: Path, prefix: bytes, hdr_bytes: bytes, total_bytes: int) -> None:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        try:
            _preallocate_fd(fd, total_bytes)
            hdr_buf = prefix + hdr_bytes
            written = 0
            while written < len(hdr_buf):
                written += os.pwrite(fd, hdr_buf[written:], written)
        finally:
            os.close(fd)

    def _init_blob_file_retry(
        self,
        tag: str,
        path: Path,
        prefix: bytes,
        hdr_bytes: bytes,
        total_bytes: int,
        *,
        max_attempts: int = 16,
    ) -> None:
        """Allocate & initialize blob file, reclaiming/evicting + retrying on EDQUOT/ENOSPC.

        Only evicts older ``*.bin`` blobs when ``self.max_blobs is not None`` (LRU-managed stores such as
        ``fisher_sens``). When ``self.max_blobs is None`` (explicit commit-unlink lifecycle in ``driver.py``),
        unlinking active peer blobs while workers still round them would force redundant re-unpacks or private
        CPU fallbacks, so we only reclaim stale ``.tmp`` files and let the caller wait/fall back cleanly.
        """
        can_evict = self.max_blobs is not None
        if can_evict and self.is_shm and self.root.is_dir():
            try:
                if shutil.disk_usage(self.root).free < int(total_bytes) + (4 << 30):
                    self._evict_old_blobs(tag, max_other_override=0)
                    gc.collect()
            except OSError:
                pass
        for attempt in range(max(1, int(max_attempts))):
            try:
                self._init_blob_file(path, prefix, hdr_bytes, total_bytes)
                return
            except OSError as exc:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                if exc.errno not in (errno.EDQUOT, errno.ENOSPC) or attempt + 1 >= max(1, int(max_attempts)):
                    raise
                self.prune_stale_tmps()
                if can_evict:
                    self._evict_old_blobs(tag, max_other_override=0)
                gc.collect()
                time.sleep(min(0.25 * (attempt + 1), 2.0))

    @staticmethod
    def _map_blob_rw(path: Path, entries: list[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], list[np.memmap]]:
        mms: list[np.memmap] = []
        dst_map: dict[str, torch.Tensor] = {}
        for e in entries:
            dt = _NAME_TO_TORCH[e["dtype"]]
            shape = tuple(int(s) for s in e["shape"])
            nb = int(e["nbytes"])
            if nb == 0:
                dst_map[e["name"]] = torch.empty(shape, dtype=dt, device="cpu")
            else:
                mm = np.memmap(path, dtype=_TORCH_TO_NP[dt], mode="r+", offset=int(e["offset"]), shape=shape)
                mms.append(mm)
                dst_map[e["name"]] = _wrap_memmap_tensor(mm, dt, readonly=False)
        return dst_map, mms

    @staticmethod
    def _close_mmaps(dst_map: dict[str, torch.Tensor], mms: list[np.memmap], *, flush: bool = False) -> None:
        if flush:
            for mm in mms:
                mm.flush()
        dst_map.clear()
        for mm in mms:
            try:
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()
            except Exception:
                pass
        mms.clear()

    def get_or_create_striped(
        self,
        layer: int | str,
        specs: list[SharedTensorSpec],
        populate_slice_fn: Callable[[dict[str, torch.Tensor], int, int], None],
        *,
        sh_idx: int,
        sh_num: int,
        ranges=None,
    ) -> tuple[dict[str, torch.Tensor], bool]:
        """N-GPU parallel cooperative blob builder: each rank populates its disjoint slice in place (0 extra RAM).

        For ``sh_num <= 1`` or non-POSIX platforms, delegates directly to ``get_or_create`` with zero overhead.
        Crash-safe: POSIX file locks auto-release on peer death so surviving ranks recover any unfinished slice.
        """
        if not specs:
            raise ValueError("SharedExpertStore.get_or_create_striped requires at least one tensor spec")
        if int(sh_num) <= 1 or os.name != "posix" or multi_host_enabled():
            return self.get_or_create(layer, specs, lambda dst: populate_slice_fn(dst, 0, 1))
        import fcntl

        from fitq.convert.runtime.atomic import atomic_write_json

        tag = normalize_layer_tag(layer)
        expected = {s.name: (tuple(s.shape), s.dtype) for s in specs}
        bp = self.blob_path(tag)
        for _attempt in range(8):
            try:
                return self._get_or_create_striped_once(
                    tag, bp, specs, expected, populate_slice_fn,
                    sh_idx=sh_idx, sh_num=sh_num, ranges=ranges, fcntl=fcntl,
                    atomic_write_json=atomic_write_json,
                )
            except _PopulateSliceError as wrapped:
                raise wrapped.exc from wrapped.exc.__cause__
            except FileNotFoundError:
                if _attempt + 1 >= 8:
                    raise
                continue

    def _get_or_create_striped_once(
        self, tag, bp, specs, expected, populate_slice_fn, *, sh_idx, sh_num, ranges, fcntl, atomic_write_json
    ) -> tuple[dict[str, torch.Tensor], bool]:
        try:
            return self.open_readonly(tag, expected_specs=expected), False
        except FileNotFoundError:
            pass
        self.root.mkdir(parents=True, exist_ok=True)
        stage = self.root / f"{tag}.striped.tmp"
        directory = self.root / f"{tag}.stripes"
        plan = directory / "plan.json"
        prefix, header, entries, total = self._build_blob_layout(tag, specs)
        if ranges is not None:
            for spec in specs:
                spans = ranges[spec.name]
                cursor = 0
                for lo, hi in spans:
                    if lo != cursor or hi < lo:
                        raise ValueError("invalid expert stripe ranges")
                    cursor = hi
                if cursor != spec.shape[0] or len(spans) != sh_num:
                    raise ValueError("incomplete expert stripe coverage")
        key = hashlib.sha256(prefix + header + json.dumps([sh_num, ranges], sort_keys=True).encode()).hexdigest()

        # Only live cooperators share a generation. After the last writer dies,
        # rebuild even a same-length file with apparently complete receipts.
        fallback_private = False
        with self.lock_path(tag).open("a+b") as lock, (self.root / f"{tag}.stripe.lock").open("a+b") as lease:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                return self.open_readonly(tag, expected_specs=expected), False
            except FileNotFoundError:
                pass
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fcntl.flock(lease, fcntl.LOCK_SH)
                identity = json.loads(plan.read_bytes())
            else:
                self._evict_old_blobs(tag)
                if directory.exists():
                    shutil.rmtree(directory)
                directory.mkdir()
                stage.unlink(missing_ok=True)
                try:
                    self._init_blob_file_retry(tag, stage, prefix, header, total)
                except OSError as exc:
                    if self.is_shm and exc.errno in (errno.EDQUOT, errno.ENOSPC):
                        warnings.warn(
                            f"SharedExpertStore: /dev/shm quota/space exhausted on striped {tag} "
                            f"(errno={exc.errno}); falling back to private CPU buffer.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        fallback_private = True
                    else:
                        raise
                if not fallback_private:
                    identity = dict(key=key, nonce=os.urandom(16).hex(), inode=stage.stat().st_ino)
                    atomic_write_json(plan, identity)
                    fcntl.flock(lease, fcntl.LOCK_SH)
            if fallback_private:
                fcntl.flock(lease, fcntl.LOCK_UN)
                fcntl.flock(lock, fcntl.LOCK_UN)
                priv = self._allocate_private_cpu(specs)
                for k in range(int(sh_num)):
                    try:
                        populate_slice_fn(priv, k, int(sh_num))
                    except FileNotFoundError as exc:
                        raise _PopulateSliceError(exc) from exc
                return priv, False
            with stage.open("r+b") as backing:
                stat = os.fstat(backing.fileno())
                if (identity["key"] != key or identity["inode"] != stat.st_ino or stat.st_size != total
                        or backing.read(len(prefix) + len(header)) != prefix + header):
                    raise SharedExpertCorruptError("incompatible active expert stripe generation")
                dst, maps = self._map_blob_rw(stage, entries)
                fcntl.flock(lock, fcntl.LOCK_UN)
                try:
                    def checksum(k):
                        value = 0
                        if ranges is not None:
                            for name in sorted(dst):
                                lo, hi = ranges[name][k]
                                if hi > lo:
                                    raw = dst[name][lo:hi].view(torch.uint8).numpy()
                                    value = zlib.crc32(memoryview(raw).cast("B"), value)
                        return value

                    todo = [(sh_idx + i) % sh_num for i in range(sh_num)]
                    for blocking in (False, True):
                        busy = []
                        for k in todo:
                            done = directory / f"s{k:04d}.done"
                            if bp.is_file() or done.is_file():
                                continue
                            try:
                                claim = (directory / f"s{k:04d}.lock").open("a+b")
                            except FileNotFoundError:
                                if bp.is_file():
                                    break
                                raise
                            with claim:
                                try:
                                    fcntl.flock(claim, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                                except BlockingIOError:
                                    if blocking:
                                        raise
                                    busy.append(k)
                                    continue
                                if done.is_file() or bp.is_file():
                                    continue
                                try:
                                    populate_slice_fn(dst, k, sh_num)
                                except FileNotFoundError as exc:
                                    raise _PopulateSliceError(exc) from exc
                                digest = checksum(k)
                                if not self.is_shm:
                                    os.fsync(backing.fileno())
                                atomic_write_json(done, [identity, k, digest])
                        todo = busy

                    fcntl.flock(lock, fcntl.LOCK_EX)
                    created = not bp.is_file()
                    if created:
                        if (stage.stat().st_ino != stat.st_ino or stage.stat().st_size != total
                                or json.loads(plan.read_bytes()) != identity):
                            raise SharedExpertCorruptError("expert stripe backing changed")
                        for k in range(sh_num):
                            marker = directory / f"s{k:04d}.done"
                            if json.loads(marker.read_bytes()) != [identity, k, checksum(k)]:
                                raise SharedExpertCorruptError("invalid expert stripe receipt")
                        os.fsync(backing.fileno())
                        os.replace(stage, bp)
                        if not self.is_shm:
                            fd = os.open(self.root, os.O_RDONLY)
                            try:
                                os.fsync(fd)
                            finally:
                                os.close(fd)
                        self.created_count += 1
                        shutil.rmtree(directory)
                finally:
                    self._close_mmaps(dst, maps)
            return self.open_readonly(tag, expected_specs=expected), created

    def _create_locked(
        self,
        tag: str,
        bp: Path,
        specs: list[SharedTensorSpec],
        populate_fn: Callable[[dict[str, torch.Tensor]], None],
    ) -> None:
        prefix, hdr_bytes, entries, total_bytes = self._build_blob_layout(tag, specs)
        tmp_p = self.root / f"{tag}.bin.{tmp_tag()}.{threading.get_ident()}.tmp"
        mms: list[np.memmap] = []
        dst_map: dict[str, torch.Tensor] = {}
        try:
            self._init_blob_file_retry(tag, tmp_p, prefix, hdr_bytes, total_bytes)
            dst_map, mms = self._map_blob_rw(tmp_p, entries)
            populate_fn(dst_map)
            self._close_mmaps(dst_map, mms, flush=True)
            if multi_host_enabled() and not self.is_shm:
                fsync_file(tmp_p)
            os.replace(tmp_p, bp)
        except BaseException:
            self._close_mmaps(dst_map, mms, flush=False)
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def unlink_layer(self, layer: int | str) -> int:
        """Immediately unlink ``<tag>.bin`` (plus lock & stale tmps) once the layer is committed."""
        tag = normalize_layer_tag(layer)
        freed = 0
        bp = self.blob_path(tag)
        try:
            if bp.is_file():
                freed += int(bp.stat().st_size)
                bp.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            self.lock_path(tag).unlink(missing_ok=True)
        except OSError:
            pass
        if self.root.is_dir():
            for tp in list(self.root.glob(f"{tag}.bin.*.tmp")) + [
                self.root / f"{tag}.striped.tmp",
                self.root / f"{tag}.stripe.lock",
            ]:
                try:
                    tp.unlink(missing_ok=True)
                except OSError:
                    pass
            shutil.rmtree(self.root / f"{tag}.stripes", ignore_errors=True)
        return freed

    def cleanup(self) -> None:
        """Tear down shared expert blobs and (when Lead owns a ``/dev/shm/fitq-ex-*`` dir) remove it."""
        if self._cleaned or not self.is_lead:
            return
        self._cleaned = True
        if self.is_shm:
            if self.root.exists() and self.root.name.startswith(SHM_EXPERTS_PREFIX):
                shutil.rmtree(self.root, ignore_errors=True)
            if self.placement_path is not None:
                try:
                    self.placement_path.unlink(missing_ok=True)
                except OSError:
                    pass
        else:
            if self.root.is_dir():
                for pat in ("*.bin", "*.lock", "*.excl", "*.excl.reclaim", "*.bin.*.tmp"):
                    for p in self.root.glob(pat):
                        try:
                            p.unlink(missing_ok=True)
                        except OSError:
                            pass
            if self.placement_path is not None:
                try:
                    self.placement_path.unlink(missing_ok=True)
                except OSError:
                    pass


def cleanup_shared_experts_at(tdir: Path | str) -> None:
    """Clean up any ``SharedExpertStore`` (including ``/dev/shm/fitq-ex-*``) registered under ``tdir/shared_experts``."""
    disk_dir = Path(tdir) / "shared_experts"
    place_p = disk_dir / PLACEMENT_FILE
    if not place_p.is_file():
        return
    try:
        doc = json.loads(place_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        doc = None
    if isinstance(doc, dict) and isinstance(doc.get("dir"), str):
        store = SharedExpertStore(
            Path(doc["dir"]),
            sig=str(doc.get("sig") or ""),
            is_shm=bool(doc.get("is_shm", False)),
            placement_path=place_p,
            is_lead=True,
        )
        store.cleanup()
    else:
        try:
            place_p.unlink(missing_ok=True)
        except OSError:
            pass


def attach_peer_shared_experts(
    arch,
    shared_root: Path | str,
    *,
    sig: str | None = None,
    sig_seed: str = "",
    est_layer_bytes: int | None = None,
    max_blobs: int | None = None,
    shard: tuple[int, int] | None = None,
    log: Callable[[str], None] = print,
) -> SharedExpertStore | None:
    """Lock-coordinated peer ``SharedExpertStore`` attachment for multi-GPU sharded stages (e.g. ``hout``, ``fisher_sens``)."""
    if not getattr(arch, "moe", False) or not hasattr(arch, "configure_shared_experts"):
        return None
    eff_sig = sig if sig else hashlib.sha256(f"{sig_seed}:{getattr(arch, 'path', '')}:{getattr(arch, 'dtype', '')}".encode()).hexdigest()[:24]
    root = Path(shared_root)
    root.mkdir(parents=True, exist_ok=True)
    est_b = int(est_layer_bytes) if (est_layer_bytes is not None and int(est_layer_bytes) > 0) else estimate_layer_expert_bytes(arch)
    eff_blobs = int(max_blobs) if (max_blobs is not None and int(max_blobs) > 0) else (2 if est_b >= (12 << 30) else 3)
    init_lp = root / ".shared_experts_init.lock"
    with file_lock(init_lp, stale_sec=600.0):
        place_p = root / "shared_experts" / PLACEMENT_FILE
        is_peer = False
        if place_p.is_file():
            try:
                pdoc = json.loads(place_p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pdoc = None
            if (
                isinstance(pdoc, dict)
                and pdoc.get("sig") == eff_sig
                and isinstance(pdoc.get("dir"), str)
                and ((not bool(pdoc.get("is_shm", False))) or Path(pdoc["dir"]).is_dir())
            ):
                is_peer = True
        store, _ = resolve_shared_experts_store(
            work=root,
            tdir=root,
            sig=eff_sig,
            est_layer_bytes=est_b,
            pipeline_slots=eff_blobs,
            is_worker=is_peer,
            max_blobs=eff_blobs,
            log=log,
        )
        if max_blobs is None and store is not None and not store.is_shm and store.max_blobs is not None:
            try:
                dfree = int(shutil.disk_usage(store.root if store.root.exists() else root).free)
                if dfree >= 4 * est_b + (64 << 30):
                    store.max_blobs = max(int(store.max_blobs), 4)
            except OSError:
                pass
    if store is not None:
        arch.configure_shared_experts(store)
        if (
            isinstance(shard, (tuple, list))
            and len(shard) == 2
            and int(shard[1]) > 1
            and 0 <= int(shard[0]) < int(shard[1])
        ):
            arch.shared_expert_shard = (int(shard[0]), int(shard[1]))
    return store


def get_or_create_striped_experts(
    store: SharedExpertStore,
    tag: int | str,
    specs: list[SharedTensorSpec],
    fill_range_fn: Callable[[dict[str, torch.Tensor], int, int], None],
    *,
    num_experts: int,
    shard: tuple[int, int] | None = None,
) -> tuple[dict[str, torch.Tensor], bool]:
    """Populate a shared expert blob cooperatively across ``sh_num`` ranks when ``shard`` is valid, else 1-rank."""
    E = int(num_experts)
    if (
        isinstance(shard, (tuple, list))
        and len(shard) == 2
        and int(shard[1]) > 1
        and 0 <= int(shard[0]) < int(shard[1])
        and E >= 2
        and hasattr(store, "get_or_create_striped")
    ):
        sh_idx, sh_num = int(shard[0]), int(shard[1])
        spans = [((E * r) // sh_num, (E * (r + 1)) // sh_num) for r in range(sh_num)]
        ranges_map = {s.name: spans for s in specs}

        def _slice(dst: dict[str, torch.Tensor], s_idx: int, _s_num: int) -> None:
            lo_e, hi_e = spans[s_idx]
            if lo_e < hi_e:
                fill_range_fn(dst, lo_e, hi_e)

        return store.get_or_create_striped(tag, specs, _slice, sh_idx=sh_idx, sh_num=sh_num, ranges=ranges_map)
    return store.get_or_create(tag, specs, lambda dst: fill_range_fn(dst, 0, E))


def cleanup_shared_experts_dirs(dirs) -> None:
    """Clean up any ``SharedExpertStore`` under each directory in ``dirs`` (deduplicated)."""
    for d in {Path(x) for x in dirs}:
        cleanup_shared_experts_at(d)


def resolve_shared_experts_store(
    *,
    tdir: Path,
    work: Path,
    sig: str,
    est_layer_bytes: int,
    is_worker: bool = False,
    pipeline_slots: int = 2,
    log: Callable[[str], None] = print,
    shm_root: Path | None = None,
    shm_free_override: int | None = None,
    avail_ram_override: int | None = None,
    max_blobs: int | None = None,
) -> tuple[SharedExpertStore | None, Path | None]:
    """Resolve and construct the run's ``SharedExpertStore``, returning ``(store, shm_dir_or_none)``.

    - ``FITQ_SHARED_EXPERTS=0|off|false|no`` disables the shared store.
    - ``FITQ_SHARED_EXPERTS=disk`` forces ``<tdir>/shared_experts`` (never ``/dev/shm``).
    - Lead writes ``<tdir>/shared_experts/placement.json`` so all ``--worker`` processes map the
      exact same directory (whether ``/dev/shm/fitq-ex-<pid>-<tag>`` or ``<tdir>/shared_experts``).
    - Crash-resume safe: if a prior ``placement.json`` points to a vanished ``/dev/shm/fitq-ex-*``
      dir, Lead cleanly re-resolves a fresh dir on resume.
    """
    env_flag = os.environ.get("FITQ_SHARED_EXPERTS", "auto").strip().lower()
    if env_flag in ("0", "off", "false", "no"):
        return None, None

    disk_dir = Path(tdir) / "shared_experts"
    place_p = disk_dir / PLACEMENT_FILE

    if place_p.is_file():
        try:
            doc = json.loads(place_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            doc = None
        if isinstance(doc, dict) and doc.get("sig") == sig and isinstance(doc.get("dir"), str):
            prev_dir = Path(doc["dir"])
            prev_shm = bool(doc.get("is_shm", False))
            if (not prev_shm) or prev_dir.is_dir():
                if prev_shm and prev_dir.is_dir():
                    from fitq.convert.runtime.ux import register_shm_owner

                    register_shm_owner(prev_dir, kind="ex")
                store = SharedExpertStore(
                    prev_dir,
                    sig=sig,
                    is_shm=prev_shm,
                    placement_path=place_p,
                    is_lead=(not is_worker),
                    log=log,
                    max_blobs=max_blobs,
                    work_dir=work,
                )
                if not is_worker:
                    store.prune_stale_tmps()
                return store, (prev_dir if (prev_shm and not is_worker) else None)
            if not is_worker:
                place_p.unlink(missing_ok=True)
        elif not is_worker:
            place_p.unlink(missing_ok=True)

    if is_worker:
        # Fallback if a worker started before placement.json was written (or standalone worker test).
        disk_dir.mkdir(parents=True, exist_ok=True)
        return SharedExpertStore(
            disk_dir, sig=sig, is_shm=False, placement_path=place_p, is_lead=False, log=log, max_blobs=max_blobs,
            work_dir=work,
        ), None

    from fitq.convert.runtime.workers import multi_host_enabled

    chosen_dir = disk_dir
    chosen_shm = False
    if env_flag != "disk" and not multi_host_enabled() and os.name == "posix" and int(est_layer_bytes) > 0:
        shm_base = Path("/dev/shm") if shm_root is None else Path(shm_root)
        if shm_base.is_dir() and os.access(shm_base, os.W_OK | os.X_OK):
            try:
                shm_free = int(shm_free_override) if shm_free_override is not None else int(shutil.disk_usage(shm_base).free)
            except OSError:
                shm_free = 0
            need_b = int(max(1, int(pipeline_slots))) * int(est_layer_bytes)
            avail_ram = (
                int(avail_ram_override)
                if avail_ram_override is not None
                else available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
            )
            ram_ok = avail_ram is None or avail_ram >= need_b + SHM_EXPERTS_RAM_HEADROOM_BYTES
            if shm_free >= need_b + SHM_EXPERTS_HEADROOM_BYTES and ram_ok:
                from fitq.convert.runtime.ux import make_fitq_shm_dir, write_shm_owner_meta

                tag = hashlib.sha256(f"{Path(work).resolve()}:{sig}".encode()).hexdigest()[:16]
                shm_dir = make_fitq_shm_dir("ex", tag, shm_root=shm_base)
                write_shm_owner_meta(shm_dir, kind="ex")
                chosen_dir = shm_dir
                chosen_shm = True
                log(
                    f"shared-experts: read-only layer store in {shm_dir} "
                    f"(~{est_layer_bytes / (1 << 30):.2f} GiB/layer, /dev/shm free {shm_free / (1 << 30):.1f} GiB)"
                )

    if not chosen_shm:
        chosen_dir.mkdir(parents=True, exist_ok=True)
        if int(est_layer_bytes) > 0:
            log(
                f"shared-experts: read-only layer store in {chosen_dir} "
                f"(~{est_layer_bytes / (1 << 30):.2f} GiB/layer, shared page-cache mmap)"
            )

    disk_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(place_p, {"dir": str(chosen_dir), "sig": sig, "is_shm": chosen_shm})
    store = SharedExpertStore(
        chosen_dir, sig=sig, is_shm=chosen_shm, placement_path=place_p, is_lead=True, log=log, max_blobs=max_blobs,
        work_dir=work,
    )
    store.prune_stale_tmps()
    return store, (chosen_dir if chosen_shm else None)


class SharedExpertPrepopulator:
    """Single-slot background CPU prepopulator overlapping ``L+1`` expert unpack with ``L`` GPU rounding.

    Checks ``/dev/shm`` (or disk) and host RAM headroom before submitting so peak memory never
    exceeds safe limits. Uses strictly CPU dequantization so active GPU rounding kernels and
    deterministic CUDA streams experience zero contention.
    """

    def __init__(
        self,
        arch,
        store: SharedExpertStore | None,
        *,
        est_layer_bytes: int = 0,
        enabled: bool = True,
        log: Callable[[str], None] | None = None,
        shm_free_override: int | None = None,
        avail_ram_override: int | None = None,
    ):
        from concurrent.futures import ThreadPoolExecutor

        env_flag = os.environ.get("FITQ_SHARED_EXPERTS_PREPOP", "auto").strip().lower()
        self.arch = arch
        self.store = store
        self.est_layer_bytes = max(0, int(est_layer_bytes))
        self.enabled = bool(
            enabled
            and store is not None
            and env_flag not in ("0", "off", "false", "no")
            and callable(getattr(arch, "prepopulate_shared_experts", None))
        )
        self.log = log
        self._shm_free_override = shm_free_override
        self._shm_total_override: int | None = None
        self._avail_ram_override = avail_ram_override
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fitq-shx-prepop") if self.enabled else None
        self._inflight: tuple[int, Any] | None = None
        self._lock = threading.Lock()
        self.submitted_count: int = 0
        self.completed_count: int = 0
        self.skipped_headroom_count: int = 0
        self.last_error: BaseException | None = None

    def _has_headroom(self, *, min_fs_total_slots: int | None = None) -> bool:
        if self.store is None:
            return False
        need = self.est_layer_bytes
        if need <= 0:
            return True
        try:
            fs_target = self.store.root if self.store.root.exists() else self.store.root.parent
            du = shutil.disk_usage(fs_target)
            fs_free = int(self._shm_free_override) if self._shm_free_override is not None else int(du.free)
            fs_total = (
                int(self._shm_total_override)
                if self._shm_total_override is not None
                else (int(self._shm_free_override) if self._shm_free_override is not None else int(du.total))
            )
        except OSError:
            return False
        if fs_free < need + SHM_EXPERTS_HEADROOM_BYTES:
            return False
        if getattr(self.store, "is_shm", False) and self.store.root.is_dir():
            live_b = 0
            for bp in self.store.root.glob("*.bin"):
                try:
                    live_b += int(bp.stat().st_size)
                except OSError:
                    pass
            # Cap live + prepopulated /dev/shm blobs to <= 75% of tmpfs total so per-user quotas
            # (e.g. 100 GiB on 124 GiB /dev/shm) are never tripped by background prepopulation.
            if fs_total > 0 and (live_b + need) > int(fs_total * 0.75):
                return False
        if min_fs_total_slots is not None and int(min_fs_total_slots) > 0:
            req_total = int(min_fs_total_slots) * need + max(SHM_EXPERTS_HEADROOM_BYTES, need)
            if fs_total < req_total:
                return False
        avail_ram = (
            int(self._avail_ram_override)
            if self._avail_ram_override is not None
            else available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        )
        if avail_ram is not None and avail_ram < need + SHM_EXPERTS_RAM_HEADROOM_BYTES:
            return False
        return True

    def submit(self, layer_idx: int, *, min_fs_total_slots: int | None = None) -> bool:
        """Queue background CPU unpack of ``layer_idx`` if idle, unbuilt, and headroom permits."""
        if not self.enabled or self._pool is None or self.store is None:
            return False
        l = int(layer_idx)
        # Under offload_experts="auto", skip writing large CPU shared-expert blobs once a layer has
        # already built without triggering CPU offload (keeps GPU-resident runs free of unused disk I/O).
        if (
            getattr(self.arch, "offload_experts", "auto") == "auto"
            and l > 0
            and hasattr(self.arch, "_ever_offloaded_experts")
            and not getattr(self.arch, "_ever_offloaded_experts", False)
        ):
            return False
        with self._lock:
            if self._inflight is not None:
                prev_l, fut = self._inflight
                if not fut.done():
                    return False
                self._inflight = None
            if self.store.has_layer(l):
                return False
            if not self._has_headroom(min_fs_total_slots=min_fs_total_slots):
                self.skipped_headroom_count += 1
                return False

            def _run() -> bool:
                try:
                    ok = bool(self.arch.prepopulate_shared_experts(l, self.store, compute_device="cpu"))
                    if ok:
                        self.completed_count += 1
                    return ok
                except BaseException as e:
                    # Non-fatal: foreground build_layer() will execute normally & surface any real error.
                    self.last_error = e
                    return False

            self._inflight = (l, self._pool.submit(_run))
            self.submitted_count += 1
            return True

    def wait(self, layer_idx: int | None = None) -> None:
        """Wait for the active background prepopulation (or specifically ``layer_idx``) to finish."""
        with self._lock:
            item = self._inflight
            if item is None:
                return
            if layer_idx is not None and item[0] != int(layer_idx):
                return
            self._inflight = None
        item[1].result()

    def close(self) -> None:
        self.wait()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
