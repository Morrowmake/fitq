# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tensor access by name over the safetensors shards of a model directory (read-only, host).

Accepts 16/32-bit float and integer storage types plus registered block-scaled formats (NVFP4, MXFP8, MXFP4, FP8)
declared in the checkpoint's quantization config (fitq.format.blockfp): block-scaled weights read as their dequantized
fp32 values in logical shape, companion scale tensors are hidden from `map`, and blockfp(name) returns the shipped bytes
for pass-through records. Unknown quantized dtypes raise a hard error naming the tensor. Also computes the checkpoint's
identity (config / index sha256) for the file signature.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
import struct
import threading
import warnings
from pathlib import Path

import numpy as np
import torch

_NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64,
       "I32": np.int32, "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_}
TORCH_DTYPE = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
               "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
               "BOOL": torch.bool}
_DEFAULT_MAX_OPEN_SHARDS = 8
_MAX_SAFETENSORS_HEADER_BYTES = 256 << 20   # 256 MiB sanity cap against corrupt length prefixes


def _resolve_max_open_shards(max_open_shards: int | None) -> int:
    if max_open_shards is not None:
        return max(1, int(max_open_shards))
    raw = os.environ.get("FITQ_CKPT_MAX_OPEN_SHARDS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return _DEFAULT_MAX_OPEN_SHARDS


@dataclass
class _ShardHandle:
    fn: str
    fd: int
    in_use: int = 0
    closed: bool = False


def read_header_bytes(f) -> bytes:
    with open(f, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"{f}: truncated safetensors header length")
        n = struct.unpack("<Q", raw_len)[0]
        if n > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"{f}: safetensors header length {n} exceeds limit {_MAX_SAFETENSORS_HEADER_BYTES}")
        raw_hdr = fh.read(n)
        if len(raw_hdr) < n:
            raise ValueError(f"{f}: truncated safetensors header ({len(raw_hdr)} < {n} bytes)")
        return raw_hdr


def read_header(f) -> dict:
    raw_hdr = read_header_bytes(f)
    h = json.loads(raw_hdr)
    h.pop("__metadata__", None)
    for v in h.values():
        v["base"] = 8 + len(raw_hdr)
    return h


def _fadvise_dontneed_fd(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _pread_all(fd: int, mv: memoryview, offset: int, fn: Path, name: str) -> None:
    """Read the full ``memoryview`` from ``fd`` starting at ``offset`` without mutating the file cursor."""
    got = 0
    want = len(mv)
    has_preadv = hasattr(os, "preadv")
    while got < want:
        if has_preadv:
            k = os.preadv(fd, [mv[got:]], offset + got)
        else:
            chunk = os.pread(fd, want - got, offset + got)
            k = len(chunk)
            if k > 0:
                mv[got : got + k] = chunk
        if k <= 0:
            raise OSError(f"{fn}: short read of tensor {name} at file byte {offset + got}")
        got += k


def read_checkpoint_index(directory: Path) -> dict | None:
    idx = directory / "model.safetensors.index.json"
    if not idx.exists():
        return None
    index = json.loads(idx.read_text())
    if not index["weight_map"]:
        raise FileNotFoundError(f"{directory}: no safetensors tensors found")
    single = directory / "model.safetensors"
    if single.is_file() and all(directory / name != single for name in set(index["weight_map"].values())):
        warnings.warn(f"{idx} ignores model.safetensors; check for a stale index after an update", stacklevel=3)
    return index


def active_weight_files(directory: Path) -> list[str]:
    """Select the same files as Checkpoint.files() without parsing indexed tensor headers."""
    index = read_checkpoint_index(directory)
    if index is not None:
        # The index still includes companion tensors before Checkpoint separates them.
        return sorted(set(index["weight_map"].values()))
    with Checkpoint(directory) as ckpt:
        return ckpt.files()


class Checkpoint:
    """Lazy tensor access over safetensors shards with a bounded LRU shard-handle and header cache."""

    def __init__(self, path, *, max_open_shards: int | None = None, max_cached_headers: int | None = None):
        self.metadata = {}
        raw_path = Path(path)
        if raw_path.is_file() and raw_path.suffix == ".safetensors":
            self.path = raw_path.parent
            self.map = {k: raw_path.name for k in read_header(raw_path)}
        else:
            self.path = raw_path
            index = read_checkpoint_index(self.path)
            if index is not None:
                self.map = index["weight_map"]
                self.metadata = index.get("metadata") or {}
            else:
                self.map = {}
                for f in sorted(self.path.glob("*.safetensors")):
                    for k in read_header(f):
                        if k in self.map:
                            raise ValueError(f"{raw_path}: duplicate tensor {k!r} in {self.map[k]} and {f.name}")
                        self.map[k] = f.name
        if not self.map:
            raise FileNotFoundError(f"{raw_path}: no safetensors tensors found")
        self.max_open_shards: int = _resolve_max_open_shards(max_open_shards)
        self.max_cached_headers: int = (
            max(32, self.max_open_shards * 4) if max_cached_headers is None else max(1, int(max_cached_headers))
        )
        self._headers: OrderedDict[str, dict] = OrderedDict()
        self._fd_lru: OrderedDict[str, _ShardHandle] = OrderedDict()
        self._opening: int = 0
        self._peak_open_shards: int = 0
        self._total_shard_opens: int = 0
        self._lock = threading.Lock()
        self.drop_read_cache: bool = False
        self._mmapped_shards: set[str] = set()
        self._total_weight_bytes_cache: int | None = None
        from fitq.format.blockfp import discover_sources, normalize_packed_mxfp4, quant_groups
        groups = quant_groups(self.path)
        self.blocks: dict = {}       # block-scaled weight name -> fitq.format.blockfp.BlockSource
        self.companions: dict = {}   # their companion tensors -> file (hidden from map)
        has_qcfg = bool(groups)
        if not has_qcfg:
            has_qcfg = any(
                k.endswith((
                    ".qscale_weight", ".weight_packed", ".weight_scale", "_weight_scale", ".weight_scale_2", "_weight_scale_2",
                    "_scale", ".scale", ".weight_scale_inv", "_scale_inv",
                    ".input_scale", ".k_scale", ".v_scale",
                ))
                for k in self.map
            )
            if not has_qcfg and (self.path / "config.json").is_file():
                try:
                    has_qcfg = "quantization_config" in json.loads((self.path / "config.json").read_text())
                except Exception:
                    has_qcfg = False
        if has_qcfg:
            hdrs = {}
            for fn in sorted(set(self.map.values())):
                for k, v in read_header(self.path / fn).items():
                    if self.map.get(k) == fn:
                        hdrs[k] = dict(v, file=str(self.path / fn))
            normalize_packed_mxfp4(hdrs, self.path, self.map)
            self.blocks, comp = discover_sources(hdrs, self.path, tp_size=self.metadata.get("tp_size", 1))
            self.companions = {k: self.map.pop(k) for k in sorted(comp)}
            for name, block in self.blocks.items():
                packed = block.raw[name].get("packed_nvfp4")
                if packed is not None:
                    self.map[name] = self.map.pop(packed)

    def _header(self, fn: str) -> dict:
        with self._lock:
            hit = self._headers.get(fn)
            if hit is not None:
                self._headers.move_to_end(fn)
                return hit
        parsed = read_header(self.path / fn)
        with self._lock:
            self._headers[fn] = parsed
            self._headers.move_to_end(fn)
            while len(self._headers) > self.max_cached_headers:
                self._headers.popitem(last=False)
        return parsed

    def _is_mmapped_shard(self, fn: str) -> bool:
        mm = getattr(self, "_mmapped_shards", None)
        if not mm:
            return False
        lk = getattr(self, "_lock", None)
        if lk is not None:
            with lk:
                return fn in mm
        return fn in mm

    def mark_mmapped(self, names) -> None:
        """Record checkpoint tensor ``names`` whose backing shards are actively mmapped (exempt from page-cache drops)."""
        mm = getattr(self, "_mmapped_shards", None)
        if mm is None:
            self._mmapped_shards = mm = set()
        lk = getattr(self, "_lock", None)
        shards = [self.map[n] for n in names if n in self.map]
        if not shards:
            return
        if lk is not None:
            with lk:
                mm.update(shards)
        else:
            mm.update(shards)

    def _close_handle(self, h: _ShardHandle) -> None:
        if h.fd < 0:  # already closed (fd sentinel). `closed` alone cannot mean "fd is closed":
            return    # close() marks in-flight (borrowed) handles closed without closing them.
        h.closed = True
        if bool(getattr(self, "drop_read_cache", False)) and not self._is_mmapped_shard(h.fn):
            _fadvise_dontneed_fd(h.fd)
        try:
            os.close(h.fd)
        except OSError:
            pass
        h.fd = -1

    def _pop_evictable_locked(self, target_len: int) -> list[_ShardHandle]:
        evicted: list[_ShardHandle] = []
        if len(self._fd_lru) <= target_len:
            return evicted
        for k in list(self._fd_lru.keys()):
            if len(self._fd_lru) <= target_len:
                break
            h = self._fd_lru[k]
            if h.in_use == 0:
                del self._fd_lru[k]
                evicted.append(h)
        return evicted

    @contextmanager
    def _borrow_fd(self, fn: str):
        """Borrow a read-only shard FD from the bounded LRU cache (thread-safe across concurrent reads)."""
        to_close: list[_ShardHandle] = []
        h: _ShardHandle | None = None
        reserved_open = False
        with self._lock:
            existing = self._fd_lru.get(fn)
            if existing is not None and not existing.closed:
                self._fd_lru.move_to_end(fn)
                existing.in_use += 1
                h = existing
            else:
                target = max(0, self.max_open_shards - 1 - self._opening)
                to_close = self._pop_evictable_locked(target)
                self._opening += 1
                reserved_open = True
        for old in to_close:
            self._close_handle(old)
        if h is None:
            fd: int | None = None
            dup_fd: int | None = None
            extra_close: list[_ShardHandle] = []
            try:
                fd = os.open(self.path / fn, os.O_RDONLY)
                with self._lock:
                    self._opening = max(0, self._opening - 1)
                    reserved_open = False
                    existing = self._fd_lru.get(fn)
                    if existing is not None and not existing.closed:
                        self._fd_lru.move_to_end(fn)
                        existing.in_use += 1
                        h = existing
                        dup_fd = fd
                    else:
                        extra_close = self._pop_evictable_locked(max(0, self.max_open_shards - 1))
                        h = _ShardHandle(fn=fn, fd=fd, in_use=1)
                        self._fd_lru[fn] = h
                        self._total_shard_opens += 1
                        if len(self._fd_lru) > self._peak_open_shards:
                            self._peak_open_shards = len(self._fd_lru)
            finally:
                if reserved_open:
                    with self._lock:
                        self._opening = max(0, self._opening - 1)
                if dup_fd is not None:
                    try:
                        os.close(dup_fd)
                    except OSError:
                        pass
                for old in extra_close:
                    self._close_handle(old)
        try:
            yield h.fd
        finally:
            rel_close: list[_ShardHandle] = []
            with self._lock:
                h.in_use = max(0, h.in_use - 1)
                if h.closed and h.in_use == 0:
                    rel_close.append(h)
                elif len(self._fd_lru) > self.max_open_shards:
                    rel_close.extend(self._pop_evictable_locked(self.max_open_shards))
            for old in rel_close:
                self._close_handle(old)

    @property
    def open_shard_count(self) -> int:
        """Number of currently open shard file descriptors in the LRU handle cache."""
        with self._lock:
            return len(self._fd_lru)

    @property
    def peak_open_shards(self) -> int:
        """Peak concurrent shard file descriptors opened through the LRU handle cache."""
        with self._lock:
            return self._peak_open_shards

    @property
    def cached_header_count(self) -> int:
        """Number of currently cached safetensors shard headers."""
        with self._lock:
            return len(self._headers)

    def evict_shards(self) -> int:
        """Close all idle cached shard file descriptors and return how many were released."""
        with self._lock:
            evicted = self._pop_evictable_locked(0)
        for h in evicted:
            self._close_handle(h)
        return len(evicted)

    def close(self) -> None:
        """Release all cached shard file descriptors (in-flight handles close on release)."""
        to_close: list[_ShardHandle] = []
        with self._lock:
            for h in self._fd_lru.values():
                if h.in_use == 0:
                    to_close.append(h)
                else:
                    h.closed = True
            self._fd_lru.clear()
        for h in to_close:
            self._close_handle(h)

    def __enter__(self) -> "Checkpoint":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def files(self) -> list[str]:
        """the weight files (shards), companions' included"""
        return sorted(set(self.map.values()) | set(self.companions.values()))

    def blockfp(self, name: str):
        """the fitq.format.blockfp.BlockSource of a block-scaled weight (its shipped bytes), else None"""
        return self.blocks.get(name)

    @property
    def settings(self):
        """the model settings of this directory (fitq.convert.settings.for_model: --model-settings if the run set one, else
        the file matching config.json's model_type)"""
        from fitq.convert.settings import for_model
        return for_model(self.path)

    def has(self, name: str) -> bool:
        return name in self.map

    def info(self, name: str) -> dict:
        """the safetensors header entry; a block-scaled weight: {'dtype': 'F32', 'shape': logical shape, 'blockfp':
        kind} (what get() returns)"""
        if name in self.blocks:
            b = self.blocks[name]
            return {"dtype": "F32", "shape": list(b.shape), "blockfp": b.kind}
        return self._header(self.map[name])[name]

    def dtype(self, name: str) -> str:
        dt = self.info(name)["dtype"]
        if dt not in _NP:
            raise TypeError(f"{name}: storage type {dt} is not converted by this converter (FP8 / MXFP4 tensors are "
                            f"read only as the block-scaled weights hf_quant_config.json lists: fitq.format.blockfp)")
        return dt

    def shape(self, name: str) -> tuple:
        return tuple(self.info(name)["shape"])

    def total_weight_bytes(self) -> int:
        """Total on-disk size in bytes across all checkpoint safetensors weight shards (cached)."""
        cached = getattr(self, "_total_weight_bytes_cache", None)
        if cached is not None:
            return int(cached)
        total = 0
        for fn in self.files():
            try:
                total += int((self.path / fn).stat().st_size)
            except OSError:
                pass
        self._total_weight_bytes_cache = total
        return total

    def memmap(self, name: str) -> np.ndarray:
        if name in self.blocks:
            raise TypeError(f"{name}: a block-scaled weight has no plain map (get() decodes it, blockfp() its bytes)")
        h = self.info(name)
        a, _ = h["data_offsets"]
        fn = self.map[name]
        self.mark_mmapped((name,))
        return np.memmap(self.path / fn, dtype=_NP[self.dtype(name)], mode="r", offset=h["base"] + a,
                         shape=tuple(h["shape"]))

    def get(self, name: str) -> torch.Tensor:
        """Host copy in its torch dtype (as shipped) via bounded LRU pread; a block-scaled weight: its fp32 values."""
        if name in self.blocks:
            return torch.from_numpy(self.blocks[name].all_values())
        h = self.info(name)
        dt = self.dtype(name)
        a, b = h["data_offsets"]
        arr = np.empty(tuple(h["shape"]), dtype=_NP[dt])
        flat = arr.reshape(-1).view(np.uint8)
        if flat.nbytes != b - a:
            raise ValueError(f"{name}: {b - a} bytes in the file, {flat.nbytes} for its dtype and shape")
        if flat.nbytes > 0:
            fn = self.map[name]
            fp = self.path / fn
            base_off = h["base"] + a
            mv = memoryview(flat)
            with self._borrow_fd(fn) as fd:
                for s in range(0, flat.nbytes, self.PIECE):
                    e = min(flat.nbytes, s + self.PIECE)
                    _pread_all(fd, mv[s:e], base_off + s, fp, name)
        t = torch.from_numpy(arr)
        return t.view(torch.bfloat16) if dt == "BF16" else t

    def mmap_tensor(self, name: str) -> torch.Tensor:
        """``get()`` for a plain weight without the host copy: a READ-ONLY CPU tensor aliasing the checkpoint
        file's mapped pages (same bytes, same torch dtype as ``get``; BF16 storage viewed as torch.bfloat16).
        The caller must treat the result as immutable: it shares memory with the page cache, and a write would
        fault (the mapping is PROT_READ) or corrupt the file's cached pages. Block-scaled weights: not supported
        (their shipped bytes are decoded, not mapped; ``get()`` handles them)."""
        if name in self.blocks:
            raise TypeError(f"{name}: a block-scaled weight has no plain map (get() decodes it, blockfp() its bytes)")
        dt = self.dtype(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # torch warns once per process on read-only numpy arrays
            t = torch.from_numpy(self.memmap(name))
        out = t.view(torch.bfloat16) if dt == "BF16" else t
        out._fitq_ro_mmap = True
        return out

    raw = get

    PIECE = 64 << 20   # bytes per read call of get / get_many

    def get_many(self, names, pool) -> list[torch.Tensor]:
        """get() of every name (the same tensors, byte for byte): each tensor's byte range read in PIECE-byte pieces by
        the threads of `pool` through the bounded LRU shard-handle cache (keeping open FDs strictly bounded even across
        100+ shards)."""
        out, jobs = [], []
        touched_shards: set[str] = set()
        if any(n in self.blocks for n in names):   # block-scaled weights decoded across thread pool in parallel
            plain = [n for n in names if n not in self.blocks]
            blks = [n for n in names if n in self.blocks]
            got = dict(zip(plain, self.get_many(plain, pool))) if plain else {}
            if pool is not None and len(blks) > 1:
                got_blk = dict(zip(blks, pool.map(self.get, blks)))
            else:
                got_blk = {n: self.get(n) for n in blks}
            return [got_blk[n] if n in self.blocks else got[n] for n in names]
        try:
            for n in names:
                h = self.info(n)
                dt = self.dtype(n)
                a, b = h["data_offsets"]
                arr = np.empty(tuple(h["shape"]), dtype=_NP[dt])
                flat = arr.reshape(-1).view(np.uint8)
                if flat.nbytes != b - a:
                    raise ValueError(f"{n}: {b - a} bytes in the file, {flat.nbytes} for its dtype and shape")
                fn = self.map[n]
                if flat.nbytes > 0:
                    touched_shards.add(fn)
                    jobs += [(fn, flat, s, min(b - a, s + self.PIECE), h["base"] + a, n)
                             for s in range(0, b - a, self.PIECE)]
                out.append((n, dt, arr))
            # Process pieces grouped by shard + offset for sequential I/O and minimal LRU churn
            jobs.sort(key=lambda j: (j[0], j[4] + j[2]))

            def piece(j):
                fn, flat, s, e, off, n = j
                mv = memoryview(flat[s:e])
                with self._borrow_fd(fn) as fd:
                    _pread_all(fd, mv, off + s, self.path / fn, n)

            list(pool.map(piece, jobs)) if pool is not None else list(map(piece, jobs))
        finally:
            if bool(getattr(self, "drop_read_cache", False)) and touched_shards:
                drop_shards = sorted(fn for fn in touched_shards if not self._is_mmapped_shard(fn))
                if drop_shards:
                    self.evict_shards()
                    self.drop_page_cache(drop_shards)
        return [torch.from_numpy(arr).view(torch.bfloat16) if dt == "BF16" else torch.from_numpy(arr)
                for _n, dt, arr in out]

    def drop_page_cache(self, files: list[str] | None = None, *, include_mmapped: bool = False) -> None:
        """Best-effort ``POSIX_FADV_DONTNEED`` hint across safetensors shards so read-once weights don't bloat page cache.

        Shards with active read-only ``memmap()`` views (e.g. ``--expert-source mmap`` or host-side n-gram tables)
        are skipped by default so page-cache eviction never thrashes shared mmap readers.
        """
        if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
            return
        targets = self.files() if files is None else list(files)
        for fn in targets:
            if not include_mmapped and self._is_mmapped_shard(Path(fn).name):
                continue
            fp = Path(fn) if Path(fn).is_absolute() else (self.path / fn)
            try:
                fd = os.open(fp, os.O_RDONLY)
            except OSError:
                continue
            try:
                _fadvise_dontneed_fd(fd)
            finally:
                os.close(fd)

    def names(self, prefix: str = "") -> list[str]:
        return [k for k in self.map if k.startswith(prefix)]

    def identity(self) -> dict:
        """sha256 of config.json and of the safetensors headers (names, dtypes, shapes, offsets): the model's
        identity in the file signature. No location (the same model elsewhere is the same model); the payload bytes are
        hashed once per conversion by files_sha256()."""
        h = hashlib.sha256()
        for fn in self.files():
            with open(self.path / fn, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h.update(fn.encode())
                h.update(fh.read(n))
        cfg = self.path / "config.json"
        return {"config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(), "headers_sha256": h.hexdigest()}

    def files_sha256(self, cache: Path, threads: int | None = None) -> dict:
        """sha256 of every weight file (review F13.1: the checkpoint itself is identified, not only its headers), once
        per conversion: kept in `cache` (the work directory) with each file's size and mtime and re-read only when
        those change. FITQ_CONV_HASH_SEED = another run's cache of the SAME model directory (e.g. an earlier work
        directory's model_files.json): its entries count under the same size + mtime rule, so a fresh work directory
        on a machine that already hashed the model does not re-read the checkpoint."""
        from concurrent.futures import ThreadPoolExecutor
        import contextlib
        try:
            import fcntl as _fcntl
        except ImportError:
            _fcntl = None

        @contextlib.contextmanager
        def _cache_lock():
            if _fcntl is None:
                yield
                return
            lock_p = cache.with_name(f"{cache.name}.lock")
            try:
                lock_p.parent.mkdir(parents=True, exist_ok=True)
                lf = open(lock_p, "a+b")
            except OSError:
                yield
                return
            try:
                _fcntl.flock(lf.fileno(), _fcntl.LOCK_EX)
                yield
            finally:
                try:
                    _fcntl.flock(lf.fileno(), _fcntl.LOCK_UN)
                finally:
                    lf.close()

        with _cache_lock():
            old = json.loads(cache.read_text()) if cache.exists() else {}
            seed = os.environ.get("FITQ_CONV_HASH_SEED")
            if seed and Path(seed).exists():
                old = {**json.loads(Path(seed).read_text()), **old}
            files = self.files()
            _file_digest = getattr(hashlib, "file_digest", None)
            _fadvise = getattr(os, "posix_fadvise", None)
            _fadv_seq = getattr(os, "POSIX_FADV_SEQUENTIAL", None)

            meta: dict[str, os.stat_result] = {}
            todo: list[str] = []
            got_map: dict[str, dict] = {}
            for fn in files:
                st = (self.path / fn).stat()
                meta[fn] = st
                o = old.get(fn)
                if o and o["size"] == st.st_size and o["mtime_ns"] == st.st_mtime_ns:
                    got_map[fn] = o
                else:
                    todo.append(fn)

            def one(fn: str):
                st = meta[fn]
                with open(self.path / fn, "rb") as fh:
                    if _fadvise is not None and _fadv_seq is not None and st.st_size > 0:
                        try:
                            _fadvise(fh.fileno(), 0, 0, _fadv_seq)
                        except OSError:
                            pass
                    if _file_digest is not None:
                        digest = _file_digest(fh, "sha256").hexdigest()
                    else:
                        h = hashlib.sha256()
                        buf = bytearray(1 << 20)
                        mv = memoryview(buf)
                        while True:
                            nread = fh.readinto(buf)
                            if not nread:
                                break
                            h.update(mv[:nread])
                        digest = h.hexdigest()
                    if bool(getattr(self, "drop_read_cache", False)):
                        _fadvise_dontneed_fd(fh.fileno())
                return fn, {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}

            if todo:
                # Schedule largest shards first (LPT) to avoid tail stragglers; rebuild dict in deterministic `files` order.
                todo.sort(key=lambda fn: (-meta[fn].st_size, fn))
                if threads is None:
                    workers = min(8, os.cpu_count() or 1)
                else:
                    workers = max(1, int(threads))
                workers = min(workers, len(todo))
                if workers <= 1:
                    for fn in todo:
                        k, v = one(fn)
                        got_map[k] = v
                else:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        for k, v in ex.map(one, todo):
                            got_map[k] = v

            got = {fn: got_map[fn] for fn in files}
            if got != old or not cache.exists():   # several processes may start in one work dir at once (lead + --worker lines): a temp name
                # of this process's own and an atomic rename; an unchanged cache is not rewritten
                tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(got, indent=1))
                tmp.replace(cache)
            return {fn: got[fn]["sha256"] for fn in files}

    def verify_record(self, record: Path, weight_sha: dict) -> dict:
        """The model directory against the site's checksum record (format fsmanifest/1, ops/modelsums.py: {'files':
        {relative path: {'bytes', 'sha256'}}}): every listed file exists with equal size and sha256, and every regular
        file of the directory (symlinks excluded) is listed. Weight files use `weight_sha` (files_sha256); the rest
        is hashed here (small). Returns {'record_sha256', 'files'}; any difference is a hard error."""
        if not record.exists():
            raise RuntimeError(f"no checksum record {record} for model {self.path.name} (record it first: "
                               f"ops/modelsums.py record)")
        raw = record.read_bytes()
        rec = json.loads(raw)
        if rec.get("format") != "fsmanifest/1":
            raise RuntimeError(f"{record}: format {rec.get('format')!r}, expected 'fsmanifest/1'")
        have = sorted(str(p.relative_to(self.path)) for p in self.path.rglob("*") if p.is_file() and not p.is_symlink())
        want = rec["files"]
        if set(have) != set(want):
            extra, missing = sorted(set(have) - set(want)), sorted(set(want) - set(have))
            raise RuntimeError(f"{self.path}: files differ from {record}: unlisted {extra[:3]}, missing {missing[:3]}")
        bad = []
        for fn in have:
            p = self.path / fn
            if p.stat().st_size != want[fn]["bytes"]:
                bad.append(fn)
                continue
            s = weight_sha.get(fn) or hashlib.sha256(p.read_bytes()).hexdigest()
            if s != want[fn]["sha256"]:
                bad.append(fn)
        if bad:
            raise RuntimeError(f"{self.path}: files differ from the checksum record {record}: {bad[:3]}")
        return {"record_sha256": hashlib.sha256(raw).hexdigest(), "files": len(have)}
