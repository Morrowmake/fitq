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


def read_header(f) -> dict:
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    for v in h.values():
        v["base"] = 8 + n
    return h


def _fadvise_dontneed_fd(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


class Checkpoint:
    """Tensor access by name over the safetensors shards of a model directory (index file or plain shards)."""

    def __init__(self, path):
        raw_path = Path(path)
        if raw_path.is_file() and raw_path.suffix == ".safetensors":
            self.path = raw_path.parent
            self.map = {k: raw_path.name for k in read_header(raw_path)}
        else:
            self.path = raw_path
            idx = self.path / "model.safetensors.index.json"
            if idx.exists():
                self.map = json.loads(idx.read_text())["weight_map"]
            else:
                self.map = {}
                for f in sorted(self.path.glob("*.safetensors")):
                    for k in read_header(f):
                        self.map[k] = f.name
        if not self.map:
            raise FileNotFoundError(f"{raw_path}: no safetensors tensors found")
        self._headers: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.drop_read_cache: bool = False
        from fitq.format.blockfp import discover_sources, quant_groups
        groups = quant_groups(self.path)
        self.blocks: dict = {}       # block-scaled weight name -> fitq.format.blockfp.BlockSource
        self.companions: dict = {}   # their companion tensors -> file (hidden from map)
        has_qcfg = bool(groups)
        if not has_qcfg:
            has_qcfg = any(
                k.endswith((
                    ".weight_scale", "_weight_scale", ".weight_scale_2", "_weight_scale_2",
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
                for k, v in self._header(fn).items():
                    if self.map.get(k) == fn:
                        hdrs[k] = dict(v, file=str(self.path / fn))
            self.blocks, comp = discover_sources(hdrs, self.path)
            self.companions = {k: self.map.pop(k) for k in sorted(comp)}

    def _header(self, fn: str) -> dict:
        with self._lock:
            if fn not in self._headers:
                self._headers[fn] = read_header(self.path / fn)
        return self._headers[fn]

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

    def memmap(self, name: str) -> np.ndarray:
        if name in self.blocks:
            raise TypeError(f"{name}: a block-scaled weight has no plain map (get() decodes it, blockfp() its bytes)")
        h = self.info(name)
        a, _ = h["data_offsets"]
        return np.memmap(self.path / self.map[name], dtype=_NP[self.dtype(name)], mode="r", offset=h["base"] + a,
                         shape=tuple(h["shape"]))

    def get(self, name: str) -> torch.Tensor:
        """Host copy in its torch dtype (as shipped); a block-scaled weight: its fp32 values (fitq.format.blockfp)."""
        if name in self.blocks:
            return torch.from_numpy(self.blocks[name].all_values())
        dt = self.dtype(name)
        t = torch.from_numpy(np.array(self.memmap(name)))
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
        return t.view(torch.bfloat16) if dt == "BF16" else t

    raw = get

    PIECE = 64 << 20   # bytes per read call of get_many

    def get_many(self, names, pool) -> list[torch.Tensor]:
        """get() of every name (the same tensors, byte for byte): each tensor's byte range read in PIECE-byte pieces by
        the threads of `pool` (os.preadv straight into the result array; the GIL is released while a piece is read),
        so a cold read keeps several requests in flight instead of one thread of page faults."""
        out, jobs, fds = [], [], {}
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
                a, b = h["data_offsets"]
                arr = np.empty(tuple(h["shape"]), dtype=_NP[self.dtype(n)])
                flat = arr.reshape(-1).view(np.uint8)
                if flat.nbytes != b - a:
                    raise ValueError(f"{n}: {b - a} bytes in the file, {flat.nbytes} for its dtype and shape")
                fn = self.path / self.map[n]
                if fn not in fds:
                    fds[fn] = os.open(fn, os.O_RDONLY)
                jobs += [(fds[fn], flat, s, min(b - a, s + self.PIECE), h["base"] + a, fn, n)
                         for s in range(0, b - a, self.PIECE)]
                out.append((n, arr))

            def piece(j):
                fd, flat, s, e, off, fn, n = j
                mv, got = memoryview(flat[s:e]), 0
                while got < e - s:
                    k = os.preadv(fd, [mv[got:]], off + s + got)
                    if k <= 0:
                        raise OSError(f"{fn}: short read of tensor {n} at file byte {off + s + got}")
                    got += k

            list(pool.map(piece, jobs)) if pool is not None else list(map(piece, jobs))
        finally:
            drop_rc = bool(getattr(self, "drop_read_cache", False))
            for fd in fds.values():
                if drop_rc:
                    _fadvise_dontneed_fd(fd)
                os.close(fd)
        return [torch.from_numpy(arr).view(torch.bfloat16) if self.dtype(n) == "BF16" else torch.from_numpy(arr)
                for n, arr in out]

    def drop_page_cache(self, files: list[str] | None = None) -> None:
        """Best-effort ``POSIX_FADV_DONTNEED`` hint across safetensors shards so read-once weights don't bloat page cache."""
        if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
            return
        targets = self.files() if files is None else list(files)
        for fn in targets:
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
