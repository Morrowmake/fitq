# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Bounded-memory single-pass cache for encoded vision-tower records across assembly plan & put passes."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
from typing import Any, Sequence

import torch

from fitq.format.header import HxFormatError, Names
from fitq.format.writer import PrepackedRecord, _part_nbytes, _part_view, pack_record

_DEFAULT_MAX_RAM_BYTES = 1 << 30  # 1 GiB cap before spilling to disk


def _resolve_vision_cache_ram_cap(max_ram_bytes: int | None) -> int:
    if max_ram_bytes is not None:
        return max(0, int(max_ram_bytes))
    raw = os.environ.get("FITQ_VISION_CACHE_MAX_RAM_BYTES")
    if raw is not None and raw.strip() != "":
        try:
            val = int(raw.strip())
        except ValueError as e:
            raise HxFormatError(f"invalid FITQ_VISION_CACHE_MAX_RAM_BYTES={raw!r}") from e
        if val < 0:
            raise HxFormatError(f"FITQ_VISION_CACHE_MAX_RAM_BYTES must be >= 0, got {val}")
        return val
    try:
        from fitq.convert.runner import available_host_ram_bytes
        avail = int(available_host_ram_bytes())
        if avail > 0:
            return min(_DEFAULT_MAX_RAM_BYTES, max(64 << 20, avail // 8))
    except Exception:
        pass
    return 512 << 20


def _records_nbytes(recs: Sequence[PrepackedRecord]) -> int:
    return sum(_part_nbytes(v) for rec in recs for v in rec.parts.values())


def _verify_cached_records(
    key: str,
    recs: Sequence[PrepackedRecord],
    expected: list[tuple[str, str]],
    *,
    verify_bytes: bool,
) -> None:
    if len(recs) != len(expected):
        raise HxFormatError(f"{key}: cached vision record count {len(recs)} != expected {len(expected)}")
    for rec, (want_name, want_sha) in zip(recs, expected, strict=True):
        if not isinstance(rec, PrepackedRecord):
            raise HxFormatError(f"{key}: expected cached PrepackedRecord, got {type(rec).__name__}")
        if rec.name != want_name or rec.sha256 != want_sha:
            raise HxFormatError(
                f"{key}: cached vision record mismatch ({rec.name!r}/{rec.sha256!r} != {want_name!r}/{want_sha!r})"
            )
        if verify_bytes:
            h = hashlib.sha256()
            for pk in sorted(rec.parts):
                h.update(_part_view(rec.parts[pk]))
            got_sha = h.hexdigest()
            if got_sha != want_sha:
                raise HxFormatError(
                    f"{rec.name}: cached vision payload sha256 mismatch ({got_sha} != {want_sha})"
                )


class VisionRecordCache:
    """Cache prepacked vision-tower records from Pass 1 (plan) for reuse in Pass 2 (put).

    Keeps encoded ``PrepackedRecord`` lists in host RAM up to ``max_ram_bytes`` and transparently
    spills overflow entries to ``spill_dir`` (created lazily only if needed), verifying integrity
    before returning cached payloads and cleaning up all resources on :meth:`close`.
    """

    def __init__(
        self,
        names: Names,
        *,
        max_ram_bytes: int | None = None,
        spill_dir: Path | None = None,
    ):
        self.names = names
        self.max_ram_bytes = _resolve_vision_cache_ram_cap(max_ram_bytes)
        self.spill_dir = Path(spill_dir) if spill_dir is not None else None
        self._mem: dict[str, tuple[list[PrepackedRecord], int]] = {}
        self._disk: dict[str, Path] = {}
        self._expected: dict[str, list[tuple[str, str]]] = {}
        self._ram_used: int = 0
        self._spill_seq: int = 0
        self._spill_created: bool = False

    def __contains__(self, key: str) -> bool:
        return key in self._expected

    @property
    def ram_bytes(self) -> int:
        return self._ram_used

    @property
    def spilled_count(self) -> int:
        return len(self._disk)

    def store(self, key: str, raw_records: Sequence[Any]) -> list[PrepackedRecord]:
        """Pack ``raw_records`` once, store in RAM (or spill to disk if over cap), and return them."""
        if key in self._expected:
            raise HxFormatError(f"{key}: vision record cached twice")
        packed = [pack_record(r, self.names) for r in raw_records]
        expected = [(r.name, r.sha256) for r in packed]
        nbytes = _records_nbytes(packed)
        self._expected[key] = expected
        if self.spill_dir is None or (self._ram_used + nbytes <= self.max_ram_bytes):
            self._mem[key] = (packed, nbytes)
            self._ram_used += nbytes
        else:
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            self._spill_created = True
            spill_path = self.spill_dir / f"v{self._spill_seq:06d}.pt"
            self._spill_seq += 1
            tmp = spill_path.with_name(f".{spill_path.name}.{os.getpid()}.tmp")
            try:
                torch.save(packed, tmp)
                os.replace(tmp, spill_path)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            self._disk[key] = spill_path
        return packed

    def get(
        self,
        key: str,
        *,
        verify_bytes: bool = False,
        consume: bool = False,
    ) -> list[PrepackedRecord]:
        """Retrieve cached vision records, checking metadata and (when required) SHA-256 bytes."""
        if key not in self._expected:
            raise HxFormatError(f"{key}: missing from vision record cache")
        expected = self._expected[key]
        if key in self._mem:
            if consume:
                recs, nbytes = self._mem.pop(key)
                self._ram_used = max(0, self._ram_used - nbytes)
                self._expected.pop(key, None)
            else:
                recs, _ = self._mem[key]
            _verify_cached_records(key, recs, expected, verify_bytes=verify_bytes)
            return recs
        spill_path = self._disk.get(key)
        if spill_path is None or not spill_path.is_file():
            raise HxFormatError(f"{key}: missing spilled vision cache file {spill_path}")
        recs = torch.load(spill_path, map_location="cpu", weights_only=False)
        if not isinstance(recs, list):
            raise HxFormatError(f"{key}: corrupt spilled vision cache payload")
        _verify_cached_records(key, recs, expected, verify_bytes=True)
        if consume:
            self._disk.pop(key, None)
            self._expected.pop(key, None)
            spill_path.unlink(missing_ok=True)
        return recs

    def close(self) -> None:
        """Release all cached RAM and remove any temporary spill directory."""
        self._mem.clear()
        self._expected.clear()
        self._ram_used = 0
        for p in list(self._disk.values()):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        self._disk.clear()
        if self._spill_created and self.spill_dir is not None and self.spill_dir.is_dir():
            shutil.rmtree(self.spill_dir, ignore_errors=True)
            self._spill_created = False


VISION_SHARDS_INDEX = "index.json"
_VISION_CHUNK_SIZE = 4


def collect_sharded_vision_names(arch: Any, st: Any, a: Any) -> list[str]:
    """Return sorted 2D ``.weight`` vision tensor names eligible for multi-GPU trellis pre-quantization."""
    mode = str(getattr(a, "vision", "exact") or "exact")
    if mode in ("exact", "omit", "int8", "plain8", "int8row"):
        return []
    out: list[str] = []
    for k in sorted(getattr(arch.ck, "map", ())):
        role, kind = st.classify(k)
        if role == "vision" and kind == "exact" and k.endswith(".weight"):
            out.append(k)
    return out


def _build_vision_rots(a: Any, dev: Any):
    from fitq.format.hadamard import DEFAULT_ROT_IN_MAX_20, Rotations

    vdev = dev if dev is not None else (
        a.device
        if getattr(a, "device", None) in ("cpu", "cuda", "mps") or str(getattr(a, "device", "")).startswith("cuda:")
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    return Rotations(int(getattr(a, "seed", 0)), vdev, DEFAULT_ROT_IN_MAX_20, None)


def _encode_vision_chunk(arch: Any, a: Any, names: list[str], rots: Any) -> dict[str, list[Any]]:
    from fitq.convert.cli_args import effective_starts, vision_records

    starts = effective_starts(a)
    mode = str(a.vision)
    out: dict[str, list[Any]] = {}
    with torch.no_grad():
        for k in names:
            out[k] = vision_records(k, arch.ck.get(k), mode, rots=rots, starts=starts)
    return out


@torch.no_grad()
def work_vision_chunks(arch: Any, a: Any, store: Any, vision_cap_dir: Path | str, sig: str, log, dev: Any = None, who: str = "worker") -> bool:
    """Card worker helper: claim and encode open vision tensor chunks posted under ``vision_cap_dir``."""
    import json
    import time

    from fitq.convert.runtime.workers import is_claimable

    d = Path(vision_cap_dir)
    mp = d / "manifest.json"
    if not mp.is_file():
        return False
    try:
        man = json.loads(mp.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if man.get("sig") != sig:
        return False
    chunks: dict[str, list[str]] = man.get("chunks") or {}
    keys = list(man.get("keys") or chunks.keys())
    open_keys = [k for k in keys if is_claimable(store.dir / f"{k}.claim", store.dir / f"{k}.pt")]
    if not open_keys:
        return False
    rots = _build_vision_rots(a, dev)
    did = False
    try:
        for key in open_keys:
            if not mp.is_file():
                break
            if (store.dir / f"{key}.pt").exists():
                continue
            if not store.claim(key) or (store.dir / f"{key}.pt").exists():
                continue
            t0 = time.time()
            store.before()
            got = _encode_vision_chunk(arch, a, chunks[key], rots)
            store.save(key, got)
            log(f"{who}: VISION chunk {key} ({len(chunks[key])} tensors, {time.time() - t0:.1f}s)")
            did = True
    finally:
        del rots
        if dev is not None and str(dev).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return did


@torch.no_grad()
def prequantize_vision_sharded(
    arch: Any,
    st: Any,
    a: Any,
    store: Any,
    vision_cap_dir: Path | str,
    sig: str,
    log,
    *,
    dev: Any = None,
    chunk_size: int = _VISION_CHUNK_SIZE,
) -> Path | None:
    """Lead coordinator: shard packed vision-tower encoding across all live worker GPUs before ``phase=write``."""
    import json
    import time

    from fitq.convert.runtime.atomic import atomic_write_json

    names = collect_sharded_vision_names(arch, st, a)
    if len(names) <= 1:
        return None
    cs = max(1, int(chunk_size))
    chunks: dict[str, list[str]] = {}
    keys: list[str] = []
    for idx, i0 in enumerate(range(0, len(names), cs)):
        key = f"v{idx:05d}"
        keys.append(key)
        chunks[key] = names[i0 : i0 + cs]

    idx_path = store.dir / VISION_SHARDS_INDEX
    if idx_path.is_file():
        try:
            old = json.loads(idx_path.read_text())
            if old.get("sig") == sig and old.get("mode") == str(a.vision) and all(
                (store.dir / f"{k}.pt").is_file() for k in keys
            ):
                return store.dir
        except (OSError, json.JSONDecodeError):
            pass

    t_all = time.time()
    vcap = Path(vision_cap_dir)
    vcap.mkdir(parents=True, exist_ok=True)
    atomic_write_json(vcap / "manifest.json", {"sig": sig, "mode": str(a.vision), "keys": keys, "chunks": chunks})
    rots = _build_vision_rots(a, dev)
    claim = getattr(store, "claim", None)
    deferred: list[str] = []
    try:
        for key in keys:
            if (store.dir / f"{key}.pt").exists():
                continue
            if claim is not None:
                if claim(key) and not (store.dir / f"{key}.pt").exists():
                    store.before()
                    store.save(key, _encode_vision_chunk(arch, a, chunks[key], rots))
                else:
                    deferred.append(key)
            else:
                store.before()
                store.save(key, _encode_vision_chunk(arch, a, chunks[key], rots))
        for key in deferred:
            got_list = store.wait(key, [key], poll_sec=0.5)
            if got_list is None:
                store.before()
                store.save(key, _encode_vision_chunk(arch, a, chunks[key], rots))
    finally:
        shutil.rmtree(vcap, ignore_errors=True)
        del rots
        if dev is not None and str(dev).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    name_to_key = {k: ck for ck, ks in chunks.items() for k in ks}
    atomic_write_json(idx_path, {"sig": sig, "mode": str(a.vision), "tensors": name_to_key})
    log(f"  vision ({a.vision}): {len(names)} tensors encoded across workers in {time.time() - t_all:.1f}s")
    return store.dir


class PreQuantizedVisionIndex:
    """Lazy reader for vision tensors pre-encoded into ``work/layers/VISION.parts``."""

    def __init__(self, parts_dir: Path | str, *, sig: str, mode: str):
        import json

        self.dir = Path(parts_dir)
        self._map: dict[str, str] = {}
        self._loaded: dict[str, dict[str, list[Any]]] = {}
        idx_p = self.dir / VISION_SHARDS_INDEX
        if idx_p.is_file():
            try:
                doc = json.loads(idx_p.read_text())
                if doc.get("sig") == sig and doc.get("mode") == str(mode):
                    self._map = dict(doc.get("tensors") or {})
            except (OSError, json.JSONDecodeError):
                self._map = {}

    def pop(self, name: str) -> list[Any] | None:
        key = self._map.pop(name, None)
        if key is None:
            return None
        bucket = self._loaded.get(key)
        if bucket is None:
            p = self.dir / f"{key}.pt"
            if not p.is_file():
                return None
            bucket = torch.load(p, map_location="cpu", weights_only=False)
            self._loaded[key] = bucket
        recs = bucket.pop(name, None)
        if not bucket:
            self._loaded.pop(key, None)
        return recs

    def close(self) -> None:
        self._loaded.clear()
        self._map.clear()
