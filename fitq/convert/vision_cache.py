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
