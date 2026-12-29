# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for stream-mode fitq heal page-cache eviction (POSIX_FADV_DONTNEED) and chunk prefetch."""
from __future__ import annotations

import mmap
import os
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_copy_part_into_bit_exact_and_planted_size_fault(tmp_path: Path):
    """HxFile._copy_part_into matches _raw bit-for-bit and fails loudly on mismatched buffer size."""
    from fitq.format.reader import HxFile
    from tests.test_heal_low_ram import _build_tiny_moe_mixed_pair

    _orig_dir, quant_dir, _tcache = _build_tiny_moe_mixed_pair(tmp_path)
    with HxFile(quant_dir, device="cpu") as hx:
        packed_tns = [tn for tn, ent in hx.tensors.items() if ent.get("kind") == "packed"]
        assert packed_tns
        for tn in packed_tns[:8]:
            ref = hx._raw(tn, "streams")
            dst = np.empty_like(ref)
            hx._copy_part_into(tn, "streams", dst)
            assert np.array_equal(dst, ref)

        # Planted fault: wrong destination buffer size MUST raise ValueError
        tn0 = packed_tns[0]
        ref0 = hx._raw(tn0, "streams")
        bad_dst = np.empty(ref0.size - 1, dtype=np.uint8)
        with pytest.raises(ValueError, match="dst size"):
            hx._copy_part_into(tn0, "streams", bad_dst)


def test_drop_layer_streams_cache_invokes_posix_fadvise(tmp_path: Path, monkeypatch):
    """drop_layer_streams_cache invokes POSIX_FADV_DONTNEED strictly on interior pages of the target layer."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        pytest.skip("posix_fadvise unavailable")
    from fitq.format.reader import HxFile
    from tests.test_heal_low_ram import _build_tiny_moe_mixed_pair

    _orig_dir, quant_dir, _tcache = _build_tiny_moe_mixed_pair(tmp_path)
    calls: list[tuple[int, int, int, int]] = []

    def _rec(fd, offset, length, advice):
        calls.append((fd, offset, length, advice))

    monkeypatch.setattr(os, "posix_fadvise", _rec)
    with HxFile(quant_dir, device="cpu") as hx:
        packed_tns = [tn for tn, ent in hx.tensors.items() if ent.get("kind") == "packed"]
        hx._prefetch_parts(packed_tns[:8], "streams")
        advised = hx.drop_layer_streams_cache(0)
        assert advised > 0
        assert len(calls) >= 1
        assert all(c[3] == os.POSIX_FADV_DONTNEED for c in calls)
        assert sum(c[2] for c in calls) == advised
        # Reads remain bit-exact after cache eviction
        for tn in packed_tns[:4]:
            ref = hx._raw(tn, "streams")
            dst = np.empty_like(ref)
            hx._copy_part_into(tn, "streams", dst)
            assert np.array_equal(dst, ref)
        # Unknown layer must advise 0 bytes
        assert hx.drop_layer_streams_cache(99) == 0


def test_gather_mmap_rows_raw_drops_page_cache_when_enabled(tmp_path: Path, monkeypatch):
    """gather_mmap_rows_raw invokes POSIX_FADV_DONTNEED when FITQ_HEAL_DROP_READ_CACHE=1 and fd is passed."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        pytest.skip("posix_fadvise unavailable")
    from fitq.convert.mapped_rows import gather_mmap_rows_raw

    calls: list[tuple[int, int, int, int]] = []

    def _rec(fd, offset, length, advice):
        calls.append((fd, offset, length, advice))

    monkeypatch.setattr(os, "posix_fadvise", _rec)
    monkeypatch.setenv("FITQ_HEAL_DROP_READ_CACHE", "1")
    row_b = mmap.PAGESIZE
    n_rows = 8
    raw = np.arange(n_rows * row_b, dtype=np.uint8).reshape(n_rows, row_b)
    p = tmp_path / "table.bin"
    p.write_bytes(raw.tobytes())

    idx = np.array([5, 2, 2, 6], dtype=np.int64)
    with open(p, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            got = gather_mmap_rows_raw(mm, 0, n_rows, row_b, idx, fd=f.fileno())
    assert np.array_equal(got, raw[idx])
    assert len(calls) >= 1
    assert all(c[3] == os.POSIX_FADV_DONTNEED for c in calls)
