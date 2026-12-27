# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""gather_mapped_rows returns exactly what plain indexing returns, and requests every page it copies from."""
from __future__ import annotations

import mmap

import numpy as np
import pytest

from fitq.convert import mapped_rows


@pytest.fixture
def table(tmp_path):
    data = np.random.default_rng(0).integers(0, 1 << 16, (20_000, 96), dtype=np.uint16)
    p = tmp_path / "table.bin"
    p.write_bytes(b"\x07" * 5130 + data.tobytes())   # not at a page or granularity boundary, as in safetensors
    return np.memmap(p, dtype=np.uint16, mode="r", offset=5130, shape=data.shape), data


@pytest.mark.parametrize("rows", [
    np.arange(20_000),
    np.unique(np.random.default_rng(1).integers(0, 20_000, 3_000)),
    np.array([0, 0, 5, 5, 19_999]),
    np.array([19_998, 19_999]),
    np.array([7]),
    np.array([], dtype=np.int64),
    np.array([9, 3, 19_999, 3]),
    np.array([-1, 4]),
], ids=["all", "sparse", "repeated", "end", "one", "none", "unsorted", "negative"])
@pytest.mark.parametrize("window", [1, 7, 1 << 16])
def test_same_rows(table, rows, window, monkeypatch):
    mm, data = table
    monkeypatch.setattr(mapped_rows, "_ROW_WINDOW", window)
    got = mapped_rows.gather_mapped_rows(mm, rows)
    assert got.dtype == data.dtype and not isinstance(got, np.memmap)
    assert np.array_equal(got, data[rows])


def test_out_of_range_still_raises(table):
    with pytest.raises(IndexError):
        mapped_rows.gather_mapped_rows(table[0], np.array([1, 20_000]))


def test_a_changed_row_is_seen(tmp_path):
    """Planted fault: one flipped bit in the file changes exactly that row of the result."""
    data = np.random.default_rng(3).integers(0, 1 << 16, (5_000, 96), dtype=np.uint16)
    bad = data.copy()
    bad[4_321, 17] ^= 1
    p = tmp_path / "table.bin"
    p.write_bytes(bad.tobytes())
    rows = np.arange(0, 5_000, 1)
    got = mapped_rows.gather_mapped_rows(np.memmap(p, dtype=np.uint16, mode="r", shape=bad.shape), rows)
    assert np.flatnonzero((got != data).any(1)).tolist() == [4_321]


@pytest.mark.skipif(not hasattr(mmap, "MADV_WILLNEED"), reason="no madvise")
def test_requests_cover_the_rows(table):
    mm, _ = table
    rows = np.unique(np.random.default_rng(2).integers(0, 20_000, 200))
    asked = []

    class Recorder:
        offset, shape, itemsize = mm.offset, mm.shape, mm.itemsize

        class _mmap:
            __len__ = lambda self: len(mm._mmap)   # noqa: E731

            def madvise(self, option, start, length):
                mm._mmap.madvise(option, start, length)   # the kernel refuses an unaligned start
                asked.append((start, start + length))

        _mmap = _mmap()

    mapped_rows._request_rows(Recorder(), rows)
    at = mm.offset % mmap.ALLOCATIONGRANULARITY
    for r in rows.tolist():
        a, b = at + r * 192, at + (r + 1) * 192
        assert any(s <= a and b <= e for s, e in asked), r
    assert sum(e - s for s, e in asked) < len(mm._mmap)


def test_gather_mapped_rows_unsorted_duplicates_and_madv_random(table):
    mm, data = table
    rng = np.random.default_rng(11)
    idx = rng.integers(0, data.shape[0], size=500, dtype=np.int64)
    idx = np.concatenate([idx, idx[:50]])  # unsorted + duplicates
    got = mapped_rows.gather_mapped_rows(mm, idx)
    assert np.array_equal(got, data[idx])

    # Verify MADV_RANDOM is issued on sparse gathers when supported by the OS
    if hasattr(mmap, "MADV_RANDOM"):
        calls: list[tuple[int, int, int]] = []
        orig_madv = mapped_rows._madvise_random_range

        def _spy(mm_obj, off, nb):
            calls.append((int(off), int(nb), len(mm_obj)))
            return orig_madv(mm_obj, off, nb)

        mapped_rows._madvise_random_range = _spy
        try:
            got2 = mapped_rows.gather_mapped_rows(mm, idx)
            assert np.array_equal(got2, data[idx])
            assert len(calls) == 1
        finally:
            mapped_rows._madvise_random_range = orig_madv


def test_gather_mmap_rows_raw_parity_and_planted_fault(tmp_path):
    data = np.random.default_rng(7).integers(0, 256, (5000, 64), dtype=np.uint8)
    offset = 1234  # unaligned safetensors-like offset
    p = tmp_path / "raw_table.bin"
    p.write_bytes(b"\x00" * offset + data.tobytes() + b"\x00" * 16)

    idx = np.array([4999, 10, 2500, 10, 0, 4999, 123], dtype=np.int64)
    with open(p, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            got = mapped_rows.gather_mmap_rows_raw(mm, offset, data.shape[0], data.shape[1], idx)
            assert np.array_equal(got, data[idx])
            assert mapped_rows.gather_mmap_rows_raw(mm, offset, data.shape[0], data.shape[1], np.array([], dtype=np.int64)).shape == (0, 64)

            # Planted fault: shifting offset by 1 byte must break parity
            bad = mapped_rows.gather_mmap_rows_raw(mm, offset + 1, data.shape[0], data.shape[1], idx)
            assert not np.array_equal(bad, data[idx])


def test_heal_multi_table_per_shard_cap_avoids_cross_table_eviction():
    """Splitting HxTableRowCache per_shard_cap_bytes across 2 tables prevents L01/L14 mutual eviction."""
    import torch
    from fitq.eval_weights import HxTableRowCache

    class _FakeHx:
        def entry(self, name):
            return {"shape": [1000, 16]}

        def table_rows(self, name, idx):
            base = 1.0 if "L1" in name else 2.0
            return torch.full((len(idx), 16), base, dtype=torch.float32)

    # Budget = 640 bytes -> 20 BF16 rows of width 16 (32 B/row); split = 10 rows per table
    cache = HxTableRowCache(_FakeHx(), dtype=torch.bfloat16, max_bytes=640, per_shard_cap_bytes=320)
    ids_a = np.arange(0, 12, dtype=np.int64)
    ids_b = np.arange(0, 12, dtype=np.int64)
    cache.fetch("L1.engram", ids_a)
    cache.fetch("L14.engram", ids_b)
    assert cache.evictions == 0
    assert set(cache._entries.keys()) == {"L1.engram", "L14.engram"}

    # Planted contrast: without per_shard_cap_bytes, L14 evicts L1 completely
    unbounded_shard = HxTableRowCache(_FakeHx(), dtype=torch.bfloat16, max_bytes=640, per_shard_cap_bytes=None)
    unbounded_shard.fetch("L1.engram", np.arange(0, 15, dtype=np.int64))
    unbounded_shard.fetch("L14.engram", np.arange(0, 15, dtype=np.int64))
    assert unbounded_shard.evictions >= 1
    assert "L1.engram" not in unbounded_shard._entries
