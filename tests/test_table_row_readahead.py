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
