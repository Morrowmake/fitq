# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Reading selected rows of a memory-mapped table with the pages requested ahead of the copy."""
from __future__ import annotations

import mmap

import numpy as np

_ROW_WINDOW = 1 << 16   # rows gathered at a time; the next window's pages are requested meanwhile
_ROW_PAGE_GAP = 4       # needed pages at most this many pages apart are requested in one range


def _request_rows(mm: np.memmap, rows: np.ndarray) -> None:
    """Ask the kernel to read the pages of ``rows`` (sorted) in the background, neighbouring pages in one range."""
    if not rows.size:
        return
    page, row_b = mmap.PAGESIZE, mm.shape[1] * mm.itemsize
    at = mm.offset % mmap.ALLOCATIONGRANULARITY   # np.memmap maps from the granularity boundary below its offset
    first, last = (at + rows * row_b) // page, (at + (rows + 1) * row_b - 1) // page
    cut = np.flatnonzero(first[1:] > last[:-1] + 1 + _ROW_PAGE_GAP) + 1
    starts, ends = first[np.r_[0, cut]], last[np.r_[cut, rows.size] - 1] + 1
    size = len(mm._mmap)
    for s, e in zip((starts * page).tolist(), (ends * page).tolist()):
        mm._mmap.madvise(mmap.MADV_WILLNEED, s, min(e, size) - s)


def gather_mapped_rows(mm: np.memmap, rows: np.ndarray) -> np.ndarray:
    """``np.array(mm[rows])`` for a 2-D file map, with the pages requested a window ahead of the copy.

    Plain indexing waits for one page fault after another. The copy is the same indexing, so the values are the same;
    at most two windows are requested and not yet copied. Unsorted rows, and systems without madvise, are read plainly.
    """
    rows = np.asarray(rows)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or rows.size < 2 or not hasattr(mmap, "MADV_WILLNEED")
            or rows[0] < 0 or rows[-1] >= mm.shape[0] or bool((rows[1:] < rows[:-1]).any())):
        return np.array(mm[rows])
    rows = rows.astype(np.int64, copy=False)
    out = np.empty((rows.size, mm.shape[1]), mm.dtype)
    _request_rows(mm, rows[:_ROW_WINDOW])
    for k in range(0, rows.size, _ROW_WINDOW):
        _request_rows(mm, rows[k + _ROW_WINDOW:k + 2 * _ROW_WINDOW])
        out[k:k + _ROW_WINDOW] = mm[rows[k:k + _ROW_WINDOW]]
    return out
