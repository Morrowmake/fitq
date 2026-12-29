# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Reading selected rows of a memory-mapped table with the pages requested ahead of the copy."""
from __future__ import annotations

import mmap
import os

import numpy as np

_ROW_WINDOW = 1 << 16   # rows gathered at a time; the next window's pages are requested meanwhile
_ROW_PAGE_GAP = 4       # needed pages at most this many pages apart are requested in one range


def _madvise_random_range(mm_obj: mmap.mmap, byte_offset: int, byte_len: int) -> None:
    """Disable kernel sequential readahead on sparse random table gathers (page-aligned)."""
    if not hasattr(mmap, "MADV_RANDOM") or not hasattr(mm_obj, "madvise"):
        return
    try:
        page = mmap.PAGESIZE
        size = len(mm_obj)
        s = (int(byte_offset) // page) * page
        e = min(size, ((int(byte_offset) + int(byte_len) + page - 1) // page) * page)
        if e > s:
            mm_obj.madvise(mmap.MADV_RANDOM, s, e - s)
    except OSError:
        pass


def _request_rows_raw(mm_obj: mmap.mmap, at: int, row_b: int, rows: np.ndarray) -> None:
    """Ask the kernel to read the pages of ``rows`` (sorted) in the background, neighbouring pages in one range."""
    if not rows.size or row_b <= 0:
        return
    page = mmap.PAGESIZE
    first = (at + rows * row_b) // page
    last = (at + (rows + 1) * row_b - 1) // page
    cut = np.flatnonzero(first[1:] > last[:-1] + 1 + _ROW_PAGE_GAP) + 1
    starts, ends = first[np.r_[0, cut]], last[np.r_[cut, rows.size] - 1] + 1
    size = len(mm_obj)
    for s, e in zip((starts * page).tolist(), (ends * page).tolist()):
        mm_obj.madvise(mmap.MADV_WILLNEED, s, min(e, size) - s)


def _request_rows(mm: np.memmap, rows: np.ndarray) -> None:
    """Ask the kernel to read the pages of ``rows`` (sorted) in the background, neighbouring pages in one range."""
    if not rows.size:
        return
    row_b = mm.shape[1] * mm.itemsize
    at = mm.offset % mmap.ALLOCATIONGRANULARITY   # np.memmap maps from the granularity boundary below its offset
    _request_rows_raw(mm._mmap, at, row_b, rows)


def gather_mapped_rows(mm: np.memmap, rows: np.ndarray) -> np.ndarray:
    """``np.array(mm[rows])`` for a 2-D file map, with MADV_RANDOM + MADV_WILLNEED pipelined a window ahead.

    Plain indexing waits for one page fault after another and triggers default sequential readahead on every random
    row. Unsorted or duplicate indices are deduplicated and sorted internally, then scattered back in exact order.
    """
    rows = np.asarray(rows)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or rows.size < 2
            or not isinstance(mm, np.memmap) or getattr(mm, "_mmap", None) is None
            or not hasattr(mmap, "MADV_WILLNEED")):
        return np.array(mm[rows])
    rows_i64 = rows.astype(np.int64, copy=False)
    if int(rows_i64.min()) < 0 or int(rows_i64.max()) >= mm.shape[0]:
        return np.array(mm[rows])
    inv: np.ndarray | None = None
    if bool((rows_i64[1:] < rows_i64[:-1]).any()):
        rows_sorted, inv = np.unique(rows_i64, return_inverse=True)
    else:
        rows_sorted = rows_i64
    row_b = int(mm.shape[1]) * int(mm.itemsize)
    at = mm.offset % mmap.ALLOCATIONGRANULARITY
    total_b = int(mm.shape[0]) * row_b
    if rows_sorted.size * row_b * 4 < total_b:
        _madvise_random_range(mm._mmap, at, total_b)
    out = np.empty((rows_sorted.size, mm.shape[1]), mm.dtype)
    _request_rows_raw(mm._mmap, at, row_b, rows_sorted[:_ROW_WINDOW])
    for k in range(0, rows_sorted.size, _ROW_WINDOW):
        _request_rows_raw(mm._mmap, at, row_b, rows_sorted[k + _ROW_WINDOW:k + 2 * _ROW_WINDOW])
        out[k:k + _ROW_WINDOW] = mm[rows_sorted[k:k + _ROW_WINDOW]]
    return out[inv] if inv is not None else out


def _drop_rows_raw(
    mm_obj: mmap.mmap,
    at: int,
    row_b: int,
    rows: np.ndarray,
    *,
    fd: int | None = None,
) -> None:
    """Best-effort ``MADV_DONTNEED`` + ``POSIX_FADV_DONTNEED`` on pages just gathered from huge sparse tables.

    On Linux, ``MADV_DONTNEED`` on a file-backed mmap only unmaps process PTEs and leaves clean pages in
    the kernel page cache; following it with ``posix_fadvise(POSIX_FADV_DONTNEED)`` actually evicts them.
    """
    if not rows.size or row_b <= 0 or not hasattr(mmap, "MADV_DONTNEED") or not hasattr(mm_obj, "madvise"):
        return
    page = mmap.PAGESIZE
    first = (at + rows * row_b) // page
    last = (at + (rows + 1) * row_b - 1) // page
    cut = np.flatnonzero(first[1:] > last[:-1] + 1 + _ROW_PAGE_GAP) + 1
    starts, ends = first[np.r_[0, cut]], last[np.r_[cut, rows.size] - 1] + 1
    size = len(mm_obj)
    has_fadvise = fd is not None and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
    for s, e in zip((starts * page).tolist(), (ends * page).tolist()):
        e_cap = min(e, size)
        if e_cap > s:
            length = e_cap - s
            try:
                mm_obj.madvise(mmap.MADV_DONTNEED, s, length)
            except OSError:
                pass
            if has_fadvise:
                try:
                    os.posix_fadvise(int(fd), s, length, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass


def gather_mmap_rows_raw(
    mm_obj,
    byte_offset: int,
    n_rows: int,
    row_bytes: int,
    rows: np.ndarray,
    *,
    fd: int | None = None,
) -> np.ndarray:
    """Gather ``rows`` from raw ``mmap.mmap`` slice ``[byte_offset, byte_offset + n_rows * row_bytes)`` as uint8 [M, row_bytes]."""
    rows_i64 = np.asarray(rows, dtype=np.int64).reshape(-1)
    if rows_i64.size == 0:
        return np.empty((0, int(row_bytes)), dtype=np.uint8)
    base = np.frombuffer(mm_obj, np.uint8, int(n_rows) * int(row_bytes), int(byte_offset)).reshape(
        int(n_rows), int(row_bytes)
    )
    if (rows_i64.size < 2 or not isinstance(mm_obj, mmap.mmap)
            or not hasattr(mmap, "MADV_WILLNEED") or not hasattr(mm_obj, "madvise")):
        return np.ascontiguousarray(base[rows_i64])
    if int(rows_i64.min()) < 0 or int(rows_i64.max()) >= int(n_rows):
        return np.ascontiguousarray(base[rows_i64])
    inv: np.ndarray | None = None
    if bool((rows_i64[1:] < rows_i64[:-1]).any()):
        rows_sorted, inv = np.unique(rows_i64, return_inverse=True)
    else:
        rows_sorted = rows_i64
    total_b = int(n_rows) * int(row_bytes)
    if rows_sorted.size * int(row_bytes) * 4 < total_b:
        _madvise_random_range(mm_obj, int(byte_offset), total_b)
    drop_after = os.environ.get("FITQ_HEAL_DROP_READ_CACHE", "").strip().lower() in ("1", "true", "yes", "on")
    out = np.empty((rows_sorted.size, int(row_bytes)), dtype=np.uint8)
    _request_rows_raw(mm_obj, int(byte_offset), int(row_bytes), rows_sorted[:_ROW_WINDOW])
    for k in range(0, rows_sorted.size, _ROW_WINDOW):
        _request_rows_raw(mm_obj, int(byte_offset), int(row_bytes), rows_sorted[k + _ROW_WINDOW:k + 2 * _ROW_WINDOW])
        win = rows_sorted[k:k + _ROW_WINDOW]
        out[k:k + _ROW_WINDOW] = base[win]
        if drop_after:
            _drop_rows_raw(mm_obj, int(byte_offset), int(row_bytes), win, fd=fd)
    return np.ascontiguousarray(out[inv]) if inv is not None else out
