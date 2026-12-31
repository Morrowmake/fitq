# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Compact ragged active-token hidden-state buffers and slice writers for ``fitq.eval``."""
from __future__ import annotations

import math
import mmap
import sys

import torch


def _batch_active_widths(n: int, s_max: int, row_lens: list[int] | None, eff_bs: int) -> list[int]:
    if row_lens is None or len(row_lens) != n:
        return [s_max] * n
    bs = max(1, int(eff_bs))
    widths: list[int] = [s_max] * n
    for b0 in range(0, n, bs):
        b1 = min(n, b0 + bs)
        b_len = min(s_max, max(int(row_lens[r]) for r in range(b0, b1)))
        for r in range(b0, b1):
            widths[r] = b_len
    return widths


def _should_compact_hidden(n: int, s_max: int, widths: list[int]) -> bool:
    """True when active-token storage saves >= 10% over a dense ``[n, s_max]`` rectangle."""
    padded = int(n) * int(s_max)
    if padded <= 0 or len(widths) != int(n):
        return False
    active = sum(int(w) for w in widths)
    return active > 0 and active * 10 <= padded * 9


class _CompactHiddenBuffer:
    """Ragged active-token hidden-state container with zero-copy ``h[r0:r1, :b_len]`` views.

    Packs only ``sum(widths)`` active tokens into one contiguous ``[sum(widths), *tail]`` tensor
    while preserving ``.shape == (n, s_max, *tail)``, ``.device``, ``.dtype``, ``.to()``,
    ``.clone()``, ``.detach()``, ``.cpu()``, and accurate ``.numel()`` / ``.nbytes`` storage sizing.
    """

    def __init__(
        self,
        n: int,
        s_max: int,
        tail_shape: tuple[int, ...],
        data: torch.Tensor,
        widths: list[int] | tuple[int, ...],
        *,
        batch_size: int = 1,
    ) -> None:
        self._n = int(n)
        self._s_max = int(s_max)
        self._tail = tuple(int(d) for d in tail_shape)
        self.shape = (self._n, self._s_max, *self._tail)
        self._data = data
        self._widths = tuple(int(w) for w in widths)
        offs = [0] * (self._n + 1)
        acc = 0
        for r, w in enumerate(self._widths):
            acc += w
            offs[r + 1] = acc
        self._offsets = tuple(offs)
        self._batch_size = max(1, int(batch_size))

    @classmethod
    def zeros(
        cls,
        n: int,
        s_max: int,
        sample: torch.Tensor,
        device: torch.device | str,
        widths: list[int] | tuple[int, ...],
        *,
        batch_size: int = 1,
    ) -> "_CompactHiddenBuffer":
        tail = tuple(int(d) for d in sample.shape[2:])
        total_toks = sum(int(w) for w in widths)
        data = torch.zeros((total_toks, *tail), dtype=sample.dtype, device=device)
        return cls(n, s_max, tail, data, widths, batch_size=batch_size)

    @property
    def device(self) -> torch.device:
        return self._data.device

    @property
    def dtype(self) -> torch.dtype:
        return self._data.dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def nbytes(self) -> int:
        return int(self._data.numel()) * int(self._data.element_size())

    def element_size(self) -> int:
        return int(self._data.element_size())

    def numel(self) -> int:
        return int(self._data.numel())

    def __len__(self) -> int:
        return self._n

    def clone(self) -> "_CompactHiddenBuffer":
        return _CompactHiddenBuffer(
            self._n, self._s_max, self._tail, self._data.clone(), self._widths, batch_size=self._batch_size,
        )

    def detach(self) -> "_CompactHiddenBuffer":
        return _CompactHiddenBuffer(
            self._n, self._s_max, self._tail, self._data.detach(), self._widths, batch_size=self._batch_size,
        )

    def cpu(self) -> "_CompactHiddenBuffer":
        return self.to("cpu")

    def to(self, *args, **kwargs) -> "_CompactHiddenBuffer":
        moved = self._data.to(*args, **kwargs)
        if moved is self._data:
            return self
        return _CompactHiddenBuffer(
            self._n, self._s_max, self._tail, moved, self._widths, batch_size=self._batch_size,
        )

    def _is_uniform_span(self, r0: int, r1: int, c1: int) -> bool:
        if r0 >= r1:
            return True
        if r1 - r0 == 1:
            return c1 <= self._widths[r0]
        w = self._widths[r0]
        if c1 > w or (self._offsets[r1] - self._offsets[r0]) != (r1 - r0) * w:
            return False
        return all(self._widths[r] == w for r in range(r0 + 1, r1))

    def write_slice_(self, r0: int, r1: int, b_len: int, src: torch.Tensor) -> None:
        if r0 >= r1 or b_len <= 0:
            return
        if self._is_uniform_span(r0, r1, b_len):
            self[r0:r1, :b_len].copy_(src)
            return
        for k, r in enumerate(range(r0, r1)):
            w = min(b_len, self._widths[r])
            if w > 0:
                off = self._offsets[r]
                self._data[off : off + w].copy_(src[k, :w])

    def _to_dense(self) -> torch.Tensor:
        dense = torch.zeros(self.shape, dtype=self.dtype, device=self.device)
        for r, w in enumerate(self._widths):
            if w > 0:
                off = self._offsets[r]
                dense[r, :w].copy_(self._data[off : off + w])
        return dense

    def __getitem__(self, key) -> torch.Tensor:
        if isinstance(key, tuple):
            if any(k is Ellipsis or k is None for k in key):
                return self._to_dense()[key]
            if len(key) == 0:
                return self._to_dense()
            if len(key) == 1:
                r_key, c_key, tail_key = key[0], slice(None), ()
            else:
                r_key, c_key, tail_key = key[0], key[1], key[2:]
        else:
            if key is Ellipsis or key is None:
                return self._to_dense()[key]
            r_key, c_key, tail_key = key, slice(None), ()

        if isinstance(r_key, int) and not isinstance(r_key, bool):
            r = r_key if r_key >= 0 else self._n + r_key
            if not (0 <= r < self._n):
                raise IndexError(f"row index {r_key} out of range for {self._n}")
            w = self._widths[r]
            off = self._offsets[r]
            if isinstance(c_key, int) and not isinstance(c_key, bool):
                c = c_key if c_key >= 0 else self._s_max + c_key
                if not (0 <= c < self._s_max):
                    raise IndexError(f"col index {c_key} out of range for {self._s_max}")
                sub = self._data[off + c] if c < w else torch.zeros(self._tail, dtype=self.dtype, device=self.device)
                return sub[tail_key] if tail_key else sub
            if isinstance(c_key, slice):
                c0, c1, cstep = c_key.indices(self._s_max)
                if cstep == 1 and (c0 >= c1 or c1 <= w):
                    sub = self._data[off:off] if c0 >= c1 else self._data[off + c0 : off + c1]
                    return sub[(slice(None), *tail_key)] if tail_key else sub
            row_full = torch.zeros((self._s_max, *self._tail), dtype=self.dtype, device=self.device)
            if w > 0:
                row_full[:w].copy_(self._data[off : off + w])
            return row_full[(c_key, *tail_key)] if tail_key else row_full[c_key]

        if isinstance(r_key, slice) and isinstance(c_key, slice):
            r0, r1, rstep = r_key.indices(self._n)
            c0, c1, cstep = c_key.indices(self._s_max)
            if rstep == 1 and cstep == 1:
                if r0 >= r1 or c0 >= c1:
                    sub = torch.empty(
                        (max(0, r1 - r0), max(0, c1 - c0), *self._tail),
                        dtype=self.dtype,
                        device=self.device,
                    )
                elif r1 - r0 == 1 and c1 <= self._widths[r0]:
                    off = self._offsets[r0]
                    sub = self._data[off + c0 : off + c1].unsqueeze(0)
                elif self._is_uniform_span(r0, r1, c1):
                    w = self._widths[r0]
                    blk = self._data[self._offsets[r0] : self._offsets[r1]].view(r1 - r0, w, *self._tail)
                    sub = blk if (c0 == 0 and c1 == w) else blk[:, c0:c1]
                else:
                    sub = torch.zeros((r1 - r0, c1 - c0, *self._tail), dtype=self.dtype, device=self.device)
                    for k, r in enumerate(range(r0, r1)):
                        w = self._widths[r]
                        hi = min(c1, w)
                        if hi > c0:
                            off = self._offsets[r]
                            sub[k, : hi - c0].copy_(self._data[off + c0 : off + hi])
                return sub[(slice(None), slice(None), *tail_key)] if tail_key else sub

        return self._to_dense()[key]


def _hidden_buffer(n, width, sample, device, lengths, *, batch_size: int | None = None, compact: bool = False):
    """Allocate eval hidden storage: compact ragged active-token storage when ``compact=True`` saves >=10%,
    else demand-zero anonymous pages for large host rectangles or dense ``torch.zeros``."""
    if compact and lengths is not None and len(lengths) == int(n) and int(n) > 0 and int(width) > 0:
        eff_bs = 1 if batch_size is None else max(1, int(batch_size))
        widths = _batch_active_widths(int(n), int(width), lengths, eff_bs)
        if _should_compact_hidden(int(n), int(width), widths):
            return _CompactHiddenBuffer.zeros(int(n), int(width), sample, device, widths, batch_size=eff_bs)

    shape = (n, width, *sample.shape[2:])
    if torch.device(device).type == "cpu" and lengths is not None and sys.platform == "linux":
        size = math.prod(shape) * sample.element_size()
        if size >= 16 << 20 and any(length < width for length in lengths):
            # frombuffer keeps the mapping alive, including through tensor views.
            pages = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            return torch.frombuffer(pages, dtype=sample.dtype).view(shape)
    return torch.zeros(shape, dtype=sample.dtype, device=device)


def _write_hidden(arch, layer, app, dst, src, in_place):
    if (in_place and dst.device.type == "cpu" and dst.shape == src.shape and dst.dtype == src.dtype
            and len(dst) == 1 and getattr(arch, "compact_history_slots", False)):
        step = layer if app is None else app
        if (arch.schedule[step][0] == layer and layer % arch.block and layer != getattr(arch, "loop", (-1,))[0]):
            before, after = arch.history_refs(step), arch.history_refs(step+1)
            before.pop("h")
            after.pop("h")
            if before == after:
                arch.history_out(dst).copy_(arch.history_out(src))
                return
    dst.copy_(src)


def _write_hidden_slice(arch, layer_idx, app, out, r0: int, r1: int, b_len: int, yb: torch.Tensor, in_place: bool) -> None:
    """Write ``yb`` into ``out[r0:r1, :b_len]``, preserving compact history fast path and non-uniform ragged writes."""
    if isinstance(out, _CompactHiddenBuffer) and not out._is_uniform_span(r0, r1, b_len):
        for k, r in enumerate(range(r0, r1)):
            w = min(b_len, out._widths[r])
            if w > 0:
                _write_hidden(arch, layer_idx, app, out[r : r + 1, :w], yb[k : k + 1, :w], False)
        return
    _write_hidden(arch, layer_idx, app, out[r0:r1, :b_len], yb, in_place)
