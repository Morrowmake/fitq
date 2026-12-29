# SPDX-License-Identifier: Apache-2.0
"""Elementwise functions of BF16 tensors as one table lookup.

A BF16 value has 65,536 bit patterns, so an elementwise function ``fn`` of a BF16 tensor is a table of 65,536
results. ``Bf16Table`` builds that table by calling ``fn`` itself on every pattern, on the device it will be
used on, and then maps a tensor through it in one pass. The result has the bits ``fn`` gives, for every input
including NaN payloads, infinities, signed zeros and subnormals, because the table is ``fn``'s own output.

``fn`` must be elementwise (the result at a position depends on the value at that position only), must not
depend on anything that changes after the table is built, and must return BF16 for BF16 input. Give each
function with its parameters its own ``Bf16Table``: the table is cached per device only, 128 KiB per device,
for as long as the ``Bf16Table`` lives. A table is built once, under a lock, and enters the cache only after
the stream that built it has finished, so other threads and CUDA streams can read it from then on.

Used on CUDA for BF16 inputs that need no gradient: a Triton kernel reads the 16-bit pattern and writes the
table entry (2 bytes in, 2 bytes out per element), and without Triton ``index_select`` with 32-bit indices
does the same in three passes. Every other input (CPU, MPS, another dtype, a tensor that requires grad)
goes through ``fn`` unchanged.
"""
from __future__ import annotations

import threading
from collections.abc import Callable

import torch

_TRITON_OK = False
try:
    import triton
    import triton.language as tl

    _TRITON_OK = True
except ImportError:
    triton = None
    tl = None

_BLOCK = 4096
_MAX_ELEMENTS = 1 << 30   # elements per launch: offsets stay inside int32


if _TRITON_OK:

    @triton.jit
    def _lookup_kernel(X_ptr, T_ptr, OUT_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(X_ptr + offs, mask=m, other=0)
        y = tl.load(T_ptr + (x.to(tl.int32) & 0xFFFF), mask=m, other=0)
        tl.store(OUT_ptr + offs, y, mask=m)


def all_patterns(device) -> torch.Tensor:
    """The 65,536 BF16 values in the order of their bit patterns read as unsigned numbers."""
    return torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16).view(torch.bfloat16)


def lookup_triton(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``table[bits(x)]`` for a CUDA BF16 tensor; ``table`` is indexed by the unsigned bit pattern."""
    bits = x.contiguous().view(torch.int16).reshape(-1)
    out = torch.empty_like(bits)
    tab = table.view(torch.int16)
    with torch.cuda.device(x.device):
        for i0 in range(0, bits.numel(), _MAX_ELEMENTS):
            src, dst = bits[i0:i0 + _MAX_ELEMENTS], out[i0:i0 + _MAX_ELEMENTS]
            n = src.numel()
            _lookup_kernel[((n + _BLOCK - 1) // _BLOCK,)](src, tab, dst, n, BLOCK=_BLOCK, num_warps=4)
    return out.view(torch.bfloat16).view(x.shape)


def lookup_torch(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``lookup_triton`` in plain PyTorch, with 32-bit indices."""
    idx = x.contiguous().view(torch.int16).reshape(-1).to(torch.int32).bitwise_and_(0xFFFF)
    return table.index_select(0, idx).view(x.shape)


class Bf16Table:
    """``fn`` with a table lookup for CUDA BF16 inputs that need no gradient (module docstring)."""

    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor]):
        self.fn = fn
        self._tables: dict[torch.device, torch.Tensor] = {}
        self._lock = threading.Lock()

    def table(self, device: torch.device) -> torch.Tensor:
        device = torch.device(device)
        tab = self._tables.get(device)
        if tab is None:
            with self._lock:
                tab = self._tables.get(device)
                if tab is None:
                    with torch.no_grad():
                        tab = self.fn(all_patterns(device))
                    if tab.dtype != torch.bfloat16 or tab.shape != (65536,):
                        raise TypeError(f"Bf16Table: the function returned {tab.dtype} {tuple(tab.shape)} for 65,536 BF16 values")
                    tab = tab.contiguous()
                    if tab.is_cuda:
                        torch.cuda.current_stream(tab.device).synchronize()   # complete before another stream can read it
                    self._tables[device] = tab
        return tab

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.bfloat16 or not x.is_cuda or x.requires_grad or x.numel() == 0:
            return self.fn(x)
        from fitq.convert.runtime.compat import triton_cuda_arch_ok
        tab = self.table(x.device)
        return lookup_triton(x, tab) if (_TRITON_OK and triton_cuda_arch_ok(x.device)) else lookup_torch(x, tab)
