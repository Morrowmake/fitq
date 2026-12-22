# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from fitq.convert.cholesky import _staged_ranges
from fitq.convert.rounding_fast import _factor_batch, _factor_flags
from fitq.convert.twosided import _Capture
from fitq.convert.twosided_batched import _InputWindow, _stack_preserve_inner_cm


@pytest.mark.parametrize("c,shared", [(5, True), (6, True), (7, True), (17, True), (17, False)])
def test_factor_window(c, shared):
    r, b, d, n = 3, 4, 16, c*16
    factors = [torch.randn(c, d, n)]*b if shared else [torch.randn(c, d, n) for _ in range(b)]
    ref = _stack_preserve_inner_cm(factors)
    win = _InputWindow(factors, r)
    assert win.buffer.size(0) == (min(c, 2*r) if shared else c)
    for wave in range(c+r-1):
        first = max(0, c-1-wave)
        count = min(r-1, wave)-max(0, wave-c+1)+1
        start = max(0, wave-r+1)*d
        v = win.view(first, count, start)
        expected = ref[first:first+count, :, :, start:].flatten(0, 1)
        assert v.stride() == expected.stride() and torch.equal(v, expected)
    if win.source is not None:
        with pytest.raises(RuntimeError):
            win.view(1, 1, 0)


def test_capture_close():
    class Quant:
        def quantize(self, w, col):
            self.last_u = w
            return w

    q = Quant()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for override in (False, True):
            if override:
                q.quantize = q.quantize
                q._capture = object()
            prior = vars(q).copy()
            cap = _Capture(q, 16, 16)
            ref = weakref.ref(cap)
            q.quantize(torch.ones(16, 16), 0)
            out = cap.u8[:]
            cap.close()
            cap.close()
            del cap
            assert ref() is None and out.sum().item() == 256
            assert all(vars(q).get(k) is prior.get(k) for k in ("quantize", "_capture"))
    finally:
        if enabled:
            gc.enable()


def test_factor_order_and_flags():
    n = 16
    buf = torch.empty(3*n*n+64)
    start = (-buf.data_ptr() % 256)//4
    u = buf[start:start+3*n*n].reshape(3, n, n).transpose(-1, -2).fill_(1)
    jobs = [(torch.randn(n, n), object(), None, str(i)) for i in range(3)]
    pre = {(id(h), 16): (torch.zeros(n).bool(), u[i], torch.eye(n)) for i, (_, h, _, _) in enumerate(jobs)}
    if start:
        # A nonzero offset is ineligible even when aligned.
        assert _factor_batch(jobs, pre, n, u.device) is None
        u = torch.frombuffer(buf.numpy(), dtype=u.dtype, offset=start*4, count=3*n*n).view(3, n, n).mT
        pre = {k: (v[0], u[i], v[2]) for i, (k, v) in enumerate(pre.items())}
    got = _factor_batch(jobs, pre, n, u.device)
    assert got.data_ptr() == u.data_ptr() and torch.equal(got, u)
    assert _factor_batch(jobs[::-1], pre, n, u.device) is None
    assert _factor_flags(jobs, pre) == [[True, True, True, False]]*3
    u[1, 0, 0] = float("nan")
    assert not _factor_flags(jobs, pre)[1][1]


@pytest.mark.parametrize("chunk", [1, 2, 4, 8])
def test_double_buffer_fences(chunk):
    source = torch.arange(11)
    inp = torch.empty(2*chunk, dtype=torch.long)
    out = torch.empty_like(inp)
    final = torch.zeros_like(source)
    pending = {}

    def upload(a, b, off):
        return SimpleNamespace(synchronize=lambda: inp[off:off+b-a].copy_(source[a:b]))

    def download(a, b, off):
        def sync():
            final[a:b].copy_(out[off:off+b-a])
            pending.pop(off)
        pending[off] = SimpleNamespace(synchronize=sync)
        return pending[off]

    for a, b in _staged_ranges(len(source), chunk, upload, download):
        off = a % len(inp)
        assert off not in pending
        out[off:off+b-a].copy_(inp[off:off+b-a]+1)
    for event in list(pending.values()):
        event.synchronize()
    assert torch.equal(final, source+1)
