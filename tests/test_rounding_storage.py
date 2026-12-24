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


def test_borrowed_expert_stats():
    from fitq.convert.capture import expert_hessians
    from fitq.convert.expert_batch import _symmetric_stack

    storage = torch.randn(5*16*16+64)
    off = (-storage.data_ptr() % 256)//4
    x = storage[off:off+5*256].view(5, 16, 16)
    src = dict(R=x, Rd=x, Ad=x, Hall=x[0], gbar=torch.rand(5), n=torch.arange(5))
    before = x.clone()
    for pos in ([1, 2], [1, 3], [1, 1], [3, 2], [-1]):
        for down in (True, False):
            args = (src, pos, down, .01, 32, "cpu")
            ref, _ = expert_hessians(*args)
            got, r = expert_hessians(*args, borrow=True)
            assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
            assert (r.data_ptr() == x[1].data_ptr()) == (pos == [1, 2])
    assert torch.equal(before, x)
    h = [x[0], x[2].T.double(), x[1].bfloat16()]
    h.extend(h[:2])
    ref = torch.stack([v.float() for v in h])
    ref = (ref+ref.mT).mul_(.5)
    got = _symmetric_stack(h, "cpu")
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
    got[0].zero_()
    assert not torch.equal(got[0], got[3])


@pytest.mark.parametrize("budget", [16 << 20, 1024])
def test_expert_stream_pack(monkeypatch, budget):
    from fitq.format.codes import CODES, CodeChoice
    from fitq.format import writer
    from tests.test_fitq2_safetensors import _pack_matrix_from_states, NAMES_01, HxFormatError

    monkeypatch.setattr(writer, "_expert_pack_budget", lambda _: budget)
    codes = sorted(c for c in CODES if c.startswith("fq"))
    assert len(codes) == 15
    for code in codes:
        choice = CodeChoice(code, snapshot="2.0-dev")
        rec, _ = _pack_matrix_from_states("model.language_model.layers.0.mlp.experts.1.down", code, 48, 32, 7,
                                          sign_in="test", out_neg=torch.zeros(48, dtype=torch.bool), role="experts")
        common = vars(rec).copy()
        states = common.pop("states")
        common.pop("code")
        ref = writer.pack_record(rec, NAMES_01)
        got = writer.expert_record(states, choice, common, NAMES_01, device_pack=True, strip=5)
        assert got.entry == ref.entry and got.sha256 == ref.sha256
        assert all(torch.equal(got.parts[k], v) for k, v in ref.parts.items())
        for bit in [0, 50] + ([32 + choice.pm.f_bits] if choice.pm.is_split and choice.pm.f_bits < 4 else []):
            bad = states.long().clone()
            bad[-1, -1, -1] ^= 1 << bit
            with pytest.raises(HxFormatError, match="invalid expert ring"):
                writer.expert_record(bad, choice, common, NAMES_01, device_pack=True, strip=5)


def test_recycled_lazy_blocks():
    from types import SimpleNamespace
    from fitq.convert.rounding_fast import ldlq_multi_batched

    class Quant:
        tensor_name = "matrix"
        n = 16

        def __init__(self):
            self.code = self

        def fit(self, *args):
            pass

        def fit_group(self, w, *args, **kw):
            self.s = torch.ones(len(w), 1)
            self._floored_nz = torch.zeros_like(self.s, dtype=torch.bool)

        def ldlq_fused_ok(self, _):
            return True

        def encode_ldlq_fused(self, x, s, out_dec, diff_out):
            out_dec.copy_(x.round())
            if diff_out is not None:
                diff_out.copy_(x-out_dec)
            return torch.zeros(len(x)//16, 16, dtype=torch.long)

    h = torch.eye(80)
    weights = torch.randn(2, 16, 80)
    orig = weights.clone()
    jobs = [(w, h, Quant(), "matrix") for w in weights]
    for lazy in (32, 80):
        got = ldlq_multi_batched(jobs, SimpleNamespace(_fitq_default_capture={}), {}, .01, lazy, [False]*2)
        assert torch.equal(torch.stack(got), orig.round())
        assert torch.equal(weights, orig) and not torch.equal(weights, orig.round())


@pytest.mark.parametrize("rows,cols", [(2, 5), (4, 3)])
def test_recycled_wavefront(rows, cols):
    from fitq.convert.twosided_batched import run_batched_lockstep

    tile = 16
    m, n = rows * tile, cols * tile

    class Quant:
        tensor_name = "tiles"

        def fit_group(self, x, *_args, **_kwargs):
            self.s = x.abs().amax(1, keepdim=True)
            self._floored_nz = torch.zeros_like(self.s, dtype=torch.bool)

        def quantize(self, x, _):
            self.last_states = x.round().long()
            return x.round()

    weights = torch.randn(3, m, n)
    saved = weights.clone()
    jobs = [SimpleNamespace(W=w, q=Quant(), m=m, n=n, d=tile, R=rows, C=cols, steps=rows+cols-1,
                            blk_size=None, Uobinv_T=torch.eye(tile).repeat(rows, 1, 1),
                            Uibinv_rev=torch.eye(tile).repeat(cols, 1, 1), Ui3_rev=torch.randn(cols, tile, n),
                            UoA_all_rev=torch.zeros(rows, tile, m), state={}) for w in weights]
    run_batched_lockstep(jobs, tile)
    for j, original in zip(jobs, saved):
        assert torch.equal(j.Q.view(torch.int32), original.round().view(torch.int32))
        assert torch.equal(j.state["s"], original.abs().amax(1, keepdim=True))
        expected = original.view(rows, tile, cols, tile).transpose(1, 2).reshape(rows, cols, -1).round().long()
        assert torch.equal(j.states, expected)
        assert not torch.equal(j.state["s"], j.Q.abs().amax(1, keepdim=True))
    assert torch.equal(weights, saved)
