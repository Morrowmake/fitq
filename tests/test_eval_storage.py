# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import sys

import pytest
import torch

from fitq.convert.a8 import _split_activation, _split_mm, rescale_a8_activation
from fitq.eval import _compute_logit_tensors
from fitq.eval_weights import _hidden_buffer


def bits(x):
    return x.detach().reshape(-1).contiguous().view(torch.uint8)


def test_kl_scratch():
    x = torch.tensor([[1., 1., -400.], [3., 4., 5.], [float("nan"), 0., 0.]])
    y = torch.flip(x, [1])
    args = dict(mask=torch.tensor([True, True, False]), return_top1_prob=True)
    target = torch.arange(3)
    before = bits(x).clone()
    ref = _compute_logit_tensors(x.clone().requires_grad_(), y, target, **args)
    got = _compute_logit_tensors(x, y, target, **args)
    assert len(got) == len(ref) == 10 and got[8]
    assert all(torch.equal(bits(a), bits(b)) for a, b in zip(ref, got))
    assert torch.equal(before, bits(x))
    assert not _compute_logit_tensors(x, y, target)[8]


@pytest.mark.skipif(sys.platform != "linux", reason="anonymous pages")
def test_demand_zero(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("eager fill")
    monkeypatch.setattr(torch, "zeros", forbid)
    x = _hidden_buffer(8, 1024, torch.ones(1, 1, 1024, dtype=torch.bfloat16), "cpu", [1]*8)
    x[:, :1].fill_(1)
    tail = x[:, 1:]
    del x
    assert tail.is_contiguous() is False and not bits(tail).any()
    tail[0, 0, 0] = -0.
    assert bits(tail).any()


def test_shared_planes():
    a = torch.arange(96).reshape(3, 32).float()
    scale = torch.arange(1, 7).reshape(3, 2, 1).float() / 71
    t = torch.tensor([2, 0, 2, 1])
    hi, lo = _split_activation(a, scale)
    x = rescale_a8_activation(a[t], scale[t])
    h = x.bfloat16().float()
    l = (x-h).bfloat16().float()
    w = torch.ones(4, 32, dtype=torch.bfloat16)
    ref = h @ w.float().T + l @ w.float().T + h @ w.float().T
    assert torch.equal(bits(_split_mm(hi[t], lo[t], w, w)), bits(ref))
    assert not torch.equal(bits(_split_mm(hi[t], lo[t]*0, w, w)), bits(ref))


def test_prebuilt_only(tmp_path, monkeypatch):
    from fitq.convert.runtime import build

    name = "fitq2_enc"
    monkeypatch.setattr(build, "_LOADED", {})
    monkeypatch.setattr(build, "build_dir", lambda *args: tmp_path / "missing")
    monkeypatch.setattr(build, "device_arch", lambda: (8, 0))
    assert build.prebuilt_decoder(torch.device("cpu")) is None
    assert build.load(name, prebuilt_only=True) is None
    assert not (tmp_path / "missing").exists()
    marker = object()
    build._LOADED[name, (8, 0)] = marker
    assert build.load(name, prebuilt_only=True) is marker


def test_byte_decoder_contract():
    from fitq.eval_weights import _decode_tiles
    from fitq.format.codes import CodeChoice
    from fitq.format.header import untile
    from tests.test_fitq2_safetensors import _det_states

    for code in ("fq0p5", "fq2", "fq3p5", "fq6"):
        cc = CodeChoice(code, snapshot="2.0-dev")
        st = torch.stack([_det_states(code, 256, str(i)) for i in range(6)]).view(2, 3, -1)

        class Decoder:
            def decode(self, states, phase, mode, width, fine, sc, delta):
                assert (phase, mode, width, fine, sc, delta) == (
                    0, cc.pm.fitq2["mode_id"], cc.V, cc.pm.f_bits, cc.pm.sc, cc.pm.delta,
                )
                assert states.is_contiguous()
                return cc.qbytes_cpu(states).byte()

        want = untile(_decode_tiles(st, cc, None))
        got = untile(_decode_tiles(st, cc, Decoder()))
        assert got.dtype == torch.uint8 and torch.equal(want, got.long())
        got[0, 0] ^= 1
        assert not torch.equal(want, got.long())


def test_striped_head_and_teacher(monkeypatch):
    from types import SimpleNamespace
    from fitq import eval_weights as ew
    from fitq.format.header import dequant_u8
    from fitq.eval_text import EvalError

    u = torch.arange(256).byte().view(16, 16)
    s = torch.linspace(.1, 1., 16)
    hx = SimpleNamespace(_part_buf=lambda _: (u.numpy(), 0), _part_loc=lambda *_: (0, 256),
                         _s_row=lambda _: s, device="cpu")
    monkeypatch.setattr(ew, "ROW_CHUNK", 3)
    got = ew._plain_head(hx, "head", 16, 16)
    assert torch.equal(bits(got), bits(dequant_u8(u, s)))
    with pytest.raises(EvalError):
        ew._plain_head(hx, "head", 15, 16)
    t = got.bfloat16()
    arch = SimpleNamespace(logits=str, fp32_eval_logits=str)
    assert ew._teacher_head(arch, t, got, 32, available=0) is t
    assert torch.equal(bits(ew._teacher_head(arch, t, got, 32, available=1 << 40)), bits(t.float()))
    arch.logits = int
    assert ew._teacher_head(arch, t, got, 32, available=1 << 40) is t


def test_bounded_lookup_and_history(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from fitq import eval_weights as ew

    monkeypatch.setattr(ew, "_TABLE_DECODE_CHUNK_ROWS", 3)
    x = torch.randn(9, 4)
    idx = np.array([1, 2, 2, 4, 3, 0, 0, 1])
    calls = []
    def fetch(keys):
        calls.append(len(keys))
        return x[keys].numpy()
    adapter = SimpleNamespace(engram_layout=SimpleNamespace(layer_ids=[0], head_dim=4),
                              eval_engram_lookup=True, _engram_row_cache={}, dtype=torch.bfloat16,
                              _fetch_engram_rows_np=lambda _, keys: fetch(keys))
    with ew._original_tables(adapter, 0, (), None):
        out = adapter._engram_row_cache[0].lookup(idx)
    assert calls == [2, 3, 2] and not adapter._engram_row_cache
    assert torch.equal(bits(x[idx].bfloat16()), bits(out))
    arch = SimpleNamespace(compact_history_slots=True, schedule=[(0, 0), (1, 0), (2, 0)], block=2,
                           history_out=lambda x: x[..., :4], history_refs=lambda a: dict(h=[a], hist=[0]))
    src, dst = torch.randn(1, 4, 12), torch.zeros(1, 4, 12)
    ew._write_hidden(arch, 1, 1, dst, src, True)
    assert torch.equal(dst[..., :4], src[..., :4]) and not dst[..., 4:].any()
    ew._write_hidden(arch, 2, 2, dst, src, True)
    assert torch.equal(dst, src)


def test_retry_drops_failed_frame():
    import weakref
    from fitq.eval_weights import _eval_batch_calls_with_oom_split
    refs = []
    def run(_, calls, dev):
        if len(calls) > 1:
            buf = torch.ones(8)
            refs.append(weakref.ref(buf))
            raise torch.cuda.OutOfMemoryError()
        assert refs[0]() is None
        return calls
    assert _eval_batch_calls_with_oom_split(run, None, [1, 2], "cpu") == [1, 2]
