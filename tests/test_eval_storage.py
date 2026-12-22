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
