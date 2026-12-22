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
