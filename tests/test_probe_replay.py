# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
from types import SimpleNamespace

import pytest
import torch


def test_probe_groups(monkeypatch):
    from fitq.budget.probe_replay import prepare_group
    from fitq.convert import hout
    from fitq.convert.families.deepseek_v41 import DeepSeekV41Experts

    gen = torch.Generator().manual_seed(771)
    ex = DeepSeekV41Experts(SimpleNamespace(n_routed_experts=5, hidden_size=8, moe_intermediate_size=4,
                                            swiglu_limit=1.)).bfloat16().requires_grad_(False)
    for p in ex.parameters():
        p.normal_(generator=gen)
    x = torch.randn(7, 8, dtype=torch.bfloat16, generator=gen).requires_grad_()
    w = torch.randn(7, 2, generator=gen).requires_grad_()
    ids = torch.tensor([[0, 4], [1, 0], [4, 1], [1, 4], [0, 1], [0, 4], [4, 0]])
    probes = torch.randn(4, 7, 8, dtype=x.dtype, generator=gen)
    calls = []
    original = hout.expert_to_device

    def upload(*args, **kw):
        calls.append(args[0].shape)
        return original(*args, **kw)

    monkeypatch.setattr(hout, "expert_to_device", upload)

    def run(size, fault=False):
        r = hout._OffloadedGroupedExpertsFn.apply(x, ids, w, ex, 2, True)
        y = x + r * 3
        calls.clear()
        assert prepare_group(r, y, probes, available=0) == 1
        result = []
        for i, g in enumerate(probes):
            if i % size == 0:
                assert prepare_group(r, y, probes[i:i+size], available=1 << 40) == size
                if fault:
                    r.grad_fn.probe_inputs = r.grad_fn.probe_inputs[::-1]
            result.extend(torch.autograd.grad(y, (x, w), g, retain_graph=i < 3))
        assert len(calls) == 16 // size
        return [t.contiguous().view(torch.uint8) for t in result]

    ref = run(1)
    for size in (2, 4):
        assert len(ref) == 8 and all(torch.equal(a, b) for a, b in zip(ref, run(size), strict=True))
    with pytest.raises(RuntimeError, match="probe gradient"):
        run(4, fault=True)
