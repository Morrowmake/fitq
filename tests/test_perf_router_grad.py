"""Exact CPU token and routing-weight gradients for repeated offloaded expert probes."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fitq.convert.families._common import offloaded_experts_forward


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("both", [False, True])
def test_router_grad_slots(dtype, k, both):
    rng = torch.Generator().manual_seed(123)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, dtype=dtype)

    ex = SimpleNamespace(num_experts=7, act_fn=F.silu, _offload_expert_chunk=2,
                         gate_up_proj=sample(7, 8, 8), down_proj=sample(7, 8, 4))
    # Repeated IDs, inactive chunks, a partial last chunk and strided inputs.
    ids = torch.tensor([[6, 0, 1], [1, 1, 0], [0, 6, 6], [6, 1, 0]])[:, :k]
    x = sample(8, 4).t().requires_grad_() if both else sample(4, 8)
    weights = sample(k, 4).t().requires_grad_()
    out = offloaded_experts_forward(ex, x, ids, weights)
    for corrupt in (False, True):
        probe = sample(8, 4).t() if both else sample(4, 8)
        if corrupt:
            probe[2, 0] = float("nan")
        inputs = (weights, x) if both else (weights,)
        got, *gx = torch.autograd.grad(out, inputs, probe, retain_graph=True)
        dx = torch.empty(4, k, 8)
        expected = torch.empty(4, k, dtype=dtype)
        for e in range(ex.num_experts):
            t, slot = torch.where(ids == e)
            if not t.numel():
                continue
            g, u = F.linear(x[t], ex.gate_up_proj[e]).chunk(2, -1)
            gf = g.float()
            sg = torch.sigmoid(gf)
            silu = (gf * sg).to(dtype)
            h = silu * u
            if both:
                gy = probe[t] * weights[t, slot, None]
                dh = F.linear(gy, ex.down_proj[e].t())
                dg = (dh.float() * u.float() * (sg * (1.0 + gf * (1.0 - sg)))).to(dtype)
                dgu = torch.cat((dg, dh * silu), dim=-1)
                dx[t, slot] = F.linear(dgu, ex.gate_up_proj[e].t()).float()
            y = F.linear(h, ex.down_proj[e])
            expected[t, slot] = (probe[t].float() * y.float()).sum(-1).to(dtype)
        if both:
            ref = dx.sum(1).to(dtype)
            assert gx[0].dtype == dtype and gx[0].stride() == ref.stride()
            assert torch.equal(gx[0].view(torch.uint8), ref.view(torch.uint8))
        assert got.numel() and got.stride() == expected.stride()
        assert got.device == expected.device and got.dtype == dtype
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
        # A permutation with two token rows swapped must fail the same comparison.
        faulty = expected.clone()
        faulty[[0, 1]] = expected[[1, 0]]
        assert not torch.equal(got.view(torch.uint8), faulty.view(torch.uint8))
