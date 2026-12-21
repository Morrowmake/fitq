"""Determinism regression tests for MoE routed-expert dispatch and OnlineExpertTap."""
from __future__ import annotations

import types
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import dispatch_grouped_experts, offloaded_experts_forward


class _DummyExperts(nn.Module):
    def __init__(self, E: int, D: int, inter: int, device: torch.device, dtype: torch.dtype):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(1234)
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(
            (torch.randn(E, 2 * inter, D, generator=g) * 0.05).to(device=device, dtype=dtype),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            (torch.randn(E, D, inter, generator=g) * 0.05).to(device=device, dtype=dtype),
            requires_grad=False,
        )
        self.act_fn = F.silu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for grouped_mm determinism test")
def test_grouped_experts_dispatch_bit_exact_determinism():
    """Repeated CUDA grouped_mm MoE forwards must be 100% bit-exact (no atomicAdd drift)."""
    dev = torch.device("cuda:0")
    E, T, K, D, inter = 64, 2048, 8, 512, 256
    ex = _DummyExperts(E, D, inter, dev, torch.bfloat16)
    g = torch.Generator(device="cpu").manual_seed(42)
    x = torch.randn(T, D, generator=g, dtype=torch.bfloat16).to(dev)
    logits = torch.randn(T, E, generator=g, dtype=torch.float32)
    top_w, top_i = torch.topk(logits, K, dim=-1)
    top_w = torch.softmax(top_w, dim=-1).to(dev)
    top_i = top_i.to(dev)

    ref = dispatch_grouped_experts(ex, x, top_i, top_w)
    for rep in range(15):
        out = dispatch_grouped_experts(ex, x, top_i, top_w)
        assert torch.equal(ref, out), f"dispatch_grouped_experts drifted on repeat {rep}"

    # Offloaded grouped_mm path must also be bit-exact across repeats and match resident dispatch.
    ex._offload_experts = True
    ex._offload_chunk = 16
    ref_off = offloaded_experts_forward(ex, x, top_i, top_w, variant="auto")
    for rep in range(5):
        out_off = offloaded_experts_forward(ex, x, top_i, top_w, variant="auto")
        assert torch.equal(ref_off, out_off), f"offloaded_experts_forward drifted on repeat {rep}"
    assert torch.equal(ref, ref_off), "offloaded grouped_mm differed from resident grouped_mm"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for OnlineExpertTap determinism test")
def test_online_expert_tap_gsum_bit_exact_determinism():
    """OnlineExpertTap routing-weight sums must be 100% bit-exact across repeats (no atomicAdd)."""
    from fitq.convert.expert_tap_fast import OnlineExpertTap

    dev = torch.device("cuda:0")
    E, T, K, D, inter = 32, 1024, 8, 128, 64
    ex = _DummyExperts(E, D, inter, dev, torch.bfloat16)
    g = torch.Generator(device="cpu").manual_seed(99)
    hs = torch.randn(T, D, generator=g, dtype=torch.bfloat16).to(dev)
    logits = torch.randn(T, E, generator=g, dtype=torch.float32)
    top_w, top_i = torch.topk(logits, K, dim=-1)
    top_w = torch.softmax(top_w, dim=-1).to(dev)
    top_i = top_i.to(dev)

    flat = top_i.reshape(-1)
    order = torch.argsort(flat, stable=True)
    tok = order // K
    wts = top_w.reshape(-1)[order]
    counts_t = torch.bincount(flat, minlength=E)[:E]
    offs = torch.cumsum(counts_t, 0).to(torch.int32)
    x_r = hs.index_select(0, tok)
    h_r = torch.randn(T * K, inter, generator=g, dtype=torch.bfloat16).to(dev)

    ref_gsum = None
    for rep in range(10):
        tap = OnlineExpertTap(ex, device=dev)
        tap.feed_from_dispatch(hs, x_r, h_r, tok, wts, counts_t, offs)
        if ref_gsum is None:
            ref_gsum = tap.gsum.clone()
        else:
            assert torch.equal(ref_gsum, tap.gsum), f"OnlineExpertTap.gsum drifted on repeat {rep}"

