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


def test_fisher_whole_batch_sharding_preserves_microbatches():
    """Multi-GPU Fisher sharding must preserve contiguous micro-batches across 1/2/4/8 GPUs."""
    from fitq.budget.fisher_sens import _shard_whole_batch_positions

    for sh_num in (1, 2, 4, 8):
        shards = [_shard_whole_batch_positions(256, r, sh_num, 4) for r in range(sh_num)]
        # Every shard must have exact contiguous 4-row micro-batches [4k, 4k+1, 4k+2, 4k+3].
        for s in shards:
            assert len(s) == 256 // sh_num
            for i in range(0, len(s), 4):
                assert s[i : i + 4] == [s[i], s[i] + 1, s[i] + 2, s[i] + 3]
        # Union across shards covers 0..255 exactly once.
        assert sorted(r for s in shards for r in s) == list(range(256))




@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("accum", [None, torch.float32])
@torch.no_grad()
def test_loop_dispatch_repeated_routes_bit_exact(dev, accum):
    from fitq.convert.families._common import offloaded_experts_batch_forward

    ex = _DummyExperts(4, 16, 8, torch.device(dev), torch.bfloat16)
    ex._force_loop = True
    ex._offload_expert_chunk = 2
    x = torch.randn(32, 16, generator=torch.Generator().manual_seed(34)).to(dev, torch.bfloat16)
    idx = torch.tensor([[3, 0, 3, 2], [1, 2, 0, 1]], device=dev).repeat(16, 1)
    wt = torch.tensor([[0.1, 0.2, 0.3, 0.4]], device=dev).repeat(32, 1)
    ref = torch.zeros_like(x, dtype=accum or x.dtype)
    for e in range(ex.num_experts):
        tokens, slots = torch.where(idx == e)
        g, u = F.linear(x[tokens], ex.gate_up_proj[e]).chunk(2, dim=-1)
        y = F.linear(F.silu(g) * u, ex.down_proj[e]) * wt[tokens, slots, None]
        for slot in range(idx.shape[1]):
            mask = slots == slot
            ref[tokens[mask]] += y[mask].to(ref.dtype)
    bits = ref.to(x.dtype).view(torch.int16)
    assert bits.count_nonzero()
    for offload in (False, True):
        ex._offload_experts = offload
        for _ in range(5):
            got = dispatch_grouped_experts(ex, x, idx, wt, accum_dtype=accum)
            assert torch.equal(got.view(torch.int16), bits)
    batch = offloaded_experts_batch_forward(ex, [(x.cpu(), idx.cpu(), wt.cpu())], dev=dev, accum_dtype=accum)
    assert torch.equal(batch[0].view(torch.int16), bits.cpu())
