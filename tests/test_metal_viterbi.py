# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Check the Metal search against exhaustive expansion of the same beam on CPU."""
import numpy as np
import pytest
import torch

from fitq.convert.enc import metal
from fitq.convert.enc.pmvit import KernelStatusError, qbytes_ref
from fitq.format.codes import CODES_20, CodeChoice


@pytest.mark.parametrize("name", CODES_20)
def test_coarse_table_bounds_and_low_bytes(name):
    pm = CodeChoice(name, snapshot="2.0").pm
    assert pm.fitq2["max_c"] < 256 // pm.V
    if pm.kS_c < 8:
        return  # No low-byte pruning for these codes.
    # Hold the low byte fixed while changing the parent and higher symbol bits.
    high = torch.tensor([0, 1, 255, 1234567, 0xFFFFFF]) << 8
    states = (high[:, None] | torch.arange(256)) & ((1 << pm.L) - 1)
    for phase in range(4):
        low = qbytes_ref(states, phase, pm)[..., ::4]
        assert torch.equal(low, low[:1].expand_as(low))


def _reference_pass(pm, x, keep, roll, end=None):
    """Enumerate every allowed symbol. Rank before and after group deduplication."""
    groups = torch.tensor([0 if end is None else end])
    costs = torch.zeros(1)
    history = []
    for t in range(len(x)):
        tx = (t + roll) % len(x)
        remaining = (len(x) - t - 1) * pm.kS_c
        forced = 0 if end is None else min(pm.kS_c, max(0, pm.LG - remaining))
        lo = (end >> remaining) & ((1 << forced) - 1) if forced else 0
        symbols = torch.arange(lo, 1 << pm.kS_c, 1 << forced)
        states = ((groups[:, None] << pm.kS_c) | symbols).flatten()
        coarse = qbytes_ref(states, tx, pm)
        q = coarse[..., None] + pm.delta * torch.arange(1 << pm.f_bits)
        values = (q.float() - pm.centre) * pm.unit
        error, fine = (x[tx, :, None] - values).square().min(-1)
        # Metal accumulates the V coordinates in order before adding the parent.
        step = error[:, 0]
        for col in range(1, pm.V):
            step = step + error[:, col]
        total = step + costs.repeat_interleave(len(symbols))

        raw = np.lexsort((states.numpy(), total.numpy()))[:4096]
        # unique returns groups in ascending order. Stable sorting then breaks
        # equal-cost ties by group, with the smallest state within each group.
        _, first = np.unique(states.numpy()[raw] & pm.maskG, return_index=True)
        winners = raw[first]
        chosen = winners[np.argsort(total.numpy()[winners], kind="stable")[:keep]]
        groups = states[chosen] & pm.maskG
        costs = total[chosen]
        packed = states[chosen]
        if pm.f_bits:
            for v in range(pm.V):
                packed |= fine[chosen, v] << (32 + 4 * v)
        history.append((packed, chosen // len(symbols)))

    result = torch.empty(len(x), dtype=torch.int64)
    slot = 0
    for t in reversed(range(len(x))):
        states, parents = history[t]
        result[t] = states[slot]
        slot = parents[slot]
    return result


@pytest.mark.skipif(not metal.is_mps_available(), reason="requires the Metal encoder")
@pytest.mark.parametrize("name", CODES_20)
def test_metal_beam_matches_exhaustive_search(name):
    pm = CodeChoice(name, snapshot="2.0", starts=1).pm
    # Cross the 4096-candidate cap and exercise both small and full beams.
    keep = 1024 if name == "fq3p5" else (4096 >> pm.kS_c) + 3
    # Eight steps leave a partial final checkpoint for 10-bit symbols.
    steps = 8 if pm.kS_c == 10 else 12
    x = torch.randn(3, steps, pm.V, generator=torch.Generator().manual_seed(17))
    x[1].zero_()
    x[2, 0, 0] = 1e18  # Exercise the exact cutoff tie path.
    result = pm.encode(x.to("mps"), keep=keep).cpu()
    for tile, actual in zip(x, result):
        mid = len(tile) // 2
        first = _reference_pass(pm, tile, keep, mid)
        end = int(first[mid - 1]) & pm.maskG
        expected = _reference_pass(pm, tile, keep, 0, end)
        assert torch.equal(actual, expected)
    assert pm.check_tailbiting(result)
    assert torch.equal(pm.qbytes(result.to("mps")).cpu(), pm.qbytes(result))
    # A single corrupt symbol must break the overlap with its successor.
    result[0, 0] ^= 1
    assert not pm.check_tailbiting(result)


@pytest.mark.skipif(not metal.is_mps_available(), reason="requires the Metal encoder")
def test_metal_best_cyclic_start():
    pm = CodeChoice("fq3", snapshot="2.0", starts=4).pm
    keep = 33
    x = torch.randn(16, pm.V, generator=torch.Generator().manual_seed(41))
    paths = []
    mid = len(x) // 2
    for roll in range(0, len(x), 4):
        first = _reference_pass(pm, x, keep, roll + mid)
        end = int(first[mid - 1]) & pm.maskG
        second = _reference_pass(pm, x, keep, roll, end)
        paths.append(torch.roll(second, roll))
    paths = torch.stack(paths)
    mse = (x - pm.decode(paths)).square().double().mean((1, 2)).float()
    result = pm.encode(x[None].to("mps"), keep=keep).cpu()
    assert torch.equal(result[0], paths[mse.argmin()])


@pytest.mark.skipif(not metal.is_mps_available(), reason="requires the Metal encoder")
def test_metal_nonfinite_status_across_starts():
    pm = CodeChoice("fq3", snapshot="2.0", starts=4).pm
    x = torch.zeros(4, 16, 4)
    x[1:, -1, -1] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    with pytest.raises(KernelStatusError, match=r"non-finite targets .* in 3 sequence"):
        pm.encode(x.to("mps"), keep=32)
