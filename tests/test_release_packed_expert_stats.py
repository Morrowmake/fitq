# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""round_experts frees the packed expert statistics on the GPU with the last group of experts, and not before."""
from __future__ import annotations

import pytest
import torch

import fitq.convert.expert_batch as expert_batch
from fitq.convert.capture import ExpertRecorder
from fitq.convert.expert_tap_fast import PrecomputedExpertGrams
from fitq.convert.layer import LayerCtx, round_experts
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import Rotations
from tests.test_fitq2_speed_tap import _GroupedExperts, _make_calls

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU-resident expert statistics")

E, I, D = 16, 128, 256


def _round(monkeypatch, tap_chunk: int, limit: int, *, on_gpu: bool = True):
    """Round 16 experts; ``limit`` experts at most per fused group. Returns (records, events, statistics)."""
    dev = torch.device("cuda:0")
    ex = _GroupedExperts(E=E, I=I, D=D, dev=dev, seed=73)
    rec = ExpertRecorder(ex, inputs=True, spill=None, online=True)
    with torch.no_grad():
        for x, idx, w in _make_calls(4, 256, D, E, 2, dev, torch.bfloat16, seed=9):
            ex(x, idx, w)
    rec.remove()
    calls = rec.calls
    assert isinstance(calls, PrecomputedExpertGrams)
    if calls._flat_gpu is None:   # little free memory: the statistics went to the host
        calls._flat_gpu, calls._flat_cpu = calls._flat_cpu.to(dev), None
    if not on_gpu:
        calls._flat_gpu, calls._flat_cpu = None, calls._flat_gpu.cpu()

    events: list = []
    extract, release = calls.extract_subset, calls.release_device_cache
    monkeypatch.setattr(calls, "extract_subset", lambda ids, *a, **k: (events.append(list(ids)), extract(ids, *a, **k))[1])
    monkeypatch.setattr(calls, "release_device_cache", lambda: (events.append("release"), release())[1])
    monkeypatch.setattr(expert_batch, "super_tap_limit", lambda *a, **k: limit)
    ctx = LayerCtx(
        choice=CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1),
        rots=Rotations(0, str(dev), max_block_in=128, max_block_out=128),
        device=str(dev), expert_chunk=4, twosided=False, experts_twosided=False,
    )
    recs, _, _ = round_experts(ex, 0, "model.layers.0.", "L0", "", calls, None, ctx, lambda _m: None, tap_chunk=tap_chunk)
    return recs, events, calls


@pytest.mark.parametrize("tap_chunk, limit, groups", [
    (4, 8, 2),     # several groups, each fused from two chunks
    (4, 12, 2),    # several groups, the last one a single chunk
    (4, 16, 1),    # one group fused from all chunks
    (4, 4, 4),     # several chunks, nothing fused
    (16, 16, 1),   # a single chunk
], ids=["fused-groups", "uneven-groups", "one-fused-group", "not-fused", "single-chunk"])
def test_released_with_the_last_group(monkeypatch, tap_chunk, limit, groups):
    recs, events, calls = _round(monkeypatch, tap_chunk, limit)
    assert len(events) == groups + 1 and events.count("release") == 1
    assert events[-1] == "release", "freed before the last group had read its statistics"
    assert sorted(e for ids in events[:-1] for e in ids) == list(range(E))
    assert calls._flat_gpu is None

    ref, _, _ = _round(monkeypatch, tap_chunk, limit, on_gpu=False)   # statistics on the host: nothing to free
    assert len(recs) == len(ref) > 0
    compared = 0
    for a, b in zip(recs, ref):
        for attr in ("states", "s_row", "neg", "out_neg", "words"):
            x, y = getattr(a, attr, None), getattr(b, attr, None)
            if isinstance(x, torch.Tensor):
                assert torch.equal(x, y), attr
                compared += 1
    assert compared > 0


def test_a_release_that_comes_too_early_fails(monkeypatch):
    """Planted fault: without the statistics the next group cannot be read, so an early release is never silent."""
    dev = torch.device("cuda:0")
    _, _, calls = _round(monkeypatch, 4, 8)
    with pytest.raises(FileNotFoundError):
        calls.extract_subset([0], dev)
