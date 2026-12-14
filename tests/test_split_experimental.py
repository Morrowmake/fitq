# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the experimental 64-step split-trellis search."""
from __future__ import annotations

import pytest
import torch

from fitq.convert.enc.split_experimental import decode_states, encode_tiles
from fitq.format.specs.t4.spec import K0, K1
from tests.test_pmsplit_fast import _make_stress_batch


@pytest.mark.parametrize("qmode,bits,delta,centre", [
    (2, 2, 0, 15), (2, 3, 6, 18), (3, 2, 0, 22.5), (3, 3, 8, 26.5),
])
def test_tail_biting_and_lane_values(qmode, bits, delta, centre):
    # One ordinary tile and one tie-heavy tile, with an exactly representable unit.
    x = _make_stress_batch()[::16][:2]
    params = dict(qmode=qmode, bits=bits, unit=0.125)
    states = encode_tiles(x, keep=4, **params)
    assert states.shape == (2, 64) and states.dtype == torch.int64
    assert torch.equal(states, encode_tiles(x.contiguous(), keep=4, reference=True, **params))
    coarse = states & 0xFFFFFFFF
    assert torch.equal(coarse >> 8, coarse.roll(1, 1) & 0xFFFFFF)
    assert ((states >> 32) & ~(0x1111 if delta else 0)).eq(0).all()

    decoded = decode_states(states, **params)
    assert decoded.shape == x.shape and decoded.dtype == torch.float32
    for row, tile in enumerate(states.tolist()):
        for t, state in enumerate(tile):
            for lane in range(4):
                a = (state * K0[t % 4]) >> (8 * lane)
                value = (a & 15) + ((a >> 4) & 15)
                if qmode == 3:
                    value += ((state * K1[t % 4]) >> (8 * lane)) & 15
                lo = (value - centre) * params["unit"]
                hi = (value + delta - centre) * params["unit"]
                target = x[row, t, lane].item()
                fine = abs(target - hi) < abs(target - lo)
                assert ((state >> (32 + 4 * lane)) & 1) == fine
                assert decoded[row, t, lane].item() == (hi if fine else lo)


def test_empty_and_invalid_inputs():
    x = _make_stress_batch()[:1]
    params = dict(qmode=2, bits=3, unit=0.123)
    empty = encode_tiles(x[:0], keep=1, **params)
    assert decode_states(empty, **params).shape == (0, 64, 4)
    for bad in (x.double(), x[:, :-1], x[:, :, :3], x[0]):
        with pytest.raises(ValueError, match="targets"):
            encode_tiles(bad, keep=1, **params)
    for invalid in (dict(bits=4), dict(qmode=1), dict(unit=0), dict(unit=float("nan")),
                    dict(unit=1e-60), dict(keep=0), dict(keep=2049), dict(keep=True),
                    dict(cuda_baseline=True), dict(cuda_baseline=True, reference=True)):
        with pytest.raises(ValueError):
            encode_tiles(x, **{**params, "keep": 1, **invalid})
    with pytest.raises(ValueError, match="states"):
        decode_states(empty.int(), **params)
    x[0, 63, 3] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        encode_tiles(x, keep=1, **params)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="requires SM120")
@pytest.mark.parametrize("qmode", [2, 3])
@pytest.mark.parametrize("bits", [2, 3])
def test_cuda_matches_reference(qmode, bits):
    x = _make_stress_batch()[:2].cuda()
    params = dict(qmode=qmode, bits=bits, unit=0.135)
    reference = encode_tiles(x, keep=128, reference=True, **params)
    for baseline in (True, False):
        states = encode_tiles(x, keep=128, cuda_baseline=baseline, **params)
        assert torch.equal(states, reference)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="requires SM120")
def test_retry_recomputes_only_flagged_tiles(monkeypatch):
    from fitq.convert.enc import _split_cuda

    x = _make_stress_batch()[:4].cuda()
    params = dict(qmode=3, bits=3, unit=0.11967027932405472, keep=128)
    expected = encode_tiles(x, reference=True, **params)
    retry = torch.tensor([3, 1], dtype=torch.int32, device=x.device)
    partial = expected.clone()
    partial[retry] = -1
    partial[0, 0] = -2  # A marker to detect writes to a non-retry tile.
    expected[0, 0] = -2

    class Flagged:
        def encode_tiles(self, *args):
            return partial, retry

    monkeypatch.setattr(_split_cuda, "load", Flagged)
    assert torch.equal(encode_tiles(x, **params), expected)
