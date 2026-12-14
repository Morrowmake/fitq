# SPDX-License-Identifier: Apache-2.0
"""Check split LDLQ block layout, compensation, and reconstruction."""
import pytest
import torch

from fitq.convert.enc._split_ldlq import encode_ldlq_block
from fitq.convert.enc.split_experimental import decode_states, encode_tiles
from tests.test_pmsplit_fast import _make_stress_batch


def _inputs():
    batch = _make_stress_batch()
    weight, comp = (tile.reshape(32, 16).T for tile in batch[:4].chunk(2))
    return weight, comp, batch[4, :32, 0].abs() + 0.5


@pytest.mark.parametrize("qmode,bits", [(2, 2), (2, 3), (3, 2), (3, 3)])
def test_block_layout(qmode, bits):
    weight, comp, scale = _inputs()
    params = dict(qmode=qmode, bits=bits, unit=0.135)
    quant, diff, states = encode_ldlq_block(weight, comp, scale, keep=4, **params)
    # Independently index each lane by its flattened tensor-core position.
    p = torch.arange(256)
    row = ((p & 2) << 2) | ((p >> 2) & 6) | (p & 1)
    col = ((p & 4) << 1) | (p >> 5) | (torch.arange(2)[:, None] << 4)
    targets = ((weight + comp) / scale)[row, col].reshape(2, 64, 4)
    expected = encode_tiles(targets, keep=4, reference=True, **params)
    assert torch.equal(states, expected)
    assert torch.equal(quant[row, col], decode_states(expected, **params).flatten(1) * scale[col])
    assert torch.equal(diff, weight - quant)


def test_invalid_block():
    w, c, s = _inputs()
    params = dict(qmode=2, bits=2, keep=4, unit=0.1)
    for args in ((w[:15], c, s), (w[:, :0], c[:, :0], s[:0]), (w[:, :17], c[:, :17], s[:17]),
                 (w, c[:, :16], s), (w, c, s[None]), (w, c.double(), s), (w, c, -s)):
        with pytest.raises(ValueError):
            encode_ldlq_block(*args, **params)
    for invalid in (dict(keep=True), dict(keep=2049), dict(cuda_baseline=True)):
        with pytest.raises(ValueError):
            encode_ldlq_block(w, c, s, **{**params, **invalid})
    c[0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        encode_ldlq_block(w, c, s, **params)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="requires SM120")
@pytest.mark.parametrize("qmode,bits", [(2, 2), (2, 3), (3, 2), (3, 3)])
def test_fused_block_matches_reference(qmode, bits):
    args = tuple(t.cuda() for t in _inputs())
    params = dict(qmode=qmode, bits=bits, keep=128, unit=0.135)
    expected = encode_ldlq_block(*args, reference=True, **params)
    for baseline in (True, False):
        actual = encode_ldlq_block(*args, cuda_baseline=baseline, **params)
        for result, ref in zip(actual, expected):
            assert torch.equal(result, ref)
