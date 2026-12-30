# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from fitq.convert.enc.pmvit import qbytes_ref
from fitq.format.codes import CODES_20, CodeChoice


def indexed_decode(cc, states):
    result = torch.empty(*states.shape, cc.V, dtype=torch.long)
    for phase in range(cc.pm.phases):
        index = torch.arange(phase, states.size(-1), cc.pm.phases)
        result[..., index, :] = qbytes_ref(states[..., index], phase, cc.pm)
    return result


@pytest.mark.parametrize("code", CODES_20)
def test_phase_views(code):
    cc = CodeChoice(code, snapshot="2.0")
    gen = torch.Generator().manual_seed(71)
    raw = torch.randint(1 << 48, (3, 5, cc.nsteps * 2), generator=gen)
    before = raw.clone()
    for states in (raw, raw.transpose(0, 1)[..., 1::2], raw[0, :, :7],
                   raw[0, 0, :3], raw[:1].expand(4, -1, -1)):
        expected = indexed_decode(cc, states)
        actual = cc.qbytes_cpu(states)
        assert actual.numel() > 0 and torch.equal(actual, expected)
        assert actual.dtype == expected.dtype and actual.device == expected.device
        assert actual.stride() == expected.stride()
    assert torch.equal(raw, before)
    assert cc.qbytes_cpu(raw[:0]).shape == (0, 5, 2 * cc.nsteps, cc.V)


def test_wrong_phase_detected():
    cc = CodeChoice("fq4", snapshot="2.0")
    states = torch.arange(128).reshape(2, 64)
    faulty = indexed_decode(cc, states)
    faulty[:, ::4] = qbytes_ref(states[:, ::4], 1, cc.pm)
    assert not torch.equal(cc.qbytes_cpu(states), faulty)


def test_phase_index_errors():
    cc = CodeChoice("fq4", snapshot="2.0")
    with pytest.raises(RuntimeError, match="upper bound"):
        cc.qbytes_cpu(torch.zeros(2, 2, dtype=torch.long))
    with pytest.raises(RuntimeError, match="dtypes match"):
        cc.qbytes_cpu(torch.zeros(2, 64, dtype=torch.int32))
