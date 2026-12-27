# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import numpy as np
import pytest
import torch

from fitq.format import header
from fitq.format.codes import CodeChoice


@pytest.mark.parametrize("code", ["fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"])
@pytest.mark.parametrize("steps", [12, 64])
def test_cpu_split_packing_matches_reference(code, steps, monkeypatch):
    pm = CodeChoice(code, snapshot="2.0").pm
    g = torch.Generator().manual_seed(42)
    symbols = torch.randint(0, 1 << pm.kS_c, (23, steps), generator=g)
    states = header.states_from_symbols(symbols, pm.kS_c, pm.L)
    fine = torch.randint(0, 1 << pm.f_bits, (23, steps, 4), generator=g)
    states |= (fine << (32 + 4 * torch.arange(4))).sum(-1)
    src = torch.empty((23, steps * 2), dtype=torch.int64)[:, ::2]
    src.copy_(states)
    monkeypatch.setattr(header, "_SPLIT_PACK_CHUNK_TILES", 8)
    args = (pm.L, pm.kS_c, pm.f_bits, str)
    expected = header._pack_split_rings_reference(code, src, *args)
    got = header.check_and_pack_split_rings(code, src, *args)
    assert np.array_equal(got, expected)
    assert torch.equal(src, states)
    assert header.check_and_pack_split_rings(code, src[:0], *args).shape == expected[:0].shape

    for flip in [1, 1 << 30, 1 << 48] + ([1 << (32 + pm.f_bits)] if pm.f_bits < 4 else []):
        bad = src.clone()
        bad[17, 2] ^= flip
        with pytest.raises(header.HxFormatError) as ref:
            header._pack_split_rings_reference(code, bad, *args)
        with pytest.raises(header.HxFormatError) as new:
            header.check_and_pack_split_rings(code, bad, *args)
        assert str(ref.value) == str(new.value)


def test_packer_keeps_error_order_across_chunks(monkeypatch):
    monkeypatch.setattr(header, "_SPLIT_PACK_CHUNK_TILES", 2)
    states = torch.zeros((4, 12), dtype=torch.int64)
    states[0, 0] = 1 << 33  # Fine value outside the one-bit field.
    states[3, 0] = 1 << 48
    with pytest.raises(header.HxFormatError, match="above bit 47"):
        header.check_and_pack_split_rings("bad", states, 32, 8, 1, str)
    states[3, 0] = 1
    with pytest.raises(header.HxFormatError, match="3: not tail-biting"):
        header.check_and_pack_split_rings("bad", states, 32, 8, 1, str)
