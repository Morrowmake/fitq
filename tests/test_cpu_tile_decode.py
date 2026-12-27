# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.format import decode_cpu
from fitq.format.codes import CODES_20, CodeChoice
from fitq.format.header import HxFormatError, rings_to_states, split_rings_to_states, words_per_stream
from fitq.format.reader import read


@pytest.mark.parametrize("code", CODES_20)
def test_direct_cpu_tiles_match_state_decoder(code, monkeypatch):
    cc = CodeChoice(code, snapshot="2.0")
    pm = cc.pm
    steps = 256 // cc.V
    words_per_tile = words_per_stream(cc.V, cc.kS)
    rng = np.random.default_rng(77)
    raw = rng.integers(0, 1 << 32, size=(37, words_per_tile * 2), dtype=np.uint32)[:, ::2]
    raw[0].fill(0)
    raw[-1].fill(0xffffffff)
    monkeypatch.setattr(decode_cpu, "_CHUNK_TILES", 16)
    if pm.is_split:
        states = split_rings_to_states(raw, cc.L, pm.kS_c, pm.f_bits, steps, code)
    else:
        states = rings_to_states(torch.from_numpy(raw.astype(np.int64)), cc.L, cc.kS, steps)
    want = cc.qbytes_cpu(states).reshape(len(raw), 256)
    got = decode_cpu.decode_full_tiles(raw, cc, code)
    assert got.dtype == np.uint8 and got.shape == (37, 256)
    assert np.array_equal(got, want.numpy())
    assert decode_cpu.decode_full_tiles(raw[:0], cc, code).shape == (0, 256)
    # Check that the comparison is sensitive to a changed stream and truncation.
    changed = raw.copy()
    changed[0, 0] ^= np.uint32(1 << 29)
    assert not np.array_equal(decode_cpu.decode_full_tiles(changed, cc, code), got)
    with pytest.raises(HxFormatError, match="complete word-aligned"):
        decode_cpu.decode_full_tiles(raw.flatten()[:-1], cc, code)


def test_reader_weight_row_chunks_match_full_cpu_decode(monkeypatch):
    from fitq.format import reader

    golden = Path(__file__).resolve().parents[1] / "vectors_v2" / "single"
    with read(golden) as hx:
        names = [name for name, entry in hx.tensors.items() if entry["kind"] == "packed"]
        assert names
        reference = {name: hx.weight(name) for name in names}
        monkeypatch.setattr(reader, "ROW_CHUNK_ABOVE", 1)
        monkeypatch.setattr(reader, "ROW_CHUNK", 16)
        for name in names:
            assert torch.equal(hx.weight(name).view(torch.int32), reference[name].view(torch.int32))
