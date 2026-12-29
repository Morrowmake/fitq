# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import torch

from fitq.format.codes import CODES_20, CodeChoice
from fitq.format.decode_cpu import decode_full_tiles
from fitq.format.header import (
    HxFormatError, rings_to_states, split_rings_to_states, words_per_stream,
)


@pytest.mark.parametrize("code", CODES_20)
def test_byte_windows(code):
    cc = CodeChoice(code, snapshot="2.0")
    pm = cc.pm
    steps = 256 // cc.V
    width = words_per_stream(cc.V, cc.kS)
    raw = np.random.default_rng(84).integers(0, 2**32, (7, width), dtype=np.uint32)
    raw = raw[:, ::-1]
    raw[0] = 0
    raw[1] = 0xffffffff
    raw[2] = 0
    raw[2, steps * pm.kS_c // 32 - 1] = 0x01234567
    if pm.is_split:
        states = split_rings_to_states(raw.copy(), cc.L, pm.kS_c, pm.f_bits, steps, code)
    else:
        states = rings_to_states(torch.from_numpy(raw.astype(np.int64)), cc.L, cc.kS, steps)
    expected = cc.qbytes_cpu(states).numpy().reshape(len(raw), 256)
    raw.flags.writeable = False
    got = decode_full_tiles(raw, cc, code)
    assert got.shape == (7, 256) and got.dtype == np.uint8
    assert got.strides == (256, 1) and not np.shares_memory(got, raw)
    np.testing.assert_array_equal(got, expected)
    assert decode_full_tiles(raw[:0], cc, code).shape == (0, 256)
    with pytest.raises(HxFormatError, match="complete word-aligned"):
        decode_full_tiles(raw[0, :-1], cc, code)

    if code == "fq2":
        # Simulate zero padding instead of wrapping the first three windows.
        broken = states.clone()
        for step in range(3):
            broken[:, step] &= (1 << (8 * (step + 1))) - 1
        faulty = cc.qbytes_cpu(broken).numpy().reshape(len(raw), 256)
        np.testing.assert_array_equal(faulty[:, 12:], expected[:, 12:])
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(faulty[2], expected[2])
        indices = np.arange(4099) % len(raw)
        np.testing.assert_array_equal(decode_full_tiles(raw[indices], cc, code), expected[indices])
