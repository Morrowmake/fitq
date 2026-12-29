# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU decoding of complete FITQ 2.0 weight tiles from packed words."""
from __future__ import annotations

import numpy as np

from fitq.format.header import HxFormatError, _unpack_fine_lanes, words_per_stream

_U32 = np.uint32
_U64 = np.uint64
_CHUNK_TILES = 4096


def _q2(values: np.ndarray) -> np.ndarray:
    return values - _U32(15) * ((values >> _U32(4)) & _U32(0x0F0F0F0F))


def _byte_states(ring: np.ndarray, coarse_words: int) -> np.ndarray:
    # In stream order each step advances one byte. Prefix the last coarse
    # word so the first four-byte window starts three bytes before the seam.
    padded = np.empty((len(ring), coarse_words + 1), dtype=">u4")
    padded[:, 0] = ring[:, coarse_words - 1]
    padded[:, 1:] = ring[:, :coarse_words]
    # One-byte steps overlap. The last window ends at the row boundary.
    windows = np.ndarray((len(ring), coarse_words * 4), dtype=">u4",
                         buffer=padded, offset=1, strides=(padded.strides[0], 1))
    return windows.astype(_U32)


def decode_full_tiles(words: np.ndarray, cc, name: str) -> np.ndarray:
    """Decode little-endian tile words to uint8 [tiles, 256] with bounded scratch."""
    pm = cc.pm
    cfg = pm.fitq2
    steps = 256 // cc.V
    bits = pm.kS_c
    coarse_words = steps * bits // 32
    stride = words_per_stream(cc.V, cc.kS)
    if steps * bits % 32 or words.size % stride:
        raise HxFormatError(f"{name}: expected complete word-aligned FITQ tiles")
    rings = np.asarray(words, dtype=_U32).reshape(-1, stride)
    out = np.empty((len(rings), steps, cc.V), dtype=np.uint8)
    byte_steps = bits == 8 and cc.L == 32
    if not byte_steps:
        end = np.arange(1, steps + 1, dtype=np.int64) * bits
        # The last coarse word precedes the first in a tail-biting ring.
        word = (end - 1) // 32
        shift = (-end % 32).astype(_U64)
        prev = (word - 1) % coarse_words
    phase = np.arange(steps) % 4
    k0 = np.asarray(cfg["K0"], dtype=_U32)[phase]
    k1 = np.asarray(cfg["K1"], dtype=_U32)[phase]
    state_mask = _U64((1 << cc.L) - 1)
    nibble = _U32(0x0F0F0F0F)
    mode = cfg["mode_id"]

    for start in range(0, len(rings), _CHUNK_TILES):
        ring = rings[start:start + _CHUNK_TILES]
        if byte_steps:
            state = _byte_states(ring, coarse_words)
        else:
            windows = ring[:, prev].astype(_U64) << _U64(32)
            windows |= ring[:, word]
            state = ((windows >> shift) & state_mask).astype(_U32)
        a = state * k0
        packed = out[start:start + len(ring)].view("<u4")
        if mode == 1:
            coarse = _q2(a)
        elif mode == 2:
            coarse = _q2(a) + (state * k1 & nibble)
        elif mode == 3:
            coarse = _q2(a) + _q2(state * k1)
        elif mode == 16:
            packed[:, :, 0] = a & nibble
            packed[:, :, 1] = (a >> _U32(4)) & nibble
            continue
        elif mode in (17, 19):
            if mode == 17:
                a -= (a >> _U32(1)) & _U32(0x55555555)
            for lane in range(4):
                packed[:, :, lane] = (a >> _U32(2 * lane)) & _U32(0x03030303)
            continue
        else:
            raise HxFormatError(f"{name}: unsupported FITQ coarse mode {mode}")

        if pm.f_bits:
            # Every FITQ v2 value fits a byte, so these operations cannot carry
            # between lanes. Both products and the sum match qbytes_ref.
            fine = _unpack_fine_lanes(ring[:, coarse_words:], steps, pm.f_bits, name)
            packed[:, :, 0] = _U32(pm.sc) * coarse + _U32(pm.delta) * fine
        elif cc.V == 8 and mode == 1:
            packed[:, :, 0] = coarse
            packed[:, :, 1] = _q2(state * k1)
        else:
            packed[:, :, 0] = coarse

    return out.reshape(len(rings), 256)
