# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq5p5 (FITQ 2.0-dev): 5.5-bit unified u8 trellis code (Q3 coarse + 4-bit planar fine).

  - Coarse: L=24, kS_c=6, V=4, Q3 (0..45), shared K_FITQ10 constants
  - Fine: f_bits=4, sc=3, delta=4 (q in 0..195, W=44 u32 words/tile)
  - Exact uniform centre = 97.5, sd = 30.22829800038368, a_opt = 1.165, unit_f32 = 0.03854004666209221 (0x3D1DDC2B)
"""
NAME = 'fq5p5'
RATES = (5.5,)
EFFORTS = {
    "1x": (1024, 1.165),
    "2x": (2048, 1.165),
    "fast": (512, 1.165),
    "e1": (1024, 1.165),
}
DEFAULT_EFFORT = "1x"
MU = 97.5
SD = 30.22829800038368
UNIT_F32 = 0.03854004666209221   # fp32 0x3D1DDC2B
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    5.5: dict(
        coarse_kind='Q3', mode_id=2, L=24, kS_c=6, f_bits=4, kS=22, V=4,
        sc=3, delta=4, max_c=45, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.165 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
