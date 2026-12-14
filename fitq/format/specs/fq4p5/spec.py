# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq4p5 (FITQ 2.0-dev): 4.5-bit unified u8 trellis code (Q3 coarse + 2-bit planar fine).

  - Coarse: L=32, kS_c=10, V=4, Q3 (0..45), shared K_FITQ10 constants
  - Fine: f_bits=2, sc=1, delta=4 (q in 0..57, W=36 u32 words/tile)
  - Exact uniform centre = 28.5, sd = 9.151502608861563, a_opt = 1.18, unit_f32 = 0.12894056737422943 (0x3E0408FF)
"""
NAME = 'fq4p5'
RATES = (4.5,)
EFFORTS = {
    "1x": (1024, 1.18),
    "2x": (2048, 1.18),
    "fast": (512, 1.18),
    "e1": (1024, 1.18),
}
DEFAULT_EFFORT = "1x"
MU = 28.5
SD = 9.151502608861563
UNIT_F32 = 0.12894056737422943   # fp32 0x3E0408FF
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    4.5: dict(
        coarse_kind='Q3', mode_id=2, L=32, kS_c=10, f_bits=2, kS=18, V=4,
        sc=1, delta=4, max_c=45, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.18 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
