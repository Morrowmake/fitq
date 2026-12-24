# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq3 (FITQ 2.0-dev): 3-bit unified u8 trellis code (Q2 coarse + 1-bit planar fine).

  - Coarse: L=32, kS_c=8, V=4, Q2 (0..30), shared K_FITQ10 constants
  - Fine: f_bits=1, sc=1, delta=8 (q in 0..38, W=24 u32 words/tile)
  - Exact uniform centre = 19.0, sd = 7.648529270389178, a_opt = 1.14, unit_f32 = 0.14904826879501343 (0x3E18A01C)
"""
NAME = 'fq3'
RATES = (3.0,)
EFFORTS = {
    "1x": (1024, 1.14),
    "2x": (2048, 1.14),
    "fast": (512, 1.14),
    "e1": (1024, 1.14),
}
DEFAULT_EFFORT = "1x"
MU = 19.0
SD = 7.648529270389178
UNIT_F32 = 0.14904826879501343   # fp32 0x3E18A01C
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    3.0: dict(
        coarse_kind='Q2', mode_id=1, L=32, kS_c=8, f_bits=1, kS=12, V=4,
        sc=1, delta=8, max_c=30, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.14 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
