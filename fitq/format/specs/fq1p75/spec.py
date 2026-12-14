# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq1p75 (FITQ 2.0-dev): 1.75-bit unified u8 trellis code (Q2 coarse).

  - Coarse: L=32, kS_c=7, V=4, Q2 (0..30), shared K_FITQ10 constants
  - Fine: f_bits=0, sc=1, delta=0 (q in 0..30, W=14 u32 words/tile)
  - Exact uniform centre = 15.0, sd = 6.519202405202649, a_opt = 1.05, unit_f32 = 0.16106264293193817 (0x3E24ED9B)
"""
NAME = 'fq1p75'
RATES = (1.75,)
EFFORTS = {
    "1x": (2048, 1.05),
    "2x": (2048, 1.05),
    "fast": (1024, 1.05),
    "e1": (2048, 1.05),
}
DEFAULT_EFFORT = "1x"
MU = 15.0
SD = 6.519202405202649
UNIT_F32 = 0.16106264293193817   # fp32 0x3E24ED9B
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    1.75: dict(
        coarse_kind='Q2', mode_id=1, L=32, kS_c=7, f_bits=0, kS=7, V=4,
        sc=1, delta=0, max_c=30, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.05 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
