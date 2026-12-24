# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq1p5 (FITQ 2.0-dev): 1.5-bit unified u8 trellis code (Q2 coarse).

  - Coarse: L=32, kS_c=12, V=8, Q2 (0..30), shared K_FITQ10 constants
  - Fine: f_bits=0, sc=1, delta=0 (q in 0..30, W=12 u32 words/tile)
  - Exact uniform centre = 15.0, sd = 6.519202405202649, a_opt = 0.98, unit_f32 = 0.15032513439655304 (0x3E19EED5)
"""
NAME = 'fq1p5'
RATES = (1.5,)
EFFORTS = {
    "1x": (512, 0.98),
    "2x": (1024, 0.98),
    "fast": (256, 0.98),
    "e1": (512, 0.98),
}
DEFAULT_EFFORT = "1x"
MU = 15.0
SD = 6.519202405202649
UNIT_F32 = 0.15032513439655304   # fp32 0x3E19EED5
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    1.5: dict(
        coarse_kind='Q2', mode_id=1, L=32, kS_c=12, f_bits=0, kS=12, V=8,
        sc=1, delta=0, max_c=30, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 0.98 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
