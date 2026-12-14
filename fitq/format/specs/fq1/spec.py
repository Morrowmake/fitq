# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq1 (FITQ 2.0-dev): 1-bit unified u8 trellis code (U4_V8 coarse).

  - Coarse: L=32, kS_c=8, V=8, U4_V8 (0..15), shared K_FITQ10 constants
  - Fine: f_bits=0, sc=1, delta=0 (q in 0..15, W=8 u32 words/tile)
  - Exact uniform centre = 7.5, sd = 4.609772228646444, a_opt = 0.92, unit_f32 = 0.1995760202407837 (0x3E4C5DA8)
"""
NAME = 'fq1'
RATES = (1.0,)
EFFORTS = {
    "1x": (1024, 0.92),
    "2x": (2048, 0.92),
    "fast": (512, 0.92),
    "e1": (1024, 0.92),
}
DEFAULT_EFFORT = "1x"
MU = 7.5
SD = 4.6097722286464435
UNIT_F32 = 0.1995760202407837   # fp32 0x3E4C5DA8
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    1.0: dict(
        coarse_kind='U4_V8', mode_id=16, L=32, kS_c=8, f_bits=0, kS=8, V=8,
        sc=1, delta=0, max_c=15, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 0.92 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
