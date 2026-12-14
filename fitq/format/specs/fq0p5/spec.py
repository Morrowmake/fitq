# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq0p5 (FITQ 2.0-dev): 0.5-bit unified u8 trellis code (V16_LIN coarse).

  - Coarse: L=32, kS_c=8, V=16, V16_LIN (0..3), shared K_FITQ10 constants
  - Fine: f_bits=0, sc=1, delta=0 (q in 0..3, W=4 u32 words/tile)
  - Exact uniform centre = 1.5, sd = 1.118033988749895, a_ldlq = 0.8418, unit_f32 = 0.7529288530349731 (0x3F40BFF2)
"""
NAME = 'fq0p5'
RATES = (0.5,)
EFFORTS = {
    "1x": (2048, 0.8418),
    "2x": (2048, 0.8418),
    "fast": (1024, 0.8418),
    "e1": (2048, 0.8418),
}
DEFAULT_EFFORT = "1x"
MU = 1.5
SD = 1.118033988749895
UNIT_F32 = 0.7529288530349731   # fp32 0x3F40BFF2 (1.22x LDLQ-fitted across 3 architectures)
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    0.5: dict(
        coarse_kind='V16_LIN', mode_id=19, L=32, kS_c=8, f_bits=0, kS=8, V=16,
        sc=1, delta=0, max_c=3, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 0.8418 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
