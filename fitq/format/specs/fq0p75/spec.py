# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq0p75 (FITQ 2.0-dev): 0.75-bit unified u8 trellis code (V16_TERN coarse).

  - Coarse: L=32, kS_c=12, V=16, V16_TERN (0..2), shared K_FITQ10 constants
  - Fine: f_bits=0, sc=1, delta=0 (q in 0..2, W=6 u32 words/tile)
  - Exact uniform centre = 1.0, sd = 0.707106781186548, a_ldlq = 0.9072, unit_f32 = 1.2829744815826416 (0x3FA43882)
"""
NAME = 'fq0p75'
RATES = (0.75,)
EFFORTS = {
    "1x": (512, 0.9072),
    "2x": (1024, 0.9072),
    "fast": (256, 0.9072),
    "e1": (512, 0.9072),
}
DEFAULT_EFFORT = "1x"
MU = 1.0
SD = 0.7071067811865476
UNIT_F32 = 1.2829744815826416   # fp32 0x3FA43882 (1.12x LDLQ-fitted across 3 architectures)
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    0.75: dict(
        coarse_kind='V16_TERN', mode_id=17, L=32, kS_c=12, f_bits=0, kS=12, V=16,
        sc=1, delta=0, max_c=2, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 0.9072 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
