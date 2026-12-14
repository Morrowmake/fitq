# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq2 (FITQ 2.0-dev): 2-bit unified u8 trellis code (Q3 coarse).

  - Coarse: L=32, kS_c=8, V=4, Q3 (0..45), shared K_FITQ10 constants
  - Fine: f_bits=0, sc=1, delta=0 (q in 0..45, W=16 u32 words/tile)
  - Exact uniform centre = 22.5, sd = 7.984359711335656, a_opt = 1.0, unit_f32 = 0.1252448558807373 (0x3E004030)
"""
NAME = 'fq2'
RATES = (2.0,)
EFFORTS = {
    "1x": (1024, 1.0),
    "2x": (2048, 1.0),
    "fast": (512, 1.0),
    "e1": (1024, 1.0),
}
DEFAULT_EFFORT = "1x"
MU = 22.5
SD = 7.984359711335656
UNIT_F32 = 0.1252448558807373   # fp32 0x3E004030
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    2.0: dict(
        coarse_kind='Q3', mode_id=2, L=32, kS_c=8, f_bits=0, kS=8, V=4,
        sc=1, delta=0, max_c=45, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.0 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
