# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq6 (FITQ 2.0-dev): 6-bit unified u8 trellis code (Q4 coarse + 4-bit planar fine).

  - Coarse: L=32, kS_c=8, V=4, Q4 (0..60), shared K_FITQ10 constants
  - Fine: f_bits=4, sc=3, delta=4 (q in 0..240, W=48 u32 words/tile)
  - Exact uniform centre = 120.0, sd = 33.241540277189323, a_opt = 1.18, unit_f32 = 0.0354977548122406 (0x3D116618)
"""
NAME = 'fq6'
RATES = (6.0,)
EFFORTS = {
    "1x": (1024, 1.18),
    "2x": (2048, 1.18),
    "fast": (512, 1.18),
    "e1": (1024, 1.18),
}
DEFAULT_EFFORT = "1x"
MU = 120.0
SD = 33.24154027718932
UNIT_F32 = 0.0354977548122406   # fp32 0x3D116618
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
FITQ2 = {
    6.0: dict(
        coarse_kind='Q4', mode_id=3, L=32, kS_c=8, f_bits=4, kS=24, V=4,
        sc=3, delta=4, max_c=60, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = FITQ2[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.18 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
