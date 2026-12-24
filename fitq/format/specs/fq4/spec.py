# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq4 (FITQ 2.0-dev): 4-bit unified split-trellis code (Q3 coarse + 2-bit planar fine).

Bit-for-bit identical math and tile layout to FITQ 1.0's corresponding split-trellis code (K_FITQ10 shared constants),
so starts=1 runs directly on the existing fused CUDA split-trellis kernels while starts>1 uses the cyclic multi-start
FITQ 2.0-dev encoder.
  - Coarse: L=32, kS_c=8, V=4, Q3 (0..45)
  - Fine: f_bits=2, sc=1, delta=4 (q in 0..57, W=32 u32 words/tile)
  - Exact uniform centre = 28.5, sd = 9.151502608861563, a_opt = 1.1, unit_f32 = 0.12019883841276169 (0x3DF62ACF)
"""
NAME = 'fq4'
RATES = (4.0,)
EFFORTS = {
    "1x": (1024, 1.1),
    "2x": (2048, 1.1),
    "fast": (512, 1.1),
    "e1": (1024, 1.1),
}
DEFAULT_EFFORT = "1x"
MU = 28.5
SD = 9.151502608861563
UNIT_F32 = 0.12019883841276169   # fp32 0x3DF62ACF
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
SPLIT = {
    4.0: dict(L=32, kS_c=8, f_bits=2, kS=16, V=4, is_q2=0, sc=1, delta=4, K0=K0, K1=K1),
}
FITQ2 = {
    4.0: dict(
        coarse_kind='Q3', mode_id=2, L=32, kS_c=8, f_bits=2, kS=16, V=4,
        sc=1, delta=4, max_c=45, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = SPLIT[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.1 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
