# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq3p5 (FITQ 2.0-dev): 3.5-bit unified split-trellis code (Q2 coarse + 2-bit planar fine).

Bit-for-bit identical math and tile layout to FITQ 1.0's corresponding split-trellis code (K_FITQ10 shared constants),
so starts=1 runs directly on the existing fused CUDA split-trellis kernels while starts>1 uses the cyclic multi-start
FITQ 2.0-dev encoder.
  - Coarse: L=24, kS_c=6, V=4, Q2 (0..30)
  - Fine: f_bits=2, sc=1, delta=4 (q in 0..42, W=28 u32 words/tile)
  - Exact uniform centre = 21.0, sd = 7.905694150420948, a_opt = 1.15, unit_f32 = 0.14546477794647217 (0x3E14F4B8)
"""
NAME = 'fq3p5'
RATES = (3.5,)
EFFORTS = {
    "1x": (1024, 1.15),
    "2x": (2048, 1.15),
    "fast": (512, 1.15),
    "e1": (1024, 1.15),
}
DEFAULT_EFFORT = "1x"
MU = 21.0
SD = 7.905694150420948
UNIT_F32 = 0.14546477794647217   # fp32 0x3E14F4B8
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
SPLIT = {
    3.5: dict(L=24, kS_c=6, f_bits=2, kS=14, V=4, is_q2=1, sc=1, delta=4, K0=K0, K1=K1),
}
FITQ2 = {
    3.5: dict(
        coarse_kind='Q2', mode_id=1, L=24, kS_c=6, f_bits=2, kS=14, V=4,
        sc=1, delta=4, max_c=30, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = SPLIT[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.15 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
