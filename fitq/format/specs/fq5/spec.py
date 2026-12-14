# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fq5 (FITQ 2.0-dev): 5-bit unified split-trellis code (Q3 coarse + 3-bit planar fine).

Bit-for-bit identical math and tile layout to FITQ 1.0's corresponding split-trellis code (K_FITQ10 shared constants),
so starts=1 runs directly on the existing fused CUDA split-trellis kernels while starts>1 uses the cyclic multi-start
FITQ 2.0-dev encoder.
  - Coarse: L=32, kS_c=8, V=4, Q3 (0..45)
  - Fine: f_bits=3, sc=4, delta=7 (q in 0..229, W=40 u32 words/tile)
  - Exact uniform centre = 114.5, sd = 35.738634557016866, a_opt = 1.18, unit_f32 = 0.033017490059137344 (0x3D073D59)
"""
NAME = 'fq5'
RATES = (5.0,)
EFFORTS = {
    "1x": (1024, 1.18),
    "2x": (2048, 1.18),
    "fast": (512, 1.18),
    "e1": (1024, 1.18),
}
DEFAULT_EFFORT = "1x"
MU = 114.5
SD = 35.738634557016866
UNIT_F32 = 0.033017490059137344   # fp32 0x3D073D59
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
SPLIT = {
    5.0: dict(L=32, kS_c=8, f_bits=3, kS=20, V=4, is_q2=0, sc=4, delta=7, K0=K0, K1=K1),
}
FITQ2 = {
    5.0: dict(
        coarse_kind='Q3', mode_id=2, L=32, kS_c=8, f_bits=3, kS=20, V=4,
        sc=4, delta=7, max_c=45, K0=K0, K1=K1,
    ),
}


def _cfg(rate):
    h = SPLIT[float(rate)]
    return dict(kS=h["kS"], V=h["V"])


def plane(rate, effort=DEFAULT_EFFORT):
    keep, a = EFFORTS[effort]
    unit = UNIT_F32 if a == 1.18 else a / SD
    return dict(signed=False, centre=round(256 * MU) / 256, unit=unit, keep=keep, scale="row")
