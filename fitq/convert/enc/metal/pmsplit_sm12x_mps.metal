// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bot.dev Labs (contributed to FITQ)
// Apple Silicon Metal fused 2-pass + histogram top-K beam Viterbi encoder for FITQ 1.0 Q3
// split-trellis codes (t4 / t5 / t6: L=32, kS_c=8, LG=24, f_bits=2..4, is_q2=0, K<=512).
// Strictly 0-bit exact to FITQ 1.0 CUDA pmsplit_sm12x.cu / pmsplit.cu (safe IEEE-754).
#include <metal_stdlib>
using namespace metal;

constant uint32_t NBIN = 256u;
constant uint32_t NPB = 32u;
constant uint32_t NMAX = 64u;
constant int32_t CMAX = 45;
constant float X_LIMIT = 1e15f;

constant uint32_t c_rcp[33] = {
    0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192, 7282, 6554, 5958,
    5462, 5042, 4682, 4370, 4096, 3856, 3641, 3450, 3277, 3121, 2979, 2850,
    2731, 2622, 2521, 2428, 2341, 2260, 2185, 2115, 2048
};

constant uint8_t c_n3[48] = {
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136,
    150, 162, 172, 180, 186, 190, 192, 192, 190, 186, 180, 172, 162, 150, 136, 120,
    105, 91, 78, 66, 55, 45, 36, 28, 21, 15, 10, 6, 3, 1, 0, 0
};

constant uint8_t c_c0_cnt[4][48] = {
    {1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 7, 7, 7, 7, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 9, 9, 9, 9, 6, 6, 6, 6, 3, 3, 3, 3, 1, 1, 1, 1, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 8, 8, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 10, 10, 8, 8, 7, 7, 5, 5, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 5, 5, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 12, 12, 10, 10, 10, 10, 8, 8, 7, 7, 5, 5, 4, 4, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 8, 8, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 10, 10, 8, 8, 7, 7, 5, 5, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0},
};

constant uint8_t c_sym_c0[4][256] = {
    {0, 25, 18, 27, 20, 29, 23, 32, 25, 18, 27, 5, 30, 23, 32, 25, 3, 12, 21, 30, 23, 32, 10, 35, 28, 21, 30, 8, 17, 26, 35, 28, 6, 15, 8, 33, 26, 35, 13, 22, 31, 24, 33, 11, 20, 13, 38, 31, 9, 18, 11, 20, 29, 38, 16, 25, 18, 27, 36, 14, 23, 16, 25, 34, 12, 21, 14, 23, 16, 41, 19, 28, 21, 14, 39, 17, 26, 19, 28, 21, 15, 24, 17, 26, 19, 28, 22, 31, 24, 17, 26, 4, 29, 22, 31, 24, 2, 27, 20, 29, 22, 31, 9, 34, 27, 20, 29, 7, 16, 25, 34, 27, 5, 14, 23, 32, 25, 34, 12, 21, 30, 23, 32, 10, 19, 12, 37, 30, 8, 17, 10, 35, 28, 37, 15, 24, 17, 26, 35, 13, 22, 15, 24, 33, 11, 20, 13, 22, 31, 40, 18, 27, 20, 13, 38, 16, 25, 18, 27, 20, 14, 23, 16, 25, 18, 43, 21, 30, 23, 16, 25, 19, 28, 21, 30, 23, 1, 26, 19, 28, 21, 30, 8, 33, 26, 19, 28, 6, 31, 24, 33, 26, 4, 13, 22, 31, 24, 33, 11, 20, 29, 22, 31, 9, 18, 27, 36, 29, 7, 16, 9, 34, 27, 36, 14, 23, 16, 25, 34, 12, 21, 14, 39, 32, 10, 19, 12, 21, 30, 39, 17, 26, 19, 12, 37, 15, 24, 17, 26, 35, 13, 22, 15, 24, 17, 42, 20, 29, 22, 15, 24, 18, 27, 20, 29, 22},
    {0, 33, 35, 21, 38, 24, 26, 27, 29, 31, 32, 34, 20, 37, 23, 25, 11, 28, 30, 16, 33, 19, 21, 22, 24, 26, 27, 29, 15, 32, 18, 20, 6, 23, 25, 11, 28, 14, 16, 17, 19, 21, 22, 24, 10, 27, 13, 15, 1, 18, 20, 6, 39, 25, 27, 28, 30, 32, 33, 35, 21, 38, 24, 26, 12, 29, 31, 17, 34, 20, 22, 23, 25, 27, 28, 30, 16, 33, 19, 21, 7, 24, 26, 12, 29, 15, 17, 18, 20, 22, 23, 25, 11, 28, 14, 16, 2, 19, 21, 7, 24, 10, 12, 29, 31, 33, 34, 36, 22, 39, 25, 27, 13, 30, 32, 18, 35, 21, 23, 24, 26, 28, 29, 31, 17, 34, 20, 22, 8, 25, 27, 13, 30, 16, 18, 19, 21, 23, 24, 26, 12, 29, 15, 17, 3, 20, 22, 8, 25, 11, 13, 14, 16, 18, 35, 37, 23, 40, 26, 28, 14, 31, 33, 19, 36, 22, 24, 25, 27, 29, 30, 32, 18, 35, 21, 23, 9, 26, 28, 14, 31, 17, 19, 20, 22, 24, 25, 27, 13, 30, 16, 18, 4, 21, 23, 9, 26, 12, 14, 15, 17, 19, 20, 22, 8, 41, 27, 29, 15, 32, 34, 20, 37, 23, 25, 26, 28, 30, 31, 33, 19, 36, 22, 24, 10, 27, 29, 15, 32, 18, 20, 21, 23, 25, 26, 28, 14, 31, 17, 19, 5, 22, 24, 10, 27, 13, 15, 16, 18, 20, 21, 23, 9, 26, 12, 14},
    {0, 20, 25, 30, 19, 24, 28, 17, 22, 27, 16, 36, 25, 14, 19, 24, 13, 33, 22, 27, 16, 21, 41, 14, 19, 24, 13, 33, 38, 11, 16, 21, 10, 30, 35, 24, 13, 18, 38, 27, 16, 21, 10, 30, 35, 24, 13, 18, 7, 27, 32, 37, 10, 15, 35, 24, 29, 18, 7, 27, 32, 21, 26, 15, 4, 24, 29, 34, 23, 12, 32, 21, 26, 31, 4, 24, 29, 18, 23, 28, 1, 21, 26, 31, 20, 25, 29, 18, 23, 28, 17, 37, 26, 15, 20, 25, 14, 18, 23, 28, 17, 22, 42, 15, 20, 25, 14, 34, 39, 12, 17, 22, 11, 31, 20, 25, 14, 19, 39, 28, 17, 22, 11, 31, 36, 25, 14, 19, 8, 28, 33, 22, 11, 16, 36, 25, 30, 19, 8, 28, 33, 22, 27, 16, 5, 25, 30, 35, 8, 13, 33, 22, 27, 32, 5, 25, 30, 19, 24, 29, 2, 22, 27, 32, 21, 10, 30, 19, 24, 29, 18, 22, 27, 16, 21, 26, 15, 19, 24, 29, 18, 23, 43, 16, 21, 26, 15, 35, 24, 13, 18, 23, 12, 32, 21, 26, 15, 20, 40, 29, 18, 23, 12, 32, 37, 10, 15, 20, 9, 29, 34, 23, 12, 17, 37, 26, 31, 20, 9, 29, 34, 23, 12, 17, 6, 26, 31, 36, 9, 14, 34, 23, 28, 33, 6, 26, 31, 20, 25, 14, 3, 23, 28, 33, 22, 11, 31, 20, 25, 30, 19, 23, 28, 17, 22, 27},
    {0, 12, 24, 20, 32, 28, 25, 21, 17, 29, 25, 22, 18, 30, 26, 22, 3, 15, 27, 23, 35, 31, 12, 8, 20, 32, 28, 25, 21, 33, 13, 25, 6, 18, 30, 26, 38, 18, 15, 11, 23, 35, 31, 28, 8, 20, 16, 28, 9, 21, 33, 29, 25, 21, 18, 14, 26, 38, 34, 15, 11, 23, 19, 31, 12, 24, 20, 16, 28, 24, 21, 17, 29, 41, 21, 18, 14, 26, 22, 34, 15, 11, 23, 19, 31, 27, 24, 20, 16, 28, 24, 21, 17, 29, 25, 37, 2, 14, 26, 22, 34, 30, 27, 7, 19, 31, 27, 24, 20, 32, 12, 24, 5, 17, 29, 25, 37, 33, 14, 10, 22, 34, 30, 27, 23, 19, 15, 27, 8, 20, 32, 28, 24, 20, 17, 13, 25, 37, 33, 14, 10, 22, 18, 30, 11, 23, 35, 15, 27, 23, 20, 16, 28, 40, 20, 17, 13, 25, 21, 33, 14, 10, 22, 18, 30, 26, 23, 19, 31, 27, 23, 20, 16, 28, 24, 36, 1, 13, 25, 21, 33, 29, 26, 6, 18, 30, 26, 23, 19, 31, 27, 23, 4, 16, 28, 24, 36, 32, 13, 9, 21, 33, 29, 26, 22, 18, 14, 26, 7, 19, 31, 27, 39, 19, 16, 12, 24, 36, 32, 29, 9, 21, 17, 29, 10, 22, 34, 14, 26, 22, 19, 15, 27, 39, 35, 16, 12, 24, 20, 32, 13, 25, 21, 17, 29, 25, 22, 18, 30, 26, 22, 19, 15, 27, 23, 35},
};

constant uint8_t c_sym_rank[4][256] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 0, 1, 2, 2, 0, 0, 0, 1, 2, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 2, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 2, 1, 2, 1, 1, 0, 3, 3, 2, 0, 0, 3, 1, 4, 0, 1, 2, 1, 4, 2, 0, 0, 2, 3, 2, 0, 1, 2, 1, 3, 4, 1, 1, 2, 3, 2, 4, 1, 2, 2, 3, 4, 0, 2, 2, 3, 3, 0, 3, 3, 3, 3, 4, 1, 1, 4, 4, 4, 0, 3, 5, 2, 5, 1, 3, 5, 3, 6, 3, 2, 5, 3, 6, 4, 1, 3, 3, 0, 4, 2, 4, 2, 3, 5, 1, 2, 4, 5, 5, 4, 2, 4, 3, 5, 2, 2, 5, 3, 5, 5, 0, 4, 6, 6, 4, 2, 4, 7, 5, 7, 7, 4, 7, 5, 8, 6, 0, 6, 5, 8, 6, 9, 4, 6, 7, 6, 9, 0, 6, 5, 7, 8, 7, 3, 3, 7, 6, 8, 1, 6, 6, 4, 8, 1, 5, 6, 7, 7, 5, 3, 8, 5, 7, 8, 2, 7, 8, 1, 6, 1, 7, 3, 4, 9, 2, 5, 10, 8, 10, 5, 4, 9, 6, 1, 5, 3, 7, 5, 10, 8, 2, 6, 9, 8, 6, 2, 4, 8, 7, 10, 5, 6, 8, 5, 9, 8, 0, 9, 7, 9, 6, 10, 8, 10, 10, 8, 10},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 2, 1, 2, 0, 2, 0, 1, 0, 1, 2, 1, 0, 2, 3, 2, 1, 2, 2, 1, 3, 1, 3, 2, 0, 2, 1, 1, 1, 3, 2, 2, 3, 4, 3, 2, 2, 3, 2, 4, 0, 4, 3, 1, 3, 2, 2, 2, 4, 3, 3, 4, 2, 4, 1, 3, 0, 3, 5, 1, 5, 1, 2, 4, 2, 4, 2, 0, 4, 1, 5, 5, 1, 3, 3, 3, 2, 6, 4, 6, 4, 5, 5, 3, 3, 3, 5, 5, 0, 6, 6, 2, 4, 4, 4, 4, 7, 5, 7, 5, 3, 6, 3, 4, 0, 6, 6, 1, 7, 3, 3, 2, 5, 5, 3, 1, 6, 0, 6, 6, 3, 4, 5, 5, 1, 7, 8, 8, 7, 7, 5, 4, 6, 4, 8, 7, 0, 7, 7, 4, 5, 5, 6, 7, 8, 9, 9, 8, 4, 6, 6, 7, 0, 9, 8, 1, 8, 4, 5, 4, 6, 7, 8, 9, 2, 0, 9, 8, 5, 5, 4, 9, 2, 9, 10, 9, 8, 7, 6, 6, 8, 2, 10, 10, 2, 10, 9, 6, 6, 8, 10, 10, 10, 11, 10, 9, 6, 7, 7, 9, 0, 11, 11, 3, 11, 5, 7, 7, 9, 11, 11, 11, 2, 11, 5, 7},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 2, 2, 1, 1, 0, 0, 2, 1, 0, 1, 0, 3, 2, 0, 1, 2, 3, 2, 1, 2, 1, 4, 3, 1, 0, 3, 0, 0, 2, 0, 2, 5, 0, 2, 1, 4, 1, 3, 0, 1, 0, 6, 1, 0, 0, 0, 2, 4, 1, 0, 1, 7, 2, 3, 1, 1, 0, 5, 2, 1, 1, 2, 3, 4, 2, 2, 1, 1, 3, 2, 2, 3, 2, 5, 3, 3, 2, 2, 0, 3, 3, 4, 3, 1, 0, 1, 3, 3, 1, 2, 4, 5, 4, 3, 1, 4, 4, 4, 2, 3, 1, 6, 5, 4, 0, 5, 2, 5, 3, 4, 2, 7, 3, 5, 1, 6, 3, 6, 5, 5, 0, 8, 4, 3, 2, 4, 4, 7, 6, 3, 1, 9, 5, 6, 8, 4, 0, 8, 7, 4, 6, 3, 6, 7, 9, 5, 6, 9, 8, 6, 7, 4, 4, 8, 10, 6, 7, 4, 0, 7, 8, 5, 5, 4, 11, 5, 8, 5, 2, 5, 9, 6, 6, 5, 0, 7, 9, 6, 3, 6, 2, 4, 7, 6, 0, 8, 2, 7, 4, 5, 3, 7, 4, 7, 1, 9, 3, 8, 5, 6, 0, 8, 5, 3, 2, 6, 4, 9, 7, 5, 1, 9, 6, 8, 10, 7, 0, 10, 8, 6, 10, 4, 7, 9, 11, 7, 9, 11, 9, 7, 11, 9},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 2, 1, 0, 0, 3, 0, 1, 1, 1, 0, 2, 1, 0, 1, 1, 1, 2, 1, 2, 0, 3, 0, 2, 1, 1, 4, 3, 3, 0, 2, 1, 0, 2, 1, 2, 0, 2, 2, 1, 3, 1, 4, 2, 4, 1, 2, 0, 5, 4, 1, 3, 2, 1, 3, 2, 3, 1, 3, 1, 3, 4, 2, 5, 4, 6, 2, 3, 5, 0, 0, 2, 4, 3, 2, 2, 2, 0, 2, 4, 3, 5, 5, 2, 3, 6, 0, 3, 4, 6, 1, 2, 3, 0, 4, 3, 3, 4, 4, 3, 4, 5, 2, 6, 3, 6, 7, 7, 4, 1, 7, 2, 3, 4, 1, 5, 5, 4, 3, 5, 2, 5, 6, 6, 8, 3, 7, 0, 9, 5, 2, 8, 7, 4, 5, 2, 6, 6, 5, 5, 7, 4, 5, 7, 8, 10, 4, 8, 8, 0, 0, 3, 9, 8, 5, 5, 6, 1, 7, 6, 7, 9, 5, 6, 8, 10, 0, 5, 9, 9, 1, 4, 4, 1, 9, 6, 6, 8, 7, 8, 6, 9, 1, 6, 7, 9, 0, 7, 6, 4, 10, 2, 5, 7, 2, 10, 6, 8, 3, 8, 4, 7, 10, 9, 8, 6, 10, 1, 3, 7, 5, 11, 11, 6, 5, 10, 11, 7, 9, 11, 10, 9, 7, 11, 11, 9, 7, 11, 11, 4},
};

struct Q3FusedParams {
    uint32_t K0[4];
    uint32_t K1[4];
    int32_t f_bits;
    int32_t sc;
    int32_t delta;
    float centre;
    float unit;
    float tmul;
    int32_t B;
    int32_t n;
    int32_t K;
    int32_t persistent;
    int32_t _pad0;
    int32_t _pad1;
};

inline float lane_err_q(float xv, int32_t q, float centre, float unit) {
    const float d = xv - (float(q) - centre) * unit;
    return d * d;
}

inline uint32_t coarse_word(uint32_t A, uint32_t B) {
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline float step_err_exact(uint32_t c, threadgroup const float* tab_err) {
    float e = tab_err[c & 0xFFu];
    e += tab_err[64u + ((c >> 8) & 0xFFu)];
    e += tab_err[128u + ((c >> 16) & 0xFFu)];
    e += tab_err[192u + (c >> 24)];
    return e;
}

inline uint32_t ballot32(bool p) {
    return uint32_t(uint64_t(simd_ballot(p)));
}

inline uint32_t nth_bit32(uint32_t m, uint32_t k) {
    uint32_t pos = 0u;
    uint32_t c16 = popcount(m & 0xFFFFu);
    if (k >= c16) { k -= c16; m >>= 16; pos += 16u; }
    uint32_t c8 = popcount(m & 0xFFu);
    if (k >= c8) { k -= c8; m >>= 8; pos += 8u; }
    uint32_t c4 = popcount(m & 0xFu);
    if (k >= c4) { k -= c4; m >>= 4; pos += 4u; }
    uint32_t c2 = popcount(m & 0x3u);
    if (k >= c2) { k -= c2; m >>= 2; pos += 2u; }
    if (k >= (m & 1u)) { pos += 1u; }
    return pos;
}

inline int32_t hist_shift(uint32_t span) {
    if (span <= 256u) return 0;
    const int32_t bits = 32 - int32_t(clz(span - 1u));
    return (bits > 8) ? (bits - 8) : 0;
}

inline uint64_t shfl_xor_u64(uint64_t v, uint16_t mask) {
    uint32_t lo = simd_shuffle_xor(uint32_t(v), mask);
    uint32_t hi = simd_shuffle_xor(uint32_t(v >> 32), mask);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

inline uint64_t shfl_u64(uint64_t v, uint16_t src) {
    uint32_t lo = simd_shuffle(uint32_t(v), src);
    uint32_t hi = simd_shuffle(uint32_t(v >> 32), src);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

inline void warp_bitonic_step_u64(thread uint64_t& val, uint32_t lane, uint32_t j2, bool ascending) {
    const uint64_t other = shfl_xor_u64(val, uint16_t(j2));
    const bool take_min = (((lane & j2) == 0u) == ascending);
    val = take_min ? min(val, other) : max(val, other);
}

inline void warp_bitonic_sort64_u64(thread uint64_t& ka, thread uint64_t& kb, uint32_t lane) {
    for (uint32_t k2 = 2u; k2 <= 16u; k2 <<= 1) {
        const bool asc = ((lane & k2) == 0u);
        for (uint32_t j2 = k2 >> 1; j2 > 0u; j2 >>= 1) {
            warp_bitonic_step_u64(ka, lane, j2, asc);
            warp_bitonic_step_u64(kb, lane, j2, asc);
        }
    }
    for (uint32_t j2 = 16u; j2 > 0u; j2 >>= 1) {
        warp_bitonic_step_u64(ka, lane, j2, true);
        warp_bitonic_step_u64(kb, lane, j2, false);
    }
    const uint64_t lo = min(ka, kb);
    const uint64_t hi = max(ka, kb);
    ka = lo; kb = hi;
    for (uint32_t j2 = 16u; j2 > 0u; j2 >>= 1) {
        warp_bitonic_step_u64(ka, lane, j2, true);
        warp_bitonic_step_u64(kb, lane, j2, true);
    }
}

inline void scan_hist256(threadgroup atomic_int* h, int32_t need, uint32_t lane,
                         thread int32_t& out_eb, thread int32_t& out_prev, thread int32_t& out_meb) {
    int32_t acc = 0, ebl = int32_t(NBIN) - 1, prev = 0, meb = 0;
    for (uint32_t b0 = 0u; b0 < NBIN; b0 += 32u) {
        const int32_t hv = atomic_load_explicit(&h[b0 + lane], memory_order_relaxed);
        const int32_t inc = simd_prefix_inclusive_sum(hv);
        const uint32_t hb = ballot32(acc + inc >= need);
        if (hb) {
            const uint32_t lhit = ctz(hb);
            ebl = int32_t(b0 + lhit);
            prev = acc + simd_shuffle(inc - hv, uint16_t(lhit));
            meb = simd_shuffle(hv, uint16_t(lhit));
            break;
        }
        acc += simd_shuffle(inc, 31);
    }
    out_eb = ebl;
    out_prev = prev;
    out_meb = meb;
}

inline void scan_ccur256(threadgroup atomic_int* ccur, uint32_t lane) {
    int32_t acc = 0;
    for (uint32_t b0 = 0u; b0 < NBIN; b0 += 32u) {
        const int32_t cc = atomic_load_explicit(&ccur[b0 + lane], memory_order_relaxed);
        const int32_t inc = simd_prefix_inclusive_sum(cc);
        atomic_store_explicit(&ccur[b0 + lane], acc + (inc - cc), memory_order_relaxed);
        acc += simd_shuffle(inc, 31);
    }
}

template <int NT, int CAP>
struct Q3TG {
    enum : int {
        KM = 512,
        BUF = 1024,
        NW = NT / 32,
        HB = 9,
        HHB = 10,
        HS_DEDUP = 1024,
        RMAX = (BUF + NT - 1) / NT,
        RB = (KM + NT - 1) / NT,
        UA_U32 = 1536  // 6144 B: aliases ring+head/lst_e+lst_s, nxt+hhead, new_u+new_anc/edge
    };

    float tab_err[256];
    float e0s[256];
    atomic_int hist[256];
    uint8_t ro[256];
    float wmin[16];
    float em[4];
    float e0lb8[8];
    uint64_t wbest[16];

    float em_sum, Mmin, T, D, base, T_lo, T_hi, rho, cal;
    int32_t Kcur, eb, prev_acc, m_eb, besti, o_state, fail, tile_b;
    atomic_int cnt, next, ndrop, ecur, flag, nsup;
    atomic_uint umin, umax, umin_sel, ub, anc_min, anc_max;
    uint64_t cut;

    float xs[256];
    uint32_t bG[KM];
    float bM[KM];
    uint64_t buf[BUF];
    uint32_t anc[KM];
    uint16_t perm[KM];
    uint32_t ua[UA_U32];
};

template <int NT, int CAP>
inline uint32_t q3_hit_u(threadgroup Q3TG<NT, CAP>& S, uint32_t low) {
    return ((S.bG[low >> 8] & 0xFFFFu) << 8) | (low & 0xFFu);
}

template <int NT, int CAP>
inline void q3_predict_T(threadgroup Q3TG<NT, CAP>& S, int32_t Kcur, float target, uint32_t tid, uint32_t lane) {
    const float QINF = as_type<float>(0x7F800000u);
    threadgroup float* H01 = reinterpret_cast<threadgroup float*>(&S.hist[160]);
    threadgroup float* H23 = reinterpret_cast<threadgroup float*>(&S.hist[192]);
    threadgroup float* P   = reinterpret_cast<threadgroup float*>(&S.hist[224]);

    for (int32_t tries = 0; tries < 12; tries++) {
        const float D = S.D;
        const float inv = float(NPB) / D;
        for (int32_t i = int32_t(tid); i < 160; i += NT) atomic_store_explicit(&S.hist[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int32_t idx = int32_t(tid); idx < 256; idx += NT) {
            const int32_t v = idx >> 6;
            const int32_t cv = idx & 63;
            if (cv <= CMAX) {
                const float fa = (S.tab_err[idx] - S.em[v]) * inv;
                if (fa < float(NPB)) {
                    const int32_t bi = (fa > 0.0f) ? int32_t(fa) : 0;
                    atomic_fetch_add_explicit(&S.hist[v * int32_t(NPB) + bi], int32_t(c_n3[cv]), memory_order_relaxed);
                }
            }
        }
        const float Mmin = S.Mmin;
        for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
            const float fa = (S.bM[j] - Mmin) * inv;
            if (fa < float(NPB)) {
                const int32_t bi = (fa > 0.0f) ? int32_t(fa) : 0;
                atomic_fetch_add_explicit(&S.hist[128 + bi], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int32_t idx = int32_t(tid); idx < 256; idx += NT) {
            const int32_t pr = idx >> 7;
            const int32_t local = idx & 127;
            const int32_t ko = local >> 2;
            const int32_t sub = local & 3;
            const int32_t bA = pr * 64;
            const int32_t bB = pr * 64 + 32;
            float s = 0.0f;
            for (int32_t a = sub; a <= ko; a += 4) {
                s += float(uint32_t(atomic_load_explicit(&S.hist[bA + a], memory_order_relaxed))) *
                     float(uint32_t(atomic_load_explicit(&S.hist[bB + ko - a], memory_order_relaxed)));
            }
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            if (sub == 0) (pr ? H23 : H01)[ko] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int32_t idx = int32_t(tid); idx < 128; idx += NT) {
            const int32_t ko = idx >> 2;
            const int32_t sub = idx & 3;
            float s = 0.0f;
            for (int32_t a = sub; a <= ko; a += 4) {
                s += float(atomic_load_explicit(&S.hist[128 + a], memory_order_relaxed)) * H01[ko - a];
            }
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            if (sub == 0) P[ko] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            float q = 0.0f;
            for (uint32_t a = 0u; a <= lane; a++) q += P[a] * H23[lane - a];
            const float thr = target * 1099511627776.0f;
            const float ia = simd_prefix_inclusive_sum(q);
            const uint32_t hb = ballot32(ia >= thr);
            const int32_t k = hb ? int32_t(ctz(hb)) : int32_t(NPB);
            if (lane == 0u) {
                const float d = D / float(NPB);
                if (k >= int32_t(NPB) && tries < 11) {
                    S.D = D * 8.0f;
                    atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
                } else if (k < 10 && tries < 11) {
                    S.D = (k < 1) ? (D * 0.125f) : (float(k + 2) * d * 1.4f);
                    atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
                } else if (k >= int32_t(NPB)) {
                    S.T = QINF;
                    atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
                } else {
                    const float base = S.base;
                    float T = base + (float(k) + 1.5f) * d;
                    const float T_lo = S.T_lo, T_hi = S.T_hi;
                    if (T_lo >= 0.0f && !(T > T_lo)) {
                        if (T_hi < QINF) {
                            const uint32_t ulo = as_type<uint32_t>(T_lo), uhi = as_type<uint32_t>(T_hi);
                            T = (ulo + 1u < uhi) ? as_type<float>(ulo + ((uhi - ulo) >> 1)) : T_lo;
                        } else {
                            T = base + (T_lo - base) * 1.25f;
                            if (!(T > T_lo)) T = as_type<float>(as_type<uint32_t>(T_lo) + 1u);
                        }
                    }
                    if (T_hi < QINF && !(T < T_hi)) {
                        if (T_lo >= 0.0f) {
                            const uint32_t ulo = as_type<uint32_t>(T_lo), uhi = as_type<uint32_t>(T_hi);
                            T = (ulo + 1u < uhi) ? as_type<float>(ulo + ((uhi - ulo) >> 1)) : T_hi;
                        } else {
                            T = base + (T_hi - base) * 0.85f;
                        }
                    }
                    if ((T_lo >= 0.0f && !(T > T_lo)) || !(T < T_hi)) S.fail = 1;
                    S.T = T;
                    S.D = float(k + 2) * d * 1.4f;
                    atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&S.flag, memory_order_relaxed) == 0) break;
    }
}

template <int NT, int CAP>
inline void q3_build_rings(threadgroup Q3TG<NT, CAP>& S, int32_t Kcur, uint32_t tid) {
    constexpr int KM = Q3TG<NT, CAP>::KM;
    constexpr int HB = Q3TG<NT, CAP>::HB;
    constexpr int RB = Q3TG<NT, CAP>::RB;
    threadgroup uint16_t* ring = reinterpret_cast<threadgroup uint16_t*>(&S.ua[0]);
    threadgroup atomic_int* head = reinterpret_cast<threadgroup atomic_int*>(&S.ua[256]);
    for (int32_t hh = int32_t(tid); hh < KM; hh += NT) atomic_store_explicit(&head[hh], -1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
        const uint32_t bk = S.bG[j] & 0xFFFFu;
        const int32_t prev = atomic_exchange_explicit(&head[int32_t((bk * 0x9E3779B1u) >> (32 - HB))], j, memory_order_relaxed);
        ring[j] = uint16_t(prev);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint16_t rj[RB];
    for (int r = 0; r < RB; r++) {
        const int32_t j = r * NT + int32_t(tid);
        uint32_t out_j = uint32_t(j);
        if (j < Kcur) {
            const uint32_t bk = S.bG[j] & 0xFFFFu;
            uint32_t pn = uint32_t(ring[j]);
            while (pn != 0xFFFFu) {
                if ((S.bG[pn] & 0xFFFFu) == bk) { out_j = pn; break; }
                pn = uint32_t(ring[pn]);
            }
            if (out_j == uint32_t(j)) {
                pn = uint32_t(atomic_load_explicit(&head[int32_t((bk * 0x9E3779B1u) >> (32 - HB))], memory_order_relaxed));
                while (pn != uint32_t(j)) {
                    if ((S.bG[pn] & 0xFFFFu) == bk) { out_j = pn; break; }
                    pn = uint32_t(ring[pn]);
                }
            }
        }
        rj[r] = uint16_t(out_j);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < RB; r++) {
        const int32_t j = r * NT + int32_t(tid);
        if (j < Kcur) ring[j] = rj[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <int NT, int CAP, int UNR>
inline void q3_eval_hits(threadgroup Q3TG<NT, CAP>& S, int32_t Kcur, bool mate,
                         uint32_t K0p, uint32_t K1p, uint32_t tid, uint32_t lane, uint32_t wid) {
    constexpr int BUF = Q3TG<NT, CAP>::BUF;
    constexpr int NW = Q3TG<NT, CAP>::NW;
    const float QINF = as_type<float>(0x7F800000u);
    threadgroup uint16_t* ring = reinterpret_cast<threadgroup uint16_t*>(&S.ua[0]);
    threadgroup float* lst_e_base = reinterpret_cast<threadgroup float*>(&S.ua[256]);
    threadgroup uint8_t* lst_s_base = reinterpret_cast<threadgroup uint8_t*>(&S.ua[256 + NW * CAP]);
    threadgroup float* my_e = lst_e_base + wid * CAP;
    threadgroup uint8_t* my_s = lst_s_base + wid * CAP;
    const float T = S.T;
    const float em2 = S.em[2], em3 = S.em[3], em_sum = S.em_sum;
    const uint32_t below = (1u << lane) - 1u;
    int32_t nsup = 0;

    while (true) {
        int32_t i0 = 0;
        if (lane == 0u) i0 = atomic_fetch_add_explicit(&S.next, 32, memory_order_relaxed);
        i0 = simd_shuffle(i0, 0);
        if (i0 >= Kcur) break;
        const int32_t p = i0 + int32_t(lane);
        const bool pv = (p < Kcur);
        uint32_t j = 0u, g = 0u, rgj = 0u;
        float M = QINF;
        if (pv) {
            j = uint32_t(S.perm[p]);
            M = S.bM[j];
        }
        const bool alive = pv && (M + em_sum < T);
        const uint32_t am = ballot32(alive);
        const int32_t nv = int32_t(popcount(am));
        if (nv == 0) continue;
        if (alive) {
            g = S.bG[j];
            rgj = mate ? uint32_t(ring[j]) : j;
        }
        const uint16_t sl = (int32_t(lane) < nv) ? uint16_t(nth_bit32(am, lane)) : uint16_t(0u);
        j = simd_shuffle(j, sl);
        g = simd_shuffle(g, sl);
        M = simd_shuffle(M, sl);
        if (mate) rgj = simd_shuffle(rgj, sl);

        const uint32_t cl = g & 0xFFu;
        const uint32_t clp = simd_shuffle_up(cl, 1);
        const bool first = (int32_t(lane) < nv) && (lane == 0u || cl != clp);
        uint32_t rs = ballot32(first);

        while (rs) {
            const int32_t r0 = int32_t(ctz(rs));
            rs &= rs - 1u;
            const int32_t r1 = rs ? int32_t(ctz(rs)) : nv;
            const float mm = simd_min((int32_t(lane) >= r0 && int32_t(lane) < r1) ? M : QINF);
            if (!(mm + S.e0lb8[0] < T)) continue;
            const uint32_t clr = (simd_shuffle(g, uint16_t(r0)) & 0xFFu) << 8;

            int32_t cch = 0;
            while (cch < 8) {
                int32_t lst_n = 0;
                do {
                    if (!(mm + S.e0lb8[cch] < T)) { cch = 8; break; }
                    const int32_t pos = cch * 32 + int32_t(lane);
                    const uint32_t s = uint32_t(S.ro[pos]);
                    const uint32_t x = clr | s;
                    const uint32_t A = x * K0p, Bv = x * K1p;
                    const uint32_t c1 = ((A >> 8) & 0x0Fu) + ((A >> 12) & 0x0Fu) + ((Bv >> 8) & 0x0Fu);
                    const float e01 = S.e0s[pos] + S.tab_err[64u + c1];
                    const bool pass = (mm + ((e01 + em2) + em3) < T);
                    const uint32_t m = ballot32(pass);
                    if (pass) {
                        const int32_t o = lst_n + int32_t(popcount(m & below));
                        my_e[o] = e01;
                        my_s[o] = uint8_t(s);
                    }
                    lst_n += int32_t(popcount(m));
                    cch++;
                } while (cch < 8 && lst_n <= CAP - 32);
                if (lst_n == 0) continue;
                simdgroup_barrier(mem_flags::mem_threadgroup);

                int32_t cur = r0;
                while (cur < r1) {
                    const int32_t rem = r1 - cur;
                    const int32_t nr = (rem >= 16) ? 16 : ((rem >= 9 && rem <= 14) ? 8 : rem);
                    const int32_t rc = int32_t(c_rcp[nr]);
                    const int32_t G = (32 * rc) >> 16;
                    const int32_t gq = (int32_t(lane) * rc) >> 16;
                    const int32_t bi = int32_t(lane) - gq * nr;
                    const int32_t gi = (gq < G) ? gq : 0x10000;
                    const uint16_t src = uint16_t(cur + bi);
                    const uint32_t hi = simd_shuffle(g, src) << 8;
                    const float Mb = simd_shuffle(M, src);
                    const uint32_t jb = simd_shuffle(j, src);
                    const uint32_t rg = simd_shuffle(rgj, src);
                    const bool run_mates = mate && simd_any(rg != jb);
                    cur += nr;

                    for (int32_t e0i = 0; e0i < lst_n; e0i += UNR * G) {
                        uint32_t s_[UNR], cw_[UNR];
                        float e_[UNR], cost_[UNR];
                        bool v_[UNR];
                        for (int k = 0; k < UNR; k++) {
                            const int32_t ei = e0i + k * G + gi;
                            v_[k] = (ei < lst_n);
                            const int32_t eic = v_[k] ? ei : 0;
                            s_[k] = uint32_t(my_s[eic]);
                            e_[k] = my_e[eic];
                        }
                        for (int k = 0; k < UNR; k++) {
                            const uint32_t x = hi | s_[k];
                            cw_[k] = coarse_word(x * K0p, x * K1p);
                        }
                        for (int k = 0; k < UNR; k++) e_[k] = e_[k] + S.tab_err[128u + ((cw_[k] >> 16) & 0xFFu)];
                        bool anyh = false;
                        for (int k = 0; k < UNR; k++) {
                            cost_[k] = Mb + (e_[k] + S.tab_err[192u + (cw_[k] >> 24)]);
                            v_[k] = v_[k] && (cost_[k] < T);
                            anyh = anyh || v_[k];
                        }
                        if (simd_any(anyh)) {
                            for (int k = 0; k < UNR; k++) {
                                bool hit = v_[k];
                                const uint32_t s = s_[k];
                                const float cost = cost_[k];
                                if (run_mates) {
                                    const uint32_t hm0 = ballot32(hit);
                                    if (hm0) {
                                        uint32_t m = rg;
                                        const uint32_t mb_bits = as_type<uint32_t>(Mb);
                                        while (simd_any(hit && m != jb)) {
                                            if (hit && m != jb) {
                                                const uint32_t gm = S.bG[m];
                                                const float Mm = S.bM[m];
                                                const uint32_t xm = (gm << 8) | s;
                                                const uint32_t Am = xm * K0p, Bm = xm * K1p;
                                                const uint32_t c3 = ((Am >> 24) & 0x0Fu) + (Am >> 28) + ((Bm >> 24) & 0x0Fu);
                                                const float cm = Mm + (e_[k] + S.tab_err[192u + c3]);
                                                if (cm < cost || (cm == cost && (as_type<uint32_t>(Mm) < mb_bits ||
                                                                                 (as_type<uint32_t>(Mm) == mb_bits && gm < (hi >> 8))))) {
                                                    hit = false;
                                                }
                                                m = uint32_t(ring[m]);
                                            }
                                        }
                                        nsup += int32_t(popcount(hm0)) - int32_t(popcount(ballot32(hit)));
                                    }
                                }
                                const uint32_t hm = ballot32(hit);
                                if (hm) {
                                    int32_t base_idx = 0;
                                    if (lane == 0u) base_idx = atomic_fetch_add_explicit(&S.cnt, int32_t(popcount(hm)), memory_order_relaxed);
                                    base_idx = simd_shuffle(base_idx, 0);
                                    if (hit) {
                                        const int32_t idx = base_idx + int32_t(popcount(hm & below));
                                        if (idx < BUF) {
                                            S.buf[idx] = (uint64_t(as_type<uint32_t>(cost)) << 32) |
                                                         uint64_t((jb << 8) | s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (lane == 0u && nsup != 0) atomic_fetch_add_explicit(&S.nsup, nsup, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <int NT, int CAP>
inline int32_t q3_dedup_and_minmax(threadgroup Q3TG<NT, CAP>& S, int32_t cnt, bool mate,
                                   int32_t need_k, bool all_fit, uint32_t tid, uint32_t lane) {
    constexpr int HS = Q3TG<NT, CAP>::HS_DEDUP;
    constexpr int HB = Q3TG<NT, CAP>::HHB;
    const float QINF = as_type<float>(0x7F800000u);
    threadgroup uint16_t* nxt = reinterpret_cast<threadgroup uint16_t*>(&S.ua[0]);
    threadgroup atomic_int* hhead = reinterpret_cast<threadgroup atomic_int*>(&S.ua[512]);

    if (!mate) {
        for (int32_t h = int32_t(tid); h < HS; h += NT) atomic_store_explicit(&hhead[h], -1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int32_t i = int32_t(tid); i < cnt; i += NT) {
            const uint32_t u = q3_hit_u(S, uint32_t(S.buf[i]));
            const int32_t prev = atomic_exchange_explicit(&hhead[int32_t((u * 0x9E3779B1u) >> (32 - HB))], i, memory_order_relaxed);
            nxt[i] = uint16_t(prev);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t dropm = 0u;
        int32_t nd = 0;
        uint32_t l_min = 0x7F800000u, l_max = 0u;
        for (int32_t i = int32_t(tid), r = 0; i < cnt; i += NT, r++) {
            const uint64_t kv = S.buf[i];
            const uint32_t low = uint32_t(kv);
            const uint32_t cost = uint32_t(kv >> 32);
            const uint32_t j1 = low >> 8;
            const uint32_t g1 = S.bG[j1];
            const uint32_t uv = ((g1 & 0xFFFFu) << 8) | (low & 0xFFu);
            int32_t p = atomic_load_explicit(&hhead[int32_t((uv * 0x9E3779B1u) >> (32 - HB))], memory_order_relaxed);
            bool drop = false;
            if (!(p == i && nxt[i] == 0xFFFFu)) {
                while (p >= 0) {
                    if (p != i) {
                        const uint64_t kv2 = S.buf[p];
                        const uint32_t low2 = uint32_t(kv2);
                        if (((low2 ^ low) & 0xFFu) == 0u) {
                            const uint32_t j2 = low2 >> 8;
                            const uint32_t g2 = S.bG[j2];
                            if (((g2 ^ g1) & 0xFFFFu) == 0u) {
                                const uint32_t cost2 = uint32_t(kv2 >> 32);
                                bool better = cost2 < cost;
                                if (cost2 == cost) {
                                    const uint32_t m1 = as_type<uint32_t>(S.bM[j1]);
                                    const uint32_t m2 = as_type<uint32_t>(S.bM[j2]);
                                    better = (m2 < m1) || (m2 == m1 && g2 < g1);
                                }
                                if (better) { drop = true; break; }
                            }
                        }
                    }
                    const uint32_t pn = uint32_t(nxt[p]);
                    p = (pn == 0xFFFFu) ? -1 : int32_t(pn);
                }
            }
            if (drop) {
                dropm |= (1u << r);
                nd++;
            } else {
                l_min = min(l_min, cost);
                l_max = max(l_max, cost);
            }
        }
        nd = simd_sum(nd);
        l_min = simd_min(l_min);
        l_max = simd_max(l_max);
        if (lane == 0u) {
            if (nd != 0) atomic_fetch_add_explicit(&S.ndrop, nd, memory_order_relaxed);
            atomic_fetch_min_explicit(&S.umin, l_min, memory_order_relaxed);
            atomic_fetch_max_explicit(&S.umax, l_max, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int32_t nu = cnt - atomic_load_explicit(&S.ndrop, memory_order_relaxed);
        if (nu < need_k && !all_fit && S.T != QINF) return nu;
        for (int32_t i = int32_t(tid), r = 0; i < cnt; i += NT, r++) {
            if ((dropm >> r) & 1u) S.buf[i] = 0xFFFFFFFFFFFFFFFFull;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return nu;
    }

    uint32_t l_min = 0x7F800000u, l_max = 0u;
    for (int32_t i = int32_t(tid); i < cnt; i += NT) {
        const uint32_t uc = uint32_t(S.buf[i] >> 32);
        l_min = min(l_min, uc);
        l_max = max(l_max, uc);
    }
    l_min = simd_min(l_min);
    l_max = simd_max(l_max);
    if (lane == 0u) {
        atomic_fetch_min_explicit(&S.umin, l_min, memory_order_relaxed);
        atomic_fetch_max_explicit(&S.umax, l_max, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return cnt;
}

template <int NT, int CAP>
inline bool q3_select_beam(threadgroup Q3TG<NT, CAP>& S, int32_t cnt, int32_t nu, int32_t K,
                           bool pass1, int32_t t, int32_t h_pass1, device uint32_t* bt_row,
                           uint32_t tid, uint32_t lane, uint32_t wid) {
    constexpr int RMAX = Q3TG<NT, CAP>::RMAX;
    const bool all = (nu <= K);
    const uint32_t below = (1u << lane) - 1u;

    uint32_t edge_lo = 0u;
    int32_t sh = 0;
    uint64_t cut = 0xFFFFFFFFFFFFFFFFull;

    if (!all) {
        edge_lo = atomic_load_explicit(&S.umin, memory_order_relaxed);
        const uint32_t umax = atomic_load_explicit(&S.umax, memory_order_relaxed);
        int32_t need = K;
        int32_t m_eb = nu;

        if (umax > edge_lo) {
            sh = hist_shift(umax - edge_lo + 1u);
            while (true) {
                for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                    const uint64_t kv = S.buf[i];
                    if (kv != 0xFFFFFFFFFFFFFFFFull) {
                        const uint32_t uc = uint32_t(kv >> 32);
                        if (uc >= edge_lo && ((uc - edge_lo) >> sh) < NBIN) {
                            atomic_fetch_add_explicit(&S.hist[int32_t((uc - edge_lo) >> sh)], 1, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0u) {
                    int32_t ebl, prev, meb;
                    scan_hist256(&S.hist[0], need, lane, ebl, prev, meb);
                    if (lane == 0u) {
                        S.eb = ebl; S.prev_acc = prev; S.m_eb = meb;
                        atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t eb = uint32_t(S.eb);
                m_eb = S.m_eb;
                need -= S.prev_acc;
                edge_lo += eb << sh;
                if (m_eb == need || m_eb <= 64 || sh == 0) break;
                sh = (sh > 8) ? (sh - 8) : 0;
                for (int32_t i = int32_t(tid); i < int32_t(NBIN); i += NT) atomic_store_explicit(&S.hist[i], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            sh = 0;
        }

        if (m_eb > need) {
            threadgroup uint64_t* edge = reinterpret_cast<threadgroup uint64_t*>(&S.ua[0]);
            if (m_eb <= 64) {
                for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                    const uint64_t kv = S.buf[i];
                    if (kv != 0xFFFFFFFFFFFFFFFFull) {
                        const uint32_t uc = uint32_t(kv >> 32);
                        if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
                            const int32_t pos = atomic_fetch_add_explicit(&S.ecur, 1, memory_order_relaxed);
                            edge[pos] = (kv & 0xFFFFFFFF00000000ull) | uint64_t(q3_hit_u(S, uint32_t(kv)));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0u) {
                    uint64_t ka = (int32_t(lane) < m_eb) ? edge[lane] : 0xFFFFFFFFFFFFFFFFull;
                    uint64_t kb = (int32_t(lane) + 32 < m_eb) ? edge[lane + 32u] : 0xFFFFFFFFFFFFFFFFull;
                    warp_bitonic_sort64_u64(ka, kb, lane);
                    const int32_t ri = need - 1;
                    const uint64_t v = (ri < 32) ? shfl_u64(ka, uint16_t(ri)) : shfl_u64(kb, uint16_t(ri - 32));
                    if (lane == 0u) S.cut = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                cut = S.cut;
            } else {
                uint32_t u_lo = 0u;
                int32_t u_sh = 16;
                while (true) {
                    for (int32_t i = int32_t(tid); i < int32_t(NBIN); i += NT) atomic_store_explicit(&S.hist[i], 0, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                        const uint64_t kv = S.buf[i];
                        if (kv != 0xFFFFFFFFFFFFFFFFull) {
                            const uint32_t uc = uint32_t(kv >> 32);
                            if (uc == edge_lo) {
                                const uint32_t uv = q3_hit_u(S, uint32_t(kv));
                                if (uv >= u_lo && ((uv - u_lo) >> u_sh) < NBIN) {
                                    atomic_fetch_add_explicit(&S.hist[int32_t((uv - u_lo) >> u_sh)], 1, memory_order_relaxed);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0u) {
                        int32_t ebl, prev, meb;
                        scan_hist256(&S.hist[0], need, lane, ebl, prev, meb);
                        if (lane == 0u) {
                            S.eb = ebl; S.prev_acc = prev; S.m_eb = meb;
                            atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint32_t eb = uint32_t(S.eb);
                    m_eb = S.m_eb;
                    need -= S.prev_acc;
                    u_lo += eb << u_sh;
                    if (m_eb == need || m_eb <= 64 || u_sh == 0) break;
                    u_sh = (u_sh > 8) ? (u_sh - 8) : 0;
                }
                if (m_eb == need) {
                    cut = (uint64_t(edge_lo) << 32) | uint64_t(u_lo + ((1u << u_sh) - 1u));
                } else {
                    for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                        const uint64_t kv = S.buf[i];
                        if (kv != 0xFFFFFFFFFFFFFFFFull) {
                            const uint32_t uc = uint32_t(kv >> 32);
                            if (uc == edge_lo) {
                                const uint32_t uv = q3_hit_u(S, uint32_t(kv));
                                if (uv >= u_lo && ((uv - u_lo) >> u_sh) == 0u) {
                                    const int32_t pos = atomic_fetch_add_explicit(&S.ecur, 1, memory_order_relaxed);
                                    edge[pos] = (uint64_t(edge_lo) << 32) | uint64_t(uv);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0u) {
                        uint64_t ka = (int32_t(lane) < m_eb) ? edge[lane] : 0xFFFFFFFFFFFFFFFFull;
                        uint64_t kb = (int32_t(lane) + 32 < m_eb) ? edge[lane + 32u] : 0xFFFFFFFFFFFFFFFFull;
                        warp_bitonic_sort64_u64(ka, kb, lane);
                        const int32_t ri = need - 1;
                        const uint64_t v = (ri < 32) ? shfl_u64(ka, uint16_t(ri)) : shfl_u64(kb, uint16_t(ri - 32));
                        if (lane == 0u) S.cut = v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cut = S.cut;
                }
            }
        }
    }

    const bool need_anc = pass1 && (t >= h_pass1 - 1);
    const bool check_anc = pass1 && (t >= h_pass1 + 6);
    if (tid == 0u) {
        atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
        atomic_store_explicit(&S.umin_sel, 0x7F800000u, memory_order_relaxed);
        atomic_store_explicit(&S.anc_min, 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&S.anc_max, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint32_t* new_u = &S.ua[0];
    threadgroup uint32_t* new_anc = &S.ua[512];
    uint32_t l_min = 0x7F800000u;
    uint32_t l_anc_min = 0xFFFFFFFFu, l_anc_max = 0u;

    for (int r = 0; r < RMAX; r++) {
        const int32_t i = r * NT + int32_t(tid);
        bool sel = false;
        uint32_t uc = 0u, uv = 0u, low = 0u, anc_v = 0u;
        if (i < cnt) {
            const uint64_t kv = S.buf[i];
            if (kv != 0xFFFFFFFFFFFFFFFFull) {
                uc = uint32_t(kv >> 32);
                low = uint32_t(kv);
                uv = q3_hit_u(S, low);
                sel = true;
                if (!all && uc >= edge_lo) {
                    sel = (((uc - edge_lo) >> sh) == 0u) &&
                          (((uint64_t(uc) << 32) | uint64_t(uv)) <= cut);
                }
                if (sel) {
                    l_min = min(l_min, uc);
                    if (need_anc) {
                        anc_v = (t == h_pass1 - 1) ? uv : S.anc[low >> 8];
                        if (check_anc) {
                            l_anc_min = min(l_anc_min, anc_v);
                            l_anc_max = max(l_anc_max, anc_v);
                        }
                    }
                }
            }
        }
        const uint32_t bb = ballot32(sel);
        if (bb) {
            int32_t bw = 0;
            if (lane == 0u) bw = atomic_fetch_add_explicit(&S.ecur, int32_t(popcount(bb)), memory_order_relaxed);
            bw = simd_shuffle(bw, 0);
            if (sel) {
                const int32_t k = bw + int32_t(popcount(bb & below));
                if (k < K) {
                    new_u[k] = uv;
                    S.bM[k] = as_type<float>(uc);
                    if (need_anc) new_anc[k] = anc_v;
                    if (!pass1 && bt_row != nullptr) bt_row[k] = low;
                }
            }
        }
    }
    l_min = simd_min(l_min);
    if (lane == 0u) atomic_fetch_min_explicit(&S.umin_sel, l_min, memory_order_relaxed);
    if (check_anc) {
        l_anc_min = simd_min(l_anc_min);
        l_anc_max = simd_max(l_anc_max);
        if (lane == 0u) {
            atomic_fetch_min_explicit(&S.anc_min, l_anc_min, memory_order_relaxed);
            atomic_fetch_max_explicit(&S.anc_max, l_anc_max, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const int32_t Knext = atomic_load_explicit(&S.ecur, memory_order_relaxed);
    if (Knext != (all ? nu : K)) return false;

    for (int32_t k = int32_t(tid); k < Knext; k += NT) {
        S.bG[k] = new_u[k];
        if (need_anc) S.anc[k] = new_anc[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

template <int NT, int CAP, int UNR>
inline bool q3_beam_steps(threadgroup Q3TG<NT, CAP>& S, constant Q3FusedParams& a,
                          int32_t n, int32_t n_loop, int32_t shift, bool pass1, int32_t h_pass1,
                          int32_t st, int32_t K, device uint32_t* bt_tile,
                          uint32_t tid, uint32_t lane, uint32_t wid) {
    constexpr int BUF = Q3TG<NT, CAP>::BUF;
    constexpr int NW = Q3TG<NT, CAP>::NW;
    const float QINF = as_type<float>(0x7F800000u);
    const int32_t nf = 1 << a.f_bits;
    threadgroup atomic_int* ccur = reinterpret_cast<threadgroup atomic_int*>(&S.buf[0]);

    if (tid == 0u) {
        S.bG[0] = uint32_t(st) & 0xFFFFFFu;
        S.bM[0] = 0.0f;
        S.Kcur = 1;
        S.Mmin = 0.0f;
        S.D = 1.0f;
        S.rho = 1.1f;
        S.cal = 1.0f;
        S.fail = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t t = 0; t < n_loop; t++) {
        const int32_t ph = t & 3;
        const uint32_t K0p = a.K0[ph];
        const uint32_t K1p = a.K1[ph];
        const int32_t Kcur = S.Kcur;
        int32_t tx = t + shift;
        if (tx >= n) tx -= n;

        for (int32_t idx = int32_t(tid); idx < 256; idx += NT) {
            const int32_t v = idx >> 6;
            const int32_t cv = idx & 63;
            float best_e = QINF;
            if (cv <= CMAX) {
                const float xv = S.xs[4 * tx + v];
                const int32_t base_q = a.sc * cv;
                for (int32_t f = 0; f < nf; f++) {
                    const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
                    if (e < best_e) best_e = e;
                }
            }
            S.tab_err[idx] = best_e;
            atomic_store_explicit(&ccur[idx], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute per-lane min em[0..3] cleanly for any NT (128/160/256)
        if (wid < 4u) {
            const uint32_t base_v = wid * 64u;
            const float ea = S.tab_err[base_v + lane];
            const float eb = (int32_t(lane) + 32 <= CMAX) ? S.tab_err[base_v + lane + 32u] : QINF;
            const float mv = simd_min(min(ea, eb));
            if (lane == 0u) S.em[wid] = mv;
        }
        if (wid == 0u) {
            const float ea = S.tab_err[lane];
            const float eb = (int32_t(lane) + 32 <= CMAX) ? S.tab_err[lane + 32u] : QINF;
            uint64_t ka = (uint64_t(as_type<uint32_t>(ea)) << 8) | uint64_t(lane);
            uint64_t kb = (uint64_t(as_type<uint32_t>(eb)) << 8) | uint64_t(lane + 32u);
            warp_bitonic_sort64_u64(ka, kb, lane);
            const int32_t c0_a = int32_t(ka & 63ull);
            const int32_t c0_b = int32_t(kb & 63ull);
            const int32_t cnt_a = int32_t(c_c0_cnt[ph][c0_a]);
            const int32_t cnt_b = (int32_t(lane) + 32 <= CMAX) ? int32_t(c_c0_cnt[ph][c0_b]) : 0;
            const int32_t inc_a = simd_prefix_inclusive_sum(cnt_a);
            const int32_t off_a = inc_a - cnt_a;
            const int32_t tot_a = simd_shuffle(inc_a, 31);
            const int32_t inc_b = simd_prefix_inclusive_sum(cnt_b);
            const int32_t off_b = tot_a + (inc_b - cnt_b);
            atomic_store_explicit(&S.hist[64 + c0_a], off_a, memory_order_relaxed);
            if (int32_t(lane) + 32 <= CMAX) atomic_store_explicit(&S.hist[64 + c0_b], off_b, memory_order_relaxed);
        }
        if (Kcur > 1) {
            for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                atomic_fetch_add_explicit(&ccur[S.bG[j] & 0xFFu], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float e0123 = S.em[0] + S.em[1]; e0123 += S.em[2]; e0123 += S.em[3];
            S.em_sum = e0123;
            S.base = S.Mmin + e0123;
            S.T = QINF;
            S.T_lo = -1.0f;
            S.T_hi = QINF;
        }
        for (int32_t idx = int32_t(tid); idx < 256; idx += NT) {
            const int32_t c0 = int32_t(c_sym_c0[ph][idx]);
            const int32_t pos = atomic_load_explicit(&S.hist[64 + c0], memory_order_relaxed) + int32_t(c_sym_rank[ph][idx]);
            const float e0 = S.tab_err[c0];
            S.ro[pos] = uint8_t(idx);
            S.e0s[pos] = e0;
            if ((pos & 31) == 0) {
                float lb = e0 + S.em[1]; lb += S.em[2]; lb += S.em[3];
                S.e0lb8[pos >> 5] = lb;
            }
        }
        if (wid == 0u && Kcur > 1) scan_ccur256(ccur, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (Kcur == 1) {
            if (tid == 0u) S.perm[0] = 0u;
        } else {
            for (int32_t j = int32_t(tid); j < Kcur; j += NT) {
                const int32_t pos = atomic_fetch_add_explicit(&ccur[S.bG[j] & 0xFFu], 1, memory_order_relaxed);
                S.perm[pos] = uint16_t(j);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_p1_last = pass1 && (t == n_loop - 1);
        const int32_t need_k = is_p1_last ? 1 : K;
        const bool all_fit = (Kcur * 256 <= BUF);
        const float want = is_p1_last ? min(float(K) * a.tmul, 64.0f) : (float(K) * a.tmul);
        float rho = S.rho, cal = S.cal;
        float ptarget = want * rho / cal;
        int32_t cnt = 0, nu = 0;
        bool done = false, mate = false, rings = false;

        for (int32_t attempt = 0; attempt < 16; attempt++) {
            if (!all_fit && want * rho > 0.85f * float(BUF)) mate = true;
            if (mate && !rings) {
                q3_build_rings(S, Kcur, tid);
                rings = true;
            }
            if (!all_fit) q3_predict_T(S, Kcur, ptarget, tid, lane);
            if (tid == 0u) {
                atomic_store_explicit(&S.cnt, 0, memory_order_relaxed);
                atomic_store_explicit(&S.next, 0, memory_order_relaxed);
                atomic_store_explicit(&S.nsup, 0, memory_order_relaxed);
                atomic_store_explicit(&S.ndrop, 0, memory_order_relaxed);
                atomic_store_explicit(&S.ecur, 0, memory_order_relaxed);
                atomic_store_explicit(&S.umin, 0x7F800000u, memory_order_relaxed);
                atomic_store_explicit(&S.umax, 0u, memory_order_relaxed);
            }
            for (int32_t i = int32_t(tid); i < int32_t(NBIN); i += NT) atomic_store_explicit(&S.hist[i], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (S.fail != 0) return false;

            q3_eval_hits<NT, CAP, UNR>(S, Kcur, mate, K0p, K1p, tid, lane, wid);
            cnt = atomic_load_explicit(&S.cnt, memory_order_relaxed);
            const int32_t raw = mate ? (cnt + atomic_load_explicit(&S.nsup, memory_order_relaxed)) : cnt;
            if (cnt > BUF) {
                if (all_fit) return false;
                cal = min(max(float(raw) / ptarget, 0.0625f), 16.0f);
                if (mate) {
                    rho = min(max(float(raw) / float(cnt), 1.0f), 8.0f);
                    if (tid == 0u) S.T_hi = S.T;
                    ptarget = min(want * rho / cal, ptarget * 0.9f);
                } else {
                    mate = true;
                    ptarget = min(want * rho / cal, ptarget);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            nu = q3_dedup_and_minmax(S, cnt, mate, need_k, all_fit, tid, lane);
            if (nu > 0) {
                rho = min(max(float(raw) / float(nu), 1.0f), 8.0f);
                cal = min(max(float(raw) / ptarget, 0.0625f), 16.0f);
            }
            if (nu >= need_k || all_fit || S.T == QINF) {
                done = true;
                break;
            }
            if (tid == 0u) S.T_lo = S.T;
            ptarget = min(max(1.15f * want * rho / cal, ptarget * 1.25f), ptarget * 4.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (!done || nu <= 0) return false;

        if (is_p1_last) {
            uint64_t best = 0xFFFFFFFFFFFFFFFFull;
            uint32_t best_j = 0u;
            for (int32_t i = int32_t(tid); i < cnt; i += NT) {
                const uint64_t kv = S.buf[i];
                if (kv != 0xFFFFFFFFFFFFFFFFull) {
                    const uint32_t uc = uint32_t(kv >> 32);
                    const uint32_t low = uint32_t(kv);
                    const uint32_t uv = q3_hit_u(S, low);
                    const uint64_t key = (uint64_t(uc) << 32) | uint64_t(uv);
                    if (key < best) { best = key; best_j = low >> 8; }
                }
            }
            for (uint16_t off = 16u; off > 0u; off >>= 1) {
                const uint64_t ob = shfl_xor_u64(best, off);
                const uint32_t oj = simd_shuffle_xor(best_j, off);
                if (ob < best) { best = ob; best_j = oj; }
            }
            if (lane == 0u) {
                S.wbest[wid] = best;
                atomic_store_explicit(&S.hist[wid], int32_t(best_j), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (wid == 0u) {
                best = (int32_t(lane) < NW) ? S.wbest[lane] : 0xFFFFFFFFFFFFFFFFull;
                best_j = (int32_t(lane) < NW) ? uint32_t(atomic_load_explicit(&S.hist[lane], memory_order_relaxed)) : 0u;
                for (uint16_t off = 16u; off > 0u; off >>= 1) {
                    const uint64_t ob = shfl_xor_u64(best, off);
                    const uint32_t oj = simd_shuffle_xor(best_j, off);
                    if (ob < best) { best = ob; best_j = oj; }
                }
                if (lane == 0u) {
                    if (best >= 0x7F80000000000000ull) {
                        atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
                    } else {
                        S.o_state = int32_t(S.anc[best_j]);
                        atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return (atomic_load_explicit(&S.flag, memory_order_relaxed) == 0);
        }

        device uint32_t* bt_row = pass1 ? nullptr : (bt_tile + size_t(t) * size_t(K));
        if (!q3_select_beam(S, cnt, nu, K, pass1, t, h_pass1, bt_row, tid, lane, wid)) return false;

        if (pass1 && t >= h_pass1 + 6 &&
            atomic_load_explicit(&S.anc_min, memory_order_relaxed) == atomic_load_explicit(&S.anc_max, memory_order_relaxed)) {
            if (tid == 0u) S.o_state = int32_t(atomic_load_explicit(&S.anc_min, memory_order_relaxed));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return true;
        }

        if (tid == 0u) {
            S.Kcur = min(nu, K);
            S.Mmin = as_type<float>(atomic_load_explicit(&S.umin_sel, memory_order_relaxed));
            S.rho = rho;
            if (!all_fit && S.T != QINF) S.cal = cal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return true;
}

template <int NT, int CAP>
inline void q3_close_and_reconstruct(threadgroup Q3TG<NT, CAP>& S, constant Q3FusedParams& a,
                                     int32_t b, int32_t st, device uint32_t* bt_tile,
                                     device int64_t* states_out, device int32_t* status_out,
                                     uint32_t tid, uint32_t lane, uint32_t wid) {
    constexpr int NW = Q3TG<NT, CAP>::NW;
    const float QINF = as_type<float>(0x7F800000u);
    const int32_t n = a.n, K = a.K;
    const int32_t nf = 1 << a.f_bits;

    threadgroup uint32_t* us = reinterpret_cast<threadgroup uint32_t*>(&S.buf[0]);
    threadgroup uint8_t* syms = reinterpret_cast<threadgroup uint8_t*>(&S.buf[0]) + 256;
    threadgroup float* terr = reinterpret_cast<threadgroup float*>(&S.buf[0]) + 256;
    threadgroup float* e3_sym = terr + 1024;

    const int32_t t0 = n - 4;
    const int32_t Kcur = S.Kcur;
    const uint32_t g_end = uint32_t(st) & 0xFFFFFFu;
    const uint32_t sf0 = (g_end >> 16) & 0xFFu, sf1 = (g_end >> 8) & 0xFFu, sf2 = g_end & 0xFFu;

    for (int32_t idx = int32_t(tid); idx < 1024; idx += NT) {
        const int32_t r = idx >> 8;
        const int32_t v = (idx >> 6) & 3;
        const int32_t cv = idx & 63;
        float best_e = QINF;
        if (cv <= CMAX) {
            const float xv = S.xs[4 * (t0 + r) + v];
            const int32_t base_q = a.sc * cv;
            for (int32_t f = 0; f < nf; f++) {
                const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
                if (e < best_e) best_e = e;
            }
        }
        terr[idx] = best_e;
    }
    if (tid == 0u) {
        atomic_store_explicit(&S.ub, 0x7F800000u, memory_order_relaxed);
        atomic_store_explicit(&S.next, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute wmin[0..15] for r=0..3, v=0..3 cleanly for any NT
    for (int32_t rv = int32_t(wid); rv < 16; rv += NW) {
        const int32_t base_i = rv * 64;
        const float ea = terr[base_i + int32_t(lane)];
        const float eb = (int32_t(lane) + 32 <= CMAX) ? terr[base_i + int32_t(lane) + 32] : QINF;
        const float mv = simd_min(min(ea, eb));
        if (lane == 0u) S.wmin[rv] = mv;
    }
    float e3_lmin = QINF;
    for (int32_t s = int32_t(tid); s < 256; s += NT) {
        const uint32_t s3 = (uint32_t(s) << 24) | (sf0 << 16) | (sf1 << 8) | sf2;
        const float e3v = step_err_exact(coarse_word(s3 * a.K0[3], s3 * a.K1[3]), terr + 768);
        e3_sym[s] = e3v;
        e3_lmin = min(e3_lmin, e3v);
    }
    e3_lmin = simd_min(e3_lmin);
    if (lane == 0u) atomic_store_explicit(&S.hist[64 + wid], as_type<int32_t>(e3_lmin), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float em_r3_tight = as_type<float>(atomic_load_explicit(&S.hist[64], memory_order_relaxed));
    for (int w = 1; w < NW; w++) {
        em_r3_tight = min(em_r3_tight, as_type<float>(atomic_load_explicit(&S.hist[64 + w], memory_order_relaxed)));
    }
    const float em_r0 = ((S.wmin[0] + S.wmin[1]) + S.wmin[2]) + S.wmin[3];
    const float em_r1 = ((S.wmin[4] + S.wmin[5]) + S.wmin[6]) + S.wmin[7];
    const float em_r2 = ((S.wmin[8] + S.wmin[9]) + S.wmin[10]) + S.wmin[11];

    const float m_tier = S.Mmin + 0.25f * S.D;
    uint32_t best_tot = 0x7F800000u;
    uint64_t best_key = 0xFFFFFFFFFFFFFFFFull;

    for (int32_t tier = 0; tier < 2; tier++) {
        for (int32_t j = int32_t(wid); j < Kcur; j += NW) {
            const float mj = S.bM[j];
            if ((tier == 0) ? (mj > m_tier) : (mj <= m_tier)) continue;
            float lb4 = mj + em_r0; lb4 += em_r1; lb4 += em_r2; lb4 += em_r3_tight;
            uint32_t ub_u = 0u;
            if (lane == 0u) ub_u = atomic_load_explicit(&S.ub, memory_order_relaxed);
            ub_u = simd_shuffle(ub_u, 0);
            if (lb4 > as_type<float>(ub_u)) continue;
            const uint32_t gj = S.bG[j];
            uint32_t wtot = 0x7F800000u;
            for (int32_t s0i = 0; s0i < 256; s0i += 32) {
                const uint32_t sym_v = uint32_t(s0i) + lane;
                const uint32_t s0 = (gj << 8) | sym_v;
                const uint32_t s1 = (s0 << 8) | sf0;
                const uint32_t s2 = (s1 << 8) | sf1;
                float tot = mj + step_err_exact(coarse_word(s0 * a.K0[0], s0 * a.K1[0]), terr);
                tot += step_err_exact(coarse_word(s1 * a.K0[1], s1 * a.K1[1]), terr + 256);
                tot += step_err_exact(coarse_word(s2 * a.K0[2], s2 * a.K1[2]), terr + 512);
                tot += e3_sym[sym_v];
                const uint32_t ut = as_type<uint32_t>(tot);
                const uint64_t key = (uint64_t(as_type<uint32_t>(mj)) << 32) | uint64_t((gj << 8) | sym_v);
                if (ut < best_tot || (ut == best_tot && key < best_key)) {
                    best_tot = ut;
                    best_key = key;
                }
                wtot = min(wtot, ut);
            }
            wtot = simd_min(wtot);
            if (lane == 0u) atomic_fetch_min_explicit(&S.ub, wtot, memory_order_relaxed);
        }
        if (tier == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t gtot = atomic_load_explicit(&S.ub, memory_order_relaxed);
    uint64_t win = (best_tot == gtot) ? best_key : 0xFFFFFFFFFFFFFFFFull;
    for (uint16_t off = 16u; off > 0u; off >>= 1) win = min(win, shfl_xor_u64(win, off));
    if (lane == 0u) S.wbest[wid] = win;
    if (tid == 0u) S.besti = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        win = (int32_t(lane) < NW) ? S.wbest[lane] : 0xFFFFFFFFFFFFFFFFull;
        for (uint16_t off = 16u; off > 0u; off >>= 1) win = min(win, shfl_xor_u64(win, off));
        if (lane == 0u) S.cut = win;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint64_t wkey = S.cut;
    const uint32_t wg = uint32_t(wkey) >> 8;
    for (int32_t k = int32_t(tid); k < Kcur; k += NT) {
        if (S.bG[k] == wg) S.besti = k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int32_t j = S.besti;
        if (gtot >= 0x7F800000u || wkey == 0xFFFFFFFFFFFFFFFFull || j < 0) {
            atomic_store_explicit(&S.flag, 1, memory_order_relaxed);
        } else {
            syms[t0 + 0] = uint8_t(wkey & 0xFFull);
            syms[t0 + 1] = uint8_t(sf0);
            syms[t0 + 2] = uint8_t(sf1);
            syms[t0 + 3] = uint8_t(sf2);
            for (int32_t t = t0 - 1; t >= 0; t--) {
                const uint32_t entry = bt_tile[size_t(t) * size_t(K) + size_t(j)];
                syms[t] = uint8_t(entry & 0xFFu);
                j = int32_t(entry >> 8);
            }
            uint32_t g = g_end;
            for (int32_t t = 0; t < n; t++) {
                g = ((g << 8) | uint32_t(syms[t])) & 0xFFFFFFu;
                us[t] = g;
            }
            atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&S.flag, memory_order_relaxed) != 0) {
        if (tid == 0u) status_out[b] = 1;
        return;
    }

    const uint32_t g0 = g_end;
    for (int32_t t = int32_t(tid); t < n; t += NT) {
        const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
        const uint32_t x_t = (prev_g << 8) | (us[t] & 0xFFu);
        const int32_t ph = t & 3;
        const uint32_t cw = coarse_word(x_t * a.K0[ph], x_t * a.K1[ph]);
        uint32_t f_pack = 0u;
        for (int32_t v = 0; v < 4; v++) {
            const int32_t cv = int32_t((cw >> (8 * v)) & 0xFFu);
            const float xv = S.xs[4 * t + v];
            const int32_t base_q = a.sc * cv;
            float best_e = QINF;
            int32_t best_f = 0;
            for (int32_t f = 0; f < nf; f++) {
                const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
                if (e < best_e) { best_e = e; best_f = f; }
            }
            f_pack |= (uint32_t(best_f) << (4 * v));
        }
        states_out[size_t(b) * size_t(n) + size_t(t)] = int64_t(uint64_t(x_t) | (uint64_t(f_pack) << 32));
    }
    if (tid == 0u) status_out[b] = 0;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

template <int NT, int CAP, int UNR>
inline void q3_fused_entry(
    device const float* X,
    device uint32_t* bt_pool,
    device int64_t* states_out,
    device int32_t* status_out,
    device atomic_int* tile_ctr,
    constant Q3FusedParams& a,
    threadgroup Q3TG<NT, CAP>& S,
    uint32_t tg_id,
    uint32_t tid,
    uint32_t lane,
    uint32_t wid
) {
    const size_t bt_stride = size_t(a.n - 4) * size_t(a.K);
    device uint32_t* bt_tile = bt_pool + size_t(tg_id) * bt_stride;
    const int32_t n = a.n, K = a.K;
    const int32_t h = n / 2;

    while (true) {
        int32_t b;
        if (a.persistent == 0) {
            b = int32_t(tg_id);
        } else {
            if (tid == 0u) S.tile_b = atomic_fetch_add_explicit(tile_ctr, 1, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            b = S.tile_b;
        }
        if (b >= a.B) break;

        int32_t nonfin = 0, huge = 0;
        for (int32_t i = int32_t(tid); i < n * 4; i += NT) {
            const float xv = X[size_t(b) * size_t(n * 4) + size_t(i)];
            S.xs[i] = xv;
            if (!isfinite(xv)) nonfin = 1;
            else if (fabs(xv) > X_LIMIT) huge = 1;
        }
        if (tid == 0u) {
            S.o_state = 0;
            atomic_store_explicit(&S.flag, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int32_t mask_bad = (simd_any(nonfin != 0) ? 1 : 0) | (simd_any(huge != 0) ? 2 : 0);
        if (lane == 0u && mask_bad != 0) atomic_fetch_or_explicit(&S.flag, mask_bad, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int32_t bad = atomic_load_explicit(&S.flag, memory_order_relaxed);
        if (bad != 0) {
            if (tid == 0u) status_out[b] = (bad & 1) ? -999999 : 1;
        } else {
            bool ok = q3_beam_steps<NT, CAP, UNR>(S, a, n, n, n - h, true, h, 0, K, nullptr, tid, lane, wid);
            if (ok) ok = q3_beam_steps<NT, CAP, UNR>(S, a, n, n - 4, 0, false, h, S.o_state, K, bt_tile, tid, lane, wid);
            if (!ok) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) status_out[b] = 1;
            } else {
                q3_close_and_reconstruct<NT, CAP>(S, a, b, S.o_state, bt_tile, states_out, status_out, tid, lane, wid);
            }
        }
        if (a.persistent == 0) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEFINE_Q3_KERNEL(NAME, NT, CAP, UNR) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device uint32_t* bt_pool [[buffer(1)]], \
    device int64_t* states_out [[buffer(2)]], \
    device int32_t* status_out [[buffer(3)]], \
    device atomic_int* tile_ctr [[buffer(4)]], \
    constant Q3FusedParams& a [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint wid [[simdgroup_index_in_threadgroup]] \
) { \
    threadgroup Q3TG<NT, CAP> S; \
    q3_fused_entry<NT, CAP, UNR>(X, bt_pool, states_out, status_out, tile_ctr, a, S, tg_id, tid, lane, wid); \
}

DEFINE_Q3_KERNEL(pmsplit_sm12x_nt128, 128, 128, 2)
DEFINE_Q3_KERNEL(pmsplit_sm12x_nt160, 160, 128, 2)
DEFINE_Q3_KERNEL(pmsplit_sm12x_nt256, 256, 128, 2)
