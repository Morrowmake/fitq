// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 unified CUDA tile codec for sm_80 and sm_86.
// Supports all active V=4 codes (fq1p75..fq6), V=8 codes (fq1..fq1p5), and plain8.
// Pure unsigned uint8 outputs q in [0, 240] (plain8: [0, 255]) for native mma.sync.m16n8k32.u8.s8.
//
// Design notes:
//   - kFq5Shfl=true  (1-LDS + __shfl_xor_sync(4)) used in register-tight decode_half_u2 (dec8_u2_s2).
//   - kFq5Shfl=false (2-LDS parallel) kept in decode_quad (dec8_wk_canon / p32x128).
//   - Standard int64_t byte offsets.
#pragma once

#include <cstdint>
#include "spec.h"

namespace fitq2_core {

template <class T>
__device__ __forceinline__ void keep_reg(T& x) {
  asm volatile("" : "+r"(x));
}

template <int C, bool kFq5Shfl = false>
struct StepV4 {
  using S = Spec<C>;
  static_assert(S::V == 4, "StepV4 requires V == 4");
  int hi, lo, shift;
  int f0, f1, fs0, fs1;
  uint32_t k0, k1, m0, m1;

  __device__ __forceinline__ explicit StepV4(int t) {
    const int ph = t & 3;
    k0 = hash_k0(ph);
    k1 = hash_k1(ph);

    int bit = (t + 1) * S::ks_c - S::L;
    if (bit < 0) bit += 32 * S::wc;
    hi = bit >> 5;
    lo = (hi + 1 == S::wc) ? 0 : (hi + 1);
    shift = bit & 31;

    f0 = f1 = fs0 = fs1 = 0;
    m0 = m1 = 0;
    if constexpr (S::f_bits == 1) {
      f0 = S::wc + (t >> 3);
      fs0 = (3 - (t & 7)) & 31;
    } else if constexpr (S::f_bits == 2) {
      f0 = S::wc + (t >> 2);
      fs0 = (2 - 2 * (t & 3)) & 31;
    } else if constexpr (S::f_bits == 3) {
      const int g = S::wc + 3 * (t >> 3), s = t & 7;
      if constexpr (kFq5Shfl) {
        // 1-LDS + __shfl_xor_sync(4) for register-tight decode_half_u2
        f0 = (s < 6) ? (g + (s >> 1)) : ((s == 6) ? g : (g + 2));
        f1 = f0;
        fs0 = (s < 6) ? (3 * (s & 1)) : ((s == 6) ? 6 : 5);
        fs1 = (s < 6) ? 0 : ((s == 6) ? 4 : 7);
        m0 = (s < 6) ? 0x07070707u : ((s == 6) ? 0x03030303u : 0x06060606u);
        m1 = (s < 6) ? 0u : ((s == 6) ? 0x04040404u : 0x01010101u);
      } else {
        // 2-LDS parallel for decode_quad (zero SHFL serialization)
        f0 = g + (s < 6 ? (s >> 1) : (s - 6));
        f1 = g + (s < 6 ? (s >> 1) : (s - 5));
        fs0 = (s < 6) ? (3 * (s & 1)) : s;
        fs1 = (s < 6) ? 0 : (s == 6 ? 4 : 5);
        m0 = (s < 6) ? 0x07070707u : (s == 6 ? 0x03030303u : 0x01010101u);
        m1 = (s < 6) ? 0u : (s == 6 ? 0x04040404u : 0x06060606u);
      }
    } else if constexpr (S::f_bits == 4) {
      f0 = S::wc + (t >> 1);
      fs0 = 4 * (t & 1);
    }
  }

  __device__ __forceinline__ uint32_t decode(uint32_t whi, uint32_t wlo, uint32_t wf0, uint32_t wf1) const {
    uint32_t x = __funnelshift_l(wlo, whi, shift);
    if constexpr (S::L == 24) x >>= 8;

    const uint32_t A = x * k0;
    uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);  // Q2: 0..30
    if constexpr (S::mode == 2) {
      c += (x * k1) & 0x0F0F0F0Fu;                    // Q3: 0..45
    } else if constexpr (S::mode == 3) {
      const uint32_t B = x * k1;
      c += B - 15u * ((B >> 4) & 0x0F0F0F0Fu);        // Q4: 0..60
    }

    if constexpr (S::f_bits == 0) {
      return c;
    } else if constexpr (S::f_bits == 1) {
      return c + (__funnelshift_l(wf0, wf0, fs0) & 0x08080808u);
    } else if constexpr (S::f_bits == 2) {
      return c + (__funnelshift_l(wf0, wf0, fs0) & 0x0C0C0C0Cu);
    } else if constexpr (S::f_bits == 3) {
      if constexpr (kFq5Shfl) {
        const uint32_t wf1_s = __shfl_xor_sync(0xffffffffu, wf0, 4);
        const uint32_t f = ((wf0 >> fs0) & m0) | ((wf1_s >> fs1) & m1);
        return (c << 2) + f * 7u;
      } else {
        const uint32_t f = ((wf0 >> fs0) & m0) | ((wf1 >> fs1) & m1);
        return (c << 2) + f * 7u;
      }
    } else {
      const uint32_t f = (wf0 >> fs0) & 0x0F0F0F0Fu;
      return c * 3u + (f << 2);
    }
  }
};

// Zero-shuffle V=8 decoder (fq1, fq1p25, fq1p5): lane l decodes rows 0..7 (a0) and 8..15 (a1).
template <int C>
struct StepV8 {
  using S = Spec<C>;
  static_assert(S::V == 8, "StepV8 requires V == 8");
  static constexpr int HALF_WORDS = S::ks_c / 2;
  int hi, lo, hi2, lo2, shift, q_idx;
  uint32_t k_mul;

  __device__ __forceinline__ explicit StepV8(int lane) {
    const int s0 = lane >> 1;
    q_idx = lane & 1;
    const int ph = s0 & 3;
    // For mode=1 (Q2_V8: fq1p25/fq1p5), q_idx=0 uses hash_k0 and q_idx=1 uses hash_k1; for U4_V8 (fq1), both use hash_k0.
    k_mul = (S::mode == 1 && q_idx == 1) ? hash_k1(ph) : hash_k0(ph);

    int bit = (s0 + 1) * S::ks_c - S::L;
    if (bit < 0) bit += 32 * S::wc;
    hi = bit >> 5;
    lo = (hi + 1 == S::wc) ? 0 : (hi + 1);
    hi2 = (hi + HALF_WORDS < S::wc) ? (hi + HALF_WORDS) : (hi + HALF_WORDS - S::wc);
    lo2 = (lo + HALF_WORDS < S::wc) ? (lo + HALF_WORDS) : (lo + HALF_WORDS - S::wc);
    shift = bit & 31;
  }

  __device__ __forceinline__ uint32_t decode_half(uint32_t whi, uint32_t wlo) const {
    const uint32_t x = __funnelshift_l(wlo, whi, shift);
    const uint32_t A = x * k_mul;
    if constexpr (S::mode == 16) {
      return (q_idx == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else {
      return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    }
  }
};

}  // namespace fitq2_core
