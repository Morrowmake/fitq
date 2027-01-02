// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 sm_80 tile codec (FORMAT.md v2.0, section 2-3).
//
// Supports ALL 15 unified FITQ 2.0 trellis codes (fq0p5..fq6) + plain8.
// Pure unsigned uint8 outputs q in [0, 240] (plain8: [0, 255]), feeding directly into
// sm_80 native mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 with zero ^0x80 sign flip.
//
// Attribution:
//   - FITQ 2.0 code parameters & formulas: Morrowmake/fitq (Apache-2.0 / CC BY 4.0)
//   - keep() copied/adapted and stream_quads structure adapted from circuitbreaker77/vllm-fitq-a100
//     (Copyright 2026 circuitbreaker77, Apache-2.0)
//   - __byte_perm fast-path idea for kS_c % 8 == 0: ashhart/TensorFold
#pragma once
#include <cstdint>

namespace fitq2 {

// All 15 FITQ 2.0 codes (0.50..6.00 bpw) + plain8.
enum Code : int {
  FQ0P5 = 0,
  FQ0P75,
  FQ1,
  FQ1P25,
  FQ1P5,
  FQ1P75,
  FQ2,
  FQ2P5,
  FQ3,
  FQ3P5,
  FQ4,
  FQ4P5,
  FQ5,
  FQ5P5,
  FQ6,
  PLAIN8,
  NUM_CODES
};

// mode: 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN
template <int C> struct Spec;
#define FITQ2_SPEC(C, MODE, VVAL, LBITS, KSC, WC, FBITS, WF, SC, DELTA, CENTRE, UNIT_U32) \
  template <> struct Spec<C> {                                                             \
    static constexpr int mode = MODE, V = VVAL, L = LBITS, ks_c = KSC, wc = WC;           \
    static constexpr int f_bits = FBITS, wf = WF, words = WC + WF;                        \
    static constexpr uint32_t sc = SC, delta = DELTA, unit_u32 = UNIT_U32;                \
    static constexpr float centre = CENTRE;                                               \
  }
FITQ2_SPEC(FQ0P5,  19, 16, 32,  8,  4, 0,  0, 1, 0,   1.5f, 0x3F40BFF2u);
FITQ2_SPEC(FQ0P75, 17, 16, 32, 12,  6, 0,  0, 1, 0,   1.0f, 0x3FA43882u);
FITQ2_SPEC(FQ1,    16,  8, 32,  8,  8, 0,  0, 1, 0,   7.5f, 0x3E56958Au);
FITQ2_SPEC(FQ1P25,  1,  8, 32, 10, 10, 0,  0, 1, 0,  15.0f, 0x3E18AD25u);
FITQ2_SPEC(FQ1P5,   1,  8, 32, 12, 12, 0,  0, 1, 0,  15.0f, 0x3E19EED5u);
FITQ2_SPEC(FQ1P75,  1,  4, 32,  7, 14, 0,  0, 1, 0,  15.0f, 0x3E24ED9Bu);
FITQ2_SPEC(FQ2,     2,  4, 32,  8, 16, 0,  0, 1, 0,  22.5f, 0x3E004030u);
FITQ2_SPEC(FQ2P5,   2,  4, 32, 10, 20, 0,  0, 1, 0,  22.5f, 0x3E05617Au);
FITQ2_SPEC(FQ3,     1,  4, 32,  8, 16, 1,  8, 1, 8,  19.0f, 0x3E18A01Cu);
FITQ2_SPEC(FQ3P5,   1,  4, 24,  6, 12, 2, 16, 1, 4,  21.0f, 0x3E14F4B8u);
FITQ2_SPEC(FQ4,     2,  4, 32,  8, 16, 2, 16, 1, 4,  28.5f, 0x3DF62ACFu);
FITQ2_SPEC(FQ4P5,   2,  4, 32, 10, 20, 2, 16, 1, 4,  28.5f, 0x3DFCE181u);
FITQ2_SPEC(FQ5,     2,  4, 32,  8, 16, 3, 24, 4, 7, 114.5f, 0x3D073D59u);
FITQ2_SPEC(FQ5P5,   2,  4, 24,  6, 12, 4, 32, 3, 4,  97.5f, 0x3D1DDC2Bu);
FITQ2_SPEC(FQ6,     3,  4, 32,  8, 16, 4, 32, 3, 4, 120.0f, 0x3D116618u);
#undef FITQ2_SPEC

template <> struct Spec<PLAIN8> {
  static constexpr int mode = 0, V = 4, L = 32, ks_c = 0, wc = 64;
  static constexpr int f_bits = 0, wf = 0, words = 64;
  static constexpr uint32_t sc = 1, delta = 0, unit_u32 = 0x3F800000u;
  static constexpr float centre = 128.0f;
};

template <class T> __device__ __forceinline__ void keep(T& x) {
  asm volatile("" : "+r"(x));
}
template <> __device__ __forceinline__ void keep(const uint4*& x) {
  asm volatile("" : "+l"(x));
}

__device__ __forceinline__ uint32_t hash_k0(int ph) {
  return (ph == 0) ? 0xA4B0A0D3u : (ph == 1) ? 0x56A38BFBu : (ph == 2) ? 0x67BC822Du : 0xED744423u;
}
__device__ __forceinline__ uint32_t hash_k1(int ph) {
  return (ph == 0) ? 0xCA260199u : (ph == 1) ? 0xE0A3BAE7u : (ph == 2) ? 0x30541CA5u : 0x6764AA37u;
}

// Per-lane precomputed tile step metadata for V=4 codes (fq1p75..fq6):
// lane l decodes step l (rows 0..7) and step 32+l (rows 8..15), mapping directly to mma_u8s8 a0/a1.
template <int C> struct StepV4 {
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
      f0 = g + (s < 6 ? (s >> 1) : (s - 6));
      f1 = g + (s < 6 ? (s >> 1) : (s - 5));
      fs0 = (s < 6) ? (3 * (s & 1)) : s;
      fs1 = (s < 6) ? 0 : (s == 6 ? 4 : 5);
      m0 = (s < 6) ? 0x07070707u : (s == 6 ? 0x03030303u : 0x01010101u);
      m1 = (s < 6) ? 0u : (s == 6 ? 0x04040404u : 0x06060606u);
    } else if constexpr (S::f_bits == 4) {
      f0 = S::wc + (t >> 1);
      fs0 = 4 * (t & 1);
    }
  }

  __device__ __forceinline__ uint32_t decode(uint32_t whi, uint32_t wlo,
                                             uint32_t wf0, uint32_t wf1) const {
    uint32_t x = __funnelshift_l(wlo, whi, shift);
    if constexpr (S::L == 24) x >>= 8;

    const uint32_t A = x * k0;
    uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);  // Q2: 0..30
    if constexpr (S::mode == 2) {
      const uint32_t B = x * k1;
      c += (B & 0x0F0F0F0Fu);                         // Q3: 0..45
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
      const uint32_t f = ((wf0 >> fs0) & m0) | ((wf1 >> fs1) & m1);
      return (c << 2) + f * 7u;
    } else {
      const uint32_t f = (wf0 >> fs0) & 0x0F0F0F0Fu;
      return c * 3u + (f << 2);
    }
  }
};

// Per-lane precomputed tile step metadata for sub-2-bit V=8 / V=16 codes (fq0p5..fq1p5):
// Zero warp shuffles! Lane l decodes directly into mma_u8s8 a[0] (rows 0..7) and a[1] (rows 8..15).
template <int C> struct StepSub2 {
  using S = Spec<C>;
  static_assert(S::V == 8 || S::V == 16, "StepSub2 requires V == 8 or 16");
  static constexpr int HALF_WORDS = (S::V == 8) ? (S::ks_c / 2) : (S::ks_c / 4);
  int hi, lo, hi2, lo2, shift, q_idx;
  uint32_t k0, k1;

  __device__ __forceinline__ explicit StepSub2(int lane) {
    const int s0 = (S::V == 8) ? (lane >> 1) : (lane >> 2);
    q_idx = (S::V == 8) ? (lane & 1) : (lane & 3);
    const int ph = s0 & 3;
    k0 = hash_k0(ph);
    k1 = hash_k1(ph);

    int bit = (s0 + 1) * S::ks_c - S::L;
    if (bit < 0) bit += 32 * S::wc;
    hi = bit >> 5;
    lo = (hi + 1 == S::wc) ? 0 : (hi + 1);
    hi2 = hi + HALF_WORDS < S::wc ? hi + HALF_WORDS : hi + HALF_WORDS - S::wc;
    lo2 = lo + HALF_WORDS < S::wc ? lo + HALF_WORDS : lo + HALF_WORDS - S::wc;
    shift = bit & 31;
  }

  __device__ __forceinline__ uint32_t decode(uint32_t whi, uint32_t wlo) const {
    const uint32_t x = __funnelshift_l(wlo, whi, shift);
    const uint32_t A = x * k0;
    if constexpr (S::mode == 19) {
      // fq0p5: V16_LIN
      return (A >> (2 * q_idx)) & 0x03030303u;
    } else if constexpr (S::mode == 17) {
      // fq0p75: V16_TERN
      const uint32_t Sval = A - ((A >> 1) & 0x55555555u);
      return (Sval >> (2 * q_idx)) & 0x03030303u;
    } else if constexpr (S::mode == 16) {
      // fq1: U4_V8
      return (q_idx == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else {
      // fq1p25, fq1p5: Q2_V8
      const uint32_t X = (q_idx == 0) ? A : (x * k1);
      return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    }
  }
};

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4],
                                         uint32_t b0, uint32_t b1) {
  asm(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix2(uint32_t addr, uint32_t (&r)[2]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ uint4 ld_shared_u4(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}

}  // namespace fitq2
