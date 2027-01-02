// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 normative format specification (FORMAT.md v2.0, sections 2-3).
// Single source of truth shared across sm_80, sm_86, and Cascade Lake-X AVX-512 VNNI.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define FITQ2_HD __host__ __device__ __forceinline__
#else
#define FITQ2_HD inline
#endif

namespace fitq2_core {

enum class Code : uint8_t {
  FQ0P5 = 0,
  FQ0P75 = 1,
  FQ1 = 2,
  FQ1P25 = 3,
  FQ1P5 = 4,
  FQ1P75 = 5,
  FQ2 = 6,
  FQ2P5 = 7,
  FQ3 = 8,
  FQ3P5 = 9,
  FQ4 = 10,
  FQ4P5 = 11,
  FQ5 = 12,
  FQ5P5 = 13,
  FQ6 = 14,
  PLAIN8 = 15,
  NUM_CODES = 16
};

// Coarse mode IDs matching FORMAT.md v2.0:
//   0=PLAIN8, 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN
struct CodeInfo {
  Code id;
  const char* name;
  int mode;
  int V;
  int L;
  int ks_c;
  int wc;
  int f_bits;
  int wf;
  int words;      // wc + wf (16x16 tile payload in uint32_t words; always even: 4..64)
  uint32_t sc;    // coarse multiplier
  uint32_t delta; // fine multiplier
  float centre;
  uint32_t unit_u32;
};

static constexpr CodeInfo kCodeTable[static_cast<int>(Code::NUM_CODES)] = {
    {Code::FQ0P5,  "fq0p5",  19, 16, 32,  8,  4, 0,  0,  4, 1u, 0u,   1.5f, 0x3F40BFF2u},
    {Code::FQ0P75, "fq0p75", 17, 16, 32, 12,  6, 0,  0,  6, 1u, 0u,   1.0f, 0x3FA43882u},
    {Code::FQ1,    "fq1",    16,  8, 32,  8,  8, 0,  0,  8, 1u, 0u,   7.5f, 0x3E56958Au},
    {Code::FQ1P25, "fq1p25",  1,  8, 32, 10, 10, 0,  0, 10, 1u, 0u,  15.0f, 0x3E18AD25u},
    {Code::FQ1P5,  "fq1p5",   1,  8, 32, 12, 12, 0,  0, 12, 1u, 0u,  15.0f, 0x3E19EED5u},
    {Code::FQ1P75, "fq1p75",  1,  4, 32,  7, 14, 0,  0, 14, 1u, 0u,  15.0f, 0x3E24ED9Bu},
    {Code::FQ2,    "fq2",     2,  4, 32,  8, 16, 0,  0, 16, 1u, 0u,  22.5f, 0x3E004030u},
    {Code::FQ2P5,  "fq2p5",   2,  4, 32, 10, 20, 0,  0, 20, 1u, 0u,  22.5f, 0x3E05617Au},
    {Code::FQ3,    "fq3",     1,  4, 32,  8, 16, 1,  8, 24, 1u, 8u,  19.0f, 0x3E18A01Cu},
    {Code::FQ3P5,  "fq3p5",   1,  4, 24,  6, 12, 2, 16, 28, 1u, 4u,  21.0f, 0x3E14F4B8u},
    {Code::FQ4,    "fq4",     2,  4, 32,  8, 16, 2, 16, 32, 1u, 4u,  28.5f, 0x3DF62ACFu},
    {Code::FQ4P5,  "fq4p5",   2,  4, 32, 10, 20, 2, 16, 36, 1u, 4u,  28.5f, 0x3DFCE181u},
    {Code::FQ5,    "fq5",     2,  4, 32,  8, 16, 3, 24, 40, 4u, 7u, 114.5f, 0x3D073D59u},
    {Code::FQ5P5,  "fq5p5",   2,  4, 24,  6, 12, 4, 32, 44, 3u, 4u,  97.5f, 0x3D1DDC2Bu},
    {Code::FQ6,    "fq6",     3,  4, 32,  8, 16, 4, 32, 48, 3u, 4u, 120.0f, 0x3D116618u},
    {Code::PLAIN8, "plain8",  0,  4, 32,  0, 64, 0,  0, 64, 1u, 0u, 128.0f, 0x3F800000u},
};

inline constexpr const CodeInfo& code_info(Code c) {
  return kCodeTable[static_cast<int>(c)];
}

inline const char* code_name(Code c) {
  const int idx = static_cast<int>(c);
  return (idx >= 0 && idx < static_cast<int>(Code::NUM_CODES)) ? kCodeTable[idx].name : "invalid";
}

inline bool code_from_name(const char* name, Code& out) {
  if (!name) return false;
  for (int i = 0; i < static_cast<int>(Code::NUM_CODES); ++i) {
    if (std::strcmp(kCodeTable[i].name, name) == 0) {
      out = kCodeTable[i].id;
      return true;
    }
  }
  return false;
}

inline float unit_float(Code c) {
  uint32_t u = code_info(c).unit_u32;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

template <int C>
struct Spec {
  static constexpr CodeInfo kInfo = kCodeTable[C];
  static constexpr int mode = kInfo.mode;
  static constexpr int V = kInfo.V;
  static constexpr int L = kInfo.L;
  static constexpr int ks_c = kInfo.ks_c;
  static constexpr int wc = kInfo.wc;
  static constexpr int f_bits = kInfo.f_bits;
  static constexpr int wf = kInfo.wf;
  static constexpr int words = kInfo.words;
  static constexpr uint32_t sc = kInfo.sc;
  static constexpr uint32_t delta = kInfo.delta;
  static constexpr float centre = kInfo.centre;
  static constexpr uint32_t unit_u32 = kInfo.unit_u32;
};

FITQ2_HD constexpr uint32_t hash_k0(int ph) {
  return (ph == 0) ? 0xA4B0A0D3u : (ph == 1) ? 0x56A38BFBu : (ph == 2) ? 0x67BC822Du : 0xED744423u;
}
FITQ2_HD constexpr uint32_t hash_k1(int ph) {
  return (ph == 0) ? 0xCA260199u : (ph == 1) ? 0xE0A3BAE7u : (ph == 2) ? 0x30541CA5u : 0x6764AA37u;
}

// Normative host reference decoder for a single 16x16 FITQ 2.0 tile (FORMAT.md v2.0).
// Outputs 256 unsigned uint8 weights in row-major [16, 16] matching exact unsigned q in [0, 240] (plain8: [0, 255]).
inline void decode_tile_ref_u8(Code code, const uint32_t* tile_words, uint8_t out_16x16[256]) {
  const CodeInfo& info = code_info(code);
  if (code == Code::PLAIN8) {
    // plain8 tile stores 256 uint8 values directly as 64 uint32 words in row-major 16x16
    std::memcpy(out_16x16, tile_words, 256u);
    return;
  }
  const int V = info.V;
  const int n_steps = 256 / V;
  const int B = n_steps * info.ks_c;
  const int wc = info.wc;

  auto get_u32_window = [&](int step) -> uint32_t {
    int bit = (step + 1) * info.ks_c - info.L;
    if (bit < 0) bit += B;
    const int hi = bit >> 5;
    const int lo = (hi + 1 == wc) ? 0 : (hi + 1);
    const int sh = bit & 31;
    const uint64_t combined = (static_cast<uint64_t>(tile_words[hi]) << 32) | tile_words[lo];
    uint32_t x = static_cast<uint32_t>((combined >> (32 - sh)) & 0xFFFFFFFFull);
    if (info.L == 24) x >>= 8;
    return x;
  };

  auto extract_fine_v4 = [&](int step) -> uint32_t {
    if (info.f_bits == 0) return 0u;
    if (info.f_bits == 1) {
      const uint32_t w = tile_words[wc + (step >> 3)];
      const int sh = (3 - (step & 7)) & 31;
      const uint32_t rot = (sh == 0) ? w : ((w << sh) | (w >> (32 - sh)));
      return rot & 0x08080808u; // pre-scaled by delta=8
    }
    if (info.f_bits == 2) {
      const uint32_t w = tile_words[wc + (step >> 2)];
      const int sh = (2 - 2 * (step & 3)) & 31;
      const uint32_t rot = (sh == 0) ? w : ((w << sh) | (w >> (32 - sh)));
      return rot & 0x0C0C0C0Cu; // pre-scaled by delta=4
    }
    if (info.f_bits == 3) {
      const int g = wc + 3 * (step >> 3);
      const int s = step & 7;
      const uint32_t w0 = tile_words[g + (s < 6 ? (s >> 1) : (s - 6))];
      const uint32_t w1 = tile_words[g + (s < 6 ? (s >> 1) : (s - 5))];
      const int fs0 = (s < 6) ? (3 * (s & 1)) : s;
      const int fs1 = (s < 6) ? 0 : (s == 6 ? 4 : 5);
      const uint32_t m0 = (s < 6) ? 0x07070707u : (s == 6 ? 0x03030303u : 0x01010101u);
      const uint32_t m1 = (s < 6) ? 0u : (s == 6 ? 0x04040404u : 0x06060606u);
      return ((w0 >> fs0) & m0) | ((w1 >> fs1) & m1);
    }
    // f_bits == 4
    const uint32_t w = tile_words[wc + (step >> 1)];
    return (w >> (4 * (step & 1))) & 0x0F0F0F0Fu;
  };

  for (int step = 0; step < n_steps; ++step) {
    const uint32_t x = get_u32_window(step);
    const int ph = step & 3;
    const uint32_t k0 = hash_k0(ph);
    const uint32_t k1 = hash_k1(ph);
    uint32_t q_packed[4] = {};

    if (V == 4) {
      const uint32_t A = x * k0;
      uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      if (info.mode == 2) {
        c += (x * k1) & 0x0F0F0F0Fu;
      } else if (info.mode == 3) {
        const uint32_t Bw = x * k1;
        c += Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu);
      }
      uint32_t out_w = c;
      if (info.f_bits == 1 || info.f_bits == 2) {
        out_w = c + extract_fine_v4(step);
      } else if (info.f_bits == 3) {
        out_w = (c << 2) + extract_fine_v4(step) * 7u;
      } else if (info.f_bits == 4) {
        out_w = c * 3u + (extract_fine_v4(step) << 2);
      }
      q_packed[0] = out_w;
    } else if (V == 8) {
      const uint32_t A = x * k0;
      const uint32_t Bw = x * k1;
      if (info.mode == 16) {
        // U4_V8 (fq1): 8 nibbles -> 8 bytes in [0, 15]
        q_packed[0] = A & 0x0F0F0F0Fu;
        q_packed[1] = (A >> 4) & 0x0F0F0F0Fu;
      } else {
        // Q2_V8 (fq1p25, fq1p5): two Q2 words (8 bytes in [0, 30])
        q_packed[0] = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        q_packed[1] = Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu);
      }
    } else {
      // V == 16 (fq0p5, fq0p75)
      const uint32_t A = x * k0;
      for (int q = 0; q < 4; ++q) {
        const uint32_t bits2 = (A >> (2 * q)) & 0x03030303u;
        if (info.mode == 19) {
          q_packed[q] = bits2; // 0..3
        } else {
          // V16_TERN (0->0, 1->1, 2->1, 3->2)
          q_packed[q] = ((bits2 >> 1) & 0x01010101u) + (bits2 & 0x01010101u);
        }
      }
    }

    const int n_words = V / 4;
    for (int w = 0; w < n_words; ++w) {
      const int idx0 = step * V + w * 4;
      for (int b = 0; b < 4; ++b) {
        out_16x16[idx0 + b] = static_cast<uint8_t>((q_packed[w] >> (8 * b)) & 0xFFu);
      }
    }
  }
}

}  // namespace fitq2_core
