// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 canonical weight repacking (GPU repack_hybrid + CPU band128 + non-128 zero-pad).
// Canonical bit-exact repack_hybrid (GPU) and band128 (CPU) layouts.
#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

#include "spec.h"

namespace fitq2_core {

// -----------------------------------------------------------------------------
// 1. GPU IMMA layout: repack_hybrid
// Input:  raw_tiles [K/16, N/16, W] uint32_t (canonical HF FITQ 2.0 tiles)
// Output: out_u4    [N/128, K/64, 8, W] uint4 (each uint4 packs 4 consecutive K-tiles
//         for the same (n_tile, word_idx): k_in_quad = 0..3 -> x,y,z,w)
// Requires N % 128 == 0, K % 64 == 0 (caller pads non-128 shapes first if needed).
// -----------------------------------------------------------------------------
inline void repack_hybrid_host(const uint32_t* raw_tiles, int N, int K, Code code, uint32_t* out_words) {
  assert(N > 0 && K > 0 && (N % 128) == 0 && (K % 64) == 0);
  const int W = code_info(code).words;
  const int nt = N / 16;
  const int bn_cnt = N / 128;
  const int qk_cnt = K / 64;

  // Layout: [bn_cnt][qk_cnt][8 n_in_bn][W word][4 k_in_quad]
  for (int bn = 0; bn < bn_cnt; ++bn) {
    for (int qk = 0; qk < qk_cnt; ++qk) {
      for (int ni = 0; ni < 8; ++ni) {
        const int n_tile = bn * 8 + ni;
        uint32_t* dst_base =
            out_words + (((static_cast<size_t>(bn) * qk_cnt + qk) * 8u + ni) * static_cast<size_t>(W)) * 4u;
        const uint32_t* s0 = raw_tiles + (static_cast<size_t>(qk * 4 + 0) * nt + n_tile) * W;
        const uint32_t* s1 = raw_tiles + (static_cast<size_t>(qk * 4 + 1) * nt + n_tile) * W;
        const uint32_t* s2 = raw_tiles + (static_cast<size_t>(qk * 4 + 2) * nt + n_tile) * W;
        const uint32_t* s3 = raw_tiles + (static_cast<size_t>(qk * 4 + 3) * nt + n_tile) * W;
        for (int w = 0; w < W; ++w) {
          dst_base[w * 4 + 0] = s0[w];
          dst_base[w * 4 + 1] = s1[w];
          dst_base[w * 4 + 2] = s2[w];
          dst_base[w * 4 + 3] = s3[w];
        }
      }
    }
  }
}

// Inverse of repack_hybrid_host for unit-test round-trip verification.
inline void unpack_hybrid_host(const uint32_t* hyb_words, int N, int K, Code code, uint32_t* out_raw_tiles) {
  assert(N > 0 && K > 0 && (N % 128) == 0 && (K % 64) == 0);
  const int W = code_info(code).words;
  const int nt = N / 16;
  const int bn_cnt = N / 128;
  const int qk_cnt = K / 64;

  for (int bn = 0; bn < bn_cnt; ++bn) {
    for (int qk = 0; qk < qk_cnt; ++qk) {
      for (int ni = 0; ni < 8; ++ni) {
        const int n_tile = bn * 8 + ni;
        const uint32_t* src_base =
            hyb_words + (((static_cast<size_t>(bn) * qk_cnt + qk) * 8u + ni) * static_cast<size_t>(W)) * 4u;
        uint32_t* d0 = out_raw_tiles + (static_cast<size_t>(qk * 4 + 0) * nt + n_tile) * W;
        uint32_t* d1 = out_raw_tiles + (static_cast<size_t>(qk * 4 + 1) * nt + n_tile) * W;
        uint32_t* d2 = out_raw_tiles + (static_cast<size_t>(qk * 4 + 2) * nt + n_tile) * W;
        uint32_t* d3 = out_raw_tiles + (static_cast<size_t>(qk * 4 + 3) * nt + n_tile) * W;
        for (int w = 0; w < W; ++w) {
          d0[w] = src_base[w * 4 + 0];
          d1[w] = src_base[w * 4 + 1];
          d2[w] = src_base[w * 4 + 2];
          d3[w] = src_base[w * 4 + 3];
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
// 2. CPU layout: band128 (strip-major: [N/128, 8 n_in_bn, K/16, W] == [N/16, K/16, W])
// Input:  raw_tiles [K/16, N/16, W] uint32_t (canonical HF FITQ 2.0 input-major tiles)
// Output: band128   [N/16, K/16, W] uint32_t (each 16-row strip contiguous along K for AVX-512 VNNI)
// Strip-major layout paired with cpu_avx512vnni.cpp::repack_in_major_to_band128.
// -----------------------------------------------------------------------------
inline void repack_band128_host(const uint32_t* raw_tiles, int N, int K, Code code, uint32_t* out_words) {
  assert(N > 0 && K > 0 && (N % 128) == 0 && (K % 16) == 0);
  const int W = code_info(code).words;
  const int nt = N / 16;
  const int kt = K / 16;
  const int bn_cnt = N / 128;

  for (int bn = 0; bn < bn_cnt; ++bn) {
    for (int ni = 0; ni < 8; ++ni) {
      const int n_tile = bn * 8 + ni;
      for (int k = 0; k < kt; ++k) {
        const uint32_t* src = raw_tiles + (static_cast<size_t>(k) * nt + n_tile) * W;
        uint32_t* dst = out_words + (static_cast<size_t>(n_tile) * kt + k) * W;
        std::memcpy(dst, src, static_cast<size_t>(W) * sizeof(uint32_t));
      }
    }
  }
}

// Direct host band128 -> repack_hybrid conversion.
inline void band128_to_hybrid_host(const uint32_t* band128_words, int N, int K, Code code, uint32_t* out_hyb) {
  assert(N > 0 && K > 0 && (N % 128) == 0 && (K % 64) == 0);
  const int W = code_info(code).words;
  const int bn_cnt = N / 128;
  const int qk_cnt = K / 64;

  for (int bn = 0; bn < bn_cnt; ++bn) {
    for (int qk = 0; qk < qk_cnt; ++qk) {
      for (int ni = 0; ni < 8; ++ni) {
        uint32_t* dst = out_hyb + (((static_cast<size_t>(bn) * qk_cnt + qk) * 8u + ni) * static_cast<size_t>(W)) * 4u;
        const size_t base = ((static_cast<size_t>(bn) * 8u + ni) * qk_cnt + qk) * 4u * static_cast<size_t>(W);
        const uint32_t* s0 = band128_words + base + 0u * static_cast<size_t>(W);
        const uint32_t* s1 = band128_words + base + 1u * static_cast<size_t>(W);
        const uint32_t* s2 = band128_words + base + 2u * static_cast<size_t>(W);
        const uint32_t* s3 = band128_words + base + 3u * static_cast<size_t>(W);
        for (int w = 0; w < W; ++w) {
          dst[w * 4 + 0] = s0[w];
          dst[w * 4 + 1] = s1[w];
          dst[w * 4 + 2] = s2[w];
          dst[w * 4 + 3] = s3[w];
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
// 3. Zero-padding helper for future non-128 shapes (costs zero runtime overhead).
// Pads [K/16, N/16, W] tiles to [K_pad/16, N_pad/16, W] with zeros in tail tiles.
// -----------------------------------------------------------------------------
inline std::vector<uint32_t> pad_tiles_to_128(
    const uint32_t* raw_tiles, int N, int K, Code code, int& N_pad, int& K_pad) {
  assert(N > 0 && K > 0 && (N % 16) == 0 && (K % 16) == 0);
  N_pad = ((N + 127) / 128) * 128;
  K_pad = ((K + 127) / 128) * 128;
  const int W = code_info(code).words;
  const int nt = N / 16, kt = K / 16;
  const int nt_p = N_pad / 16, kt_p = K_pad / 16;
  std::vector<uint32_t> out(static_cast<size_t>(kt_p) * nt_p * W, 0u);
  for (int k = 0; k < kt; ++k) {
    std::memcpy(out.data() + static_cast<size_t>(k) * nt_p * W,
                raw_tiles + static_cast<size_t>(k) * nt * W,
                static_cast<size_t>(nt) * W * sizeof(uint32_t));
  }
  return out;
}

}  // namespace fitq2_core
