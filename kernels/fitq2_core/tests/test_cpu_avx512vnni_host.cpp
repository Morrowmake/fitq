// SPDX-License-Identifier: Apache-2.0
// Host unit test for the zero-VBMI AVX-512 VNNI CPU backend (src/cpu_avx512vnni.cpp).
// Skips cleanly on CPUs without AVX-512 VNNI; on capable CPUs verifies:
//   1. decode_tile_avx512 is 0-bit identical to scalar decode_tile_ref_u8 for all 11 V=4 codes.
//   2. repack_in_major_to_band128 + quant_act_a8_avx512 + matmul_a8_avx512_band128_range matches
//      fitq2_core::general::dense_linear_general_host within FP32 rounding for batch=1 and batch=4.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "fitq2_core/cpu_avx512vnni.h"
#include "fitq2_core/general_fallback_host.h"
#include "fitq2_core/spec.h"

static float f32_from_u32(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

int main() {
  using namespace fitq2_core;

  if (!cpu::has_avx512_vnni()) {
    std::printf("[SKIP] test_cpu_avx512vnni_host: host CPU does not report AVX-512 VNNI\n");
    return 0;
  }

  // 1. 0-bit tile-decode parity across all 11 V=4 codes
  for (int cid = static_cast<int>(Code::FQ1P75); cid <= static_cast<int>(Code::PLAIN8); ++cid) {
    const Code c = static_cast<Code>(cid);
    const int W = code_info(c).words;
    std::vector<uint32_t> raw(static_cast<size_t>(W));
    for (int t = 0; t < 16; ++t) {
      for (int w = 0; w < W; ++w) {
        raw[w] = static_cast<uint32_t>((t * 64 + w) * 2654435761u + cid * 17u);
      }
      uint8_t tile_avx[256], tile_ref[256];
      cpu::decode_tile_avx512(cid, raw.data(), tile_avx);
      decode_tile_ref_u8(c, raw.data(), tile_ref);
      for (int i = 0; i < 256; ++i) {
        if (tile_avx[i] != tile_ref[i]) {
          std::fprintf(stderr, "FAIL: AVX-512 decode mismatch cid=%d tile=%d idx=%d got=%u ref=%u\n",
                       cid, t, i, tile_avx[i], tile_ref[i]);
          return 1;
        }
      }
    }
  }
  std::printf("[PASS] AVX-512 VNNI tile decode: 11/11 V=4 codes 0-bit identical to scalar ref (16 tiles/code)\n");

  // 2. End-to-end band128 matmul parity vs general_fallback_host (batch=1 and batch=4)
  std::mt19937 rng(12345u);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr int N = 256, K = 256;
  double worst_rel = 0.0;
  int n_checked = 0;
  for (int cid : {static_cast<int>(Code::FQ2P5), static_cast<int>(Code::FQ4),
                  static_cast<int>(Code::FQ5), static_cast<int>(Code::PLAIN8)}) {
    const Code c = static_cast<Code>(cid);
    const CodeInfo& ci = code_info(c);
    const float unit = f32_from_u32(ci.unit_u32);
    const size_t n_words = static_cast<size_t>(K / 16) * (N / 16) * ci.words;
    std::vector<uint32_t> raw(n_words), b128(n_words);
    for (uint32_t& w : raw) w = rng();
    cpu::repack_in_major_to_band128(cid, raw.data(), b128.data(), N, K);

    std::vector<float> s_row(N);
    for (float& s : s_row) s = 0.02f + 0.03f * std::abs(dist(rng));
    std::vector<uint32_t> sign_in(K / 32), out_signs(N / 32);
    for (uint32_t& s : sign_in) s = rng();
    for (uint32_t& s : out_signs) s = rng();

    for (int batch : {1, 4}) {
      std::vector<float> x(static_cast<size_t>(batch) * K);
      for (float& v : x) v = dist(rng);

      std::vector<int8_t> x_q(static_cast<size_t>(batch) * K);
      std::vector<float> x_scale(static_cast<size_t>(batch) * (K / 128));
      std::vector<int32_t> x_sum(static_cast<size_t>(batch) * (K / 128));
      cpu::quant_act_a8_avx512(x.data(), K, batch, sign_in.data(), 128, x_q.data(), x_scale.data(), x_sum.data());

      std::vector<float> y_avx(static_cast<size_t>(batch) * N, 0.0f);
      cpu::matmul_a8_avx512_band128_range(
          cid, b128.data(), s_row.data(), unit, N, K, batch, 0, N,
          x_q.data(), x_scale.data(), x_sum.data(), out_signs.data(), 128, y_avx.data());

      std::vector<float> y_ref(static_cast<size_t>(batch) * N, 0.0f);
      general::dense_linear_general_host(
          x.data(), raw.data(), raw.size(), s_row.data(), sign_in.data(), out_signs.data(),
          nullptr, nullptr, unit, batch, N, K, 128, 128, cid, y_ref.data());

      double max_err = 0.0, sum_sq = 0.0;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_err = std::max(max_err, std::abs(double(y_avx[i]) - double(y_ref[i])));
        sum_sq += double(y_ref[i]) * double(y_ref[i]);
      }
      const double rms = std::sqrt(sum_sq / double(y_ref.size())) + 1e-12;
      const double rel = max_err / rms;
      worst_rel = std::max(worst_rel, rel);
      if (!(rel < 1e-4)) {
        std::fprintf(stderr, "FAIL: AVX-512 matmul cid=%d batch=%d rel=%.3e\n", cid, batch, rel);
        return 1;
      }
      ++n_checked;
    }
  }
  std::printf("[PASS] AVX-512 VNNI band128 matmul: %d checks (batch=1,4) vs general ref (worst_rel=%.3e)\n",
              n_checked, worst_rel);
  return 0;
}
