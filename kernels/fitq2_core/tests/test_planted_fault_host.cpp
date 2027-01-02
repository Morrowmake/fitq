// SPDX-License-Identifier: Apache-2.0
// Planted-fault (RED control) test for fitq2_core host verifier.
// Proves that:
//   1) Corrupting packed weight stream bits changes the output measurably.
//   2) Corrupting a row scale changes the output measurably.
//   3) Malformed spec parameters (out-of-range code_id, non-16 dims, non-power-of-two rot_in)
//      are rejected loudly with std::invalid_argument.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "fitq2_core/abi.h"
#include "fitq2_core/general_fallback_host.h"
#include "fitq2_core/spec.h"

static float f32_from_u32(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

int main() {
  using namespace fitq2_core;
  using namespace fitq2_core::general;

  constexpr int M = 2, N = 128, K = 128;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> x(M * K);
  for (float& v : x) v = dist(rng);

  const Code code = Code::FQ4;
  const CodeInfo& ci = code_info(code);
  const size_t n_words = size_t(K / 16) * size_t(N / 16) * size_t(ci.words);
  const float unit = f32_from_u32(ci.unit_u32);

  std::vector<uint32_t> raw_w(n_words);
  for (uint32_t& w : raw_w) w = rng();
  std::vector<float> s_row(N, 0.25f);

  std::vector<float> y_clean(M * N, 0.0f);
  dense_linear_general_host(
      x.data(), raw_w.data(), raw_w.size(), s_row.data(),
      nullptr, nullptr, nullptr, nullptr,
      unit, M, N, K, 128, 128, static_cast<int32_t>(code), y_clean.data());

  // Planted fault 1: flip bits in one packed weight stream word.
  auto bad_w = raw_w;
  bad_w[0] ^= 0x00FF00FFu;
  std::vector<float> y_bad_w(M * N, 0.0f);
  dense_linear_general_host(
      x.data(), bad_w.data(), bad_w.size(), s_row.data(),
      nullptr, nullptr, nullptr, nullptr,
      unit, M, N, K, 128, 128, static_cast<int32_t>(code), y_bad_w.data());
  double diff_w = 0.0;
  for (size_t i = 0; i < y_clean.size(); ++i) diff_w += std::abs(double(y_clean[i]) - double(y_bad_w[i]));
  if (!(diff_w > 1e-3)) {
    std::fprintf(stderr, "FAIL: planted weight bit-flip did not change output (diff=%.6e)\n", diff_w);
    return 1;
  }

  // Planted fault 2: perturb a single row scale.
  auto bad_s = s_row;
  bad_s[7] *= 1.5f;
  std::vector<float> y_bad_s(M * N, 0.0f);
  dense_linear_general_host(
      x.data(), raw_w.data(), raw_w.size(), bad_s.data(),
      nullptr, nullptr, nullptr, nullptr,
      unit, M, N, K, 128, 128, static_cast<int32_t>(code), y_bad_s.data());
  double diff_s = 0.0;
  for (size_t i = 0; i < y_clean.size(); ++i) diff_s += std::abs(double(y_clean[i]) - double(y_bad_s[i]));
  if (!(diff_s > 1e-3)) {
    std::fprintf(stderr, "FAIL: planted scale perturbation did not change output (diff=%.6e)\n", diff_s);
    return 1;
  }

  // Planted fault 3: invalid code_id / non-16 dims / invalid rot_in must throw.
  int caught = 0;
  auto expect_throw = [&](auto fn, const char* label) {
    try {
      fn();
      std::fprintf(stderr, "FAIL: malformed spec '%s' did not throw\n", label);
      std::exit(1);
    } catch (const std::invalid_argument&) {
      ++caught;
    }
  };
  expect_throw([&] {
    dense_linear_general_host(x.data(), raw_w.data(), raw_w.size(), s_row.data(),
                              nullptr, nullptr, nullptr, nullptr,
                              unit, M, N, K, 128, 128, 99, y_bad_w.data());
  }, "invalid_code_99");
  expect_throw([&] {
    dense_linear_general_host(x.data(), raw_w.data(), raw_w.size(), s_row.data(),
                              nullptr, nullptr, nullptr, nullptr,
                              unit, M, 130, K, 128, 128, static_cast<int32_t>(code), y_bad_w.data());
  }, "non_16_N");
  expect_throw([&] {
    dense_linear_general_host(x.data(), raw_w.data(), raw_w.size(), s_row.data(),
                              nullptr, nullptr, nullptr, nullptr,
                              unit, M, N, K, 100, 128, static_cast<int32_t>(code), y_bad_w.data());
  }, "non_pow2_rot_in");

  std::printf("[PASS] Planted-fault RED controls: weight_diff=%.3f scale_diff=%.3f malformed_rejected=%d/3\n",
              diff_w, diff_s, caught);
  return 0;
}
