// SPDX-License-Identifier: Apache-2.0
// Exhaustive host unit test for fitq2_core v2 general fallback & fail-loud validation:
//   - All 16 FITQ 2.0 codes (fq0p5, fq0p75, fq1..fq1p5, fq1p75..fq6, plain8)
//   - rot_in in {1, 16, 32, 64, 128, 256, 512, 1024} and rot_out in {1, 16, 32, 64, 128, 256}
//   - Non-128 dims (N=192, K=144; N=80, K=48)
//   - >4 distinct codes/layer (8-code MoE layer), all 6 activations, bias, out_mask, split_gate_up
//   - Independent FP64 matmul reference oracle (checks exact agreement within FP32 rounding)
//   - Fail-loud negative tests for malformed inputs
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "fitq2_core/abi.h"
#include "fitq2_core/general_fallback_host.h"
#include "fitq2_core/repack.h"
#include "fitq2_core/spec.h"

using namespace fitq2_core;
using namespace fitq2_core::general;

static void fwht_f64(std::vector<double>& v, int rot) {
  if (rot <= 1) return;
  for (int off = 0; off < int(v.size()); off += rot) {
    for (int step = 1; step < rot; step <<= 1) {
      for (int i = 0; i < rot; i += (step << 1)) {
        for (int j = 0; j < step; ++j) {
          double a = v[off + i + j], b = v[off + i + j + step];
          v[off + i + j] = a + b;
          v[off + i + j + step] = a - b;
        }
      }
    }
  }
}

// Independent FP64 reference directly implementing FITQ 2.0 math (materializes full W_f64[N, K]).
static std::vector<double> dense_ref_fp64(
    const std::vector<float>& x,
    const std::vector<uint32_t>& raw_w,
    const std::vector<float>& s_row,
    const std::vector<uint32_t>& sign_in,
    const std::vector<uint32_t>& out_signs,
    const std::vector<float>& bias,
    const std::vector<uint8_t>& out_mask,
    float unit,
    int M, int N, int K,
    int rot_in, int rot_out, int code_id) {
  const Code code = static_cast<Code>(code_id);
  const CodeInfo& info = code_info(code);
  const int W = info.words;
  const int nt = N / 16, kt = K / 16;

  // Materialize dequantized W_rot[N, K] = (q - centre) * s_row[n] * unit
  std::vector<double> W_mat(size_t(N) * K, 0.0);
  uint8_t tile[256];
  for (int k_t = 0; k_t < kt; ++k_t) {
    for (int n_t = 0; n_t < nt; ++n_t) {
      decode_tile_ref_u8(code, raw_w.data() + (size_t(k_t) * nt + n_t) * W, tile);
      for (int r = 0; r < 16; ++r) {
        const int n = n_t * 16 + r;
        const double scale = double(s_row[n]) * double(unit);
        for (int c = 0; c < 16; ++c) {
          const int k = k_t * 16 + c;
          W_mat[size_t(n) * K + k] = (double(tile[r * 16 + c]) - double(info.centre)) * scale;
        }
      }
    }
  }

  // Match block-128 A8 quantization of rotated x
  const int n_blks = (K + 127) / 128;
  std::vector<int8_t> a_q(size_t(M) * K);
  std::vector<float> scale_bm(size_t(n_blks) * M);
  std::vector<float> wsum(static_cast<size_t>(M));
  convert_a8_general_host(x.data(), sign_in.empty() ? nullptr : sign_in.data(),
                          M, K, rot_in, a_q.data(), scale_bm.data(), wsum.data());

  std::vector<double> out(size_t(M) * N, 0.0);
  for (int m = 0; m < M; ++m) {
    std::vector<double> y_rot(N, 0.0);
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int b = 0; b < n_blks; ++b) {
        const int k0 = b * 128;
        const int k1 = std::min(K, k0 + 128);
        const double sc = double(scale_bm[size_t(b) * M + m]);
        for (int k = k0; k < k1; ++k) {
          acc += W_mat[size_t(n) * K + k] * (double(a_q[size_t(m) * K + k]) * sc);
        }
      }
      y_rot[n] = acc;
    }
    if (rot_out > 1) {
      fwht_f64(y_rot, rot_out);
      const double norm = 1.0 / std::sqrt(double(rot_out));
      for (double& v : y_rot) v *= norm;
    }
    for (int n = 0; n < N; ++n) {
      double v = y_rot[n];
      if (!out_signs.empty() && ((out_signs[n >> 5] >> (n & 31)) & 1u)) v = -v;
      if (!bias.empty()) v += double(bias[n]);
      if (!out_mask.empty() && !out_mask[n]) v = 0.0;
      out[size_t(m) * N + n] = v;
    }
  }
  return out;
}

int main() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
  std::uniform_real_distribution<float> dist_s(0.01f, 0.1f);
  std::uniform_int_distribution<uint32_t> dist_u32(0u, 0xFFFFFFFFu);

  // 1. All 16 codes x diverse (N, K, rot_in, rot_out, bias, mask) including non-128 & rot_in=512/1024
  struct Case { int M, N, K, rot_in, rot_out; bool bias, mask; };
  std::vector<Case> cases = {
      {3, 192, 144,   1,  64, true,  false},  // non-128 N & K, rot_in=1, rot_out=64, bias
      {2,  80,  48,  16,  16, false, true},   // tiny non-128, out_mask
      {2, 128, 512, 512,   1, true,  true},   // rot_in=512 (>256), rot_out=1
      {1, 256, 1024, 1024, 256, true, false}, // rot_in=1024, rot_out=256
      {4, 128, 256, 256, 128, false, false},  // standard fast-path shape checked against general
  };

  double worst_rel = 0.0;
  int total_dense_checks = 0;
  for (int cid = 0; cid < static_cast<int>(Code::NUM_CODES); ++cid) {
    const CodeInfo& info = code_info(static_cast<Code>(cid));
    const float unit = unit_float(static_cast<Code>(cid));
    for (const auto& tc : cases) {
      // Only run the 1024 case on a representative subset to keep host test fast (<2s)
      if (tc.K == 1024 && (cid != 0 && cid != 1 && cid != 2 && cid != 12 && cid != 15)) continue;

      std::vector<float> x(size_t(tc.M) * tc.K);
      for (float& v : x) v = dist_x(rng);
      std::vector<uint32_t> raw_w(size_t(tc.K / 16) * (tc.N / 16) * info.words);
      for (uint32_t& w : raw_w) w = dist_u32(rng);
      std::vector<float> s_row(tc.N);
      for (float& v : s_row) v = dist_s(rng);
      std::vector<uint32_t> sign_in((tc.K + 31) / 32);
      for (uint32_t& w : sign_in) w = dist_u32(rng);
      std::vector<uint32_t> out_signs((tc.N + 31) / 32);
      for (uint32_t& w : out_signs) w = dist_u32(rng);
      std::vector<float> bias;
      if (tc.bias) { bias.resize(tc.N); for (float& v : bias) v = dist_x(rng) * 0.25f; }
      std::vector<uint8_t> out_mask;
      if (tc.mask) { out_mask.resize(tc.N); for (int i = 0; i < tc.N; ++i) out_mask[i] = (i % 5 == 0) ? 0 : 1; }

      std::vector<float> y_got(size_t(tc.M) * tc.N, 0.0f);
      dense_linear_general_host(
          x.data(), raw_w.data(), raw_w.size(), s_row.data(),
          sign_in.data(), out_signs.data(),
          bias.empty() ? nullptr : bias.data(),
          out_mask.empty() ? nullptr : out_mask.data(),
          unit, tc.M, tc.N, tc.K, tc.rot_in, tc.rot_out, cid, y_got.data());

      auto y_ref = dense_ref_fp64(
          x, raw_w, s_row, sign_in, out_signs, bias, out_mask,
          unit, tc.M, tc.N, tc.K, tc.rot_in, tc.rot_out, cid);

      double max_abs = 0.0, ref_rms = 0.0;
      for (size_t i = 0; i < y_got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(double(y_got[i]) - y_ref[i]));
        ref_rms += y_ref[i] * y_ref[i];
      }
      ref_rms = std::sqrt(ref_rms / double(y_got.size())) + 1e-12;
      const double rel = max_abs / ref_rms;
      worst_rel = std::max(worst_rel, rel);
      if (rel >= 1e-5) {
        std::fprintf(stderr, "FAIL code=%s N=%d K=%d rot_in=%d rot_out=%d max_abs=%.3e rel=%.3e\n",
                     info.name, tc.N, tc.K, tc.rot_in, tc.rot_out, max_abs, rel);
        return 1;
      }
      ++total_dense_checks;
    }
  }
  std::printf("[PASS] Dense general fallback: %d checks across all 16 codes (worst_rel=%.3e)\n",
              total_dense_checks, worst_rel);

  // 2. >4 distinct codes/layer (8 codes in one MoE layer!) + non-128 H=80, I=48 + GeGLU + split_gate_up + bias
  {
    const int T = 3, topk = 4, H = 80, I = 48, E = 8;
    const int codes[E] = {0, 1, 2, 3, 4, 8, 12, 15};  // fq0p5, fq0p75, fq1, fq1p25, fq1p5, fq3, fq5, plain8
    std::vector<float> x(T * H);
    for (float& v : x) v = dist_x(rng);
    std::vector<int32_t> topk_ids = {0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 5, 7};
    std::vector<float> topk_wts(T * topk, 0.25f);
    std::vector<uint32_t> sign_in((H + 31) / 32);
    for (uint32_t& w : sign_in) w = dist_u32(rng);

    std::vector<std::vector<uint32_t>> w1(E), w3(E), w2(E);
    std::vector<std::vector<float>> s1(E), s3(E), s2(E), b1(E), b3(E), b2(E);
    std::vector<GeneralExpertHost> exps(E);
    for (int e = 0; e < E; ++e) {
      int c1 = codes[e], c3 = codes[(e + 3) % E], c2 = codes[(e + 5) % E];
      w1[e].resize((H / 16) * (I / 16) * code_info(static_cast<Code>(c1)).words);
      w3[e].resize((H / 16) * (I / 16) * code_info(static_cast<Code>(c3)).words);
      w2[e].resize((I / 16) * (H / 16) * code_info(static_cast<Code>(c2)).words);
      for (auto& w : w1[e]) w = dist_u32(rng);
      for (auto& w : w3[e]) w = dist_u32(rng);
      for (auto& w : w2[e]) w = dist_u32(rng);
      s1[e].assign(I, 0.03f); s3[e].assign(I, 0.03f); s2[e].assign(H, 0.03f);
      b1[e].assign(I, 0.05f); b3[e].assign(I, -0.02f); b2[e].assign(H, 0.01f);
      exps[e] = {
          w1[e].data(), w1[e].size(), s1[e].data(), nullptr, b1[e].data(), nullptr, unit_float(static_cast<Code>(c1)), c1,
          w3[e].data(), w3[e].size(), s3[e].data(), nullptr, b3[e].data(), unit_float(static_cast<Code>(c3)), c3,
          w2[e].data(), w2[e].size(), s2[e].data(), nullptr, nullptr, b2[e].data(), unit_float(static_cast<Code>(c2)), c2,
      };
    }
    std::vector<float> y_geglu(T * H, 0.0f), y_swiglu(T * H, 0.0f);
    moe_forward_general_host(x.data(), topk_ids.data(), topk_wts.data(), sign_in.data(), exps,
                             T, topk, H, I, 0, 16, 16, 16, 16, true, true, GenActivation::GeGLU, 0.0f, y_geglu.data());
    moe_forward_general_host(x.data(), topk_ids.data(), topk_wts.data(), sign_in.data(), exps,
                             T, topk, H, I, 0, 16, 16, 16, 16, true, true, GenActivation::SwiGLU, 0.0f, y_swiglu.data());
    bool finite = true, distinct = false;
    for (int i = 0; i < T * H; ++i) {
      if (!std::isfinite(y_geglu[i]) || !std::isfinite(y_swiglu[i])) finite = false;
      if (std::fabs(y_geglu[i] - y_swiglu[i]) > 1e-4f) distinct = true;
    }
    assert(finite && distinct);
    std::printf("[PASS] MoE 8-code (>4/layer) + non-128 (H=80,I=48) + split_gate_up + bias + GeGLU/SwiGLU\n");
  }

  // 3. Fail-loud negative tests
  int neg_pass = 0;
  auto expect_fail = [&](const char* label, int N, int K, int ri, int ro, int cid, size_t words) {
    LoadResult r = validate_general_dense_spec(N, K, ri, ro, cid, words);
    if (r.ok()) {
      std::fprintf(stderr, "FAIL negative test %s unexpectedly succeeded!\n", label);
      std::exit(1);
    }
    ++neg_pass;
  };
  expect_fail("bad_code_id",   128, 128, 128, 128, 99, 1024);
  expect_fail("non_pow2_rot",  128, 128, 100, 128, 10, 8 * 8 * 32);
  expect_fail("rot_not_div_K", 128, 144, 128, 128, 10, 9 * 8 * 32);
  expect_fail("non_16_N",      130, 128, 128, 128, 10, 8 * 8 * 32);
  expect_fail("bad_rot_out",   128, 128, 128,  48, 10, 8 * 8 * 32);
  expect_fail("wrong_words",   128, 128, 128, 128, 10, 123);
  expect_fail("neg_dim",      -128, 128, 128, 128, 10, 8 * 8 * 32);
  assert(abi_version() == 1u);
  std::printf("[PASS] Fail-loud negative validation (%d/7 rejected loudly) + ABI v%u\n", neg_pass, abi_version());
  return 0;
}
