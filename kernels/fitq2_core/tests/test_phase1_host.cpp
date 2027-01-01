// SPDX-License-Identifier: Apache-2.0
// Phase 1 host verification suite for fitq2_core (abi.h, spec.h, repack.h).
// Tests:
//   1. ABI version, fail-loud fast-path validation (rot_in>256, rot_out!=128, non-128 shape,
//      GeGLU, V=16, >4 codes, gated/act mismatch).
//   2. Representative MoE descriptors (gated 3-code SwiGLU, non-gated 4-code Relu2Tanh, clamped 1-code SwiGLU).
//   3. All 16 FITQ 2.0 codes (fq0p5..fq6 + plain8): spec invariants + bit-exact repack round-trips
//      (raw -> hybrid -> raw, raw -> band128 -> hybrid == raw -> hybrid) on synthetic shapes.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "fitq2_core/abi.h"
#include "fitq2_core/repack.h"
#include "fitq2_core/spec.h"

using namespace fitq2_core;

static void test_abi_and_fail_loud() {
  assert(abi_version() == FITQ2_CORE_ABI_VERSION);

  // 1) Gated 3-code SwiGLU MoE descriptor (sm_86, FP32) -> MUST PASS
  MoeLayerDesc gated3{};
  gated3.layer_idx = 0;
  gated3.arch = Arch::SM_86;
  gated3.out_dtype = OutputDtype::FP32;
  gated3.H = 2048; gated3.I = 512; gated3.E_local = 256; gated3.topk = 8;
  gated3.gated = true; gated3.act = ActivationKind::SwiGLU;
  gated3.codes_1.assign(256, static_cast<uint8_t>(Code::FQ5));
  gated3.codes_2.assign(256, static_cast<uint8_t>(Code::FQ5));
  for (int e = 0; e < 256; ++e) {
    gated3.codes_1[e] = static_cast<uint8_t>(e % 3 == 0 ? Code::FQ4P5 : (e % 3 == 1 ? Code::FQ5 : Code::FQ5P5));
    gated3.codes_2[e] = static_cast<uint8_t>(e % 3 == 0 ? Code::FQ4 : (e % 3 == 1 ? Code::FQ4P5 : Code::FQ5));
  }
  std::vector<uint8_t> d1, d2;
  auto r = validate_moe_layer(gated3, &d1, &d2);
  assert(r.ok() && d1.size() == 3 && d2.size() == 3);
  auto sc = query_moe_scratch(256, gated3.H, gated3.I, gated3.E_local, gated3.topk, gated3.gated, gated3.out_dtype);
  assert(sc.total_bytes > 0 && (sc.total_bytes % 256u) == 0);
  std::printf("  [OK] %s\n", format_load_line(gated3, d1, d2, "plan_sm86_gated3.json", sc.total_bytes).c_str());

  // 2) Non-gated 4-code Relu2Tanh MoE descriptor (E=512, k=10, fq2p5/3/3p5/4) -> MUST PASS
  MoeLayerDesc nongated4{};
  nongated4.layer_idx = 0;
  nongated4.arch = Arch::SM_80;
  nongated4.out_dtype = OutputDtype::BF16;
  nongated4.H = 4096; nongated4.I = 768; nongated4.E_local = 512; nongated4.topk = 10;
  nongated4.gated = false; nongated4.act = ActivationKind::Relu2Tanh; nongated4.act_limit = 16.0f;
  nongated4.codes_1.resize(512); nongated4.codes_2.resize(512);
  const Code nc[4] = {Code::FQ2P5, Code::FQ3, Code::FQ3P5, Code::FQ4};
  for (int e = 0; e < 512; ++e) {
    nongated4.codes_1[e] = static_cast<uint8_t>(nc[e < 225 ? 0 : (e < 350 ? 1 : (e < 450 ? 2 : 3))]);
    nongated4.codes_2[e] = nongated4.codes_1[e];
  }
  r = validate_moe_layer(nongated4, &d1, &d2);
  assert(r.ok() && d1.size() == 4 && d2.size() == 4);
  sc = query_moe_scratch(256, nongated4.H, nongated4.I, nongated4.E_local, nongated4.topk, nongated4.gated, nongated4.out_dtype);
  std::printf("  [OK] %s\n", format_load_line(nongated4, d1, d2, "plan_sm80_nongated4.json", sc.total_bytes).c_str());

  // 3) ClampedSwiGLU 1-code MoE descriptor (E=96, k=6, rot_in=256) -> MUST PASS
  MoeLayerDesc clamped1{};
  clamped1.layer_idx = 32;
  clamped1.arch = Arch::SM_80;
  clamped1.out_dtype = OutputDtype::BF16;
  clamped1.H = 5120; clamped1.I = 2304; clamped1.E_local = 96; clamped1.topk = 6;
  clamped1.rot_in_1 = 256; clamped1.rot_in_2 = 256;
  clamped1.gated = true; clamped1.act = ActivationKind::ClampedSwiGLU; clamped1.act_limit = 10.0f;
  clamped1.codes_1.assign(96, static_cast<uint8_t>(Code::FQ4));
  clamped1.codes_2.assign(96, static_cast<uint8_t>(Code::FQ4));
  r = validate_moe_layer(clamped1, &d1, &d2);
  assert(r.ok() && d1.size() == 1);
  sc = query_moe_scratch(256, clamped1.H, clamped1.I, clamped1.E_local, clamped1.topk, clamped1.gated, clamped1.out_dtype);
  std::printf("  [OK] %s\n", format_load_line(clamped1, d1, d2, "plan_sm80_clamped1.json", sc.total_bytes).c_str());

  // 4) Fail-loud fast-path refusal checks (every unsupported fast-path config MUST refuse at load)
  {
    auto bad = clamped1; bad.rot_in_1 = 512;
    auto res = validate_moe_layer(bad);
    assert(!res.ok() && res.status == Status::ERR_UNSUPPORTED_ROTATION);
  }
  {
    auto bad = clamped1; bad.rot_out_1 = 64;
    auto res = validate_moe_layer(bad);
    assert(!res.ok() && res.status == Status::ERR_UNSUPPORTED_ROTATION);
  }
  {
    auto bad = clamped1; bad.I = 576;
    auto res = validate_moe_layer(bad);
    assert(!res.ok() && res.status == Status::ERR_UNSUPPORTED_SHAPE);
  }
  {
    auto bad = clamped1; bad.act = ActivationKind::GeGLU;
    auto res = validate_moe_layer(bad);
    assert(!res.ok() && res.status == Status::ERR_UNSUPPORTED_ACTIVATION);
  }
  {
    auto bad = nongated4; bad.gated = true;
    auto res = validate_moe_layer(bad);
    assert(!res.ok() && res.status == Status::ERR_UNSUPPORTED_ACTIVATION);
  }
  {
    auto bad = clamped1; bad.codes_1[0] = static_cast<uint8_t>(Code::FQ0P5);
    auto res = validate_moe_layer(bad);
    assert(!res.ok() && res.status == Status::ERR_UNSUPPORTED_CODE);
  }
  {
    auto bad = gated3;
    const Code c5[5] = {Code::FQ3P5, Code::FQ4, Code::FQ4P5, Code::FQ5, Code::FQ5P5};
    for (int i = 0; i < 5; ++i) bad.codes_1[i] = static_cast<uint8_t>(c5[i]);
    auto res = validate_moe_layer(bad);
    assert(!res.ok() && res.status == Status::ERR_UNSUPPORTED_CODE_SET);
  }
  std::printf("  [OK] 7/7 fail-loud load refusal checks PASSED\n");
}

static void test_spec_and_repack() {
  std::mt19937 rng(424242u);

  for (int i = 0; i < static_cast<int>(Code::NUM_CODES); ++i) {
    const Code c = static_cast<Code>(i);
    const auto& ci = code_info(c);
    assert(static_cast<int>(ci.id) == i);
    assert(ci.words == ci.wc + ci.wf);
    assert((ci.words % 2) == 0 && ci.words >= 4 && ci.words <= 64);
    Code parsed{};
    assert(code_from_name(ci.name, parsed) && parsed == c);

    std::vector<uint32_t> tile(ci.words);
    uint8_t out[256];
    const uint8_t max_q = (c == Code::PLAIN8) ? 255u : 240u;
    for (int t = 0; t < 16; ++t) {
      for (int w = 0; w < ci.words; ++w) tile[w] = rng();
      decode_tile_ref_u8(c, tile.data(), out);
      for (int j = 0; j < 256; ++j) assert(out[j] <= max_q);
    }
  }
  std::printf("  [OK] 16/16 codes spec + range + name round-trip PASSED\n");

  struct ShapeCase { const char* name; int N; int K; Code code; };
  const ShapeCase cases[] = {
      {"shape_a_up_fq5",     1024, 2048, Code::FQ5},
      {"shape_a_dn_fq4p5",   2048,  512, Code::FQ4P5},
      {"shape_b_w1_fq2p5",    768, 4096, Code::FQ2P5},
      {"shape_b_w2_fq3p5",   4096,  768, Code::FQ3P5},
      {"shape_c_up_fq4",     4608, 5120, Code::FQ4},
      {"shape_c_dn_fq3p5",   5120, 2304, Code::FQ3P5},
      {"shape_v8_fq1p5",      256,  256, Code::FQ1P5},
      {"shape_plain8",        256,  256, Code::PLAIN8},
  };
  for (const auto& sc : cases) {
    const int W = code_info(sc.code).words;
    const size_t n_words = static_cast<size_t>(sc.K / 16) * (sc.N / 16) * W;
    std::vector<uint32_t> raw(n_words), hyb1(n_words), raw_back(n_words), b128(n_words), hyb2(n_words);
    for (size_t i = 0; i < n_words; ++i) raw[i] = rng();

    repack_hybrid_host(raw.data(), sc.N, sc.K, sc.code, hyb1.data());
    unpack_hybrid_host(hyb1.data(), sc.N, sc.K, sc.code, raw_back.data());
    assert(raw == raw_back);

    repack_band128_host(raw.data(), sc.N, sc.K, sc.code, b128.data());
    band128_to_hybrid_host(b128.data(), sc.N, sc.K, sc.code, hyb2.data());
    assert(hyb1 == hyb2);
  }
  std::printf("  [OK] 8/8 shape repack (raw <-> hybrid == raw -> band128 -> hybrid) 0-bit PASS\n");

  int np = 0, kp = 0;
  std::vector<uint32_t> small_raw(static_cast<size_t>(576 / 16) * (256 / 16) * 32, 0xA5A55A5Au);
  auto padded = pad_tiles_to_128(small_raw.data(), 256, 576, Code::FQ4, np, kp);
  assert(np == 256 && kp == 640 && padded.size() == static_cast<size_t>(640 / 16) * (256 / 16) * 32);
  std::printf("  [OK] pad_tiles_to_128 helper PASSED (256x576 -> %dx%d)\n", np, kp);
}

int main() {
  std::printf("=== fitq2_core Phase 1 Host Suite ===\n");
  test_abi_and_fail_loud();
  test_spec_and_repack();
  std::printf("=== ALL PHASE 1 HOST TESTS PASSED ===\n");
  return 0;
}
