// SPDX-License-Identifier: Apache-2.0
// fitq2_core ABI, load-time fail-loud validation, scratch layout, and load telemetry.
// Binary compatibility contract for fitq2_core headers and adapters.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "spec.h"

namespace fitq2_core {

static constexpr uint32_t FITQ2_CORE_ABI_VERSION = 1u;

inline uint32_t abi_version() { return FITQ2_CORE_ABI_VERSION; }

enum class Arch : uint8_t {
  SM_80 = 80,            // NVIDIA A100 (sm_80): 164 KiB opt-in SMEM, BF16 output
  SM_86 = 86,            // NVIDIA RTX 3080 Ti / 3090 (sm_86): 99 KiB opt-in SMEM, FP32 output
  CPU_AVX512_VNNI = 1,   // x86_64 AVX-512 VNNI without VBMI, FP32 output
};

enum class ActivationKind : uint8_t {
  Linear = 0,
  SwiGLU = 1,         // silu(gate) * up (gated MoE)
  ClampedSwiGLU = 2,  // clamped silu(gate) * up (gated MoE with clamp limit)
  Relu2Tanh = 3,      // cap*tanh(x/cap) ReLU^2 non-gated MoE
  GeGLU = 4,          // Handled by isolated general fallback; rejected on fast path
};

enum class OutputDtype : uint8_t {
  BF16 = 0,  // BF16 output (e.g. sm_80 PyTorch)
  FP32 = 1,  // FP32 output (e.g. sm_86 / CPU AVX-512)
};

enum class Status : int32_t {
  OK = 0,
  ERR_ABI_MISMATCH = 1,
  ERR_UNSUPPORTED_ARCH = 2,
  ERR_UNSUPPORTED_CODE = 3,
  ERR_UNSUPPORTED_SHAPE = 4,
  ERR_UNSUPPORTED_ROTATION = 5,
  ERR_UNSUPPORTED_ACTIVATION = 6,
  ERR_UNSUPPORTED_CODE_SET = 7,
  ERR_MISSING_PLAN = 8,
  ERR_INVALID_ARG = 9,
};

struct LoadResult {
  Status status = Status::OK;
  std::string message;
  bool ok() const { return status == Status::OK; }
  static LoadResult success() { return {Status::OK, ""}; }
  static LoadResult fail(Status st, const std::string& msg) { return {st, "fitq2_core: " + msg}; }
};

struct TensorDesc {
  const void* w_data = nullptr;      // 16B-aligned repack_hybrid (GPU) or band128 (CPU)
  const float* s_row = nullptr;      // [N]
  const uint32_t* sign_in = nullptr; // [K/32] nullable
  const uint32_t* sign_out = nullptr;// [N/32] nullable
  const float* bias = nullptr;       // [N] nullable
  const uint8_t* out_mask = nullptr; // [N] nullable (pruned output channel mask)
  int32_t N = 0;
  int32_t K = 0;
  int32_t N_pad = 0;                 // 0 -> defaults to N
  int32_t K_pad = 0;                 // 0 -> defaults to K
  int32_t rot_in = 128;
  int32_t rot_out = 128;
  uint8_t code = static_cast<uint8_t>(Code::FQ4);
  float unit = 0.0f;                 // 0 -> fill from code_info(code).unit
};

struct MoeLayerDesc {
  int32_t layer_idx = -1;
  Arch arch = Arch::SM_80;
  OutputDtype out_dtype = OutputDtype::BF16;
  int32_t H = 0;
  int32_t I = 0;
  int32_t E_local = 0;
  int32_t topk = 0;
  int32_t rot_in_1 = 128;
  int32_t rot_out_1 = 128;
  int32_t rot_in_2 = 128;
  int32_t rot_out_2 = 128;
  bool gated = true;                 // true: w1 is [2*I, H] (gate+up); false: w1 is [I, H] (non-gated)
  bool split_gate_up = false;        // Separate w1/w3 tensors (handled by general fallback)
  ActivationKind act = ActivationKind::SwiGLU;
  float act_limit = 0.0f;            // ClampedSwiGLU limit or Relu2Tanh cap
  std::vector<uint8_t> codes_1;      // [E_local]
  std::vector<uint8_t> codes_2;      // [E_local]
};

// Static caller-owned scratch layout (zero allocations after load; fixed pointers for CUDA Graphs).
struct ScratchLayout {
  size_t off_route_buf = 0;
  size_t off_x_a8 = 0;
  size_t off_x_scale_bm = 0;
  size_t off_x_wsum = 0;
  size_t off_y1 = 0;
  size_t off_x2_a8 = 0;
  size_t off_x2_scale_bm = 0;
  size_t off_x2_wsum = 0;
  size_t total_bytes = 0;
};

inline size_t align_up(size_t v, size_t a = 256u) { return (v + a - 1u) & ~(a - 1u); }

inline ScratchLayout query_moe_scratch(
    int32_t max_T, int32_t H, int32_t I, int32_t E_local, int32_t topk, bool gated, OutputDtype out_dtype) {
  ScratchLayout L{};
  const size_t n_pairs = static_cast<size_t>(max_T) * static_cast<size_t>(topk);
  const size_t nb_h = static_cast<size_t>(H / 128);
  const size_t nb_i = static_cast<size_t>(I / 128);
  const size_t y1_cols = gated ? static_cast<size_t>(2 * I) : static_cast<size_t>(I);
  const size_t y1_elem = (out_dtype == OutputDtype::BF16) ? 2u : 4u;

  size_t cur = 0;
  L.off_route_buf = cur;
  // RouteBuf: counts + offsets + sorted + tiles (generous upper bound: 32B/pair + 64B/expert + 4 KiB)
  cur = align_up(cur + n_pairs * 32u + static_cast<size_t>(E_local) * 64u + 4096u);
  L.off_x_a8 = cur;
  cur = align_up(cur + static_cast<size_t>(max_T) * static_cast<size_t>(H) * 2u); // quads + raw
  L.off_x_scale_bm = cur;
  cur = align_up(cur + static_cast<size_t>(max_T) * nb_h * sizeof(float));
  L.off_x_wsum = cur;
  cur = align_up(cur + static_cast<size_t>(max_T) * sizeof(float));
  L.off_y1 = cur;
  cur = align_up(cur + n_pairs * y1_cols * y1_elem);
  L.off_x2_a8 = cur;
  cur = align_up(cur + n_pairs * static_cast<size_t>(I) * 2u);
  L.off_x2_scale_bm = cur;
  cur = align_up(cur + n_pairs * nb_i * sizeof(float));
  L.off_x2_wsum = cur;
  cur = align_up(cur + n_pairs * sizeof(float));
  L.total_bytes = cur;
  return L;
}

inline bool is_supported_rot_in(int32_t r) {
  return r == 1 || r == 16 || r == 32 || r == 64 || r == 128 || r == 256;
}

inline bool is_supported_rot_out(int32_t r) {
  return r == 128; // Non-128 rot_out values route to general_fallback_*
}

inline bool is_supported_code(uint8_t c, Arch arch) {
  if (c >= static_cast<uint8_t>(Code::NUM_CODES)) return false;
  // V=16 sub-1-bit codes (fq0p5, fq0p75) route to general_fallback_*
  if (c == static_cast<uint8_t>(Code::FQ0P5) || c == static_cast<uint8_t>(Code::FQ0P75)) return false;
  (void)arch;
  return true;
}

inline LoadResult validate_moe_layer(const MoeLayerDesc& d, std::vector<uint8_t>* distinct_1 = nullptr,
                                     std::vector<uint8_t>* distinct_2 = nullptr) {
  if (d.H <= 0 || d.I <= 0 || d.E_local <= 0 || d.topk <= 0) {
    return LoadResult::fail(Status::ERR_INVALID_ARG, "non-positive H/I/E_local/topk");
  }
  if ((d.H % 128) != 0 || (d.I % 128) != 0) {
    return LoadResult::fail(
        Status::ERR_UNSUPPORTED_SHAPE,
        "non-128 shape (H=" + std::to_string(d.H) + ", I=" + std::to_string(d.I) +
            ") requires general fallback (fast path requires H%128==0, I%128==0)");
  }
  if (d.split_gate_up) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_SHAPE, "split_gate_up=true requires general fallback");
  }
  if (d.act == ActivationKind::GeGLU) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_ACTIVATION, "GeGLU activation requires general fallback");
  }
  if (d.act == ActivationKind::Relu2Tanh && d.gated) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_ACTIVATION, "Relu2Tanh requires gated=false");
  }
  if ((d.act == ActivationKind::SwiGLU || d.act == ActivationKind::ClampedSwiGLU) && !d.gated) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_ACTIVATION, "SwiGLU/ClampedSwiGLU requires gated=true");
  }
  if (!is_supported_rot_in(d.rot_in_1) || !is_supported_rot_in(d.rot_in_2)) {
    return LoadResult::fail(
        Status::ERR_UNSUPPORTED_ROTATION,
        "unsupported fast-path rot_in (" + std::to_string(d.rot_in_1) + "," + std::to_string(d.rot_in_2) +
            "; fast path supports 1,16,32,64,128,256; >256 requires general fallback)");
  }
  if (!is_supported_rot_out(d.rot_out_1) || !is_supported_rot_out(d.rot_out_2)) {
    return LoadResult::fail(
        Status::ERR_UNSUPPORTED_ROTATION,
        "unsupported fast-path rot_out (" + std::to_string(d.rot_out_1) + "," + std::to_string(d.rot_out_2) +
            "; fast path supports 128; other values require general fallback)");
  }
  if (static_cast<int32_t>(d.codes_1.size()) != d.E_local ||
      static_cast<int32_t>(d.codes_2.size()) != d.E_local) {
    return LoadResult::fail(Status::ERR_INVALID_ARG, "codes_1/codes_2 length != E_local");
  }

  auto collect_distinct = [&](const std::vector<uint8_t>& cs, const char* which, std::vector<uint8_t>& out) -> LoadResult {
    bool seen[static_cast<int>(Code::NUM_CODES)] = {};
    out.clear();
    for (uint8_t c : cs) {
      if (!is_supported_code(c, d.arch)) {
        return LoadResult::fail(Status::ERR_UNSUPPORTED_CODE,
                                std::string(which) + " contains code id=" + std::to_string(c) +
                                    " unsupported on fast path (route to general fallback)");
      }
      if (!seen[c]) {
        seen[c] = true;
        out.push_back(c);
      }
    }
    if (out.empty() || out.size() > 4u) {
      return LoadResult::fail(
          Status::ERR_UNSUPPORTED_CODE_SET,
          std::string(which) + " has " + std::to_string(out.size()) +
              " distinct codes (fast path supports 1..4; >4 requires general fallback)");
    }
    return LoadResult::success();
  };

  std::vector<uint8_t> d1, d2;
  LoadResult r1 = collect_distinct(d.codes_1, "codes_1", d1);
  if (!r1.ok()) return r1;
  LoadResult r2 = collect_distinct(d.codes_2, "codes_2", d2);
  if (!r2.ok()) return r2;
  if (distinct_1) *distinct_1 = d1;
  if (distinct_2) *distinct_2 = d2;
  return LoadResult::success();
}

inline std::string format_load_line(const MoeLayerDesc& d, const std::vector<uint8_t>& d1,
                                    const std::vector<uint8_t>& d2, const std::string& plan_src,
                                    size_t scratch_bytes) {
  auto join_codes = [](const std::vector<uint8_t>& cs) {
    std::string s;
    for (size_t i = 0; i < cs.size(); ++i) {
      if (i) s += ",";
      s += code_name(static_cast<Code>(cs[i]));
    }
    return s;
  };
  const char* arch_s = (d.arch == Arch::SM_80) ? "sm_80" : (d.arch == Arch::SM_86 ? "sm_86" : "cpu_avx512vnni");
  const char* act_s = (d.act == ActivationKind::SwiGLU) ? "swiglu"
                    : (d.act == ActivationKind::ClampedSwiGLU) ? "clamped_swiglu"
                    : (d.act == ActivationKind::Relu2Tanh) ? "relu2_tanh" : "linear";
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "fitq2_core[L%d]: abi=v%u arch=%s shape=(%d,%d,E=%d,k=%d) codes1=[%s] codes2=[%s] act=%s plan=%s scratch=%zuB",
                d.layer_idx, FITQ2_CORE_ABI_VERSION, arch_s, d.H, d.I, d.E_local, d.topk,
                join_codes(d1).c_str(), join_codes(d2).c_str(), act_s, plan_src.c_str(), scratch_bytes);
  return std::string(buf);
}

}  // namespace fitq2_core
