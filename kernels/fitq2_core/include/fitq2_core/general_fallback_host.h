// SPDX-License-Identifier: Apache-2.0
// Strictly isolated CPU/host general fallback & IEEE-754 reference oracle for FITQ 2.0.
// Covers ALL 16 codes (fq0p5..fq6 + plain8), rot_in in {1,16,32,64,128,256,512,1024},
// rot_out in {1,16,32,64,128,256}, arbitrary 16-aligned N/K (including non-128),
// >4 distinct codes/layer, Linear/SwiGLU/ClampedSwiGLU/Relu2Tanh/GeGLU/GeGLUTanh,
// optional bias, optional out_mask, and split_gate_up.
// Fail-loud validation rejects every genuinely malformed spec.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "abi.h"
#include "spec.h"

namespace fitq2_core::general {

enum class GenActivation : int32_t {
  Linear = 0,
  SwiGLU = 1,
  ClampedSwiGLU = 2,
  Relu2Tanh = 3,
  GeGLU = 4,
  GeGLUTanh = 5,
};

inline bool is_valid_gen_rot_in(int32_t r) noexcept {
  return r == 1 || r == 16 || r == 32 || r == 64 || r == 128 || r == 256 || r == 512 || r == 1024;
}

inline bool is_valid_gen_rot_out(int32_t r) noexcept {
  return r == 1 || r == 16 || r == 32 || r == 64 || r == 128 || r == 256;
}

inline bool is_valid_code_id(int32_t c) noexcept {
  return c >= 0 && c < static_cast<int32_t>(Code::NUM_CODES);
}

inline bool is_valid_activation(int32_t a) noexcept {
  return a >= static_cast<int32_t>(GenActivation::Linear) &&
         a <= static_cast<int32_t>(GenActivation::GeGLUTanh);
}

inline float rht_norm_host_f32(int32_t rot) noexcept {
  if (rot <= 1) return 1.0f;
  return 1.0f / std::sqrt(static_cast<float>(rot));
}

inline LoadResult validate_general_dense_spec(
    int32_t N, int32_t K, int32_t rot_in, int32_t rot_out, int32_t code_id, size_t raw_w_words) {
  if (N <= 0 || K <= 0) {
    return LoadResult::fail(Status::ERR_INVALID_ARG, "general_dense: N and K must be positive");
  }
  if ((N % 16) != 0 || (K % 16) != 0) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_SHAPE,
                            "general_dense: N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                " must be multiples of 16");
  }
  if (!is_valid_code_id(code_id)) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_CODE,
                            "general_dense: invalid code_id=" + std::to_string(code_id));
  }
  if (!is_valid_gen_rot_in(rot_in) || (K % rot_in) != 0) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_ROTATION,
                            "general_dense: invalid rot_in=" + std::to_string(rot_in) +
                                " for K=" + std::to_string(K));
  }
  if (!is_valid_gen_rot_out(rot_out) || (N % rot_out) != 0) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_ROTATION,
                            "general_dense: invalid rot_out=" + std::to_string(rot_out) +
                                " for N=" + std::to_string(N));
  }
  const size_t expect = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) *
                        static_cast<size_t>(code_info(static_cast<Code>(code_id)).words);
  if (raw_w_words != expect) {
    return LoadResult::fail(Status::ERR_INVALID_ARG,
                            "general_dense: raw_w words mismatch: got " + std::to_string(raw_w_words) +
                                ", expected " + std::to_string(expect));
  }
  return LoadResult::success();
}

inline void fwht_inplace_f32(float* buf, int32_t len) noexcept {
  for (int32_t step = 1; step < len; step <<= 1) {
    for (int32_t i = 0; i < len; i += (step << 1)) {
      for (int32_t j = 0; j < step; ++j) {
        const float a = buf[i + j];
        const float b = buf[i + j + step];
        buf[i + j] = a + b;
        buf[i + j + step] = a - b;
      }
    }
  }
}

// Convert FP32 activations [M, K] -> rotated block-128 (with tail <=128) A8 + scale_bm + wsum.
inline void convert_a8_general_host(
    const float* x,
    const uint32_t* sign_in,
    int32_t M,
    int32_t K,
    int32_t rot_in,
    int8_t* a_out,
    float* scale_bm,
    float* wsum) {
  const int32_t n_blks = (K + 127) / 128;
  const float norm_in = rht_norm_host_f32(rot_in);
  std::vector<float> row_buf(static_cast<size_t>(K));

  for (int32_t m = 0; m < M; ++m) {
    const float* xr = x + static_cast<size_t>(m) * K;
    for (int32_t k = 0; k < K; ++k) {
      float v = xr[k];
      if (sign_in) {
        const uint32_t s = (sign_in[k >> 5] >> (k & 31)) & 1u;
        if (s) v = -v;
      }
      row_buf[k] = v * norm_in;
    }
    if (rot_in > 1) {
      for (int32_t off = 0; off < K; off += rot_in) {
        fwht_inplace_f32(row_buf.data() + off, rot_in);
      }
    }
    float ws = 0.0f;
    for (int32_t b = 0; b < n_blks; ++b) {
      const int32_t k0 = b * 128;
      const int32_t k1 = std::min(K, k0 + 128);
      float amax = 0.0f;
      for (int32_t k = k0; k < k1; ++k) {
        const float av = std::fabs(row_buf[k]);
        if (av > amax) amax = av;
      }
      const float scale = (amax > 0.0f && std::isfinite(amax)) ? (amax / 127.0f) : 0.0f;
      const float inv = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
      int32_t qsum = 0;
      for (int32_t k = k0; k < k1; ++k) {
        float r = std::nearbyintf(row_buf[k] * inv);
        if (r > 127.0f) r = 127.0f;
        if (r < -127.0f) r = -127.0f;
        const int32_t q = std::isfinite(r) ? static_cast<int32_t>(r) : 0;
        a_out[static_cast<size_t>(m) * K + k] = static_cast<int8_t>(q);
        qsum += q;
      }
      scale_bm[static_cast<size_t>(b) * M + m] = scale;
      ws += static_cast<float>(qsum) * scale;
    }
    wsum[m] = ws;
  }
}

// General dense linear [M, K] x [N, K]^T -> [M, N] FP32 from canonical raw HF [K/16, N/16, W] tiles.
inline void dense_linear_general_host(
    const float* x,
    const uint32_t* raw_w,
    size_t raw_w_words,
    const float* s_row,
    const uint32_t* sign_in,
    const uint32_t* out_signs,
    const float* bias,
    const uint8_t* out_mask,
    float unit,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t rot_in,
    int32_t rot_out,
    int32_t code_id,
    float* y_out) {
  LoadResult lr = validate_general_dense_spec(N, K, rot_in, rot_out, code_id, raw_w_words);
  if (!lr.ok()) throw std::invalid_argument(lr.message);

  const Code code = static_cast<Code>(code_id);
  const CodeInfo& info = code_info(code);
  const int32_t W = info.words;
  const int32_t nt = N / 16;
  const int32_t kt = K / 16;
  const int32_t n_blks = (K + 127) / 128;

  std::vector<int8_t> a_q(static_cast<size_t>(M) * K);
  std::vector<float> scale_bm(static_cast<size_t>(n_blks) * M);
  std::vector<float> wsum(static_cast<size_t>(M));
  convert_a8_general_host(x, sign_in, M, K, rot_in, a_q.data(), scale_bm.data(), wsum.data());

  // Decode tiles and accumulate per 128-element K-block (exact FMA matching CUDA path)
  std::vector<float> y_pre(static_cast<size_t>(M) * N, 0.0f);
  uint8_t tile_u8[256];

  for (int32_t n_t = 0; n_t < nt; ++n_t) {
    for (int32_t b = 0; b < n_blks; ++b) {
      const int32_t kt0 = b * 8;
      const int32_t kt1 = std::min(kt, kt0 + 8);
      std::vector<int32_t> dot(static_cast<size_t>(M) * 16, 0);
      for (int32_t k_t = kt0; k_t < kt1; ++k_t) {
        const uint32_t* tw = raw_w + (static_cast<size_t>(k_t) * nt + n_t) * W;
        decode_tile_ref_u8(code, tw, tile_u8);
        for (int32_t m = 0; m < M; ++m) {
          const int8_t* xk = a_q.data() + static_cast<size_t>(m) * K + k_t * 16;
          for (int32_t r = 0; r < 16; ++r) {
            int32_t acc = 0;
            const uint8_t* wr = tile_u8 + r * 16;
            for (int32_t j = 0; j < 16; ++j) acc += static_cast<int32_t>(wr[j]) * static_cast<int32_t>(xk[j]);
            dot[static_cast<size_t>(m) * 16 + r] += acc;
          }
        }
      }
      for (int32_t m = 0; m < M; ++m) {
        const float sc = scale_bm[static_cast<size_t>(b) * M + m];
        for (int32_t r = 0; r < 16; ++r) {
          const int32_t n = n_t * 16 + r;
          float& dst = y_pre[static_cast<size_t>(m) * N + n];
          dst = std::fmaf(static_cast<float>(dot[static_cast<size_t>(m) * 16 + r]), sc, dst);
        }
      }
    }
  }

  // Centre subtraction, s_row * unit, output unrotation, out_signs, bias, out_mask
  const float norm_out = rht_norm_host_f32(rot_out);
  for (int32_t m = 0; m < M; ++m) {
    const float cws = info.centre * wsum[m];
    float* ym = y_out + static_cast<size_t>(m) * N;
    for (int32_t n = 0; n < N; ++n) {
      ym[n] = (y_pre[static_cast<size_t>(m) * N + n] - cws) * (s_row[n] * unit);
    }
    if (rot_out > 1) {
      for (int32_t off = 0; off < N; off += rot_out) {
        fwht_inplace_f32(ym + off, rot_out);
        for (int32_t j = 0; j < rot_out; ++j) ym[off + j] *= norm_out;
      }
    }
    for (int32_t n = 0; n < N; ++n) {
      float v = ym[n];
      if (out_signs && ((out_signs[n >> 5] >> (n & 31)) & 1u)) v = -v;
      if (bias) v += bias[n];
      if (out_mask && !out_mask[n]) v = 0.0f;
      ym[n] = v;
    }
  }
}

inline float eval_activation_host(GenActivation act, float g, float u, float limit) noexcept {
  switch (act) {
    case GenActivation::Linear:
      return g;
    case GenActivation::SwiGLU:
      return (g / (1.0f + std::exp(-g))) * u;
    case GenActivation::ClampedSwiGLU: {
      if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
      }
      return (g / (1.0f + std::exp(-g))) * u;
    }
    case GenActivation::Relu2Tanh: {
      if (g <= 0.0f) return 0.0f;
      if (limit > 0.0f) {
        const float c = limit * std::tanh(g / limit);
        return c * c;
      }
      return g * g;
    }
    case GenActivation::GeGLU: {
      constexpr float kInvSqrt2 = 0.70710678118654752440f;
      const float gelu = 0.5f * g * (1.0f + std::erff(g * kInvSqrt2));
      return gelu * u;
    }
    case GenActivation::GeGLUTanh: {
      constexpr float kSqrt2OverPi = 0.79788456080286535588f;
      const float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
      const float gelu = 0.5f * g * (1.0f + std::tanh(inner));
      return gelu * u;
    }
  }
  return 0.0f;
}

struct GeneralExpertHost {
  const uint32_t* w1 = nullptr;
  size_t w1_words = 0;
  const float* srow_1 = nullptr;
  const uint32_t* os_1 = nullptr;
  const float* bias_1 = nullptr;
  const uint8_t* mask_1 = nullptr;
  float unit_1 = 0.0f;
  int32_t code_1 = 0;

  // Optional split_gate_up (w3 = up projection when gated && split_gate_up)
  const uint32_t* w3 = nullptr;
  size_t w3_words = 0;
  const float* srow_3 = nullptr;
  const uint32_t* os_3 = nullptr;
  const float* bias_3 = nullptr;
  float unit_3 = 0.0f;
  int32_t code_3 = 0;

  const uint32_t* w2 = nullptr;
  size_t w2_words = 0;
  const float* srow_2 = nullptr;
  const uint32_t* os_2 = nullptr;
  const uint32_t* is_2 = nullptr;
  const float* bias_2 = nullptr;
  float unit_2 = 0.0f;
  int32_t code_2 = 0;
};

inline void moe_forward_general_host(
    const float* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint32_t* sign_in_1,
    const std::vector<GeneralExpertHost>& experts,
    int32_t T,
    int32_t topk,
    int32_t H,
    int32_t I,
    int32_t lo_expert,
    int32_t rot_in_1,
    int32_t rot_out_1,
    int32_t rot_in_2,
    int32_t rot_out_2,
    bool gated,
    bool split_gate_up,
    GenActivation act,
    float act_limit,
    float* y_out) {
  const int32_t E_local = static_cast<int32_t>(experts.size());
  if (T <= 0 || topk <= 0 || E_local <= 0) {
    throw std::invalid_argument("fitq2_core: general_moe requires positive T, topk, E_local");
  }
  if (!is_valid_activation(static_cast<int32_t>(act))) {
    throw std::invalid_argument("fitq2_core: general_moe invalid activation");
  }
  if (split_gate_up && !gated) {
    throw std::invalid_argument("fitq2_core: general_moe split_gate_up=true requires gated=true");
  }
  std::fill(y_out, y_out + static_cast<size_t>(T) * H, 0.0f);

  std::vector<float> y1(static_cast<size_t>(gated && !split_gate_up ? 2 * I : I));
  std::vector<float> y3(static_cast<size_t>(split_gate_up ? I : 0));
  std::vector<float> h_act(static_cast<size_t>(I));
  std::vector<float> y2(static_cast<size_t>(H));

  for (int32_t t = 0; t < T; ++t) {
    const float* xt = x + static_cast<size_t>(t) * H;
    float* yt = y_out + static_cast<size_t>(t) * H;
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t e = topk_ids[t * topk + k] - lo_expert;
      if (e < 0 || e >= E_local) continue;
      const float wt = topk_weights[t * topk + k];
      const GeneralExpertHost& ex = experts[e];
      const int32_t N1 = (gated && !split_gate_up) ? (2 * I) : I;

      dense_linear_general_host(
          xt, ex.w1, ex.w1_words, ex.srow_1, sign_in_1, ex.os_1, ex.bias_1, ex.mask_1,
          ex.unit_1, 1, N1, H, rot_in_1, rot_out_1, ex.code_1, y1.data());

      if (split_gate_up) {
        dense_linear_general_host(
            xt, ex.w3, ex.w3_words, ex.srow_3, sign_in_1, ex.os_3, ex.bias_3, nullptr,
            ex.unit_3, 1, I, H, rot_in_1, rot_out_1, ex.code_3, y3.data());
        for (int32_t i = 0; i < I; ++i) {
          h_act[i] = eval_activation_host(act, y1[i], y3[i], act_limit);
        }
      } else if (gated) {
        for (int32_t i = 0; i < I; ++i) {
          h_act[i] = eval_activation_host(act, y1[i], y1[I + i], act_limit);
        }
      } else {
        for (int32_t i = 0; i < I; ++i) {
          h_act[i] = eval_activation_host(act, y1[i], 1.0f, act_limit);
        }
      }

      dense_linear_general_host(
          h_act.data(), ex.w2, ex.w2_words, ex.srow_2, ex.is_2, ex.os_2, ex.bias_2, nullptr,
          ex.unit_2, 1, H, I, rot_in_2, rot_out_2, ex.code_2, y2.data());

      for (int32_t h = 0; h < H; ++h) {
        yt[h] += wt * y2[h];
      }
    }
  }
}

}  // namespace fitq2_core::general
