// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 unified CUDA activation & output epilogue helpers for sm_80 (BF16) and sm_86 (FP32).
//
// Activation semantics:
//   - SwiGLU        : silu(g) * u
//   - ClampedSwiGLU : g = min(g, limit); u = clamp(u, -limit, limit); silu(g) * u
//   - Relu2Tanh     : x <= 0 ? 0 : (c = cap * tanh(x / cap); c * c)
//   - Linear        : x
// Supports optional out_mask (pruned channels), sign_out, and bias.
#pragma once

#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

#include "abi.h"

namespace fitq2_core {

__device__ __forceinline__ float round_bf16_f32(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

// Gated activation (SwiGLU or ClampedSwiGLU).
// kBf16PreRound=true applies BF16 intermediate rounding; false keeps pure FP32.
template <bool kBf16PreRound = true>
__device__ __forceinline__ float apply_gated_act(
    float g, float u, ActivationKind act, float limit) {
  if constexpr (kBf16PreRound) {
    g = round_bf16_f32(g);
    u = round_bf16_f32(u);
  }
  if (act == ActivationKind::ClampedSwiGLU && limit > 0.0f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return __fmul_rn(__fdividef(g, 1.0f + __expf(-g)), u);
}

// Non-gated activation (Linear or clamped Relu2Tanh).
// kBf16MidRound=true applies BF16 rounding to c before c*c; false keeps FP32.
template <bool kBf16MidRound = true>
__device__ __forceinline__ float apply_ungated_act(
    float x, ActivationKind act, float cap, float inv_cap) {
  if (act == ActivationKind::Linear) return x;
  // Relu2Tanh: x <= 0 -> 0; else c = cap * tanh(x / cap), return c * c
  if (x <= 0.0f) return 0.0f;
  float c = (cap > 0.0f) ? (cap * tanhf(x * inv_cap)) : x;
  if constexpr (kBf16MidRound) c = round_bf16_f32(c);
  return (c > 0.0f) ? __fmul_rn(c, c) : 0.0f;
}

// Post-unrotation scalar finish: sign_out, optional out_mask (0 -> zero channel), optional bias.
__device__ __forceinline__ float finish_channel(
    float v, int col,
    const uint32_t* __restrict__ sign_out,
    const uint8_t* __restrict__ out_mask,
    const float* __restrict__ bias) {
  if (sign_out && ((__ldg(sign_out + (col >> 5)) >> (col & 31)) & 1u)) v = -v;
  if (out_mask && __ldg(out_mask + col) == 0u) return 0.0f;
  if (bias) v = __fadd_rn(v, __ldg(bias + col));
  return v;
}

// Arch-parameterized output store:
//   OutputDtype::BF16 -> __nv_bfloat16
//   OutputDtype::FP32 -> float (direct store or weighted scatter-add)
template <OutputDtype kDtype>
struct OutputStore;

template <>
struct OutputStore<OutputDtype::BF16> {
  using Elem = __nv_bfloat16;
  static __device__ __forceinline__ void store(Elem* dst, int64_t idx, float v) {
    dst[idx] = __float2bfloat16_rn(v);
  }
  static __device__ __forceinline__ void atomic_add_weighted(Elem* dst, int64_t idx, float v, float w) {
    // sm_80 uses separate weighted combine in FP32 before BF16 round; atomicAdd on bf16 provided for completeness.
    atomicAdd(dst + idx, __float2bfloat16_rn(__fmul_rn(v, w)));
  }
};

template <>
struct OutputStore<OutputDtype::FP32> {
  using Elem = float;
  static __device__ __forceinline__ void store(Elem* dst, int64_t idx, float v) {
    dst[idx] = v;
  }
  static __device__ __forceinline__ void atomic_add_weighted(Elem* dst, int64_t idx, float v, float w) {
    atomicAdd(dst + idx, __fmul_rn(v, w));
  }
};

}  // namespace fitq2_core
