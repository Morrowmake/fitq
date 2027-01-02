// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 unified CUDA Sylvester Walsh-Hadamard transform (FWHT), sign masks,
// and per-128-block INT8 A8 quantization helpers for sm_80 and sm_86.
//
// Supported fast-path rotations:
//   rot_in  in {1, 16, 32, 64, 128, 256}
//   rot_out == 128 (or <= 128 via unrotate128_*; other values use general_fallback_cuda.cuh)
//
// Cross-architecture bit-identical FWHT via explicit IEEE-754 rounding intrinsics.
#pragma once

#include <cuda_bf16.h>
#include <cstdint>

namespace fitq2_core {

// Exact 1 / sqrt(rot) computed in FP64 rounded once to FP32.
__host__ __device__ __forceinline__ float rht_norm_f32(int rot) {
  double n = 1.0;
  for (int d = 1; d < rot; d <<= 1) n *= 0.70710678118654752440;
  return static_cast<float>(n);
}

// Apply +-1 sign bitmask to 4 contiguous elements at base column c0 (lane * 4).
__device__ __forceinline__ void apply_signs_contig4(
    float (&v)[4], const uint32_t* __restrict__ signs, int c0) {
  if (!signs) return;
  const uint32_t bits = (__ldg(signs + (c0 >> 5)) >> (c0 & 31)) & 0xFu;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if ((bits >> i) & 1u) v[i] = -v[i];
  }
}

// Apply +-1 sign bitmask to 4 strided elements at cols (col0 + lane + 32*i).
__device__ __forceinline__ void apply_signs_strided4(
    float (&v)[4], const uint32_t* __restrict__ signs, int col0, int lane) {
  if (!signs) return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = col0 + lane + 32 * i;
    if ((__ldg(signs + (c >> 5)) >> (c & 31)) & 1u) v[i] = -v[i];
  }
}

// Warp-level unnormalized Sylvester WHT on 128 contiguous elements: lane l holds [4*l .. 4*l+3].
__device__ __forceinline__ void wht_stage_contig128(float (&v)[4], int rot, int lane) {
  if (rot >= 2) {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = __fadd_rn(a0, a1);
    v[1] = __fsub_rn(a0, a1);
    v[2] = __fadd_rn(a2, a3);
    v[3] = __fsub_rn(a2, a3);
  }
  if (rot >= 4) {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = __fadd_rn(a0, a2);
    v[2] = __fsub_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[3] = __fsub_rn(a1, a3);
  }
  if (rot >= 8) {
    const float s = (lane & 1) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmaf_rn(s, v[i], __shfl_xor_sync(0xffffffffu, v[i], 1));
  }
  if (rot >= 16) {
    const float s = (lane & 2) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmaf_rn(s, v[i], __shfl_xor_sync(0xffffffffu, v[i], 2));
  }
  if (rot >= 32) {
    const float s = (lane & 4) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmaf_rn(s, v[i], __shfl_xor_sync(0xffffffffu, v[i], 4));
  }
  if (rot >= 64) {
    const float s = (lane & 8) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmaf_rn(s, v[i], __shfl_xor_sync(0xffffffffu, v[i], 8));
  }
  if (rot >= 128) {
    const float s = (lane & 16) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmaf_rn(s, v[i], __shfl_xor_sync(0xffffffffu, v[i], 16));
  }
}

// Normalized contiguous 128-element FWHT for rot in {1, 2, 4, 8, 16, 32, 64, 128}.
__device__ __forceinline__ void unrotate128_contig_f32(
    float (&v)[4], int rot, float norm, int lane) {
  if (rot <= 1) return;
  wht_stage_contig128(v, rot, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], norm);
}

// In-register 256-element FWHT (rot_in == 256):
// lane l holds lo half v0[0..3] = [4*l..4*l+3] and hi half v1[0..3] = [128+4*l..128+4*l+3].
__device__ __forceinline__ void unrotate256_contig_f32(
    float (&v0)[4], float (&v1)[4], float norm256, int lane) {
  wht_stage_contig128(v0, 128, lane);
  wht_stage_contig128(v1, 128, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a = v0[i], b = v1[i];
    v0[i] = __fmul_rn(__fadd_rn(a, b), norm256);
    v1[i] = __fmul_rn(__fsub_rn(a, b), norm256);
  }
}

// Strided 128-element FWHT: lane l holds v[i] = col(lane + 32*i), i = 0..3.
__device__ __forceinline__ void unrotate128_strided_f32(
    float (&v)[4], int rot_out, float norm_out, int lane) {
  if (rot_out <= 1) return;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    if (rot_out < 2 * d) break;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], d);
      v[i] = (lane & d) ? __fsub_rn(o, v[i]) : __fadd_rn(v[i], o);
    }
  }
  if (rot_out >= 64) {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = __fadd_rn(a0, a1);
    v[1] = __fsub_rn(a0, a1);
    v[2] = __fadd_rn(a2, a3);
    v[3] = __fsub_rn(a2, a3);
  }
  if (rot_out >= 128) {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = __fadd_rn(a0, a2);
    v[2] = __fsub_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[3] = __fsub_rn(a1, a3);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], norm_out);
}

// Quarter-warp 128-element FWHT: 8 lanes/row x 16 contiguous floats/lane.
__device__ __forceinline__ void unrotate128_q8_f32(
    float (&v)[16], int rot_out, float norm_out, int lane) {
  if (rot_out <= 1) return;
  auto bfly = [](float& a, float& b) {
    const float t = __fadd_rn(a, b);
    b = __fsub_rn(a, b);
    a = t;
  };
  if (rot_out >= 16) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) bfly(v[i], v[i + 1]);
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      bfly(v[i], v[i + 2]);
      bfly(v[i + 1], v[i + 3]);
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) bfly(v[i + k], v[i + k + 4]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) bfly(v[k], v[k + 8]);
    if (rot_out >= 32) {
      const uint32_t qmask = 0xFFu << (lane & ~7);
      const int s8 = lane & 7;
      const float s1 = (s8 & 1) ? -1.f : 1.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float o = __shfl_xor_sync(qmask, v[k], 1);
        v[k] = __fmaf_rn(v[k], s1, o);
      }
      if (rot_out >= 64) {
        const float s2 = (s8 & 2) ? -1.f : 1.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float o = __shfl_xor_sync(qmask, v[k], 2);
          v[k] = __fmaf_rn(v[k], s2, o);
        }
      }
      if (rot_out >= 128) {
        const float s4 = (s8 & 4) ? -1.f : 1.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float o = __shfl_xor_sync(qmask, v[k], 4);
          v[k] = __fmaf_rn(v[k], s4, o);
        }
      }
    }
  } else {
    if (rot_out >= 2) {
#pragma unroll
      for (int i = 0; i < 16; i += 2) bfly(v[i], v[i + 1]);
    }
    if (rot_out >= 4) {
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        bfly(v[i], v[i + 2]);
        bfly(v[i + 1], v[i + 3]);
      }
    }
    if (rot_out >= 8) {
#pragma unroll
      for (int i = 0; i < 16; i += 8) {
#pragma unroll
        for (int k = 0; k < 4; ++k) bfly(v[i + k], v[i + k + 4]);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 16; ++k) v[k] = __fmul_rn(v[k], norm_out);
}

// Per-128-block INT8 A8 quantization + hardware warp max/sum reduction.
// Returns this block's scale * sum(q_i) contribution to x_wsum.
template <bool kQuadOut>
__device__ __forceinline__ float quant_b128_write(
    const float (&v)[4], int blk, int row, int M_rows, int lane,
    uint32_t* __restrict__ out32, float* __restrict__ scale_bm) {
  float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  const uint32_t mbits = (m == m) ? __float_as_uint(m) : 0u;
  m = __uint_as_float(__reduce_max_sync(0xffffffffu, mbits));
  const float scale = (m == m && m > 0.f) ? __fdiv_rn(m, 127.0f) : 0.f;
  const float inv = (scale > 0.f) ? __fdiv_rn(127.0f, m) : 0.f;
  auto qf = [&](float x) -> int {
    float r = rintf(__fmul_rn(x, inv));
    if (r > 127.f) r = 127.f;
    if (r < -127.f) r = -127.f;
    return (r == r) ? int(r) : 0;
  };
  const uint32_t pk = static_cast<uint32_t>(qf(v[0]) & 0xFF) |
                      (static_cast<uint32_t>(qf(v[1]) & 0xFF) << 8) |
                      (static_cast<uint32_t>(qf(v[2]) & 0xFF) << 16) |
                      (static_cast<uint32_t>(qf(v[3]) & 0xFF) << 24);
  if constexpr (kQuadOut) {
    const int sub = lane >> 4, k4 = lane & 15;
    out32[((2 * blk + sub) << 4) + (k4 & 3) * 4 + (k4 >> 2)] = pk;
  } else {
    out32[(blk << 5) + lane] = pk;
  }
  const int s = __reduce_add_sync(0xffffffffu, __dp4a(0x01010101, static_cast<int>(pk), 0));
  if (lane == 0) scale_bm[static_cast<int64_t>(blk) * M_rows + row] = scale;
  return __fmul_rn(static_cast<float>(s), scale);
}

}  // namespace fitq2_core
