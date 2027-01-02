// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 sm_80 FP32 output unrotation (unrotate128 + out_signs) epilogue helpers.
//
// Applies normalized Sylvester Walsh-Hadamard transform of block size rot_out <= 128
// and diagonal +-1 out_signs bitmask in FP32 BEFORE BF16 rounding (FORMAT.md §1.3).
// Explicit IEEE-754 intrinsics (__fadd_rn / __fsub_rn / __fmul_rn) ensure decode
// (M <= 8) and prefill (M = 32..128) produce bit-identical outputs.
#pragma once
#include <cstdint>

namespace fitq2 {

// Exact 1 / sqrt(rot) computed in FP64 rounded once to FP32.
__host__ __device__ __forceinline__ float rht_norm_f32(int rot) {
  double n = 1.0;
  for (int d = 1; d < rot; d <<= 1) n *= 0.70710678118654752440;
  return static_cast<float>(n);
}

// Warp-level FP32 Sylvester WHT over 128 outputs held as v[i] = col(lane + 32*i), i = 0..3.
// Supports any power-of-2 rot_out in {1, 2, 4, 8, 16, 32, 64, 128}.
__device__ __forceinline__ void unrotate128_f32(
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
  for (int i = 0; i < 4; ++i) {
    v[i] = __fmul_rn(v[i], norm_out);
  }
}

}  // namespace fitq2
