// SPDX-License-Identifier: Apache-2.0
// Strictly isolated CUDA general-fallback kernels for exotic community FITQ 2.0 checkpoints.
// INVARIANT: Fast-path TUs (fitq2_dense_ops.cu, fitq2_moe_ops.cu, fitq2_moe_sw3_*.cu)
// NEVER include this header and NEVER call any kernel defined here.
//
// Coverage:
//   - All 16 FITQ 2.0 codes (fq0p5, fq0p75, fq1..fq1p5, fq1p75..fq6, plain8) on raw HF [K/16, N/16, W] tiles
//   - rot_in in {1, 16, 32, 64, 128, 256, 512, 1024}
//   - rot_out in {1, 16, 32, 64, 128, 256}
//   - Arbitrary 16-aligned N and K (including non-128 dims)
//   - >4 distinct codes per MoE layer (up to all 16 codes in one layer)
//   - Activations: Linear, SwiGLU, ClampedSwiGLU, Relu2Tanh, GeGLU (erf), GeGLUTanh
//   - Optional bias, optional out_mask, split_gate_up, deterministic fixed-order combine
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "spec.h"

namespace fitq2_core::general_cuda {

struct DevCodeMeta {
  int mode;
  int V;
  int L;
  int ks_c;
  int wc;
  int f_bits;
  int words;
  float centre;
};

__device__ __forceinline__ DevCodeMeta get_dev_code_meta(int c) {
  switch (c) {
    case 0:  return {19, 16, 32,  8,  4, 0,  4,   1.5f};  // fq0p5
    case 1:  return {17, 16, 32, 12,  6, 0,  6,   1.0f};  // fq0p75
    case 2:  return {16,  8, 32,  8,  8, 0,  8,   7.5f};  // fq1
    case 3:  return { 1,  8, 32, 10, 10, 0, 10,  15.0f};  // fq1p25
    case 4:  return { 1,  8, 32, 12, 12, 0, 12,  15.0f};  // fq1p5
    case 5:  return { 1,  4, 32,  7, 14, 0, 14,  15.0f};  // fq1p75
    case 6:  return { 2,  4, 32,  8, 16, 0, 16,  22.5f};  // fq2
    case 7:  return { 2,  4, 32, 10, 20, 0, 20,  22.5f};  // fq2p5
    case 8:  return { 1,  4, 32,  8, 16, 1, 24,  19.0f};  // fq3
    case 9:  return { 1,  4, 24,  6, 12, 2, 28,  21.0f};  // fq3p5
    case 10: return { 2,  4, 32,  8, 16, 2, 32,  28.5f};  // fq4
    case 11: return { 2,  4, 32, 10, 20, 2, 36,  28.5f};  // fq4p5
    case 12: return { 2,  4, 32,  8, 16, 3, 40, 114.5f};  // fq5
    case 13: return { 2,  4, 24,  6, 12, 4, 44,  97.5f};  // fq5p5
    case 14: return { 3,  4, 32,  8, 16, 4, 48, 120.0f};  // fq6
    default: return { 0,  4, 32,  0, 64, 0, 64, 128.0f};  // plain8
  }
}

// Cooperative 64-thread decoder for one canonical 16x16 FITQ 2.0 tile (bit-exact with decode_tile_ref_u8).
__device__ __forceinline__ void decode_tile_general_cta64(
    int code_id,
    const DevCodeMeta& meta,
    const uint32_t* __restrict__ tile_words,
    uint8_t out_u8[256],
    int tid) {
  if (code_id == static_cast<int>(Code::PLAIN8)) {
    if (tid < 64) {
      const uint32_t w = __ldg(tile_words + tid);
      out_u8[tid * 4 + 0] = static_cast<uint8_t>(w & 0xFFu);
      out_u8[tid * 4 + 1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
      out_u8[tid * 4 + 2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
      out_u8[tid * 4 + 3] = static_cast<uint8_t>((w >> 24) & 0xFFu);
    }
    return;
  }

  const int V = meta.V;
  const int n_steps = 256 / V;
  if (tid >= n_steps) return;

  const int step = tid;
  const int B = n_steps * meta.ks_c;
  const int wc = meta.wc;
  int bit = (step + 1) * meta.ks_c - meta.L;
  if (bit < 0) bit += B;
  const int hi = bit >> 5;
  const int lo = (hi + 1 == wc) ? 0 : (hi + 1);
  const int sh = bit & 31;
  uint32_t x = __funnelshift_l(__ldg(tile_words + lo), __ldg(tile_words + hi), sh);
  if (meta.L == 24) x >>= 8;

  const int ph = step & 3;
  const uint32_t k0 = hash_k0(ph);
  const uint32_t k1 = hash_k1(ph);
  uint32_t q_packed[4] = {0u, 0u, 0u, 0u};

  if (V == 4) {
    const uint32_t A = x * k0;
    uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    if (meta.mode == 2) {
      c += (x * k1) & 0x0F0F0F0Fu;
    } else if (meta.mode == 3) {
      const uint32_t Bw = x * k1;
      c += Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu);
    }
    uint32_t out_w = c;
    if (meta.f_bits == 1) {
      const uint32_t w = __ldg(tile_words + wc + (step >> 3));
      const int fsh = (3 - (step & 7)) & 31;
      out_w = c + (__funnelshift_l(w, w, fsh) & 0x08080808u);
    } else if (meta.f_bits == 2) {
      const uint32_t w = __ldg(tile_words + wc + (step >> 2));
      const int fsh = (2 - 2 * (step & 3)) & 31;
      out_w = c + (__funnelshift_l(w, w, fsh) & 0x0C0C0C0Cu);
    } else if (meta.f_bits == 3) {
      const int g = wc + 3 * (step >> 3);
      const int s = step & 7;
      const uint32_t w0 = __ldg(tile_words + g + (s < 6 ? (s >> 1) : (s - 6)));
      const uint32_t w1 = __ldg(tile_words + g + (s < 6 ? (s >> 1) : (s - 5)));
      const int fs0 = (s < 6) ? (3 * (s & 1)) : s;
      const int fs1 = (s < 6) ? 0 : (s == 6 ? 4 : 5);
      const uint32_t m0 = (s < 6) ? 0x07070707u : (s == 6 ? 0x03030303u : 0x01010101u);
      const uint32_t m1 = (s < 6) ? 0u : (s == 6 ? 0x04040404u : 0x06060606u);
      const uint32_t f = ((w0 >> fs0) & m0) | ((w1 >> fs1) & m1);
      out_w = (c << 2) + f * 7u;
    } else if (meta.f_bits == 4) {
      const uint32_t w = __ldg(tile_words + wc + (step >> 1));
      const uint32_t f = (w >> (4 * (step & 1))) & 0x0F0F0F0Fu;
      out_w = c * 3u + (f << 2);
    }
    q_packed[0] = out_w;
  } else if (V == 8) {
    const uint32_t A = x * k0;
    const uint32_t Bw = x * k1;
    if (meta.mode == 16) {
      q_packed[0] = A & 0x0F0F0F0Fu;
      q_packed[1] = (A >> 4) & 0x0F0F0F0Fu;
    } else {
      q_packed[0] = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      q_packed[1] = Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu);
    }
  } else {
    // V == 16 (fq0p5, fq0p75)
    const uint32_t A = x * k0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t bits2 = (A >> (2 * q)) & 0x03030303u;
      if (meta.mode == 19) {
        q_packed[q] = bits2;
      } else {
        q_packed[q] = ((bits2 >> 1) & 0x01010101u) + (bits2 & 0x01010101u);
      }
    }
  }

  const int n_words = V >> 2;
  for (int w = 0; w < n_words; ++w) {
    const int idx0 = step * V + w * 4;
    out_u8[idx0 + 0] = static_cast<uint8_t>(q_packed[w] & 0xFFu);
    out_u8[idx0 + 1] = static_cast<uint8_t>((q_packed[w] >> 8) & 0xFFu);
    out_u8[idx0 + 2] = static_cast<uint8_t>((q_packed[w] >> 16) & 0xFFu);
    out_u8[idx0 + 3] = static_cast<uint8_t>((q_packed[w] >> 24) & 0xFFu);
  }
}

// General FWHT + block-128 (with partial tail) A8 quantizer for rot_in in {1,16,32,64,128,256,512,1024}.
// Grid: (M,), Block: (256,), SMEM: max(rot_in, 128) * sizeof(float) (<= 4 KiB).
template <bool kInputBF16>
__global__ void __launch_bounds__(256) gen_convert_a8_kernel(
    const void* __restrict__ x_raw,
    const uint32_t* __restrict__ sign_in,
    int M,
    int K,
    int rot_in,
    float norm_in,
    int8_t* __restrict__ a_out,
    float* __restrict__ scale_bm,
    float* __restrict__ wsum_out) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  __shared__ float s_rot[1024];  // supports rot_in up to 1024
  __shared__ float s_amax[8];
  __shared__ int s_qsum[8];
  __shared__ float s_wsum;

  if (tid == 0) s_wsum = 0.0f;
  __syncthreads();

  const int n_blks = (K + 127) / 128;
  const int chunk = (rot_in > 128) ? rot_in : 128;
  const int n_chunks = (K + chunk - 1) / chunk;

  for (int ch = 0; ch < n_chunks; ++ch) {
    const int k0 = ch * chunk;
    const int k_len = min(chunk, K - k0);

    // Load + sign_in + norm_in
    for (int i = tid; i < k_len; i += blockDim.x) {
      const int k = k0 + i;
      float v = 0.0f;
      if constexpr (kInputBF16) {
        const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_raw) + static_cast<int64_t>(row) * K;
        v = __bfloat162float(xp[k]);
      } else {
        const auto* xp = reinterpret_cast<const float*>(x_raw) + static_cast<int64_t>(row) * K;
        v = xp[k];
      }
      if (sign_in) {
        const uint32_t s = (__ldg(sign_in + (k >> 5)) >> (k & 31)) & 1u;
        if (s) v = -v;
      }
      s_rot[i] = __fmul_rn(v, norm_in);
    }
    __syncthreads();

    // Exact IEEE-754 butterfly FWHT over sub-blocks of size rot_in
    if (rot_in > 1) {
      for (int step = 1; step < rot_in; step <<= 1) {
        const int half_pairs = k_len >> 1;
        for (int p = tid; p < half_pairs; p += blockDim.x) {
          const int grp = p / step;
          const int j = p - grp * step;
          const int idx0 = grp * (step << 1) + j;
          const int idx1 = idx0 + step;
          const float a = s_rot[idx0];
          const float b = s_rot[idx1];
          s_rot[idx0] = __fadd_rn(a, b);
          s_rot[idx1] = __fsub_rn(a, b);
        }
        __syncthreads();
      }
    }

    // Quantize each 128-element (or tail) sub-block inside this chunk
    const int sub_blks = (k_len + 127) / 128;
    for (int sb = 0; sb < sub_blks; ++sb) {
      const int b = (k0 >> 7) + sb;
      if (b >= n_blks) break;
      const int s0 = sb * 128;
      const int blen = min(128, k_len - s0);

      float local_m = 0.0f;
      if (tid < blen) local_m = fabsf(s_rot[s0 + tid]);
      const int lane = tid & 31;
      const int warp = tid >> 5;
      const uint32_t mbits = (local_m == local_m) ? __float_as_uint(local_m) : 0u;
      float wm = __uint_as_float(__reduce_max_sync(0xffffffffu, mbits));
      if (lane == 0) s_amax[warp] = wm;
      __syncthreads();

      float amax = 0.0f;
      if (tid == 0) {
        for (int w = 0; w < 8; ++w) amax = fmaxf(amax, s_amax[w]);
        s_amax[0] = amax;
      }
      __syncthreads();
      amax = s_amax[0];

      const float scale = (amax == amax && amax > 0.0f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
      const float inv = (scale > 0.0f) ? __fdiv_rn(127.0f, amax) : 0.0f;

      int qval = 0;
      if (tid < blen) {
        float r = rintf(__fmul_rn(s_rot[s0 + tid], inv));
        if (r > 127.0f) r = 127.0f;
        if (r < -127.0f) r = -127.0f;
        qval = (r == r) ? int(r) : 0;
        a_out[static_cast<int64_t>(row) * K + k0 + s0 + tid] = static_cast<int8_t>(qval);
      }
      int wq = __reduce_add_sync(0xffffffffu, qval);
      if (lane == 0) s_qsum[warp] = wq;
      __syncthreads();

      if (tid == 0) {
        int total_q = 0;
        for (int w = 0; w < 8; ++w) total_q += s_qsum[w];
        scale_bm[static_cast<int64_t>(b) * M + row] = scale;
        s_wsum = __fadd_rn(s_wsum, __fmul_rn(static_cast<float>(total_q), scale));
      }
      __syncthreads();
    }
  }

  if (tid == 0) wsum_out[row] = s_wsum;
}

// General tile matmul: raw HF [K/16, N/16, W] x a_q[M, K] -> y_pre[M, N] FP32 (pre-unrotation).
// Grid: (N/16, M), Block: (64,). Each block computes 16 output columns for 1 row across all K tiles.
__global__ void __launch_bounds__(64) gen_dense_matmul_kernel(
    const uint32_t* __restrict__ raw_w,
    const int8_t* __restrict__ a_q,
    const float* __restrict__ scale_bm,
    const float* __restrict__ wsum,
    const float* __restrict__ s_row,
    float unit,
    int code_id,
    int M,
    int N,
    int K,
    float* __restrict__ y_pre) {
  const int n_tile = blockIdx.x;
  const int row = blockIdx.y;
  const int nt = N >> 4;
  if (n_tile >= nt || row >= M) return;

  const int tid = threadIdx.x;
  const DevCodeMeta meta = get_dev_code_meta(code_id);
  const int W = meta.words;
  const int kt = K >> 4;
  const int n_blks = (K + 127) >> 7;

  __shared__ uint8_t tile_u8[256];
  __shared__ int8_t x_tile[16];
  __shared__ int s_dot[64];

  const int r_out = tid >> 2;   // 0..15 (output row within 16x16 tile)
  const int k_sub = tid & 3;    // 0..3  (4 K elements per thread)
  float facc = 0.0f;

  const int8_t* x_row = a_q + static_cast<int64_t>(row) * K;
  for (int b = 0; b < n_blks; ++b) {
    const int kt0 = b * 8;
    const int kt1 = min(kt, kt0 + 8);
    int blk_dot = 0;

    for (int k_t = kt0; k_t < kt1; ++k_t) {
      const uint32_t* tw = raw_w + (static_cast<int64_t>(k_t) * nt + n_tile) * W;
      decode_tile_general_cta64(code_id, meta, tw, tile_u8, tid);
      if (tid < 16) x_tile[tid] = x_row[k_t * 16 + tid];
      __syncthreads();

      const int j0 = k_sub * 4;
      const uint8_t* wr = tile_u8 + r_out * 16 + j0;
      blk_dot += static_cast<int>(wr[0]) * static_cast<int>(x_tile[j0 + 0]) +
                 static_cast<int>(wr[1]) * static_cast<int>(x_tile[j0 + 1]) +
                 static_cast<int>(wr[2]) * static_cast<int>(x_tile[j0 + 2]) +
                 static_cast<int>(wr[3]) * static_cast<int>(x_tile[j0 + 3]);
      __syncthreads();
    }

    s_dot[tid] = blk_dot;
    __syncthreads();
    if (k_sub == 0) {
      const int sum4 = s_dot[r_out * 4 + 0] + s_dot[r_out * 4 + 1] +
                       s_dot[r_out * 4 + 2] + s_dot[r_out * 4 + 3];
      const float sc = __ldg(scale_bm + static_cast<int64_t>(b) * M + row);
      facc = fmaf(static_cast<float>(sum4), sc, facc);
    }
    __syncthreads();
  }

  if (k_sub == 0) {
    const int col = n_tile * 16 + r_out;
    const float cws = __fmul_rn(meta.centre, __ldg(wsum + row));
    const float sr = __fmul_rn(__ldg(s_row + col), unit);
    y_pre[static_cast<int64_t>(row) * N + col] = __fmul_rn(__fsub_rn(facc, cws), sr);
  }
}

// General unrotate (rot_out in {1,16,32,64,128,256}) + out_signs + bias + out_mask -> BF16 or FP32.
// Grid: (N / max(rot_out, 16), M), Block: (max(rot_out, 16),) (<= 256).
template <bool kOutBF16>
__global__ void __launch_bounds__(256) gen_unrotate_epilogue_kernel(
    const float* __restrict__ y_pre,
    const uint32_t* __restrict__ out_signs,
    const float* __restrict__ bias,
    const uint8_t* __restrict__ out_mask,
    int M,
    int N,
    int rot_out,
    float norm_out,
    void* __restrict__ y_out_raw) {
  const int blk_len = (rot_out > 16) ? rot_out : 16;
  const int col0 = blockIdx.x * blk_len;
  const int row = blockIdx.y;
  if (row >= M || col0 >= N) return;
  const int tid = threadIdx.x;

  __shared__ float s_buf[256];
  if (tid < blk_len && (col0 + tid) < N) {
    s_buf[tid] = y_pre[static_cast<int64_t>(row) * N + col0 + tid];
  }
  __syncthreads();

  if (rot_out > 1) {
    for (int step = 1; step < rot_out; step <<= 1) {
      if (tid < (rot_out >> 1)) {
        const int grp = tid / step;
        const int j = tid - grp * step;
        const int idx0 = grp * (step << 1) + j;
        const int idx1 = idx0 + step;
        const float a = s_buf[idx0];
        const float b = s_buf[idx1];
        s_buf[idx0] = __fadd_rn(a, b);
        s_buf[idx1] = __fsub_rn(a, b);
      }
      __syncthreads();
    }
  }

  if (tid < blk_len && (col0 + tid) < N) {
    const int col = col0 + tid;
    float v = (rot_out > 1) ? __fmul_rn(s_buf[tid], norm_out) : s_buf[tid];
    if (out_signs && ((__ldg(out_signs + (col >> 5)) >> (col & 31)) & 1u)) v = -v;
    if (bias) v = __fadd_rn(v, __ldg(bias + col));
    if (out_mask && !__ldg(out_mask + col)) v = 0.0f;

    if constexpr (kOutBF16) {
      reinterpret_cast<__nv_bfloat16*>(y_out_raw)[static_cast<int64_t>(row) * N + col] = __float2bfloat16(v);
    } else {
      reinterpret_cast<float*>(y_out_raw)[static_cast<int64_t>(row) * N + col] = v;
    }
  }
}

// General MoE activation kernel: supports Linear(0), SwiGLU(1), ClampedSwiGLU(2), Relu2Tanh(3), GeGLU(4), GeGLUTanh(5).
__global__ void __launch_bounds__(256) gen_moe_act_kernel(
    const float* __restrict__ y1,
    const float* __restrict__ y3,  // non-null iff split_gate_up
    int M,
    int I,
    bool gated,
    bool split_gate_up,
    int activation,
    float act_limit,
    float* __restrict__ h_out) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M || col >= I) return;

  float g = 0.0f, u = 1.0f;
  if (split_gate_up) {
    g = y1[static_cast<int64_t>(row) * I + col];
    u = y3[static_cast<int64_t>(row) * I + col];
  } else if (gated) {
    g = y1[static_cast<int64_t>(row) * (2 * I) + col];
    u = y1[static_cast<int64_t>(row) * (2 * I) + I + col];
  } else {
    g = y1[static_cast<int64_t>(row) * I + col];
  }

  float out = 0.0f;
  switch (activation) {
    case 0:  // Linear
      out = g;
      break;
    case 1:  // SwiGLU
      out = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
      break;
    case 2:  // ClampedSwiGLU
      if (act_limit > 0.0f) {
        if (g > act_limit) g = act_limit;
        if (u > act_limit) u = act_limit;
        if (u < -act_limit) u = -act_limit;
      }
      out = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
      break;
    case 3:  // Relu2Tanh
      if (g > 0.0f) {
        if (act_limit > 0.0f) {
          const float c = __fmul_rn(act_limit, tanhf(__fdiv_rn(g, act_limit)));
          out = __fmul_rn(c, c);
        } else {
          out = __fmul_rn(g, g);
        }
      }
      break;
    case 4: {  // GeGLU (exact erf)
      constexpr float kInvSqrt2 = 0.70710678118654752440f;
      const float gelu = __fmul_rn(__fmul_rn(0.5f, g), __fadd_rn(1.0f, erff(__fmul_rn(g, kInvSqrt2))));
      out = __fmul_rn(gelu, u);
      break;
    }
    case 5: {  // GeGLUTanh
      constexpr float kSqrt2OverPi = 0.79788456080286535588f;
      const float g3 = __fmul_rn(__fmul_rn(g, g), g);
      const float inner = __fmul_rn(kSqrt2OverPi, __fadd_rn(g, __fmul_rn(0.044715f, g3)));
      const float gelu = __fmul_rn(__fmul_rn(0.5f, g), __fadd_rn(1.0f, tanhf(inner)));
      out = __fmul_rn(gelu, u);
      break;
    }
    default:
      out = 0.0f;
      break;
  }
  h_out[static_cast<int64_t>(row) * I + col] = out;
}

// Deterministic fixed-order gather+weighted-combine: ZERO atomicAdd nondeterminism!
// y_pair_f32 [T * topk, H] holds per-(t,k) expert output (0 for out-of-range experts).
template <bool kOutBF16>
__global__ void __launch_bounds__(256) gen_moe_combine_det_kernel(
    const float* __restrict__ y_pair_f32,
    const float* __restrict__ topk_weights,
    int T,
    int topk,
    int H,
    void* __restrict__ y_out_raw) {
  const int t = blockIdx.y;
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T || h >= H) return;
  float acc = 0.0f;
  for (int k = 0; k < topk; ++k) {
    const float w = topk_weights[t * topk + k];
    const float v = y_pair_f32[static_cast<int64_t>(t * topk + k) * H + h];
    acc = __fadd_rn(acc, __fmul_rn(w, v));
  }
  if constexpr (kOutBF16) {
    reinterpret_cast<__nv_bfloat16*>(y_out_raw)[static_cast<int64_t>(t) * H + h] = __float2bfloat16(acc);
  } else {
    reinterpret_cast<float*>(y_out_raw)[static_cast<int64_t>(t) * H + h] = acc;
  }
}

}  // namespace fitq2_core::general_cuda
