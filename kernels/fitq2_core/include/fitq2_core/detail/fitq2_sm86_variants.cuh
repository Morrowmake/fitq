// SPDX-License-Identifier: Apache-2.0
// Standalone FITQ 2.0 sm_86 (RTX 3080 Ti / 3090) MoE Kernel Variants.
// Uses L2::evict_first weight streaming sized for sm_86's 99 KiB opt-in SMEM across mixed-width MoE shapes:
//   - Non-gated Relu2Tanh: w1 [4096, 768], w2 [768, 4096], 4-code (fq2p5, fq3, fq3p5, fq4), output_mask + 16*tanh(x/16) ReLU^2
//   - 3-code SwiGLU:       gu [1024, 2048], dn [2048, 512], 3-code (fq4, fq4p5, fq5) / (fq3p5, fq4, fq4p5), SwiGLU
//   - 2-code SwiGLU:       gu [1024, 2048], dn [2048, 512], 2-code (fq5, fq6), SwiGLU
#pragma once

#include "fitq2_moe_v2_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace fitq2_sm86 {

using namespace fitq2;
using namespace fitq2_moe;

constexpr float kNorm128 = 0.08838834764831844f;

// Unified device expert descriptor for sm_86 MoE kernels (handles gated SwiGLU and non-gated Relu2Tanh)
struct Sm86Expert {
  const uint4*    w1_hyb;       // gate+up (gated) or w1 (non-gated) in repack_hybrid layout
  const float*    srow_1;       // [N1]
  const uint32_t* os_1;         // [N1/32]
  const uint8_t*  out_mask_1;   // [N1] nullable (non-gated masked experts; nullptr = all 1s)
  float           unit_1;
  int             code_1;

  const uint4*    w2_hyb;       // down (gated) or w2 (non-gated) in repack_hybrid layout
  const float*    srow_2;       // [N2]
  const uint32_t* os_2;         // [N2/32]
  const uint32_t* sign_in_2;    // [I/32] per-expert (gated) or shared (non-gated)
  float           unit_2;
  int             code_2;
};

// =============================================================================
// 0. GDDR6X Cold-L2 Hardware Bandwidth Microbenchmark Helper (uint4 read-only & read+write)
// =============================================================================
__global__ void __launch_bounds__(256) gddr6x_read_bw_kernel(
    const uint4* __restrict__ src, size_t n_u4, uint32_t* __restrict__ sink) {
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (size_t i = tid; i < n_u4; i += stride) {
    uint4 v = __ldg(src + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xDEADBEEFu) sink[tid & 255] = acc;
}

__global__ void __launch_bounds__(256) gddr6x_copy_bw_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = tid; i < n_u4; i += stride) {
    dst[i] = __ldg(src + i);
  }
}

// =============================================================================
// 1. Shared Activation Quantizers & Epilogues
// =============================================================================
__global__ void __launch_bounds__(256) quant_act_f32_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ sign_in,
    int M, int K,
    uint32_t* __restrict__ out_quads,
    uint32_t* __restrict__ out_raw,
    float* __restrict__ out_scale_bm,
    float* __restrict__ out_wsum) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n_blks = K >> 7;
  __shared__ float blk_ws[64];

  const float4* row_f4 = reinterpret_cast<const float4*>(x + (int64_t)row * K);
  uint32_t* q_row = out_quads + (int64_t)row * (K >> 2);
  uint32_t* r_row = out_raw   + (int64_t)row * (K >> 2);

  for (int blk = warp; blk < n_blks; blk += 8) {
    const int base = blk << 7, c0 = base + 4 * lane;
    const float4 f = row_f4[(base >> 2) + lane];
    const uint32_t sgn = sign_in ? (__ldg(sign_in + (c0 >> 5)) >> (c0 & 31)) : 0u;
    float v[4];
    v[0] = f.x * ((sgn & 1u) ? -kNorm128 : kNorm128);
    v[1] = f.y * ((sgn & 2u) ? -kNorm128 : kNorm128);
    v[2] = f.z * ((sgn & 4u) ? -kNorm128 : kNorm128);
    v[3] = f.w * ((sgn & 8u) ? -kNorm128 : kNorm128);
    wht_stage_upto(v, 128, lane);

    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    const uint32_t mbits = (m == m) ? __float_as_uint(m) : 0u;
    m = __uint_as_float(__reduce_max_sync(0xffffffffu, mbits));
    const float scale = (m == m && m > 0.f) ? __fdiv_rn(m, 127.0f) : 0.f;
    const float inv   = (scale > 0.f) ? __fdiv_rn(127.0f, m) : 0.f;
    auto qf = [&](float val) -> int {
      float r = rintf(__fmul_rn(val, inv));
      if (r > 127.f) r = 127.f;
      if (r < -127.f) r = -127.f;
      return (r == r) ? int(r) : 0;
    };
    const uint32_t pk = (uint32_t)(qf(v[0]) & 0xFF) |
                        ((uint32_t)(qf(v[1]) & 0xFF) << 8) |
                        ((uint32_t)(qf(v[2]) & 0xFF) << 16) |
                        ((uint32_t)(qf(v[3]) & 0xFF) << 24);
    const int sub = lane >> 4, k4 = lane & 15;
    q_row[((2 * blk + sub) << 4) + (k4 & 3) * 4 + (k4 >> 2)] = pk;
    r_row[(blk << 5) + lane] = pk;

    const int s = __reduce_add_sync(0xffffffffu, __dp4a(0x01010101, (int)pk, 0));
    if (lane == 0) {
      out_scale_bm[(int64_t)blk * M + row] = scale;
      blk_ws[blk] = __fmul_rn((float)s, scale);
    }
  }
  __syncthreads();
  if (tid == 0) {
    float ws = 0.0f;
    for (int b = 0; b < n_blks; ++b) ws = __fadd_rn(ws, blk_ws[b]);
    out_wsum[row] = ws;
  }
}

// Helper: binary search group g for entry pos in grp_start[0..ng]
__device__ __forceinline__ int find_group_bs(const int32_t* __restrict__ grp_start, int ng, int pos) {
  int lo = 0, hi = ng;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (__ldg(grp_start + mid) <= pos) lo = mid;
    else hi = mid;
  }
  return lo;
}

// Gated SwiGLU + per-expert dn_sign_in + FWHT-128 + A8 quant (from FP32 or BF16 y_gu)
template <bool kFromBF16>
__global__ void __launch_bounds__(128) swiglu_quant_down_kernel(
    const void* __restrict__ y_gu_raw,
    const Sm86Expert* __restrict__ exps,
    const int32_t* __restrict__ grp_exp_id,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_dev,
    int cap_entries, int I, float swiglu_limit,
    uint32_t* __restrict__ out_quads,
    uint32_t* __restrict__ out_raw,
    float* __restrict__ out_scale_bm,
    float* __restrict__ out_wsum) {
  const int pos = blockIdx.x;
  const int ng = __ldg(n_groups_dev);
  if (ng <= 0) return;
  const int tot = __ldg(grp_start + ng);
  if (pos >= tot) return;

  const int g = find_group_bs(grp_start, ng, pos);
  const Sm86Expert& ex = exps[__ldg(grp_exp_id + g)];
  const uint32_t* sign_in = ex.sign_in_2;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n_blks = I >> 7;
  __shared__ float blk_ws[64];

  uint32_t* q_row = out_quads + (int64_t)pos * (I >> 2);
  uint32_t* r_row = out_raw   + (int64_t)pos * (I >> 2);

  for (int blk = warp; blk < n_blks; blk += 4) {
    const int base = blk << 7, c0 = base + 4 * lane;
    float gf[4], uf[4];
    if constexpr (kFromBF16) {
      const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(y_gu_raw) + (int64_t)pos * (2 * I);
      for (int k = 0; k < 4; ++k) {
        gf[k] = __bfloat162float(row[c0 + k]);
        uf[k] = __bfloat162float(row[I + c0 + k]);
      }
    } else {
      const float4* row4 = reinterpret_cast<const float4*>(y_gu_raw) + (int64_t)pos * (I >> 1);
      float4 gv = row4[(base >> 2) + lane];
      float4 uv = row4[((I + base) >> 2) + lane];
      gf[0] = gv.x; gf[1] = gv.y; gf[2] = gv.z; gf[3] = gv.w;
      uf[0] = uv.x; uf[1] = uv.y; uf[2] = uv.z; uf[3] = uv.w;
    }
    const uint32_t sgn = sign_in ? (__ldg(sign_in + (c0 >> 5)) >> (c0 & 31)) : 0u;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float gv = gf[k], uv = uf[k];
      if (swiglu_limit > 0.0f) {
        if (gv > swiglu_limit) gv = swiglu_limit;
        if (uv > swiglu_limit) uv = swiglu_limit;
        if (uv < -swiglu_limit) uv = -swiglu_limit;
      }
      float act = (gv / (1.0f + expf(-gv))) * uv;
      v[k] = act * (((sgn >> k) & 1u) ? -kNorm128 : kNorm128);
    }
    wht_stage_upto(v, 128, lane);

    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    const uint32_t mbits = (m == m) ? __float_as_uint(m) : 0u;
    m = __uint_as_float(__reduce_max_sync(0xffffffffu, mbits));
    const float scale = (m == m && m > 0.f) ? __fdiv_rn(m, 127.0f) : 0.f;
    const float inv   = (scale > 0.f) ? __fdiv_rn(127.0f, m) : 0.f;
    auto qf = [&](float val) -> int {
      float r = rintf(__fmul_rn(val, inv));
      if (r > 127.f) r = 127.f;
      if (r < -127.f) r = -127.f;
      return (r == r) ? int(r) : 0;
    };
    const uint32_t pk = (uint32_t)(qf(v[0]) & 0xFF) |
                        ((uint32_t)(qf(v[1]) & 0xFF) << 8) |
                        ((uint32_t)(qf(v[2]) & 0xFF) << 16) |
                        ((uint32_t)(qf(v[3]) & 0xFF) << 24);
    const int sub = lane >> 4, k4 = lane & 15;
    q_row[((2 * blk + sub) << 4) + (k4 & 3) * 4 + (k4 >> 2)] = pk;
    r_row[(blk << 5) + lane] = pk;

    const int s = __reduce_add_sync(0xffffffffu, __dp4a(0x01010101, (int)pk, 0));
    if (lane == 0) {
      out_scale_bm[(int64_t)blk * cap_entries + pos] = scale;
      blk_ws[blk] = __fmul_rn((float)s, scale);
    }
  }
  __syncthreads();
  if (tid == 0) {
    float ws = 0.0f;
    for (int b = 0; b < n_blks; ++b) ws = __fadd_rn(ws, blk_ws[b]);
    out_wsum[pos] = ws;
  }
}

// Non-gated masked activation: output_mask + 16*tanh(x/16) clamped ReLU^2 + shared w2_sign_in + FWHT-128 + A8 quant
// Block=256 (8 warps) over I=4096 (32 blocks -> 4 blocks/warp)
template <bool kFromBF16>
__global__ void __launch_bounds__(256) nongated_act_quant_down_kernel(
    const void* __restrict__ y_w1_raw,
    const Sm86Expert* __restrict__ exps,
    const int32_t* __restrict__ grp_exp_id,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_dev,
    int cap_entries, int I, float clamp_scale,
    uint32_t* __restrict__ out_quads,
    uint32_t* __restrict__ out_raw,
    float* __restrict__ out_scale_bm,
    float* __restrict__ out_wsum) {
  const int pos = blockIdx.x;
  const int ng = __ldg(n_groups_dev);
  if (ng <= 0) return;
  const int tot = __ldg(grp_start + ng);
  if (pos >= tot) return;

  const int g = find_group_bs(grp_start, ng, pos);
  const Sm86Expert& ex = exps[__ldg(grp_exp_id + g)];
  const uint8_t* out_mask = ex.out_mask_1;
  const uint32_t* sign_in = ex.sign_in_2;
  const float inv_clamp = 1.0f / clamp_scale;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n_blks = I >> 7;
  __shared__ float blk_ws[64];

  uint32_t* q_row = out_quads + (int64_t)pos * (I >> 2);
  uint32_t* r_row = out_raw   + (int64_t)pos * (I >> 2);

  for (int blk = warp; blk < n_blks; blk += 8) {
    const int base = blk << 7, c0 = base + 4 * lane;
    float xf[4];
    if constexpr (kFromBF16) {
      const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(y_w1_raw) + (int64_t)pos * I;
      for (int k = 0; k < 4; ++k) xf[k] = __bfloat162float(row[c0 + k]);
    } else {
      const float4* row4 = reinterpret_cast<const float4*>(y_w1_raw) + (int64_t)pos * (I >> 2);
      float4 xv = row4[(base >> 2) + lane];
      xf[0] = xv.x; xf[1] = xv.y; xf[2] = xv.z; xf[3] = xv.w;
    }
    const uchar4 mk = out_mask ? *reinterpret_cast<const uchar4*>(out_mask + c0) : make_uchar4(1, 1, 1, 1);
    const uint8_t m[4] = {mk.x, mk.y, mk.z, mk.w};
    const uint32_t sgn = sign_in ? (__ldg(sign_in + (c0 >> 5)) >> (c0 & 31)) : 0u;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float x = m[k] ? xf[k] : 0.0f;
      float act = 0.0f;
      if (x > 0.0f) {
        float c = clamp_scale * tanhf(x * inv_clamp);
        act = c * c;
      }
      v[k] = act * (((sgn >> k) & 1u) ? -kNorm128 : kNorm128);
    }
    wht_stage_upto(v, 128, lane);

    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    const uint32_t mbits = (mx == mx) ? __float_as_uint(mx) : 0u;
    mx = __uint_as_float(__reduce_max_sync(0xffffffffu, mbits));
    const float scale = (mx == mx && mx > 0.f) ? __fdiv_rn(mx, 127.0f) : 0.f;
    const float inv   = (scale > 0.f) ? __fdiv_rn(127.0f, mx) : 0.f;
    auto qf = [&](float val) -> int {
      float r = rintf(__fmul_rn(val, inv));
      if (r > 127.f) r = 127.f;
      if (r < -127.f) r = -127.f;
      return (r == r) ? int(r) : 0;
    };
    const uint32_t pk = (uint32_t)(qf(v[0]) & 0xFF) |
                        ((uint32_t)(qf(v[1]) & 0xFF) << 8) |
                        ((uint32_t)(qf(v[2]) & 0xFF) << 16) |
                        ((uint32_t)(qf(v[3]) & 0xFF) << 24);
    const int sub = lane >> 4, k4 = lane & 15;
    q_row[((2 * blk + sub) << 4) + (k4 & 3) * 4 + (k4 >> 2)] = pk;
    r_row[(blk << 5) + lane] = pk;

    const int s = __reduce_add_sync(0xffffffffu, __dp4a(0x01010101, (int)pk, 0));
    if (lane == 0) {
      out_scale_bm[(int64_t)blk * cap_entries + pos] = scale;
      blk_ws[blk] = __fmul_rn((float)s, scale);
    }
  }
  __syncthreads();
  if (tid == 0) {
    float ws = 0.0f;
    for (int b = 0; b < n_blks; ++b) ws = __fadd_rn(ws, blk_ws[b]);
    out_wsum[pos] = ws;
  }
}

// Direct FP32 epilogue (fuses scatter to out[dst_row[T_y+r]] when dst_row != nullptr)
__device__ __forceinline__ void dec8_epilogue_f32_direct(
    float (&facc)[2][4], float* ep_y, float centre, const float* x_wsum,
    int src_r0, int src_r1, int T_y, int T_z, int col0, int N,
    const float* s_row, const uint32_t* out_signs, float unit,
    int warp, int lane, int g, int t, const int32_t* dst_row, float* __restrict__ y_f32) {
  constexpr int EP = 132;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int lc0 = (2 * warp + j) * 16 + g, o0 = col0 + lc0;
    const float sr0 = __fmul_rn(__ldg(s_row + o0), unit);
    const float sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
    if (src_r0 >= 0) {
      const float cws = __fmul_rn(centre, __ldg(x_wsum + src_r0));
      ep_y[(2 * t) * EP + lc0]     = __fmul_rn(__fsub_rn(facc[j][0], cws), sr0);
      ep_y[(2 * t) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][2], cws), sr8);
    }
    if (src_r1 >= 0) {
      const float cws = __fmul_rn(centre, __ldg(x_wsum + src_r1));
      ep_y[(2 * t + 1) * EP + lc0]     = __fmul_rn(__fsub_rn(facc[j][1], cws), sr0);
      ep_y[(2 * t + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][3], cws), sr8);
    }
  }
  __syncthreads();
  for (int r = warp; r < T_z; r += 4) {
    const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
    float v[4] = {vf.x, vf.y, vf.z, vf.w};
    unrotate128_contig_f32(v, 128, kNorm128, lane);
    if (out_signs) {
      const int gc0 = col0 + 4 * lane;
      const uint32_t os4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu;
      if (os4 & 1u) v[0] = -v[0];
      if (os4 & 2u) v[1] = -v[1];
      if (os4 & 4u) v[2] = -v[2];
      if (os4 & 8u) v[3] = -v[3];
    }
    const int out_r = dst_row ? __ldg(dst_row + T_y + r) : (T_y + r);
    *reinterpret_cast<float4*>(y_f32 + int64_t(out_r) * N + col0 + 4 * lane) =
        make_float4(v[0], v[1], v[2], v[3]);
  }
}

// =============================================================================
// 2. Control v1 Helpers (multi-launch bucket + BF16 + scatter)
// =============================================================================
constexpr int kV1CodeBase = FQ2P5;  // supports fq2p5(7)..fq6(14) = 8 codes
constexpr int kV1NumCodes = 8;

__global__ void __launch_bounds__(32) build_buckets_v1_kernel(
    const Sm86Expert* __restrict__ exps,
    const int32_t* __restrict__ grp_exp_id,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ tok_idx,
    int max_tiles_per_code,
    ExpertDesc* __restrict__ desc_out,
    int* __restrict__ sorted_tok,
    int4* __restrict__ w1_tiles,
    int* __restrict__ w1_counts,
    int4* __restrict__ w2_tiles,
    int* __restrict__ w2_counts) {
  if (threadIdx.x != 0) return;
  for (int c = 0; c < kV1NumCodes; ++c) { w1_counts[c] = 0; w2_counts[c] = 0; }
  const int ng = __ldg(n_groups_dev);
  for (int g = 0; g < ng; ++g) {
    const int st = grp_start[g], en = grp_start[g + 1], len = en - st;
    const Sm86Expert& ex = exps[grp_exp_id[g]];
    ExpertDesc E{};
    E.w_gu = ex.w1_hyb; E.srow_gu = ex.srow_1; E.os_gu = ex.os_1; E.unit_gu = ex.unit_1;
    E.rot_out_gu = 128; E.norm_out_gu = kNorm128; E.code_gu = ex.code_1;
    E.w_down = ex.w2_hyb; E.srow_down = ex.srow_2; E.os_down = ex.os_2; E.unit_down = ex.unit_2;
    E.rot_out_down = 128; E.norm_out_down = kNorm128; E.code_down = ex.code_2;
    desc_out[g] = E;
    for (int p = st; p < en; ++p) sorted_tok[p] = tok_idx[p];
    const int c1 = ex.code_1 - kV1CodeBase;
    const int c2 = ex.code_2 - kV1CodeBase;
    if (c1 >= 0 && c1 < kV1NumCodes) {
      int idx = w1_counts[c1]++;
      w1_tiles[c1 * max_tiles_per_code + idx] = make_int4(g, st, len, 1);
    }
    if (c2 >= 0 && c2 < kV1NumCodes) {
      int idx = w2_counts[c2]++;
      w2_tiles[c2 * max_tiles_per_code + idx] = make_int4(g, st, len, 1);
    }
  }
}

__global__ void __launch_bounds__(256) scatter_bf16_to_f32_v1_kernel(
    const __nv_bfloat16* __restrict__ y_bf16,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ dst_row,
    int H, float* __restrict__ out_f32) {
  const int pos = blockIdx.x;
  const int ng = __ldg(n_groups_dev);
  if (ng <= 0) return;
  if (pos >= __ldg(grp_start + ng)) return;
  const int dr = __ldg(dst_row + pos);
  const __nv_bfloat16* src = y_bf16 + (int64_t)pos * H;
  float* dst = out_f32 + (int64_t)dr * H;
  for (int c = threadIdx.x; c < H; c += 256) {
    dst[c] = __bfloat162float(src[c]);
  }
}

// =============================================================================
// 3. Variant A1: Direct 0-Bucket FP32-Scatter InCTA-Sw4/Sw3/Sw2/Sw1 (dec8_u2_s2, STAGES=2)
// =============================================================================
template <int C0, int C1, int C2, int C3, bool kByToken, int kMinCtas>
__global__ void __launch_bounds__(128, kMinCtas) fitq2_dec_sw_u2s2_f32_kernel(
    const Sm86Expert* __restrict__ exps,
    const int32_t* __restrict__ grp_exp_id,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ dst_row,
    const uint4* __restrict__ x_quads,
    const float* __restrict__ x_scale_bm,
    const float* __restrict__ x_wsum,
    int M_in, int N, int K,
    float* __restrict__ y_f32) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int g = blockIdx.y;
  if (g >= __ldg(n_groups_dev)) return;
  const int s0 = __ldg(grp_start + g);
  const int len = __ldg(grp_start + g + 1) - s0;
  if (len <= 0) return;

  const Sm86Expert& ex = exps[__ldg(grp_exp_id + g)];
  const int code = kByToken ? ex.code_1 : ex.code_2;

  ExpertDesc E{};
  if constexpr (kByToken) {
    E.w_gu = ex.w1_hyb; E.srow_gu = ex.srow_1; E.os_gu = ex.os_1; E.unit_gu = ex.unit_1;
  } else {
    E.w_down = ex.w2_hyb; E.srow_down = ex.srow_2; E.os_down = ex.os_2; E.unit_down = ex.unit_2;
  }

  const int bn = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gl = lane >> 2, tl = lane & 3;
  const int src_r0 = (2 * tl < len)     ? (kByToken ? __ldg(tok_idx + s0 + 2 * tl)     : (s0 + 2 * tl))     : -1;
  const int src_r1 = (2 * tl + 1 < len) ? (kByToken ? __ldg(tok_idx + s0 + 2 * tl + 1) : (s0 + 2 * tl + 1)) : -1;
  const int4 T0 = make_int4(0, s0, len, 1);
  RouteBuf R{const_cast<int*>(tok_idx), nullptr, nullptr, nullptr, nullptr};

  float facc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float centre = 0.0f;
  if (code == C0) {
    dec8_u2_s2_kloop<C0, kByToken>(&E, T0, x_quads, x_scale_bm, M_in, K, bn, 1, R, smem, lane, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C0>::centre;
  } else if (C1 >= 0 && code == C1) {
    constexpr int C1_safe = (C1 >= 0) ? C1 : C0;
    dec8_u2_s2_kloop<C1_safe, kByToken>(&E, T0, x_quads, x_scale_bm, M_in, K, bn, 1, R, smem, lane, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C1_safe>::centre;
  } else if (C2 >= 0 && code == C2) {
    constexpr int C2_safe = (C2 >= 0) ? C2 : C0;
    dec8_u2_s2_kloop<C2_safe, kByToken>(&E, T0, x_quads, x_scale_bm, M_in, K, bn, 1, R, smem, lane, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C2_safe>::centre;
  } else if (C3 >= 0 && code == C3) {
    constexpr int C3_safe = (C3 >= 0) ? C3 : C0;
    dec8_u2_s2_kloop<C3_safe, kByToken>(&E, T0, x_quads, x_scale_bm, M_in, K, bn, 1, R, smem, lane, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C3_safe>::centre;
  } else {
    __trap();
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  dec8_epilogue_f32_direct(
      facc, reinterpret_cast<float*>(smem), centre, x_wsum, src_r0, src_r1, s0, len, bn * 128, N,
      kByToken ? E.srow_gu : E.srow_down, kByToken ? E.os_gu : E.os_down,
      kByToken ? E.unit_gu : E.unit_down, warp, lane, gl, tl,
      kByToken ? nullptr : dst_row, y_f32);
}

// =============================================================================
// 4. Variant A2: Direct 0-Bucket FP32-Scatter InCTA-Sw4/Sw3/Sw2 (dec8_cp42 STAGES=3 K128)
// =============================================================================
template <int C, bool kByToken>
__device__ __forceinline__ void dec8_cp42_s3_kloop(
    const ExpertDesc* __restrict__ experts, int4 T0,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm,
    int M_in, int K, int bn, RouteBuf R, unsigned char* smem,
    int lane, int warp, int g, int t, int src_r0, int src_r1,
    float (&facc)[2][4]) {
  using S = Spec<C>;
  constexpr int W = S::words, kAccBias = 0x4B400000;
  constexpr uint32_t WBUF_B = 4u * W * 16u;
  const int n_quads = K >> 6, n_blks = K >> 7;
  const int src_row_g = (g < T0.z) ? (kByToken ? __ldg(R.sorted + T0.y + g) : (T0.y + g)) : -1;
  const uint4* xrow = (src_row_g >= 0) ? (x_quads + int64_t(src_row_g) * n_quads * 4 + t) : nullptr;
  const uint4* wptr = (kByToken ? experts[0].w_gu : experts[0].w_down) + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  constexpr int W_STEP = 8 * W;

  uint64_t l2_pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));

  CodeRegs<C, false> cr(lane);
  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * (3u * WBUF_B);
  const uint4 zero = make_uint4(0, 0, 0, 0);

  auto issue_blk = [&](int stg) {
    const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
    cp_async_tile_lane_hint<W>(dst + 0u * W * 16u, wptr, lane, l2_pol);
    cp_async_tile_lane_hint<W>(dst + 1u * W * 16u, wptr + W, lane, l2_pol);
    cp_async_tile_lane_hint<W>(dst + 2u * W * 16u, wptr + W_STEP, lane, l2_pol);
    cp_async_tile_lane_hint<W>(dst + 3u * W * 16u, wptr + W_STEP + W, lane, l2_pol);
    wptr += 2 * W_STEP;
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    if (s < n_blks) issue_blk(s);
    else asm volatile("cp.async.commit_group;" ::: "memory");
  }
  int cur = 0;
#pragma unroll 1
  for (int blk = 0; blk < n_blks; ++blk) {
    const int nxt = blk + 2;
    const int nxt_s = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
    if (nxt < n_blks) issue_blk(nxt_s);
    else asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 2;" ::: "memory");
    __syncwarp();
    const uint4 xq0 = xrow ? xrow[4 * (2 * blk)] : zero;
    const uint4 xq1 = xrow ? xrow[4 * (2 * blk + 1)] : zero;
    const float sc0 = (src_r0 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r0) : 0.f;
    const float sc1 = (src_r1 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r1) : 0.f;
    const uint32_t cb0 = wbase + cur * WBUF_B;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int acc[4] = {kAccBias, kAccBias, kAccBias, kAccBias};
      uint32_t a[4];
      const uint32_t w0 = cb0 + j * W * 16u;
      cr.template decode_half_u2<0>(w0, a, lane);
      mma_u8s8(acc, a, xq0.x, xq0.y);
      cr.template decode_half_u2<1>(w0, a, lane);
      mma_u8s8(acc, a, xq0.z, xq0.w);
      const uint32_t w1 = cb0 + (2 + j) * W * 16u;
      cr.template decode_half_u2<0>(w1, a, lane);
      mma_u8s8(acc, a, xq1.x, xq1.y);
      cr.template decode_half_u2<1>(w1, a, lane);
      mma_u8s8(acc, a, xq1.z, xq1.w);
      facc[j][0] = fmaf(__fsub_rn(__int_as_float(acc[0]), 12582912.0f), sc0, facc[j][0]);
      facc[j][1] = fmaf(__fsub_rn(__int_as_float(acc[1]), 12582912.0f), sc1, facc[j][1]);
      facc[j][2] = fmaf(__fsub_rn(__int_as_float(acc[2]), 12582912.0f), sc0, facc[j][2]);
      facc[j][3] = fmaf(__fsub_rn(__int_as_float(acc[3]), 12582912.0f), sc1, facc[j][3]);
    }
    cur = (cur == 2) ? 0 : (cur + 1);
  }
}

template <int C0, int C1, int C2, int C3, bool kByToken, int kMinCtas>
__global__ void __launch_bounds__(128, kMinCtas) fitq2_dec_sw_cp42_f32_kernel(
    const Sm86Expert* __restrict__ exps,
    const int32_t* __restrict__ grp_exp_id,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ dst_row,
    const uint4* __restrict__ x_quads,
    const float* __restrict__ x_scale_bm,
    const float* __restrict__ x_wsum,
    int M_in, int N, int K,
    float* __restrict__ y_f32) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int g = blockIdx.y;
  if (g >= __ldg(n_groups_dev)) return;
  const int s0 = __ldg(grp_start + g);
  const int len = __ldg(grp_start + g + 1) - s0;
  if (len <= 0) return;

  const Sm86Expert& ex = exps[__ldg(grp_exp_id + g)];
  const int code = kByToken ? ex.code_1 : ex.code_2;
  ExpertDesc E{};
  if constexpr (kByToken) {
    E.w_gu = ex.w1_hyb; E.srow_gu = ex.srow_1; E.os_gu = ex.os_1; E.unit_gu = ex.unit_1;
  } else {
    E.w_down = ex.w2_hyb; E.srow_down = ex.srow_2; E.os_down = ex.os_2; E.unit_down = ex.unit_2;
  }

  const int bn = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gl = lane >> 2, tl = lane & 3;
  const int src_r0 = (2 * tl < len)     ? (kByToken ? __ldg(tok_idx + s0 + 2 * tl)     : (s0 + 2 * tl))     : -1;
  const int src_r1 = (2 * tl + 1 < len) ? (kByToken ? __ldg(tok_idx + s0 + 2 * tl + 1) : (s0 + 2 * tl + 1)) : -1;
  const int4 T0 = make_int4(0, s0, len, 1);
  RouteBuf R{const_cast<int*>(tok_idx), nullptr, nullptr, nullptr, nullptr};

  float facc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float centre = 0.0f;
  if (code == C0) {
    dec8_cp42_s3_kloop<C0, kByToken>(&E, T0, x_quads, x_scale_bm, M_in, K, bn, R, smem, lane, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C0>::centre;
  } else if (C1 >= 0 && code == C1) {
    constexpr int C1_safe = (C1 >= 0) ? C1 : C0;
    dec8_cp42_s3_kloop<C1_safe, kByToken>(&E, T0, x_quads, x_scale_bm, M_in, K, bn, R, smem, lane, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C1_safe>::centre;
  } else if (C2 >= 0 && code == C2) {
    constexpr int C2_safe = (C2 >= 0) ? C2 : C0;
    dec8_cp42_s3_kloop<C2_safe, kByToken>(&E, T0, x_quads, x_scale_bm, M_in, K, bn, R, smem, lane, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C2_safe>::centre;
  } else if (C3 >= 0 && code == C3) {
    constexpr int C3_safe = (C3 >= 0) ? C3 : C0;
    dec8_cp42_s3_kloop<C3_safe, kByToken>(&E, T0, x_quads, x_scale_bm, M_in, K, bn, R, smem, lane, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C3_safe>::centre;
  } else {
    __trap();
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  dec8_epilogue_f32_direct(
      facc, reinterpret_cast<float*>(smem), centre, x_wsum, src_r0, src_r1, s0, len, bn * 128, N,
      kByToken ? E.srow_gu : E.srow_down, kByToken ? E.os_gu : E.os_down,
      kByToken ? E.unit_gu : E.unit_down, warp, lane, gl, tl,
      kByToken ? nullptr : dst_row, y_f32);
}

// =============================================================================
// 5. Variant C: Narrow-T (T <= 3) dp4a.u32.s32 Vector-GEMV on repack_hybrid
//    No MMA padding waste, reads contiguous x_raw directly, 0-bit exact dot products!
// =============================================================================
__device__ __forceinline__ int dp4a_u8s8(uint32_t a_u8, uint32_t b_s8, int c) {
  int d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(b_s8), "r"(c));
  return d;
}

template <int C, bool kByToken, int kMaxT>
__device__ __forceinline__ void dp4a_narrow_kloop(
    const uint4* __restrict__ w_base_hyb,
    const int32_t* __restrict__ src_rows,
    int len,
    const uint32_t* __restrict__ x_raw,
    const float* __restrict__ x_scale_bm,
    int M_in, int K, int bn,
    unsigned char* smem,
    int lane, int warp, int tl,
    float (&facc)[2][kMaxT][2]) {
  using S = Spec<C>;
  constexpr int W = S::words;
  constexpr uint32_t WBUF_B = 4u * W * 16u;
  const int n_quads = K >> 6, n_blks = K >> 7;
  const int row_stride_u32 = K >> 2;
  const uint4* wptr = w_base_hyb + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  constexpr int W_STEP = 8 * W;

  uint64_t l2_pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));

  CodeRegs<C, false> cr(lane);
  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * (2u * WBUF_B);

  auto issue_blk = [&](int stg) {
    const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
    cp_async_tile_lane_hint<W>(dst + 0u * W * 16u, wptr, lane, l2_pol);
    cp_async_tile_lane_hint<W>(dst + 1u * W * 16u, wptr + W, lane, l2_pol);
    cp_async_tile_lane_hint<W>(dst + 2u * W * 16u, wptr + W_STEP, lane, l2_pol);
    cp_async_tile_lane_hint<W>(dst + 3u * W * 16u, wptr + W_STEP + W, lane, l2_pol);
    wptr += 2 * W_STEP;
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if (0 < n_blks) issue_blk(0);
  else asm volatile("cp.async.commit_group;" ::: "memory");
  int cur = 0;

#pragma unroll 1
  for (int blk = 0; blk < n_blks; ++blk) {
    if (blk + 1 < n_blks) issue_blk(cur ^ 1);
    else asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncwarp();

    // Load contiguous x_raw for active tokens (each lane loads its own tl slice: 4 bytes per sub-quad)
    uint32_t xq[kMaxT][8];
    float sc[kMaxT];
#pragma unroll
    for (int r = 0; r < kMaxT; ++r) {
      if (r < len) {
        const int sr = src_rows[r];
        const uint32_t* xp = x_raw + (int64_t)sr * row_stride_u32 + (blk << 5) + tl;
        xq[r][0] = __ldg(xp + 0);  xq[r][1] = __ldg(xp + 4);
        xq[r][2] = __ldg(xp + 8);  xq[r][3] = __ldg(xp + 12);
        xq[r][4] = __ldg(xp + 16); xq[r][5] = __ldg(xp + 20);
        xq[r][6] = __ldg(xp + 24); xq[r][7] = __ldg(xp + 28);
        sc[r] = __ldg(x_scale_bm + (int64_t)blk * M_in + sr);
      } else {
        sc[r] = 0.f;
      }
    }

    const uint32_t cb0 = wbase + cur * WBUF_B;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int acc[kMaxT][2];
#pragma unroll
      for (int r = 0; r < kMaxT; ++r) { acc[r][0] = 0; acc[r][1] = 0; }
      uint32_t a[4];

      // Quad 0, Half 0 (k=0..31)
      const uint32_t w0 = cb0 + j * W * 16u;
      cr.template decode_half_u2<0>(w0, a, lane);
#pragma unroll
      for (int r = 0; r < kMaxT; ++r) {
        if (r < len) {
          acc[r][0] = dp4a_u8s8(a[0], xq[r][0], acc[r][0]);
          acc[r][0] = dp4a_u8s8(a[2], xq[r][1], acc[r][0]);
          acc[r][1] = dp4a_u8s8(a[1], xq[r][0], acc[r][1]);
          acc[r][1] = dp4a_u8s8(a[3], xq[r][1], acc[r][1]);
        }
      }
      // Quad 0, Half 1 (k=32..63)
      cr.template decode_half_u2<1>(w0, a, lane);
#pragma unroll
      for (int r = 0; r < kMaxT; ++r) {
        if (r < len) {
          acc[r][0] = dp4a_u8s8(a[0], xq[r][2], acc[r][0]);
          acc[r][0] = dp4a_u8s8(a[2], xq[r][3], acc[r][0]);
          acc[r][1] = dp4a_u8s8(a[1], xq[r][2], acc[r][1]);
          acc[r][1] = dp4a_u8s8(a[3], xq[r][3], acc[r][1]);
        }
      }
      // Quad 1, Half 0 (k=64..95)
      const uint32_t w1 = cb0 + (2 + j) * W * 16u;
      cr.template decode_half_u2<0>(w1, a, lane);
#pragma unroll
      for (int r = 0; r < kMaxT; ++r) {
        if (r < len) {
          acc[r][0] = dp4a_u8s8(a[0], xq[r][4], acc[r][0]);
          acc[r][0] = dp4a_u8s8(a[2], xq[r][5], acc[r][0]);
          acc[r][1] = dp4a_u8s8(a[1], xq[r][4], acc[r][1]);
          acc[r][1] = dp4a_u8s8(a[3], xq[r][5], acc[r][1]);
        }
      }
      // Quad 1, Half 1 (k=96..127)
      cr.template decode_half_u2<1>(w1, a, lane);
#pragma unroll
      for (int r = 0; r < kMaxT; ++r) {
        if (r < len) {
          acc[r][0] = dp4a_u8s8(a[0], xq[r][6], acc[r][0]);
          acc[r][0] = dp4a_u8s8(a[2], xq[r][7], acc[r][0]);
          acc[r][1] = dp4a_u8s8(a[1], xq[r][6], acc[r][1]);
          acc[r][1] = dp4a_u8s8(a[3], xq[r][7], acc[r][1]);
        }
      }
      // Reduce across 4 t-lanes (xor 1, xor 2) and fold into FP32
#pragma unroll
      for (int r = 0; r < kMaxT; ++r) {
        if (r < len) {
          int s0 = acc[r][0], s1 = acc[r][1];
          s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
          s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
          if (tl == 0) {
            facc[j][r][0] = fmaf((float)s0, sc[r], facc[j][r][0]);
            facc[j][r][1] = fmaf((float)s1, sc[r], facc[j][r][1]);
          }
        }
      }
    }
    cur ^= 1;
  }
}

template <int C0, int C1, int C2, int C3, bool kByToken, int kMaxT, int kMinCtas>
__global__ void __launch_bounds__(128, kMinCtas) fitq2_dec_sw_dp4a_f32_kernel(
    const Sm86Expert* __restrict__ exps,
    const int32_t* __restrict__ grp_exp_id,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ dst_row,
    const uint32_t* __restrict__ x_raw,
    const float* __restrict__ x_scale_bm,
    const float* __restrict__ x_wsum,
    int M_in, int N, int K,
    float* __restrict__ y_f32) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int g = blockIdx.y;
  if (g >= __ldg(n_groups_dev)) return;
  const int s0 = __ldg(grp_start + g);
  const int len = __ldg(grp_start + g + 1) - s0;
  if (len <= 0) return;

  const Sm86Expert& ex = exps[__ldg(grp_exp_id + g)];
  const int code = kByToken ? ex.code_1 : ex.code_2;
  const uint4* w_hyb = kByToken ? ex.w1_hyb : ex.w2_hyb;
  const float* s_row = kByToken ? ex.srow_1 : ex.srow_2;
  const uint32_t* out_signs = kByToken ? ex.os_1 : ex.os_2;
  const float unit = kByToken ? ex.unit_1 : ex.unit_2;

  const int bn = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gl = lane >> 2, tl = lane & 3;

  int32_t src_rows[kMaxT];
#pragma unroll
  for (int r = 0; r < kMaxT; ++r) {
    src_rows[r] = (r < len) ? (kByToken ? __ldg(tok_idx + s0 + r) : (s0 + r)) : -1;
  }

  float facc[2][kMaxT][2];
#pragma unroll
  for (int j = 0; j < 2; ++j)
    for (int r = 0; r < kMaxT; ++r) { facc[j][r][0] = 0.f; facc[j][r][1] = 0.f; }

  float centre = 0.0f;
  if (code == C0) {
    dp4a_narrow_kloop<C0, kByToken, kMaxT>(w_hyb, src_rows, len, x_raw, x_scale_bm, M_in, K, bn, smem, lane, warp, tl, facc);
    centre = Spec<C0>::centre;
  } else if (C1 >= 0 && code == C1) {
    constexpr int C1s = (C1 >= 0) ? C1 : C0;
    dp4a_narrow_kloop<C1s, kByToken, kMaxT>(w_hyb, src_rows, len, x_raw, x_scale_bm, M_in, K, bn, smem, lane, warp, tl, facc);
    centre = Spec<C1s>::centre;
  } else if (C2 >= 0 && code == C2) {
    constexpr int C2s = (C2 >= 0) ? C2 : C0;
    dp4a_narrow_kloop<C2s, kByToken, kMaxT>(w_hyb, src_rows, len, x_raw, x_scale_bm, M_in, K, bn, smem, lane, warp, tl, facc);
    centre = Spec<C2s>::centre;
  } else if (C3 >= 0 && code == C3) {
    constexpr int C3s = (C3 >= 0) ? C3 : C0;
    dp4a_narrow_kloop<C3s, kByToken, kMaxT>(w_hyb, src_rows, len, x_raw, x_scale_bm, M_in, K, bn, smem, lane, warp, tl, facc);
    centre = Spec<C3s>::centre;
  } else {
    __trap();
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();

  constexpr int EP = 132;
  float* ep_y = reinterpret_cast<float*>(smem);
  const int col0 = bn * 128;
  if (tl == 0) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int lc0 = (2 * warp + j) * 16 + gl, o0 = col0 + lc0;
      const float sr0 = __fmul_rn(__ldg(s_row + o0), unit);
      const float sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
#pragma unroll
      for (int r = 0; r < kMaxT; ++r) {
        if (r < len) {
          const float cws = __fmul_rn(centre, __ldg(x_wsum + src_rows[r]));
          ep_y[r * EP + lc0]     = __fmul_rn(__fsub_rn(facc[j][r][0], cws), sr0);
          ep_y[r * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][r][1], cws), sr8);
        }
      }
    }
  }
  __syncthreads();
  for (int r = warp; r < len; r += 4) {
    const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
    float v[4] = {vf.x, vf.y, vf.z, vf.w};
    unrotate128_contig_f32(v, 128, kNorm128, lane);
    if (out_signs) {
      const int gc0 = col0 + 4 * lane;
      const uint32_t os4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu;
      if (os4 & 1u) v[0] = -v[0];
      if (os4 & 2u) v[1] = -v[1];
      if (os4 & 4u) v[2] = -v[2];
      if (os4 & 8u) v[3] = -v[3];
    }
    const int out_r = (kByToken || !dst_row) ? (s0 + r) : __ldg(dst_row + s0 + r);
    *reinterpret_cast<float4*>(y_f32 + int64_t(out_r) * N + col0 + 4 * lane) =
        make_float4(v[0], v[1], v[2], v[3]);
  }
}

// =============================================================================
// 6. Variant B: WK=2 Zero-Barrier K-Split inside InCTA-Sw4/Sw3/Sw2 FP32-Scatter
//    256 threads (2 K-halves x 4 warps), compact 4 KiB FP32 reduction -> fits <= 53 KiB SMEM!
// =============================================================================
template <int C, bool kByToken>
__device__ __forceinline__ void dec8_wk2_kloop(
    const uint4* __restrict__ w_base_hyb,
    int s0, int len,
    const int32_t* __restrict__ tok_idx,
    const uint4* __restrict__ x_quads,
    const float* __restrict__ x_scale_bm,
    int M_in, int K, int bn,
    unsigned char* smem,
    int lane, int gwarp, int wk, int warp, int g, int t, int src_r0, int src_r1,
    float (&facc)[2][4]) {
  using S = Spec<C>;
  constexpr int W = S::words, kAccBias = 0x4B400000;
  constexpr uint32_t WBUF_B = 4u * W * 16u;
  const int n_quads = K >> 6, n_blks = K >> 7;
  const int src_row_g = (g < len) ? (kByToken ? __ldg(tok_idx + s0 + g) : (s0 + g)) : -1;
  const uint4* xrow = (src_row_g >= 0) ? (x_quads + int64_t(src_row_g) * n_quads * 4 + t) : nullptr;
  const uint4* wbase_ptr = w_base_hyb + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  constexpr int W_STEP = 8 * W;

  uint64_t l2_pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));

  CodeRegs<C, false> cr(lane);
  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + gwarp * (2u * WBUF_B);
  const uint4 zero = make_uint4(0, 0, 0, 0);

  auto issue_blk = [&](int stg, int blk) {
    const uint4* wp = wbase_ptr + int64_t(2 * blk) * W_STEP;
    const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
    cp_async_tile_lane_hint<W>(dst + 0u * W * 16u, wp, lane, l2_pol);
    cp_async_tile_lane_hint<W>(dst + 1u * W * 16u, wp + W, lane, l2_pol);
    cp_async_tile_lane_hint<W>(dst + 2u * W * 16u, wp + W_STEP, lane, l2_pol);
    cp_async_tile_lane_hint<W>(dst + 3u * W * 16u, wp + W_STEP + W, lane, l2_pol);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  if (wk < n_blks) issue_blk(0, wk);
  else asm volatile("cp.async.commit_group;" ::: "memory");
  int cur = 0;

#pragma unroll 1
  for (int blk = wk; blk < n_blks; blk += 2) {
    const int nxt = blk + 2;
    if (nxt < n_blks) issue_blk(cur ^ 1, nxt);
    else asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncwarp();

    const uint4 xq0 = xrow ? xrow[4 * (2 * blk)] : zero;
    const uint4 xq1 = xrow ? xrow[4 * (2 * blk + 1)] : zero;
    const float sc0 = (src_r0 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r0) : 0.f;
    const float sc1 = (src_r1 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r1) : 0.f;
    const uint32_t cb0 = wbase + cur * WBUF_B;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int acc[4] = {kAccBias, kAccBias, kAccBias, kAccBias};
      uint32_t a[4];
      const uint32_t w0 = cb0 + j * W * 16u;
      cr.template decode_half_u2<0>(w0, a, lane);
      mma_u8s8(acc, a, xq0.x, xq0.y);
      cr.template decode_half_u2<1>(w0, a, lane);
      mma_u8s8(acc, a, xq0.z, xq0.w);
      const uint32_t w1 = cb0 + (2 + j) * W * 16u;
      cr.template decode_half_u2<0>(w1, a, lane);
      mma_u8s8(acc, a, xq1.x, xq1.y);
      cr.template decode_half_u2<1>(w1, a, lane);
      mma_u8s8(acc, a, xq1.z, xq1.w);
      facc[j][0] = fmaf(__fsub_rn(__int_as_float(acc[0]), 12582912.0f), sc0, facc[j][0]);
      facc[j][1] = fmaf(__fsub_rn(__int_as_float(acc[1]), 12582912.0f), sc1, facc[j][1]);
      facc[j][2] = fmaf(__fsub_rn(__int_as_float(acc[2]), 12582912.0f), sc0, facc[j][2]);
      facc[j][3] = fmaf(__fsub_rn(__int_as_float(acc[3]), 12582912.0f), sc1, facc[j][3]);
    }
    cur ^= 1;
  }
}

template <int C0, int C1, int C2, int C3, bool kByToken>
__global__ void __launch_bounds__(256, 2) fitq2_dec_sw_wk2_f32_kernel(
    const Sm86Expert* __restrict__ exps,
    const int32_t* __restrict__ grp_exp_id,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ dst_row,
    const uint4* __restrict__ x_quads,
    const float* __restrict__ x_scale_bm,
    const float* __restrict__ x_wsum,
    int M_in, int N, int K,
    float* __restrict__ y_f32) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int g = blockIdx.y;
  if (g >= __ldg(n_groups_dev)) return;
  const int s0 = __ldg(grp_start + g);
  const int len = __ldg(grp_start + g + 1) - s0;
  if (len <= 0) return;

  const Sm86Expert& ex = exps[__ldg(grp_exp_id + g)];
  const int code = kByToken ? ex.code_1 : ex.code_2;
  const uint4* w_hyb = kByToken ? ex.w1_hyb : ex.w2_hyb;
  const float* s_row = kByToken ? ex.srow_1 : ex.srow_2;
  const uint32_t* out_signs = kByToken ? ex.os_1 : ex.os_2;
  const float unit = kByToken ? ex.unit_1 : ex.unit_2;

  const int bn = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int gwarp = tid >> 5, wk = gwarp >> 2, warp = gwarp & 3;
  const int gl = lane >> 2, tl = lane & 3;
  const int src_r0 = (2 * tl < len)     ? (kByToken ? __ldg(tok_idx + s0 + 2 * tl)     : (s0 + 2 * tl))     : -1;
  const int src_r1 = (2 * tl + 1 < len) ? (kByToken ? __ldg(tok_idx + s0 + 2 * tl + 1) : (s0 + 2 * tl + 1)) : -1;

  float facc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float centre = 0.0f;
  if (code == C0) {
    dec8_wk2_kloop<C0, kByToken>(w_hyb, s0, len, tok_idx, x_quads, x_scale_bm, M_in, K, bn, smem, lane, gwarp, wk, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C0>::centre;
  } else if (C1 >= 0 && code == C1) {
    constexpr int C1s = (C1 >= 0) ? C1 : C0;
    dec8_wk2_kloop<C1s, kByToken>(w_hyb, s0, len, tok_idx, x_quads, x_scale_bm, M_in, K, bn, smem, lane, gwarp, wk, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C1s>::centre;
  } else if (C2 >= 0 && code == C2) {
    constexpr int C2s = (C2 >= 0) ? C2 : C0;
    dec8_wk2_kloop<C2s, kByToken>(w_hyb, s0, len, tok_idx, x_quads, x_scale_bm, M_in, K, bn, smem, lane, gwarp, wk, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C2s>::centre;
  } else if (C3 >= 0 && code == C3) {
    constexpr int C3s = (C3 >= 0) ? C3 : C0;
    dec8_wk2_kloop<C3s, kByToken>(w_hyb, s0, len, tok_idx, x_quads, x_scale_bm, M_in, K, bn, smem, lane, gwarp, wk, warp, gl, tl, src_r0, src_r1, facc);
    centre = Spec<C3s>::centre;
  } else {
    __trap();
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();

  // Reduce wk=0 and wk=1 FP32 partial accumulators via SMEM (2 * 8 * 132 * 4B = 8,448 B)
  constexpr int EP = 132;
  float* red = reinterpret_cast<float*>(smem);
  if (wk == 1) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int lc0 = (2 * warp + j) * 16 + gl;
      if (src_r0 >= 0) {
        red[(2 * tl) * EP + lc0]     = facc[j][0];
        red[(2 * tl) * EP + lc0 + 8] = facc[j][2];
      }
      if (src_r1 >= 0) {
        red[(2 * tl + 1) * EP + lc0]     = facc[j][1];
        red[(2 * tl + 1) * EP + lc0 + 8] = facc[j][3];
      }
    }
  }
  __syncthreads();
  const int col0 = bn * 128;
  if (wk == 0) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int lc0 = (2 * warp + j) * 16 + gl, o0 = col0 + lc0;
      const float sr0 = __fmul_rn(__ldg(s_row + o0), unit);
      const float sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
      if (src_r0 >= 0) {
        const float cws = __fmul_rn(centre, __ldg(x_wsum + src_r0));
        float f0 = __fadd_rn(facc[j][0], red[(2 * tl) * EP + lc0]);
        float f2 = __fadd_rn(facc[j][2], red[(2 * tl) * EP + lc0 + 8]);
        red[(2 * tl) * EP + lc0]     = __fmul_rn(__fsub_rn(f0, cws), sr0);
        red[(2 * tl) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(f2, cws), sr8);
      }
      if (src_r1 >= 0) {
        const float cws = __fmul_rn(centre, __ldg(x_wsum + src_r1));
        float f1 = __fadd_rn(facc[j][1], red[(2 * tl + 1) * EP + lc0]);
        float f3 = __fadd_rn(facc[j][3], red[(2 * tl + 1) * EP + lc0 + 8]);
        red[(2 * tl + 1) * EP + lc0]     = __fmul_rn(__fsub_rn(f1, cws), sr0);
        red[(2 * tl + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(f3, cws), sr8);
      }
    }
  }
  __syncthreads();
  for (int r = gwarp; r < len; r += 8) {
    const float4 vf = *reinterpret_cast<const float4*>(red + r * EP + 4 * lane);
    float v[4] = {vf.x, vf.y, vf.z, vf.w};
    unrotate128_contig_f32(v, 128, kNorm128, lane);
    if (out_signs) {
      const int gc0 = col0 + 4 * lane;
      const uint32_t os4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu;
      if (os4 & 1u) v[0] = -v[0];
      if (os4 & 2u) v[1] = -v[1];
      if (os4 & 4u) v[2] = -v[2];
      if (os4 & 8u) v[3] = -v[3];
    }
    const int out_r = (kByToken || !dst_row) ? (s0 + r) : __ldg(dst_row + s0 + r);
    *reinterpret_cast<float4*>(y_f32 + int64_t(out_r) * N + col0 + 4 * lane) =
        make_float4(v[0], v[1], v[2], v[3]);
  }
}

// =============================================================================
// 7. Variant D: Prefill sm_86 Ladder (Sw4/Sw3/Sw2 over p16x128, p32x128, p64x128 4w)
// =============================================================================
__global__ void __launch_bounds__(32) build_prefill_route_kernel(
    const Sm86Expert* __restrict__ exps,
    const int32_t* __restrict__ grp_exp_id,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ tok_idx,
    int rows_per_tile,
    ExpertDesc* __restrict__ desc_out,
    int* __restrict__ sorted_tok,
    int4* __restrict__ tiles_out,
    int* __restrict__ counts_out) {
  if (threadIdx.x != 0) return;
  const int ng = __ldg(n_groups_dev);
  int nt = 0;
  for (int g = 0; g < ng; ++g) {
    const int st = grp_start[g], en = grp_start[g + 1], len = en - st;
    const Sm86Expert& ex = exps[grp_exp_id[g]];
    ExpertDesc E{};
    E.w_gu = ex.w1_hyb; E.srow_gu = ex.srow_1; E.os_gu = ex.os_1; E.unit_gu = ex.unit_1;
    E.rot_out_gu = 128; E.norm_out_gu = kNorm128; E.code_gu = ex.code_1;
    E.w_down = ex.w2_hyb; E.srow_down = ex.srow_2; E.os_down = ex.os_2; E.unit_down = ex.unit_2;
    E.rot_out_down = 128; E.norm_out_down = kNorm128; E.code_down = ex.code_2;
    desc_out[g] = E;
    for (int p = st; p < en; ++p) sorted_tok[p] = tok_idx[p];
    const int tc = (len + rows_per_tile - 1) / rows_per_tile;
    for (int k = 0; k < tc; ++k) {
      const int off = k * rows_per_tile;
      tiles_out[nt++] = make_int4(g, st + off, min(rows_per_tile, len - off), tc);
    }
  }
  counts_out[0] = nt;
}

template <int C0, int C1, int C2, int C3, bool kByToken, int kMinCtas>
__global__ void __launch_bounds__(128, kMinCtas) fitq2_pref_tok16_sw_kernel(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_offset, int tile_count_idx,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int local_tile = blockIdx.y;
  if (local_tile >= R.counts[tile_count_idx]) return;
  const int tile_idx = tile_offset + local_tile;
  const int4 T0 = R.tiles[tile_idx];
  __shared__ int src_rows[16];
  __shared__ float row_cws[16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t_lane = lane & 3, g_lane = lane >> 2;
  if (tid < 16) src_rows[tid] = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
  __syncthreads();
  const int code = kByToken ? experts[T0.x].code_gu : experts[T0.x].code_down;
  float facc[2][2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 2; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;
  float centre = 0.0f;
  if (code == C0) {
    pref_tok16_kloop<C0, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C0>::centre;
  } else if (C1 >= 0 && code == C1) {
    constexpr int C1s = (C1 >= 0) ? C1 : C0;
    pref_tok16_kloop<C1s, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C1s>::centre;
  } else if (C2 >= 0 && code == C2) {
    constexpr int C2s = (C2 >= 0) ? C2 : C0;
    pref_tok16_kloop<C2s, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C2s>::centre;
  } else if (C3 >= 0 && code == C3) {
    constexpr int C3s = (C3 >= 0) ? C3 : C0;
    pref_tok16_kloop<C3s, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C3s>::centre;
  } else {
    __trap();
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  pref_tok16_epilogue<kByToken, false>(facc, experts, T, src_rows, row_cws, centre, x_wsum, N, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, g_lane, y_bf16);
}

template <int C0, int C1, int C2, int C3, bool kByToken, int kMinCtas>
__global__ void __launch_bounds__(128, kMinCtas) fitq2_pref_p32_sw_kernel(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_offset, int tile_count_idx,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int local_tile = blockIdx.y;
  if (local_tile >= R.counts[tile_count_idx]) return;
  const int tile_idx = tile_offset + local_tile;
  const int4 T0 = R.tiles[tile_idx];
  __shared__ int src_rows[32];
  __shared__ float row_cws[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t_lane = lane & 3, g_lane = lane >> 2;
  if (tid < 32) src_rows[tid] = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
  __syncthreads();
  const int code = kByToken ? experts[T0.x].code_gu : experts[T0.x].code_down;
  float facc[2][4][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 4; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;
  float centre = 0.0f;
  if (code == C0) {
    pref_p32x128_kloop<C0, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C0>::centre;
  } else if (C1 >= 0 && code == C1) {
    constexpr int C1s = (C1 >= 0) ? C1 : C0;
    pref_p32x128_kloop<C1s, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C1s>::centre;
  } else if (C2 >= 0 && code == C2) {
    constexpr int C2s = (C2 >= 0) ? C2 : C0;
    pref_p32x128_kloop<C2s, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C2s>::centre;
  } else if (C3 >= 0 && code == C3) {
    constexpr int C3s = (C3 >= 0) ? C3 : C0;
    pref_p32x128_kloop<C3s, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C3s>::centre;
  } else {
    __trap();
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  pref_p32x128_epilogue<kByToken>(facc, experts, T, src_rows, row_cws, centre, x_wsum, N, blockIdx.x, smem_raw, tid, lane, warp, t_lane, g_lane, y_bf16);
}

template <int C0, int C1, int C2, int C3, bool kByToken, bool kJOut, int kMinCtas>
__global__ void __launch_bounds__(128, kMinCtas) fitq2_pref_p64_4w_sw_kernel(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_offset, int tile_count_idx,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int local_tile = blockIdx.y;
  if (local_tile >= R.counts[tile_count_idx]) return;
  const int tile_idx = tile_offset + local_tile;
  const int4 T0 = R.tiles[tile_idx];
  __shared__ int src_rows[64];
  __shared__ float row_cws[64];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t_lane = lane & 3, g_lane = lane >> 2, bn = blockIdx.x;
  if (tid < 64) src_rows[tid] = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
  __syncthreads();
  const int code = kByToken ? experts[T0.x].code_gu : experts[T0.x].code_down;
  float facc[2][8][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 8; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;
  float centre = 0.0f;
  if (code == C0) {
    p64_4w_kloop<C0, kByToken, kJOut>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, bn, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C0>::centre;
  } else if (C1 >= 0 && code == C1) {
    constexpr int C1s = (C1 >= 0) ? C1 : C0;
    p64_4w_kloop<C1s, kByToken, kJOut>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, bn, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C1s>::centre;
  } else if (C2 >= 0 && code == C2) {
    constexpr int C2s = (C2 >= 0) ? C2 : C0;
    p64_4w_kloop<C2s, kByToken, kJOut>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, bn, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C2s>::centre;
  } else if (C3 >= 0 && code == C3) {
    constexpr int C3s = (C3 >= 0) ? C3 : C0;
    p64_4w_kloop<C3s, kByToken, kJOut>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, bn, smem_raw, tid, lane, warp, t_lane, facc);
    centre = Spec<C3s>::centre;
  } else {
    __trap();
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  if (tid < 64) {
    const int sr = src_rows[tid];
    row_cws[tid] = (sr >= 0) ? __fmul_rn(centre, __ldg(x_wsum + sr)) : 0.0f;
  }
  __syncthreads();
  const ExpertDesc& E = experts[T.x];
  p64_4w_epilogue_q8(facc, reinterpret_cast<float*>(smem_raw), row_cws, T.y, T.z, bn * 128, N,
                     kByToken ? E.srow_gu : E.srow_down, kByToken ? E.os_gu : E.os_down,
                     kByToken ? E.unit_gu : E.unit_down, 128, kNorm128, warp, lane, t_lane, g_lane, y_bf16);
}

// =============================================================================
// 8. SMEM Size Helpers (checked <= 101,376 B on sm_86!)
// =============================================================================
constexpr int max_w(int c0, int c1, int c2, int c3) {
  auto wc = [](int c) -> int {
    switch (c) {
      case FQ2P5: return Spec<FQ2P5>::words;
      case FQ3:   return Spec<FQ3>::words;
      case FQ3P5: return Spec<FQ3P5>::words;
      case FQ4:   return Spec<FQ4>::words;
      case FQ4P5: return Spec<FQ4P5>::words;
      case FQ5:   return Spec<FQ5>::words;
      case FQ5P5: return Spec<FQ5P5>::words;
      case FQ6:   return Spec<FQ6>::words;
      default:    return 0;
    }
  };
  int m = wc(c0);
  if (wc(c1) > m) m = wc(c1);
  if (wc(c2) > m) m = wc(c2);
  if (wc(c3) > m) m = wc(c3);
  return m;
}

static inline size_t smem_sw_u2s2(int c0, int c1, int c2, int c3) {
  int w = max_w(c0, c1, c2, c3);
  return std::max(size_t(4u * 2u * 4u * w * 16u), size_t(8u * 132u * 4u));
}
static inline size_t smem_sw_cp42_s3(int c0, int c1, int c2, int c3) {
  int w = max_w(c0, c1, c2, c3);
  return std::max(size_t(4u * 3u * 4u * w * 16u), size_t(8u * 132u * 4u));
}
static inline size_t smem_sw_wk2(int c0, int c1, int c2, int c3) {
  int w = max_w(c0, c1, c2, c3);
  return std::max(size_t(8u * 2u * 4u * w * 16u), size_t(8u * 132u * 4u));
}
static inline size_t smem_pref_tok16_sw(int c0, int c1, int c2, int c3) {
  int w = max_w(c0, c1, c2, c3);
  return std::max(size_t(2u) * (2u * 16u * 64u + 2u * 8u * w * 16u + 16u * 4u), size_t(16u * 132u * 4u));
}
static inline size_t smem_pref_p32_sw(int c0, int c1, int c2, int c3) {
  int w = max_w(c0, c1, c2, c3);
  return std::max(size_t(2u) * (2u * 32u * 64u + 2u * 8u * w * 16u + 32u * 4u), size_t(32u * 132u * 4u));
}
static inline size_t smem_pref_p64_4w_sw(int c0, int c1, int c2, int c3) {
  int w = max_w(c0, c1, c2, c3);
  return std::max(size_t(2u) * (2u * 64u * 64u + 2u * 8u * w * 16u + 64u * 4u), size_t(32u * 132u * 4u));
}

}  // namespace fitq2_sm86
