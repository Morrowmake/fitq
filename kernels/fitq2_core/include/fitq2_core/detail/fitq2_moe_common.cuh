// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 sm_80 Shared MoE Kernel Library (Component 1 + Component 2 All-V=4 Codes)
//
// Supports ALL 11 V=4 codes:
//   FQ1P75, FQ2, FQ2P5, FQ3, FQ3P5, FQ4, FQ4P5, FQ5, FQ5P5, FQ6, PLAIN8
// including f_bits=3 (FQ5), f_bits=4 (FQ5P5, FQ6), mode=3 Q4 (FQ6), W>32 cp.async (FQ4P5..PLAIN8).
// Zero-overhead W<=32 fast path alongside W>32 cp.async support for FQ4P5..PLAIN8.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

#include "fitq2_codec.cuh"
#include "fitq2_epilogue.cuh"

#ifndef CUDA_CHECK
#define CUDA_CHECK(call)                                                                       \
  do {                                                                                         \
    cudaError_t _e = (call);                                                                   \
    if (_e != cudaSuccess) {                                                                   \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));   \
      std::exit(1);                                                                            \
    }                                                                                          \
  } while (0)
#endif

namespace fitq2_moe {

using namespace fitq2;

constexpr int kRouteG = 16;

__device__ __forceinline__ void st_shared_f32(uint32_t addr, float v) {
  asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float2 ld_shared_f2(uint32_t addr) {
  float2 r;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "r"(addr));
  return r;
}
__device__ __forceinline__ uint2 ld_shared_u2(uint32_t addr) {
  uint2 r;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(addr));
  return r;
}

__device__ __forceinline__ void cp_async4_ca(uint32_t dst_smem, const void* src_glob, bool valid) {
  const int src_size = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(dst_smem), "l"(src_glob), "r"(src_size) : "memory");
}

template <int W>
__device__ __forceinline__ void cp_async_tile_lane(uint32_t dst_lane, const uint4* src_lane, int lane) {
  if constexpr (W <= 32) {
    if (lane < W) cp_async16(dst_lane, src_lane);
  } else {
    cp_async16(dst_lane, src_lane);
    if (lane < W - 32) cp_async16(dst_lane + 512u, src_lane + 32);
  }
}

template <int W>
__device__ __forceinline__ void cp_async_tile_lane_hint(uint32_t dst_lane, const uint4* src_lane, int lane, uint64_t pol) {
  auto cp = [&](uint32_t d, const void* s) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(d), "l"(s), "l"(pol) : "memory");
  };
  if constexpr (W <= 32) {
    if (lane < W) cp(dst_lane, src_lane);
  } else {
    cp(dst_lane, src_lane);
    if (lane < W - 32) cp(dst_lane + 512u, src_lane + 32);
  }
}

__device__ __forceinline__ void wht_stage_upto(float (&v)[4], int rot, int lane) {
  auto bfly2 = [](float& x, float& y) {
    const float sum = __fadd_rn(x, y);
    const float diff = __fsub_rn(x, y);
    x = sum;
    y = diff;
  };
  if (rot >= 2) {
    bfly2(v[0], v[1]);
    bfly2(v[2], v[3]);
  }
  if (rot >= 4) {
    bfly2(v[0], v[2]);
    bfly2(v[1], v[3]);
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

__device__ __forceinline__ void unrotate128_contig_f32(float (&v)[4], int rot, float norm, int lane) {
  if (rot <= 1) return;
  wht_stage_upto(v, rot, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], norm);
}

// Quarter-warp fwht16x8 unrotation (8 lanes/row x 16 floats/lane).
// Handles rot_out <= 1, {2, 4, 8}, and {16, 32, 64, 128} cleanly in 4w_lb3_jout.
__device__ __forceinline__ void unrotate128_q8_f32(float (&v)[16], int rot_out, float norm_out, int lane) {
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
    for (int i = 0; i < 16; i += 4) { bfly(v[i], v[i + 2]); bfly(v[i + 1], v[i + 3]); }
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
      for (int k = 0; k < 16; ++k) { const float o = __shfl_xor_sync(qmask, v[k], 1); v[k] = __fmaf_rn(v[k], s1, o); }
      if (rot_out >= 64) {
        const float s2 = (s8 & 2) ? -1.f : 1.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) { const float o = __shfl_xor_sync(qmask, v[k], 2); v[k] = __fmaf_rn(v[k], s2, o); }
      }
      if (rot_out >= 128) {
        const float s4 = (s8 & 4) ? -1.f : 1.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) { const float o = __shfl_xor_sync(qmask, v[k], 4); v[k] = __fmaf_rn(v[k], s4, o); }
      }
    }
  } else {
    if (rot_out >= 2) {
#pragma unroll
      for (int i = 0; i < 16; i += 2) bfly(v[i], v[i + 1]);
    }
    if (rot_out >= 4) {
#pragma unroll
      for (int i = 0; i < 16; i += 4) { bfly(v[i], v[i + 2]); bfly(v[i + 1], v[i + 3]); }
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

template <bool kQuadOut>
__device__ __forceinline__ float quant_b128_write(
    const float (&v)[4], int blk, int row, int M_rows, int lane,
    uint32_t* __restrict__ out32, float* __restrict__ scale_bm) {
  float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  // IEEE NaN-safe sm_80 hardware REDUX.SYNC.MAX.U32 on non-negative finite floats (0-bit identical!)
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
  const uint32_t pk = uint32_t(qf(v[0]) & 0xFF) | (uint32_t(qf(v[1]) & 0xFF) << 8) |
                      (uint32_t(qf(v[2]) & 0xFF) << 16) | (uint32_t(qf(v[3]) & 0xFF) << 24);
  if constexpr (kQuadOut) {
    const int sub = lane >> 4, k4 = lane & 15;
    out32[((2 * blk + sub) << 4) + (k4 & 3) * 4 + (k4 >> 2)] = pk;
  } else {
    out32[(blk << 5) + lane] = pk;
  }
  const int s = __reduce_add_sync(0xffffffffu, __dp4a(0x01010101, int(pk), 0));
  if (lane == 0) scale_bm[int64_t(blk) * M_rows + row] = scale;
  return __fmul_rn(float(s), scale);
}

struct ExpertDesc {
  const uint4* w_gu;
  const float* srow_gu;
  const uint32_t* os_gu;
  const uint4* w_down;
  const float* srow_down;
  const uint32_t* os_down;
  const uint32_t* is_down;
  float unit_gu, unit_down;
  float norm_in_down, norm_out_gu, norm_out_down;
  int rot_out_gu, rot_in_down, rot_out_down;
  int code_gu, code_down;
};

struct RouteBuf {
  int* sorted;
  int* place;
  int4* tiles;
  int* counts;
  int* hist;
};

// -----------------------------------------------------------------------------
// Stage 1: moe_route_v3 (single-code flat tiles)
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(512) moe_route_1cta_kernel(
    const int* __restrict__ topk_ids, int n_pairs, int lo_expert, int E_local, int rows_per_tile, RouteBuf R) {
  __shared__ int cnt[512];
  __shared__ int off[512];
  __shared__ int w_sum[16];
  __shared__ int w_tile[16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < n_pairs; i += 512) {
    const int e = topk_ids[i] - lo_expert;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E_local)) atomicAdd(&cnt[e], 1);
    else R.place[i] = -1;
  }
  __syncthreads();
  const int c = (tid < E_local) ? cnt[tid] : 0;
  const int tc = (c > 0) ? ((c + rows_per_tile - 1) / rows_per_tile) : 0;
  int pc = c, pt = tc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int nc = __shfl_up_sync(0xffffffffu, pc, d); if (lane >= d) pc += nc;
    int nt = __shfl_up_sync(0xffffffffu, pt, d); if (lane >= d) pt += nt;
  }
  if (lane == 31) { w_sum[warp] = pc; w_tile[warp] = pt; }
  __syncthreads();
  if (warp == 0 && lane < 16) {
    int wc = w_sum[lane], wt = w_tile[lane];
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      int nc = __shfl_up_sync(0xffffu, wc, d); if (lane >= d) wc += nc;
      int nt = __shfl_up_sync(0xffffu, wt, d); if (lane >= d) wt += nt;
    }
    w_sum[lane] = wc; w_tile[lane] = wt;
  }
  __syncthreads();
  const int ex_c = pc - c + (warp > 0 ? w_sum[warp - 1] : 0);
  const int ex_t = pt - tc + (warp > 0 ? w_tile[warp - 1] : 0);
  if (tid < E_local) {
    off[tid] = ex_c;
    for (int k = 0; k < tc; ++k) {
      const int start = k * rows_per_tile;
      R.tiles[ex_t + k] = make_int4(tid, ex_c + start, min(rows_per_tile, c - start), tc);
    }
  }
  if (tid == 511) { R.counts[0] = w_tile[15]; R.counts[1] = w_sum[15]; }
  __syncthreads();
  for (int i = tid; i < n_pairs; i += 512) {
    const int e = topk_ids[i] - lo_expert;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E_local)) {
      const int pos = atomicAdd(&off[e], 1);
      R.sorted[pos] = i; R.place[i] = pos;
    }
  }
}

static __global__ void __launch_bounds__(256) moe_route_hist_kernel(
    const int* __restrict__ topk_ids, int n_pairs, int lo_expert, int E_local, int* __restrict__ hist) {
  __shared__ int sh[512];
  const int tid = threadIdx.x, g = blockIdx.x;
  sh[tid] = 0; sh[tid + 256] = 0;
  __syncthreads();
  const int p0 = (n_pairs * g) / kRouteG, p1 = (n_pairs * (g + 1)) / kRouteG;
  for (int i = p0 + tid; i < p1; i += 256) {
    const int e = topk_ids[i] - lo_expert;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E_local)) atomicAdd(&sh[e], 1);
  }
  __syncthreads();
  if (tid < E_local) hist[g * 512 + tid] = sh[tid];
  if (tid + 256 < E_local) hist[g * 512 + tid + 256] = sh[tid + 256];
}

static __global__ void __launch_bounds__(512) moe_route_scan_kernel(int E_local, int rows_per_tile, RouteBuf R) {
  __shared__ int w_sum[16];
  __shared__ int w_tile[16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int total = 0, part[kRouteG];
  if (tid < E_local) {
#pragma unroll
    for (int g = 0; g < kRouteG; ++g) { part[g] = total; total += R.hist[g * 512 + tid]; }
  }
  const int tc = (total > 0) ? ((total + rows_per_tile - 1) / rows_per_tile) : 0;
  int pc = total, pt = tc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int nc = __shfl_up_sync(0xffffffffu, pc, d); if (lane >= d) pc += nc;
    int nt = __shfl_up_sync(0xffffffffu, pt, d); if (lane >= d) pt += nt;
  }
  if (lane == 31) { w_sum[warp] = pc; w_tile[warp] = pt; }
  __syncthreads();
  if (warp == 0 && lane < 16) {
    int wc = w_sum[lane], wt = w_tile[lane];
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      int nc = __shfl_up_sync(0xffffu, wc, d); if (lane >= d) wc += nc;
      int nt = __shfl_up_sync(0xffffu, wt, d); if (lane >= d) wt += nt;
    }
    w_sum[lane] = wc; w_tile[lane] = wt;
  }
  __syncthreads();
  const int ex_c = pc - total + (warp > 0 ? w_sum[warp - 1] : 0);
  const int ex_t = pt - tc + (warp > 0 ? w_tile[warp - 1] : 0);
  if (tid < E_local) {
#pragma unroll
    for (int g = 0; g < kRouteG; ++g) R.hist[g * 512 + tid] = ex_c + part[g];
    for (int k = 0; k < tc; ++k) {
      const int start = k * rows_per_tile;
      R.tiles[ex_t + k] = make_int4(tid, ex_c + start, min(rows_per_tile, total - start), tc);
    }
  }
  if (tid == 511) { R.counts[0] = w_tile[15]; R.counts[1] = w_sum[15]; }
}

static __global__ void __launch_bounds__(256) moe_route_scatter_kernel(
    const int* __restrict__ topk_ids, int n_pairs, int lo_expert, int E_local, RouteBuf R) {
  __shared__ int off[512];
  const int tid = threadIdx.x, g = blockIdx.x;
  if (tid < E_local) off[tid] = R.hist[g * 512 + tid];
  if (tid + 256 < E_local) off[tid + 256] = R.hist[g * 512 + tid + 256];
  __syncthreads();
  const int p0 = (n_pairs * g) / kRouteG, p1 = (n_pairs * (g + 1)) / kRouteG;
  for (int i = p0 + tid; i < p1; i += 256) {
    const int e = topk_ids[i] - lo_expert;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E_local)) {
      const int pos = atomicAdd(&off[e], 1);
      R.sorted[pos] = i; R.place[i] = pos;
    } else R.place[i] = -1;
  }
}

static inline void launch_route_v3(const int* d_ids, int n_pairs, int lo_expert, int E_local, int rows_per_tile,
                                   RouteBuf R, cudaStream_t stream) {
  if (n_pairs <= 2048) {
    moe_route_1cta_kernel<<<1, 512, 0, stream>>>(d_ids, n_pairs, lo_expert, E_local, rows_per_tile, R);
  } else {
    moe_route_hist_kernel<<<kRouteG, 256, 0, stream>>>(d_ids, n_pairs, lo_expert, E_local, R.hist);
    moe_route_scan_kernel<<<1, 512, 0, stream>>>(E_local, rows_per_tile, R);
    moe_route_scatter_kernel<<<kRouteG, 256, 0, stream>>>(d_ids, n_pairs, lo_expert, E_local, R);
  }
}

// -----------------------------------------------------------------------------
// Stage 2: Zero-SMEM WHT-256 convert_a8_v4
// -----------------------------------------------------------------------------
template <bool kQuadOut, bool kWarpMode>
__global__ void __launch_bounds__(kWarpMode ? 64 : 256) convert_a8_v4_kernel(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int K, int rot_in, float norm_in,
    int8_t* __restrict__ a_out, float* __restrict__ scale_bm, float* __restrict__ wsum_out, int M_rows) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_blks = K >> 7;
  if constexpr (kWarpMode) {
    const int row = blockIdx.x * 2 + warp;
    if (row >= M_rows) return;
    const uint2* row_u2 = reinterpret_cast<const uint2*>(x + int64_t(row) * K);
    uint32_t* out32 = reinterpret_cast<uint32_t*>(a_out + int64_t(row) * K);
    float ws = 0.f;
    if (rot_in == 256) {
      for (int blk = 0; blk < n_blks; blk += 2) {
        auto ld4 = [&](int b, float (&v)[4]) {
          const int base = b << 7, c0 = base + 4 * lane;
          const uint2 u = row_u2[(base >> 2) + lane];
          const uint32_t sgn = sign_in ? (__ldg(sign_in + (c0 >> 5)) >> (c0 & 31)) : 0u;
          v[0] = __uint_as_float(u.x << 16)         * ((sgn & 1u) ? -norm_in : norm_in);
          v[1] = __uint_as_float(u.x & 0xffff0000u) * ((sgn & 2u) ? -norm_in : norm_in);
          v[2] = __uint_as_float(u.y << 16)         * ((sgn & 4u) ? -norm_in : norm_in);
          v[3] = __uint_as_float(u.y & 0xffff0000u) * ((sgn & 8u) ? -norm_in : norm_in);
          wht_stage_upto(v, 128, lane);
        };
        float v0[4], v1[4]; ld4(blk, v0); ld4(blk + 1, v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) { float a = v0[i], b = v1[i]; v0[i] = a + b; v1[i] = a - b; }
        ws = __fadd_rn(ws, quant_b128_write<kQuadOut>(v0, blk,     row, M_rows, lane, out32, scale_bm));
        ws = __fadd_rn(ws, quant_b128_write<kQuadOut>(v1, blk + 1, row, M_rows, lane, out32, scale_bm));
      }
    } else {
      for (int blk = 0; blk < n_blks; ++blk) {
        const int base = blk << 7, c0 = base + 4 * lane;
        const uint2 u = row_u2[(base >> 2) + lane];
        const uint32_t sgn = (rot_in > 1 && sign_in) ? (__ldg(sign_in + (c0 >> 5)) >> (c0 & 31)) : 0u;
        float v[4];
        v[0] = __uint_as_float(u.x << 16)         * ((sgn & 1u) ? -norm_in : norm_in);
        v[1] = __uint_as_float(u.x & 0xffff0000u) * ((sgn & 2u) ? -norm_in : norm_in);
        v[2] = __uint_as_float(u.y << 16)         * ((sgn & 4u) ? -norm_in : norm_in);
        v[3] = __uint_as_float(u.y & 0xffff0000u) * ((sgn & 8u) ? -norm_in : norm_in);
        wht_stage_upto(v, rot_in, lane);
        ws = __fadd_rn(ws, quant_b128_write<kQuadOut>(v, blk, row, M_rows, lane, out32, scale_bm));
      }
    }
    if (lane == 0) wsum_out[row] = ws;
  } else {
    const int row = blockIdx.x;
    if (row >= M_rows) return;
    __shared__ float blk_ws[64];
    const uint2* row_u2 = reinterpret_cast<const uint2*>(x + int64_t(row) * K);
    uint32_t* out32 = reinterpret_cast<uint32_t*>(a_out + int64_t(row) * K);
    if (rot_in == 256) {
      for (int blk = 2 * warp; blk < n_blks; blk += 16) {
        auto ld4 = [&](int b, float (&v)[4]) {
          const int base = b << 7, c0 = base + 4 * lane;
          const uint2 u = row_u2[(base >> 2) + lane];
          const uint32_t sgn = sign_in ? (__ldg(sign_in + (c0 >> 5)) >> (c0 & 31)) : 0u;
          v[0] = __uint_as_float(u.x << 16)         * ((sgn & 1u) ? -norm_in : norm_in);
          v[1] = __uint_as_float(u.x & 0xffff0000u) * ((sgn & 2u) ? -norm_in : norm_in);
          v[2] = __uint_as_float(u.y << 16)         * ((sgn & 4u) ? -norm_in : norm_in);
          v[3] = __uint_as_float(u.y & 0xffff0000u) * ((sgn & 8u) ? -norm_in : norm_in);
          wht_stage_upto(v, 128, lane);
        };
        float v0[4], v1[4]; ld4(blk, v0); ld4(blk + 1, v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) { float a = v0[i], b = v1[i]; v0[i] = a + b; v1[i] = a - b; }
        float ws0 = quant_b128_write<kQuadOut>(v0, blk,     row, M_rows, lane, out32, scale_bm);
        float ws1 = quant_b128_write<kQuadOut>(v1, blk + 1, row, M_rows, lane, out32, scale_bm);
        if (lane == 0) { blk_ws[blk] = ws0; blk_ws[blk + 1] = ws1; }
      }
    } else {
      for (int blk = warp; blk < n_blks; blk += 8) {
        const int base = blk << 7, c0 = base + 4 * lane;
        const uint2 u = row_u2[(base >> 2) + lane];
        const uint32_t sgn = (rot_in > 1 && sign_in) ? (__ldg(sign_in + (c0 >> 5)) >> (c0 & 31)) : 0u;
        float v[4];
        v[0] = __uint_as_float(u.x << 16)         * ((sgn & 1u) ? -norm_in : norm_in);
        v[1] = __uint_as_float(u.x & 0xffff0000u) * ((sgn & 2u) ? -norm_in : norm_in);
        v[2] = __uint_as_float(u.y << 16)         * ((sgn & 4u) ? -norm_in : norm_in);
        v[3] = __uint_as_float(u.y & 0xffff0000u) * ((sgn & 8u) ? -norm_in : norm_in);
        wht_stage_upto(v, rot_in, lane);
        float ws0 = quant_b128_write<kQuadOut>(v, blk, row, M_rows, lane, out32, scale_bm);
        if (lane == 0) blk_ws[blk] = ws0;
      }
    }
    __syncthreads();
    if (tid == 0) {
      float ws = 0.f;
      for (int blk = 0; blk < n_blks; ++blk) ws = __fadd_rn(ws, blk_ws[blk]);
      wsum_out[row] = ws;
    }
  }
}

// -----------------------------------------------------------------------------
// Generic All-V=4 Step State + Tile Decoder (FQ1P75..FQ6 + PLAIN8)
// kKeepTurn=true precomputes hi2/lo2 for dec8; kKeepTurn=false omits hi2/lo2 (and avoids pinning
// FQ5's 4 extra f1/fs1/m0/m1 regs) so pref_k128 stays spill-free at 128 regs!
template <int C, bool kKeepTurn> struct CodeRegs {
  using S = Spec<C>;
  static constexpr bool kPlain = (C == PLAIN8);
  static constexpr bool kFastTurn = (!kPlain && S::wc == 16 && S::ks_c == 8);
  static constexpr uint32_t HALF_F = 16u * (S::wf / 2);

  using StepT = std::conditional_t<kPlain, StepV4<FQ4>, StepV4<C>>;
  StepT st;
  uint32_t hi, lo, f0;
  uint32_t hi2, lo2;

  __device__ __forceinline__ explicit CodeRegs(int lane) : st(lane) {
    if constexpr (!kPlain) {
      hi = 16u * st.hi; lo = 16u * st.lo;
      f0 = 16u * st.f0;
      if constexpr (kKeepTurn) {
        keep(hi); keep(lo); keep(st.k0); keep(st.shift);
        auto turn = [](int x) { return x + S::ks_c < S::wc ? x + S::ks_c : x + S::ks_c - S::wc; };
        hi2 = 16u * turn(st.hi); lo2 = 16u * turn(st.lo);
        keep(hi2); keep(lo2);
        if constexpr (S::mode >= 2) keep(st.k1);
        if constexpr (S::f_bits > 0) { keep(f0); keep(st.fs0); }
        if constexpr (S::f_bits == 3) { keep(st.f1); keep(st.fs1); keep(st.m0); keep(st.m1); }
      } else {
        hi2 = 0u; lo2 = 0u;
      }
    } else {
      hi = 16u * lane; lo = 16u * (lane + 32); f0 = hi2 = lo2 = 0u;
    }
  }

  __device__ __forceinline__ void decode_quad(uint32_t cb, uint32_t (&a0)[4], uint32_t (&a1)[4], int lane) const {
    if constexpr (kPlain) {
      const uint4 w0 = ld_shared_u4(cb + hi);
      const uint4 w1 = ld_shared_u4(cb + lo);
      a0[0] = w0.x; a0[1] = w1.x; a0[2] = w0.y; a0[3] = w1.y;
      a1[0] = w0.z; a1[1] = w1.z; a1[2] = w0.w; a1[3] = w1.w;
    } else if constexpr (kKeepTurn) {
      // Decode8 path (86-111 regs, 0/0 spills): issue all SMEM loads together for max latency hiding.
      const uint4 a = ld_shared_u4(cb + hi), b = ld_shared_u4(cb + lo);
      const uint4 c = ld_shared_u4(cb + hi2), d = ld_shared_u4(cb + lo2);
      uint4 e{}, g4{}, e1{}, g4_1{};
      if constexpr (S::f_bits > 0) { e = ld_shared_u4(cb + f0); g4 = ld_shared_u4(cb + f0 + HALF_F); }
      if constexpr (S::f_bits == 3) {
        const uint32_t f1_off = 16u * st.f1;
        e1 = ld_shared_u4(cb + f1_off); g4_1 = ld_shared_u4(cb + f1_off + HALF_F);
      }
      a0[0] = st.decode(a.x, b.x, e.x, e1.x); a0[1] = st.decode(c.x, d.x, g4.x, g4_1.x);
      a0[2] = st.decode(a.y, b.y, e.y, e1.y); a0[3] = st.decode(c.y, d.y, g4.y, g4_1.y);
      a1[0] = st.decode(a.z, b.z, e.z, e1.z); a1[1] = st.decode(c.z, d.z, g4.z, g4_1.z);
      a1[2] = st.decode(a.w, b.w, e.w, e1.w); a1[3] = st.decode(c.w, d.w, g4.w, g4_1.w);
    } else {
      // Prefill path (tight 128-reg budget): split Half-0 (a,b,e,e1) and Half-1 (c,d,g4,g4_1)
      // to halve active SMEM-load registers (32->16 on FQ5, 24->12 on FQ3..FQ6) for zero spills.
      auto dec_one = [&](uint32_t whi, uint32_t wlo, uint32_t wf0, uint32_t wf1) -> uint32_t {
        if constexpr (S::f_bits == 3) {
          const int s3 = lane & 7;
          const uint32_t m0 = (s3 < 6) ? 0x07070707u : (s3 == 6 ? 0x03030303u : 0x01010101u);
          const uint32_t m1 = (s3 < 6) ? 0u : (s3 == 6 ? 0x04040404u : 0x06060606u);
          const int fs1 = (s3 < 6) ? 0 : (s3 == 6 ? 4 : 5);
          const uint32_t x = __funnelshift_l(wlo, whi, st.shift);
          const uint32_t A = x * st.k0;
          const uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + ((x * st.k1) & 0x0F0F0F0Fu);
          const uint32_t f = ((wf0 >> st.fs0) & m0) | ((wf1 >> fs1) & m1);
          return (c << 2) + f * 7u;
        } else {
          return st.decode(whi, wlo, wf0, wf1);
        }
      };
      {
        const uint4 a = ld_shared_u4(cb + hi), b = ld_shared_u4(cb + lo);
        uint4 e{}, e1{};
        if constexpr (S::f_bits > 0) e = ld_shared_u4(cb + f0);
        if constexpr (S::f_bits == 3) {
          const uint32_t f1_off = f0 + (((lane & 7) >= 6) ? 16u : 0u);
          e1 = ld_shared_u4(cb + f1_off);
        }
        a0[0] = dec_one(a.x, b.x, e.x, e1.x);
        a0[2] = dec_one(a.y, b.y, e.y, e1.y);
        a1[0] = dec_one(a.z, b.z, e.z, e1.z);
        a1[2] = dec_one(a.w, b.w, e.w, e1.w);
      }
      {
        const uint32_t h2 = kFastTurn ? (hi ^ 128u)
            : ((hi + 16u * S::ks_c < 16u * S::wc) ? (hi + 16u * S::ks_c) : (hi + 16u * S::ks_c - 16u * S::wc));
        const uint32_t l2 = kFastTurn ? (lo ^ 128u)
            : ((lo + 16u * S::ks_c < 16u * S::wc) ? (lo + 16u * S::ks_c) : (lo + 16u * S::ks_c - 16u * S::wc));
        const uint4 c = ld_shared_u4(cb + h2), d = ld_shared_u4(cb + l2);
        uint4 g4{}, g4_1{};
        if constexpr (S::f_bits > 0) g4 = ld_shared_u4(cb + f0 + HALF_F);
        if constexpr (S::f_bits == 3) {
          const uint32_t f1_off = f0 + (((lane & 7) >= 6) ? 16u : 0u);
          g4_1 = ld_shared_u4(cb + f1_off + HALF_F);
        }
        a0[1] = dec_one(c.x, d.x, g4.x, g4_1.x);
        a0[3] = dec_one(c.y, d.y, g4.y, g4_1.y);
        a1[1] = dec_one(c.z, d.z, g4.z, g4_1.z);
        a1[3] = dec_one(c.w, d.w, g4.w, g4_1.w);
      }
    }
  }

  // Prefill half-quad decoder: kHalf=0 decodes a0[0..3] (u2 at +0), kHalf=1 decodes a1[0..3] (u2 at +8).
  // Halves BOTH active decoded-A regs (a0 and a1 never coexist) AND active SMEM-load regs (u2 vs u4).
  template <int kHalf, bool kFq5Shfl = true>
  __device__ __forceinline__ void decode_half_u2(uint32_t cb, uint32_t (&a)[4], int lane) const {
    constexpr uint32_t HOFF = kHalf ? 8u : 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    constexpr bool kUseFq5Shfl = false;
#else
    constexpr bool kUseFq5Shfl = kFq5Shfl;
#endif
    if constexpr (kPlain) {
      const uint2 w0 = ld_shared_u2(cb + hi + HOFF);
      const uint2 w1 = ld_shared_u2(cb + lo + HOFF);
      a[0] = w0.x; a[1] = w1.x; a[2] = w0.y; a[3] = w1.y;
    } else {
      auto dec_one = [&](uint32_t whi, uint32_t wlo, uint32_t wf0, uint32_t wf1) -> uint32_t {
        if constexpr (S::f_bits == 3) {
          const int s3 = lane & 7;
          if constexpr (kUseFq5Shfl) {
            const int fs0_u2 = (s3 < 6) ? (3 * (s3 & 1)) : (s3 == 6 ? 6 : 5);
            const int fs1_u2 = (s3 < 6) ? 0 : (s3 == 6 ? 4 : 7);
            const uint32_t m0 = (s3 < 6) ? 0x07070707u : (s3 == 6 ? 0x03030303u : 0x06060606u);
            const uint32_t m1 = (s3 < 6) ? 0u : (s3 == 6 ? 0x04040404u : 0x01010101u);
            const uint32_t wf1_shfl = __shfl_xor_sync(0xffffffffu, wf0, 4);
            const uint32_t x = __funnelshift_l(wlo, whi, st.shift);
            const uint32_t A = x * st.k0;
            const uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + ((x * st.k1) & 0x0F0F0F0Fu);
            const uint32_t f = ((wf0 >> fs0_u2) & m0) | ((wf1_shfl >> fs1_u2) & m1);
            return (c << 2) + f * 7u;
          } else {
            const uint32_t m0 = (s3 < 6) ? 0x07070707u : (s3 == 6 ? 0x03030303u : 0x01010101u);
            const uint32_t m1 = (s3 < 6) ? 0u : (s3 == 6 ? 0x04040404u : 0x06060606u);
            const int fs1 = (s3 < 6) ? 0 : (s3 == 6 ? 4 : 5);
            const uint32_t x = __funnelshift_l(wlo, whi, st.shift);
            const uint32_t A = x * st.k0;
            const uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + ((x * st.k1) & 0x0F0F0F0Fu);
            const uint32_t f = ((wf0 >> st.fs0) & m0) | ((wf1 >> fs1) & m1);
            return (c << 2) + f * 7u;
          }
        } else {
          return st.decode(whi, wlo, wf0, wf1);
        }
      };
      {
        const uint2 p = ld_shared_u2(cb + hi + HOFF), q = ld_shared_u2(cb + lo + HOFF);
        uint2 e{}, e1{};
        if constexpr (S::f_bits == 3 && kUseFq5Shfl) {
          const uint32_t f0_u2 = f0 + (((lane & 7) == 7) ? 16u : 0u);
          e = ld_shared_u2(cb + f0_u2 + HOFF);
        } else {
          if constexpr (S::f_bits > 0) e = ld_shared_u2(cb + f0 + HOFF);
          if constexpr (S::f_bits == 3) {
            const uint32_t f1_off = f0 + (((lane & 7) >= 6) ? 16u : 0u);
            e1 = ld_shared_u2(cb + f1_off + HOFF);
          }
        }
        a[0] = dec_one(p.x, q.x, e.x, e1.x);
        a[2] = dec_one(p.y, q.y, e.y, e1.y);
      }
      {
        const uint32_t h2 = kFastTurn ? (hi ^ 128u)
            : ((hi + 16u * S::ks_c < 16u * S::wc) ? (hi + 16u * S::ks_c) : (hi + 16u * S::ks_c - 16u * S::wc));
        const uint32_t l2 = kFastTurn ? (lo ^ 128u)
            : ((lo + 16u * S::ks_c < 16u * S::wc) ? (lo + 16u * S::ks_c) : (lo + 16u * S::ks_c - 16u * S::wc));
        const uint2 p = ld_shared_u2(cb + h2 + HOFF), q = ld_shared_u2(cb + l2 + HOFF);
        uint2 e{}, e1{};
        if constexpr (S::f_bits == 3 && kUseFq5Shfl) {
          const uint32_t f0_u2 = f0 + (((lane & 7) == 7) ? 16u : 0u);
          e = ld_shared_u2(cb + f0_u2 + HALF_F + HOFF);
        } else {
          if constexpr (S::f_bits > 0) e = ld_shared_u2(cb + f0 + HALF_F + HOFF);
          if constexpr (S::f_bits == 3) {
            const uint32_t f1_off = f0 + (((lane & 7) >= 6) ? 16u : 0u);
            e1 = ld_shared_u2(cb + f1_off + HALF_F + HOFF);
          }
        }
        a[1] = dec_one(p.x, q.x, e.x, e1.x);
        a[3] = dec_one(p.y, q.y, e.y, e1.y);
      }
    }
  }
};

// -----------------------------------------------------------------------------
// Stage 3A & 5A: All-V=4 Decode8 cp42 (BN=128)
// -----------------------------------------------------------------------------
template <int C, bool kByToken, bool kK128>
__global__ void __launch_bounds__(128, kK128 ? 4 : 5) dec8_cp42_gen(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_offset, int tile_count_idx,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  using S = Spec<C>;
  constexpr int W = S::words, kAccBias = 0x4B400000;
  constexpr int STAGES = kK128 ? 3 : ((W > 48) ? 3 : 4);
  constexpr int QPS = kK128 ? 2 : 1;
  constexpr uint32_t WBUF_B = 2u * QPS * W * 16u;
  extern __shared__ __align__(16) unsigned char smem[];

  const int local_tile = blockIdx.y;
  if (local_tile >= R.counts[tile_count_idx]) return;
  const int tile_idx = tile_offset + local_tile;
  const int4 T0 = R.tiles[tile_idx];
  const int bn = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3, n_quads = K >> 6, n_blks = K >> 7;
  const int src_row_g = (g < T0.z) ? (kByToken ? (R.sorted[T0.y + g] / topk) : (T0.y + g)) : -1;
  const uint4* xrow = (src_row_g >= 0) ? (x_quads + int64_t(src_row_g) * n_quads * 4 + t) : nullptr;
  const int src_r0 = (2 * t < T0.z)     ? (kByToken ? (R.sorted[T0.y + 2 * t] / topk)     : (T0.y + 2 * t))     : -1;
  const int src_r1 = (2 * t + 1 < T0.z) ? (kByToken ? (R.sorted[T0.y + 2 * t + 1] / topk) : (T0.y + 2 * t + 1)) : -1;
  const uint4* wptr = (kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down) + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  constexpr int W_STEP = 8 * W;

  uint64_t l2_pol;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
#else
  if (T0.w == 1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
  else           asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(l2_pol));
#endif

  CodeRegs<C, true> cr(lane);

  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * (STAGES * WBUF_B);
  int acc[2][4] = {{kAccBias, kAccBias, kAccBias, kAccBias}, {kAccBias, kAccBias, kAccBias, kAccBias}};
  float facc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const uint4 zero = make_uint4(0, 0, 0, 0);

  if constexpr (kK128) {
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
    for (int s = 0; s < 2; ++s) { if (s < n_blks) issue_blk(s); else asm volatile("cp.async.commit_group;" ::: "memory"); }
    int cur = 0;
#pragma unroll 1
    for (int blk = 0; blk < n_blks; ++blk) {
      const int nxt = blk + 2, nxt_s = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
      if (nxt < n_blks) issue_blk(nxt_s); else asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 2;" ::: "memory");
      __syncwarp();
      const uint4 xq0 = xrow ? xrow[4 * (2 * blk)] : zero, xq1 = xrow ? xrow[4 * (2 * blk + 1)] : zero;
      const uint32_t cb0 = wbase + cur * WBUF_B;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const uint4 xq = (sub == 0) ? xq0 : xq1;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t a0[4], a1[4];
          cr.decode_quad(cb0 + (sub * 2 + j) * W * 16u, a0, a1, lane);
          mma_u8s8(acc[j], a0, xq.x, xq.y); mma_u8s8(acc[j], a1, xq.z, xq.w);
        }
      }
      const float sc0 = (src_r0 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r0) : 0.f;
      const float sc1 = (src_r1 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r1) : 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        facc[j][0] = fmaf(__fsub_rn(__int_as_float(acc[j][0]), 12582912.0f), sc0, facc[j][0]);
        facc[j][1] = fmaf(__fsub_rn(__int_as_float(acc[j][1]), 12582912.0f), sc1, facc[j][1]);
        facc[j][2] = fmaf(__fsub_rn(__int_as_float(acc[j][2]), 12582912.0f), sc0, facc[j][2]);
        facc[j][3] = fmaf(__fsub_rn(__int_as_float(acc[j][3]), 12582912.0f), sc1, facc[j][3]);
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = kAccBias;
      }
      cur = (cur == 2) ? 0 : (cur + 1);
    }
  } else if constexpr (STAGES == 4) {
    auto issue_q = [&](int stg) {
      const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
      cp_async_tile_lane_hint<W>(dst, wptr, lane, l2_pol);
      cp_async_tile_lane_hint<W>(dst + W * 16u, wptr + W, lane, l2_pol);
      wptr += W_STEP;
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int s = 0; s < 3; ++s) { if (s < n_quads) issue_q(s); else asm volatile("cp.async.commit_group;" ::: "memory"); }
    uint4 xcur = xrow ? xrow[0] : zero;
    auto step_q = [&](int q, bool do_fold, int blk) {
      const int cur = q & 3, nxt = q + 3;
      uint4 xnxt = (xrow && q + 1 < n_quads) ? xrow[4 * (q + 1)] : zero;
      if (nxt < n_quads) issue_q(nxt & 3); else asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 3;" ::: "memory");
      __syncwarp();
      const uint32_t cb0 = wbase + cur * WBUF_B;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t a0[4], a1[4];
        cr.decode_quad(cb0 + j * W * 16u, a0, a1, lane);
        mma_u8s8(acc[j], a0, xcur.x, xcur.y); mma_u8s8(acc[j], a1, xcur.z, xcur.w);
      }
      xcur = xnxt;
      if (do_fold) {
        const float sc0 = (src_r0 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r0) : 0.f;
        const float sc1 = (src_r1 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r1) : 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          facc[j][0] = fmaf(__fsub_rn(__int_as_float(acc[j][0]), 12582912.0f), sc0, facc[j][0]);
          facc[j][1] = fmaf(__fsub_rn(__int_as_float(acc[j][1]), 12582912.0f), sc1, facc[j][1]);
          facc[j][2] = fmaf(__fsub_rn(__int_as_float(acc[j][2]), 12582912.0f), sc0, facc[j][2]);
          facc[j][3] = fmaf(__fsub_rn(__int_as_float(acc[j][3]), 12582912.0f), sc1, facc[j][3]);
          acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = kAccBias;
        }
      }
    };
#pragma unroll 1
    for (int blk = 0; blk < n_blks; ++blk) { step_q(2 * blk, false, blk); step_q(2 * blk + 1, true, blk); }
  } else {  // STAGES == 3 (W > 48, e.g., PLAIN8)
    auto issue_q = [&](int stg) {
      const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
      cp_async_tile_lane_hint<W>(dst, wptr, lane, l2_pol);
      cp_async_tile_lane_hint<W>(dst + W * 16u, wptr + W, lane, l2_pol);
      wptr += W_STEP;
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int s = 0; s < 2; ++s) { if (s < n_quads) issue_q(s); else asm volatile("cp.async.commit_group;" ::: "memory"); }
    uint4 xcur = xrow ? xrow[0] : zero;
    int cur = 0;
    auto step_q = [&](int q, bool do_fold, int blk) {
      const int nxt = q + 2, nxt_s = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
      uint4 xnxt = (xrow && q + 1 < n_quads) ? xrow[4 * (q + 1)] : zero;
      if (nxt < n_quads) issue_q(nxt_s); else asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 2;" ::: "memory");
      __syncwarp();
      const uint32_t cb0 = wbase + cur * WBUF_B;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t a0[4], a1[4];
        cr.decode_quad(cb0 + j * W * 16u, a0, a1, lane);
        mma_u8s8(acc[j], a0, xcur.x, xcur.y); mma_u8s8(acc[j], a1, xcur.z, xcur.w);
      }
      xcur = xnxt;
      if (do_fold) {
        const float sc0 = (src_r0 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r0) : 0.f;
        const float sc1 = (src_r1 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + src_r1) : 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          facc[j][0] = fmaf(__fsub_rn(__int_as_float(acc[j][0]), 12582912.0f), sc0, facc[j][0]);
          facc[j][1] = fmaf(__fsub_rn(__int_as_float(acc[j][1]), 12582912.0f), sc1, facc[j][1]);
          facc[j][2] = fmaf(__fsub_rn(__int_as_float(acc[j][2]), 12582912.0f), sc0, facc[j][2]);
          facc[j][3] = fmaf(__fsub_rn(__int_as_float(acc[j][3]), 12582912.0f), sc1, facc[j][3]);
          acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = kAccBias;
        }
      }
      cur = (cur == 2) ? 0 : (cur + 1);
    };
#pragma unroll 1
    for (int blk = 0; blk < n_blks; ++blk) { step_q(2 * blk, false, blk); step_q(2 * blk + 1, true, blk); }
  }

  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  const int col0 = bn * 128;
  const ExpertDesc& E = experts[T.x];
  const float* s_row = kByToken ? E.srow_gu : E.srow_down;
  const uint32_t* out_signs = kByToken ? E.os_gu : E.os_down;
  const float unit = kByToken ? E.unit_gu : E.unit_down;
  const int rot_out = kByToken ? E.rot_out_gu : E.rot_out_down;
  const float norm_out = kByToken ? E.norm_out_gu : E.norm_out_down;
  constexpr int EP = 132;
  float* ep_y = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int lc0 = (2 * warp + j) * 16 + g, o0 = col0 + lc0;
    const float sr0 = __fmul_rn(__ldg(s_row + o0), unit), sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
    if (src_r0 >= 0) { const float cws = __fmul_rn(S::centre, __ldg(x_wsum + src_r0)); ep_y[(2 * t) * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][0], cws), sr0); ep_y[(2 * t) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][2], cws), sr8); }
    if (src_r1 >= 0) { const float cws = __fmul_rn(S::centre, __ldg(x_wsum + src_r1)); ep_y[(2 * t + 1) * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][1], cws), sr0); ep_y[(2 * t + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][3], cws), sr8); }
  }
  __syncthreads();
  for (int r = warp; r < T.z; r += 4) {
    const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
    float v[4] = {vf.x, vf.y, vf.z, vf.w};
    unrotate128_contig_f32(v, rot_out, norm_out, lane);
    if (rot_out > 1 && out_signs) {
      const int gc0 = col0 + 4 * lane; const uint32_t os4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu;
      if (os4 & 1u) v[0] = -v[0]; if (os4 & 2u) v[1] = -v[1]; if (os4 & 4u) v[2] = -v[2]; if (os4 & 8u) v[3] = -v[3];
    }
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
    uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(y_bf16 + int64_t(T.y + r) * N + col0 + 4 * lane) = pack;
  }
}

// -----------------------------------------------------------------------------
// Stage 3B & 5B: All-V=4 Prefill pref_k128_gen (p32x256 & p64x128)
//   - STAGES=2, 0/0 spills on 9/11 p64x128 codes via decode_half_u2 (TPW==1)
//     and split-half decode_quad (TPW==2)
// -----------------------------------------------------------------------------
template <int C, bool kByToken, int KG, int TPW>
__global__ void __launch_bounds__(256, 2) pref_k128_gen(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_offset, int tile_count_idx,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  using S = Spec<C>;
  constexpr int W = S::words, BM = 8 * KG, BN = 128 * TPW;
  constexpr uint32_t Q_X = BM * 64u, Q_W = 8u * TPW * W * 16u;
  constexpr uint32_t STAGE_X = 2u * Q_X, STAGE_W = 2u * Q_W, STAGE_SC = BM * 4u;
  constexpr uint32_t STAGE_B = STAGE_X + STAGE_W + STAGE_SC;
  constexpr int kAccBias = 0x4B400000;
  constexpr bool kUseBlkIdx = true;
  extern __shared__ __align__(16) unsigned char smem_raw[];

  const int local_tile = blockIdx.y;
  if (local_tile >= R.counts[tile_count_idx]) return;
  const int tile_idx = tile_offset + local_tile;
  const int4 T0 = R.tiles[tile_idx];
  const int bn_big = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t_lane = lane & 3, g_lane = lane >> 2, n_quads = K >> 6, n_blks = K >> 7;

  __shared__ int src_rows[BM];
  if (tid < BM) src_rows[tid] = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
  __syncthreads();

  const uint32_t smem_stage = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  CodeRegs<C, false> cr(lane);

  int acc[TPW][KG][4]; float facc[TPW][KG][4];
#pragma unroll
  for (int j = 0; j < TPW; ++j) for (int g = 0; g < KG; ++g) for (int i = 0; i < 4; ++i) { acc[j][g][i] = kAccBias; facc[j][g][i] = 0.f; }

  const int lr = lane & 7, lv = (lane >> 3) & 1, b_swz = (lr >> 1) & 3;
  const uint32_t b_row_off = lr * 64u + (lane >> 4) * 512u;
  const uint32_t vec0 = static_cast<uint32_t>(((0 + lv) ^ b_swz) * 16u);
  const uint32_t vec1 = static_cast<uint32_t>(((2 + lv) ^ b_swz) * 16u);
  const int xr = tid >> 2, xc4 = tid & 3;
  const int x_src_r = (xr < BM) ? src_rows[xr] : -1;
  const int8_t* x_ptr = (x_src_r >= 0) ? (x_row + int64_t(x_src_r) * K + xc4 * 16) : nullptr;
  const uint32_t x_smem_off = xr * 64u + ((xc4 ^ (((xr & 7) >> 1) & 3)) * 16u);
  const int sc_sr = (tid < BM) ? src_rows[tid] : -1;
  const float* sc_ptr = (!kUseBlkIdx && sc_sr >= 0) ? (x_scale_bm + sc_sr) : nullptr;
  const uint32_t sc_wr_off = STAGE_X + STAGE_W + 4u * tid;
  const uint32_t sc_rd_off = STAGE_X + STAGE_W + 8u * t_lane;

  const uint4* w_hyb = kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down;
  const uint4* w_ptr0 = w_hyb + ((int64_t(bn_big * TPW) * n_quads) * 8 + warp) * W + lane;
  const int64_t w_bn_stride = int64_t(n_quads) * 8 * W;
  const uint32_t w_dst_off = STAGE_X + warp * W * 16u + 16u * lane;

  auto issue_next = [&](int stg, int blk_idx) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
    if (x_ptr) {
      cp_async16(sbase + x_smem_off, x_ptr);
      cp_async16(sbase + Q_X + x_smem_off, x_ptr + 64);
      x_ptr += 128;
    }
#pragma unroll
    for (int j = 0; j < TPW; ++j) {
      const uint4* wp = w_ptr0 + j * w_bn_stride;
      const uint32_t wd = sbase + w_dst_off + j * 8u * W * 16u;
      cp_async_tile_lane<W>(wd, wp, lane);
      cp_async_tile_lane<W>(wd + Q_W, wp + 8 * W, lane);
    }
    w_ptr0 += 16 * W;
    if (tid < BM) {
      if constexpr (kUseBlkIdx) {
        st_shared_f32(sbase + STAGE_X + STAGE_W + 4u * tid, (sc_sr >= 0) ? __ldg(x_scale_bm + int64_t(blk_idx) * M_in + sc_sr) : 0.f);
      } else {
        st_shared_f32(sbase + sc_wr_off, sc_ptr ? __ldg(sc_ptr) : 0.f);
        if (sc_ptr) sc_ptr += M_in;
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  issue_next(0, 0);
  const int tile_rows = T0.z;

  auto run_kloop = [&](auto kg_tag) {
    constexpr int KGE = decltype(kg_tag)::value;
#pragma unroll 1
    for (int blk = 0; blk < n_blks; ++blk) {
      const int cur = blk & 1, nxt = blk + 1;
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
      if (nxt < n_blks) issue_next(nxt & 1, nxt);
      else asm volatile("cp.async.commit_group;" ::: "memory");
      const uint32_t sbase = smem_stage + cur * STAGE_B;
      const uint32_t sc_base = sbase + (kUseBlkIdx ? (STAGE_X + STAGE_W + 8u * t_lane) : sc_rd_off);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t b_base = sbase + sub * Q_X + b_row_off;
        const uint32_t w_sub = sbase + STAGE_X + sub * Q_W;
        if constexpr (TPW == 1) {
          // Half-tile decode_half_u2 keeps register pressure low across p64x128 codes.
          uint32_t a[TPW][4];
#pragma unroll
          for (int j = 0; j < TPW; ++j) cr.template decode_half_u2<0>(w_sub + (j * 8 + warp) * W * 16u, a[j], lane);
          uint32_t b_cur[4], b_nxt[4];
          ldmatrix4(b_base + vec0, b_cur);
#pragma unroll
          for (int g = 0; g < KGE; g += 2) {
            if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec0, b_nxt);
            else             ldmatrix4(b_base + vec1, b_nxt);
#pragma unroll
            for (int j = 0; j < TPW; ++j) { mma_u8s8(acc[j][g], a[j], b_cur[0], b_cur[1]); mma_u8s8(acc[j][g + 1], a[j], b_cur[2], b_cur[3]); }
            b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3];
          }
#pragma unroll
          for (int j = 0; j < TPW; ++j) cr.template decode_half_u2<1>(w_sub + (j * 8 + warp) * W * 16u, a[j], lane);
#pragma unroll
          for (int g = 0; g < KGE; g += 2) {
            if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec1, b_nxt);
            float2 s0{}, s1{};
            if (sub == 1) { s0 = ld_shared_f2(sc_base + uint32_t(g) * 32u); s1 = ld_shared_f2(sc_base + uint32_t(g + 1) * 32u); }
#pragma unroll
            for (int j = 0; j < TPW; ++j) {
              mma_u8s8(acc[j][g], a[j], b_cur[0], b_cur[1]); mma_u8s8(acc[j][g + 1], a[j], b_cur[2], b_cur[3]);
              if (sub == 1) {
                facc[j][g][0]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][0]),   12582912.0f), s0.x, facc[j][g][0]);
                facc[j][g][1]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][1]),   12582912.0f), s0.y, facc[j][g][1]);
                facc[j][g][2]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][2]),   12582912.0f), s0.x, facc[j][g][2]);
                facc[j][g][3]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][3]),   12582912.0f), s0.y, facc[j][g][3]);
                facc[j][g+1][0] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][0]), 12582912.0f), s1.x, facc[j][g+1][0]);
                facc[j][g+1][1] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][1]), 12582912.0f), s1.y, facc[j][g+1][1]);
                facc[j][g+1][2] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][2]), 12582912.0f), s1.x, facc[j][g+1][2]);
                facc[j][g+1][3] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][3]), 12582912.0f), s1.y, facc[j][g+1][3]);
                acc[j][g][0] = acc[j][g][1] = acc[j][g][2] = acc[j][g][3] = kAccBias;
                acc[j][g+1][0] = acc[j][g+1][1] = acc[j][g+1][2] = acc[j][g+1][3] = kAccBias;
              }
            }
            if (g + 2 < KGE) { b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3]; }
          }
        } else {
          // p32x256 (TPW=2): split-half decode_quad keeps 0/0 spills on fq1p75/fq2/fq3/fq3p5/fq5p5/fq6!
          uint32_t a0[TPW][4], a1[TPW][4];
#pragma unroll
          for (int j = 0; j < TPW; ++j) cr.decode_quad(w_sub + (j * 8 + warp) * W * 16u, a0[j], a1[j], lane);
          if constexpr (KGE == 1) {
            uint32_t b0[2], b1[2];
            ldmatrix2(sbase + sub * Q_X + lr * 64u + vec0, b0);
            ldmatrix2(sbase + sub * Q_X + lr * 64u + vec1, b1);
            float2 s0{}; if (sub == 1) s0 = ld_shared_f2(sc_base);
#pragma unroll
            for (int j = 0; j < TPW; ++j) {
              mma_u8s8(acc[j][0], a0[j], b0[0], b0[1]); mma_u8s8(acc[j][0], a1[j], b1[0], b1[1]);
              if (sub == 1) {
                facc[j][0][0] = fmaf(__fsub_rn(__int_as_float(acc[j][0][0]), 12582912.0f), s0.x, facc[j][0][0]);
                facc[j][0][1] = fmaf(__fsub_rn(__int_as_float(acc[j][0][1]), 12582912.0f), s0.y, facc[j][0][1]);
                facc[j][0][2] = fmaf(__fsub_rn(__int_as_float(acc[j][0][2]), 12582912.0f), s0.x, facc[j][0][2]);
                facc[j][0][3] = fmaf(__fsub_rn(__int_as_float(acc[j][0][3]), 12582912.0f), s0.y, facc[j][0][3]);
                acc[j][0][0] = acc[j][0][1] = acc[j][0][2] = acc[j][0][3] = kAccBias;
              }
            }
          } else {
            uint32_t b_cur[4], b_nxt[4];
            ldmatrix4(b_base + vec0, b_cur);
#pragma unroll
            for (int g = 0; g < KGE; g += 2) {
              if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec0, b_nxt);
              else             ldmatrix4(b_base + vec1, b_nxt);
#pragma unroll
              for (int j = 0; j < TPW; ++j) { mma_u8s8(acc[j][g], a0[j], b_cur[0], b_cur[1]); mma_u8s8(acc[j][g + 1], a0[j], b_cur[2], b_cur[3]); }
              b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3];
            }
#pragma unroll
            for (int g = 0; g < KGE; g += 2) {
              if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec1, b_nxt);
              float2 s0{}, s1{};
              if (sub == 1) { s0 = ld_shared_f2(sc_base + uint32_t(g) * 32u); s1 = ld_shared_f2(sc_base + uint32_t(g + 1) * 32u); }
#pragma unroll
              for (int j = 0; j < TPW; ++j) {
                mma_u8s8(acc[j][g], a1[j], b_cur[0], b_cur[1]); mma_u8s8(acc[j][g + 1], a1[j], b_cur[2], b_cur[3]);
                if (sub == 1) {
                  facc[j][g][0]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][0]),   12582912.0f), s0.x, facc[j][g][0]);
                  facc[j][g][1]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][1]),   12582912.0f), s0.y, facc[j][g][1]);
                  facc[j][g][2]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][2]),   12582912.0f), s0.x, facc[j][g][2]);
                  facc[j][g][3]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][3]),   12582912.0f), s0.y, facc[j][g][3]);
                  facc[j][g+1][0] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][0]), 12582912.0f), s1.x, facc[j][g+1][0]);
                  facc[j][g+1][1] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][1]), 12582912.0f), s1.y, facc[j][g+1][1]);
                  facc[j][g+1][2] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][2]), 12582912.0f), s1.x, facc[j][g+1][2]);
                  facc[j][g+1][3] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][3]), 12582912.0f), s1.y, facc[j][g+1][3]);
                  acc[j][g][0] = acc[j][g][1] = acc[j][g][2] = acc[j][g][3] = kAccBias;
                  acc[j][g+1][0] = acc[j][g+1][1] = acc[j][g+1][2] = acc[j][g+1][3] = kAccBias;
                }
              }
              if (g + 2 < KGE) { b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3]; }
            }
          }
        }
      }
    }
  };
  if constexpr (KG == 4) {
    if (tile_rows <= 8)       run_kloop(std::integral_constant<int, 1>{});
    else if (tile_rows <= 16) run_kloop(std::integral_constant<int, 2>{});
    else                      run_kloop(std::integral_constant<int, 4>{});
  } else {
    if (tile_rows <= 16)      run_kloop(std::integral_constant<int, 2>{});
    else if (tile_rows <= 32) run_kloop(std::integral_constant<int, 4>{});
    else if (tile_rows <= 48) run_kloop(std::integral_constant<int, 6>{});
    else                      run_kloop(std::integral_constant<int, 8>{});
  }

  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  const int col0 = bn_big * BN;
  __shared__ float row_cws[BM];
  if (tid < BM) { const int sr = src_rows[tid]; row_cws[tid] = (sr >= 0) ? __fmul_rn(S::centre, __ldg(x_wsum + sr)) : 0.f; }
  __syncthreads();

  const ExpertDesc& E = experts[T.x];
  const float* s_row = kByToken ? E.srow_gu : E.srow_down;
  const uint32_t* out_signs = kByToken ? E.os_gu : E.os_down;
  const float unit = kByToken ? E.unit_gu : E.unit_down;
  const int rot_out = kByToken ? E.rot_out_gu : E.rot_out_down;
  const float norm_out = kByToken ? E.norm_out_gu : E.norm_out_down;
  constexpr int EP = 132;
  float* ep_y = reinterpret_cast<float*>(smem_raw);
#pragma unroll
  for (int j = 0; j < TPW; ++j) {
    const int c0 = col0 + j * 128, o0 = c0 + warp * 16 + g_lane;
    const float sr0 = __fmul_rn(__ldg(s_row + o0), unit), sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
    uint32_t os_bits4 = 0u;
    if (rot_out > 1 && out_signs) { const int gc0 = c0 + 4 * lane; os_bits4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu; }
    auto flush_half = [&](int g_off) {
      if (8 * g_off >= T.z) return;
#pragma unroll
      for (int dg = 0; dg < 4; ++dg) {
        const int g = g_off + dg, lr0 = 8 * g + 2 * t_lane, lr1 = lr0 + 1, lc0 = warp * 16 + g_lane;
        const float cws0 = row_cws[lr0], cws1 = row_cws[lr1];
        ep_y[(8 * dg + 2 * t_lane) * EP + lc0]         = __fmul_rn(__fsub_rn(facc[j][g][0], cws0), sr0);
        ep_y[(8 * dg + 2 * t_lane) * EP + lc0 + 8]     = __fmul_rn(__fsub_rn(facc[j][g][2], cws0), sr8);
        ep_y[(8 * dg + 2 * t_lane + 1) * EP + lc0]     = __fmul_rn(__fsub_rn(facc[j][g][1], cws1), sr0);
        ep_y[(8 * dg + 2 * t_lane + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][g][3], cws1), sr8);
      }
      __syncthreads();
#pragma unroll 1
      for (int r = warp; r < 32; r += 8) {
        const int lr_i = 8 * g_off + r;
        if (lr_i < T.z) {
          const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
          float v[4] = {vf.x, vf.y, vf.z, vf.w};
          unrotate128_contig_f32(v, rot_out, norm_out, lane);
          if (os_bits4 & 1u) v[0] = -v[0]; if (os_bits4 & 2u) v[1] = -v[1];
          if (os_bits4 & 4u) v[2] = -v[2]; if (os_bits4 & 8u) v[3] = -v[3];
          __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
          uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
          *reinterpret_cast<uint2*>(y_bf16 + int64_t(T.y + lr_i) * N + c0 + 4 * lane) = pack;
        }
      }
      __syncthreads();
    };
    flush_half(0);
    if constexpr (KG > 4) flush_half(4);
  }
}

// -----------------------------------------------------------------------------
// Stage 4: Hybrid moe_act_rot_a8_v6
// -----------------------------------------------------------------------------
template <bool kQuadOut, int kRotIn, bool kOneCtaPerRow>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
__global__ void __launch_bounds__(256, 6) moe_act_rot_a8_v6_kernel(
#else
__global__ void __launch_bounds__(256, 8) moe_act_rot_a8_v6_kernel(
#endif
    const ExpertDesc* __restrict__ experts, const int* __restrict__ topk_ids, RouteBuf R,
    const __nv_bfloat16* __restrict__ y_gu, int lo_expert, int I, int max_pairs, float swiglu_limit,
    int8_t* __restrict__ a_down, float* __restrict__ sc_down_bm, float* __restrict__ wsum_down) {
  const int total_pairs = R.counts[1];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_blks = I >> 7;
  constexpr float kNorm = (kRotIn == 256) ? 0.0625f : 0.08838834764831845f;
  auto swiglu_clamp = [&](float g, float u) -> float {
    if (swiglu_limit > 0.0f) {
      g = fminf(g, swiglu_limit);
      u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    return __fmul_rn(__fdividef(g, 1.0f + __expf(-g)), u);
  };

  if constexpr (kOneCtaPerRow) {
    __shared__ float blk_ws[32];
    for (int pos = blockIdx.x; pos < total_pairs; pos += gridDim.x) {
      const int e = __ldg(topk_ids + R.sorted[pos]) - lo_expert;
      const uint32_t* is_down = experts[e].is_down;
      const uint2* row_g0 = reinterpret_cast<const uint2*>(y_gu + int64_t(pos) * (2 * I));
      const uint2* row_u0 = reinterpret_cast<const uint2*>(y_gu + int64_t(pos) * (2 * I) + I);
      uint32_t* out32 = reinterpret_cast<uint32_t*>(a_down + int64_t(pos) * I);
      auto silu_load4 = [&](int b, float (&v)[4]) {
        const int col0 = b << 7, c0 = col0 + 4 * lane;
        const uint2 ug = row_g0[(col0 >> 2) + lane], uu = row_u0[(col0 >> 2) + lane];
        const uint32_t sgn = is_down ? (__ldg(is_down + (c0 >> 5)) >> (c0 & 31)) : 0u;
        float g0 = __uint_as_float(ug.x << 16), u0 = __uint_as_float(uu.x << 16);
        float g1 = __uint_as_float(ug.x & 0xffff0000u), u1 = __uint_as_float(uu.x & 0xffff0000u);
        float g2 = __uint_as_float(ug.y << 16), u2 = __uint_as_float(uu.y << 16);
        float g3 = __uint_as_float(ug.y & 0xffff0000u), u3 = __uint_as_float(uu.y & 0xffff0000u);
        v[0] = __fmul_rn(swiglu_clamp(g0, u0), (sgn & 1u) ? -kNorm : kNorm);
        v[1] = __fmul_rn(swiglu_clamp(g1, u1), (sgn & 2u) ? -kNorm : kNorm);
        v[2] = __fmul_rn(swiglu_clamp(g2, u2), (sgn & 4u) ? -kNorm : kNorm);
        v[3] = __fmul_rn(swiglu_clamp(g3, u3), (sgn & 8u) ? -kNorm : kNorm);
        wht_stage_upto(v, 128, lane);
      };
      if constexpr (kRotIn == 256) {
        for (int blk = 2 * warp; blk < n_blks; blk += 16) {
          float v0[4], v1[4]; silu_load4(blk, v0); silu_load4(blk + 1, v1);
#pragma unroll
          for (int i = 0; i < 4; ++i) { float a = v0[i], b = v1[i]; v0[i] = a + b; v1[i] = a - b; }
          float w0 = quant_b128_write<kQuadOut>(v0, blk, pos, max_pairs, lane, out32, sc_down_bm);
          float w1 = quant_b128_write<kQuadOut>(v1, blk + 1, pos, max_pairs, lane, out32, sc_down_bm);
          if (lane == 0) { blk_ws[blk] = w0; blk_ws[blk + 1] = w1; }
        }
      } else {
        for (int blk = warp; blk < n_blks; blk += 8) {
          float v[4]; silu_load4(blk, v);
          float w0 = quant_b128_write<kQuadOut>(v, blk, pos, max_pairs, lane, out32, sc_down_bm);
          if (lane == 0) blk_ws[blk] = w0;
        }
      }
      __syncthreads();
      if (tid == 0) {
        float ws = 0.f;
        for (int b = 0; b < n_blks; ++b) ws = __fadd_rn(ws, blk_ws[b]);
        wsum_down[pos] = ws;
      }
      __syncthreads();
    }
  } else {
    const int warp_id = blockIdx.x * 8 + warp, n_warps = gridDim.x * 8;
    for (int pos = warp_id; pos < total_pairs; pos += n_warps) {
      const int e = __ldg(topk_ids + R.sorted[pos]) - lo_expert;
      const uint32_t* is_down = experts[e].is_down;
      const uint2* row_g0 = reinterpret_cast<const uint2*>(y_gu + int64_t(pos) * (2 * I));
      const uint2* row_u0 = reinterpret_cast<const uint2*>(y_gu + int64_t(pos) * (2 * I) + I);
      uint32_t* out32 = reinterpret_cast<uint32_t*>(a_down + int64_t(pos) * I);
      float ws = 0.f;
      auto silu_load4 = [&](int b, float (&v)[4]) {
        const int col0 = b << 7, c0 = col0 + 4 * lane;
        const uint2 ug = row_g0[(col0 >> 2) + lane], uu = row_u0[(col0 >> 2) + lane];
        const uint32_t sgn = is_down ? (__ldg(is_down + (c0 >> 5)) >> (c0 & 31)) : 0u;
        float g0 = __uint_as_float(ug.x << 16), u0 = __uint_as_float(uu.x << 16);
        float g1 = __uint_as_float(ug.x & 0xffff0000u), u1 = __uint_as_float(uu.x & 0xffff0000u);
        float g2 = __uint_as_float(ug.y << 16), u2 = __uint_as_float(uu.y << 16);
        float g3 = __uint_as_float(ug.y & 0xffff0000u), u3 = __uint_as_float(uu.y & 0xffff0000u);
        v[0] = __fmul_rn(swiglu_clamp(g0, u0), (sgn & 1u) ? -kNorm : kNorm);
        v[1] = __fmul_rn(swiglu_clamp(g1, u1), (sgn & 2u) ? -kNorm : kNorm);
        v[2] = __fmul_rn(swiglu_clamp(g2, u2), (sgn & 4u) ? -kNorm : kNorm);
        v[3] = __fmul_rn(swiglu_clamp(g3, u3), (sgn & 8u) ? -kNorm : kNorm);
        wht_stage_upto(v, 128, lane);
      };
      if constexpr (kRotIn == 256) {
        for (int blk = 0; blk < n_blks; blk += 2) {
          float v0[4], v1[4]; silu_load4(blk, v0); silu_load4(blk + 1, v1);
#pragma unroll
          for (int i = 0; i < 4; ++i) { float a = v0[i], b = v1[i]; v0[i] = a + b; v1[i] = a - b; }
          ws = __fadd_rn(ws, quant_b128_write<kQuadOut>(v0, blk, pos, max_pairs, lane, out32, sc_down_bm));
          ws = __fadd_rn(ws, quant_b128_write<kQuadOut>(v1, blk + 1, pos, max_pairs, lane, out32, sc_down_bm));
        }
      } else {
        for (int blk = 0; blk < n_blks; ++blk) {
          float v[4]; silu_load4(blk, v);
          ws = __fadd_rn(ws, quant_b128_write<kQuadOut>(v, blk, pos, max_pairs, lane, out32, sc_down_bm));
        }
      }
      if (lane == 0) wsum_down[pos] = ws;
    }
  }
}

// -----------------------------------------------------------------------------
// Stage 5C: moe_combine_v3
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(256) moe_combine_v3_kernel(
    const float* __restrict__ topk_weights, RouteBuf R, const __nv_bfloat16* __restrict__ y_down,
    int H, int topk, __nv_bfloat16* __restrict__ y_out) {
  __shared__ int s_pos[16];
  __shared__ float s_wt[16];
  __shared__ int s_nloc;
  const int tok = blockIdx.x, tid = threadIdx.x;
  if (tid == 0) {
    int n = 0;
    for (int k = 0; k < topk; ++k) {
      const int pair = tok * topk + k, p = R.place[pair];
      if (p >= 0) { s_pos[n] = p; s_wt[n] = __ldg(topk_weights + pair); ++n; }
    }
    s_nloc = n;
  }
  __syncthreads();
  const int n_loc = s_nloc, n_vec8 = H >> 3;
  uint4* out_u4 = reinterpret_cast<uint4*>(y_out + int64_t(tok) * H);
  for (int v = tid; v < n_vec8; v += 256) {
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < n_loc; ++i) {
      const uint4 u = reinterpret_cast<const uint4*>(y_down + int64_t(s_pos[i]) * H)[v];
      const float w = s_wt[i];
      a[0] = fmaf(__uint_as_float(u.x << 16), w, a[0]);         a[1] = fmaf(__uint_as_float(u.x & 0xffff0000u), w, a[1]);
      a[2] = fmaf(__uint_as_float(u.y << 16), w, a[2]);         a[3] = fmaf(__uint_as_float(u.y & 0xffff0000u), w, a[3]);
      a[4] = fmaf(__uint_as_float(u.z << 16), w, a[4]);         a[5] = fmaf(__uint_as_float(u.z & 0xffff0000u), w, a[5]);
      a[6] = fmaf(__uint_as_float(u.w << 16), w, a[6]);         a[7] = fmaf(__uint_as_float(u.w & 0xffff0000u), w, a[7]);
    }
    uint4 res;
    res.x = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a[0]))) | (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a[1]))) << 16);
    res.y = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a[2]))) | (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a[3]))) << 16);
    res.z = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a[4]))) | (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a[5]))) << 16);
    res.w = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a[6]))) | (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a[7]))) << 16);
    out_u4[v] = res;
  }
}

// -----------------------------------------------------------------------------
// Host utilities: routing, all-11-code decoder, hybrid repack, RHT
// -----------------------------------------------------------------------------
static inline void gen_routing(int T, int E_global, int topk, double sigma, uint64_t seed,
                               std::vector<int>& ids, std::vector<float>& wts) {
  std::mt19937_64 rng(seed);
  std::vector<double> p(E_global, 1.0);
  if (sigma > 0.0) { std::normal_distribution<double> nd(0.0, sigma); for (int e = 0; e < E_global; ++e) p[e] = std::exp(nd(rng)); }
  double sp = 0.0; for (double v : p) sp += v; for (double& v : p) v /= sp;
  std::discrete_distribution<int> dd(p.begin(), p.end());
  ids.resize(size_t(T) * topk); wts.resize(size_t(T) * topk);
  std::normal_distribution<double> wn(0.0, 1.0);
  std::vector<int> used(E_global, -1);
  for (int t = 0; t < T; ++t) {
    double ws = 0.0;
    for (int k = 0; k < topk; ++k) {
      int e = dd(rng); while (used[e] == t) e = (e + 1) % E_global; used[e] = t;
      ids[size_t(t) * topk + k] = e;
      double w = std::exp(wn(rng)); wts[size_t(t) * topk + k] = float(w); ws += w;
    }
    for (int k = 0; k < topk; ++k) wts[size_t(t) * topk + k] /= float(ws);
  }
}

static inline uint32_t host_hash_k0(int ph) { return (ph == 0) ? 0xA4B0A0D3u : (ph == 1) ? 0x56A38BFBu : (ph == 2) ? 0x67BC822Du : 0xED744423u; }
static inline uint32_t host_hash_k1(int ph) { return (ph == 0) ? 0xCA260199u : (ph == 1) ? 0xE0A3BAE7u : (ph == 2) ? 0x30541CA5u : 0x6764AA37u; }

template <int C>
static inline void host_decode_tile_all(const uint32_t* tile, float* q_out) {
  using S = Spec<C>;
  for (int s = 0; s < 64; ++s) {
    uint32_t c;
    if constexpr (C == PLAIN8) {
      c = tile[s];
    } else {
      int bit = (s + 1) * S::ks_c - S::L;
      if (bit < 0) bit += 32 * S::wc;
      int hi = bit >> 5, lo = (hi + 1 == S::wc) ? 0 : (hi + 1), sh = bit & 31;
      uint32_t x = (sh == 0) ? tile[hi] : ((tile[hi] << sh) | (tile[lo] >> (32 - sh)));
      if constexpr (S::L == 24) x >>= 8;
      const int ph = s & 3;
      uint32_t A = x * host_hash_k0(ph);
      c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      if constexpr (S::mode == 2) {
        c += ((x * host_hash_k1(ph)) & 0x0F0F0F0Fu);
      } else if constexpr (S::mode == 3) {
        uint32_t B = x * host_hash_k1(ph);
        c += B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
      }
      if constexpr (S::f_bits == 1) {
        int wf = S::wc + (s >> 3), fs = (3 - (s & 7)) & 31;
        uint32_t wv = tile[wf], rot = (fs == 0) ? wv : ((wv << fs) | (wv >> (32 - fs)));
        c += (rot & 0x08080808u);
      } else if constexpr (S::f_bits == 2) {
        int wf = S::wc + (s >> 2), fs = (2 - 2 * (s & 3)) & 31;
        uint32_t wv = tile[wf], rot = (fs == 0) ? wv : ((wv << fs) | (wv >> (32 - fs)));
        c += (rot & 0x0C0C0C0Cu);
      } else if constexpr (S::f_bits == 3) {
        int g = S::wc + 3 * (s >> 3), r3 = s & 7;
        int f0 = g + (r3 < 6 ? (r3 >> 1) : (r3 - 6));
        int f1 = g + (r3 < 6 ? (r3 >> 1) : (r3 - 5));
        int fs0 = (r3 < 6) ? (3 * (r3 & 1)) : r3;
        int fs1 = (r3 < 6) ? 0 : (r3 == 6 ? 4 : 5);
        uint32_t m0 = (r3 < 6) ? 0x07070707u : (r3 == 6 ? 0x03030303u : 0x01010101u);
        uint32_t m1 = (r3 < 6) ? 0u : (r3 == 6 ? 0x04040404u : 0x06060606u);
        uint32_t f = ((tile[f0] >> fs0) & m0) | ((tile[f1] >> fs1) & m1);
        c = (c << 2) + f * 7u;
      } else if constexpr (S::f_bits == 4) {
        int f0 = S::wc + (s >> 1), fs0 = 4 * (s & 1);
        uint32_t f = (tile[f0] >> fs0) & 0x0F0F0F0Fu;
        c = c * 3u + (f << 2);
      }
    }
    int r = (s >> 2), k4 = (s & 3) * 4;
    for (int i = 0; i < 4; ++i) q_out[r * 16 + k4 + i] = float((c >> (8 * i)) & 0xFFu);
  }
}

static inline void host_rht_f64(std::vector<double>& v, int rot) {
  if (rot <= 1) return;
  double inv = 1.0 / std::sqrt(double(rot));
  for (size_t b = 0; b < v.size(); b += rot) {
    for (int h = 1; h < rot; h <<= 1)
      for (int i = 0; i < rot; i += 2 * h)
        for (int j = 0; j < h; ++j) { double a = v[b + i + j], c = v[b + i + j + h]; v[b + i + j] = a + c; v[b + i + j + h] = a - c; }
    for (int i = 0; i < rot; ++i) v[b + i] *= inv;
  }
}

template <int C>
static inline void repack_hybrid(const std::vector<uint32_t>& raw, int N, int K, std::vector<uint4>& hyb) {
  using S = Spec<C>; constexpr int W = S::words;
  int n_bn = N / 128, n_q = K / 64;
  hyb.assign(size_t(n_bn) * n_q * 8 * W, make_uint4(0, 0, 0, 0));
  for (int bn = 0; bn < n_bn; ++bn) for (int q = 0; q < n_q; ++q) for (int w = 0; w < 8; ++w) for (int word = 0; word < W; ++word) {
    int r_tile = bn * 8 + w;
    auto at = [&](int sub) { return raw[(size_t(q * 4 + sub) * (N / 16) + r_tile) * W + word]; };
    hyb[((size_t(bn) * n_q + q) * 8 + w) * W + word] = make_uint4(at(0), at(1), at(2), at(3));
  }
}

template <int C> static inline size_t smem_dec8(bool k128) {
  constexpr int W = Spec<C>::words;
  int st = k128 ? 3 : ((W > 48) ? 3 : 4);
  int qps = k128 ? 2 : 1;
  return std::max(size_t(4 * st * 2 * qps * W * 16), size_t(8 * 132 * 4));
}
template <int C> static inline size_t smem_dec8_u2_s2() {
  constexpr int W = Spec<C>::words;
  return std::max(size_t(4u * 2u * 4u * W * 16u), size_t(8u * 132u * 4u));
}
template <int C> static inline size_t smem_p32() {
  constexpr int W = Spec<C>::words;
  return std::max(size_t(2 * (2 * 32 * 64 + 2 * 16 * W * 16 + 32 * 4)), size_t(32 * 132 * 4));
}
template <int C> static inline size_t smem_p64() {
  constexpr int W = Spec<C>::words;
  return std::max(size_t(2 * (2 * 64 * 64 + 2 * 8 * W * 16 + 64 * 4)), size_t(32 * 132 * 4));
}

// -----------------------------------------------------------------------------
// v3 High-Occupancy Decode8 (CodeRegs<false> decode_half_u2 + j-outer + K128 STAGES=2, occ=6)
// -----------------------------------------------------------------------------
template <int C, bool kByToken>
__device__ __forceinline__ void dec8_u2_s2_kloop(
    const ExpertDesc* __restrict__ experts, int4 T0,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm,
    int M_in, int K, int bn, int topk, RouteBuf R, unsigned char* smem,
    int lane, int warp, int g, int t, int src_r0, int src_r1,
    float (&facc)[2][4]) {
  using S = Spec<C>;
  constexpr int W = S::words, kAccBias = 0x4B400000;
  constexpr uint32_t WBUF_B = 4u * W * 16u;
  const int n_quads = K >> 6, n_blks = K >> 7;
  const int src_row_g = (g < T0.z) ? (kByToken ? (R.sorted[T0.y + g] / topk) : (T0.y + g)) : -1;
  const uint4* xrow = (src_row_g >= 0) ? (x_quads + int64_t(src_row_g) * n_quads * 4 + t) : nullptr;
  const uint4* wptr = (kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down) + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  constexpr int W_STEP = 8 * W;

  uint64_t l2_pol;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
#else
  if (T0.w == 1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
  else           asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(l2_pol));
#endif

  CodeRegs<C, false> cr(lane);
  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * (2u * WBUF_B);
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
  if (0 < n_blks) issue_blk(0);
  else asm volatile("cp.async.commit_group;" ::: "memory");
  int cur = 0;
#pragma unroll 1
  for (int blk = 0; blk < n_blks; ++blk) {
    if (blk + 1 < n_blks) issue_blk(cur ^ 1);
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

__device__ __forceinline__ void dec8_epilogue_v3(
    float (&facc)[2][4], float* ep_y, float centre, const float* x_wsum,
    int src_r0, int src_r1, int T_y, int T_z, int col0, int N,
    const float* s_row, const uint32_t* out_signs, float unit, int rot_out, float norm_out,
    int warp, int lane, int g, int t, __nv_bfloat16* __restrict__ y_bf16) {
  constexpr int EP = 132;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int lc0 = (2 * warp + j) * 16 + g, o0 = col0 + lc0;
    const float sr0 = __fmul_rn(__ldg(s_row + o0), unit), sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
    if (src_r0 >= 0) { const float cws = __fmul_rn(centre, __ldg(x_wsum + src_r0)); ep_y[(2 * t) * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][0], cws), sr0); ep_y[(2 * t) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][2], cws), sr8); }
    if (src_r1 >= 0) { const float cws = __fmul_rn(centre, __ldg(x_wsum + src_r1)); ep_y[(2 * t + 1) * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][1], cws), sr0); ep_y[(2 * t + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][3], cws), sr8); }
  }
  __syncthreads();
  for (int r = warp; r < T_z; r += 4) {
    const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
    float v[4] = {vf.x, vf.y, vf.z, vf.w};
    unrotate128_contig_f32(v, rot_out, norm_out, lane);
    if (rot_out > 1 && out_signs) {
      const int gc0 = col0 + 4 * lane; const uint32_t os4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu;
      if (os4 & 1u) v[0] = -v[0]; if (os4 & 2u) v[1] = -v[1]; if (os4 & 4u) v[2] = -v[2]; if (os4 & 8u) v[3] = -v[3];
    }
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
    uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(y_bf16 + int64_t(T_y + r) * N + col0 + 4 * lane) = pack;
  }
}

template <int C, bool kByToken>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
__global__ void __launch_bounds__(128, (C == FQ3 || C == FQ3P5 || C == FQ5) ? 4 : 5) dec8_u2_s2_gen(
#else
__global__ void __launch_bounds__(128, 6) dec8_u2_s2_gen(
#endif
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_offset, int tile_count_idx,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int local_tile = blockIdx.y;
  if (local_tile >= R.counts[tile_count_idx]) return;
  const int tile_idx = tile_offset + local_tile;
  const int4 T0 = R.tiles[tile_idx];
  const int bn = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int src_r0 = (2 * t < T0.z)     ? (kByToken ? (R.sorted[T0.y + 2 * t] / topk)     : (T0.y + 2 * t))     : -1;
  const int src_r1 = (2 * t + 1 < T0.z) ? (kByToken ? (R.sorted[T0.y + 2 * t + 1] / topk) : (T0.y + 2 * t + 1)) : -1;
  float facc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  dec8_u2_s2_kloop<C, kByToken>(experts, T0, x_quads, x_scale_bm, M_in, K, bn, topk, R, smem, lane, warp, g, t, src_r0, src_r1, facc);
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  const ExpertDesc& E = experts[T.x];
  dec8_epilogue_v3(facc, reinterpret_cast<float*>(smem), Spec<C>::centre, x_wsum, src_r0, src_r1, T.y, T.z, bn * 128, N,
                   kByToken ? E.srow_gu : E.srow_down, kByToken ? E.os_gu : E.os_down,
                   kByToken ? E.unit_gu : E.unit_down, kByToken ? E.rot_out_gu : E.rot_out_down,
                   kByToken ? E.norm_out_gu : E.norm_out_down, warp, lane, g, t, y_bf16);
}

// -----------------------------------------------------------------------------
// v3 4-Warp 64x128 Prefill (shared K-loop + quarter-warp fwht16x8 epilogue)
//   kJOut=false: lb2q (0B spills across all 11 codes & Sw3 triplets)
//   kJOut=true : lb3_jout (j-outer/sub-inner -> 0B spills @ occ=3 on FQ4!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void p64_4w_epilogue_q8(
    float (&facc)[2][8][4], float* ep_y, const float* row_cws, int T_y, int T_z, int col0, int N,
    const float* s_row, const uint32_t* out_signs, float unit, int rot_out, float norm_out,
    int warp, int lane, int t_lane, int g_lane, __nv_bfloat16* __restrict__ y_bf16) {
  constexpr int EP = 132;
  const int q_row_off = lane >> 3, q_sub = lane & 7;
  uint32_t os_bits16 = 0u;
  if (rot_out > 1 && out_signs) {
    const int gc0 = col0 + 16 * q_sub;
    os_bits16 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFFFFu;
  }
  float sr0[2], sr8[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int o0 = col0 + (2 * warp + j) * 16 + g_lane;
    sr0[j] = __fmul_rn(__ldg(s_row + o0), unit);
    sr8[j] = __fmul_rn(__ldg(s_row + o0 + 8), unit);
  }
  auto flush_half = [&](int g_off) {
    if (8 * g_off >= T_z) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int lc0 = (2 * warp + j) * 16 + g_lane;
#pragma unroll
      for (int dg = 0; dg < 4; ++dg) {
        const int g = g_off + dg, lr0 = 8 * g + 2 * t_lane, lr1 = lr0 + 1;
        const float cws0 = row_cws[lr0], cws1 = row_cws[lr1];
        ep_y[(8 * dg + 2 * t_lane) * EP + lc0]         = __fmul_rn(__fsub_rn(facc[j][g][0], cws0), sr0[j]);
        ep_y[(8 * dg + 2 * t_lane) * EP + lc0 + 8]     = __fmul_rn(__fsub_rn(facc[j][g][2], cws0), sr8[j]);
        ep_y[(8 * dg + 2 * t_lane + 1) * EP + lc0]     = __fmul_rn(__fsub_rn(facc[j][g][1], cws1), sr0[j]);
        ep_y[(8 * dg + 2 * t_lane + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][g][3], cws1), sr8[j]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int r = pass * 16 + warp * 4 + q_row_off;
      const int lr_i = 8 * g_off + r;
      if (lr_i < T_z) {
        const float4* src4 = reinterpret_cast<const float4*>(ep_y + r * EP + 16 * q_sub);
        float4 f0 = src4[0], f1 = src4[1], f2 = src4[2], f3 = src4[3];
        float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                       f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        unrotate128_q8_f32(v, rot_out, norm_out, lane);
#pragma unroll
        for (int k = 0; k < 16; ++k) { if (os_bits16 & (1u << k)) v[k] = -v[k]; }
        uint4 pA, pB;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]),   b1 = __floats2bfloat162_rn(v[2], v[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]),   b3 = __floats2bfloat162_rn(v[6], v[7]);
        __nv_bfloat162 b4 = __floats2bfloat162_rn(v[8], v[9]),   b5 = __floats2bfloat162_rn(v[10], v[11]);
        __nv_bfloat162 b6 = __floats2bfloat162_rn(v[12], v[13]), b7 = __floats2bfloat162_rn(v[14], v[15]);
        pA.x = *reinterpret_cast<const uint32_t*>(&b0); pA.y = *reinterpret_cast<const uint32_t*>(&b1);
        pA.z = *reinterpret_cast<const uint32_t*>(&b2); pA.w = *reinterpret_cast<const uint32_t*>(&b3);
        pB.x = *reinterpret_cast<const uint32_t*>(&b4); pB.y = *reinterpret_cast<const uint32_t*>(&b5);
        pB.z = *reinterpret_cast<const uint32_t*>(&b6); pB.w = *reinterpret_cast<const uint32_t*>(&b7);
        uint4* dst4 = reinterpret_cast<uint4*>(y_bf16 + int64_t(T_y + lr_i) * N + col0 + 16 * q_sub);
        dst4[0] = pA; dst4[1] = pB;
      }
    }
    __syncthreads();
  };
  flush_half(0);
  flush_half(4);
}

template <int C, bool kByToken, bool kJOut>
__device__ __forceinline__ void p64_4w_kloop(
    const ExpertDesc* __restrict__ experts, int4 T0, const int* src_rows,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm,
    int M_in, int K, int bn, unsigned char* smem_raw,
    int tid, int lane, int warp, int t_lane, float (&facc)[2][8][4]) {
  using S = Spec<C>;
  constexpr int W = S::words, BM = 64;
  constexpr uint32_t Q_X = BM * 64u, Q_W = 8u * W * 16u;
  constexpr uint32_t STAGE_X = 2u * Q_X, STAGE_W = 2u * Q_W, STAGE_SC = BM * 4u;
  constexpr uint32_t STAGE_B = STAGE_X + STAGE_W + STAGE_SC;
  constexpr int kAccBias = 0x4B400000;
  const int n_quads = K >> 6, n_blks = K >> 7;
  const uint32_t smem_stage = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  CodeRegs<C, false> cr(lane);

  const int lr = lane & 7, lv = (lane >> 3) & 1, b_swz = (lr >> 1) & 3;
  const uint32_t b_row_off = lr * 64u + (lane >> 4) * 512u;
  const uint32_t vec0 = static_cast<uint32_t>(((0 + lv) ^ b_swz) * 16u);
  const uint32_t vec1 = static_cast<uint32_t>(((2 + lv) ^ b_swz) * 16u);
  const int xr0 = tid >> 2, xr1 = xr0 + 32, xc4 = tid & 3;
  const int sr0 = src_rows[xr0], sr1 = src_rows[xr1];
  const int8_t* xp0 = (sr0 >= 0) ? (x_row + int64_t(sr0) * K + xc4 * 16) : nullptr;
  const int8_t* xp1 = (sr1 >= 0) ? (x_row + int64_t(sr1) * K + xc4 * 16) : nullptr;
  const uint32_t x_off0 = xr0 * 64u + ((xc4 ^ (((xr0 & 7) >> 1) & 3)) * 16u);
  const uint32_t x_off1 = x_off0 + 2048u;
  const int sc_sr = (tid < 64) ? src_rows[tid] : -1;

  const uint4* w_hyb = kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down;
  const uint4* w_ptr = w_hyb + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  const uint32_t w_dst_off = STAGE_X + (2 * warp) * W * 16u + 16u * lane;

  auto issue_blk = [&](int stg, int blk_idx) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
    if (xp0) { cp_async16(sbase + x_off0, xp0); cp_async16(sbase + Q_X + x_off0, xp0 + 64); xp0 += 128; }
    if (xp1) { cp_async16(sbase + x_off1, xp1); cp_async16(sbase + Q_X + x_off1, xp1 + 64); xp1 += 128; }
    cp_async_tile_lane<W>(sbase + w_dst_off, w_ptr, lane);
    cp_async_tile_lane<W>(sbase + w_dst_off + W * 16u, w_ptr + W, lane);
    cp_async_tile_lane<W>(sbase + w_dst_off + Q_W, w_ptr + 8 * W, lane);
    cp_async_tile_lane<W>(sbase + w_dst_off + Q_W + W * 16u, w_ptr + 9 * W, lane);
    w_ptr += 16 * W;
    if (tid < 64) {
      const float* psc = (sc_sr >= 0) ? (x_scale_bm + int64_t(blk_idx) * M_in + sc_sr) : x_scale_bm;
      cp_async4_ca(sbase + STAGE_X + STAGE_W + 4u * tid, psc, sc_sr >= 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  issue_blk(0, 0);
  const int tile_rows = T0.z;

  auto run_kloop = [&](auto kg_tag) {
    constexpr int KGE = decltype(kg_tag)::value;
    if constexpr (!kJOut) {
      int acc[2][KGE][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) for (int g = 0; g < KGE; ++g) for (int i = 0; i < 4; ++i) acc[j][g][i] = kAccBias;
#pragma unroll 1
      for (int blk = 0; blk < n_blks; ++blk) {
        const int cur = blk & 1, nxt = blk + 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (nxt < n_blks) issue_blk(nxt & 1, nxt); else asm volatile("cp.async.commit_group;" ::: "memory");
        const uint32_t sbase = smem_stage + cur * STAGE_B;
        const uint32_t sc_base = sbase + STAGE_X + STAGE_W + 8u * t_lane;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const uint32_t b_base = sbase + sub * Q_X + b_row_off;
          const uint32_t w_sub = sbase + STAGE_X + sub * Q_W + (2 * warp) * W * 16u;
          uint32_t a[2][4], b_cur[4], b_nxt[4];
          cr.template decode_half_u2<0>(w_sub, a[0], lane);
          cr.template decode_half_u2<0>(w_sub + W * 16u, a[1], lane);
          ldmatrix4(b_base + vec0, b_cur);
#pragma unroll
          for (int g = 0; g < KGE; g += 2) {
            if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec0, b_nxt);
            else             ldmatrix4(b_base + vec1, b_nxt);
#pragma unroll
            for (int j = 0; j < 2; ++j) { mma_u8s8(acc[j][g], a[j], b_cur[0], b_cur[1]); mma_u8s8(acc[j][g + 1], a[j], b_cur[2], b_cur[3]); }
            b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3];
          }
          cr.template decode_half_u2<1>(w_sub, a[0], lane);
          cr.template decode_half_u2<1>(w_sub + W * 16u, a[1], lane);
#pragma unroll
          for (int g = 0; g < KGE; g += 2) {
            if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec1, b_nxt);
            float2 s0{}, s1{};
            if (sub == 1) { s0 = ld_shared_f2(sc_base + uint32_t(g) * 32u); s1 = ld_shared_f2(sc_base + uint32_t(g + 1) * 32u); }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              mma_u8s8(acc[j][g], a[j], b_cur[0], b_cur[1]); mma_u8s8(acc[j][g + 1], a[j], b_cur[2], b_cur[3]);
              if (sub == 1) {
                facc[j][g][0]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][0]),   12582912.0f), s0.x, facc[j][g][0]);
                facc[j][g][1]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][1]),   12582912.0f), s0.y, facc[j][g][1]);
                facc[j][g][2]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][2]),   12582912.0f), s0.x, facc[j][g][2]);
                facc[j][g][3]   = fmaf(__fsub_rn(__int_as_float(acc[j][g][3]),   12582912.0f), s0.y, facc[j][g][3]);
                facc[j][g+1][0] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][0]), 12582912.0f), s1.x, facc[j][g+1][0]);
                facc[j][g+1][1] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][1]), 12582912.0f), s1.y, facc[j][g+1][1]);
                facc[j][g+1][2] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][2]), 12582912.0f), s1.x, facc[j][g+1][2]);
                facc[j][g+1][3] = fmaf(__fsub_rn(__int_as_float(acc[j][g+1][3]), 12582912.0f), s1.y, facc[j][g+1][3]);
                acc[j][g][0] = acc[j][g][1] = acc[j][g][2] = acc[j][g][3] = kAccBias;
                acc[j][g+1][0] = acc[j][g+1][1] = acc[j][g+1][2] = acc[j][g+1][3] = kAccBias;
              }
            }
            if (g + 2 < KGE) { b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3]; }
          }
        }
      }
    } else {
#pragma unroll 1
      for (int blk = 0; blk < n_blks; ++blk) {
        const int cur = blk & 1, nxt = blk + 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (nxt < n_blks) issue_blk(nxt & 1, nxt); else asm volatile("cp.async.commit_group;" ::: "memory");
        const uint32_t sbase = smem_stage + cur * STAGE_B;
        const uint32_t sc_base = sbase + STAGE_X + STAGE_W + 8u * t_lane;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          int acc[KGE][4];
#pragma unroll
          for (int g = 0; g < KGE; ++g) { acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = kAccBias; }
          const uint32_t w_j = sbase + STAGE_X + (2 * warp + j) * W * 16u;
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const uint32_t b_base = sbase + sub * Q_X + b_row_off;
            const uint32_t w_sub = w_j + sub * Q_W;
            uint32_t a[4], b_cur[4], b_nxt[4];
            cr.template decode_half_u2<0>(w_sub, a, lane);
            ldmatrix4(b_base + vec0, b_cur);
#pragma unroll
            for (int g = 0; g < KGE; g += 2) {
              if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec0, b_nxt);
              else             ldmatrix4(b_base + vec1, b_nxt);
              mma_u8s8(acc[g], a, b_cur[0], b_cur[1]);
              mma_u8s8(acc[g + 1], a, b_cur[2], b_cur[3]);
              b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3];
            }
            cr.template decode_half_u2<1>(w_sub, a, lane);
#pragma unroll
            for (int g = 0; g < KGE; g += 2) {
              if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec1, b_nxt);
              float2 s0{}, s1{};
              if (sub == 1) { s0 = ld_shared_f2(sc_base + uint32_t(g) * 32u); s1 = ld_shared_f2(sc_base + uint32_t(g + 1) * 32u); }
              mma_u8s8(acc[g], a, b_cur[0], b_cur[1]);
              mma_u8s8(acc[g + 1], a, b_cur[2], b_cur[3]);
              if (sub == 1) {
                facc[j][g][0]   = fmaf(__fsub_rn(__int_as_float(acc[g][0]),   12582912.0f), s0.x, facc[j][g][0]);
                facc[j][g][1]   = fmaf(__fsub_rn(__int_as_float(acc[g][1]),   12582912.0f), s0.y, facc[j][g][1]);
                facc[j][g][2]   = fmaf(__fsub_rn(__int_as_float(acc[g][2]),   12582912.0f), s0.x, facc[j][g][2]);
                facc[j][g][3]   = fmaf(__fsub_rn(__int_as_float(acc[g][3]),   12582912.0f), s0.y, facc[j][g][3]);
                facc[j][g+1][0] = fmaf(__fsub_rn(__int_as_float(acc[g+1][0]), 12582912.0f), s1.x, facc[j][g+1][0]);
                facc[j][g+1][1] = fmaf(__fsub_rn(__int_as_float(acc[g+1][1]), 12582912.0f), s1.y, facc[j][g+1][1]);
                facc[j][g+1][2] = fmaf(__fsub_rn(__int_as_float(acc[g+1][2]), 12582912.0f), s1.x, facc[j][g+1][2]);
                facc[j][g+1][3] = fmaf(__fsub_rn(__int_as_float(acc[g+1][3]), 12582912.0f), s1.y, facc[j][g+1][3]);
              }
              if (g + 2 < KGE) { b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3]; }
            }
          }
        }
      }
    }
  };
  if (tile_rows <= 16)      run_kloop(std::integral_constant<int, 2>{});
  else if (tile_rows <= 32) run_kloop(std::integral_constant<int, 4>{});
  else if (tile_rows <= 48) run_kloop(std::integral_constant<int, 6>{});
  else                      run_kloop(std::integral_constant<int, 8>{});
}

template <int C, bool kByToken, int MIN_CTAS, bool kJOut>
__global__ void __launch_bounds__(128, MIN_CTAS) pref_k128_4w_gen(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_offset, int tile_count_idx,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int local_tile = blockIdx.y;
  if (local_tile >= R.counts[tile_count_idx]) return;
  const int tile_idx = tile_offset + local_tile;
  const int4 T0 = R.tiles[tile_idx];
  const int bn = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t_lane = lane & 3, g_lane = lane >> 2;
  __shared__ int src_rows[64];
  __shared__ float row_cws[64];
  if (tid < 64) {
    const int sr = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
    src_rows[tid] = sr;
    row_cws[tid] = (sr >= 0) ? __fmul_rn(Spec<C>::centre, __ldg(x_wsum + sr)) : 0.f;
  }
  __syncthreads();
  float facc[2][8][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 8; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;
  p64_4w_kloop<C, kByToken, kJOut>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, bn, smem_raw, tid, lane, warp, t_lane, facc);
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  const ExpertDesc& E = experts[T.x];
  p64_4w_epilogue_q8(facc, reinterpret_cast<float*>(smem_raw), row_cws, T.y, T.z, bn * 128, N,
                     kByToken ? E.srow_gu : E.srow_down, kByToken ? E.os_gu : E.os_down,
                     kByToken ? E.unit_gu : E.unit_down, kByToken ? E.rot_out_gu : E.rot_out_down,
                     kByToken ? E.norm_out_gu : E.norm_out_down, warp, lane, t_lane, g_lane, y_bf16);
}

}  // namespace fitq2_moe
