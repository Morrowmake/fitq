#pragma once
// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 Ampere Dense GEMM Suite (ALL 11 V=4 codes: fq1p75..fq6 + plain8)
//
// Covers 128-aligned dense GEMM shapes across M=1..4096 (decode and prefill tiles).
//
// Four specialized paths (all normative IEEE-754 __fadd_rn/__fsub_rn/__fmul_rn, no --use_fast_math):
//   1. dense_dec_bn64_sk<C, kBM, kK128> : BM in {8, 16}, BN=64 (4 warps x 1 tile), deterministic split-K -> FP32 workspace
//   2. dense_dec_bn128<C, kBM, kK128>   : BM in {8, 16}, BN=128 (4 warps x 2 tiles), fused epilogue (split_k=1) or split-K
//   3. dense_pref_k128<C, KG, TPW, kSK> : p32x128 (KG=4,TPW=1), p32x256 (KG=4,TPW=2), p64x128 (KG=8,TPW=1, decode_half_u2)
//      with optional deterministic split-K for medium-M (M=32..192) on skinny-N shapes!
//   4. dense_sk_reduce_epilogue         : 1 warp per (row, col128) deterministic 0..SK-1 sum + centre*wsum + srow*unit + unrotate128 + out_signs + BF16

#include <string>
#include "fitq2_moe_common.cuh"

using namespace fitq2;
using namespace fitq2_moe;

namespace fitq2_dense {

// -----------------------------------------------------------------------------
// Deterministic Split-K Reduction + FITQ 2.0 Epilogue
// Grid: (N / 128, M), Block: 32 threads (1 warp per (row, col128))
// Or 4 warps/CTA = 128 threads for higher SM occupancy: Grid (N / 128, (M + 3) / 4)
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(128) dense_sk_reduce_epilogue(
    const float* __restrict__ partial,  // [split_k, M, N]
    const float* __restrict__ x_wsum,   // [M]
    const float* __restrict__ s_row,    // [N]
    const uint32_t* __restrict__ out_signs,
    float centre, float unit, int rot_out, float norm_out,
    int M, int N, int split_k, __nv_bfloat16* __restrict__ y_bf16) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row = blockIdx.y * 4 + warp;
  if (row >= M) return;
  const int col0 = blockIdx.x * 128;
  const int c4 = col0 + 4 * lane;
  const int64_t plane_stride = int64_t(M) * N;
  const int64_t off0 = int64_t(row) * N + c4;

  float v[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < split_k; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(partial + int64_t(s) * plane_stride + off0);
    v[0] = __fadd_rn(v[0], p.x);
    v[1] = __fadd_rn(v[1], p.y);
    v[2] = __fadd_rn(v[2], p.z);
    v[3] = __fadd_rn(v[3], p.w);
  }
  const float cws = __fmul_rn(centre, __ldg(x_wsum + row));
  const float4 sr = *reinterpret_cast<const float4*>(s_row + c4);
  v[0] = __fmul_rn(__fsub_rn(v[0], cws), __fmul_rn(sr.x, unit));
  v[1] = __fmul_rn(__fsub_rn(v[1], cws), __fmul_rn(sr.y, unit));
  v[2] = __fmul_rn(__fsub_rn(v[2], cws), __fmul_rn(sr.z, unit));
  v[3] = __fmul_rn(__fsub_rn(v[3], cws), __fmul_rn(sr.w, unit));

  unrotate128_contig_f32(v, rot_out, norm_out, lane);
  if (rot_out > 1 && out_signs) {
    const uint32_t os4 = (__ldg(out_signs + (c4 >> 5)) >> (c4 & 31)) & 0xFu;
    if (os4 & 1u) v[0] = -v[0];
    if (os4 & 2u) v[1] = -v[1];
    if (os4 & 4u) v[2] = -v[2];
    if (os4 & 8u) v[3] = -v[3];
  }
  __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
  __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
  uint2 pack;
  pack.x = *reinterpret_cast<const uint32_t*>(&p0);
  pack.y = *reinterpret_cast<const uint32_t*>(&p1);
  *reinterpret_cast<uint2*>(y_bf16 + int64_t(row) * N + c4) = pack;
}

// -----------------------------------------------------------------------------
// Kernel 1: Dense Decode BN=64 (4 warps x 1 N-tile of 16 cols), BM in {8, 16}
// Designed for split_k >= 2 (writes raw FP32 partial [sk, M, N]) OR rot_out == 1.
// Tiny SMEM (8 KiB for fq4!), 1 decode_quad per K-quad, 2x weight reuse at BM=16!
// Grid: (N / 64, ceil(M / BM), split_k), Block: 128
// -----------------------------------------------------------------------------
template <int C, int kBM, bool kK128>
__global__ void __launch_bounds__(128, kK128 ? 5 : 6) dense_dec_bn64_sk_kernel(
    const uint4* __restrict__ w_hyb,   // [N/128, K/64, 8, W] (exact same hybrid layout as MoE!)
    const uint4* __restrict__ x_quads, // [M, K/64, 4]
    const float* __restrict__ x_scale_bm, // [K/128, M]
    int M, int N, int K, int split_k, float* __restrict__ partial) {
  static_assert(kBM == 8 || kBM == 16);
  constexpr int MG = kBM / 8;  // 1 or 2
  using S = Spec<C>;
  constexpr int W = S::words, kAccBias = 0x4B400000;
  constexpr int STAGES = kK128 ? 3 : ((W > 48) ? 3 : 4);
  constexpr int QPS = kK128 ? 2 : 1;
  constexpr uint32_t WBUF_B = QPS * W * 16u;
  extern __shared__ __align__(16) unsigned char smem[];

  const int bn64 = blockIdx.x, bm = blockIdx.y, sk = blockIdx.z;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3, n_quads = K >> 6, n_blks = K >> 7;
  const int blk0 = (n_blks * sk) / split_k;
  const int blk1 = (n_blks * (sk + 1)) / split_k;
  const int n_my_blks = blk1 - blk0;
  if (n_my_blks <= 0) return;

  // Hybrid layout stores 8 N-tiles per bn128; bn64 picks lower 4 (warp 0..3) or upper 4 (warp 4..7)!
  const int bn128 = bn64 >> 1, half_n = bn64 & 1;
  const int row0 = bm * kBM;
  const uint4* xrow0 = (row0 + g < M) ? (x_quads + int64_t(row0 + g) * n_quads * 4 + t) : nullptr;
  const uint4* xrow1 = (kBM == 16 && row0 + 8 + g < M) ? (x_quads + int64_t(row0 + 8 + g) * n_quads * 4 + t) : nullptr;
  const uint4* wptr = w_hyb + ((int64_t(bn128) * n_quads + 2 * blk0) * 8 + half_n * 4 + warp) * W + lane;
  constexpr int W_STEP = 8 * W;

  CodeRegs<C, true> cr(lane);
  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * (STAGES * WBUF_B);
  int acc[MG][4]; float facc[MG][4];
#pragma unroll
  for (int m = 0; m < MG; ++m) for (int i = 0; i < 4; ++i) { acc[m][i] = kAccBias; facc[m][i] = 0.f; }
  const uint4 zero = make_uint4(0, 0, 0, 0);

  if constexpr (kK128) {
    auto issue_blk = [&](int stg) {
      const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
      cp_async_tile_lane<W>(dst, wptr, lane);
      cp_async_tile_lane<W>(dst + W * 16u, wptr + W_STEP, lane);
      wptr += 2 * W_STEP;
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int s = 0; s < 2; ++s) { if (s < n_my_blks) issue_blk(s); else asm volatile("cp.async.commit_group;" ::: "memory"); }
    int cur = 0;
#pragma unroll 1
    for (int b = 0; b < n_my_blks; ++b) {
      const int blk = blk0 + b;
      const int nxt = b + 2, nxt_s = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
      if (nxt < n_my_blks) issue_blk(nxt_s); else asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 2;" ::: "memory");
      __syncwarp();
      const uint32_t cb0 = wbase + cur * WBUF_B;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int q = 2 * blk + sub;
        uint32_t a0[4], a1[4];
        cr.decode_quad(cb0 + sub * W * 16u, a0, a1, lane);
        const uint4 xq0 = xrow0 ? xrow0[4 * q] : zero;
        mma_u8s8(acc[0], a0, xq0.x, xq0.y); mma_u8s8(acc[0], a1, xq0.z, xq0.w);
        if constexpr (MG == 2) {
          const uint4 xq1 = xrow1 ? xrow1[4 * q] : zero;
          mma_u8s8(acc[1], a0, xq1.x, xq1.y); mma_u8s8(acc[1], a1, xq1.z, xq1.w);
        }
      }
#pragma unroll
      for (int m = 0; m < MG; ++m) {
        const int r0 = row0 + 8 * m + 2 * t, r1 = r0 + 1;
        const float sc0 = (r0 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r0) : 0.f;
        const float sc1 = (r1 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r1) : 0.f;
        facc[m][0] = fmaf(__fsub_rn(__int_as_float(acc[m][0]), 12582912.0f), sc0, facc[m][0]);
        facc[m][1] = fmaf(__fsub_rn(__int_as_float(acc[m][1]), 12582912.0f), sc1, facc[m][1]);
        facc[m][2] = fmaf(__fsub_rn(__int_as_float(acc[m][2]), 12582912.0f), sc0, facc[m][2]);
        facc[m][3] = fmaf(__fsub_rn(__int_as_float(acc[m][3]), 12582912.0f), sc1, facc[m][3]);
        acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = kAccBias;
      }
      cur = (cur == 2) ? 0 : (cur + 1);
    }
  } else if constexpr (STAGES == 4) {
    const int n_my_q = 2 * n_my_blks;
    auto issue_q = [&](int stg) {
      cp_async_tile_lane<W>(wbase + stg * WBUF_B + 16u * lane, wptr, lane);
      wptr += W_STEP;
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int s = 0; s < 3; ++s) { if (s < n_my_q) issue_q(s); else asm volatile("cp.async.commit_group;" ::: "memory"); }
    auto step_q = [&](int qi, bool do_fold, int blk) {
      const int cur = qi & 3, nxt = qi + 3, q = 2 * blk0 + qi;
      if (nxt < n_my_q) issue_q(nxt & 3); else asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 3;" ::: "memory");
      __syncwarp();
      uint32_t a0[4], a1[4];
      cr.decode_quad(wbase + cur * WBUF_B, a0, a1, lane);
      const uint4 xq0 = xrow0 ? xrow0[4 * q] : zero;
      mma_u8s8(acc[0], a0, xq0.x, xq0.y); mma_u8s8(acc[0], a1, xq0.z, xq0.w);
      if constexpr (MG == 2) {
        const uint4 xq1 = xrow1 ? xrow1[4 * q] : zero;
        mma_u8s8(acc[1], a0, xq1.x, xq1.y); mma_u8s8(acc[1], a1, xq1.z, xq1.w);
      }
      if (do_fold) {
#pragma unroll
        for (int m = 0; m < MG; ++m) {
          const int r0 = row0 + 8 * m + 2 * t, r1 = r0 + 1;
          const float sc0 = (r0 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r0) : 0.f;
          const float sc1 = (r1 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r1) : 0.f;
          facc[m][0] = fmaf(__fsub_rn(__int_as_float(acc[m][0]), 12582912.0f), sc0, facc[m][0]);
          facc[m][1] = fmaf(__fsub_rn(__int_as_float(acc[m][1]), 12582912.0f), sc1, facc[m][1]);
          facc[m][2] = fmaf(__fsub_rn(__int_as_float(acc[m][2]), 12582912.0f), sc0, facc[m][2]);
          facc[m][3] = fmaf(__fsub_rn(__int_as_float(acc[m][3]), 12582912.0f), sc1, facc[m][3]);
          acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = kAccBias;
        }
      }
    };
#pragma unroll 1
    for (int b = 0; b < n_my_blks; ++b) { step_q(2 * b, false, blk0 + b); step_q(2 * b + 1, true, blk0 + b); }
  } else {
    const int n_my_q = 2 * n_my_blks;
    auto issue_q = [&](int stg) {
      cp_async_tile_lane<W>(wbase + stg * WBUF_B + 16u * lane, wptr, lane);
      wptr += W_STEP;
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int s = 0; s < 2; ++s) { if (s < n_my_q) issue_q(s); else asm volatile("cp.async.commit_group;" ::: "memory"); }
    int cur = 0;
    auto step_q = [&](int qi, bool do_fold, int blk) {
      const int nxt = qi + 2, nxt_s = (cur + 2 >= 3) ? (cur - 1) : (cur + 2), q = 2 * blk0 + qi;
      if (nxt < n_my_q) issue_q(nxt_s); else asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 2;" ::: "memory");
      __syncwarp();
      uint32_t a0[4], a1[4];
      cr.decode_quad(wbase + cur * WBUF_B, a0, a1, lane);
      const uint4 xq0 = xrow0 ? xrow0[4 * q] : zero;
      mma_u8s8(acc[0], a0, xq0.x, xq0.y); mma_u8s8(acc[0], a1, xq0.z, xq0.w);
      if constexpr (MG == 2) {
        const uint4 xq1 = xrow1 ? xrow1[4 * q] : zero;
        mma_u8s8(acc[1], a0, xq1.x, xq1.y); mma_u8s8(acc[1], a1, xq1.z, xq1.w);
      }
      if (do_fold) {
#pragma unroll
        for (int m = 0; m < MG; ++m) {
          const int r0 = row0 + 8 * m + 2 * t, r1 = r0 + 1;
          const float sc0 = (r0 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r0) : 0.f;
          const float sc1 = (r1 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r1) : 0.f;
          facc[m][0] = fmaf(__fsub_rn(__int_as_float(acc[m][0]), 12582912.0f), sc0, facc[m][0]);
          facc[m][1] = fmaf(__fsub_rn(__int_as_float(acc[m][1]), 12582912.0f), sc1, facc[m][1]);
          facc[m][2] = fmaf(__fsub_rn(__int_as_float(acc[m][2]), 12582912.0f), sc0, facc[m][2]);
          facc[m][3] = fmaf(__fsub_rn(__int_as_float(acc[m][3]), 12582912.0f), sc1, facc[m][3]);
          acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = kAccBias;
        }
      }
      cur = (cur == 2) ? 0 : (cur + 1);
    };
#pragma unroll 1
    for (int b = 0; b < n_my_blks; ++b) { step_q(2 * b, false, blk0 + b); step_q(2 * b + 1, true, blk0 + b); }
  }

  asm volatile("cp.async.wait_all;" ::: "memory");
  // Store raw FP32 partial [sk, M, N] via coalesced SMEM transpose (64 floats = 16 float4 per row)
  __syncthreads();
  constexpr int EP = 68;
  float* ep = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int m = 0; m < MG; ++m) {
    const int lc0 = warp * 16 + g;
    ep[(8 * m + 2 * t) * EP + lc0]         = facc[m][0];
    ep[(8 * m + 2 * t) * EP + lc0 + 8]     = facc[m][2];
    ep[(8 * m + 2 * t + 1) * EP + lc0]     = facc[m][1];
    ep[(8 * m + 2 * t + 1) * EP + lc0 + 8] = facc[m][3];
  }
  __syncthreads();
  const int64_t plane_base = int64_t(sk) * M * N;
  const int col0 = bn64 * 64;
  // 16 float4s per row; 128 threads write 8 rows in parallel!
  const int wr = threadIdx.x >> 4, wc4 = threadIdx.x & 15;
  for (int r = wr; r < kBM; r += 8) {
    if (row0 + r < M) {
      *reinterpret_cast<float4*>(partial + plane_base + int64_t(row0 + r) * N + col0 + 4 * wc4) =
          *reinterpret_cast<const float4*>(ep + r * EP + 4 * wc4);
    }
  }
}

// -----------------------------------------------------------------------------
// Kernel 2: Dense Decode BN=128, BM in {8, 16}, split_k=1 fused epilogue (zero workspace!)
// Grid: (N / 128, ceil(M / BM)), Block: 128
// -----------------------------------------------------------------------------
template <int C, int kBM, bool kK128>
__global__ void __launch_bounds__(128, kK128 ? 4 : 5) dense_dec_bn128_kernel(
    const uint4* __restrict__ w_hyb,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    const float* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float unit, int rot_out, float norm_out, int M, int N, int K, __nv_bfloat16* __restrict__ y_bf16) {
  static_assert(kBM == 8 || kBM == 16);
  constexpr int MG = kBM / 8;
  using S = Spec<C>;
  constexpr int W = S::words, kAccBias = 0x4B400000;
  constexpr int STAGES = kK128 ? 3 : ((W > 48) ? 3 : 4);
  constexpr int QPS = kK128 ? 2 : 1;
  constexpr uint32_t WBUF_B = 2u * QPS * W * 16u;
  extern __shared__ __align__(16) unsigned char smem[];

  const int bn = blockIdx.x, bm = blockIdx.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3, n_quads = K >> 6, n_blks = K >> 7;
  const int row0 = bm * kBM;
  const uint4* xrow0 = (row0 + g < M) ? (x_quads + int64_t(row0 + g) * n_quads * 4 + t) : nullptr;
  const uint4* xrow1 = (kBM == 16 && row0 + 8 + g < M) ? (x_quads + int64_t(row0 + 8 + g) * n_quads * 4 + t) : nullptr;
  const uint4* wptr = w_hyb + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  constexpr int W_STEP = 8 * W;

  CodeRegs<C, true> cr(lane);
  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * (STAGES * WBUF_B);
  int acc[2][MG][4]; float facc[2][MG][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int m = 0; m < MG; ++m) for (int i = 0; i < 4; ++i) { acc[j][m][i] = kAccBias; facc[j][m][i] = 0.f; }
  const uint4 zero = make_uint4(0, 0, 0, 0);

  if constexpr (kK128) {
    auto issue_blk = [&](int stg) {
      const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
      cp_async_tile_lane<W>(dst + 0u * W * 16u, wptr, lane);
      cp_async_tile_lane<W>(dst + 1u * W * 16u, wptr + W, lane);
      cp_async_tile_lane<W>(dst + 2u * W * 16u, wptr + W_STEP, lane);
      cp_async_tile_lane<W>(dst + 3u * W * 16u, wptr + W_STEP + W, lane);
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
      const uint32_t cb0 = wbase + cur * WBUF_B;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int q = 2 * blk + sub;
        const uint4 xq0 = xrow0 ? xrow0[4 * q] : zero;
        const uint4 xq1 = (MG == 2 && xrow1) ? xrow1[4 * q] : zero;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t a0[4], a1[4];
          cr.decode_quad(cb0 + (sub * 2 + j) * W * 16u, a0, a1, lane);
          mma_u8s8(acc[j][0], a0, xq0.x, xq0.y); mma_u8s8(acc[j][0], a1, xq0.z, xq0.w);
          if constexpr (MG == 2) { mma_u8s8(acc[j][1], a0, xq1.x, xq1.y); mma_u8s8(acc[j][1], a1, xq1.z, xq1.w); }
        }
      }
#pragma unroll
      for (int m = 0; m < MG; ++m) {
        const int r0 = row0 + 8 * m + 2 * t, r1 = r0 + 1;
        const float sc0 = (r0 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r0) : 0.f;
        const float sc1 = (r1 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r1) : 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          facc[j][m][0] = fmaf(__fsub_rn(__int_as_float(acc[j][m][0]), 12582912.0f), sc0, facc[j][m][0]);
          facc[j][m][1] = fmaf(__fsub_rn(__int_as_float(acc[j][m][1]), 12582912.0f), sc1, facc[j][m][1]);
          facc[j][m][2] = fmaf(__fsub_rn(__int_as_float(acc[j][m][2]), 12582912.0f), sc0, facc[j][m][2]);
          facc[j][m][3] = fmaf(__fsub_rn(__int_as_float(acc[j][m][3]), 12582912.0f), sc1, facc[j][m][3]);
          acc[j][m][0] = acc[j][m][1] = acc[j][m][2] = acc[j][m][3] = kAccBias;
        }
      }
      cur = (cur == 2) ? 0 : (cur + 1);
    }
  } else {
    constexpr int NS = STAGES;
    auto issue_q = [&](int stg) {
      const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
      cp_async_tile_lane<W>(dst, wptr, lane);
      cp_async_tile_lane<W>(dst + W * 16u, wptr + W, lane);
      wptr += W_STEP;
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) { if (s < n_quads) issue_q(s); else asm volatile("cp.async.commit_group;" ::: "memory"); }
    int cur = 0;
    auto step_q = [&](int q, bool do_fold, int blk) {
      const int nxt = q + (NS - 1);
      const int nxt_s = (NS == 4) ? (nxt & 3) : ((cur + 2 >= 3) ? (cur - 1) : (cur + 2));
      if (nxt < n_quads) issue_q(nxt_s); else asm volatile("cp.async.commit_group;" ::: "memory");
      if constexpr (NS == 4) asm volatile("cp.async.wait_group 3;" ::: "memory");
      else                   asm volatile("cp.async.wait_group 2;" ::: "memory");
      __syncwarp();
      const uint32_t cb0 = wbase + cur * WBUF_B;
      const uint4 xq0 = xrow0 ? xrow0[4 * q] : zero;
      const uint4 xq1 = (MG == 2 && xrow1) ? xrow1[4 * q] : zero;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t a0[4], a1[4];
        cr.decode_quad(cb0 + j * W * 16u, a0, a1, lane);
        mma_u8s8(acc[j][0], a0, xq0.x, xq0.y); mma_u8s8(acc[j][0], a1, xq0.z, xq0.w);
        if constexpr (MG == 2) { mma_u8s8(acc[j][1], a0, xq1.x, xq1.y); mma_u8s8(acc[j][1], a1, xq1.z, xq1.w); }
      }
      if (do_fold) {
#pragma unroll
        for (int m = 0; m < MG; ++m) {
          const int r0 = row0 + 8 * m + 2 * t, r1 = r0 + 1;
          const float sc0 = (r0 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r0) : 0.f;
          const float sc1 = (r1 < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r1) : 0.f;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            facc[j][m][0] = fmaf(__fsub_rn(__int_as_float(acc[j][m][0]), 12582912.0f), sc0, facc[j][m][0]);
            facc[j][m][1] = fmaf(__fsub_rn(__int_as_float(acc[j][m][1]), 12582912.0f), sc1, facc[j][m][1]);
            facc[j][m][2] = fmaf(__fsub_rn(__int_as_float(acc[j][m][2]), 12582912.0f), sc0, facc[j][m][2]);
            facc[j][m][3] = fmaf(__fsub_rn(__int_as_float(acc[j][m][3]), 12582912.0f), sc1, facc[j][m][3]);
            acc[j][m][0] = acc[j][m][1] = acc[j][m][2] = acc[j][m][3] = kAccBias;
          }
        }
      }
      cur = (NS == 4) ? ((cur + 1) & 3) : ((cur == 2) ? 0 : (cur + 1));
    };
#pragma unroll 1
    for (int blk = 0; blk < n_blks; ++blk) { step_q(2 * blk, false, blk); step_q(2 * blk + 1, true, blk); }
  }

  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int col0 = bn * 128;
  constexpr int EP = 132;
  float* ep_y = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int m = 0; m < MG; ++m) {
    const int r0 = row0 + 8 * m + 2 * t, r1 = r0 + 1;
    const float cws0 = (r0 < M) ? __fmul_rn(S::centre, __ldg(x_wsum + r0)) : 0.f;
    const float cws1 = (r1 < M) ? __fmul_rn(S::centre, __ldg(x_wsum + r1)) : 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int lc0 = (2 * warp + j) * 16 + g, o0 = col0 + lc0;
      const float sr0 = __fmul_rn(__ldg(s_row + o0), unit), sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
      if (r0 < M) { ep_y[(8 * m + 2 * t) * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][m][0], cws0), sr0); ep_y[(8 * m + 2 * t) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][m][2], cws0), sr8); }
      if (r1 < M) { ep_y[(8 * m + 2 * t + 1) * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][m][1], cws1), sr0); ep_y[(8 * m + 2 * t + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][m][3], cws1), sr8); }
    }
  }
  __syncthreads();
  const int valid_r = min(kBM, M - row0);
  for (int r = warp; r < valid_r; r += 4) {
    const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
    float v[4] = {vf.x, vf.y, vf.z, vf.w};
    unrotate128_contig_f32(v, rot_out, norm_out, lane);
    if (rot_out > 1 && out_signs) {
      const int gc0 = col0 + 4 * lane;
      const uint32_t os4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu;
      if (os4 & 1u) v[0] = -v[0]; if (os4 & 2u) v[1] = -v[1]; if (os4 & 4u) v[2] = -v[2]; if (os4 & 8u) v[3] = -v[3];
    }
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
    uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(y_bf16 + int64_t(row0 + r) * N + col0 + 4 * lane) = pack;
  }
}

// -----------------------------------------------------------------------------
// Kernel 3: Dense Prefill/Medium-M K128 (p32x128, p32x256, p64x128) with optional split-K!
// Direct contiguous x_row[row, k] (zero routing/gather indirection!).
// Grid: (N / (128*TPW), ceil(M / (8*KG)), split_k), Block: 256
// -----------------------------------------------------------------------------
template <int C, int KG, int TPW, bool kSplitK>
__global__ void __launch_bounds__(256, 2) dense_pref_k128_kernel(
    const uint4* __restrict__ w_hyb,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    const float* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float unit, int rot_out, float norm_out,
    int M, int N, int K, int split_k, float* __restrict__ partial, __nv_bfloat16* __restrict__ y_bf16) {
  using S = Spec<C>;
  constexpr int W = S::words, BM = 8 * KG, BN = 128 * TPW;
  constexpr uint32_t Q_X = BM * 64u, Q_W = 8u * TPW * W * 16u;
  constexpr uint32_t STAGE_X = 2u * Q_X, STAGE_W = 2u * Q_W, STAGE_SC = BM * 4u;
  constexpr uint32_t STAGE_B = STAGE_X + STAGE_W + STAGE_SC;
  constexpr int kAccBias = 0x4B400000;
  extern __shared__ __align__(16) unsigned char smem_raw[];

  const int bn_big = blockIdx.x, bm = blockIdx.y, sk = kSplitK ? blockIdx.z : 0;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t_lane = lane & 3, g_lane = lane >> 2, n_quads = K >> 6, n_blks = K >> 7;
  const int blk0 = kSplitK ? ((n_blks * sk) / split_k) : 0;
  const int blk1 = kSplitK ? ((n_blks * (sk + 1)) / split_k) : n_blks;
  const int n_my_blks = blk1 - blk0;
  if (n_my_blks <= 0) return;

  const int row0 = bm * BM;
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
  const int x_gr = row0 + xr;
  const int8_t* x_ptr = (xr < BM && x_gr < M) ? (x_row + int64_t(x_gr) * K + blk0 * 128 + xc4 * 16) : nullptr;
  const uint32_t x_smem_off = xr * 64u + ((xc4 ^ (((xr & 7) >> 1) & 3)) * 16u);
  const int sc_gr = (tid < BM && row0 + tid < M) ? (row0 + tid) : -1;

  const uint4* w_ptr0 = w_hyb + ((int64_t(bn_big * TPW) * n_quads + 2 * blk0) * 8 + warp) * W + lane;
  const int64_t w_bn_stride = int64_t(n_quads) * 8 * W;
  const uint32_t w_dst_off = STAGE_X + warp * W * 16u + 16u * lane;

  auto issue_next = [&](int stg, int blk_abs) {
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
      st_shared_f32(sbase + STAGE_X + STAGE_W + 4u * tid, (sc_gr >= 0) ? __ldg(x_scale_bm + int64_t(blk_abs) * M + sc_gr) : 0.f);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  issue_next(0, blk0);

#pragma unroll 1
  for (int b = 0; b < n_my_blks; ++b) {
    const int cur = b & 1, nxt = b + 1;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (nxt < n_my_blks) issue_next(nxt & 1, blk0 + nxt);
    else asm volatile("cp.async.commit_group;" ::: "memory");
    const uint32_t sbase = smem_stage + cur * STAGE_B;
    const uint32_t sc_base = sbase + STAGE_X + STAGE_W + 8u * t_lane;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t b_base = sbase + sub * Q_X + b_row_off;
      const uint32_t w_sub = sbase + STAGE_X + sub * Q_W;
      if constexpr (TPW == 1) {
        uint32_t a[4];
        cr.template decode_half_u2<0, false>(w_sub + warp * W * 16u, a, lane);
        uint32_t b_cur[4], b_nxt[4];
        ldmatrix4(b_base + vec0, b_cur);
#pragma unroll
        for (int g = 0; g < KG; g += 2) {
          if (g + 2 < KG) ldmatrix4(b_base + (g + 2) * 512u + vec0, b_nxt);
          else            ldmatrix4(b_base + vec1, b_nxt);
          mma_u8s8(acc[0][g], a, b_cur[0], b_cur[1]); mma_u8s8(acc[0][g + 1], a, b_cur[2], b_cur[3]);
          b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3];
        }
        cr.template decode_half_u2<1, false>(w_sub + warp * W * 16u, a, lane);
#pragma unroll
        for (int g = 0; g < KG; g += 2) {
          if (g + 2 < KG) ldmatrix4(b_base + (g + 2) * 512u + vec1, b_nxt);
          float2 s0{}, s1{};
          if (sub == 1) { s0 = ld_shared_f2(sc_base + uint32_t(g) * 32u); s1 = ld_shared_f2(sc_base + uint32_t(g + 1) * 32u); }
          mma_u8s8(acc[0][g], a, b_cur[0], b_cur[1]); mma_u8s8(acc[0][g + 1], a, b_cur[2], b_cur[3]);
          if (sub == 1) {
            facc[0][g][0]   = fmaf(__fsub_rn(__int_as_float(acc[0][g][0]),   12582912.0f), s0.x, facc[0][g][0]);
            facc[0][g][1]   = fmaf(__fsub_rn(__int_as_float(acc[0][g][1]),   12582912.0f), s0.y, facc[0][g][1]);
            facc[0][g][2]   = fmaf(__fsub_rn(__int_as_float(acc[0][g][2]),   12582912.0f), s0.x, facc[0][g][2]);
            facc[0][g][3]   = fmaf(__fsub_rn(__int_as_float(acc[0][g][3]),   12582912.0f), s0.y, facc[0][g][3]);
            facc[0][g+1][0] = fmaf(__fsub_rn(__int_as_float(acc[0][g+1][0]), 12582912.0f), s1.x, facc[0][g+1][0]);
            facc[0][g+1][1] = fmaf(__fsub_rn(__int_as_float(acc[0][g+1][1]), 12582912.0f), s1.y, facc[0][g+1][1]);
            facc[0][g+1][2] = fmaf(__fsub_rn(__int_as_float(acc[0][g+1][2]), 12582912.0f), s1.x, facc[0][g+1][2]);
            facc[0][g+1][3] = fmaf(__fsub_rn(__int_as_float(acc[0][g+1][3]), 12582912.0f), s1.y, facc[0][g+1][3]);
            acc[0][g][0] = acc[0][g][1] = acc[0][g][2] = acc[0][g][3] = kAccBias;
            acc[0][g+1][0] = acc[0][g+1][1] = acc[0][g+1][2] = acc[0][g+1][3] = kAccBias;
          }
          if (g + 2 < KG) { b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3]; }
        }
      } else {
        uint32_t a0[TPW][4], a1[TPW][4];
#pragma unroll
        for (int j = 0; j < TPW; ++j) cr.decode_quad(w_sub + (j * 8 + warp) * W * 16u, a0[j], a1[j], lane);
        uint32_t b_cur[4], b_nxt[4];
        ldmatrix4(b_base + vec0, b_cur);
#pragma unroll
        for (int g = 0; g < KG; g += 2) {
          if (g + 2 < KG) ldmatrix4(b_base + (g + 2) * 512u + vec0, b_nxt);
          else            ldmatrix4(b_base + vec1, b_nxt);
#pragma unroll
          for (int j = 0; j < TPW; ++j) { mma_u8s8(acc[j][g], a0[j], b_cur[0], b_cur[1]); mma_u8s8(acc[j][g + 1], a0[j], b_cur[2], b_cur[3]); }
          b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3];
        }
#pragma unroll
        for (int g = 0; g < KG; g += 2) {
          if (g + 2 < KG) ldmatrix4(b_base + (g + 2) * 512u + vec1, b_nxt);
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
          if (g + 2 < KG) { b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3]; }
        }
      }
    }
  }

  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int col0 = bn_big * BN;
  constexpr int EP = 132;
  float* ep_y = reinterpret_cast<float*>(smem_raw);
  const int valid_rows = min(BM, M - row0);

  if constexpr (kSplitK) {
    const int64_t plane_base = int64_t(sk) * M * N;
#pragma unroll
    for (int j = 0; j < TPW; ++j) {
      const int c0 = col0 + j * 128;
      auto flush_sk = [&](int g_off) {
        if (8 * g_off >= valid_rows) return;
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
          const int g = g_off + dg, lc0 = warp * 16 + g_lane;
          ep_y[(8 * dg + 2 * t_lane) * EP + lc0]         = facc[j][g][0];
          ep_y[(8 * dg + 2 * t_lane) * EP + lc0 + 8]     = facc[j][g][2];
          ep_y[(8 * dg + 2 * t_lane + 1) * EP + lc0]     = facc[j][g][1];
          ep_y[(8 * dg + 2 * t_lane + 1) * EP + lc0 + 8] = facc[j][g][3];
        }
        __syncthreads();
        for (int r = warp; r < 32; r += 8) {
          const int lr_i = 8 * g_off + r;
          if (lr_i < valid_rows) {
            *reinterpret_cast<float4*>(partial + plane_base + int64_t(row0 + lr_i) * N + c0 + 4 * lane) =
                *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
          }
        }
        __syncthreads();
      };
      flush_sk(0);
      if constexpr (KG > 4) flush_sk(4);
    }
  } else {
    __shared__ float row_cws[BM];
    if (tid < BM) row_cws[tid] = (row0 + tid < M) ? __fmul_rn(S::centre, __ldg(x_wsum + row0 + tid)) : 0.f;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < TPW; ++j) {
      const int c0 = col0 + j * 128, o0 = c0 + warp * 16 + g_lane;
      const float sr0 = __fmul_rn(__ldg(s_row + o0), unit), sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
      uint32_t os_bits4 = 0u;
      if (rot_out > 1 && out_signs) { const int gc0 = c0 + 4 * lane; os_bits4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu; }
      auto flush_half = [&](int g_off) {
        if (8 * g_off >= valid_rows) return;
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
          if (lr_i < valid_rows) {
            const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
            float v[4] = {vf.x, vf.y, vf.z, vf.w};
            unrotate128_contig_f32(v, rot_out, norm_out, lane);
            if (os_bits4 & 1u) v[0] = -v[0]; if (os_bits4 & 2u) v[1] = -v[1];
            if (os_bits4 & 4u) v[2] = -v[2]; if (os_bits4 & 8u) v[3] = -v[3];
            __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
            uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
            *reinterpret_cast<uint2*>(y_bf16 + int64_t(row0 + lr_i) * N + c0 + 4 * lane) = pack;
          }
        }
        __syncthreads();
      };
      flush_half(0);
      if constexpr (KG > 4) flush_half(4);
    }
  }
}

__device__ __forceinline__ void st_shared_u4(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// -----------------------------------------------------------------------------
// Kernel 4A: 2-CTA/SM Decode-to-SMEM Dense Prefill d2s_128x128_2cta (BM=128, BN=128, 256t)
//   - 2 CTAs/SM (occ=2 confirmed, <=81 KiB SMEM for W<=32 with 1-sync W_dec[2]!)
//   - BN=128 -> 100% fused rot_out=128 epilogue via 2-pass ep_y[64][132] (33 KiB)!
//   - 128B coalesced X loads + async cp.async16 x_scale_bm + interleaved b128 fold!
//   - 0-bit parity with dec8/p32/p64 across ALL 11 V=4 codes!
// Grid: (N / 128, ceil(M / 128), split_k), Block: 256
// -----------------------------------------------------------------------------
template <int C, bool kSplitK>
__global__ void __launch_bounds__(256, 2) dense_d2s_128x128_2cta_kernel(
    const uint4* __restrict__ w_hyb,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    const float* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float unit, int rot_out, float norm_out,
    int M, int N, int K, int split_k, float* __restrict__ partial, __nv_bfloat16* __restrict__ y_bf16) {
  using S = Spec<C>;
  constexpr int W = S::words, BM = 128, kAccBias = 0x4B400000;
  constexpr bool kOneSync = (W <= 32); // 2*(16384+16*W*16+512)+32768 <= 82,944 B -> 2 CTAs/SM!
  constexpr uint32_t Q_X = BM * 64u, STAGE_X = 2u * Q_X, STAGE_W = 16u * W * 16u, STAGE_SC = BM * 4u;
  constexpr uint32_t STAGE_B = STAGE_X + STAGE_W + STAGE_SC, W_DEC_OFF = 2u * STAGE_B;
  constexpr uint32_t W_DEC_STRIDE = 16384u;
  extern __shared__ __align__(16) unsigned char smem_raw[];

  const int bn = blockIdx.x, bm = blockIdx.y, sk = kSplitK ? blockIdx.z : 0;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1; // 4 M-warps (32 rows) x 2 N-warps (64 cols)
  const int t_lane = lane & 3, g_lane = lane >> 2;
  const int n_quads = K >> 6, n_blks = K >> 7;
  const int blk0 = kSplitK ? ((n_blks * sk) / split_k) : 0;
  const int blk1 = kSplitK ? ((n_blks * (sk + 1)) / split_k) : n_blks;
  const int n_my_blks = blk1 - blk0;
  if (n_my_blks <= 0) return;

  const int row0 = bm * BM;
  const bool full_m = (row0 + BM <= M) && ((M & 3) == 0);
  const uint32_t smem_stage = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  const uint32_t w_dec_base = smem_stage + W_DEC_OFF;
  CodeRegs<C, false> cr(lane);

  float facc[4][4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) for (int g = 0; g < 4; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;

  const int lr = lane & 7, lv = (lane >> 3) & 1, b_swz = (lr >> 1) & 3;
  const uint32_t b_row_off = wm * 2048u + lr * 64u + (lane >> 4) * 512u;
  const uint32_t vec0 = static_cast<uint32_t>(((0 + lv) ^ b_swz) * 16u);
  const uint32_t vec1 = static_cast<uint32_t>(((2 + lv) ^ b_swz) * 16u);
  const int xr8 = tid >> 3, xc8 = tid & 7, xq8 = xc8 >> 2, xc8_in = xc8 & 3;
  const int8_t* x_base = x_row + int64_t(row0 + xr8) * K + blk0 * 128 + xc8 * 16;
  const uint32_t x_off0 = xq8 * Q_X + xr8 * 64u + ((xc8_in ^ (((xr8 & 7) >> 1) & 3)) * 16u);
  const uint4* w_ptr0 = w_hyb + ((int64_t(bn) * n_quads + 2 * blk0) * 8 + warp) * W + lane;
  const uint32_t wd_rd_base = ((4 * wn) * 4u * 32u + lane) * 16u;

  auto issue_next = [&](int stg, int blk_abs) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
    if (full_m) {
#pragma unroll
      for (int p = 0; p < 4; ++p) cp_async16(sbase + x_off0 + p * 2048u, x_base + int64_t(p * 32) * K);
      if (tid < 32) cp_async16(sbase + STAGE_X + STAGE_W + 16u * tid, x_scale_bm + int64_t(blk_abs) * M + row0 + 4 * tid);
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (row0 + xr8 + p * 32 < M) cp_async16(sbase + x_off0 + p * 2048u, x_base + int64_t(p * 32) * K);
      }
      if (tid < 32) {
        const int r0 = row0 + 4 * tid;
        for (int k = 0; k < 4; ++k) {
          st_shared_f32(sbase + STAGE_X + STAGE_W + 16u * tid + 4u * k,
                        (r0 + k < M) ? __ldg(x_scale_bm + int64_t(blk_abs) * M + r0 + k) : 0.f);
        }
      }
    }
    x_base += 128;
    cp_async_tile_lane<W>(sbase + STAGE_X + (2 * warp) * W * 16u + 16u * lane, w_ptr0, lane);
    cp_async_tile_lane<W>(sbase + STAGE_X + (2 * warp + 1) * W * 16u + 16u * lane, w_ptr0 + 8 * W, lane);
    w_ptr0 += 16 * W;
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  auto decode_blk = [&](int stg, uint32_t wd_base) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
    uint32_t a[4];
    cr.template decode_half_u2<0, false>(sbase + STAGE_X + (2 * warp) * W * 16u, a, lane);
    st_shared_u4(wd_base + ((warp * 4 + 0) * 32u + lane) * 16u, make_uint4(a[0], a[1], a[2], a[3]));
    cr.template decode_half_u2<1, false>(sbase + STAGE_X + (2 * warp) * W * 16u, a, lane);
    st_shared_u4(wd_base + ((warp * 4 + 1) * 32u + lane) * 16u, make_uint4(a[0], a[1], a[2], a[3]));
    cr.template decode_half_u2<0, false>(sbase + STAGE_X + (2 * warp + 1) * W * 16u, a, lane);
    st_shared_u4(wd_base + ((warp * 4 + 2) * 32u + lane) * 16u, make_uint4(a[0], a[1], a[2], a[3]));
    cr.template decode_half_u2<1, false>(sbase + STAGE_X + (2 * warp + 1) * W * 16u, a, lane);
    st_shared_u4(wd_base + ((warp * 4 + 3) * 32u + lane) * 16u, make_uint4(a[0], a[1], a[2], a[3]));
  };

  issue_next(0, blk0);
  if constexpr (kOneSync) {
    if (1 < n_my_blks) issue_next(1, blk0 + 1); else asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    decode_blk(0, w_dec_base);
    __syncthreads();
  }

#pragma unroll 1
  for (int b = 0; b < n_my_blks; ++b) {
    const int cur = b & 1;
    const uint32_t sbase = smem_stage + cur * STAGE_B;
    const uint32_t wd_cur = w_dec_base + (kOneSync ? ((b & 1) * W_DEC_STRIDE) : 0u);
    const uint32_t wd_nxt = w_dec_base + (kOneSync ? (((b + 1) & 1) * W_DEC_STRIDE) : 0u);

    if constexpr (!kOneSync) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
      if (b + 1 < n_my_blks) issue_next(cur ^ 1, blk0 + b + 1); else asm volatile("cp.async.commit_group;" ::: "memory");
      decode_blk(cur, wd_cur);
      __syncthreads();
    }

    const uint32_t sc_base = sbase + STAGE_X + STAGE_W + wm * 128u + 8u * t_lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int acc[4][4];
#pragma unroll
      for (int g = 0; g < 4; ++g) for (int i = 0; i < 4; ++i) acc[g][i] = kAccBias;
      const uint32_t wdj = wd_cur + wd_rd_base + j * 2048u;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t b_base = sbase + sub * Q_X + b_row_off;
        uint32_t b0[4], b1[4];
        ldmatrix4(b_base + vec0, b0); ldmatrix4(b_base + 1024u + vec0, b1);
        {
          const uint4 u = ld_shared_u4(wdj + (2 * sub) * 512u);
          const uint32_t a[4] = {u.x, u.y, u.z, u.w};
          mma_u8s8(acc[0], a, b0[0], b0[1]); mma_u8s8(acc[1], a, b0[2], b0[3]);
          ldmatrix4(b_base + vec1, b0);
          mma_u8s8(acc[2], a, b1[0], b1[1]); mma_u8s8(acc[3], a, b1[2], b1[3]);
          ldmatrix4(b_base + 1024u + vec1, b1);
        }
        {
          const uint4 u = ld_shared_u4(wdj + (2 * sub + 1) * 512u);
          const uint32_t a[4] = {u.x, u.y, u.z, u.w};
          mma_u8s8(acc[0], a, b0[0], b0[1]); mma_u8s8(acc[1], a, b0[2], b0[3]);
          if (sub == 1) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
              const float2 sc = ld_shared_f2(sc_base + uint32_t(g) * 32u);
              facc[j][g][0] = fmaf(__fsub_rn(__int_as_float(acc[g][0]), 12582912.0f), sc.x, facc[j][g][0]);
              facc[j][g][1] = fmaf(__fsub_rn(__int_as_float(acc[g][1]), 12582912.0f), sc.y, facc[j][g][1]);
              facc[j][g][2] = fmaf(__fsub_rn(__int_as_float(acc[g][2]), 12582912.0f), sc.x, facc[j][g][2]);
              facc[j][g][3] = fmaf(__fsub_rn(__int_as_float(acc[g][3]), 12582912.0f), sc.y, facc[j][g][3]);
            }
          }
          mma_u8s8(acc[2], a, b1[0], b1[1]); mma_u8s8(acc[3], a, b1[2], b1[3]);
        }
        if (sub == 1) {
#pragma unroll
          for (int g = 2; g < 4; ++g) {
            const float2 sc = ld_shared_f2(sc_base + uint32_t(g) * 32u);
            facc[j][g][0] = fmaf(__fsub_rn(__int_as_float(acc[g][0]), 12582912.0f), sc.x, facc[j][g][0]);
            facc[j][g][1] = fmaf(__fsub_rn(__int_as_float(acc[g][1]), 12582912.0f), sc.y, facc[j][g][1]);
            facc[j][g][2] = fmaf(__fsub_rn(__int_as_float(acc[g][2]), 12582912.0f), sc.x, facc[j][g][2]);
            facc[j][g][3] = fmaf(__fsub_rn(__int_as_float(acc[g][3]), 12582912.0f), sc.y, facc[j][g][3]);
          }
        }
      }
    }

    if constexpr (kOneSync) {
      if (b + 1 < n_my_blks) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        decode_blk(cur ^ 1, wd_nxt);
      }
      __syncthreads();
      if (b + 2 < n_my_blks) issue_next(cur, blk0 + b + 2); else asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }

  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int col0 = bn * 128;
  constexpr int EP = 132;
  float* ep_y = reinterpret_cast<float*>(smem_raw); // 64 * 132 * 4 = 33,792 B (fits inside SMEM!)
  const int valid_rows = min(BM, M - row0);

  if constexpr (kSplitK) {
    const int64_t plane_base = int64_t(sk) * M * N;
#pragma unroll
    for (int hm = 0; hm < 2; ++hm) {
      const int r_base = hm * 64;
      if (r_base >= valid_rows) break;
      if ((wm >> 1) == hm) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int lc0 = (4 * wn + j) * 16 + g_lane;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int lr0 = (wm & 1) * 32 + 8 * g + 2 * t_lane;
            ep_y[lr0 * EP + lc0]           = facc[j][g][0];
            ep_y[lr0 * EP + lc0 + 8]       = facc[j][g][2];
            ep_y[(lr0 + 1) * EP + lc0]     = facc[j][g][1];
            ep_y[(lr0 + 1) * EP + lc0 + 8] = facc[j][g][3];
          }
        }
      }
      __syncthreads();
      const int n_r = min(64, valid_rows - r_base);
      for (int r = warp; r < n_r; r += 8) {
        *reinterpret_cast<float4*>(partial + plane_base + int64_t(row0 + r_base + r) * N + col0 + 4 * lane) =
            *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
      }
      __syncthreads();
    }
  } else {
    float* row_cws = ep_y + 64 * EP;
    if (tid < BM) row_cws[tid] = (row0 + tid < M) ? __fmul_rn(S::centre, __ldg(x_wsum + row0 + tid)) : 0.f;
    __syncthreads();
    float sr0[4], sr8[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int o0 = col0 + (4 * wn + j) * 16 + g_lane;
      sr0[j] = __fmul_rn(__ldg(s_row + o0), unit);
      sr8[j] = __fmul_rn(__ldg(s_row + o0 + 8), unit);
    }
    uint32_t os_bits4 = 0u;
    if (rot_out > 1 && out_signs) { const int gc0 = col0 + 4 * lane; os_bits4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu; }
#pragma unroll
    for (int hm = 0; hm < 2; ++hm) {
      const int r_base = hm * 64;
      if (r_base >= valid_rows) break;
      if ((wm >> 1) == hm) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int lc0 = (4 * wn + j) * 16 + g_lane;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int lr0 = (wm & 1) * 32 + 8 * g + 2 * t_lane;
            const float cws0 = row_cws[r_base + lr0], cws1 = row_cws[r_base + lr0 + 1];
            ep_y[lr0 * EP + lc0]           = __fmul_rn(__fsub_rn(facc[j][g][0], cws0), sr0[j]);
            ep_y[lr0 * EP + lc0 + 8]       = __fmul_rn(__fsub_rn(facc[j][g][2], cws0), sr8[j]);
            ep_y[(lr0 + 1) * EP + lc0]     = __fmul_rn(__fsub_rn(facc[j][g][1], cws1), sr0[j]);
            ep_y[(lr0 + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][g][3], cws1), sr8[j]);
          }
        }
      }
      __syncthreads();
      const int n_r = min(64, valid_rows - r_base);
      for (int r = warp; r < n_r; r += 8) {
        const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
        float v[4] = {vf.x, vf.y, vf.z, vf.w};
        unrotate128_contig_f32(v, rot_out, norm_out, lane);
        if (os_bits4 & 1u) v[0] = -v[0]; if (os_bits4 & 2u) v[1] = -v[1];
        if (os_bits4 & 4u) v[2] = -v[2]; if (os_bits4 & 8u) v[3] = -v[3];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
        uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(y_bf16 + int64_t(row0 + r_base + r) * N + col0 + 4 * lane) = pack;
      }
      __syncthreads();
    }
  }
}

// -----------------------------------------------------------------------------
// Kernel 4B: 1-CTA/SM 256t Decode-to-SMEM Dense Prefill d2s_256x128_1cta (BM=256, BN=128)
//   - 64 MMAs per decode_quad (2x less decode ALU & 2x less W L2 traffic than 128x128!)
//   - STAGES=3 up to W<=40 (fq5!), 1-sync W_dec[2], fused rot_out=128 epilogue (4-pass ep_y[64][132]).
// Grid: (N / 128, ceil(M / 256)), Block: 256
// -----------------------------------------------------------------------------
template <int C>
__global__ void __launch_bounds__(256, 1) dense_d2s_256x128_1cta_kernel(
    const uint4* __restrict__ w_hyb,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    const float* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float unit, int rot_out, float norm_out,
    int M, int N, int K, __nv_bfloat16* __restrict__ y_bf16) {
  using S = Spec<C>;
  constexpr int W = S::words, STAGES = (W <= 40) ? 3 : 2, BM = 256, kAccBias = 0x4B400000;
  constexpr uint32_t Q_X = BM * 64u, STAGE_X = 2u * Q_X, STAGE_W = 16u * W * 16u, STAGE_SC = BM * 4u;
  constexpr uint32_t STAGE_B = STAGE_X + STAGE_W + STAGE_SC, W_DEC_OFF = STAGES * STAGE_B;
  constexpr uint32_t W_DEC_STRIDE = 16384u;
  extern __shared__ __align__(16) unsigned char smem_raw[];

  const int bn = blockIdx.x, bm = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 1, wn = warp & 1; // 4 M-warps (64 rows) x 2 N-warps (64 cols)
  const int t_lane = lane & 3, g_lane = lane >> 2, n_quads = K >> 6, n_blks = K >> 7, row0 = bm * BM;
  const bool full_m = (row0 + BM <= M) && ((M & 3) == 0);
  const uint32_t smem_stage = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  const uint32_t w_dec_base = smem_stage + W_DEC_OFF;
  CodeRegs<C, false> cr(lane);

  float facc[2][4][4][4];
#pragma unroll
  for (int mh=0;mh<2;++mh) for (int j=0;j<4;++j) for (int g=0;g<4;++g) for (int i=0;i<4;++i) facc[mh][j][g][i]=0.f;

  const int lr = lane & 7, lv = (lane >> 3) & 1, b_swz = (lr >> 1) & 3;
  const uint32_t b_row_off = wm * 4096u + lr * 64u + (lane >> 4) * 512u;
  const uint32_t vec0 = static_cast<uint32_t>(((0 + lv) ^ b_swz) * 16u);
  const uint32_t vec1 = static_cast<uint32_t>(((2 + lv) ^ b_swz) * 16u);
  const int xr8 = tid >> 3, xc8 = tid & 7, xq8 = xc8 >> 2, xc8_in = xc8 & 3;
  const int8_t* x_base = x_row + int64_t(row0 + xr8) * K + xc8 * 16;
  const uint32_t x_off0 = xq8 * Q_X + xr8 * 64u + ((xc8_in ^ (((xr8 & 7) >> 1) & 3)) * 16u);
  const uint4* w_ptr0 = w_hyb + ((int64_t(bn) * n_quads) * 8 + warp) * W + lane;
  const uint32_t wd_rd_base = ((4 * wn) * 4u * 32u + lane) * 16u;

  auto issue_next = [&](int stg, int blk) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
    if (full_m) {
#pragma unroll
      for (int p = 0; p < 8; ++p) cp_async16(sbase + x_off0 + p * 2048u, x_base + int64_t(p * 32) * K);
      if (tid < 64) cp_async16(sbase + STAGE_X + STAGE_W + 16u * tid, x_scale_bm + int64_t(blk) * M + row0 + 4 * tid);
    } else {
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        if (row0 + xr8 + p * 32 < M) cp_async16(sbase + x_off0 + p * 2048u, x_base + int64_t(p * 32) * K);
      }
      if (tid < 64) {
        const int r0 = row0 + 4 * tid;
        for (int k = 0; k < 4; ++k) {
          st_shared_f32(sbase + STAGE_X + STAGE_W + 16u * tid + 4u * k,
                        (r0 + k < M) ? __ldg(x_scale_bm + int64_t(blk) * M + r0 + k) : 0.f);
        }
      }
    }
    x_base += 128;
    cp_async_tile_lane<W>(sbase + STAGE_X + (2 * warp) * W * 16u + 16u * lane, w_ptr0, lane);
    cp_async_tile_lane<W>(sbase + STAGE_X + (2 * warp + 1) * W * 16u + 16u * lane, w_ptr0 + 8 * W, lane);
    w_ptr0 += 16 * W;
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  auto decode_blk = [&](int stg, uint32_t wd_base) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
    uint32_t a[4];
    cr.template decode_half_u2<0, false>(sbase + STAGE_X + (2 * warp) * W * 16u, a, lane);
    st_shared_u4(wd_base + ((warp * 4 + 0) * 32u + lane) * 16u, make_uint4(a[0], a[1], a[2], a[3]));
    cr.template decode_half_u2<1, false>(sbase + STAGE_X + (2 * warp) * W * 16u, a, lane);
    st_shared_u4(wd_base + ((warp * 4 + 1) * 32u + lane) * 16u, make_uint4(a[0], a[1], a[2], a[3]));
    cr.template decode_half_u2<0, false>(sbase + STAGE_X + (2 * warp + 1) * W * 16u, a, lane);
    st_shared_u4(wd_base + ((warp * 4 + 2) * 32u + lane) * 16u, make_uint4(a[0], a[1], a[2], a[3]));
    cr.template decode_half_u2<1, false>(sbase + STAGE_X + (2 * warp + 1) * W * 16u, a, lane);
    st_shared_u4(wd_base + ((warp * 4 + 3) * 32u + lane) * 16u, make_uint4(a[0], a[1], a[2], a[3]));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) { if (s < n_blks) issue_next(s, s); else asm volatile("cp.async.commit_group;" ::: "memory"); }
  if constexpr (STAGES == 3) asm volatile("cp.async.wait_group 1;" ::: "memory");
  else                       asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  decode_blk(0, w_dec_base);
  if (STAGES - 1 < n_blks) issue_next(STAGES - 1, STAGES - 1); else asm volatile("cp.async.commit_group;" ::: "memory");
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int b = 0; b < n_blks; ++b) {
    const uint32_t sbase = smem_stage + cur * STAGE_B;
    const int nxt_c = (STAGES == 3) ? ((cur == 2) ? 0 : (cur + 1)) : (cur ^ 1);
    const uint32_t wd_cur = w_dec_base + (b & 1) * W_DEC_STRIDE;
    const uint32_t wd_nxt = w_dec_base + ((b + 1) & 1) * W_DEC_STRIDE;
#pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
      const uint32_t sc_base = sbase + STAGE_X + STAGE_W + (wm * 64u + mh * 32u) * 4u + 8u * t_lane;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int acc[4][4]; // 16 regs (down from 32) -> 0/0 spills on ALL 11 codes including fq4 & fq5!
#pragma unroll
        for (int g = 0; g < 4; ++g) for (int i = 0; i < 4; ++i) acc[g][i] = kAccBias;
        const uint32_t wdj = wd_cur + wd_rd_base + j * 2048u;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const uint32_t b_base = sbase + sub * Q_X + b_row_off + mh * 2048u;
          uint32_t b0[4], b1[4];
          ldmatrix4(b_base + vec0, b0); ldmatrix4(b_base + 1024u + vec0, b1);
          {
            const uint4 u = ld_shared_u4(wdj + (2 * sub) * 512u);
            const uint32_t a[4] = {u.x, u.y, u.z, u.w};
            mma_u8s8(acc[0], a, b0[0], b0[1]); mma_u8s8(acc[1], a, b0[2], b0[3]);
            ldmatrix4(b_base + vec1, b0);
            mma_u8s8(acc[2], a, b1[0], b1[1]); mma_u8s8(acc[3], a, b1[2], b1[3]);
            ldmatrix4(b_base + 1024u + vec1, b1);
          }
          {
            const uint4 u = ld_shared_u4(wdj + (2 * sub + 1) * 512u);
            const uint32_t a[4] = {u.x, u.y, u.z, u.w};
            mma_u8s8(acc[0], a, b0[0], b0[1]); mma_u8s8(acc[1], a, b0[2], b0[3]);
            if (sub == 1) {
#pragma unroll
              for (int g = 0; g < 2; ++g) {
                const float2 sc = ld_shared_f2(sc_base + uint32_t(g) * 32u);
                facc[mh][j][g][0] = fmaf(__fsub_rn(__int_as_float(acc[g][0]), 12582912.0f), sc.x, facc[mh][j][g][0]);
                facc[mh][j][g][1] = fmaf(__fsub_rn(__int_as_float(acc[g][1]), 12582912.0f), sc.y, facc[mh][j][g][1]);
                facc[mh][j][g][2] = fmaf(__fsub_rn(__int_as_float(acc[g][2]), 12582912.0f), sc.x, facc[mh][j][g][2]);
                facc[mh][j][g][3] = fmaf(__fsub_rn(__int_as_float(acc[g][3]), 12582912.0f), sc.y, facc[mh][j][g][3]);
              }
            }
            mma_u8s8(acc[2], a, b1[0], b1[1]); mma_u8s8(acc[3], a, b1[2], b1[3]);
          }
          if (sub == 1) {
#pragma unroll
            for (int g = 2; g < 4; ++g) {
              const float2 sc = ld_shared_f2(sc_base + uint32_t(g) * 32u);
              facc[mh][j][g][0] = fmaf(__fsub_rn(__int_as_float(acc[g][0]), 12582912.0f), sc.x, facc[mh][j][g][0]);
              facc[mh][j][g][1] = fmaf(__fsub_rn(__int_as_float(acc[g][1]), 12582912.0f), sc.y, facc[mh][j][g][1]);
              facc[mh][j][g][2] = fmaf(__fsub_rn(__int_as_float(acc[g][2]), 12582912.0f), sc.x, facc[mh][j][g][2]);
              facc[mh][j][g][3] = fmaf(__fsub_rn(__int_as_float(acc[g][3]), 12582912.0f), sc.y, facc[mh][j][g][3]);
            }
          }
        }
      }
    }
    if (b + 1 < n_blks) {
      if constexpr (STAGES == 3) asm volatile("cp.async.wait_group 1;" ::: "memory");
      else                       asm volatile("cp.async.wait_group 0;" ::: "memory");
      decode_blk(nxt_c, wd_nxt);
    }
    __syncthreads();
    if (b + STAGES < n_blks) issue_next(cur, b + STAGES); else asm volatile("cp.async.commit_group;" ::: "memory");
    cur = nxt_c;
  }

  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int col0 = bn * 128;
  constexpr int EP = 132;
  float* ep_y = reinterpret_cast<float*>(smem_raw);
  float* row_cws = ep_y + 64 * EP;
  const int valid_rows = min(BM, M - row0);
  if (tid < BM) row_cws[tid] = (row0 + tid < M) ? __fmul_rn(S::centre, __ldg(x_wsum + row0 + tid)) : 0.f;
  __syncthreads();
  uint32_t os_bits4 = 0u;
  if (rot_out > 1 && out_signs) { const int gc0 = col0 + 4 * lane; os_bits4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu; }
#pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int r_base = pass * 64;
    if (r_base >= valid_rows) break;
    if (wm == pass) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int lc0 = (4 * wn + j) * 16 + g_lane;
        const float sr0 = __fmul_rn(__ldg(s_row + col0 + lc0), unit);
        const float sr8 = __fmul_rn(__ldg(s_row + col0 + lc0 + 8), unit);
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int lr0 = mh * 32 + 8 * g + 2 * t_lane;
            const float cws0 = row_cws[r_base + lr0], cws1 = row_cws[r_base + lr0 + 1];
            ep_y[lr0 * EP + lc0]           = __fmul_rn(__fsub_rn(facc[mh][j][g][0], cws0), sr0);
            ep_y[lr0 * EP + lc0 + 8]       = __fmul_rn(__fsub_rn(facc[mh][j][g][2], cws0), sr8);
            ep_y[(lr0 + 1) * EP + lc0]     = __fmul_rn(__fsub_rn(facc[mh][j][g][1], cws1), sr0);
            ep_y[(lr0 + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[mh][j][g][3], cws1), sr8);
          }
        }
      }
    }
    __syncthreads();
    const int n_r = min(64, valid_rows - r_base);
    for (int r = warp; r < n_r; r += 8) {
      const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
      float v[4] = {vf.x, vf.y, vf.z, vf.w};
      unrotate128_contig_f32(v, rot_out, norm_out, lane);
      if (os_bits4 & 1u) v[0] = -v[0]; if (os_bits4 & 2u) v[1] = -v[1];
      if (os_bits4 & 4u) v[2] = -v[2]; if (os_bits4 & 8u) v[3] = -v[3];
      __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
      uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
      *reinterpret_cast<uint2*>(y_bf16 + int64_t(row0 + r_base + r) * N + col0 + 4 * lane) = pack;
    }
    __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// Kernel 4C: 2-CTA/SM 256t Decode-to-SMEM Dense Prefill d2s_128x64_2cta_sk (BM=128, BN=64, SK)
//   - 2 CTAs/SM + 2x grid concurrency on small-N shapes + 1-sync W_dec[2].
//   - Writes deterministic FP32 partial [sk, M, N] -> dense_sk_reduce_epilogue!
// Grid: (N / 64, ceil(M / 128), split_k), Block: 256
// -----------------------------------------------------------------------------
template <int C>
__global__ void __launch_bounds__(256, 2) dense_d2s_128x64_2cta_sk_kernel(
    const uint4* __restrict__ w_hyb,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm,
    int M, int N, int K, int split_k, float* __restrict__ partial) {
  using S = Spec<C>;
  constexpr int W = S::words, STAGES = (W <= 44) ? 3 : 2, BM = 128, kAccBias = 0x4B400000;
  constexpr uint32_t Q_X = BM * 64u, STAGE_X = 2u * Q_X, STAGE_W = 8u * W * 16u, STAGE_SC = BM * 4u;
  constexpr uint32_t STAGE_B = STAGE_X + STAGE_W + STAGE_SC, W_DEC_OFF = STAGES * STAGE_B;
  constexpr uint32_t W_DEC_STRIDE = 8192u;
  extern __shared__ __align__(16) unsigned char smem_raw[];

  const int bn64 = blockIdx.x, bm = blockIdx.y, sk = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nt = warp >> 1, wsub = warp & 1, wm = warp >> 1, wn = warp & 1;
  const int t_lane = lane & 3, g_lane = lane >> 2, n_quads = K >> 6, n_blks = K >> 7;
  const int blk0 = (n_blks * sk) / split_k, blk1 = (n_blks * (sk + 1)) / split_k;
  const int n_my_blks = blk1 - blk0;
  if (n_my_blks <= 0) return;

  const int row0 = bm * BM, bn128 = bn64 >> 1, half_n = bn64 & 1;
  const uint32_t smem_stage = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  const uint32_t w_dec_base = smem_stage + W_DEC_OFF;
  CodeRegs<C, (W <= 36)> cr(lane);

  int acc[2][4][4]; float facc[2][4][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 4; ++g) for (int i = 0; i < 4; ++i) { acc[j][g][i] = kAccBias; facc[j][g][i] = 0.f; }

  const int lr = lane & 7, lv = (lane >> 3) & 1, b_swz = (lr >> 1) & 3;
  const uint32_t b_row_off = wm * 2048u + lr * 64u + (lane >> 4) * 512u;
  const uint32_t vec0 = static_cast<uint32_t>(((0 + lv) ^ b_swz) * 16u);
  const uint32_t vec1 = static_cast<uint32_t>(((2 + lv) ^ b_swz) * 16u);
  const int xr8 = tid >> 3, xc8 = tid & 7, xq8 = xc8 >> 2, xc8_in = xc8 & 3;
  const int8_t* xp[4]; uint32_t xo[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    int rr = xr8 + p * 32;
    xp[p] = x_row + int64_t(row0 + rr) * K + blk0 * 128 + xc8 * 16;
    xo[p] = xq8 * Q_X + rr * 64u + ((xc8_in ^ (((rr & 7) >> 1) & 3)) * 16u);
  }
  const uint4* w_ptr = w_hyb + ((int64_t(bn128) * n_quads + 2 * blk0 + wsub) * 8 + half_n * 4 + nt) * W + lane;
  const uint32_t w_dst_off = STAGE_X + warp * W * 16u + 16u * lane;
  const uint32_t wd_wr0 = ((nt * 4 + 2 * wsub) * 32u + lane) * 16u;
  const uint32_t wd_wr1 = ((nt * 4 + 2 * wsub + 1) * 32u + lane) * 16u;
  const uint32_t wd_rd0 = ((2 * wn) * 4u * 32u + lane) * 16u;
  const uint32_t wd_rd1 = ((2 * wn + 1) * 4u * 32u + lane) * 16u;

  auto issue_next = [&](int stg, int blk_abs) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      if (row0 + xr8 + p * 32 < M) cp_async16(sbase + xo[p], xp[p]);
      xp[p] += 128;
    }
    cp_async_tile_lane<W>(sbase + w_dst_off, w_ptr, lane); w_ptr += 16 * W;
    if (tid < 32) {
      const int r0 = row0 + 4 * tid;
      if ((M & 3) == 0 && r0 + 3 < M) {
        cp_async16(sbase + STAGE_X + STAGE_W + 16u * tid, x_scale_bm + int64_t(blk_abs) * M + r0);
      } else {
        for (int k = 0; k < 4; ++k) {
          st_shared_f32(sbase + STAGE_X + STAGE_W + 16u * tid + 4u * k,
                        (r0 + k < M) ? __ldg(x_scale_bm + int64_t(blk_abs) * M + r0 + k) : 0.f);
        }
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) { if (s < n_my_blks) issue_next(s, blk0 + s); else asm volatile("cp.async.commit_group;" ::: "memory"); }
  if constexpr (STAGES == 3) asm volatile("cp.async.wait_group 1;" ::: "memory");
  else                       asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  {
    uint32_t a0[4], a1[4]; cr.decode_quad(smem_stage + STAGE_X + warp * W * 16u, a0, a1, lane);
    st_shared_u4(w_dec_base + wd_wr0, make_uint4(a0[0], a0[1], a0[2], a0[3]));
    st_shared_u4(w_dec_base + wd_wr1, make_uint4(a1[0], a1[1], a1[2], a1[3]));
  }
  if (STAGES - 1 < n_my_blks) issue_next(STAGES - 1, blk0 + STAGES - 1); else asm volatile("cp.async.commit_group;" ::: "memory");
  __syncthreads();

  int cur = 0;
#pragma unroll 1
  for (int b = 0; b < n_my_blks; ++b) {
    const uint32_t sbase = smem_stage + cur * STAGE_B;
    const int nxt_c = (STAGES == 3) ? ((cur == 2) ? 0 : (cur + 1)) : (cur ^ 1);
    const uint32_t wd_cur = w_dec_base + (b & 1) * W_DEC_STRIDE;
    const uint32_t wd_nxt = w_dec_base + ((b + 1) & 1) * W_DEC_STRIDE;
    const uint32_t sc_base = sbase + STAGE_X + STAGE_W + wm * 128u + 8u * t_lane;

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t b_base = sbase + sub * Q_X + b_row_off;
      uint32_t b0[4], b1[4];
      ldmatrix4(b_base + vec0, b0); ldmatrix4(b_base + 1024u + vec0, b1);
      {
        const uint4 u0 = ld_shared_u4(wd_cur + wd_rd0 + (2 * sub) * 512u), u1 = ld_shared_u4(wd_cur + wd_rd1 + (2 * sub) * 512u);
        const uint32_t a0[4] = {u0.x, u0.y, u0.z, u0.w}, a1[4] = {u1.x, u1.y, u1.z, u1.w};
        mma_u8s8(acc[0][0], a0, b0[0], b0[1]); mma_u8s8(acc[0][1], a0, b0[2], b0[3]);
        mma_u8s8(acc[1][0], a1, b0[0], b0[1]); mma_u8s8(acc[1][1], a1, b0[2], b0[3]);
        ldmatrix4(b_base + vec1, b0);
        mma_u8s8(acc[0][2], a0, b1[0], b1[1]); mma_u8s8(acc[0][3], a0, b1[2], b1[3]);
        mma_u8s8(acc[1][2], a1, b1[0], b1[1]); mma_u8s8(acc[1][3], a1, b1[2], b1[3]);
        ldmatrix4(b_base + 1024u + vec1, b1);
      }
      {
        const uint4 u0 = ld_shared_u4(wd_cur + wd_rd0 + (2 * sub + 1) * 512u), u1 = ld_shared_u4(wd_cur + wd_rd1 + (2 * sub + 1) * 512u);
        const uint32_t a0[4] = {u0.x, u0.y, u0.z, u0.w}, a1[4] = {u1.x, u1.y, u1.z, u1.w};
        mma_u8s8(acc[0][0], a0, b0[0], b0[1]); mma_u8s8(acc[0][1], a0, b0[2], b0[3]);
        mma_u8s8(acc[1][0], a1, b0[0], b0[1]); mma_u8s8(acc[1][1], a1, b0[2], b0[3]);
        if (sub == 1) {
#pragma unroll
          for (int g = 0; g < 2; ++g) {
            const float2 sc = ld_shared_f2(sc_base + uint32_t(g) * 32u);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              facc[j][g][0] = fmaf(__fsub_rn(__int_as_float(acc[j][g][0]), 12582912.0f), sc.x, facc[j][g][0]);
              facc[j][g][1] = fmaf(__fsub_rn(__int_as_float(acc[j][g][1]), 12582912.0f), sc.y, facc[j][g][1]);
              facc[j][g][2] = fmaf(__fsub_rn(__int_as_float(acc[j][g][2]), 12582912.0f), sc.x, facc[j][g][2]);
              facc[j][g][3] = fmaf(__fsub_rn(__int_as_float(acc[j][g][3]), 12582912.0f), sc.y, facc[j][g][3]);
              acc[j][g][0] = acc[j][g][1] = acc[j][g][2] = acc[j][g][3] = kAccBias;
            }
          }
        }
        mma_u8s8(acc[0][2], a0, b1[0], b1[1]); mma_u8s8(acc[0][3], a0, b1[2], b1[3]);
        mma_u8s8(acc[1][2], a1, b1[0], b1[1]); mma_u8s8(acc[1][3], a1, b1[2], b1[3]);
      }
      if (sub == 1) {
#pragma unroll
        for (int g = 2; g < 4; ++g) {
          const float2 sc = ld_shared_f2(sc_base + uint32_t(g) * 32u);
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            facc[j][g][0] = fmaf(__fsub_rn(__int_as_float(acc[j][g][0]), 12582912.0f), sc.x, facc[j][g][0]);
            facc[j][g][1] = fmaf(__fsub_rn(__int_as_float(acc[j][g][1]), 12582912.0f), sc.y, facc[j][g][1]);
            facc[j][g][2] = fmaf(__fsub_rn(__int_as_float(acc[j][g][2]), 12582912.0f), sc.x, facc[j][g][2]);
            facc[j][g][3] = fmaf(__fsub_rn(__int_as_float(acc[j][g][3]), 12582912.0f), sc.y, facc[j][g][3]);
            acc[j][g][0] = acc[j][g][1] = acc[j][g][2] = acc[j][g][3] = kAccBias;
          }
        }
      }
    }
    if (b + 1 < n_my_blks) {
      if constexpr (STAGES == 3) asm volatile("cp.async.wait_group 1;" ::: "memory");
      else                       asm volatile("cp.async.wait_group 0;" ::: "memory");
      uint32_t a0[4], a1[4]; cr.decode_quad(smem_stage + nxt_c * STAGE_B + STAGE_X + warp * W * 16u, a0, a1, lane);
      st_shared_u4(wd_nxt + wd_wr0, make_uint4(a0[0], a0[1], a0[2], a0[3]));
      st_shared_u4(wd_nxt + wd_wr1, make_uint4(a1[0], a1[1], a1[2], a1[3]));
    }
    __syncthreads();
    if (b + STAGES < n_my_blks) issue_next(cur, blk0 + b + STAGES); else asm volatile("cp.async.commit_group;" ::: "memory");
    cur = nxt_c;
  }

  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int col0 = bn64 * 64;
  constexpr int EP = 68;
  float* ep_y = reinterpret_cast<float*>(smem_raw);
  const int valid_rows = min(BM, M - row0);
  const int64_t plane_base = int64_t(sk) * M * N;
#pragma unroll
  for (int hm = 0; hm < 2; ++hm) {
    const int r_base = hm * 64;
    if (r_base >= valid_rows) break;
    if ((wm >> 1) == hm) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int lc0 = (2 * wn + j) * 16 + g_lane;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int lr0 = (wm & 1) * 32 + 8 * g + 2 * t_lane;
          ep_y[lr0 * EP + lc0]           = facc[j][g][0];
          ep_y[lr0 * EP + lc0 + 8]       = facc[j][g][2];
          ep_y[(lr0 + 1) * EP + lc0]     = facc[j][g][1];
          ep_y[(lr0 + 1) * EP + lc0 + 8] = facc[j][g][3];
        }
      }
    }
    __syncthreads();
    const int n_r = min(64, valid_rows - r_base);
    if (lane < 16) {
      for (int r = warp; r < n_r; r += 8) {
        *reinterpret_cast<float4*>(partial + plane_base + int64_t(row0 + r_base + r) * N + col0 + 4 * lane) =
            *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
      }
    }
    __syncthreads();
  }
}

template <int C> static inline size_t smem_d2s_128x128() {
  constexpr int W = Spec<C>::words;
  size_t pipe = 2u * (16384u + 16u * W * 16u + 512u) + ((W <= 32) ? 32768u : 16384u);
  return std::max(pipe, size_t(64 * 132 * 4 + 128 * 4));
}
template <int C> static inline size_t smem_d2s_256x128() {
  constexpr int W = Spec<C>::words;
  int st = (W <= 40) ? 3 : 2;
  size_t pipe = size_t(st) * (32768u + 16u * W * 16u + 1024u) + 32768u;
  return std::max(pipe, size_t(64 * 132 * 4 + 256 * 4));
}
template <int C> static inline size_t smem_d2s_128x64() {
  constexpr int W = Spec<C>::words;
  int st = (W <= 44) ? 3 : 2;
  size_t pipe = size_t(st) * (16384u + 8u * W * 16u + 512u) + 16384u;
  return std::max(pipe, size_t(64 * 68 * 4));
}

template <int C> static inline size_t smem_bn64(bool k128) {
  constexpr int W = Spec<C>::words;
  int st = k128 ? 3 : ((W > 48) ? 3 : 4);
  int qps = k128 ? 2 : 1;
  return std::max(size_t(4 * st * qps * W * 16), size_t(16 * 68 * 4));
}
template <int C> static inline size_t smem_bn128(bool k128) {
  constexpr int W = Spec<C>::words;
  int st = k128 ? 3 : ((W > 48) ? 3 : 4);
  int qps = k128 ? 2 : 1;
  return std::max(size_t(4 * st * 2 * qps * W * 16), size_t(16 * 132 * 4));
}
template <int C> static inline size_t smem_p32x128() {
  constexpr int W = Spec<C>::words;
  return std::max(size_t(2 * (2 * 32 * 64 + 2 * 8 * W * 16 + 32 * 4)), size_t(32 * 132 * 4));
}

// -----------------------------------------------------------------------------
// Verification: Exact 0-bit parity across dec_bn128(BM=8/16), p32x128, p32x256, p64x128
// + split-K conformance (dec_bn64_sk & p32x128_sk vs A8-FP64 reference!)
// -----------------------------------------------------------------------------

}  // namespace fitq2_dense
