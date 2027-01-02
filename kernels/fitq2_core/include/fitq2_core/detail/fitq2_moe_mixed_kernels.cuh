#pragma once
// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 Ampere Mixed-Code MoE (up to 3 distinct codes per layer):
//   Method 1: Per-code bucketed route + sequential specialized launches (1-stream)
//   Method 2: Per-code bucketed route + concurrent 3-stream fork-join (3-stream, CUDA graph)
//   Method 3: Single-launch in-CTA 3-code switch (dec8_cp42_sw3 / pref_k128_sw3)

#include "fitq2_moe_common.cuh"

using namespace fitq2;
using namespace fitq2_moe;

// -----------------------------------------------------------------------------
// Per-Code Bucketed Route (supports up to 3 code buckets, independent gu/dn codes)
// tiles_gu: [3][max_tiles_b], counts_gu: [3] at R.counts[0..2], total_pairs at R.counts[3]
// (When gu and dn share expert codes, tiles_gu is reused directly for dn!)
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(512) moe_route_mixed_1cta_kernel(
    const int* __restrict__ topk_ids, const int* __restrict__ exp_bucket,
    int n_pairs, int lo_expert, int E_local, int rows_per_tile, int tile_stride, RouteBuf R) {
  __shared__ int cnt[512];
  __shared__ int off[512];
  __shared__ int w_sum[16];
  __shared__ int w_t[3][16];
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
  const int b = (tid < E_local) ? int(exp_bucket[tid]) : -1;
  const int tc = (c > 0) ? ((c + rows_per_tile - 1) / rows_per_tile) : 0;
  int pc = c;
  int pt0 = (b == 0) ? tc : 0, pt1 = (b == 1) ? tc : 0, pt2 = (b == 2) ? tc : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int nc = __shfl_up_sync(0xffffffffu, pc, d);  if (lane >= d) pc += nc;
    int n0 = __shfl_up_sync(0xffffffffu, pt0, d); if (lane >= d) pt0 += n0;
    int n1 = __shfl_up_sync(0xffffffffu, pt1, d); if (lane >= d) pt1 += n1;
    int n2 = __shfl_up_sync(0xffffffffu, pt2, d); if (lane >= d) pt2 += n2;
  }
  if (lane == 31) { w_sum[warp] = pc; w_t[0][warp] = pt0; w_t[1][warp] = pt1; w_t[2][warp] = pt2; }
  __syncthreads();
  if (warp == 0 && lane < 16) {
    int wc = w_sum[lane], wt0 = w_t[0][lane], wt1 = w_t[1][lane], wt2 = w_t[2][lane];
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      int nc = __shfl_up_sync(0xffffu, wc, d);  if (lane >= d) wc += nc;
      int n0 = __shfl_up_sync(0xffffu, wt0, d); if (lane >= d) wt0 += n0;
      int n1 = __shfl_up_sync(0xffffu, wt1, d); if (lane >= d) wt1 += n1;
      int n2 = __shfl_up_sync(0xffffu, wt2, d); if (lane >= d) wt2 += n2;
    }
    w_sum[lane] = wc; w_t[0][lane] = wt0; w_t[1][lane] = wt1; w_t[2][lane] = wt2;
  }
  __syncthreads();
  const int ex_c = pc - c + (warp > 0 ? w_sum[warp - 1] : 0);
  if (tid < E_local) {
    off[tid] = ex_c;
    if (tc > 0) {
      const int pt_my = (b == 0) ? pt0 : (b == 1) ? pt1 : pt2;
      const int ex_t = pt_my - tc + (warp > 0 ? w_t[b][warp - 1] : 0);
      for (int k = 0; k < tc; ++k) {
        const int start = k * rows_per_tile;
        R.tiles[b * tile_stride + ex_t + k] = make_int4(tid, ex_c + start, min(rows_per_tile, c - start), tc);
      }
    }
  }
  if (tid == 511) {
    R.counts[0] = w_t[0][15];
    R.counts[1] = w_sum[15];   // keep total_pairs at counts[1] so act_rot is 100% unchanged!
    R.counts[2] = w_t[1][15];
    R.counts[3] = w_t[2][15];
  }
  __syncthreads();
  for (int i = tid; i < n_pairs; i += 512) {
    const int e = topk_ids[i] - lo_expert;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E_local)) {
      const int pos = atomicAdd(&off[e], 1);
      R.sorted[pos] = i; R.place[i] = pos;
    }
  }
}

static __global__ void __launch_bounds__(512) moe_route_mixed_scan_kernel(
    const int* __restrict__ exp_bucket, int E_local, int rows_per_tile, int tile_stride, RouteBuf R) {
  __shared__ int w_sum[16];
  __shared__ int w_t[3][16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int total = 0, part[kRouteG];
  if (tid < E_local) {
#pragma unroll
    for (int g = 0; g < kRouteG; ++g) { part[g] = total; total += R.hist[g * 512 + tid]; }
  }
  const int b = (tid < E_local) ? int(exp_bucket[tid]) : -1;
  const int tc = (total > 0) ? ((total + rows_per_tile - 1) / rows_per_tile) : 0;
  int pc = total;
  int pt0 = (b == 0) ? tc : 0, pt1 = (b == 1) ? tc : 0, pt2 = (b == 2) ? tc : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int nc = __shfl_up_sync(0xffffffffu, pc, d);  if (lane >= d) pc += nc;
    int n0 = __shfl_up_sync(0xffffffffu, pt0, d); if (lane >= d) pt0 += n0;
    int n1 = __shfl_up_sync(0xffffffffu, pt1, d); if (lane >= d) pt1 += n1;
    int n2 = __shfl_up_sync(0xffffffffu, pt2, d); if (lane >= d) pt2 += n2;
  }
  if (lane == 31) { w_sum[warp] = pc; w_t[0][warp] = pt0; w_t[1][warp] = pt1; w_t[2][warp] = pt2; }
  __syncthreads();
  if (warp == 0 && lane < 16) {
    int wc = w_sum[lane], wt0 = w_t[0][lane], wt1 = w_t[1][lane], wt2 = w_t[2][lane];
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      int nc = __shfl_up_sync(0xffffu, wc, d);  if (lane >= d) wc += nc;
      int n0 = __shfl_up_sync(0xffffu, wt0, d); if (lane >= d) wt0 += n0;
      int n1 = __shfl_up_sync(0xffffu, wt1, d); if (lane >= d) wt1 += n1;
      int n2 = __shfl_up_sync(0xffffu, wt2, d); if (lane >= d) wt2 += n2;
    }
    w_sum[lane] = wc; w_t[0][lane] = wt0; w_t[1][lane] = wt1; w_t[2][lane] = wt2;
  }
  __syncthreads();
  const int ex_c = pc - total + (warp > 0 ? w_sum[warp - 1] : 0);
  if (tid < E_local) {
#pragma unroll
    for (int g = 0; g < kRouteG; ++g) R.hist[g * 512 + tid] = ex_c + part[g];
    if (tc > 0) {
      const int pt_my = (b == 0) ? pt0 : (b == 1) ? pt1 : pt2;
      const int ex_t = pt_my - tc + (warp > 0 ? w_t[b][warp - 1] : 0);
      for (int k = 0; k < tc; ++k) {
        const int start = k * rows_per_tile;
        R.tiles[b * tile_stride + ex_t + k] = make_int4(tid, ex_c + start, min(rows_per_tile, total - start), tc);
      }
    }
  }
  if (tid == 511) {
    R.counts[0] = w_t[0][15];
    R.counts[1] = w_sum[15];
    R.counts[2] = w_t[1][15];
    R.counts[3] = w_t[2][15];
  }
}

static inline void launch_route_mixed(const int* d_ids, const int* d_bucket, int n_pairs, int lo_expert,
                                      int E_local, int rows_per_tile, int tile_stride, RouteBuf R, cudaStream_t stream) {
  if (n_pairs <= 2048) {
    moe_route_mixed_1cta_kernel<<<1, 512, 0, stream>>>(d_ids, d_bucket, n_pairs, lo_expert, E_local, rows_per_tile, tile_stride, R);
  } else {
    moe_route_hist_kernel<<<kRouteG, 256, 0, stream>>>(d_ids, n_pairs, lo_expert, E_local, R.hist);
    moe_route_mixed_scan_kernel<<<1, 512, 0, stream>>>(d_bucket, E_local, rows_per_tile, tile_stride, R);
    moe_route_scatter_kernel<<<kRouteG, 256, 0, stream>>>(d_ids, n_pairs, lo_expert, E_local, R);
  }
}

// Re-buckets R.tiles for a different per-expert bucket map (e.g. code_down != code_gu)
// WITHOUT touching R.sorted or R.place (preserves exact y_gu / a_dn row layout!).
static __global__ void __launch_bounds__(512) moe_rebucket_tiles_only_kernel(
    const int* __restrict__ topk_ids, const int* __restrict__ exp_bucket_dn,
    int n_pairs, int lo_expert, int E_local, int rows_per_tile, int tile_stride, RouteBuf R) {
  __shared__ int cnt[512];
  __shared__ int w_sum[16];
  __shared__ int w_t[3][16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < n_pairs; i += 512) {
    const int e = topk_ids[i] - lo_expert;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E_local)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  const int c = (tid < E_local) ? cnt[tid] : 0;
  const int b = (tid < E_local) ? int(exp_bucket_dn[tid]) : -1;
  const int tc = (c > 0) ? ((c + rows_per_tile - 1) / rows_per_tile) : 0;
  int pc = c;
  int pt0 = (b == 0) ? tc : 0, pt1 = (b == 1) ? tc : 0, pt2 = (b == 2) ? tc : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int nc = __shfl_up_sync(0xffffffffu, pc, d);  if (lane >= d) pc += nc;
    int n0 = __shfl_up_sync(0xffffffffu, pt0, d); if (lane >= d) pt0 += n0;
    int n1 = __shfl_up_sync(0xffffffffu, pt1, d); if (lane >= d) pt1 += n1;
    int n2 = __shfl_up_sync(0xffffffffu, pt2, d); if (lane >= d) pt2 += n2;
  }
  if (lane == 31) { w_sum[warp] = pc; w_t[0][warp] = pt0; w_t[1][warp] = pt1; w_t[2][warp] = pt2; }
  __syncthreads();
  if (warp == 0 && lane < 16) {
    int wc = w_sum[lane], wt0 = w_t[0][lane], wt1 = w_t[1][lane], wt2 = w_t[2][lane];
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      int nc = __shfl_up_sync(0xffffu, wc, d);  if (lane >= d) wc += nc;
      int n0 = __shfl_up_sync(0xffffu, wt0, d); if (lane >= d) wt0 += n0;
      int n1 = __shfl_up_sync(0xffffu, wt1, d); if (lane >= d) wt1 += n1;
      int n2 = __shfl_up_sync(0xffffu, wt2, d); if (lane >= d) wt2 += n2;
    }
    w_sum[lane] = wc; w_t[0][lane] = wt0; w_t[1][lane] = wt1; w_t[2][lane] = wt2;
  }
  __syncthreads();
  const int ex_c = pc - c + (warp > 0 ? w_sum[warp - 1] : 0);
  if (tid < E_local && tc > 0) {
    const int pt_my = (b == 0) ? pt0 : (b == 1) ? pt1 : pt2;
    const int ex_t = pt_my - tc + (warp > 0 ? w_t[b][warp - 1] : 0);
    for (int k = 0; k < tc; ++k) {
      const int start = k * rows_per_tile;
      R.tiles[b * tile_stride + ex_t + k] = make_int4(tid, ex_c + start, min(rows_per_tile, c - start), b);
    }
  }
  if (tid == 511) {
    R.counts[0] = w_t[0][15];
    R.counts[2] = w_t[1][15];
    R.counts[3] = w_t[2][15];
  }
}

// -----------------------------------------------------------------------------
// Method 3: In-CTA 3-Code Switch (dec8_cp42_sw3 & pref_k128_sw3)
// -----------------------------------------------------------------------------
template <int C, bool kByToken>
__device__ __forceinline__ void dec8_body_sw(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_idx, int4 T0,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16, unsigned char* smem) {
  using S = Spec<C>;
  constexpr int W = S::words, kAccBias = 0x4B400000;
  constexpr bool kK128 = (W <= 28);
  constexpr int STAGES = kK128 ? 3 : 4, QPS = kK128 ? 2 : 1;
  constexpr uint32_t WBUF_B = 2u * QPS * W * 16u;
  const int bn = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3, n_quads = K >> 6, n_blks = K >> 7;
  const int src_row_g = (g < T0.z) ? (kByToken ? (R.sorted[T0.y + g] / topk) : (T0.y + g)) : -1;
  const uint4* xrow = (src_row_g >= 0) ? (x_quads + int64_t(src_row_g) * n_quads * 4 + t) : nullptr;
  const int src_r0 = (2 * t < T0.z)     ? (kByToken ? (R.sorted[T0.y + 2 * t] / topk)     : (T0.y + 2 * t))     : -1;
  const int src_r1 = (2 * t + 1 < T0.z) ? (kByToken ? (R.sorted[T0.y + 2 * t + 1] / topk) : (T0.y + 2 * t + 1)) : -1;
  const uint4* wptr = (kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down) + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  constexpr int W_STEP = 8 * W;
  CodeRegs<C, true> cr(lane);
  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * (STAGES * WBUF_B);
  int acc[2][4] = {{kAccBias, kAccBias, kAccBias, kAccBias}, {kAccBias, kAccBias, kAccBias, kAccBias}};
  float facc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const uint4 zero = make_uint4(0, 0, 0, 0);
  uint64_t l2_pol;
  if (T0.w == 1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
  else           asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(l2_pol));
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
  } else {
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
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int col0 = bn * 128;
  const ExpertDesc& E = experts[T0.x];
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
  for (int r = warp; r < T0.z; r += 4) {
    const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
    float v[4] = {vf.x, vf.y, vf.z, vf.w};
    unrotate128_contig_f32(v, rot_out, norm_out, lane);
    if (rot_out > 1 && out_signs) {
      const int gc0 = col0 + 4 * lane; const uint32_t os4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu;
      if (os4 & 1u) v[0] = -v[0]; if (os4 & 2u) v[1] = -v[1]; if (os4 & 4u) v[2] = -v[2]; if (os4 & 8u) v[3] = -v[3];
    }
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
    uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(y_bf16 + int64_t(T0.y + r) * N + col0 + 4 * lane) = pack;
  }
}

template <int C0, int C1, int C2, bool kByToken>
__global__ void __launch_bounds__(128, 6) dec8_cp42_sw3(
    const ExpertDesc* __restrict__ experts, RouteBuf R,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int tile_idx = blockIdx.y;
  if (tile_idx >= R.counts[0]) return;
  const int4 T0 = R.tiles[tile_idx];
  const int code = kByToken ? experts[T0.x].code_gu : experts[T0.x].code_down;
  const int bn = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int src_r0 = (2 * t < T0.z)     ? (kByToken ? (R.sorted[T0.y + 2 * t] / topk)     : (T0.y + 2 * t))     : -1;
  const int src_r1 = (2 * t + 1 < T0.z) ? (kByToken ? (R.sorted[T0.y + 2 * t + 1] / topk) : (T0.y + 2 * t + 1)) : -1;
  float facc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  if (code == C0)      dec8_u2_s2_kloop<C0, kByToken>(experts, T0, x_quads, x_scale_bm, M_in, K, bn, topk, R, smem, lane, warp, g, t, src_r0, src_r1, facc);
  else if (code == C1) dec8_u2_s2_kloop<C1, kByToken>(experts, T0, x_quads, x_scale_bm, M_in, K, bn, topk, R, smem, lane, warp, g, t, src_r0, src_r1, facc);
  else                 dec8_u2_s2_kloop<C2, kByToken>(experts, T0, x_quads, x_scale_bm, M_in, K, bn, topk, R, smem, lane, warp, g, t, src_r0, src_r1, facc);
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  const ExpertDesc& E = experts[T.x];
  const float centre = (code == C0) ? Spec<C0>::centre : (code == C1) ? Spec<C1>::centre : Spec<C2>::centre;
  dec8_epilogue_v3(facc, reinterpret_cast<float*>(smem), centre, x_wsum, src_r0, src_r1, T.y, T.z, bn * 128, N,
                   kByToken ? E.srow_gu : E.srow_down, kByToken ? E.os_gu : E.os_down,
                   kByToken ? E.unit_gu : E.unit_down, kByToken ? E.rot_out_gu : E.rot_out_down,
                   kByToken ? E.norm_out_gu : E.norm_out_down, warp, lane, g, t, y_bf16);
}

template <int C, bool kByToken, int KG, int TPW>
__device__ __forceinline__ void pref_body_sw(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int4 T0,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16, unsigned char* smem_raw, int* src_rows, float* row_cws) {
  using S = Spec<C>;
  constexpr int W = S::words, BM = 8 * KG, BN = 128 * TPW;
  constexpr uint32_t Q_X = BM * 64u, Q_W = 8u * TPW * W * 16u;
  constexpr uint32_t STAGE_X = 2u * Q_X, STAGE_W = 2u * Q_W, STAGE_SC = BM * 4u;
  constexpr uint32_t STAGE_B = STAGE_X + STAGE_W + STAGE_SC;
  constexpr int kAccBias = 0x4B400000;
  const int bn_big = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t_lane = lane & 3, g_lane = lane >> 2, n_quads = K >> 6, n_blks = K >> 7;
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
  const uint4* w_hyb = kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down;
  const uint4* w_ptr0 = w_hyb + ((int64_t(bn_big * TPW) * n_quads) * 8 + warp) * W + lane;
  const int64_t w_bn_stride = int64_t(n_quads) * 8 * W;
  const uint32_t w_dst_off = STAGE_X + warp * W * 16u + 16u * lane;
  auto issue_next = [&](int stg, int blk_idx) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
    if (x_ptr) { cp_async16(sbase + x_smem_off, x_ptr); cp_async16(sbase + Q_X + x_smem_off, x_ptr + 64); x_ptr += 128; }
#pragma unroll
    for (int j = 0; j < TPW; ++j) {
      const uint4* wp = w_ptr0 + j * w_bn_stride;
      const uint32_t wd = sbase + w_dst_off + j * 8u * W * 16u;
      cp_async_tile_lane<W>(wd, wp, lane);
      cp_async_tile_lane<W>(wd + Q_W, wp + 8 * W, lane);
    }
    w_ptr0 += 16 * W;
    if (tid < BM) st_shared_f32(sbase + STAGE_X + STAGE_W + 4u * tid, (sc_sr >= 0) ? __ldg(x_scale_bm + int64_t(blk_idx) * M_in + sc_sr) : 0.f);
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
      if (nxt < n_blks) issue_next(nxt & 1, nxt); else asm volatile("cp.async.commit_group;" ::: "memory");
      const uint32_t sbase = smem_stage + cur * STAGE_B;
      const uint32_t sc_base = sbase + STAGE_X + STAGE_W + 8u * t_lane;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t b_base = sbase + sub * Q_X + b_row_off;
        const uint32_t w_sub = sbase + STAGE_X + sub * Q_W;
        if constexpr (TPW == 1) {
          uint32_t a[4];
          cr.template decode_half_u2<0>(w_sub + warp * W * 16u, a, lane);
          uint32_t b_cur[4], b_nxt[4];
          ldmatrix4(b_base + vec0, b_cur);
#pragma unroll
          for (int g = 0; g < KGE; g += 2) {
            if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec0, b_nxt); else ldmatrix4(b_base + vec1, b_nxt);
            mma_u8s8(acc[0][g], a, b_cur[0], b_cur[1]); mma_u8s8(acc[0][g + 1], a, b_cur[2], b_cur[3]);
            b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3];
          }
          cr.template decode_half_u2<1>(w_sub + warp * W * 16u, a, lane);
#pragma unroll
          for (int g = 0; g < KGE; g += 2) {
            if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec1, b_nxt);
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
            if (g + 2 < KGE) { b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3]; }
          }
        } else {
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
              if (g + 2 < KGE) ldmatrix4(b_base + (g + 2) * 512u + vec0, b_nxt); else ldmatrix4(b_base + vec1, b_nxt);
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
  const int col0 = bn_big * BN;
  if (tid < BM) { const int sr = src_rows[tid]; row_cws[tid] = (sr >= 0) ? __fmul_rn(S::centre, __ldg(x_wsum + sr)) : 0.f; }
  __syncthreads();
  const ExpertDesc& E = experts[T0.x];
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
      if (8 * g_off >= T0.z) return;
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
        if (lr_i < T0.z) {
          const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
          float v[4] = {vf.x, vf.y, vf.z, vf.w};
          unrotate128_contig_f32(v, rot_out, norm_out, lane);
          if (os_bits4 & 1u) v[0] = -v[0]; if (os_bits4 & 2u) v[1] = -v[1];
          if (os_bits4 & 4u) v[2] = -v[2]; if (os_bits4 & 8u) v[3] = -v[3];
          __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
          uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
          *reinterpret_cast<uint2*>(y_bf16 + int64_t(T0.y + lr_i) * N + c0 + 4 * lane) = pack;
        }
      }
      __syncthreads();
    };
    flush_half(0);
    if constexpr (KG > 4) flush_half(4);
  }
}

template <int C0, int C1, int C2, bool kByToken>
__global__ void __launch_bounds__(128, 2) pref_k128_4w_sw3(
    const ExpertDesc* __restrict__ experts, RouteBuf R,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int tile_idx = blockIdx.y;
  if (tile_idx >= R.counts[0]) return;
  const int4 T0 = R.tiles[tile_idx];
  const int code = kByToken ? experts[T0.x].code_gu : experts[T0.x].code_down;
  const int bn = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t_lane = lane & 3, g_lane = lane >> 2;
  const float centre = (code == C0) ? Spec<C0>::centre : (code == C1) ? Spec<C1>::centre : Spec<C2>::centre;
  __shared__ int src_rows[64];
  __shared__ float row_cws[64];
  if (tid < 64) {
    const int sr = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
    src_rows[tid] = sr;
    row_cws[tid] = (sr >= 0) ? __fmul_rn(centre, __ldg(x_wsum + sr)) : 0.f;
  }
  __syncthreads();
  float facc[2][8][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 8; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;
  if (code == C0)      p64_4w_kloop<C0, kByToken, false>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, bn, smem_raw, tid, lane, warp, t_lane, facc);
  else if (code == C1) p64_4w_kloop<C1, kByToken, false>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, bn, smem_raw, tid, lane, warp, t_lane, facc);
  else                 p64_4w_kloop<C2, kByToken, false>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, bn, smem_raw, tid, lane, warp, t_lane, facc);
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  const ExpertDesc& E = experts[T.x];
  p64_4w_epilogue_q8(facc, reinterpret_cast<float*>(smem_raw), row_cws, T.y, T.z, bn * 128, N,
                     kByToken ? E.srow_gu : E.srow_down, kByToken ? E.os_gu : E.os_down,
                     kByToken ? E.unit_gu : E.unit_down, kByToken ? E.rot_out_gu : E.rot_out_down,
                     kByToken ? E.norm_out_gu : E.norm_out_down, warp, lane, t_lane, g_lane, y_bf16);
}

template <int C0, int C1, int C2, bool kByToken, int KG, int TPW>
__global__ void __launch_bounds__(256, 2) pref_k128_sw3(
    const ExpertDesc* __restrict__ experts, RouteBuf R,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  constexpr int BM = 8 * KG;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int tile_idx = blockIdx.y;
  if (tile_idx >= R.counts[0]) return;
  const int4 T0 = R.tiles[tile_idx];
  const int tid = threadIdx.x;
  __shared__ int src_rows[BM];
  __shared__ float row_cws[BM];
  if (tid < BM) src_rows[tid] = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
  __syncthreads();
  const int code = kByToken ? experts[T0.x].code_gu : experts[T0.x].code_down;
  if (code == C0)      pref_body_sw<C0, kByToken, KG, TPW>(experts, R, T0, x_row, x_scale_bm, x_wsum, M_in, N, K, topk, y_bf16, smem_raw, src_rows, row_cws);
  else if (code == C1) pref_body_sw<C1, kByToken, KG, TPW>(experts, R, T0, x_row, x_scale_bm, x_wsum, M_in, N, K, topk, y_bf16, smem_raw, src_rows, row_cws);
  else                 pref_body_sw<C2, kByToken, KG, TPW>(experts, R, T0, x_row, x_scale_bm, x_wsum, M_in, N, K, topk, y_bf16, smem_raw, src_rows, row_cws);
}

// -----------------------------------------------------------------------------
// Mixed-Code 0-Bit Conformance Gate (verifies ALL 3 methods == A8-FP64 ref!)
// -----------------------------------------------------------------------------
