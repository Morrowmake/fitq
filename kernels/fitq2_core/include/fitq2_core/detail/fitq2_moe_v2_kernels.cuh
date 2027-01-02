// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 Ampere MoE Kernel Extensions (Normative IEEE-754 Arithmetic)
//
// Specialized MoE dispatch kernels:
//   1. moe_route_and_convert_a8_v2_kernel : fused 1-launch route+convert_a8 (T<=256, n_pairs<=2048, E<=256)
//   2. moe_combine_v4_kernel              : 1-warp/256-col route-parallel combine (T<=256, 16B coalesced)
//   3. dec8_wk_canon_gen (WK=2 & WK=4)    : intra-CTA K-split with SMEM canonical int32 K128 fold
//   4. pref_k128_tok16_gen                : 4-warp BM=16 BN=128
//   5. pref_k128_p32x128_gen              : 4-warp BM=32 BN=128
//   6. pref_k128_tok16_paired_gu_gen +    : fused Gate+Up+BF16-round+clamped-SwiGLU+WHT128+A8 (rot_in_down=128)
//      pref_k128_tok16_down_blkws           reading per-block ws_dn_blk left-to-right in epilogue
//   7. Matching InCTA-Sw3 mixed-code wrappers for all 8 adjacent 3-code triplets.
#pragma once

#include "fitq2_moe_common.cuh"

namespace fitq2_moe {

constexpr size_t kMaxOptinSmemSm80 = 163840u;
constexpr size_t kMaxOptinSmemSm86 = 101376u;
constexpr size_t kMaxOptinSmem = kMaxOptinSmemSm80;  // sm_80 default; sm_86 callers size explicitly <= kMaxOptinSmemSm86

// -----------------------------------------------------------------------------
// 1. Fused single-launch route_and_convert_a8 (T <= 256, n_pairs <= 2048, E_local <= 256)
//    Zero stack frame (uint32_t done_mask for n_pairs <= 16), 0/0 spills.
// -----------------------------------------------------------------------------
template <bool kQuadOut>
__global__ void __launch_bounds__(256) moe_route_and_convert_a8_v2_kernel(
    const int* __restrict__ topk_ids, int n_pairs, int lo_expert, int E_local, int rows_per_tile, RouteBuf R,
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int K, int rot_in, float norm_in,
    int8_t* __restrict__ a_out, float* __restrict__ scale_bm, float* __restrict__ wsum_out, int T) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (blockIdx.x == 0) {
    if (n_pairs <= 16) {
      __shared__ int s_e[16];
      if (tid < n_pairs) {
        const int e = topk_ids[tid] - lo_expert;
        s_e[tid] = (static_cast<unsigned>(e) < static_cast<unsigned>(E_local)) ? e : -1;
      }
      __syncthreads();
      if (tid == 0) {
        int pos = 0, nt = 0;
        uint32_t done_mask = 0u;
        for (int i = 0; i < n_pairs; ++i) {
          if (done_mask & (1u << i)) continue;
          const int e = s_e[i];
          if (e < 0) { R.place[i] = -1; done_mask |= (1u << i); continue; }
          const int start = pos;
          int c = 0;
          for (int j = i; j < n_pairs; ++j) {
            if (!(done_mask & (1u << j)) && s_e[j] == e) {
              R.sorted[pos] = j; R.place[j] = pos;
              ++pos; ++c; done_mask |= (1u << j);
            }
          }
          const int tc = (c + rows_per_tile - 1) / rows_per_tile;
          for (int k = 0; k < tc; ++k) {
            const int st = k * rows_per_tile;
            R.tiles[nt++] = make_int4(e, start + st, min(rows_per_tile, c - st), tc);
          }
        }
        R.counts[0] = nt;
        R.counts[1] = pos;
      }
      return;
    }

    __shared__ int cnt[256];
    __shared__ int off[256];
    __shared__ uint32_t w_pack[8];
    cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n_pairs; i += 256) {
      const int e = topk_ids[i] - lo_expert;
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E_local)) atomicAdd(&cnt[e], 1);
      else R.place[i] = -1;
    }
    __syncthreads();
    const uint32_t c = (tid < E_local) ? uint32_t(cnt[tid]) : 0u;
    const uint32_t tc = (c > 0u) ? ((c + uint32_t(rows_per_tile) - 1u) / uint32_t(rows_per_tile)) : 0u;
    uint32_t p = (c << 16) | tc;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { uint32_t np = __shfl_up_sync(0xffffffffu, p, d); if (lane >= d) p += np; }
    if (lane == 31) w_pack[warp] = p;
    __syncthreads();
    if (warp == 0 && lane < 8) {
      uint32_t wp = w_pack[lane];
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) { uint32_t np = __shfl_up_sync(0xffu, wp, d); if (lane >= d) wp += np; }
      w_pack[lane] = wp;
    }
    __syncthreads();
    const uint32_t base = (warp > 0) ? w_pack[warp - 1] : 0u;
    const int ex_c = int((p >> 16) - c + (base >> 16));
    const int ex_t = int((p & 0xFFFFu) - tc + (base & 0xFFFFu));
    if (tid < E_local) {
      off[tid] = ex_c;
      for (int k = 0; k < int(tc); ++k) {
        const int start = k * rows_per_tile;
        R.tiles[ex_t + k] = make_int4(tid, ex_c + start, min(rows_per_tile, int(c) - start), int(tc));
      }
    }
    if (tid == 255) { const uint32_t tot = w_pack[7]; R.counts[0] = int(tot & 0xFFFFu); R.counts[1] = int(tot >> 16); }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += 256) {
      const int e = topk_ids[i] - lo_expert;
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E_local)) {
        const int pos = atomicAdd(&off[e], 1);
        R.sorted[pos] = i; R.place[i] = pos;
      }
    }
    return;
  }

  // CTAs 1..T: zero-SMEM WHT-256 convert_a8
  const int row = blockIdx.x - 1;
  if (row >= T) return;
  const int n_blks = K >> 7;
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
      float ws0 = quant_b128_write<kQuadOut>(v0, blk,     row, T, lane, out32, scale_bm);
      float ws1 = quant_b128_write<kQuadOut>(v1, blk + 1, row, T, lane, out32, scale_bm);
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
      float ws0 = quant_b128_write<kQuadOut>(v, blk, row, T, lane, out32, scale_bm);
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

// -----------------------------------------------------------------------------
// 2. Route-parallel 1-warp-per-256-cols moe_combine_v4 (T <= 256, normal-cached 16B)
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(32) moe_combine_v4_kernel(
    const float* __restrict__ topk_weights, RouteBuf R, const __nv_bfloat16* __restrict__ y_down,
    int H, int topk, __nv_bfloat16* __restrict__ y_out) {
  const int lane = threadIdx.x, tok = blockIdx.y, v = blockIdx.x * 32 + lane;
  const int my_pair = tok * topk + lane;
  const int my_p = (lane < topk) ? __ldg(R.place + my_pair) : -1;
  const float my_w = (lane < topk && my_p >= 0) ? __ldg(topk_weights + my_pair) : 0.0f;
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < topk; ++k) {
    const int p = __shfl_sync(0xffffffffu, my_p, k);
    if (p < 0) continue;
    const float w = __shfl_sync(0xffffffffu, my_w, k);
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(y_down + int64_t(p) * H) + v);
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
  reinterpret_cast<uint4*>(y_out + int64_t(tok) * H)[v] = res;
}

// -----------------------------------------------------------------------------
// 3. Intra-CTA Warp-Private K-Split (WK=2 & WK=4) with SMEM-Canonical 0-Bit Fold
//    v3: MAXR=4 zero-barrier mode when smem <= 81,920 B (preserves occ=2!)
// -----------------------------------------------------------------------------
template <int C, int WK, int MAXR = 2>
static inline size_t smem_wk_canon(int K) {
  constexpr int W = Spec<C>::words;
  return std::max(size_t(4 * WK) * 2u * 4u * W * 16u + size_t(K / 128) * size_t(MAXR) * 128u * 4u, size_t(8u * 132u * 4u));
}

template <int C, bool kByToken, int WK, int MAXR = 2>
__device__ __forceinline__ void dec8_wk_canon_body(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_idx, int4 T0,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16, unsigned char* smem) {
  using S = Spec<C>;
  constexpr int W = S::words, kAccBias = 0x4B400000, STAGES = 2;
  constexpr uint32_t WBUF_B = 4u * W * 16u;
  const int bn = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int gwarp = tid >> 5, wk = gwarp >> 2, warp = gwarp & 3;
  const int g = lane >> 2, t = lane & 3, n_quads = K >> 6, n_blks = K >> 7;
  const uint4 zero = make_uint4(0, 0, 0, 0);
  const uint32_t w_total_bytes = uint32_t(4 * WK) * STAGES * WBUF_B;
  const uint32_t wbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + gwarp * (STAGES * WBUF_B);
  constexpr int W_STEP = 8 * W;

  uint64_t l2_pol;
  if (T0.w == 1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
  else           asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(l2_pol));

  if (T0.z <= MAXR) {
    int* s_blk = reinterpret_cast<int*>(smem + w_total_bytes);
    const int src_row_g = (g < T0.z) ? (kByToken ? (R.sorted[T0.y + g] / topk) : (T0.y + g)) : -1;
    const uint4* xrow = (src_row_g >= 0) ? (x_quads + int64_t(src_row_g) * n_quads * 4 + t) : nullptr;
    const uint4* wbase_ptr = (kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down) + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
    {
      CodeRegs<C, true> cr(lane);
      auto issue_blk = [&](int stg, int blk) {
        const uint4* wp = wbase_ptr + int64_t(2 * blk) * W_STEP;
        const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
        cp_async_tile_lane_hint<W>(dst + 0u * W * 16u, wp, lane, l2_pol);
        cp_async_tile_lane_hint<W>(dst + 1u * W * 16u, wp + W, lane, l2_pol);
        cp_async_tile_lane_hint<W>(dst + 2u * W * 16u, wp + W_STEP, lane, l2_pol);
        cp_async_tile_lane_hint<W>(dst + 3u * W * 16u, wp + W_STEP + W, lane, l2_pol);
        asm volatile("cp.async.commit_group;" ::: "memory");
      };
      if (wk < n_blks) issue_blk(0, wk); else asm volatile("cp.async.commit_group;" ::: "memory");
      int cur = 0;
#pragma unroll 1
      for (int blk = wk; blk < n_blks; blk += WK) {
        const int nxt = blk + WK;
        if (nxt < n_blks) issue_blk(cur ^ 1, nxt); else asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        const uint4 xq0 = xrow ? xrow[4 * (2 * blk)] : zero, xq1 = xrow ? xrow[4 * (2 * blk + 1)] : zero;
        const uint32_t cb0 = wbase + cur * WBUF_B;
        int acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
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
        if (t < (MAXR / 2)) {
          const int r0 = 2 * t, r1 = 2 * t + 1;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int lc0 = (2 * warp + j) * 16 + g;
            if (r0 < T0.z) {
              s_blk[(blk * MAXR + r0) * 128 + lc0]     = acc[j][0];
              s_blk[(blk * MAXR + r0) * 128 + lc0 + 8] = acc[j][2];
            }
            if (r1 < T0.z) {
              s_blk[(blk * MAXR + r1) * 128 + lc0]     = acc[j][1];
              s_blk[(blk * MAXR + r1) * 128 + lc0 + 8] = acc[j][3];
            }
          }
        }
        cur ^= 1;
      }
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
    for (int idx = tid; idx < T.z * 128; idx += 128 * WK) {
      const int r = idx >> 7, col = idx & 127;
      const int src_r = kByToken ? (R.sorted[T.y + r] / topk) : (T.y + r);
      float facc = 0.f;
      for (int blk = 0; blk < n_blks; ++blk) {
        const float sc = __ldg(x_scale_bm + int64_t(blk) * M_in + src_r);
        facc = fmaf(float(s_blk[(blk * MAXR + r) * 128 + col]), sc, facc);
      }
      const float cws = __fmul_rn(S::centre, __ldg(x_wsum + src_r));
      const float sr = __fmul_rn(__ldg(s_row + col0 + col), unit);
      ep_y[r * EP + col] = __fmul_rn(__fsub_rn(facc, cws), sr);
    }
    __syncthreads();
    if (gwarp < T.z) {
      const int r = gwarp;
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
    return;
  }

  // Fallback for T0.z > 2
  int fb_src_r0 = -1, fb_src_r1 = -1;
  float fb_facc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  if (wk == 0) {
    const int src_row_g = (g < T0.z) ? (kByToken ? (R.sorted[T0.y + g] / topk) : (T0.y + g)) : -1;
    const uint4* xrow = (src_row_g >= 0) ? (x_quads + int64_t(src_row_g) * n_quads * 4 + t) : nullptr;
    fb_src_r0 = (2 * t < T0.z)     ? (kByToken ? (R.sorted[T0.y + 2 * t] / topk)     : (T0.y + 2 * t))     : -1;
    fb_src_r1 = (2 * t + 1 < T0.z) ? (kByToken ? (R.sorted[T0.y + 2 * t + 1] / topk) : (T0.y + 2 * t + 1)) : -1;
    const uint4* wptr = (kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down) + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
    int acc[2][4] = {{kAccBias, kAccBias, kAccBias, kAccBias}, {kAccBias, kAccBias, kAccBias, kAccBias}};
    {
      CodeRegs<C, true> cr(lane);
      auto issue_blk = [&](int stg) {
        const uint32_t dst = wbase + stg * WBUF_B + 16u * lane;
        cp_async_tile_lane_hint<W>(dst + 0u * W * 16u, wptr, lane, l2_pol);
        cp_async_tile_lane_hint<W>(dst + 1u * W * 16u, wptr + W, lane, l2_pol);
        cp_async_tile_lane_hint<W>(dst + 2u * W * 16u, wptr + W_STEP, lane, l2_pol);
        cp_async_tile_lane_hint<W>(dst + 3u * W * 16u, wptr + W_STEP + W, lane, l2_pol);
        wptr += 2 * W_STEP;
        asm volatile("cp.async.commit_group;" ::: "memory");
      };
      if (0 < n_blks) issue_blk(0); else asm volatile("cp.async.commit_group;" ::: "memory");
      int cur = 0;
#pragma unroll 1
      for (int blk = 0; blk < n_blks; ++blk) {
        if (blk + 1 < n_blks) issue_blk(cur ^ 1); else asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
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
        const float sc0 = (fb_src_r0 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + fb_src_r0) : 0.f;
        const float sc1 = (fb_src_r1 >= 0) ? __ldg(x_scale_bm + int64_t(blk) * M_in + fb_src_r1) : 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          fb_facc[j][0] = fmaf(__fsub_rn(__int_as_float(acc[j][0]), 12582912.0f), sc0, fb_facc[j][0]);
          fb_facc[j][1] = fmaf(__fsub_rn(__int_as_float(acc[j][1]), 12582912.0f), sc1, fb_facc[j][1]);
          fb_facc[j][2] = fmaf(__fsub_rn(__int_as_float(acc[j][2]), 12582912.0f), sc0, fb_facc[j][2]);
          fb_facc[j][3] = fmaf(__fsub_rn(__int_as_float(acc[j][3]), 12582912.0f), sc1, fb_facc[j][3]);
          acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = kAccBias;
        }
        cur ^= 1;
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
  }
  __syncthreads();
  if (wk == 0) {
    const int4 T = R.tiles[tile_idx]; const int col0 = bn * 128; const ExpertDesc& E = experts[T.x];
    const float* s_row = kByToken ? E.srow_gu : E.srow_down; const float unit = kByToken ? E.unit_gu : E.unit_down;
    constexpr int EP = 132; float* ep_y = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int lc0 = (2 * warp + j) * 16 + g, o0 = col0 + lc0;
      const float sr0 = __fmul_rn(__ldg(s_row + o0), unit), sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
      if (fb_src_r0 >= 0) { const float cws = __fmul_rn(S::centre, __ldg(x_wsum + fb_src_r0)); ep_y[(2 * t) * EP + lc0] = __fmul_rn(__fsub_rn(fb_facc[j][0], cws), sr0); ep_y[(2 * t) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(fb_facc[j][2], cws), sr8); }
      if (fb_src_r1 >= 0) { const float cws = __fmul_rn(S::centre, __ldg(x_wsum + fb_src_r1)); ep_y[(2 * t + 1) * EP + lc0] = __fmul_rn(__fsub_rn(fb_facc[j][1], cws), sr0); ep_y[(2 * t + 1) * EP + lc0 + 8] = __fmul_rn(__fsub_rn(fb_facc[j][3], cws), sr8); }
    }
  }
  __syncthreads();
  if (wk == 0) {
    const int4 T = R.tiles[tile_idx]; const int col0 = bn * 128; const ExpertDesc& E = experts[T.x];
    const uint32_t* out_signs = kByToken ? E.os_gu : E.os_down;
    const int rot_out = kByToken ? E.rot_out_gu : E.rot_out_down;
    const float norm_out = kByToken ? E.norm_out_gu : E.norm_out_down;
    constexpr int EP = 132; float* ep_y = reinterpret_cast<float*>(smem);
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
}

template <int C, bool kByToken, int WK, int MAXR = 2>
__global__ void __launch_bounds__(128 * WK, WK == 2 ? 2 : 1) dec8_wk_canon_gen(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_offset, int tile_count_idx,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int local_tile = blockIdx.y;
  if (local_tile >= R.counts[tile_count_idx]) return;
  const int tile_idx = tile_offset + local_tile;
  dec8_wk_canon_body<C, kByToken, WK, MAXR>(experts, R, tile_idx, R.tiles[tile_idx], x_quads, x_scale_bm, x_wsum, M_in, N, K, topk, y_bf16, smem);
}

// -----------------------------------------------------------------------------
// 4. v3 4-Warp TOK=16 (BM=16, BN=128, j-outer + cp.async 4B scales + lb6 occ=6!)
//    Hoisted epilogue shared across single-code and Sw3; kReadBlkWs for PairedGU.
// -----------------------------------------------------------------------------
template <int C>
static inline size_t smem_tok16() {
  constexpr int W = Spec<C>::words;
  return std::max(size_t(2u) * (2u * 16u * 64u + 2u * 8u * W * 16u + 16u * 4u), size_t(16u * 132u * 4u));
}

template <int C, bool kByToken>
__device__ __forceinline__ void pref_tok16_kloop(
    const ExpertDesc* __restrict__ experts, int4 T0, const int* src_rows,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm,
    int M_in, int K, int bn, unsigned char* smem_raw,
    int tid, int lane, int warp, int t_lane, float (&facc)[2][2][4]) {
  using S = Spec<C>;
  constexpr int W = S::words, BM = 16;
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
  const int x_sub = tid >> 6, xr = (tid >> 2) & 15, xc4 = tid & 3;
  const int x_src_r = src_rows[xr];
  const int8_t* x_ptr = (x_src_r >= 0) ? (x_row + int64_t(x_src_r) * K + x_sub * 64 + xc4 * 16) : nullptr;
  const uint32_t x_smem_off = x_sub * Q_X + xr * 64u + ((xc4 ^ (((xr & 7) >> 1) & 3)) * 16u);
  const int sc_sr = (tid < BM) ? src_rows[tid] : -1;

  const uint4* w_hyb = kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down;
  const uint4* w_ptr = w_hyb + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  const uint32_t w_dst_off = STAGE_X + (2 * warp) * W * 16u + 16u * lane;

  auto issue_blk = [&](int stg, int blk_idx) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
    if (x_ptr) { cp_async16(sbase + x_smem_off, x_ptr); x_ptr += 128; }
    cp_async_tile_lane<W>(sbase + w_dst_off, w_ptr, lane);
    cp_async_tile_lane<W>(sbase + w_dst_off + W * 16u, w_ptr + W, lane);
    cp_async_tile_lane<W>(sbase + w_dst_off + Q_W, w_ptr + 8 * W, lane);
    cp_async_tile_lane<W>(sbase + w_dst_off + Q_W + W * 16u, w_ptr + 9 * W, lane);
    w_ptr += 16 * W;
    if (tid < BM) {
      const float* psc = (sc_sr >= 0) ? (x_scale_bm + int64_t(blk_idx) * M_in + sc_sr) : x_scale_bm;
      cp_async4_ca(sbase + STAGE_X + STAGE_W + 4u * tid, psc, sc_sr >= 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  issue_blk(0, 0);
  const int tile_rows = T0.z;
  auto run_kloop = [&](auto kg_tag) {
    constexpr int KGE = decltype(kg_tag)::value;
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
          uint32_t a[4], b0[4], b1[4];
          if constexpr (KGE == 1) {
            uint32_t t0[2], t1[2];
            ldmatrix2(sbase + sub * Q_X + lr * 64u + vec0, t0); ldmatrix2(sbase + sub * Q_X + lr * 64u + vec1, t1);
            b0[0] = t0[0]; b0[1] = t0[1]; b1[0] = t1[0]; b1[1] = t1[1];
          } else { ldmatrix4(b_base + vec0, b0); ldmatrix4(b_base + vec1, b1); }
          cr.template decode_half_u2<0>(w_sub, a, lane);
          mma_u8s8(acc[0], a, b0[0], b0[1]);
          if constexpr (KGE == 2) mma_u8s8(acc[1], a, b0[2], b0[3]);
          cr.template decode_half_u2<1>(w_sub, a, lane);
          mma_u8s8(acc[0], a, b1[0], b1[1]);
          if constexpr (KGE == 2) mma_u8s8(acc[1], a, b1[2], b1[3]);
          if (sub == 1) {
            const float2 s0 = ld_shared_f2(sc_base);
            facc[j][0][0] = fmaf(__fsub_rn(__int_as_float(acc[0][0]), 12582912.0f), s0.x, facc[j][0][0]);
            facc[j][0][1] = fmaf(__fsub_rn(__int_as_float(acc[0][1]), 12582912.0f), s0.y, facc[j][0][1]);
            facc[j][0][2] = fmaf(__fsub_rn(__int_as_float(acc[0][2]), 12582912.0f), s0.x, facc[j][0][2]);
            facc[j][0][3] = fmaf(__fsub_rn(__int_as_float(acc[0][3]), 12582912.0f), s0.y, facc[j][0][3]);
            if constexpr (KGE == 2) {
              const float2 s1 = ld_shared_f2(sc_base + 32u);
              facc[j][1][0] = fmaf(__fsub_rn(__int_as_float(acc[1][0]), 12582912.0f), s1.x, facc[j][1][0]);
              facc[j][1][1] = fmaf(__fsub_rn(__int_as_float(acc[1][1]), 12582912.0f), s1.y, facc[j][1][1]);
              facc[j][1][2] = fmaf(__fsub_rn(__int_as_float(acc[1][2]), 12582912.0f), s1.x, facc[j][1][2]);
              facc[j][1][3] = fmaf(__fsub_rn(__int_as_float(acc[1][3]), 12582912.0f), s1.y, facc[j][1][3]);
            }
          }
        }
      }
    }
  };
  if (tile_rows <= 8) run_kloop(std::integral_constant<int, 1>{});
  else                run_kloop(std::integral_constant<int, 2>{});
}

template <bool kByToken, bool kReadBlkWs>
__device__ __forceinline__ void pref_tok16_epilogue(
    float (&facc)[2][2][4], const ExpertDesc* __restrict__ experts, int4 T0,
    const int* src_rows, float* row_cws, float centre, const float* __restrict__ x_wsum,
    int N, int K, int bn, unsigned char* smem_raw,
    int tid, int lane, int warp, int t_lane, int g_lane, __nv_bfloat16* __restrict__ y_bf16) {
  constexpr int BM = 16, KG = 2, EP = 132;
  const int n_blks = K >> 7;
  if (tid < BM) {
    const int sr = src_rows[tid];
    float ws = 0.f;
    if (sr >= 0) {
      if constexpr (kReadBlkWs) {
        const float* p = x_wsum + int64_t(sr) * n_blks;
        for (int b = 0; b < n_blks; ++b) ws = __fadd_rn(ws, __ldg(p + b));
      } else {
        ws = __ldg(x_wsum + sr);
      }
    }
    row_cws[tid] = __fmul_rn(centre, ws);
  }
  __syncthreads();

  const int col0 = bn * 128;
  const ExpertDesc& E = experts[T0.x];
  const float* s_row = kByToken ? E.srow_gu : E.srow_down;
  const uint32_t* out_signs = kByToken ? E.os_gu : E.os_down;
  const float unit = kByToken ? E.unit_gu : E.unit_down;
  const int rot_out = kByToken ? E.rot_out_gu : E.rot_out_down;
  const float norm_out = kByToken ? E.norm_out_gu : E.norm_out_down;
  float* ep_y = reinterpret_cast<float*>(smem_raw);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int lc0 = (2 * warp + j) * 16 + g_lane, o0 = col0 + lc0;
    const float sr0 = __fmul_rn(__ldg(s_row + o0), unit), sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
#pragma unroll
    for (int g = 0; g < KG; ++g) {
      const int lr0 = 8 * g + 2 * t_lane, lr1 = lr0 + 1;
      if (lr0 < T0.z) { const float cws0 = row_cws[lr0]; ep_y[lr0 * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][g][0], cws0), sr0); ep_y[lr0 * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][g][2], cws0), sr8); }
      if (lr1 < T0.z) { const float cws1 = row_cws[lr1]; ep_y[lr1 * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][g][1], cws1), sr0); ep_y[lr1 * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][g][3], cws1), sr8); }
    }
  }
  __syncthreads();
  uint32_t os_bits4 = 0u;
  if (rot_out > 1 && out_signs) { const int gc0 = col0 + 4 * lane; os_bits4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu; }
  for (int r = warp; r < T0.z; r += 4) {
    const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
    float v[4] = {vf.x, vf.y, vf.z, vf.w};
    unrotate128_contig_f32(v, rot_out, norm_out, lane);
    if (os_bits4 & 1u) v[0] = -v[0]; if (os_bits4 & 2u) v[1] = -v[1];
    if (os_bits4 & 4u) v[2] = -v[2]; if (os_bits4 & 8u) v[3] = -v[3];
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
    uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(y_bf16 + int64_t(T0.y + r) * N + col0 + 4 * lane) = pack;
  }
}

template <int C, bool kByToken, bool kReadBlkWs = false>
__global__ void __launch_bounds__(128, 4) pref_k128_tok16_gen(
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
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t_lane = lane & 3, g_lane = lane >> 2;
  if (tid < 16) src_rows[tid] = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
  __syncthreads();
  float facc[2][2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 2; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;
  pref_tok16_kloop<C, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  pref_tok16_epilogue<kByToken, kReadBlkWs>(facc, experts, T, src_rows, row_cws, Spec<C>::centre, x_wsum, N, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, g_lane, y_bf16);
}

// -----------------------------------------------------------------------------
// 5. v3 4-Warp p32x128 (BM=32, BN=128, occ=4, single ldmatrix4 + cp.async 4B scales!)
//    Hoisted epilogue shared across single-code and Sw3.
// -----------------------------------------------------------------------------
template <int C>
static inline size_t smem_p32x128() {
  constexpr int W = Spec<C>::words;
  return std::max(size_t(2u) * (2u * 32u * 64u + 2u * 8u * W * 16u + 32u * 4u), size_t(32u * 132u * 4u));
}

template <int C, bool kByToken>
__device__ __forceinline__ void pref_p32x128_kloop(
    const ExpertDesc* __restrict__ experts, int4 T0, const int* src_rows,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm,
    int M_in, int K, int bn, unsigned char* smem_raw,
    int tid, int lane, int warp, int t_lane, float (&facc)[2][4][4]) {
  using S = Spec<C>;
  constexpr int W = S::words, BM = 32;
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
  const int xr = tid >> 2, xc4 = tid & 3;
  const int x_src_r = src_rows[xr];
  const int8_t* x_ptr = (x_src_r >= 0) ? (x_row + int64_t(x_src_r) * K + xc4 * 16) : nullptr;
  const uint32_t x_smem_off = xr * 64u + ((xc4 ^ (((xr & 7) >> 1) & 3)) * 16u);
  const int sc_sr = (tid < BM) ? src_rows[tid] : -1;

  const uint4* w_hyb = kByToken ? experts[T0.x].w_gu : experts[T0.x].w_down;
  const uint4* w_ptr = w_hyb + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
  const uint32_t w_dst_off = STAGE_X + (2 * warp) * W * 16u + 16u * lane;

  auto issue_blk = [&](int stg, int blk_idx) {
    const uint32_t sbase = smem_stage + stg * STAGE_B;
    if (x_ptr) { cp_async16(sbase + x_smem_off, x_ptr); cp_async16(sbase + Q_X + x_smem_off, x_ptr + 64); x_ptr += 128; }
    cp_async_tile_lane<W>(sbase + w_dst_off, w_ptr, lane);
    cp_async_tile_lane<W>(sbase + w_dst_off + W * 16u, w_ptr + W, lane);
    cp_async_tile_lane<W>(sbase + w_dst_off + Q_W, w_ptr + 8 * W, lane);
    cp_async_tile_lane<W>(sbase + w_dst_off + Q_W + W * 16u, w_ptr + 9 * W, lane);
    w_ptr += 16 * W;
    if (tid < BM) {
      const float* psc = (sc_sr >= 0) ? (x_scale_bm + int64_t(blk_idx) * M_in + sc_sr) : x_scale_bm;
      cp_async4_ca(sbase + STAGE_X + STAGE_W + 4u * tid, psc, sc_sr >= 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  issue_blk(0, 0);
  const int tile_rows = T0.z;
  auto run_kloop = [&](auto kg_tag) {
    constexpr int KGE = decltype(kg_tag)::value;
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
          for (int j = 0; j < 2; ++j) {
            mma_u8s8(acc[j][g], a[j], b_cur[0], b_cur[1]);
            mma_u8s8(acc[j][g + 1], a[j], b_cur[2], b_cur[3]);
          }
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
            mma_u8s8(acc[j][g], a[j], b_cur[0], b_cur[1]);
            mma_u8s8(acc[j][g + 1], a[j], b_cur[2], b_cur[3]);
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
  };
  if (tile_rows <= 16) run_kloop(std::integral_constant<int, 2>{});
  else                 run_kloop(std::integral_constant<int, 4>{});
}

template <bool kByToken>
__device__ __forceinline__ void pref_p32x128_epilogue(
    float (&facc)[2][4][4], const ExpertDesc* __restrict__ experts, int4 T0,
    const int* src_rows, float* row_cws, float centre, const float* __restrict__ x_wsum,
    int N, int bn, unsigned char* smem_raw,
    int tid, int lane, int warp, int t_lane, int g_lane, __nv_bfloat16* __restrict__ y_bf16) {
  constexpr int BM = 32, KG = 4, EP = 132;
  if (tid < BM) { const int sr = src_rows[tid]; row_cws[tid] = (sr >= 0) ? __fmul_rn(centre, __ldg(x_wsum + sr)) : 0.f; }
  __syncthreads();

  const int col0 = bn * 128;
  const ExpertDesc& E = experts[T0.x];
  const float* s_row = kByToken ? E.srow_gu : E.srow_down;
  const uint32_t* out_signs = kByToken ? E.os_gu : E.os_down;
  const float unit = kByToken ? E.unit_gu : E.unit_down;
  const int rot_out = kByToken ? E.rot_out_gu : E.rot_out_down;
  const float norm_out = kByToken ? E.norm_out_gu : E.norm_out_down;
  float* ep_y = reinterpret_cast<float*>(smem_raw);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int lc0 = (2 * warp + j) * 16 + g_lane, o0 = col0 + lc0;
    const float sr0 = __fmul_rn(__ldg(s_row + o0), unit), sr8 = __fmul_rn(__ldg(s_row + o0 + 8), unit);
#pragma unroll
    for (int g = 0; g < KG; ++g) {
      const int lr0 = 8 * g + 2 * t_lane, lr1 = lr0 + 1;
      if (lr0 < T0.z) { const float cws0 = row_cws[lr0]; ep_y[lr0 * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][g][0], cws0), sr0); ep_y[lr0 * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][g][2], cws0), sr8); }
      if (lr1 < T0.z) { const float cws1 = row_cws[lr1]; ep_y[lr1 * EP + lc0] = __fmul_rn(__fsub_rn(facc[j][g][1], cws1), sr0); ep_y[lr1 * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[j][g][3], cws1), sr8); }
    }
  }
  __syncthreads();
  uint32_t os_bits4 = 0u;
  if (rot_out > 1 && out_signs) { const int gc0 = col0 + 4 * lane; os_bits4 = (__ldg(out_signs + (gc0 >> 5)) >> (gc0 & 31)) & 0xFu; }
  for (int r = warp; r < T0.z; r += 4) {
    const float4 vf = *reinterpret_cast<const float4*>(ep_y + r * EP + 4 * lane);
    float v[4] = {vf.x, vf.y, vf.z, vf.w};
    unrotate128_contig_f32(v, rot_out, norm_out, lane);
    if (os_bits4 & 1u) v[0] = -v[0]; if (os_bits4 & 2u) v[1] = -v[1];
    if (os_bits4 & 4u) v[2] = -v[2]; if (os_bits4 & 8u) v[3] = -v[3];
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
    uint2 pack; pack.x = *reinterpret_cast<const uint32_t*>(&p0); pack.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(y_bf16 + int64_t(T0.y + r) * N + col0 + 4 * lane) = pack;
  }
}

template <int C, bool kByToken>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
__global__ void __launch_bounds__(128, 3) pref_k128_p32x128_gen(
#else
__global__ void __launch_bounds__(128, 4) pref_k128_p32x128_gen(
#endif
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
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t_lane = lane & 3, g_lane = lane >> 2;
  if (tid < 32) src_rows[tid] = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
  __syncthreads();
  float facc[2][4][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 4; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;
  pref_p32x128_kloop<C, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  pref_p32x128_epilogue<kByToken>(facc, experts, T, src_rows, row_cws, Spec<C>::centre, x_wsum, N, blockIdx.x, smem_raw, tid, lane, warp, t_lane, g_lane, y_bf16);
}

// -----------------------------------------------------------------------------
// 6. 4-Warp TOK=16 Fused PairedGU (rot_in_down == 128, explicit BF16 rounding -> 0-bit parity!)
// -----------------------------------------------------------------------------
template <int C>
static inline size_t smem_tok16_pgu() {
  constexpr int W = Spec<C>::words;
  return std::max(size_t(2u) * (2u * 16u * 64u + 2u * 16u * W * 16u + 16u * 4u), size_t(32u * 132u * 4u));
}

template <int C>
__device__ __forceinline__ void pref_tok16_pgu_body(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int4 T0,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int I, int H, int topk, int max_pairs, float swiglu_limit,
    int8_t* __restrict__ a_down, float* __restrict__ sc_down_bm, float* __restrict__ ws_down_blk,
    unsigned char* smem_raw, int* src_rows, float* row_cws) {
  using S = Spec<C>;
  constexpr int W = S::words, BM = 16, KG = 2;
  constexpr uint32_t Q_X = BM * 64u, Q_W = 16u * W * 16u;
  constexpr uint32_t STAGE_X = 2u * Q_X, STAGE_W = 2u * Q_W, STAGE_SC = BM * 4u;
  constexpr uint32_t STAGE_B = STAGE_X + STAGE_W + STAGE_SC;
  constexpr int kAccBias = 0x4B400000;
  constexpr float kNormDn = 0.08838834764831845f;

  const int bn = blockIdx.x, n_bn_half = I >> 7;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t_lane = lane & 3, g_lane = lane >> 2, n_quads = H >> 6, n_blks = H >> 7;
  const uint32_t smem_stage = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

  float facc[4][KG][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) for (int g = 0; g < KG; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;

  {
    CodeRegs<C, false> cr(lane);
    int acc[4][KG][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) for (int g = 0; g < KG; ++g) for (int i = 0; i < 4; ++i) acc[j][g][i] = kAccBias;

    const int lr = lane & 7, lv = (lane >> 3) & 1, b_swz = (lr >> 1) & 3;
    const uint32_t b_row_off = lr * 64u + (lane >> 4) * 512u;
    const uint32_t vec0 = static_cast<uint32_t>(((0 + lv) ^ b_swz) * 16u);
    const uint32_t vec1 = static_cast<uint32_t>(((2 + lv) ^ b_swz) * 16u);
    const int x_sub = tid >> 6, xr = (tid >> 2) & 15, xc4 = tid & 3;
    const int x_src_r = src_rows[xr];
    const int8_t* x_ptr = (x_src_r >= 0) ? (x_row + int64_t(x_src_r) * H + x_sub * 64 + xc4 * 16) : nullptr;
    const uint32_t x_smem_off = x_sub * Q_X + xr * 64u + ((xc4 ^ (((xr & 7) >> 1) & 3)) * 16u);
    const int sc_sr = (tid < BM) ? src_rows[tid] : -1;

    const int64_t w_u_delta = int64_t(n_bn_half) * int64_t(n_quads) * 8 * W;
    const uint4* w_g_ptr = experts[T0.x].w_gu + ((int64_t(bn) * n_quads) * 8 + 2 * warp) * W + lane;
    const uint32_t w_dst_g = STAGE_X + (2 * warp) * W * 16u + 16u * lane;

    auto issue_blk = [&](int stg, int blk_idx) {
      const uint32_t sbase = smem_stage + stg * STAGE_B;
      if (x_ptr) { cp_async16(sbase + x_smem_off, x_ptr); x_ptr += 128; }
      const uint4* w_u_ptr = w_g_ptr + w_u_delta;
      const uint32_t w_dst_u = w_dst_g + 8u * W * 16u;
      cp_async_tile_lane<W>(sbase + w_dst_g, w_g_ptr, lane);
      cp_async_tile_lane<W>(sbase + w_dst_g + W * 16u, w_g_ptr + W, lane);
      cp_async_tile_lane<W>(sbase + w_dst_g + Q_W, w_g_ptr + 8 * W, lane);
      cp_async_tile_lane<W>(sbase + w_dst_g + Q_W + W * 16u, w_g_ptr + 9 * W, lane);
      cp_async_tile_lane<W>(sbase + w_dst_u, w_u_ptr, lane);
      cp_async_tile_lane<W>(sbase + w_dst_u + W * 16u, w_u_ptr + W, lane);
      cp_async_tile_lane<W>(sbase + w_dst_u + Q_W, w_u_ptr + 8 * W, lane);
      cp_async_tile_lane<W>(sbase + w_dst_u + Q_W + W * 16u, w_u_ptr + 9 * W, lane);
      w_g_ptr += 16 * W;
      if (tid < BM) {
        const float* psc = (sc_sr >= 0) ? (x_scale_bm + int64_t(blk_idx) * M_in + sc_sr) : x_scale_bm;
        cp_async4_ca(sbase + STAGE_X + STAGE_W + 4u * tid, psc, sc_sr >= 0);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    issue_blk(0, 0);
    const int tile_rows = T0.z;
    auto run_kloop = [&](auto kg_tag) {
      constexpr int KGE = decltype(kg_tag)::value;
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
          const uint32_t w_sub = sbase + STAGE_X + sub * Q_W;
          uint32_t b0[4], b1[4];
          if constexpr (KGE == 1) {
            uint32_t t0[2], t1[2];
            ldmatrix2(sbase + sub * Q_X + lr * 64u + vec0, t0); ldmatrix2(sbase + sub * Q_X + lr * 64u + vec1, t1);
            b0[0] = t0[0]; b0[1] = t0[1]; b1[0] = t1[0]; b1[1] = t1[1];
          } else { ldmatrix4(b_base + vec0, b0); ldmatrix4(b_base + vec1, b1); }
          float2 s0{}, s1{};
          if (sub == 1) { s0 = ld_shared_f2(sc_base); if constexpr (KGE == 2) s1 = ld_shared_f2(sc_base + 32u); }
#pragma unroll
          for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              const int j = p * 2 + k;
              uint32_t a[4];
              cr.template decode_half_u2<0>(w_sub + (p * 8 + 2 * warp + k) * W * 16u, a, lane);
              mma_u8s8(acc[j][0], a, b0[0], b0[1]);
              if constexpr (KGE == 2) mma_u8s8(acc[j][1], a, b0[2], b0[3]);
              cr.template decode_half_u2<1>(w_sub + (p * 8 + 2 * warp + k) * W * 16u, a, lane);
              mma_u8s8(acc[j][0], a, b1[0], b1[1]);
              if constexpr (KGE == 2) mma_u8s8(acc[j][1], a, b1[2], b1[3]);
              if (sub == 1) {
                facc[j][0][0] = fmaf(__fsub_rn(__int_as_float(acc[j][0][0]), 12582912.0f), s0.x, facc[j][0][0]);
                facc[j][0][1] = fmaf(__fsub_rn(__int_as_float(acc[j][0][1]), 12582912.0f), s0.y, facc[j][0][1]);
                facc[j][0][2] = fmaf(__fsub_rn(__int_as_float(acc[j][0][2]), 12582912.0f), s0.x, facc[j][0][2]);
                facc[j][0][3] = fmaf(__fsub_rn(__int_as_float(acc[j][0][3]), 12582912.0f), s0.y, facc[j][0][3]);
                acc[j][0][0] = acc[j][0][1] = acc[j][0][2] = acc[j][0][3] = kAccBias;
                if constexpr (KGE == 2) {
                  facc[j][1][0] = fmaf(__fsub_rn(__int_as_float(acc[j][1][0]), 12582912.0f), s1.x, facc[j][1][0]);
                  facc[j][1][1] = fmaf(__fsub_rn(__int_as_float(acc[j][1][1]), 12582912.0f), s1.y, facc[j][1][1]);
                  facc[j][1][2] = fmaf(__fsub_rn(__int_as_float(acc[j][1][2]), 12582912.0f), s1.x, facc[j][1][2]);
                  facc[j][1][3] = fmaf(__fsub_rn(__int_as_float(acc[j][1][3]), 12582912.0f), s1.y, facc[j][1][3]);
                  acc[j][1][0] = acc[j][1][1] = acc[j][1][2] = acc[j][1][3] = kAccBias;
                }
              }
            }
          }
        }
      }
    };
    if (tile_rows <= 8) run_kloop(std::integral_constant<int, 1>{});
    else                run_kloop(std::integral_constant<int, 2>{});
  }

  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  if (tid < BM) { const int sr = src_rows[tid]; row_cws[tid] = (sr >= 0) ? __fmul_rn(S::centre, __ldg(x_wsum + sr)) : 0.f; }
  __syncthreads();

  const int col0_g = bn * 128, col0_u = I + bn * 128;
  const ExpertDesc& E = experts[T0.x];
  const float* s_row = E.srow_gu;
  const uint32_t* out_signs = E.os_gu;
  const uint32_t* is_down = E.is_down;
  const float unit = E.unit_gu;
  const int rot_out = E.rot_out_gu;
  const float norm_out = E.norm_out_gu;

  constexpr int EP = 132;
  float* ep_g = reinterpret_cast<float*>(smem_raw);
  float* ep_u = ep_g + BM * EP;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int lc0 = (2 * warp + k) * 16 + g_lane;
    const float srg0 = __fmul_rn(__ldg(s_row + col0_g + lc0), unit), srg8 = __fmul_rn(__ldg(s_row + col0_g + lc0 + 8), unit);
    const float sru0 = __fmul_rn(__ldg(s_row + col0_u + lc0), unit), sru8 = __fmul_rn(__ldg(s_row + col0_u + lc0 + 8), unit);
#pragma unroll
    for (int g = 0; g < KG; ++g) {
      const int lr0 = 8 * g + 2 * t_lane, lr1 = lr0 + 1;
      if (lr0 < T0.z) {
        const float cws0 = row_cws[lr0];
        ep_g[lr0 * EP + lc0]     = __fmul_rn(__fsub_rn(facc[k][g][0], cws0), srg0);
        ep_g[lr0 * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[k][g][2], cws0), srg8);
        ep_u[lr0 * EP + lc0]     = __fmul_rn(__fsub_rn(facc[2 + k][g][0], cws0), sru0);
        ep_u[lr0 * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[2 + k][g][2], cws0), sru8);
      }
      if (lr1 < T0.z) {
        const float cws1 = row_cws[lr1];
        ep_g[lr1 * EP + lc0]     = __fmul_rn(__fsub_rn(facc[k][g][1], cws1), srg0);
        ep_g[lr1 * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[k][g][3], cws1), srg8);
        ep_u[lr1 * EP + lc0]     = __fmul_rn(__fsub_rn(facc[2 + k][g][1], cws1), sru0);
        ep_u[lr1 * EP + lc0 + 8] = __fmul_rn(__fsub_rn(facc[2 + k][g][3], cws1), sru8);
      }
    }
  }
  __syncthreads();

  uint32_t osg4 = 0u, osu4 = 0u;
  if (rot_out > 1 && out_signs) {
    const int gcg = col0_g + 4 * lane, gcu = col0_u + 4 * lane;
    osg4 = (__ldg(out_signs + (gcg >> 5)) >> (gcg & 31)) & 0xFu;
    osu4 = (__ldg(out_signs + (gcu >> 5)) >> (gcu & 31)) & 0xFu;
  }
  const int c0_dn = col0_g + 4 * lane;
  const uint32_t is_sgn = is_down ? (__ldg(is_down + (c0_dn >> 5)) >> (c0_dn & 31)) : 0u;

  auto swiglu_bf16 = [&](float g, float u) -> float {
    g = __bfloat162float(__float2bfloat16_rn(g));
    u = __bfloat162float(__float2bfloat16_rn(u));
    if (swiglu_limit > 0.0f) { g = fminf(g, swiglu_limit); u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit); }
    return __fmul_rn(__fdividef(g, 1.0f + __expf(-g)), u);
  };

  for (int r = warp; r < T0.z; r += 4) {
    const float4 vfg = *reinterpret_cast<const float4*>(ep_g + r * EP + 4 * lane);
    const float4 vfu = *reinterpret_cast<const float4*>(ep_u + r * EP + 4 * lane);
    float vg[4] = {vfg.x, vfg.y, vfg.z, vfg.w};
    float vu[4] = {vfu.x, vfu.y, vfu.z, vfu.w};
    unrotate128_contig_f32(vg, rot_out, norm_out, lane);
    unrotate128_contig_f32(vu, rot_out, norm_out, lane);
    if (osg4 & 1u) vg[0] = -vg[0]; if (osg4 & 2u) vg[1] = -vg[1]; if (osg4 & 4u) vg[2] = -vg[2]; if (osg4 & 8u) vg[3] = -vg[3];
    if (osu4 & 1u) vu[0] = -vu[0]; if (osu4 & 2u) vu[1] = -vu[1]; if (osu4 & 4u) vu[2] = -vu[2]; if (osu4 & 8u) vu[3] = -vu[3];

    float va[4];
    va[0] = __fmul_rn(swiglu_bf16(vg[0], vu[0]), (is_sgn & 1u) ? -kNormDn : kNormDn);
    va[1] = __fmul_rn(swiglu_bf16(vg[1], vu[1]), (is_sgn & 2u) ? -kNormDn : kNormDn);
    va[2] = __fmul_rn(swiglu_bf16(vg[2], vu[2]), (is_sgn & 4u) ? -kNormDn : kNormDn);
    va[3] = __fmul_rn(swiglu_bf16(vg[3], vu[3]), (is_sgn & 8u) ? -kNormDn : kNormDn);
    wht_stage_upto(va, 128, lane);

    const int pos = T0.y + r;
    uint32_t* out32 = reinterpret_cast<uint32_t*>(a_down + int64_t(pos) * I);
    const float ws_blk = quant_b128_write<false>(va, bn, pos, max_pairs, lane, out32, sc_down_bm);
    if (lane == 0) ws_down_blk[int64_t(pos) * n_bn_half + bn] = ws_blk;
  }
}

template <int C>
__global__ void __launch_bounds__(128, 3) pref_k128_tok16_paired_gu_gen(
    const ExpertDesc* __restrict__ experts, RouteBuf R, int tile_offset, int tile_count_idx,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int I, int H, int topk, int max_pairs, float swiglu_limit,
    int8_t* __restrict__ a_down, float* __restrict__ sc_down_bm, float* __restrict__ ws_down_blk) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int local_tile = blockIdx.y;
  if (local_tile >= R.counts[tile_count_idx]) return;
  const int4 T0 = R.tiles[tile_offset + local_tile];
  __shared__ int src_rows[16];
  __shared__ float row_cws[16];
  const int tid = threadIdx.x;
  if (tid < 16) src_rows[tid] = (tid < T0.z) ? (R.sorted[T0.y + tid] / topk) : -1;
  __syncthreads();
  pref_tok16_pgu_body<C>(experts, R, T0, x_row, x_scale_bm, x_wsum, M_in, I, H, topk, max_pairs, swiglu_limit, a_down, sc_down_bm, ws_down_blk, smem_raw, src_rows, row_cws);
}

// -----------------------------------------------------------------------------
// 7. InCTA-Sw3 Mixed-Code Wrappers for ALL v3 kernels (hoisted epilogues!)
// -----------------------------------------------------------------------------
template <int C0, int C1, int C2, bool kByToken, int WK, int MAXR = 2>
__global__ void __launch_bounds__(128 * WK, WK == 2 ? 2 : 1) dec8_wk_canon_sw3(
    const ExpertDesc* __restrict__ experts, RouteBuf R,
    const uint4* __restrict__ x_quads, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int tile_idx = blockIdx.y;
  if (tile_idx >= R.counts[0]) return;
  const int4 T0 = R.tiles[tile_idx];
  const int code = kByToken ? experts[T0.x].code_gu : experts[T0.x].code_down;
  if (code == C0)      dec8_wk_canon_body<C0, kByToken, WK, MAXR>(experts, R, tile_idx, T0, x_quads, x_scale_bm, x_wsum, M_in, N, K, topk, y_bf16, smem);
  else if (code == C1) dec8_wk_canon_body<C1, kByToken, WK, MAXR>(experts, R, tile_idx, T0, x_quads, x_scale_bm, x_wsum, M_in, N, K, topk, y_bf16, smem);
  else                 dec8_wk_canon_body<C2, kByToken, WK, MAXR>(experts, R, tile_idx, T0, x_quads, x_scale_bm, x_wsum, M_in, N, K, topk, y_bf16, smem);
}

template <int C0, int C1, int C2, bool kByToken, bool kReadBlkWs = false>
__global__ void __launch_bounds__(128, 4) pref_k128_tok16_sw3(
    const ExpertDesc* __restrict__ experts, RouteBuf R,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int tile_idx = blockIdx.y;
  if (tile_idx >= R.counts[0]) return;
  const int4 T0 = R.tiles[tile_idx];
  __shared__ int src_rows[16];
  __shared__ float row_cws[16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t_lane = lane & 3, g_lane = lane >> 2;
  if (tid < 16) src_rows[tid] = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
  __syncthreads();
  const int code = kByToken ? experts[T0.x].code_gu : experts[T0.x].code_down;
  float facc[2][2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 2; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;
  if (code == C0)      pref_tok16_kloop<C0, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
  else if (code == C1) pref_tok16_kloop<C1, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
  else                 pref_tok16_kloop<C2, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  const float centre = (code == C0) ? Spec<C0>::centre : (code == C1) ? Spec<C1>::centre : Spec<C2>::centre;
  pref_tok16_epilogue<kByToken, kReadBlkWs>(facc, experts, T, src_rows, row_cws, centre, x_wsum, N, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, g_lane, y_bf16);
}

template <int C0, int C1, int C2, bool kByToken>
__global__ void __launch_bounds__(128, 4) pref_k128_p32x128_sw3(
    const ExpertDesc* __restrict__ experts, RouteBuf R,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int N, int K, int topk, __nv_bfloat16* __restrict__ y_bf16) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int tile_idx = blockIdx.y;
  if (tile_idx >= R.counts[0]) return;
  const int4 T0 = R.tiles[tile_idx];
  __shared__ int src_rows[32];
  __shared__ float row_cws[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t_lane = lane & 3, g_lane = lane >> 2;
  if (tid < 32) src_rows[tid] = (tid < T0.z) ? (kByToken ? (R.sorted[T0.y + tid] / topk) : (T0.y + tid)) : -1;
  __syncthreads();
  const int code = kByToken ? experts[T0.x].code_gu : experts[T0.x].code_down;
  float facc[2][4][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) for (int g = 0; g < 4; ++g) for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.f;
  if (code == C0)      pref_p32x128_kloop<C0, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
  else if (code == C1) pref_p32x128_kloop<C1, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
  else                 pref_p32x128_kloop<C2, kByToken>(experts, T0, src_rows, x_row, x_scale_bm, M_in, K, blockIdx.x, smem_raw, tid, lane, warp, t_lane, facc);
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  const int4 T = R.tiles[tile_idx];
  const float centre = (code == C0) ? Spec<C0>::centre : (code == C1) ? Spec<C1>::centre : Spec<C2>::centre;
  pref_p32x128_epilogue<kByToken>(facc, experts, T, src_rows, row_cws, centre, x_wsum, N, blockIdx.x, smem_raw, tid, lane, warp, t_lane, g_lane, y_bf16);
}

template <int C0, int C1, int C2>
__global__ void __launch_bounds__(128, 3) pref_k128_tok16_pgu_sw3(
    const ExpertDesc* __restrict__ experts, RouteBuf R,
    const int8_t* __restrict__ x_row, const float* __restrict__ x_scale_bm, const float* __restrict__ x_wsum,
    int M_in, int I, int H, int topk, int max_pairs, float swiglu_limit,
    int8_t* __restrict__ a_down, float* __restrict__ sc_down_bm, float* __restrict__ ws_down_blk) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int tile_idx = blockIdx.y;
  if (tile_idx >= R.counts[0]) return;
  const int4 T0 = R.tiles[tile_idx];
  __shared__ int src_rows[16];
  __shared__ float row_cws[16];
  const int tid = threadIdx.x;
  if (tid < 16) src_rows[tid] = (tid < T0.z) ? (R.sorted[T0.y + tid] / topk) : -1;
  __syncthreads();
  const int code = experts[T0.x].code_gu;
  if (code == C0)      pref_tok16_pgu_body<C0>(experts, R, T0, x_row, x_scale_bm, x_wsum, M_in, I, H, topk, max_pairs, swiglu_limit, a_down, sc_down_bm, ws_down_blk, smem_raw, src_rows, row_cws);
  else if (code == C1) pref_tok16_pgu_body<C1>(experts, R, T0, x_row, x_scale_bm, x_wsum, M_in, I, H, topk, max_pairs, swiglu_limit, a_down, sc_down_bm, ws_down_blk, smem_raw, src_rows, row_cws);
  else                 pref_tok16_pgu_body<C2>(experts, R, T0, x_row, x_scale_bm, x_wsum, M_in, I, H, topk, max_pairs, swiglu_limit, a_down, sc_down_bm, ws_down_blk, smem_raw, src_rows, row_cws);
}

}  // namespace fitq2_moe
