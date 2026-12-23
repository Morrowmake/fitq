// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// FITQ 2.0-dev Family B (V=8) fused CUDA tail-biting Viterbi encoder (fq1, fq1p25, fq1p5).
//
// Bit-identical to fitq2_viterbi.cu (0-bit difference) with:
//   - NT=256 (fq1, <= 24 KiB SMEM -> 4 CTAs/SM + 68 KiB L1 cache) and NT=128
//     (fq1p25/fq1p5, <= 23 KiB SMEM -> 7 CTAs/SM on sm_80+)
//   - Exact sym_lo (0..255) e04 independence: w0 and w4 depend solely on sym & 0xFF
//     for all kS_c >= 8, eliminating 50-90% of symbols before the inner loop
//   - Zero-multiply register-increment inner loop over sym_hi (1, 4, or 16) +
//     DP4A screen (U4_V8: S=8 dot-product; Q2: S=4 zero-IMAD SWAR) with 100% sound
//     per-T per-lane slack (zero false negatives)
//   - Branchless tree 32-bin predictor (fused in parallel with bitonic sort on fq1)
//     with zero-mean round-to-nearest binning (att/step ~ 1.01-1.03)
//   - SMEM-resident tab_err[8][CSTRIDE] for exact bit-identical FP32 flush
//   - 16-partition pure-SMEM open-addressed dedup with exact smallest-s tie-break fixup
//   - 512-bin streaming bucket-sorted select_beam + Pass-1 anc[K] early exit
//   - Zero host sync: in-kernel NaN/Inf refusal (-999999) + conditional on-stream exact fallback

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) && \
    ((defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || defined(__GFX9__) || \
     defined(__GFX8__) || defined(__GFX7__))
#error "FITQ ROCm/HIP encoders require Wave32 (RDNA gfx10xx/gfx11xx/gfx12xx); CDNA Wave64 (warpSize == 64) is not supported."
#endif

#ifdef __HIP_PLATFORM_AMD__
#define WARP_MASK 0xFFFFFFFFull
#else
#define WARP_MASK 0xFFFFFFFFu
#endif

#include "fitq2_common.cuh"

namespace {

#define V8_QINF FITQ2_INF
#define V8_FULL WARP_MASK
#define V8_GRID_CONST FITQ2_GRID_CONST
#define V8_SYNCWARP() FITQ2_SYNCWARP()

constexpr int V8_MAX_K = FITQ2_MAX_K;
constexpr int V8_MAX_CAND = FITQ2_MAX_CAND;
constexpr int V8_MAX_NSTEPS = FITQ2_MAX_NSTEPS;
constexpr int V8_NBIN_SEL = FITQ2_NBIN_SEL;
constexpr float V8_X_LIMIT = FITQ2_X_LIMIT;

// Marginal counts for Q2 (0..30, sum = 256).
__device__ __constant__ uint8_t D_CN_Q2[32] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
};

// ============================================================================
// Low-level PTX & portable Wave32 HIP helpers (forwarded to fitq2_common.cuh)
// ============================================================================

extern __shared__ __align__(16) unsigned char g_v8_smem[];

__device__ __forceinline__ uint32_t v8_lanemask_lt() { return fitq2_lanemask_lt(); }
__device__ __forceinline__ uint32_t v8_smem_off(const void* p) { return fitq2_smem_off(p, g_v8_smem); }
__device__ __forceinline__ uint4 v8_ld_smem_u4(uint32_t off) { return fitq2_ld_smem_u4(off, g_v8_smem); }
__device__ __forceinline__ uint2 v8_ld_smem_u2(uint32_t off) { return fitq2_ld_smem_u2(off, g_v8_smem); }
__device__ __forceinline__ void v8_st_smem_u32(uint32_t off, uint32_t val) { fitq2_st_smem_u32(off, val, g_v8_smem); }
__device__ __forceinline__ uint32_t v8_bfind_u32(uint32_t x) { return fitq2_bfind_u32(x); }
__device__ __forceinline__ bool v8_elect_one() { return fitq2_elect_one(); }
__device__ __forceinline__ void v8_smem_red_or_u32(void* p, uint32_t v) { fitq2_smem_red_or_u32(p, v); }
__device__ __forceinline__ void v8_smem_red_add_s32(int* p, int v) { fitq2_smem_red_add_s32(p, v); }
__device__ __forceinline__ int v8_smem_atomic_add_s32(int* p, int v) { return fitq2_smem_atomic_add_s32(p, v); }
__device__ __forceinline__ uint32_t v8_smem_atomic_cas_u32(uint32_t* p, uint32_t cmp, uint32_t val) { return fitq2_smem_atomic_cas_u32(p, cmp, val); }
__device__ __forceinline__ void v8_smem_red_min_u32(uint32_t* p, uint32_t v) { fitq2_smem_red_min_u32(p, v); }
__device__ __forceinline__ void v8_smem_red_max_u32(uint32_t* p, uint32_t v) { fitq2_smem_red_max_u32(p, v); }
__device__ __forceinline__ int v8_dp4a_s8(uint32_t a, uint32_t b, int c) { return fitq2_dp4a_s8(a, b, c); }

__device__ __forceinline__ int v8_dp4a_u8(uint32_t a, uint32_t b, int c) {
#ifdef __HIP_PLATFORM_AMD__
    return c
         + (int)((a & 0xFFu) * (b & 0xFFu))
         + (int)(((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu))
         + (int)(((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu))
         + (int)((a >> 24) * (b >> 24));
#else
    int r;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#endif
}

__device__ __forceinline__ uint32_t v8_vabsdiffu4(uint32_t a, uint32_t b) {
#ifdef __HIP_PLATFORM_AMD__
    const uint32_t a0 = a & 0xFFu, b0 = b & 0xFFu;
    const uint32_t a1 = (a >> 8) & 0xFFu, b1 = (b >> 8) & 0xFFu;
    const uint32_t a2 = (a >> 16) & 0xFFu, b2 = (b >> 16) & 0xFFu;
    const uint32_t a3 = a >> 24, b3 = b >> 24;
    return ((a0 > b0) ? (a0 - b0) : (b0 - a0))
         | (((a1 > b1) ? (a1 - b1) : (b1 - a1)) << 8)
         | (((a2 > b2) ? (a2 - b2) : (b2 - a2)) << 16)
         | (((a3 > b3) ? (a3 - b3) : (b3 - a3)) << 24);
#else
    return __vabsdiffu4(a, b);
#endif
}
__device__ __forceinline__ int v8_hist_shift_512(uint32_t span) { return fitq2_hist_shift_512(span); }
template <typename T> __device__ __forceinline__ void v8_warp_bitonic_step(T& val, int lane, int j2, bool ascending) { fitq2_warp_bitonic_step(val, lane, j2, ascending); }
template <typename T> __device__ __forceinline__ void v8_warp_bitonic_sort32(T& val, int lane, bool final_asc = true) { fitq2_warp_bitonic_sort32(val, lane, final_asc); }
template <typename T> __device__ __forceinline__ void v8_warp_bitonic_merge64(T& ka, T& kb, int lane, bool asc) { fitq2_warp_bitonic_merge64(ka, kb, lane, asc); }
template <typename T> __device__ __forceinline__ void v8_warp_bitonic_sort64(T& ka, T& kb, int lane, bool asc = true) { fitq2_warp_bitonic_sort64(ka, kb, lane, asc); }

// 4-warp (NT=128) 256-element block bitonic sort on uint32_t[256] (4 __syncthreads, 2x faster than u64!).
// On entry: ka = key[wid*64 + lane], kb = key[wid*64 + 32 + lane].
// On exit:  ka = sorted[wid*64 + lane], kb = sorted[wid*64 + 32 + lane] in registers!
__device__ __forceinline__ void v8_block_bitonic_sort256_4w(
    uint32_t* s_keys, uint32_t& ka, uint32_t& kb, int wid, int lane) {
    v8_warp_bitonic_sort64<uint32_t>(ka, kb, lane, (wid & 1) == 0);
    s_keys[wid * 64 + lane] = ka;
    s_keys[wid * 64 + 32 + lane] = kb;
    __syncthreads();

    {
        const bool asc128 = ((wid & 2) == 0);
        const int pw = wid ^ 1;
        const uint32_t oa = s_keys[pw * 64 + lane];
        const uint32_t ob = s_keys[pw * 64 + 32 + lane];
        const bool take_min = (((wid & 1) == 0) == asc128);
        ka = take_min ? min(ka, oa) : max(ka, oa);
        kb = take_min ? min(kb, ob) : max(kb, ob);
        v8_warp_bitonic_merge64<uint32_t>(ka, kb, lane, asc128);
        __syncthreads();
        s_keys[wid * 64 + lane] = ka;
        s_keys[wid * 64 + 32 + lane] = kb;
        __syncthreads();
    }

    {
        const int pw2 = wid ^ 2;
        const uint32_t oa = s_keys[pw2 * 64 + lane];
        const uint32_t ob = s_keys[pw2 * 64 + 32 + lane];
        const bool take_min = ((wid & 2) == 0);
        ka = take_min ? min(ka, oa) : max(ka, oa);
        kb = take_min ? min(kb, ob) : max(kb, ob);
        __syncthreads();
        s_keys[wid * 64 + lane] = ka;
        s_keys[wid * 64 + 32 + lane] = kb;
        __syncthreads();
    }
    {
        const int pw1 = wid ^ 1;
        const uint32_t oa = s_keys[pw1 * 64 + lane];
        const uint32_t ob = s_keys[pw1 * 64 + 32 + lane];
        const bool take_min = ((wid & 1) == 0);
        ka = take_min ? min(ka, oa) : max(ka, oa);
        kb = take_min ? min(kb, ob) : max(kb, ob);
        v8_warp_bitonic_merge64<uint32_t>(ka, kb, lane, true);
    }
}

// 8-warp (NT=256 or NT=512 with wid<8) 256-element block bitonic sort on double-buffered uint32_t[512]
template <int NT = 256>
__device__ __forceinline__ void v8_block_bitonic_sort256_8w(
    uint32_t* s_keys, uint32_t& k, int wid, int lane) {
    const int tid = wid * 32 + lane;
    uint32_t* b0 = s_keys;
    uint32_t* b1 = s_keys + 256;
    const bool act = (NT == 256) || (wid < 8);

    // k2 <= 32 in warp registers
    if (act) {
        v8_warp_bitonic_sort32<uint32_t>(k, lane, (wid & 1) == 0);
        b0[tid] = k;
    }
    __syncthreads();

    // k2 = 64: j2 = 32 across partner warp, then j2 = 16..1 in registers
    if (act) {
        const bool asc = ((wid & 2) == 0);
        const uint32_t o = b0[(wid ^ 1) * 32 + lane];
        k = ((((wid & 1) == 0) == asc) ? min(k, o) : max(k, o));
        #pragma unroll
        for (int j2 = 16; j2 > 0; j2 >>= 1) v8_warp_bitonic_step(k, lane, j2, asc);
        b1[tid] = k;
    }
    __syncthreads();

    // k2 = 128: j2 = 64, j2 = 32, then j2 = 16..1 in registers
    if (act) {
        const bool asc = ((wid & 4) == 0);
        const uint32_t o = b1[(wid ^ 2) * 32 + lane];
        k = ((((wid & 2) == 0) == asc) ? min(k, o) : max(k, o));
        b0[tid] = k;
    }
    __syncthreads();
    if (act) {
        const bool asc = ((wid & 4) == 0);
        const uint32_t o = b0[(wid ^ 1) * 32 + lane];
        k = ((((wid & 1) == 0) == asc) ? min(k, o) : max(k, o));
        #pragma unroll
        for (int j2 = 16; j2 > 0; j2 >>= 1) v8_warp_bitonic_step(k, lane, j2, asc);
        b1[tid] = k;
    }
    __syncthreads();

    // k2 = 256 (all ascending): j2 = 128, 64, 32, then j2 = 16..1 in registers
    if (act) {
        const uint32_t o = b1[(wid ^ 4) * 32 + lane];
        k = (((wid & 4) == 0) ? min(k, o) : max(k, o));
        b0[tid] = k;
    }
    __syncthreads();
    if (act) {
        const uint32_t o = b0[(wid ^ 2) * 32 + lane];
        k = (((wid & 2) == 0) ? min(k, o) : max(k, o));
        b1[tid] = k;
    }
    __syncthreads();
    if (act) {
        const uint32_t o = b1[(wid ^ 1) * 32 + lane];
        k = (((wid & 1) == 0) ? min(k, o) : max(k, o));
        #pragma unroll
        for (int j2 = 16; j2 > 0; j2 >>= 1) v8_warp_bitonic_step(k, lane, j2, true);
    }
}

// ============================================================================
// Fast DP4A screen evaluators (100% sound, zero false negatives)
// ============================================================================

// MODE_U4_V8 (S=8, q in [-127..128], neg_q = -q in [-128..127]):
// Exact 5 ALU + 5 IMAD dot-product screen: (8*c - q)^2 = 16*(4*sum(c^2) - sum(c*q)) + sum(q^2).
// Eliminates -7 clamping on negative X AND balances ALU/IMAD 5:5!
__device__ __forceinline__ int v8_dp4a_u4(
    uint32_t r0, uint32_t neg_q0, uint32_t neg_q1, int neg_thr_16) {
    const uint32_t lo = r0 & 0x0F0F0F0Fu;
    const uint32_t hi = (r0 >> 4) & 0x0F0F0F0Fu;
    const int sq0 = v8_dp4a_s8(lo, lo, 0);
    const int sq  = v8_dp4a_s8(hi, hi, sq0);
    const int dt0 = v8_dp4a_s8(lo, neg_q0, neg_thr_16);
    const int dt  = v8_dp4a_s8(hi, neg_q1, dt0);
    return sq * 4 + dt;
}

// MODE_Q2 V=8 (T1-1: unsigned S=8 VABSDIFFU4 + DP4A.U32.U32):
// c in [0..30] => (c << 3) in [0..240] (fits uint8!), q_u8 in [0..255]:
// Cuts 4x dp4a.s32 -> 2x vabsdiffu4 + 2x dp4a.u32 AND tightens S=2 -> S=8 (16x tighter!).
__device__ __forceinline__ int v8_dp4a_q2(
    uint32_t r0, uint32_t r1, uint32_t q_u8_0, uint32_t q_u8_1, int neg_thr) {
    const uint32_t h0 = (r0 >> 4) & 0x0F0F0F0Fu;
    const uint32_t c0 = r0 - 15u * h0;
    const uint32_t h1 = (r1 >> 4) & 0x0F0F0F0Fu;
    const uint32_t c1 = r1 - 15u * h1;
    const uint32_t d0 = v8_vabsdiffu4(c0 << 3, q_u8_0);
    const uint32_t d1 = v8_vabsdiffu4(c1 << 3, q_u8_1);
    const int acc = v8_dp4a_u8(d0, d0, neg_thr);
    return v8_dp4a_u8(d1, d1, acc);
}

template <int MODE>
__device__ __forceinline__ int v8_dp4a_neg_thr(
    float T, float M, bool use_dp4a, float dp_A_mul, float dp_slack_sum, int sum_q2 = 0) {
    if constexpr (MODE == MODE_U4_V8) {
        if (!(M < T)) return 100000;
        if (!use_dp4a) return -100000;
        if (dp_slack_sum < -1e20f) return 100000;
        const float lim = __fadd_ru(__fmul_ru(__fsub_ru(T, M), dp_A_mul), dp_slack_sum);
        if (!(lim >= 0.0f)) return 100000;
        if (lim >= 800000.0f) return -100000;
        const int thr = __float2int_ru(lim) + 1;
        const int diff = thr - sum_q2;
        const int t16 = (diff + 15) >> 4; // exact ceil(diff / 16) for all signed diff!
        if (t16 < -50000) return 100000;
        if (t16 > 50000) return -100000;
        return -t16;
    } else {
        // Unsigned S=8 V8 Q2: max sum_{v=0}^7 d_v^2 = 8 * 255^2 = 520,200.
        if (!(M < T)) return 600000;
        if (!use_dp4a) return -600000;
        if (dp_slack_sum < -1e20f) return 600000;
        const float lim = __fadd_ru(__fmul_ru(__fsub_ru(T, M), dp_A_mul), dp_slack_sum);
        if (!(lim >= 0.0f)) return 600000;
        if (lim >= 520201.0f) return -600000;
        int t = __float2int_ru(lim) + 1;
        if (t > 600000) t = 600000;
        return -t;
    }
}

// ============================================================================
// Fast V=8 Kernel Shared Memory Layout & State (NT = 128, 7-8 CTAs/SM!)
// ============================================================================

template <int MODE>
struct V8Traits;

template <>
struct V8Traits<MODE_U4_V8> {
    static constexpr int CMAX = 15;
    static constexpr int NC = 16;
    static constexpr int CSTRIDE = 16;
    static constexpr int S_SCALE = 8;
    static constexpr float H_NORM = 1.0f / 16.0f;
    using RoScT = uint32_t;
};

template <>
struct V8Traits<MODE_Q2> {
    static constexpr int CMAX = 30;
    static constexpr int NC = 31;
    static constexpr int CSTRIDE = 32;
    static constexpr int S_SCALE = 8;
    static constexpr float H_NORM = 1.0f / 256.0f;
    using RoScT = uint2;
};

struct V8LdlqIO {
    const float* X_raw;
    const float* s_row;
    float* out_dec;
    float* diff_out;
    int* status_acc;
    int64_t x_row_stride;
    int64_t x_batch_stride;
    int64_t s_row_stride;
    int64_t s_batch_stride;
    int64_t dec_row_stride;
    int64_t dec_batch_stride;
    int64_t diff_row_stride;
    int64_t diff_batch_stride;
    int64_t st_tile_stride;
    int64_t st_batch_stride;
    int tiles_per_exp;  // 0 for 2D [M, 16]; m/16 for 3D [B_exp, m, 16]
    int enabled;
    int do_epilogue;
};

__device__ __forceinline__ void v8_ldlq_tile_bases(
    const V8LdlqIO& l, int b, int nsteps,
    int64_t& x_base, int64_t& s_base, int64_t& dec_base, int64_t& diff_base, int64_t& st_base) {
    if (l.tiles_per_exp <= 0) {
        const int64_t r0 = (int64_t)b << 4;
        x_base = r0 * l.x_row_stride;
        s_base = r0 * l.s_row_stride;
        dec_base = r0 * l.dec_row_stride;
        diff_base = r0 * l.diff_row_stride;
        st_base = (int64_t)b * (l.st_tile_stride > 0 ? l.st_tile_stride : (int64_t)nsteps);
    } else {
        const int64_t exp = (int64_t)b / (int64_t)l.tiles_per_exp;
        const int64_t tr = (int64_t)b - exp * (int64_t)l.tiles_per_exp;
        const int64_t r0 = tr << 4;
        x_base = exp * l.x_batch_stride + r0 * l.x_row_stride;
        s_base = exp * l.s_batch_stride + r0 * l.s_row_stride;
        dec_base = exp * l.dec_batch_stride + r0 * l.dec_row_stride;
        diff_base = exp * l.diff_batch_stride + r0 * l.diff_row_stride;
        st_base = exp * l.st_batch_stride + tr * l.st_tile_stride;
    }
}

struct V8FastIO {
    const float* X;          // [B, nsteps, 8] (unused when ldlq.enabled != 0)
    int64_t* states_out;     // [B, nsteps] / strided out_states (used directly when n_starts == 1)
    int* status_out;         // [B] or nullptr when ldlq.do_epilogue && ldlq.status_acc != nullptr
    uint32_t* st_all;        // [B * n_starts * nsteps] (when n_starts > 1)
    float* mse_all;          // [B * n_starts]          (when n_starts > 1)
    int* stat_all;           // [B * n_starts]          (when n_starts > 1)
    uint32_t* pool;          // per-CTA workspace pool
    int* meta;               // [8]: [0]=tile_ctr, [1]=retry_cnt, [2]=fb_ctr, [3]=fast_done, [4]=fb_done
    int* retry_idx;          // [B * n_starts] work indices needing exact fallback
    int rolls[4];
    int B;
    int nsteps;
    int K;
    int n_starts;
    int sc;
    float centre;
    float unit;
    float tmul;
    int persistent;
    V8LdlqIO ldlq;
};

template <int MODE>
struct alignas(16) FixedV8 {
    static constexpr int CSTRIDE = V8Traits<MODE>::CSTRIDE;

    // Per-CTA pointers
    const float* x_tile;
    float* x_tile_buf;
    uint32_t* bt_tile;
    uint2* buf_raw_ptr;
    uint2* buf_uniq_ptr;
    uint32_t* ht_tie_ptr;

    // Exact squared error table: 512 B (U4_V8) or 1024 B (Q2)
    float tab_err[8][CSTRIDE];

    // Per-lane minima & e04 chunk bounds
    float emin[8];
    float emin_other7_rd[8];
    float e04_c8[8];
    float emin_other6_rd;
    float emin_other4_rd;
    float emin_all;

    // Cached kernel-invariant scalars & IO (T2-1: avoids passing V8FastIO& to __noinline__ helpers -> STACK:0!)
    int cfg_K, cfg_nsteps, cfg_sc, cfg_n_starts;
    float cfg_centre, cfg_unit, cfg_tmul;
    int64_t* states_out_ptr;
    int* status_out_ptr;
    uint32_t* st_all_ptr;
    int* stat_all_ptr;
    float* mse_all_ptr;
    V8LdlqIO ldlq;
    int roll0;

    // Step geometry & hash constants
    uint32_t cur_K0p, cur_K0p8, cur_K1p, cur_K1p8;
    uint32_t forced_low, forced_lo_mask, forced_hi_base;
    int cur_ph, cur_c_bits, cur_c_lo, cur_c_hi, cur_n_lo, cur_n_hi, cur_ns;
    int cur_all_fit;

    // DP4A screen parameters
    uint32_t dp_bmq0, dp_bmq1, dp_bmq2367;
    float dp_A, dp_A_mul, dp_slack_sum, dp_slack_2367;
    int dp_sum_4q2, dp4a_ok, dp_use;

    // Beam & predictor scalars
    unsigned long long cut;
    float Mmin, Mspan, T, D, base, T_lo, T_hi;
    float rho, cal, next_rho, next_cal, step_rho, step_cal;
    float cur_ptarget;
    int attempt, Kcur, cnt, next, nraw;
    int eb, prev_acc, ecur, flag, m_eb;
    int besti, fail, tile_ok, p_ovf, has_tie, uniq_in_smem;
    int pass_is2, pass_roll, step_t, pred_start_try;
    int work_idx, tile_b, start_s;
    int bad_nf, bad_x;
    uint32_t o_state, anc_min, anc_max, umin, umax, umax_sel;
    int p_cnt[16];
    uint16_t p_pref[18];
};

template <int MODE, int KSC, int KM, int NT>
struct LayV8 {
    static_assert(NT == 128 || NT == 256 || NT == 512, "LayV8 requires NT=128, 256, or 512");
    static constexpr int NW = NT / 32;
    static constexpr int LG = 32 - KSC;
    static constexpr uint32_t MASK_G = (1u << LG) - 1u;
    static constexpr uint32_t MASK_SYM = (1u << KSC) - 1u;
    static constexpr int HI_BITS = KSC - 8;
    static constexpr int NP = 16;
    static constexpr int P_SHIFT = 10;
    static constexpr int P_CAP = 1 << P_SHIFT;     // 1024 per partition -> 16384 total (zero overflow)
    static constexpr int R_DEDUP = (NT == 512) ? 2 : 3;
    static constexpr int M_MAX = R_DEDUP * NT;     // 1024 (NT=512), 768 (NT=256), or 384 (NT=128)
    static constexpr int HT_N = (NT >= 256) ? 1536 : ((KM <= 512) ? 512 : 640);
    static constexpr int BUF_RAW = NP * (1 << P_SHIFT);     // 16384 uint2
    static constexpr int BUF_UNIQ = BUF_RAW;                // 16384 uint2
    static constexpr int Q_PER_WARP = 96;
    static constexpr int CMAX = V8Traits<MODE>::CMAX;
    static constexpr int NC = V8Traits<MODE>::NC;
    static constexpr int S_SCALE = V8Traits<MODE>::S_SCALE;
    using RoScT = typename V8Traits<MODE>::RoScT;

    static constexpr int64_t pool_words_per_blk(int K, int nsteps) {
        return (int64_t)nsteps * (int64_t)K + (int64_t)(2 * BUF_RAW + 2 * BUF_UNIQ + 1536 + 256);
    }

    static constexpr int up(int o) { return (o + 15) & ~15; }

    // Persistent across steps (anc ping-pongs in bt_tile -> 0 B SMEM!)
    static constexpr int o_bGM      = up((int)sizeof(FixedV8<MODE>));
    static constexpr int o_scratch  = up(o_bGM + KM * 8);

    // Overlay A + D: ro_sc and ro persist across eval <-> dedup retries;
    // For MODE_Q2 (8 CTAs/SM), e04s[256] (1024 B) overlaps ht_u/ht_uc during dedup and is rebuilt on retries.
    // For MODE_U4_V8 (fq1, 4 CTAs/SM), e04s persists right before ht_u/ht_uc (zero retry rebuild overhead).
    static constexpr bool OVERLAY_E04S = (MODE != MODE_U4_V8);
    static constexpr int ROSC_N     = (MODE == MODE_U4_V8) ? 260 : 256;
    static constexpr int o_ro_sc    = o_scratch;                                    // 1040 B (U4) / 2048 B (Q2)
    static constexpr int o_ro       = o_ro_sc + ROSC_N * (int)sizeof(RoScT);        //  256 B
    static constexpr int o_after_ro = up(o_ro + 256);                               // 1312 B (U4) / 2304 B (Q2)

    static constexpr int o_e04s     = o_after_ro;                                   // 1024 B
    static constexpr int o_after_e0 = o_e04s + 256 * 4;

    // Prepare transient (in o_after_e0)
    static constexpr int o_sort_k   = o_after_e0;                                   // 1024 B (4w) / 2048 B (8w)
    static constexpr int o_pred_H   = o_sort_k + ((NT >= 256) ? 512 : 256) * 4;     // 1152 B (i32[9*32])
    static constexpr int o_conv     = up(o_pred_H + 9 * 32 * 4);                    // 1024 B (f32[8*32])
    static constexpr int sz_prep    = up(o_conv + 8 * 32 * 4) - o_scratch;

    // Eval transient (in o_after_e0)
    static constexpr int o_qlow     = o_after_e0;                                   // NW * 96 * 4 B
    static constexpr int sz_eval    = up(o_qlow + NW * Q_PER_WARP * 4) - o_scratch;

    // Pure-SMEM dedup (overlaps e04s only when OVERLAY_E04S is true)
    static constexpr int o_ht_u     = OVERLAY_E04S ? o_after_ro : o_after_e0;
    static constexpr int o_ht_uc    = o_ht_u + HT_N * 4;
    static constexpr int sz_dedup   = up(o_ht_uc + HT_N * 4) - o_scratch;

    // Overlay B (select_beam): hist/edge/wsum (2624 B) are dead before new_bG/sel_jb scatter
    static constexpr int o_new_bG   = o_scratch;                                    // 4 * KM B
    static constexpr int o_sel_jb   = up(o_new_bG + KM * 4);                        // 2 * KM B
    static constexpr int o_sel_off  = up(o_sel_jb + KM * 2);                        // 2048 B (i32[512])
    static constexpr int o_hist     = o_scratch;                                    // 2048 B (i32[512])
    static constexpr int o_edge     = o_hist + V8_NBIN_SEL * 4;                     //  512 B (u64[64])
    static constexpr int o_wsum     = o_edge + 64 * 8;                              //   64 B (i32[16])
    static_assert(o_sel_off >= o_wsum + 16 * 4, "LayV8: sel_off must not overlap hist/edge/wsum");
    static constexpr int sz_sel     = up(o_sel_off + V8_NBIN_SEL * 4) - o_scratch;

    static constexpr int sz_ovl_1   = (sz_prep > sz_eval) ? sz_prep : sz_eval;
    static constexpr int sz_ovl_2   = (sz_ovl_1 > sz_dedup) ? sz_ovl_1 : sz_dedup;
    static constexpr int sz_ovl     = (sz_ovl_2 > sz_sel) ? sz_ovl_2 : sz_sel;
    static constexpr int total      = up(o_scratch + sz_ovl);

    static __device__ __forceinline__ FixedV8<MODE>* F() { return reinterpret_cast<FixedV8<MODE>*>(g_v8_smem); }
    static __device__ __forceinline__ uint2* bGM() { return reinterpret_cast<uint2*>(g_v8_smem + o_bGM); }
    static __device__ __forceinline__ float* e04s() { return reinterpret_cast<float*>(g_v8_smem + o_e04s); }
    static __device__ __forceinline__ RoScT* ro_sc() { return reinterpret_cast<RoScT*>(g_v8_smem + o_ro_sc); }
    static __device__ __forceinline__ uint8_t* ro() { return reinterpret_cast<uint8_t*>(g_v8_smem + o_ro); }
    static __device__ __forceinline__ uint32_t* sort_k() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_sort_k); }
    static __device__ __forceinline__ int* pred_H() { return reinterpret_cast<int*>(g_v8_smem + o_pred_H); }
    static __device__ __forceinline__ float* conv_buf() { return reinterpret_cast<float*>(g_v8_smem + o_conv); }
    static __device__ __forceinline__ uint32_t* qlow_base() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_qlow); }
    static __device__ __forceinline__ uint32_t* ht_u() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_ht_u); }
    static __device__ __forceinline__ uint32_t* ht_uc() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_ht_uc); }
    static __device__ __forceinline__ int* hist() { return reinterpret_cast<int*>(g_v8_smem + o_hist); }
    static __device__ __forceinline__ unsigned long long* edge_buf() { return reinterpret_cast<unsigned long long*>(g_v8_smem + o_edge); }
    static __device__ __forceinline__ int* wsum() { return reinterpret_cast<int*>(g_v8_smem + o_wsum); }
    static __device__ __forceinline__ int* sel_off() { return reinterpret_cast<int*>(g_v8_smem + o_sel_off); }
    static __device__ __forceinline__ uint32_t* new_bG() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_new_bG); }
    static __device__ __forceinline__ uint16_t* sel_jb() { return reinterpret_cast<uint16_t*>(g_v8_smem + o_sel_jb); }
    static __device__ __forceinline__ uint64_t* wbest() { return reinterpret_cast<uint64_t*>(g_v8_smem + o_scratch); }
};

// Verify occupancy SMEM limits on 99 KiB sm_86/89/120 & 164 KiB sm_80!
static_assert(LayV8<MODE_U4_V8, 8, 1024, 256>::total <= 24576, "fq1 KM=1024 NT=256 must fit 4 CTAs/SM");
static_assert(LayV8<MODE_U4_V8, 8, 1024, 512>::total <= 24576, "fq1 KM=1024 NT=512 must fit 2 CTAs/SM");
static_assert(LayV8<MODE_Q2, 10, 1024, 128>::total <= 20864, "fq1p25 KM=1024 NT=128 must fit 8 CTAs/SM on sm_80");
static_assert(LayV8<MODE_Q2, 10, 1024, 256>::total <= 24576, "fq1p25 KM=1024 NT=256 must fit 4 CTAs/SM");
static_assert(LayV8<MODE_Q2, 10, 1024, 512>::total <= 24576, "fq1p25 KM=1024 NT=512 must fit 2 CTAs/SM");
static_assert(LayV8<MODE_Q2, 12, 512, 256>::total <= 24576, "fq1p5 KM=512 NT=256 must fit 4 CTAs/SM");
static_assert(LayV8<MODE_Q2, 12, 512, 512>::total <= 24576, "fq1p5 KM=512 NT=512 must fit 2 CTAs/SM");
static_assert(LayV8<MODE_Q2, 12, 1024, 256>::total <= 24576, "fq1p5 KM=1024 NT=256 must fit 4 CTAs/SM");
static_assert(LayV8<MODE_Q2, 12, 1024, 512>::total <= 24576, "fq1p5 KM=1024 NT=512 must fit 2 CTAs/SM");

// ============================================================================
// Sound per-T 8-lane DP4A slack (computed by 1 warp, zero extra __syncthreads)
// ============================================================================

template <int MODE>
__device__ __forceinline__ void v8_compute_dp_slack_warp(FixedV8<MODE>* const F, float T, int lane) {
    constexpr int CMAX = V8Traits<MODE>::CMAX;
    constexpr int S = V8Traits<MODE>::S_SCALE;
    if (!F->dp4a_ok || !(T < 1e12f)) {
        if (lane == 0) F->dp_use = 0;
        return;
    }
    const float dTM = __fsub_ru(T, F->Mmin);
    const float dTM_hi = __fmul_ru(dTM, 1.00001f);
    const float A = F->dp_A;
    const uint32_t bmq0 = F->dp_bmq0;
    const uint32_t bmq1 = F->dp_bmq1;

    float slack_sum = 0.0f;
    float slack_2367 = 0.0f;
    bool impossible = false;

    if constexpr (MODE == MODE_U4_V8) {
        // CMAX == 15: half-warps (0..15 and 16..31) reduce 2 weight lanes simultaneously!
        const int half = lane >> 4;
        const int c = lane & 15;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int v = p * 2 + half;
            const float e_lim_v = __fsub_ru(dTM_hi, F->emin_other7_rd[v]);
            const uint32_t pack = (v < 4) ? bmq0 : bmq1;
            const int8_t nqv = (int8_t)((pack >> (8 * (v & 3))) & 0xFFu);
            const int qv = -(int)nqv; // exact qv in [-127..128]
            float smax = -1e30f;
            const float ev = F->tab_err[v][c];
            if (ev <= e_lim_v) {
                const int d = S * c - qv;
                const float Ic = (float)(d * d);
                smax = __fsub_ru(Ic, __fmul_rd(A, ev));
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                smax = fmaxf(smax, __shfl_xor_sync(V8_FULL, smax, off));
            }
            const float s0 = __shfl_sync(V8_FULL, smax, 0);
            const float s1 = __shfl_sync(V8_FULL, smax, 16);
            if (s0 < -1e20f || s1 < -1e20f) impossible = true;
            else {
                slack_sum = __fadd_ru(__fadd_ru(slack_sum, s0), s1);
                if (p == 1 || p == 3) slack_2367 = __fadd_ru(__fadd_ru(slack_2367, s0), s1);
            }
        }
    } else {
        #pragma unroll 1
        for (int v = 0; v < 8; ++v) {
            const float e_lim_v = __fsub_ru(dTM_hi, F->emin_other7_rd[v]);
            const uint32_t pack = (v < 4) ? bmq0 : bmq1;
            const int qv = (int)((pack >> (8 * (v & 3))) & 0xFFu); // unsigned S=8 q_v in [0..255]
            float smax = -1e30f;
            if (lane <= CMAX) {
                const float ev = F->tab_err[v][lane];
                if (ev <= e_lim_v) {
                    const int d = S * lane - qv;
                    const float Ic = (float)(d * d);
                    smax = fmaxf(smax, __fsub_ru(Ic, __fmul_rd(A, ev)));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                smax = fmaxf(smax, __shfl_xor_sync(V8_FULL, smax, off));
            }
            if (smax < -1e20f) {
                impossible = true;
            } else {
                slack_sum = __fadd_ru(slack_sum, smax);
            }
        }
    }
    if (lane == 0) {
        F->dp_slack_sum = impossible ? -1e30f : slack_sum;
        F->dp_slack_2367 = impossible ? -1e30f : slack_2367;
        F->dp_use = 1;
    }
}

// ============================================================================
// 4-warp 2-sync tree 32-bin convolution predictor for 8 weight lanes + beam M
// ============================================================================

__device__ __forceinline__ float v8_warp_conv32(float ha, float hb, int lane) {
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 32; ++i) {
        const float a = __shfl_sync(V8_FULL, ha, i);
        const float b = __shfl_sync(V8_FULL, hb, (lane - i) & 31);
        acc = fmaf(a, (lane >= i) ? b : 0.0f, acc);
    }
    return acc;
}

template <int MODE>
__device__ __forceinline__ void v8_conv32_finish(
    FixedV8<MODE>* const F, float q, float target, float D, int try_idx, int lane) {
    float acc = q;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float y = __shfl_up_sync(V8_FULL, acc, off);
        if (lane >= off) acc += y;
    }
    const float thr = target / (float)F->cur_ns;
    const unsigned hb = __ballot_sync(V8_FULL, acc >= thr);
    const int k = hb ? (__ffs(hb) - 1) : 32;
    const float prev_acc = (k < 32) ? __shfl_sync(V8_FULL, acc - q, k) : 0.0f;
    const float qk = (k < 32) ? __shfl_sync(V8_FULL, q, k) : 0.0f;

    int done_T = 0;
    float T_out = V8_QINF;
    if (lane == 0) {
        const float d = D / 32.0f;
        if (k >= 32 && try_idx < 11) {
            F->D = D * 8.0f;
            F->flag = 1;
        } else if (k < 6 && try_idx < 11) {
            F->D = (k < 1) ? (D * 0.125f) : ((float)(k + 2) * d * 1.45f);
            F->flag = 1;
        } else if (k >= 32 && F->T_hi >= V8_QINF) {
            F->T = V8_QINF;
            F->flag = 0;
            T_out = V8_QINF;
        } else {
            const float base = F->base;
            const float frac = (k < 32 && qk > 0.0f) ? fminf(fmaxf((thr - prev_acc) / qk, 0.0f), 1.0f) : 1.0f;
            float T = (k >= 32) ? F->T_hi : (base + ((float)k + frac) * d);
            const float T_lo = F->T_lo, T_hi = F->T_hi;
            if (T_lo >= 0.0f && !(T > T_lo)) {
                if (T_hi < V8_QINF) {
                    const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
                    T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_lo;
                } else {
                    T = base + (T_lo - base) * 2.0f;
                    if (!(T > T_lo)) T = __uint_as_float(__float_as_uint(T_lo) + 1u);
                }
            }
            if (T_hi < V8_QINF && !(T < T_hi)) {
                if (T_lo >= 0.0f) {
                    const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
                    T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_hi;
                } else {
                    T = base + (T_hi - base) * 0.75f;
                    if (!(T < T_hi)) T = (T_hi > 0.0f) ? __uint_as_float(__float_as_uint(T_hi) - 1u) : T_hi;
                }
            }
            if ((T_lo >= 0.0f && !(T > T_lo)) || (T_hi < V8_QINF && !(T < T_hi))) F->fail = 1;
            F->T = T;
            F->flag = 0;
            T_out = T;
            if (k < 32) F->D = fmaxf((float)(k + 2) * d * 1.45f, 1e-12f);
        }
        if (!F->flag) {
            F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
            F->umin = 0x7F800000u; F->umax = 0u;
            done_T = 1;
        }
    }
    done_T = __shfl_sync(V8_FULL, done_T, 0);
    if (done_T) {
        T_out = __shfl_sync(V8_FULL, T_out, 0);
        v8_compute_dp_slack_warp<MODE>(F, T_out, lane);
    }
}

// 4-warp tree conv32: ONLY 2 internal __syncthreads + volatile vcbuf (0 compiler hoisting!).
template <int MODE>
__device__ __forceinline__ void v8_tree_conv32_4w(
    FixedV8<MODE>* const F, const int* __restrict__ pred_H, float* __restrict__ cbuf,
    float target, float D, int try_idx, int wid, int lane, float hn04) {
    constexpr float HN = V8Traits<MODE>::H_NORM;
    volatile float* const vcbuf = cbuf;

    // Stage 1: warps 0..3 compute H01, H23, H45, H67 in registers -> vcbuf[0..3]
    if (wid < 4) {
        const float hn_a = ((wid == 0 || wid == 2) ? hn04 : HN);
        const float ha = (float)pred_H[(wid * 2) * 32 + lane] * hn_a;
        const float hb = (float)pred_H[(wid * 2 + 1) * 32 + lane] * HN;
        vcbuf[wid * 32 + lane] = v8_warp_conv32(ha, hb, lane);
    }
    __syncthreads();
    // Stage 2: warps 0, 1 compute H03, H47 in registers -> vcbuf[4..5]
    if (wid < 2) {
        const float ha = vcbuf[(wid * 2) * 32 + lane];
        const float hb = vcbuf[(wid * 2 + 1) * 32 + lane];
        vcbuf[(4 + wid) * 32 + lane] = v8_warp_conv32(ha, hb, lane);
    }
    __syncthreads();
    // Stage 3 + Stage 4: warp 0 computes H07 and Q completely in registers + finish!
    if (wid == 0) {
        const float h03 = vcbuf[4 * 32 + lane];
        const float h47 = vcbuf[5 * 32 + lane];
        const float h07 = v8_warp_conv32(h03, h47, lane);
        const float hm = (float)pred_H[8 * 32 + lane];
        const float q = v8_warp_conv32(hm, h07, lane);
        v8_conv32_finish<MODE>(F, q, target, D, try_idx, lane);
    }
    __syncthreads();
}

// 8-warp (NT=256) all-parallel 32-bin tree convolution (16+8+4+4 = 32 taps depth vs 128!).
// Reuses pred_H[0..255] (dead after Stage 1) as ping-pong buffer while preserving pred_H[256..287] (HM)!
template <int MODE, int NT = 256>
__device__ __forceinline__ void v8_tree_conv32_8w(
    FixedV8<MODE>* const F, int* __restrict__ pred_H, float* __restrict__ cbuf,
    float target, float D, int try_idx, int wid, int lane, float hn04) {
    constexpr float HN = V8Traits<MODE>::H_NORM;
    volatile float* const vcbuf = cbuf;
    volatile float* const vbuf2 = reinterpret_cast<volatile float*>(pred_H);
    const bool act = (NT == 256) || (wid < 8);

    // Stage 1: warps 0..7 = 2 warps/pair (16 taps each) -> vcbuf[0..255]
    if (act) {
        const int pair = wid >> 1;
        const int sub = wid & 1;
        const float hn_a = ((pair == 0 || pair == 2) ? hn04 : HN);
        const float ha = (float)pred_H[(pair * 2) * 32 + lane] * hn_a;
        const float hb = (float)pred_H[(pair * 2 + 1) * 32 + lane] * HN;
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            const int i = k * 2 + sub;
            const float a = __shfl_sync(V8_FULL, ha, i);
            const float b = __shfl_sync(V8_FULL, hb, (lane - i) & 31);
            acc = fmaf(a, (lane >= i) ? b : 0.0f, acc);
        }
        vcbuf[(pair + sub * 4) * 32 + lane] = acc;
    }
    __syncthreads();

    // Stage 2: warps 0..7 = 4 warps/pair (8 taps each) -> vbuf2[0..255]
    if (act) {
        const int pair2 = wid >> 2;
        const int sub4 = wid & 3;
        const float ha = vcbuf[(pair2 * 2) * 32 + lane] + vcbuf[(4 + pair2 * 2) * 32 + lane];
        const float hb = vcbuf[(pair2 * 2 + 1) * 32 + lane] + vcbuf[(4 + pair2 * 2 + 1) * 32 + lane];
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 8; ++k) {
            const int i = k * 4 + sub4;
            const float a = __shfl_sync(V8_FULL, ha, i);
            const float b = __shfl_sync(V8_FULL, hb, (lane - i) & 31);
            acc = fmaf(a, (lane >= i) ? b : 0.0f, acc);
        }
        vbuf2[wid * 32 + lane] = acc;
    }
    __syncthreads();

    // Stage 3: warps 0..7 compute H07 = H03 * H47 (4 taps each) -> vcbuf[0..255]
    if (act) {
        const float h03 = (vbuf2[0 * 32 + lane] + vbuf2[1 * 32 + lane]) +
                          (vbuf2[2 * 32 + lane] + vbuf2[3 * 32 + lane]);
        const float h47 = (vbuf2[4 * 32 + lane] + vbuf2[5 * 32 + lane]) +
                          (vbuf2[6 * 32 + lane] + vbuf2[7 * 32 + lane]);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = k * 8 + wid;
            const float a = __shfl_sync(V8_FULL, h03, i);
            const float b = __shfl_sync(V8_FULL, h47, (lane - i) & 31);
            acc = fmaf(a, (lane >= i) ? b : 0.0f, acc);
        }
        vcbuf[wid * 32 + lane] = acc;
    }
    __syncthreads();

    // Stage 4: warps 0..7 compute Q = HM * H07 (4 taps each) -> vbuf2[0..255]
    if (act) {
        const float h07 = ((vcbuf[0 * 32 + lane] + vcbuf[1 * 32 + lane]) +
                           (vcbuf[2 * 32 + lane] + vcbuf[3 * 32 + lane])) +
                          ((vcbuf[4 * 32 + lane] + vcbuf[5 * 32 + lane]) +
                           (vcbuf[6 * 32 + lane] + vcbuf[7 * 32 + lane]));
        const float hm = (float)pred_H[8 * 32 + lane];
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = k * 8 + wid;
            const float a = __shfl_sync(V8_FULL, hm, i);
            const float b = __shfl_sync(V8_FULL, h07, (lane - i) & 31);
            acc = fmaf(a, (lane >= i) ? b : 0.0f, acc);
        }
        vbuf2[wid * 32 + lane] = acc;
    }
    __syncthreads();

    if (wid == 0) {
        const float q = ((vbuf2[0 * 32 + lane] + vbuf2[1 * 32 + lane]) +
                         (vbuf2[2 * 32 + lane] + vbuf2[3 * 32 + lane])) +
                        ((vbuf2[4 * 32 + lane] + vbuf2[5 * 32 + lane]) +
                         (vbuf2[6 * 32 + lane] + vbuf2[7 * 32 + lane]));
        v8_conv32_finish<MODE>(F, q, target, D, try_idx, lane);
    }
    __syncthreads();
}

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void predict_T32_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    constexpr int NC = L::NC;
    constexpr int NB = 32;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int* const pred_H = L::pred_H();
    float* const cbuf = L::conv_buf();
    const float target = F->cur_ptarget;
    const int Kcur = F->Kcur;
    const uint2* const bGM = L::bGM();
    const float Mmin = F->Mmin;
    const int c_lo = F->cur_c_lo;
    const int n_lo = F->cur_n_lo;
    const float hn04 = (c_lo > 0) ? (1.0f / (float)n_lo) : V8Traits<MODE>::H_NORM;

    #pragma unroll 1
    for (int tr = F->pred_start_try; tr < 12; ++tr) {
        const float D = fmaxf(F->D, 1e-12f);
        const float inv = (float)NB / D;
        if (!(inv < V8_QINF)) {
            if (tid < 16) F->p_cnt[tid] = 0;
            if (tid == 0) {
                F->T = V8_QINF; F->flag = 0;
                F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
                F->umin = 0x7F800000u; F->umax = 0u; F->dp_use = 0;
            }
            __syncthreads();
            return;
        }
        for (int i = tid; i < 9 * NB; i += NT) pred_H[i] = 0;
        if (tid < 16) F->p_cnt[tid] = 0;
        __syncthreads();

        const float b_lim = (float)NB - 0.5f;
        if (c_lo == 0) {
            for (int idx = tid; idx < 8 * NC; idx += NT) {
                const int v = idx / NC;
                const int c = idx - v * NC;
                const float fa = (F->tab_err[v][c] - F->emin[v]) * inv;
                if (fa < b_lim) {
                    const int b = (fa > 0.0f) ? (int)(fa + 0.5f) : 0;
                    const int w = (MODE == MODE_U4_V8) ? 1 : (int)D_CN_Q2[c];
                    v8_smem_red_add_s32(&pred_H[v * NB + b], w);
                }
            }
        } else {
            for (int idx = tid; idx < 8 * NC; idx += NT) {
                const int v = idx / NC;
                if (v == 0 || v == 4) continue;
                const int c = idx - v * NC;
                const float fa = (F->tab_err[v][c] - F->emin[v]) * inv;
                if (fa < b_lim) {
                    const int b = (fa > 0.0f) ? (int)(fa + 0.5f) : 0;
                    const int w = (MODE == MODE_U4_V8) ? 1 : (int)D_CN_Q2[c];
                    v8_smem_red_add_s32(&pred_H[v * NB + b], w);
                }
            }
            const uint32_t K0p = F->cur_K0p, K1p = F->cur_K1p;
            const uint32_t f_mask = F->forced_lo_mask;
            for (int i = tid; i < n_lo; i += NT) {
                const uint32_t sym_lo = ((uint32_t)i << c_lo) | f_mask;
                const uint32_t a0 = (sym_lo * K0p) & 0xFFu;
                uint32_t w0, w4;
                if constexpr (MODE == MODE_U4_V8) {
                    w0 = a0 & 0xFu; w4 = a0 >> 4;
                } else {
                    w0 = (a0 & 0xFu) + (a0 >> 4);
                    const uint32_t b0 = (sym_lo * K1p) & 0xFFu;
                    w4 = (b0 & 0xFu) + (b0 >> 4);
                }
                const float fa0 = (F->tab_err[0][w0] - F->emin[0]) * inv;
                if (fa0 < b_lim) v8_smem_red_add_s32(&pred_H[0 * NB + ((fa0 > 0.0f) ? (int)(fa0 + 0.5f) : 0)], 1);
                const float fa4 = (F->tab_err[4][w4] - F->emin[4]) * inv;
                if (fa4 < b_lim) v8_smem_red_add_s32(&pred_H[4 * NB + ((fa4 > 0.0f) ? (int)(fa4 + 0.5f) : 0)], 1);
            }
        }
        if constexpr (MODE == MODE_U4_V8) {
            if (Kcur >= 512) {
                for (int s = tid; s < 512; s += NT) {
                    const int j = s * 2;
                    if (j < Kcur) {
                        const float fa = (__uint_as_float(bGM[j].y) - Mmin) * inv;
                        if (fa < b_lim) v8_smem_red_add_s32(&pred_H[8 * NB + ((fa > 0.0f) ? (int)(fa + 0.5f) : 0)], 2);
                    }
                }
            } else {
                for (int j = tid; j < Kcur; j += NT) {
                    const float fa = (__uint_as_float(bGM[j].y) - Mmin) * inv;
                    if (fa < b_lim) v8_smem_red_add_s32(&pred_H[8 * NB + ((fa > 0.0f) ? (int)(fa + 0.5f) : 0)], 1);
                }
            }
        } else {
            for (int j = tid; j < Kcur; j += NT) {
                const float fa = (__uint_as_float(bGM[j].y) - Mmin) * inv;
                if (fa < b_lim) {
                    const int b = (fa > 0.0f) ? (int)(fa + 0.5f) : 0;
                    v8_smem_red_add_s32(&pred_H[8 * NB + b], 1);
                }
            }
        }
        __syncthreads();

        if constexpr (NT >= 256) {
            v8_tree_conv32_8w<MODE, NT>(F, pred_H, cbuf, target, D, tr, wid, lane, hn04);
        } else {
            v8_tree_conv32_4w<MODE>(F, pred_H, cbuf, target, D, tr, wid, lane, hn04);
        }
        if (!F->flag) return;
    }

    if (tid < 16) F->p_cnt[tid] = 0;
    if (tid == 0) {
        F->T = V8_QINF; F->flag = 0;
        F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
        F->umin = 0x7F800000u; F->umax = 0u; F->dp_use = 0;
    }
    __syncthreads();
}

// ============================================================================
// Step Preparation: tab_err[8][NC], emin[8], 4-warp 256-sym_lo sort, DP4A, predict_T
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void prepare_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    constexpr int CMAX = L::CMAX;
    constexpr int NC = L::NC;
    constexpr int S = L::S_SCALE;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nsteps = F->cfg_nsteps;
    const int K = F->cfg_K;
    const int sc = F->cfg_sc;
    const float centre = F->cfg_centre;
    const float unit = F->cfg_unit;
    const float tmul = F->cfg_tmul;
    const int t = F->step_t;
    int tx = t + F->pass_roll;
    if (tx >= nsteps) tx -= nsteps;
    const int ph = tx & 3;
    const uint32_t K0p = D_K0[ph];
    const uint32_t K1p = D_K1[ph];
    const int Kcur = F->Kcur;

    int c_bits = 0;
    uint32_t forced_low = 0u;
    if (F->pass_is2) {
        const int rem = (nsteps - 1) - t;
        const int rem_bits = rem * KSC;
        if (rem_bits < L::LG) {
            c_bits = L::LG - rem_bits;
            if (c_bits > KSC) c_bits = KSC;
            forced_low = (F->o_state >> rem_bits) & ((1u << c_bits) - 1u);
        }
    }
    const int c_lo = (c_bits < 8) ? c_bits : 8;
    const int c_hi = (c_bits > 8) ? (c_bits - 8) : 0;
    const int n_lo = 1 << (8 - c_lo);
    const int n_hi = 1 << (KSC - 8 - c_hi);
    const int ns = n_lo * n_hi;
    const uint32_t forced_lo_mask = forced_low & ((1u << c_lo) - 1u);
    const uint32_t forced_hi_base = forced_low >> 8;

    const bool all_fit = ((int64_t)Kcur * (int64_t)ns <= (int64_t)K);
    const bool small_exact = (F->pass_is2 && c_bits > 0 && (int64_t)Kcur * (int64_t)ns <= (int64_t)L::BUF_RAW);
    const bool need_pred = (!all_fit) && (!small_exact) && (Kcur > 1) && (ns > 1) &&
                           ((int64_t)Kcur * (int64_t)ns > (int64_t)V8_MAX_CAND);
    const bool is_p1_last = (!F->pass_is2 && t == nsteps - 1);
    const float want_k = is_p1_last ? 16.0f : ((float)K * tmul);
    const float ptarget = want_k * F->rho / F->cal;

    const float* const xt = F->x_tile + 8 * tx;

    if (tid < 16) F->p_cnt[tid] = 0;
    if (tid == 0) {
        F->cur_K0p = K0p; F->cur_K0p8 = K0p << 8;
        F->cur_K1p = K1p; F->cur_K1p8 = K1p << 8;
        F->cur_ph = ph;
        F->cur_c_bits = c_bits; F->cur_c_lo = c_lo; F->cur_c_hi = c_hi;
        F->cur_n_lo = n_lo; F->cur_n_hi = n_hi; F->cur_ns = ns;
        F->forced_low = forced_low; F->forced_lo_mask = forced_lo_mask; F->forced_hi_base = forced_hi_base;
        F->cur_all_fit = all_fit ? 1 : 0;
        F->cur_ptarget = ptarget;
        F->step_rho = F->rho; F->step_cal = F->cal;
        F->attempt = 0;
        F->T = V8_QINF; F->T_lo = -1.0f; F->T_hi = V8_QINF; F->flag = 0;
        F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
        F->umin = 0x7F800000u; F->umax = 0u; F->dp_use = 0;
    }

    const float D0 = fmaxf(F->D, 1e-12f);
    const float inv0 = 32.0f / D0;
    const bool do_fused_pred = (MODE == MODE_U4_V8 && NT == 256) && need_pred && (c_lo == 0) && (inv0 < V8_QINF);

    // Phase 1: exact tab_err[8][NC] (for U4 NT=256, threads 128..255 simultaneously zero pred_H!)
    if constexpr (MODE == MODE_U4_V8 && NT == 256) {
        if (tid < 128) {
            const int v = tid >> 4;
            const int c = tid & 15;
            const float xv = __ldg(&xt[v]);
            const float qv = (float)(sc * c);
            const float d = xv - (qv - centre) * unit;
            F->tab_err[v][c] = d * d;
        } else if (do_fused_pred) {
            int* const pred_H = L::pred_H();
            const int idx0 = tid - 128;
            pred_H[idx0] = 0;
            pred_H[idx0 + 128] = 0;
            if (idx0 < 32) pred_H[idx0 + 256] = 0;
        }
    } else {
        for (int idx = tid; idx < 8 * NC; idx += NT) {
            const int v = idx / NC;
            const int c = idx - v * NC;
            const float xv = __ldg(&xt[v]);
            const float qv = (float)(sc * c);
            const float d = xv - (qv - centre) * unit;
            F->tab_err[v][c] = d * d;
        }
    }
    // Static DP4A parameters
    if (tid == NT - 1) {
        const float eff_u = unit * (float)sc;
        if (eff_u > 1e-6f) {
            const float inv_eu = 1.0f / eff_u;
            const float mid_c = centre / (float)sc;
            uint32_t bmq0 = 0u, bmq1 = 0u;
            int sum_q2 = 0;
            if constexpr (MODE == MODE_U4_V8) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const float cd = fmaf(__ldg(&xt[v]), inv_eu, mid_c);
                    const int qv = (int)rintf(fminf(fmaxf((float)S * cd, -127.0f), 128.0f));
                    sum_q2 += qv * qv;
                    bmq0 |= ((uint32_t)(uint8_t)(int8_t)(-qv) << (8 * v));
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const float cd = fmaf(__ldg(&xt[4 + v]), inv_eu, mid_c);
                    const int qv = (int)rintf(fminf(fmaxf((float)S * cd, -127.0f), 128.0f));
                    sum_q2 += qv * qv;
                    bmq1 |= ((uint32_t)(uint8_t)(int8_t)(-qv) << (8 * v));
                }
            } else {
                // T1-1: unsigned S=8 q_v clamped to [0, 255]; exact per-lane slack guarantees 0 false negatives
                // even for out-of-range cd < 0 or cd > 31.875!
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const float cd = fmaf(__ldg(&xt[v]), inv_eu, mid_c);
                    const int qv = (int)rintf(fminf(fmaxf((float)S * cd, 0.0f), 255.0f));
                    bmq0 |= ((uint32_t)qv << (8 * v));
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const float cd = fmaf(__ldg(&xt[4 + v]), inv_eu, mid_c);
                    const int qv = (int)rintf(fminf(fmaxf((float)S * cd, 0.0f), 255.0f));
                    bmq1 |= ((uint32_t)qv << (8 * v));
                }
            }
            const float A = ((float)(S * S) / (eff_u * eff_u)) * ((MODE == MODE_Q2) ? 1.02f : 1.0005f);
            F->dp_bmq0 = bmq0;
            F->dp_bmq1 = bmq1;
            F->dp_bmq2367 = (bmq0 >> 16) | (bmq1 & 0xFFFF0000u);
            F->dp_sum_4q2 = sum_q2;
            F->dp_A = A;
            F->dp_A_mul = __fmul_ru(A, 1.00001f);
            F->dp4a_ok = 1;
        } else {
            F->dp4a_ok = 0;
        }
    }
    __syncthreads();

    if (Kcur == 1 || ns == 1 || small_exact) return;

    // Build uint32_t e04_rd_trunc keys for 256-element block bitonic sort
    auto make_key = [&](int id) __attribute__((always_inline)) -> uint32_t {
        if (id >= n_lo) return 0xFFFFFFFFu;
        const uint32_t sym_lo = ((uint32_t)id << c_lo) | forced_lo_mask;
        const uint32_t a0 = (sym_lo * K0p) & 0xFFu;
        uint32_t w0, w4;
        if constexpr (MODE == MODE_U4_V8) {
            w0 = a0 & 0xFu; w4 = a0 >> 4;
        } else {
            w0 = (a0 & 0xFu) + (a0 >> 4);
            const uint32_t b0 = (sym_lo * K1p) & 0xFFu;
            w4 = (b0 & 0xFu) + (b0 >> 4);
        }
        const float e04 = __fadd_rd(F->tab_err[0][w0], F->tab_err[4][w4]);
        return (__float_as_uint(e04) & 0xFFFFFF00u) | sym_lo;
    };

    auto store_sorted = [&](int pos, uint32_t kv) __attribute__((always_inline)) {
        if (pos < n_lo) {
            const uint32_t sym_lo = kv & 0xFFu;
            const float e04 = __uint_as_float(kv & 0xFFFFFF00u);
            L::e04s()[pos] = e04;
            L::ro()[pos] = (uint8_t)sym_lo;
            if constexpr (MODE == MODE_U4_V8) {
                L::ro_sc()[pos] = sym_lo * K0p;
            } else {
                L::ro_sc()[pos] = make_uint2(sym_lo * K0p, sym_lo * K1p);
            }
            if ((pos & 31) == 0) F->e04_c8[pos >> 5] = e04;
        } else {
            L::e04s()[pos] = V8_QINF;
            L::ro()[pos] = 0u;
            if constexpr (MODE == MODE_U4_V8) L::ro_sc()[pos] = 0u;
            else L::ro_sc()[pos] = make_uint2(0u, 0u);
            if ((pos & 31) == 0) F->e04_c8[pos >> 5] = V8_QINF;
        }
    };

    // Fused 5-sync Parallel Prepare for fq1 (NT=256):
    // Warps 0..3 run double-buffered 4w bitonic sort || Warps 4..7 run emin + pred_H + conv32 (tr==0) + slack!
    if constexpr (MODE == MODE_U4_V8 && NT == 256) {
        if (do_fused_pred) {
            constexpr float HN = V8Traits<MODE>::H_NORM;
            uint32_t* const sb0 = L::sort_k();
            uint32_t* const sb1 = sb0 + 256;
            int* const pred_H = L::pred_H();
            volatile float* const vcbuf = L::conv_buf();
            uint32_t ka = 0u, kb = 0u;

            // Phase 2 (Sync #1 -> #2): Warps 0..3 sort64 | Warps 4..7 emin[0..7] + pred_H[0..8]
            if (wid < 4) {
                ka = make_key(wid * 64 + lane);
                kb = make_key(wid * 64 + 32 + lane);
                v8_warp_bitonic_sort64<uint32_t>(ka, kb, lane, (wid & 1) == 0);
                sb0[wid * 64 + lane] = ka;
                sb0[wid * 64 + 32 + lane] = kb;
            } else {
                const int lw = wid - 4; // 0..3
                const int half = lane >> 4;
                const int c = lane & 15;
                const int v = lw * 2 + half;
                const float ev = F->tab_err[v][c];
                float em = ev;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    em = fminf(em, __shfl_xor_sync(V8_FULL, em, off));
                }
                if (c == 0) F->emin[v] = em;
                const float fa = (ev - em) * inv0;
                if (fa < 31.5f) {
                    const int b = (fa > 0.0f) ? (int)(fa + 0.5f) : 0;
                    v8_smem_red_add_s32(&pred_H[v * 32 + b], 1);
                }
                const uint2* const bGM = L::bGM();
                const float Mmin = F->Mmin;
                const int lt128 = tid - 128;
                if (Kcur >= 512) {
                    for (int s = lt128; s < 512; s += 128) {
                        const int j = s * 2;
                        if (j < Kcur) {
                            const float fm = (__uint_as_float(bGM[j].y) - Mmin) * inv0;
                            if (fm < 31.5f) v8_smem_red_add_s32(&pred_H[8 * 32 + ((fm > 0.0f) ? (int)(fm + 0.5f) : 0)], 2);
                        }
                    }
                } else {
                    for (int j = lt128; j < Kcur; j += 128) {
                        const float fm = (__uint_as_float(bGM[j].y) - Mmin) * inv0;
                        if (fm < 31.5f) v8_smem_red_add_s32(&pred_H[8 * 32 + ((fm > 0.0f) ? (int)(fm + 0.5f) : 0)], 1);
                    }
                }
            }
            __syncthreads();

            // Phase 3 (Sync #2 -> #3): Warps 0..3 sort128 -> sb1 | Warps 4..7 conv32 Stage 1 + emin_other
            if (wid < 4) {
                const bool asc128 = ((wid & 2) == 0);
                const int pw = wid ^ 1;
                const uint32_t oa = sb0[pw * 64 + lane];
                const uint32_t ob = sb0[pw * 64 + 32 + lane];
                const bool take_min = (((wid & 1) == 0) == asc128);
                ka = take_min ? min(ka, oa) : max(ka, oa);
                kb = take_min ? min(kb, ob) : max(kb, ob);
                v8_warp_bitonic_merge64<uint32_t>(ka, kb, lane, asc128);
                sb1[wid * 64 + lane] = ka;
                sb1[wid * 64 + 32 + lane] = kb;
            } else {
                const int lw = wid - 4;
                if (lw == 0 && lane < 8) {
                    const float e0 = F->emin[0], e1 = F->emin[1], e2 = F->emin[2], e3 = F->emin[3];
                    const float e4 = F->emin[4], e5 = F->emin[5], e6 = F->emin[6], e7 = F->emin[7];
                    float s = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        if (u != lane) s = __fadd_rd(s, F->emin[u]);
                    }
                    F->emin_other7_rd[lane] = s;
                    if (lane == 0) {
                        const float em_all = __fadd_rd(__fadd_rd(__fadd_rd(e0, e1), __fadd_rd(e2, e3)),
                                                       __fadd_rd(__fadd_rd(e4, e5), __fadd_rd(e6, e7)));
                        F->emin_all = em_all;
                        F->emin_other6_rd = __fadd_rd(__fadd_rd(__fadd_rd(e1, e2), e3),
                                                      __fadd_rd(__fadd_rd(e5, e6), e7));
                        F->emin_other4_rd = __fadd_rd(__fadd_rd(e2, e3), __fadd_rd(e6, e7));
                        F->base = F->Mmin + em_all;
                        F->pred_start_try = 1;
                    }
                }
                const float ha = (float)pred_H[(lw * 2) * 32 + lane] * HN;
                const float hb = (float)pred_H[(lw * 2 + 1) * 32 + lane] * HN;
                vcbuf[lw * 32 + lane] = v8_warp_conv32(ha, hb, lane);
            }
            __syncthreads();

            // Phase 4 (Sync #3 -> #4): Warps 0..3 sort256 j2=128 -> sb0 | Warps 4..5 conv32 Stage 2
            if (wid < 4) {
                const int pw2 = wid ^ 2;
                const uint32_t oa = sb1[pw2 * 64 + lane];
                const uint32_t ob = sb1[pw2 * 64 + 32 + lane];
                const bool take_min = ((wid & 2) == 0);
                ka = take_min ? min(ka, oa) : max(ka, oa);
                kb = take_min ? min(kb, ob) : max(kb, ob);
                sb0[wid * 64 + lane] = ka;
                sb0[wid * 64 + 32 + lane] = kb;
            } else if (wid < 6) {
                const int lw = wid - 4;
                const float ha = vcbuf[(lw * 2) * 32 + lane];
                const float hb = vcbuf[(lw * 2 + 1) * 32 + lane];
                vcbuf[(4 + lw) * 32 + lane] = v8_warp_conv32(ha, hb, lane);
            }
            __syncthreads();

            // Phase 5 (Sync #4 -> #5): Warps 0..3 sort256 j2=64 + merge64 + store_sorted | Warps 4..7 conv32 Stage 3 (8 taps/warp)
            volatile float* const vbuf2 = reinterpret_cast<volatile float*>(pred_H);
            if (wid < 4) {
                const int pw1 = wid ^ 1;
                const uint32_t oa = sb0[pw1 * 64 + lane];
                const uint32_t ob = sb0[pw1 * 64 + 32 + lane];
                const bool take_min = ((wid & 1) == 0);
                ka = take_min ? min(ka, oa) : max(ka, oa);
                kb = take_min ? min(kb, ob) : max(kb, ob);
                v8_warp_bitonic_merge64<uint32_t>(ka, kb, lane, true);
                store_sorted(wid * 64 + lane, ka);
                store_sorted(wid * 64 + 32 + lane, kb);
                if (tid < 4) L::ro_sc()[256 + tid] = 0u;
            } else {
                const int lw = wid - 4;
                const float h03 = vcbuf[4 * 32 + lane];
                const float h47 = vcbuf[5 * 32 + lane];
                float acc = 0.0f;
                #pragma unroll 4
                for (int k = 0; k < 8; ++k) {
                    const int i = k * 4 + lw;
                    const float a = __shfl_sync(V8_FULL, h03, i);
                    const float b = __shfl_sync(V8_FULL, h47, (lane - i) & 31);
                    acc = fmaf(a, (lane >= i) ? b : 0.0f, acc);
                }
                vbuf2[lw * 32 + lane] = acc;
            }
            __syncthreads();

            // Phase 6: all 8 warps compute Stage 4 (4 taps/warp) -> warp 0 finish + slack
            {
                const float h07 = (vbuf2[0 * 32 + lane] + vbuf2[1 * 32 + lane]) +
                                  (vbuf2[2 * 32 + lane] + vbuf2[3 * 32 + lane]);
                const float hm = (float)pred_H[8 * 32 + lane];
                float acc = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i = k * 8 + wid;
                    const float a = __shfl_sync(V8_FULL, hm, i);
                    const float b = __shfl_sync(V8_FULL, h07, (lane - i) & 31);
                    acc = fmaf(a, (lane >= i) ? b : 0.0f, acc);
                }
                vcbuf[wid * 32 + lane] = acc;
            }
            __syncthreads();
            if (wid == 0) {
                const float q = ((vcbuf[0 * 32 + lane] + vcbuf[1 * 32 + lane]) +
                                 (vcbuf[2 * 32 + lane] + vcbuf[3 * 32 + lane])) +
                                ((vcbuf[4 * 32 + lane] + vcbuf[5 * 32 + lane]) +
                                 (vcbuf[6 * 32 + lane] + vcbuf[7 * 32 + lane]));
                v8_conv32_finish<MODE>(F, q, ptarget, D0, 0, lane);
            }
            __syncthreads();

            if (F->flag) {
                predict_T32_v8<MODE, KSC, KM, NT>();
            }
            return;
        }
    }

    // Standard Phase 2: reduce emin[0..7]
    if constexpr (NT >= 256) {
        if (wid < 8) {
            const int v = wid;
            float em = (lane <= CMAX) ? F->tab_err[v][lane] : V8_QINF;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                em = fminf(em, __shfl_xor_sync(V8_FULL, em, off));
            }
            if (lane == 0) F->emin[v] = em;
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int v = wid + p * 4;
            float em = (lane <= CMAX) ? F->tab_err[v][lane] : V8_QINF;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                em = fminf(em, __shfl_xor_sync(V8_FULL, em, off));
            }
            if (lane == 0) F->emin[v] = em;
        }
    }

    if constexpr (NT >= 256) {
        uint32_t k0 = (NT == 256 || tid < 256) ? make_key(tid) : 0xFFFFFFFFu;
        v8_block_bitonic_sort256_8w<NT>(L::sort_k(), k0, wid, lane);
        if (NT == 256 || tid < 256) store_sorted(tid, k0);
    } else {
        uint32_t ka = make_key(wid * 64 + lane);
        uint32_t kb = make_key(wid * 64 + 32 + lane);
        v8_block_bitonic_sort256_4w(L::sort_k(), ka, kb, wid, lane);
        store_sorted(wid * 64 + lane, ka);
        store_sorted(wid * 64 + 32 + lane, kb);
    }
    if constexpr (MODE == MODE_U4_V8) {
        if (tid < 4) L::ro_sc()[256 + tid] = 0u;
    }

    if (tid < 8) {
        const float e0 = F->emin[0], e1 = F->emin[1], e2 = F->emin[2], e3 = F->emin[3];
        const float e4 = F->emin[4], e5 = F->emin[5], e6 = F->emin[6], e7 = F->emin[7];
        float s = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u != tid) s = __fadd_rd(s, F->emin[u]);
        }
        F->emin_other7_rd[tid] = s;
        if (tid == 0) {
            const float em_all = __fadd_rd(__fadd_rd(__fadd_rd(e0, e1), __fadd_rd(e2, e3)),
                                           __fadd_rd(__fadd_rd(e4, e5), __fadd_rd(e6, e7)));
            F->emin_all = em_all;
            F->emin_other6_rd = __fadd_rd(__fadd_rd(__fadd_rd(e1, e2), e3),
                                          __fadd_rd(__fadd_rd(e5, e6), e7));
            F->emin_other4_rd = __fadd_rd(__fadd_rd(e2, e3), __fadd_rd(e6, e7));
            F->base = F->Mmin + em_all;
            F->pred_start_try = 0;
        }
    }
    __syncthreads();

    if (need_pred) {
        predict_T32_v8<MODE, KSC, KM, NT>();
    }
}

// ============================================================================
// Exact FP32 8-lane flush (bit-identical left-to-right __fadd_rn)
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void flush_err8_2x_v8(int q_off_words, int qn) {
    using L = LayV8<MODE, KSC, KM, NT>;
    constexpr int P_CAP = L::P_CAP;
    constexpr int P_SHIFT = L::P_SHIFT;
    FixedV8<MODE>* const F = L::F();
    const int lane = threadIdx.x & 31;
    const uint32_t K0p8 = F->cur_K0p8;
    const uint32_t K1p8 = F->cur_K1p8;
    const float T = F->T;
    uint2* const buf_raw = F->buf_raw_ptr;
    const uint2* const bGM = L::bGM();
    const uint32_t* const qbase = L::qlow_base() + q_off_words;

    const bool v0 = (lane < qn);
    if (!v0) return;

    const uint32_t qv0 = qbase[lane];
    const uint32_t jb0 = qv0 >> 12, sh0 = (qv0 >> 8) & 0xFu, ki0 = qv0 & 0xFFu;
    const uint2 gm0 = bGM[jb0];
    const uint32_t sym0 = (sh0 << 8) | (uint32_t)L::ro()[ki0];
    const uint32_t g0 = gm0.x;
    const float M0 = __uint_as_float(gm0.y);
    const uint32_t P0 = (g0 << L::HI_BITS) | sh0;

    if (qn <= 32) {
        uint32_t cw0_0, cw1_0;
        if constexpr (MODE == MODE_U4_V8) {
            const uint32_t A0 = L::ro_sc()[ki0] + P0 * K0p8;
            cw0_0 = A0 & 0x0F0F0F0Fu;
            cw1_0 = (A0 >> 4) & 0x0F0F0F0Fu;
        } else {
            const uint2 sc0 = L::ro_sc()[ki0];
            const uint32_t A0 = sc0.x + P0 * K0p8;
            const uint32_t B0 = sc0.y + P0 * K1p8;
            cw0_0 = A0 - 15u * ((A0 >> 4) & 0x0F0F0F0Fu);
            cw1_0 = B0 - 15u * ((B0 >> 4) & 0x0F0F0F0Fu);
        }
        float e0 = F->tab_err[0][cw0_0 & 0xFFu];
        e0 = __fadd_rn(e0, F->tab_err[1][(cw0_0 >> 8) & 0xFFu]);
        e0 = __fadd_rn(e0, F->tab_err[2][(cw0_0 >> 16) & 0xFFu]);
        e0 = __fadd_rn(e0, F->tab_err[3][cw0_0 >> 24]);
        e0 = __fadd_rn(e0, F->tab_err[4][cw1_0 & 0xFFu]);
        e0 = __fadd_rn(e0, F->tab_err[5][(cw1_0 >> 8) & 0xFFu]);
        e0 = __fadd_rn(e0, F->tab_err[6][(cw1_0 >> 16) & 0xFFu]);
        e0 = __fadd_rn(e0, F->tab_err[7][cw1_0 >> 24]);
        const float cost0 = __fadd_rn(M0, e0);
        if (cost0 < T) {
            const uint32_t ng0 = ((g0 << KSC) | sym0) & L::MASK_G;
            const uint32_t part0 = (ng0 * 0x9E3779B1u) >> 28;
            const int idx0 = v8_smem_atomic_add_s32(&F->p_cnt[part0], 1);
            if (idx0 < P_CAP) {
                buf_raw[((size_t)part0 << P_SHIFT) + (size_t)idx0] =
                    make_uint2(__float_as_uint(cost0), (jb0 << 12) | sym0);
            }
        }
        return;
    }

    const bool v1 = (lane + 32 < qn);
    const uint32_t qv1 = v1 ? qbase[lane + 32] : qv0;
    const uint32_t jb1 = qv1 >> 12, sh1 = (qv1 >> 8) & 0xFu, ki1 = qv1 & 0xFFu;
    const uint2 gm1 = v1 ? bGM[jb1] : gm0;
    const uint32_t sym1 = v1 ? ((sh1 << 8) | (uint32_t)L::ro()[ki1]) : sym0;
    const uint32_t g1 = gm1.x;
    const float M1 = __uint_as_float(gm1.y);
    const uint32_t P1 = (g1 << L::HI_BITS) | sh1;

    uint32_t cw0_0, cw1_0, cw0_1, cw1_1;
    if constexpr (MODE == MODE_U4_V8) {
        const uint32_t A0 = L::ro_sc()[ki0] + P0 * K0p8;
        const uint32_t A1 = (v1 ? L::ro_sc()[ki1] : L::ro_sc()[ki0]) + P1 * K0p8;
        cw0_0 = A0 & 0x0F0F0F0Fu;
        cw1_0 = (A0 >> 4) & 0x0F0F0F0Fu;
        cw0_1 = A1 & 0x0F0F0F0Fu;
        cw1_1 = (A1 >> 4) & 0x0F0F0F0Fu;
    } else {
        const uint2 sc0 = L::ro_sc()[ki0];
        const uint2 sc1 = v1 ? L::ro_sc()[ki1] : sc0;
        const uint32_t A0 = sc0.x + P0 * K0p8;
        const uint32_t B0 = sc0.y + P0 * K1p8;
        const uint32_t A1 = sc1.x + P1 * K0p8;
        const uint32_t B1 = sc1.y + P1 * K1p8;
        cw0_0 = A0 - 15u * ((A0 >> 4) & 0x0F0F0F0Fu);
        cw1_0 = B0 - 15u * ((B0 >> 4) & 0x0F0F0F0Fu);
        cw0_1 = A1 - 15u * ((A1 >> 4) & 0x0F0F0F0Fu);
        cw1_1 = B1 - 15u * ((B1 >> 4) & 0x0F0F0F0Fu);
    }

    float e0 = F->tab_err[0][cw0_0 & 0xFFu];
    float e1 = F->tab_err[0][cw0_1 & 0xFFu];
    e0 = __fadd_rn(e0, F->tab_err[1][(cw0_0 >> 8) & 0xFFu]);
    e1 = __fadd_rn(e1, F->tab_err[1][(cw0_1 >> 8) & 0xFFu]);
    e0 = __fadd_rn(e0, F->tab_err[2][(cw0_0 >> 16) & 0xFFu]);
    e1 = __fadd_rn(e1, F->tab_err[2][(cw0_1 >> 16) & 0xFFu]);
    e0 = __fadd_rn(e0, F->tab_err[3][cw0_0 >> 24]);
    e1 = __fadd_rn(e1, F->tab_err[3][cw0_1 >> 24]);
    e0 = __fadd_rn(e0, F->tab_err[4][cw1_0 & 0xFFu]);
    e1 = __fadd_rn(e1, F->tab_err[4][cw1_1 & 0xFFu]);
    e0 = __fadd_rn(e0, F->tab_err[5][(cw1_0 >> 8) & 0xFFu]);
    e1 = __fadd_rn(e1, F->tab_err[5][(cw1_1 >> 8) & 0xFFu]);
    e0 = __fadd_rn(e0, F->tab_err[6][(cw1_0 >> 16) & 0xFFu]);
    e1 = __fadd_rn(e1, F->tab_err[6][(cw1_1 >> 16) & 0xFFu]);
    e0 = __fadd_rn(e0, F->tab_err[7][cw1_0 >> 24]);
    e1 = __fadd_rn(e1, F->tab_err[7][cw1_1 >> 24]);

    const float cost0 = __fadd_rn(M0, e0);
    const float cost1 = __fadd_rn(M1, e1);

    const bool h0 = (cost0 < T);
    const bool h1 = v1 && (cost1 < T);

    uint32_t part0 = 0u, part1 = 0u;
    int idx0 = P_CAP, idx1 = P_CAP;
    if (h0) {
        const uint32_t ng0 = ((g0 << KSC) | sym0) & L::MASK_G;
        part0 = (ng0 * 0x9E3779B1u) >> 28;
        idx0 = v8_smem_atomic_add_s32(&F->p_cnt[part0], 1);
    }
    if (h1) {
        const uint32_t ng1 = ((g1 << KSC) | sym1) & L::MASK_G;
        part1 = (ng1 * 0x9E3779B1u) >> 28;
        idx1 = v8_smem_atomic_add_s32(&F->p_cnt[part1], 1);
    }
    if (idx0 < P_CAP) {
        buf_raw[((size_t)part0 << P_SHIFT) + (size_t)idx0] =
            make_uint2(__float_as_uint(cost0), (jb0 << 12) | sym0);
    }
    if (idx1 < P_CAP) {
        buf_raw[((size_t)part1 << P_SHIFT) + (size_t)idx1] =
            make_uint2(__float_as_uint(cost1), (jb1 << 12) | sym1);
    }
}

// ============================================================================
// Candidate Evaluation: Kcur==1, ns==1, and Ultra-Fast e04 + Zero-Mul DP4A
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void eval_hits_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int Kcur = F->Kcur;
    const int ns = F->cur_ns;
    const uint32_t K0p = F->cur_K0p, K0p8 = F->cur_K0p8;
    const uint32_t K1p = F->cur_K1p, K1p8 = F->cur_K1p8;
    const float T = F->T;
    const uint2* const bGM = L::bGM();

    // Fast path 1: Kcur == 1 (t == 0) — all ns <= 4096 transitions have distinct g!
    if (Kcur == 1) {
        const uint2 gm0 = bGM[0];
        const float M0 = __uint_as_float(gm0.y);
        const uint32_t g0_sh = gm0.x << KSC;
        const int c_bits = F->cur_c_bits;
        const uint32_t fl = F->forced_low;
        uint2* const buf_uniq = F->buf_uniq_ptr;
        uint32_t l_min = 0x7F800000u, l_max = 0u;
        for (int si = tid; si < ns; si += NT) {
            const uint32_t sym = ((uint32_t)si << c_bits) | fl;
            const uint32_t s = g0_sh | sym;
            uint32_t cw0, cw1;
            if constexpr (MODE == MODE_U4_V8) {
                const uint32_t A = s * K0p;
                cw0 = A & 0x0F0F0F0Fu;
                cw1 = (A >> 4) & 0x0F0F0F0Fu;
            } else {
                const uint32_t A = s * K0p;
                const uint32_t B = s * K1p;
                cw0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
                cw1 = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
            }
            float se = F->tab_err[0][cw0 & 0xFFu];
            se = __fadd_rn(se, F->tab_err[1][(cw0 >> 8) & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[2][(cw0 >> 16) & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[3][cw0 >> 24]);
            se = __fadd_rn(se, F->tab_err[4][cw1 & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[5][(cw1 >> 8) & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[6][(cw1 >> 16) & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[7][cw1 >> 24]);
            const float cost = __fadd_rn(M0, se);
            const uint32_t uc = __float_as_uint(cost);
            buf_uniq[si] = make_uint2(uc, sym);
            l_min = min(l_min, uc);
            l_max = max(l_max, uc);
        }
        const uint32_t r_min = __reduce_min_sync(V8_FULL, l_min);
        const uint32_t r_max = __reduce_max_sync(V8_FULL, l_max);
        if (v8_elect_one() && r_max >= r_min) {
            v8_smem_red_min_u32(&F->umin, r_min);
            v8_smem_red_max_u32(&F->umax, r_max);
        }
        __syncthreads();
        if (tid == 0) {
            F->cnt = ns; F->nraw = ns; F->p_ovf = 0; F->uniq_in_smem = 0;
        }
        __syncthreads();
        return;
    }

    // Main Fast Path: e04 sorted cutoff + zero-mul 2-IDP DP4A screen + 2x-ILP exact flush
    const unsigned lt = v8_lanemask_lt();
    const uint32_t bmq0 = F->dp_bmq0;
    const uint32_t bmq1 = F->dp_bmq1;
    const float emin_other6 = F->emin_other6_rd;
    const float dp_A_mul = F->dp_A_mul;
    const float dp_slack_sum = F->dp_slack_sum;
    const int dp_sum_q2 = F->dp_sum_4q2;
    const bool use_dp4a = (F->dp_use != 0) && (F->dp4a_ok != 0) && (T < 1e12f);
    const int n_lo = F->cur_n_lo;
    const int c_hi = F->cur_c_hi;
    const uint32_t f_hi_base = F->forced_hi_base;
    const uint32_t ro_sc_off = v8_smem_off(L::ro_sc());
    uint32_t q0_off = v8_smem_off(L::qlow_base() + wid * L::Q_PER_WARP);
#ifndef __HIP_PLATFORM_AMD__
    asm("" : "+r"(q0_off));
#endif

    int qn0 = 0;

    // Load-balanced task splitting across warps
    const int nw = (Kcur + 31) >> 5;
    constexpr int SPLIT_WAYS = (KSC == 12) ? 4 : 2;
    constexpr int NSP_MAX = (MODE == MODE_U4_V8) ? 12 : 16;
    const int ns_p = (nw > NSP_MAX) ? NSP_MAX : nw;
    const int n_tasks = ns_p * SPLIT_WAYS + (nw - ns_p);

    auto drain_mask = [&](uint32_t h0, uint32_t h1, int kc, uint32_t jb_sh) __attribute__((always_inline)) {
        uint32_t any_h = h0 | h1;
        unsigned m = __ballot_sync(V8_FULL, any_h != 0u);
        if (!m) return;
        uint32_t q_wr_b = q0_off + ((uint32_t)qn0 << 2);
        #pragma unroll 1
        while (m) {
            const bool act = (any_h != 0u);
            const bool use0 = (h0 != 0u);
            const uint32_t cur = use0 ? h0 : h1;
            const uint32_t clr = cur & (cur - 1u);
            const uint32_t lsb = cur & (0u - cur);
            h0 = use0 ? clr : h0;
            h1 = use0 ? h1 : clr;
            any_h = h0 | h1;
            const uint32_t pos = v8_bfind_u32(lsb);
            const uint32_t c_idx = (use0 ? 31u : 63u) - pos;
            uint32_t val;
            if constexpr (KSC == 8) {
                val = jb_sh | (uint32_t)(kc + (int)c_idx);
            } else if constexpr (KSC == 10) {
                const uint32_t ki = (uint32_t)kc + (c_idx >> 2);
                const uint32_t sh = ((c_idx & 3u) << c_hi) | f_hi_base;
                val = jb_sh | (sh << 8) | ki;
            } else {
                const uint32_t ki = (uint32_t)kc + (c_idx >> 4);
                const uint32_t sh = ((c_idx & 15u) << c_hi) | f_hi_base;
                val = jb_sh | (sh << 8) | ki;
            }
            const uint32_t slot_b = q_wr_b + ((uint32_t)__popc(m & lt) << 2);
            if (act) v8_st_smem_u32(slot_b, val);
            const int cm = __popc(m);
            qn0 += cm;
            q_wr_b += (uint32_t)(cm << 2);
            if (qn0 >= 64) {
                V8_SYNCWARP();
                flush_err8_2x_v8<MODE, KSC, KM, NT>(wid * L::Q_PER_WARP, 64);
                V8_SYNCWARP();
                qn0 -= 64;
                if (lane < qn0) {
                    uint32_t* const qb = L::qlow_base() + wid * L::Q_PER_WARP;
                    qb[lane] = qb[64 + lane];
                }
                V8_SYNCWARP();
                q_wr_b = q0_off + ((uint32_t)qn0 << 2);
            }
            m = __ballot_sync(V8_FULL, any_h != 0u);
        }
    };

    const uint32_t step_K0p = K0p8 << c_hi;
    const uint32_t step_K1p = K1p8 << c_hi;

    #pragma unroll 1
    while (true) {
        int task = 0;
        if (v8_elect_one()) task = v8_smem_atomic_add_s32(&F->next, 1);
        task = __shfl_sync(V8_FULL, task, 0);
        if (task >= n_tasks) break;

        int w_loc, part_id, n_parts;
        if (task < ns_p * SPLIT_WAYS) {
            w_loc = task / SPLIT_WAYS;
            part_id = task - w_loc * SPLIT_WAYS;
            n_parts = SPLIT_WAYS;
        } else {
            w_loc = ns_p + (task - ns_p * SPLIT_WAYS);
            part_id = 0;
            n_parts = 1;
        }

        const uint32_t j = (uint32_t)(w_loc * 32 + lane);
        const bool lane_act = ((int)j < Kcur);
        const uint2 gm = lane_act ? bGM[j] : make_uint2(0u, 0x7F800000u);
        const float mj = __uint_as_float(gm.y);
        const float mmin_w = __uint_as_float(__reduce_min_sync(V8_FULL, gm.y));
        if (!(mmin_w < T)) continue;

        int k_lim;
        if (T >= V8_QINF) {
            k_lim = n_lo;
        } else {
            const float dTM_w = __fmul_ru(__fsub_ru(T, mmin_w), 1.00001f);
            const float e04_lim = __fsub_ru(dTM_w, emin_other6);
            const int n_c8 = (n_lo + 31) >> 5;
            const unsigned m8 = __ballot_sync(V8_FULL, (lane < n_c8) && (F->e04_c8[lane] <= e04_lim));
            if (!m8) continue;
            const int c = 31 - __clz(m8);
            k_lim = c * 32 + __popc(__ballot_sync(V8_FULL, (c * 32 + lane < n_lo) && (L::e04s()[c * 32 + lane] <= e04_lim)));
        }
        if (k_lim <= 0) continue;

        constexpr int K_ALIGN = (KSC == 8) ? 4 : 2;
        int k_beg, k_end;
        if (n_parts == 1 || k_lim <= n_parts * K_ALIGN) {
            if (part_id != 0) continue;
            k_beg = 0; k_end = k_lim;
        } else {
            const int st = ((k_lim + n_parts - 1) / n_parts) & ~(K_ALIGN - 1);
            k_beg = part_id * st;
            k_end = (part_id + 1 == n_parts) ? k_lim : min((part_id + 1) * st, k_lim);
            if (k_beg >= k_end) continue;
        }

        const uint32_t jb_sh = j << 12;
        const uint32_t P_base = lane_act ? ((gm.x << L::HI_BITS) | f_hi_base) : 0u;
        const uint32_t hi0 = lane_act ? (P_base * K0p8) : 0u;
        const uint32_t hi1 = (MODE == MODE_Q2 && lane_act) ? (P_base * K1p8) : 0u;
        const int neg_thr = lane_act
            ? v8_dp4a_neg_thr<MODE>(T, mj, use_dp4a, dp_A_mul, dp_slack_sum, dp_sum_q2)
            : ((MODE == MODE_U4_V8) ? 100000 : 600000);

        if constexpr (MODE == MODE_U4_V8 && KSC == 8) {
            auto score4_u4 = [&](uint4 sc, uint32_t& hmask) __attribute__((always_inline)) {
                const int s0 = v8_dp4a_u4(sc.x + hi0, bmq0, bmq1, neg_thr);
                const int s1 = v8_dp4a_u4(sc.y + hi0, bmq0, bmq1, neg_thr);
                const int s2 = v8_dp4a_u4(sc.z + hi0, bmq0, bmq1, neg_thr);
                const int s3 = v8_dp4a_u4(sc.w + hi0, bmq0, bmq1, neg_thr);
                hmask = __funnelshift_l((uint32_t)s0, hmask, 1);
                hmask = __funnelshift_l((uint32_t)s1, hmask, 1);
                hmask = __funnelshift_l((uint32_t)s2, hmask, 1);
                hmask = __funnelshift_l((uint32_t)s3, hmask, 1);
            };
            int kc = k_beg;
            #pragma unroll 1
            for (; kc + 64 <= k_end; kc += 64) {
                uint32_t h0 = 0u, h1 = 0u;
                uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 2);
                uint4 scA = v8_ld_smem_u4(sc_off);
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint4 scB = v8_ld_smem_u4(sc_off + 16u);
                    score4_u4(scA, h0);
                    sc_off += 32u;
                    scA = v8_ld_smem_u4(sc_off);
                    score4_u4(scB, h0);
                }
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint4 scB = v8_ld_smem_u4(sc_off + 16u);
                    score4_u4(scA, h1);
                    sc_off += 32u;
                    if (it < 3) scA = v8_ld_smem_u4(sc_off);
                    score4_u4(scB, h1);
                }
                drain_mask(h0, h1, kc, jb_sh);
            }
            if (kc < k_end) {
                const int left = k_end - kc;
                uint32_t h0 = 0u, h1 = 0u;
                uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 2);
                uint4 scA = v8_ld_smem_u4(sc_off);
                if (left >= 32) {
                    // Unrolled 32-symbol first half (0 loop branches, full uint4 double-buffering!)
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const uint4 scB = v8_ld_smem_u4(sc_off + 16u);
                        score4_u4(scA, h0);
                        sc_off += 32u;
                        scA = v8_ld_smem_u4(sc_off);
                        score4_u4(scB, h0);
                    }
                    const int lb = left - 32;
                    if (lb > 0) {
                        const int nB = (lb + 3) >> 2;
                        #pragma unroll 1
                        for (int i = 0; i < nB; ++i) {
                            sc_off += 16u;
                            const uint4 scN = v8_ld_smem_u4(sc_off);
                            score4_u4(scA, h1);
                            scA = scN;
                        }
                        if (lb < 32) {
                            h1 <<= (32 - 4 * nB);
                            h1 &= ~(0xFFFFFFFFu >> lb);
                        }
                    }
                } else {
                    const int nA = (left + 3) >> 2;
                    #pragma unroll 1
                    for (int i = 0; i < nA; ++i) {
                        sc_off += 16u;
                        const uint4 scN = v8_ld_smem_u4(sc_off);
                        score4_u4(scA, h0);
                        scA = scN;
                    }
                    h0 <<= (32 - 4 * nA);
                    h0 &= ~(0xFFFFFFFFu >> left);
                }
                drain_mask(h0, h1, kc, jb_sh);
            }
        } else if constexpr (MODE == MODE_Q2 && KSC == 10) {
            auto score_ki_4 = [&](uint2 sc, uint32_t& hmask) __attribute__((always_inline)) {
                uint32_t r0 = sc.x + hi0;
                uint32_t r1 = sc.y + hi1;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int s = v8_dp4a_q2(r0, r1, bmq0, bmq1, neg_thr);
                    hmask = __funnelshift_l((uint32_t)s, hmask, 1);
                    r0 += step_K0p;
                    r1 += step_K1p;
                }
            };
            int kc = k_beg;
            #pragma unroll 1
            for (; kc + 16 <= k_end; kc += 16) {
                uint32_t h0 = 0u, h1 = 0u;
                uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 3);
                #pragma unroll 1
                for (int it = 0; it < 4; ++it) {
                    const uint4 scA = v8_ld_smem_u4(sc_off);
                    sc_off += 16u;
                    score_ki_4(make_uint2(scA.x, scA.y), h0);
                    score_ki_4(make_uint2(scA.z, scA.w), h0);
                }
                #pragma unroll 1
                for (int it = 0; it < 4; ++it) {
                    const uint4 scA = v8_ld_smem_u4(sc_off);
                    sc_off += 16u;
                    score_ki_4(make_uint2(scA.x, scA.y), h1);
                    score_ki_4(make_uint2(scA.z, scA.w), h1);
                }
                drain_mask(h0, h1, kc, jb_sh);
            }
            if (kc < k_end) {
                const int left = k_end - kc;
                const int nA = (left >= 8) ? 8 : left;
                const int nB = (left > 8) ? (left - 8) : 0;
                uint32_t h0 = 0u, h1 = 0u;
                uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 3);
                #pragma unroll 1
                for (int i = 0; i < nA; ++i) {
                    score_ki_4(v8_ld_smem_u2(sc_off), h0);
                    sc_off += 8u;
                }
                if (nA < 8) h0 <<= (32 - 4 * nA);
                if (nB > 0) {
                    #pragma unroll 1
                    for (int i = 0; i < nB; ++i) {
                        score_ki_4(v8_ld_smem_u2(sc_off), h1);
                        sc_off += 8u;
                    }
                    if (nB < 8) h1 <<= (32 - 4 * nB);
                }
                drain_mask(h0, h1, kc, jb_sh);
            }
        } else {
            auto score_ki_16 = [&](uint2 sc, uint32_t& hmask) __attribute__((always_inline)) {
                uint32_t r0 = sc.x + hi0;
                uint32_t r1 = sc.y + hi1;
                #pragma unroll 1
                for (int h = 0; h < 16; ++h) {
                    const int s = v8_dp4a_q2(r0, r1, bmq0, bmq1, neg_thr);
                    hmask = __funnelshift_l((uint32_t)s, hmask, 1);
                    r0 += step_K0p;
                    r1 += step_K1p;
                }
            };
            int kc = k_beg;
            #pragma unroll 1
            for (; kc + 4 <= k_end; kc += 4) {
                uint32_t h0 = 0u, h1 = 0u;
                const uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 3);
                {
                    const uint4 sc01 = v8_ld_smem_u4(sc_off);
                    score_ki_16(make_uint2(sc01.x, sc01.y), h0);
                    score_ki_16(make_uint2(sc01.z, sc01.w), h0);
                }
                {
                    const uint4 sc23 = v8_ld_smem_u4(sc_off + 16u);
                    score_ki_16(make_uint2(sc23.x, sc23.y), h1);
                    score_ki_16(make_uint2(sc23.z, sc23.w), h1);
                }
                drain_mask(h0, h1, kc, jb_sh);
            }
            if (kc < k_end) {
                const int left = k_end - kc;
                uint32_t h0 = 0u, h1 = 0u;
                uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 3);
                if (left == 1) {
                    score_ki_16(v8_ld_smem_u2(sc_off), h0);
                    h0 <<= 16;
                } else if (left == 2) {
                    const uint4 sc01 = v8_ld_smem_u4(sc_off);
                    score_ki_16(make_uint2(sc01.x, sc01.y), h0);
                    score_ki_16(make_uint2(sc01.z, sc01.w), h0);
                } else {
                    const uint4 sc01 = v8_ld_smem_u4(sc_off);
                    score_ki_16(make_uint2(sc01.x, sc01.y), h0);
                    score_ki_16(make_uint2(sc01.z, sc01.w), h0);
                    score_ki_16(v8_ld_smem_u2(sc_off + 16u), h1);
                    h1 <<= 16;
                }
                drain_mask(h0, h1, kc, jb_sh);
            }
        }
    }

    if (qn0 > 0) {
        V8_SYNCWARP();
        flush_err8_2x_v8<MODE, KSC, KM, NT>(wid * L::Q_PER_WARP, qn0);
    }
    __syncthreads();

    if (wid == 0) {
        const int c = (lane < L::NP) ? F->p_cnt[lane] : 0;
        const int ovf = __any_sync(V8_FULL, c > L::P_CAP) ? 1 : 0;
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up_sync(V8_FULL, inc, off);
            if (lane >= off) inc += y;
        }
        if (lane < L::NP) F->p_pref[lane] = (uint16_t)(inc - c);
        if (lane == L::NP - 1) F->p_pref[L::NP] = (uint16_t)inc;
        const int tot = __shfl_sync(V8_FULL, inc, L::NP - 1);
        if (lane == 0) {
            F->nraw = tot;
            F->p_ovf = ovf;
        }
    }
    __syncthreads();
}

// ============================================================================
// Pure-SMEM Deduplication (NT=128, M_MAX=640 >= P_CAP=512 -> 2 batches!)
// ============================================================================

// Out-of-line exact dedup fallback when any single partition has M_MAX < c <= P_CAP (e.g. heavy collision steps).
// Zero extra SMEM, zero register impact on dedup_smem_v8, 100% bit-identical smallest-s tie-breaking!
template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void dedup_large_step_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    constexpr int NP = L::NP;
    constexpr int HT_N = L::HT_N;
    constexpr int P_SHIFT = L::P_SHIFT;
    constexpr int TOP_SH = L::LG - KSC;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31;
    const unsigned lt = v8_lanemask_lt();
    const uint2* const bGM = L::bGM();
    const uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const buf_uniq = F->buf_uniq_ptr;
    uint32_t* const ht_u = L::ht_u();
    uint32_t* const ht_uc = L::ht_uc();
    uint32_t* const ht_tie = F->ht_tie_ptr;
    const uint16_t* const p_pref = F->p_pref;
    const uint4 ones4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

    uint32_t l_min = 0x7F800000u, l_max = 0u;

    for (int pp = 0; pp < NP; ++pp) {
        const int c = (int)p_pref[pp + 1] - (int)p_pref[pp];
        if (c <= 0) continue;
        uint4* const u4 = reinterpret_cast<uint4*>(ht_u);
        uint4* const c4 = reinterpret_cast<uint4*>(ht_uc);
        uint4* const t4 = reinterpret_cast<uint4*>(ht_tie);
        for (int i = tid; i < HT_N / 4; i += NT) { u4[i] = ones4; c4[i] = ones4; t4[i] = ones4; }
        __syncthreads();

        const uint2* const p_base = buf_raw + ((size_t)pp << P_SHIFT);
        int ht_full = 0;
        for (int i = tid; i < c; i += NT) {
            const uint2 cl = p_base[i];
            const uint32_t g = ((bGM[cl.y >> 12].x << KSC) | (cl.y & 0xFFFu)) & L::MASK_G;
            uint32_t slot = __umulhi(g * 0x85EBCA6Bu, (uint32_t)HT_N);
            int probes = 0;
            #pragma unroll 1
            while (probes < HT_N) {
                const uint32_t prev = v8_smem_atomic_cas_u32(&ht_u[slot], 0xFFFFFFFFu, g);
                if (prev == 0xFFFFFFFFu || prev == g) break;
                if (++slot == (uint32_t)HT_N) slot = 0u;
                ++probes;
            }
            if (probes >= HT_N) ht_full = 1;
            else v8_smem_red_min_u32(&ht_uc[slot], cl.x);
        }
        if (__any_sync(V8_FULL, ht_full)) { if (v8_elect_one()) F->tile_ok = 0; }
        __syncthreads();
        if (!F->tile_ok) return;

        // Pass 2: exact smallest-s tie-breaking into ht_tie[slot] (ht_u untouched!)
        for (int i = tid; i < c; i += NT) {
            const uint2 cl = p_base[i];
            const uint32_t jb = cl.y >> 12;
            const uint32_t g = ((bGM[jb].x << KSC) | (cl.y & 0xFFFu)) & L::MASK_G;
            uint32_t slot = __umulhi(g * 0x85EBCA6Bu, (uint32_t)HT_N);
            #pragma unroll 1
            while (ht_u[slot] != g) {
                if (++slot == (uint32_t)HT_N) slot = 0u;
            }
            if (cl.x == ht_uc[slot]) {
                const uint32_t s_top = bGM[jb].x >> TOP_SH;
                const uint32_t tk = (s_top << 12) | jb;
                atomicMin(&ht_tie[slot], tk);
            }
        }
        __syncthreads();

        // Pass 3: emit each occupied slot once (sym == g & MASK_SYM!)
        for (int s = tid; s < HT_N; s += NT) {
            const uint32_t gv = ht_u[s];
            const bool occ = (gv != 0xFFFFFFFFu);
            const unsigned bb = __ballot_sync(V8_FULL, occ);
            if (bb) {
                int base = 0;
                if (v8_elect_one()) base = v8_smem_atomic_add_s32(&F->cnt, __popc(bb));
                base = __shfl_sync(V8_FULL, base, 0);
                if (occ) {
                    const int out_i = base + __popc(bb & lt);
                    const uint32_t uc = ht_uc[s];
                    const uint32_t jb = ht_tie[s] & 0xFFFu;
                    if (out_i < L::BUF_UNIQ) {
                        buf_uniq[out_i] = make_uint2(uc, (jb << 12) | (gv & L::MASK_SYM));
                        l_min = min(l_min, uc);
                        l_max = max(l_max, uc);
                    }
                }
            }
        }
        __syncthreads();
    }

    const uint32_t r_min = __reduce_min_sync(V8_FULL, l_min);
    const uint32_t r_max = __reduce_max_sync(V8_FULL, l_max);
    if (v8_elect_one() && r_max >= r_min) {
        v8_smem_red_min_u32(&F->umin, r_min);
        v8_smem_red_max_u32(&F->umax, r_max);
    }
    __syncthreads();
}

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void dedup_smem_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    constexpr int NP = L::NP;
    constexpr int HT_N = L::HT_N;
    constexpr int R_DEDUP = L::R_DEDUP; // 5
    constexpr int M_MAX = L::M_MAX;     // 640
    constexpr int P_SHIFT = L::P_SHIFT;
    constexpr int TOP_SH = L::LG - KSC;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31;
    const unsigned lt = v8_lanemask_lt();
    const uint2* const bGM = L::bGM();
    const uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const buf_uniq = F->buf_uniq_ptr;
    uint32_t* const ht_u = L::ht_u();
    uint32_t* const ht_uc = L::ht_uc();
    const uint16_t* const p_pref = F->p_pref;
    const uint4 ones4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

    if (tid == 0) {
        F->cnt = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
        F->has_tie = 0;
        F->uniq_in_smem = 0;
    }

    const int my_pref_end = (lane < NP) ? (int)p_pref[lane + 1] : 0x3FFFFFFF;
    const bool any_large = __any_sync(V8_FULL, (lane < NP) && (((int)p_pref[lane + 1] - (int)p_pref[lane]) > M_MAX));
    if (any_large) {
        __syncthreads();
        dedup_large_step_v8<MODE, KSC, KM, NT>();
        return;
    }

    auto pick_batch = [&](int p_start, int& p_end, int& batch_n) __attribute__((always_inline)) {
        const int base_off = (int)p_pref[p_start];
        const int lim = base_off + M_MAX;
        const unsigned ok = __ballot_sync(V8_FULL, (lane >= p_start) && (lane < NP) && (my_pref_end <= lim));
        if (!ok) { p_end = NP; batch_n = 0; return NP; }
        p_end = 32 - __clz(ok);
        batch_n = (int)p_pref[p_end] - base_off;
        return p_start;
    };

    auto clear_ht = [&]() __attribute__((always_inline)) {
        uint4* const u4 = reinterpret_cast<uint4*>(ht_u);
        uint4* const c4 = reinterpret_cast<uint4*>(ht_uc);
        for (int i = tid; i < HT_N / 4; i += NT) {
            u4[i] = ones4;
            c4[i] = ones4;
        }
    };

    auto insert_u = [&](uint32_t uc, uint32_t g) __attribute__((always_inline)) -> uint32_t {
        uint32_t slot = __umulhi(g * 0x85EBCA6Bu, (uint32_t)HT_N);
        #pragma unroll 1
        while (true) {
            const uint32_t prev = v8_smem_atomic_cas_u32(&ht_u[slot], 0xFFFFFFFFu, g);
            if (prev == 0xFFFFFFFFu || prev == g) break;
            if (++slot == (uint32_t)HT_N) slot = 0u;
        }
        v8_smem_red_min_u32(&ht_uc[slot], uc);
        return slot;
    };

    int p_end = 0, batch_n = 0;
    int p_cur = pick_batch(0, p_end, batch_n);
    if (p_cur >= NP || batch_n == 0) { __syncthreads(); return; }

    uint32_t l_min = 0x7F800000u, l_max = 0u;

    #pragma unroll 1
    while (true) {
        clear_ht();
        const int base_off = (int)p_pref[p_cur];
        uint2 cl[R_DEDUP];
        uint32_t gs[R_DEDUP];
        uint32_t sl[R_DEDUP];
        uint32_t vmask = 0u;

        // Preload batch items (branchless 4-step partition lookup)
        #pragma unroll
        for (int r = 0; r < R_DEDUP; ++r) {
            const int idx = tid + r * NT;
            if (idx < batch_n) {
                const int g_off = base_off + idx;
                int pp = p_cur;
                if (pp + 8 < p_end && g_off >= (int)p_pref[pp + 8]) pp += 8;
                if (pp + 4 < p_end && g_off >= (int)p_pref[pp + 4]) pp += 4;
                if (pp + 2 < p_end && g_off >= (int)p_pref[pp + 2]) pp += 2;
                if (pp + 1 < p_end && g_off >= (int)p_pref[pp + 1]) pp += 1;
                cl[r] = buf_raw[((size_t)pp << P_SHIFT) + (size_t)(g_off - (int)p_pref[pp])];
                gs[r] = ((bGM[cl[r].y >> 12].x << KSC) | (cl[r].y & 0xFFFu)) & L::MASK_G;
                vmask |= (1u << r);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < R_DEDUP; ++r) {
            if ((vmask >> r) & 1u) sl[r] = insert_u(cl[r].x, gs[r]);
        }
        __syncthreads();

        uint32_t emask = 0u;
        int local_tie = 0;
        #pragma unroll
        for (int r = 0; r < R_DEDUP; ++r) {
            if ((vmask >> r) & 1u) {
                if (cl[r].x == ht_uc[sl[r]]) {
                    const uint32_t prev = v8_smem_atomic_cas_u32(&ht_u[sl[r]], gs[r], 0x80000000u);
                    if (prev == gs[r]) emask |= (1u << r);
                    else local_tie = 1;
                }
            }
        }
        if (__any_sync(V8_FULL, local_tie)) { if (v8_elect_one()) v8_smem_red_or_u32(&F->has_tie, 1u); }

        const int my_em = __popc(emask);
        const int w_tot = __reduce_add_sync(V8_FULL, my_em);
        if (w_tot > 0) {
            int base = 0;
            if (v8_elect_one()) base = v8_smem_atomic_add_s32(&F->cnt, w_tot);
            base = __shfl_sync(V8_FULL, base, 0);
            int pfx = my_em;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int y = __shfl_up_sync(V8_FULL, pfx, off);
                if (lane >= off) pfx += y;
            }
            int out_i = base + (pfx - my_em);
            #pragma unroll
            for (int r = 0; r < R_DEDUP; ++r) {
                if ((emask >> r) & 1u) {
                    if (out_i < L::BUF_UNIQ) {
                        buf_uniq[out_i] = cl[r];
                        l_min = min(l_min, cl[r].x);
                        l_max = max(l_max, cl[r].x);
                    }
                    v8_smem_red_or_u32(&ht_u[sl[r]], (uint32_t)out_i);
                    ++out_i;
                }
            }
        }
        __syncthreads();

        if (F->has_tie) {
            uint32_t* const ht_tie = F->ht_tie_ptr;
            uint4* const t4 = reinterpret_cast<uint4*>(ht_tie);
            for (int i = tid; i < HT_N / 4; i += NT) t4[i] = ones4;
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < R_DEDUP; ++r) {
                if (((vmask >> r) & 1u) && (cl[r].x == ht_uc[sl[r]])) {
                    const uint32_t jb = cl[r].y >> 12;
                    const uint32_t s_top = bGM[jb].x >> TOP_SH;
                    const uint32_t tk = (s_top << 12) | jb;
                    atomicMin(&ht_tie[sl[r]], tk);
                }
            }
            __syncthreads();
            for (int s = tid; s < HT_N; s += NT) {
                const uint32_t tk = ht_tie[s];
                if (tk != 0xFFFFFFFFu) {
                    const int out_i = (int)(ht_u[s] & 0x7FFFFFFFu);
                    if (out_i < L::BUF_UNIQ) {
                        const uint32_t old_tag = buf_uniq[out_i].y;
                        buf_uniq[out_i].y = ((tk & 0xFFFu) << 12) | (old_tag & 0xFFFu);
                    }
                }
            }
            if (tid == 0) F->has_tie = 0;
            __syncthreads();
        }

        if (p_end >= NP) break;
        int nxt_end = 0, nxt_n = 0;
        const int nxt_cur = pick_batch(p_end, nxt_end, nxt_n);
        if (nxt_cur >= NP || nxt_n == 0) break;
        p_cur = nxt_cur; p_end = nxt_end; batch_n = nxt_n;
    }

    const uint32_t r_min = __reduce_min_sync(V8_FULL, l_min);
    const uint32_t r_max = __reduce_max_sync(V8_FULL, l_max);
    if (v8_elect_one() && r_max >= r_min) {
        v8_smem_red_min_u32(&F->umin, r_min);
        v8_smem_red_max_u32(&F->umax, r_max);
    }
    __syncthreads();
}

// ============================================================================
// 512-bin Histogram Scan & Streaming select_beam (NT=128 or NT=256)
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __forceinline__ void v8_parallel_scan_hist512_4w(int need, bool save_sel_off) {
    using L = LayV8<MODE, KSC, KM, NT>;
    constexpr int Q_SCAN = V8_NBIN_SEL / NT;
    constexpr int NW = L::NW;
    FixedV8<MODE>* const F = L::F();
    int* const h = L::hist();
    int* const ws = L::wsum();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;

    int hv[Q_SCAN], inc[Q_SCAN];
    #pragma unroll
    for (int q = 0; q < Q_SCAN; ++q) {
        hv[q] = h[q * NT + tid];
        int v = hv[q];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(V8_FULL, v, off);
            if (lane >= off) v += y;
        }
        inc[q] = v;
        if (lane == 31) ws[q * NW + wid] = v;
    }
    __syncthreads();

    if (wid == 0) {
        const int wv = (lane < 16) ? ws[lane] : 0;
        int winc = wv;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up_sync(V8_FULL, winc, off);
            if (lane >= off) winc += y;
        }
        if (save_sel_off && lane < 16) ws[lane] = winc - wv;
        const unsigned hb = __ballot_sync(V8_FULL, (lane < 16) && (winc >= need));
        const int target_w = hb ? (__ffs(hb) - 1) : 15;
        const int prev_w = (target_w > 0) ? __shfl_sync(V8_FULL, winc, target_w - 1) : 0;
        const int thv = h[target_w * 32 + lane];
        int linc = thv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(V8_FULL, linc, off);
            if (lane >= off) linc += y;
        }
        const unsigned lb = __ballot_sync(V8_FULL, prev_w + linc >= need);
        const int lhit = lb ? (__ffs(lb) - 1) : 31;
        const int prev_l = __shfl_sync(V8_FULL, linc - thv, lhit);
        const int meb = __shfl_sync(V8_FULL, thv, lhit);
        if (lane == 0) {
            F->eb = target_w * 32 + lhit;
            F->prev_acc = prev_w + prev_l;
            F->m_eb = meb;
            F->ecur = 0;
        }
    }
    __syncthreads();
    if (save_sel_off) {
        #pragma unroll
        for (int q = 0; q < Q_SCAN; ++q) {
            L::sel_off()[q * NT + tid] = ws[q * NW + wid] + (inc[q] - hv[q]);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void v8_scan_hist256_w0(
    const int* __restrict__ h, int need, int lane, int& out_eb, int& out_prev, int& out_meb) {
    fitq2_scan_hist_w0<256>(h, need, lane, out_eb, out_prev, out_meb);
}

// ============================================================================
// Exact Top-4096 Trim from Flat buf_uniq[0..N_in-1] -> 16 Partitions -> SMEM Dedup
// Used by BOTH exact_small_step_v8 (fq1p5 t=30) AND run_pass_v8 whenever
// !p_ovf && 4096 < nraw <= 8192 (0 retries & 0 fallbacks, 100.000% bit-identical!)
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void trim_top4096_flat_and_dedup_v8(int N_in) {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const uint2* const bGM = L::bGM();
    uint2* const buf_raw = F->buf_raw_ptr;
    const uint2* const flat_in = F->buf_uniq_ptr;

    uint32_t edge_lo = F->umin;
    const uint32_t umax0 = F->umax;
    int need = V8_MAX_CAND;
    int m_eb = N_in;
    int sh = 0;
    unsigned long long cut = ~0ull;

    if (umax0 > edge_lo) {
        sh = v8_hist_shift_512(umax0 - edge_lo + 1u);
        while (true) {
            for (int i = tid; i < V8_NBIN_SEL; i += NT) L::hist()[i] = 0;
            __syncthreads();
            for (int i = tid; i < N_in; i += NT) {
                const uint32_t uc = flat_in[i].x;
                if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)V8_NBIN_SEL) {
                    v8_smem_red_add_s32(&L::hist()[(int)((uc - edge_lo) >> sh)], 1);
                }
            }
            __syncthreads();
            v8_parallel_scan_hist512_4w<MODE, KSC, KM, NT>(need, false);
            const uint32_t eb = (uint32_t)F->eb;
            m_eb = F->m_eb;
            need -= F->prev_acc;
            edge_lo += eb << sh;
            if (m_eb == need || m_eb <= 64 || sh == 0) break;
            sh = (sh > 9) ? (sh - 9) : 0;
        }
    } else {
        if (tid == 0) F->ecur = 0;
        __syncthreads();
    }

    auto get_s = [&](uint32_t tag) __attribute__((always_inline)) -> uint32_t {
        return (bGM[tag >> 12].x << KSC) | (tag & 0xFFFu);
    };

    if (m_eb > need) {
        unsigned long long* const edge = L::edge_buf();
        if (m_eb <= 64) {
            for (int i = tid; i < N_in; i += NT) {
                const uint32_t uc = flat_in[i].x;
                if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
                    const uint32_t sv = get_s(flat_in[i].y);
                    edge[v8_smem_atomic_add_s32(&F->ecur, 1)] =
                        ((unsigned long long)uc << 32) | (unsigned long long)sv;
                }
            }
            __syncthreads();
            if (wid == 0) {
                unsigned long long v;
                if (m_eb <= 32) {
                    unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
                    v8_warp_bitonic_sort32<unsigned long long>(ka, lane);
                    v = __shfl_sync(V8_FULL, ka, need - 1);
                } else {
                    unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
                    unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
                    v8_warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
                    const int ri = need - 1;
                    v = (ri < 32) ? __shfl_sync(V8_FULL, ka, ri) : __shfl_sync(V8_FULL, kb, ri - 32);
                }
                if (lane == 0) { F->cut = v; F->ecur = 0; }
            }
            __syncthreads();
            cut = F->cut;
        } else {
            uint32_t s_lo = 0u;
            int s_sh = 24;
            while (true) {
                for (int i = tid; i < 256; i += NT) L::hist()[i] = 0;
                __syncthreads();
                for (int i = tid; i < N_in; i += NT) {
                    if (flat_in[i].x == edge_lo) {
                        const uint32_t sv = get_s(flat_in[i].y);
                        if (sv >= s_lo && ((sv - s_lo) >> s_sh) < 256u) {
                            v8_smem_red_add_s32(&L::hist()[(int)((sv - s_lo) >> s_sh)], 1);
                        }
                    }
                }
                __syncthreads();
                if (wid == 0) {
                    int ebl, prev, meb;
                    v8_scan_hist256_w0(L::hist(), need, lane, ebl, prev, meb);
                    if (lane == 0) { F->eb = ebl; F->prev_acc = prev; F->m_eb = meb; F->ecur = 0; }
                }
                __syncthreads();
                const uint32_t eb = (uint32_t)F->eb;
                m_eb = F->m_eb; need -= F->prev_acc; s_lo += eb << s_sh;
                if (m_eb == need || m_eb <= 64 || s_sh == 0) break;
                s_sh = (s_sh > 8) ? (s_sh - 8) : 0;
            }
            if (m_eb == need) {
                cut = ((unsigned long long)edge_lo << 32) | (unsigned long long)(s_lo + ((s_sh == 0) ? 0u : ((1u << s_sh) - 1u)));
                if (tid == 0) F->ecur = 0;
                __syncthreads();
            } else {
                for (int i = tid; i < N_in; i += NT) {
                    if (flat_in[i].x == edge_lo) {
                        const uint32_t sv = get_s(flat_in[i].y);
                        if (sv >= s_lo && ((sv - s_lo) >> s_sh) == 0u) {
                            edge[v8_smem_atomic_add_s32(&F->ecur, 1)] =
                                ((unsigned long long)edge_lo << 32) | (unsigned long long)sv;
                        }
                    }
                }
                __syncthreads();
                if (wid == 0) {
                    unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
                    unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
                    v8_warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
                    const int ri = need - 1;
                    const unsigned long long v = (ri < 32) ? __shfl_sync(V8_FULL, ka, ri) : __shfl_sync(V8_FULL, kb, ri - 32);
                    if (lane == 0) { F->cut = v; F->ecur = 0; }
                }
                __syncthreads();
                cut = F->cut;
            }
        }
    } else {
        if (tid == 0) F->ecur = 0;
        __syncthreads();
    }

    // Scatter exact 4096 survivors from flat_in directly into 16 partitions of buf_raw!
    if (tid < 16) F->p_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < N_in; i += NT) {
        const uint2 cl = flat_in[i];
        bool sel = false;
        uint32_t sv = 0u;
        if (cl.x < edge_lo) {
            sel = true;
            sv = get_s(cl.y);
        } else if (((cl.x - edge_lo) >> sh) == 0u) {
            sv = get_s(cl.y);
            sel = ((((unsigned long long)cl.x << 32) | (unsigned long long)sv) <= cut);
        }
        if (sel) {
            const uint32_t ng = sv & L::MASK_G;
            const uint32_t part = (ng * 0x9E3779B1u) >> 28;
            const int idx = v8_smem_atomic_add_s32(&F->p_cnt[part], 1);
            if (idx < L::P_CAP) buf_raw[((size_t)part << L::P_SHIFT) + (size_t)idx] = cl;
        }
    }
    __syncthreads();
    if (wid == 0) {
        const int c = (lane < L::NP) ? F->p_cnt[lane] : 0;
        const int ovf = __any_sync(V8_FULL, c > L::P_CAP) ? 1 : 0;
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up_sync(V8_FULL, inc, off);
            if (lane >= off) inc += y;
        }
        if (lane < L::NP) F->p_pref[lane] = (uint16_t)(inc - c);
        if (lane == L::NP - 1) F->p_pref[L::NP] = (uint16_t)inc;
        const int tot = __shfl_sync(V8_FULL, inc, L::NP - 1);
        if (lane == 0) { F->nraw = tot; F->p_ovf = ovf; }
    }
    __syncthreads();
    if (F->p_ovf || F->nraw != V8_MAX_CAND) {
        if (tid == 0) F->tile_ok = 0;
        __syncthreads();
        return;
    }

    dedup_smem_v8<MODE, KSC, KM, NT>();
}

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void trim_top4096_part_and_dedup_v8(int N_in) {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x;
    if (tid == 0) {
        F->umin = 0x7F800000u;
        F->umax = 0u;
    }
    __syncthreads();
    const uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const buf_uniq = F->buf_uniq_ptr;
    const uint16_t* const p_pref = F->p_pref;
    uint32_t l_min = 0x7F800000u, l_max = 0u;
    for (int i = tid; i < N_in; i += NT) {
        int pp = 0;
        if (i >= (int)p_pref[8]) pp += 8;
        if (i >= (int)p_pref[pp + 4]) pp += 4;
        if (i >= (int)p_pref[pp + 2]) pp += 2;
        if (i >= (int)p_pref[pp + 1]) pp += 1;
        const uint2 cl = buf_raw[((size_t)pp << L::P_SHIFT) + (size_t)(i - (int)p_pref[pp])];
        buf_uniq[i] = cl;
        l_min = min(l_min, cl.x);
        l_max = max(l_max, cl.x);
    }
    const uint32_t r_min = __reduce_min_sync(V8_FULL, l_min);
    const uint32_t r_max = __reduce_max_sync(V8_FULL, l_max);
    if (v8_elect_one() && r_max >= r_min) {
        v8_smem_red_min_u32(&F->umin, r_min);
        v8_smem_red_max_u32(&F->umax, r_max);
    }
    __syncthreads();
    trim_top4096_flat_and_dedup_v8<MODE, KSC, KM, NT>(N_in);
}

// ============================================================================
// Exact Bounded Small Step (Pass 2 constrained steps with Kcur*ns <= 8192, e.g. fq1p5 t=30!)
// 100.000% bit-identical to fitq2_viterbi.cu's top-4096 raw -> dedup -> top-K!
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void exact_small_step_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int Kcur = F->Kcur;
    const int ns = F->cur_ns;
    const int ns_bits = KSC - F->cur_c_bits;
    const int c_bits = F->cur_c_bits;
    const uint32_t fl = F->forced_low;
    const uint32_t K0p = F->cur_K0p, K1p = F->cur_K1p;
    const int N_trans = Kcur * ns;
    const uint2* const bGM = L::bGM();
    uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const buf_uniq = F->buf_uniq_ptr;

    // Case 1: N_trans <= 4096 -> all transitions survive directly into 16 partitions!
    if (N_trans <= V8_MAX_CAND) {
        for (int i = tid; i < N_trans; i += NT) {
            const int j = i >> ns_bits;
            const uint32_t si = (uint32_t)(i & (ns - 1));
            const uint32_t sym = (si << c_bits) | fl;
            const uint2 gm = bGM[j];
            const uint32_t s = (gm.x << KSC) | sym;
            uint32_t cw0, cw1;
            if constexpr (MODE == MODE_U4_V8) {
                const uint32_t A = s * K0p;
                cw0 = A & 0x0F0F0F0Fu; cw1 = (A >> 4) & 0x0F0F0F0Fu;
            } else {
                const uint32_t A = s * K0p, B = s * K1p;
                cw0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
                cw1 = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
            }
            float se = F->tab_err[0][cw0 & 0xFFu];
            se = __fadd_rn(se, F->tab_err[1][(cw0 >> 8) & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[2][(cw0 >> 16) & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[3][cw0 >> 24]);
            se = __fadd_rn(se, F->tab_err[4][cw1 & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[5][(cw1 >> 8) & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[6][(cw1 >> 16) & 0xFFu]);
            se = __fadd_rn(se, F->tab_err[7][cw1 >> 24]);
            const float cost = __fadd_rn(__uint_as_float(gm.y), se);
            const uint32_t ng = s & L::MASK_G;
            const uint32_t part = (ng * 0x9E3779B1u) >> 28;
            const int idx = v8_smem_atomic_add_s32(&F->p_cnt[part], 1);
            if (idx < L::P_CAP) {
                buf_raw[((size_t)part << L::P_SHIFT) + (size_t)idx] =
                    make_uint2(__float_as_uint(cost), ((uint32_t)j << 12) | sym);
            }
        }
        __syncthreads();
        if (wid == 0) {
            const int c = (lane < L::NP) ? F->p_cnt[lane] : 0;
            const int ovf = __any_sync(V8_FULL, c > L::P_CAP) ? 1 : 0;
            int inc = c;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int y = __shfl_up_sync(V8_FULL, inc, off);
                if (lane >= off) inc += y;
            }
            if (lane < L::NP) F->p_pref[lane] = (uint16_t)(inc - c);
            if (lane == L::NP - 1) F->p_pref[L::NP] = (uint16_t)inc;
            const int tot = __shfl_sync(V8_FULL, inc, L::NP - 1);
            if (lane == 0) { F->nraw = tot; F->p_ovf = ovf; }
        }
        __syncthreads();
        if (F->p_ovf) { if (tid == 0) F->tile_ok = 0; __syncthreads(); return; }
        dedup_smem_v8<MODE, KSC, KM, NT>();
        return;
    }

    // Case 2: 4096 < N_trans <= BUF_RAW -> evaluate flat into buf_uniq[0..N_trans-1], then exact top-4096 trim + dedup!
    if (tid == 0) {
        F->umin = 0x7F800000u;
        F->umax = 0u;
    }
    __syncthreads();
    uint32_t l_min = 0x7F800000u, l_max = 0u;
    for (int i = tid; i < N_trans; i += NT) {
        const int j = i >> ns_bits;
        const uint32_t si = (uint32_t)(i & (ns - 1));
        const uint32_t sym = (si << c_bits) | fl;
        const uint2 gm = bGM[j];
        const uint32_t s = (gm.x << KSC) | sym;
        uint32_t cw0, cw1;
        if constexpr (MODE == MODE_U4_V8) {
            const uint32_t A = s * K0p;
            cw0 = A & 0x0F0F0F0Fu; cw1 = (A >> 4) & 0x0F0F0F0Fu;
        } else {
            const uint32_t A = s * K0p, B = s * K1p;
            cw0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            cw1 = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        }
        float se = F->tab_err[0][cw0 & 0xFFu];
        se = __fadd_rn(se, F->tab_err[1][(cw0 >> 8) & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[2][(cw0 >> 16) & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[3][cw0 >> 24]);
        se = __fadd_rn(se, F->tab_err[4][cw1 & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[5][(cw1 >> 8) & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[6][(cw1 >> 16) & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[7][cw1 >> 24]);
        const float cost = __fadd_rn(__uint_as_float(gm.y), se);
        const uint32_t uc = __float_as_uint(cost);
        buf_uniq[i] = make_uint2(uc, ((uint32_t)j << 12) | sym);
        l_min = min(l_min, uc);
        l_max = max(l_max, uc);
    }
    const uint32_t r_min = __reduce_min_sync(V8_FULL, l_min);
    const uint32_t r_max = __reduce_max_sync(V8_FULL, l_max);
    if (v8_elect_one() && r_max >= r_min) {
        v8_smem_red_min_u32(&F->umin, r_min);
        v8_smem_red_max_u32(&F->umax, r_max);
    }
    __syncthreads();
    trim_top4096_flat_and_dedup_v8<MODE, KSC, KM, NT>(N_trans);
}

// ============================================================================
// Streaming 512-bin select_beam (NT=128, zero register pressure!)
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void select_beam_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int cnt = F->cnt, K = F->cfg_K;
    const bool all = (cnt <= K);
    const uint2* const buf_uniq = F->buf_uniq_ptr;
    uint2* const bGM = L::bGM();

    auto ld_uniq = [&](int i) __attribute__((always_inline)) -> uint2 { return buf_uniq[i]; };
    auto ld_uniq_x = [&](int i) __attribute__((always_inline)) -> uint32_t { return buf_uniq[i].x; };
    auto ld_uniq_y = [&](int i) __attribute__((always_inline)) -> uint32_t { return buf_uniq[i].y; };

    auto get_g = [&](uint32_t tag) __attribute__((always_inline)) -> uint32_t {
        return ((bGM[tag >> 12].x << KSC) | (tag & 0xFFFu)) & L::MASK_G;
    };

    const uint32_t umin0 = F->umin;
    const uint32_t umax0 = F->umax;
    uint32_t edge_lo = 0u;
    int sh = 0, sh0 = 0;
    unsigned long long cut = ~0ull;
    bool need_max_reduce = false;
    const bool sel_sorted = (!all && umax0 > umin0);

    if (!all) {
        edge_lo = umin0;
        int need = K, m_eb = cnt;

        if (umax0 > umin0) {
            sh0 = v8_hist_shift_512(umax0 - umin0 + 1u);
            sh = sh0;
            bool first_round = true;
            while (true) {
                for (int i = tid; i < V8_NBIN_SEL; i += NT) L::hist()[i] = 0;
                __syncthreads();
                for (int i = tid; i < cnt; i += NT) {
                    const uint32_t uc = ld_uniq_x(i);
                    if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)V8_NBIN_SEL) {
                        v8_smem_red_add_s32(&L::hist()[(int)((uc - edge_lo) >> sh)], 1);
                    }
                }
                __syncthreads();
                v8_parallel_scan_hist512_4w<MODE, KSC, KM, NT>(need, first_round && sel_sorted);
                first_round = false;
                const uint32_t eb = (uint32_t)F->eb;
                m_eb = F->m_eb;
                need -= F->prev_acc;
                edge_lo += eb << sh;
                if (m_eb == need || m_eb <= 64 || sh == 0) break;
                sh = (sh > 9) ? (sh - 9) : 0;
            }
        } else {
            sh = 0;
            if (tid == 0) F->ecur = 0;
            __syncthreads();
        }

        if (m_eb > need) {
            unsigned long long* const edge = L::edge_buf();
            if (m_eb <= 64) {
                for (int i = tid; i < cnt; i += NT) {
                    const uint32_t uc = ld_uniq_x(i);
                    if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
                        edge[v8_smem_atomic_add_s32(&F->ecur, 1)] =
                            ((unsigned long long)uc << 32) | (unsigned long long)get_g(ld_uniq_y(i));
                    }
                }
                __syncthreads();
                if (wid == 0) {
                    unsigned long long v;
                    if (m_eb <= 32) {
                        unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
                        v8_warp_bitonic_sort32<unsigned long long>(ka, lane);
                        v = __shfl_sync(V8_FULL, ka, need - 1);
                    } else {
                        unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
                        unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
                        v8_warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
                        const int ri = need - 1;
                        v = (ri < 32) ? __shfl_sync(V8_FULL, ka, ri) : __shfl_sync(V8_FULL, kb, ri - 32);
                    }
                    if (lane == 0) { F->cut = v; F->ecur = 0; F->umax_sel = (uint32_t)(v >> 32); }
                }
                __syncthreads();
                cut = F->cut;
            } else {
                uint32_t u_lo = 0u;
                int u_sh = 16;
                while (true) {
                    for (int i = tid; i < 256; i += NT) L::hist()[i] = 0;
                    __syncthreads();
                    for (int i = tid; i < cnt; i += NT) {
                        if (ld_uniq_x(i) == edge_lo) {
                            const uint32_t gv = get_g(ld_uniq_y(i));
                            if (gv >= u_lo && ((gv - u_lo) >> u_sh) < 256u) {
                                v8_smem_red_add_s32(&L::hist()[(int)((gv - u_lo) >> u_sh)], 1);
                            }
                        }
                    }
                    __syncthreads();
                    if (wid == 0) {
                        int ebl, prev, meb;
                        v8_scan_hist256_w0(L::hist(), need, lane, ebl, prev, meb);
                        if (lane == 0) { F->eb = ebl; F->prev_acc = prev; F->m_eb = meb; F->ecur = 0; }
                    }
                    __syncthreads();
                    const uint32_t eb = (uint32_t)F->eb;
                    m_eb = F->m_eb;
                    need -= F->prev_acc;
                    u_lo += eb << u_sh;
                    if (m_eb == need || m_eb <= 64 || u_sh == 0) break;
                    u_sh = (u_sh > 8) ? (u_sh - 8) : 0;
                }
                if (m_eb == need) {
                    cut = ((unsigned long long)edge_lo << 32) | (unsigned long long)(u_lo + ((1u << u_sh) - 1u));
                    if (tid == 0) { F->ecur = 0; F->umax_sel = edge_lo; }
                    __syncthreads();
                } else {
                    for (int i = tid; i < cnt; i += NT) {
                        if (ld_uniq_x(i) == edge_lo) {
                            const uint32_t gv = get_g(ld_uniq_y(i));
                            if (gv >= u_lo && ((gv - u_lo) >> u_sh) == 0u) {
                                edge[v8_smem_atomic_add_s32(&F->ecur, 1)] =
                                    ((unsigned long long)edge_lo << 32) | (unsigned long long)gv;
                            }
                        }
                    }
                    __syncthreads();
                    if (wid == 0) {
                        unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
                        unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
                        v8_warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
                        const int ri = need - 1;
                        const unsigned long long v = (ri < 32) ? __shfl_sync(V8_FULL, ka, ri) : __shfl_sync(V8_FULL, kb, ri - 32);
                        if (lane == 0) { F->cut = v; F->ecur = 0; F->umax_sel = (uint32_t)(v >> 32); }
                    }
                    __syncthreads();
                    cut = F->cut;
                }
            }
        } else {
            need_max_reduce = true;
            if (tid == 0) { F->ecur = 0; F->umax_sel = 0u; }
            __syncthreads();
        }
    } else {
        if (tid == 0) { F->ecur = 0; F->umax_sel = umax0; }
        __syncthreads();
    }

    uint32_t* const new_bG = L::new_bG();
    uint16_t* const sel_jb = L::sel_jb();
    int* const sel_off = L::sel_off();
    uint32_t l_max = 0u;
    const unsigned lt = v8_lanemask_lt();
    const int t = F->step_t;
    const int mid_step = (F->cfg_nsteps >> 1) - 1;
    const bool need_jb = (F->pass_is2 != 0) || (t > mid_step);

    if (sel_sorted) {
        int l_ecur = 0;
        for (int i = tid; i < cnt; i += NT) {
            const uint2 cl = ld_uniq(i);
            const uint32_t uc = cl.x;
            if (uc < edge_lo || ((uc - edge_lo) >> sh) == 0u) {
                const uint32_t gv = get_g(cl.y);
                if (uc < edge_lo || ((((unsigned long long)uc << 32) | (unsigned long long)gv) <= cut)) {
                    l_ecur++;
                    const uint32_t b0 = (uc - umin0) >> sh0;
                    const int k = v8_smem_atomic_add_s32(&sel_off[b0], 1);
                    if (k < K) {
                        new_bG[k] = gv;
                        bGM[k].y = uc;
                        if (need_max_reduce) l_max = max(l_max, uc);
                        if (need_jb) sel_jb[k] = (uint16_t)(cl.y >> 12);
                    }
                }
            }
        }
        const int we = __reduce_add_sync(V8_FULL, l_ecur);
        if (v8_elect_one() && we) v8_smem_red_add_s32(&F->ecur, we);
    } else {
        const int cnt_u = (cnt + NT - 1) & ~(NT - 1);
        for (int i = tid; i < cnt_u; i += NT) {
            bool sel = false;
            uint32_t uc = 0u, tag = 0u, gv = 0u;
            if (i < cnt) {
                const uint2 cl = ld_uniq(i);
                uc = cl.x; tag = cl.y;
                if (all || uc < edge_lo) { sel = true; gv = get_g(tag); }
                else if (((uc - edge_lo) >> sh) == 0u) {
                    gv = get_g(tag);
                    sel = ((((unsigned long long)uc << 32) | (unsigned long long)gv) <= cut);
                }
            }
            const unsigned bb = __ballot_sync(V8_FULL, sel);
            if (bb) {
                int bw = 0;
                if (v8_elect_one()) bw = v8_smem_atomic_add_s32(&F->ecur, __popc(bb));
                bw = __shfl_sync(V8_FULL, bw, 0);
                if (sel) {
                    const int k = bw + __popc(bb & lt);
                    if (k < K) {
                        new_bG[k] = gv;
                        bGM[k].y = uc;
                        if (need_max_reduce) l_max = max(l_max, uc);
                        if (need_jb) sel_jb[k] = (uint16_t)(tag >> 12);
                    }
                }
            }
        }
    }
    if (need_max_reduce) {
        const uint32_t r_max = __reduce_max_sync(V8_FULL, l_max);
        if (v8_elect_one()) v8_smem_red_max_u32(&F->umax_sel, r_max);
    }
    if (tid == 0) { F->anc_min = 0xFFFFFFFFu; F->anc_max = 0u; }
    __syncthreads();

    const int n_out = all ? cnt : K;
    if (F->ecur != n_out) {
        if (tid == 0) F->tile_ok = 0;
        __syncthreads();
        return;
    }

    if (F->pass_is2) {
        uint32_t* const bt_row = F->bt_tile + (size_t)t * (size_t)K;
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t gv = new_bG[k];
            __stcs(&bt_row[k], ((uint32_t)sel_jb[k] << 12) | (gv & L::MASK_SYM));
            bGM[k].x = gv;
        }
    } else if (t < mid_step) {
        for (int k = tid; k < n_out; k += NT) {
            bGM[k].x = new_bG[k];
        }
    } else if (t == mid_step) {
        uint32_t* const anc_dst = (t & 1) ? (F->bt_tile + K) : F->bt_tile;
        uint32_t amin = 0xFFFFFFFFu, amax = 0u;
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t gv = new_bG[k];
            anc_dst[k] = gv;
            bGM[k].x = gv;
            amin = min(amin, gv);
            amax = max(amax, gv);
        }
        const uint32_t wmin = __reduce_min_sync(V8_FULL, amin);
        const uint32_t wmax = __reduce_max_sync(V8_FULL, amax);
        if (v8_elect_one() && wmax >= wmin) {
            v8_smem_red_min_u32(&F->anc_min, wmin);
            v8_smem_red_max_u32(&F->anc_max, wmax);
        }
    } else {
        const uint32_t* const anc_src = ((t - 1) & 1) ? (F->bt_tile + K) : F->bt_tile;
        uint32_t* const anc_dst = (t & 1) ? (F->bt_tile + K) : F->bt_tile;
        uint32_t amin = 0xFFFFFFFFu, amax = 0u;
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t av = anc_src[sel_jb[k]];
            anc_dst[k] = av;
            bGM[k].x = new_bG[k];
            amin = min(amin, av);
            amax = max(amax, av);
        }
        const uint32_t wmin = __reduce_min_sync(V8_FULL, amin);
        const uint32_t wmax = __reduce_max_sync(V8_FULL, amax);
        if (v8_elect_one() && wmax >= wmin) {
            v8_smem_red_min_u32(&F->anc_min, wmin);
            v8_smem_red_max_u32(&F->anc_max, wmax);
        }
    }

    if (tid == 0) {
        F->Kcur = n_out;
        const float mmin = __uint_as_float(umin0), mmax = __uint_as_float(F->umax_sel);
        F->Mmin = mmin;
        F->Mspan = fmaxf(mmax - mmin, 0.0f);
        F->rho = F->next_rho;
        if (!F->cur_all_fit && F->T != V8_QINF) F->cal = F->next_cal;
    }
    __syncthreads();
}

// ============================================================================
// Pass Driver (Pass 1 with anc_min==anc_max early exit & fast last step; Pass 2)
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void pass2_last_step_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nsteps = F->cfg_nsteps, K = F->cfg_K, sc = F->cfg_sc;
    const float centre = F->cfg_centre, unit = F->cfg_unit;
    const int t = F->step_t;
    int tx = t + F->pass_roll;
    if (tx >= nsteps) tx -= nsteps;
    const int ph = tx & 3;
    const uint32_t K0p = D_K0[ph], K1p = D_K1[ph];
    const float* const xt = F->x_tile + 8 * tx;
    for (int idx = tid; idx < 8 * L::NC; idx += NT) {
        const int v = idx / L::NC;
        const int c = idx - v * L::NC;
        const float xv = __ldg(&xt[v]);
        const float qv = (float)(sc * c);
        const float d = xv - (qv - centre) * unit;
        F->tab_err[v][c] = d * d;
    }
    __syncthreads();

    const uint32_t sym = F->o_state & L::MASK_SYM;
    const int Kcur = F->Kcur;
    const uint2* const bGM = L::bGM();
    uint64_t best_key = ~0ull;
    int best_j = -1;
    for (int j = tid; j < Kcur; j += NT) {
        const uint2 gm = bGM[j];
        const uint32_t s = (gm.x << KSC) | sym;
        uint32_t cw0, cw1;
        if constexpr (MODE == MODE_U4_V8) {
            const uint32_t A = s * K0p;
            cw0 = A & 0x0F0F0F0Fu; cw1 = (A >> 4) & 0x0F0F0F0Fu;
        } else {
            const uint32_t A = s * K0p, B = s * K1p;
            cw0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            cw1 = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        }
        float se = F->tab_err[0][cw0 & 0xFFu];
        se = __fadd_rn(se, F->tab_err[1][(cw0 >> 8) & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[2][(cw0 >> 16) & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[3][cw0 >> 24]);
        se = __fadd_rn(se, F->tab_err[4][cw1 & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[5][(cw1 >> 8) & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[6][(cw1 >> 16) & 0xFFu]);
        se = __fadd_rn(se, F->tab_err[7][cw1 >> 24]);
        const float cost = __fadd_rn(__uint_as_float(gm.y), se);
        const uint64_t key = ((uint64_t)__float_as_uint(cost) << 32) | (uint64_t)s;
        if (key < best_key) { best_key = key; best_j = j; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(V8_FULL, best_key, off);
        const int oj = __shfl_xor_sync(V8_FULL, best_j, off);
        if (ok < best_key) { best_key = ok; best_j = oj; }
    }
    uint64_t* const wb = L::wbest();
    int* const wj = reinterpret_cast<int*>(wb + L::NW);
    if (lane == 0) { wb[wid] = best_key; wj[wid] = best_j; }
    __syncthreads();
    if (wid == 0) {
        uint64_t bk = (lane < L::NW) ? wb[lane] : ~0ull;
        int bj = (lane < L::NW) ? wj[lane] : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ok = __shfl_xor_sync(V8_FULL, bk, off);
            const int oj = __shfl_xor_sync(V8_FULL, bj, off);
            if (ok < bk) { bk = ok; bj = oj; }
        }
        if (lane == 0) {
            if (bk >= 0x7F80000000000000ull || bj < 0) F->tile_ok = 0;
            else {
                F->bt_tile[(size_t)t * (size_t)K + 0] = ((uint32_t)bj << 12) | sym;
                F->besti = 0;
            }
        }
    }
    __syncthreads();
}

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void pass1_last_step_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nu = F->cnt, t = F->step_t, K = F->cfg_K;
    const uint2* const buf_uniq = F->buf_uniq_ptr;
    const uint2* const bGM = L::bGM();
    const uint32_t* const anc_src = ((t - 1) & 1) ? (F->bt_tile + K) : F->bt_tile;
    uint64_t best = ~0ull;
    uint32_t best_jb = 0u;
    for (int i = tid; i < nu; i += NT) {
        const uint2 cl = buf_uniq[i];
        const uint32_t jb = cl.y >> 12;
        const uint32_t gv = ((bGM[jb].x << KSC) | (cl.y & 0xFFFu)) & L::MASK_G;
        const uint64_t kv = ((uint64_t)cl.x << 32) | (uint64_t)gv;
        if (kv < best) { best = kv; best_jb = jb; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(V8_FULL, best, off);
        const uint32_t oj = __shfl_xor_sync(V8_FULL, best_jb, off);
        if (ok < best) { best = ok; best_jb = oj; }
    }
    uint64_t* const wb = L::wbest();
    uint32_t* const wj = reinterpret_cast<uint32_t*>(wb + L::NW);
    if (lane == 0) { wb[wid] = best; wj[wid] = best_jb; }
    __syncthreads();
    if (wid == 0) {
        uint64_t bk = (lane < L::NW) ? wb[lane] : ~0ull;
        uint32_t bj = (lane < L::NW) ? wj[lane] : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ok = __shfl_xor_sync(V8_FULL, bk, off);
            const uint32_t oj = __shfl_xor_sync(V8_FULL, bj, off);
            if (ok < bk) { bk = ok; bj = oj; }
        }
        if (lane == 0) {
            if (bk >= 0x7F80000000000000ull) F->tile_ok = 0;
            else F->o_state = anc_src[bj];
        }
    }
    __syncthreads();
}

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void run_pass_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x;

    if (tid == 0) {
        const uint32_t g0 = F->pass_is2 ? (F->o_state & L::MASK_G) : 0u;
        L::bGM()[0] = make_uint2(g0, 0u);
        F->Kcur = 1;
        F->Mmin = 0.0f; F->Mspan = 0.0f;
        F->D = (MODE == MODE_U4_V8) ? 16.0f : 8.0f;
        F->rho = (KSC == 12) ? 1.5f : 1.1f;
        F->cal = 1.0f;
        F->fail = 0; F->step_t = 0;
        F->anc_min = 0u; F->anc_max = 1u;
    }
    __syncthreads();

    #pragma unroll 1
    while (F->step_t < F->cfg_nsteps) {
        // Pass 2 final step (t == nsteps - 1): ns == 1, ALL transitions share g == o_state!
        if (F->pass_is2 && F->step_t == F->cfg_nsteps - 1) {
            pass2_last_step_v8<MODE, KSC, KM, NT>();
            return;
        }

        prepare_v8<MODE, KSC, KM, NT>();

        // Fast exact bounded path for constrained Pass-2 tail steps with Kcur*ns <= 8192 (e.g. fq1p5 t=30!)
        if (F->pass_is2 && F->cur_c_bits > 0 && (int64_t)F->Kcur * (int64_t)F->cur_ns <= (int64_t)L::BUF_RAW) {
            exact_small_step_v8<MODE, KSC, KM, NT>();
            if (!F->tile_ok) return;
            if (F->cnt <= 0) { if (tid == 0) F->tile_ok = 0; __syncthreads(); return; }
            if (tid == 0) { F->next_rho = F->rho; F->next_cal = F->cal; }
            __syncthreads();
            select_beam_v8<MODE, KSC, KM, NT>();
            if (!F->tile_ok) return;
            if (tid == 0) F->step_t++;
            __syncthreads();
            continue;
        }

        while (true) {
            if (F->attempt > 0) {
                if (tid == 0) F->pred_start_try = 0;
                __syncthreads();
                predict_T32_v8<MODE, KSC, KM, NT>();
                if constexpr (L::OVERLAY_E04S) {
                    const int n_lo = F->cur_n_lo;
                    const uint32_t K0p = F->cur_K0p, K1p = F->cur_K1p;
                    for (int pos = tid; pos < 256; pos += NT) {
                        if (pos < n_lo) {
                            const uint32_t sym_lo = (uint32_t)L::ro()[pos];
                            const uint32_t a0 = (sym_lo * K0p) & 0xFFu;
                            uint32_t w0, w4;
                            if constexpr (MODE == MODE_U4_V8) {
                                w0 = a0 & 0xFu; w4 = a0 >> 4;
                            } else {
                                w0 = (a0 & 0xFu) + (a0 >> 4);
                                const uint32_t b0 = (sym_lo * K1p) & 0xFFu;
                                w4 = (b0 & 0xFu) + (b0 >> 4);
                            }
                            const float e04 = __fadd_rd(F->tab_err[0][w0], F->tab_err[4][w4]);
                            L::e04s()[pos] = __uint_as_float(__float_as_uint(e04) & 0xFFFFFF00u);
                        } else {
                            L::e04s()[pos] = V8_QINF;
                        }
                    }
                    __syncthreads();
                }
            }
            if (F->fail) {
                if (tid == 0) F->tile_ok = 0;
                __syncthreads();
                return;
            }

            eval_hits_v8<MODE, KSC, KM, NT>();

            if (F->p_ovf) {
                __syncthreads();
                if (tid == 0) {
                    if (F->cur_all_fit || F->Kcur == 1 || F->attempt >= 31) {
                        F->tile_ok = 0;
                    } else {
                        const bool is_p1_last = (!F->pass_is2 && F->step_t == F->cfg_nsteps - 1);
                        const float raw = (float)max(F->nraw, V8_MAX_CAND + 1);
                        const float pt = F->cur_ptarget;
                        const float want = is_p1_last ? 16.0f : ((float)F->cfg_K * F->cfg_tmul);
                        const float cal = fminf(fmaxf(raw / pt, 0.0625f), 16.0f);
                        F->step_cal = cal;
                        F->T_hi = F->T;
                        F->cur_ptarget = fminf(want * F->step_rho / cal, pt * 0.70f);
                        F->attempt++;
                    }
                }
                __syncthreads();
                if (!F->tile_ok) return;
                continue;
            }

            // Exact dedup / top-4096 trim for ALL V8 modes (U4_V8 and Q2)
            const int raw_before_trim = F->nraw;
            bool exact_top4096 = false;
            if (F->Kcur > 1 && raw_before_trim > V8_MAX_CAND) {
                trim_top4096_part_and_dedup_v8<MODE, KSC, KM, NT>(raw_before_trim);
                if (!F->tile_ok) return;
                exact_top4096 = true;
            } else if (F->Kcur > 1 && raw_before_trim > 0) {
                dedup_smem_v8<MODE, KSC, KM, NT>();
                if (!F->tile_ok) return;
                exact_top4096 = (raw_before_trim == V8_MAX_CAND);
            }

            const bool is_p1_last = (!F->pass_is2 && F->step_t == F->cfg_nsteps - 1);
            const int need_k = is_p1_last ? 1 : F->cfg_K;
            const int raw_cnt = F->nraw;
            const int nu = F->cnt;

            if (nu >= need_k || exact_top4096 || F->cur_all_fit || F->T == V8_QINF || F->Kcur == 1) {
                if (nu <= 0) {
                    if (tid == 0) F->tile_ok = 0;
                    __syncthreads();
                    return;
                }
                if (tid == 0) {
                    const float rho = F->step_rho, cal = F->step_cal;
                    const float raw = (float)raw_cnt, pt = F->cur_ptarget;
                    const float new_rho = fminf(fmaxf(raw / (float)nu, 1.0f), 8.0f);
                    const float new_cal = fminf(fmaxf(raw / pt, 0.0625f), 16.0f);
                    F->next_rho = (F->attempt == 0) ? (0.5f * rho + 0.5f * new_rho) : new_rho;
                    F->next_cal = (F->attempt == 0) ? (0.5f * cal + 0.5f * new_cal) : new_cal;
                }
                __syncthreads();
                break;
            }

            __syncthreads();
            if (tid == 0) {
                if (F->attempt >= 31) {
                    F->tile_ok = 0;
                } else {
                    float rho = F->step_rho, cal = F->step_cal;
                    const float pt = F->cur_ptarget;
                    const float want = is_p1_last ? 16.0f : ((float)F->cfg_K * F->cfg_tmul);
                    if (nu > 0) {
                        const float raw = (float)raw_cnt;
                        const float new_rho = fminf(fmaxf(raw / (float)nu, 1.0f), 64.0f);
                        const float new_cal = fminf(fmaxf(raw / pt, 0.0625f), 16.0f);
                        rho = (F->attempt == 0) ? (0.5f * rho + 0.5f * new_rho) : new_rho;
                        cal = (F->attempt == 0) ? (0.5f * cal + 0.5f * new_cal) : new_cal;
                        F->step_rho = rho; F->step_cal = cal;
                    }
                    F->T_lo = F->T;
                    F->cur_ptarget = fminf(fmaxf(1.15f * want * rho / cal, pt * 1.25f), pt * 4.0f);
                    F->attempt++;
                }
            }
            __syncthreads();
            if (!F->tile_ok) return;
        }

        // On Pass 1 final step: directly reduce min (cost_u32, g) from buf_uniq (skip select_beam!)
        if (!F->pass_is2 && F->step_t == F->cfg_nsteps - 1) {
            pass1_last_step_v8<MODE, KSC, KM, NT>();
            return;
        }

        select_beam_v8<MODE, KSC, KM, NT>();
        if (!F->tile_ok) return;

        // Pass-1 exact early exit when all beam states share the same midpoint ancestor
        if (!F->pass_is2 && F->step_t >= ((F->cfg_nsteps >> 1) - 1) && F->anc_min == F->anc_max) {
            if (tid == 0) F->o_state = F->anc_min;
            __syncthreads();
            return;
        }

        if (tid == 0) F->step_t++;
        __syncthreads();
    }
}

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void load_and_check_tile_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x;
    const int nsteps = F->cfg_nsteps;
    const int n_vals = nsteps * 8;
    const int b = F->tile_b;

    if (F->ldlq.enabled) {
        int64_t x_base = 0, s_base = 0, dec_base = 0, diff_base = 0, st_base = 0;
        v8_ldlq_tile_bases(F->ldlq, b, nsteps, x_base, s_base, dec_base, diff_base, st_base);
        float* const xbuf = F->x_tile_buf;
        for (int i = tid; i < n_vals; i += NT) {
            const int64_t r_loc = (int64_t)(i >> 4);
            const int64_t c_loc = (int64_t)(i & 15);
            const float xv = __ldg(&F->ldlq.X_raw[x_base + r_loc * F->ldlq.x_row_stride + c_loc])
                           / __ldg(&F->ldlq.s_row[s_base + r_loc * F->ldlq.s_row_stride]);
            xbuf[i] = xv;
            if (!isfinite(xv)) v8_smem_red_or_u32(&F->bad_nf, 1u);
            else if (fabsf(xv) > V8_X_LIMIT) v8_smem_red_or_u32(&F->bad_x, 1u);
        }
    } else {
        const float* const xp = F->x_tile;
        for (int i = tid; i < n_vals; i += NT) {
            const float xv = __ldg(&xp[i]);
            if (!isfinite(xv)) v8_smem_red_or_u32(&F->bad_nf, 1u);
            else if (fabsf(xv) > V8_X_LIMIT) v8_smem_red_or_u32(&F->bad_x, 1u);
        }
    }
    __syncthreads();

    if (F->bad_nf) {
        if (F->cfg_n_starts == 1) {
            int64_t x_base = 0, s_base = 0, dec_base = 0, diff_base = 0, st_base = (int64_t)b * (int64_t)nsteps;
            if (F->ldlq.do_epilogue) {
                v8_ldlq_tile_bases(F->ldlq, b, nsteps, x_base, s_base, dec_base, diff_base, st_base);
            }
            for (int t = tid; t < nsteps; t += NT) {
                F->states_out_ptr[st_base + (int64_t)t] = 0;
                if (F->ldlq.do_epilogue && (F->ldlq.out_dec != nullptr || F->ldlq.diff_out != nullptr)) {
                    const int64_t r_loc = (int64_t)(t >> 1);
                    const int64_t c0 = (int64_t)((t & 1) << 3);
                    const float sr = __ldg(&F->ldlq.s_row[s_base + r_loc * F->ldlq.s_row_stride]);
                    const float qf = (-F->cfg_centre * F->cfg_unit) * sr;
                    const int64_t x_row = x_base + r_loc * F->ldlq.x_row_stride;
                    const int64_t dec_row = dec_base + r_loc * F->ldlq.dec_row_stride;
                    const int64_t diff_row = diff_base + r_loc * F->ldlq.diff_row_stride;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int64_t col = c0 + e;
                        if (F->ldlq.out_dec != nullptr) F->ldlq.out_dec[dec_row + col] = qf;
                        if (F->ldlq.diff_out != nullptr) F->ldlq.diff_out[diff_row + col] = __ldg(&F->ldlq.X_raw[x_row + col]) - qf;
                    }
                }
            }
            if (tid == 0) {
                if (F->status_out_ptr != nullptr) F->status_out_ptr[b] = -999999;
                if (F->ldlq.do_epilogue && F->ldlq.status_acc != nullptr) atomicOr(F->ldlq.status_acc, 1);
            }
        } else if (tid == 0) {
            const int w = F->work_idx;
            F->stat_all_ptr[w] = -999999;
            F->mse_all_ptr[w] = V8_QINF;
        }
        __syncthreads();
    }
}

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void close_and_write_v8() {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x;
    const int nsteps = F->cfg_nsteps;
    const int n_vals = nsteps * 8;
    const int K = F->cfg_K;
    const int b = F->tile_b;
    const int w = F->work_idx;
    const int roll0 = F->roll0;

    uint32_t* const st_rev = reinterpret_cast<uint32_t*>(g_v8_smem + L::o_scratch);
    uint16_t* const syms   = reinterpret_cast<uint16_t*>(st_rev + 64);
    float* const step_e    = reinterpret_cast<float*>(st_rev + 128);
    if (tid == 0) {
        int cur = F->besti;
        const uint32_t* const bt = F->bt_tile;
        for (int t = nsteps - 1; t >= 0; --t) {
            const uint32_t ent = bt[(size_t)t * (size_t)K + cur];
            syms[t] = (uint16_t)(ent & 0xFFFu);
            cur = (int)(ent >> 12);
        }
        uint32_t g = F->o_state & L::MASK_G;
        for (int t = 0; t < nsteps; ++t) {
            const uint32_t sv = (g << KSC) | (uint32_t)syms[t];
            st_rev[t] = sv;
            g = sv & L::MASK_G;
        }
    }
    __syncthreads();
    const float* const xp = F->x_tile;
    if (F->cfg_n_starts == 1) {
        int64_t x_base = 0, s_base = 0, dec_base = 0, diff_base = 0, st_base = (int64_t)b * (int64_t)nsteps;
        const bool do_ep = (F->ldlq.do_epilogue != 0);
        const bool do_dec_diff = do_ep && (F->ldlq.out_dec != nullptr || F->ldlq.diff_out != nullptr);
        if (do_ep) {
            v8_ldlq_tile_bases(F->ldlq, b, nsteps, x_base, s_base, dec_base, diff_base, st_base);
        }
        if (tid < nsteps) {
            int tx = tid + roll0;
            if (tx >= nsteps) tx -= nsteps;
            const uint32_t sv = st_rev[tid];
            F->states_out_ptr[st_base + (int64_t)tx] = (int64_t)(uint64_t)sv;
            if (do_dec_diff) {
                const int ph = tx & 3;
                const int64_t r_loc = (int64_t)(tx >> 1);
                const int64_t c0 = (int64_t)((tx & 1) << 3);
                const float sr = __ldg(&F->ldlq.s_row[s_base + r_loc * F->ldlq.s_row_stride]);
                uint32_t cw0, cw1;
                if constexpr (MODE == MODE_U4_V8) {
                    const uint32_t A = sv * D_K0[ph];
                    cw0 = A & 0x0F0F0F0Fu; cw1 = (A >> 4) & 0x0F0F0F0Fu;
                } else {
                    const uint32_t A = sv * D_K0[ph], B = sv * D_K1[ph];
                    cw0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
                    cw1 = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
                }
                const int64_t x_row = x_base + r_loc * F->ldlq.x_row_stride;
                const int64_t dec_row = dec_base + r_loc * F->ldlq.dec_row_stride;
                const int64_t diff_row = diff_base + r_loc * F->ldlq.diff_row_stride;
                const int sc = F->cfg_sc;
                const float centre = F->cfg_centre, unit = F->cfg_unit;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint8_t q0 = (uint8_t)(sc * (int)((cw0 >> (8 * e)) & 0xFFu));
                    const float qf0 = (((float)q0 - centre) * unit) * sr;
                    const int64_t col0 = c0 + e;
                    if (F->ldlq.out_dec != nullptr) F->ldlq.out_dec[dec_row + col0] = qf0;
                    if (F->ldlq.diff_out != nullptr) F->ldlq.diff_out[diff_row + col0] = __ldg(&F->ldlq.X_raw[x_row + col0]) - qf0;

                    const uint8_t q1 = (uint8_t)(sc * (int)((cw1 >> (8 * e)) & 0xFFu));
                    const float qf1 = (((float)q1 - centre) * unit) * sr;
                    const int64_t col1 = c0 + 4 + e;
                    if (F->ldlq.out_dec != nullptr) F->ldlq.out_dec[dec_row + col1] = qf1;
                    if (F->ldlq.diff_out != nullptr) F->ldlq.diff_out[diff_row + col1] = __ldg(&F->ldlq.X_raw[x_row + col1]) - qf1;
                }
            }
        }
        if (tid == 0 && F->status_out_ptr != nullptr) F->status_out_ptr[b] = 0;
    } else {
        if (tid < nsteps) {
            int tx = tid + roll0;
            if (tx >= nsteps) tx -= nsteps;
            const int ph = tx & 3;
            const uint32_t sv = st_rev[tid];
            F->st_all_ptr[(size_t)w * nsteps + tx] = sv;
            uint32_t cw0, cw1;
            if constexpr (MODE == MODE_U4_V8) {
                const uint32_t A = sv * D_K0[ph];
                cw0 = A & 0x0F0F0F0Fu; cw1 = (A >> 4) & 0x0F0F0F0Fu;
            } else {
                const uint32_t A = sv * D_K0[ph], B = sv * D_K1[ph];
                cw0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
                cw1 = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
            }
            const int sc = F->cfg_sc;
            const float centre = F->cfg_centre, unit = F->cfg_unit;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int cv = (int)((cw0 >> (8 * e)) & 0xFFu);
                const float xv = __ldg(&xp[8 * tx + e]);
                const float qv = (float)(sc * cv);
                const float d = xv - (qv - centre) * unit;
                step_e[tid * 8 + e] = d * d;
            }
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int cv = (int)((cw1 >> (8 * e)) & 0xFFu);
                const float xv = __ldg(&xp[8 * tx + 4 + e]);
                const float qv = (float)(sc * cv);
                const float d = xv - (qv - centre) * unit;
                step_e[tid * 8 + 4 + e] = d * d;
            }
        }
        __syncthreads();
        if (tid == 0) {
            double se = 0.0;
            for (int i = 0; i < n_vals; ++i) se += (double)step_e[i];
            F->mse_all_ptr[w] = (float)(se / (double)n_vals);
            F->stat_all_ptr[w] = 0;
        }
    }
    __syncthreads();
}

// ============================================================================
// Persistent CTA Kernel (NT = 128, 7-8 CTAs/SM on sm_80!)
// ============================================================================

template <int MODE, int KSC, int KM, int NT, int MIN_BLKS>
__global__ void __launch_bounds__(NT, MIN_BLKS) fitq2_v8_fast_kernel(
    const V8_GRID_CONST V8FastIO io) {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x;
    const int nsteps = io.nsteps;
    const int n_vals = nsteps * 8;
    const int total_work = io.B * io.n_starts;

    if (tid == 0) {
        F->cfg_K = io.K;
        F->cfg_nsteps = nsteps;
        F->cfg_sc = io.sc;
        F->cfg_n_starts = io.n_starts;
        F->cfg_centre = io.centre;
        F->cfg_unit = io.unit;
        F->cfg_tmul = io.tmul;
        F->states_out_ptr = io.states_out;
        F->status_out_ptr = io.status_out;
        F->st_all_ptr = io.st_all;
        F->stat_all_ptr = io.stat_all;
        F->mse_all_ptr = io.mse_all;
        F->ldlq = io.ldlq;
        const size_t per_blk = (size_t)L::pool_words_per_blk(io.K, nsteps);
        uint32_t* p = io.pool + (size_t)blockIdx.x * per_blk;
        F->bt_tile = p; p += (size_t)nsteps * (size_t)io.K;
        F->buf_raw_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * L::BUF_RAW);
        F->buf_uniq_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * L::BUF_UNIQ);
        F->ht_tie_ptr = p; p += (size_t)1536u;
        F->x_tile_buf = reinterpret_cast<float*>(p);
    }
    __syncthreads();

    #pragma unroll 1
    for (int iter = 0;; ++iter) {
        if (tid == 0) {
            const int w = io.persistent ? atomicAdd(&io.meta[0], 1) : ((iter == 0) ? (int)blockIdx.x : total_work);
            F->work_idx = w;
            if (w < total_work) {
                F->tile_b = w / io.n_starts;
                F->start_s = w - F->tile_b * io.n_starts;
                F->roll0 = io.rolls[F->start_s];
                F->tile_ok = 1;
                F->bad_nf = 0;
                F->bad_x = 0;
                F->x_tile = io.ldlq.enabled ? F->x_tile_buf : (io.X + (size_t)F->tile_b * (size_t)n_vals);
            }
        }
        __syncthreads();

        if (F->work_idx >= total_work) break;

        load_and_check_tile_v8<MODE, KSC, KM, NT>();
        if (F->bad_nf) continue;

        if (F->bad_x) {
            if (tid == 0) {
                const int ri = atomicAdd(&io.meta[1], 1);
                io.retry_idx[ri] = F->work_idx;
            }
            __syncthreads();
            continue;
        }

        // Pass 1 & Pass 2 in a single non-unrolled loop (halves SASS I-cache footprint!)
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1 && !F->tile_ok) break;
            if (tid == 0) {
                F->pass_is2 = pass;
                F->pass_roll = (pass == 0) ? ((F->roll0 + (nsteps >> 1)) % nsteps) : F->roll0;
            }
            __syncthreads();
            run_pass_v8<MODE, KSC, KM, NT>();
        }

        if (!F->tile_ok) {
            if (tid == 0) {
                const int ri = atomicAdd(&io.meta[1], 1);
                io.retry_idx[ri] = F->work_idx;
            }
            __syncthreads();
            continue;
        }

        close_and_write_v8<MODE, KSC, KM, NT>();
    }

    // T1-4: Last-CTA atomic self-reset of tile_ctr & fast_done (eliminates per-call cudaMemsetAsync!)
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&io.meta[3], 1) == (int)gridDim.x - 1) {
            io.meta[0] = 0;
            io.meta[3] = 0;
        }
    }
}

// ============================================================================
// Multi-start merge kernel (used only when n_starts > 1)
// ============================================================================

__global__ void fitq2_v8_merge_starts_kernel(
    const uint32_t* __restrict__ st_all,
    const uint32_t* __restrict__ fi_all,
    const float* __restrict__ mse_all,
    const int* __restrict__ stat_all,
    int B, int nsteps, int n_starts, bool has_fine,
    int64_t* __restrict__ best_states,
    int* __restrict__ best_stat,
    V8LdlqIO ldlq
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    int b_stat = 0;
    int b_s = -1;
    fitq2_select_best_start(mse_all, stat_all, b * n_starts, n_starts, b_stat, b_s);

    if (best_stat != nullptr) best_stat[b] = b_stat;
    if (ldlq.status_acc != nullptr && b_stat != 0) {
        atomicOr(ldlq.status_acc, (b_stat == FITQ2_STATUS_NONFINITE) ? 1 : 2);
    }
    int64_t x_base = 0, s_base = 0, dec_base = 0, diff_base = 0, st_base = (int64_t)b * (int64_t)nsteps;
    if (ldlq.enabled) {
        v8_ldlq_tile_bases(ldlq, b, nsteps, x_base, s_base, dec_base, diff_base, st_base);
    }
    if (b_stat == 0 && b_s >= 0) {
        const size_t src_off = (size_t)(b * n_starts + b_s) * nsteps;
        for (int t = 0; t < nsteps; ++t) {
            const uint64_t c = (uint64_t)st_all[src_off + t];
            const uint64_t f = (has_fine && fi_all) ? (uint64_t)fi_all[src_off + t] : 0ull;
            best_states[st_base + (int64_t)t] = (int64_t)(c | (f << 32));
        }
    } else {
        for (int t = 0; t < nsteps; ++t) {
            best_states[st_base + (int64_t)t] = 0;
        }
    }
}

// ============================================================================
// On-Stream Exact Fallback Kernel (100% faithful to fitq2_viterbi.cu, 0 host sync)
// Uses cand_in_smem=false (~26 KiB SMEM) so it NEVER triggers L1/SMEM carveout thrash!
// ============================================================================

constexpr int FB_NT = FITQ2_NT_FB;

__global__ void __launch_bounds__(FB_NT) fitq2_v8_fallback_kernel(
    const float* __restrict__ X,
    int B, int nsteps, int K, int n_starts, int max_trans,
    int r0, int r1, int r2, int r3,
    Fitq2Cfg cfg,
    int all_fallback,
    int* __restrict__ meta,
    const int* __restrict__ retry_idx,
    uint32_t* __restrict__ pool_base,
    int64_t fb_words_per_blk,
    int64_t* __restrict__ states_out,
    int* __restrict__ status_out,
    uint32_t* __restrict__ st_all,
    uint32_t* __restrict__ fi_all,
    float* __restrict__ mse_all,
    int* __restrict__ stat_all,
    V8LdlqIO ldlq
) {
    const int total = all_fallback ? (B * n_starts) : meta[1];
    if (total <= 0) return;

    extern __shared__ uint64_t fb_smem64[];
    const int tid = threadIdx.x;
    const int rolls[4] = {r0, r1, r2, r3};
    uint32_t* p = pool_base + (size_t)blockIdx.x * (size_t)fb_words_per_blk;
    uint32_t* const g_cost = p; p += (size_t)max_trans;
    uint32_t* const g_tag  = p; p += (size_t)max_trans;
    uint32_t* const gl     = p; p += (size_t)nsteps * (size_t)K;
    uint16_t* const gp     = reinterpret_cast<uint16_t*>(p);
    p += (((size_t)nsteps * (size_t)K + 1u) >> 1);
    if ((reinterpret_cast<uintptr_t>(p) & 7u) != 0u) ++p;
    uint64_t* const fb_cand64 = reinterpret_cast<uint64_t*>(p);

    __shared__ int s_w;
    __shared__ uint32_t s_ov;
    __shared__ float s_mse;
    __shared__ float s_x_tile[256];

    while (true) {
        if (tid == 0) s_w = atomicAdd(&meta[2], 1);
        __syncthreads();
        const int idx = s_w;
        if (idx >= total) break;

        const int w = all_fallback ? idx : retry_idx[idx];
        const int b = w / n_starts;
        const int s_idx = w - b * n_starts;
        const int roll0 = rolls[s_idx];
        const int roll1 = (roll0 + nsteps / 2) % nsteps;
        int64_t x_base = 0, s_base = 0, dec_base = 0, diff_base = 0, st_base = (int64_t)b * (int64_t)nsteps;
        const float* xb = nullptr;
        if (ldlq.enabled) {
            v8_ldlq_tile_bases(ldlq, b, nsteps, x_base, s_base, dec_base, diff_base, st_base);
            const int n_vals = nsteps * 8;
            for (int i = tid; i < n_vals; i += FB_NT) {
                const int64_t r_loc = (int64_t)(i >> 4);
                const int64_t c_loc = (int64_t)(i & 15);
                s_x_tile[i] = __ldg(&ldlq.X_raw[x_base + r_loc * ldlq.x_row_stride + c_loc])
                            / __ldg(&ldlq.s_row[s_base + r_loc * ldlq.s_row_stride]);
            }
            __syncthreads();
            xb = s_x_tile;
        } else {
            xb = X + (size_t)b * nsteps * cfg.V;
        }

        const int p1_stat = fitq2_exact_viterbi_pass<8 * 256, 0, 0, FB_NT>(
            xb, 0u, false, 0u, nsteps, K, roll1, cfg,
            g_cost, g_tag, gl, gp, fb_smem64, fb_cand64,
            /*check_finite=*/true, /*unroll_output=*/false, /*unroll_only_if_ok=*/false,
            nullptr, nullptr, nullptr, &s_mse, &s_ov
        );

        int final_stat = p1_stat;
        if (p1_stat == 0) {
            uint32_t* st_dst = st_all + (size_t)w * nsteps;
            uint32_t* fi_dst = fi_all ? (fi_all + (size_t)w * nsteps) : nullptr;
            final_stat = fitq2_exact_viterbi_pass<8 * 256, 0, 0, FB_NT>(
                xb, s_ov, true, s_ov, nsteps, K, roll0, cfg,
                g_cost, g_tag, gl, gp, fb_smem64, fb_cand64,
                /*check_finite=*/false, /*unroll_output=*/true, /*unroll_only_if_ok=*/false,
                nullptr, st_dst, fi_dst, &s_mse, nullptr
            );
        }

        if (n_starts == 1) {
            if (tid == 0) {
                if (status_out != nullptr) status_out[b] = final_stat;
                if (ldlq.do_epilogue && ldlq.status_acc != nullptr && final_stat != 0) {
                    atomicOr(ldlq.status_acc, (final_stat == FITQ2_STATUS_NONFINITE) ? 1 : 2);
                }
            }
            const int64_t st_dst_base = ldlq.do_epilogue ? st_base : ((int64_t)b * (int64_t)nsteps);
            if (final_stat == 0) {
                const uint32_t* st_src = st_all + (size_t)w * nsteps;
                const uint32_t* fi_src = fi_all ? (fi_all + (size_t)w * nsteps) : nullptr;
                for (int t = tid; t < nsteps; t += FB_NT) {
                    const uint64_t c = (uint64_t)st_src[t];
                    const uint64_t f = (cfg.f_bits > 0 && fi_src) ? (uint64_t)fi_src[t] : 0ull;
                    states_out[st_dst_base + (int64_t)t] = (int64_t)(c | (f << 32));
                }
            } else {
                for (int t = tid; t < nsteps; t += FB_NT) states_out[st_dst_base + (int64_t)t] = 0;
            }
            if (ldlq.do_epilogue && (ldlq.out_dec != nullptr || ldlq.diff_out != nullptr)) {
                __syncthreads();
                for (int t = tid; t < nsteps; t += FB_NT) {
                    const int ph = t & 3;
                    const int64_t r_loc = (int64_t)(t >> 1);
                    const int64_t c0 = (int64_t)((t & 1) << 3);
                    const float sr = __ldg(&ldlq.s_row[s_base + r_loc * ldlq.s_row_stride]);
                    const uint32_t sv = (uint32_t)((uint64_t)states_out[st_dst_base + (int64_t)t] & 0xFFFFFFFFull);
                    const uint32_t cw0 = fitq2_coarse_eval_q(sv, ph, cfg.mode, 0);
                    const uint32_t cw1 = fitq2_coarse_eval_q(sv, ph, cfg.mode, 1);
                    const int64_t x_row = x_base + r_loc * ldlq.x_row_stride;
                    const int64_t dec_row = dec_base + r_loc * ldlq.dec_row_stride;
                    const int64_t diff_row = diff_base + r_loc * ldlq.diff_row_stride;
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint8_t q0 = (uint8_t)(cfg.sc * (int)((cw0 >> (8 * e)) & 0xFFu));
                        const float qf0 = (((float)q0 - cfg.centre) * cfg.unit) * sr;
                        const int64_t col0 = c0 + e;
                        if (ldlq.out_dec != nullptr) ldlq.out_dec[dec_row + col0] = qf0;
                        if (ldlq.diff_out != nullptr) ldlq.diff_out[diff_row + col0] = __ldg(&ldlq.X_raw[x_row + col0]) - qf0;

                        const uint8_t q1 = (uint8_t)(cfg.sc * (int)((cw1 >> (8 * e)) & 0xFFu));
                        const float qf1 = (((float)q1 - cfg.centre) * cfg.unit) * sr;
                        const int64_t col1 = c0 + 4 + e;
                        if (ldlq.out_dec != nullptr) ldlq.out_dec[dec_row + col1] = qf1;
                        if (ldlq.diff_out != nullptr) ldlq.diff_out[diff_row + col1] = __ldg(&ldlq.X_raw[x_row + col1]) - qf1;
                    }
                }
            }
        } else {
            if (tid == 0) {
                mse_all[w] = s_mse;
                stat_all[w] = final_stat;
            }
        }
        __syncthreads();
    }

    // T1-4: Last-CTA atomic self-reset of retry_cnt, fb_ctr, fb_done (only runs when total > 0!)
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&meta[4], 1) == (int)gridDim.x - 1) {
            meta[1] = 0;
            meta[2] = 0;
            meta[4] = 0;
        }
    }
}

size_t fb_smem_bytes() {
    return fitq2_exact_smem_bytes(8 * 256, /*cand_in_smem=*/false);
}

// ============================================================================
// Per-(device, stream) Workspace & Kernel Attributes
// ============================================================================

struct V8Workspace {
    at::Tensor pool;        // overlaid scratch for both fast kernel and stream-ordered fallback kernel
    at::Tensor meta;        // [8]: zero-initialized once, self-reset atomically by last CTA
    at::Tensor retry_idx;
    at::Tensor st_all;
    at::Tensor fi_all;
    at::Tensor mse_all;
    at::Tensor stat_all;
};

struct DevInfo {
    int sm_count = 0;
    int max_smem = 0;
    int occ_fq1_1k = 4;
    int occ_fq1_1k_512 = 2;
    int occ_fq1_2k = 4;
    int occ_fq1p25_1k = 8;
    int occ_fq1p25_1k_256 = 4;
    int occ_fq1p25_1k_512 = 2;
    int occ_fq1p25_2k = 4;
    int occ_fq1p5_512 = 4;
    int occ_fq1p5_512_512 = 2;
    int occ_fq1p5_1k = 4;
    int occ_fq1p5_1k_512 = 2;
    int occ_fq1p5_2k = 4;
    bool configured = false;
};

std::mutex g_v8_mu;
std::map<std::pair<int, uintptr_t>, V8Workspace> g_v8_ws;
std::map<int, DevInfo> g_v8_dev;

#ifndef __HIP_PLATFORM_AMD__
template <typename KFn>
int set_max_smem_and_occ(KFn fn, int nt, size_t sz, const char* name, bool max_carveout = false) {
    cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sz);
    TORCH_CHECK(err == cudaSuccess, "fitq2_v8_fused: cudaFuncSetAttribute(", name, ") failed: ", cudaGetErrorString(err));
    if (max_carveout) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
    int blks = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blks, fn, nt, sz);
    if (err != cudaSuccess || blks < 1) blks = 1;
    return blks;
}
#else
template <typename KFn>
int query_hip_occ(KFn fn, int nt, size_t sz) {
    int blks = 0;
    hipError_t err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&blks, fn, nt, sz);
    if (err != hipSuccess || blks < 1) blks = 1;
    return blks;
}
#endif

DevInfo ensure_dev_info(int dev) {
    std::lock_guard<std::mutex> lk(g_v8_mu);
    auto& info = g_v8_dev[dev];
    if (!info.configured) {
#ifdef __HIP_PLATFORM_AMD__
        int warp_size = 0;
        TORCH_CHECK(hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, dev) == hipSuccess);
        TORCH_CHECK(warp_size == 32,
                    "fitq2_v8_fused: ROCm/HIP encoder requires Wave32 (warpSize == 32), got warpSize=",
                    warp_size, " on device ", dev, " (CDNA Wave64 GPUs are not supported)");
        TORCH_CHECK(hipDeviceGetAttribute(&info.sm_count, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess);
        TORCH_CHECK(hipDeviceGetAttribute(&info.max_smem, hipDeviceAttributeMaxSharedMemoryPerBlock, dev) == hipSuccess);
        size_t need_smem = fb_smem_bytes();
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_U4_V8, 8, 1024, 256>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_U4_V8, 8, 1024, 512>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_U4_V8, 8, 2048, 128>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_Q2, 10, 1024, 128>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_Q2, 10, 1024, 256>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_Q2, 10, 1024, 512>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_Q2, 10, 2048, 128>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_Q2, 12, 512, 256>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_Q2, 12, 512, 512>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_Q2, 12, 1024, 256>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_Q2, 12, 1024, 512>::total);
        need_smem = std::max<size_t>(need_smem, LayV8<MODE_Q2, 12, 2048, 128>::total);
        TORCH_CHECK((size_t)info.max_smem >= need_smem,
                    "fitq2_v8_fused: required dynamic shared memory (", need_smem,
                    " B) exceeds ROCm device ", dev, " LDS limit (", info.max_smem, " B)");
        info.occ_fq1_1k        = query_hip_occ(fitq2_v8_fast_kernel<MODE_U4_V8, 8, 1024, 256, 4>, 256, LayV8<MODE_U4_V8, 8, 1024, 256>::total);
        info.occ_fq1_1k_512    = query_hip_occ(fitq2_v8_fast_kernel<MODE_U4_V8, 8, 1024, 512, 2>, 512, LayV8<MODE_U4_V8, 8, 1024, 512>::total);
        info.occ_fq1_2k        = query_hip_occ(fitq2_v8_fast_kernel<MODE_U4_V8, 8, 2048, 128, 4>, 128, LayV8<MODE_U4_V8, 8, 2048, 128>::total);
        info.occ_fq1p25_1k     = query_hip_occ(fitq2_v8_fast_kernel<MODE_Q2, 10, 1024, 128, 8>,   128, LayV8<MODE_Q2, 10, 1024, 128>::total);
        info.occ_fq1p25_1k_256 = query_hip_occ(fitq2_v8_fast_kernel<MODE_Q2, 10, 1024, 256, 4>,   256, LayV8<MODE_Q2, 10, 1024, 256>::total);
        info.occ_fq1p25_1k_512 = query_hip_occ(fitq2_v8_fast_kernel<MODE_Q2, 10, 1024, 512, 2>,   512, LayV8<MODE_Q2, 10, 1024, 512>::total);
        info.occ_fq1p25_2k     = query_hip_occ(fitq2_v8_fast_kernel<MODE_Q2, 10, 2048, 128, 4>,   128, LayV8<MODE_Q2, 10, 2048, 128>::total);
        info.occ_fq1p5_512     = query_hip_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 512, 256, 4>,    256, LayV8<MODE_Q2, 12, 512, 256>::total);
        info.occ_fq1p5_512_512 = query_hip_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 512, 512, 2>,    512, LayV8<MODE_Q2, 12, 512, 512>::total);
        info.occ_fq1p5_1k      = query_hip_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 1024, 256, 4>,   256, LayV8<MODE_Q2, 12, 1024, 256>::total);
        info.occ_fq1p5_1k_512  = query_hip_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 1024, 512, 2>,   512, LayV8<MODE_Q2, 12, 1024, 512>::total);
        info.occ_fq1p5_2k      = query_hip_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 2048, 128, 4>,   128, LayV8<MODE_Q2, 12, 2048, 128>::total);
#else
        cudaDeviceProp prop{};
        cudaError_t perr = cudaGetDeviceProperties(&prop, dev);
        TORCH_CHECK(perr == cudaSuccess, "fitq2_v8_fused: cudaGetDeviceProperties failed on device ",
                    dev, ": ", cudaGetErrorString(perr));
        info.sm_count = prop.multiProcessorCount;
        info.max_smem = (int)prop.sharedMemPerBlockOptin;
        const bool small_smem_sm = (prop.sharedMemPerMultiprocessor <= 114688); // 99 KiB GPUs (sm_86/sm_89/sm_120)
        // T1-4: fallback uses cand_in_smem=false (~26 KiB <= 48 KiB default), avoiding carveout thrash!
        info.occ_fq1_1k        = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_U4_V8, 8, 1024, 256, 4>, 256, LayV8<MODE_U4_V8, 8, 1024, 256>::total, "fq1_1k_256", small_smem_sm);
        info.occ_fq1_1k_512    = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_U4_V8, 8, 1024, 512, 2>, 512, LayV8<MODE_U4_V8, 8, 1024, 512>::total, "fq1_1k_512", false);
        info.occ_fq1_2k        = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_U4_V8, 8, 2048, 128, 4>, 128, LayV8<MODE_U4_V8, 8, 2048, 128>::total, "fq1_2k",     true);
        info.occ_fq1p25_1k     = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_Q2, 10, 1024, 128, 8>,   128, LayV8<MODE_Q2, 10, 1024, 128>::total,   "fq1p25_1k",  true);
        info.occ_fq1p25_1k_256 = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_Q2, 10, 1024, 256, 4>,   256, LayV8<MODE_Q2, 10, 1024, 256>::total,   "fq1p25_1k_256", small_smem_sm);
        info.occ_fq1p25_1k_512 = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_Q2, 10, 1024, 512, 2>,   512, LayV8<MODE_Q2, 10, 1024, 512>::total,   "fq1p25_1k_512", false);
        info.occ_fq1p25_2k     = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_Q2, 10, 2048, 128, 4>,   128, LayV8<MODE_Q2, 10, 2048, 128>::total,   "fq1p25_2k",  true);
        info.occ_fq1p5_512     = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 512, 256, 4>,    256, LayV8<MODE_Q2, 12, 512, 256>::total,    "fq1p5_512",  small_smem_sm);
        info.occ_fq1p5_512_512 = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 512, 512, 2>,    512, LayV8<MODE_Q2, 12, 512, 512>::total,    "fq1p5_512_512", false);
        info.occ_fq1p5_1k      = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 1024, 256, 4>,   256, LayV8<MODE_Q2, 12, 1024, 256>::total,   "fq1p5_1k",   small_smem_sm);
        info.occ_fq1p5_1k_512  = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 1024, 512, 2>,   512, LayV8<MODE_Q2, 12, 1024, 512>::total,   "fq1p5_1k_512", false);
        info.occ_fq1p5_2k      = set_max_smem_and_occ(fitq2_v8_fast_kernel<MODE_Q2, 12, 2048, 128, 4>,   128, LayV8<MODE_Q2, 12, 2048, 128>::total,   "fq1p5_2k",   true);
#endif
        info.configured = true;
    }
    return info;
}

void clear_workspace() {
    std::lock_guard<std::mutex> lk(g_v8_mu);
    g_v8_ws.clear();
}

// ============================================================================
// Fused LDLQ 16x16 Decode / Diff Kernel (V=8, nsteps=32)
// ============================================================================

__global__ void fitq2_v8_ldlq_decode_unscale_diff_kern(
    const int64_t* __restrict__ states,
    V8LdlqIO ldlq,
    int64_t B,
    int mode,
    int sc,
    float centre,
    float unit) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * 32) return;
    const int b = (int)(idx >> 5);
    const int t = (int)(idx & 31);
    int64_t x_base = 0, s_base = 0, dec_base = 0, diff_base = 0, st_base = 0;
    v8_ldlq_tile_bases(ldlq, b, 32, x_base, s_base, dec_base, diff_base, st_base);
    const int ph = t & 3;
    const int64_t r_loc = (int64_t)(t >> 1);
    const int64_t c0 = (int64_t)((t & 1) << 3);
    const float sr = __ldg(&ldlq.s_row[s_base + r_loc * ldlq.s_row_stride]);
    const uint32_t sv = (uint32_t)((uint64_t)states[st_base + (int64_t)t] & 0xFFFFFFFFull);
    const uint32_t cw0 = fitq2_coarse_eval_q(sv, ph, mode, 0);
    const uint32_t cw1 = fitq2_coarse_eval_q(sv, ph, mode, 1);

    const int64_t x_row = x_base + r_loc * ldlq.x_row_stride;
    const int64_t dec_row = dec_base + r_loc * ldlq.dec_row_stride;
    const int64_t diff_row = diff_base + r_loc * ldlq.diff_row_stride;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint8_t q0 = (uint8_t)(sc * (int)((cw0 >> (8 * e)) & 0xFFu));
        const float qf0 = (((float)q0 - centre) * unit) * sr;
        const int64_t col0 = c0 + e;
        if (ldlq.out_dec != nullptr) ldlq.out_dec[dec_row + col0] = qf0;
        if (ldlq.diff_out != nullptr) ldlq.diff_out[diff_row + col0] = __ldg(&ldlq.X_raw[x_row + col0]) - qf0;

        const uint8_t q1 = (uint8_t)(sc * (int)((cw1 >> (8 * e)) & 0xFFu));
        const float qf1 = (((float)q1 - centre) * unit) * sr;
        const int64_t col1 = c0 + 4 + e;
        if (ldlq.out_dec != nullptr) ldlq.out_dec[dec_row + col1] = qf1;
        if (ldlq.diff_out != nullptr) ldlq.diff_out[diff_row + col1] = __ldg(&ldlq.X_raw[x_row + col1]) - qf1;
    }
}

// ============================================================================
// Public Python API (matches fitq2_enc identically)
// ============================================================================

void encode_tiles_core(
    const float* x_ptr,
    torch::Device device,
    int64_t B,
    int64_t nsteps,
    int64_t K,
    int64_t starts,
    int64_t mode,
    int64_t V,
    int64_t L,
    int64_t kS_c,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t max_c,
    double centre,
    double unit,
    int64_t* states_out_ptr,
    int* stat_out_ptr,
    const V8LdlqIO& ldlq_in
) {
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device);

    c10::cuda::CUDAGuard device_guard(device);
    const int dev = device.index();
    const DevInfo dinfo = ensure_dev_info(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    int rolls[4];
    const int n_starts = fitq2_build_rolls(starts, nsteps, rolls);

    const Fitq2Cfg cfg = fitq2_make_cfg(mode, V, L, kS_c, f_bits, sc, delta, max_c, centre, unit);

    const bool fast_ok =
        (V == 8) && (L == 32) && (f_bits == 0) && (K <= 2048) &&
        ((mode == MODE_U4_V8 && kS_c == 8 && max_c == 15) ||
         (mode == MODE_Q2 && (kS_c == 10 || kS_c == 12) && max_c == 30));

    const int64_t total_work = B * n_starts;
    const bool use_512 = (K <= 1024) && (total_work <= 2LL * dinfo.sm_count);
    const bool use_256_q2_10 = (K <= 1024) && (!use_512) && (total_work <= 4LL * dinfo.sm_count);
    int ctas_per_sm = 4;
    if (mode == MODE_U4_V8) {
        ctas_per_sm = (K <= 1024) ? (use_512 ? dinfo.occ_fq1_1k_512 : dinfo.occ_fq1_1k) : dinfo.occ_fq1_2k;
    } else if (kS_c == 10) {
        ctas_per_sm = (K <= 1024) ? (use_512 ? dinfo.occ_fq1p25_1k_512 : (use_256_q2_10 ? dinfo.occ_fq1p25_1k_256 : dinfo.occ_fq1p25_1k)) : dinfo.occ_fq1p25_2k;
    } else {
        ctas_per_sm = (K <= 512)
            ? (use_512 ? dinfo.occ_fq1p5_512_512 : dinfo.occ_fq1p5_512)
            : ((K <= 1024) ? (use_512 ? dinfo.occ_fq1p5_1k_512 : dinfo.occ_fq1p5_1k) : dinfo.occ_fq1p5_2k);
    }
    if (ctas_per_sm < 1) ctas_per_sm = 1;
    const int grid_fast = (int)std::min<int64_t>(total_work, (int64_t)dinfo.sm_count * ctas_per_sm);
    const bool persistent = (total_work > grid_fast);

    const int64_t max_trans = K * (1LL << kS_c);
    const int fb_cap = (int)std::min<int64_t>(total_work, fast_ok ? 4LL : std::max<int64_t>(16LL, (256LL << 20) / std::max<int64_t>(1, max_trans * 8 + nsteps * K * 6)));
    const int fb_blocks = std::max(1, std::min<int>((int)total_work, fb_cap));

    const int64_t per_blk_words = (mode == MODE_U4_V8)
        ? LayV8<MODE_U4_V8, 8, 1024, 256>::pool_words_per_blk((int)K, (int)nsteps)
        : LayV8<MODE_Q2, 10, 1024, 128>::pool_words_per_blk((int)K, (int)nsteps);
    const int64_t fast_pool_words = fast_ok ? ((int64_t)grid_fast * per_blk_words) : 0LL;
    const int64_t fb_words_per_blk = (2LL * max_trans + nsteps * K + ((nsteps * K + 1LL) >> 1) + 4LL * V8_MAX_CAND + 4LL) & ~1LL;
    const int64_t pool_words = std::max<int64_t>(fast_pool_words, (int64_t)fb_blocks * fb_words_per_blk);

    V8Workspace ws_local;
    {
        std::lock_guard<std::mutex> lk(g_v8_mu);
        V8Workspace& ws = g_v8_ws[{dev, reinterpret_cast<uintptr_t>(stream)}];
        if (!ws.meta.defined() || ws.meta.numel() < 8) {
            ws.meta = torch::zeros({8}, opts_i32);
        }
        fitq2_ensure_1d(ws.retry_idx, total_work, opts_i32);
        fitq2_ensure_1d(ws.pool, pool_words, opts_i32);
        fitq2_ensure_1d(ws.st_all, total_work * nsteps, opts_i32);
        if (f_bits > 0) fitq2_ensure_1d(ws.fi_all, total_work * nsteps, opts_i32);
        if (n_starts > 1 || !fast_ok) {
            fitq2_ensure_1d(ws.mse_all, total_work, opts_f32);
            fitq2_ensure_1d(ws.stat_all, total_work, opts_i32);
        }
        ws_local = ws;
    }

    int* d_meta = ws_local.meta.data_ptr<int>();

    uint32_t* d_pool     = reinterpret_cast<uint32_t*>(ws_local.pool.data_ptr<int32_t>());
    uint32_t* d_st_all   = reinterpret_cast<uint32_t*>(ws_local.st_all.data_ptr<int32_t>());
    uint32_t* d_fi_all   = (f_bits > 0) ? reinterpret_cast<uint32_t*>(ws_local.fi_all.data_ptr<int32_t>()) : nullptr;
    float*    d_mse_all  = (n_starts > 1 || !fast_ok) ? ws_local.mse_all.data_ptr<float>() : nullptr;
    int*      d_stat_all = (n_starts > 1 || !fast_ok) ? ws_local.stat_all.data_ptr<int32_t>() : nullptr;

    V8LdlqIO ldlq_kern = ldlq_in;
    ldlq_kern.do_epilogue = (ldlq_in.enabled && n_starts == 1) ? 1 : 0;

    if (fast_ok) {
        V8FastIO io{};
        io.X = x_ptr;
        io.states_out = states_out_ptr;
        io.status_out = stat_out_ptr;
        io.st_all = d_st_all;
        io.mse_all = d_mse_all;
        io.stat_all = d_stat_all;
        io.pool = d_pool;
        io.meta = d_meta;
        io.retry_idx = ws_local.retry_idx.data_ptr<int>();
        for (int i = 0; i < 4; ++i) io.rolls[i] = rolls[i];
        io.B = (int)B;
        io.nsteps = (int)nsteps;
        io.K = (int)K;
        io.n_starts = n_starts;
        io.sc = (int)sc;
        io.centre = (float)centre;
        io.unit = (float)unit;
        io.tmul = (mode == MODE_U4_V8) ? 1.20f : ((kS_c == 10) ? 1.24f : 1.32f);
        io.persistent = persistent ? 1 : 0;
        io.ldlq = ldlq_kern;

        if (mode == MODE_U4_V8) {
            if (K <= 1024) {
                if (use_512) {
                    fitq2_v8_fast_kernel<MODE_U4_V8, 8, 1024, 512, 2>
                        <<<grid_fast, 512, LayV8<MODE_U4_V8, 8, 1024, 512>::total, stream>>>(io);
                } else {
                    fitq2_v8_fast_kernel<MODE_U4_V8, 8, 1024, 256, 4>
                        <<<grid_fast, 256, LayV8<MODE_U4_V8, 8, 1024, 256>::total, stream>>>(io);
                }
            } else {
                fitq2_v8_fast_kernel<MODE_U4_V8, 8, 2048, 128, 4>
                    <<<grid_fast, 128, LayV8<MODE_U4_V8, 8, 2048, 128>::total, stream>>>(io);
            }
        } else if (kS_c == 10) {
            if (K <= 1024) {
                if (use_512) {
                    fitq2_v8_fast_kernel<MODE_Q2, 10, 1024, 512, 2>
                        <<<grid_fast, 512, LayV8<MODE_Q2, 10, 1024, 512>::total, stream>>>(io);
                } else if (use_256_q2_10) {
                    fitq2_v8_fast_kernel<MODE_Q2, 10, 1024, 256, 4>
                        <<<grid_fast, 256, LayV8<MODE_Q2, 10, 1024, 256>::total, stream>>>(io);
                } else {
                    fitq2_v8_fast_kernel<MODE_Q2, 10, 1024, 128, 8>
                        <<<grid_fast, 128, LayV8<MODE_Q2, 10, 1024, 128>::total, stream>>>(io);
                }
            } else {
                fitq2_v8_fast_kernel<MODE_Q2, 10, 2048, 128, 4>
                    <<<grid_fast, 128, LayV8<MODE_Q2, 10, 2048, 128>::total, stream>>>(io);
            }
        } else {
            if (K <= 512) {
                if (use_512) {
                    fitq2_v8_fast_kernel<MODE_Q2, 12, 512, 512, 2>
                        <<<grid_fast, 512, LayV8<MODE_Q2, 12, 512, 512>::total, stream>>>(io);
                } else {
                    fitq2_v8_fast_kernel<MODE_Q2, 12, 512, 256, 4>
                        <<<grid_fast, 256, LayV8<MODE_Q2, 12, 512, 256>::total, stream>>>(io);
                }
            } else if (K <= 1024) {
                if (use_512) {
                    fitq2_v8_fast_kernel<MODE_Q2, 12, 1024, 512, 2>
                        <<<grid_fast, 512, LayV8<MODE_Q2, 12, 1024, 512>::total, stream>>>(io);
                } else {
                    fitq2_v8_fast_kernel<MODE_Q2, 12, 1024, 256, 4>
                        <<<grid_fast, 256, LayV8<MODE_Q2, 12, 1024, 256>::total, stream>>>(io);
                }
            } else {
                fitq2_v8_fast_kernel<MODE_Q2, 12, 2048, 128, 4>
                    <<<grid_fast, 128, LayV8<MODE_Q2, 12, 2048, 128>::total, stream>>>(io);
            }
        }
    }

    fitq2_v8_fallback_kernel<<<fb_blocks, FB_NT, fb_smem_bytes(), stream>>>(
        x_ptr, (int)B, (int)nsteps, (int)K, n_starts, (int)max_trans,
        rolls[0], rolls[1], rolls[2], rolls[3], cfg,
        fast_ok ? 0 : 1, d_meta, ws_local.retry_idx.data_ptr<int>(),
        d_pool, fb_words_per_blk,
        states_out_ptr, stat_out_ptr,
        d_st_all, d_fi_all, d_mse_all, d_stat_all,
        ldlq_kern
    );

    if (n_starts > 1) {
        const int m_blocks = ((int)B + 255) / 256;
        fitq2_v8_merge_starts_kernel<<<m_blocks, 256, 0, stream>>>(
            d_st_all, d_fi_all, d_mse_all, d_stat_all,
            (int)B, (int)nsteps, n_starts, (f_bits > 0),
            states_out_ptr, stat_out_ptr, ldlq_in
        );
        if (ldlq_in.enabled && (ldlq_in.out_dec != nullptr || ldlq_in.diff_out != nullptr)) {
            const int d_grid = (int)((B * 32 + 255) / 256);
            fitq2_v8_ldlq_decode_unscale_diff_kern<<<d_grid, 256, 0, stream>>>(
                states_out_ptr, ldlq_in, B, (int)mode, (int)sc, (float)centre, (float)unit);
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor> encode_tiles(
    at::Tensor X,
    int64_t K,
    int64_t starts,
    int64_t mode,
    int64_t V,
    int64_t L,
    int64_t kS_c,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t max_c,
    double centre,
    double unit
) {
    X = fitq2_validate_encode_tiles(
        X, K, starts, mode, V, L, kS_c, f_bits, max_c,
        /*expected_V=*/0, /*max_c_limit=*/255, /*check_work_limit=*/true,
        "fitq2_v8_fused.encode_tiles"
    );
    const int64_t B = X.size(0);
    const int64_t nsteps = X.size(1);

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());

    at::Tensor best_states = torch::empty({B, nsteps}, opts_i64);
    at::Tensor best_stat = torch::zeros({B}, opts_i32);
    if (B == 0) return {best_states, best_stat};

    V8LdlqIO ldlq{};
    encode_tiles_core(
        X.data_ptr<float>(), X.device(), B, nsteps, K, starts, mode, V, L, kS_c,
        f_bits, sc, delta, max_c, centre, unit,
        best_states.data_ptr<int64_t>(), best_stat.data_ptr<int>(), ldlq);
    return {best_states, best_stat};
}

std::tuple<at::Tensor, at::Tensor> encode_tiles_ldlq_strided(
    at::Tensor X_raw,
    at::Tensor s_row,
    int64_t K,
    int64_t starts,
    int64_t mode,
    int64_t V,
    int64_t L,
    int64_t kS_c,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t max_c,
    double centre,
    double unit,
    c10::optional<at::Tensor> out_dec,
    c10::optional<at::Tensor> diff_out,
    c10::optional<at::Tensor> status_acc,
    c10::optional<at::Tensor> out_states
) {
    const char* tag = "fitq2_v8_fused.encode_tiles_ldlq_strided";
    TORCH_CHECK(X_raw.is_cuda() && X_raw.dtype() == torch::kFloat32 &&
                (X_raw.dim() == 2 || X_raw.dim() == 3),
                tag, ": X_raw must be CUDA float32 [M, 16] or [B_exp, m, 16]");
    TORCH_CHECK(V == 8 && L == 32 && f_bits == 0, tag, ": requires V == 8, L == 32, f_bits == 0");
    TORCH_CHECK(fitq2_is_valid_mode_v(mode, V), tag, ": invalid (mode, V) combination");
    TORCH_CHECK(K >= 1 && K <= FITQ2_MAX_K, tag, ": K must be in 1..2048");
    TORCH_CHECK(kS_c >= 1 && kS_c <= 12, tag, ": kS_c must be in 1..12");
    TORCH_CHECK(max_c >= 0 && max_c <= 255, tag, ": max_c out of range");
    TORCH_CHECK(starts == 1 || starts == 2 || starts == 4, tag, ": starts must be 1, 2, or 4");

    const bool is_3d = (X_raw.dim() == 3);
    const int64_t B_exp = is_3d ? X_raw.size(0) : 1;
    const int64_t m_rows = is_3d ? X_raw.size(1) : X_raw.size(0);
    const int64_t cols = is_3d ? X_raw.size(2) : X_raw.size(1);
    TORCH_CHECK(cols == 16 && (m_rows % 16) == 0,
                tag, ": X_raw last dim must be 16 and row dim divisible by 16");
    const int64_t tiles_per_exp = m_rows >> 4;
    const int64_t B = B_exp * tiles_per_exp;
    TORCH_CHECK(B <= ((int64_t)INT32_MAX - 65536LL) / starts,
                tag, ": B * starts exceeds int32 persistent work counter limit");

    at::Tensor X_use = (X_raw.stride(is_3d ? 2 : 1) == 1) ? X_raw : X_raw.contiguous();
    V8LdlqIO ldlq{};
    ldlq.enabled = 1;
    ldlq.tiles_per_exp = is_3d ? (int)tiles_per_exp : 0;
    ldlq.X_raw = X_use.data_ptr<float>();
    ldlq.x_row_stride = X_use.stride(is_3d ? 1 : 0);
    ldlq.x_batch_stride = is_3d ? X_use.stride(0) : 0;

    TORCH_CHECK(s_row.is_cuda() && s_row.device() == X_raw.device() && s_row.dtype() == torch::kFloat32,
                tag, ": s_row must be CUDA float32 on same device");
    at::Tensor sr_use;
    if (is_3d && s_row.dim() == 3 && s_row.size(0) == B_exp && s_row.size(1) == m_rows && s_row.size(2) == 1) {
        sr_use = s_row;
        ldlq.s_batch_stride = sr_use.stride(0);
        ldlq.s_row_stride = sr_use.stride(1);
    } else if (is_3d && s_row.dim() == 2 && s_row.size(0) == B_exp && s_row.size(1) == m_rows) {
        sr_use = s_row;
        ldlq.s_batch_stride = sr_use.stride(0);
        ldlq.s_row_stride = sr_use.stride(1);
    } else if (!is_3d && s_row.dim() == 2 && s_row.size(0) == m_rows && s_row.size(1) == 1) {
        sr_use = s_row;
        ldlq.s_row_stride = sr_use.stride(0);
        ldlq.s_batch_stride = 0;
    } else if (!is_3d && s_row.dim() == 1 && s_row.size(0) == m_rows) {
        sr_use = s_row;
        ldlq.s_row_stride = sr_use.stride(0);
        ldlq.s_batch_stride = 0;
    } else {
        sr_use = s_row.reshape({B_exp * m_rows}).contiguous();
        ldlq.s_row_stride = 1;
        ldlq.s_batch_stride = m_rows;
    }
    ldlq.s_row = sr_use.data_ptr<float>();

    if (out_dec.has_value()) {
        TORCH_CHECK(out_dec->is_cuda() && out_dec->device() == X_raw.device() &&
                    out_dec->dtype() == torch::kFloat32 && out_dec->dim() == X_raw.dim() &&
                    out_dec->sizes() == X_raw.sizes() && out_dec->stride(is_3d ? 2 : 1) == 1,
                    tag, ": out_dec must match X_raw shape/device with stride(-1)==1");
        ldlq.out_dec = out_dec->data_ptr<float>();
        ldlq.dec_row_stride = out_dec->stride(is_3d ? 1 : 0);
        ldlq.dec_batch_stride = is_3d ? out_dec->stride(0) : 0;
    }
    if (diff_out.has_value()) {
        TORCH_CHECK(diff_out->is_cuda() && diff_out->device() == X_raw.device() &&
                    diff_out->dtype() == torch::kFloat32 && diff_out->dim() == X_raw.dim() &&
                    diff_out->sizes() == X_raw.sizes() && diff_out->stride(is_3d ? 2 : 1) == 1,
                    tag, ": diff_out must match X_raw shape/device with stride(-1)==1");
        ldlq.diff_out = diff_out->data_ptr<float>();
        ldlq.diff_row_stride = diff_out->stride(is_3d ? 1 : 0);
        ldlq.diff_batch_stride = is_3d ? diff_out->stride(0) : 0;
    }
    if (status_acc.has_value()) {
        TORCH_CHECK(status_acc->is_cuda() && status_acc->device() == X_raw.device() &&
                    status_acc->dtype() == torch::kInt32 && status_acc->numel() == 1 &&
                    status_acc->is_contiguous(),
                    tag, ": status_acc must be CUDA int32[1]");
        ldlq.status_acc = status_acc->data_ptr<int32_t>();
    }

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X_raw.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X_raw.device());
    at::Tensor best_states;
    if (out_states.has_value()) {
        if (is_3d) {
            TORCH_CHECK(out_states->is_cuda() && out_states->device() == X_raw.device() &&
                        out_states->dtype() == torch::kInt64 && out_states->dim() == 3 &&
                        out_states->size(0) == B_exp && out_states->size(1) == tiles_per_exp &&
                        out_states->size(2) == 32 && out_states->stride(2) == 1,
                        tag, ": out_states must be CUDA int64 [B_exp, m//16, 32] with stride(2)==1");
            ldlq.st_batch_stride = out_states->stride(0);
            ldlq.st_tile_stride = out_states->stride(1);
        } else {
            TORCH_CHECK(out_states->is_cuda() && out_states->device() == X_raw.device() &&
                        out_states->dtype() == torch::kInt64 && out_states->dim() == 2 &&
                        out_states->size(0) == B && out_states->size(1) == 32 &&
                        out_states->stride(1) == 1,
                        tag, ": out_states must be CUDA int64 [B, 32] with stride(1)==1");
            ldlq.st_tile_stride = out_states->stride(0);
            ldlq.st_batch_stride = 0;
        }
        best_states = *out_states;
    } else {
        if (is_3d) {
            best_states = torch::empty({B_exp, tiles_per_exp, 32}, opts_i64);
            ldlq.st_batch_stride = tiles_per_exp * 32;
            ldlq.st_tile_stride = 32;
        } else {
            best_states = torch::empty({B, 32}, opts_i64);
            ldlq.st_tile_stride = 32;
            ldlq.st_batch_stride = 0;
        }
    }

    if (B == 0) {
        at::Tensor empty_stat = (ldlq.status_acc != nullptr) ? *status_acc : torch::zeros({0}, opts_i32);
        return {best_states, empty_stat};
    }

    at::Tensor status_ret = (ldlq.status_acc != nullptr) ? *status_acc : torch::zeros({B}, opts_i32);
    int* stat_write_p = (ldlq.status_acc != nullptr) ? nullptr : status_ret.data_ptr<int32_t>();

    encode_tiles_core(
        nullptr, X_raw.device(), B, 32, K, starts, mode, V, L, kS_c,
        f_bits, sc, delta, max_c, centre, unit,
        best_states.data_ptr<int64_t>(), stat_write_p, ldlq);
    return {best_states, status_ret};
}

std::tuple<at::Tensor, at::Tensor> encode_tiles_ldlq(
    at::Tensor X_raw,
    at::Tensor s_row,
    int64_t K,
    int64_t starts,
    int64_t mode,
    int64_t V,
    int64_t L,
    int64_t kS_c,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t max_c,
    double centre,
    double unit,
    c10::optional<at::Tensor> out_dec,
    c10::optional<at::Tensor> diff_out,
    c10::optional<at::Tensor> status_acc
) {
    TORCH_CHECK(X_raw.dim() == 2, "fitq2_v8_fused.encode_tiles_ldlq: X_raw must be CUDA float32 [M, 16]");
    return encode_tiles_ldlq_strided(
        X_raw, s_row, K, starts, mode, V, L, kS_c, f_bits, sc, delta, max_c, centre, unit,
        out_dec, diff_out, status_acc, c10::nullopt);
}

at::Tensor decode(
    at::Tensor states,
    int64_t par0,
    int64_t mode,
    int64_t V,
    int64_t f_bits,
    int64_t sc,
    int64_t delta
) {
    states = fitq2_validate_decode_args(states, mode, V, f_bits, "fitq2_v8_fused.decode");
    const int64_t nsteps = states.size(-1);
    const int64_t N_seq = states.numel() / std::max<int64_t>(1, nsteps);

    std::vector<int64_t> out_shape(states.sizes().begin(), states.sizes().end());
    out_shape.push_back(V);
    at::Tensor q_out = torch::empty(out_shape, torch::TensorOptions().dtype(torch::kUInt8).device(states.device()));
    if (states.numel() == 0) return q_out;

    const Fitq2Cfg cfg = fitq2_make_cfg(mode, V, 0, 0, f_bits, sc, delta, 0, 0.0, 0.0);

    c10::cuda::CUDAGuard device_guard(states.device());
    const int64_t total = N_seq * nsteps;
    const int64_t grid = (total + 255) / 256;
    TORCH_CHECK(grid <= INT32_MAX, "fitq2_v8_fused.decode: grid exceeds 32-bit block count");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(states.get_device());
    fitq2_decode_kern<0><<<(int)grid, 256, 0, stream>>>(
        states.data_ptr<int64_t>(), total, nsteps, (int)par0, cfg, q_out.data_ptr<uint8_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return q_out;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode_tiles", &encode_tiles, "FITQ 2.0-dev Family B (V=8) fused tail-biting Viterbi encoder");
    m.def("encode_tiles_ldlq", &encode_tiles_ldlq,
          "Fused row-major 16x16 LDLQ scale/encode/dequant/diff FITQ 2.0-dev V=8 encoder",
          py::arg("X_raw"), py::arg("s_row"), py::arg("K"), py::arg("starts"),
          py::arg("mode"), py::arg("V"), py::arg("L"), py::arg("kS_c"),
          py::arg("f_bits"), py::arg("sc"), py::arg("delta"), py::arg("max_c"),
          py::arg("centre"), py::arg("unit"),
          py::arg("out_dec") = c10::nullopt, py::arg("diff_out") = c10::nullopt,
          py::arg("status_acc") = c10::nullopt);
    m.def("encode_tiles_ldlq_strided", &encode_tiles_ldlq_strided,
          "Fused 2D/3D strided 16x16 LDLQ scale/encode/dequant/diff FITQ 2.0-dev V=8 encoder",
          py::arg("X_raw"), py::arg("s_row"), py::arg("K"), py::arg("starts"),
          py::arg("mode"), py::arg("V"), py::arg("L"), py::arg("kS_c"),
          py::arg("f_bits"), py::arg("sc"), py::arg("delta"), py::arg("max_c"),
          py::arg("centre"), py::arg("unit"),
          py::arg("out_dec") = c10::nullopt, py::arg("diff_out") = c10::nullopt,
          py::arg("status_acc") = c10::nullopt, py::arg("out_states") = c10::nullopt);
    m.def("decode", &decode, "FITQ 2.0-dev u8 decoder");
    m.def("clear_workspace", &clear_workspace, "Release cached device workspace buffers");
}
