// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// Search kernels of fitq2_v8_fused.cu (fq1, fq1p25, fq1p5) for sm_120 / sm_121. That file includes this one in the place of
// its own search kernels when build.py compiles for those two; the fallback and merge kernels, the LDLQ wrapper and the host
// code are shared. The states are the same bit for bit.

#pragma once

// ============================================================================
// Zero-Clamping Exact Dot-Product DP4A Screens (q in [-127..128], 100% sound)
// ============================================================================

// MODE_U4_V8 (S=8, q in [-127..128], p0 = -q_lo, p1 = -q_hi):
// (8*c - q)^2 = 16*(4*c.c + c.(-q)) + sum(q^2) -> 4 IDP.4A + 1 IMAD, exact S=8 zero-clamp +/-16 sigma!
__device__ __forceinline__ int v8_dp4a_u4(
    uint32_t r0, uint32_t p0, uint32_t p1, int neg_thr) {
    const uint32_t lo = r0 & 0x0F0F0F0Fu;
    const uint32_t hi = (r0 >> 4) & 0x0F0F0F0Fu;
    const int sq0 = v8_dp4a_s8(lo, lo, 0);
    const int sq  = v8_dp4a_s8(hi, hi, sq0);
    const int dt0 = v8_dp4a_s8(lo, p0, neg_thr);
    const int dt  = v8_dp4a_s8(hi, p1, dt0);
    return sq * 4 + dt;
}

// MODE_Q2 V=8 1-Stage Full 8-Value (S=2, q in [-127..128], nq = -q): 10 inst/cand, ZERO filt32!
__device__ __forceinline__ int v8_dp4a_q2(
    uint32_t r0, uint32_t r1, uint32_t nq0, uint32_t nq1, int neg_thr) {
    const uint32_t c0 = r0 - 15u * ((r0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t c1 = r1 - 15u * ((r1 >> 4) & 0x0F0F0F0Fu);
    int acc = v8_dp4a_s8(c0, c0, neg_thr);
    acc = v8_dp4a_s8(c0, nq0, acc);
    acc = v8_dp4a_s8(c1, c1, acc);
    return v8_dp4a_s8(c1, nq1, acc);
}

// MODE_Q2 V=8 1-Half (S=2, q in [-127..128], nq = -q in [-128..127]):
// (2*c - q)^2 = 4*(c.c + c.nq) + sum(q^2) -> 7 SASS inst/cand on SM121!
__device__ __forceinline__ int v8_dp4a_q2_1h(uint32_t rA, uint32_t nqA, int acc) {
    const uint32_t cA = rA - 15u * ((rA >> 4) & 0x0F0F0F0Fu);
    acc = v8_dp4a_s8(cA, cA, acc);
    return v8_dp4a_s8(cA, nqA, acc);
}

// MODE_Q2 V=8 Stage-1 with packed Byte-0 q_sqrt (q_sqrt^2 <= qo) & zeroed Byte-0 in nqA_m:
// Eliminates surv_qo SMEM array, LDS.64, unpack, and neg_thr1 + qo IADD3 (-31% inst/cand in fq1p5 use_surv)!
__device__ __forceinline__ int v8_dp4a_q2_1h_s1(uint32_t rA, uint32_t nqA_m, int acc) {
    const uint32_t cA = rA - 15u * ((rA >> 4) & 0x0F0F0F00u);
    int out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(cA), "r"(cA), "r"(acc));
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(cA), "r"(nqA_m), "r"(out));
    return out;
}

// ============================================================================
// Fast V=8 Kernel Shared Memory Layout & State (NT = 256, 4 CTAs/SM = 1024 thr/SM!)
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
};

template <>
struct V8Traits<MODE_Q2> {
    static constexpr int CMAX = 30;
    static constexpr int NC = 31;
    static constexpr int CSTRIDE = 31;
    static constexpr int S_SCALE = 2;
    static constexpr float H_NORM = 1.0f / 256.0f;
};

struct V8FastIO {
    const float* X;          // [B, nsteps, 8]
    int64_t* states_out;     // [B, nsteps] (used directly when n_starts == 1)
    int* status_out;         // [B]         (used directly when n_starts == 1)
    uint32_t* st_all;        // [B * n_starts * nsteps] (when n_starts > 1)
    float* mse_all;          // [B * n_starts]          (when n_starts > 1)
    int* stat_all;           // [B * n_starts]          (when n_starts > 1)
    uint32_t* pool;          // per-CTA workspace pool
    int* tile_ctr;           // [1] dynamic work counter
    int* retry_cnt;          // [1] count of fallback work items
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
};

template <int MODE>
struct alignas(16) FixedV8 {
    static constexpr int CSTRIDE = V8Traits<MODE>::CSTRIDE;

    // Per-CTA pointers + 8-byte cut (64 B, 16-byte aligned)
    const float* x_tile;
    uint32_t* bt_tile;
    uint2* buf_raw_ptr;
    uint2* buf_uniq_ptr;      // (cost_u32, g_next)
    uint16_t* buf_uniq_jb_ptr;// parent slot jb for direct-scatter select_beam
    uint32_t* ht_tie_ptr;
    uint16_t* surv_sym_ptr;   // fq1p5 (KSC==12): L2-resident surviving sym table (read only on hits)
    uint32_t* bM_bak_ptr;     // 16B-aligned backup of [o_bM .. o_after_ro) for retry restore
    unsigned long long cut;

    // Exact squared error table: 512 B (U4_V8) or 1024 B (Q2)
    float tab_err[8][CSTRIDE];

    // Per-lane minima & e04 chunk bounds
    float emin[8];
    float emin_other7_rd[8];
    float e04_c8[8];
    float mu_ex[8];
    float min_e1_raw[16];     // fq1p5 exact 12-bit prefix min_{c in [lo1..lo1+15]} tab_err[1][c]
    float min_e5_raw[16];     // fq1p5 exact 12-bit prefix min_{c in [lo5..lo5+15]} tab_err[5][c]
    float emin_other6_rd;
    float emin_all;

    // Step geometry & hash constants
    uint32_t cur_K0p, cur_K0p8, cur_K1p, cur_K1p8, cur_step_Ks1;
    uint32_t forced_low, forced_lo_mask, forced_hi_base;

    // Zero-clamping exact dot-product DP4A screen parameters (100% sound directed-rounding FP32, 0 FP64!)
    float dp_k_f;             // S_SCALE^2 / eff_u^2
    float dp_k4_lo;           // <= 0.25 * dp_k_f (Q2) or <= 0.0625 * dp_k_f (U4)
    float dp_c1_hi;           // Stage-1 3-lane bound constant relative to Mmin (Q2)
    float dp_c12_hi;          // Full 8-value bound constant relative to Mmin
    float emin_other5_rd;     // <= sum_{v not in Stage-1 3-lane set} emin[v] (Q2)
    uint32_t dp_nq0, dp_nq1;  // packed int8 (-q_v) bytes for halves 0 and 1
    int dp_sum_q2_h0, dp_sum_q2_h1;
    int dp_sum_q2_h0_3, dp_sum_q2_h1_3;

    // Beam & predictor scalars (32-bit atomic targets kept as int/uint32_t)
    float Mmin, Mspan, T, D, base, T_lo, T_hi;
    float rho, cal, next_rho, next_cal, step_rho, step_cal;
    float cur_ptarget;
    int n_surv, cnt, next, ecur, has_tie, bad_nf, bad_x;
    int work_idx, tile_b;
    uint32_t dhist_lo, o_state, anc_min, anc_max, umin, umax, umin_raw, umax_raw, umax_sel;
    int p_cnt[16];
    uint16_t p_pref[18];
    uint16_t bkt_off[34];     // 32-bucket counting sort offsets for fq1p5 e0415 prefix pruning
    int16_t dp_qv[8];         // signed q_v in [-127..128]
    int16_t cur_n_lo, cur_n_hi, cur_ns, Kcur, nraw, eb, prev_acc, m_eb, besti;
    int8_t cur_ph, cur_c_bits, cur_c_lo, cur_c_hi, cur_all_fit, use_surv;
    int8_t dp_use_half1, dp4a_ok, dp_use, dp_impossible;
    int8_t attempt, flag, fail, tile_ok, p_ovf, uniq_in_smem;
    int8_t pass_is2, pass_roll, step_t, mid_step, pred_start_try;
    int8_t hist_valid, dhist_sh, start_s, bM_saved, bM_clobbered;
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
    static constexpr int P_CAP = 1024;                      // 1024/part (zero overflow even on fq1p5 t=30!)
    static constexpr int P_STRIDE = P_CAP + 16;             // 1040: coprime to L2 cache sets
    static constexpr int BUF_RAW = NP * P_STRIDE;           // 16640 uint2 (only [0..p_cnt[p]-1] touched in L2!)
    static constexpr int BUF_UNIQ = 8192;                   // matches fq1p5 t=30 Kcur*ns=8192 exact_small_step
    static constexpr int R_DEDUP = (NT == 512) ? 2 : 3;     // reg-packed (0 extra spills!): M_MAX=768 @ NT=256!
    static constexpr int M_MAX = R_DEDUP * NT;              // 1024 (NT=512), 768 (NT=256), 384 (NT=128)
    // Exact power-of-2 HT_N via bG/bM split + OVERLAY_BM_HT: 2048 (LF<=0.375, >>21, &2047) on NT>=256, 1024 on NT=128!
    static constexpr int HT_N = (NT >= 256) ? 2048 : 1024;
    static constexpr int HT_SHIFT = (HT_N == 2048) ? 21 : 22;
    static constexpr uint32_t HT_MASK = (uint32_t)(HT_N - 1);
    static constexpr int Q_FLUSH = 64;
    static constexpr int Q_PER_WARP = 96;
    static constexpr int CMAX = V8Traits<MODE>::CMAX;
    static constexpr int NC = V8Traits<MODE>::NC;
    static constexpr int S_SCALE = V8Traits<MODE>::S_SCALE;
    static constexpr bool TWO_WORD_ROSC = (MODE == MODE_Q2 && KSC == 10);
    // fq1p5 (KSC==12): surv_sc packs Byte-0 q_sqrt (zero surv_qo!) -> MAX_SURV=3504 (KM<=512) / 2472 (KM=1024) at 4 CTAs/SM!
    static constexpr int MAX_SURV = (MODE == MODE_Q2 && KSC == 12)
        ? ((KM <= 512) ? 3504 : ((KM <= 1024) ? 2472 : 0))
        : 0;
    static constexpr int BM_BAK_MAX_WORDS = 3072;

    static constexpr int64_t pool_words_per_blk(int K, int nsteps) {
        return (int64_t)nsteps * (int64_t)K + 16LL
             + (int64_t)(2 * BUF_RAW + 2 * BUF_UNIQ + ((BUF_UNIQ + 1) / 2) + 2048 + ((KSC == 12) ? 2048 : 0) + BM_BAK_MAX_WORDS);
    }

    static constexpr int up(int o) { return (o + 15) & ~15; }

    // Split bG / bM: bG persists untouched; [o_bM .. o_after_ro) backed up to bM_bak_ptr once/step and overlaid by HT!
    static constexpr int o_bG       = up((int)sizeof(FixedV8<MODE>));
    static constexpr int o_bM       = up(o_bG + KM * 4);
    static constexpr int o_scratch  = up(o_bM + KM * 4);

    // Overlay A (eval): ro[256] + e04s[256] + ro_sc[260] (uint2 for fq1p25 1-stage, uint32_t for fq1/fq1p5)
    static constexpr int ROSC_N     = 260;
    static constexpr int o_ro       = o_scratch;                                    //  256 B (uint8_t[256])
    static constexpr int o_e04s     = up(o_ro + 256);                               // 1024 B (float[256])
    static constexpr int o_ro_sc    = up(o_e04s + 256 * 4);                         // 2080 B (fq1p25) / 1040 B (fq1/fq1p5)
    static constexpr int o_after_ro = up(o_ro_sc + ROSC_N * (TWO_WORD_ROSC ? 8 : 4));
    static constexpr int SLAB_U4    = (o_after_ro - o_bM) / 16;
    static_assert((o_after_ro - o_bM) % 16 == 0, "backup slab must be 16B aligned");
    static_assert(SLAB_U4 * 4 <= BM_BAK_MAX_WORDS, "bM_bak_ptr must fit [o_bM..o_after_ro)");

    // Prepare transient (after o_after_ro)
    static constexpr int o_sort_k   = o_after_ro;                                   // 1024 B (4w) / 2048 B (8w)
    static constexpr int o_pred_H   = o_sort_k + ((NT >= 256) ? 512 : 256) * 4;
    static constexpr int o_conv     = up(o_pred_H + 9 * 32 * 4);                    // 1024 B (f32[8*32])
    static constexpr int sz_prep    = up(o_conv + 8 * 32 * 4) - o_scratch;

    // Eval transient: normal path uses o_qlow at o_after_ro; fq1p5 use_surv overlays surv_sc onto o_ro_sc!
    static constexpr int o_qlow     = o_after_ro;
    static constexpr int o_surv_sc  = (MAX_SURV > 0) ? o_ro_sc : o_after_ro;
    static constexpr int o_qlow_surv = (MAX_SURV > 0) ? up(o_surv_sc + MAX_SURV * 4) : o_qlow;
    static constexpr int end_eval_1 = up(o_qlow + NW * Q_PER_WARP * 4);
    static constexpr int end_eval_2 = up(o_qlow_surv + NW * Q_PER_WARP * 4);
    static constexpr int end_eval_grp =
        (MODE == MODE_Q2 && KSC == 12 && KM == 512 && (NT == 256 || NT == 512))
        ? up(o_qlow + NW * Q_PER_WARP * 4 + NW * 64 * 2 + KM * 2 + 32 * 4 + 512 * 4)
        : end_eval_1;
    static constexpr int end_eval_m = (end_eval_1 > end_eval_2) ? end_eval_1 : end_eval_2;
    static constexpr int sz_eval    = ((end_eval_m > end_eval_grp) ? end_eval_m : end_eval_grp) - o_scratch;

    // Overlay B (select_beam: sel_off first so s_jb[KM] overlays dead hist/edge/wsum during Step 4 for 100%-coalesced bt emit!):
    static constexpr int o_sel_off  = o_scratch;
    static constexpr int o_hist     = o_sel_off + V8_NBIN_SEL * 4;
    static constexpr int o_edge     = o_hist + V8_NBIN_SEL * 4;
    static constexpr int o_wsum     = o_edge + 64 * 8;
    static constexpr int end_sel    = up(o_wsum + 64);
    static constexpr int o_sjb      = o_hist;
    static constexpr int end_sjb    = up(o_sjb + KM * 2);
    static constexpr int sz_sel     = ((end_sel > end_sjb) ? end_sel : end_sjb) - o_scratch;

    // Pure-SMEM dedup starting at o_bM + fused 512-bin select histogram (disjoint from Overlay B!)
    static constexpr int o_ht_u     = o_bM;
    static constexpr int o_ht_uc    = o_ht_u + HT_N * 4;
    static constexpr int o_dhist_raw = o_ht_uc + HT_N * 4;
    static constexpr int o_dhist    = (o_dhist_raw > end_sel) ? o_dhist_raw : end_sel;
    static constexpr int sz_dedup   = up(o_dhist + V8_NBIN_SEL * 4) - o_scratch;
    static_assert(o_wsum + 64 <= o_dhist, "dhist must not overlap select_beam buffers");

    static constexpr int sz_ovl_1   = (sz_prep > sz_eval) ? sz_prep : sz_eval;
    static constexpr int sz_ovl_2   = (sz_ovl_1 > sz_dedup) ? sz_ovl_1 : sz_dedup;
    static constexpr int sz_ovl     = (sz_ovl_2 > sz_sel) ? sz_ovl_2 : sz_sel;
    static constexpr int total      = up(o_scratch + sz_ovl);

    static __device__ __forceinline__ FixedV8<MODE>* F() { return reinterpret_cast<FixedV8<MODE>*>(g_v8_smem); }
    static __device__ __forceinline__ uint32_t* bG() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_bG); }
    static __device__ __forceinline__ uint32_t* bM() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_bM); }
    static __device__ __forceinline__ float* e04s() { return reinterpret_cast<float*>(g_v8_smem + o_e04s); }
    static __device__ __forceinline__ uint32_t* ro_sc() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_ro_sc); }
    static __device__ __forceinline__ uint2* ro_sc2() { return reinterpret_cast<uint2*>(g_v8_smem + o_ro_sc); }
    static __device__ __forceinline__ uint8_t* ro() { return reinterpret_cast<uint8_t*>(g_v8_smem + o_ro); }
    static __device__ __forceinline__ uint32_t* surv_sc() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_surv_sc); }
    static __device__ __forceinline__ uint32_t* sort_k() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_sort_k); }
    static __device__ __forceinline__ int* pred_H() { return reinterpret_cast<int*>(g_v8_smem + o_pred_H); }
    static __device__ __forceinline__ float* conv_buf() { return reinterpret_cast<float*>(g_v8_smem + o_conv); }
    static __device__ __forceinline__ uint32_t* qlow_base() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_qlow); }
    static __device__ __forceinline__ uint32_t* qlow_surv_base() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_qlow_surv); }
    static __device__ __forceinline__ uint32_t* ht_u() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_ht_u); }
    static __device__ __forceinline__ uint32_t* ht_uc() { return reinterpret_cast<uint32_t*>(g_v8_smem + o_ht_uc); }
    static __device__ __forceinline__ int* dhist() { return reinterpret_cast<int*>(g_v8_smem + o_dhist); }
    static __device__ __forceinline__ int* hist() { return reinterpret_cast<int*>(g_v8_smem + o_hist); }
    static __device__ __forceinline__ unsigned long long* edge_buf() { return reinterpret_cast<unsigned long long*>(g_v8_smem + o_edge); }
    static __device__ __forceinline__ int* wsum() { return reinterpret_cast<int*>(g_v8_smem + o_wsum); }
    static __device__ __forceinline__ int* sel_off() { return reinterpret_cast<int*>(g_v8_smem + o_sel_off); }
    static __device__ __forceinline__ uint16_t* s_jb() { return reinterpret_cast<uint16_t*>(g_v8_smem + o_sjb); }
    static __device__ __forceinline__ uint64_t* wbest() { return reinterpret_cast<uint64_t*>(g_v8_smem + o_scratch); }
};

// Verify occupancy SMEM limits on 100 KiB GB10 SM121 (4 CTAs/SM <= 24,320 B)!
static_assert(LayV8<MODE_U4_V8, 8, 1024, 256>::total <= 24320, "fq1 KM=1024 NT=256 must fit 4 CTAs/SM on SM121");
static_assert(LayV8<MODE_U4_V8, 8, 1024, 512>::total <= 32768, "fq1 KM=1024 NT=512 must fit 2 CTAs/SM");
static_assert(LayV8<MODE_Q2, 10, 1024, 128>::total <= 20864, "fq1p25 KM=1024 NT=128 must fit 8 CTAs/SM on sm_80");
static_assert(LayV8<MODE_Q2, 10, 1024, 256>::total <= 24320, "fq1p25 KM=1024 NT=256 must fit 4 CTAs/SM on SM121");
static_assert(LayV8<MODE_Q2, 10, 1024, 512>::total <= 32768, "fq1p25 KM=1024 NT=512 must fit 2 CTAs/SM");
static_assert(LayV8<MODE_Q2, 12, 512, 256>::total <= 24320, "fq1p5 KM=512 NT=256 must fit 4 CTAs/SM on SM121");
static_assert(LayV8<MODE_Q2, 12, 512, 512>::total <= 32768, "fq1p5 KM=512 NT=512 must fit 2 CTAs/SM");
static_assert(LayV8<MODE_Q2, 12, 1024, 256>::total <= 24320, "fq1p5 KM=1024 NT=256 must fit 4 CTAs/SM on SM121");
static_assert(LayV8<MODE_Q2, 12, 1024, 512>::total <= 32768, "fq1p5 KM=1024 NT=512 must fit 2 CTAs/SM");

// ============================================================================
// Sound per-T 8-lane DP4A slack in directed-rounding FP32 (0 FP64 on SM121!)
// ============================================================================

template <int MODE>
__device__ __forceinline__ void v8_compute_dp_slack_warp(FixedV8<MODE>* const F, float T, int lane) {
    constexpr int CMAX = V8Traits<MODE>::CMAX;
    constexpr int S = V8Traits<MODE>::S_SCALE;
    if (!F->dp4a_ok || !(T < 1e12f)) {
        if (lane == 0) { F->dp_use = 0; F->dp_impossible = 0; }
        return;
    }
    const float T_safe = __fmul_ru(T, 1.00001f);
    const float dTM_hi = __fsub_ru(T_safe, F->Mmin);
    const float K_f = F->dp_k_f;

    float slack_h0 = 0.0f, slack_h0_3 = 0.0f;
    float slack_h1 = 0.0f, slack_h1_3 = 0.0f;
    bool impossible = false;

    if constexpr (MODE == MODE_U4_V8) {
        const int half = lane >> 4;
        const int c = lane & 15;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int v = p * 2 + half;
            const float e_lim_v = __fsub_ru(dTM_hi, F->emin_other7_rd[v]);
            const int qv = F->dp_qv[v];
            float smax = -1e30f;
            const float ev = F->tab_err[v][c];
            if (ev <= e_lim_v) {
                const int d = S * c - qv;
                smax = __fsub_ru((float)(d * d), __fmul_rd(K_f, ev));
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                smax = fmaxf(smax, __shfl_xor_sync(V8_FULL, smax, off));
            }
            const float s0 = __shfl_sync(V8_FULL, smax, 0);
            const float s1 = __shfl_sync(V8_FULL, smax, 16);
            if (s0 < -1e20f || s1 < -1e20f) {
                impossible = true;
            } else if (p == 0) {
                slack_h0 = __fadd_ru(slack_h0, __fadd_ru(s0, s1));
                slack_h0_3 = __fadd_ru(slack_h0_3, s1);
            } else if (p == 1) {
                const float s01 = __fadd_ru(s0, s1);
                slack_h0 = __fadd_ru(slack_h0, s01);
                slack_h0_3 = __fadd_ru(slack_h0_3, s01);
            } else if (p == 2) {
                slack_h1 = __fadd_ru(slack_h1, __fadd_ru(s0, s1));
                slack_h1_3 = __fadd_ru(slack_h1_3, s1);
            } else {
                const float s01 = __fadd_ru(s0, s1);
                slack_h1 = __fadd_ru(slack_h1, s01);
                slack_h1_3 = __fadd_ru(slack_h1_3, s01);
            }
        }
    } else {
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float e_lim_v = __fsub_ru(dTM_hi, F->emin_other7_rd[v]);
            const int qv = F->dp_qv[v];
            float smax = -1e30f;
            if (lane <= CMAX) {
                const float ev = F->tab_err[v][lane];
                if (ev <= e_lim_v) {
                    const int d = S * lane - qv;
                    smax = __fsub_ru((float)(d * d), __fmul_rd(K_f, ev));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                smax = fmaxf(smax, __shfl_xor_sync(V8_FULL, smax, off));
            }
            if (smax < -1e20f) {
                impossible = true;
            } else if (v < 4) {
                slack_h0 = __fadd_ru(slack_h0, smax);
                if (v > 0) slack_h0_3 = __fadd_ru(slack_h0_3, smax);
            } else {
                slack_h1 = __fadd_ru(slack_h1, smax);
                if (v > 4) slack_h1_3 = __fadd_ru(slack_h1_3, smax);
            }
        }
    }
    if (lane == 0) {
        if (impossible) {
            F->dp_use = 1;
            F->dp_impossible = 1;
        } else {
            const float W_est = fmaxf(dTM_hi, 1.0f);
            if constexpr (MODE == MODE_U4_V8) {
                const float slack_all = __fadd_ru(slack_h0, slack_h1);
                const int sum_q2_all = F->dp_sum_q2_h0 + F->dp_sum_q2_h1;
                const bool ok = (K_f * W_est < 5e5f) && (fabsf(slack_all) < 5e5f) && isfinite(slack_all);
                const float num12 = __fsub_ru(__fadd_ru(__fmul_ru(K_f, dTM_hi), slack_all), (float)sum_q2_all);
                F->dp_c12_hi = __fadd_ru(__fmul_ru(num12, 0.0625f), 1.0f);
                F->dp_c1_hi  = F->dp_c12_hi;
                F->dp_use = ok ? 1 : 0;
                F->dp_impossible = 0;
            } else {
                const bool uh1 = (F->dp_use_half1 != 0);
                const float slack_s1 = uh1 ? slack_h1_3 : slack_h0_3;
                const float slack_all = __fadd_ru(slack_h0, slack_h1);
                const int sum_q2_s1 = uh1 ? F->dp_sum_q2_h1_3 : F->dp_sum_q2_h0_3;
                const int sum_q2_all = F->dp_sum_q2_h0 + F->dp_sum_q2_h1;
                const float dTM_s1_hi = __fsub_ru(dTM_hi, F->emin_other5_rd);
                const bool ok = (K_f * W_est < 2e5f) && (fabsf(slack_s1) < 2e5f) && (fabsf(slack_all) < 2e5f)
                             && isfinite(slack_s1) && isfinite(slack_all);
                const float num1  = __fsub_ru(__fadd_ru(__fmul_ru(K_f, dTM_s1_hi), slack_s1), (float)sum_q2_s1);
                const float num12 = __fsub_ru(__fadd_ru(__fmul_ru(K_f, dTM_hi), slack_all), (float)sum_q2_all);
                F->dp_c1_hi  = __fadd_ru(__fmul_ru(num1, 0.25f), 1.0f);
                F->dp_c12_hi = __fadd_ru(__fmul_ru(num12, 0.25f), 1.0f);
                F->dp_use = ok ? 1 : 0;
                F->dp_impossible = 0;
            }
        }
    }
}

// ============================================================================
// Fast 4-warp 32-bin tree convolution predictor (overlapped with prepare sort!)
// ============================================================================

__device__ __forceinline__ float v8_warp_conv32(float ha, float hb, int lane) {
    float acc = 0.0f;
    #pragma unroll 8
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
        const float d = D * 0.03125f;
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
            F->umin_raw = 0x7F800000u; F->umax_raw = 0u;
            done_T = 1;
        }
    }
    done_T = __shfl_sync(V8_FULL, done_T, 0);
    if (done_T) {
        T_out = __shfl_sync(V8_FULL, T_out, 0);
        v8_compute_dp_slack_warp<MODE>(F, T_out, lane);
    }
}

template <int MODE>
__device__ __forceinline__ void v8_conv32_stage1(
    const int* __restrict__ pred_H, float* __restrict__ cbuf, int slot_w, int lane, float hn04) {
    constexpr float HN = V8Traits<MODE>::H_NORM;
    const float hn_a = ((slot_w == 0 || slot_w == 2) ? hn04 : HN);
    const float ha = (float)pred_H[(slot_w * 2) * 32 + lane] * hn_a;
    const float hb = (float)pred_H[(slot_w * 2 + 1) * 32 + lane] * HN;
    reinterpret_cast<volatile float*>(cbuf)[slot_w * 32 + lane] = v8_warp_conv32(ha, hb, lane);
}

template <int MODE>
__device__ __forceinline__ void v8_conv32_stage2(
    float* __restrict__ cbuf, int slot_w, int lane) {
    volatile float* const vcbuf = cbuf;
    const float ha = vcbuf[(slot_w * 2) * 32 + lane];
    const float hb = vcbuf[(slot_w * 2 + 1) * 32 + lane];
    vcbuf[(4 + slot_w) * 32 + lane] = v8_warp_conv32(ha, hb, lane);
}

template <int MODE>
__device__ __forceinline__ void v8_conv32_stage3_finish(
    FixedV8<MODE>* const F, const int* __restrict__ pred_H, const float* __restrict__ cbuf,
    float target, float D, int try_idx, int lane) {
    const volatile float* const vcbuf = cbuf;
    const float h03 = vcbuf[4 * 32 + lane];
    const float h47 = vcbuf[5 * 32 + lane];
    const float h07 = v8_warp_conv32(h03, h47, lane);
    const float hm = (float)pred_H[8 * 32 + lane];
    const float q = v8_warp_conv32(hm, h07, lane);
    v8_conv32_finish<MODE>(F, q, target, D, try_idx, lane);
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
    const uint32_t* const bM = L::bM();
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
                F->umin = 0x7F800000u; F->umax = 0u;
                F->umin_raw = 0x7F800000u; F->umax_raw = 0u; F->dp_use = 0;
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
                    const int b = (fa > 0.0f) ? __float2int_rn(fa) : 0;
                    const int w = (MODE == MODE_U4_V8) ? 1 : (int)D_CN_Q2[c];
                    if (b < NB) v8_smem_red_add_s32(&pred_H[v * NB + b], w);
                }
            }
        } else {
            for (int idx = tid; idx < 8 * NC; idx += NT) {
                const int v = idx / NC;
                if (v == 0 || v == 4) continue;
                const int c = idx - v * NC;
                const float fa = (F->tab_err[v][c] - F->emin[v]) * inv;
                if (fa < b_lim) {
                    const int b = (fa > 0.0f) ? __float2int_rn(fa) : 0;
                    const int w = (MODE == MODE_U4_V8) ? 1 : (int)D_CN_Q2[c];
                    if (b < NB) v8_smem_red_add_s32(&pred_H[v * NB + b], w);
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
                if (fa0 < b_lim) {
                    const int b = (fa0 > 0.0f) ? __float2int_rn(fa0) : 0;
                    if (b < NB) v8_smem_red_add_s32(&pred_H[0 * NB + b], 1);
                }
                const float fa4 = (F->tab_err[4][w4] - F->emin[4]) * inv;
                if (fa4 < b_lim) {
                    const int b = (fa4 > 0.0f) ? __float2int_rn(fa4) : 0;
                    if (b < NB) v8_smem_red_add_s32(&pred_H[4 * NB + b], 1);
                }
            }
        }
        if (Kcur >= 512) {
            for (int j = tid * 2; j < Kcur; j += NT * 2) {
                const float fa = (__uint_as_float(bM[j]) - Mmin) * inv;
                if (fa < b_lim) {
                    const int b = (fa > 0.0f) ? __float2int_rn(fa) : 0;
                    if (b < NB) v8_smem_red_add_s32(&pred_H[8 * NB + b], 2);
                }
            }
        } else {
            for (int j = tid; j < Kcur; j += NT) {
                const float fa = (__uint_as_float(bM[j]) - Mmin) * inv;
                if (fa < b_lim) {
                    const int b = (fa > 0.0f) ? __float2int_rn(fa) : 0;
                    if (b < NB) v8_smem_red_add_s32(&pred_H[8 * NB + b], 1);
                }
            }
        }
        __syncthreads();

        if (wid < 4) v8_conv32_stage1<MODE>(pred_H, cbuf, wid, lane, hn04);
        __syncthreads();
        if (wid < 2) v8_conv32_stage2<MODE>(cbuf, wid, lane);
        __syncthreads();
        if (wid == 0) v8_conv32_stage3_finish<MODE>(F, pred_H, cbuf, target, D, tr, lane);
        __syncthreads();
        if (!F->flag) return;
    }

    if (tid < 16) F->p_cnt[tid] = 0;
    if (tid == 0) {
        F->T = V8_QINF; F->flag = 0;
        F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
        F->umin = 0x7F800000u; F->umax = 0u;
        F->umin_raw = 0x7F800000u; F->umax_raw = 0u; F->dp_use = 0;
    }
    __syncthreads();
}

// ============================================================================
// Step Preparation: tab_err[8][NC], emin[8], 4-warp 256-sym_lo sort, DP4A, predict_T
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void prepare_v8(const V8FastIO& io) {
    using L = LayV8<MODE, KSC, KM, NT>;
    constexpr int CMAX = L::CMAX;
    constexpr int NC = L::NC;
    constexpr int S = L::S_SCALE;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int t = F->step_t;
    int tx = t + F->pass_roll;
    if (tx >= io.nsteps) tx -= io.nsteps;
    const int ph = tx & 3;
    const uint32_t K0p = D_K0[ph];
    const uint32_t K1p = D_K1[ph];
    const int Kcur = F->Kcur;

    int c_bits = 0;
    uint32_t forced_low = 0u;
    if (F->pass_is2) {
        const int rem = (io.nsteps - 1) - t;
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

    const bool all_fit = ((int64_t)Kcur * (int64_t)ns <= (int64_t)io.K);
    const bool small_exact = (F->pass_is2 && c_bits > 0 && (int64_t)Kcur * (int64_t)ns <= (int64_t)L::BUF_UNIQ);
    const bool need_pred = (!all_fit) && (!small_exact) && (Kcur > 1) && (ns > 1) &&
                           ((int64_t)Kcur * (int64_t)ns > (int64_t)V8_MAX_CAND);
    const bool is_p1_last = (!F->pass_is2 && t == io.nsteps - 1);
    const float want_k = is_p1_last ? 16.0f : ((float)io.K * io.tmul);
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
        F->umin = 0x7F800000u; F->umax = 0u; F->dp_use = 0; F->dp_impossible = 0;
        F->use_surv = 0; F->bM_saved = 0; F->bM_clobbered = 0;
    }

    const float D0 = fmaxf(F->D, 1e-12f);
    const float inv0 = 32.0f / D0;
    const bool do_fused_pred = (NT == 256) && need_pred && (c_lo == 0) && (inv0 < V8_QINF);

    // Phase 1: exact tab_err[8][NC] + zero 32-bin pred_H[288] + static FP32 DP4A params
    for (int idx = tid; idx < 8 * NC; idx += NT) {
        const int v = idx / NC;
        const int c = idx - v * NC;
        const float xv = __ldg(&xt[v]);
        const float qv = (float)(io.sc * c);
        const float d = fmaf(-(qv - io.centre), io.unit, xv);
        F->tab_err[v][c] = d * d;
    }
    if (do_fused_pred) {
        for (int i = tid; i < 288; i += NT) L::pred_H()[i] = 0;
    }

    // Static FP32 DP4A parameters (q in [-127..128], zero clamping across +/-11.5 sigma, 0 FP64!)
    {
        const float eff_u = io.unit * (float)io.sc;
        const bool ok_u = (eff_u > 1e-6f && eff_u < 1e6f);
        if (wid == L::NW - 1 && lane < 8) {
            if (ok_u) {
                const float sy = (float)S * (__ldg(&xt[lane]) / eff_u + io.centre / (float)io.sc);
                constexpr int Q_LO = -127;
                constexpr int Q_HI = 128;
                int qv;
                if (sy <= (float)Q_LO) qv = Q_LO;
                else if (sy >= (float)Q_HI) qv = Q_HI;
                else qv = __float2int_rn(sy);
                if (qv < Q_LO) qv = Q_LO;
                if (qv > Q_HI) qv = Q_HI;
                F->dp_qv[lane] = (int16_t)qv;
            }
        }
        if (tid == NT - 1) {
            if (ok_u) {
                const float K_f = (float)(S * S) / (eff_u * eff_u);
                F->dp_k_f = K_f;
                F->dp_k4_lo = (MODE == MODE_U4_V8) ? __fmul_rd(K_f, 0.0625f) : __fmul_rd(K_f, 0.25f);
                F->dp4a_ok = (isfinite(K_f) && K_f > 0.0f && K_f < 1e12f) ? 1 : 0;
            } else {
                F->dp4a_ok = 0;
            }
        }
    }
    if (tid == 0) {
        F->umin_raw = 0x7F800000u;
        F->umax_raw = 0u;
    }
    __syncthreads();

    if (Kcur == 1 || ns == 1 || small_exact) return;

    auto pack_dp_nq = [&]() __attribute__((always_inline)) {
        if (F->dp4a_ok) {
            const int q0 = F->dp_qv[0], q1 = F->dp_qv[1], q2 = F->dp_qv[2], q3 = F->dp_qv[3];
            const int q4 = F->dp_qv[4], q5 = F->dp_qv[5], q6 = F->dp_qv[6], q7 = F->dp_qv[7];
            F->dp_nq0 = (uint32_t)(uint8_t)(int8_t)(-q0)
                      | ((uint32_t)(uint8_t)(int8_t)(-q1) << 8)
                      | ((uint32_t)(uint8_t)(int8_t)(-q2) << 16)
                      | ((uint32_t)(uint8_t)(int8_t)(-q3) << 24);
            F->dp_nq1 = (uint32_t)(uint8_t)(int8_t)(-q4)
                      | ((uint32_t)(uint8_t)(int8_t)(-q5) << 8)
                      | ((uint32_t)(uint8_t)(int8_t)(-q6) << 16)
                      | ((uint32_t)(uint8_t)(int8_t)(-q7) << 24);
            F->dp_sum_q2_h0_3 = q1 * q1 + q2 * q2 + q3 * q3;
            F->dp_sum_q2_h1_3 = q5 * q5 + q6 * q6 + q7 * q7;
            F->dp_sum_q2_h0 = q0 * q0 + F->dp_sum_q2_h0_3;
            F->dp_sum_q2_h1 = q4 * q4 + F->dp_sum_q2_h1_3;
        }
    };

    auto pick_uh1 = [&]() __attribute__((always_inline)) -> bool {
        return (F->mu_ex[5] + F->mu_ex[6] + F->mu_ex[7]) > (F->mu_ex[1] + F->mu_ex[2] + F->mu_ex[3]);
    };

    auto finish_emin_scalars = [&](int lane_idx, int pred_try) __attribute__((always_inline)) {
        const float e0 = F->emin[0], e1 = F->emin[1], e2 = F->emin[2], e3 = F->emin[3];
        const float e4 = F->emin[4], e5 = F->emin[5], e6 = F->emin[6], e7 = F->emin[7];
        float s = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u != lane_idx) s = __fadd_rd(s, F->emin[u]);
        }
        F->emin_other7_rd[lane_idx] = s;
        if (lane_idx == 0) {
            const float em_all = __fadd_rd(__fadd_rd(__fadd_rd(e0, e1), __fadd_rd(e2, e3)),
                                           __fadd_rd(__fadd_rd(e4, e5), __fadd_rd(e6, e7)));
            F->emin_all = em_all;
            F->emin_other6_rd = __fadd_rd(__fadd_rd(__fadd_rd(e1, e2), e3),
                                          __fadd_rd(__fadd_rd(e5, e6), e7));
            F->base = F->Mmin + em_all;
            F->pred_start_try = (int8_t)pred_try;
            const int uh1 = pick_uh1() ? 1 : 0;
            F->dp_use_half1 = (int8_t)uh1;
            const uint32_t k_s1_8 = (MODE == MODE_Q2 && uh1) ? F->cur_K1p8 : F->cur_K0p8;
            F->cur_step_Ks1 = k_s1_8 << F->cur_c_hi;
            F->emin_other5_rd = (MODE == MODE_U4_V8 || uh1)
                ? __fadd_rd(__fadd_rd(__fadd_rd(e0, e1), __fadd_rd(e2, e3)), e4)
                : __fadd_rd(__fadd_rd(__fadd_rd(e4, e5), __fadd_rd(e6, e7)), e0);
        }
    };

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

    auto store_sorted = [&](int pos, uint32_t kv, bool use_h1) __attribute__((always_inline)) {
        if (pos < n_lo) {
            const uint32_t sym_lo = kv & 0xFFu;
            const float e04 = __uint_as_float(kv & 0xFFFFFF00u);
            L::e04s()[pos] = e04;
            L::ro()[pos] = (uint8_t)sym_lo;
            if constexpr (MODE == MODE_U4_V8) {
                L::ro_sc()[pos] = sym_lo * K0p;
            } else if constexpr (L::TWO_WORD_ROSC) {
                L::ro_sc2()[pos] = make_uint2(sym_lo * K0p, sym_lo * K1p);
            } else {
                // Pack exact floor(sqrt(qo)) into Byte-0 of ro_sc (eliminates ro_qoth array & loads!)
                uint32_t q_sq = 0u;
                if (F->dp4a_ok) {
                    const uint32_t a0 = (sym_lo * K0p) & 0xFFu;
                    const uint32_t b0 = (sym_lo * K1p) & 0xFFu;
                    const float e0_v = F->tab_err[0][(a0 & 0xFu) + (a0 >> 4)];
                    const float e4_v = F->tab_err[4][(b0 & 0xFu) + (b0 >> 4)];
                    const float de = __fadd_rd(__fsub_rd(e0_v, F->emin[0]), __fsub_rd(e4_v, F->emin[4]));
                    if (de > 0.0f) {
                        const float qf = __fmul_rd(F->dp_k4_lo, de);
                        const uint32_t qo = (qf >= 65535.0f) ? 65535u : (uint32_t)__float2int_rd(qf);
                        if (qo > 0u) {
                            uint32_t r = (uint32_t)__float2int_rd(sqrtf((float)qo));
                            if (r > 255u) r = 255u;
                            while (r * r > qo) --r;
                            while (r < 255u && (r + 1u) * (r + 1u) <= qo) ++r;
                            q_sq = r;
                        }
                    }
                }
                L::ro_sc()[pos] = ((use_h1 ? (sym_lo * K1p) : (sym_lo * K0p)) & 0xFFFFFF00u) | q_sq;
            }
            if ((pos & 31) == 0) F->e04_c8[pos >> 5] = e04;
        } else {
            L::e04s()[pos] = V8_QINF;
            L::ro()[pos] = 0u;
            if constexpr (L::TWO_WORD_ROSC) L::ro_sc2()[pos] = make_uint2(0u, 0u);
            else L::ro_sc()[pos] = 0u;
            if ((pos & 31) == 0) F->e04_c8[pos >> 5] = V8_QINF;
        }
    };

    // Fused 5-sync Parallel Prepare for ALL NT=256 (fq1, fq1p25, fq1p5-1k):
    // Warps 0..3 run double-buffered 4w bitonic sort || Warps 4..7 run emin/mu_ex + 32-bin conv + slack!
    if constexpr (NT == 256) {
        if (do_fused_pred) {
            uint32_t* const sb0 = L::sort_k();
            uint32_t* const sb1 = sb0 + 256;
            int* const pred_H = L::pred_H();
            float* const cbuf = L::conv_buf();
            uint32_t ka = 0u, kb = 0u;

            // Phase 2 (Sync #1 -> #2): Warps 0..3 sort64 | Warps 4..7 emin[0..7] + mu_ex[0..7] + dp_nq
            if (wid < 4) {
                ka = make_key(wid * 64 + lane);
                kb = make_key(wid * 64 + 32 + lane);
                v8_warp_bitonic_sort64<uint32_t>(ka, kb, lane, (wid & 1) == 0);
                sb0[wid * 64 + lane] = ka;
                sb0[wid * 64 + 32 + lane] = kb;
            } else {
                const int lw = wid - 4; // 0..3
                if constexpr (MODE == MODE_U4_V8) {
                    const int half = lane >> 4;
                    const int c = lane & 15;
                    const int v = lw * 2 + half;
                    const float ev = F->tab_err[v][c];
                    float em = ev;
                    float esum = ev;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        em = fminf(em, __shfl_xor_sync(V8_FULL, em, off));
                        esum += __shfl_xor_sync(V8_FULL, esum, off);
                    }
                    if (c == 0) { F->emin[v] = em; F->mu_ex[v] = esum * (1.0f / 16.0f) - em; }
                } else {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int v = lw * 2 + p;
                        const float ev = (lane <= CMAX) ? F->tab_err[v][lane] : V8_QINF;
                        const float w = (lane <= CMAX) ? ((float)D_CN_Q2[lane] / 256.0f) : 0.0f;
                        float em = ev;
                        float esum = (lane <= CMAX) ? (ev * w) : 0.0f;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            em = fminf(em, __shfl_xor_sync(V8_FULL, em, off));
                            esum += __shfl_xor_sync(V8_FULL, esum, off);
                        }
                        if (lane == 0) { F->emin[v] = em; F->mu_ex[v] = esum - em; }
                    }
                    if constexpr (KSC == 12) {
                        if (lw == 1) {
                            const int is5 = lane >> 4;
                            const int l = lane & 15;
                            const int v = is5 ? 5 : 1;
                            float mv = F->tab_err[v][l];
                            #pragma unroll
                            for (int h = 1; h < 16; ++h) mv = fminf(mv, F->tab_err[v][l + h]);
                            if (is5) F->min_e5_raw[l] = mv;
                            else     F->min_e1_raw[l] = mv;
                        }
                    }
                }
                if (lw == 0 && lane == 0) pack_dp_nq();
            }
            __syncthreads();

            // Phase 3 (Sync #2 -> #3): Warps 0..3 sort128 -> sb1 | Warps 4..7 emin_other + 32-bin pred_H fill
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
                const int lt128 = tid - 128;
                if (lt128 < 8) finish_emin_scalars(lt128, 1);
                for (int idx = lt128; idx < 8 * NC; idx += 128) {
                    const int v = idx / NC;
                    const int c = idx - v * NC;
                    const float fa = (F->tab_err[v][c] - F->emin[v]) * inv0;
                    if (fa < 31.5f) {
                        const int b = (fa > 0.0f) ? __float2int_rn(fa) : 0;
                        const int w = (MODE == MODE_U4_V8) ? 1 : (int)D_CN_Q2[c];
                        if (b < 32) v8_smem_red_add_s32(&pred_H[v * 32 + b], w);
                    }
                }
                const uint32_t* const bM = L::bM();
                const float Mmin = F->Mmin;
                if (Kcur >= 512) {
                    for (int j = lt128 * 2; j < Kcur; j += 256) {
                        const float fm = (__uint_as_float(bM[j]) - Mmin) * inv0;
                        if (fm < 31.5f) {
                            const int b = (fm > 0.0f) ? __float2int_rn(fm) : 0;
                            if (b < 32) v8_smem_red_add_s32(&pred_H[256 + b], 2);
                        }
                    }
                } else {
                    for (int j = lt128; j < Kcur; j += 128) {
                        const float fm = (__uint_as_float(bM[j]) - Mmin) * inv0;
                        if (fm < 31.5f) {
                            const int b = (fm > 0.0f) ? __float2int_rn(fm) : 0;
                            if (b < 32) v8_smem_red_add_s32(&pred_H[256 + b], 1);
                        }
                    }
                }
            }
            __syncthreads();

            // Phase 4 (Sync #3 -> #4): Warps 0..3 sort256 j2=128 -> sb0 | Warps 4..7 conv32 Stage 1 (4w parallel!)
            if (wid < 4) {
                const int pw2 = wid ^ 2;
                const uint32_t oa = sb1[pw2 * 64 + lane];
                const uint32_t ob = sb1[pw2 * 64 + 32 + lane];
                const bool take_min = ((wid & 2) == 0);
                ka = take_min ? min(ka, oa) : max(ka, oa);
                kb = take_min ? min(kb, ob) : max(kb, ob);
                sb0[wid * 64 + lane] = ka;
                sb0[wid * 64 + 32 + lane] = kb;
            } else {
                v8_conv32_stage1<MODE>(pred_H, cbuf, wid - 4, lane, V8Traits<MODE>::H_NORM);
            }
            __syncthreads();

            // Phase 5 (Sync #4 -> #5): Warps 0..3 sort256 j2=64 + merge64 | Warps 4..5 conv32 Stage 2 (2w parallel!)
            if (wid < 4) {
                const int pw1 = wid ^ 1;
                const uint32_t oa = sb0[pw1 * 64 + lane];
                const uint32_t ob = sb0[pw1 * 64 + 32 + lane];
                const bool take_min = ((wid & 1) == 0);
                ka = take_min ? min(ka, oa) : max(ka, oa);
                kb = take_min ? min(kb, ob) : max(kb, ob);
                v8_warp_bitonic_merge64<uint32_t>(ka, kb, lane, true);
            } else if (wid < 6) {
                v8_conv32_stage2<MODE>(cbuf, wid - 4, lane);
            }
            __syncthreads();

            // Phase 6 (Sync #5 -> #6): Warps 0..3 store_sorted | Warp 4 conv32 Stage 3 + slack!
            if (wid < 4) {
                const bool use_h1 = (F->dp_use_half1 != 0);
                store_sorted(wid * 64 + lane, ka, use_h1);
                store_sorted(wid * 64 + 32 + lane, kb, use_h1);
                if (tid < 4) {
                    if constexpr (L::TWO_WORD_ROSC) L::ro_sc2()[256 + tid] = make_uint2(0u, 0u);
                    else L::ro_sc()[256 + tid] = 0u;
                }
            } else if (wid == 4) {
                v8_conv32_stage3_finish<MODE>(F, pred_H, cbuf, ptarget, D0, 0, lane);
            }
            __syncthreads();

            if (F->flag) {
                predict_T32_v8<MODE, KSC, KM, NT>();
            }
            return;
        }
    }

    // Standard Phase 2 (NT=128 / NT=512 / c_lo > 0): pack dp_nq + min_e1/5 + emin + mu_ex
    if (tid == 0) pack_dp_nq();
    if constexpr (MODE == MODE_Q2 && KSC == 12) {
        if (tid < 32) {
            const int is5 = tid >> 4;
            const int l = tid & 15;
            const int v = is5 ? 5 : 1;
            float mv = F->tab_err[v][l];
            #pragma unroll
            for (int h = 1; h < 16; ++h) mv = fminf(mv, F->tab_err[v][l + h]);
            if (is5) F->min_e5_raw[l] = mv;
            else     F->min_e1_raw[l] = mv;
        }
    }

    if constexpr (NT >= 256) {
        if (wid < 8) {
            const int v = wid;
            const float ev = (lane <= CMAX) ? F->tab_err[v][lane] : V8_QINF;
            const float w = (lane <= CMAX) ? ((MODE == MODE_U4_V8) ? (1.0f / 16.0f) : ((float)D_CN_Q2[lane] / 256.0f)) : 0.0f;
            float em = ev;
            float esum = (lane <= CMAX) ? (ev * w) : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                em = fminf(em, __shfl_xor_sync(V8_FULL, em, off));
                esum += __shfl_xor_sync(V8_FULL, esum, off);
            }
            if (lane == 0) { F->emin[v] = em; F->mu_ex[v] = esum - em; }
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int v = wid + p * 4;
            const float ev = (lane <= CMAX) ? F->tab_err[v][lane] : V8_QINF;
            const float w = (lane <= CMAX) ? ((MODE == MODE_U4_V8) ? (1.0f / 16.0f) : ((float)D_CN_Q2[lane] / 256.0f)) : 0.0f;
            float em = ev;
            float esum = (lane <= CMAX) ? (ev * w) : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                em = fminf(em, __shfl_xor_sync(V8_FULL, em, off));
                esum += __shfl_xor_sync(V8_FULL, esum, off);
            }
            if (lane == 0) { F->emin[v] = em; F->mu_ex[v] = esum - em; }
        }
    }

    if constexpr (NT >= 256) {
        uint32_t k0 = (NT == 256 || tid < 256) ? make_key(tid) : 0xFFFFFFFFu;
        v8_block_bitonic_sort256_8w<NT>(L::sort_k(), k0, wid, lane);
        const bool use_h1 = pick_uh1();
        if (NT == 256 || tid < 256) store_sorted(tid, k0, use_h1);
    } else {
        uint32_t ka = make_key(wid * 64 + lane);
        uint32_t kb = make_key(wid * 64 + 32 + lane);
        v8_block_bitonic_sort256_4w(L::sort_k(), ka, kb, wid, lane);
        const bool use_h1 = pick_uh1();
        store_sorted(wid * 64 + lane, ka, use_h1);
        store_sorted(wid * 64 + 32 + lane, kb, use_h1);
    }
    if (tid < 4) {
        if constexpr (L::TWO_WORD_ROSC) L::ro_sc2()[256 + tid] = make_uint2(0u, 0u);
        else L::ro_sc()[256 + tid] = 0u;
    }

    if (tid < 8) finish_emin_scalars(tid, 0);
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
    constexpr int P_STRIDE = L::P_STRIDE;
    FixedV8<MODE>* const F = L::F();
    const int lane = threadIdx.x & 31;
    const uint32_t K0p = F->cur_K0p;
    const uint32_t K1p = F->cur_K1p;
    const float T = F->T;
    const bool use_surv = (L::MAX_SURV > 0) && (F->use_surv != 0);
    uint2* const buf_raw = F->buf_raw_ptr;
    const uint32_t* const bG = L::bG();
    const uint32_t* const bM = L::bM();
    const uint32_t* const qbase = (use_surv ? L::qlow_surv_base() : L::qlow_base()) + q_off_words;

    const bool v0 = (lane < qn);
    uint32_t l_min = 0x7F800000u, l_max = 0u;

    if (qn <= 32) {
        if (v0) {
            const uint32_t qv0 = qbase[lane];
            const uint32_t jb0 = qv0 >> 12;
            const uint32_t g0 = bG[jb0];
            const float M0 = __uint_as_float(bM[jb0]);
            uint32_t sym0, A0, B0 = 0u;
            if constexpr (MODE == MODE_U4_V8) {
                const uint32_t sh0 = (qv0 >> 8) & 0xFu, ki0 = qv0 & 0xFFu;
                sym0 = (sh0 << 8) | (uint32_t)L::ro()[ki0];
                A0 = ((g0 << KSC) | sym0) * K0p;
            } else {
                if (use_surv) {
                    sym0 = (uint32_t)F->surv_sym_ptr[qv0 & 0xFFFu];
                } else {
                    const uint32_t sh0 = (qv0 >> 8) & 0xFu, ki0 = qv0 & 0xFFu;
                    sym0 = (sh0 << 8) | (uint32_t)L::ro()[ki0];
                }
                const uint32_t s0 = (g0 << KSC) | sym0;
                A0 = s0 * K0p;
                B0 = s0 * K1p;
            }
            uint32_t cw0_0, cw1_0;
            if constexpr (MODE == MODE_U4_V8) {
                cw0_0 = A0 & 0x0F0F0F0Fu;
                cw1_0 = (A0 >> 4) & 0x0F0F0F0Fu;
            } else {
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
                const uint32_t u0c = __float_as_uint(cost0);
                l_min = u0c;
                l_max = u0c;
                const uint32_t ng0 = ((g0 << KSC) | sym0) & L::MASK_G;
                const uint32_t part0 = (ng0 * 0x9E3779B1u) >> 28;
                const int idx0 = v8_smem_atomic_add_s32(&F->p_cnt[part0], 1);
                if (idx0 < P_CAP) {
                    buf_raw[(size_t)part0 * P_STRIDE + (size_t)idx0] =
                        make_uint2(u0c, (jb0 << 12) | sym0);
                }
            }
        }
    } else if (v0) {
        const uint32_t qv0 = qbase[lane];
        const uint32_t jb0 = qv0 >> 12;
        const uint32_t g0 = bG[jb0];
        const float M0 = __uint_as_float(bM[jb0]);
        uint32_t sym0, A0, B0 = 0u;
        if constexpr (MODE == MODE_U4_V8) {
            const uint32_t sh0 = (qv0 >> 8) & 0xFu, ki0 = qv0 & 0xFFu;
            sym0 = (sh0 << 8) | (uint32_t)L::ro()[ki0];
            A0 = ((g0 << KSC) | sym0) * K0p;
        } else {
            if (use_surv) {
                sym0 = (uint32_t)F->surv_sym_ptr[qv0 & 0xFFFu];
            } else {
                const uint32_t sh0 = (qv0 >> 8) & 0xFu, ki0 = qv0 & 0xFFu;
                sym0 = (sh0 << 8) | (uint32_t)L::ro()[ki0];
            }
            const uint32_t s0 = (g0 << KSC) | sym0;
            A0 = s0 * K0p;
            B0 = s0 * K1p;
        }

        const bool v1 = (lane + 32 < qn);
        const uint32_t qv1 = v1 ? qbase[lane + 32] : qv0;
        const uint32_t jb1 = qv1 >> 12;
        const uint32_t g1 = v1 ? bG[jb1] : g0;
        const float M1 = v1 ? __uint_as_float(bM[jb1]) : M0;
        uint32_t sym1, A1, B1 = 0u;
        if constexpr (MODE == MODE_U4_V8) {
            const uint32_t sh1 = (qv1 >> 8) & 0xFu, ki1 = qv1 & 0xFFu;
            sym1 = v1 ? ((sh1 << 8) | (uint32_t)L::ro()[ki1]) : sym0;
            A1 = v1 ? (((g1 << KSC) | sym1) * K0p) : A0;
        } else {
            if (use_surv) {
                sym1 = v1 ? (uint32_t)F->surv_sym_ptr[qv1 & 0xFFFu] : sym0;
            } else {
                const uint32_t sh1 = (qv1 >> 8) & 0xFu, ki1 = qv1 & 0xFFu;
                sym1 = v1 ? ((sh1 << 8) | (uint32_t)L::ro()[ki1]) : sym0;
            }
            const uint32_t s1 = (g1 << KSC) | sym1;
            A1 = s1 * K0p;
            B1 = s1 * K1p;
        }

        uint32_t cw0_0, cw1_0, cw0_1, cw1_1;
        if constexpr (MODE == MODE_U4_V8) {
            cw0_0 = A0 & 0x0F0F0F0Fu;
            cw1_0 = (A0 >> 4) & 0x0F0F0F0Fu;
            cw0_1 = A1 & 0x0F0F0F0Fu;
            cw1_1 = (A1 >> 4) & 0x0F0F0F0Fu;
        } else {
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
            const uint32_t u0c = __float_as_uint(cost0);
            l_min = u0c;
            l_max = u0c;
            const uint32_t ng0 = ((g0 << KSC) | sym0) & L::MASK_G;
            part0 = (ng0 * 0x9E3779B1u) >> 28;
            idx0 = v8_smem_atomic_add_s32(&F->p_cnt[part0], 1);
        }
        if (h1) {
            const uint32_t u1c = __float_as_uint(cost1);
            l_min = min(l_min, u1c);
            l_max = max(l_max, u1c);
            const uint32_t ng1 = ((g1 << KSC) | sym1) & L::MASK_G;
            part1 = (ng1 * 0x9E3779B1u) >> 28;
            idx1 = v8_smem_atomic_add_s32(&F->p_cnt[part1], 1);
        }
        if (idx0 < P_CAP) {
            buf_raw[(size_t)part0 * P_STRIDE + (size_t)idx0] =
                make_uint2(__float_as_uint(cost0), (jb0 << 12) | sym0);
        }
        if (idx1 < P_CAP) {
            buf_raw[(size_t)part1 * P_STRIDE + (size_t)idx1] =
                make_uint2(__float_as_uint(cost1), (jb1 << 12) | sym1);
        }
    }
    const uint32_t w_min = __reduce_min_sync(V8_FULL, l_min);
    const uint32_t w_max = __reduce_max_sync(V8_FULL, l_max);
    if (v8_elect_one() && w_max >= w_min) {
        v8_smem_red_min_u32(&F->umin_raw, w_min);
        v8_smem_red_max_u32(&F->umax_raw, w_max);
    }
}

// ============================================================================
// Candidate Evaluation: Kcur==1, Grouped Low-16 Prefix Screen, and DP4A Screen
// ============================================================================

// Grouped low-16 prefix screen for fq1p5 (KSC=12, KM=512, NG=32 2-tier @ K/8):
// Precomputes 256-entry e1/e5 SMEM LUTs (saves 8 insts/h), uses SM121-optimal 5-inst 2-IDP4A with 4x unroll (0 spills!)
template <int KSC, int KM, int NT>
__device__ __noinline__ void eval_groups_v8() {
    using L = LayV8<MODE_Q2, KSC, KM, NT>;
    static_assert(KSC == 12 && KM == 512 && (NT == 256 || NT == 512));
    constexpr uint32_t GMASK = 15u;
    constexpr int NH = 16;
    constexpr int NG = 32;

    FixedV8<MODE_Q2>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const unsigned lt = v8_lanemask_lt();
    const int parents = F->Kcur;
    const uint32_t k0 = F->cur_K0p, k1 = F->cur_K1p;
    const float T = F->T;
    const uint32_t* const bG = L::bG();
    const uint32_t* const bM = L::bM();

    // Transient SMEM overlay starting at o_qlow (o_bG, o_bM, o_ro, o_e04s stay untouched!)
    uint32_t* const queue = L::qlow_base() + wid * L::Q_PER_WARP;
    uint16_t* const prefix_all = reinterpret_cast<uint16_t*>(L::qlow_base() + L::NW * L::Q_PER_WARP);
    uint16_t* const prefix = prefix_all + wid * 64;
    uint16_t* const ids = prefix_all + L::NW * 64;
    int*      const bins = reinterpret_cast<int*>(ids + KM);
    float*    const e1_256 = reinterpret_cast<float*>(bins + NG);
    float*    const e5_256 = e1_256 + 256;
    static_assert(L::o_qlow + L::NW * L::Q_PER_WARP * 4 + L::NW * 64 * 2 + KM * 2 + NG * 4 + 512 * 4 <= L::total,
                  "eval_groups_v8 transient SMEM must fit in LayV8::total");

    const int tier_cut = parents >> 3;
    auto group = [&](int j) __attribute__((always_inline)) -> int {
        return (int)((bG[j] & GMASK) | ((j >= tier_cut) ? 16u : 0u));
    };

    if (tid == 0) { F->next = 0; F->use_surv = 0; }
    if (tid < NG) bins[tid] = 0;
    if (tid < 256) {
        const int c = (tid >> 4) + (tid & 15);
        e1_256[tid] = F->tab_err[1][c];
        e5_256[tid] = F->tab_err[5][c];
    }
    __syncthreads();

    for (int j = tid; j < parents; j += NT) v8_smem_red_add_s32(&bins[group(j)], 1);
    __syncthreads();

    if (wid == 0) {
        int inc = bins[lane];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int y = __shfl_up_sync(V8_FULL, inc, d);
            if (lane >= d) inc += y;
        }
        bins[lane] = inc;
    }
    __syncthreads();

    for (int j = tid; j < parents; j += NT) {
        const int pos = v8_smem_atomic_add_s32(&bins[group(j)], -1) - 1;
        ids[pos] = (uint16_t)j;
    }
    __syncthreads();

    const uint32_t nq_lo = __byte_perm(F->dp_nq0, F->dp_nq1, 0x5410u);
    const uint32_t nq_hi = __byte_perm(F->dp_nq0, F->dp_nq1, 0x7632u);
    const float emin_other4_rd = __fadd_rd(__fadd_rd(F->emin[2], F->emin[3]),
                                           __fadd_rd(F->emin[6], F->emin[7]));

    int qn = 0;
    #pragma unroll 1
    while (true) {
        int bucket = 0;
        if (lane == 0) bucket = v8_smem_atomic_add_s32(&F->next, 1);
        bucket = __shfl_sync(V8_FULL, bucket, 0);
        if (bucket >= NG) break;

        const int end = (bucket == NG - 1) ? parents : bins[bucket + 1];
        const int g_beg = bins[bucket];
        if (g_beg >= end) continue;

        const uint32_t g_lo = (uint32_t)bucket & GMASK;
        const uint32_t g_lo_nh_k0 = (g_lo * (uint32_t)NH) * k0;
        const uint32_t g_lo_nh_k1 = (g_lo * (uint32_t)NH) * k1;
        const uint32_t g_lo_sh_k0 = (g_lo << KSC) * k0;
        const uint32_t g_lo_sh_k1 = (g_lo << KSC) * k1;

        #pragma unroll 1
        for (int begin = g_beg; begin < end; begin += 32) {
            const bool lane_act = (begin + lane < end);
            const int j = lane_act ? (int)ids[begin + lane] : 0;
            const uint32_t gx = lane_act ? bG[j] : 0u;
            const uint32_t mu = lane_act ? bM[j] : 0x7F800000u;
            const float mj = __uint_as_float(mu);
            const float min_cost = __uint_as_float(__reduce_min_sync(V8_FULL, mu));
            if (!(min_cost < T)) continue;

            const float budget = fmaxf(FLT_MIN, __fmul_ru(__fsub_ru(T, min_cost), 1.00001f));
            const float limit0145 = __fsub_ru(budget, emin_other4_rd);
            const float limit04 = __fsub_ru(budget, F->emin_other6_rd);

            int neg_thr12 = 1000000;
            if (lane_act && (mj < T)) {
                const float dM_lo = __fsub_rd(mj, F->Mmin);
                const float km_lo = __fmul_rd(F->dp_k4_lo, dM_lo);
                const float rhs12_hi = __fsub_ru(F->dp_c12_hi, km_lo);
                const int t12 = (rhs12_hi >= 100000.0f) ? 100000
                              : ((rhs12_hi <= -100000.0f) ? -100000 : __float2int_ru(rhs12_hi));
                neg_thr12 = (t12 >= 100000) ? -1000000
                          : ((t12 <= -100000) ? 1000000 : -(t12 + 1));
            }

            const uint32_t hi0 = (gx << KSC) * k0;
            const uint32_t hi1 = (gx << KSC) * k1;
            const int width = min(end - begin, 32);
            const int w_pad = (width + 3) & ~3;
            int queued = 0;

            auto consume = [&](int count) __attribute__((always_inline)) {
                const uint32_t tag = (uint32_t)prefix[(lane < count) ? lane : 0];
                const uint32_t sym = (tag & 0xF00u) | (uint32_t)L::ro()[tag & 0xFFu];
                const uint32_t sk0 = sym * k0;
                const uint32_t sk1 = sym * k1;
                const uint32_t lo = __byte_perm(sk0 + g_lo_sh_k0, sk1 + g_lo_sh_k1, 0x5410u);
                const uint32_t lower = lo - 15u * ((lo >> 4) & 0x0F0F0F0Fu);
                int partial = v8_dp4a_s8(lower, lower, 0);
                partial = v8_dp4a_s8(lower, nq_lo, partial);

                uint32_t hits = 0u;
                #pragma unroll 1
                for (int r = 0; r < width; r += 4) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int sl = r + i;
                        const uint32_t a = sk0 + __shfl_sync(V8_FULL, hi0, sl);
                        const uint32_t d = sk1 + __shfl_sync(V8_FULL, hi1, sl);
                        const uint32_t hi = __byte_perm(a, d, 0x7632u);
                        const uint32_t upper = hi - 15u * ((hi >> 4) & 0x0F0F0F0Fu);
                        int z = v8_dp4a_s8(upper, upper, partial + __shfl_sync(V8_FULL, neg_thr12, sl));
                        z = v8_dp4a_s8(upper, nq_hi, z);
                        hits = __funnelshift_l((uint32_t)z, hits, 1);
                    }
                }
                hits = (lane < count) ? (hits << (32 - w_pad)) : 0u;

                #pragma unroll 1
                for (unsigned m; (m = __ballot_sync(V8_FULL, hits != 0u)); ) {
                    const int bit_pos = __clz(hits) & 31;
                    const int parent = __shfl_sync(V8_FULL, j, bit_pos);
                    if (hits) {
                        queue[qn + __popc(m & lt)] = ((uint32_t)parent << 12) | tag;
                        hits &= ~(0x80000000u >> bit_pos);
                    }
                    qn += __popc(m);
                    if (qn >= L::Q_FLUSH) {
                        V8_SYNCWARP();
                        flush_err8_2x_v8<MODE_Q2, KSC, KM, NT>(wid * L::Q_PER_WARP, L::Q_FLUSH);
                        V8_SYNCWARP();
                        qn -= L::Q_FLUSH;
                        if (lane < qn) queue[lane] = queue[L::Q_FLUSH + lane];
                        V8_SYNCWARP();
                    }
                }
                V8_SYNCWARP();
            };

            #pragma unroll 1
            for (int base = 0; base < 256 && F->e04_c8[base >> 5] <= limit04; base += 32) {
                const int ki = base + lane;
                const float e04 = L::e04s()[ki];
                const bool ki_ok = (e04 <= limit04);
                if (!__any_sync(V8_FULL, ki_ok)) break;
                const uint32_t sym_lo = (uint32_t)L::ro()[ki];
                uint32_t r0 = ((sym_lo * k0) >> 8) + g_lo_nh_k0;
                uint32_t r1 = ((sym_lo * k1) >> 8) + g_lo_nh_k1;
                #pragma unroll 1
                for (int h = 0; h < NH; ++h) {
                    const float e15 = __fadd_rd(e1_256[r0 & 0xFFu], e5_256[r1 & 0xFFu]);
                    const bool ok = ki_ok && (__fadd_rd(e04, e15) <= limit0145);
                    const unsigned m = __ballot_sync(V8_FULL, ok);
                    if (m) {
                        if (ok) prefix[queued + __popc(m & lt)] = (uint16_t)((h << 8) | ki);
                        queued += __popc(m);
                        if (queued >= 32) {
                            V8_SYNCWARP();
                            consume(32);
                            queued -= 32;
                            if (lane < queued) prefix[lane] = prefix[lane + 32];
                            V8_SYNCWARP();
                        }
                    }
                    r0 += k0;
                    r1 += k1;
                }
            }
            if (queued > 0) {
                V8_SYNCWARP();
                consume(queued);
            }
        }
    }
    if (qn > 0) {
        V8_SYNCWARP();
        flush_err8_2x_v8<MODE_Q2, KSC, KM, NT>(wid * L::Q_PER_WARP, qn);
    }
}

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void eval_hits_v8(const V8FastIO& io) {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int Kcur = F->Kcur;
    const int ns = F->cur_ns;
    const uint32_t K0p = F->cur_K0p, K0p8 = F->cur_K0p8;
    const uint32_t K1p = F->cur_K1p, K1p8 = F->cur_K1p8;
    const float T = F->T;
    const uint32_t* const bG = L::bG();
    const uint32_t* const bM = L::bM();

    // Fast path 1: Kcur == 1 (t == 0) — all ns <= 4096 transitions have distinct g!
    if (Kcur == 1) {
        const float M0 = __uint_as_float(bM[0]);
        const uint32_t g0_sh = bG[0] << KSC;
        const int c_bits = F->cur_c_bits;
        const uint32_t fl = F->forced_low;
        uint2* const buf_uniq = F->buf_uniq_ptr;
        uint16_t* const buf_jb = F->buf_uniq_jb_ptr;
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
            buf_uniq[si] = make_uint2(uc, s & L::MASK_G);
            buf_jb[si] = 0;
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
            F->cnt = ns; F->nraw = ns; F->p_ovf = 0; F->uniq_in_smem = 0; F->hist_valid = 0;
        }
        __syncthreads();
        return;
    }

    // Main Fast Path:
    auto finish_eval_v8 = [&]() __attribute__((always_inline)) {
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
    };

    if constexpr (MODE == MODE_Q2 && KSC == 12 && KM == 512 && (NT == 256 || NT == 512)) {
        if (!F->cur_c_bits && F->dp_use && F->dp4a_ok && !F->dp_impossible && T < 1e12f) {
            eval_groups_v8<12, 512, NT>();
            finish_eval_v8();
            return;
        }
    }

    //   fq1    (U4_V8, KSC=8) : 1-stage S=4 zero-carry SWAR 2-IDP4A screen
    //   fq1p25 (Q2,    KSC=10): grouped low-16 prefix screen (fallback: 2-stage S=2)
    //   fq1p5  (Q2,    KSC=12): grouped low-16 prefix screen (fallback: e0415 compaction + 2-stage S=2)
    const unsigned lt = v8_lanemask_lt();
    const uint32_t dp_nq0 = F->dp_nq0;
    const uint32_t dp_nq1 = F->dp_nq1;
    const bool use_h1 = (F->dp_use_half1 != 0);
    const uint32_t dp_nq_s1 = use_h1 ? dp_nq1 : dp_nq0;
    const float emin_other6 = F->emin_other6_rd;
    const bool use_dp = (F->dp_use != 0) && (F->dp4a_ok != 0) && (T < 1e12f);
    const bool dp_imp = (F->dp_impossible != 0);
    const int n_lo = F->cur_n_lo;
    const int n_hi = F->cur_n_hi;
    const int c_hi = F->cur_c_hi;
    const uint32_t f_hi_base = F->forced_hi_base;
    const uint32_t ro_sc_off = v8_smem_off(L::ro_sc());
    uint32_t q0_off = v8_smem_off(L::qlow_base() + wid * L::Q_PER_WARP);
    asm("" : "+r"(q0_off));

    // Exact 12-bit e0415 prefix compaction for fq1p5 (KSC==12):
    //   Packs Byte-0 q_sqrt into surv_sc (zero surv_qo!) + L2-resident F->surv_sym_ptr!
    bool use_surv = false;
    int n_surv = 0;
    float surv_scale = 0.0f;
    if constexpr (L::MAX_SURV > 0) {
        __syncthreads();
        if (tid == 0) { F->use_surv = 0; F->n_surv = 0; }
        __syncthreads();
        if (T < 1e12f && dp_imp) {
            if (tid <= L::NP) F->p_pref[tid] = 0;
            if (tid == 0) { F->nraw = 0; F->p_ovf = 0; }
            __syncthreads();
            return;
        }
        if (T < 1e12f && !dp_imp && n_hi > 1) {
            const float T_safe = __fmul_ru(T, 1.00001f);
            const float W = __fsub_ru(T_safe, __fadd_rd(F->Mmin, F->emin_all));
            const float emin_other4 = __fadd_rd(__fadd_rd(F->emin[2], F->emin[3]), __fadd_rd(F->emin[6], F->emin[7]));
            const float emin_0415 = __fadd_rd(__fadd_rd(F->emin[0], F->emin[4]), __fadd_rd(F->emin[1], F->emin[5]));
            const float ep_lim = __fsub_ru(T_safe, __fadd_rd(F->Mmin, emin_other4));
            const float e04_lim_top = __fsub_ru(T_safe, __fadd_rd(F->Mmin, emin_other6));
            const bool use_bkt = (W > 1e-12f);
            const float sc_bkt = use_bkt ? __fdiv_rd(248.0f, W) : 0.0f;

            int* const bkt_cnt = reinterpret_cast<int*>(L::qlow_surv_base());
            int* const bkt_cur = bkt_cnt + 32;
            if (tid < 32) bkt_cnt[tid] = 0;
            __syncthreads();

            auto quant_bkt = [&](float d_val) __attribute__((always_inline)) -> int {
                if (!use_bkt) return 0;
                if (!(d_val < W)) return 31;
                if (d_val <= 0.0f) return 0;
                const int q = __float2int_rd(__fmul_rd(d_val, sc_bkt));
                return (q >= 248) ? 31 : ((q < 0) ? 0 : (q >> 3));
            };

            int k_lim_top = 0;
            {
                const int n_c8 = (n_lo + 31) >> 5;
                const unsigned m8 = __ballot_sync(V8_FULL, (lane < n_c8) && (F->e04_c8[lane] <= e04_lim_top));
                if (m8) {
                    const int c = 31 - __clz(m8);
                    k_lim_top = c * 32 + __popc(__ballot_sync(V8_FULL, (c * 32 + lane < n_lo) && (L::e04s()[c * 32 + lane] <= e04_lim_top)));
                }
            }
            const int n_cand_pre = k_lim_top * n_hi;
            const int n_hi_sh = 4 - c_hi;
            const uint32_t n_hi_mask = (uint32_t)(n_hi - 1);
            const bool fast_1ki = (NT >= 256) && (c_hi == 0) && (n_hi == 16);
            uint32_t smask = 0u;
            int l_surv = 0;
            uint32_t sym_lo_my = 0u, a_base_my = 0u, b_base_my = 0u;
            float e04_my = 0.0f;
            if (fast_1ki) {
                if (tid < k_lim_top) {
                    sym_lo_my = (uint32_t)L::ro()[tid];
                    e04_my = L::e04s()[tid];
                    a_base_my = sym_lo_my * K0p;
                    b_base_my = sym_lo_my * K1p;
                    uint32_t a = a_base_my, b = b_base_my;
                    #pragma unroll 1
                    for (int u = 0; u < 16; ++u) {
                        const float e0415 = __fadd_rd(e04_my, __fadd_rd(F->min_e1_raw[(a >> 8) & 0xFu], F->min_e5_raw[(b >> 8) & 0xFu]));
                        if (e0415 <= ep_lim) {
                            smask |= (1u << u);
                            l_surv++;
                            const int bkt = quant_bkt(__fsub_rd(e0415, emin_0415));
                            v8_smem_red_add_s32(&bkt_cnt[bkt], 1);
                        }
                        a += K0p8;
                        b += K1p8;
                    }
                }
            } else {
                const int n_it = (n_cand_pre + NT - 1) / NT;
                for (int it = 0; it < n_it; ++it) {
                    const int idx = it * NT + tid;
                    if (idx < n_cand_pre) {
                        const int ki = idx >> n_hi_sh;
                        const uint32_t sh = (((uint32_t)idx & n_hi_mask) << c_hi) | f_hi_base;
                        const uint32_t sym = (sh << 8) | (uint32_t)L::ro()[ki];
                        const uint32_t lo1 = ((sym * K0p) >> 8) & 0xFu;
                        const uint32_t lo5 = ((sym * K1p) >> 8) & 0xFu;
                        const float e0415 = __fadd_rd(L::e04s()[ki], __fadd_rd(F->min_e1_raw[lo1], F->min_e5_raw[lo5]));
                        if (e0415 <= ep_lim) {
                            smask |= (1u << it);
                            l_surv++;
                            const int bkt = quant_bkt(__fsub_rd(e0415, emin_0415));
                            v8_smem_red_add_s32(&bkt_cnt[bkt], 1);
                        }
                    }
                }
            }
            const int w_surv = __reduce_add_sync(V8_FULL, l_surv);
            if (v8_elect_one() && w_surv) v8_smem_red_add_s32(&F->n_surv, w_surv);
            __syncthreads();

            n_surv = F->n_surv;
            if (n_surv == 0) {
                if (tid <= L::NP) F->p_pref[tid] = 0;
                if (tid == 0) { F->nraw = 0; F->p_ovf = 0; }
                __syncthreads();
                return;
            }
            if (n_surv <= L::MAX_SURV && n_surv * 100 <= n_cand_pre * 95) {
                // Back up [o_bM .. o_after_ro) before surv_sc overlays o_ro_sc!
                const bool need_save = (F->bM_saved == 0);
                if (need_save) {
                    const uint4* const src4 = reinterpret_cast<const uint4*>(g_v8_smem + L::o_bM);
                    uint4* const dst4 = reinterpret_cast<uint4*>(F->bM_bak_ptr);
                    for (int i = tid; i < L::SLAB_U4; i += NT) dst4[i] = src4[i];
                }
                if (wid == 0) {
                    const int c = bkt_cnt[lane];
                    int inc = c;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int y = __shfl_up_sync(V8_FULL, inc, off);
                        if (lane >= off) inc += y;
                    }
                    F->bkt_off[lane] = (uint16_t)(inc - c);
                    if (lane == 31) F->bkt_off[32] = (uint16_t)inc;
                    bkt_cur[lane] = inc - c;
                }
                __syncthreads();
                if (tid == 0) { F->use_surv = 1; F->bM_saved = 1; F->bM_clobbered = 1; }
                __syncthreads();

                const float k4_lo = F->dp_k4_lo;
                const float em_oth1 = use_h1 ? F->emin[1] : F->emin[5];
                auto calc_qsq = [&](float de) __attribute__((always_inline)) -> uint32_t {
                    if (!(de > 0.0f)) return 0u;
                    const float qf = __fmul_rd(k4_lo, de);
                    const uint32_t qo = (qf >= 65535.0f) ? 65535u : (uint32_t)__float2int_rd(qf);
                    if (qo == 0u) return 0u;
                    uint32_t r = (uint32_t)__float2int_rd(sqrtf((float)qo));
                    if (r > 255u) r = 255u;
                    while (r * r > qo) --r;
                    while (r < 255u && (r + 1u) * (r + 1u) <= qo) ++r;
                    return r;
                };
                uint32_t m_it = smask;
                if (fast_1ki) {
                    float de04_my = 0.0f;
                    if (use_dp && m_it) {
                        const float e0_v = F->tab_err[0][(a_base_my & 0xFu) + ((a_base_my >> 4) & 0xFu)];
                        const float e4_v = F->tab_err[4][(b_base_my & 0xFu) + ((b_base_my >> 4) & 0xFu)];
                        de04_my = __fadd_rd(__fsub_rd(e0_v, F->emin[0]), __fsub_rd(e4_v, F->emin[4]));
                    }
                    #pragma unroll 1
                    while (m_it) {
                        const int u = __ffs(m_it) - 1;
                        m_it &= (m_it - 1u);
                        const uint32_t sym = ((uint32_t)u << 8) | sym_lo_my;
                        const uint32_t a_s = a_base_my + (uint32_t)u * K0p8;
                        const uint32_t b_s = b_base_my + (uint32_t)u * K1p8;
                        const float m1 = F->min_e1_raw[(a_s >> 8) & 0xFu];
                        const float m5 = F->min_e5_raw[(b_s >> 8) & 0xFu];
                        const float e0415 = __fadd_rd(e04_my, __fadd_rd(m1, m5));
                        const int bkt = quant_bkt(__fsub_rd(e0415, emin_0415));
                        const uint32_t q_sq = use_dp ? calc_qsq(__fadd_rd(de04_my, __fsub_rd(use_h1 ? m1 : m5, em_oth1))) : 0u;
                        const uint32_t sc_s1 = use_h1 ? b_s : a_s;
                        const int pos = v8_smem_atomic_add_s32(&bkt_cur[bkt], 1);
                        L::surv_sc()[pos] = (sc_s1 & 0xFFFFFF00u) | q_sq;
                        F->surv_sym_ptr[pos] = (uint16_t)sym;
                    }
                } else {
                    #pragma unroll 1
                    while (m_it) {
                        const int it = __ffs(m_it) - 1;
                        m_it &= (m_it - 1u);
                        const int idx = it * NT + tid;
                        const int ki = idx >> n_hi_sh;
                        const uint32_t sh = (((uint32_t)idx & n_hi_mask) << c_hi) | f_hi_base;
                        const uint32_t sym = (sh << 8) | (uint32_t)L::ro()[ki];
                        const uint32_t a_s = sym * K0p;
                        const uint32_t b_s = sym * K1p;
                        const float m1 = F->min_e1_raw[(a_s >> 8) & 0xFu];
                        const float m5 = F->min_e5_raw[(b_s >> 8) & 0xFu];
                        const float e0415 = __fadd_rd(L::e04s()[ki], __fadd_rd(m1, m5));
                        const int bkt = quant_bkt(__fsub_rd(e0415, emin_0415));
                        uint32_t q_sq = 0u;
                        if (use_dp) {
                            const float e0_v = F->tab_err[0][(a_s & 0xFu) + ((a_s >> 4) & 0xFu)];
                            const float e4_v = F->tab_err[4][(b_s & 0xFu) + ((b_s >> 4) & 0xFu)];
                            const float de04 = __fadd_rd(__fsub_rd(e0_v, F->emin[0]), __fsub_rd(e4_v, F->emin[4]));
                            q_sq = calc_qsq(__fadd_rd(de04, __fsub_rd(use_h1 ? m1 : m5, em_oth1)));
                        }
                        const uint32_t sc_s1 = use_h1 ? b_s : a_s;
                        const int pos = v8_smem_atomic_add_s32(&bkt_cur[bkt], 1);
                        L::surv_sc()[pos] = (sc_s1 & 0xFFFFFF00u) | q_sq;
                        F->surv_sym_ptr[pos] = (uint16_t)sym;
                    }
                }
                const int n_pad = (n_surv + 3) & ~3;
                if (tid < (n_pad - n_surv)) {
                    const int idx = n_surv + tid;
                    L::surv_sc()[idx] = 0x000000FFu;
                    F->surv_sym_ptr[idx] = 0;
                }
                use_surv = true;
                surv_scale = sc_bkt;
            }
            __syncthreads();
        }
    }

    if (use_surv) {
        q0_off = v8_smem_off(L::qlow_surv_base() + wid * L::Q_PER_WARP);
        asm("" : "+r"(q0_off));
    }
    int qn0 = 0;

    // Load-balanced task splitting across warps
    const int nw = (Kcur + 31) >> 5;
    constexpr int SPLIT_WAYS = (KSC == 12) ? 4 : 2;
    constexpr int NSP_MAX = (MODE == MODE_U4_V8) ? 0 : 16;
    const int ns_p = (nw > NSP_MAX) ? NSP_MAX : nw;
    const int n_tasks = ns_p * SPLIT_WAYS + (nw - ns_p);

    const uint32_t dp_nq_s2 = use_h1 ? dp_nq0 : dp_nq1;
    const uint32_t K_s2 = use_h1 ? K0p : K1p;
    auto pass_s2_q2 = [&](uint32_t sym, uint32_t gx, uint32_t r_s1, int lim12) __attribute__((always_inline)) -> bool {
        const uint32_t s = (gx << KSC) | sym;
        int acc = v8_dp4a_q2_1h(r_s1, dp_nq_s1, 0);
        acc = v8_dp4a_q2_1h(s * K_s2, dp_nq_s2, acc);
        return acc <= lim12;
    };

    auto drain_mask = [&](uint32_t h0, uint32_t h1, int kc, uint32_t jb_sh,
                          uint32_t gx, int lim12) __attribute__((always_inline)) {
        if constexpr (MODE == MODE_Q2 && !L::TWO_WORD_ROSC) {
            if (use_dp && !dp_imp && (h0 | h1)) {
                const uint32_t K_s1 = use_h1 ? K1p : K0p;
                auto filt32 = [&](uint32_t hm, uint32_t base_c) __attribute__((always_inline)) -> uint32_t {
                    uint32_t out = 0u;
                    while (hm) {
                        const uint32_t lsb = hm & (0u - hm);
                        hm &= (hm - 1u);
                        const uint32_t c_idx = base_c - v8_bfind_u32(lsb);
                        uint32_t sym, r_s1;
                        if (use_surv) {
                            const int idx = kc + (int)c_idx;
                            sym = (uint32_t)F->surv_sym_ptr[idx];
                            r_s1 = ((gx << KSC) | sym) * K_s1;
                        } else if constexpr (KSC == 10) {
                            const uint32_t ki = (uint32_t)kc + (c_idx >> 2);
                            const uint32_t sh = ((c_idx & 3u) << c_hi) | f_hi_base;
                            sym = (sh << 8) | (uint32_t)L::ro()[ki];
                            r_s1 = ((gx << KSC) | sym) * K_s1;
                        } else {
                            const uint32_t ki = (uint32_t)kc + (c_idx >> 4);
                            const uint32_t sh = ((c_idx & 15u) << c_hi) | f_hi_base;
                            sym = (sh << 8) | (uint32_t)L::ro()[ki];
                            r_s1 = ((gx << KSC) | sym) * K_s1;
                        }
                        if (pass_s2_q2(sym, gx, r_s1, lim12)) out |= lsb;
                    }
                    return out;
                };
                if (h0) h0 = filt32(h0, 31u);
                if (h1) h1 = filt32(h1, 63u);
            }
        }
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
            } else if (use_surv) {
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
            if (qn0 >= L::Q_FLUSH) {
                V8_SYNCWARP();
                flush_err8_2x_v8<MODE, KSC, KM, NT>(wid * L::Q_PER_WARP, L::Q_FLUSH);
                V8_SYNCWARP();
                qn0 -= L::Q_FLUSH;
                if (lane < qn0) {
                    uint32_t* const qb = (use_surv ? L::qlow_surv_base() : L::qlow_base()) + wid * L::Q_PER_WARP;
                    qb[lane] = qb[L::Q_FLUSH + lane];
                }
                V8_SYNCWARP();
                q_wr_b = q0_off + ((uint32_t)qn0 << 2);
            }
            m = __ballot_sync(V8_FULL, any_h != 0u);
        }
    };

    const uint32_t K_s1_8 = (MODE == MODE_Q2 && use_h1) ? K1p8 : K0p8;
    const uint32_t K_s1_12 = (MODE == MODE_Q2 && use_h1) ? (K1p << 12) : (K0p << 12);
    const uint32_t step_Ks1 = F->cur_step_Ks1;
    const uint32_t step_K0 = K0p8 << c_hi;
    const uint32_t step_K1 = K1p8 << c_hi;
    const uint32_t surv_sc_off = (L::MAX_SURV > 0) ? v8_smem_off(L::surv_sc()) : 0u;
    const uint32_t dp_nq_s1_m = dp_nq_s1 & 0xFFFFFF00u;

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
        const uint32_t gx = lane_act ? bG[j] : 0u;
        const uint32_t mu = lane_act ? bM[j] : 0x7F800000u;
        const float mj = __uint_as_float(mu);
        const float mmin_w = __uint_as_float(__reduce_min_sync(V8_FULL, mu));
        if (!(mmin_w < T)) continue;

        int k_lim;
        if (use_surv) {
            if (surv_scale <= 0.0f) {
                k_lim = n_surv;
            } else {
                const float T_safe = __fmul_ru(T, 1.00001f);
                const float rem_w = __fsub_ru(T_safe, __fadd_rd(mmin_w, F->emin_all));
                if (!(rem_w >= 0.0f)) continue;
                const int qlim_w = __float2int_ru(__fmul_ru(rem_w, surv_scale)) + 1;
                if (qlim_w < 0) continue;
                int bkt_lim = (qlim_w >> 3) + 1;
                if (bkt_lim > 32) bkt_lim = 32;
                k_lim = (int)F->bkt_off[bkt_lim];
            }
        } else if (T >= V8_QINF) {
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

        constexpr int K_ALIGN = 4;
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
        const uint32_t P_base = lane_act ? ((gx << L::HI_BITS) | f_hi_base) : 0u;
        const uint32_t hi_s1 = lane_act ? (use_surv ? (gx * K_s1_12) : (P_base * K_s1_8)) : 0u;

        int neg_thr1 = 1000000, lim12 = -1000000;
        if (lane_act && (mj < T)) {
            if (dp_imp) {
                neg_thr1 = 1000000; lim12 = -1000000;
            } else if (!use_dp) {
                neg_thr1 = -1000000; lim12 = 1000000;
            } else {
                const float dM_lo = __fsub_rd(mj, F->Mmin);
                const float km_lo = __fmul_rd(F->dp_k4_lo, dM_lo);
                if constexpr (MODE == MODE_U4_V8) {
                    const float rhs12_hi = __fsub_ru(F->dp_c12_hi, km_lo);
                    const int t12 = (rhs12_hi >= 200000.0f) ? 200000 : ((rhs12_hi <= -100000.0f) ? -100000 : __float2int_ru(rhs12_hi));
                    neg_thr1 = (t12 >= 200000) ? -1000000 : ((t12 <= -100000) ? 1000000 : -(t12 + 1));
                } else if constexpr (L::TWO_WORD_ROSC) {
                    const float rhs12_hi = __fsub_ru(F->dp_c12_hi, km_lo);
                    const int t12 = (rhs12_hi >= 100000.0f) ? 100000 : ((rhs12_hi <= -100000.0f) ? -100000 : __float2int_ru(rhs12_hi));
                    neg_thr1 = (t12 >= 100000) ? -1000000 : ((t12 <= -100000) ? 1000000 : -(t12 + 1));
                } else {
                    const float rhs1_hi = __fsub_ru(F->dp_c1_hi, km_lo);
                    const int t1 = (rhs1_hi >= 100000.0f) ? 100000 : ((rhs1_hi <= -100000.0f) ? -100000 : __float2int_ru(rhs1_hi));
                    neg_thr1 = (t1 >= 100000) ? -1000000 : ((t1 <= -100000) ? 1000000 : -(t1 + 1));
                    const float rhs12_hi = __fsub_ru(F->dp_c12_hi, km_lo);
                    lim12 = (rhs12_hi >= 100000.0f) ? 1000000 : ((rhs12_hi <= -100000.0f) ? -1000000 : __float2int_ru(rhs12_hi));
                }
            }
        }

        if constexpr (MODE == MODE_U4_V8 && KSC == 8) {
            auto score4_u4 = [&](uint4 sc, uint32_t& hmask) __attribute__((always_inline)) {
                const int s0 = v8_dp4a_u4(sc.x + hi_s1, dp_nq0, dp_nq1, neg_thr1);
                const int s1 = v8_dp4a_u4(sc.y + hi_s1, dp_nq0, dp_nq1, neg_thr1);
                const int s2 = v8_dp4a_u4(sc.z + hi_s1, dp_nq0, dp_nq1, neg_thr1);
                const int s3 = v8_dp4a_u4(sc.w + hi_s1, dp_nq0, dp_nq1, neg_thr1);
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
                drain_mask(h0, h1, kc, jb_sh, gx, lim12);
            }
            if (kc < k_end) {
                const int left = k_end - kc;
                uint32_t h0 = 0u, h1 = 0u;
                uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 2);
                const int nA = (left >= 32) ? 8 : ((left + 3) >> 2);
                const int nB = (left > 32) ? ((left - 32 + 3) >> 2) : 0;
                #pragma unroll 1
                for (int i = 0; i < nA; ++i) {
                    const uint4 scV = v8_ld_smem_u4(sc_off);
                    sc_off += 16u;
                    score4_u4(scV, h0);
                }
                if (left < 32) { h0 <<= (32 - 4 * nA); h0 &= ~(0xFFFFFFFFu >> left); }
                if (nB > 0) {
                    const int lb = left - 32;
                    #pragma unroll 1
                    for (int i = 0; i < nB; ++i) {
                        const uint4 scV = v8_ld_smem_u4(sc_off);
                        sc_off += 16u;
                        score4_u4(scV, h1);
                    }
                    if (lb < 32) { h1 <<= (32 - 4 * nB); h1 &= ~(0xFFFFFFFFu >> lb); }
                }
                drain_mask(h0, h1, kc, jb_sh, gx, lim12);
            }
        } else if constexpr (MODE == MODE_Q2 && KSC == 10) {
            // 1-stage full 8-value S=2 zero-clamping DP4A (ZERO filt32 divergence, ZERO spills!)
            const uint32_t hi0 = lane_act ? (P_base * K0p8) : 0u;
            const uint32_t hi1 = lane_act ? (P_base * K1p8) : 0u;
            auto score_ki_4 = [&](uint2 sc, uint32_t& hmask) __attribute__((always_inline)) {
                uint32_t r0 = sc.x + hi0;
                uint32_t r1 = sc.y + hi1;
                const int s0 = v8_dp4a_q2(r0, r1, dp_nq0, dp_nq1, neg_thr1);
                r0 += step_K0; r1 += step_K1;
                const int s1 = v8_dp4a_q2(r0, r1, dp_nq0, dp_nq1, neg_thr1);
                r0 += step_K0; r1 += step_K1;
                const int s2 = v8_dp4a_q2(r0, r1, dp_nq0, dp_nq1, neg_thr1);
                r0 += step_K0; r1 += step_K1;
                const int s3 = v8_dp4a_q2(r0, r1, dp_nq0, dp_nq1, neg_thr1);
                hmask = __funnelshift_l((uint32_t)s0, hmask, 1);
                hmask = __funnelshift_l((uint32_t)s1, hmask, 1);
                hmask = __funnelshift_l((uint32_t)s2, hmask, 1);
                hmask = __funnelshift_l((uint32_t)s3, hmask, 1);
            };
            int kc = k_beg;
            #pragma unroll 1
            for (; kc + 16 <= k_end; kc += 16) {
                uint32_t h0 = 0u, h1 = 0u;
                uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 3);
                uint4 scA = v8_ld_smem_u4(sc_off);
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    sc_off += 16u;
                    const uint4 scN = v8_ld_smem_u4(sc_off);
                    score_ki_4(make_uint2(scA.x, scA.y), h0);
                    score_ki_4(make_uint2(scA.z, scA.w), h0);
                    scA = scN;
                }
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    sc_off += 16u;
                    uint4 scN{};
                    if (it < 3) scN = v8_ld_smem_u4(sc_off);
                    score_ki_4(make_uint2(scA.x, scA.y), h1);
                    score_ki_4(make_uint2(scA.z, scA.w), h1);
                    scA = scN;
                }
                drain_mask(h0, h1, kc, jb_sh, gx, lim12);
            }
            if (kc < k_end) {
                const int left = k_end - kc;
                const int nA = (left >= 8) ? 8 : left;
                const int nB = (left > 8) ? (left - 8) : 0;
                uint32_t h0 = 0u, h1 = 0u;
                #pragma unroll 1
                for (int i = 0; i < nA; ++i) {
                    score_ki_4(L::ro_sc2()[kc + i], h0);
                }
                if (nA < 8) h0 <<= (32 - 4 * nA);
                if (nB > 0) {
                    #pragma unroll 1
                    for (int i = 0; i < nB; ++i) {
                        score_ki_4(L::ro_sc2()[kc + 8 + i], h1);
                    }
                    if (nB < 8) h1 <<= (32 - 4 * nB);
                }
                drain_mask(h0, h1, kc, jb_sh, gx, lim12);
            }
        } else if (use_surv) {
            auto score4_surv = [&](uint4 sc4, uint32_t& hmask) __attribute__((always_inline)) {
                const int s0 = v8_dp4a_q2_1h_s1(sc4.x + hi_s1, dp_nq_s1_m, neg_thr1);
                const int s1 = v8_dp4a_q2_1h_s1(sc4.y + hi_s1, dp_nq_s1_m, neg_thr1);
                const int s2 = v8_dp4a_q2_1h_s1(sc4.z + hi_s1, dp_nq_s1_m, neg_thr1);
                const int s3 = v8_dp4a_q2_1h_s1(sc4.w + hi_s1, dp_nq_s1_m, neg_thr1);
                hmask = __funnelshift_l((uint32_t)s0, hmask, 1);
                hmask = __funnelshift_l((uint32_t)s1, hmask, 1);
                hmask = __funnelshift_l((uint32_t)s2, hmask, 1);
                hmask = __funnelshift_l((uint32_t)s3, hmask, 1);
            };
            int kc = k_beg;
            #pragma unroll 1
            for (; kc + 64 <= k_end; kc += 64) {
                uint32_t h0 = 0u, h1 = 0u;
                uint32_t sc_off = surv_sc_off + ((uint32_t)kc << 2);
                uint4 scA = v8_ld_smem_u4(sc_off);
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint4 scB = v8_ld_smem_u4(sc_off + 16u);
                    score4_surv(scA, h0);
                    sc_off += 32u;
                    scA = v8_ld_smem_u4(sc_off);
                    score4_surv(scB, h0);
                }
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint4 scB = v8_ld_smem_u4(sc_off + 16u);
                    score4_surv(scA, h1);
                    sc_off += 32u;
                    if (it < 3) scA = v8_ld_smem_u4(sc_off);
                    score4_surv(scB, h1);
                }
                drain_mask(h0, h1, kc, jb_sh, gx, lim12);
            }
            if (kc < k_end) {
                const int left = k_end - kc;
                uint32_t h0 = 0u, h1 = 0u;
                uint32_t sc_off = surv_sc_off + ((uint32_t)kc << 2);
                const int nA = (left >= 32) ? 8 : ((left + 3) >> 2);
                const int nB = (left > 32) ? ((left - 32 + 3) >> 2) : 0;
                #pragma unroll 1
                for (int i = 0; i < nA; ++i) {
                    score4_surv(v8_ld_smem_u4(sc_off), h0);
                    sc_off += 16u;
                }
                if (left < 32) { h0 <<= (32 - 4 * nA); h0 &= ~(0xFFFFFFFFu >> left); }
                if (nB > 0) {
                    const int lb = left - 32;
                    #pragma unroll 1
                    for (int i = 0; i < nB; ++i) {
                        score4_surv(v8_ld_smem_u4(sc_off), h1);
                        sc_off += 16u;
                    }
                    if (lb < 32) { h1 <<= (32 - 4 * nB); h1 &= ~(0xFFFFFFFFu >> lb); }
                }
                drain_mask(h0, h1, kc, jb_sh, gx, lim12);
            }
        } else {
            auto score_ki_16 = [&](uint32_t sc_s1, uint32_t& hmask) __attribute__((always_inline)) {
                uint32_t r0 = sc_s1 + hi_s1;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const uint32_t r1 = r0 + step_Ks1;
                    const int s0 = v8_dp4a_q2_1h_s1(r0, dp_nq_s1_m, neg_thr1);
                    const int s1 = v8_dp4a_q2_1h_s1(r1, dp_nq_s1_m, neg_thr1);
                    hmask = __funnelshift_l((uint32_t)s0, hmask, 1);
                    hmask = __funnelshift_l((uint32_t)s1, hmask, 1);
                    r0 = r1 + step_Ks1;
                }
            };
            int kc = k_beg;
            #pragma unroll 1
            for (; kc + 4 <= k_end; kc += 4) {
                uint32_t h0 = 0u, h1 = 0u;
                const uint4 sc4 = v8_ld_smem_u4(ro_sc_off + ((uint32_t)kc << 2));
                score_ki_16(sc4.x, h0);
                score_ki_16(sc4.y, h0);
                score_ki_16(sc4.z, h1);
                score_ki_16(sc4.w, h1);
                drain_mask(h0, h1, kc, jb_sh, gx, lim12);
            }
            if (kc < k_end) {
                const int left = k_end - kc;
                uint32_t h0 = 0u, h1 = 0u;
                score_ki_16(L::ro_sc()[kc + 0], h0);
                if (left == 1) {
                    h0 <<= 16;
                } else if (left == 2) {
                    score_ki_16(L::ro_sc()[kc + 1], h0);
                } else {
                    score_ki_16(L::ro_sc()[kc + 1], h0);
                    score_ki_16(L::ro_sc()[kc + 2], h1);
                    h1 <<= 16;
                }
                drain_mask(h0, h1, kc, jb_sh, gx, lim12);
            }
        }
    }

    if (qn0 > 0) {
        V8_SYNCWARP();
        flush_err8_2x_v8<MODE, KSC, KM, NT>(wid * L::Q_PER_WARP, qn0);
    }
    finish_eval_v8();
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
    constexpr int P_STRIDE = L::P_STRIDE;
    constexpr int TOP_SH = L::LG - KSC;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x;
    const unsigned lt = v8_lanemask_lt();
    const uint32_t* const bG = L::bG();
    const uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const buf_uniq = F->buf_uniq_ptr;
    uint16_t* const buf_jb = F->buf_uniq_jb_ptr;
    uint32_t* const ht_u = L::ht_u();
    uint32_t* const ht_uc = L::ht_uc();
    uint32_t* const ht_tie = F->ht_tie_ptr;
    const uint16_t* const p_pref = F->p_pref;
    const uint4 ones4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

    const bool need_jb = (F->pass_is2 != 0) || (F->step_t > F->mid_step);
    if (tid == 0) F->hist_valid = 0;
    uint32_t l_min = 0x7F800000u, l_max = 0u;

    for (int pp = 0; pp < NP; ++pp) {
        const int c = (int)p_pref[pp + 1] - (int)p_pref[pp];
        if (c <= 0) continue;
        uint4* const u4 = reinterpret_cast<uint4*>(ht_u);
        uint4* const c4 = reinterpret_cast<uint4*>(ht_uc);
        uint4* const t4 = reinterpret_cast<uint4*>(ht_tie);
        for (int i = tid; i < HT_N / 4; i += NT) {
            u4[i] = ones4;
            c4[i] = ones4;
            if (need_jb) t4[i] = ones4;
        }
        __syncthreads();

        const uint2* const p_base = buf_raw + (size_t)pp * P_STRIDE;
        int ht_full = 0;
        for (int i = tid; i < c; i += NT) {
            const uint2 cl = p_base[i];
            const uint32_t g = ((bG[cl.y >> 12] << KSC) | (cl.y & 0xFFFu)) & L::MASK_G;
            uint32_t slot = (g * 0x85EBCA6Bu) >> L::HT_SHIFT;
            int probes = 0;
            #pragma unroll 1
            while (probes < HT_N) {
                const uint32_t prev = v8_smem_atomic_cas_u32(&ht_u[slot], 0xFFFFFFFFu, g);
                if (prev == 0xFFFFFFFFu || prev == g) break;
                slot = (slot + 1u) & L::HT_MASK;
                ++probes;
            }
            if (probes >= HT_N) ht_full = 1;
            else v8_smem_red_min_u32(&ht_uc[slot], cl.x);
        }
        if (__any_sync(V8_FULL, ht_full)) { if (v8_elect_one()) F->tile_ok = 0; }
        __syncthreads();
        if (!F->tile_ok) return;

        // Pass 2: exact smallest-s tie-breaking into ht_tie[slot] (skipped when anc_mode in {1,2}!)
        if (need_jb) {
            for (int i = tid; i < c; i += NT) {
                const uint2 cl = p_base[i];
                const uint32_t jb = cl.y >> 12;
                const uint32_t g = ((bG[jb] << KSC) | (cl.y & 0xFFFu)) & L::MASK_G;
                uint32_t slot = (g * 0x85EBCA6Bu) >> L::HT_SHIFT;
                #pragma unroll 1
                while (ht_u[slot] != g) {
                    slot = (slot + 1u) & L::HT_MASK;
                }
                if (cl.x == ht_uc[slot]) {
                    const uint32_t s_top = bG[jb] >> TOP_SH;
                    const uint32_t tk = (s_top << 12) | jb;
                    atomicMin(&ht_tie[slot], tk);
                }
            }
            __syncthreads();
        }

        // Pass 3: emit each occupied slot once as (cost, g_next) + buf_jb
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
                    if (out_i < L::BUF_UNIQ) {
                        buf_uniq[out_i] = make_uint2(uc, gv);
                        if (need_jb) buf_jb[out_i] = (uint16_t)(ht_tie[s] & 0xFFFu);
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
    constexpr int R_DEDUP = L::R_DEDUP;
    constexpr int M_MAX = L::M_MAX;
    constexpr int P_STRIDE = L::P_STRIDE;
    constexpr int TOP_SH = L::LG - KSC;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31;
    const uint32_t* const bG = L::bG();
    const uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const buf_uniq = F->buf_uniq_ptr;
    uint16_t* const buf_jb = F->buf_uniq_jb_ptr;
    uint32_t* const ht_u = L::ht_u();
    uint32_t* const ht_uc = L::ht_uc();
    int* const dhist = L::dhist();
    const uint16_t* const p_pref = F->p_pref;
    const uint4 ones4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    const bool need_jb = (F->pass_is2 != 0) || (F->step_t > F->mid_step);

    // Back up [o_bM .. o_after_ro) once per step before ht_u overwrites o_bM (race-free 2-sync!)
    const bool need_save = (F->bM_saved == 0);
    if (need_save) {
        const uint4* const src4 = reinterpret_cast<const uint4*>(g_v8_smem + L::o_bM);
        uint4* const dst4 = reinterpret_cast<uint4*>(F->bM_bak_ptr);
        for (int i = tid; i < L::SLAB_U4; i += NT) dst4[i] = src4[i];
    }
    __syncthreads();
    if (tid == 0) { F->bM_saved = 1; F->bM_clobbered = 1; }
    __syncthreads();

    const uint32_t rlo = F->umin_raw;
    const uint32_t rhi = F->umax_raw;
    const bool dhist_en = (!F->cur_all_fit) && (rlo < 0x7F800000u) && (rhi > rlo);
    const uint32_t dhist_lo = dhist_en ? rlo : 0u;
    const int dhist_sh = dhist_en ? v8_hist_shift_512(rhi - rlo) : 0;

    if (tid == 0) {
        F->cnt = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
        F->has_tie = 0;
        F->uniq_in_smem = 0;
        F->hist_valid = dhist_en ? 1 : 0;
        F->dhist_lo = dhist_lo;
        F->dhist_sh = (int8_t)dhist_sh;
    }

    const int my_pref_end = (lane < NP) ? (int)p_pref[lane + 1] : 0x3FFFFFFF;
    const bool any_large = __any_sync(V8_FULL, (lane < NP) && (((int)p_pref[lane + 1] - (int)p_pref[lane]) > M_MAX));
    if (any_large) {
        __syncthreads();
        dedup_large_step_v8<MODE, KSC, KM, NT>();
        return;
    }

    if (dhist_en) {
        for (int i = tid; i < V8_NBIN_SEL; i += NT) dhist[i] = 0;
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
        uint32_t slot = (g * 0x85EBCA6Bu) >> L::HT_SHIFT;
        const uint32_t stride = (g >> 9) | 1u;
        #pragma unroll 1
        while (true) {
            const uint32_t prev = v8_smem_atomic_cas_u32(&ht_u[slot], 0xFFFFFFFFu, g);
            if (prev == 0xFFFFFFFFu) {
                v8_smem_red_min_u32(&ht_uc[slot], uc);
                return slot;
            }
            if ((prev & 0x3FFFFFFFu) == g) {
                if (prev == g) v8_smem_red_or_u32(&ht_u[slot], 0x40000000u);
                v8_smem_red_min_u32(&ht_uc[slot], uc);
                return slot;
            }
            slot = (slot + stride) & L::HT_MASK;
        }
    };

    auto load_one_item = [&](int p_cur_v, int p_end_v, int g_off) __attribute__((always_inline)) -> uint2 {
        int pp = p_cur_v;
        if (pp + 8 < p_end_v && g_off >= (int)p_pref[pp + 8]) pp += 8;
        if (pp + 4 < p_end_v && g_off >= (int)p_pref[pp + 4]) pp += 4;
        if (pp + 2 < p_end_v && g_off >= (int)p_pref[pp + 2]) pp += 2;
        if (pp + 1 < p_end_v && g_off >= (int)p_pref[pp + 1]) pp += 1;
        return buf_raw[(size_t)pp * P_STRIDE + (size_t)(g_off - (int)p_pref[pp])];
    };

    auto ins_item = [&](uint2 cl) __attribute__((always_inline)) -> uint32_t {
        const uint32_t gv = ((bG[cl.y >> 12] << KSC) | (cl.y & 0xFFFu)) & L::MASK_G;
        return insert_u(cl.x, gv);
    };

    int p_end = 0, batch_n = 0;
    int p_cur = pick_batch(0, p_end, batch_n);
    if (p_cur >= NP || batch_n == 0) {
        if (tid == 0) F->hist_valid = 0;
        __syncthreads();
        return;
    }

    uint32_t l_min = 0x7F800000u, l_max = 0u;

    #pragma unroll 1
    while (true) {
        clear_ht();
        const int base_off = (int)p_pref[p_cur];
        // Zero-spill reg-packed R_DEDUP=4 (frees 6 regs: drops g0..3, packs s01/s23!)
        uint2 cl0{}, cl1{}, cl2{}, cl3{};
        const bool v0 = (tid < batch_n);
        const bool v1 = (tid + NT < batch_n);
        const bool v2 = (R_DEDUP >= 3) && (tid + 2 * NT < batch_n);
        const bool v3 = (R_DEDUP >= 4) && (tid + 3 * NT < batch_n);

        if (v0) cl0 = load_one_item(p_cur, p_end, base_off + tid);
        if (v1) cl1 = load_one_item(p_cur, p_end, base_off + tid + NT);
        if constexpr (R_DEDUP >= 3) {
            if (v2) cl2 = load_one_item(p_cur, p_end, base_off + tid + 2 * NT);
        }
        if constexpr (R_DEDUP >= 4) {
            if (v3) cl3 = load_one_item(p_cur, p_end, base_off + tid + 3 * NT);
        }
        __syncthreads();

        uint32_t s01 = v0 ? ins_item(cl0) : 0u;
        s01 |= ((v1 ? ins_item(cl1) : 0u) << 16);
        uint32_t s23 = 0u;
        if constexpr (R_DEDUP >= 3) {
            if (v2) s23 = ins_item(cl2);
        }
        if constexpr (R_DEDUP >= 4) {
            if (v3) s23 |= (ins_item(cl3) << 16);
        }
        __syncthreads();

        int local_tie = 0;
        auto check_slot = [&](uint2 cl, bool vk, uint32_t sk, bool& dk, bool& mk, bool& ek) __attribute__((always_inline)) {
            dk = false; mk = false; ek = false;
            if (vk) {
                dk = ((ht_u[sk] & 0x40000000u) != 0u);
                if (!dk) {
                    ek = true;
                } else {
                    const uint32_t pc = v8_smem_atomic_cas_u32(&ht_uc[sk], cl.x, cl.x | 0x80000000u);
                    if (pc == cl.x) { ek = true; mk = true; }
                    else if ((pc & 0x7FFFFFFFu) == cl.x) { mk = true; if (need_jb) local_tie = 1; }
                }
            }
        };
        bool d0, m0, e0, d1, m1, e1;
        bool d2 = false, m2 = false, e2 = false, d3 = false, m3 = false, e3 = false;
        check_slot(cl0, v0, s01 & 0xFFFFu, d0, m0, e0);
        check_slot(cl1, v1, s01 >> 16, d1, m1, e1);
        if constexpr (R_DEDUP >= 3) check_slot(cl2, v2, s23 & 0xFFFFu, d2, m2, e2);
        if constexpr (R_DEDUP >= 4) check_slot(cl3, v3, s23 >> 16, d3, m3, e3);
        if (need_jb && __any_sync(V8_FULL, local_tie)) { if (v8_elect_one()) v8_smem_red_or_u32(&F->has_tie, 1u); }

        int out_base = L::BUF_UNIQ;
        const int my_em = (int)e0 + (int)e1 + (int)e2 + (int)e3;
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
            out_base = base + (pfx - my_em);
            int out_i = out_base;
            auto emit_slot = [&](uint2 cl, uint32_t sk) __attribute__((always_inline)) -> bool {
                const bool in_b = (out_i < L::BUF_UNIQ);
                if (in_b) {
                    buf_uniq[out_i] = make_uint2(cl.x, ht_u[sk] & 0x3FFFFFFFu);
                    if (need_jb) buf_jb[out_i] = (uint16_t)(cl.y >> 12);
                    l_min = min(l_min, cl.x); l_max = max(l_max, cl.x);
                }
                ++out_i;
                return in_b;
            };
            auto agg_dhist = [&](bool ok_em, uint32_t uc) __attribute__((always_inline)) {
                if (dhist_en && ok_em && uc >= dhist_lo) {
                    const uint32_t hb = (uc - dhist_lo) >> dhist_sh;
                    if (hb < (uint32_t)V8_NBIN_SEL) v8_smem_red_add_s32(&dhist[hb], 1);
                }
            };
            const bool h0_ok = e0 && emit_slot(cl0, s01 & 0xFFFFu);
            agg_dhist(h0_ok, cl0.x);
            const bool h1_ok = e1 && emit_slot(cl1, s01 >> 16);
            agg_dhist(h1_ok, cl1.x);
            if constexpr (R_DEDUP >= 3) {
                const bool h2_ok = e2 && emit_slot(cl2, s23 & 0xFFFFu);
                agg_dhist(h2_ok, cl2.x);
            }
            if constexpr (R_DEDUP >= 4) {
                const bool h3_ok = e3 && emit_slot(cl3, s23 >> 16);
                agg_dhist(h3_ok, cl3.x);
            }
        }
        __syncthreads();

        if (need_jb && F->has_tie) {
            uint32_t* const ht_tie = F->ht_tie_ptr;
            uint4* const t4 = reinterpret_cast<uint4*>(ht_tie);
            for (int i = tid; i < HT_N / 4; i += NT) t4[i] = ones4;
            if (e0 && d0) ht_u[s01 & 0xFFFFu] = (uint32_t)out_base;
            if (e1 && d1) ht_u[s01 >> 16] = (uint32_t)(out_base + (int)e0);
            if constexpr (R_DEDUP >= 3) {
                if (e2 && d2) ht_u[s23 & 0xFFFFu] = (uint32_t)(out_base + (int)e0 + (int)e1);
            }
            if constexpr (R_DEDUP >= 4) {
                if (e3 && d3) ht_u[s23 >> 16] = (uint32_t)(out_base + (int)e0 + (int)e1 + (int)e2);
            }
            __syncthreads();
            if (m0) {
                const uint32_t jb = cl0.y >> 12;
                atomicMin(&ht_tie[s01 & 0xFFFFu], ((bG[jb] >> TOP_SH) << 12) | jb);
            }
            if (m1) {
                const uint32_t jb = cl1.y >> 12;
                atomicMin(&ht_tie[s01 >> 16], ((bG[jb] >> TOP_SH) << 12) | jb);
            }
            if constexpr (R_DEDUP >= 3) {
                if (m2) {
                    const uint32_t jb = cl2.y >> 12;
                    atomicMin(&ht_tie[s23 & 0xFFFFu], ((bG[jb] >> TOP_SH) << 12) | jb);
                }
            }
            if constexpr (R_DEDUP >= 4) {
                if (m3) {
                    const uint32_t jb = cl3.y >> 12;
                    atomicMin(&ht_tie[s23 >> 16], ((bG[jb] >> TOP_SH) << 12) | jb);
                }
            }
            __syncthreads();
            for (int s = tid; s < HT_N; s += NT) {
                const uint32_t tk = ht_tie[s];
                if (tk != 0xFFFFFFFFu) {
                    const int out_i = (int)ht_u[s];
                    if (out_i < L::BUF_UNIQ) buf_jb[out_i] = (uint16_t)(tk & 0xFFFu);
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
__device__ __forceinline__ void v8_parallel_scan_hist512_4w(const int* __restrict__ h, int need, bool save_sel_off) {
    using L = LayV8<MODE, KSC, KM, NT>;
    constexpr int Q_SCAN = V8_NBIN_SEL / NT;
    constexpr int NW = L::NW;
    FixedV8<MODE>* const F = L::F();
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
    const uint32_t* const bG = L::bG();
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
            v8_parallel_scan_hist512_4w<MODE, KSC, KM, NT>(L::hist(), need, false);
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
        return (bG[tag >> 12] << KSC) | (tag & 0xFFFu);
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
            if (idx < L::P_CAP) buf_raw[(size_t)part * L::P_STRIDE + (size_t)idx] = cl;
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
        const uint2 cl = buf_raw[(size_t)pp * L::P_STRIDE + (size_t)(i - (int)p_pref[pp])];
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
// Exact Bounded Small Step (Pass 2 constrained steps with Kcur*ns <= 4096)
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void exact_small_step_v8(const V8FastIO& io) {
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
    const uint32_t* const bG = L::bG();
    const uint32_t* const bM = L::bM();
    uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const buf_uniq = F->buf_uniq_ptr;

    if (N_trans <= V8_MAX_CAND) {
        for (int i = tid; i < N_trans; i += NT) {
            const int j = i >> ns_bits;
            const uint32_t si = (uint32_t)(i & (ns - 1));
            const uint32_t sym = (si << c_bits) | fl;
            const uint32_t s = (bG[j] << KSC) | sym;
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
            const float cost = __fadd_rn(__uint_as_float(bM[j]), se);
            const uint32_t ng = s & L::MASK_G;
            const uint32_t part = (ng * 0x9E3779B1u) >> 28;
            const int idx = v8_smem_atomic_add_s32(&F->p_cnt[part], 1);
            if (idx < L::P_CAP) {
                buf_raw[(size_t)part * L::P_STRIDE + (size_t)idx] =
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

    if (N_trans > L::BUF_UNIQ) {
        if (tid == 0) F->tile_ok = 0;
        __syncthreads();
        return;
    }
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
        const uint32_t s = (bG[j] << KSC) | sym;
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
        const float cost = __fadd_rn(__uint_as_float(bM[j]), se);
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
// Direct-Scatter 512-bin select_beam (fused dhist + uint2 cu_reg[8] single-pass!)
// ============================================================================

template <int MODE, int KSC, int KM, int NT>
__device__ __noinline__ void select_beam_v8(const V8FastIO& io) {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int cnt = F->cnt, K = io.K;
    const bool all = (cnt <= K);
    const uint2* const buf_uniq = F->buf_uniq_ptr;
    const uint16_t* const buf_jb = F->buf_uniq_jb_ptr;
    uint32_t* const bG = L::bG();
    uint32_t* const bM = L::bM();

    constexpr int R_CACHE = (NT == 512) ? 4 : ((KM <= 512) ? 4 : 6);
    uint2 cu_reg[R_CACHE];
    #pragma unroll
    for (int r = 0; r < R_CACHE; ++r) {
        const int i = r * NT + tid;
        cu_reg[r] = (i < cnt) ? buf_uniq[i] : make_uint2(0x7F800000u, 0u);
    }
    // Compile-time unrolled iteration over cu_reg[0..R_CACHE-1] (ZERO local-memory spills!)
    // + warp-uniform scalar tail for any cnt > R_CACHE * NT.
    auto for_each_cu = [&](auto&& fn) __attribute__((always_inline)) {
        #pragma unroll
        for (int r = 0; r < R_CACHE; ++r) {
            if (r * NT >= cnt) break;
            const int i = r * NT + tid;
            fn(i, i < cnt, cu_reg[r]);
        }
        #pragma unroll 1
        for (int base_i = R_CACHE * NT; base_i < cnt; base_i += NT) {
            const int i = base_i + tid;
            const bool v = (i < cnt);
            fn(i, v, v ? buf_uniq[i] : make_uint2(0x7F800000u, 0u));
        }
    };

    const uint32_t umin0 = F->umin;
    const uint32_t umax0 = F->umax;
    const bool sel_sorted = (!all && umax0 > umin0);
    const bool use_dhist = sel_sorted && (F->hist_valid != 0) &&
                           (umin0 >= F->dhist_lo) &&
                           (((umax0 - F->dhist_lo) >> F->dhist_sh) < (uint32_t)V8_NBIN_SEL);
    const uint32_t hist0_lo = use_dhist ? F->dhist_lo : umin0;
    uint32_t edge_lo = 0u;
    int sh = 0, sh0 = 0;
    unsigned long long cut = ~0ull;
    bool need_max_reduce = false;

    if (!all) {
        edge_lo = hist0_lo;
        int need = K, m_eb = cnt;

        if (umax0 > umin0) {
            sh0 = use_dhist ? F->dhist_sh : v8_hist_shift_512(umax0 - umin0 + 1u);
            sh = sh0;
            bool first_round = true;
            while (true) {
                const int* h_src;
                if (first_round && use_dhist) {
                    h_src = L::dhist();
                } else {
                    for (int i = tid; i < V8_NBIN_SEL; i += NT) L::hist()[i] = 0;
                    __syncthreads();
                    for_each_cu([&](int i, bool v, uint2 cu) __attribute__((always_inline)) {
                        (void)i;
                        if (v && cu.x >= edge_lo && ((cu.x - edge_lo) >> sh) < (uint32_t)V8_NBIN_SEL) {
                            v8_smem_red_add_s32(&L::hist()[(int)((cu.x - edge_lo) >> sh)], 1);
                        }
                    });
                    __syncthreads();
                    h_src = L::hist();
                }
                v8_parallel_scan_hist512_4w<MODE, KSC, KM, NT>(h_src, need, first_round && sel_sorted);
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
                for_each_cu([&](int i, bool v, uint2 cu) __attribute__((always_inline)) {
                    (void)i;
                    if (v && cu.x >= edge_lo && ((cu.x - edge_lo) >> sh) == 0u) {
                        edge[v8_smem_atomic_add_s32(&F->ecur, 1)] =
                            ((unsigned long long)cu.x << 32) | (unsigned long long)cu.y;
                    }
                });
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
                    for_each_cu([&](int i, bool v, uint2 cu) __attribute__((always_inline)) {
                        (void)i;
                        if (v && cu.x == edge_lo && cu.y >= u_lo && ((cu.y - u_lo) >> u_sh) < 256u) {
                            v8_smem_red_add_s32(&L::hist()[(int)((cu.y - u_lo) >> u_sh)], 1);
                        }
                    });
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
                    for_each_cu([&](int i, bool v, uint2 cu) __attribute__((always_inline)) {
                        (void)i;
                        if (v && cu.x == edge_lo && cu.y >= u_lo && ((cu.y - u_lo) >> u_sh) == 0u) {
                            edge[v8_smem_atomic_add_s32(&F->ecur, 1)] =
                                ((unsigned long long)edge_lo << 32) | (unsigned long long)cu.y;
                        }
                    });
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

    int* const sel_off = L::sel_off();
    uint16_t* const s_jb = L::s_jb();
    uint32_t l_max = 0u;
    const unsigned lt = v8_lanemask_lt();
    const int t = F->step_t;
    const int mid_step = F->mid_step;
    const int anc_mode = (F->pass_is2 != 0) ? 0 : ((t < mid_step) ? 1 : ((t == mid_step) ? 2 : 3));
    uint32_t* const dst_ptr = (anc_mode == 0)
        ? (F->bt_tile + (size_t)t * (size_t)K)
        : ((anc_mode >= 2) ? ((t & 1) ? (F->bt_tile + K) : F->bt_tile) : nullptr);
    const uint32_t* const anc_src = (anc_mode == 3) ? (((t - 1) & 1) ? (F->bt_tile + K) : F->bt_tile) : nullptr;

    if (tid == 0) { F->anc_min = 0xFFFFFFFFu; F->anc_max = 0u; }
    __syncthreads();

    auto write_sel = [&](int k, int src_i, uint32_t uc, uint32_t gv) __attribute__((always_inline)) {
        bG[k] = gv;
        bM[k] = uc;
        if (need_max_reduce) l_max = max(l_max, uc);
        if (anc_mode == 0 || anc_mode == 3) s_jb[k] = buf_jb[src_i];
    };

    if (sel_sorted) {
        int l_ecur = 0;
        for_each_cu([&](int i, bool v, uint2 cu) __attribute__((always_inline)) {
            if (v && (cu.x < edge_lo || (((cu.x - edge_lo) >> sh) == 0u &&
                ((((unsigned long long)cu.x << 32) | (unsigned long long)cu.y) <= cut)))) {
                l_ecur++;
                const uint32_t b0 = (cu.x - hist0_lo) >> sh0;
                const int k = v8_smem_atomic_add_s32(&sel_off[b0], 1);
                if (k < K) write_sel(k, i, cu.x, cu.y);
            }
        });
        const int we = __reduce_add_sync(V8_FULL, l_ecur);
        if (v8_elect_one() && we) v8_smem_red_add_s32(&F->ecur, we);
    } else {
        for_each_cu([&](int i, bool v, uint2 cu) __attribute__((always_inline)) {
            bool sel = false;
            if (v) {
                if (all || cu.x < edge_lo) sel = true;
                else if (((cu.x - edge_lo) >> sh) == 0u) {
                    sel = ((((unsigned long long)cu.x << 32) | (unsigned long long)cu.y) <= cut);
                }
            }
            const unsigned bb = __ballot_sync(V8_FULL, sel);
            if (bb) {
                int bw = 0;
                if (v8_elect_one()) bw = v8_smem_atomic_add_s32(&F->ecur, __popc(bb));
                bw = __shfl_sync(V8_FULL, bw, 0);
                if (sel) {
                    const int k = bw + __popc(bb & lt);
                    if (k < K) write_sel(k, i, cu.x, cu.y);
                }
            }
        });
    }
    if (need_max_reduce) {
        const uint32_t r_max = __reduce_max_sync(V8_FULL, l_max);
        if (v8_elect_one()) v8_smem_red_max_u32(&F->umax_sel, r_max);
    }
    __syncthreads();

    const int n_out = all ? cnt : K;
    if (F->ecur != n_out) {
        if (tid == 0) F->tile_ok = 0;
        __syncthreads();
        return;
    }

    // 100%-coalesced global emit pass (eliminates scattered 4B global writes!)
    if (anc_mode == 0) {
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t bt_val = ((uint32_t)s_jb[k] << 12) | (bG[k] & L::MASK_SYM);
            __stcs(&dst_ptr[k], bt_val);
        }
    } else if (anc_mode == 2 || anc_mode == 3) {
        uint32_t amin = 0xFFFFFFFFu, amax = 0u;
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t av = (anc_mode == 2) ? bG[k] : anc_src[s_jb[k]];
            dst_ptr[k] = av;
            amin = min(amin, av);
            amax = max(amax, av);
        }
        const uint32_t wmin = __reduce_min_sync(V8_FULL, amin);
        const uint32_t wmax = __reduce_max_sync(V8_FULL, amax);
        if (v8_elect_one() && wmax >= wmin) {
            v8_smem_red_min_u32(&F->anc_min, wmin);
            v8_smem_red_max_u32(&F->anc_max, wmax);
        }
        __syncthreads();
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
__device__ __noinline__ void run_pass_v8(const V8FastIO& io) {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nsteps = io.nsteps;
    const int mid_step = (nsteps >> 1) - 1;

    if (tid == 0) {
        const uint32_t g0 = F->pass_is2 ? (F->o_state & L::MASK_G) : 0u;
        L::bG()[0] = g0;
        L::bM()[0] = 0u;
        F->Kcur = 1;
        F->Mmin = 0.0f; F->Mspan = 0.0f;
        F->D = (MODE == MODE_U4_V8) ? 16.0f : 8.0f;
        F->rho = (KSC == 12) ? 1.5f : 1.1f;
        F->cal = 1.0f;
        F->fail = 0; F->step_t = 0; F->mid_step = mid_step;
        F->anc_min = 0u; F->anc_max = 1u;
    }
    __syncthreads();

    #pragma unroll 1
    while (F->step_t < nsteps) {
        const int t = F->step_t;

        // Pass 2 final step (t == nsteps - 1): ns == 1, ALL transitions share g == o_state!
        if (F->pass_is2 && t == nsteps - 1) {
            int tx = t + F->pass_roll;
            if (tx >= nsteps) tx -= nsteps;
            const int ph = tx & 3;
            const uint32_t K0p = D_K0[ph], K1p = D_K1[ph];
            const float* const xt = F->x_tile + 8 * tx;
            for (int idx = tid; idx < 8 * L::NC; idx += NT) {
                const int v = idx / L::NC;
                const int c = idx - v * L::NC;
                const float xv = __ldg(&xt[v]);
                const float qv = (float)(io.sc * c);
                const float d = xv - (qv - io.centre) * io.unit;
                F->tab_err[v][c] = d * d;
            }
            __syncthreads();

            const uint32_t sym = F->o_state & L::MASK_SYM;
            const int Kcur = F->Kcur;
            const uint32_t* const bG = L::bG();
            const uint32_t* const bM = L::bM();
            uint64_t best_key = ~0ull;
            int best_j = -1;
            for (int j = tid; j < Kcur; j += NT) {
                const uint32_t s = (bG[j] << KSC) | sym;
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
                const float cost = __fadd_rn(__uint_as_float(bM[j]), se);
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
                        F->bt_tile[(size_t)t * (size_t)io.K + 0] = ((uint32_t)bj << 12) | sym;
                        F->besti = 0;
                    }
                }
            }
            __syncthreads();
            return;
        }

        prepare_v8<MODE, KSC, KM, NT>(io);

        // Fast exact bounded path for constrained Pass-2 tail steps with Kcur*ns <= 8192 (e.g. fq1p5 t=30!)
        if (F->pass_is2 && F->cur_c_bits > 0 && (int64_t)F->Kcur * (int64_t)F->cur_ns <= (int64_t)L::BUF_UNIQ) {
            exact_small_step_v8<MODE, KSC, KM, NT>(io);
            if (!F->tile_ok) return;
            if (F->cnt <= 0) { if (tid == 0) F->tile_ok = 0; __syncthreads(); return; }
            if (tid == 0) { F->next_rho = F->rho; F->next_cal = F->cal; }
            __syncthreads();
            select_beam_v8<MODE, KSC, KM, NT>(io);
            if (!F->tile_ok) return;
            if (tid == 0) F->step_t++;
            __syncthreads();
            continue;
        }

        const bool is_p1_last = (!F->pass_is2 && t == nsteps - 1);
        const int need_k = is_p1_last ? 1 : io.K;

        while (true) {
            if (F->attempt > 0) {
                if (F->bM_clobbered) {
                    const uint4* const src4 = reinterpret_cast<const uint4*>(F->bM_bak_ptr);
                    uint4* const dst4 = reinterpret_cast<uint4*>(g_v8_smem + L::o_bM);
                    for (int i = tid; i < L::SLAB_U4; i += NT) dst4[i] = src4[i];
                    __syncthreads();
                    if (tid == 0) F->bM_clobbered = 0;
                    __syncthreads();
                }
                if (tid == 0) F->pred_start_try = 0;
                __syncthreads();
                predict_T32_v8<MODE, KSC, KM, NT>();
            }
            if (F->fail) {
                if (tid == 0) F->tile_ok = 0;
                __syncthreads();
                return;
            }

            eval_hits_v8<MODE, KSC, KM, NT>(io);

            if (F->p_ovf || (F->Kcur > 1 && F->nraw > L::BUF_UNIQ)) {
                __syncthreads();
                if (tid == 0) {
                    if (F->cur_all_fit || F->Kcur == 1 || F->attempt >= 31) {
                        F->tile_ok = 0;
                    } else {
                        const float raw = (float)max(F->nraw, V8_MAX_CAND + 1);
                        const float pt = F->cur_ptarget;
                        const float want = is_p1_last ? 16.0f : ((float)io.K * io.tmul);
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

            const int raw_cnt = raw_before_trim;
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
                    const float want = is_p1_last ? 16.0f : ((float)io.K * io.tmul);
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
        if (is_p1_last) {
            const int nu = F->cnt;
            const uint2* const buf_uniq = F->buf_uniq_ptr;
            const uint16_t* const buf_jb = F->buf_uniq_jb_ptr;
            const uint32_t* const anc_src = ((t - 1) & 1) ? (F->bt_tile + io.K) : F->bt_tile;
            uint64_t best = ~0ull;
            uint32_t best_jb = 0u;
            for (int i = tid; i < nu; i += NT) {
                const uint2 cl = buf_uniq[i];
                const uint32_t jb = (uint32_t)buf_jb[i];
                const uint64_t kv = ((uint64_t)cl.x << 32) | (uint64_t)cl.y;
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
            return;
        }

        select_beam_v8<MODE, KSC, KM, NT>(io);
        if (!F->tile_ok) return;

        // Pass-1 exact early exit when all beam states share the same midpoint ancestor
        if (!F->pass_is2 && t >= mid_step && F->anc_min == F->anc_max) {
            if (tid == 0) F->o_state = F->anc_min;
            __syncthreads();
            return;
        }

        if (tid == 0) F->step_t++;
        __syncthreads();
    }
}

// ============================================================================
// Persistent CTA Kernel (NT = 128, 7-8 CTAs/SM on sm_80!)
// ============================================================================

template <int MODE, int KSC, int KM, int NT, int MIN_BLKS>
__global__ void __launch_bounds__(NT, MIN_BLKS) fitq2_v8_fast_kernel(
    V8FastIO io) {
    using L = LayV8<MODE, KSC, KM, NT>;
    FixedV8<MODE>* const F = L::F();
    const int tid = threadIdx.x;
    const int nsteps = io.nsteps;
    const int n_vals = nsteps * 8;
    const int total_work = io.B * io.n_starts;

    if (tid == 0) {
        const size_t per_blk = (size_t)L::pool_words_per_blk(io.K, nsteps);
        uint32_t* p = io.pool + (size_t)blockIdx.x * per_blk;
        F->bt_tile = p; p += (size_t)nsteps * (size_t)io.K;
        if ((reinterpret_cast<uintptr_t>(p) & 7u) != 0u) p++;
        F->buf_raw_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * L::BUF_RAW);
        F->buf_uniq_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * L::BUF_UNIQ);
        F->buf_uniq_jb_ptr = reinterpret_cast<uint16_t*>(p); p += (size_t)((L::BUF_UNIQ + 1) / 2);
        F->ht_tie_ptr = p; p += 2048;
        F->surv_sym_ptr = (KSC == 12) ? reinterpret_cast<uint16_t*>(p) : nullptr;
        if constexpr (KSC == 12) p += 2048;
        while ((reinterpret_cast<uintptr_t>(p) & 15u) != 0u) p++;
        F->bM_bak_ptr = p;
    }
    __syncthreads();

    #pragma unroll 1
    for (int iter = 0;; ++iter) {
        if (tid == 0) {
            const int w = io.persistent ? atomicAdd(io.tile_ctr, 1) : ((iter == 0) ? (int)blockIdx.x : total_work);
            F->work_idx = w;
            F->tile_b = w / io.n_starts;
            F->start_s = w - F->tile_b * io.n_starts;
            F->tile_ok = 1;
            F->bad_nf = 0;
            F->bad_x = 0;
            F->x_tile = io.X + (size_t)F->tile_b * (size_t)n_vals;
        }
        __syncthreads();

        const int w = F->work_idx;
        if (w >= total_work) break;
        const int b = F->tile_b;
        const int s_idx = F->start_s;

        const float* const xp = F->x_tile;
        for (int i = tid; i < n_vals; i += NT) {
            const float xv = __ldg(&xp[i]);
            if (!isfinite(xv)) v8_smem_red_or_u32(&F->bad_nf, 1u);
            else if (fabsf(xv) > V8_X_LIMIT) v8_smem_red_or_u32(&F->bad_x, 1u);
        }
        __syncthreads();

        if (F->bad_nf) {
            if (io.n_starts == 1) {
                for (int t = tid; t < nsteps; t += NT) io.states_out[(size_t)b * nsteps + t] = 0;
                if (tid == 0) io.status_out[b] = -999999;
            } else {
                if (tid == 0) {
                    io.stat_all[w] = -999999;
                    io.mse_all[w] = V8_QINF;
                }
            }
            __syncthreads();
            continue;
        }
        if (F->bad_x) {
            if (tid == 0) {
                const int ri = atomicAdd(io.retry_cnt, 1);
                io.retry_idx[ri] = w;
            }
            __syncthreads();
            continue;
        }

        const int roll0 = io.rolls[s_idx];
        const int roll1 = (roll0 + (nsteps >> 1)) % nsteps;

        // Local copy prevents CUDA 13.1 from emitting cvta.param.u64 when passing
        // io by const reference to __noinline__ run_pass_v8 (faults on sm_120).
        V8FastIO io_copy = io;
        // Pass 1 & Pass 2 in a single non-unrolled loop (halves SASS I-cache footprint!)
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1 && !F->tile_ok) break;
            if (tid == 0) { F->pass_is2 = pass; F->pass_roll = (pass == 0) ? roll1 : roll0; }
            __syncthreads();
            run_pass_v8<MODE, KSC, KM, NT>(io_copy);
        }

        if (!F->tile_ok) {
            if (tid == 0) {
                const int ri = atomicAdd(io.retry_cnt, 1);
                io.retry_idx[ri] = w;
            }
            __syncthreads();
            continue;
        }

        // Backtrack Pass 2 in thread 0, then parallelize step decode/unroll across tid < nsteps
        // while preserving exact sequential FP64 MSE sum order 0..n_vals-1 in thread 0.
        uint32_t* const st_rev = reinterpret_cast<uint32_t*>(g_v8_smem + L::o_scratch);
        uint16_t* const syms   = reinterpret_cast<uint16_t*>(st_rev + 64);
        float* const step_e    = reinterpret_cast<float*>(st_rev + 128);
        if (tid == 0) {
            int cur = F->besti;
            const uint32_t* const bt = F->bt_tile;
            for (int t = nsteps - 1; t >= 0; --t) {
                const uint32_t ent = bt[(size_t)t * (size_t)io.K + cur];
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
        if (io.n_starts == 1) {
            if (tid < nsteps) {
                int tx = tid + roll0;
                if (tx >= nsteps) tx -= nsteps;
                io.states_out[(size_t)b * nsteps + tx] = (int64_t)(uint64_t)st_rev[tid];
            }
            if (tid == 0) io.status_out[b] = 0;
        } else {
            if (tid < nsteps) {
                int tx = tid + roll0;
                if (tx >= nsteps) tx -= nsteps;
                const int ph = tx & 3;
                const uint32_t sv = st_rev[tid];
                io.st_all[(size_t)w * nsteps + tx] = sv;
                uint32_t cw0, cw1;
                if constexpr (MODE == MODE_U4_V8) {
                    const uint32_t A = sv * D_K0[ph];
                    cw0 = A & 0x0F0F0F0Fu; cw1 = (A >> 4) & 0x0F0F0F0Fu;
                } else {
                    const uint32_t A = sv * D_K0[ph], B = sv * D_K1[ph];
                    cw0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
                    cw1 = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
                }
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int cv = (int)((cw0 >> (8 * e)) & 0xFFu);
                    const float xv = __ldg(&xp[8 * tx + e]);
                    const float qv = (float)(io.sc * cv);
                    const float d = xv - (qv - io.centre) * io.unit;
                    step_e[tid * 8 + e] = d * d;
                }
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int cv = (int)((cw1 >> (8 * e)) & 0xFFu);
                    const float xv = __ldg(&xp[8 * tx + 4 + e]);
                    const float qv = (float)(io.sc * cv);
                    const float d = xv - (qv - io.centre) * io.unit;
                    step_e[tid * 8 + 4 + e] = d * d;
                }
            }
            __syncthreads();
            if (tid == 0) {
                double se = 0.0;
                for (int i = 0; i < n_vals; ++i) se += (double)step_e[i];
                io.mse_all[w] = (float)(se / (double)n_vals);
                io.stat_all[w] = 0;
            }
        }
        __syncthreads();
    }
}
