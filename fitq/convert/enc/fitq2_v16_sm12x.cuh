// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// Search kernels of fitq2_v16_fused.cu (fq0p5, fq0p75) for sm_120 / sm_121. That file includes this one in the place of its
// own search kernels when build.py compiles for those two; the fallback kernel, the LDLQ wrapper and the host code are shared.
// The states are the same bit for bit.

#pragma once

__device__ __forceinline__ uint32_t v16_byte1(uint32_t x) { return __byte_perm(x, 0u, 0x4441u); }
__device__ __forceinline__ uint32_t v16_byte2(uint32_t x) { return __byte_perm(x, 0u, 0x4442u); }
__device__ __forceinline__ int v16_hist_shift_256(uint32_t span) { return fitq2_hist_shift_n(span, 8); }

// Exact V=16 2x-ILP pair step error (exact same sequential __fadd_rn order for both A0 & A1, 2x lower latency!)
template <bool IS_TERN>
__device__ __forceinline__ void exact_step_e_v16_pair(
    uint32_t A0, uint32_t A1, const float (&tab_err)[16][4], float& e0, float& e1) {
    const uint32_t S0 = IS_TERN ? (A0 - ((A0 >> 1) & 0x55555555u)) : A0;
    const uint32_t S1 = IS_TERN ? (A1 - ((A1 >> 1) & 0x55555555u)) : A1;
    e0 = tab_err[0][S0 & 3u];              e1 = tab_err[0][S1 & 3u];
    e0 = __fadd_rn(e0, tab_err[1][(S0 >> 8) & 3u]);  e1 = __fadd_rn(e1, tab_err[1][(S1 >> 8) & 3u]);
    e0 = __fadd_rn(e0, tab_err[2][(S0 >> 16) & 3u]); e1 = __fadd_rn(e1, tab_err[2][(S1 >> 16) & 3u]);
    e0 = __fadd_rn(e0, tab_err[3][(S0 >> 24) & 3u]); e1 = __fadd_rn(e1, tab_err[3][(S1 >> 24) & 3u]);
    e0 = __fadd_rn(e0, tab_err[4][(S0 >> 2) & 3u]);  e1 = __fadd_rn(e1, tab_err[4][(S1 >> 2) & 3u]);
    e0 = __fadd_rn(e0, tab_err[5][(S0 >> 10) & 3u]); e1 = __fadd_rn(e1, tab_err[5][(S1 >> 10) & 3u]);
    e0 = __fadd_rn(e0, tab_err[6][(S0 >> 18) & 3u]); e1 = __fadd_rn(e1, tab_err[6][(S1 >> 18) & 3u]);
    e0 = __fadd_rn(e0, tab_err[7][(S0 >> 26) & 3u]); e1 = __fadd_rn(e1, tab_err[7][(S1 >> 26) & 3u]);
    e0 = __fadd_rn(e0, tab_err[8][(S0 >> 4) & 3u]);  e1 = __fadd_rn(e1, tab_err[8][(S1 >> 4) & 3u]);
    e0 = __fadd_rn(e0, tab_err[9][(S0 >> 12) & 3u]); e1 = __fadd_rn(e1, tab_err[9][(S1 >> 12) & 3u]);
    e0 = __fadd_rn(e0, tab_err[10][(S0 >> 20) & 3u]); e1 = __fadd_rn(e1, tab_err[10][(S1 >> 20) & 3u]);
    e0 = __fadd_rn(e0, tab_err[11][(S0 >> 28) & 3u]); e1 = __fadd_rn(e1, tab_err[11][(S1 >> 28) & 3u]);
    e0 = __fadd_rn(e0, tab_err[12][(S0 >> 6) & 3u]);  e1 = __fadd_rn(e1, tab_err[12][(S1 >> 6) & 3u]);
    e0 = __fadd_rn(e0, tab_err[13][(S0 >> 14) & 3u]); e1 = __fadd_rn(e1, tab_err[13][(S1 >> 14) & 3u]);
    e0 = __fadd_rn(e0, tab_err[14][(S0 >> 22) & 3u]); e1 = __fadd_rn(e1, tab_err[14][(S1 >> 22) & 3u]);
    e0 = __fadd_rn(e0, tab_err[15][(S0 >> 30) & 3u]); e1 = __fadd_rn(e1, tab_err[15][(S1 >> 30) & 3u]);
}

struct alignas(16) FixedV16 {
    // 8-byte pointers + cut (96 B)
    const float* x_tile;
    uint32_t* bt_tile;
    uint2* buf_raw_ptr;
    uint2* buf_uniq_ptr;      // (cost_u32, g_next)
    uint16_t* buf_uniq_jb_ptr;// parent slot jb for direct-scatter select_beam
    uint16_t* ro_sym_ptr;     // TERN: surviving sym table (global L2-resident, read only on flushed hits)
    unsigned long long* tie_tmp_ptr;
    uint32_t* tie_out_ptr;
    uint32_t* sel_dst_ptr;
    const uint32_t* sel_src_anc;
    uint32_t* bM_bak_ptr;     // 16B-aligned backup of bM[0..Kcur-1] when ht_u overlays o_bM
    unsigned long long cut;

    // Exact per-weight squared error table (256 B)
    float tab_err[16][4];

    // Byte-group screen + beam & predictor floats (96 B)
    float B_min[5];           // [B0, B1lo/B1, B1hi/B2, B2/B3, B3/0]
    float emin_all_rd;
    float emin_rest_rd;
    float q8_scale;
    float T_safe;
    float Mmin, Mspan, T, D, base, T_lo, T_hi;
    float rho, cal, next_rho, next_cal, step_rho, step_cal;
    float cur_tmul, cur_ptarget;

    // 32-bit scalars & atomic targets (156 B)
    int n_surv;
    uint32_t forced_low;
    uint32_t cur_K0p, cur_K0p_sh;
    int cnt, next, ecur, tile_ok, tile_b, start_idx;
    uint32_t dhist_lo, has_tie, bad_nf, bad_x;
    uint32_t o_state, umin, umax, umin_raw, umax_raw, umax_sel, ub, anc_min, anc_max;
    int p_cnt[NP];

    // 16-bit arrays & counters (126 B)
    uint16_t p_pref[NP + 1];
    uint16_t bkt_off[33];     // 32-bucket counting sort offsets (n_surv <= 4096)
    int16_t K, Kcur, nraw, raw_before_trunc, n_sym_step;
    int16_t eb, prev_acc, m_eb, besti, nsteps, pass_n_loop, roll0, roll_cur;

    // 8-bit flags (21 B)
    int8_t use_q8, s1_drop, raw_truncated, p1_last_step, c_bits;
    int8_t attempt, flag, fail, cur_ph, cur_all_fit, pass_is2;
    int8_t p_ovf, p_large, sel_anc_mode, sel_upd_cal, cur_need_jb, hist_valid, dhist_sh, p1_done_early;
    int8_t bM_saved, bM_clobbered;
};
static_assert(sizeof(FixedV16) <= 752, "FixedV16 must fit <= 752 B for fq0p75 Q_FLUSH=48 at 4 CTAs/SM");

template <int KM, bool IS_TERN, int NT = 256>
struct LayV16 {
    static_assert(NT == 256 || NT == 512, "LayV16 requires NT=256 or NT=512");
    static constexpr int NW = NT / 32;
    static constexpr int KS_C = IS_TERN ? 12 : 8;
    static constexpr int LG = 32 - KS_C;
    static constexpr uint32_t MASK_G = (1u << LG) - 1u;
    static constexpr uint32_t MASK_G_PREV = (1u << (LG - KS_C)) - 1u; // 0xFFFF for LIN, 0xFF for TERN
    static constexpr uint32_t MASK_SYM = (1u << KS_C) - 1u;
    static constexpr int P_CAP_L = 1024;
    static constexpr int P_STRIDE_L = P_CAP_L + 16;                   // coprime to L2 cache sets
    static constexpr int BUF_RAW_L = NP * P_STRIDE_L;
    static constexpr int R_DEDUP = (NT == 512) ? 2 : 3;               // reg-packed (0 extra spills!): M_MAX=768 @ NT=256!
    static constexpr int M_MAX_L = R_DEDUP * NT;                      // 768 (NT=256), 1024 (NT=512)
    // bG/bM split + OVERLAY_BM_HT -> HT_N_L=1792 (LIN NT=256, LF<=0.428), 2048 pow2 (TERN & NT=512, LF<=0.375/0.50)!
    static constexpr int HT_N_L = (NT == 512 || IS_TERN) ? 2048 : 1792;
    static constexpr int RMAX_SEL = (BUF_UNIQ + NT - 1) / NT;
    static constexpr int MAX_SYM_SMEM = IS_TERN ? 4096 : 256;

    static constexpr int Q_FLUSH = IS_TERN ? 48 : 64;                 // 2x-ILP flush (> 32) on BOTH LIN and TERN!
    static constexpr int Q_PER_WARP_L = Q_FLUSH + 32;                 // 2560 B (TERN) / 3072 B (LIN) @ NT=256 -> fits 4 CTAs/SM!
    static constexpr int up(int o) { return (o + 15) & ~15; }

    // Split bG / bM: bG persists untouched; bM is backed up once/step to bM_bak_ptr and overlaid by HT!
    static constexpr int o_bG       = up((int)sizeof(FixedV16));
    static constexpr int o_bM       = up(o_bG + KM * 4);
    static constexpr int o_scratch  = up(o_bM + KM * 4);

    // Overlay A (eval: Exact Bq1/Bq2/Bq3 contiguous + Packed qp in ro_sc[7:0] + qlow):
    //   LIN  (256 syms):  Bq[768] + ro_sc[256] (1024 B) + ro_sym[256] (256 B) + qlow (3072 B) = 5120 B
    //   TERN (4096 syms): Bq[528] + ro_sc[4096] (16384 B, bits[7:0]=qp!) + qlow (2560 B) = 19472 B
    static constexpr int o_Bq1      = o_scratch;
    static constexpr int o_Bq2      = o_Bq1 + (IS_TERN ? 16 : 256);
    static constexpr int o_Bq3      = o_Bq2 + 256;
    static constexpr int o_ro_sc    = up(o_Bq3 + 256);
    static constexpr int o_ro_sym   = up(o_ro_sc + MAX_SYM_SMEM * 4);
    static constexpr int o_qlow     = IS_TERN ? o_ro_sym : up(o_ro_sym + MAX_SYM_SMEM);
    static constexpr int end_eval   = up(o_qlow + NW * Q_PER_WARP_L * 4);

    // Overlay P (predict_T): pred_H[80] (320 B) at o_scratch
    static constexpr int o_pred_H   = o_scratch;

    // Overlay B (select_beam: sel_off first so s_jb[KM] overlays dead hist/edge/wsum/dhist during Step 4 for 100%-coalesced bt emit!):
    static constexpr int o_sel_off  = o_scratch;
    static constexpr int o_hist     = o_sel_off + NBIN_SEL * 4;
    static constexpr int o_edge     = o_hist + NBIN_SEL * 4;
    static constexpr int o_wsum     = o_edge + 64 * 8;
    static constexpr int end_b      = up(o_wsum + 64);
    static constexpr int o_sjb      = o_hist;
    static constexpr int end_sjb    = up(o_sjb + KM * 2);

    // Overlay D (dedup starting at o_bM, in-place Bit-30 dup flag + fused 256-bin select histogram disjoint from Overlay B!)
    static constexpr int o_ht_u     = o_bM;
    static constexpr int o_ht_uc    = o_ht_u + HT_N_L * 4;
    static constexpr int o_dhist_raw = o_ht_uc + HT_N_L * 4;
    static constexpr int o_dhist    = (o_dhist_raw > end_b) ? o_dhist_raw : end_b;
    static constexpr int end_ht     = up(o_dhist + 256 * 4);
    static_assert(end_b <= o_dhist, "dhist must not overlap select_beam buffers");

    // Overlay C (close_and_write): st_rev_s[64] (256 B) + syms[64] (128 B) + step_e[1024] (4096 B) = 4480 B
    static constexpr int end_c      = up(o_scratch + 256 + 128 + 1024 * 4);

    static constexpr int end_max1   = (end_eval > end_ht) ? end_eval : end_ht;
    static constexpr int end_max2   = (end_b > end_c) ? end_b : end_c;
    static constexpr int end_max3   = (end_max2 > end_sjb) ? end_max2 : end_sjb;
    static constexpr int total      = up((end_max1 > end_max3) ? end_max1 : end_max3);

    static_assert(NT != 256 || total <= 24320, "LayV16 NT=256 must fit <= 24320 B (4 CTAs/SM on 100 KiB GB10 SM121)");

    static __device__ __forceinline__ FixedV16* F() { return reinterpret_cast<FixedV16*>(g_v16_smem); }
    static __device__ __forceinline__ uint32_t* bG() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_bG); }
    static __device__ __forceinline__ uint32_t* bM() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_bM); }
    static __device__ __forceinline__ uint8_t* Bq1() { return reinterpret_cast<uint8_t*>(g_v16_smem + o_Bq1); }
    static __device__ __forceinline__ uint8_t* Bq2() { return reinterpret_cast<uint8_t*>(g_v16_smem + o_Bq2); }
    static __device__ __forceinline__ uint8_t* Bq3() { return reinterpret_cast<uint8_t*>(g_v16_smem + o_Bq3); }
    static __device__ __forceinline__ uint32_t* ro_sc() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_ro_sc); }
    static __device__ __forceinline__ uint8_t* ro_sym() { return reinterpret_cast<uint8_t*>(g_v16_smem + o_ro_sym); }
    static __device__ __forceinline__ uint32_t* qlow_base() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_qlow); }
    static __device__ __forceinline__ int* pred_H() { return reinterpret_cast<int*>(g_v16_smem + o_pred_H); }
    static __device__ __forceinline__ uint32_t* ht_u() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_ht_u); }
    static __device__ __forceinline__ uint32_t* ht_uc() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_ht_uc); }
    static __device__ __forceinline__ int* dhist() { return reinterpret_cast<int*>(g_v16_smem + o_dhist); }
    static __device__ __forceinline__ int* sel_off() { return reinterpret_cast<int*>(g_v16_smem + o_sel_off); }
    static __device__ __forceinline__ int* hist() { return reinterpret_cast<int*>(g_v16_smem + o_hist); }
    static __device__ __forceinline__ unsigned long long* edge_buf() { return reinterpret_cast<unsigned long long*>(g_v16_smem + o_edge); }
    static __device__ __forceinline__ int* wsum() { return reinterpret_cast<int*>(g_v16_smem + o_wsum); }
    static __device__ __forceinline__ uint16_t* s_jb() { return reinterpret_cast<uint16_t*>(g_v16_smem + o_sjb); }
    static __device__ __forceinline__ unsigned long long* wbest() { return reinterpret_cast<unsigned long long*>(g_v16_smem + o_scratch); }

    static __device__ __forceinline__ uint32_t tag_g_next(uint32_t tag) {
        const uint32_t j = tag >> KS_C;
        const uint32_t sym = tag & MASK_SYM;
        return ((bG()[j] & MASK_G_PREV) << KS_C) | sym;
    }

    static __device__ __forceinline__ uint32_t tag_full_s(uint32_t tag) {
        const uint32_t j = tag >> KS_C;
        const uint32_t sym = tag & MASK_SYM;
        return (bG()[j] << KS_C) | sym;
    }
};

static_assert(LayV16<2048, false, 256>::total <= 24320, "fq0p5 NT=256 must fit <= 24320 B (4 CTAs/SM on SM121)");
static_assert(LayV16<2048, false, 512>::total <= 49152, "fq0p5 NT=512 must fit <= 48 KiB SMEM");
static_assert(LayV16<512, true, 256>::total <= 24320, "fq0p75 NT=256 must fit <= 24320 B (4 CTAs/SM on SM121)");
static_assert(LayV16<512, true, 512>::total <= 49152, "fq0p75 NT=512 must fit <= 48 KiB SMEM");

// --- 1-shot Wilson-Hilferty-seeded 16-bin rounded 1-warp convolution threshold predictor ---
// Wilson-Hilferty centers D = 2.0 * q_wh so bin k lands near 8 on tr == 0 (zero tr loop retries!),
// giving 16-bin conv accuracy (~1.005 attempts/step) at ~1/4 the cost of looping 32-bin conv!

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void predict_T_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int Kcur = F->Kcur;
    const float Mmin = F->Mmin;
    const uint32_t* const bM = L::bM();
    int* const pred_H = L::pred_H();

    // Step 0 (wid == 0): seed D = 2.0 * q_wh via 2-moment Wilson-Hilferty so k lands dead-center (~8) on try 0!
    if (wid == 0 && F->attempt == 0) {
        float mu_e = 0.0f, var_e = 0.0f;
        if (lane < 16) {
            const float t0 = F->tab_err[lane][0];
            const float t1 = F->tab_err[lane][1];
            const float t2 = F->tab_err[lane][2];
            const float t3 = F->tab_err[lane][IS_TERN ? 1 : 3];
            const float mv = fminf(fminf(t0, t1), fminf(t2, t3));
            const float d0 = t0 - mv, d1 = t1 - mv, d2 = t2 - mv, d3 = t3 - mv;
            mu_e = 0.25f * (d0 + d1 + d2 + d3);
            var_e = fmaxf(0.25f * (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) - mu_e * mu_e, 0.0f);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            mu_e  += __shfl_xor_sync(V16_FULL, mu_e, off);
            var_e += __shfl_xor_sync(V16_FULL, var_e, off);
        }
        float s1 = 0.0f, s2 = 0.0f;
        int n_samp = 0;
        if (Kcur >= 64) {
            const int stride = (Kcur >= 1024) ? 31 : (Kcur >> 6);
            const int mask_k = (Kcur & (Kcur - 1)) == 0 ? (Kcur - 1) : 0;
            const int j0 = mask_k ? ((lane * stride) & mask_k) : ((lane * stride) % Kcur);
            const int j1 = mask_k ? (((lane + 32) * stride) & mask_k) : (((lane + 32) * stride) % Kcur);
            const float m0 = __uint_as_float(bM[j0]) - Mmin;
            const float m1 = __uint_as_float(bM[j1]) - Mmin;
            s1 = m0 + m1;
            s2 = m0 * m0 + m1 * m1;
            n_samp = 64;
        } else {
            if (lane < Kcur) { const float m0 = __uint_as_float(bM[lane]) - Mmin; s1 = m0; s2 = m0 * m0; }
            if (lane + 32 < Kcur) { const float m1 = __uint_as_float(bM[lane + 32]) - Mmin; s1 += m1; s2 += m1 * m1; }
            n_samp = Kcur;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s1 += __shfl_xor_sync(V16_FULL, s1, off);
            s2 += __shfl_xor_sync(V16_FULL, s2, off);
        }
        if (lane == 0) {
            const float inv_n = 1.0f / (float)max(n_samp, 1);
            const float mu_m = s1 * inv_n;
            const float var_m = fmaxf(s2 * inv_n - mu_m * mu_m, 0.0f);
            const float mu = mu_m + mu_e;
            const float var = var_m + var_e;
            if (var > 1e-12f && mu > 1e-12f) {
                const float total_trans = (float)Kcur * (float)F->n_sym_step;
                const float p = fminf(fmaxf(F->cur_ptarget / total_trans, 1e-9f), 0.499999f);
                const float t = sqrtf(-2.0f * logf(p));
                const float z = -(t - (2.515517f + t * (0.802853f + t * 0.010328f)) /
                                      (1.0f + t * (1.432788f + t * (0.189269f + t * 0.001308f))));
                const float alpha = (mu * mu) / var;
                const float c = 1.0f / (9.0f * alpha);
                const float u = fmaxf(1.0f - c + z * sqrtf(c), 0.0f);
                const float q_wh = mu * (u * u * u);
                if (q_wh > 1e-9f) F->D = q_wh * 1.85f;
            }
        }
    }
    if (tid < 80) pred_H[tid] = 0;
    if (tid < NP) F->p_cnt[tid] = 0;
    __syncthreads();

    const float target = F->cur_ptarget;
    const float b1_m = IS_TERN ? __fadd_rd(F->B_min[1], F->B_min[2]) : F->B_min[1];
    constexpr float THR_MUL = IS_TERN ? 1048576.0f : 16777216.0f;

    // Precompute byte-group excess errors into 4 registers per thread (zero SMEM needed for B0..B3!)
    float b0_r = 0.0f, b1_r = 0.0f, b2_r = 0.0f, b3_r = 0.0f;
    if (tid < 256) {
        const int c0 = map_2b<IS_TERN>(tid & 3u);
        const int c1 = map_2b<IS_TERN>((tid >> 2) & 3u);
        const int c2 = map_2b<IS_TERN>((tid >> 4) & 3u);
        const int c3 = map_2b<IS_TERN>((tid >> 6) & 3u);
        b0_r = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[0][c0], F->tab_err[4][c1]), F->tab_err[8][c2]), F->tab_err[12][c3]) - F->B_min[0];
        if constexpr (!IS_TERN) {
            b1_r = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[1][c0], F->tab_err[5][c1]), F->tab_err[9][c2]), F->tab_err[13][c3]) - b1_m;
        } else {
            b1_r = __fadd_rd(__fadd_rd(F->tab_err[1][c0], F->tab_err[5][c1]), __fadd_rd(F->tab_err[9][c2], F->tab_err[13][c3])) - b1_m;
        }
        b2_r = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[2][c0], F->tab_err[6][c1]), F->tab_err[10][c2]), F->tab_err[14][c3]) - F->B_min[IS_TERN ? 3 : 2];
        b3_r = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[3][c0], F->tab_err[7][c1]), F->tab_err[11][c2]), F->tab_err[15][c3]) - F->B_min[IS_TERN ? 4 : 3];
    }

    #pragma unroll 1
    for (int tr = 0; tr < 12; tr++) {
        const float D = fmaxf(F->D, 1e-12f);
        const float inv = 16.0f / D;
        if (!(inv < V16_INF)) {
            if (tid < NP) F->p_cnt[tid] = 0;
            if (tid == 0) {
                F->T = V16_INF; F->flag = 0;
                F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
                F->umin = 0x7F800000u; F->umax = 0u;
                F->umin_raw = 0x7F800000u; F->umax_raw = 0u;
            }
            __syncthreads();
            return;
        }
        if (tr > 0) {
            if (tid < 80) pred_H[tid] = 0;
            __syncthreads();
        }

        // Direct fire-and-forget 16-bin histogram fill (avoids emulated __match_any_sync on SM121!)
        auto add_h16_agg = [&](int* h, float fv, bool valid, int w) __attribute__((always_inline)) {
            if (valid && fv < 15.5f) {
                const int bi = (fv > 0.0f) ? __float2int_rn(fv) : 0;
                if (bi < 16) v16_smem_red_add_s32(&h[bi], w);
            }
        };
        if (tid < 256) {
            add_h16_agg(&pred_H[0],  b0_r * inv, true, 1);
            add_h16_agg(&pred_H[16], b1_r * inv, true, 1);
            add_h16_agg(&pred_H[32], b2_r * inv, true, 1);
            add_h16_agg(&pred_H[48], b3_r * inv, true, 1);
        }
        {
            if (Kcur >= 1024) {
                const int j = tid * 8;
                const bool ok = (j < Kcur);
                add_h16_agg(&pred_H[64], ok ? ((__uint_as_float(bM[j]) - Mmin) * inv) : 16.0f, ok, 8);
            } else if (Kcur >= 512) {
                const int j = tid * 2;
                const bool ok = (j < Kcur);
                add_h16_agg(&pred_H[64], ok ? ((__uint_as_float(bM[j]) - Mmin) * inv) : 16.0f, ok, 2);
            } else {
                const int n_it = (Kcur + NT - 1) / NT;
                for (int it = 0; it < n_it; it++) {
                    const int j = it * NT + tid;
                    const bool ok = (j < Kcur);
                    add_h16_agg(&pred_H[64], ok ? ((__uint_as_float(bM[j]) - Mmin) * inv) : 16.0f, ok, 1);
                }
            }
        }
        __syncthreads();

        if (wid == 0) {
            const int l16 = lane & 15;
            const int base16 = lane & 16;
            const float ha = (float)pred_H[(lane < 16 ? 0 : 32) + l16];
            const float hb = (float)pred_H[(lane < 16 ? 16 : 48) + l16];
            float hab = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                const float a = __shfl_sync(V16_FULL, ha, base16 + i);
                const float b = __shfl_sync(V16_FULL, hb, base16 + ((l16 - i) & 15));
                if (l16 >= i) hab = fmaf(a, b, hab);
            }
            const float h23 = __shfl_xor_sync(V16_FULL, hab, 16);
            const float h01 = hab;
            const float hm  = (lane < 16) ? (float)pred_H[64 + lane] : 0.0f;
            float p = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                const float am  = __shfl_sync(V16_FULL, hm, i);
                const float b01 = __shfl_sync(V16_FULL, h01, (l16 - i) & 15);
                if (lane < 16 && l16 >= i) p = fmaf(am, b01, p);
            }
            float q = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                const float ap  = __shfl_sync(V16_FULL, p, i);
                const float b23 = __shfl_sync(V16_FULL, h23, (l16 - i) & 15);
                if (lane < 16 && l16 >= i) q = fmaf(ap, b23, q);
            }
            float acc = q;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float y = __shfl_up_sync(V16_FULL, acc, off);
                if (lane < 16 && lane >= off) acc += y;
            }
            const float thr = target * THR_MUL;
            const unsigned hb_m = __ballot_sync(V16_FULL, (lane < 16) && (acc >= thr));
            const int k = hb_m ? (__ffs(hb_m) - 1) : 16;
            const float prev_acc = (k < 16) ? __shfl_sync(V16_FULL, acc - q, k) : 0.0f;
            const float qk = (k < 16) ? __shfl_sync(V16_FULL, q, k) : 0.0f;
            if (lane == 0) {
                const float d = D * 0.0625f;
                if (k >= 16 && tr < 11) {
                    F->D = D * 4.0f;
                    F->flag = 1;
                } else if (k < 3 && tr < 11) {
                    F->D = (k < 1) ? (D * 0.25f) : (((float)k + 1.5f) * d * 1.6f);
                    F->flag = 1;
                } else if (k >= 16 && F->T_hi >= V16_INF) {
                    F->T = V16_INF;
                    F->flag = 0;
                } else {
                    const float base = F->base;
                    const float frac = (k < 16 && qk > 0.0f) ? fminf(fmaxf((thr - prev_acc) / qk, 0.0f), 1.0f) : 1.0f;
                    // Tight safety cushion (+0.08 bin LIN / +0.12 bin TERN) avoids trunc spikes while keeping retries ~2-4%
                    constexpr float CUSH = IS_TERN ? 0.22f : 0.10f;
                    float T = (k >= 16) ? F->T_hi : (base + ((float)k + frac + CUSH) * d);
                    const float T_lo = F->T_lo, T_hi = F->T_hi;
                    if (T_lo >= 0.0f && !(T > T_lo)) {
                        if (T_hi < V16_INF) {
                            const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
                            T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_lo;
                        } else {
                            T = base + (T_lo - base) * 1.25f;
                            if (!(T > T_lo)) T = __uint_as_float(__float_as_uint(T_lo) + 1u);
                        }
                    }
                    if (T_hi < V16_INF && !(T < T_hi)) {
                        if (T_lo >= 0.0f) {
                            const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
                            T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_hi;
                        } else {
                            T = base + (T_hi - base) * 0.75f;
                            if (!(T < T_hi)) T = (T_hi > 0.0f) ? __uint_as_float(__float_as_uint(T_hi) - 1u) : T_hi;
                        }
                    }
                    if ((T_lo >= 0.0f && !(T > T_lo)) || (T_hi < V16_INF && !(T < T_hi))) F->fail = 1;
                    F->T = T;
                    F->flag = 0;
                    if (k < 16) F->D = fmaxf(((float)k + 1.5f) * d * 1.6f, 1e-12f);
                }
                if (!F->flag) {
                    F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
                    F->umin = 0x7F800000u; F->umax = 0u;
        F->umin_raw = 0x7F800000u; F->umax_raw = 0u;
                }
            }
        }
        __syncthreads();
        if (!F->flag) return;
    }
    if (tid == 0) {
        F->T = V16_INF;
        F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
        F->umin = 0x7F800000u; F->umax = 0u;
        F->umin_raw = 0x7F800000u; F->umax_raw = 0u;
    }
    __syncthreads();
}

// --- Step prepare: tab_err[16][4] + unified 6w byte-group tables (zero bitonic sort!) ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void prepare_v16(const Fitq2V16Cfg& cfg, int t) {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x;
    const int nsteps = F->nsteps;
    int tx = t + F->roll_cur;
    if (tx >= nsteps) tx -= nsteps;
    const int ph = tx & 3;
    const uint32_t K0p = D_K0[ph];
    const int Kcur = F->Kcur;

    // Check constrained-end bits for Pass 2
    int c_bits = 0;
    uint32_t forced_low = 0u;
    if (F->pass_is2) {
        const int rem = (nsteps - 1) - t;
        const int rem_bits = rem * L::KS_C;
        if (rem_bits < L::LG) {
            c_bits = L::LG - rem_bits;
            if (c_bits > L::KS_C) c_bits = L::KS_C;
            forced_low = (F->o_state >> rem_bits) & ((1u << c_bits) - 1u);
        }
    }
    const int n_sym_step = 1 << (L::KS_C - c_bits);
    const bool p1_last = (!F->pass_is2 && t == nsteps - 1 && Kcur > 1);
    const bool all_fit = (Kcur == 1) || (IS_TERN && c_bits > 0) || ((int64_t)Kcur * n_sym_step <= F->K);
    const float ptarget = p1_last
        ? (32.0f * F->rho / F->cal)
        : ((float)F->K * F->cur_tmul * F->rho / F->cal);

    if (tid < NP) F->p_cnt[tid] = 0;
    if (tid == 0) {
        F->cur_K0p = K0p;
        F->cur_K0p_sh = K0p << L::KS_C;
        F->cur_ph = ph;
        F->c_bits = c_bits;
        F->forced_low = forced_low;
        F->n_sym_step = n_sym_step;
        F->p1_last_step = p1_last ? 1 : 0;
        F->cur_all_fit = all_fit ? 1 : 0;
        F->cur_need_jb = (F->pass_is2 != 0 || t > ((nsteps / 2) - 1)) ? 1 : 0;
        F->cur_ptarget = ptarget;
        F->step_rho = F->rho;
        F->step_cal = F->cal;
        F->attempt = 0;
        F->T = V16_INF;
        F->T_lo = -1.0f;
        F->T_hi = V16_INF;
        F->flag = 0;
        F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
        F->umin = 0x7F800000u; F->umax = 0u;
        F->umin_raw = 0x7F800000u; F->umax_raw = 0u;
        F->bM_saved = 0; F->bM_clobbered = 0;
    }

    // 1. Compute exact tab_err[16][4] (64 threads)
    if (tid < 64) {
        const int v = tid >> 2;
        const int c = tid & 3;
        if (c <= cfg.max_c) {
            const float xv = __ldg(&F->x_tile[16 * tx + v]);
            const float qv = (float)(cfg.sc * c);
            const float d = xv - (qv - cfg.centre) * cfg.unit;
            F->tab_err[v][c] = d * d;
        } else {
            F->tab_err[v][c] = V16_INF;
        }
    }
    __syncthreads();

    // 2. Per-weight minima em[16] -> B_min[0..4], emin_rest_rd, emin_all_rd
    float* const em_s = reinterpret_cast<float*>(g_v16_smem + L::o_scratch);
    if (tid < 16) {
        const int v = tid;
        const float e0 = F->tab_err[v][0], e1 = F->tab_err[v][1];
        const float e2 = F->tab_err[v][2], e3 = F->tab_err[v][3];
        em_s[v] = fminf(fminf(e0, e1), fminf(e2, e3));
    }
    __syncthreads();

    if (tid == 0) {
        const float m0 = __fadd_rd(__fadd_rd(__fadd_rd(em_s[0], em_s[4]), em_s[8]), em_s[12]);
        const float m2 = __fadd_rd(__fadd_rd(__fadd_rd(em_s[2], em_s[6]), em_s[10]), em_s[14]);
        const float m3 = __fadd_rd(__fadd_rd(__fadd_rd(em_s[3], em_s[7]), em_s[11]), em_s[15]);
        if constexpr (!IS_TERN) {
            const float m1 = __fadd_rd(__fadd_rd(__fadd_rd(em_s[1], em_s[5]), em_s[9]), em_s[13]);
            F->B_min[0] = m0; F->B_min[1] = m1; F->B_min[2] = m2; F->B_min[3] = m3; F->B_min[4] = 0.0f;
            F->emin_rest_rd = __fadd_rd(__fadd_rd(m1, m2), m3);
            F->emin_all_rd  = __fadd_rd(m0, F->emin_rest_rd);
        } else {
            const float m1lo = __fadd_rd(em_s[1], em_s[5]);
            const float m1hi = __fadd_rd(em_s[9], em_s[13]);
            F->B_min[0] = m0; F->B_min[1] = m1lo; F->B_min[2] = m1hi; F->B_min[3] = m2; F->B_min[4] = m3;
            F->emin_rest_rd = __fadd_rd(__fadd_rd(m1hi, m2), m3);
            F->emin_all_rd  = __fadd_rd(__fadd_rd(m0, m1lo), F->emin_rest_rd);
        }
        F->base = __fadd_rd(F->Mmin, F->emin_all_rd);
    }
    __syncthreads();
}

// --- Per-attempt screen setup (unfolded Bq1/Bq2/Bq3 + 32-bucket exact-prefix sort + packed qp in ro_sc[7:0]) ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void setup_attempt_screen_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float T = F->T;
    const float T_safe = (T < 1e36f) ? __fmul_ru(T, 1.00001f) : V16_INF;
    const float W = (T_safe < 1e36f) ? __fsub_ru(T_safe, __fadd_rd(F->Mmin, F->emin_all_rd)) : V16_INF;
    const bool use_q8 = (T_safe < 1e36f) && (W > 1e-12f);
    const float scale = use_q8 ? __fdiv_rd(248.0f, W) : 0.0f;

    // Scratch inside unused qlow_base(): bkt_cur[32] + bkt_cnt[32] + s_B0[256] + s_B1lo[16] = 1344 B <= 2560 B
    int*   const bkt_cur = reinterpret_cast<int*>(L::qlow_base());
    int*   const bkt_cnt = bkt_cur + 32;
    float* const s_B0    = reinterpret_cast<float*>(bkt_cnt + 32);
    float* const s_B1lo  = s_B0 + 256;

    auto quant_u8 = [&](float d_val) __attribute__((always_inline)) -> uint8_t {
        if (!use_q8) return (uint8_t)0;
        if (!(d_val < W)) return (uint8_t)255;
        if (d_val <= 0.0f) return (uint8_t)0;
        const int q = __float2int_rd(__fmul_rd(d_val, scale));
        return (uint8_t)((q >= 255) ? 255 : ((q < 0) ? 0 : q));
    };

    if (tid == 0) {
        F->T_safe = T_safe;
        F->q8_scale = scale;
        F->use_q8 = use_q8 ? 1 : 0;
        F->n_surv = 0;
        F->umin_raw = 0x7F800000u;
        F->umax_raw = 0u;
    }
    if (tid < 32) bkt_cnt[tid] = 0;

    // Single-pass build of s_B0, s_B1lo, and unfolded exact Bq1/Bq2/Bq3 (256 parallel threads!)
    if (tid < 256) {
        const int c0 = map_2b<IS_TERN>(tid & 3u);
        const int c1 = map_2b<IS_TERN>((tid >> 2) & 3u);
        const int c2 = map_2b<IS_TERN>((tid >> 4) & 3u);
        const int c3 = map_2b<IS_TERN>((tid >> 6) & 3u);
        s_B0[tid] = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[0][c0], F->tab_err[4][c1]), F->tab_err[8][c2]), F->tab_err[12][c3]);
        if constexpr (!IS_TERN) {
            if (use_q8) {
                const float b1 = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[1][c0], F->tab_err[5][c1]), F->tab_err[9][c2]), F->tab_err[13][c3]);
                const float b2 = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[2][c0], F->tab_err[6][c1]), F->tab_err[10][c2]), F->tab_err[14][c3]);
                const float b3 = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[3][c0], F->tab_err[7][c1]), F->tab_err[11][c2]), F->tab_err[15][c3]);
                L::Bq1()[tid] = quant_u8(__fsub_rd(b1, F->B_min[1]));
                L::Bq2()[tid] = quant_u8(__fsub_rd(b2, F->B_min[2]));
                L::Bq3()[tid] = quant_u8(__fsub_rd(b3, F->B_min[3]));
            }
        } else {
            if (tid < 16) {
                s_B1lo[tid] = __fadd_rd(F->tab_err[1][c0], F->tab_err[5][c1]);
                if (use_q8) {
                    const float b1hi = __fadd_rd(F->tab_err[9][c0], F->tab_err[13][c1]);
                    L::Bq1()[tid] = quant_u8(__fsub_rd(b1hi, F->B_min[2]));
                }
            }
            if (use_q8) {
                const float b2 = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[2][c0], F->tab_err[6][c1]), F->tab_err[10][c2]), F->tab_err[14][c3]);
                const float b3 = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[3][c0], F->tab_err[7][c1]), F->tab_err[11][c2]), F->tab_err[15][c3]);
                L::Bq2()[tid] = quant_u8(__fsub_rd(b2, F->B_min[3]));
                L::Bq3()[tid] = quant_u8(__fsub_rd(b3, F->B_min[4]));
            }
        }
    }
    __syncthreads();

    const uint32_t K0p = F->cur_K0p;
    const int n_sym = F->n_sym_step;
    const int c_bits = F->c_bits;
    const uint32_t forced_low = F->forced_low;
    const float ep_min = IS_TERN ? __fadd_rd(F->B_min[0], F->B_min[1]) : F->B_min[0];
    const float ep_lim = (T_safe < 1e36f)
        ? __fsub_ru(T_safe, __fadd_rd(F->Mmin, F->emin_rest_rd))
        : V16_INF;
    const int n_iters = (n_sym + NT - 1) / NT; // <= 16
    const bool fast_tern_256 = IS_TERN && (NT == 256) && (c_bits == 0) && (n_sym == 4096);

    // Pass 1: record per-thread survival mask (<=16 bits) + direct fire-and-forget 32-bucket count
    uint32_t surv_mask = 0u;
    int l_surv = 0;
    uint32_t sc_lo_my = 0u;
    float b0_my = 0.0f;
    const uint32_t K0p8 = K0p << 8;
    if (fast_tern_256) {
        sc_lo_my = (uint32_t)tid * K0p;
        b0_my = s_B0[sc_lo_my & 0xFFu];
        const float ep_lim_b0 = (T_safe < 1e36f) ? __fsub_ru(ep_lim, F->B_min[1]) : V16_INF;
        if (b0_my <= ep_lim_b0) {
            uint32_t sc = sc_lo_my;
            #pragma unroll 1
            for (int it = 0; it < 16; it++) {
                const float ep = __fadd_rd(b0_my, s_B1lo[(sc >> 8) & 0xFu]);
                if (ep <= ep_lim) {
                    surv_mask |= (1u << it);
                    l_surv++;
                    const int bkt = use_q8 ? (int)(quant_u8(__fsub_rd(ep, ep_min)) >> 3) : 0;
                    v16_smem_red_add_s32(&bkt_cnt[bkt], 1);
                }
                sc += K0p8;
            }
        }
    } else {
        for (int it = 0; it < n_iters; it++) {
            const int si = it * NT + tid;
            if (si < n_sym) {
                const uint32_t sym = ((uint32_t)si << c_bits) | forced_low;
                const uint32_t sc = sym * K0p;
                const float ep = IS_TERN
                    ? __fadd_rd(s_B0[sc & 0xFFu], s_B1lo[(sc >> 8) & 0xFu])
                    : s_B0[sc & 0xFFu];
                if (ep <= ep_lim) {
                    surv_mask |= (1u << it);
                    l_surv++;
                    const int bkt = use_q8 ? (int)(quant_u8(__fsub_rd(ep, ep_min)) >> 3) : 0;
                    v16_smem_red_add_s32(&bkt_cnt[bkt], 1);
                }
            }
        }
    }
    const int w_surv = __reduce_add_sync(V16_FULL, l_surv);
    if (v16_elect_one() && w_surv) v16_smem_red_add_s32(&F->n_surv, w_surv);
    __syncthreads();

    if (wid == 0) {
        const int c = bkt_cnt[lane];
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(V16_FULL, inc, off);
            if (lane >= off) inc += y;
        }
        F->bkt_off[lane] = (uint16_t)(inc - c);
        if (lane == 31) F->bkt_off[32] = (uint16_t)inc;
        bkt_cur[lane] = inc - c;
        if constexpr (!IS_TERN) {
            int s1 = 0, s2 = 0, s3 = 0;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const int idx = k * 32 + lane;
                s1 += (int)L::Bq1()[idx];
                s2 += (int)L::Bq2()[idx];
                s3 += (int)L::Bq3()[idx];
            }
            s1 = __reduce_add_sync(V16_FULL, s1);
            s2 = __reduce_add_sync(V16_FULL, s2);
            s3 = __reduce_add_sync(V16_FULL, s3);
            if (lane == 0) {
                F->s1_drop = (s1 <= s2 && s1 <= s3) ? 0 : ((s2 <= s3) ? 1 : 2);
            }
        }
    }
    __syncthreads();

    const int n_surv = F->n_surv;
    if (n_surv == 0) return;

    // Pass 2: iterate ONLY over each thread's surviving iterations, packing exact qp into ro_sc[7:0]!
    // Safe with zero carry because hi = (g << KS_C) * K0p has low KS_C bits == 0!
    uint32_t* const dst_sc = L::ro_sc();
    uint32_t m_it = surv_mask;
    if (fast_tern_256) {
        #pragma unroll 1
        while (m_it) {
            const int it = __ffs(m_it) - 1;
            m_it &= (m_it - 1u);
            const uint32_t sym = ((uint32_t)it << 8) | (uint32_t)tid;
            const uint32_t sc = sc_lo_my + (uint32_t)it * K0p8;
            const float ep = __fadd_rd(b0_my, s_B1lo[(sc >> 8) & 0xFu]);
            const uint8_t qp = quant_u8(__fsub_rd(ep, ep_min));
            const int bkt = use_q8 ? (int)(qp >> 3) : 0;
            const int pos = v16_smem_atomic_add_s32(&bkt_cur[bkt], 1);
            dst_sc[pos] = (sc & 0xFFFFF000u) | (uint32_t)qp;
            F->ro_sym_ptr[pos] = (uint16_t)sym;
        }
    } else {
        #pragma unroll 1
        while (m_it) {
            const int it = __ffs(m_it) - 1;
            m_it &= (m_it - 1u);
            const int si = it * NT + tid;
            const uint32_t sym = ((uint32_t)si << c_bits) | forced_low;
            const uint32_t sc = sym * K0p;
            const float ep = IS_TERN
                ? __fadd_rd(s_B0[sc & 0xFFu], s_B1lo[(sc >> 8) & 0xFu])
                : s_B0[sc & 0xFFu];
            const uint8_t qp = quant_u8(__fsub_rd(ep, ep_min));
            const int bkt = use_q8 ? (int)(qp >> 3) : 0;
            const int pos = v16_smem_atomic_add_s32(&bkt_cur[bkt], 1);
            if constexpr (!IS_TERN) {
                dst_sc[pos] = (sc & 0xFFFFFF00u) | (uint32_t)qp;
                L::ro_sym()[pos] = (uint8_t)sym;
            } else {
                dst_sc[pos] = (sc & 0xFFFFF000u) | (uint32_t)qp;
                F->ro_sym_ptr[pos] = (uint16_t)sym;
            }
        }
    }

    // Pad tail up to next multiple of 4 with qp=255
    const int n_pad = (n_surv + 3) & ~3;
    if (tid < (n_pad - n_surv)) {
        const int idx = n_surv + tid;
        dst_sc[idx] = 0x000000FFu;
        if constexpr (!IS_TERN) L::ro_sym()[idx] = 0;
        else F->ro_sym_ptr[idx] = 0;
    }
    __syncthreads();
}

// --- Exact 16-weight FP32 flush (2x-ILP whenever Q_FLUSH > 32, coprime-stride L2-resident buf_raw) ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void flush_exact_v16(const uint32_t* qbase, int qn) {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int lane = threadIdx.x & 31;
    const uint32_t K0p = F->cur_K0p;
    const uint32_t K0p_sh = F->cur_K0p_sh;
    const float T = F->T;
    uint2* const buf_raw = F->buf_raw_ptr;
    const uint32_t* const bG = L::bG();
    const uint32_t* const bM = L::bM();

    const bool v0 = (lane < qn);
    uint32_t l_min = 0x7F800000u, l_max = 0u;

    if (v0) {
        const uint32_t qv0 = qbase[lane];
        const uint32_t jb0 = qv0 >> 13, ki0 = qv0 & 0x1FFFu;
        const uint32_t g0 = bG[jb0];
        const float M0 = __uint_as_float(bM[jb0]);
        const uint32_t sym0 = IS_TERN ? (uint32_t)F->ro_sym_ptr[ki0] : (uint32_t)L::ro_sym()[ki0];
        const uint32_t A0 = sym0 * K0p + g0 * K0p_sh;

        if constexpr (L::Q_FLUSH > 32) {
            const bool v1 = (lane + 32 < qn);
            const uint32_t qv1 = v1 ? qbase[lane + 32] : qv0;
            const uint32_t jb1 = qv1 >> 13, ki1 = qv1 & 0x1FFFu;
            const uint32_t g1 = v1 ? bG[jb1] : g0;
            const float M1 = v1 ? __uint_as_float(bM[jb1]) : M0;
            const uint32_t sym1 = v1
                ? (IS_TERN ? (uint32_t)F->ro_sym_ptr[ki1] : (uint32_t)L::ro_sym()[ki1])
                : sym0;
            const uint32_t A1 = sym1 * K0p + g1 * K0p_sh;
            float se0, se1;
            exact_step_e_v16_pair<IS_TERN>(A0, A1, F->tab_err, se0, se1);
            const float cost0 = __fadd_rn(M0, se0);
            const float cost1 = v1 ? __fadd_rn(M1, se1) : V16_INF;
            const bool h0 = (cost0 < T);
            const bool h1 = v1 && (cost1 < T);

            uint32_t part0 = 0u, part1 = 0u;
            int idx0 = L::P_CAP_L, idx1 = L::P_CAP_L;
            if (h0) {
                const uint32_t u0c = __float_as_uint(cost0);
                l_min = u0c;
                l_max = u0c;
                const uint32_t gnext0 = ((g0 & L::MASK_G_PREV) << L::KS_C) | sym0;
                part0 = (gnext0 * 0x9E3779B1u) >> 28;
                idx0 = v16_smem_atomic_add_s32(&F->p_cnt[part0], 1);
            }
            if (h1) {
                const uint32_t u1c = __float_as_uint(cost1);
                l_min = min(l_min, u1c);
                l_max = max(l_max, u1c);
                const uint32_t gnext1 = ((g1 & L::MASK_G_PREV) << L::KS_C) | sym1;
                part1 = (gnext1 * 0x9E3779B1u) >> 28;
                idx1 = v16_smem_atomic_add_s32(&F->p_cnt[part1], 1);
            }
            if (idx0 < L::P_CAP_L) {
                buf_raw[(size_t)part0 * L::P_STRIDE_L + (size_t)idx0] =
                    make_uint2(__float_as_uint(cost0), (jb0 << L::KS_C) | sym0);
            }
            if (idx1 < L::P_CAP_L) {
                buf_raw[(size_t)part1 * L::P_STRIDE_L + (size_t)idx1] =
                    make_uint2(__float_as_uint(cost1), (jb1 << L::KS_C) | sym1);
            }
        } else {
            const float cost0 = __fadd_rn(M0, exact_step_e_v16<IS_TERN>(A0, F->tab_err));
            const bool h0 = (cost0 < T);
            if (h0) {
                const uint32_t u0c = __float_as_uint(cost0);
                l_min = u0c;
                l_max = u0c;
                const uint32_t gnext0 = ((g0 & L::MASK_G_PREV) << L::KS_C) | sym0;
                const uint32_t part0 = (gnext0 * 0x9E3779B1u) >> 28;
                const int idx0 = v16_smem_atomic_add_s32(&F->p_cnt[part0], 1);
                if (idx0 < L::P_CAP_L) {
                    buf_raw[(size_t)part0 * L::P_STRIDE_L + (size_t)idx0] =
                        make_uint2(u0c, (jb0 << L::KS_C) | sym0);
                }
            }
        }
    }
    const uint32_t w_min = __reduce_min_sync(V16_FULL, l_min);
    const uint32_t w_max = __reduce_max_sync(V16_FULL, l_max);
    if (v16_elect_one() && w_max >= w_min) {
        v16_smem_red_min_u32(&F->umin_raw, w_min);
        v16_smem_red_max_u32(&F->umax_raw, w_max);
    }
}

// --- Main Eval Kernel: Unfolded Exact Bq1/Bq2/Bq3 + Packed qp Screen + Exact Flush ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void eval_hits_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int Kcur = F->Kcur;
    const uint32_t K0p = F->cur_K0p, K0p_sh = F->cur_K0p_sh;
    const float T = F->T;
    const uint32_t* const bG = L::bG();
    const uint32_t* const bM = L::bM();

    // Fast path for step 0 (Kcur == 1): zero dedup needed because all sym are distinct!
    if (Kcur == 1) {
        const uint32_t gx0 = bG[0];
        const uint32_t hi0 = gx0 * K0p_sh;
        const uint32_t gprev_sh = (gx0 & L::MASK_G_PREV) << L::KS_C;
        const float M0 = __uint_as_float(bM[0]);
        const int n_sym = F->n_sym_step;
        const int c_bits = F->c_bits;
        const uint32_t forced_low = F->forced_low;
        uint32_t l_min = 0x7F800000u, l_max = 0u;
        uint2* const buf_uniq = F->buf_uniq_ptr;
        uint16_t* const buf_jb = F->buf_uniq_jb_ptr;

        for (int si = tid; si < n_sym; si += NT) {
            const uint32_t sym = ((uint32_t)si << c_bits) | forced_low;
            const uint32_t A = hi0 + sym * K0p;
            const float cost = __fadd_rn(M0, exact_step_e_v16<IS_TERN>(A, F->tab_err));
            if (cost < T) {
                const int idx = v16_smem_atomic_add_s32(&F->cnt, 1);
                if (idx < BUF_UNIQ) {
                    const uint32_t uc = __float_as_uint(cost);
                    buf_uniq[idx] = make_uint2(uc, gprev_sh | sym);
                    buf_jb[idx] = 0;
                    l_min = min(l_min, uc);
                    l_max = max(l_max, uc);
                }
            }
        }
        V16_SYNCWARP();
        const uint32_t r_min = __reduce_min_sync(V16_FULL, l_min);
        const uint32_t r_max = __reduce_max_sync(V16_FULL, l_max);
        if (v16_elect_one() && r_max >= r_min) {
            v16_smem_red_min_u32(&F->umin, r_min);
            v16_smem_red_max_u32(&F->umax, r_max);
        }
        __syncthreads();
        if (tid == 0) { F->nraw = F->cnt; F->p_ovf = 0; F->p_large = 0; F->hist_valid = 0; }
        __syncthreads();
        return;
    }

    const unsigned lt = v16_lanemask_lt();
    const float T_safe = F->T_safe;
    const float emin_all_rd = F->emin_all_rd;
    const float q8_scale = F->q8_scale;
    const bool use_q8 = (F->use_q8 != 0);

    uint32_t q0_off = v16_smem_off(L::qlow_base() + wid * L::Q_PER_WARP_L);
    asm("" : "+r"(q0_off));
    int qn0 = 0;

    {
        const int n_surv = F->n_surv;
        if (n_surv == 0) {
            __syncthreads();
            if (tid <= NP) F->p_pref[tid] = 0;
            if (tid == 0) { F->nraw = 0; F->p_ovf = 0; F->p_large = 0; }
            __syncthreads();
            return;
        }

        const uint4* const src_sc4 = reinterpret_cast<const uint4*>(L::ro_sc());
        const uint8_t* const Bq1 = L::Bq1();
        const uint8_t* const Bq2 = L::Bq2();
        const uint8_t* const Bq3 = L::Bq3();
        const int s1_drop = IS_TERN ? 0 : (int)F->s1_drop;

        auto drain64 = [&](uint32_t h0, uint32_t h1, int k_base, uint32_t jb_sh,
                           uint32_t hi, int nlim) __attribute__((always_inline)) {
            if (use_q8 && (h0 | h1)) {
                auto filt32 = [&](uint32_t hm, int bk) __attribute__((always_inline)) -> uint32_t {
                    uint32_t out = 0u;
                    while (hm) {
                        const uint32_t lsb = hm & (0u - hm);
                        hm &= (hm - 1u);
                        const int ki = (bk + 31) - (int)v16_bfind_u32(lsb);
                        const uint32_t sc_v = L::ro_sc()[ki];
                        const uint32_t A = hi + sc_v;
                        const int s0 = nlim + (int)(sc_v & 0xFFu);
                        int tot;
                        if constexpr (IS_TERN) {
                            tot = (s0 + (int)Bq1[(A >> 12) & 0xFu]) + ((int)Bq2[v16_byte2(A)] + (int)Bq3[A >> 24]);
                        } else {
                            tot = (s0 + (int)Bq1[v16_byte1(A)]) + ((int)Bq2[v16_byte2(A)] + (int)Bq3[A >> 24]);
                        }
                        if (tot < 0) out |= lsb;
                    }
                    return out;
                };
                if (h0) h0 = filt32(h0, k_base);
                if (h1) h1 = filt32(h1, k_base + 32);
            }
            uint32_t any_h = h0 | h1;
            unsigned m = __ballot_sync(V16_FULL, any_h != 0u);
            if (!m) return;
            const uint32_t base0 = jb_sh | (uint32_t)(k_base + 31);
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
                const uint32_t pos = v16_bfind_u32(lsb);
                const uint32_t val = (base0 + (use0 ? 0u : 32u)) - pos;
                const uint32_t slot_b = q_wr_b + ((uint32_t)__popc(m & lt) << 2);
                if (act) v16_st_smem_u32(slot_b, val);
                const int cm = __popc(m);
                qn0 += cm;
                q_wr_b += (uint32_t)(cm << 2);
                if (qn0 >= L::Q_FLUSH) {
                    V16_SYNCWARP();
                    flush_exact_v16<KM, IS_TERN, NT>(L::qlow_base() + wid * L::Q_PER_WARP_L, L::Q_FLUSH);
                    V16_SYNCWARP();
                    qn0 -= L::Q_FLUSH;
                    if (lane < qn0) {
                        uint32_t* const qb = L::qlow_base() + wid * L::Q_PER_WARP_L;
                        qb[lane] = qb[L::Q_FLUSH + lane];
                    }
                    V16_SYNCWARP();
                    q_wr_b = q0_off + ((uint32_t)qn0 << 2);
                }
                m = __ballot_sync(V16_FULL, any_h != 0u);
            }
        };

        auto scan64_q_spec = [&](int k4, auto&& s1_fn, uint32_t& h0, uint32_t& h1) __attribute__((always_inline)) {
            auto s4 = [&](uint4 sc, uint32_t& hm) __attribute__((always_inline)) {
                hm = __funnelshift_l(s1_fn(sc.x), hm, 1);
                hm = __funnelshift_l(s1_fn(sc.y), hm, 1);
                hm = __funnelshift_l(s1_fn(sc.z), hm, 1);
                hm = __funnelshift_l(s1_fn(sc.w), hm, 1);
            };
            uint4 scA = src_sc4[k4];
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                const uint4 scN = src_sc4[k4 + it + 1];
                s4(scA, h0);
                scA = scN;
            }
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint4 scN{};
                if (it < 7) scN = src_sc4[k4 + 8 + it + 1];
                s4(scA, h1);
                scA = scN;
            }
        };

        auto scan_n4_spec = [&](int k4_start, int n_it, auto&& s1_fn) __attribute__((always_inline)) -> uint32_t {
            uint32_t hmask = 0u;
            uint4 scA = src_sc4[k4_start];
            #pragma unroll 1
            for (int r = 0; r < n_it; r++) {
                uint4 scN{};
                if (r + 1 < n_it) scN = src_sc4[k4_start + r + 1];
                hmask = __funnelshift_l(s1_fn(scA.x), hmask, 1);
                hmask = __funnelshift_l(s1_fn(scA.y), hmask, 1);
                hmask = __funnelshift_l(s1_fn(scA.z), hmask, 1);
                hmask = __funnelshift_l(s1_fn(scA.w), hmask, 1);
                scA = scN;
            }
            return hmask;
        };

        auto score4_f32 = [&](int k_idx, uint32_t hi, float lim_j, uint32_t& hmask) __attribute__((always_inline)) {
            auto eval1 = [&](int ki) __attribute__((always_inline)) -> uint32_t {
                if (lim_j >= 1e35f) return 0x80000000u;
                const uint32_t sym_u = IS_TERN ? (uint32_t)F->ro_sym_ptr[ki] : (uint32_t)L::ro_sym()[ki];
                const float est = exact_step_e_v16<IS_TERN>(hi + sym_u * K0p, F->tab_err);
                return (est < lim_j) ? 0x80000000u : 0u;
            };
            hmask = __funnelshift_l(eval1(k_idx + 0), hmask, 1);
            hmask = __funnelshift_l(eval1(k_idx + 1), hmask, 1);
            hmask = __funnelshift_l(eval1(k_idx + 2), hmask, 1);
            hmask = __funnelshift_l(eval1(k_idx + 3), hmask, 1);
        };

        auto scan_n4 = [&](int k4_start, int n_it, uint32_t hi, int neg_lim, float lim_j) __attribute__((always_inline)) -> uint32_t {
            if (use_q8) {
                if constexpr (IS_TERN) {
                    return scan_n4_spec(k4_start, n_it, [&](uint32_t sc_v) __attribute__((always_inline)) -> uint32_t {
                        const uint32_t A = hi + sc_v;
                        return (uint32_t)(((neg_lim + (int)(sc_v & 0xFFu)) + (int)Bq2[v16_byte2(A)]) + (int)Bq3[A >> 24]);
                    });
                } else if (s1_drop == 0) {
                    return scan_n4_spec(k4_start, n_it, [&](uint32_t sc_v) __attribute__((always_inline)) -> uint32_t {
                        const uint32_t A = hi + sc_v;
                        return (uint32_t)(((neg_lim + (int)(sc_v & 0xFFu)) + (int)Bq2[v16_byte2(A)]) + (int)Bq3[A >> 24]);
                    });
                } else if (s1_drop == 1) {
                    return scan_n4_spec(k4_start, n_it, [&](uint32_t sc_v) __attribute__((always_inline)) -> uint32_t {
                        const uint32_t A = hi + sc_v;
                        return (uint32_t)(((neg_lim + (int)(sc_v & 0xFFu)) + (int)Bq1[v16_byte1(A)]) + (int)Bq3[A >> 24]);
                    });
                } else {
                    return scan_n4_spec(k4_start, n_it, [&](uint32_t sc_v) __attribute__((always_inline)) -> uint32_t {
                        const uint32_t A = hi + sc_v;
                        return (uint32_t)(((neg_lim + (int)(sc_v & 0xFFu)) + (int)Bq1[v16_byte1(A)]) + (int)Bq2[v16_byte2(A)]);
                    });
                }
            }
            uint32_t hmask = 0u;
            #pragma unroll 1
            for (int r = 0; r < n_it; r++) score4_f32((k4_start + r) << 2, hi, lim_j, hmask);
            return hmask;
        };

        constexpr int SPLIT_SHIFT = IS_TERN ? 2 : 0;
        const int nw = (Kcur + 31) >> 5;
        const int n_tasks = nw << SPLIT_SHIFT;

        #pragma unroll 1
        while (true) {
            int task = 0;
            if (v16_elect_one()) task = v16_smem_atomic_add_s32(&F->next, 1);
            task = __shfl_sync(V16_FULL, task, 0);
            if (task >= n_tasks) break;

            const int w_loc = task >> SPLIT_SHIFT;
            const int part_idx = IS_TERN ? (task & ((1 << SPLIT_SHIFT) - 1)) : 0;
            const uint32_t j = (uint32_t)(w_loc * 32 + lane);
            const bool lane_act = ((int)j < Kcur);
            const uint32_t gx = lane_act ? bG[j] : 0u;
            const uint32_t mu = lane_act ? bM[j] : 0x7F800000u;
            const float mj = __uint_as_float(mu);
            const float mmin_w = __uint_as_float(__reduce_min_sync(V16_FULL, mu));

            int k_lim;
            if (!use_q8) {
                k_lim = n_surv;
            } else {
                const float rem_w = __fsub_ru(T_safe, __fadd_rd(mmin_w, emin_all_rd));
                if (!(rem_w >= 0.0f)) continue;
                const int qlim_w = __float2int_ru(__fmul_ru(rem_w, q8_scale)) + 1;
                if (qlim_w <= 0) continue;
                int bkt_lim = (qlim_w + 7) >> 3;
                if (bkt_lim > 32) bkt_lim = 32;
                k_lim = (int)F->bkt_off[bkt_lim];
            }
            if (k_lim == 0) continue;

            int k_beg = 0, k_end = k_lim;
            if constexpr (IS_TERN) {
                constexpr int NPART = 1 << SPLIT_SHIFT;
                if (k_lim <= NPART * 16) {
                    if (part_idx != 0) continue;
                } else {
                    const int q_sz = ((k_lim + NPART - 1) >> SPLIT_SHIFT) & ~3;
                    k_beg = part_idx * q_sz;
                    k_end = (part_idx == NPART - 1) ? k_lim : min(k_beg + q_sz, k_lim);
                }
                k_beg = __shfl_sync(V16_FULL, k_beg, 0);
                k_end = __shfl_sync(V16_FULL, k_end, 0);
                if (k_beg >= k_end) continue;
            }
#ifdef V16_PROF_PHASES
            if (lane == 0) {
                atomicAdd(&g_v16_prof[11], (unsigned long long)(k_end - k_beg));
                atomicAdd(&g_v16_prof[14], 1ull);
            }
#endif

            const uint32_t jb_sh = j << 13;
            const uint32_t hi = lane_act ? (gx * K0p_sh) : 0u;
            int neg_lim = 0;
            float lim_j = -1.0f;
            if (lane_act) {
                if (use_q8) {
                    const float rem_j = __fsub_ru(T_safe, __fadd_rd(mj, emin_all_rd));
                    if (rem_j >= 0.0f) {
                        const int qj = __float2int_ru(__fmul_ru(rem_j, q8_scale)) + 1;
                        neg_lim = (qj >= 254) ? -2048 : -(qj + 1);
                    }
                } else {
                    lim_j = (T_safe >= 1e35f) ? V16_INF : __fsub_ru(T_safe, mj);
                }
            }

            int kc = k_beg;
            #pragma unroll 1
            for (; kc + 64 <= k_end; kc += 64) {
                uint32_t h0 = 0u, h1 = 0u;
                const int k4 = kc >> 2;
                if (use_q8) {
                    if constexpr (IS_TERN) {
                        scan64_q_spec(k4, [&](uint32_t sc_v) __attribute__((always_inline)) -> uint32_t {
                            const uint32_t A = hi + sc_v;
                            return (uint32_t)(((neg_lim + (int)(sc_v & 0xFFu)) + (int)Bq2[v16_byte2(A)]) + (int)Bq3[A >> 24]);
                        }, h0, h1);
                    } else if (s1_drop == 0) {
                        scan64_q_spec(k4, [&](uint32_t sc_v) __attribute__((always_inline)) -> uint32_t {
                            const uint32_t A = hi + sc_v;
                            return (uint32_t)(((neg_lim + (int)(sc_v & 0xFFu)) + (int)Bq2[v16_byte2(A)]) + (int)Bq3[A >> 24]);
                        }, h0, h1);
                    } else if (s1_drop == 1) {
                        scan64_q_spec(k4, [&](uint32_t sc_v) __attribute__((always_inline)) -> uint32_t {
                            const uint32_t A = hi + sc_v;
                            return (uint32_t)(((neg_lim + (int)(sc_v & 0xFFu)) + (int)Bq1[v16_byte1(A)]) + (int)Bq3[A >> 24]);
                        }, h0, h1);
                    } else {
                        scan64_q_spec(k4, [&](uint32_t sc_v) __attribute__((always_inline)) -> uint32_t {
                            const uint32_t A = hi + sc_v;
                            return (uint32_t)(((neg_lim + (int)(sc_v & 0xFFu)) + (int)Bq1[v16_byte1(A)]) + (int)Bq2[v16_byte2(A)]);
                        }, h0, h1);
                    }
                } else {
                    h0 = scan_n4(k4, 8, hi, neg_lim, lim_j);
                    h1 = scan_n4(k4 + 8, 8, hi, neg_lim, lim_j);
                }
                drain64(h0, h1, kc, jb_sh, hi, neg_lim);
            }
            if (kc < k_end) {
                const int left = k_end - kc;
                const int k4 = kc >> 2;
                const int nA = (left >= 32) ? 8 : ((left + 3) >> 2);
                const int nB = (left > 32) ? ((left - 32 + 3) >> 2) : 0;
                uint32_t h0 = scan_n4(k4, nA, hi, neg_lim, lim_j);
                if (left < 32) { h0 <<= (32 - 4 * nA); h0 &= ~(0xFFFFFFFFu >> left); }
                uint32_t h1 = 0u;
                if (nB > 0) {
                    h1 = scan_n4(k4 + 8, nB, hi, neg_lim, lim_j);
                    h1 <<= (32 - 4 * nB); h1 &= ~(0xFFFFFFFFu >> (left - 32));
                }
                drain64(h0, h1, kc, jb_sh, hi, neg_lim);
            }
        }
    }

    if (qn0 > 0) {
        V16_SYNCWARP();
        flush_exact_v16<KM, IS_TERN, NT>(L::qlow_base() + wid * L::Q_PER_WARP_L, qn0);
    }
    __syncthreads();

    if (wid == 0) {
        const int c = (lane < NP) ? F->p_cnt[lane] : 0;
        const int ovf = __any_sync(V16_FULL, c > L::P_CAP_L) ? 1 : 0;
        const int large = __any_sync(V16_FULL, c > L::M_MAX_L) ? 1 : 0;
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up_sync(V16_FULL, inc, off);
            if (lane >= off) inc += y;
        }
        if (lane < NP) F->p_pref[lane] = (uint16_t)(inc - c);
        if (lane == NP - 1) F->p_pref[NP] = (uint16_t)inc;
        const int tot = __shfl_sync(V16_FULL, inc, NP - 1);
        if (lane == 0) {
            F->nraw = tot;
            F->p_ovf = ovf;
            F->p_large = large;
        }
    }
    __syncthreads();
}

// --- Exact In-Place Top-4096 Raw Truncation (matches fitq2_viterbi.cu MAX_CAND=4096 bit-for-bit) ---

template <int NT>
__device__ __forceinline__ void v16_parallel_scan_hist512_ptr(
    FixedV16* const F, int* const h, int* const ws, int need) {
    // NT == 512 -> 1 item/thr across 16 warps; NT == 256 -> 2 items/thr across 8 warps
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int hv0 = h[tid];
    int inc0 = hv0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, inc0, off); if (lane >= off) inc0 += y; }
    if (lane == 31) ws[wid] = inc0;
    if constexpr (NT == 256) {
        const int hv1 = h[tid + 256];
        int inc1 = hv1;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, inc1, off); if (lane >= off) inc1 += y; }
        if (lane == 31) ws[wid + 8] = inc1;
    }
    __syncthreads();

    if (wid == 0) {
        const int wv = (lane < 16) ? ws[lane] : 0;
        int winc = wv;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, winc, off); if (lane >= off) winc += y; }
        const unsigned hb = __ballot_sync(V16_FULL, (lane < 16) && (winc >= need));
        const int target_w = hb ? (__ffs(hb) - 1) : 15;
        const int prev_w = (target_w > 0) ? __shfl_sync(V16_FULL, winc, target_w - 1) : 0;
        const int thv = h[target_w * 32 + lane];
        int linc = thv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, linc, off); if (lane >= off) linc += y; }
        const unsigned lb = __ballot_sync(V16_FULL, prev_w + linc >= need);
        const int lhit = lb ? (__ffs(lb) - 1) : 31;
        const int prev_l = __shfl_sync(V16_FULL, linc - thv, lhit);
        const int meb = __shfl_sync(V16_FULL, thv, lhit);
        if (lane == 0) { F->eb = target_w * 32 + lhit; F->prev_acc = prev_w + prev_l; F->m_eb = meb; }
    }
    __syncthreads();
}

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void truncate_raw_4096_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const tmp = F->buf_uniq_ptr;
    int* const hist = reinterpret_cast<int*>(L::ht_u());
    int* const ws   = hist + NBIN_SEL;

    // Back up bM once per step before ht_u overlays o_bM (race-free 2-sync!)
    const bool need_save = (F->bM_saved == 0);
    if (need_save) {
        const int n_u4 = (F->Kcur + 3) >> 2;
        const uint4* const src4 = reinterpret_cast<const uint4*>(L::bM());
        uint4* const dst4 = reinterpret_cast<uint4*>(F->bM_bak_ptr);
        for (int i = tid; i < n_u4; i += NT) dst4[i] = src4[i];
    }
    __syncthreads();
    if (tid == 0) { F->bM_saved = 1; F->bM_clobbered = 1; F->umin = 0xFFFFFFFFu; F->umax = 0u; F->ecur = 0; }
    __syncthreads();

    uint32_t l_min = 0xFFFFFFFFu, l_max = 0u;
    for (int p = 0; p < NP; p++) {
        const int c = F->p_cnt[p];
        const uint2* const src = buf_raw + (size_t)p * L::P_STRIDE_L;
        for (int i = tid; i < c; i += NT) {
            const uint32_t u = src[i].x;
            l_min = min(l_min, u);
            l_max = max(l_max, u);
        }
    }
    const uint32_t r_min = __reduce_min_sync(V16_FULL, l_min);
    const uint32_t r_max = __reduce_max_sync(V16_FULL, l_max);
    if (v16_elect_one() && r_max >= r_min) {
        v16_smem_red_min_u32(&F->umin, r_min);
        v16_smem_red_max_u32(&F->umax, r_max);
    }
    __syncthreads();

    uint32_t lo = F->umin, hi = F->umax;
    int need = MAX_CAND;
    int m_eb = F->nraw;

    while (lo < hi) {
        const uint32_t diff = hi - lo;
        const int hb = 31 - __clz(diff);
        const int sh = (hb >= 9) ? (hb - 8) : 0;
        hist[tid] = 0; if constexpr (NT == 256) hist[tid + 256] = 0;
        __syncthreads();
        for (int p = 0; p < NP; p++) {
            const int c = F->p_cnt[p];
            const uint2* const src = buf_raw + (size_t)p * L::P_STRIDE_L;
            for (int i = tid; i < c; i += NT) {
                const uint32_t u = src[i].x;
                if (u >= lo && u <= hi) {
                    v16_smem_red_add_s32(&hist[(u - lo) >> sh], 1);
                }
            }
        }
        __syncthreads();
        v16_parallel_scan_hist512_ptr<NT>(F, hist, ws, need);
        const uint32_t new_lo = lo + ((uint32_t)F->eb << sh);
        const uint32_t span = (sh == 0) ? 0u : ((1u << sh) - 1u);
        const uint32_t new_hi = (hi - new_lo <= span) ? hi : (new_lo + span);
        lo = new_lo;
        hi = new_hi;
        need -= F->prev_acc;
        m_eb = F->m_eb;
        if (m_eb == need) break;
    }

    const unsigned lt = v16_lanemask_lt();
    auto emit_cond = [&](bool take, uint2 cl) __attribute__((always_inline)) {
        const unsigned bm = __ballot_sync(V16_FULL, take);
        if (bm) {
            int base = 0;
            if (v16_elect_one()) base = v16_smem_atomic_add_s32(&F->ecur, __popc(bm));
            base = __shfl_sync(V16_FULL, base, 0);
            if (take) {
                const int pos = base + __popc(bm & lt);
                if (pos < MAX_CAND) tmp[pos] = cl;
            }
        }
    };

    if (m_eb == need) {
        for (int p = 0; p < NP; p++) {
            const int c = F->p_cnt[p];
            const int cu = ((c + NT - 1) / NT) * NT;
            const uint2* const src = buf_raw + (size_t)p * L::P_STRIDE_L;
            for (int i = tid; i < cu; i += NT) {
                uint2 cl{};
                bool take = false;
                if (i < c) { cl = src[i]; take = (cl.x <= hi); }
                emit_cond(take, cl);
            }
        }
    } else {
        const uint32_t u_th = lo;
        uint32_t s_min = 0xFFFFFFFFu, s_max = 0u;
        for (int p = 0; p < NP; p++) {
            const int c = F->p_cnt[p];
            const int cu = ((c + NT - 1) / NT) * NT;
            const uint2* const src = buf_raw + (size_t)p * L::P_STRIDE_L;
            for (int i = tid; i < cu; i += NT) {
                uint2 cl{};
                bool take = false;
                if (i < c) {
                    cl = src[i];
                    if (cl.x < u_th) {
                        take = true;
                    } else if (cl.x == u_th) {
                        const uint32_t sv = L::tag_full_s(cl.y);
                        s_min = min(s_min, sv);
                        s_max = max(s_max, sv);
                    }
                }
                emit_cond(take, cl);
            }
        }
        __syncthreads();
        if (tid == 0) { F->umin = 0xFFFFFFFFu; F->umax = 0u; }
        __syncthreads();
        const uint32_t rs_min = __reduce_min_sync(V16_FULL, s_min);
        const uint32_t rs_max = __reduce_max_sync(V16_FULL, s_max);
        if (v16_elect_one() && rs_max >= rs_min) {
            v16_smem_red_min_u32(&F->umin, rs_min);
            v16_smem_red_max_u32(&F->umax, rs_max);
        }
        __syncthreads();

        uint32_t s_lo = F->umin, s_hi = F->umax;
        int rem_need = need;
        while (s_lo < s_hi) {
            const uint32_t diff = s_hi - s_lo;
            const int hb = 31 - __clz(diff);
            const int sh = (hb >= 9) ? (hb - 8) : 0;
            hist[tid] = 0; if constexpr (NT == 256) hist[tid + 256] = 0;
            __syncthreads();
            for (int p = 0; p < NP; p++) {
                const int c = F->p_cnt[p];
                const uint2* const src = buf_raw + (size_t)p * L::P_STRIDE_L;
                for (int i = tid; i < c; i += NT) {
                    const uint2 cl = src[i];
                    if (cl.x == u_th) {
                        const uint32_t sv = L::tag_full_s(cl.y);
                        if (sv >= s_lo && sv <= s_hi) {
                            v16_smem_red_add_s32(&hist[(sv - s_lo) >> sh], 1);
                        }
                    }
                }
            }
            __syncthreads();
            v16_parallel_scan_hist512_ptr<NT>(F, hist, ws, rem_need);
            const uint32_t new_lo = s_lo + ((uint32_t)F->eb << sh);
            const uint32_t span = (sh == 0) ? 0u : ((1u << sh) - 1u);
            const uint32_t new_hi = (s_hi - new_lo <= span) ? s_hi : (new_lo + span);
            s_lo = new_lo;
            s_hi = new_hi;
            rem_need -= F->prev_acc;
            if (F->m_eb == rem_need) break;
        }

        for (int p = 0; p < NP; p++) {
            const int c = F->p_cnt[p];
            const int cu = ((c + NT - 1) / NT) * NT;
            const uint2* const src = buf_raw + (size_t)p * L::P_STRIDE_L;
            for (int i = tid; i < cu; i += NT) {
                uint2 cl{};
                bool take = false;
                if (i < c) {
                    cl = src[i];
                    if (cl.x == u_th && L::tag_full_s(cl.y) <= s_hi) take = true;
                }
                emit_cond(take, cl);
            }
        }
    }
    __syncthreads();

    if (F->ecur != MAX_CAND) {
        if (tid == 0) F->tile_ok = 0;
        __syncthreads();
        return;
    }

    if (tid < NP) F->p_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < MAX_CAND; i += NT) {
        const uint2 cl = tmp[i];
        const uint32_t gnext = L::tag_g_next(cl.y);
        const uint32_t part = (gnext * 0x9E3779B1u) >> 28;
        const int idx = v16_smem_atomic_add_s32(&F->p_cnt[part], 1);
        if (idx < L::P_CAP_L) buf_raw[(size_t)part * L::P_STRIDE_L + (size_t)idx] = cl;
    }
    __syncthreads();

    if (wid == 0) {
        const int c = (lane < NP) ? F->p_cnt[lane] : 0;
        const int ovf = __any_sync(V16_FULL, c > L::P_CAP_L) ? 1 : 0;
        const int large = __any_sync(V16_FULL, c > L::M_MAX_L) ? 1 : 0;
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up_sync(V16_FULL, inc, off);
            if (lane >= off) inc += y;
        }
        if (lane < NP) F->p_pref[lane] = (uint16_t)(inc - c);
        if (lane == NP - 1) F->p_pref[NP] = (uint16_t)inc;
        if (lane == 0) {
            F->raw_before_trunc = F->nraw;
            F->nraw = MAX_CAND;
            F->p_ovf = ovf;
            F->p_large = large;
            F->raw_truncated = 1;
            if (ovf) F->tile_ok = 0;
        }
    }
    __syncthreads();
}

// --- Pure-SMEM 16-partition atomic dedup (HT_N=1792 LIN / 2048 pow2 TERN, R_DEDUP=3 -> M_MAX=768!) ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void dedup_smem_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    constexpr int HT_N_L = L::HT_N_L;
    constexpr int R_DEDUP = L::R_DEDUP;
    constexpr int M_MAX_L = L::M_MAX_L;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31;
    const unsigned lt = v16_lanemask_lt();
    const uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const buf_uniq = F->buf_uniq_ptr;
    uint16_t* const buf_jb = F->buf_uniq_jb_ptr;
    uint32_t* const ht_u = L::ht_u();
    uint32_t* const ht_uc = L::ht_uc();
    int* const dhist = L::dhist();
    const uint16_t* const p_pref = F->p_pref;
    const uint4 ones4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    const bool need_jb = (F->cur_need_jb != 0);

    // Back up bM once per step before ht_u overlays o_bM (race-free 2-sync!)
    const bool need_save = (F->bM_saved == 0);
    if (need_save) {
        const int n_u4 = (F->Kcur + 3) >> 2;
        const uint4* const src4 = reinterpret_cast<const uint4*>(L::bM());
        uint4* const dst4 = reinterpret_cast<uint4*>(F->bM_bak_ptr);
        for (int i = tid; i < n_u4; i += NT) dst4[i] = src4[i];
    }
    __syncthreads();

    const uint32_t rlo = F->umin_raw;
    const uint32_t rhi = F->umax_raw;
    const bool dhist_en = (!F->cur_all_fit) && (rlo < 0x7F800000u) && (rhi > rlo);
    const uint32_t dhist_lo = dhist_en ? rlo : 0u;
    const int dhist_sh = dhist_en ? v16_hist_shift_256(rhi - rlo) : 0;

    if (tid == 0) {
        F->bM_saved = 1;
        F->bM_clobbered = 1;
        F->cnt = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
        F->has_tie = 0;
        F->hist_valid = dhist_en ? 1 : 0;
        F->dhist_lo = dhist_lo;
        F->dhist_sh = dhist_sh;
    }
    if (dhist_en && tid < 256) dhist[tid] = 0;

    const int my_pref_end = (lane < NP) ? (int)p_pref[lane + 1] : 0x3FFFFFFF;

    auto pick_batch = [&](int p_start, int& p_end, int& batch_n) __attribute__((always_inline)) {
        const int base_off = (int)p_pref[p_start];
        const int lim = base_off + M_MAX_L;
        const unsigned ok = __ballot_sync(V16_FULL, (lane >= p_start) && (lane < NP) && (my_pref_end <= lim));
        if (!ok) { p_end = NP; batch_n = 0; return NP; }
        p_end = 32 - __clz(ok);
        batch_n = (int)p_pref[p_end] - base_off;
        return p_start;
    };

    auto load_one = [&](int p_beg, int p_end, int g_off) __attribute__((always_inline)) -> uint2 {
        int pp = p_beg;
        if (pp + 8 < p_end && g_off >= (int)p_pref[pp + 8]) pp += 8;
        if (pp + 4 < p_end && g_off >= (int)p_pref[pp + 4]) pp += 4;
        if (pp + 2 < p_end && g_off >= (int)p_pref[pp + 2]) pp += 2;
        if (pp + 1 < p_end && g_off >= (int)p_pref[pp + 1]) pp += 1;
        return buf_raw[(size_t)pp * L::P_STRIDE_L + (size_t)(g_off - (int)p_pref[pp])];
    };

    auto load_batch = [&](int p_beg, int p_end, int batch_n,
                          uint2& cl0, bool& v0, uint2& cl1, bool& v1,
                          uint2& cl2, bool& v2, uint2& cl3, bool& v3) __attribute__((always_inline)) {
        const int base_off = (int)p_pref[p_beg];
        v0 = (tid < batch_n);
        if (v0) cl0 = load_one(p_beg, p_end, base_off + tid);
        v1 = (tid + NT < batch_n);
        if (v1) cl1 = load_one(p_beg, p_end, base_off + tid + NT);
        if constexpr (R_DEDUP >= 3) {
            v2 = (tid + 2 * NT < batch_n);
            if (v2) cl2 = load_one(p_beg, p_end, base_off + tid + 2 * NT);
        } else {
            v2 = false;
        }
        if constexpr (R_DEDUP >= 4) {
            v3 = (tid + 3 * NT < batch_n);
            if (v3) cl3 = load_one(p_beg, p_end, base_off + tid + 3 * NT);
        } else {
            v3 = false;
        }
    };

    auto clear_ht = [&]() __attribute__((always_inline)) {
        uint4* const u4 = reinterpret_cast<uint4*>(ht_u);
        uint4* const c4 = reinterpret_cast<uint4*>(ht_uc);
        for (int i = tid; i < HT_N_L / 4; i += NT) {
            u4[i] = ones4;
            c4[i] = ones4;
        }
    };

    int p_end = 0, batch_n = 0;
    int p_cur = pick_batch(0, p_end, batch_n);
    if (p_cur >= NP || batch_n == 0) {
        if (tid == 0) F->hist_valid = 0;
        __syncthreads();
        return;
    }

    uint2 cl0{}, cl1{}, cl2{}, cl3{};
    bool v0 = false, v1 = false, v2 = false, v3 = false;
    load_batch(p_cur, p_end, batch_n, cl0, v0, cl1, v1, cl2, v2, cl3, v3);
    clear_ht();
    __syncthreads();

    uint32_t l_min = 0x7F800000u, l_max = 0u;

    auto insert_u = [&](uint32_t uc, uint32_t u) __attribute__((always_inline)) -> uint32_t {
        uint32_t slot, stride;
        if constexpr (HT_N_L == 2048) {
            slot = (u * 0x85EBCA6Bu) >> 21;
            stride = (u >> 9) | 1u;
        } else {
            slot = __umulhi(u * 0x85EBCA6Bu, (uint32_t)HT_N_L);
            const uint32_t r = (u >> 9) & 3u;
            stride = (r == 3u) ? 9u : (2u * r + 1u); // {1, 3, 5, 9}: all coprime to 1792 = 256 * 7
        }
        #pragma unroll 1
        while (true) {
            const uint32_t prev = v16_smem_atomic_cas_u32(&ht_u[slot], 0xFFFFFFFFu, u);
            if (prev == 0xFFFFFFFFu) {
                v16_smem_red_min_u32(&ht_uc[slot], uc);
                return slot;
            }
            if ((prev & 0x3FFFFFFFu) == u) {
                if (prev == u) v16_smem_red_or_u32(&ht_u[slot], 0x40000000u);
                v16_smem_red_min_u32(&ht_uc[slot], uc);
                return slot;
            }
            if constexpr (HT_N_L == 2048) {
                slot = (slot + stride) & 2047u;
            } else {
                slot += stride;
                if (slot >= (uint32_t)HT_N_L) slot -= (uint32_t)HT_N_L;
            }
        }
    };

    #pragma unroll 1
    while (true) {
        const uint32_t u0 = v0 ? L::tag_g_next(cl0.y) : 0u;
        uint32_t s01 = v0 ? insert_u(cl0.x, u0) : 0u;
        const uint32_t u1 = v1 ? L::tag_g_next(cl1.y) : 0u;
        s01 |= ((v1 ? insert_u(cl1.x, u1) : 0u) << 16);
        uint32_t u2 = 0u, s23 = 0u, u3 = 0u;
        if constexpr (R_DEDUP >= 3) {
            u2 = v2 ? L::tag_g_next(cl2.y) : 0u;
            s23 = v2 ? insert_u(cl2.x, u2) : 0u;
        }
        if constexpr (R_DEDUP >= 4) {
            u3 = v3 ? L::tag_g_next(cl3.y) : 0u;
            s23 |= ((v3 ? insert_u(cl3.x, u3) : 0u) << 16);
        }
        __syncthreads();

        // Pass 2: ht_u is READ-ONLY (in-place Bit-30 dup flag -> 0 atomics on unique items, racecheck-clean!)
        auto check_slot = [&](uint2 cl, bool vk, uint32_t sk, bool& dk, bool& emk, bool& tiek) __attribute__((always_inline)) {
            dk = false; emk = false; tiek = false;
            if (vk) {
                dk = ((ht_u[sk] & 0x40000000u) != 0u);
                if (!dk) {
                    emk = true;
                } else {
                    const uint32_t pc = v16_smem_atomic_cas_u32(&ht_uc[sk], cl.x, cl.x | 0x80000000u);
                    emk = (pc == cl.x);
                    tiek = (!emk) && ((pc & 0x7FFFFFFFu) == cl.x);
                }
            }
        };
        bool d0, emit0, tie0, d1, emit1, tie1;
        bool d2 = false, emit2 = false, tie2 = false, d3 = false, emit3 = false, tie3 = false;
        check_slot(cl0, v0, s01 & 0xFFFFu, d0, emit0, tie0);
        check_slot(cl1, v1, s01 >> 16, d1, emit1, tie1);
        if constexpr (R_DEDUP >= 3) check_slot(cl2, v2, s23 & 0xFFFFu, d2, emit2, tie2);
        if constexpr (R_DEDUP >= 4) check_slot(cl3, v3, s23 >> 16, d3, emit3, tie3);
        if (need_jb && __any_sync(V16_FULL, tie0 || tie1 || tie2 || tie3)) {
            if (v16_elect_one()) v16_smem_red_or_u32(&F->has_tie, 1u);
        }

        const unsigned bm0 = __ballot_sync(V16_FULL, emit0);
        const unsigned bm1 = __ballot_sync(V16_FULL, emit1);
        const unsigned bm2 = (R_DEDUP >= 3) ? __ballot_sync(V16_FULL, emit2) : 0u;
        const unsigned bm3 = (R_DEDUP >= 4) ? __ballot_sync(V16_FULL, emit3) : 0u;
        const int c0 = __popc(bm0), c1 = __popc(bm1);
        const int c2 = (R_DEDUP >= 3) ? __popc(bm2) : 0;
        const int tot_w = c0 + c1 + c2 + ((R_DEDUP >= 4) ? __popc(bm3) : 0);
        int out_i0 = BUF_UNIQ, out_i1 = BUF_UNIQ, out_i2 = BUF_UNIQ, out_i3 = BUF_UNIQ;
        if (tot_w) {
            int base = 0;
            if (v16_elect_one()) base = v16_smem_atomic_add_s32(&F->cnt, tot_w);
            base = __shfl_sync(V16_FULL, base, 0);
            auto emit_one = [&](int out_i, uint2 cl, uint32_t uv) __attribute__((always_inline)) {
                const bool in_b = (out_i < BUF_UNIQ);
                if (in_b) {
                    buf_uniq[out_i] = make_uint2(cl.x, uv);
                    if (need_jb) buf_jb[out_i] = (uint16_t)(cl.y >> L::KS_C);
                    l_min = min(l_min, cl.x);
                    l_max = max(l_max, cl.x);
                }
                if (dhist_en && in_b && cl.x >= dhist_lo) {
                    const uint32_t hb = (cl.x - dhist_lo) >> dhist_sh;
                    if (hb < 256u) v16_smem_red_add_s32(&dhist[hb], 1);
                }
            };
            if (emit0) { out_i0 = base + __popc(bm0 & lt); emit_one(out_i0, cl0, u0); }
            if (emit1) { out_i1 = base + c0 + __popc(bm1 & lt); emit_one(out_i1, cl1, u1); }
            if constexpr (R_DEDUP >= 3) {
                if (emit2) { out_i2 = base + c0 + c1 + __popc(bm2 & lt); emit_one(out_i2, cl2, u2); }
            }
            if constexpr (R_DEDUP >= 4) {
                if (emit3) { out_i3 = base + c0 + c1 + c2 + __popc(bm3 & lt); emit_one(out_i3, cl3, u3); }
            }
        }
        __syncthreads();

        if (need_jb && F->has_tie) {
            unsigned long long* const tie_tmp = F->tie_tmp_ptr;
            for (int s = tid; s < HT_N_L; s += NT) tie_tmp[s] = ~0ull;
            if (emit0 && d0) ht_u[s01 & 0xFFFFu] = (uint32_t)out_i0;
            if (emit1 && d1) ht_u[s01 >> 16] = (uint32_t)out_i1;
            if constexpr (R_DEDUP >= 3) {
                if (emit2 && d2) ht_u[s23 & 0xFFFFu] = (uint32_t)out_i2;
            }
            if constexpr (R_DEDUP >= 4) {
                if (emit3 && d3) ht_u[s23 >> 16] = (uint32_t)out_i3;
            }
            __syncthreads();
            auto tie_upd = [&](uint2 cl, bool dk, uint32_t sk) __attribute__((always_inline)) {
                if (dk && cl.x == (ht_uc[sk] & 0x7FFFFFFFu)) {
                    const uint32_t full_s = L::tag_full_s(cl.y);
                    atomicMin(&tie_tmp[sk], ((unsigned long long)full_s << 16) | (unsigned long long)(cl.y >> L::KS_C));
                }
            };
            tie_upd(cl0, d0, s01 & 0xFFFFu);
            tie_upd(cl1, d1, s01 >> 16);
            if constexpr (R_DEDUP >= 3) tie_upd(cl2, d2, s23 & 0xFFFFu);
            if constexpr (R_DEDUP >= 4) tie_upd(cl3, d3, s23 >> 16);
            __syncthreads();
            for (int s = tid; s < HT_N_L; s += NT) {
                const unsigned long long tk = tie_tmp[s];
                if (tk != ~0ull) {
                    const int out_i = (int)ht_u[s];
                    if (out_i < BUF_UNIQ) buf_jb[out_i] = (uint16_t)(tk & 0xFFFFu);
                }
            }
            if (tid == 0) F->has_tie = 0;
            __syncthreads();
        }

        if (p_end >= NP) break;
        int nxt_end = 0, nxt_n = 0;
        const int nxt_cur = pick_batch(p_end, nxt_end, nxt_n);
        if (nxt_cur >= NP || nxt_n == 0) break;
        load_batch(nxt_cur, nxt_end, nxt_n, cl0, v0, cl1, v1, cl2, v2, cl3, v3);
        clear_ht();
        p_cur = nxt_cur; p_end = nxt_end; batch_n = nxt_n;
        __syncthreads();
    }

    const uint32_t r_min = __reduce_min_sync(V16_FULL, l_min);
    const uint32_t r_max = __reduce_max_sync(V16_FULL, l_max);
    if (v16_elect_one() && r_max >= r_min) {
        v16_smem_red_min_u32(&F->umin, r_min);
        v16_smem_red_max_u32(&F->umax, r_max);
    }
    __syncthreads();
}

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void dedup_large_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    constexpr int HT_N_L = L::HT_N_L;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x;
    const unsigned lt = v16_lanemask_lt();
    const uint2* const buf_raw = F->buf_raw_ptr;
    uint2* const buf_uniq = F->buf_uniq_ptr;
    uint16_t* const buf_jb = F->buf_uniq_jb_ptr;
    uint32_t* const ht_u = L::ht_u();
    uint32_t* const ht_uc = L::ht_uc();
    uint32_t* const tie_out = F->tie_out_ptr;
    const uint4 ones4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    const bool need_jb = (F->cur_need_jb != 0);

    // Back up bM once per step before ht_u overlays o_bM (race-free 2-sync!)
    const bool need_save = (F->bM_saved == 0);
    if (need_save) {
        const int n_u4 = (F->Kcur + 3) >> 2;
        const uint4* const src4 = reinterpret_cast<const uint4*>(L::bM());
        uint4* const dst4 = reinterpret_cast<uint4*>(F->bM_bak_ptr);
        for (int i = tid; i < n_u4; i += NT) dst4[i] = src4[i];
    }
    __syncthreads();

    if (tid == 0) {
        F->bM_saved = 1;
        F->bM_clobbered = 1;
        F->cnt = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
        F->has_tie = 0;
        F->hist_valid = 0;
    }
    __syncthreads();

    uint32_t l_min = 0x7F800000u, l_max = 0u;

    for (int p = 0; p < NP; p++) {
        const int c = F->p_cnt[p];
        if (c == 0) continue;
        const uint2* const src = buf_raw + (size_t)p * L::P_STRIDE_L;
        const int n_sub = (c <= (HT_N_L * 3 / 4)) ? 1 : ((c <= (HT_N_L * 3 / 2)) ? 2 : 4);
        const int sub_shift = (n_sub == 2) ? 31 : 30;
        const int hash_lsh  = (n_sub == 1) ? 0 : (32 - sub_shift);
        const int c_u = ((c + NT - 1) / NT) * NT;

        for (int sub = 0; sub < n_sub; sub++) {
            uint4* const u4 = reinterpret_cast<uint4*>(ht_u);
            uint4* const c4 = reinterpret_cast<uint4*>(ht_uc);
            for (int i = tid; i < HT_N_L / 4; i += NT) { u4[i] = ones4; c4[i] = ones4; }
            __syncthreads();
            if (tid == 0) F->has_tie = 0;
            __syncthreads();

            int local_ht_ovf = 0;
            for (int i = tid; i < c; i += NT) {
                const uint2 cl = src[i];
                const uint32_t u = L::tag_g_next(cl.y);
                const uint32_t h = u * 0x85EBCA6Bu;
                if (n_sub > 1 && (int)(h >> sub_shift) != sub) continue;
                uint32_t slot = __umulhi(h << hash_lsh, (uint32_t)HT_N_L);
                int probes = 0;
                #pragma unroll 1
                while (true) {
                    const uint32_t prev = v16_smem_atomic_cas_u32(&ht_u[slot], 0xFFFFFFFFu, u);
                    if (prev == 0xFFFFFFFFu || prev == u) break;
                    if (++probes >= HT_N_L) { local_ht_ovf = 1; break; }
                    if (++slot == (uint32_t)HT_N_L) slot = 0u;
                }
                if (!local_ht_ovf) v16_smem_red_min_u32(&ht_uc[slot], cl.x);
            }
            if (__any_sync(V16_FULL, local_ht_ovf)) { if (v16_elect_one()) atomicExch(&F->tile_ok, 0); }
            __syncthreads();
            if (!F->tile_ok) return;

            int local_tie = 0;
            for (int i = tid; i < c_u; i += NT) {
                bool emit = false;
                uint32_t e_uc = 0u, e_u = 0u, e_low = 0u, e_slot = 0u;
                if (i < c) {
                    const uint2 cl = src[i];
                    const uint32_t u = L::tag_g_next(cl.y);
                    const uint32_t h = u * 0x85EBCA6Bu;
                    if (n_sub == 1 || (int)(h >> sub_shift) == sub) {
                        uint32_t slot = __umulhi(h << hash_lsh, (uint32_t)HT_N_L);
                        #pragma unroll 1
                        while ((v16_smem_ld_relaxed_u32(&ht_u[slot]) & 0x7FFFFFFFu) != u) {
                            if (++slot == (uint32_t)HT_N_L) slot = 0u;
                        }
                        if (cl.x == ht_uc[slot]) {
                            const uint32_t prev = v16_smem_atomic_cas_u32(&ht_u[slot], u, 0x80000000u | u);
                            if (prev == u) { emit = true; e_uc = cl.x; e_u = u; e_low = cl.y; e_slot = slot; }
                            else local_tie = 1;
                        }
                    }
                }
                const unsigned bm = __ballot_sync(V16_FULL, emit);
                if (bm) {
                    int base = 0;
                    if (v16_elect_one()) base = v16_smem_atomic_add_s32(&F->cnt, __popc(bm));
                    base = __shfl_sync(V16_FULL, base, 0);
                    if (emit) {
                        const int out_i = base + __popc(bm & lt);
                        if (out_i < BUF_UNIQ) {
                            buf_uniq[out_i] = make_uint2(e_uc, e_u);
                            if (need_jb) buf_jb[out_i] = (uint16_t)(e_low >> L::KS_C);
                            l_min = min(l_min, e_uc);
                            l_max = max(l_max, e_uc);
                        }
                        if (need_jb) tie_out[e_slot] = (uint32_t)out_i;
                    }
                }
            }
            if (need_jb && __any_sync(V16_FULL, local_tie)) { if (v16_elect_one()) v16_smem_red_or_u32(&F->has_tie, 1u); }
            __syncthreads();

            if (need_jb && F->has_tie) {
                unsigned long long* const tie_tmp = F->tie_tmp_ptr;
                for (int s = tid; s < HT_N_L; s += NT) tie_tmp[s] = ~0ull;
                __syncthreads();
                for (int i = tid; i < c; i += NT) {
                    const uint2 cl = src[i];
                    const uint32_t u = L::tag_g_next(cl.y);
                    const uint32_t h = u * 0x85EBCA6Bu;
                    if (n_sub > 1 && (int)(h >> sub_shift) != sub) continue;
                    uint32_t slot = __umulhi(h << hash_lsh, (uint32_t)HT_N_L);
                    #pragma unroll 1
                    while ((ht_u[slot] & 0x7FFFFFFFu) != u) {
                        if (++slot == (uint32_t)HT_N_L) slot = 0u;
                    }
                    if (cl.x == ht_uc[slot]) {
                        const uint32_t full_s = L::tag_full_s(cl.y);
                        const unsigned long long tk =
                            ((unsigned long long)full_s << 16) | (unsigned long long)(cl.y >> L::KS_C);
                        atomicMin(&tie_tmp[slot], tk);
                    }
                }
                __syncthreads();
                for (int s = tid; s < HT_N_L; s += NT) {
                    const unsigned long long tk = tie_tmp[s];
                    if (tk != ~0ull) {
                        const int out_i = (int)tie_out[s];
                        if (out_i < BUF_UNIQ) buf_jb[out_i] = (uint16_t)(tk & 0xFFFFu);
                    }
                }
                if (tid == 0) F->has_tie = 0;
                __syncthreads();
            }
        }
    }

    const uint32_t r_min = __reduce_min_sync(V16_FULL, l_min);
    const uint32_t r_max = __reduce_max_sync(V16_FULL, l_max);
    if (v16_elect_one() && r_max >= r_min) {
        v16_smem_red_min_u32(&F->umin, r_min);
        v16_smem_red_max_u32(&F->umax, r_max);
    }
    __syncthreads();
}

// --- 512-bin bucket-sorted select_beam + Pass-1 anc early exit + MAX_CAND=4096 exactness guard ---

template <int KM, bool IS_TERN, int NT>
__device__ __forceinline__ void v16_parallel_scan_hist256(const int* __restrict__ h, int need, bool save_sel_off) {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    int* const ws = L::wsum();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;

    int hv0 = 0, inc0 = 0;
    if (tid < 256) {
        hv0 = h[tid];
        inc0 = hv0;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, inc0, off); if (lane >= off) inc0 += y; }
        if (lane == 31) ws[wid] = inc0;
    }
    __syncthreads();

    if (wid == 0) {
        const int wv = (lane < 8) ? ws[lane] : 0;
        int winc = wv;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, winc, off); if (lane >= off) winc += y; }
        if (save_sel_off && lane < 8) ws[lane] = winc - wv;
        const unsigned hb = __ballot_sync(V16_FULL, (lane < 8) && (winc >= need));
        const int target_w = hb ? (__ffs(hb) - 1) : 7;
        const int prev_w = (target_w > 0) ? __shfl_sync(V16_FULL, winc, target_w - 1) : 0;
        const int thv = h[target_w * 32 + lane];
        int linc = thv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, linc, off); if (lane >= off) linc += y; }
        const unsigned lb = __ballot_sync(V16_FULL, prev_w + linc >= need);
        const int lhit = lb ? (__ffs(lb) - 1) : 31;
        const int prev_l = __shfl_sync(V16_FULL, linc - thv, lhit);
        const int meb = __shfl_sync(V16_FULL, thv, lhit);
        if (lane == 0) { F->eb = target_w * 32 + lhit; F->prev_acc = prev_w + prev_l; F->m_eb = meb; F->ecur = 0; }
    }
    __syncthreads();
    if (save_sel_off) {
        if (tid < 256) L::sel_off()[tid] = ws[wid] + (inc0 - hv0);
        __syncthreads();
    }
}

template <int KM, bool IS_TERN, int NT>
__device__ __forceinline__ void v16_parallel_scan_hist512(int need, bool save_sel_off) {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    int* const h = L::hist();
    int* const ws = L::wsum();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;

    // NT == 512 -> 1 item/thr across 16 warps; NT == 256 -> 2 items/thr across 8 warps
    const int hv0 = h[tid];
    int inc0 = hv0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, inc0, off); if (lane >= off) inc0 += y; }
    if (lane == 31) ws[wid] = inc0;
    int hv1 = 0, inc1 = 0;
    if constexpr (NT == 256) {
        hv1 = h[tid + 256];
        inc1 = hv1;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, inc1, off); if (lane >= off) inc1 += y; }
        if (lane == 31) ws[wid + 8] = inc1;
    }
    __syncthreads();

    if (wid == 0) {
        const int wv = (lane < 16) ? ws[lane] : 0;
        int winc = wv;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, winc, off); if (lane >= off) winc += y; }
        if (save_sel_off && lane < 16) ws[lane] = winc - wv;
        const unsigned hb = __ballot_sync(V16_FULL, (lane < 16) && (winc >= need));
        const int target_w = hb ? (__ffs(hb) - 1) : 15;
        const int prev_w = (target_w > 0) ? __shfl_sync(V16_FULL, winc, target_w - 1) : 0;
        const int thv = h[target_w * 32 + lane];
        int linc = thv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, linc, off); if (lane >= off) linc += y; }
        const unsigned lb = __ballot_sync(V16_FULL, prev_w + linc >= need);
        const int lhit = lb ? (__ffs(lb) - 1) : 31;
        const int prev_l = __shfl_sync(V16_FULL, linc - thv, lhit);
        const int meb = __shfl_sync(V16_FULL, thv, lhit);
        if (lane == 0) { F->eb = target_w * 32 + lhit; F->prev_acc = prev_w + prev_l; F->m_eb = meb; F->ecur = 0; }
    }
    __syncthreads();
    if (save_sel_off) {
        L::sel_off()[tid] = ws[wid] + (inc0 - hv0);
        if constexpr (NT == 256) {
            L::sel_off()[tid + 256] = ws[wid + 8] + (inc1 - hv1);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void v16_scan_hist256_w0(
    const int* __restrict__ h, int need, int lane, int& out_eb, int& out_prev, int& out_meb) {
    fitq2_scan_hist_w0<256>(h, need, lane, out_eb, out_prev, out_meb);
}

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void select_beam_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    constexpr int RMAX = L::RMAX_SEL;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int cnt = F->cnt, K = F->K, anc_mode = F->sel_anc_mode;
    uint32_t* const bt_or_anc_nxt = F->sel_dst_ptr;
    const uint32_t* const anc_cur = F->sel_src_anc;
    const bool all = (cnt <= K);
    const uint2* const buf_uniq = F->buf_uniq_ptr;
    uint32_t* const bG = L::bG();
    uint32_t* const bM = L::bM();

    constexpr int R_CACHE = 8;
    uint2 cu_reg[R_CACHE];
    #pragma unroll
    for (int r = 0; r < R_CACHE; r++) {
        const int i = r * NT + tid;
        cu_reg[r] = (i < cnt) ? buf_uniq[i] : make_uint2(0x7F800000u, 0u);
    }
    auto get_cu = [&](int r, int i) __attribute__((always_inline)) -> uint2 {
        return (r < R_CACHE) ? cu_reg[r] : buf_uniq[i];
    };

    const uint32_t umin0 = F->umin;
    const uint32_t umax0 = F->umax;
    const bool sel_sorted = (!all && umax0 > umin0);
    const bool use_dhist = sel_sorted && (F->hist_valid != 0) &&
                           (umin0 >= F->dhist_lo) &&
                           (((umax0 - F->dhist_lo) >> F->dhist_sh) < 256u);
    const uint32_t hist0_lo = use_dhist ? F->dhist_lo : umin0;
    uint32_t edge_lo = 0u;
    int sh = 0, sh0 = 0;
    unsigned long long cut = ~0ull;
    bool need_max_reduce = false;

    if (!all) {
        edge_lo = hist0_lo;
        int need = K, m_eb = cnt;

        if (umax0 > umin0) {
            sh0 = use_dhist ? F->dhist_sh : v16_hist_shift_512(umax0 - umin0 + 1u);
            sh = sh0;
            bool first_round = true;
            while (true) {
                if (first_round && use_dhist) {
                    v16_parallel_scan_hist256<KM, IS_TERN, NT>(L::dhist(), need, true);
                } else {
                    L::hist()[tid] = 0; if constexpr (NT == 256) L::hist()[tid + 256] = 0;
                    __syncthreads();
                    #pragma unroll
                    for (int r = 0; r < RMAX; r++) {
                        if (r * NT >= cnt) break;
                        const int i = r * NT + tid;
                        if (i < cnt) {
                            const uint32_t uc = get_cu(r, i).x;
                            if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)NBIN_SEL) {
                                v16_smem_red_add_s32(&L::hist()[(int)((uc - edge_lo) >> sh)], 1);
                            }
                        }
                    }
                    __syncthreads();
                    v16_parallel_scan_hist512<KM, IS_TERN, NT>(need, first_round);
                }
                first_round = false;
                const uint32_t eb = (uint32_t)F->eb;
                m_eb = F->m_eb; need -= F->prev_acc; edge_lo += eb << sh;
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
                #pragma unroll
                for (int r = 0; r < RMAX; r++) {
                    if (r * NT >= cnt) break;
                    const int i = r * NT + tid;
                    if (i < cnt) {
                        const uint2 cu = get_cu(r, i);
                        if (cu.x >= edge_lo && ((cu.x - edge_lo) >> sh) == 0u) {
                            edge[v16_smem_atomic_add_s32(&F->ecur, 1)] =
                                ((unsigned long long)cu.x << 32) | (unsigned long long)cu.y;
                        }
                    }
                }
                __syncthreads();
                if (wid == 0) {
                    unsigned long long v;
                    if (m_eb <= 32) {
                        unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
                        v16_warp_bitonic_sort32<unsigned long long>(ka, lane);
                        v = __shfl_sync(V16_FULL, ka, need - 1);
                    } else {
                        unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
                        unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
                        v16_warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
                        const int ri = need - 1;
                        v = (ri < 32) ? __shfl_sync(V16_FULL, ka, ri) : __shfl_sync(V16_FULL, kb, ri - 32);
                    }
                    if (lane == 0) { F->cut = v; F->ecur = 0; F->umax_sel = (uint32_t)(v >> 32); }
                }
                __syncthreads();
                cut = F->cut;
            } else {
                uint32_t u_lo = 0u;
                int u_sh = IS_TERN ? 12 : 16;
                while (true) {
                    if (tid < 256) L::hist()[tid] = 0;
                    __syncthreads();
                    #pragma unroll
                    for (int r = 0; r < RMAX; r++) {
                        if (r * NT >= cnt) break;
                        const int i = r * NT + tid;
                        if (i < cnt) {
                            const uint2 cu = get_cu(r, i);
                            if (cu.x == edge_lo && cu.y >= u_lo && ((cu.y - u_lo) >> u_sh) < 256u) {
                                v16_smem_red_add_s32(&L::hist()[(int)((cu.y - u_lo) >> u_sh)], 1);
                            }
                        }
                    }
                    __syncthreads();
                    if (wid == 0) {
                        int ebl, prev, meb;
                        v16_scan_hist256_w0(L::hist(), need, lane, ebl, prev, meb);
                        if (lane == 0) { F->eb = ebl; F->prev_acc = prev; F->m_eb = meb; F->ecur = 0; }
                    }
                    __syncthreads();
                    const uint32_t eb = (uint32_t)F->eb;
                    m_eb = F->m_eb; need -= F->prev_acc; u_lo += eb << u_sh;
                    if (m_eb == need || m_eb <= 64 || u_sh == 0) break;
                    u_sh = (u_sh > 8) ? (u_sh - 8) : 0;
                }
                if (m_eb == need) {
                    cut = ((unsigned long long)edge_lo << 32) | (unsigned long long)(u_lo + ((1u << u_sh) - 1u));
                    if (tid == 0) { F->ecur = 0; F->umax_sel = edge_lo; }
                    __syncthreads();
                } else {
                    #pragma unroll
                    for (int r = 0; r < RMAX; r++) {
                        if (r * NT >= cnt) break;
                        const int i = r * NT + tid;
                        if (i < cnt) {
                            const uint2 cu = get_cu(r, i);
                            if (cu.x == edge_lo && cu.y >= u_lo && ((cu.y - u_lo) >> u_sh) == 0u) {
                                edge[v16_smem_atomic_add_s32(&F->ecur, 1)] =
                                    ((unsigned long long)edge_lo << 32) | (unsigned long long)cu.y;
                            }
                        }
                    }
                    __syncthreads();
                    if (wid == 0) {
                        unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
                        unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
                        v16_warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
                        const int ri = need - 1;
                        const unsigned long long v = (ri < 32) ? __shfl_sync(V16_FULL, ka, ri) : __shfl_sync(V16_FULL, kb, ri - 32);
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

    // Stage into SMEM (bG, bM, s_jb) during scatter (0 global writes!), then 100%-coalesced bt_or_anc_nxt emit!
    const uint16_t* const buf_jb = F->buf_uniq_jb_ptr;
    int* const sel_off = L::sel_off();
    uint16_t* const s_jb = L::s_jb();
    uint32_t l_max = 0u;
    const unsigned lt = v16_lanemask_lt();

    if (tid == 0) { F->anc_min = 0xFFFFFFFFu; F->anc_max = 0u; }
    __syncthreads();

    auto write_sel = [&](int k, int src_i, uint32_t uc, uint32_t uv) __attribute__((always_inline)) {
        bG[k] = uv;
        bM[k] = uc;
        if (need_max_reduce) l_max = max(l_max, uc);
        if (anc_mode == 0 || anc_mode == 3) s_jb[k] = buf_jb[src_i];
    };

    if (sel_sorted) {
        int l_ecur = 0;
        #pragma unroll
        for (int r = 0; r < RMAX; r++) {
            if (r * NT >= cnt) break;
            const int i = r * NT + tid;
            if (i < cnt) {
                const uint2 cu = get_cu(r, i);
                if (cu.x < edge_lo || (((cu.x - edge_lo) >> sh) == 0u &&
                    ((((unsigned long long)cu.x << 32) | (unsigned long long)cu.y) <= cut))) {
                    l_ecur++;
                    const uint32_t b0 = (cu.x - hist0_lo) >> sh0;
                    const int k = v16_smem_atomic_add_s32(&sel_off[b0], 1);
                    if (k < K) write_sel(k, i, cu.x, cu.y);
                }
            }
        }
        const int we = __reduce_add_sync(V16_FULL, l_ecur);
        if (v16_elect_one() && we) v16_smem_red_add_s32(&F->ecur, we);
    } else {
        #pragma unroll
        for (int r = 0; r < RMAX; r++) {
            if (r * NT >= cnt) break;
            const int i = r * NT + tid;
            bool sel = false;
            uint2 cu{};
            if (i < cnt) {
                cu = get_cu(r, i);
                if (all || cu.x < edge_lo) sel = true;
                else if (((cu.x - edge_lo) >> sh) == 0u) {
                    sel = ((((unsigned long long)cu.x << 32) | (unsigned long long)cu.y) <= cut);
                }
            }
            const unsigned bb = __ballot_sync(V16_FULL, sel);
            if (bb) {
                int bw = 0;
                if (v16_elect_one()) bw = v16_smem_atomic_add_s32(&F->ecur, __popc(bb));
                bw = __shfl_sync(V16_FULL, bw, 0);
                if (sel) {
                    const int k = bw + __popc(bb & lt);
                    if (k < K) write_sel(k, i, cu.x, cu.y);
                }
            }
        }
    }
    if (need_max_reduce) {
        const uint32_t r_max = __reduce_max_sync(V16_FULL, l_max);
        if (v16_elect_one()) v16_smem_red_max_u32(&F->umax_sel, r_max);
    }
    __syncthreads();

    const int n_out = all ? cnt : K;
    if (F->ecur != n_out) {
        if (tid == 0) F->tile_ok = 0;
        __syncthreads();
        return;
    }

    // Final 100%-coalesced global emit pass (eliminates scattered 4B global writes!)
    if (anc_mode == 0) {
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t bt_val = ((uint32_t)s_jb[k] << L::KS_C) | (bG[k] & L::MASK_SYM);
            __stcs(&bt_or_anc_nxt[k], bt_val);
        }
    } else if (anc_mode == 2 || anc_mode == 3) {
        uint32_t a_min = 0xFFFFFFFFu, a_max = 0u;
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t a = (anc_mode == 2) ? bG[k] : anc_cur[s_jb[k]];
            bt_or_anc_nxt[k] = a;
            a_min = min(a_min, a);
            a_max = max(a_max, a);
        }
        const uint32_t w_amin = __reduce_min_sync(V16_FULL, a_min);
        const uint32_t w_amax = __reduce_max_sync(V16_FULL, a_max);
        if (v16_elect_one() && w_amax >= w_amin) {
            v16_smem_red_min_u32(&F->anc_min, w_amin);
            v16_smem_red_max_u32(&F->anc_max, w_amax);
        }
        __syncthreads();
    }

    if (tid == 0) {
        F->Kcur = n_out;
        const float mmin = __uint_as_float(umin0), mmax = __uint_as_float(F->umax_sel);
        F->Mmin = mmin;
        F->Mspan = fmaxf(mmax - mmin, 0.0f);
        F->rho = F->next_rho;
        if (F->sel_upd_cal) F->cal = F->next_cal;
        if ((anc_mode == 2 || anc_mode == 3) && F->anc_min == F->anc_max) {
            F->o_state = F->anc_min;
            F->p1_done_early = 1;
        }
    }
    __syncthreads();
}

// --- Pass 1 best overlap pick (if anc didn't coalesce early) ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void pass1_pick_best_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int Kcur = F->Kcur, K = F->K;
    const uint32_t* const bG = L::bG();
    const uint32_t* const bM = L::bM();
    unsigned long long best = ~0ull;
    for (int k = tid; k < Kcur; k += NT) {
        best = min(best, ((unsigned long long)bM[k] << 32) | (unsigned long long)(bG[k] & L::MASK_G));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(V16_FULL, best, off));
    if (lane == 0) L::wbest()[wid] = best;
    if (tid == 0) F->besti = -1;
    __syncthreads();
    if (wid == 0) {
        best = (lane < L::NW) ? L::wbest()[lane] : ~0ull;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(V16_FULL, best, off));
        if (lane == 0) F->cut = best;
    }
    __syncthreads();
    const unsigned long long best_cut = F->cut;
    const uint32_t gbest = (uint32_t)best_cut;
    for (int k = tid; k < Kcur; k += NT) {
        if ((bG[k] & L::MASK_G) == gbest) F->besti = k;
    }
    __syncthreads();
    if (tid == 0) {
        if (best_cut >= 0x7F80000000000000ull || F->besti < 0) {
            F->tile_ok = 0;
        } else {
            // Last step of Pass 1 is t = nsteps - 1 (odd since nsteps % 4 == 0) -> wrote to bt_tile + K
            F->o_state = (F->bt_tile + K)[F->besti] & L::MASK_G;
        }
    }
    __syncthreads();
}

// --- Exact Fused Pass-2 Tail Closure + Backtrack + Double MSE ---

struct V16CloseKey {
    uint32_t c2, s2, c1, s1, c0, s0;
    int j;
};

__device__ __forceinline__ bool v16_close_better(const V16CloseKey& a, const V16CloseKey& b) {
    if (a.c2 != b.c2) return a.c2 < b.c2;
    if (a.s2 != b.s2) return a.s2 < b.s2;
    if (a.c1 != b.c1) return a.c1 < b.c1;
    if (a.s1 != b.s1) return a.s1 < b.s1;
    if (a.c0 != b.c0) return a.c0 < b.c0;
    return a.s0 < b.s0;
}

__device__ __forceinline__ V16CloseKey v16_warp_reduce_close(V16CloseKey best) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        V16CloseKey o;
        o.c2 = __shfl_xor_sync(V16_FULL, best.c2, off);
        o.s2 = __shfl_xor_sync(V16_FULL, best.s2, off);
        o.c1 = __shfl_xor_sync(V16_FULL, best.c1, off);
        o.s1 = __shfl_xor_sync(V16_FULL, best.s1, off);
        o.c0 = __shfl_xor_sync(V16_FULL, best.c0, off);
        o.s0 = __shfl_xor_sync(V16_FULL, best.s0, off);
        o.j  = __shfl_xor_sync(V16_FULL, best.j,  off);
        if (v16_close_better(o, best)) best = o;
    }
    return best;
}

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void close_and_write_v16(const Fitq2V16Cfg& cfg, const V16FastIO& io) {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nsteps = F->nsteps;
    const int K = F->K;
    const int Kcur = F->Kcur;
    const int roll0 = F->roll0;
    const uint32_t ge = F->o_state & L::MASK_G;
    const uint32_t* const bG = L::bG();
    const uint32_t* const bM = L::bM();

    // Number of forced 1-symbol tail steps:
    //   LIN  (kS_c=8,  LG=24): 3 forced steps (t = nsteps-3, nsteps-2, nsteps-1)
    //   TERN (kS_c=12, LG=20): 1 forced step  (t = nsteps-1; t=nsteps-2 ran as ns=16 beam step!)
    constexpr int N_TAIL = IS_TERN ? 1 : 3;
    const int t0 = nsteps - N_TAIL;

    // Build tab_tail[N_TAIL][16][4] in SMEM scratch (<= 768 B)
    float (*tab_tail)[16][4] = reinterpret_cast<float (*)[16][4]>(g_v16_smem + L::o_scratch);
    const int tot_tab = N_TAIL * 64;
    for (int idx = tid; idx < tot_tab; idx += NT) {
        const int st = idx >> 6;
        const int vc = idx & 63;
        const int v = vc >> 2;
        const int c = vc & 3;
        int tx = (t0 + st) + roll0;
        if (tx >= nsteps) tx -= nsteps;
        if (c <= cfg.max_c) {
            const float xv = __ldg(&F->x_tile[16 * tx + v]);
            const float qv = (float)(cfg.sc * c);
            const float d = xv - (qv - cfg.centre) * cfg.unit;
            tab_tail[st][v][c] = d * d;
        } else {
            tab_tail[st][v][c] = V16_INF;
        }
    }
    __syncthreads();

    V16CloseKey best{0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, -1};

    if constexpr (!IS_TERN) {
        const uint32_t sf0 = (ge >> 16) & 0xFFu;
        const uint32_t sf1 = (ge >> 8) & 0xFFu;
        const uint32_t sf2 = ge & 0xFFu;
        const uint32_t K0_0 = D_K0[(t0 + 0 + roll0) & 3];
        const uint32_t K0_1 = D_K0[(t0 + 1 + roll0) & 3];
        const uint32_t K0_2 = D_K0[(t0 + 2 + roll0) & 3];
        for (int j = tid; j < Kcur; j += NT) {
            const uint32_t gj = bG[j] & L::MASK_G;
            const float mj = __uint_as_float(bM[j]);

            const uint32_t s0 = (gj << 8) | sf0;
            const float c0 = __fadd_rn(mj, exact_step_e_v16<false>(s0 * K0_0, tab_tail[0]));
            const uint32_t s1 = ((s0 & 0xFFFFFFu) << 8) | sf1;
            const float c1 = __fadd_rn(c0, exact_step_e_v16<false>(s1 * K0_1, tab_tail[1]));
            const uint32_t s2 = ((s1 & 0xFFFFFFu) << 8) | sf2;
            const float c2 = __fadd_rn(c1, exact_step_e_v16<false>(s2 * K0_2, tab_tail[2]));

            if (c2 < V16_INF) {
                const V16CloseKey cand{
                    __float_as_uint(c2), s2,
                    __float_as_uint(c1), s1,
                    __float_as_uint(c0), s0, j
                };
                if (v16_close_better(cand, best)) best = cand;
            }
        }
    } else {
        const uint32_t sf0 = ge & 0xFFFu;
        const uint32_t K0_0 = D_K0[(t0 + roll0) & 3];
        for (int j = tid; j < Kcur; j += NT) {
            const uint32_t gj = bG[j] & L::MASK_G;
            const float mj = __uint_as_float(bM[j]);

            const uint32_t s0 = (gj << 12) | sf0;
            const float c0 = __fadd_rn(mj, exact_step_e_v16<true>(s0 * K0_0, tab_tail[0]));
            if (c0 < V16_INF) {
                const V16CloseKey cand{
                    __float_as_uint(c0), s0,
                    0u, 0u, 0u, 0u, j
                };
                if (v16_close_better(cand, best)) best = cand;
            }
        }
    }

    best = v16_warp_reduce_close(best);
    V16CloseKey* const wclose = reinterpret_cast<V16CloseKey*>(g_v16_smem + L::o_scratch + 1024);
    if (lane == 0) wclose[wid] = best;
    __syncthreads();
    if (wid == 0) {
        V16CloseKey wb{0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, -1};
        if (lane < L::NW) wb = wclose[lane];
        wb = v16_warp_reduce_close(wb);
        if (lane == 0) { F->besti = wb.j; F->ub = wb.c2; }
    }
    __syncthreads();

    uint32_t* const st_rev_s = reinterpret_cast<uint32_t*>(g_v16_smem + L::o_scratch);
    uint16_t* const syms     = reinterpret_cast<uint16_t*>(st_rev_s + 64); // 128 B in SMEM -> 0 B stack!
    float*    const step_e   = reinterpret_cast<float*>(st_rev_s + 96);

    if (tid == 0) {
        int j = F->besti;
        if (F->ub >= 0x7F800000u || j < 0) {
            F->tile_ok = 0;
        } else {
            if constexpr (!IS_TERN) {
                syms[t0 + 0] = (uint16_t)((ge >> 16) & 0xFFu);
                syms[t0 + 1] = (uint16_t)((ge >> 8) & 0xFFu);
                syms[t0 + 2] = (uint16_t)(ge & 0xFFu);
            } else {
                syms[t0 + 0] = (uint16_t)(ge & 0xFFFu);
            }
            const uint32_t* const bt = F->bt_tile;
            for (int t = t0 - 1; t >= 0; --t) {
                const uint32_t entry = bt[(size_t)t * (size_t)K + (size_t)j];
                syms[t] = (uint16_t)(entry & L::MASK_SYM);
                j = (int)(entry >> L::KS_C);
            }

            uint32_t g = ge;
            for (int t = 0; t < nsteps; ++t) {
                const uint32_t s = (g << L::KS_C) | (uint32_t)syms[t];
                st_rev_s[t] = s;
                g = s & L::MASK_G;
            }
        }
    }
    __syncthreads();
    if (!F->tile_ok) return;

    const int b = F->tile_b;
    if (io.n_starts == 1) {
        int64_t* const dst = io.states_out + (size_t)b * (size_t)nsteps;
        if (tid < nsteps) {
            int tx = tid + roll0;
            if (tx >= nsteps) tx -= nsteps;
            dst[tx] = (int64_t)(uint64_t)st_rev_s[tid];
        }
        if (tid == 0) io.status_out[b] = 0;
        __syncthreads();
    } else {
        const int task_idx = b * io.n_starts + F->start_idx;
        int64_t* const dst = io.cand_st + (size_t)task_idx * (size_t)nsteps;
        const int n_vals = nsteps * 16;
        for (int idx = tid; idx < n_vals; idx += NT) {
            const int t = idx >> 4;
            const int v = idx & 15;
            int tx = t + roll0;
            if (tx >= nsteps) tx -= nsteps;
            const int ph = tx & 3;
            const uint32_t stv = st_rev_s[t];
            if (v == 0) dst[tx] = (int64_t)(uint64_t)stv;
            const uint32_t A = stv * D_K0[ph];
            const uint32_t S = IS_TERN ? (A - ((A >> 1) & 0x55555555u)) : A;
            const int q = v >> 2;
            const int e = v & 3;
            const uint32_t cw = (S >> (2 * q)) & 0x03030303u;
            const int cv = (int)((cw >> (8 * e)) & 0xFFu);
            const float xv = __ldg(&F->x_tile[16 * tx + v]);
            const float qv = (float)(cfg.sc * cv);
            const float d = xv - (qv - cfg.centre) * cfg.unit;
            step_e[idx] = d * d;
        }
        __syncthreads();
        if (tid == 0) {
            // Exact double MSE in rolled t = 0..nsteps-1, v = 0..15 order (bit-identical to fitq2_viterbi.cu)
            double se = 0.0;
            for (int i = 0; i < n_vals; ++i) se += (double)step_e[i];
            io.cand_mse[task_idx] = (float)(se / (double)n_vals);
            io.cand_stat[task_idx] = 0;
        }
        __syncthreads();
    }
}

// --- Pass 1 final-step direct min (skips dedup + select_beam + pass1_pick_best!) ---

struct V16P1MinKey {
    uint32_t uc, g, full_s;
    int j;
};

__device__ __forceinline__ bool v16_p1min_better(const V16P1MinKey& a, const V16P1MinKey& b) {
    if (a.uc != b.uc) return a.uc < b.uc;
    if (a.g != b.g) return a.g < b.g;
    return a.full_s < b.full_s;
}

__device__ __forceinline__ V16P1MinKey v16_warp_reduce_p1min(V16P1MinKey best) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        V16P1MinKey o;
        o.uc     = __shfl_xor_sync(V16_FULL, best.uc,     off);
        o.g      = __shfl_xor_sync(V16_FULL, best.g,      off);
        o.full_s = __shfl_xor_sync(V16_FULL, best.full_s, off);
        o.j      = __shfl_xor_sync(V16_FULL, best.j,      off);
        if (v16_p1min_better(o, best)) best = o;
    }
    return best;
}

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void pass1_last_step_pick_v16(int step_t) {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const uint2* const buf_raw = F->buf_raw_ptr;
    V16P1MinKey best{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, -1};

    for (int p = 0; p < NP; p++) {
        const int c = F->p_cnt[p];
        const uint2* const src = buf_raw + (size_t)p * L::P_STRIDE_L;
        for (int i = tid; i < c; i += NT) {
            const uint2 cl = src[i];
            const V16P1MinKey cand{
                cl.x,
                L::tag_g_next(cl.y),
                L::tag_full_s(cl.y),
                (int)(cl.y >> L::KS_C)
            };
            if (v16_p1min_better(cand, best)) best = cand;
        }
    }
    best = v16_warp_reduce_p1min(best);
    V16P1MinKey* const wmin = reinterpret_cast<V16P1MinKey*>(L::ht_u());
    if (lane == 0) wmin[wid] = best;
    __syncthreads();
    if (wid == 0) {
        V16P1MinKey wb{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, -1};
        if (lane < L::NW) wb = wmin[lane];
        wb = v16_warp_reduce_p1min(wb);
        if (lane == 0) {
            if (wb.uc >= 0x7F800000u || wb.j < 0) {
                F->tile_ok = 0;
            } else {
                const uint32_t* const anc_cur = ((step_t - 1) & 1) ? (F->bt_tile + F->K) : F->bt_tile;
                F->o_state = anc_cur[wb.j] & L::MASK_G;
                F->p1_done_early = 1;
            }
        }
    }
    __syncthreads();
}

// --- Full Pass Driver (Pass 1 with anc early-exit, Pass 2 with bt write) ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void run_pass_v16(const Fitq2V16Cfg& cfg) {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x;
    const int mid_step = (F->nsteps / 2) - 1;

    const int pass_n_loop = F->pass_n_loop;
    const int K = F->K;
    const bool is_p2 = (F->pass_is2 != 0);

    if (tid == 0) {
        const uint32_t g0 = is_p2 ? (F->o_state & L::MASK_G) : 0u;
        L::bG()[0] = g0;
        L::bM()[0] = 0u;
        F->Kcur = 1;
        F->Mmin = 0.0f; F->Mspan = 0.0f; F->D = 16.0f;
        F->rho = 1.05f; F->cal = 1.0f; F->fail = 0;
        F->p1_done_early = 0;
    }
    __syncthreads();

    #pragma unroll 1
    for (int step_t = 0; step_t < pass_n_loop; ++step_t) {
        V16_PROF_INC(8, 1);
        {
            V16_PROF_T0();
            prepare_v16<KM, IS_TERN, NT>(cfg, step_t);
            V16_PROF_ADD(0);
        }

        while (true) {
            V16_PROF_INC(9, 1);
            if (F->bM_clobbered) {
                const int n_u4 = (F->Kcur + 3) >> 2;
                const uint4* const src4 = reinterpret_cast<const uint4*>(F->bM_bak_ptr);
                uint4* const dst4 = reinterpret_cast<uint4*>(L::bM());
                for (int i = tid; i < n_u4; i += NT) dst4[i] = src4[i];
                __syncthreads();
                if (tid == 0) F->bM_clobbered = 0;
                __syncthreads();
            }
            if (tid == 0) F->raw_truncated = 0;
            const bool need_pred = (!F->cur_all_fit && F->Kcur > 1);
            if (need_pred) {
                __syncthreads();
                V16_PROF_T0();
                predict_T_v16<KM, IS_TERN, NT>();
                V16_PROF_ADD(1);
            }
            if (F->fail) {
                __syncthreads();
                if (tid == 0) F->tile_ok = 0;
                __syncthreads();
                return;
            }

            if (F->Kcur > 1) {
                V16_PROF_T0();
                setup_attempt_screen_v16<KM, IS_TERN, NT>();
                V16_PROF_ADD(2);
            }

            {
                V16_PROF_T0();
                eval_hits_v16<KM, IS_TERN, NT>();
                V16_PROF_ADD(3);
            }

            if (F->p_ovf) {
                // Partition overflow -> tighten T or bail to exact fallback
                __syncthreads();
                if (tid == 0) {
                    if (F->cur_all_fit || F->attempt >= 15) {
                        F->tile_ok = 0;
                    } else {
                        F->T_hi = F->T;
                        F->cur_ptarget = F->cur_ptarget * 0.5f;
                        F->attempt++;
                    }
                }
                __syncthreads();
                if (!F->tile_ok) return;
                continue;
            }

            // If > MAX_CAND raw transitions passed cost < T (with !p_ovf), buf_raw contains
            // the exact top-4096 raw transitions of the entire step -> truncate in-place!
            if (F->Kcur > 1 && F->nraw > MAX_CAND) {
                V16_PROF_INC(10, 1);
                V16_PROF_T0();
                truncate_raw_4096_v16<KM, IS_TERN, NT>();
                V16_PROF_ADD(4);
                if (!F->tile_ok) return;
            }

            // Fast Pass-1 final step (t == nsteps - 1): only need global min (cost, g, s)!
            if (F->p1_last_step) {
                if (F->nraw > 0) {
                    pass1_last_step_pick_v16<KM, IS_TERN, NT>(step_t);
                    return;
                }
                if (F->cur_all_fit || F->T == V16_INF) {
                    if (tid == 0) F->tile_ok = 0;
                    __syncthreads();
                    return;
                }
                __syncthreads();
                if (tid == 0) {
                    if (F->attempt >= 15) {
                        F->tile_ok = 0;
                    } else {
                        F->T_lo = F->T;
                        F->cur_ptarget = F->cur_ptarget * 4.0f;
                        F->attempt++;
                    }
                }
                __syncthreads();
                if (!F->tile_ok) return;
                continue;
            }

            if (F->Kcur > 1 && F->nraw > 0) {
                V16_PROF_T0();
                if (!F->p_large) {
                    dedup_smem_v16<KM, IS_TERN, NT>();
                } else {
                    dedup_large_v16<KM, IS_TERN, NT>();
                    if (!F->tile_ok) return;
                }
                V16_PROF_ADD(5);
            }

            const int raw_cnt = F->nraw;
            const int nu = F->cnt;
            const bool all_fit_now = (F->cur_all_fit != 0);
            const bool t_inf = (F->T == V16_INF);
            const bool was_trunc = (F->raw_truncated != 0);
            if (nu > BUF_UNIQ) {
                __syncthreads();
                if (tid == 0) {
                    if (all_fit_now || F->attempt >= 15) {
                        F->tile_ok = 0;
                    } else {
                        const float raw = (float)raw_cnt, pt = F->cur_ptarget, want = (float)K * F->cur_tmul;
                        const float cal = fminf(fmaxf(raw / pt, 0.0625f), 16.0f);
                        const float rho = fminf(fmaxf(raw / (float)nu, 1.0f), 64.0f);
                        F->step_cal = cal; F->step_rho = rho; F->T_hi = F->T;
                        F->cur_ptarget = fminf(want * rho / cal, pt * 0.85f);
                        F->attempt++;
                    }
                }
                __syncthreads();
                if (!F->tile_ok) return;
                continue;
            }

            if (nu >= K || all_fit_now || t_inf || was_trunc) {
                __syncthreads();
                if (nu <= 0) { if (tid == 0) F->tile_ok = 0; __syncthreads(); return; }
                if (tid == 0) {
                    float rho = F->step_rho, cal = F->step_cal;
                    const float raw_eff = (float)(was_trunc ? F->raw_before_trunc : raw_cnt);
                    const float raw = (float)raw_cnt, pt = F->cur_ptarget;
                    const float new_rho = fminf(fmaxf(raw / (float)nu, 1.0f), 8.0f);
                    const float new_cal = fminf(fmaxf(raw_eff / pt, 0.0625f), 16.0f);
                    F->next_rho = (F->attempt == 0) ? (0.5f * rho + 0.5f * new_rho) : new_rho;
                    F->next_cal = (F->attempt == 0) ? (0.5f * cal + 0.5f * new_cal) : new_cal;
                    F->sel_upd_cal = (!all_fit_now && !t_inf) ? 1 : 0;
                    uint32_t* const bt = F->bt_tile;
                    if (is_p2) {
                        F->sel_anc_mode = 0;
                        F->sel_dst_ptr = bt + (size_t)step_t * (size_t)K;
                        F->sel_src_anc = nullptr;
                    } else if (step_t < mid_step) {
                        F->sel_anc_mode = 1;
                        F->sel_dst_ptr = nullptr;
                        F->sel_src_anc = nullptr;
                    } else if (step_t == mid_step) {
                        F->sel_anc_mode = 2;
                        F->sel_dst_ptr = (step_t & 1) ? (bt + K) : bt;
                        F->sel_src_anc = nullptr;
                    } else {
                        F->sel_anc_mode = 3;
                        F->sel_src_anc = ((step_t - 1) & 1) ? (bt + K) : bt;
                        F->sel_dst_ptr = (step_t & 1) ? (bt + K) : bt;
                    }
                }
                __syncthreads();
                break;
            }

            // nu < K -> widen T and retry
            __syncthreads();
            if (tid == 0) {
                if (F->attempt >= 15) {
                    F->tile_ok = 0;
                } else {
                    float rho = F->step_rho, cal = F->step_cal;
                    const float pt = F->cur_ptarget, want = (float)K * F->cur_tmul;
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

        {
            V16_PROF_T0();
            select_beam_v16<KM, IS_TERN, NT>();
            V16_PROF_ADD(6);
        }
        if (!F->tile_ok) return;
        if (!is_p2 && F->p1_done_early) {
            V16_PROF_INC(12, 1);
            return;
        }
        __syncthreads();
    }
    if (!is_p2) V16_PROF_INC(13, 1);
}

// --- Persistent Fused V16 Kernel ---

template <int KM, bool IS_TERN, int NT, int MIN_BLKS>
__global__ void __launch_bounds__(NT, MIN_BLKS) fitq2_v16_fused_kernel(
    const V16_GRID_CONST Fitq2V16Cfg cfg,
    const V16_GRID_CONST V16FastIO io
) {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x;

    if (tid == 0) {
        F->K = io.K;
        F->nsteps = io.nsteps;
        F->cur_tmul = (io.K >= 1024) ? (IS_TERN ? 1.38f : 1.32f) : ((io.K >= 256) ? 1.50f : 1.80f);
        uint32_t* p = io.pool + (size_t)blockIdx.x * (size_t)io.pool_words_per_blk;
        const int bt_rows = (io.nsteps > 2) ? io.nsteps : 2;
        F->bt_tile = p; p += (size_t)bt_rows * (size_t)io.K;
        // Ensure 8-byte alignment for uint2 / uint64_t regions
        if ((reinterpret_cast<uintptr_t>(p) & 7u) != 0u) p++;
        F->buf_raw_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * L::BUF_RAW_L);
        F->buf_uniq_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * BUF_UNIQ);
        F->buf_uniq_jb_ptr = reinterpret_cast<uint16_t*>(p); p += (size_t)(BUF_UNIQ / 2);
        F->ro_sym_ptr = reinterpret_cast<uint16_t*>(p); p += (size_t)(IS_TERN ? 2048 : 0);
        if ((reinterpret_cast<uintptr_t>(p) & 7u) != 0u) p++;
        F->tie_tmp_ptr = reinterpret_cast<unsigned long long*>(p); p += (size_t)(2 * L::HT_N_L);
        F->tie_out_ptr = p; p += (size_t)L::HT_N_L;
        while ((reinterpret_cast<uintptr_t>(p) & 15u) != 0u) p++;
        F->bM_bak_ptr = p;
    }
    __syncthreads();

    const int n_total_tasks = io.B * io.n_starts;
    const int n_vals = io.nsteps * 16;

    #pragma unroll 1
    for (int iter = 0;; iter++) {
        if (tid == 0) {
            int tk;
            if (io.persistent) tk = atomicAdd(io.task_ctr, 1);
            else tk = (iter == 0) ? (int)blockIdx.x : n_total_tasks;
            F->tile_b = (tk < n_total_tasks) ? (tk / io.n_starts) : io.B;
            F->start_idx = (tk < n_total_tasks) ? (tk - F->tile_b * io.n_starts) : 0;
            F->roll0 = (tk < n_total_tasks) ? io.rolls[F->start_idx] : 0;
            F->tile_ok = 1;
            F->bad_nf = 0;
            F->bad_x = 0;
            F->x_tile = io.X + (size_t)F->tile_b * (size_t)n_vals;
        }
        __syncthreads();
        const int b = F->tile_b;
        if (b >= io.B) break;

        // In-kernel NaN / Inf & huge-X check
        const float* const xp = F->x_tile;
        for (int i = tid; i < n_vals; i += NT) {
            const float xv = __ldg(&xp[i]);
            if (!isfinite(xv)) v16_smem_red_or_u32(&F->bad_nf, 1u);
            else if (fabsf(xv) > X_LIMIT) v16_smem_red_or_u32(&F->bad_x, 1u);
        }
        __syncthreads();

        if (F->bad_nf) {
            if (io.n_starts == 1) {
                for (int t = tid; t < io.nsteps; t += NT) {
                    io.states_out[(size_t)b * (size_t)io.nsteps + (size_t)t] = 0;
                }
                if (tid == 0) io.status_out[b] = -999999;
            } else if (tid == 0) {
                const int tk = b * io.n_starts + F->start_idx;
                io.cand_stat[tk] = -999999;
                io.cand_mse[tk] = V16_INF;
            }
            __syncthreads();
            continue;
        }

        if (F->bad_x) {
            if (tid == 0) {
                const int tk = b * io.n_starts + F->start_idx;
                const int ri = atomicAdd(io.retry_cnt, 1);
                io.retry_tasks[ri] = tk;
            }
            __syncthreads();
            continue;
        }

        // Pass 1: rolled by (roll0 + nsteps/2) % nsteps, free start=0 / end
        if (tid == 0) {
            F->pass_is2 = 0;
            F->roll_cur = (F->roll0 + io.nsteps / 2) % io.nsteps;
            F->pass_n_loop = io.nsteps;
        }
        __syncthreads();
        run_pass_v16<KM, IS_TERN, NT>(cfg);
        if (F->tile_ok && !F->p1_done_early) {
            pass1_pick_best_v16<KM, IS_TERN, NT>();
        }

        // Pass 2: rolled by roll0, start = end = o_state
        if (F->tile_ok) {
            constexpr int N_TAIL = IS_TERN ? 1 : 3;
            if (tid == 0) {
                F->pass_is2 = 1;
                F->roll_cur = F->roll0;
                F->pass_n_loop = io.nsteps - N_TAIL;
            }
            __syncthreads();
            run_pass_v16<KM, IS_TERN, NT>(cfg);
        }
        if (F->tile_ok) {
            V16_PROF_T0();
            close_and_write_v16<KM, IS_TERN, NT>(cfg, io);
            V16_PROF_ADD(7);
        }

        if (!F->tile_ok) {
            if (tid == 0) {
                const int tk = b * io.n_starts + F->start_idx;
                const int ri = atomicAdd(io.retry_cnt, 1);
                io.retry_tasks[ri] = tk;
                V16_PROF_INC(15, 1);
            }
        }
        __syncthreads();
    }
}
