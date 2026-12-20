// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// FITQ 2.0-dev Family A (V=16) fused persistent CUDA beam Viterbi encoder:
//   - fq0p5  (MODE_V16_LIN  = 19, V=16, L=32, kS_c=8,  f_bits=0, K<=2048)
//   - fq0p75 (MODE_V16_TERN = 17, V=16, L=32, kS_c=12, f_bits=0, K<=512)
//
// 100% bit-identical to fitq2_viterbi.cu (exact FP32 __fadd_rn order, exact (cost, s) dedup
// tie-break, exact (cost, g) top-K tie-break, exact double MSE multi-start selection, exact
// NaN/Inf refusal status == -999999, and zero-host-sync on-stream exact fallback for any
// overflow / >4096-raw-tie / non-fast-path tile).
//
// Key algorithmic & architectural optimizations:
//   1. Exact zero-FN pre-evaluation pruning from low kS_c bits of A = s * K0[ph]:
//        * fq0p5  (kS_c=8):  bits 0..7  determine 4 full weights (v=0,4,8,12) independently of g.
//        * fq0p75 (kS_c=12): bits 0..11 determine 6 full weights (v=0,4,8,12,1,5) independently of g
//                            (S = A - ((A>>1)&0x55555555) has zero borrow across 2-bit lanes).
//   2. Zero-multiply inner loop: A = (g << kS_c) * K0[ph] + sym * K0[ph] (1 IADD).
//   3. Window-scaled uint8_t byte-group screen (B1_q/B2_q/B3_q, 768 B SMEM, <=2-way bank conflicts,
//      exact 100% sound lower bound within ~0.4% of active threshold window W, zero S subtraction).
//   4. 4-way 32-bin byte-group histogram convolution predict_T (exact intra-byte weight coupling).
//   5. <=32 KiB SMEM persistent CTA + pure-SMEM 16-partition atomic dedup + 512-bin bucket-sorted
//      select_beam + Pass-1 anc[K] forward-prop with anc_min==anc_max early exit + fused Pass-2
//      tail closure + parallel (tile, start) work distribution for multi-start.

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
#include <utility>

#if defined(__HIP_PLATFORM_AMD__) && \
    ((defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || defined(__GFX9__) || \
     defined(__GFX8__) || defined(__GFX7__))
#error "FITQ ROCm/HIP encoders require Wave32 (RDNA gfx10xx/gfx11xx/gfx12xx); CDNA Wave64 (warpSize == 64) is not supported."
#endif

namespace {

#define V16_INF __int_as_float(0x7F800000)
#ifdef __HIP_PLATFORM_AMD__
#define WARP_MASK 0xFFFFFFFFull
#define V16_FULL 0xFFFFFFFFull
#define V16_GRID_CONST
#define V16_SYNCWARP() asm volatile("" ::: "memory")
#else
#define WARP_MASK 0xFFFFFFFFu
#define V16_FULL 0xFFFFFFFFu
#define V16_GRID_CONST __grid_constant__
#define V16_SYNCWARP() __syncwarp(V16_FULL)
#endif

constexpr int NT_FB = 256;             // Fallback kernel block size
constexpr int MAX_K = 2048;
constexpr int MAX_CAND = 4096;
constexpr int MAX_NSTEPS = 64;
constexpr int NBIN_SEL = 512;
constexpr int NP = 16;
constexpr int BUF_UNIQ = 4096;
constexpr int HT_N_MAX = 2048;         // Max hash table size across modes (LIN=2048, TERN=1024)
constexpr int Q_PER_WARP = 96;
constexpr float X_LIMIT = 1e15f;

// Frozen FITQ shared hash constants (K_FITQ10) and their exact mod-2^32 modular inverses.
__device__ __constant__ uint32_t D_K0[4]     = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ __constant__ uint32_t D_K0_INV[4] = {0x9CC0B75Bu, 0x7CE1C733u, 0x41651DA5u, 0x69A08B8Bu};

#ifdef V16_PROF_PHASES
// [0]=prepare, [1]=predict_T, [2]=setup_screen, [3]=eval_hits, [4]=truncate,
// [5]=dedup, [6]=select_beam, [7]=close, [8]=n_steps, [9]=n_attempts,
// [10]=n_trunc, [11]=sum_k_lim, [12]=p1_early_cnt, [13]=p1_full_cnt, [14]=n_eval_calls
__device__ unsigned long long g_v16_prof[16];
#define V16_PROF_T0() unsigned long long _pt0 = (threadIdx.x == 0) ? clock64() : 0ull
#define V16_PROF_ADD(idx) do { if (threadIdx.x == 0) atomicAdd(&g_v16_prof[(idx)], clock64() - _pt0); } while (0)
#define V16_PROF_INC(idx, v) do { if (threadIdx.x == 0) atomicAdd(&g_v16_prof[(idx)], (unsigned long long)(v)); } while (0)
#else
#define V16_PROF_T0() do {} while (0)
#define V16_PROF_ADD(idx) do {} while (0)
#define V16_PROF_INC(idx, v) do {} while (0)
#endif

enum CoarseMode : int {
    MODE_V16_TERN = 17,  // V=16, 0..2, centre=1.0
    MODE_V16_LIN  = 19,  // V=16, 0..3, centre=1.5
};

struct Fitq2V16Cfg {
    int mode;
    int V;         // 16
    int L;         // 32 (or <= 32 on fallback)
    int kS_c;      // 8 (fq0p5) or 12 (fq0p75)
    int f_bits;    // 0 (or 0..4 on fallback)
    int sc;
    int delta;
    int max_c;
    float centre;
    float unit;
};

// --- PTX / warp helpers (sm_80+ CUDA & Wave32 ROCm/HIP) ---

extern __shared__ __align__(16) unsigned char g_v16_smem[];

#ifdef __HIP_PLATFORM_AMD__
__device__ __forceinline__ int v16_hip_reduce_add_sync(unsigned long long mask, int val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(mask, val, off);
    return val;
}
__device__ __forceinline__ uint32_t v16_hip_reduce_min_sync(unsigned long long mask, uint32_t val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(mask, val, off);
        if (o < val) val = o;
    }
    return val;
}
__device__ __forceinline__ uint32_t v16_hip_reduce_max_sync(unsigned long long mask, uint32_t val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(mask, val, off);
        if (o > val) val = o;
    }
    return val;
}
#define __reduce_add_sync(m, v) v16_hip_reduce_add_sync((m), (v))
#define __reduce_min_sync(m, v) v16_hip_reduce_min_sync((m), (v))
#define __reduce_max_sync(m, v) v16_hip_reduce_max_sync((m), (v))
#endif

__device__ __forceinline__ uint32_t v16_lanemask_lt() {
#ifdef __HIP_PLATFORM_AMD__
    return (1u << (threadIdx.x & 31u)) - 1u;
#else
    uint32_t r;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(r));
    return r;
#endif
}

__device__ __forceinline__ uint32_t v16_smem_off(const void* p) {
#ifdef __HIP_PLATFORM_AMD__
    return static_cast<uint32_t>(reinterpret_cast<const unsigned char*>(p) - g_v16_smem);
#else
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#endif
}

__device__ __forceinline__ void v16_st_smem_u32(uint32_t off, uint32_t val) {
#ifdef __HIP_PLATFORM_AMD__
    *reinterpret_cast<uint32_t*>(g_v16_smem + off) = val;
#else
    asm volatile("st.shared.u32 [%0], %1;" : : "r"(off), "r"(val) : "memory");
#endif
}

__device__ __forceinline__ uint32_t v16_bfind_u32(uint32_t x) {
#ifdef __HIP_PLATFORM_AMD__
    return (x == 0u) ? 0xFFFFFFFFu : (uint32_t)(31 - __clz(x));
#else
    uint32_t r;
    asm("bfind.u32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
#endif
}

__device__ __forceinline__ bool v16_elect_one() {
    return (threadIdx.x & 31) == 0;
}

__device__ __forceinline__ uint32_t v16_smem_ld_relaxed_u32(const uint32_t* p) {
#ifdef __HIP_PLATFORM_AMD__
    return *reinterpret_cast<const volatile uint32_t*>(p);
#else
    const uint32_t off = v16_smem_off(p);
    uint32_t r;
    asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(off));
    return r;
#endif
}

__device__ __forceinline__ void v16_smem_red_add_s32(int* p, int v) {
#ifdef __HIP_PLATFORM_AMD__
    (void)atomicAdd(p, v);
#else
    const uint32_t off = v16_smem_off(p);
    asm volatile("red.shared.add.s32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ int v16_smem_atomic_add_s32(int* p, int v) {
#ifdef __HIP_PLATFORM_AMD__
    return atomicAdd(p, v);
#else
    const uint32_t off = v16_smem_off(p);
    int old;
    asm volatile("atom.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(off), "r"(v) : "memory");
    return old;
#endif
}

__device__ __forceinline__ uint32_t v16_smem_atomic_cas_u32(uint32_t* p, uint32_t cmp, uint32_t val) {
#ifdef __HIP_PLATFORM_AMD__
    return atomicCAS(p, cmp, val);
#else
    const uint32_t off = v16_smem_off(p);
    uint32_t old;
    asm volatile("atom.shared.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(old) : "r"(off), "r"(cmp), "r"(val) : "memory");
    return old;
#endif
}

__device__ __forceinline__ void v16_smem_red_min_u32(uint32_t* p, uint32_t v) {
#ifdef __HIP_PLATFORM_AMD__
    (void)atomicMin(p, v);
#else
    const uint32_t off = v16_smem_off(p);
    asm volatile("red.shared.min.u32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void v16_smem_red_max_u32(uint32_t* p, uint32_t v) {
#ifdef __HIP_PLATFORM_AMD__
    (void)atomicMax(p, v);
#else
    const uint32_t off = v16_smem_off(p);
    asm volatile("red.shared.max.u32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void v16_smem_red_or_u32(uint32_t* p, uint32_t v) {
#ifdef __HIP_PLATFORM_AMD__
    (void)atomicOr(p, v);
#else
    const uint32_t off = v16_smem_off(p);
    asm volatile("red.shared.or.b32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ int v16_hist_shift_512(uint32_t span) {
    const int b = 32 - __clz(span);
    return (b > 9) ? (b - 9) : 0;
}

template <typename T>
__device__ __forceinline__ void v16_warp_bitonic_step(T& val, int lane, int j2, bool ascending) {
    const T other = __shfl_xor_sync(V16_FULL, val, j2);
    const bool take_min = (((lane & j2) == 0) == ascending);
    val = take_min ? min(val, other) : max(val, other);
}

template <typename T>
__device__ __forceinline__ void v16_warp_bitonic_sort32(T& val, int lane) {
    #pragma unroll
    for (int k2 = 2; k2 <= 32; k2 <<= 1) {
        const bool asc = (k2 == 32) ? true : ((lane & k2) == 0);
        #pragma unroll
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            v16_warp_bitonic_step(val, lane, j2, asc);
        }
    }
}

template <typename T>
__device__ __forceinline__ void v16_warp_bitonic_sort64(T& ka, T& kb, int lane) {
    #pragma unroll
    for (int k2 = 2; k2 <= 16; k2 <<= 1) {
        const bool asc = ((lane & k2) == 0);
        #pragma unroll
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            v16_warp_bitonic_step(ka, lane, j2, asc);
            v16_warp_bitonic_step(kb, lane, j2, asc);
        }
    }
    #pragma unroll
    for (int j2 = 16; j2 > 0; j2 >>= 1) {
        v16_warp_bitonic_step(ka, lane, j2, true);
        v16_warp_bitonic_step(kb, lane, j2, false);
    }
    const T lo = min(ka, kb);
    const T hi = max(ka, kb);
    ka = lo;
    kb = hi;
    #pragma unroll
    for (int j2 = 16; j2 > 0; j2 >>= 1) {
        v16_warp_bitonic_step(ka, lane, j2, true);
        v16_warp_bitonic_step(kb, lane, j2, true);
    }
}

// Exact V=16 step error matching fitq2_viterbi.cu bit-for-bit:
//   step_e = (((...((e0 + e1) + e2) + ...) + e15)) via __fadd_rn
template <bool IS_TERN>
__device__ __forceinline__ float exact_step_e_v16(uint32_t A, const float (&tab_err)[16][4]) {
    const uint32_t S = IS_TERN ? (A - ((A >> 1) & 0x55555555u)) : A;
    float e = tab_err[0][S & 3u];
    e = __fadd_rn(e, tab_err[1][(S >> 8) & 3u]);
    e = __fadd_rn(e, tab_err[2][(S >> 16) & 3u]);
    e = __fadd_rn(e, tab_err[3][(S >> 24) & 3u]);
    e = __fadd_rn(e, tab_err[4][(S >> 2) & 3u]);
    e = __fadd_rn(e, tab_err[5][(S >> 10) & 3u]);
    e = __fadd_rn(e, tab_err[6][(S >> 18) & 3u]);
    e = __fadd_rn(e, tab_err[7][(S >> 26) & 3u]);
    e = __fadd_rn(e, tab_err[8][(S >> 4) & 3u]);
    e = __fadd_rn(e, tab_err[9][(S >> 12) & 3u]);
    e = __fadd_rn(e, tab_err[10][(S >> 20) & 3u]);
    e = __fadd_rn(e, tab_err[11][(S >> 28) & 3u]);
    e = __fadd_rn(e, tab_err[12][(S >> 6) & 3u]);
    e = __fadd_rn(e, tab_err[13][(S >> 14) & 3u]);
    e = __fadd_rn(e, tab_err[14][(S >> 22) & 3u]);
    e = __fadd_rn(e, tab_err[15][(S >> 30) & 3u]);
    return e;
}

template <bool IS_TERN>
__device__ __forceinline__ int map_2b(uint32_t a) {
    return IS_TERN ? (int)(a - (a >> 1)) : (int)a;
}

// --- Persistent kernel IO & SMEM Layout ---

struct V16FastIO {
    const float* X;          // [B, nsteps, 16]
    uint32_t* pool;          // per-CTA workspace pool
    int64_t* states_out;     // [B, nsteps] (used directly when n_starts == 1)
    int* status_out;         // [B] (used directly when n_starts == 1)
    int64_t* cand_st;        // [B * n_starts, nsteps] (used when n_starts > 1)
    float* cand_mse;         // [B * n_starts] (used when n_starts > 1)
    int* cand_stat;          // [B * n_starts] (used when n_starts > 1)
    int* task_ctr;           // [1]
    int* retry_cnt;          // [1]
    int* retry_tasks;        // [B * n_starts]
    int rolls[4];
    int B;
    int nsteps;
    int K;
    int n_starts;
    int persistent;
    int64_t pool_words_per_blk;
};

struct alignas(16) FixedV16 {
    // Per-CTA pointers (64 B)
    const float* x_tile;
    uint32_t* bt_tile;
    uint2* buf_raw_ptr;
    uint2* buf_uniq_ptr;
    unsigned long long* tie_tmp_ptr;
    uint32_t* tie_out_ptr;
    uint32_t* sel_dst_ptr;
    const uint32_t* sel_src_anc;

    // Exact per-weight squared error table (256 B)
    float tab_err[16][4];

    // Byte-group minima & step scalars (unified 6w decomposition for both LIN & TERN!)
    float B_min[5];      // [B0, B1lo, B1hi, B2, B3]
    float emin_all_rd;
    float emin_rest_rd;

    // Quantized uint8_t screen parameters
    float q8_scale;
    float T_safe;
    int use_q8;
    int raw_truncated;
    int raw_before_trunc;
    int p1_last_step;
    int n_surv;          // number of surviving symbols (<= 256 LIN / <= 4096 TERN)
    int n_sym_step;      // total active symbols this step (256, 4096, or 16)
    int c_bits;
    uint32_t forced_low;

    // Beam & predictor scalars
    unsigned long long cut;
    float Mmin, Mspan, T, D, base, T_lo, T_hi;
    float rho, cal, next_rho, next_cal, step_rho, step_cal;
    float cur_tmul, cur_ptarget;
    uint32_t cur_K0p, cur_K0p_sh;
    int attempt, Kcur, cnt, next, nraw;
    int eb, prev_acc, ecur, nraw_le, flag, m_eb;
    int besti, fail, cur_ph, cur_all_fit;
    int K, nsteps, tile_b, start_idx, roll0, roll_cur;
    int pass_is2, pass_n_loop, step_t, pred_start_try;
    int tile_ok, p_ovf, p_large, sel_cnt, sel_anc_mode, sel_upd_cal;
    uint32_t has_tie, bad_nf, bad_x;
    int p1_done_early;
    uint32_t o_state, umin, umax, umax_sel, ub, anc_min, anc_max;
    int p_cnt[NP];
    uint16_t p_pref[NP + 2];
    int bkt_off[34];         // TERN: 32-bucket counting sort offsets (q_pre >> 3)
};

extern __shared__ __align__(16) unsigned char g_v16_smem[];

template <int KM, bool IS_TERN, int NT = 256>
struct LayV16 {
    static_assert(NT == 256 || NT == 512, "LayV16 requires NT=256 or NT=512");
    static constexpr int NW = NT / 32;
    static constexpr int KS_C = IS_TERN ? 12 : 8;
    static constexpr int LG = 32 - KS_C;
    static constexpr uint32_t MASK_G = (1u << LG) - 1u;
    static constexpr uint32_t MASK_G_PREV = (1u << (LG - KS_C)) - 1u; // 0xFFFF for LIN, 0xFF for TERN
    static constexpr uint32_t MASK_SYM = (1u << KS_C) - 1u;
    static constexpr int P_CAP_L = IS_TERN ? 1024 : 512;
    static constexpr int P_SHIFT = IS_TERN ? 10 : 9;
    static constexpr int BUF_RAW_L = NP * P_CAP_L;                    // 8192 (LIN, 64KB L2-fit) / 16384 (TERN)
    static constexpr int HT_N_L = 1024;                               // 16-part SMEM HT (LF<=0.50, 4 CTAs/SM!)
    static constexpr int M_MAX_L = 512;                               // 512 (2/thr at NT=256, 1/thr at NT=512)
    static constexpr int RMAX_SEL = (BUF_UNIQ + NT - 1) / NT;         // 16 (NT=256) or 8 (NT=512)
    static constexpr int MAX_SYM_SMEM = IS_TERN ? 4096 : 256;

    static constexpr int up(int o) { return (o + 15) & ~15; }
    static constexpr int o_bGM      = up((int)sizeof(FixedV16));
    static constexpr int o_scratch  = up(o_bGM + KM * 8);

    // Persistent step tables (kept intact across retries in Overlay A+D):
    //   LIN  (4w): B0[256], B1[256], B2[256], B3[256], Bq1[128], Bq2[128], Bq3[128], ro_sc[260], q_pre[260]
    //   TERN (6w): B0[256], B2[256], B3[256], B1lo[16], B1hi[16], Bq1[16], Bq2[128], Bq3[128], ro_sc[4100], q_pre[4100]
    static constexpr int o_B0_err   = o_scratch;                                    // B0[256] (1024 B)
    static constexpr int o_B2_err   = o_B0_err + 256 * 4;                           // B2[256] (1024 B)
    static constexpr int o_B3_err   = o_B2_err + 256 * 4;                           // B3[256] (1024 B)
    static constexpr int o_B1_err   = o_B3_err + 256 * 4;                           // LIN: B1[256] (1024 B); TERN: B1lo[16]+B1hi[16] (128 B)
    static constexpr int o_Bq1      = up(o_B1_err + (IS_TERN ? 32 * 4 : 256 * 4));  // LIN: 128 B (0-conflict); TERN: 16 B exact B1hi
    static constexpr int o_Bq2      = up(o_Bq1 + (IS_TERN ? 16 : 128));             // 128 B (0-conflict!)
    static constexpr int o_Bq3      = up(o_Bq2 + 128);                              // 128 B (0-conflict!)
    static constexpr int o_ro_sc    = up(o_Bq3 + 128);                              // (MAX_SYM_SMEM+4)*4 B
    static constexpr int o_q_pre    = up(o_ro_sc + (MAX_SYM_SMEM + 4) * 4);         // (MAX_SYM_SMEM+4) B
    static constexpr int o_trans    = up(o_q_pre + (MAX_SYM_SMEM + 4));

    // Transient region:
    //   - During prepare/predict_T: pred_H[80] (320 B) + conv_buf[32] (128 B) overlay Bq1..q_pre (built per-attempt)
    //   - During eval: qlow[NW*96*4 = 3072 B] sits after q_pre
    //   - During dedup: ht_u[HT_N_L*4] + ht_uc[HT_N_L*4] = 8192 B overlay Bq1..q_pre (rebuilt on every retry by setup_attempt_screen_v16!)
    //   Total SMEM: LIN ~29.6 KiB (3 CTAs/SM on 99 KiB, 4 on 164 KiB) / TERN ~31.8 KiB (3 CTAs/SM on 99 KiB, +50% occupancy vs 2!)
    static constexpr int o_pred_H   = o_Bq1;
    static constexpr int o_conv     = o_pred_H + 80 * 4;
    static constexpr int o_qlow     = o_trans;
    static constexpr int end_eval   = up(o_qlow + NW * Q_PER_WARP * 4);
    static constexpr int o_ht_u     = o_Bq1;
    static constexpr int o_ht_uc    = o_ht_u + HT_N_L * 4;
    static constexpr int end_ht     = up(o_ht_uc + HT_N_L * 4);
    static constexpr int sz_ad      = ((end_eval > end_ht) ? end_eval : end_ht) - o_scratch;

    // Overlay B (select_beam, reuses from o_scratch):
    static constexpr int o_new_bG   = o_scratch;                      // KM * 4
    static constexpr int o_sel_jb   = o_new_bG + KM * 4;              // KM * 2
    static constexpr int o_sel_off  = o_sel_jb + KM * 2;              // 512 * 4 = 2048 B
    static constexpr int o_hist     = o_scratch;                      // 512 * 4 = 2048 B (before scatter)
    static constexpr int o_edge     = o_hist + NBIN_SEL * 4;          // 64 * 8 = 512 B
    static constexpr int o_wsum     = o_edge + 64 * 8;                // 64 B
    static constexpr int sz_b       = up(o_sel_off + NBIN_SEL * 4) - o_scratch;

    static constexpr int sz_ovl     = (sz_ad > sz_b) ? sz_ad : sz_b;
    static constexpr int total      = up(o_scratch + sz_ovl);

    static_assert(total <= 40704, "LayV16 exceeds 40 KiB SMEM budget (4 CTAs/SM in 164 KiB SMEM)");

    static __device__ __forceinline__ FixedV16* F() { return reinterpret_cast<FixedV16*>(g_v16_smem); }
    static __device__ __forceinline__ uint2* bGM() { return reinterpret_cast<uint2*>(g_v16_smem + o_bGM); }
    static __device__ __forceinline__ float* B1_or_B0() { return reinterpret_cast<float*>(g_v16_smem + o_B0_err); }
    static __device__ __forceinline__ float* B2_err() { return reinterpret_cast<float*>(g_v16_smem + o_B2_err); }
    static __device__ __forceinline__ float* B3_err() { return reinterpret_cast<float*>(g_v16_smem + o_B3_err); }
    static __device__ __forceinline__ float* B1_full() { return reinterpret_cast<float*>(g_v16_smem + o_B1_err); }
    static __device__ __forceinline__ float* B1lo_err() { return reinterpret_cast<float*>(g_v16_smem + o_B1_err); }
    static __device__ __forceinline__ float* B1hi_err() { return reinterpret_cast<float*>(g_v16_smem + o_B1_err + 16 * 4); }
    static __device__ __forceinline__ uint32_t* ro_sc() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_ro_sc); }
    static __device__ __forceinline__ uint8_t* Bq1() { return reinterpret_cast<uint8_t*>(g_v16_smem + o_Bq1); }
    static __device__ __forceinline__ uint8_t* Bq2() { return reinterpret_cast<uint8_t*>(g_v16_smem + o_Bq2); }
    static __device__ __forceinline__ uint8_t* Bq3() { return reinterpret_cast<uint8_t*>(g_v16_smem + o_Bq3); }
    static __device__ __forceinline__ uint8_t* q_pre() { return reinterpret_cast<uint8_t*>(g_v16_smem + o_q_pre); }
    static __device__ __forceinline__ uint32_t* qlow_base() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_qlow); }
    static __device__ __forceinline__ int* pred_H() { return reinterpret_cast<int*>(g_v16_smem + o_pred_H); }
    static __device__ __forceinline__ float* conv_buf() { return reinterpret_cast<float*>(g_v16_smem + o_conv); }
    static __device__ __forceinline__ uint32_t* ht_u() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_ht_u); }
    static __device__ __forceinline__ uint32_t* ht_uc() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_ht_uc); }
    static __device__ __forceinline__ uint32_t* new_bG() { return reinterpret_cast<uint32_t*>(g_v16_smem + o_new_bG); }
    static __device__ __forceinline__ uint16_t* sel_jb() { return reinterpret_cast<uint16_t*>(g_v16_smem + o_sel_jb); }
    static __device__ __forceinline__ int* sel_off() { return reinterpret_cast<int*>(g_v16_smem + o_sel_off); }
    static __device__ __forceinline__ int* hist() { return reinterpret_cast<int*>(g_v16_smem + o_hist); }
    static __device__ __forceinline__ unsigned long long* edge_buf() { return reinterpret_cast<unsigned long long*>(g_v16_smem + o_edge); }
    static __device__ __forceinline__ int* wsum() { return reinterpret_cast<int*>(g_v16_smem + o_wsum); }
    static __device__ __forceinline__ unsigned long long* wbest() { return reinterpret_cast<unsigned long long*>(g_v16_smem + o_scratch); }

    static __device__ __forceinline__ uint32_t tag_g_next(uint32_t tag) {
        const uint32_t j = tag >> KS_C;
        const uint32_t sym = tag & MASK_SYM;
        const uint32_t gx = reinterpret_cast<const uint32_t*>(bGM())[2u * j];
        return ((gx & MASK_G_PREV) << KS_C) | sym;
    }

    static __device__ __forceinline__ uint32_t tag_full_s(uint32_t tag) {
        const uint32_t j = tag >> KS_C;
        const uint32_t sym = tag & MASK_SYM;
        const uint32_t gx = reinterpret_cast<const uint32_t*>(bGM())[2u * j];
        return (gx << KS_C) | sym;
    }
};

static_assert(LayV16<2048, false, 256>::total <= 49152, "fq0p5 NT=256 must fit <= 48 KiB SMEM");
static_assert(LayV16<2048, false, 512>::total <= 49152, "fq0p5 NT=512 must fit <= 48 KiB SMEM");
static_assert(LayV16<512, true, 256>::total <= 49152, "fq0p75 NT=256 must fit <= 48 KiB SMEM");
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
    const uint2* const bGM = L::bGM();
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
            const float m0 = __uint_as_float(bGM[j0].y) - Mmin;
            const float m1 = __uint_as_float(bGM[j1].y) - Mmin;
            s1 = m0 + m1;
            s2 = m0 * m0 + m1 * m1;
            n_samp = 64;
        } else {
            if (lane < Kcur) { const float m0 = __uint_as_float(bGM[lane].y) - Mmin; s1 = m0; s2 = m0 * m0; }
            if (lane + 32 < Kcur) { const float m1 = __uint_as_float(bGM[lane + 32].y) - Mmin; s1 += m1; s2 += m1 * m1; }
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

    #pragma unroll 1
    for (int tr = F->pred_start_try; tr < 12; tr++) {
        const float D = fmaxf(F->D, 1e-12f);
        const float inv = 16.0f / D;
        if (!(inv < V16_INF)) {
            if (tid < NP) F->p_cnt[tid] = 0;
            if (tid == 0) {
                F->T = V16_INF; F->flag = 0;
                F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
                F->umin = 0x7F800000u; F->umax = 0u;
            }
            __syncthreads();
            return;
        }
        if (tr > F->pred_start_try) {
            if (tid < 80) pred_H[tid] = 0;
            __syncthreads();
        }

        // Parallel 1-pass histogram fill WITHOUT __match_any_sync (warps 0..15 split across H0..H3 + HM!)
        auto add_h16 = [&](int* h, float fv, int w) __attribute__((always_inline)) {
            if (fv < 15.5f) {
                const int b = (fv > 0.0f) ? __float2int_rn(fv) : 0;
                if (b < 16) v16_smem_red_add_s32(&h[b], w);
            }
        };
        if (tid < 256) {
            const float b1_v = IS_TERN ? __fadd_rd(L::B1lo_err()[tid & 15], L::B1hi_err()[tid >> 4]) : L::B1_full()[tid];
            add_h16(&pred_H[0],  (L::B1_or_B0()[tid] - F->B_min[0]) * inv, 1);
            add_h16(&pred_H[16], (b1_v               - b1_m)        * inv, 1);
            add_h16(&pred_H[32], (L::B2_err()[tid]   - F->B_min[IS_TERN ? 3 : 2]) * inv, 1);
            add_h16(&pred_H[48], (L::B3_err()[tid]   - F->B_min[IS_TERN ? 4 : 3]) * inv, 1);
        }
        {
            if (Kcur >= 1024) {
                const int j = tid * 8;
                if (j < Kcur) add_h16(&pred_H[64], (__uint_as_float(bGM[j].y) - Mmin) * inv, 8);
            } else if (Kcur >= 512) {
                const int j = tid * 2;
                if (j < Kcur) add_h16(&pred_H[64], (__uint_as_float(bGM[j].y) - Mmin) * inv, 2);
            } else {
                for (int j = tid; j < Kcur; j += NT) {
                    add_h16(&pred_H[64], (__uint_as_float(bGM[j].y) - Mmin) * inv, 1);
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
                    // Tight safety cushion (+0.10 bin LIN / +0.22 bin TERN) avoids trunc spikes while keeping retries ~2-4%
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

    // 2. Byte-group tables: B0[256], B2[256], B3[256] + (LIN: B1[256]; TERN: B1lo[16]+B1hi[16]) + em[16] (1 pass!)
    if (tid < 256) {
        const int c0 = map_2b<IS_TERN>(tid & 3u);
        const int c1 = map_2b<IS_TERN>((tid >> 2) & 3u);
        const int c2 = map_2b<IS_TERN>((tid >> 4) & 3u);
        const int c3 = map_2b<IS_TERN>((tid >> 6) & 3u);

        L::B1_or_B0()[tid] = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[0][c0], F->tab_err[4][c1]), F->tab_err[8][c2]), F->tab_err[12][c3]);
        L::B2_err()[tid]   = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[2][c0], F->tab_err[6][c1]), F->tab_err[10][c2]), F->tab_err[14][c3]);
        L::B3_err()[tid]   = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[3][c0], F->tab_err[7][c1]), F->tab_err[11][c2]), F->tab_err[15][c3]);

        if constexpr (!IS_TERN) {
            L::B1_full()[tid] = __fadd_rd(__fadd_rd(__fadd_rd(F->tab_err[1][c0], F->tab_err[5][c1]), F->tab_err[9][c2]), F->tab_err[13][c3]);
        } else if (tid < 16) {
            L::B1lo_err()[tid] = __fadd_rd(F->tab_err[1][c0], F->tab_err[5][c1]);
            L::B1hi_err()[tid] = __fadd_rd(F->tab_err[9][c0], F->tab_err[13][c1]);
        }
    }
    if (tid < 16) {
        const int v = tid;
        const float mv = fminf(fminf(F->tab_err[v][0], F->tab_err[v][1]),
                               fminf(F->tab_err[v][2], F->tab_err[v][3]));
        L::conv_buf()[v] = mv;
    }
    __syncthreads();

    if (tid == 0) {
        const float* em = L::conv_buf();
        const float m0 = __fadd_rd(__fadd_rd(__fadd_rd(em[0], em[4]), em[8]), em[12]);
        const float m2 = __fadd_rd(__fadd_rd(__fadd_rd(em[2], em[6]), em[10]), em[14]);
        const float m3 = __fadd_rd(__fadd_rd(__fadd_rd(em[3], em[7]), em[11]), em[15]);
        if constexpr (!IS_TERN) {
            const float m1 = __fadd_rd(__fadd_rd(__fadd_rd(em[1], em[5]), em[9]), em[13]);
            F->B_min[0] = m0; F->B_min[1] = m1; F->B_min[2] = m2; F->B_min[3] = m3; F->B_min[4] = 0.0f;
            F->emin_rest_rd = __fadd_rd(__fadd_rd(m1, m2), m3);
            F->emin_all_rd  = __fadd_rd(m0, F->emin_rest_rd);
        } else {
            const float m1lo = __fadd_rd(em[1], em[5]);
            const float m1hi = __fadd_rd(em[9], em[13]);
            F->B_min[0] = m0; F->B_min[1] = m1lo; F->B_min[2] = m1hi; F->B_min[3] = m2; F->B_min[4] = m3;
            F->emin_rest_rd = __fadd_rd(__fadd_rd(m1hi, m2), m3);
            F->emin_all_rd  = __fadd_rd(__fadd_rd(m0, m1lo), F->emin_rest_rd);
        }
        F->base = __fadd_rd(F->Mmin, F->emin_all_rd);
    }
    __syncthreads();
}

// --- Per-attempt screen table setup (LIN: 256-sym 32-bkt sort + exact Bq1[256]; TERN: 4096-sym 32-bkt sort) ---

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

    if (tid == 0) {
        F->T_safe = T_safe;
        F->q8_scale = scale;
        F->use_q8 = use_q8 ? 1 : 0;
        F->n_surv = 0;
    }
    if (tid < 34) F->bkt_off[tid] = 0;

    auto quant_u8 = [&](float d_val) __attribute__((always_inline)) -> uint8_t {
        if (!(d_val < W)) return (uint8_t)255;
        if (d_val <= 0.0f) return (uint8_t)0;
        const int q = __float2int_rd(__fmul_rd(d_val, scale));
        return (uint8_t)((q >= 255) ? 255 : ((q < 0) ? 0 : q));
    };

    // Unified 0-bank-conflict uint8 byte tables (128 B each, 2-folded) + 32-bucket exact-prefix symbol pruning!
    if (use_q8) {
        if constexpr (!IS_TERN) {
            if (tid < 128) {
                const int i0 = tid * 2, i1 = i0 + 1;
                L::Bq1()[tid] = quant_u8(__fsub_rd(fminf(L::B1_full()[i0], L::B1_full()[i1]), F->B_min[1]));
                L::Bq2()[tid] = quant_u8(__fsub_rd(fminf(L::B2_err()[i0],  L::B2_err()[i1]),  F->B_min[2]));
                L::Bq3()[tid] = quant_u8(__fsub_rd(fminf(L::B3_err()[i0],  L::B3_err()[i1]),  F->B_min[3]));
            }
        } else {
            if (tid < 16) {
                L::Bq1()[tid] = quant_u8(__fsub_rd(L::B1hi_err()[tid], F->B_min[2]));
            }
            if (tid < 128) {
                const int i0 = tid * 2, i1 = i0 + 1;
                L::Bq2()[tid] = quant_u8(__fsub_rd(fminf(L::B2_err()[i0], L::B2_err()[i1]), F->B_min[3]));
                L::Bq3()[tid] = quant_u8(__fsub_rd(fminf(L::B3_err()[i0], L::B3_err()[i1]), F->B_min[4]));
            }
        }
    }
    __syncthreads();

    // Filter & 32-bucket counting-sort surviving symbols by exact parent-independent prefix error:
    //   LIN  (kS_c=8,  256 syms):  4 weights (B0)
    //   TERN (kS_c=12, 4096 syms): 6 weights (B0 + B1lo)
    {
        const uint32_t K0p = F->cur_K0p;
        const int n_sym = F->n_sym_step;
        const int c_bits = F->c_bits;
        const uint32_t forced_low = F->forced_low;
        const float ep_min = IS_TERN ? __fadd_rd(F->B_min[0], F->B_min[1]) : F->B_min[0];
        const float ep_lim = (T_safe < 1e36f)
            ? __fsub_ru(T_safe, __fadd_rd(F->Mmin, F->emin_rest_rd))
            : V16_INF;

        const int n_iters = (n_sym + NT - 1) / NT;
        int l_surv = 0;
        for (int it = 0; it < n_iters; it++) {
            const int si = it * NT + tid;
            if (si < n_sym) {
                const uint32_t sym = ((uint32_t)si << c_bits) | forced_low;
                const uint32_t sc = sym * K0p;
                const float ep = IS_TERN
                    ? __fadd_rd(L::B1_or_B0()[sc & 0xFFu], L::B1lo_err()[(sc >> 8) & 0xFu])
                    : L::B1_or_B0()[sc & 0xFFu];
                if (ep <= ep_lim) {
                    l_surv++;
                    const int bkt = use_q8 ? (int)(quant_u8(__fsub_rd(ep, ep_min)) >> 3) : 0;
                    v16_smem_red_add_s32(&F->bkt_off[bkt], 1);
                }
            }
        }
        const int w_surv = __reduce_add_sync(V16_FULL, l_surv);
        if (v16_elect_one() && w_surv) v16_smem_red_add_s32(&F->n_surv, w_surv);
        __syncthreads();

        if (wid == 0) {
            const int c = F->bkt_off[lane];
            int inc = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int y = __shfl_up_sync(V16_FULL, inc, off);
                if (lane >= off) inc += y;
            }
            F->bkt_off[lane] = inc - c;
            if (lane == 31) F->bkt_off[32] = inc;
            reinterpret_cast<int*>(L::qlow_base())[lane] = inc - c;
        }
        __syncthreads();

        const int n_surv = F->n_surv;
        if (n_surv == 0) return;

        int* const bkt_cur = reinterpret_cast<int*>(L::qlow_base());
        uint32_t* const dst_sc = L::ro_sc();
        uint8_t*  const dst_qp = L::q_pre();

        for (int it = 0; it < n_iters; it++) {
            const int si = it * NT + tid;
            if (si < n_sym) {
                const uint32_t sym = ((uint32_t)si << c_bits) | forced_low;
                const uint32_t sc = sym * K0p;
                const float ep = IS_TERN
                    ? __fadd_rd(L::B1_or_B0()[sc & 0xFFu], L::B1lo_err()[(sc >> 8) & 0xFu])
                    : L::B1_or_B0()[sc & 0xFFu];
                if (ep <= ep_lim) {
                    const uint8_t qp = use_q8 ? quant_u8(__fsub_rd(ep, ep_min)) : (uint8_t)0;
                    const int bkt = use_q8 ? (int)(qp >> 3) : 0;
                    const int pos = v16_smem_atomic_add_s32(&bkt_cur[bkt], 1);
                    dst_sc[pos] = (sc >> 1) | (sc << 31); // ROTR(sc, 1)
                    dst_qp[pos] = qp;
                }
            }
        }
        if (tid < 4) {
            dst_sc[n_surv + tid] = 0u;
            dst_qp[n_surv + tid] = 255;
        }
    }
    __syncthreads();
}

// --- Exact 16-weight FP32 flush (64-item 2x-ILP per warp, 16-partition L2-resident buf_raw) ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void flush_exact_v16(int q_off_words, int qn) {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int lane = threadIdx.x & 31;
    const uint32_t K0p_sh = F->cur_K0p_sh;
    const uint32_t K0p_inv = D_K0_INV[F->cur_ph];
    const float T = F->T;
    uint2* const buf_raw = F->buf_raw_ptr;
    const uint2* const bGM = L::bGM();
    const uint32_t* const qbase = L::qlow_base() + q_off_words;

    const bool v0 = (lane < qn);
    const bool v1 = (lane + 32 < qn);
    if (!v0) return;

    const uint32_t qv0 = qbase[lane];
    const uint32_t qv1 = v1 ? qbase[lane + 32] : qv0;
    const uint32_t jb0 = qv0 >> 13, ki0 = qv0 & 0x1FFFu;
    const uint32_t jb1 = qv1 >> 13, ki1 = qv1 & 0x1FFFu;

    const uint2 gm0 = bGM[jb0];
    const uint2 gm1 = v1 ? bGM[jb1] : gm0;
    const uint32_t g0 = gm0.x, g1 = gm1.x;
    const float M0 = __uint_as_float(gm0.y), M1 = __uint_as_float(gm1.y);

    const uint32_t scp0 = L::ro_sc()[ki0];
    const uint32_t scp1 = v1 ? L::ro_sc()[ki1] : scp0;
    const uint32_t sc0  = (scp0 << 1) | (scp0 >> 31); // ROTL(scp, 1) -> exact sc!
    const uint32_t sc1  = (scp1 << 1) | (scp1 >> 31);
    const uint32_t sym0 = sc0 * K0p_inv;
    const uint32_t sym1 = sc1 * K0p_inv;

    const uint32_t A0 = sc0 + g0 * K0p_sh;
    const uint32_t A1 = sc1 + g1 * K0p_sh;

    const float se0 = exact_step_e_v16<IS_TERN>(A0, F->tab_err);
    const float se1 = v1 ? exact_step_e_v16<IS_TERN>(A1, F->tab_err) : 0.0f;
    const float cost0 = __fadd_rn(M0, se0);
    const float cost1 = __fadd_rn(M1, se1);

    const bool h0 = (cost0 < T);
    const bool h1 = v1 && (cost1 < T);

    uint32_t part0 = 0u, part1 = 0u;
    int idx0 = L::P_CAP_L, idx1 = L::P_CAP_L;
    if (h0) {
        const uint32_t gnext0 = ((g0 & L::MASK_G_PREV) << L::KS_C) | sym0;
        part0 = (gnext0 * 0x9E3779B1u) >> 28;
        idx0 = v16_smem_atomic_add_s32(&F->p_cnt[part0], 1);
    }
    if (h1) {
        const uint32_t gnext1 = ((g1 & L::MASK_G_PREV) << L::KS_C) | sym1;
        part1 = (gnext1 * 0x9E3779B1u) >> 28;
        idx1 = v16_smem_atomic_add_s32(&F->p_cnt[part1], 1);
    }
    if (idx0 < L::P_CAP_L) {
        buf_raw[((size_t)part0 << L::P_SHIFT) + (size_t)idx0] =
            make_uint2(__float_as_uint(cost0), (jb0 << L::KS_C) | sym0);
    }
    if (idx1 < L::P_CAP_L) {
        buf_raw[((size_t)part1 << L::P_SHIFT) + (size_t)idx1] =
            make_uint2(__float_as_uint(cost1), (jb1 << L::KS_C) | sym1);
    }
}

// --- Main Eval Kernel: Zero-Multiply Byte-Table uint8 Screen + Exact Flush ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void eval_hits_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int Kcur = F->Kcur;
    const uint32_t K0p = F->cur_K0p, K0p_sh = F->cur_K0p_sh;
    const float T = F->T;
    const uint2* const bGM = L::bGM();

    // Fast path for step 0 (Kcur == 1): zero dedup needed because all sym are distinct!
    if (Kcur == 1) {
        const uint2 gm0 = bGM[0];
        const uint32_t hi0 = gm0.x * K0p_sh;
        const float M0 = __uint_as_float(gm0.y);
        const int n_sym = F->n_sym_step;
        const int c_bits = F->c_bits;
        const uint32_t forced_low = F->forced_low;
        uint32_t l_min = 0x7F800000u, l_max = 0u;
        uint2* const buf_uniq = F->buf_uniq_ptr;

        for (int si = tid; si < n_sym; si += NT) {
            const uint32_t sym = ((uint32_t)si << c_bits) | forced_low;
            const uint32_t A = hi0 + sym * K0p;
            const float cost = __fadd_rn(M0, exact_step_e_v16<IS_TERN>(A, F->tab_err));
            if (cost < T) {
                const int idx = v16_smem_atomic_add_s32(&F->cnt, 1);
                if (idx < BUF_UNIQ) {
                    const uint32_t uc = __float_as_uint(cost);
                    buf_uniq[idx] = make_uint2(uc, sym);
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
        if (tid == 0) { F->nraw = F->cnt; F->p_ovf = 0; F->p_large = 0; }
        __syncthreads();
        return;
    }

    const unsigned lt = v16_lanemask_lt();
    const float T_safe = F->T_safe;
    const float emin_all_rd = F->emin_all_rd;
    const float q8_scale = F->q8_scale;
    const bool use_q8 = (F->use_q8 != 0);

    uint32_t q0_off = v16_smem_off(L::qlow_base() + wid * Q_PER_WARP);
#ifndef __HIP_PLATFORM_AMD__
    asm("" : "+r"(q0_off));
#endif
    int qn0 = 0;

    // Unified parent-parallel 3-table zero-multiply uint8 screen (M-sorted bGM + 32-bucket exact-prefix sorted syms!)
    {
        const int n_surv = F->n_surv;
        if (n_surv == 0) {
            __syncthreads();
            if (tid == 0) { F->nraw = 0; F->p_ovf = 0; F->p_large = 0; }
            __syncthreads();
            return;
        }

        const uint4*    const src_sc4 = reinterpret_cast<const uint4*>(L::ro_sc());
        const uint32_t* const src_qp4 = reinterpret_cast<const uint32_t*>(L::q_pre());

        auto drain64 = [&](uint32_t h0, uint32_t h1, int k_base, uint32_t jb_sh) __attribute__((always_inline)) {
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
                if (qn0 >= 64) {
                    V16_SYNCWARP();
                    flush_exact_v16<KM, IS_TERN, NT>(wid * Q_PER_WARP, 64);
                    V16_SYNCWARP();
                    qn0 -= 64;
                    if (lane < qn0) {
                        uint32_t* const qb = L::qlow_base() + wid * Q_PER_WARP;
                        qb[lane] = qb[64 + lane];
                    }
                    V16_SYNCWARP();
                    q_wr_b = q0_off + ((uint32_t)qn0 << 2);
                }
                m = __ballot_sync(V16_FULL, any_h != 0u);
            }
        };

        auto score4_q8 = [&](uint4 sc, uint32_t qp4, uint32_t hi_h, int neg_qlim, uint32_t& hmask) __attribute__((always_inline)) {
            auto eval1 = [&](uint32_t sc_p, uint32_t qp_u) __attribute__((always_inline)) -> uint32_t {
                if constexpr (!IS_TERN) {
                    const uint32_t A_m = (hi_h + sc_p) & 0x7F7F7F00u;
                    const uint32_t o1 = __byte_perm(A_m, 0u, 0x4441u);
                    const uint32_t o2 = __byte_perm(A_m, 0u, 0x4442u);
                    const uint32_t o3 = A_m >> 24;
                    const int s = (int)L::Bq1()[o1] + (int)L::Bq2()[o2] + (int)L::Bq3()[o3] + (int)qp_u + neg_qlim;
                    return (uint32_t)s;
                } else {
                    const uint32_t A_h = hi_h + sc_p;
                    const uint32_t A_m = A_h & 0x7F7F0000u;
                    const uint32_t o1 = (A_h >> 11) & 0xFu;
                    const uint32_t o2 = __byte_perm(A_m, 0u, 0x4442u);
                    const uint32_t o3 = A_m >> 24;
                    const int s = (int)L::Bq1()[o1] + (int)L::Bq2()[o2] + (int)L::Bq3()[o3] + (int)qp_u + neg_qlim;
                    return (uint32_t)s;
                }
            };
            const uint32_t d0 = eval1(sc.x, qp4 & 0xFFu);
            const uint32_t d1 = eval1(sc.y, __byte_perm(qp4, 0u, 0x4441u));
            const uint32_t d2 = eval1(sc.z, __byte_perm(qp4, 0u, 0x4442u));
            const uint32_t d3 = eval1(sc.w, qp4 >> 24);
            hmask = __funnelshift_l(d0, hmask, 1);
            hmask = __funnelshift_l(d1, hmask, 1);
            hmask = __funnelshift_l(d2, hmask, 1);
            hmask = __funnelshift_l(d3, hmask, 1);
        };

        auto score4_f32 = [&](uint4 sc, uint32_t hi, float lim_j, uint32_t& hmask) __attribute__((always_inline)) {
            auto eval1 = [&](uint32_t sc_p) __attribute__((always_inline)) -> uint32_t {
                if (lim_j >= 1e35f) return 0x80000000u;
                const uint32_t sc_u = (sc_p << 1) | (sc_p >> 31);
                const uint32_t A = hi + sc_u;
                float est;
                if constexpr (!IS_TERN) {
                    est = __fadd_rd(
                        __fadd_rd(__fadd_rd(L::B1_or_B0()[A & 0xFFu], L::B1_full()[(A >> 8) & 0xFFu]),
                                  L::B2_err()[(A >> 16) & 0xFFu]),
                        L::B3_err()[A >> 24]);
                } else {
                    const float ep = __fadd_rd(L::B1_or_B0()[A & 0xFFu], L::B1lo_err()[(A >> 8) & 0xFu]);
                    est = __fadd_rd(__fadd_rd(__fadd_rd(ep, L::B1hi_err()[(A >> 12) & 0xFu]),
                                              L::B2_err()[(A >> 16) & 0xFFu]),
                                    L::B3_err()[A >> 24]);
                }
                return (est < lim_j) ? 0x80000000u : 0u;
            };
            hmask = __funnelshift_l(eval1(sc.x), hmask, 1);
            hmask = __funnelshift_l(eval1(sc.y), hmask, 1);
            hmask = __funnelshift_l(eval1(sc.z), hmask, 1);
            hmask = __funnelshift_l(eval1(sc.w), hmask, 1);
        };

        auto scan_n4 = [&](int k4_start, int n_it, uint32_t hi, uint32_t hi_h, int neg_qlim, float lim_j) __attribute__((always_inline)) -> uint32_t {
            uint32_t hmask = 0u;
            if (use_q8) {
                uint4 scA = src_sc4[k4_start];
                uint32_t qpA = src_qp4[k4_start];
                #pragma unroll 1
                for (int r = 0; r < n_it; r++) {
                    uint4 scN{}; uint32_t qpN = 0u;
                    if (r + 1 < n_it) { scN = src_sc4[k4_start + r + 1]; qpN = src_qp4[k4_start + r + 1]; }
                    score4_q8(scA, qpA, hi_h, neg_qlim, hmask);
                    scA = scN; qpA = qpN;
                }
            } else {
                #pragma unroll 1
                for (int r = 0; r < n_it; r++) score4_f32(src_sc4[k4_start + r], hi, lim_j, hmask);
            }
            return hmask;
        };

        // LIN (K=2048 -> nw=64 warps = 4 tasks/warp): 1 task/warp-group; TERN (K=512 -> nw=16): 4-quarter split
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
            const int part_idx = IS_TERN ? (task & 3) : 0;
            const uint32_t j = (uint32_t)(w_loc * 32 + lane);
            const bool lane_act = ((int)j < Kcur);
            const uint2 gm = lane_act ? bGM[j] : make_uint2(0u, 0x7F800000u);
            const float mj = __uint_as_float(gm.y);
            const float mmin_w = __uint_as_float(__reduce_min_sync(V16_FULL, gm.y));

            int k_lim;
            if (!use_q8) {
                k_lim = n_surv;
            } else {
                const float rem_w = __fsub_ru(T_safe, __fadd_rd(mmin_w, emin_all_rd));
                if (!(rem_w >= 0.0f)) continue;
                int qlim_w = __float2int_ru(__fmul_ru(rem_w, q8_scale)) + 1;
                if (qlim_w <= 0) continue;
                int bkt_lim = (qlim_w + 7) >> 3;
                if (bkt_lim > 32) bkt_lim = 32;
                k_lim = F->bkt_off[bkt_lim];
            }
            if (k_lim == 0) continue;

            int k_beg = 0, k_end = k_lim;
            if constexpr (IS_TERN) {
                if (k_lim <= 32) {
                    if (part_idx != 0) continue;
                } else {
                    const int q_sz = ((k_lim + 3) >> 2) & ~3;
                    k_beg = part_idx * q_sz;
                    k_end = (part_idx == 3) ? k_lim : ((part_idx + 1) * q_sz);
                    if (k_beg > k_lim) k_beg = k_lim;
                    if (k_end > k_lim) k_end = k_lim;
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
            const uint32_t hi = lane_act ? (gm.x * K0p_sh) : 0u;
            const uint32_t hi_h = hi >> 1;
            int neg_qlim = 1;
            float lim_j = -1.0f;
            if (lane_act) {
                if (use_q8) {
                    const float rem_j = __fsub_ru(T_safe, __fadd_rd(mj, emin_all_rd));
                    if (rem_j >= 0.0f) {
                        int qlim = __float2int_ru(__fmul_ru(rem_j, q8_scale)) + 1;
                        if (qlim > 255) qlim = 255;
                        neg_qlim = -qlim;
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
                    uint4 scA = src_sc4[k4];
                    uint32_t qpA = src_qp4[k4];
                    #pragma unroll
                    for (int it = 0; it < 8; it++) {
                        const uint4 scN = src_sc4[k4 + it + 1];
                        const uint32_t qpN = src_qp4[k4 + it + 1];
                        score4_q8(scA, qpA, hi_h, neg_qlim, h0);
                        scA = scN; qpA = qpN;
                    }
                    #pragma unroll
                    for (int it = 0; it < 8; it++) {
                        uint4 scN{}; uint32_t qpN = 0u;
                        if (it < 7) { scN = src_sc4[k4 + 8 + it + 1]; qpN = src_qp4[k4 + 8 + it + 1]; }
                        score4_q8(scA, qpA, hi_h, neg_qlim, h1);
                        scA = scN; qpA = qpN;
                    }
                } else {
                    h0 = scan_n4(k4, 8, hi, hi_h, neg_qlim, lim_j);
                    h1 = scan_n4(k4 + 8, 8, hi, hi_h, neg_qlim, lim_j);
                }
                drain64(h0, h1, kc, jb_sh);
            }
            if (kc < k_end) {
                const int left = k_end - kc;
                const int k4 = kc >> 2;
                const int nA = (left >= 32) ? 8 : ((left + 3) >> 2);
                const int nB = (left > 32) ? ((left - 32 + 3) >> 2) : 0;
                uint32_t h0 = scan_n4(k4, nA, hi, hi_h, neg_qlim, lim_j);
                if (left < 32) { h0 <<= (32 - 4 * nA); h0 &= ~(0xFFFFFFFFu >> left); }
                uint32_t h1 = 0u;
                if (nB > 0) {
                    h1 = scan_n4(k4 + 8, nB, hi, hi_h, neg_qlim, lim_j);
                    h1 <<= (32 - 4 * nB); h1 &= ~(0xFFFFFFFFu >> (left - 32));
                }
                drain64(h0, h1, kc, jb_sh);
            }
        }
    }

    if (qn0 > 0) {
        V16_SYNCWARP();
        flush_exact_v16<KM, IS_TERN, NT>(wid * Q_PER_WARP, qn0);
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

    if (tid == 0) { F->umin = 0xFFFFFFFFu; F->umax = 0u; F->ecur = 0; }
    __syncthreads();

    uint32_t l_min = 0xFFFFFFFFu, l_max = 0u;
    for (int p = 0; p < NP; p++) {
        const int c = F->p_cnt[p];
        const uint2* const src = buf_raw + ((size_t)p << L::P_SHIFT);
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
            const uint2* const src = buf_raw + ((size_t)p << L::P_SHIFT);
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
            const uint2* const src = buf_raw + ((size_t)p << L::P_SHIFT);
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
            const uint2* const src = buf_raw + ((size_t)p << L::P_SHIFT);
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
                const uint2* const src = buf_raw + ((size_t)p << L::P_SHIFT);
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
            const uint2* const src = buf_raw + ((size_t)p << L::P_SHIFT);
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
        if (idx < L::P_CAP_L) buf_raw[((size_t)part << L::P_SHIFT) + (size_t)idx] = cl;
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

// --- Pure-SMEM 16-partition atomic dedup (HT_N=2048 LIN 3-batch / 1024 TERN, LF<=0.50!) ---

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void dedup_smem_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    constexpr int HT_N_L = L::HT_N_L;
    constexpr int M_MAX_L = L::M_MAX_L;
    constexpr bool TWO_PER_THR = (M_MAX_L == 2 * NT);
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31;
    const unsigned lt = v16_lanemask_lt();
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
    }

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
        int lo = p_beg, hi = p_end - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (g_off >= (int)p_pref[mid]) lo = mid;
            else hi = mid - 1;
        }
        return buf_raw[((size_t)lo << L::P_SHIFT) + (size_t)(g_off - (int)p_pref[lo])];
    };

    auto load_batch = [&](int p_beg, int p_end, int batch_n,
                          uint2& cl0, bool& v0, uint2& cl1, bool& v1) __attribute__((always_inline)) {
        const int base_off = (int)p_pref[p_beg];
        v0 = (tid < batch_n);
        if (v0) cl0 = load_one(p_beg, p_end, base_off + tid);
        if constexpr (TWO_PER_THR) {
            v1 = (tid + NT < batch_n);
            if (v1) cl1 = load_one(p_beg, p_end, base_off + tid + NT);
        } else {
            v1 = false;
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
    if (p_cur >= NP || batch_n == 0) { __syncthreads(); return; }

    uint2 cl0{}, cl1{};
    bool v0 = false, v1 = false;
    load_batch(p_cur, p_end, batch_n, cl0, v0, cl1, v1);
    clear_ht();
    __syncthreads();

    uint32_t l_min = 0x7F800000u, l_max = 0u;

    auto insert_u = [&](uint32_t uc, uint32_t u) __attribute__((always_inline)) -> uint32_t {
        uint32_t slot = __umulhi(u * 0x85EBCA6Bu, (uint32_t)HT_N_L);
        #pragma unroll 1
        while (true) {
            const uint32_t prev = v16_smem_atomic_cas_u32(&ht_u[slot], 0xFFFFFFFFu, u);
            if (prev == 0xFFFFFFFFu || prev == u) break;
            if (++slot == (uint32_t)HT_N_L) slot = 0u;
        }
        v16_smem_red_min_u32(&ht_uc[slot], uc);
        return slot;
    };

    #pragma unroll 1
    while (true) {
        const uint32_t u0 = v0 ? L::tag_g_next(cl0.y) : 0u;
        const uint32_t s0 = v0 ? insert_u(cl0.x, u0) : 0u;
        uint32_t u1 = 0u, s1 = 0u;
        if constexpr (TWO_PER_THR) {
            u1 = v1 ? L::tag_g_next(cl1.y) : 0u;
            s1 = v1 ? insert_u(cl1.x, u1) : 0u;
        }
        __syncthreads();

        const bool m0 = v0 && (cl0.x == ht_uc[s0]);
        uint32_t p0 = 0xFFFFFFFFu;
        if (m0) p0 = v16_smem_atomic_cas_u32(&ht_u[s0], u0, 0x80000000u);
        const bool emit0 = m0 && (p0 == u0);

        bool m1 = false, emit1 = false;
        if constexpr (TWO_PER_THR) {
            m1 = v1 && (cl1.x == ht_uc[s1]);
            uint32_t p1 = 0xFFFFFFFFu;
            if (m1) p1 = v16_smem_atomic_cas_u32(&ht_u[s1], u1, 0x80000000u);
            emit1 = m1 && (p1 == u1);
        }
        if (__any_sync(V16_FULL, (m0 && !emit0) || (m1 && !emit1))) {
            if (v16_elect_one()) v16_smem_red_or_u32(&F->has_tie, 1u);
        }

        const unsigned bm0 = __ballot_sync(V16_FULL, emit0);
        const unsigned bm1 = TWO_PER_THR ? __ballot_sync(V16_FULL, emit1) : 0u;
        const int tot_w = __popc(bm0) + __popc(bm1);
        if (tot_w) {
            int base = 0;
            if (v16_elect_one()) base = v16_smem_atomic_add_s32(&F->cnt, tot_w);
            base = __shfl_sync(V16_FULL, base, 0);
            if (emit0) {
                const int out_i = base + __popc(bm0 & lt);
                if (out_i < BUF_UNIQ) {
                    buf_uniq[out_i] = cl0;
                    l_min = min(l_min, cl0.x);
                    l_max = max(l_max, cl0.x);
                }
                v16_smem_red_or_u32(&ht_u[s0], (uint32_t)out_i);
            }
            if constexpr (TWO_PER_THR) {
                if (emit1) {
                    const int out_i = base + __popc(bm0) + __popc(bm1 & lt);
                    if (out_i < BUF_UNIQ) {
                        buf_uniq[out_i] = cl1;
                        l_min = min(l_min, cl1.x);
                        l_max = max(l_max, cl1.x);
                    }
                    v16_smem_red_or_u32(&ht_u[s1], (uint32_t)out_i);
                }
            }
        }
        __syncthreads();

        if (F->has_tie) {
            unsigned long long* const tie_tmp = F->tie_tmp_ptr;
            for (int s = tid; s < HT_N_L; s += NT) tie_tmp[s] = ~0ull;
            __syncthreads();
            if (m0) {
                const uint32_t full_s = L::tag_full_s(cl0.y);
                const unsigned long long tk =
                    ((unsigned long long)full_s << 24) | (unsigned long long)(cl0.y & 0xFFFFFFu);
                atomicMin(&tie_tmp[s0], tk);
            }
            if constexpr (TWO_PER_THR) {
                if (m1) {
                    const uint32_t full_s = L::tag_full_s(cl1.y);
                    const unsigned long long tk =
                        ((unsigned long long)full_s << 24) | (unsigned long long)(cl1.y & 0xFFFFFFu);
                    atomicMin(&tie_tmp[s1], tk);
                }
            }
            __syncthreads();
            for (int s = tid; s < HT_N_L; s += NT) {
                const unsigned long long tk = tie_tmp[s];
                if (tk != ~0ull) {
                    const int out_i = (int)(ht_u[s] & 0x7FFFFFFFu);
                    if (out_i < BUF_UNIQ) buf_uniq[out_i].y = (uint32_t)(tk & 0xFFFFFFu);
                }
            }
            if (tid == 0) F->has_tie = 0;
            __syncthreads();
        }

        if (p_end >= NP) break;
        int nxt_end = 0, nxt_n = 0;
        const int nxt_cur = pick_batch(p_end, nxt_end, nxt_n);
        if (nxt_cur >= NP || nxt_n == 0) break;
        load_batch(nxt_cur, nxt_end, nxt_n, cl0, v0, cl1, v1);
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
    uint32_t* const ht_u = L::ht_u();
    uint32_t* const ht_uc = L::ht_uc();
    uint32_t* const tie_out = F->tie_out_ptr;
    const uint4 ones4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

    if (tid == 0) {
        F->cnt = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
        F->has_tie = 0;
    }

    uint32_t l_min = 0x7F800000u, l_max = 0u;

    for (int p = 0; p < NP; p++) {
        const int c = F->p_cnt[p];
        if (c == 0) continue;
        const uint2* const src = buf_raw + ((size_t)p << L::P_SHIFT);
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
                uint32_t e_uc = 0u, e_low = 0u, e_slot = 0u;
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
                            if (prev == u) { emit = true; e_uc = cl.x; e_low = cl.y; e_slot = slot; }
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
                            buf_uniq[out_i] = make_uint2(e_uc, e_low);
                            l_min = min(l_min, e_uc);
                            l_max = max(l_max, e_uc);
                        }
                        tie_out[e_slot] = (uint32_t)out_i;
                    }
                }
            }
            if (__any_sync(V16_FULL, local_tie)) { if (v16_elect_one()) v16_smem_red_or_u32(&F->has_tie, 1u); }
            __syncthreads();

            if (F->has_tie) {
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
                            ((unsigned long long)full_s << 24) | (unsigned long long)(cl.y & 0xFFFFFFu);
                        atomicMin(&tie_tmp[slot], tk);
                    }
                }
                __syncthreads();
                for (int s = tid; s < HT_N_L; s += NT) {
                    const unsigned long long tk = tie_tmp[s];
                    if (tk != ~0ull) {
                        const int out_i = (int)tie_out[s];
                        if (out_i < BUF_UNIQ) buf_uniq[out_i].y = (uint32_t)(tk & 0xFFFFFFu);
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
    int acc = 0, ebl = 255, prev = 0, meb = 0;
    for (int b0 = 0; b0 < 256; b0 += 32) {
        const int hv = h[b0 + lane];
        int inc = hv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(V16_FULL, inc, off); if (lane >= off) inc += y; }
        const unsigned hb = __ballot_sync(V16_FULL, acc + inc >= need);
        if (hb) {
            const int lhit = __ffs(hb) - 1;
            ebl = b0 + lhit; prev = acc + __shfl_sync(V16_FULL, inc - hv, lhit); meb = __shfl_sync(V16_FULL, hv, lhit); break;
        }
        acc += __shfl_sync(V16_FULL, inc, 31);
    }
    out_eb = ebl; out_prev = prev; out_meb = meb;
}

template <int KM, bool IS_TERN, int NT>
__device__ __noinline__ void select_beam_v16() {
    using L = LayV16<KM, IS_TERN, NT>;
    constexpr int RMAX = L::RMAX_SEL;
    FixedV16* const F = L::F();
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int cnt = F->sel_cnt, K = F->K, anc_mode = F->sel_anc_mode;
    uint32_t* const bt_or_anc_nxt = F->sel_dst_ptr;
    const uint32_t* const anc_cur = F->sel_src_anc;
    const bool all = (cnt <= K);
    const uint2* const buf_uniq = F->buf_uniq_ptr;
    uint2* const bGM = L::bGM();

    constexpr int R_CACHE = 8;
    uint32_t uc_reg[R_CACHE];
    #pragma unroll
    for (int r = 0; r < R_CACHE; r++) {
        const int i = r * NT + tid;
        uc_reg[r] = (i < cnt) ? buf_uniq[i].x : 0x7F800000u;
    }
    auto get_uc = [&](int r, int i) __attribute__((always_inline)) -> uint32_t {
        return (r < R_CACHE) ? uc_reg[r] : buf_uniq[i].x;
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
            sh0 = v16_hist_shift_512(umax0 - umin0 + 1u);
            sh = sh0;
            bool first_round = true;
            while (true) {
                L::hist()[tid] = 0; if constexpr (NT == 256) L::hist()[tid + 256] = 0;
                __syncthreads();
                #pragma unroll
                for (int r = 0; r < RMAX; r++) {
                    if (r * NT >= cnt) break;
                    const int i = r * NT + tid;
                    if (i < cnt) {
                        const uint32_t uc = get_uc(r, i);
                        if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)NBIN_SEL) {
                            v16_smem_red_add_s32(&L::hist()[(int)((uc - edge_lo) >> sh)], 1);
                        }
                    }
                }
                __syncthreads();
                v16_parallel_scan_hist512<KM, IS_TERN, NT>(need, first_round);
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
                        const uint32_t uc = get_uc(r, i);
                        if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
                            edge[v16_smem_atomic_add_s32(&F->ecur, 1)] =
                                ((unsigned long long)uc << 32) | (unsigned long long)L::tag_g_next(buf_uniq[i].y);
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
                        if (i < cnt && get_uc(r, i) == edge_lo) {
                            const uint32_t uv = L::tag_g_next(buf_uniq[i].y);
                            if (uv >= u_lo && ((uv - u_lo) >> u_sh) < 256u) {
                                v16_smem_red_add_s32(&L::hist()[(int)((uv - u_lo) >> u_sh)], 1);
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
                        if (i < cnt && get_uc(r, i) == edge_lo) {
                            const uint32_t uv = L::tag_g_next(buf_uniq[i].y);
                            if (uv >= u_lo && ((uv - u_lo) >> u_sh) == 0u) {
                                edge[v16_smem_atomic_add_s32(&F->ecur, 1)] =
                                    ((unsigned long long)edge_lo << 32) | (unsigned long long)uv;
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

    uint32_t* const new_bG = L::new_bG();
    uint16_t* const sel_jb = L::sel_jb();
    int* const sel_off = L::sel_off();
    uint32_t l_max = 0u;
    const unsigned lt = v16_lanemask_lt();
    const bool need_jb = (anc_mode == 0 || anc_mode == 3);

    if (sel_sorted) {
        int l_ecur = 0;
        #pragma unroll
        for (int r = 0; r < RMAX; r++) {
            if (r * NT >= cnt) break;
            const int i = r * NT + tid;
            if (i < cnt) {
                const uint32_t uc = get_uc(r, i);
                if (uc < edge_lo || ((uc - edge_lo) >> sh) == 0u) {
                    const uint32_t low = buf_uniq[i].y;
                    const uint32_t uv = L::tag_g_next(low);
                    if (uc < edge_lo || ((((unsigned long long)uc << 32) | (unsigned long long)uv) <= cut)) {
                        l_ecur++;
                        const uint32_t b0 = (uc - umin0) >> sh0;
                        const int k = v16_smem_atomic_add_s32(&sel_off[b0], 1);
                        if (k < K) {
                            new_bG[k] = uv;
                            bGM[k].y = uc;
                            if (need_max_reduce) l_max = max(l_max, uc);
                            if (need_jb) sel_jb[k] = (uint16_t)(low >> L::KS_C);
                        }
                    }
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
            uint32_t uc = get_uc(r, i), low = buf_uniq[i].y, uv = 0u;
            if (i < cnt) {
                if (all || uc < edge_lo) { sel = true; uv = L::tag_g_next(low); }
                else if (((uc - edge_lo) >> sh) == 0u) {
                    uv = L::tag_g_next(low);
                    sel = ((((unsigned long long)uc << 32) | (unsigned long long)uv) <= cut);
                }
            }
            const unsigned bb = __ballot_sync(V16_FULL, sel);
            if (bb) {
                int bw = 0;
                if (v16_elect_one()) bw = v16_smem_atomic_add_s32(&F->ecur, __popc(bb));
                bw = __shfl_sync(V16_FULL, bw, 0);
                if (sel) {
                    const int k = bw + __popc(bb & lt);
                    if (k < K) {
                        new_bG[k] = uv;
                        bGM[k].y = uc;
                        if (need_max_reduce) l_max = max(l_max, uc);
                        if (need_jb) sel_jb[k] = (uint16_t)(low >> L::KS_C);
                    }
                }
            }
        }
    }
    if (need_max_reduce) {
        const uint32_t r_max = __reduce_max_sync(V16_FULL, l_max);
        if (v16_elect_one()) v16_smem_red_max_u32(&F->umax_sel, r_max);
    }
    if (tid == 0) { F->anc_min = 0xFFFFFFFFu; F->anc_max = 0u; }
    __syncthreads();

    const int n_out = all ? cnt : K;
    if (F->ecur != n_out) {
        if (tid == 0) F->tile_ok = 0;
        __syncthreads();
        return;
    }

    uint32_t a_min = 0xFFFFFFFFu, a_max = 0u;
    if (anc_mode == 0) {
        // Pass 2 backtrack write (streaming store avoids L2 eviction of buf_raw/buf_uniq)
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t uv = new_bG[k];
            const uint32_t bt_val = ((uint32_t)sel_jb[k] << L::KS_C) | (uv & L::MASK_SYM);
#ifdef __HIP_PLATFORM_AMD__
            bt_or_anc_nxt[k] = bt_val;
#else
            __stcs(&bt_or_anc_nxt[k], bt_val);
#endif
            bGM[k].x = uv;
        }
    } else if (anc_mode == 2) {
        // Pass 1 midpoint (t == mid_step): seed anc[k] = new_bG[k]
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t uv = new_bG[k];
            bt_or_anc_nxt[k] = uv;
            bGM[k].x = uv;
            a_min = min(a_min, uv);
            a_max = max(a_max, uv);
        }
    } else if (anc_mode == 3) {
        // Pass 1 forward-prop (t > mid_step): anc_nxt[k] = anc_cur[parent_slot] + early-exit min/max
        for (int k = tid; k < n_out; k += NT) {
            const uint32_t a = anc_cur[sel_jb[k]];
            bt_or_anc_nxt[k] = a;
            bGM[k].x = new_bG[k];
            a_min = min(a_min, a);
            a_max = max(a_max, a);
        }
    } else {
        // Pass 1 before midpoint (t < mid_step)
        for (int k = tid; k < n_out; k += NT) bGM[k].x = new_bG[k];
    }

    if (anc_mode == 2 || anc_mode == 3) {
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
    const uint2* const bGM = L::bGM();
    unsigned long long best = ~0ull;
    for (int k = tid; k < Kcur; k += NT) {
        const uint2 gm = bGM[k];
        best = min(best, ((unsigned long long)gm.y << 32) | (unsigned long long)(gm.x & L::MASK_G));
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
        if ((bGM[k].x & L::MASK_G) == gbest) F->besti = k;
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
    const uint2* const bGM = L::bGM();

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
            const uint2 gm = bGM[j];
            const uint32_t gj = gm.x & L::MASK_G;
            const float mj = __uint_as_float(gm.y);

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
            const uint2 gm = bGM[j];
            const uint32_t gj = gm.x & L::MASK_G;
            const float mj = __uint_as_float(gm.y);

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
    float* const step_e = reinterpret_cast<float*>(st_rev_s + 64);

    if (tid == 0) {
        int j = F->besti;
        if (F->ub >= 0x7F800000u || j < 0) {
            F->tile_ok = 0;
        } else {
            uint16_t syms[MAX_NSTEPS];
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
        const uint2* const src = buf_raw + ((size_t)p << L::P_SHIFT);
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
        L::bGM()[0] = make_uint2(g0, 0u);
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
            if (tid == 0) F->raw_truncated = 0;
            const bool need_pred = (!F->cur_all_fit && F->Kcur > 1);
            if (need_pred) {
                __syncthreads();
                if (tid == 0) F->pred_start_try = 0;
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
                    F->sel_cnt = nu;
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
        F->cur_tmul = (io.K >= 1024) ? 1.28f : ((io.K >= 256) ? 1.45f : 1.75f);
        uint32_t* p = io.pool + (size_t)blockIdx.x * (size_t)io.pool_words_per_blk;
        const int bt_rows = (io.nsteps > 2) ? io.nsteps : 2;
        F->bt_tile = p; p += (size_t)bt_rows * (size_t)io.K;
        // Ensure 8-byte alignment for uint2 / uint64_t regions
        if ((reinterpret_cast<uintptr_t>(p) & 7u) != 0u) p++;
        F->buf_raw_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * L::BUF_RAW_L);
        F->buf_uniq_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * BUF_UNIQ);
        F->tie_tmp_ptr = reinterpret_cast<unsigned long long*>(p); p += (size_t)(2 * L::HT_N_L);
        F->tie_out_ptr = p;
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

// --- Exact On-Stream Fallback Kernel (100% bit-identical to fitq2_viterbi.cu) ---

__device__ __forceinline__ uint32_t fb_coarse_eval_q(uint32_t x, int ph, int mode, int q) {
    const uint32_t A = x * D_K0[ph];
    if (mode == MODE_V16_TERN) {
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2 * q)) & 0x03030303u;
    } else {
        return (A >> (2 * q)) & 0x03030303u;
    }
}

__device__ __forceinline__ void fb_bitonic_sort_u64(uint64_t* keys, int m) {
    int P2 = 1;
    while (P2 < m) P2 <<= 1;
    for (int i = m + threadIdx.x; i < P2; i += NT_FB) keys[i] = ~0ull;
    __syncthreads();
    for (int k2 = 2; k2 <= P2; k2 <<= 1) {
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            for (int i = threadIdx.x; i < P2; i += NT_FB) {
                const int ix = i ^ j2;
                if (ix > i) {
                    const uint64_t a = keys[i], b = keys[ix];
                    if ((a > b) == ((i & k2) == 0)) {
                        keys[i] = b;
                        keys[ix] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ void fb_run_one_pass(
    const float* __restrict__ xb,
    uint32_t g0, bool has_end, uint32_t ge,
    int nsteps, int K, int roll_steps,
    const Fitq2V16Cfg& cfg,
    uint32_t* __restrict__ g_cost,
    uint32_t* __restrict__ g_tag,
    uint32_t* __restrict__ gl,
    uint16_t* __restrict__ gp,
#ifdef __HIP_PLATFORM_AMD__
    uint64_t* __restrict__ fb_cand64,
#endif
    uint32_t* __restrict__ st_rev_out,
    uint32_t* __restrict__ overlap_out,
    int* __restrict__ stat_out
) {
    const int tid = threadIdx.x;
    const int tab_stride = 16;

    extern __shared__ uint64_t fb_smem64[];
#ifdef __HIP_PLATFORM_AMD__
    uint64_t* keys     = fb_cand64;                                         // [4096] = 32 KB (global scratch)
    uint32_t* cand_u   = reinterpret_cast<uint32_t*>(keys + MAX_CAND);      // [4096] = 16 KB (global scratch)
    uint32_t* cand_tag = cand_u + MAX_CAND;                                 // [4096] = 16 KB (global scratch)
    uint32_t* bG       = reinterpret_cast<uint32_t*>(fb_smem64);            // [2048] = 8 KB (LDS)
#else
    uint64_t* keys     = fb_smem64;                                         // [4096] = 32 KB
    uint32_t* s32      = reinterpret_cast<uint32_t*>(keys + MAX_CAND);
    uint32_t* cand_u   = s32;                                               // [4096] = 16 KB
    uint32_t* cand_tag = cand_u + MAX_CAND;                                 // [4096] = 16 KB
    uint32_t* bG       = cand_tag + MAX_CAND;                               // [2048] = 8 KB
#endif
    float*    bM       = reinterpret_cast<float*>(bG + MAX_K);              // [2048] = 8 KB
    float*    tab_err  = bM + MAX_K;                                        // [16*16] = 1 KB
    uint32_t* hist     = reinterpret_cast<uint32_t*>(tab_err + 16 * 16);    // [256] = 1 KB
    uint32_t* s_red    = hist + 256;                                        // [256] = 1 KB
    uint32_t* s_red2   = s_red + NT_FB;                                     // [256] = 1 KB
    uint32_t* s_meta   = s_red2 + NT_FB;                                    // [16]  = 64 B

    const int LG = cfg.L - cfg.kS_c;
    const uint32_t maskL = (cfg.L == 32) ? 0xFFFFFFFFu : ((1u << cfg.L) - 1u);
    const uint32_t maskG = (LG == 32) ? 0xFFFFFFFFu : ((1u << LG) - 1u);
    const int nF = 1 << cfg.f_bits;

    if (tid == 0) {
        bG[0] = g0 & maskG;
        bM[0] = 0.0f;
        s_meta[0] = 1;
        *stat_out = 0;
    }
    __syncthreads();

    for (int t = 0; t < nsteps; ++t) {
        const int tx = (t + roll_steps) % nsteps;
        const int ph = tx & 3;

        if (tid <= cfg.max_c) {
            const int base_q = cfg.sc * tid;
            for (int v = 0; v < 16; ++v) {
                const float xv = xb[16 * tx + v];
                float best_e = V16_INF;
                for (int f = 0; f < nF; ++f) {
                    const float qv = (float)(base_q + cfg.delta * f);
                    const float d = xv - (qv - cfg.centre) * cfg.unit;
                    const float e = d * d;
                    if (e < best_e) best_e = e;
                }
                tab_err[v * tab_stride + tid] = best_e;
            }
        }
        __syncthreads();

        const int Kcur = (int)s_meta[0];
        int c_bits = 0;
        uint32_t forced_low = 0u;
        if (has_end) {
            const int rem = (nsteps - 1) - t;
            const int rem_bits = rem * cfg.kS_c;
            if (rem_bits < LG) {
                c_bits = LG - rem_bits;
                if (c_bits > cfg.kS_c) c_bits = cfg.kS_c;
                forced_low = (ge >> rem_bits) & ((1u << c_bits) - 1u);
            }
        }
        const int ns_bits = cfg.kS_c - c_bits;
        const int ns = 1 << ns_bits;
        const int N_trans = Kcur * ns;

        uint32_t local_min = 0xFFFFFFFFu;
        uint32_t local_max = 0u;
        for (int i = tid; i < N_trans; i += NT_FB) {
            const int slot = i >> ns_bits;
            const uint32_t si = (uint32_t)(i & (ns - 1));
            const uint32_t sym = (si << c_bits) | forced_low;
            const uint32_t s = ((bG[slot] << cfg.kS_c) | sym) & maskL;
            const uint32_t cw0 = fb_coarse_eval_q(s, ph, cfg.mode, 0);
            const uint32_t cw1 = fb_coarse_eval_q(s, ph, cfg.mode, 1);
            const uint32_t cw2 = fb_coarse_eval_q(s, ph, cfg.mode, 2);
            const uint32_t cw3 = fb_coarse_eval_q(s, ph, cfg.mode, 3);
            float step_e = tab_err[0 * tab_stride + (cw0 & 0xFFu)];
            step_e = __fadd_rn(step_e, tab_err[1  * tab_stride + ((cw0 >> 8)  & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[2  * tab_stride + ((cw0 >> 16) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[3  * tab_stride + ((cw0 >> 24) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[4  * tab_stride + (cw1 & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[5  * tab_stride + ((cw1 >> 8)  & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[6  * tab_stride + ((cw1 >> 16) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[7  * tab_stride + ((cw1 >> 24) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[8  * tab_stride + (cw2 & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[9  * tab_stride + ((cw2 >> 8)  & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[10 * tab_stride + ((cw2 >> 16) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[11 * tab_stride + ((cw2 >> 24) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[12 * tab_stride + (cw3 & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[13 * tab_stride + ((cw3 >> 8)  & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[14 * tab_stride + ((cw3 >> 16) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[15 * tab_stride + ((cw3 >> 24) & 0xFFu)]);
            const float cost = __fadd_rn(bM[slot], step_e);
            const uint32_t u = __float_as_uint(cost);
            g_cost[i] = u;
            g_tag[i] = ((uint32_t)slot << 12) | sym;
            if (u < local_min) local_min = u;
            if (u > local_max) local_max = u;
        }
        s_red[tid] = local_min;
        s_red2[tid] = local_max;
        __syncthreads();
        for (int off = NT_FB >> 1; off > 0; off >>= 1) {
            if (tid < off) {
                if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
            }
            __syncthreads();
        }

        const int K_over = (N_trans < MAX_CAND) ? N_trans : MAX_CAND;
        if (N_trans <= K_over) {
            for (int i = tid; i < N_trans; i += NT_FB) {
                cand_u[i] = g_cost[i];
                cand_tag[i] = g_tag[i];
            }
            if (tid == 0) s_meta[8] = (uint32_t)N_trans;
            __syncthreads();
        } else {
            if (tid == 0) {
                s_meta[3] = s_red[0];
                s_meta[4] = s_red2[0];
                s_meta[5] = (uint32_t)K_over;
            }
            __syncthreads();

            for (int pass = 0; pass < 4; ++pass) {
                const uint32_t lo = s_meta[3], hi = s_meta[4];
                if (lo >= hi) break;
                const uint32_t diff = hi - lo;
                const int hb = 31 - __clz(diff);
                const int sh = (hb > 7) ? (hb - 7) : 0;
                hist[tid] = 0;
                __syncthreads();
                for (int i = tid; i < N_trans; i += NT_FB) {
                    const uint32_t u = g_cost[i];
                    if (u >= lo && u <= hi) atomicAdd(&hist[(u - lo) >> sh], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t cum = 0;
                    const uint32_t need = s_meta[5];
                    int bstar = 255;
                    for (int bb = 0; bb < 256; ++bb) {
                        if (cum + hist[bb] >= need) { bstar = bb; break; }
                        cum += hist[bb];
                    }
                    const uint32_t new_lo = lo + ((uint32_t)bstar << sh);
                    const uint32_t span_m = (sh == 0) ? 0u : ((1u << sh) - 1u);
                    uint32_t new_hi = new_lo + span_m;
                    if (new_hi > hi) new_hi = hi;
                    s_meta[3] = new_lo; s_meta[4] = new_hi; s_meta[5] = need - cum;
                }
                __syncthreads();
            }

            const uint32_t u_th = s_meta[3];
            if (tid == 0) { s_meta[6] = 0; s_meta[7] = 0; }
            __syncthreads();

            for (int i = tid; i < N_trans; i += NT_FB) {
                const uint32_t u = g_cost[i];
                if (u < u_th) {
                    const uint32_t pos = atomicAdd(&s_meta[6], 1u);
                    if (pos < (uint32_t)K_over) { cand_u[pos] = u; cand_tag[pos] = g_tag[i]; }
                }
            }
            __syncthreads();
            const uint32_t n_lt = s_meta[6];
            if (n_lt < (uint32_t)K_over) {
                const uint32_t rem_tie = (uint32_t)K_over - n_lt;
                uint32_t s_lmin = 0xFFFFFFFFu, s_lmax = 0u;
                for (int i = tid; i < N_trans; i += NT_FB) {
                    if (g_cost[i] == u_th) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                        if (sv < s_lmin) s_lmin = sv;
                        if (sv > s_lmax) s_lmax = sv;
                    }
                }
                s_red[tid] = s_lmin; s_red2[tid] = s_lmax;
                __syncthreads();
                for (int off = NT_FB >> 1; off > 0; off >>= 1) {
                    if (tid < off) {
                        if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                        if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
                    }
                    __syncthreads();
                }
                if (tid == 0) { s_meta[11] = s_red[0]; s_meta[12] = s_red2[0]; s_meta[13] = rem_tie; }
                __syncthreads();
                for (int pass = 0; pass < 4; ++pass) {
                    const uint32_t lo = s_meta[11], hi = s_meta[12];
                    if (lo >= hi) break;
                    const uint32_t diff = hi - lo;
                    const int hb = 31 - __clz(diff);
                    const int sh = (hb > 7) ? (hb - 7) : 0;
                    hist[tid] = 0;
                    __syncthreads();
                    for (int i = tid; i < N_trans; i += NT_FB) {
                        if (g_cost[i] == u_th) {
                            const uint32_t tag = g_tag[i];
                            const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                            if (sv >= lo && sv <= hi) atomicAdd(&hist[(sv - lo) >> sh], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t cum = 0;
                        const uint32_t need = s_meta[13];
                        int bstar = 255;
                        for (int bb = 0; bb < 256; ++bb) {
                            if (cum + hist[bb] >= need) { bstar = bb; break; }
                            cum += hist[bb];
                        }
                        const uint32_t new_lo = lo + ((uint32_t)bstar << sh);
                        const uint32_t span_m = (sh == 0) ? 0u : ((1u << sh) - 1u);
                        const uint64_t nh64 = (uint64_t)new_lo + (uint64_t)span_m;
                        const uint32_t new_hi = (nh64 > (uint64_t)hi) ? hi : (uint32_t)nh64;
                        s_meta[11] = new_lo; s_meta[12] = new_hi; s_meta[13] = need - cum;
                    }
                    __syncthreads();
                }
                const uint32_t s_th = s_meta[11];
                for (int i = tid; i < N_trans; i += NT_FB) {
                    if (g_cost[i] == u_th) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                        if (sv < s_th) {
                            const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                            if (pos < rem_tie) { cand_u[n_lt + pos] = u_th; cand_tag[n_lt + pos] = tag; }
                        }
                    }
                }
                __syncthreads();
                for (int i = tid; i < N_trans; i += NT_FB) {
                    if (g_cost[i] == u_th) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                        if (sv == s_th) {
                            const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                            if (pos < rem_tie) { cand_u[n_lt + pos] = u_th; cand_tag[n_lt + pos] = tag; }
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t tot = n_lt + s_meta[7];
                if (tot > (uint32_t)K_over) tot = (uint32_t)K_over;
                s_meta[8] = tot;
            }
            __syncthreads();
        }

        const int m = (int)s_meta[8];
        for (int i = tid; i < m; i += NT_FB) {
            const uint32_t tag = cand_tag[i];
            const int slot = (int)(tag >> 12);
            const uint32_t sym = tag & 0xFFFu;
            const uint32_t g = (((bG[slot] << cfg.kS_c) | sym) & maskL) & maskG;
            keys[i] = ((uint64_t)g << 13) | (uint64_t)i;
        }
        __syncthreads();
        fb_bitonic_sort_u64(keys, m);

        for (int i = tid; i < m; i += NT_FB) { g_cost[i] = 0xFFFFFFFFu; g_tag[i] = 0u; }
        __syncthreads();

        for (int i = tid; i < m; i += NT_FB) {
            const uint32_t gi = (uint32_t)(keys[i] >> 13);
            const bool is_head = (i == 0) || ((uint32_t)(keys[i - 1] >> 13) != gi);
            if (is_head) {
                int best_pos = i;
                const uint32_t idx0 = (uint32_t)(keys[i] & 0x1FFFu);
                uint32_t best_u = cand_u[idx0];
                const uint32_t tag0 = cand_tag[idx0];
                uint32_t best_s = ((bG[tag0 >> 12] << cfg.kS_c) | (tag0 & 0xFFFu)) & maskL;
                int j = i + 1;
                while (j < m && (uint32_t)(keys[j] >> 13) == gi) {
                    const uint32_t idxj = (uint32_t)(keys[j] & 0x1FFFu);
                    const uint32_t uj = cand_u[idxj];
                    if (uj <= best_u) {
                        const uint32_t tagj = cand_tag[idxj];
                        const uint32_t sj = ((bG[tagj >> 12] << cfg.kS_c) | (tagj & 0xFFFu)) & maskL;
                        if (uj < best_u || sj < best_s) {
                            best_u = uj; best_s = sj; best_pos = j;
                        }
                    }
                    ++j;
                }
                const uint32_t best_idx = (uint32_t)(keys[best_pos] & 0x1FFFu);
                g_cost[i] = best_u;
                g_tag[i] = best_idx;
            }
        }
        __syncthreads();

        for (int i = tid; i < m; i += NT_FB) {
            const uint32_t u_i = g_cost[i];
            if (u_i == 0xFFFFFFFFu) keys[i] = ~0ull;
            else keys[i] = ((uint64_t)u_i << 26) | ((uint64_t)i << 13) | (uint64_t)g_tag[i];
        }
        __syncthreads();
        fb_bitonic_sort_u64(keys, m);

        const int Knext = (m < K) ? m : K;
        for (int k = tid; k < Knext; k += NT_FB) {
            const uint64_t kv = keys[k];
            const uint32_t u = (uint32_t)(kv >> 26);
            const uint32_t idx = (uint32_t)(kv & 0x1FFFu);
            if (kv == ~0ull || u == 0xFFFFFFFFu) {
                g_cost[k] = 0xFFFFFFFFu; g_tag[k] = 0u;
            } else {
                const uint32_t tag = cand_tag[idx];
                const int slot = (int)(tag >> 12);
                const uint32_t sym = tag & 0xFFFu;
                const uint32_t s = ((bG[slot] << cfg.kS_c) | sym) & maskL;
                g_cost[k] = u; g_tag[k] = s;
                gl[t * K + k] = s;
                gp[t * K + k] = (uint16_t)slot;
            }
        }
        __syncthreads();

        if (tid == 0) s_meta[9] = 0;
        __syncthreads();
        for (int k = tid; k < Knext; k += NT_FB) {
            const uint32_t u = g_cost[k];
            if (u != 0xFFFFFFFFu) {
                bG[k] = g_tag[k] & maskG;
                bM[k] = __uint_as_float(u);
                atomicMax(&s_meta[9], (uint32_t)(k + 1));
            }
        }
        __syncthreads();
        if (tid == 0) s_meta[0] = s_meta[9];
        __syncthreads();
    }

    if (tid == 0) {
        if (s_meta[0] == 0) {
            *stat_out = -1;
        } else {
            int cur = 0;
            for (int t = nsteps - 1; t >= 0; --t) {
                st_rev_out[t] = gl[t * K + cur];
                cur = (int)gp[t * K + cur];
            }
            if (has_end && ((st_rev_out[nsteps - 1] & maskG) != (ge & maskG))) {
                *stat_out = -2;
            }
            if (overlap_out != nullptr) {
                const int mid_step = (nsteps / 2) - 1;
                *overlap_out = st_rev_out[mid_step] & maskG;
            }
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(NT_FB) fitq2_v16_fallback_kernel(
    const V16_GRID_CONST Fitq2V16Cfg cfg,
    const V16_GRID_CONST V16FastIO io,
    int all_fallback,
    int max_trans,
    int64_t fb_words_per_blk
) {
    const int tid = threadIdx.x;
    const int n_retry = all_fallback ? (io.B * io.n_starts) : io.retry_cnt[0];
    if (n_retry == 0) return;

    uint32_t* base = io.pool + (size_t)blockIdx.x * (size_t)fb_words_per_blk;
    uint32_t* g_cost = base; base += (size_t)max_trans;
    uint32_t* g_tag  = base; base += (size_t)max_trans;
    uint32_t* gl     = base; base += (size_t)io.nsteps * (size_t)io.K;
    uint16_t* gp     = reinterpret_cast<uint16_t*>(base);
#ifdef __HIP_PLATFORM_AMD__
    base += (size_t)(((size_t)io.nsteps * (size_t)io.K + 1u) / 2u);
    if ((reinterpret_cast<uintptr_t>(base) & 7u) != 0u) ++base;
    uint64_t* fb_cand64 = reinterpret_cast<uint64_t*>(base);
#endif

    __shared__ uint32_t sh_st_rev[MAX_NSTEPS];
    __shared__ uint32_t sh_ov;
    __shared__ int sh_stat;
    __shared__ int sh_nf;

    const int n_vals = io.nsteps * 16;
    const int nF = 1 << cfg.f_bits;

    for (int ri = blockIdx.x; ri < n_retry; ri += gridDim.x) {
        const int tk = all_fallback ? ri : io.retry_tasks[ri];
        const int b = tk / io.n_starts;
        const int s_idx = tk - b * io.n_starts;
        const int roll0 = io.rolls[s_idx];
        const int roll1 = (roll0 + io.nsteps / 2) % io.nsteps;
        const float* const xb = io.X + (size_t)b * (size_t)n_vals;

        if (tid == 0) sh_nf = 0;
        __syncthreads();
        for (int i = tid; i < n_vals; i += NT_FB) {
            if (!isfinite(xb[i])) atomicOr(&sh_nf, 1);
        }
        __syncthreads();
        if (sh_nf) {
            if (io.n_starts == 1) {
                for (int t = tid; t < io.nsteps; t += NT_FB) io.states_out[(size_t)b * io.nsteps + t] = 0;
                if (tid == 0) io.status_out[b] = -999999;
            } else if (tid == 0) {
                io.cand_stat[tk] = -999999;
                io.cand_mse[tk] = V16_INF;
            }
            __syncthreads();
            continue;
        }

        // Pass 1
        fb_run_one_pass(xb, 0u, false, 0u, io.nsteps, io.K, roll1, cfg,
                        g_cost, g_tag, gl, gp,
#ifdef __HIP_PLATFORM_AMD__
                        fb_cand64,
#endif
                        sh_st_rev, &sh_ov, &sh_stat);
        const int p1_stat = sh_stat;
        __syncthreads();
        // Pass 2
        if (p1_stat == 0) {
            fb_run_one_pass(xb, sh_ov, true, sh_ov, io.nsteps, io.K, roll0, cfg,
                            g_cost, g_tag, gl, gp,
#ifdef __HIP_PLATFORM_AMD__
                            fb_cand64,
#endif
                            sh_st_rev, nullptr, &sh_stat);
        }

        if (tid == 0) {
            if (sh_stat != 0) {
                if (io.n_starts == 1) {
                    io.status_out[b] = sh_stat;
                    for (int t = 0; t < io.nsteps; ++t) io.states_out[(size_t)b * io.nsteps + t] = 0;
                } else {
                    io.cand_stat[tk] = sh_stat;
                    io.cand_mse[tk] = V16_INF;
                }
            } else {
                double se = 0.0;
                for (int t = 0; t < io.nsteps; ++t) {
                    const int tx = (t + roll0) % io.nsteps;
                    const int ph = tx & 3;
                    uint32_t fpack = 0u;
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t cw = fb_coarse_eval_q(sh_st_rev[t], ph, cfg.mode, q);
                        for (int e = 0; e < 4; ++e) {
                            const int v = 4 * q + e;
                            const int cv = (int)((cw >> (8 * e)) & 0xFFu);
                            const float xv = xb[16 * tx + v];
                            float best_e = V16_INF;
                            int best_f = 0;
                            for (int f = 0; f < nF; ++f) {
                                const float qv = (float)(cfg.sc * cv + cfg.delta * f);
                                const float d = xv - (qv - cfg.centre) * cfg.unit;
                                const float err2 = d * d;
                                if (err2 < best_e) { best_e = err2; best_f = f; }
                            }
                            if (cfg.f_bits > 0 && v < 4) fpack |= ((uint32_t)best_f << (4 * v));
                            se += (double)best_e;
                        }
                    }
                    if (io.n_starts == 1) {
                        io.states_out[(size_t)b * io.nsteps + tx] =
                            (int64_t)((uint64_t)sh_st_rev[t] | ((uint64_t)fpack << 32));
                    } else {
                        io.cand_st[(size_t)tk * io.nsteps + tx] =
                            (int64_t)((uint64_t)sh_st_rev[t] | ((uint64_t)fpack << 32));
                    }
                }
                if (io.n_starts == 1) {
                    io.status_out[b] = 0;
                } else {
                    io.cand_mse[tk] = (float)(se / (double)n_vals);
                    io.cand_stat[tk] = 0;
                }
            }
        }
        __syncthreads();
    }
}

// --- Multi-start merge kernel (exact match to fitq2_viterbi.cu fitq2_merge_best_kernel) ---

__global__ void fitq2_v16_merge_starts_kernel(
    const int64_t* __restrict__ cand_st,    // [B * n_starts, nsteps]
    const float* __restrict__ cand_mse,     // [B * n_starts]
    const int* __restrict__ cand_stat,      // [B * n_starts]
    int B, int nsteps, int n_starts,
    int64_t* __restrict__ best_states,      // [B, nsteps]
    int* __restrict__ best_stat             // [B]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    int b_stat = cand_stat[b * n_starts + 0];
    float b_mse = (b_stat == 0) ? cand_mse[b * n_starts + 0] : V16_INF;
    int b_win = (b_stat == 0) ? 0 : -1;

    if (b_stat != -999999) {
        for (int s = 1; s < n_starts; ++s) {
            const int st = cand_stat[b * n_starts + s];
            const float mse = cand_mse[b * n_starts + s];
            if (st == -999999) {
                b_stat = -999999;
                b_win = -1;
                break;
            }
            const bool cand_ok = (st == 0);
            const bool best_ok = (b_stat == 0);
            if (cand_ok && (!best_ok || mse < b_mse)) {
                b_mse = mse;
                b_stat = 0;
                b_win = s;
            }
        }
    }

    best_stat[b] = b_stat;
    int64_t* const dst = best_states + (size_t)b * (size_t)nsteps;
    if (b_win >= 0 && b_stat == 0) {
        const int64_t* const src = cand_st + (size_t)(b * n_starts + b_win) * (size_t)nsteps;
        for (int t = 0; t < nsteps; ++t) dst[t] = src[t];
    } else {
        for (int t = 0; t < nsteps; ++t) dst[t] = 0;
    }
}

// --- Host Workspace & Dispatch ---

size_t fb_smem_bytes() {
#ifdef __HIP_PLATFORM_AMD__
    return (size_t)MAX_K * sizeof(uint32_t) * 2
         + (size_t)(16 * 16) * sizeof(float)
         + (size_t)(256 + 2 * NT_FB + 16) * sizeof(uint32_t);
#else
    return (size_t)MAX_CAND * sizeof(uint64_t)
         + (size_t)MAX_CAND * sizeof(uint32_t) * 2
         + (size_t)MAX_K * sizeof(uint32_t) * 2
         + (size_t)(16 * 16) * sizeof(float)
         + (size_t)(256 + 2 * NT_FB + 16) * sizeof(uint32_t);
#endif
}

struct V16Workspace {
    at::Tensor pool;
    at::Tensor meta;        // [2]: task_ctr, retry_cnt
    at::Tensor retry_tasks; // [B * n_starts]
    at::Tensor cand_st;     // [B * n_starts * nsteps]
    at::Tensor cand_mse;    // [B * n_starts]
    at::Tensor cand_stat;   // [B * n_starts]
    at::Tensor x_ldlq_buf;
    at::Tensor stat_tmp;
};

std::mutex g_v16_mu;
std::map<std::pair<int, uintptr_t>, V16Workspace> g_v16_ws;
std::map<int, int> g_v16_sm_count;
std::map<int, bool> g_v16_fb_configured;
std::map<std::pair<int, const void*>, int> g_v16_blks_per_sm;

int get_v16_blks_per_sm(int dev, const void* kptr, int nt, int smem_bytes, int fallback_blks) {
    std::lock_guard<std::mutex> lk(g_v16_mu);
    auto it = g_v16_blks_per_sm.find({dev, kptr});
    if (it != g_v16_blks_per_sm.end()) return it->second;
    int bpsm = 0;
#ifdef __HIP_PLATFORM_AMD__
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, kptr, nt, smem_bytes) != hipSuccess || bpsm < 1) {
        bpsm = fallback_blks;
    }
#else
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, kptr, nt, smem_bytes) != cudaSuccess || bpsm < 1) {
        bpsm = fallback_blks;
    }
#endif
    g_v16_blks_per_sm[{dev, kptr}] = bpsm;
    return bpsm;
}

int get_sm_count_and_init(int dev) {
    std::lock_guard<std::mutex> lk(g_v16_mu);
    auto it = g_v16_sm_count.find(dev);
    if (it != g_v16_sm_count.end() && g_v16_fb_configured[dev]) return it->second;
#ifdef __HIP_PLATFORM_AMD__
    int warp_size = 0;
    TORCH_CHECK(hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, dev) == hipSuccess);
    TORCH_CHECK(warp_size == 32,
                "fitq2_v16_fused: ROCm/HIP encoder requires Wave32 (warpSize == 32), got warpSize=",
                warp_size, " on device ", dev, " (CDNA Wave64 GPUs are not supported)");
    int max_smem = 0;
    TORCH_CHECK(hipDeviceGetAttribute(&max_smem, hipDeviceAttributeMaxSharedMemoryPerBlock, dev) == hipSuccess);
    int sm_cnt = 0;
    TORCH_CHECK(hipDeviceGetAttribute(&sm_cnt, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess);
    size_t need_smem = fb_smem_bytes();
    need_smem = std::max<size_t>(need_smem, (size_t)LayV16<2048, false, 256>::total);
    need_smem = std::max<size_t>(need_smem, (size_t)LayV16<2048, false, 512>::total);
    need_smem = std::max<size_t>(need_smem, (size_t)LayV16<512, true, 256>::total);
    need_smem = std::max<size_t>(need_smem, (size_t)LayV16<512, true, 512>::total);
    TORCH_CHECK((size_t)max_smem >= need_smem,
                "fitq2_v16_fused: required dynamic shared memory (", need_smem,
                " B) exceeds ROCm device ", dev, " LDS limit (", max_smem, " B)");
    g_v16_sm_count[dev] = sm_cnt;
    g_v16_fb_configured[dev] = true;
    return sm_cnt;
#else
    cudaDeviceProp prop{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    g_v16_sm_count[dev] = prop.multiProcessorCount;
    const size_t fb_sz = fb_smem_bytes();
    cudaError_t err = cudaFuncSetAttribute(
        fitq2_v16_fallback_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)fb_sz
    );
    TORCH_CHECK(err == cudaSuccess, "fitq2_v16_fused: cudaFuncSetAttribute(fallback) failed: ", cudaGetErrorString(err));
    const bool small_smem_sm = (prop.sharedMemPerMultiprocessor <= 114688);
    C10_CUDA_CHECK(cudaFuncSetAttribute(fitq2_v16_fused_kernel<2048, false, 256, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, LayV16<2048, false, 256>::total));
    C10_CUDA_CHECK(cudaFuncSetAttribute(fitq2_v16_fused_kernel<512, true, 256, 4>,   cudaFuncAttributeMaxDynamicSharedMemorySize, LayV16<512, true, 256>::total));
    C10_CUDA_CHECK(cudaFuncSetAttribute(fitq2_v16_fused_kernel<2048, false, 512, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, LayV16<2048, false, 512>::total));
    C10_CUDA_CHECK(cudaFuncSetAttribute(fitq2_v16_fused_kernel<512, true, 512, 2>,   cudaFuncAttributeMaxDynamicSharedMemorySize, LayV16<512, true, 512>::total));
    C10_CUDA_CHECK(cudaFuncSetAttribute(fitq2_v16_fused_kernel<2048, false, 256, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    C10_CUDA_CHECK(cudaFuncSetAttribute(fitq2_v16_fused_kernel<512, true, 256, 4>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    if (small_smem_sm) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(fitq2_v16_fused_kernel<2048, false, 512, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        C10_CUDA_CHECK(cudaFuncSetAttribute(fitq2_v16_fused_kernel<512, true, 512, 2>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    }
    g_v16_fb_configured[dev] = true;
    return prop.multiProcessorCount;
#endif
}

void clear_workspace() {
    std::lock_guard<std::mutex> lk(g_v16_mu);
    g_v16_ws.clear();
}

__global__ void fitq2_v16_ldlq_scale_in_kern(
    const float* __restrict__ X_raw,
    const float* __restrict__ s_row,
    float* __restrict__ x_scaled,
    int64_t total_elems,
    int64_t x_row_stride) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const int64_t r = idx >> 4;
    const int64_t c = idx & 15;
    x_scaled[idx] = X_raw[r * x_row_stride + c] / s_row[r];
}

__global__ void fitq2_v16_status_acc_kern(
    const int* __restrict__ stat,
    int B,
    int* __restrict__ status_acc) {
    const int b = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int st = stat[b];
    if (st != 0) {
        const int bit = (st == -999999) ? 1 : 2;
        atomicOr(status_acc, bit);
    }
}

__global__ void fitq2_v16_ldlq_decode_unscale_diff_kern(
    const int64_t* __restrict__ states,
    const float* __restrict__ X_raw,
    const float* __restrict__ s_row,
    float* __restrict__ out_dec,
    float* __restrict__ diff_out,
    const int* __restrict__ stat_in,
    int* __restrict__ status_acc,
    int64_t B,
    int mode,
    int sc,
    float centre,
    float unit,
    int64_t x_row_stride,
    int64_t dec_row_stride) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * 16) return;
    const int64_t r = idx;  // b * 16 + t
    if ((idx & 15) == 0 && status_acc != nullptr) {
        const int st = stat_in[idx >> 4];
        if (st != 0) atomicOr(status_acc, (st == -999999) ? 1 : 2);
    }
    const int ph = (int)(idx & 3);
    const float sr = s_row[r];
    const uint32_t sv = (uint32_t)((uint64_t)states[idx] & 0xFFFFFFFFull);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t cw = fb_coarse_eval_q(sv, ph, mode, q);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint8_t qv = (uint8_t)(sc * (int)((cw >> (8 * e)) & 0xFFu));
            const float qf = (((float)qv - centre) * unit) * sr;
            const int64_t col = 4 * q + e;
            if (out_dec != nullptr) out_dec[r * dec_row_stride + col] = qf;
            if (diff_out != nullptr) diff_out[r * 16 + col] = X_raw[r * x_row_stride + col] - qf;
        }
    }
}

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
    int* stat_out_ptr
) {
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(device);
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device);

    c10::cuda::CUDAGuard device_guard(device);
    const int dev = device.index();
    const int n_sms = get_sm_count_and_init(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    Fitq2V16Cfg cfg{};
    cfg.mode = (int)mode;
    cfg.V = (int)V;
    cfg.L = (int)L;
    cfg.kS_c = (int)kS_c;
    cfg.f_bits = (int)f_bits;
    cfg.sc = (int)sc;
    cfg.delta = (int)delta;
    cfg.max_c = (int)max_c;
    cfg.centre = (float)centre;
    cfg.unit = (float)unit;

    int rolls[4] = {0, 0, 0, 0};
    int n_starts = 0;
    for (int s = 0; s < (int)starts; ++s) {
        int r = ((s * (int)nsteps) / (int)starts) & ~3;
        r %= (int)nsteps;
        bool dup = false;
        for (int j = 0; j < n_starts; ++j) if (rolls[j] == r) dup = true;
        if (!dup) rolls[n_starts++] = r;
    }
    if (n_starts == 0) { rolls[0] = 0; n_starts = 1; }

    const bool fast_lin  = (mode == MODE_V16_LIN  && L == 32 && kS_c == 8  && f_bits == 0 && max_c <= 3 && K <= 2048);
    const bool fast_tern = (mode == MODE_V16_TERN && L == 32 && kS_c == 12 && f_bits == 0 && max_c <= 3 && K <= 512);
    const bool use_fast = fast_lin || fast_tern;

    const int64_t n_tasks = B * n_starts;
    const bool use_512 = (n_tasks <= 2LL * n_sms);
    int blks_per_sm = use_512 ? 2 : 4;
    if (fast_lin) {
        blks_per_sm = use_512
            ? get_v16_blks_per_sm(dev, reinterpret_cast<const void*>(fitq2_v16_fused_kernel<2048, false, 512, 2>), 512, LayV16<2048, false, 512>::total, 2)
            : get_v16_blks_per_sm(dev, reinterpret_cast<const void*>(fitq2_v16_fused_kernel<2048, false, 256, 4>), 256, LayV16<2048, false, 256>::total, 4);
    } else if (fast_tern) {
        blks_per_sm = use_512
            ? get_v16_blks_per_sm(dev, reinterpret_cast<const void*>(fitq2_v16_fused_kernel<512, true, 512, 2>), 512, LayV16<512, true, 512>::total, 2)
            : get_v16_blks_per_sm(dev, reinterpret_cast<const void*>(fitq2_v16_fused_kernel<512, true, 256, 4>), 256, LayV16<512, true, 256>::total, 4);
    }
    const int max_grid = n_sms * blks_per_sm;
    const int grid_fast = (int)std::min<int64_t>(n_tasks, max_grid);
    const int persistent = (n_tasks > grid_fast) ? 1 : 0;

    const int bt_rows = (nsteps > 2) ? (int)nsteps : 2;
    const int64_t buf_raw_words = fast_tern ? (2LL * NP * 1024) : (2LL * NP * 512);
    const int64_t fast_words_per_blk =
        (int64_t)bt_rows * K + 4
        + buf_raw_words + (int64_t)(2 * BUF_UNIQ + 3 * HT_N_MAX);

    const int64_t max_trans = K * (1LL << kS_c);
#ifdef __HIP_PLATFORM_AMD__
    const int64_t fb_words_per_blk = 2 * max_trans + nsteps * K + ((nsteps * K + 1) / 2) + 4 * MAX_CAND + 32;
#else
    const int64_t fb_words_per_blk = 2 * max_trans + nsteps * K + ((nsteps * K + 1) / 2) + 16;
#endif
    const int fb_grid = (int)std::min<int64_t>(n_tasks, use_fast ? 4 : std::min<int64_t>(n_sms, 32));
    const int64_t pool_words = std::max<int64_t>(
        use_fast ? ((int64_t)grid_fast * fast_words_per_blk) : 0,
        (int64_t)fb_grid * fb_words_per_blk
    );

    V16Workspace ws_local;
    {
        std::lock_guard<std::mutex> lk(g_v16_mu);
        V16Workspace& ws = g_v16_ws[{dev, reinterpret_cast<uintptr_t>(stream)}];
        auto ensure_1d = [](at::Tensor& t, int64_t n, const torch::TensorOptions& o) {
            if (!t.defined() || t.numel() < n) t = torch::empty({n}, o);
        };
        ensure_1d(ws.pool, pool_words, opts_i32);
        ensure_1d(ws.meta, 4, opts_i32);
        ensure_1d(ws.retry_tasks, n_tasks, opts_i32);
        if (n_starts > 1) {
            ensure_1d(ws.cand_st, n_tasks * nsteps, opts_i64);
            ensure_1d(ws.cand_mse, n_tasks, opts_f32);
            ensure_1d(ws.cand_stat, n_tasks, opts_i32);
        }
        ws_local = ws;
    }

    C10_CUDA_CHECK(cudaMemsetAsync(ws_local.meta.data_ptr<int32_t>(), 0, 2 * sizeof(int32_t), stream));

    V16FastIO io{};
    io.X = x_ptr;
    io.pool = reinterpret_cast<uint32_t*>(ws_local.pool.data_ptr<int32_t>());
    io.states_out = states_out_ptr;
    io.status_out = stat_out_ptr;
    io.cand_st = (n_starts > 1) ? ws_local.cand_st.data_ptr<int64_t>() : nullptr;
    io.cand_mse = (n_starts > 1) ? ws_local.cand_mse.data_ptr<float>() : nullptr;
    io.cand_stat = (n_starts > 1) ? ws_local.cand_stat.data_ptr<int32_t>() : nullptr;
    io.task_ctr = ws_local.meta.data_ptr<int32_t>();
    io.retry_cnt = ws_local.meta.data_ptr<int32_t>() + 1;
    io.retry_tasks = ws_local.retry_tasks.data_ptr<int32_t>();
    for (int i = 0; i < 4; ++i) io.rolls[i] = rolls[i];
    io.B = (int)B;
    io.nsteps = (int)nsteps;
    io.K = (int)K;
    io.n_starts = n_starts;
    io.persistent = persistent;
    io.pool_words_per_blk = fast_words_per_blk;

    if (fast_lin) {
        if (use_512) {
            fitq2_v16_fused_kernel<2048, false, 512, 2>
                <<<grid_fast, 512, LayV16<2048, false, 512>::total, stream>>>(cfg, io);
        } else {
            fitq2_v16_fused_kernel<2048, false, 256, 4>
                <<<grid_fast, 256, LayV16<2048, false, 256>::total, stream>>>(cfg, io);
        }
    } else if (fast_tern) {
        if (use_512) {
            fitq2_v16_fused_kernel<512, true, 512, 2>
                <<<grid_fast, 512, LayV16<512, true, 512>::total, stream>>>(cfg, io);
        } else {
            fitq2_v16_fused_kernel<512, true, 256, 4>
                <<<grid_fast, 256, LayV16<512, true, 256>::total, stream>>>(cfg, io);
        }
    }

    fitq2_v16_fallback_kernel
        <<<fb_grid, NT_FB, fb_smem_bytes(), stream>>>(
            cfg, io, use_fast ? 0 : 1, (int)max_trans, fb_words_per_blk
        );

    if (n_starts > 1) {
        const int m_blocks = ((int)B + 255) / 256;
        fitq2_v16_merge_starts_kernel<<<m_blocks, 256, 0, stream>>>(
            io.cand_st, io.cand_mse, io.cand_stat, (int)B, (int)nsteps, n_starts,
            states_out_ptr, stat_out_ptr
        );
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
    TORCH_CHECK(X.is_cuda(), "fitq2_v16_fused.encode_tiles: X must be a CUDA tensor");
    TORCH_CHECK(X.dtype() == torch::kFloat32, "fitq2_v16_fused.encode_tiles: X must be float32");
    TORCH_CHECK(X.dim() == 3, "fitq2_v16_fused.encode_tiles: X must be [B, nsteps, V]");
    X = X.contiguous();
    const int64_t B = X.size(0);
    const int64_t nsteps = X.size(1);
    TORCH_CHECK(V == 16 && X.size(2) == 16, "fitq2_v16_fused.encode_tiles: V must be 16");
    TORCH_CHECK(mode == MODE_V16_LIN || mode == MODE_V16_TERN,
                "fitq2_v16_fused.encode_tiles: mode must be MODE_V16_LIN (19) or MODE_V16_TERN (17)");
    TORCH_CHECK(nsteps >= 4 && nsteps <= MAX_NSTEPS && (nsteps % 4 == 0),
                "fitq2_v16_fused.encode_tiles: nsteps must be in 4..64 and a multiple of 4");
    TORCH_CHECK(K >= 1 && K <= MAX_K, "fitq2_v16_fused.encode_tiles: K must be in 1..2048");
    TORCH_CHECK(kS_c >= 1 && kS_c <= 12, "fitq2_v16_fused.encode_tiles: kS_c must be in 1..12");
    TORCH_CHECK(L >= kS_c && L <= 32, "fitq2_v16_fused.encode_tiles: L must be in kS_c..32");
    TORCH_CHECK(f_bits >= 0 && f_bits <= 4, "fitq2_v16_fused.encode_tiles: f_bits must be in 0..4");
    TORCH_CHECK(max_c >= 0 && max_c <= 15, "fitq2_v16_fused.encode_tiles: max_c must be in 0..15");
    TORCH_CHECK(starts == 1 || starts == 2 || starts == 4, "fitq2_v16_fused.encode_tiles: starts must be 1, 2, or 4");
    TORCH_CHECK(B <= ((int64_t)INT32_MAX - 65536LL) / starts,
                "fitq2_v16_fused.encode_tiles: B * starts exceeds int32 persistent work counter limit");

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());

    at::Tensor best_states = torch::empty({B, nsteps}, opts_i64);
    at::Tensor best_stat = torch::zeros({B}, opts_i32);
    if (B == 0) return {best_states, best_stat};

    encode_tiles_core(
        X.data_ptr<float>(), X.device(), B, nsteps, K, starts, mode, V, L, kS_c,
        f_bits, sc, delta, max_c, centre, unit,
        best_states.data_ptr<int64_t>(), best_stat.data_ptr<int32_t>());
    return {best_states, best_stat};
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
    TORCH_CHECK(X_raw.is_cuda() && X_raw.dtype() == torch::kFloat32 && X_raw.dim() == 2,
                "fitq2_v16_fused.encode_tiles_ldlq: X_raw must be CUDA float32 [M, 16]");
    TORCH_CHECK(X_raw.size(1) == 16 && (X_raw.size(0) % 16) == 0,
                "fitq2_v16_fused.encode_tiles_ldlq: X_raw must be [M, 16] with M % 16 == 0");
    TORCH_CHECK(V == 16 && L == 32 && f_bits == 0,
                "fitq2_v16_fused.encode_tiles_ldlq: requires V=16, L=32, f_bits=0");
    TORCH_CHECK(mode == MODE_V16_LIN || mode == MODE_V16_TERN,
                "fitq2_v16_fused.encode_tiles_ldlq: mode must be MODE_V16_LIN (19) or MODE_V16_TERN (17)");
    TORCH_CHECK(K >= 1 && K <= MAX_K, "fitq2_v16_fused.encode_tiles_ldlq: K must be in 1..2048");
    TORCH_CHECK(kS_c >= 1 && kS_c <= 12, "fitq2_v16_fused.encode_tiles_ldlq: kS_c must be in 1..12");
    TORCH_CHECK(max_c >= 0 && max_c <= 15, "fitq2_v16_fused.encode_tiles_ldlq: max_c must be in 0..15");
    TORCH_CHECK(starts == 1 || starts == 2 || starts == 4,
                "fitq2_v16_fused.encode_tiles_ldlq: starts must be 1, 2, or 4");

    const int64_t M = X_raw.size(0);
    const int64_t B = M >> 4;
    TORCH_CHECK(B <= ((int64_t)INT32_MAX - 65536LL) / starts,
                "fitq2_v16_fused.encode_tiles_ldlq: B * starts exceeds int32 persistent work counter limit");
    at::Tensor X_use = (X_raw.stride(1) == 1) ? X_raw : X_raw.contiguous();
    const int64_t x_row_stride = X_use.stride(0);

    at::Tensor sr = s_row.reshape({M});
    TORCH_CHECK(sr.is_cuda() && sr.device() == X_raw.device() && sr.dtype() == torch::kFloat32,
                "fitq2_v16_fused.encode_tiles_ldlq: s_row must be CUDA float32 [M] on same device");
    sr = sr.contiguous();

    float* out_dec_p = nullptr;
    int64_t dec_row_stride = 16;
    if (out_dec.has_value()) {
        TORCH_CHECK(out_dec->is_cuda() && out_dec->device() == X_raw.device() &&
                    out_dec->dtype() == torch::kFloat32 && out_dec->dim() == 2 &&
                    out_dec->size(0) == M && out_dec->size(1) == 16 && out_dec->stride(1) == 1,
                    "fitq2_v16_fused.encode_tiles_ldlq: out_dec must be CUDA float32 [M, 16] with stride(1)==1");
        out_dec_p = out_dec->data_ptr<float>();
        dec_row_stride = out_dec->stride(0);
    }
    float* diff_out_p = nullptr;
    if (diff_out.has_value()) {
        TORCH_CHECK(diff_out->is_cuda() && diff_out->device() == X_raw.device() &&
                    diff_out->dtype() == torch::kFloat32 && diff_out->is_contiguous() &&
                    diff_out->dim() == 2 && diff_out->size(0) == M && diff_out->size(1) == 16,
                    "fitq2_v16_fused.encode_tiles_ldlq: diff_out must be contiguous CUDA float32 [M, 16]");
        diff_out_p = diff_out->data_ptr<float>();
    }
    int* status_acc_p = nullptr;
    if (status_acc.has_value()) {
        TORCH_CHECK(status_acc->is_cuda() && status_acc->device() == X_raw.device() &&
                    status_acc->dtype() == torch::kInt32 && status_acc->numel() == 1 &&
                    status_acc->is_contiguous(),
                    "fitq2_v16_fused.encode_tiles_ldlq: status_acc must be CUDA int32[1]");
        status_acc_p = status_acc->data_ptr<int32_t>();
    }

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X_raw.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X_raw.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(X_raw.device());
    at::Tensor best_states = torch::empty({B, 16}, opts_i64);
    if (B == 0) {
        at::Tensor empty_stat = (status_acc_p != nullptr) ? *status_acc : torch::zeros({0}, opts_i32);
        return {best_states, empty_stat};
    }

    c10::cuda::CUDAGuard device_guard(X_raw.device());
    const int dev = X_raw.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    at::Tensor x_scaled_buf;
    at::Tensor stat_buf;
    {
        std::lock_guard<std::mutex> lk(g_v16_mu);
        V16Workspace& ws = g_v16_ws[{dev, reinterpret_cast<uintptr_t>(stream)}];
        if (!ws.x_ldlq_buf.defined() || ws.x_ldlq_buf.numel() < B * 256) {
            ws.x_ldlq_buf = torch::empty({B * 256}, opts_f32);
        }
        x_scaled_buf = ws.x_ldlq_buf;
        if (status_acc_p != nullptr) {
            if (!ws.stat_tmp.defined() || ws.stat_tmp.numel() < B) {
                ws.stat_tmp = torch::empty({B}, opts_i32);
            }
            stat_buf = ws.stat_tmp;
        }
    }
    at::Tensor status_ret = (status_acc_p != nullptr) ? *status_acc : torch::zeros({B}, opts_i32);
    int* stat_write_p = (status_acc_p != nullptr) ? stat_buf.data_ptr<int32_t>() : status_ret.data_ptr<int32_t>();

    const int64_t total_elems = B * 256;
    const int io_grid = (int)((total_elems + 255) / 256);
    fitq2_v16_ldlq_scale_in_kern<<<io_grid, 256, 0, stream>>>(
        X_use.data_ptr<float>(), sr.data_ptr<float>(), x_scaled_buf.data_ptr<float>(),
        total_elems, x_row_stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    encode_tiles_core(
        x_scaled_buf.data_ptr<float>(), X_raw.device(), B, 16, K, starts, mode, V, L, kS_c,
        f_bits, sc, delta, max_c, centre, unit,
        best_states.data_ptr<int64_t>(), stat_write_p);

    if (out_dec_p != nullptr || diff_out_p != nullptr) {
        const int d_grid = (int)((B * 16 + 255) / 256);
        fitq2_v16_ldlq_decode_unscale_diff_kern<<<d_grid, 256, 0, stream>>>(
            best_states.data_ptr<int64_t>(), X_use.data_ptr<float>(), sr.data_ptr<float>(),
            out_dec_p, diff_out_p, stat_write_p, status_acc_p, B, (int)mode, (int)sc, (float)centre, (float)unit,
            x_row_stride, dec_row_stride);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (status_acc_p != nullptr) {
        const int s_grid = (int)((B + 255) / 256);
        fitq2_v16_status_acc_kern<<<s_grid, 256, 0, stream>>>(stat_write_p, (int)B, status_acc_p);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {best_states, status_ret};
}

} // namespace

#ifdef V16_PROF_PHASES
std::vector<int64_t> get_and_reset_prof() {
    unsigned long long h[16] = {0};
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    C10_CUDA_CHECK(cudaMemcpyFromSymbol(h, g_v16_prof, sizeof(h)));
    unsigned long long z[16] = {0};
    C10_CUDA_CHECK(cudaMemcpyToSymbol(g_v16_prof, z, sizeof(z)));
    std::vector<int64_t> out(16);
    for (int i = 0; i < 16; ++i) out[i] = (int64_t)h[i];
    return out;
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode_tiles", &encode_tiles, "FITQ 2.0-dev Family A (V=16) fused persistent Viterbi encoder");
    m.def("encode_tiles_ldlq", &encode_tiles_ldlq,
          "Fused row-major 16x16 LDLQ scale/encode/dequant/diff FITQ 2.0-dev V=16 encoder",
          py::arg("X_raw"), py::arg("s_row"), py::arg("K"), py::arg("starts"),
          py::arg("mode"), py::arg("V"), py::arg("L"), py::arg("kS_c"),
          py::arg("f_bits"), py::arg("sc"), py::arg("delta"), py::arg("max_c"),
          py::arg("centre"), py::arg("unit"),
          py::arg("out_dec") = c10::nullopt, py::arg("diff_out") = c10::nullopt,
          py::arg("status_acc") = c10::nullopt);
    m.def("clear_workspace", &clear_workspace, "Release cached device workspace buffers");
#ifdef V16_PROF_PHASES
    m.def("get_and_reset_prof", &get_and_reset_prof, "Read and zero internal phase cycle counters");
#endif
}
