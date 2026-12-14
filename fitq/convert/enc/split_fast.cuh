// SPDX-License-Identifier: Apache-2.0
//
// SM120 folded bimodal DP4A fast path for
// FITQ Q2 / Q3 split-trellis encoders (n = 64, K <= 2048, f_bits in {0, 1}).
//
// Key architectural features:
// - <= 32,768 B SMEM -> 3 active CTAs/SM on 99 KiB SMEM GPUs (NT = 320, 10 warps).
// - Zero-multiply inner loop: precomputes ro_sc (sym*K0p[, sym*K1p]) and parent hi once.
// - Generalized 1-instruction DP4A screen for BOTH 2-bit and 3-bit:
//     * Q2 (0..30): S = 4 -> 4c in 0..120; Q3 (0..45): S = 2 -> 2c in 0..90.
//     * 2-bit (BIMODAL=false): SWAR signed diff d = (S*c - q) in [-127, +120], 1 dp4a.s32.s32.
//     * 3-bit (BIMODAL=true):  SWAR folded bimodal |S*c - q| - r in [-127, +127], 1 dp4a.s32.s32.
//     * 100% sound per-T exact slack_v over {c : tab_err[v][c] <= e_lim_v} (zero false negatives).
// - SMEM-resident tab_err[4][CSTRIDE] for exact 2x-ILP flush_err4m_2x (3 LDS + 4 FADD, bit-exact).
// - 32-bin 8-warp 16-tap tree predict_T overlapped with ro/ro_sc/e0s scatter.
// - 16-partition pure-SMEM 32-bit native-atomic open-addressed dedup + exact tie-break fixup
//   + cold large-step & mate-ring fallbacks.
// - 512-bin bucket-sorted select_beam + pass-1 ancestor tracking + pruned exact 4-step close_tail.

#pragma once

namespace split_fast {

constexpr int NBIN_SEL = 512;

__device__ __forceinline__ uint32_t sf_lanemask_lt() {
  uint32_t r;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(r));
  return r;
}

__device__ __forceinline__ uint32_t sf_smem_off(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint4 sf_ld_smem_u4(uint32_t off) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(off));
  return v;
}

__device__ __forceinline__ void sf_st_smem_u32(uint32_t off, uint32_t val) {
  asm volatile("st.shared.u32 [%0], %1;" : : "r"(off), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t sf_bfind_u32(uint32_t x) {
  uint32_t r;
  asm("bfind.u32 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}

__device__ __forceinline__ bool sf_elect_one() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t pred;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(pred));
  return pred != 0u;
#else
  return (threadIdx.x & 31) == 0;
#endif
}

__device__ __forceinline__ void sf_smem_red_add_s32(int* p, int v) {
  const uint32_t off = sf_smem_off(p);
  asm volatile("red.shared.add.s32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
}

__device__ __forceinline__ int sf_smem_atomic_add_s32(int* p, int v) {
  const uint32_t off = sf_smem_off(p);
  int old;
  asm volatile("atom.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(off), "r"(v) : "memory");
  return old;
}

__device__ __forceinline__ uint32_t sf_smem_atomic_cas_u32(uint32_t* p, uint32_t cmp, uint32_t val) {
  const uint32_t off = sf_smem_off(p);
  uint32_t old;
  asm volatile("atom.shared.cas.b32 %0, [%1], %2, %3;"
               : "=r"(old) : "r"(off), "r"(cmp), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ void sf_smem_red_min_u32(uint32_t* p, uint32_t v) {
  const uint32_t off = sf_smem_off(p);
  asm volatile("red.shared.min.u32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
}

__device__ __forceinline__ void sf_smem_red_max_u32(uint32_t* p, uint32_t v) {
  const uint32_t off = sf_smem_off(p);
  asm volatile("red.shared.max.u32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
}

__device__ __forceinline__ int sf_dp4a_s8(uint32_t a, uint32_t b, int c) {
  int r;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

__device__ __forceinline__ int sf_hist_shift_512(uint32_t span) {
  const int b = 32 - __clz(span);
  return (b > 9) ? (b - 9) : 0;
}

template <typename T>
__device__ __forceinline__ void sf_warp_bitonic_sort32(T& val, int lane) {
  #pragma unroll
  for (int k2 = 2; k2 <= 32; k2 <<= 1) {
    const bool asc = (k2 == 32) ? true : ((lane & k2) == 0);
    #pragma unroll
    for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
      warp_bitonic_step(val, lane, j2, asc);
    }
  }
}

template <int QMODE>
struct RoScType;
template <>
struct RoScType<2> { using T = uint32_t; };
template <>
struct RoScType<3> { using T = uint2; };

template <int QMODE>
__device__ __forceinline__ uint32_t sf_coarse_from_ab(uint32_t r0, uint32_t r1) {
  const uint32_t h0 = (r0 >> 4) & 0x0F0F0F0Fu;
  uint32_t c = r0 - 15u * h0;
  if constexpr (QMODE == 3) {
    c += (r1 & 0x0F0F0F0Fu);
  }
  return c;
}

template <int QMODE, bool BIMODAL>
__device__ __forceinline__ int sf_dp4a_eval(
    uint32_t r0, uint32_t r1, uint32_t bias_minus_q, uint32_t bias_minus_r, int neg_thr) {
  const uint32_t c = sf_coarse_from_ab<QMODE>(r0, r1);
  const uint32_t w = (QMODE == 2) ? (c << 2) : (c << 1);
  const uint32_t u = w + bias_minus_q;  // per byte: w_v - q_v + 128 in [1, 248], bit 7 == (w_v >= q_v)
  uint32_t err_b;
  if constexpr (!BIMODAL) {
    err_b = u ^ 0x80808080u;
  } else {
    // SWAR folded bimodal signed error |w_v - q_v| - r_v in [-127, +127] directly from u (saves 1 LOP3):
    //   pos byte (u_7=1): sb=0, s1=0, m_lo=0x00 -> dm = u & 0x7F = |d_v|
    //   neg byte (u_7=0): sb=0x80, s1=1, m_lo=0x7F -> dm = (u & 0x7F) ^ 0x7F = |d_v| - 1
    const uint32_t sb = (~u) & 0x80808080u;
    const uint32_t s1 = sb >> 7;
    const uint32_t m_lo = sb - s1;
    const uint32_t dm = (u & 0x7F7F7F7Fu) ^ m_lo;
    err_b = (dm + s1 + bias_minus_r) ^ 0x80808080u;
  }
  return sf_dp4a_s8(err_b, err_b, neg_thr);
}

struct SplitFastIO {
  const float* x_in;
  const float* b_w;
  const float* comp;
  const float* srow;
  float* b_q_out;
  float* diff_out;
  int64_t* states_out;
  int* status_acc;
  int* meta;
  int* tile_ctr;
  int* retry;
  uint32_t* pool;
  int B;
  int K;
  int out_dim;
  int persistent;
};

template <int QMODE>
struct alignas(16) FixedSplitFast {
  static constexpr int CMAX = QTraits<QMODE>::CMAX;
  static constexpr int NC = QTraits<QMODE>::NC;
  static constexpr int CSTRIDE = (QMODE == 2) ? 32 : 48;

  // Per-CTA pointers (64 B)
  const float* x_tile;
  uint32_t* bt_tile;
  uint2* buf_raw_ptr;
  uint2* buf_uniq_ptr;
  unsigned long long* tie_tmp_ptr;
  uint32_t* tie_out_ptr;
  uint32_t* sel_dst_ptr;
  const uint32_t* sel_src_anc;

  // Per-step exact squared error table (512 B for Q2, 768 B for Q3)
  float tab_err[4][CSTRIDE];

  // 8-chunk e0s cutoff + per-lane minima
  float e0s_c8[8];
  float emin[4];
  float emin_other_rd[4];

  // Code constants & step geometry
  uint32_t K0[4], K1[4];
  uint32_t cur_K0p, cur_K0p8, cur_K1p, cur_K1p8;
  float cur_x0, cur_x1, cur_x2, cur_x3;
  float cur_unit, cur_centre, cur_tmul, cur_ptarget;
  int cur_sc, cur_delta, cur_nf, cur_f_bits;

  // Generalized DP4A screen parameters
  uint32_t dp_q_pack, dp_bias_minus_q, dp_r_pack, dp_bias_minus_r;
  float dp_A, dp_A_mul, dp_slack_sum;
  int dp4a_ok, dp_use;

  // Beam & predictor scalars
  unsigned long long cut;
  float emin0123, Mmin, Mspan, T;
  float D, base, T_lo, T_hi;
  float rho, cal, next_rho, next_cal, step_rho, step_cal;
  int attempt, Kcur, cnt, next, nraw;
  int eb, prev_acc, ecur, flag;
  int m_eb, besti, o_state, fail;
  int cur_ph, step_use_ring, cur_all_fit;
  int K, tile_b, sel_cnt, sel_anc_mode, sel_upd_cal;
  int pass_n_loop, pass_shift, pass_is2;
  int step_t, pred_start_try, tile_ok, p_ovf;
  int p_cnt[16];
  uint16_t p_pref[18];
  int has_tie, bad_nf, bad_x, p_large;
  unsigned umin, umax, umax_sel, ub;
};

template <int QMODE, int HT_N_V, int BUF_UNIQ_V, int NT>
struct LaySplitFast {
  static_assert(NT == 320, "SplitFast requires 10 warps (NT=320) for 256-thread subgroup barriers");
  static constexpr int KM = 2048;
  static constexpr uint32_t MASK_G = 0xFFFFFFu;
  static constexpr int NW = NT / 32;
  static constexpr int Q_PER_WARP = 96;
  static constexpr int HT_N = HT_N_V;
  static constexpr int NP = 16;
  static constexpr int P_CAP = 2048;
  static constexpr int M_MAX = 2 * NT;          // 640 -> RMAX_BATCH = 2
  static constexpr int BUF_RAW = NP * P_CAP;    // 32768
  static constexpr int BUF_UNIQ = BUF_UNIQ_V;   // 4480
  static constexpr int RMAX_SEL = (BUF_UNIQ + NT - 1) / NT;
  static constexpr int S_SCALE = (QMODE == 2) ? 4 : 2;
  static constexpr int CMAX = QTraits<QMODE>::CMAX;
  static constexpr int NC = QTraits<QMODE>::NC;
  static constexpr int CSTRIDE = (QMODE == 2) ? 32 : 48;
  using RoScT = typename RoScType<QMODE>::T;

  static_assert((HT_N & 3) == 0, "HT_N must be a multiple of 4 for uint4 zeroing");
  static_assert(HT_N > M_MAX, "HT_N must strictly exceed M_MAX");

  // Words (u32) sliced per CTA from unified workspace pool (all sub-regions 8-byte aligned):
  //   bt[60*K] + buf_raw[2*BUF_RAW] + buf_uniq[2*BUF_UNIQ] + tie_tmp[2*HT_N] + tie_out[HT_N] + x_tile[256]
  static constexpr int64_t pool_words_per_blk(int K) {
    return (int64_t)60 * (int64_t)K + (int64_t)(2 * BUF_RAW + 2 * BUF_UNIQ + 3 * HT_N + 256);
  }

  static constexpr int up(int o) { return (o + 15) & ~15; }
  static constexpr int o_bGM      = up((int)sizeof(FixedSplitFast<QMODE>));
  static constexpr int o_scratch  = up(o_bGM + KM * 8);

  // Overlay A + D (persists e0s / ro_sc / ro across eval <-> dedup retries)
  static constexpr int o_e0s      = o_scratch;                                    // 1024 B
  static constexpr int o_ro_sc    = o_e0s + 256 * 4;                              // 1040 B (Q2) / 2080 B (Q3)
  static constexpr int o_ro       = o_ro_sc + 260 * (int)sizeof(RoScT);           //  256 B
  static constexpr int o_after_ro = up(o_ro + 256);

  // Eval / Prepare transient (starts at o_after_ro)
  static constexpr int o_qlow     = o_after_ro;                                   // 3840 B
  static constexpr int o_pred_H   = o_qlow;                                       //  640 B (i32[160])
  static constexpr int o_c0_off   = o_pred_H + 160 * 4;                           //  256 B (u32[64])
  static constexpr int o_conv_h23 = o_c0_off + 64 * 4;                            // 1280 B (10x32 f32)
  static_assert(o_conv_h23 + 1280 <= o_qlow + NW * Q_PER_WARP * 4, "prep scratch must fit in qlow");
  static_assert(o_qlow + NW * Q_PER_WARP * 4 <= o_after_ro + HT_N * 8, "qlow must fit in overlay");

  // pure-SMEM hash table (preserves e0s/ro_sc/ro)
  static constexpr int o_ht_u     = o_after_ro;                                   // 4 * HT_N B
  static constexpr int o_ht_uc    = up(o_ht_u + HT_N * 4);                        // 4 * HT_N B
  static constexpr int sz_ad      = up(o_ht_uc + HT_N * 4) - o_scratch;

  // Cold mate-ring fallback size: ring[2048] (4096) + rhead[512] (2048) + nxt[2048] (4096) = 10240 B
  static constexpr int sz_ring    = up(o_after_ro + 10240) - o_scratch;

  // Overlay B (select_beam)
  static constexpr int o_new_bG   = o_scratch;                                    // 8192 B
  static constexpr int o_sel_jb   = o_new_bG + KM * 4;                            // 4096 B
  static constexpr int o_sel_off  = o_sel_jb + KM * 2;                            // 2048 B
  static constexpr int o_hist     = o_scratch;                                    // 2048 B
  static constexpr int o_edge     = o_hist + NBIN_SEL * 4;                        //  512 B
  static constexpr int o_wsum     = o_edge + 64 * 8;                              //   64 B
  static constexpr int sz_b       = up(o_sel_off + NBIN_SEL * 4) - o_scratch;

  static constexpr int sz_ovl_1   = (sz_ad > sz_b) ? sz_ad : sz_b;
  static constexpr int sz_ovl     = (sz_ovl_1 > sz_ring) ? sz_ovl_1 : sz_ring;
  static constexpr int total      = up(o_scratch + sz_ovl);
  static_assert(total <= 32768, "LaySplitFast must fit 3 active blocks/SM (<= 32,768 B) on 99 KiB SMEM GPUs");

  static __device__ __forceinline__ FixedSplitFast<QMODE>* F() { return reinterpret_cast<FixedSplitFast<QMODE>*>(g_split_smem); }
  static __device__ __forceinline__ uint2* bGM() { return reinterpret_cast<uint2*>(g_split_smem + o_bGM); }
  static __device__ __forceinline__ float* e0s() { return reinterpret_cast<float*>(g_split_smem + o_e0s); }
  static __device__ __forceinline__ RoScT* ro_sc() { return reinterpret_cast<RoScT*>(g_split_smem + o_ro_sc); }
  static __device__ __forceinline__ uint8_t* ro() { return reinterpret_cast<uint8_t*>(g_split_smem + o_ro); }
  static __device__ __forceinline__ uint32_t* qlow_base() { return reinterpret_cast<uint32_t*>(g_split_smem + o_qlow); }
  static __device__ __forceinline__ int* pred_H() { return reinterpret_cast<int*>(g_split_smem + o_pred_H); }
  static __device__ __forceinline__ uint32_t* c0_off() { return reinterpret_cast<uint32_t*>(g_split_smem + o_c0_off); }
  static __device__ __forceinline__ float* conv_h23() { return reinterpret_cast<float*>(g_split_smem + o_conv_h23); }
  static __device__ __forceinline__ uint32_t* ht_u() { return reinterpret_cast<uint32_t*>(g_split_smem + o_ht_u); }
  static __device__ __forceinline__ uint32_t* ht_uc() { return reinterpret_cast<uint32_t*>(g_split_smem + o_ht_uc); }
  static __device__ __forceinline__ uint32_t* new_bG() { return reinterpret_cast<uint32_t*>(g_split_smem + o_new_bG); }
  static __device__ __forceinline__ uint16_t* sel_jb() { return reinterpret_cast<uint16_t*>(g_split_smem + o_sel_jb); }
  static __device__ __forceinline__ int* sel_off() { return reinterpret_cast<int*>(g_split_smem + o_sel_off); }
  static __device__ __forceinline__ int* hist() { return reinterpret_cast<int*>(g_split_smem + o_hist); }
  static __device__ __forceinline__ unsigned long long* edge_buf() { return reinterpret_cast<unsigned long long*>(g_split_smem + o_edge); }
  static __device__ __forceinline__ int* wsum() { return reinterpret_cast<int*>(g_split_smem + o_wsum); }
  static __device__ __forceinline__ unsigned long long* wbest() { return reinterpret_cast<unsigned long long*>(g_split_smem + o_scratch); }
};

// Exact per-T sound DP4A slack computed by one warp (32 lanes, zero extra __syncthreads).
// Guarantees: for every (c0..c3) with exact cost < T,
//   sum_v I_v(c_v) < __fadd_ru(__fmul_ru(__fsub_ru(T, M), dp_A_mul), dp_slack_sum).
template <int QMODE, bool BIMODAL>
__device__ __forceinline__ void sf_compute_dp_slack_warp(FixedSplitFast<QMODE>* const F, float T, int lane) {
  constexpr int CMAX = QTraits<QMODE>::CMAX;
  constexpr int S = (QMODE == 2) ? 4 : 2;
  if (!F->dp4a_ok || !(T < 1e12f)) {
    if (lane == 0) F->dp_use = 0;
    return;
  }
  const float dTM = __fsub_ru(T, F->Mmin);
  const float dTM_hi = __fmul_ru(dTM, 1.00001f);
  const float A = F->dp_A;
  const uint32_t q_pack = F->dp_q_pack;
  const uint32_t r_pack = F->dp_r_pack;

  float slack_sum = 0.0f;
  bool impossible = false;

  #pragma unroll
  for (int v = 0; v < 4; v++) {
    const float e_lim_v = __fsub_ru(dTM_hi, F->emin_other_rd[v]);
    const int qv = (int)((q_pack >> (8 * v)) & 0xFFu);
    const int rv = (int)((r_pack >> (8 * v)) & 0xFFu);
    float smax = -1e30f;

    if (lane <= CMAX) {
      const float ev = F->tab_err[v][lane];
      if (ev <= e_lim_v) {
        int d = S * lane - qv;
        if constexpr (BIMODAL) d = (d < 0 ? -d : d) - rv;
        const float Ic = (float)(d * d);
        smax = fmaxf(smax, __fsub_ru(Ic, __fmul_rd(A, ev)));
      }
    }
    if constexpr (CMAX >= 32) {
      const int c2 = lane + 32;
      if (c2 <= CMAX) {
        const float ev = F->tab_err[v][c2];
        if (ev <= e_lim_v) {
          int d = S * c2 - qv;
          if constexpr (BIMODAL) d = (d < 0 ? -d : d) - rv;
          const float Ic = (float)(d * d);
          smax = fmaxf(smax, __fsub_ru(Ic, __fmul_rd(A, ev)));
        }
      }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      smax = fmaxf(smax, __shfl_xor_sync(FULL, smax, off));
    }
    if (smax < -1e20f) {
      impossible = true;
    } else {
      slack_sum = __fadd_ru(slack_sum, smax);
    }
  }
  if (lane == 0) {
    F->dp_slack_sum = impossible ? -1e30f : slack_sum;
    F->dp_use = 1;
  }
}

// Clamped neg_thr = -thr_j in [-100000, +1] so that:
//   dp4a_s8(err_b, err_b, neg_thr) < 0  <==>  sum_v I_v(c_v) < thr_j
// with zero 32-bit signed overflow (max sum_v I_v <= 4 * 127^2 = 64516 < 100000).
__device__ __forceinline__ int sf_dp4a_neg_thr(
    float T, float M, bool use_dp4a, float dp_A_mul, float dp_slack_sum) {
  if (!use_dp4a) return -100000;
  if (dp_slack_sum < -1e20f) return 1;
  const float lim = __fadd_ru(__fmul_ru(__fsub_ru(T, M), dp_A_mul), dp_slack_sum);
  if (!(lim >= 0.0f)) return 1;
  if (lim >= 99998.0f) return -100000;
  int t = __float2int_ru(lim) + 1;
  if (t > 100000) t = 100000;
  return -t;
}

template <int QMODE, bool BIMODAL>
__device__ __forceinline__ void sf_conv32_finish(
    FixedSplitFast<QMODE>* const F, float q, float target, float D, int try_idx, int lane, bool init_eval) {
  float acc = q;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float y = __shfl_up_sync(FULL, acc, off);
    if (lane >= off) acc += y;
  }
  // Lane 0 uses exact c_c0_cnt (sum = 256 = 2^8); lanes 1..3 use c_n (sum = 256 for Q2, 4096 for Q3).
  // Total weight = Kcur * 2^8 * (2^8)^3 = Kcur * 2^32 (Q2) or Kcur * 2^8 * (2^12)^3 = Kcur * 2^44 (Q3).
  // Actual transition count = Kcur * 256 -> scale factor = 2^24 (Q2) or 2^36 (Q3).
  constexpr float THR_MUL = (QMODE == 2) ? 16777216.0f : 68719476736.0f;
  const float thr = target * THR_MUL;
  const unsigned hb = __ballot_sync(FULL, acc >= thr);
  const int k = hb ? (__ffs(hb) - 1) : 32;
  const float prev_acc = (k < 32) ? __shfl_sync(FULL, acc - q, k) : 0.0f;
  const float qk = (k < 32) ? __shfl_sync(FULL, q, k) : 0.0f;

  int done_T = 0;
  float T_out = QINF;
  if (lane == 0) {
    const float d = D / 32.0f;
    if (k >= 32 && try_idx < 11) {
      F->D = D * 8.0f; F->flag = 1;
    } else if (k < 8 && try_idx < 11) {
      F->D = (k < 1) ? (D * 0.125f) : ((float)(k + 2) * d * 1.55f); F->flag = 1;
    } else if (k >= 32 && F->T_hi >= QINF) {
      F->T = QINF; F->flag = 0; T_out = QINF;
    } else {
      const float base = F->base;
      const float frac = (k < 32 && qk > 0.0f) ? fminf(fmaxf((thr - prev_acc) / qk, 0.0f), 1.0f) : 1.0f;
      float T = (k >= 32) ? F->T_hi : (base + ((float)k + frac + 0.5f) * d);
      const float T_lo = F->T_lo, T_hi = F->T_hi;
      if (T_lo >= 0.0f && !(T > T_lo)) {
        if (T_hi < QINF) {
          const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
          T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_lo;
        } else {
          T = base + (T_lo - base) * 1.25f;
          if (!(T > T_lo)) T = __uint_as_float(__float_as_uint(T_lo) + 1u);
        }
      }
      if (T_hi < QINF && !(T < T_hi)) {
        if (T_lo >= 0.0f) {
          const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
          T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_hi;
        } else {
          T = base + (T_hi - base) * 0.75f;
          if (!(T < T_hi)) T = (T_hi > 0.0f) ? __uint_as_float(__float_as_uint(T_hi) - 1u) : T_hi;
        }
      }
      if ((T_lo >= 0.0f && !(T > T_lo)) || (T_hi < QINF && !(T < T_hi))) F->fail = 1;
      F->T = T; F->flag = 0; T_out = T;
      if (k < 32) F->D = fmaxf((float)(k + 2) * d * 1.55f, 1e-12f);
    }
    if (init_eval && !F->flag) {
      F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
      F->umin = 0x7F800000u; F->umax = 0u;
      done_T = 1;
    }
  }
  done_T = __shfl_sync(FULL, done_T, 0);
  if (done_T) {
    T_out = __shfl_sync(FULL, T_out, 0);
    sf_compute_dp_slack_warp<QMODE, BIMODAL>(F, T_out, lane);
  }
}

template <int QMODE, bool BIMODAL>
__device__ __forceinline__ void sf_warp_conv32_1w(
    FixedSplitFast<QMODE>* const F, const int* __restrict__ pred_H,
    float target, float D, int try_idx, int lane) {
  const float h0 = (float)pred_H[0 + lane];
  const float h1 = (float)pred_H[32 + lane];
  const float h2 = (float)pred_H[64 + lane];
  const float h3 = (float)pred_H[96 + lane];
  float h01 = 0.0f, h23 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 32; i++) {
    const float a0 = __shfl_sync(FULL, h0, i);
    const float b1 = __shfl_sync(FULL, h1, (lane - i) & 31);
    const float a2 = __shfl_sync(FULL, h2, i);
    const float b3 = __shfl_sync(FULL, h3, (lane - i) & 31);
    if (lane >= i) { h01 = fmaf(a0, b1, h01); h23 = fmaf(a2, b3, h23); }
  }
  const float hm = (float)pred_H[128 + lane];
  float p = 0.0f;
  #pragma unroll
  for (int i = 0; i < 32; i++) {
    const float am = __shfl_sync(FULL, hm, i);
    const float b01 = __shfl_sync(FULL, h01, (lane - i) & 31);
    if (lane >= i) p = fmaf(am, b01, p);
  }
  float q = 0.0f;
  #pragma unroll
  for (int i = 0; i < 32; i++) {
    const float ap = __shfl_sync(FULL, p, i);
    const float b23 = __shfl_sync(FULL, h23, (lane - i) & 31);
    if (lane >= i) q = fmaf(ap, b23, q);
  }
  sf_conv32_finish<QMODE, BIMODAL>(F, q, target, D, try_idx, lane, true);
}

template <int QMODE, bool BIMODAL, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __noinline__ void predict_T32_split_fast() {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  constexpr int NC = L::NC;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  int* const pred_H = L::pred_H();
  const int ph = F->cur_ph;
  const float target = F->cur_ptarget;
  const int Kcur = F->Kcur;
  const uint2* const bGM = L::bGM();
  const float Mmin = F->Mmin;

  #pragma unroll 1
  for (int tr = F->pred_start_try; tr < 12; tr++) {
    const float D = fmaxf(F->D, 1e-12f);
    const float inv = 32.0f / D;
    if (!(inv < QINF)) {
      if (tid < 16) F->p_cnt[tid] = 0;
      if (tid == 0) {
        F->T = QINF; F->flag = 0;
        F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
        F->umin = 0x7F800000u; F->umax = 0u; F->dp_use = 0;
      }
      __syncthreads(); return;
    }
    if (tid < 160) pred_H[tid] = 0;
    if (tid < 16) F->p_cnt[tid] = 0;
    __syncthreads();

    if (tid < 4 * NC) {
      const int v = tid / NC;
      const int c = tid - v * NC;
      const float fa = (F->tab_err[v][c] - F->emin[v]) * inv;
      if (fa < 32.0f) {
        const int w = (v == 0)
            ? c0_cnt_q<QMODE>(ph, c)
            : (int)((QMODE == 2) ? __ldg(&c_n_q2[c]) : __ldg(&c_n_q3[c]));
        if (w > 0) sf_smem_red_add_s32(&pred_H[v * 32 + ((fa > 0.0f) ? (int)fa : 0)], w);
      }
    }
    if (Kcur >= 1024) {
      for (int s = tid; s < 512; s += NT) {
        const int j = s * 4;
        if (j < Kcur) {
          const float fa = (__uint_as_float(bGM[j].y) - Mmin) * inv;
          if (fa < 32.0f) sf_smem_red_add_s32(&pred_H[128 + ((fa > 0.0f) ? (int)fa : 0)], 4);
        }
      }
    } else {
      for (int j = tid; j < Kcur; j += NT) {
        const float fa = (__uint_as_float(bGM[j].y) - Mmin) * inv;
        if (fa < 32.0f) sf_smem_red_add_s32(&pred_H[128 + ((fa > 0.0f) ? (int)fa : 0)], 1);
      }
    }
    __syncthreads();
    if (wid == 0) sf_warp_conv32_1w<QMODE, BIMODAL>(F, pred_H, target, D, tr, lane);
    __syncthreads();
    if (!F->flag) return;
  }
  if (tid < 16) F->p_cnt[tid] = 0;
  if (tid == 0) {
    F->T = QINF;
    F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
    F->umin = 0x7F800000u; F->umax = 0u; F->dp_use = 0;
  }
  __syncthreads();
}

// Fast 3-sync prepare:
//   Phase 1: compute tab_err[4][NC] + per-lane emin + DP4A static params (q_pack, r_pack, A).
//   Phase 2: wid 0 bitonic-sorts c0 (31 or 46 entries) + prefix scan; warps 1..9 fill pred_H.
//   Phase 3: wid 0..1 scatter ro/ro_sc/e0s WHILE wid 2..9 run 8-warp conv32 + exact slack_sum(T).
template <int QMODE, bool BIMODAL, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __noinline__ void prepare_split_fast() {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  constexpr int CMAX = L::CMAX;
  constexpr int NC = L::NC;
  constexpr int S = L::S_SCALE;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int t = F->step_t, shift = F->pass_shift;
  int t_idx = t + shift;
  if (t_idx >= 64) t_idx -= 64;
  const int ph = t_idx & 3;
  const int Kcur = F->Kcur;
  const uint32_t K0p = F->K0[ph], K1p = F->K1[ph];
  const float* const xt = F->x_tile + 4 * t_idx;
  const float x0 = __ldg(&xt[0]), x1 = __ldg(&xt[1]), x2 = __ldg(&xt[2]), x3 = __ldg(&xt[3]);
  const float unit = F->cur_unit, centre = F->cur_centre;
  const int sc = F->cur_sc, delta = F->cur_delta, nf = F->cur_nf;
  const bool all_fit = (Kcur * 256 <= F->K);
  const bool do_pred = (!all_fit) && (Kcur > 1);
  const float ptarget = (float)F->K * F->cur_tmul * F->rho / F->cal;

  // Phase 0 + Phase 1: clear counters, compute tab_err[4][NC] and DP4A params in parallel
  if (do_pred && tid < 160) L::pred_H()[tid] = 0;
  if (tid < 16) F->p_cnt[tid] = 0;
  if (tid == 0) {
    F->cur_K0p = K0p; F->cur_K0p8 = K0p << 8;
    F->cur_K1p = K1p; F->cur_K1p8 = K1p << 8;
    F->cur_ph = ph; F->step_use_ring = 0; F->cur_all_fit = all_fit ? 1 : 0;
    F->cur_ptarget = ptarget;
    F->step_rho = F->rho; F->step_cal = F->cal;
    F->cur_x0 = x0; F->cur_x1 = x1; F->cur_x2 = x2; F->cur_x3 = x3;
    F->attempt = 0;
  }

  if (tid < 4 * NC) {
    const int v = tid / NC;
    const int c = tid - v * NC;
    const float xv = (v == 0) ? x0 : ((v == 1) ? x1 : ((v == 2) ? x2 : x3));
    float be = QINF;
    const int base_q = sc * c;
    #pragma unroll
    for (int f = 0; f < 2; f++) {
      if (f < nf) {
        const float d = fmaf(-((float)(base_q + delta * f) - centre), unit, xv);
        const float e = d * d;
        if (e < be) be = e;
      }
    }
    F->tab_err[v][c] = be;
  }

  if (tid == 256) {
    const float eff_u = unit * (float)sc;
    const float r_sc = BIMODAL ? (0.5f * (float)(S * delta) / (float)sc) : 0.0f;
    const int r_int = BIMODAL ? (int)rintf(r_sc) : 0;
    const bool ok = (eff_u > 1e-6f) && (!BIMODAL || (r_int >= 0 && r_int <= 127)) &&
                    isfinite(x0) && isfinite(x1) && isfinite(x2) && isfinite(x3);
    if (ok) {
      const float inv_eu = 1.0f / eff_u;
      const float mid_c = (centre - 0.5f * (float)(delta * (nf - 1))) / (float)sc;
      const float r_c = 0.5f * (float)(delta * (nf - 1)) / (float)sc;
      const float xv[4] = {x0, x1, x2, x3};
      uint32_t qp = 0u, rp = 0u;
      #pragma unroll
      for (int v = 0; v < 4; v++) {
        const float cd_mid = fmaf(xv[v], inv_eu, mid_c);
        int qv, rv;
        if constexpr (!BIMODAL) {
          qv = (int)rintf(fminf(fmaxf((float)S * cd_mid, 0.0f), (float)(S * CMAX)));
          rv = 0;
        } else {
          if (cd_mid < 0.0f) {
            // Only right well (cd_mid + r_c) can approach [0, CMAX]
            qv = (int)rintf(fminf(fmaxf((float)S * (cd_mid + r_c), 0.0f), 127.0f));
            rv = 0;
          } else if (cd_mid > (float)CMAX) {
            // Only left well (cd_mid - r_c) can approach [0, CMAX]
            qv = (int)rintf(fminf(fmaxf((float)S * (cd_mid - r_c), 0.0f), 127.0f));
            rv = 0;
          } else {
            qv = (int)rintf(fminf(fmaxf((float)S * cd_mid, 0.0f), 127.0f));
            rv = r_int;
          }
        }
        qp |= ((uint32_t)qv << (8 * v));
        rp |= ((uint32_t)rv << (8 * v));
      }
      const float A = ((float)(S * S) / (eff_u * eff_u)) * 1.0005f;
      F->dp_q_pack = qp;
      F->dp_bias_minus_q = 0x80808080u - qp;
      F->dp_r_pack = rp;
      F->dp_bias_minus_r = 0x80808080u - rp;
      F->dp_A = A;
      F->dp_A_mul = __fmul_ru(A, 1.00001f);
      F->dp4a_ok = 1;
    } else {
      F->dp4a_ok = 0;
    }
  }
  __syncthreads(); // Sync 1

  // Phase 2: wid 0..3 reduce emin[0..3] (wid 0 ALSO bitonic-sorts c0 and computes c0_off);
  //          wait — wid 0 sorts c0 while wid 1..3 reduce emin[1..3]!
  if (wid < 4) {
    const int v = wid;
    float e_lo = (lane <= CMAX) ? F->tab_err[v][lane] : QINF;
    float e_hi = (CMAX >= 32 && (lane + 32) <= CMAX) ? F->tab_err[v][lane + 32] : QINF;
    float em = fminf(e_lo, e_hi);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) em = fminf(em, __shfl_xor_sync(FULL, em, off));
    if (lane == 0) F->emin[v] = em;

    if (v == 0) {
      // Bitonic sort c0 by (tab_err[0][c0], c0) in registers and compute exclusive prefix of c0_cnt
      if constexpr (QMODE == 2) {
        unsigned long long ka = (lane <= CMAX)
            ? (((unsigned long long)__float_as_uint(e_lo) << 8) | (unsigned long long)lane)
            : ~0ull;
        sf_warp_bitonic_sort32<unsigned long long>(ka, lane);
        const int c0_a = (int)(ka & 0xFFu);
        const int cnt_a = (c0_a <= CMAX) ? c0_cnt_q<QMODE>(ph, c0_a) : 0;
        int inc = cnt_a;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int y = __shfl_up_sync(FULL, inc, off);
          if (lane >= off) inc += y;
        }
        if (c0_a <= CMAX) L::c0_off()[c0_a] = (uint32_t)(inc - cnt_a);
      } else {
        unsigned long long ka = (lane <= CMAX)
            ? (((unsigned long long)__float_as_uint(e_lo) << 8) | (unsigned long long)lane)
            : ~0ull;
        unsigned long long kb = (lane + 32 <= CMAX)
            ? (((unsigned long long)__float_as_uint(e_hi) << 8) | (unsigned long long)(lane + 32))
            : ~0ull;
        warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
        const int c0_a = (int)(ka & 0xFFu);
        const int c0_b = (int)(kb & 0xFFu);
        const int cnt_a = (c0_a <= CMAX) ? c0_cnt_q<QMODE>(ph, c0_a) : 0;
        const int cnt_b = (c0_b <= CMAX) ? c0_cnt_q<QMODE>(ph, c0_b) : 0;
        int inc_a = cnt_a, inc_b = cnt_b;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int ya = __shfl_up_sync(FULL, inc_a, off);
          const int yb = __shfl_up_sync(FULL, inc_b, off);
          if (lane >= off) { inc_a += ya; inc_b += yb; }
        }
        const int tot_a = __shfl_sync(FULL, inc_a, 31);
        if (c0_a <= CMAX) L::c0_off()[c0_a] = (uint32_t)(inc_a - cnt_a);
        if (c0_b <= CMAX) L::c0_off()[c0_b] = (uint32_t)(tot_a + inc_b - cnt_b);
      }
    }
  }
  __syncthreads(); // Sync 2

  // Phase 2b: emin scalars + pred_H fill (using exact emin[0..3])
  const float em0 = F->emin[0], em1 = F->emin[1], em2 = F->emin[2], em3 = F->emin[3];
  if (tid == 0) {
    const float emin = ((em0 + em1) + em2) + em3;
    F->emin0123 = emin;
    F->emin_other_rd[0] = __fadd_rd(__fadd_rd(em1, em2), em3);
    F->emin_other_rd[1] = __fadd_rd(__fadd_rd(em0, em2), em3);
    F->emin_other_rd[2] = __fadd_rd(__fadd_rd(em0, em1), em3);
    F->emin_other_rd[3] = __fadd_rd(__fadd_rd(em0, em1), em2);
    F->base = F->Mmin + emin;
    F->T = QINF; F->T_lo = -1.0f; F->T_hi = QINF; F->flag = 0;
  }

  const float D0 = fmaxf(F->D, 1e-12f);
  const float inv0 = 32.0f / D0;
  const bool run_pred0 = do_pred && (inv0 < QINF);
  if (run_pred0) {
    int* const pred_H = L::pred_H();
    if (tid < 4 * NC) {
      const int v = tid / NC;
      const int c = tid - v * NC;
      const float emv = (v == 0) ? em0 : ((v == 1) ? em1 : ((v == 2) ? em2 : em3));
      const float fa = (F->tab_err[v][c] - emv) * inv0;
      if (fa < 32.0f) {
        const int w = (v == 0)
            ? c0_cnt_q<QMODE>(ph, c)
            : (int)((QMODE == 2) ? __ldg(&c_n_q2[c]) : __ldg(&c_n_q3[c]));
        if (w > 0) sf_smem_red_add_s32(&pred_H[v * 32 + ((fa > 0.0f) ? (int)fa : 0)], w);
      }
    }
    const uint2* const bGM = L::bGM();
    const float Mmin = F->Mmin;
    if (Kcur >= 1024) {
      for (int s = tid; s < 512; s += NT) {
        const int j = s * 4;
        if (j < Kcur) {
          const float fa = (__uint_as_float(bGM[j].y) - Mmin) * inv0;
          if (fa < 32.0f) sf_smem_red_add_s32(&pred_H[128 + ((fa > 0.0f) ? (int)fa : 0)], 4);
        }
      }
    } else {
      for (int j = tid; j < Kcur; j += NT) {
        const float fa = (__uint_as_float(bGM[j].y) - Mmin) * inv0;
        if (fa < 32.0f) sf_smem_red_add_s32(&pred_H[128 + ((fa > 0.0f) ? (int)fa : 0)], 1);
      }
    }
  } else if (do_pred && tid == 0) {
    F->flag = 1;
  }
  __syncthreads(); // Sync 3

  // Phase 3: wid 0..1 scatter ro/ro_sc/e0s WHILE wid 2..9 run 8-warp 16-tap tree conv32 + slack_sum(T)
  if (wid < 2) {
    const uint32_t* const c0o = L::c0_off();
    #pragma unroll
    for (int s = 0; s < 4; s++) {
      const int sym = tid + s * 64;
      const int c0 = sym_c0_q<QMODE>(ph, sym);
      const int pos = (int)c0o[c0] + sym_rank_q<QMODE>(ph, sym);
      const float e0 = F->tab_err[0][c0];
      L::ro()[pos] = (uint8_t)sym;
      if constexpr (QMODE == 2) {
        L::ro_sc()[pos] = (uint32_t)sym * K0p;
      } else {
        L::ro_sc()[pos] = make_uint2((uint32_t)sym * K0p, (uint32_t)sym * K1p);
      }
      L::e0s()[pos] = e0;
      if ((pos & 31) == 0) F->e0s_c8[pos >> 5] = e0;
    }
  } else {
    if (run_pred0) {
      const int* const pred_H = L::pred_H();
      float* const cbuf = L::conv_h23();
      const int gw = wid - 2; // 0..7
      const bool is_23 = (gw >= 4);
      const int k0_1 = (gw & 3) * 8;
      const float ha = (float)pred_H[(is_23 ? 64 : 0) + lane];
      const float hb = (float)pred_H[(is_23 ? 96 : 32) + lane];
      float acc1 = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        const int i = k0_1 + k;
        const float a = __shfl_sync(FULL, ha, i);
        const float b = __shfl_sync(FULL, hb, (lane - i) & 31);
        if (lane >= i) acc1 = fmaf(a, b, acc1);
      }
      cbuf[(2 + gw) * 32 + lane] = acc1;
      asm volatile("bar.sync 2, 256;" ::: "memory");
      if (gw == 0) {
        cbuf[0 * 32 + lane] = (acc1 + cbuf[3 * 32 + lane]) + (cbuf[4 * 32 + lane] + cbuf[5 * 32 + lane]);
      } else if (gw == 4) {
        cbuf[1 * 32 + lane] = (acc1 + cbuf[7 * 32 + lane]) + (cbuf[8 * 32 + lane] + cbuf[9 * 32 + lane]);
      }
      asm volatile("bar.sync 2, 256;" ::: "memory");

      const float h01 = cbuf[0 * 32 + lane];
      const float hm = (float)pred_H[128 + lane];
      const int k0_2 = gw * 4;
      float acc2 = 0.0f;
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const int i = k0_2 + k;
        const float am = __shfl_sync(FULL, hm, i);
        const float b01 = __shfl_sync(FULL, h01, (lane - i) & 31);
        if (lane >= i) acc2 = fmaf(am, b01, acc2);
      }
      cbuf[(2 + gw) * 32 + lane] = acc2;
      asm volatile("bar.sync 2, 256;" ::: "memory");
      if (gw == 0) {
        const float s01 = acc2 + cbuf[3 * 32 + lane];
        const float s23 = cbuf[4 * 32 + lane] + cbuf[5 * 32 + lane];
        const float s45 = cbuf[6 * 32 + lane] + cbuf[7 * 32 + lane];
        const float s67 = cbuf[8 * 32 + lane] + cbuf[9 * 32 + lane];
        cbuf[0 * 32 + lane] = (s01 + s23) + (s45 + s67);
      }
      asm volatile("bar.sync 2, 256;" ::: "memory");

      const float p_full = cbuf[0 * 32 + lane];
      const float h23 = cbuf[1 * 32 + lane];
      float acc3 = 0.0f;
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const int i = k0_2 + k;
        const float ap = __shfl_sync(FULL, p_full, i);
        const float b23 = __shfl_sync(FULL, h23, (lane - i) & 31);
        if (lane >= i) acc3 = fmaf(ap, b23, acc3);
      }
      cbuf[(2 + gw) * 32 + lane] = acc3;
      asm volatile("bar.sync 2, 256;" ::: "memory");
      if (gw == 0) {
        const float s01 = acc3 + cbuf[3 * 32 + lane];
        const float s23 = cbuf[4 * 32 + lane] + cbuf[5 * 32 + lane];
        const float s45 = cbuf[6 * 32 + lane] + cbuf[7 * 32 + lane];
        const float s67 = cbuf[8 * 32 + lane] + cbuf[9 * 32 + lane];
        sf_conv32_finish<QMODE, BIMODAL>(F, (s01 + s23) + (s45 + s67), ptarget, D0, 0, lane, true);
      }
    } else if (wid == 2 && lane == 0) {
      F->cnt = 0; F->next = 0; F->nraw = 0; F->p_ovf = 0; F->ecur = 0;
      F->umin = 0x7F800000u; F->umax = 0u; F->dp_use = 0;
    }
  }
  __syncthreads(); // Sync 4
}

// 64-item 2x-ILP exact FP32 flush using SMEM tab_err (bit-exact to ref_beam.py).
template <int QMODE, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __noinline__ void flush_err4m_2x_split_fast(int q_off_words, int qn) {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  constexpr int P_CAP = L::P_CAP;
  FixedSplitFast<QMODE>* const F = L::F();
  const int lane = threadIdx.x & 31;
  const uint32_t K0p8 = F->cur_K0p8;
  const uint32_t K1p8 = F->cur_K1p8;
  const float T = F->T;
  uint2* const buf_raw = F->buf_raw_ptr;
  const uint2* const bGM = L::bGM();
  const uint32_t* const qbase = L::qlow_base() + q_off_words;

  const bool v0 = (lane < qn);
  const bool v1 = (lane + 32 < qn);
  if (!v0) return;

  const uint32_t qv0 = qbase[lane];
  const uint32_t qv1 = v1 ? qbase[lane + 32] : qv0;
  const uint32_t jb0 = qv0 >> 8, ki0 = qv0 & 0xFFu;
  const uint32_t jb1 = qv1 >> 8, ki1 = qv1 & 0xFFu;

  const uint2 gm0 = bGM[jb0];
  const uint2 gm1 = v1 ? bGM[jb1] : gm0;
  const float e0_0 = L::e0s()[ki0];
  const float e0_1 = v1 ? L::e0s()[ki1] : e0_0;
  const uint32_t sym0 = (uint32_t)L::ro()[ki0];
  const uint32_t sym1 = v1 ? (uint32_t)L::ro()[ki1] : sym0;

  const uint32_t g0 = gm0.x, g1 = gm1.x;
  const float M0 = __uint_as_float(gm0.y), M1 = __uint_as_float(gm1.y);

  uint32_t c0, c1;
  if constexpr (QMODE == 2) {
    const uint32_t sc0 = L::ro_sc()[ki0];
    const uint32_t sc1 = v1 ? L::ro_sc()[ki1] : sc0;
    c0 = sf_coarse_from_ab<2>(sc0 + g0 * K0p8, 0u);
    c1 = sf_coarse_from_ab<2>(sc1 + g1 * K0p8, 0u);
  } else {
    const uint2 sc0 = L::ro_sc()[ki0];
    const uint2 sc1 = v1 ? L::ro_sc()[ki1] : sc0;
    c0 = sf_coarse_from_ab<3>(sc0.x + g0 * K0p8, sc0.y + g0 * K1p8);
    c1 = sf_coarse_from_ab<3>(sc1.x + g1 * K0p8, sc1.y + g1 * K1p8);
  }

  const float s0_01 = __fadd_rn(e0_0, F->tab_err[1][(c0 >> 8) & 0xFFu]);
  const float s1_01 = __fadd_rn(e0_1, F->tab_err[1][(c1 >> 8) & 0xFFu]);
  const float s0_012 = __fadd_rn(s0_01, F->tab_err[2][(c0 >> 16) & 0xFFu]);
  const float s1_012 = __fadd_rn(s1_01, F->tab_err[2][(c1 >> 16) & 0xFFu]);
  const float cost0 = __fadd_rn(M0, __fadd_rn(s0_012, F->tab_err[3][c0 >> 24]));
  const float cost1 = __fadd_rn(M1, __fadd_rn(s1_012, F->tab_err[3][c1 >> 24]));

  const bool h0 = (cost0 < T);
  const bool h1 = v1 && (cost1 < T);

  uint32_t part0 = 0u, part1 = 0u;
  int idx0 = P_CAP, idx1 = P_CAP;
  if (h0) {
    const uint32_t u0 = ((g0 & 0xFFFFu) << 8) | sym0;
    part0 = (u0 * 0x9E3779B1u) >> 28;
    idx0 = sf_smem_atomic_add_s32(&F->p_cnt[part0], 1);
  }
  if (h1) {
    const uint32_t u1 = ((g1 & 0xFFFFu) << 8) | sym1;
    part1 = (u1 * 0x9E3779B1u) >> 28;
    idx1 = sf_smem_atomic_add_s32(&F->p_cnt[part1], 1);
  }
  if (idx0 < P_CAP) {
    buf_raw[((size_t)part0 << 11) + (size_t)idx0] = make_uint2(__float_as_uint(cost0), (jb0 << 8) | sym0);
  }
  if (idx1 < P_CAP) {
    buf_raw[((size_t)part1 << 11) + (size_t)idx1] = make_uint2(__float_as_uint(cost1), (jb1 << 8) | sym1);
  }
}

template <int QMODE, bool BIMODAL, int HT_N_V, int BUF_UNIQ_V, int NT, int NSP>
__device__ __noinline__ void eval_hits_split_fast() {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int Kcur = F->Kcur;
  const uint32_t K0p = F->cur_K0p, K0p8 = F->cur_K0p8;
  const uint32_t K1p = F->cur_K1p, K1p8 = F->cur_K1p8;
  const float T = F->T;
  const uint2* const bGM = L::bGM();

  if (Kcur == 1) {
    const uint2 gm0 = bGM[0];
    const float M0 = __uint_as_float(gm0.y);
    uint32_t l_min = 0x7F800000u, l_max = 0u;
    uint2* const buf_uniq = F->buf_uniq_ptr;
    if (tid < 256) {
      const uint32_t s = (uint32_t)tid;
      const uint32_t r0 = s * K0p + gm0.x * K0p8;
      const uint32_t r1 = (QMODE == 3) ? (s * K1p + gm0.x * K1p8) : 0u;
      const uint32_t c = sf_coarse_from_ab<QMODE>(r0, r1);
      const float se = __fadd_rn(
          __fadd_rn(__fadd_rn(F->tab_err[0][c & 0xFFu], F->tab_err[1][(c >> 8) & 0xFFu]),
                    F->tab_err[2][(c >> 16) & 0xFFu]),
          F->tab_err[3][c >> 24]);
      const float cost = __fadd_rn(M0, se);
      if (cost < T) {
        const int idx = sf_smem_atomic_add_s32(&F->cnt, 1);
        if (idx < BUF_UNIQ_V) {
          const uint32_t uc = __float_as_uint(cost);
          buf_uniq[idx] = make_uint2(uc, s);
          l_min = uc; l_max = uc;
        }
      }
    }
    __syncwarp(FULL);
    const uint32_t r_min = __reduce_min_sync(FULL, l_min);
    const uint32_t r_max = __reduce_max_sync(FULL, l_max);
    if (sf_elect_one() && r_max >= r_min) {
      sf_smem_red_min_u32(&F->umin, r_min);
      sf_smem_red_max_u32(&F->umax, r_max);
    }
    __syncthreads();
    if (tid == 0) { F->nraw = F->cnt; F->p_ovf = 0; F->p_large = 0; }
    __syncthreads();
    return;
  }

  const unsigned lt = sf_lanemask_lt();
  const uint32_t bias_minus_q = F->dp_bias_minus_q;
  const uint32_t bias_minus_r = F->dp_bias_minus_r;
  const float em1 = F->emin[1], em2 = F->emin[2], em3 = F->emin[3];
  const bool use_dp4a = (F->dp_use != 0) && (F->dp4a_ok != 0) && (T < 1e12f);
  const float dp_A_mul = F->dp_A_mul;
  const float dp_slack_sum = F->dp_slack_sum;
  const uint32_t ro_sc_off = sf_smem_off(L::ro_sc());
  uint32_t q0_off = sf_smem_off(L::qlow_base() + wid * L::Q_PER_WARP);
  asm("" : "+r"(q0_off));

  int qn0 = 0;

  const int nw = (Kcur + 31) >> 5;
  const int ns_p = (nw > NSP) ? NSP : nw;
  const int n_tasks = nw + ns_p;

  auto score4_q2 = [&](uint4 sc, uint32_t hi0, int neg_thr, uint32_t& hmask) __attribute__((always_inline)) {
    const int s0 = sf_dp4a_eval<2, BIMODAL>(sc.x + hi0, 0u, bias_minus_q, bias_minus_r, neg_thr);
    const int s1 = sf_dp4a_eval<2, BIMODAL>(sc.y + hi0, 0u, bias_minus_q, bias_minus_r, neg_thr);
    const int s2 = sf_dp4a_eval<2, BIMODAL>(sc.z + hi0, 0u, bias_minus_q, bias_minus_r, neg_thr);
    const int s3 = sf_dp4a_eval<2, BIMODAL>(sc.w + hi0, 0u, bias_minus_q, bias_minus_r, neg_thr);
    hmask = __funnelshift_l((uint32_t)s0, hmask, 1);
    hmask = __funnelshift_l((uint32_t)s1, hmask, 1);
    hmask = __funnelshift_l((uint32_t)s2, hmask, 1);
    hmask = __funnelshift_l((uint32_t)s3, hmask, 1);
  };

  auto score4_q3 = [&](uint4 sc01, uint4 sc23, uint32_t hi0, uint32_t hi1, int neg_thr, uint32_t& hmask) __attribute__((always_inline)) {
    const int s0 = sf_dp4a_eval<3, BIMODAL>(sc01.x + hi0, sc01.y + hi1, bias_minus_q, bias_minus_r, neg_thr);
    const int s1 = sf_dp4a_eval<3, BIMODAL>(sc01.z + hi0, sc01.w + hi1, bias_minus_q, bias_minus_r, neg_thr);
    const int s2 = sf_dp4a_eval<3, BIMODAL>(sc23.x + hi0, sc23.y + hi1, bias_minus_q, bias_minus_r, neg_thr);
    const int s3 = sf_dp4a_eval<3, BIMODAL>(sc23.z + hi0, sc23.w + hi1, bias_minus_q, bias_minus_r, neg_thr);
    hmask = __funnelshift_l((uint32_t)s0, hmask, 1);
    hmask = __funnelshift_l((uint32_t)s1, hmask, 1);
    hmask = __funnelshift_l((uint32_t)s2, hmask, 1);
    hmask = __funnelshift_l((uint32_t)s3, hmask, 1);
  };

  auto scan_n4 = [&](int k_start, int n_it, uint32_t hi0, uint32_t hi1, int neg_thr) __attribute__((always_inline)) -> uint32_t {
    uint32_t hmask = 0u;
    if constexpr (QMODE == 2) {
      uint32_t sc_off = ro_sc_off + ((uint32_t)k_start << 2);
      uint4 scA = sf_ld_smem_u4(sc_off);
      int rem = n_it;
      if (rem & 1) {
        sc_off += 16u;
        const uint4 scN = sf_ld_smem_u4(sc_off);
        score4_q2(scA, hi0, neg_thr, hmask);
        scA = scN;
        rem--;
      }
      #pragma unroll 1
      for (; rem > 0; rem -= 2) {
        const uint4 scB = sf_ld_smem_u4(sc_off + 16u);
        score4_q2(scA, hi0, neg_thr, hmask);
        sc_off += 32u;
        scA = sf_ld_smem_u4(sc_off);
        score4_q2(scB, hi0, neg_thr, hmask);
      }
    } else {
      uint32_t sc_off = ro_sc_off + ((uint32_t)k_start << 3);
      uint4 scA0 = sf_ld_smem_u4(sc_off);
      uint4 scA1 = sf_ld_smem_u4(sc_off + 16u);
      #pragma unroll 1
      for (int rem = n_it; rem > 0; rem--) {
        sc_off += 32u;
        uint4 scN0{}, scN1{};
        if (rem > 1) {
          scN0 = sf_ld_smem_u4(sc_off);
          scN1 = sf_ld_smem_u4(sc_off + 16u);
        }
        score4_q3(scA0, scA1, hi0, hi1, neg_thr, hmask);
        scA0 = scN0;
        scA1 = scN1;
      }
    }
    return hmask;
  };

  auto drain64 = [&](uint32_t h0, uint32_t h1, int k_base, uint32_t jb_sh) __attribute__((always_inline)) {
    uint32_t any_h = h0 | h1;
    unsigned m = __ballot_sync(FULL, any_h != 0u);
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
      const uint32_t pos = sf_bfind_u32(lsb);
      const uint32_t val = (base0 + (use0 ? 0u : 32u)) - pos;
      const uint32_t slot_b = q_wr_b + ((uint32_t)__popc(m & lt) << 2);
      if (act) sf_st_smem_u32(slot_b, val);
      const int cm = __popc(m);
      qn0 += cm;
      q_wr_b += (uint32_t)(cm << 2);
      if (qn0 >= 64) {
        flush_err4m_2x_split_fast<QMODE, HT_N_V, BUF_UNIQ_V, NT>(wid * L::Q_PER_WARP, 64);
        qn0 -= 64;
        if (lane < qn0) {
          uint32_t* const qb = L::qlow_base() + wid * L::Q_PER_WARP;
          qb[lane] = qb[64 + lane];
        }
        q_wr_b = q0_off + ((uint32_t)qn0 << 2);
      }
      m = __ballot_sync(FULL, any_h != 0u);
    }
  };

  #pragma unroll 1
  while (true) {
    int task = 0;
    if (sf_elect_one()) task = sf_smem_atomic_add_s32(&F->next, 1);
    task = __shfl_sync(FULL, task, 0);
    if (task >= n_tasks) break;

    int w_loc, half;
    if (task < ns_p * 2) { w_loc = task >> 1; half = task & 1; }
    else { w_loc = task - ns_p; half = -1; }

    const uint32_t j = (uint32_t)(w_loc * 32 + lane);
    const bool lane_act = ((int)j < Kcur);
    const uint2 gm = lane_act ? bGM[j] : make_uint2(0u, 0x7F800000u);
    const float mj = __uint_as_float(gm.y);
    const float mmin_w = __uint_as_float(__reduce_min_sync(FULL, gm.y));

    const float e0_lim = __fsub_ru(__fsub_ru(__fsub_ru(__fsub_ru(T, mmin_w), em3), em2), em1);
    const unsigned m8 = __ballot_sync(FULL, (lane < 8) && (F->e0s_c8[lane] <= e0_lim));
    if (!m8) continue;
    const int c = 31 - __clz(m8);
    const int k_lim = c * 32 + __popc(__ballot_sync(FULL, L::e0s()[c * 32 + lane] <= e0_lim));

    int k_beg, k_end;
    if (half < 0) {
      k_beg = 0; k_end = k_lim;
    } else if (k_lim <= 16) {
      if (half != 0) continue;
      k_beg = 0; k_end = k_lim;
    } else {
      const int k_mid = ((k_lim + 1) >> 1) & ~3;
      k_beg = (half == 0) ? 0 : k_mid;
      k_end = (half == 0) ? k_mid : k_lim;
    }

    const uint32_t jb_sh = j << 8;
    const uint32_t hi0 = lane_act ? (gm.x * K0p8) : 0u;
    const uint32_t hi1 = (QMODE == 3 && lane_act) ? (gm.x * K1p8) : 0u;
    const int neg_thr = lane_act ? sf_dp4a_neg_thr(T, mj, use_dp4a, dp_A_mul, dp_slack_sum) : 1;

    int kc = k_beg;
    #pragma unroll 1
    for (; kc + 64 <= k_end; kc += 64) {
      uint32_t h0 = 0u, h1 = 0u;
      if constexpr (QMODE == 2) {
        uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 2);
        uint4 scA = sf_ld_smem_u4(sc_off);
        #pragma unroll
        for (int it = 0; it < 4; it++) {
          const uint4 scB = sf_ld_smem_u4(sc_off + 16u);
          score4_q2(scA, hi0, neg_thr, h0);
          sc_off += 32u;
          scA = sf_ld_smem_u4(sc_off);
          score4_q2(scB, hi0, neg_thr, h0);
        }
        #pragma unroll
        for (int it = 0; it < 4; it++) {
          const uint4 scB = sf_ld_smem_u4(sc_off + 16u);
          score4_q2(scA, hi0, neg_thr, h1);
          sc_off += 32u;
          if (it < 3) scA = sf_ld_smem_u4(sc_off);
          score4_q2(scB, hi0, neg_thr, h1);
        }
      } else {
        uint32_t sc_off = ro_sc_off + ((uint32_t)kc << 3);
        uint4 scA0 = sf_ld_smem_u4(sc_off);
        uint4 scA1 = sf_ld_smem_u4(sc_off + 16u);
        #pragma unroll
        for (int it = 0; it < 8; it++) {
          sc_off += 32u;
          const uint4 scN0 = sf_ld_smem_u4(sc_off);
          const uint4 scN1 = sf_ld_smem_u4(sc_off + 16u);
          score4_q3(scA0, scA1, hi0, hi1, neg_thr, h0);
          scA0 = scN0; scA1 = scN1;
        }
        #pragma unroll
        for (int it = 0; it < 8; it++) {
          sc_off += 32u;
          uint4 scN0{}, scN1{};
          if (it < 7) {
            scN0 = sf_ld_smem_u4(sc_off);
            scN1 = sf_ld_smem_u4(sc_off + 16u);
          }
          score4_q3(scA0, scA1, hi0, hi1, neg_thr, h1);
          scA0 = scN0; scA1 = scN1;
        }
      }
      drain64(h0, h1, kc, jb_sh);
    }
    if (kc < k_end) {
      const int left = k_end - kc;
      const int nA = (left >= 32) ? 8 : ((left + 3) >> 2);
      const int nB = (left > 32) ? ((left - 32 + 3) >> 2) : 0;
      uint32_t h0 = scan_n4(kc, nA, hi0, hi1, neg_thr);
      if (left < 32) {
        h0 <<= (32 - 4 * nA);
        h0 &= ~(0xFFFFFFFFu >> left);
      }
      uint32_t h1 = 0u;
      if (nB > 0) {
        h1 = scan_n4(kc + 32, nB, hi0, hi1, neg_thr);
        h1 <<= (32 - 4 * nB);
        h1 &= ~(0xFFFFFFFFu >> (left - 32));
      }
      drain64(h0, h1, kc, jb_sh);
    }
  }

  if (qn0 > 0) flush_err4m_2x_split_fast<QMODE, HT_N_V, BUF_UNIQ_V, NT>(wid * L::Q_PER_WARP, qn0);
  __syncthreads();
  if (wid == 0) {
    const int c = (lane < L::NP) ? F->p_cnt[lane] : 0;
    const int ovf = __any_sync(FULL, c > L::P_CAP) ? 1 : 0;
    const int large = __any_sync(FULL, c > L::M_MAX) ? 1 : 0;
    int inc = c;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int y = __shfl_up_sync(FULL, inc, off);
      if (lane >= off) inc += y;
    }
    if (lane < L::NP) F->p_pref[lane] = (uint16_t)(inc - c);
    if (lane == L::NP - 1) F->p_pref[L::NP] = (uint16_t)inc;
    const int tot = __shfl_sync(FULL, inc, L::NP - 1);
    if (lane == 0) {
      F->nraw = tot;
      F->p_ovf = ovf;
      F->p_large = large;
    }
  }
  __syncthreads();
}

// Pure-SMEM deduplication with exact tie-break fixup.
template <int QMODE, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __noinline__ void dedup_smem_split_fast() {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  constexpr int NP = L::NP;
  constexpr int HT_N = L::HT_N;
  constexpr int M_MAX = L::M_MAX;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;
  const unsigned lt = sf_lanemask_lt();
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
  }

  const int my_pref_end = (lane < NP) ? (int)p_pref[lane + 1] : 0x3FFFFFFF;

  auto pick_batch = [&](int p_start, int& p_end, int& batch_n) __attribute__((always_inline)) {
    const int base_off = (int)p_pref[p_start];
    const int lim = base_off + M_MAX;
    const unsigned ok = __ballot_sync(FULL, (lane >= p_start) && (lane < NP) && (my_pref_end <= lim));
    if (!ok) { p_end = NP; batch_n = 0; return NP; }
    p_end = 32 - __clz(ok);
    batch_n = (int)p_pref[p_end] - base_off;
    return p_start;
  };

  auto load_batch2 = [&](int p_beg, int p_end, int batch_n, uint2& cl0, uint2& cl1, bool& v0, bool& v1) __attribute__((always_inline)) {
    const int base_off = (int)p_pref[p_beg];
    const int np_b = p_end - p_beg;
    const int e1 = (np_b > 1) ? (int)p_pref[p_beg + 1] : 0x7FFFFFFF;
    const int e2 = (np_b > 2) ? (int)p_pref[p_beg + 2] : 0x7FFFFFFF;
    const int e3 = (np_b > 3) ? (int)p_pref[p_beg + 3] : 0x7FFFFFFF;
    const int e4 = (np_b > 4) ? (int)p_pref[p_beg + 4] : 0x7FFFFFFF;
    auto resolve_load = [&](int g_off) __attribute__((always_inline)) -> uint2 {
      int pp;
      if (g_off < e1) pp = p_beg;
      else if (g_off < e2) pp = p_beg + 1;
      else if (g_off < e3) pp = p_beg + 2;
      else if (g_off < e4) pp = p_beg + 3;
      else {
        pp = p_beg + 4;
        while (pp + 1 < p_end && g_off >= (int)p_pref[pp + 1]) pp++;
      }
      return buf_raw[((size_t)pp << 11) + (size_t)(g_off - (int)p_pref[pp])];
    };
    v0 = (tid < batch_n);
    v1 = (tid + NT < batch_n);
    if (v0) cl0 = resolve_load(base_off + tid);
    if (v1) cl1 = resolve_load(base_off + tid + NT);
  };

  auto clear_ht = [&]() __attribute__((always_inline)) {
    uint4* const u4 = reinterpret_cast<uint4*>(ht_u);
    uint4* const c4 = reinterpret_cast<uint4*>(ht_uc);
    for (int i = tid; i < HT_N / 4; i += NT) {
      u4[i] = ones4;
      c4[i] = ones4;
    }
  };

  int p_end = 0, batch_n = 0;
  int p_cur = pick_batch(0, p_end, batch_n);
  if (p_cur >= NP || batch_n == 0) { __syncthreads(); return; }

  uint2 cl0{}, cl1{};
  bool v0 = false, v1 = false;
  load_batch2(p_cur, p_end, batch_n, cl0, cl1, v0, v1);
  clear_ht();
  __syncthreads();

  uint32_t l_min = 0x7F800000u, l_max = 0u;

  auto insert_u = [&](uint32_t uc, uint32_t u) __attribute__((always_inline)) -> uint32_t {
    uint32_t slot = __umulhi(u * 0x85EBCA6Bu, (uint32_t)HT_N);
    #pragma unroll 1
    while (true) {
      const uint32_t prev = sf_smem_atomic_cas_u32(&ht_u[slot], 0xFFFFFFFFu, u);
      if (prev == 0xFFFFFFFFu || prev == u) break;
      if (++slot == (uint32_t)HT_N) slot = 0u;
    }
    sf_smem_red_min_u32(&ht_uc[slot], uc);
    return slot;
  };

  #pragma unroll 1
  while (true) {
    const uint32_t u0 = v0 ? (((bGM[cl0.y >> 8].x & 0xFFFFu) << 8) | (cl0.y & 0xFFu)) : 0u;
    const uint32_t u1 = v1 ? (((bGM[cl1.y >> 8].x & 0xFFFFu) << 8) | (cl1.y & 0xFFu)) : 0u;
    const uint32_t s0 = v0 ? insert_u(cl0.x, u0) : 0u;
    const uint32_t s1 = v1 ? insert_u(cl1.x, u1) : 0u;
    __syncthreads();

    const bool m0 = v0 && (cl0.x == ht_uc[s0]);
    const bool m1 = v1 && (cl1.x == ht_uc[s1]);
    uint32_t p0 = 0xFFFFFFFFu, p1 = 0xFFFFFFFFu;
    if (m0) p0 = sf_smem_atomic_cas_u32(&ht_u[s0], u0, 0x80000000u);
    if (m1) p1 = sf_smem_atomic_cas_u32(&ht_u[s1], u1, 0x80000000u);
    const bool emit0 = m0 && (p0 == u0);
    const bool emit1 = m1 && (p1 == u1);
    const int local_tie = ((m0 && !emit0) || (m1 && !emit1)) ? 1 : 0;
    if (__any_sync(FULL, local_tie)) { if (sf_elect_one()) F->has_tie = 1; }

    const unsigned bm0 = __ballot_sync(FULL, emit0);
    const unsigned bm1 = __ballot_sync(FULL, emit1);
    const int n0 = __popc(bm0);
    const int w_tot = n0 + __popc(bm1);
    if (w_tot > 0) {
      int base = 0;
      if (sf_elect_one()) base = sf_smem_atomic_add_s32(&F->cnt, w_tot);
      base = __shfl_sync(FULL, base, 0);
      if (emit0) {
        const int out_i = base + __popc(bm0 & lt);
        if (out_i < BUF_UNIQ_V) {
          buf_uniq[out_i] = cl0;
          l_min = min(l_min, cl0.x);
          l_max = max(l_max, cl0.x);
        }
        ht_u[s0] = 0x80000000u | (uint32_t)out_i;
      }
      if (emit1) {
        const int out_i = base + n0 + __popc(bm1 & lt);
        if (out_i < BUF_UNIQ_V) {
          buf_uniq[out_i] = cl1;
          l_min = min(l_min, cl1.x);
          l_max = max(l_max, cl1.x);
        }
        ht_u[s1] = 0x80000000u | (uint32_t)out_i;
      }
    }
    __syncthreads();

    if (F->has_tie) {
      unsigned long long* const tie_tmp = F->tie_tmp_ptr;
      for (int s = tid; s < HT_N; s += NT) tie_tmp[s] = ~0ull;
      __syncthreads();
      auto tie_one = [&](const uint2& cl, uint32_t slot) __attribute__((always_inline)) {
        if (cl.x == ht_uc[slot]) {
          const uint32_t low = cl.y;
          const uint2 gm = bGM[low >> 8];
          const unsigned long long tk =
              ((unsigned long long)gm.y << 32) |
              ((unsigned long long)((gm.x >> 16) & 0xFFu) << 24) |
              (unsigned long long)low;
          atomicMin(&tie_tmp[slot], tk);
        }
      };
      if (v0) tie_one(cl0, s0);
      if (v1) tie_one(cl1, s1);
      __syncthreads();
      for (int s = tid; s < HT_N; s += NT) {
        const unsigned long long tk = tie_tmp[s];
        if (tk != ~0ull) {
          const int out_i = (int)(ht_u[s] & 0x7FFFFFFFu);
          if (out_i < BUF_UNIQ_V) buf_uniq[out_i].y = (uint32_t)(tk & 0x7FFFFull);
        }
      }
      if (tid == 0) F->has_tie = 0;
      __syncthreads();
    }

    if (p_end >= NP) break;
    int nxt_end = 0, nxt_n = 0;
    const int nxt_cur = pick_batch(p_end, nxt_end, nxt_n);
    if (nxt_cur >= NP || nxt_n == 0) break;
    load_batch2(nxt_cur, nxt_end, nxt_n, cl0, cl1, v0, v1);
    clear_ht();
    p_cur = nxt_cur; p_end = nxt_end; batch_n = nxt_n;
    __syncthreads();
  }

  const uint32_t r_min = __reduce_min_sync(FULL, l_min);
  const uint32_t r_max = __reduce_max_sync(FULL, l_max);
  if (sf_elect_one() && r_max >= r_min) {
    sf_smem_red_min_u32(&F->umin, r_min);
    sf_smem_red_max_u32(&F->umax, r_max);
  }
  __syncthreads();
}

template <int QMODE, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __noinline__ void dedup_large_step_split_fast() {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  constexpr int NP = L::NP;
  constexpr int HT_N = L::HT_N;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x;
  const unsigned lt = sf_lanemask_lt();
  const uint2* const bGM = L::bGM();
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
    const uint2* const src = buf_raw + ((size_t)p << 11);
    const int n_sub = (c <= 960) ? 1 : 2;
    const int c_u = ((c + NT - 1) / NT) * NT;

    for (int sub = 0; sub < n_sub; sub++) {
      uint4* const u4 = reinterpret_cast<uint4*>(ht_u);
      uint4* const c4 = reinterpret_cast<uint4*>(ht_uc);
      for (int i = tid; i < HT_N / 4; i += NT) { u4[i] = ones4; c4[i] = ones4; }
      if (tid == 0) F->has_tie = 0;
      __syncthreads();

      int local_ht_ovf = 0;
      for (int i = tid; i < c; i += NT) {
        const uint2 cl = src[i];
        const uint32_t low = cl.y;
        const uint32_t u = ((bGM[low >> 8].x & 0xFFFFu) << 8) | (low & 0xFFu);
        const uint32_t h = u * 0x85EBCA6Bu;
        if (n_sub > 1 && (int)(h >> 31) != sub) continue;
        uint32_t slot = __umulhi(h, (uint32_t)HT_N);
        int probes = 0;
        #pragma unroll 1
        while (true) {
          const uint32_t prev = sf_smem_atomic_cas_u32(&ht_u[slot], 0xFFFFFFFFu, u);
          if (prev == 0xFFFFFFFFu || prev == u) break;
          if (++probes >= HT_N) { local_ht_ovf = 1; break; }
          if (++slot == (uint32_t)HT_N) slot = 0u;
        }
        if (!local_ht_ovf) sf_smem_red_min_u32(&ht_uc[slot], cl.x);
      }
      if (__any_sync(FULL, local_ht_ovf)) { if (sf_elect_one()) F->tile_ok = 0; }
      __syncthreads();
      if (!F->tile_ok) return;

      int local_tie = 0;
      for (int i = tid; i < c_u; i += NT) {
        bool emit = false;
        uint32_t e_uc = 0u, e_low = 0u, e_slot = 0u;
        if (i < c) {
          const uint2 cl = src[i];
          const uint32_t low = cl.y;
          const uint32_t u = ((bGM[low >> 8].x & 0xFFFFu) << 8) | (low & 0xFFu);
          const uint32_t h = u * 0x85EBCA6Bu;
          if (n_sub == 1 || (int)(h >> 31) == sub) {
            uint32_t slot = __umulhi(h, (uint32_t)HT_N);
            #pragma unroll 1
            while ((ht_u[slot] & 0xFFFFFFu) != u) {
              if (++slot == (uint32_t)HT_N) slot = 0u;
            }
            if (cl.x == ht_uc[slot]) {
              const uint32_t prev = sf_smem_atomic_cas_u32(&ht_u[slot], u, 0x80000000u | u);
              if (prev == u) { emit = true; e_uc = cl.x; e_low = low; e_slot = slot; }
              else local_tie = 1;
            }
          }
        }
        const unsigned bm = __ballot_sync(FULL, emit);
        if (bm) {
          int base = 0;
          if (sf_elect_one()) base = sf_smem_atomic_add_s32(&F->cnt, __popc(bm));
          base = __shfl_sync(FULL, base, 0);
          if (emit) {
            const int out_i = base + __popc(bm & lt);
            if (out_i < BUF_UNIQ_V) {
              buf_uniq[out_i] = make_uint2(e_uc, e_low);
              l_min = min(l_min, e_uc);
              l_max = max(l_max, e_uc);
            }
            tie_out[e_slot] = (uint32_t)out_i;
          }
        }
      }
      if (__any_sync(FULL, local_tie)) { if (sf_elect_one()) F->has_tie = 1; }
      __syncthreads();

      if (F->has_tie) {
        unsigned long long* const tie_tmp = F->tie_tmp_ptr;
        for (int s = tid; s < HT_N; s += NT) tie_tmp[s] = ~0ull;
        __syncthreads();
        for (int i = tid; i < c; i += NT) {
          const uint2 cl = src[i];
          const uint32_t low = cl.y;
          const uint32_t u = ((bGM[low >> 8].x & 0xFFFFu) << 8) | (low & 0xFFu);
          const uint32_t h = u * 0x85EBCA6Bu;
          if (n_sub > 1 && (int)(h >> 31) != sub) continue;
          uint32_t slot = __umulhi(h, (uint32_t)HT_N);
          #pragma unroll 1
          while ((ht_u[slot] & 0xFFFFFFu) != u) {
            if (++slot == (uint32_t)HT_N) slot = 0u;
          }
          if (cl.x == ht_uc[slot]) {
            const uint2 gm = bGM[low >> 8];
            const unsigned long long tk =
                ((unsigned long long)gm.y << 32) |
                ((unsigned long long)((gm.x >> 16) & 0xFFu) << 24) |
                (unsigned long long)low;
            atomicMin(&tie_tmp[slot], tk);
          }
        }
        __syncthreads();
        for (int s = tid; s < HT_N; s += NT) {
          const unsigned long long tk = tie_tmp[s];
          if (tk != ~0ull) {
            const int out_i = (int)tie_out[s];
            if (out_i < BUF_UNIQ_V) buf_uniq[out_i].y = (uint32_t)(tk & 0x7FFFFull);
          }
        }
        if (tid == 0) F->has_tie = 0;
        __syncthreads();
      }
    }
  }

  const uint32_t r_min = __reduce_min_sync(FULL, l_min);
  const uint32_t r_max = __reduce_max_sync(FULL, l_max);
  if (sf_elect_one() && r_max >= r_min) {
    sf_smem_red_min_u32(&F->umin, r_min);
    sf_smem_red_max_u32(&F->umax, r_max);
  }
  __syncthreads();
}

// Cold mate-ring fallback (10,240 B overlay: ring[2048] + rhead[512] + nxt[2048]).
template <int QMODE, bool BIMODAL, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __noinline__ void eval_and_dedup_ring_split_fast() {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  static_assert(L::total - L::o_after_ro >= 10240, "ring+rhead512+nxt must fit in SMEM overlay");
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;
  const int Kcur = F->Kcur;
  const uint32_t K0p8 = F->cur_K0p8, K1p8 = F->cur_K1p8;
  const float T = F->T;
  const uint2* const bGM = L::bGM();
  uint2* const buf_uniq = F->buf_uniq_ptr;
  const unsigned lt = sf_lanemask_lt();

  uint16_t* const ring = reinterpret_cast<uint16_t*>(g_split_smem + L::o_after_ro);
  int* const rhead = reinterpret_cast<int*>(g_split_smem + L::o_after_ro + 4096);
  uint16_t* const nxt = reinterpret_cast<uint16_t*>(g_split_smem + L::o_after_ro + 6144);

  for (int h = tid; h < 512; h += NT) rhead[h] = -1;
  if (tid == 0) {
    F->cnt = 0; F->nraw = 0; F->next = 0; F->p_ovf = 0; F->p_large = 0;
    F->umin = 0x7F800000u; F->umax = 0u;
  }
  __syncthreads();

  for (int j = tid; j < Kcur; j += NT) {
    const uint32_t g16 = bGM[j].x & 0xFFFFu;
    const uint32_t h = (g16 * 0x9E3779B1u) >> 23;
    const int prev = atomicExch(&rhead[h], j);
    nxt[j] = (prev < 0) ? 0xFFFFu : (uint16_t)prev;
  }
  __syncthreads();

  for (int j = tid; j < Kcur; j += NT) {
    const uint32_t g16 = bGM[j].x & 0xFFFFu;
    const uint32_t h = (g16 * 0x9E3779B1u) >> 23;
    int p = rhead[h];
    int first_m = -1, next_m = -1;
    bool seen_j = false;
    while (p >= 0) {
      if ((bGM[p].x & 0xFFFFu) == g16) {
        if (first_m < 0) first_m = p;
        if (seen_j && next_m < 0) { next_m = p; break; }
        if (p == j) seen_j = true;
      }
      const int pn = (int)nxt[p];
      p = (pn == 0xFFFF) ? -1 : pn;
    }
    ring[j] = (uint16_t)((next_m >= 0) ? next_m : first_m);
  }
  __syncthreads();

  const uint32_t bias_minus_q = F->dp_bias_minus_q;
  const uint32_t bias_minus_r = F->dp_bias_minus_r;
  const float em1 = F->emin[1], em2 = F->emin[2], em3 = F->emin[3];
  const bool use_dp4a = (F->dp_use != 0) && (F->dp4a_ok != 0) && (T < 1e12f);
  const float dp_A_mul = F->dp_A_mul;
  const float dp_slack_sum = F->dp_slack_sum;
  const int nw = (Kcur + 31) >> 5;

  uint32_t l_min = 0x7F800000u, l_max = 0u;
  int l_raw = 0;

  #pragma unroll 1
  while (true) {
    int w_loc = 0;
    if (sf_elect_one()) w_loc = sf_smem_atomic_add_s32(&F->next, 1);
    w_loc = __shfl_sync(FULL, w_loc, 0);
    if (w_loc >= nw) break;

    const uint32_t j = (uint32_t)(w_loc * 32 + lane);
    const bool lane_act = ((int)j < Kcur);
    const uint2 gm = lane_act ? bGM[j] : make_uint2(0u, 0x7F800000u);
    const uint32_t g_raw = gm.x & 0xFFFFFFu;
    const uint32_t mb_bits = gm.y;
    const float mj = __uint_as_float(mb_bits);
    const float mmin_w = __uint_as_float(__reduce_min_sync(FULL, mb_bits));

    const float e0_lim = __fsub_ru(__fsub_ru(__fsub_ru(__fsub_ru(T, mmin_w), em3), em2), em1);
    const unsigned m8 = __ballot_sync(FULL, (lane < 8) && (F->e0s_c8[lane] <= e0_lim));
    if (!m8) continue;
    const int c_ch = 31 - __clz(m8);
    const int k_lim = c_ch * 32 + __popc(__ballot_sync(FULL, L::e0s()[c_ch * 32 + lane] <= e0_lim));

    const uint32_t hi0 = lane_act ? (g_raw * K0p8) : 0u;
    const uint32_t hi1 = (QMODE == 3 && lane_act) ? (g_raw * K1p8) : 0u;
    const int neg_thr = lane_act ? sf_dp4a_neg_thr(T, mj, use_dp4a, dp_A_mul, dp_slack_sum) : 1;
    const uint32_t rj = lane_act ? (uint32_t)ring[j] : j;

    #pragma unroll 1
    for (int ki = 0; ki < k_lim; ki++) {
      uint32_t sc0 = 0u, sc1 = 0u;
      if constexpr (QMODE == 2) {
        sc0 = L::ro_sc()[ki];
      } else {
        const uint2 sc = L::ro_sc()[ki];
        sc0 = sc.x; sc1 = sc.y;
      }
      bool hit = lane_act;
      if (hit && use_dp4a) {
        hit = (sf_dp4a_eval<QMODE, BIMODAL>(sc0 + hi0, sc1 + hi1, bias_minus_q, bias_minus_r, neg_thr) < 0);
      }
      float cost = QINF;
      if (hit) {
        const float e0 = L::e0s()[ki];
        const uint32_t cw = sf_coarse_from_ab<QMODE>(sc0 + hi0, sc1 + hi1);
        const float se = __fadd_rn(
            __fadd_rn(__fadd_rn(e0, F->tab_err[1][(cw >> 8) & 0xFFu]), F->tab_err[2][(cw >> 16) & 0xFFu]),
            F->tab_err[3][cw >> 24]);
        cost = __fadd_rn(mj, se);
        hit = (cost < T);
      }
      if (hit) {
        l_raw++;
        const float e0 = L::e0s()[ki];
        uint32_t m = rj;
        #pragma unroll 1
        while (m != j) {
          const uint2 gm_m = bGM[m];
          const uint32_t gm_x = gm_m.x & 0xFFFFFFu;
          const uint32_t cwm = sf_coarse_from_ab<QMODE>(sc0 + gm_x * K0p8, (QMODE == 3) ? (sc1 + gm_x * K1p8) : 0u);
          const float sem = __fadd_rn(
              __fadd_rn(__fadd_rn(e0, F->tab_err[1][(cwm >> 8) & 0xFFu]), F->tab_err[2][(cwm >> 16) & 0xFFu]),
              F->tab_err[3][cwm >> 24]);
          const float cm = __fadd_rn(__uint_as_float(gm_m.y), sem);
          if (cm < cost || (cm == cost && (gm_m.y < mb_bits || (gm_m.y == mb_bits && gm_x < g_raw)))) {
            hit = false;
            break;
          }
          m = (uint32_t)ring[m];
        }
      }
      const unsigned bm = __ballot_sync(FULL, hit);
      if (bm) {
        int base = 0;
        if (sf_elect_one()) base = sf_smem_atomic_add_s32(&F->cnt, __popc(bm));
        base = __shfl_sync(FULL, base, 0);
        if (hit) {
          const int idx = base + __popc(bm & lt);
          if (idx < BUF_UNIQ_V) {
            const uint32_t uc = __float_as_uint(cost);
            const uint32_t sym = (uint32_t)L::ro()[ki];
            buf_uniq[idx] = make_uint2(uc, (j << 8) | sym);
            l_min = min(l_min, uc);
            l_max = max(l_max, uc);
          }
        }
      }
    }
  }

  const int w_raw = __reduce_add_sync(FULL, l_raw);
  const uint32_t r_min = __reduce_min_sync(FULL, l_min);
  const uint32_t r_max = __reduce_max_sync(FULL, l_max);
  if (sf_elect_one()) {
    if (w_raw) sf_smem_red_add_s32(&F->nraw, w_raw);
    if (r_max >= r_min) {
      sf_smem_red_min_u32(&F->umin, r_min);
      sf_smem_red_max_u32(&F->umax, r_max);
    }
  }
  __syncthreads();
}

template <int QMODE, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __forceinline__ void sf_parallel_scan_hist512(int need, bool save_sel_off) {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  FixedSplitFast<QMODE>* const F = L::F();
  int* const h = L::hist();
  int* const ws = L::wsum();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  constexpr int NW = L::NW;

  const int hv0 = h[tid];
  int inc0 = hv0;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(FULL, inc0, off); if (lane >= off) inc0 += y; }
  if (lane == 31) ws[wid] = inc0;

  int hv1 = 0, inc1 = 0;
  if (tid + NT < 512) {
    hv1 = h[tid + NT];
    inc1 = hv1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(FULL, inc1, off); if (lane >= off) inc1 += y; }
    if (lane == 31) ws[wid + NW] = inc1;
  }
  __syncthreads();

  if (wid == 0) {
    const int wv = (lane < 16) ? ws[lane] : 0;
    int winc = wv;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) { const int y = __shfl_up_sync(FULL, winc, off); if (lane >= off) winc += y; }
    if (save_sel_off && lane < 16) ws[lane] = winc - wv;
    const unsigned hb = __ballot_sync(FULL, (lane < 16) && (winc >= need));
    const int target_w = hb ? (__ffs(hb) - 1) : 15;
    const int prev_w = (target_w > 0) ? __shfl_sync(FULL, winc, target_w - 1) : 0;
    const int thv = h[target_w * 32 + lane];
    int linc = thv;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(FULL, linc, off); if (lane >= off) linc += y; }
    const unsigned lb = __ballot_sync(FULL, prev_w + linc >= need);
    const int lhit = lb ? (__ffs(lb) - 1) : 31;
    const int prev_l = __shfl_sync(FULL, linc - thv, lhit);
    const int meb = __shfl_sync(FULL, thv, lhit);
    if (lane == 0) { F->eb = target_w * 32 + lhit; F->prev_acc = prev_w + prev_l; F->m_eb = meb; F->ecur = 0; }
  }
  __syncthreads();
  if (save_sel_off) {
    L::sel_off()[tid] = ws[wid] + (inc0 - hv0);
    if (tid + NT < 512) L::sel_off()[tid + NT] = ws[wid + NW] + (inc1 - hv1);
    __syncwarp(FULL);
  }
}

template <int N_BINS>
__device__ __forceinline__ void sf_scan_hist_raw_w0(
    const int* __restrict__ h, int need, int lane, int& out_eb, int& out_prev, int& out_meb) {
  int acc = 0, ebl = N_BINS - 1, prev = 0, meb = 0;
  for (int b0 = 0; b0 < N_BINS; b0 += 32) {
    const int hv = h[b0 + lane];
    int inc = hv;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int y = __shfl_up_sync(FULL, inc, off); if (lane >= off) inc += y; }
    const unsigned hb = __ballot_sync(FULL, acc + inc >= need);
    if (hb) {
      const int lhit = __ffs(hb) - 1;
      ebl = b0 + lhit; prev = acc + __shfl_sync(FULL, inc - hv, lhit); meb = __shfl_sync(FULL, hv, lhit); break;
    }
    acc += __shfl_sync(FULL, inc, 31);
  }
  out_eb = ebl; out_prev = prev; out_meb = meb;
}

template <int QMODE, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __noinline__ void select_beam_split_fast() {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  constexpr int RMAX = L::RMAX_SEL;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int cnt = F->sel_cnt, K = F->K, anc_mode = F->sel_anc_mode;
  uint32_t* const bt_or_anc_nxt = F->sel_dst_ptr;
  const uint32_t* const anc_cur = F->sel_src_anc;
  const bool all = (cnt <= K);
  const uint2* const buf_uniq = F->buf_uniq_ptr;
  uint2* const bGM = L::bGM();

  auto get_u = [&](uint32_t low) __attribute__((always_inline)) -> uint32_t {
    return ((bGM[low >> 8].x & 0xFFFFu) << 8) | (low & 0xFFu);
  };

  uint32_t uc_reg[RMAX];
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    const int i = r * NT + tid;
    uc_reg[r] = (i < cnt) ? buf_uniq[i].x : 0x7F800000u;
  }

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
      sh0 = sf_hist_shift_512(umax0 - umin0 + 1u);
      sh = sh0;
      bool first_round = true;
      while (true) {
        for (int b = tid; b < NBIN_SEL; b += NT) L::hist()[b] = 0;
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < RMAX; r++) {
          if (r * NT >= cnt) break;
          const int i = r * NT + tid;
          if (i < cnt) {
            const uint32_t uc = uc_reg[r];
            if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)NBIN_SEL) {
              sf_smem_red_add_s32(&L::hist()[(int)((uc - edge_lo) >> sh)], 1);
            }
          }
        }
        __syncthreads();
        sf_parallel_scan_hist512<QMODE, HT_N_V, BUF_UNIQ_V, NT>(need, first_round);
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
            const uint32_t uc = uc_reg[r];
            if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
              edge[sf_smem_atomic_add_s32(&F->ecur, 1)] =
                  ((unsigned long long)uc << 32) | (unsigned long long)get_u(buf_uniq[i].y);
            }
          }
        }
        __syncthreads();
        if (wid == 0) {
          unsigned long long v;
          if (m_eb <= 32) {
            unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
            sf_warp_bitonic_sort32<unsigned long long>(ka, lane);
            v = __shfl_sync(FULL, ka, need - 1);
          } else {
            unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
            unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
            warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
            const int ri = need - 1;
            v = (ri < 32) ? __shfl_sync(FULL, ka, ri) : __shfl_sync(FULL, kb, ri - 32);
          }
          if (lane == 0) { F->cut = v; F->ecur = 0; F->umax_sel = (uint32_t)(v >> 32); }
        }
        __syncthreads();
        cut = F->cut;
      } else {
        uint32_t u_lo = 0u; int u_sh = 16;
        while (true) {
          if (tid < 256) L::hist()[tid] = 0;
          __syncthreads();
          #pragma unroll
          for (int r = 0; r < RMAX; r++) {
            if (r * NT >= cnt) break;
            const int i = r * NT + tid;
            if (i < cnt && uc_reg[r] == edge_lo) {
              const uint32_t uv = get_u(buf_uniq[i].y);
              if (uv >= u_lo && ((uv - u_lo) >> u_sh) < 256u) {
                sf_smem_red_add_s32(&L::hist()[(int)((uv - u_lo) >> u_sh)], 1);
              }
            }
          }
          __syncthreads();
          if (wid == 0) {
            int ebl, prev, meb;
            sf_scan_hist_raw_w0<256>(L::hist(), need, lane, ebl, prev, meb);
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
            if (i < cnt && uc_reg[r] == edge_lo) {
              const uint32_t uv = get_u(buf_uniq[i].y);
              if (uv >= u_lo && ((uv - u_lo) >> u_sh) == 0u) {
                edge[sf_smem_atomic_add_s32(&F->ecur, 1)] =
                    ((unsigned long long)edge_lo << 32) | (unsigned long long)uv;
              }
            }
          }
          __syncthreads();
          if (wid == 0) {
            unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
            unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
            warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
            const int ri = need - 1;
            const unsigned long long v = (ri < 32) ? __shfl_sync(FULL, ka, ri) : __shfl_sync(FULL, kb, ri - 32);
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
  const unsigned lt = sf_lanemask_lt();
  const bool need_jb = (anc_mode == 0 || anc_mode == 3);

  if (sel_sorted) {
    int l_ecur = 0;
    #pragma unroll
    for (int r0 = 0; r0 < RMAX; r0 += 4) {
      if (r0 * NT >= cnt) break;
      uint32_t lows[4];
      bool cand[4];
      #pragma unroll
      for (int q = 0; q < 4; q++) {
        const int r = r0 + q;
        const int i = r * NT + tid;
        if (r < RMAX && i < cnt) {
          const uint32_t uc = uc_reg[r];
          cand[q] = (uc < edge_lo || ((uc - edge_lo) >> sh) == 0u);
          lows[q] = cand[q] ? buf_uniq[i].y : 0u;
        } else {
          cand[q] = false; lows[q] = 0u;
        }
      }
      #pragma unroll
      for (int q = 0; q < 4; q++) {
        const int r = r0 + q;
        if (r < RMAX && cand[q]) {
          const uint32_t uc = uc_reg[r];
          const uint32_t low = lows[q];
          const uint32_t uv = get_u(low);
          if (uc < edge_lo || ((((unsigned long long)uc << 32) | (unsigned long long)uv) <= cut)) {
            l_ecur++;
            const uint32_t b0 = (uc - umin0) >> sh0;
            const int k = sf_smem_atomic_add_s32(&sel_off[b0], 1);
            if (k < K) {
              new_bG[k] = uv;
              bGM[k].y = uc;
              if (need_max_reduce) l_max = max(l_max, uc);
              if (need_jb) sel_jb[k] = (uint16_t)(low >> 8);
            }
          }
        }
      }
    }
    const int we = __reduce_add_sync(FULL, l_ecur);
    if (sf_elect_one() && we) sf_smem_red_add_s32(&F->ecur, we);
  } else {
    #pragma unroll
    for (int r = 0; r < RMAX; r++) {
      if (r * NT >= cnt) break;
      const int i = r * NT + tid;
      bool sel = false;
      uint32_t uc = uc_reg[r], low = 0u, uv = 0u;
      if (i < cnt) {
        if (all || uc < edge_lo) { sel = true; low = buf_uniq[i].y; uv = get_u(low); }
        else if (((uc - edge_lo) >> sh) == 0u) {
          low = buf_uniq[i].y; uv = get_u(low);
          sel = ((((unsigned long long)uc << 32) | (unsigned long long)uv) <= cut);
        }
      }
      const unsigned bb = __ballot_sync(FULL, sel);
      if (bb) {
        int bw = 0;
        if (sf_elect_one()) bw = sf_smem_atomic_add_s32(&F->ecur, __popc(bb));
        bw = __shfl_sync(FULL, bw, 0);
        if (sel) {
          const int k = bw + __popc(bb & lt);
          if (k < K) {
            new_bG[k] = uv;
            bGM[k].y = uc;
            if (need_max_reduce) l_max = max(l_max, uc);
            if (need_jb) sel_jb[k] = (uint16_t)(low >> 8);
          }
        }
      }
    }
  }
  if (need_max_reduce) {
    const uint32_t r_max = __reduce_max_sync(FULL, l_max);
    if (sf_elect_one()) sf_smem_red_max_u32(&F->umax_sel, r_max);
  }
  __syncthreads();

  const int n_out = all ? cnt : K;
  if (F->ecur != n_out) {
    if (tid == 0) F->tile_ok = 0;
    __syncthreads();
    return;
  }

  if (anc_mode == 0) {
    for (int k = tid; k < n_out; k += NT) {
      const uint32_t uv = new_bG[k];
      bt_or_anc_nxt[k] = ((uint32_t)sel_jb[k] << 8) | (uv & 0xFFu);
      bGM[k].x = uv;
    }
  } else if (anc_mode == 2) {
    for (int k = tid; k < n_out; k += NT) {
      const uint32_t uv = new_bG[k];
      bt_or_anc_nxt[k] = uv;
      bGM[k].x = uv;
    }
  } else if (anc_mode == 3) {
    for (int k = tid; k < n_out; k += NT * 2) {
      const int k1 = k + NT;
      const uint32_t a0 = __ldg(&anc_cur[sel_jb[k]]);
      const uint32_t a1 = (k1 < n_out) ? __ldg(&anc_cur[sel_jb[k1]]) : 0u;
      const uint32_t g0 = new_bG[k];
      const uint32_t g1 = (k1 < n_out) ? new_bG[k1] : 0u;
      bt_or_anc_nxt[k] = a0;
      bGM[k].x = g0;
      if (k1 < n_out) { bt_or_anc_nxt[k1] = a1; bGM[k1].x = g1; }
    }
  } else {
    for (int k = tid; k < n_out; k += NT) bGM[k].x = new_bG[k];
  }

  if (tid == 0) {
    F->Kcur = n_out;
    const float mmin = __uint_as_float(umin0), mmax = __uint_as_float(F->umax_sel);
    F->Mmin = mmin; F->Mspan = fmaxf(mmax - mmin, 0.0f);
    F->rho = F->next_rho;
    if (F->sel_upd_cal) F->cal = F->next_cal;
  }
  __syncthreads();
}

template <int QMODE, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __noinline__ void pass0_pick_best_split_fast() {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  constexpr int NW = L::NW;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int Kcur = F->Kcur, K = F->K;
  const int Kcur_u = ((Kcur + NT - 1) / NT) * NT;
  const uint2* const bGM = L::bGM();
  unsigned long long best = ~0ull;
  for (int k = tid; k < Kcur_u; k += NT) if (k < Kcur) {
    const uint2 gm = bGM[k];
    best = min(best, ((unsigned long long)gm.y << 32) | (unsigned long long)(gm.x & 0xFFFFFFu));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
  if (lane == 0) L::wbest()[wid] = best;
  if (tid == 0) F->besti = -1;
  __syncthreads();
  if (wid == 0) {
    best = (lane < NW) ? L::wbest()[lane] : ~0ull;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
    if (lane == 0) F->cut = best;
  }
  __syncthreads();
  const unsigned long long best_cut = F->cut;
  const uint32_t gbest = (uint32_t)best_cut;
  for (int k = tid; k < Kcur_u; k += NT) if (k < Kcur && (bGM[k].x & 0xFFFFFFu) == gbest) F->besti = k;
  __syncthreads();
  if (tid == 0) {
    if (best_cut >= 0x7F80000000000000ull || F->besti < 0) F->tile_ok = 0;
    // n = 64 -> last step t = 63 (odd) wrote to bt_tile + K
    else F->o_state = (int)((F->bt_tile + K)[F->besti]);
  }
  __syncthreads();
}

struct SplitFastCloseKey {
  uint32_t tot_bits;
  uint32_t par_cost;
  uint32_t par_g;
  uint32_t sym;
  int j;
};

__device__ __forceinline__ bool sf_close_better(const SplitFastCloseKey& a, const SplitFastCloseKey& b) {
  if (a.tot_bits != b.tot_bits) return a.tot_bits < b.tot_bits;
  if (a.par_cost != b.par_cost) return a.par_cost < b.par_cost;
  if (a.par_g != b.par_g) return a.par_g < b.par_g;
  return a.sym < b.sym;
}

__device__ __forceinline__ SplitFastCloseKey sf_warp_reduce_close(SplitFastCloseKey best) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    SplitFastCloseKey o;
    o.tot_bits = __shfl_xor_sync(FULL, best.tot_bits, off);
    o.par_cost = __shfl_xor_sync(FULL, best.par_cost, off);
    o.par_g    = __shfl_xor_sync(FULL, best.par_g, off);
    o.sym      = __shfl_xor_sync(FULL, best.sym, off);
    o.j        = __shfl_xor_sync(FULL, best.j, off);
    if (sf_close_better(o, best)) best = o;
  }
  return best;
}

// Exact 4-step tail closure (steps 60, 61, 62, 63) matching ref_beam.py bit-for-bit,
// accelerated by precomputed SMEM tab_tail[4][4][CSTRIDE] + exact branch-and-bound pruning.
template <int QMODE, int HT_N_V, int BUF_UNIQ_V, int NT>
__device__ __noinline__ void close_and_trace_split_fast(int64_t* states_out_base) {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  constexpr int NW = L::NW;
  constexpr int CMAX = L::CMAX;
  constexpr int NC = L::NC;
  constexpr int CSTRIDE = L::CSTRIDE;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int K = F->K, b = F->tile_b, Kcur = F->Kcur;
  const int t0 = 60;
  const uint32_t g_end = (uint32_t)F->o_state & L::MASK_G;
  const uint32_t sf0 = (g_end >> 16) & 0xFFu, sf1 = (g_end >> 8) & 0xFFu, sf2 = g_end & 0xFFu;
  const float unit = F->cur_unit, centre = F->cur_centre;
  const int sc = F->cur_sc, delta = F->cur_delta, nf = F->cur_nf;
  const uint2* const bGM = L::bGM();

  // Build exact tab_tail[4][4][CSTRIDE] (<= 3072 B) + emin_step[4] in o_scratch
  float* const tab_tail = reinterpret_cast<float*>(g_split_smem + L::o_scratch);
  float* const em_step = tab_tail + 4 * 4 * CSTRIDE;          // 16 B (step minima)
  float* const em_t0_lanes = em_step + 4;                     // 16 B (4 lane minima of step 60)

  const int total_tab = 16 * NC;
  for (int idx = tid; idx < total_tab; idx += NT) {
    const int sv = idx / NC;
    const int c = idx - sv * NC;
    const int st = sv >> 2;
    const int v = sv & 3;
    const float xv = __ldg(&F->x_tile[4 * (t0 + st) + v]);
    float be = QINF;
    const int base_q = sc * c;
    #pragma unroll
    for (int f = 0; f < 2; f++) {
      if (f < nf) {
        const float d = fmaf(-((float)(base_q + delta * f) - centre), unit, xv);
        const float e = d * d;
        if (e < be) be = e;
      }
    }
    tab_tail[sv * CSTRIDE + c] = be;
  }
  if (tid == 0) F->ub = 0x7F800000u;
  __syncthreads();

  // Reduce per-lane minima for all 4 tail steps (16 lanes = 16 reductions across 4 warps)
  if (wid < 4) {
    float step_em = 0.0f;
    #pragma unroll
    for (int v = 0; v < 4; v++) {
      const int sv = wid * 4 + v;
      float e_lo = (lane <= CMAX) ? tab_tail[sv * CSTRIDE + lane] : QINF;
      float e_hi = (CMAX >= 32 && (lane + 32) <= CMAX) ? tab_tail[sv * CSTRIDE + lane + 32] : QINF;
      float em = fminf(e_lo, e_hi);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) em = fminf(em, __shfl_xor_sync(FULL, em, off));
      if (wid == 0 && lane == 0) em_t0_lanes[v] = em;
      step_em = __fadd_rd(step_em, em);
    }
    if (lane == 0) em_step[wid] = step_em;
  }
  __syncthreads();

  const float em_s0 = em_step[0], em_s1 = em_step[1], em_s2 = em_step[2], em_s3 = em_step[3];
  const float em_t0_1 = em_t0_lanes[1], em_t0_2 = em_t0_lanes[2], em_t0_3 = em_t0_lanes[3];

  const uint32_t K0_0 = F->K0[0], K0_1 = F->K0[1], K0_2 = F->K0[2], K0_3 = F->K0[3];
  const uint32_t K1_0 = F->K1[0], K1_1 = F->K1[1], K1_2 = F->K1[2], K1_3 = F->K1[3];
  const uint32_t K0_0_8 = K0_0 << 8, K1_0_8 = K1_0 << 8;
  volatile uint32_t* const v_ub = reinterpret_cast<volatile uint32_t*>(&F->ub);

  // Pre-seed F->ub with first 32 bucket-sorted parents (lowest M!) for immediate tight pruning
  SplitFastCloseKey best{0x7F800000u, 0x7F800000u, 0xFFFFFFFFu, 0xFFFFFFFFu, -1};
  auto eval_parent_range = [&](int j_beg, int j_end) __attribute__((always_inline)) {
    const int n_p = j_end - j_beg;
    if (n_p <= 0) return;
    const int n_tot = n_p * 256;
    for (int idx = tid; idx < n_tot; idx += NT) {
      const int j = j_beg + (idx >> 8);
      const uint32_t sym = (uint32_t)(idx & 255);
      const uint2 gm = bGM[j];
      const float mj = __uint_as_float(gm.y);
      const float cur_ub = __uint_as_float(*v_ub);
      // Exact left-associated round-down bounds matching c3's associativity tree (strict > preserves ties)
      const float lb_all = __fadd_rd(__fadd_rd(__fadd_rd(__fadd_rd(mj, em_s0), em_s1), em_s2), em_s3);
      if (lb_all > cur_ub) continue;

      const int c0_0 = sym_c0_q<QMODE>(0, (int)sym);
      const float e0_0 = tab_tail[0 * CSTRIDE + c0_0];
      const float se0_lb = __fadd_rd(__fadd_rd(__fadd_rd(e0_0, em_t0_1), em_t0_2), em_t0_3);
      const float lb_e0 = __fadd_rd(__fadd_rd(__fadd_rd(__fadd_rd(mj, se0_lb), em_s1), em_s2), em_s3);
      if (lb_e0 > cur_ub) continue;

      const uint32_t gj = gm.x & 0xFFFFFFu;
      const uint32_t s0 = (gj << 8) | sym;
      const uint32_t cw0 = sf_coarse_from_ab<QMODE>(sym * K0_0 + gj * K0_0_8,
                                                    (QMODE == 3) ? (sym * K1_0 + gj * K1_0_8) : 0u);
      const float se0 = __fadd_rn(
          __fadd_rn(__fadd_rn(e0_0, tab_tail[1 * CSTRIDE + ((cw0 >> 8) & 0xFFu)]),
                    tab_tail[2 * CSTRIDE + ((cw0 >> 16) & 0xFFu)]),
          tab_tail[3 * CSTRIDE + (cw0 >> 24)]);
      const float c0 = __fadd_rn(mj, se0);
      const float lb_c0 = __fadd_rd(__fadd_rd(__fadd_rd(c0, em_s1), em_s2), em_s3);
      if (lb_c0 > cur_ub) continue;

      const uint32_t s1 = ((s0 & 0xFFFFFFu) << 8) | sf0;
      const uint32_t cw1 = sf_coarse_from_ab<QMODE>(s1 * K0_1, (QMODE == 3) ? (s1 * K1_1) : 0u);
      const float se1 = __fadd_rn(
          __fadd_rn(__fadd_rn(tab_tail[4 * CSTRIDE + (cw1 & 0xFFu)], tab_tail[5 * CSTRIDE + ((cw1 >> 8) & 0xFFu)]),
                    tab_tail[6 * CSTRIDE + ((cw1 >> 16) & 0xFFu)]),
          tab_tail[7 * CSTRIDE + (cw1 >> 24)]);
      const float c1 = __fadd_rn(c0, se1);

      const uint32_t s2 = ((s1 & 0xFFFFFFu) << 8) | sf1;
      const uint32_t cw2 = sf_coarse_from_ab<QMODE>(s2 * K0_2, (QMODE == 3) ? (s2 * K1_2) : 0u);
      const float se2 = __fadd_rn(
          __fadd_rn(__fadd_rn(tab_tail[8 * CSTRIDE + (cw2 & 0xFFu)], tab_tail[9 * CSTRIDE + ((cw2 >> 8) & 0xFFu)]),
                    tab_tail[10 * CSTRIDE + ((cw2 >> 16) & 0xFFu)]),
          tab_tail[11 * CSTRIDE + (cw2 >> 24)]);
      const float c2 = __fadd_rn(c1, se2);

      const uint32_t s3 = ((s2 & 0xFFFFFFu) << 8) | sf2;
      const uint32_t cw3 = sf_coarse_from_ab<QMODE>(s3 * K0_3, (QMODE == 3) ? (s3 * K1_3) : 0u);
      const float se3 = __fadd_rn(
          __fadd_rn(__fadd_rn(tab_tail[12 * CSTRIDE + (cw3 & 0xFFu)], tab_tail[13 * CSTRIDE + ((cw3 >> 8) & 0xFFu)]),
                    tab_tail[14 * CSTRIDE + ((cw3 >> 16) & 0xFFu)]),
          tab_tail[15 * CSTRIDE + (cw3 >> 24)]);
      const float c3 = __fadd_rn(c2, se3);

      if (c3 < QINF) {
        const uint32_t tb = __float_as_uint(c3);
        if (tb < F->ub) sf_smem_red_min_u32(&F->ub, tb);
        const SplitFastCloseKey cand{tb, gm.y, gj, sym, j};
        if (sf_close_better(cand, best)) best = cand;
      }
    }
  };

  const int seed_n = (Kcur < 32) ? Kcur : 32;
  eval_parent_range(0, seed_n);
  __syncthreads();
  eval_parent_range(seed_n, Kcur);

  best = sf_warp_reduce_close(best);
  SplitFastCloseKey* const wclose = reinterpret_cast<SplitFastCloseKey*>(g_split_smem + L::o_scratch);
  __syncthreads();
  if (lane == 0) wclose[wid] = best;
  __syncthreads();
  if (wid == 0) {
    SplitFastCloseKey wb{0x7F800000u, 0x7F800000u, 0xFFFFFFFFu, 0xFFFFFFFFu, -1};
    if (lane < NW) wb = wclose[lane];
    wb = sf_warp_reduce_close(wb);
    if (lane == 0) { F->besti = wb.j; F->ub = wb.tot_bits; F->ecur = (int)wb.sym; }
  }
  __syncthreads();

  uint32_t* const us = reinterpret_cast<uint32_t*>(g_split_smem + L::o_scratch);
  uint16_t* const syms = reinterpret_cast<uint16_t*>(us + 64);
  if (tid == 0) {
    int j = F->besti;
    if (F->ub >= 0x7F800000u || j < 0) {
      F->tile_ok = 0;
    } else {
      syms[t0 + 0] = (uint16_t)F->ecur;
      syms[t0 + 1] = (uint16_t)sf0;
      syms[t0 + 2] = (uint16_t)sf1;
      syms[t0 + 3] = (uint16_t)sf2;
      const uint32_t* const bt_tile = F->bt_tile;
      for (int t = t0 - 1; t >= 0; t--) {
        const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
        syms[t] = (uint16_t)(entry & 0xFFu);
        j = (int)(entry >> 8);
      }
      uint32_t g = g_end;
      for (int t = 0; t < 64; t++) {
        g = ((g << 8) | (uint32_t)syms[t]) & 0xFFFFFFu;
        us[t] = g;
      }
    }
  }
  __syncthreads();
  if (!F->tile_ok) return;

  if (tid < 64) {
    const uint32_t prev = (tid == 0) ? g_end : us[tid - 1];
    const uint32_t x = (prev << 8) | (us[tid] & 0xFFu);
    uint64_t f_pack = 0ull;
    if (nf > 1) {
      const int ph = tid & 3;
      const uint32_t cw = sf_coarse_from_ab<QMODE>(x * F->K0[ph], (QMODE == 3) ? (x * F->K1[ph]) : 0u);
      const float* const xt = F->x_tile + 4 * tid;
      #pragma unroll
      for (int v = 0; v < 4; v++) {
        const int cv = (int)((cw >> (8 * v)) & 0xFFu);
        const float xv = __ldg(&xt[v]);
        const int base_q = sc * cv;
        float be = QINF;
        int bf = 0;
        #pragma unroll
        for (int f = 0; f < 2; f++) {
          if (f < nf) {
            const float d = fmaf(-((float)(base_q + delta * f) - centre), unit, xv);
            const float e = d * d;
            if (e < be) { be = e; bf = f; }
          }
        }
        f_pack |= ((uint64_t)bf << (4 * v));
      }
    }
    states_out_base[(size_t)b * 64u + (size_t)tid] = (int64_t)((uint64_t)x | (f_pack << 32));
  }
  __syncthreads();
}

template <int QMODE, bool BIMODAL, int HT_N_V, int BUF_UNIQ_V, int NT, int NSP>
__device__ __noinline__ void run_pass_split_fast() {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  constexpr int BUF_UNIQ = L::BUF_UNIQ;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x;

  if (tid == 0) {
    const uint32_t g0 = F->pass_is2 ? ((uint32_t)F->o_state & L::MASK_G) : 0u;
    L::bGM()[0] = make_uint2(g0, 0u);
    F->Kcur = 1;
    F->Mmin = 0.0f; F->Mspan = 0.0f; F->D = 1.0f; F->rho = 1.1f; F->cal = 1.0f; F->fail = 0;
    F->step_t = 0;
  }
  __syncthreads();

  #pragma unroll 1
  while (F->step_t < F->pass_n_loop) {
    prepare_split_fast<QMODE, BIMODAL, HT_N_V, BUF_UNIQ_V, NT>();

    while (true) {
      if (!F->cur_all_fit && F->Kcur > 1) {
        if (F->attempt > 0 || F->flag) {
          if (tid == 0) F->pred_start_try = (F->attempt == 0) ? 1 : 0;
          __syncthreads();
          predict_T32_split_fast<QMODE, BIMODAL, HT_N_V, BUF_UNIQ_V, NT>();
        }
      }
      if (F->fail) { if (tid == 0) F->tile_ok = 0; __syncthreads(); return; }

      if (!F->step_use_ring) {
        eval_hits_split_fast<QMODE, BIMODAL, HT_N_V, BUF_UNIQ_V, NT, NSP>();
        if (F->p_ovf) {
          if (tid == 0) F->step_use_ring = 1;
          __syncthreads();
          eval_and_dedup_ring_split_fast<QMODE, BIMODAL, HT_N_V, BUF_UNIQ_V, NT>();
        } else if (F->Kcur > 1 && F->nraw > 0) {
          if (!F->p_large) {
            dedup_smem_split_fast<QMODE, HT_N_V, BUF_UNIQ_V, NT>();
          } else {
            dedup_large_step_split_fast<QMODE, HT_N_V, BUF_UNIQ_V, NT>();
            if (!F->tile_ok) return;
          }
        }
      } else {
        eval_and_dedup_ring_split_fast<QMODE, BIMODAL, HT_N_V, BUF_UNIQ_V, NT>();
      }

      const int raw_cnt = F->nraw;
      const int K = F->K;
      const int nu = F->cnt;
      if (nu > BUF_UNIQ) {
        if (tid == 0) {
          if (F->cur_all_fit || F->attempt >= 15) { F->tile_ok = 0; }
          else {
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

      if (nu >= K || F->cur_all_fit || F->T == QINF) {
        if (nu <= 0) { if (tid == 0) F->tile_ok = 0; __syncthreads(); return; }
        if (tid == 0) {
          float rho = F->step_rho, cal = F->step_cal;
          const float raw = (float)raw_cnt, pt = F->cur_ptarget;
          const float new_rho = fminf(fmaxf(raw / (float)nu, 1.0f), 8.0f);
          const float new_cal = fminf(fmaxf(raw / pt, 0.0625f), 16.0f);
          F->next_rho = (F->attempt == 0) ? (0.5f * rho + 0.5f * new_rho) : new_rho;
          F->next_cal = (F->attempt == 0) ? (0.5f * cal + 0.5f * new_cal) : new_cal;
          F->sel_cnt = nu;
          F->sel_upd_cal = (!F->cur_all_fit && F->T != QINF) ? 1 : 0;
          const int t = F->step_t;
          constexpr int h = 32;
          uint32_t* const bt = F->bt_tile;
          if (F->pass_is2) { F->sel_anc_mode = 0; F->sel_dst_ptr = bt + (size_t)t * (size_t)K; F->sel_src_anc = nullptr; }
          else if (t < h - 1) { F->sel_anc_mode = 1; F->sel_dst_ptr = nullptr; F->sel_src_anc = nullptr; }
          else if (t == h - 1) { F->sel_anc_mode = 2; F->sel_dst_ptr = (t & 1) ? (bt + K) : bt; F->sel_src_anc = nullptr; }
          else { F->sel_anc_mode = 3; F->sel_src_anc = ((t - 1) & 1) ? (bt + K) : bt; F->sel_dst_ptr = (t & 1) ? (bt + K) : bt; }
        }
        __syncthreads();
        break;
      }

      if (tid == 0) {
        if (F->attempt >= 15) { F->tile_ok = 0; }
        else {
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

    select_beam_split_fast<QMODE, HT_N_V, BUF_UNIQ_V, NT>();
    if (tid == 0) F->step_t++;
    __syncthreads();
    if (!F->tile_ok) return;
  }
}

template <int QMODE, bool BIMODAL, bool LDLQ_MODE, int HT_N_V, int BUF_UNIQ_V, int NT, int NSP, int MIN_BLKS>
__global__ void __launch_bounds__(NT, MIN_BLKS) split_fast_kern(
    const __grid_constant__ SplitBeamArgs a,
    const __grid_constant__ SplitFastIO io) {
  using L = LaySplitFast<QMODE, HT_N_V, BUF_UNIQ_V, NT>;
  FixedSplitFast<QMODE>* const F = L::F();
  const int tid = threadIdx.x;

  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < 4; i++) { F->K0[i] = a.K0[i]; F->K1[i] = a.K1[i]; }
    F->cur_unit = a.unit;
    F->cur_centre = a.centre;
    F->cur_tmul = a.tmul;
    F->cur_sc = a.sc;
    F->cur_delta = a.delta;
    F->cur_nf = 1 << a.f_bits;
    F->cur_f_bits = a.f_bits;
    F->K = io.K;
    const size_t per_blk = (size_t)L::pool_words_per_blk(io.K);
    uint32_t* p = io.pool + (size_t)blockIdx.x * per_blk;
    F->bt_tile = p; p += (size_t)60u * (size_t)io.K;
    F->buf_raw_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * L::BUF_RAW);
    F->buf_uniq_ptr = reinterpret_cast<uint2*>(p); p += (size_t)(2 * BUF_UNIQ_V);
    F->tie_tmp_ptr = reinterpret_cast<unsigned long long*>(p); p += (size_t)(2 * HT_N_V);
    F->tie_out_ptr = p;
  }
  __syncthreads();

  float* const x_local = LDLQ_MODE ? reinterpret_cast<float*>(F->tie_out_ptr + HT_N_V) : nullptr;

  #pragma unroll 1
  for (int iter = 0;; iter++) {
    if (tid == 0) {
      int b_next;
      if (io.persistent) b_next = atomicAdd(io.tile_ctr, 1);
      else b_next = (iter == 0) ? (int)blockIdx.x : io.B;
      F->tile_b = b_next;
      F->tile_ok = 1;
      F->bad_nf = 0;
      F->bad_x = 0;
      F->x_tile = LDLQ_MODE ? x_local : (io.x_in + (size_t)b_next * 256u);
    }
    __syncthreads();
    const int b = F->tile_b;
    if (b >= io.B) break;

    if constexpr (LDLQ_MODE) {
      if (tid < 256) {
        const int p = tid;
        const int r = 8 * ((p >> 1) & 1) + 2 * ((p >> 3) & 3) + (p & 1);
        const int col = 16 * b + 8 * ((p >> 2) & 1) + (p >> 5);
        const int idx = r * io.out_dim + col;
        const float sr = __ldg(&io.srow[col]);
        const float xv = (__ldg(&io.b_w[idx]) + __ldg(&io.comp[idx])) / sr;
        x_local[p] = xv;
        if (!isfinite(xv)) F->bad_nf = 1;
        else if (fabsf(xv) > X_LIMIT) F->bad_x = 1;
      }
    } else {
      const float* const xp = F->x_tile;
      if (tid < 256) {
        const float xv = __ldg(&xp[tid]);
        if (!isfinite(xv)) F->bad_nf = 1;
        else if (fabsf(xv) > X_LIMIT) F->bad_x = 1;
      }
    }
    __syncthreads();

    if (F->bad_nf) {
      if (tid == 0) {
        if constexpr (LDLQ_MODE) atomicOr(io.status_acc, 1);
        else io.meta[1] = 1;
      }
      __syncthreads();
      continue;
    }
    if (F->bad_x) {
      if (tid == 0) {
        if constexpr (LDLQ_MODE) atomicOr(io.status_acc, 2);
        else { const int ri = atomicAdd(&io.meta[0], 1); io.retry[ri] = b; }
      }
      __syncthreads();
      continue;
    }

    // Pass 1: rolled by 32 steps, start = 0, free end (64 steps)
    if (tid == 0) {
      F->pass_is2 = 0; F->pass_shift = 32; F->pass_n_loop = 64;
    }
    __syncthreads();
    run_pass_split_fast<QMODE, BIMODAL, HT_N_V, BUF_UNIQ_V, NT, NSP>();
    if (F->tile_ok) pass0_pick_best_split_fast<QMODE, HT_N_V, BUF_UNIQ_V, NT>();

    // Pass 2: unrolled, start = o_state, end = o_state (60 beam steps + exact 4-step closure)
    if (F->tile_ok) {
      if (tid == 0) {
        F->pass_is2 = 1; F->pass_shift = 0; F->pass_n_loop = 60;
      }
      __syncthreads();
      run_pass_split_fast<QMODE, BIMODAL, HT_N_V, BUF_UNIQ_V, NT, NSP>();
    }
    if (F->tile_ok) {
      close_and_trace_split_fast<QMODE, HT_N_V, BUF_UNIQ_V, NT>(io.states_out);
    }

    if (!F->tile_ok) {
      if (tid == 0) {
        if constexpr (LDLQ_MODE) atomicOr(io.status_acc, 2);
        else { const int ri = atomicAdd(&io.meta[0], 1); io.retry[ri] = b; }
      }
      __syncthreads();
      continue;
    }

    if constexpr (LDLQ_MODE) {
      if (tid < 256) {
        const int p = tid;
        const int t = p >> 2;
        const int v = p & 3;
        const int64_t st = io.states_out[(size_t)b * 64u + (size_t)t];
        const uint32_t x = (uint32_t)st;
        const int fv = (int)((st >> (32 + 4 * v)) & 0xFu);
        const int ph = t & 3;
        const uint32_t cw = sf_coarse_from_ab<QMODE>(x * a.K0[ph], (QMODE == 3) ? (x * a.K1[ph]) : 0u);
        const int cv = (int)((cw >> (8 * v)) & 0xFFu);
        const int qv = a.sc * cv + a.delta * fv;
        const int r = 8 * ((p >> 1) & 1) + 2 * ((p >> 3) & 3) + (p & 1);
        const int col = 16 * b + 8 * ((p >> 2) & 1) + (p >> 5);
        const int idx = r * io.out_dim + col;
        const float sr = __ldg(&io.srow[col]);
        const float bq = __fmul_rn(__fmul_rn(__fsub_rn((float)qv, a.centre), a.unit), sr);
        if (!isfinite(bq)) atomicOr(io.status_acc, 4);
        io.b_q_out[idx] = bq;
        if (io.diff_out != nullptr) {
          io.diff_out[idx] = __fsub_rn(__ldg(&io.b_w[idx]), bq);
        }
      }
      __syncthreads();
    }
  }
}

}  // namespace split_fast
