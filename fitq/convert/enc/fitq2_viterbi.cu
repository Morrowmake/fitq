// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// FITQ 2.0-dev unified GPU tail-biting Viterbi encoder & decoder (fitq2_enc).
//
// Supports all 15 FITQ 2.0-dev codes (fq0p5..fq6) across three u8 families:
//   - V=16 (16 steps/tile): MODE_V16_LIN (0.50), MODE_V16_TERN (0.75)
//   - V=8  (32 steps/tile): MODE_U4_V8 (1.00), MODE_Q2 (1.25, 1.50)
//   - V=4  (64 steps/tile): MODE_Q2 (1.75, 3.00, 3.50), MODE_Q3 (2.00, 2.50, 4.00, 4.50, 5.00, 5.50),
//                           MODE_Q4 (6.00)
//   - Arbitrary cyclic multi-start tail-biting (starts in {1, 2, 4}): runs `starts` evenly spaced
//     phase-aligned cyclic roll starts (roll0 % 4 == 0) completely on GPU and selects the exact
//     minimum-MSE valid tail-biting path per tile.
//   - In-kernel NaN / Inf refusal (status = -999999) and exact split-state packing:
//     states_out[b, t] = uint64_t(coarse_state_u32) | (uint64_t(fine_pack_16b) << 32).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <map>
#include <mutex>
#include <utility>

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

namespace {

constexpr int NT = 256;
constexpr int MAX_K = 2048;
constexpr int MAX_CAND = 4096;
constexpr int MAX_NSTEPS = 64;

// Frozen FITQ shared hash constants (K_FITQ10).
__device__ __constant__ uint32_t D_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ __constant__ uint32_t D_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

enum CoarseMode : int {
    MODE_Q2       = 1,   // V=4 or V=8, 0..30, centre=15.0
    MODE_Q3       = 2,   // V=4, 0..45, centre=22.5
    MODE_Q4       = 3,   // V=4, 0..60, centre=30.0
    MODE_U4_V8    = 16,  // V=8, 0..15, centre=7.5
    MODE_V16_TERN = 17,  // V=16, 0..2, centre=1.0
    MODE_V16_LIN  = 19,  // V=16, 0..3, centre=1.5
};

struct Fitq2Cfg {
    int mode;
    int V;         // 4, 8, or 16
    int L;         // state window bits (<= 32)
    int kS_c;      // coarse bits per step (1..12)
    int f_bits;    // fine planar bits per weight (0..4)
    int sc;        // coarse multiplier
    int delta;     // fine multiplier
    int max_c;     // max coarse byte value (<= 255)
    float centre;
    float unit;
};

__device__ __forceinline__ uint32_t coarse_eval_q(uint32_t x, int ph, int mode, int q) {
    if (mode == MODE_Q2) {
        const uint32_t k = (q == 0) ? D_K0[ph] : D_K1[ph];
        const uint32_t A = x * k;
        return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode == MODE_Q3) {
        const uint32_t A = x * D_K0[ph];
        const uint32_t B = x * D_K1[ph];
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else if (mode == MODE_Q4) {
        const uint32_t A = x * D_K0[ph];
        const uint32_t B = x * D_K1[ph];
        const uint32_t qA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        const uint32_t qB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        return qA + qB;
    } else if (mode == MODE_U4_V8) {
        const uint32_t A = x * D_K0[ph];
        return (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode == MODE_V16_TERN) {
        const uint32_t A = x * D_K0[ph];
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2 * q)) & 0x03030303u;
    } else { // MODE_V16_LIN
        const uint32_t A = x * D_K0[ph];
        return (A >> (2 * q)) & 0x03030303u;
    }
}

__device__ __forceinline__ void bitonic_sort_u64(uint64_t* keys, int m) {
    int P2 = 1;
    while (P2 < m) P2 <<= 1;
    for (int i = m + threadIdx.x; i < P2; i += NT) keys[i] = ~0ull;
    __syncthreads();
    for (int k2 = 2; k2 <= P2; k2 <<= 1) {
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            for (int i = threadIdx.x; i < P2; i += NT) {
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

static inline bool is_valid_mode_v(int64_t mode, int64_t V) {
    if (V == 4)  return mode == MODE_Q2 || mode == MODE_Q3 || mode == MODE_Q4;
    if (V == 8)  return mode == MODE_U4_V8 || mode == MODE_Q2;
    if (V == 16) return mode == MODE_V16_TERN || mode == MODE_V16_LIN;
    return false;
}

__global__ void __launch_bounds__(NT) fitq2_viterbi_pass_kernel(
    const float* __restrict__ X,          // [B, nsteps, V]
    const uint32_t* __restrict__ start_g, // [B] (nullptr -> 0)
    const uint32_t* __restrict__ end_g,   // [B] (nullptr -> unconstrained)
    int B, int nsteps, int K, int roll_steps, int max_trans,
    Fitq2Cfg cfg,
    uint32_t* __restrict__ g_cost_all,    // [B * max_trans]
    uint32_t* __restrict__ g_tag_all,     // [B * max_trans]
    uint32_t* __restrict__ gl_all,        // [B * nsteps * K]
    uint16_t* __restrict__ gp_all,        // [B * nsteps * K]
    uint32_t* __restrict__ states_out,    // [B * nsteps] (rotated order for pass 1; unrolled canonical for pass 2)
    uint32_t* __restrict__ fine_out,      // [B * nsteps] (unrolled canonical for pass 2; nullable for pass 1)
    uint32_t* __restrict__ overlap_out,   // [B] (nullable; midpoint group when pass 1)
    float* __restrict__ mse_out,          // [B] (nullable)
    int* __restrict__ status_out,         // [B]
    bool unroll_output,
    bool check_prev_status
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    if (check_prev_status && status_out[b] != 0) {
        if (tid == 0 && mse_out != nullptr) mse_out[b] = INFINITY;
        return;
    }
    const int tab_stride = (cfg.V == 16) ? 16 : 256;
    const int n_vals = nsteps * cfg.V;

    extern __shared__ uint64_t smem64[];
    uint64_t* keys      = smem64;                                         // [MAX_CAND] = 32 KB
    uint32_t* s32       = reinterpret_cast<uint32_t*>(keys + MAX_CAND);
    uint32_t* cand_u    = s32;                                            // [MAX_CAND] = 16 KB
    uint32_t* cand_tag  = cand_u + MAX_CAND;                              // [MAX_CAND] = 16 KB
    uint32_t* bG        = cand_tag + MAX_CAND;                            // [MAX_K]    = 8 KB
    float*    bM        = reinterpret_cast<float*>(bG + MAX_K);           // [MAX_K]    = 8 KB
    float*    tab_err   = bM + MAX_K;                                     // [8 * 256]  = 8 KB
    uint32_t* hist      = reinterpret_cast<uint32_t*>(tab_err + 8 * 256); // [256]      = 1 KB
    uint32_t* s_red     = hist + 256;                                     // [NT]       = 1 KB
    uint32_t* s_red2    = s_red + NT;                                     // [NT]       = 1 KB
    uint32_t* s_meta    = s_red2 + NT;                                    // [16]       = 64 B

    uint32_t* g_cost = g_cost_all + (size_t)b * max_trans;
    uint32_t* g_tag  = g_tag_all  + (size_t)b * max_trans;
    uint32_t* gl     = gl_all     + (size_t)b * nsteps * K;
    uint16_t* gp     = gp_all     + (size_t)b * nsteps * K;
    const float* xb  = X          + (size_t)b * n_vals;

    // Fast in-kernel NaN / Inf check over the sequence's targets.
    if (tid == 0) s_meta[10] = 0u;
    __syncthreads();
    for (int i = tid; i < n_vals; i += NT) {
        if (!isfinite(xb[i])) atomicOr(&s_meta[10], 1u);
    }
    __syncthreads();
    if (s_meta[10] != 0u) {
        if (tid == 0) {
            status_out[b] = -999999;
            if (mse_out) mse_out[b] = INFINITY;
        }
        return;
    }

    const int LG = cfg.L - cfg.kS_c;
    const uint32_t maskL = (cfg.L == 32) ? 0xFFFFFFFFu : ((1u << cfg.L) - 1u);
    const uint32_t maskG = (LG == 32) ? 0xFFFFFFFFu : ((1u << LG) - 1u);
    const uint32_t g0 = start_g ? (start_g[b] & maskG) : 0u;
    const bool has_end = (end_g != nullptr);
    const uint32_t ge = has_end ? (end_g[b] & maskG) : 0u;
    const int nF = 1 << cfg.f_bits;

    if (tid == 0) {
        bG[0] = g0;
        bM[0] = 0.0f;
        s_meta[0] = 1;
        status_out[b] = 0;
    }
    __syncthreads();

    for (int t = 0; t < nsteps; ++t) {
        const int tx = (t + roll_steps) % nsteps;
        const int ph = tx & 3;

        if (tid <= cfg.max_c) {
            const int base_q = cfg.sc * tid;
            for (int v = 0; v < cfg.V; ++v) {
                const float xv = xb[cfg.V * tx + v];
                float best_e = INFINITY;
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
        for (int i = tid; i < N_trans; i += NT) {
            const int slot = i >> ns_bits;
            const uint32_t si = (uint32_t)(i & (ns - 1));
            const uint32_t sym = (si << c_bits) | forced_low;
            const uint32_t s = ((bG[slot] << cfg.kS_c) | sym) & maskL;
            const uint32_t cw0 = coarse_eval_q(s, ph, cfg.mode, 0);
            float step_e = tab_err[0 * tab_stride + (cw0 & 0xFFu)];
            step_e = __fadd_rn(step_e, tab_err[1 * tab_stride + ((cw0 >> 8) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[2 * tab_stride + ((cw0 >> 16) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[3 * tab_stride + ((cw0 >> 24) & 0xFFu)]);
            if (cfg.V >= 8) {
                const uint32_t cw1 = coarse_eval_q(s, ph, cfg.mode, 1);
                step_e = __fadd_rn(step_e, tab_err[4 * tab_stride + (cw1 & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[5 * tab_stride + ((cw1 >> 8) & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[6 * tab_stride + ((cw1 >> 16) & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[7 * tab_stride + ((cw1 >> 24) & 0xFFu)]);
            }
            if (cfg.V == 16) {
                const uint32_t cw2 = coarse_eval_q(s, ph, cfg.mode, 2);
                const uint32_t cw3 = coarse_eval_q(s, ph, cfg.mode, 3);
                step_e = __fadd_rn(step_e, tab_err[8  * tab_stride + (cw2 & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[9  * tab_stride + ((cw2 >> 8) & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[10 * tab_stride + ((cw2 >> 16) & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[11 * tab_stride + ((cw2 >> 24) & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[12 * tab_stride + (cw3 & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[13 * tab_stride + ((cw3 >> 8) & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[14 * tab_stride + ((cw3 >> 16) & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[15 * tab_stride + ((cw3 >> 24) & 0xFFu)]);
            }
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
        for (int off = NT >> 1; off > 0; off >>= 1) {
            if (tid < off) {
                if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
            }
            __syncthreads();
        }

        const int K_cap = MAX_CAND;
        const int K_over = (N_trans < K_cap) ? N_trans : K_cap;

        if (N_trans <= K_over) {
            for (int i = tid; i < N_trans; i += NT) {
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
                const uint32_t lo = s_meta[3];
                const uint32_t hi = s_meta[4];
                if (lo >= hi) break;
                const uint32_t diff = hi - lo;
                const int hb = 31 - __clz(diff);
                const int sh = (hb > 7) ? (hb - 7) : 0;
                hist[tid] = 0;
                __syncthreads();
                for (int i = tid; i < N_trans; i += NT) {
                    const uint32_t u = g_cost[i];
                    if (u >= lo && u <= hi) {
                        const uint32_t bin = (u - lo) >> sh;
                        atomicAdd(&hist[bin], 1u);
                    }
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
                    s_meta[3] = new_lo;
                    s_meta[4] = new_hi;
                    s_meta[5] = need - cum;
                }
                __syncthreads();
            }

            const uint32_t u_th = s_meta[3];
            if (tid == 0) { s_meta[6] = 0; s_meta[7] = 0; }
            __syncthreads();

            for (int i = tid; i < N_trans; i += NT) {
                const uint32_t u = g_cost[i];
                if (u < u_th) {
                    const uint32_t pos = atomicAdd(&s_meta[6], 1u);
                    if (pos < (uint32_t)K_over) {
                        cand_u[pos] = u;
                        cand_tag[pos] = g_tag[i];
                    }
                }
            }
            __syncthreads();
            const uint32_t n_lt = s_meta[6];
            if (n_lt < (uint32_t)K_over) {
                // Deterministic tie selection on u == u_th: pick the exact rem_tie transitions
                // with smallest next-state s (4-pass radix select on s, zero arrival-order dependence).
                const uint32_t rem_tie = (uint32_t)K_over - n_lt;
                uint32_t s_lmin = 0xFFFFFFFFu;
                uint32_t s_lmax = 0u;
                for (int i = tid; i < N_trans; i += NT) {
                    if (g_cost[i] == u_th) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                        if (sv < s_lmin) s_lmin = sv;
                        if (sv > s_lmax) s_lmax = sv;
                    }
                }
                s_red[tid] = s_lmin;
                s_red2[tid] = s_lmax;
                __syncthreads();
                for (int off = NT >> 1; off > 0; off >>= 1) {
                    if (tid < off) {
                        if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                        if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    s_meta[11] = s_red[0];
                    s_meta[12] = s_red2[0];
                    s_meta[13] = rem_tie;
                }
                __syncthreads();
                for (int pass = 0; pass < 4; ++pass) {
                    const uint32_t lo = s_meta[11];
                    const uint32_t hi = s_meta[12];
                    if (lo >= hi) break;
                    const uint32_t diff = hi - lo;
                    const int hb = 31 - __clz(diff);
                    const int sh = (hb > 7) ? (hb - 7) : 0;
                    hist[tid] = 0;
                    __syncthreads();
                    for (int i = tid; i < N_trans; i += NT) {
                        if (g_cost[i] == u_th) {
                            const uint32_t tag = g_tag[i];
                            const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                            if (sv >= lo && sv <= hi) {
                                atomicAdd(&hist[(sv - lo) >> sh], 1u);
                            }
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
                        s_meta[11] = new_lo;
                        s_meta[12] = new_hi;
                        s_meta[13] = need - cum;
                    }
                    __syncthreads();
                }
                const uint32_t s_th = s_meta[11];
                for (int i = tid; i < N_trans; i += NT) {
                    if (g_cost[i] == u_th) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                        if (sv < s_th) {
                            const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                            if (pos < rem_tie) {
                                cand_u[n_lt + pos] = u_th;
                                cand_tag[n_lt + pos] = tag;
                            }
                        }
                    }
                }
                __syncthreads();
                for (int i = tid; i < N_trans; i += NT) {
                    if (g_cost[i] == u_th) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                        if (sv == s_th) {
                            const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                            if (pos < rem_tie) {
                                cand_u[n_lt + pos] = u_th;
                                cand_tag[n_lt + pos] = tag;
                            }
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

        // Deterministic deduplication by g = s & maskG (tie-break: smallest s),
        // then deterministic top-K selection by (cost_u32, g).
        const int m = (int)s_meta[8];
        for (int i = tid; i < m; i += NT) {
            const uint32_t tag = cand_tag[i];
            const int slot = (int)(tag >> 12);
            const uint32_t sym = tag & 0xFFFu;
            const uint32_t g = (((bG[slot] << cfg.kS_c) | sym) & maskL) & maskG;
            keys[i] = ((uint64_t)g << 13) | (uint64_t)i;
        }
        __syncthreads();
        bitonic_sort_u64(keys, m);

        // Write dedup decisions into g_cost/g_tag (indexed by sorted position i) before rewriting keys[],
        // so threads reading keys[i-1] / keys[j] never race with writes to keys[].
        for (int i = tid; i < m; i += NT) {
            g_cost[i] = 0xFFFFFFFFu;
            g_tag[i] = 0u;
        }
        __syncthreads();

        for (int i = tid; i < m; i += NT) {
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
                            best_u = uj;
                            best_s = sj;
                            best_pos = j;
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

        for (int i = tid; i < m; i += NT) {
            const uint32_t u_i = g_cost[i];
            if (u_i == 0xFFFFFFFFu) {
                keys[i] = ~0ull;
            } else {
                // Rank `i` is strictly monotonic with g across surviving heads!
                keys[i] = ((uint64_t)u_i << 26) | ((uint64_t)i << 13) | (uint64_t)g_tag[i];
            }
        }
        __syncthreads();
        bitonic_sort_u64(keys, m);

        const int Knext = (m < K) ? m : K;
        for (int k = tid; k < Knext; k += NT) {
            const uint64_t kv = keys[k];
            const uint32_t u = (uint32_t)(kv >> 26);
            const uint32_t idx = (uint32_t)(kv & 0x1FFFu);
            if (kv == ~0ull || u == 0xFFFFFFFFu) {
                g_cost[k] = 0xFFFFFFFFu;
                g_tag[k] = 0u;
            } else {
                const uint32_t tag = cand_tag[idx];
                const int slot = (int)(tag >> 12);
                const uint32_t sym = tag & 0xFFFu;
                const uint32_t s = ((bG[slot] << cfg.kS_c) | sym) & maskL;
                g_cost[k] = u;
                g_tag[k] = s;
                gl[t * K + k] = s;
                gp[t * K + k] = (uint16_t)slot;
            }
        }
        __syncthreads();

        if (tid == 0) s_meta[9] = 0;
        __syncthreads();
        for (int k = tid; k < Knext; k += NT) {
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
            status_out[b] = -1;
            if (mse_out) mse_out[b] = INFINITY;
            return;
        }
        int cur = 0;
        uint32_t st_rev[MAX_NSTEPS];
        for (int t = nsteps - 1; t >= 0; --t) {
            st_rev[t] = gl[t * K + cur];
            cur = (int)gp[t * K + cur];
        }
        if (has_end && ((st_rev[nsteps - 1] & maskG) != ge)) {
            status_out[b] = -2;
        }
        if (overlap_out != nullptr) {
            const int mid_step = (nsteps / 2) - 1;
            overlap_out[b] = st_rev[mid_step] & maskG;
        }
        if (!unroll_output) {
            if (states_out != nullptr) {
                for (int t = 0; t < nsteps; ++t) {
                    states_out[(size_t)b * nsteps + t] = st_rev[t];
                }
            }
            return;
        }
        double se = 0.0;
        const int nq = cfg.V >> 2;
        for (int t = 0; t < nsteps; ++t) {
            const int tx = (t + roll_steps) % nsteps;
            const int ph = tx & 3;
            uint32_t fpack = 0u;
            for (int q = 0; q < nq; ++q) {
                const uint32_t cw = coarse_eval_q(st_rev[t], ph, cfg.mode, q);
                for (int e = 0; e < 4; ++e) {
                    const int v = 4 * q + e;
                    const int cv = (int)((cw >> (8 * e)) & 0xFFu);
                    const float xv = xb[cfg.V * tx + v];
                    float best_e = INFINITY;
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
            states_out[(size_t)b * nsteps + tx] = st_rev[t];
            if (fine_out != nullptr) {
                fine_out[(size_t)b * nsteps + tx] = fpack;
            }
        }
        if (mse_out != nullptr) {
            mse_out[b] = (float)(se / (double)n_vals);
        }
    }
}

__global__ void fitq2_merge_best_kernel(
    const uint32_t* __restrict__ cand_st,   // [B, nsteps]
    const uint32_t* __restrict__ cand_fine, // [B, nsteps]
    const float* __restrict__ cand_mse,     // [B]
    const int* __restrict__ cand_stat,      // [B]
    int B, int nsteps, bool first_start, bool has_fine,
    int64_t* __restrict__ best_states,      // [B, nsteps]
    float* __restrict__ best_mse,           // [B]
    int* __restrict__ best_stat             // [B]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int st = cand_stat[b];
    const float mse = cand_mse[b];
    if (first_start) {
        best_stat[b] = st;
        if (st == 0) {
            best_mse[b] = mse;
            for (int t = 0; t < nsteps; ++t) {
                const uint64_t c = (uint64_t)cand_st[(size_t)b * nsteps + t];
                const uint64_t f = has_fine ? (uint64_t)cand_fine[(size_t)b * nsteps + t] : 0ull;
                best_states[(size_t)b * nsteps + t] = (int64_t)(c | (f << 32));
            }
        } else {
            best_mse[b] = INFINITY;
            for (int t = 0; t < nsteps; ++t) {
                best_states[(size_t)b * nsteps + t] = 0;
            }
        }
        return;
    }
    if (st == -999999) {
        best_stat[b] = -999999;
        best_mse[b] = INFINITY;
        for (int t = 0; t < nsteps; ++t) {
            best_states[(size_t)b * nsteps + t] = 0;
        }
        return;
    }
    if (best_stat[b] == -999999) return;
    const bool cand_ok = (st == 0);
    const bool best_ok = (best_stat[b] == 0);
    if (cand_ok && (!best_ok || mse < best_mse[b])) {
        best_mse[b] = mse;
        best_stat[b] = 0;
        for (int t = 0; t < nsteps; ++t) {
            const uint64_t c = (uint64_t)cand_st[(size_t)b * nsteps + t];
            const uint64_t f = has_fine ? (uint64_t)cand_fine[(size_t)b * nsteps + t] : 0ull;
            best_states[(size_t)b * nsteps + t] = (int64_t)(c | (f << 32));
        }
    }
}

__global__ void fitq2_decode_kernel(
    const int64_t* __restrict__ states, // [N_seq * nsteps]
    int64_t total, int64_t nsteps, int par0,
    Fitq2Cfg cfg,
    uint8_t* __restrict__ q_out         // [N_seq * nsteps * V]
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = (int)(idx % nsteps);
    const int ph = (t + par0) & 3;
    const uint64_t packed = (uint64_t)states[idx];
    const uint32_t s = (uint32_t)(packed & 0xFFFFFFFFull);
    const uint32_t fp = (uint32_t)((packed >> 32) & 0xFFFFull);
    const int nq = cfg.V >> 2;
    uint8_t* dst = q_out + (size_t)idx * cfg.V;
    for (int q = 0; q < nq; ++q) {
        const uint32_t cw = coarse_eval_q(s, ph, cfg.mode, q);
        for (int e = 0; e < 4; ++e) {
            const int v = 4 * q + e;
            const int cv = (int)((cw >> (8 * e)) & 0xFFu);
            const int fv = (cfg.f_bits > 0 && v < 4) ? (int)((fp >> (4 * v)) & 0xFu) : 0;
            dst[v] = (uint8_t)(cfg.sc * cv + cfg.delta * fv);
        }
    }
}

size_t smem_bytes() {
    return (size_t)MAX_CAND * sizeof(uint64_t)
         + (size_t)MAX_CAND * sizeof(uint32_t) * 2
         + (size_t)MAX_K * sizeof(uint32_t) * 2
         + (size_t)(8 * 256) * sizeof(float)
         + (size_t)(256 + 2 * NT + 16) * sizeof(uint32_t);
}

struct DeviceWorkspace {
    at::Tensor g_cost;
    at::Tensor g_tag;
    at::Tensor gl;
    at::Tensor gp;
    at::Tensor st_tmp;
    at::Tensor fi_tmp;
    at::Tensor ov_tmp;
    at::Tensor mse_tmp;
    at::Tensor stat_tmp;
    at::Tensor best_mse;
};

std::mutex g_ws_mu;
std::map<std::pair<int, uintptr_t>, DeviceWorkspace> g_ws;
std::map<int, bool> g_smem_configured;

static inline cudaError_t check_cuda_clear(cudaError_t err) {
    if (err != cudaSuccess) (void)cudaGetLastError();
    return err;
}

static inline cudaError_t fitq2_get_max_smem_per_block(int* out, int dev) {
#ifdef __HIP_PLATFORM_AMD__
    int warp_size = 0;
    hipError_t werr = hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, dev);
    if (werr != hipSuccess) return werr;
    TORCH_CHECK(warp_size == 32,
                "fitq2_enc: ROCm/HIP encoder requires Wave32 (warpSize == 32, RDNA gfx10xx/gfx11xx/gfx12xx), "
                "got warpSize=", warp_size, " on device ", dev, " (CDNA Wave64 GPUs are not supported)");
    return hipDeviceGetAttribute(out, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
#else
    int optin = 0;
    cudaError_t err = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (err == cudaSuccess && optin > 0) {
        *out = optin;
        return cudaSuccess;
    }
    (void)cudaGetLastError();
    return cudaDeviceGetAttribute(out, cudaDevAttrMaxSharedMemoryPerBlock, dev);
#endif
}

void ensure_smem_for_device(int dev) {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    if (g_smem_configured[dev]) return;
    const size_t sz = smem_bytes();
    int max_smem = 0;
    cudaError_t qerr = check_cuda_clear(fitq2_get_max_smem_per_block(&max_smem, dev));
    TORCH_CHECK(qerr == cudaSuccess,
                "fitq2_enc: failed to query max dynamic shared memory on device ", dev, ": ",
                cudaGetErrorString(qerr));
    TORCH_CHECK(max_smem > 0 && (size_t)max_smem >= sz,
                "fitq2_enc: dynamic shared memory requirement (", sz, " B) exceeds device ", dev,
                " limit (", max_smem, " B); use the compact fused FITQ 2.0 encoder (<= 48 KiB SMEM) "
                "or a GPU with >= ", sz, " B shared memory per block");
#if !defined(__HIP_PLATFORM_AMD__)
    cudaError_t err = check_cuda_clear(cudaFuncSetAttribute(
        fitq2_viterbi_pass_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)sz
    ));
    TORCH_CHECK(err == cudaSuccess, "fitq2_enc: cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
#endif
    g_smem_configured[dev] = true;
}

void clear_workspace() {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    g_ws.clear();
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
    TORCH_CHECK(X.is_cuda(), "fitq2_enc.encode_tiles: X must be a CUDA tensor");
    TORCH_CHECK(X.dtype() == torch::kFloat32, "fitq2_enc.encode_tiles: X must be float32");
    TORCH_CHECK(X.dim() == 3, "fitq2_enc.encode_tiles: X must be [B, nsteps, V]");
    X = X.contiguous();
    const int64_t B = X.size(0);
    const int64_t nsteps = X.size(1);
    TORCH_CHECK(X.size(2) == V, "fitq2_enc.encode_tiles: X.size(2) != V");
    TORCH_CHECK(V == 4 || V == 8 || V == 16, "fitq2_enc.encode_tiles: V must be 4, 8, or 16");
    TORCH_CHECK(is_valid_mode_v(mode, V), "fitq2_enc.encode_tiles: invalid (mode, V) combination");
    TORCH_CHECK(nsteps >= 4 && nsteps <= MAX_NSTEPS && (nsteps % 4 == 0),
                "fitq2_enc.encode_tiles: nsteps must be in 4..64 and a multiple of 4");
    TORCH_CHECK(K >= 1 && K <= MAX_K, "fitq2_enc.encode_tiles: K must be in 1..2048");
    TORCH_CHECK(kS_c >= 1 && kS_c <= 12, "fitq2_enc.encode_tiles: kS_c must be in 1..12");
    TORCH_CHECK(L >= kS_c && L <= 32, "fitq2_enc.encode_tiles: L must be in kS_c..32");
    TORCH_CHECK(f_bits >= 0 && f_bits <= 4, "fitq2_enc.encode_tiles: f_bits must be in 0..4");
    TORCH_CHECK(max_c >= 0 && max_c <= 255 && !(V == 16 && max_c > 15),
                "fitq2_enc.encode_tiles: max_c out of range for V");
    TORCH_CHECK(starts == 1 || starts == 2 || starts == 4, "fitq2_enc.encode_tiles: starts must be 1, 2, or 4");

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
    auto opts_u32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
    auto opts_u16 = torch::TensorOptions().dtype(torch::kInt16).device(X.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());

    at::Tensor best_states = torch::empty({B, nsteps}, opts_i64);
    at::Tensor best_stat = torch::zeros({B}, opts_i32);
    if (B == 0) {
        return {best_states, best_stat};
    }

    c10::cuda::CUDAGuard device_guard(X.device());
    const int dev = X.get_device();
    ensure_smem_for_device(dev);
    const size_t shmem = smem_bytes();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    Fitq2Cfg cfg;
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

    const int64_t max_trans = K * (1LL << kS_c);
    // Bound temporary scratch to ~1.5 GiB per chunk so large batches stay VRAM-safe.
    const int64_t bytes_per_tile = max_trans * 8 + nsteps * K * 6 + nsteps * 16 + 64;
    int64_t chunk = (1536LL << 20) / std::max<int64_t>(1, bytes_per_tile);
    if (chunk < 1) chunk = 1;
    if (chunk > B) chunk = B;

    DeviceWorkspace ws_local;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        DeviceWorkspace& ws = g_ws[{dev, reinterpret_cast<uintptr_t>(stream)}];
        auto ensure_1d = [](at::Tensor& t, int64_t n, const torch::TensorOptions& o) {
            if (!t.defined() || t.numel() < n) t = torch::empty({n}, o);
        };
        ensure_1d(ws.g_cost, chunk * max_trans, opts_u32);
        ensure_1d(ws.g_tag,  chunk * max_trans, opts_u32);
        ensure_1d(ws.gl,     chunk * nsteps * K, opts_u32);
        ensure_1d(ws.gp,     chunk * nsteps * K, opts_u16);
        ensure_1d(ws.st_tmp, chunk * nsteps, opts_u32);
        ensure_1d(ws.fi_tmp, chunk * nsteps, opts_u32);
        ensure_1d(ws.ov_tmp, chunk, opts_u32);
        ensure_1d(ws.mse_tmp, chunk, opts_f32);
        ensure_1d(ws.stat_tmp, chunk, opts_i32);
        ensure_1d(ws.best_mse, chunk, opts_f32);
        ws_local = ws;
    }

    // Build distinct phase-aligned cyclic roll offsets (multiples of 4).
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

    const bool has_fine = (f_bits > 0);
    const float* X_ptr = X.data_ptr<float>();
    int64_t* out_st_ptr = best_states.data_ptr<int64_t>();
    int* out_stat_ptr = best_stat.data_ptr<int>();

    uint32_t* d_gcost = reinterpret_cast<uint32_t*>(ws_local.g_cost.data_ptr<int32_t>());
    uint32_t* d_gtag  = reinterpret_cast<uint32_t*>(ws_local.g_tag.data_ptr<int32_t>());
    uint32_t* d_gl    = reinterpret_cast<uint32_t*>(ws_local.gl.data_ptr<int32_t>());
    uint16_t* d_gp    = reinterpret_cast<uint16_t*>(ws_local.gp.data_ptr<int16_t>());
    uint32_t* d_st    = reinterpret_cast<uint32_t*>(ws_local.st_tmp.data_ptr<int32_t>());
    uint32_t* d_fi    = reinterpret_cast<uint32_t*>(ws_local.fi_tmp.data_ptr<int32_t>());
    uint32_t* d_ov    = reinterpret_cast<uint32_t*>(ws_local.ov_tmp.data_ptr<int32_t>());
    float*    d_mse   = ws_local.mse_tmp.data_ptr<float>();
    int*      d_stat  = ws_local.stat_tmp.data_ptr<int32_t>();
    float*    d_bmse  = ws_local.best_mse.data_ptr<float>();

    for (int64_t off = 0; off < B; off += chunk) {
        const int bc = (int)std::min<int64_t>(chunk, B - off);
        const float* x_chunk = X_ptr + off * nsteps * V;

        for (int s = 0; s < n_starts; ++s) {
            const int roll0 = rolls[s];
            const int roll1 = (roll0 + (int)nsteps / 2) % (int)nsteps;

            // Pass 1: rolled by roll0 + nsteps/2, unconstrained; extract midpoint overlap group.
            fitq2_viterbi_pass_kernel<<<bc, NT, shmem, stream>>>(
                x_chunk, nullptr, nullptr, bc, (int)nsteps, (int)K, roll1, (int)max_trans, cfg,
                d_gcost, d_gtag, d_gl, d_gp, nullptr, nullptr, d_ov, nullptr, d_stat, false, false
            );

            // Pass 2: rolled by roll0, constrained start = end = overlap, unrolled to canonical order.
            fitq2_viterbi_pass_kernel<<<bc, NT, shmem, stream>>>(
                x_chunk, d_ov, d_ov, bc, (int)nsteps, (int)K, roll0, (int)max_trans, cfg,
                d_gcost, d_gtag, d_gl, d_gp, d_st, d_fi, nullptr, d_mse, d_stat, true, true
            );

            // Merge minimum-MSE valid tail-biting tile across starts.
            const int m_blocks = (bc + 255) / 256;
            fitq2_merge_best_kernel<<<m_blocks, 256, 0, stream>>>(
                d_st, d_fi, d_mse, d_stat, bc, (int)nsteps, (s == 0), has_fine,
                out_st_ptr + off * nsteps, d_bmse, out_stat_ptr + off
            );
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {best_states, best_stat};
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
    TORCH_CHECK(states.is_cuda(), "fitq2_enc.decode: states must be a CUDA tensor");
    TORCH_CHECK(states.dtype() == torch::kInt64, "fitq2_enc.decode: states must be int64");
    TORCH_CHECK(states.dim() >= 1, "fitq2_enc.decode: states must have dim >= 1");
    TORCH_CHECK(V == 4 || V == 8 || V == 16, "fitq2_enc.decode: V must be 4, 8, or 16");
    TORCH_CHECK(is_valid_mode_v(mode, V), "fitq2_enc.decode: invalid (mode, V) combination");
    TORCH_CHECK(f_bits >= 0 && f_bits <= 4, "fitq2_enc.decode: f_bits must be in 0..4");
    states = states.contiguous();
    const int64_t nsteps = states.size(-1);
    const int64_t N_seq = states.numel() / std::max<int64_t>(1, nsteps);

    std::vector<int64_t> out_shape(states.sizes().begin(), states.sizes().end());
    out_shape.push_back(V);
    at::Tensor q_out = torch::empty(out_shape, torch::TensorOptions().dtype(torch::kUInt8).device(states.device()));
    if (states.numel() == 0) return q_out;

    Fitq2Cfg cfg{};
    cfg.mode = (int)mode;
    cfg.V = (int)V;
    cfg.f_bits = (int)f_bits;
    cfg.sc = (int)sc;
    cfg.delta = (int)delta;

    c10::cuda::CUDAGuard device_guard(states.device());
    const int64_t total = N_seq * nsteps;
    const int64_t grid = (total + 255) / 256;
    TORCH_CHECK(grid <= INT32_MAX, "fitq2_enc.decode: grid exceeds 32-bit block count");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(states.get_device());
    fitq2_decode_kernel<<<(int)grid, 256, 0, stream>>>(
        states.data_ptr<int64_t>(), total, nsteps, (int)par0, cfg, q_out.data_ptr<uint8_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return q_out;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode_tiles", &encode_tiles, "FITQ 2.0-dev tail-biting Viterbi encoder with cyclic multi-start");
    m.def("decode", &decode, "FITQ 2.0-dev u8 decoder");
    m.def("smem_bytes", []() -> int64_t { return (int64_t)smem_bytes(); },
          "Dynamic shared memory requirement (bytes) of fitq2_viterbi_pass_kernel");
    m.def("clear_workspace", &clear_workspace, "Release cached device workspace buffers");
}
