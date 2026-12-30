// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// Shared CUDA & Wave32 ROCm/HIP primitives, coarse evaluators, exact tail-biting
// Viterbi pass/fallback helpers, multi-start merge, fused LDLQ IO kernels, and
// host validation utilities for all FITQ 2.0 encoders.
//
// Portability note: this header intentionally avoids un-hipified CUDA runtime
// API symbols (cudaStream_t, CUDAGuard, C10_CUDA_*, <cuda_runtime.h>) so it
// compiles cleanly on both NVIDIA CUDA (nvcc) and AMD ROCm/HIP (hipcc) without
// requiring in-place hipification of header files.

#pragma once

#include <torch/extension.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <algorithm>
#include <vector>

#define FITQ2_INF __int_as_float(0x7F800000)

#ifdef __HIP_PLATFORM_AMD__
#ifndef WARP_MASK
#define WARP_MASK 0xFFFFFFFFull
#endif
#define FITQ2_GRID_CONST
#define FITQ2_SYNCWARP() asm volatile("" ::: "memory")
#else
#ifndef WARP_MASK
#define WARP_MASK 0xFFFFFFFFu
#endif
#define FITQ2_GRID_CONST __grid_constant__
#define FITQ2_SYNCWARP() __syncwarp(WARP_MASK)
#endif

// ============================================================================
// Common Constants, Modes, Config & Frozen Hash Constants
// ============================================================================

static constexpr int FITQ2_NT_FB = 256;
static constexpr int FITQ2_MAX_K = 2048;
static constexpr int FITQ2_MAX_CAND = 4096;
static constexpr int FITQ2_MAX_NSTEPS = 64;
static constexpr int FITQ2_NBIN_SEL = 512;
static constexpr float FITQ2_X_LIMIT = 1e15f;
static constexpr int FITQ2_STATUS_NONFINITE = -999999;

// Frozen FITQ shared hash constants (K_FITQ10).
static __device__ __constant__ uint32_t D_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t D_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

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

inline __host__ __device__ bool fitq2_is_valid_mode_v(int64_t mode, int64_t V) {
    if (V == 4)  return mode == MODE_Q2 || mode == MODE_Q3 || mode == MODE_Q4;
    if (V == 8)  return mode == MODE_U4_V8 || mode == MODE_Q2;
    if (V == 16) return mode == MODE_V16_TERN || mode == MODE_V16_LIN;
    return false;
}

__device__ __forceinline__ uint32_t fitq2_coarse_eval_q(uint32_t x, int ph, int mode, int q) {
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

// ============================================================================
// Portable Low-Level PTX / Wave32 HIP Warp & SMEM Primitives
// ============================================================================

#if defined(__HIP_PLATFORM_AMD__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
#ifdef __HIP_PLATFORM_AMD__
using fitq2_warp_mask_t = unsigned long long;
#else
using fitq2_warp_mask_t = unsigned;
#endif
__device__ __forceinline__ int fitq2_shfl_reduce_add_sync(fitq2_warp_mask_t mask, int val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(mask, val, off);
    return val;
}

__device__ __forceinline__ uint32_t fitq2_shfl_reduce_min_sync(fitq2_warp_mask_t mask, uint32_t val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(mask, val, off);
        if (o < val) val = o;
    }
    return val;
}

__device__ __forceinline__ uint32_t fitq2_shfl_reduce_max_sync(fitq2_warp_mask_t mask, uint32_t val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(mask, val, off);
        if (o > val) val = o;
    }
    return val;
}

#ifndef __reduce_add_sync
#define __reduce_add_sync(m, v) fitq2_shfl_reduce_add_sync((m), (v))
#endif
#ifndef __reduce_min_sync
#define __reduce_min_sync(m, v) fitq2_shfl_reduce_min_sync((m), (v))
#endif
#ifndef __reduce_max_sync
#define __reduce_max_sync(m, v) fitq2_shfl_reduce_max_sync((m), (v))
#endif
#endif

__device__ __forceinline__ uint32_t fitq2_lanemask_lt() {
#ifdef __HIP_PLATFORM_AMD__
    return (1u << (threadIdx.x & 31u)) - 1u;
#else
    uint32_t r;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(r));
    return r;
#endif
}

__device__ __forceinline__ uint32_t fitq2_smem_off(const void* p, const unsigned char* smem_base) {
#ifdef __HIP_PLATFORM_AMD__
    return static_cast<uint32_t>(reinterpret_cast<const unsigned char*>(p) - smem_base);
#else
    (void)smem_base;
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#endif
}

__device__ __forceinline__ uint4 fitq2_ld_smem_u4(uint32_t off, const unsigned char* smem_base) {
#ifdef __HIP_PLATFORM_AMD__
    return *reinterpret_cast<const uint4*>(smem_base + off);
#else
    (void)smem_base;
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(off));
    return v;
#endif
}

__device__ __forceinline__ uint2 fitq2_ld_smem_u2(uint32_t off, const unsigned char* smem_base) {
#ifdef __HIP_PLATFORM_AMD__
    return *reinterpret_cast<const uint2*>(smem_base + off);
#else
    (void)smem_base;
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "r"(off));
    return v;
#endif
}

__device__ __forceinline__ void fitq2_st_smem_u32(uint32_t off, uint32_t val, unsigned char* smem_base) {
#ifdef __HIP_PLATFORM_AMD__
    *reinterpret_cast<uint32_t*>(smem_base + off) = val;
#else
    (void)smem_base;
    asm volatile("st.shared.u32 [%0], %1;" : : "r"(off), "r"(val) : "memory");
#endif
}

__device__ __forceinline__ uint32_t fitq2_bfind_u32(uint32_t x) {
#ifdef __HIP_PLATFORM_AMD__
    return (x == 0u) ? 0xFFFFFFFFu : (uint32_t)(31 - __clz(x));
#else
    uint32_t r;
    asm("bfind.u32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
#endif
}

__device__ __forceinline__ bool fitq2_elect_one() {
    return (threadIdx.x & 31) == 0;
}

__device__ __forceinline__ uint32_t fitq2_smem_ld_relaxed_u32(const uint32_t* p) {
#ifdef __HIP_PLATFORM_AMD__
    return *reinterpret_cast<const volatile uint32_t*>(p);
#else
    const uint32_t off = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    uint32_t r;
    asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(off));
    return r;
#endif
}

__device__ __forceinline__ void fitq2_smem_red_or_u32(void* p, uint32_t v) {
#ifdef __HIP_PLATFORM_AMD__
    (void)atomicOr(reinterpret_cast<uint32_t*>(p), v);
#else
    const uint32_t off = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("red.shared.or.b32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void fitq2_smem_red_add_s32(int* p, int v) {
#ifdef __HIP_PLATFORM_AMD__
    (void)atomicAdd(p, v);
#else
    const uint32_t off = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("red.shared.add.s32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ int fitq2_smem_atomic_add_s32(int* p, int v) {
#ifdef __HIP_PLATFORM_AMD__
    return atomicAdd(p, v);
#else
    const uint32_t off = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    int old;
    asm volatile("atom.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(off), "r"(v) : "memory");
    return old;
#endif
}

__device__ __forceinline__ uint32_t fitq2_smem_atomic_cas_u32(uint32_t* p, uint32_t cmp, uint32_t val) {
#ifdef __HIP_PLATFORM_AMD__
    return atomicCAS(p, cmp, val);
#else
    const uint32_t off = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    uint32_t old;
    asm volatile("atom.shared.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(old) : "r"(off), "r"(cmp), "r"(val) : "memory");
    return old;
#endif
}

__device__ __forceinline__ void fitq2_smem_red_min_u32(uint32_t* p, uint32_t v) {
#ifdef __HIP_PLATFORM_AMD__
    (void)atomicMin(p, v);
#else
    const uint32_t off = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("red.shared.min.u32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void fitq2_smem_red_max_u32(uint32_t* p, uint32_t v) {
#ifdef __HIP_PLATFORM_AMD__
    (void)atomicMax(p, v);
#else
    const uint32_t off = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("red.shared.max.u32 [%0], %1;" : : "r"(off), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ int fitq2_dp4a_s8(uint32_t a, uint32_t b, int c) {
#ifdef __HIP_PLATFORM_AMD__
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
#elif defined(__GFX10__) && !defined(__gfx1010__) && !defined(__gfx1013__) && !defined(__gfx10_1_generic__)
    return __builtin_amdgcn_sdot4((int)a, (int)b, c, false);
#else
    const int a0 = (int)(int8_t)(a & 0xFFu);
    const int a1 = (int)(int8_t)((a >> 8) & 0xFFu);
    const int a2 = (int)(int8_t)((a >> 16) & 0xFFu);
    const int a3 = (int)(int8_t)((a >> 24) & 0xFFu);
    const int b0 = (int)(int8_t)(b & 0xFFu);
    const int b1 = (int)(int8_t)((b >> 8) & 0xFFu);
    const int b2 = (int)(int8_t)((b >> 16) & 0xFFu);
    const int b3 = (int)(int8_t)((b >> 24) & 0xFFu);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
#else
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#endif
}

__device__ __forceinline__ int fitq2_hist_shift_512(uint32_t span) {
    const int b = 32 - __clz(span);
    return (b > 9) ? (b - 9) : 0;
}

__device__ __forceinline__ int fitq2_hist_shift_n(uint32_t span, int log2_bins) {
    const int b = 32 - __clz(span);
    return (b > log2_bins) ? (b - log2_bins) : 0;
}

template <typename T>
__device__ __forceinline__ void fitq2_warp_bitonic_step(T& val, int lane, int j2, bool ascending) {
    const T other = __shfl_xor_sync(WARP_MASK, val, j2);
    const bool take_min = (((lane & j2) == 0) == ascending);
    val = take_min ? min(val, other) : max(val, other);
}

template <typename T>
__device__ __forceinline__ void fitq2_warp_bitonic_sort32(T& val, int lane, bool final_asc = true) {
    #pragma unroll
    for (int k2 = 2; k2 <= 32; k2 <<= 1) {
        const bool asc = (k2 == 32) ? final_asc : ((lane & k2) == 0);
        #pragma unroll
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            fitq2_warp_bitonic_step(val, lane, j2, asc);
        }
    }
}

template <typename T>
__device__ __forceinline__ void fitq2_warp_bitonic_merge64(T& ka, T& kb, int lane, bool asc) {
    const T lo = min(ka, kb);
    const T hi = max(ka, kb);
    ka = asc ? lo : hi;
    kb = asc ? hi : lo;
    #pragma unroll
    for (int j2 = 16; j2 > 0; j2 >>= 1) {
        fitq2_warp_bitonic_step(ka, lane, j2, asc);
        fitq2_warp_bitonic_step(kb, lane, j2, asc);
    }
}

template <typename T>
__device__ __forceinline__ void fitq2_warp_bitonic_sort64(T& ka, T& kb, int lane, bool asc = true) {
    #pragma unroll
    for (int k2 = 2; k2 <= 16; k2 <<= 1) {
        const bool a_dir = ((lane & k2) == 0);
        #pragma unroll
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            fitq2_warp_bitonic_step(ka, lane, j2, a_dir);
            fitq2_warp_bitonic_step(kb, lane, j2, a_dir);
        }
    }
    #pragma unroll
    for (int j2 = 16; j2 > 0; j2 >>= 1) {
        fitq2_warp_bitonic_step(ka, lane, j2, true);
        fitq2_warp_bitonic_step(kb, lane, j2, false);
    }
    fitq2_warp_bitonic_merge64(ka, kb, lane, asc);
}

template <int N_BINS = 256>
__device__ __forceinline__ void fitq2_scan_hist_w0(
    const int* __restrict__ h, int need, int lane, int& out_eb, int& out_prev, int& out_meb
) {
    int acc = 0, ebl = N_BINS - 1, prev = 0, meb = 0;
    for (int b0 = 0; b0 < N_BINS; b0 += 32) {
        const int hv = h[b0 + lane];
        int inc = hv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(WARP_MASK, inc, off);
            if (lane >= off) inc += y;
        }
        const unsigned hb = __ballot_sync(WARP_MASK, acc + inc >= need);
        if (hb) {
            const int lhit = __ffs(hb) - 1;
            ebl = b0 + lhit;
            prev = acc + __shfl_sync(WARP_MASK, inc - hv, lhit);
            meb = __shfl_sync(WARP_MASK, hv, lhit);
            break;
        }
        acc += __shfl_sync(WARP_MASK, inc, 31);
    }
    out_eb = ebl;
    out_prev = prev;
    out_meb = meb;
}

// ============================================================================
// Exact Reference / Fallback Tail-Biting Viterbi Pass (0-bit Canonical)
// ============================================================================

template <int NT = FITQ2_NT_FB>
__device__ __forceinline__ void fitq2_bitonic_sort_u64(uint64_t* keys, int m) {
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

__device__ __forceinline__ float fitq2_exact_unroll_and_mse(
    const float* __restrict__ xb,
    const uint32_t* __restrict__ st_rev,
    int nsteps, int roll_steps,
    const Fitq2Cfg& cfg,
    int64_t* __restrict__ packed_out,
    uint32_t* __restrict__ states_out,
    uint32_t* __restrict__ fine_out
) {
    const int n_vals = nsteps * cfg.V;
    const int nF = 1 << cfg.f_bits;
    const int nq = cfg.V >> 2;
    double se = 0.0;
    for (int t = 0; t < nsteps; ++t) {
        const int tx = (t + roll_steps) % nsteps;
        const int ph = tx & 3;
        uint32_t fpack = 0u;
        for (int q = 0; q < nq; ++q) {
            const uint32_t cw = fitq2_coarse_eval_q(st_rev[t], ph, cfg.mode, q);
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
        if (packed_out != nullptr) {
            packed_out[tx] = (int64_t)((uint64_t)st_rev[t] | ((uint64_t)fpack << 32));
        }
        if (states_out != nullptr) states_out[tx] = st_rev[t];
        if (fine_out != nullptr) fine_out[tx] = fpack;
    }
    return (float)(se / (double)n_vals);
}

constexpr inline size_t fitq2_exact_smem_bytes(int tab_floats, bool cand_in_smem) {
    return (cand_in_smem
                ? ((size_t)FITQ2_MAX_CAND * sizeof(uint64_t) + (size_t)FITQ2_MAX_CAND * sizeof(uint32_t) * 2)
                : (size_t)0)
         + (size_t)FITQ2_MAX_K * sizeof(uint32_t) * 2
         + (size_t)tab_floats * sizeof(float)
         + (size_t)(256 + 2 * FITQ2_NT_FB + 16) * sizeof(uint32_t);
}

// Single exact Viterbi pass shared by fitq2_viterbi.cu and all three fused fallback kernels.
// Returns uniform per-block status across all threads: 0 (OK), -1 (empty beam), -2 (end mismatch),
// or FITQ2_STATUS_NONFINITE (-999999).
template <int TAB_FLOATS, int FIXED_V = 0, int FIXED_TAB_STRIDE = 0, int NT = FITQ2_NT_FB>
__device__ __forceinline__ int fitq2_exact_viterbi_pass(
    const float* __restrict__ xb,
    uint32_t start_g, bool has_end, uint32_t end_g,
    int nsteps, int K, int roll_steps,
    const Fitq2Cfg& cfg,
    uint32_t* __restrict__ g_cost,
    uint32_t* __restrict__ g_tag,
    uint32_t* __restrict__ gl,
    uint16_t* __restrict__ gp,
    uint64_t* smem64,
    uint64_t* ext_cand64,
    bool check_finite,
    bool unroll_output,
    bool unroll_only_if_ok,
    int64_t* __restrict__ packed_out,
    uint32_t* __restrict__ states_out,
    uint32_t* __restrict__ fine_out,
    float* __restrict__ mse_out,
    uint32_t* __restrict__ overlap_out
) {
    const int tid = threadIdx.x;
    const int V = (FIXED_V > 0) ? FIXED_V : cfg.V;
    const int tab_stride = (FIXED_TAB_STRIDE > 0) ? FIXED_TAB_STRIDE : ((V == 16) ? 16 : 256);
    const int n_vals = nsteps * V;

    uint64_t* keys;
    uint32_t* cand_u;
    uint32_t* cand_tag;
    uint32_t* bG;
    if (ext_cand64 != nullptr) {
        keys     = ext_cand64;
        cand_u   = reinterpret_cast<uint32_t*>(keys + FITQ2_MAX_CAND);
        cand_tag = cand_u + FITQ2_MAX_CAND;
        bG       = reinterpret_cast<uint32_t*>(smem64);
    } else {
        keys     = smem64;
        cand_u   = reinterpret_cast<uint32_t*>(keys + FITQ2_MAX_CAND);
        cand_tag = cand_u + FITQ2_MAX_CAND;
        bG       = cand_tag + FITQ2_MAX_CAND;
    }
    float*    bM      = reinterpret_cast<float*>(bG + FITQ2_MAX_K);
    float*    tab_err = bM + FITQ2_MAX_K;
    uint32_t* hist    = reinterpret_cast<uint32_t*>(tab_err + TAB_FLOATS);
    uint32_t* s_red   = hist + 256;
    uint32_t* s_red2  = s_red + NT;
    uint32_t* s_meta  = s_red2 + NT;

    if (check_finite) {
        if (tid == 0) s_meta[10] = 0u;
        __syncthreads();
        for (int i = tid; i < n_vals; i += NT) {
            if (!isfinite(xb[i])) atomicOr(&s_meta[10], 1u);
        }
        __syncthreads();
        if (s_meta[10] != 0u) {
            if (tid == 0 && mse_out != nullptr) *mse_out = INFINITY;
            __syncthreads();
            return FITQ2_STATUS_NONFINITE;
        }
    }

    const int LG = cfg.L - cfg.kS_c;
    const uint32_t maskL = (cfg.L == 32) ? 0xFFFFFFFFu : ((1u << cfg.L) - 1u);
    const uint32_t maskG = (LG == 32) ? 0xFFFFFFFFu : ((1u << LG) - 1u);
    const uint32_t g0 = start_g & maskG;
    const uint32_t ge = has_end ? (end_g & maskG) : 0u;
    const int nF = 1 << cfg.f_bits;

    if (tid == 0) {
        bG[0] = g0;
        bM[0] = 0.0f;
        s_meta[0] = 1;
    }
    __syncthreads();

    for (int t = 0; t < nsteps; ++t) {
        const int tx = (t + roll_steps) % nsteps;
        const int ph = tx & 3;

        if (tid <= cfg.max_c) {
            const int base_q = cfg.sc * tid;
            for (int v = 0; v < V; ++v) {
                const float xv = xb[V * tx + v];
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
            const uint32_t cw0 = fitq2_coarse_eval_q(s, ph, cfg.mode, 0);
            float step_e = tab_err[0 * tab_stride + (cw0 & 0xFFu)];
            step_e = __fadd_rn(step_e, tab_err[1 * tab_stride + ((cw0 >> 8) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[2 * tab_stride + ((cw0 >> 16) & 0xFFu)]);
            step_e = __fadd_rn(step_e, tab_err[3 * tab_stride + ((cw0 >> 24) & 0xFFu)]);
            if (V >= 8) {
                const uint32_t cw1 = fitq2_coarse_eval_q(s, ph, cfg.mode, 1);
                step_e = __fadd_rn(step_e, tab_err[4 * tab_stride + (cw1 & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[5 * tab_stride + ((cw1 >> 8) & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[6 * tab_stride + ((cw1 >> 16) & 0xFFu)]);
                step_e = __fadd_rn(step_e, tab_err[7 * tab_stride + ((cw1 >> 24) & 0xFFu)]);
            }
            if (V == 16) {
                const uint32_t cw2 = fitq2_coarse_eval_q(s, ph, cfg.mode, 2);
                const uint32_t cw3 = fitq2_coarse_eval_q(s, ph, cfg.mode, 3);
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

        const int K_over = (N_trans < FITQ2_MAX_CAND) ? N_trans : FITQ2_MAX_CAND;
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
                        atomicAdd(&hist[(u - lo) >> sh], 1u);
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
                    const uint64_t nh64 = (uint64_t)new_lo + (uint64_t)span_m;
                    const uint32_t new_hi = (nh64 > (uint64_t)hi) ? hi : (uint32_t)nh64;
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

        const int m = (int)s_meta[8];
        for (int i = tid; i < m; i += NT) {
            const uint32_t tag = cand_tag[i];
            const int slot = (int)(tag >> 12);
            const uint32_t sym = tag & 0xFFFu;
            const uint32_t g = (((bG[slot] << cfg.kS_c) | sym) & maskL) & maskG;
            keys[i] = ((uint64_t)g << 13) | (uint64_t)i;
        }
        __syncthreads();
        fitq2_bitonic_sort_u64<NT>(keys, m);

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
                keys[i] = ((uint64_t)u_i << 26) | ((uint64_t)i << 13) | (uint64_t)g_tag[i];
            }
        }
        __syncthreads();
        fitq2_bitonic_sort_u64<NT>(keys, m);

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
        int stat = 0;
        if (s_meta[0] == 0) {
            stat = -1;
            if (mse_out != nullptr) *mse_out = INFINITY;
        } else {
            int cur = 0;
            uint32_t st_rev[FITQ2_MAX_NSTEPS];
            for (int t = nsteps - 1; t >= 0; --t) {
                st_rev[t] = gl[t * K + cur];
                cur = (int)gp[t * K + cur];
            }
            if (has_end && ((st_rev[nsteps - 1] & maskG) != ge)) {
                stat = -2;
            }
            if (overlap_out != nullptr) {
                const int mid_step = (nsteps / 2) - 1;
                *overlap_out = st_rev[mid_step] & maskG;
            }
            if (!unroll_output) {
                if (states_out != nullptr) {
                    for (int t = 0; t < nsteps; ++t) states_out[t] = st_rev[t];
                }
            } else if (!unroll_only_if_ok || stat == 0) {
                const float mse = fitq2_exact_unroll_and_mse(
                    xb, st_rev, nsteps, roll_steps, cfg, packed_out, states_out, fine_out
                );
                if (mse_out != nullptr) *mse_out = mse;
            }
        }
        s_meta[14] = (uint32_t)stat;
    }
    __syncthreads();
    return (int)s_meta[14];
}

// ============================================================================
// Shared Multi-Start Merge, Decode & Fused LDLQ IO Kernels
// ============================================================================

__device__ __forceinline__ void fitq2_select_best_start(
    const float* __restrict__ cand_mse,
    const int* __restrict__ cand_stat,
    int base, int n_starts,
    int& b_stat, int& b_win
) {
    b_stat = cand_stat[base];
    float b_mse = (b_stat == 0) ? cand_mse[base] : FITQ2_INF;
    b_win = (b_stat == 0) ? 0 : -1;
    if (b_stat != FITQ2_STATUS_NONFINITE) {
        for (int s = 1; s < n_starts; ++s) {
            const int st = cand_stat[base + s];
            if (st == FITQ2_STATUS_NONFINITE) {
                b_stat = FITQ2_STATUS_NONFINITE;
                b_win = -1;
                break;
            }
            if (st == 0) {
                const float mse = cand_mse[base + s];
                if (b_stat != 0 || mse < b_mse) {
                    b_mse = mse;
                    b_stat = 0;
                    b_win = s;
                }
            }
        }
    }
}

template <int _Tag = 0>
__global__ void fitq2_merge_starts_packed_kern(
    const int64_t* __restrict__ cand_st,    // [B * n_starts, nsteps]
    const float* __restrict__ cand_mse,     // [B * n_starts]
    const int* __restrict__ cand_stat,      // [B * n_starts]
    int B, int nsteps, int n_starts,
    int64_t* __restrict__ best_states,      // [B, nsteps]
    int* __restrict__ best_stat             // [B]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int base = b * n_starts;
    int b_stat = 0;
    int b_win = -1;
    fitq2_select_best_start(cand_mse, cand_stat, base, n_starts, b_stat, b_win);
    best_stat[b] = b_stat;
    int64_t* const dst = best_states + (size_t)b * (size_t)nsteps;
    if (b_win >= 0 && b_stat == 0) {
        const int64_t* const src = cand_st + (size_t)(base + b_win) * (size_t)nsteps;
        for (int t = 0; t < nsteps; ++t) dst[t] = src[t];
    } else {
        for (int t = 0; t < nsteps; ++t) dst[t] = 0;
    }
}

template <int _Tag = 0>
__global__ void fitq2_ldlq_scale_in_kern(
    const float* __restrict__ X_raw,
    const float* __restrict__ s_row,
    float* __restrict__ x_scaled,
    int64_t total_elems,
    int64_t x_row_stride
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const int64_t r = idx >> 4;
    const int64_t c = idx & 15;
    x_scaled[idx] = X_raw[r * x_row_stride + c] / s_row[r];
}

template <int _Tag = 0>
__global__ void fitq2_status_acc_kern(
    const int* __restrict__ stat,
    int B,
    int* __restrict__ status_acc
) {
    const int b = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int st = stat[b];
    if (st != 0) {
        const int bit = (st == FITQ2_STATUS_NONFINITE) ? 1 : 2;
        atomicOr(status_acc, bit);
    }
}

template <int _Tag = 0>
__global__ void fitq2_decode_kern(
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
        const uint32_t cw = fitq2_coarse_eval_q(s, ph, cfg.mode, q);
        for (int e = 0; e < 4; ++e) {
            const int v = 4 * q + e;
            const int cv = (int)((cw >> (8 * e)) & 0xFFu);
            const int fv = (cfg.f_bits > 0 && v < 4) ? (int)((fp >> (4 * v)) & 0xFu) : 0;
            dst[v] = (uint8_t)(cfg.sc * cv + cfg.delta * fv);
        }
    }
}

// ============================================================================
// Shared Host Validation & Setup Helpers (CUDA/HIP-agnostic)
// ============================================================================

inline void fitq2_ensure_1d(at::Tensor& t, int64_t n, const torch::TensorOptions& o) {
    if (!t.defined() || t.numel() < n) t = torch::empty({n}, o);
}

inline int fitq2_build_rolls(int64_t starts, int64_t nsteps, int rolls[4]) {
    rolls[0] = rolls[1] = rolls[2] = rolls[3] = 0;
    int n_starts = 0;
    for (int s = 0; s < (int)starts; ++s) {
        int r = ((s * (int)nsteps) / (int)starts) & ~3;
        r %= (int)nsteps;
        bool dup = false;
        for (int j = 0; j < n_starts; ++j) if (rolls[j] == r) dup = true;
        if (!dup) rolls[n_starts++] = r;
    }
    if (n_starts == 0) { rolls[0] = 0; n_starts = 1; }
    return n_starts;
}

inline Fitq2Cfg fitq2_make_cfg(
    int64_t mode, int64_t V, int64_t L, int64_t kS_c, int64_t f_bits,
    int64_t sc, int64_t delta, int64_t max_c, double centre, double unit
) {
    Fitq2Cfg cfg{};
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
    return cfg;
}

inline at::Tensor fitq2_validate_encode_tiles(
    at::Tensor X,
    int64_t K, int64_t starts, int64_t mode, int64_t V,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t max_c,
    int64_t expected_V, int64_t max_c_limit, bool check_work_limit,
    const char* tag
) {
    TORCH_CHECK(X.is_cuda(), tag, ": X must be a CUDA tensor");
    TORCH_CHECK(X.dtype() == torch::kFloat32, tag, ": X must be float32");
    TORCH_CHECK(X.dim() == 3, tag, ": X must be [B, nsteps, V]");
    X = X.contiguous();
    const int64_t B = X.size(0);
    const int64_t nsteps = X.size(1);
    if (expected_V > 0) {
        TORCH_CHECK(V == expected_V && X.size(2) == expected_V, tag, ": requires V == ", expected_V);
    } else {
        TORCH_CHECK(X.size(2) == V, tag, ": X.size(2) != V");
        TORCH_CHECK(V == 4 || V == 8 || V == 16, tag, ": V must be 4, 8, or 16");
    }
    TORCH_CHECK(fitq2_is_valid_mode_v(mode, V), tag, ": invalid (mode, V) combination");
    TORCH_CHECK(nsteps >= 4 && nsteps <= FITQ2_MAX_NSTEPS && (nsteps % 4 == 0),
                tag, ": nsteps must be in 4..64 and a multiple of 4");
    TORCH_CHECK(K >= 1 && K <= FITQ2_MAX_K, tag, ": K must be in 1..2048");
    TORCH_CHECK(kS_c >= 1 && kS_c <= 12, tag, ": kS_c must be in 1..12");
    TORCH_CHECK(L >= kS_c && L <= 32, tag, ": L must be in kS_c..32");
    TORCH_CHECK(f_bits >= 0 && f_bits <= 4, tag, ": f_bits must be in 0..4");
    TORCH_CHECK(max_c >= 0 && max_c <= max_c_limit && !(V == 16 && max_c > 15),
                tag, ": max_c out of range for V");
    TORCH_CHECK(starts == 1 || starts == 2 || starts == 4, tag, ": starts must be 1, 2, or 4");
    if (check_work_limit) {
        TORCH_CHECK(B <= ((int64_t)INT32_MAX - 65536LL) / starts,
                    tag, ": B * starts exceeds int32 persistent work counter limit");
    }
    return X;
}

struct Fitq2LdlqValidated {
    at::Tensor X_use;
    at::Tensor sr;
    int64_t M;
    int64_t B;
    int64_t x_row_stride;
    float* out_dec_p;
    int64_t dec_row_stride;
    float* diff_out_p;
    int* status_acc_p;
};

inline Fitq2LdlqValidated fitq2_validate_ldlq_inputs(
    const at::Tensor& X_raw,
    const at::Tensor& s_row,
    int64_t K, int64_t starts, int64_t mode, int64_t V,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t max_c,
    int64_t expected_V, int64_t max_c_limit, bool require_l32_f0,
    const c10::optional<at::Tensor>& out_dec,
    const c10::optional<at::Tensor>& diff_out,
    const c10::optional<at::Tensor>& status_acc,
    const char* tag
) {
    TORCH_CHECK(X_raw.is_cuda() && X_raw.dtype() == torch::kFloat32 && X_raw.dim() == 2,
                tag, ": X_raw must be CUDA float32 [M, 16]");
    TORCH_CHECK(X_raw.size(1) == 16 && (X_raw.size(0) % 16) == 0,
                tag, ": X_raw must be [M, 16] with M % 16 == 0");
    TORCH_CHECK(V == expected_V, tag, ": requires V == ", expected_V);
    if (require_l32_f0) {
        TORCH_CHECK(L == 32 && f_bits == 0, tag, ": requires L=32, f_bits=0");
    } else {
        TORCH_CHECK(L >= kS_c && L <= 32, tag, ": L must be in kS_c..32");
        TORCH_CHECK(f_bits >= 0 && f_bits <= 4, tag, ": f_bits must be in 0..4");
    }
    TORCH_CHECK(fitq2_is_valid_mode_v(mode, V), tag, ": invalid (mode, V) combination");
    TORCH_CHECK(K >= 1 && K <= FITQ2_MAX_K, tag, ": K must be in 1..2048");
    TORCH_CHECK(kS_c >= 1 && kS_c <= 12, tag, ": kS_c must be in 1..12");
    TORCH_CHECK(max_c >= 0 && max_c <= max_c_limit, tag, ": max_c out of range");
    TORCH_CHECK(starts == 1 || starts == 2 || starts == 4, tag, ": starts must be 1, 2, or 4");

    const int64_t M = X_raw.size(0);
    const int64_t B = M >> 4;
    TORCH_CHECK(B <= ((int64_t)INT32_MAX - 65536LL) / starts,
                tag, ": B * starts exceeds int32 persistent work counter limit");

    Fitq2LdlqValidated out{};
    out.M = M;
    out.B = B;
    out.X_use = (X_raw.stride(1) == 1) ? X_raw : X_raw.contiguous();
    out.x_row_stride = out.X_use.stride(0);

    out.sr = s_row.reshape({M});
    TORCH_CHECK(out.sr.is_cuda() && out.sr.device() == X_raw.device() && out.sr.dtype() == torch::kFloat32,
                tag, ": s_row must be CUDA float32 [M] on same device");
    out.sr = out.sr.contiguous();

    out.out_dec_p = nullptr;
    out.dec_row_stride = 16;
    if (out_dec.has_value()) {
        TORCH_CHECK(out_dec->is_cuda() && out_dec->device() == X_raw.device() &&
                    out_dec->dtype() == torch::kFloat32 && out_dec->dim() == 2 &&
                    out_dec->size(0) == M && out_dec->size(1) == 16 && out_dec->stride(1) == 1,
                    tag, ": out_dec must be CUDA float32 [M, 16] with stride(1)==1");
        out.out_dec_p = out_dec->data_ptr<float>();
        out.dec_row_stride = out_dec->stride(0);
    }
    out.diff_out_p = nullptr;
    if (diff_out.has_value()) {
        TORCH_CHECK(diff_out->is_cuda() && diff_out->device() == X_raw.device() &&
                    diff_out->dtype() == torch::kFloat32 && diff_out->is_contiguous() &&
                    diff_out->dim() == 2 && diff_out->size(0) == M && diff_out->size(1) == 16,
                    tag, ": diff_out must be contiguous CUDA float32 [M, 16]");
        out.diff_out_p = diff_out->data_ptr<float>();
    }
    out.status_acc_p = nullptr;
    if (status_acc.has_value()) {
        TORCH_CHECK(status_acc->is_cuda() && status_acc->device() == X_raw.device() &&
                    status_acc->dtype() == torch::kInt32 && status_acc->numel() == 1 &&
                    status_acc->is_contiguous(),
                    tag, ": status_acc must be CUDA int32[1]");
        out.status_acc_p = status_acc->data_ptr<int32_t>();
    }
    return out;
}

inline at::Tensor fitq2_validate_decode_args(
    at::Tensor states, int64_t mode, int64_t V, int64_t f_bits, const char* tag
) {
    TORCH_CHECK(states.is_cuda(), tag, ": states must be a CUDA tensor");
    TORCH_CHECK(states.dtype() == torch::kInt64, tag, ": states must be int64");
    TORCH_CHECK(states.dim() >= 1, tag, ": states must have dim >= 1");
    TORCH_CHECK(V == 4 || V == 8 || V == 16, tag, ": V must be 4, 8, or 16");
    TORCH_CHECK(fitq2_is_valid_mode_v(mode, V), tag, ": invalid (mode, V) combination");
    TORCH_CHECK(f_bits >= 0 && f_bits <= 4, tag, ": f_bits must be in 0..4");
    return states.contiguous();
}
