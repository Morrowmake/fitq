// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
// Fast CUDA beam Viterbi encoder + bit-exact decoder for FITQ 1.0 Option-2 unified zero-dp4a V=4 split-trellis codes
// (t3p5: L=24 kS_c=6 f=2 Q2; t4: L=32 kS_c=8 f=2 Q3; t5: L=32 kS_c=8 f=3 Q3; t6: L=32 kS_c=8 f=4 Q3; zero Q4).
//
// Each step t outputs 4 u8 weights q_v = sc * c_v + delta * f_v (v = 0..3):
//   - Coarse c_v (0..30 for Q2, 0..45 for Q3) comes from L-bit coarse window x_t advancing by kS_c bits:
//       Q2 (is_q2=1, 1 mul):  A = x_t * K0[ph]; c = (A & 0x0F0F0F0F) + ((A>>4) & 0x0F0F0F0F)
//       Q3 (is_q2=0, 2 muls): A = x_t * K0[ph], B = x_t * K1[ph];
//                             c = (A & 0x0F0F0F0F) + ((A>>4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)
//   - Fine f_v (0..(1<<f_bits)-1) is uncoded and chosen analytically per (lane v, coarse byte c_v) via a 4x64
//     per-step shared-memory table tab_err[v][c_v] = min_f (x_v - (sc*c_v + delta*f - centre)*unit)^2.
//   - Output state_t (int64) packs: low 32 bits = coarse state x_t, bits 32..47 = f0 | (f1<<4) | (f2<<8) | (f3<<12).
//
// Exactness & zero-truncation guarantees:
//   - encode_pass (templated <IS_Q2, KSC>, ascending-M slot traversal with early-exit, 256-bin bucket-radix +
//     warp-register sorts for both bkeys and top-K beam selection, parallel slot build, 46-bucket c0 counting sort
//     for kS_c=8 & 4x64 warp-register sort for kS_c=6, L41 global spill + L46 shift-binned mid-pass T_work
//     tightening, m1==m0+1 straight-line 2x-ILP fast path, packed u32 backtrack) and encode_pass_ref (unpruned
//     brute-force reference) use identical fp32 arithmetic and produce bit-identical states on every finite input.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <map>
#include <mutex>
#include <utility>

#define QINF __int_as_float(0x7f800000)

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

constexpr int NT = 512;
constexpr int NBIN = 256;
constexpr int DEFAULT_SPN = 16384;

struct SplitArgs {
  uint32_t K0[4];
  uint32_t K1[4];
  uint32_t maskL;
  uint32_t maskG;
  uint32_t maskB;
  int L, kS_c, LG, LB, R, f_bits, is_q2, sc, delta;
  float centre, unit;
  float tmul;
  unsigned long long* spill;
  int* spf;
  int nres;
  int spn;
};

// Optimal auto-selected defaults (all valid choices produce 100% bit-identical states):
//   - tmul = 2.0f: wider initial guess eliminates under-fill re-passes while ascending-M + L46 tightens early
//   - BUF = 2048 at K <= 512 (3 blocks/SM) and IS_Q2 K <= 1024 (3 blocks/SM); 4096 at Q3 K = 1024 (2 blocks/SM)
constexpr float DEFAULT_TMUL = 2.00f;

// All fixed-size shared arrays packed at compile-time offset 0 of smem_raw (eliminates ~16 pointer registers!).
// Compact layout (4544 B vs 6976 B) still enables 3 blocks/SM at K <= 512 on 99 KiB GPUs (sm_86/89/120)
// while keeping precomputed e0lb[256] (zero extra ALU/register pressure in 40-reg 3-blk/SM loops!).
struct alignas(16) FixedSmem {
  float tab_err[256];      // 1024 B (offset 0)
  float e0s[256];          // 1024 B (reused as bin_cnt during Step 2 & Step 4)
  float e0lb[256];         // 1024 B (reused as bin_off during Step 2 & Step 4)
  uint8_t ro[256];         //  256 B
  int hist[NBIN];          // 1024 B (reused as bin_cur during Step 2 & Step 4)
  int sci[32];             //  128 B
  float scf[16];           //   64 B
};                         // Total: 4544 B (16-byte aligned)

static_assert((sizeof(FixedSmem) & 15) == 0, "FixedSmem must be 16-byte aligned");

struct SplitLay {
  int bG, bM, sbk, sst, mem, j_slot, slotA, slotB, buf, anc, xs;
  int total;
  __host__ __device__ static int up(int o) { return (o + 15) & ~15; }
  __host__ __device__ SplitLay(int K, int n, int buf_smem, int is_q2, int kS_c, int anc_smem = 0) {
    const int sbk_elem = (kS_c == 8) ? 2 : 4;  // L<=32, kS_c==8 => LB<=16 (fits u16 cleanly!)
    const int bG_n = (K < 512) ? 512 : K;      // >= 2048 B so dead bG holds symK[256] (2048 B)
    int o = (int)sizeof(FixedSmem);
    bG     = o; o = up(o + bG_n * 4);
    bM     = o; o = up(o + K * 4);
    sbk    = o; o = up(o + K * sbk_elem);
    sst    = o; o = up(o + (K + 1) * 2);
    mem    = o; o = up(o + K * 2);
    j_slot = o; o = up(o + K * 2);
    slotA  = o; o = up(o + K * 4);
    slotB  = o; o = up(o + (is_q2 ? 0 : K * 4));
    buf    = o; o = up(o + buf_smem * 8);
    anc    = o; o = up(o + anc_smem * 4);
    xs     = o; o = up(o + n * 4 * 4);
    total  = o;
  }
};

template <bool IS_Q2>
__device__ __forceinline__ uint32_t coarse_word_t(uint32_t A, uint32_t B) {
  uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
  if constexpr (!IS_Q2) c += B & 0x0F0F0F0Fu;
  return c;
}

__device__ __forceinline__ uint32_t coarse_word(uint32_t A, uint32_t B, int is_q2) {
  uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
  if (!is_q2) c += B & 0x0F0F0F0Fu;
  return c;
}

__device__ __forceinline__ float lane_err_q(float xv, int q, float centre, float unit) {
  const float d = xv - ((float)q - centre) * unit;
  return d * d;
}

__device__ __forceinline__ float step_err_exact(uint32_t c, const float* __restrict__ tab_err) {
  float e = tab_err[c & 0xFFu];
  e += tab_err[64u + ((c >> 8) & 0xFFu)];
  e += tab_err[128u + ((c >> 16) & 0xFFu)];
  e += tab_err[192u + (c >> 24)];
  return e;
}

__device__ __forceinline__ float step_err_tail3(uint32_t c, float e0_val, const float* __restrict__ tab_err) {
  float e = e0_val + tab_err[64u + ((c >> 8) & 0xFFu)];
  e += tab_err[128u + ((c >> 16) & 0xFFu)];
  e += tab_err[192u + (c >> 24)];
  return e;
}

__device__ __forceinline__ int hist_shift(uint32_t span) {
  if (span <= 256u) return 0;
  const int bits = 32 - __clz(span - 1u);
  return (bits > 8) ? (bits - 8) : 0;
}

template <typename T>
__device__ __forceinline__ void warp_bitonic_step(T& val, int lane, int j2, bool ascending) {
  const T other = __shfl_xor_sync(WARP_MASK, val, j2);
  const bool take_min = (((lane & j2) == 0) == ascending);
  val = take_min ? min(val, other) : max(val, other);
}

template <typename T>
__device__ __forceinline__ void sort_small4(T* p, int n) {
  if (n == 2) {
    T a = p[0], b = p[1];
    if (a > b) { p[0] = b; p[1] = a; }
  } else if (n == 3) {
    T a = p[0], b = p[1], c = p[2];
    if (a > b) { T t = a; a = b; b = t; }
    if (b > c) { T t = b; b = c; c = t; }
    if (a > b) { T t = a; a = b; b = t; }
    p[0] = a; p[1] = b; p[2] = c;
  } else if (n == 4) {
    T a = p[0], b = p[1], c = p[2], d = p[3];
    if (a > b) { T t = a; a = b; b = t; }
    if (c > d) { T t = c; c = d; d = t; }
    if (a > c) { T t = a; a = c; c = t; }
    if (b > d) { T t = b; b = d; d = t; }
    if (b > c) { T t = b; b = c; c = t; }
    p[0] = a; p[1] = b; p[2] = c; p[3] = d;
  }
}

template <typename T>
__device__ __forceinline__ void warp_bitonic_sort32_bounded(T* arr, int cnt, int lane) {
  constexpr T MAXV = ~((T)0);
  T v = (lane < cnt) ? arr[lane] : MAXV;
  if (cnt <= 4) {
    warp_bitonic_step(v, lane, 1, (lane & 2) == 0);
    warp_bitonic_step(v, lane, 2, true);
    warp_bitonic_step(v, lane, 1, true);
  } else if (cnt <= 8) {
    #pragma unroll
    for (int k2 = 2; k2 <= 8; k2 <<= 1) {
      const bool asc = (k2 == 8) ? true : ((lane & k2) == 0);
      #pragma unroll
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step(v, lane, j2, asc);
    }
  } else if (cnt <= 16) {
    #pragma unroll
    for (int k2 = 2; k2 <= 16; k2 <<= 1) {
      const bool asc = (k2 == 16) ? true : ((lane & k2) == 0);
      #pragma unroll
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step(v, lane, j2, asc);
    }
  } else {
    #pragma unroll
    for (int k2 = 2; k2 <= 32; k2 <<= 1) {
      const bool asc = (k2 == 32) ? true : ((lane & k2) == 0);
      #pragma unroll
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step(v, lane, j2, asc);
    }
  }
  if (lane < cnt) arr[lane] = v;
}

template <typename T>
__device__ __forceinline__ void warp_bitonic_sort64(T& ka, T& kb, int lane) {
  #pragma unroll
  for (int k2 = 2; k2 <= 16; k2 <<= 1) {
    const bool asc = ((lane & k2) == 0);
    #pragma unroll
    for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
      warp_bitonic_step(ka, lane, j2, asc);
      warp_bitonic_step(kb, lane, j2, asc);
    }
  }
  #pragma unroll
  for (int j2 = 16; j2 > 0; j2 >>= 1) {
    warp_bitonic_step(ka, lane, j2, true);
    warp_bitonic_step(kb, lane, j2, false);
  }
  const T lo = min(ka, kb);
  const T hi = max(ka, kb);
  ka = lo;
  kb = hi;
  #pragma unroll
  for (int j2 = 16; j2 > 0; j2 >>= 1) {
    warp_bitonic_step(ka, lane, j2, true);
    warp_bitonic_step(kb, lane, j2, true);
  }
}

template <int NT, typename T>
__device__ __noinline__ void bitonic_fast(T* keys, int m) {
  if (m <= 1) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  constexpr T MAXV = ~((T)0);
  if (m <= 32) {
    if (tid < 32) warp_bitonic_sort32_bounded(keys, m, lane);
    __syncthreads();
    return;
  }

  int P2 = 64;
  while (P2 < m) P2 <<= 1;

  for (int i = tid; i < P2; i += NT) {
    T v = (i < m) ? keys[i] : MAXV;
    #pragma unroll
    for (int k2 = 2; k2 <= 16; k2 <<= 1) {
      const bool asc = ((lane & k2) == 0);
      #pragma unroll
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
        warp_bitonic_step(v, lane, j2, asc);
      }
    }
    const bool asc32 = ((i & 32) == 0);
    #pragma unroll
    for (int j2 = 16; j2 > 0; j2 >>= 1) {
      warp_bitonic_step(v, lane, j2, asc32);
    }
    keys[i] = v;
  }
  __syncthreads();

  for (int k2 = 64; k2 <= P2; k2 <<= 1) {
    for (int j2 = k2 >> 1; j2 >= 32; j2 >>= 1) {
      for (int i = tid; i < P2; i += NT) {
        const int ix = i ^ j2;
        if (ix > i) {
          const T A = keys[i], Bv = keys[ix];
          if ((A > Bv) == ((i & k2) == 0)) {
            keys[i] = Bv;
            keys[ix] = A;
          }
        }
      }
      __syncthreads();
    }
    for (int i = tid; i < P2; i += NT) {
      T v = keys[i];
      const bool asc = ((i & k2) == 0);
      #pragma unroll
      for (int j2 = 16; j2 > 0; j2 >>= 1) {
        warp_bitonic_step(v, lane, j2, asc);
      }
      keys[i] = v;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void scan_hist_edge(FixedSmem* F, int target_k, int init_acc) {
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int lane = tid;
    int acc = init_acc, eb = NBIN - 1, prev_acc = init_acc;
    for (int b0 = 0; b0 < NBIN; b0 += 32) {
      const int hv = F->hist[b0 + lane];
      int inc = hv;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(WARP_MASK, inc, off);
        if (lane >= off) inc += y;
      }
      const unsigned hb = __ballot_sync(WARP_MASK, acc + inc >= target_k);
      if (hb) {
        const int lhit = __ffs(hb) - 1;
        eb = b0 + lhit;
        prev_acc = acc + __shfl_sync(WARP_MASK, inc - hv, lhit);
        break;
      }
      acc += __shfl_sync(WARP_MASK, inc, 31);
    }
    if (lane == 0) {
      F->sci[7] = eb;
      F->sci[8] = prev_acc;
    }
  }
}

// Ultra-fast 256-bin bucket-radix + warp-register sort of bkeys32[0..Kcur) = (bk << 12) | j!
// Replaces 21-barrier bitonic sort with ONLY 4 barriers on >99.9% of steps (exact bitonic fallback on ties).
// Reuses F->e0s / F->e0lb / F->hist (dead during Step 2!) as bin_cnt/bin_off/bin_cur.
template <int NT>
__device__ __noinline__ void sort_bkeys32_radix_dev(
    FixedSmem* F, const uint32_t* bG, uint32_t* bkeys32, int16_t* j_slot,
    int Kcur, uint32_t maskB, int LB) {
  constexpr int NW = NT / 32;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  int* const bin_cnt = reinterpret_cast<int*>(F->e0s);           // 256 ints (1024 B)
  int* const bin_off = reinterpret_cast<int*>(F->e0lb);          // 256 ints (1024 B)
  int* const bin_cur = F->hist;                                  // 256 ints (1024 B)
  const int bk_shift = (LB > 8) ? (LB - 8) : 0;

  if (tid < NBIN) bin_cnt[tid] = 0;
  for (int j = tid; j < Kcur; j += NT) j_slot[j] = (int16_t)-1;
  __syncthreads();

  for (int j = tid; j < Kcur; j += NT) {
    const uint32_t bk = bG[j] & maskB;
    atomicAdd(&bin_cnt[(int)(bk >> bk_shift)], 1);
  }
  __syncthreads();

  // Warp 0: exclusive prefix sum of bin_cnt[0..255] + max bin count in 8 warp-iterations!
  if (wid == 0) {
    int acc = 0, mx = 0;
    for (int b0 = 0; b0 < NBIN; b0 += 32) {
      const int c = bin_cnt[b0 + lane];
      mx = max(mx, c);
      int inc = c;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(WARP_MASK, inc, off);
        if (lane >= off) inc += y;
      }
      const int off_v = acc + (inc - c);
      bin_off[b0 + lane] = off_v;
      bin_cur[b0 + lane] = off_v;
      acc += __shfl_sync(WARP_MASK, inc, 31);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = max(mx, __shfl_xor_sync(WARP_MASK, mx, off));
    if (lane == 0) F->sci[15] = mx;
  }
  __syncthreads();

  // Scatter into bkeys32 in bucket-prefix order
  for (int j = tid; j < Kcur; j += NT) {
    const uint32_t bk = bG[j] & maskB;
    const int pos = atomicAdd(&bin_cur[(int)(bk >> bk_shift)], 1);
    bkeys32[pos] = (bk << 12) | (uint32_t)j;
  }
  __syncthreads();

  const int mx = F->sci[15];
  if (mx <= 64) {
    if (tid < NBIN) {
      const int cnt_t = bin_cnt[tid];
      if (cnt_t >= 2 && cnt_t <= 4) {
        sort_small4<uint32_t>(bkeys32 + bin_off[tid], cnt_t);
      }
    }
    if (mx > 4) {
      for (int b_idx = wid; b_idx < NBIN; b_idx += NW) {
        const int cnt_b = bin_cnt[b_idx];
        if (cnt_b <= 4) continue;
        uint32_t* const ptr = bkeys32 + bin_off[b_idx];
        if (cnt_b <= 32) {
          warp_bitonic_sort32_bounded<uint32_t>(ptr, cnt_b, lane);
        } else {
          uint32_t ka = ptr[lane];
          uint32_t kb = (lane + 32 < cnt_b) ? ptr[lane + 32] : 0xFFFFFFFFu;
          warp_bitonic_sort64<uint32_t>(ka, kb, lane);
          ptr[lane] = ka;
          if (lane + 32 < cnt_b) ptr[lane + 32] = kb;
        }
      }
    }
    __syncthreads();
  } else {
    // Rare heavy-tie fallback (e.g., all-zero tensor with all keys in 1 bin)
    bitonic_fast<NT, uint32_t>(bkeys32, Kcur);
  }
}

// Ultra-fast bit-exact bucket-radix top-K selection + full ascending sort of buf[0..n_collected) -> buf[0..min(n_collected, K))!
// Replaces BOTH top-K pre-selection AND 21-barrier bitonic sort with ONLY 5 barriers on >99.5% of steps!
// Reuses F->e0s / F->e0lb / F->hist (100% dead at Step 4!) as bin_cnt/bin_off/bin_cur.
template <int NT>
__device__ __noinline__ void topk_and_sort_radix_dev(
    FixedSmem* F, unsigned long long* buf, int n_collected, int K, int BUF) {
  if (n_collected <= 64) {
    bitonic_fast<NT, unsigned long long>(buf, n_collected);
    return;
  }
  constexpr int NW = NT / 32;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  int* const bin_cnt = reinterpret_cast<int*>(F->e0s);           // 256 ints
  int* const bin_off = reinterpret_cast<int*>(F->e0lb);          // 256 ints
  int* const bin_cur = F->hist;                                  // 256 ints

  uint32_t l_min = 0x7F800000u, l_max = 0u;
  unsigned long long k0 = 0, k1 = 0, k2 = 0, k3 = 0, k4 = 0, k5 = 0, k6 = 0, k7 = 0;
  auto load_k = [&](int r, unsigned long long& dst) __attribute__((always_inline)) {
    const int i = r * NT + tid;
    if (i < n_collected) {
      const unsigned long long kv = buf[i];
      dst = kv;
      const uint32_t uc = (uint32_t)(kv >> 32);
      if (uc < l_min) l_min = uc;
      if (uc > l_max) l_max = uc;
    }
  };
  load_k(0, k0); load_k(1, k1); load_k(2, k2); load_k(3, k3);
  if (n_collected > 4 * NT) {
    load_k(4, k4); load_k(5, k5); load_k(6, k6); load_k(7, k7);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_min = min(l_min, __shfl_xor_sync(WARP_MASK, l_min, off));
    l_max = max(l_max, __shfl_xor_sync(WARP_MASK, l_max, off));
  }
  if (tid < NBIN) bin_cnt[tid] = 0;
  if (tid == 0) { F->sci[14] = 0x7F800000; F->sci[15] = 0; }
  __syncthreads();
  if (lane == 0) {
    atomicMin(reinterpret_cast<unsigned int*>(&F->sci[14]), l_min);
    atomicMax(reinterpret_cast<unsigned int*>(&F->sci[15]), l_max);
  }
  __syncthreads();
  const uint32_t umin = (uint32_t)F->sci[14];
  const uint32_t umax = (uint32_t)F->sci[15];
  if (umax <= umin) {
    bitonic_fast<NT, unsigned long long>(buf, n_collected);
    return;
  }

  const uint32_t span = umax - umin + 1u;
  const int sh = hist_shift(span);
  auto cnt_k = [&](int r, unsigned long long kv) __attribute__((always_inline)) {
    if (r * NT + tid < n_collected) {
      atomicAdd(&bin_cnt[(int)(((uint32_t)(kv >> 32) - umin) >> sh)], 1);
    }
  };
  cnt_k(0, k0); cnt_k(1, k1); cnt_k(2, k2); cnt_k(3, k3);
  if (n_collected > 4 * NT) {
    cnt_k(4, k4); cnt_k(5, k5); cnt_k(6, k6); cnt_k(7, k7);
  }
  __syncthreads();

  // Warp 0: prefix sum bin_cnt[0..255], find exact edge bin eb reaching K, and max bin count among b <= eb!
  if (wid == 0) {
    int acc = 0, eb = NBIN - 1, eb_end = 0, mx = 0;
    bool found = false;
    for (int b0 = 0; b0 < NBIN; b0 += 32) {
      const int c = bin_cnt[b0 + lane];
      int inc = c;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(WARP_MASK, inc, off);
        if (lane >= off) inc += y;
      }
      const int off_v = acc + (inc - c);
      bin_off[b0 + lane] = off_v;
      bin_cur[b0 + lane] = off_v;
      if (!found) {
        const unsigned hb = __ballot_sync(WARP_MASK, acc + inc >= K);
        if (hb) {
          const int lhit = __ffs(hb) - 1;
          eb = b0 + lhit;
          eb_end = acc + __shfl_sync(WARP_MASK, inc, lhit);
          found = true;
          mx = max(mx, (lane <= lhit) ? c : 0);
        } else {
          mx = max(mx, c);
        }
      }
      acc += __shfl_sync(WARP_MASK, inc, 31);
    }
    if (!found) eb_end = acc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = max(mx, __shfl_xor_sync(WARP_MASK, mx, off));
    if (lane == 0) {
      F->sci[7] = eb;
      F->sci[8] = eb_end;  // cnt_le (total keys in bins 0..eb)
      F->sci[15] = mx;
    }
  }
  __syncthreads();

  const int eb = F->sci[7];
  const int cnt_le = F->sci[8];
  const int mx = F->sci[15];

  // Scatter ONLY keys in bins 0..eb into their exact sorted bin ranges in buf[0..cnt_le)!
  auto scatter_k = [&](int r, unsigned long long kv) __attribute__((always_inline)) {
    if (r * NT + tid < n_collected) {
      const int b = (int)(((uint32_t)(kv >> 32) - umin) >> sh);
      if (b <= eb) {
        const int pos = atomicAdd(&bin_cur[b], 1);
        buf[pos] = kv;
      }
    }
  };
  scatter_k(0, k0); scatter_k(1, k1); scatter_k(2, k2); scatter_k(3, k3);
  if (n_collected > 4 * NT) {
    scatter_k(4, k4); scatter_k(5, k5); scatter_k(6, k6); scatter_k(7, k7);
  }
  __syncthreads();

  if (mx <= 64) {
    if (tid <= eb) {
      const int cnt_t = bin_cnt[tid];
      if (cnt_t >= 2 && cnt_t <= 4) {
        sort_small4<unsigned long long>(buf + bin_off[tid], cnt_t);
      }
    }
    if (mx > 4) {
      for (int b_idx = wid; b_idx <= eb; b_idx += NW) {
        const int cnt_b = bin_cnt[b_idx];
        if (cnt_b <= 4) continue;
        unsigned long long* const ptr = buf + bin_off[b_idx];
        if (cnt_b <= 32) {
          warp_bitonic_sort32_bounded<unsigned long long>(ptr, cnt_b, lane);
        } else {
          unsigned long long ka = ptr[lane];
          unsigned long long kb = (lane + 32 < cnt_b) ? ptr[lane + 32] : ~0ull;
          warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
          ptr[lane] = ka;
          if (lane + 32 < cnt_b) ptr[lane + 32] = kb;
        }
      }
    }
    __syncthreads();
  } else {
    // Some bin has > 64 keys: sort each <= 64 bin in parallel, and any > 64 bin with bitonic_fast!
    // Simple exact path: sort all cnt_le keys with bitonic_fast (still skipped all bins > eb!)
    bitonic_fast<NT, unsigned long long>(buf, cnt_le);
  }
}

template <int NT>
__device__ __noinline__ int gather_stored_dev(
    FixedSmem* F, unsigned long long* buf, const unsigned long long* __restrict__ my_spill,
    int BUF, uint32_t u_cut, int cnt_tot) {
  const int tid = threadIdx.x, lane = tid & 31;
  unsigned long long k0 = 0, k1 = 0, k2 = 0, k3 = 0, k4 = 0, k5 = 0, k6 = 0, k7 = 0;
  unsigned km = 0u;
  const int n_buf = min(cnt_tot, BUF);
  auto load_r = [&](int r, unsigned long long& dst) __attribute__((always_inline)) {
    const int i = r * NT + tid;
    if (i < n_buf) {
      const unsigned long long kv = buf[i];
      dst = kv;
      if ((uint32_t)(kv >> 32) < u_cut) km |= (1u << r);
    }
  };
  load_r(0, k0); load_r(1, k1); load_r(2, k2); load_r(3, k3);
  if (n_buf > 4 * NT) {
    load_r(4, k4); load_r(5, k5); load_r(6, k6); load_r(7, k7);
  }
  __syncthreads();
  if (tid == 0) F->sci[2] = 0;
  __syncthreads();
  auto emit_r = [&](int r, unsigned long long val) __attribute__((always_inline)) {
    const bool keep = ((km >> r) & 1u) != 0u;
    const unsigned bb = __ballot_sync(WARP_MASK, keep);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atomicAdd(&F->sci[2], __popc(bb));
      bw = __shfl_sync(WARP_MASK, bw, 0);
      if (keep) buf[bw + __popc(bb & ((1u << lane) - 1u))] = val;
    }
  };
  emit_r(0, k0); emit_r(1, k1); emit_r(2, k2); emit_r(3, k3);
  if (n_buf > 4 * NT) {
    emit_r(4, k4); emit_r(5, k5); emit_r(6, k6); emit_r(7, k7);
  }
  for (int i0 = BUF; i0 < cnt_tot; i0 += NT) {
    const int i = i0 + tid;
    unsigned long long kv = 0ull;
    bool keep = false;
    if (i < cnt_tot) {
      kv = my_spill[i - BUF];
      keep = ((uint32_t)(kv >> 32) < u_cut);
    }
    const unsigned bb = __ballot_sync(WARP_MASK, keep);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atomicAdd(&F->sci[2], __popc(bb));
      bw = __shfl_sync(WARP_MASK, bw, 0);
      if (keep) buf[bw + __popc(bb & ((1u << lane) - 1u))] = kv;
    }
  }
  __syncthreads();
  return F->sci[2];
}

template <int NT>
__device__ __noinline__ int resolve_spill_dev(
    FixedSmem* F, unsigned long long* buf, const unsigned long long* __restrict__ my_spill,
    int BUF, int K, int cnt, uint32_t u_base_step, uint32_t u_T0, uint32_t u_Tfinal) {
  const int tid = threadIdx.x, lane = tid & 31;
  uint32_t g_lo = (uint32_t)F->sci[5];
  uint32_t g_hi = min((uint32_t)F->sci[6], u_Tfinal);
  if (g_lo > g_hi) g_lo = u_base_step;

  if (u_Tfinal < u_T0) {
    if (tid == 0) F->sci[9] = 0;
    __syncthreads();
    int lc = 0;
    for (int i = tid; i < cnt; i += NT) {
      const unsigned long long kv = (i < BUF) ? buf[i] : my_spill[i - BUF];
      if ((uint32_t)(kv >> 32) < g_hi) lc++;
    }
    lc = __reduce_add_sync(WARP_MASK, lc);
    if (lane == 0 && lc) atomicAdd(&F->sci[9], lc);
    __syncthreads();
    const int c_sub = F->sci[9];
    if (c_sub >= K && c_sub <= BUF) {
      return gather_stored_dev<NT>(F, buf, my_spill, BUF, g_hi, cnt);
    }
    __syncthreads();
  }

  for (int g_it = 0; g_it < 6 && g_lo + 1u < g_hi; g_it++) {
    const uint32_t span_g = g_hi - g_lo;
    const int sh = hist_shift(span_g);
    if (tid < NBIN) F->hist[tid] = 0;
    if (tid == 0) F->sci[9] = 0;
    __syncthreads();
    int nlt_l = 0;
    for (int i = tid; i < cnt; i += NT) {
      const unsigned long long kv = (i < BUF) ? buf[i] : my_spill[i - BUF];
      const uint32_t uc = (uint32_t)(kv >> 32);
      if (uc < g_hi) {
        if (uc < g_lo) {
          nlt_l++;
        } else {
          atomicAdd(&F->hist[(int)((uc - g_lo) >> sh)], 1);
        }
      }
    }
    nlt_l = __reduce_add_sync(WARP_MASK, nlt_l);
    if (lane == 0 && nlt_l) atomicAdd(&F->sci[9], nlt_l);
    __syncthreads();
    scan_hist_edge(F, K, F->sci[9]);
    __syncthreads();
    const int eb = F->sci[7];
    const int c_le = F->sci[8] + F->hist[eb];
    const uint32_t new_lo = g_lo + ((uint32_t)eb << sh);
    uint32_t new_hi = g_lo + ((uint32_t)(eb + 1) << sh);
    if (new_hi <= new_lo) new_hi = new_lo + 1u;
    if (new_hi > g_hi) new_hi = g_hi;
    g_lo = new_lo;
    g_hi = new_hi;
    if (c_le >= K && c_le <= BUF) {
      return gather_stored_dev<NT>(F, buf, my_spill, BUF, g_hi, cnt);
    }
    __syncthreads();
  }
  __syncthreads();
  if (tid == 0) {
    F->sci[5] = (int)g_lo;
    F->sci[6] = (int)g_hi;
  }
  __syncthreads();
  return 0;
}

template <int NT, bool IS_Q2, int KSC, typename SbkT>
__device__ __noinline__ int tie_fill_dev(
    FixedSmem* F, unsigned long long* buf,
    const SbkT* sbk, const uint16_t* sst, const uint16_t* mem,
    const uint32_t* slotA, const uint32_t* slotB, const float* bM,
    int nslots, int K, int BUF, uint32_t K0p, uint32_t K1p,
    uint32_t u_lo, bool end_exact, uint32_t end_u, int cbits, uint32_t cmask, uint32_t cval) {
  constexpr int R = 1 << KSC;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float T_cut = __uint_as_float(u_lo);
  auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
    if (end_exact) return u == end_u;
    if (cbits > 0) return (u & cmask) == cval;
    return true;
  };
  auto eval_full = [&](int m0, int m1, uint32_t sK0, uint32_t sK1, float Tcap) __attribute__((always_inline)) -> float {
    float best = Tcap;
    for (int m = m0; m < m1; m++) {
      const uint32_t A = slotA[m] + sK0;
      const uint32_t B = IS_Q2 ? 0u : (slotB[m] + sK1);
      const float cst = bM[mem[m]] + step_err_exact(coarse_word_t<IS_Q2>(A, B), F->tab_err);
      if (cst < best) best = cst;
    }
    return best;
  };

  if (tid == 0) { F->sci[2] = 0; F->sci[3] = 0; }
  __syncthreads();
  while (true) {
    int s = 0;
    if (lane == 0) s = atomicAdd(&F->sci[3], 1);
    s = __shfl_sync(WARP_MASK, s, 0);
    if (s >= nslots) break;
    const uint32_t bk = (uint32_t)sbk[s];
    const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
    for (int sym0 = 0; sym0 < R; sym0 += 32) {
      const int sym_v = sym0 + lane;
      bool ok = (sym_v < R);
      uint32_t u = 0;
      float cst = QINF;
      if (ok) {
        u = (bk << KSC) | (uint32_t)sym_v;
        ok = valid_u(u);
        if (ok) {
          cst = eval_full(m0, m1, (uint32_t)sym_v * K0p, IS_Q2 ? 0u : ((uint32_t)sym_v * K1p), T_cut);
        }
      }
      const bool hit = ok && (cst < T_cut);
      const unsigned mask = __ballot_sync(WARP_MASK, hit);
      if (mask) {
        int bw = 0;
        if (lane == 0) bw = atomicAdd(&F->sci[2], __popc(mask));
        bw = __shfl_sync(WARP_MASK, bw, 0);
        if (hit) {
          const int idx = bw + __popc(mask & ((1u << lane) - 1u));
          if (idx < BUF) buf[idx] = ((unsigned long long)__float_as_uint(cst) << 32) | (unsigned long long)u;
        }
      }
    }
  }
  __syncthreads();
  const int n_lt = F->sci[2];
  if (n_lt > BUF) return -1;
  __syncthreads();
  if (wid == 0 && n_lt < K) {
    int out_idx = n_lt;
    for (int s = 0; s < nslots && out_idx < K; s++) {
      const uint32_t bk = (uint32_t)sbk[s];
      const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
      for (int sym0 = 0; sym0 < R && out_idx < K; sym0 += 32) {
        const int sym_v = sym0 + lane;
        bool hit = false;
        uint32_t u = 0;
        if (sym_v < R) {
          u = (bk << KSC) | (uint32_t)sym_v;
          if (valid_u(u)) {
            const float cst = eval_full(m0, m1, (uint32_t)sym_v * K0p, IS_Q2 ? 0u : ((uint32_t)sym_v * K1p), QINF);
            hit = (__float_as_uint(cst) == u_lo);
          }
        }
        const unsigned mask = __ballot_sync(WARP_MASK, hit);
        if (mask) {
          const int rank = __popc(mask & ((1u << lane) - 1u));
          if (hit && out_idx + rank < K) {
            buf[out_idx + rank] = ((unsigned long long)u_lo << 32) | (unsigned long long)u;
          }
          out_idx += __popc(mask);
        }
      }
    }
    if (lane == 0) F->sci[2] = min(out_idx, K);
  }
  __syncthreads();
  return F->sci[2];
}

template <int NT, bool REF, bool IS_Q2, int KSC, typename SbkT>
__device__ __noinline__ void hist_fallback_dev(
    FixedSmem* F, const SbkT* sbk, const uint16_t* sst, const uint16_t* mem,
    const uint32_t* slotA, const uint32_t* slotB, const float* bM,
    int nslots, int K, float emin0123,
    uint32_t u_lo, uint32_t u_hi, bool no_end_filter,
    bool end_exact, uint32_t end_u, int cbits, uint32_t cmask, uint32_t cval) {
  constexpr int R = 1 << KSC;
  const int tid = threadIdx.x, lane = tid & 31;
  const uint2* const symK = reinterpret_cast<const uint2*>(reinterpret_cast<const unsigned char*>(F) + sizeof(FixedSmem));
  const uint32_t span_u = u_hi - u_lo;
  const int sh_u = hist_shift(span_u);
  if (tid < NBIN) F->hist[tid] = 0;
  if (tid == 0) { F->sci[3] = 0; F->sci[9] = 0; }
  __syncthreads();
  const float T_hi_f = __uint_as_float(u_hi);
  auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
    if (end_exact) return u == end_u;
    if (cbits > 0) return (u & cmask) == cval;
    return true;
  };
  while (true) {
    int s0 = 0;
    if (lane == 0) s0 = atomicAdd(&F->sci[3], 4);
    s0 = __shfl_sync(WARP_MASK, s0, 0);
    if (s0 >= nslots) break;
    const int s_end = min(s0 + 4, nslots);
    for (int s = s0; s < s_end; s++) {
      const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
      const float m_min = bM[mem[m0]];
      if (!REF && m_min + emin0123 >= T_hi_f) continue;
      const uint32_t bk = (uint32_t)sbk[s];
      if constexpr (!REF && (KSC == 8 || KSC == 6)) {
        const int qoff = (KSC == 6) ? ((int)(bk & 3u) << 6) : 0;
        const float gap_h = T_hi_f - m_min;
        for (int i0 = 0; i0 < R; i0 += 32) {
          if (F->e0lb[qoff + i0] >= gap_h) break;
          const int i = qoff + i0 + lane;
          const uint32_t u = (bk << KSC) | (uint32_t)F->ro[i];
          if (!no_end_filter && !valid_u(u)) continue;
          const float lbv = F->e0lb[i];
          if (m_min + lbv >= T_hi_f) continue;
          const uint32_t skx = IS_Q2 ? reinterpret_cast<const uint32_t*>(symK)[i] : symK[i].x;
          const uint32_t sky = IS_Q2 ? 0u : symK[i].y;
          const float e0v = F->e0s[i];
          float best = T_hi_f;
          for (int m = m0; m < m1; m++) {
            const float M = bM[mem[m]];
            if (M + lbv >= best) break;
            const uint32_t c = coarse_word_t<IS_Q2>(slotA[m] + skx, IS_Q2 ? 0u : (slotB[m] + sky));
            const float cst = M + step_err_tail3(c, e0v, F->tab_err);
            if (cst < best) best = cst;
          }
          if (best < T_hi_f) {
            const uint32_t uc = __float_as_uint(best);
            if (uc < u_lo) atomicAdd(&F->sci[9], 1);
            else atomicAdd(&F->hist[(int)((uc - u_lo) >> sh_u)], 1);
          }
        }
      } else {
        for (int i0 = 0; i0 < R; i0 += 32) {
          const int i = i0 + lane;
          if (i >= R) continue;
          const uint32_t u = (bk << KSC) | (uint32_t)F->ro[i];
          if (!valid_u(u)) continue;
          const uint32_t skx = IS_Q2 ? reinterpret_cast<const uint32_t*>(symK)[i] : symK[i].x;
          const uint32_t sky = IS_Q2 ? 0u : symK[i].y;
          float best = T_hi_f;
          for (int m = m0; m < m1; m++) {
            const uint32_t c = coarse_word_t<IS_Q2>(slotA[m] + skx, IS_Q2 ? 0u : (slotB[m] + sky));
            const float cst = bM[mem[m]] + step_err_exact(c, F->tab_err);
            if (cst < best) best = cst;
          }
          if (best < T_hi_f) {
            const uint32_t uc = __float_as_uint(best);
            if (uc < u_lo) atomicAdd(&F->sci[9], 1);
            else atomicAdd(&F->hist[(int)((uc - u_lo) >> sh_u)], 1);
          }
        }
      }
    }
  }
  __syncthreads();
  scan_hist_edge(F, K, F->sci[9]);
  __syncthreads();
  if (tid == 0) {
    const int bstar = F->sci[7];
    const uint32_t new_lo = u_lo + ((uint32_t)bstar << sh_u);
    uint32_t new_hi = u_lo + ((uint32_t)(bstar + 1) << sh_u);
    if (new_hi <= new_lo) new_hi = new_lo + 1u;
    if (new_hi > u_hi) new_hi = u_hi;
    F->sci[5] = (int)new_lo;
    F->sci[6] = (int)new_hi;
    F->scf[7] = __uint_as_float(new_hi);
  }
  __syncthreads();
}

template <int NT, bool REF, bool IS_Q2, int KSC>
__device__ __noinline__ void finalize_and_reconstruct_dev(
    FixedSmem* F, const float* __restrict__ X_row, const uint32_t* bG, const float* bM,
    unsigned long long* buf, const uint32_t* __restrict__ bt_tbl,
    int b, int n, int K, int par0, int st, int en, bool fused_close,
    const SplitArgs& a, int64_t* __restrict__ states_out, int* __restrict__ status_out) {
  constexpr int R = 1 << KSC;
  constexpr uint32_t SYM_MASK = (uint32_t)(R - 1);
  constexpr int NW = NT / 32;
  constexpr int cmax = IS_Q2 ? 30 : 45;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int nf = 1 << a.f_bits;
  uint32_t* const us = reinterpret_cast<uint32_t*>(buf);
  uint8_t* const syms = reinterpret_cast<uint8_t*>(buf) + 1024;

  if (fused_close) {
    const int t0 = n - 4;
    const int Kcur = F->sci[0];
    const uint32_t g_end = (uint32_t)en & a.maskG;
    const uint32_t sym_fix0 = (g_end >> (2 * KSC)) & SYM_MASK;
    const uint32_t sym_fix1 = (g_end >> KSC) & SYM_MASK;
    const uint32_t sym_fix2 = g_end & SYM_MASK;
    const uint32_t K0_0 = a.K0[(t0 + 0 + par0) & 3], K1_0 = IS_Q2 ? 0u : a.K1[(t0 + 0 + par0) & 3];
    const uint32_t K0_1 = a.K0[(t0 + 1 + par0) & 3], K1_1 = IS_Q2 ? 0u : a.K1[(t0 + 1 + par0) & 3];
    const uint32_t K0_2 = a.K0[(t0 + 2 + par0) & 3], K1_2 = IS_Q2 ? 0u : a.K1[(t0 + 2 + par0) & 3];
    const uint32_t K0_3 = a.K0[(t0 + 3 + par0) & 3], K1_3 = IS_Q2 ? 0u : a.K1[(t0 + 3 + par0) & 3];

    // 4 x 1024 B step tables directly inside buf (4096 B, dead here; us/syms are written only after __syncthreads)
    float* const t_err_all = reinterpret_cast<float*>(buf);
    for (int idx = tid; idx < 1024; idx += NT) {
      const int r = idx >> 8;
      const int v = (idx >> 6) & 3;
      const int cv = idx & 63;
      float best_e = QINF;
      if (cv <= cmax) {
        const float xv = X_row[4 * (t0 + r) + v];
        const int base_q = a.sc * cv;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) best_e = e;
        }
      }
      t_err_all[idx] = best_e;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        best_e = fminf(best_e, __shfl_xor_sync(WARP_MASK, best_e, off));
      }
      if (lane == 0) F->hist[idx >> 5] = __float_as_int(best_e);
    }
    __syncthreads();
    if (tid < 16) {
      F->scf[tid] = fminf(__int_as_float(F->hist[2 * tid]), __int_as_float(F->hist[2 * tid + 1]));
    }
    __syncthreads();
    const float em_r0 = ((F->scf[0] + F->scf[1]) + F->scf[2]) + F->scf[3];
    const float em_r1 = ((F->scf[4] + F->scf[5]) + F->scf[6]) + F->scf[7];
    const float em_r2 = ((F->scf[8] + F->scf[9]) + F->scf[10]) + F->scf[11];
    const float em_r3 = ((F->scf[12] + F->scf[13]) + F->scf[14]) + F->scf[15];

    float best_cost = QINF;
    uint32_t best_pair = 0xFFFFFFFFu;
    const int total_pairs = Kcur * R;
    for (int idx = tid; idx < total_pairs; idx += NT) {
      const int j = idx >> KSC;
      const uint32_t sym_v = (uint32_t)(idx & (R - 1));
      const float mj = bM[j];
      float lb4 = mj + em_r0; lb4 += em_r1; lb4 += em_r2; lb4 += em_r3;
      if (!REF && lb4 > best_cost) break;
      const uint32_t s0 = ((bG[j] << KSC) | sym_v) & a.maskL;
      const uint32_t s1 = ((s0 << KSC) | sym_fix0) & a.maskL;
      const uint32_t s2 = ((s1 << KSC) | sym_fix1) & a.maskL;
      const uint32_t s3 = ((s2 << KSC) | sym_fix2) & a.maskL;
      float tot = mj + step_err_exact(coarse_word_t<IS_Q2>(s0 * K0_0, IS_Q2 ? 0u : (s0 * K1_0)), t_err_all);
      tot += step_err_exact(coarse_word_t<IS_Q2>(s1 * K0_1, IS_Q2 ? 0u : (s1 * K1_1)), t_err_all + 256);
      tot += step_err_exact(coarse_word_t<IS_Q2>(s2 * K0_2, IS_Q2 ? 0u : (s2 * K1_2)), t_err_all + 512);
      tot += step_err_exact(coarse_word_t<IS_Q2>(s3 * K0_3, IS_Q2 ? 0u : (s3 * K1_3)), t_err_all + 768);
      const uint32_t pair = ((uint32_t)j << 8) | sym_v;
      if (tot < best_cost || (tot == best_cost && pair < best_pair)) {
        best_cost = tot;
        best_pair = pair;
      }
    }
    unsigned long long win = ((unsigned long long)__float_as_uint(best_cost) << 32) | (unsigned long long)best_pair;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      win = min(win, __shfl_xor_sync(WARP_MASK, win, off));
    }
    unsigned long long* const wbuf = reinterpret_cast<unsigned long long*>(F->tab_err);
    if (lane == 0) wbuf[wid] = win;
    __syncthreads();
    if (wid == 0) {
      win = (lane < NW) ? wbuf[lane] : ~0ull;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        win = min(win, __shfl_xor_sync(WARP_MASK, win, off));
      }
      if (lane == 0) {
        const uint32_t wpair = (uint32_t)(win & 0xFFFFFFFFull);
        const int bj = (int)(wpair >> 8);
        const uint32_t bsym = wpair & 0xFFu;
        if (bj >= Kcur) {
          status_out[b] = -1 - t0;
          F->sci[4] = 1;
        } else {
          syms[t0 + 0] = (uint8_t)bsym;
          syms[t0 + 1] = (uint8_t)sym_fix0;
          syms[t0 + 2] = (uint8_t)sym_fix1;
          syms[t0 + 3] = (uint8_t)sym_fix2;
          int j = bj;
          for (int t = t0 - 1; t >= 0; t--) {
            const size_t step_off = ((size_t)b * (size_t)n + (size_t)t) * (size_t)K;
            const uint32_t entry = bt_tbl[step_off + j];
            syms[t] = (uint8_t)(entry & 0xFFu);
            j = (int)(entry >> 8);
          }
          uint32_t g = (uint32_t)st & a.maskG;
          for (int t = 0; t < n; t++) {
            g = ((g << KSC) | (uint32_t)syms[t]) & a.maskG;
            us[t] = g;
          }
          status_out[b] = 0;
          F->sci[4] = 0;
        }
      }
    }
    __syncthreads();
    if (F->sci[4] != 0) return;
  } else {
    if (tid == 0) {
      int j = 0;
      for (int t = n - 1; t >= 0; t--) {
        const size_t step_off = ((size_t)b * (size_t)n + (size_t)t) * (size_t)K;
        const uint32_t entry = bt_tbl[step_off + j];
        syms[t] = (uint8_t)(entry & 0xFFu);
        j = (int)(entry >> 8);
      }
      uint32_t g = (uint32_t)st & a.maskG;
      for (int t = 0; t < n; t++) {
        g = ((g << KSC) | (uint32_t)syms[t]) & a.maskG;
        us[t] = g;
      }
      status_out[b] = 0;
    }
    __syncthreads();
  }

  const uint32_t g0 = (uint32_t)st & a.maskG;
  for (int t = tid; t < n; t += NT) {
    const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
    const uint32_t x_t = ((prev_g << KSC) | (us[t] & SYM_MASK)) & a.maskL;
    const int ph = (t + par0) & 3;
    const uint32_t A = x_t * a.K0[ph];
    const uint32_t B = IS_Q2 ? 0u : (x_t * a.K1[ph]);
    const uint32_t c = coarse_word_t<IS_Q2>(A, B);
    uint32_t f_pack = 0u;
    for (int v = 0; v < 4; v++) {
      const int cv = (int)((c >> (8 * v)) & 0xFFu);
      const float xv = X_row[4 * t + v];
      const int base_q = a.sc * cv;
      float best_e = QINF;
      int best_f = 0;
      for (int f = 0; f < nf; f++) {
        const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
        if (e < best_e) {
          best_e = e;
          best_f = f;
        }
      }
      f_pack |= ((uint32_t)best_f << (4 * v));
    }
    states_out[(size_t)b * (size_t)n + (size_t)t] =
        (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
  }
}

template <int NT>
__device__ __noinline__ void min_key_buf_dev(FixedSmem* F, unsigned long long* buf, int n_collected) {
  constexpr int NW = NT / 32;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  unsigned long long best = ~0ull;
  for (int i = tid; i < n_collected; i += NT) {
    best = min(best, buf[i]);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    best = min(best, __shfl_xor_sync(WARP_MASK, best, off));
  }
  unsigned long long* const wbuf = reinterpret_cast<unsigned long long*>(F->e0s);
  if (lane == 0) wbuf[wid] = best;
  __syncthreads();
  if (wid == 0) {
    best = (lane < NW) ? wbuf[lane] : ~0ull;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      best = min(best, __shfl_xor_sync(WARP_MASK, best, off));
    }
    if (lane == 0) buf[0] = best;
  }
  __syncthreads();
}

template <int NT, bool IS_Q2, int KSC, typename SbkT, int MAX_R = 8>
__device__ __noinline__ void pmsplit_parents_pass1_dev(
    FixedSmem* F, const unsigned long long* buf,
    const SbkT* sbk, const uint16_t* sst, const uint16_t* mem,
    const uint32_t* slotA, const uint32_t* slotB,
    uint32_t* bG, float* bM, uint32_t* anc,
    int b, int t, int n, int Knext, int nslots, bool used_tie_fill, bool pack_parent,
    uint32_t K0p, uint32_t K1p, uint32_t* __restrict__ overlap_out, int* __restrict__ status_out) {
  constexpr int R = 1 << KSC;
  constexpr uint32_t SYM_MASK = (uint32_t)(R - 1);
  const int tid = threadIdx.x;
  const bool use_packed = pack_parent && !used_tie_fill;
  if (t == n - 1) {
    if (tid == 0) {
      const unsigned long long kv = buf[0];
      int best_j;
      if (use_packed) {
        best_j = (int)(kv & 0xFFFull);
      } else {
        const uint32_t u = (uint32_t)(kv & 0xFFFFFFFFu);
        const uint32_t bk = u >> KSC;
        const uint32_t sym_v = u & SYM_MASK;
        int lo = 0, hi = nslots - 1;
        while (lo < hi) {
          const int mid = (lo + hi) >> 1;
          if ((uint32_t)sbk[mid] < bk) lo = mid + 1; else hi = mid;
        }
        const int m0 = (int)sst[lo], m1 = (int)sst[lo + 1];
        if (m1 == m0 + 1) {
          best_j = (int)mem[m0];
        } else {
          const uint32_t sK0 = sym_v * K0p;
          const uint32_t sK1 = IS_Q2 ? 0u : (sym_v * K1p);
          float mn = QINF;
          best_j = 0;
          for (int m = m0; m < m1; m++) {
            const uint32_t A = slotA[m] + sK0;
            const uint32_t B = IS_Q2 ? 0u : (slotB[m] + sK1);
            const uint32_t c = coarse_word_t<IS_Q2>(A, B);
            const float cst = bM[mem[m]] + step_err_exact(c, F->tab_err);
            if (cst < mn) {
              mn = cst;
              best_j = (int)mem[m];
            }
          }
        }
      }
      overlap_out[b] = anc[best_j];
      status_out[b] = 0;
    }
    return;
  }

  uint32_t my_anc[MAX_R];
  if (use_packed) {
    #pragma unroll
    for (int r = 0; r < MAX_R; r++) {
      const int k = r * NT + tid;
      if (k < Knext) {
        const unsigned long long kv = buf[k];
        my_anc[r] = anc[(uint32_t)(kv & 0xFFFull)];
      }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < MAX_R; r++) {
      const int k = r * NT + tid;
      if (k < Knext) {
        const unsigned long long kv = buf[k];
        bG[k] = (uint32_t)(kv & 0xFFFFFFFFu) >> 12;
        bM[k] = __uint_as_float((uint32_t)(kv >> 32));
        anc[k] = my_anc[r];
      }
    }
  } else {
    #pragma unroll
    for (int r = 0; r < MAX_R; r++) {
      const int k = r * NT + tid;
      if (k < Knext) {
        const unsigned long long kv = buf[k];
        const uint32_t u = (uint32_t)(kv & 0xFFFFFFFFu);
        const uint32_t bk = u >> KSC;
        const uint32_t sym_v = u & SYM_MASK;
        int lo = 0, hi = nslots - 1;
        while (lo < hi) {
          const int mid = (lo + hi) >> 1;
          if ((uint32_t)sbk[mid] < bk) lo = mid + 1; else hi = mid;
        }
        const int m0 = (int)sst[lo], m1 = (int)sst[lo + 1];
        int best_j;
        if (m1 == m0 + 1) {
          best_j = (int)mem[m0];
        } else {
          const uint32_t sK0 = sym_v * K0p;
          const uint32_t sK1 = IS_Q2 ? 0u : (sym_v * K1p);
          float mn = QINF;
          best_j = 0;
          for (int m = m0; m < m1; m++) {
            const uint32_t A = slotA[m] + sK0;
            const uint32_t B = IS_Q2 ? 0u : (slotB[m] + sK1);
            const uint32_t c = coarse_word_t<IS_Q2>(A, B);
            const float cst = bM[mem[m]] + step_err_exact(c, F->tab_err);
            if (cst < mn) {
              mn = cst;
              best_j = (int)mem[m];
            }
          }
        }
        my_anc[r] = anc[best_j];
      }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < MAX_R; r++) {
      const int k = r * NT + tid;
      if (k < Knext) {
        const unsigned long long kv = buf[k];
        bG[k] = (uint32_t)(kv & 0xFFFFFFFFu);
        bM[k] = __uint_as_float((uint32_t)(kv >> 32));
        anc[k] = my_anc[r];
      }
    }
  }
  if (tid == 0) {
    F->sci[0] = Knext;
    if (!used_tie_fill && Knext > 0) {
      const float m0_next = __uint_as_float((uint32_t)(buf[0] >> 32));
      const float mk_next = __uint_as_float((uint32_t)(buf[Knext - 1] >> 32));
      F->scf[6] = fmaxf(mk_next - m0_next, 1e-4f);
    }
  }
  __syncthreads();
}

template <int NT, bool REF, bool IS_Q2, int KSC, bool PASS1_ANC = false, int MAX_R = 8>
__device__ __forceinline__ void pmsplit_fwd_impl(
    const float* __restrict__ X,
    const int* __restrict__ cstart,
    const int* __restrict__ cend,
    int B, int n, int K, int BUF, int buf_in_smem, int par0, int use_l46_cfg,
    SplitArgs a,
    uint32_t* __restrict__ bt_tbl,
    unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out,
    int* __restrict__ status_out,
    int h_pass1 = 0,
    int anc_in_smem = 0,
    uint32_t* __restrict__ anc_global = nullptr,
    uint32_t* __restrict__ overlap_out = nullptr) {
  constexpr int NW = NT / 32;
  constexpr int R = 1 << KSC;
  constexpr uint32_t SYM_MASK = (uint32_t)(R - 1);
  constexpr int cmax = IS_Q2 ? 30 : 45;
  using SbkT = typename std::conditional<KSC == 8, uint16_t, uint32_t>::type;
  const bool pack_parent = (!REF) && (KSC == 6) && (a.LG <= 20);
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const SplitLay L(K, n, buf_in_smem ? BUF : 0, IS_Q2 ? 1 : 0, KSC, (PASS1_ANC && anc_in_smem) ? K : 0);
  extern __shared__ __align__(16) unsigned char smem_raw[];

  FixedSmem* const F = reinterpret_cast<FixedSmem*>(smem_raw);
  uint32_t* const bG = reinterpret_cast<uint32_t*>(smem_raw + sizeof(FixedSmem));
  uint2* const symK = reinterpret_cast<uint2*>(smem_raw + sizeof(FixedSmem));
  uint32_t* const symK0 = reinterpret_cast<uint32_t*>(smem_raw + sizeof(FixedSmem));
  float* const bM = reinterpret_cast<float*>(smem_raw + L.bM);
  SbkT* const sbk = reinterpret_cast<SbkT*>(smem_raw + L.sbk);
  uint16_t* const sst = reinterpret_cast<uint16_t*>(smem_raw + L.sst);
  uint16_t* const mem = reinterpret_cast<uint16_t*>(smem_raw + L.mem);
  int16_t* const j_slot = reinterpret_cast<int16_t*>(smem_raw + L.j_slot);
  uint32_t* const slotA = reinterpret_cast<uint32_t*>(smem_raw + L.slotA);
  uint32_t* const slotB = IS_Q2 ? nullptr : reinterpret_cast<uint32_t*>(smem_raw + L.slotB);
  unsigned long long* const buf = buf_in_smem
      ? reinterpret_cast<unsigned long long*>(smem_raw + L.buf)
      : (gbuf_all + (size_t)b * (size_t)BUF);

  // 0. Load targets into SMEM (offset stashed in F->sci[4] so neither X nor xs holds a register across Steps 2-5!)
  int bad_x = 0;
  {
    float* const xs0 = reinterpret_cast<float*>(smem_raw + L.xs);
    for (int i = tid; i < n * 4; i += NT) {
      const float xv = X[(size_t)b * (size_t)(n * 4) + i];
      xs0[i] = xv;
      if (!isfinite(xv)) bad_x = 1;
    }
  }
  if (__syncthreads_or(bad_x)) {
    if (tid == 0) status_out[b] = -999999;
    return;
  }

  const int st = cstart[b];
  const int en = PASS1_ANC ? -1 : (cend ? cend[b] : -1);
  const bool have_spill = (!REF) && (a.spn > 0) && (a.spill != nullptr) && (BUF <= 8 * NT);
  if (tid == 0) {
    bG[0] = (uint32_t)st & a.maskG;
    bM[0] = 0.0f;
    F->sci[0] = 1;
    F->sci[4] = L.xs;
    F->scf[6] = 1.0f;
    if (have_spill) {
      int sp = b % a.nres;
      while (atomicCAS(&a.spf[sp], 0, 1) != 0) sp = (sp + 1 < a.nres) ? (sp + 1) : 0;
      F->sci[10] = sp;
    } else {
      F->sci[10] = 0;
    }
  }
  __syncthreads();

  const int spslot = have_spill ? F->sci[10] : 0;
  unsigned long long* const my_spill = have_spill ? (a.spill + (size_t)spslot * (size_t)a.spn) : nullptr;
  const int SPN = have_spill ? a.spn : 0;
  uint32_t* const anc = PASS1_ANC
      ? (anc_in_smem
             ? reinterpret_cast<uint32_t*>(smem_raw + L.anc)
             : (anc_global + (size_t)(have_spill ? spslot : b) * (size_t)K))
      : nullptr;

#define RELEASE_SPILL                                      \
  do {                                                     \
    if (have_spill) {                                      \
      __threadfence();                                     \
      __syncthreads();                                     \
      if (tid == 0) atomicExch(&a.spf[spslot], 0);         \
    }                                                      \
  } while (0)

  const int nf = 1 << a.f_bits;
  const int J_close = (a.LG % KSC == 0) ? (a.LG / KSC) : 0;
  const bool fused_close = (en >= 0) && (J_close == 3) && (n >= 4);
  const int n_loop = fused_close ? (n - 4) : n;

  for (int t = 0; t < n_loop; t++) {
    const int ph = (t + par0) & 3;
    const uint32_t K0p = a.K0[ph], K1p = IS_Q2 ? 0u : a.K1[ph];
    const int Kcur = F->sci[0];

    // 1. Precompute 4 x (cmax+1) optimal fine-bit error table + warp-parallel emin[0..3]
    if (tid < 256) {
      const int v = tid >> 6;
      const int cv = tid & 63;
      float best_e = QINF;
      if (cv <= cmax) {
        const float xv = reinterpret_cast<const float*>(smem_raw + F->sci[4])[4 * t + v];
        const int base_q = a.sc * cv;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) best_e = e;
        }
      }
      F->tab_err[tid] = best_e;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        best_e = fminf(best_e, __shfl_xor_sync(WARP_MASK, best_e, off));
      }
      if (lane == 0) F->scf[8 + wid] = best_e;
    }

    // 2. Group current beam via 4-barrier bucket-radix sort on u32 bkeys ((bk << 12) | j) + parallel slot build!
    if (Kcur == 1) {
      __syncthreads();
      if (tid == 0) {
        const uint32_t g0_cur = bG[0];
        sbk[0] = (SbkT)(g0_cur & a.maskB);
        sst[0] = 0;
        sst[1] = 1;
        mem[0] = 0;
        j_slot[0] = 0;
        const uint32_t hi = (g0_cur << KSC) & a.maskL;
        slotA[0] = hi * K0p;
        if constexpr (!IS_Q2) slotB[0] = hi * K1p;
        F->sci[1] = 1;
        const float em0 = fminf(F->scf[8], F->scf[9]);
        const float em1 = fminf(F->scf[10], F->scf[11]);
        const float em2 = fminf(F->scf[12], F->scf[13]);
        const float em3 = fminf(F->scf[14], F->scf[15]);
        F->scf[0] = em0; F->scf[1] = em1; F->scf[2] = em2; F->scf[3] = em3;
        float e0123 = em0 + em1; e0123 += em2; e0123 += em3;
        F->scf[4] = e0123;
      }
      if (tid < 64) F->hist[tid] = 0;
    } else {
      uint32_t* const bkeys32 = reinterpret_cast<uint32_t*>(buf);
      if (Kcur <= 64) {
        for (int j = tid; j < Kcur; j += NT) {
          bkeys32[j] = ((bG[j] & a.maskB) << 12) | (uint32_t)j;
          j_slot[j] = (int16_t)-1;
        }
        __syncthreads();
        bitonic_fast<NT, uint32_t>(bkeys32, Kcur);
      } else {
        sort_bkeys32_radix_dev<NT>(F, bG, bkeys32, j_slot, Kcur, a.maskB, a.LB);
      }
      if (tid == 0) {
        const float em0 = fminf(F->scf[8], F->scf[9]);
        const float em1 = fminf(F->scf[10], F->scf[11]);
        const float em2 = fminf(F->scf[12], F->scf[13]);
        const float em3 = fminf(F->scf[14], F->scf[15]);
        F->scf[0] = em0; F->scf[1] = em1; F->scf[2] = em2; F->scf[3] = em3;
        float e0123 = em0 + em1; e0123 += em2; e0123 += em3;
        F->scf[4] = e0123;
        F->sci[1] = 0;
      }

      int ns_base = 0;
      for (int base = 0; base < Kcur; base += NT) {
        const int i = base + tid;
        bool is_new = false;
        uint32_t bk = 0;
        uint16_t j_val = 0;
        if (i < Kcur) {
          const uint32_t kv = bkeys32[i];
          bk = kv >> 12;
          j_val = (uint16_t)(kv & 0xFFFu);
          mem[i] = j_val;
          const uint32_t hi = (bG[j_val] << KSC) & a.maskL;
          slotA[i] = hi * K0p;
          if constexpr (!IS_Q2) slotB[i] = hi * K1p;
          is_new = (i == 0) || (bk != (bkeys32[i - 1] >> 12));
        }
        const unsigned m = __ballot_sync(WARP_MASK, is_new);
        const int r_in_warp = __popc(m & ((1u << lane) - 1u));
        if (lane == 0) F->sci[16 + wid] = __popc(m);
        __syncthreads();
        if (wid == 0) {
          int v = (lane < NW) ? F->sci[16 + lane] : 0;
          int incl = v;
          #pragma unroll
          for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up_sync(WARP_MASK, incl, off);
            if (lane >= off) incl += y;
          }
          if (lane < NW) F->sci[16 + lane] = ns_base + (incl - v);
          if (lane == NW - 1) F->sci[1] = ns_base + incl;
        }
        __syncthreads();
        if (is_new) {
          const int s = F->sci[16 + wid] + r_in_warp;
          sbk[s] = (SbkT)bk;
          sst[s] = (uint16_t)i;
          j_slot[j_val] = (int16_t)s;
        }
        ns_base = F->sci[1];
        if (base + NT < Kcur) __syncthreads();
      }
      if (tid == 0) sst[ns_base] = (uint16_t)Kcur;
      if (tid < 64) F->hist[tid] = 0;
    }
    __syncthreads();

    // 2b. Precompute symbol tables (compact uint2 symK + float e0s + float e0lb)
    if constexpr (!REF && KSC == 8) {
      uint8_t* sym_c0_tmp = reinterpret_cast<uint8_t*>(F->hist + 128);
      if (tid < 256) {
        const uint32_t A0 = (uint32_t)tid * K0p;
        const uint32_t B0 = IS_Q2 ? 0u : ((uint32_t)tid * K1p);
        const uint32_t c0 = (A0 & 0x0Fu) + ((A0 >> 4) & 0x0Fu) + (IS_Q2 ? 0u : (B0 & 0x0Fu));
        sym_c0_tmp[tid] = (uint8_t)c0;
        atomicAdd(&F->hist[c0], 1);
      }
      __syncthreads();
      if (wid == 0) {
        const float ea = (lane <= cmax) ? F->tab_err[lane] : QINF;
        const float eb = (lane + 32 <= cmax) ? F->tab_err[lane + 32] : QINF;
        unsigned long long ka = ((unsigned long long)__float_as_uint(ea) << 8) | (unsigned long long)lane;
        unsigned long long kb = ((unsigned long long)__float_as_uint(eb) << 8) | (unsigned long long)(lane + 32);
        warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
        const int c0_a = (int)(ka & 63ull);
        const int c0_b = (int)(kb & 63ull);
        const int cnt_a = (lane <= cmax) ? F->hist[c0_a] : 0;
        const int cnt_b = (lane + 32 <= cmax) ? F->hist[c0_b] : 0;
        int inc_a = cnt_a;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int y = __shfl_up_sync(WARP_MASK, inc_a, off);
          if (lane >= off) inc_a += y;
        }
        const int off_a = inc_a - cnt_a;
        const int tot_a = __shfl_sync(WARP_MASK, inc_a, 31);
        int inc_b = cnt_b;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int y = __shfl_up_sync(WARP_MASK, inc_b, off);
          if (lane >= off) inc_b += y;
        }
        const int off_b = tot_a + (inc_b - cnt_b);
        if (lane <= cmax) F->hist[64 + c0_a] = off_a;
        if (lane + 32 <= cmax) F->hist[64 + c0_b] = off_b;
      }
      __syncthreads();
      if (tid < 256) {
        const int c0 = (int)sym_c0_tmp[tid];
        const int pos = atomicAdd(&F->hist[64 + c0], 1);
        const float e0v = F->tab_err[c0];
        float lb = e0v + F->scf[1]; lb += F->scf[2]; lb += F->scf[3];
        F->ro[pos] = (uint8_t)tid;
        if constexpr (IS_Q2) symK0[pos] = (uint32_t)tid * K0p;
        else symK[pos] = make_uint2((uint32_t)tid * K0p, (uint32_t)tid * K1p);
        F->e0s[pos] = e0v;
        F->e0lb[pos] = lb * 0.999999f;
      }
    } else if constexpr (!REF && KSC == 6) {
      if (wid < 4) {
        const uint32_t q = (uint32_t)wid;
        const uint32_t sym_a = (uint32_t)lane;
        const uint32_t sym_b = (uint32_t)(lane + 32);
        const uint32_t x_a = (q << 6) | sym_a;
        const uint32_t x_b = (q << 6) | sym_b;
        const uint32_t Aa = x_a * K0p, Ba = IS_Q2 ? 0u : (x_a * K1p);
        const uint32_t Ab = x_b * K0p, Bb = IS_Q2 ? 0u : (x_b * K1p);
        const uint32_t c0_a = (Aa & 0x0Fu) + ((Aa >> 4) & 0x0Fu) + (IS_Q2 ? 0u : (Ba & 0x0Fu));
        const uint32_t c0_b = (Ab & 0x0Fu) + ((Ab >> 4) & 0x0Fu) + (IS_Q2 ? 0u : (Bb & 0x0Fu));
        unsigned long long ka = ((unsigned long long)__float_as_uint(F->tab_err[c0_a]) << 8) | (unsigned long long)sym_a;
        unsigned long long kb = ((unsigned long long)__float_as_uint(F->tab_err[c0_b]) << 8) | (unsigned long long)sym_b;
        warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
        const int base_q = (int)(q << 6);
        const uint32_t sa = (uint32_t)(ka & 63ull);
        const uint32_t sb = (uint32_t)(kb & 63ull);
        const float e0a = __uint_as_float((uint32_t)(ka >> 8));
        const float e0b = __uint_as_float((uint32_t)(kb >> 8));
        float lba = e0a + F->scf[1]; lba += F->scf[2]; lba += F->scf[3];
        float lbb = e0b + F->scf[1]; lbb += F->scf[2]; lbb += F->scf[3];
        F->ro[base_q + lane] = (uint8_t)sa;
        F->ro[base_q + lane + 32] = (uint8_t)sb;
        if constexpr (IS_Q2) {
          symK0[base_q + lane] = sa * K0p;
          symK0[base_q + lane + 32] = sb * K0p;
        } else {
          symK[base_q + lane] = make_uint2(sa * K0p, sa * K1p);
          symK[base_q + lane + 32] = make_uint2(sb * K0p, sb * K1p);
        }
        F->e0s[base_q + lane] = e0a;
        F->e0s[base_q + lane + 32] = e0b;
        F->e0lb[base_q + lane] = lba * 0.999999f;
        F->e0lb[base_q + lane + 32] = lbb * 0.999999f;
      }
    } else {
      if (tid < R) {
        F->ro[tid] = (uint8_t)tid;
        if constexpr (IS_Q2) symK0[tid] = (uint32_t)tid * K0p;
        else symK[tid] = make_uint2((uint32_t)tid * K0p, (uint32_t)tid * K1p);
        F->e0s[tid] = 0.0f;
        F->e0lb[tid] = 0.0f;
      }
    }
    __syncthreads();

    const int nslots = F->sci[1];
    const float emin0123 = F->scf[4];
    const float Mmin = bM[0];

    const int cdd = n - 1 - t;
    const bool end_exact = (en >= 0) && (t == n - 1);
    const uint32_t end_u = (uint32_t)en & a.maskG;
    const int cbits = (en >= 0 && cdd >= 1 && a.LG - cdd * KSC > 0) ? (a.LG - cdd * KSC) : 0;
    const uint32_t cmask = cbits > 0 ? ((1u << cbits) - 1u) : 0u;
    const uint32_t cval = cbits > 0 ? (((uint32_t)en >> (cdd * KSC)) & cmask) : 0u;
    const bool no_end_filter = (!end_exact) && (cbits == 0);

    auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
      if (end_exact) return u == end_u;
      if (cbits > 0) return (u & cmask) == cval;
      return true;
    };

    // 3. Ascending-M candidate collection with straight-line 2x-ILP + L41 spill + shift-binned L46 tightening
    const float base_f = Mmin + emin0123;
    const uint32_t u_base_step = __float_as_uint(fmaxf(base_f, 0.0f));
    if (tid == 0) {
      const bool small_step = (nslots * R <= BUF) || end_exact;
      if (REF || small_step) {
        F->scf[7] = QINF;
      } else {
        const float sp = fmaxf(F->scf[6] * a.tmul, fmaxf(1e-4f, base_f * 1e-6f));
        float T0 = base_f + sp;
        if (!(T0 > base_f)) T0 = __uint_as_float(min(u_base_step + 1u, 0x7F800000u));
        F->scf[7] = T0;
      }
      F->sci[5] = (int)u_base_step;
      F->sci[6] = 0x7F800000;
    }
    __syncthreads();

    int n_collected = 0;
    bool used_tie_fill = false;
    const int j_chunk = (Kcur >= 64) ? (KSC == 6 ? 8 : 4) : 1;

    for (int iter = 0; iter < 32; iter++) {
      const float T = F->scf[7];
      const uint32_t u_T0 = __float_as_uint(T);
      const bool use_l46 = (!REF) && use_l46_cfg && have_spill && (T < QINF) && (u_T0 > u_base_step);
      const int sh_l46 = use_l46 ? hist_shift(u_T0 - u_base_step) : 0;

      if (tid == 0) {
        F->sci[2] = 0;
        F->sci[3] = 0;
        F->sci[11] = (int)u_T0;
        F->sci[12] = IS_Q2 ? K : (K + (K >> 3));
        F->sci[13] = 0;
      }
      if (use_l46 && tid < NBIN) F->hist[tid] = 0;
      __syncthreads();

      auto commit_hits = [&](bool hit_a, float cst_a, uint32_t u_a,
                             bool hit_b, float cst_b, uint32_t u_b,
                             float& T_work_ref) __attribute__((always_inline)) {
        const unsigned ma = __ballot_sync(WARP_MASK, hit_a);
        const unsigned mb = __ballot_sync(WARP_MASK, hit_b);
        if (!(ma | mb)) return;
        const int pa = __popc(ma);
        const int pb = __popc(mb);
        const int ptot = pa + pb;
        int base_idx = 0;
        if (lane == 0) base_idx = atomicAdd(&F->sci[2], ptot);
        base_idx = __shfl_sync(WARP_MASK, base_idx, 0);
        if (hit_a) {
          const int idx = base_idx + __popc(ma & ((1u << lane) - 1u));
          const uint32_t uc = __float_as_uint(cst_a);
          const unsigned long long key = ((unsigned long long)uc << 32) | (unsigned long long)u_a;
          if (idx < BUF) buf[idx] = key;
          else if (have_spill && idx < BUF + SPN) my_spill[idx - BUF] = key;
          if (use_l46) {
            const uint32_t d = (uc > u_base_step) ? (uc - u_base_step) : 0u;
            atomicAdd(&F->hist[min(NBIN - 1, (int)(d >> sh_l46))], 1);
          }
        }
        if (hit_b) {
          const int idx = base_idx + pa + __popc(mb & ((1u << lane) - 1u));
          const uint32_t uc = __float_as_uint(cst_b);
          const unsigned long long key = ((unsigned long long)uc << 32) | (unsigned long long)u_b;
          if (idx < BUF) buf[idx] = key;
          else if (have_spill && idx < BUF + SPN) my_spill[idx - BUF] = key;
          if (use_l46) {
            const uint32_t d = (uc > u_base_step) ? (uc - u_base_step) : 0u;
            atomicAdd(&F->hist[min(NBIN - 1, (int)(d >> sh_l46))], 1);
          }
        }
        if (use_l46) {
          int do_ret = 0;
          if (lane == 0) {
            const int trig = atomicAdd(&F->sci[12], 0);
            if (base_idx + ptot >= trig && atomicCAS(&F->sci[13], 0, 1) == 0) do_ret = 1;
          }
          if (__shfl_sync(WARP_MASK, do_ret, 0)) {
            int acc = 0, eb = NBIN - 1;
            for (int b0 = 0; b0 < NBIN; b0 += 32) {
              int inc = atomicAdd(&F->hist[b0 + lane], 0);
              #pragma unroll
              for (int off = 1; off < 32; off <<= 1) {
                const int y = __shfl_up_sync(WARP_MASK, inc, off);
                if (lane >= off) inc += y;
              }
              const unsigned hb = __ballot_sync(WARP_MASK, acc + inc >= K);
              if (hb) {
                eb = b0 + __ffs(hb) - 1;
                break;
              }
              acc += __shfl_sync(WARP_MASK, inc, 31);
            }
            if (lane == 0) {
              if (eb < NBIN - 1) {
                const uint32_t u_new = u_base_step + ((uint32_t)(eb + 1) << sh_l46);
                if (u_new > u_base_step && u_new < u_T0) {
                  atomicMin(reinterpret_cast<unsigned int*>(&F->sci[11]), u_new);
                }
              }
              atomicAdd(&F->sci[12], IS_Q2 ? max(64, K >> 3) : max(128, K >> 2));
              atomicExch(&F->sci[13], 0);
            }
            uint32_t uw = 0;
            if (lane == 0) uw = (uint32_t)atomicAdd(&F->sci[11], 0);
            T_work_ref = __uint_as_float(__shfl_sync(WARP_MASK, uw, 0));
          }
        }
      };

      while (true) {
        int j0 = 0;
        uint32_t u_tw = u_T0;
        if (lane == 0) {
          j0 = atomicAdd(&F->sci[3], j_chunk);
          if (use_l46) u_tw = (uint32_t)atomicAdd(&F->sci[11], 0);
        }
        j0 = __shfl_sync(WARP_MASK, j0, 0);
        if (j0 >= Kcur) break;
        float T_work = use_l46 ? __uint_as_float(__shfl_sync(WARP_MASK, u_tw, 0)) : T;
        if (!REF && bM[j0] + emin0123 >= T_work) break;
        const int j_end = min(j0 + j_chunk, Kcur);

        for (int j = j0; j < j_end; j++) {
          const int s = (int)j_slot[j];
          if (s < 0) continue;
          const float m_min = bM[j];
          if (!REF && m_min + emin0123 >= T_work) break;
          const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
          const uint32_t bk = (uint32_t)sbk[s];

          if constexpr (!REF && KSC == 8) {
            const float gap = T_work - m_min;
            if (m1 == m0 + 1 && no_end_filter) {
              const uint32_t sA = slotA[m0];
              const uint32_t sB = IS_Q2 ? 0u : slotB[m0];
              for (int i0 = 0; i0 < 256; i0 += 64) {
                if (F->e0lb[i0] >= gap) break;
                const bool do_b = (F->e0lb[i0 + 32] < gap);
                if (do_b && (F->e0lb[i0 + 63] < gap)) {
                  const int ia = i0 + lane;
                  const int ib = i0 + 32 + lane;
                  uint32_t ca, cb;
                  if constexpr (IS_Q2) {
                    ca = coarse_word_t<true>(sA + symK0[ia], 0u);
                    cb = coarse_word_t<true>(sA + symK0[ib], 0u);
                  } else {
                    const uint2 ka = symK[ia];
                    const uint2 kb = symK[ib];
                    ca = coarse_word_t<false>(sA + ka.x, sB + ka.y);
                    cb = coarse_word_t<false>(sA + kb.x, sB + kb.y);
                  }
                  const float e0a = F->e0s[ia], e0b = F->e0s[ib];
                  const float e1a = F->tab_err[64u + ((ca >> 8) & 0xFFu)];
                  const float e1b = F->tab_err[64u + ((cb >> 8) & 0xFFu)];
                  const float e2a = F->tab_err[128u + ((ca >> 16) & 0xFFu)];
                  const float e2b = F->tab_err[128u + ((cb >> 16) & 0xFFu)];
                  const float e3a = F->tab_err[192u + (ca >> 24)];
                  const float e3b = F->tab_err[192u + (cb >> 24)];
                  const float csta = m_min + (((e0a + e1a) + e2a) + e3a);
                  const float cstb = m_min + (((e0b + e1b) + e2b) + e3b);
                  const bool ha = (csta < T_work);
                  const bool hb = (cstb < T_work);
                  if (__any_sync(WARP_MASK, ha || hb)) {
                    const uint32_t ua = ha ? ((bk << 8) | (uint32_t)F->ro[ia]) : 0u;
                    const uint32_t ub = hb ? ((bk << 8) | (uint32_t)F->ro[ib]) : 0u;
                    commit_hits(ha, csta, ua, hb, cstb, ub, T_work);
                  }
                } else if (do_b) {
                  const int ia = i0 + lane;
                  const int ib = i0 + 32 + lane;
                  const uint32_t ca = IS_Q2
                      ? coarse_word_t<true>(sA + symK0[ia], 0u)
                      : coarse_word_t<false>(sA + symK[ia].x, sB + symK[ia].y);
                  const float csta = m_min + step_err_tail3(ca, F->e0s[ia], F->tab_err);
                  const bool ha = (csta < T_work);
                  float cstb = QINF;
                  bool hb = false;
                  if (F->e0lb[ib] < gap) {
                    const uint32_t cb = IS_Q2
                        ? coarse_word_t<true>(sA + symK0[ib], 0u)
                        : coarse_word_t<false>(sA + symK[ib].x, sB + symK[ib].y);
                    cstb = m_min + step_err_tail3(cb, F->e0s[ib], F->tab_err);
                    hb = (cstb < T_work);
                  }
                  if (__any_sync(WARP_MASK, ha || hb)) {
                    const uint32_t ua = ha ? ((bk << 8) | (uint32_t)F->ro[ia]) : 0u;
                    const uint32_t ub = hb ? ((bk << 8) | (uint32_t)F->ro[ib]) : 0u;
                    commit_hits(ha, csta, ua, hb, cstb, ub, T_work);
                  }
                  break;
                } else {
                  const int ia = i0 + lane;
                  float csta = QINF;
                  bool ha = false;
                  if (F->e0lb[ia] < gap) {
                    const uint32_t ca = IS_Q2
                        ? coarse_word_t<true>(sA + symK0[ia], 0u)
                        : coarse_word_t<false>(sA + symK[ia].x, sB + symK[ia].y);
                    csta = m_min + step_err_tail3(ca, F->e0s[ia], F->tab_err);
                    ha = (csta < T_work);
                  }
                  if (__any_sync(WARP_MASK, ha)) {
                    const uint32_t ua = ha ? ((bk << 8) | (uint32_t)F->ro[ia]) : 0u;
                    commit_hits(ha, csta, ua, false, QINF, 0u, T_work);
                  }
                  break;
                }
              }
            } else {
              for (int i0 = 0; i0 < 256; i0 += 32) {
                if (F->e0lb[i0] >= gap) break;
                const int i = i0 + lane;
                const uint32_t u = (bk << 8) | (uint32_t)F->ro[i];
                bool ok = no_end_filter ? true : valid_u(u);
                float best = T_work;
                if (ok) {
                  const float lbv = F->e0lb[i];
                  if (m_min + lbv < T_work) {
                    const uint32_t skx = IS_Q2 ? symK0[i] : symK[i].x;
                    const uint32_t sky = IS_Q2 ? 0u : symK[i].y;
                    const float e0v = F->e0s[i];
                    for (int m = m0; m < m1; m++) {
                      const float M = bM[mem[m]];
                      if (M + lbv >= best) break;
                      const uint32_t c = coarse_word_t<IS_Q2>(slotA[m] + skx, IS_Q2 ? 0u : (slotB[m] + sky));
                      const float cst = M + step_err_tail3(c, e0v, F->tab_err);
                      if (cst < best) best = cst;
                    }
                  }
                }
                const bool hit = ok && (best < T_work);
                if (__any_sync(WARP_MASK, hit)) {
                  commit_hits(hit, best, u, false, QINF, 0u, T_work);
                }
              }
            }
          } else if constexpr (!REF && KSC == 6) {
            const int qoff = (int)(bk & 3u) << 6;
            const float gap = T_work - m_min;
            if (F->e0lb[qoff] >= gap) continue;
            if (m1 == m0 + 1 && no_end_filter) {
              const uint32_t sA = slotA[m0];
              const uint32_t sB = IS_Q2 ? 0u : slotB[m0];
              const uint32_t pj = (uint32_t)mem[m0];
              const int ia = qoff + lane;
              const int ib = qoff + 32 + lane;
              const bool do_b = (F->e0lb[qoff + 32] < gap);
              if (do_b && (F->e0lb[qoff + 63] < gap)) {
                uint32_t ca, cb;
                if constexpr (IS_Q2) {
                  ca = coarse_word_t<true>(sA + symK0[ia], 0u);
                  cb = coarse_word_t<true>(sA + symK0[ib], 0u);
                } else {
                  const uint2 ka = symK[ia];
                  const uint2 kb = symK[ib];
                  ca = coarse_word_t<false>(sA + ka.x, sB + ka.y);
                  cb = coarse_word_t<false>(sA + kb.x, sB + kb.y);
                }
                const float e0a = F->e0s[ia], e0b = F->e0s[ib];
                const float e1a = F->tab_err[64u + ((ca >> 8) & 0xFFu)];
                const float e1b = F->tab_err[64u + ((cb >> 8) & 0xFFu)];
                const float e2a = F->tab_err[128u + ((ca >> 16) & 0xFFu)];
                const float e2b = F->tab_err[128u + ((cb >> 16) & 0xFFu)];
                const float e3a = F->tab_err[192u + (ca >> 24)];
                const float e3b = F->tab_err[192u + (cb >> 24)];
                const float csta = m_min + (((e0a + e1a) + e2a) + e3a);
                const float cstb = m_min + (((e0b + e1b) + e2b) + e3b);
                const bool ha = (csta < T_work);
                const bool hb = (cstb < T_work);
                if (__any_sync(WARP_MASK, ha || hb)) {
                  const uint32_t raw_ua = (bk << 6) | (uint32_t)F->ro[ia];
                  const uint32_t raw_ub = (bk << 6) | (uint32_t)F->ro[ib];
                  const uint32_t ua = ha ? (pack_parent ? ((raw_ua << 12) | pj) : raw_ua) : 0u;
                  const uint32_t ub = hb ? (pack_parent ? ((raw_ub << 12) | pj) : raw_ub) : 0u;
                  commit_hits(ha, csta, ua, hb, cstb, ub, T_work);
                }
              } else if (do_b) {
                const uint32_t ca = IS_Q2
                    ? coarse_word_t<true>(sA + symK0[ia], 0u)
                    : coarse_word_t<false>(sA + symK[ia].x, sB + symK[ia].y);
                const float csta = m_min + step_err_tail3(ca, F->e0s[ia], F->tab_err);
                const bool ha = (csta < T_work);
                float cstb = QINF;
                bool hb = false;
                if (F->e0lb[ib] < gap) {
                  const uint32_t cb = IS_Q2
                      ? coarse_word_t<true>(sA + symK0[ib], 0u)
                      : coarse_word_t<false>(sA + symK[ib].x, sB + symK[ib].y);
                  cstb = m_min + step_err_tail3(cb, F->e0s[ib], F->tab_err);
                  hb = (cstb < T_work);
                }
                if (__any_sync(WARP_MASK, ha || hb)) {
                  const uint32_t raw_ua = (bk << 6) | (uint32_t)F->ro[ia];
                  const uint32_t raw_ub = (bk << 6) | (uint32_t)F->ro[ib];
                  const uint32_t ua = ha ? (pack_parent ? ((raw_ua << 12) | pj) : raw_ua) : 0u;
                  const uint32_t ub = hb ? (pack_parent ? ((raw_ub << 12) | pj) : raw_ub) : 0u;
                  commit_hits(ha, csta, ua, hb, cstb, ub, T_work);
                }
              } else {
                float csta = QINF;
                bool ha = false;
                if (F->e0lb[ia] < gap) {
                  const uint32_t ca = IS_Q2
                      ? coarse_word_t<true>(sA + symK0[ia], 0u)
                      : coarse_word_t<false>(sA + symK[ia].x, sB + symK[ia].y);
                  csta = m_min + step_err_tail3(ca, F->e0s[ia], F->tab_err);
                  ha = (csta < T_work);
                }
                if (__any_sync(WARP_MASK, ha)) {
                  const uint32_t raw_ua = (bk << 6) | (uint32_t)F->ro[ia];
                  const uint32_t ua = ha ? (pack_parent ? ((raw_ua << 12) | pj) : raw_ua) : 0u;
                  commit_hits(ha, csta, ua, false, QINF, 0u, T_work);
                }
              }
            } else {
              for (int i0 = 0; i0 < 64; i0 += 32) {
                if (F->e0lb[qoff + i0] >= gap) break;
                const int i = qoff + i0 + lane;
                const uint32_t u = (bk << 6) | (uint32_t)F->ro[i];
                bool ok = no_end_filter ? true : valid_u(u);
                float best = T_work;
                uint32_t best_j = 0u;
                if (ok) {
                  const float lbv = F->e0lb[i];
                  if (m_min + lbv < T_work) {
                    const uint32_t skx = IS_Q2 ? symK0[i] : symK[i].x;
                    const uint32_t sky = IS_Q2 ? 0u : symK[i].y;
                    const float e0v = F->e0s[i];
                    for (int m = m0; m < m1; m++) {
                      const float M = bM[mem[m]];
                      if (M + lbv >= best) break;
                      const uint32_t c = coarse_word_t<IS_Q2>(slotA[m] + skx, IS_Q2 ? 0u : (slotB[m] + sky));
                      const float cst = M + step_err_tail3(c, e0v, F->tab_err);
                      if (cst < best) { best = cst; best_j = (uint32_t)mem[m]; }
                    }
                  }
                }
                const bool hit = ok && (best < T_work);
                if (__any_sync(WARP_MASK, hit)) {
                  const uint32_t payload = pack_parent ? ((u << 12) | best_j) : u;
                  commit_hits(hit, best, payload, false, QINF, 0u, T_work);
                }
              }
            }
          } else {
            for (int i0 = 0; i0 < R; i0 += 32) {
              const int i = i0 + lane;
              bool ok = (i < R);
              uint32_t u = 0;
              float best = T;
              if (ok) {
                u = (bk << KSC) | (uint32_t)F->ro[i];
                ok = valid_u(u);
                if (ok) {
                  const uint32_t skx = IS_Q2 ? symK0[i] : symK[i].x;
                  const uint32_t sky = IS_Q2 ? 0u : symK[i].y;
                  for (int m = m0; m < m1; m++) {
                    const uint32_t c = coarse_word_t<IS_Q2>(slotA[m] + skx, IS_Q2 ? 0u : (slotB[m] + sky));
                    const float cst = bM[mem[m]] + step_err_exact(c, F->tab_err);
                    if (cst < best) best = cst;
                  }
                }
              }
              const bool hit = ok && (best < T);
              if (__any_sync(WARP_MASK, hit)) {
                commit_hits(hit, best, u, false, QINF, 0u, T_work);
              }
            }
          }
        }
      }
      __syncthreads();

      const int cnt = F->sci[2];
      const uint32_t u_Tfinal = use_l46 ? (uint32_t)F->sci[11] : u_T0;

      if (cnt <= BUF && (cnt >= K || T == QINF)) {
        n_collected = cnt;
        break;
      }

      if (cnt < K) {
        if (tid == 0) {
          const uint32_t u_hi = (uint32_t)F->sci[6];
          if (u_T0 > (uint32_t)F->sci[5] && u_T0 < u_hi) F->sci[5] = (int)u_T0;
          if (u_hi < 0x7F800000u) {
            const uint32_t u_lo = (uint32_t)F->sci[5];
            F->scf[7] = (u_lo + 1u >= u_hi) ? __uint_as_float(u_hi) : __uint_as_float(u_lo + ((u_hi - u_lo) >> 1));
          } else {
            if (iter >= 8) {
              F->scf[7] = QINF;
            } else {
              const float span = fmaxf(T - base_f, fmaxf(1e-3f, base_f * 1e-5f));
              float next_T = base_f + span * 2.5f;
              if (!(next_T > T)) next_T = __uint_as_float(min(u_T0 + 1u, 0x7F800000u));
              F->scf[7] = next_T;
            }
          }
        }
        __syncthreads();
        continue;
      }

      if (have_spill && cnt <= BUF + SPN) {
        const int resolved = resolve_spill_dev<NT>(F, buf, my_spill, BUF, K, cnt, u_base_step, u_T0, u_Tfinal);
        if (resolved > 0) {
          n_collected = resolved;
          break;
        }
      } else {
        if (tid == 0) {
          if (u_Tfinal < (uint32_t)F->sci[6]) F->sci[6] = (int)u_Tfinal;
        }
        __syncthreads();
      }

      if (iter == 31) {
        if (tid == 0) status_out[b] = -100000 - t;
        RELEASE_SPILL;
        return;
      }

      const uint32_t u_lo = (uint32_t)F->sci[5];
      const uint32_t u_hi = (uint32_t)F->sci[6];

      if (u_lo + 1u >= u_hi) {
        const int got = tie_fill_dev<NT, IS_Q2, KSC, SbkT>(F, buf, sbk, sst, mem, slotA, slotB, bM,
                                                       nslots, K, BUF, K0p, K1p, u_lo,
                                                       end_exact, end_u, cbits, cmask, cval);
        if (got < 0) {
          if (tid == 0) status_out[b] = -100000 - t;
          RELEASE_SPILL;
          return;
        }
        n_collected = got;
        used_tie_fill = true;
        break;
      }

      hist_fallback_dev<NT, REF, IS_Q2, KSC, SbkT>(F, sbk, sst, mem, slotA, slotB, bM,
                                               nslots, K, emin0123, u_lo, u_hi, no_end_filter,
                                               end_exact, end_u, cbits, cmask, cval);
    }

    if (n_collected == 0) {
      if (tid == 0) status_out[b] = -1 - t;
      RELEASE_SPILL;
      return;
    }

    // 4. Bit-exact 5-barrier bucket-radix top-K selection + warp-register sort!
    if constexpr (PASS1_ANC) {
      if (t == n - 1) {
        min_key_buf_dev<NT>(F, buf, n_collected);
      } else if (BUF <= 8 * NT) {
        topk_and_sort_radix_dev<NT>(F, buf, n_collected, K, BUF);
      } else {
        bitonic_fast<NT, unsigned long long>(buf, n_collected);
      }
    } else {
      if (BUF <= 8 * NT) {
        topk_and_sort_radix_dev<NT>(F, buf, n_collected, K, BUF);
      } else {
        bitonic_fast<NT, unsigned long long>(buf, n_collected);
      }
    }

    const int Knext = min(n_collected, K);

    // 5. Parent recovery + next beam update (PASS1_ANC skips parent recovery on t < h and writes ZERO bt_tbl!)
    if constexpr (PASS1_ANC) {
      if (t < h_pass1) {
        const bool use_packed = pack_parent && !used_tie_fill;
        for (int k = tid; k < Knext; k += NT) {
          const unsigned long long kv = buf[k];
          const uint32_t low = (uint32_t)(kv & 0xFFFFFFFFu);
          const uint32_t u = use_packed ? (low >> 12) : low;
          bG[k] = u;
          bM[k] = __uint_as_float((uint32_t)(kv >> 32));
          if (t == h_pass1 - 1) anc[k] = u & a.maskG;
        }
        if (tid == 0) {
          F->sci[0] = Knext;
          if (!used_tie_fill && Knext > 0) {
            const float m0_next = __uint_as_float((uint32_t)(buf[0] >> 32));
            const float mk_next = __uint_as_float((uint32_t)(buf[Knext - 1] >> 32));
            F->scf[6] = fmaxf(mk_next - m0_next, 1e-4f);
          }
        }
        __syncthreads();
      } else {
        pmsplit_parents_pass1_dev<NT, IS_Q2, KSC, SbkT, MAX_R>(
            F, buf, sbk, sst, mem, slotA, slotB, bG, bM, anc,
            b, t, n, Knext, nslots, used_tie_fill, pack_parent, K0p, K1p, overlap_out, status_out);
      }
    } else {
      const size_t step_off = ((size_t)b * (size_t)n + (size_t)t) * (size_t)K;

      if (pack_parent && !used_tie_fill) {
        for (int k = tid; k < Knext; k += NT) {
          const unsigned long long kv = buf[k];
          const uint32_t low = (uint32_t)(kv & 0xFFFFFFFFu);
          const uint32_t u = low >> 12;
          const uint32_t best_j = low & 0xFFFu;
          bt_tbl[step_off + k] = (best_j << 8) | (u & SYM_MASK);
          bG[k] = u;
          bM[k] = __uint_as_float((uint32_t)(kv >> 32));
        }
      } else {
        for (int k = tid; k < Knext; k += NT) {
          const unsigned long long kv = buf[k];
          const uint32_t u = (uint32_t)(kv & 0xFFFFFFFFu);
          const uint32_t bk = u >> KSC;
          const uint32_t sym_v = u & SYM_MASK;
          int lo = 0, hi = nslots - 1;
          while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if ((uint32_t)sbk[mid] < bk) lo = mid + 1; else hi = mid;
          }
          const int m0 = (int)sst[lo], m1 = (int)sst[lo + 1];
          int best_j;
          if (m1 == m0 + 1) {
            best_j = (int)mem[m0];
          } else {
            const uint32_t sK0 = sym_v * K0p;
            const uint32_t sK1 = IS_Q2 ? 0u : (sym_v * K1p);
            float mn = QINF;
            best_j = 0;
            for (int m = m0; m < m1; m++) {
              const uint32_t A = slotA[m] + sK0;
              const uint32_t B = IS_Q2 ? 0u : (slotB[m] + sK1);
              const uint32_t c = coarse_word_t<IS_Q2>(A, B);
              const float cst = bM[mem[m]] + step_err_exact(c, F->tab_err);
              if (cst < mn) {
                mn = cst;
                best_j = (int)mem[m];
              }
            }
          }
          bt_tbl[step_off + k] = ((uint32_t)best_j << 8) | sym_v;
        }
        __syncthreads();
        for (int k = tid; k < Knext; k += NT) {
          const unsigned long long kv = buf[k];
          bG[k] = (uint32_t)(kv & 0xFFFFFFFFu);
          bM[k] = __uint_as_float((uint32_t)(kv >> 32));
        }
      }
      if (tid == 0) {
        F->sci[0] = Knext;
        if (!used_tie_fill && Knext > 0) {
          const float m0_next = __uint_as_float((uint32_t)(buf[0] >> 32));
          const float mk_next = __uint_as_float((uint32_t)(buf[Knext - 1] >> 32));
          F->scf[6] = fmaxf(mk_next - m0_next, 1e-4f);
        }
      }
      __syncthreads();
    }
  }

  // 6 & 7. Finalize closure, backtrack, and reconstruct states + fine nibbles (skipped in PASS1_ANC!)
  if constexpr (!PASS1_ANC) {
    const float* const xs_fin = reinterpret_cast<const float*>(smem_raw + F->sci[4]);
    finalize_and_reconstruct_dev<NT, REF, IS_Q2, KSC>(F, xs_fin, bG, bM, buf, bt_tbl,
                                                  b, n, K, par0, st, en, fused_close,
                                                  a, states_out, status_out);
  }
  RELEASE_SPILL;
#undef RELEASE_SPILL
}

template <bool REF, bool IS_Q2, int KSC>
__global__ void __launch_bounds__(NT, 2) pmsplit_fwd(
    const float* __restrict__ X, const int* __restrict__ cstart, const int* __restrict__ cend,
    int B, int n, int K, int BUF, int buf_in_smem, int par0, int use_l46_cfg, SplitArgs a,
    uint32_t* __restrict__ bt_tbl, unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out, int* __restrict__ status_out) {
  pmsplit_fwd_impl<NT, REF, IS_Q2, KSC, false>(X, cstart, cend, B, n, K, BUF, buf_in_smem, par0, use_l46_cfg, a,
                                               bt_tbl, gbuf_all, states_out, status_out);
}

template <bool IS_Q2, int KSC>
__global__ void __launch_bounds__(NT, 3) pmsplit_fwd_3b(
    const float* __restrict__ X, const int* __restrict__ cstart, const int* __restrict__ cend,
    int B, int n, int K, int BUF, int buf_in_smem, int par0, int use_l46_cfg, SplitArgs a,
    uint32_t* __restrict__ bt_tbl, unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out, int* __restrict__ status_out) {
  pmsplit_fwd_impl<NT, false, IS_Q2, KSC, false>(X, cstart, cend, B, n, K, BUF, buf_in_smem, par0, use_l46_cfg, a,
                                                 bt_tbl, gbuf_all, states_out, status_out);
}

template <bool IS_Q2, int KSC>
__global__ void __launch_bounds__(384, 3) pmsplit_fwd_384_3b(
    const float* __restrict__ X, const int* __restrict__ cstart, const int* __restrict__ cend,
    int B, int n, int K, int BUF, int buf_in_smem, int par0, int use_l46_cfg, SplitArgs a,
    uint32_t* __restrict__ bt_tbl, unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out, int* __restrict__ status_out) {
  pmsplit_fwd_impl<384, false, IS_Q2, KSC, false>(X, cstart, cend, B, n, K, BUF, buf_in_smem, par0, use_l46_cfg, a,
                                                  bt_tbl, gbuf_all, states_out, status_out);
}

template <bool REF, bool IS_Q2, int KSC>
__global__ void __launch_bounds__(NT, 2) pmsplit_fwd_p1(
    const float* __restrict__ X, const int* __restrict__ cstart,
    int B, int n, int h_pass1, int K, int BUF, int buf_in_smem, int anc_in_smem,
    int par0, int use_l46_cfg, SplitArgs a,
    uint32_t* __restrict__ anc_global, unsigned long long* __restrict__ gbuf_all,
    uint32_t* __restrict__ overlap_out, int* __restrict__ status_out) {
  pmsplit_fwd_impl<NT, REF, IS_Q2, KSC, true>(X, cstart, nullptr, B, n, K, BUF, buf_in_smem, par0, use_l46_cfg, a,
                                              nullptr, gbuf_all, nullptr, status_out,
                                              h_pass1, anc_in_smem, anc_global, overlap_out);
}

template <bool IS_Q2, int KSC>
__global__ void __launch_bounds__(NT, 3) pmsplit_fwd_p1_3b(
    const float* __restrict__ X, const int* __restrict__ cstart,
    int B, int n, int h_pass1, int K, int BUF, int buf_in_smem, int anc_in_smem,
    int par0, int use_l46_cfg, SplitArgs a,
    uint32_t* __restrict__ anc_global, unsigned long long* __restrict__ gbuf_all,
    uint32_t* __restrict__ overlap_out, int* __restrict__ status_out) {
  pmsplit_fwd_impl<NT, false, IS_Q2, KSC, true, 2>(X, cstart, nullptr, B, n, K, BUF, buf_in_smem, par0, use_l46_cfg, a,
                                                   nullptr, gbuf_all, nullptr, status_out,
                                                   h_pass1, anc_in_smem, anc_global, overlap_out);
}

template <bool IS_Q2, int KSC>
__global__ void __launch_bounds__(384, 3) pmsplit_fwd_p1_384_3b(
    const float* __restrict__ X, const int* __restrict__ cstart,
    int B, int n, int h_pass1, int K, int BUF, int buf_in_smem, int anc_in_smem,
    int par0, int use_l46_cfg, SplitArgs a,
    uint32_t* __restrict__ anc_global, unsigned long long* __restrict__ gbuf_all,
    uint32_t* __restrict__ overlap_out, int* __restrict__ status_out) {
  pmsplit_fwd_impl<384, false, IS_Q2, KSC, true, 2>(X, cstart, nullptr, B, n, K, BUF, buf_in_smem, par0, use_l46_cfg, a,
                                                    nullptr, gbuf_all, nullptr, status_out,
                                                    h_pass1, anc_in_smem, anc_global, overlap_out);
}

__global__ void pmsplit_decode_kern(
    const int64_t* __restrict__ st,
    int64_t N_total, int n_steps, int par0,
    int is_q2, uint32_t sc, uint32_t delta,
    uint32_t K0_0, uint32_t K0_1, uint32_t K0_2, uint32_t K0_3,
    uint32_t K1_0, uint32_t K1_1, uint32_t K1_2, uint32_t K1_3,
    uint8_t* __restrict__ out) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N_total) return;
  const int t = (int)(idx % n_steps);
  const int ph = (t + par0) & 3;
  const uint32_t K0 = (ph == 0) ? K0_0 : (ph == 1) ? K0_1 : (ph == 2) ? K0_2 : K0_3;
  const uint32_t K1 = (ph == 0) ? K1_0 : (ph == 1) ? K1_1 : (ph == 2) ? K1_2 : K1_3;
  const uint64_t sv = (uint64_t)st[idx];
  const uint32_t x = (uint32_t)(sv & 0xFFFFFFFFull);
  const uint32_t fp = (uint32_t)((sv >> 32) & 0xFFFFull);
  const uint32_t c = coarse_word(x * K0, is_q2 ? 0u : (x * K1), is_q2);
  const uint32_t f = (fp & 0xFu) | ((fp & 0xF0u) << 4) | ((fp & 0xF00u) << 8) | ((fp & 0xF000u) << 12);
  const uint32_t r = sc * c + delta * f;
  out[4 * idx + 0] = (uint8_t)(r & 0xFFu);
  out[4 * idx + 1] = (uint8_t)((r >> 8) & 0xFFu);
  out[4 * idx + 2] = (uint8_t)((r >> 16) & 0xFFu);
  out[4 * idx + 3] = (uint8_t)((r >> 24) & 0xFFu);
}

struct DevInfo {
  int max_smem = 0;
  int smem_per_sm = 0;
  int sm_count = 0;
  int max_threads_sm = 0;
  bool valid = false;
};

struct SpillPool {
  torch::Tensor spill;
  torch::Tensor spf;
  torch::Tensor anc;
  int nres = 0;
  int spn = 0;
  int anc_k = 0;
};

static std::mutex g_ws_mu;
static std::map<int, DevInfo> g_dev_info;
static std::map<std::pair<int, const void*>, std::pair<int, int>> g_attr_cache;
static std::map<std::pair<int, uintptr_t>, SpillPool> g_spill_pools;

static DevInfo get_dev_info(int dev) {
  std::lock_guard<std::mutex> lk(g_ws_mu);
  auto it = g_dev_info.find(dev);
  if (it != g_dev_info.end() && it->second.valid) return it->second;
  DevInfo di;
#ifdef __HIP_PLATFORM_AMD__
  int warp_size = 0;
  TORCH_CHECK(hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, dev) == hipSuccess);
  TORCH_CHECK(warp_size == 32,
              "pmsplit: ROCm/HIP encoder requires Wave32 (warpSize == 32, RDNA gfx10xx/gfx11xx/gfx12xx), got warpSize=",
              warp_size, " on device ", dev, " (CDNA Wave64 GPUs are not supported)");
  (void)hipDeviceGetAttribute(&di.max_smem, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
  (void)hipDeviceGetAttribute(&di.smem_per_sm, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, dev);
  (void)hipDeviceGetAttribute(&di.sm_count, hipDeviceAttributeMultiprocessorCount, dev);
  (void)hipDeviceGetAttribute(&di.max_threads_sm, hipDeviceAttributeMaxThreadsPerMultiProcessor, dev);
#else
  cudaDeviceGetAttribute(&di.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaDeviceGetAttribute(&di.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  cudaDeviceGetAttribute(&di.sm_count, cudaDevAttrMultiProcessorCount, dev);
  cudaDeviceGetAttribute(&di.max_threads_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
#endif
  if (di.smem_per_sm < di.max_smem) di.smem_per_sm = di.max_smem;
  di.valid = true;
  g_dev_info[dev] = di;
  return di;
}

static inline cudaError_t check_cuda_clear_split(cudaError_t err) {
  if (err != cudaSuccess) (void)cudaGetLastError();
  return err;
}

static void configure_kernel_smem(int dev, const void* kern_ptr, int smem_bytes) {
#ifdef __HIP_PLATFORM_AMD__
  (void)kern_ptr;
  const DevInfo di = get_dev_info(dev);
  TORCH_CHECK(smem_bytes <= di.max_smem, "pmsplit: shared memory request too large: ", smem_bytes,
              " > ", di.max_smem);
  return;
#else
  int want_carveout = (int)cudaSharedmemCarveoutDefault;
  if (smem_bytes > 65536) {
    want_carveout = (int)cudaSharedmemCarveoutMaxShared;
  } else if (smem_bytes * 3 > 65536) {
    want_carveout = (int)cudaSharedmemCarveoutMaxShared;
  }
  std::lock_guard<std::mutex> lk(g_ws_mu);
  auto key = std::make_pair(dev, kern_ptr);
  auto it = g_attr_cache.find(key);
  if (it != g_attr_cache.end() && it->second.first >= smem_bytes && it->second.second == want_carveout) {
    return;
  }
  const int set_smem = (it != g_attr_cache.end()) ? max(it->second.first, smem_bytes) : smem_bytes;
  {
    cudaError_t e = check_cuda_clear_split(
        cudaFuncSetAttribute(kern_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, set_smem));
    TORCH_CHECK(e == cudaSuccess, "pmsplit: shared memory request too large: ", set_smem,
                " (", cudaGetErrorString(e), ")");
  }
  {
    cudaError_t e = check_cuda_clear_split(
        cudaFuncSetAttribute(kern_ptr, cudaFuncAttributePreferredSharedMemoryCarveout, want_carveout));
    TORCH_CHECK(e == cudaSuccess, "pmsplit: carveout attribute failed (", cudaGetErrorString(e), ")");
  }
  g_attr_cache[key] = std::make_pair(set_smem, want_carveout);
#endif
}

static SpillPool get_spill_pool(int dev, cudaStream_t stream, int nres, int spn, int anc_k, const torch::Device& tdev) {
  std::lock_guard<std::mutex> lk(g_ws_mu);
  auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
  auto it = g_spill_pools.find(key);
  if (it != g_spill_pools.end() && it->second.nres >= nres && it->second.spn >= spn) {
    if (anc_k > it->second.anc_k) {
      it->second.anc = torch::empty({(int64_t)it->second.nres * (int64_t)anc_k},
                                    torch::TensorOptions().dtype(torch::kInt32).device(tdev));
      it->second.anc_k = anc_k;
    }
    return it->second;
  }
  SpillPool p;
  p.nres = (it != g_spill_pools.end()) ? max(nres, it->second.nres) : nres;
  p.spn = (it != g_spill_pools.end()) ? max(spn, it->second.spn) : spn;
  p.anc_k = (it != g_spill_pools.end()) ? max(anc_k, it->second.anc_k) : anc_k;
  p.spill = torch::empty({(int64_t)p.nres * (int64_t)p.spn}, torch::TensorOptions().dtype(torch::kInt64).device(tdev));
  p.spf = torch::zeros({p.nres}, torch::TensorOptions().dtype(torch::kInt32).device(tdev));
  if (p.anc_k > 0) {
    p.anc = torch::empty({(int64_t)p.nres * (int64_t)p.anc_k}, torch::TensorOptions().dtype(torch::kInt32).device(tdev));
  }
  g_spill_pools[key] = p;
  return p;
}

void clear_workspace() {
  std::lock_guard<std::mutex> lk(g_ws_mu);
  g_spill_pools.clear();
}

template <bool REF, bool IS_Q2, int KSC>
static void launch_spec(
    int dev, cudaStream_t stream, bool use_384_3b, bool use_3b,
    const float* Xp, const int* csp, const int* cep,
    int B, int n, int K, int BUF, bool buf_in_smem, int smem_bytes, int par0, int use_l46_cfg,
    const SplitArgs& a, uint32_t* bt_p, unsigned long long* gbuf_p,
    int64_t* states_p, int* status_p) {
  if constexpr (!REF) {
    if (use_384_3b) {
      auto kern = pmsplit_fwd_384_3b<IS_Q2, KSC>;
      configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes);
      kern<<<B, 384, smem_bytes, stream>>>(
          Xp, csp, cep, B, n, K, BUF, buf_in_smem ? 1 : 0, par0, use_l46_cfg, a, bt_p, gbuf_p, states_p, status_p);
      return;
    }
    if (use_3b) {
      auto kern = pmsplit_fwd_3b<IS_Q2, KSC>;
      configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes);
      kern<<<B, NT, smem_bytes, stream>>>(
          Xp, csp, cep, B, n, K, BUF, buf_in_smem ? 1 : 0, par0, use_l46_cfg, a, bt_p, gbuf_p, states_p, status_p);
      return;
    }
  }
  auto kern = pmsplit_fwd<REF, IS_Q2, KSC>;
  configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes);
  kern<<<B, NT, smem_bytes, stream>>>(
      Xp, csp, cep, B, n, K, BUF, buf_in_smem ? 1 : 0, par0, use_l46_cfg, a, bt_p, gbuf_p, states_p, status_p);
}

template <bool REF, bool IS_Q2, int KSC>
static void launch_spec_p1(
    int dev, cudaStream_t stream, bool use_384_3b, bool use_3b,
    const float* Xp, const int* csp,
    int B, int n, int h_pass1, int K, int BUF, bool buf_in_smem, bool anc_in_smem, int smem_bytes,
    int par0, int use_l46_cfg, const SplitArgs& a,
    uint32_t* anc_p, unsigned long long* gbuf_p,
    uint32_t* overlap_p, int* status_p) {
  if constexpr (!REF) {
    if (use_384_3b) {
      auto kern = pmsplit_fwd_p1_384_3b<IS_Q2, KSC>;
      configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes);
      kern<<<B, 384, smem_bytes, stream>>>(
          Xp, csp, B, n, h_pass1, K, BUF, buf_in_smem ? 1 : 0, anc_in_smem ? 1 : 0,
          par0, use_l46_cfg, a, anc_p, gbuf_p, overlap_p, status_p);
      return;
    }
    if (use_3b) {
      auto kern = pmsplit_fwd_p1_3b<IS_Q2, KSC>;
      configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes);
      kern<<<B, NT, smem_bytes, stream>>>(
          Xp, csp, B, n, h_pass1, K, BUF, buf_in_smem ? 1 : 0, anc_in_smem ? 1 : 0,
          par0, use_l46_cfg, a, anc_p, gbuf_p, overlap_p, status_p);
      return;
    }
  }
  auto kern = pmsplit_fwd_p1<REF, IS_Q2, KSC>;
  configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes);
  kern<<<B, NT, smem_bytes, stream>>>(
      Xp, csp, B, n, h_pass1, K, BUF, buf_in_smem ? 1 : 0, anc_in_smem ? 1 : 0,
      par0, use_l46_cfg, a, anc_p, gbuf_p, overlap_p, status_p);
}

template <bool REF, bool PASS1_ANC = false>
static std::vector<torch::Tensor> run_encode(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit, int64_t h_pass1 = 0) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4,
              "pmsplit: X must be CUDA float32 [B, n, 4]");
  const int B = (int)X.size(0);
  const int n = (int)X.size(1);
  TORCH_CHECK(B > 0 && n > 0 && n <= 256, "pmsplit: bad B / n");
  if constexpr (PASS1_ANC) {
    TORCH_CHECK(h_pass1 >= 1 && h_pass1 < n, "pmsplit: h must be in [1, n - 1]");
  }
  TORCH_CHECK(cstart.is_cuda() && cstart.dtype() == torch::kInt32 && cstart.numel() == B,
              "pmsplit: cstart must be CUDA int32 [B]");
  TORCH_CHECK(cend.numel() == 0 || (cend.is_cuda() && cend.dtype() == torch::kInt32 && cend.numel() == B),
              "pmsplit: cend must be empty or CUDA int32 [B]");
  TORCH_CHECK(L == 24 || L == 32, "pmsplit: L must be 24 or 32");
  TORCH_CHECK(kS_c == 6 || kS_c == 8, "pmsplit: kS_c must be 6 or 8");
  TORCH_CHECK(f_bits >= 2 && f_bits <= 4, "pmsplit: f_bits must be 2, 3 or 4");
  TORCH_CHECK(K >= 1 && K <= 4096, "pmsplit: K must be in 1..4096");
  TORCH_CHECK(fv.numel() == 8, "pmsplit: fv must hold 8 uint32 constants (K0[0..3], K1[0..3])");

  torch::Tensor fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                             ? fv
                             : fv.to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* fvp = fv_cpu.data_ptr<int64_t>();

  SplitArgs a{};
  for (int i = 0; i < 4; i++) {
    a.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFll);
    a.K1[i] = (uint32_t)(fvp[4 + i] & 0xFFFFFFFFll);
  }
  a.L = (int)L;
  a.kS_c = (int)kS_c;
  a.LG = (int)(L - kS_c);
  a.LB = a.LG - a.kS_c;
  a.R = 1 << a.kS_c;
  a.maskL = (L >= 32) ? 0xFFFFFFFFu : ((1u << L) - 1u);
  a.maskG = (1u << a.LG) - 1u;
  a.maskB = (1u << a.LB) - 1u;
  a.f_bits = (int)f_bits;
  a.is_q2 = (int)is_q2;
  a.sc = (int)sc;
  a.delta = (int)delta;
  a.centre = (float)centre;
  a.unit = (float)unit;
  a.tmul = is_q2 ? 2.40f : 2.00f;

  const int dev = X.get_device();
  const DevInfo di = get_dev_info(dev);
  const int max_smem = di.max_smem;
  const int smem_per_sm_avail = max(max_smem, di.smem_per_sm - 1024);

  int P2K = NT;
  while (P2K < K) P2K <<= 1;

  // Dynamic architecture-portable BUF & occupancy selection across sm_80 (163 KiB),
  // sm_86/89/120 (99 KiB RTX PRO 6000 Blackwell), and sm_90/100 (227 KiB H100/H200/B200):
  //   - K <= 512: BUF = 2048 (~30-32 KiB -> 3 blk/SM x 384 threads even on 99 KiB sm_86/89/120!)
  //   - K <= 1024: Q3 uses BUF = 4096 when 2 blocks/SM still fit (sm_80/90/100), else BUF = 2048
  //     (~43.5 KiB -> preserves 2 blocks/SM occupancy on 99 KiB sm_86/89/120 GPUs!)
  //   - K <= 2048: BUF = 4096 (~83.5 KiB -> fits in SMEM even on 99 KiB sm_120, 2 blk/SM on sm_90/100!)
  //   - K <= 4096: BUF = 8192 (uses global gbuf cleanly whenever SMEM exceeds opt-in limit)
  int BUF;
  if (K <= 512) {
    BUF = 2048;
  } else if (K <= 1024) {
    if (is_q2) {
      BUF = 2048;
    } else {
      const SplitLay lay4k((int)K, n, 4096, (int)is_q2, (int)kS_c);
      BUF = (lay4k.total <= max_smem && lay4k.total * 2 <= smem_per_sm_avail) ? 4096 : 2048;
    }
  } else if (K <= 2048) {
    BUF = 4096;
  } else {
    BUF = 8192;
  }
  if (BUF < P2K) BUF = P2K;
  TORCH_CHECK((BUF & (BUF - 1)) == 0, "pmsplit: BUF must be a power of two");

  SplitLay lay_sm((int)K, n, BUF, (int)is_q2, (int)kS_c);
  bool buf_in_smem = (lay_sm.total <= max_smem);
  if (!buf_in_smem && BUF > 2 * P2K && BUF > 2048) {
    BUF = max(2048, 2 * P2K);
    lay_sm = SplitLay((int)K, n, BUF, (int)is_q2, (int)kS_c);
    buf_in_smem = (lay_sm.total <= max_smem);
  }
  const int smem_base = buf_in_smem ? lay_sm.total : SplitLay((int)K, n, 0, (int)is_q2, (int)kS_c).total;
  TORCH_CHECK(smem_base <= max_smem, "pmsplit: required SMEM exceeds device opt-in limit");

  // 384-thread 3-blk/SM dispatch targets 99 KiB / 1536-thread GPUs (sm_86/89/120) where 512x3 cannot run;
  // 2048-thread GPUs (sm_80/90/100) stay on 512x3 (1536 thr/SM) which is 3-8% faster at K<=512.
  const int smem_alloc_1k = (smem_base + 1023) & ~1023;
  const bool use_384_3b = (!REF) && (di.max_threads_sm < 2048) && (K <= 512) && (BUF <= 2048) && (B > 2 * di.sm_count) &&
                          (di.max_threads_sm >= 3 * 384) && (smem_alloc_1k * 3 <= smem_per_sm_avail);
  const bool want_3b = (!use_384_3b) && ((K <= 512) || (is_q2 != 0 && K <= 1024));
  const bool use_3b = (!REF) && want_3b && (di.max_threads_sm >= 3 * NT) && (smem_base * 3 <= smem_per_sm_avail) &&
                      (di.max_threads_sm >= 2048);
  const int base_blks = (use_384_3b || use_3b) ? 3 : ((smem_base * 2 <= smem_per_sm_avail) ? 2 : 1);

  bool anc_in_smem = false;
  int smem_bytes = smem_base;
  if constexpr (PASS1_ANC) {
    const SplitLay lay_anc((int)K, n, buf_in_smem ? BUF : 0, (int)is_q2, (int)kS_c, (int)K);
    if (lay_anc.total <= max_smem && lay_anc.total * base_blks <= smem_per_sm_avail) {
      anc_in_smem = true;
      smem_bytes = lay_anc.total;
    }
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

  const bool use_spill = (!REF) && (BUF <= 4096);
  SpillPool sp_pool;
  if (use_spill) {
    const int blk_per_sm = max(1, min(4, di.max_threads_sm / 256));
    const int nres = max(1, di.sm_count * blk_per_sm);
    const int need_anc_k = (PASS1_ANC && !anc_in_smem) ? (int)K : 0;
    sp_pool = get_spill_pool(dev, stream, nres, DEFAULT_SPN, need_anc_k, X.device());
    a.spill = reinterpret_cast<unsigned long long*>(sp_pool.spill.data_ptr<int64_t>());
    a.spf = sp_pool.spf.data_ptr<int>();
    a.nres = sp_pool.nres;
    a.spn = sp_pool.spn;
  }

  auto opts_u32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
  auto status = torch::zeros({B}, opts_u32);
  auto gbuf = buf_in_smem ? torch::empty({0}, opts_i64) : torch::empty({(int64_t)B * BUF}, opts_i64);

  auto Xc = X.is_contiguous() ? X : X.contiguous();
  auto cs = cstart.is_contiguous() ? cstart : cstart.contiguous();
  const float* Xp = Xc.data_ptr<float>();
  const int* csp = cs.data_ptr<int>();
  unsigned long long* gbuf_p = buf_in_smem ? nullptr : reinterpret_cast<unsigned long long*>(gbuf.data_ptr<int64_t>());
  int* status_p = status.data_ptr<int>();

  if constexpr (PASS1_ANC) {
    auto overlap = torch::empty({B}, opts_u32);
    torch::Tensor anc_tmp;
    uint32_t* anc_p = nullptr;
    if (!anc_in_smem) {
      if (use_spill) {
        anc_p = reinterpret_cast<uint32_t*>(sp_pool.anc.data_ptr<int>());
      } else {
        anc_tmp = torch::empty({(int64_t)B * (int64_t)K}, opts_u32);
        anc_p = reinterpret_cast<uint32_t*>(anc_tmp.data_ptr<int>());
      }
    }
    uint32_t* ov_p = reinterpret_cast<uint32_t*>(overlap.data_ptr<int>());
    if (is_q2) {
      if (kS_c == 6) {
        launch_spec_p1<REF, true, 6>(dev, stream, use_384_3b, use_3b, Xp, csp, B, n, (int)h_pass1, (int)K, BUF, buf_in_smem,
                                     anc_in_smem, smem_bytes, (int)par0, 1, a, anc_p, gbuf_p, ov_p, status_p);
      } else {
        launch_spec_p1<REF, true, 8>(dev, stream, use_384_3b, use_3b, Xp, csp, B, n, (int)h_pass1, (int)K, BUF, buf_in_smem,
                                     anc_in_smem, smem_bytes, (int)par0, 1, a, anc_p, gbuf_p, ov_p, status_p);
      }
    } else {
      if (kS_c == 8) {
        launch_spec_p1<REF, false, 8>(dev, stream, use_384_3b, use_3b, Xp, csp, B, n, (int)h_pass1, (int)K, BUF, buf_in_smem,
                                      anc_in_smem, smem_bytes, (int)par0, 1, a, anc_p, gbuf_p, ov_p, status_p);
      } else {
        launch_spec_p1<REF, false, 6>(dev, stream, use_384_3b, use_3b, Xp, csp, B, n, (int)h_pass1, (int)K, BUF, buf_in_smem,
                                      anc_in_smem, smem_bytes, (int)par0, 1, a, anc_p, gbuf_p, ov_p, status_p);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {overlap, status};
  } else {
    auto bt = torch::empty({B, n, K}, opts_u32);
    auto states = torch::empty({B, n}, opts_i64);
    auto ce = (cend.numel() && !cend.is_contiguous()) ? cend.contiguous() : cend;
    const int* cep = ce.numel() ? ce.data_ptr<int>() : nullptr;
    uint32_t* bt_p = reinterpret_cast<uint32_t*>(bt.data_ptr<int>());
    int64_t* states_p = states.data_ptr<int64_t>();

    if (is_q2) {
      if (kS_c == 6) {
        launch_spec<REF, true, 6>(dev, stream, use_384_3b, use_3b, Xp, csp, cep, B, n, (int)K, BUF, buf_in_smem, smem_bytes,
                                  (int)par0, 1, a, bt_p, gbuf_p, states_p, status_p);
      } else {
        launch_spec<REF, true, 8>(dev, stream, use_384_3b, use_3b, Xp, csp, cep, B, n, (int)K, BUF, buf_in_smem, smem_bytes,
                                  (int)par0, 1, a, bt_p, gbuf_p, states_p, status_p);
      }
    } else {
      if (kS_c == 8) {
        launch_spec<REF, false, 8>(dev, stream, use_384_3b, use_3b, Xp, csp, cep, B, n, (int)K, BUF, buf_in_smem, smem_bytes,
                                   (int)par0, 1, a, bt_p, gbuf_p, states_p, status_p);
      } else {
        launch_spec<REF, false, 6>(dev, stream, use_384_3b, use_3b, Xp, csp, cep, B, n, (int)K, BUF, buf_in_smem, smem_bytes,
                                   (int)par0, 1, a, bt_p, gbuf_p, states_p, status_p);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {states, status};
  }
}

std::vector<torch::Tensor> encode_pass(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit) {
  return run_encode<false, false>(X, cstart, cend, L, kS_c, f_bits, is_q2, sc, delta, K, par0, fv, centre, unit);
}

std::vector<torch::Tensor> encode_pass_ref(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit) {
  return run_encode<true, false>(X, cstart, cend, L, kS_c, f_bits, is_q2, sc, delta, K, par0, fv, centre, unit);
}

std::vector<torch::Tensor> encode_pass1_overlap(
    torch::Tensor X, torch::Tensor cstart, int64_t h,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit) {
  auto e = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(X.device()));
  return run_encode<false, true>(X, cstart, e, L, kS_c, f_bits, is_q2, sc, delta, K, par0, fv, centre, unit, h);
}

std::vector<torch::Tensor> encode_pass1_overlap_ref(
    torch::Tensor X, torch::Tensor cstart, int64_t h,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t is_q2, int64_t sc, int64_t delta,
    int64_t K, int64_t par0, torch::Tensor fv, double centre, double unit) {
  auto e = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(X.device()));
  return run_encode<true, true>(X, cstart, e, L, kS_c, f_bits, is_q2, sc, delta, K, par0, fv, centre, unit, h);
}

torch::Tensor decode(
    torch::Tensor states, int64_t par0, int64_t is_q2, int64_t sc, int64_t delta, torch::Tensor fv) {
  TORCH_CHECK(states.is_cuda() && states.dtype() == torch::kInt64 && states.dim() >= 1,
              "pmsplit.decode: states must be CUDA int64 [..., n]");
  TORCH_CHECK(fv.numel() == 8, "pmsplit.decode: fv must have 8 constants");
  torch::Tensor fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                             ? fv
                             : fv.to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* fvp = fv_cpu.data_ptr<int64_t>();
  auto sc_t = states.is_contiguous() ? states : states.contiguous();
  const int64_t n_steps = sc_t.size(-1);
  const int64_t N_total = sc_t.numel();
  std::vector<int64_t> out_shape(sc_t.sizes().begin(), sc_t.sizes().end());
  out_shape.push_back(4);
  auto out = torch::empty(out_shape, torch::TensorOptions().dtype(torch::kUInt8).device(states.device()));
  if (N_total > 0) {
    const int threads = 256;
    const int blocks = (int)((N_total + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(states.get_device());
    pmsplit_decode_kern<<<blocks, threads, 0, stream>>>(
        sc_t.data_ptr<int64_t>(), N_total, (int)n_steps, (int)par0,
        (int)is_q2, (uint32_t)sc, (uint32_t)delta,
        (uint32_t)fvp[0], (uint32_t)fvp[1], (uint32_t)fvp[2], (uint32_t)fvp[3],
        (uint32_t)fvp[4], (uint32_t)fvp[5], (uint32_t)fvp[6], (uint32_t)fvp[7],
        out.data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode_pass", &encode_pass, "FITQ 1.0 split-trellis fast beam Viterbi pass");
  m.def("encode_pass_ref", &encode_pass_ref, "FITQ 1.0 split-trellis exact reference beam Viterbi pass");
  m.def("encode_pass1_overlap", &encode_pass1_overlap, "FITQ 1.0 split-trellis Pass-1 overlap-only anc[K] pass");
  m.def("encode_pass1_overlap_ref", &encode_pass1_overlap_ref, "FITQ 1.0 split-trellis reference Pass-1 overlap-only anc[K] pass");
  m.def("decode", &decode, "FITQ 1.0 split-trellis bit-exact u8 decoder");
  m.def("clear_workspace", &clear_workspace, "Release persistent per-stream L41 spill buffers");
}
