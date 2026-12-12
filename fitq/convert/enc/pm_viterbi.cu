// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
// Group-pruned Viterbi (M-algorithm on the group trellis) for LONG-state, time-varying hash codes (Climb3's c3_pm32 /
// c3_hyb32 family): L <= 32 state bits, kS bits shifted in per step (s' = ((s << kS) | c) mod 2^L), V = 4 values per
// step computed on the fly from the state, with a value function that alternates by step parity:
//   even step: p = ((s >> ESH) & EM) * C0;  odd step: p = s * C1 (+ (s >> OADD) * C0 if OADD > 0);  then
//   p ^= rotl(p, XR) on odd steps (on even steps too if XRE; XR = 0: none)
//   R = X17 ? (p & 0x77777777) * 0x11 : p;  q_v = byte v of R;  value_v = (q_v - centre) * unit.
// Groups: g = s mod 2^LG (LG = L - kS bits survive into every successor). Successor of group g by symbol c is the state
// s' = (g << kS) | c (mod 2^L) in group u = s' mod 2^LG = ((g mod 2^LB) << kS) | c, LB = LG - kS ("bucket" bits).
// Per step: the K kept groups (beam) are bucketed by g mod 2^LB; every successor group u = (b << kS) | c of a
// non-empty bucket b gets cost(u) = min over the bucket's kept groups g of M(g) + err(s'(g, c)) (lexicographic on
// (cost, kept index)), and the next beam = the K successors with the smallest (cost, u). Work per step = K * 2^kS
// error evaluations per selection pass (K = 256, kS = 12: L20's exact work); the selection keeps no dense 2^LG array:
// a threshold T is adapted (guess from the previous step, 256-bin histogram on [Mmin, Mmin + T)) until the candidates
// below T fit a shared-memory buffer and number >= K; the buffer is bitonic-sorted by the 64-bit key (cost bits, u);
// the winners' parent beam indices are recomputed after the sort (same arithmetic and tie order as the pass).
// Start: constrained (tail-biting pass 2): the beam is the single group `start`; free: every group, cost err(u)
// (needs an even first step, ESH = 0 and EM within the low LG bits, so the value depends on u only; the host falls
// back to start group 0 otherwise). End constrained: at step
// n - 2 only successors with u mod 2^LB == end >> kS are kept (so the end group stays reachable), at step n - 1 only
// u == end. Output per step: beam groups gl [B, n, K] (0xFFFFFFFF = empty) and parent beam index gp [B, n, K];
// the host backtracks. Unweighted squared error only (the harness's table-code quantiser path).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__HIP_PLATFORM_AMD__) && \
    ((defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || defined(__GFX9__) || \
     defined(__GFX8__) || defined(__GFX7__))
#error "FITQ ROCm/HIP encoders require Wave32 (RDNA gfx10xx/gfx11xx/gfx12xx); CDNA Wave64 (warpSize == 64) is not supported."
#endif

#ifdef __HIP_PLATFORM_AMD__
using warp_mask_t = unsigned long long;
#define WARP_MASK 0xFFFFFFFFull
#else
using warp_mask_t = unsigned;
#define WARP_MASK 0xFFFFFFFFu
#endif

#define QINF __int_as_float(0x7f800000)
#define BUFN 8192
#define NBIN 256
// the exact tie selection (VArgs::tsel) on / off (tests; default on) and the count of steps where it ran
static bool g_tiesel = true;
void set_tiesel(bool on) { g_tiesel = on; }
// Optional opt-in SMEM cap override (0 = real hardware opt-in; >0 = min(hw_optin, cap) for tests).
static int g_smem_cap = 0;
void set_smem_cap(int64_t cap) {
  TORCH_CHECK(cap >= 0, "smem cap must be >= 0");
  g_smem_cap = (int)cap;
}
// Clear the thread-local CUDA error before throwing so an SMEM/attribute refusal never poisons subsequent CUDA calls.
static inline cudaError_t fitq_get_max_smem_per_block(int* out, int dev) {
#ifdef __HIP_PLATFORM_AMD__
  int warp_size = 0;
  hipError_t werr = hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, dev);
  if (werr != hipSuccess) return werr;
  TORCH_CHECK(warp_size == 32,
              "pm_viterbi: ROCm/HIP encoder requires Wave32 (warpSize == 32, RDNA gfx10xx/gfx11xx/gfx12xx), got warpSize=",
              warp_size, " on device ", dev, " (CDNA Wave64 GPUs are not supported)");
  return hipDeviceGetAttribute(out, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
#else
  return cudaDeviceGetAttribute(out, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
#endif
}
static inline cudaError_t fitq_set_max_dyn_smem(const void* fn, int sm) {
#ifdef __HIP_PLATFORM_AMD__
  (void)fn;
  (void)sm;
  return cudaSuccess;
#else
  return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
#endif
}
static inline cudaError_t check_cuda_clear(cudaError_t err) {
  if (err != cudaSuccess) (void)cudaGetLastError();
  return err;
}
__device__ unsigned long long g_tsel;

struct VArgs {
  uint32_t C0, C1, em;
  int esh, oadd;
  uint32_t oam;   // odd-step addend: ((s >> oadd) & oam) * C0 if oadd > 0
  int XR, xre, x17;
  float centre, unit;
  // field-sum kind (nf > 0, Climb4's k4 codes; period 1): R = sum_i rotl(P_src_i, rot_i) & mask_i, P0 = s C0, P1 = s C1
  int nf, fsrc[3], frot[3];
  uint32_t fmask[3];
  // FastFour mode 4 (x17 & 0xFF == 4, V = 2): y = PRMT(s, 0, ysel) (bytes of the state laid out by the selector,
  // 4 = zero byte), P = y * (odd ? C1 : C0), bytes 0 / 1 = sums of P's low / high nibbles over the bytes in nm, pad
  uint32_t ysel, nm;
  // Code56 mode 7 ('pdf', x17 & 0xFF == 7, V = 2; packed 5 / 6-bit codes, design/code56): parameters in ysel (x17
  // bits 16..31, see pdf_word); nm unused
  // FastFour mode 5 (x17 & 0xFF == 5, V = 4, period 4: the step's phase t mod 4 selects the constant):
  // r1 = s * (C0, C1, K2, K3)[ph], r2 = s * C2x, r5 = rotl(r2 & M2, R5) + (r1 & M1), word = r5 * 0x11 + (A5 ? r1 : r2)
  // (mode 5 SyAv; A5 = 1: r1 addend); parameters from
  // fv = (K2, K3, C2x, M1, M2, R5 | A5 << 8)
  uint32_t K2, K3, C2x, M1, M2;
  int R5, A5;
  // (tsel): where the 24 threshold passes end with more keys below T than the buffer holds (ties at the
  // threshold), the K smallest (cost bits, u) keys by an exact radix select instead of the truncation flag
  int tsel;
};

// mode 4's nibble mask (bytes of nbm -> 0x0F per selected byte)
static inline uint32_t nib_mask(int nbm) {
  uint32_t m = 0;
  for (int i = 0; i < 4; i++)
    if ((nbm >> i) & 1) m |= 0x0Fu << (8 * i);
  return m;
}

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int r) { return r ? (x << r) | (x >> (32 - r)) : x; }

// Code56 value mode 7 ('pdf' family of design/code56/sweep56.py; V = 2, period 2). prm = x17 bits 16..31:
//   bits 0-1 pre-mix kind (0: y = s, 1: y = rotl(s, r), 2: y = s ^ (s >> r)), bits 2-6 r, bits 7-11 field shift f,
//   bit 12 w3. P = y * (odd ? C1 : C0), F = s >> f;
//   w3 = 0: byte 0 = 4 x (sum of P's four low nibbles) + (F & 3), byte 1 = 4 x (sum of its high nibbles) + ((F >> 8) & 3)
//   w3 = 1: Q = P & 0x77777777, byte 0 = 8 x (sum of Q's low 3-bit fields) + (F & 7), byte 1 = 8 x (high) + ((F >> 8) & 7)
//   bytes 2, 3 = pad. Equals the harness value code (IDP pair: dp4a_us(P & m, 0xC4.. / 0x88.., dp4a(P, 0x40.. / 0x80.., F & ..))).
__device__ __forceinline__ uint32_t pdf_word(uint32_t s, int odd, uint32_t C0, uint32_t C1, uint32_t prm, uint32_t pad) {
  const int kind = prm & 3, r = (prm >> 2) & 31, fsh = (prm >> 7) & 31;
  const uint32_t y = kind == 0 ? s : kind == 1 ? rotl32(s, r) : (s ^ (s >> r));
  const uint32_t p = y * (odd ? C1 : C0), F = s >> fsh;
  uint32_t w0, w1;
  if ((prm >> 12) & 1) {
    w0 = 8u * ((((p & 0x07070707u) * 0x01010101u) >> 24)) + (F & 7u);
    w1 = 8u * (((((p >> 4) & 0x07070707u) * 0x01010101u) >> 24)) + ((F >> 8) & 7u);
  } else {
    w0 = 4u * ((((p & 0x0F0F0F0Fu) * 0x01010101u) >> 24)) + (F & 3u);
    w1 = 4u * (((((p >> 4) & 0x0F0F0F0Fu) * 0x01010101u) >> 24)) + ((F >> 8) & 3u);
  }
  return w0 | (w1 << 8) | (pad << 16) | (pad << 24);
}

// ph = the step's phase (t + par0) mod 4; every mode but 5 uses its parity
__device__ __forceinline__ uint32_t pm_word(uint32_t s, int ph, const VArgs& a) {
  const int odd = ph & 1;
  if ((a.x17 & 0xFF) == 5) {
    const uint32_t r1 = s * (ph == 0 ? a.C0 : ph == 1 ? a.C1 : ph == 2 ? a.K2 : a.K3), r2 = s * a.C2x;
    return (rotl32(r2 & a.M2, a.R5) + (r1 & a.M1)) * 0x11u + (a.A5 ? r1 : r2);
  }
  if ((a.x17 & 0xFF) == 3) {   // Climb4 c4_v2l24 (period 1, V = 2): x = s | (s & 0xFF) << 24, P = x C0, bytes 0 / 1 =
    const uint32_t p = (s | (s << 24)) * a.C0;   // sums of P's low / high nibbles; bytes 2 / 3 = pad (targets padded
    const uint32_t w0 = ((p & 0x0F0F0F0Fu) * 0x01010101u) >> 24, w1 = (((p >> 4) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
    const uint32_t pad = (uint32_t)(a.x17 >> 8) & 0xFFu;   // with the pad's own value: zero error)
    return w0 | (w1 << 8) | (pad << 16) | (pad << 24);
  }
  if ((a.x17 & 0xFF) == 7) return pdf_word(s, odd, a.C0, a.C1, a.ysel, (uint32_t)(a.x17 >> 8) & 0xFFu);
  if ((a.x17 & 0xFF) == 4) {   // mode 4 nibble-sum value function
    const uint32_t p = __byte_perm(s, 0u, a.ysel) * (odd ? a.C1 : a.C0);
    const uint32_t w0 = ((p & a.nm) * 0x01010101u) >> 24, w1 = (((p >> 4) & a.nm) * 0x01010101u) >> 24;
    const uint32_t pad = (uint32_t)(a.x17 >> 8) & 0xFFu;
    return w0 | (w1 << 8) | (pad << 16) | (pad << 24);
  }
  if (a.nf) {
    const uint32_t P0 = s * a.C0, P1 = s * a.C1;
    uint32_t r = 0;
    for (int i = 0; i < a.nf; i++) r += rotl32(a.fsrc[i] ? P1 : P0, a.frot[i]) & a.fmask[i];
    return r;
  }
  uint32_t p = odd ? s * a.C1 + (a.oadd ? ((s >> a.oadd) & a.oam) * a.C0 : 0u) : ((s >> a.esh) & a.em) * a.C0;
  if (a.XR && (odd || a.xre)) p ^= rotl32(p, a.XR);
  const int mode = a.x17 & 0xFF;   // 0 uniform bytes, 1 x17 shaping, 2 nibble sum (p & 0x0F..) + (rotl(p, k) & 0x0F..)
  if (mode == 2) return (p & 0x0F0F0F0Fu) + (rotl32(p, (a.x17 >> 8) & 31) & 0x0F0F0F0Fu);
  return mode ? (p & 0x77777777u) * 0x11u : p;
}

__device__ __forceinline__ float pm_err(uint32_t s, int ph, const VArgs& a, const float* x) {
  const uint32_t r = pm_word(s, ph, a);
  float e = 0.f;
#pragma unroll
  for (int v = 0; v < 4; v++) {
    const float d = x[v] - ((float)((r >> (8 * v)) & 255u) - a.centre) * a.unit;
    e = fmaf(d, d, e);
  }
  return e;
}

__device__ __forceinline__ uint32_t fkey(float f) {  // order-preserving for non-negative floats (costs are >= 0)
  return __float_as_uint(f);
}

template <bool PASS1_ANC = false>
__device__ __forceinline__ void pm_fwd_impl(const float* __restrict__ X, const int* __restrict__ cstart,
                                            const int* __restrict__ cend, int B, int n, int L, int kS, int K,
                                            int bufn, int par0, VArgs a, float tau0, uint32_t* __restrict__ gl,
                                            uint16_t* __restrict__ gp, int* __restrict__ status,
                                            float* __restrict__ gc,
                                            int h_pass1 = 0, int anc_in_smem = 0,
                                            uint32_t* __restrict__ anc_global = nullptr,
                                            uint32_t* __restrict__ overlap_out = nullptr) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, wid = tid >> 5, nw = nt >> 5;
  const int LG = L - kS, LB = LG - kS, NBK = 1 << LB, R = 1 << kS;
  const uint32_t maskL = L >= 32 ? 0xFFFFFFFFu : ((1u << L) - 1u), maskG = (1u << LG) - 1u;
  extern __shared__ unsigned char smem_raw[];
  unsigned long long* buf = reinterpret_cast<unsigned long long*>(smem_raw);       // [bufn]
  float* xs = reinterpret_cast<float*>(buf + bufn);                                // [n * 4]
  uint32_t* kept = reinterpret_cast<uint32_t*>(xs + n * 4);                          // [K]
  float* Mk = reinterpret_cast<float*>(kept + K);                                    // [K]
  int* blist = reinterpret_cast<int*>(Mk + K);                                       // [K] beam indices by bucket
  uint32_t* slot_bk = reinterpret_cast<uint32_t*>(blist + K);                        // [K] non-empty buckets (sorted)
  int* slot_start = reinterpret_cast<int*>(slot_bk + K);                             // [K + 1] their blist ranges
  int* hist = slot_start + K + 1;                                                    // [NBIN]
  int* sc = hist + NBIN;                                                             // scalars
  float* sf = reinterpret_cast<float*>(sc + 16);
  uint32_t* anc = PASS1_ANC
      ? (anc_in_smem ? reinterpret_cast<uint32_t*>(sf + 4) : (anc_global + (size_t)b * (size_t)K))
      : nullptr;
  // sc: 0 cnt (below T), 1 nvalid, 2 nnb, 3 Kcur; sf: 0 Mmin, 1 T
  for (int i = tid; i < n * 4; i += nt) xs[i] = X[(size_t)b * n * 4 + i];
  const int st = cstart ? cstart[b] : -1, en = PASS1_ANC ? -1 : (cend ? cend[b] : -1);
  if (tid == 0) {
    sc[3] = 0;
    sc[5] = -1;   // ConvBuild: first step whose candidate buffer was truncated (kernel-review 7), -1 = none
    sf[1] = tau0;
    if (st >= 0) { kept[0] = (uint32_t)st & maskG; Mk[0] = 0.f; sc[3] = 1; }
  }
  __syncthreads();
  const bool free0 = st < 0;
  for (int t = 0; t < n; t++) {
    const int odd = (t + par0) & 3;   // FastFour: the step's phase (mode 5 uses all four; the others its parity)
    const float* x = xs + t * 4;
    const bool f0 = free0 && t == 0;
    const int Kcur = sc[3];
    // ---- bucket the beam by g mod 2^LB: sort (bucket, beam index) keys in the (free) candidate buffer, then the
    // non-empty buckets become slots [slot_start[i], slot_start[i + 1]) of blist (ascending beam index within a
    // bucket, so the min's tie order is deterministic). Works for any number of buckets (2^LB up to 2^16 at kS 8).
    if (!f0) {
      int P2 = 1;
      while (P2 < Kcur) P2 <<= 1;
      for (int j = tid; j < P2; j += nt)
        buf[j] = j < Kcur ? (((unsigned long long)(kept[j] & (uint32_t)(NBK - 1)) << 32) | (unsigned long long)j) : ~0ull;
      __syncthreads();
      for (int k2 = 2; k2 <= P2; k2 <<= 1) {
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
          for (int i = tid; i < P2; i += nt) {
            const int ix = i ^ j2;
            if (ix > i) {
              const unsigned long long A = buf[i], Bv = buf[ix];
              if ((A > Bv) == ((i & k2) == 0)) { buf[i] = Bv; buf[ix] = A; }
            }
          }
          __syncthreads();
        }
      }
      for (int i = tid; i < Kcur; i += nt) blist[i] = (int)(buf[i] & 0xFFFFFFFFull);
      if (tid == 0) {
        int nn = 0;
        for (int i = 0; i < Kcur; i++) {
          const uint32_t bk = (uint32_t)(buf[i] >> 32);
          if (i == 0 || bk != slot_bk[nn - 1]) { slot_bk[nn] = bk; slot_start[nn] = i; nn++; }
        }
        slot_start[nn] = Kcur;
        sc[2] = nn;
        float mn = QINF;
        for (int j = 0; j < Kcur; j++) mn = fminf(mn, Mk[j]);
        sf[0] = mn;
      }
    } else if (tid == 0) {
      sc[2] = 0;
      sf[0] = 0.f;
    }
    __syncthreads();
    const int nnb = sc[2];
    const float Mmin = sf[0];
    const long long nitems = f0 ? (1ll << LG) : (long long)nnb * R;
    // end constraint: u_{n-1} == en; at step n-1-d (d >= 1, while LG - d kS > 0) the low LG - d kS bits of u must equal
    // en >> (d kS), so the end group stays reachable through the remaining d symbols
    const bool cend_t = en >= 0 && t == n - 1;
    const int cdd = n - 1 - t, cbits = (en >= 0 && cdd >= 1) ? LG - cdd * kS : 0;
    const uint32_t cmask = cbits > 0 ? (cbits >= 32 ? 0xFFFFFFFFu : (1u << cbits) - 1u) : 0u;
    const uint32_t cval = cbits > 0 ? ((uint32_t)en >> (cdd * kS)) & cmask : 0u;
    // candidate `it` of this step: its group u and cost (the min over the bucket's kept groups, first strict < in
    // ascending blist order), and whether it is valid (finite, inside the end constraint)
    auto cand = [&](long long it, uint32_t& u, float& best) -> bool {
      best = QINF;
      if (f0) {
        u = (uint32_t)it;
        best = pm_err(u, odd, a, x);   // value of an even step depends on u only (host-checked)
      } else {
        const int sl = (int)(it >> kS);
        const uint32_t bk = slot_bk[sl];
        const uint32_t c = (uint32_t)(it & (R - 1));
        u = (bk << kS) | c;
        const int s0 = slot_start[sl], s1 = slot_start[sl + 1];
        for (int q = s0; q < s1; q++) {
          const int j = blist[q];
          const uint32_t s = ((kept[j] << kS) | c) & maskL;
          const float cst = Mk[j] + pm_err(s, odd, a, x);
          if (cst < best) best = cst;
        }
      }
      bool have = best < QINF;
      if (cend_t && u != (uint32_t)en) have = false;
      if (cbits > 0 && (u & cmask) != cval) have = false;
      return have;
    };
    // ---- selection passes
    for (int pass = 0; pass < 24; pass++) {
      if (tid == 0) { sc[0] = 0; sc[1] = 0; }
      for (int i = tid; i < NBIN; i += nt) hist[i] = 0;
      __syncthreads();
      const float T = nitems <= bufn ? QINF : sf[1];   // every candidate fits the buffer (L24: 4096): one pass
      for (long long it = tid; it < nitems + ((nt - nitems % nt) % nt); it += nt) {   // whole warps for ballots
        uint32_t u = 0;
        float best = QINF;
        const bool have = it < nitems && cand(it, u, best);
        const warp_mask_t m = __activemask();
        const unsigned vb = (unsigned)__ballot_sync(m, have);
        if (lane == __ffs((unsigned)m) - 1 && vb) atomicAdd(&sc[1], __popc(vb));
        const bool below = have && best - Mmin < T;
        const unsigned bb = (unsigned)__ballot_sync(m, below);
        int base = 0;
        if (lane == __ffs((unsigned)m) - 1 && bb) base = atomicAdd(&sc[0], __popc(bb));
        base = __shfl_sync(m, base, __ffs((unsigned)m) - 1);
        if (below) {
          const int idx = base + __popc(bb & ((1u << lane) - 1u));
          int bin = (int)((best - Mmin) / T * NBIN);
          bin = bin < 0 ? 0 : bin >= NBIN ? NBIN - 1 : bin;
          atomicAdd(&hist[bin], 1);
          if (idx < bufn)
            buf[idx] = ((unsigned long long)fkey(best) << 32) | (unsigned long long)u;
        }
      }
      __syncthreads();
      const int cnt = sc[0], nval = sc[1];
      const int need = K < nval ? K : nval;
      if (cnt >= need && cnt <= bufn) break;
      if (tid == 0) {
        if (cnt < need) {
          sf[1] = T * 4.f;
        } else {   // too many: the histogram bin whose cumulative count reaches K (at least 1.5 K when possible)
          const int want = K + K / 2 < bufn ? K + K / 2 : K;
          int acc = 0, e = NBIN - 1;
          for (int i = 0; i < NBIN; i++) { acc += hist[i]; if (acc >= want) { e = i; break; } }
          sf[1] = T * (float)(e + 1) / NBIN;
        }
      }
      __syncthreads();
    }
    // (a.tsel): more valid candidates below the threshold than the buffer holds after the 24 passes means
    // ties at the threshold (no T separates them; seen with famA24's exact centre 22.5 on all-zero tiles at keep 4096).
    // The K smallest (cost bits, u) keys are still well defined (keys are unique): the need-th smallest key by an
    // exact radix select (8 counting passes of one byte each over the re-evaluated candidates, high byte first), then
    // one pass storing every valid key <= it, i.e. exactly need keys, sorted below as usual. Only this branch is new:
    // every step that did not overflow is untouched.
    if (a.tsel && sc[0] > bufn) {
      const int need = K < sc[1] ? K : sc[1];
      unsigned long long pre = 0ull;   // the bytes of the need-th smallest key found so far
      int rank = need;                 // its rank (1-based) among the keys with that prefix
      for (int sh = 56; sh >= 0; sh -= 8) {
        for (int i = tid; i < NBIN; i += nt) hist[i] = 0;
        __syncthreads();
        const unsigned long long hm = sh == 56 ? 0ull : ~0ull << (sh + 8);
        for (long long it = tid; it < nitems; it += nt) {
          uint32_t u;
          float best;
          if (cand(it, u, best)) {
            const unsigned long long k = ((unsigned long long)fkey(best) << 32) | (unsigned long long)u;
            if ((k & hm) == pre) atomicAdd(&hist[(int)((k >> sh) & 255ull)], 1);
          }
        }
        __syncthreads();
        int acc = 0, d = NBIN - 1;   // every thread scans the same counts
        for (int i = 0; i < NBIN; i++) {
          if (acc + hist[i] >= rank) { d = i; break; }
          acc += hist[i];
        }
        rank -= acc;
        pre |= (unsigned long long)d << sh;
        __syncthreads();
      }
      if (tid == 0) sc[0] = 0;
      __syncthreads();
      for (long long it = tid; it < nitems; it += nt) {
        uint32_t u;
        float best;
        if (cand(it, u, best)) {
          const unsigned long long k = ((unsigned long long)fkey(best) << 32) | (unsigned long long)u;
          if (k <= pre) {
            const int idx = atomicAdd(&sc[0], 1);
            if (idx < bufn) buf[idx] = k;
          }
        }
      }
      __syncthreads();
      if (tid == 0) atomicAdd(&g_tsel, 1ull);
    }
    // ---- sort the buffer (bitonic, padded to a power of two) and take the first K
    const int cnt = sc[0] < bufn ? sc[0] : bufn;
    // ConvBuild (kernel-review 7): more candidates below the threshold than the buffer holds after 24 passes = the beam
    // would continue with an arbitrary subset; recorded and returned as status -100000 - t (a hard error upstream)
    if (tid == 0 && sc[0] > bufn && sc[5] < 0) sc[5] = t;
    if constexpr (PASS1_ANC) {
      if (t == n - 1) {
        if (cnt == 0) {
          if (tid == 0) status[b] = -1 - t;
          return;
        }
        unsigned long long best = ~0ull;
        for (int i = tid; i < cnt; i += nt) best = min(best, buf[i]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(WARP_MASK, best, off));
        if (lane == 0) {
          hist[wid] = (int)(uint32_t)(best & 0xFFFFFFFFull);
          hist[32 + wid] = (int)(uint32_t)(best >> 32);
        }
        __syncthreads();
        if (wid == 0) {
          unsigned long long wb = (lane < nw)
              ? (((unsigned long long)(uint32_t)hist[32 + lane] << 32) | (unsigned long long)(uint32_t)hist[lane])
              : ~0ull;
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) wb = min(wb, __shfl_xor_sync(WARP_MASK, wb, off));
          if (lane == 0) {
            const uint32_t u = (uint32_t)(wb & 0xFFFFFFFFull);
            int par = 0;
            if (!f0) {
              const uint32_t bk = u >> kS;
              const uint32_t c = u & (uint32_t)(R - 1);
              int lo = 0, hi = nnb - 1;
              while (lo < hi) { const int mid = (lo + hi) >> 1; if (slot_bk[mid] < bk) lo = mid + 1; else hi = mid; }
              const int s0 = slot_start[lo], s1 = slot_start[lo + 1];
              float best_c = QINF;
              for (int q = s0; q < s1; q++) {
                const int jj = blist[q];
                const float cst = Mk[jj] + pm_err(((kept[jj] << kS) | c) & maskL, odd, a, x);
                if (cst < best_c) { best_c = cst; par = jj; }
              }
            }
            overlap_out[b] = anc[par];
            status[b] = sc[5] >= 0 ? -100000 - sc[5] : 0;
          }
        }
        return;
      }
    }
    int P2 = 1;
    while (P2 < cnt) P2 <<= 1;
    for (int i = cnt + tid; i < P2; i += nt) buf[i] = ~0ull;
    __syncthreads();
    for (int k2 = 2; k2 <= P2; k2 <<= 1) {
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
        for (int i = tid; i < P2; i += nt) {
          const int ix = i ^ j2;
          if (ix > i) {
            const unsigned long long A = buf[i], Bv = buf[ix];
            const bool up = (i & k2) == 0;
            if ((A > Bv) == up) { buf[i] = Bv; buf[ix] = A; }
          }
        }
        __syncthreads();
      }
    }
    const int Kn = cnt < K ? cnt : K;
    if constexpr (PASS1_ANC) {
      if (t < h_pass1) {
        for (int j = tid; j < Kn; j += nt) {
          const uint32_t u = (uint32_t)(buf[j] & 0xFFFFFFFFull) & maskG;
          kept[j] = u;
          Mk[j] = __uint_as_float((uint32_t)(buf[j] >> 32));
          if (t == h_pass1 - 1) anc[j] = u;
        }
        __syncthreads();
      } else {
        uint32_t my_anc[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
          const int j = r * 1024 + tid;
          if (j < Kn) {
            const uint32_t u = (uint32_t)(buf[j] & 0xFFFFFFFFull);
            int par = 0;
            if (!f0) {
              const uint32_t bk = u >> kS;
              const uint32_t c = u & (uint32_t)(R - 1);
              int lo = 0, hi = nnb - 1;
              while (lo < hi) { const int mid = (lo + hi) >> 1; if (slot_bk[mid] < bk) lo = mid + 1; else hi = mid; }
              const int s0 = slot_start[lo], s1 = slot_start[lo + 1];
              float best_c = QINF;
              for (int q = s0; q < s1; q++) {
                const int jj = blist[q];
                const float cst = Mk[jj] + pm_err(((kept[jj] << kS) | c) & maskL, odd, a, x);
                if (cst < best_c) { best_c = cst; par = jj; }
              }
            }
            my_anc[r] = anc[par];
          }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; r++) {
          const int j = r * 1024 + tid;
          if (j < Kn) {
            kept[j] = (uint32_t)(buf[j] & 0xFFFFFFFFull) & maskG;
            Mk[j] = __uint_as_float((uint32_t)(buf[j] >> 32));
            anc[j] = my_anc[r];
          }
        }
        __syncthreads();
      }
    } else {
      // parents: recomputed for the K winners from the previous beam (the same arithmetic and tie order as the pass, so
      // the same minimum), which keeps the sort key at (cost, u) and lifts any limit from packing the parent index
      for (int j = tid; j < K; j += nt) {
        const size_t o = ((size_t)b * n + t) * K + j;
        if (j < Kn) {
          const uint32_t u = (uint32_t)(buf[j] & 0xFFFFFFFFull);
          int par = 0;
          if (!f0) {
            const uint32_t bk = u >> kS;
            const uint32_t c = u & (uint32_t)(R - 1);
            int lo = 0, hi = nnb - 1;   // the bucket's slot (slot_bk ascending)
            while (lo < hi) { const int mid = (lo + hi) >> 1; if (slot_bk[mid] < bk) lo = mid + 1; else hi = mid; }
            const int s0 = slot_start[lo], s1 = slot_start[lo + 1];
            float best = QINF;
            for (int q = s0; q < s1; q++) {
              const int jj = blist[q];
              const float cst = Mk[jj] + pm_err(((kept[jj] << kS) | c) & maskL, odd, a, x);
              if (cst < best) { best = cst; par = jj; }
            }
          }
          gl[o] = u;
          gp[o] = (uint16_t)par;
        } else {
          gl[o] = 0xFFFFFFFFu;
          gp[o] = 0;
        }
      }
      __syncthreads();
      for (int j = tid; j < Kn; j += nt) {
        kept[j] = (uint32_t)(buf[j] & 0xFFFFFFFFull) & maskG;
        Mk[j] = __uint_as_float((uint32_t)(buf[j] >> 32));
      }
      __syncthreads();
    }
    if (tid == 0) {
      sc[3] = Kn;
      // next step's threshold guess: this step's spread (K-th minus best) with 25 % slack
      const float spread = Kn > 0 ? Mk[Kn - 1] - Mk[0] : 1.f;
      sf[1] = fmaxf(spread * 1.25f, 1e-6f);
      if (Kn == 0) status[b] = -1 - t;
    }
    __syncthreads();
    if (sc[3] == 0) return;
  }
  if constexpr (!PASS1_ANC) {
    // final kept path costs (cost-ascending, = gl[b, n - 1, :] order; +inf past the kept count): the widened closure
    for (int j = tid; j < K; j += nt) gc[(long long)b * K + j] = j < sc[3] ? Mk[j] : __int_as_float(0x7f800000);
    if (tid == 0) status[b] = sc[5] >= 0 ? -100000 - sc[5] : 0;
  }
}

__global__ void __launch_bounds__(1024) pm_fwd(const float* __restrict__ X, const int* __restrict__ cstart,
                                               const int* __restrict__ cend, int B, int n, int L, int kS, int K,
                                               int bufn, int par0, VArgs a, float tau0, uint32_t* __restrict__ gl,
                                               uint16_t* __restrict__ gp, int* __restrict__ status,
                                               float* __restrict__ gc) {
  pm_fwd_impl<false>(X, cstart, cend, B, n, L, kS, K, bufn, par0, a, tau0, gl, gp, status, gc);
}

__global__ void __launch_bounds__(1024) pm_fwd_p1(const float* __restrict__ X, const int* __restrict__ cstart,
                                                  int B, int n, int h_pass1, int L, int kS, int K,
                                                  int bufn, int anc_in_smem, int par0, VArgs a, float tau0,
                                                  uint32_t* __restrict__ anc_global,
                                                  uint32_t* __restrict__ overlap_out, int* __restrict__ status) {
  pm_fwd_impl<true>(X, cstart, nullptr, B, n, L, kS, K, bufn, par0, a, tau0,
                    nullptr, nullptr, status, nullptr, h_pass1, anc_in_smem, anc_global, overlap_out);
}

// raw bytes q [B, n, 4] (uint8 values as int16) of states [B, n] (int64, low 32 bits) with phase (t + par0) & 3
__global__ void pm_dec(const int64_t* __restrict__ S, int B, int n, int par0, VArgs a, int16_t* __restrict__ Q) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)B * n) return;
  const int t = (int)(i % n);
  const uint32_t r = pm_word((uint32_t)S[i], (t + par0) & 3, a);
#pragma unroll
  for (int v = 0; v < 4; v++) Q[i * 4 + v] = (int16_t)((r >> (8 * v)) & 255u);
}

// ---------------------------------------------------------------------------------------------------------------------
// the widened closure on the card. Same result as pmvit.PMCode.forward_widen's torch steps T .. n-1
// (T = n - 1 - J, J = 2) for the shapes where (host-checked) step T has no constraint (LG - 2 kS <= 0), step T + 1
// fixes c1 = min(kS, LB) > 0 low symbol bits, step T + 2 fixes all kS (c2 = kS), and step T + 1's top-k keeps every
// reachable group (K << kS >= 2^(LB + kS - c1)). torch's rule, step by step:
//   T:     candidates = kept (gl[T - 1], gc; ascending cost, then group) x all symbols; per group h the minimum cost
//          D, parent = the first kept index reaching it; keep the count0 = min(K << min(kS, LB), 2^LG) smallest (D, h)
//          (torch.topk, smallest, sorted: ties by ascending index, checked on the card: tests/speed_rules.py)
//   T + 1: kept x the ns1 = 2^(kS - c1) symbols with the fixed low bits; per group the minimum, parent = the first
//          kept position = the smallest (D_T, h_T); keep all (count1 >= the reachable groups)
//   T + 2: kept x the one fixed symbol, all land in the end group g: argmin, ties to the smallest (D_{T+1}, h_{T+1})
// Arithmetic as torch's eager ops (no contraction): v = (q - centre) * unit, d = x - v, e = sum of d * d over the four
// values in torch's reduction order (tsum4), cost = M + e. Groups of step T are indexed by (slot of the kept bucket,
// symbol); D_T / parents in a per-block global scratch (grid-stride over the rings). Output: the full states (the
// first T by backtracking gl / gp) and status (0, or -2 = no finite path ends in the start group).
__device__ __forceinline__ float tsum4(float a, float b, float c, float d) {
  // torch 2.15 CUDA sum over a contiguous last dim of 4: (a + c) + (b + d), measured on the card in every closure
  // shape (tests/speed_check.py rules: 0 mismatches of 2.9e7 values; ((a+b)+c)+d and (a+b)+(c+d) differ)
  return __fadd_rn(__fadd_rn(a, c), __fadd_rn(b, d));
}
// vt[q] = torch's value of byte q, (q - centre) * unit (the same two roundings, computed once per launch)
__device__ __forceinline__ float tcost(float M, uint32_t s, int ph, const VArgs& a, const float* x, const float* vt) {
  const uint32_t r = pm_word(s, ph, a);
  float e[4];
#pragma unroll
  for (int v = 0; v < 4; v++) {
    const float d = __fsub_rn(x[v], vt[(r >> (8 * v)) & 255u]);
    e[v] = __fmul_rn(d, d);
  }
  return __fadd_rn(M, tsum4(e[0], e[1], e[2], e[3]));
}

constexpr int NTC = 512;

// k-th smallest (1-based) 32-bit key among the n items with pred(i): returns v with #(key < v) < k <= #(key <= v);
// *nless = #(key < v), *neq = #(key == v). Every thread calls; ends synced.
template <class KeyF, class PredF>
__device__ uint32_t block_select(int n, int k, KeyF key, PredF pred, int* hist, int* shr, int* nless, int* neq) {
  const int tid = threadIdx.x, lane = tid & 31;
  uint32_t prefix = 0, pmask = 0;
  int kk = k, nl = 0, ne = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += NTC) hist[i] = 0;
    __syncthreads();
    for (int i0 = 0; i0 < n; i0 += NTC) {
      const int i = i0 + tid;
      bool ok = false;
      uint32_t d = 0;
      if (i < n && pred(i)) {
        const uint32_t u = key(i);
        ok = (u & pmask) == prefix;
        d = (u >> shift) & 255u;
      }
      const warp_mask_t act = __ballot_sync(WARP_MASK, ok);
      if (ok) {
        const unsigned same = (unsigned)__match_any_sync(act, d);
        if (lane == __ffs(same) - 1) atomicAdd(&hist[d], __popc(same));
      }
    }
    __syncthreads();
    if (tid == 0) {
      int acc = 0, dsel = 255;
      for (int d = 0; d < 256; d++) {
        if (acc + hist[d] >= kk) { dsel = d; break; }
        acc += hist[d];
      }
      shr[0] = dsel;
      shr[1] = acc;
      shr[2] = hist[dsel];
    }
    __syncthreads();
    const int dsel = shr[0];
    kk -= shr[1];
    nl += shr[1];
    ne = shr[2];
    prefix |= (uint32_t)dsel << shift;
    pmask |= 255u << shift;
    __syncthreads();
  }
  *nless = nl;
  *neq = ne;
  return prefix;
}

struct CloseArgs {
  int n, T, K, kS, L, LG, LB, c1, count0, par0, NSL;
  uint32_t maskL, maskG;
};

__global__ void __launch_bounds__(NTC) pm_close(const float* __restrict__ X, const int* __restrict__ gstart,
                                               const uint32_t* __restrict__ gl, const uint16_t* __restrict__ gp,
                                               const float* __restrict__ gc, int B, CloseArgs c, VArgs a,
                                               uint32_t* __restrict__ Dsc, uint16_t* __restrict__ Psc,
                                               int* __restrict__ Lsc, int64_t* __restrict__ states,
                                               int* __restrict__ status) {
  const int tid = threadIdx.x;
  const int K = c.K, kS = c.kS, R = 1 << kS, NBK = 1 << c.LB, T = c.T, n = c.n;
  const int ns1 = 1 << (kS - c.c1), NI = 1 << (c.LB + kS - c.c1);
  const uint32_t mlow = (uint32_t)NBK - 1u;
  extern __shared__ __align__(16) unsigned char smc[];
  unsigned long long* key62 = reinterpret_cast<unsigned long long*>(smc);      // [NI] + 1 (the final argmin key)
  unsigned long long* fin = key62 + NI;
  uint32_t* D62 = reinterpret_cast<uint32_t*>(key62 + NI + 1);                  // [NI]
  uint32_t* kg = D62 + NI;                                                      // [K]
  float* kM = reinterpret_cast<float*>(kg + K);                                 // [K]
  int* mem = reinterpret_cast<int*>(kM + K);                                    // [K] kept indices by slot
  int* sst = mem + K;                                                           // [NSL + 1]
  uint32_t* sbk = reinterpret_cast<uint32_t*>(sst + c.NSL + 1);                 // [NSL] slot -> bucket
  int* bsl = reinterpret_cast<int*>(sbk + c.NSL);                               // [NBK] bucket -> slot / count
  int* hist = bsl + NBK;                                                        // [256]
  int* shr = hist + 256;                                                        // [16]
  float* xs = reinterpret_cast<float*>(shr + 16);                               // [12]
  float* vt = xs + 12;                                                          // [256] torch's value per byte
  int* lcnt = reinterpret_cast<int*>(vt + 256);                                 // [NBK + 1] list cursors (L8)
  int* lst = lcnt + NBK + 1;                                                    // [NBK + 1] list starts
  int* hb = lst + NBK + 1;                                                      // [1024] L9 histogram
  for (int q = tid; q < 256; q += NTC) vt[q] = __fmul_rn(__fsub_rn((float)q, a.centre), a.unit);
  uint32_t* D61 = Dsc + (size_t)blockIdx.x * c.NSL * R;
  uint16_t* P61 = Psc + (size_t)blockIdx.x * c.NSL * R;
  int* L61 = Lsc + (size_t)blockIdx.x * c.count0;   // kept entries of step T by list (L8)
  for (int b = blockIdx.x; b < B; b += gridDim.x) {
    const uint32_t ge = (uint32_t)gstart[b] & c.maskG;
    // ---- the kernel's kept groups of step T - 1 (finite costs are a prefix: gc ascending, +inf past the count)
    for (int j = tid; j < K; j += NTC) {
      kg[j] = gl[((size_t)b * T + (T - 1)) * K + j];
      kM[j] = gc[(size_t)b * K + j];
    }
    if (tid < 12) xs[tid] = X[((size_t)b * n + T) * 4 + tid];
    for (int i = tid; i < NBK; i += NTC) bsl[i] = 0;
    __syncthreads();
    if (tid == 0) {
      int Kc = 0;
      while (Kc < K && kM[Kc] < QINF) Kc++;
      shr[3] = Kc;
      for (int j = 0; j < Kc; j++) bsl[kg[j] & mlow]++;
      int ns = 0, o = 0;
      for (int q = 0; q < NBK; q++) {
        const int cq = bsl[q];
        if (cq) { sbk[ns] = (uint32_t)q; sst[ns] = o; bsl[q] = ns; o += cq; ns++; }
        else bsl[q] = -1;
      }
      sst[ns] = o;
      shr[4] = ns;
    }
    __syncthreads();
    const int Kc = shr[3], nsl = shr[4];
    // place members: rank of j among the earlier kept indices of its bucket (parallel, K <= 2048)
    for (int j = tid; j < Kc; j += NTC) {
      const uint32_t bk = kg[j] & mlow;
      int rk = 0;
      for (int i = 0; i < j; i++) rk += (kg[i] & mlow) == bk;
      mem[sst[bsl[bk]] + rk] = j;
    }
    __syncthreads();
    // ---- step T: every slot x symbol
    const int NE = nsl * R;
    const int phT = (T + c.par0) & 3;
    if (tid == 0) { shr[6] = 0x7F800000; shr[7] = 0; }
    __syncthreads();
    uint32_t dmin = 0x7F800000u, dmax = 0u;
    for (int e = tid; e < NE; e += NTC) {
      const int sl = e >> kS;
      const uint32_t sym = (uint32_t)(e & (R - 1));
      float best = QINF;
      int bp = 0;
      for (int q = sst[sl]; q < sst[sl + 1]; q++) {
        const int j = mem[q];
        const float cst = tcost(kM[j], ((kg[j] << kS) | sym) & c.maskL, phT, a, xs, vt);
        if (cst < best) { best = cst; bp = j; }
      }
      D61[e] = __float_as_uint(best);
      P61[e] = (uint16_t)bp;
      dmin = min(dmin, __float_as_uint(best));
      dmax = max(dmax, __float_as_uint(best));
    }
    dmin = __reduce_min_sync(WARP_MASK, dmin);
    dmax = __reduce_max_sync(WARP_MASK, dmax);
    if ((tid & 31) == 0) { atomicMin((unsigned*)&shr[6], dmin); atomicMax((unsigned*)&shr[7], dmax); }
    __syncthreads();
    // ---- keep the count0 smallest (D, h) of step T. opt L9: a histogram of 1024 linear bins over [Dmin,
    // Dmax] (monotone in D) gives the edge bin; the edge bin's keys are ranked exactly (D, then h); if the edge bin
    // holds more than 2048 keys (heavy ties), the bitwise radix select below decides instead. Same members either way.
    uint32_t vth = 0xFFFFFFFFu, hth = 0xFFFFFFFFu;
    if (NE > c.count0) {
      const float Dlo = __uint_as_float((uint32_t)shr[6]), Dhi = __uint_as_float((uint32_t)shr[7]);
      const float scl = Dhi > Dlo ? __fdiv_rn(1023.f, __fsub_rn(Dhi, Dlo)) : 0.f;
      for (int i = tid; i < 1024; i += NTC) hb[i] = 0;
      __syncthreads();
      for (int e = tid; e < NE; e += NTC) {
        const int bin = min(1023, (int)__fmul_rn(__fsub_rn(__uint_as_float(D61[e]), Dlo), scl));
        atomicAdd(&hb[bin], 1);
      }
      __syncthreads();
      if (tid == 0) {
        int acc = 0, eb = 1023;
        for (int i = 0; i < 1024; i++) { if (acc + hb[i] >= c.count0) { eb = i; break; } acc += hb[i]; }
        shr[0] = eb; shr[1] = acc; shr[2] = hb[eb];
      }
      __syncthreads();
      const int eb = shr[0], nlb = shr[1], neb = shr[2], needb = c.count0 - nlb;
      if (neb <= 2048 && 2 * neb <= c.count0) {
        // the edge bin's keys (D << 32 | h) into the list scratch, then the needb-th smallest by rank
        unsigned long long* ek = reinterpret_cast<unsigned long long*>(L61);   // count0 ints >= 2 * 2048
        if (tid == 0) shr[3] = 0;
        __syncthreads();
        for (int e = tid; e < NE; e += NTC) {
          const uint32_t D = D61[e];
          if (min(1023, (int)__fmul_rn(__fsub_rn(__uint_as_float(D), Dlo), scl)) == eb)
            ek[atomicAdd(&shr[3], 1)] = ((unsigned long long)D << 32) | ((sbk[e >> kS] << kS) | (uint32_t)(e & (R - 1)));
        }
        __syncthreads();
        for (int i = tid; i < neb; i += NTC) {
          const unsigned long long k = ek[i];
          int rk = 0;
          for (int q = 0; q < neb; q++) rk += ek[q] < k;
          if (rk == needb - 1) { shr[4] = (int)(uint32_t)(k >> 32); shr[5] = (int)(uint32_t)k; }
        }
        __syncthreads();
        vth = (uint32_t)shr[4];
        hth = (uint32_t)shr[5];
        // members: D < vth, or D == vth and h <= hth (the keys are unique: exactly count0 members)
      } else {
        int nl = 0, ne = 0;
        vth = block_select(NE, c.count0, [&](int i) { return D61[i]; }, [&](int) { return true; }, hist, shr + 8,
                           &nl, &ne);
        const int need = c.count0 - nl;
        if (need < ne) {
          int nl2 = 0, ne2 = 0;
          hth = block_select(NE, need, [&](int i) { return (sbk[i >> kS] << kS) | (uint32_t)(i & (R - 1)); },
                             [&](int i) { return D61[i] == vth; }, hist, shr + 8, &nl2, &ne2);
        }
      }
      __syncthreads();
    }
    // ---- step T + 1 (one pass, no atomics): the kept entries listed by the low LB bits of their group
    // (= the fixed part of their step T + 1 target), then each target scans its list: minimum cost, ties to the
    // smallest (D_T, h_T) = the first kept position (torch's flat-index rule)
    const uint32_t f1 = (ge >> kS) & ((1u << c.c1) - 1u);
    const int phT1 = (T + 1 + c.par0) & 3;
    for (int i = tid; i <= NBK; i += NTC) lcnt[i] = 0;
    __syncthreads();
    for (int e = tid; e < NE; e += NTC) {
      const uint32_t D = D61[e];
      const uint32_t h61 = (sbk[e >> kS] << kS) | (uint32_t)(e & (R - 1));
      if (D < vth || (D == vth && h61 <= hth)) atomicAdd(&lcnt[h61 & mlow], 1);
    }
    __syncthreads();
    if (tid == 0) {
      int o = 0;
      for (int q = 0; q < NBK; q++) { const int cq = lcnt[q]; lst[q] = o; lcnt[q] = o; o += cq; }
      lst[NBK] = o;
    }
    __syncthreads();
    for (int e = tid; e < NE; e += NTC) {
      const uint32_t D = D61[e];
      const uint32_t h61 = (sbk[e >> kS] << kS) | (uint32_t)(e & (R - 1));
      if (D < vth || (D == vth && h61 <= hth)) L61[atomicAdd(&lcnt[h61 & mlow], 1)] = e;
    }
    __syncthreads();
    for (int idx = tid; idx < NI; idx += NTC) {
      const uint32_t key = (uint32_t)idx >> (kS - c.c1), hi = (uint32_t)idx & (uint32_t)(ns1 - 1);
      const uint32_t sym = (hi << c.c1) | f1;
      uint32_t bc = 0x7F800000u;
      unsigned long long bk = ~0ull;
      for (int q = lst[key]; q < lst[key + 1]; q++) {
        const int e = L61[q];
        const uint32_t D = D61[e];
        const uint32_t h61 = (sbk[e >> kS] << kS) | (uint32_t)(e & (R - 1));
        const uint32_t cb = __float_as_uint(tcost(__uint_as_float(D), ((h61 << kS) | sym) & c.maskL, phT1, a, xs + 4, vt));
        const unsigned long long kk = ((unsigned long long)D << 32) | h61;
        if (cb < bc || (cb == bc && kk < bk)) { bc = cb; bk = kk; }
      }
      D62[idx] = bc;
      key62[idx] = bk;
    }
    __syncthreads();
    // ---- step T + 2: the one symbol into the start group; argmin by (cost, D_{T+1}, h_{T+1})
    if (tid == 0) { shr[0] = 0x7F800000; *fin = ~0ull; }
    __syncthreads();
    const int phT2 = (T + 2 + c.par0) & 3;
    for (int pass = 0; pass < 2; pass++) {
      for (int idx = tid; idx < NI; idx += NTC) {
        const uint32_t D = D62[idx];
        if (D >= 0x7F800000u) continue;
        const uint32_t h61 = (uint32_t)key62[idx];
        const uint32_t sym = ((uint32_t)(idx & (ns1 - 1)) << c.c1) | f1;
        const uint32_t h62 = ((h61 << kS) | sym) & c.maskG;
        const float cst = tcost(__uint_as_float(D), ((h62 << kS) | (ge & (uint32_t)(R - 1))) & c.maskL, phT2, a,
                                xs + 8, vt);
        if (pass == 0) atomicMin((unsigned*)&shr[0], __float_as_uint(cst));
        else if (__float_as_uint(cst) == (uint32_t)shr[0]) atomicMin(fin, ((unsigned long long)D << 32) | h62);
      }
      __syncthreads();
    }
    if (tid == 0) {
      const unsigned long long w = *fin;
      if ((uint32_t)shr[0] >= 0x7F800000u || w == ~0ull) {
        status[b] = -2;
      } else {
        const uint32_t h62 = (uint32_t)w;
        const int idx = (int)(((h62 >> kS) << (kS - c.c1)) | ((h62 & (uint32_t)(R - 1)) >> c.c1));
        const uint32_t h61 = (uint32_t)key62[idx];
        const int e = bsl[(h61 >> kS) & mlow] * R + (int)(h61 & (uint32_t)(R - 1));
        int j = P61[e];
        int64_t* st = states + (size_t)b * n;
        st[T] = (int64_t)(((kg[j] << kS) | (h61 & (uint32_t)(R - 1))) & c.maskL);
        st[T + 1] = (int64_t)(((h61 << kS) | (h62 & (uint32_t)(R - 1))) & c.maskL);
        st[T + 2] = (int64_t)(((h62 << kS) | (ge & (uint32_t)(R - 1))) & c.maskL);
        // backtrack the kernel part from kept index j of step T - 1
        uint32_t nxt = 0;
        for (int t = T - 1; t >= 0; t--) {
          const size_t o = ((size_t)b * T + t) * K + j;
          const uint32_t u = gl[o];
          if (t < T - 1) st[t + 1] = (int64_t)(((u << kS) | (nxt & (uint32_t)(R - 1))) & c.maskL);
          nxt = u;
          j = gp[o];
        }
        st[0] = (int64_t)(((ge << kS) | (nxt & (uint32_t)(R - 1))) & c.maskL);
        status[b] = 0;
      }
    }
    __syncthreads();
  }
}

// fv: CPU int64 [3 nf] = (src, rot, mask) per field of the field-sum kind, or empty (pm / hyb kind);
// oadd packs the odd-step addend: bits 0..7 = shift (0 = no addend), bits 8..39 = mask (0 = all 32 bits)
// x17 (int64): bits 0..7 mode, 8..15 pad (modes 3 / 4) or nibble rotation (mode 2); mode 4 also bits 16..31 = the
// PRMT selector of y, bits 32..35 = the bytes whose nibbles are summed; mode 7 (Code56 'pdf'): bits 8..15 pad, bits
// 16..28 = pdf_word's parameters
static VArgs vargs(int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd, int64_t XR, int64_t xre,
                   int64_t x17, double centre, double unit, const torch::Tensor& fv) {
  const uint32_t oam = (uint32_t)((oadd >> 8) & 0xFFFFFFFFll);
  VArgs v{(uint32_t)C0, (uint32_t)C1, (uint32_t)em, (int)esh, (int)(oadd & 0xFF), oam ? oam : 0xFFFFFFFFu, (int)XR,
          (int)xre, (int)(x17 & 0xFFFF), (float)centre, (float)unit, 0, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
          (uint32_t)((x17 >> 16) & 0xFFFF), nib_mask((int)((x17 >> 32) & 0xF))};
  if ((x17 & 0xFF) == 4) TORCH_CHECK(v.nm != 0 && XR == 0 && (oadd & 0xFF) == 0, "mode 4: nibble bytes, no rotate / addend");
  if ((x17 & 0xFF) == 7)
    TORCH_CHECK(XR == 0 && (oadd & 0xFF) == 0 && (x17 >> 29) == 0 && ((x17 >> 16) & 3) != 3,
                "mode 7: pdf parameters in bits 16..28 (pre kind 0..2), no rotate / addend");
  if ((x17 & 0xFF) == 5) {   // FastFour mode 5: fv = (K2, K3, C2x, M1, M2, R5), not fields
    TORCH_CHECK(!fv.is_cuda() && fv.dtype() == torch::kInt64 && fv.numel() == 6 && XR == 0 && (oadd & 0xFF) == 0,
                "mode 5: fv = (K2, K3, C2, M1, M2, R)");
    const int64_t* f = fv.data_ptr<int64_t>();
    v.K2 = (uint32_t)f[0]; v.K3 = (uint32_t)f[1]; v.C2x = (uint32_t)f[2]; v.M1 = (uint32_t)f[3]; v.M2 = (uint32_t)f[4];
    v.R5 = (int)(f[5] & 31); v.A5 = (int)((f[5] >> 8) & 1);
    TORCH_CHECK((f[5] & ~(int64_t)0x11F) == 0, "mode 5: fv[5] = R (0..31) | addend-r1 flag << 8");
  } else if (fv.numel()) {
    TORCH_CHECK(!fv.is_cuda() && fv.dtype() == torch::kInt64 && fv.numel() % 3 == 0 && fv.numel() <= 9, "fields");
    const int64_t* f = fv.data_ptr<int64_t>();
    v.nf = (int)(fv.numel() / 3);
    for (int i = 0; i < v.nf; i++) { v.fsrc[i] = (int)f[3 * i]; v.frot[i] = (int)f[3 * i + 1]; v.fmask[i] = (uint32_t)f[3 * i + 2]; }
  }
  v.tsel = g_tiesel ? 1 : 0;
  return v;
}

// X [B, n, 4] fp32; start / end int32 [B] (-1 free) or empty. Returns (gl int32 [B, n, K] as uint32 bits, gp int16
// [B, n, K], status int32 [B]: 0 ok, -1 - t = beam empty at step t, gc fp32 [B, K]: last step's kept path costs).
std::vector<torch::Tensor> forward(torch::Tensor X, torch::Tensor cstart, torch::Tensor cend, int64_t L, int64_t kS,
                                   int64_t K, int64_t par0, int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd,
                                   int64_t XR, int64_t xre, int64_t x17, torch::Tensor fv, double centre, double unit,
                                   double tau0) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.is_contiguous() && X.dim() == 3 && X.size(2) == 4);
  TORCH_CHECK(L <= 32 && kS >= 1 && L - 2 * kS >= 0, "need 2 kS <= L <= 32");
  TORCH_CHECK(L - kS <= 24, "group bits L - kS must be <= 24");
  TORCH_CHECK(K >= 1 && K <= 4096, "keep K in [1, 4096]");
  const int B = X.size(0), n = X.size(1);
  int dev = 0, optin = 0;
  {
    cudaError_t e1 = check_cuda_clear(cudaGetDevice(&dev));
    TORCH_CHECK(e1 == cudaSuccess, "pm_viterbi: cudaGetDevice failed: ", cudaGetErrorString(e1));
    cudaError_t e2 = check_cuda_clear(fitq_get_max_smem_per_block(&optin, dev));
    TORCH_CHECK(e2 == cudaSuccess, "pm_viterbi: cudaDeviceGetAttribute(optin) failed: ", cudaGetErrorString(e2));
  }
  if (g_smem_cap > 0 && g_smem_cap < optin) optin = g_smem_cap;
  // Choose the largest power-of-two candidate buffer <= BUFN (8192) and >= next_pow2(K) that fits optin SMEM.
  // On 99 KiB consumer GPUs (sm_86/sm_89/sm_120, optin=101,376 B), K=2048 n=64 cleanly uses bufn=4096 (75,860 B)
  // while sm_80/sm_90 (>= 163 KiB) keep bufn=8192 (108,628 B) — 100% bit-identical outputs on every arch.
  int p2k = 1;
  while (p2k < (int)K) p2k <<= 1;
  const size_t base_sm = sizeof(float) * ((size_t)n * 4 + 2 * (size_t)K) +
                         sizeof(int) * (3 * (size_t)K + 1 + NBIN + 16) + sizeof(float) * 4;
  int bufn = BUFN;
  while (bufn > p2k && sizeof(unsigned long long) * (size_t)bufn + base_sm > (size_t)optin) {
    bufn >>= 1;
  }
  const size_t sm = sizeof(unsigned long long) * (size_t)bufn + base_sm;
  TORCH_CHECK(sm <= (size_t)optin, "pm_viterbi: shared memory request too large: ", sm, " > optin ", optin,
              " (K=", K, ", n=", n, ", bufn=", bufn, ")");
  auto gl = torch::empty({B, n, K}, X.options().dtype(torch::kInt32));
  auto gp = torch::empty({B, n, K}, X.options().dtype(torch::kInt16));
  auto status = torch::zeros({B}, X.options().dtype(torch::kInt32));
  auto gc = torch::empty({B, K}, X.options());
  auto k = pm_fwd;
  {
    cudaError_t attr_err = check_cuda_clear(
        fitq_set_max_dyn_smem((const void*)k, (int)sm));
    TORCH_CHECK(attr_err == cudaSuccess, "shared memory request too large: ", sm,
                " (", cudaGetErrorString(attr_err), ")");
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  if (B > 0) {
    k<<<B, 1024, sm, stream>>>(X.data_ptr<float>(), cstart.numel() ? cstart.data_ptr<int>() : nullptr,
                                cend.numel() ? cend.data_ptr<int>() : nullptr, B, n, (int)L, (int)kS, (int)K, bufn,
                                (int)par0, vargs(C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv), (float)tau0,
                                reinterpret_cast<uint32_t*>(gl.data_ptr<int>()),
                                reinterpret_cast<uint16_t*>(gp.data_ptr<int16_t>()), status.data_ptr<int>(),
                                gc.data_ptr<float>());
  }
  {
    cudaError_t launch_err = cudaGetLastError();
    TORCH_CHECK(launch_err == cudaSuccess, "pm_fwd launch failed: ", cudaGetErrorString(launch_err));
  }
  return {gl, gp, status, gc};
}

std::vector<torch::Tensor> forward_pass1_overlap(torch::Tensor X, torch::Tensor cstart, int64_t h, int64_t L,
                                                 int64_t kS, int64_t K, int64_t par0, int64_t C0, int64_t C1,
                                                 int64_t em, int64_t esh, int64_t oadd, int64_t XR, int64_t xre,
                                                 int64_t x17, torch::Tensor fv, double centre, double unit,
                                                 double tau0) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.is_contiguous() && X.dim() == 3 && X.size(2) == 4);
  TORCH_CHECK(L <= 32 && kS >= 1 && L - 2 * kS >= 0, "need 2 kS <= L <= 32");
  TORCH_CHECK(L - kS <= 24, "group bits L - kS must be <= 24");
  TORCH_CHECK(K >= 1 && K <= 4096, "keep K in [1, 4096]");
  const int B = X.size(0), n = X.size(1);
  TORCH_CHECK(h >= 1 && h < n, "pm_viterbi: h must be in [1, n - 1]");
  int dev = 0, optin = 0;
  {
    cudaError_t e1 = check_cuda_clear(cudaGetDevice(&dev));
    TORCH_CHECK(e1 == cudaSuccess, "pm_viterbi: cudaGetDevice failed: ", cudaGetErrorString(e1));
    cudaError_t e2 = check_cuda_clear(fitq_get_max_smem_per_block(&optin, dev));
    TORCH_CHECK(e2 == cudaSuccess, "pm_viterbi: cudaDeviceGetAttribute(optin) failed: ", cudaGetErrorString(e2));
  }
  if (g_smem_cap > 0 && g_smem_cap < optin) optin = g_smem_cap;
  int p2k = 1;
  while (p2k < (int)K) p2k <<= 1;
  const size_t base_sm = sizeof(float) * ((size_t)n * 4 + 2 * (size_t)K) +
                         sizeof(int) * (3 * (size_t)K + 1 + NBIN + 16) + sizeof(float) * 4;
  int bufn = BUFN;
  while (bufn > p2k && sizeof(unsigned long long) * (size_t)bufn + base_sm > (size_t)optin) {
    bufn >>= 1;
  }
  size_t sm = sizeof(unsigned long long) * (size_t)bufn + base_sm;
  TORCH_CHECK(sm <= (size_t)optin, "pm_viterbi: shared memory request too large: ", sm, " > optin ", optin,
              " (K=", K, ", n=", n, ", bufn=", bufn, ")");
  const bool anc_in_smem = (sm + sizeof(uint32_t) * (size_t)K <= (size_t)optin);
  if (anc_in_smem) sm += sizeof(uint32_t) * (size_t)K;

  auto overlap = torch::empty({B}, X.options().dtype(torch::kInt32));
  auto status = torch::zeros({B}, X.options().dtype(torch::kInt32));
  torch::Tensor anc_tmp;
  uint32_t* anc_p = nullptr;
  if (!anc_in_smem) {
    anc_tmp = torch::empty({(int64_t)B * (int64_t)K}, X.options().dtype(torch::kInt32));
    anc_p = reinterpret_cast<uint32_t*>(anc_tmp.data_ptr<int>());
  }
  auto k = pm_fwd_p1;
  {
    cudaError_t attr_err = check_cuda_clear(
        fitq_set_max_dyn_smem((const void*)k, (int)sm));
    TORCH_CHECK(attr_err == cudaSuccess, "shared memory request too large: ", sm,
                " (", cudaGetErrorString(attr_err), ")");
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  if (B > 0) {
    k<<<B, 1024, sm, stream>>>(X.data_ptr<float>(), cstart.numel() ? cstart.data_ptr<int>() : nullptr,
                               B, n, (int)h, (int)L, (int)kS, (int)K, bufn, anc_in_smem ? 1 : 0,
                               (int)par0, vargs(C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv), (float)tau0,
                               anc_p, reinterpret_cast<uint32_t*>(overlap.data_ptr<int>()), status.data_ptr<int>());
  }
  {
    cudaError_t launch_err = cudaGetLastError();
    TORCH_CHECK(launch_err == cudaSuccess, "pm_fwd_p1 launch failed: ", cudaGetErrorString(launch_err));
  }
  return {overlap, status};
}

int64_t tiesel_count(bool reset) {
  unsigned long long h = 0;
  {
    cudaError_t err = check_cuda_clear(cudaMemcpyFromSymbol(&h, g_tsel, sizeof(h)));
    TORCH_CHECK(err == cudaSuccess, "tiesel_count read failed: ", cudaGetErrorString(err));
  }
  if (reset) {
    const unsigned long long z = 0;
    cudaError_t err = check_cuda_clear(cudaMemcpyToSymbol(g_tsel, &z, sizeof(z)));
    TORCH_CHECK(err == cudaSuccess, "tiesel_count reset failed: ", cudaGetErrorString(err));
  }
  return (int64_t)h;
}

torch::Tensor decode(torch::Tensor S, int64_t par0, int64_t C0, int64_t C1, int64_t em, int64_t esh, int64_t oadd,
                     int64_t XR, int64_t xre, int64_t x17, torch::Tensor fv) {
  TORCH_CHECK(S.is_cuda() && S.dtype() == torch::kInt64 && S.is_contiguous() && S.dim() == 2);
  const int B = S.size(0), n = S.size(1);
  auto Q = torch::empty({B, n, 4}, S.options().dtype(torch::kInt16));
  const long long N = (long long)B * n;
  if (N > 0) {
    pm_dec<<<(unsigned)((N + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        S.data_ptr<int64_t>(), B, n, (int)par0, vargs(C0, C1, em, esh, oadd, XR, xre, x17, 0., 1., fv),
        Q.data_ptr<int16_t>());
  }
  {
    cudaError_t launch_err = cudaGetLastError();
    TORCH_CHECK(launch_err == cudaSuccess, "pm_dec launch failed: ", cudaGetErrorString(launch_err));
  }
  return Q;
}

// the widened closure on the card (pm_close). X [B, n, 4] fp32 (all n steps), g int32 [B] (start = end
// group), gl / gp / gc of the kernel part (steps 0 .. T - 1, T = n - 3; pm_viterbi forward or pmfast32 encode_raw).
// Returns (states int64 [B, n], status int32 [B]: 0, or -2 = no finite path ends in the start group).
std::vector<torch::Tensor> close_widen(torch::Tensor X, torch::Tensor g, torch::Tensor gl, torch::Tensor gp,
                                       torch::Tensor gc, int64_t L, int64_t kS, int64_t K, int64_t par0, int64_t C0,
                                       int64_t C1, int64_t em, int64_t esh, int64_t oadd, int64_t XR, int64_t xre,
                                       int64_t x17, torch::Tensor fv, double centre, double unit) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.is_contiguous() && X.dim() == 3 && X.size(2) == 4);
  const int B = X.size(0), n = X.size(1);
  const int LG = (int)(L - kS), LB = LG - (int)kS, J = (LG + (int)kS - 1) / (int)kS, T = n - 1 - J;
  TORCH_CHECK(L <= 32 && kS >= 1 && LB >= 1 && LB <= 12 && J == 2 && T >= 1,
              "close_widen: needs J = ceil(LG / kS) = 2 and 1 <= LG - kS <= 12");
  const int c1 = std::min((int)kS, LB);   // step T + 1 fixes c1 low symbol bits (step T: LG - 2 kS <= 0 bits)
  TORCH_CHECK(LG - 2 * kS <= 0 && c1 > 0, "close_widen: step T must be unconstrained");
  const long long NG = 1ll << LG;
  const long long count0 = std::min((long long)K << std::min((int)kS, LB), NG);
  const long long NI = 1ll << (LB + kS - c1);
  TORCH_CHECK(std::min((long long)K << kS, NG) >= NI, "close_widen: step T + 1 must keep every reachable group");
  TORCH_CHECK(K >= 1 && K <= 4096 && count0 < (1ll << 31), "keep");
  TORCH_CHECK(g.is_cuda() && g.dtype() == torch::kInt32 && g.numel() == B && g.is_contiguous());
  TORCH_CHECK(gl.is_cuda() && gl.dtype() == torch::kInt32 && gl.is_contiguous() && gl.dim() == 3 && gl.size(0) == B &&
              gl.size(1) == T && gl.size(2) == K, "gl [B, T, K]");
  TORCH_CHECK(gp.is_cuda() && gp.dtype() == torch::kInt16 && gp.is_contiguous() && gp.sizes() == gl.sizes(), "gp");
  TORCH_CHECK(gc.is_cuda() && gc.dtype() == torch::kFloat32 && gc.is_contiguous() && gc.dim() == 2 && gc.size(0) == B &&
              gc.size(1) == K, "gc [B, K]");
  const int NSL = (int)std::min<long long>(K, 1ll << LB);
  const uint32_t maskL = L >= 32 ? 0xFFFFFFFFu : ((1u << L) - 1u), maskG = (uint32_t)(NG - 1);
  CloseArgs ca{n, T, (int)K, (int)kS, (int)L, LG, LB, c1, (int)count0, (int)par0, NSL, maskL, maskG};
  int dev = 0, nsm = 0, optin = 0;
  {
    cudaError_t e1 = check_cuda_clear(cudaGetDevice(&dev));
    cudaError_t e2 = e1 == cudaSuccess ? check_cuda_clear(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)) : e1;
    cudaError_t e3 = e2 == cudaSuccess ? check_cuda_clear(fitq_get_max_smem_per_block(&optin, dev)) : e2;
    TORCH_CHECK(e3 == cudaSuccess, "close_widen: device query failed: ", cudaGetErrorString(e3));
  }
  if (g_smem_cap > 0 && g_smem_cap < optin) optin = g_smem_cap;
  const size_t sm = 8 * (NI + 1) + 4 * NI + 4 * 3 * K + 4 * (NSL + 1) + 4 * NSL + 4 * (1 << LB) + 4 * (256 + 16) + 4 * 12 + 4 * 256 + 8 * ((1 << LB) + 1) + 4 * 1024;
  TORCH_CHECK(sm <= (size_t)optin, "close_widen: shared memory ", sm, " > ", optin);
  const int grid = std::min(B, 2 * nsm);
  auto states = torch::empty({B, n}, X.options().dtype(torch::kInt64));
  auto status = torch::zeros({B}, X.options().dtype(torch::kInt32));
  auto Dsc = torch::empty({(long long)grid * NSL << kS}, X.options().dtype(torch::kInt32));
  auto Psc = torch::empty({(long long)grid * NSL << kS}, X.options().dtype(torch::kInt16));
  auto Lsc = torch::empty({(long long)grid * count0}, X.options().dtype(torch::kInt32));
  auto k = pm_close;
  {
    cudaError_t attr_err = check_cuda_clear(
        fitq_set_max_dyn_smem((const void*)k, (int)sm));
    TORCH_CHECK(attr_err == cudaSuccess, "shared memory request too large: ", sm,
                " (", cudaGetErrorString(attr_err), ")");
  }
  if (B > 0)
    k<<<grid, NTC, sm, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<float>(), g.data_ptr<int>(), reinterpret_cast<const uint32_t*>(gl.data_ptr<int>()),
        reinterpret_cast<const uint16_t*>(gp.data_ptr<int16_t>()), gc.data_ptr<float>(), B, ca,
        vargs(C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv), reinterpret_cast<uint32_t*>(Dsc.data_ptr<int>()),
        reinterpret_cast<uint16_t*>(Psc.data_ptr<int16_t>()), Lsc.data_ptr<int>(), states.data_ptr<int64_t>(),
        status.data_ptr<int>());
  {
    cudaError_t launch_err = cudaGetLastError();
    TORCH_CHECK(launch_err == cudaSuccess, "pm_close launch failed: ", cudaGetErrorString(launch_err));
  }
  return {states, status};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "period-2 long-state group-pruned Viterbi (beam forward)");
  m.def("forward_pass1_overlap", &forward_pass1_overlap, "Pass-1 overlap-only anc[K] beam Viterbi forward");
  m.def("decode", &decode, "period-2 hash values (raw bytes)");
  m.def("close_widen", &close_widen, "the widened closure (last three steps) on the card, torch's rule");
  m.def("set_tiesel", &set_tiesel, "exact selection under threshold ties on / off (default on; tests)");
  m.def("tiesel_count", &tiesel_count, "steps where the exact tie selection ran since the last reset");
  m.def("set_smem_cap", &set_smem_cap, "optional opt-in SMEM cap in bytes (0 = hardware default; tests)");
}
