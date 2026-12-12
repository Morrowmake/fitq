// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
// Fast long-state (L <= 32) period-2 beam Viterbi (convkernel), FastConvert's pm_viterbi.cu search rule with the same
// float32 cost arithmetic, so the same states, for the hash kinds whose state product splits (cu_x32, cl_fx, c3_pm32,
// c3_hyb32, ...: no field sum, even step on s & EM with EM covering the kS new bits, odd addend none or (s >> kS)).
//   groups g = s mod 2^LG (LG = L - kS), buckets b = g mod 2^LB (LB = LG - kS); successor of g by symbol c: state
//   s' = ((g << kS) | c) mod 2^L in group u = (b << kS) | c. Per step: cost(u) = min over the bucket's kept groups (in
//   ascending beam index; first strict < wins) of M + err(s'); next beam = the K smallest keys (cost bits, u), ascending.
//   Start constrained: beam = {start group}; free (pass 1 when the first even value depends on u only): every group u,
//   cost err(u). End constrained: at n - 2 only u with u mod 2^LB == (end >> kS) mod 2^LB, at n - 1 only u == end.
// Different from pm_viterbi.cu (all exact):
//  * hash: s' * C = A_g + B_c (A per kept group and parity, B = c * C per candidate; the odd addend (s >> kS) * C0 is
//    g's alone); byte -> float by PRMT / I2F, as pmfast.cu (one rounding, same FFMA chain).
//  * buckets: (bucket, j) keys rank-sorted (bitonic above 512), slots by a block scan; even steps whose value depends on
//    the bucket only (EM >> kS within the bucket bits: cl_fx, pm32) evaluate one kept group per bucket (the lowest j =
//    lowest M; the others cannot win: same e, larger or equal M, later j).
//  * candidates in rounds of 4096 with the slot uniform per thread (the kept-group loop outermost, 8 symbols of ILP),
//    a plain fminf; the selection is the base rule (store every candidate with cost - Mmin < T, T from the previous step
//    of the same parity, redo with 4 T if fewer than K, histogram re-target if the buffer overflows) followed by a rank
//    sort (bitonic above 512) of the stored keys; parents recovered for the winners by a scan of their bucket.
//  * backtrack in the kernel; output = states.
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
#define WARP_MASK 0xFFFFFFFFull
#define WARP_MASK_LO16 0x0000FFFFull
#else
#define WARP_MASK 0xFFFFFFFFu
#define WARP_MASK_LO16 0x0000FFFFu
#endif
#include <map>
#include <mutex>
#include <utility>

#define QINF __int_as_float(0x7f800000)
// block size NT is a template parameter of the kernel (512, or 1024 = twice the resident warps where
// the shared layout allows only one block per SM); per NT: ROUND = NT * CPT candidates per round, NW warps, NB = 2 NT
// histogram bins (the selection scan reads two bins per thread)
constexpr int CPT = 8;
constexpr int RSM = 512;   // rank sort up to this many keys, bitonic above
constexpr int NRES5 = 512; // opt L1: residues of the mode-5 bound (s mod 512), 8 symbols each at kS 12
constexpr int NTAB4 = 61 * 64;   // opt L3: mode-4 error table, (w0, w1) in [0, 60]^2 at w0 * 64 + w1
// Enc4 T4: with L12 (s4) a second copy of the table at TB4C (= 16 mod 32: its banks are the first copy's shifted by
// 16); a dynamic-claim lane reads the copy picked by the parity of its row's w0p + w1p (more distinct banks per load)
constexpr int TB4C = 3920;
static_assert(TB4C >= NTAB4 && TB4C % 32 == 16, "table copy past the first, shifted by 16 banks");
constexpr int NSC0 = 64;   // block scalars sci[0 .. 64); the per-warp offsets wofs follow at sci[64 .. 64 + NW)
static_assert((RSM * 8) % 16 == 0, "fixed-size regions keep 16-byte alignment");
static_assert(sizeof(uint2) == 8 && alignof(uint2) == 8 && alignof(unsigned long long) == 8, "8-byte shared words");

// Shared / global array views. Release builds: a plain pointer (same code as raw indexing). CKCHECK debug builds:
// every access checks 0 <= i < n and the base alignment for the element type and never faults: the first bad access
// is recorded in g_ckerr (array site, index) and redirected to an aligned dummy; the host raises after the kernel.
#ifdef CKCHECK
__device__ unsigned long long g_ckerr;
__device__ __align__(16) unsigned char g_ckdummy[64];
template <typename T>
struct View {
  T* p;
  long long n;
  int site;
  __device__ __forceinline__ T& at(long long i) const {
    if (i < 0 || i >= n || (reinterpret_cast<uintptr_t>(p) & (alignof(T) - 1))) {
      atomicCAS(&g_ckerr, 0ull, ((unsigned long long)(site + 1) << 40) | ((unsigned long long)i & 0xFFFFFFFFFFull));
      return *reinterpret_cast<T*>(g_ckdummy);
    }
    return p[i];
  }
  __device__ __forceinline__ T& operator[](int i) const { return at(i); }
  __device__ __forceinline__ T& operator[](size_t i) const { return at((long long)i); }
  __device__ __forceinline__ View sub(int off) const { return View{p + off, n - off, site}; }
};
#define VIEW(T, ptr, len, site) (View<T>{(ptr), (long long)(len), (site)})
#else
template <typename T>
struct View {
  T* p;
  __device__ __forceinline__ T& operator[](int i) const { return p[i]; }
  __device__ __forceinline__ T& operator[](size_t i) const { return p[i]; }
  __device__ __forceinline__ View sub(int off) const { return View{p + off}; }
};
#define VIEW(T, ptr, len, site) (View<T>{(ptr)})
#endif
// view sites (CKCHECK error reports: site index + 1 in bits 40.., the element index in bits 0..39)
static const char* const CK_SITES[] = {"buf", "okey", "hist", "xs", "bG", "bM", "mem", "sbk", "sst", "E", "est", "us",
                                       "sc", "gl", "gp", "states", "X", "status", "tb5", "ro5", "nk5", "pf5", "tb4", "wl4"};
// opt L1 on / off (tests: A / B timing of the same rule; default on)
static bool g_prune5 = true;
void set_prune5(bool on) { g_prune5 = on; }
// opt L3 on / off (tests; default on)
static bool g_tab4 = true;
void set_tab4(bool on) { g_tab4 = on; }
// opt L11 on / off (tests; default on; needs L1)
static bool g_bound5w = true;
void set_bound5w(bool on) { g_bound5w = on; }
// opt L10: first-guess multiplier (measured j3: 2 / 1.5 / 1.25 -> 1.25 fastest at every setting; default)
static double g_tmul32 = 1.25;
// candidate buffer override (tests; 0 = the rule below); the stored set holds every candidate below T as
// long as it fits, so any size gives the same beam
static int g_buf32 = 0;
void set_buf(int64_t n) { g_buf32 = (int)n; }
void set_tmul(double m) { g_tmul32 = m; }
// opt L12 on / off (tests; default on; needs L3)
static bool g_spread4 = true;
void set_spread4(bool on) { g_spread4 = on; }
// opt L18 on / off (tests; default on): the candidate buffer as large as the occupancy allows
static bool g_bufauto = true;
void set_bufauto(bool on) { g_bufauto = on; }
// opt L24 on / off (tests; default on): mode-4 warps claim slots dynamically
static bool g_dyn4 = true;
void set_dyn4(bool on) { g_dyn4 = on; }
// opt L25 on / off (tests; default on): mode-5 warps claim chunks of 32 pairs dynamically
static bool g_dyn5 = true;
void set_dyn5(bool on) { g_dyn5 = on; }
// opt L28 on / off (tests; default OFF: j12 measured it slower at every 3-bit effort, 2x 810 -> 1043 and 4x
// 1252 -> 1662 card-s per 1e9 on tiles): the L11 entry loop flattened over the warp's lanes
static bool g_flat5 = false;
void set_flat5(bool on) { g_flat5 = on; }
// opt L14: block size override (tests; 0 = the rule in run_pass, 512 or 1024)
static int g_nt = 0;
void set_nt(int64_t nt) { TORCH_CHECK(nt == 0 || nt == 512 || nt == 1024, "block size 0 / 512 / 1024"); g_nt = (int)nt; }
// opt L16 on / off (tests; default on): mode 5's weights 0-1 error once per (slot, symbol)
static bool g_hoist5 = true;
void set_hoist5(bool on) { g_hoist5 = on; }
// opt L26: under-fill re-pass multiplier (the base rule's 4; measured j11: 2 is faster at every setting, 3-bit
// 1x -9 %, 2x / 4x -12 to -14 %, 4-bit -4 %: the re-pass evaluates less); any value gives the same beam
static float g_umul = 2.f;
void set_umul(double m) { TORCH_CHECK(m > 1.0, "under-fill multiplier must be > 1"); g_umul = (float)m; }
// opt L37 on / off (tests; default on) and its two factors (any values give the same beam)
static bool g_adp = true;
static float g_adpw = 16.f, g_ftgt = 2.f;
void set_adp(bool on) { g_adp = on; }
void set_adpf(double w, double f) { TORCH_CHECK(w >= 1.0 && f > 0.0, "adp factors"); g_adpw = (float)w; g_ftgt = (float)f; }
// opt L42 on / off (tests; default on): MODE 6's slot sort by bucket bins
static bool g_ss6 = true;
void set_ss6(bool on) { g_ss6 = on; }
// opt L43 on / off (tests; default on): MODE 6's L6 selection scratch in nk5 / pf5
static bool g_sl6 = true;
void set_sl6(bool on) { g_sl6 = on; }
// opt L41: spill keys per block (0 = off; tests) and MODE 6's first-guess multiplier with the spill (any value
// gives the same beam: with the gather an overflow costs no re-pass, so a wider guess trades under-fill re-passes)
static int g_spn = 32768;
static double g_tmul6 = 1.25;
void set_spn(int64_t n) { TORCH_CHECK(n >= 0 && n <= (1 << 22), "spill keys"); g_spn = (int)n; }
void set_tmul6(double m) { TORCH_CHECK(m > 0.0, "tmul6"); g_tmul6 = m; }
// opt L45 on / off (tests; default on) and its first-T rank (any value gives the same beam)
static bool g_f06 = true;
static int g_f6p = 256;
void set_f06(bool on) { g_f06 = on; }
void set_f6p(int64_t p) { TORCH_CHECK(p >= 1, "f6p"); g_f6p = (int)p; }
// opt L40 on / off (tests; default on): MODE 6's weights 0-2 once per (slot, symbol) + the entry bound
static bool g_h6 = true;
void set_h6(bool on) { g_h6 = on; }
// opt L46 on / off (tests; default on): MODE 6's working threshold lowered during the pass (needs L41's spill)
static bool g_lt6 = true;
void set_lt6(bool on) { g_lt6 = on; }
// opt L46 trigger counts (tests; 0 = the rule: first at BUF stored keys, then every BUF / 2; any values give the
// same beam)
static int g_tg0 = 0, g_tgs = 0;
void set_trg6(int64_t t0, int64_t ts) { TORCH_CHECK(t0 >= 0 && ts >= 0, "trigger counts"); g_tg0 = (int)t0; g_tgs = (int)ts; }
// opt L54 on / off (tests; default on): MODE 6's pair plan by descending slot entry count
static bool g_ps6 = true;
void set_ps6(bool on) { g_ps6 = on; }
// opt L55 on / off (tests; default on): MODE 6 keeps a lowered pass's stored keys when they fit the buffer
static bool g_kp6 = true;
void set_kp6(bool on) { g_kp6 = on; }
// opt L59 on / off (tests; default on): MODE 6's layout with est aliasing sst (room for the 8 K buffer)
static bool g_al6 = true;
void set_al6(bool on) { g_al6 = on; }
// opt K5 on / off (tests; default on): mode 4's unconstrained-step levers on the free steps of constrained-end
// passes
static bool g_cf0 = true;
void set_cf0(bool on) { g_cf0 = on; }
// opt K6: spill keys per block of mode 4's compact keep > 2048 launch (0 = off; tests)
static int g_spn4 = 32768;
void set_spn4(int64_t n) { TORCH_CHECK(n >= 0 && n <= (1 << 22), "spill keys"); g_spn4 = (int)n; }
// opt L61 on / off (tests; default on): mode 4's entry loop stops at the first entry whose beam cost fails T
static bool g_mb4 = true;
void set_mb4(bool on) { g_mb4 = on; }

#ifdef CKPROF
// phases: 0 buckets / slots / reps, 1 candidate passes, 2 order, 3 parents + outputs, 4 next beam, 5 prologue + backtrack,
// 6 candidate passes (count), 7 steps (count), 8 / 9 re-passes for under-fill / overflow, 10 (slot, symbol-group) pairs
// of the bounded passes (sum over passes), 11 candidate cost evaluations (entry x symbol, summed over every thread),
// 12 stored keys (sum over passes), 13 kept, 14 clock of the free first step (whole step), 15 slots (sum over steps),
// sub-phases of 1: 16 bound tables (per step), 17 per-pass bound counts + pair prefix, 18 pair / candidate loop, 19 pass
// end (fill, re-target); 20-23 (MODE 6 first-entry evaluations, summed over threads): symbols evaluated, of which the
// bound with weights 0-1 exact passes, with weights 0-2 exact passes, the cost itself passes; 24 non-first evaluations
__device__ unsigned long long g_prof[32];
#define PSTART unsigned long long _pt = clock64(), _pacc[32] = {0}, _ev = 0, _ts = 0, _ev2[5] = {0};
#define PMARK(i) if (threadIdx.x == 0) { const unsigned long long _n = clock64(); _pacc[i] += _n - _pt; _pt = _n; }
#define PCOUNT(i) if (threadIdx.x == 0) _pacc[i]++;
#define PADD(i, v) if (threadIdx.x == 0) _pacc[i] += (unsigned long long)(v);
#define PSTEP0 if (threadIdx.x == 0) _ts = clock64();
#define PSTEP1(f) if (threadIdx.x == 0 && (f)) _pacc[14] += clock64() - _ts;
#define EVADD(v) _ev += (unsigned long long)(v);
#define EV2(i, v) _ev2[i] += (unsigned long long)(v);
#define PEND { atomicAdd(&g_prof[11], _ev); for (int _i = 0; _i < 5; _i++) atomicAdd(&g_prof[20 + _i], _ev2[_i]); \
  if (threadIdx.x == 0) { for (int _i = 0; _i < 32; _i++) if (_i != 11 && (_i < 20 || _i > 24)) atomicAdd(&g_prof[_i], _pacc[_i]); } }
#else
#define PSTART
#define PMARK(i)
#define PCOUNT(i)
#define PADD(i, x)
#define PSTEP0
#define PSTEP1(f)
#define EVADD(x)
#define EV2(i, v)
#define PEND
#endif

struct A32 {
  uint32_t C0, C1, em, oam, maskL, maskG;
  int L, kS, LG, NBK, oadd, XR, xre;
  uint32_t nrot;   // MODE 2: nibble rotation; MODE 3: pad bytes (pad << 16 | pad << 24)
  int dedupe;
  float K256, u256;
  int c256;
  float iu, cen;   // PMF_INT: 1 / unit, centre
  // FastFour mode 4: y = PRMT(s, 0, ysel), P = y C_parity, nibble sums over the bytes in nm (see pm_viterbi.cu)
  uint32_t ysel, nm;
  int m4;
  // mode 5 (V 4, phase t mod 4, two products): r1 = s * (C0, C1, K2, K3)[ph], r2 = s * C2x,
  // word = (rotl(r2 & M2, R5) + (r1 & M1)) * 0x11 + r2; both products split as A_g + B_c (E holds A1, E2 holds A2)
  uint32_t K2, K3, C2x, M1, M2;
  int R5, m5;
  // opt L1 (mode 5, kS 12): exact residue bound (weight 0's byte depends on s mod 512 only; host-checked)
  int p5;
  // opt L3 (mode 4, L 24, kS 8, the group's high byte only in y byte 3, all four nibble bytes summed): the
  // error as a per-step table of the two nibble sums
  int t4;
  // opt L10: next step's first threshold = tmul x this step's spread (same parity); any value gives the same
  // beam (the stored set always holds the need smallest keys), it only sets how much is stored / evaluated
  float tmul;
  float umul;   // under-fill re-pass: T *= umul (set_umul; the base rule's 4)
  // opt L11 (with p5): the two-weight bound per (slot, symbol): bytes 0 and 1 depend on s mod 2^17, i.e. on
  // the bucket's low 5 bits and the symbol only (the same for every entry of a slot)
  int w5;
  // opt L12 (with t4): the entry's byte-3 share stored as spread(hk) = (hi nibble << 6) | lo nibble, the step's
  // table w1-major (w1 * 64 + w0) and per symbol the packed (w1p * 64 + w0p) << 12 | spread(pu3) | 0x30: then
  // s = packed + spread(hk) carries the low-nibble sum into the high nibble through the two 1-bits at 4..5 and the
  // table index is (s & 0x3CF) + (s >> 12) = the same cell (w0p + lo(z), w1p + hi(z)), z = (pu3 + hk) mod 256
  int s4;
  // opt L16 (mode 5 with p5): bytes 0-1 of the word see s mod 2^17 = (bucket mod 32, symbol) only (host-checked,
  // as L11), so err4's first two steps are the same for every entry of a slot: computed once per (slot, symbol)
  int h5;
  // opt L24 (mode 4, R / CPT = 32: one warp per slot): dynamic slot claiming in the candidate passes
  int dyn4;
  // opt L25 (mode 5 with p5): dynamic claiming of 32-pair chunks in the candidate passes
  int dyn5;
  // opt L28 (with w5): the L11 list's (candidate, entry) pairs spread over the warp, minima by atomicMin
  int fl5;
  // opt L37 (with dyn4): adaptive first pass (chunk threshold adpw x T, target fill ftgt x K)
  int adp;
  float adpw, ftgt;
  // Enc4 T2 (mode 4, s4 with dyn4): the selector ysel has no sign-replicating nibble (bit 3), so PRMT is additive on
  // disjoint bit fields and the per-slot setup splits the symbol's product share by its bits
  int ln4;
  // (with ln4) PRMT(1, ysel) * C0, PRMT(64, ysel) * C0, the same with C1: the symbol bits' product shares
  uint32_t pb4[4];
  // opt L42 (MODE 6): the slots' (bucket, j) sort by 256 bucket bins + in-bin ranks (was the bitonic sort)
  int ss6;
  // opt L43 (MODE 6 with p5): the L6 selection's scratch in nk5 / pf5 when the buffer tail is too short
  int sl6;
  // opt L41 (MODE 6 with p5): per-block global spill areas for the keys past the candidate buffer (spn keys
  // each, nres areas claimed by a flag per area); spn = 0: off
  unsigned long long* spill;
  int* spf;
  int nres, spn;
  // opt L45 (MODE 6, free first step): bytes 0-1 see u mod 2^16 (host-checked): list enumeration; f6p = the
  // first T's rank among the (b1, c) bounds
  int f06, f6p;
  // opt L40 (MODE 6 with h5): weights 0-2 once per (slot, symbol), per entry weight 3 and the entry bound
  int h6;
  // opt L46 (MODE 6 with the spill area): mid-pass threshold lowering
  int lt6;
  // L46: stored-key count of the first re-target and the step between re-targets
  int tg0, tgs;
  // opt L54 (MODE 6): the pair plan's slot order by descending entry count (permutation in E2's words)
  int ps6;
  // opt L55 (MODE 6 with L46): no pass-end gather when the stored keys fit the buffer
  int kp6;
  // opt L59 (MODE 6): est aliases sst in the layout
  int al6;
  // opt K5: a constrained-end pass's steps with no end bits to fix count as unconstrained (cbits 0)
  int cf0;
  // opt L61 (mode 4, L3 table): a slot's later entries end at the first whose beam cost alone fails T
  int mb4;
};

#ifdef __HIP_PLATFORM_AMD__
__device__ __forceinline__ unsigned fitq_dp4a_uu(uint32_t a, uint32_t b, unsigned c) {
  unsigned d = c;
  d += (unsigned)((a & 0xFFu) * (b & 0xFFu));
  d += (unsigned)(((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu));
  d += (unsigned)(((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu));
  d += (unsigned)(((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu));
  return d;
}
#else
__device__ __forceinline__ unsigned fitq_dp4a_uu(uint32_t a, uint32_t b, unsigned c) {
  return __dp4a(a, b, c);
}
#endif

// Cost type: fp32 weight-domain (default, FastConvert's arithmetic, bit-identical) or, with PMF_INT (opt-in, NOT
// bit-identical), pmfast.cu's u8-domain int32 cost 32 sum q^2 - sum Y q (Y = rint(64 y), y = x / unit + centre),
// renormalised by the beam minimum each step.
#ifdef PMF_INT
typedef int cost_t;
#define CINF 0x7FFFFFFF
__device__ __forceinline__ uint32_t ckey(int c) { return (uint32_t)c ^ 0x80000000u; }
__device__ __forceinline__ int kcost(uint32_t k) { return (int)(k ^ 0x80000000u); }
__device__ __forceinline__ int cfrom(uint32_t b) { return (int)b; }
__device__ __forceinline__ int cmin(int a, int b) { return min(a, b); }
__device__ __forceinline__ float cdiff(int a, int b) { return (float)(a - b); }
__device__ __forceinline__ int dp4a_su(uint32_t a, uint32_t b, int c) {
#ifdef __HIP_PLATFORM_AMD__
  int d = c;
  d += (int)(int8_t)(a & 0xFFu) * (int)(uint8_t)(b & 0xFFu);
  d += (int)(int8_t)((a >> 8) & 0xFFu) * (int)(uint8_t)((b >> 8) & 0xFFu);
  d += (int)(int8_t)((a >> 16) & 0xFFu) * (int)(uint8_t)((b >> 16) & 0xFFu);
  d += (int)(int8_t)((a >> 24) & 0xFFu) * (int)(uint8_t)((b >> 24) & 0xFFu);
  return d;
#else
  int d;
  asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
#endif
}
__device__ __forceinline__ int icost(uint32_t r, uint32_t Ynh, uint32_t Ynl, int M) {
  const int acc = (int)(fitq_dp4a_uu(r, r, 0u) << 5) + M;
  const int lo = (int)fitq_dp4a_uu(Ynl, r, (unsigned)acc);
  return (dp4a_su(Ynh, r, 0) << 8) + lo;
}
#else
typedef float cost_t;
#define CINF QINF
__device__ __forceinline__ uint32_t ckey(float c) { return __float_as_uint(c); }  // costs >= 0
__device__ __forceinline__ float kcost(uint32_t k) { return __uint_as_float(k); }
__device__ __forceinline__ float cfrom(uint32_t b) { return __uint_as_float(b); }
__device__ __forceinline__ float cmin(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ float cdiff(float a, float b) { return a - b; }
#endif

#ifndef PMF_NI2F
#define PMF_NI2F 2
#endif
template <int v>
__device__ __forceinline__ float t256(uint32_t r, float K256, int c256) {
  if (v >= 4 - PMF_NI2F) return (float)((int)__byte_perm(r, 0u, 0x4404u | (v << 4)) - c256);
  return __int_as_float(__byte_perm(r, 0x4B000000u, 0x7404u | (v << 4))) - K256;
}

// pm_viterbi.cu's pm_err: d_v = x_v - (q_v - centre) * unit (one FFMA), e = fma chain from 0
__device__ __forceinline__ float err4(uint32_t r, float x0, float x1, float x2, float x3, float K256, float u256,
                                      int c256) {
  float t, d, e;
  t = t256<0>(r, K256, c256);
  d = fmaf(-t, u256, x0);
  e = fmaf(d, d, 0.f);
  t = t256<1>(r, K256, c256);
  d = fmaf(-t, u256, x1);
  e = fmaf(d, d, e);
  t = t256<2>(r, K256, c256);
  d = fmaf(-t, u256, x2);
  e = fmaf(d, d, e);
  t = t256<3>(r, K256, c256);
  d = fmaf(-t, u256, x3);
  e = fmaf(d, d, e);
  return e;
}
// opt L16: err4 split after its second step (the same operations on the same values): err01 = weights 0-1,
// err23(w, err01(w')) = err4(w) whenever bytes 0-1 of w' and w agree
__device__ __forceinline__ float err01(uint32_t r, float x0, float x1, float K256, float u256, int c256) {
  float t, d, e;
  t = t256<0>(r, K256, c256);
  d = fmaf(-t, u256, x0);
  e = fmaf(d, d, 0.f);
  t = t256<1>(r, K256, c256);
  d = fmaf(-t, u256, x1);
  return fmaf(d, d, e);
}
// the byte -> float step of t256 by the magic bias for both bytes (2^23 + 256 q - K256 = 256 q - c256 exactly, the
// same float as the I2F form): no quarter-rate I2F in the per-entry part
template <int v>
__device__ __forceinline__ float t256m(uint32_t r, float K256) {
  return __int_as_float(__byte_perm(r, 0x4B000000u, 0x7404u | (v << 4))) - K256;
}
__device__ __forceinline__ float err23(uint32_t r, float e, float x2, float x3, float K256, float u256) {
  float t, d;
  t = t256m<2>(r, K256);
  d = fmaf(-t, u256, x2);
  e = fmaf(d, d, e);
  t = t256m<3>(r, K256);
  d = fmaf(-t, u256, x3);
  return fmaf(d, d, e);
}

// pm_word after the product: optional xor-rotate, then the shape (MODE 0 raw, 1 x17, 2 nibble sum, 3 Climb4 c4_v2l24:
// bytes 0 / 1 = sums of P's low / high nibbles, bytes 2 / 3 = pad; pm_viterbi.cu's multiply-add nibble sums;
// 4 FastFour: as 3 over the bytes in nm)
template <int MODE>
__device__ __forceinline__ uint32_t shape(uint32_t p, bool rot, int XR, uint32_t aux, uint32_t nm) {
  if (rot) p ^= __funnelshift_l(p, p, XR);
  if (MODE == 1) return (p & 0x77777777u) * 0x11u;
  if (MODE == 2) return (p & 0x0F0F0F0Fu) + (__funnelshift_l(p, p, aux) & 0x0F0F0F0Fu);
  if (MODE == 3)
    return (((p & 0x0F0F0F0Fu) * 0x01010101u) >> 24) | ((((p >> 4) & 0x0F0F0F0Fu) * 0x01010101u) >> 24 << 8) | aux;
  if (MODE == 4) return (((p & nm) * 0x01010101u) >> 24) | ((((p >> 4) & nm) * 0x01010101u) >> 24 << 8) | aux;
  return p;
}

// the kept group's share of s' * C for the step's parity (s' = ((g << kS) | c) & maskL). MODE 3 (L 24, kS 8, period
// 1, em = maskL): x = s' | (s' & 0xFF) << 24 = (g << 8) & maskL | c | c << 24, so the group share is the same and the
// symbol share is (c | c << 24) * C (bsym)
__device__ __forceinline__ uint32_t agroup(uint32_t g, int odd, const A32& a) {
  const uint32_t hi = (g << a.kS) & a.maskL;
  // MODE 4: the state's group bits and symbol bits are disjoint, so y = PRMT(hi) + PRMT(c) (byte moves are linear on
  // disjoint bit fields) and the product splits as for the hash kinds
  if (a.m4) return __byte_perm(hi, 0u, a.ysel) * (odd ? a.C1 : a.C0);
  if (odd) return hi * a.C1 + (a.oadd ? ((g & (a.maskL >> a.kS)) & a.oam) * a.C0 : 0u);
  return (hi & a.em) * a.C0;
}
template <int MODE>
__device__ __forceinline__ uint32_t bsym(uint32_t c, uint32_t Cp, uint32_t ysel) {
  return MODE == 3 ? (c | (c << 24)) * Cp : MODE == 4 ? __byte_perm(c, 0u, ysel) * Cp : c * Cp;
}
__device__ __forceinline__ uint32_t cph5(int ph, const A32& a) {
  return ph == 0 ? a.C0 : ph == 1 ? a.C1 : ph == 2 ? a.K2 : a.K3;
}
// kernel MODE 6 = value mode 5 with the r1 addend (the test-only 2-bit sy_av4f4: fv[5] bit 8), compiled as its own
// instantiation so the mode-5 code of the 0.1 codes is unchanged: word = (rotl(r2 & M2, R5) + (r1 & M1)) * 0x11 +
// (MODE 6 ? r1 : r2)
#define M5(MODE) ((MODE) == 5 || (MODE) == 6)
template <int MODE>
__device__ __forceinline__ uint32_t word5(uint32_t r1, uint32_t r2, const A32& a) {
  // MODE 6 (host-checked M2 = 0: the second product never reaches the word): (r1 & M1) * 0x11 + r1, the same word
  if constexpr (MODE == 6) return (r1 & a.M1) * 0x11u + r1;
  const uint32_t m = r2 & a.M2;
  return (__funnelshift_l(m, m, a.R5) + (r1 & a.M1)) * 0x11u + (MODE == 6 ? r1 : r2);
}
// opt L12: byte z -> (hi nibble << 6) | lo nibble
__device__ __forceinline__ uint32_t spread4(uint32_t z) { return ((z & 0xF0u) << 2) | (z & 15u); }

// every region starts 16-byte aligned (E and the key arrays are read as 8-byte words). The first card run faulted
// (Xid 13, misaligned address) when E followed the (K + 1) * 4-byte sst region unpadded: E was 4 mod 8 for every even K.
struct Lay32 {
  int buf, okey, hist, xs, bG, bM, mem, sbk, sst, E, E2, est, us, sc, tb5, ro5, nk5, pf5, tb4, wl4, total;
  // element counts (bounds of the CKCHECK views)
  int nbuf, nokey, nK, nK1, nxs, nus, nsc, n5, nK5, nE2, n4, nSL, nSL1, nwl, nb;
  __host__ __device__ static int up(int o) { return (o + 15) & ~15; }
  // m5: mode 5 (E2 used); p5: opt L1 tables; t4: opt L3 table
  // NBK: buckets (the slots are at most min(K, NBK)); w5: opt L11 lists;
  // nt: block size (histogram bins 2 nt, per-warp regions)
  // cmp (HcOccupancy, mode 4, LG <= 16): the compact layout that lets two 512-thread blocks share an SM at keep 2048:
  // candidate keys split into cost bits (u32 [BUF]) + u (u16 [BUF]), beam groups and member indices u16, us in buf;
  // cmp 2 (LG 17): the same with u32 beam groups
  // al6 (MODE 6: no dedupe steps, so est == sst): est aliases sst (one K-int region less, which lets
  // the 8 K candidate buffer fit at keep 2048)
  __host__ __device__ Lay32(int K, int n, int BUF, int m5, int p5, int t4, int NBK, int w5, int nt, int cmp = 0,
                            int al6 = 0) {
    nbuf = BUF; nokey = K <= RSM ? K : 0; nK = K; nK1 = K + 1; nxs = n * 4; nus = n; nsc = NSC0 + nt / 32;
    // t4: 1 = the opt L3 table, 2 = with its Enc4 T4 copy (L12)
    n5 = p5 ? NRES5 : 0; nK5 = p5 ? K + 1 : 0; nE2 = m5 ? K : 0; n4 = t4 == 2 ? TB4C + NTAB4 : t4 ? NTAB4 : 0;
    // L11 lists: per warp 256 list bytes + 32 per-candidate minima (L28)
    nSL = K < NBK ? K : NBK; nSL1 = nSL + 1; nwl = w5 ? (nt / 32) * 384 : 0; nb = 2 * nt;
    const int gw = cmp == 1 ? 2 : 4, mw = cmp ? 2 : 4;   // bytes per beam group / member index
    int o = 0;
    buf = o; o = up(o + BUF * (cmp ? 6 : 8));     // candidate keys (cost bits << 32 | u); bucketing scratch
    okey = o; o = up(o + nokey * 8);              // rank-sorted winners
    hist = o; o = up(o + nb * 4);
    xs = o; o = up(o + n * 16);
    bG = o; o = up(o + K * gw);                   // beam: groups (ascending key)
    bM = o; o = up(o + K * 4);                    //       cost bits
    mem = o; o = up(o + K * mw);                  // beam indices in (bucket, j) order
    sbk = o; o = up(o + nSL * 4);                 // slot buckets (ascending)
    sst = o; o = up(o + nSL1 * 4);                // slot member ranges in mem
    E = o; o = up(o + K * 8);                     // evaluated entries {A, M} by slot
    E2 = o; o = up(o + nE2 * 4);                  // FastFour mode 5: the second product's group share by slot
    if (al6) est = sst;                           // (L59)
    else { est = o; o = up(o + nSL1 * 4); }       // slot ranges in E (dedupe steps: the slot itself)
    if (cmp) us = buf;                            // (cmp: the backtrack's states in the free buffer)
    else { us = o; o = up(o + n * 4); }
    sc = o; o = up(o + nsc * 4);
    tb5 = o; o = up(o + n5 * 4);                  // opt L1: residue bound per residue r = c mod 512
    ro5 = o; o = up(o + n5 * 4);                  //   residues by ascending bound
    nk5 = o; o = up(o + nK5 * 4);                 //   per entry: residues (in that order) whose bound passes T
    pf5 = o; o = up(o + nK5 * 4);                 //   per slot: exclusive prefix of (slot, residue) pairs
    tb4 = o; o = up(o + n4 * 4);                  // opt L3: this step's error of (w0, w1) at w0 * 64 + w1
    wl4 = o; o = up(o + nwl);                     // opt L11: per-warp lists of the candidates to evaluate
    total = o;
  }
  // host guard: every region 16-byte aligned and inside the allocation
  __host__ __device__ bool ok() const {
    const int offs[20] = {buf, okey, hist, xs, bG, bM, mem, sbk, sst, E, E2, est, us, sc, tb5, ro5, nk5, pf5, tb4, wl4};
    for (int i = 0; i < 20; i++)
      if ((offs[i] & 15) || offs[i] > total) return false;
    return (total & 15) == 0;
  }
};

// rank sort (m <= RSM) of keys[0..m) into out[0..min(m, K)); every thread calls; no trailing sync
template <int NT>
__device__ __forceinline__ void rank_sort(View<unsigned long long> keys, int m, int K, View<unsigned long long> out) {
  int tpe = 1;
  while (tpe < 32 && m * tpe * 2 <= NT) tpe <<= 1;
  const int per = NT / tpe;
  for (int i0 = 0; i0 < m; i0 += per) {
    const int i = i0 + threadIdx.x / tpe, part = threadIdx.x & (tpe - 1);
    const unsigned long long ki = i < m ? keys[i] : 0ull;
    int cnt = 0;
    if (i < m)
      for (int k = part; k < m; k += tpe) cnt += keys[k] < ki;
    for (int o = tpe >> 1; o > 0; o >>= 1) cnt += __shfl_xor_sync(WARP_MASK, cnt, o);
    if (part == 0 && i < m && cnt < K) out[cnt] = ki;
  }
}

// bitonic sort of keys[0..m) in place (padded with ~0 to a power of two); every thread calls; ends synced
template <int NT>
__device__ __forceinline__ void bitonic(View<unsigned long long> keys, int m) {
  int P2 = 1;
  while (P2 < m) P2 <<= 1;
  for (int i = m + threadIdx.x; i < P2; i += NT) keys[i] = ~0ull;
  __syncthreads();
  for (int k2 = 2; k2 <= P2; k2 <<= 1)
    for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
      for (int i = threadIdx.x; i < P2; i += NT) {
        const int ix = i ^ j2;
        if (ix > i) {
          const unsigned long long A = keys[i], Bv = keys[ix];
          if ((A > Bv) == ((i & k2) == 0)) { keys[i] = Bv; keys[ix] = A; }
        }
      }
      __syncthreads();
    }
}

// the same sort over the compact layout's split keys (cost bits C, u U; key = C << 32 | U, padded with ~0 / 0xFFFF,
// which sorts after every stored key: their cost bits are those of finite floats); needs the power of two >= m in the
// buffer (the cmp layout's BUF is a power of two); ends synced
template <int NT>
__device__ __forceinline__ void bitonic_cmp(View<uint32_t> C, View<uint16_t> U, int m) {
  int P2 = 1;
  while (P2 < m) P2 <<= 1;
  for (int i = m + threadIdx.x; i < P2; i += NT) { C[i] = 0xFFFFFFFFu; U[i] = (uint16_t)0xFFFFu; }
  __syncthreads();
  for (int k2 = 2; k2 <= P2; k2 <<= 1)
    for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
      for (int i = threadIdx.x; i < P2; i += NT) {
        const int ix = i ^ j2;
        if (ix > i) {
          const uint32_t ca = C[i], cb = C[ix];
          const uint16_t ua = U[i], ub = U[ix];
          const unsigned long long A = ((unsigned long long)ca << 32) | ua, Bv = ((unsigned long long)cb << 32) | ub;
          if ((A > Bv) == ((i & k2) == 0)) { C[i] = cb; U[i] = ub; C[ix] = ca; U[ix] = ua; }
        }
      }
      __syncthreads();
    }
}

// opt L21: the slot of pair p = the last s with pf5[s] <= p (pf5 non-decreasing). Found once per warp for the
// warp's first pair p0, then advanced per lane (the warp's 32 consecutive pairs span few slots). The same slot as a
// per-lane binary search. Lanes with !act get 0. Every lane of the warp calls (warp-uniform p0).
// opt L32: the p0 search warp-parallel (was a 7-step binary search of dependent broadcast loads, 8.2 % of the
// 3-bit pass-2 samples): lane l tests block start l * step (step = ceil(nslots / 32)), the last passing block's start
// is the base, then lane l tests base + l (l < step); the last passing index = the last s with pf5[s] <= p0 (the
// predicate holds on a prefix; pf5[0] = 0 <= p0). Two dependent loads for nslots <= 1024, the binary search beyond
template <bool BS = false>
__device__ __forceinline__ int pair_slot(View<int> pf5, int nslots, int p, int p0, bool act, int npairs) {
  if (p0 >= npairs) return 0;
  int lo;
  if (nslots <= 1024) {
    const int l = threadIdx.x & 31, step = (nslots + 31) >> 5;
    const int i1 = l * step;
    const unsigned b1 = __ballot_sync(WARP_MASK, i1 < nslots && pf5[i1] <= p0);
    const int base = (31 - __clz(b1)) * step;
    const int i2 = base + l;
    const unsigned b2 = __ballot_sync(WARP_MASK, l < step && i2 < nslots && pf5[i2] <= p0);
    lo = base + 31 - __clz(b2);
  } else if (nslots <= 2048) {
    // opt L44 (keep 2048, 2-bit: ~1230 slots; the binary search below was 20 % of the MODE-6 pass-2 samples):
    // L32 with blocks of step <= 64: the second stage counts the passing indices of the base block in two ballots
    // (the predicate holds on a prefix, so the last passing index = base + count - 1)
    const int l = threadIdx.x & 31, step = (nslots + 31) >> 5;
    const int i1 = l * step;
    const unsigned b1 = __ballot_sync(WARP_MASK, i1 < nslots && pf5[i1] <= p0);
    const int base = (31 - __clz(b1)) * step;
    int cnt = 0;
    for (int o = 0; o < step; o += 32) {
      const int i2 = base + o + l;
      cnt += __popc(__ballot_sync(WARP_MASK, o + l < step && i2 < nslots && pf5[i2] <= p0));
    }
    lo = base + cnt - 1;
  } else {
    int hi = nslots - 1;
    lo = 0;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (pf5[mid] <= p0) lo = mid; else hi = mid - 1; }
  }
  if constexpr (BS) {
    // opt L48 (MODE 6): the lane's slot = lo + the number of the next 32 slot starts <= p, by a binary search
    // over them held one per lane (5 shuffles; was the serial advance, ~4 % of the 2-bit samples); 32 or more: the
    // serial advance from there. The same slot (the starts are non-decreasing)
    const int l = threadIdx.x & 31, sj = lo + 1 + l;
    const int S = sj < nslots ? pf5[sj] : 0x7FFFFFFF, pq = act ? p : p0;
    int c = 0;
#pragma unroll
    for (int w = 16; w > 0; w >>= 1)
      if (__shfl_sync(WARP_MASK, S, c + w - 1) <= pq) c += w;
    if (__shfl_sync(WARP_MASK, S, 31) <= pq) c = 32;
    if (!act) return 0;
    lo += c;
  } else if (!act) return 0;
  while (lo + 1 < nslots && pf5[lo + 1] <= p) lo++;
  return lo;
}

// CMP (HcOccupancy): the compact shared layout (Lay32 cmp; mode 4, LG <= 16, 2 K <= BUF a power of two): the same
// stored sets, orders and states as the plain layout, in 82 KB at keep 2048 so that two 512-thread blocks share an SM.
// CMP = 1: u16 groups and u; CMP = 2 (LG 17: the 3.5-bit code's keep 4096): u32 groups, and u's bit 16 in
// bit 0 of the cost word (cost bits << 1 | bit 16; the cost bits of a cost >= 0 have bit 31 clear), so the split key
// (word, low 16 bits of u) still sorts as (cost bits, u)
// RDO (HcOccupancy): the plain kernel as the compact kernel's re-run: it runs only the sequences whose status the
// compact kernel set to a truncation flag (<= -100000); every other block returns at once
template <int MODE, int NT, int CMP = 0, bool RDO = false>
__global__ void __launch_bounds__(NT, 1024 / NT) pm32_fwd(const float* __restrict__ Xp, const int* __restrict__ cstart,
                                                  const int* __restrict__ cend, int B, int n, int K, int BUF, int par0,
                                                  A32 a, uint32_t* __restrict__ glp, uint16_t* __restrict__ gpp,
                                                  int64_t* __restrict__ statesp, int* __restrict__ statusp,
                                                  float* __restrict__ gcp) {
  constexpr int ROUND = NT * CPT, NW = NT / 32, NB = 2 * NT;
  // L1 residues: s mod 512 (MODE 5, kS 12: 8 symbols each); MODE 6 (sy_av4f4, kS 8: weight 0's byte depends on
  // r1 mod 256 = s mod 256 = the symbol) the 256 symbols themselves, a pair of a non-free step = CPT symbols that are
  // consecutive in the bound order (ro5 positions CPT pos .. CPT pos + CPT - 1; the pair's bound = the first's)
  constexpr int NRS = MODE == 6 ? 256 : NRES5;
  constexpr bool G6 = MODE == 6;
  static_assert(NT % 32 == 0 && NT <= 1024 && NB == 2 * NT, "block shape (the selection scan reads two bins per thread)");
  static_assert(!CMP || MODE == 4, "the compact layout is mode 4's");
  // CMP 2 (LB <= 10): L5's 2 NBK bucket counters live in the NB = 2 NT histogram bins, so only 1024-thread blocks
  static_assert(CMP != 2 || NT == 1024, "the compact layout's width 2 runs in 1024-thread blocks only");
  // CMP: member indices (< K <= 4096) as u16; beam groups (< 2^LG) as u16 (CMP 1, LG <= 16) or u32 (CMP 2)
  using GT = typename std::conditional<CMP == 1, uint16_t, uint32_t>::type;
  using MT = typename std::conditional<CMP != 0, uint16_t, int>::type;
  const int b = blockIdx.x;
  if (b >= B) return;
  if constexpr (RDO) {
    if (statusp[b] > -100000) return;
  }
  PSTART
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int kS = a.kS, R = 1 << kS, NBK = a.NBK;
  extern __shared__ __align__(16) unsigned char smem[];
  const Lay32 ly(K, n, BUF, M5(MODE), a.p5, CMP ? a.t4 : a.t4 + a.s4, a.NBK, a.w5, NT, CMP,
                 (G6 && a.al6) ? 1 : 0);
  const View<const float> X = VIEW(const float, Xp, (size_t)B * n * 4, 16);
  const View<uint32_t> gl = VIEW(uint32_t, glp, (size_t)B * n * K, 13);
  const View<uint16_t> gp = VIEW(uint16_t, gpp, (size_t)B * n * K, 14);
  const View<int64_t> states = VIEW(int64_t, statesp, (size_t)B * n, 15);
  const View<int> status = VIEW(int, statusp, B, 17);
  const View<unsigned long long> buf = VIEW(unsigned long long, (unsigned long long*)(smem + ly.buf), ly.nbuf, 0);
  const View<unsigned long long> okey = VIEW(unsigned long long, (unsigned long long*)(smem + ly.okey), ly.nokey, 1);
  const View<int> hist = VIEW(int, (int*)(smem + ly.hist), NB, 2);
  const View<float> xs = VIEW(float, (float*)(smem + ly.xs), ly.nxs, 3);
  const View<GT> bG = VIEW(GT, (GT*)(smem + ly.bG), ly.nK, 4);
  const View<uint32_t> bM = VIEW(uint32_t, (uint32_t*)(smem + ly.bM), ly.nK, 5);
  const View<MT> mem = VIEW(MT, (MT*)(smem + ly.mem), ly.nK, 6);
  const View<uint32_t> sbk = VIEW(uint32_t, (uint32_t*)(smem + ly.sbk), ly.nSL, 7);
  const View<int> sst = VIEW(int, (int*)(smem + ly.sst), ly.nSL1, 8);
  const View<uint2> E = VIEW(uint2, (uint2*)(smem + ly.E), ly.nK, 9);
  const View<uint32_t> E2 = VIEW(uint32_t, (uint32_t*)(smem + ly.E2), ly.nE2, 9);   // FastFour mode 5
  const View<int> est = VIEW(int, (int*)(smem + ly.est), ly.nSL1, 10);
  const View<int> us = VIEW(int, (int*)(smem + ly.us), ly.nus, 11);
  const View<int> sci = VIEW(int, (int*)(smem + ly.sc), ly.nsc, 12);   // 0 stored, 1 valid, 2 nslots, 3 Kcur
  const View<int> wofs = sci.sub(NSC0);                                 // [NW]
  // opt L1 (mode 5 with a.p5): residue bound tables (CKCHECK sites 18-21)
  const View<float> tb5 = VIEW(float, (float*)(smem + ly.tb5), ly.n5, 18);
  const View<int> ro5 = VIEW(int, (int*)(smem + ly.ro5), ly.n5, 19);
  const View<int> nk5 = VIEW(int, (int*)(smem + ly.nk5), ly.nK5, 20);
  const View<int> pf5 = VIEW(int, (int*)(smem + ly.pf5), ly.nK5, 21);
  const View<float> tb4 = VIEW(float, (float*)(smem + ly.tb4), ly.n4, 22);   // opt L3
  const View<unsigned char> wl4 = VIEW(unsigned char, (unsigned char*)(smem + ly.wl4), ly.nwl, 23);   // opt L11
  // the candidate keys: CMP stores the cost bits (CMP 2: << 1 | u's bit 16) and u's low 16 bits of key i in bufC[i] /
  // bufU[i], else buf[i]
  const View<uint32_t> bufC = VIEW(uint32_t, (uint32_t*)(smem + ly.buf), ly.nbuf, 0);
  const View<uint16_t> bufU = VIEW(uint16_t, (uint16_t*)(smem + ly.buf + 4 * ly.nbuf), ly.nbuf, 0);
  auto kget = [&](int i) -> unsigned long long {
    if constexpr (CMP == 2) {
      const uint32_t c = bufC[i];
      return ((unsigned long long)(c >> 1) << 32) | ((unsigned long long)(c & 1u) << 16) | (unsigned long long)bufU[i];
    } else if constexpr (CMP) return ((unsigned long long)bufC[i] << 32) | (unsigned long long)bufU[i];
    else return buf[i];
  };
  auto kput = [&](int i, unsigned long long k) {
    if constexpr (CMP == 2) {
      bufC[i] = ((uint32_t)(k >> 32) << 1) | (uint32_t)((k >> 16) & 1ull);
      bufU[i] = (uint16_t)(k & 0xFFFFull);
    } else if constexpr (CMP) { bufC[i] = (uint32_t)(k >> 32); bufU[i] = (uint16_t)(k & 0xFFFFull); }
    else buf[i] = k;
  };
  auto kcb = [&](int i) -> uint32_t {   // key i's cost bits
    if constexpr (CMP == 2) return bufC[i] >> 1;
    else if constexpr (CMP) return bufC[i];
    else return (uint32_t)(buf[i] >> 32);
  };

#ifdef PMF_INT
  const View<uint32_t> ys = VIEW(uint32_t, (uint32_t*)(smem + ly.xs), 2 * n, 3);   // per step: -Y high / low bytes
  for (int t = tid; t < n; t += NT) {
    uint32_t h = 0, l = 0;
    for (int v = 0; v < 4; v++) {
      const float y = fmaf(X[((size_t)b * n + t) * 4 + v], a.iu, a.cen) * 64.f;
      const int Y = max(-32768, min(32767, __float2int_rn(y))), Yn = -Y;
      h |= (uint32_t)((Yn >> 8) & 255) << (8 * v);
      l |= (uint32_t)(Yn & 255) << (8 * v);
    }
    ys[2 * t] = h;
    ys[2 * t + 1] = l;
  }
#else
  for (int i = tid; i < n * 4; i += NT) xs[i] = X[(size_t)b * n * 4 + i];
#endif
  const int st = cstart ? cstart[b] : -1, en = cend ? cend[b] : -1;
  if (tid == 0) {
    sci[3] = 0;
    if (st >= 0) { bG[0] = (GT)((uint32_t)st & a.maskG); bM[0] = 0u; sci[3] = 1; }
    // L41: claim a free spill area (at most nres blocks are resident, so one is free or about to be); opt K6:
    // mode 4 too (its compact keep > 2048 launch)
    if ((G6 || MODE == 4) && a.spn > 0) {
      int s = b % a.nres;
      while (atomicCAS(&a.spf[s], 0, 1) != 0) s = s + 1 < a.nres ? s + 1 : 0;
      sci[54] = s;
    }
  }
  __syncthreads();
  const int spslot = ((G6 || MODE == 4) && a.spn > 0) ? sci[54] : 0;
  // L41: give the spill area back (every thread's spill writes are done and fenced first)
#define SPREL                                                                                          \
  if ((G6 || MODE == 4) && a.spn > 0) {                                                                \
    __threadfence();                                                                                   \
    __syncthreads();                                                                                   \
    if (tid == 0) atomicExch(&a.spf[spslot], 0);                                                       \
  }
  PMARK(5)
  const bool free0 = st < 0;
#ifdef PMF_INT
  float Tq[2] = {2.5e5f, 2.5e5f};   // ~ tau0 = 4 in int32 units (32 x u8-domain squared error)
  const float Tfloor = 16.f;
#else
  // pm_viterbi.cu's first guess (tau0 = 4), then tmul x the last spread of the same parity; any value gives the same
  // beam (a per-phase-mod-4 guess for mode 5 was measured slower, j7)
  float Tq[2] = {4.f, 4.f};
  const float Tfloor = 1e-6f;
#endif
  int trunc_t = -1;   // ConvBuild (kernel-review 7): first step whose candidate buffer was truncated, -1 = none
  for (int t = 0; t < n; t++) {
    PSTEP0
    const int odd = (t + par0) & 1;
    const bool rot = a.XR && (odd || a.xre);
    const uint32_t Cp = M5(MODE) ? cph5((t + par0) & 3, a) : (odd ? a.C1 : a.C0);
#ifdef PMF_INT
    const uint32_t Ynh = ys[2 * t], Ynl = ys[2 * t + 1];
#define CK_COST(w, M) icost((w), Ynh, Ynl, (M))
#else
    const float x0 = xs[t * 4], x1 = xs[t * 4 + 1], x2 = xs[t * 4 + 2], x3 = xs[t * 4 + 3];
#define CK_COST(w, M) ((M) + err4((w), x0, x1, x2, x3, a.K256, a.u256, a.c256))
#endif
    const bool f0 = free0 && t == 0;
    const int Kc = sci[3];
    // ---- slots: beam sorted by (bucket, j); slot = run of one bucket; E = the entries evaluated per slot
    int nslots = 0;
    if (!f0) {
      const bool l5 = 2 * NBK <= NB && 2 * Kc <= BUF;
      if (MODE == 4 && l5 && !(!odd && a.dedupe)) {
        // HcSelection (mode 4, L5, no dedupe): the slots straight from the bucket counting sort. One scan of the
        // packed (count | non-empty << 16) per bucket gives each bucket its start (bst) and, if non-empty, its slot
        // (the number of non-empty buckets below it: slots are the non-empty buckets in ascending order, the first
        // occurrences of the (bucket, j)-sorted keys), so sbk / sst / est are written there; the in-bucket rank of
        // each beam index (rank by j: its position rk in (bucket, j) order) then writes mem[rk] and E[rk] directly.
        // The same nslots, sbk, sst, est, mem and E as the slot loop below, without the sorted key copy, its two
        // ballot rounds and the est copy (5 barriers fewer). Counts <= Kc < 2^16 and slots <= NBK: no carry
        const View<int> bst = hist, bcu = hist.sub(NBK);
        const View<int> tmp = VIEW(int, (int*)(smem + ly.buf), ly.nbuf, 0);   // ints [0, Kc)
        for (int q = tid; q < NBK; q += NT) bcu[q] = 0;
        __syncthreads();
        for (int j = tid; j < Kc; j += NT) atomicAdd(&bcu[(int)(bG[j] & (uint32_t)(NBK - 1))], 1);
        __syncthreads();
        {
          const int per = (NBK + NT - 1) / NT, q0 = tid * per, q1 = min(NBK, q0 + per);
          int loc = 0;
          for (int q = q0; q < q1; q++) { const int cq = bcu[q]; loc += cq + (cq > 0 ? 65536 : 0); }
          int inc = loc;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(WARP_MASK, inc, o);
            if (lane >= o) inc += y;
          }
          if (lane == 31) wofs[wid] = inc;
          __syncthreads();
          const int wv = lane < NW ? wofs[lane] : 0;
          int off = inc - loc + __reduce_add_sync(WARP_MASK, lane < wid ? wv : 0);
          nslots = __reduce_add_sync(WARP_MASK, wv) >> 16;
          for (int q = q0; q < q1; q++) {
            const int cq = bcu[q], o = off & 0xFFFF;
            bst[q] = o;
            bcu[q] = o;
            if (cq > 0) {
              const int sl = off >> 16;
              sbk[sl] = (uint32_t)q;
              sst[sl] = o;
              est[sl] = o;
            }
            off += cq + (cq > 0 ? 65536 : 0);
          }
          if (tid == 0) {
            sst[nslots] = Kc;
            est[nslots] = Kc;
          }
        }
        __syncthreads();
        for (int j = tid; j < Kc; j += NT) tmp[atomicAdd(&bcu[(int)(bG[j] & (uint32_t)(NBK - 1))], 1)] = j;
        __syncthreads();
        for (int p = tid; p < Kc; p += NT) {
          const int j = tmp[p];
          const uint32_t g = bG[j], bk = g & (uint32_t)(NBK - 1);
          const int lo = bst[(int)bk], hi = bcu[(int)bk];
          int rk = lo;
          for (int q = lo; q < hi; q++) rk += tmp[q] < j;
          mem[rk] = (MT)j;
          uint32_t ex = agroup(g, odd, a);
          if (a.s4) {   // L12: spread((A - S1) >> 24), S1 = the bucket's share (as the t4 loop)
            const uint32_t S1b = __byte_perm((bk << kS) & a.maskL, 0u, a.ysel) * Cp;
            ex = spread4((ex - S1b) >> 24);
          }
          E[rk] = make_uint2(ex, bM[j]);
        }
      } else {
      // HcSelection (mode 4): the (bucket, j) keys in buf[0, Kc) are read by the sorts only, not by L5 (it rebuilds
      // them); the other modes keep the old code
      if (!CMP && (MODE != 4 || !l5)) {
        for (int j = tid; j < Kc; j += NT) buf[j] = ((unsigned long long)(bG[j] & (uint32_t)(NBK - 1)) << 32) | (unsigned)j;
        __syncthreads();
      }
      View<unsigned long long> srt = buf;
      const View<uint32_t> srt32 = bufC.sub(Kc);
      auto sget = [&](int p) -> unsigned long long {
        if constexpr (CMP) {
          const uint32_t v = srt32[p];
          return ((unsigned long long)(v >> 16) << 32) | (unsigned long long)(v & 0xFFFFu);
        } else return srt[p];
      };
      if (CMP || (2 * NBK <= NB && 2 * Kc <= BUF)) {
        // opt L5: counting sort by bucket (hist as start / cursor), then each beam index ranked by j within its
        // bucket: the same (bucket, j)-sorted keys as the sorts below, into buf[Kc .. 2 Kc)
        const View<int> bst = hist, bcu = hist.sub(NBK);
        const View<int> tmp = VIEW(int, (int*)(smem + ly.buf), ly.nbuf, 0);   // ints [0, Kc) = buf words [0, Kc / 2)
        for (int q = tid; q < NBK; q += NT) bcu[q] = 0;
        __syncthreads();
        for (int j = tid; j < Kc; j += NT) atomicAdd(&bcu[(int)(bG[j] & (uint32_t)(NBK - 1))], 1);
        __syncthreads();
        {
          const int per = (NBK + NT - 1) / NT, q0 = tid * per, q1 = min(NBK, q0 + per);
          int loc = 0;
          for (int q = q0; q < q1; q++) loc += bcu[q];
          int inc = loc;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(WARP_MASK, inc, o);
            if (lane >= o) inc += y;
          }
          if (lane == 31) wofs[wid] = inc;
          __syncthreads();
          int off = inc - loc;
          if constexpr (MODE == 4) off += __reduce_add_sync(WARP_MASK, lane < wid ? wofs[lane] : 0);   // HcSelection
          else for (int w = 0; w < wid; w++) off += wofs[w];
          for (int q = q0; q < q1; q++) { const int cq = bcu[q]; bst[q] = off; bcu[q] = off; off += cq; }
        }
        __syncthreads();
        for (int j = tid; j < Kc; j += NT) tmp[atomicAdd(&bcu[(int)(bG[j] & (uint32_t)(NBK - 1))], 1)] = j;
        __syncthreads();
        for (int p = tid; p < Kc; p += NT) {
          const int j = tmp[p];
          const uint32_t bk = bG[j] & (uint32_t)(NBK - 1);
          const int lo = bst[(int)bk], hi = bcu[(int)bk];
          int rk = lo;
          for (int q = lo; q < hi; q++) rk += tmp[q] < j;
          if (CMP) srt32[rk] = (bk << 16) | (uint32_t)j;
          else buf[Kc + rk] = ((unsigned long long)bk << 32) | (unsigned)j;
        }
        srt = buf.sub(Kc);
      } else if (G6 && a.ss6 && 2 * Kc <= BUF && NBK >= 256) {
        // opt L42 (MODE 6, NBK = 2^16: L5's bucket bins do not fit hist; was the bitonic sort of the 2 K keys,
        // 66 barrier stages, ~10 % of the 2-bit samples): counting sort of the keys buf[0, Kc) by their bucket's top
        // bits (nb6 bins: NB with the cursors after the index list in E's region when K >= NB, else 256 in hist; E is
        // free until the slot loop below writes it), then each key ranked by the whole key among its bin's members.
        // The keys are unique, so buf[Kc, 2 Kc) = the sorted keys exactly. A bin above 256 members (quadratic
        // ranking) takes the bitonic sort instead
        const int nb6 = K >= NB ? NB : 256;
        const int sh = (31 - __clz(NBK)) - (31 - __clz(nb6));
        const View<int> tmp = VIEW(int, (int*)(smem + ly.E), 2 * ly.nK, 9);
        const View<int> bst = hist, bcu = nb6 == NB ? tmp.sub(K) : hist.sub(256);
        for (int q = tid; q < nb6; q += NT) bcu[q] = 0;
        if (tid == 0) sci[52] = 0;
        __syncthreads();
        for (int j = tid; j < Kc; j += NT) atomicAdd(&bcu[(int)((uint32_t)(buf[j] >> 32) >> sh)], 1);
        __syncthreads();
        {
          const int per = (nb6 + NT - 1) / NT, q0 = tid * per, q1 = min(nb6, q0 + per);
          int loc = 0, mx = 0;
          for (int q = q0; q < q1; q++) { const int cq = bcu[q]; loc += cq; mx = max(mx, cq); }
          int inc = loc;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(WARP_MASK, inc, o);
            if (lane >= o) inc += y;
          }
          const unsigned mxw = __reduce_max_sync(WARP_MASK, (unsigned)mx);
          if (lane == 31) wofs[wid] = inc;
          if (lane == 0 && mxw > 256u) atomicMax(&sci[52], (int)mxw);
          __syncthreads();
          int off = inc - loc + __reduce_add_sync(WARP_MASK, lane < wid ? wofs[lane] : 0);
          for (int q = q0; q < q1; q++) { const int cq = bcu[q]; bst[q] = off; bcu[q] = off; off += cq; }
        }
        __syncthreads();
        if (sci[52] == 0) {
          for (int j = tid; j < Kc; j += NT) tmp[atomicAdd(&bcu[(int)((uint32_t)(buf[j] >> 32) >> sh)], 1)] = j;
          __syncthreads();
          for (int p = tid; p < Kc; p += NT) {
            const unsigned long long key = buf[tmp[p]];
            const int hb = (int)((uint32_t)(key >> 32) >> sh);
            const int lo = bst[hb], hi = bcu[hb];
            int rk = lo;
            for (int q = lo; q < hi; q++) rk += buf[tmp[q]] < key;
            buf[Kc + rk] = key;
          }
          srt = buf.sub(Kc);
        } else {
          bitonic<NT>(buf, Kc);
        }
      } else if (Kc <= RSM) {
        rank_sort<NT>(buf, Kc, Kc, buf.sub(Kc));   // into the free tail of buf
        srt = buf.sub(Kc);
      } else {
        bitonic<NT>(buf, Kc);
      }
      __syncthreads();
      const bool dd = !odd && a.dedupe;
      int tot = 0;
      for (int r0 = 0; r0 < Kc; r0 += NT) {
        const int pos = r0 + tid;
        const unsigned long long k = pos < Kc ? sget(pos) : 0ull;
        const bool f = pos < Kc && (pos == 0 || (uint32_t)(sget(pos - 1) >> 32) != (uint32_t)(k >> 32));
        const unsigned bb = __ballot_sync(WARP_MASK, f);
        if (lane == 0) wofs[wid] = __popc(bb);
        __syncthreads();
        int off = tot;
        if constexpr (MODE == 4) {   // HcSelection: the warp offsets by two warp reductions (were two serial loops)
          const int wv = lane < NW ? wofs[lane] : 0;
          off += __reduce_add_sync(WARP_MASK, lane < wid ? wv : 0);
          tot += __reduce_add_sync(WARP_MASK, wv);
        } else {
          for (int w = 0; w < wid; w++) off += wofs[w];
          for (int w = 0; w < NW; w++) tot += wofs[w];
        }
        if (pos < Kc) {
          const int j = (int)(k & 0xFFFFFFFFull);
          mem[pos] = (MT)j;
          const uint32_t hs = ((uint32_t)bG[j] << kS) & a.maskL;
          uint32_t ex = M5(MODE) ? hs * Cp : agroup(bG[j], odd, a);
          if (MODE == 4 && a.s4) {   // L12: spread((A - S1) >> 24), S1 = the bucket's share (as the t4 loop)
            const uint32_t S1b = __byte_perm(((bG[j] & (uint32_t)(NBK - 1)) << kS) & a.maskL, 0u, a.ysel) * Cp;
            ex = spread4((ex - S1b) >> 24);
          }
          const uint2 e = make_uint2(ex, bM[j]);
          const uint32_t e2 = M5(MODE) ? hs * a.C2x : 0u;
          if (f) {
            const int sl = off + __popc(bb & ((1u << lane) - 1u));
            sbk[sl] = (uint32_t)(k >> 32);
            sst[sl] = pos;
            if (dd) { E[sl] = e; if (M5(MODE) && !G6) E2[sl] = e2; est[sl] = sl; }
          }
          if (!dd) { E[pos] = e; if (M5(MODE) && !G6) E2[pos] = e2; }   // (MODE 6 never reads E2: M2 = 0)
        }
        __syncthreads();
      }
      nslots = tot;
      if (tid == 0) {
        sst[nslots] = Kc;
        est[nslots] = dd ? nslots : Kc;
      }
      if (!dd)
        for (int i = tid; i < nslots; i += NT) est[i] = sst[i];
      }
      __syncthreads();
    }
      // opt L54 (MODE 6): the pair plan visits the slots by descending entry count (a counting sort; the order
      // inside a count is arbitrary), so a warp's 32 consecutive pairs span slots with similar entry counts and the
      // later-entry loop diverges less. The permutation lives in E2's words (unused in MODE 6). Any order gives the
      // same stored set (and so the same beam): the keys are unique and the store test does not depend on it
      if (G6 && a.ps6) {
        int* const perm = reinterpret_cast<int*>(E2.p);
        if (tid < 128) hist[tid] = 0;
        __syncthreads();
        for (int s = tid; s < nslots; s += NT) atomicAdd(&hist[63 - min(63, est[s + 1] - est[s])], 1);
        __syncthreads();
        if (wid == 0) {   // exclusive scan of the 64 bins (two per lane) into hist[64 ..)
          const int h0 = hist[2 * lane], h1 = hist[2 * lane + 1], s2 = h0 + h1;
          int inc = s2;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(WARP_MASK, inc, o);
            if (lane >= o) inc += y;
          }
          hist[64 + 2 * lane] = inc - s2;
          hist[64 + 2 * lane + 1] = inc - s2 + h0;
        }
        __syncthreads();
        for (int s = tid; s < nslots; s += NT) perm[atomicAdd(&hist[64 + 63 - min(63, est[s + 1] - est[s])], 1)] = s;
        __syncthreads();
      }
    PMARK(0)
    PADD(15, nslots)
#ifdef PMF_INT
    // int32 err = 32 q^2 + Z q (Z = the packed -Y) can be negative: min over q is -Z^2 / 128, so the threshold base
    // is the beam minimum minus that bound (cost - base >= 0, as in the float build). Without it every negative
    // candidate passed any T, the overflow re-target could not shrink the fill, and the sort ran past BUF (j8 14:50Z,
    // caught by CKCHECK).
    int zoff = 0;
#pragma unroll
    for (int v = 0; v < 4; v++) {
      const int z = (int)(int8_t)(Ynh >> (8 * v)) * 256 + (int)((Ynl >> (8 * v)) & 255u);
      zoff += (z * z + 127) >> 7;
    }
    const cost_t Mmin = (f0 ? (cost_t)0 : cfrom(bM[0])) - zoff;
#else
    const cost_t Mmin = f0 ? (cost_t)0 : cfrom(bM[0]);   // the beam is ascending: its first cost is the minimum
#endif
    const long long nitems = f0 ? (1ll << a.LG) : (long long)nslots * R;
    // end constraint (pm_viterbi.cu 11:25): u_{n-1} == en; at step n-1-d (d >= 1, while LG - d kS > 0) the low
    // LG - d kS bits of u must equal en >> (d kS), so the end group stays reachable through the remaining d symbols
    const bool cend_t = en >= 0 && t == n - 1;
    // opt K5 (a.cf0): a step of a constrained-end pass with no end bits to fix (LG - d kS <= 0) has cbits 0,
    // so mode 4's unconstrained-step levers (L27 / L37 / L38: tests cbits == 0) run there too; cmask / cval are the
    // same (0) either way. Off: cbits < 0 there, as before (mode 4's constrained-end pass 2 never took them)
    const int cdd = n - 1 - t, cbr = (en >= 0 && cdd >= 1) ? a.LG - cdd * kS : 0, cbits = a.cf0 ? max(cbr, 0) : cbr;
    const uint32_t cmask = cbits > 0 ? (cbits >= 32 ? 0xFFFFFFFFu : (1u << cbits) - 1u) : 0u;
    const uint32_t cval = cbits > 0 ? ((uint32_t)en >> (cdd * kS)) & cmask : 0u;
    const int rounds = (int)((nitems + ROUND - 1) / ROUND);
    // ---- opt L1 (mode 5, a.p5; float build): exact residue bound. Weight 0's byte depends on s mod 512 and
    // s mod 512 = c mod 512 (the group share is 0 mod 4096), so every candidate (entry k, symbol c) costs at least
    // rn(M_k + tb5[c mod 512]), tb5 = this step's fma chain with weight 0's own d and the smallest |d| of weights
    // 1-3 over all 256 byte values (rn and fmaf(d, d, e) are monotone). A candidate that cannot pass the store test
    // through entry k is not evaluated for k; one that cannot pass for any entry is not evaluated at all. Stored
    // keys, fill, the histogram, nval (counted, not evaluated) and so T, the beam and the parents are those of the
    // unpruned pass.
    const bool P5 = M5(MODE) && a.p5;
    int nval5 = 0;
#ifndef PMF_INT
    if (P5) {
      // the constraint as (cm, cv) on u (valid candidates are counted from it, not from evaluations)
      const uint32_t cm = cend_t ? a.maskG : cmask, cv = cend_t ? ((uint32_t)en & a.maskG) : cval;
      if (tid < 4) sci[40 + tid] = tid < 3 ? 0x7F800000 : 0;
      if (tid == 4) sci[50] = (int)0xFFFFFFFFu;   // L31: min / max bound bits of the step's residues
      if (tid == 5) sci[51] = 0;
      for (int i = tid; i < 2 * NRS; i += NT) hist[i] = 0;   // L31 bin counts / cursors (hist is free here)
      __syncthreads();
      if (tid < 256) {
        const uint32_t q = (uint32_t)tid;
        const float d1 = fmaf(-t256<1>(q << 8, a.K256, a.c256), a.u256, x1);
        const float d2 = fmaf(-t256<2>(q << 16, a.K256, a.c256), a.u256, x2);
        const float d3 = fmaf(-t256<3>(q << 24, a.K256, a.c256), a.u256, x3);
        const unsigned k1 = __reduce_min_sync(WARP_MASK, __float_as_uint(fabsf(d1)));
        const unsigned k2 = __reduce_min_sync(WARP_MASK, __float_as_uint(fabsf(d2)));
        const unsigned k3 = __reduce_min_sync(WARP_MASK, __float_as_uint(fabsf(d3)));
        if (lane == 0) {
          atomicMin((unsigned*)&sci[40], k1);
          atomicMin((unsigned*)&sci[41], k2);
          atomicMin((unsigned*)&sci[42], k3);
        }
      }
      // valid candidates of this step
      int nv = 0;
      if (f0) {
        if (tid == 0) nv = (int)(1u << (a.LG - __popc(cm & a.maskG)));
      } else {
        const int lowc = R >> __popc(cm & (uint32_t)(R - 1));
        for (int sl = tid; sl < nslots; sl += NT)
          nv += ((((sbk[sl] << kS) ^ cv) & cm & ~(uint32_t)(R - 1)) == 0u) ? lowc : 0;
      }
      nv = __reduce_add_sync(WARP_MASK, nv);
      if (lane == 0 && nv) atomicAdd(&sci[43], nv);
      __syncthreads();
      const float dm1 = __uint_as_float((uint32_t)sci[40]), dm2 = __uint_as_float((uint32_t)sci[41]);
      const float dm3 = __uint_as_float((uint32_t)sci[42]);
      // opt L31 (was L19's bitonic sort of the 512 keys, 46 barriers: 9.6 % of the 3-bit pass-2 samples, exp_1
      // ncu): the residues by ascending key (bound bits, r) = bins linear in the bound (monotone), counted, scanned and
      // scattered, then each key ranked inside its bin. The keys are unique, so ro5 is the sorted order exactly
      static_assert(NT >= NRES5, "one residue per thread");
      const bool hr = tid < NRS;
      float b5 = 0.f, e05 = 0.f;
      unsigned long long key5 = 0ull;
      if (hr) {
        const uint32_t r = (uint32_t)tid;
        const uint32_t w = word5<MODE>(r * Cp, r * a.C2x, a);
        const float d0 = fmaf(-t256<0>(w, a.K256, a.c256), a.u256, x0);
        e05 = fmaf(d0, d0, 0.f);   // (L52: weight 0's step of the chain, the symbol's alone in MODE 6)
        b5 = fmaf(dm3, dm3, fmaf(dm2, dm2, fmaf(dm1, dm1, e05)));
        tb5[tid] = b5;
        key5 = ((unsigned long long)__float_as_uint(b5) << 32) | r;
        buf[tid] = key5;
        const unsigned mn = __reduce_min_sync(WARP_MASK, __float_as_uint(b5));
        const unsigned mx = __reduce_max_sync(WARP_MASK, __float_as_uint(b5));
        if (lane == 0) { atomicMin((unsigned*)&sci[50], mn); atomicMax((unsigned*)&sci[51], mx); }
      }
      __syncthreads();
      int bin5 = 0;
      if (hr) {
        const float lo5 = __uint_as_float((uint32_t)sci[50]), hi5 = __uint_as_float((uint32_t)sci[51]);
        const float d5 = b5 - lo5;
        if (hi5 > lo5 && d5 > 0.f) bin5 = min(NRS - 1, (int)(d5 * ((float)NRS / (hi5 - lo5))));
        atomicAdd(&hist[bin5], 1);
      }
      __syncthreads();
      {   // exclusive scan of the bin counts (bin = tid; threads past NRES5 count 0 and write nothing)
        const int c5 = hr ? hist[tid] : 0;
        int inc = c5;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int y = __shfl_up_sync(WARP_MASK, inc, o);
          if (lane >= o) inc += y;
        }
        if (lane == 31) wofs[wid] = inc;
        __syncthreads();
        int off = inc - c5;
        for (int w = 0; w < wid; w++) off += wofs[w];
        if (hr) {
          hist[tid] = off;            // bin starts
          hist[NRS + tid] = off;    // cursors
        }
      }
      __syncthreads();
      int* const lst5 = reinterpret_cast<int*>(buf.p + NRS);   // bin-ordered residues (buf words 512 .. 768)
      if (hr) lst5[atomicAdd(&hist[NRS + bin5], 1)] = tid;
      __syncthreads();
      if (hr) {
        const int lo = hist[bin5], hi = hist[NRS + bin5];
        int rk = lo;
        for (int q = lo; q < hi; q++) rk += buf[lst5[q]] < key5;
        ro5[rk] = tid;
        // opt L52 (MODE 6): weight 0's chain step per symbol in the same bound order, in tb5's unused upper
        // half (MODE 6 uses 256 of its 512 entries): the pairs read it with their symbols instead of recomputing it
        if (G6) tb5[NRS + rk] = e05;
      }
      nval5 = sci[43];
      __syncthreads();
      if (tid == 0) sci[43] = 0;
    }
#endif
    PMARK(16)
    bool pre0 = false;   // HcSelection (mode 4): the first pass's init done before the table's barrier
#ifndef PMF_INT
    // ---- opt L3 (mode 4, a.t4): this step's error of every pair of nibble sums, err4 of the same word
    if (MODE == 4 && a.t4 && !f0) {
      for (int i = tid; i < NTAB4; i += NT) {
        // L3 layout w0 * 64 + w1; L12 layout w1 * 64 + w0 (the same float per cell)
        const uint32_t hi6 = (uint32_t)i >> 6, lo6 = (uint32_t)i & 63u;
        const uint32_t w0 = a.s4 ? lo6 : hi6, w1 = a.s4 ? hi6 : lo6;
        const float v = lo6 <= 60u ? err4(w0 | (w1 << 8) | a.nrot, x0, x1, x2, x3, a.K256, a.u256, a.c256) : 0.f;
        tb4[i] = v;
        if (a.s4 && !CMP) tb4[TB4C + i] = v;   // Enc4 T4: the copy (the same float; the compact layout has one table)
      }
      // the pass loop's per-pass init (the scalars, hist; neither is read since the slot phase's last barrier),
      // done here for pass 0 so that one barrier serves both
      if (tid == 0) { sci[0] = 0; sci[1] = 0; sci[48] = NW; sci[49] = NW; }
      for (int i = tid; i < NB; i += NT) hist[i] = 0;
      pre0 = true;
      __syncthreads();
    }
#endif
    // ---- candidate passes: store every valid candidate with cost - Mmin < T
    const int tq = odd;
    float T = Tq[tq];
    int fill = 0, nval = 0, need = 1;
    float bsc_l = 0.f;   // HcSelection: the last pass's bin scale (its stored keys' histogram)
    // HcOccupancy (CMP): the re-target histogram's origin lo (bins (cost - Mmin - lo) x NB / (T - lo), clamped):
    // after an overflow, the next pass's bins span the edge bin [lo', T') only (after an under-fill, [T_old, T)), so
    // each re-target narrows the range by NB (the plain rule rescales [0, T) and stalls when > BUF - want keys sit in
    // the top bin: the 2 K buffer flagged ring sequences the 4 K one did not). Any lo gives the same stored set at a
    // given T (the bins steer only how T moves; the selection bins over [0, T) as before)
    float lo = 0.f;
    const bool DYN = MODE == 4 && a.dyn4 && !f0;
    // lanes per slot under dynamic claiming LPS = R / CPT (32 at kS 8; 16 at kS 7, where one claim is
    // SPW = 2 consecutive slots, one per half-warp)
    const int LPS = R / CPT, SPW = DYN ? 32 / LPS : 1;
    // opt L37 (mode 4, dynamic claiming, unconstrained step, more slots than warps): the first pass stores the
    // warps' first slots (NW x R candidates <= BUF: never an overflow) under a wide threshold adpw x T, then sets T from
    // their histogram so that the whole pass is expected to store about ftgt x K, drops the stored keys at or above the
    // new T and goes on with it. T only decreases inside the pass, so the stored set is again every valid candidate
    // with cost - Mmin < T (the hist counts exactly the stored keys): the same set as a pass started at that T
    // (kS 7: the warps' first claims, NW x SPW slots)
    const bool ADPs = DYN && a.adp && !cend_t && cbits == 0 && nslots > NW * SPW && NW * SPW * R <= BUF;
    // opt L45 (MODE 6, free first step, a.f06): bytes 0-1 of the word see u mod 2^16 = (b1, c) only (host-checked),
    // so every group u = (b2, b1, c) costs at least rn(0 + bound(b1, c)), bound = the kernel's chain with weights 0-1
    // exact and the floors of weights 2-3. The first T of this step (any value gives the same beam) = the upper edge
    // of the histogram bin over [0, T) where the count of (b1, c) with a passing bound reaches f6p; the passes then
    // enumerate only the (b1, c) whose bound passes (list in nk5 / pf5's bytes, else the plain free enumeration)
    const bool F6 = G6 && f0 && a.f06 && a.p5;
    if (F6) {
      const float dm2 = __uint_as_float((uint32_t)sci[41]), dm3 = __uint_as_float((uint32_t)sci[42]);
      const float bs6 = (float)NB / T;
      for (int i = tid; i < NB; i += NT) hist[i] = 0;
      __syncthreads();
      for (int q = tid; q < 65536; q += NT) {
        const uint32_t s16 = (uint32_t)q;
        const uint32_t w = word5<MODE>(s16 * Cp, s16 * a.C2x, a);
        const float d0 = fmaf(-t256<0>(w, a.K256, a.c256), a.u256, x0);
        const float d1 = fmaf(-t256<1>(w, a.K256, a.c256), a.u256, x1);
        const float dk = cdiff((cost_t)0 + fmaf(dm3, dm3, fmaf(dm2, dm2, fmaf(d1, d1, fmaf(d0, d0, 0.f)))), Mmin);
        if (dk < T) {
          int bin = (int)(dk * bs6);
          bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
          atomicAdd(&hist[bin], 1);
        }
      }
      __syncthreads();
      if (wid == 0) {
        int acc = 0, eb = NB - 1;
        for (int b0 = 0; b0 < NB; b0 += 32) {
          int inc = hist[b0 + lane];
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(WARP_MASK, inc, o);
            if (lane >= o) inc += y;
          }
          const unsigned hit = __ballot_sync(WARP_MASK, acc + inc >= a.f6p);
          if (hit) { eb = b0 + __ffs(hit) - 1; break; }
          acc += __shfl_sync(WARP_MASK, inc, 31);
        }
        if (lane == 0) sci[47] = eb;
      }
      __syncthreads();
      const int eb = sci[47];
      if (eb < NB - 1) T = T * (float)(eb + 1) / NB;
    }
    bool nosp = false;   // L41: the gather was not applicable once in this step: the plain rule for its other passes
    bool gat4 = false;   // K6 (mode 4): the step's keys came from the gather; hist bins exactly them already
    // L41 / L46 helpers (MODE 6 with the spill area; opt K6: mode 4's compact launch too, keys through
    // kget / kput; block-wide calls except edge6): the stored keys are buf[0, min(m, BUF)) and spill[0, m - BUF)
    const unsigned long long* const spl6 =
        (G6 || MODE == 4) && a.spn > 0 ? a.spill + (size_t)spslot * (size_t)a.spn : nullptr;
    // the first bin whose cumulative count reaches want (NB - 1 if none): one warp's L22 scan, every lane gets it
    // (racy = true: during a pass, other warps still add to hist: the counts are read by atomics, each value a lower
    //  bound of the final count; compute-sanitizer racecheck then sees no plain-access hazard)
    auto edge6 = [&](int want6, bool racy) -> int {
      int acc = 0, eb = NB - 1;
      for (int b0 = 0; b0 < NB; b0 += 32) {
        int inc = racy ? atomicAdd(&hist[b0 + lane], 0) : hist[b0 + lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int y = __shfl_up_sync(WARP_MASK, inc, o);
          if (lane >= o) inc += y;
        }
        const unsigned hit = __ballot_sync(WARP_MASK, acc + inc >= want6);
        if (hit) { eb = b0 + __ffs(hit) - 1; break; }
        acc += __shfl_sync(WARP_MASK, inc, 31);
      }
      return eb;
    };
    // hist = the bins (the store test's function at NB / Tn) of the stored keys with cost - Mmin < Tn; their count
    auto recount6 = [&](float Tn, int m) -> int {
      const float bn = (float)NB / Tn;
      for (int i = tid; i < NB; i += NT) hist[i] = 0;
      if (tid == 0) sci[53] = 0;
      __syncthreads();
      int cnt = 0;
      for (int i = tid; i < m; i += NT) {
        const unsigned long long key = i < BUF ? kget(i) : spl6[i - BUF];
        const float dk = cdiff(kcost((uint32_t)(key >> 32)), Mmin);
        if (dk < Tn) {
          int bin = (int)(dk * bn);
          bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
          atomicAdd(&hist[bin], 1);
          cnt++;
        }
      }
      cnt = __reduce_add_sync(WARP_MASK, cnt);
      if (lane == 0 && cnt) atomicAdd(&sci[53], cnt);
      __syncthreads();
      return sci[53];
    };
    // the stored keys with cost - Mmin < Tg gathered into buf[0, count) (their count <= BUF: the caller's recount);
    // buf's own keys go through registers first (BUF <= 8 NT, host-checked); returns the count
    auto gather6 = [&](float Tg, int m) -> int {
      unsigned long long kr[8];
      unsigned km = 0;
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int i = r * NT + tid;
        kr[r] = i < BUF && i < m ? kget(i) : 0ull;
        if (i < BUF && i < m && cdiff(kcost((uint32_t)(kr[r] >> 32)), Mmin) < Tg) km |= 1u << r;
      }
      __syncthreads();
      if (tid == 0) sci[0] = 0;
      __syncthreads();
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const unsigned bb = __ballot_sync(WARP_MASK, (km >> r) & 1u);
        if (bb) {
          int base = 0;
          if (lane == 0) base = atomicAdd(&sci[0], __popc(bb));
          base = __shfl_sync(WARP_MASK, base, 0);
          if ((km >> r) & 1u) kput(base + __popc(bb & ((1u << lane) - 1u)), kr[r]);
        }
      }
      for (int i0 = BUF; i0 < m; i0 += NT) {
        const int i = i0 + tid;
        const unsigned long long key = i < m ? spl6[i - BUF] : 0ull;
        const bool kp = i < m && cdiff(kcost((uint32_t)(key >> 32)), Mmin) < Tg;
        const unsigned bb = __ballot_sync(WARP_MASK, kp);
        if (bb) {
          int base = 0;
          if (lane == 0) base = atomicAdd(&sci[0], __popc(bb));
          base = __shfl_sync(WARP_MASK, base, 0);
          if (kp) kput(base + __popc(bb & ((1u << lane) - 1u)), key);
        }
      }
      __syncthreads();
      return sci[0];
    };
    for (int pass = 0; pass < 24; pass++) {
      const bool ADP = ADPs && pass == 0;
      if (ADP) T *= a.adpw;
      // opt L20: the histogram bin of a stored key = (int)(rn(cost - Mmin) * (NB / T)) (was a division by T): any
      // monotone binning serves the overflow re-target and the L6 selection, which uses this same function
      float bsc = CMP ? (float)NB / (T - lo) : (float)NB / T;
      int nxt4 = 0;   // Enc4 T5 (dynamic claiming): lane 0's slot for the warp's next round, claimed one round ahead
      PCOUNT(6)
      if (pass > 0 || !pre0) {
        if (tid == 0) { sci[0] = 0; sci[1] = 0; sci[48] = NW; sci[49] = NW; }
        // L46: the pass's working threshold (only lowered during the pass) and the stored count of its next re-target
        if (G6 && a.lt6 && tid == 0) { sci[56] = __float_as_int(T); sci[57] = a.tg0; }
        for (int i = tid; i < NB; i += NT) hist[i] = 0;
        __syncthreads();
      }
#ifndef PMF_INT
      if (P5) {
        // L45: the (b1, c) of the free first step whose two-weight bound passes T, as u16 (b1 << 8 | c) in nk5 / pf5's
        // bytes; more than fit: the plain free enumeration below (the same stored set either way)
        bool f6l = false;
        int nl6 = 0;
        uint16_t* const l6 = reinterpret_cast<uint16_t*>(smem + ly.nk5);
        if (F6) {
          const int cap = (ly.tb4 - ly.nk5) / 2;
          const float dm2 = __uint_as_float((uint32_t)sci[41]), dm3 = __uint_as_float((uint32_t)sci[42]);
          if (tid == 0) sci[55] = 0;
          __syncthreads();
          for (int q = tid; q < 65536; q += NT) {
            const uint32_t s16 = (uint32_t)q;
            const uint32_t w = word5<MODE>(s16 * Cp, s16 * a.C2x, a);
            const float d0 = fmaf(-t256<0>(w, a.K256, a.c256), a.u256, x0);
            const float d1 = fmaf(-t256<1>(w, a.K256, a.c256), a.u256, x1);
            const bool ps = cdiff((cost_t)0 + fmaf(dm3, dm3, fmaf(dm2, dm2, fmaf(d1, d1, fmaf(d0, d0, 0.f)))), Mmin) < T;
            const unsigned bb = __ballot_sync(WARP_MASK, ps);
            if (bb) {
              int base = 0;
              if (lane == 0) base = atomicAdd(&sci[55], __popc(bb));
              base = __shfl_sync(WARP_MASK, base, 0);
              const int idx = base + __popc(bb & ((1u << lane) - 1u));
              if (ps && idx < cap) l6[idx] = (uint16_t)s16;
            }
          }
          __syncthreads();
          nl6 = sci[55];
          f6l = nl6 <= cap;
        }
        // the pair plan at threshold Tp (block-wide): per entry the octets / residues whose bound passes, the pair
        // prefix over slots; returns the pair count
        auto plan5 = [&](float Tp) -> int {
        // residues passing per entry (a prefix of ro5: the bound grows with tb5 and with M), pairs per slot.
        // opt L53 (MODE 6 with L40): only the slots' first entries (the plan and the pairs' first-entry test
        // read nothing else: L40's entry bound implies L1's for the later entries)
        const bool FE = G6 && !f0 && a.h6 && a.h5;
        const int ne = f0 ? 1 : FE ? nslots : (int)est[nslots];
        for (int q = tid; q < ne; q += NT) {
          const int k = FE ? est[q] : q;
          const float M = f0 ? 0.f : cfrom(E[k].y);
          int lo = 0, hi = (G6 && !f0) ? NRS / CPT : NRS;   // largest prefix length whose last bound passes
          while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (cdiff(M + tb5[ro5[(G6 && !f0) ? CPT * (mid - 1) : mid - 1]], Mmin) < Tp) lo = mid; else hi = mid - 1;
          }
          nk5[k] = lo;
        }
        __syncthreads();
        // exclusive prefix over slots of pairs (slot, residue) = the first entry's count (free start: 256 chunks of
        // 8 groups per residue: u = r + 512 (8 m + i))
        const int nsl = f0 ? 1 : nslots;
        const int per = (nsl + NT - 1) / NT, s0 = tid * per, s1 = min(nsl, s0 + per);
        int loc = 0;
        // (L54: in MODE 6 the plan's slot index s is the permuted one: slot perm[s])
        const int* const perm6 = reinterpret_cast<const int*>(E2.p);
        auto sof = [&](int s) -> int { return (G6 && a.ps6 && !f0) ? perm6[s] : s; };
        for (int s = s0; s < s1; s++) loc += f0 ? nk5[0] * ((int)(1u << a.LG) / (NRS * CPT)) : nk5[est[sof(s)]];
        int inc = loc;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int y = __shfl_up_sync(WARP_MASK, inc, o);
          if (lane >= o) inc += y;
        }
        if (lane == 31) wofs[wid] = inc;
        __syncthreads();
        int off = inc - loc;
        for (int w = 0; w < wid; w++) off += wofs[w];
        for (int s = s0; s < s1; s++) {
          pf5[s] = off;
          off += f0 ? nk5[0] * ((int)(1u << a.LG) / (NRS * CPT)) : nk5[est[sof(s)]];
        }
        if (tid == NT - 1) pf5[nsl] = off;
        __syncthreads();
        return pf5[nsl];
        };
        const int npairs = f6l ? nl6 * 32 : plan5(T);   // L45: (b1, c) x 32 octets of b2
        PADD(10, npairs)
        PMARK(17)
        // opt L25: with a.dyn5 the warps claim chunks of 32 consecutive pairs (first their own, then a block
        // counter) instead of pair = round x NT + thread: the pairs' work differs (entries per slot, the L11 lists), so
        // the static split left warps idle at the pass barrier (6 % of the 3-bit samples, j10). Each chunk once
        const int prounds = (npairs + NT - 1) / NT, nchunks = (npairs + 31) / 32;
        int nxt5 = 0;   // L49 (MODE 6): lane 0's chunk for the warp's next round, claimed one round ahead
        for (int rd = 0;; rd++) {
          int ch;
          if (a.dyn5) {
            if (rd == 0) ch = wid;
            else if (G6) ch = __shfl_sync(WARP_MASK, nxt5, 0);
            else {
              int v = 0;
              if (lane == 0) v = atomicAdd(&sci[49], 1);
              ch = __shfl_sync(WARP_MASK, v, 0);
            }
            if (ch >= nchunks) break;
            // opt L49 (MODE 6): the next round's chunk is claimed now, so the atomic's latency overlaps this
            // round's work; a claimed chunk below nchunks is always processed (the loop leaves only on one past it)
            if (G6 && lane == 0) nxt5 = atomicAdd(&sci[49], 1);
          } else {
            if (rd >= prounds) break;
            ch = rd * NW + wid;
          }
          const int p = ch * 32 + lane;
          // L46: the working threshold Tw (read once per chunk; T at the pass start, then only lowered: Tw >= the
          // final threshold, so every candidate below the final one is stored as in a pass started at it)
          float Tw = T;
          if (G6 && a.lt6) {
            int v = 0;
            if (lane == 0) v = atomicAdd(&sci[56], 0);   // (an atomic read: other warps may lower it meanwhile)
            Tw = __int_as_float(__shfl_sync(WARP_MASK, v, 0));
          }
          const bool act = p < npairs;
          cost_t best[CPT];
          uint32_t uu[CPT];
#pragma unroll
          for (int i = 0; i < CPT; i++) best[i] = CINF;
          if (f0 && f6l) {
            // L45: pair p = (list entry p / 32, octet p mod 32 of b2): u = (b2 << 16) | (b1 << 8) | c, the free cost
            const uint32_t s16 = act ? (uint32_t)l6[p >> 5] : 0u, o8 = (uint32_t)(p & 31) * CPT;
#pragma unroll
            for (int i = 0; i < CPT; i++) {
              uu[i] = ((o8 + (uint32_t)i) << 16) | s16;
              if (act) best[i] = CK_COST(word5<MODE>(uu[i] * Cp, uu[i] * a.C2x, a), (cost_t)0);
            }
          } else if (f0) {
            const int mpr = (int)(1u << a.LG) / (NRS * CPT);   // chunks of 8 groups per residue
            const int pos = act ? p / mpr : 0, mc = act ? p % mpr : 0;
            const uint32_t r = (uint32_t)ro5[pos];
#pragma unroll
            for (int i = 0; i < CPT; i++) {
              uu[i] = r + (uint32_t)NRS * (uint32_t)(mc * CPT + i);
              if (act) best[i] = CK_COST(word5<MODE>(uu[i] * Cp, uu[i] * a.C2x, a), (cost_t)0);
            }
          } else if (a.w5) {
            // opt L11: per (pair, symbol) the two-weight bound rn(M + b), b = the kernel's chain with weights 0
            // and 1 exact (bytes 0-1 of s mod 2^17: the bucket's low 5 bits and the symbol) and the floors of weights 2
            // and 3. Symbols whose bound through the slot's first entry fails are not evaluated; the rest go to a
            // per-warp list evaluated densely (stopping at the first entry whose bound fails) and stored here; the
            // common store test below sees +inf only (valid candidates are counted analytically: nval5).
            const int sl = pair_slot(pf5, nslots, p, ch * 32, act, npairs);
            const int pos = act ? p - pf5[sl] : 0;
            const uint32_t r = (uint32_t)ro5[pos], bk = act ? sbk[sl] : 0u;
            const float dm1 = __uint_as_float((uint32_t)sci[40]), dm2 = __uint_as_float((uint32_t)sci[41]);
            const float dm3 = __uint_as_float((uint32_t)sci[42]);
            const cost_t M0 = act ? cfrom(E[est[sl]].y) : (cost_t)0;
            unsigned char* wl = wl4.p + wid * 384;
            int nit = 0;
#pragma unroll
            for (int i = 0; i < CPT; i++) {
              const uint32_t c = r + (uint32_t)NRES5 * (uint32_t)i, u = (bk << kS) | c;
              const uint32_t s17 = ((bk & 31u) << kS) | c;
              const uint32_t w = word5<MODE>(s17 * Cp, s17 * a.C2x, a);
              const float d0 = fmaf(-t256<0>(w, a.K256, a.c256), a.u256, x0);
              const float d1 = fmaf(-t256<1>(w, a.K256, a.c256), a.u256, x1);
              const float bnd = fmaf(dm3, dm3, fmaf(dm2, dm2, fmaf(d1, d1, fmaf(d0, d0, 0.f))));
              bool need = act && cdiff(M0 + bnd, Mmin) < T;
              if (cend_t && u != (uint32_t)en) need = false;
              if (cbits > 0 && (u & cmask) != cval) need = false;
              const unsigned bb = __ballot_sync(WARP_MASK, need);
              if (need) wl[nit + __popc(bb & ((1u << lane) - 1u))] = (unsigned char)(lane * CPT + i);
              nit += __popc(bb);
              uu[i] = u;
            }
            __syncwarp();
            for (int q0 = 0; q0 < nit; q0 += 32) {
              const int q = q0 + lane;
              const bool has = q < nit;
              const int item = has ? (int)wl[q] : 0;
              const int src = item / CPT, ii = item % CPT;
              const int ssl = __shfl_sync(WARP_MASK, sl, src), spos = __shfl_sync(WARP_MASK, pos, src);
              const uint32_t sr = (uint32_t)__shfl_sync(WARP_MASK, (int)r, src);
              const uint32_t sbkk = has ? sbk[ssl] : 0u;
              const uint32_t c = sr + (uint32_t)NRES5 * (uint32_t)ii, u = (sbkk << kS) | c;
              const uint32_t s17 = ((sbkk & 31u) << kS) | c;
              const uint32_t w = word5<MODE>(s17 * Cp, s17 * a.C2x, a);
              const float d0 = fmaf(-t256<0>(w, a.K256, a.c256), a.u256, x0);
              const float d1 = fmaf(-t256<1>(w, a.K256, a.c256), a.u256, x1);
              const float e01 = fmaf(d1, d1, fmaf(d0, d0, 0.f));   // L16: weights 0-1, the same for every entry
              const float bnd = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
              const uint32_t Bc1 = c * Cp, Bd1 = c * a.C2x;
              cost_t bst = CINF;
              if (a.fl5) {
                // opt L28: the entries a candidate evaluates are a prefix of its slot (M ascending: both stop
                // tests are monotone), found by a binary search; the warp's (candidate, entry) pairs are then spread
                // over all 32 lanes and each candidate's minimum is taken by a shared atomicMin of the cost bits
                // (costs >= 0; the minimum of a set does not depend on the order): the same bst as the loop below
                const int k0 = has ? est[ssl] : 0;
                int lo = k0, hi = has ? est[ssl + 1] : 0;   // first k in [k0, hi) that fails (hi if none)
                while (lo < hi) {
                  const int mid = (lo + hi) >> 1;
                  if (spos < nk5[mid] && cdiff(cfrom(E[mid].y) + bnd, Mmin) < T) lo = mid + 1; else hi = mid;
                }
                const int nq = lo - k0;
                int inc = nq;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                  const int y = __shfl_up_sync(WARP_MASK, inc, o);
                  if (lane >= o) inc += y;
                }
                const int W = __shfl_sync(WARP_MASK, inc, 31);
                unsigned* bw = reinterpret_cast<unsigned*>(wl + 256);   // 32 per-candidate minima of this warp
                bw[lane] = 0x7F800000u;
                __syncwarp();
                for (int f0 = 0; f0 < W; f0 += 32) {
                  const int f = f0 + lane;
                  int ql = 0, qh = 31;   // candidate of work unit f: the first lane whose inclusive count exceeds f
#pragma unroll
                  for (int s = 0; s < 5; s++) {
                    const int mid = (ql + qh) >> 1;
                    if (__shfl_sync(WARP_MASK, inc, mid) > f) qh = mid; else ql = mid + 1;
                  }
                  const int qq = f < W ? ql : 0;
                  const int kq = __shfl_sync(WARP_MASK, k0 - (inc - nq), qq) + f;   // k0 + (f - exclusive count)
                  const uint32_t Bcq = (uint32_t)__shfl_sync(WARP_MASK, (int)Bc1, qq);
                  const uint32_t Bdq = (uint32_t)__shfl_sync(WARP_MASK, (int)Bd1, qq);
                  const float eq = __shfl_sync(WARP_MASK, e01, qq);
                  if (f < W) {
                    const uint2 am = E[kq];
                    const cost_t M = cfrom(am.y);
                    const uint32_t wk = word5<MODE>(am.x + Bcq, E2[kq] + Bdq, a);
                    const float cst = a.h5 ? M + err23(wk, eq, x2, x3, a.K256, a.u256) : CK_COST(wk, M);
                    atomicMin(&bw[qq], __float_as_uint(cst));
                    EVADD(1)
                  }
                }
                __syncwarp();
                bst = has ? __uint_as_float(bw[lane]) : CINF;
                __syncwarp();
              } else if (has) {
                for (int k = est[ssl]; k < est[ssl + 1] && spos < nk5[k]; k++) {
                  const uint2 am = E[k];
                  const cost_t M = cfrom(am.y);
                  if (!(cdiff(M + bnd, Mmin) < T)) break;
                  const uint32_t wk = word5<MODE>(am.x + Bc1, E2[k] + Bd1, a);
                  bst = cmin(bst, a.h5 ? M + err23(wk, e01, x2, x3, a.K256, a.u256) : CK_COST(wk, M));
                  EVADD(1)
                }
              }
              const bool below = has && cdiff(bst, Mmin) < T;
              const unsigned bb = __ballot_sync(WARP_MASK, below);
              if (bb) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&sci[0], __popc(bb));
                base = __shfl_sync(WARP_MASK, base, 0);
                if (below) {
                  const int idx = base + __popc(bb & ((1u << lane) - 1u));
                  int bin = (int)(cdiff(bst, Mmin) * bsc);
                  bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
                  atomicAdd(&hist[bin], 1);
                  if (idx < BUF) buf[idx] = ((unsigned long long)ckey(bst) << 32) | u;
                }
              }
            }
            __syncwarp();
          } else {
            const int vs = pair_slot<G6>(pf5, nslots, p, ch * 32, act, npairs);   // the plan's slot index
            const int sl = (G6 && a.ps6) ? (act ? reinterpret_cast<const int*>(E2.p)[vs] : 0) : vs;   // L54: the slot
            const int pos = act ? p - pf5[vs] : 0;
            const uint32_t r = G6 ? 0u : (uint32_t)ro5[pos], bk = act ? sbk[sl] : 0u;
            uint32_t Bc[CPT], Bd[CPT];
            float e01[CPT], e0s[CPT];
            if constexpr (G6) {
              // opt L52: the octet's 8 symbols and their weight-0 chain steps by two 16-byte loads each
              const int4* const rp = reinterpret_cast<const int4*>(ro5.p + CPT * pos);
              const float4* const ep = reinterpret_cast<const float4*>(tb5.p + NRS + CPT * pos);
              const int4 c0 = rp[0], c1 = rp[1];
              const float4 f0v = ep[0], f1v = ep[1];
              const int cs[CPT] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
              e0s[0] = f0v.x; e0s[1] = f0v.y; e0s[2] = f0v.z; e0s[3] = f0v.w;
              e0s[4] = f1v.x; e0s[5] = f1v.y; e0s[6] = f1v.z; e0s[7] = f1v.w;
#pragma unroll
              for (int i = 0; i < CPT; i++) {
                const uint32_t c = (uint32_t)cs[i];
                uu[i] = (bk << kS) | c;
                Bc[i] = c * Cp;
                Bd[i] = 0u;
              }
            } else {
#pragma unroll
            for (int i = 0; i < CPT; i++) {
              const uint32_t c = r + (uint32_t)NRES5 * (uint32_t)i;
              uu[i] = (bk << kS) | c;
              Bc[i] = c * Cp;
              Bd[i] = c * a.C2x;
            }
            }
            const int e0 = act ? est[sl] : 0, e1 = act ? est[sl + 1] : 0;
            int k = e0;
            if (G6 && a.h6 && a.h5) {
              // opt L40 (MODE 6, kS 8, M2 = 0): byte v of the word sees s mod 2^(8 v + 8), so weights 0-2 see
              // s mod 2^24 = (bucket, symbol): the same for every entry of a slot. The first entry's chain up to weight
              // 2 (e012) is reused; per entry only weight 3 (the same operations: err4 split after its third step).
              // An entry is evaluated only while some symbol's bound rn(M + rn(dm3^2 + e012)) passes the store test
              // (M ascending in the slot: once all fail, they fail for every later entry; a skipped cost is >= its
              // bound, so it can neither be stored nor be a stored candidate's minimum)
              float e012[CPT], lbm = QINF;
              // (L46: the pair's L1 bound against the working threshold too: after a lowering most pairs planned at
              // the pass start fail it; then none of the slot's entries is evaluated for this pair)
              // (with an end constraint an octet without a valid symbol is skipped: none of its
              // candidates can be stored)
              bool vok = true;
              if (cend_t || cbits > 0) {
                const uint32_t cmk = cend_t ? 0xFFFFFFFFu : cmask, cvk = cend_t ? (uint32_t)en : cval;
                vok = false;
#pragma unroll
                for (int i = 0; i < CPT; i++) vok |= (uu[i] & cmk) == cvk;
              }
              if (k < e1 && vok && pos < nk5[k] &&
                  (!a.lt6 || cdiff(cfrom(E[k].y) + tb5[ro5[CPT * pos]], Mmin) < Tw)) {
                const uint2 am = E[k];
                const cost_t M = cfrom(am.y);
                const float dm3 = __uint_as_float((uint32_t)sci[42]);
                lbm = QINF;
#pragma unroll
                for (int i = 0; i < CPT; i++) {
                  const uint32_t w = word5<MODE>(am.x + Bc[i], 0u, a);
                  // (L52: weight 0's step from the table, the same float as err01's first step)
                  const float d1 = fmaf(-t256<1>(w, a.K256, a.c256), a.u256, x1);
                  const float e2 = fmaf(d1, d1, e0s[i]);
                  const float d2 = fmaf(-t256m<2>(w, a.K256), a.u256, x2);
                  e012[i] = fmaf(d2, d2, e2);
                  const float d3 = fmaf(-t256m<3>(w, a.K256), a.u256, x3);
                  best[i] = M + fmaf(d3, d3, e012[i]);
                  // opt L57: the entry bound's smallest summand over the 8 symbols (rn(M + .) and cdiff are
                  // monotone, so rn(M + min) passes exactly when some symbol's rn(M + lb) passes)
                  lbm = fminf(lbm, fmaf(dm3, dm3, e012[i]));
                }
                EVADD(CPT)
                k++;
              } else k = e1;
              for (; k < e1; k++) {   // (L53: the entry bound below implies L1's test of this octet)
                const uint2 am = E[k];
                const cost_t M = cfrom(am.y);
                if (!(cdiff(M + lbm, Mmin) < Tw)) break;   // (L57: no symbol's bound passes: none for later entries)
#pragma unroll
                for (int i = 0; i < CPT; i++) {
                  const uint32_t w = word5<MODE>(am.x + Bc[i], 0u, a);
                  const float d3 = fmaf(-t256m<3>(w, a.K256), a.u256, x3);
                  best[i] = cmin(best[i], M + fmaf(d3, d3, e012[i]));
                }
                EVADD(CPT)
                EV2(4, CPT)
              }
            } else {
            if (a.h5 && k < e1 && pos < nk5[k]) {
              // L16: weights 0-1 see s mod 2^17 = (bucket mod 32, c) only, the same for every entry of the slot: taken
              // from the first entry's word, reused for the others
              const uint2 am = E[k];
              const uint32_t a2 = E2[k];
              const cost_t M = cfrom(am.y);
#pragma unroll
              for (int i = 0; i < CPT; i++) {
                const uint32_t w = word5<MODE>(am.x + Bc[i], a2 + Bd[i], a);
                e01[i] = err01(w, x0, x1, a.K256, a.u256, a.c256);
                best[i] = cmin(best[i], M + err23(w, e01[i], x2, x3, a.K256, a.u256));
#ifdef CKPROF
                if (G6) {
                  const float dm2 = __uint_as_float((uint32_t)sci[41]), dm3 = __uint_as_float((uint32_t)sci[42]);
                  const float d2 = fmaf(-t256m<2>(w, a.K256), a.u256, x2);
                  EV2(0, 1)
                  EV2(1, cdiff(M + fmaf(dm3, dm3, fmaf(dm2, dm2, e01[i])), Mmin) < T)
                  EV2(2, cdiff(M + fmaf(dm3, dm3, fmaf(d2, d2, e01[i])), Mmin) < T)
                  EV2(3, cdiff(best[i], Mmin) < T)
                }
#endif
              }
              EVADD(CPT)
              k++;
            }
            for (; k < e1 && pos < nk5[k]; k++) {
              const uint2 am = E[k];
              const uint32_t a2 = E2[k];
              const cost_t M = cfrom(am.y);
              if (a.h5) {
#pragma unroll
                for (int i = 0; i < CPT; i++)
                  best[i] = cmin(best[i], M + err23(word5<MODE>(am.x + Bc[i], a2 + Bd[i], a), e01[i], x2, x3, a.K256,
                                                     a.u256));
              } else {
#pragma unroll
                for (int i = 0; i < CPT; i++) best[i] = cmin(best[i], CK_COST(word5<MODE>(am.x + Bc[i], a2 + Bd[i], a), M));
              }
              EVADD(CPT)
              EV2(4, CPT)
            }
            }
          }
          // opt L36: the store test without the per-candidate constraint tests when the step has none (uniform:
          // only the last steps of an end-constrained pass have one). act and best < +inf are implied by the threshold
          // test: an inactive or unevaluated candidate keeps best = +inf, and +inf - Mmin < T is false
          unsigned bmask = 0;
          if (cend_t || cbits > 0) {
            const uint32_t cmk = cend_t ? 0xFFFFFFFFu : cmask, cvk = cend_t ? (uint32_t)en : cval;
#pragma unroll
            for (int i = 0; i < CPT; i++)
              bmask |= ((uu[i] & cmk) == cvk && cdiff(best[i], Mmin) < Tw) ? (1u << i) : 0u;
          } else {
#pragma unroll
            for (int i = 0; i < CPT; i++) bmask |= cdiff(best[i], Mmin) < Tw ? (1u << i) : 0u;
          }
          if (__any_sync(WARP_MASK, bmask != 0u)) {
            // opt L29 (as in the generic pass below): one shared atomic per warp and round
            unsigned bbs[CPT];
            int tot = 0;
#pragma unroll
            for (int i = 0; i < CPT; i++) {
              bbs[i] = __ballot_sync(WARP_MASK, (bmask >> i) & 1u);
              tot += __popc(bbs[i]);
            }
            int base = 0;
            if (lane == 0) base = atomicAdd(&sci[0], tot);
            base = __shfl_sync(WARP_MASK, base, 0);
            // opt L46 (MODE 6 with the spill area): the warp whose stored keys cross the trigger count lowers the
            // working threshold to the upper edge (+1 bin) of the bin where the keys stored so far reach want: at least
            // want stored keys lie below it (hist counts only grow, so a racy read undercounts), so the final count
            // stays >= want >= need; the pass end gathers the keys below the final threshold (as a pass started there)
            if (G6 && a.lt6) {
              int trg = 0;
              if (lane == 0) trg = atomicAdd(&sci[57], 0);
              trg = __shfl_sync(WARP_MASK, trg, 0);
              if (base < trg && base + tot >= trg) {
                const int eb = edge6(K + K / 2 < BUF ? K + K / 2 : K, true);
                if (lane == 0) {
                  if (eb + 2 < NB) atomicMin(&sci[56], __float_as_int(T * (float)(eb + 2) / NB));
                  atomicExch(&sci[57], base + tot + a.tgs);
                }
              }
            }
#pragma unroll
            for (int i = 0; i < CPT; i++) {
              if ((bmask >> i) & 1u) {
                const int idx = base + __popc(bbs[i] & ((1u << lane) - 1u));
                int bin = (int)(cdiff(best[i], Mmin) * bsc);
                bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
                atomicAdd(&hist[bin], 1);
                if (idx < BUF) buf[idx] = ((unsigned long long)ckey(best[i]) << 32) | uu[i];
                else if (G6 && idx - BUF < a.spn)   // L41: past the buffer into the block's spill area
                  a.spill[(size_t)spslot * (size_t)a.spn + (size_t)(idx - BUF)] = ((unsigned long long)ckey(best[i]) << 32) | uu[i];
              }
              base += __popc(bbs[i]);
            }
          }
        }
        if (tid == 0) sci[1] = nval5;
        PMARK(18)
      } else
#endif
      for (int rd = 0;; rd++) {
        // opt L24 (mode 4, one warp per slot): the warps claim slots dynamically (first its own, then a block
        // counter) instead of slot = round x 16 + warp: the slots' entry counts differ (1 .. 20+), so the static split
        // left warps idle at the pass's barrier (6 % of the 4-bit samples, j10). Every slot is claimed exactly once
        int sld = 0;
        if (DYN) {
          if (rd == 0) sld = wid;
          else {
            if (ADP && rd == 1) {
              // opt L37: every warp has stored its first slot (nslots > NW: none left the loop at round 0)
              // HcSelection (mode 4): the store test no longer bins its keys (hist holds only the keys that did not
              // fit the buffer: none here, the chunk always fits), so the chunk's histogram is built here from its
              // keys, with the same bin function, before the edge-bin scan
              __syncthreads();
              const int f1 = sci[0];
              unsigned long long kr[CPT];   // the chunk's keys (f1 <= NW x R = CPT x NT)
#pragma unroll
              for (int i = 0; i < CPT; i++) {
                const int p = i * NT + tid;
                kr[i] = p < f1 ? kget(p) : 0ull;
                if (p < f1) {
                  int bin = (int)(cdiff(kcost((uint32_t)(kr[i] >> 32)), Mmin) * bsc);
                  bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
                  atomicAdd(&hist[bin], 1);
                }
              }
              __syncthreads();
              {
                // edge bin: first bin whose cumulative count reaches the chunk's share of ftgt x K. HcSelection: by a
                // block-wide scan (two bins per thread, NB == 2 NT; was one warp's serial scan of up to NB / 32 rounds
                // while the others waited): the bin whose inclusive count reaches want1 with its exclusive count
                // below it (or bin 0) is that first bin, else NB. Each thread then clears its own two bins (read by it
                // alone), so the reset needs no barrier of its own
                const int want1 = (int)ceilf(a.ftgt * (float)K * (float)(NW * SPW) / (float)nslots);
                const int h0 = hist[2 * tid], h1 = hist[2 * tid + 1], s = h0 + h1;
                int inc = s;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                  const int y = __shfl_up_sync(WARP_MASK, inc, o);
                  if (lane >= o) inc += y;
                }
                if (lane == 31) wofs[wid] = inc;
                if (tid == 0) sci[47] = NB;
                __syncthreads();
                const int ex = inc - s + __reduce_add_sync(WARP_MASK, lane < wid ? wofs[lane] : 0);
                if ((tid == 0 || ex < want1) && ex + h0 >= want1) sci[47] = 2 * tid;
                else if (ex + h0 < want1 && ex + s >= want1) sci[47] = 2 * tid + 1;
                hist[2 * tid] = 0;
                hist[2 * tid + 1] = 0;
                if (tid == 0) sci[0] = 0;
              }

              __syncthreads();
              const int eb = sci[47];
              if (eb < NB) T = T * (float)(eb + 1) / NB;
              bsc = (float)NB / T;
#pragma unroll
              for (int i = 0; i < CPT; i++) {
                const bool kp = i * NT + tid < f1 && cdiff(kcost((uint32_t)(kr[i] >> 32)), Mmin) < T;
                const unsigned bb = __ballot_sync(WARP_MASK, kp);
                if (bb) {
                  int base = 0;
                  if (lane == 0) base = atomicAdd(&sci[0], __popc(bb));
                  base = __shfl_sync(WARP_MASK, base, 0);
                  if (kp) {
                    kput(base + __popc(bb & ((1u << lane) - 1u)), kr[i]);
                  }
                }
              }
            }
            sld = __shfl_sync(WARP_MASK, nxt4, 0);
          }
          if (sld * SPW >= nslots) break;
          // Enc4 T5: the next round's slot is claimed now, so the shared atomic's latency overlaps this slot's work
          // (the same counter, each slot still claimed exactly once; a warp's last claim is >= nslots)
          if (lane == 0) nxt4 = atomicAdd(&sci[48], 1);
        } else if (rd >= rounds) {
          break;
        }
        cost_t best[CPT];
        uint32_t uu[CPT];
        // ('s per-candidate in-range flags are implied by best: an out-of-range or unevaluated candidate keeps
        // +inf, and the store tests require best < +inf)
        if (f0) {
#pragma unroll
          for (int i = 0; i < CPT; i++) {
            const long long it = (long long)rd * ROUND + i * NT + tid;
            const bool inr = it < nitems;
            uu[i] = (uint32_t)it;
            // free start: state s = u (top kS bits zero), the value of that very state (even first step)
            const uint32_t w = M5(MODE) ? word5<MODE>(uu[i] * Cp, uu[i] * a.C2x, a)
                                         : shape<MODE>((MODE == 3 ? (uu[i] | (uu[i] << 24)) : MODE == 4 ? __byte_perm(uu[i], 0u, a.ysel)
                                                        : (uu[i] & a.em)) * a.C0, rot, a.XR, a.nrot, a.nm);
            best[i] = inr ? CK_COST(w, (cost_t)0) : CINF;
          }
        } else {
          int sl;
          uint32_t cc[CPT];
          if (R >= ROUND) {
            const int rps = R / ROUND;
            sl = rd / rps;
#pragma unroll
            for (int i = 0; i < CPT; i++) cc[i] = (uint32_t)((rd % rps) * ROUND + i * NT + tid);
          } else if (DYN) {
            // Enc4 T1: lane l takes the symbols (l << 1) | (i & 1) | (i >> 1) << 6 (was l + 32 i): the same R = 256
            // symbols per slot, each once (the stored set, the counts and the histogram do not depend on which lane
            // evaluates a symbol). Its 32 cells per table load fall into more distinct shared-memory banks (offline
            // model of the replay code's lanes: 2.65 against 2.92 wavefronts per table load). kS 7 :
            // half-warp h takes slot SPW sld + h, its lane l' = l mod 16 the symbols (l' << 1) | (i & 1) | (i >> 1) << 5
            sl = sld * SPW + lane / LPS;
#pragma unroll
            for (int i = 0; i < CPT; i++)
              cc[i] = ((uint32_t)(lane % LPS) << 1) | (uint32_t)(i & 1) | ((uint32_t)(i >> 1) * (uint32_t)(2 * LPS));
          } else {
            const int tps = R / CPT;
            sl = rd * (ROUND / R) + tid / tps;
#pragma unroll
            for (int i = 0; i < CPT; i++) cc[i] = (uint32_t)(tid % tps + i * tps);
          }
          const bool ok = sl < nslots;
          const uint32_t bk = ok ? sbk[sl] : 0u;
          // the symbols' shares of the product (bsym) and of mode 5's second product, taken where a branch needs them
          auto Bc = [&](int i) { return bsym<MODE>(cc[i], Cp, a.ysel); };
          auto Bd = [&](int i) { return M5(MODE) ? cc[i] * a.C2x : 0u; };
#pragma unroll
          for (int i = 0; i < CPT; i++) uu[i] = (bk << kS) | cc[i];
          // each branch below starts best at +inf (Enc4 T3: the L12 branch with its first entry)
          const int e0 = ok ? est[sl] : 0, e1 = ok ? est[sl + 1] : 0;
          // opt L61 (mode 4 with the L3 table, a.mb4): a slot's entries are in ascending beam cost M and every
          // table value is >= 0 (a sum of squares), so rn(M + v) >= M: once cdiff(M, Mmin) fails T no later entry's
          // candidate can pass the store test (nor be a passing candidate's minimum). The first entry is always
          // evaluated (every valid candidate keeps a finite cost for the valid counts); ke = the entries evaluated
          const bool mb = MODE == 4 && a.mb4;
          int ke = e1;
          if (rot) {
#pragma unroll
            for (int i = 0; i < CPT; i++) best[i] = CINF;
            for (int k = e0; k < e1; k++) {
              const uint2 am = E[k];
              const cost_t M = cfrom(am.y);
#pragma unroll
              for (int i = 0; i < CPT; i++)
                best[i] = cmin(best[i], CK_COST(shape<MODE>(am.x + Bc(i), true, a.XR, a.nrot, a.nm), M));
            }
          }
#ifndef PMF_INT
          else if (MODE == 4 && a.s4) {
            // opt L12: L3's cell by one add, one and, one shift-add (A32::s4); E[k].x = spread(hk)
            uint32_t pk[CPT];
            auto cell = [&](int i, uint32_t ex) { const uint32_t s = pk[i] + ex; return tb4[(int)((s & 0x3CFu) + (s >> 12))]; };
            if (DYN && a.ln4) {
              // Enc4 T2: the same pk with fewer instructions. P = S1 + Bc_i = PRMT((bk << kS) | c_i) * Cp (byte moves
              // are linear on disjoint bit fields; A32::ln4: no sign-replicating selector), c_i = (l' << 1) |
              // (i & 1) | (i >> 1) 2 LPS (l' = lane mod LPS), so P_i = P0 + (i & 1) B1 + (i >> 1) BR (B1, BR = PRMT(1),
              // PRMT(2 LPS = R / 4) times
              // Cp; mod 2^32). Nibble sums by dp4a on H = P's high nibbles in place: lo + 64 hi = b + 3 (b & 0xF0)
              // per byte b, so X = w1p * 64 + w0p = sum over bytes 0-2 of b + 3 (b & 0xF0), and spread4(z) | 0x30 =
              // z + 3 (z & 0xF0) + 0x30 (z = byte 3; disjoint fields): pk = X << 12 | that, the same word
              const uint32_t P0 = __byte_perm(((bk << kS) & a.maskL) | ((uint32_t)(lane % LPS) << 1), 0u, a.ysel) * Cp;
              const uint32_t B1 = odd ? a.pb4[2] : a.pb4[0], B64 = odd ? a.pb4[3] : a.pb4[1];   // host: PRMT(1, R / 4) Cp
              // Enc4 T6: pk's two fields kept apart, two symbols' low fields packed in one word: rw[i] = pk[i] >> 12
              // (the row, X + the T4 copy offset) and zp[j] = SP_2j | SP_2j+1 << 16 (SP = pk's low 12 bits <= 0x3FF).
              // With e2 = E.x (0x10001) (E.x = spread(hk) <= 0x3CF) each half of zp + e2 is SP + E.x <= 0x7CE: no carry
              // between the halves, and pk + E.x has the same two fields (SP + E.x < 4096), so the cell (s & 0x3CF) +
              // (s >> 12) is (half & 0x3CF) + rw: one add and two ands per two symbols
              uint32_t rw[CPT], zp[CPT / 2];
#pragma unroll
              for (int i = 0; i < CPT; i++) {
                const uint32_t P = P0 + (uint32_t)(i & 1) * B1 + (uint32_t)(i >> 1) * B64;
                const uint32_t H = P & 0xF0F0F0F0u;
                const uint32_t X = fitq_dp4a_uu(H, 0x00030303u, fitq_dp4a_uu(P, 0x00010101u, 0u));
                // Enc4 T4: (65 X) & 64 = 64 x parity(w0p + w1p) (bit 6 of X + 64 X = X's bit 6 xor bit 0: no carry
                // into bit 6); such a lane's row moves into the table copy (the same cell's float; CMP: one table)
                rw[i] = X + (CMP ? 0u : (((X * 65u) & 64u) >> 6) * (uint32_t)TB4C);
                const uint32_t sp = fitq_dp4a_uu(H, 0x03000000u, fitq_dp4a_uu(P, 0x01000000u, 0x30u));
                if (i & 1) zp[i >> 1] |= sp << 16; else zp[i >> 1] = sp;
              }
              auto cell2 = [&](int j, uint32_t e2, float& va, float& vb) {
                const uint32_t m = (zp[j] + e2) & 0x03CF03CFu;
                va = tb4[(int)((m & 0xFFFFu) + rw[2 * j])];
                vb = tb4[(int)((m >> 16) + rw[2 * j + 1])];
              };
              // Enc4 T3: a claimed slot (sld < nslots) is a run of the beam, so e1 > e0; its first entry sets best
              // (fminf(+inf, v) = v for every non-NaN v; a NaN v would leave +inf there and NaN here, and fminf drops
              // a NaN against any later value: both fail every store test). kS 7: a half-warp whose slot is past the
              // last (ok false, e0 = e1 = 0) read E[0]; its candidates are reset to +inf below
              {
                const uint2 am = E[e0];
                const cost_t M = cfrom(am.y);
                const uint32_t e2 = am.x * 0x10001u;
#pragma unroll
                for (int j = 0; j < CPT / 2; j++) {
                  float va, vb;
                  cell2(j, e2, va, vb);
                  best[2 * j] = M + va;
                  best[2 * j + 1] = M + vb;
                }
              }
              for (int k = e0 + 1; k < e1; k++) {
                const uint2 am = E[k];
                const cost_t M = cfrom(am.y);
                if (mb && !(cdiff(M, Mmin) < T)) { ke = k; break; }
                const uint32_t e2 = am.x * 0x10001u;
#pragma unroll
                for (int j = 0; j < CPT / 2; j++) {
                  float va, vb;
                  cell2(j, e2, va, vb);
                  best[2 * j] = cmin(best[2 * j], M + va);
                  best[2 * j + 1] = cmin(best[2 * j + 1], M + vb);
                }
              }
              if (!ok) {
#pragma unroll
                for (int i = 0; i < CPT; i++) best[i] = CINF;
              }
            } else {
              const uint32_t S1 = __byte_perm((bk << kS) & a.maskL, 0u, a.ysel) * Cp;
#pragma unroll
              for (int i = 0; i < CPT; i++) {
                const uint32_t P = S1 + Bc(i);
                const uint32_t w0p = ((P & 0x000F0F0Fu) * 0x01010101u) >> 24, w1p = (((P >> 4) & 0x000F0F0Fu) * 0x01010101u) >> 24;
                pk[i] = ((w1p * 64u + w0p) << 12) | spread4(P >> 24) | 0x30u;
                best[i] = CINF;
              }
              for (int k = e0; k < e1; k++) {
                const uint2 am = E[k];
                const cost_t M = cfrom(am.y);
                if (mb && k > e0 && !(cdiff(M, Mmin) < T)) { ke = k; break; }
#pragma unroll
                for (int i = 0; i < CPT; i++) best[i] = cmin(best[i], M + cell(i, am.x));
              }
            }
          }
          else if (MODE == 4 && a.t4) {
            // opt L3: P = S1 + Bc (bytes 0-2: this u's alone) + the entry's byte-3 share; the error is the
            // step's table of the two nibble sums (tb4 = err4 of the same word: the same float)
            const uint32_t S1 = __byte_perm((bk << kS) & a.maskL, 0u, a.ysel) * Cp;
#pragma unroll
            for (int i = 0; i < CPT; i++) best[i] = CINF;
            uint32_t pu3[CPT];
            int bas[CPT];
#pragma unroll
            for (int i = 0; i < CPT; i++) {
              const uint32_t P = S1 + Bc(i);
              pu3[i] = P >> 24;
              bas[i] = (int)((((P & 0x000F0F0Fu) * 0x01010101u) >> 24) * 64u +
                             ((((P >> 4) & 0x000F0F0Fu) * 0x01010101u) >> 24));
            }
            for (int k = e0; k < e1; k++) {
              const uint2 am = E[k];
              const uint32_t hk = (am.x - S1) >> 24;
              const cost_t M = cfrom(am.y);
              if (mb && k > e0 && !(cdiff(M, Mmin) < T)) { ke = k; break; }
#pragma unroll
              for (int i = 0; i < CPT; i++) {
                const uint32_t z = (pu3[i] + hk) & 255u;
                best[i] = cmin(best[i], M + tb4[bas[i] + (int)(((z & 15u) << 6) + (z >> 4))]);
              }
            }
          }
#endif
          else {
#pragma unroll
            for (int i = 0; i < CPT; i++) best[i] = CINF;
            for (int k = e0; k < e1; k++) {
              const uint2 am = E[k];
              const uint32_t a2 = (MODE == 5) ? E2[k] : 0u;
              const cost_t M = cfrom(am.y);
#pragma unroll
              for (int i = 0; i < CPT; i++)
                best[i] = cmin(best[i], CK_COST(M5(MODE) ? word5<MODE>(am.x + Bc(i), a2 + Bd(i), a)
                                                          : shape<MODE>(am.x + Bc(i), false, a.XR, a.nrot, a.nm), M));
            }
          }
          EVADD((ke - e0) * CPT)
        }
        // store test (the warp skips the ballots / atomics of a round where none of its candidates is
        // below T; the stored set, its order of arrival per warp and the counts are unchanged)
        // opt L27 (mode 4, unconstrained step): every (slot, symbol) is a valid candidate with a finite cost
        // (each slot has >= 1 entry; costs = beam cost + a table entry), so the valid count is nslots x R, set once
        // below instead of counted per candidate (the same number)
        const bool AN = MODE == 4 && !f0 && !cend_t && cbits == 0;
        int lval = 0;
        unsigned bmask = 0;
        if (AN) {
          // opt L38 (L36 for mode 4): the unconstrained store test without the per-candidate validity terms, a
          // separate unrolled loop (nvcc kept the step-uniform branches inside it). inr / best < +inf are implied: an
          // inactive or unevaluated candidate keeps best = +inf, and +inf - Mmin < T is false
#pragma unroll
          for (int i = 0; i < CPT; i++) bmask |= cdiff(best[i], Mmin) < T ? (1u << i) : 0u;
        } else {
#pragma unroll
          for (int i = 0; i < CPT; i++) {
            bool have = best[i] < CINF;
            if (cend_t && uu[i] != (uint32_t)en) have = false;
            if (cbits > 0 && (uu[i] & cmask) != cval) have = false;
            lval += have;
            bmask |= (have && cdiff(best[i], Mmin) < T) ? (1u << i) : 0u;
          }
        }
        if (__any_sync(WARP_MASK, bmask != 0u)) {
          if constexpr (MODE == 4) {
            // HcSelection (mode 4): one warp scan of the per-lane counts reserves the warp's keys lane-major (each
            // lane's keys consecutive), one shared atomic per warp and round as L29; the key is only written, not
            // binned: hist counts just the keys that do not fit the buffer (pos >= BUF), and the stored keys are
            // binned by one dense pass over the buffer when the histogram is needed (overflow re-target, L6
            // selection), with the same bin function and T. The buffer's order of arrival differs, which nothing
            // reads: the warps' order was already free (atomics), and every consumer (L6 bins + in-bin rank by key,
            // the sorts, the L37 compaction) depends on the stored set only; fill and the full histogram are the same
            const int myc = __popc(bmask);
            int inc = myc;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int y = __shfl_up_sync(WARP_MASK, inc, o);
              if (lane >= o) inc += y;
            }
            int base = 0;
            if (lane == 31) base = atomicAdd(&sci[0], inc);
            base = __shfl_sync(WARP_MASK, base, 31) + inc - myc;
            int pos = base;
#pragma unroll
            for (int i = 0; i < CPT; i++) {
              const bool s = (bmask >> i) & 1u;
              if (s && pos < BUF) kput(pos, ((unsigned long long)ckey(best[i]) << 32) | uu[i]);
              pos += s;
            }
            if (pos > BUF) {   // this lane's keys at positions >= BUF did not fit: counted in hist
              pos = base;
#pragma unroll
              for (int i = 0; i < CPT; i++) {
                if ((bmask >> i) & 1u) {
                  if (pos >= BUF) {
                    int bin = (int)((CMP ? cdiff(best[i], Mmin) - lo : cdiff(best[i], Mmin)) * bsc);
                    bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
                    atomicAdd(&hist[bin], 1);
                    // K6: and kept in the block's spill area while it has room
                    if (a.spn > 0 && pos - BUF < a.spn)
                      a.spill[(size_t)spslot * (size_t)a.spn + (size_t)(pos - BUF)] =
                          ((unsigned long long)ckey(best[i]) << 32) | uu[i];
                  }
                  pos++;
                }
              }
            }
          } else {
          // opt L29: one shared atomic per warp and round for all CPT ballots (was one per i); the slots are
          // reserved i-major, lane-minor as before, so the warp's stored order is the same
          unsigned bbs[CPT];
          int tot = 0;
#pragma unroll
          for (int i = 0; i < CPT; i++) {
            bbs[i] = __ballot_sync(WARP_MASK, (bmask >> i) & 1u);
            tot += __popc(bbs[i]);
          }
          int base = 0;
          if (lane == 0) base = atomicAdd(&sci[0], tot);
          base = __shfl_sync(WARP_MASK, base, 0);
#pragma unroll
          for (int i = 0; i < CPT; i++) {
            if ((bmask >> i) & 1u) {
              const int idx = base + __popc(bbs[i] & ((1u << lane) - 1u));
              int bin = (int)(cdiff(best[i], Mmin) * bsc);
              bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
              atomicAdd(&hist[bin], 1);
              if (idx < BUF) kput(idx, ((unsigned long long)ckey(best[i]) << 32) | uu[i]);
            }
            base += __popc(bbs[i]);
          }
          }
        }
        if (!AN) {
          lval = __reduce_add_sync(WARP_MASK, lval);
          if (lane == 0 && lval) atomicAdd(&sci[1], lval);
        }
      }
      if (MODE == 4 && !f0 && !cend_t && cbits == 0 && tid == 0) sci[1] = nslots * R;   // L27
      __syncthreads();
      fill = sci[0];
      bsc_l = CMP ? (float)NB / T : bsc;
      nval = sci[1];
      need = K < nval ? K : nval;
      PADD(12, fill)
      // L46: the threshold was lowered during the pass. opt L55: when the stored keys fit the buffer they are
      // kept as they are: every key below the final threshold Tf is stored (at least want of them), the others stored
      // are above it, so the K smallest (the selection's result) are the same as a pass started at Tf would give, and
      // hist still bins exactly the stored keys at the pass's own scale. More than BUF: the keys below Tf are
      // gathered when they fit, else the overflow rule below iterates on the recount
      if (G6 && a.lt6) {
        const float Tf = __int_as_float(sci[56]);
        if (Tf < T && (fill > BUF || !a.kp6) && fill <= BUF + a.spn) {
          const int c6 = recount6(Tf, fill);
          T = Tf;
          if (c6 <= BUF) fill = gather6(Tf, fill);
          PCOUNT(30)   // (CKPROF: passes whose threshold was lowered)
        }
      }
      if (fill >= need && fill <= BUF) break;
      if (fill < need) {
        if (CMP) lo = T;   // fewer than need below T: the next re-target's bins start there
        T *= a.umul;
        PCOUNT(8)   // re-pass: fewer than need stored (first guess too low)
        PADD(26 + (f0 ? 3 : t < 4 ? 0 : t >= n - 4 ? 1 : 2), 1)   // (CKPROF: under-fills: first 4 / last 4 / other steps / free)
      } else {   // too many: the histogram bin whose cumulative count reaches 1.5 K (when that fits)
        if (MODE == 4) {   // HcSelection: hist holds the keys past BUF; add the stored ones (the full histogram)
          for (int i = tid; i < BUF; i += NT) {
            int bin = (int)((CMP ? cdiff(kcost(kcb(i)), Mmin) - lo : cdiff(kcost(kcb(i)), Mmin)) * bsc);
            bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
            atomicAdd(&hist[bin], 1);
          }
          __syncthreads();
        }
        const int want = K + K / 2 < BUF ? K + K / 2 : K;
        // opt L22: the edge bin (first bin whose cumulative count reaches want, else the last) by one warp's
        // prefix scan (was the same serial scan in every thread: 4.5 % of the 4-bit instructions, j10); the same e
        if (wid == 0) {
          int acc = 0, eb = NB - 1;
          for (int b0 = 0; b0 < NB; b0 += 32) {
            int inc = hist[b0 + lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int y = __shfl_up_sync(WARP_MASK, inc, o);
              if (lane >= o) inc += y;
            }
            const unsigned hit = __ballot_sync(WARP_MASK, acc + inc >= want);
            if (hit) { eb = b0 + __ffs(hit) - 1; break; }
            acc += __shfl_sync(WARP_MASK, inc, 31);
          }
          if (lane == 0) sci[47] = eb;
        }
        __syncthreads();
        const int e = sci[47];
        // opt L41 (MODE 6 with the spill area): the pass stored every valid candidate below T (the keys past
        // BUF in this block's global spill area, all binned in hist), so the re-pass at the re-targeted T' is not
        // needed: its stored set = the stored keys with cost - Mmin < T'. T' by the rule below (repeated on the recount
        // histogram while more than BUF keys stay below it), then those keys are gathered into buf[0, fill') and hist
        // = their bins at NB / T', which is the state a re-pass at T' ends in (same set; the order in buf differs, and
        // the selection, the sorts and the parents do not depend on it: the keys are unique). Not applicable (spill
        // full, no fit after 6 rounds, or fewer than need below T'): the re-pass as before. opt K6: the same
        // for mode 4's compact keep > 2048 launch (bins from 0: only while lo = 0, i.e. no under-fill re-pass yet)
        if ((G6 || MODE == 4) && a.spn > 0 && !nosp && fill <= BUF + a.spn && (!CMP || lo == 0.f)) {
          float Tc = T;
          int eb = e, c2 = 0;
          bool fit = false;
          for (int it = 0; it < 6; it++) {
            const float Tn = Tc * (float)(eb + 1) / NB;
            c2 = recount6(Tn, fill);
            Tc = Tn;
            if (c2 <= BUF) { fit = true; break; }
            if (wid == 0) {   // the next edge bin on the recount (L22's scan)
              const int eb2 = edge6(want, false);
              if (lane == 0) sci[47] = eb2;
            }
            __syncthreads();
            eb = sci[47];
          }
          if (fit && c2 >= need) {
            fill = gather6(Tc, fill);
            T = Tc;
            if constexpr (MODE == 4) {   // hist already bins exactly the gathered keys at NB / Tc (recount6)
              gat4 = true;
              bsc_l = (float)NB / Tc;
            }
            PCOUNT(25)   // overflow resolved by the gather (no re-pass)
            PMARK(19)
            break;
          }
          // not applicable: the re-pass at Tc (any T gives the same beam), the plain rule for the rest of this step
          nosp = true;
          PCOUNT(9)
          T = fit ? T * (float)(e + 1) / NB : Tc;
          PMARK(19)
          __syncthreads();
          continue;
        }
        PCOUNT(9)   // re-pass: buffer overflow
        if constexpr (CMP) {
          // the edge bin's own range [lo + e w, lo + (e + 1) w), w = (T - lo) / NB, becomes the next pass's (the top
          // bin keeps T exactly); if float leaves no room, the plain rescale over [0, T)
          const float w = (T - lo) / (float)NB;
          const float lo2 = lo + (float)e * w, T2 = e == NB - 1 ? T : lo + (float)(e + 1) * w;
          if (lo2 >= 0.f && lo2 < T2 && T2 <= T) { lo = lo2; T = T2; }
          else { lo = 0.f; T = T * (float)(e + 1) / NB; }
        } else {
          T = T * (float)(e + 1) / NB;
        }
      }
      PMARK(19)
      __syncthreads();
    }
    PMARK(1)
    PADD(13, need)
    if (nval == 0) {
      // an earlier truncated / under-filled step (trunc_t) is the cause: report it, so the caller re-runs the sequence
      if (tid == 0) status[b] = trunc_t >= 0 ? -100000 - trunc_t : -1 - t;
      SPREL
      PEND
      return;
    }
    // HcSelection (mode 4): the stored keys' histogram (the store test no longer bins them; a last pass that
    // overflowed has it complete from its re-target)
    if (MODE == 4 && fill <= BUF && !gat4) {
      for (int i = tid; i < fill; i += NT) {
        int bin = (int)(cdiff(kcost(kcb(i)), Mmin) * bsc_l);
        bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
        atomicAdd(&hist[bin], 1);
      }
      __syncthreads();
    }
    // ---- order the stored keys; the first Kn are the next beam
    const int Kn = need;
    // never sort past the buffer (pathological ties at the threshold after 24 passes; only the stored keys count)
    if (fill > BUF) {   // ConvBuild: recorded, returned as status -100000 - t (a hard error upstream)
      if (trunc_t < 0) trunc_t = t;
      fill = BUF;
    }
    // the 24 passes ended still under-filled (fewer than need stored: the beam would silently shrink;
    // seen only with test switches, j14 u1.25 x0.3): the same status, so the caller re-runs it or stops
    if (fill < need && trunc_t < 0) trunc_t = t;
    View<unsigned long long> out = buf;
    bool sel6 = false;
    // HcOccupancy (CMP, fast parents): the L6 winners as buffer indices in the old beam's bG (u16) and the L6 index
    // list in its bM (the fast parents never read the old beam), so E and the table stay the step's (fpsel)
    bool fpsel = false;
    uint16_t* const oidx = (uint16_t*)(smem + ly.bG);
    auto wkey = [&](int r) -> unsigned long long {   // the r-th winner's key
      if constexpr (CMP) { if (fpsel) return kget((int)oidx[r]); }
      return out[r];
    };
    // HcSelection: E (the step's evaluated entries) and tb4 (its error table) still hold this step's values after
    // the selection (neither was used as its scratch / output): the parents can then repeat the candidate pass's
    // own sum for each entry of the winner's slot
    bool etab = true;
#ifndef PMF_INT
    // opt L34: also for fill <= RSM (the rank sort there was 4.1 % of the 3-bit pass-2 samples, exp_1 ncu); the
    // rank sort stays the fallback when the binned selection does not apply
    if (trunc_t != t) {
      // opt L6: the stored keys' bins (the store test's linear bins over [0, T): monotone in the key) give the
      // edge bin e (cumulative >= Kn); the keys in bins <= e are bucketed by bin (indices in the free tail of buf)
      // and ranked by key inside their bin: the first Kn keys in ascending order, as the sort below gives them.
      // Used when the tail holds the index list + cursors and no bin holds more than 512 keys (else: the sort).
      // HcSelection (mode 4): the edge bin, its count and the largest bin count up to it in one barrier phase (the
      // largest count by a prefix max: warp max-scan + per-warp maxima in sci[4 ..]; was a second phase of atomicMax
      // over sci[46]), and each thread writes its two bin starts and (when the buffer tail has room for them) its
      // two cursors right there: the cursor copy and two barriers go. The same ebin, mcnt and bin starts / cursors;
      // mbin the same whenever an edge exists (it is read only then)
      bool cur7 = false;   // the cursors are already in the tail (at the start of the L6 scratch)
      if constexpr (MODE == 4) {
        const int h0 = hist[2 * tid], h1 = hist[2 * tid + 1];   // NB == 2 NT
        const int s = h0 + h1, m = max(h0, h1);
        int inc = s, mx = m;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int y = __shfl_up_sync(WARP_MASK, inc, o), z = __shfl_up_sync(WARP_MASK, mx, o);
          if (lane >= o) { inc += y; mx = max(mx, z); }
        }
        const int mxe = __shfl_up_sync(WARP_MASK, mx, 1);   // exclusive prefix max inside the warp
        if (lane == 31) { wofs[wid] = inc; sci[4 + wid] = mx; }
        if (tid == 0) { sci[44] = NB; sci[45] = 0; sci[46] = 0; }
        __syncthreads();
        const int ex = inc - s + __reduce_add_sync(WARP_MASK, lane < wid ? wofs[lane] : 0);
        const int pm = max(lane > 0 ? mxe : 0, (int)__reduce_max_sync(WARP_MASK, lane < wid ? (unsigned)sci[4 + lane] : 0u));
        if (ex < Kn && ex + h0 >= Kn) { sci[44] = 2 * tid; sci[45] = ex + h0; sci[46] = max(pm, h0); }
        else if (ex + h0 < Kn && ex + s >= Kn) { sci[44] = 2 * tid + 1; sci[45] = ex + s; sci[46] = max(pm, m); }
        hist[2 * tid] = ex;            // bin starts
        hist[2 * tid + 1] = ex + h0;
        if (!CMP && NB * 4 + 16 <= (BUF - fill) * 8) {   // (CMP: no tail, split keys)
          int* const c7 = (int*)(smem + ly.buf + ((fill * 8 + 15) & ~15));
          c7[2 * tid] = ex;
          c7[2 * tid + 1] = ex + h0;
          cur7 = true;
        }
        __syncthreads();
      } else {
        const int h0 = hist[2 * tid], h1 = hist[2 * tid + 1];   // NB == 2 NT
        const int s = h0 + h1;
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int y = __shfl_up_sync(WARP_MASK, inc, o);
          if (lane >= o) inc += y;
        }
        if (lane == 31) wofs[wid] = inc;
        if (tid == 0) { sci[44] = NB; sci[45] = 0; sci[46] = 0; }
        __syncthreads();
        int ex = inc - s;
        if constexpr (MODE == 4) ex += __reduce_add_sync(WARP_MASK, lane < wid ? wofs[lane] : 0);   // HcSelection
        else for (int w = 0; w < wid; w++) ex += wofs[w];
        if (ex < Kn && ex + h0 >= Kn) { sci[44] = 2 * tid; sci[45] = ex + h0; }
        else if (ex + h0 < Kn && ex + s >= Kn) { sci[44] = 2 * tid + 1; sci[45] = ex + s; }
        __syncthreads();
        const int e = sci[44];
        if (2 * tid <= e) atomicMax(&sci[46], h0);
        if (2 * tid + 1 <= e) atomicMax(&sci[46], h1);
        __syncthreads();
        hist[2 * tid] = ex;            // bin starts
        hist[2 * tid + 1] = ex + h0;
        __syncthreads();
      }
      const int ebin = sci[44], mcnt = sci[45], mbin = sci[46];
      const float bsc = (float)NB / T;   // the store test's L20 binning (T is the last pass's)
      const int tailb = CMP ? 0 : (BUF - fill) * 8;   // free bytes after the stored keys (CMP: none, split keys)
      // the bin cursors + selected indices: in the tail of the buffer, or (mode 4) in the step's error
      // table, free after the candidate passes (the tail is too short when the fill is high: j10 saw 8 % of the 4-bit
      // samples in the fallback bitonic sort)
      const int need6 = mcnt * 2 + NB * 4 + 16;
      // opt L43 (MODE 6 with the L1 tables): else the per-entry counts / pair prefix (nk5, pf5: read only inside
      // the candidate passes), free here; the 4 K buffer of keep 2048 often left no tail (the bitonic fallback was
      // ~15 % of the 2-bit pass-2 samples)
      unsigned char* const scr = need6 <= tailb ? smem + ly.buf + ((fill * 8 + 15) & ~15)
                                 : (MODE == 4 && ly.n4 * 4 >= need6) ? smem + ly.tb4
                                 : (G6 && a.p5 && a.sl6 && ly.tb4 - ly.nk5 >= need6) ? smem + ly.nk5 : nullptr;
      // HcSelection (mode 4): only with the histogram's own bins (bsc_l, the last pass's scale, == this bsc unless
      // the 24 passes ran out: a flagged sequence, which then takes the sort): every key in a bin <= ebin is counted
      // in hist, so the cursors end at the next bin's start and every sel / O64 index stays below mcnt / Kn
      // HcOccupancy (CMP): the fast parents' selection: as L6 below, with the bin starts in hist used as the cursors
      // themselves (after the scatter hist[b] is bin b's end, so bin b starts at hist[b - 1] or 0: every bin <= ebin is
      // scattered whole), the index list in bM's bytes (mcnt <= 2 K u16) and the winners' indices in bG's (Kn u16)
      const bool fpc = CMP && a.s4 && !f0 && !(!odd && a.dedupe) && NBK <= NB && fill >= Kn && ebin < NB &&
                       mbin <= 512 && bsc_l == bsc && mcnt * 2 <= K * 4;
      if (fpc) {
        uint16_t* const sel = (uint16_t*)(smem + ly.bM);
        for (int i = tid; i < fill; i += NT) {
          int bin = (int)(cdiff(kcost(kcb(i)), Mmin) * bsc);
          bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
          if (bin <= ebin) sel[atomicAdd(&hist[bin], 1)] = (uint16_t)i;
        }
        __syncthreads();
        for (int p = tid; p < mcnt; p += NT) {
          const unsigned long long key = kget((int)sel[p]);
          int bin = (int)(cdiff(kcost((uint32_t)(key >> 32)), Mmin) * bsc);
          bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
          const int lo = bin > 0 ? hist[bin - 1] : 0, hi = hist[bin];
          int rk = lo;
          for (int q = lo; q < hi; q++) rk += kget((int)sel[q]) < key;
          if (rk < Kn) oidx[rk] = sel[p];
        }
        sel6 = true;
        fpsel = true;
      } else
      if (ebin < NB && mbin <= 512 && scr != nullptr && (MODE != 4 || bsc_l == bsc)) {
        int* cur = (int*)scr;
        uint16_t* sel = (uint16_t*)(cur + NB);
        if (!(cur7 && scr != smem + ly.tb4)) {
          for (int i = tid; i < NB; i += NT) cur[i] = hist[i];
          __syncthreads();
        }
        for (int i = tid; i < fill; i += NT) {
          int bin = (int)(cdiff(kcost(kcb(i)), Mmin) * bsc);
          bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
          if (bin <= ebin) sel[atomicAdd(&cur[bin], 1)] = (uint16_t)i;
        }
        __syncthreads();
        const View<unsigned long long> E64 = VIEW(unsigned long long, (unsigned long long*)(smem + ly.E), ly.nK, 9);
        // HcSelection (mode 4): the winners after the scratch in the buffer's tail when it has room (E stays the
        // step's entries for the parents), else in E as before; the same keys either way
        const int o7 = ((fill * 8 + 15) & ~15) + ((need6 + 15) & ~15);   // byte offset in buf, 16-aligned
        const bool tail7 = MODE == 4 && need6 <= tailb && o7 + Kn * 8 <= BUF * 8;
        const View<unsigned long long> O64 = tail7 ? buf.sub(o7 / 8) : E64;
        if (!tail7) etab = false;
        for (int p = tid; p < mcnt; p += NT) {
          const unsigned long long key = kget((int)sel[p]);
          int bin = (int)(cdiff(kcost((uint32_t)(key >> 32)), Mmin) * bsc);
          bin = bin < 0 ? 0 : bin >= NB ? NB - 1 : bin;
          const int lo = hist[bin], hi = cur[bin];
          int rk = lo;
          for (int q = lo; q < hi; q++) rk += kget((int)sel[q]) < key;
          if (rk < Kn) O64[rk] = key;
        }
        out = O64;
        sel6 = true;
      }
      __syncthreads();
    }
#endif
    if (!sel6) {
      if constexpr (CMP) {
        // the split keys sorted in place, the first Kn copied to E's region (free after the candidate passes), where
        // the binned selection above puts them too
        bitonic_cmp<NT>(bufC, bufU, fill);
        const View<unsigned long long> E64 = VIEW(unsigned long long, (unsigned long long*)(smem + ly.E), ly.nK, 9);
        for (int r = tid; r < Kn; r += NT) E64[r] = kget(r);
        out = E64;
      } else if (fill <= RSM && K <= RSM) {
        rank_sort<NT>(buf, fill, K, okey);
        out = okey;
      } else {
        bitonic<NT>(buf, fill);
        out = buf;
      }
    }
    // HcSelection (mode 4, L12 table): the parents repeat the pass's sum M + tb4[cell] per entry of the winner's
    // slot (E and tb4 untouched: etab), with the slot of a bucket from a map in hist (free after the selection)
    // Bound: only when fill >= Kn, i.e. out[0, Kn) are real stored keys (a sort of fill >= Kn keys, or L6's ranks
    // 0 .. mcnt - 1 >= Kn), so every winner's u = (sbk[sl] << kS) | c with a claimed slot sl: its bucket is mapped and
    // < NBK. An under-filled / truncated step (24 passes, fill < Kn) leaves padding / stale words in out[fill, Kn):
    // those take the old loop (its binary search stays inside [0, nslots)). The bucket is masked as well.
    const bool FP = CMP ? fpsel : (MODE == 4 && !CMP && a.s4 && etab && !f0 && !(!odd && a.dedupe) && NBK <= NB && fill >= Kn);
    if (FP)
      for (int s = tid; s < nslots; s += NT) hist[(int)sbk[s]] = s;
    __syncthreads();
    PMARK(2)
    // ---- parents (first j of the winner's bucket with the same cost), outputs
    {
      int tpw = 1;
      while (tpw < 32 && Kn * tpw * 2 <= NT) tpw <<= 1;
      const int per = NT / tpw;
      for (int r0 = 0; r0 < Kn; r0 += per) {
        const int r = r0 + tid / tpw, part = tid & (tpw - 1);
        const bool act = r < Kn;
        const unsigned long long key = act ? wkey(r) : 0ull;
        const uint32_t u = (uint32_t)(key & 0xFFFFFFFFull);
        int pj = f0 ? 0 : 0x7FFFFFFF;
        if (act && !f0) {
          const cost_t bv = kcost((uint32_t)(key >> 32));
          const uint32_t bk = u >> kS, c = u & (uint32_t)(R - 1), Bc = bsym<MODE>(c, Cp, a.ysel);
          if (MODE == 4 && FP) {
            // the candidate pass's own operations (L12): pk of (bucket, symbol), then per entry M + tb4[cell]; tb4
            // is err4 of the same word (L3), so each entry's cost is the float the generic test below computes and
            // the first entry (ascending j) equal to the winner's cost is the same j
            const int sl = min(max(hist[(int)(bk & (uint32_t)(NBK - 1))], 0), nslots - 1);   // in range by construction
            const uint32_t S1 = __byte_perm((bk << kS) & a.maskL, 0u, a.ysel) * Cp;
            const uint32_t P = S1 + Bc;
            const uint32_t w0p = ((P & 0x000F0F0Fu) * 0x01010101u) >> 24, w1p = (((P >> 4) & 0x000F0F0Fu) * 0x01010101u) >> 24;
            const uint32_t pk = ((w1p * 64u + w0p) << 12) | spread4(P >> 24) | 0x30u;
            for (int q = sst[sl] + part; q < sst[sl + 1]; q += tpw) {
              const uint2 am = E[q];
              const uint32_t s = pk + am.x;
              if (cfrom(am.y) + tb4[(int)((s & 0x3CFu) + (s >> 12))] == bv) { pj = mem[q]; break; }
            }
          } else {
          const uint32_t Bd = M5(MODE) ? c * a.C2x : 0u;
          int lo = 0, hi = nslots - 1;
          while (lo < hi) { const int mid = (lo + hi) >> 1; if (sbk[mid] < bk) lo = mid + 1; else hi = mid; }
          for (int q = sst[lo] + part; q < sst[lo + 1]; q += tpw) {
            const int j = mem[q];
            const uint32_t hs = ((uint32_t)bG[j] << kS) & a.maskL;
            const uint32_t w = M5(MODE) ? word5<MODE>(hs * Cp + Bc, hs * a.C2x + Bd, a)
                                         : shape<MODE>(agroup(bG[j], odd, a) + Bc, rot, a.XR, a.nrot, a.nm);
            if (CK_COST(w, cfrom(bM[j])) == bv) { pj = j; break; }
          }
          }
        }
        for (int o = tpw >> 1; o > 0; o >>= 1) pj = min(pj, __shfl_xor_sync(WARP_MASK, pj, o));
        if (act && part == 0) {
          const size_t ob = ((size_t)b * n + t) * K + r;
          gl[ob] = u;
          gp[ob] = (uint16_t)pj;
          // HcSelection: with FP the parents read E / mem / sst / tb4 / the map only, never bG / bM, so the next beam
          // is written here (the same values as the loop below; float build: FP needs a.s4)
          if (FP && !CMP) {   // (CMP: bG still holds the winners' indices; the next beam follows the parents)
            bG[r] = u & a.maskG;
            bM[r] = (uint32_t)(key >> 32);
          }
        }
      }
    }
    if (Kn > 1) {
      const float Tn = fmaxf(a.tmul * cdiff(kcost((uint32_t)(wkey(Kn - 1) >> 32)), Mmin), Tfloor);
      if (t == 0) { Tq[0] = Tn; Tq[1] = Tn; }
      else Tq[tq] = Tn;
    }
    if (!FP || CMP) {
      __syncthreads();
      PMARK(3)
      // ---- next beam
#ifndef PMF_INT
      if constexpr (CMP == 2) {
        // CMP 2: bG's u32 words overlap two u16 winner indices oidx[2 r], oidx[2 r + 1] (fpsel) that other threads
        // read: every winner key is read first (Kn <= 4096 = MXR NT), then the beam written
        constexpr int MXR = 4096 / NT;
        unsigned long long okr[MXR];
#pragma unroll
        for (int i = 0; i < MXR; i++) okr[i] = tid + i * NT < Kn ? wkey(tid + i * NT) : 0ull;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MXR; i++) {
          const int r = tid + i * NT;
          if (r < Kn) {
            bG[r] = (GT)((uint32_t)(okr[i] & 0xFFFFFFFFull) & a.maskG);
            bM[r] = (uint32_t)(okr[i] >> 32);
          }
        }
      } else
#endif
      for (int r = tid; r < Kn; r += NT) {
#ifndef PMF_INT
        if constexpr (CMP) {
          const unsigned long long ok = wkey(r);   // (fpsel: oidx[r] is read before bG[r], its own u16, is written)
          bG[r] = (GT)((uint32_t)(ok & 0xFFFFFFFFull) & a.maskG);
          bM[r] = (uint32_t)(ok >> 32);
          continue;
        }
#endif
        bG[r] = (GT)((uint32_t)(out[r] & 0xFFFFFFFFull) & a.maskG);
#ifdef PMF_INT
        bM[r] = (uint32_t)(kcost((uint32_t)(out[r] >> 32)) - kcost((uint32_t)(out[0] >> 32)));   // renormalised
#else
        bM[r] = (uint32_t)(out[r] >> 32);
#endif
      }
    }
    if (tid == 0) sci[3] = Kn;
    __syncthreads();
    PMARK(4)
    PCOUNT(7)
    PSTEP1(free0 && t == 0)
#undef CK_COST
  }
  // ---- raw output (the widened closure's kernel part): the last step's kept path costs (ascending =
  // gl[b, n - 1, :] order, +inf past the kept count), the same as pm_viterbi.cu's gc; gl / gp are the outputs, no
  // backtrack
  if (gcp) {
    const int Kc = sci[3];
    for (int j = tid; j < K; j += NT) gcp[(size_t)b * K + j] = j < Kc ? cfrom(bM[j]) : QINF;
    if (tid == 0) status[b] = trunc_t >= 0 ? -100000 - trunc_t : 0;
    SPREL
    PEND
    return;
  }
  // ---- backtrack: winner 0 of the last step. A truncated / under-filled sequence (trunc_t >= 0) has unspecified
  // parent entries past its kept count: following them read out of bounds ('s forced-truncation stress,
  //). Its states are discarded upstream (pmvit re-runs it on pm_viterbi, or raises), so it is not followed:
  // zero states, the status says why.
  if (tid == 0) {
    if (trunc_t >= 0) {
      for (int t = 0; t < n; t++) us[t] = 0;
    } else {
      int j = 0;
      for (int t = n - 1; t >= 0; t--) {
        const size_t o = ((size_t)b * n + t) * K + j;
        us[t] = (int)gl[o];
        j = gp[o];
      }
    }
    status[b] = trunc_t >= 0 ? -100000 - trunc_t : 0;
  }
  __syncthreads();
  for (int t = tid; t < n; t += NT) {
    // free start: s_0 = u_0, i.e. predecessor group u_0 >> kS (pm_viterbi.cu / pmvit.py 12:01)
    const uint32_t prev = t == 0 ? (st >= 0 ? ((uint32_t)st & a.maskG) : ((uint32_t)us[0] >> kS)) : (uint32_t)us[t - 1];
    states[(size_t)b * n + t] = (int64_t)(((prev << kS) | ((uint32_t)us[t] & (uint32_t)(R - 1))) & a.maskL);
  }
  PMARK(5)
  SPREL
  PEND
#undef SPREL
}

// __byte_perm(x, 0, ysel) on the host for selectors without sign replication (bit 3 of every nibble clear): byte n of
// the result = byte (nibble n of ysel) of x, 0 for nibbles 4..7
static uint32_t prmt_host(uint32_t x, uint32_t ysel) {
  uint32_t r = 0;
  for (int n = 0; n < 4; n++) {
    const uint32_t s = (ysel >> (4 * n)) & 7u;
    r |= (s < 4 ? (x >> (8 * s)) & 255u : 0u) << (8 * n);
  }
  return r;
}

// ============================================================================================================
// FITQ 1.0 Low-Bit SyAv (MODE 6: t2 kS=8, t2p5 kS=10, t3 kS=12) Specialized Multi-Arch Fast CUDA Engine
// ============================================================================================================
// Bit-exact against pm_viterbi.cu (pm_err) and baseline pmfast32.cu across ALL (t2, t2p5, t3) x keeps 1..2048 x
// free/constrained start & end x encode_pass & encode_raw, with zero truncation under ties and portable dynamic
// SMEM sizing across sm_80 (163 KiB), sm_86/89/120 (99 KiB), and sm_90/100 (227 KiB).
namespace syav_fast {

constexpr int NT = 512;
constexpr int NW = NT / 32;
constexpr int NBIN = 256;
constexpr int DEFAULT_SPN = 16384;

struct SyAvArgs {
  uint32_t K0[4];
  uint32_t M1;
  uint32_t maskL;
  uint32_t maskG;
  uint32_t maskB;
  int LG, LB;
  float K256, u256;
  float tmul;
  unsigned long long* spill;
  int* spf;
  int nres;
  int spn;
};

// All fixed-size shared arrays packed at offset 0 of smem_raw (eliminates pointer registers!).
// symK + e0s + e0lb = 3072 B contiguous region, reused as bin_cnt/bin_off/bin_cur during Step 2 & Step 4!
struct alignas(16) SyAvFixed {
  uint32_t symK[256];      // 1024 B: ro[i] * Cp; reused as bin_cnt[256]
  float e0s[256];          // 1024 B: e0(ro[i]); reused as bin_off[256]
  float e0lb[256];         // 1024 B: fmaf(dm3,dm3, fmaf(dm2,dm2, fmaf(dm1,dm1, e0(ro[i])))); reused as bin_cur[256]
  uint16_t ro[256];        //  512 B: byte-0 residues sorted ascending by e0lb
  int hist[NBIN];          // 1024 B: L46 / fallback 256-bin histogram
  int sci[64];             //  256 B: block scalars + warp scratch
  float scf[16];           //   64 B: block float scalars
};                         // Total: 4928 B (16-byte aligned)

static_assert((sizeof(SyAvFixed) & 15) == 0, "SyAvFixed must be 16-byte aligned");

struct SyAvLay {
  int bG, bM, sbk, sst, mem, j_slot, slotA, buf, anc;
  int total;
  __host__ __device__ static int up(int o) { return (o + 15) & ~15; }
  __host__ __device__ SyAvLay(int K, int n, int buf_smem, int NBK, int anc_smem = 0) {
    (void)n;
    const int nSL = (K < NBK) ? K : NBK;
    int o = (int)sizeof(SyAvFixed);
    bG     = o; o = up(o + K * 4);
    bM     = o; o = up(o + K * 4);
    sbk    = o; o = up(o + nSL * 2);        // LB <= 16 for kS in {8, 10, 12} -> fits u16!
    sst    = o; o = up(o + (nSL + 1) * 2);  // K <= 2048 -> fits u16!
    mem    = o; o = up(o + K * 2);
    j_slot = o; o = up(o + K * 2);
    slotA  = o; o = up(o + K * 4);
    buf    = o; o = up(o + buf_smem * 8);
    anc    = o; o = up(o + anc_smem * 4);
    total  = o;
  }
};

__device__ __forceinline__ uint32_t syav_word(uint32_t r1, uint32_t M1) {
  return (r1 & M1) * 0x11u + r1;
}

__device__ __forceinline__ float err01m(uint32_t w, float x0, float x1, float K256, float u256) {
  const float d0 = fmaf(-t256m<0>(w, K256), u256, x0);
  const float e0 = fmaf(d0, d0, 0.f);
  const float d1 = fmaf(-t256m<1>(w, K256), u256, x1);
  return fmaf(d1, d1, e0);
}

__device__ __forceinline__ float err123m(uint32_t w, float e0, float x1, float x2, float x3, float K256, float u256) {
  const float d1 = fmaf(-t256m<1>(w, K256), u256, x1);
  const float e1 = fmaf(d1, d1, e0);
  const float d2 = fmaf(-t256m<2>(w, K256), u256, x2);
  const float e2 = fmaf(d2, d2, e1);
  const float d3 = fmaf(-t256m<3>(w, K256), u256, x3);
  return fmaf(d3, d3, e2);
}

__device__ __forceinline__ float err23m(uint32_t w, float e01, float x2, float x3, float K256, float u256) {
  const float d2 = fmaf(-t256m<2>(w, K256), u256, x2);
  const float e2 = fmaf(d2, d2, e01);
  const float d3 = fmaf(-t256m<3>(w, K256), u256, x3);
  return fmaf(d3, d3, e2);
}

__device__ __forceinline__ float err3m(uint32_t w, float e012, float x3, float K256, float u256) {
  const float d3 = fmaf(-t256m<3>(w, K256), u256, x3);
  return fmaf(d3, d3, e012);
}

__device__ __forceinline__ float err4m(uint32_t w, float x0, float x1, float x2, float x3, float K256, float u256) {
  const float d0 = fmaf(-t256m<0>(w, K256), u256, x0);
  const float e0 = fmaf(d0, d0, 0.f);
  return err123m(w, e0, x1, x2, x3, K256, u256);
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
__device__ __forceinline__ void sort_small4(T* arr, int cnt) {
  if (cnt == 2) {
    T a = arr[0], b = arr[1];
    if (a > b) { arr[0] = b; arr[1] = a; }
  } else if (cnt == 3) {
    T a = arr[0], b = arr[1], c = arr[2];
    if (a > b) { T t = a; a = b; b = t; }
    if (b > c) { T t = b; b = c; c = t; }
    if (a > b) { T t = a; a = b; b = t; }
    arr[0] = a; arr[1] = b; arr[2] = c;
  } else if (cnt == 4) {
    T a = arr[0], b = arr[1], c = arr[2], d = arr[3];
    if (a > b) { T t = a; a = b; b = t; }
    if (c > d) { T t = c; c = d; d = t; }
    if (a > c) { T t = a; a = c; c = t; }
    if (b > d) { T t = b; b = d; d = t; }
    if (b > c) { T t = b; b = c; c = t; }
    arr[0] = a; arr[1] = b; arr[2] = c; arr[3] = d;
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

template <typename T, int NT_T>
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

  for (int i = tid; i < P2; i += NT_T) {
    T v = (i < m) ? keys[i] : MAXV;
    #pragma unroll
    for (int k2 = 2; k2 <= 16; k2 <<= 1) {
      const bool asc = ((lane & k2) == 0);
      #pragma unroll
      for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step(v, lane, j2, asc);
    }
    const bool asc32 = ((i & 32) == 0);
    #pragma unroll
    for (int j2 = 16; j2 > 0; j2 >>= 1) warp_bitonic_step(v, lane, j2, asc32);
    keys[i] = v;
  }
  __syncthreads();

  for (int k2 = 64; k2 <= P2; k2 <<= 1) {
    for (int j2 = k2 >> 1; j2 >= 32; j2 >>= 1) {
      for (int i = tid; i < P2; i += NT_T) {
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
    for (int i = tid; i < P2; i += NT_T) {
      T v = keys[i];
      const bool asc = ((i & k2) == 0);
      #pragma unroll
      for (int j2 = 16; j2 > 0; j2 >>= 1) warp_bitonic_step(v, lane, j2, asc);
      keys[i] = v;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void scan_hist_edge(SyAvFixed* F, int target_k, int init_acc) {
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

// 4-barrier 256-bin bucket-radix + warp-register sort of bkeys32[0..Kcur) = (bk << 12) | j!
// Reuses F->symK / F->e0s / F->e0lb (dead during Step 2!) as bin_cnt[256], bin_off[256], bin_cur[256].
template <int NT_T>
__device__ __forceinline__ void sort_bkeys32_radix_dev(
    SyAvFixed* F, const uint32_t* bG, uint32_t* bkeys32, int16_t* j_slot,
    int Kcur, uint32_t maskB, int LB) {
  constexpr int NW_T = NT_T >> 5;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  int* const bin_cnt = reinterpret_cast<int*>(F->symK);
  int* const bin_off = reinterpret_cast<int*>(F->e0s);
  int* const bin_cur = reinterpret_cast<int*>(F->e0lb);
  const int bk_shift = (LB > 8) ? (LB - 8) : 0;

  for (int i = tid; i < NBIN; i += NT_T) bin_cnt[i] = 0;
  for (int j = tid; j < Kcur; j += NT_T) j_slot[j] = (int16_t)-1;
  __syncthreads();

  for (int j = tid; j < Kcur; j += NT_T) {
    const uint32_t bk = bG[j] & maskB;
    atomicAdd(&bin_cnt[(int)(bk >> bk_shift)], 1);
  }
  __syncthreads();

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

  for (int j = tid; j < Kcur; j += NT_T) {
    const uint32_t bk = bG[j] & maskB;
    const int pos = atomicAdd(&bin_cur[(int)(bk >> bk_shift)], 1);
    bkeys32[pos] = (bk << 12) | (uint32_t)j;
  }
  __syncthreads();

  const int mx = F->sci[15];
  if (mx <= 64) {
    for (int i = tid; i < NBIN; i += NT_T) {
      const int cnt_b = bin_cnt[i];
      if (cnt_b >= 2 && cnt_b <= 4) sort_small4<uint32_t>(bkeys32 + bin_off[i], cnt_b);
    }
    if (mx > 4) {
      for (int b_idx = wid; b_idx < NBIN; b_idx += NW_T) {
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
    bitonic_fast<uint32_t, NT_T>(bkeys32, Kcur);
  }
}

// 5-barrier bit-exact bucket-radix top-K selection + ascending sort of buf[0..n_collected) -> buf[0..min(n_collected, K))!
// Reuses F->symK / F->e0s / F->e0lb (100% dead at Step 4!) as bin_cnt[256], bin_off[256], bin_cur[256].
template <int NT_T>
__device__ __noinline__ void topk_and_sort_radix_dev(
    SyAvFixed* F, unsigned long long* buf, int n_collected, int K) {
  constexpr int NW_T = NT_T >> 5;
  if (n_collected <= 64) {
    bitonic_fast<unsigned long long, NT_T>(buf, n_collected);
    return;
  }
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  int* const bin_cnt = reinterpret_cast<int*>(F->symK);
  int* const bin_off = reinterpret_cast<int*>(F->e0s);
  int* const bin_cur = reinterpret_cast<int*>(F->e0lb);

  uint32_t l_min = 0x7F800000u, l_max = 0u;
  unsigned long long k0 = 0, k1 = 0, k2 = 0, k3 = 0, k4 = 0, k5 = 0, k6 = 0, k7 = 0;
  auto load_k = [&](int r, unsigned long long& dst) __attribute__((always_inline)) {
    const int i = r * NT_T + tid;
    if (i < n_collected) {
      const unsigned long long kv = buf[i];
      dst = kv;
      const uint32_t uc = (uint32_t)(kv >> 32);
      if (uc < l_min) l_min = uc;
      if (uc > l_max) l_max = uc;
    }
  };
  load_k(0, k0); load_k(1, k1); load_k(2, k2); load_k(3, k3);
  if constexpr (NT_T <= 512) {
    if (n_collected > 4 * NT_T) {
      load_k(4, k4); load_k(5, k5); load_k(6, k6); load_k(7, k7);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_min = min(l_min, __shfl_xor_sync(WARP_MASK, l_min, off));
    l_max = max(l_max, __shfl_xor_sync(WARP_MASK, l_max, off));
  }
  for (int i = tid; i < NBIN; i += NT_T) bin_cnt[i] = 0;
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
    bitonic_fast<unsigned long long, NT_T>(buf, n_collected);
    return;
  }

  const uint32_t span = umax - umin + 1u;
  const int sh = hist_shift(span);
  auto cnt_k = [&](int r, unsigned long long kv) __attribute__((always_inline)) {
    if (r * NT_T + tid < n_collected) {
      atomicAdd(&bin_cnt[(int)(((uint32_t)(kv >> 32) - umin) >> sh)], 1);
    }
  };
  cnt_k(0, k0); cnt_k(1, k1); cnt_k(2, k2); cnt_k(3, k3);
  if constexpr (NT_T <= 512) {
    if (n_collected > 4 * NT_T) {
      cnt_k(4, k4); cnt_k(5, k5); cnt_k(6, k6); cnt_k(7, k7);
    }
  }
  __syncthreads();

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
      F->sci[8] = eb_end;
      F->sci[15] = mx;
    }
  }
  __syncthreads();

  const int eb = F->sci[7];
  const int cnt_le = F->sci[8];
  const int mx = F->sci[15];

  auto scatter_k = [&](int r, unsigned long long kv) __attribute__((always_inline)) {
    if (r * NT_T + tid < n_collected) {
      const int b = (int)(((uint32_t)(kv >> 32) - umin) >> sh);
      if (b <= eb) {
        const int pos = atomicAdd(&bin_cur[b], 1);
        buf[pos] = kv;
      }
    }
  };
  scatter_k(0, k0); scatter_k(1, k1); scatter_k(2, k2); scatter_k(3, k3);
  if constexpr (NT_T <= 512) {
    if (n_collected > 4 * NT_T) {
      scatter_k(4, k4); scatter_k(5, k5); scatter_k(6, k6); scatter_k(7, k7);
    }
  }
  __syncthreads();

  if (mx <= 64) {
    for (int i = tid; i <= eb; i += NT_T) {
      const int cnt_b = bin_cnt[i];
      if (cnt_b >= 2 && cnt_b <= 4) sort_small4<unsigned long long>(buf + bin_off[i], cnt_b);
    }
    if (mx > 4) {
      for (int b_idx = wid; b_idx <= eb; b_idx += NW_T) {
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
    bitonic_fast<unsigned long long, NT_T>(buf, cnt_le);
  }
}

template <int NT_T>
__device__ __noinline__ int gather_stored_dev(
    SyAvFixed* F, unsigned long long* buf, const unsigned long long* __restrict__ my_spill,
    int BUF, uint32_t u_cut, int cnt_tot) {
  const int tid = threadIdx.x, lane = tid & 31;
  unsigned long long k0 = 0, k1 = 0, k2 = 0, k3 = 0, k4 = 0, k5 = 0, k6 = 0, k7 = 0;
  unsigned km = 0u;
  const int n_buf = min(cnt_tot, BUF);
  auto load_r = [&](int r, unsigned long long& dst) __attribute__((always_inline)) {
    const int i = r * NT_T + tid;
    if (i < n_buf) {
      const unsigned long long kv = buf[i];
      dst = kv;
      if ((uint32_t)(kv >> 32) < u_cut) km |= (1u << r);
    }
  };
  load_r(0, k0); load_r(1, k1); load_r(2, k2); load_r(3, k3);
  if constexpr (NT_T <= 512) {
    if (n_buf > 4 * NT_T) {
      load_r(4, k4); load_r(5, k5); load_r(6, k6); load_r(7, k7);
    }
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
  if constexpr (NT_T <= 512) {
    if (n_buf > 4 * NT_T) {
      emit_r(4, k4); emit_r(5, k5); emit_r(6, k6); emit_r(7, k7);
    }
  }
  for (int i0 = BUF; i0 < cnt_tot; i0 += NT_T) {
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

template <int NT_T>
__device__ __noinline__ int resolve_spill_dev(
    SyAvFixed* F, unsigned long long* buf, const unsigned long long* __restrict__ my_spill,
    int BUF, int K, int cnt, uint32_t u_base_step, uint32_t u_T0, uint32_t u_Tfinal) {
  const int tid = threadIdx.x, lane = tid & 31;
  uint32_t g_lo = (uint32_t)F->sci[5];
  uint32_t g_hi = min((uint32_t)F->sci[6], u_Tfinal);
  if (g_lo > g_hi) g_lo = u_base_step;

  if (u_Tfinal < u_T0) {
    if (tid == 0) F->sci[9] = 0;
    __syncthreads();
    int lc = 0;
    for (int i = tid; i < cnt; i += NT_T) {
      const unsigned long long kv = (i < BUF) ? buf[i] : my_spill[i - BUF];
      if ((uint32_t)(kv >> 32) < g_hi) lc++;
    }
    lc = __reduce_add_sync(WARP_MASK, lc);
    if (lane == 0 && lc) atomicAdd(&F->sci[9], lc);
    __syncthreads();
    const int c_sub = F->sci[9];
    if (c_sub >= K && c_sub <= BUF) {
      return gather_stored_dev<NT_T>(F, buf, my_spill, BUF, g_hi, cnt);
    }
    __syncthreads();
  }

  for (int g_it = 0; g_it < 6 && g_lo + 1u < g_hi; g_it++) {
    const uint32_t span_g = g_hi - g_lo;
    const int sh = hist_shift(span_g);
    for (int i = tid; i < NBIN; i += NT_T) F->hist[i] = 0;
    if (tid == 0) F->sci[9] = 0;
    __syncthreads();
    int nlt_l = 0;
    for (int i = tid; i < cnt; i += NT_T) {
      const unsigned long long kv = (i < BUF) ? buf[i] : my_spill[i - BUF];
      const uint32_t uc = (uint32_t)(kv >> 32);
      if (uc < g_hi) {
        if (uc < g_lo) nlt_l++;
        else atomicAdd(&F->hist[(int)((uc - g_lo) >> sh)], 1);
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
      return gather_stored_dev<NT_T>(F, buf, my_spill, BUF, g_hi, cnt);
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

// Compute per-step dm1, dm2, dm3 and sorted byte-0 residue tables (ro[256], symK[256], e0s[256], e0lb[256]).
// Uses exact 4-barrier V-shaped unimodal rank of q0 in [0..255] inside buf (free before candidate collection!).
template <int NT_T>
__device__ __noinline__ void prepare_step_bounds_dev(
    SyAvFixed* F, unsigned long long* buf,
    float x0, float x1, float x2, float x3,
    uint32_t Cp, uint32_t M1, float K256, float u256) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  // Scratch inside buf (4+ KiB free):
  //   buf[0]: atomicMin target for (e0_bits << 8) | q_min
  //   e0_q[256] (float): buf + 16  (1024 B)
  //   off_q[256] (int):  buf + 144 (1024 B)
  //   q_at_rk[256] (u8): buf + 272 (256 B)
  float* const e0_q = reinterpret_cast<float*>(buf + 16);
  int* const off_q = reinterpret_cast<int*>(buf + 144);
  uint8_t* const q_at_rk = reinterpret_cast<uint8_t*>(buf + 272);

  if (tid < 3) F->sci[56 + tid] = 0x7F800000;
  if (tid == 0) buf[0] = ~0ull;
  for (int i = tid; i < 256; i += NT_T) F->hist[i] = 0;
  __syncthreads();

  uint8_t q0_r[2] = {0, 0};
  int pass_i = 0;
  for (int qi = tid; qi < 256; qi += NT_T, pass_i++) {
    const uint32_t q = (uint32_t)qi;
    const float d0 = fmaf(-t256m<0>(q, K256), u256, x0);
    const float e0 = fmaf(d0, d0, 0.f);
    e0_q[qi] = e0;
    unsigned long long key0 = ((unsigned long long)__float_as_uint(e0) << 8) | (unsigned long long)q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      key0 = min(key0, __shfl_xor_sync(WARP_MASK, key0, off));
    }
    if (lane == 0) atomicMin(&buf[0], key0);

    const float d1 = fabsf(fmaf(-t256m<1>(q << 8, K256), u256, x1));
    const float d2 = fabsf(fmaf(-t256m<2>(q << 16, K256), u256, x2));
    const float d3 = fabsf(fmaf(-t256m<3>(q << 24, K256), u256, x3));
    const unsigned k1 = __reduce_min_sync(WARP_MASK, __float_as_uint(d1));
    const unsigned k2 = __reduce_min_sync(WARP_MASK, __float_as_uint(d2));
    const unsigned k3 = __reduce_min_sync(WARP_MASK, __float_as_uint(d3));
    if (lane == 0) {
      atomicMin(reinterpret_cast<unsigned int*>(&F->sci[56]), k1);
      atomicMin(reinterpret_cast<unsigned int*>(&F->sci[57]), k2);
      atomicMin(reinterpret_cast<unsigned int*>(&F->sci[58]), k3);
    }
    const uint32_t qr = syav_word(q * Cp, M1) & 255u;
    q0_r[pass_i] = (uint8_t)qr;
    atomicAdd(&F->hist[qr], 1);
  }
  __syncthreads();

  for (int qi = tid; qi < 256; qi += NT_T) {
    // Exact unimodal rank bijection on [0..255]: e0_q is non-increasing on [0..q_min], non-decreasing on [q_min..255]
    const int q_min = (int)(buf[0] & 255ull);
    const float eq = e0_q[qi];
    int rk;
    if (qi <= q_min) {
      int lo = q_min + 1, hi = 256;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (e0_q[mid] < eq) lo = mid + 1; else hi = mid;
      }
      rk = (q_min - qi) + (lo - (q_min + 1));
    } else {
      int lo = 0, hi = q_min + 1;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (e0_q[mid] <= eq) hi = mid; else lo = mid + 1;
      }
      rk = (qi - (q_min + 1)) + (q_min + 1 - lo);
    }
    q_at_rk[rk] = (uint8_t)qi;
  }
  __syncthreads();

  if (wid == 0) {
    int acc = 0;
    for (int r0 = 0; r0 < 256; r0 += 32) {
      const int qv = (int)q_at_rk[r0 + lane];
      const int cv = F->hist[qv];
      int inc = cv;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(WARP_MASK, inc, off);
        if (lane >= off) inc += y;
      }
      off_q[qv] = acc + (inc - cv);
      acc += __shfl_sync(WARP_MASK, inc, 31);
    }
  }
  __syncthreads();

  const float dm1 = __uint_as_float((uint32_t)F->sci[56]);
  const float dm2 = __uint_as_float((uint32_t)F->sci[57]);
  const float dm3 = __uint_as_float((uint32_t)F->sci[58]);
  pass_i = 0;
  for (int qi = tid; qi < 256; qi += NT_T, pass_i++) {
    const uint32_t qr = (uint32_t)q0_r[pass_i];
    const int pos = atomicAdd(&off_q[qr], 1);
    const float e0 = e0_q[qr];
    const float lb = fmaf(dm3, dm3, fmaf(dm2, dm2, fmaf(dm1, dm1, e0)));
    F->ro[pos] = (uint16_t)qi;
    F->symK[pos] = (uint32_t)qi * Cp;
    F->e0s[pos] = e0;
    F->e0lb[pos] = lb;
    if (pos == 0) {
      F->scf[0] = dm1;
      F->scf[1] = dm2;
      F->scf[2] = dm3;
      F->scf[4] = lb;  // emin0123
    }
  }
  __syncthreads();
}

// Exact tie-fill for non-f0 step: collects all valid candidates strictly < u_lo, then fills == u_lo in strictly
// ascending u = (bk << KS) | sym order up to K (100% bit-exact with pm_viterbi's ascending-u tie-breaker!).
template <int KS>
__device__ __noinline__ int tie_fill_dev(
    SyAvFixed* F, unsigned long long* buf,
    const uint16_t* sbk, const uint16_t* sst, const uint16_t* mem,
    const uint32_t* slotA, const float* bM,
    int nslots, int K, int BUF, uint32_t Cp, uint32_t M1,
    float x0, float x1, float x2, float x3, float K256, float u256,
    uint32_t u_lo, bool end_exact, uint32_t end_u, int cbits, uint32_t cmask, uint32_t cval) {
  constexpr int R = 1 << KS;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float T_cut = __uint_as_float(u_lo);
  auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
    if (end_exact) return u == end_u;
    if (cbits > 0) return (u & cmask) == cval;
    return true;
  };
  auto eval_full = [&](int m0, int m1, uint32_t sK, float Tcap) __attribute__((always_inline)) -> float {
    float best = Tcap;
    for (int m = m0; m < m1; m++) {
      const float M = bM[mem[m]];
      if (M >= best) break;
      const float cst = M + err4m(syav_word(slotA[m] + sK, M1), x0, x1, x2, x3, K256, u256);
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
        u = (bk << KS) | (uint32_t)sym_v;
        ok = valid_u(u);
        if (ok) cst = eval_full(m0, m1, (uint32_t)sym_v * Cp, T_cut);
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
          u = (bk << KS) | (uint32_t)sym_v;
          if (valid_u(u)) {
            const float cst = eval_full(m0, m1, (uint32_t)sym_v * Cp, QINF);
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

// Histogram narrowing fallback (only triggered if spill area overflows without resolving)
template <int KS>
__device__ __noinline__ void hist_fallback_dev(
    SyAvFixed* F, const uint16_t* sbk, const uint16_t* sst, const uint16_t* mem,
    const uint32_t* slotA, const float* bM,
    int nslots, int K, uint32_t Cp, uint32_t M1,
    float x0, float x1, float x2, float x3, float K256, float u256,
    float dm2, float dm3, float emin0123,
    uint32_t u_lo, uint32_t u_hi, bool no_end_filter,
    bool end_exact, uint32_t end_u, int cbits, uint32_t cmask, uint32_t cval) {
  constexpr int N_HI_SYM = 1 << (KS - 8);
  const int tid = threadIdx.x, lane = tid & 31;
  const uint32_t span_u = u_hi - u_lo;
  const int sh_u = hist_shift(span_u);
  const uint32_t Cp256 = Cp << 8;
  for (int i = tid; i < NBIN; i += blockDim.x) F->hist[i] = 0;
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
      if (m_min + emin0123 >= T_hi_f) continue;
      const uint32_t bk = (uint32_t)sbk[s];
      for (int i0 = 0; i0 < 256; i0 += 32) {
        if (m_min + F->e0lb[i0] >= T_hi_f) break;
        const int i = i0 + lane;
        const float lb0 = F->e0lb[i];
        if (m_min + lb0 >= T_hi_f) continue;
        const uint32_t r = (uint32_t)F->ro[i];
        const uint32_t sk0 = F->symK[i];
        const float e0v = F->e0s[i];
        for (int h = 0; h < N_HI_SYM; h++) {
          const uint32_t c = r | ((uint32_t)h << 8);
          const uint32_t u = (bk << KS) | c;
          if (!no_end_filter && !valid_u(u)) continue;
          const uint32_t sK = sk0 + (uint32_t)h * Cp256;
          const uint32_t w0 = syav_word(slotA[m0] + sK, M1);
          const float d1 = fmaf(-t256m<1>(w0, K256), u256, x1);
          const float e01 = fmaf(d1, d1, e0v);
          const float lb2 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
          if (m_min + lb2 >= T_hi_f) continue;
          float best = m_min + err23m(w0, e01, x2, x3, K256, u256);
          if (best > T_hi_f) best = T_hi_f;
          for (int m = m0 + 1; m < m1; m++) {
            const float M = bM[mem[m]];
            if (M + lb2 >= best) break;
            const float cst = M + err23m(syav_word(slotA[m] + sK, M1), e01, x2, x3, K256, u256);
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

// Free first step (st < 0, t == 0) for ALL THREE SyAv codes (t2 LG=24, t2p5 LG=22, t3 LG=20)!
// Uses exact 16-bit 2-weight bound over s16 in [0, 65536), parallel b2 expansion (N_HI = 256 / 64 / 16),
// L41 spill + shift-binned L46 mid-pass tightening, and exact tie-fill (zero truncation!).
template <int KS, int NT_T>
__device__ __noinline__ int free_first_step_dev(
    SyAvFixed* F, unsigned long long* buf, unsigned long long* my_spill,
    int K, int BUF, int SPN, bool have_spill,
    uint32_t Cp, uint32_t M1, float x0, float x1, float x2, float x3, float K256, float u256,
    float dm2, float dm3, float emin0123,
    bool end_exact, uint32_t end_u, int cbits, uint32_t cmask, uint32_t cval) {
  constexpr int LG = 32 - KS;
  constexpr int N_HI = 1 << (LG - 16);  // 256 (t2), 64 (t2p5), 16 (t3)
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const uint32_t Cp16 = Cp << 16;
  const uint32_t cmask16 = cmask & 0xFFFFu;
  const uint32_t cval16 = cval & 0xFFFFu;
  const bool no_end_filter = (!end_exact) && (cbits == 0);

  auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
    if (end_exact) return u == end_u;
    if (cbits > 0) return (u & cmask) == cval;
    return true;
  };

  if (end_exact) {
    if (tid == 0) {
      const float c = err4m(syav_word(end_u * Cp, M1), x0, x1, x2, x3, K256, u256);
      if (c < QINF) {
        buf[0] = ((unsigned long long)__float_as_uint(c) << 32) | (unsigned long long)end_u;
        F->sci[2] = 1;
      } else {
        F->sci[2] = 0;
      }
    }
    __syncthreads();
    return F->sci[2];
  }

  const uint32_t Cp256 = Cp << 8;
  const uint32_t u_base_step = __float_as_uint(fmaxf(emin0123, 0.0f));
  uint32_t u_min16 = u_base_step;

  if (no_end_filter && emin0123 < 100.0f) {
    // Fast 0-probe startup calibrated to 2^LG state density (t2: 16.8M, t2p5: 4.2M, t3: 1.05M) + L46 mid-pass tightening
    if (tid == 0) {
      const float init_span = (KS == 8)
                                  ? ((K <= 512) ? 0.022f : (K <= 1024) ? 0.028f : 0.036f)
                                  : ((KS == 10) ? (0.09f * fmaxf(sqrtf((float)K * (1.0f / 512.0f)), 0.5f))
                                                : (0.28f * fmaxf(sqrtf((float)K * (1.0f / 256.0f)), 0.5f)));
      F->scf[7] = emin0123 + init_span;
      F->sci[5] = (int)u_base_step;
      F->sci[6] = 0x7F800000;
    }
    __syncthreads();
  } else {
    // Extreme scale or end-constrained f0: probe exact [u_min16, u_max16] over valid s16 in [0, 65536)
    uint32_t lmin = 0x7F800000u, lmax = 0u;
    for (int q = tid; q < 65536; q += NT_T) {
      const uint32_t s16 = (uint32_t)q;
      if (cbits > 0 && (s16 & cmask16) != cval16) continue;
      const uint32_t w16 = syav_word(s16 * Cp, M1);
      const float e01 = err01m(w16, x0, x1, K256, u256);
      const float lb16 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
      if (lb16 < QINF) {
        const uint32_t ul = __float_as_uint(lb16);
        if (ul < lmin) lmin = ul;
        if (ul > lmax) lmax = ul;
      }
    }
    lmin = __reduce_min_sync(WARP_MASK, lmin);
    lmax = __reduce_max_sync(WARP_MASK, lmax);
    for (int i = tid; i < NBIN; i += NT_T) F->hist[i] = 0;
    if (tid == 0) { F->sci[14] = 0x7F800000; F->sci[15] = 0; }
    __syncthreads();
    if (lane == 0) {
      atomicMin(reinterpret_cast<unsigned int*>(&F->sci[14]), lmin);
      atomicMax(reinterpret_cast<unsigned int*>(&F->sci[15]), lmax);
    }
    __syncthreads();
    u_min16 = (uint32_t)F->sci[14];
    const uint32_t u_max16 = (uint32_t)F->sci[15];
    if (u_min16 >= 0x7F800000u) return 0;
    if (u_max16 <= u_min16) {
      if (tid == 0) {
        F->scf[7] = QINF;
        F->sci[5] = (int)u_min16;
        F->sci[6] = 0x7F800000;
      }
      __syncthreads();
    } else {
      const int sh_p = hist_shift(u_max16 - u_min16 + 1u);
      for (int q = tid; q < 65536; q += NT_T) {
        const uint32_t s16 = (uint32_t)q;
        if (cbits > 0 && (s16 & cmask16) != cval16) continue;
        const uint32_t w16 = syav_word(s16 * Cp, M1);
        const float e01 = err01m(w16, x0, x1, K256, u256);
        const float lb16 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
        if (lb16 < QINF) {
          atomicAdd(&F->hist[(int)((__float_as_uint(lb16) - u_min16) >> sh_p)], 1);
        }
      }
      __syncthreads();
      const int target_s16 = max(256, min(4096, (K * 24) / N_HI + 128));
      scan_hist_edge(F, target_s16, 0);
      __syncthreads();
      if (tid == 0) {
        const int eb = F->sci[7];
        uint32_t u_t = u_min16 + ((uint32_t)(eb + 1) << sh_p);
        if (u_t <= u_min16) u_t = u_min16 + 1u;
        if (u_t > 0x7F800000u) u_t = 0x7F800000u;
        F->scf[7] = __uint_as_float(u_t);
        F->sci[5] = (int)u_min16;
        F->sci[6] = 0x7F800000;
      }
      __syncthreads();
    }
  }

  for (int iter = 0; iter < 32; iter++) {
    const float T = F->scf[7];
    const uint32_t u_T0 = __float_as_uint(T);
    const uint32_t u_hlo = (u_T0 > u_min16)
                               ? max(u_min16, (u_T0 > 0x08000000u ? (u_T0 - 0x08000000u) : 0u))
                               : u_min16;
    const bool use_l46 = have_spill && (T < QINF) && (u_T0 > u_hlo);
    const int sh_l46 = use_l46 ? hist_shift(u_T0 - u_hlo) : 0;

    if (tid == 0) {
      F->sci[2] = 0;
      F->sci[3] = 0;
      F->sci[11] = (int)u_T0;
      F->sci[12] = K + (K >> 3);
      F->sci[13] = 0;
    }
    if (use_l46) for (int i = tid; i < NBIN; i += NT_T) F->hist[i] = 0;
    __syncthreads();

    auto commit_f0 = [&](bool hit_a, float cst_a, uint32_t u_a,
                         bool hit_b, float cst_b, uint32_t u_b,
                         float& T_work_ref) __attribute__((always_inline)) {
      const unsigned ma = __ballot_sync(WARP_MASK, hit_a);
      const unsigned mb = __ballot_sync(WARP_MASK, hit_b);
      if (!(ma | mb)) return;
      const int pa = __popc(ma), pb = __popc(mb), ptot = pa + pb;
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
          const uint32_t d = (uc > u_hlo) ? (uc - u_hlo) : 0u;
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
          const uint32_t d = (uc > u_hlo) ? (uc - u_hlo) : 0u;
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
            if (hb) { eb = b0 + __ffs(hb) - 1; break; }
            acc += __shfl_sync(WARP_MASK, inc, 31);
          }
          if (lane == 0) {
            if (eb < NBIN - 1) {
              const uint32_t u_new = u_hlo + ((uint32_t)(eb + 1) << sh_l46);
              if (u_new > u_hlo && u_new < u_T0) {
                atomicMin(reinterpret_cast<unsigned int*>(&F->sci[11]), u_new);
              }
            }
            atomicAdd(&F->sci[12], max(128, K >> 2));
            atomicExch(&F->sci[13], 0);
          }
          uint32_t uw = 0;
          if (lane == 0) uw = (uint32_t)atomicAdd(&F->sci[11], 0);
          T_work_ref = __uint_as_float(__shfl_sync(WARP_MASK, uw, 0));
        }
      }
    };

    // Warps claim residues ri in [0..255] in strictly ascending F->e0lb[ri] order!
    // Breaks immediately when F->e0lb[ri] >= T_work (skips 70-95% of all 65,536 s16 values!).
    while (true) {
      int ri = 0;
      uint32_t u_tw = u_T0;
      if (lane == 0) {
        ri = atomicAdd(&F->sci[3], 1);
        if (use_l46) u_tw = (uint32_t)atomicAdd(&F->sci[11], 0);
      }
      ri = __shfl_sync(WARP_MASK, ri, 0);
      if (ri >= 256) break;
      float T_work = use_l46 ? __uint_as_float(__shfl_sync(WARP_MASK, u_tw, 0)) : T;
      if (F->e0lb[ri] >= T_work) break;

      const uint32_t r0_sym = (uint32_t)F->ro[ri];
      if (cbits > 0 && ((r0_sym & (cmask16 & 255u)) != (cval16 & 255u))) continue;
      const uint32_t sk0 = F->symK[ri];
      const float e0v = F->e0s[ri];

      for (int b1_0 = 0; b1_0 < 256; b1_0 += 32) {
        const uint32_t b1 = (uint32_t)(b1_0 + lane);
        const uint32_t s16 = (b1 << 8) | r0_sym;
        bool pass = (cbits == 0) || ((s16 & cmask16) == cval16);
        uint32_t r16 = 0u;
        float e01 = QINF;
        if (pass) {
          r16 = sk0 + b1 * Cp256;
          const uint32_t w16 = syav_word(r16, M1);
          const float d1 = fmaf(-t256m<1>(w16, K256), u256, x1);
          e01 = fmaf(d1, d1, e0v);
          const float lb16 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
          pass = (lb16 < T_work);
        }
        unsigned bb = __ballot_sync(WARP_MASK, pass);
        if constexpr (N_HI == 16) {
          while (bb) {
            const int src_a = __ffs(bb) - 1;
            bb &= bb - 1u;
            const bool has_b = (bb != 0u);
            const int src_b = has_b ? (__ffs(bb) - 1) : src_a;
            if (has_b) bb &= bb - 1u;
            const int src = (lane < 16) ? src_a : src_b;
            const bool act_l = (lane < 16) || has_b;
            const uint32_t s_cur = __shfl_sync(WARP_MASK, s16, src);
            const uint32_t r_cur = __shfl_sync(WARP_MASK, r16, src);
            const float e_cur = __shfl_sync(WARP_MASK, e01, src);
            const uint32_t b2 = (uint32_t)(lane & 15);
            const uint32_t u = (b2 << 16) | s_cur;
            bool ok = act_l && (no_end_filter || valid_u(u));
            float cst = QINF;
            if (ok) {
              cst = err23m(syav_word(r_cur + b2 * Cp16, M1), e_cur, x2, x3, K256, u256);
            }
            const bool hit = ok && (cst < T_work);
            if (__any_sync(WARP_MASK, hit)) {
              commit_f0(hit, cst, u, false, QINF, 0u, T_work);
            }
          }
        } else {
          while (bb) {
            const int src = __ffs(bb) - 1;
            bb &= bb - 1u;
            const uint32_t s_cur = __shfl_sync(WARP_MASK, s16, src);
            const uint32_t r_cur = __shfl_sync(WARP_MASK, r16, src);
            const float e_cur = __shfl_sync(WARP_MASK, e01, src);
            for (uint32_t b2_0 = 0; b2_0 < (uint32_t)N_HI; b2_0 += 64u) {
              const uint32_t b2a = b2_0 + (uint32_t)lane;
              const uint32_t b2b = b2a + 32u;
              const uint32_t ua = (b2a << 16) | s_cur;
              const uint32_t ub = (b2b << 16) | s_cur;
              const float ca = err23m(syav_word(r_cur + b2a * Cp16, M1), e_cur, x2, x3, K256, u256);
              const float cb = err23m(syav_word(r_cur + b2b * Cp16, M1), e_cur, x2, x3, K256, u256);
              const bool ha = (ca < T_work) && (no_end_filter || valid_u(ua));
              const bool hb = (cb < T_work) && (no_end_filter || valid_u(ub));
              if (__any_sync(WARP_MASK, ha || hb)) {
                commit_f0(ha, ca, ua, hb, cb, ub, T_work);
              }
            }
          }
        }
      }
    }
    __syncthreads();

    const int cnt = F->sci[2];
    const uint32_t u_Tfinal = use_l46 ? (uint32_t)F->sci[11] : u_T0;

    if (cnt <= BUF && (cnt >= K || T == QINF)) {
      return cnt;
    }

    if (cnt < K) {
      if (tid == 0) {
        const uint32_t u_hi = (uint32_t)F->sci[6];
        if (u_T0 > (uint32_t)F->sci[5] && u_T0 < u_hi) F->sci[5] = (int)u_T0;
        if (u_hi < 0x7F800000u) {
          const uint32_t u_lo = (uint32_t)F->sci[5];
          F->scf[7] = (u_lo + 1u >= u_hi) ? __uint_as_float(u_hi) : __uint_as_float(u_lo + ((u_hi - u_lo) >> 1));
        } else if (iter >= 8) {
          F->scf[7] = QINF;
        } else {
          const float base_f = __uint_as_float(u_min16);
          const float span = fmaxf(T - base_f, fmaxf(1e-3f, base_f * 1e-4f));
          float next_T = base_f + span * 4.0f;
          if (!(next_T > T)) next_T = __uint_as_float(min(u_T0 + 1u, 0x7F800000u));
          F->scf[7] = next_T;
        }
      }
      __syncthreads();
      continue;
    }

    if (have_spill && cnt <= BUF + SPN) {
      const int resolved = resolve_spill_dev<NT_T>(F, buf, my_spill, BUF, K, cnt, u_base_step, u_T0, u_Tfinal);
      if (resolved > 0) return resolved;
    } else {
      if (tid == 0) {
        if (u_Tfinal < (uint32_t)F->sci[6]) F->sci[6] = (int)u_Tfinal;
      }
      __syncthreads();
    }

    const uint32_t u_lo = (uint32_t)F->sci[5];
    const uint32_t u_hi = (uint32_t)F->sci[6];
    if (u_lo + 1u >= u_hi) {
      // Exact ascending-u tie fill for f0!
      const float T_cut = __uint_as_float(u_lo);
      if (tid == 0) F->sci[2] = 0;
      __syncthreads();
      for (int q = tid; q < 65536; q += NT_T) {
        const uint32_t s16 = (uint32_t)q;
        if (cbits > 0 && (s16 & cmask16) != cval16) continue;
        const uint32_t r16 = s16 * Cp;
        const float e01 = err01m(syav_word(r16, M1), x0, x1, K256, u256);
        if (fmaf(dm3, dm3, fmaf(dm2, dm2, e01)) >= T_cut) continue;
        for (uint32_t b2 = 0; b2 < (uint32_t)N_HI; b2++) {
          const uint32_t u = (b2 << 16) | s16;
          if (!no_end_filter && !valid_u(u)) continue;
          const float cst = err23m(syav_word(r16 + b2 * Cp16, M1), e01, x2, x3, K256, u256);
          if (cst < T_cut) {
            const int idx = atomicAdd(&F->sci[2], 1);
            if (idx < BUF) buf[idx] = ((unsigned long long)__float_as_uint(cst) << 32) | (unsigned long long)u;
          }
        }
      }
      __syncthreads();
      const int n_lt = F->sci[2];
      if (n_lt > BUF) return -1;
      __syncthreads();
      if (wid == 0 && n_lt < K) {
        int out_idx = n_lt;
        const uint32_t NG = 1u << LG;
        for (uint32_t u0 = 0; u0 < NG && out_idx < K; u0 += 32u) {
          const uint32_t u = u0 + (uint32_t)lane;
          bool hit = false;
          if (u < NG && (no_end_filter || valid_u(u))) {
            const float cst = err4m(syav_word(u * Cp, M1), x0, x1, x2, x3, K256, u256);
            hit = (__float_as_uint(cst) == u_lo);
          }
          const unsigned mask = __ballot_sync(WARP_MASK, hit);
          if (mask) {
            const int rk = __popc(mask & ((1u << lane) - 1u));
            if (hit && out_idx + rk < K) {
              buf[out_idx + rk] = ((unsigned long long)u_lo << 32) | (unsigned long long)u;
            }
            out_idx += __popc(mask);
          }
        }
        if (lane == 0) F->sci[2] = min(out_idx, K);
      }
      __syncthreads();
      return F->sci[2];
    }

    // Histogram narrowing over [u_lo, u_hi) pruned by sorted F->e0lb[ri]!
    const int sh_u = hist_shift(u_hi - u_lo);
    for (int i = tid; i < NBIN; i += NT_T) F->hist[i] = 0;
    if (tid == 0) { F->sci[3] = 0; F->sci[9] = 0; }
    __syncthreads();
    const float T_hi_f = __uint_as_float(u_hi);
    while (true) {
      int ri = 0;
      if (lane == 0) ri = atomicAdd(&F->sci[3], 1);
      ri = __shfl_sync(WARP_MASK, ri, 0);
      if (ri >= 256 || F->e0lb[ri] >= T_hi_f) break;
      const uint32_t r0_sym = (uint32_t)F->ro[ri];
      if (cbits > 0 && ((r0_sym & (cmask16 & 255u)) != (cval16 & 255u))) continue;
      const uint32_t sk0 = F->symK[ri];
      const float e0v = F->e0s[ri];
      for (int b1_0 = 0; b1_0 < 256; b1_0 += 32) {
        const uint32_t b1 = (uint32_t)(b1_0 + lane);
        const uint32_t s16 = (b1 << 8) | r0_sym;
        bool pass = (cbits == 0) || ((s16 & cmask16) == cval16);
        uint32_t r16 = 0u;
        float e01 = QINF;
        if (pass) {
          r16 = sk0 + b1 * Cp256;
          const uint32_t w16 = syav_word(r16, M1);
          const float d1 = fmaf(-t256m<1>(w16, K256), u256, x1);
          e01 = fmaf(d1, d1, e0v);
          pass = (fmaf(dm3, dm3, fmaf(dm2, dm2, e01)) < T_hi_f);
        }
        unsigned bb = __ballot_sync(WARP_MASK, pass);
        while (bb) {
          const int src = __ffs(bb) - 1;
          bb &= bb - 1u;
          const uint32_t s_cur = __shfl_sync(WARP_MASK, s16, src);
          const uint32_t r_cur = __shfl_sync(WARP_MASK, r16, src);
          const float e_cur = __shfl_sync(WARP_MASK, e01, src);
          for (uint32_t b2_0 = 0; b2_0 < (uint32_t)N_HI; b2_0 += 32u) {
            const uint32_t b2 = b2_0 + (uint32_t)lane;
            const uint32_t u = (b2 << 16) | s_cur;
            if (b2 < (uint32_t)N_HI && (no_end_filter || valid_u(u))) {
              const float cst = err23m(syav_word(r_cur + b2 * Cp16, M1), e_cur, x2, x3, K256, u256);
              if (cst < T_hi_f) {
                const uint32_t uc = __float_as_uint(cst);
                if (uc < u_lo) atomicAdd(&F->sci[9], 1);
                else atomicAdd(&F->hist[(int)((uc - u_lo) >> sh_u)], 1);
              }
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
  return -1;
}

template <int KS, int NT_T>
__device__ __noinline__ void build_slots_dev(
    SyAvFixed* F, const uint32_t* bG, unsigned long long* buf,
    uint16_t* sbk, uint16_t* sst, uint16_t* mem, int16_t* j_slot, uint32_t* slotA,
    int Kcur, uint32_t maskB, uint32_t maskL, int LB, uint32_t Cp) {
  constexpr int NW_T = NT_T >> 5;
  constexpr int NT_SHIFT = (NT_T == 1024) ? 10 : ((NT_T == 512) ? 9 : ((NT_T == 256) ? 8 : 7));
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (Kcur == 1) {
    if (tid == 0) {
      const uint32_t g0_cur = bG[0];
      sbk[0] = (uint16_t)(g0_cur & maskB);
      sst[0] = 0;
      sst[1] = 1;
      mem[0] = 0;
      j_slot[0] = 0;
      slotA[0] = ((g0_cur << KS) & maskL) * Cp;
      F->sci[1] = 1;
      F->sci[4] = 1;
    }
    __syncthreads();
    return;
  }
  uint32_t* const bkeys32 = reinterpret_cast<uint32_t*>(buf);
  if (Kcur <= 64) {
    for (int j = tid; j < Kcur; j += NT_T) {
      bkeys32[j] = ((bG[j] & maskB) << 12) | (uint32_t)j;
      j_slot[j] = (int16_t)-1;
    }
    __syncthreads();
    bitonic_fast<uint32_t, NT_T>(bkeys32, Kcur);
  } else {
    sort_bkeys32_radix_dev<NT_T>(F, bG, bkeys32, j_slot, Kcur, maskB, LB);
  }
  if (tid == 0) F->sci[1] = 0;

  int ns_base = 0;
  for (int base = 0; base < Kcur; base += NT_T) {
    const int i = base + tid;
    bool is_new = false;
    uint32_t bk = 0;
    uint16_t j_val = 0;
    if (i < Kcur) {
      const uint32_t kv = bkeys32[i];
      bk = kv >> 12;
      j_val = (uint16_t)(kv & 0xFFFu);
      mem[i] = j_val;
      slotA[i] = ((bG[j_val] << KS) & maskL) * Cp;
      is_new = (i == 0) || (bk != (bkeys32[i - 1] >> 12));
    }
    const unsigned m = __ballot_sync(WARP_MASK, is_new);
    const int r_in_warp = __popc(m & ((1u << lane) - 1u));
    if (lane == 0) F->sci[16 + wid] = __popc(m);
    __syncthreads();
    if (wid == 0) {
      int v = (lane < NW_T) ? F->sci[16 + lane] : 0;
      int incl = v;
      #pragma unroll
      for (int off = 1; off < NW_T; off <<= 1) {
        const int y = __shfl_up_sync(WARP_MASK, incl, off);
        if (lane >= off) incl += y;
      }
      if (lane < NW_T) F->sci[16 + lane] = ns_base + (incl - v);
      if (lane == NW_T - 1) F->sci[1] = ns_base + incl;
    }
    __syncthreads();
    if (is_new) {
      const int s = F->sci[16 + wid] + r_in_warp;
      sbk[s] = (uint16_t)bk;
      sst[s] = (uint16_t)i;
      j_slot[j_val] = (int16_t)s;
    }
    ns_base = F->sci[1];
    if (base + NT_T < Kcur) __syncthreads();
  }
  if (tid == 0) sst[ns_base] = (uint16_t)Kcur;
  __syncthreads();

  // Compact j_slot[0..Kcur) into strictly ascending m_min order with zero -1 holes:
  //   - KS==8 / KS==10: j_slot[0..n_single) = pure single-entry slots, j_slot[n_single..nslots) = multi-entry slots
  //   - KS==12:         j_slot[0..nslots)   = all slots in ascending m_min order
  // Reuses F->symK / F->e0s (dead until prepare_step_bounds_dev!) for 64-entry warp prefix offsets.
  // Note: NT_T == 128 is dispatched only for K <= 256 (nchunks <= 2).
  constexpr int MAX_CH = (NT_T == 1024) ? 2 : ((NT_T == 512) ? 4 : ((NT_T == 256) ? 8 : 2));
  int16_t sv[MAX_CH];
  uint8_t cls[MAX_CH];
  unsigned m1_r[MAX_CH], m2_r[MAX_CH];
  int* const w1 = reinterpret_cast<int*>(F->symK);
  int* const w2 = reinterpret_cast<int*>(F->e0s);
  const int nchunks = (Kcur + NT_T - 1) >> NT_SHIFT;
  #pragma unroll
  for (int r = 0; r < MAX_CH; r++) {
    int16_t s = -1;
    uint8_t cl = 0;
    if (r < nchunks) {
      const int j = r * NT_T + tid;
      if (j < Kcur) s = j_slot[j];
      if (s >= 0) {
        if constexpr (KS == 12) cl = 1;
        else cl = (sst[s + 1] == sst[s] + 1) ? 1 : 2;
      }
    }
    sv[r] = s;
    cls[r] = cl;
    m1_r[r] = __ballot_sync(WARP_MASK, cl == 1);
    m2_r[r] = __ballot_sync(WARP_MASK, cl == 2);
    if (lane == 0 && r < nchunks) {
      w1[r * NW_T + wid] = __popc(m1_r[r]);
      if constexpr (KS != 12) w2[r * NW_T + wid] = __popc(m2_r[r]);
    }
  }
  __syncthreads();
  if (wid == 0) {
    const int nw_tot = nchunks * NW_T;
    int acc1 = 0, acc2 = 0;
    for (int b0 = 0; b0 < nw_tot; b0 += 32) {
      const int idx = b0 + lane;
      const int v1 = (idx < nw_tot) ? w1[idx] : 0;
      int inc1 = v1;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(WARP_MASK, inc1, off);
        if (lane >= off) inc1 += y;
      }
      if (idx < nw_tot) w1[idx] = acc1 + (inc1 - v1);
      acc1 += __shfl_sync(WARP_MASK, inc1, 31);
      if constexpr (KS != 12) {
        const int v2 = (idx < nw_tot) ? w2[idx] : 0;
        int inc2 = v2;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int y = __shfl_up_sync(WARP_MASK, inc2, off);
          if (lane >= off) inc2 += y;
        }
        if (idx < nw_tot) w2[idx] = acc2 + (inc2 - v2);
        acc2 += __shfl_sync(WARP_MASK, inc2, 31);
      }
    }
    if (lane == 0) F->sci[4] = acc1;
  }
  __syncthreads();
  const int n_single = F->sci[4];
  const unsigned lane_mask = (1u << lane) - 1u;
  #pragma unroll
  for (int r = 0; r < MAX_CH; r++) {
    if (r < nchunks) {
      if (cls[r] == 1) {
        j_slot[w1[r * NW_T + wid] + __popc(m1_r[r] & lane_mask)] = sv[r];
      } else if constexpr (KS != 12) {
        if (cls[r] == 2) {
          j_slot[n_single + w2[r * NW_T + wid] + __popc(m2_r[r] & lane_mask)] = sv[r];
        }
      }
    }
  }
  __syncthreads();
}

template <int KS, int NT_T>
__device__ __noinline__ void parents_and_update_dev(
    SyAvFixed* F, const unsigned long long* buf,
    const uint16_t* sbk, const uint16_t* sst, const uint16_t* mem, const uint32_t* slotA,
    uint32_t* bG, float* bM,
    uint32_t* __restrict__ gl_or_bt, uint16_t* __restrict__ gp,
    size_t step_off, int Knext, int nslots, int t, bool f0, bool is_raw, bool used_tie_fill,
    float base_f_step, uint32_t maskG, uint32_t Cp, uint32_t M1,
    float x0, float x1, float x2, float x3, float K256, float u256) {
  constexpr uint32_t SYM_MASK = (1u << KS) - 1u;
  const int tid = threadIdx.x;
  for (int k = tid; k < Knext; k += NT_T) {
    const unsigned long long kv = buf[k];
    const uint32_t u = (uint32_t)(kv & 0xFFFFFFFFu);
    int best_j = 0;
    if (!f0) {
      const uint32_t bk = u >> KS;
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
        const float bv = __uint_as_float((uint32_t)(kv >> 32));
        const uint32_t sK = sym_v * Cp;
        const uint32_t w0 = syav_word(slotA[m0] + sK, M1);
        const float e01 = err01m(w0, x0, x1, K256, u256);
        float mn = bM[mem[m0]] + err23m(w0, e01, x2, x3, K256, u256);
        best_j = (int)mem[m0];
        if (mn != bv) {
          for (int m = m0 + 1; m < m1; m++) {
            const float cst = bM[mem[m]] + err23m(syav_word(slotA[m] + sK, M1), e01, x2, x3, K256, u256);
            if (cst < mn) {
              mn = cst;
              best_j = (int)mem[m];
            }
            if (cst == bv) {
              best_j = (int)mem[m];
              break;
            }
          }
        }
      }
    }
    if (is_raw) {
      gl_or_bt[step_off + k] = u;
      gp[step_off + k] = (uint16_t)best_j;
    } else {
      gl_or_bt[step_off + k] = f0 ? u : (((uint32_t)best_j << 12) | (u & SYM_MASK));
    }
  }
  __syncthreads();

  for (int k = tid; k < Knext; k += NT_T) {
    const unsigned long long kv = buf[k];
    bG[k] = (uint32_t)(kv & 0xFFFFFFFFu) & maskG;
    bM[k] = __uint_as_float((uint32_t)(kv >> 32));
  }
  if (tid == 0) {
    F->sci[0] = Knext;
    if (!f0 && !used_tie_fill && Knext > 1) {
      const float mk_next = __uint_as_float((uint32_t)(buf[Knext - 1] >> 32));
      const float exc = fmaxf(mk_next - base_f_step, 1e-4f);
      F->scf[6] = (t <= 1) ? exc : (0.35f * F->scf[6] + 0.65f * exc);
    }
  }
  __syncthreads();
}

template <int NT_T>
__device__ __noinline__ void min_key_buf_dev(SyAvFixed* F, unsigned long long* buf, int n_collected) {
  constexpr int NW_T = NT_T >> 5;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  unsigned long long best = ~0ull;
  for (int i = tid; i < n_collected; i += NT_T) {
    best = min(best, buf[i]);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    best = min(best, __shfl_xor_sync(WARP_MASK, best, off));
  }
  unsigned long long* const wbuf = reinterpret_cast<unsigned long long*>(F->symK);
  if (lane == 0) wbuf[wid] = best;
  __syncthreads();
  if (wid == 0) {
    best = (lane < NW_T) ? wbuf[lane] : ~0ull;
    #pragma unroll
    for (int off = NW_T >> 1; off > 0; off >>= 1) {
      best = min(best, __shfl_xor_sync(WARP_MASK, best, off));
    }
    if (lane == 0) buf[0] = best;
  }
  __syncthreads();
}

template <int KS, int NT_T>
__device__ __noinline__ void parents_and_update_pass1_dev(
    SyAvFixed* F, const unsigned long long* buf,
    const uint16_t* sbk, const uint16_t* sst, const uint16_t* mem, const uint32_t* slotA,
    uint32_t* bG, float* bM, uint32_t* anc,
    int b, int t, int n, int h_pass1, int Knext, int nslots, bool f0, bool used_tie_fill,
    float base_f_step, uint32_t maskG, uint32_t Cp, uint32_t M1,
    float x0, float x1, float x2, float x3, float K256, float u256,
    uint32_t* __restrict__ overlap_out, int* __restrict__ status_out) {
  constexpr uint32_t SYM_MASK = (1u << KS) - 1u;
  constexpr int MAX_R = (NT_T == 1024) ? 2 : ((NT_T == 512) ? 4 : ((NT_T == 256) ? 8 : 2));
  const int tid = threadIdx.x;

  if (t < h_pass1) {
    for (int k = tid; k < Knext; k += NT_T) {
      const unsigned long long kv = buf[k];
      const uint32_t u = (uint32_t)(kv & 0xFFFFFFFFu) & maskG;
      bG[k] = u;
      bM[k] = __uint_as_float((uint32_t)(kv >> 32));
      if (t == h_pass1 - 1) anc[k] = u;
    }
    if (tid == 0) {
      F->sci[0] = Knext;
      if (!f0 && !used_tie_fill && Knext > 1) {
        const float mk_next = __uint_as_float((uint32_t)(buf[Knext - 1] >> 32));
        const float exc = fmaxf(mk_next - base_f_step, 1e-4f);
        F->scf[6] = (t <= 1) ? exc : (0.35f * F->scf[6] + 0.65f * exc);
      }
    }
    __syncthreads();
    return;
  }

  if (t == n - 1) {
    if (tid == 0) {
      const unsigned long long kv = buf[0];
      const uint32_t u = (uint32_t)(kv & 0xFFFFFFFFu);
      const uint32_t bk = u >> KS;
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
        const float bv = __uint_as_float((uint32_t)(kv >> 32));
        const uint32_t sK = sym_v * Cp;
        const uint32_t w0 = syav_word(slotA[m0] + sK, M1);
        const float e01 = err01m(w0, x0, x1, K256, u256);
        float mn = bM[mem[m0]] + err23m(w0, e01, x2, x3, K256, u256);
        best_j = (int)mem[m0];
        if (mn != bv) {
          for (int m = m0 + 1; m < m1; m++) {
            const float cst = bM[mem[m]] + err23m(syav_word(slotA[m] + sK, M1), e01, x2, x3, K256, u256);
            if (cst < mn) {
              mn = cst;
              best_j = (int)mem[m];
            }
            if (cst == bv) {
              best_j = (int)mem[m];
              break;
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
  #pragma unroll
  for (int r = 0; r < MAX_R; r++) {
    const int k = r * NT_T + tid;
    if (k < Knext) {
      const unsigned long long kv = buf[k];
      const uint32_t u = (uint32_t)(kv & 0xFFFFFFFFu);
      const uint32_t bk = u >> KS;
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
        const float bv = __uint_as_float((uint32_t)(kv >> 32));
        const uint32_t sK = sym_v * Cp;
        const uint32_t w0 = syav_word(slotA[m0] + sK, M1);
        const float e01 = err01m(w0, x0, x1, K256, u256);
        float mn = bM[mem[m0]] + err23m(w0, e01, x2, x3, K256, u256);
        best_j = (int)mem[m0];
        if (mn != bv) {
          for (int m = m0 + 1; m < m1; m++) {
            const float cst = bM[mem[m]] + err23m(syav_word(slotA[m] + sK, M1), e01, x2, x3, K256, u256);
            if (cst < mn) {
              mn = cst;
              best_j = (int)mem[m];
            }
            if (cst == bv) {
              best_j = (int)mem[m];
              break;
            }
          }
        }
      }
      my_anc[r] = anc[best_j];
    }
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < MAX_R; r++) {
    const int k = r * NT_T + tid;
    if (k < Knext) {
      const unsigned long long kv = buf[k];
      bG[k] = (uint32_t)(kv & 0xFFFFFFFFu) & maskG;
      bM[k] = __uint_as_float((uint32_t)(kv >> 32));
      anc[k] = my_anc[r];
    }
  }
  if (tid == 0) {
    F->sci[0] = Knext;
    if (!used_tie_fill && Knext > 1) {
      const float mk_next = __uint_as_float((uint32_t)(buf[Knext - 1] >> 32));
      const float exc = fmaxf(mk_next - base_f_step, 1e-4f);
      F->scf[6] = (t <= 1) ? exc : (0.35f * F->scf[6] + 0.65f * exc);
    }
  }
  __syncthreads();
}

template <int KS, int NT_T>
__device__ __noinline__ void finalize_dev(
    SyAvFixed* F, unsigned long long* buf, const float* bM,
    const uint32_t* __restrict__ gl_or_bt,
    int b, int n, int K, int st, bool free0, bool is_raw, uint32_t maskG, uint32_t maskL,
    int64_t* __restrict__ states_out, int* __restrict__ status_out, float* __restrict__ gc_out) {
  constexpr uint32_t SYM_MASK = (1u << KS) - 1u;
  const int tid = threadIdx.x;
  if (is_raw) {
    const int Kc = F->sci[0];
    for (int j = tid; j < K; j += NT_T) gc_out[(size_t)b * (size_t)K + j] = (j < Kc) ? bM[j] : QINF;
    if (tid == 0) status_out[b] = 0;
    return;
  }
  uint32_t* const us = reinterpret_cast<uint32_t*>(buf);
  uint16_t* const syms = reinterpret_cast<uint16_t*>(us + ((n + 3) & ~3));
  if (tid == 0) {
    int j = 0;
    const int t_stop = free0 ? 1 : 0;
    for (int t = n - 1; t >= t_stop; t--) {
      const size_t step_off = ((size_t)b * (size_t)n + (size_t)t) * (size_t)K;
      const uint32_t entry = gl_or_bt[step_off + j];
      syms[t] = (uint16_t)(entry & SYM_MASK);
      j = (int)(entry >> 12);
    }
    uint32_t g;
    if (free0) {
      const uint32_t u0 = gl_or_bt[((size_t)b * (size_t)n) * (size_t)K + j];
      us[0] = u0;
      g = u0 & maskG;
      for (int t = 1; t < n; t++) {
        g = ((g << KS) | (uint32_t)syms[t]) & maskG;
        us[t] = g;
      }
    } else {
      g = (uint32_t)st & maskG;
      for (int t = 0; t < n; t++) {
        g = ((g << KS) | (uint32_t)syms[t]) & maskG;
        us[t] = g;
      }
    }
    status_out[b] = 0;
  }
  __syncthreads();
  for (int t = tid; t < n; t += NT_T) {
    const uint32_t prev = (t == 0) ? (free0 ? (us[0] >> KS) : ((uint32_t)st & maskG)) : us[t - 1];
    states_out[(size_t)b * (size_t)n + t] = (int64_t)(((prev << KS) | (us[t] & SYM_MASK)) & maskL);
  }
}

// SyAv register-spill elimination, direct multi-entry candidate passes, and 256-thread 4-blk/SM dispatch
// adapted from mattbelli's Apache-2.0 FITQ upstream speedup patch.
// On pre-Ampere (sm_70 Volta), isolating the candidate pass in a __noinline__ helper eliminates heavy register
// spilling across outer step phases; on Ampere+ (sm_80+), inlining avoids ABI parameter stack overhead.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define SYAV_CAND_ATTR __noinline__
#else
#define SYAV_CAND_ATTR __forceinline__
#endif

__device__ SYAV_CAND_ATTR void cand_ks10_pass_dev(
    SyAvFixed* F, unsigned long long* buf, unsigned long long* my_spill,
    const uint16_t* sbk, const uint16_t* sst, const uint16_t* mem,
    const int16_t* j_slot, const uint32_t* slotA, const float* bM,
    int nslots, int n_single, int K, int BUF, int SPN, bool have_spill,
    bool use_l46, uint32_t u_T0, uint32_t u_hlo, int sh_l46, float T,
    uint32_t Cp, uint32_t M1, float x0, float x1, float x2, float x3,
    float K256, float u256, float dm2, float dm3, float emin0123,
    bool no_end_filter, bool end_exact, uint32_t end_u, int cbits, uint32_t cmask, uint32_t cval) {
  const int lane = threadIdx.x & 31;
  const uint32_t Cp256 = Cp << 8;
  const uint32_t h2 = (uint32_t)(lane & 3);
  const uint32_t h2_bits = h2 << 8;
  const uint32_t h2Cp = h2 * Cp256;

  auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
    if (end_exact) return u == end_u;
    if (cbits > 0) return (u & cmask) == cval;
    return true;
  };

  auto commit_hits = [&](bool hit_a, float cst_a, uint32_t u_a,
                         bool hit_b, float cst_b, uint32_t u_b,
                         float& T_work_ref) __attribute__((always_inline)) {
    const unsigned ma = __ballot_sync(WARP_MASK, hit_a);
    const unsigned mb = __ballot_sync(WARP_MASK, hit_b);
    if (!(ma | mb)) return;
    const int pa = __popc(ma), pb = __popc(mb), ptot = pa + pb;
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
        const uint32_t d = (uc > u_hlo) ? (uc - u_hlo) : 0u;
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
        const uint32_t d = (uc > u_hlo) ? (uc - u_hlo) : 0u;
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
          if (hb) { eb = b0 + __ffs(hb) - 1; break; }
          acc += __shfl_sync(WARP_MASK, inc, 31);
        }
        if (lane == 0) {
          if (eb < NBIN - 1) {
            const uint32_t u_new = u_hlo + ((uint32_t)(eb + 1) << sh_l46);
            if (u_new > u_hlo && u_new < u_T0) {
              atomicMin(reinterpret_cast<unsigned int*>(&F->sci[11]), u_new);
            }
          }
          atomicAdd(&F->sci[12], max(128, K >> 3));
          atomicExch(&F->sci[13], 0);
        }
      }
      uint32_t uw = 0u;
      if (lane == 0) uw = (uint32_t)atomicAdd(&F->sci[11], 0);
      T_work_ref = __uint_as_float(__shfl_sync(WARP_MASK, uw, 0));
    }
  };

  // Phase 1: 8 consecutive pure single-entry slots x 4 h2 in parallel (4x finer load balance, uniform SMEM broadcast, 2x residue ILP)
  if (no_end_filter) {
    while (true) {
      int idx0 = 0;
      uint32_t u_tw = u_T0;
      if (lane == 0) {
        idx0 = atomicAdd(&F->sci[3], 8);
        if (use_l46) u_tw = (uint32_t)atomicAdd(&F->sci[11], 0);
      }
      idx0 = __shfl_sync(WARP_MASK, idx0, 0);
      if (idx0 >= n_single) break;
      float T_work = use_l46 ? __uint_as_float(__shfl_sync(WARP_MASK, u_tw, 0)) : T;
      const int idx = idx0 + (lane >> 2);
      bool act_slot = (idx < n_single);
      float m_min = QINF;
      uint32_t sA_h = 0u, bk_sh = 0u;
      if (act_slot) {
        const int s = (int)j_slot[idx];
        const int m0 = (int)sst[s];
        m_min = bM[mem[m0]];
        if (m_min + emin0123 < T_work) {
          sA_h = slotA[m0] + h2Cp;
          bk_sh = ((uint32_t)sbk[s] << 10) | h2_bits;
        } else {
          act_slot = false;
        }
      }
      if (!__any_sync(WARP_MASK, act_slot)) break;
      for (int i = 0; i < 256; i += 2) {
        const bool act_a = act_slot && (m_min + F->e0lb[i] < T_work);
        if (!__any_sync(WARP_MASK, act_a)) break;
        const bool act_b = act_slot && (m_min + F->e0lb[i + 1] < T_work);
        const uint32_t wa = syav_word(sA_h + F->symK[i], M1);
        const uint32_t wb = syav_word(sA_h + F->symK[i + 1], M1);
        const float e0a = F->e0s[i], e0b = F->e0s[i + 1];
        const float d1a = fmaf(-t256m<1>(wa, K256), u256, x1);
        const float d1b = fmaf(-t256m<1>(wb, K256), u256, x1);
        const float e1a = fmaf(d1a, d1a, e0a), e1b = fmaf(d1b, d1b, e0b);
        const float d2a = fmaf(-t256m<2>(wa, K256), u256, x2);
        const float d2b = fmaf(-t256m<2>(wb, K256), u256, x2);
        const float e2a = fmaf(d2a, d2a, e1a), e2b = fmaf(d2b, d2b, e1b);
        const float d3a = fmaf(-t256m<3>(wa, K256), u256, x3);
        const float d3b = fmaf(-t256m<3>(wb, K256), u256, x3);
        const float ca = m_min + fmaf(d3a, d3a, e2a);
        const float cb = m_min + fmaf(d3b, d3b, e2b);
        const bool ha = act_a && (ca < T_work);
        const bool hb = act_b && (cb < T_work);
        if (__any_sync(WARP_MASK, ha || hb)) {
          commit_hits(ha, ca, bk_sh | (uint32_t)F->ro[i], hb, cb, bk_sh | (uint32_t)F->ro[i + 1], T_work);
        }
      }
    }
  }

  // Phase 2 (or all slots when end-constrained): direct multi-entry evaluation (zero __fns queue register bloat)
  if (!no_end_filter || n_single < nslots) {
    const int start_idx = no_end_filter ? n_single : 0;
    const int r_off = lane >> 2;
    while (true) {
      int k_m = 0;
      uint32_t u_tw = u_T0;
      if (lane == 0) {
        k_m = atomicAdd(&F->sci[52], 1);
        if (use_l46) u_tw = (uint32_t)atomicAdd(&F->sci[11], 0);
      }
      const int idx = start_idx + __shfl_sync(WARP_MASK, k_m, 0);
      if (idx >= nslots) break;
      float T_work = use_l46 ? __uint_as_float(__shfl_sync(WARP_MASK, u_tw, 0)) : T;
      const int s = (int)j_slot[idx];
      const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
      const float m_min = bM[mem[m0]];
      if (m_min + emin0123 >= T_work) {
        if (no_end_filter) break;
        continue;
      }
      const uint32_t bk_sh = ((uint32_t)sbk[s] << 10) | h2_bits;
      const uint32_t sA0 = slotA[m0];
      for (int r0 = 0; r0 < 256; r0 += 8) {
        if (m_min + F->e0lb[r0] >= T_work) break;
        const int ri = r0 + r_off;
        const uint32_t r = (uint32_t)F->ro[ri];
        const uint32_t u = bk_sh | r;
        float best = T_work;
        if ((m_min + F->e0lb[ri] < T_work) && (no_end_filter || valid_u(u))) {
          const uint32_t sKh = F->symK[ri] + h2Cp;
          const uint32_t w0 = syav_word(sA0 + sKh, M1);
          const float d1 = fmaf(-t256m<1>(w0, K256), u256, x1);
          const float e01 = fmaf(d1, d1, F->e0s[ri]);
          const float lb2 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
          if (m_min + lb2 < best) {
            const float c0 = m_min + err23m(w0, e01, x2, x3, K256, u256);
            if (c0 < best) best = c0;
            for (int m = m0 + 1; m < m1; m++) {
              const float M = bM[mem[m]];
              if (M + lb2 >= best) break;
              const float cst = M + err23m(syav_word(slotA[m] + sKh, M1), e01, x2, x3, K256, u256);
              if (cst < best) best = cst;
            }
          }
        }
        const bool hit = (best < T_work);
        if (__any_sync(WARP_MASK, hit)) {
          commit_hits(hit, best, u, false, QINF, 0u, T_work);
        }
      }
    }
  }
}

__device__ SYAV_CAND_ATTR void cand_ks12_pass_dev(
    SyAvFixed* F, unsigned long long* buf, unsigned long long* my_spill,
    const uint16_t* sbk, const uint16_t* sst, const uint16_t* mem,
    const int16_t* j_slot, const uint32_t* slotA, const float* bM,
    int nslots, int K, int BUF, int SPN, bool have_spill,
    bool use_l46, uint32_t u_T0, uint32_t u_hlo, int sh_l46, float T,
    uint32_t Cp, uint32_t M1, float x0, float x1, float x2, float x3,
    float K256, float u256, float dm2, float dm3, float emin0123,
    bool no_end_filter, bool end_exact, uint32_t end_u, int cbits, uint32_t cmask, uint32_t cval) {
  const int lane = threadIdx.x & 31;
  const uint32_t Cp256 = Cp << 8;
  const uint32_t h4 = (uint32_t)(lane & 15);
  const uint32_t h4_bits = h4 << 8;
  const uint32_t h4Cp = h4 * Cp256;
  const int r_off = lane >> 4;

  auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
    if (end_exact) return u == end_u;
    if (cbits > 0) return (u & cmask) == cval;
    return true;
  };

  auto commit_hits = [&](bool hit_a, float cst_a, uint32_t u_a,
                         bool hit_b, float cst_b, uint32_t u_b,
                         float& T_work_ref) __attribute__((always_inline)) {
    const unsigned ma = __ballot_sync(WARP_MASK, hit_a);
    const unsigned mb = __ballot_sync(WARP_MASK, hit_b);
    if (!(ma | mb)) return;
    const int pa = __popc(ma), pb = __popc(mb), ptot = pa + pb;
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
        const uint32_t d = (uc > u_hlo) ? (uc - u_hlo) : 0u;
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
        const uint32_t d = (uc > u_hlo) ? (uc - u_hlo) : 0u;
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
          if (hb) { eb = b0 + __ffs(hb) - 1; break; }
          acc += __shfl_sync(WARP_MASK, inc, 31);
        }
        if (lane == 0) {
          if (eb < NBIN - 1) {
            const uint32_t u_new = u_hlo + ((uint32_t)(eb + 1) << sh_l46);
            if (u_new > u_hlo && u_new < u_T0) {
              atomicMin(reinterpret_cast<unsigned int*>(&F->sci[11]), u_new);
            }
          }
          atomicAdd(&F->sci[12], max(128, K >> 3));
          atomicExch(&F->sci[13], 0);
        }
      }
      uint32_t uw = 0u;
      if (lane == 0) uw = (uint32_t)atomicAdd(&F->sci[11], 0);
      T_work_ref = __uint_as_float(__shfl_sync(WARP_MASK, uw, 0));
    }
  };

  // Compacted j_slot[0..nslots) in strictly ascending m_min order; direct multi-entry without __fns queue bloat
  while (true) {
    int idx = 0;
    uint32_t u_tw = u_T0;
    if (lane == 0) {
      idx = atomicAdd(&F->sci[3], 1);
      if (use_l46) u_tw = (uint32_t)atomicAdd(&F->sci[11], 0);
    }
    idx = __shfl_sync(WARP_MASK, idx, 0);
    if (idx >= nslots) break;
    float T_work = use_l46 ? __uint_as_float(__shfl_sync(WARP_MASK, u_tw, 0)) : T;
    const int s = (int)j_slot[idx];
    const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
    const float m_min = bM[mem[m0]];
    if (m_min + emin0123 >= T_work) break;
    const uint32_t bk_sh = ((uint32_t)sbk[s] << 12) | h4_bits;
    const uint32_t sA0 = slotA[m0];
    if (m1 == m0 + 1 && no_end_filter) {
      const uint32_t sA0_h = sA0 + h4Cp;
      for (int r0 = 0; r0 < 256; r0 += 4) {
        if (m_min + F->e0lb[r0] >= T_work) break;
        const bool do_b = (m_min + F->e0lb[r0 + 2] < T_work);
        const int ria = r0 + r_off;
        const bool acta = (m_min + F->e0lb[ria] < T_work);
        if (do_b) {
          const int rib = r0 + 2 + r_off;
          const bool actb = (m_min + F->e0lb[rib] < T_work);
          const uint32_t wa = syav_word(sA0_h + F->symK[ria], M1);
          const uint32_t wb = syav_word(sA0_h + F->symK[rib], M1);
          const float e0a = F->e0s[ria], e0b = F->e0s[rib];
          const float d1a = fmaf(-t256m<1>(wa, K256), u256, x1);
          const float d1b = fmaf(-t256m<1>(wb, K256), u256, x1);
          const float e1a = fmaf(d1a, d1a, e0a), e1b = fmaf(d1b, d1b, e0b);
          const float d2a = fmaf(-t256m<2>(wa, K256), u256, x2);
          const float d2b = fmaf(-t256m<2>(wb, K256), u256, x2);
          const float e2a = fmaf(d2a, d2a, e1a), e2b = fmaf(d2b, d2b, e1b);
          const float d3a = fmaf(-t256m<3>(wa, K256), u256, x3);
          const float d3b = fmaf(-t256m<3>(wb, K256), u256, x3);
          const float ca = m_min + fmaf(d3a, d3a, e2a);
          const float cb = m_min + fmaf(d3b, d3b, e2b);
          const bool ha = acta && (ca < T_work);
          const bool hb = actb && (cb < T_work);
          if (__any_sync(WARP_MASK, ha || hb)) {
            commit_hits(ha, ca, bk_sh | (uint32_t)F->ro[ria], hb, cb, bk_sh | (uint32_t)F->ro[rib], T_work);
          }
        } else {
          float ca = QINF;
          bool ha = false;
          if (acta) {
            ca = m_min + err123m(syav_word(sA0_h + F->symK[ria], M1), F->e0s[ria], x1, x2, x3, K256, u256);
            ha = (ca < T_work);
          }
          if (__any_sync(WARP_MASK, ha)) {
            commit_hits(ha, ca, bk_sh | (uint32_t)F->ro[ria], false, QINF, 0u, T_work);
          }
          break;
        }
      }
    } else if (cbits == 8) {
      const uint32_t r_fix = cval & 255u;
      const uint32_t c_cur = r_fix | h4_bits;
      const bool act_l = (lane < 16);
      float best = T_work;
      if (act_l) {
        const uint32_t sK = c_cur * Cp;
        const uint32_t w0 = syav_word(sA0 + sK, M1);
        const float e01 = err01m(w0, x0, x1, K256, u256);
        const float lb2 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
        if (m_min + lb2 < best) {
          const float c0 = m_min + err23m(w0, e01, x2, x3, K256, u256);
          if (c0 < best) best = c0;
          for (int m = m0 + 1; m < m1; m++) {
            const float M = bM[mem[m]];
            if (M + lb2 >= best) break;
            const float cst = M + err23m(syav_word(slotA[m] + sK, M1), e01, x2, x3, K256, u256);
            if (cst < best) best = cst;
          }
        }
      }
      const bool hit = act_l && (best < T_work);
      if (__any_sync(WARP_MASK, hit)) {
        commit_hits(hit, best, bk_sh | r_fix, false, QINF, 0u, T_work);
      }
    } else {
      // Multi-entry t3 (NBK=256 -> K/256 entries/slot): preserve __fns warp-register compaction queue
      // so passing candidates pack to 32 active lanes before scanning m0+1..m1 (avoids 30-68% sm_80 regression).
      uint32_t q_c = 0u, q_w0 = 0u;
      float q_e01 = 0.f, q_lb2 = QINF;
      int q_cnt = 0;

      auto flush_q12 = [&](int cnt_q) __attribute__((always_inline)) {
        float best = T_work;
        if (lane < cnt_q) {
          const float c0 = m_min + err23m(q_w0, q_e01, x2, x3, K256, u256);
          if (c0 < best) best = c0;
          if (m0 + 1 < m1) {
            const uint32_t sK = q_c * Cp;
            for (int m = m0 + 1; m < m1; m++) {
              const float M = bM[mem[m]];
              if (M + q_lb2 >= best) break;
              const float cst = M + err23m(syav_word(slotA[m] + sK, M1), q_e01, x2, x3, K256, u256);
              if (cst < best) best = cst;
            }
          }
        }
        const bool hit = (lane < cnt_q) && (best < T_work);
        if (__any_sync(WARP_MASK, hit)) {
          commit_hits(hit, best, ((uint32_t)sbk[s] << 12) | q_c, false, QINF, 0u, T_work);
        }
      };

      for (int r0 = 0; r0 < 256; r0 += 2) {
        if (m_min + F->e0lb[r0] >= T_work) break;
        const int ri = r0 + r_off;
        const uint32_t r = (uint32_t)F->ro[ri];
        const uint32_t c_cur = r | h4_bits;
        const uint32_t u_cur = bk_sh | r;
        bool pass2 = (m_min + F->e0lb[ri] < T_work) && (no_end_filter || valid_u(u_cur));
        uint32_t w0_cur = 0u;
        float e01_cur = QINF, lb2_cur = QINF;
        if (pass2) {
          w0_cur = syav_word(sA0 + F->symK[ri] + h4Cp, M1);
          const float d1 = fmaf(-t256m<1>(w0_cur, K256), u256, x1);
          e01_cur = fmaf(d1, d1, F->e0s[ri]);
          lb2_cur = fmaf(dm3, dm3, fmaf(dm2, dm2, e01_cur));
          pass2 = (m_min + lb2_cur < T_work);
        }
        const unsigned bb = __ballot_sync(WARP_MASK, pass2);
        const int np = __popc(bb);
        if (np) {
          const int take = min(np, 32 - q_cnt);
          const int dst_off = lane - q_cnt;
          const bool in_fill = (dst_off >= 0 && dst_off < take);
          const int src1 = in_fill ? (int)__fns(bb, 0, (unsigned)(dst_off + 1)) : 0;
          const uint32_t fc1 = __shfl_sync(WARP_MASK, c_cur, src1);
          const uint32_t fw1 = __shfl_sync(WARP_MASK, w0_cur, src1);
          const float fe1 = __shfl_sync(WARP_MASK, e01_cur, src1);
          const float fl1 = __shfl_sync(WARP_MASK, lb2_cur, src1);
          if (in_fill) { q_c = fc1; q_w0 = fw1; q_e01 = fe1; q_lb2 = fl1; }
          q_cnt += take;
          if (q_cnt == 32) {
            flush_q12(32);
            q_cnt = np - take;
            if (q_cnt > 0) {
              const bool in_rem = (lane < q_cnt);
              const int src2 = in_rem ? (int)__fns(bb, 0, (unsigned)(take + lane + 1)) : 0;
              const uint32_t fc2 = __shfl_sync(WARP_MASK, c_cur, src2);
              const uint32_t fw2 = __shfl_sync(WARP_MASK, w0_cur, src2);
              const float fe2 = __shfl_sync(WARP_MASK, e01_cur, src2);
              const float fl2 = __shfl_sync(WARP_MASK, lb2_cur, src2);
              if (in_rem) { q_c = fc2; q_w0 = fw2; q_e01 = fe2; q_lb2 = fl2; }
            }
          }
        }
      }
      if (q_cnt > 0) flush_q12(q_cnt);
    }
  }
}

// Opt L11 (kS=12, NLO=16): factor byte-0/byte-1 evaluation by bk_lo = bk & 15!
// Because bits 0..15 of ((g << 12) | c) * Cp depend only on (bk & 15, c), all <= 256 slots collapse to 16
// bk_lo buckets for Stage-1 2-weight pruning (up to 16x fewer e01 evaluations). Surviving (bk_lo, c) pairs
// compact into a warp-register queue and fan out to matching slots in Stage-2 for exact err23m evaluation.
template <int NT_T>
__device__ SYAV_CAND_ATTR void cand_ks12_l11_pass_dev(
    SyAvFixed* F, unsigned long long* buf, unsigned long long* my_spill,
    const uint8_t* lo_slots, const float* lo_mn, int* pf_lo, const uint16_t* lo_st,
    const uint16_t* sbk, const uint16_t* sst, const uint16_t* mem,
    const uint32_t* slotA, const float* bM,
    int K, int BUF, int SPN, bool have_spill,
    bool use_l46, uint32_t u_T0, uint32_t u_hlo, int sh_l46, float T,
    uint32_t Cp, uint32_t M1, float x1, float x2, float x3,
    float K256, float u256, float dm2, float dm3) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const uint32_t Cp256 = Cp << 8;

  if (wid == 0 && lane < 16) {
    int nr = 0;
    if (lo_st[lane] < lo_st[lane + 1]) {
      const float mn = lo_mn[lane];
      if (mn + F->e0lb[0] < T) {
        int lo_b = 0, hi_b = 256;
        while (lo_b < hi_b) {
          const int mid = (lo_b + hi_b) >> 1;
          if (mn + F->e0lb[mid] < T) lo_b = mid + 1; else hi_b = mid;
        }
        nr = lo_b;
      }
    }
    int inc = nr;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int y = __shfl_up_sync(WARP_MASK_LO16, inc, off);
      if (lane >= off) inc += y;
    }
    pf_lo[lane] = inc - nr;
    if (lane == 15) pf_lo[16] = inc;
  }
  __syncthreads();

  const int tot_pairs = pf_lo[16];
  const int tot_syms = tot_pairs << 4;
  const int tot_pad = ((tot_syms + NT_T - 1) / NT_T) * NT_T;
  const int my_pf = pf_lo[lane & 15];
  const float my_lmn = lo_mn[lane & 15];
  const uint32_t my_bkCp = (uint32_t)(lane & 15) * (Cp << 12);
  const uint32_t h4 = (uint32_t)(lane & 15);
  const uint32_t h4Cp = h4 * Cp256;
  const int half_off = lane & 16;

  float T_work = T;
  uint32_t q_bc = 0u;
  float q_e01 = 0.f;
  int q_cnt = 0;

  auto flush_l11 = [&](int cnt_q) __attribute__((always_inline)) {
    if (lane < cnt_q) {
      const uint32_t bk_lo = q_bc >> 12;
      const uint32_t c = q_bc & 0xFFFu;
      const uint32_t c_prod = c * Cp;
      const float lb2 = fmaf(dm3, dm3, fmaf(dm2, dm2, q_e01));
      const int ka = (int)lo_st[bk_lo], kb = (int)lo_st[bk_lo + 1];
      for (int ki = ka; ki < kb; ki++) {
        const int s = (int)lo_slots[ki];
        const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
        const float m_min_s = bM[mem[m0]];
        if (m_min_s + lb2 >= T_work) continue;
        const uint32_t bk = (uint32_t)sbk[s];
        const uint32_t u = (bk << 12) | c;
        float best = T_work;
        if (m1 == m0 + 1) {
          const float cst = m_min_s + err23m(syav_word(slotA[m0] + c_prod, M1), q_e01, x2, x3, K256, u256);
          if (cst < best) best = cst;
        } else {
          for (int m = m0; m < m1; m++) {
            const float M = bM[mem[m]];
            if (M + lb2 >= best) break;
            const float cst = M + err23m(syav_word(slotA[m] + c_prod, M1), q_e01, x2, x3, K256, u256);
            if (cst < best) best = cst;
          }
        }
        if (best < T_work) {
          const int idx_w = atomicAdd(&F->sci[2], 1);
          const uint32_t uc = __float_as_uint(best);
          const unsigned long long kv = ((unsigned long long)uc << 32) | (unsigned long long)u;
          if (idx_w < BUF) buf[idx_w] = kv;
          else if (have_spill && idx_w < BUF + SPN) my_spill[idx_w - BUF] = kv;
          if (use_l46) {
            const uint32_t d = (uc > u_hlo) ? (uc - u_hlo) : 0u;
            atomicAdd(&F->hist[min(NBIN - 1, (int)(d >> sh_l46))], 1);
          }
        }
      }
    }
    if (use_l46) {
      int do_ret = 0;
      if (lane == 0) {
        const int cur_n = atomicAdd(&F->sci[2], 0);
        const int trig = atomicAdd(&F->sci[12], 0);
        if (cur_n >= trig && atomicCAS(&F->sci[13], 0, 1) == 0) do_ret = 1;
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
          if (hb) { eb = b0 + __ffs(hb) - 1; break; }
          acc += __shfl_sync(WARP_MASK, inc, 31);
        }
        if (lane == 0) {
          if (eb < NBIN - 1) {
            const uint32_t u_new = u_hlo + ((uint32_t)(eb + 1) << sh_l46);
            if (u_new > u_hlo && u_new < u_T0) {
              atomicMin(reinterpret_cast<unsigned int*>(&F->sci[11]), u_new);
            }
          }
          atomicAdd(&F->sci[12], max(64, K >> 2));
          atomicExch(&F->sci[13], 0);
        }
      }
      uint32_t uw = 0u;
      if (lane == 0) uw = (uint32_t)atomicAdd(&F->sci[11], 0);
      T_work = __uint_as_float(__shfl_sync(WARP_MASK, uw, 0));
    }
  };

  for (int si = tid; si < tot_pad; si += NT_T) {
    const int pi = (si < tot_syms) ? (si >> 4) : 0;
    const unsigned bm_pf = __ballot_sync(WARP_MASK, my_pf <= pi);
    const int bk_lo = __popc(half_off ? (bm_pf >> 16) : (bm_pf & 0xFFFFu)) - 1;
    const int sh_src = half_off | bk_lo;
    const int pf_base = __shfl_sync(WARP_MASK, my_pf, sh_src);
    const float lmn_v = __shfl_sync(WARP_MASK, my_lmn, sh_src);
    const uint32_t bkCp_v = __shfl_sync(WARP_MASK, my_bkCp, sh_src);

    bool surv = false;
    uint32_t bc_cur = 0u;
    float e01_cur = QINF;
    if (si < tot_syms) {
      const int rk = pi - pf_base;
      const uint32_t r = (uint32_t)F->ro[rk];
      const uint32_t c_val = r | (h4 << 8);
      bc_cur = ((uint32_t)bk_lo << 12) | c_val;
      const uint32_t w_lo = syav_word(bkCp_v + F->symK[rk] + h4Cp, M1);
      const float d1 = fmaf(-t256m<1>(w_lo, K256), u256, x1);
      e01_cur = fmaf(d1, d1, F->e0s[rk]);
      const float lb2 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01_cur));
      surv = (lmn_v + lb2 < T_work);
    }
    const unsigned bb = __ballot_sync(WARP_MASK, surv);
    const int np = __popc(bb);
    if (np) {
      const int take = min(np, 32 - q_cnt);
      const int dst_off = lane - q_cnt;
      const bool in_fill = (dst_off >= 0 && dst_off < take);
      const int src1 = in_fill ? (int)__fns(bb, 0, (unsigned)(dst_off + 1)) : 0;
      const uint32_t fbc1 = __shfl_sync(WARP_MASK, bc_cur, src1);
      const float fe1 = __shfl_sync(WARP_MASK, e01_cur, src1);
      if (in_fill) { q_bc = fbc1; q_e01 = fe1; }
      q_cnt += take;
      if (q_cnt == 32) {
        flush_l11(32);
        q_cnt = np - take;
        if (q_cnt > 0) {
          const bool in_rem = (lane < q_cnt);
          const int src2 = in_rem ? (int)__fns(bb, 0, (unsigned)(take + lane + 1)) : 0;
          const uint32_t fbc2 = __shfl_sync(WARP_MASK, bc_cur, src2);
          const float fe2 = __shfl_sync(WARP_MASK, e01_cur, src2);
          if (in_rem) { q_bc = fbc2; q_e01 = fe2; }
        }
      }
    }
  }
  if (q_cnt > 0) flush_l11(q_cnt);
}

template <int KS, int NT_T, bool PASS1_ANC = false>
__device__ __forceinline__ void syav_fwd_impl(
    const float* __restrict__ X,
    const int* __restrict__ cstart,
    const int* __restrict__ cend,
    int B, int n, int K, int BUF, int buf_in_smem, int par0,
    SyAvArgs a,
    uint32_t* __restrict__ gl_or_bt,
    uint16_t* __restrict__ gp,
    unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out,
    int* __restrict__ status_out,
    float* __restrict__ gc_out,
    int h_pass1 = 0,
    int anc_in_smem = 0,
    uint32_t* __restrict__ anc_global = nullptr,
    uint32_t* __restrict__ overlap_out = nullptr) {
  constexpr int NW_T = NT_T >> 5;
  constexpr int R = 1 << KS;
  constexpr uint32_t SYM_MASK = (uint32_t)(R - 1);
  constexpr int NBK = 1 << (32 - 2 * KS);
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const SyAvLay L(K, n, buf_in_smem ? BUF : 0, NBK, (PASS1_ANC && anc_in_smem) ? K : 0);
  extern __shared__ __align__(16) unsigned char smem_raw[];

  SyAvFixed* const F = reinterpret_cast<SyAvFixed*>(smem_raw);
  auto p_xstep  = [&](int step) __attribute__((always_inline)) { return X + ((size_t)b * (size_t)n + (size_t)step) * 4; };
  auto p_bG     = [&]() __attribute__((always_inline)) { return reinterpret_cast<uint32_t*>(smem_raw + L.bG); };
  auto p_bM     = [&]() __attribute__((always_inline)) { return reinterpret_cast<float*>(smem_raw + L.bM); };
  auto p_sbk    = [&]() __attribute__((always_inline)) { return reinterpret_cast<uint16_t*>(smem_raw + L.sbk); };
  auto p_sst    = [&]() __attribute__((always_inline)) { return reinterpret_cast<uint16_t*>(smem_raw + L.sst); };
  auto p_mem    = [&]() __attribute__((always_inline)) { return reinterpret_cast<uint16_t*>(smem_raw + L.mem); };
  auto p_j_slot = [&]() __attribute__((always_inline)) { return reinterpret_cast<int16_t*>(smem_raw + L.j_slot); };
  auto p_slotA  = [&]() __attribute__((always_inline)) { return reinterpret_cast<uint32_t*>(smem_raw + L.slotA); };
  auto p_buf    = [&]() __attribute__((always_inline)) {
    return buf_in_smem ? reinterpret_cast<unsigned long long*>(smem_raw + L.buf)
                       : (gbuf_all + (size_t)b * (size_t)BUF);
  };

  // 0. In-kernel non-finite guard (-999999) + L1 cache warmup of X[b]
  int bad_x = 0;
  for (int i = tid; i < n * 4; i += NT_T) {
    if (!isfinite(X[(size_t)b * (size_t)(n * 4) + i])) bad_x = 1;
  }
  if (__syncthreads_or(bad_x)) {
    if (tid == 0) status_out[b] = -999999;
    return;
  }

  const int st = cstart ? cstart[b] : -1;
  const int en = PASS1_ANC ? -1 : (cend ? cend[b] : -1);
  const bool free0 = (st < 0);
  const bool is_raw = PASS1_ANC ? false : (gc_out != nullptr);
  const bool have_spill = (a.spn > 0) && (a.spill != nullptr) && (BUF <= 8 * NT_T) && (BUF <= 4096);
  if (tid == 0) {
    F->sci[0] = 0;
    if (st >= 0) {
      p_bG()[0] = (uint32_t)st & a.maskG;
      p_bM()[0] = 0.0f;
      F->sci[0] = 1;
    }
    F->scf[6] = 2.0f;
    if (have_spill) {
      int sp = b % a.nres;
      while (atomicCAS(&a.spf[sp], 0, 1) != 0) sp = (sp + 1 < a.nres) ? (sp + 1) : 0;
      F->sci[10] = sp;
    } else {
      F->sci[10] = 0;
    }
  }
  __syncthreads();

  uint32_t* const anc = PASS1_ANC
      ? (anc_in_smem
             ? reinterpret_cast<uint32_t*>(smem_raw + L.anc)
             : (anc_global + (size_t)(have_spill ? F->sci[10] : b) * (size_t)K))
      : nullptr;

#define RELEASE_SPILL                                      \
  do {                                                     \
    if (have_spill) {                                      \
      __threadfence();                                     \
      __syncthreads();                                     \
      if (tid == 0) atomicExch(&a.spf[F->sci[10]], 0);     \
    }                                                      \
  } while (0)

  for (int t = 0; t < n; t++) {
    const int ph = (t + par0) & 3;
    const uint32_t Cp = a.K0[ph];
    const bool f0 = free0 && (t == 0);
    const int Kcur = F->sci[0];

    // 1. Group current beam via 4-barrier bucket-radix sort + parallel slot build
    if (!f0) {
      build_slots_dev<KS, NT_T>(F, p_bG(), p_buf(), p_sbk(), p_sst(), p_mem(), p_j_slot(), p_slotA(),
                                Kcur, a.maskB, a.maskL, a.LB, Cp);
    }

    // 2. Per-step bounds & sorted byte-0 residue table (4-barrier exact unimodal sort)
    {
      const float* const xs_t = p_xstep(t);
      prepare_step_bounds_dev<NT_T>(F, p_buf(), xs_t[0], xs_t[1], xs_t[2], xs_t[3], Cp, a.M1, a.K256, a.u256);
    }

    const int nslots = f0 ? 0 : F->sci[1];
    const int n_single = f0 ? 0 : F->sci[4];
    const float Mmin = f0 ? 0.0f : p_bM()[0];
    const float base_f_step = Mmin + F->scf[4];
    const int cdd = n - 1 - t;
    const bool end_exact = (en >= 0) && (t == n - 1);
    const uint32_t end_u = (uint32_t)en & a.maskG;
    const int cbits = (en >= 0 && cdd >= 1 && a.LG - cdd * KS > 0) ? (a.LG - cdd * KS) : 0;
    const uint32_t cmask = cbits > 0 ? ((cbits >= 32) ? 0xFFFFFFFFu : ((1u << cbits) - 1u)) : 0u;
    const uint32_t cval = cbits > 0 ? (((uint32_t)en >> (cdd * KS)) & cmask) : 0u;
    const bool no_end_filter = (!end_exact) && (cbits == 0);

    int n_collected = 0;
    bool used_tie_fill = false;

    if (f0) {
      const float* const xs_t = p_xstep(t);
      unsigned long long* const my_spill = have_spill ? (a.spill + (size_t)F->sci[10] * (size_t)a.spn) : nullptr;
      n_collected = free_first_step_dev<KS, NT_T>(F, p_buf(), my_spill, K, BUF, have_spill ? a.spn : 0, have_spill,
                                                  Cp, a.M1, xs_t[0], xs_t[1], xs_t[2], xs_t[3], a.K256, a.u256,
                                                  F->scf[1], F->scf[2], F->scf[4],
                                                  end_exact, end_u, cbits, cmask, cval);
      if (n_collected < 0) {
        if (tid == 0) status_out[b] = -100000 - t;
        RELEASE_SPILL;
        return;
      }
    } else {
      // 3. Ascending-M candidate collection with specialized KS=8/10/12 inner loops + L41 spill + L46 tightening
      const float* const xs_t = p_xstep(t);
      const float x0 = xs_t[0], x1 = xs_t[1], x2 = xs_t[2], x3 = xs_t[3];
      const float dm2 = F->scf[1], dm3 = F->scf[2], emin0123 = F->scf[4];
      const float K256 = a.K256, u256 = a.u256;
      const uint32_t M1 = a.M1, Cp256 = Cp << 8;
      const float base_f = base_f_step;
      const uint32_t u_base_step = __float_as_uint(fmaxf(base_f, 0.0f));
      if (tid == 0) {
        const long long max_cand = end_exact ? 1ll
                                             : (cbits >= KS) ? (long long)nslots
                                             : (cbits >= 8)  ? ((long long)nslots << (KS - 8))
                                                             : ((long long)nslots * (long long)R);
        if (max_cand <= BUF) {
          F->scf[7] = QINF;
        } else {
          const float t_pred = base_f + F->scf[6] * a.tmul;
          const float t_min = base_f + fmaxf(1e-4f, base_f * 1e-6f);
          float T0 = fmaxf(t_pred, t_min);
          if (!(T0 > base_f)) T0 = __uint_as_float(min(u_base_step + 1u, 0x7F800000u));
          F->scf[7] = T0;
        }
        F->sci[5] = (int)u_base_step;
        F->sci[6] = 0x7F800000;
      }
      __syncthreads();

      const float* const bM = p_bM();
      const uint16_t* const sbk = p_sbk();
      const uint16_t* const sst = p_sst();
      const uint16_t* const mem = p_mem();
      const int16_t* const j_slot = p_j_slot();
      const uint32_t* const slotA = p_slotA();
      unsigned long long* const buf = p_buf();
      unsigned long long* const my_spill = have_spill ? (a.spill + (size_t)F->sci[10] * (size_t)a.spn) : nullptr;
      const int SPN = have_spill ? a.spn : 0;

      auto valid_u = [&](uint32_t u) __attribute__((always_inline)) -> bool {
        if (end_exact) return u == end_u;
        if (cbits > 0) return (u & cmask) == cval;
        return true;
      };

      // Opt L11 (KS==12, NLO=16): group slots by bk_lo = bk & 15 inside dead bG (>=512 B for K in 128..256, 0 extra SMEM).
      // At K >= 512 (2-4+ members/slot across 16 slots/bucket), upstream multi-entry cand_ks12_pass_dev is faster.
      const bool use_l11_12 = (KS == 12) && (K >= 128) && (K <= 256) && (Kcur > 1) && (nslots <= 256) && no_end_filter;
      if constexpr (KS == 12) {
        if (use_l11_12) {
          uint8_t* const lo_slots = reinterpret_cast<uint8_t*>(p_bG());
          float* const lo_mn = reinterpret_cast<float*>(p_bG()) + 64;
          uint16_t* const lo_st = reinterpret_cast<uint16_t*>(p_bG()) + 194;
          if (tid < 16) F->sci[32 + tid] = 0;
          __syncthreads();
          for (int s = tid; s < nslots; s += NT_T) {
            atomicAdd(&F->sci[32 + ((int)sbk[s] & 15)], 1);
          }
          __syncthreads();
          if (wid == 0 && lane < 16) {
            const int c = F->sci[32 + lane];
            int inc = c;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
              const int y = __shfl_up_sync(WARP_MASK_LO16, inc, off);
              if (lane >= off) inc += y;
            }
            const int ex = inc - c;
            lo_st[lane] = (uint16_t)ex;
            F->sci[32 + lane] = ex;
            if (lane == 15) lo_st[16] = (uint16_t)inc;
          }
          __syncthreads();
          for (int s = tid; s < nslots; s += NT_T) {
            const int bl = (int)sbk[s] & 15;
            const int pos = atomicAdd(&F->sci[32 + bl], 1);
            lo_slots[pos] = (uint8_t)s;
          }
          __syncthreads();
          if (tid < 16) {
            const int a0 = (int)lo_st[tid], a1 = (int)lo_st[tid + 1];
            float mn = QINF;
            for (int ki = a0; ki < a1; ki++) {
              const int s = (int)lo_slots[ki];
              const float mv = bM[mem[sst[s]]];
              if (mv < mn) mn = mv;
            }
            lo_mn[tid] = mn;
          }
          __syncthreads();
        }
      }

      for (int iter = 0; iter < 32; iter++) {
        const float T = F->scf[7];
        const uint32_t u_T0 = __float_as_uint(T);
        const uint32_t u_hlo = (u_T0 > u_base_step)
                                   ? max(u_base_step, (u_T0 > 0x08000000u ? (u_T0 - 0x08000000u) : 0u))
                                   : u_base_step;
        const bool use_l46 = have_spill && (T < QINF) && (u_T0 > u_hlo);
        const int sh_l46 = use_l46 ? hist_shift(u_T0 - u_hlo) : 0;

        if (tid == 0) {
          F->sci[2] = 0;
          F->sci[3] = 0;
          F->sci[52] = 0;
          F->sci[11] = (int)u_T0;
          F->sci[12] = K + (K >> 3);
          F->sci[13] = 0;
        }
        if (use_l46) for (int i = tid; i < NBIN; i += NT_T) F->hist[i] = 0;
        __syncthreads();

        auto commit_hits = [&](bool hit_a, float cst_a, uint32_t u_a,
                               bool hit_b, float cst_b, uint32_t u_b,
                               float& T_work_ref) __attribute__((always_inline)) {
          const unsigned ma = __ballot_sync(WARP_MASK, hit_a);
          const unsigned mb = __ballot_sync(WARP_MASK, hit_b);
          if (!(ma | mb)) return;
          const int pa = __popc(ma), pb = __popc(mb), ptot = pa + pb;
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
              const uint32_t d = (uc > u_hlo) ? (uc - u_hlo) : 0u;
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
              const uint32_t d = (uc > u_hlo) ? (uc - u_hlo) : 0u;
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
                if (hb) { eb = b0 + __ffs(hb) - 1; break; }
                acc += __shfl_sync(WARP_MASK, inc, 31);
              }
              if (lane == 0) {
                if (eb < NBIN - 1) {
                  const uint32_t u_new = u_hlo + ((uint32_t)(eb + 1) << sh_l46);
                  if (u_new > u_hlo && u_new < u_T0) {
                    atomicMin(reinterpret_cast<unsigned int*>(&F->sci[11]), u_new);
                  }
                }
                atomicAdd(&F->sci[12], max(128, K >> 3));
                atomicExch(&F->sci[13], 0);
              }
            }
            uint32_t uw = 0u;
            if (lane == 0) uw = (uint32_t)atomicAdd(&F->sci[11], 0);
            T_work_ref = __uint_as_float(__shfl_sync(WARP_MASK, uw, 0));
          }
        };

        // Fast-path for constrained end steps fixing >= KS bits (<= 1 valid symbol per slot!)
        if (end_exact || cbits >= KS) {
          const uint32_t fix_sym = end_exact ? (end_u & SYM_MASK) : (cval & SYM_MASK);
          const uint32_t sK = fix_sym * Cp;
          const uint32_t bk_mask = end_exact ? a.maskB : ((cbits > KS) ? ((1u << (cbits - KS)) - 1u) : 0u);
          const uint32_t bk_val  = end_exact ? (end_u >> KS) : ((cbits > KS) ? (cval >> KS) : 0u);
          for (int s0 = 0; s0 < nslots; s0 += NT_T) {
            const int s = s0 + tid;
            bool ok = (s < nslots);
            uint32_t u = 0;
            float best = T;
            if (ok) {
              const uint32_t bk = (uint32_t)sbk[s];
              ok = ((bk & bk_mask) == bk_val);
              if (ok) {
                u = (bk << KS) | fix_sym;
                const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
                for (int m = m0; m < m1; m++) {
                  const float M = bM[mem[m]];
                  if (M >= best) break;
                  const float cst = M + err4m(syav_word(slotA[m] + sK, M1), x0, x1, x2, x3, K256, u256);
                  if (cst < best) best = cst;
                }
              }
            }
            const bool hit = ok && (best < T);
            if (__any_sync(WARP_MASK, hit)) {
              float Tw_dummy = T;
              commit_hits(hit, best, u, false, QINF, 0u, Tw_dummy);
            }
          }
        } else if (Kcur == 1 && KS >= 10) {
          // Early step t=0 of constrained start (Kcur==1, nslots==1) for t2p5 & t3: all warps split residues!
          const uint32_t bk = (uint32_t)sbk[0];
          const uint32_t sA = slotA[0];
          const float m_min = bM[0];
          float T_work = T;
          if constexpr (KS == 12) {
            for (int i = wid; i < 256; i += NW_T) {
              if (m_min + F->e0lb[i] >= T_work) break;
              const uint32_t r = (uint32_t)F->ro[i];
              const uint32_t sk = F->symK[i];
              const float e0v = F->e0s[i];
              const bool act = (lane < 16);
              const uint32_t c = r | ((uint32_t)(lane & 15) << 8);
              const uint32_t u = (bk << 12) | c;
              const bool ok = act && (no_end_filter || valid_u(u));
              float cst = QINF;
              if (ok) cst = m_min + err123m(syav_word(sA + sk + (uint32_t)(lane & 15) * Cp256, M1), e0v, x1, x2, x3, K256, u256);
              const bool hit = ok && (cst < T_work);
              if (__any_sync(WARP_MASK, hit)) commit_hits(hit, cst, u, false, QINF, 0u, T_work);
            }
          } else {
            for (int r0 = wid * 8; r0 < 256; r0 += NW_T * 8) {
              if (m_min + F->e0lb[r0] >= T_work) break;
              const int ri = r0 + (lane >> 2);
              const int h2 = lane & 3;
              bool ok = (ri < 256) && (m_min + F->e0lb[ri] < T_work);
              uint32_t u = 0;
              float cst = QINF;
              if (ok) {
                const uint32_t c = (uint32_t)F->ro[ri] | ((uint32_t)h2 << 8);
                u = (bk << 10) | c;
                ok = no_end_filter || valid_u(u);
                if (ok) cst = m_min + err123m(syav_word(sA + F->symK[ri] + (uint32_t)h2 * Cp256, M1), F->e0s[ri], x1, x2, x3, K256, u256);
              }
              const bool hit = ok && (cst < T_work);
              if (__any_sync(WARP_MASK, hit)) commit_hits(hit, cst, u, false, QINF, 0u, T_work);
            }
          }
        } else if constexpr (KS == 8) {
          // ---- t2 (kS=8, R=256, LB=16, NBK=65536) ----
          if (no_end_filter) {
            // Phase 1: 1-slot-per-lane over 32 consecutive pure single-entry slots in ascending m_min order!
            // Uniform broadcast SMEM loads (0 bank conflicts) + exact per-residue break (0 wasted tail lanes!).
            while (true) {
              int idx0 = 0;
              uint32_t u_tw = u_T0;
              if (lane == 0) {
                idx0 = atomicAdd(&F->sci[3], 32);
                if (use_l46) u_tw = (uint32_t)atomicAdd(&F->sci[11], 0);
              }
              idx0 = __shfl_sync(WARP_MASK, idx0, 0);
              if (idx0 >= n_single) break;
              float T_work = use_l46 ? __uint_as_float(__shfl_sync(WARP_MASK, u_tw, 0)) : T;
              const int idx = idx0 + lane;
              bool act_slot = (idx < n_single);
              float m_min = QINF;
              uint32_t sA = 0u, bk = 0u;
              if (act_slot) {
                const int s = (int)j_slot[idx];
                const int m0 = (int)sst[s];
                m_min = bM[mem[m0]];
                if (m_min + emin0123 < T_work) {
                  sA = slotA[m0];
                  bk = (uint32_t)sbk[s];
                } else {
                  act_slot = false;
                }
              }
              if (!__any_sync(WARP_MASK, act_slot)) break;
              for (int i = 0; i < 256; i += 2) {
                const float lb_a = F->e0lb[i];
                const bool act_a = act_slot && (m_min + lb_a < T_work);
                if (!__any_sync(WARP_MASK, act_a)) break;
                const float lb_b = F->e0lb[i + 1];
                const bool act_b = act_slot && (m_min + lb_b < T_work);
                const uint32_t sk_a = F->symK[i], sk_b = F->symK[i + 1];
                const float e0_a = F->e0s[i], e0_b = F->e0s[i + 1];
                const uint32_t wa = syav_word(sA + sk_a, M1);
                const uint32_t wb = syav_word(sA + sk_b, M1);
                const float d1a = fmaf(-t256m<1>(wa, K256), u256, x1);
                const float d1b = fmaf(-t256m<1>(wb, K256), u256, x1);
                const float e1a = fmaf(d1a, d1a, e0_a), e1b = fmaf(d1b, d1b, e0_b);
                const float d2a = fmaf(-t256m<2>(wa, K256), u256, x2);
                const float d2b = fmaf(-t256m<2>(wb, K256), u256, x2);
                const float e2a = fmaf(d2a, d2a, e1a), e2b = fmaf(d2b, d2b, e1b);
                const float d3a = fmaf(-t256m<3>(wa, K256), u256, x3);
                const float d3b = fmaf(-t256m<3>(wb, K256), u256, x3);
                const float csta = m_min + fmaf(d3a, d3a, e2a);
                const float cstb = m_min + fmaf(d3b, d3b, e2b);
                const bool ha = act_a && (csta < T_work);
                const bool hb = act_b && (cstb < T_work);
                if (__any_sync(WARP_MASK, ha || hb)) {
                  const uint32_t ro_a = (uint32_t)F->ro[i];
                  const uint32_t ro_b = (uint32_t)F->ro[i + 1];
                  commit_hits(ha, csta, (bk << 8) | ro_a, hb, cstb, (bk << 8) | ro_b, T_work);
                }
              }
            }
            // Phase 2: zero-barrier rollover into rare multi-entry slots (e012 reuse across slot entries!)
            if (n_single < nslots) {
              while (true) {
                int k_m = 0;
                uint32_t u_tw = u_T0;
                if (lane == 0) {
                  k_m = atomicAdd(&F->sci[52], 1);
                  if (use_l46) u_tw = (uint32_t)atomicAdd(&F->sci[11], 0);
                }
                const int idx = n_single + __shfl_sync(WARP_MASK, k_m, 0);
                if (idx >= nslots) break;
                float T_work = use_l46 ? __uint_as_float(__shfl_sync(WARP_MASK, u_tw, 0)) : T;
                const int s = (int)j_slot[idx];
                const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
                const float m_min = bM[mem[m0]];
                if (m_min + emin0123 >= T_work) break;
                const uint32_t bk = (uint32_t)sbk[s];
                for (int i0 = 0; i0 < 256; i0 += 32) {
                  if (m_min + F->e0lb[i0] >= T_work) break;
                  const int i = i0 + lane;
                  float best = T_work;
                  if (m_min + F->e0lb[i] < T_work) {
                    const uint32_t sk = F->symK[i];
                    const uint32_t w0 = syav_word(slotA[m0] + sk, M1);
                    const float d1 = fmaf(-t256m<1>(w0, K256), u256, x1);
                    const float e1 = fmaf(d1, d1, F->e0s[i]);
                    const float d2 = fmaf(-t256m<2>(w0, K256), u256, x2);
                    const float e012 = fmaf(d2, d2, e1);
                    const float lb3 = fmaf(dm3, dm3, e012);
                    if (m_min + lb3 < T_work) {
                      const float c0 = m_min + err3m(w0, e012, x3, K256, u256);
                      if (c0 < best) best = c0;
                      for (int m = m0 + 1; m < m1; m++) {
                        const float M = bM[mem[m]];
                        if (M + lb3 >= best) break;
                        const float cst = M + err3m(syav_word(slotA[m] + sk, M1), e012, x3, K256, u256);
                        if (cst < best) best = cst;
                      }
                    }
                  }
                  const bool hit = (best < T_work);
                  if (__any_sync(WARP_MASK, hit)) {
                    commit_hits(hit, best, (bk << 8) | (uint32_t)F->ro[i], false, QINF, 0u, T_work);
                  }
                }
              }
            }
          } else {
            // End-constrained t2 step (0 < cbits < 8)
            while (true) {
              int idx = 0;
              uint32_t u_tw = u_T0;
              if (lane == 0) {
                idx = atomicAdd(&F->sci[3], 1);
                if (use_l46) u_tw = (uint32_t)atomicAdd(&F->sci[11], 0);
              }
              idx = __shfl_sync(WARP_MASK, idx, 0);
              if (idx >= nslots) break;
              float T_work = use_l46 ? __uint_as_float(__shfl_sync(WARP_MASK, u_tw, 0)) : T;
              const int s = (int)j_slot[idx];
              const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
              const float m_min = bM[mem[m0]];
              if (m_min + emin0123 >= T_work) continue;
              const uint32_t bk = (uint32_t)sbk[s];
              for (int i0 = 0; i0 < 256; i0 += 32) {
                if (m_min + F->e0lb[i0] >= T_work) break;
                const int i = i0 + lane;
                const uint32_t u = (bk << 8) | (uint32_t)F->ro[i];
                const bool ok = valid_u(u);
                float best = T_work;
                if (ok && (m_min + F->e0lb[i] < T_work)) {
                  const uint32_t sk = F->symK[i];
                  const uint32_t w0 = syav_word(slotA[m0] + sk, M1);
                  const float d1 = fmaf(-t256m<1>(w0, K256), u256, x1);
                  const float e1 = fmaf(d1, d1, F->e0s[i]);
                  const float d2 = fmaf(-t256m<2>(w0, K256), u256, x2);
                  const float e012 = fmaf(d2, d2, e1);
                  const float lb3 = fmaf(dm3, dm3, e012);
                  if (m_min + lb3 < T_work) {
                    const float c0 = m_min + err3m(w0, e012, x3, K256, u256);
                    if (c0 < best) best = c0;
                    for (int m = m0 + 1; m < m1; m++) {
                      const float M = bM[mem[m]];
                      if (M + lb3 >= best) break;
                      const float cst = M + err3m(syav_word(slotA[m] + sk, M1), e012, x3, K256, u256);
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
          }
        } else if constexpr (KS == 10) {
          cand_ks10_pass_dev(
              F, buf, my_spill, sbk, sst, mem, j_slot, slotA, bM,
              nslots, n_single, K, BUF, SPN, have_spill,
              use_l46, u_T0, u_hlo, sh_l46, T,
              Cp, M1, x0, x1, x2, x3, K256, u256, dm2, dm3, emin0123,
              no_end_filter, end_exact, end_u, cbits, cmask, cval);
        } else {
          uint8_t* const lo_slots = reinterpret_cast<uint8_t*>(p_bG());
          float* const lo_mn = reinterpret_cast<float*>(p_bG()) + 64;
          int* const pf_lo = reinterpret_cast<int*>(p_bG()) + 80;
          uint16_t* const lo_st = reinterpret_cast<uint16_t*>(p_bG()) + 194;
          if constexpr (NT_T == 128) {
            if (use_l11_12) {
              cand_ks12_l11_pass_dev<128>(
                  F, buf, my_spill, lo_slots, lo_mn, pf_lo, lo_st,
                  sbk, sst, mem, slotA, bM,
                  K, BUF, SPN, have_spill,
                  use_l46, u_T0, u_hlo, sh_l46, T,
                  Cp, M1, x1, x2, x3, K256, u256, dm2, dm3);
            } else {
              // For KS==12 (LG=20) with K in 128..256, end_exact/cbits>=12 and Kcur==1 are handled above,
              // so the only remaining constrained step is t=n-2 (cbits==8, 16 candidates per slot).
              const uint32_t r_fix = cval & 255u;
              const uint32_t h4_bits = (uint32_t)(lane & 15) << 8;
              const uint32_t c_cur = r_fix | h4_bits;
              const uint32_t sK = c_cur * Cp;
              const bool act_l = (lane < 16);
              while (true) {
                int idx = 0;
                uint32_t u_tw = u_T0;
                if (lane == 0) {
                  idx = atomicAdd(&F->sci[3], 1);
                  if (use_l46) u_tw = (uint32_t)atomicAdd(&F->sci[11], 0);
                }
                idx = __shfl_sync(WARP_MASK, idx, 0);
                if (idx >= nslots) break;
                float T_work = use_l46 ? __uint_as_float(__shfl_sync(WARP_MASK, u_tw, 0)) : T;
                const int s = (int)j_slot[idx];
                const int m0 = (int)sst[s], m1 = (int)sst[s + 1];
                const float m_min = bM[mem[m0]];
                if (m_min + emin0123 >= T_work) break;
                float best = T_work;
                if (act_l) {
                  const uint32_t w0 = syav_word(slotA[m0] + sK, M1);
                  const float e01 = err01m(w0, x0, x1, K256, u256);
                  const float lb2 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
                  if (m_min + lb2 < best) {
                    const float c0 = m_min + err23m(w0, e01, x2, x3, K256, u256);
                    if (c0 < best) best = c0;
                    for (int m = m0 + 1; m < m1; m++) {
                      const float M = bM[mem[m]];
                      if (M + lb2 >= best) break;
                      const float cst = M + err23m(syav_word(slotA[m] + sK, M1), e01, x2, x3, K256, u256);
                      if (cst < best) best = cst;
                    }
                  }
                }
                const bool hit = act_l && (best < T_work);
                if (__any_sync(WARP_MASK, hit)) {
                  commit_hits(hit, best, ((uint32_t)sbk[s] << 12) | c_cur, false, QINF, 0u, T_work);
                }
              }
            }
          } else if (use_l11_12) {
            cand_ks12_l11_pass_dev<NT_T>(
                F, buf, my_spill, lo_slots, lo_mn, pf_lo, lo_st,
                sbk, sst, mem, slotA, bM,
                K, BUF, SPN, have_spill,
                use_l46, u_T0, u_hlo, sh_l46, T,
                Cp, M1, x1, x2, x3, K256, u256, dm2, dm3);
          } else {
            cand_ks12_pass_dev(
                F, buf, my_spill, sbk, sst, mem, j_slot, slotA, bM,
                nslots, K, BUF, SPN, have_spill,
                use_l46, u_T0, u_hlo, sh_l46, T,
                Cp, M1, x0, x1, x2, x3, K256, u256, dm2, dm3, emin0123,
                no_end_filter, end_exact, end_u, cbits, cmask, cval);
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
          const int resolved = resolve_spill_dev<NT_T>(F, buf, my_spill, BUF, K, cnt, u_base_step, u_T0, u_Tfinal);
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
          const int got = tie_fill_dev<KS>(F, buf, sbk, sst, mem, slotA, bM,
                                           nslots, K, BUF, Cp, M1, x0, x1, x2, x3, K256, u256,
                                           u_lo, end_exact, end_u, cbits, cmask, cval);
          if (got < 0) {
            if (tid == 0) status_out[b] = -100000 - t;
            RELEASE_SPILL;
            return;
          }
          n_collected = got;
          used_tie_fill = true;
          break;
        }

        hist_fallback_dev<KS>(F, sbk, sst, mem, slotA, bM, nslots, K, Cp, M1,
                              x0, x1, x2, x3, K256, u256, dm2, dm3, emin0123,
                              u_lo, u_hi, no_end_filter, end_exact, end_u, cbits, cmask, cval);
      }
    }

    if (n_collected == 0) {
      if (tid == 0) status_out[b] = -1 - t;
      RELEASE_SPILL;
      return;
    }

    // 4. Bit-exact 5-barrier bucket-radix top-K selection + warp-register sort
    if constexpr (PASS1_ANC) {
      if (t == n - 1) {
        min_key_buf_dev<NT_T>(F, p_buf(), n_collected);
      } else if (n_collected <= 8 * NT_T && n_collected <= 4096) {
        topk_and_sort_radix_dev<NT_T>(F, p_buf(), n_collected, K);
      } else {
        bitonic_fast<unsigned long long, NT_T>(p_buf(), n_collected);
      }
    } else {
      if (n_collected <= 8 * NT_T && n_collected <= 4096) {
        topk_and_sort_radix_dev<NT_T>(F, p_buf(), n_collected, K);
      } else {
        bitonic_fast<unsigned long long, NT_T>(p_buf(), n_collected);
      }
    }

    // 5. Parent recovery + next beam update
    {
      const float* const xs_t = p_xstep(t);
      if constexpr (PASS1_ANC) {
        parents_and_update_pass1_dev<KS, NT_T>(F, p_buf(), p_sbk(), p_sst(), p_mem(), p_slotA(), p_bG(), p_bM(), anc,
                                               b, t, n, h_pass1, min(n_collected, K), nslots, f0, used_tie_fill,
                                               base_f_step, a.maskG, Cp, a.M1, xs_t[0], xs_t[1], xs_t[2], xs_t[3],
                                               a.K256, a.u256, overlap_out, status_out);
      } else {
        const size_t step_off = ((size_t)b * (size_t)n + (size_t)t) * (size_t)K;
        parents_and_update_dev<KS, NT_T>(F, p_buf(), p_sbk(), p_sst(), p_mem(), p_slotA(), p_bG(), p_bM(),
                                         gl_or_bt, gp, step_off, min(n_collected, K), nslots, t, f0, is_raw, used_tie_fill,
                                         base_f_step, a.maskG, Cp, a.M1, xs_t[0], xs_t[1], xs_t[2], xs_t[3], a.K256, a.u256);
      }
    }
  }

  // 6. Finalize: encode_raw outputs gc; encode_pass backtracks packed u32 bt_tbl into states_out (skipped in PASS1_ANC!)
  if constexpr (!PASS1_ANC) {
    finalize_dev<KS, NT_T>(F, p_buf(), p_bM(), gl_or_bt, b, n, K, st, free0, is_raw, a.maskG, a.maskL,
                           states_out, status_out, gc_out);
  }
  RELEASE_SPILL;
#undef RELEASE_SPILL
}

template <int KS>
__global__ void __launch_bounds__(128, 8) syav_fwd_128_8b(
    const float* __restrict__ X, const int* __restrict__ cstart, const int* __restrict__ cend,
    int B, int n, int K, int BUF, int buf_in_smem, int par0, SyAvArgs a,
    uint32_t* __restrict__ gl_or_bt, uint16_t* __restrict__ gp,
    unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out, int* __restrict__ status_out, float* __restrict__ gc_out) {
  syav_fwd_impl<KS, 128, false>(X, cstart, cend, B, n, K, BUF, buf_in_smem, par0, a,
                                gl_or_bt, gp, gbuf_all, states_out, status_out, gc_out);
}

template <int KS>
__global__ void __launch_bounds__(256, 4) syav_fwd_4b_256(
    const float* __restrict__ X, const int* __restrict__ cstart, const int* __restrict__ cend,
    int B, int n, int K, int BUF, int buf_in_smem, int par0, SyAvArgs a,
    uint32_t* __restrict__ gl_or_bt, uint16_t* __restrict__ gp,
    unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out, int* __restrict__ status_out, float* __restrict__ gc_out) {
  syav_fwd_impl<KS, 256, false>(X, cstart, cend, B, n, K, BUF, buf_in_smem, par0, a,
                                gl_or_bt, gp, gbuf_all, states_out, status_out, gc_out);
}

template <int KS>
__global__ void __launch_bounds__(NT, 2) syav_fwd_2b(
    const float* __restrict__ X, const int* __restrict__ cstart, const int* __restrict__ cend,
    int B, int n, int K, int BUF, int buf_in_smem, int par0, SyAvArgs a,
    uint32_t* __restrict__ gl_or_bt, uint16_t* __restrict__ gp,
    unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out, int* __restrict__ status_out, float* __restrict__ gc_out) {
  syav_fwd_impl<KS, NT, false>(X, cstart, cend, B, n, K, BUF, buf_in_smem, par0, a,
                               gl_or_bt, gp, gbuf_all, states_out, status_out, gc_out);
}

template <int KS>
__global__ void __launch_bounds__(1024, 1) syav_fwd_1b_1024(
    const float* __restrict__ X, const int* __restrict__ cstart, const int* __restrict__ cend,
    int B, int n, int K, int BUF, int buf_in_smem, int par0, SyAvArgs a,
    uint32_t* __restrict__ gl_or_bt, uint16_t* __restrict__ gp,
    unsigned long long* __restrict__ gbuf_all,
    int64_t* __restrict__ states_out, int* __restrict__ status_out, float* __restrict__ gc_out) {
  syav_fwd_impl<KS, 1024, false>(X, cstart, cend, B, n, K, BUF, buf_in_smem, par0, a,
                                 gl_or_bt, gp, gbuf_all, states_out, status_out, gc_out);
}

template <int KS>
__global__ void __launch_bounds__(128, 8) syav_fwd_p1_128_8b(
    const float* __restrict__ X, const int* __restrict__ cstart,
    int B, int n, int h_pass1, int K, int BUF, int buf_in_smem, int anc_in_smem, int par0, SyAvArgs a,
    uint32_t* __restrict__ anc_global, unsigned long long* __restrict__ gbuf_all,
    uint32_t* __restrict__ overlap_out, int* __restrict__ status_out) {
  syav_fwd_impl<KS, 128, true>(X, cstart, nullptr, B, n, K, BUF, buf_in_smem, par0, a,
                               nullptr, nullptr, gbuf_all, nullptr, status_out, nullptr,
                               h_pass1, anc_in_smem, anc_global, overlap_out);
}

template <int KS>
__global__ void __launch_bounds__(256, 4) syav_fwd_p1_4b_256(
    const float* __restrict__ X, const int* __restrict__ cstart,
    int B, int n, int h_pass1, int K, int BUF, int buf_in_smem, int anc_in_smem, int par0, SyAvArgs a,
    uint32_t* __restrict__ anc_global, unsigned long long* __restrict__ gbuf_all,
    uint32_t* __restrict__ overlap_out, int* __restrict__ status_out) {
  syav_fwd_impl<KS, 256, true>(X, cstart, nullptr, B, n, K, BUF, buf_in_smem, par0, a,
                               nullptr, nullptr, gbuf_all, nullptr, status_out, nullptr,
                               h_pass1, anc_in_smem, anc_global, overlap_out);
}

template <int KS>
__global__ void __launch_bounds__(NT, 2) syav_fwd_p1_2b(
    const float* __restrict__ X, const int* __restrict__ cstart,
    int B, int n, int h_pass1, int K, int BUF, int buf_in_smem, int anc_in_smem, int par0, SyAvArgs a,
    uint32_t* __restrict__ anc_global, unsigned long long* __restrict__ gbuf_all,
    uint32_t* __restrict__ overlap_out, int* __restrict__ status_out) {
  syav_fwd_impl<KS, NT, true>(X, cstart, nullptr, B, n, K, BUF, buf_in_smem, par0, a,
                              nullptr, nullptr, gbuf_all, nullptr, status_out, nullptr,
                              h_pass1, anc_in_smem, anc_global, overlap_out);
}

template <int KS>
__global__ void __launch_bounds__(1024, 1) syav_fwd_p1_1b_1024(
    const float* __restrict__ X, const int* __restrict__ cstart,
    int B, int n, int h_pass1, int K, int BUF, int buf_in_smem, int anc_in_smem, int par0, SyAvArgs a,
    uint32_t* __restrict__ anc_global, unsigned long long* __restrict__ gbuf_all,
    uint32_t* __restrict__ overlap_out, int* __restrict__ status_out) {
  syav_fwd_impl<KS, 1024, true>(X, cstart, nullptr, B, n, K, BUF, buf_in_smem, par0, a,
                                nullptr, nullptr, gbuf_all, nullptr, status_out, nullptr,
                                h_pass1, anc_in_smem, anc_global, overlap_out);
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
              "pmfast32: ROCm/HIP encoder requires Wave32 (warpSize == 32, RDNA gfx10xx/gfx11xx/gfx12xx), got warpSize=",
              warp_size, " on device ", dev, " (CDNA Wave64 GPUs are not supported)");
  TORCH_CHECK(hipDeviceGetAttribute(&di.max_smem, hipDeviceAttributeMaxSharedMemoryPerBlock, dev) == hipSuccess &&
              hipDeviceGetAttribute(&di.smem_per_sm, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, dev) == hipSuccess &&
              hipDeviceGetAttribute(&di.sm_count, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
              hipDeviceGetAttribute(&di.max_threads_sm, hipDeviceAttributeMaxThreadsPerMultiProcessor, dev) == hipSuccess);
#else
  TORCH_CHECK(cudaDeviceGetAttribute(&di.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
              cudaDeviceGetAttribute(&di.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess &&
              cudaDeviceGetAttribute(&di.sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
              cudaDeviceGetAttribute(&di.max_threads_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev) == cudaSuccess);
#endif
  if (di.smem_per_sm < di.max_smem) di.smem_per_sm = di.max_smem;
  di.valid = true;
  g_dev_info[dev] = di;
  return di;
}

static inline cudaError_t check_cuda_clear_syav(cudaError_t err) {
  if (err != cudaSuccess) (void)cudaGetLastError();
  return err;
}

static void configure_kernel_smem(int dev, const void* kern_ptr, int smem_bytes, int target_blks) {
#ifdef __HIP_PLATFORM_AMD__
  (void)kern_ptr;
  (void)target_blks;
  const DevInfo di = get_dev_info(dev);
  TORCH_CHECK(smem_bytes <= di.max_smem, "pmfast32 syav: shared memory request too large: ", smem_bytes,
              " > ", di.max_smem);
  return;
#else
  const int want_carveout = (smem_bytes > 65536 || smem_bytes * target_blks > 65536)
                                ? (int)cudaSharedmemCarveoutMaxShared
                                : (int)cudaSharedmemCarveoutDefault;
  std::lock_guard<std::mutex> lk(g_ws_mu);
  auto key = std::make_pair(dev, kern_ptr);
  auto it = g_attr_cache.find(key);
  if (it != g_attr_cache.end() && it->second.first >= smem_bytes && it->second.second == want_carveout) {
    return;
  }
  const int set_smem = (it != g_attr_cache.end()) ? std::max(it->second.first, smem_bytes) : smem_bytes;
  {
    cudaError_t e = check_cuda_clear_syav(
        cudaFuncSetAttribute(kern_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, set_smem));
    TORCH_CHECK(e == cudaSuccess, "pmfast32 syav: shared memory request too large: ", set_smem,
                " (", cudaGetErrorString(e), ")");
  }
  {
    cudaError_t e = check_cuda_clear_syav(
        cudaFuncSetAttribute(kern_ptr, cudaFuncAttributePreferredSharedMemoryCarveout, want_carveout));
    TORCH_CHECK(e == cudaSuccess, "pmfast32 syav: carveout attribute failed (", cudaGetErrorString(e), ")");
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
  p.nres = (it != g_spill_pools.end()) ? std::max(nres, it->second.nres) : nres;
  p.spn = (it != g_spill_pools.end()) ? std::max(spn, it->second.spn) : spn;
  p.anc_k = (it != g_spill_pools.end()) ? std::max(anc_k, it->second.anc_k) : anc_k;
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

template <int KS>
static void launch_syav_spec(
    int dev, cudaStream_t stream, int launch_nt, int target_blks,
    const float* Xp, const int* csp, const int* cep,
    int B, int n, int K, int BUF, bool buf_in_smem, int smem_bytes, int par0,
    const SyAvArgs& a, uint32_t* gl_or_bt, uint16_t* gp, unsigned long long* gbuf_p,
    int64_t* states_p, int* status_p, float* gc_p) {
  if constexpr (KS == 12) {
    if (launch_nt == 128) {
      auto kern = syav_fwd_128_8b<12>;
      configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes, 8);
      kern<<<B, 128, smem_bytes, stream>>>(
          Xp, csp, cep, B, n, K, BUF, buf_in_smem ? 1 : 0, par0, a, gl_or_bt, gp, gbuf_p, states_p, status_p, gc_p);
      return;
    }
  }
  if (launch_nt == 256) {
    auto kern = syav_fwd_4b_256<KS>;
    configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes, 4);
    kern<<<B, 256, smem_bytes, stream>>>(
        Xp, csp, cep, B, n, K, BUF, buf_in_smem ? 1 : 0, par0, a, gl_or_bt, gp, gbuf_p, states_p, status_p, gc_p);
  } else if (launch_nt == 1024) {
    auto kern = syav_fwd_1b_1024<KS>;
    configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes, 1);
    kern<<<B, 1024, smem_bytes, stream>>>(
        Xp, csp, cep, B, n, K, BUF, buf_in_smem ? 1 : 0, par0, a, gl_or_bt, gp, gbuf_p, states_p, status_p, gc_p);
  } else {
    auto kern = syav_fwd_2b<KS>;
    configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes, target_blks);
    kern<<<B, NT, smem_bytes, stream>>>(
        Xp, csp, cep, B, n, K, BUF, buf_in_smem ? 1 : 0, par0, a, gl_or_bt, gp, gbuf_p, states_p, status_p, gc_p);
  }
}

template <int KS>
static void launch_syav_spec_p1(
    int dev, cudaStream_t stream, int launch_nt, int target_blks,
    const float* Xp, const int* csp,
    int B, int n, int h_pass1, int K, int BUF, bool buf_in_smem, bool anc_in_smem, int smem_bytes, int par0,
    const SyAvArgs& a, uint32_t* anc_p, unsigned long long* gbuf_p,
    uint32_t* overlap_p, int* status_p) {
  if constexpr (KS == 12) {
    if (launch_nt == 128) {
      auto kern = syav_fwd_p1_128_8b<12>;
      configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes, 8);
      kern<<<B, 128, smem_bytes, stream>>>(
          Xp, csp, B, n, h_pass1, K, BUF, buf_in_smem ? 1 : 0, anc_in_smem ? 1 : 0, par0, a, anc_p, gbuf_p, overlap_p, status_p);
      return;
    }
  }
  if (launch_nt == 256) {
    auto kern = syav_fwd_p1_4b_256<KS>;
    configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes, 4);
    kern<<<B, 256, smem_bytes, stream>>>(
        Xp, csp, B, n, h_pass1, K, BUF, buf_in_smem ? 1 : 0, anc_in_smem ? 1 : 0, par0, a, anc_p, gbuf_p, overlap_p, status_p);
  } else if (launch_nt == 1024) {
    auto kern = syav_fwd_p1_1b_1024<KS>;
    configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes, 1);
    kern<<<B, 1024, smem_bytes, stream>>>(
        Xp, csp, B, n, h_pass1, K, BUF, buf_in_smem ? 1 : 0, anc_in_smem ? 1 : 0, par0, a, anc_p, gbuf_p, overlap_p, status_p);
  } else {
    auto kern = syav_fwd_p1_2b<KS>;
    configure_kernel_smem(dev, reinterpret_cast<const void*>(kern), smem_bytes, target_blks);
    kern<<<B, NT, smem_bytes, stream>>>(
        Xp, csp, B, n, h_pass1, K, BUF, buf_in_smem ? 1 : 0, anc_in_smem ? 1 : 0, par0, a, anc_p, gbuf_p, overlap_p, status_p);
  }
}

template <bool PASS1_ANC = false>
static std::vector<torch::Tensor> run_syav_fast(
    torch::Tensor X, torch::Tensor cstart, torch::Tensor cend,
    int64_t kS, int64_t K, int64_t par0,
    const A32& a32, bool raw, int64_t h_pass1 = 0) {
  const int B = (int)X.size(0);
  const int n = (int)X.size(1);
  const int LG = 32 - (int)kS;
  const int LB = LG - (int)kS;
  const int NBK = 1 << LB;

  auto opts_i32 = X.options().dtype(torch::kInt32);
  auto opts_i16 = X.options().dtype(torch::kInt16);
  auto opts_i64 = X.options().dtype(torch::kInt64);
  if (B == 0) {
    auto status = torch::zeros({0}, opts_i32);
    if constexpr (PASS1_ANC) {
      return {torch::empty({0}, opts_i32), status};
    }
    if (raw) {
      return {torch::empty({0, n, K}, opts_i32), torch::empty({0, n, K}, opts_i16), status,
              torch::empty({0, K}, X.options())};
    }
    return {torch::empty({0, n}, opts_i64), status};
  }

  const int dev = X.get_device();
  const DevInfo di = get_dev_info(dev);
  const int max_smem = di.max_smem;
  const int smem_per_sm_avail = std::max(max_smem, di.smem_per_sm - 1024);

  // Keep minimum BUF >= 512 (4096 B) so prepare_step_bounds_dev's 2432 B SMEM scratch in buf is always in-bounds
  // even if g_buf32 is overridden small in tests.
  int P2K = NT;
  while (P2K < K) P2K <<= 1;

  // Dynamic architecture-portable BUF & occupancy selection across sm_70 (96 KiB V100), sm_80 (163 KiB),
  // sm_86/89/120 (99 KiB), and sm_90/100 (227 KiB):
  //   - kS == 12, K <= 128: BUF = 512 (~11.6 KiB -> 8 blk/SM x 128 threads even on 99 KiB sm_86/89/120!)
  //   - K <= 256: BUF = 1024 (~15.3 KiB -> 4 blk/SM x 256 threads even on 96 KiB sm_70 / 99 KiB sm_86!)
  //   - K <= 512: BUF = 2048 (~30.8 KiB -> 4 blk/SM x 256 on 163 KiB sm_80+, 2 blk/SM x 512 on 96-99 KiB!)
  //   - K <= 1024: BUF = 4096 when 2 blk/SM fit (sm_80/90/100), else BUF = 2048
  //   - K <= 2048: BUF = 4096
  int BUF;
  if (g_buf32 > 0) {
    BUF = g_buf32;
  } else if (kS == 12 && K <= 128) {
    BUF = 512;
  } else if (K <= 256) {
    BUF = 1024;
  } else if (K <= 512) {
    BUF = 2048;
  } else if (K <= 1024) {
    const SyAvLay lay4k((int)K, n, 4096, NBK);
    BUF = (lay4k.total <= max_smem && lay4k.total * 2 <= smem_per_sm_avail) ? 4096 : 2048;
  } else {
    BUF = 4096;
  }
  if (BUF < P2K) BUF = P2K;

  SyAvLay lay_sm((int)K, n, BUF, NBK);
  bool buf_in_smem = (lay_sm.total <= max_smem);
  if (!buf_in_smem && BUF > P2K && BUF > 2048) {
    BUF = std::max(2048, P2K);
    lay_sm = SyAvLay((int)K, n, BUF, NBK);
    buf_in_smem = (lay_sm.total <= max_smem);
  }
  const int smem_base = buf_in_smem ? lay_sm.total : SyAvLay((int)K, n, 0, NBK).total;
  TORCH_CHECK(smem_base <= max_smem, "pmfast32 syav: required SMEM ", smem_base, " exceeds opt-in limit ", max_smem);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

  SyAvArgs a{};
  a.K0[0] = a32.C0; a.K0[1] = a32.C1; a.K0[2] = a32.K2; a.K0[3] = a32.K3;
  a.M1 = a32.M1;
  a.maskL = 0xFFFFFFFFu;
  a.maskG = (1u << LG) - 1u;
  a.maskB = (1u << LB) - 1u;
  a.LG = LG;
  a.LB = LB;
  a.K256 = a32.K256;
  a.u256 = a32.u256;
  a.tmul = (kS == 12 && K <= 128 && BUF <= 512) ? 1.35f : 1.45f;

  // Adaptive 128 / 256 / 512 / 1024 thread-block selection (100% bit-exact):
  //   - 128 threads x 8 blk/SM (kS==12, K in 128..256, BUF<=1024, 8*SMEM fits, B > 4*SMs)
  //   - 256 threads x 4 blk/SM (1024 thr/SM, half barrier/serial wait) whenever BUF<=2048, 4*SMEM fits, and B > 2*SMs
  //   - 512 threads x 2 blk/SM when 2*SMEM fits (e.g. 96-99 KiB at K=512, or small ramp-up batches B <= 2*SMs)
  //   - 1024 threads x 1 blk/SM when target_blks==1 or small batches at K>=1024
  const int smem_alloc_1k = (smem_base + 1023) & ~1023;
  const bool can_128_8b = (kS == 12) && (K >= 128 && K <= 256) && (BUF <= 1024) &&
                          (smem_alloc_1k * 8 <= smem_per_sm_avail) &&
                          (di.max_threads_sm >= 8 * 128) && (B > 4 * di.sm_count);
  const bool can_256_4b = (!can_128_8b) && (BUF <= 2048) && (smem_base * 4 <= smem_per_sm_avail) && (B > 2 * di.sm_count);
  const int target_blks = can_128_8b ? 8 : (can_256_4b ? 4 : ((smem_base * 2 <= smem_per_sm_avail) ? 2 : 1));
  const int launch_nt = can_128_8b ? 128
                                   : (can_256_4b ? 256 : (((target_blks == 1) || (B <= di.sm_count && K >= 1024)) ? 1024 : 512));

  // Place anc[K] in SMEM iff it preserves the exact same occupancy (target_blks); else L2-resident per-slot buffer!
  bool anc_in_smem = false;
  int smem_bytes = smem_base;
  if constexpr (PASS1_ANC) {
    const SyAvLay lay_anc((int)K, n, buf_in_smem ? BUF : 0, NBK, (int)K);
    const int anc_alloc_1k = (lay_anc.total + 1023) & ~1023;
    const bool fits_occ = can_128_8b ? (anc_alloc_1k * 8 <= smem_per_sm_avail)
                                     : (lay_anc.total * target_blks <= smem_per_sm_avail);
    if (lay_anc.total <= max_smem && fits_occ) {
      anc_in_smem = true;
      smem_bytes = lay_anc.total;
    }
  }

  const bool use_spill = (BUF <= 4096);
  SpillPool sp_pool;
  if (use_spill) {
    const int blk_per_sm = (launch_nt == 1024) ? 1 : std::max(target_blks, di.max_threads_sm / launch_nt);
    const int nres = std::max(1, di.sm_count * blk_per_sm);
    const int spn = (K >= 2048) ? 32768 : DEFAULT_SPN;
    const int need_anc_k = (PASS1_ANC && !anc_in_smem) ? (int)K : 0;
    sp_pool = get_spill_pool(dev, stream, nres, spn, need_anc_k, X.device());
    a.spill = reinterpret_cast<unsigned long long*>(sp_pool.spill.data_ptr<int64_t>());
    a.spf = sp_pool.spf.data_ptr<int>();
    a.nres = sp_pool.nres;
    a.spn = sp_pool.spn;
  }

  auto status = torch::zeros({B}, opts_i32);
  auto gbuf = buf_in_smem ? torch::empty({0}, opts_i64) : torch::empty({(int64_t)B * BUF}, opts_i64);
  const float* Xp = X.data_ptr<float>();
  const int* csp = cstart.numel() ? cstart.data_ptr<int>() : nullptr;
  unsigned long long* gbuf_p = buf_in_smem ? nullptr : reinterpret_cast<unsigned long long*>(gbuf.data_ptr<int64_t>());
  int* status_p = status.data_ptr<int>();

  if constexpr (PASS1_ANC) {
    auto overlap = torch::empty({B}, opts_i32);
    torch::Tensor anc_tmp;
    uint32_t* anc_p = nullptr;
    if (!anc_in_smem) {
      if (use_spill) {
        anc_p = reinterpret_cast<uint32_t*>(sp_pool.anc.data_ptr<int>());
      } else {
        anc_tmp = torch::empty({(int64_t)B * (int64_t)K}, opts_i32);
        anc_p = reinterpret_cast<uint32_t*>(anc_tmp.data_ptr<int>());
      }
    }
    uint32_t* ov_p = reinterpret_cast<uint32_t*>(overlap.data_ptr<int>());
    if (kS == 8) {
      launch_syav_spec_p1<8>(dev, stream, launch_nt, target_blks, Xp, csp, B, n, (int)h_pass1, (int)K, BUF,
                             buf_in_smem, anc_in_smem, smem_bytes, (int)par0, a, anc_p, gbuf_p, ov_p, status_p);
    } else if (kS == 10) {
      launch_syav_spec_p1<10>(dev, stream, launch_nt, target_blks, Xp, csp, B, n, (int)h_pass1, (int)K, BUF,
                              buf_in_smem, anc_in_smem, smem_bytes, (int)par0, a, anc_p, gbuf_p, ov_p, status_p);
    } else {
      launch_syav_spec_p1<12>(dev, stream, launch_nt, target_blks, Xp, csp, B, n, (int)h_pass1, (int)K, BUF,
                              buf_in_smem, anc_in_smem, smem_bytes, (int)par0, a, anc_p, gbuf_p, ov_p, status_p);
    }
    {
      cudaError_t launch_err = cudaGetLastError();
      TORCH_CHECK(launch_err == cudaSuccess, "pmfast32 syav_fwd_p1 launch failed: ", cudaGetErrorString(launch_err));
    }
    return {overlap, status};
  } else {
    auto states = torch::empty({raw ? 0 : B, n}, opts_i64);
    auto gl_or_bt = torch::empty({B, n, K}, opts_i32);  // packed u32 bt_tbl when !raw, gl when raw!
    auto gp = torch::empty({raw ? B : 0, n, K}, opts_i16);
    auto gc = torch::empty({raw ? B : 0, K}, X.options());

    const int* cep = cend.numel() ? cend.data_ptr<int>() : nullptr;
    uint32_t* gl_p = reinterpret_cast<uint32_t*>(gl_or_bt.data_ptr<int>());
    uint16_t* gp_p = raw ? reinterpret_cast<uint16_t*>(gp.data_ptr<int16_t>()) : nullptr;
    int64_t* states_p = raw ? nullptr : states.data_ptr<int64_t>();
    float* gc_p = raw ? gc.data_ptr<float>() : nullptr;

    if (kS == 8) {
      launch_syav_spec<8>(dev, stream, launch_nt, target_blks, Xp, csp, cep, B, n, (int)K, BUF, buf_in_smem, smem_bytes,
                          (int)par0, a, gl_p, gp_p, gbuf_p, states_p, status_p, gc_p);
    } else if (kS == 10) {
      launch_syav_spec<10>(dev, stream, launch_nt, target_blks, Xp, csp, cep, B, n, (int)K, BUF, buf_in_smem, smem_bytes,
                           (int)par0, a, gl_p, gp_p, gbuf_p, states_p, status_p, gc_p);
    } else {
      launch_syav_spec<12>(dev, stream, launch_nt, target_blks, Xp, csp, cep, B, n, (int)K, BUF, buf_in_smem, smem_bytes,
                           (int)par0, a, gl_p, gp_p, gbuf_p, states_p, status_p, gc_p);
    }
    {
      cudaError_t launch_err = cudaGetLastError();
      TORCH_CHECK(launch_err == cudaSuccess, "pmfast32 syav_fwd launch failed: ", cudaGetErrorString(launch_err));
    }
    if (raw) return {gl_or_bt, gp, status, gc};
    return {states, status};
  }
}

}  // namespace syav_fast

// X [B, n, 4]; start / end int32 [B] or empty (free start: the host has checked the first even value depends on the
// group only). oadd packs shift (bits 0..7: 0 or kS) and mask (bits 8..39, 0 = all); x17 = mode | nibble rotation << 8.
// raw = false: returns (states int64 [B, n], status int32 [B]); raw = true (the widened closure's kernel
// part): returns (gl int32 [B, n, K] (uint32 groups), gp int16 [B, n, K], status, gc fp32 [B, K]) exactly as
// pm_viterbi.cu's forward (entries past a step's kept count are unspecified there; pm_viterbi writes 0xFFFFFFFF / 0).
static std::vector<torch::Tensor> run_pass(torch::Tensor X, torch::Tensor cstart, torch::Tensor cend, int64_t L,
                                           int64_t kS, int64_t K, int64_t par0, int64_t C0, int64_t C1, int64_t em,
                                           int64_t esh, int64_t oadd, int64_t XR, int64_t xre, int64_t x17,
                                           double centre, double unit, torch::Tensor fv, bool raw,
                                           int64_t h_pass1 = 0) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.is_contiguous() && X.dim() == 3 && X.size(2) == 4);
  TORCH_CHECK(h_pass1 == 0 || (!raw && h_pass1 >= 1 && h_pass1 < X.size(1)), "pass1_overlap: h must be in [1, n - 1]");
  TORCH_CHECK(!cstart.numel() || (cstart.numel() == X.size(0) && cstart.dtype() == torch::kInt32));
  TORCH_CHECK(!cend.numel() || (cend.numel() == X.size(0) && cend.dtype() == torch::kInt32));
  // value mode 4 also at kS 7 (the 3.5-bit sd_pair_famA24: R = 128 symbols, LG 17, LB 10); nothing of the
  // mode-4 search assumes whole-byte symbols (the group and symbol bits of s' are disjoint for any kS)
  TORCH_CHECK(L <= 32 && (kS >= 8 || ((x17 & 0xFF) == 4 && kS == 7)) && L - 2 * kS >= 0 && L - kS <= 24,
              "need 8 <= kS (mode 4: 7 <= kS), 2 kS <= L <= 32, L - kS <= 24");
  // above ~2,990 the plain layout outgrows the 163 KB opt-in shared memory (addrmodel.py); opt L60: mode 4 runs
  // keeps 2049-4096 in the compact layout (u16 groups / member indices, split keys) with one 1024-thread block per SM
  TORCH_CHECK(K >= 1 && K <= ((x17 & 0xFF) == 4 ? 4096 : 2048), "keep K in [1, 2048] (mode 4: [1, 4096])");
  const bool m3 = (x17 & 0xFF) == 3;   // Climb4 c4_v2l24: the value sees the whole 24-bit state (em ignored)
  TORCH_CHECK(!m3 || (L == 24 && kS == 8 && XR == 0 && (oadd & 0xFF) == 0 && C0 == C1), "mode 3 = L24 kS8 period 1");
  const bool m4 = (x17 & 0xFF) == 4;   // FastFour: y = PRMT(s, 0, ysel), period 2, nibble sums over a byte mask
  uint32_t nm4 = 0;
  for (int i = 0; i < 4; i++)
    if ((x17 >> (32 + i)) & 1) nm4 |= 0x0Fu << (8 * i);
  TORCH_CHECK(!m4 || (XR == 0 && (oadd & 0xFF) == 0 && nm4 != 0), "mode 4: no rotate / addend, nibble bytes set");
  const bool m5 = (x17 & 0xFF) == 5;   // FastFour: phase t mod 4, two products; fv = (K2, K3, C2x, M1, M2, R5)
  int64_t a6 = 0;   // mode 5 with the r1 addend (fv[5] bit 8): kernel MODE 6
  TORCH_CHECK(!m5 || (XR == 0 && (oadd & 0xFF) == 0 && !fv.is_cuda() && fv.dtype() == torch::kInt64 && fv.numel() == 6),
              "mode 5: no rotate / addend, fv = (K2, K3, C2, M1, M2, R)");
  if (m3 || m4 || m5) em = (1ll << L) - 1;
  TORCH_CHECK(esh == 0 && ((uint32_t)em & ((1u << kS) - 1)) == (1u << kS) - 1, "even step must see all new bits");
  const int osh = (int)(oadd & 0xFF);
  TORCH_CHECK(osh == 0 || osh == kS, "odd addend shift must be 0 or kS");
  const double c256 = 256.0 * centre;
  TORCH_CHECK(c256 == std::floor(c256) && std::fabs(c256) < (1 << 22), "centre must be a multiple of 1/256");
  const float centref = (float)centre;
  TORCH_CHECK((double)centref * 256.0 == c256, "centre not exact in fp32");
  const int B = X.size(0), n = X.size(1);
  const int LG = (int)(L - kS), LB = LG - (int)kS;
  const uint32_t maskL = L >= 32 ? 0xFFFFFFFFu : ((1u << L) - 1u), maskG = (1u << LG) - 1u;
  const uint32_t oam = (uint32_t)((oadd >> 8) & 0xFFFFFFFFll);
  A32 a{(uint32_t)C0, (uint32_t)C1, (uint32_t)em, oam ? oam : 0xFFFFFFFFu, maskL, maskG, (int)L, (int)kS, LG, 1 << LB,
        osh, (int)XR, (int)xre,
        (m3 || m4) ? (uint32_t)((x17 >> 8) & 0xFF) * 0x01010000u : (uint32_t)((x17 >> 8) & 31), 0,
        (float)(8388608.0 + c256), (float)unit / 256.f, (int)c256,
        (float)(1.0 / unit), centref, (uint32_t)((x17 >> 16) & 0xFFFF), nm4, (int)m4};
  // even steps depend on the bucket only when (EM & maskL) >> kS has no group bits above the bucket bits
  a.dedupe = ((((uint32_t)em & maskL) >> kS) & maskG & ~(uint32_t)((1u << LB) - 1u)) == 0u;
#ifndef PMF_INT
  // opt L3 : the step's error as a table of the two nibble sums when bytes 0-2 of
  // P = PRMT(s') C_p are the successor group u's alone, i.e. every state bit above u (bits [kS + LB, L): the kept
  // group's bits above its bucket) reaches P's byte 3 only, for both parities (no sign-replicating selector nibble:
  // PRMT and the product are linear on disjoint bit fields), and the nibble bytes are all four, or bytes 1-3 with both
  // constants' low byte zero (P's byte 0 is then 0 and adds nothing to either sum). L 24, kS 8 (state byte
  // 2 -> y byte 3 only) and sd_pair_famA24 (L 24, kS 7: y = state bytes 0-2, C = K << 8, so state bits 17-23 reach P
  // bits 25-31 only) pass; for kS 8 it is the old rule (state byte 2 selected into y byte 3 alone)
  if (m4 && g_tab4 && ((a.ysel & 0x8888u) == 0u) &&
      (nm4 == 0x0F0F0F0Fu || (nm4 == 0x0F0F0F00u && (C0 & 0xFF) == 0 && (C1 & 0xFF) == 0))) {
    bool ok4 = true;
    for (int j = (int)kS + LB; j < (int)L; j++)
      ok4 &= ((prmt_host(1u << j, a.ysel) * (uint32_t)C0) & 0xFFFFFFu) == 0u &&
             ((prmt_host(1u << j, a.ysel) * (uint32_t)C1) & 0xFFFFFFu) == 0u;
    a.t4 = ok4 ? 1 : 0;
    a.s4 = (a.t4 && g_spread4) ? 1 : 0;
  }
#endif
  a.tmul = (float)g_tmul32;
  a.umul = g_umul;
  a.cf0 = g_cf0 ? 1 : 0;
  a.mb4 = g_mb4 ? 1 : 0;
  if (m5) {
    const int64_t* f = fv.data_ptr<int64_t>();
    a.K2 = (uint32_t)f[0]; a.K3 = (uint32_t)f[1]; a.C2x = (uint32_t)f[2]; a.M1 = (uint32_t)f[3]; a.M2 = (uint32_t)f[4];
    a.R5 = (int)(f[5] & 31); a.m5 = 1; a6 = (f[5] >> 8) & 1;   // r1 addend: kernel MODE 6 (sy_av4f4, test-only)
    // kernel MODE 6's word drops the second product (word5<6>): only for M2 = 0 (sy_av4f4)
    TORCH_CHECK(!a6 || a.M2 == 0u, "mode 5 with the r1 addend needs M2 = 0 (pmfast32 kernel MODE 6)");
    TORCH_CHECK((f[5] & ~(int64_t)0x11F) == 0, "mode 5: fv[5] = R (0..31) | addend-r1 flag << 8");
    TORCH_CHECK(!a.dedupe, "mode 5: every step depends on the whole state");
    // L1 needs kS 12 (8 symbols per residue = CPT) and weight 0's byte to depend on s mod 512 only: byte 0 of
    // (rotl(r2 & M2, R5) + (r1 & M1)) * 0x11 + r2 sees r1 mod 256, r2 mod 256 and the M2 bits i of r2 that the
    // rotation brings into byte 0 ((i + R5) mod 32 < 8), so s mod 2^max(8, i + 1)
    int need = 8;
    for (int i = 0; i < 32; i++)
      if (((a.M2 >> i) & 1u) && ((i + a.R5) & 31) < 8) need = std::max(need, i + 1);
    // the bounds assume the addend r2 (MODE 5); MODE 6 (r1 addend, kS 8): weight 0's byte sees r1 mod 256 and the M2
    // bits of r2 rotated into byte 0, so need = 8 means the symbol alone
    a.p5 = (g_prune5 && ((kS == 12 && need <= 9 && !a6) || (a6 && kS == 8 && need <= 8))) ? 1 : 0;
    // L11: bytes 0 and 1 see r1 mod 2^16 and the M2 bits i of r2 rotated into bytes 0-1 ((i + R5) mod 32 < 16),
    // so s mod 2^max(16, i + 1); within a slot the group adds bits [kS, kS + LB) of s: need <= kS + 5 (LB >= 5)
    int need2 = 16;
    for (int i = 0; i < 32; i++)
      if (((a.M2 >> i) & 1u) && ((i + a.R5) & 31) < 16) need2 = std::max(need2, i + 1);
    // measured j3: L11 pays from keep 256 on (2x 1355 -> 1243, 4x 2597 -> 2053), not at 128 (746 -> 774)
    a.w5 = (a.p5 && g_bound5w && K >= 256 && need2 <= (int)kS + 5 && LB >= 5) ? 1 : 0;
    // MODE 6 (kS 8, LB 16): bytes 0-1 see s mod 2^16 = (bucket mod 2^8, symbol): the same for every entry of a slot
    a.h5 = (a.p5 && g_hoist5 && ((need2 <= (int)kS + 5 && LB >= 5) || (a6 && need2 <= (int)kS + LB))) ? 1 : 0;
    // L45: the free first step's bytes 0-1 see u mod 2^16 = (b1, c): need2 <= 16
    a.f06 = (a6 && a.p5 && g_f06 && need2 <= 16) ? 1 : 0;
    a.f6p = g_f6p;
    a.h6 = (a6 && a.h5 && g_h6) ? 1 : 0;   // L40: bytes 0-2 see s mod 2^24 = (bucket, symbol) (M2 = 0, kS 8, LB 16)
  }
#if !defined(PMF_INT) && !defined(CKCHECK) && !defined(CKPROF)
  // FITQ 1.0 low-bit SyAv (t2 kS=8, t2p5 kS=10, t3 kS=12): dispatch to the specialized multi-arch SyAv kernel
  // whenever all default MODE-6 assumptions hold (M2=0, C2=0, R=0, L=32, kS in {8,10,12}, K<=2048, n<=2048).
  if (m5 && a6 && a.M2 == 0u && a.C2x == 0u && a.R5 == 0 && L == 32 &&
      (kS == 8 || kS == 10 || kS == 12) && K <= 2048 && n <= 2048 && g_prune5) {
    if (h_pass1 > 0) {
      return syav_fast::run_syav_fast<true>(X, cstart, cend, kS, K, par0, a, false, h_pass1);
    }
    return syav_fast::run_syav_fast<false>(X, cstart, cend, kS, K, par0, a, raw);
  }
#endif
  // L24: one warp per slot (R / CPT = 32 lanes, kS 8) or, , one half-warp per slot (16 lanes, kS 7)
  if (m4) a.dyn4 = (g_dyn4 && ((1 << kS) / CPT == 32 || (1 << kS) / CPT == 16)) ? 1 : 0;
  if (m4) { a.adp = (a.dyn4 && g_adp) ? 1 : 0; a.adpw = g_adpw; a.ftgt = g_ftgt; }
  if (m4) {
    a.ln4 = (a.ysel & 0x8888u) == 0u ? 1 : 0;
    // PRMT(x, 0, ysel) without sign replication: byte n = byte (nibble n) of x, 0 for nibbles 4..7
    auto prmt0 = [&](uint32_t x) {
      uint32_t r = 0;
      for (int b = 0; b < 4; b++) {
        const uint32_t s = (a.ysel >> (4 * b)) & 7u;
        r |= (s < 4 ? (x >> (8 * s)) & 255u : 0u) << (8 * b);
      }
      return r;
    };
    a.pb4[0] = prmt0(1u) * a.C0; a.pb4[1] = prmt0((1u << kS) / 4u) * a.C0;   // T2's symbol bits 0 and (i >> 1) R / 4
    a.pb4[2] = prmt0(1u) * a.C1; a.pb4[3] = prmt0((1u << kS) / 4u) * a.C1;
  }
  if (m5) a.dyn5 = g_dyn5 ? 1 : 0;
  if (m5) a.fl5 = (a.w5 && g_flat5) ? 1 : 0;
  if (m5) a.ss6 = (a6 && g_ss6) ? 1 : 0;
  if (m5) a.sl6 = (a6 && g_sl6) ? 1 : 0;
  if (m5) a.ps6 = (a6 && g_ps6 && a.p5) ? 1 : 0;
  if (m5) a.kp6 = (a6 && g_kp6) ? 1 : 0;
  if (m5) a.al6 = (a6 && g_al6) ? 1 : 0;
  int dev = 0, optin = 0, smsm = 0, nsm = 0;
#ifdef __HIP_PLATFORM_AMD__
  int warp_size = 0;
  TORCH_CHECK(hipGetDevice(&dev) == hipSuccess &&
              hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, dev) == hipSuccess &&
              hipDeviceGetAttribute(&optin, hipDeviceAttributeMaxSharedMemoryPerBlock, dev) == hipSuccess &&
              hipDeviceGetAttribute(&smsm, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, dev) == hipSuccess &&
              hipDeviceGetAttribute(&nsm, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess);
  TORCH_CHECK(warp_size == 32,
              "pmfast32: ROCm/HIP encoder requires Wave32 (warpSize == 32, RDNA gfx10xx/gfx11xx/gfx12xx), got warpSize=",
              warp_size, " on device ", dev, " (CDNA Wave64 GPUs are not supported)");
#else
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess &&
              cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
              cudaDeviceGetAttribute(&smsm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess &&
              cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
#endif
  auto layout = [&](int buf, int ntb) {
    return Lay32((int)K, n, buf, m5, a.p5, a.t4 + a.s4, 1 << LB, a.w5, ntb, 0, a.al6);
  };
  // opt L14: block size 1024 (one block of 32 warps per SM) for modes 4 / 5 when the 512-thread layout does not
  // let two blocks share an SM (1 KB of shared memory per block is the driver's); else 512. Same states either way
  // (every per-thread split is followed by a sort / min / count that does not depend on it)
  int BUF0 = K <= 1024 ? 4096 : 8192;
  // MODE 6 (a6) with the L1 tables: their shared memory (residue tables, per-entry counts) does not fit beside the
  // 8192-key buffer at keep 2048: a smaller base buffer (>= 2 K: more re-passes, the same stored set), else no tables
  if (a6 && a.p5) {
    while (layout(BUF0, 1024).total > optin && BUF0 / 2 >= 2 * K) BUF0 /= 2;
    if (layout(BUF0, 1024).total > optin) a.p5 = a.h5 = a.ps6 = a.f06 = a.h6 = 0;
  }
  const bool big = (m4 || m5) && (g_nt == 1024 || (g_nt == 0 && 2 * (layout(BUF0, 512).total + 1024) > smsm));
  // HcOccupancy: where the plain 512-thread layout does not let two blocks share an SM (keep 2048), mode 4 with the L3
  // table and LG <= 16 runs the compact layout (Lay32 cmp: split keys, u16 groups / indices, BUF = the largest power
  // of two in [2 K, 16384] at two blocks per SM) in 512-thread blocks, two per SM (the same 32 warps, but one block's
  // barriers and serial phases overlap the other's work). Calls of fewer than 6 blocks per SM keep 1024 (a lone
  // 512-thread block in the last wave would run at half the warps). Same states: the stored set is every candidate
  // below T whatever the buffer, block size or key storage
  int BUFc = 0;
  // opt L60: mode 4 at keep > 2048 runs only the compact layout, one 1024-thread block per SM (the plain layout
  // does not fit; a sequence it flags truncated is re-run by pmvit on pm_viterbi when --trunc-rerun says so)
  const bool k4 = m4 && K > 2048;
  // the compact layout's width (kernel CMP): 1 = u16 groups (LG <= 16, LB <= 8), 2 = u32 groups and 17-bit u
  // (LG 17, the 3.5-bit code; 1024-thread blocks only, whose 2048 bins hold L5's 2 NBK counters)
  const int cw = (LG <= 16 && LB <= 8) ? 1 : (LG == 17 && LB <= 10) ? 2 : 0;
  if (k4) {
    TORCH_CHECK(a.t4 && cw > 0, "mode 4 at keep > 2048 needs the L3 table and LG <= 17 (compact layout)");
    for (int bb = 16384; bb >= 2 * K; bb >>= 1) {
      const int tot = Lay32((int)K, n, bb, 0, 0, a.t4, 1 << LB, 0, 1024, cw).total;
      if ((g_buf32 <= 0 || g_buf32 == bb) && bb >= n && tot <= optin) { BUFc = bb; break; }
    }
    TORCH_CHECK(BUFc > 0, "mode 4 keep ", K, ": no compact layout fits ", optin, " bytes");
  } else if (m4 && a.t4 && LG <= 16 && LB <= 8 && K > RSM && g_nt != 1024 && (g_nt == 512 || (big && B >= 6 * nsm)))
    for (int bb = 16384; bb >= 2 * K; bb >>= 1) {
      const int tot = Lay32((int)K, n, bb, 0, 0, a.t4, 1 << LB, 0, 512, 1).total;
      if ((g_buf32 <= 0 || g_buf32 == bb) && bb >= n && tot <= optin && 2 * (tot + 1024) <= smsm) { BUFc = bb; break; }
    }
  const bool cmp = BUFc > 0;
  // the plain configuration (BEST's rule): the kernel when cmp is off, and cmp's re-run (below)
  const int nt = big ? 1024 : 512;
  // opt L18: the candidate buffer = the largest power of two up to 16384 whose layout keeps the base layout's
  // blocks per SM (a larger buffer only means fewer overflow re-passes: the stored set is every candidate below T)
  auto per_sm = [&](int buf) {
    const int tot = layout(buf, nt).total;
    return tot > optin ? 0 : std::min(1024 / nt, smsm / (tot + 1024));
  };
  int BUF = BUF0;
  if (g_buf32 > 0) BUF = g_buf32;
  else if (g_bufauto)
    for (int b = 16384; b > BUF0; b >>= 1)
      if (per_sm(b) >= per_sm(BUF0)) { BUF = b; break; }
  TORCH_CHECK(k4 || (BUF >= K && BUF <= 65536 && BUF % 512 == 0), "candidate buffer");
  // opt L41: MODE 6 with the L1 tables: one spill area of g_spn keys per resident block (at most 2048 / nt
  // blocks per SM by threads), claimed by flag; the gather reads buf's keys into 8 registers per thread (BUF <= 8 nt)
  torch::Tensor spill, spf;
  if (a6 && a.p5 && g_spn > 0 && BUF <= 8 * nt) {
    a.nres = nsm * (2048 / nt);
    a.spn = g_spn;
    spill = torch::empty({(int64_t)a.nres * a.spn}, X.options().dtype(torch::kInt64));
    spf = torch::zeros({a.nres}, X.options().dtype(torch::kInt32));
    a.spill = reinterpret_cast<unsigned long long*>(spill.data_ptr<int64_t>());
    a.spf = spf.data_ptr<int>();
    a.tmul = (float)g_tmul6;
    a.lt6 = g_lt6 ? 1 : 0;
    a.tg0 = g_tg0 > 0 ? g_tg0 : BUF;
    a.tgs = g_tgs > 0 ? g_tgs : BUF / 2;
  }
  // L37's fill target between need (K) and the buffer: cmp's buffer is 2 K (keep 2048), the plain one 4 K
  A32 ac = a;
  ac.ftgt = std::min(a.ftgt, (float)(K + BUFc) / (float)(2 * K));
  // opt K6: mode 4's compact keep > 2048 launch (one 1024-thread block per SM) keeps the keys past its buffer
  // in a spill area as L41 (an overflow then gathers instead of re-passing); BUFc <= 8 x 1024 for the gather
  if (k4 && g_spn4 > 0 && BUFc <= 8 * 1024) {
    ac.nres = nsm * 2;
    ac.spn = g_spn4;
    spill = torch::empty({(int64_t)ac.nres * ac.spn}, X.options().dtype(torch::kInt64));
    spf = torch::zeros({ac.nres}, X.options().dtype(torch::kInt32));
    ac.spill = reinterpret_cast<unsigned long long*>(spill.data_ptr<int64_t>());
    ac.spf = spf.data_ptr<int>();
  }
  auto states = torch::empty({raw ? 0 : B, n}, X.options().dtype(torch::kInt64));
  auto status = torch::zeros({B}, X.options().dtype(torch::kInt32));
  auto gl = torch::empty({B, n, K}, X.options().dtype(torch::kInt32));
  auto gp = torch::empty({B, n, K}, X.options().dtype(torch::kInt16));
  auto gc = torch::empty({raw ? B : 0, K}, X.options());
  const Lay32 ly = layout(BUF, nt),
              lyc = Lay32((int)K, n, cmp ? BUFc : BUF, 0, 0, a.t4, 1 << LB, 0, k4 ? 1024 : 512, k4 ? cw : 1);
  const size_t sm = ly.total, smc = lyc.total;
  // run-time layout guard (never launch a misaligned or oversized layout; L60: the plain one is not launched)
  TORCH_CHECK(k4 || (ly.ok() && sm <= (size_t)optin), "pmfast32 shared layout check failed: total ", sm, " optin ", optin);
  TORCH_CHECK(!cmp || (lyc.ok() && smc <= (size_t)optin), "pmfast32 compact layout check failed: total ", smc);
  // global buffers: the outputs are fresh allocations (256-byte aligned); X is read as fp32
  TORCH_CHECK((reinterpret_cast<uintptr_t>(gl.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(gp.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(states.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(X.data_ptr()) & 3) == 0,
              "pmfast32 global buffers misaligned");
#ifdef CKCHECK
  {
    const unsigned long long z = 0;
    TORCH_CHECK(cudaMemcpyToSymbol(g_ckerr, &z, sizeof(z)) == cudaSuccess);
  }
#endif
  auto stream = at::cuda::getCurrentCUDAStream();
  const int mode = (int)(x17 & 0xFF);
#ifdef __HIP_PLATFORM_AMD__
#define PM32_CONFIG_SMEM(KFN, CM, SMB) do { (void)(KFN); (void)(CM); TORCH_CHECK((int)(SMB) <= optin, "shared memory request too large: ", (SMB), " > ", optin); } while (0)
#else
#define PM32_CONFIG_SMEM(KFN, CM, SMB)                                                                            \
  do {                                                                                                            \
    {                                                                                                             \
      cudaError_t _ae = cudaFuncSetAttribute((KFN), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(SMB));     \
      if (_ae != cudaSuccess) (void)cudaGetLastError();                                                           \
      TORCH_CHECK(_ae == cudaSuccess, "shared memory request too large: ", (SMB),                                 \
                  " (", cudaGetErrorString(_ae), ")");                                                            \
    }                                                                                                             \
    if (CM) { /* two blocks per SM need the largest shared-memory carveout */                                     \
      cudaError_t _ce = cudaFuncSetAttribute((KFN), cudaFuncAttributePreferredSharedMemoryCarveout,               \
                                             (int)cudaSharedmemCarveoutMaxShared);                                \
      if (_ce != cudaSuccess) (void)cudaGetLastError();                                                           \
      TORCH_CHECK(_ce == cudaSuccess, "carveout (", cudaGetErrorString(_ce), ")");                                \
    }                                                                                                             \
  } while (0)
#endif
#define PM32_LAUNCH(MD, NTB, CM, RD, SMB, BUFB, AB)                                                               \
  {                                                                                                               \
    auto k = pm32_fwd<MD, NTB, CM, RD>;                                                                           \
    PM32_CONFIG_SMEM(k, CM, SMB);                                                                                 \
    k<<<B, NTB, (SMB), stream>>>(X.data_ptr<float>(), cstart.numel() ? cstart.data_ptr<int>() : nullptr,          \
                                cend.numel() ? cend.data_ptr<int>() : nullptr, B, n, (int)K, (BUFB), (int)par0,  \
                                (AB), reinterpret_cast<uint32_t*>(gl.data_ptr<int>()),                           \
                                reinterpret_cast<uint16_t*>(gp.data_ptr<int16_t>()), states.data_ptr<int64_t>(),  \
                                status.data_ptr<int>(), raw ? gc.data_ptr<float>() : nullptr);                    \
  }
  if (mode == 4 && k4 && cw == 2) PM32_LAUNCH(4, 1024, 2, false, smc, BUFc, ac)
  else if (mode == 4 && k4) PM32_LAUNCH(4, 1024, 1, false, smc, BUFc, ac)
  else if (mode == 4 && cmp) {
    PM32_LAUNCH(4, 512, true, false, smc, BUFc, ac)
    // HcOccupancy: a sequence the compact kernel flagged truncated (status <= -100000: its 2 K buffer could not
    // hold a tie group at the K-th key that the plain buffer holds) is run again, whole, by the plain kernel in the
    // plain configuration (RDO: every other block of this launch returns at once). Its outputs overwrite that
    // sequence's: the plain kernel's states, and its flag only where the plain kernel flags
    if (big) PM32_LAUNCH(4, 1024, false, true, sm, BUF, a) else PM32_LAUNCH(4, 512, false, true, sm, BUF, a)
  }
  else if (mode == 1) PM32_LAUNCH(1, 512, false, false, sm, BUF, a)
  else if (mode == 2) PM32_LAUNCH(2, 512, false, false, sm, BUF, a)
  else if (mode == 3) PM32_LAUNCH(3, 512, false, false, sm, BUF, a)
  else if (mode == 4 && big) PM32_LAUNCH(4, 1024, false, false, sm, BUF, a)
  else if (mode == 4) PM32_LAUNCH(4, 512, false, false, sm, BUF, a)
  else if (mode == 5 && a6 && big) PM32_LAUNCH(6, 1024, false, false, sm, BUF, a)
  else if (mode == 5 && a6) PM32_LAUNCH(6, 512, false, false, sm, BUF, a)
  else if (mode == 5 && big) PM32_LAUNCH(5, 1024, false, false, sm, BUF, a)
  else if (mode == 5) PM32_LAUNCH(5, 512, false, false, sm, BUF, a)
  else PM32_LAUNCH(0, 512, false, false, sm, BUF, a)
#undef PM32_LAUNCH
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "pm32_fwd launch failed");
#ifdef CKCHECK
  {
    unsigned long long e = 0;
    TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    TORCH_CHECK(cudaMemcpyFromSymbol(&e, g_ckerr, sizeof(e)) == cudaSuccess);
    const int site = (int)(e >> 40) - 1;
    TORCH_CHECK(e == 0, "pmfast32 CKCHECK: bad access to ", site >= 0 && site < 24 ? CK_SITES[site] : "?", "[",
                (long long)(e & 0xFFFFFFFFFFull), "] (out of bounds or misaligned base), K ", K, " n ", n, " kS ", kS);
  }
#endif
  if (raw) return {gl, gp, status, gc};
  if (h_pass1 > 0) {
    auto ov = states.select(1, h_pass1).bitwise_and((int64_t)0xFFFFFFFFll).bitwise_right_shift(kS)
                  .bitwise_and((int64_t)maskG).to(torch::kInt32).contiguous();
    return {ov, status};
  }
  return {states, status};
}

std::vector<torch::Tensor> encode_pass(torch::Tensor X, torch::Tensor cstart, torch::Tensor cend, int64_t L, int64_t kS,
                                       int64_t K, int64_t par0, int64_t C0, int64_t C1, int64_t em, int64_t esh,
                                       int64_t oadd, int64_t XR, int64_t xre, int64_t x17, double centre, double unit,
                                       torch::Tensor fv) {
  return run_pass(X, cstart, cend, L, kS, K, par0, C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv, false, 0);
}

std::vector<torch::Tensor> encode_pass1_overlap(torch::Tensor X, torch::Tensor cstart, int64_t h, int64_t L, int64_t kS,
                                                int64_t K, int64_t par0, int64_t C0, int64_t C1, int64_t em, int64_t esh,
                                                int64_t oadd, int64_t XR, int64_t xre, int64_t x17, double centre,
                                                double unit, torch::Tensor fv) {
  auto e = torch::empty({0}, X.options().dtype(torch::kInt32));
  return run_pass(X, cstart, e, L, kS, K, par0, C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv, false, h);
}

std::vector<torch::Tensor> encode_raw(torch::Tensor X, torch::Tensor cstart, torch::Tensor cend, int64_t L, int64_t kS,
                                      int64_t K, int64_t par0, int64_t C0, int64_t C1, int64_t em, int64_t esh,
                                      int64_t oadd, int64_t XR, int64_t xre, int64_t x17, double centre, double unit,
                                      torch::Tensor fv) {
  return run_pass(X, cstart, cend, L, kS, K, par0, C0, C1, em, esh, oadd, XR, xre, x17, centre, unit, fv, true, 0);
}

std::vector<int64_t> prof_read(bool reset) {
#ifdef CKPROF
  unsigned long long h[32];
  TORCH_CHECK(cudaMemcpyFromSymbol(h, g_prof, sizeof(h)) == cudaSuccess);
  if (reset) {
    unsigned long long z[32] = {0};
    TORCH_CHECK(cudaMemcpyToSymbol(g_prof, z, sizeof(z)) == cudaSuccess);
  }
  return std::vector<int64_t>(h, h + 32);
#else
  (void)reset;
  return {};
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode_pass", &encode_pass, "fast long-state period-2 beam Viterbi pass (states)");
  m.def("encode_pass1_overlap", &encode_pass1_overlap, "fast Pass-1 overlap-only anc[K] beam Viterbi pass");
  m.def("encode_raw", &encode_raw, "the same pass without backtrack: (gl, gp, status, gc) as pm_viterbi.cu forward");
  m.def("set_bound5w", &set_bound5w, "opt L11 (mode-5 two-weight bound) on / off for A / B tests (default on)");
  m.def("set_buf", &set_buf, "candidate buffer size override for tests (0 = default rule)");
  m.def("set_tmul", &set_tmul, "opt L10: first threshold guess = m x the last spread (default 2)");
  m.def("set_tab4", &set_tab4, "opt L3 (mode-4 error table) on / off for A / B tests (default on)");
  m.def("set_spread4", &set_spread4, "opt L12 (mode-4 spread table index) on / off for A / B tests (default on)");
  m.def("set_bufauto", &set_bufauto, "opt L18 (largest candidate buffer at the same occupancy) on / off (tests)");
  m.def("set_dyn4", &set_dyn4, "opt L24 (mode-4 dynamic slot claiming) on / off for A / B tests (default on)");
  m.def("set_dyn5", &set_dyn5, "opt L25 (mode-5 dynamic pair chunks) on / off for A / B tests (default on)");
  m.def("set_flat5", &set_flat5, "opt L28 (mode-5 flattened L11 entry loop) on / off for A / B tests (default off)");
  m.def("set_nt", &set_nt, "opt L14: block size override for tests (0 = rule, 512, 1024)");
  m.def("set_hoist5", &set_hoist5, "opt L16 (mode-5 weights 0-1 once per slot and symbol) on / off for A / B tests");
  m.def("set_umul", &set_umul, "opt L26: under-fill re-pass threshold multiplier (default 2; the base rule's 4)");
  m.def("set_adp", &set_adp, "opt L37 (mode-4 adaptive first pass) on / off for A / B tests (default on)");
  m.def("set_adpf", &set_adpf, "opt L37 factors (chunk threshold multiplier, target fill / K) for tests");
  m.def("set_prune5", &set_prune5, "opt L1 (mode-5 residue bound) on / off for A / B tests (default on)");
  m.def("set_ss6", &set_ss6, "opt L42 (MODE 6 slot sort by bucket bins) on / off for A / B tests (default on)");
  m.def("set_sl6", &set_sl6, "opt L43 (MODE 6 L6 selection scratch in nk5 / pf5) on / off for A / B tests");
  m.def("set_spn", &set_spn, "opt L41: MODE 6 spill keys per block (0 = off) for A / B tests");
  m.def("set_tmul6", &set_tmul6, "opt L41: MODE 6 first-guess multiplier with the spill (any value: same beam)");
  m.def("set_f06", &set_f06, "opt L45 (MODE 6 free first step by (b1, c) bounds) on / off for A / B tests");
  m.def("set_f6p", &set_f6p, "opt L45: first-T rank among the (b1, c) bounds (any value: same beam)");
  m.def("set_h6", &set_h6, "opt L40 (MODE 6 weights 0-2 per slot and symbol + entry bound) on / off for A / B");
  m.def("set_lt6", &set_lt6, "opt L46 (MODE 6 mid-pass threshold lowering) on / off for A / B tests");
  m.def("set_trg6", &set_trg6, "opt L46 trigger counts (first, step; 0 = rule) for tests");
  m.def("set_ps6", &set_ps6, "opt L54 (MODE 6 slot order by entry count) on / off for A / B tests");
  m.def("set_kp6", &set_kp6, "opt L55 (MODE 6 no pass-end gather when the keys fit) on / off for A / B tests");
  m.def("set_al6", &set_al6, "opt L59 (MODE 6 layout: est aliases sst, 8 K buffer) on / off for A / B tests");
  m.def("set_cf0", &set_cf0, "opt K5 (mode-4 unconstrained-step levers on a constrained-end pass's free steps)");
  m.def("set_spn4", &set_spn4, "opt K6: mode-4 compact keep > 2048 spill keys per block (0 = off) for A / B");
  m.def("set_mb4", &set_mb4, "opt L61 (mode-4 entry loop ends at the first entry whose beam cost fails T)");
  m.def("prof_read", &prof_read, "phase clock sums (CKPROF builds)");
  m.def("clear_workspace", &syav_fast::clear_workspace, "Release persistent per-stream SyAv spill buffers");
}
