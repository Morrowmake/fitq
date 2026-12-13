// SPDX-License-Identifier: Apache-2.0
// Ampere+ (sm_80 and newer) beam Viterbi encoder for the FITQ 1.0 Q3 split-trellis codes (t4 / t5 / t6: L = 32,
// kS_c = 8, 4 values / step). A second kernel beside pmsplit.cu, which stays the kernel for smaller beams (K < 512),
// Q2 codes, generic / widened plans, and the reference of this one: the search rule, the fp32 arithmetic and the tie
// order follow pmsplit.cu, and the stored states are bit-identical to encode_pass / encode_pass_ref.
//   - both tail-biting passes of a tile run in one launch: pass 1 uses in-SMEM anc[K] forward-propagation with
//     0-bit exact anc_min == anc_max early-exit and is_p1_last (need_k=1) (zero Pass-1 bt_tile writes, zero serial
//     Pass-1 backtrack); pass 2 runs n - 4 steps + exact fused 3-step closure;
//   - the beam is kept unsorted; states are bucketed by their low group byte so a run shares one lane 0+1 symbol
//     list, with straight-line overlapped 2-way ILP evaluation and warp-ballot emit;
//   - the pruning threshold is predicted via 4 x 1D histograms + 32-bin 1D convolutions (NPB = 32, 184 elements vs
//     4,232 pairs);
//   - select_beam streams buf[] from SMEM with direct bM[] writeback (zero kk[RMAX] register spills, zero sel_i
//     gather) and ccur[256] aliases buf[] during step setup, unlocking 6 blk/SM at K=512 (25.8 KiB) and 3 blk/SM at
//     K=1024 (46.8 KiB, 1536 thr/SM) on sm_80;
//   - zero per-launch host sync: non-finite tiles set status[b] = -999999 in-kernel, and any rare tile that cannot
//     finish on the fast path (huge |x| > 1e15, non-convergent search, or non-standard fv) is completed
//     asynchronously on-stream by a conditional exact retry kernel (if (!io.all_retry && io.hdr[0] == 0) return;);
//   - optional fused FP32 out_dec [B, n, 4] output written directly via float4 STG.128 from best_q in registers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

namespace {

#define QINF __int_as_float(0x7f800000)
#define FULL 0xFFFFFFFFu

constexpr int NBIN = 256;
constexpr int NPB = 32;
constexpr int NMAX = 64;
constexpr int CMAX = 45;
constexpr float X_LIMIT = 1e15f;

static __device__ __constant__ uint32_t c_rcp[33] = {
    0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192, 7282, 6554, 5958,
    5462, 5042, 4682, 4370, 4096, 3856, 3641, 3450, 3277, 3121, 2979, 2850,
    2731, 2622, 2521, 2428, 2341, 2260, 2185, 2115, 2048
};
static __device__ const uint8_t c_n3[48] = {
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136,
    150, 162, 172, 180, 186, 190, 192, 192, 190, 186, 180, 172, 162, 150, 136, 120,
    105, 91, 78, 66, 55, 45, 36, 28, 21, 15, 10, 6, 3, 1, 0, 0
};
static __device__ const uint8_t c_c0_cnt[4][48] = {
    {1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 7, 7, 7, 7, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 9, 9, 9, 9, 6, 6, 6, 6, 3, 3, 3, 3, 1, 1, 1, 1, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 8, 8, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 10, 10, 8, 8, 7, 7, 5, 5, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 5, 5, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 12, 12, 10, 10, 10, 10, 8, 8, 7, 7, 5, 5, 4, 4, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 8, 8, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 10, 10, 8, 8, 7, 7, 5, 5, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0},
};
static __device__ const uint8_t c_sym_c0[4][256] = {
    {0, 25, 18, 27, 20, 29, 23, 32, 25, 18, 27, 5, 30, 23, 32, 25, 3, 12, 21, 30, 23, 32, 10, 35, 28, 21, 30, 8, 17, 26, 35, 28, 6, 15, 8, 33, 26, 35, 13, 22, 31, 24, 33, 11, 20, 13, 38, 31, 9, 18, 11, 20, 29, 38, 16, 25, 18, 27, 36, 14, 23, 16, 25, 34, 12, 21, 14, 23, 16, 41, 19, 28, 21, 14, 39, 17, 26, 19, 28, 21, 15, 24, 17, 26, 19, 28, 22, 31, 24, 17, 26, 4, 29, 22, 31, 24, 2, 27, 20, 29, 22, 31, 9, 34, 27, 20, 29, 7, 16, 25, 34, 27, 5, 14, 23, 32, 25, 34, 12, 21, 30, 23, 32, 10, 19, 12, 37, 30, 8, 17, 10, 35, 28, 37, 15, 24, 17, 26, 35, 13, 22, 15, 24, 33, 11, 20, 13, 22, 31, 40, 18, 27, 20, 13, 38, 16, 25, 18, 27, 20, 14, 23, 16, 25, 18, 43, 21, 30, 23, 16, 25, 19, 28, 21, 30, 23, 1, 26, 19, 28, 21, 30, 8, 33, 26, 19, 28, 6, 31, 24, 33, 26, 4, 13, 22, 31, 24, 33, 11, 20, 29, 22, 31, 9, 18, 27, 36, 29, 7, 16, 9, 34, 27, 36, 14, 23, 16, 25, 34, 12, 21, 14, 39, 32, 10, 19, 12, 21, 30, 39, 17, 26, 19, 12, 37, 15, 24, 17, 26, 35, 13, 22, 15, 24, 17, 42, 20, 29, 22, 15, 24, 18, 27, 20, 29, 22},
    {0, 33, 35, 21, 38, 24, 26, 27, 29, 31, 32, 34, 20, 37, 23, 25, 11, 28, 30, 16, 33, 19, 21, 22, 24, 26, 27, 29, 15, 32, 18, 20, 6, 23, 25, 11, 28, 14, 16, 17, 19, 21, 22, 24, 10, 27, 13, 15, 1, 18, 20, 6, 39, 25, 27, 28, 30, 32, 33, 35, 21, 38, 24, 26, 12, 29, 31, 17, 34, 20, 22, 23, 25, 27, 28, 30, 16, 33, 19, 21, 7, 24, 26, 12, 29, 15, 17, 18, 20, 22, 23, 25, 11, 28, 14, 16, 2, 19, 21, 7, 24, 10, 12, 29, 31, 33, 34, 36, 22, 39, 25, 27, 13, 30, 32, 18, 35, 21, 23, 24, 26, 28, 29, 31, 17, 34, 20, 22, 8, 25, 27, 13, 30, 16, 18, 19, 21, 23, 24, 26, 12, 29, 15, 17, 3, 20, 22, 8, 25, 11, 13, 14, 16, 18, 35, 37, 23, 40, 26, 28, 14, 31, 33, 19, 36, 22, 24, 25, 27, 29, 30, 32, 18, 35, 21, 23, 9, 26, 28, 14, 31, 17, 19, 20, 22, 24, 25, 27, 13, 30, 16, 18, 4, 21, 23, 9, 26, 12, 14, 15, 17, 19, 20, 22, 8, 41, 27, 29, 15, 32, 34, 20, 37, 23, 25, 26, 28, 30, 31, 33, 19, 36, 22, 24, 10, 27, 29, 15, 32, 18, 20, 21, 23, 25, 26, 28, 14, 31, 17, 19, 5, 22, 24, 10, 27, 13, 15, 16, 18, 20, 21, 23, 9, 26, 12, 14},
    {0, 20, 25, 30, 19, 24, 28, 17, 22, 27, 16, 36, 25, 14, 19, 24, 13, 33, 22, 27, 16, 21, 41, 14, 19, 24, 13, 33, 38, 11, 16, 21, 10, 30, 35, 24, 13, 18, 38, 27, 16, 21, 10, 30, 35, 24, 13, 18, 7, 27, 32, 37, 10, 15, 35, 24, 29, 18, 7, 27, 32, 21, 26, 15, 4, 24, 29, 34, 23, 12, 32, 21, 26, 31, 4, 24, 29, 18, 23, 28, 1, 21, 26, 31, 20, 25, 29, 18, 23, 28, 17, 37, 26, 15, 20, 25, 14, 18, 23, 28, 17, 22, 42, 15, 20, 25, 14, 34, 39, 12, 17, 22, 11, 31, 20, 25, 14, 19, 39, 28, 17, 22, 11, 31, 36, 25, 14, 19, 8, 28, 33, 22, 11, 16, 36, 25, 30, 19, 8, 28, 33, 22, 27, 16, 5, 25, 30, 35, 8, 13, 33, 22, 27, 32, 5, 25, 30, 19, 24, 29, 2, 22, 27, 32, 21, 10, 30, 19, 24, 29, 18, 22, 27, 16, 21, 26, 15, 19, 24, 29, 18, 23, 43, 16, 21, 26, 15, 35, 24, 13, 18, 23, 12, 32, 21, 26, 15, 20, 40, 29, 18, 23, 12, 32, 37, 10, 15, 20, 9, 29, 34, 23, 12, 17, 37, 26, 31, 20, 9, 29, 34, 23, 12, 17, 6, 26, 31, 36, 9, 14, 34, 23, 28, 33, 6, 26, 31, 20, 25, 14, 3, 23, 28, 33, 22, 11, 31, 20, 25, 30, 19, 23, 28, 17, 22, 27},
    {0, 12, 24, 20, 32, 28, 25, 21, 17, 29, 25, 22, 18, 30, 26, 22, 3, 15, 27, 23, 35, 31, 12, 8, 20, 32, 28, 25, 21, 33, 13, 25, 6, 18, 30, 26, 38, 18, 15, 11, 23, 35, 31, 28, 8, 20, 16, 28, 9, 21, 33, 29, 25, 21, 18, 14, 26, 38, 34, 15, 11, 23, 19, 31, 12, 24, 20, 16, 28, 24, 21, 17, 29, 41, 21, 18, 14, 26, 22, 34, 15, 11, 23, 19, 31, 27, 24, 20, 16, 28, 24, 21, 17, 29, 25, 37, 2, 14, 26, 22, 34, 30, 27, 7, 19, 31, 27, 24, 20, 32, 12, 24, 5, 17, 29, 25, 37, 33, 14, 10, 22, 34, 30, 27, 23, 19, 15, 27, 8, 20, 32, 28, 24, 20, 17, 13, 25, 37, 33, 14, 10, 22, 18, 30, 11, 23, 35, 15, 27, 23, 20, 16, 28, 40, 20, 17, 13, 25, 21, 33, 14, 10, 22, 18, 30, 26, 23, 19, 31, 27, 23, 20, 16, 28, 24, 36, 1, 13, 25, 21, 33, 29, 26, 6, 18, 30, 26, 23, 19, 31, 27, 23, 4, 16, 28, 24, 36, 32, 13, 9, 21, 33, 29, 26, 22, 18, 14, 26, 7, 19, 31, 27, 39, 19, 16, 12, 24, 36, 32, 29, 9, 21, 17, 29, 10, 22, 34, 14, 26, 22, 19, 15, 27, 39, 35, 16, 12, 24, 20, 32, 13, 25, 21, 17, 29, 25, 22, 18, 30, 26, 22, 19, 15, 27, 23, 35},
};
static __device__ const uint8_t c_sym_rank[4][256] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 0, 1, 2, 2, 0, 0, 0, 1, 2, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 2, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 2, 1, 2, 1, 1, 0, 3, 3, 2, 0, 0, 3, 1, 4, 0, 1, 2, 1, 4, 2, 0, 0, 2, 3, 2, 0, 1, 2, 1, 3, 4, 1, 1, 2, 3, 2, 4, 1, 2, 2, 3, 4, 0, 2, 2, 3, 3, 0, 3, 3, 3, 3, 4, 1, 1, 4, 4, 4, 0, 3, 5, 2, 5, 1, 3, 5, 3, 6, 3, 2, 5, 3, 6, 4, 1, 3, 3, 0, 4, 2, 4, 2, 3, 5, 1, 2, 4, 5, 5, 4, 2, 4, 3, 5, 2, 2, 5, 3, 5, 5, 0, 4, 6, 6, 4, 2, 4, 7, 5, 7, 7, 4, 7, 5, 8, 6, 0, 6, 5, 8, 6, 9, 4, 6, 7, 6, 9, 0, 6, 5, 7, 8, 7, 3, 3, 7, 6, 8, 1, 6, 6, 4, 8, 1, 5, 6, 7, 7, 5, 3, 8, 5, 7, 8, 2, 7, 8, 1, 6, 1, 7, 3, 4, 9, 2, 5, 10, 8, 10, 5, 4, 9, 6, 1, 5, 3, 7, 5, 10, 8, 2, 6, 9, 8, 6, 2, 4, 8, 7, 10, 5, 6, 8, 5, 9, 8, 0, 9, 7, 9, 6, 10, 8, 10, 10, 8, 10},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 2, 1, 2, 0, 2, 0, 1, 0, 1, 2, 1, 0, 2, 3, 2, 1, 2, 2, 1, 3, 1, 3, 2, 0, 2, 1, 1, 1, 3, 2, 2, 3, 4, 3, 2, 2, 3, 2, 4, 0, 4, 3, 1, 3, 2, 2, 2, 4, 3, 3, 4, 2, 4, 1, 3, 0, 3, 5, 1, 5, 1, 2, 4, 2, 4, 2, 0, 4, 1, 5, 5, 1, 3, 3, 3, 2, 6, 4, 6, 4, 5, 5, 3, 3, 3, 5, 5, 0, 6, 6, 2, 4, 4, 4, 4, 7, 5, 7, 5, 3, 6, 3, 4, 0, 6, 6, 1, 7, 3, 3, 2, 5, 5, 3, 1, 6, 0, 6, 6, 3, 4, 5, 5, 1, 7, 8, 8, 7, 7, 5, 4, 6, 4, 8, 7, 0, 7, 7, 4, 5, 5, 6, 7, 8, 9, 9, 8, 4, 6, 6, 7, 0, 9, 8, 1, 8, 4, 5, 4, 6, 7, 8, 9, 2, 0, 9, 8, 5, 5, 4, 9, 2, 9, 10, 9, 8, 7, 6, 6, 8, 2, 10, 10, 2, 10, 9, 6, 6, 8, 10, 10, 10, 11, 10, 9, 6, 7, 7, 9, 0, 11, 11, 3, 11, 5, 7, 7, 9, 11, 11, 11, 2, 11, 5, 7},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 2, 2, 1, 1, 0, 0, 2, 1, 0, 1, 0, 3, 2, 0, 1, 2, 3, 2, 1, 2, 1, 4, 3, 1, 0, 3, 0, 0, 2, 0, 2, 5, 0, 2, 1, 4, 1, 3, 0, 1, 0, 6, 1, 0, 0, 0, 2, 4, 1, 0, 1, 7, 2, 3, 1, 1, 0, 5, 2, 1, 1, 2, 3, 4, 2, 2, 1, 1, 3, 2, 2, 3, 2, 5, 3, 3, 2, 2, 0, 3, 3, 4, 3, 1, 0, 1, 3, 3, 1, 2, 4, 5, 4, 3, 1, 4, 4, 4, 2, 3, 1, 6, 5, 4, 0, 5, 2, 5, 3, 4, 2, 7, 3, 5, 1, 6, 3, 6, 5, 5, 0, 8, 4, 3, 2, 4, 4, 7, 6, 3, 1, 9, 5, 6, 8, 4, 0, 8, 7, 4, 6, 3, 6, 7, 9, 5, 6, 9, 8, 6, 7, 4, 4, 8, 10, 6, 7, 4, 0, 7, 8, 5, 5, 4, 11, 5, 8, 5, 2, 5, 9, 6, 6, 5, 0, 7, 9, 6, 3, 6, 2, 4, 7, 6, 0, 8, 2, 7, 4, 5, 3, 7, 4, 7, 1, 9, 3, 8, 5, 6, 0, 8, 5, 3, 2, 6, 4, 9, 7, 5, 1, 9, 6, 8, 10, 7, 0, 10, 8, 6, 10, 4, 7, 9, 11, 7, 9, 11, 9, 7, 11, 9},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 2, 1, 0, 0, 3, 0, 1, 1, 1, 0, 2, 1, 0, 1, 1, 1, 2, 1, 2, 0, 3, 0, 2, 1, 1, 4, 3, 3, 0, 2, 1, 0, 2, 1, 2, 0, 2, 2, 1, 3, 1, 4, 2, 4, 1, 2, 0, 5, 4, 1, 3, 2, 1, 3, 2, 3, 1, 3, 1, 3, 4, 2, 5, 4, 6, 2, 3, 5, 0, 0, 2, 4, 3, 2, 2, 2, 0, 2, 4, 3, 5, 5, 2, 3, 6, 0, 3, 4, 6, 1, 2, 3, 0, 4, 3, 3, 4, 4, 3, 4, 5, 2, 6, 3, 6, 7, 7, 4, 1, 7, 2, 3, 4, 1, 5, 5, 4, 3, 5, 2, 5, 6, 6, 8, 3, 7, 0, 9, 5, 2, 8, 7, 4, 5, 2, 6, 6, 5, 5, 7, 4, 5, 7, 8, 10, 4, 8, 8, 0, 0, 3, 9, 8, 5, 5, 6, 1, 7, 6, 7, 9, 5, 6, 8, 10, 0, 5, 9, 9, 1, 4, 4, 1, 9, 6, 6, 8, 7, 8, 6, 9, 1, 6, 7, 9, 0, 7, 6, 4, 10, 2, 5, 7, 2, 10, 6, 8, 3, 8, 4, 7, 10, 9, 8, 6, 10, 1, 3, 7, 5, 11, 11, 6, 5, 10, 11, 7, 9, 11, 10, 9, 7, 11, 11, 9, 7, 11, 11, 4},
};

struct BeamArgs {
  uint32_t K0[4];
  uint32_t K1[4];
  int f_bits, sc, delta;
  float centre, unit;
  float tmul;
  int is_std_fv;
};

struct KernelIO {
  const float* X;
  uint32_t* bt_pool;
  int64_t* states_out;
  float* out_dec;      // optional [B, n, 4] fp32 decoded values (nullptr if unused)
  int* status_out;     // optional [B] int32: 0 = ok, -999999 = non-finite, < 0 = error
  int* status_acc;     // optional [1] int32 device accumulator (bit 0: non-finite, bit 1: error)
  int* tile_ctr;       // meta[2]
  int* retry_ctr;      // meta[3]
  int* hdr;            // meta[0] = number of tiles queued for on-stream retry
  int* retry_idx;      // [B] int32 tile indices for on-stream retry
  int B, n, K, persistent, all_retry;
};

__device__ __forceinline__ void record_tile_status(const KernelIO& io, int b, int code) {
  if (io.status_out) io.status_out[b] = code;
  if (io.status_acc && code != 0) {
    atomicOr(io.status_acc, (code == -999999) ? 1 : 2);
  }
}

struct alignas(16) Fixed {
  float tab_err[256];             // 1024 B (4 x 64 floats, shift-6 addressing)
  float e0s[256];                 // 1024 B (coalesced lane-0 error sorted by ro[])
  int hist[NBIN];                 // 1024 B
  uint8_t ro[256];                //  256 B
  float wmin[16];                 //   64 B
  float em[4];                    //   16 B
  float e0lb8[8];                 //   32 B
  unsigned long long wbest[32];   //  256 B (supports up to NT=1024 -> 32 warps)
  float em_sum, Mmin, T, D, base, T_lo, T_hi, rho, cal;
  int Kcur, cnt, next, ndrop, eb, prev_acc, ecur, flag, m_eb, nsup;
  unsigned umin, umax, umin_sel, ub, anc_min, anc_max;
  unsigned long long cut;
  int besti, o_state, fail, tile_b;
  int pad0, pad1;
};

static_assert((sizeof(Fixed) & 15) == 0, "Fixed must be 16-byte aligned");

extern __shared__ __align__(16) unsigned char g_smem[];

template <int KM, int NT, int CAP>
struct Lay {
  static constexpr int NW = NT / 32;
  static constexpr int BUF = 2 * KM;
  static constexpr int HB = (KM == 512) ? 9 : ((KM == 1024) ? 10 : 11);
  // At KM=2048, HHB=11 (2048 buckets) shrinks Lay<2048,512,128>::total to 82,672 B <= 82,944 B (81 KiB),
  // unlocking 2 blocks/SM (1024 thr/SM, 64 regs) on 163 KiB sm_80 GPUs!
  static constexpr int HHB = (KM == 2048) ? HB : (HB + 1);
  static constexpr int HS_DEDUP = 1 << HHB;
  static constexpr int RMAX = (BUF + NT - 1) / NT;
  static constexpr int RB = (KM + NT - 1) / NT;
  static constexpr int up(int o) { return (o + 15) & ~15; }

  static constexpr int o_xs   = (int)sizeof(Fixed);
  static constexpr int o_bG   = up(o_xs + NMAX * 16);
  static constexpr int o_bM   = up(o_bG + KM * 4);
  static constexpr int o_buf  = up(o_bM + KM * 4);
  static constexpr int o_anc  = up(o_buf + BUF * 8);
  static constexpr int o_perm = up(o_anc + KM * 4);
  // Union after perm[KM]:
  //   Branch 1 (build_rings + eval_hits): ring[KM] (2*KM) + max(head[KM] (4*KM), lst_e+lst_s (5*NW*CAP))
  //   Branch 2 (dedup when !mate):        nxt[BUF] (4*KM) + hhead[HS_DEDUP] (4*HS_DEDUP)
  //   Branch 3 (select_beam):             new_u[KM] (4*KM) + new_anc[KM] (4*KM) (edge[64] = 512 B before writeback)
  static constexpr int o_ua        = up(o_perm + KM * 2);
  static constexpr int o_eval_sc   = up(o_ua + KM * 2);  // after ring[KM]
  static constexpr int sz_head     = KM * 4;
  static constexpr int sz_lst      = NW * CAP * 5;
  static constexpr int sz_b1       = (o_eval_sc - o_ua) + ((sz_head > sz_lst) ? sz_head : sz_lst);
  static constexpr int o_hhead     = up(o_ua + BUF * 2);  // after nxt[BUF]
  static constexpr int sz_b2       = (o_hhead - o_ua) + HS_DEDUP * 4;
  static constexpr int sz_b3       = KM * 8;
  static constexpr int sz_ua0      = (sz_b1 > sz_b2) ? sz_b1 : sz_b2;
  static constexpr int sz_ua       = (sz_ua0 > sz_b3) ? sz_ua0 : sz_b3;
  static constexpr int total       = up(o_ua + sz_ua);

  static __device__ __forceinline__ Fixed* F() { return reinterpret_cast<Fixed*>(g_smem); }
  static __device__ __forceinline__ float* xs() { return reinterpret_cast<float*>(g_smem + o_xs); }
  static __device__ __forceinline__ uint32_t* bG() { return reinterpret_cast<uint32_t*>(g_smem + o_bG); }
  static __device__ __forceinline__ float* bM() { return reinterpret_cast<float*>(g_smem + o_bM); }
  static __device__ __forceinline__ unsigned long long* buf() { return reinterpret_cast<unsigned long long*>(g_smem + o_buf); }
  static __device__ __forceinline__ int* ccur() { return reinterpret_cast<int*>(g_smem + o_buf); }
  static __device__ __forceinline__ uint32_t* anc() { return reinterpret_cast<uint32_t*>(g_smem + o_anc); }
  static __device__ __forceinline__ uint16_t* perm() { return reinterpret_cast<uint16_t*>(g_smem + o_perm); }
  static __device__ __forceinline__ uint16_t* ring() { return reinterpret_cast<uint16_t*>(g_smem + o_ua); }
  static __device__ __forceinline__ int* head() { return reinterpret_cast<int*>(g_smem + o_eval_sc); }
  static __device__ __forceinline__ float* lst_e() { return reinterpret_cast<float*>(g_smem + o_eval_sc); }
  static __device__ __forceinline__ uint8_t* lst_s() { return reinterpret_cast<uint8_t*>(g_smem + o_eval_sc + NW * CAP * 4); }
  static __device__ __forceinline__ uint16_t* nxt() { return reinterpret_cast<uint16_t*>(g_smem + o_ua); }
  static __device__ __forceinline__ int* hhead() { return reinterpret_cast<int*>(g_smem + o_hhead); }
  static __device__ __forceinline__ unsigned long long* edge() { return reinterpret_cast<unsigned long long*>(g_smem + o_ua); }
  static __device__ __forceinline__ uint32_t* new_u() { return reinterpret_cast<uint32_t*>(g_smem + o_ua); }
  static __device__ __forceinline__ uint32_t* new_anc() { return reinterpret_cast<uint32_t*>(g_smem + o_ua + KM * 4); }
  static __device__ __forceinline__ uint32_t hit_u(uint32_t low) {
    return ((bG()[low >> 8] & 0xFFFFu) << 8) | (low & 0xFFu);
  }
};

static_assert(Lay<2048, 512, 128>::total <= 82944, "K=2048 NT=512 must fit 2 blocks/SM on sm_80 (<= 81 KiB)");

__device__ __forceinline__ unsigned lanemask_lt() {
  unsigned m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

__device__ __forceinline__ float lane_err_q(float xv, int q, float centre, float unit) {
  const float d = xv - ((float)q - centre) * unit;
  return d * d;
}

__device__ __forceinline__ uint32_t coarse_word(uint32_t A, uint32_t B) {
  return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

__device__ __forceinline__ float step_err_exact(uint32_t c, const float* __restrict__ tab_err) {
  float e = tab_err[c & 0xFFu];
  e += tab_err[64u + ((c >> 8) & 0xFFu)];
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
  const T other = __shfl_xor_sync(FULL, val, j2);
  const bool take_min = (((lane & j2) == 0) == ascending);
  val = take_min ? min(val, other) : max(val, other);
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

__device__ __forceinline__ float warp_min(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(FULL, v, off));
  return v;
}

__device__ __forceinline__ void scan_hist256(Fixed* const F, int need, int lane) {
  int acc = 0, ebl = NBIN - 1, prev = 0, meb = 0;
  for (int b0 = 0; b0 < NBIN; b0 += 32) {
    const int hv = F->hist[b0 + lane];
    int inc = hv;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int y = __shfl_up_sync(FULL, inc, off);
      if (lane >= off) inc += y;
    }
    const unsigned hb = __ballot_sync(FULL, acc + inc >= need);
    if (hb) {
      const int lhit = __ffs(hb) - 1;
      ebl = b0 + lhit;
      prev = acc + __shfl_sync(FULL, inc - hv, lhit);
      meb = __shfl_sync(FULL, hv, lhit);
      break;
    }
    acc += __shfl_sync(FULL, inc, 31);
  }
  if (lane == 0) {
    F->eb = ebl;
    F->prev_acc = prev;
    F->m_eb = meb;
    F->ecur = 0;
  }
}

// 1D NPB=32 threshold predictor: 4 separate 1D per-lane histograms (184 elements vs 4,232 pairs!)
// + HM[32] in F->hist[0..159], then 4 tiny 32-bin 1D convolutions (H01, H23, P, Q).
template <int KM, int NT, int CAP>
__device__ __forceinline__ void predict_T(int Kcur, float target) {
  using L = Lay<KM, NT, CAP>;
  Fixed* const F = L::F();
  const int tid = threadIdx.x;
  float* const H01 = reinterpret_cast<float*>(F->hist + 160);
  float* const H23 = reinterpret_cast<float*>(F->hist + 192);
  float* const P   = reinterpret_cast<float*>(F->hist + 224);

  for (int tries = 0; tries < 12; tries++) {
    const float D = F->D;
    const float inv = (float)NPB / D;
    if (tid < 160) F->hist[tid] = 0;
    __syncthreads();

    if (tid < 256) {
      const int v = tid >> 6;
      const int cv = tid & 63;
      if (cv <= CMAX) {
        const float fa = (F->tab_err[tid] - F->em[v]) * inv;
        if (fa < (float)NPB) {
          atomicAdd(reinterpret_cast<unsigned*>(&F->hist[v * NPB + (int)fa]),
                    (unsigned)__ldg(&c_n3[cv]));
        }
      }
    }
    const float Mmin = F->Mmin;
    const int kcur_u = (Kcur + NT - 1) & ~(NT - 1);
    for (int j = tid; j < kcur_u; j += NT) {
      if (j < Kcur) {
        const float fa = (L::bM()[j] - Mmin) * inv;
        if (fa < (float)NPB) atomicAdd(&F->hist[128 + (int)fa], 1);
      }
    }
    __syncthreads();

    if (tid < 256) {
      const int pr = tid >> 7;
      const int local = tid & 127;
      const int ko = local >> 2;
      const int sub = local & 3;
      const int bA = pr * 64;
      const int bB = pr * 64 + 32;
      float s = 0.0f;
      for (int a = sub; a <= ko; a += 4) {
        s += (float)(unsigned)F->hist[bA + a] * (float)(unsigned)F->hist[bB + ko - a];
      }
      s += __shfl_xor_sync(FULL, s, 1);
      s += __shfl_xor_sync(FULL, s, 2);
      if (sub == 0) (pr ? H23 : H01)[ko] = s;
    }
    __syncthreads();

    if (tid < 128) {
      const int ko = tid >> 2;
      const int sub = tid & 3;
      float s = 0.0f;
      for (int a = sub; a <= ko; a += 4) {
        s += (float)F->hist[128 + a] * H01[ko - a];
      }
      s += __shfl_xor_sync(FULL, s, 1);
      s += __shfl_xor_sync(FULL, s, 2);
      if (sub == 0) P[ko] = s;
    }
    __syncthreads();

    if (tid < 32) {
      const int lane = tid;
      float q = 0.0f;
      for (int a = 0; a <= lane; a++) q += P[a] * H23[lane - a];
      const float thr = target * 1099511627776.0f;
      float ia = q;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float y = __shfl_up_sync(FULL, ia, off);
        if (lane >= off) ia += y;
      }
      const unsigned hb = __ballot_sync(FULL, ia >= thr);
      const int k = hb ? (__ffs(hb) - 1) : NPB;
      if (lane == 0) {
        const float d = D / (float)NPB;
        if (k >= NPB && tries < 11) {
          F->D = D * 8.0f;
          F->flag = 1;
        } else if (k < 10 && tries < 11) {
          F->D = (k < 1) ? D * 0.125f : (float)(k + 2) * d * 1.4f;
          F->flag = 1;
        } else if (k >= NPB) {
          F->T = QINF;
          F->flag = 0;
        } else {
          const float base = F->base;
          float T = base + ((float)k + 1.5f) * d;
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
              T = base + (T_hi - base) * 0.85f;
            }
          }
          if ((T_lo >= 0.0f && !(T > T_lo)) || !(T < T_hi)) F->fail = 1;
          F->T = T;
          F->D = (float)(k + 2) * d * 1.4f;
          F->flag = 0;
        }
      }
    }
    __syncthreads();
    if (!F->flag) break;
  }
}

template <int KM, int NT, int CAP>
__device__ __forceinline__ void build_rings(int Kcur) {
  using L = Lay<KM, NT, CAP>;
  constexpr int HB = L::HB;
  constexpr int RB = L::RB;
  const int tid = threadIdx.x;
  for (int hh = tid; hh < KM; hh += NT) L::head()[hh] = -1;
  __syncthreads();
  const int kcur_u = (Kcur + NT - 1) & ~(NT - 1);
  for (int j = tid; j < kcur_u; j += NT) {
    if (j < Kcur) {
      const uint32_t bk = L::bG()[j] & 0xFFFFu;
      L::ring()[j] = (uint16_t)atomicExch(&L::head()[(int)((bk * 0x9E3779B1u) >> (32 - HB))], j);
    }
  }
  __syncthreads();
  uint16_t rj[RB];
  #pragma unroll
  for (int r = 0; r < RB; r++) {
    const int j = r * NT + tid;
    uint32_t out_j = (uint32_t)j;
    if (j < Kcur) {
      const uint32_t bk = L::bG()[j] & 0xFFFFu;
      uint32_t pn = (uint32_t)L::ring()[j];
      while (pn != 0xFFFFu) {
        if ((L::bG()[pn] & 0xFFFFu) == bk) { out_j = pn; break; }
        pn = (uint32_t)L::ring()[pn];
      }
      if (out_j == (uint32_t)j) {
        pn = (uint32_t)L::head()[(int)((bk * 0x9E3779B1u) >> (32 - HB))];
        while (pn != (uint32_t)j) {
          if ((L::bG()[pn] & 0xFFFFu) == bk) { out_j = pn; break; }
          pn = (uint32_t)L::ring()[pn];
        }
      }
    }
    rj[r] = (uint16_t)out_j;
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < RB; r++) {
    const int j = r * NT + tid;
    if (j < Kcur) L::ring()[j] = rj[r];
  }
  __syncthreads();
}

// Candidate expansion: straight-line UNR-way overlapped LDS evaluation + warp-ballot emit.
template <int KM, int NT, int CAP, int UNR>
__device__ __forceinline__ void eval_hits(int Kcur, bool mate, uint32_t K0p, uint32_t K1p) {
  using L = Lay<KM, NT, CAP>;
  constexpr int BUF = L::BUF;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float* const my_e = L::lst_e() + wid * CAP;
  uint8_t* const my_s = L::lst_s() + wid * CAP;
  const float T = F->T;
  const float em2 = F->em[2], em3 = F->em[3], em_sum = F->em_sum;
  const unsigned below = (1u << lane) - 1u;
  int nsup = 0;

  while (true) {
    int i0 = 0;
    if (lane == 0) i0 = atomicAdd(&F->next, 32);
    i0 = __shfl_sync(FULL, i0, 0);
    if (i0 >= Kcur) break;
    const int p = i0 + lane;
    const bool pv = (p < Kcur);
    uint32_t j = 0u, g = 0u, rgj = 0u;
    float M = QINF;
    if (pv) {
      j = (uint32_t)L::perm()[p];
      M = L::bM()[j];
    }
    const bool alive = pv && (M + em_sum < T);
    const unsigned am = __ballot_sync(FULL, alive);
    const int nv = __popc(am);
    if (nv == 0) continue;
    if (alive) {
      g = L::bG()[j];
      rgj = mate ? (uint32_t)L::ring()[j] : j;
    }
    const int sl = (lane < nv) ? __fns(am, 0, lane + 1) : 0;
    j = __shfl_sync(FULL, j, sl);
    g = __shfl_sync(FULL, g, sl);
    M = __shfl_sync(FULL, M, sl);
    if (mate) rgj = __shfl_sync(FULL, rgj, sl);

    const uint32_t cl = g & 0xFFu;
    const uint32_t clp = __shfl_up_sync(FULL, cl, 1);
    const bool first = (lane < nv) && (lane == 0 || cl != clp);
    unsigned rs = __ballot_sync(FULL, first);

    while (rs) {
      const int r0 = __ffs(rs) - 1;
      rs &= rs - 1u;
      const int r1 = rs ? (__ffs(rs) - 1) : nv;
      const float mm = warp_min((lane >= r0 && lane < r1) ? M : QINF);
      if (!(mm + F->e0lb8[0] < T)) continue;
      const uint32_t clr = (__shfl_sync(FULL, g, r0) & 0xFFu) << 8;

      int cch = 0;
      while (cch < 8) {
        int lst_n = 0;
        do {
          if (!(mm + F->e0lb8[cch] < T)) { cch = 8; break; }
          const int pos = cch * 32 + lane;
          const uint32_t s = (uint32_t)F->ro[pos];
          const uint32_t x = clr | s;
          const uint32_t A = x * K0p, B = x * K1p;
          const uint32_t c1 = ((A >> 8) & 0x0Fu) + ((A >> 12) & 0x0Fu) + ((B >> 8) & 0x0Fu);
          const float e01 = F->e0s[pos] + F->tab_err[64u + c1];
          const bool pass = (mm + ((e01 + em2) + em3) < T);
          const unsigned m = __ballot_sync(FULL, pass);
          if (pass) {
            const int o = lst_n + __popc(m & below);
            my_e[o] = e01;
            my_s[o] = (uint8_t)s;
          }
          lst_n += __popc(m);
          cch++;
        } while (cch < 8 && lst_n <= CAP - 32);
        if (lst_n == 0) continue;
        __syncwarp(FULL);

        int cur = r0;
        while (cur < r1) {
          const int rem = r1 - cur;
          const int nr = (rem >= 16) ? 16 : ((rem >= 9 && rem <= 14) ? 8 : rem);
          const int rc = (int)c_rcp[nr];
          const int G = (32 * rc) >> 16;
          const int gq = (lane * rc) >> 16;
          const int bi = lane - gq * nr;
          const int gi = (gq < G) ? gq : 0x10000;
          const int src = cur + bi;
          const uint32_t hi = __shfl_sync(FULL, g, src) << 8;
          const float Mb = __shfl_sync(FULL, M, src);
          const uint32_t jb = __shfl_sync(FULL, j, src);
          const uint32_t rg = __shfl_sync(FULL, rgj, src);
          const bool run_mates = mate && __any_sync(FULL, rg != jb);
          cur += nr;

          for (int e0i = 0; e0i < lst_n; e0i += UNR * G) {
            uint32_t s_[UNR], cw_[UNR];
            float e_[UNR], cost_[UNR];
            bool v_[UNR];
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              const int ei = e0i + k * G + gi;
              v_[k] = (ei < lst_n);
              const int eic = v_[k] ? ei : 0;
              s_[k] = (uint32_t)my_s[eic];
              e_[k] = my_e[eic];
            }
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              const uint32_t x = hi | s_[k];
              cw_[k] = coarse_word(x * K0p, x * K1p);
            }
            #pragma unroll
            for (int k = 0; k < UNR; k++) e_[k] = e_[k] + F->tab_err[128u + ((cw_[k] >> 16) & 0xFFu)];
            bool anyh = false;
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              cost_[k] = Mb + (e_[k] + F->tab_err[192u + (cw_[k] >> 24)]);
              v_[k] = v_[k] && (cost_[k] < T);
              anyh = anyh || v_[k];
            }
            if (__any_sync(FULL, anyh)) {
              #pragma unroll
              for (int k = 0; k < UNR; k++) {
                bool hit = v_[k];
                const uint32_t s = s_[k];
                const float cost = cost_[k];
                if (run_mates) {
                  const unsigned hm0 = __ballot_sync(FULL, hit);
                  if (hm0) {
                    uint32_t m = rg;
                    const uint32_t mb_bits = __float_as_uint(Mb);
                    while (__any_sync(FULL, hit && m != jb)) {
                      if (hit && m != jb) {
                        const uint32_t gm = L::bG()[m];
                        const float Mm = L::bM()[m];
                        const uint32_t xm = (gm << 8) | s;
                        const uint32_t Am = xm * K0p, Bm = xm * K1p;
                        const uint32_t c3 = ((Am >> 24) & 0x0Fu) + (Am >> 28) + ((Bm >> 24) & 0x0Fu);
                        const float cm = Mm + (e_[k] + F->tab_err[192u + c3]);
                        if (cm < cost || (cm == cost && (__float_as_uint(Mm) < mb_bits ||
                                                         (__float_as_uint(Mm) == mb_bits && gm < (hi >> 8))))) {
                          hit = false;
                        }
                        m = (uint32_t)L::ring()[m];
                      }
                    }
                    nsup += __popc(hm0) - __popc(__ballot_sync(FULL, hit));
                  }
                }
                const unsigned hm = __ballot_sync(FULL, hit);
                if (hm) {
                  int base_idx = 0;
                  if (lane == 0) base_idx = atomicAdd(&F->cnt, __popc(hm));
                  base_idx = __shfl_sync(FULL, base_idx, 0);
                  if (hit) {
                    const int idx = base_idx + __popc(hm & below);
                    if (idx < BUF) {
                      L::buf()[idx] = ((unsigned long long)__float_as_uint(cost) << 32) |
                                      (unsigned long long)((jb << 8) | s);
                    }
                  }
                }
              }
            }
          }
        }
        __syncwarp(FULL);
      }
    }
  }
  if (lane == 0 && nsup) atomicAdd(&F->nsup, nsup);
  __syncthreads();
}

template <int KM, int NT, int CAP>
__device__ __forceinline__ int dedup_and_minmax(int cnt, bool mate, int need_k, bool all_fit) {
  using L = Lay<KM, NT, CAP>;
  constexpr int HS = L::HS_DEDUP;
  constexpr int HB = L::HHB;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;
  const int cnt_u = (cnt + NT - 1) & ~(NT - 1);

  if (!mate) {
    for (int h = tid; h < HS; h += NT) L::hhead()[h] = -1;
    __syncthreads();
    for (int i = tid; i < cnt_u; i += NT) {
      if (i < cnt) {
        const uint32_t u = L::hit_u((uint32_t)L::buf()[i]);
        L::nxt()[i] = (uint16_t)atomicExch(&L::hhead()[(int)((u * 0x9E3779B1u) >> (32 - HB))], i);
      }
    }
    __syncthreads();

    unsigned dropm = 0u;
    int nd = 0;
    uint32_t l_min = 0x7F800000u, l_max = 0u;
    for (int i = tid, r = 0; i < cnt_u; i += NT, r++) {
      if (i < cnt) {
        const unsigned long long kv = L::buf()[i];
        const uint32_t low = (uint32_t)kv;
        const uint32_t cost = (uint32_t)(kv >> 32);
        const uint32_t j1 = low >> 8;
        const uint32_t g1 = L::bG()[j1];
        const uint32_t uv = ((g1 & 0xFFFFu) << 8) | (low & 0xFFu);
        int p = L::hhead()[(int)((uv * 0x9E3779B1u) >> (32 - HB))];
        bool drop = false;
        if (!(p == i && L::nxt()[i] == 0xFFFFu)) {
          while (p >= 0) {
            if (p != i) {
              const unsigned long long kv2 = L::buf()[p];
              const uint32_t low2 = (uint32_t)kv2;
              if (((low2 ^ low) & 0xFFu) == 0u) {
                const uint32_t j2 = low2 >> 8;
                const uint32_t g2 = L::bG()[j2];
                if (((g2 ^ g1) & 0xFFFFu) == 0u) {
                  const uint32_t cost2 = (uint32_t)(kv2 >> 32);
                  bool better = cost2 < cost;
                  if (cost2 == cost) {
                    const uint32_t m1 = __float_as_uint(L::bM()[j1]);
                    const uint32_t m2 = __float_as_uint(L::bM()[j2]);
                    better = (m2 < m1) || (m2 == m1 && g2 < g1);
                  }
                  if (better) { drop = true; break; }
                }
              }
            }
            const int pn = (int)L::nxt()[p];
            p = (pn == 0xFFFF) ? -1 : pn;
          }
        }
        if (drop) {
          dropm |= 1u << r;
          nd++;
        } else {
          l_min = min(l_min, cost);
          l_max = max(l_max, cost);
        }
      }
    }
    __syncwarp(FULL);
    nd = __reduce_add_sync(FULL, nd);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
      l_max = max(l_max, __shfl_xor_sync(FULL, l_max, off));
    }
    if (lane == 0) {
      if (nd) atomicAdd(&F->ndrop, nd);
      atomicMin(&F->umin, l_min);
      atomicMax(&F->umax, l_max);
    }
    __syncthreads();

    const int nu = cnt - F->ndrop;
    if (nu < need_k && !all_fit && F->T != QINF) return nu;
    for (int i = tid, r = 0; i < cnt_u; i += NT, r++) {
      if (i < cnt && ((dropm >> r) & 1u)) L::buf()[i] = ~0ull;
    }
    __syncthreads();
    return nu;
  }

  uint32_t l_min = 0x7F800000u, l_max = 0u;
  for (int i = tid; i < cnt_u; i += NT) {
    if (i < cnt) {
      const uint32_t uc = (uint32_t)(L::buf()[i] >> 32);
      l_min = min(l_min, uc);
      l_max = max(l_max, uc);
    }
  }
  __syncwarp(FULL);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
    l_max = max(l_max, __shfl_xor_sync(FULL, l_max, off));
  }
  if (lane == 0) {
    atomicMin(&F->umin, l_min);
    atomicMax(&F->umax, l_max);
  }
  __syncthreads();
  return cnt;
}

// Top-K by (cost, 24-bit u): streams L::buf() from SMEM, writes L::bM()[k] directly (zero sel_i gather!),
// copies coalesced new_u[] -> bG[] (and new_anc[] -> anc[] in Pass 1).
template <int KM, int NT, int CAP>
__device__ __forceinline__ bool select_beam(
    int cnt, int nu, int K, bool pass1, int t, int h_pass1, uint32_t* __restrict__ bt_row) {
  using L = Lay<KM, NT, CAP>;
  constexpr int RMAX = L::RMAX;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const bool all = (nu <= K);
  const int cnt_u = (cnt + NT - 1) & ~(NT - 1);

  uint32_t edge_lo = 0u;
  int sh = 0;
  unsigned long long cut = ~0ull;

  if (!all) {
    edge_lo = F->umin;
    const uint32_t umax = F->umax;
    int need = K;
    int m_eb = nu;

    if (umax > edge_lo) {
      sh = hist_shift(umax - edge_lo + 1u);
      while (true) {
        for (int i = tid; i < cnt_u; i += NT) {
          if (i < cnt) {
            const unsigned long long kv = L::buf()[i];
            if (kv != ~0ull) {
              const uint32_t uc = (uint32_t)(kv >> 32);
              if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)NBIN) {
                atomicAdd(&F->hist[(int)((uc - edge_lo) >> sh)], 1);
              }
            }
          }
        }
        __syncthreads();
        if (wid == 0) scan_hist256(F, need, lane);
        __syncthreads();
        const uint32_t eb = (uint32_t)F->eb;
        m_eb = F->m_eb;
        need -= F->prev_acc;
        edge_lo += eb << sh;
        if (m_eb == need || m_eb <= 64 || sh == 0) break;
        sh = (sh > 8) ? (sh - 8) : 0;
        if (tid < NBIN) F->hist[tid] = 0;
        __syncthreads();
      }
    } else {
      sh = 0;
    }

    if (m_eb > need) {
      unsigned long long* const edge = L::edge();
      if (m_eb <= 64) {
        for (int i = tid; i < cnt_u; i += NT) {
          if (i < cnt) {
            const unsigned long long kv = L::buf()[i];
            if (kv != ~0ull) {
              const uint32_t uc = (uint32_t)(kv >> 32);
              if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
                const int pos = atomicAdd(&F->ecur, 1);
                edge[pos] = (kv & 0xFFFFFFFF00000000ull) | (unsigned long long)L::hit_u((uint32_t)kv);
              }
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
          if (lane == 0) F->cut = v;
        }
        __syncthreads();
        cut = F->cut;
      } else {
        uint32_t u_lo = 0u;
        int u_sh = 16;
        while (true) {
          if (tid < NBIN) F->hist[tid] = 0;
          __syncthreads();
          for (int i = tid; i < cnt_u; i += NT) {
            if (i < cnt) {
              const unsigned long long kv = L::buf()[i];
              if (kv != ~0ull) {
                const uint32_t uc = (uint32_t)(kv >> 32);
                if (uc == edge_lo) {
                  const uint32_t uv = L::hit_u((uint32_t)kv);
                  if (uv >= u_lo && ((uv - u_lo) >> u_sh) < (uint32_t)NBIN) {
                    atomicAdd(&F->hist[(int)((uv - u_lo) >> u_sh)], 1);
                  }
                }
              }
            }
          }
          __syncthreads();
          if (wid == 0) scan_hist256(F, need, lane);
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
        } else {
          for (int i = tid; i < cnt_u; i += NT) {
            if (i < cnt) {
              const unsigned long long kv = L::buf()[i];
              if (kv != ~0ull) {
                const uint32_t uc = (uint32_t)(kv >> 32);
                if (uc == edge_lo) {
                  const uint32_t uv = L::hit_u((uint32_t)kv);
                  if (uv >= u_lo && ((uv - u_lo) >> u_sh) == 0u) {
                    const int pos = atomicAdd(&F->ecur, 1);
                    edge[pos] = ((unsigned long long)edge_lo << 32) | (unsigned long long)uv;
                  }
                }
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
            if (lane == 0) F->cut = v;
          }
          __syncthreads();
          cut = F->cut;
        }
      }
    }
  }

  const bool need_anc = pass1 && (t >= h_pass1 - 1);
  const bool check_anc = pass1 && (t >= h_pass1 + 6);
  if (tid == 0) {
    F->ecur = 0;
    F->umin_sel = 0x7F800000u;
    F->anc_min = 0xFFFFFFFFu;
    F->anc_max = 0u;
  }
  __syncthreads();

  uint32_t l_min = 0x7F800000u;
  uint32_t l_anc_min = 0xFFFFFFFFu, l_anc_max = 0u;

  for (int r = 0; r < RMAX; r++) {
    const int i = r * NT + tid;
    bool sel = false;
    uint32_t uc = 0u, uv = 0u, low = 0u, anc_v = 0u;
    if (i < cnt) {
      const unsigned long long kv = L::buf()[i];
      if (kv != ~0ull) {
        uc = (uint32_t)(kv >> 32);
        low = (uint32_t)kv;
        uv = L::hit_u(low);
        sel = true;
        if (!all && uc >= edge_lo) {
          sel = (((uc - edge_lo) >> sh) == 0u) &&
                ((((unsigned long long)uc << 32) | (unsigned long long)uv) <= cut);
        }
        if (sel) {
          l_min = min(l_min, uc);
          if (need_anc) {
            anc_v = (t == h_pass1 - 1) ? uv : L::anc()[low >> 8];
            if (check_anc) {
              l_anc_min = min(l_anc_min, anc_v);
              l_anc_max = max(l_anc_max, anc_v);
            }
          }
        }
      }
    }
    const unsigned bb = __ballot_sync(FULL, sel);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atomicAdd(&F->ecur, __popc(bb));
      bw = __shfl_sync(FULL, bw, 0);
      if (sel) {
        const int k = bw + __popc(bb & lanemask_lt());
        if (k < K) {
          L::new_u()[k] = uv;
          L::bM()[k] = __uint_as_float(uc);
          if (need_anc) L::new_anc()[k] = anc_v;
          if (!pass1 && bt_row) bt_row[k] = low;
        }
      }
    }
  }
  __syncwarp(FULL);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
  if (lane == 0) atomicMin(&F->umin_sel, l_min);
  if (check_anc) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      l_anc_min = min(l_anc_min, __shfl_xor_sync(FULL, l_anc_min, off));
      l_anc_max = max(l_anc_max, __shfl_xor_sync(FULL, l_anc_max, off));
    }
    if (lane == 0) {
      atomicMin(&F->anc_min, l_anc_min);
      atomicMax(&F->anc_max, l_anc_max);
    }
  }
  __syncthreads();

  const int Knext = F->ecur;
  if (Knext != (all ? nu : K)) return false;

  const int knext_u = (Knext + NT - 1) & ~(NT - 1);
  for (int k = tid; k < knext_u; k += NT) {
    if (k < Knext) {
      L::bG()[k] = L::new_u()[k];
      if (need_anc) L::anc()[k] = L::new_anc()[k];
    }
  }
  __syncthreads();
  return true;
}

__device__ __forceinline__ void scan_ccur256(int* const ccur, int lane) {
  int acc = 0;
  for (int b0 = 0; b0 < NBIN; b0 += 32) {
    const int cc = ccur[b0 + lane];
    int inc = cc;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int y = __shfl_up_sync(FULL, inc, off);
      if (lane >= off) inc += y;
    }
    ccur[b0 + lane] = acc + (inc - cc);
    acc += __shfl_sync(FULL, inc, 31);
  }
}

template <int KM, int NT, int CAP, int UNR>
__device__ __forceinline__ bool beam_steps(
    const BeamArgs& a, int n, int n_loop, int shift, bool pass1, int h_pass1, int st, int K,
    uint32_t* __restrict__ bt_tile) {
  using L = Lay<KM, NT, CAP>;
  constexpr int BUF = L::BUF;
  constexpr int NW = L::NW;
  Fixed* const F = L::F();
  int* const ccur = L::ccur();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int nf = 1 << a.f_bits;

  if (tid == 0) {
    L::bG()[0] = (uint32_t)st & 0xFFFFFFu;
    L::bM()[0] = 0.0f;
    F->Kcur = 1;
    F->Mmin = 0.0f;
    F->D = 1.0f;
    F->rho = 1.1f;
    F->cal = 1.0f;
    F->fail = 0;
  }
  __syncthreads();

  for (int t = 0; t < n_loop; t++) {
    const int ph = t & 3;
    const uint32_t K0p = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
    const uint32_t K1p = (ph == 0) ? a.K1[0] : (ph == 1) ? a.K1[1] : (ph == 2) ? a.K1[2] : a.K1[3];
    const int Kcur = F->Kcur;
    int tx = t + shift;
    if (tx >= n) tx -= n;
    const float* const xt = L::xs() + 4 * tx;

    if (tid < 256) {
      const int v = tid >> 6;
      const int cv = tid & 63;
      float best_e = QINF;
      if (cv <= CMAX) {
        const float xv = xt[v];
        const int base_q = a.sc * cv;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) best_e = e;
        }
      }
      F->tab_err[tid] = best_e;
      best_e = warp_min(best_e);
      if (lane == 0) F->wmin[wid] = best_e;
      if constexpr (NT < 512) {
        ccur[tid] = 0;
      }
    } else if constexpr (NT >= 512) {
      if (tid < 512) ccur[tid - 256] = 0;
    }
    __syncthreads();

    if (tid == 0) {
      const float em0 = fminf(F->wmin[0], F->wmin[1]);
      const float em1 = fminf(F->wmin[2], F->wmin[3]);
      const float em2 = fminf(F->wmin[4], F->wmin[5]);
      const float em3 = fminf(F->wmin[6], F->wmin[7]);
      F->em[0] = em0; F->em[1] = em1; F->em[2] = em2; F->em[3] = em3;
      float e0123 = em0 + em1; e0123 += em2; e0123 += em3;
      F->em_sum = e0123;
      F->base = F->Mmin + e0123;
      F->T = QINF;
      F->T_lo = -1.0f;
      F->T_hi = QINF;
    }

    if (wid == 0) {
      const float ea = F->tab_err[lane];
      const float eb = (lane + 32 <= CMAX) ? F->tab_err[lane + 32] : QINF;
      unsigned long long ka = ((unsigned long long)__float_as_uint(ea) << 8) | (unsigned long long)lane;
      unsigned long long kb = ((unsigned long long)__float_as_uint(eb) << 8) | (unsigned long long)(lane + 32);
      warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
      const int c0_a = (int)(ka & 63ull);
      const int c0_b = (int)(kb & 63ull);
      const int cnt_a = (int)__ldg(&c_c0_cnt[ph][c0_a]);
      const int cnt_b = (lane + 32 <= CMAX) ? (int)__ldg(&c_c0_cnt[ph][c0_b]) : 0;
      int inc_a = cnt_a;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(FULL, inc_a, off);
        if (lane >= off) inc_a += y;
      }
      const int off_a = inc_a - cnt_a;
      const int tot_a = __shfl_sync(FULL, inc_a, 31);
      int inc_b = cnt_b;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(FULL, inc_b, off);
        if (lane >= off) inc_b += y;
      }
      const int off_b = tot_a + (inc_b - cnt_b);
      F->hist[64 + c0_a] = off_a;
      if (lane + 32 <= CMAX) F->hist[64 + c0_b] = off_b;
    }
    const int kcur_u = (Kcur + NT - 1) & ~(NT - 1);
    if (Kcur > 1) {
      for (int j = tid; j < kcur_u; j += NT) {
        if (j < Kcur) atomicAdd(&ccur[L::bG()[j] & 0xFFu], 1);
      }
    }
    __syncthreads();

    if (tid < 256) {
      const int c0 = (int)__ldg(&c_sym_c0[ph][tid]);
      const int pos = F->hist[64 + c0] + (int)__ldg(&c_sym_rank[ph][tid]);
      const float e0 = F->tab_err[c0];
      F->ro[pos] = (uint8_t)tid;
      F->e0s[pos] = e0;
      if ((pos & 31) == 0) {
        float lb = e0 + F->em[1]; lb += F->em[2]; lb += F->em[3];
        F->e0lb8[pos >> 5] = lb;
      }
    } else if constexpr (NT >= 512) {
      if (wid == 8 && Kcur > 1) scan_ccur256(ccur, lane);
    }
    if constexpr (NT < 512) {
      if (wid == 0 && Kcur > 1) scan_ccur256(ccur, lane);
    }
    __syncthreads();

    if (Kcur == 1) {
      if (tid == 0) L::perm()[0] = 0;
    } else {
      for (int j = tid; j < kcur_u; j += NT) {
        if (j < Kcur) {
          const int pos = atomicAdd(&ccur[L::bG()[j] & 0xFFu], 1);
          L::perm()[pos] = (uint16_t)j;
        }
      }
    }
    __syncthreads();

    const bool is_p1_last = pass1 && (t == n_loop - 1);
    const int need_k = is_p1_last ? 1 : K;
    const bool all_fit = (Kcur * 256 <= BUF);
    const float want = is_p1_last ? fminf((float)K * a.tmul, 64.0f) : ((float)K * a.tmul);
    float rho = F->rho, cal = F->cal;
    float ptarget = want * rho / cal;
    int cnt = 0, nu = 0;
    bool done = false, mate = false, rings = false;

    for (int attempt = 0; attempt < 16; attempt++) {
      if (!all_fit && want * rho > 0.85f * (float)BUF) mate = true;
      if (mate && !rings) {
        build_rings<KM, NT, CAP>(Kcur);
        rings = true;
      }
      if (!all_fit) predict_T<KM, NT, CAP>(Kcur, ptarget);
      if (tid == 0) {
        F->cnt = 0;
        F->next = 0;
        F->nsup = 0;
        F->ndrop = 0;
        F->ecur = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
      }
      if (tid < NBIN) F->hist[tid] = 0;
      __syncthreads();
      if (F->fail) return false;

      eval_hits<KM, NT, CAP, UNR>(Kcur, mate, K0p, K1p);
      cnt = F->cnt;
      const int raw = mate ? (cnt + F->nsup) : cnt;
      if (cnt > BUF) {
        if (all_fit) return false;
        cal = fminf(fmaxf((float)raw / ptarget, 0.0625f), 16.0f);
        if (mate) {
          rho = fminf(fmaxf((float)raw / (float)cnt, 1.0f), 8.0f);
          if (tid == 0) F->T_hi = F->T;
          ptarget = fminf(want * rho / cal, ptarget * 0.9f);
        } else {
          mate = true;
          ptarget = fminf(want * rho / cal, ptarget);
        }
        __syncthreads();
        continue;
      }

      nu = dedup_and_minmax<KM, NT, CAP>(cnt, mate, need_k, all_fit);
      if (nu > 0) {
        rho = fminf(fmaxf((float)raw / (float)nu, 1.0f), 8.0f);
        cal = fminf(fmaxf((float)raw / ptarget, 0.0625f), 16.0f);
      }
      if (nu >= need_k || all_fit || F->T == QINF) {
        done = true;
        break;
      }
      if (tid == 0) F->T_lo = F->T;
      ptarget = fminf(fmaxf(1.15f * want * rho / cal, ptarget * 1.25f), ptarget * 4.0f);
      __syncthreads();
    }

    if (!done || nu <= 0) return false;

    if (is_p1_last) {
      unsigned long long best = ~0ull;
      uint32_t best_j = 0u;
      const int cnt_u = (cnt + NT - 1) & ~(NT - 1);
      for (int i = tid; i < cnt_u; i += NT) {
        if (i < cnt) {
          const unsigned long long kv = L::buf()[i];
          if (kv != ~0ull) {
            const uint32_t uc = (uint32_t)(kv >> 32);
            const uint32_t low = (uint32_t)kv;
            const uint32_t uv = L::hit_u(low);
            const unsigned long long key = ((unsigned long long)uc << 32) | (unsigned long long)uv;
            if (key < best) {
              best = key;
              best_j = low >> 8;
            }
          }
        }
      }
      __syncwarp(FULL);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long ob = __shfl_xor_sync(FULL, best, off);
        const uint32_t oj = __shfl_xor_sync(FULL, best_j, off);
        if (ob < best) { best = ob; best_j = oj; }
      }
      if (lane == 0) {
        F->wbest[wid] = best;
        F->hist[wid] = (int)best_j;
      }
      __syncthreads();
      if (wid == 0) {
        best = (lane < NW) ? F->wbest[lane] : ~0ull;
        best_j = (lane < NW) ? (uint32_t)F->hist[lane] : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const unsigned long long ob = __shfl_xor_sync(FULL, best, off);
          const uint32_t oj = __shfl_xor_sync(FULL, best_j, off);
          if (ob < best) { best = ob; best_j = oj; }
        }
        if (lane == 0) {
          if (best >= 0x7F80000000000000ull) {
            F->flag = 1;
          } else {
            F->o_state = (int)L::anc()[best_j];
            F->flag = 0;
          }
        }
      }
      __syncthreads();
      return (F->flag == 0);
    }

    uint32_t* const bt_row = pass1 ? nullptr : (bt_tile + (size_t)t * (size_t)K);
    if (!select_beam<KM, NT, CAP>(cnt, nu, K, pass1, t, h_pass1, bt_row)) return false;

    if (pass1 && t >= h_pass1 + 6 && F->anc_min == F->anc_max) {
      if (tid == 0) F->o_state = (int)F->anc_min;
      __syncthreads();
      return true;
    }

    if (tid == 0) {
      F->Kcur = min(nu, K);
      F->Mmin = __uint_as_float(F->umin_sel);
      F->rho = rho;
      if (!all_fit && F->T != QINF) F->cal = cal;
    }
    __syncthreads();
  }
  return true;
}

template <int KM, int NT, int CAP>
__device__ __forceinline__ void close_and_reconstruct(
    const BeamArgs& a, const KernelIO& io, int b, int st, uint32_t* __restrict__ bt_tile) {
  using L = Lay<KM, NT, CAP>;
  constexpr int NW = L::NW;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int n = io.n, K = io.K;
  const int nf = 1 << a.f_bits;

  uint32_t* const us = reinterpret_cast<uint32_t*>(L::buf());
  uint8_t* const syms = reinterpret_cast<uint8_t*>(L::buf()) + 256;
  float* const terr = reinterpret_cast<float*>(L::buf()) + 256;
  float* const e3_sym = terr + 1024;

  const int t0 = n - 4;
  const int Kcur = F->Kcur;
  const uint32_t g_end = (uint32_t)st & 0xFFFFFFu;
  const uint32_t sf0 = (g_end >> 16) & 0xFFu, sf1 = (g_end >> 8) & 0xFFu, sf2 = g_end & 0xFFu;

  for (int idx = tid; idx < 1024; idx += NT) {
    const int r = idx >> 8;
    const int v = (idx >> 6) & 3;
    const int cv = idx & 63;
    float best_e = QINF;
    if (cv <= CMAX) {
      const float xv = L::xs()[4 * (t0 + r) + v];
      const int base_q = a.sc * cv;
      for (int f = 0; f < nf; f++) {
        const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
        if (e < best_e) best_e = e;
      }
    }
    terr[idx] = best_e;
    best_e = warp_min(best_e);
    if (lane == 0) F->hist[idx >> 5] = __float_as_int(best_e);
  }
  if (tid == 0) {
    F->ub = 0x7F800000u;
    F->next = 0;
  }
  __syncthreads();

  if (tid < 16) F->wmin[tid] = fminf(__int_as_float(F->hist[2 * tid]), __int_as_float(F->hist[2 * tid + 1]));
  if (tid < 256) {
    const uint32_t s3 = ((uint32_t)tid << 24) | (sf0 << 16) | (sf1 << 8) | sf2;
    const float e3v = step_err_exact(coarse_word(s3 * a.K0[3], s3 * a.K1[3]), terr + 768);
    e3_sym[tid] = e3v;
    const float wm = warp_min(e3v);
    if (lane == 0) F->hist[64 + wid] = __float_as_int(wm);
  }
  __syncthreads();

  float em_r3_tight = __int_as_float(F->hist[64]);
  #pragma unroll
  for (int w = 1; w < 8; w++) em_r3_tight = fminf(em_r3_tight, __int_as_float(F->hist[64 + w]));
  const float em_r0 = ((F->wmin[0] + F->wmin[1]) + F->wmin[2]) + F->wmin[3];
  const float em_r1 = ((F->wmin[4] + F->wmin[5]) + F->wmin[6]) + F->wmin[7];
  const float em_r2 = ((F->wmin[8] + F->wmin[9]) + F->wmin[10]) + F->wmin[11];

  const float m_tier = F->Mmin + 0.25f * F->D;
  uint32_t best_tot = 0x7F800000u;
  unsigned long long best_key = ~0ull;

  for (int tier = 0; tier < 2; tier++) {
    for (int j = wid; j < Kcur; j += NW) {
      const float mj = L::bM()[j];
      if ((tier == 0) ? (mj > m_tier) : (mj <= m_tier)) continue;
      float lb4 = mj + em_r0; lb4 += em_r1; lb4 += em_r2; lb4 += em_r3_tight;
      uint32_t ub_u = 0u;
      if (lane == 0) ub_u = *reinterpret_cast<volatile unsigned*>(&F->ub);
      ub_u = __shfl_sync(FULL, ub_u, 0);
      if (lb4 > __uint_as_float(ub_u)) continue;
      const uint32_t gj = L::bG()[j];
      uint32_t wtot = 0x7F800000u;
      for (int s0i = 0; s0i < 256; s0i += 32) {
        const uint32_t sym_v = (uint32_t)(s0i + lane);
        const uint32_t s0 = (gj << 8) | sym_v;
        const uint32_t s1 = (s0 << 8) | sf0;
        const uint32_t s2 = (s1 << 8) | sf1;
        float tot = mj + step_err_exact(coarse_word(s0 * a.K0[0], s0 * a.K1[0]), terr);
        tot += step_err_exact(coarse_word(s1 * a.K0[1], s1 * a.K1[1]), terr + 256);
        tot += step_err_exact(coarse_word(s2 * a.K0[2], s2 * a.K1[2]), terr + 512);
        tot += e3_sym[sym_v];
        const uint32_t ut = __float_as_uint(tot);
        const unsigned long long key = ((unsigned long long)__float_as_uint(mj) << 32) |
                                       (unsigned long long)((gj << 8) | sym_v);
        if (ut < best_tot || (ut == best_tot && key < best_key)) {
          best_tot = ut;
          best_key = key;
        }
        wtot = min(wtot, ut);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) wtot = min(wtot, __shfl_xor_sync(FULL, wtot, off));
      if (lane == 0) atomicMin(&F->ub, wtot);
    }
    if (tier == 0) __syncthreads();
  }
  __syncthreads();

  const uint32_t gtot = F->ub;
  unsigned long long win = (best_tot == gtot) ? best_key : ~0ull;
  __syncwarp(FULL);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) win = min(win, __shfl_xor_sync(FULL, win, off));
  if (lane == 0) F->wbest[wid] = win;
  if (tid == 0) F->besti = -1;
  __syncthreads();
  if (wid == 0) {
    win = (lane < NW) ? F->wbest[lane] : ~0ull;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) win = min(win, __shfl_xor_sync(FULL, win, off));
    if (lane == 0) F->cut = win;
  }
  __syncthreads();
  const unsigned long long wkey = F->cut;
  const uint32_t wg = ((uint32_t)wkey) >> 8;
  const int kcur_u = (Kcur + NT - 1) & ~(NT - 1);
  for (int k = tid; k < kcur_u; k += NT) {
    if (k < Kcur && L::bG()[k] == wg) F->besti = k;
  }
  __syncthreads();
  if (tid == 0) {
    int j = F->besti;
    if (gtot >= 0x7F800000u || wkey == ~0ull || j < 0) {
      F->flag = 1;
    } else {
      syms[t0 + 0] = (uint8_t)(wkey & 0xFFull);
      syms[t0 + 1] = (uint8_t)sf0;
      syms[t0 + 2] = (uint8_t)sf1;
      syms[t0 + 3] = (uint8_t)sf2;
      for (int t = t0 - 1; t >= 0; t--) {
        const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
        syms[t] = (uint8_t)(entry & 0xFFu);
        j = (int)(entry >> 8);
      }
      uint32_t g = g_end;
      for (int t = 0; t < n; t++) {
        g = ((g << 8) | (uint32_t)syms[t]) & 0xFFFFFFu;
        us[t] = g;
      }
      F->flag = 0;
    }
  }
  __syncthreads();
  if (F->flag) {
    if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
    return;
  }

  const uint32_t g0 = g_end;
  const int n_u = (n + NT - 1) & ~(NT - 1);
  for (int t = tid; t < n_u; t += NT) {
    if (t < n) {
      const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
      const uint32_t x_t = (prev_g << 8) | (us[t] & 0xFFu);
      const int ph = t & 3;
      const uint32_t K0f = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
      const uint32_t K1f = (ph == 0) ? a.K1[0] : (ph == 1) ? a.K1[1] : (ph == 2) ? a.K1[2] : a.K1[3];
      const uint32_t cw = coarse_word(x_t * K0f, x_t * K1f);
      uint32_t f_pack = 0u;
      float dq[4];
      for (int v = 0; v < 4; v++) {
        const int cv = (int)((cw >> (8 * v)) & 0xFFu);
        const float xv = L::xs()[4 * t + v];
        const int base_q = a.sc * cv;
        float best_e = QINF;
        int best_f = 0;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) { best_e = e; best_f = f; }
        }
        f_pack |= ((uint32_t)best_f << (4 * v));
        if (io.out_dec) {
          dq[v] = __fmul_rn(__fsub_rn((float)(base_q + a.delta * best_f), a.centre), a.unit);
        }
      }
      const size_t out_off = (size_t)b * (size_t)n + (size_t)t;
      io.states_out[out_off] = (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
      if (io.out_dec) {
        float* const dp = io.out_dec + out_off * 4u;
        if ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u) {
          *reinterpret_cast<float4*>(dp) = make_float4(dq[0], dq[1], dq[2], dq[3]);
        } else {
          dp[0] = dq[0]; dp[1] = dq[1]; dp[2] = dq[2]; dp[3] = dq[3];
        }
      }
    }
  }
  if (tid == 0) record_tile_status(io, b, 0);
}

template <int KM, int NT, int CAP, int UNR>
__device__ __forceinline__ void encode_one_tile(
    const BeamArgs& a, const KernelIO& io, int b, uint32_t* __restrict__ bt_tile) {
  using L = Lay<KM, NT, CAP>;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;
  const int n = io.n, K = io.K;

  int nonfin = 0, huge = 0;
  const int n4_u = (n * 4 + NT - 1) & ~(NT - 1);
  for (int i = tid; i < n4_u; i += NT) {
    if (i < n * 4) {
      const float xv = io.X[(size_t)b * (size_t)(n * 4) + (size_t)i];
      L::xs()[i] = xv;
      if (!isfinite(xv)) nonfin = 1;
      else if (fabsf(xv) > X_LIMIT) huge = 1;
    }
  }
  if (tid == 0) {
    F->o_state = 0;
    F->flag = 0;
  }
  __syncthreads();
  __syncwarp(FULL);
  const int mask_bad = (__reduce_or_sync(FULL, nonfin) ? 1 : 0) | (__reduce_or_sync(FULL, huge) ? 2 : 0);
  if (lane == 0 && mask_bad) atomicOr(&F->flag, mask_bad);
  __syncthreads();
  if (F->flag) {
    if (tid == 0) {
      if (F->flag & 1) {
        record_tile_status(io, b, -999999);
      } else {
        io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
      }
    }
    return;
  }

  const int h = n / 2;

  // Two explicit calls so nvcc constant-folds pass1 (zero anc overhead in Pass 2, zero bt_row in Pass 1).
  if (!beam_steps<KM, NT, CAP, UNR>(a, n, n, n - h, true, h, 0, K, nullptr)) {
    __syncthreads();
    if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
    return;
  }
  if (!beam_steps<KM, NT, CAP, UNR>(a, n, n - 4, 0, false, h, F->o_state, K, bt_tile)) {
    __syncthreads();
    if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
    return;
  }

  close_and_reconstruct<KM, NT, CAP>(a, io, b, F->o_state, bt_tile);
}

template <int KM, int NT, int CAP, int MIN_BLKS, int UNR>
__global__ void __launch_bounds__(NT, MIN_BLKS) pmsplit_sm12x_kern(
    const __grid_constant__ BeamArgs a,
    const __grid_constant__ KernelIO io) {
  using L = Lay<KM, NT, CAP>;
  const size_t bt_stride = (size_t)(io.n - 4) * (size_t)io.K;
  uint32_t* const bt_tile = io.bt_pool + (size_t)blockIdx.x * bt_stride;

  while (true) {
    int b;
    if (!io.persistent) {
      b = (int)blockIdx.x;
    } else {
      if (threadIdx.x == 0) L::F()->tile_b = atomicAdd(io.tile_ctr, 1);
      __syncthreads();
      b = L::F()->tile_b;
    }
    if (b >= io.B) break;
    encode_one_tile<KM, NT, CAP, UNR>(a, io, b, bt_tile);
    if (!io.persistent) break;
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------------------- exact on-stream retry kernel

struct alignas(16) RetrySmem {
  float tab_err[256];
  float xs[NMAX * 4];
  int hist[256];
  int b_cnt[256];
  unsigned long long wbest[8];
  float wmin[16];
  uint32_t bG[2048];
  float bM[2048];
  uint32_t anc[2048];
  uint32_t nbG[2048];
  float nbM[2048];
  uint32_t nanc[2048];
  uint16_t slot_bk[2048];
  uint16_t slot_st[2050];
  uint16_t mem[2048];
  uint16_t mem_tmp[2048];
  unsigned long long cut;
  unsigned ub, anc_min, anc_max;
  int Kcur, nslots, Knext, n_lt, eb, ecur, besti, o_state, flag, fail, tile_idx;
};

__device__ __noinline__ void retry_eval_slot(
    const RetrySmem* __restrict__ S, int m0, int m1, uint32_t sym, uint32_t K0p, uint32_t K1p,
    float& best_c, uint32_t& best_j) {
  best_c = QINF;
  best_j = 0u;
  uint32_t best_mb = 0xFFFFFFFFu, best_g = 0xFFFFFFFFu;
  for (int m = m0; m < m1; m++) {
    const uint32_t jm = (uint32_t)S->mem[m];
    const uint32_t gm = S->bG[jm];
    const float mm = S->bM[jm];
    const uint32_t xm = (gm << 8) | sym;
    const float c = mm + step_err_exact(coarse_word(xm * K0p, xm * K1p), S->tab_err);
    const uint32_t mb = __float_as_uint(mm);
    if (c < best_c || (c == best_c && (mb < best_mb || (mb == best_mb && gm < best_g)))) {
      best_c = c;
      best_j = jm;
      best_mb = mb;
      best_g = gm;
    }
  }
}

__device__ __noinline__ int retry_beam_steps(
    RetrySmem* const S, const BeamArgs& a, int n, int n_loop, int shift, bool pass1, int h_pass1,
    int st, int K, uint32_t* __restrict__ bt_tile) {
  constexpr int NT = 256;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int nf = 1 << a.f_bits;

  if (tid == 0) {
    S->bG[0] = (uint32_t)st & 0xFFFFFFu;
    S->bM[0] = 0.0f;
    S->Kcur = 1;
  }
  __syncthreads();

  for (int t = 0; t < n_loop; t++) {
    const int ph = t & 3;
    const uint32_t K0p = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
    const uint32_t K1p = (ph == 0) ? a.K1[0] : (ph == 1) ? a.K1[1] : (ph == 2) ? a.K1[2] : a.K1[3];
    const int Kcur = S->Kcur;
    int tx = t + shift;
    if (tx >= n) tx -= n;
    const float* const xt = S->xs + 4 * tx;

    {
      const int v = tid >> 6;
      const int cv = tid & 63;
      float best_e = QINF;
      if (cv <= CMAX) {
        const float xv = xt[v];
        const int base_q = a.sc * cv;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) best_e = e;
        }
      }
      S->tab_err[tid] = best_e;
    }
    __syncthreads();

    if (tid == 0) {
      for (int c = 0; c < 256; c++) S->b_cnt[c] = 0;
      for (int j = 0; j < Kcur; j++) S->b_cnt[S->bG[j] & 0xFFu]++;
      int acc = 0;
      for (int c = 0; c < 256; c++) { int v = S->b_cnt[c]; S->b_cnt[c] = acc; acc += v; }
      for (int j = 0; j < Kcur; j++) S->mem_tmp[S->b_cnt[S->bG[j] & 0xFFu]++] = (uint16_t)j;

      for (int c = 0; c < 256; c++) S->b_cnt[c] = 0;
      for (int i = 0; i < Kcur; i++) S->b_cnt[(S->bG[S->mem_tmp[i]] >> 8) & 0xFFu]++;
      acc = 0;
      for (int c = 0; c < 256; c++) { int v = S->b_cnt[c]; S->b_cnt[c] = acc; acc += v; }
      for (int i = 0; i < Kcur; i++) {
        const uint16_t j = S->mem_tmp[i];
        S->mem[S->b_cnt[(S->bG[j] >> 8) & 0xFFu]++] = j;
      }

      int ns = 0;
      for (int i = 0; i < Kcur; ) {
        const uint32_t bk = S->bG[S->mem[i]] & 0xFFFFu;
        S->slot_bk[ns] = (uint16_t)bk;
        S->slot_st[ns] = (uint16_t)i;
        i++;
        while (i < Kcur && (S->bG[S->mem[i]] & 0xFFFFu) == bk) i++;
        ns++;
      }
      S->slot_st[ns] = (uint16_t)Kcur;
      S->nslots = ns;
      S->fail = 0;
    }
    __syncthreads();

    const int nslots = S->nslots;
    const int total_cand = nslots * 256;
    const int total_u = (total_cand + NT - 1) & ~(NT - 1);
    uint32_t u_lo = 0u, u_hi = 0x7F800000u;
    int n_lt = 0, Knext = K;

    for (int pass = 0; pass < 4; pass++) {
      const int sh = hist_shift(u_hi - u_lo);
      S->hist[tid] = 0;
      __syncthreads();
      for (int idx = tid; idx < total_u; idx += NT) {
        if (idx < total_cand) {
          const int s = idx >> 8;
          const uint32_t sym = (uint32_t)(idx & 255);
          float best_c;
          uint32_t best_j;
          retry_eval_slot(S, (int)S->slot_st[s], (int)S->slot_st[s + 1], sym, K0p, K1p, best_c, best_j);
          if (best_c < QINF) {
            const uint32_t uc = __float_as_uint(best_c);
            if (uc >= u_lo && uc < u_hi) {
              atomicAdd(&S->hist[(int)((uc - u_lo) >> sh)], 1);
            }
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        if (pass == 0) {
          int tot_fin = 0;
          for (int b0 = 0; b0 < 256; b0++) tot_fin += S->hist[b0];
          if (tot_fin == 0) S->fail = 1;
          else S->Knext = min(K, tot_fin);
        }
        if (!S->fail) {
          int acc = n_lt;
          int eb = 255, prev = n_lt;
          for (int b0 = 0; b0 < 256; b0++) {
            const int hv = S->hist[b0];
            if (acc + hv >= S->Knext) { eb = b0; prev = acc; break; }
            acc += hv;
          }
          S->eb = eb;
          S->n_lt = prev;
        }
      }
      __syncthreads();
      if (S->fail) return -(t + 1);
      Knext = S->Knext;
      n_lt = S->n_lt;
      const uint32_t new_lo = u_lo + ((uint32_t)S->eb << sh);
      uint32_t new_hi = u_lo + ((uint32_t)(S->eb + 1) << sh);
      if (new_hi <= new_lo || new_hi > u_hi) new_hi = u_hi;
      u_lo = new_lo;
      u_hi = new_hi;
      if (u_lo + 1u >= u_hi) break;
    }

    const bool need_anc = pass1 && (t >= h_pass1 - 1);
    uint32_t* const bt_row = pass1 ? nullptr : (bt_tile + (size_t)t * (size_t)K);
    if (tid == 0) {
      S->ecur = 0;
      S->anc_min = 0xFFFFFFFFu;
      S->anc_max = 0u;
    }
    __syncthreads();

    uint32_t l_anc_min = 0xFFFFFFFFu, l_anc_max = 0u;
    for (int idx = tid; idx < total_u; idx += NT) {
      bool hit = false;
      uint32_t uv = 0u, best_j = 0u, sym = 0u;
      float best_c = QINF;
      if (idx < total_cand) {
        const int s = idx >> 8;
        sym = (uint32_t)(idx & 255);
        retry_eval_slot(S, (int)S->slot_st[s], (int)S->slot_st[s + 1], sym, K0p, K1p, best_c, best_j);
        hit = (best_c < QINF) && (__float_as_uint(best_c) < u_lo);
        if (hit) uv = ((uint32_t)S->slot_bk[s] << 8) | sym;
      }
      const unsigned bm = __ballot_sync(FULL, hit);
      if (bm) {
        int bw = 0;
        if (lane == 0) bw = atomicAdd(&S->ecur, __popc(bm));
        bw = __shfl_sync(FULL, bw, 0);
        if (hit) {
          const int k = bw + __popc(bm & lanemask_lt());
          if (k < Knext) {
            S->nbG[k] = uv;
            S->nbM[k] = best_c;
            if (need_anc) {
              const uint32_t av = (t == h_pass1 - 1) ? uv : S->anc[best_j];
              S->nanc[k] = av;
              l_anc_min = min(l_anc_min, av);
              l_anc_max = max(l_anc_max, av);
            }
            if (bt_row) bt_row[k] = (best_j << 8) | sym;
          }
        }
      }
    }
    __syncthreads();

    if (wid == 0 && S->ecur < Knext) {
      int out_idx = S->ecur;
      for (int s = 0; s < nslots && out_idx < Knext; s++) {
        const uint32_t bk = (uint32_t)S->slot_bk[s];
        const int m0 = (int)S->slot_st[s], m1 = (int)S->slot_st[s + 1];
        for (int sym0 = 0; sym0 < 256 && out_idx < Knext; sym0 += 32) {
          const uint32_t sym = (uint32_t)(sym0 + lane);
          float best_c;
          uint32_t best_j;
          retry_eval_slot(S, m0, m1, sym, K0p, K1p, best_c, best_j);
          const bool hit = (best_c < QINF) && (__float_as_uint(best_c) == u_lo);
          const unsigned bm = __ballot_sync(FULL, hit);
          if (bm) {
            const int rank = __popc(bm & lanemask_lt());
            if (hit && out_idx + rank < Knext) {
              const int k = out_idx + rank;
              const uint32_t uv = (bk << 8) | sym;
              S->nbG[k] = uv;
              S->nbM[k] = best_c;
              if (need_anc) {
                const uint32_t av = (t == h_pass1 - 1) ? uv : S->anc[best_j];
                S->nanc[k] = av;
                l_anc_min = min(l_anc_min, av);
                l_anc_max = max(l_anc_max, av);
              }
              if (bt_row) bt_row[k] = (best_j << 8) | sym;
            }
            out_idx += __popc(bm);
          }
        }
      }
    }
    __syncwarp(FULL);
    if (need_anc) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        l_anc_min = min(l_anc_min, __shfl_xor_sync(FULL, l_anc_min, off));
        l_anc_max = max(l_anc_max, __shfl_xor_sync(FULL, l_anc_max, off));
      }
      if (lane == 0) {
        atomicMin(&S->anc_min, l_anc_min);
        atomicMax(&S->anc_max, l_anc_max);
      }
    }
    __syncthreads();

    const int knext_u = (Knext + NT - 1) & ~(NT - 1);
    for (int k = tid; k < knext_u; k += NT) {
      if (k < Knext) {
        S->bG[k] = S->nbG[k];
        S->bM[k] = S->nbM[k];
        if (need_anc) S->anc[k] = S->nanc[k];
      }
    }
    if (tid == 0) S->Kcur = Knext;
    __syncthreads();

    if (pass1 && t >= h_pass1 - 1 && S->anc_min == S->anc_max) {
      if (tid == 0) S->o_state = (int)S->anc_min;
      __syncthreads();
      return 0;
    }
  }

  if (pass1) {
    const int Kcur = S->Kcur;
    const int kcur_u = (Kcur + NT - 1) & ~(NT - 1);
    unsigned long long best = ~0ull;
    uint32_t best_j = 0u;
    for (int k = tid; k < kcur_u; k += NT) {
      if (k < Kcur) {
        const unsigned long long key = ((unsigned long long)__float_as_uint(S->bM[k]) << 32) |
                                       (unsigned long long)S->bG[k];
        if (key < best) { best = key; best_j = (uint32_t)k; }
      }
    }
    __syncwarp(FULL);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const unsigned long long ob = __shfl_xor_sync(FULL, best, off);
      const uint32_t oj = __shfl_xor_sync(FULL, best_j, off);
      if (ob < best) { best = ob; best_j = oj; }
    }
    if (lane == 0) { S->wbest[wid] = best; S->hist[wid] = (int)best_j; }
    __syncthreads();
    if (wid == 0) {
      best = (lane < 8) ? S->wbest[lane] : ~0ull;
      best_j = (lane < 8) ? (uint32_t)S->hist[lane] : 0u;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long ob = __shfl_xor_sync(FULL, best, off);
        const uint32_t oj = __shfl_xor_sync(FULL, best_j, off);
        if (ob < best) { best = ob; best_j = oj; }
      }
      if (lane == 0) {
        if (best >= 0x7F80000000000000ull) S->fail = 1;
        else { S->o_state = (int)S->anc[best_j]; S->fail = 0; }
      }
    }
    __syncthreads();
    if (S->fail) return -n;
  }
  return 0;
}

__global__ void __launch_bounds__(256, 1) pmsplit_sm12x_retry_kern(
    const __grid_constant__ BeamArgs a,
    const __grid_constant__ KernelIO io) {
  if (!io.all_retry && io.hdr[0] == 0) return;

  constexpr int NT = 256;
  constexpr int NW = 8;
  RetrySmem* const S = reinterpret_cast<RetrySmem*>(g_smem);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int n = io.n, K = io.K, h = n / 2, nf = 1 << a.f_bits;
  const int total_r = io.all_retry ? io.B : io.hdr[0];
  uint32_t* const bt_tile = io.bt_pool + (size_t)blockIdx.x * (size_t)(n - 4) * (size_t)K;

  while (true) {
    if (tid == 0) S->tile_idx = atomicAdd(io.retry_ctr, 1);
    __syncthreads();
    const int ridx = S->tile_idx;
    if (ridx >= total_r) break;
    const int b = io.all_retry ? ridx : io.retry_idx[ridx];

    int nonfin = 0;
    const int n4_u = (n * 4 + NT - 1) & ~(NT - 1);
    for (int i = tid; i < n4_u; i += NT) {
      if (i < n * 4) {
        const float xv = io.X[(size_t)b * (size_t)(n * 4) + (size_t)i];
        S->xs[i] = xv;
        if (!isfinite(xv)) nonfin = 1;
      }
    }
    if (tid == 0) S->flag = 0;
    __syncthreads();
    __syncwarp(FULL);
    nonfin = __reduce_or_sync(FULL, nonfin);
    if (lane == 0 && nonfin) atomicOr(&S->flag, 1);
    __syncthreads();
    if (S->flag) {
      if (tid == 0) record_tile_status(io, b, -999999);
      __syncthreads();
      continue;
    }

    int err1 = retry_beam_steps(S, a, n, n, n - h, true, h, 0, K, nullptr);
    if (err1 != 0) {
      if (tid == 0) record_tile_status(io, b, err1);
      __syncthreads();
      continue;
    }

    const int st = S->o_state;
    int err2 = retry_beam_steps(S, a, n, n - 4, 0, false, h, st, K, bt_tile);
    if (err2 != 0) {
      if (tid == 0) record_tile_status(io, b, err2);
      __syncthreads();
      continue;
    }

    uint32_t* const us = S->nbG;
    uint8_t* const syms = reinterpret_cast<uint8_t*>(S->nbG) + 256;
    float* const terr = reinterpret_cast<float*>(S->nbG) + 256;
    float* const e3_sym = terr + 1024;
    const int t0 = n - 4;
    const int Kcur = S->Kcur;
    const uint32_t g_end = (uint32_t)st & 0xFFFFFFu;
    const uint32_t sf0 = (g_end >> 16) & 0xFFu, sf1 = (g_end >> 8) & 0xFFu, sf2 = g_end & 0xFFu;

    for (int idx = tid; idx < 1024; idx += NT) {
      const int r = idx >> 8, v = (idx >> 6) & 3, cv = idx & 63;
      float best_e = QINF;
      if (cv <= CMAX) {
        const float xv = S->xs[4 * (t0 + r) + v];
        const int base_q = a.sc * cv;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) best_e = e;
        }
      }
      terr[idx] = best_e;
    }
    if (tid == 0) S->ub = 0x7F800000u;
    __syncthreads();

    {
      const uint32_t s3 = ((uint32_t)tid << 24) | (sf0 << 16) | (sf1 << 8) | sf2;
      e3_sym[tid] = step_err_exact(coarse_word(s3 * a.K0[3], s3 * a.K1[3]), terr + 768);
    }
    __syncthreads();

    uint32_t best_tot = 0x7F800000u;
    unsigned long long best_key = ~0ull;
    for (int j = wid; j < Kcur; j += NW) {
      const float mj = S->bM[j];
      const uint32_t gj = S->bG[j];
      uint32_t wtot = 0x7F800000u;
      for (int s0i = 0; s0i < 256; s0i += 32) {
        const uint32_t sym_v = (uint32_t)(s0i + lane);
        const uint32_t s0 = (gj << 8) | sym_v;
        const uint32_t s1 = (s0 << 8) | sf0;
        const uint32_t s2 = (s1 << 8) | sf1;
        float tot = mj + step_err_exact(coarse_word(s0 * a.K0[0], s0 * a.K1[0]), terr);
        tot += step_err_exact(coarse_word(s1 * a.K0[1], s1 * a.K1[1]), terr + 256);
        tot += step_err_exact(coarse_word(s2 * a.K0[2], s2 * a.K1[2]), terr + 512);
        tot += e3_sym[sym_v];
        const uint32_t ut = __float_as_uint(tot);
        const unsigned long long key = ((unsigned long long)__float_as_uint(mj) << 32) |
                                       (unsigned long long)((gj << 8) | sym_v);
        if (ut < best_tot || (ut == best_tot && key < best_key)) {
          best_tot = ut;
          best_key = key;
        }
        wtot = min(wtot, ut);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) wtot = min(wtot, __shfl_xor_sync(FULL, wtot, off));
      if (lane == 0) atomicMin(&S->ub, wtot);
    }
    __syncthreads();

    const uint32_t gtot = S->ub;
    unsigned long long win = (best_tot == gtot) ? best_key : ~0ull;
    __syncwarp(FULL);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) win = min(win, __shfl_xor_sync(FULL, win, off));
    if (lane == 0) S->wbest[wid] = win;
    if (tid == 0) S->besti = -1;
    __syncthreads();
    if (wid == 0) {
      win = (lane < NW) ? S->wbest[lane] : ~0ull;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) win = min(win, __shfl_xor_sync(FULL, win, off));
      if (lane == 0) S->cut = win;
    }
    __syncthreads();
    const unsigned long long wkey = S->cut;
    const uint32_t wg = ((uint32_t)wkey) >> 8;
    const int kcur_u = (Kcur + NT - 1) & ~(NT - 1);
    for (int k = tid; k < kcur_u; k += NT) {
      if (k < Kcur && S->bG[k] == wg) S->besti = k;
    }
    __syncthreads();
    if (tid == 0) {
      int j = S->besti;
      if (gtot >= 0x7F800000u || wkey == ~0ull || j < 0) {
        S->flag = 1;
      } else {
        syms[t0 + 0] = (uint8_t)(wkey & 0xFFull);
        syms[t0 + 1] = (uint8_t)sf0;
        syms[t0 + 2] = (uint8_t)sf1;
        syms[t0 + 3] = (uint8_t)sf2;
        for (int t = t0 - 1; t >= 0; t--) {
          const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
          syms[t] = (uint8_t)(entry & 0xFFu);
          j = (int)(entry >> 8);
        }
        uint32_t g = g_end;
        for (int t = 0; t < n; t++) {
          g = ((g << 8) | (uint32_t)syms[t]) & 0xFFFFFFu;
          us[t] = g;
        }
        S->flag = 0;
      }
    }
    __syncthreads();
    if (S->flag) {
      if (tid == 0) record_tile_status(io, b, -n);
      __syncthreads();
      continue;
    }

    const int n_u = (n + NT - 1) & ~(NT - 1);
    for (int t = tid; t < n_u; t += NT) {
      if (t < n) {
        const uint32_t prev_g = (t == 0) ? g_end : us[t - 1];
        const uint32_t x_t = (prev_g << 8) | (us[t] & 0xFFu);
        const int ph = t & 3;
        const uint32_t K0f = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
        const uint32_t K1f = (ph == 0) ? a.K1[0] : (ph == 1) ? a.K1[1] : (ph == 2) ? a.K1[2] : a.K1[3];
        const uint32_t cw = coarse_word(x_t * K0f, x_t * K1f);
        uint32_t f_pack = 0u;
        float dq[4];
        for (int v = 0; v < 4; v++) {
          const int cv = (int)((cw >> (8 * v)) & 0xFFu);
          const float xv = S->xs[4 * t + v];
          const int base_q = a.sc * cv;
          float best_e = QINF;
          int best_f = 0;
          for (int f = 0; f < nf; f++) {
            const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
            if (e < best_e) { best_e = e; best_f = f; }
          }
          f_pack |= ((uint32_t)best_f << (4 * v));
          if (io.out_dec) {
            dq[v] = __fmul_rn(__fsub_rn((float)(base_q + a.delta * best_f), a.centre), a.unit);
          }
        }
        const size_t out_off = (size_t)b * (size_t)n + (size_t)t;
        io.states_out[out_off] = (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
        if (io.out_dec) {
          float* const dp = io.out_dec + out_off * 4u;
          if ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u) {
            *reinterpret_cast<float4*>(dp) = make_float4(dq[0], dq[1], dq[2], dq[3]);
          } else {
            dp[0] = dq[0]; dp[1] = dq[1]; dp[2] = dq[2]; dp[3] = dq[3];
          }
        }
      }
    }
    if (tid == 0) record_tile_status(io, b, 0);
    __syncthreads();
  }
}

// Standalone 0-spill LDLQ row-major 16x16 prologue/epilogue micro-kernels:
// keeping __fdiv_rn and strided 64-bit pointer arithmetic outside the 40/64-reg beam kernel
// preserves v1.0.2 inner-loop register allocation (zero added spills) at ~5-15 us total cost.
__global__ void ldlq_scale_in_kern(
    const float* __restrict__ X_raw, const float* __restrict__ s_row,
    float* __restrict__ X_scaled, int64_t total_elems, int64_t x_row_stride) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  const int64_t grow = idx >> 4;
  const int c_loc = (int)(idx & 15);
  X_scaled[idx] = __fdiv_rn(X_raw[grow * x_row_stride + c_loc], s_row[grow]);
}

__global__ void ldlq_unscale_diff_kern(
    const float* __restrict__ dec_scaled, const float* __restrict__ X_raw,
    const float* __restrict__ s_row, float* __restrict__ out_dec,
    float* __restrict__ diff_out, int64_t total_elems,
    int64_t x_row_stride, int64_t dec_row_stride) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  const int64_t grow = idx >> 4;
  const int c_loc = (int)(idx & 15);
  const float s = __fmul_rn(dec_scaled[idx], s_row[grow]);
  if (out_dec) out_dec[grow * dec_row_stride + c_loc] = s;
  if (diff_out) diff_out[idx] = __fsub_rn(X_raw[grow * x_row_stride + c_loc], s);
}

// ----------------------------------------------------------------------------------------- host plumbing

struct DevInfo {
  int max_smem = 0;
  int smem_per_sm = 0;
  int sm_count = 0;
  bool valid = false;
};

struct BeamWorkspace {
  int dev = -1;
  std::mutex mu;
  torch::Tensor bt;
  int64_t bt_cap = 0;
  torch::Tensor meta;
  torch::Tensor retry;
  int64_t retry_cap = 0;
  torch::Tensor x_buf;
  int64_t x_cap = 0;
  torch::Tensor dec_buf;
  int64_t dec_cap = 0;

  explicit BeamWorkspace(int device_idx) : dev(device_idx) {}

  ~BeamWorkspace() {
    try {
      if (dev >= 0) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
        bt.reset();
        meta.reset();
        retry.reset();
        x_buf.reset();
        dec_buf.reset();
      }
    } catch (...) {
    }
  }

  BeamWorkspace(const BeamWorkspace&) = delete;
  BeamWorkspace& operator=(const BeamWorkspace&) = delete;

  void ensure(int64_t bt_elems, int64_t retry_need, const torch::Device& tdev) {
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(tdev);
    if (!meta.defined()) {
      meta = torch::zeros({4}, opts_i32);
    }
    if (bt_cap < bt_elems) {
      bt = torch::empty({bt_elems}, opts_i32);
      bt_cap = bt_elems;
    }
    if (retry_cap < retry_need) {
      retry = torch::empty({retry_need}, opts_i32);
      retry_cap = retry_need;
    }
  }

  void ensure_ldlq(int64_t n_elems, bool need_dec, const torch::Device& tdev) {
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(tdev);
    if (x_cap < n_elems) {
      x_buf = torch::empty({n_elems}, opts_f32);
      x_cap = n_elems;
    }
    if (need_dec && dec_cap < n_elems) {
      dec_buf = torch::empty({n_elems}, opts_f32);
      dec_cap = n_elems;
    }
  }
};

static std::mutex g_mu;
static std::map<int, DevInfo> g_dev_info;
static std::map<std::pair<int, const void*>, int> g_attr_cache;
static std::map<std::pair<int, uintptr_t>, std::shared_ptr<BeamWorkspace>> g_ws;

static DevInfo get_dev_info(int dev) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_dev_info.find(dev);
  if (it != g_dev_info.end() && it->second.valid) return it->second;
  DevInfo di;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.sm_count, cudaDevAttrMultiProcessorCount, dev));
  if (di.smem_per_sm < di.max_smem) di.smem_per_sm = di.max_smem;
  di.valid = true;
  g_dev_info[dev] = di;
  return di;
}

static int configure_kernel(int dev, const void* kern_ptr, int smem_bytes, int nt) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto key = std::make_pair(dev, kern_ptr);
  auto it = g_attr_cache.find(key);
  if (it != g_attr_cache.end()) return it->second;
  cudaError_t e = cudaFuncSetAttribute(kern_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  if (e == cudaSuccess) {
    e = cudaFuncSetAttribute(kern_ptr, cudaFuncAttributePreferredSharedMemoryCarveout,
                             (int)cudaSharedmemCarveoutMaxShared);
  }
  if (e != cudaSuccess) (void)cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "pmsplit_sm12x: shared memory setup failed (", cudaGetErrorString(e), ")");
  int active_blks = 1;
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blks, kern_ptr, nt, smem_bytes);
  if (e != cudaSuccess || active_blks < 1) {
    (void)cudaGetLastError();
    active_blks = 1;
  }
  g_attr_cache[key] = active_blks;
  return active_blks;
}

static std::shared_ptr<BeamWorkspace> get_workspace(int dev, cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
  auto& sp = g_ws[key];
  if (!sp) {
    sp = std::make_shared<BeamWorkspace>(dev);
  }
  return sp;
}

static BeamArgs make_args(int64_t f_bits, int64_t sc, int64_t delta, const at::Tensor& fv,
                          double centre, double unit, float tmul) {
  static constexpr uint32_t STD_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  static constexpr uint32_t STD_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  torch::Tensor fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                             ? fv
                             : fv.to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* fvp = fv_cpu.data_ptr<int64_t>();
  BeamArgs a{};
  int std_ok = 1;
  for (int i = 0; i < 4; i++) {
    a.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFll);
    a.K1[i] = (uint32_t)(fvp[4 + i] & 0xFFFFFFFFll);
    if (a.K0[i] != STD_K0[i] || a.K1[i] != STD_K1[i]) std_ok = 0;
  }
  a.f_bits = (int)f_bits;
  a.sc = (int)sc;
  a.delta = (int)delta;
  a.centre = (float)centre;
  a.unit = (float)unit;
  a.tmul = tmul;
  a.is_std_fv = std_ok;
  return a;
}

template <int KM, int NT, int CAP, int MIN_BLKS, int UNR>
static void dispatch_one(
    int dev, cudaStream_t stream, const DevInfo& di, const torch::Device& tdev, BeamWorkspace& ws,
    const float* Xp, int B, int n, int K, const BeamArgs& a,
    int64_t* states_p, float* out_dec_p, int* status_p, int* status_acc_p) {
  constexpr int smem = Lay<KM, NT, CAP>::total;
  constexpr int smem_retry = (int)sizeof(RetrySmem);
  auto kern = pmsplit_sm12x_kern<KM, NT, CAP, MIN_BLKS, UNR>;
  TORCH_CHECK(smem <= di.max_smem, "pmsplit_sm12x: required SMEM exceeds device opt-in limit");
  TORCH_CHECK(smem_retry <= di.max_smem, "pmsplit_sm12x: retry SMEM exceeds device opt-in limit");
  const int active_blks = configure_kernel(dev, reinterpret_cast<const void*>(kern), smem, NT);
  (void)configure_kernel(dev, reinterpret_cast<const void*>(pmsplit_sm12x_retry_kern), smem_retry, 256);

  const int nres = max(1, di.sm_count * active_blks);
  const bool persistent = (B > nres);
  const int grid = persistent ? nres : B;
  const int grid_retry = min(B, max(1, di.sm_count));
  const int bt_slots = max(grid, grid_retry);

  ws.ensure((int64_t)bt_slots * (int64_t)(n - 4) * (int64_t)K, (int64_t)B, tdev);

  int* meta_p = ws.meta.data_ptr<int>();
  C10_CUDA_CHECK(cudaMemsetAsync(meta_p, 0, 4 * sizeof(int), stream));
  KernelIO io{};
  io.X = Xp;
  io.bt_pool = reinterpret_cast<uint32_t*>(ws.bt.data_ptr<int>());
  io.states_out = states_p;
  io.out_dec = out_dec_p;
  io.status_out = status_p;
  io.status_acc = status_acc_p;
  io.tile_ctr = meta_p + 2;
  io.retry_ctr = meta_p + 3;
  io.hdr = meta_p;
  io.retry_idx = ws.retry.data_ptr<int>();
  io.B = B;
  io.n = n;
  io.K = K;
  io.persistent = persistent ? 1 : 0;
  io.all_retry = a.is_std_fv ? 0 : 1;

  if (a.is_std_fv) {
    kern<<<grid, NT, smem, stream>>>(a, io);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  pmsplit_sm12x_retry_kern<<<grid_retry, 256, smem_retry, stream>>>(a, io);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void dispatch_sm12x(
    int dev, cudaStream_t stream, const DevInfo& di, const torch::Device& tdev, BeamWorkspace& ws,
    const float* Xp, int B, int n, int K, const BeamArgs& a,
    int64_t* states_p, float* out_dec_p, int* status_p, int* status_acc_p) {
  if (K <= 512) {
    constexpr int smem_512 = Lay<512, 256, 128>::total;
    const bool six_blk_fits = (6 * (smem_512 + 1024) <= di.smem_per_sm);
    const bool four_blk_fits = (4 * (smem_512 + 1024) <= di.smem_per_sm);
    if (B <= 2 * di.sm_count) {
      dispatch_one<512, 512, 128, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, out_dec_p, status_p, status_acc_p);
    } else if (!four_blk_fits) {
      dispatch_one<512, 256, 128, 3, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, out_dec_p, status_p, status_acc_p);
    } else if (B <= 8 * di.sm_count || !six_blk_fits) {
      dispatch_one<512, 256, 128, 4, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, out_dec_p, status_p, status_acc_p);
    } else {
      dispatch_one<512, 256, 128, 6, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, out_dec_p, status_p, status_acc_p);
    }
  } else if (K <= 1024) {
    constexpr int smem_1024 = Lay<1024, 512, 128>::total;
    const bool three_blk_fits = (3 * (smem_1024 + 1024) <= di.smem_per_sm);
    if (B <= di.sm_count) {
      dispatch_one<1024, 1024, 96, 1, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, out_dec_p, status_p, status_acc_p);
    } else if (B <= 4 * di.sm_count || !three_blk_fits) {
      dispatch_one<1024, 512, 128, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, out_dec_p, status_p, status_acc_p);
    } else {
      dispatch_one<1024, 512, 128, 3, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, out_dec_p, status_p, status_acc_p);
    }
  } else {
    constexpr int smem_2048 = Lay<2048, 512, 128>::total;
    const bool two_blk_fits = (2 * (smem_2048 + 1024) <= di.smem_per_sm);
    if (B > di.sm_count && two_blk_fits) {
      dispatch_one<2048, 512, 128, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, out_dec_p, status_p, status_acc_p);
    } else {
      dispatch_one<2048, 1024, 96, 1, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, out_dec_p, status_p, status_acc_p);
    }
  }
}

}  // namespace

std::vector<torch::Tensor> encode_tiles(
    torch::Tensor X, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, torch::Tensor fv, double centre,
    double unit, c10::optional<torch::Tensor> out_dec = c10::nullopt,
    c10::optional<torch::Tensor> status_acc = c10::nullopt) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
              "pmsplit_sm12x: X must be a non-empty CUDA float32 [B, n, 4]");
  TORCH_CHECK(X.size(0) <= std::numeric_limits<int>::max(), "pmsplit_sm12x: batch size exceeds int32 range");
  TORCH_CHECK(X.size(1) >= 8 && X.size(1) <= NMAX && (X.size(1) & 7) == 0,
              "pmsplit_sm12x: n must be a multiple of 8 in 8..64");
  const int B = static_cast<int>(X.size(0));
  const int n = static_cast<int>(X.size(1));
  TORCH_CHECK(f_bits >= 2 && f_bits <= 4, "pmsplit_sm12x: f_bits must be 2, 3 or 4");
  TORCH_CHECK(K >= 1 && K <= 2048, "pmsplit_sm12x: K must be in 1..2048");
  TORCH_CHECK(fv.numel() == 8, "pmsplit_sm12x: fv must hold 8 uint32 constants (K0[0..3], K1[0..3])");

  float* out_dec_p = nullptr;
  if (out_dec.has_value() && out_dec->defined()) {
    const auto& od = *out_dec;
    TORCH_CHECK(od.is_cuda() && od.dtype() == torch::kFloat32 && od.is_contiguous() &&
                od.dim() == 3 && od.size(0) == B && od.size(1) == n && od.size(2) == 4 &&
                od.device() == X.device(),
                "pmsplit_sm12x: out_dec must be contiguous CUDA float32 [B, n, 4] on X's device");
    out_dec_p = od.data_ptr<float>();
  }
  int* status_acc_p = nullptr;
  if (status_acc.has_value() && status_acc->defined()) {
    const auto& sa = *status_acc;
    TORCH_CHECK(sa.is_cuda() && sa.dtype() == torch::kInt32 && sa.is_contiguous() &&
                sa.numel() >= 1 && sa.device() == X.device(),
                "pmsplit_sm12x: status_acc must be contiguous CUDA int32 [>=1] on X's device");
    status_acc_p = sa.data_ptr<int>();
  }

  const at::cuda::OptionalCUDAGuard device_guard(X.device());
  const int dev = X.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  auto Xc = X.is_contiguous() ? X : X.contiguous();
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
  auto states = torch::empty({B, n}, opts_i64);
  torch::Tensor status;
  int* status_p = nullptr;
  if (status_acc_p == nullptr) {
    status = torch::empty({B}, opts_i32);
    status_p = status.data_ptr<int>();
  } else {
    status = *status_acc;
  }

  const float tmul = (K > 1024) ? 1.22f : 1.30f;
  const BeamArgs a = make_args(f_bits, sc, delta, fv, centre, unit, tmul);
  const DevInfo di = get_dev_info(dev);
  auto ws = get_workspace(dev, stream);
  std::lock_guard<std::mutex> ws_lock(ws->mu);
  dispatch_sm12x(dev, stream, di, X.device(), *ws, Xc.data_ptr<float>(), B, n, (int)K, a,
                 states.data_ptr<int64_t>(), out_dec_p, status_p, status_acc_p);
  return {states, status};
}

std::vector<torch::Tensor> encode_tiles_ldlq(
    torch::Tensor X_raw, torch::Tensor s_row, int64_t f_bits, int64_t sc, int64_t delta, int64_t K,
    torch::Tensor fv, double centre, double unit,
    c10::optional<torch::Tensor> out_dec = c10::nullopt,
    c10::optional<torch::Tensor> diff_out = c10::nullopt,
    c10::optional<torch::Tensor> status_acc = c10::nullopt) {
  TORCH_CHECK(X_raw.is_cuda() && X_raw.dtype() == torch::kFloat32,
              "pmsplit_sm12x: X_raw must be CUDA float32");
  int64_t m_rows = 0, x_row_stride = 16;
  torch::Tensor X_use = X_raw;
  if (X_raw.dim() == 2) {
    TORCH_CHECK(X_raw.size(1) == 16 && X_raw.size(0) > 0 && (X_raw.size(0) % 16) == 0,
                "pmsplit_sm12x: 2D X_raw must have shape [B*16, 16]");
    m_rows = X_raw.size(0);
    if (X_raw.stride(1) != 1) {
      X_use = X_raw.contiguous();
      x_row_stride = 16;
    } else {
      x_row_stride = X_raw.stride(0);
    }
  } else if (X_raw.dim() == 3) {
    TORCH_CHECK(X_raw.size(0) > 0 && X_raw.size(1) == 16 && X_raw.size(2) == 16,
                "pmsplit_sm12x: 3D X_raw must have shape [B, 16, 16]");
    m_rows = X_raw.size(0) * 16;
    if (!X_raw.is_contiguous()) X_use = X_raw.contiguous();
    x_row_stride = 16;
  } else {
    TORCH_CHECK(false, "pmsplit_sm12x: X_raw must be 2D [B*16, 16] or 3D [B, 16, 16]");
  }
  const int64_t B64 = m_rows / 16;
  TORCH_CHECK(B64 <= std::numeric_limits<int>::max(), "pmsplit_sm12x: batch size exceeds int32 range");
  const int B = static_cast<int>(B64);
  constexpr int n = 64;
  TORCH_CHECK(s_row.is_cuda() && s_row.dtype() == torch::kFloat32 && s_row.device() == X_raw.device() &&
              s_row.numel() == m_rows,
              "pmsplit_sm12x: s_row must be CUDA float32 with B*16 elements on X_raw's device");
  auto sr = s_row.reshape({m_rows}).contiguous();
  TORCH_CHECK(f_bits >= 2 && f_bits <= 4, "pmsplit_sm12x: f_bits must be 2, 3 or 4");
  TORCH_CHECK(K >= 1 && K <= 2048, "pmsplit_sm12x: K must be in 1..2048");
  TORCH_CHECK(fv.numel() == 8, "pmsplit_sm12x: fv must hold 8 uint32 constants (K0[0..3], K1[0..3])");

  float* out_dec_p = nullptr;
  int64_t dec_row_stride = 16;
  if (out_dec.has_value() && out_dec->defined()) {
    const auto& od = *out_dec;
    TORCH_CHECK(od.is_cuda() && od.dtype() == torch::kFloat32 && od.device() == X_raw.device(),
                "pmsplit_sm12x: out_dec must be CUDA float32 on X_raw's device");
    if (od.dim() == 2) {
      TORCH_CHECK(od.size(0) == m_rows && od.size(1) == 16 && od.stride(1) == 1,
                  "pmsplit_sm12x: 2D out_dec must be [B*16, 16] with stride(1)==1");
      dec_row_stride = od.stride(0);
    } else if (od.dim() == 3) {
      TORCH_CHECK(od.is_contiguous() && od.size(0) == B && od.size(1) == 16 && od.size(2) == 16,
                  "pmsplit_sm12x: 3D out_dec must be contiguous [B, 16, 16]");
      dec_row_stride = 16;
    } else {
      TORCH_CHECK(false, "pmsplit_sm12x: out_dec must be [B*16, 16] or [B, 16, 16]");
    }
    out_dec_p = od.data_ptr<float>();
  }
  float* diff_out_p = nullptr;
  if (diff_out.has_value() && diff_out->defined()) {
    const auto& df = *diff_out;
    TORCH_CHECK(df.is_cuda() && df.dtype() == torch::kFloat32 && df.is_contiguous() &&
                df.device() == X_raw.device() && df.numel() == m_rows * 16,
                "pmsplit_sm12x: diff_out must be contiguous CUDA float32 with B*256 elements on X_raw's device");
    diff_out_p = df.data_ptr<float>();
  }
  int* status_acc_p = nullptr;
  if (status_acc.has_value() && status_acc->defined()) {
    const auto& sa = *status_acc;
    TORCH_CHECK(sa.is_cuda() && sa.dtype() == torch::kInt32 && sa.is_contiguous() &&
                sa.numel() >= 1 && sa.device() == X_raw.device(),
                "pmsplit_sm12x: status_acc must be contiguous CUDA int32 [>=1] on X_raw's device");
    status_acc_p = sa.data_ptr<int>();
  }

  const at::cuda::OptionalCUDAGuard device_guard(X_raw.device());
  const int dev = X_raw.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X_raw.device());
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X_raw.device());
  auto states = torch::empty({B, n}, opts_i64);
  torch::Tensor status;
  int* status_p = nullptr;
  if (status_acc_p == nullptr) {
    status = torch::empty({B}, opts_i32);
    status_p = status.data_ptr<int>();
  } else {
    status = *status_acc;
  }

  const float tmul = (K > 1024) ? 1.22f : 1.30f;
  const BeamArgs a = make_args(f_bits, sc, delta, fv, centre, unit, tmul);
  const DevInfo di = get_dev_info(dev);
  auto ws = get_workspace(dev, stream);
  std::lock_guard<std::mutex> ws_lock(ws->mu);
  const bool need_dec = (out_dec_p != nullptr || diff_out_p != nullptr);
  const int64_t total_elems = (int64_t)B * 256;
  const int io_grid = (int)((total_elems + 255) / 256);
  ws->ensure_ldlq(total_elems, need_dec, X_raw.device());
  float* x_scaled_p = ws->x_buf.data_ptr<float>();
  float* dec_scaled_p = need_dec ? ws->dec_buf.data_ptr<float>() : nullptr;
  ldlq_scale_in_kern<<<io_grid, 256, 0, stream>>>(
      X_use.data_ptr<float>(), sr.data_ptr<float>(), x_scaled_p, total_elems, x_row_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  dispatch_sm12x(dev, stream, di, X_raw.device(), *ws, x_scaled_p, B, n, (int)K, a,
                 states.data_ptr<int64_t>(), dec_scaled_p, status_p, status_acc_p);
  if (need_dec) {
    ldlq_unscale_diff_kern<<<io_grid, 256, 0, stream>>>(
        dec_scaled_p, X_use.data_ptr<float>(), sr.data_ptr<float>(), out_dec_p, diff_out_p,
        total_elems, x_row_stride, dec_row_stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {states, status};
}

void clear_workspace() {
  std::map<std::pair<int, uintptr_t>, std::shared_ptr<BeamWorkspace>> old;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    old.swap(g_ws);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode_tiles", &encode_tiles,
        "FITQ 1.0 Q3 split-trellis tail-biting beam encode (sm_80+, async zero-sync)",
        py::arg("X"), py::arg("f_bits"), py::arg("sc"), py::arg("delta"),
        py::arg("K"), py::arg("fv"), py::arg("centre"), py::arg("unit"),
        py::arg("out_dec") = c10::nullopt, py::arg("status_acc") = c10::nullopt);
  m.def("encode_tiles_ldlq", &encode_tiles_ldlq,
        "Fused row-major 16x16 LDLQ scale/encode/dequant/diff Q3 split-trellis encoder",
        py::arg("X_raw"), py::arg("s_row"), py::arg("f_bits"), py::arg("sc"), py::arg("delta"),
        py::arg("K"), py::arg("fv"), py::arg("centre"), py::arg("unit"),
        py::arg("out_dec") = c10::nullopt, py::arg("diff_out") = c10::nullopt,
        py::arg("status_acc") = c10::nullopt);
  m.def("clear_workspace", &clear_workspace, "Release the persistent per-stream backtrack pools");
}
