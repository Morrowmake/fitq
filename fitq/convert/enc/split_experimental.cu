// SPDX-License-Identifier: Apache-2.0
//
// Experimental fused class-list beam encoder for FITQ Q2 / Q3 split-trellis codes
// (L = 32, kS_c = 8, 4 values/step, f_bits in 0..1; runtime sc, delta, centre, unit, K).
//
// Templated over QMODE in {2=Q2 (0..30), 3=Q3 (0..45)}:
//   A = x * K0[ph], B = x * K1[ph]  (Q2 omits B)
//   nib(a) = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
//   Q2: c = nib(A)
//   Q3: c = nib(A) + (B & 0x0F0F0F0F)
//   q = sc * c + delta * f,   value = (q - centre) * unit
//
// Produces bit-identical states and scores to the exact split-trellis beam rule
// (including both tail-biting passes and exact tie-breaking). Bit-packing into tile
// words is intentionally kept separate from search.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>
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
constexpr int NPB = 64;
constexpr int NMAX = 64;
constexpr float X_LIMIT = 1e15f;

// Uniform warp-broadcast reciprocals in __constant__ memory; divergent per-lane lookup tables in
// read-only global memory (__device__ const, loaded via __ldg -> L1 read-only cache, 0 serialization,
// 0 SMEM, multi-thread safe under free-threaded Python).
static __device__ __constant__ uint32_t c_rcp[33] = {
    0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192, 7282, 6554, 5958,
    5462, 5042, 4682, 4370, 4096, 3856, 3641, 3450, 3277, 3121, 2979, 2850,
    2731, 2622, 2521, 2428, 2341, 2260, 2185, 2115, 2048
};

static __device__ const uint8_t c_n_q2[32] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
static __device__ const uint8_t c_c0_cnt_q2[4][64] = {
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
};
static __device__ const uint8_t c_sym_c0_q2[4][256] = {
    {0, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 2, 18, 18, 18, 18, 3, 3, 19, 19, 19, 19, 4, 20, 20, 20, 20, 5, 5, 21, 21, 21, 6, 6, 6, 22, 22, 22, 7, 7, 23, 23, 23, 8, 8, 8, 24, 24, 9, 9, 9, 9, 25, 25, 10, 10, 10, 26, 26, 11, 11, 11, 11, 27, 12, 12, 12, 12, 12, 28, 13, 13, 13, 13, 29, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 1, 17, 17, 17, 17, 2, 18, 18, 18, 18, 18, 3, 19, 19, 19, 19, 4, 4, 20, 20, 20, 5, 5, 21, 21, 21, 21, 6, 6, 22, 22, 22, 7, 7, 7, 23, 23, 8, 8, 8, 24, 24, 24, 9, 9, 9, 25, 25, 10, 10, 10, 10, 26, 11, 11, 11, 11, 27, 27, 12, 12, 12, 12, 28, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 30, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 1, 17, 17, 17, 17, 17, 2, 18, 18, 18, 18, 3, 19, 19, 19, 19, 4, 4, 20, 20, 20, 20, 5, 5, 21, 21, 21, 6, 6, 22, 22, 22, 7, 7, 7, 23, 23, 23, 8, 8, 8, 24, 24, 9, 9, 9, 25, 25, 10, 10, 10, 10, 26, 26, 11, 11, 11, 11, 27, 12, 12, 12, 12, 28, 13, 13, 13, 13, 13, 29, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15},
    {0, 26, 21, 16, 26, 21, 16, 26, 21, 16, 26, 21, 16, 26, 21, 16, 11, 21, 16, 11, 21, 16, 11, 21, 16, 11, 21, 16, 11, 21, 16, 11, 6, 16, 11, 6, 16, 11, 6, 16, 11, 6, 16, 11, 6, 16, 11, 6, 1, 11, 6, 1, 27, 22, 17, 27, 22, 17, 27, 22, 17, 27, 22, 17, 12, 22, 17, 12, 22, 17, 12, 22, 17, 12, 22, 17, 12, 22, 17, 12, 7, 17, 12, 7, 17, 12, 7, 17, 12, 7, 17, 12, 7, 17, 12, 7, 2, 12, 7, 2, 12, 7, 2, 28, 23, 18, 28, 23, 18, 28, 23, 18, 13, 23, 18, 13, 23, 18, 13, 23, 18, 13, 23, 18, 13, 23, 18, 13, 8, 18, 13, 8, 18, 13, 8, 18, 13, 8, 18, 13, 8, 18, 13, 8, 3, 13, 8, 3, 13, 8, 3, 13, 8, 3, 29, 24, 19, 29, 24, 19, 14, 24, 19, 14, 24, 19, 14, 24, 19, 14, 24, 19, 14, 24, 19, 14, 9, 19, 14, 9, 19, 14, 9, 19, 14, 9, 19, 14, 9, 19, 14, 9, 4, 14, 9, 4, 14, 9, 4, 14, 9, 4, 14, 9, 4, 30, 25, 20, 15, 25, 20, 15, 25, 20, 15, 25, 20, 15, 25, 20, 15, 25, 20, 15, 10, 20, 15, 10, 20, 15, 10, 20, 15, 10, 20, 15, 10, 20, 15, 10, 5, 15, 10, 5, 15, 10, 5, 15, 10, 5, 15, 10, 5, 15, 10, 5},
    {0, 15, 15, 15, 15, 15, 14, 14, 14, 14, 14, 29, 13, 13, 13, 13, 13, 28, 12, 12, 12, 12, 27, 11, 11, 11, 11, 26, 26, 10, 10, 10, 10, 25, 25, 9, 9, 9, 24, 24, 8, 8, 8, 23, 23, 23, 7, 7, 7, 22, 22, 22, 6, 6, 21, 21, 21, 5, 5, 20, 20, 20, 20, 4, 4, 19, 19, 19, 19, 3, 18, 18, 18, 18, 2, 17, 17, 17, 17, 17, 1, 16, 16, 16, 16, 16, 15, 15, 15, 15, 15, 30, 14, 14, 14, 14, 14, 13, 13, 13, 13, 13, 28, 12, 12, 12, 12, 27, 27, 11, 11, 11, 11, 26, 10, 10, 10, 10, 25, 25, 9, 9, 9, 24, 24, 24, 8, 8, 8, 23, 23, 7, 7, 7, 22, 22, 22, 6, 6, 21, 21, 21, 21, 5, 5, 20, 20, 20, 4, 4, 19, 19, 19, 19, 3, 18, 18, 18, 18, 18, 2, 17, 17, 17, 17, 1, 16, 16, 16, 16, 16, 15, 15, 15, 15, 15, 15, 14, 14, 14, 14, 14, 29, 13, 13, 13, 13, 28, 12, 12, 12, 12, 12, 27, 11, 11, 11, 11, 26, 26, 10, 10, 10, 25, 25, 9, 9, 9, 9, 24, 24, 8, 8, 8, 23, 23, 23, 7, 7, 22, 22, 22, 6, 6, 6, 21, 21, 21, 5, 5, 20, 20, 20, 20, 4, 19, 19, 19, 19, 3, 3, 18, 18, 18, 18, 2, 17, 17, 17, 17, 17, 16, 16, 16, 16, 16},
    {0, 5, 10, 15, 20, 25, 15, 20, 9, 14, 19, 9, 14, 19, 24, 13, 3, 8, 13, 18, 23, 28, 2, 7, 12, 17, 22, 12, 17, 22, 11, 16, 6, 11, 16, 21, 26, 15, 5, 10, 15, 20, 25, 15, 4, 9, 14, 19, 9, 14, 19, 24, 13, 18, 8, 13, 18, 23, 28, 2, 7, 12, 17, 22, 12, 17, 6, 11, 16, 21, 11, 16, 21, 26, 15, 5, 10, 15, 20, 25, 15, 4, 9, 14, 19, 24, 14, 19, 8, 13, 18, 8, 13, 18, 23, 28, 2, 7, 12, 17, 22, 27, 17, 6, 11, 16, 21, 11, 16, 21, 10, 15, 5, 10, 15, 20, 25, 30, 4, 9, 14, 19, 24, 14, 19, 8, 13, 18, 8, 13, 18, 23, 12, 17, 7, 12, 17, 22, 27, 1, 6, 11, 16, 21, 11, 16, 21, 10, 15, 20, 10, 15, 20, 25, 14, 4, 9, 14, 19, 24, 14, 3, 8, 13, 18, 23, 13, 18, 23, 12, 17, 7, 12, 17, 22, 27, 1, 6, 11, 16, 21, 26, 16, 5, 10, 15, 20, 10, 15, 20, 25, 14, 4, 9, 14, 19, 24, 29, 3, 8, 13, 18, 23, 13, 18, 7, 12, 17, 7, 12, 17, 22, 27, 16, 6, 11, 16, 21, 26, 16, 5, 10, 15, 20, 10, 15, 20, 9, 14, 19, 9, 14, 19, 24, 29, 3, 8, 13, 18, 23, 13, 18, 7, 12, 17, 22, 12, 17, 22, 11, 16, 6, 11, 16, 21, 26},
};
static __device__ const uint8_t c_sym_rank_q2[4][256] = {
    {0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 0, 1, 2, 3, 0, 1, 0, 1, 2, 3, 0, 0, 1, 2, 3, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2, 3, 0, 1, 0, 1, 2, 0, 1, 0, 1, 2, 3, 0, 0, 1, 2, 3, 4, 0, 0, 1, 2, 3, 0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 0, 5, 6, 7, 8, 1, 4, 5, 6, 7, 8, 2, 4, 5, 6, 7, 1, 2, 4, 5, 6, 2, 3, 3, 4, 5, 6, 3, 4, 3, 4, 5, 2, 3, 4, 3, 4, 3, 4, 5, 2, 3, 4, 4, 5, 6, 2, 3, 3, 4, 5, 6, 2, 4, 5, 6, 7, 1, 2, 5, 6, 7, 8, 1, 4, 5, 6, 7, 8, 5, 6, 7, 8, 9, 0, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 1, 9, 10, 11, 12, 13, 2, 9, 10, 11, 12, 3, 8, 9, 10, 11, 3, 4, 7, 8, 9, 10, 4, 5, 7, 8, 9, 5, 6, 6, 7, 8, 5, 6, 7, 5, 6, 7, 6, 7, 8, 5, 6, 7, 8, 9, 4, 5, 7, 8, 9, 10, 3, 4, 8, 9, 10, 11, 3, 9, 10, 11, 12, 2, 9, 10, 11, 12, 13, 1, 10, 11, 12, 13, 14, 11, 12, 13, 14, 15},
    {0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 0, 5, 5, 1, 6, 6, 2, 7, 7, 3, 8, 8, 4, 9, 9, 5, 0, 10, 6, 1, 11, 7, 2, 12, 8, 3, 13, 9, 4, 14, 10, 5, 0, 11, 6, 1, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 4, 4, 1, 5, 5, 2, 6, 6, 3, 7, 7, 4, 8, 8, 5, 0, 9, 6, 1, 10, 7, 2, 11, 8, 3, 12, 9, 4, 13, 10, 5, 0, 11, 6, 1, 12, 7, 2, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 3, 3, 1, 4, 4, 2, 5, 5, 3, 6, 6, 4, 7, 7, 5, 0, 8, 6, 1, 9, 7, 2, 10, 8, 3, 11, 9, 4, 12, 10, 5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 0, 0, 0, 1, 1, 1, 0, 2, 2, 1, 3, 3, 2, 4, 4, 3, 5, 5, 4, 6, 6, 5, 0, 7, 6, 1, 8, 7, 2, 9, 8, 3, 10, 9, 4, 11, 10, 5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 0, 6, 6, 1, 7, 7, 2, 8, 8, 3, 9, 9, 4, 10, 10, 5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10, 5},
    {0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 0, 1, 2, 3, 4, 0, 0, 1, 2, 3, 0, 0, 1, 2, 3, 0, 1, 0, 1, 2, 3, 0, 1, 0, 1, 2, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2, 0, 1, 0, 1, 2, 3, 0, 1, 0, 1, 2, 3, 0, 0, 1, 2, 3, 0, 0, 1, 2, 3, 4, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 1, 4, 5, 6, 7, 1, 2, 4, 5, 6, 7, 2, 4, 5, 6, 7, 2, 3, 3, 4, 5, 2, 3, 4, 3, 4, 5, 3, 4, 3, 4, 5, 3, 4, 5, 2, 3, 3, 4, 5, 6, 2, 3, 4, 5, 6, 2, 3, 4, 5, 6, 7, 1, 4, 5, 6, 7, 8, 1, 5, 6, 7, 8, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 10, 11, 12, 13, 14, 1, 10, 11, 12, 13, 2, 8, 9, 10, 11, 12, 3, 8, 9, 10, 11, 3, 4, 8, 9, 10, 4, 5, 6, 7, 8, 9, 5, 6, 6, 7, 8, 5, 6, 7, 6, 7, 6, 7, 8, 4, 5, 6, 7, 8, 9, 4, 5, 7, 8, 9, 10, 4, 8, 9, 10, 11, 2, 3, 9, 10, 11, 12, 2, 9, 10, 11, 12, 13, 10, 11, 12, 13, 14},
    {0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 2, 1, 1, 3, 2, 1, 4, 0, 2, 2, 2, 3, 3, 3, 1, 2, 1, 1, 3, 2, 1, 1, 1, 1, 2, 2, 2, 3, 3, 1, 2, 2, 1, 3, 3, 2, 1, 5, 2, 2, 6, 3, 2, 7, 1, 4, 4, 4, 2, 5, 5, 2, 4, 3, 3, 5, 4, 2, 2, 2, 2, 4, 4, 3, 0, 5, 2, 4, 4, 3, 5, 5, 4, 3, 8, 3, 4, 9, 4, 3, 0, 2, 5, 6, 6, 3, 7, 7, 4, 6, 5, 5, 7, 6, 3, 5, 6, 3, 6, 7, 4, 1, 0, 3, 6, 6, 5, 7, 7, 6, 5, 10, 5, 6, 11, 6, 4, 8, 3, 6, 9, 8, 4, 10, 1, 6, 8, 7, 4, 9, 8, 5, 7, 8, 4, 8, 9, 5, 2, 1, 4, 8, 8, 7, 2, 9, 4, 7, 12, 7, 8, 13, 8, 5, 11, 4, 7, 12, 9, 5, 0, 2, 7, 10, 9, 6, 11, 10, 5, 9, 10, 6, 10, 11, 6, 3, 10, 5, 9, 11, 8, 3, 12, 5, 9, 14, 9, 10, 15, 10, 8, 13, 10, 9, 14, 11, 6, 1, 3, 8, 12, 11, 7, 13, 12, 7, 11, 12, 7, 12, 13, 8, 10, 13, 6, 11, 14, 9, 4},
};

static __device__ const uint8_t c_n_q3[48] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136, 150, 162, 172, 180, 186, 190, 192, 192, 190, 186, 180, 172, 162, 150, 136, 120, 105, 91, 78, 66, 55, 45, 36, 28, 21, 15, 10, 6, 3, 1, 0, 0};
static __device__ const uint8_t c_c0_cnt_q3[4][64] = {
    {1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 7, 7, 7, 7, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 9, 9, 9, 9, 6, 6, 6, 6, 3, 3, 3, 3, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 8, 8, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 10, 10, 8, 8, 7, 7, 5, 5, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 5, 5, 6, 6, 8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 12, 12, 10, 10, 10, 10, 8, 8, 7, 7, 5, 5, 4, 4, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 8, 8, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 10, 10, 8, 8, 7, 7, 5, 5, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
};
static __device__ const uint8_t c_sym_c0_q3[4][256] = {
    {0, 25, 18, 27, 20, 29, 23, 32, 25, 18, 27, 5, 30, 23, 32, 25, 3, 12, 21, 30, 23, 32, 10, 35, 28, 21, 30, 8, 17, 26, 35, 28, 6, 15, 8, 33, 26, 35, 13, 22, 31, 24, 33, 11, 20, 13, 38, 31, 9, 18, 11, 20, 29, 38, 16, 25, 18, 27, 36, 14, 23, 16, 25, 34, 12, 21, 14, 23, 16, 41, 19, 28, 21, 14, 39, 17, 26, 19, 28, 21, 15, 24, 17, 26, 19, 28, 22, 31, 24, 17, 26, 4, 29, 22, 31, 24, 2, 27, 20, 29, 22, 31, 9, 34, 27, 20, 29, 7, 16, 25, 34, 27, 5, 14, 23, 32, 25, 34, 12, 21, 30, 23, 32, 10, 19, 12, 37, 30, 8, 17, 10, 35, 28, 37, 15, 24, 17, 26, 35, 13, 22, 15, 24, 33, 11, 20, 13, 22, 31, 40, 18, 27, 20, 13, 38, 16, 25, 18, 27, 20, 14, 23, 16, 25, 18, 43, 21, 30, 23, 16, 25, 19, 28, 21, 30, 23, 1, 26, 19, 28, 21, 30, 8, 33, 26, 19, 28, 6, 31, 24, 33, 26, 4, 13, 22, 31, 24, 33, 11, 20, 29, 22, 31, 9, 18, 27, 36, 29, 7, 16, 9, 34, 27, 36, 14, 23, 16, 25, 34, 12, 21, 14, 39, 32, 10, 19, 12, 21, 30, 39, 17, 26, 19, 12, 37, 15, 24, 17, 26, 35, 13, 22, 15, 24, 17, 42, 20, 29, 22, 15, 24, 18, 27, 20, 29, 22},
    {0, 33, 35, 21, 38, 24, 26, 27, 29, 31, 32, 34, 20, 37, 23, 25, 11, 28, 30, 16, 33, 19, 21, 22, 24, 26, 27, 29, 15, 32, 18, 20, 6, 23, 25, 11, 28, 14, 16, 17, 19, 21, 22, 24, 10, 27, 13, 15, 1, 18, 20, 6, 39, 25, 27, 28, 30, 32, 33, 35, 21, 38, 24, 26, 12, 29, 31, 17, 34, 20, 22, 23, 25, 27, 28, 30, 16, 33, 19, 21, 7, 24, 26, 12, 29, 15, 17, 18, 20, 22, 23, 25, 11, 28, 14, 16, 2, 19, 21, 7, 24, 10, 12, 29, 31, 33, 34, 36, 22, 39, 25, 27, 13, 30, 32, 18, 35, 21, 23, 24, 26, 28, 29, 31, 17, 34, 20, 22, 8, 25, 27, 13, 30, 16, 18, 19, 21, 23, 24, 26, 12, 29, 15, 17, 3, 20, 22, 8, 25, 11, 13, 14, 16, 18, 35, 37, 23, 40, 26, 28, 14, 31, 33, 19, 36, 22, 24, 25, 27, 29, 30, 32, 18, 35, 21, 23, 9, 26, 28, 14, 31, 17, 19, 20, 22, 24, 25, 27, 13, 30, 16, 18, 4, 21, 23, 9, 26, 12, 14, 15, 17, 19, 20, 22, 8, 41, 27, 29, 15, 32, 34, 20, 37, 23, 25, 26, 28, 30, 31, 33, 19, 36, 22, 24, 10, 27, 29, 15, 32, 18, 20, 21, 23, 25, 26, 28, 14, 31, 17, 19, 5, 22, 24, 10, 27, 13, 15, 16, 18, 20, 21, 23, 9, 26, 12, 14},
    {0, 20, 25, 30, 19, 24, 28, 17, 22, 27, 16, 36, 25, 14, 19, 24, 13, 33, 22, 27, 16, 21, 41, 14, 19, 24, 13, 33, 38, 11, 16, 21, 10, 30, 35, 24, 13, 18, 38, 27, 16, 21, 10, 30, 35, 24, 13, 18, 7, 27, 32, 37, 10, 15, 35, 24, 29, 18, 7, 27, 32, 21, 26, 15, 4, 24, 29, 34, 23, 12, 32, 21, 26, 31, 4, 24, 29, 18, 23, 28, 1, 21, 26, 31, 20, 25, 29, 18, 23, 28, 17, 37, 26, 15, 20, 25, 14, 18, 23, 28, 17, 22, 42, 15, 20, 25, 14, 34, 39, 12, 17, 22, 11, 31, 20, 25, 14, 19, 39, 28, 17, 22, 11, 31, 36, 25, 14, 19, 8, 28, 33, 22, 11, 16, 36, 25, 30, 19, 8, 28, 33, 22, 27, 16, 5, 25, 30, 35, 8, 13, 33, 22, 27, 32, 5, 25, 30, 19, 24, 29, 2, 22, 27, 32, 21, 10, 30, 19, 24, 29, 18, 22, 27, 16, 21, 26, 15, 19, 24, 29, 18, 23, 43, 16, 21, 26, 15, 35, 24, 13, 18, 23, 12, 32, 21, 26, 15, 20, 40, 29, 18, 23, 12, 32, 37, 10, 15, 20, 9, 29, 34, 23, 12, 17, 37, 26, 31, 20, 9, 29, 34, 23, 12, 17, 6, 26, 31, 36, 9, 14, 34, 23, 28, 33, 6, 26, 31, 20, 25, 14, 3, 23, 28, 33, 22, 11, 31, 20, 25, 30, 19, 23, 28, 17, 22, 27},
    {0, 12, 24, 20, 32, 28, 25, 21, 17, 29, 25, 22, 18, 30, 26, 22, 3, 15, 27, 23, 35, 31, 12, 8, 20, 32, 28, 25, 21, 33, 13, 25, 6, 18, 30, 26, 38, 18, 15, 11, 23, 35, 31, 28, 8, 20, 16, 28, 9, 21, 33, 29, 25, 21, 18, 14, 26, 38, 34, 15, 11, 23, 19, 31, 12, 24, 20, 16, 28, 24, 21, 17, 29, 41, 21, 18, 14, 26, 22, 34, 15, 11, 23, 19, 31, 27, 24, 20, 16, 28, 24, 21, 17, 29, 25, 37, 2, 14, 26, 22, 34, 30, 27, 7, 19, 31, 27, 24, 20, 32, 12, 24, 5, 17, 29, 25, 37, 33, 14, 10, 22, 34, 30, 27, 23, 19, 15, 27, 8, 20, 32, 28, 24, 20, 17, 13, 25, 37, 33, 14, 10, 22, 18, 30, 11, 23, 35, 15, 27, 23, 20, 16, 28, 40, 20, 17, 13, 25, 21, 33, 14, 10, 22, 18, 30, 26, 23, 19, 31, 27, 23, 20, 16, 28, 24, 36, 1, 13, 25, 21, 33, 29, 26, 6, 18, 30, 26, 23, 19, 31, 27, 23, 4, 16, 28, 24, 36, 32, 13, 9, 21, 33, 29, 26, 22, 18, 14, 26, 7, 19, 31, 27, 39, 19, 16, 12, 24, 36, 32, 29, 9, 21, 17, 29, 10, 22, 34, 14, 26, 22, 19, 15, 27, 39, 35, 16, 12, 24, 20, 32, 13, 25, 21, 17, 29, 25, 22, 18, 30, 26, 22, 19, 15, 27, 23, 35},
};
static __device__ const uint8_t c_sym_rank_q3[4][256] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 0, 1, 2, 2, 0, 0, 0, 1, 2, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 2, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 2, 1, 2, 1, 1, 0, 3, 3, 2, 0, 0, 3, 1, 4, 0, 1, 2, 1, 4, 2, 0, 0, 2, 3, 2, 0, 1, 2, 1, 3, 4, 1, 1, 2, 3, 2, 4, 1, 2, 2, 3, 4, 0, 2, 2, 3, 3, 0, 3, 3, 3, 3, 4, 1, 1, 4, 4, 4, 0, 3, 5, 2, 5, 1, 3, 5, 3, 6, 3, 2, 5, 3, 6, 4, 1, 3, 3, 0, 4, 2, 4, 2, 3, 5, 1, 2, 4, 5, 5, 4, 2, 4, 3, 5, 2, 2, 5, 3, 5, 5, 0, 4, 6, 6, 4, 2, 4, 7, 5, 7, 7, 4, 7, 5, 8, 6, 0, 6, 5, 8, 6, 9, 4, 6, 7, 6, 9, 0, 6, 5, 7, 8, 7, 3, 3, 7, 6, 8, 1, 6, 6, 4, 8, 1, 5, 6, 7, 7, 5, 3, 8, 5, 7, 8, 2, 7, 8, 1, 6, 1, 7, 3, 4, 9, 2, 5, 10, 8, 10, 5, 4, 9, 6, 1, 5, 3, 7, 5, 10, 8, 2, 6, 9, 8, 6, 2, 4, 8, 7, 10, 5, 6, 8, 5, 9, 8, 0, 9, 7, 9, 6, 10, 8, 10, 10, 8, 10},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 2, 1, 2, 0, 2, 0, 1, 0, 1, 2, 1, 0, 2, 3, 2, 1, 2, 2, 1, 3, 1, 3, 2, 0, 2, 1, 1, 1, 3, 2, 2, 3, 4, 3, 2, 2, 3, 2, 4, 0, 4, 3, 1, 3, 2, 2, 2, 4, 3, 3, 4, 2, 4, 1, 3, 0, 3, 5, 1, 5, 1, 2, 4, 2, 4, 2, 0, 4, 1, 5, 5, 1, 3, 3, 3, 2, 6, 4, 6, 4, 5, 5, 3, 3, 3, 5, 5, 0, 6, 6, 2, 4, 4, 4, 4, 7, 5, 7, 5, 3, 6, 3, 4, 0, 6, 6, 1, 7, 3, 3, 2, 5, 5, 3, 1, 6, 0, 6, 6, 3, 4, 5, 5, 1, 7, 8, 8, 7, 7, 5, 4, 6, 4, 8, 7, 0, 7, 7, 4, 5, 5, 6, 7, 8, 9, 9, 8, 4, 6, 6, 7, 0, 9, 8, 1, 8, 4, 5, 4, 6, 7, 8, 9, 2, 0, 9, 8, 5, 5, 4, 9, 2, 9, 10, 9, 8, 7, 6, 6, 8, 2, 10, 10, 2, 10, 9, 6, 6, 8, 10, 10, 10, 11, 10, 9, 6, 7, 7, 9, 0, 11, 11, 3, 11, 5, 7, 7, 9, 11, 11, 11, 2, 11, 5, 7},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 2, 2, 1, 1, 0, 0, 2, 1, 0, 1, 0, 3, 2, 0, 1, 2, 3, 2, 1, 2, 1, 4, 3, 1, 0, 3, 0, 0, 2, 0, 2, 5, 0, 2, 1, 4, 1, 3, 0, 1, 0, 6, 1, 0, 0, 0, 2, 4, 1, 0, 1, 7, 2, 3, 1, 1, 0, 5, 2, 1, 1, 2, 3, 4, 2, 2, 1, 1, 3, 2, 2, 3, 2, 5, 3, 3, 2, 2, 0, 3, 3, 4, 3, 1, 0, 1, 3, 3, 1, 2, 4, 5, 4, 3, 1, 4, 4, 4, 2, 3, 1, 6, 5, 4, 0, 5, 2, 5, 3, 4, 2, 7, 3, 5, 1, 6, 3, 6, 5, 5, 0, 8, 4, 3, 2, 4, 4, 7, 6, 3, 1, 9, 5, 6, 8, 4, 0, 8, 7, 4, 6, 3, 6, 7, 9, 5, 6, 9, 8, 6, 7, 4, 4, 8, 10, 6, 7, 4, 0, 7, 8, 5, 5, 4, 11, 5, 8, 5, 2, 5, 9, 6, 6, 5, 0, 7, 9, 6, 3, 6, 2, 4, 7, 6, 0, 8, 2, 7, 4, 5, 3, 7, 4, 7, 1, 9, 3, 8, 5, 6, 0, 8, 5, 3, 2, 6, 4, 9, 7, 5, 1, 9, 6, 8, 10, 7, 0, 10, 8, 6, 10, 4, 7, 9, 11, 7, 9, 11, 9, 7, 11, 9},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 2, 1, 0, 0, 3, 0, 1, 1, 1, 0, 2, 1, 0, 1, 1, 1, 2, 1, 2, 0, 3, 0, 2, 1, 1, 4, 3, 3, 0, 2, 1, 0, 2, 1, 2, 0, 2, 2, 1, 3, 1, 4, 2, 4, 1, 2, 0, 5, 4, 1, 3, 2, 1, 3, 2, 3, 1, 3, 1, 3, 4, 2, 5, 4, 6, 2, 3, 5, 0, 0, 2, 4, 3, 2, 2, 2, 0, 2, 4, 3, 5, 5, 2, 3, 6, 0, 3, 4, 6, 1, 2, 3, 0, 4, 3, 3, 4, 4, 3, 4, 5, 2, 6, 3, 6, 7, 7, 4, 1, 7, 2, 3, 4, 1, 5, 5, 4, 3, 5, 2, 5, 6, 6, 8, 3, 7, 0, 9, 5, 2, 8, 7, 4, 5, 2, 6, 6, 5, 5, 7, 4, 5, 7, 8, 10, 4, 8, 8, 0, 0, 3, 9, 8, 5, 5, 6, 1, 7, 6, 7, 9, 5, 6, 8, 10, 0, 5, 9, 9, 1, 4, 4, 1, 9, 6, 6, 8, 7, 8, 6, 9, 1, 6, 7, 9, 0, 7, 6, 4, 10, 2, 5, 7, 2, 10, 6, 8, 3, 8, 4, 7, 10, 9, 8, 6, 10, 1, 3, 7, 5, 11, 11, 6, 5, 10, 11, 7, 9, 11, 10, 9, 7, 11, 11, 9, 7, 11, 11, 4},
};

template <int QMODE>
struct QTraits;

template <>
struct QTraits<2> {
  static constexpr int CMAX = 30;
  static constexpr int NC = 31;
  static constexpr int NC2 = 961;
  static constexpr uint32_t DIV_MUL = 2115u;
  static constexpr int DIV_SH = 16;
  static constexpr float THR_SCALE = 16777216.0f;  // 2^32 / 256
};

template <>
struct QTraits<3> {
  static constexpr int CMAX = 45;
  static constexpr int NC = 46;
  static constexpr int NC2 = 2116;
  static constexpr uint32_t DIV_MUL = 1425u;
  static constexpr int DIV_SH = 16;
  static constexpr float THR_SCALE = 1099511627776.0f;  // 2^48 / 256
};

template <int QMODE>
__device__ __forceinline__ uint32_t pair_weight_q(int c0, int c1) {
  if constexpr (QMODE == 2) {
    return (uint32_t)__ldg(&c_n_q2[c0]) * (uint32_t)__ldg(&c_n_q2[c1]);
  } else {
    return (uint32_t)__ldg(&c_n_q3[c0]) * (uint32_t)__ldg(&c_n_q3[c1]);
  }
}

template <int QMODE>
__device__ __forceinline__ int c0_cnt_q(int ph, int c0) {
  if constexpr (QMODE == 2) return (int)__ldg(&c_c0_cnt_q2[ph][c0]);
  else return (int)__ldg(&c_c0_cnt_q3[ph][c0]);
}

template <int QMODE>
__device__ __forceinline__ int sym_c0_q(int ph, int s) {
  if constexpr (QMODE == 2) return (int)__ldg(&c_sym_c0_q2[ph][s]);
  else return (int)__ldg(&c_sym_c0_q3[ph][s]);
}

template <int QMODE>
__device__ __forceinline__ int sym_rank_q(int ph, int s) {
  if constexpr (QMODE == 2) return (int)__ldg(&c_sym_rank_q2[ph][s]);
  else return (int)__ldg(&c_sym_rank_q3[ph][s]);
}

template <int QMODE>
__device__ __forceinline__ uint32_t coarse_word_q(uint32_t x, uint32_t K0p, uint32_t K1p) {
  const uint32_t A = x * K0p;
  uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
  if constexpr (QMODE == 3) {
    const uint32_t B = x * K1p;
    c += (B & 0x0F0F0F0Fu);
  }
  return c;
}

template <int QMODE>
__device__ __forceinline__ uint32_t coarse_byte1_q(uint32_t x, uint32_t K0p, uint32_t K1p) {
  const uint32_t A = x * K0p;
  uint32_t c1 = ((A >> 8) & 0x0Fu) + ((A >> 12) & 0x0Fu);
  if constexpr (QMODE == 3) {
    const uint32_t B = x * K1p;
    c1 += ((B >> 8) & 0x0Fu);
  }
  return c1;
}

template <int QMODE>
__device__ __forceinline__ uint32_t coarse_byte3_q(uint32_t x, uint32_t K0p, uint32_t K1p) {
  const uint32_t A = x * K0p;
  uint32_t c3 = ((A >> 24) & 0x0Fu) + (A >> 28);
  if constexpr (QMODE == 3) {
    const uint32_t B = x * K1p;
    c3 += ((B >> 24) & 0x0Fu);
  }
  return c3;
}

struct SplitBeamArgs {
  uint32_t K0[4];
  uint32_t K1[4];
  int f_bits, sc, delta;
  float centre, unit;
  float tmul;
  int is_std_fv;
};

struct SplitKernelIO {
  const float* X;
  const float* b_w;
  const float* comp;
  const float* srow;
  uint32_t* bt_pool;
  int64_t* states_out;
  float* b_q_out;
  float* diff_out;
  int* tile_ctr;
  int* hdr;
  int* retry_idx;
  int B, n, K, out_dim, persistent;
};

struct alignas(16) SplitFixed {
  float tab_err[256];             // 1024 B (4 x 64 floats, shift-6 addressing)
  float e0s[256];                 // 1024 B (coalesced lane-0 error sorted by ro[])
  int hist[NBIN];                 // 1024 B
  int ccur[NBIN];                 // 1024 B
  uint8_t ro[256];                // 256 B
  float wmin[16];                 // 64 B
  float em[4];                    // 16 B
  float e0lb8[8];                 // 32 B
  unsigned long long wbest[32];   // 256 B (supports up to NT=1024 -> 32 warps)
  float em_sum, Mmin, T, D, base, T_lo, T_hi, rho, cal;
  int Kcur, cnt, next, ndrop, eb, prev_acc, ecur, flag, m_eb, nsup;
  unsigned umin, umax, umin_sel, ub;
  unsigned long long cut;
  int besti, o_state, fail, tile_b;
  int pad0, pad1, pad2, pad3;
};

static_assert((sizeof(SplitFixed) & 15) == 0, "SplitFixed must be 16-byte aligned");

extern __shared__ __align__(16) unsigned char g_split_smem[];

template <int KM, int NT, int CAP>
struct SplitLay {
  static constexpr int NW = NT / 32;
  static constexpr int BUF = 2 * KM;
  static constexpr int HB = (KM == 1024) ? 10 : 11;
  static constexpr int HHB = (KM == 1024) ? 11 : 12;
  static constexpr int RMAX = (BUF + NT - 1) / NT;
  static constexpr int RB = (KM + NT - 1) / NT;
  static constexpr int up(int o) { return (o + 15) & ~15; }

  static constexpr int o_xs = (int)sizeof(SplitFixed);
  static constexpr int o_bG = up(o_xs + NMAX * 16);
  static constexpr int o_bM = up(o_bG + KM * 4);
  static constexpr int o_buf = up(o_bM + KM * 4);
  static constexpr int o_head = up(o_buf + BUF * 8);
  static constexpr int o_ring = up(o_head + KM * 4);
  static constexpr int o_perm = up(o_ring + KM * 2);
  static constexpr int o_lst_e = up(o_perm + KM * 2);
  static constexpr int o_lst_s = o_lst_e + NW * CAP * 4;
  static constexpr int u_eval = up(o_lst_s + NW * CAP);
  static constexpr int u_hhead = up(o_lst_e + BUF * 4);
  static constexpr int total = (u_eval > u_hhead) ? u_eval : u_hhead;

  static __device__ __forceinline__ SplitFixed* F() { return reinterpret_cast<SplitFixed*>(g_split_smem); }
  static __device__ __forceinline__ float* xs() { return reinterpret_cast<float*>(g_split_smem + o_xs); }
  static __device__ __forceinline__ uint32_t* bG() { return reinterpret_cast<uint32_t*>(g_split_smem + o_bG); }
  static __device__ __forceinline__ float* bM() { return reinterpret_cast<float*>(g_split_smem + o_bM); }
  static __device__ __forceinline__ unsigned long long* buf() { return reinterpret_cast<unsigned long long*>(g_split_smem + o_buf); }
  static __device__ __forceinline__ int* head() { return reinterpret_cast<int*>(g_split_smem + o_head); }
  static __device__ __forceinline__ uint16_t* ring() { return reinterpret_cast<uint16_t*>(g_split_smem + o_ring); }
  static __device__ __forceinline__ uint16_t* perm() { return reinterpret_cast<uint16_t*>(g_split_smem + o_perm); }
  static __device__ __forceinline__ float* lst_e() { return reinterpret_cast<float*>(g_split_smem + o_lst_e); }
  static __device__ __forceinline__ uint8_t* lst_s() { return reinterpret_cast<uint8_t*>(g_split_smem + o_lst_s); }
  static __device__ __forceinline__ int* hhead() { return reinterpret_cast<int*>(g_split_smem + o_lst_e); }
  static __device__ __forceinline__ uint16_t* nxt() { return reinterpret_cast<uint16_t*>(g_split_smem + o_head); }
  static __device__ __forceinline__ uint32_t hit_u(uint32_t low) {
    return ((bG()[low >> 8] & 0xFFFFu) << 8) | (low & 0xFFu);
  }
};

__device__ __forceinline__ float lane_err_q(float xv, int q, float centre, float unit) {
  const float d = fmaf(-((float)q - centre), unit, xv);
  return d * d;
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

__device__ __forceinline__ void scan_hist256(SplitFixed* const F, int need, int lane) {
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

template <int QMODE, int KM, int NT, int CAP>
__device__ __forceinline__ void predict_T(int Kcur, float target) {
  using L = SplitLay<KM, NT, CAP>;
  using QT = QTraits<QMODE>;
  SplitFixed* const F = L::F();
  const int tid = threadIdx.x;
  float* const P = reinterpret_cast<float*>(F->hist + 192);

  for (int tries = 0; tries < 12; tries++) {
    const float D = F->D;
    const float inv = (float)NPB / D;
    if (tid < 192) F->hist[tid] = 0;
    __syncthreads();

    for (int i = tid; i < 2 * QT::NC2; i += NT) {
      const int pr = (i >= QT::NC2) ? 1 : 0;
      const int ii = i - pr * QT::NC2;
      const int c0 = (int)(((uint32_t)ii * QT::DIV_MUL) >> QT::DIV_SH);
      const int c1 = ii - c0 * QT::NC;
      const int v0 = pr * 2;
      const float e = (F->tab_err[v0 * 64 + c0] - F->em[v0]) +
                      (F->tab_err[v0 * 64 + 64 + c1] - F->em[v0 + 1]);
      const float fa = e * inv;
      if (fa < (float)NPB) {
        atomicAdd(reinterpret_cast<unsigned*>(&F->hist[pr * 64 + (int)fa]),
                  pair_weight_q<QMODE>(c0, c1));
      }
    }
    const float Mmin = F->Mmin;
    for (int j = tid; j < Kcur; j += NT) {
      const float fa = (L::bM()[j] - Mmin) * inv;
      if (fa < (float)NPB) atomicAdd(&F->hist[128 + (int)fa], 1);
    }
    __syncthreads();

    if (tid < 256) {
      const int ko = tid >> 2;
      const int sub = tid & 3;
      float s = 0.0f;
      for (int a = sub; a <= ko; a += 4) {
        s += (float)F->hist[128 + a] * (float)(unsigned)F->hist[ko - a];
      }
      s += __shfl_xor_sync(FULL, s, 1);
      s += __shfl_xor_sync(FULL, s, 2);
      if (sub == 0) P[ko] = s;
    }
    __syncthreads();

    if (tid < 32) {
      const int lane = tid;
      float qa = 0.0f, qb = 0.0f;
      for (int a = 0; a <= lane; a++) qa += P[a] * (float)(unsigned)F->hist[64 + lane - a];
      for (int a = 0; a <= lane + 32; a++) qb += P[a] * (float)(unsigned)F->hist[64 + lane + 32 - a];
      const float thr = target * QT::THR_SCALE;
      float ia = qa;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float y = __shfl_up_sync(FULL, ia, off);
        if (lane >= off) ia += y;
      }
      unsigned hb = __ballot_sync(FULL, ia >= thr);
      int k = NPB;
      if (hb) {
        k = __ffs(hb) - 1;
      } else {
        const float ta = __shfl_sync(FULL, ia, 31);
        float ib = qb;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const float y = __shfl_up_sync(FULL, ib, off);
          if (lane >= off) ib += y;
        }
        hb = __ballot_sync(FULL, ta + ib >= thr);
        if (hb) k = 32 + __ffs(hb) - 1;
      }
      if (lane == 0) {
        const float d = D / (float)NPB;
        if (k >= NPB && tries < 11) {
          F->D = D * 8.0f;
          F->flag = 1;
        } else if (k < 28 && tries < 11) {
          F->D = (k < 2) ? D * 0.125f : (float)(k + 3) * d * 1.25f;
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
          F->D = (float)(k + 3) * d * 1.25f;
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
  using L = SplitLay<KM, NT, CAP>;
  constexpr int HB = L::HB;
  constexpr int RB = L::RB;
  const int tid = threadIdx.x;
  for (int hh = tid; hh < KM; hh += NT) L::head()[hh] = -1;
  __syncthreads();
  for (int j = tid; j < Kcur; j += NT) {
    const uint32_t bk = L::bG()[j] & 0xFFFFu;
    L::ring()[j] = (uint16_t)atomicExch(&L::head()[(int)((bk * 0x9E3779B1u) >> (32 - HB))], j);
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

template <int QMODE, int KM, int NT, int CAP, int UNR>
__device__ __forceinline__ void eval_hits(int Kcur, bool mate, uint32_t K0p, uint32_t K1p) {
  using L = SplitLay<KM, NT, CAP>;
  constexpr int BUF = L::BUF;
  SplitFixed* const F = L::F();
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
          const uint32_t c1 = coarse_byte1_q<QMODE>(x, K0p, K1p);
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
              cw_[k] = coarse_word_q<QMODE>(x, K0p, K1p);
            }
            #pragma unroll
            for (int k = 0; k < UNR; k++) e_[k] = e_[k] + F->tab_err[128u + ((cw_[k] >> 16) & 0xFFu)];
            #pragma unroll
            for (int k = 0; k < UNR; k++) cost_[k] = Mb + (e_[k] + F->tab_err[192u + (cw_[k] >> 24)]);
            bool anyh = false;
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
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
                        const uint32_t c3 = coarse_byte3_q<QMODE>(xm, K0p, K1p);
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
                if (hit) {
                  const int idx = atomicAdd(&F->cnt, 1);
                  if (idx < BUF) {
                    L::buf()[idx] = ((unsigned long long)__float_as_uint(cost) << 32) |
                                    (unsigned long long)((jb << 8) | s);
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
__device__ __forceinline__ int dedup_and_minmax(int cnt, bool mate) {
  using L = SplitLay<KM, NT, CAP>;
  constexpr int HS = L::BUF;
  constexpr int HB = L::HHB;
  SplitFixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;

  if (!mate) {
    for (int h = tid; h < HS; h += NT) L::hhead()[h] = -1;
    __syncthreads();
    for (int i = tid; i < cnt; i += NT) {
      const uint32_t u = L::hit_u((uint32_t)L::buf()[i]);
      L::nxt()[i] = (uint16_t)atomicExch(&L::hhead()[(int)((u * 0x9E3779B1u) >> (32 - HB))], i);
    }
    __syncthreads();

    unsigned dropm = 0u;
    int nd = 0;
    uint32_t l_min = 0x7F800000u, l_max = 0u;
    for (int i = tid, r = 0; i < cnt; i += NT, r++) {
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
    for (int i = tid, r = 0; i < cnt; i += NT, r++) {
      if ((dropm >> r) & 1u) L::buf()[i] = ~0ull;
    }
    __syncthreads();
    return cnt - F->ndrop;
  }

  uint32_t l_min = 0x7F800000u, l_max = 0u;
  for (int i = tid; i < cnt; i += NT) {
    const uint32_t uc = (uint32_t)(L::buf()[i] >> 32);
    l_min = min(l_min, uc);
    l_max = max(l_max, uc);
  }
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

template <int KM, int NT, int CAP>
__device__ __forceinline__ bool select_beam(int cnt, int nu, int K, uint32_t* __restrict__ bt_row) {
  using L = SplitLay<KM, NT, CAP>;
  constexpr int RMAX = L::RMAX;
  SplitFixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const bool all = (nu <= K);

  unsigned long long kk[RMAX];
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    const int i = r * NT + tid;
    kk[r] = (i < cnt) ? L::buf()[i] : ~0ull;
  }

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
        #pragma unroll
        for (int r = 0; r < RMAX; r++) {
          if (kk[r] != ~0ull) {
            const uint32_t uc = (uint32_t)(kk[r] >> 32);
            if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)NBIN) {
              atomicAdd(&F->hist[(int)((uc - edge_lo) >> sh)], 1);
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
      unsigned long long* const edge = reinterpret_cast<unsigned long long*>(L::lst_e());
      if (m_eb <= 64) {
        #pragma unroll
        for (int r = 0; r < RMAX; r++) {
          if (kk[r] != ~0ull) {
            const uint32_t uc = (uint32_t)(kk[r] >> 32);
            if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
              const int pos = atomicAdd(&F->ecur, 1);
              edge[pos] = (kk[r] & 0xFFFFFFFF00000000ull) | (unsigned long long)L::hit_u((uint32_t)kk[r]);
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
          #pragma unroll
          for (int r = 0; r < RMAX; r++) {
            if (kk[r] != ~0ull) {
              const uint32_t uc = (uint32_t)(kk[r] >> 32);
              if (uc == edge_lo) {
                const uint32_t uv = L::hit_u((uint32_t)kk[r]);
                if (uv >= u_lo && ((uv - u_lo) >> u_sh) < (uint32_t)NBIN) {
                  atomicAdd(&F->hist[(int)((uv - u_lo) >> u_sh)], 1);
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
          #pragma unroll
          for (int r = 0; r < RMAX; r++) {
            if (kk[r] != ~0ull) {
              const uint32_t uc = (uint32_t)(kk[r] >> 32);
              if (uc == edge_lo) {
                const uint32_t uv = L::hit_u((uint32_t)kk[r]);
                if (uv >= u_lo && ((uv - u_lo) >> u_sh) == 0u) {
                  const int pos = atomicAdd(&F->ecur, 1);
                  edge[pos] = ((unsigned long long)edge_lo << 32) | (unsigned long long)uv;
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

  uint32_t nu_[RMAX];
  unsigned selm = 0u;
  uint32_t l_min = 0x7F800000u;
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    nu_[r] = 0u;
    if (kk[r] != ~0ull) {
      const uint32_t uc = (uint32_t)(kk[r] >> 32);
      const uint32_t uv = L::hit_u((uint32_t)kk[r]);
      nu_[r] = uv;
      bool sel = true;
      if (!all && uc >= edge_lo) {
        sel = (((uc - edge_lo) >> sh) == 0u) &&
              ((((unsigned long long)uc << 32) | (unsigned long long)uv) <= cut);
      }
      if (sel) {
        selm |= 1u << r;
        l_min = min(l_min, uc);
      }
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
  if (tid == 0) {
    F->ecur = 0;
    F->umin_sel = 0x7F800000u;
  }
  __syncthreads();
  if (lane == 0) atomicMin(&F->umin_sel, l_min);
  const unsigned below = (1u << lane) - 1u;
  #pragma unroll
  for (int r = 0; r < RMAX; r++) {
    const bool sel = ((selm >> r) & 1u) != 0u;
    const unsigned bb = __ballot_sync(FULL, sel);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atomicAdd(&F->ecur, __popc(bb));
      bw = __shfl_sync(FULL, bw, 0);
      if (sel) {
        const int k = bw + __popc(bb & below);
        if (k < K) {
          L::bG()[k] = nu_[r];
          L::bM()[k] = __uint_as_float((uint32_t)(kk[r] >> 32));
          bt_row[k] = (uint32_t)kk[r];
        }
      }
    }
  }
  __syncthreads();
  return (F->ecur == (all ? nu : K));
}

template <int QMODE, int KM, int NT, int CAP, int UNR>
__device__ __forceinline__ bool beam_steps(
    const SplitBeamArgs& a, int n, int n_loop, int shift, int st, int K,
    uint32_t* __restrict__ bt_tile) {
  using L = SplitLay<KM, NT, CAP>;
  using QT = QTraits<QMODE>;
  constexpr int BUF = L::BUF;
  constexpr int CMAX = QT::CMAX;
  SplitFixed* const F = L::F();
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
    } else if (tid < 512) {
      F->ccur[tid - 256] = 0;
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
      const float ea = (lane <= CMAX) ? F->tab_err[lane] : QINF;
      const float eb = (lane + 32 <= CMAX) ? F->tab_err[lane + 32] : QINF;
      unsigned long long ka = ((unsigned long long)__float_as_uint(ea) << 8) | (unsigned long long)lane;
      unsigned long long kb = ((unsigned long long)__float_as_uint(eb) << 8) | (unsigned long long)(lane + 32);
      warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
      const int c0_a = (int)(ka & 63ull);
      const int c0_b = (int)(kb & 63ull);
      const int cnt_a = (c0_a <= CMAX) ? c0_cnt_q<QMODE>(ph, c0_a) : 0;
      const int cnt_b = (c0_b <= CMAX) ? c0_cnt_q<QMODE>(ph, c0_b) : 0;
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
      if (c0_a <= CMAX) F->hist[64 + c0_a] = off_a;
      if (c0_b <= CMAX) F->hist[64 + c0_b] = off_b;
    }
    if (Kcur > 1) {
      for (int j = tid; j < Kcur; j += NT) atomicAdd(&F->ccur[L::bG()[j] & 0xFFu], 1);
    }
    __syncthreads();

    if (tid < 256) {
      const int c0 = sym_c0_q<QMODE>(ph, tid);
      const int pos = F->hist[64 + c0] + sym_rank_q<QMODE>(ph, tid);
      const float e0 = F->tab_err[c0];
      F->ro[pos] = (uint8_t)tid;
      F->e0s[pos] = e0;
      if ((pos & 31) == 0) {
        float lb = e0 + F->em[1]; lb += F->em[2]; lb += F->em[3];
        F->e0lb8[pos >> 5] = lb;
      }
    } else if (wid == 8 && Kcur > 1) {
      int acc = 0;
      for (int b0 = 0; b0 < NBIN; b0 += 32) {
        const int cc = F->ccur[b0 + lane];
        int inc = cc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int y = __shfl_up_sync(FULL, inc, off);
          if (lane >= off) inc += y;
        }
        F->ccur[b0 + lane] = acc + (inc - cc);
        acc += __shfl_sync(FULL, inc, 31);
      }
    }
    __syncthreads();

    if (Kcur == 1) {
      if (tid == 0) L::perm()[0] = 0;
    } else {
      for (int j = tid; j < Kcur; j += NT) {
        const int pos = atomicAdd(&F->ccur[L::bG()[j] & 0xFFu], 1);
        L::perm()[pos] = (uint16_t)j;
      }
    }
    __syncthreads();

    const bool all_fit = (Kcur * 256 <= BUF);
    const float want = (float)K * a.tmul;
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
      if (!all_fit) predict_T<QMODE, KM, NT, CAP>(Kcur, ptarget);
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

      eval_hits<QMODE, KM, NT, CAP, UNR>(Kcur, mate, K0p, K1p);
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

      nu = dedup_and_minmax<KM, NT, CAP>(cnt, mate);
      if (nu > 0) {
        rho = fminf(fmaxf((float)raw / (float)nu, 1.0f), 8.0f);
        cal = fminf(fmaxf((float)raw / ptarget, 0.0625f), 16.0f);
      }
      if (nu >= K || all_fit || F->T == QINF) {
        done = true;
        break;
      }
      if (tid == 0) F->T_lo = F->T;
      ptarget = fminf(fmaxf(1.15f * want * rho / cal, ptarget * 1.25f), ptarget * 4.0f);
      __syncthreads();
    }

    if (!done || nu <= 0) return false;
    if (!select_beam<KM, NT, CAP>(cnt, nu, K, bt_tile + (size_t)t * (size_t)K)) return false;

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
__device__ __noinline__ int ldlq_load_tile(
    const float* __restrict__ b_w, const float* __restrict__ comp, const float* __restrict__ srow,
    int b, int n, int out_dim) {
  using L = SplitLay<KM, NT, CAP>;
  int bad_x = 0;
  for (int i = threadIdx.x; i < n * 4; i += NT) {
    const int p = i;
    const int b_col = p >> 5;
    const int a_row = (p >> 3) & 3;
    const int qq = (p >> 2) & 1;
    const int nn = (p >> 1) & 1;
    const int m = p & 1;
    const int row16 = (nn << 3) | (a_row << 1) | m;
    const int out_col = b * 16 + ((qq << 3) | b_col);
    const int idx2d = row16 * out_dim + out_col;
    const float xv = __fdiv_rn(__fadd_rn(b_w[idx2d], comp[idx2d]), srow[out_col]);
    L::xs()[i] = xv;
    if (!isfinite(xv)) bad_x |= 1;
    else if (fabsf(xv) > X_LIMIT) bad_x |= 2;
  }
  return bad_x;
}

template <int QMODE, int KM, int NT, int CAP>
__device__ __noinline__ void ldlq_finalize_tile(
    const SplitBeamArgs& a, const SplitKernelIO& io, int b, uint32_t g0) {
  using L = SplitLay<KM, NT, CAP>;
  const int tid = threadIdx.x, lane = tid & 31;
  const int n = io.n, out_dim = io.out_dim, nf = 1 << a.f_bits;
  uint32_t* const us = reinterpret_cast<uint32_t*>(L::buf());
  int bad_q = 0;

  for (int t = tid; t < n; t += NT) {
    const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
    const uint32_t x_t = (prev_g << 8) | (us[t] & 0xFFu);
    const int ph = t & 3;
    const uint32_t K0f = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
    const uint32_t K1f = (ph == 0) ? a.K1[0] : (ph == 1) ? a.K1[1] : (ph == 2) ? a.K1[2] : a.K1[3];
    const uint32_t cw = coarse_word_q<QMODE>(x_t, K0f, K1f);
    uint32_t f_pack = 0u;
    for (int v = 0; v < 4; v++) {
      const int cv = (int)((cw >> (8 * v)) & 0xFFu);
      const float xv = L::xs()[4 * t + v];
      const int base_q = a.sc * cv;
      int best_f = 0;
      if (nf > 1) {
        float best_e = QINF;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) { best_e = e; best_f = f; }
        }
        f_pack |= ((uint32_t)best_f << (4 * v));
      }
      const int qv = base_q + a.delta * best_f;
      const int p = 4 * t + v;
      const int b_col = p >> 5;
      const int a_row = (p >> 3) & 3;
      const int qq = (p >> 2) & 1;
      const int nn = (p >> 1) & 1;
      const int m = p & 1;
      const int row16 = (nn << 3) | (a_row << 1) | m;
      const int out_col = b * 16 + ((qq << 3) | b_col);
      const int idx2d = row16 * out_dim + out_col;
      const float val_q = __fmul_rn(__fsub_rn((float)qv, a.centre), a.unit);
      const float bq_val = __fmul_rn(val_q, io.srow[out_col]);
      if (!isfinite(bq_val)) bad_q = 4;
      io.b_q_out[idx2d] = bq_val;
      if (io.diff_out != nullptr) io.diff_out[idx2d] = __fsub_rn(io.b_w[idx2d], bq_val);
    }
    if (io.states_out != nullptr) {
      io.states_out[(size_t)b * (size_t)n + (size_t)t] =
          (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
    }
  }

  bad_q = __reduce_or_sync(FULL, bad_q);
  if (lane == 0 && bad_q) atomicOr(io.hdr, bad_q);
}

template <int QMODE, int KM, int NT, int CAP, int UNR, bool LDLQ_MODE>
__device__ __forceinline__ void encode_one_tile(
    const SplitBeamArgs& a, const SplitKernelIO& io, int b, uint32_t* __restrict__ bt_tile) {
  using L = SplitLay<KM, NT, CAP>;
  using QT = QTraits<QMODE>;
  constexpr int NW = L::NW;
  constexpr int CMAX = QT::CMAX;
  SplitFixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int n = io.n, K = io.K;

  int bad_x = 0;
  if constexpr (LDLQ_MODE) {
    bad_x = ldlq_load_tile<KM, NT, CAP>(io.b_w, io.comp, io.srow, b, n, io.out_dim);
  } else {
    for (int i = tid; i < n * 4; i += NT) {
      const float xv = io.X[(size_t)b * (size_t)(n * 4) + i];
      L::xs()[i] = xv;
      if (!isfinite(xv)) bad_x |= 1;
      else if (fabsf(xv) > X_LIMIT) bad_x |= 2;
    }
  }
  if (tid == 0) {
    F->o_state = 0;
    F->flag = 0;
  }
  __syncthreads();
  bad_x = __reduce_or_sync(FULL, bad_x);
  if (lane == 0 && bad_x) atomicOr(&F->flag, bad_x);
  __syncthreads();
  if (F->flag) {
    if (tid == 0) {
      if constexpr (LDLQ_MODE) {
        atomicOr(io.hdr, (F->flag & 1) ? 1 : 2);
      } else {
        if (F->flag & 1) atomicOr(&io.hdr[1], 1);
        else io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
      }
    }
    return;
  }

  uint32_t* const us = reinterpret_cast<uint32_t*>(L::buf());
  uint8_t* const syms = reinterpret_cast<uint8_t*>(L::buf()) + 256;
  const int h = n / 2;
  const int nf = 1 << a.f_bits;

  for (int pass = 0; pass < 2; pass++) {
    const int st = F->o_state;
    if (!beam_steps<QMODE, KM, NT, CAP, UNR>(a, n, pass ? (n - 4) : n, pass ? 0 : (n - h), st, K, bt_tile)) {
      __syncthreads();
      if (tid == 0) {
        if constexpr (LDLQ_MODE) atomicOr(io.hdr, 2);
        else io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
      }
      return;
    }

    if (pass == 0) {
      const int Kcur = F->Kcur;
      unsigned long long best = ~0ull;
      for (int k = tid; k < Kcur; k += NT) {
        best = min(best, ((unsigned long long)__float_as_uint(L::bM()[k]) << 32) | (unsigned long long)L::bG()[k]);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
      if (lane == 0) F->wbest[wid] = best;
      if (tid == 0) F->besti = -1;
      __syncthreads();
      if (wid == 0) {
        best = (lane < NW) ? F->wbest[lane] : ~0ull;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
        if (lane == 0) F->cut = best;
      }
      __syncthreads();
      const unsigned long long best_cut = F->cut;
      const uint32_t gbest = (uint32_t)best_cut;
      for (int k = tid; k < Kcur; k += NT) {
        if (L::bG()[k] == gbest) F->besti = k;
      }
      __syncthreads();
      if (tid == 0) {
        if (best_cut >= 0x7F80000000000000ull || F->besti < 0) {
          F->flag = 1;
        } else {
          int j = F->besti;
          uint32_t o = 0u;
          for (int t = n - 1; t >= h - 3; t--) {
            const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
            if (t <= h - 1) o |= (entry & 0xFFu) << (8 * (h - 1 - t));
            j = (int)(entry >> 8);
          }
          F->o_state = (int)o;
          F->flag = 0;
        }
      }
      __syncthreads();
      if (F->flag) {
        if (tid == 0) {
          if constexpr (LDLQ_MODE) atomicOr(io.hdr, 2);
          else io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
        }
        return;
      }
    } else {
      const int t0 = n - 4;
      const int Kcur = F->Kcur;
      const uint32_t g_end = (uint32_t)st & 0xFFFFFFu;
      const uint32_t sf0 = (g_end >> 16) & 0xFFu, sf1 = (g_end >> 8) & 0xFFu, sf2 = g_end & 0xFFu;
      float* const terr = reinterpret_cast<float*>(L::buf()) + 256;
      float* const e3_sym = terr + 1024;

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
        const float e3v = step_err_exact(coarse_word_q<QMODE>(s3, a.K0[3], a.K1[3]), terr + 768);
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
          if (lb4 > __uint_as_float(*reinterpret_cast<volatile unsigned*>(&F->ub))) continue;
          const uint32_t gj = L::bG()[j];
          uint32_t wtot = 0x7F800000u;
          for (int s0i = 0; s0i < 256; s0i += 32) {
            const uint32_t sym_v = (uint32_t)(s0i + lane);
            const uint32_t s0 = (gj << 8) | sym_v;
            const uint32_t s1 = (s0 << 8) | sf0;
            const uint32_t s2 = (s1 << 8) | sf1;
            float tot = mj + step_err_exact(coarse_word_q<QMODE>(s0, a.K0[0], a.K1[0]), terr);
            tot += step_err_exact(coarse_word_q<QMODE>(s1, a.K0[1], a.K1[1]), terr + 256);
            tot += step_err_exact(coarse_word_q<QMODE>(s2, a.K0[2], a.K1[2]), terr + 512);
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
      for (int k = tid; k < Kcur; k += NT) {
        if (L::bG()[k] == wg) F->besti = k;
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
        if (tid == 0) {
          if constexpr (LDLQ_MODE) atomicOr(io.hdr, 2);
          else io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
        }
        return;
      }
    }
  }

  const uint32_t g0 = (uint32_t)F->o_state & 0xFFFFFFu;
  if constexpr (LDLQ_MODE) {
    ldlq_finalize_tile<QMODE, KM, NT, CAP>(a, io, b, g0);
    return;
  }

  for (int t = tid; t < n; t += NT) {
    const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
    const uint32_t x_t = (prev_g << 8) | (us[t] & 0xFFu);
    uint32_t f_pack = 0u;
    if (nf > 1) {
      const int ph = t & 3;
      const uint32_t K0f = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
      const uint32_t K1f = (ph == 0) ? a.K1[0] : (ph == 1) ? a.K1[1] : (ph == 2) ? a.K1[2] : a.K1[3];
      const uint32_t cw = coarse_word_q<QMODE>(x_t, K0f, K1f);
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
      }
    }
    io.states_out[(size_t)b * (size_t)n + (size_t)t] =
        (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
  }
}

template <int QMODE, int KM, int NT, int CAP, int MIN_BLKS, int UNR, bool LDLQ_MODE>
__global__ void __launch_bounds__(NT, MIN_BLKS) fitq_split_beam_kernel(
    const __grid_constant__ SplitBeamArgs a,
    const __grid_constant__ SplitKernelIO io) {
  using L = SplitLay<KM, NT, CAP>;
  uint32_t* const bt_tile = io.bt_pool + (size_t)blockIdx.x * (size_t)io.n * (size_t)io.K;

  if (!io.persistent) {
    const int b = (int)blockIdx.x;
    if (b >= io.B) return;
    encode_one_tile<QMODE, KM, NT, CAP, UNR, LDLQ_MODE>(a, io, b, bt_tile);
    return;
  }

  while (true) {
    if (threadIdx.x == 0) L::F()->tile_b = atomicAdd(io.tile_ctr, 1);
    __syncthreads();
    const int b = L::F()->tile_b;
    if (b >= io.B) break;
    encode_one_tile<QMODE, KM, NT, CAP, UNR, LDLQ_MODE>(a, io, b, bt_tile);
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------------------- host plumbing

struct SplitDevInfo {
  int max_smem = 0;
  int smem_per_sm = 0;
  int sm_count = 0;
  bool valid = false;
};

struct SplitBeamWorkspace {
  int dev = -1;
  std::mutex mu;
  torch::Tensor bt;
  int64_t bt_cap = 0;
  torch::Tensor meta;     // [4] int32: [0]=retry_cnt, [1]=bad_flag, [2]=tile_ctr, [3]=pad
  torch::Tensor retry;    // [retry_cap] int32
  int64_t retry_cap = 0;
  int* h_hdr = nullptr;   // pinned host [2] int32

  explicit SplitBeamWorkspace(int device_idx) : dev(device_idx) {}

  ~SplitBeamWorkspace() {
    try {
      if (dev >= 0) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
        if (h_hdr) {
          cudaError_t e = cudaFreeHost(h_hdr);
          if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void)cudaGetLastError();
          h_hdr = nullptr;
        }
        bt.reset();
        meta.reset();
        retry.reset();
      } else if (h_hdr) {
        cudaError_t e = cudaFreeHost(h_hdr);
        if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void)cudaGetLastError();
        h_hdr = nullptr;
      }
    } catch (...) {
      h_hdr = nullptr;
    }
  }

  SplitBeamWorkspace(const SplitBeamWorkspace&) = delete;
  SplitBeamWorkspace& operator=(const SplitBeamWorkspace&) = delete;

  void ensure(int64_t bt_elems, int64_t retry_need, bool need_host_hdr, const torch::Device& tdev) {
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(tdev);
    if (need_host_hdr && !h_hdr) {
      int* ptr = nullptr;
      C10_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), 2 * sizeof(int), cudaHostAllocDefault));
      ptr[0] = 0;
      ptr[1] = 0;
      h_hdr = ptr;
    }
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
};

static std::mutex g_split_mu;
static std::map<int, SplitDevInfo> g_split_dev_info;
static std::map<std::pair<int, const void*>, int> g_split_attr_cache;
static std::map<std::pair<int, uintptr_t>, std::shared_ptr<SplitBeamWorkspace>> g_split_ws;

static SplitDevInfo get_split_dev_info(int dev) {
  std::lock_guard<std::mutex> lk(g_split_mu);
  auto it = g_split_dev_info.find(dev);
  if (it != g_split_dev_info.end() && it->second.valid) return it->second;
  SplitDevInfo di;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.sm_count, cudaDevAttrMultiProcessorCount, dev));
  if (di.smem_per_sm < di.max_smem) di.smem_per_sm = di.max_smem;
  di.valid = true;
  g_split_dev_info[dev] = di;
  return di;
}

static int configure_split_kernel(int dev, const void* kern_ptr, int smem_bytes, int nt) {
  std::lock_guard<std::mutex> lk(g_split_mu);
  auto key = std::make_pair(dev, kern_ptr);
  auto it = g_split_attr_cache.find(key);
  if (it != g_split_attr_cache.end()) return it->second;
  cudaError_t e = cudaFuncSetAttribute(kern_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  if (e == cudaSuccess) {
    e = cudaFuncSetAttribute(kern_ptr, cudaFuncAttributePreferredSharedMemoryCarveout,
                             (int)cudaSharedmemCarveoutMaxShared);
  }
  if (e != cudaSuccess) (void)cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "fitq_split_beam: shared memory setup failed (", cudaGetErrorString(e), ")");
  int active_blks = 1;
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blks, kern_ptr, nt, smem_bytes);
  if (e != cudaSuccess || active_blks < 1) {
    (void)cudaGetLastError();
    active_blks = 1;
  }
  g_split_attr_cache[key] = active_blks;
  return active_blks;
}

static std::shared_ptr<SplitBeamWorkspace> get_split_workspace(int dev, cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(g_split_mu);
  auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
  auto& sp = g_split_ws[key];
  if (!sp) {
    sp = std::make_shared<SplitBeamWorkspace>(dev);
  }
  return sp;
}

static SplitBeamArgs make_split_args(int64_t qmode, int64_t f_bits, int64_t sc, int64_t delta,
                                     const at::Tensor& fv, double centre, double unit, float tmul) {
  static constexpr uint32_t STD_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  static constexpr uint32_t STD_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  torch::Tensor fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                             ? fv
                             : fv.to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* fvp = fv_cpu.data_ptr<int64_t>();
  SplitBeamArgs a{};
  int std_ok = 1;
  for (int i = 0; i < 4; i++) {
    a.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFll);
    a.K1[i] = (uint32_t)(fvp[4 + i] & 0xFFFFFFFFll);
    if (a.K0[i] != STD_K0[i]) std_ok = 0;
    if (qmode != 2 && a.K1[i] != STD_K1[i]) std_ok = 0;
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

template <int QMODE, int KM, int NT, int CAP, int MIN_BLKS, int UNR, bool LDLQ_MODE>
static void dispatch_split_one(
    int dev, cudaStream_t stream, const SplitDevInfo& di, const torch::Device& tdev,
    SplitBeamWorkspace& ws,
    const float* Xp, const float* bw_p, const float* comp_p, const float* srow_p,
    int B, int n, int K, int out_dim, const SplitBeamArgs& a,
    int64_t* states_p, float* bq_p, float* diff_p, int* status_acc_p) {
  constexpr int smem = SplitLay<KM, NT, CAP>::total;
  auto kern = fitq_split_beam_kernel<QMODE, KM, NT, CAP, MIN_BLKS, UNR, LDLQ_MODE>;
  const int active_blks = configure_split_kernel(dev, reinterpret_cast<const void*>(kern), smem, NT);
  const int nres = max(1, di.sm_count * active_blks);
  const bool persistent = (B > nres);
  const int grid = persistent ? nres : B;

  ws.ensure((int64_t)grid * (int64_t)n * (int64_t)K,
            LDLQ_MODE ? 0 : (int64_t)B,
            !LDLQ_MODE,
            tdev);
  if constexpr (!LDLQ_MODE) {
    ws.h_hdr[0] = 0;
    ws.h_hdr[1] = 0;
  }

  int* meta_p = ws.meta.data_ptr<int>();
  if (!LDLQ_MODE || persistent) {
    C10_CUDA_CHECK(cudaMemsetAsync(meta_p, 0, 3 * sizeof(int), stream));
  }
  SplitKernelIO io{};
  io.X = Xp;
  io.b_w = bw_p;
  io.comp = comp_p;
  io.srow = srow_p;
  io.bt_pool = reinterpret_cast<uint32_t*>(ws.bt.data_ptr<int>());
  io.states_out = states_p;
  io.b_q_out = bq_p;
  io.diff_out = diff_p;
  io.tile_ctr = meta_p + 2;
  io.hdr = LDLQ_MODE ? status_acc_p : meta_p;
  io.retry_idx = LDLQ_MODE ? nullptr : ws.retry.data_ptr<int>();
  io.B = B;
  io.n = n;
  io.K = K;
  io.out_dim = out_dim;
  io.persistent = persistent ? 1 : 0;

  kern<<<grid, NT, smem, stream>>>(a, io);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#include "split_fast.cuh"

template <int QMODE, bool BIMODAL, bool LDLQ_MODE>
static void dispatch_split_fast_one(
    int dev, cudaStream_t stream, const SplitDevInfo& di, const torch::Device& tdev,
    SplitBeamWorkspace& ws,
    const float* Xp, const float* bw_p, const float* comp_p, const float* srow_p,
    int B, int K, int out_dim, const SplitBeamArgs& a,
    int64_t* states_p, float* bq_p, float* diff_p, int* status_acc_p) {
  constexpr int HT_N = (QMODE == 2) ? 1536 : 1408;
  constexpr int BUF_UNIQ = 4480;
  constexpr int NT = 320;
  constexpr int NSP = 8;
  constexpr int MIN_BLKS = 3;
  using L = split_fast::LaySplitFast<QMODE, HT_N, BUF_UNIQ, NT>;
  constexpr int smem = L::total;
  auto kern = split_fast::split_fast_kern<QMODE, BIMODAL, LDLQ_MODE, HT_N, BUF_UNIQ, NT, NSP, MIN_BLKS>;
  const int active_blks = configure_split_kernel(dev, reinterpret_cast<const void*>(kern), smem, NT);
  const int nres = max(1, di.sm_count * active_blks);
  const bool persistent = (B > nres);
  const int grid = persistent ? nres : B;

  const int64_t per_blk = L::pool_words_per_blk(K);
  ws.ensure((int64_t)grid * per_blk,
            LDLQ_MODE ? 0 : (int64_t)B,
            !LDLQ_MODE,
            tdev);
  if constexpr (!LDLQ_MODE) {
    ws.h_hdr[0] = 0;
    ws.h_hdr[1] = 0;
  }

  int* meta_p = ws.meta.data_ptr<int>();
  if (!LDLQ_MODE || persistent) {
    C10_CUDA_CHECK(cudaMemsetAsync(meta_p, 0, 3 * sizeof(int), stream));
  }

  SplitBeamArgs a_fast = a;
  a_fast.tmul = 1.25f;
  split_fast::SplitFastIO io{};
  io.x_in = Xp;
  io.b_w = bw_p;
  io.comp = comp_p;
  io.srow = srow_p;
  io.b_q_out = bq_p;
  io.diff_out = diff_p;
  io.states_out = states_p;
  io.status_acc = status_acc_p;
  io.meta = meta_p;
  io.tile_ctr = meta_p + 2;
  io.retry = LDLQ_MODE ? nullptr : ws.retry.data_ptr<int>();
  io.pool = reinterpret_cast<uint32_t*>(ws.bt.data_ptr<int>());
  io.B = B;
  io.K = K;
  io.out_dim = out_dim;
  io.persistent = persistent ? 1 : 0;

  kern<<<grid, NT, smem, stream>>>(a_fast, io);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int QMODE, bool LDLQ_MODE>
static void dispatch_split_qmode(
    int dev, cudaStream_t stream, const SplitDevInfo& di, const torch::Device& tdev,
    SplitBeamWorkspace& ws,
    const float* Xp, const float* bw_p, const float* comp_p, const float* srow_p,
    int B, int n, int K, int out_dim, const SplitBeamArgs& a,
    int64_t* states_p, float* bq_p, float* diff_p, int* status_acc_p, bool tuned) {
  if (tuned && n == 64 && K <= 2048 && a.f_bits <= 1) {
    if (a.f_bits == 1 && a.delta > 0) {
      dispatch_split_fast_one<QMODE, true, LDLQ_MODE>(
          dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, K, out_dim, a,
          states_p, bq_p, diff_p, status_acc_p);
    } else {
      dispatch_split_fast_one<QMODE, false, LDLQ_MODE>(
          dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, K, out_dim, a,
          states_p, bq_p, diff_p, status_acc_p);
    }
    return;
  }
  if (K <= 1024) {
    if (B <= di.sm_count) {
      dispatch_split_one<QMODE, 1024, 1024, 96, 1, 2, LDLQ_MODE>(
          dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, n, K, out_dim, a,
          states_p, bq_p, diff_p, status_acc_p);
    } else {
      dispatch_split_one<QMODE, 1024, 512, 128, 2, 2, LDLQ_MODE>(
          dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, n, K, out_dim, a,
          states_p, bq_p, diff_p, status_acc_p);
    }
  } else {
    dispatch_split_one<QMODE, 2048, 1024, 96, 1, 2, LDLQ_MODE>(
        dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, n, K, out_dim, a,
        states_p, bq_p, diff_p, status_acc_p);
  }
}

template <bool LDLQ_MODE>
static bool launch_split_best(
    int dev, cudaStream_t stream, const torch::Device& tdev,
    SplitBeamWorkspace& ws,
    const float* Xp, const float* bw_p, const float* comp_p, const float* srow_p,
    int B, int n, int K, int out_dim, int64_t qmode, int64_t f_bits, int64_t sc, int64_t delta,
    const at::Tensor& fv, double centre, double unit,
    int64_t* states_p, float* bq_p, float* diff_p, int* status_acc_p, bool tuned) {
  SplitBeamArgs a = make_split_args(qmode, f_bits, sc, delta, fv, centre, unit, 1.30f);
  if (!a.is_std_fv) return false;
  const SplitDevInfo di = get_split_dev_info(dev);
  if (qmode == 2) {
    dispatch_split_qmode<2, LDLQ_MODE>(
        dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, n, K, out_dim, a,
        states_p, bq_p, diff_p, status_acc_p, tuned);
  } else {
    dispatch_split_qmode<3, LDLQ_MODE>(
        dev, stream, di, tdev, ws, Xp, bw_p, comp_p, srow_p, B, n, K, out_dim, a,
        states_p, bq_p, diff_p, status_acc_p, tuned);
  }
  return true;
}

}  // namespace

std::vector<at::Tensor> fitq_split_encode_tiles(
    at::Tensor X,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    at::Tensor fv,
    double centre,
    double unit, bool tuned) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
              "fitq_split_encode_tiles: X must be a non-empty CUDA float32 [B, n, 4]");
  TORCH_CHECK(X.size(0) <= std::numeric_limits<int>::max() / 256,
              "fitq_split_encode_tiles: batch size B exceeds int32 range");
  TORCH_CHECK(X.size(1) == 64,
              "fitq_split_encode_tiles: n must be 64");
  const int B = static_cast<int>(X.size(0));
  const int n = static_cast<int>(X.size(1));
  TORCH_CHECK(qmode == 2 || qmode == 3, "fitq_split_encode_tiles: qmode must be 2 (Q2) or 3 (Q3)");
  TORCH_CHECK(f_bits >= 0 && f_bits <= 1, "fitq_split_encode_tiles: f_bits must be in 0..1");
  TORCH_CHECK(sc == 1 && delta == (f_bits == 0 ? 0 : (qmode == 2 ? 6 : 8)), "fitq_split_encode_tiles: invalid sc or delta");
  TORCH_CHECK(std::isfinite(float(centre)) && std::isfinite(float(unit)) && float(unit) > 0.0f,
              "fitq_split_encode_tiles: centre must be finite and unit must be finite and > 0");
  TORCH_CHECK(K >= 1 && K <= 2048, "fitq_split_encode_tiles: K must be in 1..2048");
  TORCH_CHECK(fv.numel() == 8 && fv.dtype() == torch::kInt64
                  && (fv.is_cpu() || (fv.is_cuda() && fv.device() == X.device())),
              "fitq_split_encode_tiles: fv must hold 8 int64 constants on CPU or X's device");

  const at::cuda::OptionalCUDAGuard device_guard(X.device());
  const int dev = X.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  auto Xc = X.is_contiguous() ? X : X.contiguous();
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
  auto states = torch::empty({B, n}, opts_i64);

  auto ws = get_split_workspace(dev, stream);
  std::lock_guard<std::mutex> ws_lock(ws->mu);
  if (!launch_split_best<false>(
          dev, stream, X.device(), *ws, Xc.data_ptr<float>(), nullptr, nullptr, nullptr,
          B, n, static_cast<int>(K), 0, qmode, f_bits, sc, delta, fv, centre, unit,
          states.data_ptr<int64_t>(), nullptr, nullptr, nullptr, tuned)) {
    return {states, torch::arange(B, opts_i32)};
  }

  C10_CUDA_CHECK(cudaMemcpyAsync(
      ws->h_hdr, ws->meta.data_ptr<int>(), 2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  const int retry_cnt = ws->h_hdr[0];
  const int bad_flag = ws->h_hdr[1];
  TORCH_CHECK(bad_flag == 0, "FITQ split encoder: non-finite targets");
  TORCH_CHECK(retry_cnt >= 0 && retry_cnt <= B,
              "FITQ split encoder: invalid retry count ", retry_cnt, " for batch size ", B);
  if (retry_cnt == 0) {
    return {states, torch::empty({0}, opts_i32)};
  }
  return {states, ws->retry.narrow(0, 0, retry_cnt).clone()};
}

void fitq_split_encode_ldlq_block(
    at::Tensor b_w,
    at::Tensor comp,
    at::Tensor srow,
    at::Tensor b_q_out,
    at::Tensor diff_out,
    at::Tensor states_out,
    at::Tensor status_acc,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    at::Tensor fv,
    double centre,
    double unit, bool tuned) {
  TORCH_CHECK(b_w.is_cuda() && b_w.dtype() == torch::kFloat32 && b_w.dim() == 2
                  && b_w.size(0) == 16 && b_w.size(1) > 0 && (b_w.size(1) % 16) == 0,
              "fitq_split_encode_ldlq_block: b_w must be non-empty CUDA float32 [16, out] with out%16==0");
  TORCH_CHECK(b_w.size(1) <= std::numeric_limits<int>::max() / 16,
              "fitq_split_encode_ldlq_block: out_dim exceeds int32 indexing range");
  const int out_dim = static_cast<int>(b_w.size(1));
  const int B = out_dim / 16;
  TORCH_CHECK(comp.is_cuda() && comp.device() == b_w.device() && comp.dtype() == torch::kFloat32
                  && comp.dim() == 2 && comp.size(0) == 16 && comp.size(1) == out_dim,
              "fitq_split_encode_ldlq_block: bad comp");
  TORCH_CHECK(srow.is_cuda() && srow.device() == b_w.device() && srow.dtype() == torch::kFloat32 && srow.numel() == out_dim,
              "fitq_split_encode_ldlq_block: bad srow");
  TORCH_CHECK(b_q_out.is_cuda() && b_q_out.device() == b_w.device() && b_q_out.dtype() == torch::kFloat32
                  && b_q_out.is_contiguous() && b_q_out.dim() == 2 && b_q_out.size(0) == 16 && b_q_out.size(1) == out_dim,
              "fitq_split_encode_ldlq_block: bad b_q_out");
  const bool have_diff = diff_out.numel() > 0;
  if (have_diff) {
    TORCH_CHECK(diff_out.is_cuda() && diff_out.device() == b_w.device() && diff_out.dtype() == torch::kFloat32
                    && diff_out.is_contiguous() && diff_out.dim() == 2 && diff_out.size(0) == 16 && diff_out.size(1) == out_dim,
                "fitq_split_encode_ldlq_block: bad diff_out");
  }
  TORCH_CHECK(states_out.is_cuda() && states_out.device() == b_w.device() && states_out.dtype() == torch::kInt64
                  && states_out.is_contiguous() && states_out.dim() == 2 && states_out.size(0) == B && states_out.size(1) == 64,
              "fitq_split_encode_ldlq_block: states_out must be contiguous CUDA int64 [out/16, 64]");
  TORCH_CHECK(status_acc.is_cuda() && status_acc.device() == b_w.device() && status_acc.dtype() == torch::kInt32
                  && status_acc.is_contiguous() && status_acc.numel() >= 1,
              "fitq_split_encode_ldlq_block: bad status_acc");
  TORCH_CHECK(qmode == 2 || qmode == 3, "fitq_split_encode_ldlq_block: qmode must be 2 (Q2) or 3 (Q3)");
  TORCH_CHECK(K >= 1 && K <= 2048 && f_bits >= 0 && f_bits <= 1,
              "fitq_split_encode_ldlq_block: bad K or f_bits");
  TORCH_CHECK(sc == 1 && delta == (f_bits == 0 ? 0 : (qmode == 2 ? 6 : 8)), "fitq_split_encode_ldlq_block: invalid sc or delta");
  TORCH_CHECK(std::isfinite(float(centre)) && std::isfinite(float(unit)) && float(unit) > 0.0f,
              "fitq_split_encode_ldlq_block: bad centre or unit");
  TORCH_CHECK(fv.numel() == 8 && fv.dtype() == torch::kInt64
                  && (fv.is_cpu() || (fv.is_cuda() && fv.device() == b_w.device())),
              "fitq_split_encode_ldlq_block: bad fv");

  const at::cuda::OptionalCUDAGuard device_guard(b_w.device());
  const int dev = b_w.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  auto bw_c = b_w.is_contiguous() ? b_w : b_w.contiguous();
  auto comp_c = comp.is_contiguous() ? comp : comp.contiguous();
  auto srow_c = srow.is_contiguous() ? srow : srow.contiguous();

  auto ws = get_split_workspace(dev, stream);
  std::lock_guard<std::mutex> ws_lock(ws->mu);
  if (!launch_split_best<true>(
          dev, stream, b_w.device(), *ws, nullptr, bw_c.data_ptr<float>(), comp_c.data_ptr<float>(), srow_c.data_ptr<float>(),
          B, 64, static_cast<int>(K), out_dim, qmode, f_bits, sc, delta, fv, centre, unit,
          states_out.data_ptr<int64_t>(), b_q_out.data_ptr<float>(),
          have_diff ? diff_out.data_ptr<float>() : nullptr,
          status_acc.data_ptr<int>(), tuned)) {
    status_acc.bitwise_or_(2);
  }
}

void fitq_split_clear_workspace() {
  std::map<std::pair<int, uintptr_t>, std::shared_ptr<SplitBeamWorkspace>> old;
  {
    std::lock_guard<std::mutex> lk(g_split_mu);
    old.swap(g_split_ws);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode_tiles", &fitq_split_encode_tiles);
  m.def("encode_ldlq_block", &fitq_split_encode_ldlq_block);
  m.def("clear_workspace", &fitq_split_clear_workspace);
}
