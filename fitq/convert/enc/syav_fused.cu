// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
// Multi-arch (sm_80+) fused 2-pass beam Viterbi encoder for FITQ 1.0 low-bit SyAv codes
// (t2: kS=8, t2p5: kS=10, t3: kS=12; L=32, V=4, phase period 4, shared K_T2 constant table).
//
// Strictly bit-identical (0 ULP, identical tie-break order) to pmfast32.cu / pm_viterbi.cu:
//   - Fuses both tail-biting passes asynchronously on one CUDA stream (zero host cudaStreamSynchronize):
//     Pass 1 with exact free-start step t=0 and L2-resident anc[K] ping-pong overlap propagation (zero
//     Pass-1 backtrack writes); Pass 2 with exact start=end=overlap, fused deterministic closure on the
//     trailing 1-symbol steps, and optional fused fp32 decode output.
//   - Buckets beam states by the low (16 - kS) group bits with fine M-tier sub-ordering (16 tiers for t3,
//     8 tiers for t2p5) so runs share byte-0+1 evaluation and prune via directed-rounding FMA lower bounds
//     before touching lanes 2+3, with warp-aggregated hit emission.
//   - Predicts pruning thresholds via parallel 1D 64-bin histogram convolutions and selects top-K survivors
//     via exact 256-bin histogram refinement + single-warp bitonic sort.
//   - Tiles with |x| > 1e15 or rare non-convergent search are handled on-stream by syav_retry_kern using
//     exact 256-bin radix selection; non-finite targets report status = -999999 and non-standard fv
//     reports status = 1 (zero silent fallback).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace {

#define QINF __int_as_float(0x7f800000)
#define FULL 0xFFFFFFFFu

constexpr int NBIN = 256;
constexpr int NPB = 64;
constexpr int NMAX = 64;
constexpr float X_LIMIT = 1e15f;
constexpr uint32_t STD_M1 = 0x87878787u;
constexpr uint32_t STD_K0[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};

static __device__ __constant__ uint32_t c_rcp[33] = {
    0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192, 7282, 6554, 5958,
    5462, 5042, 4682, 4370, 4096, 3856, 3641, 3450, 3277, 3121, 2979, 2850,
    2731, 2622, 2521, 2428, 2341, 2260, 2185, 2115, 2048
};

// Precomputed FITQ 1.0 SyAv byte-0 (100 distinct values, weights sum to 256) and byte-1..3 (200 distinct values,
// weights sum to 256) tables for STD_K0 / STD_M1. Identical across all 4 phases because all K_T2[ph] are odd.
static __device__ const uint8_t c_q0_val[100] = {
    0, 8, 16, 18, 24, 26, 32, 34, 36, 40, 42, 44, 48, 50, 52, 54, 56, 58, 60, 62,
    64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102,
    104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 142,
    144, 146, 148, 150, 152, 154, 156, 158, 160, 162, 164, 166, 168, 170, 172, 174, 176, 178, 180, 182,
    184, 186, 188, 190, 192, 194, 196, 198, 202, 204, 206, 210, 212, 214, 220, 222, 228, 230, 238, 246,
};
static __device__ const uint8_t c_q0_w[100] = {
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4,
    2, 2, 2, 4, 2, 2, 2, 4, 4, 2, 2, 4, 4, 2, 2, 4, 4, 4, 2, 4, 4, 4, 2, 4, 4,
    4, 4, 2, 4, 4, 4, 2, 4, 4, 4, 2, 2, 4, 4, 2, 2, 4, 4, 2, 2, 2, 4, 2, 2, 2,
    4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
};
static __device__ const uint8_t c_q1_val[200] = {
    0, 8, 9, 16, 17, 18, 24, 25, 26, 27, 32, 33, 34, 35, 36, 40, 41, 42, 43, 44,
    45, 48, 49, 50, 51, 52, 53, 54, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
    88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107,
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
    128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147,
    148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167,
    168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
    188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 201, 202, 203, 204, 205, 206, 207, 210,
    211, 212, 213, 214, 215, 219, 220, 221, 222, 223, 228, 229, 230, 231, 237, 238, 239, 246, 247, 255,
};
static __device__ const uint8_t c_q1_w[200] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1,
    1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1,
    1, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1,
    1, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 1,
    1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1,
    1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
};
static __device__ const uint8_t c_sym_idx[4][256] = {
    {0, 75, 92, 49, 68, 23, 42, 3, 16, 97, 58, 77, 32, 51, 8, 25, 44, 67, 86, 41, 60, 15, 34, 53, 9, 93, 50, 69, 24, 43, 62, 17, 36, 59, 78, 33, 52, 71, 26, 45, 4, 87, 42, 61, 80, 35, 54, 10, 28, 51, 70, 88, 44, 63, 18, 37, 1, 79, 94, 53, 72, 27, 46, 5, 20, 98, 62, 81, 36, 55, 11, 29, 48, 71, 89, 45, 64, 19, 38, 57, 12, 95, 54, 73, 28, 47, 66, 21, 40, 63, 82, 37, 56, 75, 30, 49, 6, 90, 46, 65, 84, 39, 58, 13, 32, 55, 74, 91, 48, 67, 22, 41, 2, 83, 96, 57, 76, 31, 50, 7, 24, 99, 66, 85, 40, 59, 14, 33, 0, 75, 92, 49, 68, 23, 42, 3, 16, 97, 58, 77, 32, 51, 8, 25, 44, 67, 86, 41, 60, 15, 34, 53, 9, 93, 50, 69, 24, 43, 62, 17, 36, 59, 78, 33, 52, 71, 26, 45, 4, 87, 42, 61, 80, 35, 54, 10, 28, 51, 70, 88, 44, 63, 18, 37, 1, 79, 94, 53, 72, 27, 46, 5, 20, 98, 62, 81, 36, 55, 11, 29, 48, 71, 89, 45, 64, 19, 38, 57, 12, 95, 54, 73, 28, 47, 66, 21, 40, 63, 82, 37, 56, 75, 30, 49, 6, 90, 46, 65, 84, 39, 58, 13, 32, 55, 74, 91, 48, 67, 22, 41, 2, 83, 96, 57, 76, 31, 50, 7, 24, 99, 66, 85, 40, 59, 14, 33},
    {0, 3, 8, 15, 24, 33, 42, 51, 1, 5, 11, 19, 28, 37, 46, 55, 2, 7, 14, 23, 32, 41, 50, 59, 4, 10, 18, 27, 36, 45, 54, 63, 6, 13, 22, 31, 40, 49, 58, 67, 9, 17, 26, 35, 44, 53, 62, 71, 12, 21, 30, 39, 48, 57, 66, 75, 16, 25, 34, 43, 52, 61, 70, 79, 20, 29, 38, 47, 56, 65, 74, 83, 24, 33, 42, 51, 60, 69, 78, 87, 28, 37, 46, 55, 64, 73, 82, 90, 32, 41, 50, 59, 68, 77, 86, 93, 36, 45, 54, 63, 72, 81, 89, 95, 40, 49, 58, 67, 76, 85, 92, 97, 44, 53, 62, 71, 80, 88, 94, 98, 48, 57, 66, 75, 84, 91, 96, 99, 0, 3, 8, 15, 24, 33, 42, 51, 1, 5, 11, 19, 28, 37, 46, 55, 2, 7, 14, 23, 32, 41, 50, 59, 4, 10, 18, 27, 36, 45, 54, 63, 6, 13, 22, 31, 40, 49, 58, 67, 9, 17, 26, 35, 44, 53, 62, 71, 12, 21, 30, 39, 48, 57, 66, 75, 16, 25, 34, 43, 52, 61, 70, 79, 20, 29, 38, 47, 56, 65, 74, 83, 24, 33, 42, 51, 60, 69, 78, 87, 28, 37, 46, 55, 64, 73, 82, 90, 32, 41, 50, 59, 68, 77, 86, 93, 36, 45, 54, 63, 72, 81, 89, 95, 40, 49, 58, 67, 76, 85, 92, 97, 44, 53, 62, 71, 80, 88, 94, 98, 48, 57, 66, 75, 84, 91, 96, 99},
    {0, 21, 54, 23, 56, 88, 58, 90, 1, 25, 58, 27, 60, 91, 62, 93, 2, 29, 62, 31, 64, 33, 66, 95, 4, 33, 66, 35, 68, 37, 70, 97, 6, 37, 8, 39, 72, 41, 74, 98, 9, 41, 11, 43, 76, 45, 78, 99, 12, 45, 14, 47, 80, 49, 82, 51, 16, 49, 18, 51, 84, 53, 86, 55, 20, 53, 22, 55, 24, 57, 89, 59, 24, 57, 26, 59, 28, 61, 92, 63, 28, 3, 30, 63, 32, 65, 94, 67, 32, 5, 34, 67, 36, 69, 96, 71, 36, 7, 38, 71, 40, 73, 42, 75, 40, 10, 42, 75, 44, 77, 46, 79, 44, 13, 46, 15, 48, 81, 50, 83, 48, 17, 50, 19, 52, 85, 54, 87, 0, 21, 54, 23, 56, 88, 58, 90, 1, 25, 58, 27, 60, 91, 62, 93, 2, 29, 62, 31, 64, 33, 66, 95, 4, 33, 66, 35, 68, 37, 70, 97, 6, 37, 8, 39, 72, 41, 74, 98, 9, 41, 11, 43, 76, 45, 78, 99, 12, 45, 14, 47, 80, 49, 82, 51, 16, 49, 18, 51, 84, 53, 86, 55, 20, 53, 22, 55, 24, 57, 89, 59, 24, 57, 26, 59, 28, 61, 92, 63, 28, 3, 30, 63, 32, 65, 94, 67, 32, 5, 34, 67, 36, 69, 96, 71, 36, 7, 38, 71, 40, 73, 42, 75, 40, 10, 42, 75, 44, 77, 46, 79, 44, 13, 46, 15, 48, 81, 50, 83, 48, 17, 50, 19, 52, 85, 54, 87},
    {0, 85, 50, 83, 48, 13, 46, 75, 40, 73, 38, 71, 36, 5, 94, 63, 28, 61, 26, 59, 24, 53, 86, 51, 16, 49, 14, 99, 76, 41, 74, 39, 6, 37, 66, 95, 64, 29, 62, 27, 1, 88, 54, 87, 52, 17, 50, 15, 44, 77, 42, 75, 40, 7, 96, 67, 32, 65, 30, 63, 28, 57, 89, 55, 20, 53, 18, 51, 80, 45, 78, 43, 9, 41, 8, 97, 68, 33, 66, 31, 2, 91, 58, 90, 56, 21, 54, 19, 48, 81, 46, 79, 44, 10, 42, 71, 36, 69, 34, 67, 32, 3, 92, 59, 24, 57, 22, 55, 84, 49, 82, 47, 12, 45, 11, 98, 72, 37, 70, 35, 4, 33, 62, 93, 60, 25, 58, 23, 0, 85, 50, 83, 48, 13, 46, 75, 40, 73, 38, 71, 36, 5, 94, 63, 28, 61, 26, 59, 24, 53, 86, 51, 16, 49, 14, 99, 76, 41, 74, 39, 6, 37, 66, 95, 64, 29, 62, 27, 1, 88, 54, 87, 52, 17, 50, 15, 44, 77, 42, 75, 40, 7, 96, 67, 32, 65, 30, 63, 28, 57, 89, 55, 20, 53, 18, 51, 80, 45, 78, 43, 9, 41, 8, 97, 68, 33, 66, 31, 2, 91, 58, 90, 56, 21, 54, 19, 48, 81, 46, 79, 44, 10, 42, 71, 36, 69, 34, 67, 32, 3, 92, 59, 24, 57, 22, 55, 84, 49, 82, 47, 12, 45, 11, 98, 72, 37, 70, 35, 4, 33, 62, 93, 60, 25, 58, 23},
};
static __device__ const uint8_t c_sym_rank[4][256] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 2, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 1, 2, 1, 1, 3, 1, 1, 1, 2, 1, 2, 3, 1, 1, 3, 2, 1, 2, 1, 1, 1, 3, 1, 1, 2, 1, 1, 1, 3, 1, 3, 2, 1, 1, 2, 3, 1, 3, 1, 1, 1, 2, 1, 1, 3, 1, 3, 1, 2, 1, 2, 3, 1, 3, 1, 3, 1, 3, 1, 1, 3, 1, 1, 1, 3, 1, 3, 3, 1, 1, 3, 3, 1, 3, 1, 1, 1, 3, 1, 1, 3, 1, 3, 1, 3, 1, 3, 3, 1, 3},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 2, 2, 1, 1, 3, 3, 1, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 1, 2, 1, 3, 1, 3, 1, 2, 1, 2, 1, 3, 1, 3, 2, 2, 1, 2, 3, 3, 1, 3, 2, 1, 1, 2, 3, 1, 1, 3, 2, 1, 1, 2, 3, 1, 1, 3, 2, 1, 1, 2, 3, 1, 1, 3, 2, 1, 2, 2, 3, 1, 3, 3, 2, 1, 2, 1, 3, 1, 3, 1, 2, 1, 2, 1, 3, 1, 3, 1, 1, 1, 3, 1},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1, 2, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 3, 1, 2, 1, 2, 3, 3, 1, 1, 2, 2, 1, 1, 3, 3, 2, 1, 2, 1, 3, 1, 3, 1, 2, 1, 1, 1, 3, 1, 1, 1, 2, 3, 1, 1, 1, 2, 1, 1, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 3, 3, 1, 1, 3, 3, 1, 1, 3, 3, 3, 1, 3, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 3, 1, 1, 1, 3, 1},
};

struct SyAvFusedArgs {
  uint32_t K0[4];
  uint32_t M1;
  float K256;
  float u256;
  float centre;
  float unit;
  float tmul;
  int is_std_fv;
};

struct KernelIO {
  const float* X;
  uint32_t* bt_pool;
  int64_t* states_out;
  float* dec_out;          // optional fp32 decoded output (scaled when s_row != nullptr)
  float* diff_out;         // optional contiguous [B, 16, 16] fp32 diff = __fsub_rn(X_raw, dec_out)
  const float* s_row;      // optional [B*16] fp32 per-row scales (row-major 16x16 LDLQ mode when != nullptr)
  int* status_out;         // optional [B] int32 per-tile status (nullptr when status_acc-only)
  int* status_acc;         // optional [1] int32 device accumulator (bit 0: non-finite, bit 1: error, bit 2: non-std fv)
  int* tile_ctr;
  int* retry_ctr;
  int* hdr;                // [0] = number of tiles queued for on-stream syav_retry_kern
  int* retry_idx;          // their tile indices
  int64_t x_row_stride;    // row stride of X in elements when s_row != nullptr
  int64_t dec_row_stride;  // row stride of dec_out in elements when s_row != nullptr
  int B, n, K, persistent;
};

__device__ __forceinline__ void record_tile_status(const KernelIO& io, int b, int code) {
  if (io.status_out) io.status_out[b] = code;
  if (io.status_acc && code != 0) {
    atomicOr(io.status_acc, (code == -999999) ? 1 : ((code > 0) ? 4 : 2));
  }
}

__device__ __forceinline__ float load_tile_elem(const KernelIO& io, int b, int i) {
  if (!io.s_row) {
    return io.X[(size_t)b * (size_t)(io.n * 4) + (size_t)i];
  }
  const int r_loc = i >> 4;
  const int c_loc = i & 15;
  const int64_t grow = (int64_t)b * 16 + r_loc;
  const float xr = io.X[grow * io.x_row_stride + c_loc];
  const float sv = io.s_row[grow];
  return __fdiv_rn(xr, sv);
}

__device__ __forceinline__ void store_step_dec_diff(
    const KernelIO& io, int b, int t, float dq0, float dq1, float dq2, float dq3) {
  if (!io.dec_out && !io.diff_out) return;
  if (!io.s_row) {
    if (io.dec_out) {
      const size_t out_off = (size_t)b * (size_t)io.n + (size_t)t;
      reinterpret_cast<float4*>(io.dec_out)[out_off] = make_float4(dq0, dq1, dq2, dq3);
    }
    return;
  }
  const int r_loc = t >> 2;
  const int c_base = (t & 3) << 2;
  const int64_t grow = (int64_t)b * 16 + r_loc;
  const float sv = io.s_row[grow];
  const float s0 = __fmul_rn(dq0, sv);
  const float s1 = __fmul_rn(dq1, sv);
  const float s2 = __fmul_rn(dq2, sv);
  const float s3 = __fmul_rn(dq3, sv);
  if (io.dec_out) {
    float* const dp = io.dec_out + grow * io.dec_row_stride + c_base;
    if (((io.dec_row_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u)) {
      *reinterpret_cast<float4*>(dp) = make_float4(s0, s1, s2, s3);
    } else {
      dp[0] = s0; dp[1] = s1; dp[2] = s2; dp[3] = s3;
    }
  }
  if (io.diff_out) {
    const float* const xp = io.X + grow * io.x_row_stride + c_base;
    float4 xr;
    if (((io.x_row_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u)) {
      xr = *reinterpret_cast<const float4*>(xp);
    } else {
      xr = make_float4(xp[0], xp[1], xp[2], xp[3]);
    }
    const size_t out_off = (size_t)b * (size_t)io.n + (size_t)t;
    reinterpret_cast<float4*>(io.diff_out)[out_off] = make_float4(
        __fsub_rn(xr.x, s0), __fsub_rn(xr.y, s1), __fsub_rn(xr.z, s2), __fsub_rn(xr.w, s3));
  }
}

struct alignas(16) Fixed {
  float e0s[256];               // 1024 B: sorted lane-0 exact error e0(ro[pos])
  float e0lb_chunk[128];        //  512 B: chunk lower bound for eval_hits
  int hist[NBIN];               // 1024 B: histogram / predict_T H0..H3 & Q
  uint8_t ro[256];              //  256 B: sorted byte-0 residues
  unsigned long long wbest[32]; //  256 B: warp reduction scratch (up to 32 warps)
  uint32_t dm_u[4];             //   16 B: atomicMin targets for dm1..dm3
  int cl_off[20];               //   80 B: t3 cl-bin start/end offsets in perm[] (17 used, 16-byte aligned)
  float dm1, dm2, dm3, em0;
  float emin0123, Mmin, T, D;
  float base, T_lo, T_hi, rho;
  float cal;
  int Kcur, cnt, next, ndrop;
  int eb, prev_acc, ecur, flag;
  int m_eb, nsup, besti, o_state;
  int fail, tile_b, bad_nf, pad0;
  float Mspan;
  unsigned umax_sel;
  unsigned umin, umax, umin_sel, ub;
  unsigned long long cut;
};

static_assert((sizeof(Fixed) & 15) == 0, "Fixed must be 16-byte aligned");

extern __shared__ __align__(16) unsigned char g_smem[];

template <int KS, int KM, int BUF_V, int NT, int CAP, int HS>
struct Lay {
  static constexpr int LG = 32 - KS;
  static constexpr int LB = LG - KS;
  static constexpr uint32_t MASK_G = (1u << LG) - 1u;
  static constexpr uint32_t MASK_B = (1u << LB) - 1u;
  static constexpr uint32_t SYM_MASK = (1u << KS) - 1u;
  static constexpr int H_BITS = KS - 8;
  static constexpr int N_HI_SYM = 1 << H_BITS;
  static constexpr int R_PER_CH = 32 >> H_BITS;
  static constexpr int N_CH = 256 / R_PER_CH;
  static constexpr int CL_BITS = 16 - KS;
  static constexpr uint32_t CL_MASK = (1u << CL_BITS) - 1u;
  static constexpr int N_CL = 1 << CL_BITS;
  // Fine M-tier sub-bucketing inside each cl run (keeps same cl adjacent, orders states low-M to high-M):
  //   t2 (N_CL=256): 0 tier bits (256 bins)
  //   t2p5 (N_CL=64): 3 tier bits (512 bins, 8 fine M-tiers)
  //   t3 (N_CL=16): 4 tier bits (256 bins, 16 fine M-tiers)
  static constexpr int TIER_BITS = (KS == 12) ? 4 : ((KS == 10) ? 3 : 0);
  static constexpr int N_TIERS = 1 << TIER_BITS;
  static constexpr int N_PERM_BINS = N_CL << TIER_BITS;
  static constexpr int NW = NT / 32;
  static constexpr int BUF = BUF_V;
  static constexpr int HB = (KM == 128) ? 7 : (KM == 512) ? 9 : (KM == 1024) ? 10 : 11;
  static constexpr int HHB = (HS == 512) ? 9 : (HS == 1024) ? 10 : (HS == 2048) ? 11 : 12;
  static constexpr int RMAX = (BUF + NT - 1) / NT;
  static constexpr int RB = (KM + NT - 1) / NT;
  using sym_t = typename std::conditional<(KS == 8), uint8_t, uint16_t>::type;

  static constexpr int up(int o) { return (o + 15) & ~15; }
  static constexpr int head_bytes = (KM * 4 > BUF * 2) ? (KM * 4) : (BUF * 2);

  static constexpr int o_xs = (int)sizeof(Fixed);
  static constexpr int o_bG = up(o_xs + NMAX * 16);
  static constexpr int o_bM = up(o_bG + KM * 4);
  static constexpr int o_buf = up(o_bM + KM * 4);
  static constexpr int o_head = up(o_buf + BUF * 8);
  static constexpr int o_ring = up(o_head + head_bytes);
  static constexpr int o_perm = up(o_ring + KM * 2);
  static constexpr int o_lst_e_min = up(o_perm + KM * 2);
  static constexpr int o_lst_e_sel = up(o_head + BUF * 4);
  static constexpr int o_lst_e = (o_lst_e_min > o_lst_e_sel) ? o_lst_e_min : o_lst_e_sel;
  static constexpr int o_lst_s = o_lst_e + NW * CAP * 4;
  static constexpr int u_eval = up(o_lst_s + NW * CAP * (int)sizeof(sym_t));
  static constexpr int u_hhead = up(o_lst_e + HS * 4);
  static constexpr int total = (u_eval > u_hhead) ? u_eval : u_hhead;
  static_assert(o_ring - o_head >= BUF * 2, "head must fit BUF u16s for dedup nxt");
  static_assert(o_lst_e - o_head >= BUF * 4, "head+ring+perm must fit BUF u32s for select_beam sel_u");
  static_assert(total - o_lst_e >= 512 * 4, "lst_e region must fit 512-bin ccur / predict_T scratch");

  static __device__ __forceinline__ Fixed* F() { return reinterpret_cast<Fixed*>(g_smem); }
  static __device__ __forceinline__ float* xs() { return reinterpret_cast<float*>(g_smem + o_xs); }
  static __device__ __forceinline__ uint32_t* bG() { return reinterpret_cast<uint32_t*>(g_smem + o_bG); }
  static __device__ __forceinline__ float* bM() { return reinterpret_cast<float*>(g_smem + o_bM); }
  static __device__ __forceinline__ unsigned long long* buf() { return reinterpret_cast<unsigned long long*>(g_smem + o_buf); }
  static __device__ __forceinline__ int* head() { return reinterpret_cast<int*>(g_smem + o_head); }
  static __device__ __forceinline__ uint16_t* ring() { return reinterpret_cast<uint16_t*>(g_smem + o_ring); }
  static __device__ __forceinline__ uint16_t* perm() { return reinterpret_cast<uint16_t*>(g_smem + o_perm); }
  static __device__ __forceinline__ float* lst_e() { return reinterpret_cast<float*>(g_smem + o_lst_e); }
  static __device__ __forceinline__ sym_t* lst_s() { return reinterpret_cast<sym_t*>(g_smem + o_lst_s); }
  static __device__ __forceinline__ int* ccur() { return reinterpret_cast<int*>(g_smem + o_lst_e); }
  static __device__ __forceinline__ int* hhead() { return reinterpret_cast<int*>(g_smem + o_lst_e); }
  static __device__ __forceinline__ uint16_t* nxt() { return reinterpret_cast<uint16_t*>(g_smem + o_head); }

  static __device__ __forceinline__ uint32_t hit_u(uint32_t low) {
    return ((bG()[low >> KS] & MASK_B) << KS) | (low & SYM_MASK);
  }
};

// Exact FITQ 1.0 SyAv word & 0-ULP pm_viterbi / pmfast32 fp32 FMA error chain.
__device__ __forceinline__ uint32_t syav_word(uint32_t r1, uint32_t M1) {
  return (r1 & M1) * 0x11u + r1;
}

template <int v>
__device__ __forceinline__ float t256m(uint32_t r, float K256) {
  return __int_as_float(__byte_perm(r, 0x4B000000u, 0x7404u | (v << 4))) - K256;
}

__device__ __forceinline__ float err01m(uint32_t w, float x0, float x1, float K256, float u256) {
  const float d0 = fmaf(-t256m<0>(w, K256), u256, x0);
  const float e0 = fmaf(d0, d0, 0.0f);
  const float d1 = fmaf(-t256m<1>(w, K256), u256, x1);
  return fmaf(d1, d1, e0);
}

__device__ __forceinline__ float err23m(uint32_t w, float e01, float x2, float x3, float K256, float u256) {
  const float d2 = fmaf(-t256m<2>(w, K256), u256, x2);
  const float e2 = fmaf(d2, d2, e01);
  const float d3 = fmaf(-t256m<3>(w, K256), u256, x3);
  return fmaf(d3, d3, e2);
}

__device__ __forceinline__ float err123m(uint32_t w, float e0, float x1, float x2, float x3, float K256, float u256) {
  const float d1 = fmaf(-t256m<1>(w, K256), u256, x1);
  const float e1 = fmaf(d1, d1, e0);
  return err23m(w, e1, x2, x3, K256, u256);
}

__device__ __forceinline__ float err3m(uint32_t w, float e012, float x3, float K256, float u256) {
  const float d3 = fmaf(-t256m<3>(w, K256), u256, x3);
  return fmaf(d3, d3, e012);
}

__device__ __forceinline__ float err4m(uint32_t w, float x0, float x1, float x2, float x3, float K256, float u256) {
  const float d0 = fmaf(-t256m<0>(w, K256), u256, x0);
  const float e0 = fmaf(d0, d0, 0.0f);
  return err123m(w, e0, x1, x2, x3, K256, u256);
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

template <typename T>
__device__ __forceinline__ void warp_bitonic_sort128(T& a, T& b, T& c, T& d, int lane) {
  warp_bitonic_sort64(a, b, lane);
  warp_bitonic_sort64(c, d, lane);
  T cr = __shfl_sync(FULL, d, 31 - lane);
  T dr = __shfl_sync(FULL, c, 31 - lane);
  {
    const T lo0 = min(a, cr), hi0 = max(a, cr);
    const T lo1 = min(b, dr), hi1 = max(b, dr);
    a = lo0; cr = hi0; b = lo1; dr = hi1;
  }
  {
    const T lo0 = min(a, b), hi0 = max(a, b);
    const T lo1 = min(cr, dr), hi1 = max(cr, dr);
    a = lo0; b = hi0; cr = lo1; dr = hi1;
  }
  #pragma unroll
  for (int j2 = 16; j2 > 0; j2 >>= 1) {
    warp_bitonic_step(a, lane, j2, true);
    warp_bitonic_step(b, lane, j2, true);
    warp_bitonic_step(cr, lane, j2, true);
    warp_bitonic_step(dr, lane, j2, true);
  }
  c = cr;
  d = dr;
}

__device__ __forceinline__ float warp_min(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(FULL, v, off));
  return v;
}

__device__ __forceinline__ void scan_hist256_raw(
    const int* __restrict__ h, int need, int lane, int& out_eb, int& out_prev, int& out_meb) {
  int acc = 0, ebl = NBIN - 1, prev = 0, meb = 0;
  for (int b0 = 0; b0 < NBIN; b0 += 32) {
    const int hv = h[b0 + lane];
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
  out_eb = ebl;
  out_prev = prev;
  out_meb = meb;
}

__device__ __forceinline__ void scan_hist256(Fixed* const F, int need, int lane) {
  int ebl, prev, meb;
  scan_hist256_raw(F->hist, need, lane, ebl, prev, meb);
  if (lane == 0) {
    F->eb = ebl;
    F->prev_acc = prev;
    F->m_eb = meb;
    F->ecur = 0;
  }
}

// Per-step setup: sort the 100 distinct SyAv byte-0 values in warp 0, compute exact dm1/dm2/dm3 over all
// 256 byte values, scatter ro[256] / e0s[256] / e0lb_chunk[], and bucket the beam by (cl << TIER_BITS) | tier.
template <int KS, int KM, int BUF_V, int NT, int CAP, int HS>
__device__ __forceinline__ void prepare_step(
    const SyAvFusedArgs& a, int Kcur, bool free0, int ph, const float* __restrict__ xt) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float x0 = xt[0], x1 = xt[1], x2 = xt[2], x3 = xt[3];

  int* const ccur = L::ccur();
  for (int i = tid; i < L::N_PERM_BINS; i += NT) ccur[i] = 0;
  if (tid < 3) F->dm_u[tid] = 0x7F800000u;
  __syncthreads();

  uint32_t k1 = 0x7F800000u, k2 = 0x7F800000u, k3 = 0x7F800000u;
  for (int q = tid; q < 256; q += NT) {
    const float t = t256m<0>((uint32_t)q, a.K256);
    k1 = min(k1, __float_as_uint(fabsf(fmaf(-t, a.u256, x1))));
    k2 = min(k2, __float_as_uint(fabsf(fmaf(-t, a.u256, x2))));
    k3 = min(k3, __float_as_uint(fabsf(fmaf(-t, a.u256, x3))));
  }
  __syncwarp(FULL);
  k1 = __reduce_min_sync(FULL, k1);
  k2 = __reduce_min_sync(FULL, k2);
  k3 = __reduce_min_sync(FULL, k3);
  if (lane == 0) {
    atomicMin(&F->dm_u[0], k1);
    atomicMin(&F->dm_u[1], k2);
    atomicMin(&F->dm_u[2], k3);
  }

  const float inv_m = (L::TIER_BITS > 0) ? ((float)L::N_TIERS / fmaxf(F->Mspan, 1e-6f)) : 0.0f;
  const float Mmin_cur = F->Mmin;
  const int Kcur_u = (Kcur + NT - 1) & ~(NT - 1);
  if (!free0 && Kcur > 1) {
    for (int j = tid; j < Kcur_u; j += NT) {
      if (j < Kcur) {
        int bin = (int)(L::bG()[j] & L::CL_MASK);
        if constexpr (L::TIER_BITS > 0) {
          const int mt = min(L::N_TIERS - 1, max(0, (int)((L::bM()[j] - Mmin_cur) * inv_m)));
          bin = (bin << L::TIER_BITS) | mt;
        }
        atomicAdd(&ccur[bin], 1);
      }
    }
  }

  if (wid == 0) {
    auto eval_q0 = [&](int idx) __attribute__((always_inline)) -> unsigned long long {
      if (idx >= 100) return ~0ull;
      const uint32_t q = (uint32_t)__ldg(&c_q0_val[idx]);
      const float d0 = fmaf(-t256m<0>(q, a.K256), a.u256, x0);
      const float e0 = fmaf(d0, d0, 0.0f);
      F->hist[128 + idx] = __float_as_int(e0);
      return ((unsigned long long)__float_as_uint(e0) << 8) | (unsigned long long)idx;
    };
    unsigned long long ka = eval_q0(lane);
    unsigned long long kb = eval_q0(lane + 32);
    unsigned long long kc = eval_q0(lane + 64);
    unsigned long long kd = eval_q0(lane + 96);
    warp_bitonic_sort128<unsigned long long>(ka, kb, kc, kd, lane);

    auto scan_chunk = [&](unsigned long long k, int base_acc) __attribute__((always_inline)) -> int {
      const int idx = (k != ~0ull) ? (int)(k & 0xFFull) : -1;
      const int w = (idx >= 0) ? (int)__ldg(&c_q0_w[idx]) : 0;
      int inc = w;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(FULL, inc, off);
        if (lane >= off) inc += y;
      }
      if (idx >= 0) F->hist[idx] = base_acc + (inc - w);
      return base_acc + __shfl_sync(FULL, inc, 31);
    };
    int acc = 0;
    acc = scan_chunk(ka, acc);
    acc = scan_chunk(kb, acc);
    acc = scan_chunk(kc, acc);
    (void)scan_chunk(kd, acc);
    if (lane == 0) F->em0 = __uint_as_float((uint32_t)(ka >> 8));
  }
  __syncthreads();

  const float dm1 = __uint_as_float(F->dm_u[0]);
  const float dm2 = __uint_as_float(F->dm_u[1]);
  const float dm3 = __uint_as_float(F->dm_u[2]);

  if (tid == 0) {
    const float emin = fmaf(dm3, dm3, fmaf(dm2, dm2, fmaf(dm1, dm1, F->em0)));
    F->dm1 = dm1;
    F->dm2 = dm2;
    F->dm3 = dm3;
    F->emin0123 = emin;
    F->base = (free0 ? 0.0f : F->Mmin) + emin;
    F->T = QINF;
    F->T_lo = -1.0f;
    F->T_hi = QINF;
  }

  for (int r = tid; r < 256; r += NT) {
    const int idx = (int)__ldg(&c_sym_idx[ph][r]);
    const int pos = F->hist[idx] + (int)__ldg(&c_sym_rank[ph][r]);
    const float e0 = __int_as_float(F->hist[128 + idx]);
    F->ro[pos] = (uint8_t)r;
    F->e0s[pos] = e0;
    if ((pos & (L::R_PER_CH - 1)) == 0) {
      F->e0lb_chunk[pos >> (5 - L::H_BITS)] = fmaf(dm3, dm3, fmaf(dm2, dm2, fmaf(dm1, dm1, e0)));
    }
  }

  constexpr int SCAN_WID = (NT >= 512) ? 8 : 0;
  if (wid == SCAN_WID && !free0 && Kcur > 1) {
    int acc = 0;
    for (int b0 = 0; b0 < L::N_PERM_BINS; b0 += 32) {
      const int idx = b0 + lane;
      const int cc = (idx < L::N_PERM_BINS) ? ccur[idx] : 0;
      int inc = cc;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(FULL, inc, off);
        if (lane >= off) inc += y;
      }
      if (idx < L::N_PERM_BINS) ccur[idx] = acc + (inc - cc);
      acc += __shfl_sync(FULL, inc, 31);
    }
    if constexpr (KS == 12) {
      __syncwarp(FULL);
      if (lane < 16) F->cl_off[lane] = ccur[lane << L::TIER_BITS];
      if (lane == 16) F->cl_off[16] = Kcur;
    }
  }
  __syncthreads();

  if (!free0) {
    if (Kcur == 1) {
      if (tid == 0) L::perm()[0] = 0;
    } else {
      for (int j = tid; j < Kcur_u; j += NT) {
        if (j < Kcur) {
          int bin = (int)(L::bG()[j] & L::CL_MASK);
          if constexpr (L::TIER_BITS > 0) {
            const int mt = min(L::N_TIERS - 1, max(0, (int)((L::bM()[j] - Mmin_cur) * inv_m)));
            bin = (bin << L::TIER_BITS) | mt;
          }
          const int pos = atomicAdd(&ccur[bin], 1);
          L::perm()[pos] = (uint16_t)j;
        }
      }
    }
    __syncthreads();
  }
}

// Parallel 1D 64-bin histogram convolution threshold predictor for SyAv (normal steps & free first step).
template <int KS, int KM, int BUF_V, int NT, int CAP, int HS, bool FREE0>
__device__ __forceinline__ void predict_T(
    const SyAvFusedArgs& a, int Kcur, float target, int ph, int cbits, uint32_t cmask, uint32_t cval,
    const float* __restrict__ xt) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  Fixed* const F = L::F();
  const int tid = threadIdx.x;
  const float x0 = xt[0], x1 = xt[1], x2 = xt[2], x3 = xt[3];

  int* const H0 = F->hist + 0;
  int* const H1 = F->hist + 64;
  int* const H2 = F->hist + 128;
  int* const H3 = F->hist + 192;
  int* const HM = L::ccur() + 0;
  float* const H01 = reinterpret_cast<float*>(L::ccur() + 64);
  float* const H23 = reinterpret_cast<float*>(L::ccur() + 128);
  float* const P = reinterpret_cast<float*>(L::ccur() + 192);

  const float em0 = F->em0;
  const float em1 = F->dm1 * F->dm1;
  const float em2 = F->dm2 * F->dm2;
  const float em3 = F->dm3 * F->dm3;
  const float Mmin = FREE0 ? 0.0f : F->Mmin;
  constexpr float R_EFF = FREE0 ? (float)(1u << L::LG) : (float)(1u << KS);
  const float thr = target * (4294967296.0f / R_EFF);

  for (int tries = 0; tries < 12; tries++) {
    const float D = fmaxf(F->D, 1e-12f);
    const float inv = (float)NPB / D;
    if (!(inv < QINF)) {
      if (tid == 0) {
        F->T = (F->T_hi < QINF) ? F->T_hi : QINF;
        if (F->T_hi < QINF) F->fail = 1;
        F->flag = 0;
      }
      __syncthreads();
      break;
    }

    for (int i = tid; i < 256; i += NT) F->hist[i] = 0;
    if (tid < 64) HM[tid] = 0;
    __syncthreads();

    if (cbits == 0) {
      if (tid < 100) {
        const uint32_t q = (uint32_t)__ldg(&c_q0_val[tid]);
        const float d = fmaf(-t256m<0>(q, a.K256), a.u256, x0);
        const float fa = (fmaf(d, d, 0.0f) - em0) * inv;
        if (fa < (float)NPB) {
          const int bi = (fa > 0.0f) ? (int)fa : 0;
          atomicAdd(&H0[bi], (int)__ldg(&c_q0_w[tid]));
        }
      }
    } else {
      if (tid < 256) {
        if (((uint32_t)tid & cmask) == cval) {
          const int idx = (int)__ldg(&c_sym_idx[ph][tid]);
          const uint32_t q = (uint32_t)__ldg(&c_q0_val[idx]);
          const float d = fmaf(-t256m<0>(q, a.K256), a.u256, x0);
          const float fa = (fmaf(d, d, 0.0f) - em0) * inv;
          if (fa < (float)NPB) {
            const int bi = (fa > 0.0f) ? (int)fa : 0;
            atomicAdd(&H0[bi], 1);
          }
        }
      }
    }

    constexpr int N600_U = (600 + NT - 1) & ~(NT - 1);
    for (int i = tid; i < N600_U; i += NT) {
      if (i < 600) {
        const int v = (i < 200) ? 1 : ((i < 400) ? 2 : 3);
        const int ii = i - (v - 1) * 200;
        const uint32_t q = (uint32_t)__ldg(&c_q1_val[ii]);
        const float xv = (v == 1) ? x1 : ((v == 2) ? x2 : x3);
        const float emv = (v == 1) ? em1 : ((v == 2) ? em2 : em3);
        const float d = fmaf(-t256m<0>(q, a.K256), a.u256, xv);
        const float fa = (fmaf(d, d, 0.0f) - emv) * inv;
        if (fa < (float)NPB) {
          const int bi = (fa > 0.0f) ? (int)fa : 0;
          atomicAdd(&F->hist[v * 64 + bi], (int)__ldg(&c_q1_w[ii]));
        }
      }
    }

    if constexpr (FREE0) {
      if (tid == 0) HM[0] = 1;
    } else {
      const int Kcur_u = (Kcur + NT - 1) & ~(NT - 1);
      for (int j = tid; j < Kcur_u; j += NT) {
        if (j < Kcur) {
          const float fa = (L::bM()[j] - Mmin) * inv;
          if (fa < (float)NPB) {
            const int bi = (fa > 0.0f) ? (int)fa : 0;
            atomicAdd(&HM[bi], 1);
          }
        }
      }
    }
    __syncthreads();

    for (int idx = tid; idx < 512; idx += NT) {
      const int pr = idx >> 8;
      const int ko = (idx >> 2) & 63;
      const int sub = idx & 3;
      const int* const A = pr ? H2 : H0;
      const int* const B = pr ? H3 : H1;
      float s = 0.0f;
      for (int ai = sub; ai <= ko; ai += 4) {
        s += (float)A[ai] * (float)B[ko - ai];
      }
      __syncwarp(FULL);
      s += __shfl_xor_sync(FULL, s, 1);
      s += __shfl_xor_sync(FULL, s, 2);
      if (sub == 0) (pr ? H23 : H01)[ko] = s;
    }
    __syncthreads();

    if constexpr (FREE0) {
      if (tid < 64) P[tid] = H01[tid];
    } else {
      if (tid < 256) {
        const int ko = tid >> 2;
        const int sub = tid & 3;
        float s = 0.0f;
        for (int ai = sub; ai <= ko; ai += 4) {
          s += (float)HM[ai] * H01[ko - ai];
        }
        __syncwarp(FULL);
        s += __shfl_xor_sync(FULL, s, 1);
        s += __shfl_xor_sync(FULL, s, 2);
        if (sub == 0) P[ko] = s;
      }
    }
    __syncthreads();

    if (tid < 32) {
      const int lane = tid;
      float qa = 0.0f, qb = 0.0f;
      for (int ai = 0; ai <= lane; ai++) qa += P[ai] * H23[lane - ai];
      for (int ai = 0; ai <= lane + 32; ai++) qb += P[ai] * H23[lane + 32 - ai];
      __syncwarp(FULL);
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
        } else if (k >= NPB && F->T_hi >= QINF) {
          F->T = QINF;
          F->flag = 0;
        } else {
          const float base = F->base;
          float T = (k >= NPB) ? F->T_hi : (base + ((float)k + 1.5f) * d);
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
          F->D = (k < NPB) ? ((float)(k + 3) * d * 1.25f) : D;
          F->flag = 0;
        }
      }
    }
    __syncthreads();
    if (!F->flag) break;
  }
}

template <int KS, int KM, int BUF_V, int NT, int CAP, int HS>
__device__ __forceinline__ void build_rings(int Kcur) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  constexpr int HB = L::HB;
  constexpr int RB = L::RB;
  const int tid = threadIdx.x;
  for (int hh = tid; hh < KM; hh += NT) L::head()[hh] = -1;
  __syncthreads();
  const int Kcur_u = (Kcur + NT - 1) & ~(NT - 1);
  for (int j = tid; j < Kcur_u; j += NT) {
    if (j < Kcur) {
      const uint32_t bk = L::bG()[j] & L::MASK_B;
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
      const uint32_t bk = L::bG()[j] & L::MASK_B;
      uint32_t pn = (uint32_t)L::ring()[j];
      while (pn != 0xFFFFu) {
        if ((L::bG()[pn] & L::MASK_B) == bk) { out_j = pn; break; }
        pn = (uint32_t)L::ring()[pn];
      }
      if (out_j == (uint32_t)j) {
        pn = (uint32_t)L::head()[(int)((bk * 0x9E3779B1u) >> (32 - HB))];
        while (pn != (uint32_t)j) {
          if ((L::bG()[pn] & L::MASK_B) == bk) { out_j = pn; break; }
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

// Rounding the partial-error cap and the full FMA chain can disagree
// at the threshold. Both t3 expansion loops must apply this same prune.
__device__ __forceinline__ float t3_e01_cap(float T, float Mb, float dm2, float dm3) {
  return __fsub_ru(T, __fadd_rd(Mb, __fadd_rd(__fmul_rd(dm2, dm2), __fmul_rd(dm3, dm3))));
}

// Unified byte-0+1 run-shared candidate expansion for t2 (KS=8), t2p5 (KS=10), t3 (KS=12).
template <int KS, int KM, int BUF_V, int NT, int CAP, int HS, int UNR>
__device__ __forceinline__ void eval_hits(
    const SyAvFusedArgs& a, int Kcur, bool mate, uint32_t Cp,
    int cbits, uint32_t cmask, uint32_t cval, const float* __restrict__ xt) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  constexpr int BUF = L::BUF;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float T = F->T;
  const float dm2 = F->dm2, dm3 = F->dm3, emin0123 = F->emin0123;
  const float x1 = xt[1], x2 = xt[2], x3 = xt[3];
  const unsigned below = (1u << lane) - 1u;

  if (Kcur == 1) {
    const float M0 = L::bM()[0];
    if (M0 + emin0123 < T) {
      const float x0 = xt[0];
      const uint32_t hiCp = (L::bG()[0] << KS) * Cp;
      constexpr int R = 1 << KS;
      for (int s0 = 0; s0 < R; s0 += NT) {
        const int s = s0 + tid;
        bool hit = false;
        float cost = QINF;
        if (s < R && (cbits == 0 || (((uint32_t)s & cmask) == cval))) {
          const uint32_t w = syav_word((uint32_t)s * Cp + hiCp, a.M1);
          cost = M0 + err4m(w, x0, x1, x2, x3, a.K256, a.u256);
          hit = (cost < T);
        }
        const unsigned bm = __ballot_sync(FULL, hit);
        if (bm) {
          int bw = 0;
          if (lane == 0) bw = atomicAdd(&F->cnt, __popc(bm));
          bw = __shfl_sync(FULL, bw, 0);
          if (hit) {
            const int idx = bw + __popc(bm & below);
            if (idx < BUF) {
              L::buf()[idx] = ((unsigned long long)__float_as_uint(cost) << 32) | (unsigned long long)(uint32_t)s;
            }
          }
        }
      }
    }
    __syncthreads();
    return;
  }

  // For t2 a warp can keep all 256 symbols' byte-0 errors and products
  // in registers. Reuse them across parents, skipping every remaining
  // chunk once its monotone lower bound reaches the exact threshold.
  if constexpr (KS == 8 && BUF == 5120) {
    if (!mate && !cbits) {
      float e0[8];
      uint8_t r[8];
      uint32_t sc[8];
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        e0[k] = F->e0s[k * 32 + lane];
        r[k] = F->ro[k * 32 + lane];
        sc[k] = r[k] * Cp;
      }
      for (int j = wid; j < Kcur; j += L::NW) {
        const uint32_t hi = (L::bG()[j] << 8) * Cp;
        const float M = L::bM()[j];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          if (!(M + F->e0lb_chunk[k] < T)) break;
          const uint32_t w = syav_word(sc[k] + hi, a.M1);
          const float cost = M + err123m(w, e0[k], x1, x2, x3, a.K256, a.u256);
          if (cost < T) {
            const uint32_t s = r[k];
            const int i = atomicAdd(&F->cnt, 1);
            if (i < BUF) L::buf()[i] = ((unsigned long long)__float_as_uint(cost) << 32) | ((j << 8) | s);
          }
        }
      }
      __syncthreads();
      return;
    }
  }

  float* const my_e = L::lst_e() + wid * CAP;
  typename L::sym_t* const my_s = L::lst_s() + wid * CAP;
  int nsup = 0;

  if constexpr (KS == 12) {
    // t3 (N_CL=16, N_CH=128): stripe chunks across 4, 8 or 16 parallel tasks per cl bin.
    constexpr int N_STRIPE = KM == 128 ? 4 : (NT >= 1024) ? 16 : 8;
    constexpr int STRIPE_SH = KM == 128 ? 2 : (N_STRIPE == 16) ? 4 : 3;
    constexpr int STRIPE_MASK = N_STRIPE - 1;
    constexpr int N_TASKS = 16 * N_STRIPE;
    while (true) {
      int task = 0;
      if (lane == 0) task = atomicAdd(&F->next, 1);
      task = __shfl_sync(FULL, task, 0);
      if (task >= N_TASKS) break;
      const int cl = task >> STRIPE_SH;
      const int stripe = task & STRIPE_MASK;
      if (cbits == 8 && stripe != 0) continue;
      const int s0 = F->cl_off[cl];
      const int s1 = F->cl_off[cl + 1];
      if (s0 >= s1) continue;
      const uint32_t clrCp = ((uint32_t)cl << KS) * Cp;

      for (int b0 = s0; b0 < s1; b0 += 32) {
        const int p = b0 + lane;
        const bool pv = (p < s1);
        uint32_t j = 0u, g = 0u, rgj = 0u;
        float M = QINF;
        if (pv) {
          j = (uint32_t)L::perm()[p];
          M = L::bM()[j];
        }
        const bool alive = pv && (M + emin0123 < T);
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

        const float mm = warp_min((lane < nv) ? M : QINF);
        if (!(mm + F->e0lb_chunk[0] < T)) continue;

        int cch = stripe;
        while (cch < L::N_CH) {
          int lst_n = 0;
          if (cbits == 8) {
            const bool v16 = (lane < 16);
            const uint32_t s = ((uint32_t)(lane & 15) << 8) | cval;
            float e01 = QINF;
            bool pass = false;
            if (v16) {
              const uint32_t w16 = syav_word(s * Cp + clrCp, a.M1);
              e01 = err01m(w16, xt[0], x1, a.K256, a.u256);
              const float lb1 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
              pass = (mm + lb1 < T);
            }
            const unsigned m = __ballot_sync(FULL, pass);
            if (pass) {
              const int o = __popc(m & below);
              my_e[o] = e01;
              my_s[o] = (typename L::sym_t)s;
            }
            lst_n = __popc(m);
            cch = L::N_CH;
          } else {
            do {
              if (!(mm + F->e0lb_chunk[cch] < T)) { cch = L::N_CH; break; }
              const int pos = cch * L::R_PER_CH + (lane >> L::H_BITS);
              const uint32_t r0_b = (uint32_t)F->ro[pos];
              const uint32_t hi_sym = (uint32_t)(lane & (L::N_HI_SYM - 1));
              const uint32_t s = (hi_sym << 8) | r0_b;
              bool pass = (cbits == 0) || ((r0_b & cmask) == cval);
              float e01 = QINF;
              if (pass) {
                const uint32_t w16 = syav_word(s * Cp + clrCp, a.M1);
                const float d1 = fmaf(-t256m<1>(w16, a.K256), a.u256, x1);
                e01 = fmaf(d1, d1, F->e0s[pos]);
                const float lb1 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
                pass = (mm + lb1 < T);
              }
              const unsigned m = __ballot_sync(FULL, pass);
              if (pass) {
                const int o = lst_n + __popc(m & below);
                my_e[o] = e01;
                my_s[o] = (typename L::sym_t)s;
              }
              lst_n += __popc(m);
              cch += N_STRIPE;
            } while (cch < L::N_CH && lst_n <= CAP - 32);
          }
          if (lst_n == 0) continue;
          __syncwarp(FULL);

          // At t3 keep=128 each group typically has only a handful
          // of parents. Pad the final group to a power of two so a
          // warp can enumerate its Cartesian product by shift/mask.
          if constexpr (KM == 128) {
            if (!mate) {
              for (int cur = 0; cur < nv; cur += 16) {
                const int nr = min(nv - cur, 16);
                const int bits = 32 - __clz(nr - 1);
                const int stride = 32 >> bits;
                const int src = cur + (lane & ((1 << bits) - 1));
                const int off = lane >> bits;
                const uint32_t hi = (__shfl_sync(FULL, g, src) << KS) * Cp;
                const uint32_t jb = __shfl_sync(FULL, j, src);
                const float Mb = __shfl_sync(FULL, M, src);
                const float e01_cap = t3_e01_cap(T, Mb, dm2, dm3);
                #pragma unroll 2
                for (int si = 0; si < lst_n; si += stride) {
                  const int i = min(si + off, lst_n - 1);
                  const uint32_t s = my_s[i];
                  const uint32_t w = syav_word(s * Cp + hi, a.M1);
                  const float e01 = my_e[i];
                  const float cost = Mb + err23m(w, e01, x2, x3, a.K256, a.u256);
                  if (src < nv && si + off < lst_n && e01 <= e01_cap && cost < T) {
                    const int idx = atomicAdd(&F->cnt, 1);
                    if (idx < BUF) L::buf()[idx] = ((unsigned long long)__float_as_uint(cost) << 32) | ((jb << KS) | s);
                  }
                }
              }
              __syncwarp(FULL);
              continue;
            }
          }

          int cur = 0;
          while (cur < nv) {
            const int rem = nv - cur;
            const int nr = (rem >= 8) ? 8 : rem;
            const int rc = (int)c_rcp[nr];
            const int G = (32 * rc) >> 16;
            const int gq = (lane * rc) >> 16;
            const int bi = lane - gq * nr;
            const int gi = (gq < G) ? gq : 0x10000;
            const int src = cur + bi;
            const uint32_t gb = __shfl_sync(FULL, g, src);
            const uint32_t hiCp = (gb << KS) * Cp;
            const float Mb = __shfl_sync(FULL, M, src);
            const float e01_cap = t3_e01_cap(T, Mb, dm2, dm3);
            const uint32_t jb = __shfl_sync(FULL, j, src);
            const uint32_t rg = __shfl_sync(FULL, rgj, src);
            const bool run_mates = mate && __any_sync(FULL, rg != jb);
            cur += nr;

            for (int e0i = 0; e0i < lst_n; e0i += UNR * G) {
              uint32_t s_[UNR], w_[UNR];
              float e01_[UNR], e2_[UNR], cost_[UNR];
              bool v_[UNR];
              bool any_live = false;
              #pragma unroll
              for (int k = 0; k < UNR; k++) {
                const int ei = e0i + k * G + gi;
                v_[k] = (ei < lst_n);
                const int eic = v_[k] ? ei : 0;
                s_[k] = (uint32_t)my_s[eic];
                e01_[k] = my_e[eic];
                if (v_[k]) v_[k] = (e01_[k] <= e01_cap);
                any_live = any_live || v_[k];
              }
              if (!__any_sync(FULL, any_live)) continue;
              #pragma unroll
              for (int k = 0; k < UNR; k++) {
                w_[k] = syav_word(s_[k] * Cp + hiCp, a.M1);
              }
              #pragma unroll
              for (int k = 0; k < UNR; k++) {
                const float d2 = fmaf(-t256m<2>(w_[k], a.K256), a.u256, x2);
                e2_[k] = fmaf(d2, d2, e01_[k]);
              }
              #pragma unroll
              for (int k = 0; k < UNR; k++) {
                const float d3 = fmaf(-t256m<3>(w_[k], a.K256), a.u256, x3);
                cost_[k] = Mb + fmaf(d3, d3, e2_[k]);
              }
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
                          const uint32_t wm = syav_word(((gm << KS) | s) * Cp, a.M1);
                          const float cm = Mm + err23m(wm, e01_[k], x2, x3, a.K256, a.u256);
                          if (cm < cost || (cm == cost && (__float_as_uint(Mm) < mb_bits ||
                                                           (__float_as_uint(Mm) == mb_bits && gm < gb)))) {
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
                    int bw = 0;
                    if (lane == 0) bw = atomicAdd(&F->cnt, __popc(hm));
                    bw = __shfl_sync(FULL, bw, 0);
                    if (hit) {
                      const int idx = bw + __popc(hm & below);
                      if (idx < BUF) {
                        L::buf()[idx] = ((unsigned long long)__float_as_uint(cost) << 32) |
                                        (unsigned long long)((jb << KS) | s);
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
    __syncwarp(FULL);
    if (lane == 0 && nsup) atomicAdd(&F->nsup, nsup);
    __syncthreads();
    return;
  }

  constexpr int STEP = (KS == 10 || NT >= 1024) ? 16 : 32;

  while (true) {
    int i0 = 0;
    if (lane == 0) i0 = atomicAdd(&F->next, STEP);
    i0 = __shfl_sync(FULL, i0, 0);
    if (i0 >= Kcur) break;
    const int p = i0 + lane;
    const bool pv = (lane < STEP) && (p < Kcur);
    uint32_t j = 0u, g = 0u, rgj = 0u;
    float M = QINF;
    if (pv) {
      j = (uint32_t)L::perm()[p];
      M = L::bM()[j];
    }
    const bool alive = pv && (M + emin0123 < T);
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

    const uint32_t cl = g & L::CL_MASK;
    const uint32_t clp = __shfl_up_sync(FULL, cl, 1);
    const bool first = (lane < nv) && (lane == 0 || cl != clp);
    unsigned rs = __ballot_sync(FULL, first);

    while (rs) {
      const int r0 = __ffs(rs) - 1;
      rs &= rs - 1u;
      const int r1 = rs ? (__ffs(rs) - 1) : nv;
      const float mm = warp_min((lane >= r0 && lane < r1) ? M : QINF);
      if (!(mm + F->e0lb_chunk[0] < T)) continue;
      const uint32_t clrCp = ((__shfl_sync(FULL, g, r0) & L::CL_MASK) << KS) * Cp;

      int cch = 0;
      while (cch < L::N_CH) {
        int lst_n = 0;
        do {
          if (!(mm + F->e0lb_chunk[cch] < T)) { cch = L::N_CH; break; }
          const int pos = cch * L::R_PER_CH + (lane >> L::H_BITS);
          const uint32_t r0_b = (uint32_t)F->ro[pos];
          const uint32_t hi_sym = (uint32_t)(lane & (L::N_HI_SYM - 1));
          const uint32_t s = (hi_sym << 8) | r0_b;
          bool pass = (cbits == 0) || ((r0_b & cmask) == cval);
          float e01 = QINF;
          if (pass) {
            const uint32_t w16 = syav_word(s * Cp + clrCp, a.M1);
            const float d1 = fmaf(-t256m<1>(w16, a.K256), a.u256, x1);
            e01 = fmaf(d1, d1, F->e0s[pos]);
            const float lb1 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
            pass = (mm + lb1 < T);
          }
          const unsigned m = __ballot_sync(FULL, pass);
          if (pass) {
            const int o = lst_n + __popc(m & below);
            my_e[o] = e01;
            my_s[o] = (typename L::sym_t)s;
          }
          lst_n += __popc(m);
          cch++;
        } while (cch < L::N_CH && lst_n <= CAP - 32);
        if (lst_n == 0) continue;
        __syncwarp(FULL);

        int cur = r0;
        while (cur < r1) {
          const int rem = r1 - cur;
          const int nr = (L::TIER_BITS > 0)
                             ? ((rem >= 8) ? 8 : rem)
                             : ((rem >= 16) ? 16 : ((rem >= 9 && rem <= 14) ? 8 : rem));
          const int rc = (int)c_rcp[nr];
          const int G = (32 * rc) >> 16;
          const int gq = (lane * rc) >> 16;
          const int bi = lane - gq * nr;
          const int gi = (gq < G) ? gq : 0x10000;
          const int src = cur + bi;
          const uint32_t gb = __shfl_sync(FULL, g, src);
          const uint32_t hiCp = (gb << KS) * Cp;
          const float Mb = __shfl_sync(FULL, M, src);
          float e01_cap = QINF;
          if constexpr (L::TIER_BITS > 0) {
            e01_cap = __fsub_ru(T, __fadd_rd(Mb, __fadd_rd(__fmul_rd(dm2, dm2), __fmul_rd(dm3, dm3))));
          }
          const uint32_t jb = __shfl_sync(FULL, j, src);
          const uint32_t rg = __shfl_sync(FULL, rgj, src);
          const bool run_mates = mate && __any_sync(FULL, rg != jb);
          cur += nr;

          for (int e0i = 0; e0i < lst_n; e0i += UNR * G) {
            uint32_t s_[UNR], w_[UNR];
            float e01_[UNR], e2_[UNR], cost_[UNR];
            bool v_[UNR];
            bool any_live = false;
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              const int ei = e0i + k * G + gi;
              v_[k] = (ei < lst_n);
              const int eic = v_[k] ? ei : 0;
              s_[k] = (uint32_t)my_s[eic];
              e01_[k] = my_e[eic];
              if constexpr (L::TIER_BITS > 0) {
                if (v_[k]) v_[k] = (e01_[k] <= e01_cap);
              }
              any_live = any_live || v_[k];
            }
            if constexpr (L::TIER_BITS > 0) {
              if (!__any_sync(FULL, any_live)) continue;
            }
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              w_[k] = syav_word(s_[k] * Cp + hiCp, a.M1);
            }
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              const float d2 = fmaf(-t256m<2>(w_[k], a.K256), a.u256, x2);
              e2_[k] = fmaf(d2, d2, e01_[k]);
            }
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              const float d3 = fmaf(-t256m<3>(w_[k], a.K256), a.u256, x3);
              cost_[k] = Mb + fmaf(d3, d3, e2_[k]);
            }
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
                        const uint32_t wm = syav_word(((gm << KS) | s) * Cp, a.M1);
                        float cm;
                        if constexpr (KS == 8) {
                          cm = Mm + err3m(wm, e2_[k], x3, a.K256, a.u256);
                        } else {
                          cm = Mm + err23m(wm, e01_[k], x2, x3, a.K256, a.u256);
                        }
                        if (cm < cost || (cm == cost && (__float_as_uint(Mm) < mb_bits ||
                                                         (__float_as_uint(Mm) == mb_bits && gm < gb)))) {
                          hit = false;
                        }
                        m = (uint32_t)L::ring()[m];
                      }
                    }
                    nsup += __popc(hm0) - __popc(__ballot_sync(FULL, hit));
                  }
                }
                if constexpr (KS == 8) {
                  if (hit) {
                    const int idx = atomicAdd(&F->cnt, 1);
                    if (idx < BUF) {
                      L::buf()[idx] = ((unsigned long long)__float_as_uint(cost) << 32) |
                                      (unsigned long long)((jb << KS) | s);
                    }
                  }
                } else {
                  const unsigned hm = __ballot_sync(FULL, hit);
                  if (hm) {
                    int bw = 0;
                    if (lane == 0) bw = atomicAdd(&F->cnt, __popc(hm));
                    bw = __shfl_sync(FULL, bw, 0);
                    if (hit) {
                      const int idx = bw + __popc(hm & below);
                      if (idx < BUF) {
                        L::buf()[idx] = ((unsigned long long)__float_as_uint(cost) << 32) |
                                        (unsigned long long)((jb << KS) | s);
                      }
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
  __syncwarp(FULL);
  if (lane == 0 && nsup) atomicAdd(&F->nsup, nsup);
  __syncthreads();
}

// Exact successor dedup: lowest cost, then lower parent cost M, then smaller parent group g.
template <int KS, int KM, int BUF_V, int NT, int CAP, int HS>
__device__ __forceinline__ int dedup_and_minmax(int cnt, bool mate) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  constexpr int HHB = L::HHB;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;
  const int cnt_u = (cnt + NT - 1) & ~(NT - 1);

  if (!mate) {
    for (int h = tid; h < HS; h += NT) L::hhead()[h] = -1;
    __syncthreads();
    for (int i = tid; i < cnt_u; i += NT) {
      if (i < cnt) {
        const uint32_t u = L::hit_u((uint32_t)L::buf()[i]);
        L::nxt()[i] = (uint16_t)atomicExch(&L::hhead()[(int)((u * 0x9E3779B1u) >> (32 - HHB))], i);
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
        const uint32_t j1 = low >> KS;
        const uint32_t g1 = L::bG()[j1];
        const uint32_t uv = ((g1 & L::MASK_B) << KS) | (low & L::SYM_MASK);
        int p = L::hhead()[(int)((uv * 0x9E3779B1u) >> (32 - HHB))];
        bool drop = false;
        if (!(p == i && L::nxt()[i] == 0xFFFFu)) {
          while (p >= 0) {
            if (p != i) {
              const unsigned long long kv2 = L::buf()[p];
              const uint32_t low2 = (uint32_t)kv2;
              if (((low2 ^ low) & L::SYM_MASK) == 0u) {
                const uint32_t j2 = low2 >> KS;
                const uint32_t g2 = L::bG()[j2];
                if (((g2 ^ g1) & L::MASK_B) == 0u) {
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
    for (int i = tid, r = 0; i < cnt_u; i += NT, r++) {
      if (i < cnt && ((dropm >> r) & 1u)) L::buf()[i] = ~0ull;
    }
    __syncthreads();
    return cnt - F->ndrop;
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

// Top-K selection by (cost, u) streaming directly from SMEM buf[] (zero kk[RMAX] register bloat!).
template <int KS, int KM, int BUF_V, int NT, int CAP, int HS, bool FREE0>
__device__ __forceinline__ bool select_beam(
    int cnt, int nu, int K, int anc_mode,
    uint32_t* __restrict__ bt_or_anc_nxt, const uint32_t* __restrict__ anc_cur) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  constexpr int RMAX = L::RMAX;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const bool all = (nu <= K);
  const int cnt_u = (cnt + NT - 1) & ~(NT - 1);

  auto get_u = [](uint32_t low) __attribute__((always_inline)) -> uint32_t {
    if constexpr (FREE0) return low;
    else return L::hit_u(low);
  };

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
      unsigned long long* const edge = reinterpret_cast<unsigned long long*>(L::lst_e());
      if (m_eb <= 64) {
        for (int i = tid; i < cnt_u; i += NT) {
          if (i < cnt) {
            const unsigned long long kv = L::buf()[i];
            if (kv != ~0ull) {
              const uint32_t uc = (uint32_t)(kv >> 32);
              if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
                const int pos = atomicAdd(&F->ecur, 1);
                edge[pos] = (kv & 0xFFFFFFFF00000000ull) | (unsigned long long)get_u((uint32_t)kv);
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
        int u_sh = (L::LG > 16) ? 16 : 8;
        while (true) {
          if (tid < NBIN) F->hist[tid] = 0;
          __syncthreads();
          for (int i = tid; i < cnt_u; i += NT) {
            if (i < cnt) {
              const unsigned long long kv = L::buf()[i];
              if (kv != ~0ull) {
                const uint32_t uc = (uint32_t)(kv >> 32);
                if (uc == edge_lo) {
                  const uint32_t uv = get_u((uint32_t)kv);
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
                  const uint32_t uv = get_u((uint32_t)kv);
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

  uint32_t* const sel_u = reinterpret_cast<uint32_t*>(L::head());
  unsigned selm = 0u;
  uint32_t l_min = 0x7F800000u, l_max = 0u;
  for (int i = tid, r = 0; i < cnt_u; i += NT, r++) {
    if (i < cnt) {
      const unsigned long long kv = L::buf()[i];
      if (kv != ~0ull) {
        const uint32_t uc = (uint32_t)(kv >> 32);
        const uint32_t uv = get_u((uint32_t)kv);
        bool sel = true;
        if (!all && uc >= edge_lo) {
          sel = (((uc - edge_lo) >> sh) == 0u) &&
                ((((unsigned long long)uc << 32) | (unsigned long long)uv) <= cut);
        }
        if (sel) {
          sel_u[i] = uv;
          selm |= 1u << r;
          l_min = min(l_min, uc);
          l_max = max(l_max, uc);
        }
      }
    }
  }
  __syncwarp(FULL);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
    l_max = max(l_max, __shfl_xor_sync(FULL, l_max, off));
  }
  if (tid == 0) {
    F->ecur = 0;
    F->umin_sel = 0x7F800000u;
    F->umax_sel = 0u;
  }
  __syncthreads();
  if (lane == 0) {
    atomicMin(&F->umin_sel, l_min);
    atomicMax(&F->umax_sel, l_max);
  }
  const unsigned below = (1u << lane) - 1u;
  for (int r = 0; r < RMAX; r++) {
    const int i = r * NT + tid;
    const bool sel = (i < cnt) && (((selm >> r) & 1u) != 0u);
    const unsigned bb = __ballot_sync(FULL, sel);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atomicAdd(&F->ecur, __popc(bb));
      bw = __shfl_sync(FULL, bw, 0);
      if (sel) {
        const int k = bw + __popc(bb & below);
        if (k < K) {
          const unsigned long long kv = L::buf()[i];
          const uint32_t uv = sel_u[i];
          L::bG()[k] = uv;
          L::bM()[k] = __uint_as_float((uint32_t)(kv >> 32));
          if (anc_mode == 0) {
            bt_or_anc_nxt[k] = (uint32_t)kv;
          } else if (anc_mode == 2) {
            bt_or_anc_nxt[k] = uv;
          } else if (anc_mode == 3) {
            bt_or_anc_nxt[k] = anc_cur[(uint32_t)kv >> KS];
          }
        }
      }
    }
  }
  __syncthreads();
  return (F->ecur == (all ? nu : K));
}

// Pass-1 free-start step t = 0: evaluates all 2^LG states u in [0, 2^LG) using 1-shot predict_T +
// byte-0/1 pruning over s16 in [0, 65536) and parallel high-byte expansion.
template <int KS, int KM, int BUF_V, int NT, int CAP, int HS>
__device__ __forceinline__ bool free_first_step(
    const SyAvFusedArgs& a, int K, const float* __restrict__ xt) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  constexpr int BUF = L::BUF;
  constexpr int N_HI = 1 << (L::LG - 16);
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;
  const uint32_t Cp = a.K0[0];
  const uint32_t Cp256 = Cp << 8;
  const uint32_t Cp16 = Cp << 16;
  const float x1 = xt[1], x2 = xt[2], x3 = xt[3];
  const float dm1 = F->dm1, dm2 = F->dm2, dm3 = F->dm3;
  const unsigned below = (1u << lane) - 1u;

  const float want = (float)K * a.tmul;
  float cal = 1.0f;
  float ptarget = want;
  int cnt = 0;
  bool done = false;

  for (int attempt = 0; attempt < 16; attempt++) {
    predict_T<KS, KM, BUF_V, NT, CAP, HS, true>(a, 1, ptarget, 0, 0, 0u, 0u, xt);
    if (tid == 0) {
      F->cnt = 0;
      F->next = 0;
      F->ecur = 0;
      F->umin = 0x7F800000u;
      F->umax = 0u;
    }
    if (tid < NBIN) F->hist[tid] = 0;
    __syncthreads();
    if (F->fail) return false;

    const float T = F->T;
    auto emit_pair = [&](bool ha, float ca, uint32_t ua, bool hb, float cb, uint32_t ub) __attribute__((always_inline)) {
      const unsigned ma = __ballot_sync(FULL, ha);
      const unsigned mb = __ballot_sync(FULL, hb);
      if (!(ma | mb)) return;
      const int pa = __popc(ma), pb = __popc(mb);
      int base_idx = 0;
      if (lane == 0) base_idx = atomicAdd(&F->cnt, pa + pb);
      base_idx = __shfl_sync(FULL, base_idx, 0);
      if (ha) {
        const int idx = base_idx + __popc(ma & below);
        if (idx < BUF) L::buf()[idx] = ((unsigned long long)__float_as_uint(ca) << 32) | (unsigned long long)ua;
      }
      if (hb) {
        const int idx = base_idx + pa + __popc(mb & below);
        if (idx < BUF) L::buf()[idx] = ((unsigned long long)__float_as_uint(cb) << 32) | (unsigned long long)ub;
      }
    };

    while (true) {
      int ri = 0;
      if (lane == 0) ri = atomicAdd(&F->next, 1);
      ri = __shfl_sync(FULL, ri, 0);
      if (ri >= 256) break;
      const float e0v = F->e0s[ri];
      const float lb0 = fmaf(dm3, dm3, fmaf(dm2, dm2, fmaf(dm1, dm1, e0v)));
      if (!(lb0 < T)) break;
      const uint32_t r0 = (uint32_t)F->ro[ri];
      const uint32_t sk0 = r0 * Cp;

      for (int b1_0 = 0; b1_0 < 256; b1_0 += 32) {
        const uint32_t b1 = (uint32_t)(b1_0 + lane);
        const uint32_t s16 = (b1 << 8) | r0;
        const uint32_t r16 = sk0 + b1 * Cp256;
        const uint32_t w16 = syav_word(r16, a.M1);
        const float d1 = fmaf(-t256m<1>(w16, a.K256), a.u256, x1);
        const float e01 = fmaf(d1, d1, e0v);
        const float lb1 = fmaf(dm3, dm3, fmaf(dm2, dm2, e01));
        unsigned bb = __ballot_sync(FULL, lb1 < T);
        if constexpr (N_HI == 16) {
          while (bb) {
            const int src_a = __ffs(bb) - 1;
            bb &= bb - 1u;
            const bool has_b = (bb != 0u);
            const int src_b = has_b ? (__ffs(bb) - 1) : src_a;
            if (has_b) bb &= bb - 1u;
            const int src = (lane < 16) ? src_a : src_b;
            const bool act_l = (lane < 16) || has_b;
            const uint32_t s_cur = __shfl_sync(FULL, s16, src);
            const uint32_t r_cur = __shfl_sync(FULL, r16, src);
            const float e_cur = __shfl_sync(FULL, e01, src);
            const uint32_t b2 = (uint32_t)(lane & 15);
            const uint32_t u = (b2 << 16) | s_cur;
            const float cst = act_l ? err23m(syav_word(r_cur + b2 * Cp16, a.M1), e_cur, x2, x3, a.K256, a.u256) : QINF;
            const bool hit = act_l && (cst < T);
            if (__any_sync(FULL, hit)) emit_pair(hit, cst, u, false, QINF, 0u);
          }
        } else {
          while (bb) {
            const int src = __ffs(bb) - 1;
            bb &= bb - 1u;
            const uint32_t s_cur = __shfl_sync(FULL, s16, src);
            const uint32_t r_cur = __shfl_sync(FULL, r16, src);
            const float e_cur = __shfl_sync(FULL, e01, src);
            for (uint32_t b2_0 = 0; b2_0 < (uint32_t)N_HI; b2_0 += 64u) {
              const uint32_t b2a = b2_0 + (uint32_t)lane;
              const uint32_t b2b = b2a + 32u;
              const uint32_t ua = (b2a << 16) | s_cur;
              const uint32_t ub = (b2b << 16) | s_cur;
              const float ca = err23m(syav_word(r_cur + b2a * Cp16, a.M1), e_cur, x2, x3, a.K256, a.u256);
              const float cb = err23m(syav_word(r_cur + b2b * Cp16, a.M1), e_cur, x2, x3, a.K256, a.u256);
              const bool ha = (ca < T), hb = (cb < T);
              if (__any_sync(FULL, ha || hb)) emit_pair(ha, ca, ua, hb, cb, ub);
            }
          }
        }
      }
    }
    __syncthreads();

    cnt = F->cnt;
    if (cnt > BUF) {
      cal = fminf(fmaxf((float)cnt / ptarget, 0.0625f), 16.0f);
      if (tid == 0) F->T_hi = F->T;
      ptarget = fminf(want / cal, ptarget * 0.9f);
      __syncthreads();
      continue;
    }
    if (cnt > 0) cal = fminf(fmaxf((float)cnt / ptarget, 0.0625f), 16.0f);
    if (cnt >= K || F->T == QINF) {
      done = true;
      break;
    }
    if (tid == 0) F->T_lo = F->T;
    ptarget = fminf(fmaxf(1.15f * want / cal, ptarget * 1.25f), ptarget * 4.0f);
    __syncthreads();
  }

  if (!done || cnt <= 0) return false;
  (void)dedup_and_minmax<KS, KM, BUF_V, NT, CAP, HS>(cnt, true);
  if (!select_beam<KS, KM, BUF_V, NT, CAP, HS, true>(cnt, cnt, K, 1, nullptr, nullptr)) return false;

  if (tid == 0) {
    F->Kcur = min(cnt, K);
    const float mmin = __uint_as_float(F->umin_sel);
    const float mmax = __uint_as_float(F->umax_sel);
    F->Mmin = mmin;
    F->Mspan = fmaxf(mmax - mmin, 0.0f);
    F->D = 1.0f;
    F->rho = 1.1f;
    F->cal = 1.0f;
  }
  __syncthreads();
  return true;
}

template <int KS, int KM, int BUF_V, int NT, int CAP, int HS, int UNR>
__device__ __forceinline__ bool beam_steps(
    const SyAvFusedArgs& a, int n, int n_loop, int shift, bool is_pass2, uint32_t g_init_end, int K,
    uint32_t* __restrict__ bt_tile) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  constexpr int BUF = L::BUF;
  Fixed* const F = L::F();
  const int tid = threadIdx.x;
  const int h = n / 2;
  uint32_t* const anc0 = bt_tile;
  uint32_t* const anc1 = bt_tile + K;

  if (tid == 0) {
    if (is_pass2) {
      L::bG()[0] = g_init_end & L::MASK_G;
      L::bM()[0] = 0.0f;
      F->Kcur = 1;
    } else {
      F->Kcur = 0;
    }
    F->Mmin = 0.0f;
    F->Mspan = 0.0f;
    F->D = 1.0f;
    F->rho = 1.1f;
    F->cal = 1.0f;
    F->fail = 0;
  }
  __syncthreads();

  for (int t = 0; t < n_loop; t++) {
    const int ph = t & 3;
    const uint32_t Cp = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
    const bool free0 = (!is_pass2) && (t == 0);
    const int Kcur = F->Kcur;
    int tx = t + shift;
    if (tx >= n) tx -= n;
    const float* const xt = L::xs() + 4 * tx;

    prepare_step<KS, KM, BUF_V, NT, CAP, HS>(a, Kcur, free0, ph, xt);

    if (free0) {
      if (!free_first_step<KS, KM, BUF_V, NT, CAP, HS>(a, K, xt)) return false;
      continue;
    }

    int cbits = 0;
    uint32_t cmask = 0u, cval = 0u;
    if (is_pass2) {
      const int dd = n - 1 - t;
      const int cb = L::LG - dd * KS;
      if (dd >= 1 && cb > 0) {
        cbits = cb;
        cmask = (1u << cb) - 1u;
        cval = (g_init_end >> (dd * KS)) & cmask;
      }
    }

    const int n_valid_sym = 1 << (KS - cbits);
    const bool all_fit = ((long long)Kcur * (long long)n_valid_sym <= (long long)BUF);
    const float want = (float)K * a.tmul;
    float rho = F->rho, cal = F->cal;
    float ptarget = want * rho / cal;
    int cnt = 0, nu = 0;
    bool done = false, mate = false, rings = false;

    for (int attempt = 0; attempt < 16; attempt++) {
      if (!all_fit && Kcur > 1 && rho > 1.25f && want * rho > 0.85f * (float)BUF) mate = true;
      if (mate && !rings) {
        build_rings<KS, KM, BUF_V, NT, CAP, HS>(Kcur);
        rings = true;
      }
      if (!all_fit) {
        predict_T<KS, KM, BUF_V, NT, CAP, HS, false>(a, Kcur, ptarget, ph, cbits, cmask, cval, xt);
      }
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

      eval_hits<KS, KM, BUF_V, NT, CAP, HS, UNR>(a, Kcur, mate, Cp, cbits, cmask, cval, xt);
      cnt = F->cnt;
      const int raw = mate ? (cnt + F->nsup) : cnt;
      if (cnt > BUF) {
        if (all_fit) return false;
        cal = fminf(fmaxf((float)raw / ptarget, 0.0625f), 16.0f);
        if (mate || Kcur == 1) {
          if (mate) rho = fminf(fmaxf((float)raw / (float)cnt, 1.0f), 8.0f);
          if (tid == 0) F->T_hi = F->T;
          ptarget = fminf(want * rho / cal, ptarget * 0.9f);
        } else {
          mate = true;
          ptarget = fminf(want * rho / cal, ptarget);
        }
        __syncthreads();
        continue;
      }

      nu = dedup_and_minmax<KS, KM, BUF_V, NT, CAP, HS>(cnt, mate || (Kcur == 1));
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

    int anc_mode = 0;
    uint32_t* dst_ptr = nullptr;
    const uint32_t* src_anc = nullptr;
    if (is_pass2) {
      anc_mode = 0;
      dst_ptr = bt_tile + (size_t)t * (size_t)K;
    } else if (t < h - 1) {
      anc_mode = 1;
    } else if (t == h - 1) {
      anc_mode = 2;
      dst_ptr = (t & 1) ? anc1 : anc0;
    } else {
      anc_mode = 3;
      src_anc = ((t - 1) & 1) ? anc1 : anc0;
      dst_ptr = (t & 1) ? anc1 : anc0;
    }

    if (!select_beam<KS, KM, BUF_V, NT, CAP, HS, false>(cnt, nu, K, anc_mode, dst_ptr, src_anc)) return false;

    if (tid == 0) {
      F->Kcur = min(nu, K);
      const float mmin = __uint_as_float(F->umin_sel);
      const float mmax = __uint_as_float(F->umax_sel);
      F->Mmin = mmin;
      F->Mspan = fmaxf(mmax - mmin, 0.0f);
      F->rho = rho;
      if (!all_fit && F->T != QINF && cbits == 0) F->cal = cal;
    }
    __syncthreads();
  }
  return true;
}

struct CloseKey {
  uint32_t c2, c1, u1, c0, u0, mj, gj;
  int j;
};

__device__ __forceinline__ bool close_better(const CloseKey& a, const CloseKey& b) {
  if (a.c2 != b.c2) return a.c2 < b.c2;
  if (a.c1 != b.c1) return a.c1 < b.c1;
  if (a.u1 != b.u1) return a.u1 < b.u1;
  if (a.c0 != b.c0) return a.c0 < b.c0;
  if (a.u0 != b.u0) return a.u0 < b.u0;
  if (a.mj != b.mj) return a.mj < b.mj;
  return a.gj < b.gj;
}

__device__ __forceinline__ CloseKey warp_reduce_close(CloseKey best) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    CloseKey o;
    o.c2 = __shfl_xor_sync(FULL, best.c2, off);
    o.c1 = __shfl_xor_sync(FULL, best.c1, off);
    o.u1 = __shfl_xor_sync(FULL, best.u1, off);
    o.c0 = __shfl_xor_sync(FULL, best.c0, off);
    o.u0 = __shfl_xor_sync(FULL, best.u0, off);
    o.mj = __shfl_xor_sync(FULL, best.mj, off);
    o.gj = __shfl_xor_sync(FULL, best.gj, off);
    o.j  = __shfl_xor_sync(FULL, best.j, off);
    if (close_better(o, best)) best = o;
  }
  return best;
}

template <int KS, int KM, int BUF_V, int NT, int CAP, int HS, int UNR>
__device__ __forceinline__ void encode_one_tile(
    const SyAvFusedArgs& a, const KernelIO& io, int b, uint32_t* __restrict__ bt_tile) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  constexpr int NW = L::NW;
  constexpr int N_CLOSE = (KS == 8) ? 3 : ((KS == 10) ? 2 : 1);
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int n = io.n, K = io.K;

  int bad_x = 0, bad_nf = 0;
  const int n4 = n * 4;
  const int n4_u = (n4 + NT - 1) & ~(NT - 1);
  for (int i = tid; i < n4_u; i += NT) {
    if (i < n4) {
      const float xv = load_tile_elem(io, b, i);
      L::xs()[i] = xv;
      if (!isfinite(xv)) bad_nf = 1;
      else if (!(fabsf(xv) <= X_LIMIT)) bad_x = 1;
    }
  }
  if (tid == 0) {
    F->o_state = 0;
    F->flag = 0;
    F->bad_nf = 0;
  }
  __syncthreads();
  __syncwarp(FULL);
  bad_nf = __reduce_or_sync(FULL, bad_nf);
  bad_x = __reduce_or_sync(FULL, bad_x);
  if (lane == 0) {
    if (bad_nf) atomicOr(&F->bad_nf, 1);
    if (bad_x) atomicOr(&F->flag, 1);
  }
  __syncthreads();
  if (F->bad_nf) {
    if (tid == 0) record_tile_status(io, b, -999999);
    return;
  }
  if (F->flag) {
    if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
    return;
  }

  const int h = n / 2;
  const int t0 = n - N_CLOSE;

  for (int pass = 0; pass < 2; pass++) {
    const uint32_t g_end = (uint32_t)F->o_state & L::MASK_G;
    if (!beam_steps<KS, KM, BUF_V, NT, CAP, HS, UNR>(
            a, n, pass ? t0 : n, pass ? 0 : (n - h), pass != 0, pass ? g_end : 0u, K, bt_tile)) {
      __syncthreads();
      if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
      return;
    }

    if (pass == 0) {
      const int Kcur = F->Kcur;
      const int Kcur_u = (Kcur + NT - 1) & ~(NT - 1);
      unsigned long long best = ~0ull;
      for (int k = tid; k < Kcur_u; k += NT) {
        if (k < Kcur) {
          best = min(best, ((unsigned long long)__float_as_uint(L::bM()[k]) << 32) | (unsigned long long)L::bG()[k]);
        }
      }
      __syncwarp(FULL);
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
      for (int k = tid; k < Kcur_u; k += NT) {
        if (k < Kcur && L::bG()[k] == gbest) F->besti = k;
      }
      __syncthreads();
      if (tid == 0) {
        if (best_cut >= 0x7F80000000000000ull || F->besti < 0) {
          F->flag = 1;
        } else {
          const uint32_t* const anc_final = (((n - 1) & 1) ? (bt_tile + K) : bt_tile);
          F->o_state = (int)anc_final[F->besti];
          F->flag = 0;
        }
      }
      __syncthreads();
      if (F->flag) {
        if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
        return;
      }
    }
  }

  const uint32_t g_end = (uint32_t)F->o_state & L::MASK_G;

  // Exact deterministic closure on the last N_CLOSE steps (1 fixed symbol per step).
  {
    const int Kcur = F->Kcur;
    const int Kcur_u = (Kcur + NT - 1) & ~(NT - 1);
    CloseKey best{0x7F800000u, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, -1};

    if constexpr (KS == 8) {
      const uint32_t sf0 = (g_end >> 16) & 0xFFu;
      const uint32_t sf1 = (g_end >> 8) & 0xFFu;
      const uint32_t sf2 = g_end & 0xFFu;
      const float* const xs0 = L::xs() + 4 * t0;
      const float* const xs1 = xs0 + 4;
      const float* const xs2 = xs0 + 8;
      for (int j = tid; j < Kcur_u; j += NT) {
        if (j < Kcur) {
          const uint32_t gj = L::bG()[j];
          const float mj = L::bM()[j];
          const uint32_t s0 = (gj << 8) | sf0;
          const uint32_t u0 = s0 & 0xFFFFFFu;
          const float c0 = mj + err4m(syav_word(s0 * a.K0[1], a.M1), xs0[0], xs0[1], xs0[2], xs0[3], a.K256, a.u256);
          const uint32_t s1 = (u0 << 8) | sf1;
          const uint32_t u1 = s1 & 0xFFFFFFu;
          const float c1 = c0 + err4m(syav_word(s1 * a.K0[2], a.M1), xs1[0], xs1[1], xs1[2], xs1[3], a.K256, a.u256);
          const uint32_t s2 = (u1 << 8) | sf2;
          const float c2 = c1 + err4m(syav_word(s2 * a.K0[3], a.M1), xs2[0], xs2[1], xs2[2], xs2[3], a.K256, a.u256);
          if (c2 < QINF) {
            const CloseKey cand{__float_as_uint(c2), __float_as_uint(c1), u1,
                                __float_as_uint(c0), u0, __float_as_uint(mj), gj, j};
            if (close_better(cand, best)) best = cand;
          }
        }
      }
    } else if constexpr (KS == 10) {
      const uint32_t sf1 = (g_end >> 10) & 0x3FFu;
      const uint32_t sf2 = g_end & 0x3FFu;
      const float* const xs1 = L::xs() + 4 * t0;
      const float* const xs2 = xs1 + 4;
      for (int j = tid; j < Kcur_u; j += NT) {
        if (j < Kcur) {
          const uint32_t gj = L::bG()[j];
          const float mj = L::bM()[j];
          const uint32_t s1 = (gj << 10) | sf1;
          const uint32_t u1 = s1 & 0x3FFFFFu;
          const float c1 = mj + err4m(syav_word(s1 * a.K0[2], a.M1), xs1[0], xs1[1], xs1[2], xs1[3], a.K256, a.u256);
          const uint32_t s2 = (u1 << 10) | sf2;
          const float c2 = c1 + err4m(syav_word(s2 * a.K0[3], a.M1), xs2[0], xs2[1], xs2[2], xs2[3], a.K256, a.u256);
          if (c2 < QINF) {
            const CloseKey cand{__float_as_uint(c2), __float_as_uint(c1), u1,
                                0u, 0u, __float_as_uint(mj), gj, j};
            if (close_better(cand, best)) best = cand;
          }
        }
      }
    } else {
      const uint32_t sf2 = g_end & 0xFFFu;
      const float* const xs2 = L::xs() + 4 * t0;
      for (int j = tid; j < Kcur_u; j += NT) {
        if (j < Kcur) {
          const uint32_t gj = L::bG()[j];
          const float mj = L::bM()[j];
          const uint32_t s2 = (gj << 12) | sf2;
          const float c2 = mj + err4m(syav_word(s2 * a.K0[3], a.M1), xs2[0], xs2[1], xs2[2], xs2[3], a.K256, a.u256);
          if (c2 < QINF) {
            const CloseKey cand{__float_as_uint(c2), 0u, 0u, 0u, 0u, __float_as_uint(mj), gj, j};
            if (close_better(cand, best)) best = cand;
          }
        }
      }
    }

    __syncwarp(FULL);
    best = warp_reduce_close(best);
    CloseKey* const wclose = reinterpret_cast<CloseKey*>(L::buf());
    if (lane == 0) wclose[wid] = best;
    __syncthreads();
    if (wid == 0) {
      CloseKey wb{0x7F800000u, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, -1};
      if (lane < NW) wb = wclose[lane];
      wb = warp_reduce_close(wb);
      if (lane == 0) {
        F->besti = wb.j;
        F->ub = wb.c2;
      }
    }
    __syncthreads();
  }

  uint32_t* const us = reinterpret_cast<uint32_t*>(L::buf());
  uint16_t* const syms = reinterpret_cast<uint16_t*>(L::buf() + 64);
  if (tid == 0) {
    int j = F->besti;
    if (F->ub >= 0x7F800000u || j < 0) {
      F->flag = 1;
    } else {
      if constexpr (KS == 8) {
        syms[t0 + 0] = (uint16_t)((g_end >> 16) & 0xFFu);
        syms[t0 + 1] = (uint16_t)((g_end >> 8) & 0xFFu);
        syms[t0 + 2] = (uint16_t)(g_end & 0xFFu);
      } else if constexpr (KS == 10) {
        syms[t0 + 0] = (uint16_t)((g_end >> 10) & 0x3FFu);
        syms[t0 + 1] = (uint16_t)(g_end & 0x3FFu);
      } else {
        syms[t0 + 0] = (uint16_t)(g_end & 0xFFFu);
      }
      for (int t = t0 - 1; t >= 0; t--) {
        const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
        syms[t] = (uint16_t)(entry & L::SYM_MASK);
        j = (int)(entry >> KS);
      }
      uint32_t g = g_end;
      for (int t = 0; t < n; t++) {
        g = ((g << KS) | (uint32_t)syms[t]) & L::MASK_G;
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

  const int n_u = (n + NT - 1) & ~(NT - 1);
  for (int t = tid; t < n_u; t += NT) {
    if (t < n) {
      const uint32_t prev = (t == 0) ? g_end : us[t - 1];
      const uint32_t st32 = (prev << KS) | (us[t] & L::SYM_MASK);
      io.states_out[(size_t)b * (size_t)n + (size_t)t] = (int64_t)st32;
      if (io.dec_out != nullptr || io.diff_out != nullptr) {
        const uint32_t w = syav_word(st32 * a.K0[t & 3], a.M1);
        const float dq0 = __fmul_rn(__fsub_rn((float)(w & 0xFFu), a.centre), a.unit);
        const float dq1 = __fmul_rn(__fsub_rn((float)((w >> 8) & 0xFFu), a.centre), a.unit);
        const float dq2 = __fmul_rn(__fsub_rn((float)((w >> 16) & 0xFFu), a.centre), a.unit);
        const float dq3 = __fmul_rn(__fsub_rn((float)(w >> 24), a.centre), a.unit);
        store_step_dec_diff(io, b, t, dq0, dq1, dq2, dq3);
      }
    }
  }
}

template <int KS, int KM, int BUF_V, int NT, int CAP, int HS, int MIN_BLKS, int UNR>
__global__ void __launch_bounds__(NT, MIN_BLKS) syav_fused_kern(
    const __grid_constant__ SyAvFusedArgs a,
    const __grid_constant__ KernelIO io) {
  using L = Lay<KS, KM, BUF_V, NT, CAP, HS>;
  uint32_t* const bt_tile = io.bt_pool + (size_t)blockIdx.x * (size_t)io.n * (size_t)io.K;
  bool first_iter = true;
  while (true) {
    int b;
    if (!io.persistent) {
      if (!first_iter) break;
      first_iter = false;
      b = (int)blockIdx.x;
    } else {
      if (threadIdx.x == 0) L::F()->tile_b = atomicAdd(io.tile_ctr, 1);
      __syncthreads();
      b = L::F()->tile_b;
    }
    if (b >= io.B) break;
    encode_one_tile<KS, KM, BUF_V, NT, CAP, HS, UNR>(a, io, b, bt_tile);
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------------------- on-stream exact radix retry kernel
template <int KS>
struct RetrySmem {
  static constexpr int KM = 2048;
  static constexpr int LG = 32 - KS;
  static constexpr int LB = LG - KS;
  static constexpr uint32_t MASK_G = (1u << LG) - 1u;
  static constexpr uint32_t MASK_B = (1u << LB) - 1u;
  static constexpr uint32_t SYM_MASK = (1u << KS) - 1u;
  static constexpr int HB = 11;

  float xs[NMAX * 4];
  uint32_t bG[KM];
  float bM[KM];
  uint32_t outG[KM];
  float outM[KM];
  uint32_t outBt[KM];
  int head[KM];
  uint16_t ring[KM];
  int hist[NBIN];
  unsigned long long wbest[8];
  CloseKey wclose[8];
  uint32_t us[NMAX];
  uint16_t syms[NMAX];
  int tile_b, Kcur, cnt_fin, eb, prev_acc, m_eb, o_state, besti, fail;
  unsigned umin, umax, ub;
};

template <int KS>
__global__ void __launch_bounds__(256, 1) syav_retry_kern(
    const __grid_constant__ SyAvFusedArgs a,
    const __grid_constant__ KernelIO io) {
  if (io.hdr[0] == 0) return;
  using R = RetrySmem<KS>;
  constexpr int NT = 256;
  constexpr int NW = 8;
  constexpr int N_CLOSE = (KS == 8) ? 3 : ((KS == 10) ? 2 : 1);
  R* const S = reinterpret_cast<R*>(g_smem);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int n = io.n, K = io.K, h = n / 2, t0 = n - N_CLOSE;
  uint32_t* const bt_tile = io.bt_pool + (size_t)blockIdx.x * (size_t)n * (size_t)K;
  uint32_t* const anc0 = bt_tile;
  uint32_t* const anc1 = bt_tile + K;

  while (true) {
    __syncthreads();
    if (tid == 0) {
      const int ri = atomicAdd(io.retry_ctr, 1);
      S->tile_b = (ri < io.hdr[0]) ? io.retry_idx[ri] : -1;
    }
    __syncthreads();
    const int b = S->tile_b;
    if (b < 0) break;

    const int n4 = n * 4;
    const int n4_u = (n4 + NT - 1) & ~(NT - 1);
    for (int i = tid; i < n4_u; i += NT) {
      if (i < n4) S->xs[i] = load_tile_elem(io, b, i);
    }
    if (tid == 0) { S->o_state = 0; S->fail = 0; }
    __syncthreads();

    bool tile_failed = false;
    for (int pass = 0; pass < 2 && !tile_failed; pass++) {
      const bool is_pass2 = (pass != 0);
      const int n_loop = is_pass2 ? t0 : n;
      const int shift = is_pass2 ? 0 : (n - h);
      const uint32_t g_end = (uint32_t)S->o_state & R::MASK_G;

      if (tid == 0) {
        if (is_pass2) { S->bG[0] = g_end; S->bM[0] = 0.0f; S->Kcur = 1; }
        else { S->Kcur = 0; }
      }
      __syncthreads();

      for (int t = 0; t < n_loop; t++) {
        const int ph = t & 3;
        const uint32_t Cp = a.K0[ph];
        const bool free0 = (!is_pass2) && (t == 0);
        const int Kcur = S->Kcur;
        int tx = t + shift;
        if (tx >= n) tx -= n;
        const float x0 = S->xs[4 * tx + 0], x1 = S->xs[4 * tx + 1];
        const float x2 = S->xs[4 * tx + 2], x3 = S->xs[4 * tx + 3];

        int cbits = 0;
        uint32_t cmask = 0u, cval = 0u;
        if (is_pass2) {
          const int dd = n - 1 - t;
          const int cb = R::LG - dd * KS;
          if (dd >= 1 && cb > 0) {
            cbits = cb;
            cmask = (1u << cb) - 1u;
            cval = (g_end >> (dd * KS)) & cmask;
          }
        }

        if (!free0) {
          for (int hh = tid; hh < R::KM; hh += NT) S->head[hh] = -1;
          __syncthreads();
          const int Kcur_u = (Kcur + NT - 1) & ~(NT - 1);
          for (int j = tid; j < Kcur_u; j += NT) {
            if (j < Kcur) {
              const uint32_t bk = S->bG[j] & R::MASK_B;
              S->ring[j] = (uint16_t)atomicExch(&S->head[(int)((bk * 0x9E3779B1u) >> (32 - R::HB))], j);
            }
          }
          __syncthreads();
          uint16_t rj[8];
          #pragma unroll
          for (int r = 0; r < 8; r++) {
            const int j = r * NT + tid;
            uint32_t out_j = (uint32_t)j;
            if (j < Kcur) {
              const uint32_t bk = S->bG[j] & R::MASK_B;
              uint32_t pn = (uint32_t)S->ring[j];
              while (pn != 0xFFFFu) {
                if ((S->bG[pn] & R::MASK_B) == bk) { out_j = pn; break; }
                pn = (uint32_t)S->ring[pn];
              }
              if (out_j == (uint32_t)j) {
                pn = (uint32_t)S->head[(int)((bk * 0x9E3779B1u) >> (32 - R::HB))];
                while (pn != (uint32_t)j) {
                  if ((S->bG[pn] & R::MASK_B) == bk) { out_j = pn; break; }
                  pn = (uint32_t)S->ring[pn];
                }
              }
            }
            rj[r] = (uint16_t)out_j;
          }
          __syncthreads();
          #pragma unroll
          for (int r = 0; r < 8; r++) {
            const int j = r * NT + tid;
            if (j < Kcur) S->ring[j] = rj[r];
          }
          __syncthreads();
        }

        auto is_winner = [&](uint32_t j, uint32_t gj, float Mj, uint32_t s, float cost) __attribute__((always_inline)) -> bool {
          uint32_t m = (uint32_t)S->ring[j];
          const uint32_t mb_bits = __float_as_uint(Mj);
          while (m != j) {
            const uint32_t gm = S->bG[m];
            const float Mm = S->bM[m];
            const float cm = Mm + err4m(syav_word(((gm << KS) | s) * Cp, a.M1), x0, x1, x2, x3, a.K256, a.u256);
            if (cm < cost || (cm == cost && (__float_as_uint(Mm) < mb_bits ||
                                             (__float_as_uint(Mm) == mb_bits && gm < gj)))) {
              return false;
            }
            m = (uint32_t)S->ring[m];
          }
          return true;
        };

        // mode 0: count finite + min/max cost; mode 1: 256-bin cost histogram in [c_lo, c_lo + (256<<sh));
        // mode 2: 256-bin u histogram for cu==c_lo in [u_lo, u_lo + (256<<sh)); mode 3: emit <= (c_lo, u_lo).
        auto scan_radix = [&](int mode, uint32_t c_lo, uint32_t u_lo, int sh) {
          __syncthreads();
          if (mode == 1 || mode == 2) S->hist[tid] = 0;
          if (tid == 0) {
            S->cnt_fin = 0;
            if (mode == 0) {
              S->umin = 0x7F800000u;
              S->umax = 0u;
            }
          }
          __syncthreads();
          int l_fin = 0;
          uint32_t l_min = 0x7F800000u, l_max = 0u;
          const uint32_t c_hi = (mode == 1 && sh < 24) ? (c_lo + (256u << sh) - 1u) : 0x7F7FFFFFu;
          if (free0) {
            constexpr uint32_t NG = 1u << R::LG;
            for (uint32_t u = (uint32_t)tid; u < NG; u += NT) {
              const float cst = err4m(syav_word(u * Cp, a.M1), x0, x1, x2, x3, a.K256, a.u256);
              const uint32_t cu = __float_as_uint(cst);
              if (cu < 0x7F800000u) {
                if (mode == 0) {
                  l_fin++;
                  l_min = min(l_min, cu);
                  l_max = max(l_max, cu);
                } else if (mode == 1) {
                  if (cu >= c_lo && cu <= c_hi) {
                    const uint32_t bi = (cu - c_lo) >> sh;
                    if (bi < (uint32_t)NBIN) atomicAdd(&S->hist[(int)bi], 1);
                  }
                } else if (mode == 2) {
                  if (cu == c_lo && u >= u_lo) {
                    const uint32_t bi = (u - u_lo) >> sh;
                    if (bi < (uint32_t)NBIN) atomicAdd(&S->hist[(int)bi], 1);
                  }
                } else {
                  if (cu < c_lo || (cu == c_lo && u <= u_lo)) {
                    const int pos = atomicAdd(&S->cnt_fin, 1);
                    if (pos < K) { S->outG[pos] = u; S->outM[pos] = cst; S->outBt[pos] = u; }
                  }
                }
              }
            }
          } else {
            const uint32_t n_valid = 1u << (KS - cbits);
            const uint64_t total = (uint64_t)Kcur * (uint64_t)n_valid;
            const uint64_t total_u = (total + NT - 1) & ~((uint64_t)NT - 1);
            for (uint64_t idx = (uint64_t)tid; idx < total_u; idx += NT) {
              if (idx < total) {
                const uint32_t j = (uint32_t)(idx / n_valid);
                const uint32_t si = (uint32_t)(idx - (uint64_t)j * n_valid);
                const uint32_t s = (cbits == 0) ? si : ((si << cbits) | cval);
                const uint32_t gj = S->bG[j];
                const float Mj = S->bM[j];
                const float cst = Mj + err4m(syav_word(((gj << KS) | s) * Cp, a.M1), x0, x1, x2, x3, a.K256, a.u256);
                const uint32_t cu = __float_as_uint(cst);
                if (cu < 0x7F800000u) {
                  bool need_chk = (mode == 0);
                  if (mode == 1) need_chk = (cu >= c_lo && cu <= c_hi);
                  else if (mode == 2) need_chk = (cu == c_lo);
                  else if (mode == 3) need_chk = (cu <= c_lo);
                  if (need_chk) {
                    const uint32_t u = ((gj & R::MASK_B) << KS) | s;
                    bool pass_u = true;
                    if (mode == 2) pass_u = (u >= u_lo && ((u - u_lo) >> sh) < (uint32_t)NBIN);
                    else if (mode == 3) pass_u = (cu < c_lo || u <= u_lo);
                    if (pass_u && is_winner(j, gj, Mj, s, cst)) {
                      if (mode == 0) {
                        l_fin++;
                        l_min = min(l_min, cu);
                        l_max = max(l_max, cu);
                      } else if (mode == 1) {
                        const uint32_t bi = (cu - c_lo) >> sh;
                        if (bi < (uint32_t)NBIN) atomicAdd(&S->hist[(int)bi], 1);
                      } else if (mode == 2) {
                        atomicAdd(&S->hist[(int)((u - u_lo) >> sh)], 1);
                      } else {
                        const int pos = atomicAdd(&S->cnt_fin, 1);
                        if (pos < K) { S->outG[pos] = u; S->outM[pos] = cst; S->outBt[pos] = (j << KS) | s; }
                      }
                    }
                  }
                }
              }
            }
          }
          if (mode == 0) {
            __syncwarp(FULL);
            l_fin = __reduce_add_sync(FULL, l_fin);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
              l_max = max(l_max, __shfl_xor_sync(FULL, l_max, off));
            }
            if (lane == 0) {
              if (l_fin) atomicAdd(&S->cnt_fin, l_fin);
              atomicMin(&S->umin, l_min);
              atomicMax(&S->umax, l_max);
            }
          }
          __syncthreads();
        };

        scan_radix(0, 0u, R::MASK_G, 0);
        const int n_fin = S->cnt_fin;
        if (n_fin <= 0) {
          if (tid == 0) record_tile_status(io, b, -(t + 1));
          tile_failed = true;
          break;
        }

        uint32_t T_cut = 0x7F800000u;
        uint32_t u_cut = R::MASK_G;
        if (n_fin > K) {
          uint32_t c_lo = S->umin;
          const uint32_t c_max = S->umax;
          int need = K;
          int m_eb = n_fin;
          if (c_max > c_lo) {
            int sh = hist_shift(c_max - c_lo + 1u);
            while (true) {
              scan_radix(1, c_lo, 0u, sh);
              if (wid == 0) {
                int ebl, prev, meb;
                scan_hist256_raw(S->hist, need, lane, ebl, prev, meb);
                if (lane == 0) { S->eb = ebl; S->prev_acc = prev; S->m_eb = meb; }
              }
              __syncthreads();
              c_lo += (uint32_t)S->eb << sh;
              need -= S->prev_acc;
              m_eb = S->m_eb;
              if (sh == 0 || m_eb == need) break;
              sh = (sh > 8) ? (sh - 8) : 0;
            }
            if (m_eb == need && sh > 0) {
              T_cut = c_lo + ((1u << sh) - 1u);
            } else {
              T_cut = c_lo;
            }
          } else {
            T_cut = c_lo;
          }
          if (m_eb > need) {
            uint32_t u_lo = 0u;
            int u_sh = (R::LG > 16) ? 16 : 8;
            while (true) {
              scan_radix(2, T_cut, u_lo, u_sh);
              if (wid == 0) {
                int ebl, prev, meb;
                scan_hist256_raw(S->hist, need, lane, ebl, prev, meb);
                if (lane == 0) { S->eb = ebl; S->prev_acc = prev; S->m_eb = meb; }
              }
              __syncthreads();
              u_lo += (uint32_t)S->eb << u_sh;
              need -= S->prev_acc;
              m_eb = S->m_eb;
              if (u_sh == 0 || m_eb == need) break;
              u_sh = (u_sh > 8) ? (u_sh - 8) : 0;
            }
            u_cut = (u_sh > 0 && m_eb == need) ? (u_lo + ((1u << u_sh) - 1u)) : u_lo;
          }
        }

        scan_radix(3, T_cut, u_cut, 0);
        const int next_K = min(n_fin, K);
        const int next_Ku = (next_K + NT - 1) & ~(NT - 1);
        uint32_t* dst_ptr = nullptr;
        const uint32_t* src_anc = nullptr;
        int anc_mode = 0;
        if (is_pass2) { anc_mode = 0; dst_ptr = bt_tile + (size_t)t * (size_t)K; }
        else if (t < h - 1) { anc_mode = 1; }
        else if (t == h - 1) { anc_mode = 2; dst_ptr = (t & 1) ? anc1 : anc0; }
        else { anc_mode = 3; src_anc = ((t - 1) & 1) ? anc1 : anc0; dst_ptr = (t & 1) ? anc1 : anc0; }

        for (int k = tid; k < next_Ku; k += NT) {
          if (k < next_K) {
            S->bG[k] = S->outG[k];
            S->bM[k] = S->outM[k];
            if (anc_mode == 0) dst_ptr[k] = S->outBt[k];
            else if (anc_mode == 2) dst_ptr[k] = S->outG[k];
            else if (anc_mode == 3) dst_ptr[k] = src_anc[S->outBt[k] >> KS];
          }
        }
        if (tid == 0) S->Kcur = next_K;
        __syncthreads();
      }
      if (tile_failed) break;

      if (!is_pass2) {
        const int Kcur = S->Kcur;
        const int Kcur_u = (Kcur + NT - 1) & ~(NT - 1);
        unsigned long long best = ~0ull;
        for (int k = tid; k < Kcur_u; k += NT) {
          if (k < Kcur) {
            best = min(best, ((unsigned long long)__float_as_uint(S->bM[k]) << 32) | (unsigned long long)S->bG[k]);
          }
        }
        __syncwarp(FULL);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
        if (lane == 0) S->wbest[wid] = best;
        if (tid == 0) S->besti = -1;
        __syncthreads();
        if (wid == 0) {
          best = (lane < NW) ? S->wbest[lane] : ~0ull;
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(FULL, best, off));
          if (lane == 0) S->wbest[0] = best;
        }
        __syncthreads();
        const unsigned long long best_cut = S->wbest[0];
        const uint32_t gbest = (uint32_t)best_cut;
        for (int k = tid; k < Kcur_u; k += NT) {
          if (k < Kcur && S->bG[k] == gbest) S->besti = k;
        }
        __syncthreads();
        if (tid == 0) {
          if (best_cut >= 0x7F80000000000000ull || S->besti < 0) {
            io.status_out[b] = -n;
            S->fail = 1;
          } else {
            const uint32_t* const anc_final = (((n - 1) & 1) ? anc1 : anc0);
            S->o_state = (int)anc_final[S->besti];
          }
        }
        __syncthreads();
        if (S->fail) { tile_failed = true; break; }
      }
    }
    if (tile_failed) continue;

    const uint32_t g_end = (uint32_t)S->o_state & R::MASK_G;
    const int Kcur = S->Kcur;
    const int Kcur_u = (Kcur + NT - 1) & ~(NT - 1);
    CloseKey best{0x7F800000u, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, -1};
    if constexpr (KS == 8) {
      const uint32_t sf0 = (g_end >> 16) & 0xFFu, sf1 = (g_end >> 8) & 0xFFu, sf2 = g_end & 0xFFu;
      const float* const xs0 = S->xs + 4 * t0;
      for (int j = tid; j < Kcur_u; j += NT) {
        if (j < Kcur) {
          const uint32_t gj = S->bG[j];
          const float mj = S->bM[j];
          const uint32_t s0 = (gj << 8) | sf0, u0 = s0 & 0xFFFFFFu;
          const float c0 = mj + err4m(syav_word(s0 * a.K0[1], a.M1), xs0[0], xs0[1], xs0[2], xs0[3], a.K256, a.u256);
          const uint32_t s1 = (u0 << 8) | sf1, u1 = s1 & 0xFFFFFFu;
          const float c1 = c0 + err4m(syav_word(s1 * a.K0[2], a.M1), xs0[4], xs0[5], xs0[6], xs0[7], a.K256, a.u256);
          const uint32_t s2 = (u1 << 8) | sf2;
          const float c2 = c1 + err4m(syav_word(s2 * a.K0[3], a.M1), xs0[8], xs0[9], xs0[10], xs0[11], a.K256, a.u256);
          if (c2 < QINF) {
            const CloseKey cand{__float_as_uint(c2), __float_as_uint(c1), u1,
                                __float_as_uint(c0), u0, __float_as_uint(mj), gj, j};
            if (close_better(cand, best)) best = cand;
          }
        }
      }
    } else if constexpr (KS == 10) {
      const uint32_t sf1 = (g_end >> 10) & 0x3FFu, sf2 = g_end & 0x3FFu;
      const float* const xs1 = S->xs + 4 * t0;
      for (int j = tid; j < Kcur_u; j += NT) {
        if (j < Kcur) {
          const uint32_t gj = S->bG[j];
          const float mj = S->bM[j];
          const uint32_t s1 = (gj << 10) | sf1, u1 = s1 & 0x3FFFFFu;
          const float c1 = mj + err4m(syav_word(s1 * a.K0[2], a.M1), xs1[0], xs1[1], xs1[2], xs1[3], a.K256, a.u256);
          const uint32_t s2 = (u1 << 10) | sf2;
          const float c2 = c1 + err4m(syav_word(s2 * a.K0[3], a.M1), xs1[4], xs1[5], xs1[6], xs1[7], a.K256, a.u256);
          if (c2 < QINF) {
            const CloseKey cand{__float_as_uint(c2), __float_as_uint(c1), u1, 0u, 0u, __float_as_uint(mj), gj, j};
            if (close_better(cand, best)) best = cand;
          }
        }
      }
    } else {
      const uint32_t sf2 = g_end & 0xFFFu;
      const float* const xs2 = S->xs + 4 * t0;
      for (int j = tid; j < Kcur_u; j += NT) {
        if (j < Kcur) {
          const uint32_t gj = S->bG[j];
          const float mj = S->bM[j];
          const uint32_t s2 = (gj << 12) | sf2;
          const float c2 = mj + err4m(syav_word(s2 * a.K0[3], a.M1), xs2[0], xs2[1], xs2[2], xs2[3], a.K256, a.u256);
          if (c2 < QINF) {
            const CloseKey cand{__float_as_uint(c2), 0u, 0u, 0u, 0u, __float_as_uint(mj), gj, j};
            if (close_better(cand, best)) best = cand;
          }
        }
      }
    }
    __syncwarp(FULL);
    best = warp_reduce_close(best);
    if (lane == 0) S->wclose[wid] = best;
    __syncthreads();
    if (wid == 0) {
      CloseKey wb{0x7F800000u, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, 0x7F800000u, 0xFFFFFFFFu, -1};
      if (lane < NW) wb = S->wclose[lane];
      wb = warp_reduce_close(wb);
      if (lane == 0) { S->besti = wb.j; S->ub = wb.c2; }
    }
    __syncthreads();

    if (tid == 0) {
      int j = S->besti;
      if (S->ub >= 0x7F800000u || j < 0) {
        record_tile_status(io, b, -n);
        S->fail = 1;
      } else {
        if constexpr (KS == 8) {
          S->syms[t0 + 0] = (uint16_t)((g_end >> 16) & 0xFFu);
          S->syms[t0 + 1] = (uint16_t)((g_end >> 8) & 0xFFu);
          S->syms[t0 + 2] = (uint16_t)(g_end & 0xFFu);
        } else if constexpr (KS == 10) {
          S->syms[t0 + 0] = (uint16_t)((g_end >> 10) & 0x3FFu);
          S->syms[t0 + 1] = (uint16_t)(g_end & 0x3FFu);
        } else {
          S->syms[t0 + 0] = (uint16_t)(g_end & 0xFFFu);
        }
        for (int t = t0 - 1; t >= 0; t--) {
          const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
          S->syms[t] = (uint16_t)(entry & R::SYM_MASK);
          j = (int)(entry >> KS);
        }
        uint32_t g = g_end;
        for (int t = 0; t < n; t++) {
          g = ((g << KS) | (uint32_t)S->syms[t]) & R::MASK_G;
          S->us[t] = g;
        }
        S->fail = 0;
      }
    }
    __syncthreads();
    if (S->fail) continue;

    const int n_u = (n + NT - 1) & ~(NT - 1);
    for (int t = tid; t < n_u; t += NT) {
      if (t < n) {
        const uint32_t prev = (t == 0) ? g_end : S->us[t - 1];
        const uint32_t st32 = (prev << KS) | (S->us[t] & R::SYM_MASK);
        io.states_out[(size_t)b * (size_t)n + (size_t)t] = (int64_t)st32;
        if (io.dec_out != nullptr || io.diff_out != nullptr) {
          const uint32_t w = syav_word(st32 * a.K0[t & 3], a.M1);
          const float dq0 = __fmul_rn(__fsub_rn((float)(w & 0xFFu), a.centre), a.unit);
          const float dq1 = __fmul_rn(__fsub_rn((float)((w >> 8) & 0xFFu), a.centre), a.unit);
          const float dq2 = __fmul_rn(__fsub_rn((float)((w >> 16) & 0xFFu), a.centre), a.unit);
          const float dq3 = __fmul_rn(__fsub_rn((float)(w >> 24), a.centre), a.unit);
          store_step_dec_diff(io, b, t, dq0, dq1, dq2, dq3);
        }
      }
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------------------- host plumbing

struct DevInfo {
  int max_smem = 0;
  int smem_per_sm = 0;
  int sm_count = 0;
  bool sm120_or_121 = false;
  bool valid = false;
};

struct BeamWorkspace {
  int dev = -1;
  std::mutex mu;
  torch::Tensor bt;
  int64_t bt_cap = 0;
  torch::Tensor meta;   // [4] int32: [0] = retry_cnt, [1] = unused, [2] = tile_ctr, [3] = retry_ctr
  torch::Tensor retry;  // [retry_cap] int32
  int64_t retry_cap = 0;

  explicit BeamWorkspace(int device_idx) : dev(device_idx) {}

  ~BeamWorkspace() {
    try {
      if (dev >= 0) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
        bt.reset();
        meta.reset();
        retry.reset();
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
  int major, minor;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  di.sm120_or_121 = major == 12 && (minor == 0 || minor == 1);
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
  TORCH_CHECK(e == cudaSuccess, "syav_fused: shared memory setup failed (", cudaGetErrorString(e), ")");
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
  if (!sp) sp = std::make_shared<BeamWorkspace>(dev);
  return sp;
}

static SyAvFusedArgs make_args(int64_t C0, int64_t C1, const at::Tensor& fv, double centre, double unit, float tmul) {
  torch::Tensor fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                             ? fv
                             : fv.to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* f = fv_cpu.data_ptr<int64_t>();
  SyAvFusedArgs a{};
  a.K0[0] = (uint32_t)(C0 & 0xFFFFFFFFll);
  a.K0[1] = (uint32_t)(C1 & 0xFFFFFFFFll);
  a.K0[2] = (uint32_t)(f[0] & 0xFFFFFFFFll);
  a.K0[3] = (uint32_t)(f[1] & 0xFFFFFFFFll);
  const uint32_t C2 = (uint32_t)(f[2] & 0xFFFFFFFFll);
  a.M1 = (uint32_t)(f[3] & 0xFFFFFFFFll);
  const uint32_t M2 = (uint32_t)(f[4] & 0xFFFFFFFFll);
  const int64_t rflag = f[5];
  const int R5 = (int)(rflag & 31);
  const int a6 = (int)((rflag >> 8) & 1);
  const double c256_d = 256.0 * centre;
  const int64_t c256 = llround(c256_d);
  const bool centre_ok = std::isfinite(centre) && (std::fabs(c256_d - (double)c256) == 0.0);
  const bool unit_ok = std::isfinite(unit) && (unit > 0.0);
  a.K256 = (float)(8388608.0 + (double)c256);
  a.u256 = (float)unit / 256.0f;
  a.centre = (float)centre;
  a.unit = (float)unit;
  a.tmul = tmul;

  int std_ok = (a6 == 1 && C2 == 0u && M2 == 0u && R5 == 0 && (rflag & ~0x11Fll) == 0 &&
                a.M1 == STD_M1 && centre_ok && unit_ok) ? 1 : 0;
  for (int i = 0; i < 4; i++) {
    if (a.K0[i] != STD_K0[i]) std_ok = 0;
  }
  a.is_std_fv = std_ok;
  return a;
}

template <int KS, int KM, int BUF_V, int NT, int CAP, int HS, int MIN_BLKS, int UNR>
static void dispatch_one(
    int dev, cudaStream_t stream, const DevInfo& di, const torch::Device& tdev, BeamWorkspace& ws,
    const float* Xp, int B, int n, int K, const SyAvFusedArgs& a,
    int64_t* states_p, float* dec_p, float* diff_p, const float* s_row_p,
    int* status_p, int* status_acc_p, int64_t x_row_stride, int64_t dec_row_stride) {
  constexpr int smem = Lay<KS, KM, BUF_V, NT, CAP, HS>::total;
  constexpr int retry_smem = (int)((sizeof(RetrySmem<KS>) + 15) & ~15);
  auto kern = syav_fused_kern<KS, KM, BUF_V, NT, CAP, HS, MIN_BLKS, UNR>;
  auto rkern = syav_retry_kern<KS>;
  TORCH_CHECK(smem <= di.max_smem, "syav_fused: required SMEM ", smem, " exceeds opt-in limit ", di.max_smem);
  TORCH_CHECK(retry_smem <= di.max_smem, "syav_fused: retry SMEM ", retry_smem, " exceeds opt-in limit ", di.max_smem);
  const int active_blks = configure_kernel(dev, reinterpret_cast<const void*>(kern), smem, NT);
  (void)configure_kernel(dev, reinterpret_cast<const void*>(rkern), retry_smem, 256);

  const int nres = std::max(1, di.sm_count * active_blks);
  const bool persistent = (B > nres);
  const int grid = persistent ? nres : B;
  const int retry_grid = std::min(grid, std::min(B, std::max(1, di.sm_count)));

  ws.ensure((int64_t)grid * (int64_t)n * (int64_t)K, (int64_t)B, tdev);

  int* meta_p = ws.meta.data_ptr<int>();
  C10_CUDA_CHECK(cudaMemsetAsync(meta_p, 0, 4 * sizeof(int), stream));
  KernelIO io{};
  io.X = Xp;
  io.bt_pool = reinterpret_cast<uint32_t*>(ws.bt.data_ptr<int>());
  io.states_out = states_p;
  io.dec_out = dec_p;
  io.diff_out = diff_p;
  io.s_row = s_row_p;
  io.status_out = status_p;
  io.status_acc = status_acc_p;
  io.tile_ctr = meta_p + 2;
  io.retry_ctr = meta_p + 3;
  io.hdr = meta_p;
  io.retry_idx = ws.retry.data_ptr<int>();
  io.x_row_stride = x_row_stride;
  io.dec_row_stride = dec_row_stride;
  io.B = B;
  io.n = n;
  io.K = K;
  io.persistent = persistent ? 1 : 0;

  kern<<<grid, NT, smem, stream>>>(a, io);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  rkern<<<retry_grid, 256, retry_smem, stream>>>(a, io);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int KS>
static void dispatch_ks(
    int dev, cudaStream_t stream, const DevInfo& di, const torch::Device& tdev, BeamWorkspace& ws,
    const float* Xp, int B, int n, int K, const SyAvFusedArgs& a,
    int64_t* states_p, float* dec_p, float* diff_p, const float* s_row_p,
    int* status_p, int* status_acc_p, int64_t x_row_stride, int64_t dec_row_stride) {
  if constexpr (KS == 12) {
    if (di.sm120_or_121 && K == 128 && B > di.sm_count) {
      // Match the K <= 512 hit capacity below. It controls all_fit, mate
      // and overflow retries, hence the thresholds used by t3_e01_cap.
      dispatch_one<KS, 128, 2048, 256, 64, 512, 4, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
    } else if (K <= 512) {
      if (B <= di.sm_count) {
        dispatch_one<KS, 512, 2048, 1024, 96, 2048, 1, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else if (B <= 3 * di.sm_count) {
        dispatch_one<KS, 512, 2048, 512, 96, 2048, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else {
        dispatch_one<KS, 512, 2048, 256, 96, 1024, 4, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      }
    } else if (K <= 1024) {
      if (B <= di.sm_count) {
        dispatch_one<KS, 1024, 2048, 1024, 64, 2048, 1, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else {
        dispatch_one<KS, 1024, 2048, 512, 96, 2048, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      }
    } else {
      constexpr int smem_512 = Lay<KS, 2048, 4096, 512, 96, 2048>::total;
      const bool two_blk_fits = (2 * (smem_512 + 1024) <= di.smem_per_sm);
      if (B <= di.sm_count || !two_blk_fits) {
        dispatch_one<KS, 2048, 4096, 1024, 64, 2048, 1, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else {
        dispatch_one<KS, 2048, 4096, 512, 96, 2048, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      }
    }
  } else if constexpr (KS == 10) {
    if (K <= 512) {
      if (B <= 2 * di.sm_count) {
        dispatch_one<KS, 1024, 2048, 512, 96, 2048, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else {
        dispatch_one<KS, 512, 1024, 256, 96, 1024, 4, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      }
    } else if (K <= 1024) {
      if (B <= di.sm_count) {
        dispatch_one<KS, 1024, 2048, 1024, 64, 2048, 1, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else {
        dispatch_one<KS, 1024, 2048, 512, 96, 2048, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      }
    } else {
      constexpr int smem_512 = Lay<KS, 2048, 4096, 512, 96, 2048>::total;
      const bool two_blk_fits = (2 * (smem_512 + 1024) <= di.smem_per_sm);
      if (B <= di.sm_count || !two_blk_fits) {
        dispatch_one<KS, 2048, 4096, 1024, 64, 2048, 1, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else {
        dispatch_one<KS, 2048, 4096, 512, 96, 2048, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      }
    }
  } else {
    if (K <= 512) {
      if (B <= 2 * di.sm_count) {
        dispatch_one<KS, 1024, 2048, 512, 96, 2048, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else {
        dispatch_one<KS, 512, 1024, 256, 96, 1024, 4, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      }
    } else if (K <= 1024) {
      dispatch_one<KS, 1024, 2048, 512, 96, 2048, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
    } else {
      constexpr int smem_512 = Lay<KS, 2048, 4096, 512, 96, 2048>::total;
      const bool two_blk_fits = (2 * (smem_512 + 1024) <= di.smem_per_sm);
      // A larger hit buffer avoids re-expansion with parent rings when
      // the raw hit count briefly exceeds 2*K on one-block-per-SM devices.
      constexpr int smem_5120 = Lay<KS, 2048, 5120, 1024, 64, 4096>::total;
      static_assert(smem_5120 <= 99 * 1024, "t2 keep=2048 must fit the 99 KiB opt-in limit");
      if (di.sm120_or_121 && K == 2048 && !two_blk_fits && smem_5120 <= di.max_smem) {
        dispatch_one<KS, 2048, 5120, 1024, 64, 4096, 1, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else if (B <= di.sm_count || !two_blk_fits) {
        dispatch_one<KS, 2048, 4096, 1024, 64, 2048, 1, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      } else {
        dispatch_one<KS, 2048, 4096, 512, 96, 2048, 2, 2>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
      }
    }
  }
}

static void dispatch_syav(
    int64_t kS, int dev, cudaStream_t stream, const DevInfo& di, const torch::Device& tdev, BeamWorkspace& ws,
    const float* Xp, int B, int n, int K, const SyAvFusedArgs& a,
    int64_t* states_p, float* dec_p, float* diff_p, const float* s_row_p,
    int* status_p, int* status_acc_p, int64_t x_row_stride, int64_t dec_row_stride) {
  if (kS == 8) {
    dispatch_ks<8>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
  } else if (kS == 10) {
    dispatch_ks<10>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
  } else {
    dispatch_ks<12>(dev, stream, di, tdev, ws, Xp, B, n, K, a, states_p, dec_p, diff_p, s_row_p, status_p, status_acc_p, x_row_stride, dec_row_stride);
  }
}

}  // namespace

// Asynchronous tail-biting encode (both passes, zero host cudaStreamSynchronize) of targets X [B, n, 4]
// (CUDA fp32; n a multiple of 8 in 8..64) for FITQ 1.0 SyAv codes (L = 32, kS in {8, 10, 12}, K in 1..2048).
// Optional `out_dec` ([B, n, 4] contiguous CUDA fp32) receives bit-exact decoded weights when provided.
// Optional `status_acc` ([1] contiguous CUDA int32) accumulates fault bitmask without per-tile status[B].
std::vector<torch::Tensor> encode_tiles(
    torch::Tensor X, int64_t kS, int64_t K, int64_t C0, int64_t C1, torch::Tensor fv,
    double centre, double unit, c10::optional<torch::Tensor> out_dec = c10::nullopt,
    c10::optional<torch::Tensor> status_acc = c10::nullopt) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
              "syav_fused: X must be a non-empty CUDA float32 [B, n, 4]");
  TORCH_CHECK(X.size(0) <= std::numeric_limits<int>::max(), "syav_fused: batch size exceeds int32 range");
  TORCH_CHECK(X.size(1) >= 8 && X.size(1) <= NMAX && (X.size(1) & 7) == 0,
              "syav_fused: n must be a multiple of 8 in 8..64");
  TORCH_CHECK(kS == 8 || kS == 10 || kS == 12, "syav_fused: kS must be 8, 10 or 12");
  TORCH_CHECK(K >= 1 && K <= 2048, "syav_fused: K must be in 1..2048");
  TORCH_CHECK(fv.numel() == 6, "syav_fused: fv must hold 6 int64 values");

  const int B = static_cast<int>(X.size(0));
  const int n = static_cast<int>(X.size(1));
  float* dec_p = nullptr;
  if (out_dec.has_value() && out_dec->defined()) {
    const auto& dec = *out_dec;
    TORCH_CHECK(dec.is_cuda() && dec.dtype() == torch::kFloat32 && dec.is_contiguous() &&
                    dec.dim() == 3 && dec.size(0) == B && dec.size(1) == n && dec.size(2) == 4 &&
                    dec.device() == X.device(),
                "syav_fused: out_dec must be contiguous CUDA float32 [B, n, 4] on X.device()");
    dec_p = dec.data_ptr<float>();
  }
  int* status_acc_p = nullptr;
  if (status_acc.has_value() && status_acc->defined()) {
    const auto& sa = *status_acc;
    TORCH_CHECK(sa.is_cuda() && sa.dtype() == torch::kInt32 && sa.is_contiguous() &&
                    sa.numel() >= 1 && sa.device() == X.device(),
                "syav_fused: status_acc must be contiguous CUDA int32 [>=1] on X.device()");
    status_acc_p = sa.data_ptr<int>();
  }

  const at::cuda::OptionalCUDAGuard device_guard(X.device());
  const int dev = X.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  auto Xc = X.is_contiguous() ? X : X.contiguous();
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
  auto states = torch::empty({B, n}, opts_i64);

  const float tmul = (kS == 12) ? 1.26f : ((kS == 8) ? 1.22f : ((K >= 1024) ? 1.16f : 1.26f));
  const SyAvFusedArgs a = make_args(C0, C1, fv, centre, unit, tmul);
  if (!a.is_std_fv) {
    if (status_acc_p != nullptr) {
      status_acc->bitwise_or_(4);
      return {states, *status_acc};
    }
    return {states, torch::ones({B}, opts_i32)};
  }

  torch::Tensor status;
  int* status_p = nullptr;
  if (status_acc_p == nullptr) {
    status = torch::zeros({B}, opts_i32);
    status_p = status.data_ptr<int>();
  } else {
    status = *status_acc;
  }
  const DevInfo di = get_dev_info(dev);
  auto ws = get_workspace(dev, stream);
  std::lock_guard<std::mutex> ws_lock(ws->mu);
  dispatch_syav(kS, dev, stream, di, X.device(), *ws, Xc.data_ptr<float>(), B, n, (int)K, a,
                states.data_ptr<int64_t>(), dec_p, nullptr, nullptr, status_p, status_acc_p, 0, 0);
  return {states, status};
}

std::vector<torch::Tensor> encode_tiles_ldlq(
    torch::Tensor X_raw, torch::Tensor s_row, int64_t kS, int64_t K, int64_t C0, int64_t C1,
    torch::Tensor fv, double centre, double unit,
    c10::optional<torch::Tensor> out_dec = c10::nullopt,
    c10::optional<torch::Tensor> diff_out = c10::nullopt,
    c10::optional<torch::Tensor> status_acc = c10::nullopt) {
  TORCH_CHECK(X_raw.is_cuda() && X_raw.dtype() == torch::kFloat32,
              "syav_fused: X_raw must be CUDA float32");
  int64_t m_rows = 0, x_row_stride = 16;
  torch::Tensor X_use = X_raw;
  if (X_raw.dim() == 2) {
    TORCH_CHECK(X_raw.size(1) == 16 && X_raw.size(0) > 0 && (X_raw.size(0) % 16) == 0,
                "syav_fused: 2D X_raw must have shape [B*16, 16]");
    m_rows = X_raw.size(0);
    if (X_raw.stride(1) != 1) {
      X_use = X_raw.contiguous();
      x_row_stride = 16;
    } else {
      x_row_stride = X_raw.stride(0);
    }
  } else if (X_raw.dim() == 3) {
    TORCH_CHECK(X_raw.size(0) > 0 && X_raw.size(1) == 16 && X_raw.size(2) == 16,
                "syav_fused: 3D X_raw must have shape [B, 16, 16]");
    m_rows = X_raw.size(0) * 16;
    if (!X_raw.is_contiguous()) X_use = X_raw.contiguous();
    x_row_stride = 16;
  } else {
    TORCH_CHECK(false, "syav_fused: X_raw must be 2D [B*16, 16] or 3D [B, 16, 16]");
  }
  const int64_t B64 = m_rows / 16;
  TORCH_CHECK(B64 <= std::numeric_limits<int>::max(), "syav_fused: batch size exceeds int32 range");
  const int B = static_cast<int>(B64);
  constexpr int n = 64;
  TORCH_CHECK(s_row.is_cuda() && s_row.dtype() == torch::kFloat32 && s_row.device() == X_raw.device() &&
              s_row.numel() == m_rows,
              "syav_fused: s_row must be CUDA float32 with B*16 elements on X_raw's device");
  auto sr = s_row.reshape({m_rows}).contiguous();
  TORCH_CHECK(kS == 8 || kS == 10 || kS == 12, "syav_fused: kS must be 8, 10 or 12");
  TORCH_CHECK(K >= 1 && K <= 2048, "syav_fused: K must be in 1..2048");
  TORCH_CHECK(fv.numel() == 6, "syav_fused: fv must hold 6 int64 values");

  float* dec_p = nullptr;
  int64_t dec_row_stride = 16;
  if (out_dec.has_value() && out_dec->defined()) {
    const auto& od = *out_dec;
    TORCH_CHECK(od.is_cuda() && od.dtype() == torch::kFloat32 && od.device() == X_raw.device(),
                "syav_fused: out_dec must be CUDA float32 on X_raw's device");
    if (od.dim() == 2) {
      TORCH_CHECK(od.size(0) == m_rows && od.size(1) == 16 && od.stride(1) == 1,
                  "syav_fused: 2D out_dec must be [B*16, 16] with stride(1)==1");
      dec_row_stride = od.stride(0);
    } else if (od.dim() == 3) {
      TORCH_CHECK(od.is_contiguous() && od.size(0) == B && od.size(1) == 16 && od.size(2) == 16,
                  "syav_fused: 3D out_dec must be contiguous [B, 16, 16]");
      dec_row_stride = 16;
    } else {
      TORCH_CHECK(false, "syav_fused: out_dec must be [B*16, 16] or [B, 16, 16]");
    }
    dec_p = od.data_ptr<float>();
  }
  float* diff_p = nullptr;
  if (diff_out.has_value() && diff_out->defined()) {
    const auto& df = *diff_out;
    TORCH_CHECK(df.is_cuda() && df.dtype() == torch::kFloat32 && df.is_contiguous() &&
                df.device() == X_raw.device() && df.numel() == m_rows * 16,
                "syav_fused: diff_out must be contiguous CUDA float32 with B*256 elements on X_raw's device");
    diff_p = df.data_ptr<float>();
  }
  int* status_acc_p = nullptr;
  if (status_acc.has_value() && status_acc->defined()) {
    const auto& sa = *status_acc;
    TORCH_CHECK(sa.is_cuda() && sa.dtype() == torch::kInt32 && sa.is_contiguous() &&
                sa.numel() >= 1 && sa.device() == X_raw.device(),
                "syav_fused: status_acc must be contiguous CUDA int32 [>=1] on X_raw's device");
    status_acc_p = sa.data_ptr<int>();
  }

  const at::cuda::OptionalCUDAGuard device_guard(X_raw.device());
  const int dev = X_raw.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X_raw.device());
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X_raw.device());
  auto states = torch::empty({B, n}, opts_i64);

  const float tmul = (kS == 12) ? 1.26f : ((kS == 8) ? 1.22f : ((K >= 1024) ? 1.16f : 1.26f));
  const SyAvFusedArgs a = make_args(C0, C1, fv, centre, unit, tmul);
  if (!a.is_std_fv) {
    if (status_acc_p != nullptr) {
      status_acc->bitwise_or_(4);
      return {states, *status_acc};
    }
    return {states, torch::ones({B}, opts_i32)};
  }

  torch::Tensor status;
  int* status_p = nullptr;
  if (status_acc_p == nullptr) {
    status = torch::zeros({B}, opts_i32);
    status_p = status.data_ptr<int>();
  } else {
    status = *status_acc;
  }
  const DevInfo di = get_dev_info(dev);
  auto ws = get_workspace(dev, stream);
  std::lock_guard<std::mutex> ws_lock(ws->mu);
  dispatch_syav(kS, dev, stream, di, X_raw.device(), *ws, X_use.data_ptr<float>(), B, n, (int)K, a,
                states.data_ptr<int64_t>(), dec_p, diff_p, sr.data_ptr<float>(),
                status_p, status_acc_p, x_row_stride, dec_row_stride);
  return {states, status};
}

void clear_workspace() {
  std::map<std::pair<int, uintptr_t>, std::shared_ptr<BeamWorkspace>> old;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    old.swap(g_ws);
  }
  old.clear();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode_tiles", &encode_tiles,
        py::arg("X"), py::arg("kS"), py::arg("K"), py::arg("C0"), py::arg("C1"),
        py::arg("fv"), py::arg("centre"), py::arg("unit"),
        py::arg("out_dec") = c10::nullopt, py::arg("status_acc") = c10::nullopt,
        "FITQ 1.0 SyAv fused 2-pass beam Viterbi encoder (asynchronous, optional fused out_dec & status_acc)");
  m.def("encode_tiles_ldlq", &encode_tiles_ldlq,
        py::arg("X_raw"), py::arg("s_row"), py::arg("kS"), py::arg("K"), py::arg("C0"), py::arg("C1"),
        py::arg("fv"), py::arg("centre"), py::arg("unit"),
        py::arg("out_dec") = c10::nullopt, py::arg("diff_out") = c10::nullopt,
        py::arg("status_acc") = c10::nullopt,
        "Fused row-major 16x16 LDLQ scale/encode/dequant/diff SyAv encoder");
  m.def("clear_workspace", &clear_workspace, "Release persistent per-stream CUDA workspaces");
}
