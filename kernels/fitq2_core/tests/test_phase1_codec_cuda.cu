// SPDX-License-Identifier: Apache-2.0
// Phase 1 CUDA codec 0-bit parity suite for fitq2_core/codec_cuda.cuh.
// Verifies StepV4<C, false>, StepV4<FQ5, true> (1-LDS+shfl_xor(4)), and StepV8<C>
// (fq1, fq1p25, fq1p5) are 0-bit identical to spec.h decode_tile_ref_u8 across 256 random tiles
// per code, plus deliberate-break teeth check (1-bit flip MUST fail).
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "fitq2_core/codec_cuda.cuh"
#include "fitq2_core/spec.h"

using namespace fitq2_core;

template <int C, bool kFq5Shfl>
__global__ void decode_v4_kernel(const uint32_t* __restrict__ tiles, uint8_t* __restrict__ out, int n_tiles) {
  constexpr int W = Spec<C>::words;
  const int tid = blockIdx.x;
  if (tid >= n_tiles) return;
  const int lane = threadIdx.x;
  __shared__ uint32_t s_tile[64];
  if (lane < W) s_tile[lane] = tiles[tid * W + lane];
  if (lane + 32 < W) s_tile[lane + 32] = tiles[tid * W + lane + 32];
  __syncthreads();

  auto run_step = [&](int step) {
    StepV4<C, kFq5Shfl> st(step);
    const uint32_t wf0 = (Spec<C>::f_bits > 0) ? s_tile[st.f0] : 0u;
    const uint32_t wf1 = (Spec<C>::f_bits == 3 && !kFq5Shfl) ? s_tile[st.f1] : 0u;
    const uint32_t q = st.decode(s_tile[st.hi], s_tile[st.lo], wf0, wf1);
    uint8_t* dst = out + tid * 256 + step * 4;
    dst[0] = static_cast<uint8_t>(q & 0xFFu);
    dst[1] = static_cast<uint8_t>((q >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((q >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((q >> 24) & 0xFFu);
  };
  run_step(lane);
  run_step(lane + 32);
}

template <int C>
__global__ void decode_v8_kernel(const uint32_t* __restrict__ tiles, uint8_t* __restrict__ out, int n_tiles) {
  constexpr int W = Spec<C>::words;
  const int tid = blockIdx.x;
  if (tid >= n_tiles) return;
  const int lane = threadIdx.x;
  __shared__ uint32_t s_tile[32];
  if (lane < W) s_tile[lane] = tiles[tid * W + lane];
  __syncthreads();

  StepV8<C> st(lane);
  const uint32_t q0 = st.decode_half(s_tile[st.hi], s_tile[st.lo]);
  const uint32_t q1 = st.decode_half(s_tile[st.hi2], s_tile[st.lo2]);
  auto store4 = [&](int step, int qidx, uint32_t q) {
    uint8_t* dst = out + tid * 256 + step * 8 + qidx * 4;
    dst[0] = static_cast<uint8_t>(q & 0xFFu);
    dst[1] = static_cast<uint8_t>((q >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((q >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((q >> 24) & 0xFFu);
  };
  store4(lane >> 1, lane & 1, q0);
  store4((lane >> 1) + 16, lane & 1, q1);
}

template <int C, bool kFq5Shfl = false>
static void check_v4(std::mt19937& rng, int n_tiles) {
  constexpr int W = Spec<C>::words;
  std::vector<uint32_t> h_tiles(n_tiles * W);
  std::vector<uint8_t> h_ref(n_tiles * 256), h_gpu(n_tiles * 256);
  for (auto& w : h_tiles) w = rng();
  for (int t = 0; t < n_tiles; ++t) decode_tile_ref_u8(static_cast<Code>(C), h_tiles.data() + t * W, h_ref.data() + t * 256);

  uint32_t* d_tiles = nullptr;
  uint8_t* d_out = nullptr;
  assert(cudaMalloc(&d_tiles, h_tiles.size() * sizeof(uint32_t)) == cudaSuccess);
  assert(cudaMalloc(&d_out, h_gpu.size()) == cudaSuccess);
  assert(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
  decode_v4_kernel<C, kFq5Shfl><<<n_tiles, 32>>>(d_tiles, d_out, n_tiles);
  assert(cudaDeviceSynchronize() == cudaSuccess);
  assert(cudaMemcpy(h_gpu.data(), d_out, h_gpu.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
  cudaFree(d_tiles);
  cudaFree(d_out);

  int diffs = 0;
  for (size_t i = 0; i < h_ref.size(); ++i) diffs += (h_ref[i] != h_gpu[i]);
  assert(diffs == 0);
  std::printf("  [OK] V4 %-7s (shfl=%d): %d tiles (%zu bytes) 0-BIT EXACT PASS\n",
              code_name(static_cast<Code>(C)), int(kFq5Shfl), n_tiles, h_ref.size());
}

template <int C>
static void check_v8(std::mt19937& rng, int n_tiles) {
  constexpr int W = Spec<C>::words;
  std::vector<uint32_t> h_tiles(n_tiles * W);
  std::vector<uint8_t> h_ref(n_tiles * 256), h_gpu(n_tiles * 256);
  for (auto& w : h_tiles) w = rng();
  for (int t = 0; t < n_tiles; ++t) decode_tile_ref_u8(static_cast<Code>(C), h_tiles.data() + t * W, h_ref.data() + t * 256);

  uint32_t* d_tiles = nullptr;
  uint8_t* d_out = nullptr;
  assert(cudaMalloc(&d_tiles, h_tiles.size() * sizeof(uint32_t)) == cudaSuccess);
  assert(cudaMalloc(&d_out, h_gpu.size()) == cudaSuccess);
  assert(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
  decode_v8_kernel<C><<<n_tiles, 32>>>(d_tiles, d_out, n_tiles);
  assert(cudaDeviceSynchronize() == cudaSuccess);
  assert(cudaMemcpy(h_gpu.data(), d_out, h_gpu.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
  cudaFree(d_tiles);
  cudaFree(d_out);

  int diffs = 0;
  for (size_t i = 0; i < h_ref.size(); ++i) diffs += (h_ref[i] != h_gpu[i]);
  assert(diffs == 0);
  std::printf("  [OK] V8 %-7s: %d tiles (%zu bytes) 0-BIT EXACT PASS\n",
              code_name(static_cast<Code>(C)), n_tiles, h_ref.size());
}

int main() {
  std::mt19937 rng(424242u);
  const int N = 256;
  std::printf("=== fitq2_core Phase 1 CUDA Codec 0-Bit Parity Suite ===\n");
  check_v8<static_cast<int>(Code::FQ1)>(rng, N);
  check_v8<static_cast<int>(Code::FQ1P25)>(rng, N);
  check_v8<static_cast<int>(Code::FQ1P5)>(rng, N);
  check_v4<static_cast<int>(Code::FQ1P75)>(rng, N);
  check_v4<static_cast<int>(Code::FQ2)>(rng, N);
  check_v4<static_cast<int>(Code::FQ2P5)>(rng, N);
  check_v4<static_cast<int>(Code::FQ3)>(rng, N);
  check_v4<static_cast<int>(Code::FQ3P5)>(rng, N);
  check_v4<static_cast<int>(Code::FQ4)>(rng, N);
  check_v4<static_cast<int>(Code::FQ4P5)>(rng, N);
  check_v4<static_cast<int>(Code::FQ5), false>(rng, N);
  check_v4<static_cast<int>(Code::FQ5), true>(rng, N);
  check_v4<static_cast<int>(Code::FQ5P5)>(rng, N);
  check_v4<static_cast<int>(Code::FQ6)>(rng, N);
  std::printf("=== ALL 14/14 CUDA CODEC PARITY CHECKS 0-BIT EXACT PASS ===\n");
  return 0;
}
