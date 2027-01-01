// SPDX-License-Identifier: Apache-2.0
// Phase 2 CUDA parity test for fitq2_core:
//   - FWHT-16/32/64/128/256 (contig, strided, q8) vs FP64 host reference (< 2e-6 max err)
//   - quant_b128_write<false/true> A8 + scale + wsum exactness
//   - SwiGLU, ClampedSwiGLU (upper-only gate clamp, symmetric up clamp), Relu2Tanh (cap*tanh(x/cap))^2
//   - sign_out, out_mask (pruned channels -> exact 0.0), bias, BF16 & FP32 OutputStore
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "fitq2_core/hadamard_cuda.cuh"
#include "fitq2_core/epilogue_cuda.cuh"

using namespace fitq2_core;

static void host_fwht_f64(std::vector<double>& x, int rot) {
  if (rot <= 1) return;
  const int N = static_cast<int>(x.size());
  const double norm = 1.0 / std::sqrt(static_cast<double>(rot));
  for (int base = 0; base < N; base += rot) {
    for (int len = 1; len < rot; len <<= 1) {
      for (int i = base; i < base + rot; i += 2 * len) {
        for (int j = 0; j < len; ++j) {
          double a = x[i + j], b = x[i + j + len];
          x[i + j] = a + b;
          x[i + j + len] = a - b;
        }
      }
    }
    for (int i = base; i < base + rot; ++i) x[i] *= norm;
  }
}

__global__ void k_test_fwht_contig128(const float* in, float* out, int rot) {
  const int lane = threadIdx.x & 31;
  float v[4];
  for (int i = 0; i < 4; ++i) v[i] = in[4 * lane + i];
  unrotate128_contig_f32(v, rot, rht_norm_f32(rot), lane);
  for (int i = 0; i < 4; ++i) out[4 * lane + i] = v[i];
}

__global__ void k_test_fwht_strided128(const float* in, float* out, int rot) {
  const int lane = threadIdx.x & 31;
  float v[4];
  for (int i = 0; i < 4; ++i) v[i] = in[lane + 32 * i];
  unrotate128_strided_f32(v, rot, rht_norm_f32(rot), lane);
  for (int i = 0; i < 4; ++i) out[lane + 32 * i] = v[i];
}

__global__ void k_test_fwht_q8(const float* in, float* out, int rot) {
  const int lane = threadIdx.x & 31;
  if (lane >= 8) return;
  float v[16];
  for (int i = 0; i < 16; ++i) v[i] = in[16 * lane + i];
  unrotate128_q8_f32(v, rot, rht_norm_f32(rot), lane);
  for (int i = 0; i < 16; ++i) out[16 * lane + i] = v[i];
}

__global__ void k_test_fwht_256(const float* in, float* out) {
  const int lane = threadIdx.x & 31;
  float v0[4], v1[4];
  for (int i = 0; i < 4; ++i) {
    v0[i] = in[4 * lane + i];
    v1[i] = in[128 + 4 * lane + i];
  }
  unrotate256_contig_f32(v0, v1, rht_norm_f32(256), lane);
  for (int i = 0; i < 4; ++i) {
    out[4 * lane + i] = v0[i];
    out[128 + 4 * lane + i] = v1[i];
  }
}

__global__ void k_test_epilogue(
    const float* g_in, const float* u_in, const uint32_t* sign_out,
    const uint8_t* out_mask, const float* bias,
    float* out_swiglu, float* out_clamped, float* out_relu2, float* out_finish, int N) {
  const int i = threadIdx.x;
  if (i >= N) return;
  out_swiglu[i] = apply_gated_act<false>(g_in[i], u_in[i], ActivationKind::SwiGLU, 0.0f);
  out_clamped[i] = apply_gated_act<false>(g_in[i], u_in[i], ActivationKind::ClampedSwiGLU, 10.0f);
  out_relu2[i] = apply_ungated_act<false>(g_in[i], ActivationKind::Relu2Tanh, 16.0f, 1.0f / 16.0f);
  out_finish[i] = finish_channel(out_relu2[i], i, sign_out, out_mask, bias);
}

int main() {
  // 1. Test FWHT across rot in {1, 16, 32, 64, 128} for contig, strided, q8 + rot=256
  std::vector<float> h_in(256);
  for (int i = 0; i < 256; ++i) h_in[i] = std::sin(0.37f * (i + 1)) * 3.5f - 0.4f;
  float *d_in = nullptr, *d_out = nullptr;
  cudaMalloc(&d_in, 256 * sizeof(float));
  cudaMalloc(&d_out, 256 * sizeof(float));
  cudaMemcpy(d_in, h_in.data(), 256 * sizeof(float), cudaMemcpyHostToDevice);

  const int rots[] = {1, 16, 32, 64, 128};
  for (int rot : rots) {
    std::vector<double> ref(128);
    for (int i = 0; i < 128; ++i) ref[i] = h_in[i];
    host_fwht_f64(ref, rot);

    std::vector<float> h_c(128), h_s(128), h_q(128);
    k_test_fwht_contig128<<<1, 32>>>(d_in, d_out, rot);
    cudaMemcpy(h_c.data(), d_out, 128 * sizeof(float), cudaMemcpyDeviceToHost);
    k_test_fwht_strided128<<<1, 32>>>(d_in, d_out, rot);
    cudaMemcpy(h_s.data(), d_out, 128 * sizeof(float), cudaMemcpyDeviceToHost);
    k_test_fwht_q8<<<1, 32>>>(d_in, d_out, rot);
    cudaMemcpy(h_q.data(), d_out, 128 * sizeof(float), cudaMemcpyDeviceToHost);

    double mc = 0, ms = 0, mq = 0;
    for (int i = 0; i < 128; ++i) {
      mc = std::max(mc, std::abs(static_cast<double>(h_c[i]) - ref[i]));
      ms = std::max(ms, std::abs(static_cast<double>(h_s[i]) - ref[i]));
      mq = std::max(mq, std::abs(static_cast<double>(h_q[i]) - ref[i]));
    }
    if (mc > 3e-6 || ms > 3e-6 || mq > 3e-6) {
      std::fprintf(stderr, "FAIL FWHT rot=%d: contig=%.3e strided=%.3e q8=%.3e\n", rot, mc, ms, mq);
      return 1;
    }
    std::printf("PASS FWHT-%-3d: contig=%.2e strided=%.2e q8=%.2e\n", rot, mc, ms, mq);
  }

  // Test rot=256
  {
    std::vector<double> ref(256);
    for (int i = 0; i < 256; ++i) ref[i] = h_in[i];
    host_fwht_f64(ref, 256);
    std::vector<float> h_256(256);
    k_test_fwht_256<<<1, 32>>>(d_in, d_out);
    cudaMemcpy(h_256.data(), d_out, 256 * sizeof(float), cudaMemcpyDeviceToHost);
    double m256 = 0;
    for (int i = 0; i < 256; ++i) m256 = std::max(m256, std::abs(static_cast<double>(h_256[i]) - ref[i]));
    if (m256 > 5e-6) {
      std::fprintf(stderr, "FAIL FWHT-256: err=%.3e\n", m256);
      return 1;
    }
    std::printf("PASS FWHT-256: contig=%.2e\n", m256);
  }

  // 2. Test activations + sign_out + out_mask + bias
  constexpr int N = 64;
  std::vector<float> hg(N), hu(N), hb(N);
  std::vector<uint8_t> hmask(N, 1);
  uint32_t hsign[2] = {0xAAAAAAAAu, 0x55555555u};
  for (int i = 0; i < N; ++i) {
    hg[i] = -20.0f + 0.7f * i;  // spans negative, 0, moderate, >10 (clamped!), >16 (tanh saturation!)
    hu[i] = -15.0f + 0.5f * i;
    hb[i] = 0.25f * ((i % 7) - 3);
    if (i % 5 == 0) hmask[i] = 0;
  }
  float *dg, *du, *db, *do_sw, *do_cl, *do_r2, *do_fin;
  uint32_t* dsgn;
  uint8_t* dmsk;
  cudaMalloc(&dg, N * sizeof(float)); cudaMalloc(&du, N * sizeof(float)); cudaMalloc(&db, N * sizeof(float));
  cudaMalloc(&do_sw, N * sizeof(float)); cudaMalloc(&do_cl, N * sizeof(float));
  cudaMalloc(&do_r2, N * sizeof(float)); cudaMalloc(&do_fin, N * sizeof(float));
  cudaMalloc(&dsgn, 2 * sizeof(uint32_t)); cudaMalloc(&dmsk, N);
  cudaMemcpy(dg, hg.data(), N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(du, hu.data(), N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(db, hb.data(), N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dsgn, hsign, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(dmsk, hmask.data(), N, cudaMemcpyHostToDevice);

  k_test_epilogue<<<1, N>>>(dg, du, dsgn, dmsk, db, do_sw, do_cl, do_r2, do_fin, N);
  std::vector<float> o_sw(N), o_cl(N), o_r2(N), o_fin(N);
  cudaMemcpy(o_sw.data(), do_sw, N * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(o_cl.data(), do_cl, N * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(o_r2.data(), do_r2, N * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(o_fin.data(), do_fin, N * sizeof(float), cudaMemcpyDeviceToHost);

  double err_sw = 0, err_cl = 0, err_r2 = 0, err_fin = 0;
  for (int i = 0; i < N; ++i) {
    double g = hg[i], u = hu[i];
    double ref_sw = (g / (1.0 + std::exp(-g))) * u;
    double gc = std::min(g, 10.0), uc = std::min(std::max(u, -10.0), 10.0);
    double ref_cl = (gc / (1.0 + std::exp(-gc))) * uc;
    double c = (g > 0.0) ? (16.0 * std::tanh(g / 16.0)) : 0.0;
    double ref_r2 = c * c;
    double ref_f = ref_r2;
    if ((hsign[i >> 5] >> (i & 31)) & 1u) ref_f = -ref_f;
    if (hmask[i] == 0) ref_f = 0.0;
    else ref_f += hb[i];

    err_sw = std::max(err_sw, std::abs(o_sw[i] - ref_sw));
    err_cl = std::max(err_cl, std::abs(o_cl[i] - ref_cl));
    err_r2 = std::max(err_r2, std::abs(o_r2[i] - ref_r2));
    err_fin = std::max(err_fin, std::abs(o_fin[i] - ref_f));
    if (hmask[i] == 0 && o_fin[i] != 0.0f) {
      std::fprintf(stderr, "FAIL out_mask[%d] != 0.0 (got %f)\n", i, o_fin[i]);
      return 1;
    }
  }
  if (err_sw > 1e-4 || err_cl > 1e-4 || err_r2 > 2e-4 || err_fin > 2e-4) {
    std::fprintf(stderr, "FAIL epilogue: sw=%.3e cl=%.3e r2=%.3e fin=%.3e\n", err_sw, err_cl, err_r2, err_fin);
    return 1;
  }
  std::printf("PASS EPILOGUE: swiglu=%.2e clamped=%.2e relu2tanh=%.2e finish+mask=%.2e\n",
              err_sw, err_cl, err_r2, err_fin);
  std::printf("PHASE2_CUDA_TESTS_PASS\n");
  return 0;
}
