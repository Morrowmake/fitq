// SPDX-License-Identifier: Apache-2.0
// PyTorch CUDA ops for FITQ 2.0 sm_80 Dense GEMM, convert_a8, repack_hybrid, codes_info.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

#include "fitq2_ops.h"
#include "fitq2_core/detail/fitq2_dense_common.cuh"

namespace fitq2_ext {

using namespace fitq2;
using namespace fitq2_moe;
using namespace fitq2_dense;

#define FITQ2_DISPATCH_V4(CODE_ID, ...) \
  do { \
    switch (CODE_ID) { \
      case FQ1P75: { constexpr int kCode = FQ1P75; __VA_ARGS__; break; } \
      case FQ2:    { constexpr int kCode = FQ2;    __VA_ARGS__; break; } \
      case FQ2P5:  { constexpr int kCode = FQ2P5;  __VA_ARGS__; break; } \
      case FQ3:    { constexpr int kCode = FQ3;    __VA_ARGS__; break; } \
      case FQ3P5:  { constexpr int kCode = FQ3P5;  __VA_ARGS__; break; } \
      case FQ4:    { constexpr int kCode = FQ4;    __VA_ARGS__; break; } \
      case FQ4P5:  { constexpr int kCode = FQ4P5;  __VA_ARGS__; break; } \
      case FQ5:    { constexpr int kCode = FQ5;    __VA_ARGS__; break; } \
      case FQ5P5:  { constexpr int kCode = FQ5P5;  __VA_ARGS__; break; } \
      case FQ6:    { constexpr int kCode = FQ6;    __VA_ARGS__; break; } \
      case PLAIN8: { constexpr int kCode = PLAIN8; __VA_ARGS__; break; } \
      default: TORCH_CHECK(false, "Unsupported FITQ 2.0 V=4 code_id: ", CODE_ID); \
    } \
  } while (0)

namespace {

template <int C>
void set_dense_smem_for_code() {
  constexpr int W = Spec<C>::words;
  constexpr bool kK128 = (W <= 28);
  auto set_sm = [](auto fn, size_t sz) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sz));
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute dense failed: ", cudaGetErrorString(e));
  };
  const size_t s64 = smem_bn64<C>(kK128);
  const size_t s128 = smem_bn128<C>(kK128);
  const size_t sp32_1 = smem_p32x128<C>();
  const size_t sp32_2 = smem_p32<C>();
  const size_t sp64 = smem_p64<C>();
  const size_t sd128 = smem_d2s_128x128<C>();
  const size_t sd256 = smem_d2s_256x128<C>();
  const size_t sd64 = smem_d2s_128x64<C>();
  set_sm(dense_dec_bn64_sk_kernel<C, 8, kK128>, s64);
  set_sm(dense_dec_bn64_sk_kernel<C, 16, kK128>, s64);
  set_sm(dense_dec_bn128_kernel<C, 8, kK128>, s128);
  set_sm(dense_dec_bn128_kernel<C, 16, kK128>, s128);
  set_sm(dense_pref_k128_kernel<C, 4, 1, false>, sp32_1);
  set_sm(dense_pref_k128_kernel<C, 4, 1, true>, sp32_1);
  set_sm(dense_pref_k128_kernel<C, 4, 2, false>, sp32_2);
  set_sm(dense_pref_k128_kernel<C, 8, 1, false>, sp64);
  set_sm(dense_d2s_128x128_2cta_kernel<C, false>, sd128);
  set_sm(dense_d2s_128x128_2cta_kernel<C, true>, sd128);
  set_sm(dense_d2s_256x128_1cta_kernel<C>, sd256);
  set_sm(dense_d2s_128x64_2cta_sk_kernel<C>, sd64);
}

void ensure_dense_smem_init(int dev) {
  static std::array<bool, 16> initialized{};
  static std::mutex mtx;
  if (dev >= 0 && dev < 16 && initialized[dev]) return;
  std::lock_guard<std::mutex> lk(mtx);
  if (dev >= 0 && dev < 16 && initialized[dev]) return;
  set_dense_smem_for_code<FQ1P75>();
  set_dense_smem_for_code<FQ2>();
  set_dense_smem_for_code<FQ2P5>();
  set_dense_smem_for_code<FQ3>();
  set_dense_smem_for_code<FQ3P5>();
  set_dense_smem_for_code<FQ4>();
  set_dense_smem_for_code<FQ4P5>();
  set_dense_smem_for_code<FQ5>();
  set_dense_smem_for_code<FQ5P5>();
  set_dense_smem_for_code<FQ6>();
  set_dense_smem_for_code<PLAIN8>();
  if (dev >= 0 && dev < 16) initialized[dev] = true;
}

template <int C>
void launch_dense_gemm_typed(
    const uint4* w_hyb,
    const int8_t* a_in,
    const float* scale_bm,
    const float* wsum,
    const float* s_row,
    const uint32_t* out_signs,
    float unit,
    int rot_out,
    int M,
    int N,
    int K,
    int plan_id,
    int split_k,
    float* partial,
    __nv_bfloat16* y_out,
    cudaStream_t stream) {
  using S = Spec<C>;
  constexpr int W = S::words;
  constexpr bool kK128 = (W <= 28);
  const float norm_out = rht_norm_f32(rot_out);

  const size_t s64 = smem_bn64<C>(kK128);
  const size_t s128 = smem_bn128<C>(kK128);
  const size_t sp32_1 = smem_p32x128<C>();
  const size_t sp32_2 = smem_p32<C>();
  const size_t sp64 = smem_p64<C>();
  const size_t sd128 = smem_d2s_128x128<C>();
  const size_t sd256 = smem_d2s_256x128<C>();
  const size_t sd64 = smem_d2s_128x64<C>();

  switch (plan_id) {
    case 0:  // d8_128
      dense_dec_bn128_kernel<C, 8, kK128><<<dim3(N / 128, (M + 7) / 8), 128, s128, stream>>>(
          w_hyb, reinterpret_cast<const uint4*>(a_in), scale_bm, wsum, s_row, out_signs,
          unit, rot_out, norm_out, M, N, K, y_out);
      break;
    case 1:  // d16_128
      dense_dec_bn128_kernel<C, 16, kK128><<<dim3(N / 128, (M + 15) / 16), 128, s128, stream>>>(
          w_hyb, reinterpret_cast<const uint4*>(a_in), scale_bm, wsum, s_row, out_signs,
          unit, rot_out, norm_out, M, N, K, y_out);
      break;
    case 2:  // d8_sk
      dense_dec_bn64_sk_kernel<C, 8, kK128><<<dim3(N / 64, (M + 7) / 8, split_k), 128, s64, stream>>>(
          w_hyb, reinterpret_cast<const uint4*>(a_in), scale_bm, M, N, K, split_k, partial);
      dense_sk_reduce_epilogue<<<dim3(N / 128, (M + 3) / 4), 128, 0, stream>>>(
          partial, wsum, s_row, out_signs, S::centre, unit, rot_out, norm_out, M, N, split_k, y_out);
      break;
    case 3:  // d16_sk
      dense_dec_bn64_sk_kernel<C, 16, kK128><<<dim3(N / 64, (M + 15) / 16, split_k), 128, s64, stream>>>(
          w_hyb, reinterpret_cast<const uint4*>(a_in), scale_bm, M, N, K, split_k, partial);
      dense_sk_reduce_epilogue<<<dim3(N / 128, (M + 3) / 4), 128, 0, stream>>>(
          partial, wsum, s_row, out_signs, S::centre, unit, rot_out, norm_out, M, N, split_k, y_out);
      break;
    case 4:  // p32x128
      dense_pref_k128_kernel<C, 4, 1, false><<<dim3(N / 128, (M + 31) / 32), 256, sp32_1, stream>>>(
          w_hyb, a_in, scale_bm, wsum, s_row, out_signs, unit, rot_out, norm_out, M, N, K, 1, nullptr, y_out);
      break;
    case 5:  // p32_sk
      dense_pref_k128_kernel<C, 4, 1, true><<<dim3(N / 128, (M + 31) / 32, split_k), 256, sp32_1, stream>>>(
          w_hyb, a_in, scale_bm, wsum, s_row, out_signs, unit, rot_out, norm_out, M, N, K, split_k, partial, y_out);
      dense_sk_reduce_epilogue<<<dim3(N / 128, (M + 3) / 4), 128, 0, stream>>>(
          partial, wsum, s_row, out_signs, S::centre, unit, rot_out, norm_out, M, N, split_k, y_out);
      break;
    case 6:  // p32x256
      TORCH_CHECK((N % 256) == 0, "p32x256 requires N % 256 == 0, got N=", N);
      dense_pref_k128_kernel<C, 4, 2, false><<<dim3(N / 256, (M + 31) / 32), 256, sp32_2, stream>>>(
          w_hyb, a_in, scale_bm, wsum, s_row, out_signs, unit, rot_out, norm_out, M, N, K, 1, nullptr, y_out);
      break;
    case 7:  // p64x128
      dense_pref_k128_kernel<C, 8, 1, false><<<dim3(N / 128, (M + 63) / 64), 256, sp64, stream>>>(
          w_hyb, a_in, scale_bm, wsum, s_row, out_signs, unit, rot_out, norm_out, M, N, K, 1, nullptr, y_out);
      break;
    case 8:  // d2s128
      dense_d2s_128x128_2cta_kernel<C, false><<<dim3(N / 128, (M + 127) / 128), 256, sd128, stream>>>(
          w_hyb, a_in, scale_bm, wsum, s_row, out_signs, unit, rot_out, norm_out, M, N, K, 1, nullptr, y_out);
      break;
    case 9:  // d128_sk
      dense_d2s_128x128_2cta_kernel<C, true><<<dim3(N / 128, (M + 127) / 128, split_k), 256, sd128, stream>>>(
          w_hyb, a_in, scale_bm, wsum, s_row, out_signs, unit, rot_out, norm_out, M, N, K, split_k, partial, y_out);
      dense_sk_reduce_epilogue<<<dim3(N / 128, (M + 3) / 4), 128, 0, stream>>>(
          partial, wsum, s_row, out_signs, S::centre, unit, rot_out, norm_out, M, N, split_k, y_out);
      break;
    case 10:  // d2s256
      dense_d2s_256x128_1cta_kernel<C><<<dim3(N / 128, (M + 255) / 256), 256, sd256, stream>>>(
          w_hyb, a_in, scale_bm, wsum, s_row, out_signs, unit, rot_out, norm_out, M, N, K, y_out);
      break;
    case 11:  // d64_sk
      dense_d2s_128x64_2cta_sk_kernel<C><<<dim3(N / 64, (M + 127) / 128, split_k), 256, sd64, stream>>>(
          w_hyb, a_in, scale_bm, M, N, K, split_k, partial);
      dense_sk_reduce_epilogue<<<dim3(N / 128, (M + 3) / 4), 128, 0, stream>>>(
          partial, wsum, s_row, out_signs, S::centre, unit, rot_out, norm_out, M, N, split_k, y_out);
      break;
    default:
      TORCH_CHECK(false, "Unsupported dense plan_id: ", plan_id);
  }
}

}  // namespace

torch::Tensor repack_hybrid_cpu_or_cuda(const torch::Tensor& raw_w, int64_t N, int64_t K, int64_t code_id) {
  TORCH_CHECK((N % 128) == 0 && (K % 128) == 0, "N and K must be multiples of 128, got N=", N, " K=", K);
  auto dev = raw_w.device();
  auto raw_cpu = raw_w.to(torch::kCPU).contiguous();
  TORCH_CHECK(raw_cpu.element_size() == 4, "raw_w must be 32-bit integer tensor (int32/uint32)");

  torch::Tensor out_cpu;
  FITQ2_DISPATCH_V4(code_id, {
    constexpr int W = Spec<kCode>::words;
    const int64_t expect_el = (K / 16) * (N / 16) * W;
    TORCH_CHECK(raw_cpu.numel() == expect_el, "raw_w numel mismatch: got ", raw_cpu.numel(), " expected ", expect_el);
    std::vector<uint32_t> raw_vec(expect_el);
    std::memcpy(raw_vec.data(), raw_cpu.data_ptr(), size_t(expect_el) * 4);
    std::vector<uint4> hyb_vec;
    repack_hybrid<kCode>(raw_vec, int(N), int(K), hyb_vec);
    out_cpu = torch::empty({N / 128, K / 64, 8, W, 4}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
    std::memcpy(out_cpu.data_ptr(), hyb_vec.data(), hyb_vec.size() * 16);
  });

  if (dev.is_cuda()) {
    c10::cuda::CUDAGuard guard(dev);
    ensure_dense_smem_init(dev.index());
    return out_cpu.to(dev);
  }
  return out_cpu;
}

void convert_a8_op(
    const torch::Tensor& x,
    const torch::Tensor& sign_in,
    int64_t rot_in,
    bool quad_out,
    torch::Tensor& a_out,
    torch::Tensor& scale_bm,
    torch::Tensor& wsum) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
              "x must be contiguous CUDA BF16 [M, K]");
  const int M = int(x.size(0));
  const int K = int(x.size(1));
  TORCH_CHECK((K % 128) == 0, "K must be multiple of 128");
  TORCH_CHECK(a_out.numel() >= int64_t(M) * K, "a_out too small");
  TORCH_CHECK(scale_bm.numel() >= int64_t(K / 128) * M, "scale_bm too small");
  TORCH_CHECK(wsum.numel() >= M, "wsum too small");

  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const uint32_t* s_ptr = (sign_in.defined() && sign_in.numel() > 0)
                              ? reinterpret_cast<const uint32_t*>(sign_in.data_ptr())
                              : nullptr;
  auto* a_ptr = a_out.data_ptr<int8_t>();
  auto* sc_ptr = scale_bm.data_ptr<float>();
  auto* ws_ptr = wsum.data_ptr<float>();
  const float norm_in = rht_norm_f32(int(rot_in));

  if (M <= 256) {
    if (quad_out) convert_a8_v4_kernel<true, false><<<M, 256, 0, stream>>>(x_ptr, s_ptr, K, int(rot_in), norm_in, a_ptr, sc_ptr, ws_ptr, M);
    else          convert_a8_v4_kernel<false, false><<<M, 256, 0, stream>>>(x_ptr, s_ptr, K, int(rot_in), norm_in, a_ptr, sc_ptr, ws_ptr, M);
  } else {
    const int g = (M + 1) / 2;
    if (quad_out) convert_a8_v4_kernel<true, true><<<g, 64, 0, stream>>>(x_ptr, s_ptr, K, int(rot_in), norm_in, a_ptr, sc_ptr, ws_ptr, M);
    else          convert_a8_v4_kernel<false, true><<<g, 64, 0, stream>>>(x_ptr, s_ptr, K, int(rot_in), norm_in, a_ptr, sc_ptr, ws_ptr, M);
  }
}

void dense_gemm_op(
    const torch::Tensor& w_hyb,
    const torch::Tensor& a_in,
    const torch::Tensor& scale_bm,
    const torch::Tensor& wsum,
    const torch::Tensor& s_row,
    const torch::Tensor& out_signs,
    double unit,
    int64_t rot_out,
    int64_t code_id,
    int64_t plan_id,
    int64_t split_k,
    torch::Tensor& partial,
    torch::Tensor& y_out) {
  TORCH_CHECK(w_hyb.is_cuda() && y_out.is_cuda() && y_out.dim() == 2 && y_out.is_contiguous(),
              "w_hyb and y_out must be contiguous CUDA tensors");
  const int M = int(y_out.size(0));
  const int N = int(y_out.size(1));
  const int K = int(w_hyb.size(1)) * 64;
  TORCH_CHECK((N % 128) == 0 && (K % 128) == 0, "N and K must be multiples of 128");
  const bool needs_sk = (plan_id == 2 || plan_id == 3 || plan_id == 5 || plan_id == 9 || plan_id == 11);
  const int sk = needs_sk ? std::max(1, std::min(int(split_k), K / 128)) : 1;
  if (needs_sk) {
    TORCH_CHECK(partial.numel() >= int64_t(sk) * M * N, "partial workspace too small for split_k=", sk);
  }

  c10::cuda::CUDAGuard guard(y_out.device());
  ensure_dense_smem_init(y_out.device().index());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* w_ptr = reinterpret_cast<const uint4*>(w_hyb.data_ptr());
  const auto* a_ptr = a_in.data_ptr<int8_t>();
  const auto* sc_ptr = scale_bm.data_ptr<float>();
  const auto* ws_ptr = wsum.data_ptr<float>();
  const auto* sr_ptr = s_row.data_ptr<float>();
  const uint32_t* os_ptr = (out_signs.defined() && out_signs.numel() > 0)
                               ? reinterpret_cast<const uint32_t*>(out_signs.data_ptr())
                               : nullptr;
  float* part_ptr = needs_sk ? partial.data_ptr<float>() : nullptr;
  auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr());

  FITQ2_DISPATCH_V4(code_id, {
    launch_dense_gemm_typed<kCode>(
        w_ptr, a_ptr, sc_ptr, ws_ptr, sr_ptr, os_ptr,
        float(unit), int(rot_out), M, N, K, int(plan_id), sk, part_ptr, y_ptr, stream);
  });
}

void dense_linear_op(
    const torch::Tensor& x,
    const torch::Tensor& sign_in,
    const torch::Tensor& w_hyb,
    const torch::Tensor& s_row,
    const torch::Tensor& out_signs,
    double unit,
    int64_t rot_in,
    int64_t rot_out,
    int64_t code_id,
    int64_t plan_id,
    int64_t split_k,
    torch::Tensor& a_buf,
    torch::Tensor& scale_buf,
    torch::Tensor& wsum_buf,
    torch::Tensor& partial,
    torch::Tensor& y_out) {
  const bool quad_out = (plan_id <= 3);
  convert_a8_op(x, sign_in, rot_in, quad_out, a_buf, scale_buf, wsum_buf);
  dense_gemm_op(w_hyb, a_buf, scale_buf, wsum_buf, s_row, out_signs,
                unit, rot_out, code_id, plan_id, split_k, partial, y_out);
}

pybind11::dict codes_info_op() {
  pybind11::dict out;
  auto add = [&](const char* name, int cid, int words, float centre, uint32_t unit_u32) {
    float u = *reinterpret_cast<const float*>(&unit_u32);
    pybind11::dict d;
    d["id"] = cid;
    d["words"] = words;
    d["bpw"] = double(words) / 8.0;
    d["centre"] = double(centre);
    d["unit"] = double(u);
    out[name] = d;
  };
  add("fq1p75", FQ1P75, Spec<FQ1P75>::words, Spec<FQ1P75>::centre, Spec<FQ1P75>::unit_u32);
  add("fq2",    FQ2,    Spec<FQ2>::words,    Spec<FQ2>::centre,    Spec<FQ2>::unit_u32);
  add("fq2p5",  FQ2P5,  Spec<FQ2P5>::words,  Spec<FQ2P5>::centre,  Spec<FQ2P5>::unit_u32);
  add("fq3",    FQ3,    Spec<FQ3>::words,    Spec<FQ3>::centre,    Spec<FQ3>::unit_u32);
  add("fq3p5",  FQ3P5,  Spec<FQ3P5>::words,  Spec<FQ3P5>::centre,  Spec<FQ3P5>::unit_u32);
  add("fq4",    FQ4,    Spec<FQ4>::words,    Spec<FQ4>::centre,    Spec<FQ4>::unit_u32);
  add("fq4p5",  FQ4P5,  Spec<FQ4P5>::words,  Spec<FQ4P5>::centre,  Spec<FQ4P5>::unit_u32);
  add("fq5",    FQ5,    Spec<FQ5>::words,    Spec<FQ5>::centre,    Spec<FQ5>::unit_u32);
  add("fq5p5",  FQ5P5,  Spec<FQ5P5>::words,  Spec<FQ5P5>::centre,  Spec<FQ5P5>::unit_u32);
  add("fq6",    FQ6,    Spec<FQ6>::words,    Spec<FQ6>::centre,    Spec<FQ6>::unit_u32);
  add("plain8", PLAIN8, Spec<PLAIN8>::words, Spec<PLAIN8>::centre, Spec<PLAIN8>::unit_u32);
  return out;
}

}  // namespace fitq2_ext
