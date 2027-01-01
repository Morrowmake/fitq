// SPDX-License-Identifier: Apache-2.0
// Strictly isolated PyTorch CUDA ops for general-fallback FITQ 2.0 community quants.
// Compiled in its own translation unit: fast-path TUs NEVER include general_fallback_cuda.cuh
// and NEVER reference any symbol from this file.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "fitq2_ops.h"
#include "fitq2_core/abi.h"
#include "fitq2_core/spec.h"
#include "fitq2_core/general_fallback_host.h"
#include "fitq2_core/general_fallback_cuda.cuh"

namespace fitq2_ext {

using namespace fitq2_core;
using namespace fitq2_core::general;
using namespace fitq2_core::general_cuda;

namespace {

void validate_dense_general_tensors(
    const torch::Tensor& x,
    const torch::Tensor& raw_w,
    const torch::Tensor& s_row,
    const torch::Tensor& sign_in,
    const torch::Tensor& out_signs,
    const torch::Tensor& bias,
    const torch::Tensor& out_mask,
    int64_t N,
    int64_t K,
    int64_t rot_in,
    int64_t rot_out,
    int64_t code_id,
    const torch::Tensor& y_out) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "general_dense: x must be contiguous CUDA 2D");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 || x.dtype() == torch::kFloat32,
              "general_dense: x must be BF16 or FP32");
  TORCH_CHECK(x.size(1) == K, "general_dense: x.size(1)=", x.size(1), " != K=", K);
  TORCH_CHECK(raw_w.is_cuda() && raw_w.is_contiguous() && raw_w.element_size() == 4,
              "general_dense: raw_w must be contiguous 32-bit CUDA tensor");
  LoadResult lr = validate_general_dense_spec(
      int32_t(N), int32_t(K), int32_t(rot_in), int32_t(rot_out), int32_t(code_id), size_t(raw_w.numel()));
  TORCH_CHECK(lr.ok(), lr.message);
  TORCH_CHECK(s_row.is_cuda() && s_row.dtype() == torch::kFloat32 && s_row.is_contiguous() && s_row.numel() == N,
              "general_dense: s_row must be CUDA FP32 [N]");
  if (sign_in.defined() && sign_in.numel() > 0) {
    TORCH_CHECK(sign_in.is_cuda() && sign_in.is_contiguous() && sign_in.element_size() == 4 &&
                sign_in.numel() * 32 >= K,
                "general_dense: sign_in must cover K bits");
  }
  if (out_signs.defined() && out_signs.numel() > 0) {
    TORCH_CHECK(out_signs.is_cuda() && out_signs.is_contiguous() && out_signs.element_size() == 4 &&
                out_signs.numel() * 32 >= N,
                "general_dense: out_signs must cover N bits");
  }
  if (bias.defined() && bias.numel() > 0) {
    TORCH_CHECK(bias.is_cuda() && bias.dtype() == torch::kFloat32 && bias.is_contiguous() && bias.numel() == N,
                "general_dense: bias must be CUDA FP32 [N]");
  }
  if (out_mask.defined() && out_mask.numel() > 0) {
    TORCH_CHECK(out_mask.is_cuda() && out_mask.dtype() == torch::kUInt8 && out_mask.is_contiguous() &&
                out_mask.numel() == N,
                "general_dense: out_mask must be CUDA uint8 [N]");
  }
  TORCH_CHECK(y_out.is_cuda() && y_out.dim() == 2 && y_out.is_contiguous() &&
              y_out.size(0) == x.size(0) && y_out.size(1) == N,
              "general_dense: y_out must be contiguous CUDA [M, N]");
  TORCH_CHECK(y_out.dtype() == torch::kBFloat16 || y_out.dtype() == torch::kFloat32,
              "general_dense: y_out must be BF16 or FP32");
}

void run_dense_general_device(
    const void* x_ptr,
    bool x_is_bf16,
    const uint32_t* raw_w_ptr,
    const float* s_row_ptr,
    const uint32_t* sign_in_ptr,
    const uint32_t* out_signs_ptr,
    const float* bias_ptr,
    const uint8_t* out_mask_ptr,
    float unit,
    int M,
    int N,
    int K,
    int rot_in,
    int rot_out,
    int code_id,
    void* y_out_ptr,
    bool y_is_bf16,
    torch::Device dev,
    cudaStream_t stream) {
  if (M <= 0) return;
  const int n_blks = (K + 127) / 128;
  auto opts_i8 = torch::TensorOptions().dtype(torch::kInt8).device(dev);
  auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);

  auto a_q = torch::empty({M, K}, opts_i8);
  auto scale_bm = torch::empty({n_blks, M}, opts_f32);
  auto wsum = torch::empty({M}, opts_f32);
  auto y_pre = torch::empty({M, N}, opts_f32);

  const float norm_in = rht_norm_host_f32(rot_in);
  const float norm_out = rht_norm_host_f32(rot_out);

  if (x_is_bf16) {
    gen_convert_a8_kernel<true><<<M, 256, 0, stream>>>(
        x_ptr, sign_in_ptr, M, K, rot_in, norm_in,
        a_q.data_ptr<int8_t>(), scale_bm.data_ptr<float>(), wsum.data_ptr<float>());
  } else {
    gen_convert_a8_kernel<false><<<M, 256, 0, stream>>>(
        x_ptr, sign_in_ptr, M, K, rot_in, norm_in,
        a_q.data_ptr<int8_t>(), scale_bm.data_ptr<float>(), wsum.data_ptr<float>());
  }

  gen_dense_matmul_kernel<<<dim3(N / 16, M), 64, 0, stream>>>(
      raw_w_ptr, a_q.data_ptr<int8_t>(), scale_bm.data_ptr<float>(), wsum.data_ptr<float>(),
      s_row_ptr, unit, code_id, M, N, K, y_pre.data_ptr<float>());

  const int blk_len = std::max(rot_out, 16);
  const dim3 grid_ep((N + blk_len - 1) / blk_len, M);
  if (y_is_bf16) {
    gen_unrotate_epilogue_kernel<true><<<grid_ep, blk_len, 0, stream>>>(
        y_pre.data_ptr<float>(), out_signs_ptr, bias_ptr, out_mask_ptr,
        M, N, rot_out, norm_out, y_out_ptr);
  } else {
    gen_unrotate_epilogue_kernel<false><<<grid_ep, blk_len, 0, stream>>>(
        y_pre.data_ptr<float>(), out_signs_ptr, bias_ptr, out_mask_ptr,
        M, N, rot_out, norm_out, y_out_ptr);
  }
}

}  // namespace

void dense_linear_general_op(
    const torch::Tensor& x,
    const torch::Tensor& raw_w,
    const torch::Tensor& s_row,
    const torch::Tensor& sign_in,
    const torch::Tensor& out_signs,
    const torch::Tensor& bias,
    const torch::Tensor& out_mask,
    double unit,
    int64_t N,
    int64_t K,
    int64_t rot_in,
    int64_t rot_out,
    int64_t code_id,
    torch::Tensor& y_out) {
  validate_dense_general_tensors(x, raw_w, s_row, sign_in, out_signs, bias, out_mask,
                                 N, K, rot_in, rot_out, code_id, y_out);
  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  const uint32_t* s_in_ptr = (sign_in.defined() && sign_in.numel() > 0)
                                 ? reinterpret_cast<const uint32_t*>(sign_in.data_ptr())
                                 : nullptr;
  const uint32_t* os_ptr = (out_signs.defined() && out_signs.numel() > 0)
                               ? reinterpret_cast<const uint32_t*>(out_signs.data_ptr())
                               : nullptr;
  const float* bias_ptr = (bias.defined() && bias.numel() > 0) ? bias.data_ptr<float>() : nullptr;
  const uint8_t* mask_ptr = (out_mask.defined() && out_mask.numel() > 0) ? out_mask.data_ptr<uint8_t>() : nullptr;

  run_dense_general_device(
      x.data_ptr(), x.dtype() == torch::kBFloat16,
      reinterpret_cast<const uint32_t*>(raw_w.data_ptr()),
      s_row.data_ptr<float>(),
      s_in_ptr, os_ptr, bias_ptr, mask_ptr,
      float(unit), int(x.size(0)), int(N), int(K), int(rot_in), int(rot_out), int(code_id),
      y_out.data_ptr(), y_out.dtype() == torch::kBFloat16,
      x.device(), stream);
}

void moe_forward_general_op(
    const torch::Tensor& x,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& sign_in_1,
    const std::vector<torch::Tensor>& w1_list,
    const std::vector<torch::Tensor>& srow_1,
    const std::vector<torch::Tensor>& os_1,
    const std::vector<torch::Tensor>& bias_1,
    const std::vector<torch::Tensor>& mask_1,
    const std::vector<double>& unit_1,
    const std::vector<int64_t>& code_1,
    const std::vector<torch::Tensor>& w3_list,
    const std::vector<torch::Tensor>& srow_3,
    const std::vector<torch::Tensor>& os_3,
    const std::vector<torch::Tensor>& bias_3,
    const std::vector<double>& unit_3,
    const std::vector<int64_t>& code_3,
    const std::vector<torch::Tensor>& w2_list,
    const std::vector<torch::Tensor>& srow_2,
    const std::vector<torch::Tensor>& os_2,
    const std::vector<torch::Tensor>& is_2,
    const std::vector<torch::Tensor>& bias_2,
    const std::vector<double>& unit_2,
    const std::vector<int64_t>& code_2,
    int64_t H,
    int64_t I,
    int64_t lo_expert,
    int64_t rot_in_1,
    int64_t rot_out_1,
    int64_t rot_in_2,
    int64_t rot_out_2,
    bool gated,
    bool split_gate_up,
    int64_t activation,
    double act_limit,
    torch::Tensor& y_out) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "general_moe: x must be contiguous CUDA 2D");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 || x.dtype() == torch::kFloat32, "general_moe: x must be BF16 or FP32");
  TORCH_CHECK(x.size(1) == H, "general_moe: x.size(1) != H");
  TORCH_CHECK(y_out.is_cuda() && y_out.dim() == 2 && y_out.is_contiguous() &&
              y_out.size(0) == x.size(0) && y_out.size(1) == H,
              "general_moe: y_out must be contiguous CUDA [T, H]");
  TORCH_CHECK(y_out.dtype() == torch::kBFloat16 || y_out.dtype() == torch::kFloat32,
              "general_moe: y_out must be BF16 or FP32");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous(),
              "general_moe: topk_ids must be contiguous CUDA int32");
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous(),
              "general_moe: topk_weights must be contiguous CUDA float32");
  TORCH_CHECK(is_valid_activation(int32_t(activation)), "general_moe: invalid activation id=", activation);
  TORCH_CHECK(!split_gate_up || gated, "general_moe: split_gate_up=true requires gated=true");
  TORCH_CHECK(H > 0 && I > 0 && (H % 16) == 0 && (I % 16) == 0,
              "general_moe: H and I must be positive multiples of 16");

  const int64_t T = x.size(0);
  const int64_t n_pairs = topk_ids.numel();
  TORCH_CHECK(T > 0 && n_pairs > 0 && (n_pairs % T) == 0 && topk_weights.numel() == n_pairs,
              "general_moe: topk_ids/topk_weights shape mismatch");
  const int64_t topk = n_pairs / T;
  const size_t E_local = w1_list.size();
  TORCH_CHECK(E_local > 0, "general_moe: E_local must be > 0");
  TORCH_CHECK(srow_1.size() == E_local && os_1.size() == E_local && bias_1.size() == E_local &&
              mask_1.size() == E_local && unit_1.size() == E_local && code_1.size() == E_local &&
              w2_list.size() == E_local && srow_2.size() == E_local && os_2.size() == E_local &&
              is_2.size() == E_local && bias_2.size() == E_local && unit_2.size() == E_local &&
              code_2.size() == E_local,
              "general_moe: expert list length mismatch");
  if (split_gate_up) {
    TORCH_CHECK(w3_list.size() == E_local && srow_3.size() == E_local && os_3.size() == E_local &&
                bias_3.size() == E_local && unit_3.size() == E_local && code_3.size() == E_local,
                "general_moe: split_gate_up w3 list length mismatch");
  }

  const int64_t N1 = (gated && !split_gate_up) ? (2 * I) : I;
  for (size_t e = 0; e < E_local; ++e) {
    LoadResult r1 = validate_general_dense_spec(
        int32_t(N1), int32_t(H), int32_t(rot_in_1), int32_t(rot_out_1), int32_t(code_1[e]), size_t(w1_list[e].numel()));
    TORCH_CHECK(r1.ok(), "general_moe expert ", e, " w1: ", r1.message);
    if (split_gate_up) {
      LoadResult r3 = validate_general_dense_spec(
          int32_t(I), int32_t(H), int32_t(rot_in_1), int32_t(rot_out_1), int32_t(code_3[e]), size_t(w3_list[e].numel()));
      TORCH_CHECK(r3.ok(), "general_moe expert ", e, " w3: ", r3.message);
    }
    LoadResult r2 = validate_general_dense_spec(
        int32_t(H), int32_t(I), int32_t(rot_in_2), int32_t(rot_out_2), int32_t(code_2[e]), size_t(w2_list[e].numel()));
    TORCH_CHECK(r2.ok(), "general_moe expert ", e, " w2: ", r2.message);
  }

  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  // Group (token, slot) pairs by local expert on host (isolated fallback path; supports arbitrary E_local & 1..16 codes)
  auto ids_cpu = topk_ids.to(torch::kCPU).contiguous();
  const int32_t* ids_ptr = ids_cpu.data_ptr<int32_t>();
  std::vector<std::vector<int64_t>> exp_pairs(E_local);
  std::vector<std::vector<int64_t>> exp_toks(E_local);
  for (int64_t p = 0; p < n_pairs; ++p) {
    const int64_t e = int64_t(ids_ptr[p]) - lo_expert;
    if (e >= 0 && e < int64_t(E_local)) {
      exp_pairs[size_t(e)].push_back(p);
      exp_toks[size_t(e)].push_back(p / topk);
    }
  }

  auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(x.device());
  auto y_pair_f32 = torch::zeros({n_pairs, H}, opts_f32);
  const uint32_t* s_in_1_ptr = (sign_in_1.defined() && sign_in_1.numel() > 0)
                                   ? reinterpret_cast<const uint32_t*>(sign_in_1.data_ptr())
                                   : nullptr;

  for (size_t e = 0; e < E_local; ++e) {
    const auto& pairs = exp_pairs[e];
    if (pairs.empty()) continue;
    const int M_e = int(pairs.size());

    auto tok_idx = torch::tensor(exp_toks[e], torch::TensorOptions().dtype(torch::kInt64).device(x.device()));
    auto pair_idx = torch::tensor(pairs, torch::TensorOptions().dtype(torch::kInt64).device(x.device()));
    auto x_e = x.index_select(0, tok_idx).contiguous();

    auto y1_e = torch::empty({M_e, N1}, opts_f32);
    const uint32_t* os1_ptr = (os_1[e].defined() && os_1[e].numel() > 0)
                                  ? reinterpret_cast<const uint32_t*>(os_1[e].data_ptr())
                                  : nullptr;
    const float* b1_ptr = (bias_1[e].defined() && bias_1[e].numel() > 0) ? bias_1[e].data_ptr<float>() : nullptr;
    const uint8_t* m1_ptr = (mask_1[e].defined() && mask_1[e].numel() > 0) ? mask_1[e].data_ptr<uint8_t>() : nullptr;

    run_dense_general_device(
        x_e.data_ptr(), x_e.dtype() == torch::kBFloat16,
        reinterpret_cast<const uint32_t*>(w1_list[e].data_ptr()),
        srow_1[e].data_ptr<float>(),
        s_in_1_ptr, os1_ptr, b1_ptr, m1_ptr,
        float(unit_1[e]), M_e, int(N1), int(H), int(rot_in_1), int(rot_out_1), int(code_1[e]),
        y1_e.data_ptr(), false, x.device(), stream);

    torch::Tensor y3_e;
    if (split_gate_up) {
      y3_e = torch::empty({M_e, I}, opts_f32);
      const uint32_t* os3_ptr = (os_3[e].defined() && os_3[e].numel() > 0)
                                    ? reinterpret_cast<const uint32_t*>(os_3[e].data_ptr())
                                    : nullptr;
      const float* b3_ptr = (bias_3[e].defined() && bias_3[e].numel() > 0) ? bias_3[e].data_ptr<float>() : nullptr;
      run_dense_general_device(
          x_e.data_ptr(), x_e.dtype() == torch::kBFloat16,
          reinterpret_cast<const uint32_t*>(w3_list[e].data_ptr()),
          srow_3[e].data_ptr<float>(),
          s_in_1_ptr, os3_ptr, b3_ptr, nullptr,
          float(unit_3[e]), M_e, int(I), int(H), int(rot_in_1), int(rot_out_1), int(code_3[e]),
          y3_e.data_ptr(), false, x.device(), stream);
    }

    auto h_e = torch::empty({M_e, I}, opts_f32);
    gen_moe_act_kernel<<<dim3((int(I) + 255) / 256, M_e), 256, 0, stream>>>(
        y1_e.data_ptr<float>(),
        split_gate_up ? y3_e.data_ptr<float>() : nullptr,
        M_e, int(I), gated, split_gate_up, int(activation), float(act_limit),
        h_e.data_ptr<float>());

    auto y2_e = torch::empty({M_e, H}, opts_f32);
    const uint32_t* is2_ptr = (is_2[e].defined() && is_2[e].numel() > 0)
                                  ? reinterpret_cast<const uint32_t*>(is_2[e].data_ptr())
                                  : nullptr;
    const uint32_t* os2_ptr = (os_2[e].defined() && os_2[e].numel() > 0)
                                  ? reinterpret_cast<const uint32_t*>(os_2[e].data_ptr())
                                  : nullptr;
    const float* b2_ptr = (bias_2[e].defined() && bias_2[e].numel() > 0) ? bias_2[e].data_ptr<float>() : nullptr;

    run_dense_general_device(
        h_e.data_ptr(), false,
        reinterpret_cast<const uint32_t*>(w2_list[e].data_ptr()),
        srow_2[e].data_ptr<float>(),
        is2_ptr, os2_ptr, b2_ptr, nullptr,
        float(unit_2[e]), M_e, int(H), int(I), int(rot_in_2), int(rot_out_2), int(code_2[e]),
        y2_e.data_ptr(), false, x.device(), stream);

    y_pair_f32.index_copy_(0, pair_idx, y2_e);
  }

  const dim3 grid_comb((int(H) + 255) / 256, int(T));
  if (y_out.dtype() == torch::kBFloat16) {
    gen_moe_combine_det_kernel<true><<<grid_comb, 256, 0, stream>>>(
        y_pair_f32.data_ptr<float>(), topk_weights.data_ptr<float>(),
        int(T), int(topk), int(H), y_out.data_ptr());
  } else {
    gen_moe_combine_det_kernel<false><<<grid_comb, 256, 0, stream>>>(
        y_pair_f32.data_ptr<float>(), topk_weights.data_ptr<float>(),
        int(T), int(topk), int(H), y_out.data_ptr());
  }
}

}  // namespace fitq2_ext
