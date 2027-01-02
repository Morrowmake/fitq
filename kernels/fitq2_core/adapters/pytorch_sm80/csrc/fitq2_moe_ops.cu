// SPDX-License-Identifier: Apache-2.0
// PyTorch CUDA ops for FITQ 2.0 sm_80 MoE v2 (single-code + mixed InCTA-Sw3 / Bkt-3Str).
// Plans:
//   0 = dec8        (BM=8,  BN=128, single-tile L2::evict_first)
//   1 = p32x128     (BM=32, BN=128, 4-warp)
//   2 = p64x128     (BM=64, BN=128, 8-warp)
//   3 = dec8_wk2    (BM=8,  BN=128, WK=2 SMEM-canonical 0-bit K-split)
//   4 = dec8_wk4    (BM=8,  BN=128, WK=4 SMEM-canonical 0-bit K-split)
//   5 = p16x128     (BM=16, BN=128, 4-warp occ=5)
//   6 = p16x128_pgu (BM=16, BN=128, fused PairedGU+SwiGLU+WHT128+A8 when rot_in_down==128)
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
#include "fitq2_moe_dispatch.h"
#include "fitq2_core/detail/fitq2_moe_mixed_kernels.cuh"

namespace fitq2_ext {

using namespace fitq2;
using namespace fitq2_moe;

#define FITQ2_MOE_DISPATCH_V4(CODE_ID, ...) \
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
      default: TORCH_CHECK(false, "Unsupported FITQ 2.0 MoE code_id: ", CODE_ID); \
    } \
  } while (0)

namespace {

template <int C>
void set_moe_single_smem() {
  constexpr bool kDecK128 = (Spec<C>::words <= 28);
  constexpr bool kDecU2 = (Spec<C>::words > 28);
  constexpr bool kP64JOut = (C == FQ4);
  constexpr int kP64MinCtas = kP64JOut ? 3 : 2;
  auto set_sm = [](auto fn, size_t sz) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sz));
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute moe single failed: ", cudaGetErrorString(e));
  };
  const size_t sdec = kDecU2 ? smem_dec8_u2_s2<C>() : smem_dec8<C>(kDecK128);
  const size_t sp32 = smem_p32x128<C>();
  const size_t sp64 = smem_p64<C>();
  const size_t st16 = smem_tok16<C>();
  const size_t spgu = smem_tok16_pgu<C>();

  if constexpr (kDecU2) {
    set_sm(dec8_u2_s2_gen<C, true>, sdec);
    set_sm(dec8_u2_s2_gen<C, false>, sdec);
  } else {
    set_sm(dec8_cp42_gen<C, true, kDecK128>, sdec);
    set_sm(dec8_cp42_gen<C, false, kDecK128>, sdec);
  }
  set_sm(dec8_wk_canon_gen<C, true, 2, 2>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_gen<C, false, 2, 2>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_gen<C, true, 2, 4>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_gen<C, false, 2, 4>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_gen<C, true, 4, 2>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_gen<C, false, 4, 2>, kMaxOptinSmem);
  set_sm(pref_k128_p32x128_gen<C, true>, sp32);
  set_sm(pref_k128_p32x128_gen<C, false>, sp32);
  set_sm(pref_k128_4w_gen<C, true, kP64MinCtas, kP64JOut>, sp64);
  set_sm(pref_k128_4w_gen<C, false, kP64MinCtas, kP64JOut>, sp64);
  set_sm(pref_k128_tok16_gen<C, true, false>, st16);
  set_sm(pref_k128_tok16_gen<C, false, false>, st16);
  set_sm(pref_k128_tok16_gen<C, false, true>, st16);
  set_sm(pref_k128_tok16_paired_gu_gen<C>, spgu);
}

AuxStreams& ensure_moe_device_init(int dev) {
  static std::array<AuxStreams, 16> aux{};
  static std::mutex mtx;
  TORCH_CHECK(dev >= 0 && dev < 16, "Invalid CUDA device index: ", dev);
  if (aux[dev].init) return aux[dev];
  std::lock_guard<std::mutex> lk(mtx);
  if (aux[dev].init) return aux[dev];

  CUDA_CHECK(cudaStreamCreateWithFlags(&aux[dev].s1, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&aux[dev].s2, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&aux[dev].ev_fork, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&aux[dev].ev_j1, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&aux[dev].ev_j2, cudaEventDisableTiming));

  set_moe_single_smem<FQ1P75>();
  set_moe_single_smem<FQ2>();
  set_moe_single_smem<FQ2P5>();
  set_moe_single_smem<FQ3>();
  set_moe_single_smem<FQ3P5>();
  set_moe_single_smem<FQ4>();
  set_moe_single_smem<FQ4P5>();
  set_moe_single_smem<FQ5>();
  set_moe_single_smem<FQ5P5>();
  set_moe_single_smem<FQ6>();
  set_moe_single_smem<PLAIN8>();

  init_sw3_group_a();
  init_sw3_group_b();
  init_sw3_group_c();
  init_sw3_group_d();

  aux[dev].init = true;
  return aux[dev];
}

void launch_convert_a8_moe(
    const __nv_bfloat16* x_ptr,
    const uint32_t* sign_in,
    int H,
    int rot_in,
    int T,
    bool is_dec,
    int8_t* a_gu,
    float* sc_gu,
    float* ws_gu,
    cudaStream_t s) {
  const float norm_gu = rht_norm_f32(rot_in);
  if (is_dec) {
    if (T <= 256) convert_a8_v4_kernel<true, false><<<T, 256, 0, s>>>(x_ptr, sign_in, H, rot_in, norm_gu, a_gu, sc_gu, ws_gu, T);
    else          convert_a8_v4_kernel<true, true><<<(T + 1) / 2, 64, 0, s>>>(x_ptr, sign_in, H, rot_in, norm_gu, a_gu, sc_gu, ws_gu, T);
  } else {
    if (T <= 256) convert_a8_v4_kernel<false, false><<<T, 256, 0, s>>>(x_ptr, sign_in, H, rot_in, norm_gu, a_gu, sc_gu, ws_gu, T);
    else          convert_a8_v4_kernel<false, true><<<(T + 1) / 2, 64, 0, s>>>(x_ptr, sign_in, H, rot_in, norm_gu, a_gu, sc_gu, ws_gu, T);
  }
}

template <int C, bool kByToken>
void launch_bucket_gemm_typed(
    const ExpertDesc* d_exp,
    RouteBuf Rbuf,
    int tile_offset,
    int tile_count_idx,
    int mt,
    const int8_t* a_in,
    const float* sc_in,
    const float* ws_in,
    int M_in,
    int N,
    int K,
    int topk,
    int plan_id,
    bool read_blk_ws,
    __nv_bfloat16* y_out,
    cudaStream_t s) {
  constexpr bool kDecK128 = (Spec<C>::words <= 28);
  constexpr bool kDecU2 = (Spec<C>::words > 28);
  constexpr bool kP64JOut = (C == FQ4);
  constexpr int kP64MinCtas = kP64JOut ? 3 : 2;
  const size_t sdec = kDecU2 ? smem_dec8_u2_s2<C>() : smem_dec8<C>(kDecK128);
  const size_t sp32 = smem_p32x128<C>();
  const size_t sp64 = smem_p64<C>();
  const size_t st16 = smem_tok16<C>();

  if (plan_id == 4) {
    const size_t swk4 = smem_wk_canon<C, 4, 2>(K);
    if (swk4 <= kMaxOptinSmem) {
      dec8_wk_canon_gen<C, kByToken, 4, 2><<<dim3(N / 128, mt), 512, swk4, s>>>(
          d_exp, Rbuf, tile_offset, tile_count_idx, reinterpret_cast<const uint4*>(a_in), sc_in, ws_in, M_in, N, K, topk, y_out);
      return;
    }
    plan_id = 3;
  }
  if (plan_id == 3) {
    const size_t swk2_m4 = smem_wk_canon<C, 2, 4>(K);
    if (swk2_m4 <= 81920u) {
      dec8_wk_canon_gen<C, kByToken, 2, 4><<<dim3(N / 128, mt), 256, swk2_m4, s>>>(
          d_exp, Rbuf, tile_offset, tile_count_idx, reinterpret_cast<const uint4*>(a_in), sc_in, ws_in, M_in, N, K, topk, y_out);
      return;
    }
    const size_t swk2 = smem_wk_canon<C, 2, 2>(K);
    if (swk2 <= kMaxOptinSmem) {
      dec8_wk_canon_gen<C, kByToken, 2, 2><<<dim3(N / 128, mt), 256, swk2, s>>>(
          d_exp, Rbuf, tile_offset, tile_count_idx, reinterpret_cast<const uint4*>(a_in), sc_in, ws_in, M_in, N, K, topk, y_out);
      return;
    }
    plan_id = 0;
  }
  if (plan_id == 0) {
    if constexpr (kDecU2) {
      dec8_u2_s2_gen<C, kByToken><<<dim3(N / 128, mt), 128, sdec, s>>>(
          d_exp, Rbuf, tile_offset, tile_count_idx, reinterpret_cast<const uint4*>(a_in), sc_in, ws_in, M_in, N, K, topk, y_out);
    } else {
      dec8_cp42_gen<C, kByToken, kDecK128><<<dim3(N / 128, mt), 128, sdec, s>>>(
          d_exp, Rbuf, tile_offset, tile_count_idx, reinterpret_cast<const uint4*>(a_in), sc_in, ws_in, M_in, N, K, topk, y_out);
    }
  } else if (plan_id == 5 || plan_id == 6) {
    if constexpr (!kByToken) {
      if (read_blk_ws) {
        pref_k128_tok16_gen<C, false, true><<<dim3(N / 128, mt), 128, st16, s>>>(
            d_exp, Rbuf, tile_offset, tile_count_idx, a_in, sc_in, ws_in, M_in, N, K, topk, y_out);
        return;
      }
    }
    pref_k128_tok16_gen<C, kByToken, false><<<dim3(N / 128, mt), 128, st16, s>>>(
        d_exp, Rbuf, tile_offset, tile_count_idx, a_in, sc_in, ws_in, M_in, N, K, topk, y_out);
  } else if (plan_id == 1) {
    pref_k128_p32x128_gen<C, kByToken><<<dim3(N / 128, mt), 128, sp32, s>>>(
        d_exp, Rbuf, tile_offset, tile_count_idx, a_in, sc_in, ws_in, M_in, N, K, topk, y_out);
  } else {
    pref_k128_4w_gen<C, kByToken, kP64MinCtas, kP64JOut><<<dim3(N / 128, mt), 128, sp64, s>>>(
        d_exp, Rbuf, tile_offset, tile_count_idx, a_in, sc_in, ws_in, M_in, N, K, topk, y_out);
  }
}

}  // namespace

void launch_route_and_convert_flat(
    const int* d_ids,
    const __nv_bfloat16* x_ptr,
    const uint32_t* sign_in_gu,
    int T,
    int H,
    int n_pairs,
    int lo_expert,
    int E_local,
    int rot_in_gu,
    int rt,
    bool is_dec,
    RouteBuf Rbuf,
    int8_t* a_gu,
    float* sc_gu,
    float* ws_gu,
    cudaStream_t stream,
    AuxStreams& aux) {
  if (T <= 256 && n_pairs <= 2048 && E_local <= 256 && (H >> 7) <= 64) {
    const float norm_gu = rht_norm_f32(rot_in_gu);
    if (is_dec) {
      moe_route_and_convert_a8_v2_kernel<true><<<1 + T, 256, 0, stream>>>(
          d_ids, n_pairs, lo_expert, E_local, rt, Rbuf, x_ptr, sign_in_gu,
          H, rot_in_gu, norm_gu, a_gu, sc_gu, ws_gu, T);
    } else {
      moe_route_and_convert_a8_v2_kernel<false><<<1 + T, 256, 0, stream>>>(
          d_ids, n_pairs, lo_expert, E_local, rt, Rbuf, x_ptr, sign_in_gu,
          H, rot_in_gu, norm_gu, a_gu, sc_gu, ws_gu, T);
    }
    return;
  }
  CUDA_CHECK(cudaEventRecord(aux.ev_fork, stream));
  CUDA_CHECK(cudaStreamWaitEvent(aux.s1, aux.ev_fork, 0));
  launch_route_v3(d_ids, n_pairs, lo_expert, E_local, rt, Rbuf, stream);
  launch_convert_a8_moe(x_ptr, sign_in_gu, H, rot_in_gu, T, is_dec, a_gu, sc_gu, ws_gu, aux.s1);
  CUDA_CHECK(cudaEventRecord(aux.ev_j1, aux.s1));
  CUDA_CHECK(cudaStreamWaitEvent(stream, aux.ev_j1, 0));
}

void launch_act_rot_moe(
    const ExpertDesc* d_exp,
    const int* d_ids,
    RouteBuf Rbuf,
    const __nv_bfloat16* y_gu,
    int lo_expert,
    int I,
    int n_pairs,
    int rot_in_down,
    bool is_dec,
    bool act_1cta,
    float swiglu_limit,
    int8_t* a_dn,
    float* sc_dn,
    float* ws_dn,
    cudaStream_t stream) {
  const int act_ctas = act_1cta
                           ? std::max(1, std::min(n_pairs, 648))
                           : std::max(1, std::min((n_pairs + 7) / 8, (rot_in_down == 256) ? 648 : 864));
  if (is_dec) {
    if (rot_in_down == 256) {
      if (act_1cta) moe_act_rot_a8_v6_kernel<true, 256, true><<<act_ctas, 256, 0, stream>>>(d_exp, d_ids, Rbuf, y_gu, lo_expert, I, n_pairs, swiglu_limit, a_dn, sc_dn, ws_dn);
      else          moe_act_rot_a8_v6_kernel<true, 256, false><<<act_ctas, 256, 0, stream>>>(d_exp, d_ids, Rbuf, y_gu, lo_expert, I, n_pairs, swiglu_limit, a_dn, sc_dn, ws_dn);
    } else {
      if (act_1cta) moe_act_rot_a8_v6_kernel<true, 128, true><<<act_ctas, 256, 0, stream>>>(d_exp, d_ids, Rbuf, y_gu, lo_expert, I, n_pairs, swiglu_limit, a_dn, sc_dn, ws_dn);
      else          moe_act_rot_a8_v6_kernel<true, 128, false><<<act_ctas, 256, 0, stream>>>(d_exp, d_ids, Rbuf, y_gu, lo_expert, I, n_pairs, swiglu_limit, a_dn, sc_dn, ws_dn);
    }
  } else {
    if (rot_in_down == 256) {
      if (act_1cta) moe_act_rot_a8_v6_kernel<false, 256, true><<<act_ctas, 256, 0, stream>>>(d_exp, d_ids, Rbuf, y_gu, lo_expert, I, n_pairs, swiglu_limit, a_dn, sc_dn, ws_dn);
      else          moe_act_rot_a8_v6_kernel<false, 256, false><<<act_ctas, 256, 0, stream>>>(d_exp, d_ids, Rbuf, y_gu, lo_expert, I, n_pairs, swiglu_limit, a_dn, sc_dn, ws_dn);
    } else {
      if (act_1cta) moe_act_rot_a8_v6_kernel<false, 128, true><<<act_ctas, 256, 0, stream>>>(d_exp, d_ids, Rbuf, y_gu, lo_expert, I, n_pairs, swiglu_limit, a_dn, sc_dn, ws_dn);
      else          moe_act_rot_a8_v6_kernel<false, 128, false><<<act_ctas, 256, 0, stream>>>(d_exp, d_ids, Rbuf, y_gu, lo_expert, I, n_pairs, swiglu_limit, a_dn, sc_dn, ws_dn);
    }
  }
}

void launch_combine_moe(
    const float* d_wts,
    RouteBuf Rbuf,
    const __nv_bfloat16* y_dn,
    int T,
    int H,
    int topk,
    __nv_bfloat16* y_out,
    cudaStream_t stream) {
  if (T <= 256 && (H % 256) == 0 && topk <= 32) {
    moe_combine_v4_kernel<<<dim3(H / 256, T), 32, 0, stream>>>(d_wts, Rbuf, y_dn, H, topk, y_out);
  } else {
    moe_combine_v3_kernel<<<T, 256, 0, stream>>>(d_wts, Rbuf, y_dn, H, topk, y_out);
  }
}

torch::Tensor build_expert_table_op(
    const std::vector<torch::Tensor>& w_gu,
    const std::vector<torch::Tensor>& srow_gu,
    const std::vector<torch::Tensor>& os_gu,
    const std::vector<torch::Tensor>& w_down,
    const std::vector<torch::Tensor>& srow_down,
    const std::vector<torch::Tensor>& os_down,
    const std::vector<torch::Tensor>& is_down,
    const std::vector<double>& unit_gu,
    const std::vector<double>& unit_down,
    int64_t rot_out_gu,
    int64_t rot_in_down,
    int64_t rot_out_down,
    const std::vector<int64_t>& code_gu,
    const std::vector<int64_t>& code_down) {
  const size_t E_local = w_gu.size();
  TORCH_CHECK(E_local > 0 && E_local <= 512, "E_local must be in [1, 512], got ", E_local);
  TORCH_CHECK(srow_gu.size() == E_local && os_gu.size() == E_local && w_down.size() == E_local &&
              srow_down.size() == E_local && os_down.size() == E_local && is_down.size() == E_local &&
              unit_gu.size() == E_local && unit_down.size() == E_local &&
              code_gu.size() == E_local && code_down.size() == E_local,
              "Mismatched expert list lengths");
  auto dev = w_gu[0].device();
  TORCH_CHECK(dev.is_cuda(), "Expert weights must be on CUDA");
  c10::cuda::CUDAGuard guard(dev);
  ensure_moe_device_init(dev.index());

  std::vector<ExpertDesc> h_exp(E_local);
  const float norm_in_dn = rht_norm_f32(int(rot_in_down));
  const float norm_out_gu = rht_norm_f32(int(rot_out_gu));
  const float norm_out_dn = rht_norm_f32(int(rot_out_down));
  for (size_t e = 0; e < E_local; ++e) {
    h_exp[e].w_gu = reinterpret_cast<const uint4*>(w_gu[e].data_ptr());
    h_exp[e].srow_gu = srow_gu[e].data_ptr<float>();
    h_exp[e].os_gu = (os_gu[e].defined() && os_gu[e].numel() > 0) ? reinterpret_cast<const uint32_t*>(os_gu[e].data_ptr()) : nullptr;
    h_exp[e].w_down = reinterpret_cast<const uint4*>(w_down[e].data_ptr());
    h_exp[e].srow_down = srow_down[e].data_ptr<float>();
    h_exp[e].os_down = (os_down[e].defined() && os_down[e].numel() > 0) ? reinterpret_cast<const uint32_t*>(os_down[e].data_ptr()) : nullptr;
    h_exp[e].is_down = (is_down[e].defined() && is_down[e].numel() > 0) ? reinterpret_cast<const uint32_t*>(is_down[e].data_ptr()) : nullptr;
    h_exp[e].unit_gu = float(unit_gu[e]);
    h_exp[e].unit_down = float(unit_down[e]);
    h_exp[e].norm_in_down = norm_in_dn;
    h_exp[e].norm_out_gu = norm_out_gu;
    h_exp[e].norm_out_down = norm_out_dn;
    h_exp[e].rot_out_gu = int(rot_out_gu);
    h_exp[e].rot_in_down = int(rot_in_down);
    h_exp[e].rot_out_down = int(rot_out_down);
    h_exp[e].code_gu = int(code_gu[e]);
    h_exp[e].code_down = int(code_down[e]);
  }
  auto table = torch::empty({int64_t(E_local * sizeof(ExpertDesc))},
                            torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  CUDA_CHECK(cudaMemcpy(table.data_ptr(), h_exp.data(), E_local * sizeof(ExpertDesc), cudaMemcpyHostToDevice));
  return table;
}

void moe_forward_single_op(
    const torch::Tensor& x,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& expert_table,
    const torch::Tensor& sign_in_gu,
    int64_t H,
    int64_t I,
    int64_t E_local,
    int64_t lo_expert,
    int64_t rot_in_gu,
    int64_t rot_in_down,
    int64_t code_id,
    int64_t plan_id,
    bool act_1cta,
    double swiglu_limit,
    torch::Tensor& sorted_buf,
    torch::Tensor& place_buf,
    torch::Tensor& tiles_buf,
    torch::Tensor& counts_buf,
    torch::Tensor& hist_buf,
    torch::Tensor& a_gu,
    torch::Tensor& sc_gu,
    torch::Tensor& ws_gu,
    torch::Tensor& y_gu,
    torch::Tensor& a_dn,
    torch::Tensor& sc_dn,
    torch::Tensor& ws_dn,
    torch::Tensor& y_dn,
    torch::Tensor& y_out) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
              "x must be contiguous CUDA BF16 [T, H]");
  const int T = int(x.size(0));
  const int n_pairs = int(topk_ids.numel());
  TORCH_CHECK(T > 0 && (n_pairs % T) == 0, "Invalid topk_ids size");
  const int topk = n_pairs / T;
  const bool use_pgu = (plan_id == 6 && rot_in_down == 128 &&
                        ws_dn.numel() >= int64_t(n_pairs) * (I / 128));
  const int eff_plan = (plan_id == 6 && !use_pgu) ? 5 : int(plan_id);
  const bool is_dec = is_decode_plan(eff_plan);
  const int rt = plan_rows_per_tile(eff_plan);
  const int mt = std::max(1, std::min(n_pairs, (n_pairs + rt - 1) / rt + int(E_local)));

  c10::cuda::CUDAGuard guard(x.device());
  AuxStreams& aux = ensure_moe_device_init(x.device().index());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* d_exp = reinterpret_cast<const ExpertDesc*>(expert_table.data_ptr());
  const auto* d_ids = topk_ids.data_ptr<int>();
  const auto* d_wts = topk_weights.data_ptr<float>();
  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const uint32_t* s_in = (sign_in_gu.defined() && sign_in_gu.numel() > 0)
                             ? reinterpret_cast<const uint32_t*>(sign_in_gu.data_ptr())
                             : nullptr;
  RouteBuf Rbuf{
      sorted_buf.data_ptr<int>(),
      place_buf.data_ptr<int>(),
      reinterpret_cast<int4*>(tiles_buf.data_ptr()),
      counts_buf.data_ptr<int>(),
      hist_buf.data_ptr<int>()};

  auto* p_agu = a_gu.data_ptr<int8_t>();
  auto* p_scgu = sc_gu.data_ptr<float>();
  auto* p_wsgu = ws_gu.data_ptr<float>();
  auto* p_ygu = reinterpret_cast<__nv_bfloat16*>(y_gu.data_ptr());
  auto* p_adn = a_dn.data_ptr<int8_t>();
  auto* p_scdn = sc_dn.data_ptr<float>();
  auto* p_wsdn = ws_dn.data_ptr<float>();
  auto* p_ydn = reinterpret_cast<__nv_bfloat16*>(y_dn.data_ptr());
  auto* p_yout = reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr());

  launch_route_and_convert_flat(
      d_ids, x_ptr, s_in, T, int(H), n_pairs, int(lo_expert), int(E_local),
      int(rot_in_gu), rt, is_dec, Rbuf, p_agu, p_scgu, p_wsgu, stream, aux);

  if (use_pgu) {
    FITQ2_MOE_DISPATCH_V4(code_id, {
      pref_k128_tok16_paired_gu_gen<kCode><<<dim3(int(I) / 128, mt), 128, smem_tok16_pgu<kCode>(), stream>>>(
          d_exp, Rbuf, 0, 0, p_agu, p_scgu, p_wsgu, T, int(I), int(H), topk, n_pairs,
          float(swiglu_limit), p_adn, p_scdn, p_wsdn);
      launch_bucket_gemm_typed<kCode, false>(
          d_exp, Rbuf, 0, 0, mt, p_adn, p_scdn, p_wsdn, n_pairs, int(H), int(I), topk, 6, true, p_ydn, stream);
    });
  } else {
    FITQ2_MOE_DISPATCH_V4(code_id, {
      launch_bucket_gemm_typed<kCode, true>(
          d_exp, Rbuf, 0, 0, mt, p_agu, p_scgu, p_wsgu, T, int(2 * I), int(H), topk, eff_plan, false, p_ygu, stream);
    });
    launch_act_rot_moe(d_exp, d_ids, Rbuf, p_ygu, int(lo_expert), int(I), n_pairs, int(rot_in_down),
                       is_dec, act_1cta, float(swiglu_limit), p_adn, p_scdn, p_wsdn, stream);
    FITQ2_MOE_DISPATCH_V4(code_id, {
      launch_bucket_gemm_typed<kCode, false>(
          d_exp, Rbuf, 0, 0, mt, p_adn, p_scdn, p_wsdn, n_pairs, int(H), int(I), topk, eff_plan, false, p_ydn, stream);
    });
  }

  launch_combine_moe(d_wts, Rbuf, p_ydn, T, int(H), topk, p_yout, stream);
}

void moe_forward_mixed_op(
    const torch::Tensor& x,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& expert_table,
    const torch::Tensor& exp_bucket_gu,
    const torch::Tensor& exp_bucket_dn,
    const torch::Tensor& sign_in_gu,
    int64_t H,
    int64_t I,
    int64_t E_local,
    int64_t lo_expert,
    int64_t rot_in_gu,
    int64_t rot_in_down,
    int64_t c0,
    int64_t c1,
    int64_t c2,
    int64_t mode_id,
    int64_t plan_id,
    bool act_1cta,
    double swiglu_limit,
    torch::Tensor& sorted_buf,
    torch::Tensor& place_buf,
    torch::Tensor& tiles_buf,
    torch::Tensor& counts_buf,
    torch::Tensor& hist_buf,
    torch::Tensor& a_gu,
    torch::Tensor& sc_gu,
    torch::Tensor& ws_gu,
    torch::Tensor& y_gu,
    torch::Tensor& a_dn,
    torch::Tensor& sc_dn,
    torch::Tensor& ws_dn,
    torch::Tensor& y_dn,
    torch::Tensor& y_out) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
              "x must be contiguous CUDA BF16 [T, H]");
  const int T = int(x.size(0));
  const int n_pairs = int(topk_ids.numel());
  TORCH_CHECK(T > 0 && (n_pairs % T) == 0, "Invalid topk_ids size");
  const int topk = n_pairs / T;

  c10::cuda::CUDAGuard guard(x.device());
  AuxStreams& aux = ensure_moe_device_init(x.device().index());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* d_exp = reinterpret_cast<const ExpertDesc*>(expert_table.data_ptr());
  const auto* d_ids = topk_ids.data_ptr<int>();
  const auto* d_wts = topk_weights.data_ptr<float>();
  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const uint32_t* s_in = (sign_in_gu.defined() && sign_in_gu.numel() > 0)
                             ? reinterpret_cast<const uint32_t*>(sign_in_gu.data_ptr())
                             : nullptr;
  RouteBuf Rbuf{
      sorted_buf.data_ptr<int>(),
      place_buf.data_ptr<int>(),
      reinterpret_cast<int4*>(tiles_buf.data_ptr()),
      counts_buf.data_ptr<int>(),
      hist_buf.data_ptr<int>()};

  auto* p_agu = a_gu.data_ptr<int8_t>();
  auto* p_scgu = sc_gu.data_ptr<float>();
  auto* p_wsgu = ws_gu.data_ptr<float>();
  auto* p_ygu = reinterpret_cast<__nv_bfloat16*>(y_gu.data_ptr());
  auto* p_adn = a_dn.data_ptr<int8_t>();
  auto* p_scdn = sc_dn.data_ptr<float>();
  auto* p_wsdn = ws_dn.data_ptr<float>();
  auto* p_ydn = reinterpret_cast<__nv_bfloat16*>(y_dn.data_ptr());
  auto* p_yout = reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr());

  if (mode_id == 0) {
    Sw3Args args{
        d_exp, d_ids, d_wts, x_ptr, s_in, Rbuf,
        T, int(H), int(I), int(E_local), int(lo_expert), topk,
        int(rot_in_gu), int(rot_in_down),
        int(c0), int(c1), int(c2),
        int(plan_id), act_1cta, float(swiglu_limit), ws_dn.numel(),
        p_agu, p_scgu, p_wsgu, p_ygu, p_adn, p_scdn, p_wsdn, p_ydn, p_yout,
        stream, &aux};
    if (dispatch_sw3_group_a(args)) return;
    if (dispatch_sw3_group_b(args)) return;
    if (dispatch_sw3_group_c(args)) return;
    if (dispatch_sw3_group_d(args)) return;
    // Non-adjacent triplet falls through cleanly to Bkt-3Str below
  }

  // Method 2: Bkt-3Str concurrent 3-stream fallback (supports ANY arbitrary 3-code triplet!)
  const bool use_pgu = (plan_id == 6 && rot_in_down == 128 &&
                        ws_dn.numel() >= int64_t(n_pairs) * (I / 128));
  const int eff_plan = (plan_id == 6 && !use_pgu) ? 5 : int(plan_id);
  const bool is_dec = is_decode_plan(eff_plan);
  const int rt = plan_rows_per_tile(eff_plan);
  const int tile_stride = std::max(1, std::min(n_pairs, (n_pairs + rt - 1) / rt + int(E_local)));
  const int* d_bkt_gu = exp_bucket_gu.data_ptr<int>();
  const int* d_bkt_dn = exp_bucket_dn.data_ptr<int>();

  CUDA_CHECK(cudaEventRecord(aux.ev_fork, stream));
  CUDA_CHECK(cudaStreamWaitEvent(aux.s1, aux.ev_fork, 0));
  launch_route_mixed(d_ids, d_bkt_gu, n_pairs, int(lo_expert), int(E_local), rt, tile_stride, Rbuf, stream);
  launch_convert_a8_moe(x_ptr, s_in, int(H), int(rot_in_gu), T, is_dec, p_agu, p_scgu, p_wsgu, aux.s1);
  CUDA_CHECK(cudaEventRecord(aux.ev_j1, aux.s1));
  CUDA_CHECK(cudaStreamWaitEvent(stream, aux.ev_j1, 0));

  // Gate+Up across 3 concurrent streams
  CUDA_CHECK(cudaEventRecord(aux.ev_fork, stream));
  CUDA_CHECK(cudaStreamWaitEvent(aux.s1, aux.ev_fork, 0));
  CUDA_CHECK(cudaStreamWaitEvent(aux.s2, aux.ev_fork, 0));
  if (use_pgu) {
    FITQ2_MOE_DISPATCH_V4(c0, { pref_k128_tok16_paired_gu_gen<kCode><<<dim3(int(I) / 128, tile_stride), 128, smem_tok16_pgu<kCode>(), stream>>>(d_exp, Rbuf, 0 * tile_stride, 0, p_agu, p_scgu, p_wsgu, T, int(I), int(H), topk, n_pairs, float(swiglu_limit), p_adn, p_scdn, p_wsdn); });
    FITQ2_MOE_DISPATCH_V4(c1, { pref_k128_tok16_paired_gu_gen<kCode><<<dim3(int(I) / 128, tile_stride), 128, smem_tok16_pgu<kCode>(), aux.s1>>>(d_exp, Rbuf, 1 * tile_stride, 2, p_agu, p_scgu, p_wsgu, T, int(I), int(H), topk, n_pairs, float(swiglu_limit), p_adn, p_scdn, p_wsdn); });
    FITQ2_MOE_DISPATCH_V4(c2, { pref_k128_tok16_paired_gu_gen<kCode><<<dim3(int(I) / 128, tile_stride), 128, smem_tok16_pgu<kCode>(), aux.s2>>>(d_exp, Rbuf, 2 * tile_stride, 3, p_agu, p_scgu, p_wsgu, T, int(I), int(H), topk, n_pairs, float(swiglu_limit), p_adn, p_scdn, p_wsdn); });
  } else {
    FITQ2_MOE_DISPATCH_V4(c0, { launch_bucket_gemm_typed<kCode, true>(d_exp, Rbuf, 0 * tile_stride, 0, tile_stride, p_agu, p_scgu, p_wsgu, T, int(2 * I), int(H), topk, eff_plan, false, p_ygu, stream); });
    FITQ2_MOE_DISPATCH_V4(c1, { launch_bucket_gemm_typed<kCode, true>(d_exp, Rbuf, 1 * tile_stride, 2, tile_stride, p_agu, p_scgu, p_wsgu, T, int(2 * I), int(H), topk, eff_plan, false, p_ygu, aux.s1); });
    FITQ2_MOE_DISPATCH_V4(c2, { launch_bucket_gemm_typed<kCode, true>(d_exp, Rbuf, 2 * tile_stride, 3, tile_stride, p_agu, p_scgu, p_wsgu, T, int(2 * I), int(H), topk, eff_plan, false, p_ygu, aux.s2); });
  }
  CUDA_CHECK(cudaEventRecord(aux.ev_j1, aux.s1));
  CUDA_CHECK(cudaEventRecord(aux.ev_j2, aux.s2));
  CUDA_CHECK(cudaStreamWaitEvent(stream, aux.ev_j1, 0));
  CUDA_CHECK(cudaStreamWaitEvent(stream, aux.ev_j2, 0));

  if (!use_pgu) {
    launch_act_rot_moe(d_exp, d_ids, Rbuf, p_ygu, int(lo_expert), int(I), n_pairs, int(rot_in_down),
                       is_dec, act_1cta, float(swiglu_limit), p_adn, p_scdn, p_wsdn, stream);
  }

  if (d_bkt_dn != d_bkt_gu) {
    moe_rebucket_tiles_only_kernel<<<1, 512, 0, stream>>>(
        d_ids, d_bkt_dn, n_pairs, int(lo_expert), int(E_local), rt, tile_stride, Rbuf);
  }

  // Down across 3 concurrent streams
  CUDA_CHECK(cudaEventRecord(aux.ev_fork, stream));
  CUDA_CHECK(cudaStreamWaitEvent(aux.s1, aux.ev_fork, 0));
  CUDA_CHECK(cudaStreamWaitEvent(aux.s2, aux.ev_fork, 0));
  FITQ2_MOE_DISPATCH_V4(c0, { launch_bucket_gemm_typed<kCode, false>(d_exp, Rbuf, 0 * tile_stride, 0, tile_stride, p_adn, p_scdn, p_wsdn, n_pairs, int(H), int(I), topk, eff_plan, use_pgu, p_ydn, stream); });
  FITQ2_MOE_DISPATCH_V4(c1, { launch_bucket_gemm_typed<kCode, false>(d_exp, Rbuf, 1 * tile_stride, 2, tile_stride, p_adn, p_scdn, p_wsdn, n_pairs, int(H), int(I), topk, eff_plan, use_pgu, p_ydn, aux.s1); });
  FITQ2_MOE_DISPATCH_V4(c2, { launch_bucket_gemm_typed<kCode, false>(d_exp, Rbuf, 2 * tile_stride, 3, tile_stride, p_adn, p_scdn, p_wsdn, n_pairs, int(H), int(I), topk, eff_plan, use_pgu, p_ydn, aux.s2); });
  CUDA_CHECK(cudaEventRecord(aux.ev_j1, aux.s1));
  CUDA_CHECK(cudaEventRecord(aux.ev_j2, aux.s2));
  CUDA_CHECK(cudaStreamWaitEvent(stream, aux.ev_j1, 0));
  CUDA_CHECK(cudaStreamWaitEvent(stream, aux.ev_j2, 0));

  launch_combine_moe(d_wts, Rbuf, p_ydn, T, int(H), topk, p_yout, stream);
}

}  // namespace fitq2_ext
