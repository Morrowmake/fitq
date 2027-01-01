// SPDX-License-Identifier: Apache-2.0
// Internal C++ op declarations for fitq2_core v2 sm_80 PyTorch extension.
#pragma once

#include <torch/extension.h>
#include <cstdint>
#include <vector>

namespace fitq2_ext {

int64_t abi_version_op();

torch::Tensor repack_hybrid_cpu_or_cuda(const torch::Tensor& raw_w, int64_t N, int64_t K, int64_t code_id);

void convert_a8_op(
    const torch::Tensor& x,
    const torch::Tensor& sign_in,
    int64_t rot_in,
    bool quad_out,
    torch::Tensor& a_out,
    torch::Tensor& scale_bm,
    torch::Tensor& wsum);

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
    torch::Tensor& y_out);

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
    torch::Tensor& y_out);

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
    const std::vector<int64_t>& code_down);

// plan_id for MoE: 0 = dec8, 1 = p32x128, 2 = p64x128, 3 = dec8_wk2, 4 = dec8_wk4, 5 = p16x128, 6 = p16x128_pgu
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
    torch::Tensor& y_out);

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
    torch::Tensor& y_out);

pybind11::dict codes_info_op();

// Strictly isolated general-fallback ops (compiled in separate TU fitq2_general_ops.cu;
// never included or called by fast-path dense/MoE TUs).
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
    torch::Tensor& y_out);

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
    torch::Tensor& y_out);

}  // namespace fitq2_ext
