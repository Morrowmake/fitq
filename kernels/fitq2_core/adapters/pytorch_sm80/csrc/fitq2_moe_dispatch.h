// SPDX-License-Identifier: Apache-2.0
// Internal dispatch interface between fitq2_moe_ops.cu and parallel Sw3 TUs.
// Compiles strictly against unified fitq2_core/detail headers (zero duplicated kernel code).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "fitq2_core/detail/fitq2_moe_common.cuh"
#include "fitq2_core/detail/fitq2_moe_v2_kernels.cuh"

namespace fitq2_ext {

struct AuxStreams {
  cudaStream_t s1 = nullptr;
  cudaStream_t s2 = nullptr;
  cudaEvent_t ev_fork = nullptr;
  cudaEvent_t ev_j1 = nullptr;
  cudaEvent_t ev_j2 = nullptr;
  bool init = false;
};

static inline bool is_decode_plan(int plan_id) {
  return plan_id == 0 || plan_id == 3 || plan_id == 4;
}

static inline int plan_rows_per_tile(int plan_id) {
  switch (plan_id) {
    case 0:
    case 3:
    case 4:
      return 8;
    case 5:
    case 6:
      return 16;
    case 1:
      return 32;
    default:
      return 64;
  }
}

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
    fitq2_moe::RouteBuf Rbuf,
    int8_t* a_gu,
    float* sc_gu,
    float* ws_gu,
    cudaStream_t stream,
    AuxStreams& aux);

void launch_act_rot_moe(
    const fitq2_moe::ExpertDesc* d_exp,
    const int* d_ids,
    fitq2_moe::RouteBuf Rbuf,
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
    cudaStream_t stream);

void launch_combine_moe(
    const float* d_wts,
    fitq2_moe::RouteBuf Rbuf,
    const __nv_bfloat16* y_dn,
    int T,
    int H,
    int topk,
    __nv_bfloat16* y_out,
    cudaStream_t stream);

// Parallel Sw3 registration & dispatch across 4 TUs (2 adjacent triplets per TU)
void init_sw3_group_a();
void init_sw3_group_b();
void init_sw3_group_c();
void init_sw3_group_d();

struct Sw3Args {
  const fitq2_moe::ExpertDesc* d_exp;
  const int* d_ids;
  const float* d_wts;
  const __nv_bfloat16* x_ptr;
  const uint32_t* sign_in_gu;
  fitq2_moe::RouteBuf Rbuf;
  int T, H, I, E_local, lo_expert, topk;
  int rot_in_gu, rot_in_down;
  int c0, c1, c2;
  int plan_id;
  bool act_1cta;
  float swiglu_limit;
  int64_t ws_dn_numel;
  int8_t* a_gu;
  float* sc_gu;
  float* ws_gu;
  __nv_bfloat16* y_gu;
  int8_t* a_dn;
  float* sc_dn;
  float* ws_dn;
  __nv_bfloat16* y_dn;
  __nv_bfloat16* y_out;
  cudaStream_t stream;
  AuxStreams* aux;
};

bool dispatch_sw3_group_a(const Sw3Args& a);
bool dispatch_sw3_group_b(const Sw3Args& a);
bool dispatch_sw3_group_c(const Sw3Args& a);
bool dispatch_sw3_group_d(const Sw3Args& a);

}  // namespace fitq2_ext
