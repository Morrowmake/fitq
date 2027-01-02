// SPDX-License-Identifier: Apache-2.0
// Shared template implementation for parallel InCTA-Sw3 TUs.
#pragma once

#include <torch/extension.h>
#include <algorithm>

#include "fitq2_moe_dispatch.h"
#include "fitq2_core/detail/fitq2_moe_mixed_kernels.cuh"

namespace fitq2_ext {

using namespace fitq2;
using namespace fitq2_moe;

template <int C0, int C1, int C2>
static inline void set_moe_sw3_smem_v2() {
  auto set_sm = [](auto fn, size_t sz) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sz));
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute moe sw3 failed: ", cudaGetErrorString(e));
  };
  const size_t sdec = std::max({smem_dec8_u2_s2<C0>(), smem_dec8_u2_s2<C1>(), smem_dec8_u2_s2<C2>()});
  const size_t sp32 = std::max({smem_p32x128<C0>(), smem_p32x128<C1>(), smem_p32x128<C2>()});
  const size_t sp64 = std::max({smem_p64<C0>(), smem_p64<C1>(), smem_p64<C2>()});
  const size_t st16 = std::max({smem_tok16<C0>(), smem_tok16<C1>(), smem_tok16<C2>()});
  const size_t spgu = std::max({smem_tok16_pgu<C0>(), smem_tok16_pgu<C1>(), smem_tok16_pgu<C2>()});

  set_sm(dec8_cp42_sw3<C0, C1, C2, true>, sdec);
  set_sm(dec8_cp42_sw3<C0, C1, C2, false>, sdec);
  set_sm(dec8_wk_canon_sw3<C0, C1, C2, true, 2, 2>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_sw3<C0, C1, C2, false, 2, 2>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_sw3<C0, C1, C2, true, 2, 4>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_sw3<C0, C1, C2, false, 2, 4>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_sw3<C0, C1, C2, true, 4, 2>, kMaxOptinSmem);
  set_sm(dec8_wk_canon_sw3<C0, C1, C2, false, 4, 2>, kMaxOptinSmem);
  set_sm(pref_k128_p32x128_sw3<C0, C1, C2, true>, sp32);
  set_sm(pref_k128_p32x128_sw3<C0, C1, C2, false>, sp32);
  set_sm(pref_k128_4w_sw3<C0, C1, C2, true>, sp64);
  set_sm(pref_k128_4w_sw3<C0, C1, C2, false>, sp64);
  set_sm(pref_k128_tok16_sw3<C0, C1, C2, true, false>, st16);
  set_sm(pref_k128_tok16_sw3<C0, C1, C2, false, false>, st16);
  set_sm(pref_k128_tok16_sw3<C0, C1, C2, false, true>, st16);
  set_sm(pref_k128_tok16_pgu_sw3<C0, C1, C2>, spgu);
}

template <int C0, int C1, int C2, bool kByToken>
static inline void launch_sw3_gemm(
    const Sw3Args& a,
    int mt,
    const int8_t* x_in,
    const float* sc_in,
    const float* ws_in,
    int M_in,
    int N,
    int K,
    int plan_id,
    bool read_blk_ws,
    __nv_bfloat16* y_out) {
  const size_t sdec = std::max({smem_dec8_u2_s2<C0>(), smem_dec8_u2_s2<C1>(), smem_dec8_u2_s2<C2>()});
  const size_t sp32 = std::max({smem_p32x128<C0>(), smem_p32x128<C1>(), smem_p32x128<C2>()});
  const size_t sp64 = std::max({smem_p64<C0>(), smem_p64<C1>(), smem_p64<C2>()});
  const size_t st16 = std::max({smem_tok16<C0>(), smem_tok16<C1>(), smem_tok16<C2>()});

  if (plan_id == 4) {
    const size_t swk4 = std::max({smem_wk_canon<C0, 4, 2>(K), smem_wk_canon<C1, 4, 2>(K), smem_wk_canon<C2, 4, 2>(K)});
    if (swk4 <= kMaxOptinSmem) {
      dec8_wk_canon_sw3<C0, C1, C2, kByToken, 4, 2><<<dim3(N / 128, mt), 512, swk4, a.stream>>>(
          a.d_exp, a.Rbuf, reinterpret_cast<const uint4*>(x_in), sc_in, ws_in, M_in, N, K, a.topk, y_out);
      return;
    }
    plan_id = 3;
  }
  if (plan_id == 3) {
    const size_t swk2_m4 = std::max({smem_wk_canon<C0, 2, 4>(K), smem_wk_canon<C1, 2, 4>(K), smem_wk_canon<C2, 2, 4>(K)});
    if (swk2_m4 <= 81920u) {
      dec8_wk_canon_sw3<C0, C1, C2, kByToken, 2, 4><<<dim3(N / 128, mt), 256, swk2_m4, a.stream>>>(
          a.d_exp, a.Rbuf, reinterpret_cast<const uint4*>(x_in), sc_in, ws_in, M_in, N, K, a.topk, y_out);
      return;
    }
    const size_t swk2 = std::max({smem_wk_canon<C0, 2, 2>(K), smem_wk_canon<C1, 2, 2>(K), smem_wk_canon<C2, 2, 2>(K)});
    if (swk2 <= kMaxOptinSmem) {
      dec8_wk_canon_sw3<C0, C1, C2, kByToken, 2, 2><<<dim3(N / 128, mt), 256, swk2, a.stream>>>(
          a.d_exp, a.Rbuf, reinterpret_cast<const uint4*>(x_in), sc_in, ws_in, M_in, N, K, a.topk, y_out);
      return;
    }
    plan_id = 0;
  }
  if (plan_id == 0) {
    dec8_cp42_sw3<C0, C1, C2, kByToken><<<dim3(N / 128, mt), 128, sdec, a.stream>>>(
        a.d_exp, a.Rbuf, reinterpret_cast<const uint4*>(x_in), sc_in, ws_in, M_in, N, K, a.topk, y_out);
  } else if (plan_id == 5 || plan_id == 6) {
    if constexpr (!kByToken) {
      if (read_blk_ws) {
        pref_k128_tok16_sw3<C0, C1, C2, false, true><<<dim3(N / 128, mt), 128, st16, a.stream>>>(
            a.d_exp, a.Rbuf, x_in, sc_in, ws_in, M_in, N, K, a.topk, y_out);
        return;
      }
    }
    pref_k128_tok16_sw3<C0, C1, C2, kByToken, false><<<dim3(N / 128, mt), 128, st16, a.stream>>>(
        a.d_exp, a.Rbuf, x_in, sc_in, ws_in, M_in, N, K, a.topk, y_out);
  } else if (plan_id == 1) {
    pref_k128_p32x128_sw3<C0, C1, C2, kByToken><<<dim3(N / 128, mt), 128, sp32, a.stream>>>(
        a.d_exp, a.Rbuf, x_in, sc_in, ws_in, M_in, N, K, a.topk, y_out);
  } else {
    pref_k128_4w_sw3<C0, C1, C2, kByToken><<<dim3(N / 128, mt), 128, sp64, a.stream>>>(
        a.d_exp, a.Rbuf, x_in, sc_in, ws_in, M_in, N, K, a.topk, y_out);
  }
}

template <int C0, int C1, int C2>
static inline void launch_sw3_triplet_v2(const Sw3Args& a) {
  const int n_pairs = a.T * a.topk;
  const bool use_pgu = (a.plan_id == 6 && a.rot_in_down == 128 &&
                        a.ws_dn_numel >= int64_t(n_pairs) * (a.I / 128));
  const int eff_plan = (a.plan_id == 6 && !use_pgu) ? 5 : a.plan_id;
  const bool is_dec = is_decode_plan(eff_plan);
  const int rt = plan_rows_per_tile(eff_plan);
  const int mt = std::max(1, std::min(n_pairs, (n_pairs + rt - 1) / rt + a.E_local));

  launch_route_and_convert_flat(
      a.d_ids, a.x_ptr, a.sign_in_gu, a.T, a.H, n_pairs, a.lo_expert, a.E_local,
      a.rot_in_gu, rt, is_dec, a.Rbuf, a.a_gu, a.sc_gu, a.ws_gu, a.stream, *a.aux);

  if (use_pgu) {
    const size_t spgu = std::max({smem_tok16_pgu<C0>(), smem_tok16_pgu<C1>(), smem_tok16_pgu<C2>()});
    pref_k128_tok16_pgu_sw3<C0, C1, C2><<<dim3(a.I / 128, mt), 128, spgu, a.stream>>>(
        a.d_exp, a.Rbuf, a.a_gu, a.sc_gu, a.ws_gu, a.T, a.I, a.H, a.topk, n_pairs,
        a.swiglu_limit, a.a_dn, a.sc_dn, a.ws_dn);
    launch_sw3_gemm<C0, C1, C2, false>(a, mt, a.a_dn, a.sc_dn, a.ws_dn, n_pairs, a.H, a.I, 6, true, a.y_dn);
  } else {
    launch_sw3_gemm<C0, C1, C2, true>(a, mt, a.a_gu, a.sc_gu, a.ws_gu, a.T, 2 * a.I, a.H, eff_plan, false, a.y_gu);
    launch_act_rot_moe(a.d_exp, a.d_ids, a.Rbuf, a.y_gu, a.lo_expert, a.I, n_pairs,
                       a.rot_in_down, is_dec, a.act_1cta, a.swiglu_limit, a.a_dn, a.sc_dn, a.ws_dn, a.stream);
    launch_sw3_gemm<C0, C1, C2, false>(a, mt, a.a_dn, a.sc_dn, a.ws_dn, n_pairs, a.H, a.I, eff_plan, false, a.y_dn);
  }

  launch_combine_moe(a.d_wts, a.Rbuf, a.y_dn, a.T, a.H, a.topk, a.y_out, a.stream);
}

}  // namespace fitq2_ext
