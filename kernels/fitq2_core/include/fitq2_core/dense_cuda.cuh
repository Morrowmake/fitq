// SPDX-License-Identifier: Apache-2.0
// Unified fitq2_core CUDA Dense entry point for sm_80 (A100).
// Enforces FITQ2_CORE_ABI_VERSION and keeps dense fast-path kernels strictly isolated from fallback TUs.
#pragma once

#include "abi.h"
#include "arch_policy.cuh"
#include "repack.h"
#include "spec.h"

#if defined(__CUDACC__)
#include "detail/fitq2_dense_common.cuh"
#endif

namespace fitq2_core {

// Dense fast-path eligibility check (non-128, sub-2-bit, rot_out != 128, bias route to isolated general_fallback_cuda.cuh).
inline bool is_dense_fast_path_eligible(
    int32_t N, int32_t K, int32_t rot_in, int32_t rot_out, uint8_t code_id, bool has_bias) noexcept {
  if (has_bias) return false;
  if (N <= 0 || K <= 0 || (N % 128) != 0 || (K % 128) != 0) return false;
  if (!is_supported_rot_in(rot_in) || rot_out != 128) return false;
  return code_id >= static_cast<uint8_t>(Code::FQ1P75) &&
         code_id <= static_cast<uint8_t>(Code::PLAIN8);
}

}  // namespace fitq2_core
