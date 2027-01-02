// SPDX-License-Identifier: Apache-2.0
// Unified fitq2_core CUDA MoE entry point for sm_80 (A100) and sm_86 (RTX 3080 Ti / 3090).
// Enforces FITQ2_CORE_ABI_VERSION, ArchPolicy<kArch>, and static caller-owned scratch.
#pragma once

#include "abi.h"
#include "arch_policy.cuh"
#include "codec_cuda.cuh"
#include "epilogue_cuda.cuh"
#include "hadamard_cuda.cuh"
#include "plan.h"
#include "repack.h"
#include "spec.h"

#if defined(__CUDACC__)
#include "detail/fitq2_sm86_variants.cuh"
#endif

namespace fitq2_core {

// Compile-time verification that adapter & core share the exact ABI contract.
inline bool check_abi_version(uint32_t expected = FITQ2_CORE_ABI_VERSION) noexcept {
  return abi_version() == expected;
}

}  // namespace fitq2_core
