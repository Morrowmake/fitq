// SPDX-License-Identifier: Apache-2.0
// Public header compile verification for every header under include/fitq2_core/ (sm_80 and sm_86).
#include <cstdio>

#include "fitq2_core/abi.h"
#include "fitq2_core/arch_policy.cuh"
#include "fitq2_core/codec_cuda.cuh"
#include "fitq2_core/cpu_avx512vnni.h"
#include "fitq2_core/dense_cuda.cuh"
#include "fitq2_core/epilogue_cuda.cuh"
#include "fitq2_core/general_fallback_cuda.cuh"
#include "fitq2_core/general_fallback_host.h"
#include "fitq2_core/hadamard_cuda.cuh"
#include "fitq2_core/moe_cuda.cuh"
#include "fitq2_core/plan.h"
#include "fitq2_core/repack.h"
#include "fitq2_core/spec.h"

int main() {
  using namespace fitq2_core;
  static_assert(ArchPolicy<Arch::SM_80>::kMaxOptInSmemBytes == 163840u, "sm_80 SMEM policy");
  static_assert(ArchPolicy<Arch::SM_86>::kMaxOptInSmemBytes == 101376u, "sm_86 SMEM policy");
  if (!check_abi_version()) return 1;
  std::printf("[PASS] All public fitq2_core headers compiled cleanly (ABI v%u)\n", abi_version());
  return 0;
}
