// SPDX-License-Identifier: Apache-2.0
// Architecture policy traits for fitq2_core: single source of truth separating sm_80 (A100)
// and sm_86 (RTX 3080 Ti / 3090) hardware parameters without runtime branches.
#pragma once

#include <cstdint>
#include "abi.h"

namespace fitq2_core {

enum class L2Policy : uint8_t {
  EVICT_NORMAL = 0,       // createpolicy.fractional.L2::evict_normal + L2::cache_hint (40 MiB A100 L2)
  EVICT_FIRST = 1,        // createpolicy.fractional.L2::evict_first  + L2::cache_hint
  EVICT_FIRST_256B = 2,   // createpolicy.fractional.L2::evict_first  + L2::256B.L2::cache_hint
  PLAIN_256B = 3,         // cp.async.cg.shared.global.L2::256B (no cache_hint)
  PLAIN_NOHINT = 4,       // cp.async.cg.shared.global (pure)
};

template <Arch kArch>
struct ArchPolicy;

// NVIDIA A100 (sm_80): 164 KiB opt-in SMEM, 40 MiB L2, BF16 output.
//   - kTok16MinBlocks = 4: leaves enough register budget in pref_k128_tok16_gen to avoid local spills
//   - kFq5ShflDecodeHalfU2 = true: warp-shuffle reduction for FQ5 decode_half_u2
//   - kFq5ShflDecodeQuad   = false: keeps parallel LDS path where shuffle serializes
template <>
struct ArchPolicy<Arch::SM_80> {
  static constexpr Arch kArch = Arch::SM_80;
  static constexpr OutputDtype kOutDtype = OutputDtype::BF16;
  static constexpr size_t kMaxOptInSmemBytes = 163840u;
  static constexpr size_t kL2Bytes = 40u * 1024u * 1024u;
  static constexpr int kTok16MinBlocks = 4;
  static constexpr bool kFq5ShflDecodeHalfU2 = true;
  static constexpr bool kFq5ShflDecodeQuad = false;
  static constexpr L2Policy kDecodeL2Policy = L2Policy::EVICT_NORMAL;
  static constexpr L2Policy kDecodeT1L2Policy = L2Policy::EVICT_FIRST;
};

// NVIDIA RTX 3080 Ti / 3090 (sm_86): 99 KiB opt-in SMEM, 6 MiB L2, FP32 output.
//   - kDecodeL2Policy = L2Policy::EVICT_FIRST: avoids thrashing the 6 MiB L2 with streaming weights
//   - kFq5ShflDecodeHalfU2 = false: keeps direct LDS decode on sm_86
template <>
struct ArchPolicy<Arch::SM_86> {
  static constexpr Arch kArch = Arch::SM_86;
  static constexpr OutputDtype kOutDtype = OutputDtype::FP32;
  static constexpr size_t kMaxOptInSmemBytes = 101376u;
  static constexpr size_t kL2Bytes = 6u * 1024u * 1024u;
  static constexpr int kTok16MinBlocks = 4;
  static constexpr bool kFq5ShflDecodeHalfU2 = false;
  static constexpr bool kFq5ShflDecodeQuad = false;
  static constexpr L2Policy kDecodeL2Policy = L2Policy::EVICT_FIRST;
  static constexpr L2Policy kDecodeT1L2Policy = L2Policy::EVICT_FIRST;
};

#if defined(__CUDACC__)

template <L2Policy kPol>
__device__ __forceinline__ uint64_t make_l2_policy_desc() {
  uint64_t pol = 0;
  if constexpr (kPol == L2Policy::EVICT_NORMAL) {
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  } else if constexpr (kPol == L2Policy::EVICT_FIRST || kPol == L2Policy::EVICT_FIRST_256B) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  }
  return pol;
}

template <L2Policy kPol>
__device__ __forceinline__ void cp_async16_pol(uint32_t dst_smem, const void* src_glob, uint64_t pol) {
  if constexpr (kPol == L2Policy::EVICT_NORMAL || kPol == L2Policy::EVICT_FIRST) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(dst_smem), "l"(src_glob), "l"(pol) : "memory");
  } else if constexpr (kPol == L2Policy::EVICT_FIRST_256B) {
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(dst_smem), "l"(src_glob), "l"(pol) : "memory");
  } else if constexpr (kPol == L2Policy::PLAIN_256B) {
    (void)pol;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                 :: "r"(dst_smem), "l"(src_glob) : "memory");
  } else {
    (void)pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(dst_smem), "l"(src_glob) : "memory");
  }
}

template <int W, L2Policy kPol>
__device__ __forceinline__ void cp_async_tile_lane_pol(
    uint32_t dst_lane, const uint4* src_lane, int lane, uint64_t pol) {
  if constexpr (W <= 32) {
    if (lane < W) cp_async16_pol<kPol>(dst_lane, src_lane, pol);
  } else {
    cp_async16_pol<kPol>(dst_lane, src_lane, pol);
    if (lane < W - 32) cp_async16_pol<kPol>(dst_lane + 512u, src_lane + 32, pol);
  }
}

#endif  // __CUDACC__

}  // namespace fitq2_core
