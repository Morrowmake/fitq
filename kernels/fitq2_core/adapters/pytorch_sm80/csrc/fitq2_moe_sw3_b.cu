// SPDX-License-Identifier: Apache-2.0
#include "fitq2_moe_sw3_impl.cuh"

namespace fitq2_ext {

void init_sw3_group_b() {
  set_moe_sw3_smem_v2<FQ2P5, FQ3, FQ3P5>();
  set_moe_sw3_smem_v2<FQ3, FQ3P5, FQ4>();
}

bool dispatch_sw3_group_b(const Sw3Args& a) {
  if (a.c0 == FQ2P5 && a.c1 == FQ3 && a.c2 == FQ3P5) {
    launch_sw3_triplet_v2<FQ2P5, FQ3, FQ3P5>(a);
    return true;
  }
  if (a.c0 == FQ3 && a.c1 == FQ3P5 && a.c2 == FQ4) {
    launch_sw3_triplet_v2<FQ3, FQ3P5, FQ4>(a);
    return true;
  }
  return false;
}

}  // namespace fitq2_ext
