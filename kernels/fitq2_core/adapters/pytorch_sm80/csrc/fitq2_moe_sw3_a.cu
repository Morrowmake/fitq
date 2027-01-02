// SPDX-License-Identifier: Apache-2.0
#include "fitq2_moe_sw3_impl.cuh"

namespace fitq2_ext {

void init_sw3_group_a() {
  set_moe_sw3_smem_v2<FQ1P75, FQ2, FQ2P5>();
  set_moe_sw3_smem_v2<FQ2, FQ2P5, FQ3>();
}

bool dispatch_sw3_group_a(const Sw3Args& a) {
  if (a.c0 == FQ1P75 && a.c1 == FQ2 && a.c2 == FQ2P5) {
    launch_sw3_triplet_v2<FQ1P75, FQ2, FQ2P5>(a);
    return true;
  }
  if (a.c0 == FQ2 && a.c1 == FQ2P5 && a.c2 == FQ3) {
    launch_sw3_triplet_v2<FQ2, FQ2P5, FQ3>(a);
    return true;
  }
  return false;
}

}  // namespace fitq2_ext
