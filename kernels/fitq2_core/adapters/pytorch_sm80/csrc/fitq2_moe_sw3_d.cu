// SPDX-License-Identifier: Apache-2.0
#include "fitq2_moe_sw3_impl.cuh"

namespace fitq2_ext {

void init_sw3_group_d() {
  set_moe_sw3_smem_v2<FQ4P5, FQ5, FQ5P5>();
  set_moe_sw3_smem_v2<FQ5, FQ5P5, FQ6>();
}

bool dispatch_sw3_group_d(const Sw3Args& a) {
  if (a.c0 == FQ4P5 && a.c1 == FQ5 && a.c2 == FQ5P5) {
    launch_sw3_triplet_v2<FQ4P5, FQ5, FQ5P5>(a);
    return true;
  }
  if (a.c0 == FQ5 && a.c1 == FQ5P5 && a.c2 == FQ6) {
    launch_sw3_triplet_v2<FQ5, FQ5P5, FQ6>(a);
    return true;
  }
  return false;
}

}  // namespace fitq2_ext
