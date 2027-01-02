// SPDX-License-Identifier: Apache-2.0
// PyTorch / pybind11 bindings for unified fitq2_core v2 sm_80 kernel suite (MoE + Dense + Isolated General Fallback).
#include <torch/extension.h>
#include "fitq2_core/abi.h"
#include "fitq2_ops.h"

namespace fitq2_ext {

int64_t abi_version_op() {
  return static_cast<int64_t>(fitq2_core::abi_version());
}

}  // namespace fitq2_ext

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "fitq2_core v2 sm_80 CUDA kernel suite (unified MoE single/mixed + Dense GEMM + isolated general fallback)";
  m.def("abi_version", &fitq2_ext::abi_version_op,
        "Return FITQ2_CORE_ABI_VERSION enforced by all unified adapters");
  m.def("repack_hybrid", &fitq2_ext::repack_hybrid_cpu_or_cuda,
        "Repack FITQ 2.0 [K/16, N/16, W] uint32 raw tiles into sm_80 hybrid [N/128, K/64, 8, W, 4] uint32 layout");
  m.def("convert_a8", &fitq2_ext::convert_a8_op,
        "WHT-256 + block-128 INT8 activation conversion (normative IEEE-754)");
  m.def("dense_gemm", &fitq2_ext::dense_gemm_op,
        "FITQ 2.0 Dense GEMM from pre-converted A8 activations (shared-input fast path)");
  m.def("dense_linear", &fitq2_ext::dense_linear_op,
        "FITQ 2.0 Dense Linear E2E (convert_a8 + GEMM + unrotate128 epilogue, zero host sync)");
  m.def("build_expert_table", &fitq2_ext::build_expert_table_op,
        "Build persistent GPU ExpertDesc[E_local] descriptor table at load time");
  m.def("moe_forward_single", &fitq2_ext::moe_forward_single_op,
        "FITQ 2.0 Single-Code MoE forward (all 11 V=4 codes, CUDA-graph safe)");
  m.def("moe_forward_mixed", &fitq2_ext::moe_forward_mixed_op,
        "FITQ 2.0 Mixed-Code MoE forward (InCTA-Sw3 adjacent triplets + Bkt-3Str fallback, CUDA-graph safe)");
  m.def("codes_info", &fitq2_ext::codes_info_op,
        "Return supported FITQ 2.0 V=4 code metadata table");
  m.def("dense_linear_general", &fitq2_ext::dense_linear_general_op,
        "Isolated general-fallback FITQ 2.0 dense linear (all 16 codes, arbitrary rot_in/rot_out, non-128 dims, bias, mask)");
  m.def("moe_forward_general", &fitq2_ext::moe_forward_general_op,
        "Isolated general-fallback FITQ 2.0 MoE forward (>4 codes/layer, all 16 codes, non-128 dims, GeGLU/SwiGLU/Relu2Tanh, bias, split_gate_up)");
}
