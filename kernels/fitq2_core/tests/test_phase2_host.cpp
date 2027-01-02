// SPDX-License-Identifier: Apache-2.0
// Phase 2 host unit test for fitq2_core: plan.h loader/validator, fail-loud strict mode,
// monotonic T-cutoff dispatch, and ABI/arch mismatch refusal.
#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>
#include <unistd.h>

#include "fitq2_core/plan.h"

using namespace fitq2_core;

int main() {
  DispatchPlan p{};

  // 1. Strict mode refuses missing plan path
  LoadResult r = load_dispatch_plan("", Arch::SM_80, p, /*strict=*/true, /*allow_builtin_default=*/false);
  assert(!r.ok() && r.status == Status::ERR_MISSING_PLAN);

  // 2. Strict mode refuses non-existent file
  r = load_dispatch_plan("/tmp/does_not_exist_fitq2_plan.json", Arch::SM_80, p, true, false);
  assert(!r.ok() && r.status == Status::ERR_MISSING_PLAN);

  // 3. Explicit offline opt-in allows builtin default
  r = load_dispatch_plan("", Arch::SM_80, p, /*strict=*/false, /*allow_builtin_default=*/true);
  assert(r.ok() && p.source_path == "builtin_default");
  assert(p.select(1) == PlanId::DEC8_SPLIT_K);
  assert(p.select(2) == PlanId::DEC8_WK_CANON);
  assert(p.select(16) == PlanId::DEC8_U2_S2);
  assert(p.select(256) == PlanId::PREF_TOK16);
  assert(p.select(512) == PlanId::PREF_P32X128);

  // 4. Valid JSON parses & dispatches cleanly
  const std::string good_json =
      "{\"schema_version\":1,\"abi_version\":1,\"arch\":\"sm_80\",\"family\":\"moe_gated_3code\","
      "\"rules\":[{\"max_T\":1,\"plan\":4},{\"max_T\":2,\"plan\":3},"
      "{\"max_T\":64,\"plan\":0},{\"max_T\":256,\"plan\":5},{\"max_T\":2147483647,\"plan\":1}]}";
  r = parse_dispatch_plan_json(good_json, Arch::SM_80, "inline_good", p);
  assert(r.ok() && p.family == "moe_gated_3code" && p.rules.size() == 5);
  assert(p.select(1) == PlanId::DEC8_SPLIT_K);
  assert(p.select(2) == PlanId::DEC8_WK_CANON);
  assert(p.select(64) == PlanId::DEC8_U2_S2);
  assert(p.select(192) == PlanId::PREF_TOK16);
  assert(p.select(1024) == PlanId::PREF_P32X128);

  // 5. Arch mismatch refused loudly
  r = parse_dispatch_plan_json(good_json, Arch::SM_86, "inline_arch_mismatch", p);
  assert(!r.ok() && r.status == Status::ERR_UNSUPPORTED_ARCH);

  // 6. ABI version mismatch refused loudly
  const std::string bad_abi =
      "{\"schema_version\":1,\"abi_version\":99,\"arch\":\"sm_80\",\"rules\":[{\"max_T\":2147483647,\"plan\":0}]}";
  r = parse_dispatch_plan_json(bad_abi, Arch::SM_80, "inline_bad_abi", p);
  assert(!r.ok() && r.status == Status::ERR_ABI_MISMATCH);

  // 7. Non-monotonic max_T refused loudly
  const std::string non_mono =
      "{\"schema_version\":1,\"abi_version\":1,\"arch\":\"sm_80\","
      "\"rules\":[{\"max_T\":64,\"plan\":0},{\"max_T\":32,\"plan\":3}]}";
  r = parse_dispatch_plan_json(non_mono, Arch::SM_80, "inline_non_mono", p);
  assert(!r.ok() && r.status == Status::ERR_MISSING_PLAN);

  // 8. Round-trip file load (PID-unique temp file, cleaned up after check)
  const std::string tmp_path = "/tmp/fitq2_core_test_plan_" + std::to_string(static_cast<long>(getpid())) + ".json";
  { std::ofstream ofs(tmp_path); ofs << good_json; }
  r = load_dispatch_plan(tmp_path, Arch::SM_80, p, /*strict=*/true);
  std::remove(tmp_path.c_str());
  assert(r.ok() && p.source_path == tmp_path && p.select(192) == PlanId::PREF_TOK16);

  std::printf("PHASE2_HOST_TESTS_PASS: 8/8 plan validation & dispatch checks OK\n");
  return 0;
}
