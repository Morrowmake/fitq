// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 per-card dispatch plan loader, schema validator, and monotonic T-cutoff dispatcher.
// Fail-loud plan loader in strict mode; explicit opt-in fallback default.
#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "abi.h"

namespace fitq2_core {

enum class PlanId : int32_t {
  DEC8_U2_S2 = 0,       // plan 0: decode_half_u2 (T=4..64 / mid)
  PREF_P32X128 = 1,     // plan 1: 32x128 prefill (T >= 512)
  PREF_K64 = 2,         // plan 2: legacy k64 prefill
  DEC8_WK_CANON = 3,    // plan 3: warp-K decode_quad (T=2..8)
  DEC8_SPLIT_K = 4,     // plan 4: split-K decode (T=1)
  PREF_TOK16 = 5,       // plan 5: tok16 paired GU + down (T=128..256)
  SM86_DIRECT_F32 = 10, // plan 10: sm_86 direct FP32 decode/prefill
};

struct PlanRule {
  int32_t max_T = 0;  // inclusive upper bound for T; last rule may use 2147483647
  PlanId plan_id = PlanId::DEC8_U2_S2;
};

struct DispatchPlan {
  int32_t schema_version = 1;
  uint32_t abi_version = FITQ2_CORE_ABI_VERSION;
  Arch arch = Arch::SM_80;
  std::string family;
  std::string source_path;
  std::vector<PlanRule> rules;  // strictly increasing max_T

  PlanId select(int32_t T) const {
    for (const auto& r : rules) {
      if (T <= r.max_T) return r.plan_id;
    }
    return rules.empty() ? PlanId::DEC8_U2_S2 : rules.back().plan_id;
  }
};

namespace detail {

inline bool extract_json_int(const std::string& s, const std::string& key, int64_t& out) {
  const std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return false;
  p = s.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
  if (p >= s.size() || (!std::isdigit(static_cast<unsigned char>(s[p])) && s[p] != '-')) return false;
  char* end = nullptr;
  out = std::strtoll(s.c_str() + p, &end, 10);
  return end != s.c_str() + p;
}

inline bool extract_json_str(const std::string& s, const std::string& key, std::string& out) {
  const std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return false;
  p = s.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  p = s.find('"', p + 1);
  if (p == std::string::npos) return false;
  size_t q = s.find('"', p + 1);
  if (q == std::string::npos) return false;
  out = s.substr(p + 1, q - p - 1);
  return true;
}

inline bool parse_arch_str(const std::string& a, Arch& out) {
  if (a == "sm_80") { out = Arch::SM_80; return true; }
  if (a == "sm_86") { out = Arch::SM_86; return true; }
  if (a == "cpu_avx512vnni") { out = Arch::CPU_AVX512_VNNI; return true; }
  return false;
}

inline bool is_valid_plan_id(int64_t id) {
  return (id >= 0 && id <= 5) || id == 10;
}

}  // namespace detail

inline DispatchPlan builtin_default_plan(Arch arch) {
  DispatchPlan p{};
  p.schema_version = 1;
  p.abi_version = FITQ2_CORE_ABI_VERSION;
  p.arch = arch;
  p.family = "builtin_default";
  p.source_path = "builtin_default";
  if (arch == Arch::SM_80) {
    p.rules = {
        {1, PlanId::DEC8_SPLIT_K},
        {2, PlanId::DEC8_WK_CANON},
        {64, PlanId::DEC8_U2_S2},
        {256, PlanId::PREF_TOK16},
        {2147483647, PlanId::PREF_P32X128},
    };
  } else {
    p.rules = {{2147483647, PlanId::SM86_DIRECT_F32}};
  }
  return p;
}

// Parse and validate a per-card plan JSON string.
// Expected format:
//   {"schema_version":1,"abi_version":1,"arch":"sm_80","family":"moe_gated_3code",
//    "rules":[{"max_T":1,"plan":4},{"max_T":2,"plan":3},{"max_T":64,"plan":0},{"max_T":256,"plan":5},{"max_T":2147483647,"plan":1}]}
inline LoadResult parse_dispatch_plan_json(
    const std::string& json_text, Arch expected_arch, const std::string& src_label, DispatchPlan& out) {
  int64_t sv = 0, av = 0;
  std::string arch_s, fam;
  if (!detail::extract_json_int(json_text, "schema_version", sv) || sv != 1) {
    return LoadResult::fail(Status::ERR_MISSING_PLAN, "invalid or unsupported schema_version in " + src_label);
  }
  if (!detail::extract_json_int(json_text, "abi_version", av) ||
      static_cast<uint32_t>(av) != FITQ2_CORE_ABI_VERSION) {
    return LoadResult::fail(
        Status::ERR_ABI_MISMATCH,
        "plan abi_version=" + std::to_string(av) + " != FITQ2_CORE_ABI_VERSION=" +
            std::to_string(FITQ2_CORE_ABI_VERSION) + " in " + src_label);
  }
  Arch parsed_arch = Arch::SM_80;
  if (!detail::extract_json_str(json_text, "arch", arch_s) || !detail::parse_arch_str(arch_s, parsed_arch)) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_ARCH, "invalid arch='" + arch_s + "' in " + src_label);
  }
  if (parsed_arch != expected_arch) {
    return LoadResult::fail(Status::ERR_UNSUPPORTED_ARCH,
                            "plan arch='" + arch_s + "' does not match target arch in " + src_label);
  }
  detail::extract_json_str(json_text, "family", fam);

  size_t rp = json_text.find("\"rules\"");
  if (rp == std::string::npos) {
    return LoadResult::fail(Status::ERR_MISSING_PLAN, "missing \"rules\" array in " + src_label);
  }
  size_t lb = json_text.find('[', rp);
  size_t rb = (lb == std::string::npos) ? std::string::npos : json_text.find(']', lb);
  if (lb == std::string::npos || rb == std::string::npos) {
    return LoadResult::fail(Status::ERR_MISSING_PLAN, "malformed \"rules\" array in " + src_label);
  }

  std::vector<PlanRule> rules;
  size_t cur = lb + 1;
  int32_t prev_T = 0;
  while (cur < rb) {
    size_t ob = json_text.find('{', cur);
    if (ob == std::string::npos || ob >= rb) break;
    size_t cb = json_text.find('}', ob);
    if (cb == std::string::npos || cb > rb) {
      return LoadResult::fail(Status::ERR_MISSING_PLAN, "unclosed rule object in " + src_label);
    }
    const std::string obj = json_text.substr(ob, cb - ob + 1);
    int64_t mt = 0, pid = -1;
    if (!detail::extract_json_int(obj, "max_T", mt) || !detail::extract_json_int(obj, "plan", pid)) {
      return LoadResult::fail(Status::ERR_MISSING_PLAN, "rule missing max_T/plan in " + src_label);
    }
    if (mt <= prev_T || mt > 2147483647ll) {
      return LoadResult::fail(Status::ERR_MISSING_PLAN,
                              "non-monotonic max_T=" + std::to_string(mt) + " (prev=" + std::to_string(prev_T) +
                                  ") in " + src_label);
    }
    if (!detail::is_valid_plan_id(pid)) {
      return LoadResult::fail(Status::ERR_MISSING_PLAN, "invalid plan id=" + std::to_string(pid) + " in " + src_label);
    }
    rules.push_back({static_cast<int32_t>(mt), static_cast<PlanId>(pid)});
    prev_T = static_cast<int32_t>(mt);
    cur = cb + 1;
  }
  if (rules.empty()) {
    return LoadResult::fail(Status::ERR_MISSING_PLAN, "empty \"rules\" array in " + src_label);
  }

  out.schema_version = static_cast<int32_t>(sv);
  out.abi_version = static_cast<uint32_t>(av);
  out.arch = parsed_arch;
  out.family = fam;
  out.source_path = src_label;
  out.rules = std::move(rules);
  return LoadResult::success();
}

// Load plan from file path (or FITQ2_PLAN env var if path is empty).
// strict=true (default): refuses at load if file is missing.
// allow_builtin_default=true (offline bench opt-in): returns builtin_default_plan(expected_arch).
inline LoadResult load_dispatch_plan(
    const std::string& path_arg, Arch expected_arch, DispatchPlan& out,
    bool strict = true, bool allow_builtin_default = false) {
  std::string path = path_arg;
  if (path.empty()) {
    const char* envp = std::getenv("FITQ2_PLAN");
    if (envp && envp[0] != '\0') path = envp;
  }
  if (path.empty()) {
    if (!strict && allow_builtin_default) {
      out = builtin_default_plan(expected_arch);
      return LoadResult::success();
    }
    return LoadResult::fail(
        Status::ERR_MISSING_PLAN,
        "no per-card plan file supplied (pass plan_path or set FITQ2_PLAN; strict=true refuses silent default)");
  }
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    if (!strict && allow_builtin_default) {
      out = builtin_default_plan(expected_arch);
      return LoadResult::success();
    }
    return LoadResult::fail(
        Status::ERR_MISSING_PLAN,
        "cannot open plan file '" + path + "' (set FITQ2_PLAN or pass an explicit plan path)");
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return parse_dispatch_plan_json(ss.str(), expected_arch, path, out);
}

}  // namespace fitq2_core
