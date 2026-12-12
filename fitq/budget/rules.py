# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Canonical FITQ role rules, width ladder, pin policies, and protection defaults.

Single source of truth imported by ``fitq.budget.automap``, ``fitq.budget.auto_sensitivity``,
``fitq.convert.protect``, and ``fitq.quantize`` so allowed widths, pinned roles, ``lm_head`` policy,
table storage, ``protect`` universal defaults, and ``L0``/``L_last`` soft floors never drift.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

# FITQ 1.0 Option-2 width ladder:
#   (widthmap_spelling, bits_per_weight, canonical_code_name, rel_mse_proxy)
# Relative MSE values match measured Option-2 trellis/plain8 curves (codes_fitq10.json).
OPTION2_LADDER: tuple[tuple[str, float, str, float], ...] = (
    ("2", 2.0, "t2", 0.0680),
    ("2.5", 2.5, "t2p5", 0.0352),
    ("3", 3.0, "t3", 0.0191),
    ("3.5", 3.5, "t3p5", 0.00914),
    ("4", 4.0, "t4", 0.00452),
    ("t5", 5.0, "t5", 0.00115),
    ("t6", 6.0, "t6", 0.000303),
    ("8", 8.0, "plain8", 0.000075),
)

WIDTH_BITS: dict[str, float] = {w: b for w, b, _, _ in OPTION2_LADDER}
WIDTH_CODE: dict[str, str] = {w: c for w, _, c, _ in OPTION2_LADDER}
WIDTH_MSE: dict[str, float] = {w: m for w, _, _, m in OPTION2_LADDER}
WIDTH_ORDER: tuple[str, ...] = tuple(w for w, _, _, _ in OPTION2_LADDER)

# Alias map from sensitivity table / calc.py width keys -> automap widthmap spelling.
SENS_WIDTH_ALIAS: dict[str, str] = {
    "2": "2", "t2": "2", "2.0": "2",
    "2.5": "2.5", "t2p5": "2.5",
    "3": "3", "t3": "3", "3.0": "3",
    "3.5": "3.5", "t3p5": "3.5",
    "4": "4", "t4": "4", "4.0": "4",
    "5": "t5", "t5": "t5", "5.0": "t5",
    "6": "t6", "6p": "t6", "t6": "t6", "pdf6": "t6", "6.0": "t6",
    "8": "8", "plain8": "8", "8.0": "8",
}

# Canonical mappings between solver width spellings and converter `--head` / `--table` values.
HEAD_WIDTH_TO_DRIVER: dict[str, str] = {
    "8": "plain8",
    "plain8": "plain8",
    "6p": "t6",
    "t6": "t6",
    "6": "plain6",
    "plain6": "plain6",
    "5": "t5",
    "t5": "t5",
    "4": "packed4",
    "packed4": "packed4",
}
DRIVER_TO_HEAD_WIDTH: dict[str, str] = {
    "plain8": "8",
    "t6": "6p",
    "plain6": "6",
    "t5": "5",
    "packed4": "4",
}

# Default end/storage policies:
#   - embed_tokens = int8row (compressed in VRAM on CUDA & Metal)
#   - PLE n-gram table = int8row (half BF16 size, host-side)
#   - lm_head = plain8 when unmeasured (--alloc fast);
#               allocatable across {t6, plain8} when sensitivity-measured (--alloc sensitivity)
EMBEDDING_DEFAULT: str = "int8row"
TABLE_DEFAULT: str = "int8row"
HEAD_FAST_DEFAULT: str = "plain8"
HEAD_SENSITIVITY_ALLOWED: tuple[str, ...] = ("t6", "8")
HEAD_SENSITIVITY_ALLOWED_CALC: str = "6p,8"

# Pinned roles (never quantized below their contract):
#   - exact: routers, norms, DeltaNet linear_gate (in_proj_a/b), conv1d/A_log/dt_bias, mixer_inject, mixer_final
#   - plain8: mixer, ple_proj (engine-fused readout kernel contract on Flash-Next; models without mixers are unaffected),
#             and standalone sparse-attention indexer (blind to <=1K sensitivity because top-k >= 2048 selects all tokens)
EXACT_PINNED_ROLES: frozenset[str] = frozenset({
    "router",
    "norms",
    "linear_gate",
    "mixer_inject",
    "mixer_final",
    "exact_misc",
    "table_const",
})
PLAIN8_PINNED_ROLES: frozenset[str] = frozenset({"mixer", "ple_proj", "indexer"})
CONSTRAINABLE_ROLES: tuple[str, ...] = ("experts", "mlp", "attn", "linear_attn", "shared", "lm_head")


def parse_role_widths(
    specs: list[str] | tuple[str, ...] | dict[str, tuple[str, ...] | list[str]] | None,
) -> dict[str, tuple[str, ...]]:
    """Parse and validate per-role allowed-width constraints (``ROLE=W1,W2,...`` or mapping).

    Returns canonical ``{role: tuple_in_WIDTH_ORDER}``. Refuses unknown roles, pinned roles,
    empty width sets, and unknown width spellings loudly via ``ValueError``.
    """
    if not specs:
        return {}
    raw_items: list[tuple[str, list[str]]] = []
    if isinstance(specs, dict):
        for k, v in specs.items():
            role = str(k).strip().lower()
            toks = [str(t).strip() for t in v if str(t).strip()] if isinstance(v, (list, tuple, set)) else [
                t.strip() for t in str(v).split(",") if t.strip()
            ]
            raw_items.append((role, toks))
    else:
        for spec in specs:
            s = str(spec).strip()
            if "=" not in s:
                raise ValueError(
                    f"--role-widths {spec!r}: expected ROLE=W1,W2,... (e.g. experts=4,t6 or attn=8)"
                )
            role_s, widths_s = s.split("=", 1)
            role = role_s.strip().lower()
            toks = [t.strip() for t in widths_s.split(",") if t.strip()]
            raw_items.append((role, toks))

    out: dict[str, tuple[str, ...]] = {}
    for role, toks in raw_items:
        if role in PLAIN8_PINNED_ROLES or role in EXACT_PINNED_ROLES:
            raise ValueError(f"--role-widths: role {role!r} is pinned by contract and cannot be overridden")
        if role not in CONSTRAINABLE_ROLES:
            raise ValueError(
                f"--role-widths: unknown role {role!r}; expected one of {', '.join(CONSTRAINABLE_ROLES)}"
            )
        if not toks:
            raise ValueError(f"--role-widths: role {role!r} must specify at least one width")
        parsed_set: set[str] = set()
        for tok in toks:
            canon = SENS_WIDTH_ALIAS.get(tok.lower())
            if canon is None:
                raise ValueError(
                    f"--role-widths: unknown width {tok!r} for role {role!r}; "
                    f"expected values from {', '.join(WIDTH_ORDER)}"
                )
            if role == "lm_head" and canon not in HEAD_SENSITIVITY_ALLOWED:
                raise ValueError(
                    f"--role-widths: lm_head only supports widths in {HEAD_SENSITIVITY_ALLOWED}, got {tok!r}"
                )
            parsed_set.add(canon)
        out[role] = tuple(w for w in WIDTH_ORDER if w in parsed_set)
    return out

# Universal --protect defaults (used whenever a model settings file has protect=None so tiny-exact
# ALWAYS protects tiny every-token bottlenecks on ALL architectures, including generic HF fallback).
PROTECT_DEFAULTS: dict[str, float | int] = {
    "share_min": 0.99,
    "floor_bits": 4,
    "tensor_frac": 1e-4,
    "role_frac": 1e-3,
    "bulk_factor": 10.0,
}

# Soft floors for fast/unmeasured allocation and role-level minimums:
#   - Dense attention unlocked down to 3.5-bit (A1 fix: never force t6 on dense attention)
#   - MoE attention & shared unlocked down to 4-bit (capped at t6 under --prefer-speed)
#   - L0 / L_last protected at >= 3.5-bit in --alloc fast when budget allows (relaxing only if infeasible)
DENSE_ATTN_FLOOR_LADDER: tuple[str, ...] = ("3.5", "3", "2.5", "2")
MOE_ATTN_SHARED_FLOOR_LADDER: tuple[str, ...] = ("4", "3.5", "3", "2.5", "2")
END_LAYER_SOFT_FLOOR_LADDER: tuple[str, ...] = ("3.5", "3", "2.5", "2")
END_LAYER_SOFT_FLOOR_WIDTH: str = "3.5"
END_LAYER_SOFT_FLOOR_BITS: float = 3.5

# Canonical role allowed-width strings for `fitq.budget.cli` (replaces stale hardcoded head="8", experts="3,4").
DEFAULT_ALLOWED_CLI: dict[str, str] = {
    "attn": "3.5,4,5,6p,8",
    "indexer": "8",
    "linear_attn": "3.5,4,5,6p,8",
    "mlp": "2,2.5,3,3.5,4,5,6p,8",
    "shared": "4,5,6p,8",
    "experts": "2,2.5,3,3.5,4,5,6p,8",
    "mixer": "8",
    "ple_proj": "8",
    "table": "8",
    "head": HEAD_SENSITIVITY_ALLOWED_CALC,
}


def allowed_widths_for_unit(
    role: str,
    layer: int,
    n_layers: int,
    *,
    is_moe: bool,
    prefer_speed: bool,
    alloc: str,
    cap_level: int = 0,
    floor_relax: int = 0,
    end_floor_relax: int = 0,
    role_widths: dict[str, tuple[str, ...]] | None = None,
) -> tuple[str, ...]:
    """Return allowed Option-2 widthmap spellings for one allocation unit.

    Policies enforced:
      - ``mixer`` / ``ple_proj``: pinned to ``("8",)`` (plain8 engine-fused readout contract).
      - Explicit ``role_widths`` constraints (when supplied for ``role``): strictly enforced.
      - ``lm_head``: ``("t6", "8")`` in sensitivity mode; ``("8",)`` in fast mode.
      - Dense ``attn`` / ``linear_attn``: unlocked ``3.5..8`` (relaxes only when ``floor_relax > 0``).
      - MoE ``attn`` / ``linear_attn`` / ``shared``: unlocked ``4..8``, or ``4..t6`` under ``prefer_speed``
        (upper cap relaxes to ``8`` when ``cap_level > 0``; floor relaxes only when ``floor_relax > 0``).
      - ``L0`` / ``L_last`` soft collapse guard (``alloc == "fast"``, ``n_layers >= 2``):
        ``>= 3.5``-bit when budget allows, relaxing step-by-step via ``end_floor_relax`` only if infeasible.
    """
    if role in PLAIN8_PINNED_ROLES:
        return ("8",)
    if role_widths and role in role_widths:
        return tuple(role_widths[role])
    if role == "lm_head":
        return HEAD_SENSITIVITY_ALLOWED if alloc == "sensitivity" else ("8",)

    # Upper cap (MoE --prefer-speed caps always-read non-expert layers at t6 unless budget forces relaxation)
    if is_moe and prefer_speed and role in ("attn", "linear_attn", "shared"):
        max_w = "t6" if cap_level == 0 else "8"
    else:
        max_w = "8"
    hi_idx = WIDTH_ORDER.index(max_w)

    # Role-specific floor
    if is_moe and role in ("attn", "linear_attn", "shared"):
        role_floor = MOE_ATTN_SHARED_FLOOR_LADDER[min(max(0, floor_relax), len(MOE_ATTN_SHARED_FLOOR_LADDER) - 1)]
    elif (not is_moe) and role in ("attn", "linear_attn"):
        role_floor = DENSE_ATTN_FLOOR_LADDER[min(max(0, floor_relax), len(DENSE_ATTN_FLOOR_LADDER) - 1)]
    else:
        role_floor = "2"

    # End-layer (L0 / L_last) soft collapse guard in --alloc fast
    if alloc == "fast" and n_layers >= 2 and layer in (0, n_layers - 1):
        end_floor = END_LAYER_SOFT_FLOOR_LADDER[min(max(0, end_floor_relax), len(END_LAYER_SOFT_FLOOR_LADDER) - 1)]
    else:
        end_floor = "2"

    lo_idx = min(hi_idx, max(WIDTH_ORDER.index(role_floor), WIDTH_ORDER.index(end_floor)))
    return WIDTH_ORDER[lo_idx : hi_idx + 1]


@functools.lru_cache(maxsize=4)
def _load_codes_preset(name: str = "codes_fitq10.json") -> dict:
    p = Path(__file__).resolve().parent / "presets" / name
    return json.loads(p.read_text(encoding="utf-8"))


def preset_role_ratio(code_key: str, role: str, *, preset: str = "codes_fitq10.json") -> float:
    """Return ``vs_plain6_role[role]`` for ``code_key`` from ``fitq/budget/presets/codes_fitq10.json``."""
    data = _load_codes_preset(preset)
    val = data["codes"][str(code_key)]["vs_plain6_role"][str(role)]
    return float(val)
