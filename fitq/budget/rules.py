# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Canonical FITQ 2.0 role rules, width ladder, pin policies, and protection defaults.

Single source of truth imported by ``fitq.budget.automap``, ``fitq.convert.protect``,
and ``fitq.quantize`` so allowed widths, pinned roles, ``lm_head`` policy, table storage,
``protect`` universal defaults, and ``L0``/``L_last`` soft floors never drift.
"""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path


@functools.lru_cache(maxsize=4)
def _load_codes_preset(name: str = "codes_fitq20.json") -> dict:
    p = Path(__file__).resolve().parent / "presets" / name
    return json.loads(p.read_text(encoding="utf-8"))


def _build_fitq20_ladder() -> tuple[tuple[str, float, str, float], ...]:
    """Load the FITQ 2.0 width ladder ``(width_key, bits, code_name, rel_mse)`` from ``codes_fitq20.json``."""
    doc = _load_codes_preset("codes_fitq20.json")
    codes = doc.get("codes")
    if not isinstance(codes, dict) or not codes:
        raise ValueError("presets/codes_fitq20.json: missing non-empty 'codes' table")
    rows: list[tuple[str, float, str, float]] = []
    for rk, entry in sorted(codes.items(), key=lambda kv: float(kv[0])):
        bits = float(entry.get("bits", float(rk)))
        code = str(entry["code"])
        w_key = "8" if code == "plain8" else code
        mse = float(entry["mse_1x_measured"]["gauss"])
        if not math.isfinite(mse) or mse <= 0.0:
            raise ValueError(f"presets/codes_fitq20.json: invalid gauss MSE for {code!r}: {mse!r}")
        rows.append((w_key, bits, code, mse))
    return tuple(rows)


# FITQ 2.0 width ladder: (widthmap_spelling, bits_per_weight, canonical_code_name, rel_mse_proxy)
FITQ20_LADDER: tuple[tuple[str, float, str, float], ...] = _build_fitq20_ladder()

WIDTH_BITS: dict[str, float] = {w: b for w, b, _, _ in FITQ20_LADDER}
WIDTH_CODE: dict[str, str] = {w: c for w, _, c, _ in FITQ20_LADDER}
WIDTH_MSE: dict[str, float] = {w: m for w, _, _, m in FITQ20_LADDER}
WIDTH_ORDER: tuple[str, ...] = tuple(w for w, _, _, _ in FITQ20_LADDER)

# Alias map from numeric or code width keys -> canonical FITQ 2.0 widthmap spelling.
SENS_WIDTH_ALIAS: dict[str, str] = {
    "0.5": "fq0p5", "fq0p5": "fq0p5",
    "0.75": "fq0p75", "fq0p75": "fq0p75",
    "1": "fq1", "1.0": "fq1", "fq1": "fq1",
    "1.25": "fq1p25", "fq1p25": "fq1p25",
    "1.5": "fq1p5", "fq1p5": "fq1p5",
    "1.75": "fq1p75", "fq1p75": "fq1p75",
    "2": "fq2", "2.0": "fq2", "fq2": "fq2",
    "2.5": "fq2p5", "fq2p5": "fq2p5",
    "3": "fq3", "3.0": "fq3", "fq3": "fq3",
    "3.5": "fq3p5", "fq3p5": "fq3p5",
    "4": "fq4", "4.0": "fq4", "fq4": "fq4",
    "4.5": "fq4p5", "fq4p5": "fq4p5",
    "5": "fq5", "5.0": "fq5", "fq5": "fq5",
    "5.5": "fq5p5", "fq5p5": "fq5p5",
    "6": "fq6", "6.0": "fq6", "fq6": "fq6",
    "8": "8", "8.0": "8", "plain8": "8",
}

# Canonical mappings between solver width spellings and converter `--head` values.
HEAD_WIDTH_TO_DRIVER: dict[str, str] = {
    "8": "plain8",
    "plain8": "plain8",
    "fq6": "fq6",
    "6": "fq6",
    "fq5p5": "fq5p5",
    "5.5": "fq5p5",
    "fq5": "fq5",
    "5": "fq5",
    "fq4p5": "fq4p5",
    "4.5": "fq4p5",
    "fq4": "fq4",
    "4": "fq4",
}
DRIVER_TO_HEAD_WIDTH: dict[str, str] = {
    "plain8": "8",
    "fq6": "fq6",
    "fq5p5": "fq5p5",
    "fq5": "fq5",
    "fq4p5": "fq4p5",
    "fq4": "fq4",
}

# Default end/storage policies:
#   - embed_tokens = int8row (compressed in VRAM on CUDA & Metal; CLI alias: int8)
#   - host-side lookup table (PLE/Engram) = required via --table when present; internal fallback reference: int8row
#   - vision tower = fq6 (H=I rotated 6-bit trellis on 16-aligned 2D weights, exact on 1D/conv/unaligned)
#   - built-in drafter (MTP/NextN/EAGLE) = fq6 (calibrated 6-bit trellis)
#   - lm_head = fq6 when unmeasured (--alloc fast, 16-aligned; int8row otherwise);
#               allocatable across {fq4..fq6, plain8} when sensitivity-measured
EMBEDDING_DEFAULT: str = "int8row"
TABLE_DEFAULT: str = "int8row"
VISION_DEFAULT: str = "fq6"
DRAFTER_DEFAULT: str = "fq6"
HEAD_FAST_DEFAULT: str = "fq6"
HEAD_SENSITIVITY_ALLOWED: tuple[str, ...] = ("fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8")

# Pinned roles (never quantized below their contract):
#   - exact: routers, norms, DeltaNet linear_gate (in_proj_a/b), conv1d/A_log/dt_bias, mixer_inject, mixer_final
#   - plain8: mixer, ple_proj (engine-fused readout kernel contract),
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

    Supports comma-separated role pairs (e.g. ``core=6,experts=4`` or ``experts=fq3,fq4``) and ``core``
    shorthand (expanding to ``attn, linear_attn, shared, mlp`` with explicit roles overriding ``core``).
    Returns canonical ``{role: tuple_in_WIDTH_ORDER}``. Refuses unknown roles, pinned roles,
    empty width sets, and unknown width spellings loudly via ``ValueError``.
    """
    if not specs:
        return {}
    from fitq.budget.preset_helpers import parse_role_widths_with_core

    return parse_role_widths_with_core(
        specs,
        width_alias=SENS_WIDTH_ALIAS,
        width_order=WIDTH_ORDER,
        head_allowed=HEAD_SENSITIVITY_ALLOWED,
        fmt_label="2.0",
    )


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
#   - Dense attention unlocked down to fq3p5 (relaxes only if infeasible)
#   - MoE attention & shared unlocked down to fq4 (relaxes only if infeasible)
#   - L0 / L_last protected at >= fq3p5 in --alloc fast when budget allows (relaxing only if infeasible)
DENSE_ATTN_FLOOR_LADDER: tuple[str, ...] = ("fq3p5", "fq3", "fq2p5", "fq2", "fq1p5", "fq1", "fq0p5")
MOE_ATTN_SHARED_FLOOR_LADDER: tuple[str, ...] = ("fq4", "fq3p5", "fq3", "fq2p5", "fq2", "fq1p5", "fq1", "fq0p5")
END_LAYER_SOFT_FLOOR_LADDER: tuple[str, ...] = ("fq3p5", "fq3", "fq2p5", "fq2", "fq1p5", "fq1", "fq0p5")
END_LAYER_SOFT_FLOOR_WIDTH: str = "fq3p5"
END_LAYER_SOFT_FLOOR_BITS: float = 3.5


def allowed_widths_for_unit(
    role: str,
    layer: int,
    n_layers: int,
    *,
    is_moe: bool,
    alloc: str,
    cap_level: int = 0,
    floor_relax: int = 0,
    end_floor_relax: int = 0,
    role_widths: dict[str, tuple[str, ...]] | None = None,
) -> tuple[str, ...]:
    """Return allowed FITQ 2.0 widthmap spellings (``fq0p5..fq6``, ``8``) for one allocation unit.

    Policies enforced:
      - ``mixer`` / ``ple_proj`` / ``indexer``: pinned to ``("8",)`` (plain8 contract).
      - Explicit ``role_widths`` constraints (when supplied for ``role``): strictly enforced.
      - ``lm_head``: ``HEAD_SENSITIVITY_ALLOWED`` in sensitivity mode; ``("fq6",)`` in fast mode.
      - Dense ``attn`` / ``linear_attn``: unlocked ``fq3p5..8`` (relaxes only when ``floor_relax > 0``).
      - MoE ``attn`` / ``linear_attn`` / ``shared``: unlocked ``fq4..fq6`` in fast mode (relaxing ceiling
        to ``8`` only if ``cap_level > 0``, and relaxing floor only when ``floor_relax > 0``); ``fq4..8`` in sensitivity mode.
      - ``L0`` / ``L_last`` soft collapse guard (``alloc == "fast"``, ``n_layers >= 2``):
        ``>= fq3p5`` when budget allows, relaxing step-by-step via ``end_floor_relax`` only if infeasible.
    """
    if role in PLAIN8_PINNED_ROLES:
        return ("8",)
    if role_widths and role in role_widths:
        return tuple(role_widths[role])
    if role == "lm_head":
        return HEAD_SENSITIVITY_ALLOWED if alloc == "sensitivity" else ("fq6",)

    if alloc == "fast" and is_moe and cap_level == 0 and role in ("attn", "linear_attn", "shared"):
        hi_idx = WIDTH_ORDER.index("fq6")
    else:
        hi_idx = WIDTH_ORDER.index("8")

    # Role-specific floor
    if is_moe and role in ("attn", "linear_attn", "shared"):
        role_floor = MOE_ATTN_SHARED_FLOOR_LADDER[min(max(0, floor_relax), len(MOE_ATTN_SHARED_FLOOR_LADDER) - 1)]
    elif (not is_moe) and role in ("attn", "linear_attn"):
        role_floor = DENSE_ATTN_FLOOR_LADDER[min(max(0, floor_relax), len(DENSE_ATTN_FLOOR_LADDER) - 1)]
    else:
        role_floor = "fq0p5"

    # End-layer (L0 / L_last) soft collapse guard in --alloc fast
    if alloc == "fast" and n_layers >= 2 and layer in (0, n_layers - 1):
        end_floor = END_LAYER_SOFT_FLOOR_LADDER[min(max(0, end_floor_relax), len(END_LAYER_SOFT_FLOOR_LADDER) - 1)]
    else:
        end_floor = "fq0p5"

    lo_idx = min(hi_idx, max(WIDTH_ORDER.index(role_floor), WIDTH_ORDER.index(end_floor)))
    return WIDTH_ORDER[lo_idx : hi_idx + 1]


def preset_role_ratio(code_key: str, role: str, *, preset: str = "codes_fitq20.json") -> float:
    """Return ``vs_plain6_role[role]`` for ``code_key`` from ``fitq/budget/presets/codes_fitq20.json``."""
    data = _load_codes_preset(preset)
    val = data["codes"][str(code_key)]["vs_plain6_role"][str(role)]
    return float(val)
