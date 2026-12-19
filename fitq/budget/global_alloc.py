# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Global cross-layer per-expert mixed-width allocator for FITQ 1.0 and FITQ 2.0-dev MoE models.

Replaces per-layer siloed per-expert allocation with a single joint global optimization over ALL dense
units AND ALL individual routed experts ``(layer, role, expert_idx)`` across every MoE layer simultaneously:

  - Supports BOTH FITQ 1.0 (``2..t6``, FP16 ``2 B/row``) and FITQ 2.0-dev (``fq0p5..plain8`` 15-code ladder,
    ``codes_fitq20.json`` MSEs, FP32 ``4 B/row`` scales).
  - Applies multi-domain median winsorization (``2.5x``), routed-expert ``chaos_floor`` debiasing,
    and routed-expert depth rebalancing (``detrend_poly3(log(deb_avg)) + exp(beta * (d - 0.5))``,
    unit geometric-mean normalized, leaving dense units 100% untouched).
  - Vectorized exact Lagrangian subset selection (``<= max_codes`` per unit, fast even across all
    ``C(15, 4) = 1,365`` 2.0-dev subsets) + global bisection + greedy fill + boundary swap polish.
  - Strictly conserves byte budget (``used_bytes <= target_solve_bytes``), unlocks the full
    ``fq0p5..plain8`` ladder on ``2.0-dev`` (preserving ``allow_lowbit`` ``>= 3.0`` / ``<= 6.0`` on ``1.0``),
    honors ``--role-widths`` constraints, and breaks ties deterministically.
"""
from __future__ import annotations

import heapq
from itertools import combinations
import math
import re
from typing import Any, Callable

import numpy as np

from fitq.budget.probe_math import _combine_domain_curves
from fitq.budget.rules import (
    EXACT_PINNED_ROLES,
    PLAIN8_PINNED_ROLES,
    PROTECT_DEFAULTS,
    SENS_WIDTH_ALIAS,
    WIDTH_BITS,
    WIDTH_MSE,
)

CHAOS_FLOOR_DEBIAS_ETA: float = 0.65
CHAOS_FLOOR_DEBIAS_MIN_SCALE: float = 0.35
DOMAIN_OUTLIER_CAP_MULT: float = 2.5
DEPTH_REBALANCE_BETA_DEFAULT: float = 1.2
DEPTH_REBALANCE_MIN_LAYERS: int = 8
DEFAULT_MAX_EXPERT_CODES_PER_LAYER_20: int = 3
VALID_MAX_EXPERT_CODES_PER_LAYER: tuple[int, ...] = (0, 1, 2, 3)

_LAYER_KEY_RX = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.|^L(\d+)\.")
_DENSE_DEBIAS_ROLES: frozenset[str] = frozenset({"mlp", "attn", "linear_attn", "shared"})
_PROTECTED_SKIP_ROLES: frozenset[str] = frozenset({"lm_head", "head"}) | PLAIN8_PINNED_ROLES | EXACT_PINNED_ROLES


def count_expert_codes_per_layer(
    width_map_or_groups: dict[str, Any],
    *,
    expert_units: list[Any] | None = None,
) -> dict[int, set[str]]:
    """Return ``{layer_idx: set_of_distinct_routed_expert_codes}`` from a width map, groups dict, or expert_widths dict."""
    if isinstance(width_map_or_groups, dict) and isinstance(width_map_or_groups.get("groups"), dict):
        src = width_map_or_groups["groups"]
    else:
        src = width_map_or_groups
    out: dict[int, set[str]] = {}
    if expert_units is not None:
        uid_to_layer = {str(u.uid): int(u.layer) for u in expert_units if getattr(u, "is_expert", False)}
        key_to_layer: dict[str, int] = {}
        for u in expert_units:
            if not getattr(u, "is_expert", False):
                continue
            for k in getattr(u, "keys", ()):
                key_to_layer[str(k)] = int(u.layer)
        for k, v in src.items():
            ks = str(k)
            lay = uid_to_layer.get(ks)
            if lay is None:
                lay = key_to_layer.get(ks)
            if lay is None and ".experts." in ks:
                m = _LAYER_KEY_RX.search(ks)
                if m:
                    lay = int(m.group(1) if m.group(1) is not None else m.group(2))
            if lay is None:
                continue
            dst = out.setdefault(lay, set())
            if isinstance(v, (list, tuple, set)):
                dst.update(str(x) for x in v)
            elif isinstance(v, str):
                dst.add(v)
        return out

    for k, v in src.items():
        ks = str(k)
        if ".experts." not in ks:
            continue
        m = _LAYER_KEY_RX.search(ks)
        if not m:
            continue
        lay = int(m.group(1) if m.group(1) is not None else m.group(2))
        dst = out.setdefault(lay, set())
        if isinstance(v, (list, tuple, set)):
            dst.update(str(x) for x in v)
        elif isinstance(v, str):
            dst.add(v)
    return out


def verify_expert_codes_per_layer(
    width_map_or_groups: dict[str, Any],
    max_expert_codes_per_layer: int,
    *,
    expert_units: list[Any] | None = None,
) -> dict[int, list[str]]:
    """Verify every MoE layer uses at most ``max_expert_codes_per_layer`` distinct routed-expert codes (0 = unconstrained)."""
    if isinstance(max_expert_codes_per_layer, bool) or int(max_expert_codes_per_layer) < 0:
        raise ValueError(f"max_expert_codes_per_layer must be an integer >= 0, got {max_expert_codes_per_layer!r}")
    cap = int(max_expert_codes_per_layer)
    by_layer = count_expert_codes_per_layer(width_map_or_groups, expert_units=expert_units)
    sorted_by_layer = {l: sorted(cs) for l, cs in sorted(by_layer.items())}
    if cap > 0:
        bad = [(l, cs) for l, cs in sorted_by_layer.items() if len(cs) > cap]
        if bad:
            detail = ", ".join(f"L{l}({len(cs)}: {cs})" for l, cs in bad[:6])
            raise ValueError(
                f"per-layer routed-expert code limit exceeded (max_expert_codes_per_layer={cap}): {detail}"
            )
    return sorted_by_layer


def expert_kind_of_unit(u: Any) -> str:
    """Return structured expert projection kind (``'down'`` or ``'gate_up'``), falling back only if missing."""
    ek = getattr(u, "expert_kind", None)
    if ek in ("down", "gate_up"):
        return str(ek)
    return "down" if str(getattr(u, "uid", "")).endswith(".down") else "gate_up"


def _width_tables_for_fmt(
    fmt: str = "1.0",
    *,
    width_bits: dict[str, float] | None = None,
    width_mse: dict[str, float] | None = None,
    sens_alias: dict[str, str] | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
    if fmt == "2.0-dev":
        from fitq.budget.automap import WIDTH_BITS_20, WIDTH_MSE_20, _SENS_WIDTH_ALIAS_20
        return (
            width_bits if width_bits is not None else WIDTH_BITS_20,
            width_mse if width_mse is not None else WIDTH_MSE_20,
            sens_alias if sens_alias is not None else _SENS_WIDTH_ALIAS_20,
        )
    return (
        width_bits if width_bits is not None else WIDTH_BITS,
        width_mse if width_mse is not None else WIDTH_MSE,
        sens_alias if sens_alias is not None else SENS_WIDTH_ALIAS,
    )


def _probe_spec_to_width_key(spec: Any, sens_alias: dict[str, str]) -> str | None:
    """Normalize a ``probe_points`` entry (e.g. ``'fq2p5_eq'``, ``'t4_eq'``, ``'3'``) to a canonical width key."""
    if spec is None:
        return None
    s = str(spec).strip().lower()
    if s.endswith("_eq"):
        s = s[:-3]
    return sens_alias.get(s)


def _extract_curve_kl_map(curve: Any, sens_alias: dict[str, str], width_bits: dict[str, float]) -> dict[str, float]:
    """Extract canonical ``{width_key: kl_float}`` from a raw or structured sensitivity curve dict."""
    if not isinstance(curve, dict):
        return {}
    out: dict[str, float] = {}
    for wk, val in curve.items():
        cw = sens_alias.get(str(wk).strip().lower())
        if cw is None or cw not in width_bits:
            continue
        raw_v = val.get("kl") if isinstance(val, dict) else val
        if raw_v is None and isinstance(val, dict):
            raw_v = val.get("kl_item_mean")
        try:
            fv = float(raw_v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            out[cw] = fv
    return out


def _resolve_probe_pair_keys(
    curve_map: dict[str, float],
    probe_points: dict[str, Any] | None,
    *,
    is_mlp_or_exp: bool,
    fmt: str,
    sens_alias: dict[str, str],
    width_bits: dict[str, float],
    role: str | None = None,
) -> tuple[str, str] | None:
    """Dynamically choose ``(lo_key, hi_key)`` from ``probe_points`` and available keys in ``curve_map``."""
    if len(curve_map) < 2:
        return None
    lo_cand: str | None = None
    hi_cand: str | None = None
    if isinstance(probe_points, dict) and probe_points:
        r = str(role or "").lower()
        if r == "experts":
            lo_spec = probe_points.get("low_experts") or probe_points.get("low_mlp")
            hi_spec = probe_points.get("high_experts") or probe_points.get("high_mlp") or probe_points.get("high")
        elif is_mlp_or_exp:
            lo_spec = probe_points.get("low_mlp")
            hi_spec = probe_points.get("high_mlp") or probe_points.get("high")
        else:
            lo_spec = probe_points.get("low_attn") or probe_points.get("low_mlp")
            hi_spec = probe_points.get("high_attn") or probe_points.get("high")
        lo_cand = _probe_spec_to_width_key(lo_spec, sens_alias)
        hi_cand = _probe_spec_to_width_key(hi_spec, sens_alias)
        if lo_cand in curve_map and hi_cand in curve_map and width_bits[lo_cand] < width_bits[hi_cand]:
            return lo_cand, hi_cand
    else:
        if fmt == "2.0-dev":
            def_lo = "fq2p5" if is_mlp_or_exp else "fq3"
            def_hi = "fq5"
        else:
            def_lo = "2.5" if is_mlp_or_exp else "3"
            def_hi = "t5"
        if def_lo in curve_map and def_hi in curve_map:
            return def_lo, def_hi

    avail = sorted(curve_map.keys(), key=lambda w: width_bits[w])
    lo_k = lo_cand if (lo_cand in curve_map) else avail[0]
    hi_k = hi_cand if (hi_cand in curve_map) else avail[-1]
    if width_bits[lo_k] < width_bits[hi_k]:
        return lo_k, hi_k
    if width_bits[avail[0]] < width_bits[avail[-1]]:
        return avail[0], avail[-1]
    return None


def _role_of_uid(uid: str, unit_roles: dict[str, str] | None) -> str | None:
    """Resolve structured unit role, using name-based fallback ONLY when role metadata is absent."""
    if unit_roles is not None and uid in unit_roles:
        return str(unit_roles[uid])
    if uid == "head":
        return "lm_head"
    if ".experts." in uid:
        return "experts"
    if ".mlp." in uid:
        return "mlp"
    return None


def build_unit_debias_meta(
    units: list[Any],
    direct_aliases: dict[str, str],
    group_aliases: dict[str, list[str]],
    *,
    head_unit: Any | None = None,
    st: Any | None = None,
) -> tuple[dict[str, str], frozenset[str]]:
    """Build structured ``(unit_roles, tiny_uids)`` maps across direct & group aliases for sensitivity debiasing."""
    all_units = list(units) + ([head_unit] if head_unit is not None else [])
    role_by_uid: dict[str, str] = {u.uid: str(u.role) for u in all_units}

    prot_cfg = getattr(st, "protect", None) if st is not None else None
    t_frac = float((prot_cfg or {}).get("tensor_frac", PROTECT_DEFAULTS["tensor_frac"]))
    r_frac = float((prot_cfg or {}).get("role_frac", PROTECT_DEFAULTS["role_frac"]))
    total_trunk_numel = sum(int(u.numel) for u in units)
    file_bytes_est = max(1.0, float(total_trunk_numel) * 0.5)
    role_ckpt_bytes: dict[str, float] = {}
    for u in units:
        role_ckpt_bytes[u.role] = role_ckpt_bytes.get(u.role, 0.0) + 2.0 * float(u.numel)

    tiny_base_uids: set[str] = set()
    for u in all_units:
        if u.role in _PROTECTED_SKIP_ROLES:
            tiny_base_uids.add(u.uid)
        elif u.role != "experts":
            u_ckpt_b = 2.0 * float(u.numel)
            if u_ckpt_b < t_frac * file_bytes_est or role_ckpt_bytes.get(u.role, 0.0) < r_frac * file_bytes_est:
                tiny_base_uids.add(u.uid)

    unit_roles: dict[str, str] = dict(role_by_uid)
    tiny_uids: set[str] = set(tiny_base_uids)
    for alias, uid in direct_aliases.items():
        if uid in role_by_uid:
            unit_roles[alias] = role_by_uid[uid]
        if uid in tiny_base_uids:
            tiny_uids.add(alias)
    for alias, uids in group_aliases.items():
        if not uids:
            continue
        if alias not in unit_roles and uids[0] in role_by_uid:
            unit_roles[alias] = role_by_uid[uids[0]]
        if all(uid in tiny_base_uids for uid in uids):
            tiny_uids.add(alias)
    return unit_roles, frozenset(tiny_uids)


def debias_sensitivity_doc(
    doc: dict[str, Any],
    *,
    chaos_eta: float = CHAOS_FLOOR_DEBIAS_ETA,
    min_scale: float = CHAOS_FLOOR_DEBIAS_MIN_SCALE,
    domain_cap_mult: float = DOMAIN_OUTLIER_CAP_MULT,
    unit_roles: dict[str, str] | None = None,
    tiny_uids: set[str] | frozenset[str] | None = None,
    debias_dense: bool = False,
    fmt: str | None = None,
) -> dict[str, Any]:
    """Return outlier-winsorized, chaos-floor-debiased per-unit sensitivity table for allocation (1.0 & 2.0-dev)."""
    raw_map = doc.get("units") or doc.get("damage") or doc.get("rows") or doc
    if not isinstance(raw_map, dict):
        return {}
    if str(doc.get("method") or "").startswith("fisher_1bwd") or (doc.get("schema") or doc.get("format")) == "fitq-sensitivity/2":
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in raw_map.items()}
    eff_fmt = fmt or ("2.0-dev" if doc.get("fitq_format") == "2.0-dev" else "1.0")
    width_bits, _, sens_alias = _width_tables_for_fmt(eff_fmt)

    dom_units = doc.get("domain_units")
    use_dom_recomb = isinstance(dom_units, dict) and len(dom_units) >= 3 and domain_cap_mult > 0.0
    if use_dom_recomb:
        all_uids = [str(k) for k in raw_map.keys()]
        recomb = _combine_domain_curves(dom_units, all_uids, max_weight=0.3, outlier_cap_mult=domain_cap_mult)
        units_out: dict[str, Any] = {
            k: (dict(recomb[k]) if k in recomb else (dict(v) if isinstance(v, dict) else v))
            for k, v in raw_map.items()
        }
    else:
        units_out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in raw_map.items()}

    cf_map = doc.get("chaos_floor_by_unit")
    if not (isinstance(cf_map, dict) and cf_map and chaos_eta > 0.0):
        return units_out

    probe_points = doc.get("probe_points") if isinstance(doc.get("probe_points"), dict) else None
    dom_list = sorted(dom_units.keys()) if isinstance(dom_units, dict) else []
    for uid, wdict in units_out.items():
        if uid == "head" or not isinstance(wdict, dict):
            continue
        if tiny_uids is not None and uid in tiny_uids:
            continue
        role = _role_of_uid(uid, unit_roles)
        if role in _PROTECTED_SKIP_ROLES:
            continue
        if debias_dense:
            if unit_roles is not None:
                if role != "experts" and role not in _DENSE_DEBIAS_ROLES:
                    continue
        else:
            if role != "experts":
                continue

        raw_cf = cf_map.get(uid)
        if raw_cf is None:
            continue
        try:
            cf = float(raw_cf)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(cf) or cf <= 1e-12:
            continue

        is_mlp_or_exp = role in ("experts", "mlp", "shared")
        sig_vals: list[float] = []
        if dom_list:
            for d in dom_list:
                dc_map = _extract_curve_kl_map((dom_units.get(d) or {}).get(uid), sens_alias, width_bits)
                pair = _resolve_probe_pair_keys(
                    dc_map, probe_points, is_mlp_or_exp=is_mlp_or_exp,
                    fmt=eff_fmt, sens_alias=sens_alias, width_bits=width_bits, role=role,
                )
                if pair is not None:
                    dv = max(0.0, dc_map[pair[0]] - dc_map[pair[1]])
                    if math.isfinite(dv):
                        sig_vals.append(dv)
        if not sig_vals:
            raw_curve = _extract_curve_kl_map(raw_map.get(uid), sens_alias, width_bits)
            pair = _resolve_probe_pair_keys(
                raw_curve, probe_points, is_mlp_or_exp=is_mlp_or_exp,
                fmt=eff_fmt, sens_alias=sens_alias, width_bits=width_bits, role=role,
            )
            if pair is not None:
                dv = max(0.0, raw_curve[pair[0]] - raw_curve[pair[1]])
                if math.isfinite(dv):
                    sig_vals.append(dv)
        if not sig_vals:
            continue
        raw_sig = sum(sig_vals) / float(len(sig_vals))
        denom = cf + raw_sig
        if denom <= 1e-15:
            continue
        f_chaos = max(0.0, min(1.0, cf / denom))
        scale = max(float(min_scale), 1.0 - float(chaos_eta) * f_chaos)
        if scale < 1.0 - 1e-9:
            scaled: dict[str, Any] = {}
            for wk, wv in wdict.items():
                if isinstance(wv, (int, float)) and math.isfinite(float(wv)):
                    scaled[wk] = float(wv) * scale
                elif isinstance(wv, dict) and "kl" in wv and isinstance(wv["kl"], (int, float)):
                    d_copy = dict(wv)
                    d_copy["kl"] = float(wv["kl"]) * scale
                    scaled[wk] = d_copy
                else:
                    scaled[wk] = wv
            units_out[uid] = scaled
    return units_out


def apply_depth_rebalance(
    sens_curves: dict[str, dict[str, float]],
    units: list[Any],
    *,
    fmt: str = "1.0",
    beta: float = DEPTH_REBALANCE_BETA_DEFAULT,
    min_layers: int = DEPTH_REBALANCE_MIN_LAYERS,
    detrend: bool | None = None,
    warnings_out: list[str] | None = None,
) -> dict[int, float]:
    """Apply depth rebalancing in-place to routed MoE expert units ONLY (dense units untouched).

    Supports clean factorial control via ``detrend`` (defaults to ``True`` when ``beta != 0`` and
    ``False`` when ``beta == 0``):
      - ``detrend=True, beta=0.0``: remove cubic depth trend only;
      - ``detrend=False, beta!=0.0``: apply linear tilt ``beta * (d_l - 0.5)`` only;
      - ``detrend=True, beta!=0.0``: detrend + tilt.
    Linearly renormalizes multipliers so aggregate routed-expert sensitivity mass is preserved
    exactly against dense/head units. Non-finite sensitivities raise ``ValueError``.
    """
    import warnings as _warnings

    def _emit_warn(msg: str) -> None:
        if warnings_out is not None:
            warnings_out.append(msg)
        _warnings.warn(msg, RuntimeWarning, stacklevel=2)

    b_val = float(beta)
    if not math.isfinite(b_val):
        raise ValueError(f"depth rebalance: non-finite beta {beta!r}")
    do_detrend = (abs(b_val) > 1e-12) if detrend is None else bool(detrend)
    if (not do_detrend) and abs(b_val) <= 1e-12:
        return {}
    by_layer: dict[int, list[Any]] = {}
    for u in units:
        if getattr(u, "is_expert", False) and u.uid in sens_curves:
            by_layer.setdefault(int(u.layer), []).append(u)
    layers = sorted(by_layer.keys())
    min_req = max(4, int(min_layers))
    if len(layers) < min_req:
        return {}

    ref_w = "fq3" if fmt == "2.0-dev" else "3"
    deb_avg = np.empty(len(layers), dtype=np.float64)
    zero_layers: list[int] = []
    for idx, l in enumerate(layers):
        vals: list[float] = []
        for u in by_layer[l]:
            curve = sens_curves[u.uid]
            for raw_wv in curve.values():
                if isinstance(raw_wv, (int, float)) and not math.isfinite(float(raw_wv)):
                    raise ValueError(f"depth rebalance: non-finite sensitivity value on {u.uid} (layer {l})")
            v = curve.get(ref_w)
            if v is None or float(v) <= 0.0:
                pos = [float(x) for x in curve.values() if isinstance(x, (int, float)) and float(x) > 0.0]
                v = (sum(pos) / float(len(pos))) if pos else 0.0
            vals.append(max(0.0, float(v)))
        mean_l = sum(vals) / float(max(1, len(vals)))
        if not math.isfinite(mean_l):
            raise ValueError(f"depth rebalance: non-finite layer mean sensitivity at layer {l}")
        deb_avg[idx] = mean_l
        if mean_l <= 0.0:
            zero_layers.append(l)

    pos_mask = deb_avg > 0.0
    n_pos = int(np.sum(pos_mask))
    if zero_layers:
        shown = ", ".join(str(x) for x in zero_layers[:8]) + ("..." if len(zero_layers) > 8 else "")
        if n_pos < min_req:
            _emit_warn(
                f"depth rebalance skipped: {len(zero_layers)}/{len(layers)} MoE layer(s) had zero measured "
                f"sensitivity ({shown}), leaving only {n_pos} positive layer(s) (< {min_req} required)"
            )
            return {}
        _emit_warn(
            f"depth rebalance: {len(zero_layers)}/{len(layers)} MoE layer(s) had zero measured sensitivity "
            f"({shown}); excluded from polynomial fit and left unscaled while rebalancing remaining {n_pos} layers"
        )

    l_min, l_max = float(layers[0]), float(layers[-1])
    span = max(1.0, l_max - l_min)
    d = np.array([(float(l) - l_min) / span for l in layers], dtype=np.float64)
    d_pos = d[pos_mask]
    log_mult_pos = b_val * (d_pos - 0.5)
    if do_detrend:
        log_deb_pos = np.log(np.maximum(deb_avg[pos_mask], 1e-30))
        coef = np.polyfit(d_pos, log_deb_pos, 3)
        trend_pos = np.polyval(coef, d_pos)
        log_mult_pos = log_mult_pos - trend_pos
    log_mult_pos -= float(np.mean(log_mult_pos))
    raw_mults_pos = np.exp(log_mult_pos)

    # Preserve aggregate routed-expert sensitivity mass exactly against dense/head units
    raw_exp_tot = 0.0
    adj_exp_tot = 0.0
    pos_i = 0
    for idx, l in enumerate(layers):
        if not pos_mask[idx]:
            continue
        rm = float(raw_mults_pos[pos_i])
        pos_i += 1
        for u in by_layer[l]:
            u_sum = sum(max(0.0, float(wv)) for wv in sens_curves[u.uid].values())
            raw_exp_tot += u_sum
            adj_exp_tot += u_sum * rm
    mass_renorm = (raw_exp_tot / adj_exp_tot) if (raw_exp_tot > 1e-18 and adj_exp_tot > 1e-18) else 1.0

    out_mults: dict[int, float] = {}
    pos_i = 0
    for idx, l in enumerate(layers):
        if not pos_mask[idx]:
            continue
        m = float(raw_mults_pos[pos_i]) * mass_renorm
        pos_i += 1
        out_mults[l] = m
        for u in by_layer[l]:
            sens_curves[u.uid] = {wk: float(wv) * m for wk, wv in sens_curves[u.uid].items()}
    return out_mults


def _unit_expert_curves(
    u: Any,
    cands: tuple[str, ...],
    n_experts: int,
    topk: int,
    weights_e: np.ndarray,
    p_true: np.ndarray,
    base_q: Callable[[Any, str], float],
    role_mse_map: dict[str, float],
    width_bits: dict[str, float],
    width_mse: dict[str, float],
    s_q: float,
    s_r1: float,
    s_r8: float,
    speed_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact per-expert ``(obj, dmg, cost_bytes, r1, r8)`` arrays of shape ``[E, M]``."""
    M = len(cands)
    per_exp_numel = u.numel // n_experts
    per_exp_scale = float(getattr(u, "overhead_bytes", u.scale_bytes)) / float(n_experts)
    w_sum = max(1e-30, float(weights_e.sum()))
    w_share = weights_e / w_sum

    unit_dmg = np.empty(M, dtype=np.float64)
    for j, w in enumerate(cands):
        base_d = max(0.0, float(base_q(u, w)))
        mse_nom = max(float(width_mse[w]), 1e-12)
        mse_role = float(role_mse_map.get(w, mse_nom))
        unit_dmg[j] = base_d * (mse_role / mse_nom)

    for j in range(1, M):
        if unit_dmg[j] > unit_dmg[j - 1]:
            unit_dmg[j] = unit_dmg[j - 1]

    dmg = w_share[:, None] * unit_dmg[None, :]
    bits = np.array([float(width_bits[w]) for w in cands], dtype=np.float64)
    payload_b = (float(per_exp_numel) / 8.0) * bits
    cost_b = np.broadcast_to(payload_b[None, :] + per_exp_scale, (n_experts, M)).copy()

    eff_topk = float(max(1, topk)) if topk > 0 else 1.0
    f_e = np.minimum(1.0, eff_topk * p_true)
    p1 = 1.0 - (1.0 - f_e) ** 1.0
    p8 = (1.0 - (1.0 - f_e) ** 8.0) / 8.0
    passes = float(getattr(u, "passes", 1))
    b_pass = cost_b * passes
    r1 = p1[:, None] * b_pass
    r8 = p8[:, None] * b_pass

    qn = dmg / max(s_q, 1e-30)
    if speed_weight > 0.0:
        rn = 0.5 * (r1 / max(s_r1, 1e-30)) + 0.5 * (r8 / max(s_r8, 1e-30))
        obj = (1.0 - speed_weight) * qn + speed_weight * rn
    else:
        obj = qn
    return obj, dmg, cost_b, r1, r8


def _best_subset_for_unit(
    obj: np.ndarray,
    cost_b: np.ndarray,
    lam: float,
    subsets: list[tuple[int, ...]],
    sub_arr_2d: np.ndarray | None = None,
) -> tuple[tuple[int, ...], np.ndarray]:
    """Exact vectorized Lagrangian-optimal code subset (size <= max_codes) and per-expert picks for one unit."""
    lag = obj + lam * cost_b
    n_sub = len(subsets)
    if n_sub == 1:
        sa = np.asarray(subsets[0], dtype=np.int64)
        return subsets[0], sa[lag[:, sa].argmin(axis=1)]

    s2d = sub_arr_2d if sub_arr_2d is not None else np.asarray(subsets, dtype=np.int64)
    # Fast exact shortcut: if the unconstrained minimum uses <= max_codes distinct codes, pad remaining
    # slots with closest neighboring/interior codes (never distant index 0/1!) so re-bisection & polish stay smooth.
    k_cap = int(s2d.shape[1])
    uncap = lag.argmin(axis=1)
    used = np.unique(uncap)
    if used.size <= k_cap:
        M_tot = int(lag.shape[1])
        chosen = sorted(int(x) for x in used.tolist())
        chosen_set = set(chosen)
        if len(chosen) < k_cap:
            # Prefer interior codes between min(used) and max(used), then closest exterior neighbors
            lo_u, hi_u = chosen[0], chosen[-1]
            interior = [c for c in range(lo_u + 1, hi_u) if c not in chosen_set]
            exterior = sorted(
                (c for c in range(M_tot) if c not in chosen_set and (c < lo_u or c > hi_u)),
                key=lambda c: (min(abs(c - lo_u), abs(c - hi_u)), abs(c - 0.5 * (lo_u + hi_u)), c),
            )
            for c in interior + exterior:
                if len(chosen) >= k_cap:
                    break
                chosen.append(c)
                chosen_set.add(c)
        cand_sub = tuple(sorted(chosen))
        # Verify cand_sub is in allowed subsets (e.g. ss_with0 requires 0 in sub); if not, fall back to exact search
        if len(cand_sub) == k_cap and (subsets is None or cand_sub in subsets):
            return cand_sub, uncap

    # Vectorized exact evaluation across all candidate subsets in bounded chunks (~0.5 ms for 1,001 subsets x 256 experts)
    best_val = math.inf
    best_pos = 0
    chunk = 128
    for s0 in range(0, n_sub, chunk):
        sc = s2d[s0 : s0 + chunk]
        # lag[:, sc] has shape [E, B, K] -> min over K -> sum over E => [B]
        vals = lag[:, sc].min(axis=2).sum(axis=0)
        loc_min = int(np.argmin(vals))
        v_min = float(vals[loc_min])
        if v_min < best_val - 1e-15 * max(1.0, abs(best_val)):
            # Preserve exact deterministic first-index tie-breaking within relative 1e-15
            ties = np.nonzero(vals <= v_min + 1e-15 * max(1.0, abs(v_min)))[0]
            best_pos = s0 + int(ties[0])
            best_val = float(vals[int(ties[0])])

    best_sub = subsets[best_pos]
    sa = s2d[best_pos]
    return best_sub, sa[lag[:, sa].argmin(axis=1)]


def _layer_subset_table(n_cands: int, k_cap: int) -> Any:
    """Precompute compact vectorized index tables for exact ``<= k_cap`` subset evaluation over ``n_cands`` codes."""
    if k_cap <= 1 or k_cap >= n_cands:
        return None
    if k_cap == 2:
        pairs = list(combinations(range(n_cands), 2))
        return (
            np.array([p[0] for p in pairs], dtype=np.int64),
            np.array([p[1] for p in pairs], dtype=np.int64),
        )
    if k_cap == 3:
        tbl: list[tuple[int, np.ndarray, np.ndarray]] = []
        for a in range(n_cands - 2):
            rem = n_cands - 1 - a
            pairs = list(combinations(range(rem), 2))
            tbl.append((
                a,
                np.array([p[0] for p in pairs], dtype=np.int64),
                np.array([p[1] for p in pairs], dtype=np.int64),
            ))
        return tbl
    ss = [tuple(s) for s in combinations(range(n_cands), k_cap)]
    return ss, np.asarray(ss, dtype=np.int64)


def _best_subset_for_layer(
    lag_l: np.ndarray,
    k_cap: int,
    table: Any,
) -> tuple[tuple[int, ...], np.ndarray, float]:
    """Exact vectorized Lagrangian-optimal ``<= k_cap`` code subset across all routed-expert projections in one layer."""
    n_rows, n_cands = int(lag_l.shape[0]), int(lag_l.shape[1])
    if k_cap <= 0 or k_cap >= n_cands:
        picks = lag_l.argmin(axis=1)
        val = float(lag_l[np.arange(n_rows), picks].sum())
        return tuple(range(n_cands)), picks, val

    if k_cap == 1:
        col_sums = lag_l.sum(axis=0)
        v_min = float(col_sums.min())
        best_c = int(np.nonzero(col_sums <= v_min + 1e-15 * max(1.0, abs(v_min)))[0][0])
        return (best_c,), np.full(n_rows, best_c, dtype=np.int64), float(col_sums[best_c])

    # Restricted consecutive-window subset table (used by expert_safe_floor for K=2 or K=3): evaluate ONLY allowed windows.
    if k_cap == 2 and isinstance(table, tuple) and len(table) == 3 and table[2] is True:
        i_arr, j_arr, _ = table
        vals = np.minimum(lag_l[:, i_arr], lag_l[:, j_arr]).sum(axis=0)
        v_min = float(vals.min())
        best_pos = int(np.nonzero(vals <= v_min + 1e-15 * max(1.0, abs(v_min)))[0][0])
        best_sub2 = (int(i_arr[best_pos]), int(j_arr[best_pos]))
        sa = np.asarray(best_sub2, dtype=np.int64)
        return best_sub2, sa[lag_l[:, sa].argmin(axis=1)], float(vals[best_pos])

    if k_cap == 3 and isinstance(table, tuple) and len(table) == 4 and table[3] is True:
        i_arr, j_arr, k_arr, _ = table
        vals = np.minimum(np.minimum(lag_l[:, i_arr], lag_l[:, j_arr]), lag_l[:, k_arr]).sum(axis=0)
        v_min = float(vals.min())
        best_pos = int(np.nonzero(vals <= v_min + 1e-15 * max(1.0, abs(v_min)))[0][0])
        best_sub3 = (int(i_arr[best_pos]), int(j_arr[best_pos]), int(k_arr[best_pos]))
        sa = np.asarray(best_sub3, dtype=np.int64)
        return best_sub3, sa[lag_l[:, sa].argmin(axis=1)], float(vals[best_pos])

    # Exact fast shortcut when the unconstrained optimum already uses <= k_cap distinct codes.
    uncap = lag_l.argmin(axis=1)
    used = np.unique(uncap)
    if used.size <= k_cap:
        chosen = sorted(int(x) for x in used.tolist())
        chosen_set = set(chosen)
        if len(chosen) < k_cap:
            lo_u, hi_u = chosen[0], chosen[-1]
            interior = [c for c in range(lo_u + 1, hi_u) if c not in chosen_set]
            exterior = sorted(
                (c for c in range(n_cands) if c not in chosen_set and (c < lo_u or c > hi_u)),
                key=lambda c: (min(abs(c - lo_u), abs(c - hi_u)), 0 if c > hi_u else 1, c),
            )
            for c in interior + exterior:
                if len(chosen) >= k_cap:
                    break
                chosen.append(c)
                chosen_set.add(c)
        sub = tuple(sorted(chosen))
        val = float(lag_l[np.arange(n_rows), uncap].sum())
        return sub, uncap, val

    if k_cap == 2:
        i_arr, j_arr = table
        vals = np.minimum(lag_l[:, i_arr], lag_l[:, j_arr]).sum(axis=0)
        v_min = float(vals.min())
        best_pos = int(np.nonzero(vals <= v_min + 1e-15 * max(1.0, abs(v_min)))[0][0])
        best_sub2 = (int(i_arr[best_pos]), int(j_arr[best_pos]))
        sa = np.asarray(best_sub2, dtype=np.int64)
        return best_sub2, sa[lag_l[:, sa].argmin(axis=1)], float(vals[best_pos])

    if k_cap == 3:
        best_val = math.inf
        best_sub3: tuple[int, int, int] = (0, 1, 2)
        for a, b_off, c_off in table:
            min_a = np.minimum(lag_l[:, a : a + 1], lag_l[:, a + 1 :])
            vals_a = np.minimum(min_a[:, b_off], min_a[:, c_off]).sum(axis=0)
            loc_min = int(np.argmin(vals_a))
            v_min = float(vals_a[loc_min])
            tol_b = 1e-15 * max(1.0, abs(best_val)) if math.isfinite(best_val) else 0.0
            if v_min < best_val - tol_b:
                tie_pos = int(np.nonzero(vals_a <= v_min + 1e-15 * max(1.0, abs(v_min)))[0][0])
                best_val = float(vals_a[tie_pos])
                best_sub3 = (a, a + 1 + int(b_off[tie_pos]), a + 1 + int(c_off[tie_pos]))
        sa = np.asarray(best_sub3, dtype=np.int64)
        return best_sub3, sa[lag_l[:, sa].argmin(axis=1)], best_val

    subsets, s2d = table
    sub_u, picks_u = _best_subset_for_unit(lag_l, np.zeros_like(lag_l), 0.0, subsets, s2d)
    val_u = float(lag_l[np.arange(n_rows), picks_u].sum())
    return sub_u, picks_u, val_u


def _solve_lagrangian_layer_capped(
    dense_objs: list[np.ndarray],
    dense_costs: list[np.ndarray],
    layer_objs: list[np.ndarray],
    layer_costs: list[np.ndarray],
    layer_caps: list[int],
    layer_tables: list[Any],
    budget_bytes: float,
    lam_hint: float,
) -> tuple[float, list[int], list[tuple[int, ...]], list[np.ndarray]]:
    """Exact global bisection on ``lam >= 0`` with exact per-layer ``<= K`` subset minimization at every evaluation."""
    layer_rows = [np.arange(lo_m.shape[0]) for lo_m in layer_objs]

    def _eval(lam: float) -> tuple[float, list[int], list[tuple[int, ...]], list[np.ndarray]]:
        total_b = 0.0
        d_picks: list[int] = []
        for o, c in zip(dense_objs, dense_costs):
            idx = int(np.argmin(o + lam * c))
            d_picks.append(idx)
            total_b += float(c[idx])
        l_subs: list[tuple[int, ...]] = []
        l_picks: list[np.ndarray] = []
        for lo_m, lc_m, k_c, tbl, r_idx in zip(layer_objs, layer_costs, layer_caps, layer_tables, layer_rows):
            sub_l, p_l, _ = _best_subset_for_layer(lo_m + lam * lc_m, k_c, tbl)
            total_b += float(lc_m[r_idx, p_l].sum())
            l_subs.append(sub_l)
            l_picks.append(p_l)
        return total_b, d_picks, l_subs, l_picks

    b0, dp0, ls0, lp0 = _eval(0.0)
    if b0 <= budget_bytes + 1e-6:
        return 0.0, dp0, ls0, lp0

    seed = float(lam_hint) if (math.isfinite(lam_hint) and lam_hint > 1e-18) else 1e-12
    bs, dps, lss, lps = _eval(seed)
    hi_sol: tuple[list[int], list[tuple[int, ...]], list[np.ndarray]]
    if bs <= budget_bytes + 1e-6:
        hi = seed
        hi_sol = (dps, lss, lps)
        lo = seed * 0.5
        for _ in range(80):
            if lo <= 1e-30:
                lo = 0.0
                break
            bl, dpl, lsl, lpl = _eval(lo)
            if bl > budget_bytes + 1e-6:
                break
            hi = lo
            hi_sol = (dpl, lsl, lpl)
            lo *= 0.25
        else:
            lo = 0.0
    else:
        lo = seed
        hi = seed * 2.0
        for _ in range(160):
            bh, dph, lsh, lph = _eval(hi)
            if bh <= budget_bytes + 1e-6:
                hi_sol = (dph, lsh, lph)
                break
            lo = hi
            hi *= 4.0
        else:
            d_min = [int(np.argmin(np.where(np.isfinite(o), c, np.inf))) for o, c in zip(dense_objs, dense_costs)]
            l_subs_min: list[tuple[int, ...]] = []
            l_picks_min: list[np.ndarray] = []
            for lo_m, lc_m, tbl in zip(layer_objs, layer_costs, layer_tables):
                c0 = int(tbl[0][0]) if (isinstance(tbl, tuple) and len(tbl) in (3, 4) and tbl[-1] is True) else 0
                feas_picks = np.argmin(np.where(np.isfinite(lo_m), lc_m, np.inf), axis=1).astype(np.int64)
                l_subs_min.append(tuple(sorted(set(int(x) for x in feas_picks.tolist()))) or (c0,))
                l_picks_min.append(feas_picks)
            return hi, d_min, l_subs_min, l_picks_min

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi or (hi - lo) <= 1e-13 * max(abs(hi), 1e-30):
            break
        bm, dpm, lsm, lpm = _eval(mid)
        if bm > budget_bytes + 1e-6:
            lo = mid
        else:
            hi = mid
            hi_sol = (dpm, lsm, lpm)
            if budget_bytes - bm <= 1e-6:
                break

    return hi, hi_sol[0], hi_sol[1], hi_sol[2]


def _polish_layer_k1(
    dense_objs: list[np.ndarray],
    dense_costs: list[np.ndarray],
    d_picks: list[int],
    layer_objs: list[np.ndarray],
    layer_costs: list[np.ndarray],
    layer_picks_1d: list[int],
    budget_bytes: float,
) -> tuple[list[int], list[int], float]:
    """Residual greedy fill + swap polish for K=1 (whole-layer lockstep expert codes + dense units)."""
    n_d = len(dense_objs)
    all_o: list[np.ndarray] = list(dense_objs) + [lo_m.sum(axis=0) for lo_m in layer_objs]
    all_c: list[np.ndarray] = list(dense_costs) + [lc_m.sum(axis=0) for lc_m in layer_costs]
    picks: list[int] = list(d_picks) + list(layer_picks_1d)
    cur_b = sum(float(all_c[i][picks[i]]) for i in range(len(picks)))

    def _greedy_fill(p_in: list[int], used_in: float, *, skip_i: int = -1) -> tuple[list[int], float, float]:
        p_out = list(p_in)
        used = used_in
        gain_tot = 0.0
        while (rem := budget_bytes - used) > 1e-6:
            best = None
            for i in range(len(p_out)):
                if i == skip_i:
                    continue
                j0 = p_out[i]
                c_vec, o_vec = all_c[i], all_o[i]
                b0, o0 = float(c_vec[j0]), float(o_vec[j0])
                for j1 in range(j0 + 1, len(c_vec)):
                    dc = float(c_vec[j1]) - b0
                    if dc <= 1e-9 or dc > rem + 1e-6:
                        continue
                    do = o0 - float(o_vec[j1])
                    if do > 1e-18:
                        cand = (do / dc, -dc, -i, j1, dc, do)
                        if best is None or cand > best:
                            best = cand
            if best is None:
                break
            _, _, neg_i, j1, dc, do = best
            p_out[-neg_i] = j1
            used += dc
            gain_tot += do
        return p_out, used, gain_tot

    picks, cur_b, _ = _greedy_fill(picks, cur_b)
    for _ in range(32):
        rem = budget_bytes - cur_b
        best_move: tuple[float, list[int], float] | None = None
        for i in range(len(picks)):
            j0 = picks[i]
            if j0 <= 0:
                continue
            b0, o0 = float(all_c[i][j0]), float(all_o[i][j0])
            for j1 in range(j0):
                freed = b0 - float(all_c[i][j1])
                if freed <= 1e-9:
                    continue
                loss = float(all_o[i][j1]) - o0
                p_try = list(picks)
                p_try[i] = j1
                p_filled, used_f, gain_f = _greedy_fill(p_try, cur_b - freed, skip_i=i)
                net = gain_f - loss
                if net > 1e-15 and used_f <= budget_bytes + 1e-6:
                    if best_move is None or net > best_move[0] + 1e-15:
                        best_move = (net, p_filled, used_f)
        if best_move is None:
            break
        _, picks, cur_b = best_move
    return picks[:n_d], picks[n_d:], cur_b


def _solve_lagrangian_fixed_subsets(
    dense_objs: list[np.ndarray],
    dense_costs: list[np.ndarray],
    exp_objs: list[np.ndarray],
    exp_costs: list[np.ndarray],
    active_subs: list[tuple[int, ...]],
    budget_bytes: float,
) -> tuple[float, list[int], list[np.ndarray]]:
    """Bisect global Lagrange multiplier ``lam >= 0`` for fixed per-unit active code subsets."""
    sub_arrs = [np.asarray(s, dtype=np.int64) for s in active_subs]
    sub_objs = [o[:, sa] for o, sa in zip(exp_objs, sub_arrs)]
    sub_costs = [c[:, sa] for c, sa in zip(exp_costs, sub_arrs)]

    def _eval(lam: float) -> tuple[float, list[int], list[np.ndarray]]:
        total_b = 0.0
        d_picks: list[int] = []
        for o, c in zip(dense_objs, dense_costs):
            idx = int(np.argmin(o + lam * c))
            d_picks.append(idx)
            total_b += float(c[idx])
        e_picks: list[np.ndarray] = []
        for o_s, c_s, sa in zip(sub_objs, sub_costs, sub_arrs):
            loc = np.argmin(o_s + lam * c_s, axis=1)
            total_b += float(c_s[np.arange(o_s.shape[0]), loc].sum())
            e_picks.append(sa[loc])
        return total_b, d_picks, e_picks

    b0, dp0, ep0 = _eval(0.0)
    if b0 <= budget_bytes + 1e-6:
        return 0.0, dp0, ep0

    lo, hi = 0.0, 1e-12
    for _ in range(160):
        bh, _, _ = _eval(hi)
        if bh <= budget_bytes + 1e-6:
            break
        hi *= 4.0
    else:
        bh, dph, eph = _eval(hi)
        if bh > budget_bytes + 1e-6:
            d_min = [int(np.argmin(np.where(np.isfinite(o), c, np.inf))) for o, c in zip(dense_objs, dense_costs)]
            e_min = [
                sa[np.argmin(np.where(np.isfinite(o_s), c_s, np.inf), axis=1)].astype(np.int64)
                for o_s, c_s, sa in zip(sub_objs, sub_costs, sub_arrs)
            ]
            return hi, d_min, e_min

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        bm, _, _ = _eval(mid)
        if bm > budget_bytes + 1e-6:
            lo = mid
        else:
            hi = mid

    _, d_best, e_best = _eval(hi)
    return hi, d_best, e_best


def solve_global_per_expert(
    *,
    solve_units: list[Any],
    allowed: dict[str, tuple[str, ...]],
    base_q: Callable[[Any, str], float],
    active_read_fn: Callable[[Any, str, int], float],
    n_experts: int,
    topk: int,
    expert_weights_by_uid: dict[str, list[float]],
    p_true_by_layer: dict[int, list[float]],
    role_mse_by_kind: dict[str, dict[str, float]],
    target_solve_bytes: float,
    target_bpw: float,
    strict_cap: bool,
    speed_weight: float = 0.0,
    allow_lowbit: bool = True,
    max_codes: int | None = None,
    max_expert_codes_per_layer: int | None = None,
    expert_safe_floor: bool = False,
    allowed_expert_widths: tuple[str, ...] | None = None,
    cand_widths: tuple[str, ...] | None = None,
    fmt: str = "1.0",
    width_bits: dict[str, float] | None = None,
    width_mse: dict[str, float] | None = None,
    floor_dense_widths: dict[str, str] | None = None,
    floor_expert_widths: dict[str, list[str]] | None = None,
) -> dict[str, Any] | None:
    """Jointly optimize ALL dense units and ALL individual MoE experts across all layers in one global budget."""
    if n_experts <= 1:
        return None

    is_20 = fmt == "2.0-dev"
    if max_expert_codes_per_layer is not None:
        if isinstance(max_expert_codes_per_layer, bool) or int(max_expert_codes_per_layer) < 0:
            raise ValueError(
                f"max_expert_codes_per_layer must be an integer >= 0, got {max_expert_codes_per_layer!r}"
            )
        layer_cap = int(max_expert_codes_per_layer)
        unit_cap: int | None = int(max_codes) if max_codes is not None else None
    else:
        if is_20:
            layer_cap = DEFAULT_MAX_EXPERT_CODES_PER_LAYER_20
            unit_cap = int(max_codes) if max_codes is not None else None
        else:
            layer_cap = 0
            unit_cap = int(max_codes) if max_codes is not None else 4
    if layer_cap > 0 and unit_cap is not None and unit_cap < layer_cap:
        layer_cap = unit_cap
    if expert_safe_floor:
        layer_cap = 3 if layer_cap == 3 else 2
    w_bits, w_mse, _ = _width_tables_for_fmt(fmt, width_bits=width_bits, width_mse=width_mse)
    if cand_widths is None:
        if is_20:
            from fitq.budget.automap import _PEREXPERT_CAND_WIDTHS_20
            cand_widths = _PEREXPERT_CAND_WIDTHS_20
        else:
            cand_widths = ("2", "2.5", "3", "3.5", "4", "t5", "t6")

    floor_bits = 0.5 if is_20 else (2.0 if allow_lowbit else 3.0)
    max_bits = 8.0 if is_20 else 6.0

    dense_units: list[Any] = []
    expert_units: list[Any] = []
    exp_cands_list: list[tuple[str, ...]] = []
    exp_weights_list: list[np.ndarray] = []
    exp_ptrue_list: list[np.ndarray] = []

    for u in solve_units:
        if (
            u.is_expert
            and u.numel % n_experts == 0
            and u.uid in expert_weights_by_uid
            and len(expert_weights_by_uid[u.uid]) == n_experts
            and u.layer in p_true_by_layer
            and len(p_true_by_layer[u.layer]) == n_experts
        ):
            cands = tuple(
                w for w in cand_widths
                if floor_bits - 1e-9 <= float(w_bits[w]) <= max_bits + 1e-9
                and (allowed_expert_widths is None or w in allowed_expert_widths)
            )
            if len(cands) >= 2:
                expert_units.append(u)
                exp_cands_list.append(cands)
                exp_weights_list.append(np.maximum(np.asarray(expert_weights_by_uid[u.uid], dtype=np.float64), 1e-12))
                pt = np.maximum(np.asarray(p_true_by_layer[u.layer], dtype=np.float64), 0.0)
                pt_s = float(pt.sum())
                exp_ptrue_list.append(pt / pt_s if pt_s > 0.0 else np.full(n_experts, 1.0 / float(n_experts)))
                continue
        dense_units.append(u)

    if not expert_units:
        return None

    def _op_w(u_item: Any, al_w: tuple[str, ...]) -> str:
        return min(al_w, key=lambda w: abs(float(w_bits[w]) - float(target_bpw)))

    s_q = 0.0
    s_r1 = 0.0
    s_r8 = 0.0
    for u in dense_units:
        ow = _op_w(u, allowed[u.uid])
        s_q += max(0.0, float(base_q(u, ow)))
        s_r1 += max(0.0, float(active_read_fn(u, ow, 1)))
        s_r8 += max(0.0, float(active_read_fn(u, ow, 8)))
    for u, cands in zip(expert_units, exp_cands_list):
        ow = _op_w(u, cands)
        s_q += max(0.0, float(base_q(u, ow)))
        s_r1 += max(0.0, float(active_read_fn(u, ow, 1)))
        s_r8 += max(0.0, float(active_read_fn(u, ow, 8)))
    s_q = s_q or 1.0
    s_r1 = s_r1 or 1.0
    s_r8 = s_r8 or 1.0

    _FLOOR_PENALTY = np.inf
    dense_floor_idx: list[int] = []
    dense_objs: list[np.ndarray] = []
    dense_costs: list[np.ndarray] = []
    for u in dense_units:
        al = allowed[u.uid]
        objs = np.empty(len(al), dtype=np.float64)
        costs = np.empty(len(al), dtype=np.float64)
        f_idx = 0
        if floor_dense_widths and u.uid in floor_dense_widths:
            fw = floor_dense_widths[u.uid]
            fb = float(w_bits[fw])
            f_idx = next((jj for jj, ww in enumerate(al) if float(w_bits[ww]) >= fb - 1e-9), len(al) - 1)
        dense_floor_idx.append(f_idx)
        for j, w in enumerate(al):
            costs[j] = float(u.storage_bytes(w))
            if j < f_idx:
                objs[j] = _FLOOR_PENALTY
                continue
            qn = max(0.0, float(base_q(u, w))) / s_q
            if speed_weight > 0.0:
                rn = 0.5 * (float(active_read_fn(u, w, 1)) / s_r1) + 0.5 * (float(active_read_fn(u, w, 8)) / s_r8)
                objs[j] = (1.0 - speed_weight) * qn + speed_weight * rn
            else:
                objs[j] = qn
        dense_objs.append(objs)
        dense_costs.append(costs)

    exp_floor_idx_list: list[np.ndarray] = []
    exp_objs: list[np.ndarray] = []
    exp_dmgs: list[np.ndarray] = []
    exp_costs: list[np.ndarray] = []
    exp_r1s: list[np.ndarray] = []
    exp_r8s: list[np.ndarray] = []
    all_subsets: list[list[tuple[int, ...]]] = []
    all_sub_arrs: list[np.ndarray | None] = []
    sub_cache: dict[tuple[int, int], tuple[list[tuple[int, ...]], np.ndarray]] = {}

    for u, cands, w_e, pt in zip(expert_units, exp_cands_list, exp_weights_list, exp_ptrue_list):
        kind = expert_kind_of_unit(u)
        role_mse = role_mse_by_kind.get(kind, w_mse)
        obj, dmg, cost_b, r1, r8 = _unit_expert_curves(
            u, cands, n_experts, topk, w_e, pt, base_q, role_mse, w_bits, w_mse, s_q, s_r1, s_r8, speed_weight,
        )
        f_arr = np.zeros(n_experts, dtype=np.int64)
        if floor_expert_widths and u.uid in floor_expert_widths:
            fw_list = floor_expert_widths[u.uid]
            if len(fw_list) != n_experts:
                raise ValueError(f"floor_expert_widths[{u.uid!r}] len {len(fw_list)} != {n_experts}")
            c_bits = [float(w_bits[cw]) for cw in cands]
            for e_i, fw in enumerate(fw_list):
                fb = float(w_bits[fw])
                fi = next((jj for jj, cb in enumerate(c_bits) if cb >= fb - 1e-9), len(cands) - 1)
                f_arr[e_i] = fi
                if fi > 0:
                    obj[e_i, :fi] = _FLOOR_PENALTY
        exp_floor_idx_list.append(f_arr)
        exp_objs.append(obj)
        exp_dmgs.append(dmg)
        exp_costs.append(cost_b)
        exp_r1s.append(r1)
        exp_r8s.append(r8)
        M = len(cands)
        if layer_cap == 0 and unit_cap is not None and 0 < unit_cap < M:
            ck = (M, int(unit_cap))
            if ck not in sub_cache:
                ss = [tuple(s) for s in combinations(range(M), int(unit_cap))]
                sub_cache[ck] = (ss, np.asarray(ss, dtype=np.int64))
            ss, s2d = sub_cache[ck]
            all_subsets.append(ss)
            all_sub_arrs.append(s2d)
        else:
            all_subsets.append([tuple(range(M))])
            all_sub_arrs.append(None)

    layer_order: list[int] = sorted({int(u.layer) for u in expert_units})
    layer_to_u_idxs: dict[int, list[int]] = {l: [] for l in layer_order}
    for u_i, u in enumerate(expert_units):
        layer_to_u_idxs[int(u.layer)].append(u_i)

    layer_objs: list[np.ndarray] = []
    layer_costs: list[np.ndarray] = []
    layer_caps: list[int] = []
    layer_tables: list[Any] = []
    safe_floor_by_layer: dict[int, int] = {}
    if layer_cap > 0:
        tbl_cache: dict[tuple[int, int], Any] = {}
        for l in layer_order:
            u_idxs = layer_to_u_idxs[l]
            cands_l = exp_cands_list[u_idxs[0]]
            if not all(exp_cands_list[ui] == cands_l for ui in u_idxs):
                raise ValueError(f"layer {l}: mismatched candidate width ladders across expert units")
            layer_objs.append(np.vstack([exp_objs[ui] for ui in u_idxs]))
            layer_costs.append(np.vstack([exp_costs[ui] for ui in u_idxs]))
            m_l = len(cands_l)
            k_l = min(layer_cap, m_l)
            layer_caps.append(k_l)
            tk = (m_l, k_l)
            if tk not in tbl_cache:
                tbl_cache[tk] = _layer_subset_table(m_l, k_l)
            layer_tables.append(tbl_cache[tk])

    min_total_b = (
        sum(float(c[f_i:].min()) for c, f_i in zip(dense_costs, dense_floor_idx))
        + sum(float(c[np.arange(n_experts), f_arr].sum()) for c, f_arr in zip(exp_costs, exp_floor_idx_list))
    )
    if target_solve_bytes <= min_total_b + 1e-6:
        d_picks = list(dense_floor_idx)
        e_picks = [f_arr.copy() for f_arr in exp_floor_idx_list]
        lam_star = math.inf
        active_subs = [(0,) if layer_cap > 0 else tuple(range(len(c))) for c in exp_cands_list]
        if expert_safe_floor:
            safe_floor_by_layer = {l: 0 for l in layer_order}
    else:
        full_subs = [tuple(range(len(c))) for c in exp_cands_list]
        lam_star, d_picks, e_picks = _solve_lagrangian_fixed_subsets(
            dense_objs, dense_costs, exp_objs, exp_costs, full_subs, target_solve_bytes,
        )
        active_subs = list(full_subs)
        skip_expert_polish = False

        if layer_cap > 0:
            if expert_safe_floor:
                if floor_expert_widths:
                    # Reserve-Floor mode: general floor map already defines a valid safe window per layer!
                    layer_tables = []
                    for li, l in enumerate(layer_order):
                        m_l = int(layer_objs[li].shape[1])
                        k_l = layer_caps[li]
                        max_f_l = max(int(exp_floor_idx_list[ui].max()) for ui in layer_to_u_idxs[l])
                        if k_l >= 3 and m_l >= 3:
                            floor_idx = max(0, min(m_l - 3, max_f_l - 2))
                            safe_floor_by_layer[l] = floor_idx
                            starts_arr = np.arange(floor_idx, m_l - 2, dtype=np.int64)
                            layer_tables.append((starts_arr, starts_arr + 1, starts_arr + 2, True))
                        elif k_l >= 2 and m_l >= 2:
                            floor_idx = max(0, min(m_l - 2, max_f_l - 1))
                            safe_floor_by_layer[l] = floor_idx
                            starts_arr = np.arange(floor_idx, m_l - 1, dtype=np.int64)
                            layer_tables.append((starts_arr, starts_arr + 1, True))
                        else:
                            safe_floor_by_layer[l] = 0
                            layer_tables.append(None)
                else:
                    k1_caps = [1 for _ in layer_order]
                    k1_tables = [None for _ in layer_order]
                    _, _, _, k1_picks_raw = _solve_lagrangian_layer_capped(
                        dense_objs, dense_costs, layer_objs, layer_costs, k1_caps, k1_tables,
                        target_solve_bytes, lam_star,
                    )
                    layer_tables = []
                    for li, l in enumerate(layer_order):
                        m_l = int(layer_objs[li].shape[1])
                        k_l = layer_caps[li]
                        k1_step = int(k1_picks_raw[li][0])
                        if k_l >= 3 and m_l >= 3:
                            floor_idx = max(0, min(m_l - 3, k1_step - 1))
                            safe_floor_by_layer[l] = floor_idx
                            starts_arr = np.arange(floor_idx, m_l - 2, dtype=np.int64)
                            layer_tables.append((starts_arr, starts_arr + 1, starts_arr + 2, True))
                        elif k_l >= 2 and m_l >= 2:
                            floor_idx = max(0, min(m_l - 2, k1_step - 1))
                            safe_floor_by_layer[l] = floor_idx
                            starts_arr = np.arange(floor_idx, m_l - 1, dtype=np.int64)
                            layer_tables.append((starts_arr, starts_arr + 1, True))
                        else:
                            safe_floor_by_layer[l] = 0
                            layer_tables.append(None)
            lam_star, d_picks, layer_subs, layer_picks = _solve_lagrangian_layer_capped(
                dense_objs, dense_costs, layer_objs, layer_costs, layer_caps, layer_tables,
                target_solve_bytes, lam_star,
            )
            if layer_cap == 1:
                lp_1d = [int(lp[0]) for lp in layer_picks]
                d_picks, lp_1d, _ = _polish_layer_k1(
                    dense_objs, dense_costs, d_picks, layer_objs, layer_costs, lp_1d, target_solve_bytes,
                )
                for li, l in enumerate(layer_order):
                    c_l = lp_1d[li]
                    for ui in layer_to_u_idxs[l]:
                        e_picks[ui] = np.full(n_experts, c_l, dtype=np.int64)
                        active_subs[ui] = (c_l,)
                skip_expert_polish = True
            else:
                for li, l in enumerate(layer_order):
                    sub_l = layer_subs[li]
                    lp = layer_picks[li]
                    off = 0
                    for ui in layer_to_u_idxs[l]:
                        e_picks[ui] = lp[off : off + n_experts].copy()
                        active_subs[ui] = sub_l
                        off += n_experts
        elif unit_cap is not None and any(len(ss) > 1 for ss in all_subsets):
            for _ in range(3):
                new_subs: list[tuple[int, ...]] = []
                for u_i, ss in enumerate(all_subsets):
                    if len(ss) == 1:
                        new_subs.append(ss[0])
                    else:
                        sub_u, _ = _best_subset_for_unit(exp_objs[u_i], exp_costs[u_i], lam_star, ss, all_sub_arrs[u_i])
                        new_subs.append(sub_u)
                sub_min_b = sum(float(c.min()) for c in dense_costs) + sum(
                    float(exp_costs[u_i][:, new_subs[u_i][0]].sum()) for u_i in range(len(expert_units))
                )
                if sub_min_b > target_solve_bytes + 1e-6:
                    for u_i in range(len(expert_units)):
                        if 0 not in new_subs[u_i]:
                            ss_with0 = [s for s in all_subsets[u_i] if 0 in s]
                            if ss_with0:
                                new_subs[u_i], _ = _best_subset_for_unit(exp_objs[u_i], exp_costs[u_i], lam_star, ss_with0)
                changed = new_subs != active_subs
                active_subs = new_subs
                lam_star, d_picks, e_picks = _solve_lagrangian_fixed_subsets(
                    dense_objs, dense_costs, exp_objs, exp_costs, active_subs, target_solve_bytes,
                )
                if not changed:
                    break

        if not skip_expert_polish:
            cur_bytes = sum(float(dense_costs[i][d_picks[i]]) for i in range(len(dense_units))) + sum(
                float(exp_costs[u_i][np.arange(n_experts), e_picks[u_i]].sum()) for u_i in range(len(expert_units))
            )

            next_in_sub: list[dict[int, int]] = []
            for sub in active_subs:
                nxt: dict[int, int] = {}
                for pos_s in range(len(sub) - 1):
                    nxt[sub[pos_s]] = sub[pos_s + 1]
                next_in_sub.append(nxt)

            heap: list[tuple[float, float, int, str, int, int, int, int]] = []
            for d_i, u in enumerate(dense_units):
                j0 = d_picks[d_i]
                for j1 in range(j0 + 1, len(dense_costs[d_i])):
                    dc = float(dense_costs[d_i][j1] - dense_costs[d_i][j0])
                    do = float(dense_objs[d_i][j0] - dense_objs[d_i][j1])
                    if dc > 1e-9 and do > 1e-18:
                        heapq.heappush(heap, (-(do / dc), dc, 0, u.uid, d_i, -1, j0, j1))
            for u_i, u in enumerate(expert_units):
                nxt_map = next_in_sub[u_i]
                ep = e_picks[u_i]
                o_mat = exp_objs[u_i]
                c_mat = exp_costs[u_i]
                for e_idx in range(n_experts):
                    j0 = int(ep[e_idx])
                    j1 = nxt_map.get(j0)
                    if j1 is None:
                        continue
                    dc = float(c_mat[e_idx, j1] - c_mat[e_idx, j0])
                    do = float(o_mat[e_idx, j0] - o_mat[e_idx, j1])
                    if dc > 1e-9 and do > 1e-18:
                        heapq.heappush(heap, (-(do / dc), dc, 1, u.uid, u_i, e_idx, j0, j1))

            while heap:
                rem = target_solve_bytes - cur_bytes
                if rem <= 1e-6:
                    break
                neg_g, dc, is_ex, uid_s, idx_u, e_idx, j0, j1 = heapq.heappop(heap)
                if dc > rem + 1e-6:
                    continue
                if is_ex == 0:
                    if d_picks[idx_u] != j0:
                        continue
                    d_picks[idx_u] = j1
                    cur_bytes += dc
                    for j2 in range(j1 + 1, len(dense_costs[idx_u])):
                        dc2 = float(dense_costs[idx_u][j2] - dense_costs[idx_u][j1])
                        do2 = float(dense_objs[idx_u][j1] - dense_objs[idx_u][j2])
                        if dc2 > 1e-9 and do2 > 1e-18:
                            heapq.heappush(heap, (-(do2 / dc2), dc2, 0, uid_s, idx_u, -1, j1, j2))
                else:
                    if int(e_picks[idx_u][e_idx]) != j0:
                        continue
                    e_picks[idx_u][e_idx] = j1
                    cur_bytes += dc
                    j2 = next_in_sub[idx_u].get(j1)
                    if j2 is not None:
                        dc2 = float(exp_costs[idx_u][e_idx, j2] - exp_costs[idx_u][e_idx, j1])
                        do2 = float(exp_objs[idx_u][e_idx, j1] - exp_objs[idx_u][e_idx, j2])
                        if dc2 > 1e-9 and do2 > 1e-18:
                            heapq.heappush(heap, (-(do2 / dc2), dc2, 1, uid_s, idx_u, e_idx, j1, j2))

            prev_in_sub: list[dict[int, int]] = []
            for sub in active_subs:
                prv: dict[int, int] = {}
                for pos_s in range(1, len(sub)):
                    prv[sub[pos_s]] = sub[pos_s - 1]
                prev_in_sub.append(prv)

            def _refill_residual(cur_b: float) -> float:
                rem_r = target_solve_bytes - cur_b
                if rem_r <= 1e-6:
                    return cur_b
                while True:
                    best_step = None
                    for d_i, u in enumerate(dense_units):
                        j0 = d_picks[d_i]
                        if j0 + 1 < len(dense_costs[d_i]):
                            dc_s = float(dense_costs[d_i][j0 + 1] - dense_costs[d_i][j0])
                            do_s = float(dense_objs[d_i][j0] - dense_objs[d_i][j0 + 1])
                            if 1e-9 < dc_s <= rem_r + 1e-6 and do_s > 1e-18:
                                cand = (do_s / dc_s, 0, u.uid, d_i, -1, j0 + 1, dc_s)
                                if best_step is None or cand[0] > best_step[0]:
                                    best_step = cand
                    for u_i, u in enumerate(expert_units):
                        nxt_map = next_in_sub[u_i]
                        ep = e_picks[u_i]
                        o_mat = exp_objs[u_i]
                        c_mat = exp_costs[u_i]
                        for e_idx in range(n_experts):
                            j0 = int(ep[e_idx])
                            j1 = nxt_map.get(j0)
                            if j1 is None:
                                continue
                            dc_s = float(c_mat[e_idx, j1] - c_mat[e_idx, j0])
                            if dc_s > rem_r + 1e-6 or dc_s <= 1e-9:
                                continue
                            do_s = float(o_mat[e_idx, j0] - o_mat[e_idx, j1])
                            if do_s > 1e-18:
                                cand = (do_s / dc_s, 1, u.uid, u_i, e_idx, j1, dc_s)
                                if best_step is None or cand[0] > best_step[0]:
                                    best_step = cand
                    if best_step is None:
                        break
                    _, is_ex_s, _, idx_s, e_s, j1_s, dc_s = best_step
                    if is_ex_s == 0:
                        d_picks[idx_s] = j1_s
                    else:
                        e_picks[idx_s][e_s] = j1_s
                    cur_b += dc_s
                    rem_r = target_solve_bytes - cur_b
                    if rem_r <= 1e-6:
                        break
                return cur_b

            for _ in range(12):
                rem_now = target_solve_bytes - cur_bytes
                up_cands: list[tuple[float, float, float, int, int, int, int]] = []
                for d_i in range(len(dense_units)):
                    j0 = d_picks[d_i]
                    if j0 + 1 < len(dense_costs[d_i]):
                        dc_u = float(dense_costs[d_i][j0 + 1] - dense_costs[d_i][j0])
                        do_u = float(dense_objs[d_i][j0] - dense_objs[d_i][j0 + 1])
                        if dc_u > 1e-9 and do_u > 1e-18:
                            up_cands.append((do_u / dc_u, dc_u, do_u, 0, d_i, -1, j0 + 1))
                for u_i in range(len(expert_units)):
                    nxt_map = next_in_sub[u_i]
                    ep = e_picks[u_i]
                    o_mat = exp_objs[u_i]
                    c_mat = exp_costs[u_i]
                    u_best: list[tuple[float, float, float, int, int, int, int]] = []
                    for e_idx in range(n_experts):
                        j0 = int(ep[e_idx])
                        j1 = nxt_map.get(j0)
                        if j1 is None:
                            continue
                        dc_u = float(c_mat[e_idx, j1] - c_mat[e_idx, j0])
                        do_u = float(o_mat[e_idx, j0] - o_mat[e_idx, j1])
                        if dc_u > 1e-9 and do_u > 1e-18:
                            u_best.append((do_u / dc_u, dc_u, do_u, 1, u_i, e_idx, j1))
                    if u_best:
                        u_best.sort(key=lambda t: (-t[0], t[5]))
                        up_cands.extend(u_best[:2])
                up_cands.sort(key=lambda t: (-t[0], t[3], t[4], t[5]))
                top_ups = up_cands[:12]

                ex_downs: list[tuple[float, float, float, int, int, int]] = []
                for u_i in range(len(expert_units)):
                    prv_map = prev_in_sub[u_i]
                    ep = e_picks[u_i]
                    o_mat = exp_objs[u_i]
                    c_mat = exp_costs[u_i]
                    u_dn: list[tuple[float, float, float, int, int, int]] = []
                    for e_idx in range(n_experts):
                        ew0 = int(ep[e_idx])
                        ew1 = prv_map.get(ew0)
                        if ew1 is None:
                            continue
                        freed = float(c_mat[e_idx, ew0] - c_mat[e_idx, ew1])
                        loss = float(o_mat[e_idx, ew1] - o_mat[e_idx, ew0])
                        if freed > 1e-9:
                            u_dn.append((loss / freed, freed, loss, u_i, e_idx, ew1))
                    if u_dn:
                        u_dn.sort(key=lambda t: (t[0], t[4]))
                        ex_downs.extend(u_dn[:8])
                ex_downs.sort(key=lambda t: (t[0], t[3], t[4]))

                best_swap: tuple[float, str, Any] | None = None

                for _, dc_u, do_u, is_ex_u, idx_u, e_u, j1_u in top_ups:
                    need_b = dc_u - rem_now
                    if need_b <= 1e-6:
                        if best_swap is None or do_u > best_swap[0]:
                            best_swap = (do_u, "up_only", (is_ex_u, idx_u, e_u, j1_u, dc_u))
                        continue
                    freed_sum = 0.0
                    loss_sum = 0.0
                    chosen_downs: list[tuple[int, int, int]] = []
                    for _, freed, loss, u_i, e_idx, ew1 in ex_downs:
                        if is_ex_u == 1 and u_i == idx_u and e_idx == e_u:
                            continue
                        if loss_sum + loss >= do_u - 1e-15:
                            break
                        chosen_downs.append((u_i, e_idx, ew1))
                        freed_sum += freed
                        loss_sum += loss
                        if freed_sum >= need_b - 1e-6:
                            break
                    if freed_sum >= need_b - 1e-6 and loss_sum < do_u - 1e-15:
                        net_g = do_u - loss_sum
                        if best_swap is None or net_g > best_swap[0] + 1e-15:
                            best_swap = (net_g, "up_vs_ex_down", (is_ex_u, idx_u, e_u, j1_u, dc_u, chosen_downs, freed_sum))

                if dense_units and up_cands:
                    ex_ups = [t for t in up_cands if t[3] == 1]
                    for d_i in range(len(dense_units)):
                        j0 = d_picks[d_i]
                        if j0 <= 0:
                            continue
                        freed_d = float(dense_costs[d_i][j0] - dense_costs[d_i][j0 - 1])
                        loss_d = float(dense_objs[d_i][j0 - 1] - dense_objs[d_i][j0])
                        if freed_d <= 1e-9:
                            continue
                        avail = rem_now + freed_d
                        cost_sum = 0.0
                        gain_sum = 0.0
                        chosen_ups: list[tuple[int, int, int]] = []
                        for _, dc_e, do_e, _, u_i, e_idx, j1_e in ex_ups:
                            if cost_sum + dc_e <= avail + 1e-6:
                                chosen_ups.append((u_i, e_idx, j1_e))
                                cost_sum += dc_e
                                gain_sum += do_e
                        if gain_sum > loss_d + 1e-15:
                            net_g = gain_sum - loss_d
                            if best_swap is None or net_g > best_swap[0] + 1e-15:
                                best_swap = (net_g, "dense_down_vs_ex_up", (d_i, j0 - 1, freed_d, chosen_ups, cost_sum))

                if best_swap is None:
                    break
                _, kind_s, payload_s = best_swap
                if kind_s == "up_only":
                    is_ex_u, idx_u, e_u, j1_u, dc_u = payload_s
                    if is_ex_u == 0:
                        d_picks[idx_u] = j1_u
                    else:
                        e_picks[idx_u][e_u] = j1_u
                    cur_bytes += dc_u
                elif kind_s == "up_vs_ex_down":
                    is_ex_u, idx_u, e_u, j1_u, dc_u, chosen_downs, freed_sum = payload_s
                    if is_ex_u == 0:
                        d_picks[idx_u] = j1_u
                    else:
                        e_picks[idx_u][e_u] = j1_u
                    for u_i, e_idx, ew1 in chosen_downs:
                        e_picks[u_i][e_idx] = ew1
                    cur_bytes = cur_bytes + dc_u - freed_sum
                else:
                    d_i, j1_d, freed_d, chosen_ups, cost_sum = payload_s
                    d_picks[d_i] = j1_d
                    for u_i, e_idx, j1_e in chosen_ups:
                        e_picks[u_i][e_idx] = j1_e
                    cur_bytes = cur_bytes - freed_d + cost_sum
                cur_bytes = _refill_residual(cur_bytes)

    dense_pos = {u.uid: int(d_picks[i]) for i, u in enumerate(dense_units)}
    expert_widths: dict[str, list[str]] = {}
    expert_meta: dict[str, dict[str, float]] = {}
    used_bytes = sum(float(dense_costs[i][d_picks[i]]) for i in range(len(dense_units)))
    total_obj = sum(float(dense_objs[i][d_picks[i]]) for i in range(len(dense_units)))

    rows_arr = np.arange(n_experts)
    for u_i, u in enumerate(expert_units):
        cands = exp_cands_list[u_i]
        ep = e_picks[u_i]
        ws_out = [cands[int(j)] for j in ep]
        u_bytes = float(exp_costs[u_i][rows_arr, ep].sum())
        u_dmg = float(exp_dmgs[u_i][rows_arr, ep].sum())
        u_r1 = float(exp_r1s[u_i][rows_arr, ep].sum())
        u_r8 = float(exp_r8s[u_i][rows_arr, ep].sum())
        u_obj = float(exp_objs[u_i][rows_arr, ep].sum())
        used_bytes += u_bytes
        total_obj += u_obj
        expert_widths[u.uid] = ws_out
        expert_meta[u.uid] = {
            "damage": u_dmg,
            "read_1u": u_r1,
            "read_8u": u_r8,
            "bytes": u_bytes,
        }

    if strict_cap and used_bytes > target_solve_bytes + 1e-6:
        raise ValueError(
            f"global per-expert allocator exceeded strict byte cap: {used_bytes:.1f} > {target_solve_bytes:.1f}"
        )

    # Exact Lagrangian dual lower bounds at lam_star >= 0 (weak duality certificate for proxy objective)
    min_b = sum(float(c.min()) for c in dense_costs) + sum(float(c.min(axis=1).sum()) for c in exp_costs)
    if min_b >= target_solve_bytes - 1e-6:
        lagrange_capped_lb = total_obj
        lagrange_uncapped_lb = total_obj
    else:
        lam_eval = max(0.0, float(lam_star))
        d_dual = sum(float((dense_objs[i] + lam_eval * dense_costs[i]).min()) for i in range(len(dense_units)))
        e_dual_uncapped = sum(
            float((exp_objs[u_i] + lam_eval * exp_costs[u_i]).min(axis=1).sum())
            for u_i in range(len(expert_units))
        )
        e_dual_capped = 0.0
        if layer_cap > 0:
            for lo_m, lc_m, k_c, tbl in zip(layer_objs, layer_costs, layer_caps, layer_tables):
                _, _, v_cap = _best_subset_for_layer(lo_m + lam_eval * lc_m, k_c, tbl)
                e_dual_capped += v_cap
        else:
            for u_i in range(len(expert_units)):
                ss = all_subsets[u_i]
                if len(ss) == 1:
                    sub_idx = np.asarray(ss[0], dtype=np.int64)
                    e_dual_capped += float((exp_objs[u_i][:, sub_idx] + lam_eval * exp_costs[u_i][:, sub_idx]).min(axis=1).sum())
                else:
                    _, picks_cap = _best_subset_for_unit(exp_objs[u_i], exp_costs[u_i], lam_eval, ss, all_sub_arrs[u_i])
                    e_dual_capped += float(
                        (exp_objs[u_i][rows_arr, picks_cap] + lam_eval * exp_costs[u_i][rows_arr, picks_cap]).sum()
                    )
        budget_ref = max(float(target_solve_bytes), float(used_bytes))
        lagrange_uncapped_lb = float(d_dual + e_dual_uncapped - lam_eval * budget_ref)
        lagrange_capped_lb = float(d_dual + e_dual_capped - lam_eval * budget_ref)

    expert_codes_by_layer = verify_expert_codes_per_layer(
        expert_widths, layer_cap, expert_units=expert_units,
    )
    expert_codes_by_layer = {
        l: sorted(cs, key=lambda w: float(w_bits[w]))
        for l, cs in sorted(expert_codes_by_layer.items())
    }
    if expert_safe_floor:
        for l, cs in expert_codes_by_layer.items():
            cands_l = exp_cands_list[layer_to_u_idxs[l][0]]
            idxs = [cands_l.index(w) for w in cs]
            if len(idxs) > layer_cap or (idxs and (idxs[-1] - idxs[0]) >= layer_cap):
                raise ValueError(
                    f"expert_safe_floor violated on layer {l}: codes {cs} are not inside a consecutive {layer_cap}-step window"
                )
            f_idx = safe_floor_by_layer.get(l, 0)
            if idxs and idxs[0] < f_idx:
                raise ValueError(
                    f"expert_safe_floor violated on layer {l}: lowest code {cs[0]!r} below safe floor {cands_l[f_idx]!r}"
                )
    expert_codes_per_layer_max = max((len(cs) for cs in expert_codes_by_layer.values()), default=0)

    # Mandatory post-check: verify Reserve Floor dominance across every dense unit and every routed expert!
    if floor_dense_widths:
        for d_i, u in enumerate(dense_units):
            if u.uid in floor_dense_widths:
                chosen_w = allowed[u.uid][int(dense_pos[u.uid])]
                fw = floor_dense_widths[u.uid]
                if float(w_bits[chosen_w]) < float(w_bits[fw]) - 1e-9:
                    raise ValueError(
                        f"reserve_floor violated on dense unit {u.uid}: chosen {chosen_w!r} < floor {fw!r}"
                    )
    if floor_expert_widths:
        for u in expert_units:
            if u.uid in floor_expert_widths:
                chosen_ws = expert_widths[u.uid]
                floor_ws = floor_expert_widths[u.uid]
                for e_i, (cw, fw) in enumerate(zip(chosen_ws, floor_ws)):
                    if float(w_bits[cw]) < float(w_bits[fw]) - 1e-9:
                        raise ValueError(
                            f"reserve_floor violated on {u.uid} expert {e_i}: chosen {cw!r} < floor {fw!r}"
                        )

    denom_obj = max(abs(float(total_obj)), 1e-18)
    solver_regret_pct = 100.0 * max(0.0, float(total_obj) - lagrange_capped_lb) / denom_obj
    cap_regret_pct = 100.0 * max(0.0, float(total_obj) - lagrange_uncapped_lb) / denom_obj

    return {
        "dense_pos": dense_pos,
        "expert_widths": expert_widths,
        "expert_meta": expert_meta,
        "used_bytes": used_bytes,
        "total_obj": total_obj,
        "s_q": float(s_q),
        "lagrange_lambda": float(lam_star),
        "lagrange_lower_bound": lagrange_capped_lb,
        "lagrange_uncapped_lower_bound": lagrange_uncapped_lb,
        "solver_regret_pct": solver_regret_pct,
        "cap_regret_pct": cap_regret_pct,
        "max_expert_codes_per_layer": layer_cap,
        "expert_safe_floor": bool(expert_safe_floor),
        "expert_codes_per_layer_max": expert_codes_per_layer_max,
        "expert_codes_by_layer": expert_codes_by_layer,
    }
