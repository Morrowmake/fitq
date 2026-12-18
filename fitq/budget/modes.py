# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 allocation resolution, blended per-expert Fisher scoring, and personalization helpers.

Behavior on FITQ 2.0-dev (frozen FITQ 1.0 behavior stays untouched):
  - Default: floored-frequency x equal-domain per-hit Fisher scoring with up to 3 distinct
    routed-expert codes per MoE layer (override via ``--max-expert-codes {0,1,2,3}``; passing ``1``
    enforces uniform routed experts per MoE layer while keeping cross-layer sensitivity allocation).
  - ``--personalize FILE``: boosts precision toward experts used by user-supplied logs/sessions/text
    on top of general calibration, bounded by a safe 2-step floor (default ``max_expert_codes=2``;
    override with ``--max-expert-codes 1|2|3|0``).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from fitq.budget.fisher_sens import (
    DEFAULT_EB_K0,
    DEFAULT_EXPERT_BETA,
    DEFAULT_REF_SPEC,
    DEFAULT_WITHIN_LAYER_MODE,
    FisherSensitivityError,
    shrink_expert_fisher_eb,
)

# Verified blended per-expert Fisher defaults for standard FITQ 2.0 allocation
BLENDED_FREQ_FLOOR: float = 0.75
BLENDED_FREQ_ALPHA: float = 0.25
BLENDED_FISHER_BETA: float = 0.5
BLENDED_EB_K0: float = DEFAULT_EB_K0
DEFAULT_PERSONAL_LAYER_WEIGHT: float = 0.5
CROSS_LAYER_SAFE_FLOOR_MAX_DROP_BITS: float = 0.5


def validate_personal_layer_weight(
    weight: float | None,
    *,
    error_cls: type[Exception] = ValueError,
) -> float:
    """Validate cross-layer personal sensitivity weight in ``[0.0, 1.0]`` (default ``0.5``)."""
    if weight is None:
        return DEFAULT_PERSONAL_LAYER_WEIGHT
    if isinstance(weight, bool):
        raise error_cls(f"--personal-layer-weight must be a finite number in [0.0, 1.0], got {weight!r}")
    try:
        val = float(weight)
    except (TypeError, ValueError):
        raise error_cls(f"--personal-layer-weight must be a finite number in [0.0, 1.0], got {weight!r}") from None
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise error_cls(f"--personal-layer-weight must be in [0.0, 1.0], got {weight!r}")
    return val


def safe_floor_index(
    cands: tuple[str, ...],
    gen_idx: int,
    w_bits: dict[str, float],
    *,
    max_drop_bits: float = CROSS_LAYER_SAFE_FLOOR_MAX_DROP_BITS,
    max_drop_steps: int = 1,
) -> int:
    """Return lowest allowed index ``j <= gen_idx`` within ``max_drop_steps`` and ``max_drop_bits`` of ``cands[gen_idx]``."""
    if not cands:
        return 0
    gi = max(0, min(len(cands) - 1, int(gen_idx)))
    min_bits = float(w_bits[cands[gi]]) - float(max_drop_bits) - 1e-9
    lo_idx = max(0, gi - max(0, int(max_drop_steps)))
    for j in range(lo_idx, gi + 1):
        if float(w_bits[cands[j]]) >= min_bits:
            return j
    return gi


def safe_floor_width_from_mean(
    cands: tuple[str, ...],
    mean_bits: float,
    w_bits: dict[str, float],
    *,
    max_drop_bits: float = CROSS_LAYER_SAFE_FLOOR_MAX_DROP_BITS,
) -> str:
    """Return lowest candidate code ``w`` with ``bits(w) >= mean_bits - max_drop_bits`` (and ``<= mean_bits`` for feasibility)."""
    if not cands:
        raise ValueError("cands must be non-empty")
    m_b = float(mean_bits)
    min_bits = m_b - float(max_drop_bits) - 1e-9
    idx = len(cands) - 1
    for j, w in enumerate(cands):
        if float(w_bits[w]) >= min_bits:
            idx = j
            break
    while idx > 0 and float(w_bits[cands[idx]]) > m_b + 1e-9:
        idx -= 1
    return cands[idx]


def apply_depth_multipliers(
    sens_curves: dict[str, dict[str, float]],
    units: list[Any],
    depth_mults: dict[int, float],
) -> dict[str, dict[str, float]]:
    """Apply precomputed general MoE depth-rebalance multipliers to expert units (preserving dense/expert mass ratio)."""
    if not depth_mults:
        return {uid: dict(row) for uid, row in sens_curves.items()}
    exp_layer_by_uid = {u.uid: int(u.layer) for u in units if getattr(u, "is_expert", False)}
    raw_exp_tot = 0.0
    adj_exp_tot = 0.0
    for uid, row in sens_curves.items():
        lay = exp_layer_by_uid.get(uid)
        if lay is None:
            continue
        m = float(depth_mults.get(lay, 1.0))
        u_sum = sum(max(0.0, float(wv)) for wv in row.values())
        raw_exp_tot += u_sum
        adj_exp_tot += u_sum * m
    renorm = (raw_exp_tot / adj_exp_tot) if (raw_exp_tot > 1e-18 and adj_exp_tot > 1e-18) else 1.0
    out: dict[str, dict[str, float]] = {}
    for uid, row in sens_curves.items():
        lay = exp_layer_by_uid.get(uid)
        if lay is not None:
            eff_m = float(depth_mults.get(lay, 1.0)) * renorm
            out[uid] = {wk: float(wv) * eff_m for wk, wv in row.items()}
        else:
            out[uid] = dict(row)
    return out


def compute_cross_layer_safe_floors(
    *,
    solve_units: list[Any],
    allowed: dict[str, tuple[str, ...]],
    gen_sens_curves: dict[str, dict[str, float]],
    proxy_q,
    sens_calib_scale: float,
    target_solve_bytes: float,
    target_bpw: float,
    strict_cap: bool,
    speed_weight: float,
    w_bits: dict[str, float],
    w_mse: dict[str, float],
    is_moe: bool,
    is_20: bool,
    n_experts: int,
    topk: int,
    eff_pe_allow_lowbit: bool,
    eff_solver_max_codes: int | None,
    eff_max_expert_codes: int | None,
    eff_expert_role_widths: tuple[str, ...] | None,
    cand_widths: tuple[str, ...],
    use_per_expert: bool,
    per_expert_global: bool,
    sensitivity_dir: Path,
    routed_energy: Any,
    expert_errors: dict[str, list[float]],
    is_fisher_sens: bool,
    eff_within_layer_mode: str,
    per_expert_beta: float,
    per_expert_combine: str,
    per_expert_max_weight: float,
    role_mse_by_kind: dict[str, dict[str, float]],
    lm_head_unit: Any,
    head_in_dp: bool,
    head_in_solver: bool,
    head_al: tuple[str, ...] | None,
    fmt: str,
    active_read_fn,
    load_route_counts_fn,
    compute_usage_fn,
    compute_pe_weights_fn,
    solve_dp_fn,
) -> tuple[dict[str, tuple[str, ...]], dict[int, str], str | None]:
    """Compute Pass-1 general-calibration baseline widths and enforce ``-0.5 bpw`` / 1-step cross-layer safe floors."""
    from fitq.budget.fisher_stage import load_expert_fisher_weights
    from fitq.budget.global_alloc import expert_kind_of_unit, solve_global_per_expert
    from fitq.budget.preset_helpers import price_lm_head_from_trunk

    def gen_base_q(u: Any, w: str) -> float:
        return gen_sens_curves[u.uid][w] if u.uid in gen_sens_curves else sens_calib_scale * proxy_q(u, w)

    floored_allowed: dict[str, tuple[str, ...]] = dict(allowed)
    layer_safe_floor_widths: dict[int, str] = {}
    head_floor_w: str | None = None

    gen_global_res: dict[str, Any] | None = None
    if use_per_expert and per_expert_global and n_experts > 1:
        gen_rc = load_route_counts_fn(sensitivity_dir)
        gen_usage: dict[int, tuple[list[float], list[float]]] = {}
        gen_p_true: dict[int, list[float]] = {}
        if gen_rc is not None:
            for u in solve_units:
                if u.is_expert and u.layer not in gen_usage:
                    ures = compute_usage_fn(
                        u.layer, n_experts, gen_rc, combine=per_expert_combine, max_weight=per_expert_max_weight,
                    )
                    if ures is not None:
                        gen_usage[u.layer] = ures
                        gen_p_true[u.layer] = ures[1]
        gen_k_cap = 1 if eff_max_expert_codes == 1 else (3 if is_20 else None)
        gen_ef_w = (
            load_expert_fisher_weights(sensitivity_dir, n_experts, beta=per_expert_beta, scoring_mode="blended")
            if (is_fisher_sens and eff_within_layer_mode == "direct_fisher" and gen_k_cap != 1)
            else None
        )
        gen_exp_w: dict[str, list[float]] = {}
        for u in solve_units:
            if not u.is_expert:
                continue
            if u.layer not in gen_p_true:
                gen_p_true[u.layer] = [1.0 / float(n_experts)] * n_experts
            if gen_k_cap == 1:
                gen_exp_w[u.uid] = [1.0] * n_experts
                continue
            ek_u = expert_kind_of_unit(u)
            ef_vec = gen_ef_w.get(ek_u, {}).get(int(u.layer)) if gen_ef_w else None
            if ef_vec is not None and len(ef_vec) == n_experts:
                gen_exp_w[u.uid] = ef_vec
                continue
            if gen_rc is not None:
                w_res = compute_pe_weights_fn(
                    u, n_experts, gen_rc,
                    expert_err_vec=expert_errors.get(u.uid), routed_energy=routed_energy,
                    combine=per_expert_combine, max_weight=per_expert_max_weight,
                    beta=per_expert_beta, usage_res=gen_usage.get(u.layer),
                )
                if w_res is not None:
                    gen_exp_w[u.uid] = w_res[0]
                    continue
            gen_exp_w[u.uid] = [1.0] * n_experts

        def _gen_read(u: Any, w: str, n_u: int) -> float:
            return active_read_fn(u, w, n_u, topk, n_experts, p_true=gen_p_true.get(u.layer))

        if gen_exp_w:
            gen_global_res = solve_global_per_expert(
                solve_units=solve_units, allowed=allowed, base_q=gen_base_q, active_read_fn=_gen_read,
                n_experts=n_experts, topk=topk, expert_weights_by_uid=gen_exp_w, p_true_by_layer=gen_p_true,
                role_mse_by_kind=role_mse_by_kind, target_solve_bytes=target_solve_bytes, target_bpw=target_bpw,
                strict_cap=strict_cap, speed_weight=speed_weight, allow_lowbit=eff_pe_allow_lowbit,
                max_codes=eff_solver_max_codes, max_expert_codes_per_layer=gen_k_cap,
                expert_safe_floor=False, allowed_expert_widths=eff_expert_role_widths,
                cand_widths=cand_widths, fmt=fmt, width_bits=w_bits, width_mse=w_mse,
            )

    if gen_global_res is not None:
        d_pos = gen_global_res["dense_pos"]
        e_ws = gen_global_res["expert_widths"]
        floor_bits_all = 0.5 if is_20 else (2.0 if eff_pe_allow_lowbit else 3.0)
        max_bits_all = 8.0 if is_20 else 6.0
        exp_cands = tuple(
            w for w in cand_widths
            if floor_bits_all - 1e-9 <= float(w_bits[w]) <= max_bits_all + 1e-9
            and (eff_expert_role_widths is None or w in eff_expert_role_widths)
        )
        by_layer_units: dict[int, list[Any]] = {}
        for u in solve_units:
            if u.uid in d_pos:
                al_u = allowed[u.uid]
                f_idx = safe_floor_index(al_u, d_pos[u.uid], w_bits)
                floored_allowed[u.uid] = al_u[f_idx:]
            elif u.is_expert and u.uid in e_ws:
                by_layer_units.setdefault(int(u.layer), []).append(u)
        for lay, l_units in sorted(by_layer_units.items()):
            tot_n = 0.0
            tot_b = 0.0
            for u in l_units:
                ws_u = e_ws[u.uid]
                mean_u = sum(float(w_bits[w]) for w in ws_u) / float(len(ws_u))
                tot_n += float(u.numel)
                tot_b += float(u.numel) * mean_u
            lay_mean = tot_b / max(tot_n, 1.0)
            cands_l = exp_cands if exp_cands else allowed[l_units[0].uid]
            fw = safe_floor_width_from_mean(cands_l, lay_mean, w_bits)
            layer_safe_floor_widths[lay] = fw
            fw_bits = float(w_bits[fw])
            for u in l_units:
                al_u = tuple(w for w in allowed[u.uid] if float(w_bits[w]) >= fw_bits - 1e-9)
                floored_allowed[u.uid] = al_u if al_u else (allowed[u.uid][-1],)
        if not head_in_dp and is_20 and head_in_solver and lm_head_unit is not None and head_al:
            w_h_gen, _ = price_lm_head_from_trunk(
                lm_head_unit=lm_head_unit, head_allowed=head_al, solve_units=solve_units,
                allowed=allowed, pos=d_pos, raw_q=gen_base_q, base_q=gen_base_q,
                global_pe_res=gen_global_res, speed_weight=speed_weight,
            )
            if w_h_gen in head_al:
                head_floor_w = head_al[safe_floor_index(head_al, head_al.index(w_h_gen), w_bits)]
        return floored_allowed, layer_safe_floor_widths, head_floor_w

    op_w = {u.uid: min(allowed[u.uid], key=lambda w: abs(float(w_bits[w]) - float(target_bpw))) for u in solve_units}
    s_q = sum(gen_base_q(u, op_w[u.uid]) for u in solve_units) or 1.0
    s_r1 = sum(active_read_fn(u, op_w[u.uid], 1, topk, n_experts) for u in solve_units) or 1.0
    s_r8 = sum(active_read_fn(u, op_w[u.uid], 8, topk, n_experts) for u in solve_units) or 1.0

    def _gen_cost(u: Any, w: str) -> float:
        qn = gen_base_q(u, w) / s_q
        if speed_weight <= 0.0:
            return qn
        rn = 0.5 * (active_read_fn(u, w, 1, topk, n_experts) / s_r1) + 0.5 * (active_read_fn(u, w, 8, topk, n_experts) / s_r8)
        return (1.0 - speed_weight) * qn + speed_weight * rn

    gen_pos, _ = solve_dp_fn(solve_units, allowed, _gen_cost, target_solve_bytes, strict_cap=strict_cap)
    if eff_max_expert_codes == 1 and is_moe and not use_per_expert:
        by_l_ex: dict[int, list[Any]] = {}
        for u in solve_units:
            if u.is_expert:
                by_l_ex.setdefault(int(u.layer), []).append(u)
        for _l, l_units in by_l_ex.items():
            if len(l_units) > 1:
                ws_l = [allowed[u.uid][gen_pos[u.uid]] for u in l_units]
                if len(set(ws_l)) > 1:
                    w_min = min(ws_l, key=lambda wk: float(w_bits[wk]))
                    for u in l_units:
                        if w_min in allowed[u.uid]:
                            gen_pos[u.uid] = allowed[u.uid].index(w_min)
    for u in solve_units:
        al_u = allowed[u.uid]
        f_idx = safe_floor_index(al_u, gen_pos[u.uid], w_bits)
        floored_allowed[u.uid] = al_u[f_idx:]
    if not head_in_dp and is_20 and head_in_solver and lm_head_unit is not None and head_al:
        w_h_gen, _ = price_lm_head_from_trunk(
            lm_head_unit=lm_head_unit, head_allowed=head_al, solve_units=solve_units,
            allowed=allowed, pos=gen_pos, raw_q=gen_base_q, base_q=gen_base_q,
            global_pe_res=None, speed_weight=speed_weight,
        )
        if w_h_gen in head_al:
            head_floor_w = head_al[safe_floor_index(head_al, head_al.index(w_h_gen), w_bits)]
    return floored_allowed, layer_safe_floor_widths, head_floor_w


def resolve_alloc_mode(
    personalize: str | Path | None = None,
    *,
    fitq_fmt: str = "2.0-dev",
    max_expert_codes_per_layer: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Validate and resolve ``--personalize`` and ``--max-expert-codes`` without silent fallbacks."""
    p_raw = None if (personalize is None or str(personalize).strip() == "") else str(personalize).strip()

    if fitq_fmt == "1.0":
        if p_raw is not None:
            raise error_cls("--personalize requires --format 2.0-dev (frozen FITQ 1.0 behavior is unchanged)")
        return {
            "personalize": None,
            "max_expert_codes_per_layer": max_expert_codes_per_layer,
            "expert_safe_floor": False,
            "expert_fisher_scoring": "usage_weighted",
        }

    eff_mec = max_expert_codes_per_layer
    if eff_mec is not None and (isinstance(eff_mec, bool) or int(eff_mec) not in (0, 1, 2, 3)):
        raise error_cls(f"--max-expert-codes must be one of 0, 1, 2, 3, got {max_expert_codes_per_layer!r}")
    eff_mec_i = int(eff_mec) if eff_mec is not None else None

    if p_raw is not None:
        if eff_mec_i is None:
            eff_mec_i = 2
            safe_floor = True
            scoring = "usage_weighted"
        elif eff_mec_i in (2, 3):
            safe_floor = True
            scoring = "usage_weighted"
        elif eff_mec_i == 1:
            safe_floor = False
            scoring = "uniform"
        else:
            safe_floor = False
            scoring = "usage_weighted"
    else:
        safe_floor = False
        scoring = "uniform" if eff_mec_i == 1 else "blended"

    return {
        "personalize": p_raw,
        "max_expert_codes_per_layer": eff_mec_i,
        "expert_safe_floor": safe_floor,
        "expert_fisher_scoring": scoring,
    }


def resolve_automap_mode_state(
    *,
    is_20: bool,
    is_moe: bool,
    max_expert_codes_per_layer: int | None,
    expert_safe_floor: bool,
    has_personal_data: bool = False,
    error_cls: type[Exception] = ValueError,
) -> tuple[int | None, bool, str]:
    """Resolve ``(eff_max_expert_codes, eff_safe_floor, scoring_mode)`` for ``automap.generate``."""
    if max_expert_codes_per_layer is not None and (
        isinstance(max_expert_codes_per_layer, bool) or int(max_expert_codes_per_layer) not in (0, 1, 2, 3)
    ):
        raise error_cls(f"--max-expert-codes must be one of 0, 1, 2, 3, got {max_expert_codes_per_layer!r}")
    mec_in = int(max_expert_codes_per_layer) if max_expert_codes_per_layer is not None else None

    if not is_20:
        return mec_in, bool(expert_safe_floor), "usage_weighted"

    if has_personal_data:
        if mec_in is None:
            return (2 if is_moe else None), bool(is_moe), "usage_weighted"
        if mec_in == 1:
            return (1 if is_moe else None), False, "uniform"
        if mec_in in (2, 3):
            return (mec_in if is_moe else None), bool(is_moe), "usage_weighted"
        return (mec_in if is_moe else None), False, "usage_weighted"

    eff_mec = (mec_in if mec_in is not None else 3) if is_moe else None
    if eff_mec == 1:
        return eff_mec, False, "uniform"
    return eff_mec, bool(expert_safe_floor and eff_mec in (2, 3)), "blended"


def blend_personal_sens_curves(
    base_curves: dict[str, dict[str, float]],
    pers_curves: dict[str, dict[str, float]] | None,
    *,
    weight: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Scale-normalized blend of general and personal cross-layer unit sensitivity curves."""
    if not pers_curves:
        return base_curves
    w = max(0.0, min(1.0, float(weight)))
    common = [uid for uid in base_curves if uid in pers_curves]
    if not common:
        return base_curves
    base_tot = sum(sum(max(0.0, float(v)) for v in base_curves[uid].values()) for uid in common)
    pers_tot = sum(sum(max(0.0, float(v)) for v in pers_curves[uid].values()) for uid in common)
    if base_tot <= 1e-18 or pers_tot <= 1e-18:
        return base_curves
    scale = base_tot / pers_tot
    out: dict[str, dict[str, float]] = {}
    for uid, row in base_curves.items():
        p_row = pers_curves.get(uid)
        if not p_row:
            out[uid] = dict(row)
            continue
        out[uid] = {
            k: ((1.0 - w) * float(v) + w * float(p_row[k]) * scale) if k in p_row else float(v)
            for k, v in row.items()
        }
    return out


def compute_blended_expert_weights(
    fisher_by_domain: dict[str, np.ndarray | list[float]],
    hits_by_domain: dict[str, np.ndarray | list[int] | list[float]],
    *,
    n_experts: int,
    k0: float = BLENDED_EB_K0,
    freq_floor: float = BLENDED_FREQ_FLOOR,
    freq_alpha: float = BLENDED_FREQ_ALPHA,
    fisher_beta: float = BLENDED_FISHER_BETA,
) -> np.ndarray:
    """Compute floored-frequency x equal-domain per-hit Fisher per-expert importance weights (mean 1.0).

    Formula:
      1. For each active domain ``d`` (``sum(H_{d,e}) > 0``):
         - ``r_{d,e} = F_{d,e} / H_{d,e}`` on active experts (``H_{d,e} > 0``), ``0`` otherwise.
         - Inner Empirical-Bayes shrinkage with ``k_in = k0 / D`` toward the domain's active-expert mean:
           ``r_eb_{d,e} = (H_{d,e} * r_{d,e} + k_in * mean(r_{d, active})) / (H_{d,e} + k_in)``.
         - Normalize ``r_eb_d`` to mean ``1.0`` inside ``(domain, layer)``.
      2. Equal-domain mean across active domains: ``f_eq_e = mean_d(r_norm_{d,e})``.
      3. Outer Empirical-Bayes shrinkage with ``k0 = 64`` using total hits ``H_tot_e = sum_d H_{d,e}``:
         ``f_eb_e = (H_tot_e * f_eq_e + k0 * mean(f_eq[H_tot > 0])) / (H_tot_e + k0)``.
      4. Floored frequency factor:
         ``hits_norm_e = H_tot_e / mean(H_tot)``
         ``w_e = max(hits_norm_e, 0.75)^0.25 * (f_eb_e)^0.5``, normalized to mean ``1.0``.
    """
    n_e = int(n_experts)
    if n_e <= 0:
        raise FisherSensitivityError(f"n_experts must be > 0, got {n_experts!r}")

    active_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    tot_hits = np.zeros(n_e, dtype=np.float64)

    for dom in sorted(hits_by_domain.keys()):
        h_raw = hits_by_domain.get(dom)
        if h_raw is None:
            continue
        h_arr = np.maximum(0.0, np.asarray(h_raw, dtype=np.float64))
        if h_arr.shape != (n_e,) or not np.all(np.isfinite(h_arr)):
            raise FisherSensitivityError(f"invalid hits vector for domain {dom!r}: shape {h_arr.shape}")
        tot_hits += h_arr
        f_raw = fisher_by_domain.get(dom)
        if f_raw is None or float(h_arr.sum()) <= 0.0:
            continue
        f_arr = np.maximum(0.0, np.asarray(f_raw, dtype=np.float64))
        if f_arr.shape != (n_e,) or not np.all(np.isfinite(f_arr)):
            raise FisherSensitivityError(f"invalid fisher vector for domain {dom!r}: shape {f_arr.shape}")
        active_pairs.append((f_arr, h_arr))

    if not active_pairs:
        return np.ones(n_e, dtype=np.float64)

    k0_f = max(0.0, float(k0))
    k_in = k0_f / float(len(active_pairs))
    per_dom_norm: list[np.ndarray] = []

    for f_arr, h_arr in active_pairs:
        act = h_arr > 0.0
        r_e = np.where(act, f_arr / np.maximum(h_arr, 1e-12), 0.0)
        eb_d, _ = shrink_expert_fisher_eb(r_e, h_arr, k0=k_in)
        mu_d = float(eb_d.mean())
        if mu_d > 1e-18:
            per_dom_norm.append(eb_d / mu_d)

    if not per_dom_norm:
        return np.ones(n_e, dtype=np.float64)

    f_eq = np.mean(per_dom_norm, axis=0)
    f_eb, _ = shrink_expert_fisher_eb(f_eq, tot_hits, k0=k0_f)

    h_mean = float(tot_hits.mean())
    h_norm = (tot_hits / h_mean) if h_mean > 1e-12 else np.ones(n_e, dtype=np.float64)
    w_raw = (np.maximum(h_norm, float(freq_floor)) ** float(freq_alpha)) * (
        np.maximum(f_eb, 0.0) ** float(fisher_beta)
    )
    w_mean = float(w_raw.mean())
    if not math.isfinite(w_mean) or w_mean <= 1e-18:
        return np.ones(n_e, dtype=np.float64)
    return w_raw / w_mean


def _hash_file_into(h: "hashlib._Hash", fp: Path) -> None:
    with open(fp, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)


def hash_personal_data_source(
    path: str | Path,
    *,
    error_cls: type[Exception] = ValueError,
) -> tuple[str, bool]:
    """Validate ``--personalize`` path and return ``(content_sha256, is_prebuilt_calib_dir)``.

    Supports prebuilt ``tokens.pt`` + ``manifest.json`` directories, standard ``.jsonl``/``.txt``
    files or directories, and native coding-agent session files/directories (Claude, Codex,
    Antigravity, Pi, OhMyPi, OpenCode).
    """
    from fitq.text import ingest as text_ingest
    from fitq.text import sessions as text_sessions

    p = Path(path).expanduser()
    if not p.exists():
        raise error_cls(f"--personalize {path}: file or directory not found")

    h = hashlib.sha256()
    if text_ingest.is_prebuilt_calib_dir(p):
        h.update(b"prebuilt_calib_dir\0")
        for fname in ("manifest.json", "tokens.pt"):
            fp = p / fname
            h.update(fname.encode("utf-8") + b"\0")
            _hash_file_into(h, fp)
        return h.hexdigest(), True

    if text_sessions.is_native_session_path(p):
        native_files = text_sessions.iter_hashable_files_for_native_path(p)
        if not native_files:
            raise error_cls(f"--personalize {p}: native session path contains no readable session files")
        h.update(b"native_sessions\0")
        base = p if p.is_dir() else p.parent
        for fp in native_files:
            try:
                rel = str(fp.relative_to(base))
            except ValueError:
                rel = fp.name
            h.update(rel.encode("utf-8") + b"\0")
            _hash_file_into(h, fp)
        return h.hexdigest(), False

    if p.is_file():
        if text_ingest._text_file_kind(p) is None:
            raise error_cls(
                f"--personalize {p}: unsupported file extension {p.suffix!r} "
                "(expected .jsonl, .jsonl.gz, .txt, .txt.gz, or a native coding-agent session file)"
            )
        h.update(b"file\0" + p.name.encode("utf-8") + b"\0")
        _hash_file_into(h, p)
        return h.hexdigest(), False

    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file() and text_ingest._text_file_kind(f) is not None)
        if not files:
            raise error_cls(
                f"--personalize {p}: directory contains no .jsonl/.jsonl.gz, .txt/.txt.gz, "
                "native coding-agent session files, or prebuilt tokens.pt + manifest.json calibration directory"
            )
        h.update(b"dir\0")
        for fp in files:
            rel = str(fp.relative_to(p))
            h.update(rel.encode("utf-8") + b"\0")
            _hash_file_into(h, fp)
        return h.hexdigest(), False

    raise error_cls(f"--personalize {path}: expected a file or directory")


validate_personal_data_path = hash_personal_data_source


def build_personal_calibration_stages(
    *,
    personal_data: str | Path,
    is_prebuilt: bool,
    model_dir: Path,
    work_dir: Path,
    stage_device: str,
    gpus: list[str],
    quality: str = "standard",
    opts: dict[str, Any],
    offload_argv: list[str],
    eff_seq_len: int,
    eff_calib_rows: int,
    pack_mode: str,
    no_stitch: bool,
    trust_remote_code: bool,
    seed_explicit: bool,
    seed_val: int,
    max_host_ram_bytes: int | None,
    fitq_fmt: str,
    ref_spec: str = DEFAULT_REF_SPEC,
    within_layer_mode: str = DEFAULT_WITHIN_LAYER_MODE,
    eb_k0: float = DEFAULT_EB_K0,
    uses_looped_hybrid: bool = False,
) -> tuple[list[dict[str, Any]], Path]:
    """Build ``ingest_personal`` (when raw text) + ``sensitivity_personal`` (1-GPU or multi-GPU shard-merge) stages."""
    import json
    from fitq.budget.fisher_stage import DEFAULT_LOOPED_HYBRID_DEPTH_BETA, fisher_rows_probes

    stages: list[dict[str, Any]] = []
    if is_prebuilt:
        personal_text_dir = Path(personal_data)
    else:
        personal_text_dir = work_dir / "personal_calib"
        ingest_cfg = {
            "specs": [str(personal_data)],
            "model": str(model_dir),
            "out": str(personal_text_dir),
            "rows": int(eff_calib_rows),
            "extra_coverage_rows": 0,
            "seq_len": int(eff_seq_len),
            "domain_weights": None,
            "pack_mode": str(pack_mode),
            "no_stitch": bool(no_stitch),
            "pad_coverage_from_default": False,
            "trust_remote_code": bool(trust_remote_code),
        }
        stages.append({
            "name": "ingest_personal",
            "module": "fitq.text.ingest",
            "argv": ["--json-config", json.dumps(ingest_cfg, sort_keys=True)],
            "config": ingest_cfg,
        })

    pers_sens_dir = work_dir / "sensitivity_personal"
    max_rows, n_probes = fisher_rows_probes(quality)

    def _pfisher_cmd(out_p: Path, dev_s: str, extra: list[str] | None = None) -> list[str]:
        cmd = [
            "--model", str(model_dir),
            "--text", str(personal_text_dir),
            "--out", str(out_p),
            "--device", dev_s,
            "--format", fitq_fmt,
            "--max-rows", str(max_rows),
            "--max-tokens", str(int(eff_seq_len)),
            "--probes", str(n_probes),
            "--ref-spec", str(ref_spec),
            "--within-layer-mode", str(within_layer_mode),
            "--eb-k0", f"{float(eb_k0):g}",
        ]
        if uses_looped_hybrid:
            cmd += [
                "--qbg-rows", "16",
                "--qbg-max-tokens", str(min(1024, int(eff_seq_len))),
                "--depth-rebalance-beta", f"{DEFAULT_LOOPED_HYBRID_DEPTH_BETA:g}",
            ]
        if seed_explicit:
            cmd += ["--seed", str(seed_val)]
        if max_host_ram_bytes is not None:
            cmd += ["--max-host-ram", str(max_host_ram_bytes)]
        if opts.get("single_node"):
            cmd.append("--single-node")
        if opts.get("model_settings"):
            cmd += ["--model-settings", str(opts["model_settings"])]
        if extra:
            cmd += list(extra)
        return cmd + list(offload_argv)

    psens_stage: dict[str, Any] = {
        "name": "sensitivity_personal",
        "module": "fitq.budget.looped_hybrid_sens" if uses_looped_hybrid else "fitq.budget.fisher_sens",
        "argv": _pfisher_cmd(pers_sens_dir, stage_device),
    }
    if len(gpus) > 1:
        n_g = len(gpus)
        shard_specs, shard_dirs = [], []
        for idx_g, gid in enumerate(gpus):
            sdir = pers_sens_dir / f"shard_{idx_g}"
            shard_dirs.append(str(sdir))
            shard_specs.append({
                "gpu": gid,
                "out": str(sdir),
                "shard": f"{idx_g}/{n_g}",
                "argv": _pfisher_cmd(sdir, "cuda:0", ["--shard", f"{idx_g}/{n_g}"]),
            })
        psens_stage["multi_gpu"] = {
            "mode": "shard_merge",
            "gpus": list(gpus),
            "shards": shard_specs,
            "merge_argv": ["--merge", *shard_dirs, "--out", str(pers_sens_dir)],
        }
    stages.append(psens_stage)
    return stages, pers_sens_dir


def build_all_sensitivity_stages(
    *,
    uses_fisher_sens: bool,
    uses_looped_hybrid: bool,
    uses_smart_moe: bool,
    runs_auto_sensitivity: bool,
    personal_data: str | Path | None,
    personal_is_prebuilt: bool,
    model_dir: Path,
    effective_text_dir: Path,
    work_dir: Path,
    effective_width_map: str | None,
    stage_device: str,
    gpus: list[str],
    quality: str = "standard",
    opts: dict[str, Any],
    offload_argv: list[str],
    eff_seq_len: int,
    eff_calib_rows: int,
    eff_base_rows: int,
    pack_mode: str,
    no_stitch: bool,
    trust_remote_code: bool,
    eff_probe_pair: str,
    seed_explicit: bool,
    seed_val: int,
    max_host_ram_bytes: int | None,
    starts: int,
    sens_max_tokens_arg: str,
    stream_wave_size: str,
    clean_shard: str,
    per_expert_opt: bool | None,
    eff_allow_lowbit: bool,
    fitq_fmt: str,
) -> tuple[list[dict[str, Any]], str | None]:
    """Assemble general sensitivity + optional personal-calibration + ``plan_map`` stages."""
    import json
    from fitq.budget.fisher_stage import (
        build_fisher_sensitivity_stages,
        build_legacy_sensitivity_stages,
        build_looped_hybrid_sensitivity_stages,
    )
    from fitq.budget.preset_helpers import build_smart_moe_stages

    personal_stages: list[dict[str, Any]] = []
    pers_sens_dir: Path | None = None
    if personal_data is not None:
        personal_stages, pers_sens_dir = build_personal_calibration_stages(
            personal_data=personal_data, is_prebuilt=personal_is_prebuilt,
            model_dir=model_dir, work_dir=work_dir, stage_device=stage_device, gpus=gpus,
            quality=quality, opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
            eff_calib_rows=eff_calib_rows, pack_mode=pack_mode, no_stitch=no_stitch,
            trust_remote_code=trust_remote_code, seed_explicit=seed_explicit, seed_val=seed_val,
            max_host_ram_bytes=max_host_ram_bytes, fitq_fmt=fitq_fmt,
            uses_looped_hybrid=uses_looped_hybrid,
        )

    base_stages: list[dict[str, Any]] = []
    eff_wm = effective_width_map
    if uses_looped_hybrid:
        base_stages, eff_wm = build_looped_hybrid_sensitivity_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus,
            quality=quality, opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
            seed_explicit=seed_explicit, seed_val=seed_val, max_host_ram_bytes=max_host_ram_bytes,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=eff_allow_lowbit, fitq_fmt=fitq_fmt,
            personal_sensitivity_dir=pers_sens_dir,
        )
    elif uses_fisher_sens:
        base_stages, eff_wm = build_fisher_sensitivity_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus,
            quality=quality, opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
            seed_explicit=seed_explicit, seed_val=seed_val, max_host_ram_bytes=max_host_ram_bytes,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=eff_allow_lowbit, fitq_fmt=fitq_fmt,
            personal_sensitivity_dir=pers_sens_dir,
        )
    elif uses_smart_moe:
        base_stages, eff_wm = build_smart_moe_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus, opts=opts,
            offload_argv=offload_argv, eff_base_rows=eff_base_rows, eff_seq_len=eff_seq_len,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=eff_allow_lowbit, fitq_fmt=fitq_fmt,
        )
        if pers_sens_dir is not None and base_stages and base_stages[-1].get("name") == "plan_map":
            base_stages[-1]["config"]["personal_sensitivity_dir"] = str(pers_sens_dir)
            base_stages[-1]["argv"] = ["--json-config", json.dumps(base_stages[-1]["config"], sort_keys=True)]
    elif runs_auto_sensitivity:
        base_stages, eff_wm = build_legacy_sensitivity_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus,
            quality=quality, opts=opts, offload_argv=offload_argv, eff_probe_pair=eff_probe_pair,
            seed_explicit=seed_explicit, seed_val=seed_val, fitq_fmt=fitq_fmt, starts=starts,
            sens_max_tokens_arg=sens_max_tokens_arg, stream_wave_size=stream_wave_size,
            max_host_ram_bytes=max_host_ram_bytes, clean_shard=clean_shard,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=eff_allow_lowbit,
            personal_sensitivity_dir=pers_sens_dir,
        )

    if not personal_stages or pers_sens_dir is None:
        return base_stages, eff_wm
    if base_stages and base_stages[-1].get("name") == "plan_map":
        return [*base_stages[:-1], *personal_stages, base_stages[-1]], eff_wm

    plan_map_out = Path(eff_wm) if eff_wm else (work_dir / "auto_width_map.json")
    has_sens = opts.get("sensitivity") is not None
    pm_opts = dict(opts)
    if not any(pm_opts.get(k) is not None for k in ("vram_gib", "target_gb", "bpw", "bits")) and not pm_opts.get("role_widths"):
        pm_opts["bpw"] = 4.0
    pm_cfg = {
        **pm_opts,
        "model": str(model_dir),
        "out_map": str(plan_map_out),
        "out_result": str(work_dir / "plan_map_result.json"),
        "sensitivity_dir": str(opts["sensitivity"]) if has_sens else str(pers_sens_dir),
        "personal_sensitivity_dir": str(pers_sens_dir),
        "per_expert": per_expert_opt,
        "allow_lowbit": bool(eff_allow_lowbit),
        "fitq_format": fitq_fmt,
    }
    if not has_sens:
        pm_cfg["smart_moe"] = True
    pm_cfg.pop("alloc", None)
    pm_stage = {
        "name": "plan_map",
        "module": "fitq.budget.automap",
        "argv": ["--json-config", json.dumps(pm_cfg, sort_keys=True)],
        "config": pm_cfg,
    }
    return [*base_stages, *personal_stages, pm_stage], str(plan_map_out)
