# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 allocation resolution, blended per-expert Fisher scoring, and Unified Convex personalization.

Behavior on FITQ 2.0:
  - Default: floored-frequency x equal-domain per-hit Fisher scoring with up to 3 distinct
    routed-expert codes per MoE layer (override via ``--max-expert-codes {0,1,2,3}``; passing ``1``
    enforces uniform routed experts per MoE layer while keeping cross-layer sensitivity allocation).
  - ``--personalize FILE``: Unified Convex objective ``(1 - gamma) * F_gen + gamma * F_pers``
    (default ``gamma = 0.85``, per-expert ``beta = 0.25``, ``max_expert_codes = 3`` on MoE;
    override with ``--max-expert-codes 1|2|3|0`` or ``--personal-layer-weight``). Works identically
    across Dense, MoE, and Looped MoE architectures with zero artificial safe-floor hacks.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from fitq.budget.fisher_math import (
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
DEFAULT_PERSONAL_LAYER_WEIGHT: float = 0.85
DEFAULT_PERSONAL_WEIGHT: float = DEFAULT_PERSONAL_LAYER_WEIGHT
DEFAULT_PERSONAL_EXPERT_BETA: float = 0.25
DEFAULT_PERSONAL_RESERVE_TOL_PCT: float = 15.0
DEFAULT_PERSONAL_HESSIAN_BLEND_FRAC: float = 0.25
DEFAULT_PERSONAL_MIN_FULL_ROWS: int = 32
DEFAULT_PERSONAL_PRIOR_ROWS: float = 8.0
DEFAULT_PERSONAL_MIN_FULL_TOKENS: int = 32768
DEFAULT_PERSONAL_PRIOR_TOKENS: float = 8192.0


def effective_personal_gamma(
    requested_gamma: float,
    pers_sensitivity_dir: Path | str | None,
    *,
    min_full_rows: int = DEFAULT_PERSONAL_MIN_FULL_ROWS,
    prior_rows: float = DEFAULT_PERSONAL_PRIOR_ROWS,
    min_full_tokens: int = DEFAULT_PERSONAL_MIN_FULL_TOKENS,
    prior_tokens: float = DEFAULT_PERSONAL_PRIOR_TOKENS,
) -> tuple[float, dict[str, Any]]:
    """Apply evidence-dependent reliability shrinkage to ``gamma`` on tiny personal corpora.

    Full requested ``gamma`` is preserved whenever the personal calibration has ``>= 32`` rows and
    ``>= 32,768`` scored tokens (or when synthetic test fixtures omit sample-size metadata).
    Explicitly refuses personal sensitivity tables with ``0`` scored tokens.
    """
    g_req = max(0.0, min(1.0, float(requested_gamma)))
    meta: dict[str, Any] = {
        "gamma_requested": g_req,
        "gamma_effective": g_req,
        "reliability": 1.0,
        "rows": None,
        "distinct_sessions": None,
        "scored_tokens": None,
    }
    if g_req <= 0.0 or pers_sensitivity_dir is None:
        return g_req, meta
    from fitq.budget.automap import _iter_sens_docs

    n_rows: int | None = None
    n_sessions: int | None = None
    tot_toks: int | None = None
    for _fp, doc in _iter_sens_docs(pers_sensitivity_dir):
        if isinstance(doc.get("rows"), (int, float)) and not isinstance(doc.get("rows"), bool):
            n_rows = int(doc["rows"])
        for sk in ("distinct_sessions", "base_distinct_sessions"):
            if isinstance(doc.get(sk), (int, float)) and not isinstance(doc.get(sk), bool):
                n_sessions = int(doc[sk])
                break
        dst = doc.get("domain_scored_tokens")
        if isinstance(dst, dict) and dst:
            tok_sum = 0
            for v in dst.values():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    tok_sum += int(v)
            tot_toks = tok_sum
        if n_rows is not None or tot_toks is not None or n_sessions is not None:
            break

    meta["rows"] = n_rows
    meta["distinct_sessions"] = n_sessions
    meta["scored_tokens"] = tot_toks
    if tot_toks is not None and tot_toks <= 0:
        raise FisherSensitivityError(
            f"personal sensitivity directory {pers_sensitivity_dir} has 0 scored tokens; "
            "cannot personalize on empty or fully masked personal calibration data"
        )

    rel = 1.0
    eff_units = n_sessions if n_sessions is not None else n_rows
    if eff_units is not None and eff_units < int(min_full_rows):
        if eff_units <= 0:
            raise FisherSensitivityError(
                f"personal sensitivity directory {pers_sensitivity_dir} has {eff_units} independent sessions/rows"
            )
        norm_r = float(min_full_rows) / (float(min_full_rows) + float(prior_rows))
        rel = min(rel, (float(eff_units) / (float(eff_units) + float(prior_rows))) / norm_r)
    if tot_toks is not None and tot_toks < int(min_full_tokens):
        norm_t = float(min_full_tokens) / (float(min_full_tokens) + float(prior_tokens))
        rel = min(rel, (float(tot_toks) / (float(tot_toks) + float(prior_tokens))) / norm_t)

    rel = max(0.0, min(1.0, float(rel)))
    g_eff = g_req * rel
    meta["reliability"] = round(rel, 6)
    meta["gamma_effective"] = round(g_eff, 6)
    return g_eff, meta


def validate_personal_layer_weight(
    weight: float | None,
    *,
    error_cls: type[Exception] = ValueError,
) -> float:
    """Validate Unified Convex personalization weight ``gamma`` in ``[0.0, 1.0]`` (default ``0.85``)."""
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


def _unit_ref_mass(curve: dict[str, float] | None) -> float:
    if not curve:
        return 1.0
    for key in ("fq3", "3", "fq4", "4"):
        if key in curve:
            return max(0.0, float(curve[key]))
    vals = [max(0.0, float(v)) for v in curve.values()]
    return (sum(vals) / float(len(vals))) if vals else 1.0


def compute_convex_personal_expert_weights(
    *,
    gen_sensitivity_dir: Path | str | None,
    pers_sensitivity_dir: Path | str | None,
    gen_sens_curves: dict[str, dict[str, float]] | None,
    pers_sens_curves: dict[str, dict[str, float]] | None,
    units: list[Any],
    n_experts: int,
    gamma: float = DEFAULT_PERSONAL_LAYER_WEIGHT,
    beta: float = DEFAULT_PERSONAL_EXPERT_BETA,
    gen_beta: float = DEFAULT_EXPERT_BETA,
) -> dict[str, dict[int, list[float]]] | None:
    """Compute additive Unified Convex per-expert weights with exact continuity as ``gamma -> 0``.

    Constructs normalized, already-damped workload shares separately (avoiding ``1/beta``
    power amplification and zero-mass ``fq1p5`` starvation cliffs on unseen experts):
      - ``q^G_e`` from the exact default general blended estimator (so ``gamma -> 0`` recovers the
        ordinary non-personalized allocation bit-for-bit),
      - ``q^P_e`` from empirical-Bayes-shrunk personal Fisher raised to ``beta`` and normalized.
    Blends joint masses additively:
      ``D_{u,e} proportional to (1 - gamma) * G_u * q^G_e + gamma * P_u * q^P_e``
    normalized to mean ``1.0`` inside each expert unit ``u``.
    """
    from fitq.budget.fisher_stage import (
        load_expert_fisher_weights,
        load_raw_expert_fisher,
    )
    from fitq.budget.global_alloc import expert_kind_of_unit

    if int(n_experts) <= 1:
        return None
    g_val = max(0.0, min(1.0, float(gamma)))
    b_val = max(0.0, float(beta))
    gen_blended = load_expert_fisher_weights(
        gen_sensitivity_dir, int(n_experts), beta=float(gen_beta), scoring_mode="blended",
    )
    if gen_blended is None:
        gen_blended = load_raw_expert_fisher(gen_sensitivity_dir, int(n_experts))
    same_sens_dir = bool(
        gen_sensitivity_dir is not None
        and pers_sensitivity_dir is not None
        and Path(gen_sensitivity_dir).resolve() == Path(pers_sensitivity_dir).resolve()
    )
    if same_sens_dir and gen_blended is not None:
        # Identical general/personal sensitivity directory reproduces the exact general weights.
        pers_eb = gen_blended
        pers_is_damped = True
    else:
        # Prefer raw personal Fisher so DEFAULT_PERSONAL_EXPERT_BETA (0.25) is applied cleanly
        # instead of being bypassed by precomputed beta=0.5 blended_weights.
        pers_eb = load_raw_expert_fisher(pers_sensitivity_dir, int(n_experts))
        pers_is_damped = False
        if pers_eb is None:
            pers_eb = load_expert_fisher_weights(
                pers_sensitivity_dir, int(n_experts), beta=b_val, scoring_mode="blended",
            )
            pers_is_damped = pers_eb is not None
    if not gen_blended and not pers_eb:
        return None

    # Compute total-mass normalization scale matching blend_personal_sens_curves
    pscale = 1.0
    if gen_sens_curves and pers_sens_curves:
        common = [uid for uid in gen_sens_curves if uid in pers_sens_curves]
        if common:
            gtot = sum(sum(max(0.0, float(v)) for v in gen_sens_curves[uid].values()) for uid in common)
            ptot = sum(sum(max(0.0, float(v)) for v in pers_sens_curves[uid].values()) for uid in common)
            if gtot > 1e-18 and ptot > 1e-18:
                pscale = gtot / ptot

    unit_by_kl: dict[tuple[str, int], str] = {}
    for u in units:
        if getattr(u, "is_expert", False):
            unit_by_kl[(expert_kind_of_unit(u), int(u.layer))] = u.uid

    out: dict[str, dict[int, list[float]]] = {"gate_up": {}, "down": {}}
    found = False
    for kind in ("gate_up", "down"):
        g_k = (gen_blended or {}).get(kind, {})
        p_k = (pers_eb or {}).get(kind, {})
        layers = sorted(set(g_k.keys()) | set(p_k.keys()))
        for lay in layers:
            g_vec = g_k.get(lay)
            p_vec = p_k.get(lay)
            if g_vec is not None:
                ga_w = np.maximum(np.asarray(g_vec, dtype=np.float64), 0.0)
                ga_sum = float(ga_w.sum())
                qg = (ga_w / ga_sum) if ga_sum > 1e-18 else None
            else:
                qg = None
            if p_vec is not None:
                pa_raw = np.maximum(np.asarray(p_vec, dtype=np.float64), 0.0)
                pa_damped = pa_raw if pers_is_damped else (np.power(pa_raw, b_val) if b_val > 0.0 else np.ones_like(pa_raw))
                pa_sum = float(pa_damped.sum())
                qp = (pa_damped / pa_sum) if pa_sum > 1e-18 else None
            else:
                qp = None
            if qg is None and qp is None:
                continue
            if qg is None:
                qg = qp
            if qp is None:
                qp = qg

            uid = unit_by_kl.get((kind, lay))
            g_u = _unit_ref_mass(gen_sens_curves[uid]) if (uid and gen_sens_curves and uid in gen_sens_curves) else 1.0
            p_u = (_unit_ref_mass(pers_sens_curves[uid]) * pscale) if (uid and pers_sens_curves and uid in pers_sens_curves) else g_u
            w = (1.0 - g_val) * g_u * qg + g_val * p_u * qp
            w_mean = float(w.mean())
            if not math.isfinite(w_mean) or w_mean <= 1e-18:
                w = np.ones(int(n_experts), dtype=np.float64)
            else:
                w = w / w_mean
            out[kind][lay] = w.tolist()
            found = True
    return out if found else None


def generate_with_reserve_floor(
    *,
    generate_fn: Any,
    model_dir: Path,
    bpw: float | None,
    sensitivity_dir: Path | str,
    personal_sensitivity_dir: Path | str,
    personal_reserve_tol_pct: float = DEFAULT_PERSONAL_RESERVE_TOL_PCT,
    personal_layer_weight: float | None = None,
    base_kw: dict[str, Any],
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Bitrate-agnostic Reserve-Floor personalisation: guarantee every unit >= general B_floor."""
    tol_req = float(personal_reserve_tol_pct)
    if not math.isfinite(tol_req) or tol_req < 0.0:
        raise error_cls(f"personal_reserve_tol_pct must be finite >= 0, got {personal_reserve_tol_pct!r}")
    _, rel_meta = effective_personal_gamma(1.0, personal_sensitivity_dir)
    rel = float(rel_meta["reliability"])
    eff_tol = tol_req * rel

    clean_kw = {
        k: v for k, v in base_kw.items()
        if k not in ("personal_sensitivity_dir", "personal_layer_weight", "bpw", "vram_gib", "vram_per_card", "bits")
    }
    gen_full = generate_fn(model_dir, **({**clean_kw, "bpw": float(bpw)} if bpw is not None else clean_kw))
    eff_bpw = float(bpw) if bpw is not None else float(gen_full["summary"]["target_bpw"])
    if eff_tol <= 1e-6:
        gen_full["summary"]["reserve_floor_bpw"] = round(eff_bpw, 4)
        gen_full["summary"]["reserve_bpw"] = 0.0
        gen_full["summary"]["reserve_tol_pct"] = round(eff_tol, 3)
        gen_full["summary"]["reserve_reliability"] = round(rel, 6)
        return gen_full

    bisect_kw = {k: v for k, v in clean_kw.items() if k not in ("target_gb", "uniform_bits")}
    target_gb_lim = float(clean_kw["target_gb"]) if clean_kw.get("target_gb") is not None else None
    d0 = float(gen_full["summary"]["predicted_damage_proxy"])
    d_lim = d0 * (1.0 + eff_tol / 100.0)
    lo_b = max(0.5, eff_bpw - 0.50)
    hi_b = eff_bpw
    best_floor_res: dict[str, Any] | None = None
    best_floor_b: float = eff_bpw
    if lo_b < hi_b - 1e-6:
        for _ in range(7):
            mid_b = 0.5 * (lo_b + hi_b)
            cand = generate_fn(model_dir, bpw=mid_b, _return_floor_widths=True, **bisect_kw)
            dm = float(cand["summary"]["predicted_damage_proxy"])
            cand_gb = float(cand["summary"].get("gpu_weights_gb", cand["summary"]["disk_gb"]))
            if target_gb_lim is not None and cand_gb > target_gb_lim + 1e-6:
                hi_b = mid_b
            elif dm <= d_lim:
                hi_b = mid_b
                best_floor_res = cand
                best_floor_b = mid_b
            else:
                lo_b = mid_b

    if best_floor_res is None or best_floor_b >= eff_bpw - 1e-4:
        gen_full["summary"]["reserve_floor_bpw"] = round(eff_bpw, 4)
        gen_full["summary"]["reserve_bpw"] = 0.0
        gen_full["summary"]["reserve_tol_pct"] = round(eff_tol, 3)
        gen_full["summary"]["reserve_reliability"] = round(rel, 6)
        return gen_full

    final_kw = {**clean_kw, **({"bpw": float(bpw)} if bpw is not None else {})}
    try:
        pers_res = generate_fn(
            model_dir,
            personal_sensitivity_dir=personal_sensitivity_dir,
            personal_layer_weight=1.0 if personal_layer_weight is None else float(personal_layer_weight),
            _floor_dense_widths=best_floor_res.get("_floor_dense_widths"),
            _floor_expert_widths=best_floor_res.get("_floor_expert_widths"),
            **final_kw,
        )
    except (ValueError, error_cls) as exc:
        print(
            f"[fitq personalize] WARNING: reserve floor infeasible under strict budget ({exc}); "
            "falling back to general allocation",
            file=sys.stderr,
        )
        gen_full["summary"]["reserve_floor_bpw"] = round(eff_bpw, 4)
        gen_full["summary"]["reserve_bpw"] = 0.0
        gen_full["summary"]["reserve_tol_pct"] = round(eff_tol, 3)
        gen_full["summary"]["reserve_reliability"] = round(rel, 6)
        return gen_full
    pers_res["summary"]["reserve_floor_bpw"] = round(float(best_floor_b), 4)
    pers_res["summary"]["reserve_bpw"] = round(eff_bpw - float(best_floor_b), 4)
    pers_res["summary"]["reserve_tol_pct"] = round(eff_tol, 3)
    pers_res["summary"]["reserve_reliability"] = round(rel, 6)
    return pers_res


def _load_routed_energy(
    sensitivity_dir: Path | str | None,
) -> dict[str, dict[str, dict[int, list[float]]]] | None:
    """Load optional per-domain, per-layer MoE routed output-perturbation energy from ``sensitivity_dir``."""
    from fitq.budget.automap import _accum_domain_layer_vecs, _iter_sens_docs

    merged: dict[str, dict[str, dict[int, list[float]]]] = {"gate_up": {}, "down": {}, "counts": {}}
    key_map = (("gate_up", ("gate_up", "gate_up_out")), ("down", ("down", "down_out")), ("counts", ("counts",)))
    for _fp, doc in _iter_sens_docs(sensitivity_dir):
        re_doc = doc.get("routed_energy")
        if not isinstance(re_doc, dict) or not re_doc:
            continue
        for dst_sec, src_keys in key_map:
            sec_obj = next((re_doc[sk] for sk in src_keys if isinstance(re_doc.get(sk), dict) and re_doc[sk]), None)
            if sec_obj is not None:
                _accum_domain_layer_vecs(merged[dst_sec], sec_obj, clamp_nonneg=True)
    return merged if (merged["gate_up"] or merged["down"]) else None


def _combine_domain_vectors(
    dom_vecs: list,
    *,
    combine: str = "max",
    max_weight: float = 0.7,
):
    um = np.maximum.reduce(dom_vecs)
    uw = np.mean(dom_vecs, axis=0)
    if combine == "max":
        v = um
    elif combine == "blend":
        a = float(max_weight)
        v = a * (um / max(1e-12, float(um.mean()))) + (1.0 - a) * (uw / max(1e-12, float(uw.mean())))
    elif combine == "pnorm":
        v = (np.mean([vk ** 4.0 for vk in dom_vecs], axis=0)) ** 0.25
    else:
        v = uw
    return v / max(1e-12, float(v.mean()))


def resolve_alloc_mode(
    personalize: str | Path | None = None,
    *,
    max_expert_codes_per_layer: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Validate and resolve ``--personalize`` and ``--max-expert-codes`` without silent fallbacks."""
    p_raw = None if (personalize is None or str(personalize).strip() == "") else str(personalize).strip()

    eff_mec = max_expert_codes_per_layer
    if eff_mec is not None and (isinstance(eff_mec, bool) or int(eff_mec) not in (0, 1, 2, 3)):
        raise error_cls(f"--max-expert-codes must be one of 0, 1, 2, 3, got {max_expert_codes_per_layer!r}")
    eff_mec_i = int(eff_mec) if eff_mec is not None else None

    if p_raw is not None:
        if eff_mec_i is None:
            eff_mec_i = 3
        safe_floor = eff_mec_i in (2, 3)
        scoring = "uniform" if eff_mec_i == 1 else "convex"
    else:
        safe_floor = eff_mec_i is None or eff_mec_i in (2, 3)
        scoring = "uniform" if eff_mec_i == 1 else "blended"

    return {
        "personalize": p_raw,
        "max_expert_codes_per_layer": eff_mec_i,
        "expert_safe_floor": safe_floor,
        "expert_fisher_scoring": scoring,
    }


def resolve_automap_mode_state(
    *,
    is_20: bool = True,
    is_moe: bool,
    max_expert_codes_per_layer: int | None,
    expert_safe_floor: bool | None = None,
    has_personal_data: bool = False,
    error_cls: type[Exception] = ValueError,
) -> tuple[int | None, bool, str]:
    """Resolve ``(eff_max_expert_codes, eff_safe_floor, scoring_mode)`` for ``automap.generate``."""
    _ = is_20
    if max_expert_codes_per_layer is not None and (
        isinstance(max_expert_codes_per_layer, bool) or int(max_expert_codes_per_layer) not in (0, 1, 2, 3)
    ):
        raise error_cls(f"--max-expert-codes must be one of 0, 1, 2, 3, got {max_expert_codes_per_layer!r}")
    mec_in = int(max_expert_codes_per_layer) if max_expert_codes_per_layer is not None else None

    eff_mec = (mec_in if mec_in is not None else 3) if is_moe else None
    if eff_mec == 1:
        return eff_mec, False, "uniform"
    req_sf = True if expert_safe_floor is None else bool(expert_safe_floor)
    if has_personal_data:
        return eff_mec, bool(req_sf and eff_mec in (2, 3)), "convex"
    return eff_mec, bool(req_sf and eff_mec in (2, 3)), "blended"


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
    domain_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute floored-frequency x domain-weighted per-hit Fisher per-expert importance weights (mean 1.0).

    Formula:
      1. For each active domain ``d`` (``sum(H_{d,e}) > 0``):
         - ``r_{d,e} = F_{d,e} / H_{d,e}`` on active experts (``H_{d,e} > 0``), ``0`` otherwise.
         - Inner Empirical-Bayes shrinkage with ``k_in = k0 / D`` toward the domain's active-expert mean:
           ``r_eb_{d,e} = (H_{d,e} * r_{d,e} + k_in * mean(r_{d, active})) / (H_{d,e} + k_in)``.
         - Normalize ``r_eb_d`` to mean ``1.0`` inside ``(domain, layer)``.
      2. Weighted mean across active domains using declared ``domain_weights`` (or uniform ``1/D`` when ``None``):
         ``f_eq_e = sum_d w_d * r_norm_{d,e}``.
      3. Outer Empirical-Bayes shrinkage with ``k0 = 64`` using total hits ``H_tot_e = sum_d H_{d,e}``:
         ``f_eb_e = (H_tot_e * f_eq_e + k0 * mean(f_eq[H_tot > 0])) / (H_tot_e + k0)``.
      4. Floored frequency factor:
         ``hits_norm_e = H_tot_e / mean(H_tot)``
         ``w_e = max(hits_norm_e, 0.75)^0.25 * (f_eb_e)^0.5``, normalized to mean ``1.0``.
    """
    n_e = int(n_experts)
    if n_e <= 0:
        raise FisherSensitivityError(f"n_experts must be > 0, got {n_experts!r}")

    active_triples: list[tuple[str, np.ndarray, np.ndarray]] = []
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
        active_triples.append((dom, f_arr, h_arr))

    if not active_triples:
        return np.ones(n_e, dtype=np.float64)

    k0_f = max(0.0, float(k0))
    k_in = k0_f / float(len(active_triples))
    per_dom_norm: list[tuple[str, np.ndarray]] = []

    for dom, f_arr, h_arr in active_triples:
        act = h_arr > 0.0
        r_e = np.where(act, f_arr / np.maximum(h_arr, 1e-12), 0.0)
        eb_d, _ = shrink_expert_fisher_eb(r_e, h_arr, k0=k_in)
        mu_d = float(eb_d.mean())
        if mu_d > 1e-18:
            per_dom_norm.append((dom, eb_d / mu_d))

    if not per_dom_norm:
        return np.ones(n_e, dtype=np.float64)

    from fitq.text.kl_mask import resolve_active_domain_weights

    norm_w = resolve_active_domain_weights(
        [d for d, _ in per_dom_norm], domain_weights, error_cls=FisherSensitivityError,
    )
    f_eq = np.zeros(n_e, dtype=np.float64)
    for dom, vec in per_dom_norm:
        f_eq += float(norm_w[dom]) * vec
    f_eb, _ = shrink_expert_fisher_eb(f_eq, tot_hits, k0=k0_f)

    if domain_weights is not None:
        # Workload-weighted routing frequency prior (immune to duplicating a domain's row count),
        # while retaining raw tot_hits above for statistical EB confidence.
        freq_w = np.zeros(n_e, dtype=np.float64)
        for dom, _f_arr, h_arr in active_triples:
            if dom not in norm_w:
                continue
            hs = float(h_arr.sum())
            if hs > 1e-12:
                freq_w += float(norm_w[dom]) * (h_arr / hs)
        fm = float(freq_w.mean())
        h_norm = (freq_w / fm) if fm > 1e-12 else np.ones(n_e, dtype=np.float64)
    else:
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


def build_personal_blend_stage(
    *,
    general_dir: Path,
    personal_dir: Path,
    out_dir: Path,
    blend_frac: float = DEFAULT_PERSONAL_HESSIAN_BLEND_FRAC,
    seed: int = 42,
) -> dict[str, Any]:
    """Build the fast CPU joint calibration blend stage for personalised H_in / H_out."""
    return {
        "name": "blend_personal_calib",
        "module": "fitq.text.personal_blend",
        "argv": [
            "--general", str(general_dir),
            "--personal", str(personal_dir),
            "--out", str(out_dir),
            "--blend-frac", f"{float(blend_frac):g}",
            "--seed", str(int(seed)),
        ],
    }


def build_personal_hout_blend_stage(
    *,
    general_hout_dir: Path,
    personal_hout_dir: Path,
    out_dir: Path,
    text_dir: Path | None = None,
    blend_frac: float = DEFAULT_PERSONAL_HESSIAN_BLEND_FRAC,
) -> dict[str, Any]:
    """Build the CPU weighted-blend stage combining fused general and personal ``H_out`` directories."""
    w_p = max(0.0, min(1.0, float(blend_frac)))
    w_g = 1.0 - w_p
    argv = [
        "--blend-dirs", str(general_hout_dir), str(personal_hout_dir),
        "--weights", f"{w_g:g},{w_p:g}",
        "--out", str(out_dir),
    ]
    if text_dir is not None:
        argv += ["--text-dir", str(text_dir)]
    return {
        "name": "blend_hout",
        "module": "fitq.budget.fisher_hout",
        "argv": argv,
    }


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
    emit_hout_dir: Path | None = None,
    hout_sums: str = "split",
) -> tuple[list[dict[str, Any]], Path]:
    """Build ``ingest_personal`` (when raw text) + ``sensitivity_personal`` (1-GPU or multi-GPU shard-merge) stages."""
    import json
    from fitq.budget.fisher_stage import DEFAULT_LOOPED_HYBRID_DEPTH_BETA, fisher_rows_probes

    if uses_looped_hybrid and opts.get("router_jacobian_argv"):
        from fitq.quantize import QuantizeError

        raise QuantizeError(
            "--router-jacobian-r > 0 is not supported with looped hybrid sensitivity "
            "(fitq.budget.looped_hybrid_sens); pass --sensitivity-method fisher to run "
            "1-backward-pass Fisher sensitivity with --router-jacobian-r"
        )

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
            "seed": int(seed_val),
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
    max_rows, n_probes = fisher_rows_probes(quality, fast_conversion=bool(opts.get("fast_conversion", False)))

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
        if (not uses_looped_hybrid) and opts.get("scratch_dir"):
            cmd += ["--scratch-dir", str(opts["scratch_dir"])]
        if (not uses_looped_hybrid) and opts.get("router_jacobian_argv"):
            cmd += list(opts["router_jacobian_argv"])
        if extra:
            cmd += list(extra)
        return cmd + list(offload_argv)

    emit_pers_hout = (emit_hout_dir if (emit_hout_dir is not None and not uses_looped_hybrid) else None)
    single_extra = ["--emit-hout", str(emit_pers_hout), "--hout-sums", str(hout_sums)] if emit_pers_hout is not None else None
    psens_stage: dict[str, Any] = {
        "name": "sensitivity_personal",
        "module": "fitq.budget.looped_hybrid_sens" if uses_looped_hybrid else "fitq.budget.fisher_sens",
        "argv": _pfisher_cmd(pers_sens_dir, stage_device, single_extra),
    }
    if len(gpus) > 1:
        n_g = len(gpus)
        shard_specs, shard_dirs = [], []
        for idx_g, gid in enumerate(gpus):
            sdir = pers_sens_dir / f"shard_{idx_g}"
            shard_dirs.append(str(sdir))
            sh_extra = ["--shard", f"{idx_g}/{n_g}"]
            if emit_pers_hout is not None:
                sh_extra += ["--emit-hout", str(sdir / "hout"), "--hout-sums", str(hout_sums)]
            shard_specs.append({
                "gpu": gid,
                "out": str(sdir),
                "shard": f"{idx_g}/{n_g}",
                "argv": _pfisher_cmd(sdir, "cuda:0", sh_extra),
            })
        merge_argv = ["--merge", *shard_dirs, "--out", str(pers_sens_dir)]
        if emit_pers_hout is not None:
            merge_argv += ["--emit-hout", str(emit_pers_hout)]
        psens_stage["multi_gpu"] = {
            "mode": "shard_merge",
            "gpus": list(gpus),
            "shards": shard_specs,
            "merge_argv": merge_argv,
        }
    stages.append(psens_stage)
    return stages, pers_sens_dir


def build_all_sensitivity_stages(
    *,
    uses_fisher_sens: bool,
    uses_looped_hybrid: bool,
    personal_data: str | Path | None,
    personal_is_prebuilt: bool,
    model_dir: Path,
    effective_text_dir: Path,
    work_dir: Path,
    effective_width_map: str | None,
    stage_device: str,
    gpus: list[str],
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
    per_expert_opt: bool | None,
    fitq_fmt: str = "2.0",
    emit_hout_general: Path | None = None,
    emit_hout_personal: Path | None = None,
    hout_sums: str = "split",
) -> tuple[list[dict[str, Any]], str | None]:
    """Assemble general sensitivity + optional personal-calibration + ``plan_map`` stages."""
    import json
    from fitq.budget.fisher_stage import (
        build_fisher_sensitivity_stages,
        build_looped_hybrid_sensitivity_stages,
    )

    personal_stages: list[dict[str, Any]] = []
    pers_sens_dir: Path | None = None
    if personal_data is not None:
        personal_stages, pers_sens_dir = build_personal_calibration_stages(
            personal_data=personal_data, is_prebuilt=personal_is_prebuilt,
            model_dir=model_dir, work_dir=work_dir, stage_device=stage_device, gpus=gpus,
            quality="standard", opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
            eff_calib_rows=eff_calib_rows, pack_mode=pack_mode, no_stitch=no_stitch,
            trust_remote_code=trust_remote_code, seed_explicit=seed_explicit, seed_val=seed_val,
            max_host_ram_bytes=max_host_ram_bytes, fitq_fmt=fitq_fmt,
            uses_looped_hybrid=uses_looped_hybrid,
            emit_hout_dir=emit_hout_personal,
            hout_sums=hout_sums,
        )

    base_stages: list[dict[str, Any]] = []
    eff_wm = effective_width_map
    if uses_looped_hybrid:
        base_stages, eff_wm = build_looped_hybrid_sensitivity_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus,
            quality="standard", opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
            seed_explicit=seed_explicit, seed_val=seed_val, max_host_ram_bytes=max_host_ram_bytes,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=True, fitq_fmt=fitq_fmt,
            personal_sensitivity_dir=pers_sens_dir,
        )
    elif uses_fisher_sens:
        base_stages, eff_wm = build_fisher_sensitivity_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus,
            quality="standard", opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
            seed_explicit=seed_explicit, seed_val=seed_val, max_host_ram_bytes=max_host_ram_bytes,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=True, fitq_fmt=fitq_fmt,
            personal_sensitivity_dir=pers_sens_dir,
            emit_hout_dir=emit_hout_general,
            hout_sums=hout_sums,
        )

    if not personal_stages or pers_sens_dir is None:
        return base_stages, eff_wm
    if base_stages and base_stages[-1].get("name") == "plan_map":
        return [*base_stages[:-1], *personal_stages, base_stages[-1]], eff_wm

    plan_map_out = Path(eff_wm) if eff_wm else (work_dir / "auto_width_map.json")
    has_sens = opts.get("sensitivity") is not None
    if not has_sens:
        raise ValueError(
            "--personalize requires a general sensitivity baseline (cannot combine with "
            "fixed --bits or --width-map without --sensitivity DIR)"
        )
    pm_opts = dict(opts)
    pm_opts.pop("router_jacobian_argv", None)
    if not any(pm_opts.get(k) is not None for k in ("target_gb", "bpw", "bits")) and not pm_opts.get("role_widths"):
        pm_opts["bpw"] = 4.0
    pm_cfg = {
        **pm_opts,
        "model": str(model_dir),
        "out_map": str(plan_map_out),
        "out_result": str(work_dir / "plan_map_result.json"),
        "sensitivity_dir": str(opts["sensitivity"]),
        "personal_sensitivity_dir": str(pers_sens_dir),
        "per_expert": per_expert_opt,
        "fitq_format": fitq_fmt,
    }
    pm_cfg.pop("alloc", None)
    pm_stage = {
        "name": "plan_map",
        "module": "fitq.budget.automap",
        "argv": ["--json-config", json.dumps(pm_cfg, sort_keys=True)],
        "config": pm_cfg,
    }
    return [*base_stages, *personal_stages, pm_stage], str(plan_map_out)
