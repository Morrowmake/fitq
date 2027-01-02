# SPDX-License-Identifier: Apache-2.0
"""Pure-math curve fitting, butterfly-chaos detection, schema validation, and neighbor-ratio fallback
for Pass 0.5 empirical forward-KL damage-scale calibration (``fitq damage-scale``).

Kept torch-free so ``automap``, ``fisher_math``, and offline analysis tools can fit W-NNLS curves,
audit butterfly-chaos masking, and apply neighbor-ratio-scaled Fisher fallback without importing CUDA.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

from fitq.budget.fisher_math import clamp_monotone_curve
from fitq.budget.probe_math import HEAD_ALLOWED_20
from fitq.budget.rules import SENS_WIDTH_ALIAS, WIDTH_BITS, WIDTH_MSE, WIDTH_ORDER

DAMAGE_SCALE_FORMAT: str = "fitq-damage-scale/1"
_WNNLS_REL_EPS_CAP: float = 1e-5
_WNNLS_REL_EPS_FLOOR: float = 1e-12
_WNNLS_REL_EPS_SCALE: float = 1e-3
CHAOS_R2_MAX: float = 0.05
CHAOS_SNR_MIN: float = 0.15
CHAOS_FLOOR_MIN: float = 1e-6
_TASK_LAYER_RX = re.compile(r"^L(\d+)\.(.+)$")


class DamageScaleError(ValueError):
    """Hard refusal for invalid damage-scale options, malformed schemas, or non-finite measurements."""


def _solve_small_nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact global non-negative least squares ``min_{x >= 0} ||A x - b||_2^2`` for small column count ``p <= 4``.

    Enumerates all ``2^p`` active-set faces on column-normalized normal equations (dependency-free,
    deterministic, and exact to FP64 precision across extreme scales).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    _n, p = A_arr.shape
    col_norms = np.linalg.norm(A_arr, axis=0)
    active_cols = [j for j in range(p) if col_norms[j] > 1e-30]
    if not active_cols:
        return np.zeros(p, dtype=np.float64)

    A_sub = A_arr[:, active_cols] / col_norms[active_cols][None, :]
    q = len(active_cols)
    AtA = A_sub.T @ A_sub
    Atb = A_sub.T @ b_arr

    best_x = np.zeros(q, dtype=np.float64)
    best_err = float(np.dot(b_arr, b_arr))
    for mask in range(1, 1 << q):
        cols = [j for j in range(q) if (mask >> j) & 1]
        try:
            sol = np.linalg.solve(AtA[np.ix_(cols, cols)], Atb[cols])
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(sol)) or np.any(sol < -1e-12):
            continue
        sol = np.maximum(sol, 0.0)
        cand = np.zeros(q, dtype=np.float64)
        for ci, cj in enumerate(cols):
            cand[cj] = sol[ci]
        resid = A_sub @ cand - b_arr
        err = float(np.dot(resid, resid))
        if err < best_err:
            best_err = err
            best_x = cand

    out = np.zeros(p, dtype=np.float64)
    for qi, orig_j in enumerate(active_cols):
        out[orig_j] = best_x[qi] / col_norms[orig_j]
    return out


def _canonicalize_measured_anchors(measured: dict[str, float]) -> tuple[list[str], np.ndarray, np.ndarray]:
    if not isinstance(measured, dict) or not measured:
        raise DamageScaleError("build_damage_scale_curve: empty measured anchor map")
    raw_by_w: dict[str, float] = {}
    for wk, raw_v in measured.items():
        cw = SENS_WIDTH_ALIAS.get(str(wk).strip().lower())
        if cw is None or cw not in WIDTH_MSE:
            continue
        fv = float(raw_v)
        if not math.isfinite(fv) or fv < 0.0:
            raise DamageScaleError(f"build_damage_scale_curve: invalid KL {raw_v!r} at width {wk!r}")
        raw_by_w[cw] = fv
    if not raw_by_w:
        raise DamageScaleError("build_damage_scale_curve: no recognized FITQ 2.0 widths in anchor map")
    anchors_w = [w for w in WIDTH_ORDER if w in raw_by_w]
    anchors_m = np.array([float(WIDTH_MSE[w]) for w in anchors_w], dtype=np.float64)
    anchors_y = np.array([float(raw_by_w[w]) for w in anchors_w], dtype=np.float64)
    return anchors_w, anchors_m, anchors_y


def fit_damage_scale_params(measured: dict[str, float]) -> tuple[float, float, float]:
    """Fit non-negative ``(C, b, a)`` for ``KL(w) = C + b * sqrt(MSE(w)) + a * MSE(w)`` via relative W-NNLS.

    - ``C >= 0``: width-independent routing/finite-sample chaos floor.
    - ``b >= 0``: sublinear ``O(sqrt(MSE))`` boundary-crossing / router-flip curvature term.
    - ``a >= 0``: linear ``O(MSE)`` smooth second-order Fisher curvature term.

    Gracefully reduces to 1-anchor proportional scaling ``(0, 0, y0 / m0)`` and 2-anchor
    non-negative weighted affine ``(C, 0, a)`` so 1-, 2-, 3-, and 4+-anchor inputs are all
    well-posed and smooth without heuristic clamping or caps.
    """
    _anchors_w, xs, ys = _canonicalize_measured_anchors(measured)
    y_max = float(np.max(ys)) if len(ys) else 0.0
    if y_max <= 0.0:
        return 0.0, 0.0, 0.0
    if len(xs) == 1:
        return 0.0, 0.0, max(0.0, float(ys[0]) / max(float(xs[0]), 1e-18))

    rel_eps = min(_WNNLS_REL_EPS_CAP, max(_WNNLS_REL_EPS_FLOOR, _WNNLS_REL_EPS_SCALE * y_max))
    wt = 1.0 / np.maximum(ys, rel_eps)
    yw = ys * wt
    if len(xs) == 2:
        A2 = np.column_stack([np.ones_like(xs), xs]) * wt[:, None]
        c_hat, a_hat = _solve_small_nnls(A2, yw)
        return float(c_hat), 0.0, float(a_hat)

    A3 = np.column_stack([np.ones_like(xs), np.sqrt(xs), xs]) * wt[:, None]
    c_hat, b_hat, a_hat = _solve_small_nnls(A3, yw)
    return float(c_hat), float(b_hat), float(a_hat)


def _has_positive_curve(curve: Any) -> bool:
    if not isinstance(curve, dict):
        return False
    return any(isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0 for v in curve.values())


def _build_marginal_curve_from_params(
    c_hat: float,
    b_hat: float,
    a_hat: float,
    *,
    allowed_widths: tuple[str, ...] | None = None,
    subtract_chaos_floor: bool = True,
) -> dict[str, float]:
    target_ws = tuple(allowed_widths) if allowed_widths is not None else WIDTH_ORDER
    c_term = 0.0 if subtract_chaos_floor else float(c_hat)
    out: dict[str, float] = {}
    for w in target_ws:
        mw = float(WIDTH_MSE[w])
        val = c_term + float(b_hat) * math.sqrt(mw) + float(a_hat) * mw
        out[w] = round(max(0.0, float(val)), 10)
    return clamp_monotone_curve(out, fmt="2.0")


def diagnose_damage_scale_fit(
    measured: dict[str, float],
    *,
    allowed_widths: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Fit ``KL(w) = C + b * sqrt(MSE) + a * MSE`` and diagnose butterfly-chaos masking.

    A measured unit/group is flagged ``chaos_masked=True`` when:
      - ``zero_slope`` (``b == 0 and a == 0``, or the rounded marginal curve has no positive entry), OR
      - ``n_anchors >= 3`` and (``r2 <= 0.05`` or (``C > 1e-6`` and ``snr < 0.15``)).

    Returns a dict with ``C``, ``b``, ``a``, ``curve``, ``n_anchors``, ``r2``, ``max_marg``,
    ``snr``, ``zero_slope``, ``chaos_masked``, ``chaos_reason`` (``"zero_slope"``, ``"negative_r2"``,
    ``"low_snr"``, or ``None``), and canonicalized ``measured`` anchors.
    """
    anchors_w, xs, ys = _canonicalize_measured_anchors(measured)
    c_hat, b_hat, a_hat = fit_damage_scale_params(measured)
    curve = _build_marginal_curve_from_params(
        c_hat, b_hat, a_hat, allowed_widths=allowed_widths, subtract_chaos_floor=True,
    )
    n_anchors = int(len(ys))
    marg_anchors = b_hat * np.sqrt(xs) + a_hat * xs
    pred_anchors = c_hat + marg_anchors
    max_marg = float(np.max(marg_anchors)) if n_anchors > 0 else 0.0
    if c_hat > 0.0:
        snr = float(max_marg / max(c_hat, 1e-12))
    else:
        snr = float("inf") if max_marg > 0.0 else 0.0
    zero_slope = bool((b_hat <= 0.0 and a_hat <= 0.0) or (not _has_positive_curve(curve)))
    if n_anchors >= 2:
        ss_res = float(np.sum((ys - pred_anchors) ** 2))
        ss_tot = float(np.sum((ys - float(np.mean(ys))) ** 2))
        if ss_tot > 1e-18:
            r2 = float(1.0 - ss_res / ss_tot)
        else:
            r2 = 0.0 if zero_slope else 1.0
    else:
        r2 = 1.0

    chaos_reason: str | None = None
    if zero_slope:
        chaos_reason = "zero_slope"
    elif n_anchors >= 3 and r2 <= CHAOS_R2_MAX:
        chaos_reason = "negative_r2"
    elif n_anchors >= 3 and c_hat > CHAOS_FLOOR_MIN and snr < CHAOS_SNR_MIN:
        chaos_reason = "low_snr"

    return {
        "C": float(c_hat),
        "b": float(b_hat),
        "a": float(a_hat),
        "curve": curve,
        "n_anchors": n_anchors,
        "r2": float(r2),
        "max_marg": float(max_marg),
        "snr": float(snr),
        "zero_slope": zero_slope,
        "chaos_masked": chaos_reason is not None,
        "chaos_reason": chaos_reason,
        "measured": {w: float(y) for w, y in zip(anchors_w, ys)},
    }


def build_damage_scale_curve(
    measured: dict[str, float],
    *,
    allowed_widths: tuple[str, ...] | None = None,
    subtract_chaos_floor: bool = True,
) -> dict[str, float]:
    """Build a smooth, strictly monotone FITQ 2.0 damage curve across ``WIDTH_ORDER`` via physics W-NNLS.

    Fits ``KL(w) = C + b * sqrt(WIDTH_MSE[w]) + a * WIDTH_MSE[w]`` with ``C, b, a >= 0`` under
    relative weights ``1 / max(KL, eps)``:
      1. Strictly non-increasing along ``WIDTH_ORDER`` and ``C^infinity`` smooth for ``MSE > 0``
         (zero step/flat-clamp or cap-fraction kinks).
      2. When ``subtract_chaos_floor=True`` (allocator mode), drops the constant chaos offset ``C``
         and returns marginal damage ``D(w) = b * sqrt(MSE(w)) + a * MSE(w)``.
      3. When ``subtract_chaos_floor=False``, returns full predicted raw KL ``C + b * sqrt(MSE) + a * MSE``.
    """
    c_hat, b_hat, a_hat = fit_damage_scale_params(measured)
    return _build_marginal_curve_from_params(
        c_hat, b_hat, a_hat, allowed_widths=allowed_widths, subtract_chaos_floor=subtract_chaos_floor,
    )


def load_damage_scale_doc(path: Path | str) -> dict[str, Any]:
    """Load and validate a ``fitq-damage-scale/1`` JSON file (or directory containing ``damage_scale.json``)."""
    p = Path(path)
    if p.is_dir():
        cand = p / "damage_scale.json"
        if not cand.is_file():
            raise DamageScaleError(f"--damage-scale {p}: damage_scale.json not found in directory")
        p = cand
    if not p.is_file():
        raise DamageScaleError(f"--damage-scale {p}: file not found")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise DamageScaleError(f"--damage-scale {p}: invalid JSON ({e})") from None
    validate_damage_scale_doc(doc, source=str(p))
    return doc


def validate_damage_scale_doc(doc: Any, *, source: str = "damage_scale") -> None:
    """Fail-closed validation for a ``fitq-damage-scale/1`` document."""
    if not isinstance(doc, dict):
        raise DamageScaleError(f"{source}: expected JSON object")
    fmt = doc.get("format") or doc.get("schema")
    if fmt != DAMAGE_SCALE_FORMAT:
        raise DamageScaleError(f"{source}: unexpected format {fmt!r}, expected {DAMAGE_SCALE_FORMAT!r}")
    units = doc.get("units")
    if not isinstance(units, dict) or not units:
        raise DamageScaleError(f"{source}: missing non-empty 'units' table")
    for uid, wmap in units.items():
        if not isinstance(wmap, dict) or not wmap:
            raise DamageScaleError(f"{source}: unit {uid!r} must map to a non-empty width dict")
        for wk, val in wmap.items():
            cw = SENS_WIDTH_ALIAS.get(str(wk).strip().lower())
            if cw is None or cw not in WIDTH_MSE:
                raise DamageScaleError(f"{source}: unit {uid!r} has unknown width {wk!r}")
            try:
                fv = float(val)
            except (TypeError, ValueError):
                raise DamageScaleError(f"{source}: unit {uid!r}[{wk!r}] is not numeric: {val!r}") from None
            if not math.isfinite(fv) or fv < 0.0:
                raise DamageScaleError(f"{source}: unit {uid!r}[{wk!r}] must be finite and >= 0, got {val!r}")


def compact_damage_scale_payload(ds_doc: dict[str, Any]) -> dict[str, Any]:
    """Return a clean self-contained subset of ``ds_doc`` suitable for embedding in ``sensitivity.json``."""
    validate_damage_scale_doc(ds_doc)
    out: dict[str, Any] = {
        "format": DAMAGE_SCALE_FORMAT,
        "schema": DAMAGE_SCALE_FORMAT,
        "widths_expert": list(ds_doc.get("widths_expert") or ()),
        "widths_core": list(ds_doc.get("widths_core") or ()),
        "min_expert": ds_doc.get("min_expert"),
        "min_core": ds_doc.get("min_core"),
        "core_granularity": str(ds_doc.get("core_granularity") or "unit"),
        "units": {str(u): {str(w): float(v) for w, v in wm.items()} for u, wm in sorted(ds_doc["units"].items())},
    }
    if isinstance(ds_doc.get("core_groups"), dict) and ds_doc["core_groups"]:
        out["core_groups"] = dict(ds_doc["core_groups"])
    if isinstance(ds_doc.get("sigma_by_layer"), dict) and ds_doc["sigma_by_layer"]:
        out["sigma_by_layer"] = {str(k): float(v) for k, v in ds_doc["sigma_by_layer"].items()}
    if isinstance(ds_doc.get("sigma_by_bpw"), dict) and ds_doc["sigma_by_bpw"]:
        out["sigma_by_bpw"] = {
            str(bk): {str(lk): float(lv) for lk, lv in bm.items()}
            for bk, bm in ds_doc["sigma_by_bpw"].items()
            if isinstance(bm, dict)
        }
    if isinstance(ds_doc.get("sigma_meta"), dict) and ds_doc["sigma_meta"]:
        out["sigma_meta"] = dict(ds_doc["sigma_meta"])
    if isinstance(ds_doc.get("meta"), dict):
        m = ds_doc["meta"]
        out["meta"] = {
            k: m[k]
            for k in (
                "n_rows", "max_tokens", "seed", "valid_tokens", "scored_tokens",
                "domains", "n_layers", "n_experts", "chaos_masked_count", "chaos_masked",
            )
            if k in m
        }
    return out


def _parse_sigma_map(raw: dict[str, Any]) -> dict[int, float]:
    out: dict[int, float] = {}
    for k, v in raw.items():
        li = int(str(k).lstrip("Ll"))
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0.0:
            raise DamageScaleError(f"damage_scale: invalid sigma_l for layer {li}: {v!r}")
        out[li] = fv
    return out


def resolve_damage_scale_sigma(
    ds_doc: dict[str, Any],
    *,
    target_bpw: float | None = None,
) -> tuple[dict[int, float] | None, float | None]:
    """Resolve ``(sigma_by_layer, calibration_bpw)`` from ``ds_doc`` with fail-closed bitrate matching.

    - If ``sigma_by_bpw`` is present:
      - When ``target_bpw`` is given: requires a match within ``1e-3`` bpw (fails closed otherwise).
      - When ``target_bpw`` is ``None`` and exactly one grid bitrate is stored: selects it automatically.
      - When ``target_bpw`` is ``None`` and multiple bitrates are stored: fails closed asking for
        ``--router-target-bpw``.
    - Else if ``sigma_by_layer`` is present: returns it along with ``sigma_meta.target_bpw`` (or
      ``target_bpw`` if supplied; fails closed if both are present and disagree by ``> 1e-3`` bpw).
    """
    if not isinstance(ds_doc, dict):
        return None, None
    by_bpw = ds_doc.get("sigma_by_bpw")
    if isinstance(by_bpw, dict) and by_bpw:
        parsed_grid: list[tuple[float, str, dict[int, float]]] = []
        for bk, bmap in by_bpw.items():
            if not isinstance(bmap, dict) or not bmap:
                continue
            try:
                bf = float(bk)
            except (TypeError, ValueError):
                continue
            parsed_grid.append((bf, str(bk), _parse_sigma_map(bmap)))
        if parsed_grid:
            parsed_grid.sort(key=lambda t: t[0])
            avail_str = ", ".join(bk for _bf, bk, _m in parsed_grid)
            if target_bpw is None:
                if len(parsed_grid) == 1:
                    return parsed_grid[0][2], parsed_grid[0][0]
                raise DamageScaleError(
                    f"damage_scale contains multiple sigma_by_bpw bitrates ({avail_str}); "
                    "pass --router-target-bpw matching one of them"
                )
            tb = float(target_bpw)
            if not math.isfinite(tb) or tb <= 0.0:
                raise DamageScaleError(f"invalid --router-target-bpw {target_bpw!r}")
            for bf, _bk, smap in parsed_grid:
                if abs(bf - tb) <= 1e-3:
                    return smap, bf
            raise DamageScaleError(
                f"--router-target-bpw {tb:g} not found in damage_scale sigma_by_bpw (available: {avail_str})"
            )
    raw_sig = ds_doc.get("sigma_by_layer")
    if isinstance(raw_sig, dict) and raw_sig:
        meta_bpw = (ds_doc.get("sigma_meta") or {}).get("target_bpw") if isinstance(ds_doc.get("sigma_meta"), dict) else None
        rec_bpw = float(meta_bpw) if isinstance(meta_bpw, (int, float)) and not isinstance(meta_bpw, bool) else None
        if target_bpw is not None and rec_bpw is not None and abs(float(target_bpw) - rec_bpw) > 1e-3:
            raise DamageScaleError(
                f"--router-target-bpw {float(target_bpw):g} does not match damage_scale sigma_by_layer target_bpw {rec_bpw:g}"
            )
        eff_bpw = rec_bpw if rec_bpw is not None else (float(target_bpw) if target_bpw is not None else None)
        return _parse_sigma_map(raw_sig), eff_bpw
    return None, None


def _parse_task_layer_role(task_id: str) -> tuple[int | None, str]:
    """Parse ``(layer, role)`` from canonical task/unit IDs (e.g. ``L1.experts.gate_up`` -> ``(1, 'experts.gate_up')``)."""
    s = str(task_id).strip()
    m = _TASK_LAYER_RX.match(s)
    if m:
        return int(m.group(1)), str(m.group(2))
    return None, s


def _coarse_task_family(role: str) -> str:
    r = str(role).strip()
    if r in ("head", "lm_head"):
        return "head"
    if r == "experts" or r.startswith("experts."):
        return "experts"
    return "core"


def _curve_ref_value(curve: Any, ref_width: str) -> float:
    if not isinstance(curve, dict):
        return 0.0
    v_ref = curve.get(ref_width)
    if isinstance(v_ref, (int, float)) and math.isfinite(float(v_ref)) and float(v_ref) > 0.0:
        return float(v_ref)
    pos = [
        float(x) for x in curve.values()
        if isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > 0.0
    ]
    return (sum(pos) / float(len(pos))) if pos else 0.0


def _curve_pair_ratio(ds_curve: Any, fisher_curve: Any, ref_width: str) -> float | None:
    """Compute dimensionless ``D_ds(w) / D_fisher(w)`` at ``ref_width`` (or nearest shared positive width)."""
    if not isinstance(ds_curve, dict) or not isinstance(fisher_curve, dict):
        return None
    d_ref = ds_curve.get(ref_width)
    f_ref = fisher_curve.get(ref_width)
    if (
        isinstance(d_ref, (int, float)) and isinstance(f_ref, (int, float))
        and math.isfinite(float(d_ref)) and math.isfinite(float(f_ref))
        and float(d_ref) > 0.0 and float(f_ref) > 0.0
    ):
        r = float(d_ref) / float(f_ref)
        return r if (math.isfinite(r) and r > 0.0) else None
    common = [
        w for w in WIDTH_ORDER
        if w in ds_curve and w in fisher_curve
        and isinstance(ds_curve[w], (int, float)) and isinstance(fisher_curve[w], (int, float))
        and math.isfinite(float(ds_curve[w])) and math.isfinite(float(fisher_curve[w]))
        and float(ds_curve[w]) > 0.0 and float(fisher_curve[w]) > 0.0
    ]
    if common:
        ref_b = float(WIDTH_BITS.get(ref_width, 3.0))
        w_pick = min(common, key=lambda wk: abs(float(WIDTH_BITS[wk]) - ref_b))
        r = float(ds_curve[w_pick]) / float(fisher_curve[w_pick])
        return r if (math.isfinite(r) and r > 0.0) else None
    dv = _curve_ref_value(ds_curve, ref_width)
    fv = _curve_ref_value(fisher_curve, ref_width)
    if dv > 0.0 and fv > 0.0:
        r = dv / fv
        return r if (math.isfinite(r) and r > 0.0) else None
    return None


def _geom_mean(vals: list[float]) -> float:
    if len(vals) == 1:
        return float(vals[0])
    return math.exp(sum(math.log(max(float(v), 1e-300)) for v in vals) / float(len(vals)))


def _select_nearest_neighbors(candidates: list[dict[str, Any]], target_layer: int | None) -> list[dict[str, Any]]:
    if target_layer is None or not candidates:
        return []
    min_dist = min(abs(int(c["layer"]) - int(target_layer)) for c in candidates)
    return sorted(
        [c for c in candidates if abs(int(c["layer"]) - int(target_layer)) == min_dist],
        key=lambda c: (int(c["layer"]), str(c["task_id"])),
    )


def _format_measured_kl_compact(measured: dict[str, float]) -> str:
    parts = [f"{w}: {float(measured[w]):.6f}" for w in WIDTH_ORDER if w in measured]
    return "{" + ", ".join(parts) + "}"


def summarize_damage_scale_chaos(ds_doc: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Audit all tasks/core_groups in ``ds_doc`` for butterfly-chaos masking.

    Returns ``(chaos_masked_records, total_tasks)`` sorted deterministically by ``(layer, task_id)``.
    """
    validate_damage_scale_doc(ds_doc)
    ds_units = ds_doc["units"]
    core_groups = ds_doc.get("core_groups") if isinstance(ds_doc.get("core_groups"), dict) else {}
    grouped_members: set[str] = set()
    masked: list[dict[str, Any]] = []
    total_tasks = 0

    for gid in sorted(str(k) for k in core_groups.keys()):
        grp = core_groups[gid]
        if not isinstance(grp, dict):
            continue
        members = [str(m) for m in (grp.get("members") or ()) if str(m)]
        kl_map = grp.get("kl")
        if not members or not isinstance(kl_map, dict) or not kl_map:
            continue
        grouped_members.update(members)
        total_tasks += 1
        layer, role = _parse_task_layer_role(gid)
        if layer is None and grp.get("layer") is not None:
            layer = int(grp["layer"])
        if role == gid and grp.get("role"):
            role = f"role.{grp['role']}"
        diag = diagnose_damage_scale_fit(kl_map)
        if diag["chaos_masked"]:
            masked.append({
                "task_id": gid,
                "layer": layer,
                "role": role,
                "reason": str(diag["chaos_reason"]),
                "n_anchors": int(diag["n_anchors"]),
                "r2": round(float(diag["r2"]), 6),
                "chaos_floor_c": round(float(diag["C"]), 8),
                "max_marg": round(float(diag["max_marg"]), 8),
                "snr": (round(float(diag["snr"]), 6) if math.isfinite(float(diag["snr"])) else None),
                "measured": {str(wk): round(float(wv), 10) for wk, wv in diag["measured"].items()},
            })

    for uid_s in sorted(str(u) for u in ds_units.keys()):
        if uid_s in grouped_members:
            continue
        total_tasks += 1
        allowed_w = HEAD_ALLOWED_20 if uid_s == "head" else None
        layer, role = _parse_task_layer_role(uid_s)
        diag = diagnose_damage_scale_fit(ds_units[uid_s], allowed_widths=allowed_w)
        if diag["chaos_masked"]:
            masked.append({
                "task_id": uid_s,
                "layer": layer,
                "role": role,
                "reason": str(diag["chaos_reason"]),
                "n_anchors": int(diag["n_anchors"]),
                "r2": round(float(diag["r2"]), 6),
                "chaos_floor_c": round(float(diag["C"]), 8),
                "max_marg": round(float(diag["max_marg"]), 8),
                "snr": (round(float(diag["snr"]), 6) if math.isfinite(float(diag["snr"])) else None),
                "measured": {str(wk): round(float(wv), 10) for wk, wv in diag["measured"].items()},
            })

    masked.sort(key=lambda r: (r["layer"] if r["layer"] is not None else -1, str(r["task_id"])))
    return masked, total_tasks


def _emit_damage_scale_chaos_warning(chaos_list: list[dict[str, Any]], *, total_tasks: int) -> None:
    """Emit a loud, clear stderr warning block whenever one or more tasks are butterfly-chaos masked."""
    if not chaos_list:
        return
    print(
        f"[fitq damage-scale] WARNING: butterfly-chaos masked {len(chaos_list)}/{int(total_tasks)} task(s); "
        "automap will automatically apply neighbor-ratio-scaled Fisher fallback:",
        file=sys.stderr,
        flush=True,
    )
    for rec in chaos_list:
        snr_s = f"{float(rec['snr']):.3f}" if rec.get("snr") is not None else "inf"
        meas_s = _format_measured_kl_compact(rec.get("measured") or {})
        print(
            f"  - {rec['task_id']}: reason={rec['reason']}, R2={float(rec['r2']):+.4f}, "
            f"C={float(rec['chaos_floor_c']):.6f}, SNR={snr_s}, measured={meas_s}",
            file=sys.stderr,
            flush=True,
        )


def _group_fisher_summary(
    members: list[str],
    base_curves: dict[str, dict[str, float]],
    numels: dict[str, Any],
    ref_width: str,
) -> tuple[dict[str, float], list[float], float, bool]:
    """Compute a core group's aggregate Fisher curve, member shares weights, weight sum, and positive flag."""
    grp_fisher: dict[str, float] = {}
    for w in WIDTH_ORDER:
        vals_w = [
            float(base_curves[m][w])
            for m in members
            if isinstance(base_curves.get(m), dict)
            and w in base_curves[m]
            and isinstance(base_curves[m][w], (int, float))
            and math.isfinite(float(base_curves[m][w]))
            and float(base_curves[m][w]) >= 0.0
        ]
        if vals_w:
            grp_fisher[w] = sum(vals_w)
    weights = [_curve_ref_value(base_curves.get(m), ref_width) for m in members]
    w_sum = sum(weights)
    has_fisher = _has_positive_curve(grp_fisher)
    if w_sum <= 1e-18:
        weights = [max(1.0, float(numels.get(m, 1.0))) for m in members]
        w_sum = sum(weights)
    return grp_fisher, weights, w_sum, has_fisher


def _distribute_group_curve(
    out: dict[str, dict[str, float]],
    members: list[str],
    weights: list[float],
    w_sum: float,
    grp_curve: dict[str, float],
) -> None:
    denom = max(float(w_sum), 1e-30)
    for m_uid, w_m in zip(members, weights):
        share = float(w_m) / denom
        out[m_uid] = clamp_monotone_curve(
            {wk: round(float(val) * share, 10) for wk, val in grp_curve.items()}, fmt="2.0"
        )


def apply_damage_scale_to_curves(
    base_curves: dict[str, dict[str, float]],
    ds_doc: dict[str, Any],
    *,
    ref_width: str = "fq3",
    diagnostics_out: list[dict[str, Any]] | None = None,
    warnings_out: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Build calibrated full-ladder unit damage curves from ``ds_doc`` with butterfly-chaos fallback.

    Pass 1 fits every core group and non-grouped unit via ``diagnose_damage_scale_fit`` and records
    each valid task's ``D_ds(ref_width) / D_fisher(ref_width)`` amplification ratio.
    Pass 2 repairs any butterfly-chaos-masked task (``zero_slope``, ``negative_r2``, or ``low_snr``):
      - When positive ``base_curves`` Fisher data exists: scales the masked task's Fisher curve by
        the nearest valid same-role neighbor's ``DS / Fisher`` ratio (geometric mean if equidistant;
        falling back to nearest valid coarse-family neighbor, then ``1.0`` unscaled Fisher).
      - When no positive ``base_curves`` Fisher data exists (pure Pass 0.5): uses the nearest valid
        same-role neighbor's Pass 0.5 curve (scaled by ``numel`` ratio when known; geometric mean
        if equidistant), or zeros tagged ``zero_no_fallback`` if no valid neighbor exists.

    Optionally appends one structured diagnostic dict per repaired task to ``diagnostics_out`` and
    one concise ASCII warning string per repaired task to ``warnings_out``.
    """
    validate_damage_scale_doc(ds_doc)
    out: dict[str, dict[str, float]] = {uid: dict(c) for uid, c in base_curves.items()}
    ds_units = ds_doc["units"]
    core_groups = ds_doc.get("core_groups") if isinstance(ds_doc.get("core_groups"), dict) else {}

    grouped_members: set[str] = set()
    valid_neighbors: list[dict[str, Any]] = []
    masked_tasks: list[dict[str, Any]] = []

    # Pass 1: fit all core groups and standalone units, collecting valid DS/Fisher amplification ratios
    for gid in sorted(str(k) for k in core_groups.keys()):
        grp = core_groups[gid]
        if not isinstance(grp, dict):
            continue
        members = [str(m) for m in (grp.get("members") or ()) if str(m)]
        kl_map = grp.get("kl")
        if not members or not isinstance(kl_map, dict) or not kl_map:
            continue
        grouped_members.update(members)
        numels = grp.get("member_numels") if isinstance(grp.get("member_numels"), dict) else {}
        grp_numel = sum(max(1, int(numels.get(m, 1))) for m in members) if numels else None
        layer, role = _parse_task_layer_role(gid)
        if layer is None and grp.get("layer") is not None:
            layer = int(grp["layer"])
        if role == gid and grp.get("role"):
            role = f"role.{grp['role']}"
        family = _coarse_task_family(role)

        diag = diagnose_damage_scale_fit(kl_map)
        grp_fisher, weights, w_sum, has_fisher = _group_fisher_summary(members, base_curves, numels, ref_width)
        if not diag["chaos_masked"]:
            _distribute_group_curve(out, members, weights, w_sum, diag["curve"])
            if layer is not None:
                valid_neighbors.append({
                    "task_id": gid,
                    "layer": int(layer),
                    "role": role,
                    "family": family,
                    "kind": "core_group",
                    "curve": diag["curve"],
                    "numel": grp_numel,
                    "ratio": (_curve_pair_ratio(diag["curve"], grp_fisher, ref_width) if has_fisher else None),
                })
        else:
            masked_tasks.append({
                "task_id": gid,
                "layer": layer,
                "role": role,
                "family": family,
                "kind": "core_group",
                "diag": diag,
                "members": members,
                "numels": numels,
                "numel": grp_numel,
                "grp_fisher": grp_fisher,
                "weights": weights,
                "w_sum": w_sum,
                "has_fisher": has_fisher,
            })

    for uid_s in sorted(str(u) for u in ds_units.keys()):
        if uid_s in grouped_members:
            continue
        raw_kl = ds_units[uid_s]
        allowed_w = HEAD_ALLOWED_20 if uid_s == "head" else None
        layer, role = _parse_task_layer_role(uid_s)
        family = _coarse_task_family(role)
        diag = diagnose_damage_scale_fit(raw_kl, allowed_widths=allowed_w)
        bc = base_curves.get(uid_s)
        has_fisher = _has_positive_curve(bc)
        if not diag["chaos_masked"]:
            out[uid_s] = diag["curve"]
            if layer is not None:
                valid_neighbors.append({
                    "task_id": uid_s,
                    "layer": int(layer),
                    "role": role,
                    "family": family,
                    "kind": "unit",
                    "curve": diag["curve"],
                    "numel": None,
                    "ratio": (_curve_pair_ratio(diag["curve"], bc, ref_width) if has_fisher else None),
                })
        else:
            masked_tasks.append({
                "task_id": uid_s,
                "layer": layer,
                "role": role,
                "family": family,
                "kind": "unit",
                "diag": diag,
                "numel": None,
                "has_fisher": has_fisher,
            })

    # Pass 2: repair chaos-masked tasks in deterministic (layer, task_id) order
    masked_tasks.sort(key=lambda t: (t["layer"] if t["layer"] is not None else -1, str(t["task_id"])))
    for t in masked_tasks:
        tid = str(t["task_id"])
        diag = t["diag"]
        raw_curve = diag["curve"]
        d_fq3_raw = float(raw_curve[ref_width]) if ref_width in raw_curve else _curve_ref_value(raw_curve, ref_width)
        fallback_mode: str
        neighbor_sources: list[str] = []
        ratio: float | None = None
        d_fq3_after = 0.0

        if t["has_fisher"]:
            same_role_cands = [
                c for c in valid_neighbors
                if c["role"] == t["role"] and c["ratio"] is not None and float(c["ratio"]) > 0.0
            ]
            nbrs = _select_nearest_neighbors(same_role_cands, t["layer"])
            if nbrs:
                ratio = _geom_mean([float(c["ratio"]) for c in nbrs])
                fallback_mode = "neighbor_ratio_same_role"
                neighbor_sources = [str(c["task_id"]) for c in nbrs]
            else:
                fam_cands = (
                    [
                        c for c in valid_neighbors
                        if c["family"] == t["family"] and c["ratio"] is not None and float(c["ratio"]) > 0.0
                    ]
                    if t["family"] != "head"
                    else []
                )
                nbrs_fam = _select_nearest_neighbors(fam_cands, t["layer"])
                if nbrs_fam:
                    ratio = _geom_mean([float(c["ratio"]) for c in nbrs_fam])
                    fallback_mode = "neighbor_ratio_family"
                    neighbor_sources = [str(c["task_id"]) for c in nbrs_fam]
                else:
                    ratio = 1.0
                    fallback_mode = "unscaled_fisher"
                    neighbor_sources = []

            if t["kind"] == "unit":
                bc = base_curves[tid]
                repaired = clamp_monotone_curve(
                    {w: round(float(val) * float(ratio), 10) for w, val in bc.items()}, fmt="2.0"
                )
                out[tid] = repaired
                d_fq3_after = float(repaired[ref_width]) if ref_width in repaired else _curve_ref_value(repaired, ref_width)
            else:
                scaled_grp = clamp_monotone_curve(
                    {w: round(float(val) * float(ratio), 10) for w, val in t["grp_fisher"].items()}, fmt="2.0"
                )
                _distribute_group_curve(out, t["members"], t["weights"], t["w_sum"], scaled_grp)
                d_fq3_after = float(scaled_grp[ref_width]) if ref_width in scaled_grp else _curve_ref_value(scaled_grp, ref_width)
        else:
            same_role_ds = [
                c for c in valid_neighbors
                if c["role"] == t["role"] and _has_positive_curve(c["curve"])
            ]
            nbrs = _select_nearest_neighbors(same_role_ds, t["layer"])
            if nbrs:
                fallback_mode = "neighbor_ds_curve"
                neighbor_sources = [str(c["task_id"]) for c in nbrs]
                scales = [
                    (float(t["numel"]) / float(c["numel"]))
                    if (t["numel"] and c["numel"] and float(c["numel"]) > 0.0)
                    else 1.0
                    for c in nbrs
                ]
                ratio = _geom_mean(scales)
                target_ws = tuple(raw_curve.keys())
                comb_raw: dict[str, float] = {}
                for w in target_ws:
                    vals = [float(c["curve"].get(w, 0.0)) * sc for c, sc in zip(nbrs, scales)]
                    if all(v > 0.0 for v in vals):
                        comb_v = _geom_mean(vals)
                    else:
                        comb_v = sum(vals) / float(len(vals))
                    comb_raw[w] = round(max(0.0, float(comb_v)), 10)
                repaired = clamp_monotone_curve(comb_raw, fmt="2.0")
                if t["kind"] == "unit":
                    out[tid] = repaired
                else:
                    num_weights = [max(1.0, float(t["numels"].get(m, 1.0))) for m in t["members"]]
                    _distribute_group_curve(out, t["members"], num_weights, sum(num_weights), repaired)
                d_fq3_after = float(repaired[ref_width]) if ref_width in repaired else _curve_ref_value(repaired, ref_width)
            else:
                fallback_mode = "zero_no_fallback"
                neighbor_sources = []
                ratio = None
                zero_curve = {w: 0.0 for w in raw_curve.keys()}
                if t["kind"] == "unit":
                    out[tid] = zero_curve
                else:
                    for m_uid in t["members"]:
                        out[m_uid] = dict(zero_curve)
                d_fq3_after = 0.0

        snr_val = float(diag["snr"])
        rec: dict[str, Any] = {
            "task_id": tid,
            "layer": t["layer"],
            "role": str(t["role"]),
            "reason": str(diag["chaos_reason"]),
            "r2": round(float(diag["r2"]), 6),
            "chaos_floor_c": round(float(diag["C"]), 8),
            "max_marg": round(float(diag["max_marg"]), 8),
            "snr": (round(snr_val, 6) if math.isfinite(snr_val) else None),
            "measured": {str(wk): round(float(wv), 10) for wk, wv in diag["measured"].items()},
            "fallback_mode": fallback_mode,
            "neighbor_sources": list(neighbor_sources),
            "scale_ratio": (round(float(ratio), 6) if (ratio is not None and math.isfinite(float(ratio))) else None),
            "d_fq3_raw": round(float(d_fq3_raw), 10),
            "d_fq3_after": round(float(d_fq3_after), 10),
        }
        if diagnostics_out is not None:
            diagnostics_out.append(rec)
        if warnings_out is not None:
            snr_s = f"{snr_val:.3f}" if math.isfinite(snr_val) else "inf"
            if neighbor_sources:
                via_s = f" via {','.join(neighbor_sources)}"
            else:
                via_s = ""
            if fallback_mode == "neighbor_ds_curve":
                ratio_s = f"scale={float(ratio or 1.0):.2f}x"
            elif ratio is not None:
                ratio_s = f"ratio={float(ratio):.2f}x"
            else:
                ratio_s = "no Fisher base or valid neighbor"
            warnings_out.append(
                f"damage-scale butterfly-chaos masked {tid} "
                f"(reason={rec['reason']}, R2={float(diag['r2']):+.4f}, C={float(diag['C']):.4f}, SNR={snr_s}); "
                f"fallback={fallback_mode}{via_s} ({ratio_s}, D_{ref_width}: {d_fq3_raw:.6f} -> {d_fq3_after:.6f})"
            )

    return out
