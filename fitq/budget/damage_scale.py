# SPDX-License-Identifier: Apache-2.0
"""Optional Pass 0.5 multi-width empirical forward-KL damage-scale calibration (``fitq damage-scale``).

Measures exact full-vocabulary forward KL ``KL(P_clean || P_pert)`` across multiple rotated stand-in
widths per unit using pure-forward ``torch.no_grad()`` wavefront streaming over ``LayerPrefetcher``:

  - Separate ``experts.gate_up`` and ``experts.down`` curves per MoE layer, plus dense/attn/shared
    core units and ``lm_head``, reusing FITQ's exact ``_rotated_standin_3d_multi`` /
    ``_rotated_standin_2d_multi`` and canonical ``inspect_model`` unit naming.
  - Fits the physics-based 3-parameter router-flip + Fisher model
    ``KL(w) = C + b * sqrt(WIDTH_MSE[w]) + a * WIDTH_MSE[w]`` (``C, b, a >= 0``) via exact
    relative-weighted non-negative least squares (W-NNLS) over wide-span anchors including ``fq6``,
    producing smooth, strictly monotone marginal curves ``D(w) = b * sqrt(MSE) + a * MSE`` free of
    flat-clamp or cap artifacts.
  - Supports multi-pass looped architectures bit-exactly by spawning perturbed branches on each
    layer's first visit (``pass_i == 0``), re-applying identical rotated stand-in weights in-place
    on subsequent loop passes (``pass_i > 0``), and checkpointing clean entry states by first
    application index.
  - Streams 3D CUDA BF16 routed-expert stand-ins chunk-by-chunk across all widths in a single RHT
    pass with zero full-size 3D stand-in allocation.
  - Optionally computes true allocated operating router-margin noise ``sigma_l`` via a fast
    unit-level allocation + one allocated shadow forward pass (``--target-bpw`` / ``--sigma-bpw-grid``),
    eliminating uniform-bpw assumptions and enabling multi-node deterministic ``fisher_sens`` shards.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from fitq.budget.damage_scale_exec import (
    _advance_branches_batched,
    _choose_wavefront_capacities,
    _extract_scored_final,
    _plain8_standin,
    _reapply_task_branches,
    _resolve_alloc_width_tag,
    _run_allocated_sigma_pass,
    _run_layer_rows,
    _say,
    _score_final_hiddens,
    _score_head_widths,
    _spawn_expert_task_streaming,
    _spawn_task_branches,
)
from fitq.budget.fisher_math import clamp_monotone_curve, compute_next_token_masks
from fitq.budget.inspect_model import AllocUnit, inspect_model
from fitq.budget.probe_math import HEAD_ALLOWED_20, PROBE_SPECS_20
from fitq.budget.rules import PLAIN8_PINNED_ROLES, SENS_WIDTH_ALIAS, WIDTH_BITS, WIDTH_MSE, WIDTH_ORDER
from fitq.convert.runner import maths_device
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.compat import (
    configure_unified_cuda_allocator,
    disable_matmul_tf32,
    is_unified_memory_device,
    release_unified_cuda_cache,
)

DAMAGE_SCALE_FORMAT: str = "fitq-damage-scale/1"
DEFAULT_EXPERT_WIDTHS: tuple[str, ...] = ("fq0p75", "fq1p5", "fq3", "fq6")
DEFAULT_CORE_WIDTHS: tuple[str, ...] = ("fq1", "fq3", "fq6")
DEFAULT_MAX_ROWS: int = 16
DEFAULT_MAX_TOKENS: int = 2048
DEFAULT_FWD_BS: int = 8
DEFAULT_SIGMA_CALIB_ROWS: int = 8
VALID_CORE_GRANULARITIES: tuple[str, ...] = ("layer_role", "unit")
VALID_SHARD_MODES: tuple[str, ...] = ("auto", "task", "width")
_WNNLS_REL_EPS_CAP: float = 1e-5
_WNNLS_REL_EPS_FLOOR: float = 1e-12
_WNNLS_REL_EPS_SCALE: float = 1e-3


class DamageScaleError(ValueError):
    """Hard refusal for invalid damage-scale options, malformed schemas, or non-finite measurements."""


def canonicalize_width(raw: str, *, allow_plain8: bool = False) -> str:
    """Normalize a width spelling (e.g. ``'1.25'``, ``'fq1p25'``) to canonical FITQ 2.0 width key."""
    key = str(raw).strip().lower()
    if key.endswith("_eq"):
        key = key[:-3]
    cw = SENS_WIDTH_ALIAS.get(key)
    if cw is None or cw not in WIDTH_BITS:
        raise DamageScaleError(f"unsupported width {raw!r}; expected one of {', '.join(WIDTH_ORDER)}")
    if cw == "8" and not allow_plain8:
        raise DamageScaleError("width '8' (plain8) has no stand-in probe spec; use fq0p5..fq6")
    if cw != "8" and f"{cw}_eq" not in PROBE_SPECS_20:
        raise DamageScaleError(f"width {cw!r} has no stand-in probe spec in PROBE_SPECS_20")
    return cw


def resolve_anchor_widths(
    raw_widths: str | list[str] | tuple[str, ...] | None,
    *,
    default_widths: tuple[str, ...],
    min_width: str | None = None,
    label: str = "widths",
) -> tuple[str, ...]:
    """Parse comma-separated anchor widths, filter by optional ``min_width``, and sort in ``WIDTH_ORDER``."""
    if raw_widths is None:
        toks = list(default_widths)
    elif isinstance(raw_widths, str):
        toks = [t.strip() for t in raw_widths.split(",") if t.strip()]
    else:
        toks = [t.strip() for x in raw_widths for t in str(x).split(",") if t.strip()]
    if not toks:
        raise DamageScaleError(f"--{label}: must specify at least one width")
    seen = {canonicalize_width(t) for t in toks}
    if min_width is not None and str(min_width).strip() != "":
        min_w = canonicalize_width(min_width)
        min_b = float(WIDTH_BITS[min_w])
        seen = {w for w in seen if float(WIDTH_BITS[w]) >= min_b - 1e-9}
        if not seen:
            raise DamageScaleError(
                f"--{label}: all widths filtered out by minimum width {min_w!r}"
            )
    return tuple(w for w in WIDTH_ORDER if w in seen)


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
    target_ws = tuple(allowed_widths) if allowed_widths is not None else WIDTH_ORDER
    c_term = 0.0 if subtract_chaos_floor else c_hat
    out: dict[str, float] = {}
    for w in target_ws:
        mw = float(WIDTH_MSE[w])
        val = c_term + b_hat * math.sqrt(mw) + a_hat * mw
        out[w] = round(max(0.0, float(val)), 10)
    return clamp_monotone_curve(out, fmt="2.0")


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
            for k in ("n_rows", "max_tokens", "seed", "valid_tokens", "scored_tokens", "domains", "n_layers", "n_experts")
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


def _has_positive_curve(curve: Any) -> bool:
    if not isinstance(curve, dict):
        return False
    return any(isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0 for v in curve.values())


def apply_damage_scale_to_curves(
    base_curves: dict[str, dict[str, float]],
    ds_doc: dict[str, Any],
    *,
    ref_width: str = "fq3",
) -> dict[str, dict[str, float]]:
    """Build calibrated full-ladder unit damage curves from ``ds_doc`` while preserving Fisher within-group ratios.

    For units measured directly in ``ds_doc["units"]`` (every routed-expert ``gate_up`` / ``down``,
    ``head``, and individual core units), builds ``D_u(w)`` directly via ``build_damage_scale_curve``.
    When ``ds_doc`` used ``core_granularity == "layer_role"``, splits each core group's calibrated
    curve across its member units using the relative Fisher mass from ``base_curves`` (falling back
    to ``member_numels`` if Fisher curves are absent or zero). If a chaos-dominated unit/group yields
    zero measurable positive slope above its chaos floor (``b == a == 0``), retains its positive
    ``base_curves`` Fisher entry when available instead of overwriting it with all zeros. Any unit
    absent from ``ds_doc`` retains its ``base_curves`` entry unchanged.
    """
    validate_damage_scale_doc(ds_doc)
    out: dict[str, dict[str, float]] = {uid: dict(c) for uid, c in base_curves.items()}
    ds_units = ds_doc["units"]
    core_groups = ds_doc.get("core_groups") if isinstance(ds_doc.get("core_groups"), dict) else {}

    grouped_members: set[str] = set()
    for _gid, grp in core_groups.items():
        if not isinstance(grp, dict):
            continue
        members = [str(m) for m in (grp.get("members") or ()) if str(m)]
        kl_map = grp.get("kl")
        if not members or not isinstance(kl_map, dict) or not kl_map:
            continue
        grp_curve = build_damage_scale_curve(kl_map)
        if not _has_positive_curve(grp_curve):
            for m_uid in members:
                if not _has_positive_curve(base_curves.get(m_uid)):
                    out[m_uid] = dict(grp_curve)
                grouped_members.add(m_uid)
            continue
        numels = grp.get("member_numels") if isinstance(grp.get("member_numels"), dict) else {}
        weights: list[float] = []
        for m_uid in members:
            bc = base_curves.get(m_uid)
            fv = 0.0
            if isinstance(bc, dict):
                v_ref = bc.get(ref_width)
                if isinstance(v_ref, (int, float)) and math.isfinite(float(v_ref)) and float(v_ref) > 0.0:
                    fv = float(v_ref)
                else:
                    pos = [float(x) for x in bc.values() if isinstance(x, (int, float)) and float(x) > 0.0]
                    if pos:
                        fv = sum(pos) / float(len(pos))
            weights.append(fv)
        w_sum = sum(weights)
        if w_sum <= 1e-18:
            weights = [max(1.0, float(numels.get(m_uid, 1.0))) for m_uid in members]
            w_sum = sum(weights)
        for m_uid, w_m in zip(members, weights):
            share = float(w_m) / max(w_sum, 1e-30)
            out[m_uid] = clamp_monotone_curve(
                {wk: round(float(val) * share, 10) for wk, val in grp_curve.items()}, fmt="2.0"
            )
            grouped_members.add(m_uid)

    for uid, raw_kl in ds_units.items():
        uid_s = str(uid)
        if uid_s in grouped_members:
            continue
        allowed_w = HEAD_ALLOWED_20 if uid_s == "head" else None
        curve = build_damage_scale_curve(raw_kl, allowed_widths=allowed_w)
        if (not _has_positive_curve(curve)) and _has_positive_curve(base_curves.get(uid_s)):
            continue
        out[uid_s] = curve
    return out


# ---------------------------------------------------------------------------------------------------- Wavefront planning
def _plan_layer_tasks(
    units_by_layer: dict[int, list[AllocUnit]],
    *,
    widths_expert: tuple[str, ...],
    widths_core: tuple[str, ...],
    core_granularity: str,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Build per-layer perturbation tasks and optional ``core_groups`` metadata."""
    tasks_by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    core_groups: dict[str, dict[str, Any]] = {}
    for l_i in sorted(units_by_layer.keys()):
        layer_us = [u for u in units_by_layer[l_i] if u.role not in PLAIN8_PINNED_ROLES]
        ex_us = [u for u in layer_us if u.is_expert]
        core_us = [u for u in layer_us if not u.is_expert]
        # Routed experts are ALWAYS measured separately (gate_up vs down)
        for u in ex_us:
            tasks_by_layer[l_i].append({
                "task_id": u.uid,
                "layer": l_i,
                "kind": "expert",
                "units": [u],
                "widths": widths_expert,
            })
        if core_granularity == "unit" or not core_us:
            for u in core_us:
                tasks_by_layer[l_i].append({
                    "task_id": u.uid,
                    "layer": l_i,
                    "kind": "core_unit",
                    "units": [u],
                    "widths": widths_core,
                })
        else:
            by_role: dict[str, list[AllocUnit]] = defaultdict(list)
            for u in core_us:
                by_role[str(u.role)].append(u)
            for role in sorted(by_role.keys()):
                members = by_role[role]
                if len(members) == 1:
                    u = members[0]
                    tasks_by_layer[l_i].append({
                        "task_id": u.uid,
                        "layer": l_i,
                        "kind": "core_unit",
                        "units": [u],
                        "widths": widths_core,
                    })
                else:
                    gid = f"L{l_i}.role.{role}"
                    core_groups[gid] = {
                        "layer": int(l_i),
                        "role": str(role),
                        "members": [m.uid for m in members],
                        "member_numels": {m.uid: int(m.numel) for m in members},
                        "kl": {},
                    }
                    tasks_by_layer[l_i].append({
                        "task_id": gid,
                        "layer": l_i,
                        "kind": "core_group",
                        "units": members,
                        "widths": widths_core,
                    })
    return tasks_by_layer, core_groups


def _partition_wavefronts(
    tasks_by_layer: dict[int, list[dict[str, Any]]],
    max_branches: int,
) -> list[dict[str, Any]]:
    """Pack ordered layer tasks into bounded wavefronts without splitting a single task across wavefronts."""
    cap = max(1, int(max_branches))
    wavefronts: list[dict[str, Any]] = []
    cur_tasks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    cur_cnt = 0
    cur_start: int | None = None

    for l_i in sorted(tasks_by_layer.keys()):
        for task in tasks_by_layer[l_i]:
            n_b = len(task["widths"])
            if cur_cnt > 0 and cur_cnt + n_b > cap:
                assert cur_start is not None
                wavefronts.append({"start_layer": cur_start, "tasks_by_layer": dict(cur_tasks), "n_branches": cur_cnt})
                cur_tasks = defaultdict(list)
                cur_cnt = 0
                cur_start = None
            if cur_start is None:
                cur_start = l_i
            cur_tasks[l_i].append(task)
            cur_cnt += n_b

    if cur_cnt > 0 and cur_start is not None:
        wavefronts.append({"start_layer": cur_start, "tasks_by_layer": dict(cur_tasks), "n_branches": cur_cnt})
    return wavefronts


# ---------------------------------------------------------------------------------------------------- Sharding & merge
def _parse_damage_scale_shard(
    shard: str | None,
    shard_index: int | None,
    shard_count: int | None,
) -> tuple[int, int] | None:
    """Parse ``--shard K/N`` or ``--shard-index K --shard-count N`` with fail-closed validation."""
    has_spec = shard is not None and str(shard).strip() != ""
    has_pair = (shard_index is not None) or (shard_count is not None)
    if not has_spec and not has_pair:
        return None
    spec_pair: tuple[int, int] | None = None
    if has_spec:
        parts = str(shard).strip().split("/")
        if len(parts) != 2:
            raise DamageScaleError(f"--shard {shard!r}: expected 'INDEX/COUNT' (e.g. 0/4)")
        try:
            k_s, n_s = int(parts[0].strip()), int(parts[1].strip())
        except ValueError:
            raise DamageScaleError(f"--shard {shard!r}: index and count must be integers") from None
        spec_pair = (k_s, n_s)
    explicit_pair: tuple[int, int] | None = None
    if has_pair:
        if shard_index is None or shard_count is None:
            raise DamageScaleError("--shard-index and --shard-count must be supplied together")
        explicit_pair = (int(shard_index), int(shard_count))
    if spec_pair is not None and explicit_pair is not None and spec_pair != explicit_pair:
        raise DamageScaleError(
            f"--shard {spec_pair[0]}/{spec_pair[1]} conflicts with "
            f"--shard-index {explicit_pair[0]} --shard-count {explicit_pair[1]}"
        )
    idx, cnt = spec_pair if spec_pair is not None else explicit_pair  # type: ignore[misc]
    if cnt < 1 or idx < 0 or idx >= cnt:
        raise DamageScaleError(f"invalid shard {idx}/{cnt}: require count >= 1 and 0 <= index < count")
    return idx, cnt


def _partition_tasks_for_shard(
    tasks_by_layer: dict[int, list[dict[str, Any]]],
    *,
    widths_expert: tuple[str, ...],
    widths_core: tuple[str, ...],
    first_app_of_layer: dict[int, int],
    total_apps: int,
    shard_index: int,
    shard_count: int,
    shard_mode: str = "auto",
) -> tuple[dict[int, list[dict[str, Any]]], tuple[str, ...], str]:
    """Deterministically partition tasks/widths for shard ``shard_index/shard_count``.

    Returns ``(shard_tasks_by_layer, shard_head_widths, resolved_mode)``.
      - ``"task"`` (default for ``"auto"``): LPT-balances tasks across shards weighted by propagation
        depth ``(total_apps - first_app) * len(widths)`` so all widths of a unit stay together for
        1-pass chunked RHT streaming; falls back to single-width sub-tasks only if ``shard_count``
        exceeds total tasks. Shard 0 owns ``lm_head``.
      - ``"width"``: partitions expert and core/head anchor widths round-robin across shards.
    """
    mode_raw = str(shard_mode or "auto").strip().lower()
    if mode_raw not in VALID_SHARD_MODES:
        raise DamageScaleError(f"--shard-mode must be one of {VALID_SHARD_MODES}, got {shard_mode!r}")
    eff_mode = "task" if mode_raw == "auto" else mode_raw

    if shard_count <= 1:
        return tasks_by_layer, widths_core, eff_mode

    if eff_mode == "width":
        max_w = max(len(widths_expert), len(widths_core))
        if shard_count > max_w:
            raise DamageScaleError(
                f"--shard-mode width with shard_count={shard_count} exceeds max width count {max_w}; "
                "use --shard-mode task for more workers than anchor widths"
            )
        exp_keep = {w for i, w in enumerate(widths_expert) if i % shard_count == shard_index}
        core_keep = {w for i, w in enumerate(widths_core) if i % shard_count == shard_index}
        sh_tasks: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for l_i in sorted(tasks_by_layer.keys()):
            for task in tasks_by_layer[l_i]:
                keep_set = exp_keep if task["kind"] == "expert" else core_keep
                sub_ws = tuple(w for w in task["widths"] if w in keep_set)
                if sub_ws:
                    sh_tasks[l_i].append({**task, "widths": sub_ws})
        sh_head = tuple(w for w in widths_core if w in core_keep)
        return dict(sh_tasks), sh_head, eff_mode

    # Balanced task mode (LPT scheduling by propagation depth * width count)
    flat_items: list[tuple[int, int, dict[str, Any]]] = []
    for l_i in sorted(tasks_by_layer.keys()):
        for t_ord, task in enumerate(tasks_by_layer[l_i]):
            flat_items.append((l_i, t_ord, task))

    if len(flat_items) < shard_count:
        # Fine-grained fallback: expand into single-width sub-tasks so every shard stays active
        expanded: list[tuple[int, int, dict[str, Any]]] = []
        ord_seq = 0
        for l_i, _t_ord, task in flat_items:
            for wk in task["widths"]:
                expanded.append((l_i, ord_seq, {**task, "widths": (wk,)}))
                ord_seq += 1
        flat_items = expanded

    if len(flat_items) < shard_count:
        raise DamageScaleError(
            f"--shard {shard_index}/{shard_count}: only {len(flat_items)} schedulable branches across model"
        )

    weighted = [
        (
            max(1, int(total_apps) - int(first_app_of_layer.get(l_i, 0))) * len(task["widths"]),
            int(l_i),
            int(t_ord),
            str(task["task_id"]),
            task,
        )
        for l_i, t_ord, task in flat_items
    ]
    weighted.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))

    loads = [0] * shard_count
    chosen: list[tuple[int, int, dict[str, Any]]] = []
    for wt_val, l_i, t_ord, _tid, task in weighted:
        target_s = min(range(shard_count), key=lambda s: (loads[s], s))
        loads[target_s] += wt_val
        if target_s == shard_index:
            chosen.append((l_i, t_ord, task))

    chosen.sort(key=lambda x: (x[0], x[1]))
    sh_tasks_out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for l_i, _t_ord, task in chosen:
        sh_tasks_out[l_i].append(task)
    sh_head = widths_core if shard_index == 0 else ()
    return dict(sh_tasks_out), sh_head, eff_mode


def merge_damage_scale_shards(
    shard_paths: list[Path | str] | tuple[Path | str, ...],
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Deterministically merge sharded ``fitq-damage-scale/1`` JSON files with strict fail-closed validation."""
    if not shard_paths:
        raise DamageScaleError("merge_damage_scale_shards: no shard files supplied")
    docs = [(Path(p), load_damage_scale_doc(p)) for p in shard_paths]

    first_p, ref = docs[0]
    ref_shard = ref.get("shard")
    if not isinstance(ref_shard, dict):
        raise DamageScaleError(f"{first_p}: missing 'shard' metadata; cannot merge unsharded document")
    try:
        sh_count = int(ref_shard["count"])
        sh_mode = str(ref_shard["mode"])
    except (KeyError, TypeError, ValueError):
        raise DamageScaleError(f"{first_p}: malformed 'shard' metadata {ref_shard!r}") from None
    if sh_count < 1:
        raise DamageScaleError(f"{first_p}: invalid shard count {sh_count}")

    seen_indices: set[int] = set()
    ref_meta = ref.get("meta") if isinstance(ref.get("meta"), dict) else {}
    top_keys_match = ("format", "fitq_format", "widths_expert", "widths_core", "min_expert", "min_core", "core_granularity")
    meta_keys_match = (
        "n_rows", "max_tokens", "seed", "rot_in_max", "n_layers", "n_experts",
        "selected_row_indices", "valid_tokens", "scored_tokens", "domains",
    )

    ordered_docs: list[tuple[int, Path, dict[str, Any]]] = []
    for sp, doc in docs:
        sh = doc.get("shard")
        if not isinstance(sh, dict):
            raise DamageScaleError(f"{sp}: missing 'shard' metadata")
        try:
            k_i = int(sh["index"])
            n_i = int(sh["count"])
            m_i = str(sh["mode"])
        except (KeyError, TypeError, ValueError):
            raise DamageScaleError(f"{sp}: malformed 'shard' metadata {sh!r}") from None
        if n_i != sh_count or m_i != sh_mode:
            raise DamageScaleError(
                f"{sp}: shard descriptor ({k_i}/{n_i}, mode={m_i!r}) mismatches "
                f"{first_p} (count={sh_count}, mode={sh_mode!r})"
            )
        if k_i < 0 or k_i >= sh_count:
            raise DamageScaleError(f"{sp}: shard index {k_i} out of range 0..{sh_count - 1}")
        if k_i in seen_indices:
            raise DamageScaleError(f"{sp}: duplicate shard index {k_i}/{sh_count}")
        seen_indices.add(k_i)

        for tk in top_keys_match:
            if doc.get(tk) != ref.get(tk):
                raise DamageScaleError(
                    f"{sp}: mismatch on {tk!r} ({doc.get(tk)!r} != {ref.get(tk)!r} from {first_p})"
                )
        d_meta = doc.get("meta") if isinstance(doc.get("meta"), dict) else {}
        for mk in meta_keys_match:
            if d_meta.get(mk) != ref_meta.get(mk):
                raise DamageScaleError(
                    f"{sp}: mismatch on meta.{mk!r} ({d_meta.get(mk)!r} != {ref_meta.get(mk)!r} from {first_p})"
                )
        ordered_docs.append((k_i, sp, doc))

    missing = sorted(set(range(sh_count)) - seen_indices)
    if missing:
        raise DamageScaleError(f"missing shard indices for count={sh_count}: {missing}")
    ordered_docs.sort(key=lambda t: t[0])

    # Merge core_groups first (fail closed on conflicting duplicate (gid, width))
    merged_core_groups: dict[str, dict[str, Any]] = {}
    grouped_members: set[str] = set()
    for _k_i, sp, doc in ordered_docs:
        cgs = doc.get("core_groups")
        if not isinstance(cgs, dict):
            continue
        for gid, grp in cgs.items():
            if not isinstance(grp, dict):
                continue
            members = [str(m) for m in (grp.get("members") or ())]
            numels = {str(m): int(v) for m, v in (grp.get("member_numels") or {}).items()}
            grouped_members.update(members)
            if gid not in merged_core_groups:
                merged_core_groups[gid] = {
                    "layer": int(grp["layer"]),
                    "role": str(grp["role"]),
                    "members": members,
                    "member_numels": numels,
                    "kl": {},
                }
            else:
                dst_g = merged_core_groups[gid]
                if dst_g["members"] != members or dst_g["member_numels"] != numels:
                    raise DamageScaleError(f"{sp}: core_group {gid!r} membership mismatch across shards")
            for wk, val in (grp.get("kl") or {}).items():
                if wk in merged_core_groups[gid]["kl"]:
                    raise DamageScaleError(f"{sp}: duplicate measurement for core_group {gid!r}[{wk!r}]")
                merged_core_groups[gid]["kl"][str(wk)] = round(float(val), 10)

    # Sort core_group widths along WIDTH_ORDER and build member numel splits identically to single-node runs
    units_out: dict[str, dict[str, float]] = {}
    for gid in sorted(merged_core_groups.keys()):
        grp = merged_core_groups[gid]
        grp["kl"] = {w: grp["kl"][w] for w in WIDTH_ORDER if w in grp["kl"]}
        tot_n = float(max(1, sum(int(grp["member_numels"].get(m, 1)) for m in grp["members"])))
        for m_uid in grp["members"]:
            sh = float(grp["member_numels"].get(m_uid, 1)) / tot_n
            units_out[m_uid] = {w: round(v * sh, 10) for w, v in grp["kl"].items()}

    # Merge non-grouped units (experts, standalone core units, head)
    raw_units: dict[str, dict[str, float]] = defaultdict(dict)
    for _k_i, sp, doc in ordered_docs:
        for uid, wmap in doc["units"].items():
            uid_s = str(uid)
            if uid_s in grouped_members:
                continue
            for wk, val in wmap.items():
                if wk in raw_units[uid_s]:
                    raise DamageScaleError(f"{sp}: duplicate measurement for unit {uid_s!r}[{wk!r}]")
                raw_units[uid_s][str(wk)] = round(float(val), 10)

    for uid_s, wmap in raw_units.items():
        units_out[uid_s] = {w: wmap[w] for w in WIDTH_ORDER if w in wmap}

    shard_elapsed = [float((d.get("meta") or {}).get("elapsed_s") or 0.0) for _, _, d in ordered_docs]
    tot_branches = sum(int((d.get("meta") or {}).get("total_branches") or 0) for _, _, d in ordered_docs)
    max_wf = max((int((d.get("meta") or {}).get("wavefronts") or 0) for _, _, d in ordered_docs), default=0)

    merged_meta = dict(ref_meta)
    merged_meta.update({
        "merged_from_shards": int(sh_count),
        "shard_mode": sh_mode,
        "total_branches": int(tot_branches),
        "wavefronts_max_per_shard": int(max_wf),
        "shard_elapsed_s_max": round(max(shard_elapsed, default=0.0), 2),
        "shard_elapsed_s_sum": round(sum(shard_elapsed), 2),
    })
    merged_meta.pop("layer_timings_sample", None)
    merged_meta.pop("wavefront_timings", None)

    merged_doc: dict[str, Any] = {
        "format": DAMAGE_SCALE_FORMAT,
        "schema": DAMAGE_SCALE_FORMAT,
        "fitq_format": str(ref.get("fitq_format") or "2.0"),
        "model": str(ref.get("model") or ""),
        "widths_expert": list(ref.get("widths_expert") or ()),
        "widths_core": list(ref.get("widths_core") or ()),
        "min_expert": ref.get("min_expert"),
        "min_core": ref.get("min_core"),
        "core_granularity": str(ref.get("core_granularity") or "layer_role"),
        "units": {k: units_out[k] for k in sorted(units_out.keys())},
        **({"core_groups": {k: merged_core_groups[k] for k in sorted(merged_core_groups.keys())}} if merged_core_groups else {}),
        "meta": merged_meta,
    }
    validate_damage_scale_doc(merged_doc, source=str(out_path or "merged"))
    out_str: str | None = None
    if out_path is not None:
        out_p = Path(out_path)
        if out_p.suffix.lower() != ".json":
            out_p = out_p / "damage_scale.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_p, merged_doc, indent=2, sort_keys=True, trailing_newline=True)
        out_str = str(out_p)
        _say(f"merged {sh_count} shards ({sh_mode}) -> {out_p} ({len(units_out)} units)")
    return {"path": out_str, "document": merged_doc}


# ---------------------------------------------------------------------------------------------------- Main production runner
def run_damage_scale(
    model_dir: Path | str,
    text_dir: Path | str,
    out_path: Path | str,
    *,
    device: str = "cuda",
    model_settings: str | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_tokens: int | str = DEFAULT_MAX_TOKENS,
    fwd_bs: int = DEFAULT_FWD_BS,
    min_expert: str | None = None,
    min_core: str | None = None,
    widths_expert: str | list[str] | tuple[str, ...] | None = None,
    widths_core: str | list[str] | tuple[str, ...] | None = None,
    core_granularity: str = "layer_role",
    target_bpw: float | None = None,
    sigma_bpw_grid: list[float] | tuple[float, ...] | None = None,
    sigma_calib_rows: int = DEFAULT_SIGMA_CALIB_ROWS,
    sigma_noise_mode: str = "weight_rms",
    seed: int = 0,
    single_node: bool = False,
    offload_experts: str = "auto",
    max_host_ram_bytes: int | None = None,
    max_wavefront_gib: float | None = None,
    arm_batch: int = 0,
    kl_arm_pack: int = 0,
    bench_layers: int = 0,
    shard: str | None = None,
    shard_index: int | None = None,
    shard_count: int | None = None,
    shard_mode: str = "auto",
    checkpoint_entry: bool = True,
) -> dict[str, Any]:
    """Run Pass 0.5 pure-forward multi-width empirical KL calibration and write ``damage_scale.json``."""
    from fitq.budget.sens_clean import _load_calib_tokens_stratified_plan
    from fitq.budget.sens_fast import fused_experts_module, release_layer_mod, stage_clean_experts_on_gpu
    from fitq.convert.families import load_arch
    from fitq.convert.runner import (
        LayerPrefetcher,
        arch_schedule_info,
        available_host_ram_bytes,
        free_cuda_mem,
        ple_ctx,
        proportional_vram_reserve_gib,
    )
    from fitq.convert.runtime.streamio import compute_valid_seq_lens

    t0 = time.monotonic()
    cg = str(core_granularity or "layer_role").strip().lower()
    if cg not in VALID_CORE_GRANULARITIES:
        raise DamageScaleError(f"--core-granularity must be one of {VALID_CORE_GRANULARITIES}, got {core_granularity!r}")
    shard_pair = _parse_damage_scale_shard(shard, shard_index, shard_count)
    eff_widths_expert = resolve_anchor_widths(
        widths_expert, default_widths=DEFAULT_EXPERT_WIDTHS, min_width=min_expert, label="widths-expert",
    )
    eff_widths_core = resolve_anchor_widths(
        widths_core, default_widths=DEFAULT_CORE_WIDTHS, min_width=min_core, label="widths-core",
    )
    if int(max_rows) < 1:
        raise DamageScaleError(f"--max-rows must be >= 1, got {max_rows!r}")
    if int(fwd_bs) < 1:
        raise DamageScaleError(f"--fwd-bs must be >= 1, got {fwd_bs!r}")

    bpw_grid: list[float] = []
    if sigma_bpw_grid:
        for b in sigma_bpw_grid:
            bf = float(b)
            if not math.isfinite(bf) or bf <= 0.0:
                raise DamageScaleError(f"--sigma-bpw-grid: invalid bpw {b!r}")
            if bf not in bpw_grid:
                bpw_grid.append(bf)
    if target_bpw is not None:
        tbf = float(target_bpw)
        if not math.isfinite(tbf) or tbf <= 0.0:
            raise DamageScaleError(f"--target-bpw: invalid bpw {target_bpw!r}")
        if tbf not in bpw_grid:
            bpw_grid.insert(0, tbf)
    if shard_pair is not None and shard_pair[1] > 1 and bpw_grid:
        raise DamageScaleError(
            "--shard cannot be combined with --target-bpw or --sigma-bpw-grid; "
            "run shards first and merge with 'fitq damage-scale merge'"
        )

    model_path, text_path = Path(model_dir), Path(text_dir)
    out_p = Path(out_path)
    if out_p.suffix.lower() != ".json":
        out_p = out_p / "damage_scale.json"

    rot_in_max: int | None = None if single_node else 128
    info = inspect_model(model_path, model_settings=model_settings, fmt="2.0")
    units_meta: list[AllocUnit] = list(info["units"])
    head_unit: AllocUnit | None = info.get("lm_head_unit")
    st = info.get("settings")
    n_layers = int(info["n_layers"])
    n_experts = int(info.get("n_experts") or 0)
    is_moe = bool(info.get("is_moe") and n_experts > 1)
    units_by_layer: dict[int, list[AllocUnit]] = defaultdict(list)
    for u in units_meta:
        if u.layer is not None and int(u.layer) >= 0:
            units_by_layer[int(u.layer)].append(u)

    ids_all, domains_all, selected, _ei, _ed, _eidx, km_all, _km_src, vm_all, _evm = _load_calib_tokens_stratified_plan(
        text_path, max_rows=int(max_rows), max_tokens=max_tokens,
        route_rows=None, model_dir=model_path, return_kl_mask=True, return_valid_mask=True,
    )
    # Strictly respect --max-rows via domain-stratified round-robin cap (the shared loader may expand
    # max_rows for short-session token floors, which would unexpectedly bloat wavefront branch buffers).
    if int(ids_all.shape[0]) > int(max_rows):
        by_dom: dict[str, list[int]] = defaultdict(list)
        for r_i, d_nm in enumerate(domains_all):
            by_dom[str(d_nm)].append(r_i)
        dom_keys = sorted(by_dom.keys())
        keep_idx: list[int] = []
        while len(keep_idx) < int(max_rows):
            progressed = False
            for dk in dom_keys:
                if by_dom[dk] and len(keep_idx) < int(max_rows):
                    keep_idx.append(by_dom[dk].pop(0))
                    progressed = True
            if not progressed:
                break
        ids_all = ids_all[keep_idx].contiguous()
        domains_all = [domains_all[i] for i in keep_idx]
        selected = [selected[i] for i in keep_idx]
        if km_all is not None:
            km_all = km_all[keep_idx].contiguous()
        if vm_all is not None:
            vm_all = vm_all[keep_idx].contiguous()
    B, S = int(ids_all.shape[0]), int(ids_all.shape[1])
    scored_next, vm_full = compute_next_token_masks(B, S, kl_mask=km_all, valid_mask=vm_all)
    cal_lens = [max(1, int(n)) for n in (compute_valid_seq_lens(vm_full, S) or [S] * B)]
    s_cal = max(cal_lens)
    cal_ids = ids_all[:, :s_cal].contiguous()
    cal_vm = vm_full[:, :s_cal].contiguous()
    cal_sc = scored_next[:, : max(1, s_cal - 1)].contiguous()

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    elem_b = 2 if dtype == torch.bfloat16 else 4

    row_pos_dev: list[torch.Tensor] = []
    n_scored_tot = 0
    for r in range(B):
        Sr = cal_lens[r]
        m_r = cal_sc[r, : min(Sr - 1, int(cal_sc.shape[1]))]
        pos = torch.nonzero(m_r, as_tuple=False).squeeze(-1)
        row_pos_dev.append(pos.to(dev))
        n_scored_tot += int(pos.numel())
    n_valid_tot = int(cal_vm.sum().item())
    if n_scored_tot <= 0:
        raise DamageScaleError("calibration dataset has 0 scored tokens")

    max_layer_bf16_b = max(
        (sum(int(u.numel) * 2 for u in lu) for lu in units_by_layer.values()),
        default=0,
    )
    huge_layer_vram = bool(dev.type == "cuda" and max_layer_bf16_b > (16 << 30))
    eff_offload_experts = "always" if (huge_layer_vram and str(offload_experts) == "auto") else offload_experts

    arch = prefetcher = own_pool = None
    tasks_by_layer, core_groups = _plan_layer_tasks(
        units_by_layer, widths_expert=eff_widths_expert, widths_core=eff_widths_core, core_granularity=cg,
    )
    if int(bench_layers) > 0:
        keep_l = sorted(tasks_by_layer.keys())[: int(bench_layers)]
        tasks_by_layer = {l: tasks_by_layer[l] for l in keep_l}

    raw_task_kl: dict[str, dict[str, float]] = defaultdict(dict)
    head_kl: dict[str, float] = {}
    sigma_by_bpw: dict[str, dict[str, float]] = {}
    sigma_meta: dict[str, Any] = {}
    layer_timings: list[dict[str, Any]] = []
    wavefront_timings: list[dict[str, Any]] = []
    carry_w = 0
    branch_bytes = 0
    gpu_slots = 0
    total_slots = 0
    can_checkpoint_entry = False
    resolved_shard_mode = "task"
    eff_head_widths: tuple[str, ...] = eff_widths_core

    disable_matmul_tf32()
    try:
        is_uni_cuda = bool(dev.type == "cuda" and torch.cuda.is_available() and is_unified_memory_device(dev))
        configure_unified_cuda_allocator(dev, stage="damage_scale", log_fn=_say)
        arch = load_arch(
            str(model_path), str(dev), dtype, settings=model_settings,
            offload_experts=eff_offload_experts,
        )
        arch.configure_sequence_length(s_cal)
        arch.expert_taps_alloc = False
        if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
            own_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ds-rd")
            arch.read_pool = own_pool

        sched_info = arch_schedule_info(arch, n_layers=n_layers)
        sched, is_looped, has_history = sched_info.sched, sched_info.is_looped, sched_info.has_history
        A = len(sched)

        # First application index of each physical layer (critical for multi-pass looped architectures)
        first_app_of_layer: dict[int, int] = {}
        for ai, (li, _pi) in enumerate(sched):
            if int(li) not in first_app_of_layer:
                first_app_of_layer[int(li)] = int(ai)

        if shard_pair is not None:
            tasks_by_layer, eff_head_widths, resolved_shard_mode = _partition_tasks_for_shard(
                tasks_by_layer,
                widths_expert=eff_widths_expert,
                widths_core=eff_widths_core,
                first_app_of_layer=first_app_of_layer,
                total_apps=A,
                shard_index=shard_pair[0],
                shard_count=shard_pair[1],
                shard_mode=shard_mode,
            )

        prefetcher = LayerPrefetcher(
            arch, dev=dev, raw_cache_cap_bytes=0,
            vram_reserve_gib=proportional_vram_reserve_gib(dev, max_gib=12.0, frac=0.25),
        )

        h_embed = arch.embed(cal_ids).to(dev, dtype=dtype)
        carry_w = int(h_embed.shape[-1])
        branch_bytes = int(B) * int(s_cal) * int(carry_w) * int(elem_b)
        gpu_slots, total_slots = _choose_wavefront_capacities(
            dev=dev, branch_bytes=branch_bytes, max_layer_bf16_b=max_layer_bf16_b,
            max_wavefront_gib=max_wavefront_gib, max_host_ram_bytes=max_host_ram_bytes,
        )
        wavefronts = _partition_wavefronts(tasks_by_layer, total_slots)
        n_tot_branches = sum(w["n_branches"] for w in wavefronts)
        if n_tot_branches <= 0 and not (head_unit is not None and eff_head_widths):
            raise DamageScaleError("selected shard/configuration produced 0 perturbation tasks")

        # Default multi-arm batching: pack branches up to <= 16 stacked rows per layer call (bounds scratch safely)
        eff_fwd_bs = min(int(fwd_bs), B)
        eff_arm_batch = int(arm_batch) if int(arm_batch) > 0 else (
            max(1, min(4, 16 // max(1, eff_fwd_bs))) if dev.type == "cuda" else 1
        )
        shard_lbl = f", shard={shard_pair[0]}/{shard_pair[1]}({resolved_shard_mode})" if shard_pair is not None else ""
        _say(
            f"start: B={B} rows x S={s_cal} tok (valid={n_valid_tot:,}, scored={n_scored_tot:,}), "
            f"carry_w={carry_w} ({branch_bytes / float(1 << 20):.1f} MiB/branch), "
            f"expert_w={list(eff_widths_expert)}, core_w={list(eff_widths_core)} ({cg}{shard_lbl}), "
            f"branches={n_tot_branches}, wavefronts={len(wavefronts)} (gpu_slots={gpu_slots}, total_slots={total_slots}), "
            f"fwd_bs={eff_fwd_bs}, arm_batch={eff_arm_batch}"
        )

        # Checkpoint clean layer-entry states in CPU RAM by first application index for wavefronts 1..K-1 during WF 0.
        # Safe whenever inter-layer state is self-contained inside h_clean (full carry width arch.W, no active sidecar
        # or explicit stateful_cross_layer opt-out), bounded to <= 25% of available host RAM.
        sc_slot = getattr(arch, "_sidecar", None)
        sidecar_active = bool(
            sc_slot is not None
            and callable(getattr(sc_slot, "get", None))
            and sc_slot.get() is not None
        )
        arch_w = int(getattr(arch, "W", carry_w) or carry_w)
        arch_supports_ckpt = (
            not sidecar_active
            and not bool(getattr(arch, "stateful_cross_layer", False))
            and int(carry_w) == arch_w
        )
        wf_start_apps = [
            min(first_app_of_layer[int(l)] for l in wf["tasks_by_layer"].keys())
            for wf in wavefronts
        ]
        unique_entry_apps = set(wf_start_apps[1:])
        host_avail_b = available_host_ram_bytes(fallback=(8 << 30), max_host_ram_bytes=max_host_ram_bytes) or (8 << 30)
        entry_ram_need = len(unique_entry_apps) * int(branch_bytes)
        can_checkpoint_entry = bool(
            checkpoint_entry
            and arch_supports_ckpt
            and (len(unique_entry_apps) == 0 or entry_ram_need <= int(host_avail_b * 0.25))
        )
        entry_refcount: dict[int, int] = defaultdict(int)
        if can_checkpoint_entry:
            for sa in wf_start_apps[1:]:
                entry_refcount[int(sa)] += 1
        needed_entry_apps = set(entry_refcount.keys())
        saved_clean_entry: dict[int, torch.Tensor] = {}
        clean_fin: torch.Tensor | None = None
        W_head_cpu = arch.head_weight().to("cpu", dtype=dtype)

        fwd_bs_box = [eff_fwd_bs]
        arm_batch_box = [eff_arm_batch]

        for wf_idx, wf in enumerate(wavefronts):
            t_wf0 = time.monotonic()
            wf_start_l = int(wf["start_layer"])
            wf_tasks = wf["tasks_by_layer"]
            wf_start_app = int(wf_start_apps[wf_idx])
            if wf_idx == 0 or not can_checkpoint_entry:
                start_app = 0
                h_clean = h_embed.clone()
            else:
                start_app = wf_start_app
                entry_refcount[start_app] -= 1
                entry_t = (
                    saved_clean_entry.pop(start_app)
                    if entry_refcount[start_app] <= 0
                    else saved_clean_entry[start_app]
                )
                h_clean = entry_t.to(dev, dtype=dtype, copy=True)

            active_branches: list[tuple[str, torch.Tensor]] = []
            branch_layer: dict[str, int] = {}
            branch_buf_by_name: dict[str, torch.Tensor] = {}
            gpu_used_slots = [0]

            def _alloc_branch(h_tmp: torch.Tensor) -> torch.Tensor:
                if gpu_used_slots[0] < gpu_slots:
                    gpu_used_slots[0] += 1
                    return h_tmp.clone()
                if dev.type == "cuda":
                    try:
                        dst = torch.empty(h_tmp.shape, dtype=h_tmp.dtype, device="cpu", pin_memory=True)
                        dst.copy_(h_tmp, non_blocking=False)
                        return dst
                    except RuntimeError:
                        pass
                return h_tmp.detach().to("cpu", copy=True).contiguous()

            h_clean_tmp = torch.empty_like(h_clean)
            wf_load_s = wf_advance_s = wf_spawn_s = wf_reapply_s = wf_clean_s = 0.0
            for app_idx in range(start_app, A):
                l_i, pass_i = sched[app_idx]
                nxt_l = sched[app_idx + 1][0] if app_idx + 1 < A else None
                is_first_visit = (app_idx == first_app_of_layer[int(l_i)])
                if wf_idx == 0 and app_idx in needed_entry_apps and app_idx not in saved_clean_entry:
                    saved_clean_entry[app_idx] = h_clean.detach().to("cpu", copy=True).contiguous()

                t_l0 = time.monotonic()
                dt_load = dt_adv = dt_spw = dt_reapp = dt_cln = 0.0
                n_spw_out = n_reapp_out = 0
                other_branches = [(nm, buf) for nm, buf in active_branches if branch_layer[nm] != int(l_i)]
                with ple_ctx(arch, [l_i], cal_ids, max_bytes=max_host_ram_bytes):
                    if is_uni_cuda:
                        release_unified_cuda_cache(dev)
                    t_ld0 = time.monotonic()
                    lmod = prefetcher.build(l_i, nxt_l)
                    dt_load = time.monotonic() - t_ld0
                    if getattr(lmod, "_fitq_noop_passthrough", False):
                        release_layer_mod(arch, lmod)
                        continue
                    if is_moe:
                        from fitq.convert.hout import _set_experts
                        _set_experts(arch, lmod, "grouped_seq" if dev.type == "cuda" else "loop")
                    ex_mod, has_fused_ex = fused_experts_module(arch, lmod, is_moe)
                    try:
                        with (
                            stage_clean_experts_on_gpu(ex_mod, dev, bwd_bs=fwd_bs_box[0])
                            if (has_fused_ex and ex_mod is not None)
                            else contextlib.nullcontext(False)
                        ):
                            # 1. Advance existing perturbed branches owned by OTHER layers through clean lmod
                            if other_branches:
                                t_a0 = time.monotonic()
                                _advance_branches_batched(
                                    arch=arch, lmod=lmod, l_i=l_i, branches=other_branches,
                                    cal_ids=cal_ids, cal_lens=cal_lens, app_idx=app_idx, is_looped=is_looped,
                                    fwd_bs_box=fwd_bs_box, arm_batch_box=arm_batch_box, dev=dev,
                                )
                                dt_adv = time.monotonic() - t_a0

                            # 2. Spawn on first visit (pass 0), or re-apply identical stand-in on loop pass > 0
                            if l_i in wf_tasks:
                                lpfx = arch.layer_prefix(l_i)
                                if is_first_visit:
                                    t_s0 = time.monotonic()
                                    expert_capture_cache: dict[str, Any] = {}
                                    for task in wf_tasks[l_i]:
                                        new_b = _spawn_task_branches(
                                            arch=arch, lmod=lmod, l_i=l_i, layer_pfx=lpfx, task=task, st=st,
                                            h_clean=h_clean, cal_ids=cal_ids, cal_lens=cal_lens,
                                            app_idx=app_idx, is_looped=is_looped, fwd_bs_box=fwd_bs_box,
                                            dev=dev, base_seed=seed, rot_in_max=rot_in_max,
                                            alloc_branch_fn=_alloc_branch, error_cls=DamageScaleError,
                                            ex_mod=(ex_mod if has_fused_ex else None),
                                            expert_capture_cache=expert_capture_cache,
                                        )
                                        n_spw_out += len(new_b)
                                        for b_nm, b_buf in new_b:
                                            if b_nm in branch_buf_by_name:
                                                raise DamageScaleError(f"duplicate branch spawned: {b_nm!r}")
                                            branch_layer[b_nm] = int(l_i)
                                            branch_buf_by_name[b_nm] = b_buf
                                            active_branches.append((b_nm, b_buf))
                                    expert_capture_cache.clear()
                                    dt_spw = time.monotonic() - t_s0
                                else:
                                    t_r0 = time.monotonic()
                                    for task in wf_tasks[l_i]:
                                        n_reapp_out += _reapply_task_branches(
                                            arch=arch, lmod=lmod, l_i=l_i, layer_pfx=lpfx, task=task, st=st,
                                            branch_buf_by_name=branch_buf_by_name,
                                            cal_ids=cal_ids, cal_lens=cal_lens,
                                            app_idx=app_idx, is_looped=is_looped, fwd_bs_box=fwd_bs_box,
                                            dev=dev, base_seed=seed, rot_in_max=rot_in_max,
                                            error_cls=DamageScaleError,
                                        )
                                    dt_reapp = time.monotonic() - t_r0

                            # 3. Advance clean trajectory (needed for first-visit spawns & wf 0 clean_fin/checkpoints)
                            need_clean = (wf_idx == 0) or any(
                                (sched[k][0] in wf_tasks) and (k == first_app_of_layer[int(sched[k][0])])
                                for k in range(app_idx + 1, A)
                            )
                            if need_clean:
                                t_c0 = time.monotonic()
                                _run_layer_rows(
                                    arch, lmod, l_i, h_clean, h_clean_tmp, cal_ids, cal_lens,
                                    app_idx, is_looped, fwd_bs_box,
                                )
                                h_clean.copy_(h_clean_tmp)
                                dt_cln = time.monotonic() - t_c0
                    finally:
                        release_layer_mod(arch, lmod)
                        del ex_mod, lmod
                        if is_moe and dev.type == "cuda":
                            torch.cuda.empty_cache()

                dt_l = time.monotonic() - t_l0
                wf_load_s += dt_load
                wf_advance_s += dt_adv
                wf_spawn_s += dt_spw
                wf_reapply_s += dt_reapp
                wf_clean_s += dt_cln
                if wf_idx == 0 and len(layer_timings) < 12:
                    layer_timings.append({
                        "app_idx": int(app_idx), "layer": int(l_i), "pass_i": int(pass_i),
                        "active_branches": len(active_branches), "elapsed_s": round(dt_l, 3),
                    })
                if (app_idx == start_app) or ((app_idx + 1) % 12 == 0) or (app_idx + 1 == A):
                    _say(
                        f"wf {wf_idx + 1}/{len(wavefronts)} app {app_idx + 1:02d}/{A:02d} L{l_i:02d}(p{pass_i}): "
                        f"active={len(active_branches)} (gpu={gpu_used_slots[0]}, spw={n_spw_out}, reapp={n_reapp_out}) "
                        f"layer_s={dt_l:.2f}s fwd_bs={fwd_bs_box[0]} arm_batch={arm_batch_box[0]} "
                        f"total_elapsed={time.monotonic() - t0:.1f}s"
                    )

            if len(active_branches) != int(wf["n_branches"]) or len(branch_buf_by_name) != len(active_branches):
                raise DamageScaleError(
                    f"wf {wf_idx + 1}: expected {wf['n_branches']} unique branches, "
                    f"got {len(active_branches)} / {len(branch_buf_by_name)}"
                )

            # Extract scored final hidden states & score wavefront against clean logits
            t_sc0 = time.monotonic()
            if wf_idx == 0:
                clean_fin = _extract_scored_final(arch, h_clean, cal_lens, row_pos_dev, dev)
            arms_fin: dict[str, torch.Tensor] = {}
            for b_name, b_buf in active_branches:
                arms_fin[b_name] = _extract_scored_final(arch, b_buf, cal_lens, row_pos_dev, dev)
            active_branches.clear()
            branch_layer.clear()
            branch_buf_by_name.clear()
            del h_clean, h_clean_tmp
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            assert clean_fin is not None
            W_head_dev = W_head_cpu.to(dev)
            if wf_idx == 0 and head_unit is not None and eff_head_widths:
                head_kl = _score_head_widths(
                    arch=arch, clean_fin=clean_fin, W_head=W_head_dev,
                    head_widths=eff_head_widths, seed=seed, rot_in_max=rot_in_max, dev=dev,
                    error_cls=DamageScaleError,
                )
                _say(f"lm_head measured: {head_kl}")
            wf_scores = _score_final_hiddens(
                arch=arch, clean_fin=clean_fin, arms_fin=arms_fin, W_head=W_head_dev, dev=dev,
                error_cls=DamageScaleError, arm_pack=int(kl_arm_pack),
            )
            dt_score_tot = time.monotonic() - t_sc0
            del W_head_dev, arms_fin
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            for b_name, kl_v in wf_scores.items():
                tid, wk = b_name.rsplit("@@", 1)
                raw_task_kl[tid][wk] = float(kl_v)
            wf_el = time.monotonic() - t_wf0
            wavefront_timings.append({
                "wf_idx": int(wf_idx),
                "start_layer": int(wf_start_l),
                "start_app": int(start_app),
                "layers_executed": int(A - start_app),
                "n_branches": len(wf_scores),
                "gpu_used_slots": int(gpu_used_slots[0]),
                "load_s": round(wf_load_s, 2),
                "advance_s": round(wf_advance_s, 2),
                "spawn_s": round(wf_spawn_s, 2),
                "reapply_s": round(wf_reapply_s, 2),
                "clean_s": round(wf_clean_s, 2),
                "score_total_s": round(dt_score_tot, 2),
                "elapsed_s": round(wf_el, 2),
            })
            _say(
                f"wf {wf_idx + 1}/{len(wavefronts)} scored {len(wf_scores)} branches in "
                f"{wf_el:.1f}s (total {time.monotonic() - t0:.1f}s)"
            )

        del h_embed, saved_clean_entry, W_head_cpu, clean_fin
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Assemble canonical unit table (splitting core_groups by numel for standalone use while
        # keeping core_groups intact so fisher_sens can split by 256-row Fisher ratios!)
        units_out: dict[str, dict[str, float]] = {}
        active_core_groups: dict[str, dict[str, Any]] = {}
        for gid, grp in core_groups.items():
            if gid in raw_task_kl:
                grp["kl"] = {w: raw_task_kl[gid][w] for w in eff_widths_core if w in raw_task_kl[gid]}
                if grp["kl"]:
                    active_core_groups[gid] = grp
                    tot_n = float(max(1, sum(int(grp["member_numels"].get(m, 1)) for m in grp["members"])))
                    for m_uid in grp["members"]:
                        sh = float(grp["member_numels"].get(m_uid, 1)) / tot_n
                        units_out[m_uid] = {w: round(v * sh, 10) for w, v in grp["kl"].items()}
        for tid, wmap in raw_task_kl.items():
            if tid in core_groups:
                continue
            ordered = [w for w in WIDTH_ORDER if w in wmap]
            units_out[tid] = {w: round(float(wmap[w]), 10) for w in ordered}
        if head_kl:
            units_out["head"] = {w: round(float(head_kl[w]), 10) for w in eff_head_widths if w in head_kl}
        core_groups = active_core_groups

        # Optional allocated shadow sigma_l pass (one fast pass for all bpw_grid targets!)
        ds_partial = {
            "format": DAMAGE_SCALE_FORMAT,
            "schema": DAMAGE_SCALE_FORMAT,
            "units": units_out,
            **({"core_groups": core_groups} if core_groups else {}),
        }
        if is_moe and bpw_grid and int(bench_layers) <= 0:
            n_sig = min(B, max(1, int(sigma_calib_rows)))
            sig_lens = cal_lens[:n_sig]
            s_sig = max(sig_lens)
            sigma_by_bpw, sigma_meta = _run_allocated_sigma_pass(
                model_path=model_path, arch=arch, prefetcher=prefetcher, sched=sched, is_looped=is_looped,
                info=info, units_meta=units_meta, ds_doc=ds_partial, bpw_grid=bpw_grid,
                cal_ids=cal_ids[:n_sig, :s_sig].contiguous(),
                cal_vm=cal_vm[:n_sig, :s_sig].contiguous(),
                cal_lens=sig_lens, fwd_bs=min(eff_fwd_bs, n_sig),
                dev=dev, dtype=dtype, seed=seed, model_settings=model_settings,
                single_node=single_node, noise_mode=sigma_noise_mode,
            )
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if own_pool is not None:
            own_pool.shutdown(wait=True)
        if arch is not None and hasattr(arch, "close"):
            arch.close()
        gc.collect()
        if dev.type == "cuda":
            free_cuda_mem(dev, collect_gc=False)

    primary_sigma: dict[str, float] = {}
    if target_bpw is not None:
        tb_k = f"{float(target_bpw):g}"
        primary_sigma = dict(sigma_by_bpw.get(tb_k, {}))
    elif sigma_by_bpw:
        primary_sigma = dict(next(iter(sigma_by_bpw.values())))

    elapsed_s = round(time.monotonic() - t0, 2)
    doc: dict[str, Any] = {
        "format": DAMAGE_SCALE_FORMAT,
        "schema": DAMAGE_SCALE_FORMAT,
        "fitq_format": "2.0",
        "model": str(model_path),
        "widths_expert": list(eff_widths_expert),
        "widths_core": list(eff_widths_core),
        "min_expert": (canonicalize_width(min_expert) if min_expert else None),
        "min_core": (canonicalize_width(min_core) if min_core else None),
        "core_granularity": cg,
        **(
            {"shard": {"index": int(shard_pair[0]), "count": int(shard_pair[1]), "mode": resolved_shard_mode}}
            if shard_pair is not None
            else {}
        ),
        "units": {k: units_out[k] for k in sorted(units_out.keys())},
        **({"core_groups": {k: core_groups[k] for k in sorted(core_groups.keys())}} if core_groups else {}),
        **({"sigma_by_layer": primary_sigma} if primary_sigma else {}),
        **({"sigma_by_bpw": sigma_by_bpw} if sigma_by_bpw else {}),
        **({"sigma_meta": {**sigma_meta, **({"target_bpw": float(target_bpw)} if target_bpw is not None else {})}} if sigma_meta else {}),
        "meta": {
            "n_rows": int(B),
            "max_tokens": int(s_cal),
            "fwd_bs": int(fwd_bs_box[0]),
            "arm_batch": int(arm_batch_box[0]),
            "seed": int(seed),
            "rot_in_max": rot_in_max,
            "valid_tokens": int(n_valid_tot),
            "scored_tokens": int(n_scored_tot),
            "selected_row_indices": [int(i) for i in selected],
            "domains": sorted(set(domains_all)),
            "n_layers": int(n_layers),
            "n_experts": int(n_experts),
            "carry_w": int(carry_w),
            "branch_bytes": int(branch_bytes),
            "gpu_slots": int(gpu_slots),
            "total_slots": int(total_slots),
            "can_checkpoint_entry": bool(can_checkpoint_entry),
            "wavefronts": len(wavefronts),
            "total_branches": int(n_tot_branches),
            "bench_layers": int(bench_layers),
            "layer_timings_sample": layer_timings,
            "wavefront_timings": wavefront_timings,
            "elapsed_s": elapsed_s,
        },
    }
    validate_damage_scale_doc(doc, source=str(out_p))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_p, doc, indent=2, sort_keys=True, trailing_newline=True)
    _say(f"saved {out_p} ({len(units_out)} units, elapsed={elapsed_s:.1f}s)")
    return {"path": str(out_p), "document": doc}


# ---------------------------------------------------------------------------------------------------- CLI
def _parse_bpw_grid(raw: str | None) -> list[float] | None:
    if raw is None or str(raw).strip() == "":
        return None
    out: list[float] = []
    for tok in str(raw).split(","):
        s = tok.strip()
        if not s:
            continue
        try:
            v = float(s)
        except ValueError:
            raise DamageScaleError(f"--sigma-bpw-grid: invalid float {s!r}") from None
        if not math.isfinite(v) or v <= 0.0:
            raise DamageScaleError(f"--sigma-bpw-grid: bpw must be > 0, got {v!r}")
        out.append(v)
    return out or None


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fitq damage-scale", description=__doc__)
    p.add_argument("--model", required=True, help="HF model directory")
    p.add_argument("--text", required=True, help="Prebuilt calibration directory (tokens.pt + manifest.json)")
    p.add_argument("--out", required=True, help="Output JSON path (or directory for damage_scale.json)")
    p.add_argument("--device", default="cuda", type=maths_device)
    p.add_argument("--model-settings", default=None)
    p.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS, help="Stratified calibration rows (default: 16)")
    p.add_argument("--max-tokens", default=str(DEFAULT_MAX_TOKENS), help="Sequence length cap (default: 2048)")
    p.add_argument("--fwd-bs", type=int, default=DEFAULT_FWD_BS, help="Per-branch forward row batch size (default: 8)")
    p.add_argument("--min-expert", default=None, help="Optional minimum anchor width for routed experts (e.g. fq1p25)")
    p.add_argument("--min-core", default=None, help="Optional minimum anchor width for dense/attn/shared/head (e.g. fq3)")
    p.add_argument(
        "--widths-expert",
        "--expert-widths",
        dest="widths_expert",
        default=None,
        help="Comma-separated routed-expert anchor widths (default: fq0p75,fq1p5,fq3,fq6)",
    )
    p.add_argument(
        "--widths-core",
        "--core-widths",
        dest="widths_core",
        default=None,
        help="Comma-separated core/head anchor widths (default: fq1,fq3,fq6)",
    )
    p.add_argument(
        "--core-granularity",
        default="layer_role",
        choices=list(VALID_CORE_GRANULARITIES),
        help="Core probing granularity: layer_role (default, split via Fisher ratios) or unit",
    )
    p.add_argument(
        "--target-bpw",
        type=float,
        default=None,
        help="Optional target bpw to run a unit-level allocation + allocated shadow pass for sigma_l",
    )
    p.add_argument(
        "--sigma-bpw-grid",
        default=None,
        help="Optional comma-separated bpw grid (e.g. 2.5,2.8,3.5) for multi-target sigma_l storage",
    )
    p.add_argument(
        "--sigma-calib-rows",
        type=int,
        default=DEFAULT_SIGMA_CALIB_ROWS,
        help="Rows used in the allocated shadow sigma_l forward pass (default: 8)",
    )
    p.add_argument("--sigma-noise-mode", default="weight_rms", choices=["weight_rms", "output_rms"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--single-node", action="store_true")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"])
    p.add_argument("--max-host-ram", default=None, help="Optional host RAM cap in bytes")
    p.add_argument("--max-wavefront-gib", type=float, default=None, help="Optional VRAM wavefront budget in GiB")
    p.add_argument("--arm-batch", type=int, default=0, help="Branches packed per layer forward (0 = auto)")
    p.add_argument("--kl-arm-pack", type=int, default=0, help="Branches packed per final lm_head KL GEMM (0 = auto)")
    p.add_argument("--bench-layers", type=int, default=0, help="Measure only first N active layers for quick throughput profiling")
    p.add_argument(
        "--shard",
        "--width-shard",
        dest="shard",
        default=None,
        metavar="K/N",
        help="Run shard K of N (0-indexed; merge via 'fitq damage-scale merge')",
    )
    p.add_argument("--shard-index", type=int, default=None, help="Zero-based shard index (alternative to --shard K/N)")
    p.add_argument("--shard-count", type=int, default=None, help="Total shard count N (alternative to --shard K/N)")
    p.add_argument(
        "--shard-mode",
        default="auto",
        choices=list(VALID_SHARD_MODES),
        help="Sharding strategy: auto/task (LPT-balanced tasks preserving 1-pass RHT) or width (round-robin anchor widths)",
    )
    p.add_argument(
        "--no-checkpoint-entry",
        action="store_true",
        help="Disable in-RAM clean-entry checkpointing across multi-wavefront runs (diagnostic ablation)",
    )
    return p


def _merge_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq damage-scale merge",
        description="Merge sharded fitq-damage-scale/1 JSON files into one unified damage_scale.json.",
    )
    p.add_argument("shards", nargs="+", help="Shard damage_scale JSON paths")
    p.add_argument("--out", required=True, help="Merged output JSON path (or directory for damage_scale.json)")
    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "merge":
        ma = _merge_parser().parse_args(raw_argv[1:])
        try:
            merge_damage_scale_shards(ma.shards, out_path=ma.out)
            return 0
        except Exception as e:
            print(f"fitq damage-scale merge: {e}", file=sys.stderr)
            return 2

    a = parser().parse_args(raw_argv)
    try:
        max_host_b = int(str(a.max_host_ram).strip()) if a.max_host_ram else None
        grid = _parse_bpw_grid(a.sigma_bpw_grid)
        run_damage_scale(
            a.model, a.text, a.out,
            device=a.device, model_settings=a.model_settings,
            max_rows=a.max_rows, max_tokens=a.max_tokens, fwd_bs=a.fwd_bs,
            min_expert=a.min_expert, min_core=a.min_core,
            widths_expert=a.widths_expert, widths_core=a.widths_core,
            core_granularity=a.core_granularity,
            target_bpw=a.target_bpw, sigma_bpw_grid=grid,
            sigma_calib_rows=a.sigma_calib_rows, sigma_noise_mode=a.sigma_noise_mode,
            seed=a.seed, single_node=a.single_node, offload_experts=a.offload_experts,
            max_host_ram_bytes=max_host_b, max_wavefront_gib=a.max_wavefront_gib,
            arm_batch=a.arm_batch, kl_arm_pack=a.kl_arm_pack, bench_layers=a.bench_layers,
            shard=a.shard, shard_index=a.shard_index, shard_count=a.shard_count,
            shard_mode=a.shard_mode, checkpoint_entry=(not bool(a.no_checkpoint_entry)),
        )
        return 0
    except Exception as e:
        print(f"fitq damage-scale: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main
    run_stage_main(main)
