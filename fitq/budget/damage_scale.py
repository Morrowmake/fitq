# SPDX-License-Identifier: Apache-2.0
"""Optional Pass 0.5 multi-width empirical forward-KL damage-scale calibration (``fitq damage-scale``).

Measures exact full-vocabulary forward KL ``KL(P_clean || P_pert)`` across multiple rotated stand-in
widths per unit using pure-forward ``torch.no_grad()`` wavefront streaming over ``LayerPrefetcher``:

  - Separate ``experts.gate_up`` and ``experts.down`` curves per MoE layer, plus dense/attn/shared
    core units and ``lm_head``, reusing FITQ's exact ``_rotated_standin_3d_multi`` /
    ``_rotated_standin_2d_multi`` and canonical ``inspect_model`` unit naming.
  - Batches multiple active perturbed branches into each layer forward (auto-halving on OOM) so
    loaded layer weights are amortized across branches at high GPU utilization.
  - Keeps active wavefront branches in GPU VRAM up to available headroom (overflowing gracefully to
    pinned host RAM with async transfers or chunking into multiple start-layer wavefronts so the
    same command runs cleanly on 24 GB through 96 GB+ GPUs).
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
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget.fisher_math import clamp_monotone_curve, compute_next_token_masks
from fitq.budget.inspect_model import AllocUnit, inspect_model
from fitq.budget.probe_math import (
    HEAD_ALLOWED_20,
    PROBE_SPECS_20,
    _rotated_standin_2d_multi,
    _rotated_standin_3d_multi,
)
from fitq.budget.rules import PLAIN8_PINNED_ROLES, SENS_WIDTH_ALIAS, WIDTH_BITS, WIDTH_MSE, WIDTH_ORDER
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runner import maths_device
from fitq.convert.runtime.compat import (
    configure_unified_cuda_allocator,
    disable_matmul_tf32,
    is_unified_memory_device,
    mem_get_info,
    release_unified_cuda_cache,
)

DAMAGE_SCALE_FORMAT: str = "fitq-damage-scale/1"
DEFAULT_EXPERT_WIDTHS: tuple[str, ...] = ("fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq3")
DEFAULT_CORE_WIDTHS: tuple[str, ...] = ("fq3", "fq4", "fq6")
DEFAULT_MAX_ROWS: int = 16
DEFAULT_MAX_TOKENS: int = 2048
DEFAULT_FWD_BS: int = 8
DEFAULT_SIGMA_CALIB_ROWS: int = 8
VALID_CORE_GRANULARITIES: tuple[str, ...] = ("layer_role", "unit")
_CHAOS_SUBTRACT_MAX_FRAC: float = 0.95
_LOW_EXTRAP_SLOPE_MIN: float = 1.0
_LOW_EXTRAP_SLOPE_MAX: float = 2.5


class DamageScaleError(ValueError):
    """Hard refusal for invalid damage-scale options, malformed schemas, or non-finite measurements."""


def _say(msg: str) -> None:
    print(f"[fitq damage-scale] {msg}", flush=True)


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


def build_damage_scale_curve(
    measured: dict[str, float],
    *,
    allowed_widths: tuple[str, ...] | None = None,
    subtract_chaos_floor: bool = True,
) -> dict[str, float]:
    """Build a full monotone FITQ 2.0 damage curve across ``WIDTH_ORDER`` from empirical KL anchors.

    Properties:
      1. Canonicalizes anchor keys, rejects non-finite or negative values, and clamps monotone
         non-increasing along ``WIDTH_ORDER`` (low bits -> high bits).
      2. When ``subtract_chaos_floor=True`` and ``>= 2`` anchors are present, removes the
         width-independent ``0 -> eps`` single-layer discrete-routing baseline ``C_hat`` estimated
         analytically from the highest-bitwidth pair ``(w_a, w_b)``:
             ``s_top = (KL(w_a) - KL(w_b)) / (MSE(w_a) - MSE(w_b))``
             ``C_hat = clamp(KL(w_b) - s_top * MSE(w_b), 0.0, 0.95 * KL(w_b))``
         Subtracting a constant preserves every measured width difference ``D(w_i) - D(w_j)``
         verbatim while making ``WIDTH_MSE``-proportional extrapolation above ``w_hi`` C^1-smooth
         (preventing false non-convex kinks at the top anchor).
      3. Uses monotone log-log piecewise interpolation in ``(log(WIDTH_MSE), log(D))`` between
         adjacent measured anchors.
      4. Uses smooth ``WIDTH_MSE``-proportional extrapolation above the highest anchor ``w_hi``,
         and floor-safe monotone power-law extrapolation (slope clamped to ``[1.0, 2.5]``) below
         the lowest anchor ``w_lo`` so unmeasured lower widths are never underpriced.
    """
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
    anchors_m = [float(WIDTH_MSE[w]) for w in anchors_w]
    # Enforce monotone non-increasing from narrowest (highest MSE) to widest (lowest MSE)
    anchors_kl: list[float] = []
    run_min = math.inf
    for w in anchors_w:
        run_min = min(run_min, raw_by_w[w])
        anchors_kl.append(run_min)

    # Estimate non-negative constant chaos baseline C_hat from highest-width active interval
    c_hat = 0.0
    if subtract_chaos_floor and len(anchors_w) >= 2:
        kl_top = anchors_kl[-1]
        m_top = anchors_m[-1]
        pair_idx = None
        for idx in range(len(anchors_w) - 2, -1, -1):
            if anchors_m[idx] > m_top + 1e-12 and anchors_kl[idx] > kl_top + 1e-15:
                pair_idx = idx
                break
        if pair_idx is not None:
            s_top = (anchors_kl[pair_idx] - kl_top) / (anchors_m[pair_idx] - m_top)
            c_raw = max(0.0, kl_top - s_top * m_top)
            c_hat = min(c_raw, _CHAOS_SUBTRACT_MAX_FRAC * kl_top)

    y_anc = [max(0.0, v - c_hat) for v in anchors_kl]
    target_ws = tuple(allowed_widths) if allowed_widths is not None else WIDTH_ORDER
    if max(y_anc, default=0.0) <= 0.0:
        return {w: 0.0 for w in target_ws}

    # Lower-end power-law exponent (floor-safe >= 1.0 so unmeasured lower widths are never underpriced)
    p_lo = _LOW_EXTRAP_SLOPE_MIN
    if len(anchors_w) >= 2 and y_anc[0] > 0.0 and y_anc[1] > 0.0 and anchors_m[0] > anchors_m[1] > 0.0:
        raw_p = math.log(y_anc[0] / y_anc[1]) / math.log(anchors_m[0] / anchors_m[1])
        if math.isfinite(raw_p):
            p_lo = max(_LOW_EXTRAP_SLOPE_MIN, min(_LOW_EXTRAP_SLOPE_MAX, raw_p))

    out: dict[str, float] = {}
    for w in target_ws:
        mw = float(WIDTH_MSE[w])
        if w in raw_by_w:
            idx = anchors_w.index(w)
            val = y_anc[idx]
        elif mw >= anchors_m[0]:
            # Below lowest measured bitwidth (higher MSE than lowest anchor)
            val = y_anc[0] * ((mw / max(anchors_m[0], 1e-18)) ** p_lo)
        elif mw <= anchors_m[-1]:
            # Above highest measured bitwidth (lower MSE than highest anchor): smooth WIDTH_MSE scaling
            val = y_anc[-1] * (mw / max(anchors_m[-1], 1e-18))
        else:
            # Strictly between two adjacent measured anchors
            hi_i = next(i for i in range(1, len(anchors_m)) if anchors_m[i] <= mw)
            lo_i = hi_i - 1
            m_lo, m_hi = anchors_m[lo_i], anchors_m[hi_i]
            y_lo, y_hi = y_anc[lo_i], y_anc[hi_i]
            if y_lo > 0.0 and y_hi > 0.0 and m_lo > m_hi > 0.0:
                t = (math.log(mw) - math.log(m_hi)) / (math.log(m_lo) - math.log(m_hi))
                t = max(0.0, min(1.0, t))
                val = math.exp(math.log(y_hi) + t * (math.log(y_lo) - math.log(y_hi)))
            else:
                t = (mw - m_hi) / max(m_lo - m_hi, 1e-18)
                t = max(0.0, min(1.0, t))
                val = y_hi + t * (y_lo - y_hi)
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
    to ``member_numels`` if Fisher curves are absent or zero). Any unit absent from ``ds_doc`` retains
    its ``base_curves`` entry unchanged.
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
            out[m_uid] = clamp_monotone_curve({wk: round(float(val) * share, 10) for wk, val in grp_curve.items()}, fmt="2.0")
            grouped_members.add(m_uid)

    for uid, raw_kl in ds_units.items():
        uid_s = str(uid)
        if uid_s in grouped_members:
            continue
        allowed_w = HEAD_ALLOWED_20 if uid_s == "head" else None
        out[uid_s] = build_damage_scale_curve(raw_kl, allowed_widths=allowed_w)
    return out


# ---------------------------------------------------------------------------------------------------- Forward execution helpers
@torch.no_grad()
def _run_layer_rows(
    arch: Any,
    lmod: nn.Module,
    l_i: int,
    h_in: torch.Tensor,
    h_out: torch.Tensor,
    cal_ids: torch.Tensor,
    cal_lens: list[int],
    app_idx: int,
    is_looped: bool,
    fwd_bs_box: list[int],
) -> None:
    """Run ``lmod`` over one branch ``h_in -> h_out`` in ``fwd_bs`` row chunks with OOM halving."""
    n_cal = int(h_in.shape[0])
    while True:
        bs = fwd_bs_box[0]
        try:
            for i in range(0, n_cal, bs):
                j = min(n_cal, i + bs)
                Si = max(cal_lens[i:j])
                yb = arch.run_layer(lmod, l_i, h_in[i:j, :Si], cal_ids[i:j, :Si], app=app_idx) if is_looped else arch.run_layer(
                    lmod, l_i, h_in[i:j, :Si], cal_ids[i:j, :Si]
                )
                h_out[i:j, :Si].copy_(yb)
            return
        except torch.cuda.OutOfMemoryError:
            if bs <= 1:
                raise
            torch.cuda.empty_cache()
            new_bs = max(1, bs // 2)
            _say(f"OOM at L{l_i:02d} fwd_bs={bs}; retrying with fwd_bs={new_bs}")
            fwd_bs_box[0] = new_bs


@torch.no_grad()
def _advance_branches_batched(
    *,
    arch: Any,
    lmod: nn.Module,
    l_i: int,
    branches: list[tuple[str, torch.Tensor]],
    cal_ids: torch.Tensor,
    cal_lens: list[int],
    app_idx: int,
    is_looped: bool,
    fwd_bs_box: list[int],
    arm_batch_box: list[int],
    dev: torch.device,
) -> None:
    """Advance ``branches`` through clean ``lmod``, packing up to ``arm_batch`` branches per GPU call.

    Branches may live on GPU VRAM or pinned host RAM; host-resident branches are transferred
    asymmetrically in bounded ``arm_batch`` packs so peak GPU scratch stays strictly bounded while
    amortizing layer-weight reads across packed branches.
    """
    if not branches:
        return
    if getattr(lmod, "_fitq_noop_passthrough", False):
        return
    n_cal = int(cal_ids.shape[0])
    s_max = int(cal_ids.shape[1])

    idx = 0
    while idx < len(branches):
        k_pack = max(1, min(int(arm_batch_box[0]), len(branches) - idx))
        bs = max(1, min(int(fwd_bs_box[0]), n_cal))
        if k_pack == 1:
            _name, h_buf = branches[idx]
            on_cpu = h_buf.device.type != dev.type
            h_dev = h_buf.to(dev, non_blocking=on_cpu) if on_cpu else h_buf
            h_tmp = torch.empty_like(h_dev)
            _run_layer_rows(arch, lmod, l_i, h_dev, h_tmp, cal_ids, cal_lens, app_idx, is_looped, fwd_bs_box)
            if on_cpu:
                h_buf.copy_(h_tmp, non_blocking=False)
                del h_dev, h_tmp
            else:
                h_buf.copy_(h_tmp)
                del h_tmp
            idx += 1
            continue

        pack = branches[idx : idx + k_pack]
        try:
            for i in range(0, n_cal, bs):
                j = min(n_cal, i + bs)
                Si = max(cal_lens[i:j])
                r_cnt = j - i
                x_parts = []
                for _nm, hb in pack:
                    sl = hb[i:j, :Si]
                    x_parts.append(sl.to(dev, non_blocking=(sl.device.type == "cpu")) if sl.device != dev else sl)
                x_cat = torch.cat(x_parts, dim=0)
                ids_cat = cal_ids[i:j, :Si].repeat(k_pack, 1)
                y_cat = (
                    arch.run_layer(lmod, l_i, x_cat, ids_cat, app=app_idx)
                    if is_looped
                    else arch.run_layer(lmod, l_i, x_cat, ids_cat)
                )
                for b_k in range(k_pack):
                    y_k = y_cat[b_k * r_cnt : (b_k + 1) * r_cnt]
                    dst_buf = pack[b_k][1]
                    if dst_buf.device == dev:
                        dst_buf[i:j, :Si].copy_(y_k)
                    else:
                        dst_buf[i:j, :Si].copy_(y_k.to(dst_buf.device, non_blocking=False))
                    if Si < s_max:
                        dst_buf[i:j, Si:].zero_()
                del x_parts, x_cat, ids_cat, y_cat
            idx += k_pack
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
            if k_pack <= 1 and not is_oom:
                raise
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            new_k = max(1, k_pack // 2)
            _say(
                f"L{l_i:02d}: reducing arm_batch {k_pack} -> {new_k} "
                f"({'OOM' if is_oom else type(exc).__name__})"
            )
            arm_batch_box[0] = new_k
            if k_pack == 1 and is_oom and fwd_bs_box[0] > 1:
                fwd_bs_box[0] = max(1, fwd_bs_box[0] // 2)
            elif k_pack == 1:
                raise


def _choose_wavefront_capacities(
    *,
    dev: torch.device,
    branch_bytes: int,
    max_layer_bf16_b: int,
    max_wavefront_gib: float | None,
    max_host_ram_bytes: int | None,
) -> tuple[int, int]:
    """Return ``(gpu_slots, total_wavefront_slots)`` keeping VRAM and host RAM strictly bounded."""
    from fitq.convert.runner import available_host_ram_bytes

    b_sz = max(1, int(branch_bytes))
    if dev.type != "cuda" or not torch.cuda.is_available():
        host_b = available_host_ram_bytes(fallback=(8 << 30), max_host_ram_bytes=max_host_ram_bytes) or (8 << 30)
        cap_b = int(min(host_b * 0.4, (max_wavefront_gib or 8.0) * float(1 << 30)))
        slots = max(4, min(64, cap_b // b_sz))
        return slots, slots

    free_b, total_b = mem_get_info(dev)
    # Reserve generous headroom for active layer weights + chunked 3D stand-in + packed forward scratch + allocator cushion
    reserve_b = max(int(16 << 30), int(2.4 * max_layer_bf16_b) + int(10 << 30), int(total_b * 0.35))
    avail_vram = max(0, int(free_b) - reserve_b)
    if max_wavefront_gib is not None and float(max_wavefront_gib) > 0.0:
        gpu_budget_b = min(avail_vram, int(float(max_wavefront_gib) * float(1 << 30)))
    else:
        gpu_budget_b = int(avail_vram * 0.58)
    gpu_slots = max(0, gpu_budget_b // b_sz)

    # Stay 100% GPU-resident when VRAM holds >= 24 branches (avoids PCIe branch bounce); spill only on tighter cards
    host_b = available_host_ram_bytes(fallback=0, max_host_ram_bytes=max_host_ram_bytes) or 0
    host_budget_b = max(0, int(host_b * 0.35) - int(12 << 30))
    cpu_slots = max(0, min(48, host_budget_b // b_sz)) if (gpu_slots < 24 and host_budget_b > b_sz) else 0
    total_slots = max(4, gpu_slots + cpu_slots)
    return gpu_slots, total_slots


@torch.no_grad()
def _score_final_hiddens(
    *,
    arch: Any,
    clean_fin: torch.Tensor,
    arms_fin: dict[str, torch.Tensor],
    W_head: torch.Tensor,
    dev: torch.device,
    logit_chunk: int = 512,
) -> dict[str, float]:
    """Compute exact FP32 forward KL ``KL(P_clean || P_pert)`` for every branch in ``arms_fin``."""
    n_tot = int(clean_fin.shape[0])
    arm_names = list(arms_fin.keys())
    if n_tot == 0 or not arm_names:
        return {}
    kl_sums = {nm: 0.0 for nm in arm_names}
    for c0 in range(0, n_tot, logit_chunk):
        c1 = min(n_tot, c0 + logit_chunk)
        tl = arch.logits(clean_fin[c0:c1].to(dev, dtype=W_head.dtype), W_head).float()
        if not torch.isfinite(tl).all():
            raise DamageScaleError(f"non-finite clean logits at scored token chunk {c0}:{c1}")
        log_p = F.log_softmax(tl, dim=-1)
        p = log_p.exp()
        del tl
        for nm in arm_names:
            ql = arch.logits(arms_fin[nm][c0:c1].to(dev, dtype=W_head.dtype), W_head).float()
            if not torch.isfinite(ql).all():
                raise DamageScaleError(f"non-finite perturbed logits for {nm!r} at chunk {c0}:{c1}")
            log_q = F.log_softmax(ql, dim=-1)
            kl = (p * (log_p - log_q)).sum(dim=-1, dtype=torch.float64).clamp_min(0.0)
            kl_sums[nm] += float(kl.sum().item())
            del ql, log_q, kl
        del log_p, p
    return {nm: round(kl_sums[nm] / float(n_tot), 10) for nm in arm_names}


@torch.no_grad()
def _score_head_widths(
    *,
    arch: Any,
    clean_fin: torch.Tensor,
    W_head: torch.Tensor,
    head_widths: tuple[str, ...],
    seed: int,
    rot_in_max: int | None,
    dev: torch.device,
    logit_chunk: int = 512,
) -> dict[str, float]:
    """Measure exact forward KL for ``lm_head`` across ``head_widths`` directly on ``clean_fin``."""
    from fitq.budget.sens_clean import _unit_seed

    n_tot = int(clean_fin.shape[0])
    if n_tot == 0 or not head_widths:
        return {}
    specs = [PROBE_SPECS_20[f"{w}_eq"] for w in head_widths]
    h_seed = _unit_seed("head", seed)
    res_list = _rotated_standin_2d_multi(
        W_head, specs, seed=h_seed, rot_out=True, rot_in_max=rot_in_max, chunk_rows=8192,
    )
    q_heads = [r[0] for r in res_list]
    kl_sums = [0.0] * len(head_widths)
    for c0 in range(0, n_tot, logit_chunk):
        c1 = min(n_tot, c0 + logit_chunk)
        cf = clean_fin[c0:c1].to(dev, dtype=W_head.dtype)
        tl = arch.logits(cf, W_head).float()
        if not torch.isfinite(tl).all():
            raise DamageScaleError("non-finite clean logits while scoring lm_head")
        log_p = F.log_softmax(tl, dim=-1)
        p = log_p.exp()
        del tl
        for wi, qh in enumerate(q_heads):
            qh_d = qh.to(dev, dtype=W_head.dtype) if (qh.device != dev or qh.dtype != W_head.dtype) else qh
            ql = arch.logits(cf, qh_d).float()
            if not torch.isfinite(ql).all():
                raise DamageScaleError(f"non-finite lm_head logits at width {head_widths[wi]!r}")
            log_q = F.log_softmax(ql, dim=-1)
            kl_sums[wi] += float((p * (log_p - log_q)).sum(dim=-1, dtype=torch.float64).clamp_min(0.0).sum().item())
            del ql, log_q
        del log_p, p
    del q_heads, res_list
    return {w: round(s / float(n_tot), 10) for w, s in zip(head_widths, kl_sums)}


@torch.no_grad()
def _extract_scored_final(
    arch: Any,
    h_buf: torch.Tensor,
    cal_lens: list[int],
    row_pos_dev: list[torch.Tensor],
    dev: torch.device,
) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for r, pos_d in enumerate(row_pos_dev):
        if int(pos_d.numel()) == 0:
            continue
        Sr = cal_lens[r]
        hr = h_buf[r : r + 1, :Sr]
        if hr.device != dev:
            hr = hr.to(dev)
        fr = arch.final(hr)[0].index_select(0, pos_d)
        parts.append(fr.to("cpu"))
    return torch.cat(parts, dim=0)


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


@torch.no_grad()
def _spawn_task_branches(
    *,
    arch: Any,
    lmod: nn.Module,
    l_i: int,
    layer_pfx: str,
    task: dict[str, Any],
    st: Any,
    h_clean: torch.Tensor,
    cal_ids: torch.Tensor,
    cal_lens: list[int],
    app_idx: int,
    is_looped: bool,
    fwd_bs_box: list[int],
    dev: torch.device,
    base_seed: int,
    rot_in_max: int | None,
    alloc_branch_fn: Any,
) -> list[tuple[str, torch.Tensor]]:
    """Build rotated stand-in weights across ``task['widths']`` (chunking large 3D tensors to bound VRAM) and spawn branches."""
    from fitq.budget.sens_clean import _unit_seed
    from fitq.convert.runner import resolve_unit_params

    widths: tuple[str, ...] = task["widths"]
    pair_specs = [PROBE_SPECS_20[f"{w}_eq"] for w in widths]
    task_id = str(task["task_id"])

    # Resolve all parameters belonging to this task
    resolved_params: list[tuple[nn.Parameter, torch.Tensor, int]] = []
    seen_pids: set[int] = set()
    max_param_bytes = 0
    has_3d = False
    for u in task["units"]:
        params = resolve_unit_params(
            lmod, l_i, layer_pfx, u.keys, u.role, u.uid, st=st, error_cls=DamageScaleError,
        )
        u_seed = _unit_seed(u.uid, base_seed)
        for p_ord, p in enumerate(params):
            pid = id(p)
            if pid in seen_pids:
                continue
            seen_pids.add(pid)
            W_orig = p.data
            max_param_bytes = max(max_param_bytes, int(W_orig.nbytes))
            has_3d = has_3d or (W_orig.ndim == 3)
            resolved_params.append((p, W_orig, u_seed + p_ord * 17))

    # Chunk width specs for large 3D tensors so stand-ins stay in GPU VRAM without CPU/PCIe roundtrip or OOM.
    # Because _rotated_standin_3d_multi derives signs deterministically from p_seed, chunking is bit-exact.
    w_chunk = len(widths)
    if has_3d and dev.type == "cuda" and max_param_bytes > (256 << 20):
        free_b, _ = mem_get_info(dev)
        # Keep stand-in chunk <= 32% of currently free VRAM (e.g. 2 widths x 6.44 GiB = 12.9 GiB on 96 GB GPU)
        w_chunk = max(1, min(len(widths), int(free_b * 0.32) // max(1, max_param_bytes)))

    spawned: list[tuple[str, torch.Tensor]] = []
    for c0 in range(0, len(widths), w_chunk):
        c1 = min(len(widths), c0 + w_chunk)
        sub_widths = widths[c0:c1]
        sub_specs = pair_specs[c0:c1]
        param_entries: list[tuple[nn.Parameter, torch.Tensor, list[torch.Tensor]]] = []
        for p, W_orig, p_seed in resolved_params:
            if W_orig.ndim == 3:
                out_dev_3d = W_orig.device
                if dev.type == "cuda" and W_orig.device.type == "cuda":
                    free_b, _ = mem_get_info(dev)
                    if len(sub_specs) * int(W_orig.nbytes) > int(free_b * 0.45):
                        out_dev_3d = torch.device("cpu")
                q_list = _rotated_standin_3d_multi(
                    W_orig, sub_specs, seed=p_seed, rot_out=True, rot_in_max=rot_in_max,
                    expert_batch=32, compute_dev=dev, out_dev=out_dev_3d, weights_only=True,
                )
            elif W_orig.ndim == 2:
                q_list = [
                    r[0]
                    for r in _rotated_standin_2d_multi(
                        W_orig, sub_specs, seed=p_seed, rot_out=True, rot_in_max=rot_in_max, chunk_rows=8192,
                    )
                ]
            else:
                q_list = [W_orig.clone() for _ in sub_specs]
            param_entries.append((p, W_orig, q_list))

        try:
            for wi, w_key in enumerate(sub_widths):
                for p, W_orig, q_list in param_entries:
                    q_t = q_list[wi]
                    p.data = (
                        q_t.to(W_orig.device, dtype=W_orig.dtype)
                        if (q_t.device != W_orig.device or q_t.dtype != W_orig.dtype)
                        else q_t
                    )
                h_tmp = torch.empty_like(h_clean)
                _run_layer_rows(arch, lmod, l_i, h_clean, h_tmp, cal_ids, cal_lens, app_idx, is_looped, fwd_bs_box)
                dst_buf = alloc_branch_fn(h_tmp)
                spawned.append((f"{task_id}@@{w_key}", dst_buf))
                del h_tmp
                for p, W_orig, q_list in param_entries:
                    p.data = W_orig
                    q_list[wi] = None  # type: ignore[call-overload]
        finally:
            for p, W_orig, _q_list in param_entries:
                p.data = W_orig
            del param_entries
            if has_3d and dev.type == "cuda":
                torch.cuda.empty_cache()
    return spawned


@torch.no_grad()
def _plain8_standin(W: torch.Tensor) -> torch.Tensor:
    """Symmetric per-row INT8 stand-in matching FITQ plain8 / int8row quantization."""
    wf = W.float()
    sc = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    q = (wf / sc).round().clamp(-127.0, 127.0) * sc
    return q.to(dtype=W.dtype)


def _resolve_alloc_width_tag(wm_groups: dict[str, str], u: AllocUnit) -> str:
    """Map an ``automap`` width_map entry for ``u`` to ``'exact'``, ``'8'``, or a FITQ 2.0 packed width."""
    raw = next((wm_groups.get(k) for k in u.keys if k in wm_groups), None)
    if raw is None:
        return "exact"
    s = str(raw).strip().lower()
    if s == "exact":
        return "exact"
    if s in ("8", "plain8", "int8", "int8row"):
        return "8"
    cw = SENS_WIDTH_ALIAS.get(s)
    if cw is not None and f"{cw}_eq" in PROBE_SPECS_20:
        return cw
    return "exact"


@torch.no_grad()
def _run_allocated_sigma_pass(
    *,
    model_path: Path,
    arch: Any,
    prefetcher: Any,
    sched: list[tuple[int, int]],
    is_looped: bool,
    info: dict[str, Any],
    units_meta: list[AllocUnit],
    ds_doc: dict[str, Any],
    bpw_grid: list[float],
    cal_ids: torch.Tensor,
    cal_vm: torch.Tensor,
    cal_lens: list[int],
    fwd_bs: int,
    dev: torch.device,
    dtype: torch.dtype,
    seed: int,
    model_settings: str | None,
    single_node: bool,
    noise_mode: str = "weight_rms",
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Run unit-level allocation from ``ds_doc`` + ONE real-rotated-standin shadow forward pass for ``bpw_grid``.

    Applies actual rotated stand-in weights (``_rotated_standin_3d_multi`` for ``experts.gate_up`` and
    ``experts.down`` at their exact independent allocated widths, ``_rotated_standin_2d_multi`` for
    quantized core linears, symmetric per-row INT8 for ``plain8``/``int8row``, and clean weights for
    ``exact``) directly onto ``lmod`` (restored in ``try/finally``) so downstream router-margin noise
    ``sigma_l`` reflects true non-Gaussian shrinkage and separate ``gate_up`` vs ``down`` width splits.
    """
    from fitq.budget import automap
    from fitq.budget.router_stein import (
        _compute_choice_and_scores_from_gate_input,
        _extract_gate_hook_args,
        resolve_router_module,
    )
    from fitq.budget.sens_clean import _unit_seed
    from fitq.budget.sens_fast import fused_experts_module, release_layer_mod, stage_clean_experts_on_gpu
    from fitq.convert.families._common import topk_lowest
    from fitq.convert.runner import ple_ctx, resolve_unit_params, run_app

    rot_in_max: int | None = None if single_node else 128
    st = info.get("settings")
    is_moe_model = bool(info.get("is_moe") and int(info.get("n_experts") or 0) > 1)
    units_by_layer: dict[int, list[AllocUnit]] = defaultdict(list)
    for u in units_meta:
        if u.layer is not None and int(u.layer) >= 0:
            units_by_layer[int(u.layer)].append(u)

    # 1. Build a temporary sensitivity.json from ds_doc and run fast unit-level automap for every target bpw
    full_curves = apply_damage_scale_to_curves({}, ds_doc)
    tmp_sens_doc = {
        "format": "fitq-sensitivity/2",
        "schema": "fitq-sensitivity/2",
        "fitq_format": "2.0",
        "method": "fisher_1bwd",
        "model": str(model_path),
        "default_depth_rebalance_beta": 0.0,
        "units": full_curves,
    }
    alloc_summary_by_bpw: dict[str, dict[str, Any]] = {}
    alloc_expert_widths_by_bpw: dict[str, dict[str, dict[str, str]]] = {}
    unit_width_by_bpw: dict[str, dict[str, str]] = {}
    bpw_keys: list[str] = []

    with tempfile.TemporaryDirectory(prefix="fitq_ds_sigma_") as tmpdir:
        tmp_sens_p = Path(tmpdir) / "sensitivity.json"
        atomic_write_json(tmp_sens_p, tmp_sens_doc, indent=None, sort_keys=True)
        for bpw_v in bpw_grid:
            bk = f"{float(bpw_v):g}"
            bpw_keys.append(bk)
            am_res = automap.generate(
                model_path,
                bpw=float(bpw_v),
                alloc="sensitivity",
                sensitivity_dir=tmp_sens_p,
                model_settings=model_settings,
                per_expert=False,
                depth_rebalance_beta=0.0,
                rot_in_sharded_max=rot_in_max,
                fmt="2.0",
            )
            wm_groups = am_res["width_map"]["groups"]
            summ = am_res["summary"]
            alloc_summary_by_bpw[bk] = {
                "target_bpw": float(bpw_v),
                "predicted_bpw": summ.get("predicted_bpw"),
                "head_width": summ.get("head_width"),
                "code_shares": summ.get("code_shares"),
            }
            u_map: dict[str, str] = {}
            ex_w_map: dict[str, dict[str, str]] = {}
            for u in units_meta:
                if u.layer is None or int(u.layer) < 0:
                    continue
                w_tag = _resolve_alloc_width_tag(wm_groups, u)
                u_map[u.uid] = w_tag
                if u.is_expert:
                    lk = str(int(u.layer))
                    ek = "down" if (u.expert_kind == "down" or u.uid.endswith(".down")) else "gate_up"
                    ex_w_map.setdefault(lk, {})[ek] = w_tag
            unit_width_by_bpw[bk] = u_map
            alloc_expert_widths_by_bpw[bk] = ex_w_map

    # 2. Run ONE clean + G real-rotated-standin shadow forward pass across all layers
    n_cal = int(cal_ids.shape[0])
    h_clean = arch.embed(cal_ids).to(dev, dtype=dtype)
    h_shadows: dict[str, torch.Tensor] = {bk: h_clean.clone() for bk in bpw_keys}
    sigma_by_bpw: dict[str, dict[str, float]] = {bk: {} for bk in bpw_keys}
    diag_by_bpw: dict[str, dict[str, Any]] = {bk: {} for bk in bpw_keys}

    A = len(sched)
    t_sig0 = time.monotonic()
    for app_idx, (l_i, _pass_i) in enumerate(sched):
        nxt_l = sched[app_idx + 1][0] if app_idx + 1 < A else None
        with ple_ctx(arch, [l_i], cal_ids):
            lmod = prefetcher.build(l_i, nxt_l)
            if getattr(lmod, "_fitq_noop_passthrough", False):
                release_layer_mod(arch, lmod)
                continue
            if is_moe_model:
                from fitq.convert.hout import _set_experts
                _set_experts(arch, lmod, "grouped_seq" if dev.type == "cuda" else "loop")
            ex_mod, has_fused_ex = fused_experts_module(arch, lmod, is_moe=is_moe_model)
            gate_mod = resolve_router_module(lmod, arch)
            is_moe_l = bool(has_fused_ex and ex_mod is not None and gate_mod is not None)

            try:
                with (
                    stage_clean_experts_on_gpu(ex_mod, dev, bwd_bs=fwd_bs)
                    if (has_fused_ex and ex_mod is not None)
                    else contextlib.nullcontext(False)
                ):
                    # 2a. Single clean pass captures clean gate inputs once for ALL bpw_grid targets
                    clean_gates: list[tuple[torch.Tensor, torch.Tensor | None]] = []
                    cl_handles: list[Any] = []
                    if is_moe_l and gate_mod is not None:
                        def _cl_pre(_m, args):
                            xg, eb = _extract_gate_hook_args(args)
                            if xg is not None:
                                clean_gates.append((xg.detach(), eb.detach() if eb is not None else None))
                        cl_handles.append(gate_mod.register_forward_pre_hook(_cl_pre))
                    h_clean_next = torch.zeros_like(h_clean)
                    try:
                        for i in range(0, n_cal, fwd_bs):
                            j = min(n_cal, i + fwd_bs)
                            Si = max(cal_lens[i:j])
                            h_clean_next[i:j, :Si].copy_(
                                run_app(arch, lmod, l_i, h_clean[i:j, :Si], cal_ids[i:j, :Si], app_idx, is_looped)
                            )
                    finally:
                        for h in cl_handles:
                            h.remove()

                    # 2b. Build deduplicated real rotated stand-in tensors ONCE per unit across bpw_grid
                    lpfx = arch.layer_prefix(l_i)
                    layer_units = units_by_layer.get(int(l_i), [])
                    param_orig: dict[int, tuple[nn.Parameter, torch.Tensor]] = {}
                    param_standins: dict[tuple[int, str], torch.Tensor] = {}
                    param_width_for_bpw: dict[str, list[tuple[int, str]]] = {bk: [] for bk in bpw_keys}
                    seen_param_units: set[int] = set()

                    for u in layer_units:
                        w_by_bk = {bk: unit_width_by_bpw[bk].get(u.uid, "exact") for bk in bpw_keys}
                        active_ws = {w for w in w_by_bk.values() if w != "exact"}
                        if not active_ws:
                            continue
                        params = resolve_unit_params(
                            lmod, l_i, lpfx, u.keys, u.role, u.uid, st=st, error_cls=DamageScaleError,
                        )
                        u_seed = _unit_seed(u.uid, seed)
                        packed_ws = [w for w in WIDTH_ORDER if w in active_ws and w != "8"]
                        pair_specs = [PROBE_SPECS_20[f"{w}_eq"] for w in packed_ws]
                        need_p8 = "8" in active_ws

                        for p_ord, p in enumerate(params):
                            pid = id(p)
                            if pid in seen_param_units:
                                continue
                            seen_param_units.add(pid)
                            W_orig = p.data
                            param_orig[pid] = (p, W_orig)
                            p_seed = u_seed + p_ord * 17
                            if packed_ws:
                                if W_orig.ndim == 3:
                                    out_dev_3d = W_orig.device
                                    if dev.type == "cuda" and W_orig.device.type == "cuda":
                                        free_b, _ = mem_get_info(dev)
                                        if len(pair_specs) * int(W_orig.nbytes) > int(free_b * 0.45):
                                            out_dev_3d = torch.device("cpu")
                                    q_list = _rotated_standin_3d_multi(
                                        W_orig, pair_specs, seed=p_seed, rot_out=True, rot_in_max=rot_in_max,
                                        expert_batch=32, compute_dev=dev, out_dev=out_dev_3d, weights_only=True,
                                    )
                                elif W_orig.ndim == 2:
                                    q_list = [
                                        r[0]
                                        for r in _rotated_standin_2d_multi(
                                            W_orig, pair_specs, seed=p_seed, rot_out=True,
                                            rot_in_max=rot_in_max, chunk_rows=8192,
                                        )
                                    ]
                                else:
                                    q_list = [W_orig.clone() for _ in pair_specs]
                                for wk, qt in zip(packed_ws, q_list):
                                    param_standins[(pid, wk)] = qt
                            if need_p8:
                                param_standins[(pid, "8")] = _plain8_standin(W_orig)
                            for bk in bpw_keys:
                                wb = w_by_bk[bk]
                                if wb != "exact":
                                    param_width_for_bpw[bk].append((pid, wb))

                    # 2c. Advance each bpw_grid shadow trajectory under its exact allocated stand-in weights
                    for bk in bpw_keys:
                        shadow_gates: list[tuple[torch.Tensor, torch.Tensor | None]] = []
                        sh_handles: list[Any] = []
                        if is_moe_l and gate_mod is not None:
                            def _sh_pre(_m, args):
                                xg, eb = _extract_gate_hook_args(args)
                                if xg is not None:
                                    shadow_gates.append((xg.detach(), eb.detach() if eb is not None else None))
                            sh_handles.append(gate_mod.register_forward_pre_hook(_sh_pre))
                        swapped_pids: list[int] = []
                        try:
                            for pid, wb in param_width_for_bpw[bk]:
                                p, W_orig = param_orig[pid]
                                qt = param_standins[(pid, wb)]
                                p.data = (
                                    qt.to(W_orig.device, dtype=W_orig.dtype)
                                    if (qt.device != W_orig.device or qt.dtype != W_orig.dtype)
                                    else qt
                                )
                                swapped_pids.append(pid)
                            h_sh = h_shadows[bk]
                            h_sh_next = torch.zeros_like(h_sh)
                            for i in range(0, n_cal, fwd_bs):
                                j = min(n_cal, i + fwd_bs)
                                Si = max(cal_lens[i:j])
                                h_sh_next[i:j, :Si].copy_(
                                    run_app(arch, lmod, l_i, h_sh[i:j, :Si], cal_ids[i:j, :Si], app_idx, is_looped)
                                )
                            h_shadows[bk] = h_sh_next
                        finally:
                            for pid in swapped_pids:
                                p, W_orig = param_orig[pid]
                                p.data = W_orig
                            for h in sh_handles:
                                h.remove()

                        # Exact operating margin noise sigma_l + flip diagnostics on valid tokens
                        if is_moe_l and gate_mod is not None and clean_gates and len(clean_gates) == len(shadow_gates):
                            K = int(gate_mod.top_k)
                            dm_sq_sum = 0.0
                            n_tok_tot = 0
                            any_flip_cnt = 0
                            tot_flips = 0
                            b_idx = 0
                            for i in range(0, n_cal, fwd_bs):
                                j = min(n_cal, i + fwd_bs)
                                Si = max(cal_lens[i:j])
                                vm_b = cal_vm[i:j, :Si].reshape(-1)
                                xg_cl, eb_cl = clean_gates[b_idx]
                                xg_sh, eb_sh = shadow_gates[b_idx]
                                b_idx += 1
                                c_cl, _sc_cl, _ = _compute_choice_and_scores_from_gate_input(
                                    gate_mod, arch, xg_cl, extra_bias=eb_cl,
                                )
                                c_sh, _sc_sh, _ = _compute_choice_and_scores_from_gate_input(
                                    gate_mod, arch, xg_sh, extra_bias=eb_sh,
                                )
                                _, top_cl = topk_lowest(c_cl, K + 1)
                                _, top_sh = topk_lowest(c_sh, K)
                                idx_K = top_cl[:, K - 1]
                                idx_K1 = top_cl[:, K]
                                m_cl = c_cl.gather(1, idx_K[:, None]).squeeze(-1) - c_cl.gather(1, idx_K1[:, None]).squeeze(-1)
                                m_sh = c_sh.gather(1, idx_K[:, None]).squeeze(-1) - c_sh.gather(1, idx_K1[:, None]).squeeze(-1)
                                dm = (m_sh - m_cl)[vm_b].double()
                                n_v = int(dm.numel())
                                if n_v > 0:
                                    dm_sq_sum += float((dm * dm).sum().item())
                                    n_tok_tot += n_v
                                    ids_cl = top_cl[vm_b, :K]
                                    ids_sh = top_sh[vm_b, :K]
                                    matches = (ids_sh.unsqueeze(2) == ids_cl.unsqueeze(1)).any(dim=2).sum(dim=1)
                                    flips = K - matches
                                    any_flip_cnt += int((flips > 0).sum().item())
                                    tot_flips += int(flips.sum().item())
                            if n_tok_tot > 0:
                                sigma_l = max(math.sqrt(dm_sq_sum / float(n_tok_tot)), 1e-6)
                                sigma_by_bpw[bk][str(int(l_i))] = round(float(sigma_l), 8)
                                diag_by_bpw[bk][str(int(l_i))] = {
                                    "sigma_l": round(float(sigma_l), 8),
                                    "n_tokens": float(n_tok_tot),
                                    "shadow_any_flip_rate": round(float(any_flip_cnt) / float(n_tok_tot), 6),
                                    "shadow_mean_flips_per_tok": round(float(tot_flips) / float(n_tok_tot), 6),
                                    "shadow_slot_flip_rate": round(float(tot_flips) / float(n_tok_tot * K), 6),
                                }

                    h_clean = h_clean_next
                    del clean_gates, param_standins, param_orig, param_width_for_bpw
            finally:
                release_layer_mod(arch, lmod)
                del ex_mod, lmod
                if is_moe_model and dev.type == "cuda":
                    torch.cuda.empty_cache()

    del h_clean, h_shadows
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    sigma_meta = {
        "sigma_method": "allocated_rotated_standin",
        "grid": [float(b) for b in bpw_grid],
        "calib_rows": int(cal_ids.shape[0]),
        "noise_mode": str(noise_mode),
        "elapsed_s": round(time.monotonic() - t_sig0, 2),
        "alloc_summary_by_bpw": alloc_summary_by_bpw,
        "alloc_expert_widths_by_bpw": alloc_expert_widths_by_bpw,
        "shadow_diag_by_bpw": diag_by_bpw,
    }
    _say(
        f"allocated rotated-standin shadow sigma_l calibrated for bpw grid {bpw_grid} "
        f"({len(next(iter(sigma_by_bpw.values()), {}))} MoE layers) in {sigma_meta['elapsed_s']:.1f}s"
    )
    return sigma_by_bpw, sigma_meta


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
    bench_layers: int = 0,
) -> dict[str, Any]:
    """Run Pass 0.5 pure-forward multi-width empirical KL calibration and write ``damage_scale.json``."""
    from fitq.budget.sens_clean import _load_calib_tokens_stratified_plan
    from fitq.budget.sens_fast import fused_experts_module, release_layer_mod, stage_clean_experts_on_gpu
    from fitq.convert.families import load_arch
    from fitq.convert.runner import (
        LayerPrefetcher,
        arch_schedule_info,
        free_cuda_mem,
        ple_ctx,
        proportional_vram_reserve_gib,
    )
    from fitq.convert.runtime.streamio import compute_valid_seq_lens

    t0 = time.monotonic()
    cg = str(core_granularity or "layer_role").strip().lower()
    if cg not in VALID_CORE_GRANULARITIES:
        raise DamageScaleError(f"--core-granularity must be one of {VALID_CORE_GRANULARITIES}, got {core_granularity!r}")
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

        # Default multi-arm batching: pack branches up to <= 16 stacked rows per layer call (bounds scratch safely)
        eff_fwd_bs = min(int(fwd_bs), B)
        eff_arm_batch = int(arm_batch) if int(arm_batch) > 0 else (
            max(1, min(4, 16 // max(1, eff_fwd_bs))) if dev.type == "cuda" else 1
        )
        _say(
            f"start: B={B} rows x S={s_cal} tok (valid={n_valid_tot:,}, scored={n_scored_tot:,}), "
            f"carry_w={carry_w} ({branch_bytes / float(1 << 20):.1f} MiB/branch), "
            f"expert_w={list(eff_widths_expert)}, core_w={list(eff_widths_core)} ({cg}), "
            f"branches={n_tot_branches}, wavefronts={len(wavefronts)} (gpu_slots={gpu_slots}, total_slots={total_slots}), "
            f"fwd_bs={eff_fwd_bs}, arm_batch={eff_arm_batch}"
        )

        # Save clean layer-entry checkpoints for wavefronts 1..K-1 on CPU during Wavefront 0 (when non-looped/no-history)
        can_checkpoint_entry = (not is_looped) and (not has_history)
        needed_entry_layers = {wf["start_layer"] for wf in wavefronts[1:]} if can_checkpoint_entry else set()
        saved_clean_entry: dict[int, torch.Tensor] = {}
        clean_fin: torch.Tensor | None = None
        W_head_cpu = arch.head_weight().to("cpu", dtype=torch.float32)

        fwd_bs_box = [eff_fwd_bs]
        arm_batch_box = [eff_arm_batch]

        for wf_idx, wf in enumerate(wavefronts):
            t_wf0 = time.monotonic()
            wf_start_l = int(wf["start_layer"])
            wf_tasks = wf["tasks_by_layer"]
            if wf_idx == 0 or not can_checkpoint_entry:
                start_app = 0
                h_clean = h_embed.clone()
            else:
                start_app = next(ai for ai, (li, _pi) in enumerate(sched) if li == wf_start_l)
                h_clean = saved_clean_entry.pop(wf_start_l).to(dev, dtype=dtype)

            active_branches: list[tuple[str, torch.Tensor]] = []
            gpu_used_slots = [0]

            def _alloc_branch(h_tmp: torch.Tensor) -> torch.Tensor:
                if gpu_used_slots[0] < gpu_slots:
                    gpu_used_slots[0] += 1
                    return h_tmp.clone()
                # Spill branch to pinned host RAM (or standard CPU RAM on non-CUDA)
                if dev.type == "cuda":
                    try:
                        dst = torch.empty(h_tmp.shape, dtype=h_tmp.dtype, device="cpu", pin_memory=True)
                        dst.copy_(h_tmp, non_blocking=False)
                        return dst
                    except RuntimeError:
                        pass
                return h_tmp.detach().to("cpu").contiguous()

            h_clean_tmp = torch.empty_like(h_clean)
            for app_idx in range(start_app, A):
                l_i, _pass_i = sched[app_idx]
                nxt_l = sched[app_idx + 1][0] if app_idx + 1 < A else None
                if wf_idx == 0 and l_i in needed_entry_layers and l_i not in saved_clean_entry:
                    saved_clean_entry[l_i] = h_clean.detach().to("cpu").contiguous()

                t_l0 = time.monotonic()
                with ple_ctx(arch, [l_i], cal_ids, max_bytes=max_host_ram_bytes):
                    if is_uni_cuda:
                        release_unified_cuda_cache(dev)
                    lmod = prefetcher.build(l_i, nxt_l)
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
                            # 1. Advance existing perturbed branches in this wavefront through clean lmod
                            if active_branches:
                                _advance_branches_batched(
                                    arch=arch, lmod=lmod, l_i=l_i, branches=active_branches,
                                    cal_ids=cal_ids, cal_lens=cal_lens, app_idx=app_idx, is_looped=is_looped,
                                    fwd_bs_box=fwd_bs_box, arm_batch_box=arm_batch_box, dev=dev,
                                )

                            # 2. Spawn new branches for tasks belonging to this layer in this wavefront
                            if l_i in wf_tasks:
                                lpfx = arch.layer_prefix(l_i)
                                for task in wf_tasks[l_i]:
                                    new_b = _spawn_task_branches(
                                        arch=arch, lmod=lmod, l_i=l_i, layer_pfx=lpfx, task=task, st=st,
                                        h_clean=h_clean, cal_ids=cal_ids, cal_lens=cal_lens,
                                        app_idx=app_idx, is_looped=is_looped, fwd_bs_box=fwd_bs_box,
                                        dev=dev, base_seed=seed, rot_in_max=rot_in_max,
                                        alloc_branch_fn=_alloc_branch,
                                    )
                                    active_branches.extend(new_b)

                            # 3. Advance clean trajectory (needed for spawning downstream layers & wf 0 clean_fin)
                            need_clean = (wf_idx == 0) or any(
                                sched[k][0] in wf_tasks for k in range(app_idx + 1, A)
                            )
                            if need_clean:
                                _run_layer_rows(
                                    arch, lmod, l_i, h_clean, h_clean_tmp, cal_ids, cal_lens,
                                    app_idx, is_looped, fwd_bs_box,
                                )
                                h_clean.copy_(h_clean_tmp)
                    finally:
                        release_layer_mod(arch, lmod)
                        del ex_mod, lmod
                        if is_moe and dev.type == "cuda":
                            torch.cuda.empty_cache()

                dt_l = time.monotonic() - t_l0
                if wf_idx == 0 and len(layer_timings) < 12:
                    layer_timings.append({
                        "layer": int(l_i), "active_branches": len(active_branches), "elapsed_s": round(dt_l, 3),
                    })
                if (app_idx == start_app) or ((app_idx + 1) % 12 == 0) or (app_idx + 1 == A):
                    _say(
                        f"wf {wf_idx + 1}/{len(wavefronts)} L{l_i:02d}/{n_layers - 1:02d}: "
                        f"active={len(active_branches)} (gpu={gpu_used_slots[0]}) "
                        f"layer_s={dt_l:.2f}s fwd_bs={fwd_bs_box[0]} arm_batch={arm_batch_box[0]} "
                        f"total_elapsed={time.monotonic() - t0:.1f}s"
                    )

            # Extract scored final hidden states & score wavefront against clean logits
            if wf_idx == 0:
                clean_fin = _extract_scored_final(arch, h_clean, cal_lens, row_pos_dev, dev)
            arms_fin: dict[str, torch.Tensor] = {}
            for b_name, b_buf in active_branches:
                arms_fin[b_name] = _extract_scored_final(arch, b_buf, cal_lens, row_pos_dev, dev)
            active_branches.clear()
            del h_clean, h_clean_tmp
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            assert clean_fin is not None
            W_head_dev = W_head_cpu.to(dev)
            if wf_idx == 0 and head_unit is not None:
                head_kl = _score_head_widths(
                    arch=arch, clean_fin=clean_fin, W_head=W_head_dev,
                    head_widths=eff_widths_core, seed=seed, rot_in_max=rot_in_max, dev=dev,
                )
                _say(f"lm_head measured: {head_kl}")
            wf_scores = _score_final_hiddens(
                arch=arch, clean_fin=clean_fin, arms_fin=arms_fin, W_head=W_head_dev, dev=dev,
            )
            del W_head_dev, arms_fin
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            for b_name, kl_v in wf_scores.items():
                tid, wk = b_name.rsplit("@@", 1)
                raw_task_kl[tid][wk] = float(kl_v)
            _say(
                f"wf {wf_idx + 1}/{len(wavefronts)} scored {len(wf_scores)} branches in "
                f"{time.monotonic() - t_wf0:.1f}s (total {time.monotonic() - t0:.1f}s)"
            )

        del h_embed, saved_clean_entry, W_head_cpu, clean_fin
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Assemble canonical unit table (splitting core_groups by numel for standalone use while
        # keeping core_groups intact so fisher_sens can split by 256-row Fisher ratios!)
        units_out: dict[str, dict[str, float]] = {}
        for gid, grp in core_groups.items():
            if gid in raw_task_kl:
                grp["kl"] = {w: raw_task_kl[gid][w] for w in eff_widths_core if w in raw_task_kl[gid]}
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
            units_out["head"] = {w: round(float(head_kl[w]), 10) for w in eff_widths_core if w in head_kl}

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
            "wavefronts": len(wavefronts),
            "total_branches": int(n_tot_branches),
            "bench_layers": int(bench_layers),
            "layer_timings_sample": layer_timings,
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
    p.add_argument("--widths-expert", default=None,
                   help="Comma-separated routed-expert anchor widths (default: fq1,fq1p25,fq1p5,fq1p75,fq2,fq3)")
    p.add_argument("--widths-core", default=None,
                   help="Comma-separated core/head anchor widths (default: fq3,fq4,fq6)")
    p.add_argument("--core-granularity", default="layer_role", choices=list(VALID_CORE_GRANULARITIES),
                   help="Core probing granularity: layer_role (default, split via Fisher ratios) or unit")
    p.add_argument("--target-bpw", type=float, default=None,
                   help="Optional target bpw to run a unit-level allocation + allocated shadow pass for sigma_l")
    p.add_argument("--sigma-bpw-grid", default=None,
                   help="Optional comma-separated bpw grid (e.g. 2.5,2.8,3.5) for multi-target sigma_l storage")
    p.add_argument("--sigma-calib-rows", type=int, default=DEFAULT_SIGMA_CALIB_ROWS,
                   help="Rows used in the allocated shadow sigma_l forward pass (default: 8)")
    p.add_argument("--sigma-noise-mode", default="weight_rms", choices=["weight_rms", "output_rms"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--single-node", action="store_true")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"])
    p.add_argument("--max-host-ram", default=None, help="Optional host RAM cap in bytes")
    p.add_argument("--max-wavefront-gib", type=float, default=None, help="Optional VRAM wavefront budget in GiB")
    p.add_argument("--arm-batch", type=int, default=0, help="Branches packed per layer forward (0 = auto)")
    p.add_argument("--bench-layers", type=int, default=0, help="Measure only first N active layers for quick throughput profiling")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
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
            arm_batch=a.arm_batch, bench_layers=a.bench_layers,
        )
        return 0
    except Exception as e:
        print(f"fitq damage-scale: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main
    run_stage_main(main)
