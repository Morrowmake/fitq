# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Header-only deterministic FITQ 1.0 mixed-width allocator (``fitq plan`` / ``fitq quantize``).

Inspects ONLY ``config.json`` and ``*.safetensors`` headers (zero weight bytes loaded, zero GPU needed),
imports all canonical role rules from ``fitq.budget.rules``, solves via exact DP knapsack
(``fitq.budget.solve.dp`` + exact single/pair local polish), and delegates ALL VRAM / KV / disk /
conversion-resource calculations to ``fitq.budget.memory``:
  - Target by hardware-neutral VRAM + KV (``vram_gib``, ``cards``, ``context_tokens``, ``users``,
    ``kv_dtype``, ``reserve_gib``, ``drafter``), OR ``target_gb`` (on-disk GB), OR ``bpw`` (bits/weight).
  - Supports both ``alloc="fast"`` (header-only heuristic with ``L0``/``L_last`` soft floor and
    ``lm_head`` pinned to ``plain8``) and ``alloc="sensitivity"`` (real measured KL damage tables,
    unlocking ``lm_head`` across ``{t6, plain8}`` when a ``head`` curve is present).
  - Supports MoE-only ``prefer_speed=True`` (caps always-read non-expert layers at ``t6`` with mild
    active-read weight; refuses on dense models where read bytes are fixed at a given size).
  - Clean ``vision="omit"|"int8"|"exact"`` and ``mtp="omit"|"keep"`` sizing, keeping 1x on-disk
    ``int8row`` vision distinct from 2x BF16 expanded GPU VRAM under ``--include-vision-vram``,
    and accounting for multi-GPU replicated weights (``embed_tokens``, ``norms``, ``routers``, ``vision``).
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
import struct
import sys
from collections import Counter
from pathlib import Path

from fitq.budget import memory as mem
from fitq.budget import rules
from fitq.budget.rules import (
    OPTION2_LADDER,
    SENS_WIDTH_ALIAS as _SENS_WIDTH_ALIAS,
    WIDTH_BITS,
    WIDTH_CODE,
    WIDTH_MSE,
    WIDTH_ORDER,
)
from fitq.budget.solver import (
    _TO_SOLVE_W,
    build_pp_serving_vram,
    enforce_prefer_speed_moe,
    from_solve_w as _from_solve_w,
    polish_assignment as _polish_assignment,
    resolve_targeting_budget,
    solve_exact_dp_with_polish as _solve_exact_dp_with_polish,
    to_solve_w as _to_solve_w,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.format.codes import LOWBIT_GATE_WEIGHTS, VALID_BITS, VALID_BITS_20, parse_bits
from fitq.format.hadamard import (
    DEFAULT_SHARDED_ROT_IN_MAX,
    TP_COL_SHARDED_SUFFIXES,
    TP_ROW_SHARDED_SUFFIXES,
    is_tp_col_sharded,
    is_tp_row_sharded,
    native_tp_compatibility,
    resolve_rot_in_max,
    sharded_rot_in_cap,
    tp_safe_block,
    validate_rot_in_sharded_max,
    validate_tp_safe,
)


from fitq.budget.inspect_model import (
    ALLOCATION_SOURCE,
    ALLOCATION_SOURCE_FAST,
    ALLOCATION_SOURCE_SENS,
    AllocUnit,
    AutoMapError,
    ROLE_IMPORTANCE_DENSE,
    ROLE_IMPORTANCE_MOE,
    VALID_ALLOC,
    VALID_EMBEDDING,
    VALID_EMBEDDING_20,
    VALID_MTP,
    VALID_TABLE,
    VALID_TABLE_20,
    VALID_VISION,
    WIDTHMAP_FORMAT,
    _LAYER_RX,
    _PE_FRAC_MEAN_WIDTHS,
    _PER_EXPERT_RX,
    _depth_multiplier,
    _effective_weight_shape,
    _extract_has_history,
    _extract_loop_carry_mult,
    _extract_loop_passes,
    _extract_moe_params,
    _fallback_classify,
    _is_non16_or_tiny_2d,
    _is_quant_scale_sidecar,
    _map_settings_role,
    _width_bits,
    inspect_model,
    nearest_valid_bits,
    read_safetensors_headers,
    valid_embedding_modes,
    valid_table_modes,
)


def _collect_sensitivity_files(p: Path) -> list[Path]:
    """Discover sensitivity JSON files in ``p`` (flat ``*.json`` first; recursive ``<domain>/result.json`` only if top is empty)."""
    if p.is_file():
        return [p]
    if not p.is_dir():
        return []
    top = sorted(f for f in p.glob("*.json") if f.is_file() and not f.name.startswith("shard_"))
    if top:
        return top
    sub_all = sorted(
        f for f in p.rglob("*.json")
        if f.is_file()
        and f.parent != p
        and not any(part.startswith(".") for part in f.relative_to(p).parts)
        and not f.name.startswith("shard_")
    )
    if not sub_all:
        return []
    res_files = [f for f in sub_all if f.name == "result.json"]
    return res_files if res_files else sub_all


def _unit_aliases(
    units: list[AllocUnit],
    *,
    head_unit: AllocUnit | None = None,
    st=None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Build sensitivity-table alias maps: ``(direct_aliases, group_aliases)``."""
    direct: dict[str, str] = {}
    groups: dict[str, list[str]] = {}

    def _add_grp(alias: str, uid: str) -> None:
        lst = groups.setdefault(alias, [])
        if uid not in lst:
            lst.append(uid)

    def _group_of_loc(loc: str) -> str:
        b = st.budget
        if loc in b["groups"]:
            return b["groups"][loc]
        for p in b["group_patterns"]:
            m = re.match(p["match"], loc)
            if m:
                return re.sub(r"\{(\d+)\}", lambda g: m.group(int(g.group(1))), p["group"])
        raise KeyError(loc)

    _MIXER_TAGS = (
        ("attn_hyper_connection", "mix_attn"),
        ("mlp_hyper_connection", "mix_mlp"),
        ("input_mix_weight_down", "mix_down"),
        ("input_mix_weight_up", "mix_up"),
    )

    for u in list(units) + ([head_unit] if head_unit is not None else []):
        direct[u.uid] = u.uid
        resolved_from_st = False
        for k in u.keys:
            direct[k] = direct[f"{k}.weight"] = u.uid
            if st is not None and u.layer >= 0 and u.role != "experts":
                lpfx = st.layer_prefix(u.layer)
                try:
                    _add_grp(f"L{u.layer}.{_group_of_loc(k[len(lpfx):] if k.startswith(lpfx) else k)}", u.uid)
                    resolved_from_st = True
                except Exception:
                    pass
        if u.role == "lm_head":
            direct["head"] = direct["lm_head"] = direct["lm_head.weight"] = u.uid
        elif u.role == "attn":
            is_o = any("o_proj" in k or "wo_ud" in k or k.endswith(".wo") or ".wo." in k for k in u.keys)
            for suf in (("attn_out", "attn_o") if is_o else ("attn_in", "attn_qkv")):
                _add_grp(f"L{u.layer}.{suf}", u.uid)
        elif u.role == "linear_attn" and not resolved_from_st:
            _add_grp(f"L{u.layer}.{'la_out' if any('out_proj' in k or 'o_proj' in k for k in u.keys) else 'la_in'}", u.uid)
        elif u.role in ("mlp", "shared"):
            pfx = "mlp" if u.role == "mlp" else "sh"
            is_out = any("down_proj" in k or ".w2" in k or (u.role == "mlp" and "fc2" in k) for k in u.keys)
            _add_grp(f"L{u.layer}.{pfx}_{'out' if is_out else 'in'}", u.uid)
        elif u.role == "mixer":
            for needle, suf in _MIXER_TAGS:
                if any(needle in k for k in u.keys):
                    _add_grp(f"L{u.layer}.{suf}", u.uid)
        elif u.role == "ple_proj":
            _add_grp(f"L{u.layer}.ple", u.uid)
        elif u.role == "indexer":
            _add_grp(f"L{u.layer}.idx", u.uid)
        elif u.role == "experts":
            ek = u.expert_kind if u.expert_kind in ("down", "gate_up") else ("down" if u.uid.endswith(".down") else "gate_up")
            _add_grp(f"L{u.layer}.{'ex_down' if ek == 'down' else 'ex_gate_up'}", u.uid)
    return direct, groups


def _extract_kl_val(val) -> float | None:
    """Extract numeric KL value from either a bare float or a ``measure.py`` ``{"kl": ...}`` dict."""
    if isinstance(val, dict):
        val = val.get("kl") if val.get("kl") is not None else val.get("kl_item_mean")
        if val is None:
            return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _iter_sens_docs(sensitivity_dir: Path | str | None, *, strict: bool = False) -> list[tuple[Path, dict]]:
    """Read valid JSON dict documents from ``sensitivity_dir`` (raising AutoMapError when ``strict=True``)."""
    if sensitivity_dir is None:
        return []
    docs: list[tuple[Path, dict]] = []
    for fp in _collect_sensitivity_files(Path(sensitivity_dir)):
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            if strict:
                raise AutoMapError(f"--sensitivity {fp}: invalid JSON ({e})") from None
            continue
        if isinstance(doc, dict):
            docs.append((fp, doc))
    return docs


def _accum_domain_layer_vecs(
    dst: dict[str, dict[int, list[float]]],
    src: dict,
    *,
    clamp_nonneg: bool = False,
) -> None:
    """Accumulate ``{domain: {layer_int: [float, ...]}}`` vectors from a sensitivity JSON section."""
    for dom, by_layer in src.items():
        if not isinstance(by_layer, dict):
            continue
        for lkey, vec in by_layer.items():
            if not isinstance(vec, list) or not vec:
                continue
            try:
                li = int(lkey)
                vals = [max(0.0, float(x)) if clamp_nonneg else float(x) for x in vec]
            except (TypeError, ValueError):
                continue
            if clamp_nonneg and not all(math.isfinite(x) for x in vals):
                continue
            cur = dst.setdefault(str(dom), {}).get(li)
            if cur is None:
                dst[str(dom)][li] = vals
            elif len(cur) == len(vals):
                dst[str(dom)][li] = [a + b for a, b in zip(cur, vals)]


def _load_sensitivity_costs(
    sensitivity_dir: Path,
    units: list[AllocUnit],
    *,
    head_unit: AllocUnit | None = None,
    st=None,
    fmt: str = "1.0",
    debias_dense: bool = False,
) -> dict[str, dict[str, float]]:
    """Load per-unit sensitivity KL damage curves from ``sensitivity_dir`` (JSON file or directory of JSON tables)."""
    p = Path(sensitivity_dir)
    if not p.exists():
        raise AutoMapError(f"--sensitivity {sensitivity_dir}: file or directory not found")
    files = _collect_sensitivity_files(p)
    if not files:
        raise AutoMapError(f"--sensitivity {sensitivity_dir}: no JSON sensitivity tables found")

    is_20 = fmt == "2.0-dev"
    sens_alias = _SENS_WIDTH_ALIAS_20 if is_20 else _SENS_WIDTH_ALIAS
    w_order = WIDTH_ORDER_20 if is_20 else WIDTH_ORDER
    w_bits = WIDTH_BITS_20 if is_20 else WIDTH_BITS
    w_mse = WIDTH_MSE_20 if is_20 else WIDTH_MSE

    direct_aliases, group_aliases = _unit_aliases(units, head_unit=head_unit, st=st)
    all_units = list(units) + ([head_unit] if head_unit is not None else [])
    numel_by_uid = {u.uid: max(1, int(u.numel)) for u in all_units}

    def _iter_valid_widths(fp: Path, raw_id: Any, wdict: dict):
        for wk, val in wdict.items():
            cw = sens_alias.get(str(wk).strip().lower())
            if cw is None:
                continue
            fv = _extract_kl_val(val)
            if fv is None:
                continue
            if not math.isfinite(fv) or fv < 0.0:
                raise AutoMapError(f"--sensitivity {fp}: non-finite or negative damage for {raw_id}[{wk}]={val!r}")
            yield cw, fv

    accum: dict[str, dict[str, list[float]]] = {}
    n_tables = 0
    from fitq.budget.global_alloc import build_unit_debias_meta, debias_sensitivity_doc

    unit_roles, tiny_uids = build_unit_debias_meta(
        units, direct_aliases, group_aliases, head_unit=head_unit, st=st,
    )
    for fp, doc in _iter_sens_docs(p, strict=True):
        raw_map = debias_sensitivity_doc(
            doc, unit_roles=unit_roles, tiny_uids=tiny_uids, debias_dense=debias_dense, fmt=fmt,
        )
        if not isinstance(raw_map, dict) or not raw_map:
            continue
        matched_here = 0
        direct_matched_uids: set[str] = set()
        for raw_id, wdict in raw_map.items():
            uid = direct_aliases.get(str(raw_id)) if isinstance(wdict, dict) else None
            if uid is None:
                continue
            for cw, fv in _iter_valid_widths(fp, raw_id, wdict):
                accum.setdefault(uid, {}).setdefault(cw, []).append(fv)
                direct_matched_uids.add(uid)
                matched_here += 1
        for raw_id, wdict in raw_map.items():
            targets = group_aliases.get(str(raw_id)) if isinstance(wdict, dict) else None
            if not targets:
                continue
            unmatched_targets = [uid for uid in targets if uid not in direct_matched_uids]
            if not unmatched_targets:
                continue
            tot_numel = float(sum(numel_by_uid.get(uid, 1) for uid in targets))
            for cw, fv in _iter_valid_widths(fp, raw_id, wdict):
                for uid in unmatched_targets:
                    share = float(numel_by_uid.get(uid, 1)) / tot_numel if len(targets) > 1 else 1.0
                    accum.setdefault(uid, {}).setdefault(cw, []).append(fv * share)
                    matched_here += 1
        if matched_here > 0:
            n_tables += 1

    if n_tables == 0 or not accum:
        raise AutoMapError(f"--sensitivity {sensitivity_dir}: no matching unit sensitivity rows found for this model")

    out: dict[str, dict[str, float]] = {}
    for u in all_units:
        meas = accum.get(u.uid)
        if not meas:
            continue
        avg_m = {w: sum(vs) / float(len(vs)) for w, vs in meas.items()}
        curve: dict[str, float] = {}
        for w in w_order:
            if w in avg_m:
                curve[w] = avg_m[w]
            else:
                nearest_w = min(avg_m, key=lambda mw: abs(w_bits[mw] - w_bits[w]))
                curve[w] = avg_m[nearest_w] * (w_mse[w] / max(w_mse[nearest_w], 1e-12))
        run = None
        for w in w_order:
            run = curve[w] if run is None else min(run, curve[w])
            curve[w] = run
        out[u.uid] = curve
    return out


DENSE_DIP_SHRINK_RATIO: float = 0.25
DENSE_DIP_SHRINK_BLEND: float = 0.20
DENSE_DIP_NEIGHBOR_RADIUS: int = 2
_DENSE_EVERY_TOKEN_ROLES: frozenset[str] = frozenset({"mlp", "attn", "linear_attn", "shared"})


def apply_dense_dip_shrinkage(
    sens_curves: dict[str, dict[str, float]],
    units: list[AllocUnit],
    *,
    fmt: str = "1.0",
    dip_ratio: float = DENSE_DIP_SHRINK_RATIO,
    blend_weight: float = DENSE_DIP_SHRINK_BLEND,
    neighbor_radius: int = DENSE_DIP_NEIGHBOR_RADIUS,
) -> dict[str, dict[str, float]]:
    """Mild neighbor/role empirical-Bayes shrinkage for extreme downward dips on every-token dense units.

    If a dense every-token unit measures ``< dip_ratio * neighbor_median`` (default ``< 0.25x``) relative
    to same-subrole neighboring layers (requiring ``>= 2`` neighbors), blend
    ``(1 - blend_weight) * measured + blend_weight * neighbor_median`` (default ``0.80/0.20``) so noisy
    single-layer probe dips cannot attract catastrophic low-bit cuts. Never lowers any sensitivity value.
    """
    if not sens_curves or dip_ratio <= 0.0 or blend_weight <= 0.0:
        return {}
    is_20 = fmt == "2.0-dev"
    w_order = WIDTH_ORDER_20 if is_20 else WIDTH_ORDER
    ref_w = "fq3" if is_20 else "3"

    by_subrole: dict[tuple[str, str], list[AllocUnit]] = {}
    for u in units:
        if u.is_expert or u.role not in _DENSE_EVERY_TOKEN_ROLES or u.uid not in sens_curves:
            continue
        sub = re.sub(r"^L\d+\.", "", u.uid)
        by_subrole.setdefault((u.role, sub), []).append(u)

    orig_curves = {uid: dict(c) for uid, c in sens_curves.items()}
    shrunk: dict[str, dict[str, float]] = {}

    for _key, grp in sorted(by_subrole.items()):
        grp_sorted = sorted(grp, key=lambda x: (int(x.layer), x.uid))
        n = len(grp_sorted)
        if n < 3:
            continue
        refs = [float(orig_curves[u.uid].get(ref_w, 0.0)) for u in grp_sorted]
        for i, u in enumerate(grp_sorted):
            lo = max(0, i - int(neighbor_radius))
            hi = min(n, i + int(neighbor_radius) + 1)
            nbr_idxs = [j for j in range(lo, hi) if j != i]
            if len(nbr_idxs) < 2:
                continue
            nbr_ref_med = _median([refs[j] for j in nbr_idxs])
            u_ref = refs[i]
            if nbr_ref_med <= 1e-18 or u_ref >= float(dip_ratio) * nbr_ref_med:
                continue
            u_orig = orig_curves[u.uid]
            new_c: dict[str, float] = {}
            for w in w_order:
                u_val = float(u_orig.get(w, 0.0))
                nbr_vals = [float(orig_curves[grp_sorted[j].uid][w]) for j in nbr_idxs if w in orig_curves[grp_sorted[j].uid]]
                if nbr_vals:
                    nbr_med_w = _median(nbr_vals)
                    blended = (1.0 - float(blend_weight)) * u_val + float(blend_weight) * nbr_med_w
                    new_c[w] = round(max(u_val, blended), 10)
                else:
                    new_c[w] = u_val
            run = None
            for w in w_order:
                run = new_c[w] if run is None else min(run, new_c[w])
                new_c[w] = run
            sens_curves[u.uid] = new_c
            shrunk[u.uid] = {
                "ratio_before": round(u_ref / nbr_ref_med, 6),
                "ratio_after": round(float(new_c.get(ref_w, u_ref)) / nbr_ref_med, 6),
                "neighbor_count": len(nbr_idxs),
            }
    return shrunk


def find_dense_units_below_probe(
    width_map: dict,
    units: list[AllocUnit],
    sensitivity_dir: Path | str | None,
    *,
    fmt: str = "1.0",
) -> list[dict[str, float | int | str]]:
    """Return every-token dense units assigned a width strictly below their lowest probed width."""
    from fitq.budget.probe_math import low_probe_width_for_unit

    docs = _iter_sens_docs(sensitivity_dir)
    if not docs:
        return []
    groups = width_map.get("groups") if isinstance(width_map, dict) else None
    if not isinstance(groups, dict) or not groups:
        return []

    probe_points: dict[str, str] | None = None
    probe_pair: str | None = None
    verified_map: dict[str, dict] = {}
    for _fp, doc in docs:
        if probe_points is None and isinstance(doc.get("probe_points"), dict):
            probe_points = doc["probe_points"]
        if probe_pair is None and isinstance(doc.get("probe_pair"), str):
            probe_pair = doc["probe_pair"]
        lv = doc.get("lowbit_verified_units")
        if isinstance(lv, dict):
            for uid_k, w_rec in lv.items():
                if isinstance(w_rec, dict):
                    verified_map.setdefault(str(uid_k), {}).update(w_rec)

    if probe_points is None and probe_pair is None:
        return []
    w_bits = WIDTH_BITS_20 if fmt == "2.0-dev" else WIDTH_BITS
    flagged: list[dict[str, float | int | str]] = []
    for u in units:
        if u.is_expert or u.role not in _DENSE_EVERY_TOKEN_ROLES:
            continue
        w_assigned = None
        for k in u.keys:
            if k in groups:
                w_assigned = str(groups[k])
                break
        if w_assigned is None or w_assigned not in w_bits:
            continue
        lp_w, lp_bits = low_probe_width_for_unit(u.role, probe_points, probe_pair=probe_pair, fmt=fmt)
        if lp_bits is None or w_bits[w_assigned] >= lp_bits - 1e-9:
            continue
        if w_assigned in (verified_map.get(u.uid) or {}):
            continue
        flagged.append({
            "uid": u.uid,
            "layer": int(u.layer),
            "role": str(u.role),
            "width": w_assigned,
            "bits": float(w_bits[w_assigned]),
            "low_probe_width": str(lp_w),
            "low_probe_bits": float(lp_bits),
        })
    return flagged


def _load_route_counts(sensitivity_dir: Path | str | None) -> dict[str, dict[int, list[float]]] | None:
    """Load optional per-domain, per-layer MoE expert routing counts from ``sensitivity_dir``."""
    merged: dict[str, dict[int, list[float]]] = {}
    for _fp, doc in _iter_sens_docs(sensitivity_dir):
        rc = doc.get("route_counts")
        if isinstance(rc, dict) and rc:
            _accum_domain_layer_vecs(merged, rc, clamp_nonneg=False)
    return merged if merged else None


def _load_expert_errors(sensitivity_dir: Path | str | None, units: list[AllocUnit], st=None) -> dict[str, list[float]]:
    """Load optional per-expert normalized errors ``expert_errors[uid] = [err_0, ..., err_{E-1}]`` from ``sensitivity_dir``."""
    docs = _iter_sens_docs(sensitivity_dir)
    if not docs:
        return {}
    direct_aliases, group_aliases = _unit_aliases(units, head_unit=None, st=st)
    out: dict[str, list[float]] = {}
    for _fp, doc in docs:
        ee = doc.get("expert_errors")
        if not isinstance(ee, dict):
            continue
        for raw_id, vec in ee.items():
            if not isinstance(vec, list) or not vec:
                continue
            try:
                vals = [max(0.0, float(x)) for x in vec]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(x) for x in vals):
                continue
            d_uid = direct_aliases.get(str(raw_id))
            if d_uid is not None:
                out[d_uid] = vals
            else:
                for g_uid in group_aliases.get(str(raw_id), ()):
                    out.setdefault(g_uid, vals)
    return out


_PEREXPERT_CAND_WIDTHS: tuple[str, ...] = ("2", "2.5", "3", "3.5", "4", "t5", "t6")
_BITS_TO_WIDTH_STR: dict[float, str] = {
    2.0: "2", 2.5: "2.5", 3.0: "3", 3.5: "3.5", 4.0: "4", 5.0: "t5", 6.0: "t6",
}

# FITQ 2.0-dev width ladder (fq0p5..fq6 + plain8) loaded from presets/codes_fitq20.json (used strictly when fmt == "2.0-dev").
def _load_codes_fitq20() -> dict:
    codes_path = Path(__file__).resolve().parent / "presets" / "codes_fitq20.json"
    return json.loads(codes_path.read_text(encoding="utf-8"))


def _build_fitq20_ladder() -> tuple[tuple[str, float, str, float], ...]:
    doc = _load_codes_fitq20()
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


FITQ20_LADDER: tuple[tuple[str, float, str, float], ...] = _build_fitq20_ladder()
WIDTH_BITS_20: dict[str, float] = {w: b for w, b, _, _ in FITQ20_LADDER}
WIDTH_CODE_20: dict[str, str] = {w: c for w, _, c, _ in FITQ20_LADDER}
WIDTH_MSE_20: dict[str, float] = {w: m for w, _, _, m in FITQ20_LADDER}
WIDTH_ORDER_20: tuple[str, ...] = tuple(w for w, _, _, _ in FITQ20_LADDER)
_BITS_TO_WIDTH_STR_20: dict[float, str] = {b: w for w, b, _, _ in FITQ20_LADDER if w != "8"}
_PEREXPERT_CAND_WIDTHS_20: tuple[str, ...] = tuple(w for w, _, _, _ in FITQ20_LADDER)
# Slowest FITQ 2.0-dev trellis codes excluded under legacy --quality fast unless overridden.
FAST_PRESET_EXCLUDED_EXPERT_CODES_20: frozenset[str] = frozenset({"fq1p5", "fq2p5", "fq4p5"})
FAST_PRESET_EXCLUDED_DENSE_CODES_20: frozenset[str] = frozenset({"fq4p5"})
_PEREXPERT_CAND_WIDTHS_20_FAST: tuple[str, ...] = tuple(
    w for w in _PEREXPERT_CAND_WIDTHS_20 if w not in FAST_PRESET_EXCLUDED_EXPERT_CODES_20
)
_SENS_WIDTH_ALIAS_20: dict[str, str] = {
    "0.5": "fq0p5", "fq0p5": "fq0p5", "0.75": "fq0p75", "fq0p75": "fq0p75",
    "1": "fq1", "1.0": "fq1", "fq1": "fq1", "1.25": "fq1p25", "fq1p25": "fq1p25",
    "1.5": "fq1p5", "fq1p5": "fq1p5", "1.75": "fq1p75", "fq1p75": "fq1p75",
    "2": "fq2", "2.0": "fq2", "t2": "fq2", "fq2": "fq2", "2.5": "fq2p5", "t2p5": "fq2p5", "fq2p5": "fq2p5",
    "3": "fq3", "3.0": "fq3", "t3": "fq3", "fq3": "fq3", "3.5": "fq3p5", "t3p5": "fq3p5", "fq3p5": "fq3p5",
    "4": "fq4", "4.0": "fq4", "t4": "fq4", "fq4": "fq4", "4.5": "fq4p5", "fq4p5": "fq4p5",
    "5": "fq5", "5.0": "fq5", "t5": "fq5", "fq5": "fq5", "5.5": "fq5p5", "fq5p5": "fq5p5",
    "6": "fq6", "6.0": "fq6", "6p": "fq6", "t6": "fq6", "pdf6": "fq6", "fq6": "fq6",
    "8": "8", "8.0": "8", "plain8": "8",
}
_DENSE_ATTN_FLOOR_LADDER_20: tuple[str, ...] = ("fq3p5", "fq3", "fq2p5", "fq2", "fq1p5", "fq1", "fq0p5")
_MOE_ATTN_SHARED_FLOOR_LADDER_20: tuple[str, ...] = ("fq4", "fq3p5", "fq3", "fq2p5", "fq2", "fq1p5", "fq1", "fq0p5")
_END_LAYER_SOFT_FLOOR_LADDER_20: tuple[str, ...] = ("fq3p5", "fq3", "fq2p5", "fq2", "fq1p5", "fq1", "fq0p5")
_HEAD_SENSITIVITY_ALLOWED_20: tuple[str, ...] = ("fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8")


def _parse_role_widths_20(
    specs: list[str] | tuple[str, ...] | dict[str, tuple[str, ...] | list[str]] | None,
) -> dict[str, tuple[str, ...]]:
    """Parse per-role allowed-width constraints for FITQ 2.0-dev (``fq0p5..fq6``, ``0.5..6``, ``8``, ``core=``)."""
    if not specs:
        return {}
    from fitq.budget.preset_helpers import parse_role_widths_with_core

    return parse_role_widths_with_core(
        specs,
        width_alias=_SENS_WIDTH_ALIAS_20,
        width_order=WIDTH_ORDER_20,
        head_allowed=_HEAD_SENSITIVITY_ALLOWED_20,
        fmt_label="2.0-dev",
    )
# M3: Smooth Empirical-Bayes / Dirichlet pseudocount fraction (eliminates 0-vs-1 routing cliff!)
_DIRICHLET_PSEUDOCOUNT_FRAC: float = 0.15
# Empirical-Bayes pseudo-hits for per-hit routed output-perturbation energy shrinkage
_ROUTED_ENERGY_SHRINK_HITS: float = 16.0
_ROUTED_ENERGY_MAX_MEDIAN_MULT: float = 20.0
_EXPERT_ROLE_MSE_CACHE: dict[str, dict[str, float]] | None = None
_EXPERT_ROLE_MSE_CACHE_20: dict[str, dict[str, float]] | None = None


def _load_expert_role_mses(fmt: str = "1.0") -> dict[str, dict[str, float]]:
    """Load role-specific FITQ MSE curves from ``codes_fitq10.json`` (or ``codes_fitq20.json`` for ``2.0-dev``)
    for ``gate_up`` and ``down`` experts.

    Normalized so ``t3`` (1.0) or ``fq3`` (2.0-dev) equals its ladder Gaussian MSE, preserving sensitivity curve scale.
    """
    global _EXPERT_ROLE_MSE_CACHE, _EXPERT_ROLE_MSE_CACHE_20
    if fmt == "2.0-dev":
        if _EXPERT_ROLE_MSE_CACHE_20 is not None:
            return _EXPERT_ROLE_MSE_CACHE_20
        out20: dict[str, dict[str, float]] = {}
        try:
            codes20 = _load_codes_fitq20().get("codes") or {}
            for kind, rkey in (("gate_up", "experts_gate_up"), ("down", "experts_down")):
                raw20: dict[str, float] = {}
                for _rk, entry in sorted(codes20.items(), key=lambda kv: float(kv[0])):
                    cname = str(entry["code"])
                    if cname == "plain8":
                        continue
                    raw20[cname] = float(entry["vs_plain6_role"][rkey])
                scale20 = WIDTH_MSE_20["fq3"] / raw20["fq3"]
                scaled20 = {w: v * scale20 for w, v in raw20.items()}
                # Price plain8 ("8") continuously from fq6's role multiplier (same role/gauss ratio as fq6).
                scaled20["8"] = scaled20["fq6"] * (float(WIDTH_MSE_20["8"]) / max(float(WIDTH_MSE_20["fq6"]), 1e-12))
                out20[kind] = scaled20
        except Exception:
            out20 = {
                "gate_up": {w: float(WIDTH_MSE_20[w]) for w in _PEREXPERT_CAND_WIDTHS_20},
                "down": {w: float(WIDTH_MSE_20[w]) for w in _PEREXPERT_CAND_WIDTHS_20},
            }
        _EXPERT_ROLE_MSE_CACHE_20 = out20
        return out20

    if _EXPERT_ROLE_MSE_CACHE is not None:
        return _EXPERT_ROLE_MSE_CACHE
    codes_path = Path(__file__).resolve().parent / "presets" / "codes_fitq10.json"
    out: dict[str, dict[str, float]] = {}
    try:
        codes = json.loads(codes_path.read_text(encoding="utf-8")).get("codes") or {}
        for kind, rkey in (("gate_up", "experts_gate_up"), ("down", "experts_down")):
            r25 = float(codes["2.5"]["vs_plain6_role"][rkey])
            r2 = r25 * (WIDTH_MSE["2"] / WIDTH_MSE["2.5"])
            raw = {
                "2": r2, "2.5": r25, "3": float(codes["3"]["vs_plain6_role"][rkey]),
                "3.5": float(codes["3.5"]["vs_plain6_role"][rkey]), "4": float(codes["4"]["vs_plain6_role"][rkey]),
                "t5": float(codes["5"]["vs_plain6_role"][rkey]), "t6": float(codes["6"]["vs_plain6_role"][rkey]),
            }
            scale = WIDTH_MSE["3"] / raw["3"]
            out[kind] = {w: v * scale for w, v in raw.items()}
    except Exception:
        out = {
            "gate_up": {w: float(WIDTH_MSE[w]) for w in _PEREXPERT_CAND_WIDTHS},
            "down": {w: float(WIDTH_MSE[w]) for w in _PEREXPERT_CAND_WIDTHS},
        }
    _EXPERT_ROLE_MSE_CACHE = out
    return out


from fitq.budget.modes import _combine_domain_vectors, _load_routed_energy


def _compute_per_expert_usage_and_shares(
    layer: int,
    n_experts: int,
    route_counts: dict[str, dict[int, list[float]]],
    *,
    combine: str = "max",
    max_weight: float = 0.7,
) -> tuple[list[float], list[float]] | None:
    """Compute smooth monotone per-expert importance ``u_norm`` (M3 Dirichlet pseudocount + L2 domain voting) and true routing share ``p_true``.

    For each domain ``d`` with routing counts ``c_e``:
      - ``c_smooth_e = c_e + 0.15 * mean(c)`` (strictly monotone in ``c_e``, zero cliff between 0 and 1 token)
      - ``u_d = c_smooth / ||c_smooth||_2`` (equal L2 voting energy across concentrated and spread-out domains)
      - Combine across domains (default ``combine='max'``) and rescale the combined vector to mean 1.
      - True serving share ``p_true_e = mean_d(c_d / sum(c_d))`` for exact routing-weighted read calculation.
    """
    import numpy as np

    dom_u: list[np.ndarray] = []
    dom_p: list[np.ndarray] = []
    for dom in sorted(route_counts.keys()):
        cnts = route_counts[dom].get(layer)
        if cnts is None or len(cnts) != n_experts:
            continue
        arr = np.asarray(cnts, dtype=float)
        tot = float(arr.sum())
        if tot <= 0.0:
            continue
        dom_p.append(arr / tot)
        mean_c = tot / float(n_experts)
        arr_smooth = np.maximum(arr, 0.0) + _DIRICHLET_PSEUDOCOUNT_FRAC * mean_c
        l2_s = float(np.linalg.norm(arr_smooth))
        if l2_s <= 1e-12:
            continue
        dom_u.append(arr_smooth / l2_s)
    if not dom_u:
        return None

    u_norm = _combine_domain_vectors(dom_u, combine=combine, max_weight=max_weight)
    p_true = np.mean(dom_p, axis=0)
    p_true = p_true / max(1e-12, float(p_true.sum()))
    return u_norm.tolist(), p_true.tolist()


def _compute_per_expert_joint_usage_energy(
    layer: int,
    kind: str,
    n_experts: int,
    route_counts: dict[str, dict[int, list[float]]],
    routed_energy: dict[str, dict[str, dict[int, list[float]]]] | None,
    *,
    combine: str = "max",
    max_weight: float = 0.7,
    beta: float = 0.5,
) -> list[float] | None:
    """Compute per-expert importance by multiplying usage and per-hit routed energy *within each domain first*.

    Combining ``(u_d * e_hit_d) ** beta`` per domain before L2-normalized cross-domain aggregation
    prevents fictitious cross-domain worst cases (e.g., max usage from domain A paired with max
    per-hit energy from domain B).
    """
    if not routed_energy:
        return None
    re_kind = routed_energy.get(kind)
    if not isinstance(re_kind, dict) or not re_kind:
        return None
    re_counts = routed_energy.get("counts") if isinstance(routed_energy.get("counts"), dict) else None

    import numpy as np

    dom_joint: list[np.ndarray] = []
    for dom in sorted(re_kind.keys()):
        ene = re_kind[dom].get(layer)
        if ene is None or len(ene) != n_experts:
            continue
        cnt = re_counts.get(dom, {}).get(layer) if (re_counts and dom in re_counts) else None
        rc = route_counts.get(dom, {}).get(layer)
        if cnt is None or len(cnt) != n_experts:
            cnt = rc
        if rc is None or len(rc) != n_experts:
            rc = cnt
        if cnt is None or rc is None or len(cnt) != n_experts or len(rc) != n_experts:
            continue
        cnt_arr = np.maximum(np.asarray(cnt, dtype=float), 0.0)
        ene_arr = np.maximum(np.asarray(ene, dtype=float), 0.0)
        rc_arr = np.maximum(np.asarray(rc, dtype=float), 0.0)
        tot_rc = float(rc_arr.sum())
        pos = cnt_arr > 0.0
        if tot_rc <= 0.0 or not pos.any():
            continue
        mean_c = tot_rc / float(n_experts)
        u_d = rc_arr + _DIRICHLET_PSEUDOCOUNT_FRAC * mean_c
        u_d = u_d / max(1e-12, float(u_d.mean()))

        raw_hit = ene_arr[pos] / cnt_arr[pos]
        med_hit = float(np.median(raw_hit))
        if med_hit <= 0.0 and float(ene_arr.sum()) <= 0.0:
            continue
        nz_hit = raw_hit[raw_hit > 0.0]
        cap_med = float(np.median(nz_hit)) if nz_hit.size > 0 else 0.0
        if cap_med > 0.0:
            ene_eff = np.minimum(ene_arr, (_ROUTED_ENERGY_MAX_MEDIAN_MULT * cap_med) * cnt_arr)
        else:
            ene_eff = ene_arr
        hit_sm = (ene_eff + _ROUTED_ENERGY_SHRINK_HITS * med_hit) / (cnt_arr + _ROUTED_ENERGY_SHRINK_HITS)
        eh_d = hit_sm / max(1e-12, float(hit_sm.mean()))

        joint_d = (np.maximum(u_d, 1e-6) * np.maximum(eh_d, 1e-12)) ** float(beta)
        l2_j = float(np.linalg.norm(joint_d))
        if l2_j <= 1e-30:
            continue
        dom_joint.append(joint_d / l2_j)
    if not dom_joint:
        return None

    combined = _combine_domain_vectors(dom_joint, combine=combine, max_weight=max_weight)
    return combined.tolist()


def _compute_per_expert_weights(
    u: AllocUnit,
    n_experts: int,
    route_counts: dict[str, dict[int, list[float]]],
    *,
    expert_err_vec: list[float] | None = None,
    routed_energy: dict[str, dict[str, dict[int, list[float]]]] | None = None,
    combine: str = "max",
    max_weight: float = 0.7,
    beta: float = 0.5,
    usage_res: tuple[list[float], list[float]] | None = None,
) -> tuple[list[float], list[float]] | None:
    """Compute normalized per-expert importance weights ``(weights_e, p_true)`` for MoE unit ``u``."""
    import numpy as np

    if usage_res is None:
        usage_res = _compute_per_expert_usage_and_shares(
            u.layer, n_experts, route_counts, combine=combine, max_weight=max_weight,
        )
    if usage_res is None:
        return None
    u_norm_list, p_true_list = usage_res
    u_norm = np.asarray(u_norm_list, dtype=float)

    kind = u.expert_kind if u.expert_kind in ("down", "gate_up") else ("down" if u.uid.endswith(".down") else "gate_up")
    if routed_energy is not None:
        joint_list = _compute_per_expert_joint_usage_energy(
            u.layer,
            kind,
            n_experts,
            route_counts,
            routed_energy,
            combine=combine,
            max_weight=max_weight,
            beta=beta,
        )
        if joint_list is not None and len(joint_list) == n_experts:
            return joint_list, list(p_true_list)

    weights_e = np.maximum(u_norm, 1e-6) ** float(beta)
    if expert_err_vec is not None and len(expert_err_vec) == n_experts:
        ee = np.asarray(expert_err_vec, dtype=float)
        ee_mean = float(ee.mean())
        if ee_mean > 1e-12:
            weights_e = weights_e * ((np.maximum(ee, 1e-12) / ee_mean) ** float(beta))
            weights_e = weights_e / max(1e-12, float(weights_e.mean()))
    return weights_e.tolist(), list(p_true_list)


def _evaluate_per_expert_option(
    u: AllocUnit,
    layer_width: str,
    n_experts: int,
    topk: int,
    route_counts: dict[str, dict[int, list[float]]],
    *,
    expert_err_vec: list[float] | None = None,
    routed_energy: dict[str, dict[str, dict[int, list[float]]]] | None = None,
    unit_damage_curve: dict[str, float] | None = None,
    prefer_speed: bool = False,
    allow_lowbit: bool = True,
    combine: str = "max",
    max_weight: float = 0.7,
    beta: float = 0.5,
    usage_res: tuple[list[float], list[float]] | None = None,
    allowed_widths: tuple[str, ...] | None = None,
    fmt: str = "1.0",
    max_codes: int | None = None,
) -> dict | None:
    """Solve & price a per-expert MoE option at mean width ``layer_width``."""
    import numpy as np
    from fitq.budget.tools import perexpert as pe

    if n_experts <= 1 or layer_width == "8":
        return None
    target_mean = _width_bits(layer_width)

    w_res = _compute_per_expert_weights(
        u, n_experts, route_counts,
        expert_err_vec=expert_err_vec, routed_energy=routed_energy,
        combine=combine, max_weight=max_weight, beta=beta, usage_res=usage_res,
    )
    if w_res is None:
        return None
    weights_e = np.asarray(w_res[0], dtype=float)
    p_true = np.asarray(w_res[1], dtype=float)
    kind = u.expert_kind if u.expert_kind in ("down", "gate_up") else ("down" if u.uid.endswith(".down") else "gate_up")

    # Unclamped per-expert width window: Dirichlet smoothing + beta=0.5 protect cold experts.
    # FITQ 2.0-dev always unlocks the full fq0p5..plain8 ladder; FITQ 1.0 keeps max_bits=6.0 and allow_lowbit clamp.
    is_20 = fmt == "2.0-dev"
    w_bits = WIDTH_BITS_20 if is_20 else WIDTH_BITS
    w_mse = WIDTH_MSE_20 if is_20 else WIDTH_MSE
    pe_cands_all = _PEREXPERT_CAND_WIDTHS_20 if is_20 else _PEREXPERT_CAND_WIDTHS
    floor_bits = 0.5 if is_20 else (2.0 if allow_lowbit else 3.0)
    min_bits = floor_bits
    max_bits = 8.0 if is_20 else 6.0
    cands = [
        w for w in pe_cands_all
        if min_bits - 1e-9 <= w_bits[w] <= max_bits + 1e-9
    ]
    if allowed_widths:
        cands = [w for w in cands if w in allowed_widths]
    if (
        len(cands) <= 1
        or target_mean <= w_bits[cands[0]] + 1e-9
        or target_mean >= w_bits[cands[-1]] - 1e-9
    ):
        return None

    role_mse_map = _load_expert_role_mses(fmt=fmt).get(kind, w_mse)
    ws = np.array([w_bits[w] for w in cands], dtype=float)
    mses = np.array([role_mse_map.get(w, w_mse[w]) for w in cands], dtype=float)
    errs = weights_e[:, None] * mses[None, :]
    budget = target_mean * float(n_experts) + 1e-9
    eff_max_codes = int(max_codes) if max_codes is not None else (3 if prefer_speed else 4)
    idx = pe.solve_capped(errs, ws, budget, max_codes=eff_max_codes)
    pe_widths = [cands[int(i)] for i in idx]

    # Strict byte-budget conservation: mean width must match target_mean exactly (+0 B delta).
    actual_sum_bits = sum(w_bits[w_e] for w_e in pe_widths)
    if abs(actual_sum_bits - target_mean * float(n_experts)) > 1e-6:
        return None

    # Effective uniform-equivalent width w_equiv & per-expert damage via perexpert.py math
    rows_arr = np.arange(n_experts)
    Sx = float(errs[rows_arr, idx].sum())
    Su = errs.sum(axis=0)
    w_eq = pe.w_equiv(max(Sx, 1e-30), np.maximum(Su, 1e-30), ws) if Sx > 0 else target_mean
    w_eq = max(target_mean, float(w_eq))

    eff_damage: float | None = None
    if unit_damage_curve:
        if is_20:
            d_row = {str(WIDTH_BITS_20[wk]): float(val) for wk, val in unit_damage_curve.items() if wk in WIDTH_BITS_20 and val > 0.0}
        else:
            d_row = {_TO_SOLVE_W[wk]: float(val) for wk, val in unit_damage_curve.items() if wk in _TO_SOLVE_W and val > 0.0}
        if d_row:
            d_uni = float(unit_damage_curve.get(layer_width, 0.0))
            if d_uni <= 0.0:
                d_uni = pe.d_at(d_row, target_mean, above=True)
            d_pe = pe.d_at(d_row, w_eq, above=True)
            eff_damage = min(d_uni, d_pe) if d_uni > 0.0 else d_pe

    # True routing-weighted serving reads: sum_e (1 - (1 - f_e)^N) * b_e / N
    per_exp_numel = u.numel // n_experts
    per_exp_scale = float(u.overhead_bytes) / float(n_experts)
    r1 = 0.0
    r8 = 0.0
    eff_topk = float(max(1, topk)) if topk > 0 else 1.0
    for e_i, w_e in enumerate(pe_widths):
        f_e = min(1.0, eff_topk * float(p_true[e_i]))
        b_e = (per_exp_numel * (w_bits[w_e] / 8.0) + per_exp_scale) * float(u.passes)
        r1 += (1.0 - (1.0 - f_e) ** 1) * b_e
        r8 += (1.0 - (1.0 - f_e) ** 8) * b_e / 8.0

    return {
        "widths": pe_widths,
        "w_equiv": w_eq,
        "damage": eff_damage,
        "read_1u": r1,
        "read_8u": r8,
    }


def _active_read_bytes(
    u: AllocUnit,
    width: str,
    users: int,
    topk: int,
    n_experts: int,
    p_true: list[float] | None = None,
) -> float:
    """Hardware-neutral active bytes read per generated token at ``users`` concurrent users."""
    if u.is_expert and n_experts > 0 and topk > 0:
        if p_true is not None and len(p_true) == n_experts:
            eff_topk = float(max(1, topk))
            b_e = (u.storage_bytes(width) / float(n_experts)) * float(u.passes)
            return sum(
                (1.0 - (1.0 - min(1.0, eff_topk * float(p_e))) ** users) * b_e / float(users)
                for p_e in p_true
            )
        b = u.storage_bytes(width) * float(u.passes)
        p = 1.0 - (1.0 - min(1.0, topk / float(n_experts))) ** users
        return p * b / float(users)
    b = u.storage_bytes(width) * float(u.passes)
    return b / float(users)


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _allowed_for_unit(
    u: AllocUnit,
    is_moe: bool,
    prefer_speed: bool,
    cap_level: int,
    *,
    n_layers: int = 1,
    alloc: str = "fast",
    floor_relax: int = 0,
    end_floor_relax: int = 0,
    role_widths: dict[str, tuple[str, ...]] | None = None,
) -> tuple[str, ...]:
    """Delegate allowed Option-2 widths to canonical ``fitq.budget.rules.allowed_widths_for_unit``."""
    return rules.allowed_widths_for_unit(
        u.role,
        u.layer,
        n_layers,
        is_moe=is_moe,
        prefer_speed=prefer_speed,
        alloc=alloc,
        cap_level=cap_level,
        floor_relax=floor_relax,
        end_floor_relax=end_floor_relax,
        role_widths=role_widths,
    )


def _allowed_for_unit_20(
    u: AllocUnit,
    is_moe: bool,
    prefer_speed: bool,
    cap_level: int,
    *,
    n_layers: int = 1,
    alloc: str = "fast",
    floor_relax: int = 0,
    end_floor_relax: int = 0,
    role_widths: dict[str, tuple[str, ...]] | None = None,
) -> tuple[str, ...]:
    """Return allowed FITQ 2.0-dev widthmap spellings (``fq0p5..fq6``, ``8``) for one allocation unit."""
    if u.role in rules.PLAIN8_PINNED_ROLES:
        return ("8",)
    if role_widths and u.role in role_widths:
        return tuple(role_widths[u.role])
    if u.role == "lm_head":
        return _HEAD_SENSITIVITY_ALLOWED_20 if alloc == "sensitivity" else ("8",)
    max_w = "fq6" if (is_moe and prefer_speed and u.role in ("attn", "linear_attn", "shared") and cap_level == 0) else "8"
    hi_idx = WIDTH_ORDER_20.index(max_w)
    if alloc == "fast" and is_moe:
        if u.role in ("attn", "linear_attn", "shared"):
            role_floor = _MOE_ATTN_SHARED_FLOOR_LADDER_20[min(max(0, floor_relax), len(_MOE_ATTN_SHARED_FLOOR_LADDER_20) - 1)]
        else:
            role_floor = "fq0p5"
        if n_layers >= 2 and u.layer in (0, n_layers - 1):
            end_floor = _END_LAYER_SOFT_FLOOR_LADDER_20[min(max(0, end_floor_relax), len(_END_LAYER_SOFT_FLOOR_LADDER_20) - 1)]
        else:
            end_floor = "fq0p5"
    else:
        role_floor = "fq0p5"
        end_floor = "fq0p5"
    lo_idx = min(hi_idx, max(WIDTH_ORDER_20.index(role_floor), WIDTH_ORDER_20.index(end_floor)))
    return WIDTH_ORDER_20[lo_idx : hi_idx + 1]


def _resolve_targeting_budget_20(
    *, info: dict, solve_units: list[AllocUnit], bpw: float | None, target_gb: float | None,
    vram_gib: float | None, cards: int, context_tokens: int, users: int, kv_dtype: str,
    reserve_gib: float, drafter: str | float | None, include_vision_vram: bool,
    is_moe: bool, n_layers: int, prefer_speed: bool, alloc: str, allow_lowbit: bool,
    mapped_params: int, kept_total_params: int, trunk_scale_total: float,
    fixed_disk_bytes: float, fixed_text_bytes: float, replicated_text_bytes: float,
    vis_disk_bytes: float, vis_vram_bytes: float, min_solve_storage: float, max_solve_storage: float,
    lm_head_plain8_bytes: float, head_in_dp: bool, allowed_fn,
    vram_per_card: list[float] | None = None, parallel: str = "tp", embed_bytes: float = 0.0,
    fixed_target_bytes: float | None = None, host_table_bytes: float = 0.0, kept_gpu_params: int | None = None,
) -> dict:
    """Resolve FITQ 2.0-dev byte budget (0.5..8.0 bpw) and progressive floor relaxation."""
    vram_budget_info: dict | None = None
    target_gb_val: float | None = None
    head_nom = lm_head_plain8_bytes if head_in_dp else 0.0
    target_base = fixed_disk_bytes if fixed_target_bytes is None else float(fixed_target_bytes)
    gpu_params = kept_total_params if kept_gpu_params is None else int(kept_gpu_params)
    has_host_tables = float(host_table_bytes) > 0.0

    def _bpw_from_bytes(sb: float) -> float:
        return round(max(0.5, min(8.0, (sb - head_nom - trunk_scale_total) * 8.0 / float(mapped_params))), 4)

    if bpw is not None:
        target_bpw = float(bpw)
        target_solve_bytes = mapped_params * (target_bpw / 8.0) + trunk_scale_total
        strict_cap = False
    elif target_gb is not None:
        target_gb_val = float(target_gb)
        target_total_bytes = target_gb_val * float(mem.GB)
        min_total_storage, max_total_storage = target_base + min_solve_storage, target_base + max_solve_storage
        if target_total_bytes < min_total_storage - 1e-6:
            if has_host_tables:
                raise AutoMapError(
                    f"--target-gb {target_gb_val:g} is below the 0.5-bit floor for {gpu_params / 1e9:.2f}B kept GPU params "
                    f"(need >= {min_total_storage / float(mem.GB):.2f} GB GPU weights; host tables +{host_table_bytes / float(mem.GB):.2f} GB)"
                )
            raise AutoMapError(
                f"--target-gb {target_gb_val:g} is below the 0.5-bit floor for {kept_total_params / 1e9:.2f}B kept params "
                f"(need >= {min_total_storage / float(mem.GB):.2f} GB)"
            )
        if target_total_bytes > max_total_storage + 1e-6:
            if has_host_tables:
                raise AutoMapError(
                    f"--target-gb {target_gb_val:g} exceeds the 8-bit ceiling for {gpu_params / 1e9:.2f}B kept GPU params "
                    f"(max <= {max_total_storage / float(mem.GB):.2f} GB GPU weights; host tables +{host_table_bytes / float(mem.GB):.2f} GB)"
                )
            raise AutoMapError(
                f"--target-gb {target_gb_val:g} exceeds the 8-bit ceiling for {kept_total_params / 1e9:.2f}B kept params "
                f"(max <= {max_total_storage / float(mem.GB):.2f} GB)"
            )
        target_solve_bytes = min(max_solve_storage, target_total_bytes - target_base)
        target_bpw, strict_cap = _bpw_from_bytes(target_solve_bytes), True
    else:
        eff_par = str(parallel or "tp").lower()
        if eff_par == "pp":
            pp_cards = list(vram_per_card) if vram_per_card is not None else [float(vram_gib)] * int(cards)
            head_b = 0.0 if info.get("tied_embeddings") else float(lm_head_plain8_bytes)
            vram_budget_info = mem.weight_budget_bytes_for_pp_vram(
                vram_per_card=pp_cards, n_layers=n_layers, kv_spec=info["kv_spec"],
                context_tokens=context_tokens, users=users, kv_dtype=kv_dtype, reserve_gib=reserve_gib,
                drafter=drafter, hidden_size=info["hidden_size"],
                embed_bytes=float(embed_bytes), lm_head_bytes=head_b,
                vision_bytes=vis_disk_bytes, vision_vram_bytes=vis_vram_bytes,
                include_vision_vram=include_vision_vram,
            )
            avail_text_bytes = vram_budget_info["text_weights_budget_bytes"]
            min_text_vram = fixed_text_bytes + min_solve_storage
            if avail_text_bytes < min_text_vram - 1e-6:
                v_spec = ",".join(f"{v:g}" for v in pp_cards)
                raise AutoMapError(
                    f"--vram {v_spec} GiB (PP) cannot fit {gpu_params / 1e9:.2f}B model + "
                    f"{context_tokens} ctx x {users} users ({kv_dtype} KV = {vram_budget_info['kv_gib_total']:.2f} GiB total); "
                    f"minimum 0.5-bit text weights need {min_text_vram / float(mem.GIB):.2f} GiB across stages "
                    f"(only {max(0.0, avail_text_bytes) / float(mem.GIB):.2f} GiB available after per-stage overhead)"
                )
            target_solve_bytes = min(max_solve_storage, avail_text_bytes - fixed_text_bytes)
            target_bpw, strict_cap = _bpw_from_bytes(target_solve_bytes), True
        else:
            assert vram_gib is not None
            vram_budget_info = mem.weight_budget_bytes_for_vram(
                vram_per_card_gib=float(vram_gib), cards=cards, kv_spec=info["kv_spec"],
                context_tokens=context_tokens, users=users, kv_dtype=kv_dtype, reserve_gib=reserve_gib,
                drafter=drafter, hidden_size=info["hidden_size"],
                replicated_text_weights_bytes=replicated_text_bytes, vision_bytes=vis_disk_bytes,
                vision_vram_bytes=vis_vram_bytes, include_vision_vram=include_vision_vram,
            )
            avail_text_bytes = vram_budget_info["text_weights_budget_bytes"]
            min_text_vram = fixed_text_bytes + min_solve_storage
            if avail_text_bytes < min_text_vram - 1e-6:
                sharded_min = max(0.0, min_text_vram - replicated_text_bytes)
                need_gib = (
                    (sharded_min / float(mem.GIB)) / cards + (replicated_text_bytes / float(mem.GIB))
                    + (vis_vram_bytes / float(mem.GIB) if include_vision_vram else 0.0)
                    + vram_budget_info["kv_gib_per_card"] + vram_budget_info["state_gib_per_card"]
                    + vram_budget_info["drafter_gib_per_card"] + vram_budget_info["overhead_per_card_gib"]
                )
                raise AutoMapError(
                    f"--vram {vram_gib:g} GiB x {cards} cannot fit {gpu_params / 1e9:.2f}B model + "
                    f"{context_tokens} ctx x {users} users ({kv_dtype} KV = {vram_budget_info['kv_gib_per_card']:.2f} GiB/card); "
                    f"even 0.5-bit needs >= {need_gib:.2f} GiB/card"
                )
            target_solve_bytes = min(max_solve_storage, avail_text_bytes - fixed_text_bytes)
            target_bpw, strict_cap = _bpw_from_bytes(target_solve_bytes), True

    def _allowed_map(cap: int, fr: int, efr: int) -> dict[str, tuple[str, ...]]:
        return {
            u.uid: allowed_fn(u, is_moe, prefer_speed, cap, n_layers=n_layers, alloc=alloc, floor_relax=fr, end_floor_relax=efr)
            for u in solve_units
        }

    floor_relax = end_floor_relax = cap_level = 0
    max_mid_before_end = 2 if is_moe else 1
    max_mid_total = (len(_MOE_ATTN_SHARED_FLOOR_LADDER_20) if is_moe else len(_DENSE_ATTN_FLOOR_LADDER_20)) - 1
    while sum(u.storage_bytes(_allowed_map(cap_level, floor_relax, end_floor_relax)[u.uid][0]) for u in solve_units) > target_solve_bytes + 1e-6:
        if floor_relax < max_mid_before_end:
            floor_relax += 1
        elif end_floor_relax < len(_END_LAYER_SOFT_FLOOR_LADDER_20) - 1:
            end_floor_relax += 1
        elif floor_relax < max_mid_total:
            floor_relax += 1
        else:
            break
    while cap_level < 1 and sum(u.storage_bytes(_allowed_map(cap_level, floor_relax, end_floor_relax)[u.uid][-1]) for u in solve_units) < target_solve_bytes - 1e-6:
        cap_level += 1
    # FITQ 2.0-dev always unlocks the full fq0p5..plain8 ladder (allow_lowbit clamp is frozen FITQ 1.0 only).
    _ = allow_lowbit
    allowed = _allowed_map(cap_level, floor_relax, end_floor_relax)

    return {
        "target_bpw": target_bpw, "target_solve_bytes": target_solve_bytes, "strict_cap": strict_cap,
        "target_gb_val": target_gb_val, "vram_budget_info": vram_budget_info, "allowed": allowed,
        "cap_level": cap_level, "floor_relax": floor_relax, "end_floor_relax": end_floor_relax,
    }


def generate(
    model_dir: Path, *, bpw: float | None = None, target_gb: float | None = None,
    vram_gib: float | None = None, uniform_bits: int | float | None = None, cards: int = 1,
    context_tokens: int = 4096, users: int = 1, kv_dtype: str = "bf16", reserve_gib: float = 2.0,
    drafter: str | float | None = "none", include_vision_vram: bool = False, vision: str = "int8",
    mtp: str = "keep", embedding: str = rules.EMBEDDING_DEFAULT, table: str = rules.TABLE_DEFAULT,
    prefer_speed: bool = False,
    tp_safe: int | None = None, alloc: str = "fast", sensitivity_dir: Path | str | None = None,
    model_settings: str | None = None, quality: str = "max", per_expert: bool | None = None,
    per_expert_global: bool = True,
    per_expert_beta: float = 0.5, per_expert_max_weight: float = 0.7,
    per_expert_combine: str = "max", allow_lowbit: bool = True,
    debias_dense: bool = False,
    depth_rebalance_beta: float | None = None,
    within_layer_mode: str | None = None,
    role_widths: dict[str, tuple[str, ...]] | list[str] | None = None,
    vram_per_card: list[float] | tuple[float, ...] | None = None, parallel: str = "tp",
    rot_in_sharded_max: int | None = DEFAULT_SHARDED_ROT_IN_MAX,
    fmt: str = "1.0",
    max_codes: int | None = None,
    max_expert_codes_per_layer: int | None = None,
    smart_moe: bool = False,
    personal_sensitivity_dir: Path | str | None = None,
    expert_safe_floor: bool | None = None,
    personal_layer_weight: float | None = None,
    personal_reserve_tol_pct: float | None = None,
    _floor_dense_widths: dict[str, str] | None = None,
    _floor_expert_widths: dict[str, list[str]] | None = None,
    _return_floor_widths: bool = False,
) -> dict:
    """Generate a deterministic FITQ 1.0 or 2.0-dev mixed-width (or uniform-bits) map + full memory/VRAM plan from headers only."""
    if (
        personal_reserve_tol_pct is not None and personal_sensitivity_dir is not None
        and sensitivity_dir is not None and (bpw is not None or target_gb is not None or vram_gib is not None)
        and alloc == "sensitivity" and uniform_bits is None
        and _floor_dense_widths is None and _floor_expert_widths is None
    ):
        from fitq.budget.modes import generate_with_reserve_floor
        _kw = {k: v for k, v in locals().items() if k not in (
            "model_dir", "bpw", "personal_sensitivity_dir", "personal_reserve_tol_pct",
            "personal_layer_weight", "_floor_dense_widths", "_floor_expert_widths",
            "_return_floor_widths", "generate_with_reserve_floor",
        )}
        return generate_with_reserve_floor(
            generate_fn=generate, model_dir=model_dir, bpw=(float(bpw) if bpw is not None else None),
            sensitivity_dir=sensitivity_dir, personal_sensitivity_dir=personal_sensitivity_dir,
            personal_reserve_tol_pct=float(personal_reserve_tol_pct),
            personal_layer_weight=personal_layer_weight, error_cls=AutoMapError, base_kw=_kw,
        )
    if fmt not in ("1.0", "2.0-dev"):
        raise AutoMapError(f"--format {fmt!r}: expected '1.0' or '2.0-dev'")
    if max_codes is not None and (isinstance(max_codes, bool) or int(max_codes) < 1):
        raise AutoMapError(f"--max-codes must be an integer >= 1, got {max_codes!r}")
    if max_expert_codes_per_layer is not None and (
        isinstance(max_expert_codes_per_layer, bool) or int(max_expert_codes_per_layer) not in (0, 1, 2, 3)
    ):
        raise AutoMapError(f"--max-expert-codes must be one of 0, 1, 2, 3, got {max_expert_codes_per_layer!r}")
    eff_max_codes = int(max_codes) if max_codes is not None else (3 if prefer_speed else 4)
    is_20 = fmt == "2.0-dev"
    w_bits = WIDTH_BITS_20 if is_20 else WIDTH_BITS
    w_code = WIDTH_CODE_20 if is_20 else WIDTH_CODE
    w_mse = WIDTH_MSE_20 if is_20 else WIDTH_MSE
    w_order = WIDTH_ORDER_20 if is_20 else WIDTH_ORDER
    try:
        eff_role_widths = _parse_role_widths_20(role_widths) if is_20 else rules.parse_role_widths(role_widths)
    except ValueError as e:
        raise AutoMapError(str(e)) from None
    n_target_specs = sum(x is not None for x in (bpw, target_gb, vram_gib, uniform_bits))
    if n_target_specs > 1 or (n_target_specs == 0 and not eff_role_widths):
        raise AutoMapError("give exactly one of bpw, target_gb, vram_gib, or uniform_bits")
    for flag, val, valid in (("--vision", vision, VALID_VISION), ("--mtp", mtp, VALID_MTP),
                             ("--embedding", embedding, valid_embedding_modes(fmt)),
                             ("--table", table, valid_table_modes(fmt)),
                             ("--alloc", alloc, VALID_ALLOC)):
        if val not in valid:
            raise AutoMapError(f"{flag} {val!r}: expected one of {valid}")
    if cards < 1:
        raise AutoMapError(f"--cards {cards}: must be >= 1")
    eff_parallel = str(parallel or "tp").lower()
    if eff_parallel not in ("tp", "pp"):
        raise AutoMapError(f"--parallel must be 'tp' or 'pp', got {parallel!r}")
    eff_vram_cards: list[float] | None = [float(v) for v in vram_per_card] if vram_per_card is not None else None
    if eff_vram_cards is not None:
        if len(eff_vram_cards) != cards:
            raise AutoMapError(f"--cards {cards} does not match {len(eff_vram_cards)} entries in --vram")
        if eff_parallel == "tp" and mem.is_asymmetric_vram(eff_vram_cards):
            raise AutoMapError("asymmetric --vram requires --parallel pp")
    elif eff_parallel == "pp" and vram_gib is not None:
        eff_vram_cards = [float(vram_gib)] * cards

    eff_tp_safe = validate_tp_safe(tp_safe if tp_safe is not None else (1 if eff_parallel == "pp" else cards))
    eff_rot_in_sharded_max = validate_rot_in_sharded_max(rot_in_sharded_max)
    norm_uniform_bits: int | float | None = (
        parse_bits(uniform_bits, snapshot=fmt) if uniform_bits is not None else None
    )
    min_bpw = 0.5 if is_20 else 2.0
    if bpw is not None and (isinstance(bpw, bool) or not math.isfinite(float(bpw)) or not (min_bpw <= float(bpw) <= 8.0)):
        raise AutoMapError(f"--bpw {bpw}: must be a finite number in [{min_bpw:.1f}, 8.0]")
    for flag, val in (("--target-gb", target_gb), ("--vram", vram_gib)):
        if val is not None and (isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0):
            raise AutoMapError(f"{flag} {val}: must be a finite positive number")

    info = (
        inspect_model(Path(model_dir), model_settings=model_settings)
        if not is_20
        else inspect_model(Path(model_dir), model_settings=model_settings, fmt=fmt)
    )
    if n_target_specs == 0:
        from fitq.budget.preset_helpers import implied_pinned_bpw, is_all_model_roles_pinned

        if not is_all_model_roles_pinned(info, eff_role_widths):
            raise AutoMapError("give exactly one of bpw, target_gb, vram_gib, or uniform_bits")
        bpw = implied_pinned_bpw(info, eff_role_widths, width_bits=w_bits)
    trunk_units, lm_head_unit = list(info["units"]), info["lm_head_unit"]
    is_moe, n_layers, topk, n_experts = info["is_moe"], info["n_layers"], info["topk"], info["n_experts"]
    from fitq.budget.modes import (
        DEFAULT_PERSONAL_EXPERT_BETA, apply_depth_multipliers, blend_personal_sens_curves,
        compute_convex_personal_expert_weights, effective_personal_gamma, resolve_automap_mode_state,
        validate_personal_layer_weight,
    )
    eff_pers_lw = validate_personal_layer_weight(personal_layer_weight, error_cls=AutoMapError)
    eff_max_expert_codes, eff_safe_floor, eff_scoring_mode = resolve_automap_mode_state(
        is_20=is_20, is_moe=is_moe, max_expert_codes_per_layer=max_expert_codes_per_layer,
        expert_safe_floor=expert_safe_floor, has_personal_data=(personal_sensitivity_dir is not None), error_cls=AutoMapError,
    )
    eff_solver_max_codes: int | None = (
        int(max_codes) if max_codes is not None else (None if eff_max_expert_codes is not None else eff_max_codes)
    )
    total_params, mapped_params, role_params = info["total_params"], info["mapped_params"], info.get("role_params") or {}

    enforce_prefer_speed_moe(prefer_speed, is_moe, error_cls=AutoMapError)

    from fitq.budget.fisher_stage import (
        detect_default_depth_beta, detect_sensitivity_method, load_expert_fisher_weights,
    )

    sens_method, sens_wlm = detect_sensitivity_method(sensitivity_dir)
    is_fisher_sens = sens_method in ("fisher_1bwd", "looped_qbg_fisher_hybrid")
    eff_depth_beta = (
        detect_default_depth_beta(sensitivity_dir, sens_method)
        if depth_rebalance_beta is None
        else float(depth_rebalance_beta)
    )
    eff_within_layer_mode = (
        str(within_layer_mode).strip().lower()
        if within_layer_mode is not None
        else (sens_wlm or "route_energy")
    )
    sens_curves: dict[str, dict[str, float]] | None = None
    gen_sens_curves: dict[str, dict[str, float]] | None = None
    pers_sens_curves: dict[str, dict[str, float]] | None = None
    alloc_source = "uniform_bits" if norm_uniform_bits is not None else ALLOCATION_SOURCE_FAST
    head_in_solver = False
    depth_rebal_mults: dict[int, float] = {}
    dense_dip_shrunk: dict[str, dict[str, float]] = {}
    warnings: list[str] = []
    if norm_uniform_bits is None and alloc == "sensitivity":
        if sensitivity_dir is None:
            raise AutoMapError("--alloc sensitivity requires --sensitivity DIR (path to measured KL damage tables)")
        sens_curves = _load_sensitivity_costs(
            Path(sensitivity_dir), trunk_units, head_unit=lm_head_unit, st=info.get("settings"),
            fmt=fmt, debias_dense=debias_dense,
        )
        dense_dip_shrunk = apply_dense_dip_shrinkage(sens_curves, trunk_units, fmt=fmt)
        if is_moe and abs(eff_depth_beta) > 1e-12:
            from fitq.budget.global_alloc import apply_depth_rebalance
            n_warn_before = len(warnings)
            depth_rebal_mults = apply_depth_rebalance(
                sens_curves, trunk_units, fmt=fmt, beta=eff_depth_beta, warnings_out=warnings,
            )
            for w_msg in warnings[n_warn_before:]:
                print(f"[fitq automap] WARNING: {w_msg}", file=sys.stderr)
        gen_sens_curves = sens_curves
        if personal_sensitivity_dir is not None and Path(personal_sensitivity_dir) != Path(sensitivity_dir) and eff_pers_lw > 0.0:
            eff_pers_lw, pers_rel_meta = effective_personal_gamma(eff_pers_lw, personal_sensitivity_dir)
            if pers_rel_meta["reliability"] < 1.0:
                msg = (f"personal small-sample shrinkage: rows={pers_rel_meta['rows']} toks={pers_rel_meta['scored_tokens']} "
                       f"-> gamma {pers_rel_meta['gamma_requested']:.3f} -> {eff_pers_lw:.3f}")
                warnings.append(msg); print(f"[fitq automap] WARNING: {msg}", file=sys.stderr)
            pers_raw = _load_sensitivity_costs(
                Path(personal_sensitivity_dir), trunk_units, head_unit=lm_head_unit, st=info.get("settings"),
                fmt=fmt, debias_dense=debias_dense,
            )
            apply_dense_dip_shrinkage(pers_raw, trunk_units, fmt=fmt)
            pers_sens_curves = apply_depth_multipliers(pers_raw, trunk_units, depth_rebal_mults)
            sens_curves = blend_personal_sens_curves(gen_sens_curves, pers_sens_curves, weight=eff_pers_lw)
        alloc_source = ALLOCATION_SOURCE_SENS
        head_in_solver = bool(
            lm_head_unit is not None and lm_head_unit.uid in sens_curves and (is_20 or bpw is None)
            and lm_head_unit.out_rows % 16 == 0 and lm_head_unit.in_dim % 16 == 0
        )
    has_pers = personal_sensitivity_dir is not None and eff_pers_lw > 0.0
    # Fix: keep general route_counts (never silently swap to 100% personal) and never fall back to 100% personal Fisher!
    route_counts = _load_route_counts(sensitivity_dir) if sensitivity_dir is not None else None
    if route_counts is None and has_pers and personal_sensitivity_dir is not None:
        route_counts = _load_route_counts(personal_sensitivity_dir)
    routed_energy = _load_routed_energy(sensitivity_dir) if sensitivity_dir is not None else None
    expert_errors = _load_expert_errors(sensitivity_dir, trunk_units, st=info.get("settings")) if sensitivity_dir is not None else {}
    expert_fisher_w: dict[str, dict[int, list[float]]] | None = None
    if is_moe and n_experts > 1 and eff_scoring_mode != "uniform":
        if has_pers and eff_scoring_mode == "convex" and personal_sensitivity_dir is not None:
            eff_pers_beta = DEFAULT_PERSONAL_EXPERT_BETA if abs(float(per_expert_beta) - 0.5) < 1e-12 else float(per_expert_beta)
            expert_fisher_w = compute_convex_personal_expert_weights(
                gen_sensitivity_dir=sensitivity_dir, pers_sensitivity_dir=personal_sensitivity_dir,
                gen_sens_curves=gen_sens_curves, pers_sens_curves=pers_sens_curves,
                units=trunk_units, n_experts=n_experts, gamma=eff_pers_lw, beta=eff_pers_beta, gen_beta=per_expert_beta,
            )
        if expert_fisher_w is None:
            use_ef_dir = (
                sensitivity_dir
                if (sensitivity_dir is not None and (is_fisher_sens and eff_within_layer_mode == "direct_fisher"))
                else None
            )
            if use_ef_dir is not None:
                fb_mode = "blended" if eff_scoring_mode == "convex" else eff_scoring_mode
                expert_fisher_w = load_expert_fisher_weights(
                    use_ef_dir, n_experts, beta=per_expert_beta, scoring_mode=fb_mode,
                )

    if per_expert is True and not is_moe:
        raise AutoMapError("--per-expert is only supported on MoE models")
    if per_expert is True and not route_counts and not expert_fisher_w:
        raise AutoMapError("--per-expert requires per-domain expert route_counts in --sensitivity DIR")
    is_smart_moe = bool(smart_moe and is_20 and is_moe and norm_uniform_bits is None and alloc != "sensitivity")
    if is_smart_moe:
        from fitq.budget.smart_moe import SMART_MOE_ALLOCATION_SOURCE
        alloc_source = SMART_MOE_ALLOCATION_SOURCE
    use_per_expert = bool(
        is_moe
        and norm_uniform_bits is None
        and (route_counts or expert_fisher_w)
        and (
            per_expert is True
            or (per_expert is None and (alloc == "sensitivity" or quality == "max" or is_smart_moe or has_pers))
        )
    )

    # M4: Under --bpw mode, keep lm_head outside the trunk byte budget so head savings never distort trunk bpw!
    # Under --target-gb / --vram, lm_head competes directly inside the DP so head savings spill into trunk.
    head_in_dp = bool(head_in_solver and lm_head_unit is not None and bpw is None)
    pinned_head_w: str | None = None
    if "lm_head" in eff_role_widths and not head_in_dp:
        if lm_head_unit is None:
            raise AutoMapError("--role-widths lm_head=... requested, but model has no lm_head allocation unit")
        lm_ws = eff_role_widths["lm_head"]
        if len(lm_ws) != 1:
            raise AutoMapError(
                "--role-widths lm_head with multiple choices requires --target-gb or --vram with --quality max/--sensitivity; "
                f"pass a single width (e.g. lm_head=t6 or lm_head=8) to pin lm_head explicitly (got {','.join(lm_ws)})"
            )
        pinned_head_w = lm_ws[0]
        if pinned_head_w != "8" and (lm_head_unit.out_rows % 16 != 0 or lm_head_unit.in_dim % 16 != 0):
            raise AutoMapError(
                f"--role-widths lm_head={pinned_head_w}: lm_head shape ({lm_head_unit.out_rows}, {lm_head_unit.in_dim}) "
                "is not 16-aligned for packed storage"
            )
    solve_units: list[AllocUnit] = list(trunk_units) + ([lm_head_unit] if head_in_dp else [])
    all_priced_units: list[AllocUnit] = list(trunk_units) + ([lm_head_unit] if (head_in_solver and lm_head_unit is not None) else [])

    emb_bytes_map = info.get("embed_bytes_by_mode") or {}
    emb_default_bytes = float(emb_bytes_map.get(rules.EMBEDDING_DEFAULT, 0.0))
    emb_selected_bytes = float(emb_bytes_map.get(embedding, emb_default_bytes))
    emb_delta_bytes = emb_selected_bytes - emb_default_bytes
    fixed_text_non_head: float = info["fixed_text_non_head_bytes"] + emb_delta_bytes
    lm_head_plain8_bytes: float = info["lm_head_bytes_plain8"]
    lm_head_fixed_bytes: float = (
        lm_head_unit.storage_bytes(pinned_head_w)
        if (pinned_head_w is not None and lm_head_unit is not None)
        else lm_head_plain8_bytes
    )
    fixed_text_bytes: float = fixed_text_non_head if head_in_dp else (fixed_text_non_head + lm_head_fixed_bytes)
    replicated_text_bytes: float = info["replicated_text_vram_bytes"] + emb_delta_bytes
    tbl_bytes_map = info.get("table_bytes_by_mode")
    if tbl_bytes_map is not None:
        host_table_bytes: float = float(info.get("host_table_const_bytes", 0.0)) + float(tbl_bytes_map[table])
    else:
        host_table_bytes = info["host_table_bytes"]
    vis_disk_bytes: float = info["vision_bytes_by_mode"][vision]
    vis_vram_map = info.get("vision_vram_bytes_by_mode") or info["vision_bytes_by_mode"]
    vis_vram_bytes: float = 0.0 if vision == "omit" else vis_vram_map[vision]
    mtp_bytes: float = info["mtp_bytes_by_mode"][mtp]
    fixed_gpu_target_bytes = fixed_text_bytes + vis_disk_bytes + mtp_bytes
    fixed_disk_bytes = fixed_gpu_target_bytes + host_table_bytes

    dropped_params = (
        (role_params.get("vision", 0) if vision == "omit" else 0)
        + (role_params.get("mtp", 0) if mtp == "omit" else 0)
    )
    kept_total_params = max(
        1,
        total_params - dropped_params + (lm_head_unit.numel if info["tied_embeddings"] and lm_head_unit is not None else 0),
    )
    host_table_params = int(info.get("host_table_params", role_params.get("table", 0)))
    kept_gpu_params = max(1, kept_total_params - host_table_params)

    def _hard_min_w(u: AllocUnit) -> str:
        if u.role in rules.PLAIN8_PINNED_ROLES:
            return "8"
        if u.role in eff_role_widths:
            return eff_role_widths[u.role][0]
        if u.role == "lm_head":
            return ("fq4" if is_20 else "t6") if head_in_solver else "8"
        return "fq0p5" if is_20 else "2"

    def _hard_max_w(u: AllocUnit) -> str:
        if u.role in rules.PLAIN8_PINNED_ROLES:
            return "8"
        if u.role in eff_role_widths:
            return eff_role_widths[u.role][-1]
        return "8"

    min_solve_storage = sum(u.storage_bytes(_hard_min_w(u)) for u in solve_units)
    max_solve_storage = sum(u.storage_bytes(_hard_max_w(u)) for u in solve_units)
    trunk_scale_total = sum(u.overhead_bytes for u in trunk_units)

    end_floor_relax = 0
    floor_relax = 0
    # H5: Removed redundant always_read_scale=0.78 hack; normalized speed_weight at target_bpw operating point!
    speed_weight = 0.15 if (is_moe and prefer_speed) else 0.0
    matched_units_count = 0
    unmatched_units: list[str] = []
    pe_cache: dict[tuple[str, str], dict | None] = {}
    global_pe_res: dict | None = None

    usage_by_layer: dict[int, tuple[list[float], list[float]]] = {}
    p_true_by_layer: dict[int, list[float]] = {}
    if route_counts is not None and n_experts > 1:
        for u in solve_units:
            if u.is_expert and u.layer not in usage_by_layer:
                usage_res = _compute_per_expert_usage_and_shares(
                    u.layer, n_experts, route_counts, combine=per_expert_combine, max_weight=per_expert_max_weight
                )
                if usage_res is not None:
                    usage_by_layer[u.layer] = usage_res
                    p_true_by_layer[u.layer] = usage_res[1]

    if norm_uniform_bits is not None:
        u_w = (_BITS_TO_WIDTH_STR_20 if is_20 else _BITS_TO_WIDTH_STR)[float(norm_uniform_bits)]
        target_bpw = float(norm_uniform_bits)
        target_gb_val = None
        allowed = {u.uid: (("8",) if u.role in rules.PLAIN8_PINNED_ROLES else (u_w,)) for u in solve_units}
        pos = {u.uid: 0 for u in solve_units}
        cur_bytes = sum(u.storage_bytes(allowed[u.uid][0]) for u in solve_units)

        def raw_q(u: AllocUnit, w: str) -> float:
            return u.importance * (float(u.numel) ** 0.35) * w_mse[w]

        solver_name = "uniform_bits"
    else:
        is_fast_20 = bool(is_20 and str(quality).strip().lower() == "fast")
        fast_exclude_slow_experts = bool(is_fast_20 and is_moe and "experts" not in eff_role_widths)
        eff_expert_role_widths = (
            eff_role_widths.get("experts")
            if eff_role_widths.get("experts")
            else (_PEREXPERT_CAND_WIDTHS_20_FAST if fast_exclude_slow_experts else None)
        )

        def _allowed_for_unit_bound(
            u: AllocUnit, is_moe_b: bool, prefer_speed_b: bool, cap_level_b: int = 0, *,
            n_layers: int = 1, alloc: str = "fast", floor_relax: int = 0, end_floor_relax: int = 0,
        ) -> tuple[str, ...]:
            fn = _allowed_for_unit_20 if is_20 else _allowed_for_unit
            ws_u = fn(
                u, is_moe_b, prefer_speed_b, cap_level_b,
                n_layers=n_layers, alloc=alloc, floor_relax=floor_relax,
                end_floor_relax=end_floor_relax, role_widths=eff_role_widths,
            )
            if fast_exclude_slow_experts and u.is_expert:
                ws_f = tuple(w for w in ws_u if w not in FAST_PRESET_EXCLUDED_EXPERT_CODES_20)
                if ws_f:
                    return ws_f
            elif is_fast_20 and (not u.is_expert) and u.role not in eff_role_widths:
                ws_f = tuple(w for w in ws_u if w not in FAST_PRESET_EXCLUDED_DENSE_CODES_20)
                if ws_f:
                    return ws_f
            return ws_u

        solver_name = "dp_knapsack"
        if is_20:
            budget_res = _resolve_targeting_budget_20(
                info=info, solve_units=solve_units, bpw=bpw, target_gb=target_gb, vram_gib=vram_gib,
                cards=cards, context_tokens=context_tokens, users=users, kv_dtype=kv_dtype,
                reserve_gib=reserve_gib, drafter=drafter, include_vision_vram=include_vision_vram,
                is_moe=is_moe, n_layers=n_layers, prefer_speed=prefer_speed, alloc=alloc,
                allow_lowbit=allow_lowbit, mapped_params=mapped_params, kept_total_params=kept_total_params,
                trunk_scale_total=trunk_scale_total, fixed_disk_bytes=fixed_disk_bytes,
                fixed_text_bytes=fixed_text_bytes, replicated_text_bytes=replicated_text_bytes,
                vis_disk_bytes=vis_disk_bytes, vis_vram_bytes=vis_vram_bytes,
                min_solve_storage=min_solve_storage, max_solve_storage=max_solve_storage,
                lm_head_plain8_bytes=lm_head_fixed_bytes, head_in_dp=head_in_dp,
                allowed_fn=_allowed_for_unit_bound,
                vram_per_card=eff_vram_cards, parallel=eff_parallel, embed_bytes=emb_selected_bytes,
                fixed_target_bytes=fixed_gpu_target_bytes, host_table_bytes=host_table_bytes, kept_gpu_params=kept_gpu_params,
            )
        else:
            budget_res = resolve_targeting_budget(
                info=info, solve_units=solve_units, bpw=bpw, target_gb=target_gb, vram_gib=vram_gib,
                cards=cards, context_tokens=context_tokens, users=users, kv_dtype=kv_dtype,
                reserve_gib=reserve_gib, drafter=drafter, include_vision_vram=include_vision_vram,
                is_moe=is_moe, n_layers=n_layers, prefer_speed=prefer_speed, alloc=alloc,
                allow_lowbit=allow_lowbit, mapped_params=mapped_params, kept_total_params=kept_total_params,
                trunk_scale_total=trunk_scale_total, fixed_disk_bytes=fixed_disk_bytes,
                fixed_text_bytes=fixed_text_bytes, replicated_text_bytes=replicated_text_bytes,
                vis_disk_bytes=vis_disk_bytes, vis_vram_bytes=vis_vram_bytes,
                min_solve_storage=min_solve_storage, max_solve_storage=max_solve_storage,
                lm_head_plain8_bytes=lm_head_fixed_bytes, head_in_dp=head_in_dp,
                allowed_fn=_allowed_for_unit_bound, error_cls=AutoMapError,
                vram_per_card=eff_vram_cards, parallel=eff_parallel, embed_bytes=emb_selected_bytes,
                fixed_target_bytes=fixed_gpu_target_bytes, host_table_bytes=host_table_bytes, kept_gpu_params=kept_gpu_params,
            )
        target_bpw, target_solve_bytes = budget_res["target_bpw"], budget_res["target_solve_bytes"]
        strict_cap, target_gb_val = budget_res["strict_cap"], budget_res["target_gb_val"]
        allowed, cap_level = budget_res["allowed"], budget_res["cap_level"]
        floor_relax, end_floor_relax = budget_res["floor_relax"], budget_res["end_floor_relax"]
        smart_depth_prior: dict[int, float] | None = None
        if is_smart_moe:
            from fitq.budget.smart_moe import apply_smart_moe_dense_priors, depth_prior_by_layer

            allowed = apply_smart_moe_dense_priors(
                solve_units, allowed, target_bpw=target_bpw, target_solve_bytes=target_solve_bytes,
                eff_role_widths=eff_role_widths, prefer_speed=prefer_speed,
            )
            smart_depth_prior = depth_prior_by_layer(n_layers, beta=eff_depth_beta)
            depth_rebal_mults = dict(smart_depth_prior)

        def proxy_q(u: AllocUnit, w: str) -> float:
            if smart_depth_prior is not None and u.is_expert:
                return smart_depth_prior[int(u.layer)] * (float(u.numel) ** 0.35) * w_mse[w]
            if is_20 and (not is_moe) and u.layer >= 0 and n_layers > 1:
                dm_dense = math.exp(0.6 * (float(u.layer) / float(n_layers - 1) - 0.5))
                imp = ROLE_IMPORTANCE_DENSE.get(u.role, 1.0) * dm_dense * float(u.passes)
                return imp * (float(u.numel) ** 0.35) * w_mse[w]
            return u.importance * (float(u.numel) ** 0.35) * w_mse[w]

        sens_calib_scale = 1.0
        if sens_curves is not None:
            ratios: list[float] = []
            for u in all_priced_units:
                u_al = allowed.get(u.uid) or _allowed_for_unit_bound(
                    u, is_moe, prefer_speed, cap_level,
                    n_layers=n_layers, alloc=alloc, floor_relax=floor_relax, end_floor_relax=end_floor_relax,
                )
                if u.uid in sens_curves:
                    matched_units_count += 1
                    for w in u_al:
                        pq, kv = proxy_q(u, w), sens_curves[u.uid][w]
                        if pq > 0.0 and kv > 0.0:
                            ratios.append(kv / pq)
                elif len(u_al) > 1:
                    unmatched_units.append(u.uid)
            if ratios:
                sens_calib_scale = _median(ratios)
            if unmatched_units:
                msg = (
                    f"sensitivity allocator: {len(unmatched_units)} unit(s) unmatched in sensitivity table "
                    f"(calibrated to median KL scale {sens_calib_scale:.3e}): {', '.join(unmatched_units[:5])}"
                )
                warnings.append(msg)
                print(f"[fitq automap] WARNING: {msg}", file=sys.stderr)

        def base_q(u: AllocUnit, w: str) -> float:
            if sens_curves is not None:
                return sens_curves[u.uid][w] if u.uid in sens_curves else sens_calib_scale * proxy_q(u, w)
            return proxy_q(u, w)

        eff_pe_allow_lowbit = bool(
            is_20
            or allow_lowbit
            or any(_width_bits(w) < 3.0 - 1e-9 for u in solve_units if u.is_expert for w in allowed[u.uid])
        )
        eff_pe_cands = (
            (_PEREXPERT_CAND_WIDTHS_20_FAST if fast_exclude_slow_experts else _PEREXPERT_CAND_WIDTHS_20)
            if is_20 else _PEREXPERT_CAND_WIDTHS
        )
        head_al_20 = eff_role_widths.get("lm_head") or (
            tuple(w for w in _HEAD_SENSITIVITY_ALLOWED_20 if w not in FAST_PRESET_EXCLUDED_DENSE_CODES_20)
            if is_fast_20 else _HEAD_SENSITIVITY_ALLOWED_20
        )
        if use_per_expert and per_expert_global and (route_counts is not None or expert_fisher_w is not None) and n_experts > 1:
            from fitq.budget.global_alloc import expert_kind_of_unit, solve_global_per_expert

            exp_weights_by_uid: dict[str, list[float]] = {}
            for u in solve_units:
                if not u.is_expert:
                    continue
                if u.layer not in p_true_by_layer:
                    p_true_by_layer[u.layer] = [1.0 / float(n_experts)] * n_experts
                ek_u = expert_kind_of_unit(u)
                ef_vec = expert_fisher_w.get(ek_u, {}).get(int(u.layer)) if expert_fisher_w else None
                if ef_vec is not None and len(ef_vec) == n_experts:
                    exp_weights_by_uid[u.uid] = ef_vec
                    continue
                if route_counts is None:
                    continue
                w_res = _compute_per_expert_weights(
                    u, n_experts, route_counts, expert_err_vec=expert_errors.get(u.uid), routed_energy=routed_energy,
                    combine=per_expert_combine, max_weight=per_expert_max_weight, beta=per_expert_beta, usage_res=usage_by_layer.get(u.layer),
                )
                if w_res is not None:
                    exp_weights_by_uid[u.uid] = w_res[0]

            def _base_read(u: AllocUnit, w: str, n_u: int) -> float:
                return _active_read_bytes(u, w, n_u, topk, n_experts, p_true=p_true_by_layer.get(u.layer))

            global_pe_res = solve_global_per_expert(
                solve_units=solve_units, allowed=allowed, base_q=base_q, active_read_fn=_base_read,
                n_experts=n_experts, topk=topk, expert_weights_by_uid=exp_weights_by_uid, p_true_by_layer=p_true_by_layer,
                role_mse_by_kind=_load_expert_role_mses(fmt=fmt), target_solve_bytes=target_solve_bytes,
                target_bpw=target_bpw, strict_cap=strict_cap, speed_weight=speed_weight, allow_lowbit=eff_pe_allow_lowbit,
                max_codes=eff_solver_max_codes, max_expert_codes_per_layer=eff_max_expert_codes,
                expert_safe_floor=eff_safe_floor,
                allowed_expert_widths=eff_expert_role_widths, cand_widths=eff_pe_cands,
                fmt=fmt, width_bits=w_bits, width_mse=w_mse,
                floor_dense_widths=_floor_dense_widths, floor_expert_widths=_floor_expert_widths,
            )

        if global_pe_res is not None:
            solver_name = "global_per_expert_dp"
            pos = global_pe_res["dense_pos"]
            cur_bytes = float(global_pe_res["used_bytes"])

            def raw_q(u: AllocUnit, w: str) -> float:
                return base_q(u, w)
        else:
            if use_per_expert and route_counts is not None and n_experts > 1:
                for u in solve_units:
                    if not u.is_expert:
                        continue
                    u_curve = {w: base_q(u, w) for w in w_order}
                    err_vec = expert_errors.get(u.uid)
                    u_res = usage_by_layer.get(u.layer)
                    base_al = list(allowed[u.uid])
                    lo_b, hi_b = _width_bits(base_al[0]), _width_bits(base_al[-1])
                    base_bits = {_width_bits(bw) for bw in base_al}

                    def _eval_pe(w_arg: str):
                        return _evaluate_per_expert_option(
                            u, w_arg, n_experts, topk, route_counts,
                            expert_err_vec=err_vec, routed_energy=routed_energy, unit_damage_curve=u_curve,
                            prefer_speed=prefer_speed, allow_lowbit=eff_pe_allow_lowbit,
                            combine=per_expert_combine, max_weight=per_expert_max_weight,
                            beta=per_expert_beta, usage_res=u_res,
                            allowed_widths=eff_expert_role_widths,
                            fmt=fmt,
                            max_codes=(
                                0 if eff_max_expert_codes == 0
                                else (eff_max_expert_codes if eff_max_expert_codes is not None else eff_max_codes)
                            ),
                        )

                    for w in base_al:
                        if w != "8":
                            pe_cache[(u.uid, w)] = _eval_pe(w)
                    if u.numel % n_experts == 0:
                        extra_frac: list[str] = []
                        for fm in _PE_FRAC_MEAN_WIDTHS:
                            fb = float(fm)
                            if not (lo_b + 1e-9 < fb < hi_b - 1e-9):
                                continue
                            if any(abs(fb - bb) < 1e-9 for bb in base_bits):
                                continue
                            if abs(2.0 * fb * n_experts - round(2.0 * fb * n_experts)) > 1e-9:
                                continue
                            pe_f = _eval_pe(fm)
                            if pe_f is not None and pe_f.get("damage") is not None and len(set(pe_f["widths"])) > 1:
                                pe_cache[(u.uid, fm)] = pe_f
                                extra_frac.append(fm)
                        if extra_frac:
                            allowed[u.uid] = tuple(sorted(base_al + extra_frac, key=_width_bits))

            def raw_q(u: AllocUnit, w: str) -> float:
                pe_opt = pe_cache.get((u.uid, w))
                return float(pe_opt["damage"]) if (pe_opt is not None and pe_opt.get("damage") is not None) else base_q(u, w)

            def _unit_read(u: AllocUnit, w: str, n_u: int) -> float:
                pe_opt = pe_cache.get((u.uid, w))
                if pe_opt is not None:
                    return float(pe_opt["read_1u" if n_u == 1 else "read_8u"])
                return _active_read_bytes(u, w, n_u, topk, n_experts, p_true=p_true_by_layer.get(u.layer))

            op_w = {u.uid: min(allowed[u.uid], key=lambda w: abs(_width_bits(w) - target_bpw)) for u in solve_units}
            s_q = sum(raw_q(u, op_w[u.uid]) for u in solve_units) or 1.0
            s_r1 = sum(_unit_read(u, op_w[u.uid], 1) for u in solve_units) or 1.0
            s_r8 = sum(_unit_read(u, op_w[u.uid], 8) for u in solve_units) or 1.0

            def cost(u: AllocUnit, w: str) -> float:
                qn = raw_q(u, w) / s_q
                if speed_weight <= 0.0:
                    return qn
                rn = 0.5 * (_unit_read(u, w, 1) / s_r1) + 0.5 * (_unit_read(u, w, 8) / s_r8)
                return (1.0 - speed_weight) * qn + speed_weight * rn

            if _floor_dense_widths:
                for u in solve_units:
                    fw = _floor_dense_widths.get(u.uid)
                    if fw is not None and fw in w_bits:
                        filt = tuple(w for w in allowed[u.uid] if float(w_bits[w]) >= float(w_bits[fw]) - 1e-9)
                        if filt:
                            allowed[u.uid] = filt
            pos, cur_bytes = _solve_exact_dp_with_polish(
                solve_units, allowed, cost, target_solve_bytes, strict_cap=strict_cap
            )
            if eff_max_expert_codes == 1 and is_moe and not use_per_expert:
                by_l_ex: dict[int, list[AllocUnit]] = {}
                for u in solve_units:
                    if u.is_expert:
                        by_l_ex.setdefault(int(u.layer), []).append(u)
                for _l, l_units in by_l_ex.items():
                    if len(l_units) > 1:
                        ws_l = [allowed[u.uid][pos[u.uid]] for u in l_units]
                        if len(set(ws_l)) > 1:
                            w_min = min(ws_l, key=lambda wk: float(w_bits[wk]))
                            for u in l_units:
                                if w_min in allowed[u.uid]:
                                    pos[u.uid] = allowed[u.uid].index(w_min)

    groups: dict[str, str] = {}
    code_params: Counter[str] = Counter()
    role_widths: dict[str, Counter[str]] = {}
    mapped_payload = actual_solve_bytes = read_1u = read_8u = total_damage = 0.0
    lowbit_params = 0
    head_default_kind = rules.HEAD_FAST_DEFAULT if info.get("lm_head_16_aligned", True) else "int8row"
    head_width = head_default_kind
    per_expert_applied = False
    expert_codes_by_layer: dict[int, set[str]] = {}
    layer_w_bytes: list[float] = [max(0.0, fixed_text_non_head - emb_selected_bytes) / float(max(1, n_layers))] * max(1, n_layers)
    lm_head_actual_bytes: float = 0.0 if info["tied_embeddings"] else lm_head_fixed_bytes

    for u in solve_units:
        g_pe_widths = global_pe_res["expert_widths"].get(u.uid) if global_pe_res is not None else None
        if g_pe_widths is not None:
            g_meta = global_pe_res["expert_meta"][u.uid]
            total_damage += float(g_meta["damage"])
            pe_opt = g_meta
            pe_widths = g_pe_widths
            w = g_pe_widths[0]
        else:
            w = allowed[u.uid][pos[u.uid]]
            total_damage += raw_q(u, w)
            pe_opt = pe_cache.get((u.uid, w)) if (use_per_expert and u.is_expert) else None
            pe_widths = pe_opt["widths"] if pe_opt is not None else None
        if u.role == "lm_head":
            cname = w_code[w]
            head_width = cname
            role_widths.setdefault(u.role, Counter())[cname] += 1
            read_1u += _active_read_bytes(u, w, 1, topk, n_experts)
            read_8u += _active_read_bytes(u, w, 8, topk, n_experts)
            lm_head_actual_bytes = u.storage_bytes(w)
            actual_solve_bytes += lm_head_actual_bytes
            continue

        if pe_widths is not None and len(set(pe_widths)) > 1:
            per_expert_applied = True
            if u.is_expert:
                expert_codes_by_layer.setdefault(int(u.layer), set()).update(pe_widths)
            per_exp_numel = u.numel // n_experts
            base_k, kind_suf = u.keys[0].rsplit(".", 1)
            unit_payload = 0.0
            for e_idx, w_e in enumerate(pe_widths):
                groups[f"{base_k}.{e_idx}.{kind_suf}"] = w_e
                cn_e = w_code[w_e]
                role_widths.setdefault(u.role, Counter())[cn_e] += 1
                code_params[cn_e] += per_exp_numel
                unit_payload += per_exp_numel * (w_bits[w_e] / 8.0)
                if w_bits[w_e] < 3.0:
                    lowbit_params += per_exp_numel
            mapped_payload += unit_payload
            unit_storage = unit_payload + u.overhead_bytes
            actual_solve_bytes += unit_storage
            if 0 <= u.layer < len(layer_w_bytes):
                layer_w_bytes[u.layer] += unit_storage
            # H4: True routing-weighted serving reads (hot experts are wider -> read_1u > uniform!)
            read_1u += float(pe_opt["read_1u"])
            read_8u += float(pe_opt["read_8u"])
        else:
            if u.is_expert:
                expert_codes_by_layer.setdefault(int(u.layer), set()).add(w)
            cname = w_code[w]
            role_widths.setdefault(u.role, Counter())[cname] += 1
            read_1u += _active_read_bytes(u, w, 1, topk, n_experts, p_true=p_true_by_layer.get(u.layer))
            read_8u += _active_read_bytes(u, w, 8, topk, n_experts, p_true=p_true_by_layer.get(u.layer))
            code_params[cname] += u.numel
            mapped_payload += u.payload_bytes(w)
            u_sb = u.storage_bytes(w)
            actual_solve_bytes += u_sb
            if 0 <= u.layer < len(layer_w_bytes):
                layer_w_bytes[u.layer] += u_sb
            if w_bits[w] < 3.0:
                lowbit_params += u.numel
            for k in u.keys:
                groups[k] = w

    cur_bytes = actual_solve_bytes

    # Account for default, shadow-priced (--bpw on 2.0-dev), or explicitly pinned lm_head when not in solve_units
    if not head_in_dp:
        if pinned_head_w is not None and lm_head_unit is not None:
            cname_h = w_code[pinned_head_w]
            head_width = cname_h
            read_1u += _active_read_bytes(lm_head_unit, pinned_head_w, 1, topk, n_experts)
            read_8u += _active_read_bytes(lm_head_unit, pinned_head_w, 8, topk, n_experts)
            role_widths.setdefault("lm_head", Counter())[cname_h] += 1
        elif is_20 and head_in_solver and lm_head_unit is not None and norm_uniform_bits is None:
            from fitq.budget.preset_helpers import price_lm_head_from_trunk

            head_al = head_al_20
            w_h, _ = price_lm_head_from_trunk(
                lm_head_unit=lm_head_unit, head_allowed=head_al, solve_units=solve_units,
                allowed=allowed, pos=pos, raw_q=raw_q, base_q=base_q,
                global_pe_res=global_pe_res, speed_weight=speed_weight,
            )
            cname_h = w_code[w_h]
            head_width = cname_h
            lm_head_actual_bytes = lm_head_unit.storage_bytes(w_h)
            head_delta = lm_head_actual_bytes - lm_head_fixed_bytes
            fixed_text_bytes += head_delta
            fixed_gpu_target_bytes += head_delta
            fixed_disk_bytes += head_delta
            read_1u += _active_read_bytes(lm_head_unit, w_h, 1, topk, n_experts)
            read_8u += _active_read_bytes(lm_head_unit, w_h, 8, topk, n_experts)
            role_widths.setdefault("lm_head", Counter())[cname_h] += 1
            total_damage += float(base_q(lm_head_unit, w_h))
        elif lm_head_plain8_bytes > 0.0:
            read_1u += lm_head_plain8_bytes
            read_8u += lm_head_plain8_bytes / 8.0
            role_widths.setdefault("lm_head", Counter())[head_default_kind] += 1

    text_weights_bytes = fixed_text_bytes + cur_bytes
    gpu_weights_bytes = text_weights_bytes + vis_disk_bytes + mtp_bytes
    predicted_disk_bytes = fixed_disk_bytes + cur_bytes
    predicted_trunk_bpw = (mapped_payload * 8.0) / float(mapped_params)
    predicted_total_bpw = (predicted_disk_bytes * 8.0) / float(kept_total_params)

    serving_vram = mem.estimate_serving_vram(
        text_weights_bytes=text_weights_bytes, replicated_text_weights_bytes=replicated_text_bytes,
        vision_bytes=vis_disk_bytes, vision_vram_bytes=vis_vram_bytes, include_vision_vram=include_vision_vram,
        kv_spec=info["kv_spec"], context_tokens=context_tokens, users=users, kv_dtype=kv_dtype,
        cards=cards, vram_per_card_gib=vram_gib, reserve_gib=reserve_gib, drafter=drafter, hidden_size=info["hidden_size"],
    )
    if eff_parallel == "pp" and eff_vram_cards is not None:
        serving_vram = build_pp_serving_vram(
            serving_vram=serving_vram, vram_per_card=eff_vram_cards, n_layers=n_layers,
            layer_weights_bytes=layer_w_bytes, embed_bytes=emb_selected_bytes,
            lm_head_bytes=lm_head_actual_bytes, vision_vram_bytes=vis_vram_bytes,
            include_vision_vram=include_vision_vram, kv_spec=info["kv_spec"],
            context_tokens=context_tokens, users=users, kv_dtype=kv_dtype,
            reserve_gib=reserve_gib, drafter=drafter, hidden_size=info["hidden_size"],
        )

    st_obj = info.get("settings")
    rec_cfg = st_obj.recipe if (st_obj is not None and hasattr(st_obj, "recipe") and isinstance(st_obj.recipe, dict)) else {}
    rot_in_max_cfg = resolve_rot_in_max(rec_cfg.get("rot_in_max"), fitq_fmt=fmt, single_node=(eff_rot_in_sharded_max is None))
    rot_out_max_cfg = rec_cfg.get("rot_out_max", 128)
    col_in_cap = sharded_rot_in_cap(rot_in_max_cfg, eff_rot_in_sharded_max)
    native_tp = native_tp_compatibility(
        [(k, tp_safe_block(k, tp_div=eff_tp_safe, max_block=col_in_cap)) for k in info["col_sharded_dims"]],
        row_sharded=[(n_out, tp_safe_block(n_out, tp_div=eff_tp_safe, max_block=rot_out_max_cfg)) for n_out in info.get("row_sharded_dims", [])],
        fused_gate_up=[(n2i, tp_safe_block(n2i // 2, tp_div=eff_tp_safe, max_block=rot_out_max_cfg)) for n2i in info.get("fused_gate_up_dims", [])],
        a8_block_size=(128 if is_20 else None),
    )

    conv_est = mem.estimate_conversion_resources(
        n_layers=info["n_layers"], hidden_size=info["hidden_size"], max_layer_params=info["max_layer_params"],
        max_linear_dim=info["max_linear_dim"], is_moe=is_moe, quality=quality, total_params=total_params,
        n_apps=info.get("n_apps"), hc_mult=int(info.get("hc_mult") or 1), carry_mult=info.get("carry_mult"),
        has_history=bool(info.get("has_history", False)),
        hout_dense_matrix_bytes=info.get("hout_dense_matrix_bytes"),
        orig_model_bytes=info.get("orig_model_bytes"),
    )

    code_shares = {
        c: round(n / float(mapped_params), 4)
        for c, n in sorted(code_params.items(), key=lambda kv: -kv[1])
    }
    role_summary = {r: dict(sorted(cnt.items())) for r, cnt in sorted(role_widths.items())}

    needs_lowbit = False if is_20 else bool(lowbit_params > LOWBIT_GATE_WEIGHTS)
    loop_passes = info.get("loop_passes") or {}

    width_map = {"format": WIDTHMAP_FORMAT, "allocation_source": alloc_source, "groups": dict(sorted(groups.items()))}
    summary = {
        "allocation_source": alloc_source, "solver": solver_name, "alloc": alloc,
        "prefer_speed": bool(prefer_speed), "speed_weight": speed_weight, "per_expert": per_expert_applied,
        "is_moe": is_moe, "n_layers": info["n_layers"], "n_experts": int(n_experts),
        "loop_passes": {str(k): v for k, v in sorted(loop_passes.items())},
        "group_count": len(groups), "unit_count": len(trunk_units),
        "mapped_params": mapped_params, "total_params": total_params,
        "kept_gpu_params": kept_gpu_params, "host_table_params": host_table_params,
        "lowbit_params": lowbit_params, "needs_lowbit": needs_lowbit, "head_width": head_width,
        "tied_embeddings": info["tied_embeddings"], "has_table": info["has_table"],
        "table_mode": table if info["has_table"] else None,
        "end_floor_relax": end_floor_relax, "floor_relax": floor_relax,
        "target_bpw": round(target_bpw, 4), "target_gb": target_gb_val, "target_vram_gib": vram_gib,
        "predicted_bpw": round(predicted_trunk_bpw, 4), "predicted_total_bpw": round(predicted_total_bpw, 4),
        "predicted_gb": round(predicted_disk_bytes / float(mem.GB), 4),
        "disk_gb": round(predicted_disk_bytes / float(mem.GB), 4),
        "gpu_weights_gb": round(gpu_weights_bytes / float(mem.GB), 4),
        "text_gpu_vram_gib": round(text_weights_bytes / float(mem.GIB), 4),
        "replicated_text_vram_gib": round(replicated_text_bytes / float(mem.GIB), 4),
        "vision_mode": vision, "vision_disk_gb": round(vis_disk_bytes / float(mem.GB), 4),
        "vision_vram_gib": round(vis_vram_bytes / float(mem.GIB), 4) if include_vision_vram else 0.0,
        "has_vision": info["has_vision"], "mtp_mode": mtp,
        "mtp_disk_gb": round(mtp_bytes / float(mem.GB), 4), "has_mtp": info["has_mtp"],
        "embedding_mode": embedding, "embedding_disk_gb": round(emb_selected_bytes / float(mem.GB), 4),
        "host_table_gb": round(host_table_bytes / float(mem.GB), 4),
        "active_read_gb_1u": round(read_1u / float(mem.GB), 9),
        "active_read_gb_8u": round(read_8u / float(mem.GB), 9),
        "predicted_damage_proxy": round(total_damage, 6),
        "code_shares": code_shares, "role_widths": role_summary,
        **({"role_width_constraints": {k: list(v) for k, v in sorted(eff_role_widths.items())}} if eff_role_widths else {}),
        **({
            "parallel": "pp",
            "vram_per_card_gib": serving_vram["vram_per_card_gib"],
            "pp_stages": serving_vram["pp_stages"],
            "pp_layer_partition": serving_vram["pp_layer_partition"],
            "vllm_pp_layer_partition": serving_vram["vllm_pp_layer_partition"],
        } if eff_parallel == "pp" and "pp_stages" in serving_vram else {}),
        "tp_safe": eff_tp_safe, "rot_in_sharded_max": eff_rot_in_sharded_max, "native_tp": native_tp,
        "serving_vram": serving_vram, "conversion_resources": conv_est,
        "sensitivity_matched_units": matched_units_count, "sensitivity_unmatched_units": len(unmatched_units),
        **({"dense_chaos_debias": True} if debias_dense else {}),
        **({"dense_dip_shrunk_units": dense_dip_shrunk} if dense_dip_shrunk else {}),
        **({"depth_rebalance_beta": float(eff_depth_beta), "depth_rebalance_layers": len(depth_rebal_mults)} if depth_rebal_mults else ({"depth_rebalance_beta": float(eff_depth_beta), "depth_rebalance_layers": 0} if is_fisher_sens else {})),
        **({"sensitivity_method": sens_method, "within_layer_mode": eff_within_layer_mode} if is_fisher_sens else {}),
        **({"expert_safe_floor": True} if eff_safe_floor else {}),
        **({"personal_weight": eff_pers_lw, "personal_layer_weight": eff_pers_lw} if has_pers else {}),
        **({
            "solver_regret_pct": round(float(global_pe_res["solver_regret_pct"]), 4),
            "cap_regret_pct": round(float(global_pe_res["cap_regret_pct"]), 4),
        } if global_pe_res is not None and "solver_regret_pct" in global_pe_res else {}),
        "warnings": warnings,
        **({"max_codes": eff_max_codes} if max_codes is not None else {}),
        **({"max_expert_codes_per_layer": eff_max_expert_codes} if eff_max_expert_codes is not None else {}),
        **({
            "expert_codes_per_layer_max": max(len(cs) for cs in expert_codes_by_layer.values()),
        } if expert_codes_by_layer else {}),
        **({"fitq_format": fmt} if is_20 else {}),
    }
    ret: dict[str, Any] = {"width_map": width_map, "summary": summary}
    if _return_floor_widths:
        if global_pe_res is not None:
            ret["_floor_dense_widths"] = {uid: allowed[uid][int(p_idx)] for uid, p_idx in global_pe_res["dense_pos"].items()}
            ret["_floor_expert_widths"] = {uid: list(ws) for uid, ws in global_pe_res["expert_widths"].items()}
        else:
            ret["_floor_dense_widths"] = {u.uid: allowed[u.uid][int(pos[u.uid])] for u in solve_units if u.role != "lm_head" and u.uid in pos}
    return ret


def write_width_map(width_map: dict, path: Path) -> Path:
    """Write a ``qf-widthmap/1`` JSON document to ``path`` atomically."""
    p = Path(path)
    atomic_write_json(p, width_map, indent=1, sort_keys=True, trailing_newline=True)
    return p
