# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unified width-assignment knapsack solver and targeting budget resolution.

Single source of truth for:
  - Exact multiple-choice knapsack (``dp``), Lagrangian ``greedy``, ``exl3_rule``, ``uniform``, ``predicted``
  - Multi-step exact local polish (``polish_assignment``) and high-resolution DP+greedy+polish
    (``solve_exact_dp_with_polish``)
  - Shared targeting option validation (``validate_targeting_opts``), ``--prefer-speed`` MoE gate,
    ``--allow-lowbit`` >1B gate, ``automap.generate`` argument forwarding (``build_automap_kwargs``),
    and byte-budget + floor-relaxation resolution (``resolve_targeting_budget``).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from fitq.budget import memory as mem, rules
from fitq.budget.probe_math import (
    DEFAULT_PROBE_PAIR,
    DEFAULT_SENSITIVITY_MODE,
    PROBE_PAIRS,
    PROBE_PAIRS_20,
    SENSITIVITY_MODES,
)
from fitq.budget.rules import WIDTH_BITS
from fitq.format.codes import CODES_20, LOWBIT_GATE_WEIGHTS

# Width ladder ordering from narrowest to exact (matches fitq.budget.rules.OPTION2_LADDER)
ORDER: list[str] = ["2", "2.5", "3", "3.5", "4", "5", "6", "6p", "8", "exact"]
_ORDER_BITS: dict[str, float] = {
    "2": 2.0, "2.5": 2.5, "3": 3.0, "3.5": 3.5, "4": 4.0, "5": 5.0, "6": 6.0, "6p": 6.0, "8": 8.0, "exact": 16.0,
}

# Mapping between automap widthmap spellings and knapsack ORDER spellings
_TO_SOLVE_W: dict[str, str] = {
    "2": "2", "2.5": "2.5", "3": "3", "3.5": "3.5", "4": "4", "t5": "5", "t6": "6p", "8": "8",
}
_FROM_SOLVE_W: dict[str, str] = {v: k for k, v in _TO_SOLVE_W.items()}


def to_solve_w(width: str) -> str:
    return _TO_SOLVE_W.get(width, width)


def from_solve_w(sw: str) -> str:
    return _FROM_SOLVE_W.get(sw, sw)


def _width_sort_key(w: str) -> tuple[float, int, str]:
    if w in _ORDER_BITS:
        return (_ORDER_BITS[w], ORDER.index(w), w)
    if w in CODES_20:
        return (float(CODES_20[w]["bits"]), 40, w)
    try:
        return (float(w), 50, w)
    except ValueError:
        return (99.0, 99, w)


def _ladder(allowed) -> list:
    in_ord = [w for w in ORDER if w in allowed]
    if len(in_ord) == len(allowed):
        return in_ord
    return sorted(allowed, key=_width_sort_key)


def dp(units: list, D: dict, cost, allowed: dict, budget: int, fixed: int, quantum: int | None = None) -> dict:
    """{uid: width} minimising sum D within the budget; cost(uid, w) -> bytes."""
    ids = [u.id for u in units]
    base = {i: min(cost(i, w) for w in allowed[i]) for i in ids}
    slack = budget - fixed - sum(base.values())
    if slack < 0:
        raise ValueError(
            f"budget {budget} below the cheapest assignment {fixed + sum(base.values())} "
            f"(by {-slack} bytes)"
        )
    if quantum is None:
        quantum = max(1, slack // 200_000)
    M = int(slack // quantum)
    INF = np.inf
    f = np.full(M + 1, INF)
    f[0] = 0.0
    choice = np.zeros((len(ids), M + 1), dtype=np.int8)
    opts = []
    for k, i in enumerate(ids):
        ws = _ladder(allowed[i])
        opts.append(ws)
        g = np.full(M + 1, INF)
        for j, w in enumerate(ws):
            q = -(-(cost(i, w) - base[i]) // quantum)
            if q > M:
                continue
            cand = np.full(M + 1, INF)
            cand[q:] = f[:M + 1 - q] + D[i][w]
            better = cand < g
            g[better] = cand[better]
            choice[k][better] = j
        f = g
    jbest = int(np.argmin(f))
    if not np.isfinite(f[jbest]):
        raise ValueError("no feasible assignment")
    out = {}
    j = jbest
    for k in range(len(ids) - 1, -1, -1):
        i = ids[k]
        w = opts[k][choice[k][j]]
        out[i] = w
        j -= -(-(cost(i, w) - base[i]) // quantum)
    assert j == 0, j
    return out


def greedy(units: list, D: dict, cost, allowed: dict, budget: int, fixed: int) -> dict:
    """Start at the cheapest width; repeatedly take the hull step with the best damage drop per byte that fits."""
    cur, hull = {}, {}
    for u in units:
        ws = sorted(_ladder(allowed[u.id]), key=lambda w: (cost(u.id, w), D[u.id][w]))
        pts = []
        for w in ws:
            c, d = cost(u.id, w), D[u.id][w]
            if pts and d >= pts[-1][2]:
                continue
            while len(pts) >= 2:
                (c1, _, d1), (c2, _, d2) = pts[-2], pts[-1]
                if (d1 - d2) * (c - c2) <= (d2 - d) * (c2 - c1):
                    pts.pop()
                else:
                    break
            pts.append((c, w, d))
        hull[u.id] = pts
        cur[u.id] = 0
    used = fixed + sum(hull[i][0][0] for i in hull)
    while True:
        best, bi = 0.0, None
        for i, pts in hull.items():
            k = cur[i]
            if k + 1 < len(pts):
                dc = pts[k + 1][0] - pts[k][0]
                if used + dc <= budget:
                    gain = (pts[k][2] - pts[k + 1][2]) / max(dc, 1)
                    if gain > best:
                        best, bi = gain, i
        if bi is None:
            break
        k = cur[bi]
        used += hull[bi][k + 1][0] - hull[bi][k][0]
        cur[bi] = k + 1
    return {i: hull[i][cur[i]][1] for i in hull}


def exl3_rule(
    units: list, cost, allowed: dict, budget: int, fixed: int, base: dict,
    priority: dict, n_layers: int, top: dict | None = None,
) -> dict:
    """EXL3-style promotion rule on our width ladder."""
    lad = {u.id: [w for w in _ladder(allowed[u.id]) if w != "exact"] for u in units}
    for u in units:
        if base[u.id] not in lad[u.id]:
            lad[u.id] = [base[u.id]]
    cur = {u.id: lad[u.id].index(base[u.id]) for u in units}
    tops = {u.id: lad[u.id].index((top or {}).get(u.id, lad[u.id][-1])) for u in units}
    used = fixed + sum(cost(u.id, lad[u.id][cur[u.id]]) for u in units)
    if used > budget:
        raise ValueError(f"base assignment {used} exceeds the budget {budget}")
    for t in sorted({priority[u.role] for u in units}, reverse=True):
        tier = sorted([u for u in units if priority[u.role] == t],
                      key=lambda u: (min(u.layer, n_layers - 1 - u.layer), u.layer, u.id))
        while True:
            moved = False
            for u in tier:
                k = cur[u.id]
                if k >= tops[u.id]:
                    continue
                dc = cost(u.id, lad[u.id][k + 1]) - cost(u.id, lad[u.id][k])
                if used + dc <= budget:
                    cur[u.id] = k + 1
                    used += dc
                    moved = True
            if not moved:
                break
    return {u.id: lad[u.id][cur[u.id]] for u in units}


def uniform(units: list, allowed: dict, width: str) -> dict:
    out = {}
    for u in units:
        lad = _ladder(allowed[u.id])
        out[u.id] = width if width in lad else min(lad, key=lambda w: abs(ORDER.index(w) - ORDER.index(width)))
    return out


def predicted(D: dict, a: dict) -> float:
    """The plan's predicted damage; refuses any unit at a width without a row."""
    miss = [(u, w) for u, w in a.items() if w not in D[u]]
    if miss:
        raise ValueError(
            f"no damage row (never priced 0): {len(miss)} unit(s) at a width without a row, e.g. "
            + ", ".join(f"{u}@{w}" for u, w in miss[:5])
        )
    return float(sum(D[u][w] for u, w in a.items()))


def polish_assignment(
    units: list, allowed: dict[str, tuple[str, ...]], obj_cost: dict[str, dict[str, float]],
    pos_in: dict[str, int], budget_bytes: float, *, strict_cap: bool,
) -> tuple[dict[str, int], float, float]:
    """Exact local polish for a candidate knapsack assignment (single upgrades, all-width swaps, 1-down-multi-up)."""
    pos = dict(pos_in)
    cur_exact = sum(u.storage_bytes(allowed[u.uid][pos[u.uid]]) for u in units)

    def _greedy_fill_from(p_cur: dict[str, int], used_cur: float, *, skip_uid: str | None = None):
        p_out, used, dc_gain = dict(p_cur), used_cur, 0.0
        while (rem := budget_bytes - used) > 1e-6:
            best_up = None
            for u in units:
                if u.uid == skip_uid:
                    continue
                al, idx = allowed[u.uid], p_out[u.uid]
                if idx + 1 >= len(al):
                    continue
                w0 = al[idx]
                b0, c0 = u.storage_bytes(w0), obj_cost[u.uid][w0]
                for j in range(idx + 1, len(al)):
                    wj = al[j]
                    db = u.storage_bytes(wj) - b0
                    if db <= 0.0 or db > rem + 1e-9:
                        continue
                    gain = (c0 - obj_cost[u.uid][wj]) / db
                    if gain > 0.0:
                        cand = (gain, -db, u.uid, j, db, obj_cost[u.uid][wj] - c0)
                        if best_up is None or cand > best_up:
                            best_up = cand
            if best_up is None:
                break
            _, _, uid, nj, db, dc = best_up
            p_out[uid] = nj
            used += db
            dc_gain += dc
        return p_out, used, dc_gain

    pos, cur_exact, _ = _greedy_fill_from(pos, cur_exact)

    for _ in range(256):
        rem = budget_bytes - cur_exact
        downs: list[tuple[float, float, str, int]] = []
        ups: list[tuple[float, float, str, int]] = []
        for u in units:
            al, idx = allowed[u.uid], pos[u.uid]
            w0 = al[idx]
            b0, c0 = u.storage_bytes(w0), obj_cost[u.uid][w0]
            for j in range(idx):
                wj = al[j]
                db = u.storage_bytes(wj) - b0
                if db < -1e-9:
                    downs.append((db, obj_cost[u.uid][wj] - c0, u.uid, j))
            for j in range(idx + 1, len(al)):
                wj = al[j]
                db, dc = u.storage_bytes(wj) - b0, obj_cost[u.uid][wj] - c0
                if db > 1e-9 and dc < -1e-12:
                    ups.append((db, dc, u.uid, j))
        best_solo_down = max(
            ((-dc_d, -db_d, uid_d, idx_d, db_d) for db_d, dc_d, uid_d, idx_d in downs if dc_d < -1e-12),
            default=None,
        )
        if best_solo_down is not None:
            _, _, uid_d, idx_d, db_d = best_solo_down
            pos[uid_d] = idx_d
            pos, cur_exact, _ = _greedy_fill_from(pos, cur_exact + db_d)
            continue
        if not downs or not ups:
            break
        ups.sort(key=lambda t: t[0])
        best_swap = None
        for db_d, dc_d, uid_d, idx_d in downs:
            max_up_db = rem - db_d + 1e-9
            for db_u, dc_u, uid_u, idx_u in ups:
                if db_u > max_up_db:
                    break
                if uid_u != uid_d and (net_dc := dc_d + dc_u) < -1e-12:
                    cand = (-net_dc, -(db_d + db_u), uid_d, idx_d, uid_u, idx_u, db_d + db_u)
                    if best_swap is None or cand > best_swap:
                        best_swap = cand
        if best_swap is not None:
            _, _, uid_d, idx_d, uid_u, idx_u, net_db = best_swap
            pos[uid_d], pos[uid_u] = idx_d, idx_u
            pos, cur_exact, _ = _greedy_fill_from(pos, cur_exact + net_db)
            continue
        best_multi = None
        for db_d, dc_d, uid_d, idx_d in sorted(downs, key=lambda t: (t[1] / max(-t[0], 1.0), t[0]))[:12]:
            p_try = dict(pos)
            p_try[uid_d] = idx_d
            p_filled, used_f, dc_fill = _greedy_fill_from(p_try, cur_exact + db_d, skip_uid=uid_d)
            net_dc = dc_d + dc_fill
            if net_dc < -1e-12 and (best_multi is None or net_dc < best_multi[0]):
                best_multi = (net_dc, p_filled, used_f)
        if best_multi is not None:
            _, pos, cur_exact = best_multi
            continue
        break

    if not strict_cap and cur_exact < budget_bytes:
        gap_below, best_over = budget_bytes - cur_exact, None
        for u in units:
            al, idx = allowed[u.uid], pos[u.uid]
            if idx + 1 >= len(al):
                continue
            w0, w1 = al[idx], al[idx + 1]
            db = u.storage_bytes(w1) - u.storage_bytes(w0)
            over = db - gap_below
            if 0.0 < over < gap_below and (gain := (obj_cost[u.uid][w0] - obj_cost[u.uid][w1]) / db) > 0.0:
                cand = (-over, gain, u.uid, idx + 1, db)
                if best_over is None or cand > best_over:
                    best_over = cand
        if best_over is not None:
            _, _, uid, next_idx, db = best_over
            pos[uid] = next_idx
            cur_exact += db

    return pos, sum(obj_cost[u.uid][allowed[u.uid][pos[u.uid]]] for u in units), cur_exact


def solve_exact_dp_with_polish(
    units: list, allowed: dict[str, tuple[str, ...]], cost_fn, budget_bytes: float, *, strict_cap: bool,
) -> tuple[dict[str, int], float]:
    """High-resolution exact DP (>=100k quanta) + 1-byte exact greedy cross-check + multi-step local polish."""
    budget_int = int(math.floor(budget_bytes + 1e-6))
    byte_cost = {u.uid: {w: int(math.ceil(u.storage_bytes(w))) for w in allowed[u.uid]} for u in units}
    obj_cost = {u.uid: {w: float(cost_fn(u, w)) for w in allowed[u.uid]} for u in units}
    min_total = sum(byte_cost[u.uid][allowed[u.uid][0]] for u in units)
    max_total = sum(byte_cost[u.uid][allowed[u.uid][-1]] for u in units)

    candidates: list[dict[str, int]] = []
    if budget_int <= min_total:
        candidates.append({u.uid: 0 for u in units})
    elif budget_int >= max_total:
        candidates.append({
            u.uid: min(range(len(allowed[u.uid])), key=lambda j, uid=u.uid, al=allowed[u.uid]: (obj_cost[uid][al[j]], byte_cost[uid][al[j]]))
            for u in units
        })
    else:
        quantum = max(1, (budget_int - min_total) // 100_000)
        D_solve = {u.uid: {to_solve_w(w): obj_cost[u.uid][w] for w in allowed[u.uid]} for u in units}
        allowed_solve = {u.uid: [to_solve_w(w) for w in allowed[u.uid]] for u in units}
        cost_solve = lambda uid, sw: byte_cost[uid][from_solve_w(sw)]  # noqa: E731
        for asg in (
            dp(units, D_solve, cost_solve, allowed_solve, budget_int, fixed=0, quantum=quantum),
            greedy(units, D_solve, cost_solve, allowed_solve, budget_int, fixed=0),
        ):
            candidates.append({u.uid: allowed[u.uid].index(from_solve_w(asg[u.uid])) for u in units})

    best_res: tuple[float, float, dict[str, int]] | None = None
    for cand_pos in candidates:
        p_pol, tot_obj, used_b = polish_assignment(units, allowed, obj_cost, cand_pos, budget_bytes, strict_cap=strict_cap)
        if strict_cap and used_b > budget_bytes + 1e-6:
            continue
        if best_res is None or (tot_obj, used_b) < (best_res[0], best_res[1]):
            best_res = (tot_obj, used_b, p_pol)
    assert best_res is not None
    return best_res[2], best_res[1]


def validate_targeting_opts(
    opts: dict[str, Any], *, width_map: str | Path | None = None,
    require_context_for_vram: bool = False, check_sensitivity_exists: bool = False,
    error_cls: type[Exception] = ValueError,
) -> None:
    """Single source of truth for sizing/targeting flag exclusivity and numeric sanity across plan & quantize."""
    if sum(opts.get(k) is not None for k in ("vram_gib", "target_gb", "bpw", "bits")) > 1:
        raise error_cls("give at most one of --vram, --target-gb, --bpw, or --bits")
    if width_map is not None and any(opts.get(k) is not None for k in ("vram_gib", "target_gb", "bpw")):
        raise error_cls("--width-map cannot be combined with --vram, --target-gb, or --bpw")
    if require_context_for_vram:
        if opts.get("vram_gib") is not None and not opts.get("context_explicit"):
            raise error_cls(
                "--vram requires an explicit --context (e.g. --context 32k or --context 128k) so the converter knows "
                "how much GPU memory to leave for KV cache; run 'fitq plan --model ... --vram ...' to preview context options"
            )
        if opts.get("context_explicit") and opts.get("vram_gib") is None:
            raise error_cls(
                "--context only affects sizing when paired with --vram "
                "(use 'fitq plan --target-gb ... --context ...' to preview VRAM usage without changing model size)"
            )
    if opts.get("sensitivity") is not None and (opts.get("bits") is not None or width_map is not None):
        raise error_cls(
            "--sensitivity DIR runs sensitivity-guided mixed-width allocation and cannot be combined with fixed "
            "--bits or --width-map (target --vram / --target-gb / --bpw instead)"
        )
    if check_sensitivity_exists:
        if opts.get("alloc") == "sensitivity" and not opts.get("sensitivity"):
            raise error_cls("--alloc sensitivity requires --sensitivity DIR (path to measured KL damage tables)")
        if opts.get("sensitivity") and not Path(opts["sensitivity"]).exists():
            raise error_cls(f"--sensitivity {opts['sensitivity']}: path not found")
    for key, flag in (("vram_gib", "--vram"), ("target_gb", "--target-gb"), ("bpw", "--bpw")):
        if opts.get(key) is not None and opts[key] <= 0:
            raise error_cls(f"{flag} must be > 0, got {opts[key]}")
    vram_list = opts.get("vram_per_card")
    parallel = str(opts.get("parallel") or "tp").lower()
    if parallel not in ("tp", "pp"):
        raise error_cls(f"--parallel must be 'tp' or 'pp', got {parallel!r}")
    if vram_list is not None:
        if len(vram_list) < 1 or any(float(v) <= 0.0 for v in vram_list):
            raise error_cls(f"--vram entries must be > 0, got {vram_list!r}")
        if parallel == "tp" and mem.is_asymmetric_vram(vram_list):
            raise error_cls(
                f"asymmetric --vram {vram_list} requires --parallel pp "
                "(cannot use --parallel tp with heterogeneous card VRAM capacities)"
            )
        if int(opts.get("cards", len(vram_list))) != len(vram_list):
            raise error_cls(
                f"--cards {opts.get('cards')} does not match {len(vram_list)} entries in --vram {vram_list}"
            )
    for key, flag in (("cards", "--cards"), ("users", "--users")):
        if opts.get(key, 1) < 1:
            raise error_cls(f"{flag} must be >= 1, got {opts[key]}")
    mc = opts.get("max_codes")
    if mc is not None and (isinstance(mc, bool) or int(mc) < 1):
        raise error_cls(f"--max-codes must be >= 1, got {mc}")
    mec = opts.get("max_expert_codes_per_layer")
    if mec is not None and (isinstance(mec, bool) or int(mec) not in (0, 1, 2, 3)):
        raise error_cls(f"--max-expert-codes must be one of 0, 1, 2, 3, got {mec}")
    sens_mode = opts.get("sensitivity_mode")
    if sens_mode is not None and sens_mode not in SENSITIVITY_MODES:
        raise error_cls(f"--sensitivity-mode must be one of {SENSITIVITY_MODES}, got {sens_mode!r}")
    eff_fmt = str(opts.get("fmt") or "1.0")
    if opts.get("fast_conversion") and eff_fmt == "1.0":
        raise error_cls("--fast-conversion requires --format 2.0-dev (frozen FITQ 1.0 behavior is unchanged)")
    raw_mode = opts.get("alloc_mode") if (opts.get("alloc_mode_explicit") or eff_fmt == "1.0") else None
    raw_pdata = opts.get("personal_data")
    if raw_mode is not None or raw_pdata is not None:
        from fitq.budget.modes import resolve_alloc_mode
        mode_res = resolve_alloc_mode(
            raw_mode, raw_pdata, fitq_fmt=eff_fmt,
            max_expert_codes_per_layer=mec, error_cls=error_cls,
        )
        if (raw_pdata is not None or mode_res["alloc_mode"] == "personal-calibration") and (opts.get("bits") is not None or width_map is not None):
            raise error_cls(
                "--mode personal-calibration / --personal-data runs mixed-width allocation and cannot be combined "
                "with fixed --bits or --width-map (target --vram / --target-gb / --bpw instead)"
            )
    raw_smeth = opts.get("sensitivity_method")
    if raw_smeth is not None:
        from fitq.budget.fisher_stage import resolve_sensitivity_method
        resolve_sensitivity_method(raw_smeth, fitq_fmt=eff_fmt, error_cls=error_cls)
    probe_pair = opts.get("probe_pair")
    valid_pairs = PROBE_PAIRS_20 if eff_fmt == "2.0-dev" else PROBE_PAIRS
    if probe_pair is not None and probe_pair not in valid_pairs:
        raise error_cls(f"--probe-pair must be one of {tuple(valid_pairs)} for format {eff_fmt!r}, got {probe_pair!r}")
    from fitq.budget.inspect_model import valid_embedding_modes, valid_table_modes

    tbl_mode = opts.get("table")
    if tbl_mode is not None:
        v_tbl = valid_table_modes(eff_fmt)
        if tbl_mode not in v_tbl:
            raise error_cls(f"--table {tbl_mode!r} is not supported for --format {eff_fmt!r}; expected one of {v_tbl}")
    emb_mode = opts.get("embedding")
    if emb_mode is not None:
        v_emb = valid_embedding_modes(eff_fmt)
        if emb_mode not in v_emb:
            raise error_cls(f"--embedding {emb_mode!r} is not supported for --format {eff_fmt!r}; expected one of {v_emb}")


def enforce_prefer_speed_moe(prefer_speed: bool, is_moe: bool, *, error_cls: type[Exception] = ValueError) -> None:
    if prefer_speed and not is_moe:
        raise error_cls(
            "--prefer-speed is only supported on MoE models (on dense models every weight is read on every token, "
            "so active bytes read per token are fixed by the target size)"
        )


def enforce_lowbit_gate(needs_lowbit: bool, lowbit_params: int, allow_lowbit: bool, *, error_cls: type[Exception] = ValueError) -> None:
    if needs_lowbit and not allow_lowbit:
        raise error_cls(
            f"plan places {lowbit_params / 1e9:.2f}B weights at 2/2.5-bit (> {LOWBIT_GATE_WEIGHTS / 1e9:.1f}B gate); "
            f"pass --allow-lowbit explicitly or raise target size"
        )


def build_automap_kwargs(
    opts: dict[str, Any], *, bpw: float | None = None, uniform_bits: int | float | None = None,
    alloc: str | None = None, sensitivity_dir: str | Path | None = None,
    per_expert: bool | None = None, allow_lowbit: bool | None = None,
) -> dict[str, Any]:
    """Build canonical keyword arguments for ``automap.generate(...)`` from normalized targeting ``opts``."""
    eff_fmt = str(opts.get("fmt") or "1.0")
    kw: dict[str, Any] = {
        "bpw": opts["bpw"] if bpw is None else bpw,
        "target_gb": opts["target_gb"], "vram_gib": opts["vram_gib"], "cards": opts["cards"],
        "context_tokens": opts["context_tokens"], "users": opts["users"], "kv_dtype": opts["kv_dtype"],
        "reserve_gib": opts["reserve_gib"], "drafter": opts["drafter"],
        "include_vision_vram": opts["include_vision_vram"], "vision": opts["vision"], "mtp": opts["mtp"],
        "embedding": opts.get("embedding", "int8row"), "table": opts.get("table", rules.TABLE_DEFAULT),
        "prefer_speed": opts["prefer_speed"],
        "tp_safe": opts["tp_safe"], "alloc": opts["alloc"] if alloc is None else alloc,
        "rot_in_sharded_max": opts.get("rot_in_sharded_max", 128),
        "sensitivity_dir": opts["sensitivity"] if sensitivity_dir is None else sensitivity_dir,
        "model_settings": opts["model_settings"], "quality": opts["quality"],
        "allow_lowbit": (
            True
            if eff_fmt == "2.0-dev"
            else (bool(opts.get("allow_lowbit", False)) if allow_lowbit is None else bool(allow_lowbit))
        ),
    }
    if uniform_bits is not None:
        kw["uniform_bits"] = uniform_bits
    if per_expert is not None:
        kw["per_expert"] = per_expert
    if opts.get("role_widths"):
        kw["role_widths"] = opts["role_widths"]
    if opts.get("vram_per_card") is not None:
        kw["vram_per_card"] = list(opts["vram_per_card"])
    if opts.get("parallel") and str(opts["parallel"]).lower() != "tp":
        kw["parallel"] = str(opts["parallel"]).lower()
    if opts.get("dense_chaos_debias"):
        kw["debias_dense"] = True
    if opts.get("depth_rebalance_beta") is not None:
        kw["depth_rebalance_beta"] = float(opts["depth_rebalance_beta"])
    if opts.get("fmt") and str(opts["fmt"]) != "1.0":
        kw["fmt"] = str(opts["fmt"])
    if opts.get("max_codes") is not None:
        kw["max_codes"] = int(opts["max_codes"])
    if opts.get("max_expert_codes_per_layer") is not None:
        kw["max_expert_codes_per_layer"] = int(opts["max_expert_codes_per_layer"])
    if opts.get("alloc_mode") is not None:
        kw["alloc_mode"] = str(opts["alloc_mode"])
    if opts.get("expert_safe_floor"):
        kw["expert_safe_floor"] = True
    if opts.get("personal_sensitivity_dir") is not None:
        kw["personal_sensitivity_dir"] = Path(opts["personal_sensitivity_dir"])
    return kw


def resolve_targeting_budget(
    *, info: dict[str, Any], solve_units: list, bpw: float | None, target_gb: float | None,
    vram_gib: float | None, cards: int, context_tokens: int, users: int, kv_dtype: str,
    reserve_gib: float, drafter: str | float | None, include_vision_vram: bool,
    is_moe: bool, n_layers: int, prefer_speed: bool, alloc: str, allow_lowbit: bool,
    mapped_params: int, kept_total_params: int, trunk_scale_total: float,
    fixed_disk_bytes: float, fixed_text_bytes: float, replicated_text_bytes: float,
    vis_disk_bytes: float, vis_vram_bytes: float, min_solve_storage: float, max_solve_storage: float,
    lm_head_plain8_bytes: float, head_in_dp: bool, allowed_fn, error_cls: type[Exception] = ValueError,
    vram_per_card: list[float] | None = None, parallel: str = "tp", embed_bytes: float = 0.0,
    fixed_target_bytes: float | None = None, host_table_bytes: float = 0.0, kept_gpu_params: int | None = None,
) -> dict[str, Any]:
    """Resolve byte budget (``bpw`` / ``target_gb`` / ``vram_gib``) and apply progressive floor relaxation."""
    vram_budget_info: dict | None = None
    target_gb_val: float | None = None
    head_nom = lm_head_plain8_bytes if head_in_dp else 0.0
    target_base = fixed_disk_bytes if fixed_target_bytes is None else float(fixed_target_bytes)
    gpu_params = kept_total_params if kept_gpu_params is None else int(kept_gpu_params)
    has_host_tables = float(host_table_bytes) > 0.0

    def _bpw_from_bytes(sb: float) -> float:
        return round(max(2.0, min(8.0, (sb - head_nom - trunk_scale_total) * 8.0 / float(mapped_params))), 4)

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
                raise error_cls(
                    f"--target-gb {target_gb_val:g} is below the 2-bit floor for {gpu_params / 1e9:.2f}B kept GPU params "
                    f"(need >= {min_total_storage / float(mem.GB):.2f} GB GPU weights; host tables +{host_table_bytes / float(mem.GB):.2f} GB)"
                )
            raise error_cls(
                f"--target-gb {target_gb_val:g} is below the 2-bit floor for {kept_total_params / 1e9:.2f}B kept params "
                f"(need >= {min_total_storage / float(mem.GB):.2f} GB)"
            )
        if target_total_bytes > max_total_storage + 1e-6:
            if has_host_tables:
                raise error_cls(
                    f"--target-gb {target_gb_val:g} exceeds the 8-bit ceiling for {gpu_params / 1e9:.2f}B kept GPU params "
                    f"(max <= {max_total_storage / float(mem.GB):.2f} GB GPU weights; host tables +{host_table_bytes / float(mem.GB):.2f} GB)"
                )
            raise error_cls(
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
                raise error_cls(
                    f"--vram {v_spec} GiB (PP) cannot fit {gpu_params / 1e9:.2f}B model + "
                    f"{context_tokens} ctx x {users} users ({kv_dtype} KV = {vram_budget_info['kv_gib_total']:.2f} GiB total); "
                    f"minimum 2-bit text weights need {min_text_vram / float(mem.GIB):.2f} GiB across stages "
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
                raise error_cls(
                    f"--vram {vram_gib:g} GiB x {cards} cannot fit {gpu_params / 1e9:.2f}B model + "
                    f"{context_tokens} ctx x {users} users ({kv_dtype} KV = {vram_budget_info['kv_gib_per_card']:.2f} GiB/card); "
                    f"even 2-bit needs >= {need_gib:.2f} GiB/card"
                )
            target_solve_bytes = min(max_solve_storage, avail_text_bytes - fixed_text_bytes)
            target_bpw, strict_cap = _bpw_from_bytes(target_solve_bytes), True

    def _allowed_map(cap: int, fr: int, efr: int, *, min_3bit_fallback: dict | None = None) -> dict[str, tuple[str, ...]]:
        out = {
            u.uid: allowed_fn(u, is_moe, prefer_speed, cap, n_layers=n_layers, alloc=alloc, floor_relax=fr, end_floor_relax=efr)
            for u in solve_units
        }
        if min_3bit_fallback is not None:
            return {u.uid: tuple(w for w in out[u.uid] if WIDTH_BITS[w] >= 3.0 - 1e-9) or min_3bit_fallback[u.uid] for u in solve_units}
        return out

    floor_relax = end_floor_relax = cap_level = 0
    max_mid_before_end = 2 if is_moe else 1
    max_mid_total = (len(rules.MOE_ATTN_SHARED_FLOOR_LADDER) if is_moe else len(rules.DENSE_ATTN_FLOOR_LADDER)) - 1
    while sum(u.storage_bytes(_allowed_map(cap_level, floor_relax, end_floor_relax)[u.uid][0]) for u in solve_units) > target_solve_bytes + 1e-6:
        if floor_relax < max_mid_before_end:
            floor_relax += 1
        elif end_floor_relax < len(rules.END_LAYER_SOFT_FLOOR_LADDER) - 1:
            end_floor_relax += 1
        elif floor_relax < max_mid_total:
            floor_relax += 1
        else:
            break
    while cap_level < 1 and sum(u.storage_bytes(_allowed_map(cap_level, floor_relax, end_floor_relax)[u.uid][-1]) for u in solve_units) < target_solve_bytes - 1e-6:
        cap_level += 1
    allowed = _allowed_map(cap_level, floor_relax, end_floor_relax)
    if not allow_lowbit:
        al_no_lb = _allowed_map(cap_level, floor_relax, end_floor_relax, min_3bit_fallback=allowed)
        if sum(u.storage_bytes(al_no_lb[u.uid][0]) for u in solve_units) <= target_solve_bytes + 1e-6:
            allowed = al_no_lb
        else:
            fr_try, efr_try = floor_relax, end_floor_relax
            max_end_3bit = next((i for i, w in enumerate(rules.END_LAYER_SOFT_FLOOR_LADDER) if WIDTH_BITS[w] <= 3.0 + 1e-9),
                                len(rules.END_LAYER_SOFT_FLOOR_LADDER) - 1)
            while True:
                al_relaxed = _allowed_map(cap_level, fr_try, efr_try, min_3bit_fallback=allowed)
                if sum(u.storage_bytes(al_relaxed[u.uid][0]) for u in solve_units) <= target_solve_bytes + 1e-6:
                    floor_relax, end_floor_relax, allowed = fr_try, efr_try, al_relaxed
                    break
                if fr_try < max_mid_before_end:
                    fr_try += 1
                elif efr_try < max_end_3bit:
                    efr_try += 1
                else:
                    break

    return {
        "target_bpw": target_bpw, "target_solve_bytes": target_solve_bytes, "strict_cap": strict_cap,
        "target_gb_val": target_gb_val, "vram_budget_info": vram_budget_info, "allowed": allowed,
        "cap_level": cap_level, "floor_relax": floor_relax, "end_floor_relax": end_floor_relax,
    }


def build_pp_serving_vram(
    *,
    serving_vram: dict[str, Any],
    vram_per_card: list[float],
    n_layers: int,
    layer_weights_bytes: list[float],
    embed_bytes: float,
    lm_head_bytes: float,
    vision_vram_bytes: float,
    include_vision_vram: bool,
    kv_spec: dict,
    context_tokens: int,
    users: int,
    kv_dtype: str,
    reserve_gib: float,
    drafter: str | float | None,
    hidden_size: int,
) -> dict[str, Any]:
    """Enrich a ``serving_vram`` dict with exact minimax Pipeline-Parallel stage assignments."""
    dr_gib = mem.drafter_footprint_gib(drafter, users=users, hidden_size=hidden_size)
    pp = mem.plan_pp_stages(
        vram_per_card=vram_per_card,
        n_layers=n_layers,
        layer_weights_gib=[float(b) / float(mem.GIB) for b in layer_weights_bytes],
        embed_gib=float(embed_bytes) / float(mem.GIB),
        vision_vram_gib=(float(vision_vram_bytes) / float(mem.GIB)) if include_vision_vram else 0.0,
        lm_head_gib=float(lm_head_bytes) / float(mem.GIB),
        drafter_gib=dr_gib,
        kv_spec=kv_spec,
        context_tokens=context_tokens,
        users=users,
        kv_dtype=kv_dtype,
        reserve_gib=reserve_gib,
    )
    out = dict(serving_vram)
    out.update({
        "parallel": "pp",
        "vram_per_card_gib": pp["vram_per_card_gib"],
        "pp_stages": pp["stages"],
        "pp_layer_partition": pp["pp_layer_partition"],
        "vllm_pp_layer_partition": pp["vllm_pp_layer_partition"],
        "peak_utilization": pp["peak_utilization"],
        "min_headroom_gib": pp["min_headroom_gib"],
        "total_all_cards_gib": pp["total_all_cards_gib"],
        "fits": pp["fits"],
    })
    return out
