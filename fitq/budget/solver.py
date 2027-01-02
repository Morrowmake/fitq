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
from fitq.budget.rules import WIDTH_BITS, WIDTH_ORDER
from fitq.format.codes import CODES_20

# Width ladder ordering from narrowest to exact (matches fitq.budget.rules.FITQ20_LADDER)
ORDER: list[str] = [*WIDTH_ORDER, "exact"]
_ORDER_BITS: dict[str, float] = {**WIDTH_BITS, "exact": 16.0}


def to_solve_w(width: str) -> str:
    return width


def from_solve_w(sw: str) -> str:
    return sw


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
    g = np.empty_like(f)
    cand = np.empty_like(f)
    better = np.empty(M + 1, dtype=bool)
    # Exclusive upper bound on reachable costs. Only cost zero starts finite.
    stop = 1
    for k, i in enumerate(ids):
        ws = _ladder(allowed[i])
        opts.append(ws)
        g.fill(INF)
        next_stop = stop
        for j, w in enumerate(ws):
            q = -(-(cost(i, w) - base[i]) // quantum)
            n = min(stop, M + 1 - q)
            if n <= 0:
                continue
            next_stop = max(next_stop, q + n)
            view = g[q:q + n]
            np.add(f[:n], D[i][w], out=cand[:n])
            # Strict comparison preserves the first width in ladder order on ties.
            np.less(cand[:n], view, out=better[:n])
            np.copyto(view, cand[:n], where=better[:n])
            np.copyto(choice[k, q:q + n], j, where=better[:n])
        stop = next_stop
        f, g = g, f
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
    if best_res is None:
        raise ValueError(
            f"no feasible assignment within strict budget {budget_bytes:.0f} bytes "
            f"(minimum allowed storage is {min_total} bytes)"
        )
    return best_res[2], best_res[1]


def validate_target_values(
    bpw: float | None, target_gb: float | None, *, error_cls: type[Exception] = ValueError,
) -> None:
    """Apply the same numeric limits in CLI preflight and direct allocator calls."""
    if bpw is not None and (isinstance(bpw, bool) or not (0.5 <= float(bpw) <= 8.0)):
        raise error_cls(f"--bpw {bpw}: must be a finite number in [0.5, 8.0]")
    if target_gb is not None and (
        isinstance(target_gb, bool) or not math.isfinite(float(target_gb)) or float(target_gb) <= 0.0
    ):
        raise error_cls(f"--size {target_gb}: must be a finite positive number")


def validate_targeting_opts(
    opts: dict[str, Any], *, width_map: str | Path | None = None,
    check_sensitivity_exists: bool = False,
    error_cls: type[Exception] = ValueError,
) -> None:
    """Single source of truth for sizing/targeting flag exclusivity and numeric sanity across plan & convert."""
    if sum(opts.get(k) is not None for k in ("target_gb", "bpw", "bits")) > 1:
        raise error_cls("give at most one of --size, --bpw, or --bits")
    if width_map is not None and any(opts.get(k) is not None for k in ("target_gb", "bpw")):
        raise error_cls("--width-map cannot be combined with --size or --bpw")
    if opts.get("sensitivity") is not None and (opts.get("bits") is not None or width_map is not None):
        raise error_cls(
            "--sensitivity DIR runs sensitivity-guided mixed-width allocation and cannot be combined with fixed "
            "--bits or --width-map (target --size or --bpw instead)"
        )
    if check_sensitivity_exists:
        if opts.get("sensitivity") and not Path(opts["sensitivity"]).exists():
            from fitq.stats_repo import is_hf_stats_repo_spec

            if not is_hf_stats_repo_spec(opts["sensitivity"]):
                raise error_cls(f"--sensitivity {opts['sensitivity']}: path not found")
    validate_target_values(opts.get("bpw"), opts.get("target_gb"), error_cls=error_cls)
    mec = opts.get("max_expert_codes_per_layer")
    if mec is not None and (isinstance(mec, bool) or int(mec) not in (0, 1, 2, 3)):
        raise error_cls(f"--max-expert-codes must be one of 0, 1, 2, 3, got {mec}")
    raw_pdata = opts.get("personalize")
    if raw_pdata is not None:
        from fitq.budget.modes import resolve_alloc_mode
        resolve_alloc_mode(
            raw_pdata,
            max_expert_codes_per_layer=mec, error_cls=error_cls,
        )
        if opts.get("bits") is not None or width_map is not None:
            raise error_cls(
                "--personalize runs mixed-width allocation and cannot be combined "
                "with fixed --bits or --width-map (target --size or --bpw instead)"
            )
    raw_smeth = opts.get("sensitivity_method")
    if raw_smeth is not None:
        from fitq.budget.fisher_stage import resolve_sensitivity_method
        resolve_sensitivity_method(raw_smeth, error_cls=error_cls)
    from fitq.budget.inspect_model import (
        VALID_MTP, VALID_VISION, normalize_drafter_mode, normalize_embedding_mode,
        normalize_table_mode, normalize_vision_mode, validate_drafter_experts_mode,
        valid_embedding_modes, valid_table_modes,
    )

    tbl_mode = normalize_table_mode(opts.get("table"))
    if tbl_mode is not None:
        v_tbl = valid_table_modes("2.0")
        if tbl_mode not in v_tbl:
            raise error_cls(f"--table {opts.get('table')!r} is not supported in FITQ 2.0; expected exact | int8 | fq2..fq6")
    emb_mode = normalize_embedding_mode(opts.get("embedding"))
    v_emb = valid_embedding_modes("2.0")
    if emb_mode not in v_emb:
        raise error_cls(f"--embedding {opts.get('embedding')!r} is not supported in FITQ 2.0; expected exact | int8 | fq2..fq6")
    vis_mode = normalize_vision_mode(opts.get("vision"))
    if vis_mode not in (*VALID_VISION, "int8row"):
        raise error_cls(f"--vision {opts.get('vision')!r} is not supported in FITQ 2.0; expected fq6 | fq5 | fq4 | int8 | exact | omit")
    dft_raw = opts.get("drafter") if opts.get("drafter") is not None else opts.get("mtp")
    dft_mode = normalize_drafter_mode(dft_raw)
    if dft_mode not in VALID_MTP:
        raise error_cls(f"--drafter {dft_raw!r} is not supported in FITQ 2.0; expected fq6 | fq5 | fq4 | int8 | exact | omit")
    dft_exp_raw = opts.get("drafter_experts") if opts.get("drafter_experts") is not None else opts.get("mtp_experts")
    validate_drafter_experts_mode(dft_exp_raw, dft_mode, error_cls=error_cls)


def build_automap_kwargs(
    opts: dict[str, Any], *, bpw: float | None = None, uniform_bits: int | float | None = None,
    alloc: str | None = None, sensitivity_dir: str | Path | None = None,
    per_expert: bool | None = None,
    n_gpus: int | None = None,
    fused_hout: bool | None = None,
    fast_conversion: bool | None = None,
    calib_rows: int | None = None,
    gpu_free_vram_bytes: int | None = None,
    unified_memory: bool | None = None,
    itemsize: int | None = None,
) -> dict[str, Any]:
    """Build canonical keyword arguments for ``automap.generate(...)`` from normalized targeting ``opts``."""
    kw: dict[str, Any] = {
        "bpw": opts["bpw"] if bpw is None else bpw,
        "target_gb": opts["target_gb"],
        "vision": opts.get("vision", rules.VISION_DEFAULT),
        "mtp": opts.get("drafter", opts.get("mtp", "keep")),
        "embedding": opts.get("embedding", rules.EMBEDDING_DEFAULT),
        "table": opts.get("table"),
        "tp_safe": opts["tp_safe"], "alloc": opts.get("alloc", "fast") if alloc is None else alloc,
        "rot_in_sharded_max": opts.get("rot_in_sharded_max", 128),
        "sensitivity_dir": opts["sensitivity"] if sensitivity_dir is None else sensitivity_dir,
        "model_settings": opts["model_settings"],
        "fmt": "2.0",
    }
    eff_dft_exp = opts.get("drafter_experts") if opts.get("drafter_experts") is not None else opts.get("mtp_experts")
    if eff_dft_exp is not None:
        kw["drafter_experts"] = eff_dft_exp
    if uniform_bits is not None:
        kw["uniform_bits"] = uniform_bits
    if per_expert is not None:
        kw["per_expert"] = per_expert
    if opts.get("role_widths"):
        kw["role_widths"] = opts["role_widths"]
    if opts.get("depth_rebalance_beta") is not None:
        kw["depth_rebalance_beta"] = float(opts["depth_rebalance_beta"])
    if opts.get("max_expert_codes_per_layer") is not None:
        kw["max_expert_codes_per_layer"] = int(opts["max_expert_codes_per_layer"])
    if opts.get("expert_safe_floor"):
        kw["expert_safe_floor"] = True
    if opts.get("personal_sensitivity_dir") is not None:
        kw["personal_sensitivity_dir"] = Path(opts["personal_sensitivity_dir"])
    eff_n_gpus = n_gpus if n_gpus is not None else opts.get("n_gpus")
    if eff_n_gpus is not None:
        kw["n_gpus"] = max(1, int(eff_n_gpus))
    eff_fused = fused_hout if fused_hout is not None else opts.get("fused_hout")
    if eff_fused is not None:
        kw["fused_hout"] = bool(eff_fused)
    eff_fast = fast_conversion if fast_conversion is not None else opts.get("fast_conversion")
    if eff_fast:
        kw["fast_conversion"] = True
    eff_calib_rows = calib_rows if calib_rows is not None else opts.get("calib_rows")
    if eff_calib_rows is not None:
        kw["calib_rows"] = int(eff_calib_rows)
    eff_free_vram = gpu_free_vram_bytes if gpu_free_vram_bytes is not None else opts.get("gpu_free_vram_bytes")
    if eff_free_vram is not None and int(eff_free_vram) > 0:
        kw["gpu_free_vram_bytes"] = int(eff_free_vram)
    eff_unified = unified_memory if unified_memory is not None else opts.get("unified_memory")
    if eff_unified:
        kw["unified_memory"] = True
    eff_itemsize = itemsize if itemsize is not None else opts.get("itemsize")
    if eff_itemsize is not None:
        kw["itemsize"] = int(eff_itemsize)
    if opts.get("clean_dead_plan") is not None:   # --clean-dead: kept expert widths (plan or its file) and target
        kw["clean_dead_plan"] = opts["clean_dead_plan"]
        kw["clean_dead_mode"] = str(opts.get("clean_dead") or opts.get("clean_dead_mode") or "zero")
        if opts.get("clean_dead_min_tokens") is not None:
            kw["clean_dead_min_tokens"] = int(opts["clean_dead_min_tokens"])
        if opts.get("clean_dead_epsilon") is not None:
            kw["clean_dead_epsilon"] = float(opts["clean_dead_epsilon"])
        if opts.get("clean_dead_weight_limit") is not None:
            kw["clean_dead_weight_limit"] = opts["clean_dead_weight_limit"]
    return kw
