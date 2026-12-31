# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Per-expert mixed-width Lagrangian / branch-and-bound solver and log-linear damage interpolation."""
from __future__ import annotations

import math

import numpy as np


def wnum(w: str) -> float:
    """Return a width string's bits (accepts numeric strings, ``plain8``/``8``, and ``fq0p5..fq6``)."""
    s = str(w).strip()
    if s in ("plain8", "8"):
        return 8.0
    if s.startswith("fq"):
        return float(s[2:].replace("p", "."))
    return float(s)


def solve(errs: np.ndarray, ws: np.ndarray, budget: float) -> np.ndarray:
    """Return per-expert code index (``ws`` ascending) minimising ``sum_e errs[e, x_e]`` with ``sum_e ws[x_e] <= budget``.

    Uses Lagrange bisection followed by greedy single-step fill on remaining budget so reachable budgets are met exactly.
    """
    if ws[0] * errs.shape[0] > budget + 1e-9:
        raise ValueError(f"per_expert solve: infeasible budget {budget:.6g} < min {ws[0] * errs.shape[0]:.6g}")
    pick = lambda lam: (errs + lam * ws[None, :]).argmin(1)
    spend = lambda x: float(ws[x].sum())
    lo, hi = 0.0, 1.0
    for _ in range(120):
        if spend(pick(hi)) <= budget:
            break
        hi *= 4.0
    else:
        if spend(pick(hi)) > budget + 1e-9:
            raise ValueError(f"per_expert solve: Lagrange upper bound did not meet budget {budget:.6g}")
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        lo, hi = (mid, hi) if spend(pick(mid)) > budget else (lo, mid)
    x = pick(hi)
    rows = np.arange(len(x))
    while True:
        left = budget - spend(x)
        up = x < len(ws) - 1
        cost = np.where(up, ws[np.minimum(x + 1, len(ws) - 1)] - ws[x], np.inf)
        ok = up & (cost <= left + 1e-9)
        if not ok.any():
            return x
        gain = np.where(ok, (errs[rows, x] - errs[rows, np.minimum(x + 1, len(ws) - 1)]) / cost, -np.inf)
        x[int(gain.argmax())] += 1


def _solve_capped_rank1(
    w_vec: np.ndarray,
    m_vec: np.ndarray,
    errs: np.ndarray,
    ws: np.ndarray,
    budget: float,
    max_codes: int,
) -> np.ndarray | None:
    """Exact branch-and-bound ``solve_capped`` for rank-1 error tables ``errs = w_vec[:, None] * m_vec[None, :]``.

    Uses exact Lagrangian dual lower bounds evaluated via O(max_codes) binary searches on sorted weights
    to prune dominated subsets without approximation, calling ``solve()`` only on unpruned candidates.
    """
    from bisect import bisect_right
    from itertools import combinations

    n_exp = int(errs.shape[0])
    n_k = int(len(ws))
    rows = np.arange(n_exp)

    x_uncap = solve(errs, ws, budget)
    used_uncap = np.unique(x_uncap)
    if len(used_uncap) <= max_codes:
        return x_uncap

    w_sorted = np.sort(w_vec)
    w_list = w_sorted.tolist()
    pref_list = np.concatenate(([0.0], np.cumsum(w_sorted))).tolist()
    ws_list = ws.tolist()
    m_list = m_vec.tolist()
    w_max = float(w_list[-1]) if n_exp else 0.0

    best: tuple[float, np.ndarray] | None = None
    counts = np.bincount(x_uncap, minlength=n_k)
    seed_sub = np.sort(np.argsort(-counts)[:max_codes])
    if ws[seed_sub[0]] * n_exp <= budget + 1e-9 and (max_codes == 1 or ws[seed_sub[-1]] * n_exp >= budget - 1e-9):
        x_seed = seed_sub[solve(errs[:, seed_sub], ws[seed_sub], budget)]
        best = (float(errs[rows, x_seed].sum()), x_seed)

    def _dual_lb(sub_tuple: tuple[int, ...], cutoff: float) -> float:
        hw: list[float] = []
        hm: list[float] = []
        for c in sub_tuple:
            wc = ws_list[c]
            mc = m_list[c]
            if hw and mc >= hm[-1]:
                continue
            while len(hw) >= 2:
                s_prev = (hm[-2] - hm[-1]) / (hw[-1] - hw[-2])
                s_next = (hm[-1] - mc) / (wc - hw[-1])
                if s_prev <= s_next + 1e-15:
                    hw.pop()
                    hm.pop()
                else:
                    break
            hw.append(wc)
            hm.append(mc)
        h = len(hw)
        if h == 1:
            return pref_list[n_exp] * hm[0]
        slopes = [(hm[t] - hm[t + 1]) / (hw[t + 1] - hw[t]) for t in range(h - 1)]

        def _eval(lam: float) -> tuple[float, float]:
            prev_k = 0
            sp = 0.0
            er = 0.0
            for t in range(h - 1):
                k = bisect_right(w_list, lam / slopes[t])
                if k > prev_k:
                    sp += (k - prev_k) * hw[t]
                    er += (pref_list[k] - pref_list[prev_k]) * hm[t]
                    prev_k = k
            if n_exp > prev_k:
                sp += (n_exp - prev_k) * hw[h - 1]
                er += (pref_list[n_exp] - pref_list[prev_k]) * hm[h - 1]
            return sp, er

        sp0, er0 = _eval(0.0)
        if sp0 <= budget:
            return er0

        lo = 0.0
        hi = max(1e-12, w_max * slopes[0] * 1.000001)
        if hi <= 0.0:
            hi = 1.0
        sp_hi, er_hi = _eval(hi)
        for _ in range(60):
            if sp_hi <= budget:
                break
            hi *= 4.0
            sp_hi, er_hi = _eval(hi)
        best_lb = er_hi + hi * (sp_hi - budget)
        for _ in range(52):
            # The running maximum cannot fall back below the pruning threshold.
            if best_lb > cutoff:
                break
            mid = 0.5 * (lo + hi)
            if mid == lo or mid == hi:
                break
            sp_m, er_m = _eval(mid)
            lb_m = er_m + mid * (sp_m - budget)
            if lb_m > best_lb:
                best_lb = lb_m
            if sp_m > budget:
                lo = mid
            else:
                hi = mid
        return best_lb

    for sub_t in combinations(range(n_k), max_codes):
        if ws_list[sub_t[0]] * n_exp > budget + 1e-9:
            continue
        if max_codes > 1 and ws_list[sub_t[-1]] * n_exp < budget - 1e-9:
            continue
        if best is not None:
            cutoff = best[0] * (1.0 + 1e-11) + 1e-12
            if _dual_lb(sub_t, cutoff) > cutoff:
                continue
        sub = np.array(sub_t)
        x = sub[solve(errs[:, sub], ws[sub], budget)]
        e = float(errs[rows, x].sum())
        if best is None or e < best[0]:
            best = (e, x)
    return best[1] if best is not None else None


def solve_capped(errs: np.ndarray, ws: np.ndarray, budget: float, max_codes: int | None) -> np.ndarray:
    """``solve()`` with at most ``max_codes`` distinct codes in the unit (``None`` = no cap)."""
    if not max_codes or max_codes >= len(ws):
        return solve(errs, ws, budget)
    if errs.ndim == 2 and errs.shape[0] > 0 and errs.shape[1] == len(ws) and np.all(np.diff(ws) > 0):
        col_sums = errs.sum(axis=0)
        c_ref = int(np.argmax(col_sums))
        if col_sums[c_ref] > 0.0:
            w_vec = errs[:, c_ref]
            w_sum = float(w_vec.sum())
            if w_sum > 0.0 and float(w_vec.min()) >= 0.0:
                m_vec = col_sums / w_sum
                max_err = float(errs.max())
                if float(m_vec.min()) >= 0.0 and np.allclose(
                    errs, w_vec[:, None] * m_vec[None, :], rtol=1e-11, atol=1e-12 * max(1.0, max_err)
                ):
                    res = _solve_capped_rank1(w_vec, m_vec, errs, ws, budget, int(max_codes))
                    if res is not None:
                        return res
    from itertools import combinations
    rows, best = np.arange(errs.shape[0]), None
    for sub in combinations(range(len(ws)), max_codes):
        sub = np.array(sub)
        if ws[sub[0]] * errs.shape[0] > budget + 1e-9:
            continue
        if max_codes > 1 and ws[sub[-1]] * errs.shape[0] < budget - 1e-9:
            continue
        x = sub[solve(errs[:, sub], ws[sub], budget)]
        e = float(errs[rows, x].sum())
        if best is None or e < best[0]:
            best = (e, x)
    if best is None:
        return solve(errs, ws, budget)
    return best[1]


def w_equiv(Sx: float, Su: np.ndarray, ws: np.ndarray) -> float:
    """Uniform width whose summed weight equals ``Sx`` (log S linear in width; past the ends: end segment)."""
    lS, t = np.log(Su), math.log(Sx)
    for i in range(len(ws) - 1):
        if lS[i] >= t >= lS[i + 1]:
            return float(ws[i] + (ws[i + 1] - ws[i]) * (lS[i] - t) / (lS[i] - lS[i + 1]))
    i = 0 if t > lS[0] else len(ws) - 2
    return float(ws[i] + (ws[i + 1] - ws[i]) * (lS[i] - t) / (lS[i] - lS[i + 1]))


def d_at(row: dict, w: float, above: bool = False) -> float:
    """Unit damage at fractional width ``w``: log D linear in width across FITQ 2.0 table widths."""
    pts_map: dict[float, float] = {}
    max_w = 8.0 if above else 4.0
    for k, v in row.items():
        if not (isinstance(v, (int, float)) and v > 0):
            continue
        try:
            xk = wnum(k)
        except (TypeError, ValueError):
            continue
        if xk <= max_w + 1e-9:
            pts_map[xk] = float(v)
    if not pts_map:
        return 0.0
    pts = sorted(pts_map.items())
    xs = [p[0] for p in pts]
    if w <= xs[0]:
        return pts[0][1]
    if w >= xs[-1]:
        if not above or w == xs[-1] or len(pts) < 2:
            return pts[-1][1]
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        return math.exp(math.log(y1) + (math.log(y1) - math.log(y0)) * (w - x1) / (x1 - x0))
    i = max(j for j in range(len(xs)) if xs[j] <= w)
    (x0, y0), (x1, y1) = pts[i], pts[i + 1]
    return math.exp(math.log(y0) + (math.log(y1) - math.log(y0)) * (w - x0) / (x1 - x0))
