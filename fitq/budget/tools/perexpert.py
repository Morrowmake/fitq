# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Per-expert widths inside a routed-expert unit.

An option "pe<m>" of a routed-expert unit (one layer, gate_up or down) stores its experts at the campaign's codes with
mean width m (the same bytes as uniform m), each expert's code chosen to minimise sum_e err_e(code) (n_e / mean n)^
(beta - 1): err_e = tr(dW R_e dW^T), the converter's per-expert weighted error, n_e its routed tokens. Damage: the
unit's uniform curve D(w) at w = m + dw, dw = the uniform width whose summed weight equals the allocation's, minus m,
measured per code at the campaign's depth points and linear in layer between them (flat outside). Measured check
(scan text, single layers at mean 3.0): L12 0.758, L31 0.612, L39 0.558, L46 0.411 of the uniform 3-bit damage; beta
1.4 predicts them within [0.85, 1.15] (fitted at L39, held out at L12 / L31 / L46).

Per layer, the experts' codes come from one conversion's work dir covering every layer (its own code's err and n per
expert; other codes' err = that err x the nearest depth point's summed-error ratio between the codes). Reads: an
expert is read at n users with chance 1 - (1 - f_e)^n, f_e = top-k x its share of routed tokens, so the option's read
and time are the codes' read-weighted mix (one grouped launch per code; launch costs are outside the potential ruler).

model.per_expert = {"stats": an_extract.py output (codes x depth points), "layers": an_extract_file.py output (every
layer, one file's codes), "beta": 1.4, "means": ["2.5", "3", "3.5"], "topk": 10, "max_codes": null | k (at most k
codes in a unit: each extra code is one more grouped launch, see solve_capped)}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CODE_W = {"t2": "2", "t2p5": "2.5", "t3": "3", "t3p5": "3.5", "t4": "4", "t5": "5", "t6": "6p"}
WIDE = ("t5", "t6")   # codes above 4: used when stats/wide_codes hold them at every depth point (spec "wide": true)
PREFIX = "pe"
MIN_WIDTH_ALIAS = {"t2": "2", "t2p5": "2.5", "t3": "3", "t3p5": "3.5", "t4": "4", "t5": "5", "t6": "6p"}
VALID_COMBINE = ("weighted_mean", "max", "blend", "pnorm")


def wnum(w: str) -> float:
    """a width string's bits (accepts numeric strings, 6p, plain8, t2..t6, fq0p5..fq6)"""
    s = str(w).strip()
    if s in ("6p", "t6", "fq6"):
        return 6.0
    if s in ("plain8", "8"):
        return 8.0
    if s.startswith("fq"):
        return float(s[2:].replace("p", "."))
    if s.startswith("t") and len(s) >= 2 and s[1].isdigit():
        return float(s[1:].replace("p", "."))
    return float(s)


def auto_min_width(target_mean: float) -> str:
    """Automatic per-expert minimum width floor: snap_to_code(target_mean - 0.75), clamped to [t2, t3]:
      >= 3.55 bpw -> '3'   (t3)
      3.05..3.54  -> '2.5' (t2p5)
      < 3.05 bpw  -> '2'   (t2)"""
    v = float(target_mean) - 0.75
    if v >= 2.80 - 1e-9:
        return "3"
    if v >= 2.30 - 1e-9:
        return "2.5"
    return "2"


def _norm_min_width(raw) -> str | None:
    if raw is None:
        return None
    if str(raw).lower() == "auto":
        return "auto"
    s = MIN_WIDTH_ALIAS.get(str(raw), str(raw))
    if s not in set(CODE_W.values()):
        raise SystemExit(f"per_expert min_width {raw!r}: unknown width (expected 'auto' or one of {sorted(set(CODE_W.values()))})")
    return s


def solve(errs: np.ndarray, ws: np.ndarray, budget: float) -> np.ndarray:
    """per expert the code index (ws ascending) minimising sum_e errs[e, x_e] with sum_e ws[x_e] <= budget: Lagrange
    bisection, then the bytes it leaves are spent one step at a time on the best error saved per bit, so a budget the
    steps can reach is met exactly (the converter's gate C5 checks the mean width to 1e-6)"""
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

    # Uncapped optimum: if it already uses <= max_codes distinct codes, it is globally optimal.
    x_uncap = solve(errs, ws, budget)
    used_uncap = np.unique(x_uncap)
    if len(used_uncap) <= max_codes:
        return x_uncap

    # Pre-sort expert weights once for O(max_codes) dual evaluation per subset.
    w_sorted = np.sort(w_vec)
    w_list = w_sorted.tolist()
    pref_list = np.concatenate(([0.0], np.cumsum(w_sorted))).tolist()
    ws_list = ws.tolist()
    m_list = m_vec.tolist()
    w_max = float(w_list[-1]) if n_exp else 0.0

    # Seed best with the top-max_codes subset from uncapped usage (tight upper bound for immediate pruning).
    best: tuple[float, np.ndarray] | None = None
    counts = np.bincount(x_uncap, minlength=n_k)
    seed_sub = np.sort(np.argsort(-counts)[:max_codes])
    if ws[seed_sub[0]] * n_exp <= budget + 1e-9 and (max_codes == 1 or ws[seed_sub[-1]] * n_exp >= budget - 1e-9):
        x_seed = seed_sub[solve(errs[:, seed_sub], ws[seed_sub], budget)]
        best = (float(errs[rows, x_seed].sum()), x_seed)

    def _dual_lb(sub_tuple: tuple[int, ...]) -> float:
        # Build lower convex hull of (ws[c], m_vec[c]) for c in sub_tuple (ws strictly ascending).
        hw: list[float] = []
        hm: list[float] = []
        for c in sub_tuple:
            wc = ws_list[c]
            mc = m_list[c]
            if hw and mc >= hm[-1]:
                continue
            while len(hw) >= 2:
                # Remove middle point if slope(p0->p1) <= slope(p1->p2) (not strictly convex)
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

        # If lam=0 already fits budget, it is exact optimal for this subset.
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
            lb = _dual_lb(sub_t)
            if lb > best[0] * (1.0 + 1e-11) + 1e-12:
                continue
        sub = np.array(sub_t)
        x = sub[solve(errs[:, sub], ws[sub], budget)]
        e = float(errs[rows, x].sum())
        if best is None or e < best[0]:
            best = (e, x)
    return best[1] if best is not None else None


def solve_capped(errs: np.ndarray, ws: np.ndarray, budget: float, max_codes: int | None) -> np.ndarray:
    """solve() with at most max_codes distinct codes in the unit (every extra code in a layer-side is one
    more grouped launch, measured +248 / +125 / +47 / +16 % at 1 / 2 / 4 / 8 tokens for 5 codes vs uniform; until the
    single-launch fix lands plans cap the codes): the best code subset of that size whose cheapest code meets the budget
    (indices into ws, ascending); None = no cap"""
    if not max_codes or max_codes >= len(ws):
        return solve(errs, ws, budget)
    # Fast exact branch-and-bound path for rank-1 error tables (e.g. weights[:, None] * mses[None, :]),
    # avoiding O(C(K, max_codes) * N * K) dense array solves on large codebooks (FITQ 2.0 14-code ladder).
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
    """the uniform width whose summed weight equals Sx (log S linear in width; past the ends: the end segment)"""
    lS, t = np.log(Su), math.log(Sx)
    for i in range(len(ws) - 1):
        if lS[i] >= t >= lS[i + 1]:
            return float(ws[i] + (ws[i + 1] - ws[i]) * (lS[i] - t) / (lS[i] - lS[i + 1]))
    i = 0 if t > lS[0] else len(ws) - 2
    return float(ws[i] + (ws[i + 1] - ws[i]) * (lS[i] - t) / (lS[i] - lS[i + 1]))


def d_at(row: dict, w: float, above: bool = False) -> float:
    """a unit's damage at a fractional width: log D linear in width across its numeric table widths (up to 4.0 unless
    above=True); handles both FITQ 1.0 and 2.0-dev spellings ('3', '3.0', 'fq3', etc.) and empty/single-point rows."""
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


DEFAULT_KIND_SUBKINDS = {
    "coding": ("think/code",),
    "agentic": ("tool/agentic", "tool/tool"),
    "chat": ("conv/chat", "conv/multi"),
    "multilingual": ("conv/multi",),
    "math": ("think/reason", "think/struct"),
    "long_context": ("gen/longdoc",),
}


class PerExpert:
    def __init__(self, spec: dict, rel, target_mean: float | None = None):
        self.spec = spec
        raw_beta = spec.get("beta", 1.4)
        if isinstance(raw_beta, bool) or not isinstance(raw_beta, (int, float)) or not math.isfinite(raw_beta) or raw_beta < 0:
            raise SystemExit(f"per_expert beta {raw_beta!r}: must be a finite number >= 0")
        self.beta = float(raw_beta)
        self.max_codes = spec.get("max_codes")
        self.means = [str(m) for m in spec.get("means", ["2.5", "3", "3.5"])]
        mw_norm = _norm_min_width(spec.get("min_width"))
        self.min_width_raw = spec.get("min_width")
        self.min_width_target_mean = None
        if mw_norm == "auto":
            tm = spec.get("target_mean")
            if tm is None:
                tm = target_mean if target_mean is not None else float(np.mean([float(m) for m in self.means]))
            self.min_width_target_mean = float(tm)
            self.min_width = auto_min_width(self.min_width_target_mean)
            mw = wnum(self.min_width)
            self.means = [m for m in self.means if float(m) >= mw - 1e-9]
            if not self.means:
                raise SystemExit(f"per_expert min_width='auto' (resolved {self.min_width} at target_mean={self.min_width_target_mean:.3f}): no means remain")
        else:
            self.min_width = mw_norm
            if self.min_width is not None:
                mw = wnum(self.min_width)
                bad_m = [m for m in self.means if float(m) < mw - 1e-9]
                if bad_m:
                    raise SystemExit(f"per_expert means {bad_m} below min_width {self.min_width}")
        self.topk = float(spec.get("topk", 10))
        # usage (optional): {"route_counts": a measure result with 'route_counts' (measure --route-counts), "kinds":
        # {kind: weight}, "combine": "weighted_mean" | "max" | "blend" | "pnorm", "max_weight": 0.7, "p": 4.0}.
        # Each domain's routing distribution is normalized independently (mean = 1.0 per domain) so short-reply
        # domains (multilingual, chat, tool) are never drowned out by long-context coding traces.
        # - "weighted_mean" (legacy default): linear weighted sum across domains;
        # - "max": max_d u_d across all active domains (w_d > 0);
        # - "blend": alpha * max_d(u_d)/mean + (1 - alpha) * wmean(u_d)/mean (default alpha = 0.7);
        # - "pnorm": (sum_d w_d u_d^p / sum_d w_d)^(1/p) (default p = 4.0).
        # Served read shares (route_share) always use the true weighted routing probability for read_frac().
        self.usage = None
        self.route_share = None
        self.usage_combine = None
        self.usage_max_weight = None
        self.usage_p = None
        if spec.get("usage"):
            uspec = spec["usage"]
            rc = json.loads(rel(uspec["route_counts"]).read_text())["route_counts"]
            w = uspec["kinds"]
            if not w or any(k not in rc for k in w):
                raise SystemExit(f"per_expert usage: kinds {sorted(w)} not all in the route counts ({sorted(rc)})")
            for k, x in w.items():
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
                    raise SystemExit(f"per_expert usage kind {k!r}: invalid weight {x!r}")
            active = [(k, float(x)) for k, x in w.items() if float(x) > 0.0]
            if not active:
                raise SystemExit("per_expert usage: kinds must have positive total weight")
            wsum = sum(x for _, x in active)
            combine = str(uspec.get("combine", uspec.get("aggregate", "weighted_mean")))
            if combine not in VALID_COMBINE:
                raise SystemExit(f"per_expert usage combine {combine!r}: expected one of {VALID_COMBINE}")
            self.usage_combine = combine
            if combine == "blend":
                aw = uspec.get("max_weight", 0.7)
                if isinstance(aw, bool) or not isinstance(aw, (int, float)) or not math.isfinite(aw) or not (0.0 <= aw <= 1.0):
                    raise SystemExit(f"per_expert usage max_weight {aw!r}: must be in [0, 1]")
                self.usage_max_weight = float(aw)
            elif combine == "pnorm":
                pv = uspec.get("p", 4.0)
                if isinstance(pv, bool) or not isinstance(pv, (int, float)) or not math.isfinite(pv) or pv < 1.0:
                    raise SystemExit(f"per_expert usage p {pv!r}: must be finite >= 1.0")
                self.usage_p = float(pv)
            self.usage = {}
            self.route_share = {}
            self.domain_usage = {}      # {quality_kind_name: {layer: normalized_usage_array}} for per-domain dw_k
            kind_map = dict(DEFAULT_KIND_SUBKINDS)
            if uspec.get("kind_map"):
                kind_map.update({k: tuple(v) for k, v in uspec["kind_map"].items()})
            for L in rc[active[0][0]]:
                p_by_k = {k: np.asarray(rc[k][L], float) / max(1.0, float(np.sum(rc[k][L]))) for k, _ in active}
                u_by_k = {k: p / max(1e-12, float(np.mean(p))) for k, p in p_by_k.items()}
                ps = [p_by_k[k] for k, _ in active]
                us = [u_by_k[k] for k, _ in active]
                rshare = sum(x * p for (_, x), p in zip(active, ps)) / wsum
                self.route_share[int(L)] = rshare
                if combine == "weighted_mean":
                    u = sum(x * p for (_, x), p in zip(active, ps))
                elif combine == "max":
                    u = np.maximum.reduce(us)
                elif combine == "blend":
                    um = np.maximum.reduce(us)
                    uw = sum(x * uk for (_, x), uk in zip(active, us)) / wsum
                    a = self.usage_max_weight
                    u = a * (um / max(1e-12, float(um.mean()))) + (1.0 - a) * (uw / max(1e-12, float(uw.mean())))
                else:  # pnorm
                    p = self.usage_p
                    u = (sum(x * (uk ** p) for (_, x), uk in zip(active, us)) / wsum) ** (1.0 / p)
                self.usage[int(L)] = u
                # Per-quality-kind normalized usage vectors (for honest per-domain dw_k evaluation)
                for qk, subs in kind_map.items():
                    present = [(s, float(w[s])) for s in subs if s in u_by_k and float(w[s]) > 0.0]
                    if present:
                        s_tot = sum(wt for _, wt in present)
                        uk_arr = sum(wt * u_by_k[s] for s, wt in present) / s_tot
                        self.domain_usage.setdefault(qk, {})[int(L)] = uk_arr
                # "general" (and legacy alias "mixed") evaluate against the true weighted-mean across all active domains
                mean_u = sum(x * u_by_k[k] for k, x in active) / wsum
                self.domain_usage.setdefault("general", {})[int(L)] = mean_u
                self.domain_usage.setdefault("mixed", {})[int(L)] = mean_u
        else:
            self.domain_usage = {}
        S = json.loads(rel(spec["stats"]).read_text())
        pts = {}
        for key, v in S["works"].items():
            c, L = key.split("@")
            for kind, rows in v.items():
                pts.setdefault((int(L), kind), {})[c] = np.array([[r[1], r[2]] for r in rows], float)
        self.points = sorted({L for L, _ in pts})
        # Optional FITQ 1.0 wide_codes JSON (fitq/budget/presets/codes_fitq10.json): aligns code-to-code error ratios
        # to measured FITQ 1.0 role MSE (experts_gate_up / experts_down) and unlocks t5 (5-bit) / t6 (6-bit) inside
        # per-expert layers without requiring legacy per-expert stats captures for every wide code.
        self.wide_codes_path = spec.get("wide_codes")
        if self.wide_codes_path:
            wc_doc = json.loads(rel(self.wide_codes_path).read_text())
            wc = wc_doc.get("codes") or {}
            for (L, kind), by in pts.items():
                c3 = "t3" if "t3" in by else None
                if c3 is None or "3" not in wc:
                    continue
                rkey = "experts_gate_up" if kind == "gate_up" else "experts_down"
                r3_entry = wc["3"]
                r3 = float((r3_entry.get("vs_plain6_role") or {}).get(rkey, r3_entry.get("vs_plain6", 0.0)))
                if r3 <= 0:
                    continue
                base_e3 = by[c3][:, 0]
                base_n3 = by[c3][:, 1]
                sum_e3 = float(base_e3.sum()) or 1.0
                wk_map = [("2.5", "t2p5"), ("3", "t3"), ("3.5", "t3p5"), ("4", "t4"), ("5", "t5"), ("6", "t6")]
                for wk, cname in wk_map:
                    ent = wc.get(wk)
                    if not ent:
                        continue
                    rv = (ent.get("vs_plain6_role") or {}).get(rkey, ent.get("vs_plain6"))
                    if rv is None or float(rv) <= 0:
                        continue
                    target_ratio = float(rv) / r3
                    if cname in by:
                        cur_sum = float(by[cname][:, 0].sum())
                        if cur_sum > 0:
                            by[cname] = by[cname].copy()
                            by[cname][:, 0] *= (target_ratio * sum_e3) / cur_sum
                    else:
                        by[cname] = np.stack([base_e3 * target_ratio, base_n3], 1)
        # codes above 4 only where every depth point has them (a mean above 4 needs them; a depth without would
        # read as no gain); spec "wide": false keeps 2 .. 4
        drop_set = set(spec.get("exclude_codes", []))
        self.wide = [c for c in WIDE if c not in drop_set and spec.get("wide", True) and all(c in by for by in pts.values())]
        if "t6" in self.wide and "pdf6" in self.wide:
            self.wide.remove("pdf6")
        self.ratio, self.dw, self.dw_kind = {}, {}, {}
        for (L, kind), by in pts.items():
            cs = self._codes(by)
            ws = np.array([wnum(CODE_W[c]) for c in cs])
            n = by[cs[0]][:, 1]
            raw_errs = np.stack([by[c][:, 0] for c in cs], 1)
            errs = self._weight(raw_errs, n, L)
            Su = errs.sum(0)
            self.ratio[(L, kind)] = {c: float(by[c][:, 0].sum()) for c in by}     # summed err per code
            dom_errs = {qk: self._weight(raw_errs, n, L, u_override=u_by_L[L])
                        for qk, u_by_L in self.domain_usage.items() if L in u_by_L}
            for m in self.means:
                if float(m) > 4 and not self.wide:
                    raise SystemExit(f"per_expert mean {m}: needs a code above 4 at every depth point (stats lack it)")
                if float(m) > float(ws.max()) + 1e-9:
                    raise SystemExit(f"per_expert mean {m}: exceeds max available code width {ws.max():g}")
                x = solve_capped(errs, ws, float(m) * len(n) + 1e-9, self.max_codes)
                self.dw[(L, kind, m)] = w_equiv(float(errs[np.arange(len(x)), x].sum()), Su, ws) - float(m)
                for qk, de in dom_errs.items():
                    self.dw_kind[(qk, L, kind, m)] = w_equiv(float(de[np.arange(len(x)), x].sum()), de.sum(0), ws) - float(m)
        self.layers = json.loads(rel(spec["layers"]).read_text())
        self._assign = {}

    def _codes(self, have) -> list:
        """the per-expert candidate codes, ascending width; exclude_codes and min_width filter narrower/excluded codes"""
        drop = set(self.spec.get("exclude_codes", []))
        mw = wnum(self.min_width) if self.min_width is not None else -math.inf
        cs = [c for c in ["t2", "t2p5", "t3", "t3p5", "t4"] + self.wide
              if c in have and c not in drop and wnum(CODE_W[c]) >= mw - 1e-9]
        if not cs:
            raise SystemExit(f"per_expert: no candidate codes remain after min_width={self.min_width!r}, exclude_codes={sorted(drop)}")
        return cs

    def _weight(self, err: np.ndarray, n: np.ndarray, L: int, u_override: np.ndarray | None = None) -> np.ndarray:
        """err [experts, codes] -> the allocation's weights. For cold calibration experts (n == 0), impute per-token
        error with the layer median over observed experts (n > 0) so cold experts are never treated as zero-error."""
        pos = n > 0
        if u_override is None and self.usage is None:
            mean_n = float(n[pos].mean()) if pos.any() else 1.0
            n_safe = np.where(pos, n, mean_n)
            base = err.copy()
            if (~pos).any() and pos.any():
                med = np.median(err[pos], axis=0)
                base[~pos] = med
            return base * ((n_safe / max(1e-12, mean_n)) ** (self.beta - 1.0))[:, None]
        u = self.usage[L] if u_override is None else u_override
        per_tok = np.zeros_like(err, dtype=float)
        if pos.any():
            per_tok[pos] = err[pos] / n[pos, None]
            if (~pos).any():
                per_tok[~pos] = np.median(per_tok[pos], axis=0)
        return per_tok * ((u / max(1e-12, float(u.mean()))) ** self.beta)[:, None]

    def keys(self) -> list:
        return [PREFIX + m for m in self.means]

    @staticmethod
    def is_key(w: str) -> bool:
        return isinstance(w, str) and w.startswith(PREFIX)

    @staticmethod
    def kind(u) -> str:
        return "gate_up" if u.group.endswith("gate_up") else "down"

    def delta(self, u, key: str, kind_name: str | None = None) -> float:
        m = key[len(PREFIX):]
        xs = self.points
        cand = kind_name
        if cand and not all((cand, L, self.kind(u), m) in self.dw_kind for L in xs):
            cand = "mixed" if cand == "general" else ("general" if cand == "mixed" else None)
        if cand and all((cand, L, self.kind(u), m) in self.dw_kind for L in xs):
            ys = [self.dw_kind[(cand, L, self.kind(u), m)] for L in xs]
        else:
            ys = [self.dw[(L, self.kind(u), m)] for L in xs]
        return float(np.interp(u.layer, xs, ys))          # flat outside the measured depths

    def assign(self, u, key: str) -> tuple:
        """(widths per expert as strings, f_e) of unit u at option key, solved on the layer's own experts"""
        k = (u.id, key)
        if k not in self._assign:
            rows = self.layers[str(u.layer)][self.kind(u)]
            fc = {r[0] for r in rows}
            if len(fc) != 1 or next(iter(fc)) not in CODE_W:
                raise SystemExit(f"per_expert layers file: {u.id} is not one packed code ({sorted(fc)})")
            fcode = next(iter(fc))
            Lp = min(self.points, key=lambda L: abs(L - u.layer))
            r = self.ratio[(Lp, self.kind(u))]
            cs = self._codes(r)
            ref = r[fcode]
            err = np.array([x[1] for x in rows], float)
            n = np.array([x[2] for x in rows], float)
            ws = np.array([wnum(CODE_W[c]) for c in cs])
            errs = self._weight(err[:, None] * np.array([r[c] / ref for c in cs])[None, :], n, u.layer)
            x = solve_capped(errs, ws, float(key[len(PREFIX):]) * len(n) + 1e-9, self.max_codes)
            f = self.route_share[u.layer] if self.route_share is not None else n / n.sum()
            self._assign[k] = ([CODE_W[cs[i]] for i in x], f / f.sum() * self.topk)
        return self._assign[k]

    def store_frac(self, u, key: str) -> dict:
        w, _ = self.assign(u, key)
        return {x: w.count(x) / len(w) for x in sorted(set(w))}

    def read_frac(self, u, key: str, n: float) -> dict:
        w, f = self.assign(u, key)
        p = 1.0 - (1.0 - np.minimum(f, 1.0)) ** n
        out = {}
        for x, pe in zip(w, p):
            out[x] = out.get(x, 0.0) + float(pe)
        tot = sum(out.values())
        return {x: v / tot for x, v in out.items()}

    def tensors(self, u, key: str) -> dict:
        """{checkpoint tensor key (no .weight): width} of unit u at option key (the width map's per-expert entries)"""
        w, _ = self.assign(u, key)
        out = {}
        for t in u.tensors:
            k = t[:-len(".weight")] if t.endswith(".weight") else t
            e = int(k.rsplit(".", 2)[-2])
            out[k] = w[e]
        return out
