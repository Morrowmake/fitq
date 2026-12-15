# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for exact branch-and-bound ``perexpert.solve_capped`` on FITQ 1.0 and 2.0-dev ladders."""
from __future__ import annotations

from itertools import combinations
import time

import numpy as np
import pytest

from fitq.budget.tools import perexpert as pe


def _brute_solve_capped(errs: np.ndarray, ws: np.ndarray, budget: float, max_codes: int) -> np.ndarray:
    rows = np.arange(errs.shape[0])
    best = None
    for sub_t in combinations(range(len(ws)), max_codes):
        sub = np.array(sub_t)
        if ws[sub[0]] * errs.shape[0] > budget + 1e-9:
            continue
        if max_codes > 1 and ws[sub[-1]] * errs.shape[0] < budget - 1e-9:
            continue
        x = sub[pe.solve(errs[:, sub], ws[sub], budget)]
        e = float(errs[rows, x].sum())
        if best is None or e < best[0]:
            best = (e, x)
    assert best is not None
    return best[1]


@pytest.mark.parametrize("seed", [0, 1, 2, 7])
@pytest.mark.parametrize("max_codes", [3, 4])
def test_solve_capped_rank1_matches_brute_force_fitq20_ladder(seed: int, max_codes: int) -> None:
    rng = np.random.default_rng(seed)
    ws = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0], dtype=float)
    mses = np.array([0.525, 0.371, 0.268, 0.193, 0.139, 0.098, 0.070, 0.0355, 0.0184, 0.0091, 0.0045, 0.0023, 0.00116, 0.000595, 0.00029], dtype=float)
    n_exp = 64
    weights = rng.lognormal(mean=0.0, sigma=1.1, size=n_exp)
    if seed == 7:
        weights[:8] = 0.0  # exercise zero-weight tail experts
    errs = weights[:, None] * mses[None, :]
    rows = np.arange(n_exp)

    for mean_bpw in (1.25, 2.0, 3.25, 4.5):
        budget = mean_bpw * n_exp + 1e-9
        got = pe.solve_capped(errs, ws, budget, max_codes=max_codes)
        ref = _brute_solve_capped(errs, ws, budget, max_codes=max_codes)
        e_got = float(errs[rows, got].sum())
        e_ref = float(errs[rows, ref].sum())
        assert len(np.unique(got)) <= max_codes
        assert float(ws[got].sum()) <= budget + 1e-6
        assert e_got == pytest.approx(e_ref, rel=1e-11, abs=1e-12)


def test_solve_capped_fitq20_512_experts_fast() -> None:
    rng = np.random.default_rng(42)
    ws = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0], dtype=float)
    mses = np.array([0.525, 0.371, 0.268, 0.193, 0.139, 0.098, 0.070, 0.0355, 0.0184, 0.0091, 0.0045, 0.0023, 0.00116, 0.000595, 0.00029], dtype=float)
    weights = rng.lognormal(mean=0.0, sigma=1.2, size=512)
    errs = weights[:, None] * mses[None, :]

    t0 = time.monotonic()
    for mean_bpw in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        budget = mean_bpw * 512 + 1e-9
        x = pe.solve_capped(errs, ws, budget, max_codes=4)
        used_w = np.unique(ws[x])
        assert len(used_w) <= 4
        assert float(ws[x].sum()) <= budget + 1e-6
        max_step = float(np.max(np.diff(used_w))) if len(used_w) > 1 else 0.0
        assert budget - float(ws[x].sum()) <= max_step + 1e-6
    dt = time.monotonic() - t0
    assert dt < 2.0, f"rank-1 branch-and-bound solve_capped took {dt:.2f}s for 6x512x15 solves (expected < 2.0s)"


def test_fitq20_asym_max_effort_stays_in_fused_cuda_fast_path() -> None:
    """Every FITQ 2.0-dev code under --effort 2x (--quality max) must resolve within its fused CUDA K ceiling."""
    from fitq.format import codes

    fused_k_ceil = {
        "fq0p5": 2048,
        "fq0p75": 512,
        "fq1": 1024,
        "fq1p25": 1024,
        "fq1p5": 1024,
        "fq1p75": 2048,
        "fq2": 1024,
        "fq2p5": 1024,
        "fq3": 1024,
        "fq3p5": 1024,
        "fq4": 1024,
        "fq4p5": 1024,
        "fq5": 1024,
        "fq5p5": 1024,
        "fq6": 1024,
    }
    assert set(fused_k_ceil) == set(codes.CODES_20)
    for name, k_max in fused_k_ceil.items():
        eff = codes.resolve_effort(name, "2x")
        c = codes.CodeChoice(name, eff, snapshot="2.0-dev")
        assert c.keep <= k_max, f"{name} under effort='2x' resolved keep={c.keep} > fused fast-path limit {k_max}"
