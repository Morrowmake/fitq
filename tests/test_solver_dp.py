# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Check the allocation DP against exhaustive search on small budgets."""
from itertools import product
import random
from types import SimpleNamespace

import pytest

from fitq.budget.solver import dp


def test_dp_ties_and_budget_boundary():
    units = [SimpleNamespace(id=i) for i in range(2)]
    allowed = {u.id: ("fq4", "fq2", "fq3") for u in units}
    prices = {"fq2": 10, "fq3": 15, "fq4": 100}
    damage = {u.id: {"fq2": 1, "fq3": 0, "fq4": 0} for u in units}

    def solve(budget):
        return dp(units, damage, lambda i, w: prices[w], allowed, budget, fixed=3, quantum=2)

    with pytest.raises(ValueError, match="below the cheapest"):
        solve(22)
    # A five-byte upgrade needs three two-byte quanta. When both upgrades
    # tie, the last unit retains its first width in canonical ladder order.
    assert solve(23) == solve(28) == {0: "fq2", 1: "fq2"}
    assert solve(29) == {0: "fq3", 1: "fq2"}
    assert solve(35) == {0: "fq3", 1: "fq3"}


def test_dp_matches_exhaustive_assignments():
    rng = random.Random(42)
    for _ in range(100):
        units = [SimpleNamespace(id=i) for i in range(rng.randint(1, 5))]
        allowed = {u.id: ("fq2", "fq3", "fq4")[:rng.randint(1, 3)] for u in units}
        prices = {i: dict(zip(ws, sorted(rng.randrange(20) for _ in ws))) for i, ws in allowed.items()}
        damage = {i: {w: rng.randrange(5) for w in ws} for i, ws in allowed.items()}
        base = {i: min(row.values()) for i, row in prices.items()}
        slack, quantum = rng.randrange(50), rng.randint(1, 5)
        candidates = []
        for widths in product(*allowed.values()):
            steps = sum((prices[i][w] - base[i] + quantum - 1) // quantum for i, w in enumerate(widths))
            if steps * quantum <= slack:
                loss = sum(damage[i][w] for i, w in enumerate(widths))
                # Minimize loss, then budget used, then widths from the last unit back.
                candidates.append((loss, steps, widths[::-1]))
        expected = min(candidates)[2][::-1]
        got = dp(units, damage, lambda i, w: prices[i][w], allowed,
                 sum(base.values()) + slack, fixed=0, quantum=quantum)
        assert got == dict(enumerate(expected))
