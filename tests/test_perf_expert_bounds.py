# SPDX-License-Identifier: Apache-2.0
"""Compare capped assignments with exhaustive subset search without dual pruning."""
from itertools import combinations

import numpy as np
import pytest

from fitq.budget.tools import perexpert as pe


def _reference(errors, widths, budget, cap):
    rows = np.arange(len(errors))
    best = None
    for subset in combinations(range(len(widths)), cap):
        cols = np.array(subset)
        if widths[cols[0]] * len(rows) > budget + 1e-9:
            continue
        if widths[cols[-1]] * len(rows) < budget - 1e-9:
            continue
        picks = cols[pe.solve(errors[:, cols], widths[cols], budget)]
        loss = errors[rows, picks].sum()
        if best is None or loss < best[0]:
            best = loss, picks
    return best[1]


@pytest.mark.parametrize("cap,mean", [(2, 2.25), (3, 3.0), (4, 3.75)])
def test_exact_expert_picks(cap, mean):
    widths = np.arange(1.0, 5.5, 0.5)
    weights = np.random.default_rng(42).lognormal(0, 1.6, 96)
    weights[:6] = 0
    errors = (weights[:, None] * np.exp2(-2 * widths))[::2]
    budget = mean * len(errors) + 1e-9
    expected = _reference(errors, widths, budget, cap)
    actual = pe.solve_capped(errors, widths, budget, cap)
    assert actual.size and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    # A reversed expert ordering preserves spend but must change the assignment.
    faulty = pe.solve_capped(errors[::-1], widths, budget, cap)
    assert not np.array_equal(faulty, expected)


def test_uniform_and_infeasible():
    widths = np.arange(1.0, 6.0)
    errors = np.tile(np.exp2(-2 * widths), (16, 1))
    np.testing.assert_array_equal(pe.solve_capped(errors, widths, 48, 2),
                                  np.full(16, 2))
    with pytest.raises(ValueError, match="infeasible budget"):
        pe.solve_capped(errors, widths, 15, 2)
