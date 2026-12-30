# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from fitq.budget.modes import _combine_domain_vectors


def _normalize(v):
    return v / max(1e-12, float(v.mean()))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_domain_max(dtype):
    data = np.random.default_rng(12).random((7, 514)).astype(dtype)
    rows = list(data[:, ::2])
    before = data.copy()
    expected = _normalize(np.stack(rows).max(axis=0))
    got = _combine_domain_vectors(rows)
    assert got.dtype == expected.dtype and got.strides == expected.strides
    assert got.tobytes() == expected.tobytes()
    assert not np.shares_memory(got, data)
    np.testing.assert_array_equal(data, before)

    # Plant a missing domain that supplies some of the winning experts.
    assert _combine_domain_vectors(rows[:-1]).tobytes() != expected.tobytes()


def test_domain_edges():
    for row in (np.zeros(5), np.array([1e-18, 0.0]), np.array([np.nan, 1.0])):
        got = _combine_domain_vectors([row])
        assert got.tobytes() == _normalize(row).tobytes()
        assert not np.shares_memory(got, row)
    with pytest.raises(ValueError):
        _combine_domain_vectors([])


def test_blend_keeps_domain_mean():
    rows = [np.array([0.25, 0.5, 0.75]), np.array([0.5, 0.125, 0.25])]
    peak = _normalize(np.maximum(*rows))
    avg = _normalize((rows[0] + rows[1]) / 2)
    expected = _normalize(0.75 * peak + 0.25 * avg)
    got = _combine_domain_vectors(rows, combine="blend", max_weight=0.75)
    assert got.tobytes() == expected.tobytes()


def test_max_preserves_mean_overflow():
    rows = [np.array([1e308]), np.array([1e308])]
    with np.errstate(over="raise"):
        with pytest.raises(FloatingPointError, match="overflow encountered in reduce"):
            _combine_domain_vectors(rows)
    with np.errstate(over="warn"):
        with pytest.warns(RuntimeWarning, match="overflow encountered in reduce"):
            got = _combine_domain_vectors(rows)
    assert got.tobytes() == np.ones(1).tobytes()


@pytest.mark.parametrize("mode", ["max", "mean", "blend", "pnorm"])
def test_mixed_domain_vectors(mode):
    rows = [np.array([0.25, 0.5], dtype=np.float32), np.array([0.8, 0.3])]
    peak = np.maximum.reduce(rows)
    avg = np.mean(rows, axis=0)
    expected = {
        "max": peak,
        "mean": avg,
        "blend": 0.7 * _normalize(peak) + (1.0 - 0.7) * _normalize(avg),
        "pnorm": np.mean([row ** 4.0 for row in rows], axis=0) ** 0.25,
    }[mode]
    got = _combine_domain_vectors(rows, combine=mode)
    assert got.size == 2 and got.dtype == expected.dtype
    assert got.tobytes() == _normalize(expected).tobytes()
