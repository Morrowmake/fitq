# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from fitq.budget.fisher_math import FisherSensitivityError, shrink_expert_fisher_eb


def _masked_reference(scores, hits, k0, layer_mean):
    s = np.maximum(0.0, np.asarray(scores, dtype=np.float64))
    h = np.maximum(0.0, np.asarray(hits, dtype=np.float64))
    active = h > 0
    mu = layer_mean
    if mu is None:
        mu = float(s[active].mean()) if active.any() else 0.0
    k = max(0.0, k0)
    denom = h + k
    valid = denom > 0
    out = np.zeros_like(s)
    out[valid] = (h[valid] * s[valid] + k * mu) / denom[valid]
    return out, mu


@pytest.mark.parametrize("k0", [64.0, 64.0 / 7, 0.0, -1.0])
@pytest.mark.parametrize("mean", [None, 0.375])
def test_exact_shrinkage(k0, mean):
    rng = np.random.default_rng(689)
    scores = rng.normal(size=514)[::-2]
    hits = rng.integers(-3, 30, size=514, dtype=np.int32)[::2]
    expected, mu = _masked_reference(scores, hits, k0, mean)
    actual, got_mu = shrink_expert_fisher_eb(scores, hits, k0=k0, layer_mean=mean)
    assert actual.shape == expected.shape == (257,)
    assert actual.dtype == expected.dtype
    assert actual.strides == expected.strides
    assert not np.shares_memory(actual, scores)
    assert actual.tobytes() == expected.tobytes()
    assert np.float64(got_mu).tobytes() == np.float64(mu).tobytes()


def test_cold_experts_and_corrupted_hit_count():
    scores = [1.0, 9.0, 4.0]
    expected, mu = _masked_reference(scores, [0, 0, 0], 64.0, None)
    actual, got_mu = shrink_expert_fisher_eb(scores, [0, 0, 0])
    assert got_mu == mu == 0.0
    assert actual.tobytes() == expected.tobytes()
    corrupted, _ = shrink_expert_fisher_eb(scores, [0, 1, 0])
    assert corrupted.tobytes() != expected.tobytes()


def test_invalid_inputs():
    with pytest.raises(FisherSensitivityError, match="shape"):
        shrink_expert_fisher_eb([1], [1, 2])
    with pytest.raises(FisherSensitivityError, match="non-finite"):
        shrink_expert_fisher_eb([np.nan], [0])
