import struct
from statistics import median

import pytest

from fitq.budget.probe_math import _combine_domain_curves


def _bits(result):
    return [(uid, [(w, struct.pack(">d", v)) for w, v in curve.items()])
            for uid, curve in result.items()]


@pytest.mark.parametrize("cap", [0.0, 2.5])
def test_expert_domain_merge(cap):
    uid = "L7.experts.down"
    scales = [1e-14, 0.3, 2.5, 7.0]
    domains = {}
    for i in reversed(range(4)):
        curve = {"fq4": scales[i], "fq2": [0.0, 1.1, 9.2, 700.0][i]}
        if i != 2:
            curve["fq3"] = 0.8
        domains[str(i)] = {uid: curve, "head": {"fq4": 100.0}}
    domains["z"] = {}

    def reference():
        expected = {}
        for w in ("fq2", "fq3", "fq4"):
            values = []
            for i, scale in enumerate(scales):
                row = domains[str(i)][uid]
                if w in row:
                    values.append(row[w] / max(scale, 1e-12))
            if cap:
                limit = cap * median(x for x in values if x > 0)
                values = [min(x, limit) for x in values]
            score = 0.3 * max(values) + 0.7 * (sum(values) / len(values))
            value = round(score * median(scales + [1.0]), 10)
            expected[w] = min([value, *expected.values()])
        return {uid: expected}

    got = _combine_domain_curves(domains, ["absent", uid], outlier_cap_mult=cap)
    assert got[uid] and _bits(got) == _bits(reference())
    domains["1"][uid]["fq2"] *= 2
    assert _bits(got) != _bits(reference())


def test_sparse_and_nonfinite_curves():
    merge = _combine_domain_curves
    assert merge({}, ["u"]) == {}
    assert merge({"a": {"u": {"fq4": -0.0}}}, ["u"])["u"]["fq4"].hex() == "-0x0.0p+0"
    rows = {"a": {"u": {"fq2": float("nan")}}, "b": {"u": {"fq2": 3.0}},
            "c": {"u": {"fq2": 9.0, "fq4": 1.0}}}
    assert _bits(merge(rows, ["u"])) == _bits({"u": {"fq2": float("nan")}})
    with pytest.raises(ValueError):
        merge(rows, ["u"], max_weight=1.1)
