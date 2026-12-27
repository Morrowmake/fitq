# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import torch

from fitq.convert.capture import merge_results


def test_loop_merge_groups_require_the_same_leader_in_the_same_applications():
    h0 = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.float32)
    h1 = torch.tensor([[2.0, 0.5], [0.5, 5.0]], dtype=torch.float64)
    h2 = torch.eye(2, dtype=torch.float32) * 7
    # q and k keep sharing, even though their recorded leader names differ
    # across applications. v and the two optional projections diverge.
    first = {"leader": {"q": "q", "k": "q", "v": "q", "a": "q"},
             "H": {"q": h0}, "n": {"q": 7}, "n_tok": 11}
    second = {"leader": {"k": "k", "q": "k", "v": "v", "b": "k"},
              "H": {"k": h1, "v": h2}, "n": {"k": 13, "v": 5}}
    got = merge_results([first, second])
    assert got["leader"] == {"q": "q", "k": "q", "v": "v", "a": "a", "b": "b"}
    assert list(got["leader"]) == ["q", "k", "v", "a", "b"]
    assert list(got["H"]) == ["q", "v", "a", "b"]
    assert got["n"] == {"q": 20, "v": 12, "a": 7, "b": 13}
    assert got["n_tok"] == 24
    assert torch.equal(got["H"]["q"], ((h0.double() * 7 + h1 * 13) / 20).float())
    assert torch.equal(got["H"]["v"], ((h0.double() * 7 + h2.double() * 5) / 12).float())
    assert torch.equal(got["H"]["a"], h0)
    assert torch.equal(got["H"]["b"], h1.float())

    # A changed application count changes exactly the relevant groups.
    second["n"]["v"] = 19
    changed = merge_results([first, second])
    assert changed["n"]["v"] == 26
    assert not torch.equal(changed["H"]["v"], got["H"]["v"])
    assert torch.equal(changed["H"]["q"], got["H"]["q"])


def test_loop_merge_preserves_order_and_fp64_fallback():
    # The weighted average alone is representable in FP64. Casting it to
    # FP32 overflows, so the result must remain FP64.
    matrix = torch.eye(2, dtype=torch.float64)
    huge = matrix * 1e42
    tiny = matrix * 3.0
    parts = [
        {"leader": {"a": "a", "b": "a"}, "H": {"a": h}, "n": {"a": 1}, "n_tok": 1}
        for h in (huge, tiny, -tiny)
    ]
    out = merge_results(parts)
    assert out["H"]["a"].dtype == torch.float64
    assert torch.equal(out["H"]["a"], ((huge + tiny) - tiny) / 3)
    assert out["leader"] == {"a": "a", "b": "a"}
    assert merge_results([]) == {"H": {}, "leader": {}, "n": {}, "n_tok": 0}
