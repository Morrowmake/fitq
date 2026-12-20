"""round_experts must not carry one tap group's card buffers into the next group.

The previous group's Hessians (expert_hessians' Hq and R) and its rounding Items must be unreachable by the time
the next group's ExpertTap is constructed. Runs on CPU (plain8 experts, no extension build needed).
"""
from __future__ import annotations

import gc
import weakref

import pytest
import torch

from tests.test_expert_offload import _SyntheticExperts, _make_routing


@pytest.mark.parametrize("kinds_together", [True, False])
def test_round_experts_releases_previous_tap_group(monkeypatch, kinds_together):
    import fitq.convert.layer as layer_mod
    from fitq.convert.families import grouped_experts_forward
    from fitq.convert.capture import ExpertRecorder
    from fitq.convert.layer import LayerCtx, round_experts
    from fitq.convert.twosided import Item
    from fitq.format.hadamard import Rotations

    monkeypatch.setattr(layer_mod, "ROUND_KINDS_TOGETHER", kinds_together)
    dev = torch.device("cpu")
    E, D, I, T, K = 32, 64, 64, 64, 4
    ex = _SyntheticExperts(E, D, I, dtype=torch.float32, device=dev, seed=3)
    ex.forward = grouped_experts_forward.__get__(ex)
    rec = ExpertRecorder(ex)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for _ in range(2):
            x = torch.randn(T, D, generator=g) * 0.4
            idx, w = _make_routing(T, E, K, device=dev, dtype=torch.float32, seed=int(torch.randint(0, 9999, (1,), generator=g)))
            ex(x, idx, w)
    rec.remove()

    hess_refs: list[weakref.ref] = []
    item_refs: list[weakref.ref] = []
    alive_at_tap: list[int] = []      # after gc.collect(): still reachable
    alive_no_gc: list[int] = []       # before it: also not yet freed by reference counting
    orig_hess, orig_tap, orig_item_init = layer_mod.expert_hessians, layer_mod.ExpertTap, Item.__init__

    def spy_hess(*a, **k):
        Hq, R = orig_hess(*a, **k)
        hess_refs.extend([weakref.ref(Hq), weakref.ref(R)])
        return Hq, R

    def spy_item_init(self, *a, **k):
        orig_item_init(self, *a, **k)
        item_refs.append(weakref.ref(self))

    class SpyTap(orig_tap):
        def __init__(self, *a, **k):
            alive_no_gc.append(sum(r() is not None for r in hess_refs + item_refs))
            gc.collect()
            alive_at_tap.append(sum(r() is not None for r in hess_refs + item_refs))
            super().__init__(*a, **k)

    layer_mod.expert_hessians, layer_mod.ExpertTap, Item.__init__ = spy_hess, SpyTap, spy_item_init
    try:
        ctx = LayerCtx(choice="plain8", rots=Rotations(0, "cpu"), device="cpu", expert_chunk=16)
        recs, _, _ = round_experts(ex, 0, "model.layers.0.", "L0", "", rec.calls, None, ctx, lambda _m: None,
                                   tap_chunk=16)
    finally:
        layer_mod.expert_hessians, layer_mod.ExpertTap, Item.__init__ = orig_hess, orig_tap, orig_item_init
    assert len(recs) > 0
    assert len(alive_at_tap) == 2, alive_at_tap          # two tap groups of 16 experts
    assert alive_at_tap[1] == 0, f"{alive_at_tap[1]} Hessian/Item objects of tap group 0 still alive at tap group 1"
    assert alive_no_gc[1] == 0, f"{alive_no_gc[1]} objects of tap group 0 wait for the cyclic collector"
