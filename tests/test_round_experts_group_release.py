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

    rotated = []
    original_round, original_unrotate = layer_mod.round_items, layer_mod.unrotate_weight

    def spy_round(items, **kwargs):
        results = original_round(items, **kwargs)
        outputs = {r.Q.untyped_storage().data_ptr() for r in results.values()}
        rotated.extend(weakref.ref(t) for it in items for t in (it.W, it.H)
                       if t.dtype == torch.float32 and t.untyped_storage().data_ptr() not in outputs)
        return results

    checked = []

    def spy_unrotate(*args):
        if rotated:
            assert all(ref() is None for ref in rotated)
            checked.append(len(rotated))
            rotated.clear()
        return original_unrotate(*args)

    monkeypatch.setattr(layer_mod, "round_items", spy_round)
    monkeypatch.setattr(layer_mod, "unrotate_weight", spy_unrotate)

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
    assert checked and not rotated
    assert len(recs) > 0
    assert len(alive_at_tap) == 2, alive_at_tap          # two tap groups of 16 experts
    assert alive_at_tap[1] == 0, f"{alive_at_tap[1]} Hessian/Item objects of tap group 0 still alive at tap group 1"
    assert alive_no_gc[1] == 0, f"{alive_no_gc[1]} objects of tap group 0 wait for the cyclic collector"


def test_rotated_inputs_release_and_alias_guards():
    from fitq.convert.expert_batch import release_rotated_inputs
    from fitq.convert.twosided import Item, Result

    items = [Item(k, torch.randn(8, 8), torch.eye(8), None) for k in ("free", "block", "alias")]
    aux = {it.name: (None,) * 6 + (torch.eye(8) if it.name == "block" else None,) for it in items}
    results = {it.name: Result(it.W.clone(), torch.ones(8)) for it in items}
    results["alias"].Q = items[2].W[1:]
    w, h = weakref.ref(items[0].W), weakref.ref(items[0].H)
    retained = items[0].W
    release_rotated_inputs(items, aux, results)
    assert w() is retained and h() is None
    del retained
    assert w() is None
    assert items[1].W is not None and items[1].H is not None
    assert items[2].W is not None and items[2].H is None
