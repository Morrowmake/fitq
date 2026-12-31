import pytest
import torch

from fitq.budget.sens_io import _resolve_sens_max_rows, _sens_kl_mask_tiers


def test_tiers_full_width_and_thresholds():
    lengths = torch.tensor([0, 31, 32, 255, 256, 300, 1])
    mask = (torch.arange(300)[:, None] < lengths).T
    before = mask.clone()
    expected = []
    for row in mask[:6]:
        count = int(row.bool().sum().item())
        expected.append(0 if count >= 256 else 1 if count >= 32 else 2)
    assert _sens_kl_mask_tiers(mask, 6, 1024, 32) == expected
    assert torch.equal(mask, before)
    bad = mask.clone()
    bad[4, 255] = False
    assert _sens_kl_mask_tiers(bad, 6, 1024, 32) != expected


def test_tier_edges():
    mask = torch.tensor([[float("nan"), 0.], [-1., 2.]])
    assert _sens_kl_mask_tiers(mask, 2, 8, 1) == [1, 0]
    assert _sens_kl_mask_tiers(None, 2, 8, 1) is None
    assert _sens_kl_mask_tiers(mask.bool(), -1, 8, 1) == []
    assert _sens_kl_mask_tiers(torch.empty(2, 0, dtype=torch.bool), 2, 8, 1) == [2, 2]
    with pytest.raises(IndexError):
        _sens_kl_mask_tiers(mask.bool(), 3, 8, 1)


@pytest.mark.parametrize("active, scored, expected", [
    (600, 0, 16), (460, 0, 18), (400, 220, 24), (400, 0, 21), (0, 0, 32),
])
def test_budget_matches_integer_mask_reference(active, scored, expected):
    positions = torch.arange(640).expand(50, -1)
    valid = positions < active
    kl = positions < scored

    def budget(vm, km):
        return _resolve_sens_max_rows(16, 512, 48, valid_mask=vm, kl_mask=km,
                                      domains=["a", "b"] * 25)

    assert budget(valid, kl) == budget(valid.int(), kl.int()) == expected


def test_sliced_masks_keep_resizable_storage_and_release_views():
    import weakref

    base = torch.zeros(2, 10, 514, dtype=torch.bool)
    valid, scored = base[:, 1:9, 1:513:2].unbind()
    valid[:, :128] = True
    scored[:, :32] = True
    refs = [weakref.ref(valid), weakref.ref(scored)]
    assert base.untyped_storage().resizable()
    tiers = _sens_kl_mask_tiers(scored, 8, 256, 32)
    budget = _resolve_sens_max_rows(2, 256, 8, valid_mask=valid,
                                    kl_mask=scored, domains=["a"] * 8)
    assert tiers == [1] * 8 and budget == 4
    assert base.untyped_storage().resizable()
    del valid, scored
    assert all(ref() is None for ref in refs)
    base.resize_(base.numel() * 2)
    assert tiers == [1] * 8 and budget == 4
