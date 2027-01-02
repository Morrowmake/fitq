# SPDX-License-Identifier: Apache-2.0
"""--clean-dead in the bit budget: the kept expert widths are known before the allocation and priced exactly."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from fitq.budget import automap, clean_dead_plan as cdp
from fitq.budget import memory as mem
from fitq.budget.inspect_model import _width_bits, inspect_model
from fitq.convert import clean_dead as cd
from fitq.convert import clean_dead_shares as cds
from fitq.format.container import MANIFEST_NAME
from tests.test_clean_dead_convert import I, P, _convert, tiny  # noqa: F401  (fixture)
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _stub_transformers_version_if_missing,
    cpu_trellis,
)

D = 64                                  # expert input width of the tiny model
LIVE = [384, 184, 254, 0]
KEPT = [384, 256, 256, 128]
REMOVED = sum(I - k for k in KEPT)      # neurons


@pytest.fixture(autouse=True)
def _share_rule_alone(monkeypatch):
    """These tests pin what the shares decide; the weight limit has its own tests. No option switches the limit
    off, so the default is set so high here that every neuron with a non-zero down column counts as small."""
    monkeypatch.setattr(cd, "DEFAULT_WEIGHT_LIMIT", 1e30)


@pytest.fixture
def scanned(tiny):
    model_dir, calib_dir, live = tiny
    return model_dir, calib_dir, live, cdp.scan(model_dir)


def _solve_bytes(units, groups: dict) -> float:
    """Storage of the allocation units at the widths of a width map (one width per unit)."""
    return sum(u.storage_bytes(groups[u.keys[0]]) for u in units)


def _size_gb(model_dir: Path, bpw: float) -> float:
    """The size request (GB) that the uncleaned model has at ``bpw`` bits per weight."""
    full = inspect_model(model_dir)
    groups = automap.generate(model_dir, bpw=bpw)["width_map"]["groups"]
    return (_solve_bytes(full["units"], groups) + full["fixed_text_non_head_bytes"]) / 1e9


def _expert_units(info) -> dict:
    return {u.expert_kind: u for u in info["units"] if u.is_expert}


def test_scan_finds_the_planted_dead_neurons(scanned):
    _, _, live, plan = scanned
    assert plan["format"] == "fitq-clean-dead-plan/1" and plan["mode"] == "zero" and "align_blocks" not in plan
    assert plan["layers"] == {"1": {"full": I, "in_dim": D, "live": LIVE, "kept": KEPT}}
    assert set(plan[cdp.MASKS]) == {"1"}
    for e in range(4):
        assert torch.equal(plan[cdp.MASKS]["1"][e].bool(), live[e])


def test_scan_widths_are_the_converters_widths(tmp_path: Path, scanned, cpu_trellis):
    model_dir, calib_dir, _, plan = scanned
    out = _convert(tmp_path, model_dir, calib_dir, "zero", ["--clean-dead", "zero"])
    man = json.loads((out / MANIFEST_NAME).read_text())
    ragged = man["meta"][cd.FEATURE]
    assert ragged["align_blocks"] == cd.ALIGN_BLOCKS == 1
    assert set(ragged["layers"]) == set(plan["layers"])
    for key, lay in plan["layers"].items():
        assert ragged["layers"][key]["full_blocks"] * cd.BLOCK == lay["full"]
        assert [n * cd.BLOCK for n in ragged["layers"][key]["blocks"]] == lay["kept"]
    for e, w in enumerate(plan["layers"]["1"]["kept"]):
        assert man["tensors"][f"{P}{e}.gate_up"]["shape"] == [2 * w, D]
        assert man["tensors"][f"{P}{e}.down"]["shape"] == [D, w]


def test_plan_file_is_canonical_and_round_trips(tmp_path: Path, scanned):
    _, _, _, plan = scanned
    a, b = tmp_path / "a" / "clean_dead_plan.json", tmp_path / "b" / "clean_dead_plan.json"
    cdp.write(plan, a)
    cdp.write({k: plan[k] for k in reversed(list(plan))}, b)
    assert a.read_bytes() == b.read_bytes() and a.read_bytes().endswith(b"}\n") and b" " not in a.read_bytes()
    assert cdp.masks_path(a).read_bytes() == cdp.masks_path(b).read_bytes()
    back = cdp.read(a, masks=True)
    assert cdp.json_part(back)["layers"] == plan["layers"]
    assert torch.equal(back[cdp.MASKS]["1"], plan[cdp.MASKS]["1"])
    assert cdp.MASKS not in cdp.read(a)
    # A masks file that is not the one the plan names is refused.
    flipped = plan[cdp.MASKS]["1"].clone()
    flipped[0, 0] ^= 1
    save_file({"live.1": flipped}, str(cdp.masks_path(a)))
    with pytest.raises(cdp.CleanDeadPlanError, match="does not match the hash"):
        cdp.read(a, masks=True)
    with pytest.raises(cdp.CleanDeadPlanError, match="not a clean-dead plan"):
        cdp.validate({"format": "other"})
    with pytest.raises(cdp.CleanDeadPlanError, match="do not fit width"):
        cdp.validate({**cdp.json_part(plan), "layers": {"1": {"full": I, "live": [1], "kept": [100]}}})


def test_plan_write_uses_host_tagged_temp_and_fsync(tmp_path: Path, scanned, monkeypatch):
    import os
    from fitq.convert.runtime import atomic as atomic_mod

    _, _, _, plan = scanned
    seen_fsync: list[Path] = []
    seen_replace: list[tuple[Path, Path]] = []
    real_fsync = atomic_mod.fsync_file
    real_replace = os.replace

    def spy_fsync(p):
        seen_fsync.append(Path(p))
        return real_fsync(p)

    def spy_replace(src, dst):
        seen_replace.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(atomic_mod, "fsync_file", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)
    dst = tmp_path / "clean_dead_plan.json"
    cdp.write(plan, dst)
    mp = cdp.masks_path(dst)
    tag = f"{atomic_mod.host_tag()}.{os.getpid()}"
    assert any(p.name == f".{mp.name}.{tag}.tmp" for p in seen_fsync), seen_fsync
    assert any(src.name == f".{mp.name}.{tag}.tmp" and target == mp for src, target in seen_replace), seen_replace


def test_budget_without_a_plan_is_unchanged(tiny):
    model_dir, _, _ = tiny
    doc = cdp.json_part(cdp.scan(model_dir))
    same = {**doc, "layers": {"1": {**doc["layers"]["1"], "kept": [I] * 4}}}     # a plan in which no expert is narrower
    assert not cdp.shrinks(same) and cdp.shrinks(doc)
    info = inspect_model(model_dir)
    for other in (inspect_model(model_dir, clean_dead_plan=None), inspect_model(model_dir, clean_dead_plan=same)):
        assert other["units"] == info["units"]
        assert {k: v for k, v in other.items() if k != "settings"} == {k: v for k, v in info.items() if k != "settings"}
    for kw in ({"bpw": 4.0}, {"bpw": 2.5}, {"uniform_bits": 4}, {"target_gb": 0.0004}):
        base = automap.generate(model_dir, **kw)
        assert automap.generate(model_dir, **kw, clean_dead_plan=None) == base
        assert automap.generate(model_dir, **kw, clean_dead_plan=same) == base


def test_units_take_the_kept_widths(scanned):
    model_dir, _, _, plan = scanned
    full, clean = inspect_model(model_dir), inspect_model(model_dir, clean_dead_plan=plan)
    uf, uc = _expert_units(full), _expert_units(clean)
    # gate / up: kept rows in each half; down: kept columns.
    assert uf["gate_up"].numel == 4 * 2 * I * D and uc["gate_up"].numel == 2 * D * sum(KEPT)
    assert uc["gate_up"].out_rows == 2 * sum(KEPT) and uf["gate_up"].out_rows == 4 * 2 * I
    assert uc["gate_up"].expert_numels == tuple(2 * k * D for k in KEPT)
    assert uc["gate_up"].expert_overheads == tuple(2 * k * 4 + mem.sign_vector_bytes(2 * k) for k in KEPT)
    assert uc["gate_up"].overhead_bytes == sum(uc["gate_up"].expert_overheads)
    assert uc["down"].numel == D * sum(KEPT) and uf["down"].numel == 4 * D * I
    assert uc["down"].out_rows == uf["down"].out_rows == 4 * D
    assert uc["down"].overhead_bytes == uf["down"].overhead_bytes == sum(uc["down"].expert_overheads)
    # The sign vector of down's input has one bit per kept neuron.
    assert full["in_signs_bytes"] - clean["in_signs_bytes"] == sum(
        mem.sign_vector_bytes(I) - mem.sign_vector_bytes(k) for k in KEPT)
    # Everything that is not a routed expert is untouched.
    assert [u for u in clean["units"] if not u.is_expert] == [u for u in full["units"] if not u.is_expert]
    assert clean["clean_dead"]["expert_params_full"] - clean["clean_dead"]["expert_params_kept"] == 3 * D * REMOVED
    assert clean["clean_dead"]["experts_narrowed"] == 3


@pytest.mark.parametrize("kw", [{"uniform_bits": 4}, {"bpw": 4.0}, {"bpw": 2.5}])
def test_a_bpw_target_is_bits_per_remaining_weight_and_saves_exactly_the_removed_bytes(scanned, kw):
    model_dir, _, _, plan = scanned
    full, clean = inspect_model(model_dir), inspect_model(model_dir, clean_dead_plan=plan)
    gen = automap.generate(model_dir, **kw, clean_dead_plan=plan)
    groups, cs = gen["width_map"]["groups"], gen["summary"]["clean_dead"]
    got = _solve_bytes(clean["units"], groups)
    assert cs["solve_bytes"] == round(got) and "reinvest" not in cs and "align_blocks" not in cs
    # The same widths on the uncleaned units cost more by: the removed weights at their allocated width, the row
    # scales and output sign bits of the removed gate / up rows.
    w_gu, w_dn = (groups[_expert_units(full)[k].keys[0]] for k in ("gate_up", "down"))
    payload = 2 * REMOVED * D * _width_bits(w_gu) / 8.0 + REMOVED * D * _width_bits(w_dn) / 8.0
    scales = 2 * REMOVED * 4
    out_signs = sum(mem.sign_vector_bytes(2 * I) - mem.sign_vector_bytes(2 * k) for k in KEPT)
    assert _solve_bytes(full["units"], groups) - got == payload + scales + out_signs
    in_signs = sum(mem.sign_vector_bytes(I) - mem.sign_vector_bytes(k) for k in KEPT)
    assert in_signs == 64 and full["fixed_text_non_head_bytes"] - clean["fixed_text_non_head_bytes"] == in_signs
    if "uniform_bits" in kw:
        # Every width is fixed, so the whole plan differs from the uncleaned one by exactly these bytes.
        base = automap.generate(model_dir, **kw)
        assert base["width_map"] == gen["width_map"]
        assert _solve_bytes(full["units"], base["width_map"]["groups"]) - got == payload + scales + out_signs
    # Both averages are reported: over the stored weights and over the weights the model has.
    assert cs["removed_params"] == 3 * D * REMOVED
    assert cs["mapped_params_original"] - cs["mapped_params_stored"] == cs["removed_params"]
    assert cs["bpw_stored_weights"] == pytest.approx(gen["summary"]["predicted_bpw"], abs=1e-4)
    assert cs["bpw_original_weights"] == pytest.approx(
        cs["bpw_stored_weights"] * cs["mapped_params_stored"] / cs["mapped_params_original"], abs=2e-4)
    assert cs["expert_bpw_original_weights"] < cs["expert_bpw_stored_weights"]


def test_a_size_target_is_filled_and_gives_the_remaining_weights_more_bits(scanned):
    model_dir, _, _, plan = scanned
    full, clean = inspect_model(model_dir), inspect_model(model_dir, clean_dead_plan=plan)
    # The allocator moves a whole unit by one width at a time: that step is its own tolerance.
    ladder = sorted({_width_bits(w) for w in automap.WIDTH_ORDER_20})
    step = max(u.numel for u in clean["units"]) * max(b - a for a, b in zip(ladder, ladder[1:])) / 8.0
    for bpw in (2.5, 3.0, 4.0):
        gb = _size_gb(model_dir, bpw)       # the size of the uncleaned model at this many bits per weight
        base = automap.generate(model_dir, target_gb=gb)
        size = automap.generate(model_dir, target_gb=gb, clean_dead_plan=plan)
        rate = automap.generate(model_dir, bpw=bpw, clean_dead_plan=plan)
        tot_base = _solve_bytes(full["units"], base["width_map"]["groups"]) + full["fixed_text_non_head_bytes"]
        tot_size = _solve_bytes(clean["units"], size["width_map"]["groups"]) + clean["fixed_text_non_head_bytes"]
        tot_rate = _solve_bytes(clean["units"], rate["width_map"]["groups"]) + clean["fixed_text_non_head_bytes"]
        # the size is filled as without cleaning; the same bits per weight on the remaining weights give a smaller file
        assert abs(tot_size - tot_base) <= step, (bpw, tot_base, tot_size, step)
        assert tot_rate < tot_base - 0.9 * (3 * D * REMOVED * bpw / 8.0)
        cs_s, cs_r = size["summary"]["clean_dead"], rate["summary"]["clean_dead"]
        assert cs_s["bpw_stored_weights"] > cs_r["bpw_stored_weights"]
        assert cs_s["expert_bpw_stored_weights"] > cs_r["expert_bpw_stored_weights"]
        assert size["summary"]["target_bpw"] > base["summary"]["target_bpw"]        # more bits for what remains
        assert rate["summary"]["target_bpw"] == bpw
        print(f"bpw {bpw}: uncleaned {tot_base:.0f} B; cleaned at the same bpw {tot_rate:.0f} B "
              f"({cs_r['bpw_stored_weights']} stored / {cs_r['bpw_original_weights']} original bpw); cleaned at the same "
              f"size {tot_size:.0f} B ({cs_s['bpw_stored_weights']} / {cs_s['bpw_original_weights']} bpw)")


def _solve_bytes_per_expert(units, groups: dict, n_experts: int) -> float:
    """As ``_solve_bytes``, for a width map that gives every expert of a unit its own width."""
    tot = 0.0
    for u in units:
        if u.keys[0] in groups:
            tot += u.storage_bytes(groups[u.keys[0]])
            continue
        base, kind = u.keys[0].rsplit(".", 1)
        numels = u.expert_numels or (u.numel // n_experts,) * n_experts
        tot += sum(n * _width_bits(groups[f"{base}.{e}.{kind}"]) / 8.0 for e, n in enumerate(numels)) + u.overhead_bytes
    return tot


def test_per_expert_allocation_prices_every_expert_by_its_own_width(tmp_path: Path):
    from tests.test_global_per_expert_alloc import _make_moe_model, _make_moe_sens_20

    n_exp, width = 16, 256
    mdir = _make_moe_model(tmp_path / "moe", n_layers=4, n_experts=n_exp, I=width)      # stacked [E, 2I, D] experts
    sdir = _make_moe_sens_20(tmp_path / "sens", n_layers=4, n_experts=n_exp)
    kept = [256] * 4 + [128] * 12                                                       # hot experts are whole

    def plan_of(widths):
        return {"format": cdp.FORMAT, "mode": "zero",
                "layers": {str(l): {"full": width, "in_dim": D, "live": list(widths), "kept": list(widths)} for l in range(4)}}

    kw = dict(bpw=3.2, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True, expert_safe_floor=False,
              depth_rebalance_beta=0.0)
    base = automap.generate(mdir, **kw)
    assert automap.generate(mdir, **kw, clean_dead_plan=plan_of([width] * n_exp)) == base
    plan = plan_of(kept)
    full, clean = inspect_model(mdir), inspect_model(mdir, clean_dead_plan=plan)
    gu = next(u for u in clean["units"] if u.is_expert and u.expert_kind == "gate_up")
    assert gu.expert_numels == tuple(2 * k * D for k in kept) and gu.numel == 2 * D * sum(kept)
    none = automap.generate(mdir, **kw, clean_dead_plan=plan)
    b_base = _solve_bytes_per_expert(full["units"], base["width_map"]["groups"], n_exp)
    # the uncleaned plan's size as the request: the removed bytes go to the remaining weights
    kw_size = {**{k: v for k, v in kw.items() if k != "bpw"}, "target_gb": (b_base + full["fixed_text_non_head_bytes"]) / 1e9}
    base_size = automap.generate(mdir, **kw_size)
    size = automap.generate(mdir, **kw_size, clean_dead_plan=plan)
    # A size request also chooses the width of the output head, and its bytes count with the solved ones.
    head_sizes = {round(full["lm_head_unit"].storage_bytes(w)) for w in automap.WIDTH_ORDER_20}
    for gen in (none, size):
        assert gen["summary"]["solver"] == "global_per_expert_dp" and gen["summary"]["per_expert"] is True
        got = _solve_bytes_per_expert(clean["units"], gen["width_map"]["groups"], n_exp)
        if gen is none:
            assert gen["summary"]["clean_dead"]["solve_bytes"] == round(got)
        else:
            assert gen["summary"]["clean_dead"]["solve_bytes"] - round(got) in head_sizes
    b_base_size = _solve_bytes_per_expert(full["units"], base_size["width_map"]["groups"], n_exp)
    b_none = _solve_bytes_per_expert(clean["units"], none["width_map"]["groups"], n_exp)
    b_size = _solve_bytes_per_expert(clean["units"], size["width_map"]["groups"], n_exp)
    trunk = [u for u in clean["units"]]
    target_none = sum(u.numel for u in trunk) * 3.2 / 8.0 + sum(u.overhead_bytes for u in trunk)
    step = max(max(u.expert_numels or (u.numel,)) for u in trunk) * 1.0 / 8.0       # one expert, one bit wider
    assert target_none - step <= b_none <= target_none + step
    d_fixed = full["in_signs_bytes"] - clean["in_signs_bytes"]
    assert abs((b_size - d_fixed) - b_base_size) <= step, (b_base_size, b_size, d_fixed, step)
    cs_n, cs_s = none["summary"]["clean_dead"], size["summary"]["clean_dead"]
    assert cs_s["expert_bpw_stored_weights"] > cs_n["expert_bpw_stored_weights"]
    assert cs_n["bpw_stored_weights"] == pytest.approx(3.2, abs=0.02)
    assert cs_n["removed_params"] == 4 * 3 * D * 12 * 128
    print(f"per-expert, bpw 3.2: uncleaned {b_base:.0f} B; cleaned at the same bpw {b_none:.0f} B "
          f"({cs_n['bpw_stored_weights']} stored / {cs_n['bpw_original_weights']} original bpw); cleaned at the same size "
          f"{b_size:.0f} B ({cs_s['bpw_stored_weights']} / {cs_s['bpw_original_weights']} bpw)")
    # The per-layer (not global) per-expert search needs equal experts: a ragged unit keeps one width there.
    silo = automap.generate(mdir, **kw, per_expert_global=False, clean_dead_plan=plan)
    assert _solve_bytes(clean["units"], silo["width_map"]["groups"]) == silo["summary"]["clean_dead"]["solve_bytes"]


def test_the_weight_counts_cover_every_moe_layer_not_only_the_narrowed_ones(tmp_path: Path):
    from tests.test_global_per_expert_alloc import _make_moe_model

    n_exp, width = 4, 256
    mdir = _make_moe_model(tmp_path / "moe", n_layers=2, n_experts=n_exp, I=width)
    layer = lambda w: {"full": width, "in_dim": D, "live": [w] * n_exp, "kept": [w] * n_exp}   # noqa: E731
    plan = {"format": cdp.FORMAT, "mode": "zero", "layers": {"0": layer(width), "1": layer(width // 2)}}
    cs = automap.generate(mdir, uniform_bits=4, clean_dead_plan=plan)["summary"]["clean_dead"]
    per_layer = n_exp * 3 * D * width                       # gate, up and down of every expert
    assert (cs["layers"], cs["experts_narrowed"]) == (1, n_exp)
    assert (cs["expert_params_original"], cs["removed_params"]) == (2 * per_layer, per_layer // 2)
    assert cs["expert_params_stored"] == 2 * per_layer - per_layer // 2 and cs["removed_expert_fraction"] == 0.25
    assert cs["mapped_params_original"] - cs["mapped_params_stored"] == per_layer // 2


def test_a_plan_for_another_model_is_refused(scanned):
    model_dir, _, _, plan = scanned
    doc = cdp.json_part(plan)
    with pytest.raises(automap.AutoMapError, match="do not match the checkpoint headers"):
        inspect_model(model_dir, clean_dead_plan={**doc, "layers": {"1": {"full": 256, "live": [1] * 4, "kept": [128] * 4}}})
    with pytest.raises(automap.AutoMapError, match="do not match the checkpoint headers"):
        inspect_model(model_dir, clean_dead_plan={**doc, "layers": {"1": {"full": I, "live": [1] * 3, "kept": [128] * 3}}})
    with pytest.raises(automap.AutoMapError, match="which the checkpoint headers do not have"):
        inspect_model(model_dir, clean_dead_plan={**doc, "layers": {"0": doc["layers"]["1"]}})


def _fired_file(path: Path, fired: torch.Tensor, routed: list[int], key: str = "1") -> Path:
    """A share file of a sensitivity stage in which a neuron that fired carried its expert's whole output on some
    token (share 1) and one that did not has share 0."""
    save_file({f"share_max.{key}": fired.to(torch.float32), f"tokens.{key}": torch.tensor(routed, dtype=torch.int64)},
              str(path), metadata={"format": cds.SHARES_FORMAT})
    return path


def test_apply_shares_respects_the_floor_and_only_removes(tmp_path: Path, scanned):
    _, _, live, plan = scanned
    fired = torch.ones((4, I), dtype=torch.bool)
    fired[0, live[0].nonzero().flatten()[:200]] = False      # expert 0: 200 live neurons never fired -> 184 left
    fired[1] = False                                         # expert 1: too few routed tokens to be judged
    fired[2] = False                                         # expert 2: judged, nothing fired
    fired[3] = True                                          # expert 3: fired flags cannot revive a dead neuron
    f = _fired_file(tmp_path / cdp.SHARES_FILE, fired, [1000, 2 * D - 1, 2 * D, 10 ** 6])
    emp = cdp.apply_shares(plan, f, min_routed_tokens=2 * D)
    assert emp["mode"] == "empirical" and plan["mode"] == "zero"
    assert emp["layers"]["1"]["live"] == [184, 184, 0, 0]
    assert emp["layers"]["1"]["kept"] == [256, 256, 128, 128]            # never below one block
    assert emp["empirical"] == {"epsilon": 0.0, "weight_limit": 1e30, "experts_below_floor": 1, "min_routed_tokens": 2 * D,
                                "neurons_removed": 200 + 254, "unmeasured_layers": []}
    for e in range(4):
        new, old = emp[cdp.MASKS]["1"][e].bool(), plan[cdp.MASKS]["1"][e].bool()
        assert not bool((new & ~old).any())                              # only ever removes
        assert torch.equal(emp[cdp.STRUCTURAL]["1"][e].bool(), old)
    assert torch.equal(emp[cdp.MASKS]["1"][1], plan[cdp.MASKS]["1"][1])  # below the floor: structural result
    # Other floors; the default is one routed token.
    assert cdp.apply_shares(plan, f, min_routed_tokens=2 * D - 1)["layers"]["1"]["live"] == [184, 0, 0, 0]
    assert cdp.apply_shares(plan, f, min_routed_tokens=10 ** 7)["layers"] == plan["layers"]
    dflt = cdp.apply_shares(plan, f)
    assert dflt["layers"]["1"]["live"] == [184, 0, 0, 0] and dflt["empirical"]["min_routed_tokens"] == cd.DEFAULT_MIN_TOKENS == 1
    # An expert no token reached is not judged under any floor, and a floor below 1 is refused.
    none_routed = _fired_file(tmp_path / "none_routed.safetensors", torch.zeros((4, I)), [0] * 4)
    unjudged = cdp.apply_shares(plan, none_routed, min_routed_tokens=1)
    assert unjudged["layers"] == plan["layers"] and unjudged["empirical"]["experts_below_floor"] == 4
    for bad in (0, -1, False):
        with pytest.raises(cdp.CleanDeadPlanError, match="token floor .*: an integer of at least 1"):
            cdp.apply_shares(plan, f, min_routed_tokens=bad)
    for bad in (0.0, -1.0, float("inf"), "off"):
        with pytest.raises(cdp.CleanDeadPlanError, match="a finite number above 0$"):
            cdp.apply_shares(plan, f, weight_limit=bad)
    # The tightened plan round-trips with both mask sets, and the allocator takes it.
    p = cdp.write(emp, tmp_path / "clean_dead_plan.empirical.json")
    back = cdp.read(p, masks=True)
    assert back["layers"] == emp["layers"] and torch.equal(back[cdp.STRUCTURAL]["1"], plan[cdp.MASKS]["1"])
    assert cdp.read(p)["empirical"]["neurons_removed"] == 454
    # Missing or foreign files fail clearly; a plan without masks cannot be tightened.
    with pytest.raises(cdp.CleanDeadPlanError, match="not found"):
        cdp.apply_shares(plan, tmp_path / "absent.safetensors")
    with pytest.raises(cdp.CleanDeadPlanError, match="none of the plan's layers"):
        cdp.apply_shares(plan, _fired_file(tmp_path / "other.safetensors", fired, [1] * 4, key="7"))
    with pytest.raises(cdp.CleanDeadPlanError, match=r"needs share_max\.1 \[4, 384\]"):
        cdp.apply_shares(plan, _fired_file(tmp_path / "short.safetensors", fired[:3], [1] * 3))
    with pytest.raises(cdp.CleanDeadPlanError, match="no per-neuron masks"):
        cdp.apply_shares(cdp.json_part(plan), f)


def test_the_budget_reads_the_share_file_with_the_converters_checks(tmp_path: Path, scanned):
    _, _, _, plan = scanned
    text = tmp_path / "text.safetensors"
    text.write_text("not a share file\n")
    other = tmp_path / "other.safetensors"
    save_file({"share_max.1": torch.zeros((4, 384)), "tokens.1": torch.ones(4, dtype=torch.int64)}, str(other))
    f64 = tmp_path / "f64.safetensors"
    save_file({"share_max.1": torch.zeros((4, 384), dtype=torch.float64), "tokens.1": torch.ones(4, dtype=torch.int64)},
              str(f64), metadata={"format": cds.SHARES_FORMAT})
    for bad, said in ((text, "not a fitq.clean_dead_contrib/1 file"), (other, "not a fitq.clean_dead_contrib/1 file"),
                      (f64, "share_max torch.float64")):
        with pytest.raises(cdp.CleanDeadPlanError, match=said):
            cdp.apply_shares(plan, bad)


def test_empirical_plan_shrinks_the_budget_further(tmp_path: Path, scanned):
    model_dir, _, _, plan = scanned
    fired = torch.ones((4, I), dtype=torch.bool)
    fired[0, :300] = False
    emp = cdp.apply_shares(plan, _fired_file(tmp_path / cdp.SHARES_FILE, fired, [10 ** 4] * 4))
    assert emp["layers"]["1"]["kept"] == [128, 256, 256, 128]
    zero = automap.generate(model_dir, uniform_bits=4, clean_dead_plan=plan)["summary"]["clean_dead"]
    got = automap.generate(model_dir, uniform_bits=4, clean_dead_plan=emp)["summary"]["clean_dead"]
    assert got["mode"] == "empirical" and got["removed_params"] - zero["removed_params"] == 3 * D * 256
    assert got["solve_bytes"] < zero["solve_bytes"]


def test_fitq_plan_reports_both_averages_and_the_weight_counts(tmp_path: Path, tiny, capsys):
    from fitq import plan as fq_plan

    model_dir, _, _ = tiny
    assert fq_plan.main([str(model_dir), "--bpw", "3.0", "--json"]) == 0
    base = json.loads(capsys.readouterr().out)
    assert fq_plan.main([str(model_dir), "--bpw", "3.0", "--clean-dead", "none", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == base
    assert fq_plan.main([str(model_dir), "--bpw", "3.0", "--clean-dead", "zero", "--json"]) == 0
    cs = json.loads(capsys.readouterr().out)["summary"]["clean_dead"]
    assert cs["bpw_stored_weights"] == 3.0 and cs["bpw_original_weights"] < 3.0 and cs["removed_params"] == 3 * D * REMOVED
    # 4 experts of 3 x 64 x 384 weights; kept 384 + 256 + 256 + 128 neurons
    assert (cs["expert_params_original"], cs["expert_params_stored"], cs["removed_params"]) == (294912, 196608, 98304)
    assert cs["mapped_params_original"] - cs["mapped_params_stored"] == 98304
    # The table says which average is which, and how many weights are stored.
    capsys.readouterr()
    assert fq_plan.main([str(model_dir), "--bpw", "3.0", "--clean-dead", "zero"]) == 0
    out = capsys.readouterr()
    assert "bpw over stored weights" in out.out and "over original weights:" in out.out
    line = next(ln for ln in out.out.splitlines() if "routed-expert weights:" in ln)
    assert line.split("routed-expert weights:")[1].strip() == (
        "196,608 stored of 294,912 original (98,304 removed; all mapped weights: "
        f"{cs['mapped_params_stored']:,d} of {cs['mapped_params_original']:,d})")
    assert "reading routed-expert weights" in out.err or "clean-dead" in out.err       # the weights were scanned
    # a size request is filled: more bits per remaining weight than the uncleaned plan of that size
    gb = repr(_size_gb(model_dir, 3.0))
    assert fq_plan.main([str(model_dir), "--size", gb, "--json"]) == 0
    plain = json.loads(capsys.readouterr().out)["summary"]
    assert fq_plan.main([str(model_dir), "--size", gb, "--clean-dead", "zero", "--json"]) == 0
    sized = json.loads(capsys.readouterr().out)["summary"]
    assert sized["target_bpw"] > plain["target_bpw"]
    # the scan is the plan's only source: no option names a stored plan
    with pytest.raises(SystemExit):
        fq_plan.main([str(model_dir), "--bpw", "3.0", "--clean-dead", "zero", "--clean-dead-plan", str(tmp_path / "p.json")])


def test_fitq_plan_has_no_option_for_the_sensitivity_stage(tiny, capsys):
    from fitq import plan as fq_plan

    model_dir, _, _ = tiny
    with pytest.raises(SystemExit) as stop:      # fitq plan runs no sensitivity stage: not accepted and ignored
        fq_plan.main([str(model_dir), "--bpw", "3.0", "--record-shares"])
    assert stop.value.code == 2 and "unrecognized arguments: --record-shares" in capsys.readouterr().err


def test_fitq_plan_refuses_rule_options_that_cannot_apply(tiny, capsys):
    import argparse

    from fitq import plan as fq_plan

    model_dir, _, _ = tiny
    opts = dict(clean_dead="empirical", clean_dead_epsilon=None, clean_dead_weight_limit=None, clean_dead_min_tokens=None)

    def parse(**kw):
        return fq_plan._parse_clean_dead_options(argparse.Namespace(**{**opts, **kw}))

    # the rule's numbers belong to 'empirical'
    for mode in ("zero", "none"):
        for name, value in (("min_tokens", 5), ("epsilon", 0.0), ("weight_limit", 0.1)):
            flag = "--clean-dead-" + name.replace("_", "-")
            with pytest.raises(fq_plan.PlanError, match=f"^{flag}: only with --clean-dead empirical$"):
                parse(clean_dead=mode, **{f"clean_dead_{name}": value})
    assert parse(clean_dead="none") == {} and parse(clean_dead="zero") == {"clean_dead": "zero"}
    # a token floor below 1, a weight limit that is not a positive finite number, a negative epsilon
    for bad in (0, -3):
        with pytest.raises(fq_plan.PlanError, match=f"--clean-dead-min-tokens: token floor {bad}: an integer of at least 1"):
            parse(clean_dead_min_tokens=bad)
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(fq_plan.PlanError, match="--clean-dead-weight-limit: weight limit .*: a finite number above 0$"):
            parse(clean_dead_weight_limit=bad)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(fq_plan.PlanError, match="--clean-dead-epsilon .*: a finite number >= 0"):
            parse(clean_dead_epsilon=bad)
    assert parse() == {"clean_dead": "empirical"}                       # nothing given: every side uses its default
    assert parse(clean_dead_min_tokens=1, clean_dead_epsilon=0.0, clean_dead_weight_limit=0.25) == {
        "clean_dead": "empirical", "clean_dead_min_tokens": 1, "clean_dead_epsilon": 0.0, "clean_dead_weight_limit": 0.25}
    # through the command: exit code 2 and the reason
    capsys.readouterr()
    assert fq_plan.main([str(model_dir), "--bpw", "3.0", "--clean-dead", "zero", "--clean-dead-min-tokens", "5"]) == 2
    assert "only with --clean-dead empirical" in capsys.readouterr().err
    assert fq_plan.main([str(model_dir), "--bpw", "3.0", "--clean-dead", "empirical", "--clean-dead-min-tokens", "0"]) == 2
    assert "an integer of at least 1" in capsys.readouterr().err
    with pytest.raises(SystemExit):         # 'off' is not a number
        fq_plan.main([str(model_dir), "--bpw", "3.0", "--clean-dead", "empirical", "--clean-dead-weight-limit", "off"])


def test_drafter_experts_are_sized_at_their_kept_widths():
    from types import SimpleNamespace

    from fitq.budget.inspect_model import _clean_dead_mtp_shapes

    layers = {"mtp.0": {"full": 256, "kept": [256, 128]}, "5": {"full": 256, "kept": [128, 256]}}
    st = SimpleNamespace(
        experts_module="mlp.experts", drafting={"prefix": "mtp."},
        layer_of=lambda name: int(name.split(".")[2]) if name.startswith("model.layers.") else None,
    )
    kind = lambda _st, name: "down" if "down" in name else "gate_up"   # noqa: E731
    # Stacked tensors under the drafter prefix: one stored matrix per expert.
    assert _clean_dead_mtp_shapes("mtp.layers.0.mlp.experts.gate_up_proj", [2, 512, 64], st, layers, kind) == [[512, 64], [256, 64]]
    assert _clean_dead_mtp_shapes("mtp.layers.0.mlp.experts.down_proj", [2, 64, 256], st, layers, kind) == [[64, 256], [64, 128]]
    # A family whose drafter tensors are named "mtp_layers.<i>...": its drafting prefix is "mtp_".
    st_u = SimpleNamespace(experts_module="mlp.experts", drafting={"prefix": "mtp_"}, layer_of=lambda name: None)
    assert _clean_dead_mtp_shapes("mtp_layers.0.mlp.experts.down_proj", [2, 64, 256], st_u, layers, kind) == [[64, 256], [64, 128]]
    assert _clean_dead_mtp_shapes("mtp_layers.1.mlp.experts.down_proj", [2, 64, 256], st_u, layers, kind) is None
    # A drafter layer stored as one more decoder layer, one tensor per expert and projection.
    assert _clean_dead_mtp_shapes("model.layers.5.mlp.experts.0.up_proj.weight", [256, 64], st, layers, kind) == [[128, 64]]
    assert _clean_dead_mtp_shapes("model.layers.5.mlp.experts.1.down_proj.weight", [64, 256], st, layers, kind) == [[64, 256]]
    # Other tensors of the drafter, and layers the plan does not narrow, are left alone.
    assert _clean_dead_mtp_shapes("mtp.layers.0.self_attn.q_proj.weight", [64, 64], st, layers, kind) is None
    assert _clean_dead_mtp_shapes("mtp.layers.1.mlp.experts.down_proj", [2, 64, 256], st, layers, kind) is None
    assert _clean_dead_mtp_shapes("mtp.fc.weight", [64, 128], st, layers, kind) is None
    with pytest.raises(automap.AutoMapError, match="does not match 2 experts of width 256"):
        _clean_dead_mtp_shapes("mtp.layers.0.mlp.experts.down_proj", [3, 64, 256], st, layers, kind)


# ----------------------------------------------------------------------------------------------------------------------
# The budget's estimate for 'empirical': the converter's rule on the sensitivity stage's shares
# ----------------------------------------------------------------------------------------------------------------------
def _share_file(path: Path, share: torch.Tensor, routed: int, key: str = "1") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return _fired_file(path, share, [routed] * share.shape[0], key=key)


def test_the_budget_estimates_with_the_same_rule_and_epsilon(tmp_path: Path, scanned):
    _, _, live, plan = scanned
    g = torch.Generator().manual_seed(4)
    share = torch.rand((4, I), generator=g).pow(8.0)
    f = _share_file(tmp_path / "s" / cdp.SHARES_FILE, share, 10 ** 4)
    for eps in (0.0, 1e-3, 0.5):
        emp = cdp.apply_shares(plan, f, epsilon=eps)
        want = [int(live[e].sum()) - int(cd.marked(share[e], live[e], epsilon=eps, tokens=1, min_tokens=1).numel())
                for e in range(4)]
        assert emp["layers"]["1"]["live"] == want and emp["empirical"]["epsilon"] == eps
        assert emp["layers"]["1"]["kept"] == [cd.BLOCK * cd.kept_blocks(n, I) for n in want]
    dflt = cdp.apply_shares(plan, f)
    assert dflt["empirical"]["epsilon"] == cd.DEFAULT_EPSILON == 0.0
    assert dflt["layers"]["1"]["live"] == cdp.apply_shares(plan, f, epsilon=0.0)["layers"]["1"]["live"]
    assert cdp.apply_shares(plan, f, epsilon=1e-3)["empirical"]["neurons_removed"] > dflt["empirical"]["neurons_removed"]
    with pytest.raises(cdp.CleanDeadPlanError, match="epsilon must be"):
        cdp.apply_shares(plan, f, epsilon=-1.0)


def test_the_budget_applies_the_weight_limit_from_the_scanned_column_norms(tmp_path: Path, scanned, monkeypatch):
    from safetensors.torch import load_file

    model_dir, _, live, plan = scanned
    monkeypatch.setattr(cd, "DEFAULT_WEIGHT_LIMIT", 0.1)        # the real default (this file's fixture lifts it)
    # The scan keeps the down-column norms, and they survive the plan file (in the masks file, not in the JSON).
    t = load_file(str(model_dir / "model.safetensors"))
    for e in range(4):
        assert torch.equal(plan[cdp.NORMS]["1"][e], cd.column_norms(t[P + f"{e}.down_proj.weight"]))
    back = cdp.read(cdp.write(plan, tmp_path / "p" / "clean_dead_plan.json"), masks=True)
    assert torch.equal(back[cdp.NORMS]["1"], plan[cdp.NORMS]["1"]) and back[cdp.NORMS]["1"].dtype == torch.float32
    assert cdp.NORMS not in json.loads((tmp_path / "p" / "clean_dead_plan.json").read_text())
    # Expert 0 (every neuron live): 140 neurons never contributed; 130 of them have a column a thousand times smaller.
    silent = torch.arange(100, 240)
    norms = {"1": plan[cdp.NORMS]["1"].clone()}
    norms["1"][0, silent[:130]] *= 1e-3
    scaled = {**back, cdp.NORMS: norms}
    share = torch.ones((4, I))
    share[0, silent] = 0.0
    f = _share_file(tmp_path / "est" / cdp.SHARES_FILE, share, 1000)
    with_limit = cdp.apply_shares(scaled, f, epsilon=0.0)                   # the default limit, 0.1
    assert with_limit["empirical"]["weight_limit"] == 0.1
    want = list(LIVE)
    want[0] -= 130
    assert with_limit["layers"]["1"]["live"] == want
    loose = cdp.apply_shares(scaled, f, epsilon=0.0, weight_limit=1e30)     # every column small: the shares alone
    want_loose = list(LIVE)
    want_loose[0] -= 140
    assert loose["layers"]["1"]["live"] == want_loose and loose["empirical"]["weight_limit"] == 1e30
    assert cdp.apply_shares(scaled, f, epsilon=0.0, weight_limit=0.25)["empirical"]["weight_limit"] == 0.25
    assert torch.equal(cdp.structural_of(with_limit)[cdp.NORMS]["1"], norms["1"])
    # a plan without the norms cannot apply the limit (it is scanned again by 'fitq quantize')
    bare = {k: v for k, v in back.items() if k != cdp.NORMS}
    with pytest.raises(cdp.CleanDeadPlanError, match="carries no norms of the experts' down columns"):
        cdp.apply_shares(bare, f, epsilon=0.0)


def test_an_empirical_plan_is_not_taken_over_by_another_run(tmp_path: Path, scanned, capsys):
    model_dir, _, live, plan = scanned
    fired = torch.ones((4, I), dtype=torch.bool)
    fired[0, live[0].nonzero().flatten()[:200]] = False
    sens = tmp_path / "sens"
    sens.mkdir()
    emp = cdp.apply_shares(plan, _fired_file(sens / cdp.SHARES_FILE, fired, [1000] * 4))
    assert emp["layers"]["1"]["kept"] != plan["layers"]["1"]["kept"]
    stored = cdp.write(emp, tmp_path / "w" / cdp.EMPIRICAL_PLAN_NAME)
    want_zero = automap.generate(model_dir, uniform_bits=4, clean_dead_plan=plan)["summary"]["clean_dead"]
    # 'zero' with the empirical plan of an earlier run: priced from its structural masks.
    capsys.readouterr()
    back = cdp.for_allocation(stored, mode="zero")
    assert "starting again from its structural widths" in capsys.readouterr().err
    assert back["mode"] == "zero" and back["layers"] == plan["layers"] and "empirical" not in back
    assert torch.equal(back[cdp.MASKS]["1"], plan[cdp.MASKS]["1"])
    got = automap.generate(model_dir, uniform_bits=4, clean_dead_plan=str(stored), clean_dead_mode="zero")
    assert got["summary"]["clean_dead"] == want_zero
    # 'empirical' with other shares, or another floor, tightens the structural masks again.
    other = torch.ones((4, I), dtype=torch.bool)
    other[2] = False
    sens2 = tmp_path / "sens2"
    sens2.mkdir()
    f2 = _fired_file(sens2 / cdp.SHARES_FILE, other, [1000] * 4)
    again = cdp.for_allocation(stored, mode="empirical", sensitivity_dir=sens2)
    assert again["layers"] == cdp.apply_shares(plan, f2)["layers"] != emp["layers"]
    floor = cdp.for_allocation(stored, mode="empirical", sensitivity_dir=sens, min_routed_tokens=10 ** 6)
    assert floor["layers"] == plan["layers"] and floor["empirical"]["min_routed_tokens"] == 10 ** 6
    # Without its structural masks an empirical plan cannot serve another run.
    with pytest.raises(cdp.CleanDeadPlanError, match="carries no structural masks"):
        cdp.for_allocation(cdp.json_part(emp), mode="zero")
    with pytest.raises(automap.AutoMapError, match="carries no structural masks"):
        automap.generate(model_dir, uniform_bits=4, clean_dead_plan=cdp.json_part(emp), clean_dead_mode="empirical")


def test_an_empirical_estimate_says_what_it_is_and_what_a_size_target_does_with_it(tmp_path: Path, scanned, capsys):
    model_dir, _, live, plan = scanned
    sens = tmp_path / "sens"
    sens.mkdir()
    fired = torch.ones((4, I), dtype=torch.bool)
    fired[0, live[0].nonzero().flatten()[:200]] = False
    _fired_file(sens / cdp.SHARES_FILE, fired, [1000] * 4)
    both = "This is an estimate in both directions"
    size = "A --size target is filled from this estimate, so the package can end slightly above or below it"
    # without a sensitivity directory: the widths the weights alone leave, the bound no conversion exceeds
    bound = cdp.for_allocation(plan, mode="empirical")
    assert bound[cdp.PRICED] == cdp.BOUND == "structural_bound" and bound["layers"] == plan["layers"]
    assert capsys.readouterr().err == ""
    est = cdp.for_allocation(plan, mode="empirical", sensitivity_dir=sens)
    err = capsys.readouterr().err
    assert est[cdp.PRICED] == cdp.ESTIMATE == "phase1_estimate" and est["layers"]["1"]["live"][0] == LIVE[0] - 200
    assert both in err and "the package can be larger or smaller than planned" in err and size not in err
    cdp.for_allocation(plan, mode="empirical", sensitivity_dir=sens, size_target=True)
    err = capsys.readouterr().err
    assert both in err and size in err
    # the allocator: a size request says so, a bits-per-weight request does not
    gb = _size_gb(model_dir, 3.0)
    kw = dict(clean_dead_plan=plan, clean_dead_mode="empirical", sensitivity_dir=sens, alloc="fast")
    capsys.readouterr()
    by_rate = automap.generate(model_dir, bpw=3.0, **kw)
    assert size not in capsys.readouterr().err
    by_size = automap.generate(model_dir, target_gb=gb, **kw)
    assert size in capsys.readouterr().err
    cs_r, cs_s = by_rate["summary"]["clean_dead"], by_size["summary"]["clean_dead"]
    assert cs_r["priced_from"] == cs_s["priced_from"] == cdp.ESTIMATE
    assert cs_r["expert_params_stored"] == cs_s["expert_params_stored"] == 3 * D * (256 + 256 + 256 + 128)
    assert abs(cs_r["bpw_stored_weights"] - 3.0) <= 1e-4 and cs_s["bpw_stored_weights"] > cs_r["bpw_stored_weights"]
    # 'zero' never reads the shares, and says nothing
    assert cdp.for_allocation(plan, mode="zero", sensitivity_dir=sens)["layers"] == plan["layers"]
    assert capsys.readouterr().err == ""
    with pytest.raises(cdp.CleanDeadPlanError, match="did not write"):
        cdp.for_allocation(plan, mode="empirical", sensitivity_dir=tmp_path / "empty")


def test_written_bits_per_stored_weight_are_the_allocations(tmp_path: Path, tiny, cpu_trellis, capsys):
    """The allocation's ``bpw_stored_weights`` and ``expert_bpw_stored_weights`` against what the conversion wrote
    with the allocation's width map: the same numbers, since ``zero`` keeps exactly the planned widths."""
    model_dir, calib_dir, _live = tiny
    scan = cdp.scan(model_dir)
    got = automap.generate(model_dir, bpw=3.2, clean_dead_plan=cdp.json_part(scan))
    cs = got["summary"]["clean_dead"]
    wmap = tmp_path / "width_map.json"
    wmap.write_text(json.dumps(got["width_map"]))
    capsys.readouterr()
    out = _convert(tmp_path, model_dir, calib_dir, "bpw", ["--clean-dead", "zero", "--width-map", str(wmap)])
    log = capsys.readouterr().out
    run = json.loads((tmp_path / "work_bpw" / "run.json").read_text())["clean_dead"]
    assert (run["bpw_stored_weights"], run["expert_bpw_stored_weights"]) == (cs["bpw_stored_weights"], cs["expert_bpw_stored_weights"])
    assert (run["stored_weights"], run["expert_stored_weights"]) == (cs["mapped_params_stored"], cs["expert_params_stored"])
    assert (run["expert_weights"], run["expert_weights_written"]) == (cs["expert_params_original"], cs["expert_params_stored"])
    assert cs["bpw_stored_weights"] != cs["expert_bpw_stored_weights"] and len(set(got["width_map"]["groups"].values())) > 1
    assert not {"planned", "planned_disk_bytes", "blocks"} & set(run)
    assert (f"clean-dead zero: {cs['bpw_stored_weights']:.4f} bits per stored weight, routed experts alone "
            f"{cs['expert_bpw_stored_weights']:.4f} (over ") in log
    assert cd.bpw_line("zero", run) in log
    # the same numbers from the written manifest
    tens = json.loads((out / MANIFEST_NAME).read_text())["tensors"]
    assert cd.stored_bpw(tens)["bpw_stored_weights"] == cs["bpw_stored_weights"]
    # the allocation's result file carries nothing for 'zero', and the share file's digest for 'empirical'
    assert cdp.plan_map_record({}, got["summary"]) == {}
    assert cdp.plan_map_record({"clean_dead_plan": "p", "clean_dead_mode": "zero"}, got["summary"]) == {}
    assert cdp.plan_map_record({"clean_dead_plan": "p", "clean_dead_mode": "empirical", "sensitivity_dir": str(tmp_path)},
                               got["summary"]) == {"shares_sha256": None}


def test_the_sensitivity_stage_records_shares_when_asked_or_needed():
    from fitq.budget import fisher_stage

    assert fisher_stage.record_shares_argv({"clean_dead": "empirical"}) == ["--record-shares"]
    assert fisher_stage.record_shares_argv({"record_shares": True, "clean_dead": "none"}) == ["--record-shares"]
    assert fisher_stage.record_shares_argv({"clean_dead": "zero"}) == [] and fisher_stage.record_shares_argv({}) == []
