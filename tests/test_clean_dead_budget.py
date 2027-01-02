# SPDX-License-Identifier: Apache-2.0
"""--clean-dead zero in the bit budget: the kept expert widths are known before the allocation and priced exactly."""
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
    assert cdp.plan_map_record({}, got["summary"]) == {}
    assert cdp.plan_map_record({"clean_dead_plan": "p", "clean_dead_mode": "zero"}, got["summary"]) == {}
