# SPDX-License-Identifier: Apache-2.0
"""--clean-dead empirical, the weight condition (``--clean-dead-weight-limit``): a neuron goes only when its output
share is small AND its down column is small against its expert's reference norm."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from fitq.convert import clean_dead as cd
from fitq.convert import clean_dead_shares as cds
from tests.test_clean_dead_convert import _convert, _file_hashes, tiny  # noqa: F401  (fixture)
from tests.test_clean_dead_empirical import I, P, _shares_file, planted  # noqa: F401  (fixture)
from tests.test_clean_dead_phases import _widths
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _base_driver_argv,
    _run_driver,
    _stub_transformers_version_if_missing,
    cpu_trellis,
)


# No command can leave the weight condition out. Where a test needs what the shares alone decide, it gives a limit
# so high that every neuron with a non-zero down column counts as small (the expert's reference norm must be above
# zero for that; a neuron with an all-zero column is dead by its weights anyway).
EVERY_COLUMN = "1e30"


def _mark(share, live, eps, norm, limit):
    return cd.marked(share, live, epsilon=eps, tokens=1, min_tokens=1, down_norm=norm, weight_limit=limit).tolist()


def test_the_reference_is_the_sorted_norm_at_ceil_090_n_minus_1():
    assert cd.norm_reference(torch.tensor([3.0, 1.0, 10.0, 2.0, 9.0, 4.0, 8.0, 5.0, 7.0, 6.0])) == 9.0     # index 8 of 10
    assert cd.norm_reference(torch.arange(11.0)) == 9.0             # ceil(9.9) - 1 = 9
    assert cd.norm_reference(torch.arange(20.0)) == 17.0            # ceil(18) - 1 = 17
    assert [cd.norm_reference(torch.arange(1.0, n + 1.0)) for n in (1, 2, 3)] == [1.0, 2.0, 3.0]
    assert cd.norm_reference(torch.zeros(0)) == 0.0
    down = torch.tensor([[3.0, 0.0, 1.0], [4.0, 0.0, 0.0]])
    assert cd.column_norms(down).tolist() == [5.0, 0.0, 1.0] and cd.column_norms(down.to(torch.bfloat16)).dtype == torch.float32
    assert cd.small_columns(torch.tensor([5.0, 0.0, 1.0]), 0.5).tolist() == [False, True, True]    # reference 5
    assert cd.weight_limit(None) == cd.DEFAULT_WEIGHT_LIMIT == 0.1
    assert cd.weight_limit("0.25") == 0.25 and cd.weight_limit(3) == 3.0
    for bad in ("0", "-1", "nan", "inf", "x", "off", True):      # no value switches the condition off
        with pytest.raises(cd.CleanDeadError, match="a finite number above 0$"):
            cd.weight_limit(bad)


def test_a_neuron_goes_only_with_a_small_share_and_a_small_column():
    #             0     1     2     3     4     5     6     7     8     9
    share = torch.tensor([0.0, 0.0, 0.5, 0.5, 2e-4, 3e-4, 4e-4, 0.5, 0.5, 0.5])
    norm = torch.tensor([1.0, 0.01, 0.01, 1.0, 1.0, 0.01, 0.01, 1.0, 1.0, 1.0])           # reference 1.0
    live = torch.ones(10, dtype=torch.bool)
    # 0: never fired, a normal column -> stays.  1: never fired, tiny column -> goes.
    # 2: tiny column, carries half the output -> stays.
    assert _mark(share, live, 0.0, norm, 0.1) == [1]
    assert _mark(share, live, 0.0, norm, None) == [0, 1]             # the shares alone (the report's count only)
    # The limit decides who competes for epsilon before the shares are summed: neuron 4 (2e-4, a normal column)
    # neither goes nor uses up the budget, so 5 and 6 (3e-4 + 4e-4) fit into 7.5e-4. By the shares alone 4 and 5 go
    # and 6 does not fit.
    assert _mark(share, live, 7.5e-4, norm, 0.1) == [1, 5, 6]
    assert _mark(share, live, 7.5e-4, norm, None) == [0, 1, 4, 5]
    assert _mark(share, live, 7.5e-4, norm, 1e-3) == []              # no column is below a thousandth of the reference
    assert _mark(share, live, 1e30, norm, 0.1) == [1, 5, 6, 2]     # epsilon without bound: every small column
    # a neuron that is not live is never marked, whatever its column
    dead = live.clone()
    dead[1] = False
    assert _mark(share, dead, 0.0, norm, 0.1) == []
    # under the token floor nothing is marked with either condition
    assert cd.marked(share, live, epsilon=1e30, tokens=3, min_tokens=4, down_norm=norm, weight_limit=0.1).numel() == 0
    with pytest.raises(cd.CleanDeadError, match="needs the norms"):
        cd.marked(share, live, epsilon=0.0, tokens=1, min_tokens=1, weight_limit=0.1)
    rep = cd.mark_report(share, live, epsilon=7.5e-4, tokens=1, min_tokens=1, down_norm=norm, weight_limit=0.1, marked_n=3)
    assert rep == {"reference": 1.0, "judged": True, "share": 4, "weight": 4, "both": 3}
    # a limit above every column: the count by the weights is every live neuron, and the shares decide
    wide = cd.mark_report(share, live, epsilon=7.5e-4, tokens=1, min_tokens=1, down_norm=norm, weight_limit=1e30, marked_n=4)
    assert wide == {"reference": 1.0, "judged": True, "share": 4, "weight": 10, "both": 4}
    assert _mark(share, live, 7.5e-4, norm, 1e30) == _mark(share, live, 7.5e-4, norm, None)
    low = cd.mark_report(share, live, epsilon=7.5e-4, tokens=3, min_tokens=4, down_norm=norm, weight_limit=0.1, marked_n=0)
    assert low == {"reference": 1.0, "judged": False, "share": 0, "weight": 0, "both": 0}


@pytest.mark.parametrize("width", [1, 2, 3, 128])
def test_zero_columns_and_tiny_experts_do_not_crash(width: int):
    share = torch.zeros(width)
    live = torch.ones(width, dtype=torch.bool)
    assert cd.norm_reference(torch.zeros(width)) == 0.0
    assert _mark(share, live, 1.0, torch.zeros(width), 0.1) == []          # nothing is below 0.1 x 0
    norm = torch.ones(width)
    norm[0] = 1e-6
    assert _mark(share, live, 1.0, norm, 0.1) == ([0] if width > 1 else [])   # one neuron: it is its own reference
    # through rounding's selection: an expert whose down columns are all zero is dead by its weights
    if width == 128:
        ex = type("Ex", (), {})()
        ex.down_proj, ex.gate_up_proj, ex.act_fn = torch.zeros((1, 8, width)), torch.ones((1, 2 * width, 8)), None
        ctx = type("Ctx", (), {})()
        ctx.clean_dead, ctx.clean_dead_sel, ctx.clean_dead_report = "empirical", {}, {}
        ctx.clean_dead_shares, ctx.clean_dead_epsilon, ctx.clean_dead_weight_limit = {"L.x.0": cd.Measured(share, 9, 1)}, 0.0, 0.1
        order, kept = cd.expert_selection(ctx, ex, "L.x", 0)
        assert order.numel() == 0 and kept == cd.BLOCK
        assert ctx.clean_dead_report["L.x.0"] == {"reference": 0.0, "judged": True, "share": 0, "weight": 0, "both": 0, "dropped": 0}


@pytest.fixture
def limited(tmp_path: Path, planted):
    """The planted model with down columns scaled so that, in expert ``a``, 130 of its 140 silent neurons and 5 of
    its firing neurons have a column a thousand times smaller than the rest. Expert ``b`` (every neuron silent)
    keeps its normal columns."""
    model_dir, calib_dir, spy, plan = planted
    a = plan["a"]
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    planted_set = set(torch.cat([plan["silent"], plan["once"], plan["dead"]]).tolist())
    firing = torch.tensor([j for j in range(I) if j not in planted_set][:5])
    tiny = torch.cat([plan["silent"][:130], firing])
    t[P + f"{a}.down_proj.weight"][:, tiny] *= 1e-3
    save_file(t, str(f))
    sens = tmp_path / "sens"
    sens.mkdir()
    _shares_file(sens / cds.SHARES_FILE, torch.zeros((4, I)), 1000)      # the conversion's own pass decides
    argv = ["--clean-dead", "empirical", "--clean-dead-shares", str(sens), "--clean-dead-epsilon", "0", *plan["floor_argv"]]
    return model_dir, calib_dir, spy, {**plan, "tiny_silent": plan["silent"][:130], "tiny_firing": firing}, argv


def test_conversion_keeps_what_either_condition_protects_and_reports_exact_counts(tmp_path: Path, limited, capsys):
    model_dir, calib_dir, spy, plan, argv = limited
    a, b = plan["a"], plan["b"]
    capsys.readouterr()
    out = _convert(tmp_path, model_dir, calib_dir, "limit", argv + ["--clean-dead-weight-limit", "0.1"])
    log = capsys.readouterr().out
    # a: 374 live by weights, 130 silent with a tiny column go -> 244 live, 2 blocks, 12 of the marked come back.
    # b: every neuron silent but with normal columns -> stays whole. The other two are under the token floor.
    want = [I] * 4
    want[a] = 256
    assert _widths(out) == want
    assert bool((spy.shares[a][plan["tiny_firing"]] > 0).all())              # tiny columns that contribute: kept
    run = json.loads((tmp_path / "work_limit" / "run.json").read_text())["clean_dead"]
    rule = run["rule"]
    assert {k: rule[k] for k in cd.RULE_COUNTS} == {"share": 140 + I, "weight": 135, "both": 130, "dropped": 118}
    lay = rule["layers"]["1"]
    assert {k: lay[k] for k in cd.RULE_COUNTS} == {"share": 140 + I, "weight": 135, "both": 130, "dropped": 118}
    t = load_file(str(model_dir / "model.safetensors"))
    for e in range(4):
        ref = cd.norm_reference(cd.column_norms(t[P + f"{e}.down_proj.weight"]))
        assert lay["reference"][str(e)] == ref > 0
    per = {e: json.loads((tmp_path / "work_limit" / "run.json").read_text())["stats"][f"{P}{e}.down"].get("clean_dead_rule")
           for e in range(4)}
    assert {k: per[a][k] for k in cd.RULE_COUNTS} == {"share": 140, "weight": 135, "both": 130, "dropped": 118}
    assert {k: per[b][k] for k in cd.RULE_COUNTS} == {"share": I, "weight": 0, "both": 0, "dropped": 0}
    assert all({k: per[e][k] for k in cd.RULE_COUNTS} == dict.fromkeys(cd.RULE_COUNTS, 0) for e in range(4) if e not in (a, b))
    # judged: a (130 marked) and b (nothing marked: it could only lose neurons dead by its weights); two below the floor
    assert (rule["experts_nothing_marked"], rule["experts_below_floor"]) == (1, 2) == (lay["experts_nothing_marked"], lay["experts_below_floor"])
    counts = (f"the shares alone allow {140 + I} neurons, the weight limit alone 135, both 130; 118 dropped after "
              "rounding to blocks; nothing marked in 1 judged experts (2 below the token floor)")
    assert f"clean-dead empirical: layer 1: {counts}" in log
    assert f"clean-dead empirical: on the calibration tokens, {counts}" in log
    assert f"epsilon 0, weight limit 0.1, token floor {plan['floor']};" in log
    recipe = json.loads((out / "fitq_manifest.json").read_text())["meta"]["recipe"]["clean_dead"]
    assert recipe["weight_limit"] == 0.1 and recipe["epsilon"] == 0.0
    assert "rule" not in json.dumps(json.loads((out / "fitq_manifest.json").read_text())["meta"].get("ragged_expert_intermediate"))

    # the default is 0.1: the same package without the option
    dflt = _convert(tmp_path, model_dir, calib_dir, "default", argv)
    assert _file_hashes(dflt)["model.safetensors"] == _file_hashes(out)["model.safetensors"]

    # resume with another limit is refused; with the same one it is taken
    def resume(limit: str) -> None:
        _run_driver([x for x in _base_driver_argv(model_dir, calib_dir, tmp_path / "out_again", tmp_path / "work_limit",
                                                  extra=argv + ["--clean-dead-weight-limit", limit])
                     if x != "--allow-split-groups"])

    with pytest.raises(SystemExit, match="written by another configuration.*recipe"):
        resume("0.2")
    with pytest.raises(SystemExit, match="--clean-dead-weight-limit: weight limit 0.0: a finite number above 0$"):
        resume("0")
    resume("0.1")
    assert _widths(tmp_path / "out_again") == want


def test_two_outputs_of_one_run_get_the_cut_of_their_own_single_runs(tmp_path: Path, limited, capsys):
    """``--also-out``: the shares are measured once and the selection is made once, before the outputs separate."""
    from tests.test_multi_output_convert import _assert_checkpoints_0bit_identical

    model_dir, calib_dir, spy, plan, argv = limited
    argv = argv + ["--clean-dead-epsilon", "1e-6", "--clean-dead-weight-limit", "0.1"]
    want = [I] * 4
    want[plan["a"]] = 256
    second = tmp_path / "out_second"
    multi = _convert(tmp_path, model_dir, calib_dir, "multi", argv + ["--also-out", f"{second}=fq3"])
    log = capsys.readouterr().out
    assert log.count("both 130; 118 dropped after rounding to blocks") >= 2
    solo = _convert(tmp_path, model_dir, calib_dir, "solo", argv)
    solo3 = _convert(tmp_path, model_dir, calib_dir, "solo3", argv + ["--bits", "3"])
    for one, alone in ((multi, solo), (second, solo3)):
        assert _widths(one) == _widths(alone) == want
        _assert_checkpoints_0bit_identical(alone, one)
        assert _file_hashes(one)["model.safetensors"] == _file_hashes(alone)["model.safetensors"]
        rec = json.loads((one / "fitq_manifest.json").read_text())["meta"]["recipe"]["clean_dead"]
        assert rec["epsilon"] == 1e-6 and rec["weight_limit"] == 0.1


def test_the_refill_prefers_the_larger_column_among_equal_shares():
    share = torch.tensor([0.0, 0.0, 0.0, 2e-4, 0.0, 0.0, 2e-4])
    norm = torch.tensor([0.3, 0.9, 0.3, 0.1, 0.5, 0.9, 0.2])
    marked = torch.tensor([5, 0, 3, 1, 6, 2, 4])
    # largest share first (6 before 3 by its column), then the columns 0.9, 0.9 (lowest index first), 0.5, 0.3, 0.3
    assert cd.refill_order(share, marked, norm).tolist() == [6, 3, 1, 5, 4, 0, 2]
    assert cd.refill_order(share, marked).tolist() == [3, 6, 0, 1, 2, 4, 5]             # no norms: neuron order
    assert cd.refill_order(share, marked, torch.ones(7)).tolist() == [3, 6, 0, 1, 2, 4, 5]     # equal norms as well
    # through rounding's selection: 130 never-fired neurons with small columns, 2 of them come back into the last block
    width = 2 * cd.BLOCK
    g = torch.Generator().manual_seed(3)
    ex = type("Ex", (), {})()
    ex.down_proj, ex.gate_up_proj, ex.act_fn = torch.randn((1, 16, width), generator=g), torch.randn((1, 2 * width, 16), generator=g), None
    quiet = torch.randperm(width, generator=g)[:130]
    ex.down_proj[0][:, quiet] *= 1e-3 * (1.0 + torch.rand(130, generator=g))
    sh = torch.ones(width)
    sh[quiet] = 0.0
    kept = {}
    for limit in (0.1, 1e30):                   # the order is the same when every column counts as small
        ctx = type("Ctx", (), {})()
        ctx.clean_dead, ctx.clean_dead_sel, ctx.clean_dead_report = "empirical", {}, {}
        ctx.clean_dead_shares, ctx.clean_dead_epsilon, ctx.clean_dead_weight_limit = {"L.x.0": cd.Measured(sh, 9, 1)}, 0.0, limit
        order, w = cd.expert_selection(ctx, ex, "L.x", 0)
        assert w == cd.BLOCK and order.numel() == cd.BLOCK
        kept[limit] = sorted(set(order.tolist()) & set(quiet.tolist()))
        assert ctx.clean_dead_report["L.x.0"]["dropped"] == 128
    norms = cd.column_norms(ex.down_proj[0])
    best = quiet[torch.argsort(norms[quiet], descending=True)[:2]]
    assert kept[0.1] == kept[1e30] == sorted(best.tolist())


def test_exact_zeros_go_as_in_zero_and_a_low_reference_only_cuts_less(tmp_path: Path, planted):
    """More than 90 % zero down columns: the reference is 0, the rule marks nothing and the expert keeps exactly its
    ``zero`` width. A 90th percentile among tiny columns: fewer neurons have a small column than without them."""
    model_dir, calib_dir, spy, plan = planted
    a, b = plan["a"], plan["b"]
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    zeros = torch.randperm(I, generator=torch.Generator().manual_seed(5))[:350]        # 91 % of expert b
    t[P + f"{b}.down_proj.weight"][:, zeros] = 0.0
    rest = [j for j in range(I) if j not in set(plan["dead"].tolist())]
    t[P + f"{a}.down_proj.weight"][:, torch.tensor(rest[:350])] *= 1e-3                 # expert a: 350 tiny columns
    save_file(t, str(f))
    assert cd.norm_reference(cd.column_norms(t[P + f"{b}.down_proj.weight"])) == 0.0
    sens = tmp_path / "sens"
    sens.mkdir()
    _shares_file(sens / cds.SHARES_FILE, torch.zeros((4, I)), 1000)
    argv = ["--clean-dead", "empirical", "--clean-dead-shares", str(sens), "--clean-dead-epsilon", "0", *plan["floor_argv"]]
    zero = _widths(_convert(tmp_path, model_dir, calib_dir, "zero", ["--clean-dead", "zero"]))
    on = _convert(tmp_path, model_dir, calib_dir, "on", argv + ["--clean-dead-weight-limit", "0.1"])
    wide = _convert(tmp_path, model_dir, calib_dir, "wide", argv + ["--clean-dead-weight-limit", EVERY_COLUMN])
    assert zero[b] == 128 and zero[a] == I                  # b: 34 live neurons; a: 374
    assert _widths(on)[b] == zero[b] == 128
    rule = {tag: json.loads((tmp_path / f"work_{tag}" / "run.json").read_text())["stats"] for tag in ("on", "wide")}
    rb = rule["on"][f"{P}{b}.down"]["clean_dead_rule"]
    assert (rb["reference"], rb["share"], rb["weight"], rb["both"]) == (0.0, 34, 0, 0)      # every live neuron is silent
    ra, ra_wide = (rule[tag][f"{P}{a}.down"]["clean_dead_rule"] for tag in ("on", "wide"))
    # a: the 90th percentile (element 345 of 384) lies among the 350 tiny columns, so only some of them are below a
    # tenth of it, and the limit keeps silent neurons that the shares alone would let go.
    assert 0 < ra["reference"] < 1e-2 and ra["weight"] < 350 and ra["both"] < ra_wide["both"] == ra_wide["share"] == ra["share"]
    assert _widths(on)[a] >= _widths(wide)[a]
    # a reference of 0 stays 0 under any limit: expert b keeps its zero width there too
    assert _widths(wide)[b] == zero[b]


def _layer_shares(path: Path, layers: dict) -> Path:
    """A sensitivity stage's share file: ``{layer key: share [E, I]}``, many tokens for every expert."""
    from fitq.budget import expert_contrib

    accs = {}
    for key, share in layers.items():
        tokens = torch.full((share.shape[0],), 10 ** 4, dtype=torch.long)
        accs[key] = expert_contrib.of_state({"max": share.float(), "sumsq": share.double().square() * tokens[:, None], "tokens": tokens})
    return expert_contrib.save_file(path / cds.SHARES_FILE, accs)


@pytest.mark.parametrize("drafter_shares", [False, True])
def test_a_drafter_layer_without_shares_is_cut_by_exact_zeros_in_every_output(tmp_path: Path, cpu_trellis, capsys, drafter_shares: bool):
    """A model with a drafter block. The share file of the sensitivity stage holds the decoder layers only: the
    drafter's experts then get exactly what ``--clean-dead zero`` gives them, in a single run and in every output
    of a run with ``--also-out`` (the block is rounded once for all of them). With shares for the drafter layer the
    rule cuts there too, and the outputs still equal their single runs."""
    pytest.importorskip("transformers.models.qwen3_5_moe")
    from fitq.format.container import read as fitq_read
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir
    from tests.test_multi_output_convert import _assert_checkpoints_0bit_identical

    W = 256
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "model", I=W)
    calib_dir = _make_calib_dir(tmp_path / "calib")
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    g = torch.Generator().manual_seed(9)
    cols = torch.randperm(W, generator=g)[:140]
    for name in ("mtp.layers.0.mlp.experts.down_proj", "model.language_model.layers.1.mlp.experts.down_proj"):
        assert tuple(t[name].shape) == (4, 64, W)
        t[name][0][:, cols[:130]] = 0.0          # expert 0: 130 zero columns, one block by the weights alone
        t[name][1][:, cols] *= 1e-3              # expert 1: 140 tiny columns that the rule can cut, zero cannot
    save_file(t, str(f))
    sens = tmp_path / "sens"
    sens.mkdir()
    held = {"0": torch.zeros((4, W)), "1": torch.zeros((4, W)), **({"mtp.0": torch.zeros((4, W))} if drafter_shares else {})}
    _layer_shares(sens, held)
    base = ["--mtp", "packed4", "--vision", "int8row"]
    emp = base + ["--clean-dead", "empirical", "--clean-dead-shares", str(sens), "--clean-dead-epsilon", "0.05",
                  "--clean-dead-min-tokens", "1", "--clean-dead-weight-limit", "0.1"]
    zero = _convert(tmp_path, model_dir, calib_dir, "zero", base + ["--clean-dead", "zero"])
    capsys.readouterr()
    solo = _convert(tmp_path, model_dir, calib_dir, "solo", emp)
    log = capsys.readouterr().out
    second = tmp_path / "out_second"
    multi = _convert(tmp_path, model_dir, calib_dir, "multi", emp + ["--also-out", f"{second}=fq3"])
    log_multi = capsys.readouterr().out
    solo3 = _convert(tmp_path, model_dir, calib_dir, "solo3", emp + ["--bits", "3"])

    def tensors(out: Path) -> dict:
        return json.loads((out / "fitq_manifest.json").read_text())["tensors"]

    def width(out: Path, prefix: str, e: int) -> int:
        return int(tensors(out)[f"{prefix}.mlp.experts.{e}.down"]["shape"][1])

    trunk, drafter = "model.language_model.layers.1", "mtp.layers.0"
    assert [width(zero, drafter, e) for e in range(4)] == [128, W, W, W] == [width(zero, trunk, e) for e in range(4)]
    # the decoder layer has shares: its expert 1 loses the block of tiny columns
    assert [width(solo, trunk, e) for e in range(4)] == [128, 128, W, W]
    want_drafter = [128, 128, W, W] if drafter_shares else [128, W, W, W]
    drafter_names = sorted(n for n in tensors(zero) if n.startswith(drafter + ".mlp.experts."))
    assert len(drafter_names) == 8
    for out in (solo, multi, second, solo3):
        assert [width(out, drafter, e) for e in range(4)] == want_drafter
        if not drafter_shares:      # the stored records of the drafter experts are the ones of the zero run
            with fitq_read(out) as r, fitq_read(zero) as rz:
                for n in drafter_names:
                    assert tensors(out)[n] == tensors(zero)[n], n
                    assert torch.equal(r.weight(n), rz.weight(n)), n
    rule = json.loads((tmp_path / "work_solo" / "run.json").read_text())["clean_dead"]["rule"]
    line = "output shares do not hold layer mtp.0; its 4 experts keep their structural width"
    told = "clean-dead empirical: no output shares for layer(s) mtp.0: only neurons dead by their weights were removed there"
    if drafter_shares:
        assert rule["layers_without_shares"] == [] and line not in log and told not in log_multi
    else:
        assert rule["layers_without_shares"] == ["mtp.0"] and "mtp.0" not in rule["layers"] and line in log and told in log
        assert log_multi.count(told) == 2          # said for both outputs of the run with two
    # each output of the run with two outputs is the package of its own single run
    for one, alone in ((multi, solo), (second, solo3)):
        _assert_checkpoints_0bit_identical(alone, one)
        assert _file_hashes(one)["model.safetensors"] == _file_hashes(alone)["model.safetensors"]


# ----------------------------------------------------------------------------------------------------------------------
# The defaults and the token floor
# ----------------------------------------------------------------------------------------------------------------------
def test_the_defaults_are_the_limits_that_run_and_that_the_package_records(tmp_path: Path, limited, capsys):
    model_dir, calib_dir, _spy, _plan, argv = limited
    assert (cd.DEFAULT_EPSILON, cd.DEFAULT_WEIGHT_LIMIT, cd.DEFAULT_MIN_TOKENS) == (0.0, 0.1, 1)
    base = argv[:argv.index("--clean-dead-epsilon")]            # the mode and the share file, no limit given
    assert base[:2] == ["--clean-dead", "empirical"] and len(base) == 4

    def recipe(out: Path) -> dict:
        return json.loads((out / "fitq_manifest.json").read_text())["meta"]["recipe"]["clean_dead"]

    capsys.readouterr()
    plain = _convert(tmp_path, model_dir, calib_dir, "plain", base)
    assert "epsilon 0, weight limit 0.1, token floor 1;" in capsys.readouterr().out
    got = recipe(plain)
    assert got["mode"] == "empirical" and (got["epsilon"], got["weight_limit"], got["min_tokens"]) == (0.0, 0.1, 1)
    assert sorted(got) == ["epsilon", "min_tokens", "mode", "shares_sha256", "weight_limit"]

    # the same three numbers given by hand: the same weights and the same record
    named = _convert(tmp_path, model_dir, calib_dir, "named", base + [
        "--clean-dead-epsilon", "0", "--clean-dead-weight-limit", "0.1", "--clean-dead-min-tokens", "1"])
    assert recipe(named) == got
    weights = ("model.safetensors", "model.safetensors.index.json")
    assert {k: v for k, v in _file_hashes(named).items() if k in weights} == \
        {k: v for k, v in _file_hashes(plain).items() if k in weights}

    # explicit positive --clean-dead-epsilon remains opt-in and marks small-share firing neurons that default 0 keeps
    capsys.readouterr()
    optin = _convert(tmp_path, model_dir, calib_dir, "optin", base + ["--clean-dead-epsilon", "0.05"])
    assert "epsilon 0.05, weight limit 0.1, token floor 1;" in capsys.readouterr().out
    assert recipe(optin)["epsilon"] == 0.05
    plain_both = json.loads((tmp_path / "work_plain" / "run.json").read_text())["clean_dead"]["rule"]["both"]
    optin_both = json.loads((tmp_path / "work_optin" / "run.json").read_text())["clean_dead"]["rule"]["both"]
    assert optin_both > plain_both

    # and they decide: a limit that lets every column through, or a floor no expert reaches, gives other widths
    loose = _convert(tmp_path, model_dir, calib_dir, "loose", base + ["--clean-dead-weight-limit", EVERY_COLUMN])
    high = _convert(tmp_path, model_dir, calib_dir, "high", base + ["--clean-dead-min-tokens", str(10 ** 9)])
    zero = _convert(tmp_path, model_dir, calib_dir, "zero", ["--clean-dead", "zero"])
    assert _widths(loose) != _widths(plain) != _widths(high)
    assert _widths(high) == _widths(zero)                       # nothing judged: only the exact zeros go


def test_an_expert_no_token_reached_is_never_marked_whatever_the_floor():
    """Without a single routed token there is no measurement: every share is 0, and the weight limit alone must
    not remove a neuron. With one token the same shares and columns are judged."""
    n = 256
    live = torch.ones(n, dtype=torch.bool)
    live[:6] = False                                # dead by their weights: these go in either case
    norm = torch.ones(n)
    norm[6:140] = 1e-4                              # far under a tenth of the expert's reference norm
    share = torch.zeros(n)
    rule = dict(epsilon=cd.DEFAULT_EPSILON, down_norm=norm, weight_limit=cd.DEFAULT_WEIGHT_LIMIT)
    for floor in (0, 1, -5):                        # the function itself guards, whatever floor a caller hands it
        for tokens in (0, -1):
            assert cd.marked(share, live, tokens=tokens, min_tokens=floor, **rule).numel() == 0
            rep = cd.mark_report(share, live, tokens=tokens, min_tokens=floor, **rule, marked_n=0)
            assert rep["judged"] is False and (rep["share"], rep["weight"], rep["both"]) == (0, 0, 0)
    assert cd.marked(share, live, tokens=1, min_tokens=cd.DEFAULT_MIN_TOKENS, **rule).tolist() == list(range(6, 140))
    assert cd.mark_report(share, live, tokens=1, min_tokens=1, **rule, marked_n=134)["judged"] is True
    assert cd.kept_blocks(int(live.sum()), n) == 2             # the unjudged expert: its structural width, whole


def test_a_token_floor_below_one_is_not_a_floor():
    assert cd.min_tokens(None) == cd.DEFAULT_MIN_TOKENS == 1 and cd.min_tokens(1) == 1 and cd.min_tokens("4096") == 4096
    for bad in (0, -3, "0", "x", False, True, 1.5):
        with pytest.raises(cd.CleanDeadError, match="an integer of at least 1"):
            cd.min_tokens(bad)
    ns = type("A", (), {})
    for bad in (0, -1):
        a = ns()
        a.clean_dead, a.clean_dead_shares, a.clean_dead_min_tokens = "empirical", "x", bad
        with pytest.raises(SystemExit, match="--clean-dead-min-tokens: token floor"):
            cds.check_options(a)
