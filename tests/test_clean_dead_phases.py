# SPDX-License-Identifier: Apache-2.0
"""--clean-dead empirical with both measurements: the sensitivity stage's output shares and the converter's own, the
token floor, the resume identity, and the rule itself against a plain reference."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from fitq.convert import clean_dead as cd
from fitq.convert import clean_dead_shares as cds
from fitq.convert import expert_fired as ef
from fitq.format.container import MANIFEST_NAME
from tests.test_clean_dead_convert import _convert, _file_hashes, tiny  # noqa: F401  (fixture)
from tests.test_clean_dead_empirical import I, P, _largest_columns, _shares_file, planted  # noqa: F401  (fixture)
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _assert_checkpoints_0bit_identical,
    _base_driver_argv,
    _run_driver,
    _stub_transformers_version_if_missing,
    cpu_trellis,
)


D = 64      # the tiny model's hidden size


@pytest.fixture(autouse=True)
def _share_rule_alone(monkeypatch):
    """These tests pin what the shares decide; the weight limit has its own tests. No command can switch the limit
    off, so it is set so high here that every neuron with a non-zero down column counts as small (every expert of
    these models has a 90th-percentile column norm above zero; a neuron with an all-zero column is dead by its
    weights whatever the rule says)."""
    monkeypatch.setattr(cd, "DEFAULT_WEIGHT_LIMIT", 1e30)


def _options(sens: Path, *, floor: int | None = None, epsilon: str | None = None) -> list[str]:
    """The converter's options for ``--clean-dead empirical`` with the share file in ``sens``."""
    return ["--clean-dead", "empirical", "--clean-dead-shares", str(sens),
            *(["--clean-dead-epsilon", epsilon] if epsilon is not None else []),
            *(["--clean-dead-min-tokens", str(floor)] if floor is not None else [])]


def _widths(out: Path) -> list[int]:
    tens = json.loads((out / MANIFEST_NAME).read_text())["tensors"]
    return [int(tens[f"{P}{e}.down"]["shape"][1]) for e in range(4)]


def test_a_neuron_that_fired_only_in_the_sensitivity_stage_stays(tmp_path: Path, planted, capsys):
    model_dir, calib_dir, spy, plan = planted
    a, b, c = plan["a"], plan["b"], plan["c"]
    sens = tmp_path / "sens"
    tokens = _options(sens, floor=plan["floor"], epsilon="0")
    # The sensitivity stage: 100 of expert a's silent neurons fired there, and neuron 300 of expert b.
    p1 = torch.zeros((4, I), dtype=torch.bool)
    p1[a, plan["silent"][:100]] = True
    p1[b, 300] = True
    _shares_file(sens, p1.float(), 1000)
    capsys.readouterr()
    out = _convert(tmp_path, model_dir, calib_dir, "phase1", tokens)
    log = capsys.readouterr().out
    assert (f"epsilon 0, weight limit 1e+30, token floor {plan['floor']}; output shares of the sensitivity stage for "
            "1 layer(s) are taken in") in log
    assert not bool(spy.flags[b][0].any())                  # the converter's own pass saw nothing of b fire
    assert _widths(out)[a] == 384                           # 234 + 100 live fired neurons (two blocks without phase 1)
    assert _widths(out)[b] == 128 and _widths(out)[c] == 384
    from safetensors.torch import load_file
    from fitq.format.container import read as fitq_read

    dn_s = load_file(str(model_dir / "model.safetensors"))[P + f"{b}.down_proj.weight"].float()
    with fitq_read(out) as r:
        others = torch.ones(I, dtype=torch.bool)             # the block is filled with the largest other columns
        others[300] = False
        order = torch.sort(torch.cat((_largest_columns(dn_s, others, 127), torch.tensor([300])))).values
        cos = torch.nn.functional.normalize(r.weight(f"{P}{b}.down"), dim=0).T @ torch.nn.functional.normalize(dn_s, dim=0)
        assert torch.equal(cos.argmax(dim=1), order)        # neuron 300 is in the package


def test_missing_shares_stop_the_conversion_and_a_missing_layer_keeps_its_width(tmp_path: Path, planted, capsys):
    model_dir, calib_dir, spy, plan = planted
    sens = tmp_path / "sens"
    tokens = _options(sens, floor=plan["floor"], epsilon="0")
    # 1. the sensitivity stage wrote no shares: nothing is converted
    with pytest.raises(SystemExit, match="no output shares of the sensitivity stage there"):
        _convert(tmp_path, model_dir, calib_dir, "absent", tokens)
    assert spy.flags == {} and not (tmp_path / "out_absent" / MANIFEST_NAME).exists()
    # 2. a file without any layer
    from safetensors.torch import save_file

    sens.mkdir(parents=True, exist_ok=True)     # (the stage itself writes no file when it recorded no layer)
    save_file({}, str(sens / cds.SHARES_FILE), metadata={"format": cds.SHARES_FORMAT})
    with pytest.raises(SystemExit, match="holds no output shares"):
        _convert(tmp_path, model_dir, calib_dir, "empty", tokens)
    # 3. a file that does not hold the layer: its experts keep what the weights alone say, and the log says so
    _shares_file(sens, torch.zeros((4, I)), 1000, key="7")
    capsys.readouterr()
    out = _convert(tmp_path, model_dir, calib_dir, "other_layer", tokens)
    assert "output shares do not hold layer 1; its 4 experts keep their structural width" in capsys.readouterr().out
    out_z = _convert(tmp_path, model_dir, calib_dir, "zero", ["--clean-dead", "zero"])
    assert _widths(out) == _widths(out_z) == [384] * 4
    # ... although the converter's own pass saw expert b silent on every token
    assert not bool(spy.flags[plan["b"]][0].any())
    # 4. the converter without the option: one measurement is not enough, and nothing is converted
    spy.reset()
    with pytest.raises(SystemExit, match="needs --clean-dead-shares PATH"):
        _convert(tmp_path, model_dir, calib_dir, "alone", ["--clean-dead", "empirical"])
    assert spy.flags == {} and not (tmp_path / "out_alone").exists()


def test_capture_in_slices_is_refused_where_output_shares_are_measured(tmp_path: Path, tiny, cpu_trellis):
    model_dir, calib_dir, _ = tiny
    shares = _shares_file(tmp_path, torch.ones((4, I)), 1000)
    with pytest.raises(SystemExit, match="--capture-shards 2 with --clean-dead empirical: .*do not carry the output shares"):
        _convert(tmp_path, model_dir, calib_dir, "sliced",
                 ["--clean-dead", "empirical", "--clean-dead-shares", str(shares), "--capture-shards", "2"])
    assert not (tmp_path / "out_sliced").exists() and not (tmp_path / "work_sliced" / "layers").exists()
    with pytest.raises(SystemExit):         # the converter records no shares on request: it has no such option
        _convert(tmp_path, model_dir, calib_dir, "asked", ["--record-shares"])


def test_zero_with_capture_slices_keeps_the_same_widths(tmp_path: Path, tiny, cpu_trellis):
    """``zero`` reads the weights alone, so a capture in slices (here two, taken by one process) changes no width.
    The packages are not compared byte for byte: sliced input statistics differ by the order of their additions."""
    from fitq.verify import verify_target

    model_dir, calib_dir, _ = tiny
    serial = _convert(tmp_path, model_dir, calib_dir, "serial", ["--clean-dead", "zero"])
    sliced = _convert(tmp_path, model_dir, calib_dir, "sliced", ["--clean-dead", "zero", "--capture-shards", "2"])
    assert _widths(sliced) == _widths(serial) == [384, 256, 256, 128]
    meta = [json.loads((o / MANIFEST_NAME).read_text())["meta"] for o in (sliced, serial)]
    assert meta[0][cd.FEATURE] == meta[1][cd.FEATURE] and meta[0]["recipe"]["clean_dead"] == {"mode": "zero"}
    assert verify_target(sliced, check_payloads=True)["ok"] is True


def test_a_resume_with_other_shares_or_another_floor_is_refused(tmp_path: Path, planted):
    model_dir, calib_dir, _spy, plan = planted
    tokens = _options(tmp_path / "sens", floor=plan["floor"], epsilon="0")
    fired_file = tmp_path / "sens" / cds.SHARES_FILE
    p1 = torch.zeros((4, I), dtype=torch.bool)
    p1[plan["b"], 300] = True
    _shares_file(fired_file, p1.float(), 1000)
    out = _convert(tmp_path, model_dir, calib_dir, "resume", tokens)
    recipe = json.loads((out / MANIFEST_NAME).read_text())["meta"]["recipe"]["clean_dead"]
    assert recipe == {"mode": "empirical", "epsilon": 0.0, "weight_limit": 1e30,
                      "min_tokens": plan["floor"], "shares_sha256": cds.file_digest(fired_file)}
    work = tmp_path / "work_resume"
    state = (work / "state.json").read_bytes()

    def resume(extra: list[str]) -> None:       # the same work directory, another output folder
        _run_driver([x for x in _base_driver_argv(model_dir, calib_dir, tmp_path / "out_again", work, extra=extra)
                     if x != "--allow-split-groups"])

    # other flags in the same place
    p1[plan["b"], 301] = True
    _shares_file(fired_file, p1.float(), 1000)
    with pytest.raises(SystemExit, match="written by another configuration.*recipe"):
        resume(tokens)
    # the first flags again, another floor
    p1[plan["b"], 301] = False
    _shares_file(fired_file, p1.float(), 1000)
    assert cds.file_digest(fired_file) == recipe["shares_sha256"]
    other_floor = [str(plan["floor"] + 1) if t == str(plan["floor"]) else t for t in tokens]
    assert other_floor != tokens
    with pytest.raises(SystemExit, match="written by another configuration.*recipe"):
        resume(other_floor)
    # another epsilon
    i_eps = tokens.index("--clean-dead-epsilon") + 1
    with pytest.raises(SystemExit, match="written by another configuration.*recipe"):
        resume(tokens[:i_eps] + ["1e-9"] + tokens[i_eps + 1:])
    # another weight limit
    with pytest.raises(SystemExit, match="written by another configuration.*recipe"):
        resume(tokens + ["--clean-dead-weight-limit", "0.1"])
    # no share file at all
    with pytest.raises(SystemExit, match="needs --clean-dead-shares PATH"):
        resume(tokens[: tokens.index("--clean-dead-shares")] + tokens[tokens.index("--clean-dead-shares") + 2:])
    assert (work / "state.json").read_bytes() == state and not (tmp_path / "out_again").exists()
    resume(tokens)      # the configuration it was written by is taken
    assert _widths(tmp_path / "out_again") == _widths(out)
    # The other modes record neither key.
    ns = lambda **kw: type("A", (), kw)()   # noqa: E731
    assert cds.recipe_entry(ns(clean_dead="zero", clean_dead_shares=str(fired_file), clean_dead_min_tokens=3)) == {}
    assert cds.recipe_entry(ns(clean_dead="empirical")) == {"epsilon": cd.DEFAULT_EPSILON, "weight_limit": 1e30,
                                                            "min_tokens": 1, "shares_sha256": None}


# ----------------------------------------------------------------------------------------------------------------------
# The whole chain: a real sensitivity stage, the converter with its share file, the readers
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def chain(tmp_path: Path, planted, monkeypatch):
    """The sensitivity stage run on the planted model with ``--record-shares``, and the converter's options that
    read its share file (epsilon 0, the token floor of the planted model)."""
    from fitq.budget import fisher_sens

    model_dir, calib_dir, spy, plan = planted
    sens = tmp_path / "sens"
    orig_finish = ef.finish
    p1_flags: dict[str, torch.Tensor] = {}

    def _capture_finish(result, accs, rep, log):
        for ls, a in (accs or {}).items():
            if a.fired is not None:
                p1_flags[str(ls)] = a.fired.detach().cpu().clone()
        return orig_finish(result, accs, rep, log)

    monkeypatch.setattr(ef, "finish", _capture_finish)
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, sens, device="cpu", max_rows=4, max_tokens=16,
                                       n_probes=2, seed=7, record_shares=True)
    plan["p1_flags"] = p1_flags
    return model_dir, calib_dir, spy, plan, sens, _options(sens, floor=plan["floor"], epsilon="0.0")


def test_sensitivity_stage_conversion_and_readers_agree(tmp_path: Path, chain, capsys):
    import sys

    import numpy as np

    from fitq.format.container import read as fitq_read
    from fitq.verify import verify_target

    model_dir, calib_dir, spy, plan, sens, tokens = chain
    capsys.readouterr()
    out = _convert(tmp_path, model_dir, calib_dir, "chain", tokens)
    log = capsys.readouterr().out
    # What the package keeps: structurally live neurons with a share above 0 in either measurement (epsilon 0),
    # where the converter's pass routed enough tokens; the measurements are the stage's file and what the converter
    # was seen to hand over.
    p1, routed1 = cds.load_shares(sens)["1"]
    assert int(routed1.sum()) > 0 and bool((p1 > 0).any())
    want = []
    for e in range(4):
        live = torch.ones(I, dtype=torch.bool)
        if e == plan["a"]:
            live[plan["dead"]] = False
        if plan["counts"][e] >= plan["floor"]:
            live[_marked(torch.maximum(p1[e], spy.shares[e]), live, 0.0)] = False
            # two measurements of one model on the same tokens: the same neurons at exactly 0, close shares elsewhere
            base = torch.ones(I, dtype=torch.bool)      # (a neuron with a zero down column fires and has share 0)
            if e == plan["a"]:
                base[plan["dead"]] = False
            assert torch.equal((p1[e] > 0)[base], spy.flags[e][0][base])
            assert torch.equal((spy.shares[e] > 0)[base], spy.flags[e][0][base])
            # 10 %: on a CPU the sensitivity stage runs the model in float32 and the converter in BF16, so the
            # experts' inputs differ; with one dtype the shares agree far closer (the next test).
            assert torch.allclose(p1[e], spy.shares[e], rtol=0.1, atol=0)
        want.append(cd.BLOCK * cd.kept_blocks(int(live.sum()), I))
    kept = _widths(out)
    assert kept == want and min(kept) < I, (kept, want)
    print(f"kept {kept}; share > 0 in the sensitivity stage {(p1 > 0).sum(dim=1).tolist()}, in the conversion "
          f"{[int((spy.shares[e] > 0).sum()) for e in range(4)]}; routed {routed1.tolist()} / {plan['counts']}")
    written = 3 * D * sum(kept)
    assert (f"clean-dead empirical: {written} of {3 * D * 4 * I} routed-expert weights written "
            f"({sum(k < I for k in kept)} of 4 experts narrower)") in log
    run = json.loads((tmp_path / "work_chain" / "run.json").read_text())["clean_dead"]
    assert run["expert_weights_written"] == written and run["mode"] == "empirical"
    on_disk = sum(p.stat().st_size for p in out.glob("*.safetensors")) + (out / MANIFEST_NAME).stat().st_size
    assert run["written_weight_file_bytes"] == on_disk > 0 and "planned" not in run and "blocks" not in run
    assert f"of 4 experts narrower); weight files {on_disk} bytes" in log
    assert cd.bpw_line("empirical", run) in log and run["bpw_stored_weights"] > 0
    # The checker and both readers take the package and agree on it.
    assert verify_target(out, check_payloads=True)["ok"] is True
    reader2 = str(Path(__file__).resolve().parent.parent / "reader2")
    if reader2 not in sys.path:
        sys.path.insert(0, reader2)
    import fitq_read as r2_read

    r2 = r2_read.FitqFile(str(out))
    meta = json.loads((out / MANIFEST_NAME).read_text())["meta"]
    assert r2.required_features == [cd.FEATURE] and r2.ragged_layers == meta[cd.FEATURE]["layers"]
    assert r2.ragged_layers == {"1": {"blocks": [k // cd.BLOCK for k in kept], "full_blocks": 3}}
    with fitq_read(out) as f:
        ex = f.experts(1)
        for e, w in enumerate(kept):
            for proj in ("gate_up", "down"):
                np.testing.assert_allclose(r2.decode(f"{P}{e}.{proj}")[2], f.weight(f"{P}{e}.{proj}").numpy(), rtol=0, atol=1e-6)
            gu, dn = r2.expert(1, e)
            assert gu.shape == (2 * I, D) and dn.shape == (D, I) and not dn[:, w:].any()
            np.testing.assert_allclose(dn, ex["down_proj"][e].numpy(), rtol=0, atol=1e-6)


def test_both_stages_in_one_dtype_measure_the_same_shares(tmp_path: Path, planted, monkeypatch):
    """The sensitivity stage in BF16 like the converter: the same tokens, the same activations, one definition of
    the output, so the largest shares agree to rounding of the last operations."""
    from fitq.budget import fisher_sens
    from fitq.convert import driver as _drv

    model_dir, calib_dir, spy, plan = planted
    monkeypatch.setattr(fisher_sens, "CPU_DTYPE", torch.bfloat16)
    monkeypatch.setattr(_drv, "maths_dtype", lambda _dev: torch.bfloat16)
    sens = tmp_path / "sens"
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, sens, device="cpu", max_rows=4, max_tokens=16,
                                       n_probes=2, seed=7, record_shares=True)
    _convert(tmp_path, model_dir, calib_dir, "same", ["--clean-dead", "empirical", "--clean-dead-shares", str(sens),
                                                      "--clean-dead-epsilon", "0"])
    p1, routed1 = cds.load_shares(sens)["1"]
    assert routed1.tolist() == plan["counts"]
    worst = 0.0
    for e in range(4):
        got = spy.shares[e]
        assert torch.equal(p1[e] > 0, got > 0)
        both = got > 0
        if bool(both.any()):
            worst = max(worst, float((p1[e][both].double() / got[both].double() - 1).abs().max()))
    print(f"largest relative difference of share_max between the stages: {worst:.3e}")
    assert worst <= 1e-4      # measured: 0 (bit-identical shares); the margin allows another product order


def test_an_interrupted_conversion_resumes_to_the_same_package(tmp_path: Path, chain, monkeypatch):
    model_dir, calib_dir, _spy, _plan, _sens, tokens = chain
    whole = _convert(tmp_path, model_dir, calib_dir, "whole", tokens)
    # Stop the conversion when the first output shares of layer 1 are handed to rounding: layer 0 is done, layer 1 is
    # captured, none of its experts is rounded.
    deposit, cut = cds.ShareSink.deposit, []

    def interrupt(sink, ids, state):
        if not cut:
            cut.append(sink.key)
            raise KeyboardInterrupt("interrupted for the test")
        return deposit(sink, ids, state)

    monkeypatch.setattr(cds.ShareSink, "deposit", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _convert(tmp_path, model_dir, calib_dir, "cut", tokens)
    work = tmp_path / "work_cut"
    assert cut == ["L1.mlp.experts"] and not (tmp_path / "out_cut" / MANIFEST_NAME).exists()
    state = json.loads((work / "state.json").read_text())
    print("interrupted at", {k: state[k] for k in ("next", "phase") if k in state}, sorted(p.name for p in (work / "layers").iterdir()))
    resumed = _convert(tmp_path, model_dir, calib_dir, "cut", tokens)
    assert _file_hashes(resumed) == _file_hashes(whole)


def test_rounding_from_a_recording_gives_the_same_layer(tmp_path: Path, chain):
    from fitq.verify import verify_target

    model_dir, calib_dir, _spy, _plan, _sens, tokens = chain
    rec = tmp_path / "recorded"
    _convert(tmp_path, model_dir, calib_dir, "rec", [*tokens, "--layers", "1", "--capture-spill", "--record-to", str(rec)])
    from_rec = _convert(tmp_path, model_dir, calib_dir, "from_rec", [*tokens, "--layers", "1", "--round-from", str(rec)])
    direct = _convert(tmp_path, model_dir, calib_dir, "direct", [*tokens, "--layers", "1"])
    _assert_checkpoints_0bit_identical(direct, from_rec)
    assert _widths(from_rec) == _widths(direct) and min(_widths(direct)) < I
    verify_target(from_rec, check_payloads=True)


# ----------------------------------------------------------------------------------------------------------------------
# The rule: smallest output shares first, while they sum to at most epsilon
# ----------------------------------------------------------------------------------------------------------------------
def _marked(share, live, eps, tokens=1, floor=1):
    return cd.marked(share, live, epsilon=eps, tokens=tokens, min_tokens=floor)


def _reference_selection(share: list[float], live: list[bool], eps: float, norm=None) -> tuple[list[int], int]:
    """Kept neurons (original order) and kept width of one expert, written out plainly."""
    import math

    cand = sorted((j for j in range(len(share)) if live[j]),
                  key=lambda j: (math.inf if math.isnan(share[j]) else share[j], j))
    gone, total = [], 0.0
    for j in cand:
        sj = math.inf if math.isnan(share[j]) else share[j]
        if total + sj > eps:
            break
        total += sj
        gone.append(j)
    stay = [j for j in range(len(share)) if live[j] and j not in set(gone)]
    width = max(1, -(-len(stay) // cd.BLOCK)) * cd.BLOCK
    # free slots: largest share first, then the largest down column (where the norms are known), then the lowest index
    back = sorted(gone, key=lambda j: (-share[j], 0.0 if norm is None else -norm[j], j))[: width - len(stay)]
    return sorted(stay + back), width


@pytest.mark.parametrize("seed", range(6))
def test_the_rule_against_a_plain_reference(seed: int):
    g = torch.Generator().manual_seed(seed)
    width = 384
    share = torch.rand(width, generator=g).pow(6.0)                  # many small shares, a few large ones
    share[torch.randperm(width, generator=g)[:40]] = 0.0
    share[torch.randperm(width, generator=g)[:3]] = float("inf")
    share[torch.randperm(width, generator=g)[:2]] = float("nan")
    share[5] = share[9] = share[200] = 1e-4                           # equal shares: the lower index goes first
    live = torch.rand(width, generator=g) > 0.1
    exact = [float(v) for v in share.double()]
    cols = torch.rand(width, generator=g)
    cols[torch.randperm(width, generator=g)[:60]] = 0.25             # equal norms too: the lower index goes first
    for eps in (0.0, 1e-4, 2.5e-4, 1e-3, 0.05, 1.0, 20.0, 1e30):
        gone = _marked(share, live, eps)
        stay = live.clone()
        stay[gone] = False
        n = cd.kept_blocks(int(stay.sum()), width)
        order = cd.kept_order(stay, n * cd.BLOCK, cd.refill_order(share, gone))
        want_order, want_width = _reference_selection(exact, live.tolist(), eps)
        assert (order.tolist(), n * cd.BLOCK) == (want_order, want_width), eps
        by_norm = cd.kept_order(stay, n * cd.BLOCK, cd.refill_order(share, gone, cols))
        assert by_norm.tolist() == _reference_selection(exact, live.tolist(), eps, norm=cols.tolist())[0], eps
        assert not bool(torch.isfinite(share[gone]).logical_not().any())        # infinite and NaN shares never go
        assert float(share[gone].double().sum()) <= eps
    assert _marked(share, live, 0.0).tolist() == [j for j in range(width) if live[j] and exact[j] == 0.0]
    assert _marked(share, live, 1e30).numel() == int((live & torch.isfinite(share)).sum())
    # A last block with free slots takes back the marked neurons with the larger shares, in neuron order when equal.
    few = torch.zeros(cd.BLOCK + 4)
    few[:8] = torch.tensor([0.5, 3e-4, 1e-4, 2e-4, 0.5, 1e-4, 4e-4, 0.5])
    some = torch.zeros(cd.BLOCK + 4, dtype=torch.bool)
    some[:8] = True
    marked = _marked(few, some, 1e-3)                   # 1e-4 + 1e-4 + 2e-4 + 3e-4 <= 1e-3 < ... + 4e-4
    assert marked.tolist() == [2, 5, 3, 1] and cd.refill_order(few, marked).tolist() == [1, 3, 2, 5]
    rest = some.clone()
    rest[marked] = False
    assert cd.kept_order(rest, 6, cd.refill_order(few, marked)).tolist() == [0, 1, 3, 4, 6, 7]      # 3e-4 and 2e-4 are back
    assert cd.kept_order(rest, 5, cd.refill_order(few, marked)).tolist() == [0, 1, 4, 6, 7]
    assert cd.refill_order(torch.zeros(9), torch.tensor([7, 2, 5])).tolist() == [2, 5, 7]           # all 0: neuron order
    # the same call through rounding's selection, with the epsilon of the context
    ex = type("Ex", (), {})()
    ex.down_proj = torch.randn((1, 16, width), generator=g)
    ex.gate_up_proj = torch.randn((1, 2 * width, 16), generator=g)
    ex.down_proj[0][:, ~live] = 0.0
    ex.act_fn = None
    for eps in (0.0, 1e-3, 0.05):
        ctx = type("Ctx", (), {})()
        ctx.clean_dead, ctx.clean_dead_sel = "empirical", {}
        ctx.clean_dead_shares, ctx.clean_dead_epsilon = {"L0.x.0": cd.Measured(share, 9, 9)}, eps
        sel = cd.expert_selection(ctx, ex, "L0.x", 0)
        want_order, want_width = _reference_selection(exact, live.tolist(), eps, norm=cd.column_norms(ex.down_proj[0]).tolist())
        assert (want_order, want_width) == ((sel[0].tolist(), sel[1]) if sel is not None else (list(range(width)), width))
        # one token under the floor: nothing is marked, the expert keeps what its weights leave
        ctx.clean_dead_shares, ctx.clean_dead_sel = {"L0.x.0": cd.Measured(share, 8, 9)}, {}
        low = cd.expert_selection(ctx, ex, "L0.x", 0)
        assert (low[0].tolist(), low[1]) == (live.nonzero().flatten().tolist(), cd.BLOCK * cd.kept_blocks(int(live.sum()), width))
    assert _marked(share, live, 1e30, tokens=8, floor=9).numel() == 0 and _marked(share, live, 1e30, tokens=9, floor=9).numel()
    # the column norms are handed over and change nothing
    assert torch.equal(cd.marked(share, live, epsilon=0.05, tokens=1, min_tokens=1, down_norm=torch.rand(width, generator=g)),
                       _marked(share, live, 0.05))


def test_an_output_of_zero_keeps_its_neurons_and_an_underflowing_share_is_zero():
    # y == 0 with non-zero terms: two neurons that cancel. Their shares are infinite and no epsilon removes them.
    down = torch.zeros((3, 4))
    down[:, 0], down[:, 1], down[:, 2] = torch.tensor([1.0, 2.0, 0.0]), torch.tensor([-1.0, -2.0, 0.0]), torch.tensor([0.0, 0.0, 1.0])
    s = cds.token_shares(torch.tensor([[2.0, 2.0, 0.0, 5.0]]), down)
    assert s.tolist() == [[float("inf"), float("inf"), 0.0, 0.0]]      # neuron 3: a zero column; neuron 2: h == 0
    live = torch.tensor([True, True, True, False])
    assert _marked(s[0], live, 1e30).tolist() == [2]
    # A tiny activation: the neuron fired, its share |h| * ||down|| underflows to exactly 0 in FP32, and it is
    # treated as contributing nothing. At epsilon 0 it goes when that frees a block.
    width = 2 * cd.BLOCK
    down = torch.zeros((8, width))
    down[0, : cd.BLOCK] = 1.0
    down[1, cd.BLOCK] = 1e-20
    acc = cds.ShareAccum(1, width, down=lambda j: down)
    h = torch.zeros((3, width))
    h[:, : cd.BLOCK] = 1.0
    h[1, cd.BLOCK] = 1e-30
    acc.note(0, h)
    assert bool(h[1, cd.BLOCK] != 0) and float(acc.share[0, cd.BLOCK]) == 0.0 and float(acc.share[0, 0]) > 0
    live = torch.zeros(width, dtype=torch.bool)
    live[: cd.BLOCK + 1] = True                                        # 129 live neurons: two blocks by weights
    gone = _marked(acc.share[0], live, 0.0)
    assert gone.tolist() == [cd.BLOCK] and cd.kept_blocks(int(live.sum()) - 1, width) == 1 < cd.kept_blocks(int(live.sum()), width)


# ----------------------------------------------------------------------------------------------------------------------
# Through the converter
# ----------------------------------------------------------------------------------------------------------------------
def test_epsilon_zero_removes_what_contributed_exactly_0_like_the_flag_rule(tmp_path: Path, chain, monkeypatch):
    """The rule before the shares kept a live neuron exactly when it fired (activation != 0) in the sensitivity stage
    or in the conversion. Here the same conversion runs twice: decided by the real shares at epsilon 0, and decided
    by the firing flags both stages record for the report (fed in as shares of 1 and 0). Every file of the two
    packages is the same."""
    model_dir, calib_dir, spy, plan, sens, tokens = chain
    assert tokens[tokens.index("--clean-dead-epsilon") + 1] == "0.0"     # (the converter takes the option as a number)
    by_shares = _convert(tmp_path, model_dir, calib_dir, "by_shares", tokens)

    flags1 = plan["p1_flags"]["1"]                                       # the flags the stage measured for the report
    flags2 = torch.stack([spy.flags[e][0] for e in range(4)])           # the flags the conversion kept for it
    deposit, used = cds.ShareSink.deposit, []

    def by_flags_deposit(sink, ids, state):
        used.append(sink.key)
        sink.phase1 = flags1.float()
        return deposit(sink, ids, {**state, "share": flags2[list(ids)].float()})

    monkeypatch.setattr(cds.ShareSink, "deposit", by_flags_deposit)
    by_flags = _convert(tmp_path, model_dir, calib_dir, "by_flags", tokens)
    assert used and _widths(by_flags) == [256, 128, 384, 384]           # neurons were removed, and blocks with them
    assert not bool(flags1[plan["b"]].any()) and bool(flags1[plan["a"]].any())
    assert _file_hashes(by_flags) == _file_hashes(by_shares)


def test_the_larger_share_of_the_two_measurements_decides(tmp_path: Path, planted):
    model_dir, calib_dir, spy, plan = planted
    a, b = plan["a"], plan["b"]
    sens = tmp_path / "sens"
    tokens = _options(sens, floor=plan["floor"], epsilon="1e-3")
    # The sensitivity stage saw almost nothing anywhere, except neuron 300 of expert b with half the output once.
    p1 = torch.full((4, I), 1e-9)
    p1[b, 300] = 0.5
    _shares_file(sens, p1, 1000)
    out = _convert(tmp_path, model_dir, calib_dir, "larger", tokens)
    # expert a: small in the file, large in the conversion -> its firing neurons stay (two blocks, as by the
    # conversion alone; the file alone would leave one)
    firing = spy.shares[a] > 0
    assert float(spy.shares[a][firing].min()) > 1e-3 and int(firing.sum()) > 128 and _widths(out)[a] == 256
    # expert b: nothing in the conversion, neuron 300 large in the file -> it stays, the rest (383e-9 in sum) goes
    assert float(spy.shares[b].max()) == 0.0 and _widths(out)[b] == 128
    from safetensors.torch import load_file
    from fitq.format.container import read as fitq_read

    dn_s = load_file(str(model_dir / "model.safetensors"))[P + f"{b}.down_proj.weight"].float()
    with fitq_read(out) as r:
        cos = torch.nn.functional.normalize(r.weight(f"{P}{b}.down"), dim=0).T @ torch.nn.functional.normalize(dn_s, dim=0)
        others = torch.ones(I, dtype=torch.bool)             # equal shares (1e-9): the largest columns come back
        others[300] = False
        assert torch.equal(cos.argmax(dim=1), torch.sort(torch.cat((_largest_columns(dn_s, others, 127), torch.tensor([300])))).values)
    # expert c is below the floor in the conversion: its structural width, whatever the shares say
    assert _widths(out)[plan["c"]] == 384


def test_epsilon_shrinks_an_expert_only_when_a_whole_block_goes(tmp_path: Path, planted):
    model_dir, calib_dir, spy, plan = planted
    a = plan["a"]

    def run(tag: str, eps: float) -> list[int]:
        sens = tmp_path / f"sens_{tag}"
        _shares_file(sens, torch.zeros((4, I)), 1000)
        return _widths(_convert(tmp_path, model_dir, calib_dir, tag, _options(sens, floor=plan["floor"], epsilon=repr(eps))))

    assert run("eps0", 0.0)[a] == 256                       # 234 neurons of expert a contribute: two blocks
    live = torch.ones(I, dtype=torch.bool)
    live[plan["dead"]] = False
    sums = torch.cumsum(spy.shares[a][live].double().sort().values, dim=0)
    n_zero = int((spy.shares[a][live] == 0).sum())
    need = n_zero + (int(live.sum()) - n_zero - 128)        # neurons that must go for one block to remain
    enough = float(sums[need - 1])
    short = float(torch.nextafter(sums[need - 1], torch.tensor(0.0, dtype=torch.float64)))
    assert 0.0 < short < enough
    assert run("short", short)[a] == 256                    # one neuron too many is left: no block is freed
    assert run("enough", enough)[a] == 128
