# SPDX-License-Identifier: Apache-2.0
"""--clean-dead in ``fitq quantize``: the scan and its reuse, what reaches the sensitivity stage, the allocation and
the converter, and a run resumed after the share file changed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from fitq import quantize as fq_quantize
from fitq.budget import automap, clean_dead_plan as cdp
from fitq.budget.inspect_model import inspect_model
from fitq.convert import clean_dead as cd
from fitq.convert import clean_dead_shares as cds
from fitq.format.container import MANIFEST_NAME
from tests.test_clean_dead_budget import D, KEPT, REMOVED, _size_gb, _solve_bytes
from tests.test_clean_dead_convert import _convert, _file_hashes, _make_calib_dir, tiny  # noqa: F401  (fixture)
from tests.test_clean_dead_empirical import I, P, _shares_file, planted  # noqa: F401  (fixture)
from tests.test_clean_dead_phases import _widths
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _stub_transformers_version_if_missing,
    cpu_trellis,
)


@pytest.fixture(autouse=True)
def _share_rule_alone(monkeypatch):
    """These tests follow what the shares decide through the stages; the weight limit has its own tests. No option
    switches the limit off, so the default is set so high here that every neuron with a non-zero down column counts
    as small."""
    monkeypatch.setattr(cd, "DEFAULT_WEIGHT_LIMIT", 1e30)


def _clean_dead_tokens(argv: list[str]) -> list[str]:
    """The ``--clean-dead*`` options of a stage command, with their values."""
    out: list[str] = []
    for i, tok in enumerate(argv):
        if str(tok).startswith("--clean-dead"):
            out += [str(tok), str(argv[i + 1])]
    return out


def _quantize_tokens(tmp_path: Path, model_dir: Path, calib_dir: Path, *extra: str) -> tuple[list[str], dict]:
    """What ``fitq quantize --clean-dead empirical`` hands its converter, and the configuration of its allocation
    after the sensitivity stage."""
    plan = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "empirical",
                                        *extra, dry_run=False))
    return _clean_dead_tokens(_stage(plan, "convert")["argv"]), _stage(plan, "plan_map")["config"]


def _args(model_dir: Path, calib_dir: Path, tmp_path: Path, *extra: str, dry_run: bool = True):
    return fq_quantize.parser().parse_args([
        "--model", str(model_dir), "--calib", str(calib_dir), "--out", str(tmp_path / "out"),
        "--work", str(tmp_path / "work"), "--device", "cpu", "--gpus", "", *(["--dry-run"] if dry_run else []), *extra,
    ])


def _stage(plan: dict, name: str) -> dict:
    return next(s for s in plan["stages"] if s["name"] == name)


@pytest.mark.parametrize("target", [["--bpw", "3.0"], ["--bits", "4"]])
def test_clean_dead_none_leaves_the_plan_and_its_signature_alone(tmp_path: Path, tiny, target):
    model_dir, calib_dir, _ = tiny
    for dry_run in (True, False):
        p0 = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *target, dry_run=dry_run))
        p1 = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *target, "--clean-dead", "none", dry_run=dry_run))
        assert p1 == p0 and fq_quantize.plan_signature(p1) == fq_quantize.plan_signature(p0)
        assert "clean_dead" not in (p0.get("auto_width_map") or {})
        for stage in p0["stages"]:
            assert not any(str(x).startswith("--clean-dead") for x in stage["argv"])
            assert not any(k.startswith("clean_dead") for k in (stage.get("config") or {}))
        assert not (tmp_path / "work").exists()


def test_quantize_plans_with_the_scan_and_forwards_the_flags(tmp_path: Path, tiny, capsys):
    model_dir, calib_dir, _ = tiny
    plan_path = tmp_path / "work" / cdp.PLAN_NAME
    p0 = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0"))
    pz = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "zero"))
    argv = _stage(pz, "convert")["argv"]
    assert _clean_dead_tokens(argv) == ["--clean-dead", "zero"]
    assert fq_quantize.plan_signature(pz) != fq_quantize.plan_signature(p0)
    assert not (tmp_path / "work").exists()                 # a dry run writes nothing
    cs = pz["auto_width_map"]["clean_dead"]
    assert cs["mode"] == "zero" and "reinvest" not in cs and cs["removed_params"] == 3 * D * REMOVED
    assert pz["sizing"]["target_bpw"] == 3.0 and pz["sizing"]["predicted_gb"] <= p0["sizing"]["predicted_gb"]
    # The allocation after the sensitivity stage sees the same widths.
    cfg = _stage(pz, "plan_map")["config"]
    assert cfg["clean_dead_plan"] == str(plan_path) and cfg["clean_dead_mode"] == "zero"
    assert not any(k in cfg for k in ("clean_dead_reinvest", "clean_dead_align", "clean_dead_min_tokens"))
    assert "--clean-dead" not in _stage(pz, "sensitivity")["argv"]       # nothing to measure for 'zero'
    # A size request is filled: the bytes of the removed neurons go to the remaining weights.
    gb = repr(_size_gb(model_dir, 3.0))
    s0 = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--size", gb))
    ps = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--size", gb, "--clean-dead", "zero"))
    assert ps["sizing"]["target_bpw"] > s0["sizing"]["target_bpw"]
    assert ps["auto_width_map"]["clean_dead"]["bpw_stored_weights"] > cs["bpw_stored_weights"]
    # --bits needs no budget: nothing is scanned, the mode still reaches the converter.
    capsys.readouterr()
    pb = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bits", "4", "--clean-dead", "zero"))
    assert "reading routed-expert weights" not in capsys.readouterr().err
    assert _clean_dead_tokens(_stage(pb, "convert")["argv"]) == ["--clean-dead", "zero"]
    # Options that make no sense are refused before anything runs.
    for extra, msg in (
        (["--bpw", "3", "--clean-dead-min-tokens", "5"], "--clean-dead-min-tokens: only with --clean-dead empirical"),
        (["--bpw", "3", "--clean-dead", "zero", "--clean-dead-min-tokens", "5"], "only with --clean-dead empirical"),
        (["--bpw", "3", "--clean-dead", "zero", "--clean-dead-epsilon", "0"], "only with --clean-dead empirical"),
        (["--bpw", "3", "--clean-dead", "zero", "--clean-dead-weight-limit", "0.1"],
         "--clean-dead-weight-limit: only with --clean-dead empirical"),
        (["--bpw", "3", "--clean-dead", "empirical", "--clean-dead-min-tokens", "0"], "an integer of at least 1"),
        (["--bpw", "3", "--clean-dead", "empirical", "--clean-dead-weight-limit", "0"], "a finite number above 0"),
        (["--bpw", "3", "--clean-dead", "empirical", "--clean-dead-epsilon", "-1"], "a finite number >= 0"),
        (["--bpw", "3", "--clean-dead", "empirical", "--clean-dead-epsilon", "nan"], "a finite number >= 0"),
    ):
        with pytest.raises(fq_quantize.QuantizeError, match=msg):
            fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *extra))
    # Options that no longer exist are not parsed.
    for gone in (["--clean-dead-align", "3"], ["--clean-dead-reinvest", "size"], ["--clean-dead-weight-limit", "off"]):
        with pytest.raises(SystemExit):
            _args(model_dir, calib_dir, tmp_path, "--bpw", "3", "--clean-dead", "empirical", *gone)


def test_the_scan_is_written_once_and_reused_when_the_weights_match(tmp_path: Path, tiny, monkeypatch):
    model_dir, calib_dir, _ = tiny
    work = tmp_path / "work"
    calls = []
    real_scan = cdp.scan
    monkeypatch.setattr(cdp, "scan", lambda *x, **k: (calls.append(k), real_scan(*x, **k))[1])
    run = ["--bpw", "3.0", "--clean-dead", "zero"]
    p_dry = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *run))
    assert len(calls) == 1 and not work.exists()
    p_first = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *run, dry_run=False))
    assert len(calls) == 2
    assert sorted(f.name for f in work.iterdir()) == ["clean_dead_plan.json", "clean_dead_plan.live.safetensors"]
    stored = cdp.read(work / cdp.PLAN_NAME, masks=True)
    assert stored["layers"]["1"]["kept"] == KEPT and stored["model_fingerprint"] == cdp.model_fingerprint(model_dir)
    before = {f.name: f.read_bytes() for f in work.iterdir()}
    # A resumed run, and a dry run beside it, read the stored plan: same plan, same signature, no new scan.
    for dry_run in (False, True):
        p_again = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *run, dry_run=dry_run))
        assert fq_quantize.plan_signature(p_again) == fq_quantize.plan_signature(p_first)
    assert len(calls) == 2 and {f.name: f.read_bytes() for f in work.iterdir()} == before
    assert p_dry["sizing"] == p_first["sizing"]
    # Other weights are scanned again.
    path = work / cdp.PLAN_NAME
    path.write_text(json.dumps({**json.loads(path.read_text()), "model_fingerprint": "0" * 64}))
    fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *run))
    assert len(calls) == 3


def test_a_dry_run_prices_a_fresh_scan_and_leaves_the_work_folder_as_it_is(tmp_path: Path, tiny):
    model_dir, calib_dir, _ = tiny
    work = tmp_path / "work"
    run = ["--bpw", "3.0", "--clean-dead", "zero"]
    fresh = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *run, dry_run=False))
    # The stored plan is of other weights now: other widths, another fingerprint.
    path = work / cdp.PLAN_NAME
    doc = json.loads(path.read_text())
    lay = doc["layers"]["1"]
    path.write_text(json.dumps({**doc, "model_fingerprint": "0" * 64,
                                "layers": {"1": {**lay, "live": [lay["full"]] * 4, "kept": [lay["full"]] * 4}}}))
    before = {f.name: f.read_bytes() for f in work.iterdir()}
    dry = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *run))
    assert dry["auto_width_map"]["clean_dead"] == fresh["auto_width_map"]["clean_dead"] and dry["sizing"] == fresh["sizing"]
    assert dry["auto_width_map"]["clean_dead"]["removed_params"] == 3 * D * REMOVED
    assert {f.name: f.read_bytes() for f in work.iterdir()} == before


def test_a_dry_run_with_a_sensitivity_directory_tightens_in_memory_only(tmp_path: Path):
    from tests.test_global_per_expert_alloc import _make_moe_model, _make_moe_sens_20

    n_exp, width = 16, 256
    mdir = _make_moe_model(tmp_path / "moe", n_layers=2, n_experts=n_exp, I=width)
    sdir = _make_moe_sens_20(tmp_path / "sens", n_layers=2, n_experts=n_exp)
    work = tmp_path / "work"
    full = {str(l): torch.ones((n_exp, width)) for l in range(2)}
    scan = {"format": cdp.FORMAT, "mode": "zero", "model_fingerprint": cdp.model_fingerprint(mdir), "drafter": True,
            cdp.MASKS: {k: v.to(torch.uint8) for k, v in full.items()}, cdp.NORMS: full,
            "layers": {str(l): {"full": width, "in_dim": D, "live": [width] * n_exp, "kept": [width] * n_exp} for l in range(2)}}
    cdp.write(scan, work / cdp.PLAN_NAME)
    share = torch.ones((n_exp, width))
    share[4:, 100:] = 0.0                                   # experts 4..15 of layer 0 use 100 neurons only
    _shares_file(sdir, share, 10 ** 4, key="0")
    (work / cdp.EMPIRICAL_PLAN_NAME).write_text("left by an earlier run")
    before = {f.name: f.read_bytes() for f in work.iterdir()}
    emp = ["--bpw", "3.2", "--clean-dead", "empirical", "--sensitivity", str(sdir)]
    calib = _make_calib_dir(tmp_path / "calib", rows=4, seq_len=16)
    cs = fq_quantize.build_plan(_args(mdir, calib, tmp_path, *emp))["auto_width_map"]["clean_dead"]
    assert cs["priced_from"] == cdp.ESTIMATE and cs["removed_params"] == 3 * D * 12 * 128
    assert {f.name: f.read_bytes() for f in work.iterdir()} == before
    # The real run writes the tightened plan.
    fq_quantize.build_plan(_args(mdir, calib, tmp_path, *emp, dry_run=False))
    assert cdp.read(work / cdp.EMPIRICAL_PLAN_NAME)["mode"] == "empirical"


def test_empirical_estimates_from_the_scan_until_the_sensitivity_stage_has_run(tmp_path: Path, tiny, capsys):
    model_dir, calib_dir, _ = tiny
    run = ["--bpw", "3.0", "--clean-dead", "empirical", "--clean-dead-min-tokens", "7"]
    pe = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, *run, dry_run=False))
    pz = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "zero"))
    assert pe["sizing"] == pz["sizing"]                     # the scan is the estimate until the flags exist
    argv = _stage(pe, "convert")["argv"]
    assert argv[argv.index("--clean-dead") + 1] == "empirical"
    pm = _stage(pe, "plan_map")
    cfg = pm["config"]
    assert cfg["clean_dead_mode"] == "empirical" and cfg["clean_dead_min_tokens"] == 7
    assert cfg["clean_dead_plan"] == str(tmp_path / "work" / cdp.PLAN_NAME) and json.loads(pm["argv"][1]) == cfg
    # After the sensitivity stage: no fired flags file is an error that says so.
    Path(cfg["sensitivity_dir"]).mkdir(parents=True)
    capsys.readouterr()
    assert fq_quantize._run_plan_map_stage(pm) == 2
    err = capsys.readouterr().err
    assert "did not write" in err and str(Path(cfg["sensitivity_dir"]) / cdp.SHARES_FILE) in err
    assert not (tmp_path / "work" / cdp.EMPIRICAL_PLAN_NAME).exists()
    # A precomputed sensitivity directory must hold the flags already.
    pre = tmp_path / "sens_pre"
    pre.mkdir()
    with pytest.raises(fq_quantize.QuantizeError, match=f"holds no {cdp.SHARES_FILE}"):
        fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "empirical",
                                     "--sensitivity", str(pre)))


def test_plan_map_tightens_the_plan_with_the_shares_and_allocates_again(tmp_path: Path):
    from tests.test_global_per_expert_alloc import _make_moe_model, _make_moe_sens_20

    n_exp, width = 16, 256
    mdir = _make_moe_model(tmp_path / "moe", n_layers=2, n_experts=n_exp, I=width)
    sdir = _make_moe_sens_20(tmp_path / "sens", n_layers=2, n_experts=n_exp)
    work = tmp_path / "work"
    masks = {str(l): torch.ones((n_exp, width), dtype=torch.uint8) for l in range(2)}
    norms = {str(l): torch.ones((n_exp, width), dtype=torch.float32) for l in range(2)}
    scan = {"format": cdp.FORMAT, "mode": "zero", cdp.MASKS: masks, cdp.NORMS: norms,
            "layers": {str(l): {"full": width, "in_dim": D, "live": [width] * n_exp, "kept": [width] * n_exp} for l in range(2)}}
    plan_path = cdp.write(scan, work / cdp.PLAN_NAME)
    fired = torch.ones((n_exp, width), dtype=torch.bool)
    fired[4:, 100:] = False                                 # experts 4..15 of layer 0 fire on 100 neurons only
    save_file({"share_max.0": fired.to(torch.float32), "tokens.0": torch.full((n_exp,), 10 ** 4, dtype=torch.int64),
               "share_max.1": torch.zeros((n_exp, width), dtype=torch.float32), "tokens.1": torch.zeros(n_exp, dtype=torch.int64)},
              str(sdir / cdp.SHARES_FILE), metadata={"format": cds.SHARES_FORMAT})
    cfg = {"bpw": 3.2, "target_gb": None, "tp_safe": 1, "sensitivity": None, "model_settings": None,
           "model": str(mdir), "sensitivity_dir": str(sdir), "per_expert": True,
           "out_map": str(work / "auto_width_map.json"), "out_result": str(work / "plan_map_result.json"),
           "clean_dead_plan": str(plan_path), "clean_dead_mode": "empirical"}
    assert fq_quantize._run_plan_map_stage({"name": "plan_map", "config": cfg}) == 0
    emp = cdp.read(work / cdp.EMPIRICAL_PLAN_NAME, masks=True)
    assert emp["mode"] == "empirical"
    assert emp["layers"]["0"]["kept"] == [256] * 4 + [128] * 12 and emp["layers"]["0"]["live"] == [256] * 4 + [100] * 12
    assert emp["layers"]["1"]["kept"] == [256] * n_exp      # no routed token: nothing measured, not judged
    assert emp["empirical"]["experts_below_floor"] == n_exp and emp["empirical"]["neurons_removed"] == 12 * 156
    assert cdp.read(plan_path)["mode"] == "zero"            # the scan stays for the next resume
    # The map it wrote is the allocation over the tightened widths.
    kw = dict(bpw=3.2, alloc="sensitivity", sensitivity_dir=sdir, per_expert=True)
    want = automap.generate(mdir, **kw, clean_dead_plan=emp)
    assert json.loads((work / "auto_width_map.json").read_text()) == want["width_map"]
    assert want["summary"]["clean_dead"]["mode"] == "empirical"
    assert want["summary"]["clean_dead"]["removed_params"] == 3 * D * 12 * 128
    assert automap.generate(mdir, **kw, clean_dead_plan=str(plan_path), clean_dead_mode="empirical") == want
    # 'zero' with the same directory ignores the flags.
    assert "clean_dead" not in automap.generate(mdir, **kw, clean_dead_plan=str(plan_path))["summary"]


def test_record_shares_reaches_the_sensitivity_stage_alone(tmp_path: Path, tiny):
    model_dir, calib_dir, _ = tiny
    p0 = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0"))
    p1 = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--record-shares"))
    # The stage commands differ, so a run with recording does not resume a run without it (and the other way round).
    assert fq_quantize.plan_signature(p1) != fq_quantize.plan_signature(p0)
    assert not any("--record-shares" in [str(x) for x in s["argv"]] for s in p0["stages"])
    with_option = [s["name"] for s in p1["stages"] if "--record-shares" in [str(x) for x in s["argv"]]]
    assert with_option == ["sensitivity"], with_option
    assert [s["argv"] for s in p1["stages"] if s["name"] != "sensitivity"] == [
        s["argv"] for s in p0["stages"] if s["name"] != "sensitivity"]
    assert not any(str(x).startswith("--clean-dead") for s in p1["stages"] for x in s["argv"])


# ----------------------------------------------------------------------------------------------------------------------
# 'empirical': the shares, the floor and the limit on their way to the converter
# ----------------------------------------------------------------------------------------------------------------------
def test_quantize_hands_the_converter_the_shares_and_the_floor(tmp_path: Path, tiny):
    model_dir, calib_dir, _ = tiny
    sens = tmp_path / "work" / "sensitivity"
    pe = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "empirical",
                                      "--clean-dead-min-tokens", "7", "--clean-dead-epsilon", "0.25"))
    assert _clean_dead_tokens(_stage(pe, "convert")["argv"]) == [
        "--clean-dead", "empirical", "--clean-dead-shares", str(sens),
        "--clean-dead-epsilon", "0.25", "--clean-dead-min-tokens", "7"]
    # The directory is the one this run's sensitivity stage writes and its allocation reads.
    s_argv = [str(x) for x in _stage(pe, "sensitivity")["argv"]]
    assert s_argv[s_argv.index("--out") + 1] == str(sens) and "--record-shares" in s_argv
    cfg = _stage(pe, "plan_map")["config"]
    assert cfg["sensitivity_dir"] == str(sens) and cfg["clean_dead_min_tokens"] == 7 and cfg["clean_dead_epsilon"] == 0.25
    # The conversion gets nothing of the plan beside its width map: no planned numbers to print.
    assert not any(str(x).startswith("--planned") for x in _stage(pe, "convert")["argv"])
    # Without an explicit floor none is forwarded: both sides use their default.
    pd = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "empirical"))
    assert _clean_dead_tokens(_stage(pd, "convert")["argv"])[-2:] == ["--clean-dead-shares", str(sens)]
    assert "clean_dead_min_tokens" not in _stage(pd, "plan_map")["config"]
    assert "clean_dead_epsilon" not in _stage(pd, "plan_map")["config"]
    # The weight limit travels the same way, as a number.
    pw = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "empirical",
                                      "--clean-dead-weight-limit", "0.25"))
    assert _clean_dead_tokens(_stage(pw, "convert")["argv"])[-2:] == ["--clean-dead-weight-limit", "0.25"]
    assert _stage(pw, "plan_map")["config"]["clean_dead_weight_limit"] == 0.25
    assert fq_quantize.plan_signature(pd) != fq_quantize.plan_signature(pe)
    # 'zero' measures nothing and gets no such option.
    pz = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "zero"))
    assert _clean_dead_tokens(_stage(pz, "convert")["argv"]) == ["--clean-dead", "zero"]
    # A run without a sensitivity stage has no first measurement: refused, not converted from one measurement.
    with pytest.raises(fq_quantize.QuantizeError, match="needs the output shares of a sensitivity stage"):
        fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bits", "4", "--clean-dead", "empirical"))
    # A precomputed sensitivity directory is forwarded when it holds the shares, and refused when it does not.
    pre = tmp_path / "pre"
    pre.mkdir()
    opts = {"clean_dead": "empirical", "sensitivity": str(pre), "clean_dead_min_tokens": 3}
    with pytest.raises(fq_quantize.QuantizeError, match=f"holds no {cds.SHARES_FILE}"):
        cdp.convert_argv(["--clean-dead", "empirical"], opts, [], error_cls=fq_quantize.QuantizeError)
    _shares_file(pre, torch.ones((4, I)), 1)
    assert cdp.convert_argv(["--clean-dead", "empirical"], opts, []) == [
        "--clean-dead", "empirical", "--clean-dead-shares", str(pre), "--clean-dead-min-tokens", "3"]


def test_what_needs_no_weights_is_refused_before_they_are_read(tmp_path: Path, tiny, monkeypatch):
    model_dir, calib_dir, _ = tiny
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    scans = []
    monkeypatch.setattr(cdp, "scan", lambda *x, **k: scans.append(1) or pytest.fail("the weights were scanned"))

    def refused(said: str, *extra: str, gpus: str = "") -> None:
        with pytest.raises(fq_quantize.QuantizeError, match=said):
            fq_quantize.build_plan(fq_quantize.parser().parse_args([
                "--model", str(model_dir), "--calib", str(calib_dir), "--out", str(tmp_path / "out"), "--work",
                str(tmp_path / "work"), "--device", "cpu", "--gpus", gpus, "--bpw", "3.0", *extra]))
        assert not scans and not (tmp_path / "work").exists() and not (tmp_path / "out").exists()

    refused("runs with 2 capture shards", "--clean-dead", "empirical", gpus="0,1")
    pre = tmp_path / "pre"
    pre.mkdir()
    refused(f"holds no {cds.SHARES_FILE}", "--clean-dead", "empirical", "--sensitivity", str(pre))
    (pre / cds.SHARES_FILE).write_text("not a share file\n")
    refused("--sensitivity: .* not a fitq.clean_dead_contrib/1 file", "--clean-dead", "empirical", "--sensitivity", str(pre))
    refused("--heal read every routed expert of a layer at one width", "--clean-dead", "empirical", "--heal")
    refused("--heal and --eval read every routed expert", "--clean-dead", "empirical", "--heal", "--eval")


def test_heal_and_eval_are_refused_once_the_scan_shows_a_narrower_expert(tmp_path: Path, tiny):
    model_dir, calib_dir, _ = tiny
    for flag in ("--heal", "--eval"):
        with pytest.raises(fq_quantize.QuantizeError, match=f"{flag} read every routed expert .* zero makes experts narrower"):
            fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "zero", flag,
                                         dry_run=False))
    assert not (tmp_path / "work").exists()                 # also a real run has written nothing by then
    # without cleaning both are scheduled as before
    plan = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--heal", "--eval"))
    assert {"heal", "eval"} <= {s["name"] for s in plan["stages"]}


def test_quantize_records_shares_in_the_sensitivity_stage_only(tmp_path: Path, tiny, monkeypatch):
    model_dir, calib_dir, _ = tiny
    # --gpus 0,1 is checked against the visible devices, and a module of this suite sets them to "" when it is
    # imported: alone this test saw the variable unset, in a whole run it saw no card at all
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    def plan(*extra: str) -> dict:
        return fq_quantize.build_plan(fq_quantize.parser().parse_args([
            "--model", str(model_dir), "--calib", str(calib_dir), "--out", str(tmp_path / "out"), "--work",
            str(tmp_path / "work"), "--device", "cpu", "--gpus", "0,1", "--dry-run", *extra]))

    def argvs(stage: dict) -> list[list[str]]:
        mg = stage.get("multi_gpu") or {}
        return [[str(x) for x in av] for av in (
            stage["argv"], *(sh["argv"] for sh in mg.get("shards", [])), mg.get("merge_argv", []),
            (mg.get("lead") or {}).get("argv", []), *(w["argv"] for w in mg.get("workers", []))) if av]

    pr = plan("--bpw", "3.0", "--record-shares")
    conv = argvs(_stage(pr, "convert"))
    assert len(conv) == 3 and len(argvs(_stage(pr, "sensitivity"))) == 4      # lead and worker; two shards and a merge
    assert any("--capture-shards" in av for av in conv) and not any("--record-shares" in av for av in conv)
    assert all("--record-shares" in av for av in argvs(_stage(pr, "sensitivity")))
    # Without the option, and without the mode that needs the shares, no command of the run changes.
    p0 = plan("--bpw", "3.0")
    assert not any("--record-shares" in av for st in p0["stages"] for av in argvs(st))
    assert argvs(_stage(p0, "convert")) == conv
    # On one GPU as well: the conversion is the same command with and without the option.
    one = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--record-shares"))
    assert "--record-shares" in _stage(one, "sensitivity")["argv"] and "--record-shares" not in _stage(one, "convert")["argv"]
    assert _stage(one, "convert")["argv"] == _stage(
        fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0")), "convert")["argv"]
    # The mode that reads the shares asks the stage for them by itself.
    emp = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "empirical"))
    assert "--record-shares" in _stage(emp, "sensitivity")["argv"]
    # No sensitivity stage in the run: nothing would record.
    with pytest.raises(fq_quantize.QuantizeError, match="--record-shares: this run has no sensitivity stage to record in"):
        plan("--bits", "4", "--record-shares")
    # Removing by the shares needs both measurements whole.
    with pytest.raises(fq_quantize.QuantizeError, match="--clean-dead empirical: the conversion runs with 2 capture shards"):
        plan("--bpw", "3.0", "--clean-dead", "empirical")


def test_quantize_carries_the_weight_limit(tmp_path: Path, tiny):
    model_dir, calib_dir, _ = tiny
    qplan = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--bpw", "3.0", "--clean-dead", "empirical",
                                         "--clean-dead-weight-limit", "0.25", dry_run=False))
    tokens = _clean_dead_tokens(_stage(qplan, "convert")["argv"])
    assert tokens[tokens.index("--clean-dead-weight-limit") + 1] == "0.25"
    assert _stage(qplan, "plan_map")["config"]["clean_dead_weight_limit"] == 0.25
    for bad, msg in ((["--clean-dead", "empirical", "--clean-dead-weight-limit", "0"], "a finite number above 0"),
                     (["--clean-dead", "zero", "--clean-dead-weight-limit", "0.1"],
                      "--clean-dead-weight-limit: only with --clean-dead empirical")):
        with pytest.raises(fq_quantize.QuantizeError, match=msg):
            fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path / "bad", "--bpw", "3.0", *bad, dry_run=False))


def _priced(model_dir: Path, cfg: dict) -> dict:
    """The allocation of a ``plan_map`` configuration (its widths from the headers, not from sensitivities)."""
    return automap.generate(model_dir, **fq_quantize.build_automap_kwargs(
        cfg, alloc="fast", sensitivity_dir=cfg["sensitivity_dir"]))


def test_a_size_target_is_filled_from_the_estimate_and_the_run_says_so(tmp_path: Path, planted, capsys):
    model_dir, calib_dir, spy, plan = planted
    a, b, c = plan["a"], plan["b"], plan["c"]
    d = next(e for e in range(4) if e not in (a, b, c))
    # Expert d (below the floor, like c) has 200 zero down columns: the weights alone leave it two blocks.
    from safetensors.torch import load_file, save_file

    t = load_file(str(model_dir / "model.safetensors"))
    t[P + f"{d}.down_proj.weight"][:, :200] = 0.0
    save_file(t, str(model_dir / "model.safetensors"))
    floor = ["--clean-dead-min-tokens", str(plan["floor"]), "--clean-dead-epsilon", "0"]
    # the size of the uncleaned model at 3 bits per weight, as the request
    gb = repr(_size_gb(model_dir, 3.0))
    qsize = fq_quantize.build_plan(_args(model_dir, calib_dir, tmp_path, "--size", gb, "--clean-dead", "empirical",
                                         *floor, dry_run=False))
    tokens, cfg_size = _clean_dead_tokens(_stage(qsize, "convert")["argv"]), _stage(qsize, "plan_map")["config"]
    _, cfg_rate = _quantize_tokens(tmp_path, model_dir, calib_dir, *floor)
    assert cfg_size["target_gb"] is not None and cfg_rate["target_gb"] is None and cfg_rate["bpw"] == 3.0
    assert not any(k in c for c in (cfg_size, cfg_rate) for k in ("clean_dead_reinvest", "clean_dead_align"))
    assert not any(str(x).startswith("--planned") for x in _stage(qsize, "convert")["argv"])
    # The sensitivity stage saw 128 neurons of every expert fire, on many tokens each.
    p1 = torch.zeros((4, I), dtype=torch.bool)
    live_a = torch.ones(I, dtype=torch.bool)
    live_a[plan["dead"]] = False
    p1[a, live_a.nonzero().flatten()[:128]] = True
    p1[[e for e in range(4) if e != a], :128] = True
    _shares_file(Path(cfg_size["sensitivity_dir"]), p1.float(), 10 ** 4)
    sentence = "A --size target is filled from this estimate, so the package can end slightly above or below it"
    capsys.readouterr()
    rate = _priced(model_dir, cfg_rate)
    err = capsys.readouterr().err
    assert "This is an estimate in both directions" in err and "the package can be larger or smaller than planned" in err
    assert sentence not in err
    size = _priced(model_dir, cfg_size)             # last: its estimate is the one left beside the plan
    err = capsys.readouterr().err
    assert "This is an estimate in both directions" in err and sentence in err
    cs_s, cs_r = size["summary"]["clean_dead"], rate["summary"]["clean_dead"]
    assert (cs_s["mode"], cs_s["priced_from"]) == ("empirical", cdp.ESTIMATE) == (cs_r["mode"], cs_r["priced_from"])
    # the estimate is one block for every expert, for both requests (the weights alone leave 3, 3, 3, 2)
    assert cs_r["expert_params_stored"] == 3 * D * 4 * 128 == cs_s["expert_params_stored"]
    est = Path(cfg_size["clean_dead_plan"]).with_name(cdp.EMPIRICAL_PLAN_NAME)
    assert json.loads(est.read_text())["layers"]["1"]["kept"] == [128] * 4
    # the size request gives the remaining weights more bits than the same model at 3 bits per remaining weight
    assert abs(cs_r["bpw_stored_weights"] - 3.0) <= 1e-4 and cs_s["bpw_stored_weights"] > cs_r["bpw_stored_weights"]
    assert cs_s["disk_bytes"] > cs_r["disk_bytes"]
    # The conversion: a second measurement adds firings to expert a, and expert c is below the floor there.
    out = _convert(tmp_path, model_dir, calib_dir, "sized", tokens)
    log = capsys.readouterr().out
    kept = _widths(out)
    want = [0] * 4
    want[a], want[b], want[c], want[d] = 384, 128, 384, 256
    assert kept == want
    # estimated 4 blocks, written 3 + 1 + 3 + 2 = 9: a (its own pass adds firings), c and d (below the floor there)
    # keep more than the estimate, so this package is above its target. The conversion reports what it wrote.
    run = json.loads((tmp_path / "work_sized" / "run.json").read_text())["clean_dead"]
    assert run["expert_weights_written"] == 3 * D * sum(want) > cs_s["expert_params_stored"]
    assert not {"planned", "planned_disk_bytes", "blocks"} & set(run)
    assert f"clean-dead empirical: {3 * D * sum(want)} of {3 * D * 4 * I} routed-expert weights written (2 of 4 experts narrower)" in log
    wrote = inspect_model(model_dir, clean_dead_plan={
        "format": cdp.FORMAT, "mode": "empirical",
        "layers": {"1": {"full": I, "in_dim": D, "live": kept, "kept": kept}}})
    priced = inspect_model(model_dir, clean_dead_plan=json.loads(est.read_text()))
    bytes_size, est_size = (_solve_bytes(i["units"], size["width_map"]["groups"]) for i in (wrote, priced))
    bytes_rate, est_rate = (_solve_bytes(i["units"], rate["width_map"]["groups"]) for i in (wrote, priced))
    assert est_rate == cs_r["solve_bytes"]          # (a size request counts the output head in its solved bytes too)
    assert bytes_rate > est_rate                    # the estimate was too small here: one block planned, more kept
    assert bytes_size > est_size                    # and so the size request is exceeded
    print(f"kept {kept}; size request: planned {est_size:.0f} B, written widths cost {bytes_size:.0f} B; "
          f"bits-per-weight request: estimated {est_rate:.0f} B, written widths cost {bytes_rate:.0f} B")


def test_the_estimate_can_also_be_too_large(tmp_path: Path, planted, capsys):
    """The floor counts the tokens of the conversion's own pass. Floor 10: the sensitivity stage routed 9 tokens to
    expert b, so the plan counts its structural width; the conversion routes more than 10 and stores one block."""
    model_dir, calib_dir, spy, plan = planted
    b = plan["b"]
    tokens, cfg = _quantize_tokens(tmp_path, model_dir, calib_dir, "--clean-dead-min-tokens", "10", "--clean-dead-epsilon", "0")
    routed = torch.full((4,), 1000)
    routed[b] = 9
    _shares_file(Path(cfg["sensitivity_dir"]), torch.zeros((4, I)), routed)
    capsys.readouterr()
    priced = _priced(model_dir, cfg)
    err = capsys.readouterr().err
    assert "larger or smaller than planned" in err and "A --size target" not in err
    assert priced["summary"]["clean_dead"]["priced_from"] == cdp.ESTIMATE == "phase1_estimate"
    planned = cdp.read(tmp_path / "work" / cdp.EMPIRICAL_PLAN_NAME)
    assert planned["layers"]["1"]["kept"][b] == 384 and planned["empirical"]["experts_below_floor"] == 1
    out = _convert(tmp_path, model_dir, calib_dir, "floor10", tokens)
    assert plan["counts"][b] >= 10 and spy.flags[b][1] == plan["counts"][b]
    assert _widths(out)[b] == 128


# ----------------------------------------------------------------------------------------------------------------------
# 'fitq quantize' resumed after the share file changed under the same path
# ----------------------------------------------------------------------------------------------------------------------
def _in_process_stages(monkeypatch, stop_before: list[str]):
    """Run the stages ``fitq quantize`` starts as processes in this one. A module named in ``stop_before`` fails once
    without running (the pipeline is interrupted there). Returns the list of modules that ran."""
    import importlib

    ran: list[str] = []

    def run(module: str, argv, extra_env=None) -> int:
        if module in stop_before:
            stop_before.remove(module)
            return 1
        ran.append(module)
        try:
            rc = importlib.import_module(module).main([str(x) for x in argv])
        except SystemExit as e:
            if e.code not in (None, 0):
                print(f"stage {module}: {e.code}")
            rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 2)
        return int(rc or 0)

    monkeypatch.setattr(fq_quantize, "_run_stage_subprocess", run)
    return ran


def test_quantize_resumed_with_other_shares_under_the_same_path(tmp_path: Path, planted, monkeypatch, capsys):
    model_dir, calib_dir, _spy, plan = planted
    work, out = tmp_path / "work", tmp_path / "out"
    argv = ["--model", str(model_dir), "--calib", str(calib_dir), "--out", str(out), "--work", str(work),
            "--device", "cpu", "--gpus", "", "--bpw", "3.0", "--clean-dead", "empirical", "--clean-dead-min-tokens",
            str(plan["floor"]), "--yes", "--keep-work"]
    flags = work / "sensitivity" / cds.SHARES_FILE

    def states() -> dict:
        return {k: v["state"] for k, v in json.loads((work / "pipeline_state.json").read_text())["stages"].items()}

    # The run is interrupted after its allocation and before its conversion.
    ran = _in_process_stages(monkeypatch, stop_before=["fitq.convert.driver"])
    assert fq_quantize.main(argv) == 1
    assert states()["plan_map"] == "done" and states()["convert"] == "failed" and "fitq.convert.driver" not in ran
    first = cds.file_digest(flags)
    result = work / "plan_map_result.json"
    assert json.loads(result.read_text())["shares_sha256"] == first
    map_first = (work / "auto_width_map.json").read_bytes()

    # (a) other flags under the same path: every expert fired on one block only. The allocation runs again from
    # them, and the conversion reads the same ones.
    one_block = torch.zeros((4, I), dtype=torch.bool)
    one_block[:, :128] = True
    _shares_file(flags, one_block.float(), 1000)
    second = cds.file_digest(flags)
    assert second != first
    ran.clear()
    capsys.readouterr()
    assert fq_quantize.main(argv) == 0
    io = capsys.readouterr()
    assert "are not the ones the allocation was made from" in io.err and "stage plan_map runs again" in io.err
    assert "stage=sensitivity state=done (skipping)" in io.out and "stage=plan_map module=" in io.out
    assert ran[0] == "fitq.convert.driver" and all(v == "done" for v in states().values())
    assert json.loads(result.read_text())["shares_sha256"] == second
    recipe = json.loads((out / MANIFEST_NAME).read_text())["meta"]["recipe"]["clean_dead"]
    assert recipe["shares_sha256"] == second
    print("width map changed by the new allocation:", (work / "auto_width_map.json").read_bytes() != map_first)

    # A resume with nothing changed skips every stage.
    ran.clear()
    capsys.readouterr()
    assert fq_quantize.main(argv) == 0 and ran == []
    assert "runs again" not in capsys.readouterr().err

    # (b) the conversion is finished and the flags change again: the package is not taken as this run's result.
    one_block[:, 128:256] = True
    _shares_file(flags, one_block.float(), 1000)
    package = _file_hashes(out)
    before = (work / "pipeline_state.json").read_bytes()
    capsys.readouterr()
    assert fq_quantize.main(argv) == 2
    err = capsys.readouterr().err
    assert "was converted with other output shares" in err and "put the file back" in err
    assert ran == [] and _file_hashes(out) == package and (work / "pipeline_state.json").read_bytes() == before
    # With the flags back the run is whole again.
    _shares_file(flags, torch.cat((torch.ones((4, 128)), torch.zeros((4, 256))), 1), 1000)
    assert cds.file_digest(flags) == second and fq_quantize.main(argv) == 0 and ran == []
    # A finished package that does not say which share file it was converted with is not trusted.
    man = json.loads((out / MANIFEST_NAME).read_text())
    del man["meta"]["recipe"]["clean_dead"]["shares_sha256"]
    (out / MANIFEST_NAME).write_text(json.dumps(man))
    capsys.readouterr()
    assert fq_quantize.main(argv) == 2 and ran == []
    assert "does not say which output shares it was converted with" in capsys.readouterr().err
