# SPDX-License-Identifier: Apache-2.0
"""--clean-dead zero in ``fitq quantize``: the scan, its reuse, dry-run hygiene, and stage forwarding."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fitq import quantize as fq_quantize
from fitq.budget import clean_dead_plan as cdp
from tests.test_clean_dead_budget import D, KEPT, REMOVED, _size_gb
from tests.test_clean_dead_convert import tiny  # noqa: F401  (fixture)
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _stub_transformers_version_if_missing,
    cpu_trellis,
)


def _clean_dead_tokens(argv: list[str]) -> list[str]:
    """The ``--clean-dead*`` options of a stage command, with their values."""
    out: list[str] = []
    for i, tok in enumerate(argv):
        if str(tok).startswith("--clean-dead"):
            out += [str(tok), str(argv[i + 1])]
    return out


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
