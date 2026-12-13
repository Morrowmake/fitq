# SPDX-License-Identifier: Apache-2.0
"""fitq quantize --max-hours: the budget reaches hout / convert at run time, a pause (exit 3) resumes with the same
command (any --max-hours), and a used-up budget starts no new stage. Stage subprocesses are stubbed (CPU only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_unified_allocator import _make_dense_headers, _make_prebuilt_calib  # noqa: E402

from fitq import quantize  # noqa: E402


def _args(tmp_path, *extra):
    return ["--model", str(tmp_path / "m"), "--out", str(tmp_path / "out"), "--text", str(tmp_path / "calib"),
            "--bits", "4", "--quality", "standard", "--device", "cpu", *extra]


def _setup(tmp_path):
    _make_dense_headers(tmp_path / "m", n_layers=2, D=256, I=512, V=1024)
    _make_prebuilt_calib(tmp_path / "calib")


def _stub(monkeypatch, rcs):
    calls = []
    monkeypatch.setattr(quantize, "_preflight_checks", lambda plan, a: None)   # headers-only model: no tokenizer

    def fake(mod, argv, *, extra_env=None):
        calls.append((mod, list(argv)))
        return rcs.get(mod.rsplit(".", 1)[-1], 0)
    monkeypatch.setattr(quantize, "_run_stage_subprocess", fake)
    return calls


def _val(argv, flag):
    return float(argv[argv.index(flag) + 1]) if flag in argv else None


def test_budget_reaches_stages_and_pause_resumes(tmp_path, monkeypatch):
    _setup(tmp_path)
    calls = _stub(monkeypatch, {"hout": 3})              # hout pauses at its budget
    assert quantize.main(_args(tmp_path, "--max-hours", "2")) == 3
    hout = [a for m, a in calls if m.endswith(".hout")]
    assert len(hout) == 1 and 119.0 < _val(hout[0], "--max-minutes") <= 120.0
    assert not any(m.endswith(".driver") for m, _ in calls)

    calls = _stub(monkeypatch, {})
    # resume with another budget: same plan signature, hout runs again (it resumes inside), then convert
    rc = quantize.main(_args(tmp_path, "--max-hours", "5"))
    mods = [m.rsplit(".", 1)[-1] for m, _ in calls]
    assert mods[:2] == ["hout", "driver"], mods
    assert 299.0 < _val(calls[1][1], "--budget-min") <= 300.0
    assert rc != 3   # not paused again (the stubbed stages write nothing, so what follows them may fail)


def test_no_budget_leaves_argv_unchanged(tmp_path, monkeypatch):
    _setup(tmp_path)
    calls = _stub(monkeypatch, {"hout": 3})
    assert quantize.main(_args(tmp_path)) == 3
    hout = calls[0][1]
    assert _val(hout, "--max-minutes") == 0.0            # fitq quantize's own unlimited value
    assert "--budget-min" not in hout


def test_used_up_budget_starts_no_stage(tmp_path, monkeypatch):
    _setup(tmp_path)
    calls = _stub(monkeypatch, {})
    assert quantize.main(_args(tmp_path, "--max-hours", "0.001")) == 3   # 3.6 s < the 1 min floor
    assert calls == []
    st = json.loads(next((tmp_path / "out.work").glob("**/pipeline_state.json")).read_text())
    assert any(v.get("state") == "paused" for v in st["stages"].values())
