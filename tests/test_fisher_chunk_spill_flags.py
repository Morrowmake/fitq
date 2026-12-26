# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit and CLI tests for explicit --chunk-rows and --act-spill overrides in fisher_sens."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fitq.budget import fisher_sens as fs
from fitq.budget.fisher_math import FisherSensitivityError
from fitq.budget.sens_chunk import choose_spill_chunk_rows, parse_act_spill_opt, parse_chunk_rows_opt
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir


def test_parse_chunk_rows_and_act_spill_precedence_and_refusals(monkeypatch):
    """CLI values override env vars, 'auto' falls back to env, and invalid values fail loudly."""
    monkeypatch.delenv("FITQ_FISHER_CHUNK_ROWS", raising=False)
    monkeypatch.delenv("FITQ_FISHER_ACT_SPILL", raising=False)
    assert parse_chunk_rows_opt("auto") is None
    assert parse_act_spill_opt("auto") is None

    monkeypatch.setenv("FITQ_FISHER_CHUNK_ROWS", "24")
    monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "on")
    assert parse_chunk_rows_opt("auto") == 24
    assert parse_chunk_rows_opt("12") == 12
    assert parse_act_spill_opt("auto") is True
    assert parse_act_spill_opt("off") is False

    for bad_cr in ("0", "-4", "bogus", True):
        with pytest.raises(FisherSensitivityError):
            parse_chunk_rows_opt(bad_cr, error_cls=FisherSensitivityError)
    with pytest.raises(FisherSensitivityError):
        parse_act_spill_opt("maybe", error_cls=FisherSensitivityError)


def test_choose_spill_chunk_rows_honors_explicit_act_spill(tmp_path: Path, monkeypatch):
    """explicit_act_spill=False overrides FITQ_FISHER_ACT_SPILL=1 and explicit_act_spill=True overrides =0."""
    kw = dict(
        B=16, S=64, A=4, n_probes=2, carry_w=32, saved_w=32, compact_history=False,
        huge_layer_vram=False, elem_b=2, dev=torch.device("cpu"), sh_num=1,
        ram_chunk_rows=4, bwd_bs=2, spill_parent=tmp_path,
    )
    monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "1")
    assert choose_spill_chunk_rows(**kw, explicit_act_spill=False) == (False, 4)
    monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "0")
    use_sp, _ = choose_spill_chunk_rows(**kw, explicit_act_spill=True)
    assert use_sp is True


def test_cli_flags_override_execution_and_multigpu_forwarding(tmp_path: Path, monkeypatch):
    """--chunk-rows and --act-spill apply cleanly in single-run E2E and forward identically to multi-GPU workers."""
    ns_def = fs.parser().parse_args(["--out", str(tmp_path)])
    assert ns_def.chunk_rows == "auto" and ns_def.act_spill == "auto"
    assert not hasattr(ns_def, "io_probe")

    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_fl", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "t_fl", n_rows=4, seq_len=12, vocab=64, seed=42)
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 2)

    res_sp = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_sp", device="cpu", max_rows=4, max_tokens=12,
        n_probes=2, seed=7, chunk_rows=2, act_spill="on",
    )
    res_ram = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_ram", device="cpu", max_rows=4, max_tokens=12,
        n_probes=2, seed=7, chunk_rows=2, act_spill="off",
    )
    assert res_sp["document"]["units"] == res_ram["document"]["units"]
    assert list((tmp_path / "out_sp").glob(".act_spill_*")) == []

    # Invalid flag fails fast before model execution.
    with pytest.raises(FisherSensitivityError):
        fs.run_fisher_sensitivity(model_dir, text_dir, tmp_path / "out_bad", device="cpu", chunk_rows=0)

    # Multi-GPU forwarding passes identical --chunk-rows and --act-spill to every worker.
    captured_stage: list[dict] = []
    monkeypatch.setattr("fitq.convert.runtime.subprocess_orch.parse_gpus", lambda spec, **kw: [x.strip() for x in str(spec).split(",")])
    monkeypatch.setattr(
        "fitq.convert.runtime.subprocess_orch.run_parallel_shard_merge",
        lambda stage, **kw: (captured_stage.append(stage) or 0),
    )
    a = fs.parser().parse_args([
        "--model", str(model_dir), "--text", str(text_dir), "--out", str(tmp_path / "out_mg"),
        "--gpus", "0,1", "--chunk-rows", "64", "--act-spill", "on",
    ])
    assert fs._run_multigpu_cli(a) == 0
    for sh in captured_stage[0]["multi_gpu"]["shards"]:
        av = sh["argv"]
        assert av[av.index("--chunk-rows") + 1] == "64"
        assert av[av.index("--act-spill") + 1] == "on"
