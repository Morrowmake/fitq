# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Focused tests for FITQ 2.0 ``--fast-conversion`` behavior across MoE, Dense, and ``--personalize``."""
from __future__ import annotations

from pathlib import Path

from fitq import cli_ux
from fitq import quantize as fq_quantize
from fitq.budget.fisher_stage import fisher_rows_probes
from tests.test_fitq2_modes_and_hybrid import _make_prebuilt_calib, _make_stub_moe
from tests.test_presets_and_role_shorthand import _make_stub_dense


def test_fisher_rows_probes_fast_conversion_vs_default() -> None:
    """1-Bwd Fisher uses (128, 2) under --fast-conversion and (256, 4) by default."""
    assert fisher_rows_probes("standard", fast_conversion=False) == (256, 4)
    assert fisher_rows_probes("balanced", fast_conversion=False) == (256, 4)
    assert fisher_rows_probes("standard", fast_conversion=True) == (128, 2)
    assert fisher_rows_probes("balanced", fast_conversion=True) == (128, 2)
    assert fisher_rows_probes("max", fast_conversion=True) == (256, 4)
    assert fisher_rows_probes("fast", fast_conversion=False) == (128, 2)


def test_moe_fast_conversion_uses_fused_hout_keeps_full_beams_calib_and_personalize(tmp_path: Path, capsys) -> None:
    """MoE --fast-conversion runs 128x2 fused Fisher+H_out (2-sided, no standalone hout stage),
    keeps full 1x beams + MoE calib rows, and composes cleanly with fused --personalize H_out blending."""
    mdir = _make_stub_moe(tmp_path / "moe", n_layers=4, n_experts=16)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    raw_calib = tmp_path / "raw_calib.jsonl"
    raw_calib.write_text('{"text": "general calibration sample document"}\n', encoding="utf-8")
    pdata = tmp_path / "personal.jsonl"
    pdata.write_text('{"text": "personal session trace sample"}\n', encoding="utf-8")
    out = tmp_path / "out"

    # 1. MoE default vs --fast-conversion (prebuilt calib)
    p_def = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "3.2", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    capsys.readouterr()
    p_fc = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "3.2", "--fast-conversion", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    err_fc = capsys.readouterr().err

    assert p_fc["fast_conversion"] is True
    assert p_fc["effort"] is None
    assert p_fc["starts"] == 1
    assert fq_quantize.plan_signature(p_def) != fq_quantize.plan_signature(p_fc)

    st_fc = {s["name"]: s for s in p_fc["stages"]}
    assert "hout" not in st_fc
    assert st_fc["sensitivity"]["module"] == "fitq.budget.fisher_sens"
    sav = st_fc["sensitivity"]["argv"]
    assert sav[sav.index("--max-rows") + 1] == "128"
    assert sav[sav.index("--probes") + 1] == "2"
    assert "--emit-hout" in sav
    assert sav[sav.index("--hout-sums") + 1] == "split"

    cav = st_fc["convert"]["argv"]
    assert cav[cav.index("--rounding") + 1] == "twosided"
    assert cav[cav.index("--hout") + 1] == sav[sav.index("--emit-hout") + 1]
    assert cav[cav.index("--hout-sums") + 1] == "split"
    assert "--effort" not in cav
    assert "fused 2-sided H_out" in err_fc
    assert "1-bwd Fisher 128x2" in err_fc
    assert "1x beams" in err_fc
    assert "fast 1/2 beams" not in err_fc

    # 2. Raw calib ingestion keeps full MoE base calib rows + auto coverage pool (never starved to 128)
    p_raw = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "3.2", "--fast-conversion", "--calib", str(raw_calib), "--device", "cpu", "--dry-run",
    ]))
    ingest_cfg = next(s for s in p_raw["stages"] if s["name"] == "ingest")["config"]
    assert ingest_cfg["rows"] == fq_quantize.DEFAULT_FITQ2_MOE_BASE_CALIB_ROWS
    assert ingest_cfg["extra_coverage_rows"] >= fq_quantize.DEFAULT_FITQ2_MOE_BASE_CALIB_ROWS

    # 3. MoE --fast-conversion + --personalize: fused 128x2 gen + pers H_out + blend_hout (no standalone hout),
    #    keeps Reserve-Floor safe floor + full 1x beams + calib_personal_blend
    p_pers = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "3.2", "--fast-conversion", "--personalize", str(pdata),
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    st_p = {s["name"]: s for s in p_pers["stages"]}
    assert p_pers["fast_conversion"] is True
    assert p_pers["effort"] is None
    assert p_pers.get("expert_safe_floor") is True
    assert "hout" not in st_p
    assert "blend_personal_calib" in st_p
    assert "blend_hout" in st_p
    for sname in ("sensitivity", "sensitivity_personal"):
        av = st_p[sname]["argv"]
        assert av[av.index("--max-rows") + 1] == "128"
        assert av[av.index("--probes") + 1] == "2"
        assert "--emit-hout" in av
    cav_p = st_p["convert"]["argv"]
    assert cav_p[cav_p.index("--rounding") + 1] == "twosided"
    assert "--hout" in cav_p
    assert cav_p[cav_p.index("--hout-sums") + 1] == "split"
    assert "--effort" not in cav_p


def test_dense_fast_conversion_keeps_hout_uses_128x2_fisher_and_fast_beams(tmp_path: Path, capsys) -> None:
    """Dense --fast-conversion fuses H_out into 128x2 Fisher when Fisher is enabled, keeps standalone H_out
    on structural default, enables --effort fast, and uses DEFAULT_DENSE_CALIB_ROWS on raw ingest."""
    mdir = _make_stub_dense(tmp_path / "dense", n_layers=4)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    raw_calib = tmp_path / "raw_calib.jsonl"
    raw_calib.write_text('{"text": "dense calibration sample document"}\n', encoding="utf-8")
    out = tmp_path / "out"

    capsys.readouterr()
    p_fc = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "4.0", "--sensitivity-method", "fisher",
        "--fast-conversion", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    err_fc = capsys.readouterr().err

    assert p_fc["fast_conversion"] is True
    assert p_fc["effort"] == "fast"
    st_fc = {s["name"]: s for s in p_fc["stages"]}
    assert "hout" not in st_fc
    sav = st_fc["sensitivity"]["argv"]
    assert sav[sav.index("--max-rows") + 1] == "128"
    assert sav[sav.index("--probes") + 1] == "2"
    assert "--emit-hout" in sav

    cav = st_fc["convert"]["argv"]
    assert cav[cav.index("--rounding") + 1] == "twosided"
    assert "--hout" in cav
    assert cav[cav.index("--effort") + 1] == "fast"
    assert "fused 2-sided H_out" in err_fc
    assert "1-bwd Fisher 128x2" in err_fc
    assert "fast 1/2 beams" in err_fc

    # Raw calib on dense --fast-conversion uses DEFAULT_DENSE_CALIB_ROWS and standalone H_out
    p_raw = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "4.0", "--fast-conversion", "--calib", str(raw_calib), "--device", "cpu", "--dry-run",
    ]))
    assert any(s["name"] == "hout" for s in p_raw["stages"])
    ingest_cfg = next(s for s in p_raw["stages"] if s["name"] == "ingest")["config"]
    assert ingest_cfg["rows"] == fq_quantize.DEFAULT_DENSE_CALIB_ROWS


def test_explicit_effort_override_respected_on_moe_and_dense(tmp_path: Path) -> None:
    """Explicit --effort override always wins on both MoE and Dense under --fast-conversion."""
    moe_dir = _make_stub_moe(tmp_path / "moe", n_layers=4, n_experts=8)
    dense_dir = _make_stub_dense(tmp_path / "dense", n_layers=4)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    out = tmp_path / "out"

    # MoE + --fast-conversion + explicit --effort fast / 2x
    for eff in ("fast", "2x"):
        p_m = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(moe_dir), str(out), "--bpw", "3.2", "--fast-conversion", "--effort", eff,
            "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))
        assert p_m["effort"] == eff
        st_m = {s["name"]: s for s in p_m["stages"]}
        assert "hout" not in st_m
        assert "--emit-hout" in st_m["sensitivity"]["argv"]
        cav_m = st_m["convert"]["argv"]
        assert cav_m[cav_m.index("--effort") + 1] == eff
        assert cav_m[cav_m.index("--rounding") + 1] == "twosided"

    # Dense + --fast-conversion + explicit --effort 1x / 2x
    for eff in ("1x", "2x"):
        p_d = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(dense_dir), str(out), "--bpw", "4.0", "--fast-conversion", "--effort", eff,
            "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))
        assert p_d["effort"] == eff
        st_d = {s["name"]: s for s in p_d["stages"]}
        assert "hout" in st_d
        cav_d = st_d["convert"]["argv"]
        assert cav_d[cav_d.index("--effort") + 1] == eff
        assert cav_d[cav_d.index("--rounding") + 1] == "twosided"


def test_preflight_eta_and_card_reflect_moe_vs_dense_fast_conversion() -> None:
    """Preflight ETA & card distinguish MoE (0 H_out + 128x2 Fisher + 1x beams) vs Dense (H_out + 1/2 beams)."""
    dc_probe = {
        "backend": "cuda", "gpu_count": 4, "fp64_tier": "1/2", "cpu_count": 64,
        "gpus": [{"id": str(i), "name": "Datacenter GPU", "vram_total_gib": 64.0, "vram_free_gib": 63.0, "fp64_tier": "1/2"} for i in range(4)],
        "host_ram_total_gib": 256.0, "host_ram_avail_gib": 200.0, "shm_free_gib": 64.0,
    }
    for is_moe, n_exp in ((True, 256), (True, 16), (False, 0)):
        e_def = cli_ux.estimate_convert_eta_seconds(
            kept_gpu_params=35_000_000_000, is_moe=is_moe, n_experts=n_exp,
            fast_conversion=False, n_gpus=4, probe_info=dc_probe,
        )
        e_fast = cli_ux.estimate_convert_eta_seconds(
            kept_gpu_params=35_000_000_000, is_moe=is_moe, n_experts=n_exp,
            fast_conversion=True, n_gpus=4, probe_info=dc_probe,
        )
        assert e_fast["seconds"] < e_def["seconds"]

    base_stub = {
        "model": "/models/Stub", "out": "/tmp/out", "looped": False,
        "fitq_format": "2.0-dev", "fast_conversion": True, "gpus": ["0", "1", "2", "3"],
        "total_params": 35_000_000_000, "sizing": {"predicted_bpw": 3.2, "gpu_weights_gb": 14.0},
        "auto_width_map": {"kept_gpu_params": 35_000_000_000}, "shard_gb": 4.0,
    }
    card_moe = cli_ux.format_convert_preflight_card(
        {**base_stub, "moe": True}, info={"n_layers": 40, "n_experts": 256}, probe_info=dc_probe,
    )
    card_dense = cli_ux.format_convert_preflight_card(
        {**base_stub, "moe": False}, info={"n_layers": 40, "n_experts": 0}, probe_info=dc_probe,
    )
    assert "default 2-sided H_out + full Fisher" in card_moe
    assert "default full beams" in card_dense
