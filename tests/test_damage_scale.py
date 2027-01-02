# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Pass 0.5 multi-width empirical KL damage-scale calibration (fitq.budget.damage_scale)."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.budget import automap
from fitq.budget.damage_scale import (
    DAMAGE_SCALE_FORMAT,
    DEFAULT_CORE_WIDTHS,
    DEFAULT_EXPERT_WIDTHS,
    DamageScaleError,
    _parse_damage_scale_shard,
    _score_final_hiddens,
    _score_head_widths,
    _solve_small_nnls,
    _spawn_expert_task_streaming,
    _spawn_task_branches,
    apply_damage_scale_to_curves,
    build_damage_scale_curve,
    compact_damage_scale_payload,
    diagnose_damage_scale_fit,
    fit_damage_scale_params,
    load_damage_scale_doc,
    merge_damage_scale_shards,
    parser as damage_scale_parser,
    resolve_anchor_widths,
    resolve_damage_scale_sigma,
    summarize_damage_scale_chaos,
    validate_damage_scale_doc,
)
from fitq.budget.fisher_math import (
    FISHER_METHOD,
    FISHER_SHARD_SCHEMA,
    FisherSensitivityError,
    _finalize_fisher_document,
    merge_fisher_shards,
)
from fitq.budget.inspect_model import AllocUnit
from fitq.budget.router_stein import build_stein_router_config
from fitq.budget.rules import WIDTH_MSE, WIDTH_ORDER


def test_anchor_width_resolution_and_min_filters() -> None:
    assert DEFAULT_EXPERT_WIDTHS == ("fq0p75", "fq1p5", "fq3", "fq6")
    assert DEFAULT_CORE_WIDTHS == ("fq1", "fq3", "fq6")
    assert "fq6" in DEFAULT_EXPERT_WIDTHS and "fq6" in DEFAULT_CORE_WIDTHS
    assert resolve_anchor_widths(None, default_widths=DEFAULT_EXPERT_WIDTHS) == DEFAULT_EXPERT_WIDTHS
    assert resolve_anchor_widths(None, default_widths=DEFAULT_EXPERT_WIDTHS, min_width="fq1p25") == (
        "fq1p5", "fq3", "fq6",
    )
    assert resolve_anchor_widths("1.5,1.25,3,2", default_widths=DEFAULT_EXPERT_WIDTHS, min_width="1.5") == (
        "fq1p5", "fq2", "fq3",
    )
    assert resolve_anchor_widths(None, default_widths=DEFAULT_CORE_WIDTHS, min_width="fq3") == ("fq3", "fq6")
    assert resolve_anchor_widths(None, default_widths=DEFAULT_CORE_WIDTHS, min_width="fq4") == ("fq6",)
    help_txt = damage_scale_parser().format_help()
    assert "fq0p75,fq1p5,fq3,fq6" in help_txt
    assert "fq1,fq3,fq6" in help_txt
    parsed_alias = damage_scale_parser().parse_args([
        "--model", "m", "--text", "t", "--out", "o",
        "--expert-widths", "fq1,fq3,fq6", "--core-widths", "fq2,fq6", "--width-shard", "0/2",
    ])
    assert parsed_alias.widths_expert == "fq1,fq3,fq6"
    assert parsed_alias.widths_core == "fq2,fq6"
    assert parsed_alias.shard == "0/2"
    with pytest.raises(DamageScaleError, match="filtered out"):
        resolve_anchor_widths("fq1p25,fq1p5", default_widths=DEFAULT_EXPERT_WIDTHS, min_width="fq3")
    with pytest.raises(DamageScaleError, match="unsupported width"):
        resolve_anchor_widths("fq99", default_widths=DEFAULT_EXPERT_WIDTHS)


def test_damage_scale_schema_fail_closed(tmp_path: Path) -> None:
    bad_fmt = tmp_path / "bad_fmt.json"
    bad_fmt.write_text(json.dumps({"format": "wrong/1", "units": {"L0.mlp": {"fq3": 0.01}}}), encoding="utf-8")
    with pytest.raises(DamageScaleError, match="unexpected format"):
        load_damage_scale_doc(bad_fmt)

    bad_neg = tmp_path / "bad_neg.json"
    bad_neg.write_text(json.dumps({"format": DAMAGE_SCALE_FORMAT, "units": {"L0.mlp": {"fq3": -0.01}}}), encoding="utf-8")
    with pytest.raises(DamageScaleError, match="finite and >= 0"):
        load_damage_scale_doc(bad_neg)

    bad_w = tmp_path / "bad_w.json"
    bad_w.write_text(json.dumps({"format": DAMAGE_SCALE_FORMAT, "units": {"L0.mlp": {"fq9": 0.01}}}), encoding="utf-8")
    with pytest.raises(DamageScaleError, match="unknown width"):
        load_damage_scale_doc(bad_w)

    with pytest.raises(DamageScaleError, match="file not found"):
        load_damage_scale_doc(tmp_path / "missing.json")


def test_build_damage_scale_curve_monotone_wnnls_and_chaos_smoothness() -> None:
    """Verify physics W-NNLS curve (C + b*sqrt(MSE) + a*MSE), monotonicity, and zero kink/clamp artifacts."""
    # Early MoE layer with strong 0->eps chaos floor and sublinear routing-flip curvature (e.g. down_proj)
    raw_early_dn = {
        "fq1p25": 0.003162,
        "fq1p5": 0.002627,
        "fq1p75": 0.002432,
        "fq2": 0.002286,
        "fq3": 0.001704,
    }
    c_hat, b_hat, a_hat = fit_damage_scale_params(raw_early_dn)
    assert c_hat > 0.001 and b_hat > 0.0 and a_hat > 0.0
    c_dn = build_damage_scale_curve(raw_early_dn)
    c_dn_raw = build_damage_scale_curve(raw_early_dn, subtract_chaos_floor=False)
    assert tuple(c_dn.keys()) == WIDTH_ORDER

    # Strictly non-increasing along WIDTH_ORDER
    vals = [c_dn[w] for w in WIDTH_ORDER]
    assert all(vals[i] >= vals[i + 1] >= 0.0 for i in range(len(vals) - 1))

    # Chaos-subtracted vs raw differs by exact constant c_hat across all widths
    for w in ("fq0p75", "fq1p5", "fq3", "fq6"):
        assert c_dn_raw[w] - c_dn[w] == pytest.approx(c_hat, abs=1e-8)

    # Smooth curvature across fq3..fq6: slope ratio bounded smoothly between linear-MSE and sqrt-MSE (zero kink)
    d_34 = c_dn["fq3"] - c_dn["fq4"]
    d_46 = c_dn["fq4"] - c_dn["fq6"]
    lin_ratio = (WIDTH_MSE["fq4"] - WIDTH_MSE["fq6"]) / (WIDTH_MSE["fq3"] - WIDTH_MSE["fq4"])
    sqrt_ratio = (math.sqrt(WIDTH_MSE["fq4"]) - math.sqrt(WIDTH_MSE["fq6"])) / (
        math.sqrt(WIDTH_MSE["fq3"]) - math.sqrt(WIDTH_MSE["fq4"])
    )
    assert lin_ratio - 1e-4 <= (d_46 / d_34) <= sqrt_ratio + 1e-4
    assert c_dn["fq3"] < c_dn["fq2p5"] < c_dn["fq2"]
    assert c_dn["fq0p5"] > c_dn["fq1"] > c_dn["fq1p25"]

    # Late MoE layer with near-zero chaos floor recovers clean linear Fisher scaling (c == 0, b == 0)
    raw_late = {
        "fq1p25": 0.019372,
        "fq1p5": 0.011994,
        "fq1p75": 0.009065,
        "fq2": 0.005828,
        "fq3": 0.001547,
    }
    c_l, b_l, a_l = fit_damage_scale_params(raw_late)
    assert c_l == pytest.approx(0.0, abs=1e-12)
    assert b_l == pytest.approx(0.0, abs=1e-12)
    assert a_l > 0.08
    c_late = build_damage_scale_curve(raw_late)
    assert c_late["fq3"] == pytest.approx(a_l * WIDTH_MSE["fq3"], rel=1e-5)
    assert c_late["fq4"] / c_late["fq3"] == pytest.approx(WIDTH_MSE["fq4"] / WIDTH_MSE["fq3"], rel=1e-4)
    assert c_late["fq1p25"] > 0.016


def test_wnnls_curve_exact_recovery_edge_cases_and_high_chaos_artifacts() -> None:
    """Verify exact (C, b, a) recovery, 1/2/3/4+ anchor behavior, scale invariance, and high-chaos artifact elimination."""
    # 1. Exact recovery of synthetic physical KL(w) = C + b*sqrt(MSE) + a*MSE on 4-anchor expert & 3-anchor core grids
    for c_true, b_true, a_true in (
        (0.050, 0.025, 0.120),
        (0.000, 0.000, 0.080),
        (0.015, 0.040, 0.000),
        (0.080, 0.005, 0.020),
    ):
        for anchors in (DEFAULT_EXPERT_WIDTHS, DEFAULT_CORE_WIDTHS):
            meas = {w: c_true + b_true * math.sqrt(WIDTH_MSE[w]) + a_true * WIDTH_MSE[w] for w in anchors}
            c_h, b_h, a_h = fit_damage_scale_params(meas)
            assert c_h == pytest.approx(c_true, abs=1e-9)
            assert b_h == pytest.approx(b_true, abs=1e-9)
            assert a_h == pytest.approx(a_true, abs=1e-9)
            sub = build_damage_scale_curve(meas, subtract_chaos_floor=True)
            raw = build_damage_scale_curve(meas, subtract_chaos_floor=False)
            for w in WIDTH_ORDER:
                exp_sub = b_true * math.sqrt(WIDTH_MSE[w]) + a_true * WIDTH_MSE[w]
                assert sub[w] == pytest.approx(exp_sub, abs=1e-8)
                assert raw[w] == pytest.approx(c_true + exp_sub, abs=1e-8)

    # 2. Scale invariance across 14 orders of magnitude (1e-8 to 1e+4)
    for scale in (1e-8, 1e-4, 1.0, 1e4):
        meas = {w: scale * (0.1 + 0.3 * math.sqrt(WIDTH_MSE[w]) + 1.2 * WIDTH_MSE[w]) for w in DEFAULT_EXPERT_WIDTHS}
        c_h, b_h, a_h = fit_damage_scale_params(meas)
        assert c_h == pytest.approx(0.1 * scale, rel=1e-6)
        assert b_h == pytest.approx(0.3 * scale, rel=1e-6)
        assert a_h == pytest.approx(1.2 * scale, rel=1e-6)

    # 3. 1-anchor proportional & 2-anchor affine (positive slope, super-proportional, and inverted)
    c1 = build_damage_scale_curve({"fq3": 0.01837767})
    assert c1["fq1"] / c1["fq3"] == pytest.approx(WIDTH_MSE["fq1"] / WIDTH_MSE["fq3"], rel=1e-5)

    c2_pos = build_damage_scale_curve({"fq4": 0.08450784, "fq6": 0.08029689})
    assert c2_pos["fq4"] == pytest.approx(WIDTH_MSE["fq4"], rel=1e-4)
    assert c2_pos["fq6"] == pytest.approx(WIDTH_MSE["fq6"], rel=1e-4)

    # Super-proportional 2-anchor pair (c_raw < 0) clamps C=0 cleanly with positive slope
    c_sp, b_sp, a_sp = fit_damage_scale_params({"fq3": 0.030, "fq6": 0.0002})
    assert c_sp == 0.0 and b_sp == 0.0 and a_sp > 0.0

    # High-chaos >95% floor curve (used to trigger 95% cap kink in piecewise estimator) stays C^infty smooth
    high_chaos = {
        "fq1": 0.0950, "fq1p25": 0.0905, "fq1p5": 0.0878,
        "fq2": 0.0848, "fq3": 0.0819, "fq4": 0.0808,
    }
    c_hc = build_damage_scale_curve(high_chaos)
    d34_hc = c_hc["fq3"] - c_hc["fq4"]
    d46_hc = c_hc["fq4"] - c_hc["fq6"]
    assert d34_hc > 0.0 and d46_hc > 0.0 and d46_hc < d34_hc
    # Old 95%-cap left ~0.0040 fake residual at fq4; W-NNLS yields true ~0.0008 marginal damage
    assert c_hc["fq4"] < 0.0020

    # Chaos-dominated flat/inverted expert (fq1 < fq4) and 2-anchor core (fq4 <= fq6):
    # W-NNLS returns zero slope (never flat-clamps C=0!), and apply_damage_scale_to_curves retains base Fisher!
    flat_inv_expert = {"fq1": 0.0730, "fq1p25": 0.1014, "fq1p5": 0.0826, "fq2": 0.0848, "fq3": 0.0836, "fq4": 0.0783}
    c_fi, b_fi, a_fi = fit_damage_scale_params(flat_inv_expert)
    assert c_fi > 0.07 and b_fi == 0.0 and a_fi == 0.0
    assert all(v == 0.0 for v in build_damage_scale_curve(flat_inv_expert).values())

    ds_chaos = {
        "format": DAMAGE_SCALE_FORMAT,
        "units": {
            "L1.experts.down": flat_inv_expert,
            "L1.experts.gate_up": {"fq0p75": 0.12, "fq1p5": 0.095, "fq3": 0.083, "fq6": 0.080},
            "L1.attn.wq": {"fq4": 0.040, "fq6": 0.045},
            "L1.attn.wo": {"fq4": 0.040, "fq6": 0.045},
        },
        "core_groups": {
            "L1.role.attn": {
                "layer": 1,
                "role": "attn",
                "members": ["L1.attn.wq", "L1.attn.wo"],
                "member_numels": {"L1.attn.wq": 100, "L1.attn.wo": 100},
                "kl": {"fq4": 0.0815, "fq6": 0.0900},
            }
        },
    }
    fisher_base = {
        "L1.experts.down": {w: 0.002 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in WIDTH_ORDER},
        "L1.experts.gate_up": {w: 0.002 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in WIDTH_ORDER},
        "L1.attn.wq": {w: 0.0005 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in WIDTH_ORDER},
        "L1.attn.wo": {w: 0.0003 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in WIDTH_ORDER},
    }
    diags_chaos: list[dict] = []
    warns_chaos: list[str] = []
    merged = apply_damage_scale_to_curves(
        fisher_base, ds_chaos, diagnostics_out=diags_chaos, warnings_out=warns_chaos,
    )
    # L1.experts.down falls back via coarse-family neighbor L1.experts.gate_up DS/Fisher ratio;
    # L1.role.attn has no valid core neighbor so it retains unscaled Fisher (ratio=1.0).
    gu_ratio = merged["L1.experts.gate_up"]["fq3"] / fisher_base["L1.experts.gate_up"]["fq3"]
    assert merged["L1.experts.down"]["fq3"] == pytest.approx(fisher_base["L1.experts.down"]["fq3"] * gu_ratio, rel=1e-6)
    assert merged["L1.attn.wq"]["fq3"] == pytest.approx(fisher_base["L1.attn.wq"]["fq3"], abs=1e-9)
    assert merged["L1.attn.wo"]["fq3"] == pytest.approx(fisher_base["L1.attn.wo"]["fq3"], abs=1e-9)
    assert merged["L1.experts.gate_up"]["fq1p5"] > 0.01
    assert {d["task_id"]: d["fallback_mode"] for d in diags_chaos} == {
        "L1.experts.down": "neighbor_ratio_family",
        "L1.role.attn": "unscaled_fisher",
    }
    assert len(warns_chaos) == 2

    # Direct NNLS helper handles all-zero input cleanly
    z = _solve_small_nnls(np.zeros((4, 3), dtype=np.float64), np.zeros(4, dtype=np.float64))
    assert np.all(z == 0.0)


def test_apply_damage_scale_splits_core_groups_by_fisher_ratios() -> None:
    ds_doc = {
        "format": DAMAGE_SCALE_FORMAT,
        "units": {
            "L0.experts.gate_up": {"fq1p25": 0.0080, "fq2": 0.0030, "fq3": 0.0016},
            "L0.experts.down": {"fq1p25": 0.0032, "fq2": 0.0022, "fq3": 0.0016},
            "L0.attn.wq": {"fq3": 0.0005, "fq4": 0.00012, "fq6": 0.00001},
            "L0.attn.wo": {"fq3": 0.0005, "fq4": 0.00012, "fq6": 0.00001},
            "head": {"fq3": 0.0110, "fq4": 0.00285, "fq6": 0.00019},
        },
        "core_groups": {
            "L0.role.attn": {
                "layer": 0,
                "role": "attn",
                "members": ["L0.attn.wq", "L0.attn.wo"],
                "member_numels": {"L0.attn.wq": 100, "L0.attn.wo": 100},
                "kl": {"fq3": 0.0010, "fq4": 0.00024, "fq6": 0.00002},
            }
        },
    }
    fisher_base = {
        "L0.experts.gate_up": {"fq3": 0.0001},
        "L0.experts.down": {"fq3": 0.0001},
        "L0.attn.wq": {"fq3": 0.0008},
        "L0.attn.wo": {"fq3": 0.0002},
        "L0.unmeasured": {"fq3": 0.0004, "fq4": 0.0001},
        "head": {"fq4": 0.0028, "fq6": 0.00019},
    }
    out = apply_damage_scale_to_curves(fisher_base, ds_doc, ref_width="fq3")
    # Core group split strictly follows 80% / 20% Phase 1 Fisher ratio instead of 50/50 numel!
    assert out["L0.attn.wq"]["fq3"] / out["L0.attn.wo"]["fq3"] == pytest.approx(4.0, rel=1e-4)
    assert out["L0.attn.wq"]["fq4"] / out["L0.attn.wo"]["fq4"] == pytest.approx(4.0, rel=1e-4)
    # Unmeasured units fall back untouched
    assert out["L0.unmeasured"] == fisher_base["L0.unmeasured"]
    # Separate gate_up vs down curves preserved
    assert out["L0.experts.gate_up"]["fq1p25"] > 2.5 * out["L0.experts.down"]["fq1p25"]
    # Head stays restricted to HEAD_ALLOWED_20
    assert set(out["head"].keys()) == {"fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8"}


def test_sigma_precedence_damage_scale_skips_inline_shadow(tmp_path: Path) -> None:
    ds_doc = {
        "format": DAMAGE_SCALE_FORMAT,
        "units": {"L0.experts.gate_up": {"fq2": 0.004, "fq3": 0.001}},
        "sigma_by_layer": {"0": 0.011, "1": 0.022},
        "sigma_by_bpw": {
            "2.5": {"0": 0.015, "1": 0.030},
            "2.8": {"0": 0.012, "1": 0.024},
            "3.5": {"0": 0.007, "1": 0.014},
        },
    }
    assert resolve_damage_scale_sigma(ds_doc, target_bpw=2.8) == ({0: 0.012, 1: 0.024}, 2.8)
    # Multi-bpw grid MUST fail closed when omitted or unmatched!
    with pytest.raises(DamageScaleError, match="multiple sigma_by_bpw"):
        resolve_damage_scale_sigma(ds_doc, target_bpw=None)
    with pytest.raises(DamageScaleError, match="not found in damage_scale"):
        resolve_damage_scale_sigma(ds_doc, target_bpw=3.4)

    # Single-bpw grid auto-selects when target_bpw is omitted
    ds_single = {
        "format": DAMAGE_SCALE_FORMAT,
        "units": {"L0.experts.gate_up": {"fq2": 0.004, "fq3": 0.001}},
        "sigma_by_bpw": {"2.8": {"0": 0.012, "1": 0.024}},
    }
    assert resolve_damage_scale_sigma(ds_single, target_bpw=None) == ({0: 0.012, 1: 0.024}, 2.8)
    cfg_auto, _ = build_stein_router_config(
        router_jacobian_mode="stein_rademacher",
        damage_scale_doc=ds_single,
        damage_scale_path="ds_single.json",
        router_target_bpw=None,
    )
    assert cfg_auto.sigma_source == "damage_scale"
    assert cfg_auto.target_bpw == 2.8
    assert cfg_auto.metadata()["router_sigma_target_bpw"] == 2.8

    # r=0 with multi-bpw damage_scale requires NO --router-target-bpw and records NO target binding!
    cfg_off, diag_off = build_stein_router_config(
        router_jacobian_mode="off",
        damage_scale_doc=ds_doc,
        damage_scale_path="ds.json",
        router_target_bpw=None,
    )
    assert not cfg_off.enabled and diag_off is None and cfg_off.metadata() is None

    cfg_ds, _ = build_stein_router_config(
        router_jacobian_mode="stein_rademacher",
        damage_scale_doc=ds_doc,
        damage_scale_path="ds.json",
        router_target_bpw=2.8,
        router_boundary_in=3,
        router_boundary_out=3,
        router_boundary_norm="auto",
    )
    assert cfg_ds.sigma_source == "damage_scale"
    assert not cfg_ds.needs_inline_calibration
    assert cfg_ds.sigma_by_layer == {0: 0.012, 1: 0.024}
    assert cfg_ds.boundary_in == 3 and cfg_ds.boundary_out == 3 and cfg_ds.boundary_norm == "auto"
    assert cfg_ds.metadata()["router_sigma_target_bpw"] == 2.8
    # Metadata must store basename only (never leak local absolute directory paths)
    assert cfg_ds.metadata()["sigma_json"] == "ds.json"

    cfg_ds_path, _ = build_stein_router_config(
        router_jacobian_mode="stein_rademacher",
        damage_scale_doc=ds_doc,
        damage_scale_path=tmp_path / "subdir" / "damage_scale.json",
        router_target_bpw=2.8,
    )
    assert cfg_ds_path.metadata()["sigma_json"] == "damage_scale.json"

    # Explicit --router-sigma-json overrides damage_scale and also stores basename only
    sig_p = tmp_path / "override_sigma.json"
    sig_p.write_text(json.dumps({"sigma_by_layer": {"0": 0.099}}), encoding="utf-8")
    cfg_ov, _ = build_stein_router_config(
        router_jacobian_mode="stein_rademacher",
        router_sigma_json=sig_p,
        damage_scale_doc=ds_doc,
        router_target_bpw=2.8,
    )
    assert cfg_ov.sigma_source == "json"
    assert cfg_ov.sigma_by_layer == {0: 0.099}
    assert cfg_ov.metadata()["sigma_json"] == "override_sigma.json"


def test_automap_router_sigma_bpw_drift_warning_and_r0_silence(tmp_path: Path) -> None:
    """Warning fires iff r=1 and abs(target_bpw - router_sigma_target_bpw) >= 0.75; silent when <0.75 or r=0."""
    mdir = _write_synthetic_moe_headers(tmp_path / "moe_warn", n_layers=4, n_exp=8)
    from fitq.budget.inspect_model import inspect_model

    info = inspect_model(mdir, fmt="2.0")
    units_tbl = {u.uid: {w: 0.001 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in WIDTH_ORDER} for u in info["units"]}
    units_tbl["head"] = {w: 0.0002 * (WIDTH_MSE[w] / WIDTH_MSE["fq6"]) for w in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8")}

    # Case 1: r=0 with damage_scale -> zero router_sigma_target_bpw, zero warning even at huge bpw shifts
    sens_r0 = tmp_path / "sens_r0" / "sensitivity.json"
    sens_r0.parent.mkdir(parents=True, exist_ok=True)
    sens_r0.write_text(json.dumps({
        "format": "fitq-sensitivity/2", "schema": "fitq-sensitivity/2", "fitq_format": "2.0",
        "method": FISHER_METHOD, "units": units_tbl,
        "damage_scale": {"format": DAMAGE_SCALE_FORMAT, "units": {"head": {"fq4": 0.003, "fq6": 0.0002}}},
    }), encoding="utf-8")
    res_r0 = automap.generate(mdir, bpw=4.5, alloc="sensitivity", sensitivity_dir=sens_r0.parent)
    assert not any("router sigma_l" in w for w in res_r0["summary"]["warnings"])

    # Case 2: r=1 calibrated at 2.80 bpw
    sens_r1 = tmp_path / "sens_r1" / "sensitivity.json"
    sens_r1.parent.mkdir(parents=True, exist_ok=True)
    sens_r1.write_text(json.dumps({
        "format": "fitq-sensitivity/2", "schema": "fitq-sensitivity/2", "fitq_format": "2.0",
        "method": FISHER_METHOD, "units": units_tbl,
        "router_jacobian": {"mode": "stein_rademacher", "target_bpw": 2.8, "router_sigma_target_bpw": 2.8},
        "router_sigma_target_bpw": 2.8,
    }), encoding="utf-8")

    # Drift = 0.50 < 0.75 -> silent
    res_near = automap.generate(mdir, bpw=3.3, alloc="sensitivity", sensitivity_dir=sens_r1.parent)
    assert not any("router sigma_l" in w for w in res_near["summary"]["warnings"])

    # Drift = 0.75 >= 0.75 -> warning fires!
    res_far = automap.generate(mdir, bpw=3.55, alloc="sensitivity", sensitivity_dir=sens_r1.parent)
    assert any("router sigma_l" in w and "2.80 bpw" in w and "3.55 bpw" in w for w in res_far["summary"]["warnings"])


def test_fisher_shard_merge_with_damage_scale_and_default_invariance(tmp_path: Path) -> None:
    units_meta = [
        AllocUnit("L0.experts.gate_up", 0, "experts", ("L0.ex.gu",), 1024, 16, 1.0, is_expert=True, expert_kind="gate_up"),
        AllocUnit("L0.experts.down", 0, "experts", ("L0.ex.dn",), 1024, 16, 1.0, is_expert=True, expert_kind="down"),
    ]
    a_u = {
        "fq3_eq": {
            "L0.experts.gate_up": np.array([[0.1, 0.2, 0.15, 0.25], [0.2, 0.1, 0.2, 0.3]], dtype=np.float64),
            "L0.experts.down": np.array([[0.05, 0.08, 0.06, 0.09], [0.07, 0.06, 0.08, 0.05]], dtype=np.float64),
        }
    }
    toks = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    doms = ["code", "code", "chat", "chat"]

    # Default (no damage_scale): must NOT inject damage_scale or fisher_units keys
    doc_default = _finalize_fisher_document(
        model_path="m", units_meta=units_meta, head_unit=None, specs=["fq3_eq"], ref_spec="fq3_eq",
        domains=["chat", "code"], row_domains=doms, row_scored_tokens=toks,
        a_unit_by_spec=a_u, a_head_by_spec=None, route_counts=None, routed_energy=None,
        exp_fisher_dom=None, exp_hits_dom=None, n_layers=1, n_experts=0, n_probes=2, seq_len=128, seed=0,
        within_layer_mode="direct_fisher", expert_accum_mode="incoherent", eb_k0=64.0, kl_mask_summary=None,
    )
    assert "damage_scale" not in doc_default
    assert "fisher_units" not in doc_default

    ds_doc = compact_damage_scale_payload({
        "format": DAMAGE_SCALE_FORMAT,
        "units": {
            "L0.experts.gate_up": {"fq1p25": 0.0080, "fq2": 0.0030, "fq3": 0.0016},
            "L0.experts.down": {"fq1p25": 0.0032, "fq2": 0.0022, "fq3": 0.0016},
        },
        "sigma_by_layer": {"0": 0.02},
    })
    doc_single = _finalize_fisher_document(
        model_path="m", units_meta=units_meta, head_unit=None, specs=["fq3_eq"], ref_spec="fq3_eq",
        domains=["chat", "code"], row_domains=doms, row_scored_tokens=toks,
        a_unit_by_spec=a_u, a_head_by_spec=None, route_counts=None, routed_energy=None,
        exp_fisher_dom=None, exp_hits_dom=None, n_layers=1, n_experts=0, n_probes=2, seq_len=128, seed=0,
        within_layer_mode="direct_fisher", expert_accum_mode="incoherent", eb_k0=64.0, kl_mask_summary=None,
        damage_scale=ds_doc,
    )
    assert doc_single["damage_scale"]["format"] == DAMAGE_SCALE_FORMAT
    assert "fisher_units" in doc_single
    assert doc_single["units"]["L0.experts.gate_up"]["fq1p25"] != doc_default["units"]["L0.experts.gate_up"]["fq1p25"]

    # Multi-shard merge matches single-shard exact units & rejects mismatched damage_scale
    def _mk_shard(sh_i: int, r_idx: list[int], ds_payload: dict) -> Path:
        sd = tmp_path / f"sh_{sh_i}"
        sd.mkdir(parents=True, exist_ok=True)
        sp = sd / f"shard_{sh_i}_of_2.json"
        sp.write_text(json.dumps({
            "format": FISHER_SHARD_SCHEMA, "schema": FISHER_SHARD_SCHEMA, "fitq_format": "2.0",
            "method": FISHER_METHOD, "model": "m", "shard": sh_i, "num_shards": 2,
            "model_sha256": "abc", "text_sha256": "def", "batch_sizes": {"s": 1},
            "rows": len(r_idx), "seq_len": 128, "probes": 2, "seed": 0,
            "ref_spec": "fq3_eq", "specs": ["fq3_eq"], "within_layer_mode": "direct_fisher",
            "expert_accum_mode": "incoherent", "eb_k0": 64.0, "n_layers": 1, "n_experts": 0,
            "domains": ["chat", "code"], "domain_weighting": "session",
            "row_domains": [doms[i] for i in r_idx],
            "row_session_ids": [f"row_{i}" for i in r_idx],
            "row_global_ids": r_idx,
            "row_scored_tokens": [100] * len(r_idx),
            "kl_mask": None,
            "unit_uids": [u.uid for u in units_meta], "has_head": False,
            "a_unit_by_spec": {
                "fq3_eq": {uid: a_u["fq3_eq"][uid][:, r_idx].tolist() for uid in ("L0.experts.gate_up", "L0.experts.down")}
            },
            "a_head_by_spec": None, "route_counts": None, "routed_energy": None,
            "exp_fisher_dom": None, "exp_hits_dom": None,
            "damage_scale": ds_payload,
        }), encoding="utf-8")
        return sp

    s0 = _mk_shard(0, [0, 1], ds_doc)
    s1 = _mk_shard(1, [2, 3], ds_doc)
    merged = merge_fisher_shards([s0, s1], tmp_path / "merged_ok")["document"]
    assert merged["units"] == doc_single["units"]
    assert merged["damage_scale"] == doc_single["damage_scale"]

    ds_bad = dict(ds_doc, units={"L0.experts.gate_up": {"fq3": 0.99}, "L0.experts.down": {"fq3": 0.99}})
    s1_bad = _mk_shard(1, [2, 3], ds_bad)
    with pytest.raises(FisherSensitivityError, match="mismatch on 'damage_scale'"):
        merge_fisher_shards([s0, s1_bad], tmp_path / "merged_bad")


def _write_synthetic_moe_headers(model_dir: Path, n_layers: int = 4, n_exp: int = 8) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    D, V, I_e = 256, 2048, 128
    cfg = {
        "architectures": ["MixtralForCausalLM"], "model_type": "mixtral",
        "num_hidden_layers": n_layers, "hidden_size": D, "intermediate_size": I_e,
        "num_local_experts": n_exp, "num_experts_per_tok": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": V,
    }
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "block_sparse_moe.gate.weight"] = ([n_exp, D], "BF16")
        for e in range(n_exp):
            ep = f"{p}block_sparse_moe.experts.{e}."
            tensors[ep + "w1.weight"] = ([I_e, D], "BF16")
            tensors[ep + "w3.weight"] = ([I_e, D], "BF16")
            tensors[ep + "w2.weight"] = ([D, I_e], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    (model_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    return model_dir


def test_automap_damage_scale_lifts_early_layer_preserves_head_and_expert_ratios(tmp_path: Path) -> None:
    """Data-driven damage_scale lifts starved early layer out of low-bit trough while keeping head=fq6 and expert ratios."""
    mdir = _write_synthetic_moe_headers(tmp_path / "moe_model", n_layers=4, n_exp=8)
    from fitq.budget.inspect_model import inspect_model

    info = inspect_model(mdir, fmt="2.0")
    units = info["units"]
    # Construct a Fisher sensitivity.json where L0 is severely underpriced (like early MoE layers before damage-scale)
    f_units: dict[str, dict[str, float]] = {}
    ds_units: dict[str, dict[str, float]] = {}
    ef_gu: dict[str, list[float]] = {}
    ef_dn: dict[str, list[float]] = {}
    rc_all: dict[str, list[int]] = {}
    for l in range(4):
        # Strong within-layer expert spread: experts 0,1 hot, experts 6,7 cold
        ef_gu[str(l)] = [8.0, 6.0, 3.0, 2.0, 1.0, 0.8, 0.3, 0.2]
        ef_dn[str(l)] = [8.0, 6.0, 3.0, 2.0, 1.0, 0.8, 0.3, 0.2]
        rc_all[str(l)] = [80, 60, 30, 20, 10, 8, 3, 2]
    for u in units:
        if u.is_expert:
            # Fisher underprices L0 by 10x relative to L3
            scale_f = 0.0001 if u.layer == 0 else (0.0005 if u.layer < 3 else 0.0012)
            f_units[u.uid] = {w: scale_f * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in WIDTH_ORDER}
            # True empirical forward KL: L0 has strong sub-2b cliff AND L3 stays strong too
            if u.layer == 0:
                ds_units[u.uid] = {"fq1p25": 0.0110, "fq1p5": 0.0068, "fq1p75": 0.0052, "fq2": 0.0038, "fq3": 0.0018}
            elif u.layer == 3:
                ds_units[u.uid] = {"fq1p25": 0.0140, "fq1p5": 0.0085, "fq1p75": 0.0062, "fq2": 0.0040, "fq3": 0.0011}
            else:
                ds_units[u.uid] = {"fq1p25": 0.0090, "fq1p5": 0.0055, "fq1p75": 0.0042, "fq2": 0.0028, "fq3": 0.0010}
        else:
            f_units[u.uid] = {w: 0.0002 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in WIDTH_ORDER}
            ds_units[u.uid] = {"fq3": 0.0004, "fq4": 0.0001, "fq6": 0.000007}
    # Scale synthetic head KL to reflect real-model head-to-expert parameter ratio (in real MoE models
    # lm_head is ~0.5% of total params, whereas in this tiny 4-layer fixture lm_head equals one expert unit).
    f_units["head"] = {w: 0.0040 * (WIDTH_MSE[w] / WIDTH_MSE["fq6"]) for w in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8")}
    ds_units["head"] = {"fq3": 0.240, "fq4": 0.060, "fq6": 0.0040}

    sens_p = tmp_path / "sens" / "sensitivity.json"
    sens_p.parent.mkdir(parents=True, exist_ok=True)
    sens_p.write_text(json.dumps({
        "format": "fitq-sensitivity/2", "schema": "fitq-sensitivity/2", "fitq_format": "2.0",
        "method": FISHER_METHOD, "within_layer_mode": "direct_fisher",
        "units": f_units, "route_counts": {"all": rc_all},
        "expert_fisher": {"mode": "incoherent", "eb_k0": 64.0, "gate_up": ef_gu, "down": ef_dn},
    }), encoding="utf-8")
    ds_p = tmp_path / "damage_scale.json"
    ds_p.write_text(json.dumps({
        "format": DAMAGE_SCALE_FORMAT, "schema": DAMAGE_SCALE_FORMAT, "units": ds_units,
    }), encoding="utf-8")

    # Baseline (no damage_scale): default untouched
    res_base = automap.generate(mdir, bpw=2.8, alloc="sensitivity", sensitivity_dir=sens_p.parent)
    # With explicit --damage-scale
    res_ds = automap.generate(mdir, bpw=2.8, alloc="sensitivity", sensitivity_dir=sens_p.parent, damage_scale=ds_p)

    # Check mean L0 expert bits strictly increased under damage_scale!
    from fitq.budget.rules import WIDTH_BITS

    def _layer_mean_bpw(wm_groups: dict[str, str], layer: int) -> float:
        vals = [WIDTH_BITS[w] for k, w in wm_groups.items() if f"layers.{layer}." in k and ".experts." in k]
        return sum(vals) / float(len(vals))

    l0_base = _layer_mean_bpw(res_base["width_map"]["groups"], 0)
    l0_ds = _layer_mean_bpw(res_ds["width_map"]["groups"], 0)
    l3_ds = _layer_mean_bpw(res_ds["width_map"]["groups"], 3)
    assert l0_ds > l0_base + 0.3, f"expected damage_scale to lift L0: base={l0_base:.3f} ds={l0_ds:.3f}"
    # L3 stays healthy (doesn't crash) and head stays >= fq6!
    assert l3_ds >= 2.2
    assert res_ds["summary"]["head_width"] in ("fq6", "plain8")
    # Per-expert within-layer Fisher ratios preserved: hot expert 0 >= cold expert 7
    g_ds = res_ds["width_map"]["groups"]
    hot_w = [WIDTH_BITS[w] for k, w in g_ds.items() if "layers.0." in k and ".experts.0." in k]
    cold_w = [WIDTH_BITS[w] for k, w in g_ds.items() if "layers.0." in k and ".experts.7." in k]
    assert hot_w and cold_w and min(hot_w) >= max(cold_w)


def test_end_to_end_run_damage_scale_and_fisher_hout_cpu(tmp_path: Path) -> None:
    """End-to-end CPU Pass 0.5 -> Phase 1 (r=0 and r=1 with 3x3_norm + emit_hout) -> automap on tiny fused MoE."""
    from fitq import cli as fitq_cli
    from fitq.budget.damage_scale import run_damage_scale
    from fitq.budget.fisher_hout import merge_fisher_hout_shards
    from fitq.budget.fisher_sens import run_fisher_sensitivity
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    # CLI --help dispatch works cleanly
    assert fitq_cli.main(["damage-scale", "--help"]) == 0

    mdir = _make_tiny_qwen35_moe_dir(tmp_path / "tiny_qwen35_moe")
    cdir = _make_calib_dir(tmp_path / "calib", n_rows=4, seq_len=16, vocab=128)

    out_json = tmp_path / "damage_scale.json"
    res = run_damage_scale(
        mdir, cdir, out_json,
        device="cpu", max_rows=4, max_tokens=16, fwd_bs=2,
        widths_expert="fq1p25,fq2,fq3", widths_core="fq3,fq4,fq6",
        core_granularity="layer_role",
        target_bpw=2.8, sigma_bpw_grid=[2.8, 3.5], sigma_calib_rows=2,
        arm_batch=2,
    )
    doc = res["document"]
    validate_damage_scale_doc(doc)
    assert out_json.is_file()
    assert doc["format"] == DAMAGE_SCALE_FORMAT
    assert "head" in doc["units"] and set(doc["units"]["head"].keys()) == {"fq3", "fq4", "fq6"}
    assert any(u.endswith(".experts.gate_up") for u in doc["units"])
    assert any(u.endswith(".experts.down") for u in doc["units"])
    assert "sigma_by_layer" in doc and "0" in doc["sigma_by_layer"] and "1" in doc["sigma_by_layer"]
    assert "2.8" in doc["sigma_by_bpw"] and "3.5" in doc["sigma_by_bpw"]
    assert all(math.isfinite(v) and v > 0.0 for v in doc["sigma_by_layer"].values())
    assert doc["sigma_meta"]["sigma_method"] == "allocated_rotated_standin"
    ex_w_28 = doc["sigma_meta"]["alloc_expert_widths_by_bpw"]["2.8"]
    assert "0" in ex_w_28 and "gate_up" in ex_w_28["0"] and "down" in ex_w_28["0"]
    # Higher bpw allocation (3.5 bpw) strictly reduces or matches downstream L1 operating sigma_l vs 2.8 bpw
    assert doc["sigma_by_bpw"]["3.5"]["1"] < doc["sigma_by_bpw"]["2.8"]["1"] + 1e-4

    # Direct unit test: splitting L0 gate_up vs down widths under real rotated stand-ins changes downstream L1 sigma_l
    # (proving separate gate_up and down stand-in perturbations, NOT a scalar Gaussian average!)
    from fitq.budget.damage_scale import _run_allocated_sigma_pass
    from fitq.budget.inspect_model import inspect_model
    from fitq.convert.families import load_arch
    from fitq.convert.runner import LayerPrefetcher, arch_schedule_info

    info_m = inspect_model(mdir, fmt="2.0")
    ids_t = torch.load(cdir / "tokens.pt", map_location="cpu", weights_only=True)[:2]
    vm_t = torch.ones_like(ids_t, dtype=torch.bool)
    ds_split = json.loads(json.dumps(doc))
    # Force L0 gate_up very expensive and L0 down cheap so automap splits gate_up > down!
    ds_split["units"]["L0.experts.gate_up"] = {"fq1p25": 0.80, "fq2": 0.25, "fq3": 0.06}
    ds_split["units"]["L0.experts.down"] = {"fq1p25": 0.002, "fq2": 0.0008, "fq3": 0.0002}
    arch_t = load_arch(str(mdir), "cpu", torch.float32)
    arch_t.configure_sequence_length(int(ids_t.shape[1]))
    pf_t = LayerPrefetcher(arch_t, dev=torch.device("cpu"), raw_cache_cap_bytes=0)
    try:
        sch = arch_schedule_info(arch_t, n_layers=int(info_m["n_layers"]))
        sig_a, meta_a = _run_allocated_sigma_pass(
            model_path=mdir, arch=arch_t, prefetcher=pf_t, sched=sch.sched, is_looped=sch.is_looped,
            info=info_m, units_meta=list(info_m["units"]), ds_doc=ds_split, bpw_grid=[2.5, 4.0],
            cal_ids=ids_t, cal_vm=vm_t, cal_lens=[16, 16], fwd_bs=2, dev=torch.device("cpu"),
            dtype=torch.float32, seed=0, model_settings=None, single_node=False,
        )
        # Re-running with the same seed is deterministic (proving clean weights were restored in try/finally)
        sig_b, _ = _run_allocated_sigma_pass(
            model_path=mdir, arch=arch_t, prefetcher=pf_t, sched=sch.sched, is_looped=sch.is_looped,
            info=info_m, units_meta=list(info_m["units"]), ds_doc=ds_split, bpw_grid=[2.5, 4.0],
            cal_ids=ids_t, cal_vm=vm_t, cal_lens=[16, 16], fwd_bs=2, dev=torch.device("cpu"),
            dtype=torch.float32, seed=0, model_settings=None, single_node=False,
        )
    finally:
        pf_t.close()
        if hasattr(arch_t, "close"):
            arch_t.close()
    assert meta_a["sigma_method"] == "allocated_rotated_standin"
    assert meta_a["alloc_expert_widths_by_bpw"]["2.5"]["0"]["gate_up"] != meta_a["alloc_expert_widths_by_bpw"]["2.5"]["0"]["down"]
    assert sig_a == sig_b
    assert sig_a["4"]["1"] < sig_a["2.5"]["1"]

    # Phase 1 with r=0 + --damage-scale + --emit-hout: NO target_bpw binding anywhere!
    sens_r0 = tmp_path / "sens_r0"
    hout_r0 = tmp_path / "hout_r0"
    run_fisher_sensitivity(
        mdir, cdir, sens_r0, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=0,
        router_jacobian_mode="off", damage_scale=out_json, emit_hout=hout_r0,
    )
    s0 = json.loads((sens_r0 / "sensitivity.json").read_text(encoding="utf-8"))
    h0 = json.loads((hout_r0 / "manifest.json").read_text(encoding="utf-8"))
    assert "damage_scale" in s0 and "fisher_units" in s0
    assert "router_sigma_target_bpw" not in s0
    assert "router_jacobian_mode" not in h0 and "router_sigma_target_bpw" not in h0

    # Phase 1 with r=1 + 3x3_norm + --damage-scale + --router-target-bpw 2.8 + --emit-hout:
    # loads sigma_l directly from damage_scale.json and records 2.8 in BOTH sensitivity.json & hout/manifest.json!
    sens_r1 = tmp_path / "sens_r1"
    hout_r1 = tmp_path / "hout_r1"
    run_fisher_sensitivity(
        mdir, cdir, sens_r1, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=0,
        router_jacobian_mode="stein_rademacher",
        router_boundary_in=3, router_boundary_out=3, router_boundary_norm="auto",
        router_target_bpw=2.8, damage_scale=out_json, emit_hout=hout_r1,
    )
    s1 = json.loads((sens_r1 / "sensitivity.json").read_text(encoding="utf-8"))
    h1 = json.loads((hout_r1 / "manifest.json").read_text(encoding="utf-8"))
    assert s1["router_jacobian"]["sigma_source"] == "damage_scale"
    assert s1["router_jacobian"]["boundary_in"] == 3 and s1["router_jacobian"]["boundary_out"] == 3
    assert s1["router_jacobian"]["boundary_norm"] == "auto"
    assert s1["router_sigma_target_bpw"] == 2.8
    assert h1["router_jacobian_mode"] == "stein_rademacher"
    assert h1["router_sigma_target_bpw"] == 2.8
    assert h1["signature"]["router_sigma_target_bpw"] == 2.8

    # Sharded hout merge propagates router_sigma_target_bpw and rejects mismatched calibration bitrates
    sh0_s, sh0_h = tmp_path / "sh0_s", tmp_path / "sh0_h"
    sh1_s, sh1_h = tmp_path / "sh1_s", tmp_path / "sh1_h"
    sh1_bad_s, sh1_bad_h = tmp_path / "sh1_bad_s", tmp_path / "sh1_bad_h"
    run_fisher_sensitivity(
        mdir, cdir, sh0_s, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=0,
        shard="0/2",
        router_jacobian_mode="stein_rademacher", router_target_bpw=2.8, damage_scale=out_json, emit_hout=sh0_h,
    )
    run_fisher_sensitivity(
        mdir, cdir, sh1_s, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=0,
        shard="1/2",
        router_jacobian_mode="stein_rademacher", router_target_bpw=2.8, damage_scale=out_json, emit_hout=sh1_h,
    )
    run_fisher_sensitivity(
        mdir, cdir, sh1_bad_s, device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=0,
        shard="1/2",
        router_jacobian_mode="stein_rademacher", router_target_bpw=3.5, damage_scale=out_json, emit_hout=sh1_bad_h,
    )
    merged_h = tmp_path / "hout_merged_ok"
    merge_fisher_hout_shards([sh0_h, sh1_h], merged_h)
    mh = json.loads((merged_h / "manifest.json").read_text(encoding="utf-8"))
    assert mh["router_jacobian_mode"] == "stein_rademacher"
    assert mh["router_sigma_target_bpw"] == 2.8
    with pytest.raises(FisherSensitivityError, match="mismatch on 'router_sigma_target_bpw'"):
        merge_fisher_hout_shards([sh0_h, sh1_bad_h], tmp_path / "hout_merged_bad")



def test_looped_multipass_damage_scale_bit_exact_and_single_pass_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upgrade #3: 3-pass looped architecture matches standalone full-model perturbed forward bit-exactly."""
    import torch.nn as nn
    import torch.nn.functional as F
    from fitq.budget import damage_scale as ds_mod
    from fitq.budget.damage_scale import run_damage_scale
    from fitq.budget.probe_math import PROBE_SPECS_20, _rotated_standin_2d_multi
    from fitq.budget.sens_clean import _unit_seed
    from tests.test_all_adapters_fitq2 import _make_calib_dir

    D, V, n_layers = 32, 64, 4
    # Preamble L0 (1x), Looped Core L1..L2 (3x passes), Tail L3 (1x) => 8 applications
    sched: list[tuple[int, int]] = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 0)]

    class _TinyLayer(nn.Module):
        def __init__(self, w_q: torch.Tensor, w_d: torch.Tensor) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(D, D, bias=False)
            self.self_attn.q_proj.weight = nn.Parameter(w_q.clone())
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(D, D, bias=False)
            self.mlp.down_proj.weight = nn.Parameter(w_d.clone())

        def forward(self, x: torch.Tensor, pass_i: int) -> torch.Tensor:
            xn = F.layer_norm(x, (D,))
            h = x + (0.25 + 0.12 * float(pass_i)) * torch.tanh(self.self_attn.q_proj(xn))
            hn = F.layer_norm(h, (D,))
            return h + (0.30 + 0.10 * float(pass_i)) * F.silu(self.mlp.down_proj(hn))

    gen = torch.Generator().manual_seed(1337)
    base_weights = [
        (
            torch.randn(D, D, generator=gen, dtype=torch.float32) * 0.35,
            torch.randn(D, D, generator=gen, dtype=torch.float32) * 0.35,
        )
        for _ in range(n_layers)
    ]
    embed_w = torch.randn(V, D, generator=gen, dtype=torch.float32) * 0.5
    head_w = torch.randn(V, D, generator=gen, dtype=torch.float32) * 0.5

    class _FakeLoopedArch:
        CODE_PATH = "synthetic_loop"

        def __init__(self) -> None:
            self.expert_taps_alloc = False
            self.read_pool = None

        @property
        def schedule(self) -> list[tuple[int, int]]:
            return list(sched)

        @property
        def is_looped(self) -> bool:
            return True

        @property
        def has_history(self) -> bool:
            return False

        def configure_sequence_length(self, _s: int) -> None:
            pass

        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids, embed_w)

        def layer_prefix(self, l_i: int) -> str:
            return f"model.layers.{l_i}."

        def build_layer(self, l_i: int) -> nn.Module:
            wq, wd = base_weights[l_i]
            return _TinyLayer(wq, wd)

        def run_layer(
            self, lmod: nn.Module, l_i: int, x: torch.Tensor, _ids: torch.Tensor, app: int | None = None,
        ) -> torch.Tensor:
            assert app is not None
            sch_l, pass_i = sched[app]
            assert sch_l == l_i
            return lmod(x, pass_i)

        def final(self, h: torch.Tensor) -> torch.Tensor:
            return F.layer_norm(h, (D,))

        def head_weight(self) -> torch.Tensor:
            return head_w.clone()

        def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
            return F.linear(h, W)

        def experts(self, _lmod: nn.Module) -> None:
            return None

        def moe_block(self, _lmod: nn.Module) -> None:
            return None

    units_meta: list[AllocUnit] = []
    for l_i in range(n_layers):
        units_meta.append(AllocUnit(
            f"L{l_i}.attn.q_proj", l_i, "attn", (f"model.layers.{l_i}.self_attn.q_proj.weight",),
            D * D, D * 4, 3.0 if (1 <= l_i <= 2) else 1.0,
        ))
        units_meta.append(AllocUnit(
            f"L{l_i}.mlp.down_proj", l_i, "mlp", (f"model.layers.{l_i}.mlp.down_proj.weight",),
            D * D, D * 4, 3.0 if (1 <= l_i <= 2) else 1.0,
        ))
    head_u = AllocUnit("head", -1, "lm_head", ("lm_head.weight",), V * D, V * 4, 1.0)
    fake_info = {
        "units": units_meta,
        "lm_head_unit": head_u,
        "settings": None,
        "n_layers": n_layers,
        "n_experts": 0,
        "is_moe": False,
    }

    cdir = _make_calib_dir(tmp_path / "calib_loop", n_rows=2, seq_len=8, vocab=V)
    mdir = tmp_path / "fake_loop_model"
    mdir.mkdir(parents=True, exist_ok=True)
    probe_widths = ("fq1", "fq3", "fq6")

    monkeypatch.setattr(ds_mod, "inspect_model", lambda *_a, **_kw: fake_info)
    import fitq.convert.families as fam_mod
    monkeypatch.setattr(fam_mod, "load_arch", lambda *_a, **_kw: _FakeLoopedArch())

    # 1. Single-wavefront run (arm_batch=1 for exact bit-level GEMM parity against standalone single-branch oracle)
    out_single = tmp_path / "ds_loop_single.json"
    res_single = run_damage_scale(
        mdir, cdir, out_single,
        device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
        widths_core="fq1,fq3,fq6", core_granularity="unit", seed=7, arm_batch=1,
    )
    doc_single = res_single["document"]
    assert doc_single["meta"]["wavefronts"] == 1

    # 2. Multi-wavefront run splitting right inside the looped core (L1, L2 start multiple wavefronts sharing start_app!)
    monkeypatch.setattr(ds_mod, "_choose_wavefront_capacities", lambda **_kw: (4, 4))
    out_multi = tmp_path / "ds_loop_multi.json"
    res_multi = run_damage_scale(
        mdir, cdir, out_multi,
        device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
        widths_core="fq1,fq3,fq6", core_granularity="unit", seed=7, arm_batch=1,
    )
    doc_multi = res_multi["document"]
    assert doc_multi["meta"]["wavefronts"] >= 4
    assert doc_multi["meta"]["can_checkpoint_entry"] is True
    assert doc_multi["units"] == doc_single["units"]

    # 3. Independent standalone full-model 3-pass perturbed forward oracle (and single-final-pass-only bug oracle)
    ids = torch.load(cdir / "tokens.pt", map_location="cpu", weights_only=True)
    clean_layers = [_TinyLayer(wq, wd) for wq, wd in base_weights]

    def _run_standalone(
        pert_layer: int | None = None,
        pert_attr: str | None = None,
        pert_w: torch.Tensor | None = None,
        only_final_pass: bool = False,
    ) -> torch.Tensor:
        with torch.no_grad():
            h = F.embedding(ids, embed_w)
            for l_i, pass_i in sched:
                lmod = clean_layers[l_i]
                apply_here = (pert_layer == l_i) and ((not only_final_pass) or (pass_i == 2))
                if apply_here and pert_attr is not None and pert_w is not None:
                    sub, leaf = pert_attr.split(".")
                    param = getattr(getattr(lmod, sub), leaf).weight
                    orig = param.data
                    param.data = pert_w
                    try:
                        h = lmod(h, pass_i)
                    finally:
                        param.data = orig
                else:
                    h = lmod(h, pass_i)
            fin = F.layer_norm(h, (D,))[:, :-1, :].reshape(-1, D)
            return F.linear(fin, head_w).float()

    clean_logits = _run_standalone()
    log_p = F.log_softmax(clean_logits, dim=-1)
    p_dist = log_p.exp()

    specs = [PROBE_SPECS_20[f"{w}_eq"] for w in probe_widths]
    for l_i in range(n_layers):
        for role_sfx, attr_name, w_idx in (
            ("attn.q_proj", "self_attn.q_proj", 0),
            ("mlp.down_proj", "mlp.down_proj", 1),
        ):
            uid = f"L{l_i}.{role_sfx}"
            W_orig = base_weights[l_i][w_idx]
            u_seed = _unit_seed(uid, 7)
            q_list = [
                r[0] for r in _rotated_standin_2d_multi(W_orig, specs, seed=u_seed, rot_out=True, rot_in_max=128)
            ]
            for wk, q_w in zip(probe_widths, q_list):
                ql = _run_standalone(pert_layer=l_i, pert_attr=attr_name, pert_w=q_w, only_final_pass=False)
                ref_kl = float((p_dist * (log_p - F.log_softmax(ql, dim=-1))).sum(dim=-1, dtype=torch.float64).clamp_min(0.0).mean().item())
                assert doc_single["units"][uid][wk] == pytest.approx(ref_kl, abs=5e-7), (
                    f"single-wf mismatch on {uid}@{wk}: got={doc_single['units'][uid][wk]} ref={ref_kl}"
                )
                assert doc_multi["units"][uid][wk] == pytest.approx(ref_kl, abs=5e-7), (
                    f"multi-wf mismatch on {uid}@{wk}: got={doc_multi['units'][uid][wk]} ref={ref_kl}"
                )
                # Regression guard: perturbing ONLY final pass (pass_i==2) severely underestimates looped core KL!
                if l_i in (1, 2) and wk == "fq1":
                    ql_p2 = _run_standalone(pert_layer=l_i, pert_attr=attr_name, pert_w=q_w, only_final_pass=True)
                    p2_kl = float((p_dist * (log_p - F.log_softmax(ql_p2, dim=-1))).sum(dim=-1, dtype=torch.float64).clamp_min(0.0).mean().item())
                    assert ref_kl > 2.0 * p2_kl, (
                        f"expected 3-pass KL to exceed single-final-pass KL by >2x on {uid}: 3p={ref_kl} p2={p2_kl}"
                    )


@pytest.mark.parametrize("act_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seq_sum", [True, False])
@pytest.mark.parametrize("custom_gate", [False, True])
def test_streaming_expert_spawn_bit_exact_and_mixed_dtype_parity(
    act_dtype: torch.dtype,
    seq_sum: bool,
    custom_gate: bool,
) -> None:
    """Upgrade #4: 1-pass chunked RHT expert-streaming spawn matches unchunked reference bit-exactly across dtypes."""
    import torch.nn as nn
    import torch.nn.functional as F
    from fitq.budget.probe_math import PROBE_SPECS_20
    from fitq.budget.sens_clean import _unit_seed
    from fitq.convert.hout import experts_grouped_forward

    E, D, I_e, K_top = 12, 32, 16, 3
    B, S = 2, 6
    widths = ("fq0p75", "fq1p5", "fq3", "fq6")
    pair_specs = [PROBE_SPECS_20[f"{w}_eq"] for w in widths]

    gen = torch.Generator().manual_seed(2027)
    gu_w = (torch.randn(E, 2 * I_e, D, generator=gen, dtype=torch.float32) * 0.25).to(act_dtype)
    dn_w = (torch.randn(E, D, I_e, generator=gen, dtype=torch.float32) * 0.25).to(act_dtype)
    h_clean = (torch.randn(B, S, D, generator=gen, dtype=torch.float32) * 0.5).to(act_dtype)
    cal_ids = torch.arange(B * S, dtype=torch.int64).view(B, S)

    # Deterministic routing with expert 5 receiving 0 tokens to exercise empty-expert chunks
    cand_experts = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]
    top_idx_rows = []
    for t in range(B * S):
        base = (t * 3) % len(cand_experts)
        top_idx_rows.append([cand_experts[(base + k) % len(cand_experts)] for k in range(K_top)])
    top_k_index = torch.tensor(top_idx_rows, dtype=torch.int64)
    # Keep router top_k_weights in FP32 even for BF16/FP16 activations to directly guard torch.promote_types!
    top_k_weights = F.softmax(torch.randn(B * S, K_top, generator=gen, dtype=torch.float32), dim=-1)

    class _TinyFusedExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = E
            self.gate_up_proj = nn.Parameter(gu_w.clone())
            self.down_proj = nn.Parameter(dn_w.clone())
            self.act_fn = F.silu
            self._seq_sum = seq_sum
            if custom_gate:
                self._apply_gate = self._softcap_gate
            self.forward = experts_grouped_forward.__get__(self)

        @staticmethod
        def _softcap_gate(gu: torch.Tensor) -> torch.Tensor:
            g, u = gu.chunk(2, dim=-1)
            return F.silu(g.clamp(-3.0, 3.0)) * u.clamp(-3.0, 3.0)

    class _TinyMoELayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = _TinyFusedExperts()
            self.capture_calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_flat = x.reshape(-1, D)
            self.capture_calls += 1
            y_ex = self.mlp.experts(x_flat, top_k_index, top_k_weights)
            return (x + y_ex.view_as(x)).to(x.dtype)

    class _TinyArch:
        def run_layer(self, lmod: nn.Module, _l_i: int, x: torch.Tensor, _ids: torch.Tensor) -> torch.Tensor:
            return lmod(x)

    lmod = _TinyMoELayer()
    ex_mod = lmod.mlp.experts
    arch = _TinyArch()
    orig_ex_fwd = ex_mod.forward
    capture_cache: dict[str, object] = {}

    for uid, key_sfx, param in (
        ("L0.experts.gate_up", "mlp.experts.gate_up_proj", ex_mod.gate_up_proj),
        ("L0.experts.down", "mlp.experts.down_proj", ex_mod.down_proj),
    ):
        unit = AllocUnit(uid, 0, "experts", (f"model.layers.0.{key_sfx}",), param.numel(), 0, 1.0, is_expert=True)
        task = {"task_id": uid, "layer": 0, "kind": "expert", "units": [unit], "widths": widths}
        ref_branches = _spawn_task_branches(
            arch=arch, lmod=lmod, l_i=0, layer_pfx="model.layers.0.", task=task, st=None,
            h_clean=h_clean, cal_ids=cal_ids, cal_lens=[S] * B, app_idx=0, is_looped=False,
            fwd_bs_box=[B], dev=torch.device("cpu"), base_seed=11, rot_in_max=128,
            alloc_branch_fn=lambda t: t.clone(), error_cls=DamageScaleError,
            ex_mod=None, expert_capture_cache=None,
        )
        stream_branches = _spawn_expert_task_streaming(
            arch=arch, lmod=lmod, ex_mod=ex_mod, l_i=0, task_id=uid,
            p=param, W_orig=param.data, p_seed=_unit_seed(uid, 11),
            widths=widths, pair_specs=pair_specs, h_clean=h_clean, cal_ids=cal_ids,
            cal_lens=[S] * B, app_idx=0, is_looped=False, fwd_bs_box=[B],
            dev=torch.device("cpu"), rot_in_max=128, alloc_branch_fn=lambda t: t.clone(),
            expert_capture_cache=capture_cache, expert_batch=4,
        )
        assert ex_mod.forward == orig_ex_fwd
        assert [nm for nm, _ in stream_branches] == [nm for nm, _ in ref_branches]
        for (nm_s, buf_s), (nm_r, buf_r) in zip(stream_branches, ref_branches):
            assert nm_s == nm_r
            assert buf_s.dtype == act_dtype and buf_r.dtype == act_dtype
            max_diff = float((buf_s.float() - buf_r.float()).abs().max().item())
            if act_dtype in (torch.bfloat16, torch.float16) or not custom_gate:
                assert max_diff == 0.0 and torch.equal(buf_s, buf_r), (
                    f"streaming parity mismatch on {nm_s} dtype={act_dtype} seq={seq_sum} custom={custom_gate}: "
                    f"max_abs_diff={max_diff}"
                )
            else:
                # On CPU FP32, F.silu on contiguous clamp() chunks can differ by <= 1 FP32 ULP (5.96e-8) across SIMD lengths
                assert max_diff <= 1e-7, (
                    f"streaming FP32 custom-gate mismatch on {nm_s}: max_abs_diff={max_diff}"
                )

    # Confirm expert_capture_cache was populated once and reused across both gate_up and down tasks
    assert "x_ex" in capture_cache


def _build_synthetic_standard_arch_fixture(n_layers: int = 4, D: int = 32, V: int = 64):
    """Build a deterministic standard (non-looped) synthetic arch + AllocUnit metadata for Phase B tests."""
    import torch.nn as nn
    import torch.nn.functional as F

    class _StdLayer(nn.Module):
        def __init__(self, wq: torch.Tensor, wo: torch.Tensor, wd: torch.Tensor) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(D, D, bias=False)
            self.self_attn.q_proj.weight = nn.Parameter(wq.clone())
            self.self_attn.o_proj = nn.Linear(D, D, bias=False)
            self.self_attn.o_proj.weight = nn.Parameter(wo.clone())
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(D, D, bias=False)
            self.mlp.down_proj.weight = nn.Parameter(wd.clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xn = F.layer_norm(x, (D,))
            h = x + 0.25 * self.self_attn.o_proj(torch.tanh(self.self_attn.q_proj(xn)))
            hn = F.layer_norm(h, (D,))
            return h + 0.30 * F.silu(self.mlp.down_proj(hn))

    gen = torch.Generator().manual_seed(4242)
    layer_ws = [
        (
            torch.randn(D, D, generator=gen, dtype=torch.float32) * 0.35,
            torch.randn(D, D, generator=gen, dtype=torch.float32) * 0.35,
            torch.randn(D, D, generator=gen, dtype=torch.float32) * 0.35,
        )
        for _ in range(n_layers)
    ]
    embed_w = torch.randn(V, D, generator=gen, dtype=torch.float32) * 0.5
    head_w = torch.randn(V, D, generator=gen, dtype=torch.float32) * 0.5

    class _StdArch:
        CODE_PATH = "decoder"

        def __init__(self) -> None:
            self.expert_taps_alloc = False
            self.read_pool = None
            self.build_calls: list[int] = []

        @property
        def schedule(self) -> list[tuple[int, int]]:
            return [(l, 0) for l in range(n_layers)]

        @property
        def is_looped(self) -> bool:
            return False

        @property
        def has_history(self) -> bool:
            return False

        def configure_sequence_length(self, _s: int) -> None:
            pass

        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids, embed_w)

        def layer_prefix(self, l_i: int) -> str:
            return f"model.layers.{l_i}."

        def build_layer(self, l_i: int) -> nn.Module:
            self.build_calls.append(int(l_i))
            return _StdLayer(*layer_ws[l_i])

        def run_layer(self, lmod: nn.Module, _l_i: int, x: torch.Tensor, _ids: torch.Tensor) -> torch.Tensor:
            return lmod(x)

        def final(self, h: torch.Tensor) -> torch.Tensor:
            return F.layer_norm(h, (D,))

        def head_weight(self) -> torch.Tensor:
            return head_w.clone()

        def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
            return F.linear(h, W)

        def experts(self, _lmod: nn.Module) -> None:
            return None

        def moe_block(self, _lmod: nn.Module) -> None:
            return None

    units_meta: list[AllocUnit] = []
    for l_i in range(n_layers):
        units_meta.append(AllocUnit(
            f"L{l_i}.attn.q_proj", l_i, "attn", (f"model.layers.{l_i}.self_attn.q_proj.weight",), D * D, D * 4, 1.0,
        ))
        units_meta.append(AllocUnit(
            f"L{l_i}.attn.o_proj", l_i, "attn", (f"model.layers.{l_i}.self_attn.o_proj.weight",), D * D, D * 4, 1.0,
        ))
        units_meta.append(AllocUnit(
            f"L{l_i}.mlp.down_proj", l_i, "mlp", (f"model.layers.{l_i}.mlp.down_proj.weight",), D * D, D * 4, 1.0,
        ))
    head_u = AllocUnit("head", -1, "lm_head", ("lm_head.weight",), V * D, V * 4, 1.0)
    info = {
        "units": units_meta,
        "lm_head_unit": head_u,
        "settings": None,
        "n_layers": n_layers,
        "n_experts": 0,
        "is_moe": False,
    }
    return _StdArch, info


def test_damage_scale_sharding_and_merge_bit_exact_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase B #1: task & width sharding + CLI merge match unsharded run bit-exactly and fail closed on bad shards."""
    from fitq import cli as fitq_cli
    from fitq.budget import damage_scale as ds_mod
    from fitq.budget.damage_scale import run_damage_scale
    from tests.test_all_adapters_fitq2 import _make_calib_dir

    # Shard spec parsing fail-closed checks
    assert _parse_damage_scale_shard("0/4", None, None) == (0, 4)
    assert _parse_damage_scale_shard(None, 2, 4) == (2, 4)
    assert _parse_damage_scale_shard("1/3", 1, 3) == (1, 3)
    for bad_args in (
        ("bad", None, None),
        ("2/2", None, None),
        ("-1/2", None, None),
        ("0/0", None, None),
        (None, 0, None),
        ("0/2", 1, 2),
    ):
        with pytest.raises(DamageScaleError):
            _parse_damage_scale_shard(*bad_args)

    assert fitq_cli.main(["damage-scale", "merge", "--help"]) == 0

    arch_cls, fake_info = _build_synthetic_standard_arch_fixture(n_layers=4, D=32, V=64)
    cdir = _make_calib_dir(tmp_path / "calib_shard", n_rows=2, seq_len=8, vocab=64)
    mdir = tmp_path / "fake_shard_model"
    mdir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(ds_mod, "inspect_model", lambda *_a, **_kw: fake_info)
    import fitq.convert.families as fam_mod
    monkeypatch.setattr(fam_mod, "load_arch", lambda *_a, **_kw: arch_cls())

    # Unsharded baseline (arm_batch=1 guarantees exact deterministic batching parity)
    unsh_p = tmp_path / "unsharded.json"
    unsh_doc = run_damage_scale(
        mdir, cdir, unsh_p,
        device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
        widths_core="fq1,fq3,fq6", core_granularity="layer_role", seed=5, arm_batch=1,
    )["document"]

    # Sharded + sigma_bpw_grid / target_bpw fails closed
    with pytest.raises(DamageScaleError, match="cannot be combined"):
        run_damage_scale(
            mdir, cdir, tmp_path / "bad_sigma_shard.json",
            device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
            widths_core="fq1,fq3,fq6", shard="0/2", target_bpw=2.8,
        )

    # 1. Task-balanced sharding (2 shards via --shard K/N and --shard-index/--shard-count) + CLI merge
    t_paths = [tmp_path / "task_s0.json", tmp_path / "task_s1.json"]
    run_damage_scale(
        mdir, cdir, t_paths[0],
        device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
        widths_core="fq1,fq3,fq6", core_granularity="layer_role", seed=5, arm_batch=1,
        shard="0/2", shard_mode="task",
    )
    run_damage_scale(
        mdir, cdir, t_paths[1],
        device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
        widths_core="fq1,fq3,fq6", core_granularity="layer_role", seed=5, arm_batch=1,
        shard_index=1, shard_count=2, shard_mode="task",
    )
    merged_t_p = tmp_path / "merged_task.json"
    assert fitq_cli.main(["damage-scale", "merge", str(t_paths[1]), str(t_paths[0]), "--out", str(merged_t_p)]) == 0
    merged_t = load_damage_scale_doc(merged_t_p)
    assert "shard" not in merged_t
    assert merged_t["meta"]["merged_from_shards"] == 2
    assert merged_t["units"] == unsh_doc["units"]
    assert merged_t["core_groups"] == unsh_doc["core_groups"]

    # 2. Width sharding (3 shards across fq1, fq3, fq6) -> bit-exact match!
    w_paths = [tmp_path / f"width_s{i}.json" for i in range(3)]
    for i in range(3):
        run_damage_scale(
            mdir, cdir, w_paths[i],
            device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
            widths_core="fq1,fq3,fq6", core_granularity="layer_role", seed=5, arm_batch=1,
            shard=f"{i}/3", shard_mode="width",
        )
    merged_w = merge_damage_scale_shards(w_paths, out_path=tmp_path / "merged_width.json")["document"]
    assert merged_w["meta"]["merged_from_shards"] == 3
    assert merged_w["meta"]["shard_mode"] == "width"
    assert merged_w["units"] == unsh_doc["units"]
    assert merged_w["core_groups"] == unsh_doc["core_groups"]

    # 3. Fail-closed merge guards: missing shard, duplicate shard, metadata mismatch, conflicting duplicate measurement
    with pytest.raises(DamageScaleError, match="missing shard indices"):
        merge_damage_scale_shards([w_paths[0], w_paths[2]])
    with pytest.raises(DamageScaleError, match="duplicate shard index"):
        merge_damage_scale_shards([t_paths[0], t_paths[0]])
    with pytest.raises(DamageScaleError, match="missing 'shard' metadata"):
        merge_damage_scale_shards([unsh_p])

    bad_seed_p = tmp_path / "bad_seed.json"
    bad_seed_doc = json.loads(t_paths[1].read_text(encoding="utf-8"))
    bad_seed_doc["meta"]["seed"] = 999
    bad_seed_p.write_text(json.dumps(bad_seed_doc), encoding="utf-8")
    with pytest.raises(DamageScaleError, match="mismatch on meta.'seed'"):
        merge_damage_scale_shards([t_paths[0], bad_seed_p])

    bad_dup_p = tmp_path / "bad_dup_unit.json"
    bad_dup_doc = json.loads(t_paths[1].read_text(encoding="utf-8"))
    bad_dup_doc["units"]["head"] = {"fq1": 0.123}
    bad_dup_p.write_text(json.dumps(bad_dup_doc), encoding="utf-8")
    with pytest.raises(DamageScaleError, match="duplicate measurement"):
        merge_damage_scale_shards([t_paths[0], bad_dup_p])


def test_batched_inplace_kl_scoring_exact_parity_large_vocab_and_nonfinite() -> None:
    """Phase B #2: batched in-place exact KL scoring matches naive reference on 65K vocab and fails closed on NaN."""
    import torch.nn.functional as F

    torch.manual_seed(2028)
    T, D, V = 64, 32, 65536
    W_head = torch.randn(V, D, dtype=torch.float32) * 0.2
    clean_fin = torch.randn(T, D, dtype=torch.float32)
    scales = (1e-3, 3e-3, 1e-2, 3e-2, 0.08, 0.15, 0.30, 0.60, 1.0, 1.5)
    arms_fin = {f"arm_{i}": clean_fin + s * torch.randn(T, D, dtype=torch.float32) for i, s in enumerate(scales)}

    for softcap in (None, 30.0):
        class _LogitArch:
            def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
                y = F.linear(h, W).float()
                return torch.tanh(y / softcap) * softcap if softcap is not None else y

        arch = _LogitArch()
        # Naive FP32/FP64 reference
        tl = arch.logits(clean_fin, W_head).float()
        lp = F.log_softmax(tl, dim=-1)
        p = lp.exp()
        ref: dict[str, float] = {}
        for nm, h in arms_fin.items():
            ql = arch.logits(h, W_head).float()
            lq = F.log_softmax(ql, dim=-1)
            ref[nm] = round(float((p * (lp - lq)).sum(dim=-1, dtype=torch.float64).clamp_min(0.0).mean().item()), 10)

        got_pack1 = _score_final_hiddens(
            arch=arch, clean_fin=clean_fin, arms_fin=arms_fin, W_head=W_head,
            dev=torch.device("cpu"), error_cls=DamageScaleError, logit_chunk=32, arm_pack=1,
        )
        got_pack4 = _score_final_hiddens(
            arch=arch, clean_fin=clean_fin, arms_fin=arms_fin, W_head=W_head,
            dev=torch.device("cpu"), error_cls=DamageScaleError, logit_chunk=32, arm_pack=4,
        )
        got_auto = _score_final_hiddens(
            arch=arch, clean_fin=clean_fin, arms_fin=arms_fin, W_head=W_head,
            dev=torch.device("cpu"), error_cls=DamageScaleError, logit_chunk=32, arm_pack=0,
        )
        for nm in arms_fin:
            assert got_pack1[nm] == pytest.approx(ref[nm], abs=2e-7)
            assert got_pack4[nm] == pytest.approx(ref[nm], abs=2e-7)
            assert got_auto[nm] == pytest.approx(ref[nm], abs=2e-7)

    # _score_head_widths exact parity on smaller vocab
    W_small = W_head[:2048].contiguous()
    class _LinArch:
        def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
            return F.linear(h, W).float()

    hd_got = _score_head_widths(
        arch=_LinArch(), clean_fin=clean_fin, W_head=W_small, head_widths=("fq1", "fq3", "fq6"),
        seed=3, rot_in_max=128, dev=torch.device("cpu"), error_cls=DamageScaleError, logit_chunk=32,
    )
    assert hd_got["fq1"] > hd_got["fq3"] > hd_got["fq6"] > 0.0

    # Non-finite logits fail closed with offending arm name
    bad_arms = {"ok_arm": arms_fin["arm_0"], "nan_arm": torch.full_like(clean_fin, float("nan"))}
    with pytest.raises(DamageScaleError, match="nan_arm"):
        _score_final_hiddens(
            arch=_LinArch(), clean_fin=clean_fin, arms_fin=bad_arms, W_head=W_small,
            dev=torch.device("cpu"), error_cls=DamageScaleError, logit_chunk=32, arm_pack=2,
        )


def test_multi_wavefront_in_ram_entry_checkpointing_standard_bit_exact_and_skips_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase B #3: in-RAM clean-entry checkpointing is bit-exact vs uncheckpointed and skips prefix layer loads."""
    from fitq.budget import damage_scale as ds_mod
    from fitq.budget.damage_scale import run_damage_scale
    from tests.test_all_adapters_fitq2 import _make_calib_dir

    arch_cls, fake_info = _build_synthetic_standard_arch_fixture(n_layers=4, D=32, V=64)
    cdir = _make_calib_dir(tmp_path / "calib_ckpt", n_rows=2, seq_len=8, vocab=64)
    mdir = tmp_path / "fake_ckpt_model"
    mdir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(ds_mod, "inspect_model", lambda *_a, **_kw: fake_info)
    # Force 4+ wavefronts across L0..L3 (each layer has 2 tasks x 3 widths = 6 branches; slots=4 splits every task!)
    monkeypatch.setattr(ds_mod, "_choose_wavefront_capacities", lambda **_kw: (4, 4))
    import fitq.convert.families as fam_mod

    arch_ckpt = arch_cls()
    monkeypatch.setattr(fam_mod, "load_arch", lambda *_a, **_kw: arch_ckpt)
    doc_ckpt = run_damage_scale(
        mdir, cdir, tmp_path / "ds_ckpt_on.json",
        device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
        widths_core="fq1,fq3,fq6", core_granularity="layer_role", seed=9, arm_batch=1,
        checkpoint_entry=True,
    )["document"]

    arch_nockpt = arch_cls()
    monkeypatch.setattr(fam_mod, "load_arch", lambda *_a, **_kw: arch_nockpt)
    doc_nockpt = run_damage_scale(
        mdir, cdir, tmp_path / "ds_ckpt_off.json",
        device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
        widths_core="fq1,fq3,fq6", core_granularity="layer_role", seed=9, arm_batch=1,
        checkpoint_entry=False,
    )["document"]

    assert doc_ckpt["meta"]["wavefronts"] == 8
    assert doc_ckpt["meta"]["can_checkpoint_entry"] is True
    assert doc_nockpt["meta"]["can_checkpoint_entry"] is False
    # Bit-exact match across every unit and core group
    assert doc_ckpt["units"] == doc_nockpt["units"]
    assert doc_ckpt["core_groups"] == doc_nockpt["core_groups"]
    # Prefix layers skipped: 8 WFs x 4 layers = 32 without ckpt vs 2*(4+3+2+1) = 20 with ckpt!
    assert len(arch_nockpt.build_calls) == 32
    assert len(arch_ckpt.build_calls) == 20
    assert len(arch_ckpt.build_calls) < len(arch_nockpt.build_calls)

    # Tight host RAM budget gracefully disables entry checkpointing without crashing
    arch_tight = arch_cls()
    monkeypatch.setattr(fam_mod, "load_arch", lambda *_a, **_kw: arch_tight)
    doc_tight = run_damage_scale(
        mdir, cdir, tmp_path / "ds_ckpt_tight.json",
        device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
        widths_core="fq1,fq3,fq6", core_granularity="layer_role", seed=9, arm_batch=1,
        checkpoint_entry=True, max_host_ram_bytes=1024,
    )["document"]
    assert doc_tight["meta"]["can_checkpoint_entry"] is False
    assert doc_tight["units"] == doc_ckpt["units"]

    # Architecture declaring uncapturable cross-layer state falls back cleanly while remaining bit-exact
    arch_stateful = arch_cls()
    arch_stateful.stateful_cross_layer = True
    monkeypatch.setattr(fam_mod, "load_arch", lambda *_a, **_kw: arch_stateful)
    doc_stateful = run_damage_scale(
        mdir, cdir, tmp_path / "ds_ckpt_stateful.json",
        device="cpu", max_rows=2, max_tokens=8, fwd_bs=2,
        widths_core="fq1,fq3,fq6", core_granularity="layer_role", seed=9, arm_batch=1,
        checkpoint_entry=True,
    )["document"]
    assert doc_stateful["meta"]["can_checkpoint_entry"] is False
    assert doc_stateful["units"] == doc_ckpt["units"]
    assert len(arch_stateful.build_calls) == 32


def test_diagnose_damage_scale_fit_chaos_detection_and_zero_false_positives() -> None:
    """Verify butterfly-chaos detector triggers on zero_slope, negative_r2, and low_snr with zero false positives."""
    # 1. Exact zero slope (all-zero, flat, inverted 2-anchor, and real-like inverted 4-anchor)
    d_zero = diagnose_damage_scale_fit({"fq0p75": 0.0, "fq1p5": 0.0, "fq3": 0.0, "fq6": 0.0})
    assert d_zero["zero_slope"] is True
    assert d_zero["chaos_masked"] is True
    assert d_zero["chaos_reason"] == "zero_slope"

    d_inv2 = diagnose_damage_scale_fit({"fq4": 0.0815, "fq6": 0.0900})
    assert d_inv2["zero_slope"] is True
    assert d_inv2["chaos_masked"] is True
    assert d_inv2["chaos_reason"] == "zero_slope"

    # Real-like butterfly-chaos tasks (exact empirical patterns: L2.gate_up zero_slope, L1.gate_up & L1.down negative_r2)
    l2_gu = {"fq0p75": 0.09081287, "fq1p5": 0.0964587131, "fq3": 0.1042664017, "fq6": 0.0902427627}
    d_l2_gu = diagnose_damage_scale_fit(l2_gu)
    assert d_l2_gu["zero_slope"] is True
    assert d_l2_gu["chaos_masked"] is True
    assert d_l2_gu["chaos_reason"] == "zero_slope"
    assert d_l2_gu["r2"] < 0.0 and d_l2_gu["snr"] == 0.0 and d_l2_gu["C"] > 0.09

    l1_gu = {"fq0p75": 0.0882283591, "fq1p5": 0.0638198915, "fq3": 0.085358424, "fq6": 0.0795228119}
    d_l1_gu = diagnose_damage_scale_fit(l1_gu)
    assert d_l1_gu["zero_slope"] is False
    assert d_l1_gu["chaos_masked"] is True
    assert d_l1_gu["chaos_reason"] == "negative_r2"
    assert d_l1_gu["r2"] < 0.0 and d_l1_gu["snr"] < 0.10 and d_l1_gu["C"] > 0.07

    l1_dn = {"fq0p75": 0.088687247, "fq1p5": 0.0833090195, "fq3": 0.0836687735, "fq6": 0.0928495646}
    d_l1_dn = diagnose_damage_scale_fit(l1_dn)
    assert d_l1_dn["zero_slope"] is False
    assert d_l1_dn["chaos_masked"] is True
    assert d_l1_dn["chaos_reason"] == "negative_r2"
    assert d_l1_dn["r2"] < 0.0 and d_l1_dn["snr"] < 0.02 and d_l1_dn["C"] > 0.08

    # 2. Pure low_snr trigger (monotone positive fit with R2 > 0.05 but tiny marginal signal above huge chaos floor)
    low_snr_meas = {
        w: 0.1000 + 0.0080 * WIDTH_MSE[w] for w in DEFAULT_EXPERT_WIDTHS
    }
    d_low_snr = diagnose_damage_scale_fit(low_snr_meas)
    assert d_low_snr["zero_slope"] is False
    assert d_low_snr["r2"] > 0.99
    assert d_low_snr["snr"] < 0.15
    assert d_low_snr["chaos_masked"] is True
    assert d_low_snr["chaos_reason"] == "low_snr"

    # 3. Zero false positives on valid noisy/sublinear curves and legitimate 2-anchor curves
    noisy_valid_l6 = {"fq0p75": 0.1225447776, "fq1p5": 0.0970288102, "fq3": 0.1200617412, "fq6": 0.071985373}
    d_l6 = diagnose_damage_scale_fit(noisy_valid_l6)
    assert d_l6["chaos_masked"] is False and d_l6["chaos_reason"] is None
    assert d_l6["r2"] > 0.25 and d_l6["snr"] > 0.40

    noisy_valid_l3 = {"fq0p75": 0.0977859451, "fq1p5": 0.1089279329, "fq3": 0.0764260631, "fq6": 0.0734514248}
    d_l3 = diagnose_damage_scale_fit(noisy_valid_l3)
    assert d_l3["chaos_masked"] is False and d_l3["chaos_reason"] is None
    assert d_l3["r2"] > 0.50 and d_l3["snr"] > 0.40

    clean_zero_floor = {w: 0.05 * WIDTH_MSE[w] for w in DEFAULT_EXPERT_WIDTHS}
    d_clean = diagnose_damage_scale_fit(clean_zero_floor)
    assert d_clean["chaos_masked"] is False and math.isinf(d_clean["snr"])

    # 2-anchor positive-slope curve with high chaos floor stays valid (statistical r2/snr requires n_anchors >= 3)
    d_2a = diagnose_damage_scale_fit({"fq4": 0.08450784, "fq6": 0.08029689})
    assert d_2a["n_anchors"] == 2
    assert d_2a["chaos_masked"] is False and d_2a["chaos_reason"] is None


def test_apply_damage_scale_neighbor_ratio_and_pure_pass05_fallbacks() -> None:
    """Verify nearest-neighbor, equidistant geometric mean, family, head, core-group, and pure-Pass-0.5 fallbacks."""
    def _lin_curve(d_fq3: float) -> dict[str, float]:
        return {w: d_fq3 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in WIDTH_ORDER}

    def _ds_meas(d_fq3: float, c_floor: float = 0.001, ws: tuple[str, ...] = DEFAULT_EXPERT_WIDTHS) -> dict[str, float]:
        return {w: c_floor + d_fq3 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in ws}

    chaos_neg = {"fq0p75": 0.0882, "fq1p5": 0.0638, "fq3": 0.0854, "fq6": 0.0795}
    chaos_zero = {"fq0p75": 0.0908, "fq1p5": 0.0965, "fq3": 0.1043, "fq6": 0.0902}

    # 1. Nearest single neighbor, equidistant geometric mean (ratios 4x and 16x -> 8x), core group, and head unscaled
    ds_doc = {
        "format": DAMAGE_SCALE_FORMAT,
        "units": {
            "L1.experts.gate_up": _ds_meas(0.0040),          # Fisher 0.0010 -> ratio 4.0x
            "L2.experts.gate_up": chaos_neg,                 # nearest is L1 (dist 1, 4.0x)
            "L3.experts.gate_up": chaos_zero,                # equidistant L1 (4.0x) & L5 (16.0x) -> geom mean 8.0x!
            "L5.experts.gate_up": _ds_meas(0.0160),          # Fisher 0.0010 -> ratio 16.0x
            "L3.experts.down": chaos_zero,                   # no valid experts.down -> family fallback L1 & L5 (dist 2 -> 8.0x)
            "L1.attn.wq": {"fq1": 0.01, "fq3": 0.001, "fq6": 0.0001},
            "L1.attn.wo": {"fq1": 0.01, "fq3": 0.001, "fq6": 0.0001},
            "L2.attn.wq": {"fq1": 0.01, "fq3": 0.001, "fq6": 0.0001},
            "L2.attn.wo": {"fq1": 0.01, "fq3": 0.001, "fq6": 0.0001},
            "head": {"fq1": 0.09, "fq3": 0.095, "fq6": 0.092},  # masked head -> unscaled_fisher (never trunk!)
        },
        "core_groups": {
            "L1.role.attn": {
                "layer": 1, "role": "attn",
                "members": ["L1.attn.wq", "L1.attn.wo"],
                "member_numels": {"L1.attn.wq": 100, "L1.attn.wo": 100},
                "kl": _ds_meas(0.0100, c_floor=0.0, ws=DEFAULT_CORE_WIDTHS),  # Fisher sum 0.0010 -> ratio 10.0x
            },
            "L2.role.attn": {
                "layer": 2, "role": "attn",
                "members": ["L2.attn.wq", "L2.attn.wo"],
                "member_numels": {"L2.attn.wq": 100, "L2.attn.wo": 100},
                "kl": {"fq1": 0.080, "fq3": 0.085, "fq6": 0.082},  # masked core group -> L1.role.attn 10.0x!
            },
        },
    }
    fisher_base = {
        "L1.experts.gate_up": _lin_curve(0.0010),
        "L2.experts.gate_up": _lin_curve(0.0005),
        "L3.experts.gate_up": _lin_curve(0.0005),
        "L5.experts.gate_up": _lin_curve(0.0010),
        "L3.experts.down": _lin_curve(0.0002),
        "L1.attn.wq": _lin_curve(0.0008),
        "L1.attn.wo": _lin_curve(0.0002),
        "L2.attn.wq": _lin_curve(0.0006),
        "L2.attn.wo": _lin_curve(0.0002),
        "head": {w: 0.0040 * (WIDTH_MSE[w] / WIDTH_MSE["fq4"]) for w in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8")},
    }
    diags: list[dict] = []
    warns: list[str] = []
    out = apply_damage_scale_to_curves(fisher_base, ds_doc, ref_width="fq3", diagnostics_out=diags, warnings_out=warns)
    by_tid = {d["task_id"]: d for d in diags}
    assert set(by_tid.keys()) == {"head", "L2.experts.gate_up", "L2.role.attn", "L3.experts.down", "L3.experts.gate_up"}
    assert len(warns) == 5

    # Nearest single same-role neighbor (L2 -> L1 at 4.0x)
    assert by_tid["L2.experts.gate_up"]["fallback_mode"] == "neighbor_ratio_same_role"
    assert by_tid["L2.experts.gate_up"]["neighbor_sources"] == ["L1.experts.gate_up"]
    assert by_tid["L2.experts.gate_up"]["scale_ratio"] == pytest.approx(4.0, rel=1e-4)
    assert out["L2.experts.gate_up"]["fq3"] == pytest.approx(0.0005 * 4.0, rel=1e-4)

    # Equidistant same-role geometric mean (L3 -> L1=4x, L5=16x => 8x)
    assert by_tid["L3.experts.gate_up"]["fallback_mode"] == "neighbor_ratio_same_role"
    assert by_tid["L3.experts.gate_up"]["neighbor_sources"] == ["L1.experts.gate_up", "L5.experts.gate_up"]
    assert by_tid["L3.experts.gate_up"]["scale_ratio"] == pytest.approx(8.0, rel=1e-4)
    assert out["L3.experts.gate_up"]["fq3"] == pytest.approx(0.0005 * 8.0, rel=1e-4)

    # Cross-role coarse family fallback (L3.experts.down -> equidistant L1 & L5 experts.gate_up => 8x)
    assert by_tid["L3.experts.down"]["fallback_mode"] == "neighbor_ratio_family"
    assert by_tid["L3.experts.down"]["neighbor_sources"] == ["L1.experts.gate_up", "L5.experts.gate_up"]
    assert by_tid["L3.experts.down"]["scale_ratio"] == pytest.approx(8.0, rel=1e-4)
    assert out["L3.experts.down"]["fq3"] == pytest.approx(0.0002 * 8.0, rel=1e-4)

    # Core-group same-role ratio fallback preserving 3:1 member Fisher split (0.0006 vs 0.0002 scaled by 10x)
    assert by_tid["L2.role.attn"]["fallback_mode"] == "neighbor_ratio_same_role"
    assert by_tid["L2.role.attn"]["neighbor_sources"] == ["L1.role.attn"]
    assert by_tid["L2.role.attn"]["scale_ratio"] == pytest.approx(10.0, rel=1e-4)
    assert out["L2.attn.wq"]["fq3"] == pytest.approx(0.0060, rel=1e-4)
    assert out["L2.attn.wo"]["fq3"] == pytest.approx(0.0020, rel=1e-4)

    # Masked head NEVER borrows trunk layer ratios -> unscaled_fisher (1.0x)
    assert by_tid["head"]["fallback_mode"] == "unscaled_fisher"
    assert by_tid["head"]["neighbor_sources"] == []
    assert by_tid["head"]["scale_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert out["head"]["fq4"] == pytest.approx(0.0040, rel=1e-5)

    # 2. Pure Pass 0.5 without Fisher (base_curves={}): neighbor_ds_curve + equidistant geom mean + numel scale + zero_no_fallback
    ds_pure = {
        "format": DAMAGE_SCALE_FORMAT,
        "units": {
            "L1.experts.gate_up": _ds_meas(0.0040, c_floor=0.0),
            "L3.experts.gate_up": chaos_zero,  # equidistant L1 (0.004) & L5 (0.016) -> geom mean 0.008!
            "L5.experts.gate_up": _ds_meas(0.0160, c_floor=0.0),
            "L3.experts.down": chaos_neg,      # no valid experts.down -> zero_no_fallback!
            "L1.attn.wq": {"fq1": 0.01, "fq3": 0.001, "fq6": 0.0001},
            "L1.attn.wo": {"fq1": 0.01, "fq3": 0.001, "fq6": 0.0001},
            "L2.attn.wq": {"fq1": 0.01, "fq3": 0.001, "fq6": 0.0001},
            "L2.attn.wo": {"fq1": 0.01, "fq3": 0.001, "fq6": 0.0001},
        },
        "core_groups": {
            "L1.role.attn": {
                "layer": 1, "role": "attn",
                "members": ["L1.attn.wq", "L1.attn.wo"],
                "member_numels": {"L1.attn.wq": 100, "L1.attn.wo": 100},
                "kl": _ds_meas(0.0050, c_floor=0.0, ws=DEFAULT_CORE_WIDTHS),
            },
            "L2.role.attn": {
                "layer": 2, "role": "attn",
                "members": ["L2.attn.wq", "L2.attn.wo"],
                "member_numels": {"L2.attn.wq": 300, "L2.attn.wo": 100},  # total 400 = 2.0x L1's 200!
                "kl": {"fq1": 0.080, "fq3": 0.085, "fq6": 0.082},
            },
        },
    }
    diags_p: list[dict] = []
    out_p = apply_damage_scale_to_curves({}, ds_pure, ref_width="fq3", diagnostics_out=diags_p)
    by_p = {d["task_id"]: d for d in diags_p}
    assert by_p["L3.experts.gate_up"]["fallback_mode"] == "neighbor_ds_curve"
    assert by_p["L3.experts.gate_up"]["neighbor_sources"] == ["L1.experts.gate_up", "L5.experts.gate_up"]
    assert out_p["L3.experts.gate_up"]["fq3"] == pytest.approx(0.0080, rel=1e-4)
    assert by_p["L3.experts.down"]["fallback_mode"] == "zero_no_fallback"
    assert all(v == 0.0 for v in out_p["L3.experts.down"].values())
    assert by_p["L2.role.attn"]["fallback_mode"] == "neighbor_ds_curve"
    assert by_p["L2.role.attn"]["scale_ratio"] == pytest.approx(2.0, rel=1e-6)
    # 0.0050 * 2.0 = 0.0100 split 300/100 => 0.0075 and 0.0025!
    assert out_p["L2.attn.wq"]["fq3"] == pytest.approx(0.0075, rel=1e-4)
    assert out_p["L2.attn.wo"]["fq3"] == pytest.approx(0.0025, rel=1e-4)


def test_chaos_logging_and_json_observability_in_merge_automap_and_fisher(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify loud stderr warnings and structured JSON metadata across merge, automap, and fisher_math."""
    # 1. merge_damage_scale_shards emits meta["chaos_masked"] + stderr warning iff count > 0
    s0 = tmp_path / "sh0.json"
    s1 = tmp_path / "sh1.json"
    base_shard = {
        "format": DAMAGE_SCALE_FORMAT,
        "schema": DAMAGE_SCALE_FORMAT,
        "fitq_format": "2.0",
        "model": "tiny",
        "widths_expert": list(DEFAULT_EXPERT_WIDTHS),
        "widths_core": list(DEFAULT_CORE_WIDTHS),
        "min_expert": None,
        "min_core": None,
        "core_granularity": "layer_role",
        "meta": {
            "n_rows": 2, "max_tokens": 16, "seed": 0, "rot_in_max": 128,
            "n_layers": 2, "n_experts": 4, "selected_row_indices": [0, 1],
            "valid_tokens": 32, "scored_tokens": 30, "domains": ["code"],
        },
    }
    s0.write_text(json.dumps({
        **base_shard,
        "shard": {"index": 0, "count": 2, "mode": "task"},
        "units": {
            "L0.experts.gate_up": {"fq0p75": 0.0882, "fq1p5": 0.0638, "fq3": 0.0854, "fq6": 0.0795},
            "head": {"fq1": 0.030, "fq3": 0.003, "fq6": 0.0002},
        },
    }), encoding="utf-8")
    s1.write_text(json.dumps({
        **base_shard,
        "shard": {"index": 1, "count": 2, "mode": "task"},
        "units": {
            "L1.experts.gate_up": {"fq0p75": 0.060, "fq1p5": 0.025, "fq3": 0.006, "fq6": 0.0005},
        },
    }), encoding="utf-8")
    capsys.readouterr()
    merged = merge_damage_scale_shards([s0, s1], out_path=tmp_path / "merged_chaos.json")["document"]
    err_merge = capsys.readouterr().err
    assert "[fitq damage-scale] WARNING: butterfly-chaos masked 1/3 task(s)" in err_merge
    assert "L0.experts.gate_up" in err_merge
    assert merged["meta"]["chaos_masked_count"] == 1
    assert [r["task_id"] for r in merged["meta"]["chaos_masked"]] == ["L0.experts.gate_up"]
    comp = compact_damage_scale_payload(merged)
    assert comp["meta"]["chaos_masked_count"] == 1
    assert len(comp["meta"]["chaos_masked"]) == 1

    # Clean merge with 0 masked tasks keeps stderr completely silent and records chaos_masked_count=0
    s0_clean = tmp_path / "sh0_clean.json"
    s0_clean.write_text(json.dumps({
        **base_shard,
        "shard": {"index": 0, "count": 2, "mode": "task"},
        "units": {
            "L0.experts.gate_up": {"fq0p75": 0.050, "fq1p5": 0.020, "fq3": 0.005, "fq6": 0.0004},
            "head": {"fq1": 0.030, "fq3": 0.003, "fq6": 0.0002},
        },
    }), encoding="utf-8")
    merged_clean = merge_damage_scale_shards([s0_clean, s1], out_path=tmp_path / "merged_clean.json")["document"]
    assert capsys.readouterr().err == ""
    assert merged_clean["meta"]["chaos_masked_count"] == 0
    assert merged_clean["meta"]["chaos_masked"] == []

    # 2. automap.generate emits loud stderr warning + summary["damage_scale_chaos_fallbacks"]
    mdir = _write_synthetic_moe_headers(tmp_path / "moe_chaos", n_layers=4, n_exp=8)
    from fitq.budget.inspect_model import inspect_model

    info = inspect_model(mdir, fmt="2.0")
    f_units = {u.uid: {w: 0.0002 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in WIDTH_ORDER} for u in info["units"]}
    f_units["head"] = {w: 0.0030 * (WIDTH_MSE[w] / WIDTH_MSE["fq6"]) for w in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8")}
    ds_units: dict[str, dict[str, float]] = {}
    for u in info["units"]:
        if u.uid == "L1.experts.gate_up":
            ds_units[u.uid] = {"fq0p75": 0.0882, "fq1p5": 0.0638, "fq3": 0.0854, "fq6": 0.0795}
        elif u.is_expert:
            ds_units[u.uid] = {w: 0.001 + 0.006 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in DEFAULT_EXPERT_WIDTHS}
        else:
            ds_units[u.uid] = {w: 0.0005 * (WIDTH_MSE[w] / WIDTH_MSE["fq3"]) for w in DEFAULT_CORE_WIDTHS}
    ds_units["head"] = {"fq1": 0.12, "fq3": 0.04, "fq6": 0.003}
    sens_p = tmp_path / "sens_chaos" / "sensitivity.json"
    sens_p.parent.mkdir(parents=True, exist_ok=True)
    sens_p.write_text(json.dumps({
        "format": "fitq-sensitivity/2", "schema": "fitq-sensitivity/2", "fitq_format": "2.0",
        "method": FISHER_METHOD, "units": f_units,
    }), encoding="utf-8")
    ds_p = tmp_path / "ds_chaos.json"
    ds_p.write_text(json.dumps({"format": DAMAGE_SCALE_FORMAT, "schema": DAMAGE_SCALE_FORMAT, "units": ds_units}), encoding="utf-8")
    capsys.readouterr()
    am_res = automap.generate(mdir, bpw=3.5, alloc="sensitivity", sensitivity_dir=sens_p.parent, damage_scale=ds_p)
    err_am = capsys.readouterr().err
    assert "[fitq automap] WARNING: damage-scale butterfly-chaos masked L1.experts.gate_up" in err_am
    assert "fallback=neighbor_ratio_same_role" in err_am
    assert am_res["summary"]["damage_scale_chaos_fallback_count"] == 1
    fb_list = am_res["summary"]["damage_scale_chaos_fallbacks"]
    assert len(fb_list) == 1 and fb_list[0]["task_id"] == "L1.experts.gate_up"
    assert fb_list[0]["reason"] == "negative_r2"
    assert fb_list[0]["scale_ratio"] == pytest.approx(30.0, rel=1e-2)
    assert any("L1.experts.gate_up" in w for w in am_res["summary"]["warnings"])

    # 3. _finalize_fisher_document emits stderr warning + embeds damage_scale_chaos_fallbacks
    units_meta = [
        AllocUnit("L0.experts.gate_up", 0, "experts", ("L0.ex.gu",), 1024, 16, 1.0, is_expert=True, expert_kind="gate_up"),
        AllocUnit("L1.experts.gate_up", 1, "experts", ("L1.ex.gu",), 1024, 16, 1.0, is_expert=True, expert_kind="gate_up"),
    ]
    a_u = {
        "fq3_eq": {
            "L0.experts.gate_up": np.full((2, 4), 0.1, dtype=np.float64),
            "L1.experts.gate_up": np.full((2, 4), 0.1, dtype=np.float64),
        }
    }
    capsys.readouterr()
    f_doc = _finalize_fisher_document(
        model_path="m", units_meta=units_meta, head_unit=None, specs=["fq3_eq"], ref_spec="fq3_eq",
        domains=["code"], row_domains=["code"] * 4, row_scored_tokens=np.full(4, 100.0),
        a_unit_by_spec=a_u, a_head_by_spec=None, route_counts=None, routed_energy=None,
        exp_fisher_dom=None, exp_hits_dom=None, n_layers=2, n_experts=0, n_probes=2, seq_len=128, seed=0,
        within_layer_mode="direct_fisher", expert_accum_mode="incoherent", eb_k0=64.0, kl_mask_summary=None,
        damage_scale=merged,
    )
    err_f = capsys.readouterr().err
    assert "[fitq sensitivity] WARNING: damage-scale butterfly-chaos masked L0.experts.gate_up" in err_f
    assert len(f_doc["damage_scale_chaos_fallbacks"]) == 1
    assert f_doc["damage_scale_chaos_fallbacks"][0]["neighbor_sources"] == ["L1.experts.gate_up"]
    # Verify summary also surfaces chaos_masked_count=0 cleanly when using a clean damage_scale
    masked_check, tot_check = summarize_damage_scale_chaos(merged)
    assert len(masked_check) == 1 and tot_check == 3

