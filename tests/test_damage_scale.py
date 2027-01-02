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
    apply_damage_scale_to_curves,
    build_damage_scale_curve,
    compact_damage_scale_payload,
    load_damage_scale_doc,
    resolve_anchor_widths,
    resolve_damage_scale_sigma,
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
    assert resolve_anchor_widths(None, default_widths=DEFAULT_EXPERT_WIDTHS) == DEFAULT_EXPERT_WIDTHS
    assert resolve_anchor_widths(None, default_widths=DEFAULT_EXPERT_WIDTHS, min_width="fq1p25") == (
        "fq1p25", "fq1p5", "fq1p75", "fq2", "fq3",
    )
    assert resolve_anchor_widths("1.5,1.25,3,2", default_widths=DEFAULT_EXPERT_WIDTHS, min_width="1.5") == (
        "fq1p5", "fq2", "fq3",
    )
    assert resolve_anchor_widths(None, default_widths=DEFAULT_CORE_WIDTHS, min_width="fq4") == ("fq4", "fq6")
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


def test_build_damage_scale_curve_monotone_loglog_and_chaos_smoothness() -> None:
    """Verify exact differences on anchors, monotone log-log interpolation, and C^1 smoothness above w_hi."""
    # Early MoE layer with strong 0->eps chaos floor (e.g. down_proj)
    raw_early_dn = {
        "fq1p25": 0.003162,
        "fq1p5": 0.002627,
        "fq1p75": 0.002432,
        "fq2": 0.002286,
        "fq3": 0.001704,
    }
    c_dn = build_damage_scale_curve(raw_early_dn)
    assert tuple(c_dn.keys()) == WIDTH_ORDER

    # Strictly non-increasing along WIDTH_ORDER
    vals = [c_dn[w] for w in WIDTH_ORDER]
    assert all(vals[i] >= vals[i + 1] >= 0.0 for i in range(len(vals) - 1))

    # Exact preservation of anchor differences D(w_i) - D(w_j) == KL(w_i) - KL(w_j)
    for w_a, w_b in (("fq1p25", "fq1p5"), ("fq1p5", "fq2"), ("fq2", "fq3")):
        assert c_dn[w_a] - c_dn[w_b] == pytest.approx(raw_early_dn[w_a] - raw_early_dn[w_b], abs=1e-9)

    # C^1 smoothness across fq3: marginal slope fq3->fq4 MUST be smaller than fq2->fq3 (no false chaos kink!)
    d_23 = c_dn["fq2"] - c_dn["fq3"]
    d_34 = c_dn["fq3"] - c_dn["fq4"]
    assert d_34 < d_23
    # Smooth WIDTH_MSE proportionality above fq3
    assert c_dn["fq4"] / c_dn["fq3"] == pytest.approx(WIDTH_MSE["fq4"] / WIDTH_MSE["fq3"], rel=1e-4)
    assert c_dn["fq6"] / c_dn["fq3"] == pytest.approx(WIDTH_MSE["fq6"] / WIDTH_MSE["fq3"], rel=1e-4)

    # Log-log interpolation for fq2p5 strictly between fq2 and fq3
    assert c_dn["fq3"] < c_dn["fq2p5"] < c_dn["fq2"]

    # Floor-safe extrapolation below fq1p25 never underprices fq1/fq0p5 relative to WIDTH_MSE
    assert c_dn["fq1"] / c_dn["fq1p25"] >= (WIDTH_MSE["fq1"] / WIDTH_MSE["fq1p25"]) - 1e-4
    assert c_dn["fq0p5"] > c_dn["fq1"]

    # Late MoE layer with near-zero chaos floor and superlinear sub-2b curvature preserves steep curve
    raw_late = {
        "fq1p25": 0.019372,
        "fq1p5": 0.011994,
        "fq1p75": 0.009065,
        "fq2": 0.005828,
        "fq3": 0.001547,
    }
    c_late = build_damage_scale_curve(raw_late)
    assert c_late["fq3"] == pytest.approx(0.001527, abs=5e-5)
    assert c_late["fq1p25"] > 0.019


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

