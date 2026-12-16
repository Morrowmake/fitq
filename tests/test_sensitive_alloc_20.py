# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for FITQ 2.0-dev floorless sensitivity allocation, multi-point lm_head, and dense protection."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from fitq.budget import automap, probe_math, rules
from fitq.budget.auto_sensitivity import HEAD_FQ6_VS_PLAIN6_RATIO, HEAD_T6_VS_PLAIN6_RATIO
from fitq.convert import cli_args
from fitq.convert.protect import Protect
from fitq.format import codes


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_hybrid_moe_headers(tmp_path: Path, *, n_layers: int = 8, n_experts: int = 8) -> Path:
    mdir = tmp_path / "hybrid_moe"
    mdir.mkdir(parents=True, exist_ok=True)
    D, I_sh, I_ex, V = 512, 512, 256, 2048
    cfg = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": n_layers,
            "hidden_size": D,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "vocab_size": V,
            "num_experts": n_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": I_ex,
            "shared_expert_intermediate_size": I_sh,
            "tie_word_embeddings": False,
            "layer_types": [("full_attention" if i % 4 == 3 else "linear_attention") for i in range(n_layers)],
        },
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    t: dict[str, tuple[list[int], str]] = {
        "model.language_model.embed_tokens.weight": ([V, D], "BF16"),
        "model.language_model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.language_model.layers.{l}"
        if l % 4 == 3:
            t[f"{p}.self_attn.q_proj.weight"] = ([D * 2, D], "BF16")
            t[f"{p}.self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
            t[f"{p}.self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
            t[f"{p}.self_attn.o_proj.weight"] = ([D, D], "BF16")
        else:
            t[f"{p}.linear_attn.in_proj_qkv.weight"] = ([D * 2, D], "BF16")
            t[f"{p}.linear_attn.in_proj_z.weight"] = ([D, D], "BF16")
            t[f"{p}.linear_attn.out_proj.weight"] = ([D, D], "BF16")
            t[f"{p}.linear_attn.in_proj_a.weight"] = ([16, D], "BF16")
            t[f"{p}.linear_attn.in_proj_b.weight"] = ([16, D], "BF16")
        t[f"{p}.mlp.gate.weight"] = ([n_experts, D], "BF16")
        t[f"{p}.mlp.shared_expert.gate_proj.weight"] = ([I_sh, D], "BF16")
        t[f"{p}.mlp.shared_expert.up_proj.weight"] = ([I_sh, D], "BF16")
        t[f"{p}.mlp.shared_expert.down_proj.weight"] = ([D, I_sh], "BF16")
        t[f"{p}.mlp.experts.gate_up_proj"] = ([n_experts, 2 * I_ex, D], "BF16")
        t[f"{p}.mlp.experts.down_proj"] = ([n_experts, D, I_ex], "BF16")
    _write_fake_safetensors(mdir / "model.safetensors", t)
    return mdir


def _make_dense_headers(tmp_path: Path, *, n_layers: int = 8) -> Path:
    mdir = tmp_path / "dense_model"
    mdir.mkdir(parents=True, exist_ok=True)
    D, I, V = 512, 1536, 4096
    cfg = {
        "model_type": "qwen2",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": V,
        "tie_word_embeddings": False,
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    t: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}"
        t[f"{p}.self_attn.q_proj.weight"] = ([D, D], "BF16")
        t[f"{p}.self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        t[f"{p}.self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        t[f"{p}.self_attn.o_proj.weight"] = ([D, D], "BF16")
        t[f"{p}.mlp.gate_proj.weight"] = ([I, D], "BF16")
        t[f"{p}.mlp.up_proj.weight"] = ([I, D], "BF16")
        t[f"{p}.mlp.down_proj.weight"] = ([D, I], "BF16")
    _write_fake_safetensors(mdir / "model.safetensors", t)
    return mdir


def test_floorless_sensitivity_vs_fast_vs_frozen_10():
    """2.0-dev sensitivity is floorless across fq0p5..8; 2.0-dev fast keeps soft floors; 1.0 stays frozen."""
    def _u(uid: str, role: str, layer: int) -> automap.AllocUnit:
        return automap.AllocUnit(
            uid=uid, layer=layer, role=role, keys=(uid,), numel=512 * 512, out_rows=512, in_dim=512, importance=1.0,
        )

    u_attn_mid = _u("L4.attn", "attn", 4)
    u_la_mid = _u("L4.la", "linear_attn", 4)
    u_sh_mid = _u("L4.sh", "shared", 4)
    u_mlp_l0 = _u("L0.mlp", "mlp", 0)
    u_mlp_last = _u("L7.mlp", "mlp", 7)
    u_head = _u("lm_head", "lm_head", -1)
    u_pinned = _u("L4.mixer", "mixer", 4)

    # 1. FITQ 2.0-dev alloc="sensitivity": floorless fq0p5..8 for attn/linear_attn/shared/L0/L_last
    for u in (u_attn_mid, u_la_mid, u_sh_mid, u_mlp_l0, u_mlp_last):
        for is_moe in (True, False):
            al = automap._allowed_for_unit_20(u, is_moe=is_moe, prefer_speed=False, cap_level=0, n_layers=8, alloc="sensitivity")
            assert al[0] == "fq0p5" and al[-1] == "8"

    # --prefer-speed still caps MoE attn/linear_attn/shared at fq6 when cap_level == 0 (and opens to 8 at cap_level == 1)
    for u in (u_attn_mid, u_la_mid, u_sh_mid):
        al_sp0 = automap._allowed_for_unit_20(u, is_moe=True, prefer_speed=True, cap_level=0, n_layers=8, alloc="sensitivity")
        al_sp1 = automap._allowed_for_unit_20(u, is_moe=True, prefer_speed=True, cap_level=1, n_layers=8, alloc="sensitivity")
        assert al_sp0[0] == "fq0p5" and al_sp0[-1] == "fq6"
        assert al_sp1[0] == "fq0p5" and al_sp1[-1] == "8"

    # Pinned roles and explicit --role-widths remain strictly respected
    assert automap._allowed_for_unit_20(u_pinned, is_moe=True, prefer_speed=False, cap_level=0, n_layers=8, alloc="sensitivity") == ("8",)
    assert automap._allowed_for_unit_20(
        u_attn_mid, is_moe=True, prefer_speed=False, cap_level=0, n_layers=8, alloc="sensitivity", role_widths={"attn": ("fq4", "fq6")},
    ) == ("fq4", "fq6")
    assert automap._allowed_for_unit_20(u_head, is_moe=True, prefer_speed=False, cap_level=0, n_layers=8, alloc="sensitivity") == (
        "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8",
    )

    # 2. FITQ 2.0-dev alloc="fast": retains fq4 (MoE attn/la/shared), fq3p5 (Dense attn/la), and fq3p5 (L0/L_last)
    for u in (u_attn_mid, u_la_mid, u_sh_mid):
        al_fast_moe = automap._allowed_for_unit_20(u, is_moe=True, prefer_speed=False, cap_level=0, n_layers=8, alloc="fast")
        assert al_fast_moe[0] == "fq4"
    for u in (u_attn_mid, u_la_mid):
        al_fast_dense = automap._allowed_for_unit_20(u, is_moe=False, prefer_speed=False, cap_level=0, n_layers=8, alloc="fast")
        assert al_fast_dense[0] == "fq3p5"
    for u in (u_mlp_l0, u_mlp_last):
        al_fast_end = automap._allowed_for_unit_20(u, is_moe=False, prefer_speed=False, cap_level=0, n_layers=8, alloc="fast")
        assert al_fast_end[0] == "fq3p5"
    assert automap._allowed_for_unit_20(u_head, is_moe=True, prefer_speed=False, cap_level=0, n_layers=8, alloc="fast") == ("8",)

    # 3. FITQ 1.0 stays 100% frozen (still enforces t4 MoE floor, 3.5 dense attn floor, and ("t6", "8") head)
    assert automap._allowed_for_unit(u_attn_mid, is_moe=True, prefer_speed=False, cap_level=0, n_layers=8, alloc="sensitivity")[0] == "4"
    assert automap._allowed_for_unit(u_attn_mid, is_moe=False, prefer_speed=False, cap_level=0, n_layers=8, alloc="sensitivity")[0] == "3.5"
    assert automap._allowed_for_unit(u_head, is_moe=True, prefer_speed=False, cap_level=0, n_layers=8, alloc="sensitivity") == ("t6", "8")


def test_lm_head_multipoint_calibration_and_solver_selection(tmp_path: Path):
    """lm_head calibrates across {fq4..8} with/without kl_fq4, trades under --target-gb, stays plain8 under --bpw."""
    kl_p8_raw = 7.84e-5
    kl_p6_raw = 3.30e-4 / HEAD_FQ6_VS_PLAIN6_RATIO
    kl_fq4_raw = 6.00e-3

    # Measured 3-point curve
    c_meas = probe_math.calibrate_head_curve_point(
        kl_p6_raw, kl_p8_raw, head_ratio=HEAD_FQ6_VS_PLAIN6_RATIO, fmt="2.0-dev", kl_fq4=kl_fq4_raw,
    )
    assert tuple(c_meas.keys()) == ("fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8")
    assert c_meas["8"] == pytest.approx(kl_p8_raw * 0.5, rel=1e-6)
    assert c_meas["fq6"] == pytest.approx(3.30e-4 * 0.5, rel=1e-6)
    assert c_meas["fq4"] == pytest.approx(kl_fq4_raw * 0.5, rel=1e-6)
    assert c_meas["fq4"] > c_meas["fq4p5"] > c_meas["fq5"] > c_meas["fq5p5"] > c_meas["fq6"] > c_meas["8"]

    # Linear-in-WIDTH_MSE_20 interpolation check between fq6 and fq4
    wm = probe_math.width_mse_map("2.0-dev")
    t5 = (wm["fq5"] - wm["fq6"]) / (wm["fq4"] - wm["fq6"])
    assert c_meas["fq5"] == pytest.approx(c_meas["fq6"] + t5 * (c_meas["fq4"] - c_meas["fq6"]), rel=1e-5)

    # Absent kl_fq4 fallback extrapolates cleanly from fq6 via WIDTH_MSE_20
    c_ext = probe_math.calibrate_head_curve_point(
        kl_p6_raw, kl_p8_raw, head_ratio=HEAD_FQ6_VS_PLAIN6_RATIO, fmt="2.0-dev",
    )
    assert c_ext["fq6"] == c_meas["fq6"] and c_ext["8"] == c_meas["8"]
    assert c_ext["fq4"] == pytest.approx(c_ext["fq6"] * (wm["fq4"] / wm["fq6"]), rel=1e-5)
    assert c_ext["fq4"] > c_ext["fq4p5"] > c_ext["fq5"] > c_ext["fq5p5"] > c_ext["fq6"] > c_ext["8"]

    # Frozen 1.0 returns only {"t6", "8"}
    c10 = probe_math.calibrate_head_curve_point(
        3.30e-4 / HEAD_T6_VS_PLAIN6_RATIO, kl_p8_raw, head_ratio=HEAD_T6_VS_PLAIN6_RATIO, fmt="1.0", kl_fq4=kl_fq4_raw,
    )
    assert set(c10) == {"t6", "8"}

    # Planted-fault RED controls
    with pytest.raises(ValueError, match="kl_fq4"):
        probe_math.calibrate_head_curve_point(kl_p6_raw, kl_p8_raw, head_ratio=HEAD_FQ6_VS_PLAIN6_RATIO, fmt="2.0-dev", kl_fq4=-0.1)
    with pytest.raises(ValueError, match="kl_fq4"):
        probe_math.calibrate_head_curve_point(kl_p6_raw, kl_p8_raw, head_ratio=HEAD_FQ6_VS_PLAIN6_RATIO, fmt="2.0-dev", kl_fq4=float("nan"))

    # Solver selection: --target-gb trades lm_head down to fq4..fq6; --bpw keeps lm_head at plain8; --role-widths lm_head=fq4 works
    mdir = _make_dense_headers(tmp_path)
    info = automap.inspect_model(mdir, fmt="2.0-dev")
    sens_units = {u.uid: {w: float(wm[w]) * 10.0 for w in automap.WIDTH_ORDER_20} for u in info["units"]}
    sens_units["head"] = c_meas
    sdir = tmp_path / "sens_head"
    sdir.mkdir()
    (sdir / "sensitivity.json").write_text(
        json.dumps({"format": "fitq-sensitivity/1", "fitq_format": "2.0-dev", "units": sens_units}),
        encoding="utf-8",
    )

    # Under --bpw with sensitivity on 2.0-dev, lm_head prices consistently with --target-gb while trunk bpw stays exact;
    # alloc='fast' keeps lm_head at plain8.
    g_fast = automap.generate(mdir, bpw=2.0, fmt="2.0-dev", alloc="fast", allow_lowbit=True)
    assert g_fast["summary"]["head_width"] == "plain8"
    g_bpw = automap.generate(mdir, bpw=2.0, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True)
    assert g_bpw["summary"]["head_width"] in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6")
    assert abs(g_bpw["summary"]["predicted_bpw"] - 2.0) < 0.08

    # Under tight --target-gb, lm_head trades into fq4..fq6 consistently
    ref_2b_gb = g_fast["summary"]["gpu_weights_gb"]
    g_tight = automap.generate(
        mdir, target_gb=ref_2b_gb * 0.90, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True,
    )
    assert g_tight["summary"]["head_width"] in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6")

    # Explicit --role-widths lm_head=fq4 pins head_width='fq4' even under --bpw; lm_head=fq3 is refused
    g_pin4 = automap.generate(mdir, bpw=2.5, fmt="2.0-dev", role_widths=["lm_head=fq4"], allow_lowbit=True)
    assert g_pin4["summary"]["head_width"] == "fq4"
    with pytest.raises(automap.AutoMapError, match="lm_head only supports"):
        automap.generate(mdir, bpw=2.5, fmt="2.0-dev", role_widths=["lm_head=fq3"], allow_lowbit=True)


def test_dense_every_token_roles_coverage_dip_shrinkage_and_below_probe(tmp_path: Path):
    """apply_dense_dip_shrinkage and find_dense_units_below_probe cover attn, linear_attn, shared, mlp, L0, L_last."""
    assert automap._DENSE_EVERY_TOKEN_ROLES == frozenset({"mlp", "attn", "linear_attn", "shared"})

    mdir = _make_hybrid_moe_headers(tmp_path, n_layers=12, n_experts=8)
    info = automap.inspect_model(mdir, fmt="2.0-dev")
    wm = probe_math.width_mse_map("2.0-dev")

    # Build sensitivity table with an artificial 0.05x dip on L0 linear_attn, L7 attn, L11 shared (L_last)
    units_sens: dict[str, dict[str, float]] = {}
    dip_uids: set[str] = set()
    for u in info["units"]:
        scale = 1.0
        if (u.layer == 0 and u.role == "linear_attn") or (u.layer == 7 and u.role == "attn") or (u.layer == 11 and u.role == "shared"):
            scale = 0.05
            dip_uids.add(u.uid)
        units_sens[u.uid] = {w: round(scale * float(wm[w]), 10) for w in automap.WIDTH_ORDER_20}

    assert len(dip_uids) >= 3
    curves = {uid: dict(c) for uid, c in units_sens.items()}
    shrunk = automap.apply_dense_dip_shrinkage(curves, info["units"], fmt="2.0-dev")
    for uid in dip_uids:
        assert uid in shrunk, f"expected {uid} to be shrunk by apply_dense_dip_shrinkage"
        assert shrunk[uid]["ratio_after"] > shrunk[uid]["ratio_before"]
        assert curves[uid]["fq3"] > units_sens[uid]["fq3"]

    # find_dense_units_below_probe flags attn, linear_attn, shared, and mlp (L0/mid/L_last) when assigned < low_probe
    sdir = tmp_path / "sens_probe"
    sdir.mkdir()
    (sdir / "sensitivity.json").write_text(
        json.dumps({
            "format": "fitq-sensitivity/1",
            "fitq_format": "2.0-dev",
            "probe_pair": "fq1_fq2p5",
            "probe_points": probe_math.probe_points_for("fq1_fq2p5", fmt="2.0-dev"),
            "units": units_sens,
        }),
        encoding="utf-8",
    )
    groups = {}
    for u in info["units"]:
        w = "fq1p5" if u.role in ("attn", "linear_attn", "shared") else "fq0p5"
        for k in u.keys:
            groups[k] = w
    flagged = automap.find_dense_units_below_probe({"groups": groups}, info["units"], sdir, fmt="2.0-dev")
    flagged_roles = {f["role"] for f in flagged}
    flagged_layers = {f["layer"] for f in flagged}
    assert {"attn", "linear_attn", "shared"}.issubset(flagged_roles)
    assert 0 in flagged_layers and 11 in flagged_layers

    # Reusing a 1.0 sensitivity doc (t3_eq / t2p5_eq) under fmt="2.0-dev" still flags below-probe dense units
    # and patch_curve_with_measured_lowbit preserves upper widths instead of zeroing them out.
    sdir_10 = tmp_path / "sens_10_compat"
    sdir_10.mkdir()
    (sdir_10 / "sensitivity.json").write_text(
        json.dumps({
            "format": "fitq-sensitivity/1",
            "probe_pair": "t2p5_t5",
            "probe_points": probe_math.probe_points_for("t2p5_t5", fmt="1.0"),
            "units": {u.uid: {"2": 0.068, "3": 0.019, "4": 0.0045, "t5": 0.00115, "8": 0.0001} for u in info["units"]},
        }),
        encoding="utf-8",
    )
    flagged_compat = automap.find_dense_units_below_probe({"groups": groups}, info["units"], sdir_10, fmt="2.0-dev")
    assert len(flagged_compat) == len(flagged)
    patched_compat = probe_math.patch_curve_with_measured_lowbit(
        {"2": 0.068, "3": 0.019, "4": 0.0045, "t5": 0.00115, "8": 0.0001},
        "fq2", 0.25, "fq3", fmt="2.0-dev",
    )
    assert patched_compat["fq4"] == pytest.approx(0.0045, rel=1e-6)
    assert patched_compat["fq2"] == pytest.approx(0.25, rel=1e-6)
    assert patched_compat["fq1"] > patched_compat["fq2"] > patched_compat["fq3"] > patched_compat["fq4"] > 0.0


def test_protect_map_wins_below_4b_vs_tiny_exact():
    """protect.map_wins keeps non-tiny mapped <4b dense units while tiny bottlenecks still get tiny-exact."""
    class _StubCk:
        def __init__(self, shapes: dict[str, list[int]]):
            self.map = {f"{k}.weight": k for k in shapes}
            self._shapes = shapes

        def info(self, k: str) -> dict:
            base = k[:-len(".weight")] if k.endswith(".weight") else k
            return {"shape": self._shapes[base], "dtype": "BF16"}

    # file_bytes = 10 GB: tensor_frac=1e-4 => tiny < 1 MB; role_frac=1e-3 => tiny role < 10 MB
    shapes = {
        "L0.self_attn.q_proj": [4096, 2048],      # 16.8 MB BF16 (non-tiny)
        "L0.linear_attn.in_proj_a": [32, 2048],   # 131 KB BF16 (tiny bottleneck!)
        "L0.mlp.shared_expert.down_proj": [2048, 2048],  # 8.4 MB BF16 (non-tiny; role total 80 MB)
        "L0.mlp.experts.down_proj": [256, 2048, 512],    # expert (ignored by map_wins)
    }
    ck = _StubCk(shapes)
    prev_snap = codes.SNAPSHOT
    codes.set_snapshot("2.0-dev")
    try:
        c_fq2 = codes.CodeChoice("fq2", None, None, "generic", snapshot="2.0-dev", starts=2)
        c_fq4 = codes.CodeChoice("fq4", None, None, "generic", snapshot="2.0-dev", starts=2)
    finally:
        codes.set_snapshot(prev_snap)

    prot = Protect(
        mode="auto", tensor_frac=1e-4, role_frac=1e-3, small="exact", floor_bits=4,
        share_min=0.99, bulk_factor=10.0, floor_choice=c_fq4, file_bytes=10e9,
        role_bytes={"attn": 200e6, "linear_attn": 200e6, "shared": 80e6, "experts": 9e9},
        bulk_share=0.04,
    )
    width_choice = {
        "L0.self_attn.q_proj": c_fq2,
        "L0.linear_attn.in_proj_a": c_fq2,
        "L0.mlp.shared_expert.down_proj": c_fq2,
        "L0.mlp.experts.down_proj": c_fq2,
    }
    unit_roles = {
        "L0.self_attn.q_proj": "attn",
        "L0.linear_attn.in_proj_a": "linear_attn",
        "L0.mlp.shared_expert.down_proj": "shared",
        "L0.mlp.experts.down_proj": "experts",
    }
    below = prot.map_wins(width_choice, unit_roles, ck)
    assert set(below) == {"L0.self_attn.q_proj", "L0.mlp.shared_expert.down_proj"}
    assert "L0.linear_attn.in_proj_a" not in below
    assert prot.record()["map_below_floor"] == list(below)

    # decide(mapped=True): non-tiny mapped unit keeps fq2; tiny unit STILL promoted to exact; unmapped unit floored to fq4
    ch_attn, info_attn = prot.decide("attn", c_fq2, share=1.0, nbytes=4096 * 2048 * 2, numel=4096 * 2048, mapped=True)
    assert ch_attn is c_fq2 and info_attn is None
    ch_tiny, info_tiny = prot.decide("linear_attn", c_fq2, share=1.0, nbytes=32 * 2048 * 2, numel=32 * 2048, mapped=True)
    assert ch_tiny == "exact" and info_tiny is not None and info_tiny["protect_why"] == "tiny"
    ch_unmap, info_unmap = prot.decide("attn", c_fq2, share=1.0, nbytes=4096 * 2048 * 2, numel=4096 * 2048, mapped=False)
    assert ch_unmap is c_fq4 and info_unmap is not None and info_unmap["protect_why"] == "floor"


def test_driver_head_cli_parsing_fitq20():
    """driver parser & ends_choice accept --head fq4/fq4p5/fq5/fq5p5/fq6/plain8 on 2.0-dev and reject bad specs."""
    p = cli_args.parser()
    prev_snap = codes.SNAPSHOT
    try:
        codes.set_snapshot("2.0-dev")
        for h_val in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8"):
            a = p.parse_args(["--model", "/m", "--bits", "2", "--out", "/o", "--format", "2.0-dev", "--head", h_val])
            assert a.head == h_val
            ch = cli_args.ends_choice("head", a.head, a.kernel, starts=2)
            if h_val == "plain8":
                assert ch == "plain8"
            else:
                assert isinstance(ch, codes.CodeChoice) and ch.name == h_val and ch.starts == 2

        # Planted-fault RED: 2.0-dev head code refused under 1.0 snapshot; invalid head code refused at parse time
        codes.set_snapshot("1.0")
        with pytest.raises(SystemExit):
            cli_args.ends_choice("head", "fq4", "auto", starts=1)
    finally:
        codes.set_snapshot(prev_snap)
    with pytest.raises(SystemExit):
        p.parse_args(["--model", "/m", "--bits", "2", "--out", "/o", "--format", "2.0-dev", "--head", "notacode"])
