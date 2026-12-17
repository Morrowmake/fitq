# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for FITQ 2.0-dev budget-matched probe brackets, dense dip shrinkage, and low-bit cliff verification."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from fitq import plan as plan_mod, quantize as quant_mod
from fitq.budget import auto_sensitivity, automap, probe_math


def _make_stub_dense_headers(root: Path, *, n_layers: int = 6, hidden: int = 256, inter: int = 512, vocab: int = 1024) -> Path:
    mdir = root / "stub_dense"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hdr = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, 0]},
        "model.norm.weight": {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]},
        "lm_head.weight": {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, 0]},
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        hdr[f"{p}input_layernorm.weight"] = {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]}
        hdr[f"{p}post_attention_layernorm.weight"] = {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.q_proj.weight"] = {"dtype": "BF16", "shape": [hidden, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.k_proj.weight"] = {"dtype": "BF16", "shape": [hidden // 2, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.v_proj.weight"] = {"dtype": "BF16", "shape": [hidden // 2, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.o_proj.weight"] = {"dtype": "BF16", "shape": [hidden, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.gate_proj.weight"] = {"dtype": "BF16", "shape": [inter, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.up_proj.weight"] = {"dtype": "BF16", "shape": [inter, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.down_proj.weight"] = {"dtype": "BF16", "shape": [hidden, inter], "data_offsets": [0, 0]}
    hb = json.dumps(hdr).encode("utf-8")
    (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb)
    return mdir


def _make_real_tiny_dense_model(root: Path, *, n_layers: int = 4, hidden: int = 64, inter: int = 128, vocab: int = 128) -> Path:
    from safetensors.torch import save_file

    mdir = root / "real_tiny_dense"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    g = torch.Generator().manual_seed(42)
    scale = 0.08
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((vocab, hidden), generator=g) * scale,
        "model.norm.weight": torch.ones(hidden),
        "lm_head.weight": torch.randn((vocab, hidden), generator=g) * scale,
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[f"{p}input_layernorm.weight"] = torch.ones(hidden)
        tensors[f"{p}post_attention_layernorm.weight"] = torch.ones(hidden)
        tensors[f"{p}self_attn.q_proj.weight"] = torch.randn((hidden, hidden), generator=g) * scale
        tensors[f"{p}self_attn.k_proj.weight"] = torch.randn((hidden // 2, hidden), generator=g) * scale
        tensors[f"{p}self_attn.v_proj.weight"] = torch.randn((hidden // 2, hidden), generator=g) * scale
        tensors[f"{p}self_attn.o_proj.weight"] = torch.randn((hidden, hidden), generator=g) * scale
        # Make L2 MLP down_proj high-magnitude so low-bit quantization has strong real KL signal
        m_scale = scale * (3.0 if l == 2 else 1.0)
        tensors[f"{p}mlp.gate_proj.weight"] = torch.randn((inter, hidden), generator=g) * scale
        tensors[f"{p}mlp.up_proj.weight"] = torch.randn((inter, hidden), generator=g) * scale
        tensors[f"{p}mlp.down_proj.weight"] = torch.randn((hidden, inter), generator=g) * m_scale
    save_file(tensors, str(mdir / "model.safetensors"))
    return mdir


def _make_calib(root: Path, *, rows: int = 4, seq_len: int = 32, vocab: int = 128) -> Path:
    cdir = root / "calib"
    cdir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(1, vocab, (rows, seq_len), generator=g, dtype=torch.int64)
    torch.save(ids, cdir / "tokens.pt")
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "rows": rows,
        "base_rows": rows,
        "seq_len": seq_len,
        "row_domains": ["code", "stem", "chat", "code"][:rows],
    }), encoding="utf-8")
    return cdir


def test_budget_matched_probe_brackets_and_role_resolution():
    # 1. Exact bracket mapping on 2.0-dev
    assert probe_math.select_probe_pair_for_budget(5.0, fmt="2.0-dev") == "fq3_fq5"
    assert probe_math.select_probe_pair_for_budget(3.75, fmt="2.0-dev") == "fq3_fq5"
    assert probe_math.select_probe_pair_for_budget(3.50, fmt="2.0-dev") == "fq2_fq4"
    assert probe_math.select_probe_pair_for_budget(3.20, fmt="2.0-dev") == "fq2_fq4"
    assert probe_math.select_probe_pair_for_budget(2.50, fmt="2.0-dev") == "fq2_fq4"
    assert probe_math.select_probe_pair_for_budget(2.00, fmt="2.0-dev") == "fq1_fq2p5"
    assert probe_math.select_probe_pair_for_budget(1.51, fmt="2.0-dev") == "fq1_fq2p5"
    assert probe_math.select_probe_pair_for_budget(1.50, fmt="2.0-dev") == "fq0p5_fq1p75"
    assert probe_math.select_probe_pair_for_budget(1.00, fmt="2.0-dev") == "fq0p5_fq1p75"

    # 2. FITQ 1.0 stays 100% locked to t2p5_t5 regardless of bpw
    for b in (2.0, 3.2, 4.0, 5.0):
        assert probe_math.select_probe_pair_for_budget(b, fmt="1.0") == "t2p5_t5"

    # 3. Exact per-role (lo, hi) specs for all 4 brackets
    expected = {
        "fq3_fq5": {
            "experts": ("fq3_eq", "fq5_eq"),
            "mlp": ("fq2p5_eq", "fq5_eq"),
            "attn": ("fq4_eq", "fq6_eq"),
            "linear_attn": ("fq4_eq", "fq6_eq"),
            "shared": ("fq4_eq", "fq6_eq"),
        },
        "fq2_fq4": {
            "experts": ("fq2_eq", "fq4_eq"),
            "mlp": ("fq2_eq", "fq4_eq"),
            "attn": ("fq3_eq", "fq5_eq"),
            "linear_attn": ("fq3_eq", "fq5_eq"),
            "shared": ("fq3_eq", "fq5_eq"),
        },
        "fq1_fq2p5": {
            "experts": ("fq1_eq", "fq2p5_eq"),
            "mlp": ("fq0p75_eq", "fq3_eq"),
            "attn": ("fq2_eq", "fq5_eq"),
            "linear_attn": ("fq2_eq", "fq5_eq"),
            "shared": ("fq2_eq", "fq5_eq"),
        },
        "fq0p5_fq1p75": {
            "experts": ("fq0p5_eq", "fq1p75_eq"),
            "mlp": ("fq0p75_eq", "fq2_eq"),
            "attn": ("fq2p5_eq", "fq4_eq"),
            "linear_attn": ("fq2p5_eq", "fq4_eq"),
            "shared": ("fq2p5_eq", "fq4_eq"),
        },
    }
    for pair_name, by_role in expected.items():
        for role, (want_lo, want_hi) in by_role.items():
            got_lo = probe_math._probe_spec_for_unit(role, "lo", pair_name, fmt="2.0-dev")[0]
            got_hi = probe_math._probe_spec_for_unit(role, "hi", pair_name, fmt="2.0-dev")[0]
            assert (got_lo, got_hi) == (want_lo, want_hi), f"{pair_name}/{role}: {(got_lo, got_hi)} != {(want_lo, want_hi)}"

    # 4. Calibrated stand-in MSEs match codes_fitq20.json tightly across all low-bit & high-bit specs
    w_mse_20 = probe_math.width_mse_map("2.0-dev")
    g = torch.Generator().manual_seed(123)
    x = torch.randn((128, 2048), generator=g, dtype=torch.float32)
    x_std = x.std(dim=-1, unbiased=False, keepdim=True)
    norm_sq = float(x.pow(2).sum(dtype=torch.float64).item())
    for w_key in ("fq0p5", "fq0p75", "fq1", "fq1p75", "fq2", "fq2p5", "fq3", "fq4", "fq5", "fq6"):
        _sn, qm, cs = probe_math.standin_spec_for_width(w_key, fmt="2.0-dev")
        s = (cs * x_std / qm).half().float().clamp_min(1e-30)
        q = (x / s).round().clamp(-qm, qm) * s
        realized = float((q - x).pow(2).sum(dtype=torch.float64).item()) / norm_sq
        target = w_mse_20[w_key]
        assert abs(realized - target) / target < 0.03, f"{w_key}: realized={realized:.6f} vs target={target:.6f}"

    # 5. Planted-fault RED: unknown format or 2.0-dev pair on 1.0 refused
    with pytest.raises(ValueError, match="unsupported FITQ format"):
        probe_math.select_probe_pair_for_budget(3.0, fmt="9.9")
    with pytest.raises(ValueError, match="unknown probe_pair"):
        probe_math._probe_spec_for_unit("mlp", "lo", "fq1_fq2p5", fmt="1.0")


def test_quantize_auto_selects_budget_probe_pair_on_20_dev_and_preserves_10(tmp_path: Path):
    mdir = _make_stub_dense_headers(tmp_path, n_layers=4)
    cdir = _make_calib(tmp_path)

    def _plan_for(*extra: str) -> dict:
        args = quant_mod.parser().parse_args([
            "--model", str(mdir), "--text", str(cdir),
            "--out", str(tmp_path / "out"), "--device", "cpu", "--allow-lowbit", "--dry-run", *extra,
        ])
        return quant_mod.build_plan(args)

    # 2.0-dev auto-selection by bpw (under --sensitivity-method legacy, threads --probe-pair to auto_sensitivity)
    for bpw_s, want_pair in (("1.0", "fq0p5_fq1p75"), ("2.0", "fq1_fq2p5"), ("3.2", "fq2_fq4"), ("4.5", "fq3_fq5")):
        p = _plan_for("--format", "2.0-dev", "--quality", "max", "--sensitivity-method", "legacy", "--bpw", bpw_s)
        assert p["probe_pair"] == want_pair
        sens_argv = next(s for s in p["stages"] if s["name"] == "sensitivity")["argv"]
        assert sens_argv[sens_argv.index("--probe-pair") + 1] == want_pair

    # Explicit --probe-pair overrides auto-selection on 2.0-dev (even explicit t2p5_t5)
    p_ovr = _plan_for("--format", "2.0-dev", "--quality", "max", "--sensitivity-method", "legacy", "--bpw", "2.0", "--probe-pair", "t2p5_t5")
    assert p_ovr["probe_pair"] == "t2p5_t5"
    sens_ovr = next(s for s in p_ovr["stages"] if s["name"] == "sensitivity")["argv"]
    assert sens_ovr[sens_ovr.index("--probe-pair") + 1] == "t2p5_t5"

    # 1.0 stays on t2p5_t5 across all budgets and refuses 2.0-dev pairs
    p_10 = _plan_for("--format", "1.0", "--bpw", "3.2")
    assert p_10["probe_pair"] == "t2p5_t5"
    with pytest.raises(quant_mod.QuantizeError, match="--probe-pair"):
        _plan_for("--format", "1.0", "--bpw", "3.2", "--probe-pair", "fq1_fq2p5")


def test_dense_dip_shrinkage_protects_noisy_single_layer_dip(tmp_path: Path):
    mdir = _make_stub_dense_headers(tmp_path, n_layers=6)
    info = automap.inspect_model(mdir, fmt="2.0-dev")
    w_mse = automap.WIDTH_MSE_20

    # Build a clean sensitivity doc where every layer has uniform sensitivity 1.0,
    # EXCEPT L2.mlp.down_proj has a 20x noisy downward probe dip (0.05x) and L4 has a mild 0.5x dip.
    units_doc = {}
    for u in info["units"]:
        mult = 0.05 if u.uid == "L2.mlp.down_proj" else (0.50 if u.uid == "L4.mlp.down_proj" else 1.0)
        units_doc[u.uid] = {w: round(mult * w_mse[w], 10) for w in automap.WIDTH_ORDER_20}
    sdir = tmp_path / "sens_dip"
    sdir.mkdir()
    (sdir / "sensitivity.json").write_text(json.dumps({
        "format": "fitq-sensitivity/1",
        "fitq_format": "2.0-dev",
        "probe_pair": "fq1_fq2p5",
        "probe_points": probe_math.probe_points_for("fq1_fq2p5", fmt="2.0-dev"),
        "units": units_doc,
    }), encoding="utf-8")

    curves = automap._load_sensitivity_costs(sdir, info["units"], fmt="2.0-dev")
    l2_before = curves["L2.mlp.down_proj"]["fq3"]
    l4_before = curves["L4.mlp.down_proj"]["fq3"]
    l3_before = curves["L3.mlp.down_proj"]["fq3"]

    shrunk = automap.apply_dense_dip_shrinkage(curves, info["units"], fmt="2.0-dev")
    assert "L2.mlp.down_proj" in shrunk
    assert "L4.mlp.down_proj" not in shrunk
    assert "L3.mlp.down_proj" not in shrunk
    # 0.80 * 0.05 + 0.20 * 1.0 = 0.24x of neighbor median
    assert abs(curves["L2.mlp.down_proj"]["fq3"] / l3_before - 0.24) < 1e-4
    assert curves["L2.mlp.down_proj"]["fq3"] > l2_before * 4.0
    assert curves["L4.mlp.down_proj"]["fq3"] == l4_before
    assert curves["L3.mlp.down_proj"]["fq3"] == l3_before

    # Verify automap.generate applies it automatically and raises L2's width strictly above an un-shrunk control
    gen_shrunk = automap.generate(mdir, bpw=3.0, alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True, fmt="2.0-dev")
    assert "L2.mlp.down_proj" in gen_shrunk["summary"]["dense_dip_shrunk_units"]
    l2_w_shrunk = gen_shrunk["width_map"]["groups"]["model.layers.2.mlp.down_proj"]
    # Compare against un-shrunk control (blend=0)
    orig_apply = automap.apply_dense_dip_shrinkage
    automap.apply_dense_dip_shrinkage = lambda *a, **k: {}  # type: ignore[assignment]
    try:
        gen_raw = automap.generate(mdir, bpw=3.0, alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True, fmt="2.0-dev")
    finally:
        automap.apply_dense_dip_shrinkage = orig_apply  # type: ignore[assignment]
    l2_w_raw = gen_raw["width_map"]["groups"]["model.layers.2.mlp.down_proj"]
    assert automap.WIDTH_BITS_20[l2_w_shrunk] > automap.WIDTH_BITS_20[l2_w_raw], (l2_w_shrunk, l2_w_raw)
    assert automap.WIDTH_BITS_20[l2_w_shrunk] >= 1.5

    # At ultra-low 1.0 bpw (floorless 2.0-dev), L2.mlp.down_proj (< 0.75) and attn (< 2.0) are flagged below fq1_fq2p5
    gen_low = automap.generate(mdir, bpw=1.0, alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True, fmt="2.0-dev")
    flagged_low = automap.find_dense_units_below_probe(gen_low["width_map"], info["units"], sdir, fmt="2.0-dev")
    assert any(fl["uid"] == "L2.mlp.down_proj" for fl in flagged_low)
    assert any(fl["role"] == "attn" for fl in flagged_low)


def test_patch_curve_and_real_verify_lowbit_dense_cliff(tmp_path: Path):
    # 1. Pure-math curve patching catches nonlinear cliff cleanly and keeps monotonicity
    w_mse = probe_math.width_mse_map("2.0-dev")
    base_curve = {w: round(1.0 * w_mse[w], 10) for w in automap.WIDTH_ORDER_20}
    patched = probe_math.patch_curve_with_measured_lowbit(base_curve, "fq1", measured_kl=5.0, low_probe_width="fq2", fmt="2.0-dev")
    assert patched["fq1"] == 5.0
    assert patched["fq2"] == base_curve["fq2"]
    assert patched["fq4"] == base_curve["fq4"]
    assert patched["fq0p5"] > patched["fq0p75"] > patched["fq1"] > patched["fq1p5"] > patched["fq2"] > patched["fq4"]

    # 2. End-to-end real dense model: plant a low-sensitivity curve on L2.mlp.down_proj with probe_pair=fq2_fq4
    # so automap assigns L2.mlp.down_proj < 2.0 bpw; find_dense_units_below_probe flags it;
    # verify_lowbit_dense_units measures its real KL on CPU and patches sensitivity.json!
    mdir = _make_real_tiny_dense_model(tmp_path, n_layers=4)
    cdir = _make_calib(tmp_path, rows=4, seq_len=32, vocab=128)
    info = automap.inspect_model(mdir, fmt="2.0-dev")

    units_doc = {}
    for u in info["units"]:
        # Give L2.mlp.down_proj artificially tiny extrapolated KL (simulating a missed SwiGLU cliff)
        mult = 0.0005 if u.uid == "L2.mlp.down_proj" else 1.0
        units_doc[u.uid] = {w: round(mult * w_mse[w], 10) for w in automap.WIDTH_ORDER_20}
    sdir = tmp_path / "sens_cliff"
    sdir.mkdir()
    (sdir / "sensitivity.json").write_text(json.dumps({
        "format": "fitq-sensitivity/1",
        "fitq_format": "2.0-dev",
        "sensitivity_mode": "2pt-fp32",
        "probe_pair": "fq2_fq4",
        "probe_points": probe_math.probe_points_for("fq2_fq4", fmt="2.0-dev"),
        "rows": 4,
        "seq_len": 32,
        "seed": 0,
        "domains": ["code", "stem", "chat"],
        "units": units_doc,
    }), encoding="utf-8")

    gen0 = automap.generate(mdir, bpw=2.5, alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True, fmt="2.0-dev")
    flagged = automap.find_dense_units_below_probe(gen0["width_map"], info["units"], sdir, fmt="2.0-dev")
    assert any(fl["uid"] == "L2.mlp.down_proj" for fl in flagged), f"expected L2.mlp.down_proj flagged, got {flagged}"

    targets = [(str(fl["uid"]), str(fl["width"])) for fl in flagged]
    res_v = auto_sensitivity.verify_lowbit_dense_units(
        mdir, cdir, sdir, targets, device="cpu", fitq_fmt="2.0-dev",
    )
    assert "L2.mlp.down_proj" in res_v["verified"]
    rec_l2 = next(iter(res_v["verified"]["L2.mlp.down_proj"].values()))
    assert rec_l2["measured_kl"] > 0.0
    assert rec_l2["measured_kl"] > rec_l2["predicted_kl"]

    # Re-solve after verification: flagged pair is now verified and no longer triggers re-measurement
    gen1 = automap.generate(mdir, bpw=2.5, alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True, fmt="2.0-dev")
    w0 = gen0["width_map"]["groups"]["model.layers.2.mlp.down_proj"]
    w1 = gen1["width_map"]["groups"]["model.layers.2.mlp.down_proj"]
    assert automap.WIDTH_BITS_20[w1] >= automap.WIDTH_BITS_20[w0]
    flagged_after = automap.find_dense_units_below_probe(gen0["width_map"], info["units"], sdir, fmt="2.0-dev")
    assert not any(fl["uid"] == "L2.mlp.down_proj" and fl["width"] == w0 for fl in flagged_after)

    # Planted-fault RED: unknown unit or invalid width refused loudly
    with pytest.raises(auto_sensitivity.AutoSensitivityError, match="unknown unit"):
        auto_sensitivity.verify_lowbit_dense_units(mdir, cdir, sdir, [("L99.mlp.down_proj", "fq1")], device="cpu", fitq_fmt="2.0-dev")
    with pytest.raises(ValueError, match="no 2.0-dev stand-in"):
        auto_sensitivity.verify_lowbit_dense_units(mdir, cdir, sdir, [("L2.mlp.down_proj", "fq99")], device="cpu", fitq_fmt="2.0-dev")
