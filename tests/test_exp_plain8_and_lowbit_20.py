# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for FITQ 2.0-dev plain8 routed-expert unlocking and always-on full fq0p5..plain8 ladder."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch

from fitq import plan as fitq_plan
from fitq import quantize as fitq_quantize
from fitq.budget import automap
from fitq.budget.rules import WIDTH_BITS
from fitq.format import codes as fitq_codes


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_moe_model(model_dir: Path, *, n_layers: int = 4, n_experts: int = 16, D: int = 256, I: int = 128) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    V = 2048
    cfg = {
        "model_type": "mixtral",
        "architectures": ["MixtralForCausalLM"],
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_local_experts": n_experts,
        "num_experts_per_tok": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "vocab_size": V,
        "tie_word_embeddings": False,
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
        tensors[p + "block_sparse_moe.gate.weight"] = ([n_experts, D], "BF16")
        for e in range(n_experts):
            ep = f"{p}block_sparse_moe.experts.{e}."
            tensors[ep + "w1.weight"] = ([I, D], "BF16")
            tensors[ep + "w3.weight"] = ([I, D], "BF16")
            tensors[ep + "w2.weight"] = ([D, I], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_st_header(model_dir / "model.safetensors", tensors)
    return model_dir


def _make_moe_sens_20(sdir: Path, *, n_layers: int = 4, n_experts: int = 16) -> Path:
    sdir.mkdir(parents=True, exist_ok=True)
    units: dict[str, dict[str, float]] = {}
    layer_scales = [3.0, 2.0, 1.5, 1.0][:n_layers]
    for l in range(n_layers):
        sc = layer_scales[l]
        for grp, mult in (("attn_qkv", 0.5), ("attn_o", 0.5), ("ex_gate_up", 1.2), ("ex_down", 1.8)):
            units[f"L{l}.{grp}"] = {
                w: sc * mult * float(automap.WIDTH_MSE_20[w])
                for w in automap.WIDTH_ORDER_20
            }
    units["head"] = {"fq6": 0.004, "8": 0.0005}
    route_counts = {
        "code": {str(l): [1500, 1200, 900, 600] + [10] * (n_experts - 4) for l in range(n_layers)},
        "prose": {str(l): [800, 600, 400, 200] + [5] * (n_experts - 4) for l in range(n_layers)},
    }
    (sdir / "sensitivity.json").write_text(
        json.dumps({"fitq_format": "2.0-dev", "units": units, "route_counts": route_counts}),
        encoding="utf-8",
    )
    return sdir


def _make_moe_sens_10(sdir: Path, *, n_layers: int = 4, n_experts: int = 16) -> Path:
    sdir.mkdir(parents=True, exist_ok=True)
    units: dict[str, dict[str, float]] = {}
    layer_scales = [3.0, 2.0, 1.5, 1.0][:n_layers]
    for l in range(n_layers):
        sc = layer_scales[l]
        for grp, mult in (("attn_qkv", 0.5), ("attn_o", 0.5), ("ex_gate_up", 1.2), ("ex_down", 1.8)):
            units[f"L{l}.{grp}"] = {
                w: sc * mult * float(automap.WIDTH_MSE[w])
                for w in automap.WIDTH_ORDER
            }
    units["head"] = {"t6": 0.004, "8": 0.0005}
    route_counts = {
        "code": {str(l): [1500, 1200, 900, 600] + [10] * (n_experts - 4) for l in range(n_layers)},
        "prose": {str(l): [800, 600, 400, 200] + [5] * (n_experts - 4) for l in range(n_layers)},
    }
    (sdir / "sensitivity.json").write_text(
        json.dumps({"units": units, "route_counts": route_counts}),
        encoding="utf-8",
    )
    return sdir


def test_fitq20_plain8_unlocked_for_routed_experts_high_bpw(tmp_path: Path):
    """FITQ 2.0-dev global allocator unlocks plain8 ('8') on routed experts at 6.50 and 7.00 bpw and hits exact bytes."""
    assert "8" in automap._PEREXPERT_CAND_WIDTHS_20
    role_mse_20 = automap._load_expert_role_mses("2.0-dev")
    for kind in ("gate_up", "down"):
        assert "8" in role_mse_20[kind]
        assert role_mse_20[kind]["fq6"] > role_mse_20[kind]["8"] > 0.0

    mdir = _make_moe_model(tmp_path / "moe20")
    sdir = _make_moe_sens_20(tmp_path / "sens20")

    for target_bpw in (6.50, 7.00):
        res = automap.generate(
            mdir,
            bpw=target_bpw,
            alloc="sensitivity",
            sensitivity_dir=sdir,
            per_expert=True,
            fmt="2.0-dev",
            depth_rebalance_beta=0.0,
        )
        s = res["summary"]
        groups = res["width_map"]["groups"]
        assert s["solver"] == "global_per_expert_dp"
        assert s["per_expert"] is True
        # Must reach near the target bpw (not capped at ~6.0 bpw!) and never exceed target_solve_bytes
        assert target_bpw - 0.08 <= s["predicted_bpw"] <= target_bpw + 1e-4, (target_bpw, s["predicted_bpw"])

        exp_widths = [w for k, w in groups.items() if ".experts." in k]
        assert "8" in exp_widths, f"expected plain8 ('8') experts at {target_bpw} bpw, got {set(exp_widths)}"
        assert any(w != "8" for w in exp_widths), f"expected real mix with fq* at {target_bpw} bpw, got {set(exp_widths)}"
        assert "fq6" in exp_widths or "fq5p5" in exp_widths, f"expected fq6/fq5p5 alongside plain8, got {set(exp_widths)}"

        # Hot expert 0 gets >= cold expert 15 on every layer
        for l in range(4):
            w_hot = groups.get(f"model.layers.{l}.block_sparse_moe.experts.0.down",
                               groups.get(f"model.layers.{l}.block_sparse_moe.experts.down"))
            w_cold = groups.get(f"model.layers.{l}.block_sparse_moe.experts.15.down",
                                groups.get(f"model.layers.{l}.block_sparse_moe.experts.down"))
            assert automap.WIDTH_BITS_20[w_hot] >= automap.WIDTH_BITS_20[w_cold]

        # Strict target_gb conservation (<= +0 B)
        cap_gb = s["predicted_gb"]
        strict = automap.generate(
            mdir,
            target_gb=cap_gb,
            alloc="sensitivity",
            sensitivity_dir=sdir,
            per_expert=True,
            fmt="2.0-dev",
            depth_rebalance_beta=0.0,
        )
        assert strict["summary"]["predicted_gb"] <= cap_gb + 1e-9


def test_fitq20_full_ladder_always_unlocked_ignores_allow_lowbit_false(tmp_path: Path):
    """FITQ 2.0-dev never silently clamps cold experts at >= fq3 even when allow_lowbit=False is passed."""
    mdir = _make_moe_model(tmp_path / "moe20_lb")
    sdir = _make_moe_sens_20(tmp_path / "sens20_lb")

    r_true = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
    )
    r_false = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=False, fmt="2.0-dev", depth_rebalance_beta=0.0,
    )
    assert r_false["width_map"] == r_true["width_map"]
    assert r_false["summary"]["predicted_bpw"] == r_true["summary"]["predicted_bpw"]
    assert r_false["summary"]["needs_lowbit"] is False
    exp_bits = [automap.WIDTH_BITS_20[w] for k, w in r_false["width_map"]["groups"].items() if ".experts." in k]
    assert min(exp_bits) < 3.0, f"expected cold experts < fq3 at 3.20 bpw on 2.0-dev, got min={min(exp_bits)}"

    # Unlocking plain8 in candidate pool at 3.20 bpw must not regress proxy damage vs capping experts at <= fq6
    r_cap6 = automap.generate(
        mdir, bpw=3.20, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="2.0-dev", depth_rebalance_beta=0.0,
        role_widths={"experts": tuple(w for w in automap._PEREXPERT_CAND_WIDTHS_20 if w != "8")},
    )
    assert r_true["summary"]["predicted_damage_proxy"] <= r_cap6["summary"]["predicted_damage_proxy"] + 1e-6

    # fitq plan (default 2.0-dev, no --allow-lowbit) must also unlock < fq3 cold experts identically
    p_args = fitq_plan.parser().parse_args([
        "--model", str(mdir), "--bpw", "3.20", "--sensitivity", str(sdir), "--depth-rebalance-beta", "0.0",
    ])
    p_res = fitq_plan.compute_plan(mdir, fitq_plan.parse_targeting_options(p_args))
    assert p_res["width_map"] == r_true["width_map"]
    assert p_res["summary"]["needs_lowbit"] is False


def test_fitq10_frozen_enforces_allow_lowbit_and_max_bits_6(tmp_path: Path):
    """Frozen FITQ 1.0 keeps max_bits=6.0 for per-expert maps and strictly enforces allow_lowbit=False (>= 3.0)."""
    assert "8" not in automap._PEREXPERT_CAND_WIDTHS

    mdir = _make_moe_model(tmp_path / "moe10")
    sdir = _make_moe_sens_10(tmp_path / "sens10")

    # 1. allow_lowbit=False strictly clamps >= 3.0 bpw on FITQ 1.0
    r10_nolb = automap.generate(
        mdir, bpw=3.40, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=False, fmt="1.0", depth_rebalance_beta=0.0,
    )
    for k, w in r10_nolb["width_map"]["groups"].items():
        if ".experts." in k:
            assert WIDTH_BITS[w] >= 3.0 - 1e-9, f"FITQ 1.0 leaked {w} < 3.0 under allow_lowbit=False"

    # 2. FITQ 1.0 per-expert allocator still respects max_bits=6.0 (never assigns plain8 to routed experts)
    r10_hi = automap.generate(
        mdir, bpw=6.50, alloc="sensitivity", sensitivity_dir=sdir,
        per_expert=True, allow_lowbit=True, fmt="1.0", depth_rebalance_beta=0.0,
    )
    for k, w in r10_hi["width_map"]["groups"].items():
        if ".experts." in k:
            assert WIDTH_BITS[w] <= 6.0 + 1e-9, f"FITQ 1.0 unexpectedly unlocked {w} > 6.0 on {k}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for mixed fq6+plain8 GPU round_experts test")
def test_mixed_fq6_plain8_experts_gpu_convert_verify_eval(tmp_path: Path):
    """End-to-end GPU convert + verify + eval with mixed fq6 + plain8 + fq2 experts in the SAME layer (no --allow-lowbit)."""
    from fitq.convert import driver as fitq_driver
    from fitq.eval import evaluate_checkpoint
    from fitq.format.container import HxFile
    from fitq.verify import verify_target
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    mdir = _make_tiny_qwen35_moe_dir(tmp_path / "tiny_q35_moe", D=64, V=128, E=4)
    cdir = _make_calib_dir(tmp_path / "calib", n_rows=4, seq_len=16, vocab=128)
    out_dir = tmp_path / "out_mixed"
    work_dir = tmp_path / "work_mixed"

    # Per-expert width map mixing plain8 ('8'), fq6, fq4, and fq2 within the SAME layer & kind!
    groups: dict[str, str] = {}
    exp_pattern = ["8", "fq6", "fq4", "fq2"]
    for l in range(2):
        pfx = f"model.language_model.layers.{l}.mlp.experts"
        for e, w in enumerate(exp_pattern):
            groups[f"{pfx}.{e}.gate_up"] = w
            groups[f"{pfx}.{e}.down"] = exp_pattern[(e + 1) % len(exp_pattern)]
    wm_path = tmp_path / "mixed_fq6_plain8_map.json"
    wm_path.write_text(json.dumps({"format": "qf-widthmap/1", "groups": groups}, indent=2), encoding="utf-8")

    # Intentionally omit --allow-lowbit to prove 2.0-dev convert never refuses < 3.0 bpw experts!
    argv = [
        "--model", str(mdir),
        "--text", str(cdir),
        "--coverage", "none",
        "--rounding", "onesided",
        "--bits", "4",
        "--format", "2.0-dev",
        "--starts", "1",
        "--width-map", str(wm_path),
        "--allow-split-groups",
        "--out", str(out_dir),
        "--work", str(work_dir),
        "--device", "cuda",
        "--calib-bs", "2",
        "--quality-rows", "0",
        "--write-procs", "1",
        "--threads", "2",
        "--protect", "off",
    ]
    prev_snap = fitq_codes.SNAPSHOT
    try:
        fitq_driver.main(argv)
    finally:
        fitq_codes.set_snapshot(prev_snap)

    ckpt_path = out_dir / "model.fitq"
    assert ckpt_path.is_file()

    # Verify container records have real mix of plain8 + packed fq6/fq4/fq2 with FP32 scales
    with HxFile(ckpt_path) as hx:
        seen_kinds: set[str] = set()
        seen_codes: set[str] = set()
        for e, w in enumerate(exp_pattern):
            tn_gu = f"model.language_model.layers.0.mlp.experts.{e}.gate_up"
            ent = hx.entry(tn_gu)
            seen_kinds.add(ent["kind"])
            assert ent["parts"]["s_row"][1] == 4 * int(ent["shape"][0]), f"{tn_gu}: expected 4B/row fp32 s_row, got {ent['parts']['s_row']}"
            assert hx._s_row(tn_gu).dtype == torch.float32, f"{tn_gu}: expected fp32 s_row tensor"
            if w == "8":
                assert ent["kind"] == "plain8"
            else:
                assert ent["kind"] == "packed"
                assert ent["code"] == w
                seen_codes.add(ent["code"])
            wt = hx.weight(tn_gu)
            assert torch.isfinite(wt).all(), f"{tn_gu}: non-finite decoded weights"
        assert seen_kinds == {"plain8", "packed"}
        assert seen_codes == {"fq6", "fq4", "fq2"}

    # Full fitq verify must pass
    v_res = verify_target(out_dir)
    assert v_res["ok"] is True, v_res

    # Full fitq eval under served A8 (block=128) must pass with finite KL & PPL
    ev = evaluate_checkpoint(
        mdir,
        out_dir,
        [str(cdir)],
        rows=4,
        seq_len=16,
        device="cuda",
        activation="a8",
        batch_size=2,
        teacher_noise=False,
        quiet=True,
    )
    kl_a8 = float(ev["metrics"]["kl_mean"])
    ppl_a8 = float(ev["metrics"]["ppl_quant"])
    assert torch.isfinite(torch.tensor(kl_a8)) and kl_a8 >= 0.0, ev
    assert torch.isfinite(torch.tensor(ppl_a8)) and ppl_a8 > 0.0, ev
