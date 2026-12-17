# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for the locked FITQ 2.0-dev defaults & polish changes:
  1. Default all-128x128 rotation on FITQ 2.0-dev (with wide opt-in escape hatches & FITQ 1.0 untouched).
  2. Looped-architecture auto-guard in --sensitivity-method auto (falls back to legacy 2pt-fp32; explicit fisher overrides).
  3. --preset fast dense trunk fq4p5 exclusion + high-expert-count MoE ETA calibration across 1/2/4/8 GPUs.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from fitq import cli_ux
from fitq import quantize as fq_quantize
from fitq.budget import automap, fisher_stage
from fitq.convert import settings as fq_settings
from fitq.convert.cli_args import (
    DEFAULTS,
    FIXED,
    apply_model_recipe,
    effective_rot_in_max,
    parser as conv_parser,
    recipe_of,
)
from fitq.format.codes import CodeChoice, default_code
from fitq.format.hadamard import (
    DEFAULT_ROT_IN_MAX_20,
    DEFAULT_SHARDED_ROT_IN_MAX,
    Rotations,
    resolve_rot_in_max,
    validate_rot_in_max,
)


def _write_header_safetensors(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {}
    off = 0
    for k, (sh, dt) in tensors.items():
        n = 1
        for d in sh:
            n *= d
        nb = n * (2 if dt in ("BF16", "F16") else 4)
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + nb]}
        off += nb
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_prebuilt_calib(cdir: Path) -> Path:
    cdir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.zeros((4, 32), dtype=torch.long), cdir / "tokens.pt")
    (cdir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 32}), encoding="utf-8")
    return cdir


def _make_stub_dense(mdir: Path, *, n_layers: int = 4, D: int = 128, I: int = 256, V: int = 512) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "vocab_size": V,
        "tie_word_embeddings": False,
    }), encoding="utf-8")
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([D, I], "BF16")
    _write_header_safetensors(mdir / "model.safetensors", tensors)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def _make_stub_moe(mdir: Path, *, n_layers: int = 4, n_experts: int = 16, loop: bool = False) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    D, I, V = 64, 32, 128
    if loop:
        cfg = {
            "model_type": "inkling2_loop",
            "text_config": {
                "model_type": "inkling2_loop_text",
                "num_hidden_layers": n_layers,
                "hidden_size": D,
                "intermediate_size": I,
                "moe_intermediate_size": I,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": D // 4,
                "num_experts": n_experts,
                "num_experts_per_tok": 4,
                "vocab_size": V,
                "tie_word_embeddings": False,
                "loop_layer_index_start": 1,
                "loop_layer_index_end": max(2, n_layers - 1),
                "loop_num_passes": 3,
                "n_layers_per_attn_res_block": 2,
            },
        }
        p0 = "model.language_model."
    else:
        cfg = {
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "num_hidden_layers": n_layers,
            "hidden_size": D,
            "intermediate_size": I,
            "moe_intermediate_size": I,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": D // 4,
            "num_experts": n_experts,
            "num_experts_per_tok": 4,
            "vocab_size": V,
            "tie_word_embeddings": False,
        }
        p0 = "model."
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, np.ndarray] = {
        f"{p0}embed_tokens.weight": np.zeros((V, D), dtype=np.float16),
        f"{p0}norm.weight": np.ones((D,), dtype=np.float16),
        "lm_head.weight": np.zeros((V, D), dtype=np.float16),
    }
    for l in range(n_layers):
        lp = f"{p0}layers.{l}."
        tensors[lp + "input_layernorm.weight"] = np.ones((D,), dtype=np.float16)
        tensors[lp + "post_attention_layernorm.weight"] = np.ones((D,), dtype=np.float16)
        tensors[lp + "self_attn.q_proj.weight"] = np.zeros((D, D), dtype=np.float16)
        tensors[lp + "self_attn.o_proj.weight"] = np.zeros((D, D), dtype=np.float16)
        tensors[lp + "mlp.gate.weight"] = np.zeros((n_experts, D), dtype=np.float16)
        tensors[lp + "mlp.experts.gate_up_proj"] = np.zeros((n_experts, 2 * I, D), dtype=np.float16)
        tensors[lp + "mlp.experts.down_proj"] = np.zeros((n_experts, D, I), dtype=np.float16)
    save_file(tensors, str(mdir / "model.safetensors"))
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def _make_sens_for_model(mdir: Path, sdir: Path, *, fmt: str = "2.0-dev") -> Path:
    sdir.mkdir(parents=True, exist_ok=True)
    info = automap.inspect_model(mdir, fmt=fmt)
    w_order = automap.WIDTH_ORDER_20 if fmt == "2.0-dev" else automap.WIDTH_ORDER
    w_mse = automap.WIDTH_MSE_20 if fmt == "2.0-dev" else automap.WIDTH_MSE
    units: dict[str, dict[str, float]] = {}
    for u in info["units"]:
        sc = 1.0 + 0.25 * max(0, u.layer)
        units[u.uid] = {w: round(sc * float(w_mse[w]), 8) for w in w_order}
    lm_u = info.get("lm_head_unit")
    if lm_u is not None:
        units[lm_u.uid] = {w: round(2.0 * float(w_mse[w]), 8) for w in w_order}
    doc = {
        "format": "fitq-sensitivity/2" if fmt == "2.0-dev" else "fitq-sensitivity/1",
        "fitq_format": fmt,
        "units": units,
    }
    if info["is_moe"] and info["n_experts"] > 1:
        doc["route_counts"] = {
            "dom0": {str(l): [10 + (e % 7) * 5 for e in range(info["n_experts"])] for l in range(info["n_layers"])}
        }
    (sdir / "sensitivity.json").write_text(json.dumps(doc), encoding="utf-8")
    return sdir


# ---------------------------------------------------------------------------------------------------- 1. all-128x128 rotation on 2.0-dev (1.0 untouched)
def test_fitq2_default_all_128x128_rotation_and_fitq10_unchanged():
    assert DEFAULT_ROT_IN_MAX_20 == 128

    # Validation helper accepts None, 0 (-> None), and positive powers of two; refuses invalid values
    assert validate_rot_in_max(None) is None
    assert validate_rot_in_max(0) is None
    assert validate_rot_in_max(1) == 1
    assert validate_rot_in_max(64) == 64
    assert validate_rot_in_max(128) == 128
    assert validate_rot_in_max(2048) == 2048
    for bad in (-1, 3, 24, 96, True, "128"):
        with pytest.raises(ValueError):
            validate_rot_in_max(bad)

    # Pure resolver: 2.0-dev caps default & model-recipe (e.g. 1024) at 128, preserves smaller cap (64),
    # and honors explicit override (0 = uncapped, 2048 = explicit cap) & single_node opt-in.
    assert resolve_rot_in_max(None, fitq_fmt="2.0-dev") == 128
    assert resolve_rot_in_max(1024, fitq_fmt="2.0-dev") == 128
    assert resolve_rot_in_max(64, fitq_fmt="2.0-dev") == 64
    assert resolve_rot_in_max(0, fitq_fmt="2.0-dev", explicit=True) is None
    assert resolve_rot_in_max(2048, fitq_fmt="2.0-dev", explicit=True) == 2048
    assert resolve_rot_in_max(None, fitq_fmt="2.0-dev", single_node=True) is None
    assert resolve_rot_in_max(1024, fitq_fmt="2.0-dev", single_node=True) == 1024

    # Frozen FITQ 1.0 stays 100% unchanged!
    assert resolve_rot_in_max(None, fitq_fmt="1.0") is None
    assert resolve_rot_in_max(1024, fitq_fmt="1.0") == 1024
    assert resolve_rot_in_max(256, fitq_fmt="1.0") == 256

    # Rotations with 2.0-dev default (max_block_in=128, max_block_out=128) -> all-128x128 on K>=128,
    # preserving smaller power-of-2 divisors and 1 on edge shapes!
    rots_20 = Rotations(
        seed=0, device="cpu", max_block_in=128, max_block_out=128,
        tp_div=1, max_block_in_sharded=DEFAULT_SHARDED_ROT_IN_MAX,
    )
    for key, dim, want in (
        ("L0.in.self_attn.q_proj", 2048, 128),
        ("L0.in.linear_attn.in_proj_qkv", 8192, 128),
        ("L0.in.mlp.gate_proj", 4096, 128),
        ("L0.in.mlp.experts.0.gate_up", 2048, 128),
        ("L0.in.self_attn.o_proj", 4096, 128),
        ("L0.in.mlp.experts.0.down", 512, 128),
        ("L0.in.self_attn.q_proj_384", 384, 128),
        ("L0.in.self_attn.q_proj_128", 128, 128),
        ("L0.in.edge_64", 64, 64),
        ("L0.in.edge_48", 48, 16),
        ("L0.in.edge_15", 15, 1),
        ("L0.out.self_attn.q_proj", 4096, 128),
        ("L0.out.edge_64", 64, 64),
    ):
        assert rots_20.get(key, dim).b == want, f"{key} (dim={dim}) expected {want}"

    # Driver CLI + recipe_of: 2.0-dev defaults to rot_in_max=128 (not a deviation), even with a 1024-recipe model!
    st_glm = fq_settings.load(fq_settings.DIR / "glm5_next.json")
    assert st_glm.recipe.get("rot_in_max") == 1024
    st_wide = SimpleNamespace(
        name="stub_wide", onesided=(), recipe={"rot_in_max": 1024}, moe=False,
        record=lambda: {"name": "stub_wide"}, role_code_roles=("attn", "mlp"),
    )
    c4_20 = CodeChoice(default_code(4, snapshot="2.0-dev"), None, None, "auto", snapshot="2.0-dev")
    c4_10 = CodeChoice(default_code(4, snapshot="1.0"), None, None, "auto", snapshot="1.0")

    def _parse(argv: list[str], st=None):
        a = conv_parser().parse_args(argv)
        for fk in FIXED:
            setattr(a, fk, DEFAULTS[fk])
        if st is not None:
            apply_model_recipe(a, st, argv)
        return a

    base = ["--model", "/tmp/m", "--text", "/tmp/t", "--out", "/tmp/o", "--bits", "4"]

    # 2.0-dev default (no recipe & with 1024 model recipe): rot_in_max == 128, no deviation
    a20 = _parse([*base, "--format", "2.0-dev"])
    r20 = recipe_of(a20, c4_20)
    assert r20["rot_in_max"] == 128
    assert r20["rot_out_max"] == 128
    assert "rot_in_max" not in r20["deviations"]

    a20_w = _parse([*base, "--format", "2.0-dev"], st=st_wide)
    r20_w = recipe_of(a20_w, c4_20, st=st_wide)
    assert r20_w["rot_in_max"] == 128
    assert "rot_in_max" not in r20_w["deviations"]

    # 2.0-dev explicit escape hatches: --rot-in-max 0 (uncapped), --rot-in-max 2048, and --single-node
    a20_uncap = _parse([*base, "--format", "2.0-dev", "--rot-in-max", "0"])
    r20_uncap = recipe_of(a20_uncap, c4_20)
    assert r20_uncap["rot_in_max"] is None
    assert "rot_in_max" in r20_uncap["deviations"] and r20_uncap["deviations"]["rot_in_max"] is None
    # Idempotency check (driver calls effective_rot_in_max again after recipe_of)
    assert effective_rot_in_max(a20_uncap) is None

    a20_2048 = _parse([*base, "--format", "2.0-dev", "--rot-in-max", "2048"])
    r20_2048 = recipe_of(a20_2048, c4_20)
    assert r20_2048["rot_in_max"] == 2048
    assert r20_2048["deviations"]["rot_in_max"] == 2048

    a20_sn = _parse([*base, "--format", "2.0-dev", "--single-node"])
    r20_sn = recipe_of(a20_sn, c4_20)
    assert r20_sn["rot_in_max"] is None
    assert r20_sn["rot_in_sharded_max"] is None
    assert r20_sn["deviations"]["single_node"] is True

    # FITQ 1.0 stays 100% byte-exact unchanged (None without recipe, 1024 with wide recipe)!
    a10 = _parse([*base, "--format", "1.0"])
    r10 = recipe_of(a10, c4_10)
    assert r10["rot_in_max"] is None
    assert r10["rot_in_sharded_max"] == 128
    assert "rot_in_max" not in r10["deviations"]
    rots_10 = Rotations(seed=0, device="cpu", max_block_in=r10["rot_in_max"], max_block_out=r10["rot_out_max"],
                        max_block_in_sharded=r10["rot_in_sharded_max"])
    assert rots_10.get("L0.in.self_attn.q_proj", 2048).b == 2048
    assert rots_10.get("L0.in.self_attn.o_proj", 4096).b == 128

    a10_w = _parse([*base, "--format", "1.0"], st=st_wide)
    r10_w = recipe_of(a10_w, c4_10, st=st_wide)
    assert r10_w["rot_in_max"] == 1024
    assert "rot_in_max" not in r10_w["deviations"]

    # Real model settings file (glm5_next.json, recipe rot_in_max=1024): 2.0-dev caps to 128, 1.0 preserves 1024
    r20_glm = recipe_of(_parse([*base, "--format", "2.0-dev"], st=st_glm), c4_20, st=st_glm)
    r10_glm = recipe_of(_parse([*base, "--format", "1.0"], st=st_glm), c4_10, st=st_glm)
    assert r20_glm["rot_in_max"] == 128 and "rot_in_max" not in r20_glm["deviations"]
    assert r10_glm["rot_in_max"] == 1024 and "rot_in_max" not in r10_glm["deviations"]


# ---------------------------------------------------------------------------------------------------- 2. Looped-MoE fast hybrid auto-dispatch
def test_looped_moe_auto_guard_selects_hybrid_and_allows_explicit_overrides(tmp_path: Path, capsys):
    # Pure resolver + detector checks
    assert fisher_stage.resolve_sensitivity_method("auto", fitq_fmt="2.0-dev", is_looped=True) == "hybrid"
    assert fisher_stage.resolve_sensitivity_method("auto", fitq_fmt="2.0-dev", is_looped=False) == "fisher"
    assert fisher_stage.resolve_sensitivity_method("hybrid", fitq_fmt="2.0-dev", is_looped=True) == "hybrid"
    assert fisher_stage.resolve_sensitivity_method("fisher", fitq_fmt="2.0-dev", is_looped=True) == "fisher"
    assert fisher_stage.resolve_sensitivity_method("legacy", fitq_fmt="2.0-dev", is_looped=True) == "legacy"
    assert fisher_stage.resolve_sensitivity_method("legacy", fitq_fmt="2.0-dev", is_looped=False) == "legacy"
    assert fisher_stage.resolve_sensitivity_method("auto", fitq_fmt="1.0", is_looped=True) == "legacy"
    assert fisher_stage.is_looped_architecture({"loop_passes": {6: 3, 7: 3}}) is True
    assert fisher_stage.is_looped_architecture({"loop_passes": {}, "n_layers": 24, "n_apps": 48}) is True
    assert fisher_stage.is_looped_architecture({"loop_passes": {}, "n_layers": 24, "n_apps": 24}) is False
    assert fisher_stage.is_looped_architecture(None, st=SimpleNamespace(arch={"looped": True})) is True

    # Config-based detection fallback for generic num_loop_passes / loop_start_layer keys
    cfg_dir = tmp_path / "cfg_loop"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(json.dumps({"num_loop_passes": 3, "loop_start_layer": 6}), encoding="utf-8")
    assert fisher_stage.is_looped_architecture({"loop_passes": {}}, model_dir=cfg_dir) is True

    # End-to-end build_plan on looped MoE (inkling2_loop) vs non-looped MoE (qwen3_moe)
    m_loop = _make_stub_moe(tmp_path / "m_loop", n_layers=4, n_experts=8, loop=True)
    m_plain = _make_stub_moe(tmp_path / "m_plain", n_layers=4, n_experts=8, loop=False)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    out = tmp_path / "out"

    # Looped MoE with --sensitivity-method auto -> selects fast finite-probe + 1-bwd Fisher hybrid across fast/balanced/max
    for preset in ("fast", "balanced", "max"):
        capsys.readouterr()
        p = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(m_loop), str(out), "--bpw", "3.2", "--preset", preset,
            "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))
        err = capsys.readouterr().err
        st = {s["name"]: s for s in p["stages"]}
        assert p["looped"] is True
        assert p["sensitivity_method"] == "hybrid"
        assert st["sensitivity"]["module"] == "fitq.budget.looped_hybrid_sens", f"preset={preset} got {st['sensitivity']['module']}"
        assert "looped architecture detected" in err and "hybrid" in err

    # Looped MoE with EXPLICIT --sensitivity-method legacy -> honors manual legacy override!
    capsys.readouterr()
    p_leg = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m_loop), str(out), "--bpw", "3.2", "--preset", "balanced",
        "--sensitivity-method", "legacy", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    st_leg = {s["name"]: s for s in p_leg["stages"]}
    assert p_leg["looped"] is True
    assert p_leg["sensitivity_method"] == "legacy"
    assert st_leg["sensitivity"]["module"] == "fitq.budget.auto_sensitivity"
    assert "looped architecture detected" not in capsys.readouterr().err

    # Looped MoE with EXPLICIT --sensitivity-method fisher -> honors manual fisher override!
    capsys.readouterr()
    p_ovr = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m_loop), str(out), "--bpw", "3.2", "--preset", "balanced",
        "--sensitivity-method", "fisher", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    st_ovr = {s["name"]: s for s in p_ovr["stages"]}
    assert p_ovr["looped"] is True
    assert p_ovr["sensitivity_method"] == "fisher"
    assert st_ovr["sensitivity"]["module"] == "fitq.budget.fisher_sens"
    assert "looped architecture detected" not in capsys.readouterr().err

    # Non-looped MoE with --sensitivity-method auto -> continues defaulting to fisher!
    p_plain = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m_plain), str(out), "--bpw", "3.2", "--preset", "balanced",
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    st_plain = {s["name"]: s for s in p_plain["stages"]}
    assert p_plain["looped"] is False
    assert p_plain["sensitivity_method"] == "fisher"
    assert st_plain["sensitivity"]["module"] == "fitq.budget.fisher_sens"


# ---------------------------------------------------------------------------------------------------- 3A. --preset fast dense fq4p5 exclusion
def test_preset_fast_excludes_fq4p5_on_dense_trunk_and_head_while_balanced_max_allow(tmp_path: Path):
    m_dense = _make_stub_dense(tmp_path / "m_dense", n_layers=4)
    s_dense = _make_sens_for_model(m_dense, tmp_path / "s_dense", fmt="2.0-dev")
    m_moe = _make_stub_moe(tmp_path / "m_moe", n_layers=4, n_experts=16, loop=False)
    s_moe = _make_sens_for_model(m_moe, tmp_path / "s_moe", fmt="2.0-dev")

    def _dense_codes(wmap: dict) -> set[str]:
        return {w for k, w in wmap["groups"].items() if ".experts." not in k}

    # 1. Dense model at 4.5 bpw: --preset fast excludes fq4p5 across both alloc="fast" and alloc="sensitivity" (+ lm_head!)
    for alloc_mode in ("fast", "sensitivity"):
        g_fast = automap.generate(
            m_dense, bpw=4.5, alloc=alloc_mode,
            sensitivity_dir=(s_dense if alloc_mode == "sensitivity" else None),
            quality="fast", fmt="2.0-dev",
        )
        assert "fq4p5" not in _dense_codes(g_fast["width_map"]), (
            f"dense --preset fast ({alloc_mode}) selected fq4p5: {_dense_codes(g_fast['width_map'])}"
        )
        assert g_fast["summary"]["head_width"] != "fq4p5"

    # 2. MoE model at 4.5 bpw: --preset fast excludes fq4p5 on BOTH dense trunk AND routed experts
    for alloc_mode in ("fast", "sensitivity"):
        g_m_fast = automap.generate(
            m_moe, bpw=4.5, alloc=alloc_mode,
            sensitivity_dir=(s_moe if alloc_mode == "sensitivity" else None),
            quality="fast", fmt="2.0-dev", depth_rebalance_beta=0.0,
        )
        assert "fq4p5" not in _dense_codes(g_m_fast["width_map"])
        assert g_m_fast["summary"]["head_width"] != "fq4p5"
        exp_codes = {w for k, w in g_m_fast["width_map"]["groups"].items() if ".experts." in k}
        assert not (exp_codes & {"fq1p5", "fq2p5", "fq4p5"})

    # 3. --preset balanced (quality="standard") and --preset max STILL allow fq4p5 on dense trunk at 4.5 bpw!
    for q_mode in ("standard", "max"):
        g_ok = automap.generate(
            m_dense, bpw=4.5, alloc="sensitivity", sensitivity_dir=s_dense,
            quality=q_mode, fmt="2.0-dev",
        )
        assert "fq4p5" in _dense_codes(g_ok["width_map"]), f"expected fq4p5 allowed for quality={q_mode}"

    # 4. Explicit overrides (--role-widths / --bits 4.5) are still honored under --preset fast
    g_rw = automap.generate(
        m_dense, bpw=4.5, alloc="sensitivity", sensitivity_dir=s_dense,
        quality="fast", fmt="2.0-dev", role_widths={"mlp": ("fq4p5", "fq5")},
    )
    assert "fq4p5" in _dense_codes(g_rw["width_map"])
    g_uni = automap.generate(m_dense, uniform_bits=4.5, quality="fast", fmt="2.0-dev")
    assert _dense_codes(g_uni["width_map"]) == {"fq4p5"}


# ---------------------------------------------------------------------------------------------------- 3B. High-expert MoE ETA calibration across 1/2/4/8 GPUs
def test_estimate_convert_eta_high_expert_moe_calibration_and_gpu_scaling():
    dc_probe = {"backend": "cuda", "fp64_tier": "1/2"}
    q4_params = 35_000_000_000  # Qwen4-35B-A3B (256 experts)

    # 4-GPU Qwen4-35B-A3B --preset fast lands inside measured 35-43 min (2100-2580s) instead of ~6m23s!
    eta_4g_fast = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=q4_params, is_moe=True, n_experts=256,
        preset="fast", n_gpus=4, probe_info=dc_probe, fitq_fmt="2.0-dev",
    )
    assert 2100.0 <= eta_4g_fast["seconds"] <= 2580.0, f"4-GPU 35B 256E fast ETA out of 35-43 min band: {eta_4g_fast}"

    # Preset ordering on 4 GPUs: fast < balanced < max (~100-115 min for max)
    eta_4g_bal = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=q4_params, is_moe=True, n_experts=256,
        preset="balanced", n_gpus=4, probe_info=dc_probe, fitq_fmt="2.0-dev",
    )
    eta_4g_max = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=q4_params, is_moe=True, n_experts=256,
        preset="max", n_gpus=4, probe_info=dc_probe, fitq_fmt="2.0-dev",
    )
    assert eta_4g_fast["seconds"] < eta_4g_bal["seconds"] < eta_4g_max["seconds"]
    assert 5400.0 <= eta_4g_max["seconds"] <= 7200.0

    # Clean multi-GPU scaling across 1, 2, 4, 8 GPUs (NOT hardcoded to 4 GPUs!)
    for preset in ("fast", "balanced", "max"):
        by_ng = {
            ng: cli_ux.estimate_convert_eta_seconds(
                kept_gpu_params=q4_params, is_moe=True, n_experts=256,
                preset=preset, n_gpus=ng, probe_info=dc_probe, fitq_fmt="2.0-dev",
            )["seconds"]
            for ng in (1, 2, 4, 8)
        }
        assert by_ng[1] > by_ng[2] > by_ng[4] > by_ng[8]
        for ng in (2, 4, 8):
            expected_ratio = 1.0 / (1.0 + 0.78 * float(ng - 1))
            assert (by_ng[ng] / by_ng[1]) == pytest.approx(expected_ratio, rel=1e-3)

    # High-expert threshold (>= 64 experts) increases ETA smoothly vs low-expert MoEs (16E / 0)
    e_16 = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=q4_params, is_moe=True, n_experts=16, preset="fast", n_gpus=4, probe_info=dc_probe,
    )["seconds"]
    e_64 = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=q4_params, is_moe=True, n_experts=64, preset="fast", n_gpus=4, probe_info=dc_probe,
    )["seconds"]
    e_128 = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=q4_params, is_moe=True, n_experts=128, preset="fast", n_gpus=4, probe_info=dc_probe,
    )["seconds"]
    e_256 = eta_4g_fast["seconds"]
    assert e_16 < e_64 < e_128 < e_256

    # Preflight card wires info["n_experts"] automatically into ETA
    plan_stub = {
        "model": "/models/Qwen4-35B-A3B", "out": "/tmp/out", "moe": True, "looped": False,
        "fitq_format": "2.0-dev", "preset": "fast", "gpus": ["0", "1", "2", "3"],
        "total_params": q4_params, "sizing": {"predicted_bpw": 3.2, "gpu_weights_gb": 14.0},
        "auto_width_map": {"kept_gpu_params": q4_params}, "shard_gb": 4.0,
    }
    probe_4g = {
        "backend": "cuda", "gpu_count": 4, "fp64_tier": "1/2", "cpu_count": 64,
        "gpus": [{"id": str(i), "name": "Datacenter GPU", "vram_total_gib": 64.0, "vram_free_gib": 63.0, "fp64_tier": "1/2"} for i in range(4)],
        "host_ram_total_gib": 256.0, "host_ram_avail_gib": 200.0, "shm_free_gib": 64.0,
    }
    card = cli_ux.format_convert_preflight_card(
        plan_stub, info={"n_layers": 40, "n_experts": 256, "has_table": False}, probe_info=probe_4g,
    )
    assert eta_4g_fast["formatted"] in card
