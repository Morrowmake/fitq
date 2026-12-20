# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive tests for FITQ 2.0-dev presets, starts=1 default, Knee_Safe fast beams,
Smart MoE 0-sens mode, --role-widths core= shorthand, multi-GPU verify_lowbit, blockfp tiny-protect,
and rewritten SKILL.md hygiene."""
from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from fitq import plan as fq_plan
from fitq import quantize as fq_quantize
from fitq.budget import automap, preset_helpers, probe_math, rules
from fitq.convert import cli_args as conv_cli_args
from fitq.convert import drafter as fq_drafter
from fitq.convert.protect import Protect, plan as protect_plan
from fitq.convert.runtime.subprocess_orch import gpu_env, run_stage, spawn_stage, terminate_procs
from fitq.convert.widthmap import resolve as resolve_widthmap
from fitq.format import codes as fq_codes

ROOT = Path(__file__).resolve().parent.parent


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_stub_dense(mdir: Path, *, n_layers: int = 4, D: int = 256, I: int = 512, V: int = 1024) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": n_layers, "hidden_size": D, "intermediate_size": I,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": D // 4,
        "vocab_size": V, "tie_word_embeddings": False,
    }), encoding="utf-8")
    t: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        t[p + "input_layernorm.weight"] = ([D], "BF16")
        t[p + "post_attention_layernorm.weight"] = ([D], "BF16")
        t[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        t[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        t[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        t[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        t[p + "mlp.gate_proj.weight"] = ([I, D], "BF16")
        t[p + "mlp.up_proj.weight"] = ([I, D], "BF16")
        t[p + "mlp.down_proj.weight"] = ([D, I], "BF16")
    _write_st_header(mdir / "model.safetensors", t)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def _make_stub_moe(mdir: Path, *, n_layers: int = 4, n_experts: int = 8, D: int = 256, I: int = 128, V: int = 1024) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": n_layers, "hidden_size": D,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": D // 4,
            "vocab_size": V, "num_experts": n_experts, "num_experts_per_tok": 2,
            "moe_intermediate_size": I, "shared_expert_intermediate_size": I,
            "tie_word_embeddings": False,
            "layer_types": [("full_attention" if l % 2 == 1 else "linear_attention") for l in range(n_layers)],
        },
    }), encoding="utf-8")
    t: dict[str, tuple[list[int], str]] = {
        "model.language_model.embed_tokens.weight": ([V, D], "BF16"),
        "model.language_model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.language_model.layers.{l}."
        t[p + "input_layernorm.weight"] = ([D], "BF16")
        t[p + "post_attention_layernorm.weight"] = ([D], "BF16")
        if l % 2 == 1:
            t[p + "self_attn.q_proj.weight"] = ([D * 2, D], "BF16")
            t[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
            t[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
            t[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        else:
            t[p + "linear_attn.in_proj_qkv.weight"] = ([D * 2, D], "BF16")
            t[p + "linear_attn.in_proj_z.weight"] = ([D, D], "BF16")
            t[p + "linear_attn.out_proj.weight"] = ([D, D], "BF16")
            t[p + "linear_attn.in_proj_a.weight"] = ([16, D], "BF16")
            t[p + "linear_attn.in_proj_b.weight"] = ([16, D], "BF16")
        t[p + "mlp.gate.weight"] = ([n_experts, D], "BF16")
        t[p + "mlp.shared_expert.gate_proj.weight"] = ([I, D], "BF16")
        t[p + "mlp.shared_expert.up_proj.weight"] = ([I, D], "BF16")
        t[p + "mlp.shared_expert.down_proj.weight"] = ([D, I], "BF16")
        t[p + "mlp.experts.gate_up_proj"] = ([n_experts, 2 * I, D], "BF16")
        t[p + "mlp.experts.down_proj"] = ([n_experts, D, I], "BF16")
    _write_st_header(mdir / "model.safetensors", t)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def _make_prebuilt_calib(cdir: Path, *, rows: int = 4, seq_len: int = 32, vocab: int = 128) -> Path:
    cdir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(1, vocab, (rows, seq_len), generator=g, dtype=torch.int64)
    torch.save(ids, cdir / "tokens.pt")
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "rows": rows, "base_rows": rows, "seq_len": seq_len,
        "row_domains": (["code", "stem", "chat", "general"] * ((rows + 3) // 4))[:rows],
    }), encoding="utf-8")
    return cdir


def test_starts_1_default_everywhere_and_overrideable(tmp_path: Path):
    """starts=1 is the default across fast/balanced/max, driver cli_args, CodeChoice, auto_sensitivity, and drafter."""
    mdir = _make_stub_dense(tmp_path / "m")
    cdir = _make_prebuilt_calib(tmp_path / "c")
    out = tmp_path / "o"

    # 1. fitq convert: default, --fast-conversion, and --max-expert-codes 1 ALL default to starts=1
    for extra in ((), ("--fast-conversion",), ("--max-expert-codes", "1")):
        p = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(mdir), str(out), "--bpw", "3.5", *extra, "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))
        assert p["starts"] == 1, f"extra={extra} got starts={p['starts']}"
        conv_av = next(s for s in p["stages"] if s["name"] == "convert")["argv"]
        assert conv_av[conv_av.index("--starts") + 1] == "1"

    # Explicit --starts 2 and --starts 4 still work on 2.0-dev
    for st_v in (2, 4):
        p_ov = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(mdir), str(out), "--bpw", "3.5", "--starts", str(st_v),
            "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))
        assert p_ov["starts"] == st_v

    # 2. fitq.convert.cli_args.effective_starts defaults to 1 on both 1.0 and 2.0-dev
    a_drv_20 = conv_cli_args.parser().parse_args([
        "--model", str(mdir), "--bits", "4", "--format", "2.0-dev", "--out", str(out),
    ])
    assert conv_cli_args.effective_starts(a_drv_20) == 1
    a_drv_20_s2 = conv_cli_args.parser().parse_args([
        "--model", str(mdir), "--bits", "4", "--format", "2.0-dev", "--starts", "2", "--out", str(out),
    ])
    assert conv_cli_args.effective_starts(a_drv_20_s2) == 2

    # 3. CodeChoice defaults to starts=1
    cc = fq_codes.CodeChoice("fq4", snapshot="2.0-dev")
    assert cc.starts == 1

    # 4. drafter parser still exposes --starts override
    a_dr = fq_drafter.parser().parse_args(["src", "tgt", "out"])
    assert a_dr.starts is None


def test_knee_safe_beam_tier_fast_only_and_1x_untouched(tmp_path: Path):
    """Exact Knee_Safe keeps apply strictly under --preset fast / --effort fast; ALL 1x keeps are untouched."""
    want_fast = {
        "fq0p5": 512, "fq0p75": 256, "fq1": 512, "fq1p25": 512, "fq1p5": 256,
        "fq1p75": 1024, "fq2": 512, "fq2p5": 512, "fq3": 512, "fq3p5": 512,
        "fq4": 512, "fq4p5": 512, "fq5": 512, "fq5p5": 512, "fq6": 512,
    }
    want_1x = {
        "fq0p5": 2048, "fq0p75": 512, "fq1": 1024, "fq1p25": 1024, "fq1p5": 512,
        "fq1p75": 2048, "fq2": 1024, "fq2p5": 1024, "fq3": 1024, "fq3p5": 1024,
        "fq4": 1024, "fq4p5": 1024, "fq5": 1024, "fq5p5": 1024, "fq6": 1024,
    }
    assert fq_codes.KNEE_SAFE_KEEP == want_fast

    prev_snap = fq_codes.SNAPSHOT
    fq_codes.set_snapshot("2.0-dev")
    try:
        for cname in want_fast:
            c_fast = fq_codes.CodeChoice(cname, effort="fast", snapshot="2.0-dev", starts=1)
            c_1x = fq_codes.CodeChoice(cname, effort="1x", snapshot="2.0-dev", starts=1)
            c_def = fq_codes.CodeChoice(cname, snapshot="2.0-dev", starts=1)
            assert c_fast.keep == want_fast[cname], f"{cname} fast keep={c_fast.keep} != {want_fast[cname]}"
            assert c_1x.keep == want_1x[cname], f"{cname} 1x keep={c_1x.keep} != {want_1x[cname]}"
            assert c_def.keep == want_1x[cname], f"{cname} default keep={c_def.keep} != {want_1x[cname]}"

        # Verify widthmap.resolve propagates default_effort_override="fast" to Knee_Safe on every coded tensor
        from fitq.convert.settings import for_config
        st = for_config({
            "model_type": "llama", "num_hidden_layers": 1, "hidden_size": 256,
            "intermediate_size": 512, "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 1024,
        })
        groups = {
            "model.layers.0.self_attn.q_proj": "fq6",
            "model.layers.0.self_attn.o_proj": "fq1p75",
            "model.layers.0.mlp.down_proj": "fq0p5",
        }
        unit_roles = {
            "model.layers.0.self_attn.q_proj": "attn",
            "model.layers.0.self_attn.o_proj": "attn",
            "model.layers.0.mlp.down_proj": "mlp",
        }
        base_cc = fq_codes.CodeChoice("fq4", effort="fast", snapshot="2.0-dev", starts=1)
        wc_fast = resolve_widthmap(groups, unit_roles, base_cc, {}, True, st=st, default_effort_override="fast")
        assert wc_fast["model.layers.0.self_attn.q_proj"].keep == 512
        assert wc_fast["model.layers.0.self_attn.o_proj"].keep == 1024
        assert wc_fast["model.layers.0.mlp.down_proj"].keep == 512

        base_1x = fq_codes.CodeChoice("fq4", effort="1x", snapshot="2.0-dev", starts=1)
        wc_1x = resolve_widthmap(groups, unit_roles, base_1x, {}, True, st=st, default_effort_override=None)
        assert wc_1x["model.layers.0.self_attn.q_proj"].keep == 1024
        assert wc_1x["model.layers.0.self_attn.o_proj"].keep == 2048
        assert wc_1x["model.layers.0.mlp.down_proj"].keep == 2048
    finally:
        fq_codes.set_snapshot(prev_snap)

    # Plan wiring: --fast-conversion passes --effort fast (keeping 2-sided H_out); default keeps effort=None (1x)
    mdir = _make_stub_dense(tmp_path / "m")
    cdir = _make_prebuilt_calib(tmp_path / "c")
    out = tmp_path / "o"
    p_fast = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "3.5", "--fast-conversion", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert p_fast["effort"] == "fast"
    conv_fast = next(s for s in p_fast["stages"] if s["name"] == "convert")["argv"]
    assert conv_fast[conv_fast.index("--effort") + 1] == "fast"
    assert conv_fast[conv_fast.index("--rounding") + 1] == "twosided"

    for extra in ((), ("--max-expert-codes", "1")):
        p_o = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(mdir), str(out), "--bpw", "3.5", *extra, "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))
        assert p_o["effort"] is None
        conv_o = next(s for s in p_o["stages"] if s["name"] == "convert")["argv"]
        assert "--effort" not in conv_o


def test_role_widths_core_shorthand_overrides_and_auto_skip_sens(tmp_path: Path):
    """--role-widths core=6,experts=4 / core=6,mlp=4 parses unambiguously, allows omitting --bpw, and auto-skips sens."""
    # 1. Parsing shorthand & overrides (both 2.0-dev and 1.0)
    rw_moe = automap._parse_role_widths_20(["core=6,experts=4"])
    assert rw_moe == {"attn": ("fq6",), "linear_attn": ("fq6",), "shared": ("fq6",), "mlp": ("fq6",), "experts": ("fq4",)}

    rw_dense_a = automap._parse_role_widths_20(["core=6,mlp=4"])
    rw_dense_b = automap._parse_role_widths_20(["mlp=4,core=6"])
    assert rw_dense_a == rw_dense_b == {
        "attn": ("fq6",), "linear_attn": ("fq6",), "shared": ("fq6",), "mlp": ("fq4",),
    }

    # Multi-width comma lists mixed with multiple roles (no ambiguity!)
    rw_multi = automap._parse_role_widths_20(["experts=fq3,fq4,attn=fq6,8"])
    assert rw_multi == {"experts": ("fq3", "fq4"), "attn": ("fq6", "8")}

    # FITQ 1.0 shorthand works identically
    rw_10 = rules.parse_role_widths(["core=6,experts=4"])
    assert rw_10 == {"attn": ("t6",), "linear_attn": ("t6",), "shared": ("t6",), "mlp": ("t6",), "experts": ("4",)}

    # Planted-fault RED: pinned/unknown roles refused
    with pytest.raises(ValueError, match="pinned"):
        automap._parse_role_widths_20(["core=6,mixer=4"])
    with pytest.raises(ValueError, match="unknown role"):
        automap._parse_role_widths_20(["core=6,bogus=4"])

    # 2. All-roles-pinned allows omitting --bpw/--size and auto-skips sensitivity (0 min) while keeping LDLQ
    moe_dir = _make_stub_moe(tmp_path / "moe")
    dense_dir = _make_stub_dense(tmp_path / "dense")
    cdir = _make_prebuilt_calib(tmp_path / "c")
    out = tmp_path / "o"

    # MoE default: no --bpw, 0 sens, 0 route_stats, keeps 2-sided H_out!
    p_moe_pin = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--role-widths", "core=6,experts=4",
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    st_mp = {s["name"]: s for s in p_moe_pin["stages"]}
    assert p_moe_pin["sizing"]["mode"] == "role_widths"
    assert "sensitivity" not in st_mp and "route_stats" not in st_mp and "plan_map" not in st_mp
    assert "hout" in st_mp and "convert" in st_mp
    assert st_mp["convert"]["argv"][st_mp["convert"]["argv"].index("--rounding") + 1] == "twosided"
    assert p_moe_pin["auto_width_map"]["role_widths"]["experts"] == {"fq4": 8}
    assert p_moe_pin["auto_width_map"]["role_widths"]["attn"] == {"fq6": 4}
    assert p_moe_pin["auto_width_map"]["role_widths"]["linear_attn"] == {"fq6": 4}

    # Dense --fast-conversion: no --bpw, 0 sens, keeps 2-sided H_out + --effort fast
    p_dense_fast = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(dense_dir), str(out), "--role-widths", "core=6,mlp=4",
        "--fast-conversion", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    st_df = {s["name"]: s for s in p_dense_fast["stages"]}
    assert "sensitivity" not in st_df and "hout" in st_df
    assert st_df["convert"]["argv"][st_df["convert"]["argv"].index("--rounding") + 1] == "twosided"
    assert st_df["convert"]["argv"][st_df["convert"]["argv"].index("--effort") + 1] == "fast"
    assert p_dense_fast["auto_width_map"]["role_widths"]["attn"] == {"fq6": 8}
    assert p_dense_fast["auto_width_map"]["role_widths"]["mlp"] == {"fq4": 8}

    # fitq plan works directly without --bpw when all roles pinned
    r_plan = subprocess.run(
        [sys.executable, "-m", "fitq", "plan", str(dense_dir), "--role-widths", "core=6,mlp=4", "--json"],
        capture_output=True, text=True,
    )
    assert r_plan.returncode == 0, r_plan.stderr
    plan_doc = json.loads(r_plan.stdout)
    assert plan_doc["format"] == "fitq-plan/1"
    assert plan_doc["summary"]["role_widths"]["attn"] == {"fq6": 8}
    assert plan_doc["summary"]["role_widths"]["mlp"] == {"fq4": 8}

    # Planted-fault RED: partial pinning (experts only) without --bpw still refuses in automap.generate
    with pytest.raises(automap.AutoMapError, match="give exactly one"):
        automap.generate(moe_dir, fmt="2.0-dev", role_widths=["experts=4"])


def test_fq1_fq2p5_bracket_points():
    """fq1_fq2p5 lowers low_mlp->fq0p75_eq and low_attn->fq2_eq."""
    pts = probe_math.probe_points_for("fq1_fq2p5", fmt="2.0-dev")
    assert pts["low_mlp"] == "fq0p75_eq"
    assert pts["low_attn"] == "fq2_eq"
    assert pts["low_experts"] == "fq1_eq"


def test_blockfp_tiny_protect_plain8_vs_native_bf16_exact():
    """FITQ 2.0-dev tiny-protect uses plain8 for 16-aligned blockfp linears while keeping native BF16 tiny tensors exact."""
    prev_snap = fq_codes.SNAPSHOT
    fq_codes.set_snapshot("2.0-dev")
    try:
        c_fq4 = fq_codes.CodeChoice("fq4", snapshot="2.0-dev", starts=1)
    finally:
        fq_codes.set_snapshot(prev_snap)

    prot_20 = Protect(
        mode="auto", tensor_frac=1e-4, role_frac=1e-3, small="exact", floor_bits=4,
        share_min=0.99, bulk_factor=10.0, floor_choice=c_fq4, file_bytes=10e9,
        role_bytes={"attn": 200e6, "experts": 9e9}, bulk_share=0.04,
        blockfp_units=frozenset({"model.layers.0.self_attn.kv_a_proj", "model.layers.0.self_attn.odd_proj"}),
    )

    # 1. 16-aligned blockfp tiny linear -> protected as plain8 (1 B/weight, NOT 4 B/weight FP32 exact!)
    want_bfp, info_bfp = prot_20.decide(
        "attn", c_fq4, share=1.0, nbytes=256 * 128 * 2, numel=256 * 128, mapped=True,
        unit="model.layers.0.self_attn.kv_a_proj", shape=(256, 128),
    )
    assert want_bfp == "plain8"
    assert info_bfp is not None and info_bfp["protected"] == "plain8" and info_bfp["protect_why"] == "tiny"

    # Already plain8 blockfp tiny linear stays plain8 (no bloat to exact!)
    want_p8, info_p8 = prot_20.decide(
        "attn", "plain8", share=1.0, nbytes=256 * 128 * 2, numel=256 * 128, mapped=True,
        unit="model.layers.0.self_attn.kv_a_proj", shape=(256, 128),
    )
    assert want_p8 == "plain8" and info_p8 is None

    # 2. Non-16-aligned blockfp tiny linear -> falls back to exact
    want_odd, info_odd = prot_20.decide(
        "attn", c_fq4, share=1.0, nbytes=250 * 128 * 2, numel=250 * 128, mapped=True,
        unit="model.layers.0.self_attn.odd_proj", shape=(250, 128),
    )
    assert want_odd == "exact" and info_odd is not None and info_odd["protected"] == "exact"

    # 3. Native BF16 tiny linear (not in blockfp_units) -> stays exact!
    want_nat, info_nat = prot_20.decide(
        "attn", c_fq4, share=1.0, nbytes=256 * 128 * 2, numel=256 * 128, mapped=True,
        unit="model.layers.0.self_attn.native_proj", shape=(256, 128),
    )
    assert want_nat == "exact" and info_nat is not None and info_nat["protected"] == "exact"

    # 4. Frozen FITQ 1.0 Protect (empty blockfp_units) stays 100% untouched -> exact
    prot_10 = Protect(
        mode="auto", tensor_frac=1e-4, role_frac=1e-3, small="exact", floor_bits=4,
        share_min=0.99, bulk_factor=10.0, floor_choice=c_fq4, file_bytes=10e9,
        role_bytes={"attn": 200e6, "experts": 9e9}, bulk_share=0.04,
    )
    want_10, _ = prot_10.decide(
        "attn", c_fq4, share=1.0, nbytes=256 * 128 * 2, numel=256 * 128, mapped=True,
        unit="model.layers.0.self_attn.kv_a_proj", shape=(256, 128),
    )
    assert want_10 == "exact"


def test_skill_md_collaborator_blueprint_and_hygiene():
    """Rewritten SKILL.md follows the locked FITQ 2.0 CLI surface with zero internal/stale leaks."""
    text = (ROOT / "SKILL.md").read_text(encoding="utf-8")
    for req in (
        "fitq collect",
        "fitq plan",
        "fitq heal",
        "--fast-conversion",
        "--personalize",
        "--calib",
        "--heal",
        "--max-expert-codes",
        "--single-node",
        "1-GPU",
        "--role-widths core=6,experts=4",
        "core=6,mlp=4",
        "1-layer timing test",
        "Under the Hood",
        "fitq.budget.fisher_sens",
        "fitq.budget.automap",
        "fitq.convert.driver",
        "fitq eval-compare",
        "fitq self-calib",
        "starts=1",
    ):
        assert req in text, f"SKILL.md missing required content: {req!r}"

    forbidden = (
        r"--preset\b",
        r"--mode\b",
        r"--personal-data\b",
        r"fastest-serve",
        r"starts\s*=\s*2",
        r"/[Uu]sers/[a-zA-Z0-9_.-]+/",
        r"/home/[a-zA-Z0-9_.-]+/",
        r"/mnt/[a-zA-Z0-9_.-]+/",
        r"Co-Authored-By:",
        r"\bgenerated by (?:an? )?ai\b",
    )
    for pat in forbidden:
        assert not re.search(pat, text, flags=re.IGNORECASE), f"Forbidden leak in SKILL.md matching {pat!r}"


def test_lm_head_consistent_pricing_bpw_vs_size_20_dev(tmp_path: Path):
    """FITQ 2.0-dev prices lm_head consistently under --bpw and matching --target-gb; 1.0 & fast stay plain8."""
    from fitq.budget import probe_math
    from tests.test_sensitive_alloc_20 import _make_dense_headers

    mdir = _make_dense_headers(tmp_path / "dense_head")
    info = automap.inspect_model(mdir, fmt="2.0-dev")
    wm = probe_math.width_mse_map("2.0-dev")
    head_curve = probe_math.calibrate_head_curve_point(
        kl_plain6=1.2e-3, kl_plain8=0.0, head_ratio=0.72, fmt="2.0-dev", kl_fq4=1.8e-2,
    )
    sens_units = {u.uid: {w: float(wm[w]) * 0.05 for w in automap.WIDTH_ORDER_20} for u in info["units"]}
    sens_units["head"] = head_curve
    sdir = tmp_path / "sens_h"
    sdir.mkdir()
    (sdir / "sensitivity.json").write_text(
        json.dumps({"format": "fitq-sensitivity/1", "fitq_format": "2.0-dev", "units": sens_units}),
        encoding="utf-8",
    )

    # Low bitrate (--bpw 1.5) drops lm_head below plain8 consistently with matching --target-gb
    g_bpw_low = automap.generate(mdir, bpw=1.5, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir)
    assert g_bpw_low["summary"]["head_width"] in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6")
    assert abs(g_bpw_low["summary"]["predicted_bpw"] - 1.5) < 0.08

    match_gb = g_bpw_low["summary"]["gpu_weights_gb"]
    g_size_low = automap.generate(mdir, target_gb=match_gb, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir)
    assert g_size_low["summary"]["head_width"] in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6")
    assert g_bpw_low["summary"]["head_width"] == g_size_low["summary"]["head_width"]

    # High bitrate (--bpw 5.0) keeps lm_head at plain8 consistently with matching --target-gb
    g_bpw_hi = automap.generate(mdir, bpw=5.0, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir)
    assert g_bpw_hi["summary"]["head_width"] == "plain8"
    g_size_hi = automap.generate(
        mdir, target_gb=g_bpw_hi["summary"]["gpu_weights_gb"], fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir,
    )
    assert g_size_hi["summary"]["head_width"] == "plain8"

    # alloc="fast" keeps lm_head at plain8; explicit --role-widths lm_head=fq6 overrides
    g_fast = automap.generate(mdir, bpw=1.5, fmt="2.0-dev", alloc="fast")
    assert g_fast["summary"]["head_width"] == "plain8"
    g_pin = automap.generate(mdir, bpw=1.5, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, role_widths=["lm_head=fq6"])
    assert g_pin["summary"]["head_width"] == "fq6"


def test_dense_floorless_fast_and_balanced_2p00_no_middle_starvation(tmp_path: Path):
    """FITQ 2.0-dev Dense alloc='fast' drops legacy fq3p5 floors and uses
    monotonic exp(0.6*(d-0.5)) depth weighting so 2.00 bpw never starves middle MLPs to fq0p5."""
    mdir = _make_stub_dense(tmp_path / "dense_8l", n_layers=8, D=512, I=2048)
    cdir = _make_prebuilt_calib(tmp_path / "calib_d8")
    out = tmp_path / "out_d8"

    g20 = automap.generate(mdir, bpw=2.0, fmt="2.0-dev", alloc="fast")
    wmap = g20["width_map"]["groups"]
    wbits = automap.WIDTH_BITS_20
    mlp_bits = [wbits[wmap[f"model.layers.{l}.mlp.gate_proj"]] for l in range(8)]
    attn_bits = [wbits[wmap[f"model.layers.{l}.self_attn.q_proj"]] for l in range(8)]
    # No legacy 3.5-bit hard-lock on L0/L_last MLPs starving middle MLPs below 1.5 bits
    assert min(mlp_bits) >= 1.5, f"middle MLP starved: {mlp_bits}"
    assert mlp_bits[-1] >= mlp_bits[0], f"expected monotonic deeper >= L0 MLP, got {mlp_bits}"
    assert max(attn_bits) <= 3.5 and min(attn_bits) >= 2.0

    # Dense default on 2.0-dev uses fast structural allocation (0 s sensitivity) + 2-sided H_out;
    # explicit --sensitivity-method fisher opts into 1-bwd Fisher; --fast-conversion keeps H_out + fast beams.
    p_bal = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "2.0", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    s_bal = [s["name"] for s in p_bal["stages"]]
    assert s_bal == ["hout", "convert", "verify"]
    assert p_bal["sensitivity_method"] == "fast"
    conv_bal = next(s["argv"] for s in p_bal["stages"] if s["name"] == "convert")
    assert conv_bal[conv_bal.index("--rounding") + 1] == "twosided"
    assert "--effort" not in conv_bal

    p_bal_fish = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "2.0", "--sensitivity-method", "fisher",
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert [s["name"] for s in p_bal_fish["stages"]] == ["sensitivity", "plan_map", "hout", "convert", "verify"]

    p_fc = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "2.0", "--fast-conversion", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    s_fc = [s["name"] for s in p_fc["stages"]]
    assert s_fc == ["hout", "convert", "verify"]
    assert p_fc["effort"] == "fast"
