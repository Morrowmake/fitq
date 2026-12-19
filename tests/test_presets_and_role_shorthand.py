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
from fitq.budget import auto_sensitivity, automap, preset_helpers, probe_math, rules, smart_moe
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

    # 4. auto_sensitivity CLI defaults --probe-pair to fq2_fq4 on --format 2.0-dev and t2p5_t5 on 1.0
    a_s20 = auto_sensitivity.parser().parse_args(["--out", str(tmp_path / "s20"), "--format", "2.0-dev"])
    assert a_s20.probe_pair == "fq2_fq4"
    assert a_s20.starts is None
    a_s10 = auto_sensitivity.parser().parse_args(["--out", str(tmp_path / "s10"), "--format", "1.0"])
    assert a_s10.probe_pair == "t2p5_t5"

    # 5. drafter parser still exposes --starts override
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


def test_smart_moe_activation_matrix_and_end_to_end_capture(tmp_path: Path):
    """Smart MoE activates on 2.0-dev MoE for fast (always) & balanced (>=1.75 bpw), NOT <1.75 bpw, dense, or max."""
    moe_dir = _make_stub_moe(tmp_path / "moe")
    dense_dir = _make_stub_dense(tmp_path / "dense")
    cdir = _make_prebuilt_calib(tmp_path / "c")
    out = tmp_path / "o"

    def _plan(m: Path, *extra: str) -> dict:
        return fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(m), str(out), "--calib", str(cdir), "--sensitivity-method", "legacy", "--device", "cpu", "--dry-run", *extra,
        ]))

    # 1. MoE + legacy --quality fast (always Smart MoE, 1-sided, no hout, --effort fast)
    for bpw_s in ("1.25", "2.0", "3.2"):
        pf = _plan(moe_dir, "--bpw", bpw_s, "--quality", "fast")
        st_f = {s["name"]: s for s in pf["stages"]}
        assert pf.get("smart_moe") is True
        assert "route_stats" in st_f and "plan_map" in st_f
        assert "sensitivity" not in st_f and "hout" not in st_f
        assert st_f["plan_map"]["config"]["smart_moe"] is True
        assert st_f["convert"]["argv"][st_f["convert"]["argv"].index("--rounding") + 1] == "onesided"
        assert st_f["convert"]["argv"][st_f["convert"]["argv"].index("--effort") + 1] == "fast"

    # 2. MoE + default legacy at >= 1.75 bpw -> Smart MoE + 2-sided H_out + 1x effort
    for bpw_s in ("1.75", "2.0", "3.2"):
        pb = _plan(moe_dir, "--bpw", bpw_s)
        st_b = {s["name"]: s for s in pb["stages"]}
        assert pb.get("smart_moe") is True
        assert "route_stats" in st_b and "plan_map" in st_b and "hout" in st_b
        assert "sensitivity" not in st_b
        assert st_b["convert"]["argv"][st_b["convert"]["argv"].index("--rounding") + 1] == "twosided"
        assert "--effort" not in st_b["convert"]["argv"]

    # 3. MoE + default legacy at < 1.75 bpw -> FULL 2-point sensitivity (NOT Smart MoE!)
    pb_low = _plan(moe_dir, "--bpw", "1.50")
    st_bl = {s["name"]: s for s in pb_low["stages"]}
    assert not pb_low.get("smart_moe")
    assert "sensitivity" in st_bl and "route_stats" not in st_bl

    # 4. Dense + default legacy -> floorless 0-sens + 2-sided H_out (NOT Smart MoE, NO sensitivity)
    pd_bal = _plan(dense_dir, "--bpw", "3.2")
    st_db = {s["name"]: s for s in pd_bal["stages"]}
    assert not pd_bal.get("smart_moe")
    assert "sensitivity" not in st_db and "route_stats" not in st_db and "hout" in st_db

    # 5. MoE + legacy --quality max -> FULL 2-point sensitivity (NOT Smart MoE!)
    pm_max = _plan(moe_dir, "--bpw", "3.2", "--quality", "max")
    st_mm = {s["name"]: s for s in pm_max["stages"]}
    assert not pm_max.get("smart_moe")
    assert "sensitivity" in st_mm and "route_stats" not in st_mm

    # 6. End-to-end 1-pass capture_route_energy (single + 2-shard merge parity) + Smart MoE automap.generate
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    real_moe = _make_tiny_qwen35_moe_dir(tmp_path / "real_q35_moe", D=64, V=128, E=16)
    real_cal = _make_calib_dir(tmp_path / "real_calib", n_rows=4, seq_len=16, vocab=128)

    r_single = smart_moe.capture_route_energy(real_moe, real_cal, tmp_path / "rs_single", device="cpu", max_rows=4, max_tokens=16)
    d_single = r_single["document"]
    assert d_single["format"] == smart_moe.ROUTE_STATS_FORMAT
    assert d_single["routed_energy"] is not None
    assert d_single["rows"] == 4

    smart_moe.capture_route_energy(real_moe, real_cal, tmp_path / "rs_sh0", device="cpu", max_rows=4, max_tokens=16, shard="0/2")
    smart_moe.capture_route_energy(real_moe, real_cal, tmp_path / "rs_sh1", device="cpu", max_rows=4, max_tokens=16, shard="1/2")
    r_merged = smart_moe.merge_route_stats([tmp_path / "rs_sh0", tmp_path / "rs_sh1"], tmp_path / "rs_merged")
    d_merged = r_merged["document"]
    assert d_merged["route_counts"] == d_single["route_counts"]
    for sec in ("gate_up", "down"):
        for dom, by_l in d_single["routed_energy"][sec].items():
            for ls, vec in by_l.items():
                assert d_merged["routed_energy"][sec][dom][ls] == pytest.approx(vec, rel=1e-5, abs=1e-6)

    # Smart MoE automap.generate uses route_counts x routed_energy + depth prior + clean dense priors
    gen_sm = automap.generate(
        real_moe, bpw=3.20, alloc="fast", sensitivity_dir=tmp_path / "rs_single",
        per_expert=True, fmt="2.0-dev", smart_moe=True,
    )
    assert gen_sm["summary"]["allocation_source"] == smart_moe.SMART_MOE_ALLOCATION_SOURCE
    assert gen_sm["summary"]["solver"] == "global_per_expert_dp"
    assert gen_sm["summary"]["depth_rebalance_layers"] == 2
    # Clean dense prior at 3.20 bpw pins attn/shared to fq6 and linear_attn to fq5/fq6
    for k, w in gen_sm["width_map"]["groups"].items():
        if ".self_attn." in k or ".shared_expert." in k:
            assert w == "fq6", f"expected fq6 dense prior on {k}, got {w}"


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


def test_fq1_fq2p5_bracket_and_verify_lowbit_partition():
    """fq1_fq2p5 lowers low_mlp->fq0p75_eq and low_attn->fq2_eq; partition balances by (n_layers - layer)."""
    pts = probe_math.probe_points_for("fq1_fq2p5", fmt="2.0-dev")
    assert pts["low_mlp"] == "fq0p75_eq"
    assert pts["low_attn"] == "fq2_eq"
    assert pts["low_experts"] == "fq1_eq"

    flagged = [
        {"uid": "L0.mlp.down_proj", "layer": 0, "width": "fq0p5"},   # weight 40
        {"uid": "L1.mlp.down_proj", "layer": 1, "width": "fq0p5"},   # weight 39
        {"uid": "L20.mlp.down_proj", "layer": 20, "width": "fq0p5"}, # weight 20
        {"uid": "L21.mlp.down_proj", "layer": 21, "width": "fq0p5"}, # weight 19
    ]
    bins = preset_helpers.partition_verify_targets(flagged, n_gpus=2, n_layers=40)
    assert len(bins) == 2
    loads = [sum(40 - int(x["layer"]) for x in b) for b in bins]
    # L0 (40) + L21 (19) = 59 vs L1 (39) + L20 (20) = 59 -> exact 0 imbalance!
    assert loads == [59, 59]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Requires >= 2 CUDA GPUs")
def test_multigpu_verify_lowbit_live_2gpu_parity(tmp_path: Path):
    """Live 2-GPU sharded verify_lowbit matches single-GPU verify_lowbit and atomically merges into sensitivity.json."""
    from tests.test_budget_probes import _make_calib, _make_real_tiny_dense_model

    mdir = _make_real_tiny_dense_model(tmp_path, n_layers=4)
    cdir = _make_calib(tmp_path, rows=4, seq_len=32, vocab=128)
    info = automap.inspect_model(mdir, fmt="2.0-dev")
    w_mse = probe_math.width_mse_map("2.0-dev")

    units_doc = {}
    for u in info["units"]:
        # Give L1 & L2 mlp.down_proj artificially tiny extrapolated KL so BOTH get flagged < fq2 under fq2_fq4
        mult = 0.0005 if u.uid in ("L1.mlp.down_proj", "L2.mlp.down_proj") else 1.0
        units_doc[u.uid] = {w: round(mult * w_mse[w], 10) for w in automap.WIDTH_ORDER_20}

    base_sens = {
        "format": "fitq-sensitivity/1",
        "fitq_format": "2.0-dev",
        "sensitivity_mode": "2pt-fp32",
        "probe_pair": "fq2_fq4",
        "probe_points": probe_math.probe_points_for("fq2_fq4", fmt="2.0-dev"),
        "rows": 4, "seq_len": 32, "seed": 0,
        "domains": ["code", "stem", "chat"],
        "units": units_doc,
    }

    sdir_1gpu = tmp_path / "sens_1gpu"
    sdir_2gpu = tmp_path / "sens_2gpu"
    sdir_1gpu.mkdir()
    sdir_2gpu.mkdir()
    (sdir_1gpu / "sensitivity.json").write_text(json.dumps(base_sens), encoding="utf-8")
    (sdir_2gpu / "sensitivity.json").write_text(json.dumps(base_sens), encoding="utf-8")

    am_kw_1 = {"bpw": 2.5, "alloc": "sensitivity", "sensitivity_dir": sdir_1gpu, "allow_lowbit": True, "fmt": "2.0-dev"}
    am_kw_2 = {"bpw": 2.5, "alloc": "sensitivity", "sensitivity_dir": sdir_2gpu, "allow_lowbit": True, "fmt": "2.0-dev"}
    gen0_1 = automap.generate(mdir, **am_kw_1)
    gen0_2 = automap.generate(mdir, **am_kw_2)

    flagged = automap.find_dense_units_below_probe(gen0_2["width_map"], info["units"], sdir_2gpu, fmt="2.0-dev")
    assert len(flagged) >= 2, f"expected >=2 flagged dense units for 2-GPU test, got {flagged}"

    # 1. Single-GPU reference
    targets = [(str(fl["uid"]), str(fl["width"])) for fl in flagged]
    ref_1 = auto_sensitivity.verify_lowbit_dense_units(
        mdir, cdir, sdir_1gpu, targets, device="cuda:0", fitq_fmt="2.0-dev",
    )

    # 2. Live 2-GPU sharded path via preset_helpers.run_verify_lowbit_for_plan_map (uses visible GPUs 0, 1!)
    gen_after_2 = preset_helpers.run_verify_lowbit_for_plan_map(
        model_p=mdir,
        cfg={"sensitivity_dir": str(sdir_2gpu), "model_settings": None},
        gen=gen0_2,
        am_kw=am_kw_2,
        pm_fmt="2.0-dev",
        verify_lowbit_ctx={
            "text_dir": str(cdir),
            "device": "cuda:0",
            "gpus": ["0", "1"],
            "ram_env": {},
            "single_node": False,
            "seed": "0",
            "offload_argv": [],
        },
        single_gpu_env=gpu_env("0"),
        run_stage_fn=run_stage,
        spawn_stage_fn=spawn_stage,
        terminate_procs_fn=terminate_procs,
        gpu_env_fn=gpu_env,
    )

    doc_1 = json.loads((sdir_1gpu / "sensitivity.json").read_text(encoding="utf-8"))
    doc_2 = json.loads((sdir_2gpu / "sensitivity.json").read_text(encoding="utf-8"))
    for uid, w_t in targets:
        assert uid in doc_2["lowbit_verified_units"] and w_t in doc_2["lowbit_verified_units"][uid]
        m1 = doc_1["lowbit_verified_units"][uid][w_t]["measured_kl"]
        m2 = doc_2["lowbit_verified_units"][uid][w_t]["measured_kl"]
        assert m2 == pytest.approx(m1, rel=1e-4, abs=1e-6), f"2-GPU vs 1-GPU mismatch on {uid}@{w_t}: {m2} != {m1}"
    # Confirm temporary clean_cache and shard dirs were cleaned up
    assert not list(sdir_2gpu.glob(".verify_lowbit_*"))
    assert gen_after_2["width_map"]["groups"]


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
    g_bpw_low = automap.generate(mdir, bpw=1.5, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True)
    assert g_bpw_low["summary"]["head_width"] in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6")
    assert abs(g_bpw_low["summary"]["predicted_bpw"] - 1.5) < 0.08

    match_gb = g_bpw_low["summary"]["gpu_weights_gb"]
    g_size_low = automap.generate(mdir, target_gb=match_gb, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True)
    assert g_size_low["summary"]["head_width"] in ("fq4", "fq4p5", "fq5", "fq5p5", "fq6")
    assert g_bpw_low["summary"]["head_width"] == g_size_low["summary"]["head_width"]

    # High bitrate (--bpw 5.0) keeps lm_head at plain8 consistently with matching --target-gb
    g_bpw_hi = automap.generate(mdir, bpw=5.0, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True)
    assert g_bpw_hi["summary"]["head_width"] == "plain8"
    g_size_hi = automap.generate(
        mdir, target_gb=g_bpw_hi["summary"]["gpu_weights_gb"], fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, allow_lowbit=True,
    )
    assert g_size_hi["summary"]["head_width"] == "plain8"

    # alloc="fast" keeps lm_head at plain8; explicit --role-widths lm_head=fq6 overrides
    g_fast = automap.generate(mdir, bpw=1.5, fmt="2.0-dev", alloc="fast", allow_lowbit=True)
    assert g_fast["summary"]["head_width"] == "plain8"
    g_pin = automap.generate(mdir, bpw=1.5, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, role_widths=["lm_head=fq6"], allow_lowbit=True)
    assert g_pin["summary"]["head_width"] == "fq6"

    # Frozen FITQ 1.0 under --bpw stays 100% untouched (plain8)
    sdir10 = tmp_path / "sens_h10"
    sdir10.mkdir()
    wm10 = probe_math.width_mse_map("1.0")
    info10 = automap.inspect_model(mdir, fmt="1.0")
    units10 = {u.uid: {w: float(wm10[w]) * 10.0 for w in automap.WIDTH_ORDER} for u in info10["units"]}
    units10["head"] = {"t6": 1.0e-4, "8": 0.0}
    (sdir10 / "sensitivity.json").write_text(
        json.dumps({"format": "fitq-sensitivity/1", "fitq_format": "1.0", "units": units10}),
        encoding="utf-8",
    )
    g10 = automap.generate(mdir, bpw=2.5, fmt="1.0", alloc="sensitivity", sensitivity_dir=sdir10, allow_lowbit=True)
    assert g10["summary"]["head_width"] == "plain8"


def test_dense_floorless_fast_and_balanced_2p00_no_middle_starvation(tmp_path: Path):
    """FITQ 2.0-dev Dense alloc='fast' (used by fast & balanced) drops legacy fq3p5 floors and uses
    monotonic exp(0.6*(d-0.5)) depth weighting so 2.00 bpw never starves middle MLPs to fq0p5."""
    mdir = _make_stub_dense(tmp_path / "dense_8l", n_layers=8, D=512, I=2048)
    cdir = _make_prebuilt_calib(tmp_path / "calib_d8")
    out = tmp_path / "out_d8"

    g20 = automap.generate(mdir, bpw=2.0, fmt="2.0-dev", alloc="fast", allow_lowbit=True)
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

    p_bal_leg = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "2.0", "--sensitivity-method", "legacy",
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert [s["name"] for s in p_bal_leg["stages"]] == ["hout", "convert", "verify"]

    p_fc = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(mdir), str(out), "--bpw", "2.0", "--fast-conversion", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    s_fc = [s["name"] for s in p_fc["stages"]]
    assert s_fc == ["hout", "convert", "verify"]
    assert p_fc["effort"] == "fast"
