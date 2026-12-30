# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for the unified FITQ 2.0 component CLI (--table, --drafter/--mtp, --vision, fitq drafter)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from fitq import plan as fq_plan
from fitq import quantize as fq
from fitq.budget import automap
from fitq.convert import cli_args, drafter as fq_drafter
from fitq.format.header import classify_shard_group
from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor, SignVector
from tests.test_all_adapters_fitq2 import _make_tiny_qwen35_moe_dir


def _make_model_dir(
    root: Path,
    *,
    with_table: bool = False,
    table_dtype: str = "F8_E4M3",
    with_vision: bool = False,
    with_mtp: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 128,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
    }
    for l in range(2):
        p = f"model.layers.{l}"
        tensors[f"{p}.self_attn.q_proj.weight"] = torch.randn(64, 64, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.k_proj.weight"] = torch.randn(32, 64, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.v_proj.weight"] = torch.randn(32, 64, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.o_proj.weight"] = torch.randn(64, 64, dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate_proj.weight"] = torch.randn(128, 64, dtype=torch.bfloat16)
        tensors[f"{p}.mlp.up_proj.weight"] = torch.randn(128, 64, dtype=torch.bfloat16)
        tensors[f"{p}.mlp.down_proj.weight"] = torch.randn(64, 128, dtype=torch.bfloat16)
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
    if with_table:
        if table_dtype == "F8_E4M3":
            tbl = torch.randn(256, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        else:
            tbl = torch.randn(256, 64, dtype=torch.bfloat16)
        tensors["model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"] = tbl
    if with_vision:
        tensors["model.visual.blocks.0.attn.qkv.weight"] = torch.randn(64, 64, dtype=torch.bfloat16)
        tensors["model.visual.blocks.0.attn.qkv.bias"] = torch.zeros(64, dtype=torch.bfloat16)
        tensors["model.visual.patch_embed.proj.weight"] = torch.randn(64, 3, 2, 2, dtype=torch.bfloat16)
    if with_mtp:
        tensors["mtp.fc.weight"] = torch.randn(64, 128, dtype=torch.bfloat16)
        tensors["mtp.layers.0.mlp.gate_proj.weight"] = torch.randn(128, 64, dtype=torch.bfloat16)
    save_file(tensors, str(root / "model.safetensors"))
    return root


def test_table_required_on_convert_when_model_has_table_and_not_when_absent(tmp_path: Path):
    m_tbl = _make_model_dir(tmp_path / "m_tbl", with_table=True, table_dtype="F8_E4M3")
    m_plain = _make_model_dir(tmp_path / "m_plain", with_table=False)

    # Non-table model: --table NOT required
    a_ok = fq.parser().parse_args([str(m_plain), str(tmp_path / "o_plain"), "--bpw", "4", "--device", "cpu", "--dry-run"])
    plan_plain = fq.build_plan(a_ok)
    assert plan_plain["vision"] == "fq6"
    assert plan_plain["mtp"] == "fq6"

    # Table model without --table: MUST refuse with actionable dtype + size guidance (RED control)
    a_missing = fq.parser().parse_args([str(m_tbl), str(tmp_path / "o_tbl"), "--bpw", "4", "--device", "cpu", "--dry-run"])
    with pytest.raises(fq.QuantizeError, match=r"(?s)F8_E4M3.*--table exact.*--table int8.*--table fq4"):
        fq.build_plan(a_missing)

    # Table model with --table exact or --table int8: succeeds and maps int8 -> int8row
    for flag_val, driver_val in (("exact", "exact"), ("int8", "int8row"), ("fq4", "fq4")):
        a_exp = fq.parser().parse_args([
            str(m_tbl), str(tmp_path / f"o_{flag_val}"), "--bpw", "4", "--table", flag_val,
            "--device", "cpu", "--dry-run",
        ])
        p = fq.build_plan(a_exp)
        conv_stage = next(s for s in p["stages"] if s["name"] == "convert")
        argv = conv_stage["argv"]
        assert argv[argv.index("--table") + 1] == driver_val

    # fitq plan (read-only preview) still works without --table on a table model, auto-previewing exact for FP8
    p_preview = fq_plan.compute_plan(m_tbl, fq_plan.parse_targeting_options(
        fq_plan.parser().parse_args([str(m_tbl), "--bpw", "4"])
    ))
    assert p_preview["summary"]["table_mode"] == "exact"


def test_unified_drafter_and_vision_defaults_and_int8_auto_mapping(tmp_path: Path):
    m = _make_tiny_qwen35_moe_dir(tmp_path / "m_vlm")   # vision tower and a drafter that its settings calibrate

    # Default --drafter and --vision are both fq6
    a_def = fq.parser().parse_args([str(m), str(tmp_path / "o_def"), "--bpw", "4", "--device", "cpu", "--dry-run"])
    p_def = fq.build_plan(a_def)
    conv_argv = next(s for s in p_def["stages"] if s["name"] == "convert")["argv"]
    assert conv_argv[conv_argv.index("--vision") + 1] == "fq6"
    assert conv_argv[conv_argv.index("--mtp") + 1] == "fq6"

    # --drafter int8 / --vision int8 / --head int8 map to plain8 on linears; --embedding int8 maps to int8row
    a_i8 = fq.parser().parse_args([
        str(m), str(tmp_path / "o_i8"), "--bpw", "4",
        "--drafter", "int8", "--vision", "int8", "--head", "int8", "--embedding", "int8",
        "--device", "cpu", "--dry-run",
    ])
    p_i8 = fq.build_plan(a_i8)
    conv_i8 = next(s for s in p_i8["stages"] if s["name"] == "convert")["argv"]
    assert conv_i8[conv_i8.index("--vision") + 1] == "plain8"
    assert conv_i8[conv_i8.index("--mtp") + 1] == "plain8"
    assert conv_i8[conv_i8.index("--head") + 1] == "plain8"
    assert "--embedding" not in conv_i8  # int8 maps to default int8row

    # Backwards-compat --mtp exact / --mtp keep / --mtp omit still work
    for raw_val, expected_driver in (("exact", "exact"), ("asshipped", "exact"), ("omit", "omit"), ("keep", "fq6")):
        a_m = fq.parser().parse_args([
            str(m), str(tmp_path / f"o_{raw_val}"), "--bpw", "4", "--mtp", raw_val, "--device", "cpu", "--dry-run",
        ])
        pm = fq.build_plan(a_m)
        cm = next(s for s in pm["stages"] if s["name"] == "convert")["argv"]
        assert cm[cm.index("--mtp") + 1] == expected_driver

    # The generic HF settings have no drafting pass: the drafter stays exact, a code for it is refused
    m_gen = _make_model_dir(tmp_path / "m_generic", with_mtp=True)
    argv_gen = [str(m_gen), str(tmp_path / "o_gen"), "--bpw", "4", "--device", "cpu", "--dry-run"]
    assert fq.build_plan(fq.parser().parse_args(argv_gen))["mtp"] == "exact"
    with pytest.raises(fq.QuantizeError, match="no drafting pass"):
        fq.build_plan(fq.parser().parse_args([*argv_gen, "--drafter", "fq6"]))


def test_vision_records_fq6_int8_exact_and_shard_group():
    w16 = torch.randn(32, 32, dtype=torch.bfloat16)
    w_odd = torch.randn(30, 32, dtype=torch.bfloat16)
    conv = torch.randn(32, 3, 2, 2, dtype=torch.bfloat16)

    # fq6 on 16-aligned 2D weight emits [SignVector, PackedTensor] with role="vision" & VISION.in.* key
    recs_fq6 = cli_args.vision_records("model.visual.blocks.0.attn.qkv.weight", w16, "fq6")
    assert len(recs_fq6) == 2
    sv, pk = recs_fq6
    assert isinstance(sv, SignVector)
    assert isinstance(pk, PackedTensor)
    assert pk.role == "vision"
    assert pk.code["code"] == "fq6"
    assert pk.sign_in == sv.key
    assert sv.key.startswith("VISION.in.")
    assert classify_shard_group(sv.key, {"kind": "signs", "role": "signs"}) == "vision"
    assert classify_shard_group(pk.name, {"kind": "packed", "role": "vision", "sign_in": sv.key}) == "vision"

    # Non-16-aligned 2D & 4D conv stay ExactTensor under fq6
    assert isinstance(cli_args.vision_records("model.visual.odd.weight", w_odd, "fq6")[0], ExactTensor)
    assert isinstance(cli_args.vision_records("model.visual.patch_embed.proj.weight", conv, "fq6")[0], ExactTensor)

    # int8 maps to Plain8Tensor (FP32 s_row) on 16-aligned 2D weights, ExactTensor on odd/conv
    rec_i8 = cli_args.vision_records("model.visual.blocks.0.attn.qkv.weight", w16, "int8")
    assert len(rec_i8) == 1 and isinstance(rec_i8[0], Plain8Tensor)
    assert rec_i8[0].s_row.dtype == torch.float32
    assert isinstance(cli_args.vision_records("model.visual.odd.weight", w_odd, "int8")[0], ExactTensor)


def test_standalone_drafter_accepts_exact_and_int8():
    ap = fq_drafter.parser()
    for mode in ("exact", "int8", "plain8", "fq6", "fq5", "fq4"):
        ns = ap.parse_args(["src", "tgt", "out", "--linear", mode])
        assert ns.linear == mode
    ns_def = ap.parse_args(["src", "tgt", "out"])
    assert ns_def.linear == "int8"
