# SPDX-License-Identifier: Apache-2.0
"""Tests for exposing --table {int8row,t4,t6,exact} on fitq plan and fitq quantize."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from fitq import plan as fitq_plan
from fitq import quantize as fitq_quantize
from fitq.budget import automap


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header: dict[str, object] = {}
    off = 0
    for name, (dtype, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        bpe = 2 if dtype in ("BF16", "F16") else 4
        nb = n * bpe
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)


def _make_fake_ple_model(tmp_path: Path) -> Path:
    mdir = tmp_path / "fake_ple"
    mdir.mkdir()
    cfg = {
        "model_type": "qwen2",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 512,
        "tie_word_embeddings": False,
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": ("BF16", [512, 256]),
        "lm_head.weight": ("BF16", [512, 256]),
        "model.norm.weight": ("BF16", [256]),
        # Host-side PLE n-gram table shard (100,000 rows x 128 cols = 12.8M params)
        "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": ("BF16", [100000, 128]),
    }
    for l in range(2):
        p = f"model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = ("BF16", [256])
        tensors[f"{p}.post_attention_layernorm.weight"] = ("BF16", [256])
        tensors[f"{p}.self_attn.q_proj.weight"] = ("BF16", [256, 256])
        tensors[f"{p}.self_attn.k_proj.weight"] = ("BF16", [128, 256])
        tensors[f"{p}.self_attn.v_proj.weight"] = ("BF16", [128, 256])
        tensors[f"{p}.self_attn.o_proj.weight"] = ("BF16", [256, 256])
        tensors[f"{p}.mlp.gate_proj.weight"] = ("BF16", [512, 256])
        tensors[f"{p}.mlp.up_proj.weight"] = ("BF16", [512, 256])
        tensors[f"{p}.mlp.down_proj.weight"] = ("BF16", [256, 512])
    _write_fake_safetensors(mdir / "model.safetensors", tensors)
    return mdir


def test_automap_table_modes_resize_host_table_and_disk_only(tmp_path):
    mdir = _make_fake_ple_model(tmp_path)
    r_int8 = automap.generate(mdir, bpw=4.0, table="int8row")["summary"]
    r_fq4 = automap.generate(mdir, bpw=4.0, table="fq4")["summary"]
    r_fq6 = automap.generate(mdir, bpw=4.0, table="fq6")["summary"]
    r_exact = automap.generate(mdir, bpw=4.0, table="exact")["summary"]

    assert r_int8["has_table"] is True
    assert r_int8["table_mode"] == "int8row"
    assert r_fq4["table_mode"] == "fq4"
    assert r_fq6["table_mode"] == "fq6"
    assert r_exact["table_mode"] == "exact"

    # Host table bytes strictly ordered: fq4 < fq6 < int8row < exact, while GPU text VRAM stays identical
    assert r_fq4["host_table_gb"] < r_fq6["host_table_gb"] < r_int8["host_table_gb"] < r_exact["host_table_gb"]
    assert r_fq4["disk_gb"] < r_int8["disk_gb"] < r_exact["disk_gb"]
    assert r_fq4["text_gpu_vram_gib"] == r_int8["text_gpu_vram_gib"] == r_exact["text_gpu_vram_gib"]

    # Planted fault: invalid --table mode must fail loudly
    with pytest.raises(automap.AutoMapError, match="--table"):
        automap.generate(mdir, bpw=4.0, table="int4bogus")


def test_plan_and_quantize_forward_table_option_and_signature(tmp_path, capsys):
    mdir = _make_fake_ple_model(tmp_path)
    rc = fitq_plan.main(["--model", str(mdir), "--bpw", "4.0", "--table", "fq4", "--json"])
    assert rc == 0
    s = json.loads(capsys.readouterr().out)["summary"]
    assert s["table_mode"] == "fq4"

    # Table model without --table must refuse loudly on fitq convert
    with pytest.raises(fitq_quantize.QuantizeError, match="--table"):
        fitq_quantize.build_plan(
            fitq_quantize.parser().parse_args([
                "--model", str(mdir), "--out", str(tmp_path / "o0"), "--bpw", "4.0",
            ])
        )

    p_int8 = fitq_quantize.build_plan(
        fitq_quantize.parser().parse_args([
            "--model", str(mdir), "--out", str(tmp_path / "o1"), "--bpw", "4.0",
            "--table", "int8",
        ])
    )
    p_fq4 = fitq_quantize.build_plan(
        fitq_quantize.parser().parse_args([
            "--model", str(mdir), "--out", str(tmp_path / "o1"), "--bpw", "4.0",
            "--table", "fq4",
        ])
    )
    conv_int8 = [st for st in p_int8["stages"] if st["name"] == "convert"][0]["argv"]
    conv_fq4 = [st for st in p_fq4["stages"] if st["name"] == "convert"][0]["argv"]
    assert conv_int8[conv_int8.index("--table") + 1] == "int8row"
    assert conv_fq4[conv_fq4.index("--table") + 1] == "fq4"
    assert fitq_quantize.plan_signature(p_int8) != fitq_quantize.plan_signature(p_fq4)
