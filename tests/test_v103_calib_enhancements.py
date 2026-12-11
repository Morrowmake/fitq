# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for SSM/GDN conv1d seam hygiene and fitq calib-build."""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from fitq.text import calib_build as fq_cb
from fitq.text import ingest as fq_ingest
from fitq.text import schema as fq_schema


def test_conv1d_seam_width_detection_stitched_and_single_doc_hygiene():
    q4_cfg = {
        "model_type": "qwen4_moe",
        "text_config": {"layer_types": ["linear_attention", "full_attention"], "ple_conv_kernel_size": 4},
    }
    llama_cfg = {"model_type": "llama", "hidden_size": 256}
    assert fq_schema.detect_conv_seam_width(q4_cfg) == 4
    assert fq_schema.detect_conv_seam_width(llama_cfg) == 1

    class _WordTok:
        eos_token_id = 99

        def encode(self, txt, add_special_tokens=False):
            return [10 + i for i, _ in enumerate(txt.split())]

    tok = _WordTok()
    docs = ["a b c d e f", "g h i j k l", "m n o p q r"]
    rows1, masks1, _, _, _ = fq_ingest._pack_single_bucket(
        docs, tok, seq_len=16, eos_id=99, rng=random.Random(0), prefer_unbroken=False, conv_seam_width=1
    )
    rows4, masks4, _, _, _ = fq_ingest._pack_single_bucket(
        docs, tok, seq_len=16, eos_id=99, rng=random.Random(0), prefer_unbroken=False, conv_seam_width=4
    )
    assert rows1 == rows4
    # Token 6 is EOS (False in both); tokens 7, 8, 9 are first 3 tokens of doc2 -> masked False only when seam=4
    assert rows4[0][6] == 99
    assert masks1[0][6] is False and masks1[0][7:10] == [True, True, True]
    assert masks4[0][6:10] == [False, False, False, False]
    assert masks4[0][10] is True

    # v1.0.3 single-doc varlen mode must remain completely untouched by conv_seam_width (no cross-doc seams)
    sd_rows1, sd_masks1, _, _, sd_lens1 = fq_ingest._pack_single_bucket(
        docs, tok, seq_len=16, eos_id=99, rng=random.Random(0), pack_mode="single-doc", conv_seam_width=1
    )
    sd_rows4, sd_masks4, _, _, sd_lens4 = fq_ingest._pack_single_bucket(
        docs, tok, seq_len=16, eos_id=99, rng=random.Random(0), pack_mode="single-doc", conv_seam_width=4
    )
    assert sd_rows1 == sd_rows4
    assert sd_masks1 == sd_masks4
    assert sd_lens1 == sd_lens4 == [6, 6, 6]
    assert sd_masks4[0][:6] == [True] * 6 and sd_masks4[0][6:] == [False] * 10


def test_calib_build_stage0_ppl_leak_guard_and_submodular_selection(tmp_path: Path):
    # Synthetic MoE + linear_attention model for zero-VRAM Stage 0 diagnostics
    mdir = tmp_path / "synth_moe"
    mdir.mkdir()
    (mdir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "num_hidden_layers": 2,
                    "hidden_size": 32,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 16,
                    "indexer_budget": 2048,
                    "indexer_compress_ratio": 4,
                    "layer_types": ["linear_attention", "qwen_sparse_attention"],
                    "ple_conv_kernel_size": 4,
                },
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.language_model.layers.0.linear_attn.A_log": np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float32),
            "model.language_model.layers.0.mlp.gate.weight": np.random.RandomState(0).randn(4, 32).astype(np.float32),
            "model.language_model.layers.1.mlp.gate.weight": np.random.RandomState(1).randn(4, 32).astype(np.float32),
        },
        str(mdir / "model.safetensors"),
    )

    contract = fq_cb.inspect_stage0_contract(mdir)
    assert contract["sparse_attention_threshold"] == 2051
    assert contract["recommended_seq_len"] == 4096
    assert contract["ssm_or_linear_attn"]["has_recurrent_layers"] is True
    assert contract["conv_seam_width_recommended"] == 4
    assert contract["gdn_a_log_horizons"]["layers_with_a_log"] == 1
    assert contract["router_gate_geometry"]["layers_inspected"] == 2

    # Leak guard catches exact & shingle overlap against eval file
    eval_p = tmp_path / "eval.jsonl"
    leaked_txt = " ".join(f"tok{i}" for i in range(40))
    clean_txt = " ".join(f"clean{i}" for i in range(40))
    eval_p.write_text(json.dumps({"text": leaked_txt}) + "\n", encoding="utf-8")
    kept, guard = fq_cb.dedup_candidates_against_eval(
        [{"text": leaked_txt, "category": "code"}, {"text": clean_txt, "category": "code"}],
        [eval_p],
    )
    assert len(kept) == 1 and kept[0]["text"] == clean_txt
    assert guard["filtered_candidates"] == 1
    assert guard["hits"] == 0

    # PPL gate parsing + submodular router-coverage selector
    assert fq_cb.parse_ppl_gate("0.5,4.5") == (0.5, 4.5)
    assert fq_cb.parse_ppl_gate("off") is None
    rc = torch.zeros((6, 2, 4), dtype=torch.int32)
    for i in range(6):
        rc[i, :, i % 4] = 100
    sel = fq_cb.select_submodular_coverage(
        rc,
        ["code", "stem", "chat", "agentic", "long_context", "structured"],
        base_rows=2,
        pool_rows=2,
        cover_n=200,
    )
    assert len(sel["base_indices"]) == 2
    assert len(sel["pool_indices"]) == 2
    assert len(set(sel["selected_indices"])) == 4

    # CLI dispatch `python -m fitq calib-build --stage0-only`
    out_dir = tmp_path / "cb_out"
    r = subprocess.run(
        [sys.executable, "-m", "fitq", "calib-build", "--model", str(mdir), "--out", str(out_dir), "--stage0-only"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"stdout={r.stdout}\nstderr={r.stderr}"
    assert (out_dir / "calib_contract.json").is_file()
