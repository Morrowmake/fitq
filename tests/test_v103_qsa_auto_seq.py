# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for QSA sparse-attention auto seq_len / max_tokens guards and per-record thinking metadata."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from fitq import quantize as fq_quantize
from fitq.budget import auto_sensitivity as fq_sens
from fitq.text import ingest as fq_ingest
from fitq.text import schema as fq_schema
from fitq.text import self_calib as fq_sc


def _write_tiny_qwen3(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "num_hidden_layers": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 256,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.embed_tokens.weight": np.zeros((256, 64), dtype=np.float16),
            "model.norm.weight": np.ones((64,), dtype=np.float16),
            "model.layers.0.input_layernorm.weight": np.ones((64,), dtype=np.float16),
            "model.layers.0.post_attention_layernorm.weight": np.ones((64,), dtype=np.float16),
            "model.layers.0.self_attn.q_proj.weight": np.zeros((64, 64), dtype=np.float16),
            "model.layers.0.self_attn.k_proj.weight": np.zeros((64, 64), dtype=np.float16),
            "model.layers.0.self_attn.v_proj.weight": np.zeros((64, 64), dtype=np.float16),
            "model.layers.0.self_attn.o_proj.weight": np.zeros((64, 64), dtype=np.float16),
            "model.layers.0.mlp.gate_proj.weight": np.zeros((128, 64), dtype=np.float16),
            "model.layers.0.mlp.up_proj.weight": np.zeros((128, 64), dtype=np.float16),
            "model.layers.0.mlp.down_proj.weight": np.zeros((64, 128), dtype=np.float16),
        },
        str(model_dir / "model.safetensors"),
    )
    return model_dir


def test_qsa_sparse_threshold_and_recommended_seq_len(tmp_path: Path):
    q4_cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "layer_types": ["linear_attention", "qwen_sparse_attention"],
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
        },
    }
    assert fq_schema.detect_sparse_attention_threshold(q4_cfg) == 2051
    assert fq_schema.recommended_seq_len(q4_cfg) == 4096

    dense_cfg = {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 256}
    assert fq_schema.detect_sparse_attention_threshold(dense_cfg) is None
    assert fq_schema.recommended_seq_len(dense_cfg) == 2048

    m_q4 = tmp_path / "q4_cfg_only"
    m_q4.mkdir()
    (m_q4 / "config.json").write_text(json.dumps(q4_cfg), encoding="utf-8")
    assert fq_sens._resolve_sensitivity_max_tokens("auto", m_q4, available_seq_len=4096) > 2051
    assert fq_sens._resolve_sensitivity_max_tokens("auto", m_q4, available_seq_len=2048) == 2048
    assert fq_sens._resolve_sensitivity_max_tokens("auto", tmp_path / "missing", available_seq_len=4096) == 1024
    assert fq_sens._resolve_sensitivity_max_tokens(512, m_q4, available_seq_len=4096) == 512

    with pytest.raises(fq_sens.AutoSensitivityError, match="--max-tokens"):
        fq_sens._resolve_sensitivity_max_tokens(1, m_q4)
    with pytest.raises(fq_sens.AutoSensitivityError, match="--max-tokens"):
        fq_sens._resolve_sensitivity_max_tokens("invalid", m_q4)


def test_quantize_auto_seq_len_preserves_non_qsa_and_guards_qsa(tmp_path: Path):
    # Non-QSA dry-run resolves --seq-len auto -> unchanged 2048 default
    m_q3 = _write_tiny_qwen3(tmp_path / "tiny_q3")
    args = fq_quantize.parser().parse_args(
        ["--model", str(m_q3), "--bpw", "4.0", "--out", str(tmp_path / "out_q3"), "--dry-run"]
    )
    plan = fq_quantize.build_plan(args)
    ing = next(s for s in plan["stages"] if s["name"] == "ingest")
    assert ing["config"]["seq_len"] == 2048
    sens = next(s for s in plan["stages"] if s["name"] == "sensitivity")
    assert "--max-tokens" not in sens["argv"]

    # Explicit --sensitivity-max-tokens forwards cleanly
    args_smt = fq_quantize.parser().parse_args(
        [
            "--model", str(m_q3), "--bpw", "4.0", "--out", str(tmp_path / "out_smt"),
            "--sensitivity-max-tokens", "768", "--dry-run",
        ]
    )
    plan_smt = fq_quantize.build_plan(args_smt)
    sens_smt = next(s for s in plan_smt["stages"] if s["name"] == "sensitivity")
    assert "--max-tokens" in sens_smt["argv"]
    assert sens_smt["argv"][sens_smt["argv"].index("--max-tokens") + 1] == "768"

    # QSA sparse-attention model resolves --seq-len auto -> 4096 and passes --max-tokens auto
    m_qsa = _write_tiny_qwen3(tmp_path / "tiny_qsa")
    cfg = json.loads((m_qsa / "config.json").read_text(encoding="utf-8"))
    cfg["layer_types"] = ["qwen_sparse_attention"]
    cfg["indexer_budget"] = 2048
    cfg["indexer_compress_ratio"] = 4
    (m_qsa / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    args_qsa = fq_quantize.parser().parse_args(
        ["--model", str(m_qsa), "--bpw", "4.0", "--out", str(tmp_path / "out_qsa"), "--dry-run"]
    )
    plan_qsa = fq_quantize.build_plan(args_qsa)
    ing_qsa = next(s for s in plan_qsa["stages"] if s["name"] == "ingest")
    assert ing_qsa["config"]["seq_len"] == 4096
    sens_qsa = next(s for s in plan_qsa["stages"] if s["name"] == "sensitivity")
    assert "--max-tokens" in sens_qsa["argv"]
    assert sens_qsa["argv"][sens_qsa["argv"].index("--max-tokens") + 1] == "auto"


def test_self_calib_preserve_thinking_cli_and_kwargs():
    q4_map = fq_sc.resolve_effort_map(["xhigh", "high", "low"])
    assert fq_sc.thinking_request_kwargs("max", effort_map=q4_map, preserve_thinking=True) == {
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        "reasoning_effort": "xhigh",
    }
    assert fq_sc.thinking_request_kwargs("med", effort_map=q4_map, preserve_thinking=False) == {
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False},
        "reasoning_effort": "high",
    }
    assert fq_sc.thinking_request_kwargs("off", effort_map=q4_map, preserve_thinking=False) == {
        "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": False},
    }
    # Default preserve_thinking=None omits the key identically to v1.0.3
    assert fq_sc.thinking_request_kwargs("med", effort_map=q4_map) == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "high",
    }

    p = fq_sc._build_parser()
    base_argv = ["--base-url", "http://localhost:8000", "--model", "m", "--out", "o.jsonl"]
    assert p.parse_args(base_argv).preserve_thinking is None
    assert p.parse_args([*base_argv, "--preserve-thinking"]).preserve_thinking is True
    assert p.parse_args([*base_argv, "--no-preserve-thinking"]).preserve_thinking is False


def test_ingest_forwards_reasoning_effort_and_preserve_thinking(tmp_path: Path):
    seen: list[dict] = []

    class _StrictQwen4Tok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
            seen.append(dict(kw))
            re_val = kw.get("reasoning_effort")
            if re_val is not None and re_val not in ("xhigh", "high", "low", "off"):
                raise ValueError(f"invalid reasoning_effort={re_val!r}")
            return f"rendered:{kw.get('enable_thinking')}:{re_val}:{kw.get('preserve_thinking')}"

    tok = _StrictQwen4Tok()
    rec_ok = {
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
        "reasoning_effort": "xhigh",
        "preserve_thinking": True,
    }
    assert fq_ingest._render_record_text(rec_ok, tok) == "rendered:True:xhigh:True"
    assert seen[-1]["reasoning_effort"] == "xhigh"
    assert seen[-1]["preserve_thinking"] is True

    # End-to-end JSONL -> StructuredDoc -> _render_structured_doc forwarding
    jp = tmp_path / "rec.jsonl"
    jp.write_text(json.dumps(rec_ok) + "\n", encoding="utf-8")
    sdocs = fq_ingest._read_jsonl_structured(jp, "chat")
    assert len(sdocs) == 1
    assert sdocs[0].reasoning_effort == "xhigh"
    assert sdocs[0].preserve_thinking is True
    assert fq_ingest._render_structured_doc(sdocs[0], tok) == "rendered:True:xhigh:True"

    rec_bad = {
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
        "reasoning_effort": "medium",
    }
    with pytest.raises(ValueError, match="invalid reasoning_effort"):
        fq_ingest._render_record_text(rec_bad, tok)

    # Tokenizer that does not accept reasoning_effort falls back cleanly on TypeError
    class _BasicTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False):
            return f"basic:{enable_thinking}"

    assert fq_ingest._render_record_text(rec_ok, _BasicTok()) == "basic:True"
