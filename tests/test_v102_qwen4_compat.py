# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for Qwen4 reasoning_effort compatibility, transformers>=5.27 indexer_mask, and QSA sparse defaults."""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from fitq import quantize as fq_quantize
from fitq.budget import auto_sensitivity as fq_sens
from fitq.convert.families import qwen4x
from fitq.text import ingest as fq_ingest
from fitq.text import schema as fq_schema
from fitq.text import self_calib as fq_sc


def test_qwen4_exp_json_effort_switch_excludes_invalid_medium():
    spec_path = Path(__file__).resolve().parents[1] / "fitq" / "format" / "models" / "qwen4_exp.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    es = spec["chat_template"]["effort_switch"]
    assert es["name"] == "reasoning_effort"
    assert "medium" not in es["values"]
    assert es["values"] == ["xhigh", "high", "low"]
    assert es["default"] == "xhigh"


def test_self_calib_resolve_effort_map_and_preserve_thinking():
    # Default OpenAI map remains unchanged
    assert fq_sc.resolve_effort_map() == {"max": "high", "med": "medium", "low": "low"}
    assert fq_sc.thinking_request_kwargs("med") == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "medium",
    }

    # Qwen4 effort_switch values map max->xhigh, med->high, low->low
    q4_map = fq_sc.resolve_effort_map(["xhigh", "high", "low"])
    assert q4_map == {"max": "xhigh", "med": "high", "low": "low"}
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


def test_ingest_forwards_reasoning_effort_and_propagates_strict_value_error():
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
    out = fq_ingest._render_record_text(rec_ok, tok)
    assert out == "rendered:True:xhigh:True"
    assert seen[-1]["reasoning_effort"] == "xhigh"
    assert seen[-1]["preserve_thinking"] is True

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


def test_qwen4x_indexer_mask_handles_missing_block_topk(monkeypatch):
    """transformers>=5.27 removed ix.block_topk; indexer_mask falls back to token_budget // compress_ratio."""
    def _fake_rot(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        return q if k is None else (q, k)

    monkeypatch.setattr(qwen4x, "M", lambda: types.SimpleNamespace(apply_rotary_pos_emb=_fake_rot))

    B, S, H, d, cr, budget = 1, 24, 2, 4, 4, 8
    qk = torch.randn(B, S, (H + 1) * d)
    cos = torch.ones(B, S, d)
    sin = torch.zeros(B, S, d)

    def _mk_ix(with_attr: bool):
        ns = types.SimpleNamespace(
            compress_ratio=cr,
            token_budget=budget,
            index_head_dim=d,
            index_n_heads=H,
            index_kv_heads=1,
            q_layernorm=lambda x: x,
            k_layernorm=lambda x: x,
        )
        if with_attr:
            ns.block_topk = budget // cr
        return ns

    m_old = qwen4x.indexer_mask(_mk_ix(True), qk, cos, sin, qchunk=8)
    m_new = qwen4x.indexer_mask(_mk_ix(False), qk, cos, sin, qchunk=8)
    assert m_old is not None and m_new is not None
    assert torch.equal(m_old, m_new)


def test_qsa_sparse_threshold_and_auto_defaults(tmp_path: Path):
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

    # Non-QSA dry-run still resolves --seq-len auto -> 2048
    m_q3 = tmp_path / "tiny_q3"
    m_q3.mkdir()
    (m_q3 / "config.json").write_text(
        json.dumps({
            "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
            "num_hidden_layers": 1, "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 32,
            "vocab_size": 256, "tie_word_embeddings": True,
        }),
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
        str(m_q3 / "model.safetensors"),
    )
    args = fq_quantize.parser().parse_args([
        "--model", str(m_q3), "--bpw", "4.0", "--out", str(tmp_path / "out"), "--dry-run",
    ])
    plan = fq_quantize.build_plan(args)
    ing = next(s for s in plan["stages"] if s["name"] == "ingest")
    assert ing["config"]["seq_len"] == 2048
