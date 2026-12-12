# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for v1.0.4 safe cherry-picks from PR #28 (conv1d seam masking, opt-in auto seq/sens, thinking controls)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fitq import quantize as fitq_quantize
from fitq.budget import auto_sensitivity
from fitq.text import ingest as text_ingest
from fitq.text import kl_mask as text_kl_mask
from fitq.text import schema as text_schema
from fitq.text import self_calib as sc


def test_generic_conv1d_seam_detection_and_masking():
    """conv_seam_width detects recurrent/linear-attention conv1d kernels from generic config keys and masks k-1 post-EOS tokens."""
    dense_cfg = {"model_type": "generic_dense", "num_hidden_layers": 2, "hidden_size": 64}
    assert text_schema.detect_ssm_or_linear_attention(dense_cfg) == (False, [])
    assert text_schema.detect_conv_seam_width(dense_cfg) == 1

    conv_cfg = {
        "model_type": "generic_hybrid",
        "text_config": {
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
        },
    }
    is_ssm, reasons = text_schema.detect_ssm_or_linear_attention(conv_cfg)
    assert is_ssm and any("linear_conv_kernel_dim=4" in r for r in reasons)
    assert text_schema.detect_conv_seam_width(conv_cfg) == 4

    # pack_stream_docs_guarded with conv_seam_width=1 vs 4 on stitched docs
    docs = [
        ([10, 11, 12, 13], [True, True, True, True], False),
        ([20, 21, 22, 23, 24, 25], [True, True, True, True, True, True], False),
    ]
    rows_1, masks_1, _ = text_kl_mask.pack_stream_docs_guarded(docs, seq_len=11, eos_id=0, tok=None, conv_seam_width=1)
    rows_4, masks_4, _ = text_kl_mask.pack_stream_docs_guarded(docs, seq_len=11, eos_id=0, tok=None, conv_seam_width=4)
    assert rows_1 == rows_4 == [[10, 11, 12, 13, 0, 20, 21, 22, 23, 24, 25]]
    assert masks_1 == [[True, True, True, True, False, True, True, True, True, True, True]]
    # First conv_seam_width - 1 = 3 tokens of the stitched second doc (indices 5, 6, 7) are masked False!
    assert masks_4 == [[True, True, True, True, False, False, False, False, True, True, True]]


def test_sparse_attention_threshold_opt_in_auto_and_explicit_defaults(tmp_path: Path, capsys):
    """Generic config-key sparse-indexer detection keeps explicit 2048/1024 defaults while supporting opt-in 'auto'."""
    sparse_cfg = {
        "model_type": "generic_sparse_model",
        "text_config": {
            "layer_types": ["indexed_attention", "full_attention"],
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
        },
    }
    assert text_schema.detect_sparse_attention_threshold(sparse_cfg) == 2051
    assert text_schema.recommended_seq_len(sparse_cfg, default=2048) == 4096
    assert text_schema.resolve_sensitivity_max_tokens("auto", sparse_cfg, available_seq_len=4096) == 2560
    assert text_schema.resolve_sensitivity_max_tokens("1024", sparse_cfg, available_seq_len=4096) == 1024

    # CLI defaults strictly remain 2048 and 1024 (no silent default change!)
    qa = fitq_quantize.parser().parse_args(["--model", str(tmp_path), "--out", str(tmp_path / "out"), "--bpw", "4"])
    assert str(qa.seq_len) == "2048"
    assert str(qa.sensitivity_max_tokens) == "1024"
    sa = auto_sensitivity.parser().parse_args(["--out", str(tmp_path / "sens")])
    assert str(sa.max_tokens) == "1024"

    # Opt-in --seq-len auto and --sensitivity-max-tokens auto parse cleanly
    qa_auto = fitq_quantize.parser().parse_args([
        "--model", str(tmp_path), "--out", str(tmp_path / "out"), "--bpw", "4",
        "--seq-len", "auto", "--sensitivity-max-tokens", "auto",
    ])
    assert qa_auto.seq_len == "auto"
    assert qa_auto.sensitivity_max_tokens == "auto"


def test_preserve_thinking_and_reasoning_effort_roundtrip():
    """--preserve-thinking kwargs and per-record reasoning_effort/preserve_thinking forward cleanly into chat templates."""
    kw = sc.thinking_request_kwargs("low", preserve_thinking=True)
    assert kw["reasoning_effort"] == "low"
    assert kw["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}

    kw_off = sc.thinking_request_kwargs("off", preserve_thinking=False)
    assert kw_off == {"chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": False}}

    # Ingest forwarding: accepts valid reasoning_effort/preserve_thinking, propagates strict ValueError, falls back on TypeError
    seen: list[dict] = []

    class _StrictTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False,
                                enable_thinking=False, reasoning_effort=None, preserve_thinking=None):
            if reasoning_effort == "invalid_level":
                raise ValueError("unsupported reasoning_effort")
            seen.append({"et": enable_thinking, "re": reasoning_effort, "pt": preserve_thinking})
            return "rendered_ok"

    rec = {
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        "reasoning_effort": "low",
        "preserve_thinking": True,
    }
    assert text_ingest._render_record_text(rec, _StrictTok()) == "rendered_ok"
    assert seen[-1] == {"et": True, "re": "low", "pt": True}

    bad_rec = {**rec, "reasoning_effort": "invalid_level"}
    with pytest.raises(ValueError, match="unsupported reasoning_effort"):
        text_ingest._render_record_text(bad_rec, _StrictTok())

    class _LegacyTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return "legacy_ok"

    assert text_ingest._render_record_text(rec, _LegacyTok()) == "legacy_ok"
