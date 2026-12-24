# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for PR #21 Qwen4 compatibility fixes (transformers>=5.27 indexer_mask & reasoning_effort)."""
from __future__ import annotations

import json
import types
from pathlib import Path

import torch

from fitq.convert.families import qwen4x


def test_qwen4x_indexer_mask_handles_missing_block_topk(monkeypatch):
    """transformers>=5.27 removed ix.block_topk; indexer_mask falls back to token_budget // compress_ratio."""
    def _fake_rot(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        return q if k is None else (q, k)

    monkeypatch.setattr(qwen4x, "M", lambda: types.SimpleNamespace(apply_rotary_pos_emb=_fake_rot))

    B, S, H, d, cr, budget = 1, 24, 2, 4, 4, 8
    g = torch.Generator().manual_seed(17)
    qk = torch.randn(B, S, (H + 1) * d, generator=g)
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


def test_qwen4_exp_effort_values():
    spec_path = Path(__file__).resolve().parent.parent / "fitq" / "format" / "models" / "qwen4_exp.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    vals = spec["chat_template"]["effort_switch"]["values"]
    assert "medium" not in vals
    assert vals == ["xhigh", "high", "low"]
