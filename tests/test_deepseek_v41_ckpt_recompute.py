# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression test for DeepSeek-V4.1 sparse-attention gradient-checkpoint recompute stability."""
from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.utils.checkpoint as ckpt_utils

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_sparse_attn_checkpoint_recompute_stable_under_q_chunk_change(monkeypatch):
    """Changing free-VRAM q_chunk between forward and checkpoint recomputation MUST NOT fail or alter grads."""
    from fitq.convert.families import deepseek_v41 as dsv

    torch.manual_seed(0)
    bsz, seqlen, n_heads, head_dim, k_sel = 1, 16, 2, 8, 6
    q_ref = torch.randn(bsz, seqlen, n_heads, head_dim, dtype=torch.float32, requires_grad=True)
    kv_ref = torch.randn(bsz, seqlen, head_dim, dtype=torch.float32, requires_grad=True)
    sink_ref = torch.randn(n_heads, dtype=torch.float32, requires_grad=True)
    topk = torch.arange(k_sel, dtype=torch.int32).view(1, 1, k_sel).expand(bsz, seqlen, k_sel).contiguous()
    scale = head_dim ** -0.5

    # Reference gradients without checkpointing (explicit unchunked chunk call)
    out_ref = dsv._sparse_attn_chunk(q_ref, kv_ref, sink_ref, topk, scale)
    out_ref.pow(2).mean().backward()

    # Simulate free-VRAM dropping between forward (qc == seqlen) and backward recomputation (qc < seqlen)
    calls = [0]

    def _fluctuating_q_chunk(*_a, **_kw) -> int:
        calls[0] += 1
        return seqlen if calls[0] == 1 else max(1, seqlen // 2)

    monkeypatch.setattr(dsv, "_sparse_attn_q_chunk", _fluctuating_q_chunk)

    q = q_ref.detach().clone().requires_grad_(True)
    kv = kv_ref.detach().clone().requires_grad_(True)
    sink = sink_ref.detach().clone().requires_grad_(True)

    out = ckpt_utils.checkpoint(
        lambda q_i, kv_i, s_i: dsv._sparse_attn_pytorch(q_i, kv_i, s_i, topk, scale),
        q, kv, sink,
        use_reentrant=False,
    )
    out.pow(2).mean().backward()

    assert calls[0] == 2
    assert torch.allclose(out, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kv.grad, kv_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(sink.grad, sink_ref.grad, atol=1e-5, rtol=1e-5)
