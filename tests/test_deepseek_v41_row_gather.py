# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for row-wise ``_RowGatherFn`` parity, determinism, and planted-fault sensitivity."""
from __future__ import annotations

import pytest
import torch

from fitq.convert.families.deepseek_v41 import _RowGatherFn, _sparse_attn_pytorch


def _ref_sparse_attn(q: torch.Tensor, kv: torch.Tensor, sink: torch.Tensor, idx: torch.Tensor, scale: float) -> torch.Tensor:
    bsz, seqlen, n_heads, head_dim = q.shape
    k_sel = idx.shape[-1]
    valid = idx >= 0
    flat_idx = idx.clamp_min(0).long().reshape(bsz, seqlen * k_sel)
    kv_sel = kv.gather(1, flat_idx.unsqueeze(-1).expand(-1, -1, head_dim)).view(bsz, seqlen, k_sel, head_dim)
    nb = bsz * seqlen
    q_3d = q.reshape(nb, n_heads, head_dim)
    kv_3d = kv_sel.reshape(nb, k_sel, head_dim)
    scores = torch.bmm(q_3d.float(), kv_3d.float().transpose(1, 2)).view(bsz, seqlen, n_heads, k_sel) * float(scale)
    valid_m = valid.unsqueeze(2)
    scores = scores.masked_fill(~valid_m, float("-inf"))
    row_max = scores.amax(dim=-1, keepdim=True).clamp_min(-1e30)
    exp_s = torch.where(valid_m, torch.exp(scores - row_max), torch.zeros_like(scores))
    sink_exp = torch.exp(sink.float().view(1, 1, n_heads, 1) - row_max)
    probs = (exp_s / (exp_s.sum(dim=-1, keepdim=True) + sink_exp)).to(q.dtype)
    return torch.bmm(probs.reshape(nb, n_heads, k_sel), kv_3d).view(bsz, seqlen, n_heads, head_dim)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_row_gather_fn_deterministic_parity_and_planted_fault(dtype: torch.dtype) -> None:
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        g = torch.Generator().manual_seed(7)
        bsz, kv_len, m_len, head_dim = 2, 19, 37, 32
        kv0 = torch.randn((bsz, kv_len, head_dim), generator=g, dtype=dtype)
        idx = torch.randint(0, kv_len, (bsz, m_len), generator=g, dtype=torch.int64)
        grad_out = torch.randn((bsz, m_len, head_dim), generator=g, dtype=dtype)

        kv_row = kv0.clone().requires_grad_(True)
        kv_ref = kv0.clone().requires_grad_(True)
        out_row = _RowGatherFn.apply(kv_row, idx)
        out_ref = kv_ref.gather(1, idx.unsqueeze(-1).expand(-1, -1, head_dim))
        assert torch.equal(out_row, out_ref)

        (g_row,) = torch.autograd.grad(out_row, (kv_row,), grad_outputs=grad_out)
        (g_ref,) = torch.autograd.grad(out_ref, (kv_ref,), grad_outputs=grad_out)
        if dtype == torch.float32:
            assert torch.allclose(g_row, g_ref, atol=1e-6, rtol=1e-6)
        else:
            # BF16 reference accumulates in BF16 while _RowGatherFn accumulates in FP32 before casting.
            kv_f32 = kv0.float().requires_grad_(True)
            out_f32 = kv_f32.gather(1, idx.unsqueeze(-1).expand(-1, -1, head_dim))
            (g_f32,) = torch.autograd.grad(out_f32, (kv_f32,), grad_outputs=grad_out.float())
            assert torch.equal(g_row, g_f32.to(dtype))

        # Planted-fault control: perturbing one gather index must cause output and gradient divergence.
        idx_fault = idx.clone()
        idx_fault[0, 0] = (idx_fault[0, 0] + 1) % kv_len
        kv_fault = kv0.clone().requires_grad_(True)
        out_fault = _RowGatherFn.apply(kv_fault, idx_fault)
        (g_fault,) = torch.autograd.grad(out_fault, (kv_fault,), grad_outputs=grad_out)
        assert not torch.equal(out_fault, out_row)
        assert (g_fault.float() - g_row.float()).abs().max().item() > 1e-3
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)


def test_row_gather_fn_empty_shapes() -> None:
    kv = torch.randn((2, 8, 16), requires_grad=True)
    idx_empty = torch.empty((2, 0), dtype=torch.int64)
    out = _RowGatherFn.apply(kv, idx_empty)
    assert out.shape == (2, 0, 16)
    (gkv,) = torch.autograd.grad(out, (kv,), grad_outputs=torch.zeros_like(out))
    assert torch.equal(gkv, torch.zeros_like(kv))


@pytest.mark.parametrize("q_chunk", [5, 16])
def test_sparse_attn_pytorch_matches_reference_under_determinism(q_chunk: int) -> None:
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        g = torch.Generator().manual_seed(13)
        bsz, seqlen, n_heads, head_dim, k_sel = 2, 16, 4, 16, 6
        kv_len = 24
        q0 = torch.randn((bsz, seqlen, n_heads, head_dim), generator=g, dtype=torch.float32) * 0.2
        kv0 = torch.randn((bsz, kv_len, head_dim), generator=g, dtype=torch.float32) * 0.2
        sink0 = torch.zeros((n_heads,), dtype=torch.float32)
        idx = torch.randint(-1, kv_len, (bsz, seqlen, k_sel), generator=g, dtype=torch.int32)
        gout = torch.randn((bsz, seqlen, n_heads, head_dim), generator=g, dtype=torch.float32) * 0.1
        scale = head_dim ** -0.5

        q1, kv1, s1 = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True), sink0.clone().requires_grad_(True)
        q2, kv2, s2 = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True), sink0.clone().requires_grad_(True)
        o1 = _sparse_attn_pytorch(q1, kv1, s1, idx, scale, q_chunk=q_chunk)
        o2 = _ref_sparse_attn(q2, kv2, s2, idx, scale)
        assert torch.allclose(o1, o2, atol=1e-6, rtol=1e-6)

        gq1, gkv1, gs1 = torch.autograd.grad(o1, (q1, kv1, s1), grad_outputs=gout)
        gq2, gkv2, gs2 = torch.autograd.grad(o2, (q2, kv2, s2), grad_outputs=gout)
        assert torch.allclose(gq1, gq2, atol=1e-5, rtol=1e-5)
        assert torch.allclose(gkv1, gkv2, atol=1e-5, rtol=1e-5)
        assert torch.allclose(gs1, gs2, atol=1e-5, rtol=1e-5)
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
