"""Tests for CUDA F.grouped_mm autograd dispatch in dispatch_grouped_experts."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fitq.convert.families._common import (
    _DetTokenGatherFn,
    _can_use_grouped_mm,
    dispatch_grouped_experts,
)


def test_can_use_grouped_mm_grad_flag_and_dtype_gates() -> None:
    if not torch.cuda.is_available() or not hasattr(F, "grouped_mm"):
        # Verify CPU-safe gate behavior when CUDA is absent (never enables grouped_mm on CPU).
        ex = SimpleNamespace(
            gate_up_proj=torch.zeros(4, 16, 8, dtype=torch.bfloat16),
            down_proj=torch.zeros(4, 8, 8, dtype=torch.bfloat16),
            num_experts=4,
        )
        x = torch.zeros(4, 8, dtype=torch.bfloat16)
        with torch.enable_grad():
            assert _can_use_grouped_mm(ex, x, allow_grad=False) is False
            assert _can_use_grouped_mm(ex, x, allow_grad=True) is False
        return

    dev = torch.device("cuda:0")
    ex_bf16 = SimpleNamespace(
        gate_up_proj=torch.zeros(4, 16, 8, dtype=torch.bfloat16, device=dev),
        down_proj=torch.zeros(4, 8, 8, dtype=torch.bfloat16, device=dev),
        num_experts=4,
    )
    x_bf16 = torch.zeros(4, 8, dtype=torch.bfloat16, device=dev)
    with torch.enable_grad():
        assert _can_use_grouped_mm(ex_bf16, x_bf16, allow_grad=False) is False
        assert _can_use_grouped_mm(ex_bf16, x_bf16, allow_grad=True) is True
        ex_bf16._force_loop = True
        assert _can_use_grouped_mm(ex_bf16, x_bf16, allow_grad=True) is False
        ex_bf16._force_loop = False

    # Under grad, fp16 stays off grouped_mm (PyTorch grouped_mm autograd targets bf16).
    ex_fp16 = SimpleNamespace(
        gate_up_proj=torch.zeros(4, 16, 8, dtype=torch.float16, device=dev),
        down_proj=torch.zeros(4, 8, 8, dtype=torch.float16, device=dev),
        num_experts=4,
    )
    x_fp16 = torch.zeros(4, 8, dtype=torch.float16, device=dev)
    with torch.enable_grad():
        assert _can_use_grouped_mm(ex_fp16, x_fp16, allow_grad=True) is False
    with torch.no_grad():
        assert _can_use_grouped_mm(ex_fp16, x_fp16, allow_grad=False) is True


def test_det_token_gather_fn_exact_cpu_and_repeated_routes() -> None:
    torch.manual_seed(0)
    T, K, D = 7, 3, 8
    x_ref = torch.randn(T, D, dtype=torch.float32, requires_grad=True)
    x_fn = x_ref.detach().clone().requires_grad_(True)
    # Include repeated experts for the same token to verify collision-free backward reduction.
    idx = torch.tensor([[1, 1, 2], [0, 3, 3], [2, 0, 1], [3, 2, 0], [1, 0, 0], [2, 2, 2], [0, 1, 3]])
    order = torch.argsort(idx.reshape(-1), stable=True)
    tok = order // K
    g_out = torch.randn(T * K, D, dtype=torch.float32)

    y_ref = x_ref.index_select(0, tok)
    y_fn = _DetTokenGatherFn.apply(x_fn, tok, order, T, K)
    assert torch.equal(y_ref, y_fn)
    y_ref.backward(g_out)
    y_fn.backward(g_out)
    assert torch.allclose(x_ref.grad, x_fn.grad, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available() or not hasattr(F, "grouped_mm"), reason="CUDA grouped_mm required")
def test_dispatch_grouped_experts_autograd_matches_loop_with_custom_gate_and_empty_experts() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    T, K, D, I, E = 64, 4, 64, 32, 16
    x0 = torch.randn(T, D, device=dev, dtype=torch.bfloat16)
    gu0 = torch.randn(E, 2 * I, D, device=dev, dtype=torch.bfloat16) * 0.05
    dn0 = torch.randn(E, D, I, device=dev, dtype=torch.bfloat16) * 0.05
    # Leave experts 0, 5, 15 empty to verify zero-count boundary handling in grouped_mm backward.
    idx = torch.randint(1, 15, (T, K), device=dev)
    idx[idx == 5] = 4
    w0 = torch.softmax(torch.randn(T, K, device=dev, dtype=torch.bfloat16), dim=-1)
    dys = [torch.randn(T, D, device=dev, dtype=torch.bfloat16) for _ in range(3)]

    class _SoftcapEx:
        def __init__(self, gu, dn, force_loop: bool) -> None:
            self.num_experts = E
            self.gate_up_proj = gu
            self.down_proj = dn
            self._force_loop = force_loop
            self.act_fn = F.silu

        def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
            g, u = gate_up.chunk(2, dim=-1)
            return F.silu(4.0 * torch.tanh(g / 4.0)) * (25.0 * torch.tanh(u / 25.0))

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        x_l, gu_l, dn_l, w_l = (
            x0.clone().requires_grad_(), gu0.clone().requires_grad_(),
            dn0.clone().requires_grad_(), w0.clone().requires_grad_(),
        )
        ex_l = _SoftcapEx(gu_l, dn_l, force_loop=True)
        out_l = dispatch_grouped_experts(ex_l, x_l, idx, w_l, accum_dtype=torch.float32)

        x_g, gu_g, dn_g, w_g = (
            x0.clone().requires_grad_(), gu0.clone().requires_grad_(),
            dn0.clone().requires_grad_(), w0.clone().requires_grad_(),
        )
        ex_g = _SoftcapEx(gu_g, dn_g, force_loop=False)
        out_g = dispatch_grouped_experts(ex_g, x_g, idx, w_g, accum_dtype=torch.float32)

        assert torch.allclose(out_l.float(), out_g.float(), atol=1e-2, rtol=1e-2)
        for p, dy in enumerate(dys):
            gl = torch.autograd.grad(out_l, (x_l, gu_l, dn_l, w_l), dy, retain_graph=(p < len(dys) - 1))
            gg = torch.autograd.grad(out_g, (x_g, gu_g, dn_g, w_g), dy, retain_graph=(p < len(dys) - 1))
            for tl, tg in zip(gl, gg):
                assert torch.isfinite(tg).all()
                rel = (tl.float() - tg.float()).abs().mean() / (tl.float().abs().mean() + 1e-8)
                assert float(rel.item()) < 1e-2
            for empty_e in (0, 5, 15):
                assert (gg[1][empty_e] == 0).all()
                assert (gg[2][empty_e] == 0).all()
    finally:
        torch.use_deterministic_algorithms(prev_det)
