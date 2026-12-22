"""Tests for ungated-MoE batched down-input and OnlineExpertTap._accum_ad parity."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.capture import down_input
from fitq.convert.expert_tap_fast import (
    OnlineExpertTap,
    _is_ungated_experts,
    batched_down_inputs,
    can_batch_down_input,
)


class _UngatedExperts(nn.Module):
    def __init__(self, E: int = 4, I: int = 16, D: int = 12):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(E, I, D, generator=g))
        self.down_proj = nn.Parameter(torch.randn(E, D, I, generator=g))

    def _apply_gate(self, h: torch.Tensor) -> torch.Tensor:
        return F.relu(h).clamp(max=16.0).pow(2)


class _GatedExperts(nn.Module):
    def __init__(self, E: int = 4, I: int = 16, D: int = 12):
        super().__init__()
        g = torch.Generator().manual_seed(11)
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, generator=g))
        self.down_proj = nn.Parameter(torch.randn(E, D, I, generator=g))
        self.act_fn = F.silu


def test_ungated_batched_down_inputs_parity_and_planted_fault() -> None:
    ex = _UngatedExperts(E=4, I=16, D=12)
    assert _is_ungated_experts(ex)
    assert can_batch_down_input(ex)
    x = torch.randn(32, 12, generator=torch.Generator().manual_seed(1))

    batched = batched_down_inputs(ex, x, ex.gate_up_proj)
    assert batched.shape == (4, 32, 16)
    for e in range(4):
        ref = down_input(ex, x, e)
        assert torch.allclose(batched[e], ref, atol=1e-5, rtol=1e-5)

    # Planted-fault control: perturbing one expert must break parity on that expert.
    ex_bad = _UngatedExperts(E=4, I=16, D=12)
    with torch.no_grad():
        ex_bad.gate_up_proj[2].add_(1.0)
    assert not torch.allclose(batched_down_inputs(ex_bad, x, ex_bad.gate_up_proj)[2], down_input(ex, x, 2), atol=1e-4)


def test_gated_batched_down_inputs_unchanged() -> None:
    ex = _GatedExperts(E=4, I=16, D=12)
    assert not _is_ungated_experts(ex)
    assert can_batch_down_input(ex)
    x = torch.randn(24, 12, generator=torch.Generator().manual_seed(2))
    batched = batched_down_inputs(ex, x, ex.gate_up_proj)
    for e in range(4):
        assert torch.allclose(batched[e], down_input(ex, x, e), atol=1e-5, rtol=1e-5)


def test_online_expert_tap_accum_ad_ungated_even_inter_dim() -> None:
    ex = _UngatedExperts(E=4, I=16, D=12)  # even I: previously triggered gated [T, G, 2, I] assumption
    tap = OnlineExpertTap(ex)
    x = torch.randn(32, 12, generator=torch.Generator().manual_seed(3))
    tap._accum_ad(x)
    for e in range(4):
        a = down_input(ex, x, e).double()
        want = a.T @ a
        assert torch.allclose(tap.Ad[e], want, atol=1e-4, rtol=1e-4)
