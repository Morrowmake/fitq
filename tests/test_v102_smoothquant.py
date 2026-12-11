# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for architecture-guarded SmoothQuant pre-norm folding (fitq/convert/smooth.py)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.smooth import apply_saved_smooth_scales, apply_smooth_to_layer, discover_smooth_groups


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class _SwiGLUMLP(nn.Module):
    def __init__(self, d: int, i: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, i, bias=False)
        self.up_proj = nn.Linear(d, i, bias=False)
        self.down_proj = nn.Linear(i, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SimpleBlock(nn.Module):
    def __init__(self, d: int = 64, i: int = 128, *, with_hc: bool = False):
        super().__init__()
        self.post_attention_layernorm = _RMSNorm(d)
        self.mlp = _SwiGLUMLP(d, i)
        if with_hc:
            self.mlp_hyper_connection = nn.Linear(d, d, bias=False)


def test_smooth_discovers_closed_rmsnorm_mlp_and_skips_hyper_connection():
    blk = _SimpleBlock(64, 128, with_hc=False)
    groups = discover_smooth_groups(blk)
    assert len(groups) == 1
    assert groups[0].norm_name == "post_attention_layernorm"

    blk_hc = _SimpleBlock(64, 128, with_hc=True)
    assert discover_smooth_groups(blk_hc) == []


def test_apply_smooth_to_layer_preserves_forward_and_replays_cleanly():
    torch.manual_seed(3)
    d, i = 64, 128
    blk = _SimpleBlock(d, i)
    blk_copy = _SimpleBlock(d, i)
    blk_copy.load_state_dict(blk.state_dict())

    x = torch.randn(4, 16, d)
    # Inject strong channel outliers
    x[..., :4] *= 15.0
    with torch.no_grad():
        y_before = blk.mlp(blk.post_attention_layernorm(x))

    act_rms = x.pow(2).reshape(-1, d).mean(dim=0).sqrt()
    scales, exact = apply_smooth_to_layer(
        blk, "model.layers.0.", {"post_attention_layernorm": act_rms}, probe_x=x[:1],
    )
    assert "post_attention_layernorm" in scales
    assert "model.layers.0.post_attention_layernorm.weight" in exact
    with torch.no_grad():
        y_after = blk.mlp(blk.post_attention_layernorm(x))
    assert torch.allclose(y_before, y_after, atol=1e-4, rtol=1e-4)

    # Worker replay produces bit-exact weights
    apply_saved_smooth_scales(blk_copy, scales)
    assert torch.equal(blk.post_attention_layernorm.weight, blk_copy.post_attention_layernorm.weight)
    assert torch.equal(blk.mlp.gate_proj.weight, blk_copy.mlp.gate_proj.weight)
    assert torch.equal(blk.mlp.up_proj.weight, blk_copy.mlp.up_proj.weight)
