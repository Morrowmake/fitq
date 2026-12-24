"""Tests for Fix #23: enable F.grouped_mm for accum_dtype=torch.float32 (e.g. Inkling-2-Mini experts_forward_f32)."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families import _common as cm


class _SoftcapExperts(nn.Module):
    def __init__(self, E: int = 8, D: int = 16, I: int = 16) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(42)
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(torch.randn((E, 2 * I, D), generator=g, dtype=torch.bfloat16) * 0.1)
        self.down_proj = nn.Parameter(torch.randn((E, D, I), generator=g, dtype=torch.bfloat16) * 0.1)
        self.act_fn = F.silu
        self._offload_expert_chunk = 4

    def _apply_gate(self, gu: torch.Tensor) -> torch.Tensor:
        g, u = gu.chunk(2, dim=-1)
        return F.silu(torch.tanh(g.float() / 4.0) * 4.0).to(g.dtype) * (torch.tanh(u.float() / 25.0) * 25.0).to(u.dtype)


def _cpu_grouped_mm_emulator(a: torch.Tensor, b: torch.Tensor, *, offs: torch.Tensor) -> torch.Tensor:
    outs: list[torch.Tensor] = []
    prev = 0
    for e, end in enumerate(offs.tolist()):
        if end > prev:
            outs.append(a[prev:end] @ b[e])
        prev = end
    return torch.cat(outs, dim=0) if outs else a.new_empty((0, b.shape[-1]))


@torch.no_grad()
def test_f32_accum_routes_through_grouped_mm_and_matches_loop_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    ex = _SoftcapExperts()
    g = torch.Generator().manual_seed(7)
    x = torch.randn((12, 16), generator=g, dtype=torch.bfloat16)
    idx = torch.randint(0, 8, (12, 3), generator=g)
    wts = torch.rand((12, 3), generator=g, dtype=torch.bfloat16)

    # Reference: forced loop with accum_dtype=torch.float32
    ex._force_loop = True
    ref = cm.dispatch_grouped_experts(ex, x, idx, wts, accum_dtype=torch.float32)
    ex._force_loop = False

    gmm_calls = 0

    def _spy_gmm(a, b, *, offs):
        nonlocal gmm_calls
        gmm_calls += 1
        return _cpu_grouped_mm_emulator(a, b, offs=offs)

    monkeypatch.setattr(F, "grouped_mm", _spy_gmm, raising=False)
    monkeypatch.setattr(cm, "_can_use_grouped_mm", lambda _ex, _h, post_expert_fn=None, allow_grad=False: (post_expert_fn is None and not getattr(_ex, "_force_loop", False)))

    # 1. offloaded_experts_forward with variant="f32" / accum_dtype=torch.float32 uses grouped_mm and matches bit-exact!
    ex._offload_experts = True
    out_off = cm.dispatch_grouped_experts(ex, x, idx, wts, accum_dtype=torch.float32)
    assert gmm_calls >= 2, f"expected grouped_mm calls in offloaded_experts_forward, got {gmm_calls}"
    assert torch.equal(out_off, ref)

    # 2. Guard: float64 accum_dtype or post_expert_fn must NOT use grouped_mm (falls back to loop).
    gmm_calls = 0
    _ = cm.offloaded_experts_forward(ex, x, idx, wts, variant="f32", accum_dtype=torch.float64)
    assert gmm_calls == 0

    gmm_calls = 0
    _ = cm.offloaded_experts_forward(
        ex, x, idx, wts, variant="post_norm_f32", accum_dtype=torch.float32, post_expert_fn=lambda y, _e: y
    )
    assert gmm_calls == 0
