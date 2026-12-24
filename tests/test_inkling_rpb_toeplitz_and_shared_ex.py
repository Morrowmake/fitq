"""Tests for Fix #22: zero-gather Toeplitz RPB skew (forward + deterministic backward) and looped shared-expert root."""
from __future__ import annotations

import inspect
import pytest
import torch

from fitq.budget.fisher_sens import run_fisher_sensitivity
from fitq.convert.families.inkling2 import rpb_toeplitz_bias


def _ref_gather_rpb(rel_logits: torch.Tensor, kv_len: int, offset: int) -> torch.Tensor:
    B, H, Q, E = rel_logits.shape
    q_pos = torch.arange(Q, device=rel_logits.device) + offset
    k_pos = torch.arange(kv_len, device=rel_logits.device)
    rel_dist = q_pos[:, None] - k_pos[None, :]
    g_idx = rel_dist.clamp(0, E - 1).expand(B, H, -1, -1)
    pb = rel_logits.gather(-1, g_idx)
    return pb.masked_fill((rel_dist < 0) | (rel_dist >= E), 0.0)


@pytest.mark.parametrize(
    ("B", "H", "Q", "K", "E", "off"),
    [
        (1, 4, 32, 32, 16, 0),     # Q == K > E (Inkling-2-Mini S=2048, E=1024 pattern)
        (2, 3, 16, 16, 32, 0),     # Q == K < E
        (1, 2, 16, 16, 16, 0),     # Q == K == E
        (2, 4, 12, 24, 10, 8),     # Q-chunked sliding window (q0=8, k0=0 -> off=8)
        (1, 2, 12, 20, 8, 12),     # Q-chunked full window (q0=12, k0=0 -> off=12)
        (1, 2, 8, 12, 6, -4),      # Negative offset (all/partial future keys)
        (1, 2, 4, 4, 4, 10),       # Fully out-of-range positive offset -> exact zeros
        (1, 2, 4, 4, 4, -10),      # Fully out-of-range negative offset -> exact zeros
        (1, 2, 1, 1, 1, 0),        # Degenerate 1x1x1
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rpb_toeplitz_bias_matches_gather_bit_exact_forward_and_backward(
    B: int, H: int, Q: int, K: int, E: int, off: int, dtype: torch.dtype
) -> None:
    g = torch.Generator().manual_seed(1234 + Q + K + E + off)
    x_ref = torch.randn((B, H, Q, E), generator=g, dtype=dtype).requires_grad_(True)
    x_fast = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn((B, H, Q, K), generator=g, dtype=dtype)

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        y_ref = _ref_gather_rpb(x_ref, K, off)
        y_fast = rpb_toeplitz_bias(x_fast, K, off)
        assert y_fast.shape == y_ref.shape and y_fast.dtype == y_ref.dtype
        assert torch.equal(y_fast, y_ref), f"forward mismatch for {(B, H, Q, K, E, off, dtype)}"

        (gx_ref,) = torch.autograd.grad(y_ref, (x_ref,), grad_outputs=grad_out)
        (gx_fast,) = torch.autograd.grad(y_fast, (x_fast,), grad_outputs=grad_out)
        assert gx_fast.shape == gx_ref.shape and gx_fast.dtype == gx_ref.dtype
        assert torch.equal(gx_fast, gx_ref), f"backward mismatch for {(B, H, Q, K, E, off, dtype)}"
    finally:
        torch.use_deterministic_algorithms(prev_det)


def test_looped_hybrid_passes_parent_shared_expert_root_to_fisher_sens() -> None:
    sig = inspect.signature(run_fisher_sensitivity)
    assert "shared_expert_root" in sig.parameters
    assert sig.parameters["shared_expert_root"].default is None
    src = inspect.getsource(
        __import__("fitq.budget.looped_hybrid_sens", fromlist=["run_looped_hybrid_sensitivity"]).run_looped_hybrid_sensitivity
    )
    assert "shared_expert_root=out_path.parent" in src
