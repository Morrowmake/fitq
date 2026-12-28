# SPDX-License-Identifier: Apache-2.0
"""Exact forward and backward coverage for the frozen CPU head."""
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from fitq.convert.families.base import FamilyAdapter
from fitq.convert.runtime import head_linear


@pytest.mark.skipif(not head_linear._APPLE_SILICON, reason="Apple Silicon CPU fast path")
def test_frozen_bf16_head_backward_is_bit_exact(monkeypatch):
    rng = torch.Generator().manual_seed(184)
    weight = torch.randn(32_769, 128, generator=rng, dtype=torch.bfloat16)
    hidden = torch.randn(1, 65, 128, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    ref_logits = F.linear(hidden, weight)
    grad_logits = torch.randn(ref_logits.shape, generator=rng, dtype=ref_logits.dtype)
    grad_logits[:, 1::7].zero_()  # Include masked token rows.
    (ref_grad,) = torch.autograd.grad(ref_logits, hidden, grad_logits)

    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    with patch.object(head_linear, "ThreadPoolExecutor", wraps=head_linear.ThreadPoolExecutor) as pool:
        logits = FamilyAdapter.logits(None, hidden, weight)
        (grad,) = torch.autograd.grad(logits, hidden, grad_logits)
        pool.assert_called_once()
    assert torch.equal(logits.view(torch.int16), ref_logits.view(torch.int16))
    assert grad.numel() > 0
    assert torch.equal(grad.view(torch.int16), ref_grad.view(torch.int16))

    # Positive-control change to a single nonempty token row.
    changed = grad_logits.clone()
    changed[:, 0].neg_()
    (changed_grad,) = torch.autograd.grad(F.linear(hidden, weight), hidden, changed)
    assert not torch.equal(grad[:, 0], changed_grad[:, 0])


def test_head_linear_preserves_weight_gradients():
    rng = torch.Generator().manual_seed(185)
    hidden = torch.randn(2, 5, 8, generator=rng, requires_grad=True)
    weight = torch.randn(16, 8, generator=rng, requires_grad=True)
    ref = F.linear(hidden, weight)
    got = FamilyAdapter.logits(None, hidden, weight)
    grad_output = torch.randn(ref.shape, generator=rng)
    assert torch.equal(got, ref)
    for actual, expected in zip(
        torch.autograd.grad(got, (hidden, weight), grad_output),
        torch.autograd.grad(ref, (hidden, weight), grad_output),
    ):
        assert torch.equal(actual, expected)
