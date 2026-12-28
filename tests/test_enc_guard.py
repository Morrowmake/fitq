# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""The trellis encoder skip guard must match the devices the guarded tests can select."""
import pytest
import torch

from tests._enc_guard import has_trellis_encoder


@pytest.mark.parametrize("mps", [False, True])
@pytest.mark.parametrize("cuda", [False, True])
def test_guard_follows_cuda_and_ignores_mps(monkeypatch, cuda, mps):
    """Planted fault: a visible MPS device alone must not enable tests that would fall back to CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert has_trellis_encoder() is cuda
