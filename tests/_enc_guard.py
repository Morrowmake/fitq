# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Skip guard for tests requiring a compiled trellis encoder backend (CUDA/ROCm toolkit or Apple MPS)."""
from __future__ import annotations

import pytest
import torch


def has_trellis_encoder() -> bool:
    """Return True whenever a live CUDA/ROCm GPU or Apple Silicon MPS device is visible.

    FITQ 2.0 trellis encoding requires an active CUDA, ROCm, or Apple Silicon MPS device
    (a CUDA toolkit on a machine running with ``CUDA_VISIBLE_DEVICES=""`` cannot run it).
    """
    if torch.cuda.is_available():
        return True
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return True
    return False


needs_trellis_encoder = pytest.mark.skipif(
    not has_trellis_encoder(),
    reason="visible CUDA/ROCm GPU or Apple Silicon MPS device required for FITQ 2.0 trellis encoder",
)
