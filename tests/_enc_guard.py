# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Skip guard for tests requiring a compiled trellis encoder backend on a CUDA/ROCm GPU."""
from __future__ import annotations

import pytest
import torch


def has_trellis_encoder() -> bool:
    """Return True whenever a live CUDA/ROCm GPU is visible.

    A CUDA toolkit on a machine running with ``CUDA_VISIBLE_DEVICES=""`` cannot run the encoder.
    Apple Silicon MPS does not count: the guarded tests select CUDA or CPU, and the conversion
    pipeline around the encoder needs float64, which MPS lacks. Metal encoder tests have their own guards.
    """
    return torch.cuda.is_available()


needs_trellis_encoder = pytest.mark.skipif(
    not has_trellis_encoder(),
    reason="visible CUDA/ROCm GPU required for FITQ 2.0 trellis encoder",
)
