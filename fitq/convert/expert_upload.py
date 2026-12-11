# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Single device-upload normalization point for routed-expert weights.

Under ``--expert-source mmap``, checkpoints that publish transposed BF16 routed
experts are served as strided read-only views of the checkpoint's mapped pages.
Strides survive list-indexed staging and ``.to(device)`` (TensorIterator
preserve-format), so an unnormalized weight can reach cuBLAS with a transposed
layout compared to the ``copy`` path (same values, different GEMM accumulation
order, last-bit drift). Calling ``.contiguous()`` after ``.to()`` pins a
standard contiguous layout identical to the ``copy`` path while remaining a
zero-copy identity operation on already-contiguous tensors.
"""
from __future__ import annotations

import torch


def expert_to_device(w: torch.Tensor, dev, dtype=None, non_blocking: bool = False) -> torch.Tensor:
    """Transfer an expert weight tensor to ``dev`` (optionally casting ``dtype``) with contiguous layout."""
    if dtype is not None:
        w = w.to(dev, dtype, non_blocking=non_blocking)
    else:
        w = w.to(dev, non_blocking=non_blocking)
    return w.contiguous()
