# SPDX-License-Identifier: Apache-2.0
"""CPU linear projection for a frozen language-model head."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

from fitq.convert.enc.metal import is_apple_silicon

_APPLE_SILICON = is_apple_silicon()


def _cpu_autocast_enabled() -> bool:
    try:
        return torch.is_autocast_enabled("cpu")
    except TypeError:  # PyTorch 2.3 takes no device argument.
        return torch.is_autocast_cpu_enabled()


class _FrozenCpuHeadLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(weight)
        return F.linear(hidden, weight)

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        (weight,) = ctx.saved_tensors
        grad_rows = grad_logits.reshape(-1, weight.shape[0])
        workers = min(torch.get_num_threads(), 4)
        if workers < 2 or torch.is_grad_enabled() or not grad_logits.is_contiguous():
            grad_hidden = grad_rows.mm(weight)
        else:
            # Row chunks share the frozen weight. Each GEMM still reduces
            # over the entire vocabulary in the native weight layout.
            chunks = grad_rows.chunk(workers)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fitq-head") as pool:
                grad_hidden = torch.cat(list(pool.map(lambda rows: rows.mm(weight), chunks)))
        return grad_hidden.reshape(*grad_logits.shape[:-1], weight.shape[1]), None


def head_linear(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Parallelize large contiguous BF16 head gradients on Apple Silicon CPU."""
    if (
        _APPLE_SILICON
        and hidden.device.type == "cpu"
        and weight.device.type == "cpu"
        and hidden.dtype == weight.dtype == torch.bfloat16
        and torch.is_grad_enabled()
        and hidden.requires_grad
        and not weight.requires_grad
        and weight.ndim == 2
        and hidden.ndim in (2, 3)
        and hidden.is_contiguous()
        and weight.is_contiguous()
        and weight.numel() >= (4 << 20)
        and hidden.numel() >= 64 * weight.shape[1]
        and torch.get_num_threads() > 1
        and not _cpu_autocast_enabled()
    ):
        return _FrozenCpuHeadLinear.apply(hidden, weight)
    return F.linear(hidden, weight)
