# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fast GPU helpers for ``ExpertTap``: batched ``down_input``, buffered FP32 Gram accumulation,
and optional cross-worker shared ``Hall`` persistence.

All routines preserve exact FP32 Gram / FP64 accumulation semantics (zero approximation of ``Ad`` or
routed tokens) and fall back cleanly on CPU, non-standard expert modules, or tight VRAM.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

from fitq.convert.expert_upload import expert_to_device
from fitq.convert.syrk import syrk_gram, syrk_mode, triton_syrk, _use_triton_for

_DEFAULT_FLUSH_ROWS = 3200
_MAX_BUF_BYTES = 384 << 20   # 384 MiB cap across all buffered routed rows per ExpertTap
_DOWN_GROUP_MAX = 8


def _gram_add_fp64_(dst: torch.Tensor, X: torch.Tensor) -> None:
    """Accumulate ``X^T @ X`` (FP32) into FP64 ``dst`` in place, using direct ``acc_fp64`` Triton SYRK when faster."""
    if X.shape[0] == 0:
        return
    m = syrk_mode()
    if (
        X.is_cuda
        and X.dtype == torch.float32
        and dst.is_cuda
        and dst.dtype == torch.float64
        and _use_triton_for(X, m)
        and X.shape[0] >= 2048
    ):
        triton_syrk(X, out=dst, layout="acc_fp64")
        return
    dst.add_(syrk_gram(X, psd_tol=None))


class BufferedGramAccum:
    """Per-expert row buffer that batches many small ``[c, D]`` FP32 Gram updates into large ``[N, D]`` SYRKs.

    For routed MoE experts, each calibration call routes ~200-500 tokens per expert. Computing
    ``X^T @ X`` on 400 rows 80 times pays ~3-20x launch/small-K overhead compared to buffering
    up to ``flush_rows`` (~3200) rows and issuing one lower-triangle SYRK directly into FP64.
    Total buffer VRAM is strictly bounded by ``max_buf_bytes``.
    """

    def __init__(
        self,
        num_experts: int,
        dim: int,
        *,
        flush_rows: int = _DEFAULT_FLUSH_ROWS,
        max_buf_bytes: int = _MAX_BUF_BYTES,
    ):
        self.num_experts = int(num_experts)
        self.dim = int(dim)
        self.flush_rows = max(256, int(flush_rows))
        self.max_buf_bytes = max(16 << 20, int(max_buf_bytes))
        self._chunks: list[list[torch.Tensor]] = [[] for _ in range(self.num_experts)]
        self._rows: list[int] = [0] * self.num_experts
        self._total_bytes: int = 0

    def add(self, j: int, X: torch.Tensor, dst_all: torch.Tensor) -> None:
        """Append ``X`` (FP32 ``[c, dim]``) for local expert ``j``, flushing into FP64 ``dst_all`` when full."""
        c = int(X.shape[0])
        if c == 0:
            return
        if c >= self.flush_rows or not X.is_cuda:
            if self._rows[j] > 0:
                self.flush_one(j, dst_all[j])
            _gram_add_fp64_(dst_all[j], X)
            return
        add_b = c * self.dim * 4
        while self._total_bytes + add_b > self.max_buf_bytes and self._total_bytes > 0:
            j_max = max(range(self.num_experts), key=self._rows.__getitem__)
            if self._rows[j_max] <= 0:
                break
            self.flush_one(j_max, dst_all[j_max])
        if self._total_bytes + add_b > self.max_buf_bytes:
            _gram_add_fp64_(dst_all[j], X)
            return
        self._chunks[j].append(X)
        self._rows[j] += c
        self._total_bytes += add_b
        if self._rows[j] >= self.flush_rows:
            self.flush_one(j, dst_all[j])

    def flush_one(self, j: int, dst: torch.Tensor) -> None:
        chunks = self._chunks[j]
        if not chunks:
            return
        n_rows = self._rows[j]
        self._chunks[j] = []
        self._rows[j] = 0
        self._total_bytes = max(0, self._total_bytes - n_rows * self.dim * 4)
        X = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        del chunks
        _gram_add_fp64_(dst, X)

    def flush_all(self, dst_all: torch.Tensor) -> None:
        for j in range(self.num_experts):
            if self._rows[j] > 0:
                self.flush_one(j, dst_all[j])


def can_batch_down_input(ex) -> bool:
    """True when ``ex`` uses standard gated ``act_fn(g) * u`` without a custom ``_apply_gate`` override."""
    return (
        not hasattr(ex, "_apply_gate")
        and hasattr(ex, "act_fn")
        and hasattr(ex, "gate_up_proj")
        and ex.gate_up_proj.dim() == 3
        and (int(ex.gate_up_proj.shape[1]) % 2 == 0)
    )


def down_group_size(n_tok: int, i2: int, n_experts: int, *, max_group: int = _DOWN_GROUP_MAX) -> int:
    """Choose a VRAM-safe group size ``G`` (<= ~256 MiB for intermediate ``[n_tok, G * i2]`` BF16)."""
    if n_experts <= 1 or n_tok <= 0 or i2 <= 0:
        return 1
    max_by_mem = (256 << 20) // max(1, int(n_tok) * int(i2) * 2)
    return max(1, min(int(n_experts), int(max_group), int(max_by_mem)))


def batched_down_inputs(
    ex,
    x: torch.Tensor,
    w_group: torch.Tensor,
) -> torch.Tensor:
    """Compute ``a_g = act_fn(gate_g x) * (up_g x)`` for ``G`` experts in ONE ``F.linear`` GEMM.

    Parameters
    ----------
    ex : nn.Module
        Experts module providing ``ex.act_fn``.
    x : torch.Tensor
        Input activations ``[N_tok, D]`` on compute device.
    w_group : torch.Tensor
        Contiguous (or sliceable) ``[G, 2*I, D]`` weights on ``x.device``.

    Returns
    -------
    torch.Tensor
        Activations ``[G, N_tok, I]`` in ``x.dtype`` (contiguous per expert ``out[k]`` is ``[N_tok, I]``).
    """
    G, I2, D = int(w_group.shape[0]), int(w_group.shape[1]), int(w_group.shape[2])
    I = I2 // 2
    if w_group.device != x.device:
        w_group = expert_to_device(w_group, x.device)
    w_flat = w_group.reshape(G * I2, D)
    gu = F.linear(x, w_flat).view(int(x.shape[0]), G, 2, I)
    a = ex.act_fn(gu[:, :, 0, :]) * gu[:, :, 1, :]
    return a.permute(1, 0, 2).contiguous()


def try_load_shared_hall(path: Path | None, D: int, device: torch.device) -> torch.Tensor | None:
    """Load precomputed layer-shared ``Hall`` ``[D, D]`` FP32 tensor if published by another worker."""
    if path is None or not path.is_file():
        return None
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, torch.Tensor) and obj.dim() == 2 and tuple(obj.shape) == (int(D), int(D)):
            return obj.to(device=device, dtype=torch.float32)
    except Exception:
        return None
    return None


def save_shared_hall(path: Path | None, hall: torch.Tensor) -> None:
    """Atomically publish layer-shared ``Hall`` ``[D, D]`` FP32 tensor (create-if-absent, safe under concurrency)."""
    if path is None or path.exists():
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        torch.save(hall.detach().to(device="cpu", dtype=torch.float32), tmp)
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    except OSError:
        pass
