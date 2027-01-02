# SPDX-License-Identifier: Apache-2.0
"""Unified fitq2_core v2 sm_80 Dense Linear integration for PyTorch.

CUDA-graph safe (zero host syncs, zero dynamic allocations inside forward when scratch
workspace is preallocated), normative IEEE-754 arithmetic (no --use_fast_math),
supports all 11 V=4 codes on the fast path plus an isolated general fallback
(`fitq2_linear_general`) for all 16 codes, arbitrary rot_in/rot_out, non-128 dims, bias, and mask.

Env:
  FITQ2_EXT  : directory containing fitq2_sm80.so (default: adapters/pytorch_sm80/build)
  FITQ2_PLAN : optional JSON band plan file
"""
from __future__ import annotations

import json
import os
import logging
import sys
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger("fitq2_core.sm80")

FITQ2_CORE_ABI_VERSION: int = 1

# Fast-path V=4 FITQ 2.0 Code IDs matching fitq2_codec.cuh (standard fast-path V=4 codes)
CODE_IDS: dict[str, int] = {
    "fq1p75": 5,
    "fq2": 6,
    "fq2p5": 7,
    "fq3": 8,
    "fq3p5": 9,
    "fq4": 10,
    "fq4p5": 11,
    "fq5": 12,
    "fq5p5": 13,
    "fq6": 14,
    "plain8": 15,
}

# Complete FITQ 2.0 Code IDs (all 16 codes including V=16 and V=8 sub-2-bit)
ALL_CODE_IDS: dict[str, int] = {
    "fq0p5": 0,
    "fq0p75": 1,
    "fq1": 2,
    "fq1p25": 3,
    "fq1p5": 4,
    **CODE_IDS,
}

# Dense plan IDs matching fitq2_dense_ops.cu
DENSE_PLANS: dict[str, int] = {
    "d8_128": 0,
    "d16_128": 1,
    "d8_sk": 2,
    "d16_sk": 3,
    "p32x128": 4,
    "p32_sk": 5,
    "p32x256": 6,
    "p64x128": 7,
    "d2s128": 8,
    "d128_sk": 9,
    "d2s256": 10,
    "d64_sk": 11,
}

_ext = None
_plan_cache: Optional[dict] = None


def get_ext():
    global _ext
    if _ext is None:
        ext_dir = os.environ.get("FITQ2_EXT", str(Path(__file__).resolve().parents[1] / "build"))
        if ext_dir not in sys.path:
            sys.path.insert(0, ext_dir)
        import fitq2_sm80  # type: ignore

        if not hasattr(fitq2_sm80, "abi_version"):
            raise RuntimeError(
                f"fitq2_sm80 loaded from {getattr(fitq2_sm80, '__file__', ext_dir)} lacks abi_version() "
                f"(expected fitq2_core ABI v{FITQ2_CORE_ABI_VERSION})"
            )
        ver = int(fitq2_sm80.abi_version())
        if ver != FITQ2_CORE_ABI_VERSION:
            raise RuntimeError(
                f"fitq2_sm80 ABI mismatch: got v{ver}, expected v{FITQ2_CORE_ABI_VERSION} "
                f"from {getattr(fitq2_sm80, '__file__', ext_dir)}"
            )
        _ext = fitq2_sm80
    return _ext


def load_plan(path: Optional[str] = None) -> dict:
    global _plan_cache
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    if _plan_cache is None:
        p = os.environ.get("FITQ2_PLAN")
        if p:
            with open(p, "r", encoding="utf-8") as f:
                _plan_cache = json.load(f)
        else:
            _plan_cache = {}
    return _plan_cache


def select_dense_plan(M: int, N: int, K: int, code_id: int, plan_dict: Optional[dict] = None) -> tuple[int, int]:
    """Return (plan_id, split_k) from frozen JSON band plan, or deterministic fallback rule."""
    p = plan_dict if plan_dict is not None else load_plan()
    key = f"{N}x{K}"
    bands = (p.get("dense") or {}).get(key)
    if bands:
        for b in bands:
            if M <= int(b["max_m"]):
                return DENSE_PLANS[b["plan"]], int(b.get("split_k", 1))
        last = bands[-1]
        return DENSE_PLANS[last["plan"]], int(last.get("split_k", 1))

    # Default sm_80 tile and split-K heuristic when no JSON plan matches
    n_blks = K // 128
    if M <= 8:
        sk = min(8 if N <= 3072 else 4, n_blks)
        return (DENSE_PLANS["d8_sk"], sk) if sk > 1 else (DENSE_PLANS["d8_128"], 1)
    if M <= 16:
        sk = min(8 if N <= 3072 else 4, n_blks)
        return (DENSE_PLANS["d16_sk"], sk) if sk > 1 else (DENSE_PLANS["d16_128"], 1)
    if M <= 32:
        sk = min(4 if N <= 5120 else 2, n_blks)
        return (DENSE_PLANS["p32_sk"], sk) if sk > 1 else (DENSE_PLANS["p32x128"], 1)
    if M <= 192:
        if M >= 128 and N <= 6656 and n_blks >= 2:
            return DENSE_PLANS["d64_sk"], min(4 if N <= 2560 else 2, n_blks)
        sk = min(4 if N <= 3072 else 2, n_blks)
        return (DENSE_PLANS["p32_sk"], sk) if (sk > 1 and M <= 128) else (DENSE_PLANS["p64x128"], 1)
    if M <= 512:
        if N <= 3072 and n_blks >= 2:
            return DENSE_PLANS["d64_sk"], 2
        return DENSE_PLANS["d2s128"], 1
    if M >= 2048 and N >= 5120:
        return DENSE_PLANS["d2s256"], 1
    return DENSE_PLANS["d2s128"], 1


class Fitq2DenseWorkspace:
    """Reusable per-GPU scratch buffers for zero-allocation CUDA-graph capture."""

    def __init__(self, max_m: int, max_n: int, max_k: int, max_sk: int = 8, device: torch.device | str = "cuda"):
        self.max_m = max_m
        self.max_n = max_n
        self.max_k = max_k
        self.max_sk = max_sk
        self.a_buf = torch.empty((max_m, max_k), dtype=torch.int8, device=device)
        self.scale_buf = torch.empty((max_k // 128, max_m), dtype=torch.float32, device=device)
        self.wsum_buf = torch.empty((max_m,), dtype=torch.float32, device=device)
        self.partial_buf = torch.empty((max_sk, max_m, max_n), dtype=torch.float32, device=device)


def _fitq2_dense_impl(
    x: torch.Tensor,
    sign_in: torch.Tensor,
    w_hyb: torch.Tensor,
    s_row: torch.Tensor,
    out_signs: torch.Tensor,
    unit: float,
    rot_in: int,
    rot_out: int,
    code_id: int,
    plan_id: int,
    split_k: int,
    a_buf: torch.Tensor,
    scale_buf: torch.Tensor,
    wsum_buf: torch.Tensor,
    partial_buf: torch.Tensor,
) -> torch.Tensor:
    M, K = x.shape
    N = s_row.shape[0]
    y_out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    get_ext().dense_linear(
        x, sign_in, w_hyb, s_row, out_signs,
        float(unit), int(rot_in), int(rot_out), int(code_id), int(plan_id), int(split_k),
        a_buf, scale_buf, wsum_buf, partial_buf, y_out,
    )
    return y_out


def _fitq2_dense_fake(
    x: torch.Tensor,
    sign_in: torch.Tensor,
    w_hyb: torch.Tensor,
    s_row: torch.Tensor,
    out_signs: torch.Tensor,
    unit: float,
    rot_in: int,
    rot_out: int,
    code_id: int,
    plan_id: int,
    split_k: int,
    a_buf: torch.Tensor,
    scale_buf: torch.Tensor,
    wsum_buf: torch.Tensor,
    partial_buf: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((x.shape[0], s_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def fitq2_linear(
    x: torch.Tensor,
    sign_in: torch.Tensor,
    w_hyb: torch.Tensor,
    s_row: torch.Tensor,
    out_signs: torch.Tensor,
    unit: float,
    rot_in: int,
    rot_out: int,
    code_id: int,
    workspace: Fitq2DenseWorkspace,
    plan_dict: Optional[dict] = None,
) -> torch.Tensor:
    M, K = x.shape
    N = s_row.shape[0]
    plan_id, split_k = select_dense_plan(M, N, K, code_id, plan_dict=plan_dict)
    return _fitq2_dense_impl(
        x, sign_in, w_hyb, s_row, out_signs,
        float(unit), int(rot_in), int(rot_out), int(code_id), int(plan_id), int(split_k),
        workspace.a_buf, workspace.scale_buf, workspace.wsum_buf, workspace.partial_buf,
    )


def fitq2_linear_general(
    x: torch.Tensor,
    raw_w: torch.Tensor,
    s_row: torch.Tensor,
    unit: float,
    rot_in: int,
    rot_out: int,
    code_id: int,
    *,
    sign_in: Optional[torch.Tensor] = None,
    out_signs: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    out_mask: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strictly isolated general-fallback dense linear (all 16 codes, non-128 dims, rot_out in {1..256}, bias, mask)."""
    M, K = x.shape
    N = s_row.shape[0]
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=x.device)
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=x.device)
    empty_u8 = torch.empty((0,), dtype=torch.uint8, device=x.device)
    y_out = out if out is not None else torch.empty((M, N), dtype=x.dtype, device=x.device)
    get_ext().dense_linear_general(
        x, raw_w, s_row,
        sign_in if sign_in is not None else empty_i32,
        out_signs if out_signs is not None else empty_i32,
        bias if bias is not None else empty_f32,
        out_mask if out_mask is not None else empty_u8,
        float(unit), int(N), int(K), int(rot_in), int(rot_out), int(code_id), y_out,
    )
    return y_out
