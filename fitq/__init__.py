# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ: weight-compression format, CUDA trellis converter, bit-budget planner, and verifier.

Public entry points:
- ``fitq.load(path, device="cpu")`` reads a FITQ model folder (``fitq_manifest.json`` / ``.fitq``) via ``fitq.format.container``.
- ``fitq.format``: container I/O, codes, records, tables, Hadamard transforms, and block-FP helpers.
- ``fitq.convert``: model-agnostic FITQ converter and CUDA trellis encoders.
- ``fitq.budget``: VRAM/size planner, sensitivity estimator, and per-expert bit allocator.
- ``fitq.text``: calibration dataset ingestion (``.txt``, ``.jsonl``, directories, and Hugging Face datasets).
"""
from __future__ import annotations

import os

# Avoid NumPy MADV_HUGEPAGE kernel compaction stalls on Linux THP=madvise hosts under cgroup memory caps (#48).
# Must run before numpy is imported; respects any explicit user setting (e.g. NUMPY_MADVISE_HUGEPAGE=1).
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
# Enable deterministic cuBLAS workspace before CUDA init so deterministic FlashAttention backward
# in 1-backward-pass Fisher sensitivity produces bit-exact results across 1/2/4/8 GPUs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

__version__ = "2.0.1"


def load(*args, **kwargs):
    """Read a FITQ model folder or ``.fitq`` file (lazy import so ``import fitq`` stays torch-free)."""
    from fitq.format.container import load as _load
    return _load(*args, **kwargs)


__all__ = ["__version__", "load"]
