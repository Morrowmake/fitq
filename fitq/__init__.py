# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ: weight-compression format, CUDA trellis converter, bit-budget planner, and verifier.

Public entry points:
- ``fitq.load(path, device="cpu")`` reads a ``.fitq`` model file (``fitq.format.container``).
- ``fitq.format``: container I/O, codes, records, tables, Hadamard transforms, and block-FP helpers.
- ``fitq.convert``: model-agnostic FITQ converter and CUDA trellis encoders.
- ``fitq.budget``: VRAM/size planner, sensitivity estimator, and per-expert bit allocator.
- ``fitq.text``: calibration dataset ingestion (``.txt``, ``.jsonl``, directories, and Hugging Face datasets).
"""
from __future__ import annotations

__version__ = "1.0.4"


def load(*args, **kwargs):
    """Read a FITQ model folder or ``.fitq`` file (lazy import so ``import fitq`` stays torch-free)."""
    from fitq.format.container import load as _load
    return _load(*args, **kwargs)


__all__ = ["__version__", "load"]
