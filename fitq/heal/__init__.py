# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Native FITQ 2.0 zero-byte (+0 B) FP32 row-scale healing (``fitq heal``).

Public modules:
  - ``fitq.heal.kernels``   — fused Triton A8-STE, u8->bf16 dequant, Kronecker Hadamard, 1-GEMM linear & analytic KL
  - ``fitq.heal.patcher``   — zero-byte (+0 B) FP32 ``s_row`` binary patcher for single-file & sharded FITQ 2.0
  - ``fitq.heal.engine``    — TeacherCache, adaptive VRAM healer (64 GB & 24 GB), controls A/B/C, training loop
  - ``fitq.heal.multi_gpu`` — CPU-staged multi-GPU data-parallel healing, sharded TeacherCache & sharded val
  - ``fitq.heal.cli``       — ``fitq heal`` CLI entry point and ``fitq convert --heal`` stage integration
"""
from __future__ import annotations

from fitq.heal.engine import HealConfig, HealResult, heal_checkpoint
from fitq.heal.patcher import PatchFitq2Error, patch_fitq2_srow

__all__ = [
    "HealConfig",
    "HealResult",
    "PatchFitq2Error",
    "heal_checkpoint",
    "patch_fitq2_srow",
]
