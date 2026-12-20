# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Layer module cleanup helper for sensitivity measurement."""
from __future__ import annotations


def release_layer_mod(arch, layer_mod) -> None:
    """Break bound-method reference cycles on routed experts so ``del layer_mod`` releases VRAM immediately."""
    if layer_mod is None:
        return
    if hasattr(layer_mod, "_fitq_sens_packed_meta"):
        try:
            delattr(layer_mod, "_fitq_sens_packed_meta")
        except Exception:
            pass
    if not hasattr(arch, "experts"):
        return
    try:
        ex = arch.experts(layer_mod)
    except Exception:
        return
    if ex is not None and "forward" in getattr(ex, "__dict__", ()):
        del ex.__dict__["forward"]
