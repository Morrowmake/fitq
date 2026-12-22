# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Layer module cleanup helper for sensitivity measurement and streaming evaluation."""
from __future__ import annotations

import types

import torch


def release_layer_mod(arch, layer_mod) -> None:
    """Break bound-method reference cycles and drop shared-expert mmap storage so OS/VRAM reclaim immediately."""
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
    if ex is None:
        return
    # Break EVERY bound-method reference cycle on ex (e.g. forward, patched hooks) so del layer_mod frees immediately.
    ex_dict = getattr(ex, "__dict__", None)
    if isinstance(ex_dict, dict):
        for attr in [k for k, v in list(ex_dict.items()) if isinstance(v, types.MethodType) or k == "forward"]:
            ex_dict.pop(attr, None)
    # Explicitly detach read-only shared-expert mmap storage so unlinked /dev/shm blobs reclaim synchronously.
    for p in list(ex.parameters(recurse=False)):
        if getattr(p, "_fitq_shared_expert", False) or getattr(p, "_fitq_ro_mmap", False):
            p.data = torch.empty(0, dtype=p.dtype, device="cpu")
    for bname, buf in list(ex.named_buffers(recurse=False)):
        if buf is not None and (
            bname in ("_fitq_gu_lo", "_fitq_dn_lo")
            or getattr(buf, "_fitq_shared_expert", False)
            or getattr(buf, "_fitq_ro_mmap", False)
        ):
            ex._buffers[bname] = None
