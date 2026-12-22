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


def standin_expert_batch(W: torch.Tensor, max_batch: int = 32, target_fp32_bytes: int = 256 << 20) -> int:
    """Choose VRAM-safe expert batch size for rotated stand-in quantization (prevents 28+ GiB spikes on huge MoEs)."""
    if W.ndim < 3 or int(W.shape[0]) <= 1:
        return 1
    per_e_fp32 = max(1, int(W[0].numel()) * 4)
    return max(1, min(int(max_batch), int(W.shape[0]), int(target_fp32_bytes) // per_e_fp32))


@torch.no_grad()
def pack_buffered_expert_captures(
    bufs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    dom_of_row: torch.Tensor,
    n_experts: int,
    dev: torch.device,
):
    """Concatenate micro-batch expert captures across a full chunk so ``_score_fused_experts_chunked`` sweeps experts ONCE."""
    x_flat = torch.cat([b[0] for b in bufs], dim=0).to(dev)
    idx_flat = torch.cat([b[1] for b in bufs], dim=0).to(dev)
    wts_flat = torch.cat([b[2] for b in bufs], dim=0).to(dev)
    g_flat = torch.cat([b[3] for b in bufs], dim=1).to(dev)
    row_of_tok = torch.cat([b[4] for b in bufs], dim=0).to(dev)
    vm_flat = torch.cat([b[5] for b in bufs], dim=0).to(dev)

    K_top = int(idx_flat.shape[-1])
    flat_e = idx_flat.reshape(-1).long()
    order = torch.argsort(flat_e, stable=True)
    counts = torch.bincount(flat_e, minlength=n_experts)[:n_experts]
    offs = torch.cumsum(counts, 0).to(torch.int32)
    tok_sorted = order // K_top
    wts_sorted = wts_flat.reshape(-1).index_select(0, order)
    exp_sorted = flat_e.index_select(0, order)
    x_sorted = x_flat.index_select(0, tok_sorted)
    row_sorted = row_of_tok.index_select(0, tok_sorted)
    vm_sorted = vm_flat.index_select(0, tok_sorted)
    dom_sorted = dom_of_row.index_select(0, row_sorted)
    return x_sorted, wts_sorted, tok_sorted, exp_sorted, row_sorted, dom_sorted, vm_sorted, counts, offs, g_flat
