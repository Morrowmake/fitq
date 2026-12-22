# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Bounded row windows for independent offloaded expert forwards."""
from types import SimpleNamespace


def grouped_rows(rows, ex, chunk_size, seq):
    """Share only uploads. Each row keeps its own sort, grouped products and slot reduction."""
    import torch
    from fitq.convert.families import _apply_expert_gate
    from fitq.convert.hout import _gmm, _scatter_sum_slots, expert_to_device

    E = int(ex.num_experts)
    pending = []
    for x, ids, weights in rows:
        T, K = ids.shape
        flat = ids.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E)[:E]
        offsets = [0]
        for c in counts.tolist():
            offsets.append(offsets[-1] + c)
        slots = torch.empty((T * K, x.shape[-1]), dtype=torch.promote_types(x.dtype, weights.dtype), device=x.device)
        pending.append(SimpleNamespace(x=x, ids=ids, order=order, counts=counts, offs=offsets, tok=order // K,
                                       w=weights.reshape(-1).index_select(0, order), slots=slots))
    for a in range(0, E, chunk_size):
        b = min(E, a + chunk_size)
        gu = dn = None
        for r in pending:
            lo, hi = r.offs[a], r.offs[b]
            if lo == hi:
                continue
            if gu is None:
                gu = expert_to_device(ex.gate_up_proj[a:b], r.x.device, non_blocking=True)
                dn = expert_to_device(ex.down_proj[a:b], r.x.device, non_blocking=True)
            offsets = torch.cumsum(r.counts[a:b], 0).to(torch.int32)
            h = _apply_expert_gate(ex, _gmm(r.x.index_select(0, r.tok[lo:hi]), gu.transpose(-2, -1), offsets))
            r.slots[lo:hi] = _gmm(h, dn.transpose(-2, -1), offsets) * r.w[lo:hi, None]
            del h, offsets
        del gu, dn
    result = []
    for r in pending:
        out = _scatter_sum_slots(r.slots, r.order, r.ids, *r.ids.shape, seq, r.x.dtype)
        result.append((out, r.order, r.counts, r.offs))
        del r.slots
    return result


def window_size(arch, layer, length, *, memory=None):
    import torch
    from fitq.convert.families import _offload_chunk_size
    from fitq.convert.hout import experts_grouped_forward
    from fitq.convert.runtime.compat import mem_get_info

    if not hasattr(arch, "finish_hout_row") or torch.is_grad_enabled() or length < 1:
        return 1
    ex = arch.experts(layer)
    if (ex is None or getattr(ex.forward, "__func__", None) is not experts_grouped_forward
            or not getattr(ex, "_offload_experts", False) or not getattr(ex, "_seq_sum", False)
            or any(m._forward_hooks or m._forward_pre_hooks for m in layer.modules())):
        return 1
    if memory is None:
        if torch.device(arch.dev).type != "cuda":
            return 1
        available, _ = mem_get_info(arch.dev)
        # The attention tiler reads physical free memory, even with a process cap.
        memory = available, torch.cuda.get_device_properties(arch.dev).total_memory
    free, total = memory
    # Extra live rows must never change the adaptive sparse-attention tile length.
    if not arch.fixed_hout_attention(layer, length, total):
        return 1
    step = _offload_chunk_size(ex, ex.num_experts)
    weights = step * (ex.gate_up_proj[0].nbytes + ex.down_proj[0].nbytes)
    reserve = (3 << 30) + 2 * weights
    per_row = length * (16 * arch.W + 16 * layer.ffn.gate.top_k * arch.D)
    return max(1, min(4, (free - reserve) // per_row))


def run_windowed(arch, layer, index, items, ids, size, done, guard):
    from fitq.convert.families import _offload_chunk_size

    ex = arch.experts(layer)
    step = _offload_chunk_size(ex, ex.num_experts)
    inputs = iter(enumerate(items))
    while True:
        pending = []
        for _ in range(size):
            item = next(inputs, None)
            if item is None:
                break
            i, x = item
            guard()
            routed, state = arch.run_layer(layer, index, x, ids[i:i+1], prepare_hout=True)
            pending.append((i, routed, state))
        if not pending:
            return
        outputs = grouped_rows([r for _, r, _ in pending], ex, step, True)
        for (i, routed, state), result in zip(pending, outputs, strict=True):
            done(i, arch.finish_hout_row(layer, state, result[0]))
        del pending, outputs, routed, state, item, x, result
