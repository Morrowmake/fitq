# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Bounded row windows for independent offloaded expert forwards."""
from contextvars import ContextVar
from types import SimpleNamespace


def grouped_rows(rows, ex, chunk_size, seq):
    """Share only uploads. Each row keeps its own sort, grouped products and slot reduction."""
    import torch
    from fitq.convert.families import _apply_expert_gate
    from fitq.convert.hout import _gmm, _scatter_sum_slots, _expert_chunk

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
                gu, dn = _expert_chunk(ex, a, b, r.x.device)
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


def window_size(arch, layer, length, *, memory=None, capture=None):
    import torch
    from fitq.convert.families import _offload_chunk_size
    from fitq.convert.hout import experts_grouped_forward
    from fitq.convert.runtime.compat import mem_get_info

    if not hasattr(arch, "finish_hout_row") or length < 1:
        return 1
    ex = arch.experts(layer)
    if ex is None or not getattr(ex, "_offload_experts", False) or not getattr(ex, "_seq_sum", False):
        return 1
    allowed = set()
    forward = ex.forward
    if capture is None:
        if torch.is_grad_enabled():
            return 1
    else:
        if (not hasattr(arch, "replay_hout_row") or any(p.requires_grad for p in layer.parameters())
                or any(True for _ in layer.buffers())
                or (layer.engram is not None and layer.engram._slot.get() is not None)):
            return 1
        if capture.ex is not None:
            if capture.ex is not ex or forward is not capture._tap_forward:
                return 1
            forward = capture._ex_fwd
        allowed = {h.id for h in capture.handles}
    hooks = torch.nn.modules.module
    if (getattr(forward, "__func__", None) is not experts_grouped_forward
            or any(getattr(hooks, "_global_" + k, {}) for k in
                   ("forward_hooks", "forward_pre_hooks", "backward_hooks", "backward_pre_hooks"))
            or any(m.training or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                   or set(m._forward_hooks) - allowed for m in layer.modules())):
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
    if capture is not None:
        # Reserve attention intermediates, saved prefix graphs, downstream gradients
        # and dense Gram buffers still to be allocated on the first backward.
        a = layer.attn
        keys = min(length, a.window_size) + (a.index_topk if a.compress_ratio else 0)
        per_row += length * (96 * arch.W + 16 * a.n_heads * a.head_dim
                             + keys * (8 * a.head_dim + 24 * a.n_heads))
        reserve += sum(8 * m.out_features ** 2 for n, m in layer.named_modules()
                       if n in capture.names and n not in capture.dense)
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


_prepared = ContextVar("hout_prepared", default=None)


def take_prepared(ex, x, ids, weights, step, seq):
    row = _prepared.get()
    if row is None:
        return None
    if (row.used or row.ex is not ex or not seq or row.step != step
            or any(a is not b for a, b in zip(row.route, (x, ids, weights), strict=True))):
        raise RuntimeError("H_out replay row mismatch")
    row.used = True
    return row.result


def run_replay(arch, layer, index, items, ids, size, capture, back, done, guard):
    """Share replay uploads only. Backward, statistics and writes remain row-ordered."""
    import torch
    from fitq.convert.families import _offload_chunk_size

    ex = arch.experts(layer)
    step = _offload_chunk_size(ex, ex.num_experts)
    inputs = iter(enumerate(items))

    def window():
        # Recheck after prior rows have populated dense statistics and tap buffers.
        limit = size
        if torch.device(arch.dev).type == "cuda":
            limit = min(size, window_size(arch, layer, ids.shape[1], capture=capture))
        rows = []
        for _ in range(limit):
            item = next(inputs, None)
            if item is None:
                break
            i, (x, grad) = item
            guard()
            x = x.detach().requires_grad_(True)
            capture.set_row(i)
            if limit == 1:
                with torch.enable_grad():
                    y = arch.run_layer(layer, index, x, ids[i:i+1])
                record = [x, y, grad]
                back(i, record)
                done(i, record)
                return True
            with torch.enable_grad():
                route, state = arch.run_layer(layer, index, x, ids[i:i+1], prepare_hout=True)
            rows.append((i, x, grad, route, state))
        if not rows:
            return False
        with torch.no_grad():
            outputs = grouped_rows([r[3] for r in rows], ex, step, True)
        for (i, x, grad, route, state), result in zip(rows, outputs, strict=True):
            capture.set_row(i)
            row = SimpleNamespace(ex=ex, step=step, route=route, result=result, used=False)
            token = _prepared.set(row)
            try:
                with torch.enable_grad():
                    y = arch.replay_hout_row(layer, state, route)
                if not row.used:
                    raise RuntimeError("unused H_out replay row")
            finally:
                _prepared.reset(token)
            record = [x, y, grad]
            back(i, record)
            done(i, record)
        return True

    while window():
        pass
