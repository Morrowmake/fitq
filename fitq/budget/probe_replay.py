# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Transient probe groups for adapters with a pure, independently differentiable tail."""


def prepare_group(routed, output, incoming, *, available=None):
    import torch
    from fitq.convert.hout import _OffloadedGroupedExpertsFn
    from fitq.convert.runtime.compat import mem_get_info

    node = routed.grad_fn
    if (not isinstance(node, _OffloadedGroupedExpertsFn._backward_cls) or node.empty
            or not node.seq or len(incoming) < 2):
        return 1
    if available is None:
        if not routed.is_cuda:
            return 1
        available, _ = mem_get_info(routed.device)
    x, indices, weights, _, _ = node.saved_tensors
    # Reserve the original upload pair, local graph, and tail workspace. Additional
    # probes own separate slot banks, derivatives and routed-output gradients.
    chunk = node.chunk_size * (node.ex.gate_up_proj[0].nbytes + node.ex.down_proj[0].nbytes)
    extra = x.nbytes * (indices.shape[1]+2) + 2 * weights.nbytes
    spare = max(0, available - 2*chunk - 4*incoming[0].nbytes - (2 << 30))
    size = min(4, len(incoming), 1 + spare // (2*extra))
    if size > 1:
        node.probe_inputs = tuple(torch.autograd.grad(output, routed, g, retain_graph=True)[0].detach()
                                  for g in incoming[1:size])
    return size
