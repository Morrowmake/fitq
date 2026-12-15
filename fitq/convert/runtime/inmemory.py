# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""In-memory calibration of a chunk of consecutive decoder layers (acceptance A6: the layer-by-layer ('streamed') path
must give the same bits as holding the model in memory).

For layers [a, b) one transformers text model (Qwen3_5TextModel / Qwen3_5MoeTextModel with num_hidden_layers = b - a
and the matching layer_types) is built and filled by transformers' own load_state_dict from the checkpoint tensors;
each calibration batch runs through ALL layers of the chunk in one call of the text model's own forward (its own
masks, positions and rotary embedding), with the input statistics (HessianHooks) and the routed experts' inputs
(ExpertRecorder) captured per layer during that pass. The streamed path instead runs one layer over all batches, then
the next. Routed experts use the converter's grouped forward and the pinned router in both modes (the converter's
definition of the reference forward); everything else (module construction, weight loading, masks, rotary, the
layer loop) is transformers' own here.

Chunk sizes must keep the host under 48 GB and the chunk on one card (Qwen3.5-35B-A3B: ~1.7 GB per layer bf16).
"""
from __future__ import annotations

import copy

import torch

from fitq.convert.arch import grouped_experts_forward, pin_router, refuse_empty_buffers
from fitq.convert.capture import ExpertRecorder, HessianHooks, cover_summary


@torch.no_grad()
def build_chunk(arch, a: int, b: int):
    st = arch.st
    if not st.arch["inmemory"]:
        raise SystemExit(f"--mode inmemory (the A6 proof path) builds transformers' whole text model; the model "
                         f"settings {st.name} have no in-memory model class: convert with --mode streamed")
    tc = copy.deepcopy(arch.tc)
    tc.num_hidden_layers = b - a
    tc.layer_types = list(arch.tc.layer_types[a:b])
    cls = getattr(arch.M, st.arch["classes"]["inmemory_model"])
    with torch.device("meta"):
        model = cls(tc)
    model = model.to_empty(device=arch.dev).to(arch.dtype)
    sd = {}
    pre = st.prefix
    for k in arch.ck.names(pre):
        rel = k[len(pre):]
        if rel.startswith("layers."):
            l = int(rel.split(".")[1])
            if not a <= l < b:
                continue
            rel = "layers." + str(l - a) + rel[len("layers." + str(l)):]
        sd[rel] = arch.ck.get(k)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if "rotary_emb" not in m]
    if missing or unexpected:
        raise KeyError(f"in-memory chunk {a}-{b}: missing {missing[:5]} unexpected {unexpected[:5]}")
    # to_empty() leaves every buffer not in the checkpoint uninitialised (and .to(dtype) would cast it, e.g. RoPE
    # inv_freq). Reuse the streamed path's rotary module (fp32 buffers) and refuse any unfilled buffer.
    model.rotary_emb = arch.rotary
    refuse_empty_buffers(model, f"in-memory chunk {a}-{b}",
                         set(sd) | {n for n, _ in model.named_buffers() if n.startswith("rotary_emb.")})
    model.eval().requires_grad_(False)
    for layer in model.layers:
        ex = arch.experts(layer)
        if ex is not None:
            ex.forward = grouped_experts_forward.__get__(ex)
            pin_router(arch.router(layer), st.arch["routers"])
    return model


@torch.no_grad()
def calibrate_chunk(arch, model, a: int, streams: dict, par: int, bs: int, moe_cover: bool, cover_n: int | None = None):
    """Runs every stream's rows through the chunk (HF forward), writes the chunk's last-layer output into the streams
    at parity 1 - par, and returns per layer l: {'hres', 'calls', 'coverage'}."""
    K = len(model.layers)
    hooks = [HessianHooks(layer) for layer in model.layers]
    recs = [ExpertRecorder(arch.experts(layer)) if arch.experts(layer) is not None else None for layer in model.layers]
    # Always write to the opposite parity: state advances only after the chunk's last layer is rounded, so a job
    # stopped mid-chunk recalibrates cleanly from st.h[par] on resume without overwriting its own input buffer.
    out_par = 1 - par
    last = {}
    h = model.layers[-1].register_forward_hook(lambda m, i, o: last.__setitem__("y", o[0] if isinstance(o, tuple) else o))

    def run(st, with_hooks: bool, row_bs: int = bs):
        for i in range(0, st.N, row_bs):
            rows = slice(i, min(st.N, i + row_bs))
            vm_b = st.valid_mask[rows] if getattr(st, "valid_mask", None) is not None else None
            x = arch.embed(st.ids[rows]) if a == 0 else st.h[par][rows].to(arch.dev)
            if with_hooks:
                for hk in hooks:
                    hk.valid_mask = vm_b
                    hk.reset_call()
            for r in recs:
                if r is not None:
                    r.valid_mask = vm_b
            model(inputs_embeds=x, use_cache=False)
            st.h[out_par][rows] = last["y"].cpu()

    run(streams["base"], True)
    if "long" in streams:
        l_st = streams["long"]
        long_bs = 1 if int(l_st.ids.shape[1]) >= 8192 else max(1, min(bs, 8192 // max(1, int(l_st.ids.shape[1]))))
        run(l_st, True, row_bs=long_bs)
    for hk in hooks:
        hk.remove()
    cov = {}
    if "pool" in streams and moe_cover:
        base_counts = [(r.counts.clone(), r.ntok) if r is not None else None for r in recs]
        for r in recs:
            if r is not None:
                r.stop_at = cover_n or 2 * r.ex.gate_up_proj.shape[2]
        run(streams["pool"], False)
        for j, r in enumerate(recs):
            if r is not None:
                n0, t0 = base_counts[j]
                cov[a + j] = cover_summary(n0, r.counts, r.stop_at, t0, r.ntok)
    elif "pool" in streams:
        run(streams["pool"], False)
    h.remove()
    for r in recs:
        if r is not None:
            r.remove()
    return {a + j: {"hres": hooks[j].result(), "calls": recs[j].calls if recs[j] is not None else None,
                    "coverage": cov.get(a + j)} for j in range(K)}, out_par
