# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Model source of the converter: one decoder layer at a time from the safetensors (layer-by-layer = 'streamed'), or
a chunk of consecutive layers built once and kept (= 'in-memory'; both give identical bits).

Families: known architectures load their explicit profile from ``fitq/format/models/*.json``, while standard
Hugging Face dense and MoE CausalLM architectures without a dedicated JSON profile are auto-detected via
``fitq.convert.settings.generic_hf_settings`` (``code_path = 'decoder'``). Custom architectures can also pass
``--model-settings FILE``.

Per-layer kwargs are created by transformers' own mask functions (create_causal_mask / create_recurrent_attention_mask).
MoE routers are pinned (deterministic tie-breaking to the lowest expert index), and an unknown router class or one
whose pinned forward differs from its own is a hard error.
"""
from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.ckpt import Checkpoint
from fitq.convert.runtime.compat import mm_f32
from fitq.convert.settings import CODE_PATHS, ModelSettings, discover_family_code_paths, for_model, register_code_path


# ----------------------------------------------------------------------------------------------------------------------
# router (pinned tie-breaking): softmax top-k family
# ----------------------------------------------------------------------------------------------------------------------
def topk_lowest(v: torch.Tensor, k: int):
    """(values, indices) of the k largest entries, largest first; ties to the lowest index (stable sort)."""
    s = torch.sort(v, dim=-1, descending=True, stable=True)
    return s.values[..., :k], s.indices[..., :k]


def _route_softmax(self, hidden_states):
    """Qwen3MoeTopKRouter.forward with the pinned tie-break: softmax over all experts in fp32, top-k of the bf16
    logits (ties to the lowest index), renormalised (Qwen3.5-MoE always renormalises)."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x, self.weight)
    probs = F.softmax(logits, dtype=torch.float, dim=-1)
    idx = topk_lowest(logits, self.top_k)[1]
    val = probs.gather(-1, idx)
    val = val / val.sum(dim=-1, keepdim=True)
    return logits, val.to(logits.dtype), idx


def _route_softmax_flag(self, hidden_states):
    """OlmoeTopKRouter.forward (transformers 5.22; softmax over all experts in fp32, top-k, renormalised only when the
    config's norm_topk_prob, OLMoE: False) with the pinned tie-break: the same arithmetic as _route_softmax, whose
    renormalisation is unconditional (Qwen3.5-MoE), so that rule is left as it is; this one reads the module's own
    norm_topk_prob."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x, self.weight)
    probs = F.softmax(logits, dtype=torch.float, dim=-1)
    idx = topk_lowest(logits, self.top_k)[1]
    val = probs.gather(-1, idx)
    if self.norm_topk_prob:
        val = val / val.sum(dim=-1, keepdim=True)
    return logits, val.to(logits.dtype), idx


def _route_sigmoid_bias(self, hidden_states):
    """Kolibri1TopKRouter.forward (transformers 5.22) with the pinned tie-break: fp32 logits (the class's own two ways
    of making them: bf16 product with fp32 output on a card without autograd, else an fp32 product), experts chosen by
    the top-k of logits + the learned bias (ties to the lowest index), weights = sigmoid of the chosen logits,
    renormalised only when norm_topk_prob."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    if x.is_cuda and x.dtype == self.weight.dtype and not torch.is_grad_enabled():
        logits = mm_f32(x, self.weight.t())
    else:
        logits = F.linear(x.float(), self.weight.float())
    idx = topk_lowest(logits + self.e_score_correction_bias, self.top_k)[1]
    val = logits.gather(1, idx).sigmoid()
    if self.norm_topk_prob:
        val = val / val.sum(dim=-1, keepdim=True)
    return logits, val, idx


def _route_sigmoid_group(self, hidden_states):
    """Glm5NextTextTopkRouter.forward (transformers 5.22, DeepSeek-V3 'noaux_tc' routing) with the pinned tie-break:
    fp32 logits, scores = sigmoid(logits), choice key = scores + e_score_correction_bias; with n_group > 1 the groups
    are ranked by the sum of their two best choice keys and the topk_group best kept (ties to the lowest group index),
    experts of the other groups excluded; experts = the top-k of the choice key (ties to the lowest index); weights =
    the chosen scores, divided by (their sum + 1e-20) when norm_topk_prob, times routed_scaling_factor."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x.float(), self.weight.float())
    scores = logits.sigmoid()
    choice = scores + self.e_score_correction_bias
    n_grp = int(getattr(self, "num_group", getattr(self, "n_group", 1)) or 1)
    if n_grp > 1:
        g = choice.view(choice.shape[0], n_grp, -1)
        keep = topk_lowest(g.topk(2, dim=-1)[0].sum(-1), self.topk_group)[1]
        gm = torch.zeros(g.shape[:2], dtype=torch.bool, device=g.device).scatter_(1, keep, True)
        choice = choice.masked_fill(~gm.repeat_interleave(g.shape[2], dim=1), float("-inf"))
    idx = topk_lowest(choice, self.top_k)[1]
    val = scores.gather(1, idx)
    if self.norm_topk_prob:
        val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, val * self.routed_scaling_factor, idx


def _route_sigmoid_score_bias_scaled(self, hidden_states):
    """Inkling2LoopTopKRouter.forward (transformers 5.24) with the pinned tie-break: fp32 logits, scores = the class's
    score function (sigmoid), experts = the top-k of scores + the learned bias (ties to the lowest index; the class's
    torch.topk is unsorted), weights = the chosen scores renormalised (+1e-20, as the class) times
    routed_scaling_factor."""
    x = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(x, self.weight)
    scores = self.score_fn(logits)
    idx = topk_lowest(scores + self.e_score_correction_bias, self.top_k)[1]
    val = scores.gather(1, idx)
    val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, val * self.routed_scaling_factor, idx


def _route_softmax_f32(self, hidden_states):
    """MixtralTopKRouter.forward with the pinned tie-break: softmax over all experts in fp32, top-k,
    renormalised in fp32 (scores returned in fp32, matching MixtralTopKRouter)."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x, self.weight)
    probs = F.softmax(logits.float(), dim=-1)
    idx = topk_lowest(probs, self.top_k)[1]
    val = probs.gather(-1, idx)
    val = val / val.sum(dim=-1, keepdim=True)
    return logits, val, idx


# pinned router functions by the name a settings file gives them (architecture.routers: router class -> function name)
ROUTER_FUNCTIONS: dict = {"softmax_topk_renorm": _route_softmax, "softmax_topk_renorm_f32": _route_softmax_f32,
                          "softmax_topk": _route_softmax_flag,
                          "sigmoid_bias_topk": _route_sigmoid_bias,
                          "sigmoid_bias_group_topk_scaled": _route_sigmoid_group,
                          "sigmoid_score_bias_topk_scaled": _route_sigmoid_score_bias_scaled}
_ROUTER_OK: dict = {}
_FAMILY_CLASSES: dict[str, type] = {}
_ENTRYPOINTS_LOADED = False


def register_router(name: str):
    """Decorator registering a pinned MoE router function under ``ROUTER_FUNCTIONS[name]``."""
    def _wrap(fn):
        ROUTER_FUNCTIONS[str(name)] = fn
        return fn
    return _wrap


def register_family(code_path: str):
    """Decorator registering a model-family adapter class for ``architecture.code_path``."""
    def _wrap(cls):
        cls.CODE_PATH = str(code_path)
        _FAMILY_CLASSES[str(code_path)] = cls
        register_code_path(str(code_path), cls.__module__, cls.__name__)
        return cls
    return _wrap


def _load_external_family_entrypoints() -> None:
    """Optionally load third-party ``fitq.families`` entry points (once)."""
    global _ENTRYPOINTS_LOADED
    if _ENTRYPOINTS_LOADED:
        return
    _ENTRYPOINTS_LOADED = True
    try:
        from importlib import metadata as _im
        eps = _im.entry_points(group="fitq.families")
    except Exception:
        return
    for ep in eps:
        try:
            cls = ep.load()
            if isinstance(cls, type) and hasattr(cls, "CODE_PATH"):
                _FAMILY_CLASSES[str(cls.CODE_PATH)] = cls
                register_code_path(str(cls.CODE_PATH), cls.__module__, cls.__name__)
        except Exception:
            continue


@torch.no_grad()
def pin_router(mod, routers: dict):
    """Installs the pinned forward (routers: the settings' router class -> function name) after checking it against
    the class's own forward on random tokens (equal logits, equal sorted weights, same expert set where no tie sits at
    the cut). Unknown class or mismatch: hard error."""
    cls = type(mod)
    if cls.__name__ not in routers:
        raise TypeError(f"router class {cls.__name__} is not known to the model settings (no unpinned fallback)")
    if routers[cls.__name__] not in ROUTER_FUNCTIONS:
        raise TypeError(f"router class {cls.__name__}: router function {routers[cls.__name__]!r} is not in "
                        f"fitq.convert.arch.ROUTER_FUNCTIONS (a new router needs code)")
    route = ROUTER_FUNCTIONS[routers[cls.__name__]]
    key = (cls, routers[cls.__name__], getattr(mod, "norm_topk_prob", None))   # a rule that reads the flag is checked per flag
    if key not in _ROUTER_OK:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(64, mod.weight.shape[1], generator=g).to(mod.weight.device, mod.weight.dtype)
        ref, own = cls.forward(mod, x), route(mod, x)
        k = own[2].shape[-1]
        ok = torch.equal(ref[0], own[0]) and ref[1].dtype == own[1].dtype and torch.allclose(
            ref[1].float().sort(-1).values, own[1].float().sort(-1).values, rtol=1e-5, atol=1e-7)
        v = torch.sort(own[0], dim=-1, descending=True).values
        clear = v[..., k - 1] != v[..., k]
        same = (ref[2].sort(-1).values == own[2].sort(-1).values).all(-1)
        ok = ok and bool((same | ~clear).all())
        if not ok:
            raise RuntimeError(f"{cls.__name__}: the pinned router forward does not reproduce the class's own forward")
        _ROUTER_OK[key] = True
    mod.forward = types.MethodType(route, mod)


def set_module_tensor(mod: nn.Module, name: str, val: torch.Tensor) -> None:
    """Replace a parameter or buffer (including meta-device tensors) directly on ``mod`` with 1x VRAM."""
    sub = mod
    parts = name.split(".")
    for part in parts[:-1]:
        sub = getattr(sub, part)
    leaf = parts[-1]
    if leaf in sub._parameters:
        sub._parameters[leaf] = nn.Parameter(val, requires_grad=False)
    elif leaf in sub._buffers:
        sub._buffers[leaf] = val
    else:
        raise KeyError(f"{name}: not a parameter or buffer on {type(mod).__name__}")


# ----------------------------------------------------------------------------------------------------------------------
# module buffers after to_empty()
def refuse_empty_buffers(mod: nn.Module, where: str, filled=()) -> None:
    """A module made on the meta device and moved with to_empty() holds uninitialised memory in every buffer not
    filled afterwards (for example in-memory RoPE inv_freq). No such buffer may reach a conversion."""
    bad = [n for n, _ in mod.named_buffers() if n not in filled]
    if bad:
        raise KeyError(f"{where}: module buffers not filled from the checkpoint (uninitialised after to_empty): {bad[:8]}")


# ----------------------------------------------------------------------------------------------------------------------
# grouped experts forward & within-layer expert CPU-offload streaming
OFFLOAD_EXPERTS_MODES = ("auto", "always", "never")
DEFAULT_OFFLOAD_HEADROOM_BYTES = 10 << 30      # 10 GiB working headroom on GPU
DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES = 4 << 30   # <= 4 GiB per streamed expert chunk


def _offload_chunk_size(ex, E: int) -> int:
    """Resolve experts-per-GPU-transfer chunk size for CPU-offloaded routed experts."""
    explicit = getattr(ex, "_offload_expert_chunk", None)
    if explicit is not None and int(explicit) > 0:
        return max(1, min(E, int(explicit)))
    if E <= 0:
        return 1
    gu, dn = ex.gate_up_proj, ex.down_proj
    per_e = int(gu[0].numel()) * int(gu.element_size()) + int(dn[0].numel()) * int(dn.element_size())
    budget = int(getattr(ex, "_offload_chunk_budget_bytes", DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES))
    raw = max(1, min(E, budget // max(1, per_e)))
    if raw >= 16 and raw < E:
        raw = (raw // 16) * 16
    return max(1, raw)


def _apply_expert_gate(ex, gu: torch.Tensor) -> torch.Tensor:
    if hasattr(ex, "_apply_gate"):
        return ex._apply_gate(gu)
    g, u = gu.chunk(2, dim=-1)
    return ex.act_fn(g) * u


class _OffloadedLoopExpertsFn(torch.autograd.Function):
    """Differentiable chunk-streamed expert forward/backward (never retains expert weight chunks on GPU)."""

    @staticmethod
    def forward(ctx, hidden_states, top_k_index, top_k_weights, ex, chunk_size: int, variant: str):
        dev = hidden_states.device
        E = int(ex.num_experts)
        T, K = top_k_index.shape
        if T == 0 or top_k_index.numel() == 0:
            ctx.empty = True
            return torch.zeros_like(hidden_states)
        ctx.empty = False
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E)[:E].tolist()
        offs_all = [0] * (E + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs_all[e + 1] = acc
        tok = order // K
        wts = top_k_weights.reshape(-1)[order]
        out_dtype = torch.float32 if variant in ("f32", "ergo") else hidden_states.dtype
        out = torch.zeros(hidden_states.shape, dtype=out_dtype, device=dev)
        with torch.no_grad():
            for c0 in range(0, E, chunk_size):
                c1 = min(E, c0 + chunk_size)
                if offs_all[c0] == offs_all[c1]:
                    continue
                gu_c = ex.gate_up_proj[c0:c1].to(dev, non_blocking=True)
                dn_c = ex.down_proj[c0:c1].to(dev, non_blocking=True)
                for e in range(c0, c1):
                    s0, s1 = offs_all[e], offs_all[e + 1]
                    if s0 == s1:
                        continue
                    t = tok[s0:s1]
                    h = _apply_expert_gate(ex, F.linear(hidden_states[t], gu_c[e - c0]))
                    y = F.linear(h, dn_c[e - c0])
                    if variant == "ergo":
                        y = ex.post_expert_norm(y, e)
                        out.index_add_(0, t, y.float() * wts[s0:s1].float()[:, None])
                    else:
                        y = y * wts[s0:s1, None]
                        out.index_add_(0, t, y.to(out_dtype))
                del gu_c, dn_c
        ctx.ex = ex
        ctx.chunk_size = chunk_size
        ctx.variant = variant
        ctx.offs_all = offs_all
        ctx.save_for_backward(hidden_states, top_k_index, top_k_weights, order)
        return out.to(hidden_states.dtype) if out_dtype != hidden_states.dtype else out

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.empty:
            gx = torch.zeros_like(grad_output) if ctx.needs_input_grad[0] else None
            return gx, None, None, None, None, None
        hidden_states, top_k_index, top_k_weights, order = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[2]
        if not (need_x or need_w):
            return None, None, None, None, None, None
        ex = ctx.ex
        chunk_size = ctx.chunk_size
        variant = ctx.variant
        offs_all = ctx.offs_all
        dev = hidden_states.device
        E = int(ex.num_experts)
        T, K = top_k_index.shape
        tok = order // K
        wts = top_k_weights.reshape(-1)[order]
        grad_out = grad_output.float() if variant in ("f32", "ergo") else grad_output
        grad_x = torch.zeros_like(hidden_states) if need_x else None
        gw_sorted = torch.zeros_like(wts) if need_w else None
        for c0 in reversed(range(0, E, chunk_size)):
            c1 = min(E, c0 + chunk_size)
            if offs_all[c0] == offs_all[c1]:
                continue
            gu_c = ex.gate_up_proj[c0:c1].to(dev, non_blocking=True)
            dn_c = ex.down_proj[c0:c1].to(dev, non_blocking=True)
            for e in range(c1 - 1, c0 - 1, -1):
                s0, s1 = offs_all[e], offs_all[e + 1]
                if s0 == s1:
                    continue
                t = tok[s0:s1]
                x_e = hidden_states[t].detach().requires_grad_(need_x)
                w_e = wts[s0:s1].detach().requires_grad_(need_w)
                gy_e = grad_out[t]
                with torch.enable_grad():
                    h = _apply_expert_gate(ex, F.linear(x_e, gu_c[e - c0]))
                    y = F.linear(h, dn_c[e - c0])
                    if variant == "ergo":
                        y = ex.post_expert_norm(y, e)
                        y_out = y.float() * w_e.float()[:, None]
                    else:
                        y_out = (y * w_e[:, None]).to(grad_out.dtype)
                    req = [inp for inp, flag in ((x_e, need_x), (w_e, need_w)) if flag]
                    grads = torch.autograd.grad(y_out, req, gy_e)
                gi = 0
                if need_x:
                    grad_x.index_add_(0, t, grads[gi].to(grad_x.dtype))
                    gi += 1
                if need_w:
                    gw_sorted[s0:s1] = grads[gi].to(gw_sorted.dtype)
                del x_e, w_e, gy_e, h, y, y_out, grads
            del gu_c, dn_c
        grad_w = gw_sorted.index_select(0, torch.argsort(order)).view(T, K) if need_w else None
        return grad_x, None, grad_w, None, None, None


def offloaded_experts_forward(ex, hidden_states, top_k_index, top_k_weights, *, variant: str = "auto"):
    """Stream CPU-resident routed experts onto ``hidden_states.device`` in bounded chunks ``[c0:c1]``."""
    T, K = top_k_index.shape
    if T == 0 or top_k_index.numel() == 0:
        return torch.zeros_like(hidden_states)
    E = int(ex.num_experts)
    chunk_size = _offload_chunk_size(ex, E)
    dev = hidden_states.device
    if variant == "auto":
        use_gmm = (
            hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and ex.gate_up_proj.dtype == hidden_states.dtype
            and ex.down_proj.dtype == hidden_states.dtype
            and not torch.is_grad_enabled()
            and not getattr(ex, "_force_loop", False)
            and hasattr(F, "grouped_mm")
            and not hasattr(ex, "post_expert_norm")
            and hidden_states.shape[-1] % 8 == 0
            and ex.gate_up_proj.shape[1] % 8 == 0
            and ex.down_proj.shape[1] % 8 == 0
            and ex.down_proj.shape[2] % 8 == 0
        )
        if use_gmm:
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            tok = order // K
            wts = top_k_weights.reshape(-1)[order]
            counts_t = torch.bincount(flat, minlength=E)[:E]
            counts = counts_t.tolist()
            offs_all = [0] * (E + 1)
            acc = 0
            for e, c in enumerate(counts):
                acc += c
                offs_all[e + 1] = acc
            out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=dev)
            for c0 in range(0, E, chunk_size):
                c1 = min(E, c0 + chunk_size)
                s0, s1 = offs_all[c0], offs_all[c1]
                if s0 == s1:
                    continue
                gu_c = ex.gate_up_proj[c0:c1].to(dev, non_blocking=True)
                dn_c = ex.down_proj[c0:c1].to(dev, non_blocking=True)
                offs_c = torch.cumsum(counts_t[c0:c1], 0).to(torch.int32)
                tok_c = tok[s0:s1]
                x_c = hidden_states.index_select(0, tok_c)
                gu_out = F.grouped_mm(x_c, gu_c.transpose(-2, -1), offs=offs_c)
                h_c = _apply_expert_gate(ex, gu_out)
                y_c = F.grouped_mm(h_c, dn_c.transpose(-2, -1), offs=offs_c) * wts[s0:s1, None]
                out.index_add_(0, tok_c, y_c.float())
                del gu_c, dn_c, offs_c, x_c, gu_out, h_c, y_c
            return out.to(hidden_states.dtype)
        variant = "loop"
    if torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad):
        return _OffloadedLoopExpertsFn.apply(hidden_states, top_k_index, top_k_weights, ex, chunk_size, variant)
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E)[:E].tolist()
    offs_all = [0] * (E + 1)
    acc = 0
    for e, c in enumerate(counts):
        acc += c
        offs_all[e + 1] = acc
    tok = order // K
    wts = top_k_weights.reshape(-1)[order]
    out_dtype = torch.float32 if variant in ("f32", "ergo") else hidden_states.dtype
    out = torch.zeros(hidden_states.shape, dtype=out_dtype, device=dev)
    for c0 in range(0, E, chunk_size):
        c1 = min(E, c0 + chunk_size)
        if offs_all[c0] == offs_all[c1]:
            continue
        gu_c = ex.gate_up_proj[c0:c1].to(dev, non_blocking=True)
        dn_c = ex.down_proj[c0:c1].to(dev, non_blocking=True)
        for e in range(c0, c1):
            s0, s1 = offs_all[e], offs_all[e + 1]
            if s0 == s1:
                continue
            t = tok[s0:s1]
            h = _apply_expert_gate(ex, F.linear(hidden_states[t], gu_c[e - c0]))
            y = F.linear(h, dn_c[e - c0])
            if variant == "ergo":
                y = ex.post_expert_norm(y, e)
                out.index_add_(0, t, y.float() * wts[s0:s1].float()[:, None])
            else:
                y = y * wts[s0:s1, None]
                out.index_add_(0, t, y.to(out_dtype))
        del gu_c, dn_c
    return out.to(hidden_states.dtype) if out_dtype != hidden_states.dtype else out


def grouped_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """transformers' fused-experts forward (per expert: gate_up linear, gating, down linear, times the routing weight,
    index_add) with tokens grouped by one argsort. Uses ``F.grouped_mm`` on CUDA BF16/FP16 when 16B-aligned."""
    if (
        self.gate_up_proj.device != hidden_states.device
        or self.down_proj.device != hidden_states.device
        or getattr(self, "_offload_experts", False)
    ):
        return offloaded_experts_forward(self, hidden_states, top_k_index, top_k_weights, variant="auto")
    T, K = top_k_index.shape
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    tok = order // K
    wts = top_k_weights.reshape(-1)[order]
    use_gmm = (
        T > 0
        and top_k_index.numel() > 0
        and hidden_states.is_cuda
        and self.gate_up_proj.is_cuda
        and self.down_proj.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and self.gate_up_proj.dtype == hidden_states.dtype
        and self.down_proj.dtype == hidden_states.dtype
        and not torch.is_grad_enabled()
        and not getattr(self, "_force_loop", False)
        and hasattr(F, "grouped_mm")
        and not hasattr(self, "post_expert_norm")
        and hidden_states.shape[-1] % 8 == 0
        and self.gate_up_proj.shape[1] % 8 == 0
        and self.down_proj.shape[1] % 8 == 0
        and self.down_proj.shape[2] % 8 == 0
    )
    if use_gmm:
        offs = torch.cumsum(torch.bincount(flat, minlength=self.num_experts)[: self.num_experts], 0).to(torch.int32)
        x = hidden_states.index_select(0, tok)
        gu = F.grouped_mm(x, self.gate_up_proj.transpose(-2, -1), offs=offs)
        if hasattr(self, "_apply_gate"):
            h = self._apply_gate(gu)
        else:
            g, u = gu.chunk(2, dim=-1)
            h = self.act_fn(g) * u
        y = F.grouped_mm(h, self.down_proj.transpose(-2, -1), offs=offs) * wts[:, None]
        out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)
        out.index_add_(0, tok, y.float())
        return out.to(hidden_states.dtype)
    counts = torch.bincount(flat, minlength=self.num_experts).tolist()
    out = torch.zeros_like(hidden_states)
    a0 = 0
    for e, c in enumerate(counts[: self.num_experts]):
        if not c:
            continue
        t = tok[a0:a0 + c]
        w_gu = self.gate_up_proj[e]
        if w_gu.dtype != hidden_states.dtype:
            w_gu = w_gu.to(hidden_states.dtype)
        gu = F.linear(hidden_states[t], w_gu)
        h = self._apply_gate(gu) if hasattr(self, "_apply_gate") else self.act_fn(gu.chunk(2, -1)[0]) * gu.chunk(2, -1)[1]
        w_dn = self.down_proj[e]
        if w_dn.dtype != h.dtype:
            w_dn = w_dn.to(h.dtype)
        h = F.linear(h, w_dn) * wts[a0:a0 + c, None]
        out.index_add_(0, t, h.to(out.dtype))
        a0 += c
    return out


def _attr(obj, dotted: str):
    """obj.a.b.c for 'a.b.c' (None when a step is missing)"""
    for p in dotted.split("."):
        obj = getattr(obj, p, None)
    return obj


class Qwen35Arch:
    """Qwen3.5 dense / MoE text model, one decoder layer at a time (names and classes from the model settings).
    Hooks a subclass (another code path) may replace: layer_types, layer_kwargs / layer_kwargs_for (what a decoder
    layer is called with), embed, final, logits (the head on the final hidden states), new_layer, patch_layer."""
    read_pool = None   # a thread pool (convert --read-threads): build_layer reads a layer in parallel pieces, same bytes
    CODE_PATH = "qwen35"
    offload_experts: str = "auto"
    offload_expert_chunk: int | None = None
    offload_vram_headroom_bytes: int = DEFAULT_OFFLOAD_HEADROOM_BYTES
    offload_chunk_budget_bytes: int = DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES
    offload_log = None
    _offload_free_vram_override: int | None = None

    def configure_expert_offload(
        self,
        mode: str = "auto",
        chunk_size: int | None = None,
        *,
        vram_headroom_bytes: int | None = None,
        chunk_budget_bytes: int | None = None,
        log=None,
    ) -> None:
        if mode not in OFFLOAD_EXPERTS_MODES:
            raise ValueError(f"offload_experts must be one of {OFFLOAD_EXPERTS_MODES}, got {mode!r}")
        if chunk_size is not None:
            if isinstance(chunk_size, bool) or int(chunk_size) < 1:
                raise ValueError(f"offload_expert_chunk must be a positive integer >= 1, got {chunk_size!r}")
            chunk_size = int(chunk_size)
        self.offload_experts = mode
        self.offload_expert_chunk = chunk_size
        if vram_headroom_bytes is not None:
            self.offload_vram_headroom_bytes = max(0, int(vram_headroom_bytes))
        if chunk_budget_bytes is not None:
            self.offload_chunk_budget_bytes = max(1, int(chunk_budget_bytes))
        if log is not None:
            self.offload_log = log

    def expert_tensor_names(self, prefix: str = "") -> tuple[str, ...]:
        """Fused routed-expert parameter names relative to a decoder layer (or MTP block with ``prefix='layers.0.'``)."""
        st = getattr(self, "st", None)
        ex_cfg = (st.arch.get("experts") or {}) if st is not None else {}
        xm = ex_cfg.get("module")
        if not xm:
            return ()
        base = f"{prefix}{xm}"
        return (f"{base}.gate_up_proj", f"{base}.down_proj")

    def _plan_layer_offload(self, raw: dict, where: str, prefix: str = "") -> tuple[set[str], int | None]:
        """Decide whether routed experts of ``where`` stay in CPU RAM and compute their streaming chunk size.

        Returns ``(offload_param_names, chunk_size)``. Fast-exits with ``(set(), None)`` (zero overhead)
        when ``offload_experts == 'never'``, when ``raw`` has no 3D routed experts, or in ``auto`` mode
        when experts + dense weights fit comfortably inside available GPU VRAM headroom.
        """
        mode = getattr(self, "offload_experts", "auto")
        if mode == "never":
            return set(), None
        from fitq.format.blockfp_gpu import PackedBlockFP

        def _is_raw_tensor(v) -> bool:
            return isinstance(v, (torch.Tensor, PackedBlockFP))

        def _raw_ndim(v) -> int:
            return v.dim() if isinstance(v, torch.Tensor) else len(v.shape)

        def _raw_bytes(v) -> int:
            if isinstance(v, torch.Tensor):
                return int(v.numel()) * (item_b if v.is_floating_point() else int(v.element_size()))
            n = 1
            for s in v.shape:
                n *= int(s)
            return n * item_b

        exp_names = [
            n for n in self.expert_tensor_names(prefix)
            if n in raw and _is_raw_tensor(raw[n]) and _raw_ndim(raw[n]) == 3
        ]
        if not exp_names:
            return set(), None
        item_b = torch.empty((), dtype=self.dtype).element_size()
        exp_bytes = sum(_raw_bytes(raw[n]) for n in exp_names)
        E = int(raw[exp_names[0]].shape[0])
        per_exp_bytes = max(1, exp_bytes // max(1, E))
        dev_obj = torch.device(self.dev)
        is_cuda = dev_obj.type == "cuda" and torch.cuda.is_available()
        override = getattr(self, "_offload_free_vram_override", None)
        headroom = int(getattr(self, "offload_vram_headroom_bytes", DEFAULT_OFFLOAD_HEADROOM_BYTES))
        avail_vram: int | None = None
        usable: int | None = None
        if override is not None:
            avail_vram = max(0, int(override))
            usable = max(0, avail_vram - headroom)
        elif is_cuda:
            free_b, total_b = torch.cuda.mem_get_info(dev_obj)
            cached_free = max(0, int(torch.cuda.memory_reserved(dev_obj)) - int(torch.cuda.memory_allocated(dev_obj)))
            avail_vram = int(free_b) + cached_free
            eff_headroom = min(headroom, int(0.25 * int(total_b)))
            usable = max(0, avail_vram - eff_headroom)
        dense_bytes = sum(
            _raw_bytes(t)
            for n, t in raw.items()
            if n not in exp_names and _is_raw_tensor(t)
        )
        if mode == "always":
            trigger = True
        else:
            trigger = usable is not None and (exp_bytes + dense_bytes) > usable
        if not trigger:
            return set(), None
        explicit = getattr(self, "offload_expert_chunk", None)
        if explicit is not None:
            chunk_size = max(1, min(E, int(explicit)))
        else:
            budget = int(getattr(self, "offload_chunk_budget_bytes", DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES))
            if avail_vram is not None:
                budget = min(budget, max(per_exp_bytes, int(0.25 * avail_vram)))
            raw_chunk = max(1, min(E, budget // per_exp_bytes))
            chunk_size = (raw_chunk // 16) * 16 if (raw_chunk >= 16 and raw_chunk < E) else raw_chunk
        log_fn = getattr(self, "offload_log", None) or (lambda msg: print(msg, flush=True))
        if mode == "always":
            reason = "forced (--offload-experts always)"
        else:
            reason = (
                f"auto: experts+dense {(exp_bytes + dense_bytes) / (1 << 30):.2f} GiB > "
                f"usable VRAM {usable / (1 << 30):.2f} GiB (free {avail_vram / (1 << 30):.2f} GiB)"
            )
        chunk_gib = (chunk_size * per_exp_bytes) / (1 << 30)
        log_fn(
            f"[offload-experts] {where}: keeping {E} routed experts on CPU RAM "
            f"({exp_bytes / (1 << 30):.2f} GiB), streaming chunks of {chunk_size} experts "
            f"({chunk_gib:.2f} GiB/chunk) [{reason}]"
        )
        return set(exp_names), int(chunk_size)

    def _mark_offloaded_experts(self, ex, chunk_size: int | None) -> None:
        if ex is None or chunk_size is None:
            return
        ex._offload_experts = True
        ex._offload_expert_chunk = int(chunk_size)
        ex._offload_chunk_budget_bytes = int(
            getattr(self, "offload_chunk_budget_bytes", DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES)
        )

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):
        from transformers import AutoConfig
        self.path = Path(path)
        self.dev, self.dtype = device, dtype
        self.st = st = settings or for_model(path)
        self.ck = Checkpoint(path)
        trust_rc = os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=trust_rc)
        self.model_type = cfg.model_type
        if self.model_type not in st.model_types or st.arch["code_path"] != self.CODE_PATH:
            raise ValueError(f"{path}: model_type {self.model_type!r} with settings {st.name} (code path "
                             f"{st.arch['code_path']}) is not a {type(self).__name__} model")
        from fitq.convert.settings import SettingsError
        mod_name = st.arch["transformers_module"]
        try:
            self.M = M = importlib.import_module(mod_name)
        except ImportError as e:
            raise SettingsError(
                f"{path}: cannot import transformers module {mod_name!r} for model_type={self.model_type!r} ({e}); "
                f"upgrade transformers or pass --model-settings FILE"
            ) from None
        c = st.arch["classes"]

        def _resolve_cls(role_key: str, suffixes: tuple[str, ...]):
            cname = c.get(role_key)
            if isinstance(cname, str) and hasattr(M, cname):
                return getattr(M, cname)
            cands = [k for k in dir(M) if isinstance(getattr(M, k, None), type) and k.endswith(suffixes)]
            if cands:
                return getattr(M, sorted(cands, key=len)[0])
            raise SettingsError(
                f"{path}: class {cname!r} ({role_key}) not found in {mod_name} for model_type={self.model_type!r}; "
                f"pass --model-settings FILE"
            )

        self.Layer = _resolve_cls("layer", ("DecoderLayer",))
        self.Norm = _resolve_cls("norm", ("RMSNorm", "LayerNorm"))
        self.Rot = _resolve_cls("rotary", ("RotaryEmbedding",))
        self.tc = getattr(cfg, st.arch["text_config"]) if st.arch["text_config"] else cfg
        self.tc._attn_implementation = "sdpa"
        self.tc.use_cache = False
        self.check_layer_types()
        self.n_layers = self.tc.num_hidden_layers
        self.D = self.tc.hidden_size
        self.moe = st.moe
        self.W = self.D   # width of the hidden states passed from layer to layer (Qwen3.5: the hidden size)
        self.tied = bool(getattr(cfg, "tie_word_embeddings", False) or getattr(self.tc, "tie_word_embeddings", False))
        self.head_name = st.head_name if self.ck.has(st.head_name) else st.embedding_name
        if not self.ck.has(st.head_name) and not self.tied:
            raise KeyError(f"{path}: no {st.head_name} and the config does not tie the embeddings")
        self.embed_w = self.ck.get(st.embedding_name).to(device, dtype)
        norm_eps = getattr(self.tc, "rms_norm_eps", None)
        if norm_eps is None:
            norm_eps = getattr(self.tc, "layer_norm_eps", 1e-5)
        with torch.device("meta"):
            norm = self.Norm(self.D, eps=norm_eps)
        norm = norm.to(dtype)
        norm_params = dict(norm.named_parameters())
        norm_filled: set[str] = set()
        if "weight" in norm_params:
            set_module_tensor(norm, "weight", self.ck.get(st.final_norm_name).to(device, dtype))
            norm_filled.add("weight")
        if "bias" in norm_params and st.final_norm_name.endswith(".weight"):
            bias_k = st.final_norm_name[: -len(".weight")] + ".bias"
            if self.ck.has(bias_k):
                set_module_tensor(norm, "bias", self.ck.get(bias_k).to(device, dtype))
                norm_filled.add("bias")
        norm_missing = [n for n in norm_params if n not in norm_filled]
        if norm_missing:
            raise KeyError(f"{path}: final norm parameters without a checkpoint tensor: {norm_missing}")
        refuse_empty_buffers(norm, "final norm", norm_filled)
        self.norm = norm.eval().requires_grad_(False)
        self.rotary = self.Rot(self.tc).to(device)
        keep_fp32: list[str] = []
        for obj in vars(M).values():
            if isinstance(obj, type) and obj.__name__.endswith("PreTrainedModel"):
                strict = getattr(obj, "_keep_in_fp32_modules_strict", None)
                if strict:
                    keep_fp32.extend(str(k) for k in strict)
        self.keep_fp32 = tuple(dict.fromkeys(keep_fp32))
        self._kw: dict = {}

    @property
    def layer_types(self) -> list:
        """the type of every decoder layer: the config's layer_types, else architecture.default_layer_type for all"""
        lt = getattr(self.tc, "layer_types", None)
        return list(lt) if lt else [self.st.arch["default_layer_type"]] * self.tc.num_hidden_layers

    def check_layer_types(self) -> None:
        """every layer type of the config must have an entry in the settings (architecture.layer_types)"""
        bad = sorted(set(self.layer_types) - set(self.st.arch["layer_types"]))
        if bad:
            raise ValueError(f"{self.path}: layer types {bad} are not covered by the model settings {self.st.name} "
                             f"(architecture.layer_types {sorted(self.st.arch['layer_types'])})")

    def identity(self) -> dict:
        d = self.ck.identity()
        d.update(model_type=self.model_type, layers=self.n_layers, hidden=self.D, moe=self.moe, tied=self.tied,
                 mtp=self.has_mtp, config=self.config_json())
        return d

    # -- tokenizer ----------------------------------------------------------------------------------------------------
    @property
    def tok(self):
        from transformers import AutoTokenizer
        trust_rc = os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
        return AutoTokenizer.from_pretrained(self.path, trust_remote_code=trust_rc)

    # -- layers ---------------------------------------------------------------------------------------------------------
    def layer_prefix(self, l: int) -> str:
        return self.st.layer_prefix(l)

    def layer_names(self, l: int) -> list[str]:
        """checkpoint names of decoder layer l's tensors (family hook)"""
        return self.ck.names(self.layer_prefix(l))

    def read_layer(self, l: int, pool=None) -> dict:
        """layer l's tensors as host copies (Checkpoint.get; block-scaled FP4/FP8 weights staged compactly as
        PackedBlockFP for chunked GPU-LUT dequantization in build_layer); pool: a thread pool reading in parallel
        pieces (Checkpoint.get_many: the same bytes)"""
        from fitq.format.blockfp_gpu import PackedBlockFP, is_packed_blockfp_source
        p, names = self.layer_prefix(l), self.layer_names(l)
        plain_names, blk_items = [], []
        for k in names:
            bfp = self.ck.blockfp(k)
            if bfp is not None and is_packed_blockfp_source(bfp):
                blk_items.append((k, bfp))
            else:
                plain_names.append(k)
        got_plain = (
            dict(zip(plain_names, self.ck.get_many(plain_names, pool)))
            if (plain_names and pool is not None)
            else {k: self.ck.get(k) for k in plain_names}
        )
        if blk_items:
            if pool is not None and len(blk_items) > 1:
                got_blk = {k: pk for (k, _), pk in zip(blk_items, pool.map(lambda it: PackedBlockFP.from_block_source(it[1]), blk_items))}
            else:
                got_blk = {k: PackedBlockFP.from_block_source(bfp) for k, bfp in blk_items}
        else:
            got_blk = {}
        return {k[len(p):]: (got_blk[k] if k in got_blk else got_plain[k]) for k in names}

    def new_layer(self, l: int) -> nn.Module:
        """Decoder layer l on the meta device (family hook)."""
        return self.Layer(self.tc, l)

    def patch_layer(self, layer, l: int) -> None:
        """Forwards replaced after filling (family hook; the experts and router are patched by build_layer)."""

    _KEEP_FP32_LEAVES = frozenset({"A_log", "dt_bias", "e_score_correction_bias"})

    def _param_dtype(self, name: str, p: torch.Tensor, t) -> torch.dtype:
        if not p.is_floating_point():
            return p.dtype
        if self.dtype in (torch.float16, torch.bfloat16):
            if any(k in name for k in getattr(self, "keep_fp32", ())):
                return torch.float32
            if getattr(t, "dtype", None) == torch.float32 and name.rsplit(".", 1)[-1] in self._KEEP_FP32_LEAVES:
                return torch.float32
        return self.dtype

    def build_layer(self, l: int, raw: dict | None = None) -> nn.Module:
        from fitq.format.blockfp_gpu import materialize_tensor
        raw = self.read_layer(l, self.read_pool) if raw is None else raw
        offload_names, chunk_size = self._plan_layer_offload(raw, f"layer {l}")
        with torch.device("meta"):
            layer = self.new_layer(l)
        layer = layer.to(self.dtype)
        params = dict(layer.named_parameters()) | dict(layer.named_buffers())
        filled = set()
        for name, t in raw.items():
            if name not in params:
                raise KeyError(f"layer {l}: checkpoint tensor {name} is not a parameter of {type(layer).__name__}")
            p = params[name]
            if tuple(p.shape) != tuple(t.shape):
                raise ValueError(f"layer {l}: {name} shape {tuple(t.shape)} != module {tuple(p.shape)}")
            dst_dt = self._param_dtype(name, p, t)
            target_dev = torch.device("cpu") if name in offload_names else self.dev
            set_module_tensor(layer, name, materialize_tensor(t, target_dev, dst_dt, compute_device=self.dev))
            filled.add(name)
        missing = [n for n, _ in layer.named_parameters() if n not in filled]
        if missing:
            raise KeyError(f"layer {l}: parameters without a checkpoint tensor: {missing}")
        refuse_empty_buffers(layer, f"layer {l}", filled)
        layer.eval().requires_grad_(False)
        ex = self.experts(layer)
        if ex is not None:
            if not getattr(ex, "_custom_forward", False):
                ex.forward = grouped_experts_forward.__get__(ex)
            if offload_names:
                self._mark_offloaded_experts(ex, chunk_size)
            pin_router(self.router(layer), self.st.arch["routers"])
            ex.fitq_blocks = self.expert_blocks(l)   # width 'asis': the shipped bytes (fitq.convert.layer.asis_record)
        self.patch_layer(layer, l)
        return layer

    def experts(self, layer):
        ex = _attr(layer, self.st.arch["experts"]["module"])
        gu = getattr(ex, "gate_up_proj", None)
        return ex if isinstance(gu, torch.Tensor) and gu.dim() == 3 else None

    def expert_blocks(self, l: int) -> dict:
        """{kind: (fitq.format.blockfp.BlockSource, row order | None)} of layer l's routed experts shipped block-scaled
        (NVFP4 / MXFP8, fused gate_up / down checkpoint tensors after architecture.checkpoint_renames; gate_up rows
        in the module's order by architecture.experts.gate_up_rows); {} when none is"""
        from fitq.format.blockfp import gate_up_order
        p, xm = self.layer_prefix(l), self.st.arch["experts"]["module"]
        out = {}
        for k in self.layer_names(l):
            src = self.ck.blockfp(k)
            if src is None:
                continue
            r = k[len(p):]
            for a, b in (self.st.arch.get("checkpoint_renames") or {}).items():
                r = r.replace(a, b)
            if r == xm + ".gate_up_proj" and src.experts:
                out["gate_up"] = (src, gate_up_order(src.shape[1], self.st.arch["experts"].get("gate_up_rows",
                                                                                               "stacked")))
            elif r == xm + ".down_proj" and src.experts:
                out["down"] = (src, None)
        return out

    def router(self, layer):
        return _attr(layer, self.st.arch["experts"]["router"])

    def moe_block(self, layer):
        """the module holding the routed experts and the router (its output = the MoE block output): the parent of the
        settings' experts module"""
        return _attr(layer, self.st.arch["experts"]["module"].rpartition(".")[0])

    @property
    def no_grad_linears(self) -> tuple:
        """linears without a gradient (architecture.no_grad_linears): rounded one-sided whatever the recipe"""
        return tuple(self.st.arch["no_grad_linears"])

    def layer_kwargs(self, B: int, S: int) -> dict:
        """The kwargs Qwen3_5(Moe)TextModel.forward passes to decoder layer i (plain causal batch, positions 0..S-1),
        made by transformers' own functions; keyed by layer type."""
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).view(1, 1, -1).expand(4, B, -1)
            text_pos, pos3 = pos[0], pos[1:]
            mk = dict(config=self.tc, inputs_embeds=x, attention_mask=None, past_key_values=None, position_ids=text_pos)
            masks = {t: getattr(self.M, fn)(**mk) for t, fn in self.st.arch["layer_types"].items()}
            pe = self.rotary(x, pos3)
            self._kw = {key: {t: dict(position_embeddings=pe, attention_mask=m, position_ids=text_pos,
                                      past_key_values=None, use_cache=False) for t, m in masks.items()}}
        return self._kw[key]

    def layer_kwargs_for(self, l: int, B: int, S: int) -> dict:
        """the kwargs decoder layer l is called with (default: its layer type's entry of layer_kwargs)"""
        return self.layer_kwargs(B, S)[self.layer_types[l]]

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes: int | None = None):
        """Preload host-side PLE n-gram rows for `layers` over `ids_list` (no-op for families without PLE)."""
        yield

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        """Decoder layer l on hidden states x [B, S, W]; ids [B, S] = the rows' token ids (unused by Qwen3.5; families
        with token-id inputs inside a layer need them)."""
        B, S, _ = x.shape
        y = layer(x, **self.layer_kwargs_for(l, B, S))
        return y[0] if isinstance(y, (tuple, list)) else y

    # -- ends -------------------------------------------------------------------------------------------------------------
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.dev), self.embed_w)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.to(self.dev))

    def head_weight(self) -> torch.Tensor:
        return self.ck.get(self.head_name)

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """the model's logits from the head's input h (final()'s output) and the head weight W (a family with a logit
        scale or soft cap replaces this)"""
        return F.linear(h, W)

    # -- drafting block layout (hooks): its decoder layer inside the block and where its records go
    def mtp_layer(self, m) -> nn.Module:
        """the drafting block's decoder layer (the one holding its routed experts): Qwen's block keeps it at layers.0"""
        return m.layers[0]

    @property
    def mtp_records(self) -> tuple:
        """(record layer field, module prefix of mtp_layer inside the block) of the drafting block's records: Qwen's
        'mtp.' names lie outside the layer prefix (layer -1) and its decoder layer is the block's 'layers.0.'"""
        return -1, "layers.0."

    # -- MTP block (mtp.*): fc(cat(pre_fc_norm_embedding(embed(token t+1)), pre_fc_norm_hidden(h_t))) -> one full
    # attention decoder layer -> norm -> the model's head (vLLM qwen3_5_mtp.py / qwen3_next_mtp.py; h_t = the trunk's
    # final-norm output, as vLLM passes the target model's hidden states)
    @property
    def has_mtp(self) -> bool:
        d = self.st.drafting
        return d is not None and self.ck.has(d["marker"])

    def check_mtp(self) -> str:
        """the drafting block's checkpoint prefix, after the checks of the settings (marker present, layer count)"""
        d = self.st.drafting
        if not self.has_mtp:
            raise KeyError(f"{self.path}: no MTP block ({d['marker'] if d else 'the settings name none'})")
        n = getattr(self.tc, d["layers_key"], 1)
        if n not in d["layers"]:
            raise ValueError(f"MTP with {n} layers is not supported (settings {self.st.name}: {d['layers']})")
        return d["prefix"]

    def build_mtp(self) -> nn.Module:
        import copy
        import re
        pre = self.check_mtp()
        tc_m = copy.deepcopy(self.tc)
        tc_m.layer_types = list(self.tc.layer_types) + ["full_attention"]
        tc_m.num_hidden_layers = self.n_layers + 1
        with torch.device("meta"):
            m = nn.Module()
            m.fc = nn.Linear(2 * self.D, self.D, bias=False)
            mtp_eps = getattr(self.tc, "rms_norm_eps", None)
            if mtp_eps is None:
                mtp_eps = getattr(self.tc, "layer_norm_eps", 1e-5)
            m.pre_fc_norm_embedding = self.Norm(self.D, eps=mtp_eps)
            m.pre_fc_norm_hidden = self.Norm(self.D, eps=mtp_eps)
            m.norm = self.Norm(self.D, eps=mtp_eps)
            m.layers = nn.ModuleList([self.Layer(tc_m, self.n_layers)])
        m = m.to(self.dtype)
        meta_params = dict(m.named_parameters())
        offload_names, chunk_size = self._plan_layer_offload(meta_params, "MTP", prefix="layers.0.")
        for pname, p in meta_params.items():
            target_dev = torch.device("cpu") if pname in offload_names else self.dev
            set_module_tensor(m, pname, torch.empty(p.shape, dtype=p.dtype, device=target_dev))
        for bname, b in list(m.named_buffers()):
            set_module_tensor(m, bname, torch.empty(b.shape, dtype=b.dtype, device=self.dev))
        params = dict(m.named_parameters())
        filled = set()
        exp_re = re.compile(r"^layers\.0\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
        for k in self.ck.names(pre):
            rel = k[len(pre):]
            t = self.ck.get(k)
            mm = exp_re.match(rel)
            if mm:   # per-expert checkpoint tensors -> fused parameter slices
                e, p = int(mm.group(1)), mm.group(2)
                if p == "down":
                    params["layers.0.mlp.experts.down_proj"].data[e].copy_(t)
                    filled.add("layers.0.mlp.experts.down_proj")
                else:
                    gu = params["layers.0.mlp.experts.gate_up_proj"].data
                    I = gu.shape[1] // 2
                    (gu[e, :I] if p == "gate" else gu[e, I:]).copy_(t)
                    filled.add("layers.0.mlp.experts.gate_up_proj")
                continue
            if rel not in params:
                raise KeyError(f"MTP: checkpoint tensor {k} is not a parameter of the MTP block")
            if tuple(params[rel].shape) != tuple(t.shape):
                raise ValueError(f"MTP: {k} shape {tuple(t.shape)} != {tuple(params[rel].shape)}")
            dst_dt = self._param_dtype(rel, params[rel], t)
            target_dev = torch.device("cpu") if rel in offload_names else self.dev
            params[rel].data = t.to(target_dev, dst_dt)
            filled.add(rel)
        missing = [n_ for n_ in params if n_ not in filled]
        if missing:
            raise KeyError(f"MTP: parameters without a checkpoint tensor: {missing}")
        refuse_empty_buffers(m, "MTP", filled)
        m.eval().requires_grad_(False)
        ex = self.experts(m.layers[0])
        if ex is not None:
            ex.forward = grouped_experts_forward.__get__(ex)
            if offload_names:
                self._mark_offloaded_experts(ex, chunk_size)
            pin_router(self.router(m.layers[0]), self.st.arch["routers"])
        return m

    def mtp_input(self, h_last: torch.Tensor) -> torch.Tensor:
        """What run_mtp takes from the trunk, given the last decoder layer's output: Qwen3.5 = the final-norm output
        (the head's input, as vLLM passes the target model's hidden states)."""
        return self.final(h_last)

    def run_mtp(self, m, h_final: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """MTP output (after its norm) at positions 0..S-2: predicts token t+2 from h_t and token t+1."""
        e = m.pre_fc_norm_embedding(self.embed(ids[:, 1:]))
        h = m.pre_fc_norm_hidden(h_final[:, :-1].to(self.dev))
        x = m.fc(torch.cat([e, h], -1))
        B, S1, _ = x.shape
        kw = self.layer_kwargs(B, S1)["full_attention"]
        y = m.layers[0](x, **kw)
        y = y[0] if isinstance(y, (tuple, list)) else y
        return m.norm(y)

    def config_json(self) -> dict:
        return json.loads((self.path / "config.json").read_text())


class DecoderArch(Qwen35Arch):
    """A plain transformers decoder-only text model (code path 'decoder': Llama and the families built like it): the
    settings name its module, layer / norm / rotary classes, prefix, layer types (config layer_types, else
    architecture.default_layer_type) and their mask functions. Positions are plain [B, S] ids; every decoder layer is
    called as the family's own TextModel.forward calls it. A layer's checkpoint tensors are renamed as transformers
    renames them on load (architecture.checkpoint_renames: substring -> replacement) and, for experts stored one per
    expert (architecture.experts.layout 'per_expert_checkpoint': <module>.<e>.{gate,up,down}_proj.weight), stacked
    into the fused parameters (gate_up = [gate; up] per expert, as transformers' load-time conversion); tensors that
    transformers concatenates on load (architecture.checkpoint_concat: parameter name -> [checkpoint names], names
    relative to the layer after the renames, joined along dim 0 in that order; e.g. GLM-5.3 Flash's q/k/v_conv1d) are
    concatenated; a fused gate_up stored with interleaved gate / up rows (architecture.experts.gate_up_rows
    'interleaved': Inkling-2, transformers' Interleave(dim=1)) is put in the module's order (gate rows, then up rows).
    Families with more (a normed embedding, layers without positions, a logit scale) subclass this and
    replace the hooks (embed, layer_kwargs_for, logits)."""
    CODE_PATH = "decoder"

    def read_layer(self, l: int, pool=None) -> dict:
        from fitq.format.blockfp_gpu import PackedBlockFP, materialize_tensor
        raw = super().read_layer(l, pool)
        for a, b in (self.st.arch.get("checkpoint_renames") or {}).items():
            raw = {k.replace(a, b): t for k, t in raw.items()}
        ex = self.st.arch["experts"]
        gk = ex["module"] + ".gate_up_proj"
        if ex.get("gate_up_rows", "stacked") != "stacked" and gk in raw:   # e.g. Inkling-2: interleaved gate / up rows
            from fitq.format.blockfp import gate_up_order
            order = gate_up_order(raw[gk].shape[1], ex["gate_up_rows"])
            if isinstance(raw[gk], PackedBlockFP):
                raw[gk] = raw[gk].with_row_order(order)
            else:
                raw[gk] = raw[gk][:, torch.from_numpy(order)].contiguous()
        if ex.get("layout") == "per_expert_checkpoint":
            import re
            rx = re.compile("^" + re.escape(ex["module"]) + r"\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$")
            proj_map = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down", "w1": "gate", "w3": "up", "w2": "down"}
            parts: dict = {}
            for k in [k for k in raw if rx.match(k)]:
                m = rx.match(k)
                parts.setdefault(proj_map[m.group(2)], {})[int(m.group(1))] = raw.pop(k)
            if parts:
                if "down" not in parts or "gate" not in parts or "up" not in parts:
                    raise KeyError(f"layer {l}: experts of {ex['module']} missing gate/up/down projections (got {sorted(parts)})")
                E = len(parts["down"])
                if any(sorted(p) != list(range(E)) for p in parts.values()):
                    raise KeyError(f"layer {l}: experts of {ex['module']} are not 0..{E - 1} in every kind")
                gates = [parts["gate"][e] for e in range(E)]
                ups = [parts["up"][e] for e in range(E)]
                downs = [parts["down"][e] for e in range(E)]
                if all(isinstance(x, PackedBlockFP) for x in gates) and all(isinstance(x, PackedBlockFP) for x in ups):
                    raw[ex["module"] + ".gate_up_proj"] = PackedBlockFP.concat_rows(
                        PackedBlockFP.stack_experts(gates),
                        PackedBlockFP.stack_experts(ups),
                    )
                else:
                    raw[ex["module"] + ".gate_up_proj"] = torch.stack(
                        [
                            torch.cat(
                                [
                                    materialize_tensor(gates[e], "cpu", torch.float32) if isinstance(gates[e], PackedBlockFP) else gates[e],
                                    materialize_tensor(ups[e], "cpu", torch.float32) if isinstance(ups[e], PackedBlockFP) else ups[e],
                                ],
                                0,
                            )
                            for e in range(E)
                        ]
                    )
                if all(isinstance(x, PackedBlockFP) for x in downs):
                    raw[ex["module"] + ".down_proj"] = PackedBlockFP.stack_experts(downs)
                else:
                    raw[ex["module"] + ".down_proj"] = torch.stack(
                        [materialize_tensor(downs[e], "cpu", torch.float32) if isinstance(downs[e], PackedBlockFP) else downs[e] for e in range(E)]
                    )
        for dst, srcs in (self.st.arch.get("checkpoint_concat") or {}).items():
            got = [raw.pop(s) for s in srcs if s in raw]
            if got and len(got) != len(srcs):
                raise KeyError(f"layer {l}: {dst} is the concatenation of {srcs}; the checkpoint has {len(got)} of them")
            if got:
                got_t = [
                    materialize_tensor(x, "cpu", torch.float32) if isinstance(x, PackedBlockFP) else x
                    for x in got
                ]
                raw[dst] = torch.cat(got_t, 0)
        return raw

    def layer_kwargs(self, B: int, S: int) -> dict:
        """The kwargs the family's TextModel.forward passes to a decoder layer of each type (plain causal batch,
        positions 0..S-1), made by transformers' own functions."""
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).view(1, -1).expand(B, -1)
            mk = dict(config=self.tc, inputs_embeds=x, attention_mask=None, past_key_values=None, position_ids=pos)
            needed_types = set(self.layer_types)
            def _mask_fn(fn_name: str):
                if hasattr(self.M, fn_name):
                    return getattr(self.M, fn_name)
                try:
                    return getattr(importlib.import_module("transformers.masking_utils"), fn_name)
                except (ImportError, AttributeError):
                    raise AttributeError(f"mask function {fn_name!r} not found in {self.M.__name__} or transformers.masking_utils") from None
            masks = {
                t: _mask_fn(fn)(**mk)
                for t, fn in self.st.arch["layer_types"].items()
                if t in needed_types
            }
            import inspect as _inspect
            rot_fn = getattr(self.rotary, "forward", self.rotary)
            per_type_rot = "layer_type" in _inspect.signature(rot_fn).parameters
            pe_shared = None if per_type_rot else self.rotary(x, pos)
            self._kw = {
                key: {
                    t: dict(
                        position_embeddings=(self.rotary(x, pos, layer_type=t) if per_type_rot else pe_shared),
                        attention_mask=m,
                        position_ids=pos,
                        past_key_values=None,
                        use_cache=False,
                    )
                    for t, m in masks.items()
                }
            }
        return self._kw[key]

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        out = super().embed(ids)
        mt = (getattr(self.tc, "model_type", None) or self.model_type or "").lower()
        if mt.startswith("gemma"):
            out = out * math.sqrt(self.D)
        return out

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        out = super().logits(h, W)
        softcap = getattr(self.tc, "final_logit_softcapping", None)
        if softcap:
            out = softcap * torch.tanh(out / softcap)
        return out


# Clean public alias for contributors authoring custom model-family plugins.
BaseArch = Qwen35Arch


def load_arch(
    path,
    device="cuda",
    dtype=torch.bfloat16,
    settings=None,
    *,
    offload_experts: str = "auto",
    offload_expert_chunk: int | None = None,
) -> BaseArch:
    """Load the model adapter class for ``path`` via its settings' ``architecture.code_path``.

    Resolves built-in adapters in ``fitq/convert/families/*.py`` (via ``@register_family``),
    runtime-registered families, and optional ``fitq.families`` package entry points.
    """
    discover_family_code_paths()
    _load_external_family_entrypoints()
    st = settings if isinstance(settings, ModelSettings) else for_model(path, settings)
    cp = st.arch["code_path"]
    if cp in _FAMILY_CLASSES:
        arch = _FAMILY_CLASSES[cp](path, device, dtype, st)
    else:
        mod, cls = CODE_PATHS[cp]
        arch = getattr(importlib.import_module(mod), cls)(path, device, dtype, st)
    if hasattr(arch, "configure_expert_offload"):
        arch.configure_expert_offload(offload_experts, offload_expert_chunk)
    return arch
