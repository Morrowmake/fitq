# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Shared building blocks for FITQ model-family adapters (routers, expert dispatch, tensor I/O, host tables)."""
from __future__ import annotations

import contextlib
import json
import math
import re
import threading
import types
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.expert_upload import expert_to_device
from fitq.convert.families.registry import ROUTER_FUNCTIONS, register_router
from fitq.convert.mapped_rows import gather_mapped_rows
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info, mm_f32

_ROUTER_OK: dict = {}

OFFLOAD_EXPERTS_MODES = ("auto", "always", "never")
EXPERT_SOURCE_MODES = ("auto", "copy", "mmap")
DEFAULT_OFFLOAD_HEADROOM_BYTES = 10 << 30      # 10 GiB working headroom on GPU
DEFAULT_OFFLOAD_CHUNK_BUDGET_BYTES = 4 << 30   # <= 4 GiB per streamed expert chunk
DEFAULT_OFFLOAD_TAP_CHUNK = 64                 # conservative fallback tap_chunk when caller leaves it unset


def estimate_moe_working_bytes(tap_c: int, D: int, I: int, *, I2: int | None = None) -> tuple[int, int]:
    """Estimate peak GPU VRAM ``(tap_bytes, round_bytes)`` for ``tap_c`` routed experts.

    - ``tap_bytes``: peak ``ExpertTap`` FP64 accumulation + FP32 materialization in ``tap.result()``
      (``12 * C * (D^2 + 2 * I^2) + 12 * D^2``).
    - ``round_bytes``: simultaneously live ``eres`` FP32 tap outputs
      (``4 * C * (D^2 + 2 * I^2) + 4 * D^2``) plus batched one-sided LDLQ + trellis rounding working set
      for ``C`` experts (matching ``layer._max_onesided_expert_batch``:
      ``4 * C * (14 * I * D + 4 * D^2 + 4 * I^2)`` for gated ``I2 = 2 * I``).
    """
    c = int(tap_c)
    if c <= 0 or D <= 0 or I <= 0:
        return 0, 0
    d = int(D)
    i = int(I)
    i2_dim = 2 * i if I2 is None else int(I2)
    d2 = d * d
    i2 = i * i
    tap_bytes = 12 * c * (d2 + 2 * i2) + 12 * d2
    eres_bytes = 4 * c * (d2 + 2 * i2) + 4 * d2
    # Live FP32 weight + LDLQ/Q/states scratch: 2*(I2+I)*D (Ws + Wr) + 4*max(I2,I)*D (W_work/Q_all/res/bufs)
    w_elems = (2 * (i2_dim + i) + 4 * max(i2_dim, i)) * d
    round_work_bytes = 4 * c * (w_elems + 4 * d2 + 4 * i2)
    return tap_bytes, eres_bytes + round_work_bytes


def auto_cap_moe_tap_chunk(
    tap_chunk: int,
    D: int,
    I: int,
    total_vram_bytes: int | None,
    *,
    I2: int | None = None,
    headroom_bytes: int = DEFAULT_OFFLOAD_HEADROOM_BYTES,
    max_vram_frac: float = 0.55,
) -> int:
    """Auto-cap a default MoE ``tap_chunk`` (``64 -> 32 -> 16 -> 8``) when tap/round VRAM alone crowds the card.

    Uses deterministic total card VRAM (not noisy instantaneous free VRAM) so multi-GPU lead/workers
    and crash-resumes always pick the exact same chunk size.
    """
    c = int(tap_chunk)
    if total_vram_bytes is None or total_vram_bytes <= 0 or c <= 8 or D <= 0 or I <= 0:
        return c
    budget = max(0, min(int(total_vram_bytes * max_vram_frac), int(total_vram_bytes) - int(headroom_bytes)))
    tap_b, round_b = estimate_moe_working_bytes(c, D, I, I2=I2)
    if max(tap_b, round_b) <= budget:
        return c
    for cand in (64, 32, 16, 8):
        if cand >= c:
            continue
        tap_b, round_b = estimate_moe_working_bytes(cand, D, I, I2=I2)
        if max(tap_b, round_b) <= budget:
            return cand
    return 8


def read_moe_dims(model_dir: Path, st=None) -> tuple[int, int]:
    """Read ``(hidden_size, moe_intermediate_size)`` from ``config.json`` (returns ``(0, 0)`` if unavailable)."""
    cfg_p = Path(model_dir) / "config.json"
    if not cfg_p.is_file():
        return 0, 0
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0, 0
    if not isinstance(cfg, dict):
        return 0, 0
    tc_key = st.arch.get("text_config") if (st is not None and hasattr(st, "arch")) else "text_config"
    tc = cfg.get(tc_key) if (tc_key and isinstance(cfg.get(tc_key), dict)) else cfg
    d = int(tc.get("hidden_size") or cfg.get("hidden_size") or 0)
    i = int(
        tc.get("moe_intermediate_size")
        or cfg.get("moe_intermediate_size")
        or tc.get("intermediate_size")
        or cfg.get("intermediate_size")
        or 0
    )
    return d, i


def cuda_total_vram_bytes(device) -> int | None:
    """Return deterministic total VRAM bytes for a CUDA device (respecting memory-fraction caps), else None."""
    try:
        d = torch.device(device)
    except (TypeError, ValueError, RuntimeError):
        return None
    if d.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        _, total_b = _cap_mem_get_info(d)
        return int(total_b)
    except Exception:
        return None


# ----------------------------------------------------------------------------------------------------------------------
# Pinned deterministic MoE routers
# ----------------------------------------------------------------------------------------------------------------------
def topk_lowest(v: torch.Tensor, k: int):
    """(values, indices) of the k largest entries, largest first; ties to the lowest index (stable sort)."""
    s = torch.sort(v, dim=-1, descending=True, stable=True)
    return s.values[..., :k], s.indices[..., :k]


@register_router("softmax_topk_renorm")
def _route_softmax(self, hidden_states):
    """Softmax over all experts in fp32, top-k of logits (lowest-index tie-break), unconditionally renormalised."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x, self.weight)
    probs = F.softmax(logits, dtype=torch.float, dim=-1)
    idx = topk_lowest(logits, self.top_k)[1]
    val = probs.gather(-1, idx)
    val = val / val.sum(dim=-1, keepdim=True)
    return logits, val.to(logits.dtype), idx


@register_router("softmax_topk")
def _route_softmax_flag(self, hidden_states):
    """Softmax over all experts in fp32, top-k (lowest-index tie-break), renormalised iff ``self.norm_topk_prob``."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x, self.weight)
    probs = F.softmax(logits, dtype=torch.float, dim=-1)
    idx = topk_lowest(logits, self.top_k)[1]
    val = probs.gather(-1, idx)
    if self.norm_topk_prob:
        val = val / val.sum(dim=-1, keepdim=True)
    return logits, val.to(logits.dtype), idx


@register_router("sigmoid_bias_topk")
def _route_sigmoid_bias(self, hidden_states):
    """FP32 logits, top-k of ``logits + e_score_correction_bias`` (lowest-index tie-break), sigmoid weights."""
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


@register_router("sigmoid_bias_group_topk_scaled")
def _route_sigmoid_group(self, hidden_states):
    """FP32 logits, sigmoid scores + bias, optional group top-k selection, renormalised (+1e-20) * scaling factor."""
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


@register_router("sigmoid_score_bias_topk_scaled")
def _route_sigmoid_score_bias_scaled(self, hidden_states):
    """FP32 logits -> score_fn -> top-k of scores + bias -> renormalised (+1e-20) * routed_scaling_factor."""
    x = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(x, self.weight)
    scores = self.score_fn(logits)
    idx = topk_lowest(scores + self.e_score_correction_bias, self.top_k)[1]
    val = scores.gather(1, idx)
    val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, val * self.routed_scaling_factor, idx


@register_router("softmax_topk_renorm_f32")
def _route_softmax_f32(self, hidden_states):
    """Softmax over all experts in fp32, top-k on probs (lowest-index tie-break), renormalised in fp32."""
    x = hidden_states.reshape(-1, self.weight.shape[1])
    logits = F.linear(x, self.weight)
    probs = F.softmax(logits.float(), dim=-1)
    idx = topk_lowest(probs, self.top_k)[1]
    val = probs.gather(-1, idx)
    val = val / val.sum(dim=-1, keepdim=True)
    return logits, val, idx


@torch.no_grad()
def pin_router(mod, routers: dict):
    """Install the pinned router forward after verifying exact parity against ``cls.forward`` on random tokens."""
    cls = type(mod)
    if cls.__name__ not in routers:
        raise TypeError(f"router class {cls.__name__} is not known to the model settings (no unpinned fallback)")
    if routers[cls.__name__] not in ROUTER_FUNCTIONS:
        raise TypeError(f"router class {cls.__name__}: router function {routers[cls.__name__]!r} is not in "
                        f"ROUTER_FUNCTIONS (register with @register_router)")
    route = ROUTER_FUNCTIONS[routers[cls.__name__]]
    key = (cls, routers[cls.__name__], getattr(mod, "norm_topk_prob", None))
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


# ----------------------------------------------------------------------------------------------------------------------
# Module & tensor utilities
# ----------------------------------------------------------------------------------------------------------------------
def _attr(obj, dotted: str):
    """Resolve dotted attribute path ``obj.a.b.c`` (returns None if any step is missing)."""
    for p in dotted.split("."):
        obj = getattr(obj, p, None)
    return obj


def set_module_tensor(mod: nn.Module, name: str, val: torch.Tensor) -> None:
    """Replace a parameter or buffer (including meta-device tensors) directly on ``mod`` with 1x VRAM."""
    sub = mod
    parts = name.split(".")
    for part in parts[:-1]:
        sub = getattr(sub, part)
    leaf = parts[-1]
    if leaf in sub._parameters:
        p_new = nn.Parameter(val, requires_grad=False)
        if getattr(val, "_fitq_ro_mmap", False):
            p_new._fitq_ro_mmap = True
        if getattr(val, "_fitq_shared_expert", False):
            p_new._fitq_shared_expert = True
        sub._parameters[leaf] = p_new
    elif leaf in sub._buffers:
        sub._buffers[leaf] = val
    else:
        raise KeyError(f"{name}: not a parameter or buffer on {type(mod).__name__}")


def refuse_empty_buffers(mod: nn.Module, where: str, filled=()) -> None:
    """Refuse if any module buffer remained uninitialised after meta-device materialisation."""
    bad = [n for n, _ in mod.named_buffers() if n not in filled]
    if bad:
        raise KeyError(f"{where}: module buffers not filled from the checkpoint (uninitialised after to_empty): {bad[:8]}")


class RMSNormFP32(nn.Module):
    """Exact FP32 RMSNorm (manual rsqrt or ``F.rms_norm``)."""

    def __init__(self, dim: int, eps: float = 1e-6, *, use_fused: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.use_fused = bool(use_fused)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused:
            return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class CarryStreamLayout:
    """Named contiguous slice packing / unpacking over carried ``[B, S, W]`` hidden tensors."""

    def __init__(self, widths: dict[str, int]):
        self.widths = dict(widths)
        self.slices: dict[str, slice] = {}
        off = 0
        for name, w in self.widths.items():
            self.slices[name] = slice(off, off + int(w))
            off += int(w)
        self.total_width = off

    def get(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return x[..., self.slices[name]]

    def pack(self, parts: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([parts[name] for name in self.widths], dim=-1)


class ThreadLocalSlot:
    """Thread-local value carrier for passing auxiliary tensors (token ids / app index) into module forwards."""

    def __init__(self):
        self._tls = threading.local()

    def get(self, default=None):
        return getattr(self._tls, "val", default)

    @contextlib.contextmanager
    def bind(self, val):
        prev = getattr(self._tls, "val", None)
        self._tls.val = val
        try:
            yield val
        finally:
            self._tls.val = prev


def _is_prime_64(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(start: int, seen: set[int]) -> int:
    """Smallest prime > ``start`` not already in ``seen``."""
    cand = int(start) + 1
    while not _is_prime_64(cand) or cand in seen:
        cand += 1
    return cand


def precompute_freqs_cis(
    dim: int,
    seqlen: int,
    base: float,
    device,
    *,
    original_seq_len: int = 0,
    factor: float = 1.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> torch.Tensor:
    """Precompute complex polar rotary frequencies (optional YaRN ramp when ``original_seq_len > 0``)."""
    freqs = 1.0 / (float(base) ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / float(dim)))
    if original_seq_len > 0:
        def _corr(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(float(base)))

        low = max(math.floor(_corr(beta_fast)), 0)
        high = min(math.ceil(_corr(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / float(factor) * (1.0 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32, device=device), freqs)
    return torch.polar(torch.ones_like(angles), angles)


def apply_rotary_emb_pairs(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Differentiable consecutive-pair complex rotary embedding."""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    fc = fc.view(1, xc.size(1), xc.size(-1)) if xc.ndim == 3 else fc.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)


def engram_ngram_multipliers(seed: int, max_ngram_size: int, comp_vocab: int) -> np.ndarray:
    """Deterministic odd int64 multipliers for rolling XOR n-gram hashing."""
    bound = max(1, (np.iinfo(np.int64).max // max(1, int(comp_vocab))) // 2)
    rng = np.random.default_rng(int(seed))
    return rng.integers(low=0, high=bound, size=(int(max_ngram_size),), dtype=np.int64) * 2 + 1


def engram_hash_ngrams(
    comp: np.ndarray,
    pad_val: int,
    max_ngram_size: int,
    multipliers: np.ndarray,
    primes: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """Compute ``[B, S, n_cols]`` int64 n-gram hash table row indices via rolling XOR."""
    bsz, seqlen = comp.shape
    pos = np.broadcast_to(np.arange(seqlen, dtype=np.int64)[None, :], (bsz, seqlen))
    toks = [
        np.where(pos < shift, pad_val, np.take_along_axis(comp, np.maximum(pos - shift, 0), axis=1))
        for shift in range(max_ngram_size)
    ]
    prods = np.stack(toks, axis=-1) * multipliers[None, None, :]
    rolling = prods[..., 0]
    hashes = []
    for i in range(1, max_ngram_size):
        rolling = np.bitwise_xor(rolling, prods[..., i])
        hashes.append(np.remainder(rolling[..., None], primes[i - 1][None, None, :]))
    return np.concatenate(hashes, axis=-1) + offsets[None, None, :]


def read_ckpt_rows_f32(ck, name: str, rows: np.ndarray) -> np.ndarray:
    """Read selected 2-D table rows from checkpoint ``ck`` as float32 numpy without loading the full table."""
    bfp = ck.blockfp(name)
    if bfp is not None:
        return bfp.values(rows=rows)
    raw = gather_mapped_rows(ck.memmap(name), rows)
    if ck.dtype(name) == "BF16":
        return torch.from_numpy(raw).view(torch.bfloat16).float().numpy()
    return raw.astype(np.float32, copy=False)


class HostTableCache:
    """Sorted unique-row host-table cache (``np.searchsorted``) with optional ``max_bytes`` frequency eviction."""

    def __init__(self, row_keys_np: np.ndarray, values: torch.Tensor, *, exact: bool = True):
        self.keys = row_keys_np   # sorted 1D int64
        self.values = values      # [M, C] on target device/dtype
        self.exact = bool(exact)

    @classmethod
    def build(
        cls,
        raw_indices: np.ndarray,
        fetch_rows: Callable[[np.ndarray], torch.Tensor],
        *,
        max_bytes: int | None = None,
        row_bytes: int = 1,
    ) -> "HostTableCache":
        flat = np.asarray(raw_indices, dtype=np.int64).reshape(-1)
        if flat.size == 0:
            empty_k = np.empty((0,), dtype=np.int64)
            return cls(empty_k, fetch_rows(empty_k), exact=True)
        uniq, counts = np.unique(flat, return_counts=True)
        exact = True
        if max_bytes is not None and max_bytes > 0 and row_bytes > 0:
            cap = max(1, int(max_bytes) // int(row_bytes))
            if uniq.size > cap:
                top_idx = np.argpartition(-counts, cap - 1)[:cap]
                uniq = np.sort(uniq[top_idx])
                exact = False
        return cls(uniq, fetch_rows(uniq), exact=exact)

    def lookup(self, indices: np.ndarray, fetch_miss: Callable[[np.ndarray], torch.Tensor] | None = None) -> torch.Tensor:
        flat = np.asarray(indices, dtype=np.int64).reshape(-1)
        if flat.size == 0:
            return self.values[:0].reshape(*indices.shape, self.values.shape[-1])
        pos = np.searchsorted(self.keys, flat)
        in_bounds = pos < self.keys.size
        safe_pos = np.where(in_bounds, pos, 0)
        hit = in_bounds & (self.keys[safe_pos] == flat)
        if bool(hit.all()):
            idx_t = torch.from_numpy(safe_pos.astype(np.int64)).to(self.values.device)
            return self.values.index_select(0, idx_t).reshape(*indices.shape, self.values.shape[-1])
        if fetch_miss is None:
            raise KeyError(
                f"{int((~hit).sum())} rows missing from preloaded ple_cache "
                "(HostTableCache miss with no fetch_miss handler)"
            )
        out = torch.empty((flat.size, self.values.shape[-1]), dtype=self.values.dtype, device=self.values.device)
        if bool(hit.any()):
            hit_i = np.nonzero(hit)[0]
            out[torch.from_numpy(hit_i).to(self.values.device)] = self.values.index_select(
                0, torch.from_numpy(safe_pos[hit_i].astype(np.int64)).to(self.values.device)
            )
        miss_i = np.nonzero(~hit)[0]
        miss_vals = fetch_miss(flat[miss_i]).to(self.values.device, self.values.dtype)
        out[torch.from_numpy(miss_i).to(self.values.device)] = miss_vals
        return out.reshape(*indices.shape, self.values.shape[-1])


# ----------------------------------------------------------------------------------------------------------------------
# Grouped expert dispatch & CPU-offload chunk streaming
# ----------------------------------------------------------------------------------------------------------------------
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


def apply_expert_gate(ex, gu: torch.Tensor, *, gated: bool | None = None) -> torch.Tensor:
    """Canonical expert activation gate (delegates to ``ex._apply_gate`` when present, else gated/ungated ``act_fn``)."""
    if hasattr(ex, "_apply_gate"):
        return ex._apply_gate(gu)
    is_gated = getattr(ex, "_experts_gated", True) if gated is None else bool(gated)
    if not is_gated:
        return ex.act_fn(gu)
    g, u = gu.chunk(2, dim=-1)
    return ex.act_fn(g) * u


_apply_expert_gate = apply_expert_gate


def _is_standard_swiglu_experts(ex, post_expert_fn) -> bool:
    return (
        post_expert_fn is None
        and not hasattr(ex, "_apply_gate")
        and getattr(ex, "_experts_gated", True)
        and getattr(ex, "act_fn", None) in (F.silu, torch.nn.functional.silu)
    )


def _can_use_grouped_mm_autograd(ex, hidden_states: torch.Tensor, *, post_expert_fn=None) -> bool:
    return (
        hidden_states.is_cuda and not getattr(torch.version, "hip", None)
        and hidden_states.dtype == torch.bfloat16
        and ex.gate_up_proj.dtype == hidden_states.dtype and ex.down_proj.dtype == hidden_states.dtype
        and not getattr(ex, "_force_loop", False) and hasattr(F, "grouped_mm")
        and post_expert_fn is None and not hasattr(ex, "post_expert_norm")
        and hidden_states.shape[-1] % 8 == 0 and ex.gate_up_proj.shape[1] % 8 == 0
        and ex.down_proj.shape[1] % 8 == 0 and ex.down_proj.shape[2] % 8 == 0
    )


def _sum_expert_rows(rows, order, indices):
    """Reduce expert-major rows in ascending expert order, including repeated routes."""
    from fitq.convert.hout_fast import ScatterSeqSum

    # Invert the permutation once. Each position is unique, so no atomic
    # additions or cross-token writes are needed, even for duplicate experts.
    inverse = torch.empty_like(order)
    inverse.index_copy_(0, order, torch.arange(order.numel(), device=order.device))
    pos = inverse.view_as(indices).gather(1, indices.argsort(dim=1, stable=True))
    return ScatterSeqSum.apply(rows, pos, order // indices.shape[1], rows.dtype)


class _OffloadedLoopExpertsFn(torch.autograd.Function):
    """Differentiable chunk-streamed expert forward/backward (never retains expert weight chunks on GPU)."""

    @staticmethod
    def forward(ctx, hidden_states, top_k_index, top_k_weights, ex, chunk_size: int,
                accum_dtype: torch.dtype | None, post_expert_fn):
        dev = hidden_states.device
        E = int(ex.num_experts)
        T, K = top_k_index.shape
        if T == 0 or top_k_index.numel() == 0:
            ctx.empty = True
            return torch.zeros_like(hidden_states)
        ctx.empty = False
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts_t = torch.bincount(flat, minlength=E)[:E]
        counts = counts_t.tolist()
        offs_all = [0] * (E + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs_all[e + 1] = acc
        tok = order // K
        wts = top_k_weights.reshape(-1)[order]
        out_dtype = accum_dtype if accum_dtype is not None else hidden_states.dtype
        use_gmm = _can_use_grouped_mm_autograd(ex, hidden_states, post_expert_fn=post_expert_fn)
        with torch.no_grad():
            if use_gmm:
                buf = torch.zeros((T * K, hidden_states.shape[-1]), dtype=torch.float32, device=dev)
                for c0 in range(0, E, chunk_size):
                    c1 = min(E, c0 + chunk_size)
                    s0, s1 = offs_all[c0], offs_all[c1]
                    if s0 == s1:
                        continue
                    gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
                    dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
                    offs_c = torch.cumsum(counts_t[c0:c1], 0).to(torch.int32)
                    x_c = hidden_states.index_select(0, tok[s0:s1])
                    gu_out = F.grouped_mm(x_c, gu_c.transpose(-2, -1), offs=offs_c)
                    h_c = apply_expert_gate(ex, gu_out)
                    y_c = F.grouped_mm(h_c, dn_c.transpose(-2, -1), offs=offs_c).float() * wts[s0:s1, None].float()
                    buf.index_copy_(0, order[s0:s1], y_c)
                    del gu_c, dn_c, offs_c, x_c, gu_out, h_c, y_c
                out = buf.view(T, K, hidden_states.shape[-1]).sum(dim=1).to(out_dtype)
            else:
                rows = hidden_states.new_zeros((T * K, hidden_states.shape[-1]), dtype=out_dtype)
                for c0 in range(0, E, chunk_size):
                    c1 = min(E, c0 + chunk_size)
                    if offs_all[c0] == offs_all[c1]:
                        continue
                    gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
                    dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
                    for e in range(c0, c1):
                        s0, s1 = offs_all[e], offs_all[e + 1]
                        if s0 == s1:
                            continue
                        t = tok[s0:s1]
                        h = apply_expert_gate(ex, F.linear(hidden_states[t], gu_c[e - c0]))
                        y = F.linear(h, dn_c[e - c0])
                        if post_expert_fn is not None:
                            y = post_expert_fn(y, e)
                            rows[s0:s1] = y.float() * wts[s0:s1].float()[:, None]
                        else:
                            y = y * wts[s0:s1, None]
                            rows[s0:s1] = y
                    del gu_c, dn_c
                out = _sum_expert_rows(rows, order, top_k_index)
        ctx.ex = ex
        ctx.chunk_size = chunk_size
        ctx.accum_dtype = accum_dtype
        ctx.post_expert_fn = post_expert_fn
        ctx.offs_all = offs_all
        ctx.use_gmm = use_gmm
        ctx.save_for_backward(hidden_states, top_k_index, top_k_weights, order, counts_t)
        return out.to(hidden_states.dtype) if out_dtype != hidden_states.dtype else out

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.empty:
            gx = torch.zeros_like(grad_output) if ctx.needs_input_grad[0] else None
            return gx, None, None, None, None, None, None
        hidden_states, top_k_index, top_k_weights, order, counts_t = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[2]
        if not (need_x or need_w):
            return None, None, None, None, None, None, None
        ex = ctx.ex
        chunk_size = ctx.chunk_size
        accum_dtype = ctx.accum_dtype
        post_expert_fn = ctx.post_expert_fn
        offs_all = ctx.offs_all
        dev = hidden_states.device
        E = int(ex.num_experts)
        T, K = top_k_index.shape
        tok = order // K
        wts = top_k_weights.reshape(-1)[order]
        grad_out = grad_output.to(accum_dtype) if accum_dtype is not None else grad_output
        gw_sorted = torch.zeros_like(wts) if need_w else None
        is_swiglu = _is_standard_swiglu_experts(ex, post_expert_fn)
        if ctx.use_gmm:
            gx_buf = torch.zeros((T * K, hidden_states.shape[-1]), dtype=torch.float32, device=dev) if need_x else None
            with torch.no_grad():
                for c0 in reversed(range(0, E, chunk_size)):
                    c1 = min(E, c0 + chunk_size)
                    s0, s1 = offs_all[c0], offs_all[c1]
                    if s0 == s1:
                        continue
                    gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
                    dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
                    offs_c = torch.cumsum(counts_t[c0:c1], 0).to(torch.int32)
                    tok_c = tok[s0:s1]
                    x_c = hidden_states.index_select(0, tok_c)
                    gy_c = grad_out.index_select(0, tok_c)
                    w_c = wts[s0:s1]
                    gu_out = F.grouped_mm(x_c, gu_c.transpose(-2, -1), offs=offs_c)
                    if need_w:
                        h_c = apply_expert_gate(ex, gu_out)
                        y_c = F.grouped_mm(h_c, dn_c.transpose(-2, -1), offs=offs_c)
                        gw_sorted[s0:s1] = (gy_c.float() * y_c.float()).sum(dim=-1).to(gw_sorted.dtype)
                        del h_c, y_c
                    if need_x:
                        gy_w = (gy_c.float() * w_c.float()[:, None]).to(dn_c.dtype)
                        dh = F.grouped_mm(gy_w, dn_c, offs=offs_c)
                        if is_swiglu:
                            g, u = gu_out.chunk(2, dim=-1)
                            gf = g.float()
                            sg = torch.sigmoid(gf)
                            silu_g = (gf * sg).to(g.dtype)
                            dgu = torch.cat(((dh.float() * u.float() * (sg * (1.0 + gf * (1.0 - sg)))).to(g.dtype), dh * silu_g), dim=-1)
                        else:
                            with torch.enable_grad():
                                gu_req = gu_out.detach().requires_grad_(True)
                                (dgu,) = torch.autograd.grad(apply_expert_gate(ex, gu_req), gu_req, dh)
                        dx_c = F.grouped_mm(dgu, gu_c, offs=offs_c)
                        gx_buf.index_copy_(0, order[s0:s1], dx_c.float())
                        del gy_w, dh, dgu, dx_c
                    del gu_c, dn_c, offs_c, tok_c, x_c, gy_c, w_c, gu_out
            grad_x = gx_buf.view(T, K, hidden_states.shape[-1]).sum(dim=1).to(hidden_states.dtype) if need_x else None
        elif is_swiglu:
            gx_buf = torch.zeros((T * K, hidden_states.shape[-1]), dtype=torch.float32, device=dev) if need_x else None
            with torch.no_grad():
                for c0 in reversed(range(0, E, chunk_size)):
                    c1 = min(E, c0 + chunk_size)
                    if offs_all[c0] == offs_all[c1]:
                        continue
                    gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
                    dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
                    for e in range(c1 - 1, c0 - 1, -1):
                        s0, s1 = offs_all[e], offs_all[e + 1]
                        if s0 == s1:
                            continue
                        t = tok[s0:s1]
                        x_e = hidden_states[t]
                        w_e = wts[s0:s1]
                        gy_e = grad_out[t]
                        gu_w, dn_w = gu_c[e - c0], dn_c[e - c0]
                        g, u = F.linear(x_e, gu_w).chunk(2, dim=-1)
                        gf = g.float()
                        sg = torch.sigmoid(gf)
                        silu_g = (gf * sg).to(g.dtype)
                        if need_w:
                            y_e = F.linear(silu_g * u, dn_w)
                            gw_sorted[s0:s1] = (gy_e.float() * y_e.float()).sum(dim=-1).to(gw_sorted.dtype)
                        if need_x:
                            gy_w = (gy_e * w_e[:, None]).to(dn_w.dtype)
                            dh = F.linear(gy_w, dn_w.t())
                            du = dh * silu_g
                            dg = (dh.float() * u.float() * (sg * (1.0 + gf * (1.0 - sg)))).to(g.dtype)
                            dx_e = F.linear(torch.cat((dg, du), dim=-1), gu_w.t())
                            gx_buf.index_copy_(0, order[s0:s1], dx_e.float())
                    del gu_c, dn_c
            grad_x = gx_buf.view(T, K, hidden_states.shape[-1]).sum(dim=1).to(hidden_states.dtype) if need_x else None
        else:
            grad_x = torch.zeros_like(hidden_states) if need_x else None
            for c0 in reversed(range(0, E, chunk_size)):
                c1 = min(E, c0 + chunk_size)
                if offs_all[c0] == offs_all[c1]:
                    continue
                gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
                dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
                for e in range(c1 - 1, c0 - 1, -1):
                    s0, s1 = offs_all[e], offs_all[e + 1]
                    if s0 == s1:
                        continue
                    t = tok[s0:s1]
                    x_e = hidden_states[t].detach().requires_grad_(need_x)
                    w_e = wts[s0:s1].detach().requires_grad_(need_w)
                    gy_e = grad_out[t]
                    with torch.enable_grad():
                        h = apply_expert_gate(ex, F.linear(x_e, gu_c[e - c0]))
                        y = F.linear(h, dn_c[e - c0])
                        if post_expert_fn is not None:
                            y = post_expert_fn(y, e)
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
        return grad_x, None, grad_w, None, None, None, None


def _can_use_grouped_mm(ex, hidden_states: torch.Tensor, *, post_expert_fn=None, allow_grad: bool = False) -> bool:
    grad_on = torch.is_grad_enabled()
    dtypes = (torch.bfloat16,) if grad_on else (torch.bfloat16, torch.float16)
    return (
        hidden_states.is_cuda and not getattr(torch.version, "hip", None)
        and hidden_states.dtype in dtypes
        and ex.gate_up_proj.dtype == hidden_states.dtype and ex.down_proj.dtype == hidden_states.dtype
        and (allow_grad or not grad_on) and not getattr(ex, "_force_loop", False)
        and hasattr(F, "grouped_mm") and post_expert_fn is None and not hasattr(ex, "post_expert_norm")
        and hidden_states.shape[-1] % 8 == 0 and ex.gate_up_proj.shape[1] % 8 == 0
        and ex.down_proj.shape[1] % 8 == 0 and ex.down_proj.shape[2] % 8 == 0
    )


class _DetTokenGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tok: torch.Tensor, order: torch.Tensor, T: int, K: int) -> torch.Tensor:
        ctx.save_for_backward(order)
        ctx.tk = (T, K)
        return x.index_select(0, tok)

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        (order,) = ctx.saved_tensors
        T, K = ctx.tk
        buf = torch.empty_like(g)
        buf.index_copy_(0, order, g)
        return buf.view(T, K, g.shape[-1]).sum(dim=1, dtype=torch.float32).to(g.dtype), None, None, None, None


def _grouped_mm_eval_or_torch(
    ex,
    x: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    counts_t: torch.Tensor,
    offs: torch.Tensor,
    *,
    counts_list: list[int] | None = None,
    tap_hook=None,
    tap_args=None,
) -> torch.Tensor:
    """Run ``gate_up -> gate -> down`` grouped GEMMs using 1-launch Triton on non-SM90/100 CUDA inference,
    else PyTorch ``F.grouped_mm``."""
    from fitq.convert.runtime.grouped_gemm_triton import (
        build_grouped_gemm_tiles,
        choose_grouped_gemm_bm,
        grouped_hilo_mm,
        prefer_triton_plain_grouped_mm,
    )

    if not torch.is_grad_enabled() and prefer_triton_plain_grouped_mm(x.device):
        if counts_list is not None:
            active_e = sum(1 for c in counts_list if c > 0)
        else:
            active_e = int((counts_t > 0).sum().item())
        bm = choose_grouped_gemm_bm(int(x.shape[0]), active_e)
        tiles = build_grouped_gemm_tiles(counts_t, offs, bm, counts_list=counts_list)
        gu = grouped_hilo_mm(x, None, w_gu, None, tiles, bm=bm, out_dtype=x.dtype)
        h = apply_expert_gate(ex, gu)
        del gu
        if tap_hook is not None and tap_args is not None:
            tap_hook(*tap_args, x, h)
        return grouped_hilo_mm(h, None, w_dn, None, tiles, bm=bm, out_dtype=h.dtype)

    gu = F.grouped_mm(x, w_gu.transpose(-2, -1), offs=offs)
    h = apply_expert_gate(ex, gu)
    del gu
    if tap_hook is not None and tap_args is not None:
        tap_hook(*tap_args, x, h)
    return F.grouped_mm(h, w_dn.transpose(-2, -1), offs=offs)


def _deterministic_scatter_sum(y: torch.Tensor, order: torch.Tensor, T: int, K: int, D: int) -> torch.Tensor:
    """Deterministically scatter expert outputs to ``[T, K, D]`` and sum in fixed slot order (no ``atomicAdd``)."""
    src = y.float() if (torch.is_grad_enabled() and y.dtype != torch.float32) else y
    buf = torch.empty((T * K, D), dtype=src.dtype, device=y.device)
    buf.index_copy_(0, order, src)
    return buf.view(T, K, D).sum(dim=1, dtype=torch.float32)


def offloaded_experts_forward(
    ex, hidden_states, top_k_index, top_k_weights,
    *, variant: str = "auto", accum_dtype: torch.dtype | None = None, post_expert_fn=None,
):
    """Stream CPU-resident routed experts onto ``hidden_states.device`` in bounded chunks ``[c0:c1]``."""
    T, K = top_k_index.shape
    if T == 0 or top_k_index.numel() == 0:
        return torch.zeros_like(hidden_states)
    E = int(ex.num_experts)
    chunk_size = _offload_chunk_size(ex, E)
    dev = hidden_states.device
    if post_expert_fn is None and hasattr(ex, "post_expert_norm"):
        post_expert_fn = ex.post_expert_norm
    if accum_dtype is None and (variant in ("f32", "post_norm_f32") or post_expert_fn is not None):
        accum_dtype = torch.float32

    no_req_grad = not (hidden_states.requires_grad or top_k_weights.requires_grad)
    if variant in ("auto", "f32") and accum_dtype in (None, torch.float32) and _can_use_grouped_mm(ex, hidden_states, post_expert_fn=post_expert_fn, allow_grad=no_req_grad):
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
        buf = torch.zeros((T * K, hidden_states.shape[-1]), dtype=torch.float32, device=dev)
        for c0 in range(0, E, chunk_size):
            c1 = min(E, c0 + chunk_size)
            s0, s1 = offs_all[c0], offs_all[c1]
            if s0 == s1:
                continue
            gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
            dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
            offs_c = torch.cumsum(counts_t[c0:c1], 0).to(torch.int32)
            tok_c = tok[s0:s1]
            x_c = hidden_states.index_select(0, tok_c)
            y_c = _grouped_mm_eval_or_torch(
                ex, x_c, gu_c, dn_c, counts_t[c0:c1], offs_c, counts_list=counts[c0:c1],
            ) * wts[s0:s1, None]
            buf.index_copy_(0, order[s0:s1], y_c.float())
            del gu_c, dn_c, offs_c, x_c, y_c
        out = buf.view(T, K, hidden_states.shape[-1]).sum(dim=1)
        return out.to(hidden_states.dtype)

    if torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad):
        return _OffloadedLoopExpertsFn.apply(
            hidden_states, top_k_index, top_k_weights, ex, chunk_size, accum_dtype, post_expert_fn
        )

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
    out_dtype = accum_dtype if accum_dtype is not None else hidden_states.dtype
    rows = hidden_states.new_zeros((T * K, hidden_states.shape[-1]), dtype=out_dtype)
    for c0 in range(0, E, chunk_size):
        c1 = min(E, c0 + chunk_size)
        if offs_all[c0] == offs_all[c1]:
            continue
        gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
        dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
        for e in range(c0, c1):
            s0, s1 = offs_all[e], offs_all[e + 1]
            if s0 == s1:
                continue
            t = tok[s0:s1]
            h = apply_expert_gate(ex, F.linear(hidden_states[t], gu_c[e - c0]))
            y = F.linear(h, dn_c[e - c0])
            if post_expert_fn is not None:
                y = post_expert_fn(y, e)
                rows[s0:s1] = y.float() * wts[s0:s1].float()[:, None]
            else:
                y = y * wts[s0:s1, None]
                rows[s0:s1] = y
        del gu_c, dn_c
    out = _sum_expert_rows(rows, order, top_k_index)
    return out.to(hidden_states.dtype) if out_dtype != hidden_states.dtype else out


def dispatch_grouped_experts(
    ex, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor,
    *, accum_dtype: torch.dtype | None = None, post_expert_fn=None,
) -> torch.Tensor:
    """Unified routed-expert dispatch supporting CUDA ``F.grouped_mm``, FP32 accumulation, post-norm, and CPU offload."""
    if (
        ex.gate_up_proj.device != hidden_states.device
        or ex.down_proj.device != hidden_states.device
        or getattr(ex, "_offload_experts", False)
    ):
        variant = "post_norm_f32" if post_expert_fn is not None else ("f32" if accum_dtype == torch.float32 else "auto")
        return offloaded_experts_forward(
            ex, hidden_states, top_k_index, top_k_weights,
            variant=variant, accum_dtype=accum_dtype, post_expert_fn=post_expert_fn,
        )
    T, K = top_k_index.shape
    if T == 0 or top_k_index.numel() == 0:
        return torch.zeros_like(hidden_states)
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    tok = order // K
    wts = top_k_weights.reshape(-1)[order]
    if (
        accum_dtype in (None, torch.float32)
        and ex.gate_up_proj.is_cuda and ex.down_proj.is_cuda
        and _can_use_grouped_mm(ex, hidden_states, post_expert_fn=post_expert_fn, allow_grad=True)
    ):
        counts_t = torch.bincount(flat, minlength=ex.num_experts)[: ex.num_experts]
        offs = torch.cumsum(counts_t, 0).to(torch.int32)
        x = _DetTokenGatherFn.apply(hidden_states, tok, order, T, K) if torch.is_grad_enabled() else hidden_states.index_select(0, tok)
        tap_hook = getattr(ex, "_fitq_online_tap_hook", None)
        if tap_hook is not None:
            y_raw = _grouped_mm_eval_or_torch(
                ex, x, ex.gate_up_proj, ex.down_proj, counts_t, offs,
                tap_hook=(lambda hs_, tok_, wts_, ct_, of_, x_, h_: tap_hook(hs_, x_, h_, tok_, wts_, ct_, of_)),
                tap_args=(hidden_states, tok, wts, counts_t, offs),
            )
        else:
            y_raw = _grouped_mm_eval_or_torch(ex, x, ex.gate_up_proj, ex.down_proj, counts_t, offs)
        y = (y_raw.float() * wts[:, None].float()) if torch.is_grad_enabled() else (y_raw * wts[:, None])
        out = _deterministic_scatter_sum(y, order, T, K, hidden_states.shape[-1])
        return out.to(hidden_states.dtype)
    counts = torch.bincount(flat, minlength=ex.num_experts).tolist()
    out_dtype = accum_dtype if accum_dtype is not None else hidden_states.dtype
    # Write directly into expert-major storage during capture. With
    # autograd, concatenate once to avoid a chain of slice-copy backwards.
    rows = [] if torch.is_grad_enabled() else hidden_states.new_empty((T * K, hidden_states.shape[-1]), dtype=out_dtype)
    a0 = 0
    for e, c in enumerate(counts[: ex.num_experts]):
        if not c:
            continue
        t = tok[a0 : a0 + c]
        gu = F.linear(hidden_states[t], expert_to_device(ex.gate_up_proj[e], hidden_states.device))
        h = apply_expert_gate(ex, gu)
        y = F.linear(h, expert_to_device(ex.down_proj[e], h.device))
        if post_expert_fn is not None:
            y = post_expert_fn(y, e)
            y = y.float() * wts[a0 : a0 + c].float()[:, None]
        else:
            y = y * wts[a0 : a0 + c, None]
        if isinstance(rows, list):
            rows.append(y.to(out_dtype))
        else:
            rows[a0:a0 + c] = y
        a0 += c
    out = _sum_expert_rows(torch.cat(rows) if isinstance(rows, list) else rows, order, top_k_index)
    return out.to(hidden_states.dtype) if out_dtype != hidden_states.dtype else out


def grouped_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Standard fused-experts forward bound to routed expert modules."""
    return dispatch_grouped_experts(self, hidden_states, top_k_index, top_k_weights)


def offloaded_experts_batch_forward(
    ex,
    calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    dev: torch.device | str,
    variant: str = "auto",
    accum_dtype: torch.dtype | None = None,
    post_expert_fn=None,
) -> list[torch.Tensor]:
    """Run ``M`` independent routed-expert calls with ONE PCIe sweep over CPU-offloaded expert chunks.

    Each call ``(hidden_states_cpu, top_k_index_cpu, top_k_weights_cpu)`` preserves exact per-call
    token shapes and routing (zero cross-row padding or mixing) while streaming each chunk
    ``[c0:c1]`` of ``gate_up_proj`` / ``down_proj`` over PCIe once per super-batch instead of ``M`` times.
    """
    if not calls:
        return []
    target_dev = torch.device(dev)
    E = int(ex.num_experts)
    chunk_size = _offload_chunk_size(ex, E)
    if post_expert_fn is None and hasattr(ex, "post_expert_norm"):
        post_expert_fn = ex.post_expert_norm
    if accum_dtype is None and (variant in ("f32", "post_norm_f32") or post_expert_fn is not None):
        accum_dtype = torch.float32

    sample_h = calls[0][0]
    use_gmm = bool(
        variant in ("auto", "f32")
        and accum_dtype in (None, torch.float32)
        and target_dev.type == "cuda"
        and _can_use_grouped_mm(ex, sample_h.to(target_dev, non_blocking=False)[:1], post_expert_fn=post_expert_fn)
    )

    prepared: list[dict[str, Any] | None] = []
    outs: list[torch.Tensor | None] = [None] * len(calls)
    for r_i, (h_cpu, idx_cpu, wts_cpu) in enumerate(calls):
        T, K = int(idx_cpu.shape[0]), int(idx_cpu.shape[1])
        if T == 0 or idx_cpu.numel() == 0:
            outs[r_i] = torch.zeros_like(h_cpu)
            prepared.append(None)
            continue
        h_d = h_cpu.to(target_dev, non_blocking=True)
        idx_d = idx_cpu.to(target_dev, non_blocking=True)
        wts_d = wts_cpu.to(target_dev, non_blocking=True)
        flat = idx_d.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts_t = torch.bincount(flat, minlength=E)[:E]
        counts = counts_t.tolist()
        offs_all = [0] * (E + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs_all[e + 1] = acc
        tok = order // K
        wts = wts_d.reshape(-1)[order]
        out_dt = torch.float32 if use_gmm else (accum_dtype if accum_dtype is not None else h_d.dtype)
        prepared.append({
            "h": h_d,
            "order": order,
            "counts_t": counts_t,
            "counts": counts,
            "offs_all": offs_all,
            "tok": tok,
            "wts": wts,
            "K": K,
            "out": h_d.new_zeros((T * K, h_d.shape[-1]), dtype=out_dt),
            "indices": idx_d,
            "h_dt": h_d.dtype,
        })

    for c0 in range(0, E, chunk_size):
        c1 = min(E, c0 + chunk_size)
        if not any(p is not None and p["offs_all"][c0] != p["offs_all"][c1] for p in prepared):
            continue
        gu_c = expert_to_device(ex.gate_up_proj[c0:c1], target_dev, non_blocking=True)
        dn_c = expert_to_device(ex.down_proj[c0:c1], target_dev, non_blocking=True)
        for p in prepared:
            if p is None:
                continue
            offs_all = p["offs_all"]
            s0_c, s1_c = offs_all[c0], offs_all[c1]
            if s0_c == s1_c:
                continue
            if use_gmm:
                offs_c = torch.cumsum(p["counts_t"][c0:c1], 0).to(torch.int32)
                tok_c = p["tok"][s0_c:s1_c]
                x_c = p["h"].index_select(0, tok_c)
                y_raw_c = _grouped_mm_eval_or_torch(
                    ex, x_c, gu_c, dn_c, p["counts_t"][c0:c1], offs_c, counts_list=p["counts"][c0:c1],
                )
                y_c = (y_raw_c * p["wts"][s0_c:s1_c, None]).float()
                p["out"].index_copy_(0, p["order"][s0_c:s1_c], y_c)
                del offs_c, tok_c, x_c, y_raw_c, y_c
            else:
                out_r = p["out"]
                h_r = p["h"]
                tok_r = p["tok"]
                wts_r = p["wts"]
                for e in range(c0, c1):
                    s0, s1 = offs_all[e], offs_all[e + 1]
                    if s0 == s1:
                        continue
                    t = tok_r[s0:s1]
                    h_e = apply_expert_gate(ex, F.linear(h_r[t], gu_c[e - c0]))
                    y_e = F.linear(h_e, dn_c[e - c0])
                    if post_expert_fn is not None:
                        y_e = post_expert_fn(y_e, e)
                        out_r[s0:s1] = y_e.float() * wts_r[s0:s1].float()[:, None]
                    else:
                        out_r[s0:s1] = y_e * wts_r[s0:s1, None]
        del gu_c, dn_c

    for r_i, p in enumerate(prepared):
        if p is not None:
            o = (p["out"].view(len(p["h"]), p["K"], -1).sum(dim=1) if use_gmm else
                 _sum_expert_rows(p["out"], p["order"], p["indices"]))
            if o.dtype != p["h_dt"]:
                o = o.to(p["h_dt"])
            outs[r_i] = o.cpu()
            p.clear()
    return [o for o in outs if o is not None]


# ----------------------------------------------------------------------------------------------------------------------
# Layer tensor I/O, declarative checkpoint transforms, and meta-device materialisation
# ----------------------------------------------------------------------------------------------------------------------
def read_layer_tensors(ck, prefix: str, names: list[str], pool=None, *, mmap_names=None) -> dict:
    """Read layer tensors from ``ck``, staging block-scaled FP4/FP8 weights compactly as ``PackedBlockFP``.
    Plain tensors whose checkpoint name is in ``mmap_names`` are returned as read-only mmap views."""
    from fitq.format.blockfp_gpu import PackedBlockFP, is_packed_blockfp_source

    plain_names, blk_items = [], []
    for k in names:
        bfp = ck.blockfp(k)
        if bfp is not None and is_packed_blockfp_source(bfp):
            blk_items.append((k, bfp))
        else:
            plain_names.append(k)
    mm_set = {k for k in plain_names if k in mmap_names} if mmap_names else set()
    copy_names = [k for k in plain_names if k not in mm_set]
    if mm_set and hasattr(ck, "mark_mmapped"):
        ck.mark_mmapped(mm_set)
    got_plain = (
        dict(zip(copy_names, ck.get_many(copy_names, pool)))
        if (copy_names and pool is not None)
        else {k: ck.get(k) for k in copy_names}
    )
    if mm_set:
        got_plain.update({k: ck.mmap_tensor(k) for k in mm_set})
    if blk_items:
        if pool is not None and len(blk_items) > 1:
            got_blk = {k: pk for (k, _), pk in zip(blk_items, pool.map(lambda it: PackedBlockFP.from_block_source(it[1]), blk_items))}
        else:
            got_blk = {k: PackedBlockFP.from_block_source(bfp) for k, bfp in blk_items}
    else:
        got_blk = {}
    return {k[len(prefix) :]: (got_blk[k] if k in got_blk else got_plain[k]) for k in names}


def stack_per_expert_tensors(
    raw: dict,
    ex_mod: str,
    layer_idx: int,
    *,
    proj_map: dict[str, str] | None = None,
) -> None:
    """Stack per-expert checkpoint tensors ``<ex_mod>.<e>.(gate_proj|up_proj|down_proj|w1|w2|w3).weight`` in place."""
    from fitq.format.blockfp_gpu import PackedBlockFP, materialize_tensor

    pmap = proj_map or {"gate_proj": "gate", "up_proj": "up", "down_proj": "down", "w1": "gate", "w3": "up", "w2": "down"}
    projs_alt = "|".join(re.escape(k) for k in pmap)
    rx = re.compile("^" + re.escape(ex_mod) + rf"\.(\d+)\.({projs_alt})\.weight$")
    parts: dict[str, dict[int, Any]] = {}
    for k in [k for k in raw if rx.match(k)]:
        m = rx.match(k)
        parts.setdefault(pmap[m.group(2)], {})[int(m.group(1))] = raw.pop(k)
    if not parts:
        return
    if "down" not in parts or "gate" not in parts or "up" not in parts:
        raise KeyError(f"layer {layer_idx}: experts of {ex_mod} missing gate/up/down projections (got {sorted(parts)})")
    E = len(parts["down"])
    if any(sorted(p) != list(range(E)) for p in parts.values()):
        raise KeyError(f"layer {layer_idx}: experts of {ex_mod} are not 0..{E - 1} in every kind")
    gates = [parts["gate"][e] for e in range(E)]
    ups = [parts["up"][e] for e in range(E)]
    downs = [parts["down"][e] for e in range(E)]
    if all(isinstance(x, PackedBlockFP) for x in gates) and all(isinstance(x, PackedBlockFP) for x in ups):
        raw[ex_mod + ".gate_up_proj"] = PackedBlockFP.concat_rows(
            PackedBlockFP.stack_experts(gates),
            PackedBlockFP.stack_experts(ups),
        )
    else:
        raw[ex_mod + ".gate_up_proj"] = torch.stack([
            torch.cat([
                materialize_tensor(gates[e], "cpu", torch.float32) if isinstance(gates[e], PackedBlockFP) else gates[e],
                materialize_tensor(ups[e], "cpu", torch.float32) if isinstance(ups[e], PackedBlockFP) else ups[e],
            ], 0)
            for e in range(E)
        ])
    if all(isinstance(x, PackedBlockFP) for x in downs):
        raw[ex_mod + ".down_proj"] = PackedBlockFP.stack_experts(downs)
    else:
        raw[ex_mod + ".down_proj"] = torch.stack([
            materialize_tensor(downs[e], "cpu", torch.float32) if isinstance(downs[e], PackedBlockFP) else downs[e]
            for e in range(E)
        ])


def apply_checkpoint_transforms(
    raw: dict,
    st,
    layer_idx: int,
    *,
    preserve_mmap_names: set[str] | frozenset[str] = frozenset(),
) -> dict:
    """Apply declarative checkpoint_renames, checkpoint_transposes, gate_up_rows, per-expert stacking, and concat."""
    from fitq.format.blockfp_gpu import PackedBlockFP, materialize_tensor

    for a, b in (st.arch.get("checkpoint_renames") or {}).items():
        raw = {k.replace(a, b): t for k, t in raw.items()}

    # Declarative checkpoint transposes (supports both dense tensors and PackedBlockFP).
    # Under --expert-source mmap, preserve_mmap_names keeps non-contiguous transposed views
    # of checkpoint mmap pages instead of calling .contiguous() (which would materialize
    # private copies in host RAM and defeat shared page-cache mmap).
    caps = getattr(st, "caps", None)
    for tx_match, tx_when in (caps.checkpoint_transposes if caps is not None else ()):
        if tx_match not in raw:
            continue
        t = raw[tx_match]
        is_bfp = isinstance(t, PackedBlockFP)
        if tx_when == "non_blockfp" and is_bfp:
            continue
        if is_bfp:
            raw[tx_match] = t.with_transpose()
        elif torch.is_tensor(t) and t.dim() >= 2:
            if tx_match in preserve_mmap_names:
                out_t = t.transpose(-2, -1)
                if getattr(t, "_fitq_ro_mmap", False):
                    out_t._fitq_ro_mmap = True
                raw[tx_match] = out_t
            else:
                raw[tx_match] = t.transpose(-2, -1).contiguous()

    ex = st.arch.get("experts") or {}
    ex_mod = ex.get("module")
    if ex_mod:
        gk = ex_mod + ".gate_up_proj"
        if ex.get("gate_up_rows", "stacked") != "stacked" and gk in raw:
            from fitq.format.blockfp import gate_up_order
            order = gate_up_order(raw[gk].shape[1], ex["gate_up_rows"])
            if isinstance(raw[gk], PackedBlockFP):
                raw[gk] = raw[gk].with_row_order(order)
            else:
                raw[gk] = raw[gk][:, torch.from_numpy(order)].contiguous()
        if ex.get("layout") == "per_expert_checkpoint":
            stack_per_expert_tensors(raw, ex_mod, layer_idx)

    for dst, srcs in (st.arch.get("checkpoint_concat") or {}).items():
        got = [raw.pop(s) for s in srcs if s in raw]
        if got and len(got) != len(srcs):
            raise KeyError(f"layer {layer_idx}: {dst} is the concatenation of {srcs}; checkpoint has {len(got)} of them")
        if got:
            got_t = [materialize_tensor(x, "cpu", torch.float32) if isinstance(x, PackedBlockFP) else x for x in got]
            raw[dst] = torch.cat(got_t, 0)
    return raw


def fill_module(
    arch,
    mod: nn.Module,
    raw: dict,
    where: str,
    *,
    expert_prefix: str = "",
    extra_fp32: frozenset[str] = frozenset(),
    optional_zeros: tuple[str, ...] = (),
    plan_offload: bool = True,
    pre_filled: set[str] | None = None,
    offload_override: tuple[set[str], int | None] | None = None,
    layer_tag: str | None = None,
) -> tuple[nn.Module, set[str], int | None]:
    """Materialise meta-device module ``mod`` from ``raw`` with FP32 preservation, shape checks, and optional expert offload."""
    from fitq.convert.shared_experts import (
        SharedTensorSpec,
        copy_tensor_chunked,
        is_ro_mmap_tensor,
        layer_tag_from_where,
    )
    from fitq.format.blockfp_gpu import PackedBlockFP, materialize_tensor

    shared_pre = raw.get("_shared_experts") if isinstance(raw.get("_shared_experts"), dict) else None
    raw_items = {k: v for k, v in raw.items() if k != "_shared_experts"}
    plan_raw = ({**raw_items, **shared_pre} if shared_pre else raw_items)
    offload_names: set[str] = set()
    chunk_size: int | None = None
    if offload_override is not None:
        offload_names, chunk_size = offload_override
    elif plan_offload:
        offload_names, chunk_size = arch._plan_layer_offload(plan_raw, where, prefix=expert_prefix)
    mod = mod.to(arch.dtype)
    params = dict(mod.named_parameters()) | dict(mod.named_buffers())
    caps = getattr(getattr(arch, "st", None), "caps", None)
    fp32_exact = (caps.fp32_params if caps is not None else frozenset()) | getattr(arch, "FP32_PARAMS", frozenset()) | extra_fp32
    filled: set[str] = set(pre_filled) if pre_filled else set()

    if shared_pre:
        for name, st_t in shared_pre.items():
            if name in filled:
                continue
            if name not in params:
                raise KeyError(f"{where}: shared expert tensor {name} is not a parameter of {type(mod).__name__}")
            p = params[name]
            if tuple(p.shape) != tuple(st_t.shape):
                raise ValueError(f"{where}: {name} shape {tuple(st_t.shape)} != module {tuple(p.shape)}")
            dst_dt = torch.float32 if name in fp32_exact else arch._param_dtype(name, p, st_t)
            target_dev = torch.device("cpu") if name in offload_names else arch.dev
            if torch.device(target_dev).type == "cpu" and st_t.dtype == dst_dt:
                val = st_t
            else:
                val = st_t.to(device=target_dev, dtype=dst_dt)
                if torch.device(target_dev).type != "cpu" and not val.is_contiguous():
                    val = val.contiguous()
            set_module_tensor(mod, name, val)
            filled.add(name)

    shared_store = getattr(arch, "shared_expert_store", None)
    if shared_store is not None and offload_names:
        to_share = [n for n in sorted(offload_names) if n not in filled and n in raw_items]
        if to_share:
            dst_dts: dict[str, torch.dtype] = {}
            for name in to_share:
                if name not in params:
                    raise KeyError(f"{where}: checkpoint tensor {name} is not a parameter of {type(mod).__name__}")
                p = params[name]
                t = raw_items[name]
                if tuple(p.shape) != tuple(t.shape):
                    raise ValueError(f"{where}: {name} shape {tuple(t.shape)} != module {tuple(p.shape)}")
                dst_dts[name] = torch.float32 if name in fp32_exact else arch._param_dtype(name, p, t)
            already_ro = all(
                is_ro_mmap_tensor(raw_items[n]) and raw_items[n].dtype == dst_dts[n] for n in to_share
            )
            tag = layer_tag if layer_tag is not None else layer_tag_from_where(where)
            if not already_ro and tag is not None:
                specs = [SharedTensorSpec(n, tuple(params[n].shape), dst_dts[n]) for n in to_share]

                def _populate_shared(dst_map: dict[str, torch.Tensor]) -> None:
                    for name in to_share:
                        t = raw_items[name]
                        if isinstance(t, PackedBlockFP):
                            t.dequant_into(dst_map[name], compute_device=arch.dev)
                        else:
                            copy_tensor_chunked(t, dst_map[name])

                shared_ro, _ = shared_store.get_or_create(tag, specs, _populate_shared)
                for name in to_share:
                    set_module_tensor(mod, name, shared_ro[name])
                    filled.add(name)

    for name, t in raw_items.items():
        if name in filled:
            continue
        if name not in params:
            raise KeyError(f"{where}: checkpoint tensor {name} is not a parameter of {type(mod).__name__}")
        p = params[name]
        if tuple(p.shape) != tuple(t.shape):
            raise ValueError(f"{where}: {name} shape {tuple(t.shape)} != module {tuple(p.shape)}")
        dst_dt = torch.float32 if name in fp32_exact else arch._param_dtype(name, p, t)
        target_dev = torch.device("cpu") if name in offload_names else arch.dev
        val = materialize_tensor(t, target_dev, dst_dt, compute_device=arch.dev)
        if torch.device(target_dev).type != "cpu" and not val.is_contiguous():
            val = val.contiguous()
        set_module_tensor(mod, name, val)
        filled.add(name)
    for opt in optional_zeros:
        if opt in params and opt not in filled:
            p = params[opt]
            dst_dt = torch.float32 if opt in fp32_exact else p.dtype
            set_module_tensor(mod, opt, torch.zeros(p.shape, dtype=dst_dt, device=arch.dev))
            filled.add(opt)
    missing = [n for n, _ in mod.named_parameters() if n not in filled]
    if missing:
        raise KeyError(f"{where}: parameters without a checkpoint tensor: {missing}")
    refuse_empty_buffers(mod, where, filled)
    mod.eval().requires_grad_(False)
    return mod, offload_names, chunk_size


def materialize_mxfp4_experts(
    mx_exp: dict,
    mod: nn.Module,
    offload_names: set[str],
    dev,
    dtype: torch.dtype,
    dequant_fn: Callable[[list[np.ndarray], list[np.ndarray]], torch.Tensor],
    where: str,
    *,
    gu_name: str = "ffn.experts.gate_up_proj",
    dn_name: str = "ffn.experts.down_proj",
    inter_dim: int,
    hidden_dim: int,
    chunk_size: int = 16,
    shared_store=None,
    shared_shard: tuple[int, int] | None = None,
    layer_tag: str | None = None,
    lazy: bool = False,
    read_pool=None,
) -> set[str]:
    """Chunk-dequantize per-expert MXFP4 ``w1/w3/w2`` into fused ``gate_up_proj`` and ``down_proj``.

    When ``lazy=True``, ``mx_exp[w]`` holds ``BlockSource`` handles rather than pre-read raw arrays;
    bytes are read chunk-by-chunk ONLY inside the single ``SharedExpertStore`` lock winner (zero
    redundant peer disk reads / RAM buffers during multi-GPU races) and copied contiguously into
    ``gate_up_proj`` via GPU-side ``cat((w1, w3), dim=1)``.
    """
    params = dict(mod.named_parameters()) | dict(mod.named_buffers())
    for pname in (gu_name, dn_name):
        if pname not in params:
            raise KeyError(f"{where}: checkpoint tensor {pname} is not a parameter of {type(mod).__name__}")
    E, I, D = len(mx_exp["w2"]), int(inter_dim), int(hidden_dim)
    if tuple(params[gu_name].shape) != (E, 2 * I, D):
        raise ValueError(f"{where}: {gu_name} shape {(E, 2 * I, D)} != module {tuple(params[gu_name].shape)}")
    if tuple(params[dn_name].shape) != (E, D, I):
        raise ValueError(f"{where}: {dn_name} shape {(E, D, I)} != module {tuple(params[dn_name].shape)}")
    gu_dev = torch.device("cpu") if gu_name in offload_names else dev
    dn_dev = torch.device("cpu") if dn_name in offload_names else dev

    def _read_chunk(e0: int, e1: int) -> dict[str, tuple[list[np.ndarray], list[np.ndarray]]]:
        if not lazy:
            return {
                w: ([mx_exp[w][e][0] for e in range(e0, e1)], [mx_exp[w][e][1] for e in range(e0, e1)])
                for w in ("w1", "w3", "w2")
            }
        reqs = [(w, e, mx_exp[w][e]) for w in ("w1", "w3", "w2") for e in range(e0, e1)]

        def _rd(item):
            w, e, bfp = item
            d, s, _ = bfp.raw_bytes()
            return w, e, d, s

        rows = list(read_pool.map(_rd, reqs)) if read_pool is not None else [_rd(it) for it in reqs]
        by_w: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {"w1": {}, "w3": {}, "w2": {}}
        for w, e, d, s in rows:
            by_w[w][e] = (d, s)
        return {
            w: ([by_w[w][e][0] for e in range(e0, e1)], [by_w[w][e][1] for e in range(e0, e1)])
            for w in ("w1", "w3", "w2")
        }

    def _fill_pair(gu_dst: torch.Tensor, dn_dst: torch.Tensor, e_lo: int = 0, e_hi: int | None = None) -> None:
        from concurrent.futures import ThreadPoolExecutor

        hi = E if e_hi is None else min(E, int(e_hi))
        ranges = [(e0, min(hi, e0 + chunk_size)) for e0 in range(max(0, int(e_lo)), hi, chunk_size)]
        if not ranges:
            return
        if lazy and len(ranges) > 1:
            # Overlap NVMe read of chunk k+1 with GPU dequant + D2H copy of chunk k.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mx-pref") as pref:
                fut = pref.submit(_read_chunk, *ranges[0])
                for idx, (e0, e1) in enumerate(ranges):
                    chk = fut.result()
                    if idx + 1 < len(ranges):
                        fut = pref.submit(_read_chunk, *ranges[idx + 1])
                    w1_b = dequant_fn(*chk["w1"])
                    w3_b = dequant_fn(*chk["w3"])
                    gu_b = torch.cat((w1_b, w3_b), dim=1)
                    del w1_b, w3_b
                    gu_dst[e0:e1].copy_(gu_b)
                    del gu_b
                    w2_b = dequant_fn(*chk["w2"])
                    dn_dst[e0:e1].copy_(w2_b)
                    del w2_b, chk
            return
        for e0, e1 in ranges:
            chk = _read_chunk(e0, e1)
            w1_b = dequant_fn(*chk["w1"])
            w3_b = dequant_fn(*chk["w3"])
            gu_b = torch.cat((w1_b, w3_b), dim=1)
            del w1_b, w3_b
            gu_dst[e0:e1].copy_(gu_b)
            del gu_b
            w2_b = dequant_fn(*chk["w2"])
            dn_dst[e0:e1].copy_(w2_b)
            del w2_b, chk

    if shared_store is not None and gu_name in offload_names and dn_name in offload_names:
        from fitq.convert.shared_experts import SharedTensorSpec, get_or_create_striped_experts, layer_tag_from_where

        tag = layer_tag if layer_tag is not None else layer_tag_from_where(where)
        if tag is not None:
            specs = [SharedTensorSpec(gu_name, (E, 2 * I, D), dtype), SharedTensorSpec(dn_name, (E, D, I), dtype)]
            shared_ro, _ = get_or_create_striped_experts(
                shared_store, tag, specs, lambda dst, lo, hi: _fill_pair(dst[gu_name], dst[dn_name], lo, hi),
                num_experts=E, shard=shared_shard,
            )
            set_module_tensor(mod, gu_name, shared_ro[gu_name])
            set_module_tensor(mod, dn_name, shared_ro[dn_name])
            return {gu_name, dn_name}

    gu_dst = torch.empty((E, 2 * I, D), device=gu_dev, dtype=dtype)
    dn_dst = torch.empty((E, D, I), device=dn_dev, dtype=dtype)
    _fill_pair(gu_dst, dn_dst)
    set_module_tensor(mod, gu_name, gu_dst)
    set_module_tensor(mod, dn_name, dn_dst)
    return {gu_name, dn_name}
