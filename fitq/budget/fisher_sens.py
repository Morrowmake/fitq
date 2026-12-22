# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""1-Backward-Pass Hutchinson-Fisher Bit-Allocation Engine (FITQ 2.0-dev).

Computes per-unit (dense projections, shared experts, routed MoE experts, and ``lm_head``)
and per-expert second-order Fisher KL sensitivity in a single layer-streamed backward pass:
  - Prompt-masked Rademacher Hutchinson head probes ``v_t = sqrt(p_t) * xi - <sqrt(p_t), xi> p_t``
    at ``kl_mask == True`` positions and exact ``0`` on prompt/unscored positions (gradients still
    flow backward through attention KV / linear-attention state into prompt features; empty-masked
    rows contribute exact ``0.0`` with zero unmasked fallback).
  - Single-reference-width rotated stand-in error (default ``fq3_eq``) projected across all FITQ
    2.0-dev codes via measured Gaussian distortion ratios in ``presets/codes_fitq20.json``
    (eliminating width-vs-width probe contradictions; optional multi-width verification mode).
  - Unified natural Fisher scale across all dense projections and routed experts in the same
    backward pass (zero fitted dense/expert multiplier and zero hardcoded depth ramp, ``beta = 0``).
  - Exact looped cross-visit coherence: signed inner products ``a_{p,r} = sum_v <g^(v), dy^(v)>``
    are summed across all loop visits sharing the same physical weight tensor BEFORE squaring.
  - Direct per-expert Fisher (incoherent token-squared default for 5.6x lower tail noise on
    non-looped MoE; coherent row-summed-then-squared for looped cross-visit coherence) with
    Empirical-Bayes rare-expert shrinkage ``s_eb = (hits * s_raw + k0 * layer_mean) / (hits + k0)``.
  - Equalized per-workload Linear Macro-KL aggregation across calibration domains, deterministic
    per-row RNG seeds, and CPU-staged multi-GPU row sharding (zero GPU-to-GPU P2P).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Callable

# Enable deterministic cuBLAS workspace before CUDA context creation so deterministic
# FlashAttention backward (`torch.use_deterministic_algorithms(True, warn_only=False)`) works cleanly.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget.inspect_model import AllocUnit, inspect_model
from fitq.budget.probe_math import (
    HEAD_ALLOWED_20,
    HEAD_STANDIN_CALIB_20,
    PROBE_SPECS_20,
    _rotated_standin_multi_detail,
    width_mse_map,
    width_order_for,
)
from fitq.budget.sens_io import AutoSensitivityError
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.text.kl_mask import summarize_kl_mask

FISHER_SENS_SCHEMA = "fitq-sensitivity/2"
FISHER_SHARD_SCHEMA = "fitq-sensitivity-fisher-shard/2"
FISHER_METHOD = "fisher_1bwd"

DEFAULT_REF_SPEC = "fq3_eq"
DEFAULT_HEAD_SPEC = "fq6_eq"
DEFAULT_PROBES = 4
DEFAULT_ROWS = 128
DEFAULT_MAX_TOKENS = 2048
DEFAULT_EB_K0 = 64.0
DEFAULT_EXPERT_BETA = 0.5
DEFAULT_ROW_OUTLIER_MEDIAN_CAP = 10.0
MIN_ROWS_FOR_OUTLIER_CAP = 4
DEFAULT_WITHIN_LAYER_MODE = "direct_fisher"
VALID_WITHIN_LAYER_MODES: tuple[str, ...] = ("direct_fisher", "route_energy")
DEFAULT_EXPERT_ACCUM_MODE = "auto"
VALID_EXPERT_ACCUM_MODES: tuple[str, ...] = ("auto", "incoherent", "coherent")

_SPEC_TO_WIDTH_20: dict[str, str] = {
    sp: (sp[:-3] if sp.endswith("_eq") else sp) for sp in PROBE_SPECS_20
}


class FisherSensitivityError(AutoSensitivityError):
    """Hard refusal for invalid Fisher sensitivity inputs, mismatched shards, or non-finite values."""


def ref_width_for_spec(ref_spec: str) -> str:
    """Resolve a FITQ 2.0-dev probe spec (e.g. ``'fq3_eq'``) to its canonical width key (``'fq3'``)."""
    sp = str(ref_spec).strip().lower()
    if sp not in PROBE_SPECS_20:
        raise FisherSensitivityError(
            f"--ref-spec {ref_spec!r}: expected one of {tuple(PROBE_SPECS_20.keys())}"
        )
    return _SPEC_TO_WIDTH_20[sp]


def parse_shard_spec(spec: str | None) -> tuple[int, int]:
    """Parse ``I/N`` shard spec (``0 <= I < N``)."""
    if not spec:
        return 0, 1
    parts = str(spec).strip().split("/")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        raise FisherSensitivityError(f"--shard {spec!r}: expected I/N (e.g. 0/4)")
    idx, num = int(parts[0]), int(parts[1])
    if num < 1 or not (0 <= idx < num):
        raise FisherSensitivityError(f"--shard {spec!r}: expected 0 <= I < N")
    return idx, num


# ---------------------------------------------------------------------------------------------------- pure math primitives
def compute_next_token_masks(
    B: int,
    S: int,
    *,
    kl_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build causal next-token ``(scored_mask[B, S-1], valid_tok_mask[B, S])`` boolean masks.

    Matches ``fitq/eval.py`` causal alignment: hidden position ``t in [0, S - 1)`` predicts token
    ``t + 1``, so ``scored_mask[:, t] = kl_mask[:, t + 1] & valid_mask[:, t + 1]``.
    Rows with zero True entries stay all-False (never falling back to unmasked prompt positions).
    """
    if B < 0 or S < 1:
        raise FisherSensitivityError(f"invalid batch/seq shape ({B}, {S})")
    if valid_mask is not None:
        if valid_mask.ndim != 2 or tuple(valid_mask.shape) != (B, S):
            raise FisherSensitivityError(f"valid_mask shape {tuple(valid_mask.shape)} != expected {(B, S)}")
        vm_full = valid_mask.detach().cpu().to(torch.bool).contiguous()
    else:
        vm_full = torch.ones((B, S), dtype=torch.bool)

    if S == 1:
        if kl_mask is not None:
            if kl_mask.ndim != 2 or tuple(kl_mask.shape) != (B, S):
                raise FisherSensitivityError(f"kl_mask shape {tuple(kl_mask.shape)} != expected {(B, S)}")
            return (kl_mask.detach().cpu().to(torch.bool) & vm_full).contiguous(), vm_full
        return vm_full.clone(), vm_full

    all_next = vm_full[:, 1:].contiguous()
    if kl_mask is not None:
        if kl_mask.ndim != 2 or tuple(kl_mask.shape) != (B, S):
            raise FisherSensitivityError(f"kl_mask shape {tuple(kl_mask.shape)} != expected {(B, S)}")
        km_next = kl_mask.detach().cpu().to(torch.bool)[:, 1:].contiguous()
        scored_next = (km_next & all_next).contiguous()
    else:
        scored_next = all_next
    return scored_next, vm_full


def sample_hutchinson_head_probe_v(
    logits: torch.Tensor,
    *,
    n_probes: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw ``[P, C, V]`` exact Rademacher Fisher probes ``v_t = sqrt(p_t) * xi - <sqrt(p_t), xi> p_t``.

    Exact second-moment identity: ``E[v_t v_t^T] = diag(p_t) - p_t p_t^T`` (Fisher information of
    the categorical softmax output distribution at token ``t``).
    """
    p_t = F.softmax(logits.float(), dim=-1)
    sqrt_p = p_t.sqrt()
    c_len, vocab = int(logits.shape[0]), int(logits.shape[1])
    dev = logits.device
    out = torch.empty((n_probes, c_len, vocab), dtype=torch.float32, device=dev)
    for p_idx in range(n_probes):
        xi = torch.randint(0, 2, (c_len, vocab), device=dev, generator=generator, dtype=torch.int8).float() * 2.0 - 1.0
        sp_xi = sqrt_p * xi
        out[p_idx] = sp_xi - sp_xi.sum(dim=-1, keepdim=True) * p_t
    return out


@torch.no_grad()
def compute_head_fisher_probes(
    h_final: torch.Tensor,
    W_head: torch.Tensor,
    scored_mask: torch.Tensor,
    *,
    n_probes: int = DEFAULT_PROBES,
    row_global_ids: list[int] | None = None,
    base_seed: int = 0,
    chunk_tokens: int = 256,
    head_dW: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    logits_fn: Any | None = None,
) -> tuple[torch.Tensor, np.ndarray | None]:
    """Generate prompt-masked ``[P, B, S, D]`` head gradients ``g_h = J_h^T v_t`` (exact 0 on unscored tokens).

    When ``logits_fn`` is provided (e.g. architectures with ``final_logit_softcapping``,
    ``unpadded_vocab_size``, or logit scaling such as Inkling/Gemma), differentiates the
    architecture's exact ``logits_fn(h, W)`` via chunked autograd VJP + forward-mode JVP for
    ``head_dW``. When ``logits_fn is None``, uses the fast direct linear matmul path.

    Deterministic per global row ID (``base_seed + 1009 * global_row_id``) for exact shard invariance.
    """
    B, S, D = int(h_final.shape[0]), int(h_final.shape[1]), int(h_final.shape[2])
    V = int(W_head.shape[0])
    dev = h_final.device
    dt_out = out_dtype if out_dtype is not None else h_final.dtype
    W_f32 = W_head.to(device=dev, dtype=torch.float32)
    dW_f32 = head_dW.to(device=dev, dtype=torch.float32) if head_dW is not None else None

    g_fin = torch.zeros((n_probes, B, S, D), dtype=dt_out, device=dev)
    a_head = np.zeros((n_probes, B), dtype=np.float64) if dW_f32 is not None else None
    gids = list(row_global_ids) if row_global_ids is not None else list(range(B))
    sm_len = min(int(scored_mask.shape[1]), S)

    for r in range(B):
        m_r = scored_mask[r, :sm_len].bool()
        idx_pos = torch.nonzero(m_r, as_tuple=False).squeeze(-1)
        n_act = int(idx_pos.numel())
        if n_act == 0:
            # Empty-masked rows contribute exact 0.0 (never fall back to unmasked prompt tokens).
            continue
        gen = torch.Generator(device=dev).manual_seed((int(base_seed) + 1009 * int(gids[r])) & 0x7FFFFFFF)
        for c0 in range(0, n_act, max(1, int(chunk_tokens))):
            c1 = min(n_act, c0 + max(1, int(chunk_tokens)))
            sl_pos = idx_pos[c0:c1].to(dev)
            hc = h_final[r].index_select(0, sl_pos).float()
            c_sz = int(sl_pos.numel())
            if logits_fn is None:
                logits = torch.matmul(hc, W_f32.t())
                p_t = F.softmax(logits, dim=-1)
                sqrt_p = p_t.sqrt()
                del logits
                dz_head = torch.matmul(hc, dW_f32.t()) if dW_f32 is not None else None
                for p_idx in range(n_probes):
                    xi = torch.randint(0, 2, (c_sz, V), device=dev, generator=gen, dtype=torch.int8).float() * 2.0 - 1.0
                    sp_xi = sqrt_p * xi
                    v_t = sp_xi - sp_xi.sum(dim=-1, keepdim=True) * p_t
                    del xi, sp_xi
                    g_h = torch.matmul(v_t, W_f32).to(dt_out)
                    g_fin[p_idx, r].index_copy_(0, sl_pos, g_h)
                    if dz_head is not None and a_head is not None:
                        a_head[p_idx, r] += float((v_t.double() * dz_head.double()).sum().item())
                    del v_t, g_h
                del hc, p_t, sqrt_p, dz_head
            else:
                with torch.enable_grad():
                    hc_req = hc.detach().requires_grad_(True)
                    logits_req = logits_fn(hc_req, W_f32).float()
                V_eff = int(logits_req.shape[-1])
                p_t = F.softmax(logits_req.detach(), dim=-1)
                sqrt_p = p_t.sqrt()
                dz_head = None
                if dW_f32 is not None:
                    _, dz_head = torch.func.jvp(
                        lambda W_: logits_fn(hc.detach(), W_).float(), (W_f32,), (dW_f32,),
                    )
                    dz_head = dz_head.detach()
                for p_idx in range(n_probes):
                    xi = torch.randint(0, 2, (c_sz, V_eff), device=dev, generator=gen, dtype=torch.int8).float() * 2.0 - 1.0
                    sp_xi = sqrt_p * xi
                    v_t = sp_xi - sp_xi.sum(dim=-1, keepdim=True) * p_t
                    del xi, sp_xi
                    with torch.enable_grad():
                        (g_h_f32,) = torch.autograd.grad(
                            logits_req, (hc_req,), grad_outputs=v_t, retain_graph=(p_idx < n_probes - 1),
                        )
                    g_fin[p_idx, r].index_copy_(0, sl_pos, g_h_f32.detach().to(dt_out))
                    if dz_head is not None and a_head is not None:
                        a_head[p_idx, r] += float((v_t.double() * dz_head.double()).sum().item())
                    del v_t, g_h_f32
                del hc, hc_req, logits_req, p_t, sqrt_p, dz_head
    return g_fin, a_head


def project_single_width_curve(
    kl_ref: float,
    ref_width: str = "fq3",
    *,
    fmt: str = "2.0-dev",
    allowed_widths: tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Project a single measured Fisher KL at ``ref_width`` across all FITQ codes via ``codes_fitq20.json`` MSE ratios."""
    w_mse = width_mse_map(fmt)
    w_order = allowed_widths if allowed_widths is not None else width_order_for(fmt)
    if ref_width not in w_mse:
        raise FisherSensitivityError(f"unknown reference width {ref_width!r} for format {fmt!r}")
    ref_val = float(kl_ref)
    if not math.isfinite(ref_val):
        raise FisherSensitivityError(f"non-finite Fisher KL value: {kl_ref!r}")
    base = max(0.0, ref_val)
    m_ref = max(float(w_mse[ref_width]), 1e-18)
    curve: dict[str, float] = {}
    run: float | None = None
    for w in w_order:
        v = base * (float(w_mse[w]) / m_ref)
        run = v if run is None else min(run, v)
        curve[w] = round(max(0.0, run), 10)
    return curve


def clamp_monotone_curve(curve: dict[str, float], *, fmt: str = "2.0-dev") -> dict[str, float]:
    """Clamp negative values and enforce monotone non-increasing KL across increasing bitrates."""
    w_order = width_order_for(fmt)
    out: dict[str, float] = {}
    run: float | None = None
    for w in w_order:
        if w not in curve:
            continue
        fv = float(curve[w])
        if not math.isfinite(fv):
            raise FisherSensitivityError(f"non-finite sensitivity value at width {w!r}: {curve[w]!r}")
        clamped = max(0.0, fv)
        run = clamped if run is None else min(run, clamped)
        out[w] = round(run, 10)
    return out


def shrink_expert_fisher_eb(
    s_raw: np.ndarray | list[float],
    hits: np.ndarray | list[int] | list[float],
    *,
    k0: float = DEFAULT_EB_K0,
    layer_mean: float | None = None,
) -> tuple[np.ndarray, float]:
    """Empirical-Bayes shrinkage of per-expert Fisher scores toward the layer mean.

    Formula:
      ``s_clean = max(0.0, s_raw)``
      ``s_eb(e) = (hits[e] * s_clean[e] + k0 * layer_mean) / (hits[e] + k0)``

    When ``layer_mean`` is omitted, uses the mean of ``s_clean`` across active experts
    (``hits > 0``, or ``0.0`` when no expert was routed). Guarantees:
      - ``hits == 0`` -> exact ``layer_mean`` (cold experts are never starved)
      - ``hits == 10_000, k0 == 64`` -> ``> 99.3%`` direct Fisher
      - Negative values are clamped to ``0.0`` cleanly.
    """
    s_arr = np.asarray(s_raw, dtype=np.float64)
    h_arr = np.asarray(hits, dtype=np.float64)
    if s_arr.ndim != 1 or h_arr.ndim != 1 or s_arr.shape != h_arr.shape:
        raise FisherSensitivityError(f"s_raw shape {s_arr.shape} != hits shape {h_arr.shape}")
    if not (np.all(np.isfinite(s_arr)) and np.all(np.isfinite(h_arr))):
        raise FisherSensitivityError("non-finite values in shrink_expert_fisher_eb")
    k0_f = max(0.0, float(k0))
    s_clean = np.maximum(0.0, s_arr)
    h_clean = np.maximum(0.0, h_arr)

    if layer_mean is None:
        active = h_clean > 0.0
        mu = float(np.mean(s_clean[active])) if bool(np.any(active)) else 0.0
    else:
        mu = max(0.0, float(layer_mean))

    denom = h_clean + k0_f
    out = np.zeros_like(s_clean)
    pos = denom > 0.0
    out[pos] = (h_clean[pos] * s_clean[pos] + k0_f * mu) / denom[pos]
    return out, mu


def damp_expert_fisher_weights(
    s_eb: np.ndarray | list[float],
    *,
    beta: float = DEFAULT_EXPERT_BETA,
) -> np.ndarray:
    """Apply power damping ``w_e proportional to max(s_eb, 0) ** beta`` (default ``beta=0.5``) normalized to mean 1.0.

    Tempering direct per-expert Fisher scores with ``beta=0.5`` prevents unseen-domain over-specialization
    while preserving full Empirical-Bayes-shrunk per-expert ranking inside each MoE layer.
    """
    arr = np.asarray(s_eb, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise FisherSensitivityError(f"s_eb must be a non-empty 1D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise FisherSensitivityError("non-finite values in damp_expert_fisher_weights")
    b = float(beta)
    if not math.isfinite(b) or b < 0.0:
        raise FisherSensitivityError(f"per_expert_beta must be finite and >= 0, got {beta!r}")
    clean = np.maximum(0.0, arr)
    if b == 0.0:
        return np.ones_like(clean)
    damped = np.power(clean, b)
    mu = float(damped.mean())
    if mu <= 1e-18:
        return np.ones_like(clean)
    return damped / mu


def aggregate_linear_macro_kl(
    values_pr: np.ndarray,
    row_scored_tokens: np.ndarray | list[int] | list[float],
    row_domains: list[str],
    *,
    already_squared: bool = False,
    domain_weights: dict[str, float] | None = None,
    row_outlier_median_cap: float | None = DEFAULT_ROW_OUTLIER_MEDIAN_CAP,
) -> dict[str, Any]:
    """Per-workload Linear Macro-KL aggregation across calibration domains.

    ``values_pr`` has shape ``[P, R]`` (either signed coherent projections ``a_{p, r}`` when
    ``already_squared=False``, or already-squared per-row incoherent sums when ``True``).
    Rows with ``0`` scored tokens contribute exact ``0.0``; domains with ``0`` total scored
    tokens are excluded cleanly rather than dividing by zero. When ``domain_weights`` is
    provided, per-domain token-normalized scores are combined using those normalized target
    weights (otherwise equal ``1 / |active_domains|``).

    When ``row_outlier_median_cap`` is positive and a domain has at least
    ``MIN_ROWS_FOR_OUTLIER_CAP`` positive-token rows, each row's per-token squared score is
    winsorized at ``row_outlier_median_cap * median`` within that domain (falling back to the
    non-zero median for sparse units where more than half of rows are zero). This prevents
    1–3 extreme coherent-sum outlier rows (e.g., 500x–2,500x spikes on mid-document chunks)
    from hijacking whole-layer bit allocation while leaving normal distributions untouched.
    """
    arr = np.asarray(values_pr, dtype=np.float64)
    if arr.ndim != 2:
        raise FisherSensitivityError(f"values_pr must be 2D [P, R], got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise FisherSensitivityError("non-finite Fisher values in aggregate_linear_macro_kl")
    n_p, n_r = int(arr.shape[0]), int(arr.shape[1])
    toks = np.asarray(row_scored_tokens, dtype=np.float64)
    if toks.shape != (n_r,) or len(row_domains) != n_r:
        raise FisherSensitivityError(
            f"shape mismatch: values_pr={arr.shape}, row_scored_tokens={toks.shape}, len(row_domains)={len(row_domains)}"
        )

    sq_r = (0.5 * arr.mean(axis=0)) if already_squared else (0.5 * (arr ** 2).mean(axis=0))
    sq_r = np.where(toks > 0.0, np.maximum(0.0, sq_r), 0.0)
    signed_r = np.zeros(n_r, dtype=np.float64) if already_squared else np.where(toks > 0.0, arr.mean(axis=0), 0.0)

    by_dom_idx: dict[str, list[int]] = defaultdict(list)
    for r, d in enumerate(row_domains):
        by_dom_idx[str(d)].append(r)

    cap_mult = float(row_outlier_median_cap) if (row_outlier_median_cap is not None and row_outlier_median_cap > 0.0) else 0.0
    sq_r_eff = sq_r.copy()
    n_clipped_rows = 0

    per_domain: dict[str, float] = {}
    per_domain_signed: dict[str, float] = {}
    domain_tokens: dict[str, int] = {}
    active_doms: list[str] = []
    for dom in sorted(by_dom_idx.keys()):
        idxs = by_dom_idx[dom]
        d_toks = float(toks[idxs].sum())
        domain_tokens[dom] = int(round(d_toks))
        if d_toks > 0.0:
            pos_idxs = [r for r in idxs if toks[r] > 0.0]
            if cap_mult > 0.0 and len(pos_idxs) >= MIN_ROWS_FOR_OUTLIER_CAP:
                pos_arr = np.asarray(pos_idxs, dtype=np.int64)
                pt = sq_r[pos_arr] / toks[pos_arr]
                med = float(np.median(pt))
                if med <= 0.0:
                    nz = pt[pt > 0.0]
                    med = float(np.median(nz)) if len(nz) >= MIN_ROWS_FOR_OUTLIER_CAP else 0.0
                if med > 0.0:
                    cap = med * cap_mult
                    clipped_mask = pt > cap
                    if np.any(clipped_mask):
                        n_clipped_rows += int(clipped_mask.sum())
                        sq_r_eff[pos_arr] = np.minimum(pt, cap) * toks[pos_arr]
            kl_d = float(sq_r_eff[idxs].sum() / d_toks)
            per_domain[dom] = kl_d
            per_domain_signed[dom] = float(signed_r[idxs].sum() / d_toks)
            active_doms.append(dom)
        else:
            per_domain[dom] = 0.0
            per_domain_signed[dom] = 0.0

    if active_doms:
        from fitq.text.kl_mask import resolve_active_domain_weights

        eff_w = resolve_active_domain_weights(active_doms, domain_weights, error_cls=FisherSensitivityError)
        macro_kl = float(sum(float(eff_w[d]) * per_domain[d] for d in active_doms))
    else:
        macro_kl = 0.0
    tot_toks = float(toks.sum())
    pooled_kl = float(sq_r_eff.sum() / tot_toks) if tot_toks > 0.0 else 0.0
    return {
        "macro_kl": macro_kl,
        "pooled_kl": pooled_kl,
        "per_domain": per_domain,
        "per_domain_signed": per_domain_signed,
        "domain_tokens": domain_tokens,
        "total_scored_tokens": int(round(tot_toks)),
        "n_probes": n_p,
        "n_rows": n_r,
        "n_clipped_rows": n_clipped_rows,
    }


def aggregate_session_kl(
    values_pr: np.ndarray,
    row_scored_tokens: np.ndarray,
    row_session_ids: list[str] | tuple[str, ...],
    *,
    already_squared: bool = False,
    row_outlier_median_cap: float | None = DEFAULT_ROW_OUTLIER_MEDIAN_CAP,
) -> dict[str, Any]:
    """Label-free per-session Fisher KL aggregation (zero topic/category dependence).

    Pools squared Fisher numerators and scored-token denominators within each independent
    session/document ID so every distinct session gets one equal vote regardless of window
    splitting or topic labels, then winsorizes extreme sessions at ``row_outlier_median_cap``
    times the session median before averaging.
    """
    arr = np.asarray(values_pr, dtype=np.float64)
    if arr.ndim != 2:
        raise FisherSensitivityError(f"values_pr must be 2D [P, R], got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise FisherSensitivityError("non-finite Fisher values in aggregate_session_kl")
    n_p, n_r = int(arr.shape[0]), int(arr.shape[1])
    toks = np.asarray(row_scored_tokens, dtype=np.float64)
    if toks.shape != (n_r,) or len(row_session_ids) != n_r:
        raise FisherSensitivityError(
            f"shape mismatch: values_pr={arr.shape}, row_scored_tokens={toks.shape}, len(row_session_ids)={len(row_session_ids)}"
        )

    sq_r = (0.5 * arr.mean(axis=0)) if already_squared else (0.5 * (arr ** 2).mean(axis=0))
    sq_r = np.where(toks > 0.0, np.maximum(0.0, sq_r), 0.0)

    by_ses: dict[str, list[int]] = defaultdict(list)
    for r, sid in enumerate(row_session_ids):
        key = str(sid).strip() if (sid is not None and str(sid).strip()) else f"row_{r}"
        by_ses[key].append(r)

    ses_d: list[float] = []
    ses_toks: list[float] = []
    for key in sorted(by_ses.keys()):
        idxs = by_ses[key]
        t_s = float(toks[idxs].sum())
        if t_s > 0.0:
            ses_d.append(float(sq_r[idxs].sum()) / t_s)
            ses_toks.append(t_s)

    n_sessions = len(ses_d)
    if n_sessions == 0:
        return {
            "session_kl": 0.0,
            "pooled_kl": 0.0,
            "n_sessions": 0,
            "n_clipped_sessions": 0,
            "total_scored_tokens": 0,
            "n_probes": n_p,
            "n_rows": n_r,
        }

    d_arr = np.asarray(ses_d, dtype=np.float64)
    cap_mult = float(row_outlier_median_cap) if (row_outlier_median_cap is not None and row_outlier_median_cap > 0.0) else 0.0
    d_eff = d_arr.copy()
    n_clipped = 0
    if cap_mult > 0.0 and n_sessions >= MIN_ROWS_FOR_OUTLIER_CAP:
        med = float(np.median(d_arr))
        if med <= 0.0:
            nz = d_arr[d_arr > 0.0]
            med = float(np.median(nz)) if len(nz) >= MIN_ROWS_FOR_OUTLIER_CAP else 0.0
        if med > 0.0:
            cap = med * cap_mult
            clipped_mask = d_arr > cap
            if np.any(clipped_mask):
                n_clipped = int(clipped_mask.sum())
                d_eff = np.minimum(d_arr, cap)

    tot_toks = float(toks.sum())
    pooled_kl = float(sq_r.sum() / tot_toks) if tot_toks > 0.0 else 0.0
    return {
        "session_kl": float(d_eff.mean()),
        "pooled_kl": pooled_kl,
        "n_sessions": n_sessions,
        "n_clipped_sessions": n_clipped,
        "total_scored_tokens": int(round(tot_toks)),
        "n_probes": n_p,
        "n_rows": n_r,
    }


def _apply_linear_delta(mod: nn.Module, x_in: torch.Tensor, dW: torch.Tensor) -> torch.Tensor:
    """Apply linear weight delta ``dW`` matching standard ``nn.Linear`` or grouped ``wo_a`` (4D input)."""
    if hasattr(mod, "n_groups") and hasattr(mod, "o_lora_rank") and x_in.ndim == 4:
        w_g = dW.view(int(mod.n_groups), int(mod.o_lora_rank), int(mod.in_features))
        return torch.einsum("bsgd,grd->bsgr", x_in, w_g).flatten(2)
    return F.linear(x_in, dW)


# ---------------------------------------------------------------------------------------------------- general module-level 1-bwd engine (dense + looped!)
def score_module_fisher_1bwd(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    unit_specs: dict[str, list[tuple[nn.Module, torch.Tensor]]],
    ids: torch.Tensor,
    *,
    kl_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    n_probes: int = DEFAULT_PROBES,
    seed: int = 0,
    row_domains: list[str] | None = None,
    row_global_ids: list[int] | None = None,
    accum_mode: str = "coherent",
) -> dict[str, Any]:
    """Exact 1-backward-pass Hutchinson-Fisher KL estimator for any PyTorch model (including looped models).

    ``forward_fn(ids)`` returns logits ``[B, S, V]``. ``unit_specs`` maps each ``uid`` to a list
    of ``(nn.Linear_module, dW_tensor)`` pairs perturbed simultaneously under that unit.

    For looped models where a physical module ``m`` executes multiple visits ``v = 0..V-1`` within
    one forward pass, the forward hook records ``dy^(v) = x^(v) @ dW^T`` per visit and the backward
    tensor hook accumulates the **signed** inner product ``a_{p,r} = sum_v <g^(v)_{p,r}, dy^(v)_r>``
    across all visits BEFORE squaring at the end (``accum_mode='coherent'``).
    """
    if accum_mode not in ("coherent", "incoherent"):
        raise FisherSensitivityError(f"accum_mode must be 'coherent' or 'incoherent', got {accum_mode!r}")
    B, S = int(ids.shape[0]), int(ids.shape[1])
    scored_next, vm_full = compute_next_token_masks(B, S, kl_mask=kl_mask, valid_mask=valid_mask)
    row_toks = scored_next.sum(dim=1).cpu().numpy().astype(np.float64)
    domains = list(row_domains) if row_domains is not None else ["all"] * B
    gids = list(row_global_ids) if row_global_ids is not None else list(range(B))

    # Map each module id -> list of (uid, dW) entries
    mod_entries: dict[int, tuple[nn.Module, list[tuple[str, torch.Tensor]]]] = {}
    for uid, pairs in unit_specs.items():
        for mod, dW in pairs:
            mid = id(mod)
            if mid not in mod_entries:
                mod_entries[mid] = (mod, [])
            mod_entries[mid][1].append((str(uid), dW))

    a_signed: dict[str, np.ndarray] = {uid: np.zeros((n_probes, B), dtype=np.float64) for uid in unit_specs}
    sq_incoh: dict[str, np.ndarray] = {uid: np.zeros((n_probes, B), dtype=np.float64) for uid in unit_specs}
    visit_counts: dict[str, int] = {uid: 0 for uid in unit_specs}
    cur_p_box = [0]

    handles: list[Any] = []
    dev_ref: list[torch.device] = []
    vm_dev_cache: dict[torch.device, torch.Tensor] = {}

    def _get_vm_float(d: torch.device) -> torch.Tensor:
        t = vm_dev_cache.get(d)
        if t is None:
            t = vm_full.to(device=d, dtype=torch.float32)
            vm_dev_cache[d] = t
        return t

    for _mid, (mod, entries) in mod_entries.items():
        def _make_hook(loc_entries: list[tuple[str, torch.Tensor]]):
            def _fwd_hook(_m, inp, out):
                x_in = inp[0].detach()
                dev_x = x_in.device
                if not dev_ref:
                    dev_ref.append(dev_x)
                vf = _get_vm_float(dev_x)
                dy_list: list[tuple[str, torch.Tensor]] = []
                with torch.no_grad():
                    for uid_k, dW_t in loc_entries:
                        visit_counts[uid_k] += 1
                        dy = _apply_linear_delta(_m, x_in.float(), dW_t.to(device=dev_x, dtype=torch.float32))
                        if dy.ndim == 3 and dy.shape[0] == B and dy.shape[1] == S:
                            dy = dy * vf.unsqueeze(-1)
                        dy_list.append((uid_k, dy))

                if out.requires_grad:
                    def _bwd_hook(grad: torch.Tensor) -> None:
                        p_i = cur_p_box[0]
                        gf = grad.detach().float()
                        for uid_k, dy in dy_list:
                            tok_dot = (gf * dy).sum(dim=-1, dtype=torch.float64)
                            if tok_dot.ndim == 2 and tok_dot.shape[0] == B:
                                a_signed[uid_k][p_i] += tok_dot.sum(dim=1).cpu().numpy()
                                sq_incoh[uid_k][p_i] += (tok_dot ** 2).sum(dim=1).cpu().numpy()
                            else:
                                flat_dot = tok_dot.reshape(B, -1)
                                a_signed[uid_k][p_i] += flat_dot.sum(dim=1).cpu().numpy()
                                sq_incoh[uid_k][p_i] += (flat_dot ** 2).sum(dim=1).cpu().numpy()

                    out.register_hook(_bwd_hook)
            return _fwd_hook
        handles.append(mod.register_forward_hook(_make_hook(entries)))

    try:
        with torch.enable_grad():
            logits = forward_fn(ids)
        dev_l = logits.device
        V = int(logits.shape[-1])
        sm_len = min(int(scored_next.shape[1]), S)
        v_probes = torch.zeros((n_probes, B, S, V), dtype=logits.dtype, device=dev_l)
        with torch.no_grad():
            for r in range(B):
                idx_pos = torch.nonzero(scored_next[r, :sm_len], as_tuple=False).squeeze(-1)
                if int(idx_pos.numel()) == 0:
                    continue
                gen = torch.Generator(device=dev_l).manual_seed((int(seed) + 1009 * int(gids[r])) & 0x7FFFFFFF)
                sl_pos = idx_pos.to(dev_l)
                v_r = sample_hutchinson_head_probe_v(
                    logits[r].index_select(0, sl_pos), n_probes=n_probes, generator=gen,
                ).to(logits.dtype)
                v_probes[:, r].index_copy_(1, sl_pos, v_r)

        for p_idx in range(n_probes):
            cur_p_box[0] = p_idx
            # Only backward through the graph; no param .grad accumulation needed!
            dummy_loss = (logits * v_probes[p_idx]).sum()
            dummy_loss.backward(retain_graph=(p_idx < n_probes - 1))
            del dummy_loss
    finally:
        for h in handles:
            h.remove()

    per_unit: dict[str, dict[str, Any]] = {}
    for uid in unit_specs:
        if accum_mode == "incoherent":
            agg = aggregate_linear_macro_kl(sq_incoh[uid], row_toks, domains, already_squared=True)
        else:
            agg = aggregate_linear_macro_kl(a_signed[uid], row_toks, domains, already_squared=False)
        per_unit[uid] = {
            **agg,
            "a_signed": a_signed[uid],
            "sq_incoh": sq_incoh[uid],
            "visits": int(visit_counts[uid]),
        }
    return {
        "units": per_unit,
        "row_scored_tokens": row_toks,
        "domains": sorted(set(domains)),
        "accum_mode": accum_mode,
        "n_probes": int(n_probes),
    }


# ---------------------------------------------------------------------------------------------------- layer-streamed production runner
def _eval_fused_experts_sorted(
    ex_mod: nn.Module,
    x_sorted: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    offs: torch.Tensor,
    wts_sorted: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Evaluate fused 3D MoE experts on pre-sorted tokens (uses ``F.grouped_mm`` on CUDA BF16, exact fallback on CPU)."""
    from fitq.convert.hout import _gmm
    from fitq.convert.runner import apply_expert_gate

    inter_dim = int(w_dn.shape[-1])
    if x_sorted.shape[0] == 0:
        return torch.empty((0, int(w_dn.shape[-2])), dtype=x_sorted.dtype, device=x_sorted.device)
    if x_sorted.is_cuda and w_gu.is_cuda and w_dn.is_cuda:
        gu = _gmm(x_sorted, w_gu.transpose(-2, -1), offs)
        h = apply_expert_gate(ex_mod, gu, inter_dim)
        return _gmm(h, w_dn.transpose(-2, -1), offs) * wts_sorted[:, None]
    # CPU / offloaded fallback
    parts: list[torch.Tensor] = []
    s = 0
    for e_i, c in enumerate(counts.tolist()):
        if c == 0:
            continue
        xe = x_sorted[s : s + c]
        gu_e = F.linear(xe, w_gu[e_i].to(xe.device, xe.dtype))
        h_e = apply_expert_gate(ex_mod, gu_e, inter_dim)
        y_e = F.linear(h_e, w_dn[e_i].to(xe.device, xe.dtype)) * wts_sorted[s : s + c, None]
        parts.append(y_e)
        s += c
    return torch.cat(parts, dim=0) if parts else torch.empty((0, int(w_dn.shape[-2])), dtype=x_sorted.dtype, device=x_sorted.device)


@torch.no_grad()
def _build_layer_standin_deltas(
    layer_mod: nn.Module,
    layer_idx: int,
    layer_pfx: str,
    layer_units: list[AllocUnit],
    st: Any,
    specs: list[str],
    *,
    dev: torch.device,
    base_seed: int = 0,
    rot_in_max: int | None = 128,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[str, list[nn.Parameter]], dict[str, AllocUnit]]:
    """Build rotated stand-in quantized weights (or ``dW = W_q - W``) for all units on ``layer_mod``."""
    from fitq.budget.sens_clean import _unit_seed
    from fitq.convert.runner import resolve_unit_params

    pair_specs = [PROBE_SPECS_20[sp] for sp in specs]
    spec_w_by_pid: dict[int, dict[str, torch.Tensor]] = {}
    params_by_uid: dict[str, list[nn.Parameter]] = {}
    unit_by_uid: dict[str, AllocUnit] = {}

    for u in layer_units:
        params = resolve_unit_params(
            layer_mod, layer_idx, layer_pfx, u.keys, u.role, u.uid, st=st, error_cls=FisherSensitivityError,
        )
        params_by_uid[u.uid] = params
        unit_by_uid[u.uid] = u
        seed = _unit_seed(u.uid, base_seed)
        for p_ord, p in enumerate(params):
            pid = id(p)
            if pid in spec_w_by_pid:
                continue
            W = p.data
            res_list = _rotated_standin_multi_detail(
                W,
                pair_specs,
                seed=seed + p_ord * 17,
                rot_out=True,
                rot_in_max=rot_in_max,
                chunk_rows=8192,
                expert_batch=32,
                compute_dev=dev,
            )
            entry: dict[str, torch.Tensor] = {}
            for sp, (q_t, _er, _nr, _pe) in zip(specs, res_list):
                if u.is_expert and W.ndim == 3:
                    entry[sp] = q_t.to(W.device, dtype=W.dtype)
                else:
                    entry[sp] = (q_t.to(W.device, dtype=W.dtype) - W).detach()
            spec_w_by_pid[pid] = entry
    return spec_w_by_pid, params_by_uid, unit_by_uid


def _map_linear_modules_to_units(
    layer_mod: nn.Module,
    params_by_uid: dict[str, list[nn.Parameter]],
    unit_by_uid: dict[str, AllocUnit],
) -> tuple[dict[int, tuple[nn.Module, list[tuple[str, int]]]], dict[str, tuple[nn.Module, int, str]]]:
    """Match non-expert ``nn.Linear`` modules and fused 3D expert tensors on ``layer_mod``."""
    pid_to_uid: dict[int, str] = {}
    expert_units: dict[str, tuple[nn.Module, int, str]] = {}
    for uid, plist in params_by_uid.items():
        u = unit_by_uid[uid]
        if u.is_expert and len(plist) == 1 and plist[0].ndim == 3:
            ek = u.expert_kind if u.expert_kind in ("down", "gate_up") else ("down" if uid.endswith(".down") else "gate_up")
            expert_units[uid] = (layer_mod, id(plist[0]), ek)
            continue
        for p in plist:
            pid_to_uid[id(p)] = uid

    dense_mod_map: dict[int, tuple[nn.Module, list[tuple[str, int]]]] = {}
    for m in layer_mod.modules():
        if isinstance(m, nn.Linear) and isinstance(getattr(m, "weight", None), nn.Parameter):
            pid = id(m.weight)
            uid = pid_to_uid.get(pid)
            if uid is not None:
                mid = id(m)
                if mid not in dense_mod_map:
                    dense_mod_map[mid] = (m, [])
                dense_mod_map[mid][1].append((uid, pid))

    return dense_mod_map, expert_units


def _finalize_fisher_document(
    *,
    model_path: str,
    units_meta: list[AllocUnit],
    head_unit: AllocUnit | None,
    specs: list[str],
    ref_spec: str,
    domains: list[str],
    row_domains: list[str],
    row_scored_tokens: np.ndarray,
    a_unit_by_spec: dict[str, dict[str, np.ndarray]],
    a_head_by_spec: dict[str, np.ndarray] | None,
    route_counts: dict[str, dict[str, list[int]]] | None,
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] | None,
    exp_fisher_dom: dict[str, dict[str, dict[str, np.ndarray]]] | None,
    exp_hits_dom: dict[str, dict[str, np.ndarray]] | None,
    n_layers: int,
    n_experts: int,
    n_probes: int,
    seq_len: int,
    seed: int,
    within_layer_mode: str,
    expert_accum_mode: str,
    eb_k0: float,
    kl_mask_summary: dict[str, Any] | None,
    domain_weights: dict[str, float] | None = None,
    distinct_sessions: int | None = None,
    domain_weighting: str = "session",
    row_session_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Aggregate per-row signed Fisher scores + per-expert Fisher + EB shrinkage into ``fitq-sensitivity/2``."""
    use_session = str(domain_weighting).strip().lower() == "session"
    eff_session_ids = (
        [str(s) for s in row_session_ids]
        if (row_session_ids is not None and len(row_session_ids) == len(row_domains))
        else [f"row_{i}" for i in range(len(row_domains))]
    )
    ref_w = ref_width_for_spec(ref_spec)
    all_uids = [u.uid for u in units_meta]
    units_out: dict[str, dict[str, float]] = {}
    domain_units: dict[str, dict[str, dict[str, float]]] = {d: {} for d in domains}
    domain_signed_diag: dict[str, dict[str, dict[str, float]]] = {d: {} for d in domains}
    dom_toks_map: dict[str, int] = {}

    for uid in all_uids:
        if len(specs) == 1:
            agg = aggregate_linear_macro_kl(
                a_unit_by_spec[ref_spec][uid], row_scored_tokens, row_domains, domain_weights=domain_weights,
            )
            if not dom_toks_map:
                dom_toks_map = dict(agg["domain_tokens"])
            if use_session:
                s_agg = aggregate_session_kl(
                    a_unit_by_spec[ref_spec][uid], row_scored_tokens, eff_session_ids,
                )
                unit_score = float(s_agg["session_kl"])
            else:
                unit_score = float(agg["macro_kl"])
            units_out[uid] = project_single_width_curve(unit_score, ref_w, fmt="2.0-dev")
            for d in domains:
                domain_units[d][uid] = project_single_width_curve(agg["per_domain"].get(d, 0.0), ref_w, fmt="2.0-dev")
                domain_signed_diag[d][uid] = {
                    "kl_ref": round(float(agg["per_domain"].get(d, 0.0)), 10),
                    "mean_signed_a": round(float(agg["per_domain_signed"].get(d, 0.0)), 10),
                }
        else:
            raw_curve: dict[str, float] = {}
            dom_raw: dict[str, dict[str, float]] = {d: {} for d in domains}
            for sp in specs:
                wk = ref_width_for_spec(sp)
                agg = aggregate_linear_macro_kl(
                    a_unit_by_spec[sp][uid], row_scored_tokens, row_domains, domain_weights=domain_weights,
                )
                if not dom_toks_map:
                    dom_toks_map = dict(agg["domain_tokens"])
                if use_session:
                    s_agg = aggregate_session_kl(
                        a_unit_by_spec[sp][uid], row_scored_tokens, eff_session_ids,
                    )
                    raw_curve[wk] = float(s_agg["session_kl"])
                else:
                    raw_curve[wk] = float(agg["macro_kl"])
                for d in domains:
                    dom_raw[d][wk] = agg["per_domain"].get(d, 0.0)
                    if sp == ref_spec:
                        domain_signed_diag[d][uid] = {
                            "kl_ref": round(float(agg["per_domain"].get(d, 0.0)), 10),
                            "mean_signed_a": round(float(agg["per_domain_signed"].get(d, 0.0)), 10),
                        }
            # Fill missing widths via nearest measured MSE ratio and clamp monotone
            w_mse = width_mse_map("2.0-dev")
            w_ord = width_order_for("2.0-dev")
            full_c: dict[str, float] = {}
            for w in w_ord:
                if w in raw_curve:
                    full_c[w] = raw_curve[w]
                else:
                    nw = min(raw_curve, key=lambda mw: abs(w_mse[mw] - w_mse[w]))
                    full_c[w] = raw_curve[nw] * (w_mse[w] / max(w_mse[nw], 1e-18))
            units_out[uid] = clamp_monotone_curve(full_c, fmt="2.0-dev")
            for d in domains:
                dc: dict[str, float] = {}
                for w in w_ord:
                    if w in dom_raw[d]:
                        dc[w] = dom_raw[d][w]
                    else:
                        nw = min(dom_raw[d], key=lambda mw: abs(w_mse[mw] - w_mse[w]))
                        dc[w] = dom_raw[d][nw] * (w_mse[w] / max(w_mse[nw], 1e-18))
                domain_units[d][uid] = clamp_monotone_curve(dc, fmt="2.0-dev")

    if head_unit is not None and a_head_by_spec is not None and DEFAULT_HEAD_SPEC in a_head_by_spec:
        agg_h = aggregate_linear_macro_kl(
            a_head_by_spec[DEFAULT_HEAD_SPEC], row_scored_tokens, row_domains, domain_weights=domain_weights,
        )
        if use_session:
            s_agg_h = aggregate_session_kl(
                a_head_by_spec[DEFAULT_HEAD_SPEC], row_scored_tokens, eff_session_ids,
            )
            head_kl6 = max(0.0, float(s_agg_h["session_kl"])) * HEAD_STANDIN_CALIB_20
        else:
            head_kl6 = max(0.0, float(agg_h["macro_kl"])) * HEAD_STANDIN_CALIB_20
        units_out["head"] = project_single_width_curve(head_kl6, "fq6", fmt="2.0-dev", allowed_widths=HEAD_ALLOWED_20)
        for d in domains:
            h_d = max(0.0, float(agg_h["per_domain"].get(d, 0.0))) * HEAD_STANDIN_CALIB_20
            domain_units[d]["head"] = project_single_width_curve(h_d, "fq6", fmt="2.0-dev", allowed_widths=HEAD_ALLOWED_20)

    # Empirical-Bayes per-expert Fisher aggregation (usage-weighted & blended floored-freq x per-hit)
    expert_fisher_out: dict[str, Any] | None = None
    if exp_fisher_dom is not None and exp_hits_dom is not None and n_experts > 1:
        from fitq.budget.modes import (
            BLENDED_FISHER_BETA,
            BLENDED_FREQ_ALPHA,
            BLENDED_FREQ_FLOOR,
            compute_blended_expert_weights,
        )

        ef_doc: dict[str, Any] = {
            "mode": expert_accum_mode,
            "eb_k0": float(eb_k0),
            "per_expert_beta": float(DEFAULT_EXPERT_BETA),
            "blended_params": {
                "freq_floor": float(BLENDED_FREQ_FLOOR),
                "freq_alpha": float(BLENDED_FREQ_ALPHA),
                "fisher_beta": float(BLENDED_FISHER_BETA),
                "eb_k0": float(eb_k0),
            },
            "gate_up": {},
            "down": {},
            "blended_weights": {"gate_up": {}, "down": {}},
            "by_domain": {"gate_up": {d: {} for d in domains}, "down": {d: {} for d in domains}},
            "hits_by_domain": {d: {} for d in domains},
        }
        has_any_ef = False
        for l_i in range(n_layers):
            ls = str(l_i)
            for d in domains:
                h_d = exp_hits_dom.get(d, {}).get(ls)
                if h_d is not None:
                    ef_doc["hits_by_domain"][d][ls] = [int(round(float(x))) for x in np.asarray(h_d, dtype=np.float64).tolist()]
        for kind in ("gate_up", "down"):
            by_l_dom = exp_fisher_dom.get(kind) or {}
            for l_i in range(n_layers):
                ls = str(l_i)
                dom_scores_e: list[tuple[str, np.ndarray]] = []
                dom_raw_map: dict[str, np.ndarray] = {}
                dom_hits_map: dict[str, np.ndarray] = {}
                tot_hits_e = np.zeros(n_experts, dtype=np.float64)
                for d in domains:
                    d_tok = float(dom_toks_map.get(d, 0))
                    h_d = exp_hits_dom.get(d, {}).get(ls)
                    if h_d is not None:
                        h_arr = np.asarray(h_d, dtype=np.float64)
                        tot_hits_e += h_arr
                        dom_hits_map[d] = h_arr
                    raw_d = by_l_dom.get(d, {}).get(ls)
                    if raw_d is None or d_tok <= 0.0:
                        continue
                    # raw_d is sum_{r in d} mean_p (dots^2 or a^2); multiply by 0.5 / d_tok
                    f_raw_d = np.maximum(0.0, 0.5 * np.asarray(raw_d, dtype=np.float64))
                    s_d = f_raw_d / d_tok
                    ef_doc["by_domain"][kind][d][ls] = [round(float(x), 10) for x in s_d.tolist()]
                    dom_raw_map[d] = f_raw_d
                    dom_scores_e.append((d, s_d))
                if not dom_scores_e:
                    continue
                has_any_ef = True
                if use_session:
                    # 100% label-free expert weighting: pool Fisher & hits across all rows (zero topic dependence).
                    tot_f_raw = np.zeros(n_experts, dtype=np.float64)
                    for f_v in dom_raw_map.values():
                        tot_f_raw += f_v
                    tot_toks_all = float(sum(float(dom_toks_map.get(d_k, 0)) for d_k, _ in dom_scores_e))
                    s_pool_e = tot_f_raw / max(tot_toks_all, 1.0)
                    s_eb_e, _ = shrink_expert_fisher_eb(s_pool_e, tot_hits_e, k0=eb_k0)
                    ef_doc[kind][ls] = [round(float(x), 10) for x in s_eb_e.tolist()]
                    if dom_hits_map:
                        w_bl = compute_blended_expert_weights(
                            {"all": tot_f_raw}, {"all": tot_hits_e}, n_experts=n_experts, k0=eb_k0, domain_weights=None,
                        )
                        ef_doc["blended_weights"][kind][ls] = [round(float(x), 10) for x in w_bl.tolist()]
                else:
                    from fitq.text.kl_mask import resolve_active_domain_weights

                    eff_w_e = resolve_active_domain_weights(
                        [d for d, _ in dom_scores_e], domain_weights, error_cls=FisherSensitivityError,
                    )
                    s_macro_e = np.zeros(n_experts, dtype=np.float64)
                    for d_k, s_vec in dom_scores_e:
                        s_macro_e += float(eff_w_e[d_k]) * s_vec
                    s_eb_e, _ = shrink_expert_fisher_eb(s_macro_e, tot_hits_e, k0=eb_k0)
                    ef_doc[kind][ls] = [round(float(x), 10) for x in s_eb_e.tolist()]
                    if dom_hits_map:
                        w_bl = compute_blended_expert_weights(
                            dom_raw_map, dom_hits_map, n_experts=n_experts, k0=eb_k0, domain_weights=domain_weights,
                        )
                        ef_doc["blended_weights"][kind][ls] = [round(float(x), 10) for x in w_bl.tolist()]
        if has_any_ef:
            expert_fisher_out = ef_doc

    return {
        "format": FISHER_SENS_SCHEMA,
        "schema": FISHER_SENS_SCHEMA,
        "fitq_format": "2.0-dev",
        "method": FISHER_METHOD,
        "model": str(model_path),
        "rows": int(len(row_domains)),
        "probes": int(n_probes),
        "seq_len": int(seq_len),
        "seed": int(seed),
        "ref_spec": ref_spec,
        "ref_width": ref_w,
        "specs": list(specs),
        "within_layer_mode": within_layer_mode,
        "expert_accum_mode": expert_accum_mode,
        "eb_k0": float(eb_k0),
        "aggregation": ("session_kl" if use_session else "linear_macro_kl"),
        "domain_weighting": str(domain_weighting).strip().lower(),
        "row_outlier_median_cap": float(DEFAULT_ROW_OUTLIER_MEDIAN_CAP),
        "n_layers": int(n_layers),
        "n_experts": int(n_experts),
        "domains": list(domains),
        "domain_scored_tokens": dom_toks_map,
        **({"distinct_sessions": int(distinct_sessions)} if distinct_sessions is not None and int(distinct_sessions) > 0 else {}),
        **({"domain_weights": dict(domain_weights)} if domain_weights is not None else {}),
        **({"kl_mask": kl_mask_summary} if kl_mask_summary is not None else {}),
        "units": units_out,
        "domain_units": domain_units,
        "domain_signed_diagnostics": domain_signed_diag,
        **({"route_counts": route_counts} if route_counts else {}),
        **({"routed_energy": routed_energy} if routed_energy else {}),
        **({"expert_fisher": expert_fisher_out} if expert_fisher_out is not None else {}),
    }


def _det_scatter_add_1d_f64(out_flat: torch.Tensor, idx: torch.Tensor, src: torch.Tensor) -> None:
    """Deterministic FP64 scatter-add in index order (avoids CUDA FP64 atomicAdd drift)."""
    if int(idx.numel()) == 0:
        return
    buf = np.zeros(int(out_flat.numel()), dtype=np.float64)
    np.add.at(buf, idx.detach().cpu().numpy(), src.detach().cpu().numpy())
    out_flat.add_(torch.from_numpy(buf).to(device=out_flat.device, dtype=torch.float64))


def _det_scatter_add_2d_f64(
    n_rows: int, n_cols: int, idx_1d: torch.Tensor, src_2d: torch.Tensor
) -> np.ndarray:
    """Deterministic FP64 row-wise scatter-add returning ``[n_rows, n_cols]`` numpy float64."""
    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    if int(idx_1d.numel()) == 0:
        return out
    idx_np = idx_1d.detach().cpu().numpy()
    src_np = src_2d.detach().cpu().numpy()
    for r in range(n_rows):
        np.add.at(out[r], idx_np, src_np[r])
    return out


def _shard_whole_batch_positions(
    total_rows: int, sh_idx: int, sh_num: int, batch_block: int
) -> list[int]:
    """Assign rows to shard ``sh_idx / sh_num`` in contiguous whole micro-batch blocks.

    Keeping micro-batches intact guarantees identical sibling rows, padding lengths,
    and ``F.grouped_mm`` shapes across 1, 2, 4, and 8 GPUs while remaining domain- and
    length-balanced over the stratified input order.
    """
    if sh_num <= 1:
        return list(range(total_rows))
    blk = max(1, int(batch_block))
    if total_rows >= sh_num * blk:
        blocks = [list(range(b0, min(total_rows, b0 + blk))) for b0 in range(0, total_rows, blk)]
        return [r for block in blocks[sh_idx::sh_num] for r in block]
    return list(range(sh_idx, total_rows, sh_num))


@torch.no_grad()
def _accumulate_free_routing_energy(
    ex_mod: nn.Module,
    x: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    chunk_dom_ids: list[int],
    n_experts: int,
    cnt_acc: torch.Tensor,
    e_dn_acc: torch.Tensor,
    e_gu_acc: torch.Tensor,
    w_dn_col_e: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> None:
    """Accumulate per-domain routed counts & clean routed energy on one forward chunk."""
    from fitq.convert.runner import apply_expert_gate, same_device

    b_cur = len(chunk_dom_ids)
    if b_cur <= 0:
        return
    W_gu_p = getattr(ex_mod, "gate_up_proj", None)
    W_dn_p = getattr(ex_mod, "down_proj", None)
    if not (isinstance(W_gu_p, torch.Tensor) and W_gu_p.ndim == 3 and isinstance(W_dn_p, torch.Tensor) and W_dn_p.ndim == 3):
        return
    dev = x.device
    x_flat = x.reshape(-1, x.shape[-1])
    idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
    wts_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
    T, K = int(idx_flat.shape[0]), int(idx_flat.shape[1])
    if T <= 0 or K <= 0 or T != int(x_flat.shape[0]) or (T % b_cur != 0):
        return
    tok_dom = torch.tensor(chunk_dom_ids, device=dev, dtype=torch.int64).repeat_interleave(T // b_cur)
    if valid_mask is not None:
        vm = valid_mask.reshape(-1).to(device=dev, dtype=torch.bool)
        if vm.numel() == T:
            x_flat, idx_flat, wts_flat, tok_dom = x_flat[vm], idx_flat[vm], wts_flat[vm], tok_dom[vm]
            if int(x_flat.shape[0]) == 0:
                return

    flat_e = idx_flat.reshape(-1).long()
    order = torch.argsort(flat_e, stable=True)
    counts = torch.bincount(flat_e, minlength=n_experts)[:n_experts]
    tok_idx = order // K
    wts = wts_flat.reshape(-1)[order].float()
    dom_ord = tok_dom[tok_idx]

    W_gu = W_gu_p.data
    W_dn = W_dn_p.data
    inter_dim = int(W_dn.shape[-1])
    gu_same, dn_same = same_device(W_gu.device, dev), same_device(W_dn.device, dev)
    n_dom = int(cnt_acc.shape[1])

    from fitq.convert.families._common import _can_use_grouped_mm

    if (
        gu_same
        and dn_same
        and x_flat.is_cuda
        and _can_use_grouped_mm(ex_mod, x_flat)
    ):
        offs = torch.cumsum(counts, 0).to(torch.int32)
        x_ord = x_flat.index_select(0, tok_idx)
        gu_all = F.grouped_mm(x_ord, W_gu.transpose(-2, -1), offs=offs)
        h_all = apply_expert_gate(ex_mod, gu_all, inter_dim)
        y_all = F.grouped_mm(h_all, W_dn.transpose(-2, -1), offs=offs)

        g2_all = wts.pow(2).double()
        e_ord = flat_e.index_select(0, order)
        dn_all = y_all.float().pow(2).sum(dim=-1, dtype=torch.float64) * g2_all
        gu_all_e = h_all.float().pow(2).sum(dim=-1, dtype=torch.float64) * g2_all * w_dn_col_e.double().index_select(0, e_ord)
        flat_key = e_ord * n_dom + dom_ord
        _det_scatter_add_1d_f64(e_dn_acc.reshape(-1), flat_key, dn_all)
        _det_scatter_add_1d_f64(e_gu_acc.reshape(-1), flat_key, gu_all_e)
        cnt_acc.reshape(-1).add_(torch.bincount(flat_key, minlength=cnt_acc.numel()))
        return

    cnt_list = counts.tolist()
    w_dn_col_list = w_dn_col_e.detach().cpu().tolist()
    a0 = 0
    for e_i, c in enumerate(cnt_list[:n_experts]):
        if c == 0:
            continue
        t = tok_idx[a0 : a0 + c]
        g2 = wts[a0 : a0 + c].pow(2).double()
        d_vec = dom_ord[a0 : a0 + c]
        x_e = x_flat[t]
        w_gu_e = W_gu[e_i] if gu_same else W_gu[e_i].to(dev, x_e.dtype)
        w_dn_e = W_dn[e_i] if dn_same else W_dn[e_i].to(dev, x_e.dtype)
        h_e = apply_expert_gate(ex_mod, F.linear(x_e, w_gu_e), inter_dim)
        y_e = F.linear(h_e, w_dn_e)
        dn_e = y_e.float().pow(2).sum(dim=-1, dtype=torch.float64) * g2
        gu_e = h_e.float().pow(2).sum(dim=-1, dtype=torch.float64) * g2 * float(w_dn_col_list[e_i])
        _det_scatter_add_1d_f64(e_dn_acc[e_i], d_vec, dn_e)
        _det_scatter_add_1d_f64(e_gu_acc[e_i], d_vec, gu_e)
        cnt_acc[e_i].add_(torch.bincount(d_vec, minlength=n_dom))
        a0 += c


def run_fisher_sensitivity(
    model_dir: Path | str,
    text_dir: Path | str,
    out_dir: Path | str,
    *,
    device: str = "cuda",
    model_settings: str | None = None,
    max_rows: int = DEFAULT_ROWS,
    max_tokens: int | str = DEFAULT_MAX_TOKENS,
    n_probes: int = DEFAULT_PROBES,
    ref_spec: str = DEFAULT_REF_SPEC,
    multi_specs: list[str] | None = None,
    within_layer_mode: str = DEFAULT_WITHIN_LAYER_MODE,
    expert_accum_mode: str = DEFAULT_EXPERT_ACCUM_MODE,
    eb_k0: float = DEFAULT_EB_K0,
    seed: int = 0,
    shard: str | None = None,
    offload_experts: str = "auto",
    offload_expert_chunk: int | None = None,
    expert_source: str = "auto",
    max_host_ram_bytes: int | None = None,
    single_node: bool = False,
    domain_weighting: str = "session",
) -> dict[str, Any]:
    """Run 1-Backward-Pass Hutchinson-Fisher sensitivity on ``model_dir`` (single GPU or shard ``I/N``)."""
    from fitq.budget.sens_clean import _load_calib_tokens_stratified_plan, _unit_seed
    from fitq.budget.sens_fast import release_layer_mod
    from fitq.convert.families import load_arch
    from fitq.convert.hout import _set_experts
    from fitq.convert.runner import (
        LayerPrefetcher,
        RoutingTap,
        arch_schedule_info,
        extract_experts_inputs,
        free_cuda_mem,
        ple_ctx,
        proportional_vram_reserve_gib,
        run_app,
    )

    rot_in_max: int | None = None if single_node else 128
    eff_max_host_ram: int | None = (
        int(max_host_ram_bytes) if (max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0) else None
    )
    if within_layer_mode not in VALID_WITHIN_LAYER_MODES:
        raise FisherSensitivityError(
            f"--within-layer-mode must be one of {VALID_WITHIN_LAYER_MODES}, got {within_layer_mode!r}"
        )
    if expert_accum_mode not in VALID_EXPERT_ACCUM_MODES:
        raise FisherSensitivityError(
            f"--expert-accum must be one of {VALID_EXPERT_ACCUM_MODES}, got {expert_accum_mode!r}"
        )
    if int(n_probes) < 1:
        raise FisherSensitivityError(f"--probes must be >= 1, got {n_probes!r}")
    specs = list(dict.fromkeys(multi_specs)) if multi_specs else [ref_spec]
    if ref_spec not in specs:
        specs.insert(0, ref_spec)
    for sp in specs:
        ref_width_for_spec(sp)

    model_path, text_path, out_path = Path(model_dir), Path(text_dir), Path(out_dir)
    sh_idx, sh_num = parse_shard_spec(shard)
    info = inspect_model(model_path, model_settings=model_settings, fmt="2.0-dev")
    units_meta: list[AllocUnit] = list(info["units"])
    head_unit: AllocUnit | None = info.get("lm_head_unit")
    st = info.get("settings")
    n_layers = int(info["n_layers"])
    n_experts = int(info.get("n_experts") or 0)
    is_moe = bool(info.get("is_moe") and n_experts > 1)
    units_by_layer: dict[int, list[AllocUnit]] = defaultdict(list)
    for u in units_meta:
        if u.layer is not None and int(u.layer) >= 0:
            units_by_layer[int(u.layer)].append(u)

    ids_all, domains_all, _ch, _ex_i, _ex_d, _ex_idx, km_all, km_src, vm_all, _ex_vm = _load_calib_tokens_stratified_plan(
        text_path, max_rows=int(max_rows), max_tokens=max_tokens,
        route_rows=None, model_dir=model_path, return_kl_mask=True, return_valid_mask=True,
    )
    B_all, S = int(ids_all.shape[0]), int(ids_all.shape[1])
    domains = sorted(set(domains_all))
    dom_to_idx = {d: i for i, d in enumerate(domains)}
    kl_summary = summarize_kl_mask(km_all, domains_all, S, source=str(km_src))
    dw_mode = str(domain_weighting).strip().lower()
    if dw_mode not in ("session", "auto", "off"):
        raise FisherSensitivityError(f"--domain-weighting must be one of ('session', 'auto', 'off'), got {domain_weighting!r}")
    manifest_domain_weights: dict[str, float] | None = None
    manifest_distinct_sessions: int | None = None
    row_session_ids_all: list[str] = [f"row_{i}" for i in range(B_all)]
    man_p = text_path / "manifest.json"
    if man_p.is_file():
        try:
            _m_doc = json.loads(man_p.read_text(encoding="utf-8"))
            for _sk in ("distinct_sessions", "base_distinct_sessions"):
                _sv = _m_doc.get(_sk)
                if isinstance(_sv, (int, float)) and not isinstance(_sv, bool) and int(_sv) > 0:
                    manifest_distinct_sessions = int(_sv)
                    break
            _rdoc = _m_doc.get("row_doc_ids")
            if isinstance(_rdoc, list) and len(_rdoc) >= B_all:
                row_session_ids_all = [
                    (str(_rdoc[i]).strip() or f"row_{i}") for i in range(B_all)
                ]
        except (OSError, json.JSONDecodeError):
            pass
    if dw_mode == "auto":
        from fitq.text.kl_mask import load_manifest_domain_weights

        dw_loaded, _ = load_manifest_domain_weights(text_path)
        if dw_loaded is not None and len(domains) >= 2:
            manifest_domain_weights = dw_loaded

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    max_layer_bf16_b = max(
        (sum(int(u.numel) * 2 for u in lu) for lu in units_by_layer.values()),
        default=0,
    )
    huge_layer_vram = bool(dev.type == "cuda" and max_layer_bf16_b > (16 << 30))
    # Shard in whole micro-batch blocks so 1-GPU and multi-GPU runs execute identical sibling batches.
    shard_bs = 2 if huge_layer_vram else (4 if (dev.type == "cuda" and S >= 1024) else 2)
    my_pos = _shard_whole_batch_positions(B_all, sh_idx, sh_num, shard_bs)
    ids = ids_all[my_pos].contiguous()
    row_domains = [domains_all[i] for i in my_pos]
    row_session_ids = [row_session_ids_all[i] for i in my_pos]
    km = km_all[my_pos].contiguous() if km_all is not None else None
    vm = vm_all[my_pos].contiguous() if vm_all is not None else None
    B = int(ids.shape[0])

    scored_next, vm_full = compute_next_token_masks(B, S, kl_mask=km, valid_mask=vm)
    row_scored_tokens = scored_next.sum(dim=1).cpu().numpy().astype(np.float64)
    row_lens = [max(1, int(vm_full[r].sum().item())) for r in range(B)]

    # Per-unit signed coherent accumulators [P, B] (summed across loop visits BEFORE squaring!)
    a_unit_by_spec: dict[str, dict[str, np.ndarray]] = {
        sp: {u.uid: np.zeros((n_probes, B), dtype=np.float64) for u in units_meta} for sp in specs
    }
    a_head_by_spec: dict[str, np.ndarray] | None = (
        {DEFAULT_HEAD_SPEC: np.zeros((n_probes, B), dtype=np.float64)} if head_unit is not None else None
    )
    route_counts: dict[str, dict[str, list[int]]] = {d: {} for d in domains} if is_moe else {}
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] = (
        {sec: {d: {} for d in domains} for sec in ("gate_up", "down", "counts")} if is_moe else {}
    )
    has_routed_energy = False

    eff_exp_accum = expert_accum_mode
    if eff_exp_accum == "auto":
        from fitq.budget.fisher_stage import is_looped_architecture
        eff_exp_accum = "coherent" if is_looped_architecture(info, st=st, model_dir=model_path) else "incoherent"
    exp_fisher_dom: dict[str, dict[str, dict[str, np.ndarray]]] | None = None
    exp_hits_dom: dict[str, dict[str, np.ndarray]] | None = None
    # For coherent per-expert accumulation across loop visits: [kind][layer_str] -> [P, E, B]
    exp_signed_coh: dict[str, dict[str, np.ndarray]] = {"gate_up": {}, "down": {}}
    exp_incoh_dom_acc: dict[str, dict[str, dict[str, np.ndarray]]] = {
        "gate_up": {d: {} for d in domains}, "down": {d: {} for d in domains},
    }
    exp_hits_dom_acc: dict[str, dict[str, np.ndarray]] = {d: {} for d in domains}

    if B > 0:
        arch = prefetcher = own_pool = None
        try:
            # Large-layer VRAM guard (e.g. 763B 384-expert MoE with ~25 GiB/layer BF16):
            # force expert offloading and disable next-layer GPU prefetch so backward never OOMs 64 GiB cards.
            eff_offload_experts = (
                "always" if (huge_layer_vram and str(offload_experts) == "auto") else offload_experts
            )
            arch = load_arch(
                str(model_path), str(dev), dtype, settings=model_settings,
                offload_experts=eff_offload_experts, offload_expert_chunk=offload_expert_chunk,
                expert_source=expert_source,
            )
            arch.expert_taps_alloc = False
            if getattr(arch, "ck", None) is not None and hasattr(arch.ck, "drop_read_cache"):
                arch.ck.drop_read_cache = True
            if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
                own_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fsens-rd")
                arch.read_pool = own_pool
            sched_info = arch_schedule_info(arch, n_layers=n_layers)
            sched, is_looped, has_history = sched_info.sched, sched_info.is_looped, sched_info.has_history
            compact_history = is_looped or has_history
            A = len(sched)
            if eff_exp_accum == "auto":
                eff_exp_accum = "coherent" if is_looped else "incoherent"

            prefetcher = LayerPrefetcher(
                arch, dev=dev, raw_cache_cap_bytes=0,
                vram_reserve_gib=proportional_vram_reserve_gib(dev, max_gib=12.0, frac=0.25),
            )

            # Build lm_head stand-in delta once (optional)
            W_head = arch.head_weight().to(dev, dtype=torch.float32)
            head_dW: torch.Tensor | None = None
            if head_unit is not None:
                h_seed = _unit_seed(head_unit.uid, seed)
                [(q_h, _er, _nr, _pe)] = _rotated_standin_multi_detail(
                    W_head, [PROBE_SPECS_20[DEFAULT_HEAD_SPEC]],
                    seed=h_seed, rot_out=True, rot_in_max=rot_in_max, chunk_rows=8192, compute_dev=dev,
                )
                head_dW = (q_h.to(dev, dtype=torch.float32) - W_head).detach()
                del q_h

            # Process rows in memory-bounded chunks (keeping host RAM & VRAM low!)
            chunk_rows = max(1, min(B, 16 if (dev.type == "cuda" and S >= 1024) else 8))
            bwd_bs = max(1, min(chunk_rows, 4 if (dev.type == "cuda" and S >= 1024) else 2))
            # Wide multi-stream carry tensors (e.g. 4-stream mHC W=22,148) inflate app_in_cpu by 4x: cap chunk_rows<=4.
            probe_h = arch.embed(ids[:1, : min(S, 8)]).to(dev, dtype=dtype)
            carry_w = int(probe_h.shape[-1])
            saved_w = int(arch.history_out(probe_h).shape[-1]) if compact_history else carry_w
            del probe_h
            if carry_w > 16384 or huge_layer_vram:
                chunk_rows = max(1, min(chunk_rows, 4))
                bwd_bs = max(1, min(bwd_bs, 2))
            if eff_max_host_ram is not None:
                elem_b = 2 if dtype == torch.bfloat16 else 4
                n_saved = (A + 1) if compact_history else A
                per_row_act_b = max(1, n_saved * S * saved_w * elem_b)
                shard_ram_b = max(1, eff_max_host_ram // max(1, sh_num))
                max_rows_ram = max(1, int((shard_ram_b * 0.25) // per_row_act_b))
                chunk_rows = max(1, min(chunk_rows, max_rows_ram))
                bwd_bs = max(1, min(bwd_bs, chunk_rows))
            if chunk_rows > bwd_bs:
                chunk_rows = (chunk_rows // bwd_bs) * bwd_bs

            for c0 in range(0, B, chunk_rows):
                c1 = min(B, c0 + chunk_rows)
                Bc = c1 - c0
                Sc = max(row_lens[c0:c1])
                c_ids = ids[c0:c1, :Sc].contiguous()
                c_scored = scored_next[c0:c1, : max(1, Sc - 1)].contiguous()
                c_vm = vm_full[c0:c1, :Sc].contiguous()
                c_gids = my_pos[c0:c1]
                c_dom_ids = [dom_to_idx[row_domains[i]] for i in range(c0, c1)]

                # 1. Forward pass: store exact ragged CPU states per application
                with torch.no_grad():
                    h_emb = arch.embed(c_ids).to(dev, dtype=dtype)
                    if compact_history:
                        hist_cpu: dict[int, torch.Tensor] = {0: arch.history_out(h_emb).detach().cpu()}
                    else:
                        app_in_cpu: list[torch.Tensor | None] = [None] * A
                    h_cur = h_emb

                    for app_idx, (l_i, _pass_i) in enumerate(sched):
                        nxt_l = None if huge_layer_vram else (sched[app_idx + 1][0] if app_idx + 1 < A else None)
                        if not compact_history:
                            app_in_cpu[app_idx] = h_cur.detach().cpu()
                        with ple_ctx(arch, [l_i], c_ids, max_bytes=eff_max_host_ram):
                            lmod = prefetcher.build(l_i, nxt_l)
                            if is_moe:
                                _set_experts(arch, lmod, "grouped_seq" if dev.type == "cuda" else "loop")
                            if compact_history:
                                need = sorted({j for js in arch.history_refs(app_idx).values() for j in js})
                                xb_f = arch.history_pack(app_idx, {j: hist_cpu[j].to(dev, dtype) for j in need})
                            else:
                                xb_f = h_cur
                            out_parts: list[torch.Tensor] = []
                            for i in range(0, Bc, bwd_bs):
                                j = min(Bc, i + bwd_bs)
                                Si = max(row_lens[c0 + i : c0 + j])
                                yi = run_app(arch, lmod, l_i, xb_f[i:j, :Si], c_ids[i:j, :Si], app_idx, is_looped)
                                if Si < Sc:
                                    pad_y = torch.zeros(
                                        (j - i, Sc, *yi.shape[2:]), dtype=yi.dtype, device=yi.device
                                    )
                                    pad_y[:, :Si] = yi
                                    yi = pad_y
                                out_parts.append(yi)
                            yb_f = out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0)
                            if compact_history:
                                hist_cpu[app_idx + 1] = arch.history_out(yb_f).detach().cpu()
                            h_cur = yb_f
                            release_layer_mod(arch, lmod)
                            del lmod, xb_f, out_parts
                    h_last = h_cur.detach()
                    del h_cur

                # 2. Head Fisher probes per micro-batch (exact 0 on prompt/unscored positions & empty-masked rows;
                # per-micro-batch slicing keeps arch.final bit-exact across 1/2/4/8 GPU sharding and cuts VRAM 4x).
                from fitq.convert.families.base import FamilyAdapter as _BaseArch
                head_logits_fn = arch.logits if (type(arch).logits is not _BaseArch.logits) else None
                G_cur = torch.zeros((n_probes, Bc, Sc, int(arch.W)), dtype=dtype, device=dev)
                for i in range(0, Bc, bwd_bs):
                    j = min(Bc, i + bwd_bs)
                    Si = max(row_lens[c0 + i : c0 + j])
                    h_last_req = h_last[i:j, :Si].detach().requires_grad_(True)
                    with torch.enable_grad():
                        h_fin = arch.final(h_last_req)
                    g_fin, a_h_mb = compute_head_fisher_probes(
                        h_fin.detach(), W_head, c_scored[i:j, : max(1, Si - 1)], n_probes=n_probes,
                        row_global_ids=c_gids[i:j], base_seed=seed, head_dW=head_dW, out_dtype=dtype,
                        logits_fn=head_logits_fn,
                    )
                    if a_head_by_spec is not None and a_h_mb is not None:
                        a_head_by_spec[DEFAULT_HEAD_SPEC][:, c0 + i : c0 + j] = a_h_mb
                    for p_idx in range(n_probes):
                        (dx_fin,) = torch.autograd.grad(
                            h_fin, (h_last_req,), grad_outputs=g_fin[p_idx], retain_graph=(p_idx < n_probes - 1),
                        )
                        G_cur[p_idx, i:j, :Si].copy_(dx_fin)
                        del dx_fin
                    del h_last_req, h_fin, g_fin
                del h_last

                # 3. Single reverse sweep over sched (A-1 .. 0)
                c_vm_dev = c_vm.to(dev)
                c_vm_f = c_vm_dev.float()
                dom_of_row = torch.tensor(c_dom_ids, device=dev, dtype=torch.long)

                for app_idx in range(A - 1, -1, -1):
                    l_i, _pass_i = sched[app_idx]
                    prev_l = None if huge_layer_vram else (sched[app_idx - 1][0] if app_idx - 1 >= 0 else None)
                    l_units = units_by_layer.get(l_i, [])
                    ls = str(l_i)

                    with ple_ctx(arch, [l_i], c_ids, max_bytes=eff_max_host_ram):
                        lmod = prefetcher.build(l_i, prev_l)
                        if is_moe:
                            _set_experts(arch, lmod, "grouped_seq" if dev.type == "cuda" else "loop")
                        spec_w_by_pid, params_by_uid, unit_by_uid = _build_layer_standin_deltas(
                            lmod, l_i, arch.layer_prefix(l_i), l_units, st, specs,
                            dev=dev, base_seed=seed, rot_in_max=rot_in_max,
                        )
                        dense_mod_map, expert_units = _map_linear_modules_to_units(lmod, params_by_uid, unit_by_uid)
                        ex_mod = arch.experts(lmod) if (is_moe and hasattr(arch, "experts")) else None
                        has_fused_ex = (
                            ex_mod is not None
                            and isinstance(getattr(ex_mod, "gate_up_proj", None), torch.Tensor)
                            and ex_mod.gate_up_proj.ndim == 3
                            and isinstance(getattr(ex_mod, "down_proj", None), torch.Tensor)
                            and ex_mod.down_proj.ndim == 3
                        )
                        cnt_acc = e_dn_acc = e_gu_acc = w_dn_col_e = None
                        rtap = None
                        if has_fused_ex and ex_mod is not None:
                            has_routed_energy = True
                            inter_dim = int(ex_mod.down_proj.shape[-1])
                            w_dn_d = ex_mod.down_proj.data
                            w_dn_col_e = (
                                torch.stack([w_dn_d[ei].float().pow(2).sum() for ei in range(n_experts)]).to(dev)
                                / float(max(1, inter_dim))
                                if w_dn_d.device.type == "cpu"
                                else w_dn_d.float().pow(2).sum(dim=(1, 2)) / float(max(1, inter_dim))
                            )
                            cnt_acc = torch.zeros((n_experts, len(domains)), dtype=torch.int64, device=dev)
                            e_dn_acc = torch.zeros((n_experts, len(domains)), dtype=torch.float64, device=dev)
                            e_gu_acc = torch.zeros((n_experts, len(domains)), dtype=torch.float64, device=dev)
                        elif is_moe and ex_mod is not None:
                            rtap = RoutingTap(arch, lmod)

                        if compact_history:
                            need = sorted({j for js in arch.history_refs(app_idx).values() for j in js})
                            x_app_all = arch.history_pack(app_idx, {j: hist_cpu[j].to(dev, dtype) for j in need})
                        else:
                            x_app_cpu = app_in_cpu[app_idx]
                            assert x_app_cpu is not None
                            x_app_all = x_app_cpu.to(dev, dtype)
                            app_in_cpu[app_idx] = None

                        gu_uid = next((u_k for u_k, (_m, _pid, ek) in expert_units.items() if ek == "gate_up"), None)
                        dn_uid = next((u_k for u_k, (_m, _pid, ek) in expert_units.items() if ek == "down"), None)

                        for i in range(0, Bc, bwd_bs):
                            j = min(Bc, i + bwd_bs)
                            bs_cur = j - i
                            Si = max(row_lens[c0 + i : c0 + j])
                            xb = x_app_all[i:j, :Si].detach().requires_grad_(True)
                            vm_mb = c_vm_f[i:j, :Si]

                            cur_p_box = [0]
                            handles: list[Any] = []
                            ex_cap: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                            g_ex_mb: list[torch.Tensor] = []

                            for _mid, (mod_l, entries_l) in dense_mod_map.items():
                                def _make_dense_hook(loc_e: list[tuple[str, int]]):
                                    def _fh(_m, inp, out):
                                        x_in = inp[0].detach()
                                        dy_by_sp: list[tuple[str, str, torch.Tensor]] = []
                                        with torch.no_grad():
                                            for uid_k, pid_k in loc_e:
                                                for sp in specs:
                                                    dW = spec_w_by_pid[pid_k][sp].to(device=x_in.device, dtype=x_in.dtype)
                                                    dy = _apply_linear_delta(_m, x_in, dW).float()
                                                    if dy.ndim == 3 and dy.shape[0] == bs_cur and dy.shape[1] == Si:
                                                        dy = dy * vm_mb.unsqueeze(-1)
                                                    dy_by_sp.append((sp, uid_k, dy))
                                        if out.requires_grad:
                                            def _bh(grad: torch.Tensor) -> None:
                                                p_i = cur_p_box[0]
                                                gf = grad.detach().float()
                                                for sp, uid_k, dy in dy_by_sp:
                                                    dots = (gf * dy).sum(dim=-1, dtype=torch.float64)
                                                    a_unit_by_spec[sp][uid_k][p_i, c0 + i : c0 + j] += (
                                                        dots.reshape(bs_cur, -1).sum(dim=1).cpu().numpy()
                                                    )
                                            out.register_hook(_bh)
                                    return _fh
                                handles.append(mod_l.register_forward_hook(_make_dense_hook(entries_l)))

                            if has_fused_ex and ex_mod is not None:
                                def _ex_fh(_m, args, kwargs, out):
                                    xh, ti, tw = extract_experts_inputs(args, kwargs)
                                    if xh is not None and ti is not None and tw is not None:
                                        ex_cap.append((xh.detach(), ti.detach(), tw.detach()))
                                        if cnt_acc is not None and e_dn_acc is not None and e_gu_acc is not None and w_dn_col_e is not None:
                                            _accumulate_free_routing_energy(
                                                ex_mod, xh.detach(), ti.detach(), tw.detach(),
                                                c_dom_ids[i:j], n_experts, cnt_acc, e_dn_acc, e_gu_acc, w_dn_col_e,
                                                valid_mask=c_vm_dev[i:j, :Si],
                                            )
                                    if out.requires_grad:
                                        out.register_hook(lambda g: g_ex_mb.append(g.detach()))
                                handles.append(ex_mod.register_forward_hook(_ex_fh, with_kwargs=True))

                            if rtap is not None:
                                rtap.reset_chunk()
                            prev_det = torch.are_deterministic_algorithms_enabled()
                            prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
                            try:
                                # Force deterministic FlashAttention backward (eliminates dQ atomicAdd drift).
                                if dev.type == "cuda":
                                    torch.use_deterministic_algorithms(True, warn_only=False)
                                with torch.enable_grad():
                                    yb = run_app(arch, lmod, l_i, xb, c_ids[i:j, :Si], app_idx, is_looped)
                                ex_out_dim = int(ex_mod.down_proj.shape[1]) if (has_fused_ex and ex_mod is not None) else int(arch.D)
                                g_ex_all = (
                                    torch.zeros((n_probes, bs_cur, Si, ex_out_dim), dtype=dtype, device=dev)
                                    if (has_fused_ex and ex_cap) else None
                                )
                                for p_idx in range(n_probes):
                                    cur_p_box[0] = p_idx
                                    g_ex_mb.clear()
                                    (dx,) = torch.autograd.grad(
                                        yb, (xb,), grad_outputs=G_cur[p_idx, i:j, :Si],
                                        retain_graph=(p_idx < n_probes - 1),
                                    )
                                    G_cur[p_idx, i:j, :Si].copy_(dx)
                                    if Si < Sc:
                                        G_cur[p_idx, i:j, Si:].zero_()
                                    if g_ex_all is not None and g_ex_mb:
                                        g_ex_all[p_idx].copy_(g_ex_mb[0].reshape(bs_cur, Si, -1))
                                    del dx
                            finally:
                                if dev.type == "cuda":
                                    torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
                                for h in handles:
                                    h.remove()
                            if rtap is not None:
                                rtap.accumulate(route_counts, l_i, row_domains[c0 + i : c0 + j], n_experts, valid_mask=c_vm[i:j, :Si])

                            if not torch.isfinite(G_cur[:, i:j, :Si]).all():
                                raise FisherSensitivityError(f"non-finite backward gradient at layer {l_i} app {app_idx}")

                            # Score fused 3D MoE experts (both gate_up & down units + per-expert Fisher)
                            if has_fused_ex and ex_mod is not None and ex_cap and g_ex_all is not None:
                                with torch.no_grad():
                                    xh, ti, tw = ex_cap[0]
                                    x_flat = xh.reshape(-1, xh.shape[-1])
                                    idx_flat = ti.reshape(-1, ti.shape[-1])
                                    wts_flat = tw.reshape(-1, tw.shape[-1])
                                    T_mb, K_top = int(idx_flat.shape[0]), int(idx_flat.shape[-1])
                                    flat_e = idx_flat.reshape(-1).long()
                                    order = torch.argsort(flat_e, stable=True)
                                    counts = torch.bincount(flat_e, minlength=n_experts)[:n_experts]
                                    offs = torch.cumsum(counts, 0).to(torch.int32)
                                    tok_sorted = order // K_top
                                    wts_sorted = wts_flat.reshape(-1).index_select(0, order)
                                    exp_sorted = flat_e.index_select(0, order)
                                    x_sorted = x_flat.index_select(0, tok_sorted)
                                    row_of_tok = torch.arange(bs_cur, device=dev).unsqueeze(1).expand(bs_cur, Si).reshape(-1)
                                    row_sorted = row_of_tok.index_select(0, tok_sorted)
                                    vm_sorted = c_vm_dev[i:j, :Si].reshape(-1).index_select(0, tok_sorted)
                                    dom_sorted = dom_of_row[i:j].index_select(0, row_sorted)

                                    # Record valid per-domain expert hits
                                    v_pos = torch.nonzero(vm_sorted, as_tuple=False).squeeze(-1)
                                    if int(v_pos.numel()) > 0:
                                        dh_key = dom_sorted.index_select(0, v_pos) * n_experts + exp_sorted.index_select(0, v_pos)
                                        dh_cnt = torch.bincount(dh_key, minlength=len(domains) * n_experts).view(len(domains), n_experts).cpu().numpy()
                                        for di, dom in enumerate(domains):
                                            if ls not in exp_hits_dom_acc[dom]:
                                                exp_hits_dom_acc[dom][ls] = np.zeros(n_experts, dtype=np.int64)
                                            exp_hits_dom_acc[dom][ls] += dh_cnt[di]

                                    W_gu_clean = ex_mod.gate_up_proj.data
                                    W_dn_clean = ex_mod.down_proj.data
                                    y_clean_s = _eval_fused_experts_sorted(
                                        ex_mod, x_sorted, W_gu_clean, W_dn_clean, offs, wts_sorted, counts,
                                    )
                                    g_flat = g_ex_all.reshape(n_probes, T_mb, -1)
                                    bkey_1d = exp_sorted * bs_cur + row_sorted
                                    de_key_1d = dom_sorted * n_experts + exp_sorted
                                    vm_f_s = vm_sorted.float()

                                    for kind_k, uid_k, is_gu in (("gate_up", gu_uid, True), ("down", dn_uid, False)):
                                        if uid_k is None:
                                            continue
                                        pid_k = expert_units[uid_k][1]
                                        for sp in specs:
                                            Wq = spec_w_by_pid[pid_k][sp]
                                            y_q_s = _eval_fused_experts_sorted(
                                                ex_mod, x_sorted,
                                                Wq if is_gu else W_gu_clean,
                                                W_dn_clean if is_gu else Wq,
                                                offs, wts_sorted, counts,
                                            )
                                            delta_s = (y_q_s - y_clean_s).float()
                                            del y_q_s
                                            n_slots = int(tok_sorted.numel())
                                            dots = torch.empty((n_probes, n_slots), dtype=torch.float32, device=dev)
                                            for s0 in range(0, n_slots, 16384):
                                                s1 = min(n_slots, s0 + 16384)
                                                tc = tok_sorted[s0:s1]
                                                dc = delta_s[s0:s1]
                                                vc = vm_f_s[s0:s1]
                                                for p_idx in range(n_probes):
                                                    ga = g_flat[p_idx].index_select(0, tc).float()
                                                    dots[p_idx, s0:s1] = (ga * dc).sum(dim=-1) * vc
                                            del delta_s

                                            # Signed coherent per-expert per-row [P, E, bs_cur] (deterministic FP64, zero atomicAdd)
                                            a_er_np = _det_scatter_add_2d_f64(
                                                n_probes, n_experts * bs_cur, bkey_1d, dots.double()
                                            ).reshape(n_probes, n_experts, bs_cur)
                                            # Layer total coherent per-row: sum over experts -> add to signed a_unit!
                                            a_unit_by_spec[sp][uid_k][:, c0 + i : c0 + j] += a_er_np.sum(axis=1)

                                            if sp == ref_spec:
                                                if eff_exp_accum == "coherent":
                                                    if ls not in exp_signed_coh[kind_k]:
                                                        exp_signed_coh[kind_k][ls] = np.zeros((n_probes, n_experts, B), dtype=np.float64)
                                                    exp_signed_coh[kind_k][ls][:, :, c0 + i : c0 + j] += a_er_np
                                                else:
                                                    inc_np = _det_scatter_add_2d_f64(
                                                        n_probes, len(domains) * n_experts, de_key_1d, dots.double().pow(2)
                                                    ).reshape(n_probes, len(domains), n_experts).mean(axis=0)
                                                    for di, dom in enumerate(domains):
                                                        if ls not in exp_incoh_dom_acc[kind_k][dom]:
                                                            exp_incoh_dom_acc[kind_k][dom][ls] = np.zeros(n_experts, dtype=np.float64)
                                                        exp_incoh_dom_acc[kind_k][dom][ls] += inc_np[di]
                                                    del inc_np
                                            del dots, a_er_np
                                    del y_clean_s, g_flat, g_ex_all
                            del xb, yb

                        if has_fused_ex and cnt_acc is not None and e_dn_acc is not None and e_gu_acc is not None:
                            cnt_c = cnt_acc.cpu().tolist()
                            dn_c = e_dn_acc.cpu().tolist()
                            gu_c = e_gu_acc.cpu().tolist()
                            for di, dom in enumerate(domains):
                                prev_c = route_counts[dom].get(ls)
                                add_c = [int(cnt_c[e][di]) for e in range(n_experts)]
                                route_counts[dom][ls] = [a + b for a, b in zip(prev_c, add_c)] if prev_c else add_c
                                routed_energy["counts"][dom][ls] = list(route_counts[dom][ls])
                                prev_dn = routed_energy["down"][dom].get(ls)
                                add_dn = [float(dn_c[e][di]) for e in range(n_experts)]
                                routed_energy["down"][dom][ls] = [a + b for a, b in zip(prev_dn, add_dn)] if prev_dn else add_dn
                                prev_gu = routed_energy["gate_up"][dom].get(ls)
                                add_gu = [float(gu_c[e][di]) for e in range(n_experts)]
                                routed_energy["gate_up"][dom][ls] = [a + b for a, b in zip(prev_gu, add_gu)] if prev_gu else add_gu
                        if rtap is not None:
                            rtap.remove()
                        release_layer_mod(arch, lmod)
                        del lmod, x_app_all, spec_w_by_pid
                del G_cur
                if dev.type == "cuda":
                    free_cuda_mem(dev, collect_gc=False)
            del W_head, head_dW
        finally:
            if prefetcher is not None:
                prefetcher.close()
            if own_pool is not None:
                own_pool.shutdown(wait=True)
            if arch is not None:
                del arch
            gc.collect()
            if dev.type == "cuda":
                free_cuda_mem(dev, collect_gc=False)

    # Finalize per-expert domain sums (squaring coherent exp_signed_coh ONLY AFTER all loop visits!)
    if is_moe:
        exp_fisher_dom = {"gate_up": {d: {} for d in domains}, "down": {d: {} for d in domains}}
        exp_hits_dom = exp_hits_dom_acc
        if eff_exp_accum == "coherent":
            for kind_k in ("gate_up", "down"):
                for ls, a_peb in exp_signed_coh[kind_k].items():
                    sq_eb = (a_peb ** 2).mean(axis=0)  # [E, B]
                    for d in domains:
                        d_mask = np.array([rd == d for rd in row_domains], dtype=bool)
                        if bool(np.any(d_mask)):
                            exp_fisher_dom[kind_k][d][ls] = sq_eb[:, d_mask].sum(axis=1)
        else:
            exp_fisher_dom = exp_incoh_dom_acc

    out_path.mkdir(parents=True, exist_ok=True)
    if sh_num > 1:
        shard_doc: dict[str, Any] = {
            "format": FISHER_SHARD_SCHEMA,
            "schema": FISHER_SHARD_SCHEMA,
            "fitq_format": "2.0-dev",
            "method": FISHER_METHOD,
            "model": str(model_path),
            "shard": int(sh_idx),
            "num_shards": int(sh_num),
            "rows": int(B),
            "seq_len": int(S),
            "probes": int(n_probes),
            "seed": int(seed),
            "ref_spec": ref_spec,
            "specs": list(specs),
            "within_layer_mode": within_layer_mode,
            "expert_accum_mode": eff_exp_accum,
            "eb_k0": float(eb_k0),
            "n_layers": int(n_layers),
            "n_experts": int(n_experts),
            "domains": domains,
            **({"distinct_sessions": int(manifest_distinct_sessions)} if manifest_distinct_sessions else {}),
            **({"domain_weights": manifest_domain_weights} if manifest_domain_weights is not None else {}),
            "domain_weighting": dw_mode,
            "row_domains": row_domains,
            "row_session_ids": row_session_ids,
            "row_global_ids": my_pos,
            "row_scored_tokens": [int(round(x)) for x in row_scored_tokens.tolist()],
            "kl_mask": kl_summary,
            "unit_uids": [u.uid for u in units_meta],
            "has_head": bool(head_unit is not None),
            "a_unit_by_spec": {
                sp: {uid: arr.tolist() for uid, arr in by_u.items()}
                for sp, by_u in a_unit_by_spec.items()
            },
            "a_head_by_spec": (
                {sp: arr.tolist() for sp, arr in a_head_by_spec.items()}
                if a_head_by_spec is not None else None
            ),
            "route_counts": route_counts if is_moe else None,
            "routed_energy": routed_energy if (is_moe and has_routed_energy) else None,
            "exp_fisher_dom": (
                {
                    k: {d: {ls: arr.tolist() for ls, arr in by_l.items()} for d, by_l in by_d.items()}
                    for k, by_d in (exp_fisher_dom or {}).items()
                }
                if is_moe else None
            ),
            "exp_hits_dom": (
                {d: {ls: arr.tolist() for ls, arr in by_l.items()} for d, by_l in (exp_hits_dom or {}).items()}
                if is_moe else None
            ),
        }
        sp_path = out_path / f"shard_{sh_idx}_of_{sh_num}.json"
        atomic_write_json(sp_path, shard_doc, indent=2, sort_keys=True, trailing_newline=True)
        return {"path": str(sp_path), "document": shard_doc}

    doc = _finalize_fisher_document(
        model_path=str(model_path),
        units_meta=units_meta,
        head_unit=head_unit,
        specs=specs,
        ref_spec=ref_spec,
        domains=domains,
        row_domains=row_domains,
        row_scored_tokens=row_scored_tokens,
        a_unit_by_spec=a_unit_by_spec,
        a_head_by_spec=a_head_by_spec,
        route_counts=route_counts if is_moe else None,
        routed_energy=routed_energy if (is_moe and has_routed_energy) else None,
        exp_fisher_dom=exp_fisher_dom if is_moe else None,
        exp_hits_dom=exp_hits_dom if is_moe else None,
        n_layers=n_layers,
        n_experts=n_experts,
        n_probes=n_probes,
        seq_len=S,
        seed=seed,
        within_layer_mode=within_layer_mode,
        expert_accum_mode=eff_exp_accum,
        eb_k0=eb_k0,
        kl_mask_summary=kl_summary,
        domain_weights=manifest_domain_weights,
        distinct_sessions=manifest_distinct_sessions,
        domain_weighting=dw_mode,
        row_session_ids=row_session_ids,
    )
    target_p = out_path / "sensitivity.json"
    atomic_write_json(target_p, doc, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(target_p), "document": doc}


def merge_fisher_shards(shard_inputs: list[str | Path], out_dir: Path | str) -> dict[str, Any]:
    """Exact CPU-staged reduction of sharded Fisher sensitivity outputs into ``out_dir/sensitivity.json``."""
    docs: list[dict[str, Any]] = []
    for raw in shard_inputs:
        p = Path(raw)
        if p.is_dir():
            cands = sorted(p.glob("shard_*_of_*.json")) or sorted(p.glob("*.json"))
            if not cands:
                raise FisherSensitivityError(f"merge_fisher_shards: no shard JSON found in {p}")
            p = cands[0]
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise FisherSensitivityError(f"merge_fisher_shards: unreadable {p}: {e}") from None
        if not isinstance(doc, dict) or doc.get("schema") != FISHER_SHARD_SCHEMA:
            raise FisherSensitivityError(f"merge_fisher_shards: {p} has unexpected schema {doc.get('schema') if isinstance(doc, dict) else None!r}")
        docs.append(doc)
    if not docs:
        raise FisherSensitivityError("merge_fisher_shards: no shard files provided")

    docs.sort(key=lambda d: int(d.get("shard", 0)))
    ref = docs[0]
    n_expected = int(ref.get("num_shards") or len(docs))
    seen_ids = [int(d.get("shard", -1)) for d in docs]
    if seen_ids != list(range(n_expected)):
        raise FisherSensitivityError(f"merge_fisher_shards: expected shard IDs 0..{n_expected - 1}, got {seen_ids}")

    specs = list(ref["specs"])
    ref_spec = str(ref["ref_spec"])
    n_probes = int(ref["probes"])
    n_layers = int(ref["n_layers"])
    n_experts = int(ref["n_experts"])
    unit_uids = list(ref["unit_uids"])
    has_head = bool(ref.get("has_head"))
    domains = sorted({d for doc in docs for d in (doc.get("domains") or [])})

    for doc in docs[1:]:
        for k in (
            "model", "ref_spec", "specs", "probes", "seed", "seq_len", "n_layers", "n_experts",
            "unit_uids", "has_head", "within_layer_mode", "expert_accum_mode", "eb_k0",
            "domain_weights", "domain_weighting", "kl_mask",
        ):
            if doc.get(k) != ref.get(k):
                raise FisherSensitivityError(f"merge_fisher_shards: shard {doc.get('shard')} mismatch on {k!r}")

    # Concatenate rows in deterministic global_row_id order!
    row_records: list[tuple[int, int, int]] = []
    for di, doc in enumerate(docs):
        for loc_r, gid in enumerate(doc.get("row_global_ids") or []):
            row_records.append((int(gid), di, loc_r))
    row_records.sort(key=lambda t: t[0])
    total_rows = len(row_records)
    gids_sorted = [t[0] for t in row_records]
    if len(set(gids_sorted)) != total_rows:
        raise FisherSensitivityError("merge_fisher_shards: duplicate row_global_ids across shards")
    if total_rows > 0 and gids_sorted != list(range(total_rows)):
        raise FisherSensitivityError(
            f"merge_fisher_shards: incomplete global row coverage (expected 0..{total_rows - 1}, got min={gids_sorted[0]}, max={gids_sorted[-1]})"
        )

    row_domains: list[str] = []
    row_session_ids_merged: list[str] = []
    row_scored_tokens = np.zeros(total_rows, dtype=np.float64)
    a_unit_by_spec: dict[str, dict[str, np.ndarray]] = {
        sp: {uid: np.zeros((n_probes, total_rows), dtype=np.float64) for uid in unit_uids} for sp in specs
    }
    a_head_by_spec: dict[str, np.ndarray] | None = (
        {DEFAULT_HEAD_SPEC: np.zeros((n_probes, total_rows), dtype=np.float64)} if has_head else None
    )

    for out_r, (gid, di, loc_r) in enumerate(row_records):
        doc = docs[di]
        row_domains.append(str(doc["row_domains"][loc_r]))
        rsids = doc.get("row_session_ids")
        if isinstance(rsids, list) and loc_r < len(rsids):
            row_session_ids_merged.append(str(rsids[loc_r]))
        else:
            row_session_ids_merged.append(f"row_{gid}")
        row_scored_tokens[out_r] = float(doc["row_scored_tokens"][loc_r])
        for sp in specs:
            for uid in unit_uids:
                mat = doc["a_unit_by_spec"][sp][uid]
                for p_i in range(n_probes):
                    a_unit_by_spec[sp][uid][p_i, out_r] = float(mat[p_i][loc_r])
        if a_head_by_spec is not None and isinstance(doc.get("a_head_by_spec"), dict):
            hmat = doc["a_head_by_spec"][DEFAULT_HEAD_SPEC]
            for p_i in range(n_probes):
                a_head_by_spec[DEFAULT_HEAD_SPEC][p_i, out_r] = float(hmat[p_i][loc_r])

    is_moe = n_experts > 1
    route_counts: dict[str, dict[str, list[int]]] | None = ({d: {} for d in domains} if is_moe else None)
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] | None = None
    exp_fisher_dom: dict[str, dict[str, dict[str, np.ndarray]]] | None = (
        {"gate_up": {d: {} for d in domains}, "down": {d: {} for d in domains}} if is_moe else None
    )
    exp_hits_dom: dict[str, dict[str, np.ndarray]] | None = ({d: {} for d in domains} if is_moe else None)

    if is_moe:
        assert route_counts is not None and exp_fisher_dom is not None and exp_hits_dom is not None
        has_re = any(isinstance(d.get("routed_energy"), dict) for d in docs)
        if has_re:
            routed_energy = {sec: {d: {} for d in domains} for sec in ("gate_up", "down", "counts")}
        for doc in docs:
            for d, by_l in (doc.get("route_counts") or {}).items():
                for ls, vec in (by_l or {}).items():
                    prev = route_counts.setdefault(d, {}).get(str(ls))
                    cur = [int(x) for x in vec]
                    route_counts[d][str(ls)] = [a + b for a, b in zip(prev, cur)] if prev else cur
            if routed_energy is not None and isinstance(doc.get("routed_energy"), dict):
                for sec in ("gate_up", "down", "counts"):
                    for d, by_l in (doc["routed_energy"].get(sec) or {}).items():
                        for ls, vec in (by_l or {}).items():
                            prev = routed_energy[sec].setdefault(d, {}).get(str(ls))
                            cur = [int(x) if sec == "counts" else float(x) for x in vec]
                            routed_energy[sec][d][str(ls)] = [a + b for a, b in zip(prev, cur)] if prev else cur
            if isinstance(doc.get("exp_fisher_dom"), dict):
                for kind_k in ("gate_up", "down"):
                    for d, by_l in (doc["exp_fisher_dom"].get(kind_k) or {}).items():
                        for ls, vec in (by_l or {}).items():
                            arr = np.asarray(vec, dtype=np.float64)
                            prev_a = exp_fisher_dom[kind_k].setdefault(d, {}).get(str(ls))
                            exp_fisher_dom[kind_k][d][str(ls)] = (prev_a + arr) if prev_a is not None else arr.copy()
            if isinstance(doc.get("exp_hits_dom"), dict):
                for d, by_l in doc["exp_hits_dom"].items():
                    for ls, vec in (by_l or {}).items():
                        arr = np.asarray(vec, dtype=np.int64)
                        prev_a = exp_hits_dom.setdefault(d, {}).get(str(ls))
                        exp_hits_dom[d][str(ls)] = (prev_a + arr) if prev_a is not None else arr.copy()

    dummy_units = [AllocUnit(uid, 0, "mlp", (uid,), 1, 1, 1.0) for uid in unit_uids]
    dummy_head = AllocUnit("head", -1, "lm_head", ("lm_head",), 1, 1, 1.0) if has_head else None
    merged = _finalize_fisher_document(
        model_path=str(ref["model"]),
        units_meta=dummy_units,
        head_unit=dummy_head,
        specs=specs,
        ref_spec=ref_spec,
        domains=domains,
        row_domains=row_domains,
        row_scored_tokens=row_scored_tokens,
        a_unit_by_spec=a_unit_by_spec,
        a_head_by_spec=a_head_by_spec,
        route_counts=route_counts,
        routed_energy=routed_energy,
        exp_fisher_dom=exp_fisher_dom,
        exp_hits_dom=exp_hits_dom,
        n_layers=n_layers,
        n_experts=n_experts,
        n_probes=n_probes,
        seq_len=int(ref.get("seq_len") or 0),
        seed=int(ref.get("seed") or 0),
        within_layer_mode=str(ref.get("within_layer_mode") or DEFAULT_WITHIN_LAYER_MODE),
        expert_accum_mode=str(ref.get("expert_accum_mode") or "incoherent"),
        eb_k0=float(ref["eb_k0"] if ref.get("eb_k0") is not None else DEFAULT_EB_K0),
        kl_mask_summary=ref.get("kl_mask"),
        domain_weights=ref.get("domain_weights"),
        distinct_sessions=(int(ref["distinct_sessions"]) if ref.get("distinct_sessions") else None),
        domain_weighting=str(ref.get("domain_weighting") or "session"),
        row_session_ids=row_session_ids_merged,
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_p = out_path / "sensitivity.json"
    atomic_write_json(target_p, merged, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(target_p), "document": merged}


# ---------------------------------------------------------------------------------------------------- CLI
def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fitq.budget.fisher_sens", description=__doc__)
    p.add_argument("--model", default=None)
    p.add_argument("--text", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpus", default=None, help="Multi-GPU row sharding IDs (e.g. 0,1,2,3 or auto)")
    p.add_argument("--model-settings", default=None)
    p.add_argument("--format", default="2.0-dev", choices=["2.0-dev", "2.0"])
    p.add_argument("--max-rows", type=int, default=DEFAULT_ROWS)
    p.add_argument("--max-tokens", default=str(DEFAULT_MAX_TOKENS))
    p.add_argument("--probes", type=int, default=DEFAULT_PROBES)
    p.add_argument("--ref-spec", default=DEFAULT_REF_SPEC, choices=list(PROBE_SPECS_20.keys()))
    p.add_argument("--multi-specs", nargs="+", default=None, choices=list(PROBE_SPECS_20.keys()))
    p.add_argument("--within-layer-mode", default=DEFAULT_WITHIN_LAYER_MODE, choices=list(VALID_WITHIN_LAYER_MODES))
    p.add_argument("--expert-accum", default=DEFAULT_EXPERT_ACCUM_MODE, choices=list(VALID_EXPERT_ACCUM_MODES))
    p.add_argument("--eb-k0", type=float, default=DEFAULT_EB_K0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", default=None, metavar="I/N")
    p.add_argument("--merge", nargs="+", default=None, metavar="SHARD")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"])
    p.add_argument("--offload-expert-chunk", type=int, default=None)
    p.add_argument("--expert-source", default="auto", choices=["auto", "mmap", "copy"])
    p.add_argument("--max-host-ram", default=None)
    p.add_argument("--single-node", action="store_true")
    p.add_argument("--domain-weighting", default="session", choices=["session", "auto", "off"])
    return p


def _parse_max_host_ram_arg(raw: Any) -> int | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = int(str(raw).strip())
    except ValueError:
        raise FisherSensitivityError(f"--max-host-ram must be a positive integer byte count, got {raw!r}") from None
    if val <= 0:
        raise FisherSensitivityError(f"--max-host-ram must be > 0, got {raw!r}")
    return val


def _run_multigpu_cli(a: argparse.Namespace) -> int:
    from fitq.convert.runtime.subprocess_orch import parse_gpus, run_parallel_shard_merge

    max_host_ram_b = _parse_max_host_ram_arg(a.max_host_ram)
    gpus = parse_gpus(a.gpus, error_cls=FisherSensitivityError)
    if len(gpus) <= 1:
        dev = "cuda:0" if gpus else a.device
        res = run_fisher_sensitivity(
            a.model, a.text, a.out, device=dev, model_settings=a.model_settings,
            max_rows=a.max_rows, max_tokens=a.max_tokens, n_probes=a.probes,
            ref_spec=a.ref_spec, multi_specs=a.multi_specs,
            within_layer_mode=a.within_layer_mode, expert_accum_mode=a.expert_accum,
            eb_k0=a.eb_k0, seed=a.seed,
            offload_experts=a.offload_experts, offload_expert_chunk=a.offload_expert_chunk,
            expert_source=a.expert_source, max_host_ram_bytes=max_host_ram_b,
            single_node=a.single_node, domain_weighting=a.domain_weighting,
        )
        print(f"[fitq fisher_sens] saved {res['path']} ({res['document']['rows']} rows, P={a.probes})", flush=True)
        return 0

    out_p = Path(a.out)
    n_g = len(gpus)
    base_av = [
        "--model", str(a.model), "--text", str(a.text), "--device", "cuda:0",
        "--max-rows", str(a.max_rows), "--max-tokens", str(a.max_tokens),
        "--probes", str(a.probes), "--ref-spec", str(a.ref_spec),
        "--within-layer-mode", str(a.within_layer_mode), "--expert-accum", str(a.expert_accum),
        "--eb-k0", str(a.eb_k0), "--seed", str(a.seed),
    ]
    if a.multi_specs:
        base_av += ["--multi-specs", *a.multi_specs]
    if a.model_settings:
        base_av += ["--model-settings", str(a.model_settings)]
    if a.offload_experts != "auto":
        base_av += ["--offload-experts", str(a.offload_experts)]
    if a.offload_expert_chunk is not None:
        base_av += ["--offload-expert-chunk", str(a.offload_expert_chunk)]
    if a.expert_source != "auto":
        base_av += ["--expert-source", str(a.expert_source)]
    if max_host_ram_b is not None:
        base_av += ["--max-host-ram", str(max_host_ram_b)]
    if a.single_node:
        base_av.append("--single-node")
    if a.domain_weighting != "session":
        base_av += ["--domain-weighting", str(a.domain_weighting)]

    shards, shard_dirs = [], []
    for idx_g, gid in enumerate(gpus):
        sdir = out_p / f"shard_{idx_g}"
        shard_dirs.append(str(sdir))
        shards.append({
            "gpu": gid, "out": str(sdir), "shard": f"{idx_g}/{n_g}",
            "argv": [*base_av, "--out", str(sdir), "--shard", f"{idx_g}/{n_g}"],
        })
    stage = {
        "name": "sensitivity",
        "module": "fitq.budget.fisher_sens",
        "multi_gpu": {
            "mode": "shard_merge",
            "gpus": list(gpus),
            "shards": shards,
            "merge_argv": ["--merge", *shard_dirs, "--out", str(out_p)],
        },
    }
    return int(run_parallel_shard_merge(stage, error_cls=FisherSensitivityError))


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.merge:
            res = merge_fisher_shards(a.merge, a.out)
            doc = res["document"]
            print(
                f"[fitq fisher_sens] merged {len(a.merge)} shards ({doc['rows']} rows, P={doc['probes']}) -> {res['path']}",
                flush=True,
            )
            return 0
        if not a.model or not a.text:
            raise FisherSensitivityError("--model and --text are required unless --merge is given")
        if a.gpus and not a.shard:
            return _run_multigpu_cli(a)
        max_host_ram_b = _parse_max_host_ram_arg(a.max_host_ram)
        res = run_fisher_sensitivity(
            a.model, a.text, a.out, device=a.device, model_settings=a.model_settings,
            max_rows=a.max_rows, max_tokens=a.max_tokens, n_probes=a.probes,
            ref_spec=a.ref_spec, multi_specs=a.multi_specs,
            within_layer_mode=a.within_layer_mode, expert_accum_mode=a.expert_accum,
            eb_k0=a.eb_k0, seed=a.seed, shard=a.shard,
            offload_experts=a.offload_experts, offload_expert_chunk=a.offload_expert_chunk,
            expert_source=a.expert_source, max_host_ram_bytes=max_host_ram_b,
            single_node=a.single_node, domain_weighting=a.domain_weighting,
        )
        doc = res["document"]
        print(
            f"[fitq fisher_sens] saved {res['path']} ({doc['rows']} rows, P={doc['probes']}, ref={doc['ref_spec']})",
            flush=True,
        )
        return 0
    except Exception as e:
        print(f"fitq fisher_sens: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main
    run_stage_main(main)
