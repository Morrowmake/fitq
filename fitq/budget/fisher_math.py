# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Pure-math primitives, document finalization, and shard reduction for 1-Bwd Hutchinson-Fisher sensitivity.

Split from ``fitq/budget/fisher_sens.py`` so pure-math helpers, Empirical-Bayes shrinkage,
domain/session aggregation, and CPU shard reduction can be imported without pulling in the
streaming CUDA/autograd pass (breaking circular imports with ``modes.py`` and ``fisher_stage.py``).
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import numpy as np

from fitq._lazy import lazy_torch, lazy_torch_functional

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as F
else:
    torch: Any = lazy_torch()
    F: Any = lazy_torch_functional()

from fitq.budget.inspect_model import AllocUnit
from fitq.budget.probe_math import (
    HEAD_ALLOWED_20,
    HEAD_STANDIN_CALIB_20,
    PROBE_SPECS_20,
    width_mse_map,
    width_order_for,
)
from fitq.budget.sens_io import AutoSensitivityError
from fitq.convert.runtime.atomic import atomic_write_json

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
    with torch.no_grad():
        return _compute_head_fisher_probes_nograd(
            h_final, W_head, scored_mask,
            n_probes=n_probes, row_global_ids=row_global_ids, base_seed=base_seed,
            chunk_tokens=chunk_tokens, head_dW=head_dW, out_dtype=out_dtype, logits_fn=logits_fn,
        )


def _compute_head_fisher_probes_nograd(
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


def shrink_kl_pricing_enabled() -> bool:
    """Default-ON flag to price least-squares scale shrinkage ``c(w)^2 * K_l`` (opt-out via ``FITQ_SHRINK_KL_PRICING=0``)."""
    import os
    v = os.environ.get("FITQ_SHRINK_KL_PRICING", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def project_single_width_curve(
    kl_ref: float,
    ref_width: str = "fq3",
    *,
    fmt: str = "2.0",
    allowed_widths: tuple[str, ...] | None = None,
    shrink_kl: float | None = None,
    energy_preserving: bool = False,
) -> dict[str, float]:
    """Project a single measured Fisher KL at ``ref_width`` across all FITQ codes via ``codes_fitq20.json`` MSE ratios.

    When ``shrink_kl`` (``K_l = 0.5 * E[<g, y_layer>^2]``) is provided:
      - Under least-squares ``Q = (1 - m) W + N`` (``energy_preserving=False``):
        ``D_l(w) = F_noise * m(1 - m) + max(K_l, F_noise) * m^2``.
      - Under energy-preserving ``Q' = Q / sqrt(1 - m)`` (``energy_preserving=True``):
        noise variance returns to ``m`` and residual shrinkage drops to ``c = 1 - sqrt(1 - m)``, giving
        ``D_l(w) = F_noise * m + K_l * (1 - sqrt(1 - m))^2``.
    """
    w_mse = width_mse_map(fmt)
    w_order = allowed_widths if allowed_widths is not None else width_order_for(fmt)
    if ref_width not in w_mse:
        raise FisherSensitivityError(f"unknown reference width {ref_width!r} for format {fmt!r}")
    ref_val = float(kl_ref)
    if not math.isfinite(ref_val):
        raise FisherSensitivityError(f"non-finite Fisher KL value: {kl_ref!r}")
    base = max(0.0, ref_val)
    m_ref = max(float(w_mse[ref_width]), 1e-18)
    f_noise = base / m_ref
    sk_val: float | None = None
    if shrink_kl is not None:
        sk_f = float(shrink_kl)
        if not math.isfinite(sk_f):
            raise FisherSensitivityError(f"non-finite shrink Fisher KL value: {shrink_kl!r}")
        sk_val = max(0.0, sk_f) if energy_preserving else max(f_noise, max(0.0, sk_f))
    curve: dict[str, float] = {}
    run: float | None = None
    for w in w_order:
        mw = float(w_mse[w])
        if sk_val is None:
            v = base * (mw / m_ref)
        else:
            m_c = min(1.0, max(0.0, mw))
            if energy_preserving:
                c_eff = 1.0 - math.sqrt(max(0.0, 1.0 - m_c))
                v = f_noise * m_c + sk_val * (c_eff * c_eff)
            else:
                v = f_noise * m_c * (1.0 - m_c) + sk_val * (m_c * m_c)
        run = v if run is None else min(run, v)
        curve[w] = round(max(0.0, run), 10)
    return curve


def clamp_monotone_curve(curve: dict[str, float], *, fmt: str = "2.0") -> dict[str, float]:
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
    a_shrink_by_uid: dict[str, np.ndarray] | None = None,
    shrink_gated_uids: set[str] | list[str] | None = None,
    damage_scale: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-row signed Fisher scores + per-expert Fisher + EB shrinkage into ``fitq-sensitivity/2``."""
    use_session = str(domain_weighting).strip().lower() == "session"
    eff_session_ids = (
        [str(s) for s in row_session_ids]
        if (row_session_ids is not None and len(row_session_ids) == len(row_domains))
        else [f"row_{i}" for i in range(len(row_domains))]
    )
    ref_w = ref_width_for_spec(ref_spec)
    use_shrink_pricing = shrink_kl_pricing_enabled()
    from fitq.convert.trellis import energy_preserve_srow_enabled
    use_ep_srow = energy_preserve_srow_enabled()
    gated_set = set(shrink_gated_uids or ())
    m_ref_diag = max(float(width_mse_map("2.0")[ref_w]), 1e-18)
    shrink_diag: dict[str, dict[str, Any]] = {}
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
            sk_unit: float | None = None
            sk_dom: dict[str, float] = {}
            is_gated_u = uid in gated_set
            if a_shrink_by_uid is not None and uid in a_shrink_by_uid:
                sk_arr = a_shrink_by_uid[uid]
                sk_agg = aggregate_linear_macro_kl(
                    sk_arr, row_scored_tokens, row_domains, domain_weights=domain_weights,
                )
                if use_session:
                    sk_s = aggregate_session_kl(sk_arr, row_scored_tokens, eff_session_ids)
                    sk_val = float(sk_s["session_kl"])
                else:
                    sk_val = float(sk_agg["macro_kl"])
                sk_dom = {d: float(sk_agg["per_domain"].get(d, 0.0)) for d in domains}
                shrink_diag[uid] = {
                    "shrink_kl": round(sk_val, 10),
                    "alpha": round(sk_val * m_ref_diag / max(unit_score, 1e-30), 6),
                    "gated": bool(is_gated_u),
                }
                if use_shrink_pricing:
                    sk_unit = sk_val
            units_out[uid] = project_single_width_curve(
                unit_score, ref_w, fmt="2.0", shrink_kl=sk_unit, energy_preserving=use_ep_srow,
            )
            for d in domains:
                d_sk = sk_dom.get(d) if (use_shrink_pricing and uid in (a_shrink_by_uid or {})) else None
                domain_units[d][uid] = project_single_width_curve(
                    agg["per_domain"].get(d, 0.0), ref_w, fmt="2.0", shrink_kl=d_sk, energy_preserving=use_ep_srow,
                )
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
            w_mse = width_mse_map("2.0")
            w_ord = width_order_for("2.0")
            full_c: dict[str, float] = {}
            for w in w_ord:
                if w in raw_curve:
                    full_c[w] = raw_curve[w]
                else:
                    nw = min(raw_curve, key=lambda mw: abs(w_mse[mw] - w_mse[w]))
                    full_c[w] = raw_curve[nw] * (w_mse[w] / max(w_mse[nw], 1e-18))
            units_out[uid] = clamp_monotone_curve(full_c, fmt="2.0")
            for d in domains:
                dc: dict[str, float] = {}
                for w in w_ord:
                    if w in dom_raw[d]:
                        dc[w] = dom_raw[d][w]
                    else:
                        nw = min(dom_raw[d], key=lambda mw: abs(w_mse[mw] - w_mse[w]))
                        dc[w] = dom_raw[d][nw] * (w_mse[w] / max(w_mse[nw], 1e-18))
                domain_units[d][uid] = clamp_monotone_curve(dc, fmt="2.0")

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
        units_out["head"] = project_single_width_curve(head_kl6, "fq6", fmt="2.0", allowed_widths=HEAD_ALLOWED_20)
        for d in domains:
            h_d = max(0.0, float(agg_h["per_domain"].get(d, 0.0))) * HEAD_STANDIN_CALIB_20
            domain_units[d]["head"] = project_single_width_curve(h_d, "fq6", fmt="2.0", allowed_widths=HEAD_ALLOWED_20)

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

    fisher_units_backup: dict[str, dict[str, float]] | None = None
    ds_embed: dict[str, Any] | None = None
    ds_chaos_fallbacks: list[dict[str, Any]] = []
    if damage_scale is not None:
        from fitq.budget.damage_scale import apply_damage_scale_to_curves, compact_damage_scale_payload

        ds_embed = compact_damage_scale_payload(damage_scale)
        fisher_units_backup = {u: dict(c) for u, c in units_out.items()}
        ds_chaos_warnings: list[str] = []
        units_out = apply_damage_scale_to_curves(
            units_out,
            ds_embed,
            ref_width=ref_w,
            diagnostics_out=ds_chaos_fallbacks,
            warnings_out=ds_chaos_warnings,
        )
        for w_msg in ds_chaos_warnings:
            print(f"[fitq sensitivity] WARNING: {w_msg}", file=sys.stderr)

    return {
        "format": FISHER_SENS_SCHEMA,
        "schema": FISHER_SENS_SCHEMA,
        "fitq_format": "2.0",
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
        **({"fisher_units": fisher_units_backup, "damage_scale": ds_embed} if ds_embed is not None else {}),
        **({"damage_scale_chaos_fallbacks": ds_chaos_fallbacks} if ds_chaos_fallbacks else {}),
        "domain_units": domain_units,
        "domain_signed_diagnostics": domain_signed_diag,
        **({"shrink_kl_pricing": True} if use_shrink_pricing and shrink_diag else {}),
        **({"shrink_diagnostics": shrink_diag} if shrink_diag else {}),
        **({"route_counts": route_counts} if route_counts else {}),
        **({"routed_energy": routed_energy} if routed_energy else {}),
        **({"expert_fisher": expert_fisher_out} if expert_fisher_out is not None else {}),
    }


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

    from fitq.budget.shard_split import check_same_run, model_key

    check_same_run(docs, what="merge_fisher_shards", content=("model_sha256", "text_sha256"), sizes=("batch_sizes",))
    for doc in docs[1:]:
        for k in (
            *model_key(docs), "ref_spec", "specs", "probes", "seed", "seq_len", "n_layers", "n_experts",
            "unit_uids", "has_head", "within_layer_mode", "expert_accum_mode", "eb_k0",
            "domain_weights", "domain_weighting", "kl_mask", "damage_scale",
            "router_jacobian", "router_sigma_target_bpw",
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
    shrink_uids = sorted({uid for doc in docs for uid in (doc.get("a_shrink") or {}).keys()})
    a_shrink_by_uid: dict[str, np.ndarray] | None = (
        {uid: np.zeros((n_probes, total_rows), dtype=np.float64) for uid in shrink_uids} if shrink_uids else None
    )
    shrink_gated_uids: set[str] = {
        str(uid) for doc in docs for uid in (doc.get("shrink_gated_uids") or [])
    }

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
        if a_shrink_by_uid is not None and isinstance(doc.get("a_shrink"), dict):
            sdoc = doc["a_shrink"]
            for uid in shrink_uids:
                smat = sdoc.get(uid)
                if smat is not None:
                    for p_i in range(n_probes):
                        a_shrink_by_uid[uid][p_i, out_r] = float(smat[p_i][loc_r])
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
        a_shrink_by_uid=a_shrink_by_uid,
        shrink_gated_uids=shrink_gated_uids,
        damage_scale=(ref.get("damage_scale") if isinstance(ref.get("damage_scale"), dict) else None),
    )
    if isinstance(ref.get("router_jacobian"), dict):
        merged["router_jacobian"] = dict(ref["router_jacobian"])
    if isinstance(ref.get("router_sigma_target_bpw"), (int, float)) and not isinstance(ref.get("router_sigma_target_bpw"), bool):
        merged["router_sigma_target_bpw"] = float(ref["router_sigma_target_bpw"])
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_p = out_path / "sensitivity.json"
    atomic_write_json(target_p, merged, indent=2, sort_keys=True, trailing_newline=True)
    try:
        from fitq.convert.shared_experts import cleanup_shared_experts_at

        cleanup_dirs: set[Path] = {out_path}
        for raw in shard_inputs:
            p = Path(raw)
            cleanup_dirs.add(p.parent if p.is_dir() else p.parent.parent)
        for cdir in cleanup_dirs:
            cleanup_shared_experts_at(cdir)
    except Exception:
        pass
    return {"path": str(target_p), "document": merged}
