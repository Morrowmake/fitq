# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Stratified multi-domain per-unit sensitivity sweep for ``fitq quantize --quality max``.

Runs in FP32 with TF32 on CUDA, streaming one layer at a time with floor-cancelling 2-point low+high
Gaussian-clipped rotated stand-ins under smooth FP32 activations (``--sensitivity-mode 2pt-fp32``, default;
``1pt-legacy`` kept for A/B validation), role-separated anchor streams (``experts_down``, ``experts_gate_up``,
``attn``, ``mlp``), direct boundary end-to-end KL (``{0, 1, L-1}``), batched 3D MoE stand-ins, adaptive MoE
routing coverage, per-expert routed perturbation energy, multi-GPU sharding (``--shard I/N`` +
``--clean-cache``), and deterministic merging (``--merge``).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import gc
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from fitq.budget import automap
from fitq.budget.probe_math import (
    ADAPTIVE_ROUTE_DEAD_EXPERT_CONSECUTIVE,
    ADAPTIVE_ROUTE_DEAD_EXPERT_SPEARMAN,
    ADAPTIVE_ROUTE_MIN_HITS,
    ADAPTIVE_ROUTE_SPEARMAN_TARGET,
    ADAPTIVE_ROUTE_TAIL_FRAC,
    AutoSensitivityError,
    CLEAN_CACHE_FORMAT,
    CLEAN_ROUTE_FORMAT,
    CLEAN_SHARD_FORMAT,
    DEFAULT_PROBE_PAIR,
    DEFAULT_SENSITIVITY_MODE,
    GAMMA_DEFAULT,
    GAMMA_MAX,
    GAMMA_MIN,
    PROBE_PAIRS,
    PROBE_SPECS,
    ROLE_GROUPS_2PT,
    SENSITIVITY_MODES,
    SHARD_FORMAT,
    TRUNK_PROBE_BITS,
    _AdaptiveRoutingStopper,
    _DTYPE_BY_STR,
    _OverlayHist,
    _ReadOnlyCleanStore,
    _TensorSpillStore,
    _assemble_sensitivity_doc,
    _assemble_sensitivity_doc_2pt,
    _assign_shard_work,
    _average_ranks,
    _clean_cache_sig,
    _combine_domain_curves,
    _curve_from_2pt,
    _curve_from_probe,
    _empty_probe_state,
    _fadvise_dontneed,
    _interp_map_kl_by_regime,
    _layer_regimes,
    _median_pos,
    _merge_probe_state,
    _order_probe_units,
    _parse_standin_expert_batch_env,
    _probe_spec_for_unit,
    _read_raw_tensor_slice,
    _rht_signs_batched,
    _role_group_of_unit,
    _rotated_standin,
    _rotated_standin_2d,
    _rotated_standin_3d,
    _rotated_standin_clipped,
    _rotated_standin_detail,
    _rotated_standin_multi_detail,
    _routing_tail_under_hits_median,
    _routing_usage_weights_by_layer,
    _select_anchor_layers,
    _serialize_probe_state,
    _sorted_width_keys,
    _spearman_rank_corr,
    _sublayer_of_role,
    _sublayer_of_uid,
    _write_clean_bin,
    _write_raw_tensor_bin,
    _write_sensitivity_json,
    accumulate_route_counts,
    enumerate_layer_stream_items,
    merge_clean_shards,
    merge_shards,
    parse_row_slice,
    plan_stream_waves,
    pwrite_raw_tensor_rows,
    resolve_stream_wave_size,
)
from fitq.budget.rules import WIDTH_MSE, WIDTH_ORDER, preset_role_ratio
from fitq.convert.a8 import a8_layer_context, head_a8_rht, quantize_activation_a8_orig_basis
from fitq.convert.runner import (
    LayerPrefetcher as _LayerPrefetcher,
    RoutingTap,
    apply_expert_gate as _apply_expert_gate,
    arch_schedule_info,
    available_host_ram_bytes as _available_host_ram_bytes,
    check_cold_expert_coverage as _check_cold_expert_coverage,
    extract_experts_inputs as _extract_experts_inputs,
    free_cuda_mem as _runner_free_cuda_mem,
    looped_vram_reserve_gib as _looped_vram_reserve_gib,
    ple_ctx as _runner_ple_ctx,
    proportional_vram_reserve_gib as _proportional_vram_reserve_gib,
    resolve_unit_params,
    run_app as _run_app,
    same_device as _same_device,
    vram_budget_bytes as _vram_budget_bytes,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.sources import load_valid_mask as _load_valid_mask
from fitq.text.kl_mask import (
    effective_window_thresholds as _effective_window_thresholds,
    infer_kl_mask_from_tokens as _infer_kl_mask_from_tokens,
    kl_mask_sha256 as _kl_mask_sha256,
    load_or_infer_kl_mask as _load_or_infer_kl_mask,
    select_chat_window_start as _select_chat_window_start,
    summarize_kl_mask as _summarize_kl_mask,
)
from fitq.text.schema import (
    extract_row_domains as _extract_row_domains,
    stratified_row_indices as _stratified_row_indices,
)

SENSITIVITY_FORMAT = "fitq-sensitivity/1"
DEFAULT_MAX_ROWS = 32
DEFAULT_MAX_TOKENS = 1024
DEFAULT_KL_CHUNK_TOKENS = 512
HEAD_T6_VS_PLAIN6_RATIO = preset_role_ratio("6", "head")

ADAPTIVE_ROUTE_BATCH_ROWS = 64

_UNCACHEABLE = object()
_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "self_attention")
_MLP_ATTRS = ("mlp", "feed_forward", "block_sparse_moe", "ffn")


_DEFAULT_ROTATED_STANDIN_DETAIL = _rotated_standin_detail


def _standin_pair_enabled() -> bool:
    return _rotated_standin_detail is _DEFAULT_ROTATED_STANDIN_DETAIL


# ---------------------------------------------------------------------------------------------------- routing & tokens
def auto_route_rows(n_experts: int, top_k: int, *, base_rows: int = DEFAULT_MAX_ROWS, cap: int = 256) -> int:
    """Initial clean routing-pass row count for MoE expert coverage (``ceil(2 * E / top_k)``, clamped)."""
    if int(n_experts) <= 1:
        return int(base_rows)
    return min(int(cap), max(int(base_rows), int(math.ceil(2.0 * float(n_experts) / float(max(1, int(top_k)))))))


def auto_route_rows_ceiling(n_experts: int, top_k: int, *, base_rows: int = DEFAULT_MAX_ROWS) -> int:
    """Safety ceiling on total adaptive MoE routing rows."""
    if int(n_experts) <= 1:
        return int(base_rows)
    init_r = auto_route_rows(n_experts, top_k, base_rows=base_rows)
    return max(int(base_rows), init_r, max(192, min(512, (16 * int(n_experts)) // max(1, int(top_k)))))


def _is_auto_route_rows(route_rows: int | str | None) -> bool:
    return route_rows is None or (isinstance(route_rows, str) and route_rows.strip().lower() == "auto")


def _resolve_route_rows(route_rows: int | str | None, *, base_rows: int, n_experts: int, top_k: int) -> int:
    if _is_auto_route_rows(route_rows):
        return max(int(base_rows), auto_route_rows(n_experts, top_k, base_rows=int(base_rows)))
    if isinstance(route_rows, bool):
        raise AutoSensitivityError(f"--route-rows must be 'auto' or a positive integer, got {route_rows!r}")
    try:
        val = int(route_rows)
    except (TypeError, ValueError):
        raise AutoSensitivityError(f"--route-rows must be 'auto' or a positive integer, got {route_rows!r}") from None
    if val < 1:
        raise AutoSensitivityError(f"--route-rows must be >= 1, got {val}")
    return val


def _load_calib_tokens_stratified_plan(
    text_dir: Path, max_rows: int = DEFAULT_MAX_ROWS, max_tokens: int = DEFAULT_MAX_TOKENS,
    *, route_rows: int | None = None, model_dir: Path | str | None = None,
    tokenizer: Any = None, return_kl_mask: bool = False, return_valid_mask: bool = False,
):
    """Load stratified KL token IDs ``[B, S]`` plus strictly disjoint extra routing rows up to ``route_rows``.

    When ``kl_mask.pt`` is present (or inferred via ``tokenizer``/``model_dir``), prefers rows with sufficient
    scored tokens and shifts ``max_tokens`` windows around the first assistant span when the prefix is prompt-only.
    """
    p = Path(text_dir)
    man: dict | None = None
    if p.is_file():
        tok_path = p
    elif (p / "tokens.pt").is_file():
        tok_path = p / "tokens.pt"
        if (p / "manifest.json").is_file():
            try:
                man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                man = None
    elif (p / "manifest.json").is_file():
        man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        first = next((k for k in (man.get("files") or {}) if k != "kl_mask.pt"), None)
        if first is None or not (p / first).is_file():
            raise AutoSensitivityError(f"--text {text_dir}: manifest lists no readable token file")
        tok_path = p / first
    else:
        raise AutoSensitivityError(f"--text {text_dir}: tokens.pt or manifest.json not found")

    ids = torch.load(tok_path, map_location="cpu", weights_only=True)
    if isinstance(ids, dict):
        ids = next((ids[k] for k in ("ids", "input_ids") if ids.get(k) is not None), next(iter(ids.values()), None))
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.numel() == 0:
        raise AutoSensitivityError(f"--text {tok_path}: expected non-empty 2D int token tensor")
    ids = ids.to(torch.int64)
    n_total, full_seq = int(ids.shape[0]), int(ids.shape[1])
    n_pool = min(n_total, int(man["base_rows"])) if (isinstance(man, dict) and isinstance(man.get("base_rows"), int) and man["base_rows"] > 0) else n_total
    raw_unb = man.get("row_is_unbroken") if isinstance(man, dict) else None
    raw_sds = man.get("row_sub_domains") if isinstance(man, dict) else None

    full_valid_mask = _load_valid_mask(p if p.is_dir() else None, ids)
    if full_valid_mask is not None and bool(full_valid_mask.all().item()):
        full_valid_mask = None
    full_kl_mask, kl_mask_source = _load_or_infer_kl_mask(
        p if p.is_dir() else None, ids, model_dir=model_dir, tokenizer=tokenizer,
    )
    if full_kl_mask is not None and full_valid_mask is not None:
        full_kl_mask = (full_kl_mask & full_valid_mask).contiguous()
    seq = max(2, min(int(max_tokens), full_seq))
    min_pref, _ = _effective_window_thresholds(seq)
    kl_ok = (
        [int(full_kl_mask[i].sum().item()) >= min_pref for i in range(n_pool)]
        if full_kl_mask is not None
        else None
    )

    all_domains = _extract_row_domains(man, n_pool)
    row_unb = [bool(x) for x in raw_unb[:n_pool]] if (isinstance(raw_unb, list) and len(raw_unb) >= n_pool) else None
    row_sds = list(raw_sds[:n_pool]) if (isinstance(raw_sds, list) and len(raw_sds) >= n_pool) else None
    chosen = _stratified_row_indices(
        all_domains, max_rows=max_rows, is_unbroken=row_unb, sub_domains=row_sds, kl_mask_ok=kl_ok,
    )
    sel_domains = [all_domains[i] for i in chosen]
    if full_kl_mask is not None and full_seq > seq:
        starts = [_select_chat_window_start(full_kl_mask[i], seq) for i in chosen]
        sel_ids = torch.stack([ids[i, st : st + seq] for i, st in zip(chosen, starts)], dim=0).contiguous()
        sel_kl_mask: torch.Tensor | None = torch.stack(
            [full_kl_mask[i, st : st + seq] for i, st in zip(chosen, starts)], dim=0
        ).contiguous()
        sel_valid_mask: torch.Tensor | None = (
            torch.stack([full_valid_mask[i, st : st + seq] for i, st in zip(chosen, starts)], dim=0).contiguous()
            if full_valid_mask is not None else None
        )
    else:
        sel_ids = ids[chosen, :seq].contiguous()
        sel_kl_mask = full_kl_mask[chosen, :seq].contiguous() if full_kl_mask is not None else None
        sel_valid_mask = full_valid_mask[chosen, :seq].contiguous() if full_valid_mask is not None else None
    if sel_valid_mask is not None and bool(sel_valid_mask.all().item()):
        sel_valid_mask = None

    extra_ids: torch.Tensor | None = None
    extra_valid_mask: torch.Tensor | None = None
    extra_domains: list[str] = []
    extra_indices: list[int] = []
    target_route = int(route_rows) if route_rows is not None else len(chosen)
    if target_route > len(chosen):
        kl_set = set(chosen)
        chosen_base_route = _stratified_row_indices(
            all_domains, max_rows=min(target_route, n_pool), is_unbroken=row_unb, sub_domains=row_sds, kl_mask_ok=kl_ok,
        )
        if chosen_base_route[: len(chosen)] != chosen:
            raise AutoSensitivityError("internal error: stratified route prefix mismatch against KL row selection")
        extra_base = [i for i in chosen_base_route if i not in kl_set]
        extra_indices.extend(extra_base)
        extra_domains.extend(all_domains[i] for i in extra_base)
        if len(chosen) + len(extra_indices) < target_route and n_total > n_pool:
            rem = target_route - (len(chosen) + len(extra_indices))
            full_domains = _extract_row_domains(man, n_total)
            tail_unb = [bool(x) for x in raw_unb[n_pool:n_total]] if (isinstance(raw_unb, list) and len(raw_unb) >= n_total) else None
            seen_all = kl_set | set(extra_indices)
            for ri in _stratified_row_indices(full_domains[n_pool:n_total], max_rows=rem, is_unbroken=tail_unb):
                abs_i = n_pool + ri
                if abs_i not in seen_all:
                    seen_all.add(abs_i)
                    extra_indices.append(abs_i)
                    extra_domains.append(full_domains[abs_i])
        if len(extra_indices) != len(set(extra_indices)) or not kl_set.isdisjoint(extra_indices):
            raise AutoSensitivityError("internal error: extra routing row indices overlap KL rows or contain duplicates")
        if extra_indices:
            extra_ids = ids[extra_indices, :seq].contiguous()
            if full_valid_mask is not None:
                evm = full_valid_mask[extra_indices, :seq].contiguous()
                extra_valid_mask = None if bool(evm.all().item()) else evm
    if return_kl_mask and return_valid_mask:
        return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices, sel_kl_mask, kl_mask_source, sel_valid_mask, extra_valid_mask
    if return_kl_mask:
        return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices, sel_kl_mask, kl_mask_source
    if return_valid_mask:
        return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices, sel_valid_mask, extra_valid_mask
    return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices


# ---------------------------------------------------------------------------------------------------- stand-ins & KL
def _unit_seed(uid: str, base_seed: int) -> int:
    return int(hashlib.sha256(f"{base_seed}:{uid}".encode("utf-8")).hexdigest()[:8], 16)


def _match_unit_params(layer_mod, layer_idx: int, layer_pfx: str, u: automap.AllocUnit, st=None) -> list[torch.nn.Parameter]:
    return resolve_unit_params(layer_mod, layer_idx, layer_pfx, u.keys, u.role, u.uid, st=st, error_cls=AutoSensitivityError)


def _stream_kl_batched(
    arch, h_ref_norm_cpu: torch.Tensor, W_ref_dev: torch.Tensor, targets: list[torch.Tensor],
    dev: torch.device, dtype: torch.dtype, *, mode: str, chunk_tokens: int = DEFAULT_KL_CHUNK_TOKENS,
    head_u=None, kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
) -> list[list[float]]:
    """Per-row KL for K perturbed hidden states (``mode='hidden'``) or head weights (``mode='head'``).

    When ``kl_mask`` (token-aligned ``bool[B, S]``) is provided, follows ``fitq/eval.py`` causal next-token
    alignment: hidden state ``h[r, t]`` predicts ``ids[r, t + 1]``, so position ``t in [0, S - 1)`` is scored
    iff ``kl_mask[r, t + 1]`` is True. Computes ``arch.logits`` ONLY on selected positions; rows with 0 True
    prediction positions fall back safely to valid positions (never dividing by zero or scoring padded tokens).
    """
    K = len(targets)
    if K == 0:
        return []
    B, S = int(h_ref_norm_cpu.shape[0]), int(h_ref_norm_cpu.shape[1])
    if kl_mask is not None and (kl_mask.ndim != 2 or int(kl_mask.shape[0]) != B or int(kl_mask.shape[1]) != S):
        raise AutoSensitivityError(f"kl_mask shape {tuple(kl_mask.shape)} != expected {(B, S)}")
    if valid_mask is not None and (valid_mask.ndim != 2 or int(valid_mask.shape[0]) != B or int(valid_mask.shape[1]) != S):
        raise AutoSensitivityError(f"valid_mask shape {tuple(valid_mask.shape)} != expected {(B, S)}")
    step = max(1, int(chunk_tokens))
    accs = torch.zeros((B, K), dtype=torch.float64, device=dev)
    inv_s_list: list[float] = []
    for r in range(B):
        if kl_mask is None and valid_mask is None:
            inv_s = 1.0 / float(max(1, S))
            slices: list[tuple[int, int] | torch.Tensor] = [(t0, min(S, t0 + step)) for t0 in range(0, S, step)]
        elif kl_mask is not None:
            pos_mask = kl_mask[r, 1:].bool() if S > 1 else kl_mask[r, :1].bool()
            if valid_mask is not None:
                pos_mask = pos_mask & (valid_mask[r, 1:].bool() if S > 1 else valid_mask[r, :1].bool())
            active_idx = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0 and valid_mask is not None:
                active_idx = torch.nonzero(valid_mask[r].bool(), as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                active_idx = torch.arange(max(1, S - 1), dtype=torch.int64)
            n_scored = int(active_idx.numel())
            inv_s = 1.0 / float(n_scored)
            slices = [active_idx[c0 : min(n_scored, c0 + step)] for c0 in range(0, n_scored, step)]
        else:
            assert valid_mask is not None
            active_idx = torch.nonzero(valid_mask[r].bool(), as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                active_idx = torch.arange(max(1, S), dtype=torch.int64)
            n_scored = int(active_idx.numel())
            inv_s = 1.0 / float(n_scored)
            slices = [active_idx[c0 : min(n_scored, c0 + step)] for c0 in range(0, n_scored, step)]
        inv_s_list.append(inv_s)
        for sl in slices:
            hr = (
                h_ref_norm_cpu[r : r + 1, sl[0] : sl[1]].to(dev, dtype)
                if isinstance(sl, tuple)
                else h_ref_norm_cpu[r : r + 1].index_select(1, sl).to(dev, dtype)
            )
            if head_u is not None:
                hr = quantize_activation_a8_orig_basis(hr, head_u)
            lp0 = F.log_softmax(arch.logits(hr, W_ref_dev).float(), dim=-1)
            p0 = lp0.exp()
            for k, tgt in enumerate(targets):
                if mode == "hidden":
                    hq = (
                        tgt[r : r + 1, sl[0] : sl[1]].to(dev, dtype)
                        if isinstance(sl, tuple)
                        else tgt[r : r + 1].index_select(1, sl).to(dev, dtype)
                    )
                    if head_u is not None:
                        hq = quantize_activation_a8_orig_basis(hq, head_u)
                    lq = arch.logits(hq, W_ref_dev)
                    del hq
                else:
                    lq = arch.logits(hr, tgt)
                lpq = F.log_softmax(lq.float(), dim=-1)
                accs[r, k] = accs[r, k] + (p0 * (lp0 - lpq)).sum(dtype=torch.float64)
                del lq, lpq
            del hr, lp0, p0
    out: list[list[float]] = [[] for _ in range(K)]
    accs_cpu = accs.detach().cpu().tolist()
    for r, row_vals in enumerate(accs_cpu):
        inv_s = inv_s_list[r]
        for k, kl_sum in enumerate(row_vals):
            if not math.isfinite(kl_sum):
                raise AutoSensitivityError(f"non-finite KL encountered during auto sensitivity sweep: {kl_sum!r}")
            out[k].append(max(0.0, float(kl_sum) * inv_s))
    return out


def _accumulate_routed_energy_chunk(
    ex_mod: torch.nn.Module, kind: str, orig_w: torch.Tensor, x: torch.Tensor,
    top_k_index: torch.Tensor, top_k_weights: torch.Tensor, chunk_dom_ids: list[int],
    n_experts: int, e_acc: torch.Tensor, c_acc: torch.Tensor | None,
    chunk_valid_mask: torch.Tensor | None = None,
) -> None:
    """Accumulate per-domain per-expert routed perturbation energy ``E_d[||g_e (y_{q,e} - y_{0,e})||^2]``."""
    W_gu_cur, W_dn_cur = getattr(ex_mod, "gate_up_proj", None), getattr(ex_mod, "down_proj", None)
    b_cur = len(chunk_dom_ids)
    if not (b_cur > 0 and isinstance(W_gu_cur, torch.Tensor) and W_gu_cur.ndim == 3
            and isinstance(W_dn_cur, torch.Tensor) and W_dn_cur.ndim == 3):
        return
    dev = x.device
    x_flat = x.reshape(-1, x.shape[-1])
    u_gu = getattr(ex_mod, "_fitq_a8_u_gu", None)
    u_dn_list = getattr(ex_mod, "_fitq_a8_u_dn", None)
    x_eff = quantize_activation_a8_orig_basis(x_flat, u_gu) if u_gu is not None else x_flat
    idx_flat, wts_flat = top_k_index.reshape(-1, top_k_index.shape[-1]), top_k_weights.reshape(-1, top_k_weights.shape[-1])
    T, K = int(idx_flat.shape[0]), int(idx_flat.shape[1])
    if T <= 0 or K <= 0 or T != int(x_flat.shape[0]) or (T % b_cur != 0):
        return
    tok_dom = torch.tensor(chunk_dom_ids, device=dev, dtype=torch.int64).repeat_interleave(T // b_cur)
    if chunk_valid_mask is not None:
        vm_flat = chunk_valid_mask.reshape(-1).to(device=dev, dtype=torch.bool)
        if vm_flat.numel() == T:
            x_eff, idx_flat, wts_flat, tok_dom = x_eff[vm_flat], idx_flat[vm_flat], wts_flat[vm_flat], tok_dom[vm_flat]
            if int(x_eff.shape[0]) == 0:
                return
    flat_e = idx_flat.reshape(-1).long()
    order = torch.argsort(flat_e, stable=True)
    cnt_list = torch.bincount(flat_e, minlength=n_experts).tolist()
    tok_idx, wts = order // K, wts_flat.reshape(-1)[order].float()
    dom_ord = tok_dom[tok_idx]
    W_gu_d, W_dn_d = W_gu_cur.data, W_dn_cur.data
    inter_dim, post_norm = int(W_dn_d.shape[-1]), getattr(ex_mod, "post_expert_norm", None)
    orig_same, gu_same, dn_same = _same_device(orig_w.device, dev), _same_device(W_gu_d.device, dev), _same_device(W_dn_d.device, dev)
    a0 = 0
    for e_i, c in enumerate(cnt_list[:n_experts]):
        if c == 0:
            continue
        t, g, d_vec = tok_idx[a0 : a0 + c], wts[a0 : a0 + c, None], dom_ord[a0 : a0 + c]
        x_e = x_eff[t]
        u_dn = u_dn_list[e_i] if (u_dn_list is not None and e_i < len(u_dn_list)) else None
        w_gu_e = W_gu_d[e_i] if gu_same else W_gu_d[e_i].to(dev)
        w_dn_e = W_dn_d[e_i] if dn_same else W_dn_d[e_i].to(dev)
        if kind == "gate_up":
            w0_gu = orig_w[e_i] if orig_same else orig_w[e_i].to(dev, W_gu_d.dtype)
            h0, hq = _apply_expert_gate(ex_mod, F.linear(x_e, w0_gu), inter_dim), _apply_expert_gate(ex_mod, F.linear(x_e, w_gu_e), inter_dim)
            if u_dn is not None:
                h0, hq = quantize_activation_a8_orig_basis(h0, u_dn), quantize_activation_a8_orig_basis(hq, u_dn)
            dy = ((post_norm(F.linear(hq, w_dn_e), e_i) - post_norm(F.linear(h0, w_dn_e), e_i)).float() * g
                  if post_norm is not None else F.linear(hq - h0, w_dn_e).float() * g)
        else:
            w0_dn = orig_w[e_i] if orig_same else orig_w[e_i].to(dev, W_dn_d.dtype)
            h0 = _apply_expert_gate(ex_mod, F.linear(x_e, w_gu_e), inter_dim)
            if u_dn is not None:
                h0 = quantize_activation_a8_orig_basis(h0, u_dn)
            dy = ((post_norm(F.linear(h0, w_dn_e), e_i) - post_norm(F.linear(h0, w0_dn), e_i)).float() * g
                  if post_norm is not None else F.linear(h0, w_dn_e - w0_dn).float() * g)
        e_acc[e_i].scatter_add_(0, d_vec, dy.pow(2).sum(dim=-1, dtype=torch.float64))
        if c_acc is not None:
            c_acc[e_i].scatter_add_(0, d_vec, torch.ones_like(d_vec, dtype=torch.int64))
        a0 += c


# ---------------------------------------------------------------------------------------------------- stores & memo
def _free_mem(dev: torch.device, *, force: bool = False) -> None:
    # Always collect cyclic Python garbage (e.g. bound-method monkeypatches like attn.forward /
    # offloaded ex.forward) so dropped layer_mod CPU-offloaded experts never leak across layers
    # even when GPU VRAM has ample headroom.
    gc.collect()
    if not force and dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_vram, total_vram = torch.cuda.mem_get_info(dev)
            if total_vram > 0 and free_vram >= int(total_vram * 0.25):
                return
        except Exception:
            pass
    _runner_free_cuda_mem(dev, collect_gc=False)


def _qcache_reserve_gib(dev: torch.device | None = None) -> float:
    """VRAM headroom reserve (GiB) for sensitivity q-cache: honors ``FITQ_SENS_VRAM_RESERVE_GIB``, else proportional."""
    raw = os.environ.get("FITQ_SENS_VRAM_RESERVE_GIB")
    if raw is not None:
        try:
            reserve = float(raw)
            if not math.isfinite(reserve) or reserve < 0.0:
                raise ValueError
        except ValueError:
            raise ValueError("FITQ_SENS_VRAM_RESERVE_GIB must be a finite, non-negative number") from None
        return reserve
    return _proportional_vram_reserve_gib(dev, max_gib=6.0, frac=0.15)


def _save_params(params: list[torch.nn.Parameter], dev: torch.device) -> list[torch.Tensor]:
    tot_b = sum(int(p.numel()) * int(p.element_size()) for p in params)
    # Require >= 2x tensor bytes + proportional headroom (capped at 8 GiB) so _rotated_standin_3d + forward never OOM on 512-expert layers.
    res_gib = _proportional_vram_reserve_gib(dev, max_gib=8.0, frac=0.15)
    if dev.type == "cuda" and (2 * tot_b) <= _vram_budget_bytes(dev, reserve_gib=res_gib):
        return [p.data.detach().clone() for p in params]
    return [p.data.detach().cpu().clone() for p in params]


def _restore_params(params: list[torch.nn.Parameter], saved: list[torch.Tensor], dev: torch.device) -> None:
    for p, orig in zip(params, saved):
        p.data.copy_(orig if orig.device == p.device else orig.to(p.device))


def _parse_shard(spec: str | None, *, flag: str = "--shard") -> tuple[int, int]:
    if not spec:
        return 0, 1
    parts = str(spec).strip().split("/")
    if len(parts) != 2:
        raise AutoSensitivityError(f"{flag} {spec!r}: expected I/N (e.g. 0/2)")
    try:
        idx, total = int(parts[0]), int(parts[1])
    except ValueError:
        raise AutoSensitivityError(f"{flag} {spec!r}: shard index and count must be integers") from None
    if total < 1 or not (0 <= idx < total):
        raise AutoSensitivityError(f"{flag} {spec!r}: require 0 <= I < N and N >= 1")
    return idx, total


def _group_rows_by_domain(row_domains: list[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for idx, d in enumerate(row_domains):
        out.setdefault(d, []).append(idx)
    return out


def _clone_attn_out(obj: Any, keep_on_dev: bool) -> Any:
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone() if keep_on_dev else obj.detach().to("cpu", copy=True)
    if isinstance(obj, tuple):
        vals = [_clone_attn_out(x, keep_on_dev) if (x is None or isinstance(x, torch.Tensor)) else _UNCACHEABLE for x in obj]
        return _UNCACHEABLE if any(v is _UNCACHEABLE for v in vals) else tuple(vals)
    return _UNCACHEABLE


def _attn_out_nbytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * int(obj.element_size())
    return sum(_attn_out_nbytes(x) for x in obj) if isinstance(obj, tuple) else 0


def _attn_out_to_dev(obj: Any, dev: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone() if _same_device(obj.device, dev) else obj.to(dev)
    return tuple(_attn_out_to_dev(x, dev) for x in obj) if isinstance(obj, tuple) else obj


class _AttnMemo:
    """Bit-exact per-layer attention output memoizer for pure-MLP/expert probes."""

    def __init__(self, layer_mod: torch.nn.Module, dev: torch.device | None = None):
        _find = lambda attrs: next((m for a in attrs if isinstance((m := getattr(layer_mod, a, None)), torch.nn.Module) and any(True for _ in m.parameters())), None)  # noqa: E731
        self.attn_mod, self.mlp_mod = _find(_ATTN_ATTRS), _find(_MLP_ATTRS)
        self.attn_pids = {id(p) for p in self.attn_mod.parameters()} if self.attn_mod is not None else set()
        self.mlp_pids = {id(p) for p in self.mlp_mod.parameters()} if self.mlp_mod is not None else set()
        self.eligible = bool(self.attn_mod is not None and self.mlp_mod is not None and self.attn_mod is not self.mlp_mod
                             and self.attn_pids and self.mlp_pids and self.attn_pids.isdisjoint(self.mlp_pids))
        self._dev = dev if dev is not None else torch.device("cpu")
        self._vram_cap = min(1 << 30, _vram_budget_bytes(self._dev, reserve_gib=4.0)) if self._dev.type == "cuda" else 0
        self._vram_used, self.skip_hits = 0, 0
        self._cache: dict[tuple[int, int], Any] = {}
        self._ready_apps: set[int] = set()
        self._bad_apps: set[int] = set()

    def is_pure_mlp(self, params: list[torch.nn.Parameter]) -> bool:
        return self.eligible and bool(params) and all(id(p) in self.mlp_pids for p in params)

    def has_app(self, app_idx: int) -> bool:
        return self.eligible and (app_idx in self._ready_apps)

    def can_record(self, app_idx: int) -> bool:
        return self.eligible and (app_idx not in self._ready_apps) and (app_idx not in self._bad_apps)

    def record_chunk(self, app_idx: int, chunk_idx: int, fn):
        trace, captured = [], []
        def _ax(_m, _i, o):
            trace.append("ax")
            nb = _attn_out_nbytes(o)
            keep_gpu = self._dev.type == "cuda" and (self._vram_used + nb <= self._vram_cap)
            val = _clone_attn_out(o, keep_on_dev=keep_gpu)
            captured.append((val, nb if (val is not _UNCACHEABLE and keep_gpu) else 0))
        handles = [self.attn_mod.register_forward_pre_hook(lambda _m, _i: trace.append("ae")),
                   self.attn_mod.register_forward_hook(_ax),
                   self.mlp_mod.register_forward_pre_hook(lambda _m, _i: trace.append("me")),
                   self.mlp_mod.register_forward_hook(lambda _m, _i, _o: trace.append("mx"))]
        try:
            out = fn()
        finally:
            for h in handles:
                h.remove()
        if trace == ["ae", "ax", "me", "mx"] and len(captured) == 1 and captured[0][0] is not _UNCACHEABLE:
            self._cache[(app_idx, chunk_idx)], used_nb = captured[0]
            self._vram_used += used_nb
        else:
            self._bad_apps.add(app_idx)
        return out

    def finish_record(self, app_idx: int, n_chunks: int) -> None:
        if app_idx in self._bad_apps:
            for c_i in range(n_chunks):
                popped = self._cache.pop((app_idx, c_i), None)
                if popped is not None and self._dev.type == "cuda" and (
                    (isinstance(popped, torch.Tensor) and popped.is_cuda)
                    or (isinstance(popped, tuple) and any(isinstance(t, torch.Tensor) and t.is_cuda for t in popped))):
                    self._vram_used = max(0, self._vram_used - _attn_out_nbytes(popped))
        elif all((app_idx, c_i) in self._cache for c_i in range(n_chunks)):
            self._ready_apps.add(app_idx)

    def replay_chunk(self, app_idx: int, chunk_idx: int, dev: torch.device, fn):
        cached, orig_fwd, called = self._cache[(app_idx, chunk_idx)], self.attn_mod.forward, [0]
        def _stub(*_args, **_kwargs):
            called[0] += 1
            return _attn_out_to_dev(cached, dev)
        self.attn_mod.forward = _stub
        try:
            out = fn()
        finally:
            self.attn_mod.forward = orig_fwd
        if called[0] == 1:
            self.skip_hits += 1
        return out

    def clear(self) -> None:
        self._cache.clear()
        self._ready_apps.clear()
        self._bad_apps.clear()
        self._vram_used = 0


def _default_ple_cache_bytes(avail_bytes: int, num_shards: int) -> int | None:
    """Per-shard host PLE/n-gram lookup cache cap for ``auto_sensitivity``.

    Returns ``None`` when the user explicitly set ``PLE_CACHE_BYTES`` in the environment (honoring
    their override). Otherwise scales cleanly from ``avail_bytes // (20 * num_shards)`` clamped to
    ``[512 MiB, 8 GiB]`` so multi-GPU 64 GiB workstations do not allocate 16+ GiB of redundant PLE
    caches for 32 sensitivity rows while high-RAM servers keep the full 8 GiB cache.
    """
    if os.environ.get("PLE_CACHE_BYTES", "").strip():
        return None
    n = max(1, int(num_shards))
    avail = max(0, int(avail_bytes))
    return min(8 << 30, max(512 << 20, avail // (20 * n)))


def _default_stream_ram_cap_bytes(
    avail_bytes: int,
    num_shards: int,
    *,
    extra_per_shard_bytes: int = 0,
) -> int:
    """Size per-shard sensitivity stream RAM cache from cgroup-aware available host RAM.

    Reserves OS headroom (8 GiB) plus per-shard non-stream working set (10 GiB/shard, covering
    looped models with raw-weight caches, plus any ``extra_per_shard_bytes`` for host-side PLE
    lookup caches and offloaded MoE expert buffers) and caps aggregate stream RAM at 60% of
    available RAM divided across ``num_shards``. Stays OOM-safe on tight or cgroup-capped hosts
    while avoiding unnecessary SSD spill on high-RAM machines.
    """
    n = max(1, int(num_shards))
    avail = max(0, int(avail_bytes))
    extra = max(0, int(extra_per_shard_bytes))
    headroom = (8 << 30) + ((10 << 30) + extra) * n
    agg_cap = min(int(avail * 0.60), max(0, avail - headroom))
    if agg_cap == 0 and avail > 0:
        agg_cap = int(avail * 0.25)
    return max(256 << 20, agg_cap // n)


# ---------------------------------------------------------------------------------------------------- main sweep
@torch.no_grad()
def run_auto_sensitivity(
    model_dir: Path | str, text_dir: Path | str, out_dir: Path | str, *,
    device: str = "cuda", model_settings: str | None = None,
    max_rows: int = DEFAULT_MAX_ROWS, max_tokens: int = DEFAULT_MAX_TOKENS,
    route_rows: int | str | None = "auto", seed: int = 0, shard: str | None = None,
    clean_cache_dir: Path | str | None = None, clean_only: bool = False,
    clean_shard: str | None = None, route_only_slice: str | None = None,
    clean_merge: int | None = None, stream_wave_size: int | str = "auto",
    offload_experts: str = "auto", offload_expert_chunk: int | None = None,
    expert_source: str = "auto",
    sensitivity_mode: str = DEFAULT_SENSITIVITY_MODE, probe_pair: str = DEFAULT_PROBE_PAIR,
) -> dict:
    """Run deterministic FP32+TF32 multi-domain sensitivity sweep and write ``sensitivity.json`` (or shard)."""
    cache_path = Path(clean_cache_dir) if clean_cache_dir is not None else None
    if clean_merge is not None:
        if cache_path is None:
            raise AutoSensitivityError("--clean-merge requires --clean-cache DIR")
        if shard or clean_shard or route_only_slice:
            raise AutoSensitivityError("--clean-merge cannot be combined with --shard, --clean-shard, or --route-only-slice")
        return merge_clean_shards(cache_path, int(clean_merge))
    if clean_shard and (shard or route_only_slice):
        raise AutoSensitivityError("--clean-shard cannot be combined with --shard or --route-only-slice")
    if route_only_slice and shard:
        raise AutoSensitivityError("--route-only-slice cannot be combined with --shard")
    if (clean_shard or route_only_slice) and cache_path is None:
        raise AutoSensitivityError("--clean-shard / --route-only-slice require --clean-cache DIR")
    cs_idx, cs_num = _parse_shard(clean_shard, flag="--clean-shard") if clean_shard else (0, 1)
    rs_r0, rs_r1 = parse_row_slice(route_only_slice) if route_only_slice else (0, 0)
    if clean_shard or route_only_slice:
        clean_only = True
    resolve_stream_wave_size(
        stream_wave_size, stream_ram_cap_bytes=1 << 30, slot_bytes=1,
        est_live_slots_per_stream=1, total_streams=1, has_history=False,
    )
    if sensitivity_mode not in SENSITIVITY_MODES:
        raise AutoSensitivityError(f"--sensitivity-mode must be one of {SENSITIVITY_MODES}, got {sensitivity_mode!r}")
    if probe_pair not in PROBE_PAIRS:
        raise AutoSensitivityError(f"--probe-pair must be one of {tuple(PROBE_PAIRS)}, got {probe_pair!r}")
    is_2pt = sensitivity_mode == "2pt-fp32"
    use_a8 = False
    probe_tags: tuple[str, ...] = ("lo", "hi") if is_2pt else ("legacy",)
    group_names: tuple[str, ...] = ROLE_GROUPS_2PT if is_2pt else ("attn", "mlp")
    sub_order: tuple[str, ...] = ("experts_down", "experts_gate_up", "mlp", "attn") if is_2pt else ("mlp", "attn")
    model_path, text_path, out_path = Path(model_dir), Path(text_dir), Path(out_dir)
    shard_idx, num_shards = _parse_shard(shard)

    info = automap.inspect_model(model_path, model_settings=model_settings)
    units: list[automap.AllocUnit] = list(info["units"])
    lm_head_unit: automap.AllocUnit | None = info["lm_head_unit"]
    n_layers, is_moe = int(info["n_layers"]), bool(info["is_moe"])
    n_experts, top_k = int(info.get("n_experts") or 0), int(info.get("topk") or 0)
    loop_passes, st = dict(info.get("loop_passes") or {}), info.get("settings")

    is_adaptive_route = bool(is_moe and n_experts > 0 and _is_auto_route_rows(route_rows))
    resolved_route_rows = _resolve_route_rows(route_rows, base_rows=int(max_rows), n_experts=(n_experts if is_moe else 0), top_k=top_k)
    route_ceiling = auto_route_rows_ceiling(n_experts, top_k, base_rows=int(max_rows)) if is_adaptive_route else resolved_route_rows
    ids, row_domains, _kl_idxs, all_extra_ids, all_extra_domains, _extra_idxs, kl_mask, kl_mask_source, valid_mask, all_extra_vm = _load_calib_tokens_stratified_plan(
        text_path, max_rows=max_rows, max_tokens=max_tokens,
        route_rows=(route_ceiling if (is_moe and n_experts > 0) else None),
        model_dir=model_path, return_kl_mask=True, return_valid_mask=True,
    )
    B, S = int(ids.shape[0]), int(ids.shape[1])
    kl_mask_summary = _summarize_kl_mask(kl_mask, row_domains, S, source=kl_mask_source)
    init_extra_n = min(len(all_extra_domains), max(0, resolved_route_rows - B)) if all_extra_ids is not None else 0
    extra_route_ids = all_extra_ids[:init_extra_n] if (all_extra_ids is not None and init_extra_n > 0) else None
    extra_route_vm = all_extra_vm[:init_extra_n] if (all_extra_vm is not None and init_extra_n > 0) else None
    extra_route_domains = all_extra_domains[:init_extra_n] if init_extra_n > 0 else []
    adapt_extra_ids = (all_extra_ids[init_extra_n:] if (is_adaptive_route and all_extra_ids is not None and len(all_extra_domains) > init_extra_n) else None)
    adapt_extra_vm = (all_extra_vm[init_extra_n:] if (adapt_extra_ids is not None and all_extra_vm is not None) else None)
    adapt_extra_domains = all_extra_domains[init_extra_n:] if adapt_extra_ids is not None else []
    del all_extra_ids, all_extra_vm
    eff_route_rows = B + init_extra_n
    sig_route_rows: int | str = f"auto:{route_ceiling}" if is_adaptive_route else eff_route_rows
    dom_rows = _group_rows_by_domain(row_domains)
    domains = sorted(dom_rows.keys())

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    _qcache_reserve_gib(dev)
    _parse_standin_expert_batch_env()
    dtype = torch.float32
    from fitq.convert.runtime.compat import restore_fp32_state, set_tf32_fp32
    prev_fp32_state = set_tf32_fp32() if dev.type == "cuda" else None

    from fitq.convert.arch import load_arch
    arch = own_read_pool = prefetcher = spill_dir = hist_dir = hist_store = clean_reader = origin_hist = None
    try:
        arch = load_arch(str(model_path), str(dev), dtype, settings=model_settings,
                         offload_experts=offload_experts, offload_expert_chunk=offload_expert_chunk,
                         expert_source=expert_source)
        if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
            own_read_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sens-ck-read")
            arch.read_pool = own_read_pool
        sched_info = arch_schedule_info(arch, n_layers=n_layers)
        sched, is_looped, has_history, apps_of = sched_info.sched, sched_info.is_looped, sched_info.has_history, sched_info.apps_of
        avail_host_ram = _available_host_ram_bytes()
        raw_cache_cap = (
            min(32 << 30, max(1 << 30, int(max(0, avail_host_ram) * 0.20) // max(1, num_shards)))
            if is_looped else 0
        )
        prefetcher = _LayerPrefetcher(
            arch, dev=dev, raw_cache_cap_bytes=raw_cache_cap,
            priority_layers={l for l, apps in apps_of.items() if len(apps) > 1},
            vram_reserve_gib=(
                _looped_vram_reserve_gib(dev)
                if is_looped
                else _proportional_vram_reserve_gib(dev, max_gib=18.0, frac=0.35)
            ),
        )
        tok_target = (16384 if (fb := _vram_budget_bytes(dev, reserve_gib=4.0)) >= (32 << 30) else (8192 if fb >= (16 << 30) else 4096)) if dev.type == "cuda" else 4096
        row_bs = max(1, min(B, tok_target // max(1, S)))

        if clean_only and cache_path is None:
            raise AutoSensitivityError("--clean-only requires --clean-cache DIR")
        clean_sig = _clean_cache_sig(
            model_path, ids, domains, n_layers, sched, dtype, is_moe, n_experts,
            route_rows=sig_route_rows, sensitivity_mode=sensitivity_mode, seed=seed, kl_mask=kl_mask,
            valid_mask=valid_mask,
        )
        clean_reader: _ReadOnlyCleanStore | None = None
        write_clean_cache = False
        if cache_path is not None and not clean_shard and not route_only_slice:
            if (cache_path / "clean_meta.json").is_file():
                clean_reader = _ReadOnlyCleanStore(cache_path, clean_sig)
                if clean_reader.route_rows_used is not None:
                    eff_route_rows = int(clean_reader.route_rows_used)
                if clean_only:
                    return {"path": str(cache_path / "clean_meta.json"), "clean_only": True}
            else:
                write_clean_cache = True
        elif clean_shard:
            write_clean_cache = True

        B_full = B
        adapt_pool_rows = len(adapt_extra_domains)
        cs_r0, cs_r1, cs_e0, cs_e1 = 0, B_full, 0, init_extra_n
        if clean_shard:
            cs_r0, cs_r1 = (cs_idx * B_full) // cs_num, ((cs_idx + 1) * B_full) // cs_num
            cs_e0 = (cs_idx * init_extra_n) // cs_num if init_extra_n > 0 else 0
            cs_e1 = ((cs_idx + 1) * init_extra_n) // cs_num if init_extra_n > 0 else 0
            ids, row_domains = ids[cs_r0:cs_r1], row_domains[cs_r0:cs_r1]
            if valid_mask is not None:
                valid_mask = valid_mask[cs_r0:cs_r1]
            B = int(ids.shape[0])
            extra_route_ids = extra_route_ids[cs_e0:cs_e1] if (extra_route_ids is not None and cs_e1 > cs_e0) else None
            extra_route_vm = extra_route_vm[cs_e0:cs_e1] if (extra_route_vm is not None and cs_e1 > cs_e0) else None
            extra_route_domains = extra_route_domains[cs_e0:cs_e1] if cs_e1 > cs_e0 else []
            adapt_extra_ids, adapt_extra_vm, adapt_extra_domains = None, None, []
            eff_b_for_bs = max(B, int(extra_route_ids.shape[0]) if extra_route_ids is not None else 1)
            row_bs = max(1, min(eff_b_for_bs, tok_target // max(1, S)))

        need_clean_routes = is_moe and n_experts > 0 and (shard_idx == 0 or write_clean_cache or bool(route_only_slice))
        route_counts: dict[str, dict[str, list[int]]] = {d: {} for d in domains} if need_clean_routes else {}
        if not need_clean_routes or clean_reader is not None:
            extra_route_ids = adapt_extra_ids = None
            extra_route_domains, adapt_extra_domains = [], []
        expert_errors: dict[str, list[float]] = {}
        dom_to_idx, n_doms = {d: i for i, d in enumerate(domains)}, len(domains)
        routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] = {sec: {d: {} for d in domains} for sec in ("gate_up", "down", "counts")}
        re_counts_done_layers: set[int] = set()
        eff_ram_shards = cs_num if clean_shard else num_shards
        has_ple_cache = hasattr(arch, "ple_cache")
        ple_cache_cap = _default_ple_cache_bytes(avail_host_ram, eff_ram_shards) if has_ple_cache else None
        extra_per_shard_ram = 0
        if has_ple_cache:
            if ple_cache_cap is not None:
                extra_per_shard_ram += int(ple_cache_cap)
            else:
                try:
                    extra_per_shard_ram += max(0, int(os.environ.get("PLE_CACHE_BYTES", "0").strip()))
                except ValueError:
                    extra_per_shard_ram += 8 << 30
        if is_moe and offload_experts != "never":
            # Reserve host RAM for offloaded per-layer MoE expert staging buffers (capped at 4 GiB/shard).
            extra_per_shard_ram += min(4 << 30, max(0, int(getattr(arch, "moe_layer_bytes", 0)) or (3 << 30)))

        raw_env_cap = os.environ.get("FITQ_SENS_STREAM_RAM_CAP_BYTES")
        if raw_env_cap is not None and raw_env_cap.strip() != "":
            try:
                stream_ram_cap_bytes = max(0, int(raw_env_cap.strip()))
            except ValueError as e:
                raise AutoSensitivityError(f"invalid FITQ_SENS_STREAM_RAM_CAP_BYTES={raw_env_cap!r}: expected non-negative integer bytes") from e
        else:
            stream_ram_cap_bytes = _default_stream_ram_cap_bytes(
                avail_host_ram, eff_ram_shards, extra_per_shard_bytes=extra_per_shard_ram,
            )

        def _ple_ctx(layers_seq, *tok_ids_list: torch.Tensor):
            return _runner_ple_ctx(
                arch, layers_seq, *(tok_ids_list if tok_ids_list else (ids,)), max_bytes=ple_cache_cap,
            )

        def _pack_input_chunk(hist_map, app_idx: int, r0: int, r1: int) -> torch.Tensor:
            def _sl(idx: int) -> torch.Tensor:
                return hist_map.get_slice(idx, r0, r1) if hasattr(hist_map, "get_slice") else hist_map[idx][r0:r1]
            if has_history:
                need = sorted({j for js in arch.history_refs(app_idx).values() for j in js})
                return arch.history_pack(app_idx, {j: _sl(j).to(dev, dtype) for j in need})
            return _sl(app_idx).to(dev, dtype)

        def _run_layer_batched(
            layer_mod, l: int, hist_map: Any, app_idx: int, record_routes: bool = False,
            attn_memo: _AttnMemo | None = None, attn_mode: str = "off", *,
            tok_ids: torch.Tensor | None = None, tok_domains: list[str] | None = None,
            tok_valid_mask: torch.Tensor | None = None,
            routed_energy_ctx: dict[str, Any] | None = None,
            iso_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
            return_output: bool = True,
        ) -> torch.Tensor | None:
            cur_ids, cur_doms = (ids if tok_ids is None else tok_ids), (row_domains if tok_domains is None else tok_domains)
            cur_vm = valid_mask if tok_ids is None else tok_valid_mask
            cur_B, out_chunks, hook_handles, n_chunks = int(cur_ids.shape[0]), [], [], 0
            rtap = RoutingTap(arch, layer_mod) if (record_routes and is_moe and n_experts > 0) else None
            re_chunk_dom_ids: list[int] = []
            re_chunk_vm: list[torch.Tensor | None] = [None]
            if routed_energy_ctx is not None:
                def _pre_re(_mod, args, kwargs):
                    xh, ti, tw = _extract_experts_inputs(args, kwargs)
                    if xh is not None and ti is not None and tw is not None:
                        _accumulate_routed_energy_chunk(
                            routed_energy_ctx["ex_mod"], routed_energy_ctx["kind"], routed_energy_ctx["orig_w"],
                            xh, ti, tw, re_chunk_dom_ids, n_experts, routed_energy_ctx["e_acc"], routed_energy_ctx["c_acc"],
                            chunk_valid_mask=re_chunk_vm[0],
                        )
                hook_handles.append(routed_energy_ctx["ex_mod"].register_forward_pre_hook(_pre_re, with_kwargs=True))
            try:
                for c_idx, r0 in enumerate(range(0, cur_B, row_bs)):
                    n_chunks += 1
                    r1 = min(cur_B, r0 + row_bs)
                    xb, idsb = _pack_input_chunk(hist_map, app_idx, r0, r1), cur_ids[r0:r1]
                    vm_c = cur_vm[r0:r1] if cur_vm is not None else None
                    if rtap is not None:
                        rtap.reset_chunk()
                    if routed_energy_ctx is not None:
                        re_chunk_dom_ids[:] = [dom_to_idx[cur_doms[i]] for i in range(r0, r1)]
                        re_chunk_vm[0] = vm_c
                    fn_run = lambda: _run_app(arch, layer_mod, l, xb, idsb, app_idx, is_looped)  # noqa: E731
                    if attn_memo is not None and attn_mode == "record" and attn_memo.can_record(app_idx):
                        yb = attn_memo.record_chunk(app_idx, c_idx, fn_run)
                    elif attn_memo is not None and attn_mode == "replay" and attn_memo.has_app(app_idx):
                        yb = attn_memo.replay_chunk(app_idx, c_idx, dev, fn_run)
                    else:
                        yb = fn_run()
                    yb_out = arch.history_out(yb) if has_history else yb
                    if iso_ref is not None:
                        y0_src, y0_norm_d, iso_sq_buf = iso_ref
                        y0_c = y0_src[r0:r1] if _same_device(y0_src.device, yb_out.device) else y0_src[r0:r1].to(yb_out.device)
                        diff = yb_out.float() - y0_c.float()
                        if vm_c is not None and diff.ndim >= 3:
                            diff = torch.where(vm_c.to(diff.device).unsqueeze(-1), diff, 0.0)
                        iso_c = (diff.reshape(r1 - r0, -1).norm(dim=-1) / y0_norm_d[r0:r1]).double()
                        iso_sq_buf[r0:r1] += iso_c.pow(2)
                        del y0_c, diff, iso_c
                    if return_output:
                        out_chunks.append(yb_out.detach().cpu())
                    if rtap is not None and need_clean_routes:
                        if vm_c is not None:
                            rtap.accumulate(route_counts, l, cur_doms[r0:r1], n_experts, valid_mask=vm_c)
                        else:
                            rtap.accumulate(route_counts, l, cur_doms[r0:r1], n_experts)
                    del xb, yb, yb_out
                if attn_memo is not None and attn_mode == "record":
                    attn_memo.finish_record(app_idx, n_chunks)
            finally:
                if rtap is not None:
                    rtap.remove()
                for hh in hook_handles:
                    hh.remove()
            return torch.cat(out_chunks, dim=0) if return_output else None

        def _compute_last_use(n_steps: int) -> dict[int, int]:
            if not has_history:
                return {a_i: a_i for a_i in range(n_steps)}
            lu: dict[int, int] = {}
            for a_i in range(n_steps):
                for js in arch.history_refs(a_i).values():
                    for j in js:
                        lu[int(j)] = max(lu.get(int(j), -1), a_i)
            return lu

        def _run_extra_routing_pass(ex_ids: torch.Tensor, ex_domains: list[str], ex_vm: torch.Tensor | None = None) -> None:
            ex_B = int(ex_ids.shape[0])
            if ex_B <= 0 or not need_clean_routes:
                return
            ex_last_use = _compute_last_use(len(sched))
            # Estimate peak live history slots so we stream layers OUTER (1 build_layer per macro-batch)
            # while keeping exact row_bs GEMM chunks inside _run_layer_batched and bounding host RAM.
            eb0 = arch.embed(ex_ids[:1])
            eb0_out = arch.history_out(eb0) if has_history else eb0
            row_bytes = max(1, int(eb0_out.numel()) * int(eb0_out.element_size()))
            del eb0, eb0_out
            if has_history:
                live_slots = max(
                    2,
                    max(
                        (sum(1 for k_i in range(a_i + 2) if ex_last_use.get(k_i, -1) > a_i) + 1)
                        for a_i in range(len(sched))
                    ) if sched else 2,
                )
            else:
                live_slots = 2
            ram_budget = max(512 << 20, stream_ram_cap_bytes // 2)
            max_rows_fit = max(row_bs, int(ram_budget // max(1, live_slots * row_bytes)))
            macro_bs = max(row_bs, (max_rows_fit // row_bs) * row_bs)
            for m0 in range(0, ex_B, macro_bs):
                m1 = min(ex_B, m0 + macro_bs)
                m_ids, m_doms = ex_ids[m0:m1], ex_domains[m0:m1]
                m_vm = ex_vm[m0:m1] if ex_vm is not None else None
                m_B = int(m_ids.shape[0])
                h0 = torch.cat(
                    [
                        (arch.history_out(eb) if has_history else eb).detach().cpu()
                        for r0 in range(0, m_B, row_bs)
                        for eb in (arch.embed(m_ids[r0 : min(m_B, r0 + row_bs)]),)
                    ],
                    dim=0,
                )
                chunk_hist: dict[int, torch.Tensor] = {0: h0}
                del h0
                try:
                    for app_idx, (l, _p) in enumerate(sched):
                        nxt_l = sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None
                        with _ple_ctx([l], m_ids):
                            layer_mod = prefetcher.build(l, nxt_l)
                            with a8_layer_context(layer_mod, arch, l, seed, device=dev, enabled=use_a8):
                                y_c = _run_layer_batched(
                                    layer_mod, l, chunk_hist, app_idx, record_routes=True,
                                    tok_ids=m_ids, tok_domains=m_doms, tok_valid_mask=m_vm,
                                )
                            del layer_mod
                        if ex_last_use.get(app_idx + 1, -1) > app_idx:
                            assert y_c is not None
                            chunk_hist[app_idx + 1] = y_c
                        del y_c
                        for jk in [k for k in list(chunk_hist) if ex_last_use.get(k, -1) <= app_idx]:
                            chunk_hist.pop(jk, None)
                        _free_mem(dev)
                finally:
                    chunk_hist.clear()

        def _run_adaptive_routing_batches() -> None:
            nonlocal eff_route_rows
            if not (is_adaptive_route and need_clean_routes):
                return
            stopper = _AdaptiveRoutingStopper(n_experts=n_experts)
            should_stop, st_info = stopper.update(route_counts)
            if should_stop or adapt_extra_ids is None or int(adapt_extra_ids.shape[0]) <= 0:
                return
            n_pool, cursor, batch_sz = int(adapt_extra_ids.shape[0]), 0, max(1, ADAPTIVE_ROUTE_BATCH_ROWS)
            while not should_stop and cursor < n_pool:
                c1 = min(n_pool, cursor + batch_sz)
                _run_extra_routing_pass(
                    adapt_extra_ids[cursor:c1], adapt_extra_domains[cursor:c1],
                    adapt_extra_vm[cursor:c1] if adapt_extra_vm is not None else None,
                )
                eff_route_rows += (c1 - cursor)
                cursor = c1
                should_stop, st_info = stopper.update(route_counts)
            sp_str = f"{st_info['mean_spearman']:.4f}" if st_info["mean_spearman"] is not None else "n/a"
            print(f"[fitq auto_sensitivity] adaptive routing stopped ({st_info['reason'] or 'ceiling_or_pool_reached'}): "
                  f"{eff_route_rows} rows, tail<10={st_info['tail_under_min_frac']:.1%}, spearman={sp_str}",
                  file=sys.stderr, flush=True)

        def _final_norm_from_hist(hist_map: Any) -> torch.Tensor:
            return torch.cat([arch.final(_pack_input_chunk(hist_map, len(sched), r0, min(B, r0 + row_bs))).detach().cpu()
                              for r0 in range(0, B, row_bs)], dim=0)

        if route_only_slice:
            assert cache_path is not None
            if not (is_moe and n_experts > 0):
                raise AutoSensitivityError("--route-only-slice is only valid for MoE models")
            if adapt_extra_ids is None or rs_r1 > int(adapt_extra_ids.shape[0]):
                pool_n = int(adapt_extra_ids.shape[0]) if adapt_extra_ids is not None else 0
                raise AutoSensitivityError(
                    f"--route-only-slice {route_only_slice}: slice [{rs_r0}, {rs_r1}) exceeds adaptive routing pool ({pool_n} rows)"
                )
            _run_extra_routing_pass(
                adapt_extra_ids[rs_r0:rs_r1], adapt_extra_domains[rs_r0:rs_r1],
                adapt_extra_vm[rs_r0:rs_r1] if adapt_extra_vm is not None else None,
            )
            cache_path.mkdir(parents=True, exist_ok=True)
            rs_path = cache_path / f"clean_route_{rs_r0}_{rs_r1}.json"
            atomic_write_json(
                rs_path,
                {
                    "format": CLEAN_ROUTE_FORMAT, "signature": clean_sig,
                    "slice": [int(rs_r0), int(rs_r1)], "rows_used": int(rs_r1 - rs_r0),
                    "route_counts": route_counts,
                },
                indent=2, sort_keys=True, trailing_newline=True,
            )
            prefetcher.clear_cache()
            _free_mem(dev, force=True)
            return {"path": str(rs_path), "clean_only": True, "route_only_slice": [rs_r0, rs_r1], "rows_used": rs_r1 - rs_r0}

        regimes = _layer_regimes(n_layers, arch, loop_passes=loop_passes)
        anchor_layers = _select_anchor_layers(n_layers, loop_passes=loop_passes, regimes=regimes)
        direct_layers = {l for l in ((0, 1, n_layers - 1) if is_2pt else (0, 1)) if 0 <= l < n_layers}
        by_layer: dict[int, list[automap.AllocUnit]] = {}
        for u in units:
            by_layer.setdefault(u.layer, []).append(u)
        my_layers, my_anchor_layers, my_direct_uids, head_shard = _assign_shard_work(
            n_layers, units, anchor_layers, direct_layers, shard_idx, num_shards,
            schedule=sched, return_head_shard=True, is_2pt=is_2pt,
        )
        my_layers_set = set(my_layers)

        probes = {pt: _empty_probe_state(domains, group_names) for pt in probe_tags}

        spill_dir, hist_dir = out_path / f".sens_spill_s{shard_idx}", out_path / f".sens_hist_s{shard_idx}"
        hist_ram_cap_bytes = max(256 << 20, min(2 << 30, stream_ram_cap_bytes // 2) if stream_ram_cap_bytes < (4 << 30) else stream_ram_cap_bytes // 2)
        q_cache_cap_bytes = max(256 << 20, min(16 << 30, stream_ram_cap_bytes // 2))
        streams = _TensorSpillStore(spill_dir, stream_ram_cap_bytes, prefix="s")
        t_sweep0 = time.monotonic()
        prog_tag = (f"clean {cs_idx}/{cs_num}" if clean_shard else "clean") if clean_only else (f"shard {shard_idx}/{num_shards}" if num_shards > 1 else "sweep")
        last_prog_t = t_sweep0
        from fitq.convert.runtime.ux import RollingProgress
        prog_by_phase: dict[str, RollingProgress] = {}

        def _maybe_log_progress(phase: str, done_i: int, total_i: int, extra: str = "") -> None:
            nonlocal last_prog_t
            now = time.monotonic()
            rp = prog_by_phase.get(phase)
            if rp is None or rp.total != total_i:
                rp = prog_by_phase[phase] = RollingProgress(total_i, disk_path=out_path, unit="step")
            rp.mark(done_i, now=now)
            if total_i <= 0 or (now - last_prog_t) < 30.0:
                return
            last_prog_t = now
            pct = 100.0 * float(done_i) / float(total_i)
            sfx = f", {extra}" if extra else ""
            stat_s = rp.format_status(done_i)
            stat_sfx = f", {stat_s}" if stat_s else ""
            print(
                f"[fitq auto_sensitivity] {prog_tag} {phase} {done_i}/{total_i} "
                f"({pct:.0f}%, spill={streams.disk_count}{sfx}{stat_sfx}, {now - t_sweep0:.0f}s)",
                file=sys.stderr, flush=True,
            )

        def _qcache_key(pid: int, pt: str) -> int:
            return (pid << 1) | (1 if pt == "hi" else 0)

        def _standin_param(W: torch.Tensor, u: automap.AllocUnit, u_seed: int, idx_p: int, pt: str):
            if pt == "legacy":
                return _rotated_standin_detail(W, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17, rot_out=True, compute_dev=dev)
            _sname, qmax, clip_sigma = _probe_spec_for_unit(u.role, pt, probe_pair)
            return _rotated_standin_detail(
                W, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17, rot_out=True, compute_dev=dev,
                qmax=qmax, clip_sigma=clip_sigma,
            )

        def _standin_param_pair(W: torch.Tensor, u: automap.AllocUnit, u_seed: int, idx_p: int):
            _, qm_lo, cs_lo = _probe_spec_for_unit(u.role, "lo", probe_pair)
            _, qm_hi, cs_hi = _probe_spec_for_unit(u.role, "hi", probe_pair)
            return _rotated_standin_multi_detail(
                W, [(qm_lo, cs_lo), (qm_hi, cs_hi)], seed=u_seed + idx_p * 17, rot_out=True, compute_dev=dev,
            )

        def _apply_whole_layer_quant_inplace(
            layer_mod, l: int, layer_pfx: str, layer_units: list[automap.AllocUnit], *,
            pt: str = "legacy", q_cache: _TensorSpillStore | None = None, skip_pids: set[int] | None = None,
            matched_by_uid: dict[str, list[torch.nn.Parameter]] | None = None, store_in_qcache: bool = False,
        ) -> None:
            seen_pids: set[int] = set()
            for u in layer_units:
                params = matched_by_uid[u.uid] if (matched_by_uid and u.uid in matched_by_uid) else _match_unit_params(layer_mod, l, layer_pfx, u, st=st)
                u_seed = _unit_seed(u.uid, seed)
                for idx_p, p in enumerate(params):
                    pid = id(p)
                    if pid in seen_pids or (skip_pids is not None and pid in skip_pids):
                        continue
                    seen_pids.add(pid)
                    qkey = _qcache_key(pid, pt)
                    if q_cache is not None and (cached_q := q_cache.get(qkey, p.device)) is not None:
                        p.data.copy_(cached_q)
                        del cached_q
                        continue
                    q_w, _e, _n, _pe = _standin_param(p.data, u, u_seed, idx_p, pt)
                    p.data.copy_(q_w)
                    if store_in_qcache and q_cache is not None:
                        q_cache.put(qkey, q_w, first_wins=True)
                    del q_w

        def _probe_layer(
            layer_mod, l: int, l_apps: list[int], hist_map: Any, y0_by_app: dict[int, torch.Tensor],
            attn_memo: _AttnMemo | None, *, need_iso: bool, need_direct_here: list[automap.AllocUnit],
            need_anchor_here: bool, emit_stream: Callable,
            wave_filter: dict[str, dict[str, Any]] | None = None,
        ) -> None:
            """Unified per-layer unit/submap/whole-layer perturbation engine (1-pt & 2-pt, non-looped & looped)."""
            layer_units, layer_pfx = by_layer.get(l, []), arch.layer_prefix(l)
            grp_fn = (lambda u: _role_group_of_unit(u.uid, u.role)) if is_2pt else (lambda u: _sublayer_of_role(u.role))
            nonempty_grps = [(g, us) for g in sub_order if (us := [u for u in layer_units if grp_fn(u) == g])]
            need_submap = bool(need_anchor_here and len(nonempty_grps) >= 2)
            active_pts = probe_tags if (need_iso or wave_filter is None) else tuple(pt for pt in probe_tags if pt in wave_filter)
            if not active_pts:
                return
            all_sub_grps = {g for g, _ in nonempty_grps} if need_submap else set()
            all_direct_uids_set = {u.uid for u in need_direct_here}
            any_submap = any(
                bool(wave_filter.get(pt, {}).get("sub_grps")) if wave_filter is not None else need_submap
                for pt in active_pts
            )
            any_map = any(
                bool(wave_filter.get(pt, {}).get("map")) if wave_filter is not None else bool(need_anchor_here)
                for pt in active_pts
            )
            any_whole = bool(need_iso or any_map or any_submap)
            req_direct_uids = (
                {uid for pt in active_pts for uid in wave_filter.get(pt, {}).get("direct_uids", ())}
                if wave_filter is not None else all_direct_uids_set
            )
            units_needed = layer_units if (need_iso or any_submap or any_map) else [u for u in need_direct_here if u.uid in req_direct_uids]
            matched_by_uid = {u.uid: _match_unit_params(layer_mod, l, layer_pfx, u, st=st) for u in units_needed}
            q_res_gib = _qcache_reserve_gib(dev)
            q_cache = (_TensorSpillStore(spill_dir / f"qcache_l{l}", q_cache_cap_bytes, prefix="q",
                                         vram_dev=dev, vram_cap_bytes=_vram_budget_bytes(dev, reserve_gib=q_res_gib),
                                         vram_reserve_gib=q_res_gib)
                       if ((any_whole and (units_needed or any_submap)) or (is_2pt and len(active_pts) > 1 and bool(units_needed))) else None)
            y0_src_map: dict[int, torch.Tensor] = {}
            y0_norms_dev: dict[int, torch.Tensor] = {}
            if need_iso:
                pin_budget = min(2 << 30, _vram_budget_bytes(dev, reserve_gib=4.0)) if dev.type == "cuda" else 0
                pin_used = 0
                for a_i, y0 in y0_by_app.items():
                    yb_b = int(y0.numel()) * int(y0.element_size())
                    if dev.type == "cuda" and (pin_used + yb_b) <= pin_budget:
                        y0_src = y0.to(dev)
                        pin_used += yb_b
                    else:
                        y0_src = y0
                    y0_src_map[a_i] = y0_src
                    n_vec = torch.empty(B, dtype=torch.float32, device=dev)
                    for r0 in range(0, B, row_bs):
                        r1 = min(B, r0 + row_bs)
                        c0 = y0_src[r0:r1] if _same_device(y0_src.device, dev) else y0_src[r0:r1].to(dev)
                        c0_f = c0.float()
                        if valid_mask is not None and c0_f.ndim >= 3:
                            c0_f = torch.where(valid_mask[r0:r1].to(dev).unsqueeze(-1), c0_f, 0.0)
                        n_vec[r0:r1] = c0_f.reshape(r1 - r0, -1).norm(dim=-1).clamp_min(1e-12)
                        del c0, c0_f
                    y0_norms_dev[a_i] = n_vec

            hi_stats: dict[tuple[str, int, int], tuple[float, float, list[float] | None]] = {}
            try:
                for pt_idx, pt in enumerate(active_pts):
                    is_last_pt = pt_idx == len(active_pts) - 1
                    wf = wave_filter.get(pt) if wave_filter is not None else None
                    pt_direct_uids = (set(wf["direct_uids"]) if wf is not None else set()) if wave_filter is not None else all_direct_uids_set
                    pt_sub_grps = (set(wf["sub_grps"]) if wf is not None else set()) if wave_filter is not None else all_sub_grps
                    pt_want_map = (bool(wf["map"]) if wf is not None else False) if wave_filter is not None else bool(need_anchor_here)
                    pt_need_submap = bool(pt_sub_grps)
                    pt_need_whole = bool(need_iso or pt_want_map or pt_need_submap)
                    pt_units_to_probe = layer_units if need_iso else [u for u in need_direct_here if u.uid in pt_direct_uids]
                    ps = probes[pt]
                    want_re_pt = pt in ("legacy", "hi")
                    single_grp_by_uid = {us[0].uid: g for g, us in nonempty_grps if len(us) == 1} if need_submap else {}
                    emitted_sub_grps: set[str] = set()
                    probe_order, keep_last_inplace = _order_probe_units(
                        pt_units_to_probe, matched_by_uid, need_iso, (need_iso or pt_want_map), allow_keep_last=(not pt_need_submap),
                    )
                    already_q_pids: set[int] = set()
                    last_keep_params: list[torch.nn.Parameter] = []
                    last_keep_saved: list[torch.Tensor] | None = None
                    single_unit_y_q: torch.Tensor | None = None
                    single_unit_iso_sq_dev: torch.Tensor | None = None

                    for idx_u, u in enumerate(probe_order):
                        is_last_keep = keep_last_inplace and (idx_u == len(probe_order) - 1)
                        params = matched_by_uid[u.uid]
                        want_re = bool(want_re_pt and need_iso and is_moe and n_experts > 0 and u.role == "experts")
                        if is_last_keep and not is_last_pt:
                            saved = None
                            last_keep_params = list(params)
                            last_keep_saved = _save_params(params, dev)
                        else:
                            saved = None if is_last_keep else _save_params(params, dev)
                        orig_re_w = (saved[0] if (want_re and saved is not None and len(saved) == 1)
                                     else (last_keep_saved[0] if (want_re and is_last_keep and last_keep_saved is not None and len(last_keep_saved) == 1)
                                           else (_save_params(params, dev)[0] if (want_re and len(params) == 1) else None)))
                        tot_err_sq = tot_norm_sq = 0.0
                        u_seed = _unit_seed(u.uid, seed)
                        for idx_p, p in enumerate(params):
                            pid = id(p)
                            if is_2pt and pt == "hi" and (u.uid, idx_p, pid) in hi_stats and q_cache is not None:
                                cached_hi = q_cache.get(_qcache_key(pid, "hi"), p.device)
                            else:
                                cached_hi = None
                            if cached_hi is not None:
                                err_sq, norm_sq, per_exp_err = hi_stats[(u.uid, idx_p, pid)]
                                p.data.copy_(cached_hi)
                                if is_last_keep:
                                    already_q_pids.add(pid)
                                del cached_hi
                            elif is_2pt and pt == "lo" and ("hi" in active_pts) and _standin_pair_enabled() and q_cache is not None and q_cache.can_fit_in_mem_or_vram(p.data):
                                (q_w, err_sq, norm_sq, per_exp_err), (q_hi, e_hi, n_hi, pe_hi) = _standin_param_pair(p.data, u, u_seed, idx_p)
                                p.data.copy_(q_w)
                                if not is_last_keep and pt_need_whole:
                                    q_cache.put(_qcache_key(pid, "lo"), q_w, first_wins=True)
                                if is_last_keep:
                                    already_q_pids.add(pid)
                                del q_w
                                if q_cache.can_fit_in_mem_or_vram(q_hi):
                                    q_cache.put(_qcache_key(pid, "hi"), q_hi, first_wins=True)
                                    hi_stats[(u.uid, idx_p, pid)] = (e_hi, n_hi, pe_hi)
                                del q_hi
                            else:
                                q_w, err_sq, norm_sq, per_exp_err = _standin_param(p.data, u, u_seed, idx_p, pt)
                                p.data.copy_(q_w)
                                if q_cache is not None and not is_last_keep and pt_need_whole:
                                    q_cache.put(_qcache_key(pid, pt), q_w, first_wins=True)
                                if is_last_keep:
                                    already_q_pids.add(pid)
                                del q_w
                            tot_err_sq += err_sq
                            tot_norm_sq += norm_sq
                            if want_re_pt and need_iso and u.role == "experts" and per_exp_err is not None and len(per_exp_err) == n_experts:
                                expert_errors[u.uid] = per_exp_err

                        ex_mod = (arch.experts(layer_mod) if hasattr(arch, "experts") else None) if (want_re and orig_re_w is not None and len(params) == 1 and params[0].ndim == 3) else None
                        re_ctx = ({"ex_mod": ex_mod, "kind": "down" if u.uid.endswith(".down") else "gate_up", "orig_w": orig_re_w,
                                   "e_acc": torch.zeros((n_experts, n_doms), dtype=torch.float64, device=dev),
                                   "c_acc": torch.zeros((n_experts, n_doms), dtype=torch.int64, device=dev) if l not in re_counts_done_layers else None}
                                  if ex_mod is not None else None)
                        pure_mlp = attn_memo is not None and attn_memo.is_pure_mlp(params)
                        sg_name = single_grp_by_uid.get(u.uid)
                        is_single_unit_layer = is_last_keep and len(layer_units) == 1 and len(l_apps) == 1
                        need_first_out = bool((u.uid in pt_direct_uids) or (sg_name is not None and sg_name in pt_sub_grps) or (is_single_unit_layer and pt_want_map))
                        iso_sq_accum_dev = torch.zeros(B, dtype=torch.float64, device=dev) if need_iso else None
                        first_y_q: torch.Tensor | None = None
                        for app_idx in (l_apps if need_iso else [l_apps[0]]):
                            a_mode = ("replay" if (pure_mlp and attn_memo.has_app(app_idx))
                                      else ("record" if (pure_mlp and attn_memo.can_record(app_idx)) else "off"))
                            want_out_app = bool(need_first_out and app_idx == l_apps[0])
                            iso_arg = (y0_src_map[app_idx], y0_norms_dev[app_idx], iso_sq_accum_dev) if (need_iso and iso_sq_accum_dev is not None) else None
                            y_q = _run_layer_batched(
                                layer_mod, l, hist_map, app_idx, record_routes=False,
                                attn_memo=attn_memo if pure_mlp else None, attn_mode=a_mode,
                                routed_energy_ctx=re_ctx, iso_ref=iso_arg, return_output=want_out_app,
                            )
                            if want_out_app:
                                first_y_q = y_q
                            else:
                                del y_q
                        if re_ctx is not None:
                            if not bool(torch.isfinite(re_ctx["e_acc"]).all()):
                                raise AutoSensitivityError(f"non-finite routed output-perturbation energy on {u.uid}")
                            for mat, sec, cast in ((re_ctx["e_acc"], str(re_ctx["kind"]), float), (re_ctx["c_acc"], "counts", int)):
                                if mat is not None:
                                    m_list = mat.detach().cpu().tolist()
                                    for di, d in enumerate(domains):
                                        routed_energy[sec][d][str(l)] = [cast(m_list[e_i][di]) for e_i in range(n_experts)]
                                    if sec == "counts":
                                        re_counts_done_layers.add(l)
                        del re_ctx, orig_re_w
                        if need_iso and iso_sq_accum_dev is not None:
                            if not bool(torch.isfinite(iso_sq_accum_dev).all()):
                                raise AutoSensitivityError(f"non-finite isolated error on {u.uid}")
                            iso_sq_per_row = (iso_sq_accum_dev / float(len(l_apps))).cpu().tolist()
                            def_mse = WIDTH_MSE["2.5"] if pt == "lo" else WIDTH_MSE["t5"]
                            frob_mse = (tot_err_sq / tot_norm_sq) if tot_norm_sq > 0.0 else def_mse
                            for d, r_idxs in dom_rows.items():
                                ps["unit_iso_sq_by_domain"][d][u.uid] = [sum(iso_sq_per_row[r] for r in r_idxs) / float(len(r_idxs)), frob_mse]
                        if u.uid in pt_direct_uids and first_y_q is not None:
                            emit_stream("direct", u.uid, first_y_q, pt=pt, l=l, start_app=l_apps[0], unit=u,
                                        also_submap=(l, sg_name) if (sg_name and need_submap) else None)
                            if sg_name is not None:
                                emitted_sub_grps.add(sg_name)
                        elif sg_name is not None and sg_name in pt_sub_grps and first_y_q is not None:
                            emit_stream("submap", (l, sg_name), first_y_q, pt=pt, l=l, start_app=l_apps[0], sublayer=sg_name)
                            emitted_sub_grps.add(sg_name)
                        if is_single_unit_layer:
                            single_unit_y_q = first_y_q
                            single_unit_iso_sq_dev = iso_sq_accum_dev
                        else:
                            del first_y_q, iso_sq_accum_dev
                        if saved is not None:
                            _restore_params(params, saved, dev)
                            del saved

                    if pt_need_whole:
                        first_layer_y_q: torch.Tensor | None = None
                        layer_iso_sq_accum_dev = torch.zeros(B, dtype=torch.float64, device=dev) if need_iso else None
                        if single_unit_iso_sq_dev is not None or single_unit_y_q is not None:
                            first_layer_y_q, single_unit_y_q = single_unit_y_q, None
                            if need_iso and single_unit_iso_sq_dev is not None:
                                layer_iso_sq_accum_dev = single_unit_iso_sq_dev
                                single_unit_iso_sq_dev = None
                            if last_keep_saved is not None:
                                _restore_params(last_keep_params, last_keep_saved, dev)
                                last_keep_saved = None
                                last_keep_params = []
                        else:
                            if pt_need_submap:
                                for g_name, g_units in nonempty_grps:
                                    if g_name not in pt_sub_grps or g_name in emitted_sub_grps:
                                        continue
                                    g_params = [p for ug in g_units for p in matched_by_uid[ug.uid]]
                                    saved_g = _save_params(g_params, dev)
                                    _apply_whole_layer_quant_inplace(
                                        layer_mod, l, layer_pfx, g_units, pt=pt, q_cache=q_cache,
                                        skip_pids=already_q_pids, matched_by_uid=matched_by_uid, store_in_qcache=True,
                                    )
                                    g_pure_mlp = attn_memo is not None and attn_memo.is_pure_mlp(g_params)
                                    g_a_mode = (
                                        "replay" if (g_pure_mlp and attn_memo.has_app(l_apps[0]))
                                        else ("record" if (g_pure_mlp and attn_memo.can_record(l_apps[0])) else "off")
                                    )
                                    sub_y = _run_layer_batched(
                                        layer_mod, l, hist_map, l_apps[0], record_routes=False,
                                        attn_memo=attn_memo if g_pure_mlp else None,
                                        attn_mode=g_a_mode,
                                    )
                                    assert sub_y is not None
                                    emit_stream("submap", (l, g_name), sub_y, pt=pt, l=l, start_app=l_apps[0], sublayer=g_name)
                                    _restore_params(g_params, saved_g, dev)
                                    del saved_g
                            if need_iso or pt_want_map:
                                need_restore_whole = not is_last_pt
                                all_params = (
                                    [p for ua in layer_units for p in matched_by_uid[ua.uid] if id(p) not in already_q_pids]
                                    if need_restore_whole else []
                                )
                                saved_all = _save_params(all_params, dev) if (need_restore_whole and all_params) else None
                                _apply_whole_layer_quant_inplace(
                                    layer_mod, l, layer_pfx, layer_units, pt=pt, q_cache=q_cache,
                                    skip_pids=already_q_pids, matched_by_uid=matched_by_uid,
                                )
                                for app_idx in (l_apps if need_iso else [l_apps[0]]):
                                    want_out_l = bool(pt_want_map and app_idx == l_apps[0])
                                    iso_arg_l = (y0_src_map[app_idx], y0_norms_dev[app_idx], layer_iso_sq_accum_dev) if (need_iso and layer_iso_sq_accum_dev is not None) else None
                                    y_ql = _run_layer_batched(
                                        layer_mod, l, hist_map, app_idx, record_routes=False,
                                        iso_ref=iso_arg_l, return_output=want_out_l,
                                    )
                                    if want_out_l:
                                        first_layer_y_q = y_ql
                                    else:
                                        del y_ql
                                if saved_all is not None:
                                    _restore_params(all_params, saved_all, dev)
                                    del saved_all
                                if last_keep_saved is not None:
                                    _restore_params(last_keep_params, last_keep_saved, dev)
                                    last_keep_saved = None
                                    last_keep_params = []
                        if need_iso and layer_iso_sq_accum_dev is not None:
                            if not bool(torch.isfinite(layer_iso_sq_accum_dev).all()):
                                raise AutoSensitivityError(f"non-finite whole-layer isolated error on layer {l}")
                            layer_iso_sq_per_row = (layer_iso_sq_accum_dev / float(len(l_apps))).cpu().tolist()
                            for d, r_idxs in dom_rows.items():
                                ps["layer_iso_sq_by_domain"][d][l] = sum(layer_iso_sq_per_row[r] for r in r_idxs) / float(len(r_idxs))
                        if pt_want_map and first_layer_y_q is not None:
                            emit_stream("map", l, first_layer_y_q, pt=pt, l=l, start_app=l_apps[0])
                        del first_layer_y_q, layer_iso_sq_accum_dev
                    elif last_keep_saved is not None:
                        _restore_params(last_keep_params, last_keep_saved, dev)
                        last_keep_saved = None
                        last_keep_params = []
                    if q_cache is not None and not is_last_pt:
                        q_cache.pop_matching(lambda k: (k & 1) == 0)
            finally:
                y0_src_map.clear()
                y0_norms_dev.clear()
                if q_cache is not None:
                    q_cache.clear()
                if attn_memo is not None:
                    attn_memo.clear()

        def _write_clean_step(filename: str, t_cpu: torch.Tensor) -> dict[str, Any]:
            assert cache_path is not None
            if clean_shard:
                return pwrite_raw_tensor_rows(cache_path, filename, t_cpu, cs_r0, B_full)
            return _write_clean_bin(cache_path, filename, t_cpu)

        def _finalize_clean_routes_and_cache(final_hist_map: Any) -> tuple[torch.Tensor | None, dict | None]:
            """Validate route_counts, compute/load final-norm hidden states, and write clean cache if requested."""
            nonlocal route_counts
            if clean_reader is not None:
                if is_moe and n_experts > 0 and shard_idx == 0:
                    route_counts = clean_reader.route_counts or {}
                    if sum(sum(c) for dm in route_counts.values() for c in dm.values()) <= 0:
                        raise AutoSensitivityError("MoE route_counts captured 0 routed tokens in clean cache (router/experts hook matched no routing indices)")
                return clean_reader.get_final_norm(), None
            if clean_shard:
                assert cache_path is not None
                fn_meta = _write_clean_step("h_final_norm.bin", _final_norm_from_hist(final_hist_map)) if B > 0 else None
                cache_path.mkdir(parents=True, exist_ok=True)
                sh_meta_p = cache_path / f"clean_shard_{cs_idx}.json"
                atomic_write_json(sh_meta_p, {
                    "format": CLEAN_SHARD_FORMAT, "shard": int(cs_idx), "num_shards": int(cs_num),
                    "signature": clean_sig, "row_range": [int(cs_r0), int(cs_r1)], "total_rows": int(B_full),
                    "extra_row_range": [int(cs_e0), int(cs_e1)],
                    "entries": clean_entries_written if B > 0 else None, "final_norm": fn_meta,
                    "route_counts": route_counts if (is_moe and n_experts > 0) else None,
                    "route_rows_used": int(B + (cs_e1 - cs_e0)),
                    "is_moe": bool(is_moe), "n_experts": int(n_experts), "n_layers": int(n_layers),
                    "is_adaptive_route": bool(is_adaptive_route), "adapt_pool_rows": int(adapt_pool_rows),
                    "route_ceiling": int(route_ceiling), "domains": list(domains),
                }, indent=2, sort_keys=True, trailing_newline=True)
                prefetcher.clear_cache()
                _free_mem(dev, force=True)
                return None, {"path": str(sh_meta_p), "clean_only": True, "clean_shard": clean_shard}
            _run_adaptive_routing_batches()
            if need_clean_routes and sum(sum(c) for dm in route_counts.values() for c in dm.values()) <= 0:
                raise AutoSensitivityError("MoE route_counts captured 0 routed tokens during clean reference pass (router/experts hook matched no routing indices)")
            h_fn = _final_norm_from_hist(final_hist_map)
            if write_clean_cache and cache_path is not None:
                fn_meta = _write_clean_step("h_final_norm.bin", h_fn)
                atomic_write_json(cache_path / "clean_meta.json", {
                    "signature": clean_sig, "entries": clean_entries_written, "final_norm": fn_meta,
                    "route_counts": route_counts if (is_moe and n_experts > 0) else None, "route_rows_used": int(eff_route_rows),
                }, indent=2, sort_keys=True, trailing_newline=True)
                if clean_only:
                    if route_counts:
                        _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)
                    prefetcher.clear_cache()
                    _free_mem(dev, force=True)
                    return None, {"path": str(cache_path / "clean_meta.json"), "clean_only": True}
            if shard_idx != 0:
                route_counts = {}
            return h_fn, None

        W_head_dev: torch.Tensor | None = None
        head_u = None
        keep_head_on_dev = False

        def _ensure_head_dev() -> torch.Tensor:
            nonlocal W_head_dev, head_u, keep_head_on_dev
            if W_head_dev is None:
                W_head_dev = arch.head_weight().detach().to(dev, dtype)
                head_u = head_a8_rht(int(W_head_dev.shape[1]), seed, dev) if use_a8 else None
                hb = int(W_head_dev.numel()) * int(W_head_dev.element_size())
                keep_head_on_dev = (dev.type != "cuda") or (_vram_budget_bytes(dev, reserve_gib=8.0) >= 2 * hb)
            return W_head_dev

        def _release_head_if_tight() -> None:
            nonlocal W_head_dev, head_u
            if not keep_head_on_dev and W_head_dev is not None:
                W_head_dev = None
                head_u = None
                _free_mem(dev)

        def _score_eval_items(items: list[tuple[str, str, Any, torch.Tensor, tuple[int, str] | None]], h_fn_cpu: torch.Tensor) -> None:
            if not items:
                return
            w_h = _ensure_head_dev()
            kl_batches = _stream_kl_batched(
                arch, h_fn_cpu, w_h, [it[3] for it in items], dev, dtype,
                mode="hidden", head_u=head_u, kl_mask=kl_mask, valid_mask=valid_mask,
            )
            for (pt, kind, key, _hn, also_submap), kl_rows in zip(items, kl_batches):
                ps = probes[pt]
                for d, r_idxs in dom_rows.items():
                    d_kl = sum(kl_rows[r] for r in r_idxs) / float(len(r_idxs))
                    if kind == "map":
                        ps["layer_map_kl_by_domain"][d][int(key)] = max(d_kl, 1e-12)
                    elif kind == "submap":
                        ps["sublayer_map_kl_by_domain"][d][str(key[1])][int(key[0])] = max(d_kl, 1e-12)
                    else:
                        ps["direct_unit_kl_by_domain"][d][str(key)] = max(d_kl, 0.0)
                        if also_submap is not None:
                            ps["sublayer_map_kl_by_domain"][d][str(also_submap[1])][int(also_submap[0])] = max(d_kl, 1e-12)
            items.clear()
            _release_head_if_tight()

        if clean_reader is not None and not getattr(arch, "tied", False) and hasattr(arch, "embed_w"):
            arch.embed_w = None
            _free_mem(dev)

        h_embed_cpu: torch.Tensor | None = None
        clean_entries_written: dict[str, dict[str, Any]] = {}
        if clean_reader is None and B > 0:
            h_embed_cpu = torch.cat([(arch.history_out(eb) if has_history else eb).detach().cpu()
                                     for r0 in range(0, B, row_bs) for eb in (arch.embed(ids[r0:min(B, r0 + row_bs)]),)], dim=0)
            if write_clean_cache and cache_path is not None:
                clean_entries_written["0"] = _write_clean_step("h000.bin", h_embed_cpu)

        origin_hist_dir = out_path / f".sens_orig_s{shard_idx}"
        origin_hist: _TensorSpillStore | None = None
        last_use = _compute_last_use(len(sched) + 1)
        origin_layers = sorted(my_anchor_layers | {u.layer for u in units if u.uid in my_direct_uids})
        total_planned_streams = 0 if clean_only else sum(
            len(enumerate_layer_stream_items(
                l, by_layer.get(l, []), is_anchor=(l in my_anchor_layers),
                my_direct_uids=my_direct_uids, is_2pt=is_2pt, sub_order=sub_order,
            )) * len(probe_tags)
            for l in origin_layers
        )
        sample_slot = clean_reader.get_full(0) if clean_reader is not None else h_embed_cpu
        slot_bytes = max(1, int(sample_slot.numel()) * int(sample_slot.element_size())) if sample_slot is not None else 1
        del sample_slot
        est_live_slots = (
            max(2, max((sum(1 for k_i in range(a_i + 2) if last_use.get(k_i, -1) > a_i) + 1) for a_i in range(len(sched))) if sched else 2)
            if has_history else 1
        )
        eff_shards = cs_num if clean_shard else num_shards
        W_wave = resolve_stream_wave_size(
            stream_wave_size, stream_ram_cap_bytes=stream_ram_cap_bytes * eff_shards, slot_bytes=slot_bytes,
            est_live_slots_per_stream=est_live_slots, total_streams=total_planned_streams,
            has_history=has_history, num_shards=eff_shards,
        )
        waves, _ = (([], 0) if clean_only else plan_stream_waves(
            origin_layers, by_layer, my_anchor_layers=my_anchor_layers, my_direct_uids=my_direct_uids,
            probe_tags=probe_tags, is_2pt=is_2pt, sub_order=sub_order, wave_size=W_wave,
        ))
        iso_wave_owner: dict[int, int] = {}
        for w_idx, w_spec in enumerate(waves):
            for l_orig in w_spec:
                if l_orig in my_layers_set and l_orig not in iso_wave_owner:
                    iso_wave_owner[l_orig] = w_idx
        standalone_iso_layers = [l for l in sorted(my_layers_set) if l not in iso_wave_owner]

        if clean_shard and B == 0:
            if extra_route_ids is not None and int(extra_route_ids.shape[0]) > 0:
                _run_extra_routing_pass(extra_route_ids, extra_route_domains)
            _, early_ret = _finalize_clean_routes_and_cache(None)
            assert early_ret is not None
            return early_ret

        if not is_looped and not has_history:
            def _run_nl_wave(w_idx: int, w_spec: dict[int, dict[str, dict[str, Any]]], src_store: Any, h_fn_cpu: torch.Tensor, *, allow_iso: bool) -> None:
                wave_streams: list[list[Any]] = []
                def _emit_w(kind, key, tensor, *, pt="legacy", also_submap=None, **_kw):
                    wave_streams.append([pt, kind, key, streams.alloc_slot(tensor), also_submap])
                min_l = min(w_spec.keys())
                for l in range(min_l, n_layers):
                    nxt_l = l + 1 if l + 1 < n_layers else None
                    with _ple_ctx([l]):
                        layer_mod = prefetcher.build(l, nxt_l)
                        with a8_layer_context(layer_mod, arch, l, seed, device=dev, enabled=use_a8):
                            for st_item in wave_streams:
                                cur_h = streams.get_full(st_item[3], drop_cache=True)
                                streams.put(st_item[3], _run_layer_batched(layer_mod, l, {l: cur_h}, l, record_routes=False), overwrite_file=True)
                                del cur_h
                            if l in w_spec:
                                do_iso = bool(allow_iso and iso_wave_owner.get(l) == w_idx)
                                h_cur_o = src_store.get_full(l)
                                h_out_o = src_store.get_full(l + 1) if do_iso else None
                                h_cur_run = (h_cur_o.to(dev, dtype) if (dev.type == "cuda" and int(h_cur_o.numel()) * int(h_cur_o.element_size())
                                             <= min(2 << 30, _vram_budget_bytes(dev, reserve_gib=6.0))) else h_cur_o)
                                attn_memo = _AttnMemo(layer_mod, dev=dev)
                                need_direct_here = [u for u in by_layer.get(l, []) if u.uid in my_direct_uids]
                                _probe_layer(layer_mod, l, [l], {l: h_cur_run}, ({l: h_out_o} if h_out_o is not None else {}),
                                             attn_memo, need_iso=do_iso, need_direct_here=need_direct_here,
                                             need_anchor_here=(l in my_anchor_layers), emit_stream=_emit_w, wave_filter=w_spec[l])
                                del h_cur_run, h_cur_o, h_out_o
                        del layer_mod
                    _free_mem(dev)
                    _maybe_log_progress(f"wave {w_idx + 1}/{len(waves)}", l - min_l + 1, n_layers - min_l, f"streams={len(wave_streams)}")
                wave_eval: list[tuple[str, str, Any, torch.Tensor, tuple[int, str] | None]] = []
                for pt, kind, key, slot, also_submap in wave_streams:
                    end_h = streams.get_full(slot, drop_cache=True)
                    wave_eval.append((pt, kind, key, _final_norm_from_hist({len(sched): end_h}), also_submap))
                    del end_h
                    streams.pop(slot)
                wave_streams.clear()
                _score_eval_items(wave_eval, h_fn_cpu)
                _free_mem(dev)

            if clean_reader is not None:
                h_final_norm_cpu, early_ret = _finalize_clean_routes_and_cache(clean_reader)
                if early_ret is not None:
                    return early_ret
                assert h_final_norm_cpu is not None
                for pos_i, l in enumerate(standalone_iso_layers):
                    nxt_i = standalone_iso_layers[pos_i + 1] if pos_i + 1 < len(standalone_iso_layers) else None
                    with _ple_ctx([l]):
                        layer_mod = prefetcher.build(l, nxt_i)
                        h_cur_cpu, h_out_cpu = clean_reader.get_full(l), clean_reader.get_full(l + 1)
                        h_cur_run = (h_cur_cpu.to(dev, dtype) if (dev.type == "cuda" and int(h_cur_cpu.numel()) * int(h_cur_cpu.element_size())
                                     <= min(2 << 30, _vram_budget_bytes(dev, reserve_gib=6.0))) else h_cur_cpu)
                        attn_memo = _AttnMemo(layer_mod, dev=dev)
                        with a8_layer_context(layer_mod, arch, l, seed, device=dev, enabled=use_a8):
                            _probe_layer(layer_mod, l, [l], {l: h_cur_run}, {l: h_out_cpu}, attn_memo,
                                         need_iso=True, need_direct_here=[], need_anchor_here=False,
                                         emit_stream=lambda *_a, **_k: None)
                        del h_cur_run, h_cur_cpu, h_out_cpu, layer_mod
                    _free_mem(dev)
                    _maybe_log_progress("iso_layer", pos_i + 1, len(standalone_iso_layers))
                for w_idx, w_spec in enumerate(waves):
                    _run_nl_wave(w_idx, w_spec, clean_reader, h_final_norm_cpu, allow_iso=True)
            else:
                fused_streams: list[list[Any]] = []
                h_extra_cpu: torch.Tensor | None = None
                defer_extra_routes = False
                layers_to_run, h_cur_cpu = list(range(n_layers)), h_embed_cpu
                if need_clean_routes and extra_route_ids is not None and int(extra_route_ids.shape[0]) > 0:
                    row_b_est = int(h_cur_cpu[0].numel()) * int(h_cur_cpu.element_size()) if (h_cur_cpu is not None and h_cur_cpu.shape[0] > 0) else 0
                    if int(extra_route_ids.shape[0]) * row_b_est <= max(512 << 20, stream_ram_cap_bytes // 2):
                        h_extra_cpu = torch.cat([arch.embed(extra_route_ids[r0:min(int(extra_route_ids.shape[0]), r0 + row_bs)]).detach().cpu()
                                                 for r0 in range(0, int(extra_route_ids.shape[0]), row_bs)], dim=0)
                    else:
                        defer_extra_routes = True
                del h_embed_cpu
                use_multi_wave_nl = (not clean_only) and (len(waves) > 1)
                w0_spec = waves[0] if use_multi_wave_nl else None
                later_origins = {l_o for w in waves[1:] for l_o in w} if use_multi_wave_nl else set()
                if later_origins:
                    origin_hist = _TensorSpillStore(origin_hist_dir, hist_ram_cap_bytes, prefix="oh")

                def _emit_fused(kind, key, tensor, *, pt="legacy", also_submap=None, **_kw):
                    fused_streams.append([pt, kind, key, streams.alloc_slot(tensor), also_submap])

                for pos_l, l in enumerate(layers_to_run):
                    nxt_l = layers_to_run[pos_l + 1] if pos_l + 1 < len(layers_to_run) else None
                    ple_ids = (ids, extra_route_ids) if (h_extra_cpu is not None and extra_route_ids is not None) else (ids,)
                    if origin_hist is not None and l in later_origins and h_cur_cpu is not None:
                        origin_hist.put(l, h_cur_cpu)
                    with _ple_ctx([l], *ple_ids):
                        layer_mod = prefetcher.build(l, nxt_l)
                        need_iso = (not clean_only) and (l in my_layers_set)
                        wf_l = (w0_spec.get(l, {}) if w0_spec is not None else None)
                        need_direct_here = [] if clean_only else [u for u in by_layer.get(l, []) if u.uid in my_direct_uids]
                        need_anchor_here = (not clean_only) and (l in my_anchor_layers)
                        want_probe = bool(need_iso or (bool(wf_l) if wf_l is not None else (need_direct_here or need_anchor_here)))
                        attn_memo = _AttnMemo(layer_mod, dev=dev) if want_probe else None
                        want_pin = dev.type == "cuda" and want_probe
                        h_cur_run = (h_cur_cpu.to(dev, dtype) if (want_pin and int(h_cur_cpu.numel()) * int(h_cur_cpu.element_size())
                                     <= min(2 << 30, _vram_budget_bytes(dev, reserve_gib=6.0))) else h_cur_cpu)
                        with a8_layer_context(layer_mod, arch, l, seed, device=dev, enabled=use_a8):
                            h_out_cpu = _run_layer_batched(layer_mod, l, {l: h_cur_run}, l, record_routes=need_clean_routes,
                                                           attn_memo=attn_memo, attn_mode="record" if attn_memo is not None else "off")
                            if write_clean_cache and cache_path is not None:
                                clean_entries_written[str(l + 1)] = _write_clean_step(f"h{l + 1:03d}.bin", h_out_cpu)
                            if h_extra_cpu is not None and extra_route_ids is not None:
                                h_extra_cpu = _run_layer_batched(layer_mod, l, {l: h_extra_cpu}, l, record_routes=True,
                                                                 tok_ids=extra_route_ids, tok_domains=extra_route_domains,
                                                                 tok_valid_mask=extra_route_vm)
                            for st_item in fused_streams:
                                cur_h = streams.get_full(st_item[3], drop_cache=True)
                                streams.put(st_item[3], _run_layer_batched(layer_mod, l, {l: cur_h}, l, record_routes=False), overwrite_file=True)
                                del cur_h
                            if want_probe:
                                _probe_layer(layer_mod, l, [l], {l: h_cur_run}, {l: h_out_cpu}, attn_memo,
                                             need_iso=need_iso, need_direct_here=need_direct_here,
                                             need_anchor_here=need_anchor_here, emit_stream=_emit_fused, wave_filter=wf_l)
                        del h_cur_run, layer_mod
                        h_cur_cpu = h_out_cpu
                        del h_out_cpu
                    _free_mem(dev)
                    _maybe_log_progress("layer", pos_l + 1, len(layers_to_run), f"streams={len(fused_streams)}")

                del h_extra_cpu
                if defer_extra_routes and extra_route_ids is not None:
                    _run_extra_routing_pass(extra_route_ids, extra_route_domains, extra_route_vm)
                h_final_norm_cpu, early_ret = _finalize_clean_routes_and_cache({len(sched): h_cur_cpu})
                del h_cur_cpu
                if early_ret is not None:
                    return early_ret
                assert h_final_norm_cpu is not None
                wave_eval = []
                for pt, kind, key, slot, also_submap in fused_streams:
                    end_h = streams.get_full(slot, drop_cache=True)
                    wave_eval.append((pt, kind, key, _final_norm_from_hist({len(sched): end_h}), also_submap))
                    del end_h
                    streams.pop(slot)
                fused_streams.clear()
                _score_eval_items(wave_eval, h_final_norm_cpu)
                _free_mem(dev)
                if use_multi_wave_nl and origin_hist is not None:
                    for w_idx, w_spec in enumerate(waves[1:], start=1):
                        _run_nl_wave(w_idx, w_spec, origin_hist, h_final_norm_cpu, allow_iso=False)
                    origin_hist.clear()
        else:
            if clean_reader is not None:
                hist_store = clean_reader
            else:
                hist_store = _TensorSpillStore(hist_dir, hist_ram_cap_bytes, prefix="h")
                hist_store.put(0, h_embed_cpu)
                del h_embed_cpu
                for app_idx, (l, _p) in enumerate(sched):
                    nxt_l = sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None
                    with _ple_ctx([l]):
                        layer_mod = prefetcher.build(l, nxt_l)
                        with a8_layer_context(layer_mod, arch, l, seed, device=dev, enabled=use_a8):
                            y_clean = _run_layer_batched(layer_mod, l, hist_store, app_idx, record_routes=need_clean_routes)
                        hist_store.put(app_idx + 1, y_clean)
                        if write_clean_cache and cache_path is not None:
                            clean_entries_written[str(app_idx + 1)] = _write_clean_step(f"h{app_idx + 1:03d}.bin", y_clean)
                        del y_clean, layer_mod
                    _free_mem(dev)
                    _maybe_log_progress("clean_step", app_idx + 1, len(sched))
                if need_clean_routes and extra_route_ids is not None and int(extra_route_ids.shape[0]) > 0:
                    _run_extra_routing_pass(extra_route_ids, extra_route_domains, extra_route_vm)
            h_final_norm_cpu, early_ret = _finalize_clean_routes_and_cache(hist_store)
            if early_ret is not None:
                return early_ret
            assert h_final_norm_cpu is not None
            _free_mem(dev)

            for pos_i, l in enumerate(standalone_iso_layers):
                nxt_i = standalone_iso_layers[pos_i + 1] if pos_i + 1 < len(standalone_iso_layers) else None
                with _ple_ctx([l]):
                    layer_mod = prefetcher.build(l, nxt_i)
                    l_apps = apps_of.get(l, [l])
                    y0_by_app = {a_i: hist_store.get_full(a_i + 1) for a_i in l_apps}
                    attn_memo = _AttnMemo(layer_mod, dev=dev)
                    with a8_layer_context(layer_mod, arch, l, seed, device=dev, enabled=use_a8):
                        _probe_layer(layer_mod, l, l_apps, hist_store, y0_by_app, attn_memo,
                                     need_iso=True, need_direct_here=[], need_anchor_here=False,
                                     emit_stream=lambda *_a, **_k: None)
                    del layer_mod, y0_by_app
                _free_mem(dev)
                _maybe_log_progress("iso_layer", pos_i + 1, len(standalone_iso_layers))

            _stream_slice = lambda slot, r0, r1: streams.get_slice(slot, r0, r1, drop_cache=True)  # noqa: E731
            grp_fn_l = (lambda u: _role_group_of_unit(u.uid, u.role)) if is_2pt else (lambda u: _sublayer_of_role(u.role))
            for w_idx, w_spec in enumerate(waves):
                wave_streams_l: list[dict[str, Any]] = []

                def _emit_looped(kind, key, tensor, *, pt="legacy", l, start_app, unit=None, sublayer=None, also_submap=None):
                    entry = {"pt": pt, "kind": kind, "key": key, "layer": l, "unit": unit, "start_app": start_app,
                             "also_submap": also_submap, "overrides": {start_app + 1: streams.alloc_slot(tensor)}}
                    if sublayer is not None:
                        entry["sublayer"] = sublayer
                    wave_streams_l.append(entry)

                w_layers = sorted(w_spec.keys())
                for pos_v, l in enumerate(w_layers):
                    nxt_v = w_layers[pos_v + 1] if pos_v + 1 < len(w_layers) else None
                    with _ple_ctx([l]):
                        layer_mod = prefetcher.build(l, nxt_v)
                        l_apps = apps_of.get(l, [l])
                        do_iso = iso_wave_owner.get(l) == w_idx
                        need_direct_here = [u for u in by_layer.get(l, []) if u.uid in my_direct_uids]
                        y0_by_app = {a_i: hist_store.get_full(a_i + 1) for a_i in l_apps} if do_iso else {}
                        attn_memo = _AttnMemo(layer_mod, dev=dev)
                        with a8_layer_context(layer_mod, arch, l, seed, device=dev, enabled=use_a8):
                            _probe_layer(layer_mod, l, l_apps, hist_store, y0_by_app, attn_memo,
                                         need_iso=do_iso, need_direct_here=need_direct_here,
                                         need_anchor_here=(l in my_anchor_layers), emit_stream=_emit_looped,
                                         wave_filter=w_spec[l])
                        del layer_mod, y0_by_app
                    _free_mem(dev)
                    _maybe_log_progress(f"wave {w_idx + 1}/{len(waves)} probe", pos_v + 1, len(w_layers), f"streams={len(wave_streams_l)}")

                if wave_streams_l:
                    def _adv(st_s: dict[str, Any], lm2, l2: int, app2: int) -> None:
                        ov_h = _OverlayHist(hist_store, st_s["overrides"], _stream_slice)
                        st_s["overrides"][app2 + 1] = streams.alloc_slot(_run_layer_batched(lm2, l2, ov_h, app2, record_routes=False))

                    min_start = min(int(s["start_app"]) for s in wave_streams_l)
                    active_apps = [a2 for a2 in range(min_start + 1, len(sched)) if any(int(s["start_app"]) < a2 for s in wave_streams_l)]
                    for pos_a, app2 in enumerate(active_apps):
                        l2 = sched[app2][0]
                        nxt_l2 = sched[active_apps[pos_a + 1]][0] if pos_a + 1 < len(active_apps) else None
                        active = [s for s in wave_streams_l if int(s["start_app"]) < app2]
                        with _ple_ctx([l2]):
                            lm2, lpfx2 = prefetcher.build(l2, nxt_l2), arch.layer_prefix(l2)
                            with a8_layer_context(lm2, arch, l2, seed, device=dev, enabled=use_a8):
                                for s in active:
                                    if int(s["layer"]) != l2:
                                        _adv(s, lm2, l2, app2)
                                same_l = [s for s in active if int(s["layer"]) == l2]
                                for pt in probe_tags:
                                    same_pt = [s for s in same_l if s["pt"] == pt]
                                    if not same_pt:
                                        continue
                                    for target_units, grp in (
                                        [([s["unit"]], [s]) for s in same_pt if s["kind"] == "direct"]
                                        + [([u for u in by_layer.get(l2, []) if grp_fn_l(u) == sb],
                                            [s for s in same_pt if s["kind"] == "submap" and s.get("sublayer") == sb])
                                           for sb in sub_order]
                                        + [(by_layer.get(l2, []), [s for s in same_pt if s["kind"] == "map"])]
                                    ):
                                        if not grp:
                                            continue
                                        t_params = [p for u in target_units for p in _match_unit_params(lm2, l2, lpfx2, u, st=st)]
                                        saved_t = _save_params(t_params, dev)
                                        _apply_whole_layer_quant_inplace(lm2, l2, lpfx2, target_units, pt=pt)
                                        for s in grp:
                                            _adv(s, lm2, l2, app2)
                                        _restore_params(t_params, saved_t, dev)
                                        del saved_t
                            del lm2
                        for s in active:
                            ov = s["overrides"]
                            for jk in [jk for jk in ov if last_use.get(int(jk), -1) <= app2]:
                                streams.pop(ov.pop(jk))
                        _free_mem(dev)
                        _maybe_log_progress(f"wave {w_idx + 1}/{len(waves)} prop", pos_a + 1, len(active_apps), f"active={len(active)}")
                    wave_eval = []
                    for s in wave_streams_l:
                        wave_eval.append((
                            s["pt"], s["kind"], s["key"],
                            _final_norm_from_hist(_OverlayHist(hist_store, s["overrides"], _stream_slice)),
                            s.get("also_submap"),
                        ))
                        for slot in s["overrides"].values():
                            streams.pop(slot)
                        s["overrides"].clear()
                    wave_streams_l.clear()
                    _score_eval_items(wave_eval, h_final_norm_cpu)
                    _free_mem(dev)

        prefetcher.clear_cache()
        if not getattr(arch, "tied", False) and hasattr(arch, "embed_w"):
            arch.embed_w = None
        _free_mem(dev, force=True)

        need_head_curve = lm_head_unit is not None and shard_idx == head_shard
        head_curve_by_domain: dict[str, dict[str, float]] | None = None
        if need_head_curve:
            W_head_dev = _ensure_head_dev()
            head_curve_by_domain, h_seed = {}, _unit_seed("head", seed)
            head_bytes = int(W_head_dev.numel()) * int(W_head_dev.element_size())
            if dev.type != "cuda" or _vram_budget_bytes(dev, reserve_gib=3.0) >= 3 * head_bytes:
                W_qs = [_rotated_standin_detail(W_head_dev, bits=b_h, seed=h_seed + off_h, rot_out=False, chunk_rows=8192)[0]
                        for b_h, off_h in ((6, 0), (8, 101))]
                kl6_rows, kl8_rows = _stream_kl_batched(
                    arch, h_final_norm_cpu, W_head_dev, W_qs, dev, dtype, mode="head", head_u=head_u,
                    kl_mask=kl_mask, valid_mask=valid_mask,
                )
                del W_qs
            else:
                res_h = []
                for b_h, off_h in ((6, 0), (8, 101)):
                    W_q = _rotated_standin_detail(W_head_dev, bits=b_h, seed=h_seed + off_h, rot_out=False, chunk_rows=8192)[0]
                    res_h.append(_stream_kl_batched(
                        arch, h_final_norm_cpu, W_head_dev, [W_q], dev, dtype, mode="head", head_u=head_u,
                        kl_mask=kl_mask, valid_mask=valid_mask,
                    )[0])
                    del W_q
                    _free_mem(dev)
                kl6_rows, kl8_rows = res_h
            for d, r_idxs in dom_rows.items():
                kl_p8 = sum(kl8_rows[r] for r in r_idxs) / float(len(r_idxs))
                kl_t6 = max((sum(kl6_rows[r] for r in r_idxs) / float(len(r_idxs))) * HEAD_T6_VS_PLAIN6_RATIO, kl_p8)
                head_curve_by_domain[d] = {"t6": round(kl_t6, 10), "8": round(kl_p8, 10)}
        stream_stats = {
            "wave_size": int(W_wave), "num_waves": len(waves),
            "peak_live_slots": int(streams.peak_live_slots), "peak_live_bytes": int(streams.peak_live_bytes),
        }
        del W_head_dev, h_final_norm_cpu
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if hist_store is not None:
            hist_store.close()
        if origin_hist is not None:
            origin_hist.close()
        if clean_reader is not None and clean_reader is not hist_store:
            clean_reader.close()
        for d_rm in (spill_dir, hist_dir, out_path / f".sens_orig_s{shard_idx}"):
            if d_rm is not None and d_rm.exists():
                shutil.rmtree(d_rm, ignore_errors=True)
        if own_read_pool is not None:
            own_read_pool.shutdown(wait=True)
            if arch is not None:
                arch.read_pool = None
        del arch
        if dev.type == "cuda" and prev_fp32_state is not None:
            restore_fp32_state(prev_fp32_state)
        _free_mem(dev, force=True)

    if shard_idx == 0 and route_counts:
        _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)
    units_meta = [{"uid": u.uid, "layer": int(u.layer), "role": str(u.role)} for u in units]
    out_path.mkdir(parents=True, exist_ok=True)
    has_routed_energy = any(bool(routed_energy[sec][d]) for sec in ("gate_up", "down") for d in domains)

    if num_shards > 1:
        shard_doc: dict[str, Any] = {
            "format": SHARD_FORMAT, "model": str(model_path), "shard": int(shard_idx), "num_shards": int(num_shards),
            "sensitivity_mode": sensitivity_mode, "rows": int(B), "route_rows": int(eff_route_rows), "seq_len": int(S),
            "seed": int(seed), "n_layers": int(n_layers), "domains": domains, "layer_regimes": regimes,
            "units_meta": units_meta, "head_curve_by_domain": head_curve_by_domain,
            "route_counts": route_counts or None, "expert_errors": expert_errors or None,
            "routed_energy": routed_energy if has_routed_energy else None,
            "kl_mask_sha256": _kl_mask_sha256(kl_mask) if kl_mask is not None else None,
            "kl_mask_summary": kl_mask_summary,
        }
        if is_2pt:
            shard_doc["probe_pair"] = probe_pair
            shard_doc["probes"] = {pt: _serialize_probe_state(probes[pt]) for pt in probe_tags}
        else:
            shard_doc.update(_serialize_probe_state(probes["legacy"]))
        res_out = _write_sensitivity_json(out_path, shard_doc, f"shard_{shard_idx}_of_{num_shards}.json")
        res_out["stream_stats"] = stream_stats
        return res_out

    if is_2pt:
        res_out = _write_sensitivity_json(out_path, _assemble_sensitivity_doc_2pt(
            model_path=str(model_path), rows=B, seq_len=S, seed=seed, n_layers=n_layers, domains=domains,
            units_meta=units_meta, probes=probes, probe_pair=probe_pair, layer_regimes=regimes,
            head_curve_by_domain=head_curve_by_domain, route_counts=route_counts or None,
            expert_errors=expert_errors or None, route_rows=eff_route_rows,
            routed_energy=routed_energy if has_routed_energy else None,
            kl_mask_summary=kl_mask_summary,
        ))
        res_out["stream_stats"] = stream_stats
        return res_out
    ps_leg = probes["legacy"]
    has_sub_maps = any(bool(ps_leg["sublayer_map_kl_by_domain"][d][sb]) for d in domains for sb in ("attn", "mlp"))
    res_out = _write_sensitivity_json(out_path, _assemble_sensitivity_doc(
        model_path=str(model_path), rows=B, seq_len=S, seed=seed, n_layers=n_layers, domains=domains,
        units_meta=units_meta, unit_iso_sq_by_domain=ps_leg["unit_iso_sq_by_domain"],
        layer_iso_sq_by_domain=ps_leg["layer_iso_sq_by_domain"], layer_map_kl_by_domain=ps_leg["layer_map_kl_by_domain"],
        direct_unit_kl_by_domain=ps_leg["direct_unit_kl_by_domain"], layer_regimes=regimes,
        head_curve_by_domain=head_curve_by_domain, route_counts=route_counts or None,
        expert_errors=expert_errors or None, sublayer_map_kl_by_domain=ps_leg["sublayer_map_kl_by_domain"] if has_sub_maps else None,
        route_rows=eff_route_rows, routed_energy=routed_energy if has_routed_energy else None,
        kl_mask_summary=kl_mask_summary,
    ))
    res_out["stream_stats"] = stream_stats
    return res_out


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fitq.budget.auto_sensitivity", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="HuggingFace model directory (config.json + safetensors)")
    p.add_argument("--text", default=None, help="Packed calibration text directory (tokens.pt / manifest.json)")
    p.add_argument("--out", required=True, help="Output directory for sensitivity.json (or shard file)")
    p.add_argument("--device", default="cuda", help="Execution device (default: cuda)")
    p.add_argument("--model-settings", default=None, metavar="FILE", help="Optional explicit model settings JSON path")
    p.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS, help=f"Stratified calibration rows to sweep (default: {DEFAULT_MAX_ROWS})")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help=f"Tokens per row to sweep (default: {DEFAULT_MAX_TOKENS})")
    p.add_argument("--route-rows", default="auto", metavar="auto|N",
                   help="Clean MoE routing rows: 'auto' (adaptive convergence) or positive integer (default: auto)")
    p.add_argument("--seed", type=int, default=0, help="Deterministic rotation seed (default: 0)")
    p.add_argument("--sensitivity-mode", default=DEFAULT_SENSITIVITY_MODE, choices=list(SENSITIVITY_MODES),
                   help="Sensitivity probe mode: 2pt-fp32 (default) or 1pt-legacy (A/B validation)")
    p.add_argument("--probe-pair", default=DEFAULT_PROBE_PAIR, choices=list(PROBE_PAIRS),
                   help=f"2-point low+high probe pair for 2pt-fp32 mode (default: {DEFAULT_PROBE_PAIR})")
    p.add_argument("--shard", default=None, metavar="I/N", help="Optional 0-based GPU shard I/N (e.g. 0/2, 1/2)")
    p.add_argument("--clean-cache", default=None, metavar="DIR", help="Shared directory to cache/reuse clean-pass activations across shards")
    p.add_argument("--clean-only", action="store_true", help="Populate --clean-cache and exit")
    p.add_argument("--clean-shard", default=None, metavar="I/N", help="Row-sharded clean-cache worker I/N (writes disjoint rows via pwrite)")
    p.add_argument("--route-only-slice", default=None, metavar="R0:R1", help="Adaptive MoE routing slice [R0, R1) into extra routing pool")
    p.add_argument("--clean-merge", type=int, default=None, metavar="N", help="Verify and atomically finalize N --clean-shard outputs in --clean-cache")
    p.add_argument("--stream-wave-size", default="auto", metavar="auto|N",
                   help="Max concurrent propagated streams per wave ('auto' or positive integer; default: auto)")
    p.add_argument("--merge", nargs="+", default=None, metavar="SHARD", help="Merge shard files/dirs into --out/sensitivity.json")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"], help="Within-layer MoE expert CPU offload")
    p.add_argument("--offload-expert-chunk", type=int, default=None, metavar="N", help="Experts per GPU transfer chunk")
    p.add_argument("--expert-source", default="auto", choices=["auto", "mmap", "copy"], help="How offloaded routed experts are backed on host (default: auto)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.offload_expert_chunk is not None and int(a.offload_expert_chunk) < 1:
            raise AutoSensitivityError(f"--offload-expert-chunk must be >= 1, got {a.offload_expert_chunk}")
        if a.merge:
            res = merge_shards(a.merge, a.out)
            print(f"[fitq auto_sensitivity] merged {len(a.merge)} shards ({len(res['document']['units'])} units) -> {res['path']}", flush=True)
            return 0
        if a.clean_merge is not None:
            if not a.clean_cache:
                raise AutoSensitivityError("--clean-merge requires --clean-cache DIR")
            res = merge_clean_shards(a.clean_cache, int(a.clean_merge))
            print(f"[fitq auto_sensitivity] merged {a.clean_merge} clean shards -> {res['path']}", flush=True)
            return 0
        if not a.model or not a.text:
            raise AutoSensitivityError("--model and --text are required unless --merge or --clean-merge is given")
        res = run_auto_sensitivity(
            a.model, a.text, a.out, device=a.device, model_settings=a.model_settings,
            max_rows=a.max_rows, max_tokens=a.max_tokens, route_rows=a.route_rows, seed=a.seed,
            shard=a.shard, clean_cache_dir=a.clean_cache, clean_only=bool(a.clean_only),
            clean_shard=a.clean_shard, route_only_slice=a.route_only_slice,
            stream_wave_size=a.stream_wave_size,
            offload_experts=a.offload_experts, offload_expert_chunk=a.offload_expert_chunk,
            expert_source=a.expert_source,
            sensitivity_mode=a.sensitivity_mode, probe_pair=a.probe_pair,
        )
    except (AutoSensitivityError, automap.AutoMapError, ValueError, FileNotFoundError) as e:
        print(f"fitq auto_sensitivity: {e}", file=sys.stderr)
        return 2
    if a.route_only_slice:
        print(f"[fitq auto_sensitivity] route slice {a.route_only_slice} -> {res['path']}", flush=True)
    elif a.clean_shard:
        print(f"[fitq auto_sensitivity] clean shard {a.clean_shard} -> {res['path']}", flush=True)
    elif a.clean_only:
        print(f"[fitq auto_sensitivity] clean cache populated -> {res['path']}", flush=True)
    elif a.shard:
        print(f"[fitq auto_sensitivity] shard {a.shard} -> {res['path']}", flush=True)
    else:
        print(f"[fitq auto_sensitivity] measured {len(res['document']['units'])} units -> {res['path']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
