# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Clean-pass routing, stratified calibration loading, batched KL streaming, and attention memoization for auto_sensitivity."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import weakref
from pathlib import Path
from typing import Any, Callable

import torch
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap
import torch.nn.functional as F

from fitq.budget import automap
from fitq.budget.probe_math import (
    AutoSensitivityError,
    CLEAN_SHARD_FORMAT,
    _AdaptiveRoutingStopper,
    _resolve_sens_max_rows,
    _sens_kl_mask_tiers,
)
from fitq.convert import runner as _runner
from fitq.convert.a8 import quantize_activation_a8_orig_basis
from fitq.convert.runner import (
    apply_expert_gate as _apply_expert_gate,
    check_cold_expert_coverage as _check_cold_expert_coverage,
    free_cuda_mem as _runner_free_cuda_mem,
    resolve_unit_params,
    same_device as _same_device,
    vram_budget_bytes as _vram_budget_bytes,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.sources import load_valid_mask as _load_valid_mask
from fitq.text.kl_mask import (
    effective_window_thresholds as _effective_window_thresholds,
    load_or_infer_kl_mask as _load_or_infer_kl_mask,
    select_chat_window_start as _select_chat_window_start,
)
from fitq.text.schema import (
    extract_row_domains as _extract_row_domains,
    stratified_row_indices as _stratified_row_indices,
)

DEFAULT_MAX_ROWS = 32
DEFAULT_MAX_TOKENS = 1024
DEFAULT_KL_CHUNK_TOKENS = 512
ADAPTIVE_ROUTE_BATCH_ROWS = 64

_UNCACHEABLE = object()
_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "self_attention")
_MLP_ATTRS = ("mlp", "feed_forward", "block_sparse_moe", "ffn")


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
    text_dir: Path, max_rows: int = DEFAULT_MAX_ROWS, max_tokens: int | str = DEFAULT_MAX_TOKENS,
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
    from fitq.text.schema import resolve_sensitivity_max_tokens
    eff_max_tokens = resolve_sensitivity_max_tokens(
        max_tokens, model_dir, available_seq_len=full_seq, default=DEFAULT_MAX_TOKENS, error_cls=AutoSensitivityError,
    )
    seq = max(2, min(eff_max_tokens, full_seq))
    min_pref, _ = _effective_window_thresholds(seq)
    kl_ok = _sens_kl_mask_tiers(full_kl_mask, n_pool, seq, min_pref)

    all_domains = _extract_row_domains(man, n_pool)
    row_unb = [bool(x) for x in raw_unb[:n_pool]] if (isinstance(raw_unb, list) and len(raw_unb) >= n_pool) else None
    row_sds = list(raw_sds[:n_pool]) if (isinstance(raw_sds, list) and len(raw_sds) >= n_pool) else None
    eff_max_rows = _resolve_sens_max_rows(
        max_rows, seq, n_pool, valid_mask=full_valid_mask, kl_mask=full_kl_mask, domains=all_domains,
    )
    chosen = _stratified_row_indices(
        all_domains, max_rows=eff_max_rows, is_unbroken=row_unb, sub_domains=row_sds, kl_mask_ok=kl_ok,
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
    gc.collect()
    if not force and dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_vram, total_vram = _cap_mem_get_info(dev)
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
    return _runner.proportional_vram_reserve_gib(dev, max_gib=6.0, frac=0.15)


# ---------------------------------------------------------------------------------------------------- sens-expert-src
# Local patch (sens-expert-src, file-backed variant, rebased onto main 6d336d2): fused routed-expert parameters
# [E, N, K] built from a packed block-FP source (PackedBlockFP) are not copied to save them: their saved original is
# a handle that re-dequantizes the packed source (the same per-expert dequant the layer fill used; checked bit-exact
# once per layer before use), and their stand-ins are written in place. This removes the full-size fp32 host copies
# (`.cpu().clone()` and the CPU stand-in output) that a layer whose fp32 experts exceed the free VRAM otherwise needs
# (about 2 x 18 GiB for GLM-5.3-Flash gate_up [288, 4096, 4096]). FITQ_SENS_EXPERT_SOURCE: off (default - the
# original code paths), auto (only where the original code would go to host RAM), force (every registered parameter; for tests).
SENS_EXPERT_SOURCE_MODES = ("auto", "force", "off")
_EXPERT_MODE = "off"
_EXPERT_PENDING: dict[str, Any] = {}     # {"mod": weakref to the layer module, "packed": {name: PackedBlockFP}, "dev": device}
_EXPERT_SRC: dict[int, Any] = {}         # parameter data_ptr -> _SourceSaved, for the layer built last
_EXPERT_STATS: dict[str, int] = {}       # per-layer counts of the patched paths taken (logged on the next build / exit)


def _expert_stat(k: str) -> None:
    _EXPERT_STATS[k] = _EXPERT_STATS.get(k, 0) + 1


def _expert_mode() -> str:
    """Cross-module read of the active mode (auto_sensitivity sees the module attribute, not a copy)."""
    return _EXPERT_MODE


def _expert_stats_flush(tag: str) -> None:
    if _EXPERT_STATS:
        print(f"[fitq auto_sensitivity] sens-expert-src {tag}: " + ", ".join(f"{k}={v}" for k, v in sorted(_EXPERT_STATS.items())),
              file=sys.stderr, flush=True)
        _EXPERT_STATS.clear()


def _sens_expert_source_mode() -> str:
    raw = os.environ.get("FITQ_SENS_EXPERT_SOURCE", "off").strip().lower()
    if raw not in SENS_EXPERT_SOURCE_MODES:
        raise AutoSensitivityError(f"FITQ_SENS_EXPERT_SOURCE={raw!r}: expected one of {SENS_EXPERT_SOURCE_MODES}")
    return raw


def _expert_src_ok(src: Any) -> bool:
    from fitq.format.blockfp_gpu import PackedBlockFP
    if not isinstance(src, PackedBlockFP) or len(src.shape) != 3:
        return False
    if src.cat_parts is not None:
        return (not src.transpose) and src.row_order is None and all(
            len(pp.shape) == 3 and pp.cat_parts is None for pp in src.cat_parts)
    return True


def _dequant_expert_range(src: Any, e0: int, e1: int, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Experts [e0, e1) of a packed 3D source, as PackedBlockFP.dequant_to builds them (per-expert slices)."""
    E = int(src.shape[0])
    if src.cat_parts is not None:
        vals = []
        for part in src.cat_parts:
            ro_t = None if part.row_order is None else torch.from_numpy(part.row_order).to(device=dev, dtype=torch.long)
            vals.append(part._dequant_3d_slice(e0, e1, E, dev, dtype, ro_t))
        return torch.cat(vals, dim=-2)
    ro_t = None if src.row_order is None else torch.from_numpy(src.row_order).to(device=dev, dtype=torch.long)
    return src._dequant_3d_slice(e0, e1, E, dev, dtype, ro_t)


# Retained expert sources FILE-BACKED, not anon (2026-12-13): stock PackedBlockFP.from_block_source()
# np.array()s the shard-file memmaps into fresh anon copies (blockfp_gpu.py:523-524), so every captured
# source holds its full packed bytes as anonymous memory for its whole (layer-lifetime) retention. The
# wrapper below calls the stock classmethod and then swaps data/scale for read-only np.memmaps of the
# SAME file regions (np.memmap of the same file/offset/dtype/shape -> identical values, so every
# dequant is bit-identical; the retained bytes become evictable file-backed page cache instead of anon
# that counts against the host budget). Stock logic stays canonical: the swap happens only when the
# memmaps verify shape/dtype-exact against the stock copies, else the stock anon copy is kept, and the
# per-layer equals() check still gates every retained source before use. A short-lived anon copy still
# exists inside the stock call (one tensor at a time, freed as soon as the swap rebinds it).
_FILEBACKED_ON = False


def _packed_backing_bytes(obj: Any) -> tuple[int, int]:
    """(anon_bytes, file_bytes) of one PackedBlockFP's data/scale storage (np.memmap = file-backed)."""
    if obj is None:
        return 0, 0
    import numpy as np
    from fitq.format.blockfp_gpu import PackedBlockFP
    if isinstance(obj, PackedBlockFP):
        if obj.cat_parts is not None:
            an = fi = 0
            for pp in obj.cat_parts:
                a2, f2 = _packed_backing_bytes(pp)
                an, fi = an + a2, fi + f2
            return an, fi

        def _one(x: Any) -> tuple[int, int]:
            if x is None:
                return 0, 0
            n = int(getattr(x, "nbytes", 0) or 0)
            return (0, n) if isinstance(x, np.memmap) else (n, 0)

        an = fi = 0
        for storage in (obj.data, obj.scale):
            if isinstance(storage, (list, tuple)):
                for x in storage:
                    a2, f2 = _one(x)
                    an, fi = an + a2, fi + f2
            else:
                a2, f2 = _one(storage)
                an, fi = an + a2, fi + f2
        return an, fi
    if isinstance(obj, (list, tuple)):
        an = fi = 0
        for x in obj:
            a2, f2 = _packed_backing_bytes(x)
            an, fi = an + a2, fi + f2
        return an, fi
    return 0, 0


def _rssanon_line(l: int, packed: dict) -> None:
    """One stderr line per layer: /proc RssAnon/RssFile + the captured sources' anon-vs-file inventory
    (shows the file-backed swap and what the layer actually costs; -1 where /proc is absent)."""
    try:
        an = fi = n = 0
        for v in packed.values():
            a2, f2 = _packed_backing_bytes(v)
            an, fi = an + a2, fi + f2
            n += 1
        rss_anon = rss_file = -1
        with open("/proc/self/status", "r") as fh:
            for line in fh:
                if line.startswith("RssAnon:"):
                    rss_anon = int(line.split()[1])
                elif line.startswith("RssFile:"):
                    rss_file = int(line.split()[1])
        print(f"[fitq auto_sensitivity] sens-expert-src: layer={l} rssanon_kib={rss_anon} rssfile_kib={rss_file} "
              f"src_tensors={n} src_anon_bytes={an} src_file_bytes={fi}", file=sys.stderr, flush=True)
    except Exception:
        pass


def _install_filebacked_from_block_source() -> None:
    import dataclasses
    import numpy as np
    from fitq.format.blockfp_gpu import PackedBlockFP, _canonical_kind
    global _FILEBACKED_ON
    if _FILEBACKED_ON:
        return
    _orig = PackedBlockFP.from_block_source.__func__

    def _fb(cls, src, *, row_order=None, transpose=False):
        p = _orig(cls, src, row_order=row_order, transpose=transpose)
        try:
            if p.cat_parts is None and not isinstance(p.data, np.memmap):
                k = _canonical_kind(src.kind)
                sk = src.scale_name or (src.name + ("_scale_inv" if k in ("fp8_f32", "fp8_e8m0_2d") else "_scale"))
                md, ms = src._mm(src.name), src._mm(sk)
                if (isinstance(md, np.memmap) and isinstance(ms, np.memmap)
                        and md.shape == tuple(p.data.shape) and md.dtype == p.data.dtype
                        and ms.shape == tuple(p.scale.shape) and ms.dtype == p.scale.dtype
                        and bool(md.flags["C_CONTIGUOUS"]) and bool(ms.flags["C_CONTIGUOUS"])):
                    p = dataclasses.replace(p, data=md, scale=ms)
                    _expert_stat("src_filebacked")
                    return p
        except Exception:
            pass
        _expert_stat("src_kept_anon")
        return p

    PackedBlockFP.from_block_source = classmethod(_fb)
    _FILEBACKED_ON = True


class _SourceSaved:
    """Saved original of a fused expert parameter, re-dequantized from its packed source on demand (no copy)."""

    def __init__(self, src: Any, ref: torch.Tensor):
        from fitq.format.blockfp_gpu import DEFAULT_EXPERT_CHUNK, _effective_expert_chunk
        self.src, self.shape, self.dtype, self.device = src, tuple(ref.shape), ref.dtype, ref.device
        self.chunk = _effective_expert_chunk(DEFAULT_EXPERT_CHUNK, int(ref.shape[1]), int(ref.shape[2]))

    def __getitem__(self, e: int) -> torch.Tensor:
        e = int(e)
        return _dequant_expert_range(self.src, e, e + 1, self.device, self.dtype)[0]

    def restore_into(self, dst: torch.Tensor) -> None:
        _expert_stat("restore")
        for e0 in range(0, self.shape[0], self.chunk):
            e1 = min(self.shape[0], e0 + self.chunk)
            dst[e0:e1].copy_(_dequant_expert_range(self.src, e0, e1, dst.device, dst.dtype))

    def equals(self, t: torch.Tensor) -> bool:
        for e0 in range(0, self.shape[0], self.chunk):
            e1 = min(self.shape[0], e0 + self.chunk)
            if not torch.equal(t[e0:e1], _dequant_expert_range(self.src, e0, e1, t.device, t.dtype)):
                return False
        return True


def _expert_pending_set(mod: torch.nn.Module | None, packed: dict, dev: torch.device) -> None:
    """Remember the layer just built and its packed expert sources (registered lazily on first lookup)."""
    _expert_stats_flush("layer done")
    _EXPERT_SRC.clear()
    _EXPERT_PENDING.clear()
    if _EXPERT_MODE != "off" and mod is not None and packed:
        # a weak reference: the caller's `del layer_mod` must free the layer (a strong one kept the previous layer's
        # GPU weights alive while the next layer was built)
        _EXPERT_PENDING.update(mod=weakref.ref(mod), packed=packed, dev=dev)


def _expert_register_pending() -> None:
    if not _EXPERT_PENDING:
        return
    mod, packed, dev = _EXPERT_PENDING["mod"](), _EXPERT_PENDING["packed"], _EXPERT_PENDING["dev"]
    _EXPERT_PENDING.clear()
    if mod is None:
        return
    params = dict(mod.named_parameters())
    for name, src in packed.items():
        p = params.get(name)
        if p is None or p.ndim != 3 or tuple(p.shape) != tuple(src.shape) or not _expert_src_ok(src):
            continue
        if not _same_device(p.device, dev):
            continue
        h = _SourceSaved(src, p.data)
        if not h.equals(p.data):
            print(f"[fitq auto_sensitivity] sens-expert-src: {name} does not re-dequantize bit-exactly; original path kept",
                  file=sys.stderr, flush=True)
            continue
        _EXPERT_SRC[int(p.data_ptr())] = h
        _expert_stat("registered")


def _expert_saved_for_tensor(t: torch.Tensor) -> _SourceSaved | None:
    if _EXPERT_MODE == "off" or t.ndim != 3:
        return None
    _expert_register_pending()
    h = _EXPERT_SRC.get(int(t.data_ptr()))
    return h if (h is not None and h.shape == tuple(t.shape) and h.dtype == t.dtype and _same_device(h.device, t.device)) else None


def _qcache_put(q_cache: Any, key: int, t: torch.Tensor) -> None:
    """q_cache.put(first_wins=True). A registered expert parameter the cache cannot hold in VRAM or RAM goes to the
    store's disk spill in row chunks (the same file and metadata put() writes, without its full-size host copy)."""
    if _expert_saved_for_tensor(t) is not None and (_EXPERT_MODE == "force" or not q_cache.can_fit_in_mem_or_vram(t)):
        _expert_stat("qcache_spill_chunked")
        _qcache_spill_chunked(q_cache, key, t)
        return
    q_cache.put(key, t, first_wins=True)


def _qcache_spill_chunked(q_cache: Any, key: int, t: torch.Tensor, chunk_bytes: int = 1 << 30) -> None:
    from fitq.budget.sens_io import _fadvise_dontneed
    if key in q_cache._vram or key in q_cache._mem or key in q_cache._disk:
        return  # first_wins
    q_cache.spill_dir.mkdir(parents=True, exist_ok=True)
    fp = q_cache.spill_dir / f"{q_cache._prefix}{q_cache._seq:03d}.bin"
    q_cache._seq += 1
    n0 = int(t.shape[0])
    row_b = int(t[0].numel()) * int(t.element_size())
    step = max(1, int(chunk_bytes) // max(1, row_b))
    fd = os.open(fp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        for r0 in range(0, n0, step):
            c = t[r0:min(n0, r0 + step)].detach().to("cpu", copy=True).contiguous()
            with memoryview(c.view(torch.uint8).numpy()).cast("B") as mv:
                off = 0
                while off < len(mv):
                    off += os.write(fd, mv[off:])
            del c
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)
    q_cache._disk[key] = (fp, tuple(t.shape), t.dtype, row_b)
    q_cache._disk_bytes += n0 * row_b
    q_cache._record_peak()


def _qcache_copy_into(q_cache: Any, key: int, dst: torch.Tensor, chunk_bytes: int = 1 << 30) -> bool:
    """dst.copy_(q_cache.get(key)) without materializing a disk entry in full on the host; False if absent."""
    from fitq.budget.sens_io import _read_raw_tensor_slice
    if key in q_cache._vram or key in q_cache._mem:
        dst.copy_(q_cache.get(key, dst.device))
        return True
    meta = q_cache._disk.get(key)
    if meta is None:
        return False
    n0, row_b = int(meta[1][0]), int(meta[3])
    step = max(1, int(chunk_bytes) // max(1, row_b))
    for r0 in range(0, n0, step):
        r1 = min(n0, r0 + step)
        dst[r0:r1].copy_(_read_raw_tensor_slice(meta, r0, r1, drop_cache=True))
    return True


def _save_params(params: list[torch.nn.Parameter], dev: torch.device) -> list[Any]:
    tot_b = sum(int(p.numel()) * int(p.element_size()) for p in params)
    # Require >= 2x tensor bytes + proportional headroom (capped at 8 GiB) so _rotated_standin_3d + forward never OOM on 512-expert layers.
    res_gib = _runner.proportional_vram_reserve_gib(dev, max_gib=8.0, frac=0.15)
    fits = dev.type == "cuda" and (2 * tot_b) <= _vram_budget_bytes(dev, reserve_gib=res_gib)
    if _EXPERT_MODE == "force" or (_EXPERT_MODE == "auto" and not fits):
        out: list[Any] = []
        for p in params:
            h = _expert_saved_for_tensor(p.data)
            if h is not None:
                _expert_stat("save_handle")
            out.append(h if h is not None else (p.data.detach().clone() if fits else p.data.detach().cpu().clone()))
        return out
    if fits:
        return [p.data.detach().clone() for p in params]
    return [p.data.detach().cpu().clone() for p in params]


def _restore_params(params: list[torch.nn.Parameter], saved: list[Any], dev: torch.device) -> None:
    for p, orig in zip(params, saved):
        if isinstance(orig, _SourceSaved):
            orig.restore_into(p.data)
            continue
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




# ---------------------------------------------------------------------------------------------------- clean-pass & routing orchestration
def _compute_history_last_use(arch: Any, n_steps: int, has_history: bool) -> dict[int, int]:
    if not has_history:
        return {a_i: a_i for a_i in range(n_steps)}
    lu: dict[int, int] = {}
    for a_i in range(n_steps):
        for js in arch.history_refs(a_i).values():
            for j in js:
                lu[int(j)] = max(lu.get(int(j), -1), a_i)
    return lu


def _run_extra_routing_pass_impl(
    arch: Any,
    prefetcher: Any,
    sched: list[tuple[int, int]],
    *,
    has_history: bool,
    need_clean_routes: bool,
    stream_ram_cap_bytes: int,
    row_bs: int,
    dev: torch.device,
    ple_ctx_fn: Callable,
    run_layer_fn: Callable,
    ex_ids: torch.Tensor,
    ex_domains: list[str],
    ex_vm: torch.Tensor | None = None,
) -> None:
    ex_B = int(ex_ids.shape[0])
    if ex_B <= 0 or not need_clean_routes:
        return
    ex_last_use = _compute_history_last_use(arch, len(sched), has_history)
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
                with ple_ctx_fn([l], m_ids):
                    layer_mod = prefetcher.build(l, nxt_l)
                    y_c = run_layer_fn(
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


def _run_adaptive_routing_batches_impl(
    *,
    is_adaptive_route: bool,
    need_clean_routes: bool,
    n_experts: int,
    route_counts: dict,
    adapt_extra_ids: torch.Tensor | None,
    adapt_extra_domains: list[str],
    adapt_extra_vm: torch.Tensor | None,
    eff_route_rows: int,
    run_extra_fn: Callable,
    batch_rows: int = ADAPTIVE_ROUTE_BATCH_ROWS,
) -> int:
    if not (is_adaptive_route and need_clean_routes):
        return eff_route_rows
    stopper = _AdaptiveRoutingStopper(n_experts=n_experts)
    should_stop, st_info = stopper.update(route_counts)
    if should_stop or adapt_extra_ids is None or int(adapt_extra_ids.shape[0]) <= 0:
        return eff_route_rows
    n_pool, cursor, batch_sz = int(adapt_extra_ids.shape[0]), 0, max(1, int(batch_rows))
    while not should_stop and cursor < n_pool:
        c1 = min(n_pool, cursor + batch_sz)
        run_extra_fn(
            adapt_extra_ids[cursor:c1], adapt_extra_domains[cursor:c1],
            adapt_extra_vm[cursor:c1] if adapt_extra_vm is not None else None,
        )
        eff_route_rows += (c1 - cursor)
        cursor = c1
        should_stop, st_info = stopper.update(route_counts)
    sp_str = f"{st_info['mean_spearman']:.4f}" if st_info["mean_spearman"] is not None else "n/a"
    print(
        f"[fitq auto_sensitivity] adaptive routing stopped ({st_info['reason'] or 'ceiling_or_pool_reached'}): "
        f"{eff_route_rows} rows, tail<10={st_info['tail_under_min_frac']:.1%}, spearman={sp_str}",
        file=sys.stderr, flush=True,
    )
    return eff_route_rows


def _finalize_clean_routes_and_cache_impl(
    final_hist_map: Any,
    *,
    clean_reader: Any,
    clean_shard: str | None,
    cache_path: Path | None,
    write_clean_cache: bool,
    clean_only: bool,
    clean_sig: dict,
    clean_entries_written: dict,
    cs_idx: int,
    cs_num: int,
    cs_r0: int,
    cs_r1: int,
    cs_e0: int,
    cs_e1: int,
    B: int,
    B_full: int,
    is_moe: bool,
    n_experts: int,
    n_layers: int,
    is_adaptive_route: bool,
    adapt_pool_rows: int,
    route_ceiling: int,
    domains: list[str],
    shard_idx: int,
    need_clean_routes: bool,
    route_counts: dict,
    eff_route_rows: int,
    prefetcher: Any,
    dev: torch.device,
    write_clean_step_fn: Callable,
    final_norm_fn: Callable,
    run_adaptive_fn: Callable,
) -> tuple[torch.Tensor | None, dict | None, dict, int]:
    """Validate route_counts, compute/load final-norm hidden states, and write clean cache if requested."""
    if clean_reader is not None:
        if is_moe and n_experts > 0 and shard_idx == 0:
            route_counts = clean_reader.route_counts or {}
            if sum(sum(c) for dm in route_counts.values() for c in dm.values()) <= 0:
                raise AutoSensitivityError("MoE route_counts captured 0 routed tokens in clean cache (router/experts hook matched no routing indices)")
        return clean_reader.get_final_norm(), None, route_counts, eff_route_rows
    if clean_shard:
        assert cache_path is not None
        fn_meta = write_clean_step_fn("h_final_norm.bin", final_norm_fn(final_hist_map)) if B > 0 else None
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
        return None, {"path": str(sh_meta_p), "clean_only": True, "clean_shard": clean_shard}, route_counts, eff_route_rows
    eff_route_rows = run_adaptive_fn()
    if need_clean_routes and sum(sum(c) for dm in route_counts.values() for c in dm.values()) <= 0:
        raise AutoSensitivityError("MoE route_counts captured 0 routed tokens during clean reference pass (router/experts hook matched no routing indices)")
    h_fn = final_norm_fn(final_hist_map)
    if write_clean_cache and cache_path is not None:
        fn_meta = write_clean_step_fn("h_final_norm.bin", h_fn)
        atomic_write_json(cache_path / "clean_meta.json", {
            "signature": clean_sig, "entries": clean_entries_written, "final_norm": fn_meta,
            "route_counts": route_counts if (is_moe and n_experts > 0) else None, "route_rows_used": int(eff_route_rows),
        }, indent=2, sort_keys=True, trailing_newline=True)
        if clean_only:
            if route_counts:
                _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)
            prefetcher.clear_cache()
            _free_mem(dev, force=True)
            return None, {"path": str(cache_path / "clean_meta.json"), "clean_only": True}, route_counts, eff_route_rows
    if shard_idx != 0:
        route_counts = {}
    return h_fn, None, route_counts, eff_route_rows
