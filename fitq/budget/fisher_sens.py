# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""1-Backward-Pass Hutchinson-Fisher Bit-Allocation Engine (FITQ 2.0).

Computes per-unit (dense projections, shared experts, routed MoE experts, and ``lm_head``)
and per-expert second-order Fisher KL sensitivity in a single layer-streamed backward pass:
  - Prompt-masked Rademacher Hutchinson head probes ``v_t = sqrt(p_t) * xi - <sqrt(p_t), xi> p_t``
    at ``kl_mask == True`` positions and exact ``0`` on prompt/unscored positions (gradients still
    flow backward through attention KV / linear-attention state into prompt features; empty-masked
    rows contribute exact ``0.0`` with zero unmasked fallback).
  - Single-reference-width rotated stand-in error (default ``fq3_eq``) projected across all FITQ
    2.0 codes via measured Gaussian distortion ratios in ``presets/codes_fitq20.json``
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
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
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
    _rotated_standin_multi_detail, _expert_weights,
    width_mse_map,
    width_order_for,
)
from fitq.budget.sens_io import AutoSensitivityError
from fitq.budget.shard_split import resolve_shards_here, run_identity, shard_lengths
from fitq.budget.shard_split import shard_whole_batch_positions as _shard_whole_batch_positions
from fitq.convert.runner import maths_device
from fitq.convert.runtime.compat import (
    configure_unified_cuda_allocator,
    is_unified_memory_device,
    release_unified_cuda_cache,
    restore_fp32_state,
    save_fp32_state,
    set_ieee_fp32,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.streamio import _read_threads
from fitq.text.kl_mask import summarize_kl_mask

from fitq.budget.fisher_math import (
    DEFAULT_EB_K0,
    DEFAULT_EXPERT_ACCUM_MODE,
    DEFAULT_EXPERT_BETA,
    DEFAULT_HEAD_SPEC,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROBES,
    DEFAULT_REF_SPEC,
    DEFAULT_ROW_OUTLIER_MEDIAN_CAP,
    DEFAULT_ROWS,
    DEFAULT_WITHIN_LAYER_MODE,
    FISHER_METHOD,
    FISHER_SENS_SCHEMA,
    FISHER_SHARD_SCHEMA,
    MIN_ROWS_FOR_OUTLIER_CAP,
    VALID_EXPERT_ACCUM_MODES,
    VALID_WITHIN_LAYER_MODES,
    FisherSensitivityError,
    _SPEC_TO_WIDTH_20,
    _finalize_fisher_document,
    aggregate_linear_macro_kl,
    aggregate_session_kl,
    clamp_monotone_curve,
    compute_head_fisher_probes,
    compute_next_token_masks,
    damp_expert_fisher_weights,
    merge_fisher_shards,
    parse_shard_spec,
    project_single_width_curve,
    ref_width_for_spec,
    sample_hutchinson_head_probe_v,
    shrink_expert_fisher_eb,
)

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
                        elif dy.ndim == 4 and dy.shape[0] == B and dy.shape[1] == S:
                            dy = dy * vf.unsqueeze(-1).unsqueeze(-1)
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
def _say(m: str) -> None:
    print(f"[fitq fisher_sens] {m}", flush=True)


from fitq.convert import dead_neurons, expert_fired
from fitq.budget.sens_fast import (
    _det_scatter_add_1d_f64,
    _det_scatter_add_2d_f64,
    _eval_expert_chunk_down,
    _eval_expert_chunk_parts,
    _eval_fused_experts_sorted,
    _score_fused_experts_chunked,
)


from fitq.budget.sens_chunk import (
    DiskActSpill as _DiskActSpill,
    HistoryStore as _HistoryStore,
    act_spill_dir_name as _act_spill_dir_name,
    build_chunk_ckpt_signature as _build_chunk_ckpt_signature,
    choose_fisher_chunk_and_batch as _choose_fisher_chunk_and_batch,
    choose_fisher_fwd_bs as _choose_fisher_fwd_bs,
    choose_spill_chunk_rows as _should_spill_fisher_acts,
    chunk_ckpt_enabled as _chunk_ckpt_enabled,
    chunk_ckpt_paths as _chunk_ckpt_paths,
    chunk_progress_counts as _chunk_progress_counts,
    fisher_standin_cache_budget_bytes as _fisher_standin_cache_budget_bytes,
    load_chunk_ckpt as _load_chunk_ckpt,
    parse_act_spill_opt as _parse_act_spill_opt, parse_chunk_rows_opt as _parse_chunk_rows_opt,
    remove_chunk_ckpt as _remove_chunk_ckpt,
    remove_stale_act_spills as _remove_stale_act_spills,
    resolve_fisher_scratch_dirs as _resolve_fisher_scratch_dirs,
    save_chunk_ckpt as _save_chunk_ckpt,
    should_stage_g_cur_on_cpu as _should_stage_g_cur_on_cpu,
    warn_if_huge_layer_on_fuse as _warn_if_huge_layer_on_fuse,
)


def _fisher_standin_cache_bytes(cache: dict[int, dict[tuple[str, int, str], torch.Tensor]]) -> int:
    total = 0
    for entry in cache.values():
        for t in entry.values():
            total += int(t.numel()) * int(t.element_size())
    return total


@torch.no_grad()
def _compute_w_dn_col_energy(
    w_dn_d: torch.Tensor,
    inter_dim: int,
    dev: torch.device,
    *,
    chunk_size: int = 48,
) -> torch.Tensor:
    """Compute per-expert ``sum(W_dn^2) / inter_dim`` on ``dev`` in bounded chunks (both CPU and GPU)."""
    n_experts = int(w_dn_d.shape[0])
    denom = float(max(1, int(inter_dim)))
    out = torch.empty((n_experts,), dtype=torch.float32, device=dev)
    step = max(1, int(chunk_size))
    for e0 in range(0, n_experts, step):
        e1 = min(n_experts, e0 + step)
        wc = w_dn_d[e0:e1] if w_dn_d.device == dev else w_dn_d[e0:e1].to(dev, non_blocking=False)
        out[e0:e1] = wc.float().pow(2).sum(dim=(1, 2)) / denom
        del wc
    return out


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
    shared_store: Any = None,
    standin_cache_cpu: dict[int, dict[tuple[str, int, str], torch.Tensor]] | None = None,
    remaining_visits_after: int = 0,
    max_cache_bytes: int | None = None,
    sh_idx: int = 0,
    sh_num: int = 1,
    defer_unshared_experts: bool = False,
    stream_expert_standins: bool = False,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[str, list[nn.Parameter]], dict[str, AllocUnit]]:
    """Build rotated stand-in quantized weights (or ``dW = W_q - W``) for all units on ``layer_mod``.

    When ``shared_store`` is attached (multi-GPU sharded sensitivity on offloaded MoE layers),
    3D CPU-offloaded expert stand-in tensors for all expert units in ``layer_idx`` are computed
    ONCE into a single read-only shared blob per spec and zero-copy mmapped across all GPUs.
    When ``standin_cache_cpu`` is provided, non-shared layer stand-ins are cached across chunks
    and loop visits (bounded by ``max_cache_bytes``, popping automatically on the final visit).
    """
    from fitq.budget.sens_clean import _unit_seed
    from fitq.convert.runner import resolve_unit_params

    pair_specs = [PROBE_SPECS_20[sp] for sp in specs]
    spec_w_by_pid: dict[int, dict[str, torch.Tensor]] = {}
    params_by_uid: dict[str, list[nn.Parameter]] = {}
    unit_by_uid: dict[str, AllocUnit] = {}

    # Collect offloaded 3D expert params so they can share ONE read-only blob per spec across GPUs.
    shared_ex_items: list[tuple[str, int, nn.Parameter, int]] = []
    other_items: list[tuple[AllocUnit, int, int, nn.Parameter, int]] = []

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
            spec_w_by_pid[pid] = {}
            W = p.data
            if shared_store is not None and u.is_expert and W.ndim == 3 and W.device.type == "cpu":
                tname = f"{u.uid}_p{p_ord}"
                shared_ex_items.append((tname, pid, p, seed + p_ord * 17))
            elif stream_expert_standins and shared_store is None and u.is_expert and len(params) == 1 and W.ndim == 3:
                continue  # deferred: quantized chunk-by-chunk on GPU inside _score_fused_experts_chunked
            else:
                other_items.append((u, p_ord, pid, p, seed + p_ord * 17))

    if shared_ex_items and shared_store is not None:
        from fitq.convert.shared_experts import SharedTensorSpec
        from fitq.budget.sens_fast import standin_expert_batch, striped_expert_range

        ranges = {name: [striped_expert_range(len(p), i, sh_num, standin_expert_batch(p))
                         for i in range(sh_num)] for name, _, p, _ in shared_ex_items}
        t_specs = [
            SharedTensorSpec(name=tname, shape=tuple(p.data.shape), dtype=p.data.dtype)
            for tname, _pid, p, _sd in shared_ex_items
        ]
        for sp in specs:
            sp_pair = [PROBE_SPECS_20[sp]]
            blob_tag = f"L{int(layer_idx):03d}_std_{sp}"

            def _populate_slice(dst: dict[str, torch.Tensor], s_i: int, s_n: int, _pair=sp_pair) -> None:
                for tname, _pid, p, p_seed in shared_ex_items:
                    W = p.data
                    ex_b = standin_expert_batch(W)
                    e0, e1 = striped_expert_range(int(W.shape[0]), s_i, s_n, ex_b)
                    if e1 <= e0:
                        continue
                    _expert_weights(
                        W[e0:e1], _pair, seed=p_seed + e0 * 31, rot_out=True, rot_in_max=rot_in_max,
                        expert_batch=ex_b, compute_dev=dev, destination=dst[tname][e0:e1],
                    )
                if dev.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            ro_map, _ = shared_store.get_or_create_striped(
                blob_tag, t_specs, _populate_slice, sh_idx=sh_idx, sh_num=sh_num, ranges=ranges,
            )
            for tname, pid, _p, _sd in shared_ex_items:
                spec_w_by_pid[pid][sp] = ro_map[tname]

    cached_entry: dict[tuple[str, int, str], torch.Tensor] | None = None
    if standin_cache_cpu is not None and layer_idx in standin_cache_cpu:
        cached_entry = (
            standin_cache_cpu.pop(layer_idx)
            if int(remaining_visits_after) <= 0
            else standin_cache_cpu[layer_idx]
        )

    should_cache = False
    new_cache_entry: dict[tuple[str, int, str], torch.Tensor] = {}
    if cached_entry is None and standin_cache_cpu is not None and other_items and int(remaining_visits_after) > 0:
        need_b = len(specs) * sum(
            int(p.data.numel()) * int(p.data.element_size()) for u, _, _, p, _ in other_items
            if not (defer_unshared_experts and u.is_expert and p.data.ndim == 3)
        )
        should_cache = (
            max_cache_bytes is None
            or (_fisher_standin_cache_bytes(standin_cache_cpu) + need_b <= int(max_cache_bytes))
        )

    for u, p_ord, pid, p, p_seed in other_items:
        W = p.data
        entry = spec_w_by_pid[pid]
        if defer_unshared_experts and u.is_expert and W.ndim == 3:
            continue
        if cached_entry is not None and all((u.uid, p_ord, sp) in cached_entry for sp in specs):
            for sp in specs:
                entry[sp] = cached_entry[(u.uid, p_ord, sp)].to(W.device, dtype=W.dtype)
            continue
        options = dict(seed=p_seed, rot_out=True, rot_in_max=rot_in_max, expert_batch=32, compute_dev=dev)
        if u.is_expert and W.ndim == 3:
            weights = _expert_weights(W, pair_specs, **options)
        else:
            weights = [r[0] for r in _rotated_standin_multi_detail(W, pair_specs, **options)]
        for sp, q_t in zip(specs, weights):
            if u.is_expert and W.ndim == 3:
                val = q_t.to(W.device, dtype=W.dtype)
            else:
                val = (q_t.to(W.device, dtype=W.dtype) - W).detach()
            entry[sp] = val
            if should_cache:
                new_cache_entry[(u.uid, p_ord, sp)] = val.detach().to("cpu")

    if should_cache and new_cache_entry:
        standin_cache_cpu[layer_idx] = new_cache_entry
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
    shards_here: int | None = None,
    offload_experts: str = "auto",
    offload_expert_chunk: int | None = None,
    expert_source: str = "auto",
    max_host_ram_bytes: int | None = None,
    single_node: bool = False,
    domain_weighting: str = "session",
    emit_hout: Path | str | None = None,
    hout_sums: str = "split",
    hout_width_map: Path | str | None = None,
    shared_expert_root: Path | str | None = None,
    scratch_dir: Path | str | None = None,
    act_spill_dir: Path | str | None = None,
    hout_carry_dir: Path | str | None = None, chunk_rows: int | str | None = None, act_spill: bool | str | None = None,
    router_jacobian_mode: str = "off",
    router_sigma_json: Path | str | None = None,
    router_target_bpw: float | None = None,
    router_core_bpw: float = 6.0,
    router_calib_rows: int = 8,
    router_noise_mode: str = "weight_rms",
    router_stein_min_z: float = 0.15,
    router_stein_max_z: float = 3.5,
    router_boundary_in: int = 1,
    router_boundary_out: int = 1,
    router_boundary_norm: str = "auto",
    router_stein_diag_out: Path | str | None = None,
    damage_scale: Path | str | None = None,
) -> dict[str, Any]:
    """Run 1-Backward-Pass Hutchinson-Fisher sensitivity on ``model_dir`` (single GPU or shard ``I/N``)."""
    from fitq.budget.router_stein import (
        InlineShadowSigmaCalibrator,
        _extract_gate_hook_args,
        build_stein_router_config,
        compute_stein_microbatch_gate_grad,
        resolve_router_module,
    )
    from fitq.budget.sens_clean import _load_calib_tokens_stratified_plan, _unit_seed
    from fitq.budget.sens_fast import accum_dense_dot_gpu, allow_fisher_next_prefetch, flush_dense_dot_gpu, release_layer_mod, should_drop_fisher_read_cache
    from fitq.convert.families import load_arch
    from fitq.convert.hout import _set_experts
    from fitq.convert.runner import LayerPrefetcher, RoutingTap, arch_schedule_info, extract_experts_inputs, free_cuda_mem, ple_ctx, proportional_vram_reserve_gib, run_app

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
    ds_doc: dict[str, Any] | None = None
    ds_embed: dict[str, Any] | None = None
    if damage_scale is not None:
        from fitq.budget.damage_scale import compact_damage_scale_payload, load_damage_scale_doc
        ds_doc = load_damage_scale_doc(damage_scale)
        ds_embed = compact_damage_scale_payload(ds_doc)
    stein_cfg, stein_diag_acc = build_stein_router_config(
        router_jacobian_mode=router_jacobian_mode, router_sigma_json=router_sigma_json,
        damage_scale_doc=ds_doc, damage_scale_path=damage_scale,
        router_target_bpw=router_target_bpw, router_core_bpw=router_core_bpw,
        router_calib_rows=router_calib_rows, router_noise_mode=router_noise_mode,
        router_stein_min_z=router_stein_min_z, router_stein_max_z=router_stein_max_z,
        router_boundary_in=router_boundary_in, router_boundary_out=router_boundary_out,
        router_boundary_norm=router_boundary_norm, router_stein_diag_out=router_stein_diag_out,
        error_cls=FisherSensitivityError,
    )
    explicit_cr, explicit_sp = _parse_chunk_rows_opt(chunk_rows, error_cls=FisherSensitivityError), _parse_act_spill_opt(act_spill, error_cls=FisherSensitivityError)
    specs = list(dict.fromkeys(multi_specs)) if multi_specs else [ref_spec]
    if ref_spec not in specs:
        specs.insert(0, ref_spec)
    for sp in specs:
        ref_width_for_spec(sp)

    model_path, text_path, out_path = Path(model_dir), Path(text_dir), Path(out_dir)
    sh_idx, sh_num = parse_shard_spec(shard)
    # Rows are divided among all shards, memory only among those on this machine.
    sh_here = resolve_shards_here(shards_here, sh_num)
    here_idx = sh_idx % sh_here
    info = inspect_model(model_path, model_settings=model_settings, fmt="2.0")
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

    ids_all, domains_all, selected, _ex_i, _ex_d, _ex_idx, km_all, km_src, vm_all, _ex_vm = _load_calib_tokens_stratified_plan(
        text_path, max_rows=int(max_rows), max_tokens=max_tokens,
        route_rows=None, model_dir=model_path, return_kl_mask=True, return_valid_mask=True,
    )
    B_all, S = int(ids_all.shape[0]), int(ids_all.shape[1])
    domains = sorted(set(domains_all))
    dom_to_idx = {d: i for i, d in enumerate(domains)}
    kl_summary = summarize_kl_mask(km_all, domains_all, S, source=str(km_src))
    dw_mode = str(domain_weighting).strip().lower()
    if dw_mode != "session":
        raise FisherSensitivityError(
            f"label-based domain_weighting={domain_weighting!r} has been removed; Fisher sensitivity is always label-free ('session')"
        )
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
            if isinstance(_rdoc, list) and len(_rdoc) > max(selected, default=-1):
                row_session_ids_all = [
                    (str(_rdoc[src]).strip() or f"row_{i}") if _rdoc[src] is not None else f"row_{i}"
                    for i, src in enumerate(selected)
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

    from fitq.budget.sens_fast import (
        align_chunk_and_fwd_bs,
        fisher_forward, fisher_forward_groups,
        choose_fisher_bwd_bs,
        choose_fisher_shard_block,
        choose_offload_expert_chunk,
        format_stream_expert_standins_log,
        resolve_stream_expert_standins,
    )

    max_layer_bf16_b = max(
        (sum(int(u.numel) * 2 for u in lu) for lu in units_by_layer.values()),
        default=0,
    )
    huge_layer_vram = bool(dev.type == "cuda" and max_layer_bf16_b > (16 << 30))
    eff_offload_experts = (
        "always" if (huge_layer_vram and str(offload_experts) == "auto") else offload_experts
    )
    est_shared_store = bool(is_moe and sh_here > 1 and str(eff_offload_experts) != "never")
    run_stream_ex_standins, run_stream_ex_reason = resolve_stream_expert_standins(
        shared_expert_store_active=est_shared_store,
        huge_layer_vram=huge_layer_vram,
        offload_experts_mode=str(eff_offload_experts),
        error_cls=FisherSensitivityError,
    )
    eff_offload_expert_chunk = choose_offload_expert_chunk(
        explicit_chunk=offload_expert_chunk, dev=dev, huge_layer_vram=huge_layer_vram,
        n_experts=n_experts, max_layer_bytes=max_layer_bf16_b, sh_num=sh_here,
        stream_expert_standins=run_stream_ex_standins,
    )
    # Shard in whole max(fwd_bs, bwd_bs) blocks so multi-GPU runs execute identical forward AND backward micro-batches.
    hw_bwd_bs = choose_fisher_bwd_bs(
        dev=dev, S=S, huge_layer_vram=huge_layer_vram,
        max_layer_bytes=max_layer_bf16_b, sh_num=sh_here,
    )
    shard_block = choose_fisher_shard_block(
        B_all=B_all, hw_bwd_bs=hw_bwd_bs, huge_layer_vram=huge_layer_vram, is_moe=is_moe,
        sh_num=sh_here, offload_experts=offload_experts, dev=dev, fwd_bs_fn=_choose_fisher_fwd_bs,
    )
    my_pos = _shard_whole_batch_positions(B_all, sh_idx, sh_num, shard_block)
    run_id = run_identity(model_path, ids_all, km_all, vm_all, shards_here=sh_here)
    shard_meta = dict(run_id) if sh_num > 1 else {}
    ids = ids_all[my_pos].contiguous()
    row_domains = [domains_all[i] for i in my_pos]
    row_session_ids = [row_session_ids_all[i] for i in my_pos]
    km = km_all[my_pos].contiguous() if km_all is not None else None
    vm = vm_all[my_pos].contiguous() if vm_all is not None else None
    B = int(ids.shape[0])

    scored_next, vm_full = compute_next_token_masks(B, S, kl_mask=km, valid_mask=vm)
    row_scored_tokens = scored_next.sum(dim=1).cpu().numpy().astype(np.float64)
    from fitq.convert.runtime.streamio import compute_valid_seq_lens
    row_lens = [max(1, n) for n in (compute_valid_seq_lens(vm_full, S) or [S] * B)]

    # Per-unit signed coherent accumulators [P, B] (summed across loop visits BEFORE squaring!)
    a_unit_by_spec: dict[str, dict[str, np.ndarray]] = {
        sp: {u.uid: np.zeros((n_probes, B), dtype=np.float64) for u in units_meta} for sp in specs
    }
    a_shrink_by_uid: dict[str, np.ndarray] = {}
    shrink_gated_uids: set[str] = set()
    experts_are_gated = bool(getattr(st.caps, "experts_gated", True)) if (st is not None and getattr(st, "caps", None) is not None) else True
    a_head_by_spec: dict[str, np.ndarray] | None = (
        {DEFAULT_HEAD_SPEC: np.zeros((n_probes, B), dtype=np.float64)} if head_unit is not None else None
    )
    route_counts: dict[str, dict[str, list[int]]] = {d: {} for d in domains} if is_moe else {}
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] = (
        {sec: {d: {} for d in domains} for sec in ("gate_up", "down", "counts")} if is_moe else {}
    )
    has_routed_energy = False
    dead = dead_neurons.Report(_say, quiet=sh_num == 1)   # one run over every row: the lines come at the end
    fired: dict | None = {}   # layer -> expert_fired.FiredAccum (None: resumed from a checkpoint without flags)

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

    hout_manifest_path: Path | None = None
    if B > 0:
        arch = prefetcher = own_pool = shared_expert_store = shx_prepop = act_spill = hist_store = hout_acc = None
        shard_ple_stack, chunk_ple_stack = contextlib.ExitStack(), contextlib.ExitStack()
        saved_fp32 = save_fp32_state()
        set_ieee_fp32(set_=True)
        try:
            # Large-layer VRAM guard (e.g. 763B 384-expert MoE with ~25 GiB/layer BF16):
            # force expert offloading and disable next-layer GPU prefetch so backward never OOMs 64 GiB cards.
            is_uni_cuda = bool(dev.type == "cuda" and torch.cuda.is_available() and is_unified_memory_device(dev))
            configure_unified_cuda_allocator(
                dev, stage="fisher_sens", log_fn=(lambda m: print(m, flush=True)) if here_idx == 0 else (lambda _m: None),
            )
            act_spill_root, hout_carry_path = _resolve_fisher_scratch_dirs(
                out_path, emit_hout, scratch_dir=scratch_dir, act_spill_dir=act_spill_dir,
                hout_carry_dir=hout_carry_dir, sh_idx=sh_idx, sh_num=sh_num,
            )
            arch = load_arch(
                str(model_path), str(dev), dtype, settings=model_settings,
                offload_experts=eff_offload_experts, offload_expert_chunk=eff_offload_expert_chunk,
                expert_source=expert_source,
            )
            arch.configure_sequence_length(S)
            # Multi-GPU sharded MoE sensitivity: share ONE read-only CPU expert store (W and stand-in q_t)
            # across all shards via SharedExpertStore so N GPUs hold 1x expert RAM instead of Nx.
            if is_moe and sh_here > 1 and str(eff_offload_experts) != "never" and hasattr(arch, "configure_shared_experts"):
                from fitq.convert.shared_experts import SharedExpertPrepopulator, attach_peer_shared_experts

                est_layer_b = int(max(1, max_layer_bf16_b) * (1 if dtype == torch.bfloat16 else 2))
                shared_expert_store = attach_peer_shared_experts(
                    arch,
                    Path(shared_expert_root) if shared_expert_root is not None else out_path.parent,
                    sig_seed=f"fisher_sens:{model_path.resolve()}:{dtype}:{seed}:{rot_in_max}:{','.join(specs)}",
                    est_layer_bytes=est_layer_b, shard=(here_idx, sh_here),
                )
                if here_idx == 0 and shared_expert_store is not None:
                    shx_prepop = SharedExpertPrepopulator(arch, shared_expert_store, est_layer_bytes=est_layer_b)
            arch.expert_taps_alloc = False
            if getattr(arch, "ck", None) is not None and hasattr(arch.ck, "drop_read_cache"):
                arch.ck.drop_read_cache = should_drop_fisher_read_cache(
                    arch, max_host_ram_bytes=eff_max_host_ram, dev=dev, huge_layer_vram=huge_layer_vram,
                )
            if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
                own_pool = ThreadPoolExecutor(max_workers=_read_threads(2), thread_name_prefix="fsens-rd")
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
            allow_next_pf = allow_fisher_next_prefetch(arch, huge_layer_vram=huge_layer_vram, dev=dev, max_host_ram_bytes=eff_max_host_ram)

            # Build lm_head stand-in delta once (optional); offload large FP32 heads (>= 512 MiB) to CPU between
            # chunks so 2-5 GiB of idle head weights do not occupy VRAM across all forward/backward trunk layers.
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
            offload_head = bool(dev.type == "cuda" and (W_head.numel() * 4) >= (512 << 20))
            if offload_head:
                W_head = W_head.to("cpu")
                if head_dW is not None:
                    head_dW = head_dW.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Process rows in memory-bounded chunks (keeping host RAM & VRAM low!)
            probe_h = arch.embed(ids[:1, : min(S, 8)]).to(dev, dtype=dtype)
            carry_w = int(probe_h.shape[-1])
            saved_w = int(arch.history_out(probe_h).shape[-1]) if compact_history else carry_w
            del probe_h
            elem_b = 2 if dtype == torch.bfloat16 else 4
            hw_bwd_bs = choose_fisher_bwd_bs(
                dev=dev, S=S, huge_layer_vram=huge_layer_vram, carry_w=carry_w,
                max_layer_bytes=max_layer_bf16_b, sh_num=sh_here,
            )
            spill_parent = act_spill_root if (act_spill_root != out_path or out_path.is_dir()) else out_path.parent
            spill_parent.mkdir(parents=True, exist_ok=True)

            run_stream_ex_standins, run_stream_ex_reason = resolve_stream_expert_standins(
                shared_expert_store_active=(shared_expert_store is not None),
                huge_layer_vram=huge_layer_vram,
                offload_experts_mode=str(eff_offload_experts),
                error_cls=FisherSensitivityError,
            )

            ckpt_bytes = (
                int(arch.ck.total_weight_bytes())
                if (getattr(arch, "ck", None) is not None and hasattr(arch.ck, "total_weight_bytes"))
                else 0
            )
            if ckpt_bytes <= 0:
                ckpt_bytes = max(0, int(info.get("orig_model_bytes") or 0))

            def _sizes(n_rows: int) -> tuple[int, int, int, bool, bool]:
                """``(chunk_rows, fwd_bs, bwd_bs, use_act_spill, g_cur_cpu)`` of a shard of ``n_rows`` rows here."""
                dims = dict(
                    B=n_rows, S=S, A=A, n_probes=n_probes, carry_w=carry_w, saved_w=saved_w,
                    compact_history=compact_history, huge_layer_vram=huge_layer_vram, elem_b=elem_b,
                    dev=dev, sh_num=sh_here, max_host_ram_bytes=eff_max_host_ram,
                )
                cr, bwd_bs = _choose_fisher_chunk_and_batch(**dims, target_bwd_bs=hw_bwd_bs)
                use_act_spill, spill_cr = _should_spill_fisher_acts(
                    **dims, ram_chunk_rows=cr, bwd_bs=bwd_bs, spill_parent=spill_parent,
                    max_layer_bytes=max_layer_bf16_b, ckpt_bytes=ckpt_bytes,
                    stream_expert_standins=run_stream_ex_standins,
                    **({"explicit_act_spill": explicit_sp} if explicit_sp is not None else {}),
                )
                if explicit_cr is not None:
                    cr, bwd_bs = max(1, min(int(n_rows), explicit_cr)), max(1, min(int(n_rows), explicit_cr, hw_bwd_bs))
                elif use_act_spill:
                    cr, bwd_bs = spill_cr, max(1, min(spill_cr, hw_bwd_bs))
                    cr = max(bwd_bs, (cr // bwd_bs) * bwd_bs) if cr > bwd_bs else cr
                g_cur_cpu = _should_stage_g_cur_on_cpu(
                    dev=dev, chunk_rows=cr, S=S, n_probes=n_probes, carry_w=carry_w, elem_b=elem_b,
                    huge_layer_vram=huge_layer_vram, max_host_ram_bytes=eff_max_host_ram, sh_num=sh_here,
                )
                fwd_bs = _choose_fisher_fwd_bs(
                    chunk_rows=cr, bwd_bs=bwd_bs, huge_layer_vram=huge_layer_vram,
                    is_offloaded=bool(shared_expert_store is not None or str(eff_offload_experts) == "always"), dev=dev,
                )
                cr, fwd_bs = align_chunk_and_fwd_bs(cr, bwd_bs, fwd_bs, shard_block)
                return cr, fwd_bs, bwd_bs, use_act_spill, g_cur_cpu

            chunk_rows, fwd_bs, bwd_bs, use_act_spill, g_cur_cpu = _sizes(B)
            if sh_num > 1:
                # What this machine would give every shard length of the run: the merge compares it between shards.
                by_rows = {str(n): list(_sizes(n)[:3]) for n in shard_lengths(B_all, sh_num, shard_block) if n != B}
                shard_meta["batch_sizes"] = {
                    "shard_block": shard_block, "dtype": str(dtype), "rot_in_max": rot_in_max,
                    "offload_expert_chunk": eff_offload_expert_chunk,
                    "chunk_fwd_bwd_by_rows": {**by_rows, str(B): [chunk_rows, fwd_bs, bwd_bs]},
                }
            if act_spill_root.is_dir():
                _remove_stale_act_spills(act_spill_root)
            if use_act_spill:
                act_spill_root.mkdir(parents=True, exist_ok=True)
            _sp_dir = act_spill_root / _act_spill_dir_name()
            hist_store = _HistoryStore(arch, A, saved_w, _sp_dir if use_act_spill else None) if compact_history else None
            act_spill = _DiskActSpill(_sp_dir) if (use_act_spill and not compact_history) else None
            logged_dynamic_stream = False

            n_total_chunks = int(math.ceil(B / max(1, chunk_rows)))
            _ckpt_p, _sha_p = _chunk_ckpt_paths(out_path, sh_idx, sh_num)
            has_existing_ckpt = _ckpt_p.is_file() or _sha_p.is_file()
            if emit_hout is not None:
                from fitq.budget.fisher_hout import FisherHoutAccumulator
                hout_acc = FisherHoutAccumulator(
                    emit_hout, arch=arch, ids_all=ids_all, text_dir=text_path, n_probes=n_probes, seed=seed,
                    sh_idx=sh_idx, sh_num=sh_num, my_pos=my_pos, sums=hout_sums, width_map=hout_width_map,
                    kl_mask_all=km_all, valid_mask_all=vm_all,
                    max_host_ram_bytes=eff_max_host_ram,
                    persist_carry=(True if sh_here < sh_num and _chunk_ckpt_enabled() else (False if not _chunk_ckpt_enabled() else None)),
                    huge_layer_vram=huge_layer_vram, carry_dir=hout_carry_path,
                    ckpt_bytes=ckpt_bytes, n_chunks=n_total_chunks,
                    use_act_spill=use_act_spill, has_existing_ckpt=has_existing_ckpt,
                    router_jacobian_meta=stein_cfg.metadata(),
                )

            ckpt_on = _chunk_ckpt_enabled() and (hout_acc is None or hout_acc.persist_carry)
            ckpt_sig = _build_chunk_ckpt_signature(
                model_path=model_path, text_path=text_path, sh_idx=sh_idx, sh_num=sh_num,
                B=B, S=S, n_probes=n_probes, seed=seed, ref_spec=ref_spec, specs=list(specs),
                within_layer_mode=within_layer_mode, eff_exp_accum=eff_exp_accum, rot_in_max=rot_in_max,
                dtype=dtype, n_layers=n_layers, n_experts=n_experts, domains=domains, my_pos=my_pos,
                unit_uids=[u.uid for u in units_meta], has_head=bool(head_unit is not None),
                emit_hout_sig=(hout_acc.ckpt_signature() if hout_acc is not None else None),
                split_meta=(shard_meta if sh_here < sh_num else None),
                content_meta=run_id,
            )
            from fitq.convert.length_batches import trim_enabled
            if vm is not None and trim_enabled() and fwd_bs > 1:
                ckpt_sig["length_grouped_forward"] = fwd_bs
            if stein_cfg.enabled:
                ckpt_sig["router_jacobian"] = stein_cfg.metadata()
            if ds_embed is not None:
                ckpt_sig["damage_scale_format"] = ds_embed.get("format")
                ckpt_sig["damage_scale_n_units"] = len(ds_embed.get("units") or {})
            done_rows = 0
            if ckpt_on:
                resumed_ckpt = _load_chunk_ckpt(
                    out_path, sh_idx=sh_idx, sh_num=sh_num,
                    expected_signature=ckpt_sig, error_cls=FisherSensitivityError,
                )
                if resumed_ckpt is not None:
                    done_rows = int(resumed_ckpt["done_rows"])
                    a_unit_by_spec = resumed_ckpt["a_unit_by_spec"]
                    a_head_by_spec = resumed_ckpt["a_head_by_spec"]
                    route_counts = resumed_ckpt["route_counts"]
                    routed_energy = resumed_ckpt["routed_energy"]
                    has_routed_energy = bool(resumed_ckpt["has_routed_energy"])
                    exp_signed_coh = resumed_ckpt["exp_signed_coh"]
                    exp_incoh_dom_acc = resumed_ckpt["exp_incoh_dom_acc"]
                    exp_hits_dom_acc = resumed_ckpt["exp_hits_dom_acc"]
                    _ex_ckpt = resumed_ckpt.get("extra")
                    if isinstance(_ex_ckpt, dict):
                        if isinstance(_ex_ckpt.get("a_shrink_by_uid"), dict):
                            a_shrink_by_uid = {
                                str(k): np.asarray(v, dtype=np.float64)
                                for k, v in _ex_ckpt["a_shrink_by_uid"].items()
                            }
                        if isinstance(_ex_ckpt.get("shrink_gated_uids"), list):
                            shrink_gated_uids = {str(x) for x in _ex_ckpt["shrink_gated_uids"]}
                    fired = expert_fired.resume(_ex_ckpt.get("fired") if isinstance(_ex_ckpt, dict) else None, dead)
                    if hout_acc is not None:
                        hout_acc.restore_from_ckpt(done_rows, _ex_ckpt)
                    if here_idx == 0:
                        print(f"[fitq fisher_sens] resumed mid-shard checkpoint: done_rows={done_rows}/{B}", flush=True)

            chunk_starts = list(range(done_rows, B, chunk_rows))
            n_chunks = len(chunk_starts)
            done_chunks, total_chunks = _chunk_progress_counts(B, done_rows, chunk_rows, n_chunks)
            remaining_bwd_visits: dict[int, int] = defaultdict(int)
            for l_s, _ in sched:
                remaining_bwd_visits[l_s] += n_chunks
            standin_cache_cpu: dict[int, dict[tuple[str, int, str], torch.Tensor]] = {}
            res_host_b = (
                (int(n_probes) * int(chunk_rows) * int(S) * int(carry_w) * int(elem_b) * sh_here)
                if g_cur_cpu else 0
            ) + (2 * int(max_layer_bf16_b) if shared_expert_store is not None else 0)
            max_standin_cache_bytes = _fisher_standin_cache_budget_bytes(
                sh_here, max_host_ram_bytes=eff_max_host_ram, reserved_host_bytes=res_host_b,
                n_chunks=n_chunks, is_looped=is_looped, huge_layer_vram=huge_layer_vram, dev=dev,
            )
            w_dn_col_cache: dict[int, torch.Tensor] = {}
            t_run0 = time.monotonic()
            sh_lbl = f"shard {sh_idx + 1}/{sh_num}" if sh_num > 1 else "single"
            if here_idx == 0:
                if huge_layer_vram:
                    _fuse_paths: dict[str, Path | str | None] = {"model": model_path, "out": out_path, "emit_hout": emit_hout}
                    if act_spill is not None and act_spill_root != out_path:
                        _fuse_paths["act_spill"] = act_spill_root
                    if hout_acc is not None and hout_carry_path is not None:
                        _fuse_paths["hout_carry"] = hout_carry_path.parent
                    _warn_if_huge_layer_on_fuse(
                        _fuse_paths, max_layer_bytes=max_layer_bf16_b, n_layers=A, ckpt_bytes=ckpt_bytes,
                        chunk_rows=(chunk_rows if use_act_spill else 0), S=S, saved_w=saved_w, elem_b=elem_b,
                    )
                resume_str = f"resuming {n_chunks} remaining from row {done_rows}, " if done_rows > 0 else ""
                print(
                    f"[fitq fisher_sens] {sh_lbl} start: {B} rows x {S} tok, {total_chunks} chunks "
                    f"({resume_str}chunk_rows={chunk_rows}, fwd_bs={fwd_bs}, bwd_bs={bwd_bs}, A={A}, P={n_probes}, "
                    f"act_spill={'on' if use_act_spill else 'off'}, g_cur={'cpu' if g_cur_cpu else 'gpu'})",
                    flush=True,
                )
                if is_moe:
                    print(format_stream_expert_standins_log(run_stream_ex_standins, run_stream_ex_reason), flush=True)

            from fitq.budget.sens_fast import choose_fisher_ple_hoist

            sched_layers = list(dict.fromkeys(l_i for l_i, _ in sched))
            ple_mode, ple_budget_b = choose_fisher_ple_hoist(
                arch, sched_layers, n_rem_rows=max(0, B - done_rows), seq_len=S, elem_b=elem_b,
                dev=dev, sh_num=sh_here, max_host_ram_bytes=eff_max_host_ram, huge_layer_vram=huge_layer_vram,
            )
            if ple_mode == "shard" and done_rows < B:
                shard_ple_stack.enter_context(ple_ctx(arch, sched_layers, ids[done_rows:B], max_bytes=ple_budget_b))
            for chunk_idx, c0 in enumerate(chunk_starts):
                chunk_ple_stack.close()
                t_c0 = time.monotonic()
                c1 = min(B, c0 + chunk_rows)
                if hout_acc is not None:
                    hout_acc.begin_chunk(c0, c1, B, sched)
                Bc = c1 - c0
                Sc = max(row_lens[c0:c1])
                groups = fisher_forward_groups(row_lens[c0:c1], fwd_bs, dev)
                c_ids = ids[c0:c1, :Sc].contiguous()
                c_scored = scored_next[c0:c1, : max(1, Sc - 1)].contiguous()
                c_vm = vm_full[c0:c1, :Sc].contiguous()
                c_gids = my_pos[c0:c1]
                c_dom_ids = [dom_to_idx[row_domains[i]] for i in range(c0, c1)]
                if ple_mode == "chunk":
                    chunk_ple_stack.enter_context(ple_ctx(arch, sched_layers, c_ids, max_bytes=ple_budget_b))

                # 1. Forward pass: store exact ragged CPU/disk states per application
                sigma_cal: InlineShadowSigmaCalibrator | None = None
                cal_h_clean: torch.Tensor | None = None
                cal_uses_h_cur = False
                if stein_cfg.needs_inline_calibration and is_moe:
                    # Use deterministic global stratified canary rows (ids_all[:n_cal]) so multi-host
                    # shards calibrate the exact same sigma_l without cross-shard communication.
                    n_cal = min(B_all, max(1, int(stein_cfg.calib_rows)))
                    _, vm_all_full = compute_next_token_masks(B_all, S, kl_mask=km_all, valid_mask=vm_all)
                    cal_lens = [max(1, int(n)) for n in (compute_valid_seq_lens(vm_all_full[:n_cal], S) or [S] * n_cal)]
                    s_cal = max(cal_lens)
                    cal_ids_g = ids_all[:n_cal, :s_cal].contiguous()
                    cal_vm_g = vm_all_full[:n_cal, :s_cal].contiguous()
                    cal_uses_h_cur = bool(hist_store is None and sh_num == 1 and c0 == 0 and n_cal <= Bc)
                    sigma_cal = InlineShadowSigmaCalibrator(
                        cal_ids=cal_ids_g,
                        cal_vm=cal_vm_g,
                        cal_row_lens=cal_lens,
                        fwd_bs=fwd_bs,
                        dev=dev,
                        dtype=dtype,
                        target_bpw=(float(stein_cfg.target_bpw) if stein_cfg.target_bpw is not None else 2.8),
                        core_bpw=stein_cfg.core_bpw,
                        noise_mode=stein_cfg.noise_mode,
                        seed=seed,
                    )
                    quant_keys_by_layer_cal: dict[int, set[str]] = {}
                    for _u in units_meta:
                        if _u.layer is not None and int(_u.layer) >= 0 and not _u.is_expert:
                            quant_keys_by_layer_cal.setdefault(int(_u.layer), set()).update(_u.keys)
                with torch.no_grad():
                    if hist_store is not None:
                        hist_store.write_embed(arch, c_ids, fwd_bs, dev, dtype)
                        h_cur: torch.Tensor | None = None
                    else:
                        h_cur = arch.embed(c_ids).to(dev, dtype=dtype)
                        app_in_cpu: list[torch.Tensor | None] = [None] * A
                    if sigma_cal is not None:
                        if cal_uses_h_cur:
                            assert h_cur is not None
                            sigma_cal.init_from_clean_embed(h_cur)
                        else:
                            cal_h_clean = arch.embed(sigma_cal.cal_ids).to(dev, dtype=dtype)
                            sigma_cal.init_from_clean_embed(cal_h_clean)

                    for app_idx, (l_i, _pass_i) in enumerate(sched):
                        nxt_l = (sched[app_idx + 1][0] if app_idx + 1 < A else None) if allow_next_pf else None
                        if hist_store is None:
                            assert h_cur is not None
                            if act_spill is not None:
                                act_spill.put(app_idx, h_cur)
                            else:
                                app_in_cpu[app_idx] = h_cur.detach().cpu()
                        with (ple_ctx(arch, [l_i], c_ids, max_bytes=eff_max_host_ram) if ple_mode == "off" else contextlib.nullcontext()):
                            if is_uni_cuda:
                                release_unified_cuda_cache(dev)
                            lmod = prefetcher.build(l_i, nxt_l)
                            if shx_prepop is not None and app_idx + 1 < A:
                                nxt_shx_l = sched[app_idx + 1][0]
                                if nxt_shx_l != l_i:
                                    shx_prepop.submit(nxt_shx_l, min_fs_total_slots=2)
                            if is_moe:
                                _set_experts(arch, lmod, "grouped_seq" if dev.type == "cuda" else "loop")
                            from fitq.budget.sens_fast import fused_experts_module, stage_clean_experts_on_gpu
                            ex_mod_f, has_fused_ex_f = fused_experts_module(arch, lmod, is_moe)
                            with (
                                stage_clean_experts_on_gpu(ex_mod_f, dev, bwd_bs=fwd_bs, chunk_size=int(eff_offload_expert_chunk or 48))
                                if (has_fused_ex_f and ex_mod_f is not None) else contextlib.nullcontext(False)
                            ):
                                if sigma_cal is not None:
                                    _h_ref = h_cur if cal_uses_h_cur else cal_h_clean
                                    assert _h_ref is not None
                                    _clean_next = sigma_cal.step_layer(
                                        arch=arch, lmod=lmod, l_i=l_i, app_idx=app_idx, is_looped=is_looped,
                                        run_app_fn=run_app, h_clean_before=_h_ref,
                                        ex_mod=ex_mod_f, has_fused_ex=has_fused_ex_f,
                                        quantized_linear_keys=quant_keys_by_layer_cal.get(int(l_i), set()),
                                        layer_prefix=arch.layer_prefix(l_i),
                                        return_clean_next=(not cal_uses_h_cur),
                                    )
                                    if not cal_uses_h_cur and _clean_next is not None:
                                        cal_h_clean = _clean_next
                                if hist_store is not None:
                                    h_cur = hist_store.run_app_forward(
                                        arch, lmod, l_i, app_idx, c_ids, row_lens, c0, Bc, Sc,
                                        fwd_bs, dtype, is_looped, (app_idx == A - 1), run_app,
                                    )
                                else:
                                    assert h_cur is not None
                                    h_cur = fisher_forward(
                                        h_cur, c_ids, groups,
                                        lambda x, tok: run_app(arch, lmod, l_i, x, tok, app_idx, is_looped),
                                    )
                            release_layer_mod(arch, lmod)
                            del ex_mod_f, lmod
                    assert h_cur is not None
                    h_last = h_cur.detach()
                    del h_cur
                    if sigma_cal is not None:
                        stein_cfg.sigma_by_layer.update(sigma_cal.sigma_by_layer)
                        if stein_diag_acc is not None:
                            stein_diag_acc.inline_shadow_diag = {str(k): dict(v) for k, v in sorted(sigma_cal.layer_diag.items())}
                        if hout_acc is not None:
                            hout_acc.router_jacobian_meta = stein_cfg.metadata()
                        if here_idx == 0 and stein_cfg.sigma_by_layer:
                            _sv = [stein_cfg.sigma_by_layer[k] for k in sorted(stein_cfg.sigma_by_layer)]
                            print(
                                f"[fitq fisher_sens] inline shadow sigma_l calibrated across {len(_sv)} MoE layers "
                                f"(N_cal={sigma_cal.n_cal}, target_bpw={stein_cfg.target_bpw}, core_bpw={stein_cfg.core_bpw}, "
                                f"mode={stein_cfg.noise_mode}): min={min(_sv):.5f} med={sorted(_sv)[len(_sv)//2]:.5f} max={max(_sv):.5f}",
                                flush=True,
                            )
                        sigma_cal.x_shadow = None
                        sigma_cal = None
                        cal_h_clean = None
                if is_uni_cuda:
                    release_unified_cuda_cache(dev)
                t_fwd_end = time.monotonic()

                # 2. Head Fisher probes per micro-batch (exact 0 on prompt/unscored positions & empty-masked rows;
                # per-micro-batch slicing keeps arch.final bit-exact across 1/2/4/8 GPU sharding and cuts VRAM 4x).
                from fitq.convert.families.base import FamilyAdapter as _BaseArch
                head_logits_fn = arch.logits if (type(arch).logits is not _BaseArch.logits) else None
                W_head_dev = W_head.to(dev) if offload_head else W_head
                head_dW_dev = (head_dW.to(dev) if (offload_head and head_dW is not None) else head_dW)
                G_cur = torch.zeros(
                    ((Bc, n_probes, Sc, int(arch.W)) if g_cur_cpu else (n_probes, Bc, Sc, int(arch.W))),
                    dtype=dtype, device=(torch.device("cpu") if g_cur_cpu else dev),
                )
                for i in range(0, Bc, bwd_bs):
                    j = min(Bc, i + bwd_bs)
                    Si = max(row_lens[c0 + i : c0 + j])
                    h_last_req = h_last[i:j, :Si].detach().requires_grad_(True)
                    with torch.enable_grad():
                        h_fin = arch.final(h_last_req)
                    g_fin, a_h_mb = compute_head_fisher_probes(
                        h_fin.detach(), W_head_dev, c_scored[i:j, : max(1, Si - 1)], n_probes=n_probes,
                        row_global_ids=c_gids[i:j], base_seed=seed, head_dW=head_dW_dev, out_dtype=dtype,
                        logits_fn=head_logits_fn,
                    )
                    if a_head_by_spec is not None and a_h_mb is not None:
                        a_head_by_spec[DEFAULT_HEAD_SPEC][:, c0 + i : c0 + j] = a_h_mb
                    for p_idx in range(n_probes):
                        (dx_fin,) = torch.autograd.grad(
                            h_fin, (h_last_req,), grad_outputs=g_fin[p_idx], retain_graph=(p_idx < n_probes - 1),
                        )
                        (G_cur[i:j, p_idx, :Si] if g_cur_cpu else G_cur[p_idx, i:j, :Si]).copy_(dx_fin)
                        del dx_fin
                    del h_last_req, h_fin, g_fin
                del h_last, W_head_dev, head_dW_dev
                if offload_head and torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # 3. Single reverse sweep over sched (A-1 .. 0)
                t_bwd_start = time.monotonic()
                c_vm_dev = c_vm.to(dev)
                c_vm_f = c_vm_dev.float()
                dom_of_row = torch.tensor(c_dom_ids, device=dev, dtype=torch.long)

                for app_idx in range(A - 1, -1, -1):
                    l_i, _pass_i = sched[app_idx]
                    remaining_bwd_visits[l_i] -= 1
                    prev_l = (sched[app_idx - 1][0] if app_idx - 1 >= 0 else None) if allow_next_pf else None
                    l_units = units_by_layer.get(l_i, [])
                    ls = str(l_i)

                    with (ple_ctx(arch, [l_i], c_ids, max_bytes=eff_max_host_ram) if ple_mode == "off" else contextlib.nullcontext()):
                        if is_uni_cuda:
                            release_unified_cuda_cache(dev)
                        lmod = prefetcher.build(l_i, prev_l)
                        if is_moe:
                            _set_experts(arch, lmod, "grouped_seq" if dev.type == "cuda" else "loop")
                        from fitq.budget.sens_fast import fused_experts_module, stage_clean_experts_on_gpu
                        ex_mod, has_fused_ex = fused_experts_module(arch, lmod, is_moe)
                        m_dead = dead.layer(f"layer {l_i}", ex_mod)
                        if m_dead is not None and fired is not None:   # scanned now: the layer's first visit in this run
                            fired[ls] = expert_fired.FiredAccum(*m_dead.shape, ex_mod.gate_up_proj.shape[2], dead=m_dead)
                        layer_offloaded = bool(
                            has_fused_ex and ex_mod is not None and (
                                bool(getattr(ex_mod, "_offload_experts", False))
                                or (dev.type == "cuda" and ex_mod.gate_up_proj.device.type == "cpu")
                            )
                        )
                        stream_ex_flag, stream_ex_reason = resolve_stream_expert_standins(
                            shared_expert_store_active=(shared_expert_store is not None),
                            huge_layer_vram=huge_layer_vram,
                            offload_experts_mode=str(eff_offload_experts),
                            layer_offloaded=layer_offloaded,
                            error_cls=FisherSensitivityError,
                        )
                        stream_ex_layer = bool(stream_ex_flag and has_fused_ex)
                        if stream_ex_layer and not run_stream_ex_standins and not logged_dynamic_stream and here_idx == 0:
                            print(format_stream_expert_standins_log(True, stream_ex_reason, layer_idx=l_i), flush=True)
                            logged_dynamic_stream = True
                        defer_ex_std = bool(shared_expert_store is None and huge_layer_vram and not stream_ex_layer)
                        if is_uni_cuda and has_fused_ex and not stream_ex_layer and not defer_ex_std:
                            release_unified_cuda_cache(dev)
                        spec_w_by_pid, params_by_uid, unit_by_uid = _build_layer_standin_deltas(
                            lmod, l_i, arch.layer_prefix(l_i), l_units, st, specs,
                            dev=dev, base_seed=seed, rot_in_max=rot_in_max,
                            shared_store=shared_expert_store,
                            standin_cache_cpu=standin_cache_cpu,
                            remaining_visits_after=remaining_bwd_visits[l_i],
                            max_cache_bytes=max_standin_cache_bytes,
                            sh_idx=here_idx,
                            sh_num=sh_here,
                            defer_unshared_experts=defer_ex_std,
                            stream_expert_standins=stream_ex_layer,
                        )
                        dense_mod_map, expert_units = _map_linear_modules_to_units(lmod, params_by_uid, unit_by_uid)
                        if hout_acc is not None:
                            hout_acc.begin_layer(l_i, lmod)
                        cnt_acc = e_dn_acc = e_gu_acc = w_dn_col_e = None
                        rtap = None
                        if has_fused_ex and ex_mod is not None:
                            has_routed_energy = True
                            cnt_acc = torch.zeros((n_experts, len(domains)), dtype=torch.int64, device=dev)
                            e_dn_acc = torch.zeros((n_experts, len(domains)), dtype=torch.float64, device=dev)
                            e_gu_acc = torch.zeros((n_experts, len(domains)), dtype=torch.float64, device=dev)
                        elif is_moe and ex_mod is not None:
                            rtap = RoutingTap(arch, lmod)

                        if hist_store is not None:
                            bwd_need, x_app_all = sorted({j for js in arch.history_refs(app_idx).values() for j in js}), None
                        elif act_spill is not None:
                            bwd_need, x_app_all = [], act_spill.pop(app_idx, dev, dtype)
                        else:
                            x_app_cpu = app_in_cpu[app_idx]
                            assert x_app_cpu is not None
                            bwd_need, x_app_all, app_in_cpu[app_idx] = [], x_app_cpu.to(dev, dtype), None

                        gu_uid = next((u_k for u_k, (_m, _pid, ek) in expert_units.items() if ek == "gate_up"), None)
                        dn_uid = next((u_k for u_k, (_m, _pid, ek) in expert_units.items() if ek == "down"), None)
                        ex_score_bufs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
                        buf_to_cpu = bool(has_fused_ex and ex_mod is not None and ex_mod.gate_up_proj.device.type == "cpu")

                        from fitq.budget.probe_replay import prepare_group

                        ex_chk = int(eff_offload_expert_chunk or 48)
                        with (
                            stage_clean_experts_on_gpu(ex_mod, dev, bwd_bs=bwd_bs, chunk_size=ex_chk)
                            if (has_fused_ex and ex_mod is not None) else contextlib.nullcontext(False)
                        ):
                            if has_fused_ex and ex_mod is not None:
                                inter_dim = int(ex_mod.down_proj.shape[-1])
                                if l_i in w_dn_col_cache:
                                    w_dn_col_e = w_dn_col_cache.pop(l_i) if remaining_bwd_visits[l_i] <= 0 else w_dn_col_cache[l_i]
                                else:
                                    w_dn_col_e = _compute_w_dn_col_energy(ex_mod.down_proj.data, inter_dim, dev, chunk_size=ex_chk)
                                    if remaining_bwd_visits[l_i] > 0:
                                        w_dn_col_cache[l_i] = w_dn_col_e
                            for i in range(0, Bc, bwd_bs):
                                j = min(Bc, i + bwd_bs)
                                bs_cur = j - i
                                Si = max(row_lens[c0 + i : c0 + j])
                                xb = (
                                    hist_store.pack_mb(arch, app_idx, bwd_need, i, j, Si, dtype)
                                    if hist_store is not None else x_app_all[i:j, :Si]
                                ).detach().requires_grad_(True)
                                vm_mb = c_vm_f[i:j, :Si]

                                cur_p_box = [0]
                                handles: list[Any] = []
                                dense_dot_gpu: dict[tuple[str, str], torch.Tensor] = {}
                                ex_cap: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                                ex_out_cap: list[torch.Tensor] = []
                                ex_out_live: list[torch.Tensor] = []
                                gate_in_live: list[tuple[torch.Tensor, torch.Tensor | None]] = []
                                g_ex_mb: list[torch.Tensor] = []
                                routed = []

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
                                                        elif dy.ndim == 4 and dy.shape[0] == bs_cur and dy.shape[1] == Si:
                                                            dy = dy * vm_mb.unsqueeze(-1).unsqueeze(-1)
                                                        dy_by_sp.append((sp, uid_k, dy))
                                            if out.requires_grad:
                                                def _bh(grad: torch.Tensor) -> None:
                                                    p_i = cur_p_box[0]
                                                    if p_i < 0:
                                                        return
                                                    gf = grad.detach().float()
                                                    for sp, uid_k, dy in dy_by_sp:
                                                        accum_dense_dot_gpu(dense_dot_gpu, sp, uid_k, p_i, n_probes, bs_cur, gf, dy)
                                                out.register_hook(_bh)
                                        return _fh
                                    handles.append(mod_l.register_forward_hook(_make_dense_hook(entries_l)))

                                if has_fused_ex and ex_mod is not None:
                                    def _ex_fh(_m, args, kwargs, out):
                                        xh, ti, tw = extract_experts_inputs(args, kwargs)
                                        if xh is not None and ti is not None and tw is not None:
                                            ex_cap.append((xh.detach(), ti.detach(), tw.detach()))
                                        if stein_cfg.enabled and torch.is_tensor(out):
                                            ex_out_cap.append(out.detach())
                                            if out.requires_grad:
                                                ex_out_live.append(out)
                                        if out.requires_grad:
                                            if getattr(_m, "independent_probe_tail", False):
                                                routed.append(out)
                                            out.register_hook(
                                                lambda g: g_ex_mb.append(g.detach()) if cur_p_box[0] >= 0 else None
                                            )
                                    handles.append(ex_mod.register_forward_hook(_ex_fh, with_kwargs=True))
                                    if stein_cfg.enabled and l_i in stein_cfg.sigma_by_layer:
                                        _gate_mod = resolve_router_module(lmod, arch)
                                        if _gate_mod is not None:
                                            def _gate_pre(_m, args):
                                                xg, eb = _extract_gate_hook_args(args)
                                                if xg is not None and xg.requires_grad:
                                                    gate_in_live.append((xg, eb.detach() if eb is not None else None))
                                            handles.append(_gate_mod.register_forward_pre_hook(_gate_pre))
                                if hout_acc is not None:
                                    handles.extend(hout_acc.attach_microbatch_hooks(
                                        cur_p_box, c_vm_dev[i:j, :Si], has_pad=not bool(c_vm[i:j, :Si].all().item()),
                                        layer_input=xb,
                                    ))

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
                                    next_group = 0
                                    G_mb = G_cur[i:j, :, :Si].to(dev).transpose(0, 1).contiguous() if g_cur_cpu else G_cur[:, i:j, :Si]
                                    delta_g_gate: torch.Tensor | None = None
                                    stein_mb_stats: dict[str, Any] | None = None
                                    if (
                                        stein_cfg.enabled and has_fused_ex and ex_mod is not None
                                        and ex_cap and ex_out_live and gate_in_live and g_ex_all is not None
                                        and l_i in stein_cfg.sigma_by_layer
                                    ):
                                        delta_g_gate, stein_mb_stats = compute_stein_microbatch_gate_grad(
                                            stein_cfg=stein_cfg, arch=arch, lmod=lmod, ex_mod=ex_mod, l_i=l_i,
                                            yb=yb, ex_out_live=ex_out_live[0], gate_in_entry=gate_in_live[0],
                                            G_mb=G_mb, g_ex_all=g_ex_all, xh=ex_cap[0][0], vm_mb=c_vm_dev[i:j, :Si],
                                            row_global_ids=c_gids[i:j], base_seed=seed,
                                            y_ex_out=(ex_out_cap[0] if ex_out_cap else None),
                                            cur_p_box=cur_p_box, dev=dev, prev_det=prev_det, prev_warn=prev_warn,
                                        )
                                    for p_idx in range(n_probes):
                                        if p_idx == next_group and len(routed) == 1 and n_probes - p_idx > 1:
                                            cur_p_box[0] = -1
                                            next_group += prepare_group(routed[0], yb, G_mb[p_idx:])
                                        cur_p_box[0] = p_idx
                                        g_ex_mb.clear()
                                        if delta_g_gate is not None:
                                            (dx,) = torch.autograd.grad(
                                                (yb, gate_in_live[0][0]), (xb,),
                                                grad_outputs=(G_mb[p_idx], delta_g_gate[p_idx]),
                                                retain_graph=(p_idx < n_probes - 1),
                                            )
                                        else:
                                            (dx,) = torch.autograd.grad(
                                                yb, (xb,), grad_outputs=G_mb[p_idx],
                                                retain_graph=(p_idx < n_probes - 1),
                                            )
                                        G_mb[p_idx].copy_(dx)
                                        if g_ex_all is not None and g_ex_mb:
                                            g_ex_all[p_idx].copy_(g_ex_mb[0].reshape(bs_cur, Si, -1))
                                        del dx
                                finally:
                                    routed.clear()
                                    ex_out_live.clear()
                                    gate_in_live.clear()
                                    if dev.type == "cuda":
                                        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
                                    for h in handles:
                                        h.remove()
                                del delta_g_gate
                                flush_dense_dot_gpu(dense_dot_gpu, a_unit_by_spec, c0 + i, c0 + j)
                                if rtap is not None:
                                    rtap.accumulate(route_counts, l_i, row_domains[c0 + i : c0 + j], n_experts, valid_mask=c_vm[i:j, :Si])

                                if stein_mb_stats and stein_diag_acc is not None and l_i in stein_cfg.sigma_by_layer:
                                    with torch.no_grad():
                                        vm_f_flat = c_vm_dev[i:j, :Si].reshape(-1).to(dtype=torch.bool)
                                        stein_mb_stats["sum_total_g_sq"] = float(
                                            G_mb.float().pow(2).sum(dim=-1).reshape(n_probes, bs_cur * Si)[:, vm_f_flat].sum(dtype=torch.float64).item()
                                        )
                                    stein_diag_acc.add(l_i, stein_cfg.sigma_by_layer[l_i], stein_mb_stats)

                                if not torch.isfinite(G_mb).all():
                                    raise FisherSensitivityError(f"non-finite backward gradient at layer {l_i} app {app_idx}")
                                if g_cur_cpu:
                                    G_cur[i:j, :, :Si].copy_(G_mb.transpose(0, 1).contiguous())
                                if Si < Sc:
                                    (G_cur[i:j, :, Si:] if g_cur_cpu else G_cur[:, i:j, Si:]).zero_()
                                del G_mb

                                # Buffer fused 3D MoE expert inputs/grads across micro-batches so _score_fused_experts_chunked
                                # sweeps CPU-offloaded experts ONCE per layer instead of Bc/bwd_bs times (8x less PCIe H2D!).
                                if has_fused_ex and ex_mod is not None and ex_cap and g_ex_all is not None:
                                    with torch.no_grad():
                                        xh, ti, tw = ex_cap[0]
                                        T_mb = int(ti.reshape(-1, ti.shape[-1]).shape[0])
                                        r_tok = (torch.arange(bs_cur, device=dev) + i).unsqueeze(1).expand(bs_cur, Si).reshape(-1)
                                        vm_tok = c_vm_dev[i:j, :Si].reshape(-1)
                                        dst_b = torch.device("cpu") if buf_to_cpu else dev
                                        ex_score_bufs.append((
                                            xh.reshape(-1, xh.shape[-1]).to(dst_b),
                                            ti.reshape(-1, ti.shape[-1]).to(dst_b),
                                            tw.reshape(-1, tw.shape[-1]).to(dst_b),
                                            g_ex_all.reshape(n_probes, T_mb, -1).to(dst_b),
                                            r_tok.to(dst_b),
                                            vm_tok.to(dst_b),
                                        ))
                                        del g_ex_all, r_tok, vm_tok
                                del xb, yb
                                # Backward holds 2 blobs/layer (clean + stand-in); require >= 4x + 1x fs_total so
                                # lagging peers + prepop never collide with /dev/shm usrquotas.
                                if shx_prepop is not None and app_idx > 0 and (i + bwd_bs) >= max(1, Bc // 2):
                                    prev_shx_l = sched[app_idx - 1][0]
                                    if prev_shx_l != l_i:
                                        shx_prepop.submit(prev_shx_l, min_fs_total_slots=4)

                            del x_app_all
                            x_app_all = None
                            if hist_store is not None:
                                hist_store.release_after_bwd(app_idx)
                            if hout_acc is not None:
                                hout_acc.end_layer(l_i)
                            if has_fused_ex and ex_mod is not None and ex_score_bufs:
                                from fitq.budget.sens_fast import pack_buffered_expert_captures, populate_deferred_expert_standins

                                with torch.no_grad():
                                    (
                                        x_sorted, wts_sorted, tok_sorted, exp_sorted, row_sorted,
                                        dom_sorted, vm_sorted, counts, offs, g_flat,
                                    ) = pack_buffered_expert_captures(
                                        ex_score_bufs, dom_of_row, n_experts, dev, materialize_x_sorted=False,
                                    )
                                    ex_score_bufs.clear()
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
                                    if defer_ex_std:
                                        populate_deferred_expert_standins(
                                            spec_w_by_pid, expert_units, params_by_uid, (gu_uid, dn_uid), specs,
                                            seed=seed, rot_in_max=rot_in_max, dev=dev,
                                            out_dev=(torch.device("cpu") if buf_to_cpu else None),
                                        )
                                    gu_wq = spec_w_by_pid[expert_units[gu_uid][1]] if gu_uid is not None else None
                                    dn_wq = spec_w_by_pid[expert_units[dn_uid][1]] if dn_uid is not None else None
                                    gu_sd = _unit_seed(gu_uid, seed) if (stream_ex_layer and gu_uid is not None and not gu_wq) else None
                                    dn_sd = _unit_seed(dn_uid, seed) if (stream_ex_layer and dn_uid is not None and not dn_wq) else None
                                    _score_fused_experts_chunked(
                                        ex_mod=ex_mod, x_sorted=x_sorted, wts_sorted=wts_sorted, tok_sorted=tok_sorted,
                                        exp_sorted=exp_sorted, row_sorted=row_sorted, dom_sorted=dom_sorted,
                                        vm_sorted=vm_sorted, counts=counts, offs=offs, g_flat=g_flat,
                                        W_gu_clean=W_gu_clean, W_dn_clean=W_dn_clean, specs=specs, ref_spec=ref_spec,
                                        gu_uid=gu_uid, dn_uid=dn_uid, gu_wq_by_sp=gu_wq, dn_wq_by_sp=dn_wq,
                                        n_experts=n_experts, n_probes=n_probes, bs_cur=Bc, domains=domains, ls=ls,
                                        B=B, c_slice=slice(c0, c1), eff_exp_accum=eff_exp_accum,
                                        a_unit_by_spec=a_unit_by_spec, exp_signed_coh=exp_signed_coh,
                                        exp_incoh_dom_acc=exp_incoh_dom_acc, cnt_acc=cnt_acc, e_dn_acc=e_dn_acc,
                                        e_gu_acc=e_gu_acc, w_dn_col_e=w_dn_col_e, a_shrink_by_uid=a_shrink_by_uid,
                                        chunk_size=ex_chk, x_flat_unindexed=True, gu_seed=gu_sd, dn_seed=dn_sd,
                                        rot_in_max=rot_in_max, fired_acc=(fired or {}).get(ls),
                                    )
                                    if gu_uid is not None and experts_are_gated:
                                        shrink_gated_uids.add(gu_uid)
                                    del x_sorted, wts_sorted, tok_sorted, exp_sorted, row_sorted, dom_sorted, vm_sorted
                                    del counts, offs, g_flat, W_gu_clean, W_dn_clean, gu_wq, dn_wq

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
                        W_gu_clean = W_dn_clean = gu_wq = dn_wq = None
                        mod_l = rtap = None
                        ex_cap = None
                        ex_score_bufs.clear()
                        release_layer_mod(arch, lmod)
                        del lmod, ex_mod, x_app_all, spec_w_by_pid, params_by_uid, unit_by_uid, dense_mod_map, expert_units
                        if (defer_ex_std or stream_ex_layer) and dev.type == "cuda" and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                chunk_ple_stack.close()
                del G_cur
                if shared_expert_store is not None:
                    shared_expert_store.evict_standin_blobs()
                    gc.collect()
                if dev.type == "cuda":
                    free_cuda_mem(dev, collect_gc=False)
                if ckpt_on:
                    _ckpt_extra = dict(hout_acc.ckpt_extra_for_chunk() or {}) if hout_acc is not None else {}
                    if a_shrink_by_uid:
                        _ckpt_extra["a_shrink_by_uid"] = {k: v.tolist() for k, v in a_shrink_by_uid.items()}
                    if shrink_gated_uids:
                        _ckpt_extra["shrink_gated_uids"] = sorted(shrink_gated_uids)
                    if fired is not None:   # with the scanned layers: a resume after the last chunk scans none
                        _ckpt_extra["fired"] = expert_fired.checkpoint(fired, dead)
                    _save_chunk_ckpt(
                        out_path, sh_idx=sh_idx, sh_num=sh_num, signature=ckpt_sig, done_rows=c1,
                        a_unit_by_spec=a_unit_by_spec, a_head_by_spec=a_head_by_spec,
                        route_counts=route_counts, routed_energy=routed_energy,
                        has_routed_energy=has_routed_energy, exp_signed_coh=exp_signed_coh,
                        exp_incoh_dom_acc=exp_incoh_dom_acc, exp_hits_dom_acc=exp_hits_dom_acc,
                        extra=(_ckpt_extra or None),
                    )
                if hout_acc is not None:
                    hout_acc.commit_chunk_after_ckpt()
                t_c1 = time.monotonic()
                if here_idx == 0:
                    print(
                        f"[fitq fisher_sens] {sh_lbl} chunk {done_chunks + chunk_idx + 1}/{total_chunks} "
                        f"(rows {c0}..{c1}/{B}, Sc={Sc}): fwd={t_fwd_end - t_c0:.1f}s "
                        f"head={t_bwd_start - t_fwd_end:.1f}s bwd={t_c1 - t_bwd_start:.1f}s "
                        f"elapsed={t_c1 - t_run0:.1f}s",
                        flush=True,
                    )
            if hout_acc is not None:
                hout_manifest_path = hout_acc.finalize()
            shard_ple_stack.close()
            del W_head, head_dW, standin_cache_cpu, w_dn_col_cache
        finally:
            if hout_acc is not None:
                hout_acc.cleanup_layer_on_error()
            chunk_ple_stack.close()
            shard_ple_stack.close()
            if shx_prepop is not None:
                shx_prepop.close()
            if act_spill is not None:
                act_spill.cleanup()
            if hist_store is not None:
                hist_store.cleanup()
            if prefetcher is not None:
                prefetcher.close()
            if own_pool is not None:
                own_pool.shutdown(wait=True)
            if arch is not None:
                del arch
            gc.collect()
            if dev.type == "cuda":
                free_cuda_mem(dev, collect_gc=False)
            restore_fp32_state(saved_fp32)
    elif emit_hout is not None:
        from fitq.budget.fisher_hout import finalize_empty_shard_hout
        hout_manifest_path = finalize_empty_shard_hout(
            emit_hout, sh_idx=sh_idx, sh_num=sh_num, n_probes=n_probes, seed=seed, ids_all=ids_all,
            text_dir=text_path, n_layers=n_layers, sums=hout_sums, width_map=hout_width_map,
            kl_mask_all=km_all, valid_mask_all=vm_all,
        )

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
    result_name = f"shard_{sh_idx}_of_{sh_num}.json" if sh_num > 1 else "sensitivity.json"
    expert_fired.finish(out_path / result_name, fired, dead, _say if sh_num == 1 else None)   # before the result
    if sh_num > 1:
        shard_doc: dict[str, Any] = {
            "format": FISHER_SHARD_SCHEMA,
            "schema": FISHER_SHARD_SCHEMA,
            "fitq_format": "2.0",
            "method": FISHER_METHOD,
            "model": str(model_path),
            "shard": int(sh_idx),
            "num_shards": int(sh_num),
            **shard_meta,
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
            **({"a_shrink": {uid: arr.tolist() for uid, arr in a_shrink_by_uid.items()}} if a_shrink_by_uid else {}),
            **({"shrink_gated_uids": sorted(shrink_gated_uids)} if shrink_gated_uids else {}),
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
            **({"damage_scale": ds_embed} if ds_embed is not None else {}),
            **({"router_jacobian": stein_cfg.metadata()} if stein_cfg.enabled else {}),
            **({"router_sigma_target_bpw": float(stein_cfg.target_bpw)} if (stein_cfg.enabled and stein_cfg.target_bpw is not None) else {}),
            **({"emit_hout_dir": str(Path(emit_hout).resolve())} if emit_hout is not None else {}),
        }
        sp_path = out_path / result_name
        atomic_write_json(sp_path, shard_doc, indent=2, sort_keys=True, trailing_newline=True)
        _remove_chunk_ckpt(out_path, sh_idx, sh_num)
        return {
            "path": str(sp_path), "document": shard_doc,
            **({"hout_path": str(emit_hout), "hout_manifest": str(hout_manifest_path)} if hout_manifest_path else {}),
        }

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
        a_shrink_by_uid=a_shrink_by_uid if a_shrink_by_uid else None,
        shrink_gated_uids=shrink_gated_uids if shrink_gated_uids else None,
        damage_scale=ds_embed,
    )
    if stein_cfg.enabled and stein_diag_acc is not None:
        stein_summary = stein_diag_acc.summarize(float(row_scored_tokens.sum()))
        if hasattr(stein_diag_acc, "inline_shadow_diag"):
            stein_summary["inline_shadow_diag"] = stein_diag_acc.inline_shadow_diag
        doc["router_jacobian"] = stein_cfg.metadata()
        if stein_cfg.target_bpw is not None:
            doc["router_sigma_target_bpw"] = float(stein_cfg.target_bpw)
        doc["router_stein_diagnostics"] = stein_summary
        if here_idx == 0:
            print(
                f"[fitq fisher_sens] stein_rademacher summary ({stein_cfg.sigma_source}, "
                f"boundary={stein_cfg.boundary_in}x{stein_cfg.boundary_out}): "
                f"mean_active={stein_summary['mean_active_frac']*100:.2f}% "
                f"pairs/tok={stein_summary['mean_active_pairs_per_valid_tok']:.3f} "
                f"pred_flip_kl(gated)={stein_summary['total_pred_flip_kl_gated_nats']:.6f} nats "
                f"(1x1={stein_summary['total_pred_flip_kl_1x1_gated_nats']:.6f})",
                flush=True,
            )
        diag_target = Path(stein_cfg.diag_out) if stein_cfg.diag_out else (out_path / "stein_diagnostics.json")
        atomic_write_json(diag_target, stein_summary, indent=2, sort_keys=True, trailing_newline=True)
    target_p = out_path / result_name
    atomic_write_json(target_p, doc, indent=2, sort_keys=True, trailing_newline=True)
    _remove_chunk_ckpt(out_path, sh_idx, sh_num)
    return {
        "path": str(target_p), "document": doc,
        **({"hout_path": str(emit_hout), "hout_manifest": str(hout_manifest_path)} if hout_manifest_path else {}),
    }


# ---------------------------------------------------------------------------------------------------- CLI
def parser() -> argparse.ArgumentParser:
    from fitq.budget.fisher_hout import add_fisher_hout_cli_args
    p = argparse.ArgumentParser(prog="python -m fitq.budget.fisher_sens", description=__doc__)
    p.add_argument("--model", default=None)
    p.add_argument("--text", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda", type=maths_device)
    p.add_argument("--gpus", default=None, help="Multi-GPU row sharding IDs (e.g. 0,1,2,3 or auto)")
    p.add_argument("--model-settings", default=None)
    p.add_argument("--format", default="2.0", choices=["2.0", "2.0-dev"])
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
    p.add_argument("--shards-here", type=int, default=None, metavar="K",
                   help="Shards that run on this machine and share its memory (default: all N; pass the same K on every machine)")
    p.add_argument("--merge", nargs="+", default=None, metavar="SHARD")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"])
    p.add_argument("--offload-expert-chunk", type=int, default=None)
    p.add_argument("--expert-source", default="auto", choices=["auto", "mmap", "copy"])
    p.add_argument("--max-host-ram", default=None)
    p.add_argument("--single-node", action="store_true")
    p.add_argument("--chunk-rows", default="auto", help="Override Fisher chunk rows (positive int or 'auto')")
    p.add_argument("--act-spill", default="auto", choices=["auto", "on", "off"], help="Activation disk spill policy")
    p.add_argument("--damage-scale", default=None,
                   help="Optional Pass 0.5 damage_scale.json path (calibrated empirical curves + allocated sigma_l)")
    from fitq.budget.router_stein import append_stein_cli_args
    append_stein_cli_args(p)
    add_fisher_hout_cli_args(p)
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
    from fitq.budget.fisher_hout import configure_multigpu_hout
    from fitq.convert.runtime.subprocess_orch import parse_gpus, run_parallel_shard_merge

    max_host_ram_b = _parse_max_host_ram_arg(a.max_host_ram)
    explicit_cr, explicit_sp = _parse_chunk_rows_opt(a.chunk_rows, error_cls=FisherSensitivityError), _parse_act_spill_opt(a.act_spill, error_cls=FisherSensitivityError)
    gpus = parse_gpus(a.gpus, error_cls=FisherSensitivityError)
    if len(gpus) <= 1:
        dev = "cuda:0" if gpus else a.device
        res = run_fisher_sensitivity(
            a.model, a.text, a.out, device=dev, model_settings=a.model_settings, max_rows=a.max_rows,
            max_tokens=a.max_tokens, n_probes=a.probes, ref_spec=a.ref_spec, multi_specs=a.multi_specs,
            within_layer_mode=a.within_layer_mode, expert_accum_mode=a.expert_accum, eb_k0=a.eb_k0, seed=a.seed,
            offload_experts=a.offload_experts, offload_expert_chunk=a.offload_expert_chunk,
            expert_source=a.expert_source, max_host_ram_bytes=max_host_ram_b, single_node=a.single_node,
            domain_weighting="session", emit_hout=a.emit_hout, hout_sums=a.hout_sums, hout_width_map=a.hout_width_map,
            scratch_dir=a.scratch_dir, act_spill_dir=a.act_spill_dir, hout_carry_dir=a.hout_carry_dir, chunk_rows=a.chunk_rows, act_spill=a.act_spill,
            router_jacobian_mode=a.router_jacobian_mode, router_sigma_json=a.router_sigma_json,
            router_target_bpw=a.router_target_bpw, router_core_bpw=a.router_core_bpw,
            router_calib_rows=a.router_calib_rows, router_noise_mode=a.router_noise_mode,
            router_stein_min_z=a.router_stein_min_z, router_stein_max_z=a.router_stein_max_z,
            router_boundary_in=a.router_boundary_in, router_boundary_out=a.router_boundary_out,
            router_boundary_norm=a.router_boundary_norm, router_stein_diag_out=a.router_stein_diag_out,
            damage_scale=a.damage_scale,
        )
        print(f"[fitq fisher_sens] saved {res['path']} ({res['document']['rows']} rows, P={a.probes})", flush=True)
        return 0

    out_p, n_g = Path(a.out), len(gpus)
    base_av = [
        "--model", str(a.model), "--text", str(a.text), "--device", "cuda:0",
        "--max-rows", str(a.max_rows), "--max-tokens", str(a.max_tokens), "--probes", str(a.probes),
        "--ref-spec", str(a.ref_spec), "--within-layer-mode", str(a.within_layer_mode),
        "--expert-accum", str(a.expert_accum), "--eb-k0", str(a.eb_k0), "--seed", str(a.seed),
    ]
    for flag, val in (
        ("--model-settings", a.model_settings), ("--offload-expert-chunk", a.offload_expert_chunk),
        ("--max-host-ram", max_host_ram_b), ("--scratch-dir", a.scratch_dir),
        ("--act-spill-dir", a.act_spill_dir), ("--hout-carry-dir", a.hout_carry_dir),
        ("--chunk-rows", explicit_cr), ("--act-spill", None if explicit_sp is None else ("on" if explicit_sp else "off")),
    ):
        if val is not None:
            base_av += [flag, str(val)]
    if a.multi_specs:
        base_av += ["--multi-specs", *a.multi_specs]
    if a.offload_experts != "auto":
        base_av += ["--offload-experts", str(a.offload_experts)]
    if a.expert_source != "auto":
        base_av += ["--expert-source", str(a.expert_source)]
    if a.single_node:
        base_av.append("--single-node")
    from fitq.budget.router_stein import stein_argv_from_args
    base_av += stein_argv_from_args(a)
    if a.damage_scale is not None:
        base_av += ["--damage-scale", str(a.damage_scale)]

    shards, shard_dirs = [], []
    for idx_g, gid in enumerate(gpus):
        sdir = out_p / f"shard_{idx_g}"
        shard_dirs.append(str(sdir))
        shards.append({
            "gpu": gid, "out": str(sdir), "shard": f"{idx_g}/{n_g}",
            "argv": [*base_av, "--out", str(sdir), "--shard", f"{idx_g}/{n_g}"],
        })
    merge_argv = ["--merge", *shard_dirs, "--out", str(out_p)]
    configure_multigpu_hout(a, shards, merge_argv)
    stage = {
        "name": "sensitivity", "module": "fitq.budget.fisher_sens",
        "multi_gpu": {"mode": "shard_merge", "gpus": list(gpus), "shards": shards, "merge_argv": merge_argv},
    }
    return int(run_parallel_shard_merge(stage, error_cls=FisherSensitivityError))


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.merge:
            res = merge_fisher_shards(a.merge, a.out)
            expert_fired.merge(a.merge, _say)
            doc = res["document"]
            if a.emit_hout:
                from fitq.budget.fisher_hout import merge_fisher_hout_shards
                hres = merge_fisher_hout_shards(a.merge, a.emit_hout, prune_shards=bool(getattr(a, "prune_hout_shards", False)))
                print(f"[fitq fisher_sens] merged fused H_out -> {hres['path']}", flush=True)
            print(f"[fitq fisher_sens] merged {len(a.merge)} shards ({doc['rows']} rows, P={doc['probes']}) -> {res['path']}", flush=True)
            return 0
        if not a.model or not a.text:
            raise FisherSensitivityError("--model and --text are required unless --merge is given")
        if a.gpus and not a.shard:
            if a.shards_here is not None:
                raise FisherSensitivityError("--shards-here needs --shard I/N")
            return _run_multigpu_cli(a)
        max_host_ram_b = _parse_max_host_ram_arg(a.max_host_ram)
        res = run_fisher_sensitivity(
            a.model, a.text, a.out, device=a.device, model_settings=a.model_settings, max_rows=a.max_rows,
            max_tokens=a.max_tokens, n_probes=a.probes, ref_spec=a.ref_spec, multi_specs=a.multi_specs,
            within_layer_mode=a.within_layer_mode, expert_accum_mode=a.expert_accum, eb_k0=a.eb_k0, seed=a.seed,
            shard=a.shard, shards_here=a.shards_here, offload_experts=a.offload_experts, offload_expert_chunk=a.offload_expert_chunk,
            expert_source=a.expert_source, max_host_ram_bytes=max_host_ram_b, single_node=a.single_node,
            domain_weighting="session", emit_hout=a.emit_hout, hout_sums=a.hout_sums, hout_width_map=a.hout_width_map,
            scratch_dir=a.scratch_dir, act_spill_dir=a.act_spill_dir, hout_carry_dir=a.hout_carry_dir, chunk_rows=a.chunk_rows, act_spill=a.act_spill,
            router_jacobian_mode=a.router_jacobian_mode, router_sigma_json=a.router_sigma_json,
            router_target_bpw=a.router_target_bpw, router_core_bpw=a.router_core_bpw,
            router_calib_rows=a.router_calib_rows, router_noise_mode=a.router_noise_mode,
            router_stein_min_z=a.router_stein_min_z, router_stein_max_z=a.router_stein_max_z,
            router_boundary_in=a.router_boundary_in, router_boundary_out=a.router_boundary_out,
            router_boundary_norm=a.router_boundary_norm, router_stein_diag_out=a.router_stein_diag_out,
            damage_scale=a.damage_scale,
        )
        doc = res["document"]
        print(f"[fitq fisher_sens] saved {res['path']} ({doc['rows']} rows, P={doc['probes']}, ref={doc['ref_spec']})", flush=True)
        return 0
    except Exception as e:
        print(f"fitq fisher_sens: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main
    run_stage_main(main)
