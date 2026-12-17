# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Stratified multi-domain per-unit sensitivity sweep for ``fitq quantize --quality max``.

Runs in FP32 with TF32 on CUDA, streaming one layer at a time with floor-cancelling 2-point low+high
Gaussian-clipped rotated stand-ins under smooth FP32 activations (``2pt-fp32``),
role-separated anchor streams (``experts_down``, ``experts_gate_up``,
``attn``, ``mlp``), direct boundary end-to-end KL (``{0, 1, L-1}``), batched 3D MoE stand-ins, adaptive MoE
routing coverage, per-expert routed perturbation energy, multi-GPU sharding (``--shard I/N`` +
``--clean-cache``), and deterministic merging (``--merge``).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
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
    PROBE_PAIRS_20,
    PROBE_SPECS,
    PROBE_SPECS_20,
    ROLE_GROUPS_2PT,
    SENSITIVITY_MODES,
    SHARD_FORMAT,
    TRUNK_PROBE_BITS,
    _AdaptiveRoutingStopper,
    _DTYPE_BY_STR,
    _OverlayHist,
    _ReadOnlyCleanStore,
    _TensorSpillStore,
    _assemble_sensitivity_doc_2pt,
    _assign_shard_work,
    _average_ranks,
    _clean_cache_sig,
    _combine_domain_curves,
    _curve_from_2pt,
    _curve_from_probe,
    _default_ple_cache_bytes,
    _default_stream_ram_cap_bytes,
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
    _resolve_sens_max_rows,
    _rht_signs_batched,
    _role_group_of_unit,
    _rotated_standin,
    _rotated_standin_2d,
    _shm_dir_bytes,
    _rotated_standin_3d,
    _rotated_standin_clipped,
    _rotated_standin_detail,
    _rotated_standin_multi_detail,
    _routing_tail_under_hits_median,
    _routing_usage_weights_by_layer,
    _row_scored_token_counts,
    _select_anchor_layers,
    _sens_kl_mask_tiers,
    _serialize_probe_state,
    _sorted_width_keys,
    _spearman_rank_corr,
    _sublayer_of_uid,
    _weighted_domain_mean,
    _write_clean_bin,
    _write_raw_tensor_bin,
    _write_sensitivity_json,
    HEAD_STANDIN_CALIB_20,
    accumulate_route_counts,
    calibrate_head_curve_point,
    enumerate_layer_stream_items,
    low_probe_width_for_unit,
    merge_clean_shards,
    merge_shards,
    parse_row_slice,
    patch_curve_with_measured_lowbit,
    plan_stream_waves,
    probe_points_for,
    pwrite_raw_tensor_rows,
    resolve_stream_wave_size,
    select_probe_pair_for_budget,
    standin_spec_for_width,
    width_mse_map,
    width_order_for,
)
from fitq.budget.probe_math import _rotated_standin_3d_multi
from fitq.budget.rules import WIDTH_MSE, WIDTH_ORDER, preset_role_ratio
from fitq.budget.sens_expert_src import (
    _expert_mode,
    _expert_saved_for_tensor,
    _expert_stat,
    _qcache_copy_into,
    _qcache_put,
    _sens_expert_source_mode,
    start_expert_source_session as _start_expert_source_session,
)
from fitq.budget.sens_fast import (
    AsyncCleanWriter,
    AsyncLayerBuildPrefetcher,
    release_layer_mod as _release_layer_mod,
)
from fitq.convert.a8 import quantize_activation_a8_orig_basis  # noqa: F401
from fitq.budget.sens_clean import (
    ADAPTIVE_ROUTE_BATCH_ROWS,
    DEFAULT_KL_CHUNK_TOKENS,
    DEFAULT_MAX_ROWS,
    DEFAULT_MAX_TOKENS,
    _ATTN_ATTRS,
    _AttnMemo,
    _MLP_ATTRS,
    _UNCACHEABLE,
    _accumulate_routed_energy_chunk,
    _attn_out_nbytes,
    _attn_out_to_dev,
    _clone_attn_out,
    _compute_history_last_use,
    _finalize_clean_routes_and_cache_impl,
    _free_mem,
    _group_rows_by_domain,
    _is_auto_route_rows,
    _load_calib_tokens_stratified_plan,
    _match_unit_params,
    _parse_shard,
    _qcache_reserve_gib,
    _resolve_route_rows,
    _restore_params,
    _run_adaptive_routing_batches_impl,
    _run_extra_routing_pass_impl,
    _save_params,
    _stream_kl_batched,
    _unit_seed,
    auto_route_rows,
    auto_route_rows_ceiling,
)
from fitq.convert.runner import (
    LayerPrefetcher as _LayerPrefetcher,
    RoutingTap,
    apply_expert_gate as _apply_expert_gate,
    arch_has_ple_cache as _arch_has_ple_cache,
    arch_schedule_info,
    available_host_ram_bytes as _available_host_ram_bytes,
    check_cold_expert_coverage as _check_cold_expert_coverage,
    extract_experts_inputs as _extract_experts_inputs,
    free_cuda_mem as _runner_free_cuda_mem,
    looped_vram_reserve_gib as _looped_vram_reserve_gib,
    parse_byte_size as _parse_byte_size,
    ple_ctx as _runner_ple_ctx,
    proportional_vram_reserve_gib as _proportional_vram_reserve_gib,
    resolve_sens_stream_ram_cap_bytes as _resolve_sens_stream_ram_cap_bytes,
    resolve_unit_params,
    run_app as _run_app,
    same_device as _same_device,
    vram_budget_bytes as _vram_budget_bytes,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.ux import guard_fitq_shm_cache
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
HEAD_T6_VS_PLAIN6_RATIO = preset_role_ratio("6", "head")
HEAD_FQ6_VS_PLAIN6_RATIO = preset_role_ratio("6", "head", preset="codes_fitq20.json")


_DEFAULT_ROTATED_STANDIN_DETAIL = _rotated_standin_detail


def _standin_pair_enabled() -> bool:
    return _rotated_standin_detail is _DEFAULT_ROTATED_STANDIN_DETAIL


# ---------------------------------------------------------------------------------------------------- main sweep
@torch.no_grad()
def run_auto_sensitivity(
    model_dir: Path | str, text_dir: Path | str, out_dir: Path | str, *,
    device: str = "cuda", model_settings: str | None = None,
    max_rows: int = DEFAULT_MAX_ROWS, max_tokens: int | str = DEFAULT_MAX_TOKENS,
    route_rows: int | str | None = "auto", seed: int = 0, shard: str | None = None,
    clean_cache_dir: Path | str | None = None, clean_only: bool = False,
    clean_shard: str | None = None, route_only_slice: str | None = None,
    clean_merge: int | None = None, stream_wave_size: int | str = "auto",
    offload_experts: str = "auto", offload_expert_chunk: int | None = None,
    expert_source: str = "auto", max_host_ram_bytes: int | None = None,
    sensitivity_mode: str = DEFAULT_SENSITIVITY_MODE, probe_pair: str | None = None,
    rot_in_sharded_max: int | None = 128, tp_safe: int = 1,
    fitq_fmt: str = "1.0", starts: int | None = None,
) -> dict:
    """Run deterministic FP32+TF32 multi-domain sensitivity sweep and write ``sensitivity.json`` (or shard)."""
    from fitq.format.hadamard import DEFAULT_ROT_IN_MAX_20, tp_safe_block, validate_rot_in_sharded_max, validate_tp_safe
    eff_rot_in_sharded_max = validate_rot_in_sharded_max(rot_in_sharded_max)
    eff_tp_safe = validate_tp_safe(int(tp_safe))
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
    if fitq_fmt not in ("1.0", "2.0-dev"):
        raise AutoSensitivityError(f"--format must be '1.0' or '2.0-dev', got {fitq_fmt!r}")
    starts = 1 if starts is None else int(starts)
    if starts not in (1, 2, 4):
        raise AutoSensitivityError(f"--starts must be 1, 2, or 4, got {starts!r}")
    if starts != 1 and fitq_fmt != "2.0-dev":
        raise AutoSensitivityError(f"--starts {starts} requires --format 2.0-dev (FITQ 1.0 uses starts=1)")
    is_20 = fitq_fmt == "2.0-dev"
    if probe_pair is None:
        probe_pair = "fq2_fq4" if is_20 else DEFAULT_PROBE_PAIR
    w_mse = width_mse_map(fitq_fmt)
    if sensitivity_mode not in SENSITIVITY_MODES:
        raise AutoSensitivityError(f"sensitivity_mode must be one of {SENSITIVITY_MODES}, got {sensitivity_mode!r}")
    valid_pairs = PROBE_PAIRS_20 if is_20 else PROBE_PAIRS
    if probe_pair not in valid_pairs:
        raise AutoSensitivityError(f"--probe-pair must be one of {tuple(valid_pairs)} for format {fitq_fmt!r}, got {probe_pair!r}")
    probe_tags: tuple[str, ...] = ("lo", "hi")
    group_names: tuple[str, ...] = ROLE_GROUPS_2PT
    sub_order: tuple[str, ...] = ("experts_down", "experts_gate_up", "mlp", "attn")
    model_path, text_path, out_path = Path(model_dir), Path(text_dir), Path(out_dir)
    shard_idx, num_shards = _parse_shard(shard)

    info = (
        automap.inspect_model(model_path, model_settings=model_settings, fmt=fitq_fmt)
        if is_20
        else automap.inspect_model(model_path, model_settings=model_settings)
    )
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
    row_kl_weights = _row_scored_token_counts(B, S, kl_mask=kl_mask, valid_mask=valid_mask)
    row_active_weights = (
        [max(1, int(valid_mask[r].bool().sum().item())) for r in range(B)] if valid_mask is not None else [max(1, S)] * B
    )

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    _qcache_reserve_gib(dev)
    _parse_standin_expert_batch_env()
    dtype = torch.float32
    from fitq.convert.runtime.compat import restore_fp32_state, set_tf32_fp32
    prev_fp32_state = set_tf32_fp32() if dev.type == "cuda" else None

    from fitq.convert.arch import load_arch
    arch = own_read_pool = prefetcher = clean_writer = spill_dir = hist_dir = hist_store = clean_reader = origin_hist = None
    _expert_src_cleanup = None
    _shm_cm = guard_fitq_shm_cache(cache_path, kind="clean", reap=(shard is None and clean_shard is None and route_only_slice is None))
    _shm_cm.__enter__()
    try:
        arch = load_arch(str(model_path), str(dev), dtype, settings=model_settings,
                         offload_experts=offload_experts, offload_expert_chunk=offload_expert_chunk,
                         expert_source=expert_source)
        arch.expert_taps_alloc = False
        _exp_mode, _on_layer_build, _expert_src_cleanup = _start_expert_source_session(arch, dev)
        if getattr(arch, "ck", None) is not None and hasattr(arch.ck, "drop_read_cache"):
            arch.ck.drop_read_cache = True
        if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
            own_read_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sens-ck-read")
            arch.read_pool = own_read_pool
        sched_info = arch_schedule_info(arch, n_layers=n_layers)
        sched, is_looped, has_history, apps_of = sched_info.sched, sched_info.is_looped, sched_info.has_history, sched_info.apps_of
        avail_host_ram = _available_host_ram_bytes(max_host_ram_bytes=max_host_ram_bytes)
        raw_cache_cap = (
            min(32 << 30, max(1 << 30, int(max(0, avail_host_ram) * 0.20) // max(1, num_shards)))
            if is_looped else 0
        )
        _base_prefetcher = _LayerPrefetcher(
            arch, dev=dev, raw_cache_cap_bytes=raw_cache_cap,
            priority_layers={l for l, apps in apps_of.items() if len(apps) > 1},
            vram_reserve_gib=(
                _looped_vram_reserve_gib(dev)
                if is_looped
                else _proportional_vram_reserve_gib(dev, max_gib=18.0, frac=0.35)
            ),
        )
        prefetcher = AsyncLayerBuildPrefetcher(
            _base_prefetcher, arch, dev, is_looped=is_looped, on_build=_on_layer_build,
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
        has_ple_cache = _arch_has_ple_cache(arch)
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
            extra_per_shard_ram += 3 << 30
        est_shm = ((len(sched) + 1) * B * S * int(getattr(arch, "D", 0) or 0) * 4) if write_clean_cache else 0
        shm_cache_b = _shm_dir_bytes(cache_path, fallback_bytes=est_shm)
        stream_ram_cap_bytes = _resolve_sens_stream_ram_cap_bytes(
            avail_host_ram, eff_ram_shards, extra_per_shard_bytes=extra_per_shard_ram,
            shm_cache_bytes=shm_cache_b, default_cap_fn=_default_stream_ram_cap_bytes,
            raw_env_cap=os.environ.get("FITQ_SENS_STREAM_RAM_CAP_BYTES"),
            max_host_ram_bytes=max_host_ram_bytes, error_cls=AutoSensitivityError,
        )

        def _ple_ctx(layers_seq, *tok_ids_list: torch.Tensor):
            return _runner_ple_ctx(arch, layers_seq, *(tok_ids_list if tok_ids_list else (ids,)), max_bytes=ple_cache_cap)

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
            keep_on_dev: bool = False,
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
                        out_chunks.append(yb_out.detach() if keep_on_dev else yb_out.detach().cpu())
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
            if not return_output:
                return None
            return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)

        def _compute_last_use(n_steps: int) -> dict[int, int]:
            return _compute_history_last_use(arch, n_steps, has_history)

        def _run_extra_routing_pass(ex_ids: torch.Tensor, ex_domains: list[str], ex_vm: torch.Tensor | None = None) -> None:
            _run_extra_routing_pass_impl(
                arch, prefetcher, sched, has_history=has_history, need_clean_routes=need_clean_routes,
                stream_ram_cap_bytes=stream_ram_cap_bytes, row_bs=row_bs, dev=dev,
                ple_ctx_fn=_ple_ctx, run_layer_fn=_run_layer_batched,
                ex_ids=ex_ids, ex_domains=ex_domains, ex_vm=ex_vm,
            )

        def _run_adaptive_routing_batches() -> int:
            nonlocal eff_route_rows
            eff_route_rows = _run_adaptive_routing_batches_impl(
                is_adaptive_route=is_adaptive_route, need_clean_routes=need_clean_routes,
                n_experts=n_experts, route_counts=route_counts,
                adapt_extra_ids=adapt_extra_ids, adapt_extra_domains=adapt_extra_domains,
                adapt_extra_vm=adapt_extra_vm, eff_route_rows=eff_route_rows,
                run_extra_fn=_run_extra_routing_pass, batch_rows=ADAPTIVE_ROUTE_BATCH_ROWS,
            )
            return eff_route_rows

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
        direct_layers = {l for l in (0, 1, n_layers - 1) if 0 <= l < n_layers}
        by_layer: dict[int, list[automap.AllocUnit]] = {}
        for u in units:
            by_layer.setdefault(u.layer, []).append(u)
        my_layers, my_anchor_layers, my_direct_uids, head_shard = _assign_shard_work(
            n_layers, units, anchor_layers, direct_layers, shard_idx, num_shards,
            schedule=sched, return_head_shard=True,
        )
        my_layers_set = set(my_layers)

        probes = {pt: _empty_probe_state(domains, group_names) for pt in probe_tags}

        spill_dir, hist_dir = out_path / f".sens_spill_s{shard_idx}", out_path / f".sens_hist_s{shard_idx}"
        hist_ram_cap_bytes = max(256 << 20, min(2 << 30, stream_ram_cap_bytes // 2) if stream_ram_cap_bytes < (4 << 30) else stream_ram_cap_bytes // 2)
        q_cache_cap_bytes = max(256 << 20, min(16 << 30, stream_ram_cap_bytes // 2))
        stream_vram_res_gib = _proportional_vram_reserve_gib(dev, max_gib=10.0, frac=0.25) if dev.type == "cuda" else 0.0
        _raw_svram = os.environ.get("FITQ_SENS_STREAM_VRAM_CAP_BYTES")
        if dev.type != "cuda" or not torch.cuda.is_available():
            stream_vram_cap_bytes = 0
        elif _raw_svram is not None and _raw_svram.strip() != "":
            try:
                stream_vram_cap_bytes = int(_raw_svram.strip())
            except ValueError as e:
                raise AutoSensitivityError(f"invalid FITQ_SENS_STREAM_VRAM_CAP_BYTES={_raw_svram!r}") from e
            if stream_vram_cap_bytes < 0:
                raise AutoSensitivityError(f"FITQ_SENS_STREAM_VRAM_CAP_BYTES must be >= 0, got {stream_vram_cap_bytes}")
        else:
            stream_vram_cap_bytes = _vram_budget_bytes(dev, reserve_gib=stream_vram_res_gib) // 2
        streams = _TensorSpillStore(
            spill_dir, stream_ram_cap_bytes, prefix="s",
            vram_dev=(dev if stream_vram_cap_bytes > 0 else None),
            vram_cap_bytes=stream_vram_cap_bytes,
            vram_reserve_gib=(stream_vram_res_gib if stream_vram_cap_bytes > 0 else None),
        )
        stream_slot_bytes_ref = [0]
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
                f"({pct:.0f}%, vram={streams.vram_count}, spill={streams.disk_count}{sfx}{stat_sfx}, {now - t_sweep0:.0f}s)",
                file=sys.stderr, flush=True,
            )

        def _qcache_key(pid: int, pt: str) -> int:
            return (pid << 1) | (1 if pt == "hi" else 0)

        def _unit_rot_in_max(W: torch.Tensor, u: automap.AllocUnit) -> int | None:
            if W.ndim < 2:
                return None
            if not getattr(u, "is_col_sharded", False):
                return DEFAULT_ROT_IN_MAX_20 if (fitq_fmt == "2.0-dev" and eff_rot_in_sharded_max is not None) else None
            if eff_tp_safe <= 1 and eff_rot_in_sharded_max is None:
                return None
            return tp_safe_block(int(W.shape[-1]), tp_div=eff_tp_safe, max_block=eff_rot_in_sharded_max)

        def _standin_param(W: torch.Tensor, u: automap.AllocUnit, u_seed: int, idx_p: int, pt: str):
            rim = _unit_rot_in_max(W, u)
            if _expert_saved_for_tensor(W) is not None:
                if pt == "legacy":
                    qm_e, cs_e = None, None
                else:
                    _sn_e, qm_e, cs_e = _probe_spec_for_unit(u.role, pt, probe_pair, fmt=fitq_fmt)
                eff_qm = float(qm_e) if qm_e is not None else float((1 << (int(TRUNK_PROBE_BITS) - 1)) - 1)
                _expert_stat("standin_" + ("inplace" if _expert_mode() == "force" else "inplace_auto"))
                return _rotated_standin_3d_multi(
                    W, [(eff_qm, cs_e)], seed=u_seed + idx_p * 17, rot_out=True, rot_in_max=rim, compute_dev=dev,
                    inplace=(True if _expert_mode() == "force" else "auto"),
                )[0]
            if pt == "legacy":
                return _rotated_standin_detail(W, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17, rot_out=True, rot_in_max=rim, compute_dev=dev)
            _sname, qmax, clip_sigma = _probe_spec_for_unit(u.role, pt, probe_pair, fmt=fitq_fmt)
            return _rotated_standin_detail(
                W, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17, rot_out=True, rot_in_max=rim, compute_dev=dev,
                qmax=qmax, clip_sigma=clip_sigma,
            )

        def _standin_param_pair(W: torch.Tensor, u: automap.AllocUnit, u_seed: int, idx_p: int):
            rim = _unit_rot_in_max(W, u)
            _, qm_lo, cs_lo = _probe_spec_for_unit(u.role, "lo", probe_pair, fmt=fitq_fmt)
            _, qm_hi, cs_hi = _probe_spec_for_unit(u.role, "hi", probe_pair, fmt=fitq_fmt)
            return _rotated_standin_multi_detail(
                W, [(qm_lo, cs_lo), (qm_hi, cs_hi)], seed=u_seed + idx_p * 17, rot_out=True, rot_in_max=rim, compute_dev=dev,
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
                    if q_cache is not None and _expert_saved_for_tensor(p.data) is not None:
                        if _qcache_copy_into(q_cache, qkey, p.data):
                            _expert_stat("qcache_copy_into")
                            continue
                    elif q_cache is not None and (cached_q := q_cache.get(qkey, p.device)) is not None:
                        p.data.copy_(cached_q)
                        del cached_q
                        continue
                    q_w, _e, _n, _pe = _standin_param(p.data, u, u_seed, idx_p, pt)
                    if q_w is not p.data:
                        p.data.copy_(q_w)
                    if store_in_qcache and q_cache is not None:
                        _qcache_put(q_cache, qkey, q_w)
                    del q_w

        def _probe_layer(
            layer_mod, l: int, l_apps: list[int], hist_map: Any, y0_by_app: dict[int, torch.Tensor],
            attn_memo: _AttnMemo | None, *, need_iso: bool, need_direct_here: list[automap.AllocUnit],
            need_anchor_here: bool, emit_stream: Callable,
            wave_filter: dict[str, dict[str, Any]] | None = None,
        ) -> None:
            """Unified per-layer unit/submap/whole-layer perturbation engine (2-pt FP32, non-looped & looped)."""
            layer_units, layer_pfx = by_layer.get(l, []), arch.layer_prefix(l)
            grp_fn = lambda u: _role_group_of_unit(u.uid, u.role)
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
            if streams.vram_bytes > 0 and _vram_budget_bytes(dev, reserve_gib=stream_vram_res_gib) == 0:
                streams.evict_vram_to_cpu()
                _free_mem(dev)
            q_res_gib = _qcache_reserve_gib(dev)
            q_cache = (_TensorSpillStore(spill_dir / f"qcache_l{l}", q_cache_cap_bytes, prefix="q",
                                         vram_dev=dev, vram_cap_bytes=_vram_budget_bytes(dev, reserve_gib=q_res_gib),
                                         vram_reserve_gib=q_res_gib)
                       if ((any_whole and (units_needed or any_submap)) or (len(active_pts) > 1 and bool(units_needed))) else None)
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
                    want_re_pt = pt == "hi"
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
                            if pt == "hi" and (u.uid, idx_p, pid) in hi_stats and q_cache is not None:
                                cached_hi = q_cache.get(_qcache_key(pid, "hi"), p.device)
                            else:
                                cached_hi = None
                            if cached_hi is not None:
                                err_sq, norm_sq, per_exp_err = hi_stats[(u.uid, idx_p, pid)]
                                p.data.copy_(cached_hi)
                                if is_last_keep:
                                    already_q_pids.add(pid)
                                del cached_hi
                            elif (
                                pt == "lo" and ("hi" in active_pts) and _standin_pair_enabled()
                                and q_cache is not None and q_cache.can_fit_in_mem_or_vram(p.data)
                                and not (_expert_mode() == "force" and _expert_saved_for_tensor(p.data) is not None)
                            ):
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
                                if q_w is not p.data:
                                    p.data.copy_(q_w)
                                if q_cache is not None and not is_last_keep and pt_need_whole:
                                    _qcache_put(q_cache, _qcache_key(pid, pt), q_w)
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
                                keep_on_dev=(want_out_app and streams.can_keep_on_vram(stream_slot_bytes_ref[0])),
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
                            def_mse = w_mse["fq2p5" if is_20 else "2.5"] if pt == "lo" else w_mse["fq5" if is_20 else "t5"]
                            frob_mse = (tot_err_sq / tot_norm_sq) if tot_norm_sq > 0.0 else def_mse
                            for d, r_idxs in dom_rows.items():
                                ps["unit_iso_sq_by_domain"][d][u.uid] = [_weighted_domain_mean(iso_sq_per_row, r_idxs, row_active_weights), frob_mse]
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
                                        keep_on_dev=streams.can_keep_on_vram(stream_slot_bytes_ref[0]),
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
                                        keep_on_dev=(want_out_l and streams.can_keep_on_vram(stream_slot_bytes_ref[0])),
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
                                ps["layer_iso_sq_by_domain"][d][l] = _weighted_domain_mean(layer_iso_sq_per_row, r_idxs, row_active_weights)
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

        clean_writer = AsyncCleanWriter(_write_clean_step) if (write_clean_cache and cache_path is not None) else None

        def _submit_clean_step(key: str, filename: str, t_cpu: torch.Tensor) -> None:
            if clean_writer is not None:
                clean_writer.submit(key, filename, t_cpu, clean_entries_written)
            else:
                clean_entries_written[key] = _write_clean_step(filename, t_cpu)

        def _free_mem_step() -> None:
            if dev.type == "cuda" and torch.cuda.is_available():
                try:
                    from fitq.convert.runtime.compat import mem_get_info as _step_mem_info
                    free_v, tot_v = _step_mem_info(dev)
                    if tot_v > 0 and free_v >= int(tot_v * 0.25):
                        return
                except Exception:
                    pass
            _free_mem(dev)

        def _finalize_clean_routes_and_cache(final_hist_map: Any) -> tuple[torch.Tensor | None, dict | None]:
            nonlocal route_counts, eff_route_rows
            if clean_writer is not None:
                clean_writer.drain(clean_entries_written)
            h_fn, early_ret, route_counts, eff_route_rows = _finalize_clean_routes_and_cache_impl(
                final_hist_map, clean_reader=clean_reader, clean_shard=clean_shard, cache_path=cache_path,
                write_clean_cache=write_clean_cache, clean_only=clean_only, clean_sig=clean_sig,
                clean_entries_written=clean_entries_written, cs_idx=cs_idx, cs_num=cs_num,
                cs_r0=cs_r0, cs_r1=cs_r1, cs_e0=cs_e0, cs_e1=cs_e1, B=B, B_full=B_full,
                is_moe=is_moe, n_experts=n_experts, n_layers=n_layers,
                is_adaptive_route=is_adaptive_route, adapt_pool_rows=adapt_pool_rows,
                route_ceiling=route_ceiling, domains=domains, shard_idx=shard_idx,
                need_clean_routes=need_clean_routes, route_counts=route_counts, eff_route_rows=eff_route_rows,
                prefetcher=prefetcher, dev=dev, write_clean_step_fn=_write_clean_step,
                final_norm_fn=_final_norm_from_hist, run_adaptive_fn=_run_adaptive_routing_batches,
            )
            return h_fn, early_ret

        W_head_dev: torch.Tensor | None = None
        head_u = None
        keep_head_on_dev = False

        def _ensure_head_dev() -> torch.Tensor:
            nonlocal W_head_dev, head_u, keep_head_on_dev
            if W_head_dev is None:
                W_head_dev = arch.head_weight().detach().to(dev, dtype)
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
                    d_kl = _weighted_domain_mean(kl_rows, r_idxs, row_kl_weights)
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
                _submit_clean_step("0", "h000.bin", h_embed_cpu)

        origin_hist_dir = out_path / f".sens_orig_s{shard_idx}"
        origin_hist: _TensorSpillStore | None = None
        last_use = _compute_last_use(len(sched) + 1)
        origin_layers = sorted(my_anchor_layers | {u.layer for u in units if u.uid in my_direct_uids})
        total_planned_streams = 0 if clean_only else sum(
            len(enumerate_layer_stream_items(
                l, by_layer.get(l, []), is_anchor=(l in my_anchor_layers),
                my_direct_uids=my_direct_uids, sub_order=sub_order,
            )) * len(probe_tags)
            for l in origin_layers
        )
        sample_slot = clean_reader.get_full(0) if clean_reader is not None else h_embed_cpu
        slot_bytes = max(1, int(sample_slot.numel()) * int(sample_slot.element_size())) if sample_slot is not None else 1
        stream_slot_bytes_ref[0] = slot_bytes
        del sample_slot
        est_live_slots = (
            max(2, max((sum(1 for k_i in range(a_i + 2) if last_use.get(k_i, -1) > a_i) + 1) for a_i in range(len(sched))) if sched else 2)
            if has_history else 1
        )
        eff_shards = cs_num if clean_shard else num_shards
        W_wave = resolve_stream_wave_size(
            stream_wave_size, stream_ram_cap_bytes=stream_ram_cap_bytes * eff_shards, slot_bytes=slot_bytes,
            est_live_slots_per_stream=est_live_slots, total_streams=total_planned_streams,
            has_history=has_history, num_shards=eff_shards, stream_vram_cap_bytes=stream_vram_cap_bytes,
        )
        waves, _ = (([], 0) if clean_only else plan_stream_waves(
            origin_layers, by_layer, my_anchor_layers=my_anchor_layers, my_direct_uids=my_direct_uids,
            probe_tags=probe_tags, sub_order=sub_order, wave_size=W_wave,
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
                        for st_item in wave_streams:
                            slot_id = st_item[3]
                            cur_h = streams.get_full(slot_id, drop_cache=True)
                            keep_gpu = streams.can_keep_on_vram(slot_bytes, replace_key=slot_id)
                            nxt_h = _run_layer_batched(
                                layer_mod, l, {l: cur_h}, l, record_routes=False, keep_on_dev=keep_gpu,
                            )
                            del cur_h
                            streams.put(slot_id, nxt_h, overwrite_file=True, copy_vram=False)
                            del nxt_h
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
                        _release_layer_mod(arch, layer_mod)
                        del layer_mod
                        attn_memo = None  # _AttnMemo holds the layer's attn/MLP modules; release it with the layer
                    _free_mem_step()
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
                        _probe_layer(layer_mod, l, [l], {l: h_cur_run}, {l: h_out_cpu}, attn_memo,
                                     need_iso=True, need_direct_here=[], need_anchor_here=False,
                                     emit_stream=lambda *_a, **_k: None)
                        _release_layer_mod(arch, layer_mod)
                        del h_cur_run, h_cur_cpu, h_out_cpu, layer_mod
                        attn_memo = None  # _AttnMemo holds the layer's attn/MLP modules; release it with the layer
                    _free_mem_step()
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
                        h_out_cpu = _run_layer_batched(layer_mod, l, {l: h_cur_run}, l, record_routes=need_clean_routes,
                                                       attn_memo=attn_memo, attn_mode="record" if attn_memo is not None else "off")
                        if write_clean_cache and cache_path is not None:
                            _submit_clean_step(str(l + 1), f"h{l + 1:03d}.bin", h_out_cpu)
                        if h_extra_cpu is not None and extra_route_ids is not None:
                            h_extra_cpu = _run_layer_batched(layer_mod, l, {l: h_extra_cpu}, l, record_routes=True,
                                                             tok_ids=extra_route_ids, tok_domains=extra_route_domains,
                                                             tok_valid_mask=extra_route_vm)
                        for st_item in fused_streams:
                            slot_id = st_item[3]
                            cur_h = streams.get_full(slot_id, drop_cache=True)
                            keep_gpu = streams.can_keep_on_vram(slot_bytes, replace_key=slot_id)
                            nxt_h = _run_layer_batched(
                                layer_mod, l, {l: cur_h}, l, record_routes=False, keep_on_dev=keep_gpu,
                            )
                            del cur_h
                            streams.put(slot_id, nxt_h, overwrite_file=True, copy_vram=False)
                            del nxt_h
                        if want_probe:
                            _probe_layer(layer_mod, l, [l], {l: h_cur_run}, {l: h_out_cpu}, attn_memo,
                                         need_iso=need_iso, need_direct_here=need_direct_here,
                                         need_anchor_here=need_anchor_here, emit_stream=_emit_fused, wave_filter=wf_l)
                        _release_layer_mod(arch, layer_mod)
                        del h_cur_run, layer_mod
                        attn_memo = None  # _AttnMemo holds the layer's attn/MLP modules; release it with the layer
                        h_cur_cpu = h_out_cpu
                        del h_out_cpu
                    _free_mem_step()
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
                        y_clean = _run_layer_batched(layer_mod, l, hist_store, app_idx, record_routes=need_clean_routes)
                        hist_store.put(app_idx + 1, y_clean)
                        if write_clean_cache and cache_path is not None:
                            _submit_clean_step(str(app_idx + 1), f"h{app_idx + 1:03d}.bin", y_clean)
                        _release_layer_mod(arch, layer_mod)
                        del y_clean, layer_mod
                    _free_mem_step()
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
                    _probe_layer(layer_mod, l, l_apps, hist_store, y0_by_app, attn_memo,
                                 need_iso=True, need_direct_here=[], need_anchor_here=False,
                                 emit_stream=lambda *_a, **_k: None)
                    del layer_mod, y0_by_app
                    attn_memo = None  # _AttnMemo holds the layer's attn/MLP modules; release it with the layer
                _free_mem(dev)
                _maybe_log_progress("iso_layer", pos_i + 1, len(standalone_iso_layers))

            _stream_slice = lambda slot, r0, r1: streams.get_slice(slot, r0, r1, drop_cache=True)  # noqa: E731
            grp_fn_l = lambda u: _role_group_of_unit(u.uid, u.role)
            for w_idx, w_spec in enumerate(waves):
                wave_streams_l: list[dict[str, Any]] = []

                def _emit_looped(kind, key, tensor, *, pt="hi", l, start_app, unit=None, sublayer=None, also_submap=None):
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
                        _probe_layer(layer_mod, l, l_apps, hist_store, y0_by_app, attn_memo,
                                     need_iso=do_iso, need_direct_here=need_direct_here,
                                     need_anchor_here=(l in my_anchor_layers), emit_stream=_emit_looped,
                                     wave_filter=w_spec[l])
                        del layer_mod, y0_by_app
                        attn_memo = None  # _AttnMemo holds the layer's attn/MLP modules; release it with the layer
                    _free_mem(dev)
                    _maybe_log_progress(f"wave {w_idx + 1}/{len(waves)} probe", pos_v + 1, len(w_layers), f"streams={len(wave_streams_l)}")

                if wave_streams_l:
                    def _adv(st_s: dict[str, Any], lm2, l2: int, app2: int) -> None:
                        ov_h = _OverlayHist(hist_store, st_s["overrides"], _stream_slice)
                        keep_gpu = streams.can_keep_on_vram(slot_bytes)
                        nxt_h = _run_layer_batched(
                            lm2, l2, ov_h, app2, record_routes=False, keep_on_dev=keep_gpu,
                        )
                        st_s["overrides"][app2 + 1] = streams.alloc_slot(nxt_h, copy_vram=False)
                        del nxt_h

                    min_start = min(int(s["start_app"]) for s in wave_streams_l)
                    active_apps = [a2 for a2 in range(min_start + 1, len(sched)) if any(int(s["start_app"]) < a2 for s in wave_streams_l)]
                    for pos_a, app2 in enumerate(active_apps):
                        l2 = sched[app2][0]
                        nxt_l2 = sched[active_apps[pos_a + 1]][0] if pos_a + 1 < len(active_apps) else None
                        active = [s for s in wave_streams_l if int(s["start_app"]) < app2]
                        with _ple_ctx([l2]):
                            lm2, lpfx2 = prefetcher.build(l2, nxt_l2), arch.layer_prefix(l2)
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
            head_specs: list[tuple[int, int, float | None, float | None]] = [(6, 0, None, None), (8, 101, None, None)]
            if is_20:
                _, fq4_qm, fq4_cs = standin_spec_for_width("fq4", fmt="2.0-dev")
                head_specs.append((TRUNK_PROBE_BITS, 202, fq4_qm, fq4_cs))
            if dev.type != "cuda" or _vram_budget_bytes(dev, reserve_gib=3.0) >= (len(head_specs) + 1) * head_bytes:
                W_qs = [
                    _rotated_standin_detail(
                        W_head_dev, bits=b_h, seed=h_seed + off_h, rot_out=False, chunk_rows=8192,
                        qmax=qm_h, clip_sigma=cs_h,
                    )[0]
                    for b_h, off_h, qm_h, cs_h in head_specs
                ]
                kl_list = _stream_kl_batched(
                    arch, h_final_norm_cpu, W_head_dev, W_qs, dev, dtype, mode="head", head_u=head_u,
                    kl_mask=kl_mask, valid_mask=valid_mask,
                )
                del W_qs
            else:
                kl_list = []
                for b_h, off_h, qm_h, cs_h in head_specs:
                    W_q = _rotated_standin_detail(
                        W_head_dev, bits=b_h, seed=h_seed + off_h, rot_out=False, chunk_rows=8192,
                        qmax=qm_h, clip_sigma=cs_h,
                    )[0]
                    kl_list.append(_stream_kl_batched(
                        arch, h_final_norm_cpu, W_head_dev, [W_q], dev, dtype, mode="head", head_u=head_u,
                        kl_mask=kl_mask, valid_mask=valid_mask,
                    )[0])
                    del W_q
                    _free_mem(dev)
            kl6_rows, kl8_rows = kl_list[0], kl_list[1]
            kl4_rows = kl_list[2] if is_20 else None
            head_ratio = HEAD_FQ6_VS_PLAIN6_RATIO if is_20 else HEAD_T6_VS_PLAIN6_RATIO
            for d, r_idxs in dom_rows.items():
                kl_p8_raw = _weighted_domain_mean(kl8_rows, r_idxs, row_kl_weights)
                kl_p6_raw = _weighted_domain_mean(kl6_rows, r_idxs, row_kl_weights)
                kl_fq4_raw = _weighted_domain_mean(kl4_rows, r_idxs, row_kl_weights) if kl4_rows is not None else None
                head_curve_by_domain[d] = calibrate_head_curve_point(
                    kl_p6_raw, kl_p8_raw, head_ratio=head_ratio, fmt=("2.0-dev" if is_20 else "1.0"),
                    kl_fq4=kl_fq4_raw,
                )
        stream_stats = {
            "wave_size": int(W_wave), "num_waves": len(waves),
            "peak_live_slots": int(streams.peak_live_slots), "peak_live_bytes": int(streams.peak_live_bytes),
        }
        del W_head_dev, h_final_norm_cpu
    finally:
        if clean_writer is not None:
            clean_writer.close()
        if prefetcher is not None:
            prefetcher.close()
        if _expert_src_cleanup is not None:
            _expert_src_cleanup()
        if hist_store is not None:
            hist_store.close()
        if origin_hist is not None:
            origin_hist.close()
        if clean_reader is not None and clean_reader is not hist_store:
            clean_reader.close()
        for d_rm in (spill_dir, hist_dir, out_path / f".sens_orig_s{shard_idx}"):
            if d_rm is not None and d_rm.exists():
                shutil.rmtree(d_rm, ignore_errors=True)
        if getattr(arch, "ck", None) is not None and hasattr(arch.ck, "drop_page_cache"):
            arch.ck.drop_page_cache()
        if own_read_pool is not None:
            own_read_pool.shutdown(wait=True)
            if arch is not None:
                arch.read_pool = None
        del arch
        if dev.type == "cuda" and prev_fp32_state is not None:
            restore_fp32_state(prev_fp32_state)
        _free_mem(dev, force=True)
        _shm_cm.__exit__(None, None, None)

    if shard_idx == 0 and route_counts:
        _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)
    units_meta = [{"uid": u.uid, "layer": int(u.layer), "role": str(u.role)} for u in units]
    out_path.mkdir(parents=True, exist_ok=True)
    has_routed_energy = any(bool(routed_energy[sec][d]) for sec in ("gate_up", "down") for d in domains)

    if num_shards > 1:
        shard_doc: dict[str, Any] = {
            "format": SHARD_FORMAT, "model": str(model_path), "shard": int(shard_idx), "num_shards": int(num_shards),
            **({"fitq_format": fitq_fmt, "starts": int(starts)} if is_20 else {}),
            "sensitivity_mode": sensitivity_mode, "rows": int(B), "route_rows": int(eff_route_rows), "seq_len": int(S),
            "seed": int(seed), "n_layers": int(n_layers), "domains": domains, "layer_regimes": regimes,
            "units_meta": units_meta, "head_curve_by_domain": head_curve_by_domain,
            "route_counts": route_counts or None, "expert_errors": expert_errors or None,
            "routed_energy": routed_energy if has_routed_energy else None,
            "kl_mask_sha256": _kl_mask_sha256(kl_mask) if kl_mask is not None else None,
            "kl_mask_summary": kl_mask_summary,
            "probe_pair": probe_pair,
            "probes": {pt: _serialize_probe_state(probes[pt]) for pt in probe_tags},
        }
        res_out = _write_sensitivity_json(out_path, shard_doc, f"shard_{shard_idx}_of_{num_shards}.json")
        res_out["stream_stats"] = stream_stats
        return res_out

    res_out = _write_sensitivity_json(out_path, _assemble_sensitivity_doc_2pt(
        model_path=str(model_path), rows=B, seq_len=S, seed=seed, n_layers=n_layers, domains=domains,
        units_meta=units_meta, probes=probes, probe_pair=probe_pair, layer_regimes=regimes,
        head_curve_by_domain=head_curve_by_domain, route_counts=route_counts or None,
        expert_errors=expert_errors or None, route_rows=eff_route_rows,
        routed_energy=routed_energy if has_routed_energy else None,
        kl_mask_summary=kl_mask_summary,
        fitq_fmt=fitq_fmt, starts=starts,
    ))
    res_out["stream_stats"] = stream_stats
    return res_out


@torch.no_grad()
def verify_lowbit_dense_units(
    model_dir: Path | str,
    text_dir: Path | str,
    sens_dir: Path | str,
    targets: list[tuple[str, str]],
    *,
    device: str = "cuda",
    model_settings: str | None = None,
    max_rows: int | None = None,
    max_tokens: int | str | None = None,
    seed: int | None = None,
    clean_cache_dir: Path | str | None = None,
    offload_experts: str = "auto",
    offload_expert_chunk: int | None = None,
    expert_source: str = "auto",
    rot_in_sharded_max: int | None = 128,
    tp_safe: int = 1,
    fitq_fmt: str | None = None,
    verify_out: Path | str | None = None,
) -> dict[str, Any]:
    """Directly measure real end-to-end KL at proposed low widths (< low_probe_bits) for flagged dense units
    and patch ``sensitivity.json`` atomically so nonlinear SwiGLU/attention cliffs are caught before conversion.
    """
    from fitq.convert.arch import load_arch
    from fitq.convert.runtime.compat import restore_fp32_state, set_tf32_fp32
    from fitq.format.hadamard import DEFAULT_ROT_IN_MAX_20, tp_safe_block, validate_rot_in_sharded_max, validate_tp_safe

    sp = Path(sens_dir)
    sens_path = sp if sp.is_file() else (sp / "sensitivity.json")
    if not sens_path.is_file():
        raise AutoSensitivityError(f"verify_lowbit_dense_units: sensitivity file not found at {sens_path}")
    doc = json.loads(sens_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("units"), dict):
        raise AutoSensitivityError(f"verify_lowbit_dense_units: invalid sensitivity document {sens_path}")
    if not targets:
        return {"path": str(sens_path), "verified": {}, "document": doc}

    eff_fmt = str(fitq_fmt or doc.get("fitq_format") or "1.0")
    eff_rows = int(max_rows if max_rows is not None else doc.get("rows", DEFAULT_MAX_ROWS))
    eff_tokens = max_tokens if max_tokens is not None else int(doc.get("seq_len", DEFAULT_MAX_TOKENS))
    eff_seed = int(seed if seed is not None else doc.get("seed", 0))
    eff_rot_in_sharded_max = validate_rot_in_sharded_max(rot_in_sharded_max)
    eff_tp_safe = validate_tp_safe(int(tp_safe))

    model_path, text_path = Path(model_dir), Path(text_dir)
    info = (
        automap.inspect_model(model_path, model_settings=model_settings, fmt=eff_fmt)
        if eff_fmt == "2.0-dev"
        else automap.inspect_model(model_path, model_settings=model_settings)
    )
    units_by_uid: dict[str, automap.AllocUnit] = {u.uid: u for u in info["units"]}
    n_layers, st = int(info["n_layers"]), info.get("settings")

    resolved_targets: list[tuple[automap.AllocUnit, str, str, float, float]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for uid, w_key in targets:
        if (uid, w_key) in seen_pairs:
            continue
        seen_pairs.add((uid, w_key))
        u = units_by_uid.get(uid)
        if u is None:
            raise AutoSensitivityError(f"verify_lowbit_dense_units: unknown unit {uid!r} for model {model_path}")
        sname, qm, cs = standin_spec_for_width(w_key, fmt=eff_fmt)
        resolved_targets.append((u, str(w_key), sname, float(qm), float(cs)))
    by_target_layer: dict[int, list[tuple[automap.AllocUnit, str, str, float, float]]] = {}
    for item in resolved_targets:
        by_target_layer.setdefault(int(item[0].layer), []).append(item)

    ids, row_domains, _kl_i, _ex_i, _ex_d, _ex_idx, kl_mask, _km_src, valid_mask, _ex_vm = _load_calib_tokens_stratified_plan(
        text_path, max_rows=eff_rows, max_tokens=eff_tokens, route_rows=None,
        model_dir=model_path, return_kl_mask=True, return_valid_mask=True,
    )
    B, S = int(ids.shape[0]), int(ids.shape[1])
    dom_rows = _group_rows_by_domain(row_domains)
    domains = sorted(dom_rows.keys())
    row_kl_weights = _row_scored_token_counts(B, S, kl_mask=kl_mask, valid_mask=valid_mask)

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float32
    prev_fp32_state = set_tf32_fp32() if dev.type == "cuda" else None

    arch = prefetcher = clean_reader = own_read_pool = None
    verified_out: dict[str, dict[str, Any]] = {}
    try:
        arch = load_arch(str(model_path), str(dev), dtype, settings=model_settings,
                         offload_experts=offload_experts, offload_expert_chunk=offload_expert_chunk,
                         expert_source=expert_source)
        arch.expert_taps_alloc = False
        if getattr(arch, "ck", None) is not None and hasattr(arch.ck, "drop_read_cache"):
            arch.ck.drop_read_cache = True
        if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
            own_read_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vlow-ck-read")
            arch.read_pool = own_read_pool
        sched_info = arch_schedule_info(arch, n_layers=n_layers)
        sched, is_looped, has_history, apps_of = sched_info.sched, sched_info.is_looped, sched_info.has_history, sched_info.apps_of
        prefetcher = _LayerPrefetcher(
            arch, dev=dev, raw_cache_cap_bytes=0,
            vram_reserve_gib=_proportional_vram_reserve_gib(dev, max_gib=18.0, frac=0.35),
        )
        tok_target = (16384 if (fb := _vram_budget_bytes(dev, reserve_gib=4.0)) >= (32 << 30) else (8192 if fb >= (16 << 30) else 4096)) if dev.type == "cuda" else 4096
        row_bs = max(1, min(B, tok_target // max(1, S)))

        if clean_cache_dir is not None and (Path(clean_cache_dir) / "clean_meta.json").is_file():
            try:
                clean_sig = _clean_cache_sig(
                    model_path, ids, domains, n_layers, sched, dtype, bool(info["is_moe"]), int(info.get("n_experts") or 0),
                    route_rows=eff_rows, sensitivity_mode=str(doc.get("sensitivity_mode") or DEFAULT_SENSITIVITY_MODE),
                    seed=eff_seed, kl_mask=kl_mask, valid_mask=valid_mask,
                )
                clean_reader = _ReadOnlyCleanStore(Path(clean_cache_dir), clean_sig)
            except Exception:
                clean_reader = None

        def _ple_ctx_v(layers_seq):
            return _runner_ple_ctx(arch, layers_seq, ids, max_bytes=None)

        def _unit_rot_in_max_v(W: torch.Tensor, u: automap.AllocUnit) -> int | None:
            if W.ndim < 2:
                return None
            if not getattr(u, "is_col_sharded", False):
                return DEFAULT_ROT_IN_MAX_20 if (eff_fmt == "2.0-dev" and eff_rot_in_sharded_max is not None) else None
            if eff_tp_safe <= 1 and eff_rot_in_sharded_max is None:
                return None
            return tp_safe_block(int(W.shape[-1]), tp_div=eff_tp_safe, max_block=eff_rot_in_sharded_max)

        def _run_l(layer_mod, l: int, h_in: torch.Tensor, app_idx: int) -> torch.Tensor:
            chunks = []
            for r0 in range(0, B, row_bs):
                r1 = min(B, r0 + row_bs)
                xb = h_in[r0:r1].to(dev, dtype)
                yb = _run_app(arch, layer_mod, l, xb, ids[r0:r1], app_idx, is_looped)
                chunks.append((arch.history_out(yb) if has_history else yb).detach().cpu())
                del xb, yb
            return torch.cat(chunks, dim=0)

        def _final_norm_v(h_end: torch.Tensor) -> torch.Tensor:
            return torch.cat([arch.final(h_end[r0:min(B, r0 + row_bs)].to(dev, dtype)).detach().cpu()
                              for r0 in range(0, B, row_bs)], dim=0)

        min_l = min(by_target_layer.keys())
        active_streams: list[tuple[automap.AllocUnit, str, torch.Tensor]] = []
        if not is_looped and not has_history:
            if clean_reader is not None:
                h_final_norm_cpu = _final_norm_v(clean_reader.get_full(n_layers))
                start_l = min_l
                h_cur_cpu = None
            else:
                h_cur_cpu = torch.cat([arch.embed(ids[r0:min(B, r0 + row_bs)]).detach().cpu()
                                       for r0 in range(0, B, row_bs)], dim=0)
                start_l = 0
                h_final_norm_cpu = None
            for l in range(start_l, n_layers):
                nxt_l = l + 1 if l + 1 < n_layers else None
                with _ple_ctx_v([l]):
                    layer_mod = prefetcher.build(l, nxt_l)
                    if clean_reader is None:
                        assert h_cur_cpu is not None
                        h_in_l = h_cur_cpu
                        h_out_l = _run_l(layer_mod, l, h_in_l, l)
                    else:
                        h_in_l = clean_reader.get_full(l) if l in by_target_layer else None
                        h_out_l = None
                    active_streams = [(u_s, w_s, _run_l(layer_mod, l, hs, l)) for (u_s, w_s, hs) in active_streams]
                    if l in by_target_layer:
                        assert h_in_l is not None
                        lpfx = arch.layer_prefix(l)
                        for u_t, w_t, _sn, qm, cs in by_target_layer[l]:
                            params = _match_unit_params(layer_mod, l, lpfx, u_t, st=st)
                            saved = _save_params(params, dev)
                            u_seed = _unit_seed(u_t.uid, eff_seed)
                            for idx_p, p in enumerate(params):
                                rim = _unit_rot_in_max_v(p.data, u_t)
                                q_w, _e, _n, _pe = _rotated_standin_detail(
                                    p.data, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17,
                                    rot_out=True, rot_in_max=rim, compute_dev=dev, qmax=qm, clip_sigma=cs,
                                )
                                p.data.copy_(q_w)
                                del q_w
                            y_q = _run_l(layer_mod, l, h_in_l, l)
                            active_streams.append((u_t, w_t, y_q))
                            _restore_params(params, saved, dev)
                            del saved
                    if clean_reader is None:
                        h_cur_cpu = h_out_l
                    del layer_mod, h_in_l, h_out_l
                _free_mem(dev)
            if h_final_norm_cpu is None:
                assert h_cur_cpu is not None
                h_final_norm_cpu = _final_norm_v(h_cur_cpu)
                del h_cur_cpu
        else:
            # Looped / history fallback: compute clean activations per app, then propagate target unit streams
            h_embed_v = torch.cat([(arch.history_out(eb) if has_history else eb).detach().cpu()
                                   for r0 in range(0, B, row_bs) for eb in (arch.embed(ids[r0:min(B, r0 + row_bs)]),)], dim=0)
            clean_hist: dict[int, torch.Tensor] = {0: h_embed_v}
            for app_idx, (l, _p) in enumerate(sched):
                with _ple_ctx_v([l]):
                    lm = prefetcher.build(l, sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None)
                    chunks = []
                    for r0 in range(0, B, row_bs):
                        r1 = min(B, r0 + row_bs)
                        if has_history:
                            need = sorted({j for js in arch.history_refs(app_idx).values() for j in js})
                            xb = arch.history_pack(app_idx, {j: clean_hist[j][r0:r1].to(dev, dtype) for j in need})
                        else:
                            xb = clean_hist[app_idx][r0:r1].to(dev, dtype)
                        yb = _run_app(arch, lm, l, xb, ids[r0:r1], app_idx, is_looped)
                        chunks.append((arch.history_out(yb) if has_history else yb).detach().cpu())
                        del xb, yb
                    clean_hist[app_idx + 1] = torch.cat(chunks, dim=0)
                    del lm
                _free_mem(dev)
            h_final_norm_cpu = _final_norm_v(clean_hist[len(sched)])
            for u_t, w_t, _sn, qm, cs in resolved_targets:
                ov = dict(clean_hist)
                first_app = apps_of.get(u_t.layer, [u_t.layer])[0]
                for app_idx in range(first_app, len(sched)):
                    l2 = sched[app_idx][0]
                    with _ple_ctx_v([l2]):
                        lm = prefetcher.build(l2, None)
                        saved = params = None
                        if l2 == u_t.layer:
                            lpfx = arch.layer_prefix(l2)
                            params = _match_unit_params(lm, l2, lpfx, u_t, st=st)
                            saved = _save_params(params, dev)
                            u_seed = _unit_seed(u_t.uid, eff_seed)
                            for idx_p, p in enumerate(params):
                                rim = _unit_rot_in_max_v(p.data, u_t)
                                q_w, _e, _n, _pe = _rotated_standin_detail(
                                    p.data, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17,
                                    rot_out=True, rot_in_max=rim, compute_dev=dev, qmax=qm, clip_sigma=cs,
                                )
                                p.data.copy_(q_w)
                                del q_w
                        chunks = []
                        for r0 in range(0, B, row_bs):
                            r1 = min(B, r0 + row_bs)
                            if has_history:
                                need = sorted({j for js in arch.history_refs(app_idx).values() for j in js})
                                xb = arch.history_pack(app_idx, {j: ov[j][r0:r1].to(dev, dtype) for j in need})
                            else:
                                xb = ov[app_idx][r0:r1].to(dev, dtype)
                            yb = _run_app(arch, lm, l2, xb, ids[r0:r1], app_idx, is_looped)
                            chunks.append((arch.history_out(yb) if has_history else yb).detach().cpu())
                            del xb, yb
                        ov[app_idx + 1] = torch.cat(chunks, dim=0)
                        if saved is not None and params is not None:
                            _restore_params(params, saved, dev)
                        del lm, saved
                    _free_mem(dev)
                active_streams.append((u_t, w_t, ov[len(sched)]))

        W_head_dev = arch.head_weight().detach().to(dev, dtype)
        end_norms = [_final_norm_v(hs) for (_u, _w, hs) in active_streams]
        kl_batches = _stream_kl_batched(
            arch, h_final_norm_cpu, W_head_dev, end_norms, dev, dtype,
            mode="hidden", kl_mask=kl_mask, valid_mask=valid_mask,
        )
        del W_head_dev, end_norms, h_final_norm_cpu

        probe_points = doc.get("probe_points") if isinstance(doc.get("probe_points"), dict) else None
        probe_pair = doc.get("probe_pair") if isinstance(doc.get("probe_pair"), str) else None
        dom_units = doc.get("domain_units") if isinstance(doc.get("domain_units"), dict) else None
        all_uids = list(doc["units"].keys())
        lv_sec = doc.setdefault("lowbit_verified_units", {})

        shard_results: list[dict[str, Any]] = []
        for (u_t, w_t, _hs), kl_rows in zip(active_streams, kl_batches):
            d_kls: dict[str, float] = {}
            for d, r_idxs in dom_rows.items():
                d_val = _weighted_domain_mean(kl_rows, r_idxs, row_kl_weights)
                if not math.isfinite(d_val) or d_val < 0.0:
                    raise AutoSensitivityError(f"non-finite low-bit verification KL on {u_t.uid}@{w_t} ({d}): {d_val!r}")
                d_kls[d] = max(0.0, float(d_val))
            if verify_out is not None:
                shard_results.append({
                    "uid": u_t.uid, "width": w_t, "role": str(u_t.role),
                    "per_domain": {d: round(v, 10) for d, v in sorted(d_kls.items())},
                })
                continue
            lp_w, _ = low_probe_width_for_unit(u_t.role, probe_points, probe_pair=probe_pair, fmt=eff_fmt)
            old_curve = doc["units"].get(u_t.uid) or {}
            old_pred = float(old_curve.get(w_t, 0.0))
            if dom_units is not None and len(domains) > 1:
                for d in domains:
                    if isinstance(dom_units.get(d), dict) and u_t.uid in dom_units[d]:
                        dom_units[d][u_t.uid] = patch_curve_with_measured_lowbit(
                            dom_units[d][u_t.uid], w_t, d_kls[d], lp_w, fmt=eff_fmt,
                        )
                recomb = _combine_domain_curves(dom_units, all_uids)
                if u_t.uid in recomb:
                    doc["units"][u_t.uid] = recomb[u_t.uid]
            else:
                meas_mean = sum(d_kls.values()) / float(max(1, len(d_kls)))
                doc["units"][u_t.uid] = patch_curve_with_measured_lowbit(
                    old_curve, w_t, meas_mean, lp_w, fmt=eff_fmt,
                )
            new_kl = float(doc["units"][u_t.uid][w_t])
            rec = {
                "width": w_t,
                "low_probe_width": lp_w,
                "predicted_kl": round(old_pred, 10),
                "measured_kl": round(new_kl, 10),
                "ratio": round(new_kl / max(old_pred, 1e-12), 4),
                "per_domain": {d: round(v, 10) for d, v in sorted(d_kls.items())},
            }
            lv_sec.setdefault(u_t.uid, {})[w_t] = rec
            verified_out.setdefault(u_t.uid, {})[w_t] = rec
        if verify_out is not None:
            vp = Path(verify_out)
            atomic_write_json(vp, {"format": "fitq-lowbit-verify-shard/1", "results": shard_results},
                              indent=2, sort_keys=True, trailing_newline=True)
            return {"path": str(vp), "results": shard_results}
        atomic_write_json(sens_path, doc, indent=2, sort_keys=True, trailing_newline=True)
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if clean_reader is not None:
            clean_reader.close()
        if own_read_pool is not None:
            own_read_pool.shutdown(wait=True)
        if arch is not None:
            del arch
        if dev.type == "cuda" and prev_fp32_state is not None:
            restore_fp32_state(prev_fp32_state)
        _free_mem(dev, force=True)
    return {"path": str(sens_path), "verified": verified_out, "document": doc}


class _SensArgumentParser(argparse.ArgumentParser):
    """Resolve format-aware default ``--probe-pair`` (``fq2_fq4`` on ``2.0-dev``, ``t2p5_t5`` on ``1.0``)."""

    def parse_args(self, args=None, namespace=None):
        ns = super().parse_args(args, namespace)
        if ns.probe_pair is None:
            ns.probe_pair = "fq2_fq4" if ns.format == "2.0-dev" else DEFAULT_PROBE_PAIR
        return ns


def parser() -> argparse.ArgumentParser:
    p = _SensArgumentParser(prog="python -m fitq.budget.auto_sensitivity", description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="HuggingFace model directory (config.json + safetensors)")
    p.add_argument("--text", default=None, help="Packed calibration text directory (tokens.pt / manifest.json)")
    p.add_argument("--out", required=True, help="Output directory for sensitivity.json (or shard file)")
    p.add_argument("--device", default="cuda", help="Execution device (default: cuda)")
    p.add_argument("--model-settings", default=None, metavar="FILE", help="Optional explicit model settings JSON path")
    p.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS, help=f"Stratified calibration rows to sweep (default: {DEFAULT_MAX_ROWS})")
    p.add_argument("--max-tokens", default=str(DEFAULT_MAX_TOKENS), metavar="auto|N",
                   help=f"Tokens per row to sweep: integer >= 2 (default: {DEFAULT_MAX_TOKENS}) or opt-in 'auto' (> S_sparse on sparse-indexer models)")
    p.add_argument("--route-rows", default="auto", metavar="auto|N",
                   help="Clean MoE routing rows: 'auto' (adaptive convergence) or positive integer (default: auto)")
    p.add_argument("--seed", type=int, default=0, help="Deterministic rotation seed (default: 0)")
    p.add_argument("--probe-pair", default=None, choices=list(dict.fromkeys((*PROBE_PAIRS, *PROBE_PAIRS_20))),
                   help=f"2-point low+high probe pair (default: {DEFAULT_PROBE_PAIR} on 1.0, fq2_fq4 on 2.0-dev)")
    p.add_argument("--format", default="1.0", choices=["1.0", "2.0-dev"],
                   help="FITQ container format snapshot (default: 1.0; '2.0-dev' selects fq0p5..fq6 distortion curves and probe specs)")
    p.add_argument("--starts", type=int, default=None, choices=[1, 2, 4],
                   help="Cyclic tail-biting multi-start count for FITQ 2.0-dev sensitivity metadata (default: 1; 2 or 4 opt-in)")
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
    p.add_argument("--max-host-ram", default=None, metavar="SIZE", help="Optional host RAM ceiling (e.g. 64G) capping stream RAM budget")
    p.add_argument("--single-node", action="store_true",
                   help="Probe row-parallel inputs with uncapped wide Hadamard blocks (default caps cut inputs at 128)")
    p.add_argument("--verify-lowbit", action="append", default=None, metavar="UID=WIDTH",
                   help="Directly verify real KL for flagged every-token dense unit(s) below low_probe_bits and patch --out/sensitivity.json")
    p.add_argument("--verify-out", default=None, metavar="FILE",
                   help="Optional shard JSON output for parallel --verify-lowbit workers (skips in-place sensitivity.json write)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.offload_expert_chunk is not None and int(a.offload_expert_chunk) < 1:
            raise AutoSensitivityError(f"--offload-expert-chunk must be >= 1, got {a.offload_expert_chunk}")
        if a.verify_lowbit:
            if not a.model or not a.text:
                raise AutoSensitivityError("--verify-lowbit requires --model and --text")
            v_targets: list[tuple[str, str]] = []
            for raw_spec in a.verify_lowbit:
                for tok in str(raw_spec).split(","):
                    t = tok.strip()
                    if not t:
                        continue
                    if "=" not in t:
                        raise AutoSensitivityError(f"--verify-lowbit {t!r}: expected UID=WIDTH")
                    uid_s, w_s = t.split("=", 1)
                    v_targets.append((uid_s.strip(), w_s.strip()))
            res_v = verify_lowbit_dense_units(
                a.model, a.text, a.out, v_targets, device=a.device, model_settings=a.model_settings,
                clean_cache_dir=a.clean_cache, offload_experts=a.offload_experts,
                offload_expert_chunk=a.offload_expert_chunk, expert_source=a.expert_source,
                rot_in_sharded_max=(None if getattr(a, "single_node", False) else 128), tp_safe=1,
                fitq_fmt=a.format if a.format != "1.0" else None,
                verify_out=a.verify_out,
            )
            print(f"[fitq auto_sensitivity] verified {len(v_targets)} low-bit dense unit(s) -> {res_v['path']}", flush=True)
            return 0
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
            max_host_ram_bytes=(_parse_byte_size(a.max_host_ram) if a.max_host_ram else None),
            probe_pair=a.probe_pair,
            rot_in_sharded_max=(None if getattr(a, "single_node", False) else 128), tp_safe=1,
            fitq_fmt=a.format, starts=a.starts,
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
    from fitq.convert.runtime.stage_exit import run_stage_main
    run_stage_main(main)   # ensure a failed stage exits even if a worker thread is blocked
