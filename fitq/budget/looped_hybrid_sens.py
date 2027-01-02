# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fast Looped-Architecture Hybrid Sensitivity Engine (FITQ 2.0-dev).

Combines two complementary fast sensitivity passes for looped transformer architectures:
  1. **Quantized-Background Direct Finite-Step Forward (QBG-16 direct):**
     Measures direct output-distribution shift ``KL(P_qbg_base || P_perturbed)`` under a quantized
     ``fq3_eq`` background while perturbing each physical layer's routed experts or dense block to
     ``fq2_eq`` across all loop visits. Captures multi-pass loop amplification and free-router
     switching in a single layer-streamed wave (~16 stratified rows x 1024 tokens).
  2. **1-Backward-Pass Hutchinson-Fisher (``fisher_sens``):**
     Provides coherent cross-visit within-layer ``gate_up`` vs ``down`` splits, per-expert Fisher
     importance (for global per-expert allocation), routing counts, and ``lm_head`` sensitivity.

Fuses both into a standard ``fitq-sensitivity/2`` table (with default ``depth_rebalance_beta=0.8``),
supporting both single-GPU and exact row-sharded multi-GPU execution.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from fitq.budget import expert_contrib
from fitq.budget.fisher_math import shrink_kl_pricing_enabled
from fitq.budget.fisher_sens import (
    DEFAULT_EB_K0,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROBES,
    DEFAULT_REF_SPEC,
    DEFAULT_ROWS,
    DEFAULT_WITHIN_LAYER_MODE,
    FISHER_SENS_SCHEMA,
    FisherSensitivityError,
    compute_next_token_masks,
    merge_fisher_shards,
    parse_shard_spec,
    project_single_width_curve,
    ref_width_for_spec,
    run_fisher_sensitivity,
)
from fitq.budget.inspect_model import AllocUnit, inspect_model
from fitq.budget.probe_math import PROBE_SPECS_20, _rotated_standin_multi_detail, width_mse_map
from fitq.budget.shard_split import check_same_run, model_content_id, resolve_shards_here
from fitq.convert.runner import maths_device
from fitq.convert.runtime.atomic import atomic_write_json

LOOPED_HYBRID_METHOD = "looped_qbg_fisher_hybrid"
LOOPED_HYBRID_SHARD_SCHEMA = "fitq-sensitivity-looped-hybrid-shard/2"
DEFAULT_QBG_ROWS = 16
DEFAULT_QBG_MAX_TOKENS = 1024
DEFAULT_QBG_BG_SPEC = "fq3_eq"
DEFAULT_QBG_PERT_SPEC = "fq2_eq"
DEFAULT_LOOPED_HYBRID_DEPTH_BETA = 0.8


@dataclasses.dataclass(frozen=True)
class _StreamJob:
    name: str
    target_layer: int
    target_role: str  # "experts" | "dense"
    override_spec: str


def select_stratified_rr_order(domains: list[str], max_rows: int) -> list[int]:
    """Select up to ``max_rows`` indices via deterministic domain round-robin order."""
    limit = min(max(0, int(max_rows)), len(domains))
    if limit == 0:
        return []
    by_dom: dict[str, list[int]] = defaultdict(list)
    for idx, d in enumerate(domains):
        by_dom[str(d)].append(idx)
    dom_order = sorted(by_dom.keys())
    ptr = {d: 0 for d in dom_order}
    out: list[int] = []
    while len(out) < limit:
        progressed = False
        for d in dom_order:
            if ptr[d] < len(by_dom[d]):
                out.append(by_dom[d][ptr[d]])
                ptr[d] += 1
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
    return out


def _aggregate_qbg_layer_scores(
    stream_kl_sums: dict[str, list[float]],
    n_scored_by_row: list[int],
    n_layers: int,
) -> tuple[dict[int, float], dict[int, float]]:
    """Aggregate per-row ``KL(P_base || P_stream)`` sums into per-layer ``(exp_dkl, dense_dkl)`` maps."""
    tot_tok = max(1, int(sum(int(x) for x in n_scored_by_row)))
    exp_dkl: dict[int, float] = {}
    dense_dkl: dict[int, float] = {}
    for l in range(int(n_layers)):
        ek = f"qbg_exp_L{l:02d}"
        dk = f"qbg_dense_L{l:02d}"
        if ek in stream_kl_sums:
            val = float(sum(float(x) for x in stream_kl_sums[ek])) / float(tot_tok)
            if not math.isfinite(val):
                raise FisherSensitivityError(f"non-finite QBG direct expert KL at layer {l}: {val!r}")
            exp_dkl[l] = max(0.0, val)
        if dk in stream_kl_sums:
            val = float(sum(float(x) for x in stream_kl_sums[dk])) / float(tot_tok)
            if not math.isfinite(val):
                raise FisherSensitivityError(f"non-finite QBG direct dense KL at layer {l}: {val!r}")
            dense_dkl[l] = max(0.0, val)
    return exp_dkl, dense_dkl


_PAIRED_SCALE_CACHE: dict[tuple[str, str, int | None], float] = {}


def paired_standin_mse_scale(
    pert_spec: str = DEFAULT_QBG_PERT_SPEC,
    bg_spec: str = DEFAULT_QBG_BG_SPEC,
    *,
    rot_in_max: int | None = 128,
) -> float:
    """Return exact calibration ratio ``E[e_pert^2] / E[(e_pert - e_bg)^2]`` for shared-rotation stand-ins.

    Under local curvature ``F``, ``KL(P_bg || P_pert) ≈ 0.5 (e_pert - e_bg)^T F (e_pert - e_bg)``.
    Using naive ``MSE(pert) - MSE(bg)`` ignores the cross term ``-2 E[e_pert e_bg]`` (which is
    negative for ``fq2_eq`` vs ``fq3_eq``, causing a ~2.007x trunk-vs-head calibration error).
    Measuring the actual paired displacement on the exact shared-rotation stand-ins fixes it.
    """
    key = (str(pert_spec), str(bg_spec), rot_in_max)
    if key in _PAIRED_SCALE_CACHE:
        return _PAIRED_SCALE_CACHE[key]
    g = torch.Generator(device="cpu").manual_seed(20261218)
    w_ref = torch.randn((256, 512), generator=g, dtype=torch.float32)
    [(q_bg, _, _, _), (q_pert, _, _, _)] = _rotated_standin_multi_detail(
        w_ref,
        [PROBE_SPECS_20[bg_spec], PROBE_SPECS_20[pert_spec]],
        seed=0, rot_out=False, rot_in_max=rot_in_max, compute_dev=torch.device("cpu"),
    )
    e_bg = (q_bg - w_ref).double()
    e_pert = (q_pert - w_ref).double()
    mse_pert = float((e_pert * e_pert).mean().item())
    mse_diff = float(((e_pert - e_bg) ** 2).mean().item())
    if not (math.isfinite(mse_pert) and math.isfinite(mse_diff)) or mse_diff <= 1e-18:
        raise FisherSensitivityError(
            f"invalid paired stand-in calibration for ({pert_spec!r}, {bg_spec!r}): "
            f"mse_pert={mse_pert}, mse_diff={mse_diff}"
        )
    scale = mse_pert / mse_diff
    _PAIRED_SCALE_CACHE[key] = scale
    return scale


def fuse_qbg_direct_and_fisher(
    qbg_exp_dkl: dict[int, float],
    qbg_dense_dkl: dict[int, float],
    fisher_doc: dict[str, Any],
    units: list[AllocUnit],
    *,
    n_layers: int,
    depth_rebalance_beta: float = DEFAULT_LOOPED_HYBRID_DEPTH_BETA,
    qbg_meta: dict[str, Any] | None = None,
    pert_spec: str = DEFAULT_QBG_PERT_SPEC,
    bg_spec: str = DEFAULT_QBG_BG_SPEC,
) -> dict[str, Any]:
    """Fuse QBG-16 direct layer sensitivities with 1-Bwd Fisher within-layer & per-expert signals.

    For each physical layer ``l``:
      - Routed-expert layer KL ``qbg_exp_dkl[l]`` and dense-block layer KL ``qbg_dense_dkl[l]``
        must be present (missing measurements refuse with ``FisherSensitivityError``).
      - Both routed-expert units and dense-block units are split within their group using 1-Bwd
        Fisher shares at ``fq3`` (falling back to equal share for experts or ``u.numel`` for dense
        only if Fisher sum is zero).
      - Paired ``KL(P_bg || P_pert)`` is calibrated by exact paired stand-in displacement ratio
        ``E[e_pert^2] / E[(e_pert - e_bg)^2]`` before projecting across FITQ 2.0-dev codes.
      - ``lm_head``, ``expert_fisher`` (including blended weights), ``route_counts``, and
        ``routed_energy`` are preserved directly from the 1-Bwd Fisher document.
    """
    pert_ref_w = ref_width_for_spec(pert_spec)
    pert_scale = paired_standin_mse_scale(pert_spec=pert_spec, bg_spec=bg_spec)
    use_shrink = shrink_kl_pricing_enabled()
    from fitq.convert.trellis import energy_preserve_srow_enabled
    use_ep_srow = energy_preserve_srow_enabled()
    shrink_diag = (
        fisher_doc.get("shrink_diagnostics")
        if isinstance(fisher_doc.get("shrink_diagnostics"), dict)
        else {}
    )
    m_pert = max(float(width_mse_map("2.0")[pert_ref_w]), 1e-18)

    fisher_units = fisher_doc.get("units") if isinstance(fisher_doc.get("units"), dict) else {}
    units_by_l: dict[int, list[AllocUnit]] = defaultdict(list)
    for u in units:
        if u.layer is not None and int(u.layer) >= 0:
            units_by_l[int(u.layer)].append(u)

    def _within_group_fisher_shares(group_units: list[AllocUnit], *, fallback_by_numel: bool) -> dict[str, float]:
        f_scores: dict[str, float] = {}
        for u in group_units:
            uc = fisher_units.get(u.uid)
            val = float(uc.get("fq3", 0.0)) if isinstance(uc, dict) else 0.0
            f_scores[u.uid] = max(0.0, val) if math.isfinite(val) else 0.0
        f_tot = sum(f_scores.values())
        if f_tot > 1e-18:
            return {u.uid: f_scores[u.uid] / f_tot for u in group_units}
        if fallback_by_numel:
            tot_n = max(1.0, float(sum(int(u.numel) for u in group_units)))
            return {u.uid: float(u.numel) / tot_n for u in group_units}
        return {u.uid: 1.0 / float(len(group_units)) for u in group_units}

    fused_units: dict[str, dict[str, float]] = {}
    for l in range(int(n_layers)):
        l_units = units_by_l.get(l, [])
        if not l_units:
            continue
        exp_units = [u for u in l_units if u.is_expert]
        dense_units = [u for u in l_units if not u.is_expert]

        if exp_units:
            if l not in qbg_exp_dkl:
                raise FisherSensitivityError(
                    f"missing QBG direct routed-expert measurement for layer {l} (refusing silent zero fill)"
                )
            raw_exp = float(qbg_exp_dkl[l])
            if not math.isfinite(raw_exp) or raw_exp < 0.0:
                raise FisherSensitivityError(f"invalid QBG direct routed-expert KL at layer {l}: {raw_exp!r}")
            l_exp = max(1e-9, raw_exp)
            shares = _within_group_fisher_shares(exp_units, fallback_by_numel=False)
            for u in exp_units:
                u_pert = max(1e-12, l_exp * shares[u.uid]) * pert_scale
                sk_u: float | None = None
                if use_shrink:
                    sd_u = shrink_diag.get(u.uid)
                    if isinstance(sd_u, dict) and sd_u.get("alpha") is not None:
                        alpha_u = float(sd_u["alpha"])
                        if math.isfinite(alpha_u) and alpha_u > 0.0:
                            sk_u = (u_pert / m_pert) * alpha_u
                fused_units[u.uid] = project_single_width_curve(
                    u_pert, ref_width=pert_ref_w, fmt="2.0", shrink_kl=sk_u, energy_preserving=use_ep_srow,
                )

        if dense_units:
            if l not in qbg_dense_dkl:
                raise FisherSensitivityError(
                    f"missing QBG direct dense-block measurement for layer {l} (refusing silent zero fill)"
                )
            raw_dense = float(qbg_dense_dkl[l])
            if not math.isfinite(raw_dense) or raw_dense < 0.0:
                raise FisherSensitivityError(f"invalid QBG direct dense-block KL at layer {l}: {raw_dense!r}")
            l_dense = max(1e-9, raw_dense)
            shares = _within_group_fisher_shares(dense_units, fallback_by_numel=True)
            for u in dense_units:
                u_pert = max(1e-12, l_dense * shares[u.uid]) * pert_scale
                fused_units[u.uid] = project_single_width_curve(u_pert, ref_width=pert_ref_w, fmt="2.0")

    if "head" in fisher_units and isinstance(fisher_units["head"], dict):
        fused_units["head"] = dict(fisher_units["head"])

    out = dict(fisher_doc)
    out.update({
        "format": FISHER_SENS_SCHEMA,
        "schema": FISHER_SENS_SCHEMA,
        "fitq_format": "2.0",
        "method": LOOPED_HYBRID_METHOD,
        "default_depth_rebalance_beta": float(depth_rebalance_beta),
        "units": fused_units,
    })
    if qbg_meta is not None:
        out["qbg_direct"] = dict(qbg_meta)
    return out


def _choose_qbg_stream_batch(
    *,
    Bc: int,
    S: int,
    carry_w: int,
    dev: torch.device,
    vram_total_bytes: int | None = None,
) -> int:
    """Choose number of identical-weight QBG streams to micro-batch along dim 0."""
    env_raw = os.environ.get("FITQ_QBG_STREAM_BATCH")
    if env_raw is not None and env_raw.strip() != "":
        try:
            return max(1, int(env_raw.strip()))
        except ValueError:
            pass
    per_stream_b = max(1, int(Bc) * int(S) * max(1, int(carry_w)) * 4)
    if dev.type == "cuda":
        vram_tot = vram_total_bytes
        if vram_tot is None and torch.cuda.is_available():
            try:
                vram_tot = int(torch.cuda.get_device_properties(dev).total_memory)
            except Exception:
                vram_tot = None
        cap_b = min(3 << 30, int(vram_tot * 0.08)) if (vram_tot is not None and vram_tot > 0) else (1 << 30)
    else:
        cap_b = 256 << 20
    return max(1, min(8, int(cap_b // per_stream_b)))


def _standin_cache_budget_bytes(num_shards: int, *, max_host_ram_bytes: int | None = None) -> int:
    """Compute safe per-shard CPU cache budget for rotated QBG stand-ins (bytes).

    Caps CPU caching strictly under available host/cgroup memory divided across
    concurrent GPU shards so multi-GPU runs on large looped MoEs never OOM host RAM.
    """
    env_raw = os.environ.get("FITQ_QBG_CACHE_GIB")
    if env_raw is not None and env_raw.strip() != "":
        try:
            return max(0, int(float(env_raw.strip()) * (1 << 30)))
        except ValueError:
            pass

    from fitq.convert.runner import available_host_ram_bytes

    headroom = available_host_ram_bytes(fallback=None)
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        cap_b = int(max_host_ram_bytes)
        headroom = cap_b if headroom is None else min(headroom, cap_b)
    if headroom is None:
        return 4 << 30
    if headroom < (8 << 30):
        return 0
    # Use at most 20% of available headroom across all shards, capped at 12 GiB/shard
    per_shard = int((headroom * 0.20) // max(1, int(num_shards)))
    return min(per_shard, 12 << 30)


def check_direct_probe_memory(
    layer_params: int, dev: torch.device, *, free_bytes: int | None = None, shared_memory: bool | None = None,
) -> None:
    """Refuse the direct probe before anything is loaded when its largest layer cannot fit.

    A layer is held in FP32 next to two FP32 stand-in copies. The stand-ins are always on ``dev``; the original can
    stay on the host, which helps only where the card has memory of its own.
    """
    if shared_memory is None:
        from fitq.convert.runtime.compat import is_unified_memory_device

        shared_memory = dev.type != "cuda" or is_unified_memory_device(dev)
    if free_bytes is None:
        from fitq.convert.runner import available_host_ram_bytes, free_vram_bytes

        free_bytes = available_host_ram_bytes(fallback=None) if shared_memory else free_vram_bytes(dev)
    need = (3 if shared_memory else 2) * 4 * int(layer_params)
    if free_bytes and need > int(free_bytes):
        raise FisherSensitivityError(
            f"the direct sensitivity probe for looped models needs at least {need / (1 << 30):.0f} GiB for this model's "
            f"largest layer ({3 if shared_memory else 2} FP32 copies), {int(free_bytes) / (1 << 30):.0f} GiB are free; "
            f"use --sensitivity-method fisher"
        )


def _standin_cache_bytes(standin_cache_cpu: dict[int, dict[str, Any]]) -> int:
    total = 0
    for entry in standin_cache_cpu.values():
        for tmap in entry.values():
            for t in tmap.values():
                total += int(t.numel()) * int(t.element_size())
    return total


@torch.no_grad()
def _build_or_get_qbg_layer_standins(
    layer_mod: torch.nn.Module,
    layer_idx: int,
    layer_pfx: str,
    layer_units: list[AllocUnit],
    st: Any,
    standin_cache_cpu: dict[int, dict[str, Any]],
    dev: torch.device,
    *,
    base_seed: int = 0,
    bg_spec: str = DEFAULT_QBG_BG_SPEC,
    pert_spec: str = DEFAULT_QBG_PERT_SPEC,
    remaining_visits_after: int = 1,
    max_cache_bytes: int | None = None,
    rot_in_max: int | None = 128,
) -> tuple[dict[str, dict[int, torch.Tensor]], list[torch.nn.Parameter], list[int], list[int]]:
    """Build or fetch CPU-cached rotated stand-ins (``bg_spec``, ``pert_spec``) for physical layer ``layer_idx``."""
    from fitq.budget.sens_clean import _unit_seed
    from fitq.convert.runner import resolve_unit_params

    managed_params: list[torch.nn.Parameter] = []
    param_to_idx: dict[int, int] = {}
    exp_pidxs: list[int] = []
    dense_pidxs: list[int] = []
    unit_param_list: list[tuple[AllocUnit, list[int]]] = []

    for u in layer_units:
        params = resolve_unit_params(
            layer_mod, layer_idx, layer_pfx, u.keys, u.role, u.uid, st=st, error_cls=FisherSensitivityError,
        )
        pidxs: list[int] = []
        for p in params:
            pid = id(p)
            if pid not in param_to_idx:
                param_to_idx[pid] = len(managed_params)
                managed_params.append(p)
            pidx = param_to_idx[pid]
            pidxs.append(pidx)
            if u.is_expert:
                if pidx not in exp_pidxs:
                    exp_pidxs.append(pidx)
            elif pidx not in dense_pidxs:
                dense_pidxs.append(pidx)
        unit_param_list.append((u, pidxs))

    if layer_idx in standin_cache_cpu:
        cached = standin_cache_cpu.pop(layer_idx) if int(remaining_visits_after) <= 0 else standin_cache_cpu[layer_idx]
        pert_map = {i: t.to(dev, dtype=torch.float32, non_blocking=True) for i, t in cached[pert_spec].items()}
        bg_map = {i: t.to(dev, dtype=torch.float32, non_blocking=True) for i, t in cached[bg_spec].items()}
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return {pert_spec: pert_map, bg_spec: bg_map}, managed_params, exp_pidxs, dense_pidxs

    pair_specs = [PROBE_SPECS_20[pert_spec], PROBE_SPECS_20[bg_spec]]
    pert_map: dict[int, torch.Tensor] = {}
    bg_map: dict[int, torch.Tensor] = {}
    cache_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    elem_b = 2 if cache_dt == torch.bfloat16 else 4
    layer_cache_need = 2 * sum(int(p.numel()) * elem_b for p in managed_params)
    should_cache = int(remaining_visits_after) > 0 and (
        max_cache_bytes is None
        or (_standin_cache_bytes(standin_cache_cpu) + layer_cache_need <= int(max_cache_bytes))
    )
    pert_cpu: dict[int, torch.Tensor] = {}
    bg_cpu: dict[int, torch.Tensor] = {}

    for u, pidxs in unit_param_list:
        seed = _unit_seed(u.uid, base_seed)
        for p_ord, pidx in enumerate(pidxs):
            if pidx in pert_map:
                continue
            W = managed_params[pidx].data.to(cache_dt)
            res = _rotated_standin_multi_detail(
                W, pair_specs, seed=seed + p_ord * 17, rot_out=True, rot_in_max=rot_in_max,
                chunk_rows=8192, expert_batch=32, compute_dev=dev,
            )
            q_pert, q_bg = res[0][0], res[1][0]
            # Round-trip through cache_dt identically on cached and uncached paths for 0-bit parity.
            pert_c = q_pert.to(dev, dtype=cache_dt)
            bg_c = q_bg.to(dev, dtype=cache_dt)
            pert_map[pidx] = pert_c.to(torch.float32)
            bg_map[pidx] = bg_c.to(torch.float32)
            if should_cache:
                pert_cpu[pidx] = pert_c.to("cpu")
                bg_cpu[pidx] = bg_c.to("cpu")
            del q_pert, q_bg, pert_c, bg_c

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    if should_cache:
        standin_cache_cpu[layer_idx] = {pert_spec: pert_cpu, bg_spec: bg_cpu}
    return {pert_spec: pert_map, bg_spec: bg_map}, managed_params, exp_pidxs, dense_pidxs


def _apply_qbg_weight_config(
    managed_params: list[torch.nn.Parameter],
    w_maps: dict[str, dict[int, torch.Tensor]],
    exp_pidxs: list[int],
    dense_pidxs: list[int],
    exp_spec: str,
    dense_spec: str,
) -> None:
    for pidx in exp_pidxs:
        managed_params[pidx].data = w_maps[exp_spec][pidx]
    for pidx in dense_pidxs:
        managed_params[pidx].data = w_maps[dense_spec][pidx]


@torch.no_grad()
def _compute_direct_vs_base_kl(
    arch: Any,
    W_head_dev: torch.Tensor,
    stream_finals: dict[str, torch.Tensor],
    scored_next: torch.Tensor,
    dev: torch.device,
    *,
    base_name: str = "qbg_base",
    chunk_tokens: int = 1024,
) -> tuple[dict[str, list[float]], list[int]]:
    """Compute per-row ``KL(P_qbg_base || P_stream)`` sums on ``scored_next`` positions."""
    h_base = stream_finals[base_name]
    B, S, D = int(h_base.shape[0]), int(h_base.shape[1]), int(h_base.shape[2])
    sm_len = min(int(scored_next.shape[1]), max(1, S - 1))
    sc_mask = scored_next[:, :sm_len].bool().cpu()
    n_scored_row = [int(sc_mask[r].sum().item()) for r in range(B)]

    other_names = [sn for sn in stream_finals.keys() if sn != base_name]
    kl_sums = {sn: np.zeros(B, dtype=np.float64) for sn in other_names}

    flat_idx = sc_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    n_act = int(flat_idx.numel())
    if n_act == 0:
        return {sn: kl_sums[sn].tolist() for sn in other_names}, n_scored_row

    row_of_pos = (flat_idx // sm_len).to(torch.int64)
    flat_dev = flat_idx.to(dev)
    h_b_sel = h_base[:, :sm_len, :].reshape(B * sm_len, D).index_select(0, flat_dev)
    s_sel = {
        sn: stream_finals[sn][:, :sm_len, :].reshape(B * sm_len, D).index_select(0, flat_dev)
        for sn in other_names
    }

    for c0 in range(0, n_act, max(1, int(chunk_tokens))):
        c1 = min(n_act, c0 + max(1, int(chunk_tokens)))
        rows_c = row_of_pos[c0:c1].numpy()
        lp_base = F.log_softmax(arch.logits(h_b_sel[c0:c1], W_head_dev).float(), dim=-1)
        p_base = lp_base.exp()
        for sn in other_names:
            lp_s = F.log_softmax(arch.logits(s_sel[sn][c0:c1], W_head_dev).float(), dim=-1)
            tok_kl = (p_base * (lp_base - lp_s)).sum(dim=-1).clamp_min(0.0).cpu().numpy()
            if not np.all(np.isfinite(tok_kl)):
                raise FisherSensitivityError(f"non-finite QBG direct KL for stream {sn!r}")
            np.add.at(kl_sums[sn], rows_c, tok_kl)
            del lp_s
        del lp_base, p_base

    return {sn: kl_sums[sn].tolist() for sn in other_names}, n_scored_row


@torch.no_grad()
def _compact_history(arch, carry):
    # A CPU slice may otherwise retain the entire wide microbatch.
    return arch.history_out(carry).detach().to("cpu", copy=True, memory_format=torch.contiguous_format)


def run_looped_qbg_direct(
    model_dir: Path | str,
    text_dir: Path | str,
    *,
    device: str = "cuda",
    model_settings: str | None = None,
    qbg_rows: int = DEFAULT_QBG_ROWS,
    qbg_max_tokens: int = DEFAULT_QBG_MAX_TOKENS,
    seed: int = 0,
    shard: str | None = None,
    shards_here: int | None = None,
    offload_experts: str = "auto",
    offload_expert_chunk: int | None = None,
    expert_source: str = "auto",
    max_host_ram_bytes: int | None = None,
    single_node: bool = False,
) -> dict[str, Any]:
    """Run quantized-background (``fq3_eq``) direct finite-step (``fq2_eq``) forward sweep for looped models."""
    from fitq.budget.sens_clean import _load_calib_tokens_stratified_plan
    from fitq.budget.sens_fast import release_layer_mod
    from fitq.convert.families import load_arch
    from fitq.convert.hout import _set_experts
    from fitq.convert.runner import arch_schedule_info, free_cuda_mem, ple_ctx, run_app

    model_path, text_path = Path(model_dir), Path(text_dir)
    sh_idx, sh_num = parse_shard_spec(shard)
    sh_here = resolve_shards_here(shards_here, sh_num)
    info = inspect_model(model_path, model_settings=model_settings, fmt="2.0")
    units_meta: list[AllocUnit] = list(info["units"])
    st = info.get("settings")
    n_layers = int(info["n_layers"])
    is_moe = bool(info.get("is_moe") and int(info.get("n_experts") or 0) > 1)
    units_by_layer: dict[int, list[AllocUnit]] = defaultdict(list)
    for u in units_meta:
        if u.layer is not None and int(u.layer) >= 0:
            units_by_layer[int(u.layer)].append(u)

    ids_all, dom_all, _ch, _ex_i, _ex_d, _ex_idx, km_all, _km_src, vm_all, _ex_vm = _load_calib_tokens_stratified_plan(
        text_path, max_rows=int(qbg_rows), max_tokens=int(qbg_max_tokens),
        route_rows=None, model_dir=model_path, return_kl_mask=True, return_valid_mask=True,
    )
    rr_order = select_stratified_rr_order(dom_all, int(qbg_rows))
    ids_q = ids_all[rr_order].contiguous()
    dom_q = [dom_all[i] for i in rr_order]
    km_q = km_all[rr_order].contiguous() if km_all is not None else None
    vm_q = vm_all[rr_order].contiguous() if vm_all is not None else None

    my_pos = list(range(sh_idx, len(rr_order), sh_num))
    ids = ids_q[my_pos].contiguous()
    row_domains = [dom_q[i] for i in my_pos]
    km = km_q[my_pos].contiguous() if km_q is not None else None
    vm = vm_q[my_pos].contiguous() if vm_q is not None else None
    B, S = int(ids.shape[0]), int(ids.shape[1])

    scored_next, _vm_full = compute_next_token_masks(B, S, kl_mask=km, valid_mask=vm)
    jobs: list[_StreamJob] = []
    for l in range(n_layers):
        l_units = units_by_layer.get(l, [])
        if any(u.is_expert for u in l_units):
            jobs.append(_StreamJob(f"qbg_exp_L{l:02d}", l, "experts", DEFAULT_QBG_PERT_SPEC))
        if any(not u.is_expert for u in l_units):
            jobs.append(_StreamJob(f"qbg_dense_L{l:02d}", l, "dense", DEFAULT_QBG_PERT_SPEC))

    stream_kl_sums: dict[str, list[float]] = {jb.name: [] for jb in jobs}
    n_scored_by_row: list[int] = []
    batch_sizes: list[int] | None = None  # streams per batch for chunks of 1..8 rows

    if B > 0:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        check_direct_probe_memory(max((sum(int(u.numel) for u in us) for us in units_by_layer.values()), default=0), dev)
        old_tf32_mm = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
        old_tf32_cn = torch.backends.cudnn.allow_tf32 if dev.type == "cuda" else False
        arch = own_pool = None
        try:
            if dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            arch = load_arch(
                str(model_path), str(dev), torch.float32, settings=model_settings,
                offload_experts=offload_experts, offload_expert_chunk=offload_expert_chunk,
                expert_source=expert_source,
            )
            arch.configure_sequence_length(S)
            arch.expert_taps_alloc = False
            if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
                own_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="qbg-rd")
                arch.read_pool = own_pool
            sched_info = arch_schedule_info(arch, n_layers=n_layers)
            sched, is_looped, has_history = sched_info.sched, sched_info.is_looped, sched_info.has_history
            rot_in_max: int | None = None if single_node else 128
            eff_max_host_ram = (
                int(max_host_ram_bytes) if (max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0) else None
            )
            W_head_dev = arch.head_weight().detach().to(dev, dtype=torch.float32)

            standin_cache_cpu: dict[int, dict[str, Any]] = {}
            max_standin_cache_bytes = _standin_cache_budget_bytes(sh_here, max_host_ram_bytes=eff_max_host_ram)
            chunk_rows = min(B, 8)
            n_chunks = (B + chunk_rows - 1) // chunk_rows
            remaining_visits: dict[int, int] = defaultdict(int)
            for l_s, _ in sched:
                remaining_visits[l_s] += n_chunks
            t_qbg0 = time.monotonic()
            sh_lbl = f"shard {sh_idx + 1}/{sh_num}" if sh_num > 1 else "single"
            log_stride = max(1, len(sched) // 4)
            for chunk_idx, c0 in enumerate(range(0, B, chunk_rows)):
                c1 = min(B, c0 + chunk_rows)
                c_ids = ids[c0:c1].contiguous()
                c_scored = scored_next[c0:c1].contiguous()
                h_bg: torch.Tensor | None = arch.embed(c_ids).to(dev, dtype=torch.float32)
                Bc_cur = int(c_ids.shape[0])
                if chunk_idx == 0:
                    batch_sizes = [
                        _choose_qbg_stream_batch(Bc=b, S=S, carry_w=int(h_bg.shape[-1]), dev=dev) for b in range(1, 9)
                    ]
                stream_batch = _choose_qbg_stream_batch(
                    Bc=Bc_cur, S=S, carry_w=int(h_bg.shape[-1]), dev=dev,
                )
                if chunk_idx == 0 and sh_idx % sh_here == 0:
                    print(
                        f"[fitq looped_hybrid_sens] {sh_lbl} qbg start: {B} rows x {S} tok, "
                        f"A={len(sched)} apps, {len(jobs)} streams (stream_batch={stream_batch})",
                        flush=True,
                    )
                active_h: dict[str, torch.Tensor | None] = {}
                hist_bg: dict[int, torch.Tensor] = (
                    {0: _compact_history(arch, h_bg)} if has_history else {}
                )
                active_hist: dict[str, dict[int, torch.Tensor]] = {}

                pref_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qbg-pref")
                fut_next = pref_pool.submit(arch.read_layer, sched[0][0], getattr(arch, "read_pool", None))
                try:
                    for app_idx, (l_i, pass_i) in enumerate(sched):
                        remaining_visits[l_i] -= 1
                        raw = fut_next.result()
                        if app_idx + 1 < len(sched):
                            fut_next = pref_pool.submit(
                                arch.read_layer, sched[app_idx + 1][0], getattr(arch, "read_pool", None),
                            )
                        with ple_ctx(arch, [l_i], c_ids, max_bytes=eff_max_host_ram):
                            layer_mod = arch.build_layer(l_i, dict(raw))
                            del raw
                            if is_moe:
                                _set_experts(arch, layer_mod, "grouped_seq" if dev.type == "cuda" else "loop")
                            w_maps, managed_params, exp_pidxs, dense_pidxs = _build_or_get_qbg_layer_standins(
                                layer_mod, l_i, arch.layer_prefix(l_i), units_by_layer.get(l_i, []),
                                st, standin_cache_cpu, dev, base_seed=seed,
                                remaining_visits_after=remaining_visits[l_i],
                                max_cache_bytes=max_standin_cache_bytes,
                                rot_in_max=rot_in_max,
                            )

                            forking_here = [jb for jb in jobs if jb.target_layer == l_i and pass_i == 0]
                            already_active = [jb for jb in jobs if jb.name in active_h]
                            if has_history:
                                need_hist = sorted({j for js in arch.history_refs(app_idx).values() for j in js})
                                bg_packed = arch.history_pack(
                                    app_idx, {j: hist_bg[j].to(dev, torch.float32) for j in need_hist},
                                )
                                h_fork_src = bg_packed if forking_here else None
                            else:
                                need_hist = []
                                bg_packed = None
                                h_fork_src = h_bg if forking_here else None

                            groups: dict[tuple[str, str], list[tuple[str, bool]]] = defaultdict(list)
                            bg_sp = DEFAULT_QBG_BG_SPEC
                            for jb in already_active:
                                if jb.target_layer == l_i:
                                    cfg = (jb.override_spec, bg_sp) if jb.target_role == "experts" else (bg_sp, jb.override_spec)
                                else:
                                    cfg = (bg_sp, bg_sp)
                                groups[cfg].append((jb.name, False))
                            for jb in forking_here:
                                cfg = (jb.override_spec, bg_sp) if jb.target_role == "experts" else (bg_sp, jb.override_spec)
                                groups[cfg].append((jb.name, True))
                            groups[(bg_sp, bg_sp)].append(("__bg__", False))

                            cfg_order = [c for c in groups.keys() if c != (bg_sp, bg_sp)]
                            cfg_order.append((bg_sp, bg_sp))
                            for exp_sp, dense_sp in cfg_order:
                                _apply_qbg_weight_config(managed_params, w_maps, exp_pidxs, dense_pidxs, exp_sp, dense_sp)
                                grp_items = groups[(exp_sp, dense_sp)]
                                # Micro-batch streams sharing identical weights along dim 0 to cut Python/MoE dispatch overhead.
                                for b0 in range(0, len(grp_items), stream_batch):
                                    batch_items = grp_items[b0 : b0 + stream_batch]
                                    if len(batch_items) == 1:
                                        sname, is_fork = batch_items[0]
                                        if sname == "__bg__":
                                            if has_history:
                                                assert bg_packed is not None
                                                h_bg = run_app(arch, layer_mod, l_i, bg_packed, c_ids, app_idx, is_looped)
                                                hist_bg[app_idx + 1] = _compact_history(arch, h_bg)
                                            else:
                                                assert h_bg is not None
                                                hin = h_bg
                                                h_bg = None
                                                h_bg = run_app(arch, layer_mod, l_i, hin, c_ids, app_idx, is_looped)
                                                del hin
                                        elif is_fork:
                                            assert h_fork_src is not None
                                            y_out = run_app(arch, layer_mod, l_i, h_fork_src, c_ids, app_idx, is_looped)
                                            active_h[sname] = y_out
                                            if has_history:
                                                active_hist[sname] = {app_idx + 1: _compact_history(arch, y_out)}
                                        else:
                                            if has_history:
                                                s_hist = active_hist[sname]
                                                s_packed = arch.history_pack(
                                                    app_idx,
                                                    {j: (s_hist[j] if j in s_hist else hist_bg[j]).to(dev, torch.float32) for j in need_hist},
                                                )
                                                y_out = run_app(arch, layer_mod, l_i, s_packed, c_ids, app_idx, is_looped)
                                                del s_packed
                                                active_h[sname] = y_out
                                                s_hist[app_idx + 1] = _compact_history(arch, y_out)
                                            else:
                                                hin = active_h.pop(sname)
                                                active_h[sname] = run_app(arch, layer_mod, l_i, hin, c_ids, app_idx, is_looped)
                                                del hin
                                    else:
                                        in_tensors: list[torch.Tensor] = []
                                        for sname, is_fork in batch_items:
                                            if sname == "__bg__":
                                                if has_history:
                                                    assert bg_packed is not None
                                                    in_tensors.append(bg_packed)
                                                else:
                                                    assert h_bg is not None
                                                    in_tensors.append(h_bg)
                                                    h_bg = None
                                            elif is_fork:
                                                assert h_fork_src is not None
                                                in_tensors.append(h_fork_src)
                                            else:
                                                if has_history:
                                                    s_hist = active_hist[sname]
                                                    in_tensors.append(
                                                        arch.history_pack(
                                                            app_idx,
                                                            {j: (s_hist[j] if j in s_hist else hist_bg[j]).to(dev, torch.float32) for j in need_hist},
                                                        )
                                                    )
                                                else:
                                                    in_tensors.append(active_h.pop(sname))
                                        h_cat = torch.cat(in_tensors, dim=0)
                                        del in_tensors
                                        c_ids_rep = c_ids.repeat(len(batch_items), 1)
                                        y_cat = run_app(arch, layer_mod, l_i, h_cat, c_ids_rep, app_idx, is_looped)
                                        del h_cat, c_ids_rep
                                        y_parts = y_cat.split(Bc_cur, dim=0)
                                        for (sname, is_fork), y_part in zip(batch_items, y_parts):
                                            y_out = y_part.contiguous()
                                            if sname == "__bg__":
                                                h_bg = y_out
                                                if has_history:
                                                    hist_bg[app_idx + 1] = _compact_history(arch, h_bg)
                                            elif is_fork:
                                                active_h[sname] = y_out
                                                if has_history:
                                                    active_hist[sname] = {app_idx + 1: _compact_history(arch, y_out)}
                                            else:
                                                active_h[sname] = y_out
                                                if has_history:
                                                    active_hist[sname][app_idx + 1] = _compact_history(arch, y_out)
                                        del y_part, y_parts, y_cat
                                    if has_history and app_idx + 1 < len(sched):
                                        # Only insertion order and membership survive until finalization.
                                        y_out = None
                                        for name, _ in batch_items:
                                            if name == "__bg__":
                                                h_bg = None
                                            else:
                                                active_h[name] = None

                            if has_history:
                                expired = [j for j in list(hist_bg.keys()) if sched_info.last_use.get(j, -1) <= app_idx]
                                for j in expired:
                                    hist_bg.pop(j, None)
                                    for s_hist in active_hist.values():
                                        s_hist.pop(j, None)
                            del h_fork_src, bg_packed, w_maps
                            release_layer_mod(arch, layer_mod)
                            del layer_mod
                            if sh_idx % sh_here == 0 and ((app_idx + 1) % log_stride == 0 or app_idx + 1 == len(sched)):
                                print(
                                    f"[fitq looped_hybrid_sens] {sh_lbl} qbg chunk {chunk_idx + 1}/{n_chunks} "
                                    f"app {app_idx + 1}/{len(sched)} (active={len(active_h)}, elapsed={time.monotonic() - t_qbg0:.1f}s)",
                                    flush=True,
                                )
                finally:
                    pref_pool.shutdown(wait=True)
                hist_bg.clear()
                active_hist.clear()

                finals: dict[str, torch.Tensor] = {}
                assert h_bg is not None
                finals["qbg_base"] = arch.final(h_bg).to(dev, dtype=torch.float32)
                del h_bg
                for sname in list(active_h.keys()):
                    finals[sname] = arch.final(active_h.pop(sname)).to(dev, dtype=torch.float32)

                c_sums, c_nsc = _compute_direct_vs_base_kl(arch, W_head_dev, finals, c_scored, dev)
                for jb in jobs:
                    if jb.name not in c_sums:
                        raise FisherSensitivityError(
                            f"QBG stream {jb.name!r} missing from chunk KL output (refusing silent zero fill)"
                        )
                    stream_kl_sums[jb.name].extend(c_sums[jb.name])
                n_scored_by_row.extend(c_nsc)
                del finals
                if dev.type == "cuda":
                    free_cuda_mem(dev, collect_gc=False)

            del W_head_dev, standin_cache_cpu
        finally:
            if dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = old_tf32_mm
                torch.backends.cudnn.allow_tf32 = old_tf32_cn
            if own_pool is not None:
                own_pool.shutdown(wait=True)
            if arch is not None:
                del arch
            gc.collect()
            if dev.type == "cuda":
                free_cuda_mem(dev, collect_gc=False)

    return {
        "model": str(model_path),
        "shard": int(sh_idx),
        "num_shards": int(sh_num),
        "n_layers": int(n_layers),
        "qbg_rows": int(B),
        "qbg_max_tokens": int(S),
        "bg_spec": DEFAULT_QBG_BG_SPEC,
        "pert_spec": DEFAULT_QBG_PERT_SPEC,
        "seed": int(seed),
        "row_global_ids": my_pos,
        "row_domains": row_domains,
        "n_scored_by_row": n_scored_by_row,
        "stream_kl_sums": stream_kl_sums,
        **({"stream_batch_by_rows": batch_sizes} if sh_num > 1 else {}),
    }


def run_looped_hybrid_sensitivity(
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
    within_layer_mode: str = DEFAULT_WITHIN_LAYER_MODE,
    eb_k0: float = DEFAULT_EB_K0,
    qbg_rows: int = DEFAULT_QBG_ROWS,
    qbg_max_tokens: int = DEFAULT_QBG_MAX_TOKENS,
    depth_rebalance_beta: float = DEFAULT_LOOPED_HYBRID_DEPTH_BETA,
    seed: int = 0,
    shard: str | None = None,
    shards_here: int | None = None,
    offload_experts: str = "auto",
    offload_expert_chunk: int | None = None,
    expert_source: str = "auto",
    max_host_ram_bytes: int | None = None,
    single_node: bool = False,
    record_shares: bool = False,
) -> dict[str, Any]:
    """Run looped-architecture QBG-16 direct + 1-Bwd Fisher hybrid sensitivity (1-GPU or shard ``I/N``).

    ``record_shares``: the Fisher part records output shares (``fitq.budget.expert_contrib``); a single run puts
    their file into ``out_dir``, a shard leaves it beside its Fisher shard for the merge."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sh_idx, sh_num = parse_shard_spec(shard)
    sh_here = resolve_shards_here(shards_here, sh_num)

    t0 = time.monotonic()
    qbg_res = run_looped_qbg_direct(
        model_dir, text_dir, device=device, model_settings=model_settings,
        qbg_rows=qbg_rows, qbg_max_tokens=qbg_max_tokens, seed=seed, shard=shard, shards_here=shards_here,
        offload_experts=offload_experts, offload_expert_chunk=offload_expert_chunk,
        expert_source=expert_source, max_host_ram_bytes=max_host_ram_bytes, single_node=single_node,
    )
    if sh_idx % sh_here == 0:
        sh_lbl = f"shard {sh_idx + 1}/{sh_num}" if sh_num > 1 else "single"
        print(
            f"[fitq looped_hybrid_sens] {sh_lbl} qbg done ({time.monotonic() - t0:.1f}s) -> starting fisher",
            flush=True,
        )

    fisher_out = out_path / "fisher"
    fisher_res = run_fisher_sensitivity(
        model_dir, text_dir, fisher_out, device=device, model_settings=model_settings,
        max_rows=max_rows, max_tokens=max_tokens, n_probes=n_probes, ref_spec=ref_spec,
        within_layer_mode=within_layer_mode, eb_k0=eb_k0, seed=seed, shard=shard, shards_here=shards_here,
        offload_experts=offload_experts, offload_expert_chunk=offload_expert_chunk,
        expert_source=expert_source, max_host_ram_bytes=max_host_ram_bytes, single_node=single_node,
        shared_expert_root=out_path.parent, record_shares=record_shares,
    )
    if sh_num == 1:
        expert_contrib.merge([fisher_res["path"]], out_path, required=record_shares)

    if sh_num > 1:
        shard_doc = {
            "format": LOOPED_HYBRID_SHARD_SCHEMA,
            "schema": LOOPED_HYBRID_SHARD_SCHEMA,
            "fitq_format": "2.0",
            "method": LOOPED_HYBRID_METHOD,
            "model": str(model_dir),
            "model_settings": model_settings,
            "shard": int(sh_idx),
            "num_shards": int(sh_num),
            "shards_here": int(sh_here),
            "model_sha256": fisher_res["document"]["model_sha256"],
            "depth_rebalance_beta": float(depth_rebalance_beta),
            "qbg": qbg_res,
            "fisher_shard_path": str(fisher_res["path"]),
        }
        sp_path = out_path / f"hybrid_shard_{sh_idx}_of_{sh_num}.json"
        atomic_write_json(sp_path, shard_doc, indent=2, sort_keys=True, trailing_newline=True)
        return {"path": str(sp_path), "document": shard_doc}

    info = inspect_model(Path(model_dir), model_settings=model_settings, fmt="2.0")
    exp_dkl, dense_dkl = _aggregate_qbg_layer_scores(
        qbg_res["stream_kl_sums"], qbg_res["n_scored_by_row"], int(info["n_layers"]),
    )
    qbg_meta = {
        "rows": int(qbg_res["qbg_rows"]),
        "max_tokens": int(qbg_res["qbg_max_tokens"]),
        "bg_spec": qbg_res["bg_spec"],
        "pert_spec": qbg_res["pert_spec"],
        "scored_tokens": int(sum(int(x) for x in qbg_res["n_scored_by_row"])),
        "exp_dkl_by_layer": {str(k): round(v, 10) for k, v in sorted(exp_dkl.items())},
        "dense_dkl_by_layer": {str(k): round(v, 10) for k, v in sorted(dense_dkl.items())},
    }
    doc = fuse_qbg_direct_and_fisher(
        exp_dkl, dense_dkl, fisher_res["document"], list(info["units"]),
        n_layers=int(info["n_layers"]), depth_rebalance_beta=depth_rebalance_beta, qbg_meta=qbg_meta,
        pert_spec=qbg_res["pert_spec"], bg_spec=qbg_res["bg_spec"],
    )
    target_p = out_path / "sensitivity.json"
    atomic_write_json(target_p, doc, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(target_p), "document": doc}


def merge_looped_hybrid_shards(
    shard_inputs: list[str | Path], out_dir: Path | str, *, model_dir: Path | str | None = None,
    record_shares: bool = False,
) -> dict[str, Any]:
    """Merge multi-GPU looped-hybrid shards (exact QBG row merge + Fisher shard merge + fusion).

    ``model_dir``: where the model lies on this machine, if not at the path shard 0 was computed with.
    """
    docs: list[dict[str, Any]] = []
    for raw in shard_inputs:
        p = Path(raw)
        if p.is_dir():
            cands = sorted(p.glob("hybrid_shard_*_of_*.json"))
            if not cands:
                raise FisherSensitivityError(f"merge_looped_hybrid_shards: no hybrid shard JSON found in {p}")
            p = cands[0]
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise FisherSensitivityError(f"merge_looped_hybrid_shards: unreadable {p}: {e}") from None
        if not isinstance(doc, dict) or doc.get("schema") != LOOPED_HYBRID_SHARD_SCHEMA:
            raise FisherSensitivityError(f"merge_looped_hybrid_shards: {p} has unexpected schema")
        # A shard folder copied from another machine brings its fisher shard along.
        beside = p.parent / "fisher" / Path(str(doc["fisher_shard_path"])).name
        if beside.is_file():
            doc["fisher_shard_path"] = str(beside)
        docs.append(doc)
    if not docs:
        raise FisherSensitivityError("merge_looped_hybrid_shards: no shard files provided")

    docs.sort(key=lambda d: int(d.get("shard", 0)))
    ref = docs[0]
    n_expected = int(ref.get("num_shards") or len(docs))
    seen_ids = [int(d.get("shard", -1)) for d in docs]
    if seen_ids != list(range(n_expected)):
        raise FisherSensitivityError(f"merge_looped_hybrid_shards: expected shards 0..{n_expected - 1}, got {seen_ids}")

    run = [
        {
            **{k: d.get(k) for k in ("shard", "num_shards", "shards_here", "model_sha256", "depth_rebalance_beta")},
            **{k: d["qbg"].get(k) for k in ("seed", "n_layers", "qbg_max_tokens", "bg_spec", "pert_spec", "stream_batch_by_rows")},
            "rows": len(d["qbg"].get("row_global_ids") or []),
        }
        for d in docs
    ]
    check_same_run(
        run, what="merge_looped_hybrid_shards", sizes=("stream_batch_by_rows",),
        content=("model_sha256", "depth_rebalance_beta", "seed", "n_layers", "qbg_max_tokens", "bg_spec", "pert_spec"),
    )
    model_path = Path(str(model_dir if model_dir is not None else ref["model"]))
    if model_dir is not None and ref.get("model_sha256") and model_content_id(model_path) != ref["model_sha256"]:
        raise FisherSensitivityError(f"merge_looped_hybrid_shards: {model_path} is not the model of the shards")
    model_settings = ref.get("model_settings")
    depth_beta = float(ref.get("depth_rebalance_beta", DEFAULT_LOOPED_HYBRID_DEPTH_BETA))
    n_layers = int(ref["qbg"]["n_layers"])

    # Merge QBG rows in deterministic row_global_id order
    row_recs: list[tuple[int, int, int]] = []
    for di, d in enumerate(docs):
        for loc_r, gid in enumerate(d["qbg"].get("row_global_ids") or []):
            row_recs.append((int(gid), di, loc_r))
    row_recs.sort(key=lambda t: t[0])
    if len({t[0] for t in row_recs}) != len(row_recs):
        raise FisherSensitivityError("merge_looped_hybrid_shards: duplicate QBG row_global_ids across shards")
    if [t[0] for t in row_recs] != list(range(len(row_recs))):
        raise FisherSensitivityError("merge_looped_hybrid_shards: incomplete QBG row coverage across shards")

    all_streams = sorted({sn for d in docs for sn in (d["qbg"].get("stream_kl_sums") or {}).keys()})
    merged_kl_sums: dict[str, list[float]] = {sn: [] for sn in all_streams}
    merged_nsc: list[int] = []
    for _gid, di, loc_r in row_recs:
        q = docs[di]["qbg"]
        merged_nsc.append(int(q["n_scored_by_row"][loc_r]))
        for sn in all_streams:
            merged_kl_sums[sn].append(float(q["stream_kl_sums"][sn][loc_r]))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    shares = expert_contrib.merged([d["fisher_shard_path"] for d in docs], required=record_shares)   # written at the end
    fisher_merged = merge_fisher_shards([d["fisher_shard_path"] for d in docs], out_path / "fisher")
    from fitq.convert import expert_fired
    expert_fired.merge([d["fisher_shard_path"] for d in docs], lambda m: print(f"[fitq looped_hybrid_sens] {m}", flush=True))
    info = inspect_model(model_path, model_settings=model_settings, fmt="2.0")
    exp_dkl, dense_dkl = _aggregate_qbg_layer_scores(merged_kl_sums, merged_nsc, n_layers)
    qbg_meta = {
        "rows": int(len(row_recs)),
        "max_tokens": int(ref["qbg"]["qbg_max_tokens"]),
        "bg_spec": ref["qbg"]["bg_spec"],
        "pert_spec": ref["qbg"]["pert_spec"],
        "scored_tokens": int(sum(merged_nsc)),
        "exp_dkl_by_layer": {str(k): round(v, 10) for k, v in sorted(exp_dkl.items())},
        "dense_dkl_by_layer": {str(k): round(v, 10) for k, v in sorted(dense_dkl.items())},
    }
    doc = fuse_qbg_direct_and_fisher(
        exp_dkl, dense_dkl, fisher_merged["document"], list(info["units"]),
        n_layers=n_layers, depth_rebalance_beta=depth_beta, qbg_meta=qbg_meta,
        pert_spec=ref["qbg"]["pert_spec"], bg_spec=ref["qbg"]["bg_spec"],
    )
    target_p = out_path / "sensitivity.json"
    expert_contrib.publish(out_path, shares)    # nothing above refused: the shares, then the result they belong to
    atomic_write_json(target_p, doc, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(target_p), "document": doc}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Looped-architecture QBG-16 direct + 1-Bwd Fisher hybrid sensitivity.")
    p.add_argument("--model", default=None)
    p.add_argument("--text", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda", type=maths_device)
    p.add_argument("--format", default="2.0", choices=("2.0", "2.0-dev"))
    p.add_argument("--model-settings", default=None)
    p.add_argument("--max-rows", type=int, default=DEFAULT_ROWS)
    p.add_argument("--max-tokens", default=str(DEFAULT_MAX_TOKENS))
    p.add_argument("--probes", type=int, default=DEFAULT_PROBES)
    p.add_argument("--ref-spec", default=DEFAULT_REF_SPEC)
    p.add_argument("--within-layer-mode", default=DEFAULT_WITHIN_LAYER_MODE)
    p.add_argument("--eb-k0", type=float, default=DEFAULT_EB_K0)
    p.add_argument("--qbg-rows", type=int, default=DEFAULT_QBG_ROWS)
    p.add_argument("--qbg-max-tokens", type=int, default=DEFAULT_QBG_MAX_TOKENS)
    p.add_argument("--depth-rebalance-beta", type=float, default=DEFAULT_LOOPED_HYBRID_DEPTH_BETA)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", default=None)
    p.add_argument("--shards-here", type=int, default=None, metavar="K",
                   help="Shards that run on this machine and share its memory (default: all; pass the same K on every machine)")
    p.add_argument("--merge", nargs="+", default=None)
    p.add_argument("--max-host-ram", type=int, default=None)
    p.add_argument("--single-node", action="store_true")
    p.add_argument("--offload-experts", default="auto", choices=("auto", "always", "never"))
    p.add_argument("--offload-expert-chunk", type=int, default=None)
    p.add_argument("--expert-source", default="auto", choices=("auto", "mmap", "copy"))
    p.add_argument("--record-shares", action="store_true",
                   help="Also write clean_dead_contrib.safetensors (each expert neuron's largest share of its expert's "
                        "output on routed tokens, for 'fitq convert --clean-dead empirical')")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.merge:
            res = merge_looped_hybrid_shards(a.merge, a.out, model_dir=a.model, record_shares=a.record_shares)
            print(f"[fitq looped_hybrid_sens] merged -> {res['path']}", flush=True)
            return 0
        if not a.model or not a.text:
            raise FisherSensitivityError("--model and --text are required unless --merge is passed")
        mt: int | str = int(a.max_tokens) if str(a.max_tokens).strip().isdigit() else str(a.max_tokens)
        res = run_looped_hybrid_sensitivity(
            a.model, a.text, a.out, device=a.device, model_settings=a.model_settings,
            max_rows=a.max_rows, max_tokens=mt, n_probes=a.probes, ref_spec=a.ref_spec,
            within_layer_mode=a.within_layer_mode, eb_k0=a.eb_k0,
            qbg_rows=a.qbg_rows, qbg_max_tokens=a.qbg_max_tokens,
            depth_rebalance_beta=a.depth_rebalance_beta, seed=a.seed, shard=a.shard, shards_here=a.shards_here,
            offload_experts=a.offload_experts, offload_expert_chunk=a.offload_expert_chunk,
            expert_source=a.expert_source, max_host_ram_bytes=a.max_host_ram, single_node=a.single_node,
            record_shares=a.record_shares,
        )
        print(f"[fitq looped_hybrid_sens] wrote {res['path']}", flush=True)
        return 0
    except (FisherSensitivityError, ValueError, OSError) as e:
        print(f"fitq looped_hybrid_sens: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
