# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Smart MoE zero-sensitivity 1-pass routing+energy capture and width-prior helpers (FITQ 2.0-dev).

Captures per-domain routed token counts (``route_counts``) and routed output perturbation energy
(``routed_energy``) in a single clean forward pass, then pairs them with the universal
``exp(beta * (d - 0.5))`` depth prior and bitrate-matched dense priors inside ``automap.generate``
(Exp 6B global per-expert solver) — skipping the multi-point sensitivity sweep cleanly.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import rules
from fitq.budget.inspect_model import AllocUnit, inspect_model
from fitq.convert.runtime.atomic import atomic_write_json

ROUTE_STATS_FORMAT = "fitq-route-stats/1"
ROUTE_STATS_SHARD_FORMAT = "fitq-route-stats-shard/1"
SMART_MOE_ALLOCATION_SOURCE = "smart_moe_route_energy"
SMART_MOE_BALANCED_MIN_BPW: float = 1.75
DEFAULT_ROUTE_MAX_ROWS: int = 128
DEFAULT_ROUTE_MAX_TOKENS: int = 2048


def depth_prior_by_layer(n_layers: int, *, beta: float = 1.2) -> dict[int, float]:
    """Unit-geometric-mean normalized depth prior ``exp(beta * (d - 0.5))`` across ``0..n_layers-1``."""
    n = max(1, int(n_layers))
    if n == 1 or abs(float(beta)) <= 1e-12:
        return {l: 1.0 for l in range(n)}
    b = float(beta)
    raw = [b * (float(l) / float(n - 1) - 0.5) for l in range(n)]
    mean_log = sum(raw) / float(n)
    return {l: float(math.exp(raw[l] - mean_log)) for l in range(n)}


def smart_moe_dense_prior_width(u: AllocUnit, target_bpw: float, *, prefer_speed: bool = False) -> str:
    """Clean zero-sensitivity dense role prior width for FITQ 2.0-dev Smart MoE."""
    role = str(u.role)
    if role in rules.PLAIN8_PINNED_ROLES or role == "lm_head":
        return "8"
    uid_low = str(u.uid).lower()
    b = float(target_bpw)
    is_la_out = ("out_proj" in uid_low) or ("o_proj" in uid_low)
    if b >= 4.25:
        hi = "fq6" if prefer_speed else "8"
        if role == "linear_attn":
            return hi if is_la_out else "fq6"
        return hi
    if b >= 2.75:
        if role == "linear_attn":
            return "fq6" if is_la_out else "fq5"
        return "fq6"
    if b >= 1.75:
        if role == "linear_attn":
            return "fq5" if is_la_out else "fq4"
        return "fq5"
    if role == "linear_attn":
        return "fq4" if is_la_out else "fq3p5"
    return "fq4"


def apply_smart_moe_dense_priors(
    solve_units: list[AllocUnit],
    allowed: dict[str, tuple[str, ...]],
    *,
    target_bpw: float,
    target_solve_bytes: float,
    eff_role_widths: dict[str, tuple[str, ...]] | None = None,
    prefer_speed: bool = False,
) -> dict[str, tuple[str, ...]]:
    """Pin un-overridden dense units to Smart MoE clean priors when budget-feasible."""
    rw = eff_role_widths or {}
    pinned = dict(allowed)
    for u in solve_units:
        if u.is_expert or u.role in rules.PLAIN8_PINNED_ROLES or u.role == "lm_head" or u.role in rw:
            continue
        w_p = smart_moe_dense_prior_width(u, target_bpw, prefer_speed=prefer_speed)
        if w_p in allowed.get(u.uid, ()):
            pinned[u.uid] = (w_p,)
        else:
            pinned[u.uid] = (w_p,)
    exp_floor = rw["experts"][0] if (rw.get("experts")) else "fq0p5"
    min_b = sum(
        u.storage_bytes(exp_floor if u.is_expert else pinned[u.uid][0])
        for u in solve_units
    )
    if min_b <= float(target_solve_bytes) + 1e-6:
        return pinned
    return dict(allowed)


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
        e_dn_acc.reshape(-1).scatter_add_(0, flat_key, dn_all)
        e_gu_acc.reshape(-1).scatter_add_(0, flat_key, gu_all_e)
        cnt_acc.reshape(-1).scatter_add_(0, flat_key, torch.ones_like(flat_key, dtype=torch.int64))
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
        e_dn_acc[e_i].scatter_add_(0, d_vec, dn_e)
        e_gu_acc[e_i].scatter_add_(0, d_vec, gu_e)
        cnt_acc[e_i].scatter_add_(0, d_vec, torch.ones_like(d_vec, dtype=torch.int64))
        a0 += c


def _parse_shard_spec(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 0, 1
    parts = str(spec).strip().split("/")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        raise ValueError(f"--shard {spec!r}: expected I/N (e.g. 0/2)")
    i, n = int(parts[0]), int(parts[1])
    if n < 1 or not (0 <= i < n):
        raise ValueError(f"--shard {spec!r}: expected 0 <= I < N")
    return i, n


@torch.no_grad()
def capture_route_energy(
    model_dir: Path | str,
    text_dir: Path | str,
    out_dir: Path | str,
    *,
    device: str = "cuda",
    model_settings: str | None = None,
    max_rows: int = DEFAULT_ROUTE_MAX_ROWS,
    max_tokens: int = DEFAULT_ROUTE_MAX_TOKENS,
    shard: str | None = None,
    offload_experts: str = "auto",
    offload_expert_chunk: int | None = None,
    expert_source: str = "auto",
) -> dict[str, Any]:
    """Run a single clean forward pass to capture per-domain MoE ``route_counts`` and ``routed_energy``."""
    from fitq.budget.sens_clean import _load_calib_tokens_stratified_plan
    from fitq.convert.arch import load_arch
    from fitq.convert.runner import (
        LayerPrefetcher,
        RoutingTap,
        arch_schedule_info,
        extract_experts_inputs,
        free_cuda_mem,
        ple_ctx,
        proportional_vram_reserve_gib,
        run_app,
        vram_budget_bytes,
    )

    model_path, text_path, out_path = Path(model_dir), Path(text_dir), Path(out_dir)
    sh_idx, sh_num = _parse_shard_spec(shard)
    info = inspect_model(model_path, model_settings=model_settings, fmt="2.0-dev")
    n_layers = int(info["n_layers"])
    n_experts = int(info.get("n_experts") or 0)
    if not info.get("is_moe") or n_experts <= 1:
        raise ValueError(f"fitq.budget.smart_moe requires an MoE model (got is_moe={info.get('is_moe')}, n_experts={n_experts})")

    ids, row_domains, _kl_i, _ex_i, _ex_d, _ex_idx, _km, _ks, valid_mask, _ex_vm = _load_calib_tokens_stratified_plan(
        text_path, max_rows=int(max_rows), max_tokens=int(max_tokens),
        route_rows=None, model_dir=model_path, return_kl_mask=True, return_valid_mask=True,
    )
    B_all, S = int(ids.shape[0]), int(ids.shape[1])
    domains = sorted(set(row_domains))
    dom_to_idx = {d: i for i, d in enumerate(domains)}

    if sh_num > 1:
        r0 = (sh_idx * B_all) // sh_num
        r1 = ((sh_idx + 1) * B_all) // sh_num
        ids = ids[r0:r1].contiguous()
        row_domains = list(row_domains[r0:r1])
        valid_mask = valid_mask[r0:r1].contiguous() if valid_mask is not None else None
    B = int(ids.shape[0])

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    route_counts: dict[str, dict[str, list[int]]] = {d: {} for d in domains}
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] = {
        sec: {d: {} for d in domains} for sec in ("gate_up", "down", "counts")
    }
    has_energy = False

    if B > 0:
        arch = prefetcher = own_pool = None
        try:
            arch = load_arch(
                str(model_path), str(dev), dtype, settings=model_settings,
                offload_experts=offload_experts, offload_expert_chunk=offload_expert_chunk,
                expert_source=expert_source,
            )
            arch.expert_taps_alloc = False
            if getattr(arch, "ck", None) is not None and hasattr(arch.ck, "drop_read_cache"):
                arch.ck.drop_read_cache = True
            if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
                own_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="smoe-ck-read")
                arch.read_pool = own_pool
            sched_info = arch_schedule_info(arch, n_layers=n_layers)
            sched, is_looped, has_history = sched_info.sched, sched_info.is_looped, sched_info.has_history
            prefetcher = LayerPrefetcher(
                arch, dev=dev, raw_cache_cap_bytes=0,
                vram_reserve_gib=proportional_vram_reserve_gib(dev, max_gib=12.0, frac=0.25),
            )
            tok_target = (16384 if vram_budget_bytes(dev, reserve_gib=4.0) >= (16 << 30) else 8192) if dev.type == "cuda" else 4096
            row_bs = max(1, min(B, tok_target // max(1, S)))

            h_embed = torch.cat(
                [(arch.history_out(eb) if has_history else eb).detach().cpu()
                 for r0 in range(0, B, row_bs) for eb in (arch.embed(ids[r0 : min(B, r0 + row_bs)]),)],
                dim=0,
            )
            hist: dict[int, torch.Tensor] = {0: h_embed} if has_history else {}
            h_cur: torch.Tensor | None = None if has_history else h_embed

            for app_idx, (l, _p) in enumerate(sched):
                nxt_l = sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None
                with ple_ctx(arch, [l], ids, max_bytes=None):
                    layer_mod = prefetcher.build(l, nxt_l)
                    ex_mod = arch.experts(layer_mod) if hasattr(arch, "experts") else None
                    has_fused = (
                        ex_mod is not None
                        and isinstance(getattr(ex_mod, "gate_up_proj", None), torch.Tensor)
                        and ex_mod.gate_up_proj.ndim == 3
                        and isinstance(getattr(ex_mod, "down_proj", None), torch.Tensor)
                        and ex_mod.down_proj.ndim == 3
                    )
                    cnt_acc = e_dn_acc = e_gu_acc = w_dn_col_e = None
                    hook_h = rtap = None
                    cur_dom_ids: list[int] = []
                    cur_vm_box: list[torch.Tensor | None] = [None]

                    if has_fused:
                        has_energy = True
                        inter_dim = int(ex_mod.down_proj.shape[-1])
                        w_dn_d = ex_mod.down_proj.data
                        w_dn_col_e = (
                            torch.stack([w_dn_d[e_i].float().pow(2).sum() for e_i in range(n_experts)]).to(dev)
                            / float(max(1, inter_dim))
                            if w_dn_d.device.type == "cpu"
                            else w_dn_d.float().pow(2).sum(dim=(1, 2)) / float(max(1, inter_dim))
                        )
                        cnt_acc = torch.zeros((n_experts, len(domains)), dtype=torch.int64, device=dev)
                        e_dn_acc = torch.zeros((n_experts, len(domains)), dtype=torch.float64, device=dev)
                        e_gu_acc = torch.zeros((n_experts, len(domains)), dtype=torch.float64, device=dev)

                        def _pre_ex(_m, args, kwargs):
                            xh, ti, tw = extract_experts_inputs(args, kwargs)
                            if xh is not None and ti is not None and tw is not None:
                                _accumulate_free_routing_energy(
                                    ex_mod, xh, ti, tw, cur_dom_ids, n_experts,
                                    cnt_acc, e_dn_acc, e_gu_acc, w_dn_col_e, valid_mask=cur_vm_box[0],
                                )
                        hook_h = ex_mod.register_forward_pre_hook(_pre_ex, with_kwargs=True)
                    elif ex_mod is not None:
                        rtap = RoutingTap(arch, layer_mod)

                    out_chunks: list[torch.Tensor] = []
                    try:
                        for c0 in range(0, B, row_bs):
                            c1 = min(B, c0 + row_bs)
                            vm_c = valid_mask[c0:c1] if valid_mask is not None else None
                            cur_dom_ids[:] = [dom_to_idx[row_domains[i]] for i in range(c0, c1)]
                            cur_vm_box[0] = vm_c
                            if rtap is not None:
                                rtap.reset_chunk()
                            if has_history:
                                need = sorted({j for js in arch.history_refs(app_idx).values() for j in js})
                                xb = arch.history_pack(app_idx, {j: hist[j][c0:c1].to(dev, dtype) for j in need})
                            else:
                                assert h_cur is not None
                                xb = h_cur[c0:c1].to(dev, dtype)
                            yb = run_app(arch, layer_mod, l, xb, ids[c0:c1], app_idx, is_looped)
                            yb_out = arch.history_out(yb) if has_history else yb
                            out_chunks.append(yb_out.detach().cpu())
                            if rtap is not None:
                                rtap.accumulate(route_counts, l, row_domains[c0:c1], n_experts, valid_mask=vm_c)
                            del xb, yb, yb_out
                    finally:
                        if hook_h is not None:
                            hook_h.remove()
                        if rtap is not None:
                            rtap.remove()

                    y_cat = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)
                    if has_history:
                        hist[app_idx + 1] = y_cat
                    else:
                        h_cur = y_cat

                    if has_fused and cnt_acc is not None and e_dn_acc is not None and e_gu_acc is not None:
                        cnt_c = cnt_acc.cpu().tolist()
                        dn_c = e_dn_acc.cpu().tolist()
                        gu_c = e_gu_acc.cpu().tolist()
                        ls = str(l)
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
                    del layer_mod, cnt_acc, e_dn_acc, e_gu_acc, w_dn_col_e, out_chunks
                gc.collect()
                if dev.type == "cuda":
                    free_cuda_mem(dev, collect_gc=False)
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

    out_path.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "format": ROUTE_STATS_SHARD_FORMAT if sh_num > 1 else ROUTE_STATS_FORMAT,
        "fitq_format": "2.0-dev",
        "model": str(model_path),
        "rows": int(B),
        "seq_len": int(S),
        "n_layers": int(n_layers),
        "n_experts": int(n_experts),
        "domains": domains,
        "route_counts": route_counts,
        "routed_energy": routed_energy if has_energy else None,
    }
    if sh_num > 1:
        doc["shard"] = int(sh_idx)
        doc["num_shards"] = int(sh_num)
        fname = f"shard_{sh_idx}_of_{sh_num}.json"
    else:
        fname = "route_stats.json"
    target_p = out_path / fname
    atomic_write_json(target_p, doc, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(target_p), "document": doc}


def merge_route_stats(shard_inputs: list[str | Path], out_dir: Path | str) -> dict[str, Any]:
    """Deterministically sum sharded ``route_counts`` and ``routed_energy`` into ``out_dir/route_stats.json``."""
    docs: list[dict[str, Any]] = []
    for raw in shard_inputs:
        p = Path(raw)
        if p.is_dir():
            cands = sorted(p.glob("shard_*_of_*.json")) or sorted(p.glob("*.json"))
            if not cands:
                raise FileNotFoundError(f"merge_route_stats: no shard JSON found in {p}")
            p = cands[0]
        docs.append(json.loads(p.read_text(encoding="utf-8")))
    if not docs:
        raise ValueError("merge_route_stats: no shard files provided")

    base = docs[0]
    domains = sorted({d for doc in docs for d in (doc.get("domains") or [])})
    rc_out: dict[str, dict[str, list[int]]] = {d: {} for d in domains}
    re_out: dict[str, dict[str, dict[str, list[float | int]]]] = {
        sec: {d: {} for d in domains} for sec in ("gate_up", "down", "counts")
    }
    has_re = False
    tot_rows = 0
    for doc in docs:
        tot_rows += int(doc.get("rows") or 0)
        for d, by_l in (doc.get("route_counts") or {}).items():
            for ls, vec in (by_l or {}).items():
                prev = rc_out.setdefault(d, {}).get(str(ls))
                cur = [int(x) for x in vec]
                rc_out[d][str(ls)] = [a + b for a, b in zip(prev, cur)] if prev else cur
        re_d = doc.get("routed_energy")
        if isinstance(re_d, dict):
            has_re = True
            for sec in ("gate_up", "down", "counts"):
                for d, by_l in (re_d.get(sec) or {}).items():
                    for ls, vec in (by_l or {}).items():
                        prev = re_out[sec].setdefault(d, {}).get(str(ls))
                        cur = [int(x) if sec == "counts" else float(x) for x in vec]
                        re_out[sec][d][str(ls)] = [a + b for a, b in zip(prev, cur)] if prev else cur

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    merged = {
        "format": ROUTE_STATS_FORMAT,
        "fitq_format": "2.0-dev",
        "model": base.get("model"),
        "rows": int(tot_rows),
        "seq_len": int(base.get("seq_len") or 0),
        "n_layers": int(base.get("n_layers") or 0),
        "n_experts": int(base.get("n_experts") or 0),
        "domains": domains,
        "route_counts": rc_out,
        "routed_energy": re_out if has_re else None,
    }
    target_p = out_path / "route_stats.json"
    atomic_write_json(target_p, merged, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(target_p), "document": merged}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fitq.budget.smart_moe", description=__doc__)
    p.add_argument("--model", default=None)
    p.add_argument("--text", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--model-settings", default=None)
    p.add_argument("--max-rows", type=int, default=DEFAULT_ROUTE_MAX_ROWS)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_ROUTE_MAX_TOKENS)
    p.add_argument("--shard", default=None, metavar="I/N")
    p.add_argument("--merge", nargs="+", default=None, metavar="SHARD")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"])
    p.add_argument("--offload-expert-chunk", type=int, default=None)
    p.add_argument("--expert-source", default="auto", choices=["auto", "mmap", "copy"])
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.merge:
            res = merge_route_stats(a.merge, a.out)
            print(f"[fitq smart_moe] merged {len(a.merge)} route shards ({res['document']['rows']} rows) -> {res['path']}", flush=True)
            return 0
        if not a.model or not a.text:
            raise ValueError("--model and --text are required unless --merge is given")
        res = capture_route_energy(
            a.model, a.text, a.out, device=a.device, model_settings=a.model_settings,
            max_rows=a.max_rows, max_tokens=a.max_tokens, shard=a.shard,
            offload_experts=a.offload_experts, offload_expert_chunk=a.offload_expert_chunk,
            expert_source=a.expert_source,
        )
        print(f"[fitq smart_moe] captured 1-pass route+energy ({res['document']['rows']} rows) -> {res['path']}", flush=True)
        return 0
    except Exception as e:
        print(f"fitq smart_moe: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main
    run_stage_main(main)
