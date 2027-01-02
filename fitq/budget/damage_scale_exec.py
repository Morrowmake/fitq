# SPDX-License-Identifier: Apache-2.0
"""Forward execution, chunked expert streaming, looped reapply, and allocated sigma_l helpers for ``fitq damage-scale``."""
from __future__ import annotations

from collections import defaultdict
import contextlib
import math
from pathlib import Path
import tempfile
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget.inspect_model import AllocUnit
from fitq.budget.probe_math import (
    PROBE_SPECS_20,
    _rotated_standin_2d_multi,
    _rotated_standin_3d_multi,
)
from fitq.budget.rules import SENS_WIDTH_ALIAS, WIDTH_ORDER
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.compat import mem_get_info


def _say(msg: str) -> None:
    print(f"[fitq damage-scale] {msg}", flush=True)


@torch.no_grad()
def _run_layer_rows(
    arch: Any,
    lmod: nn.Module,
    l_i: int,
    h_in: torch.Tensor,
    h_out: torch.Tensor,
    cal_ids: torch.Tensor,
    cal_lens: list[int],
    app_idx: int,
    is_looped: bool,
    fwd_bs_box: list[int],
) -> None:
    """Run ``lmod`` over one branch ``h_in -> h_out`` in ``fwd_bs`` row chunks with OOM halving."""
    n_cal = int(h_in.shape[0])
    while True:
        bs = fwd_bs_box[0]
        try:
            for i in range(0, n_cal, bs):
                j = min(n_cal, i + bs)
                Si = max(cal_lens[i:j])
                yb = (
                    arch.run_layer(lmod, l_i, h_in[i:j, :Si], cal_ids[i:j, :Si], app=app_idx)
                    if is_looped
                    else arch.run_layer(lmod, l_i, h_in[i:j, :Si], cal_ids[i:j, :Si])
                )
                h_out[i:j, :Si].copy_(yb)
            return
        except torch.cuda.OutOfMemoryError:
            if bs <= 1:
                raise
            torch.cuda.empty_cache()
            new_bs = max(1, bs // 2)
            _say(f"OOM at L{l_i:02d} fwd_bs={bs}; retrying with fwd_bs={new_bs}")
            fwd_bs_box[0] = new_bs


@torch.no_grad()
def _advance_branches_batched(
    *,
    arch: Any,
    lmod: nn.Module,
    l_i: int,
    branches: list[tuple[str, torch.Tensor]],
    cal_ids: torch.Tensor,
    cal_lens: list[int],
    app_idx: int,
    is_looped: bool,
    fwd_bs_box: list[int],
    arm_batch_box: list[int],
    dev: torch.device,
) -> None:
    """Advance ``branches`` through clean ``lmod``, packing up to ``arm_batch`` branches per GPU call.

    Branches may live on GPU VRAM or pinned host RAM; host-resident branches are transferred
    asymmetrically in bounded ``arm_batch`` packs so peak GPU scratch stays strictly bounded while
    amortizing layer-weight reads across packed branches.
    """
    if not branches:
        return
    if getattr(lmod, "_fitq_noop_passthrough", False):
        return
    n_cal = int(cal_ids.shape[0])
    s_max = int(cal_ids.shape[1])

    idx = 0
    while idx < len(branches):
        k_pack = max(1, min(int(arm_batch_box[0]), len(branches) - idx))
        bs = max(1, min(int(fwd_bs_box[0]), n_cal))
        if k_pack == 1:
            _name, h_buf = branches[idx]
            on_cpu = h_buf.device.type != dev.type
            h_dev = h_buf.to(dev, non_blocking=on_cpu) if on_cpu else h_buf
            h_tmp = torch.empty_like(h_dev)
            _run_layer_rows(arch, lmod, l_i, h_dev, h_tmp, cal_ids, cal_lens, app_idx, is_looped, fwd_bs_box)
            if on_cpu:
                h_buf.copy_(h_tmp, non_blocking=False)
                del h_dev, h_tmp
            else:
                h_buf.copy_(h_tmp)
                del h_tmp
            idx += 1
            continue

        pack = branches[idx : idx + k_pack]
        try:
            for i in range(0, n_cal, bs):
                j = min(n_cal, i + bs)
                Si = max(cal_lens[i:j])
                r_cnt = j - i
                x_parts = []
                for _nm, hb in pack:
                    sl = hb[i:j, :Si]
                    x_parts.append(sl.to(dev, non_blocking=(sl.device.type == "cpu")) if sl.device != dev else sl)
                x_cat = torch.cat(x_parts, dim=0)
                ids_cat = cal_ids[i:j, :Si].repeat(k_pack, 1)
                y_cat = (
                    arch.run_layer(lmod, l_i, x_cat, ids_cat, app=app_idx)
                    if is_looped
                    else arch.run_layer(lmod, l_i, x_cat, ids_cat)
                )
                for b_k in range(k_pack):
                    y_k = y_cat[b_k * r_cnt : (b_k + 1) * r_cnt]
                    dst_buf = pack[b_k][1]
                    if dst_buf.device == dev:
                        dst_buf[i:j, :Si].copy_(y_k)
                    else:
                        dst_buf[i:j, :Si].copy_(y_k.to(dst_buf.device, non_blocking=False))
                    if Si < s_max:
                        dst_buf[i:j, Si:].zero_()
                del x_parts, x_cat, ids_cat, y_cat
            idx += k_pack
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
            if k_pack <= 1 and not is_oom:
                raise
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            new_k = max(1, k_pack // 2)
            _say(
                f"L{l_i:02d}: reducing arm_batch {k_pack} -> {new_k} "
                f"({'OOM' if is_oom else type(exc).__name__})"
            )
            arm_batch_box[0] = new_k
            if k_pack == 1 and is_oom and fwd_bs_box[0] > 1:
                fwd_bs_box[0] = max(1, fwd_bs_box[0] // 2)
            elif k_pack == 1:
                raise


def _choose_wavefront_capacities(
    *,
    dev: torch.device,
    branch_bytes: int,
    max_layer_bf16_b: int,
    max_wavefront_gib: float | None,
    max_host_ram_bytes: int | None,
) -> tuple[int, int]:
    """Return ``(gpu_slots, total_wavefront_slots)`` keeping VRAM and host RAM strictly bounded."""
    from fitq.convert.runner import available_host_ram_bytes

    b_sz = max(1, int(branch_bytes))
    if dev.type != "cuda" or not torch.cuda.is_available():
        host_b = available_host_ram_bytes(fallback=(8 << 30), max_host_ram_bytes=max_host_ram_bytes) or (8 << 30)
        cap_b = int(min(host_b * 0.4, (max_wavefront_gib or 8.0) * float(1 << 30)))
        slots = max(4, min(64, cap_b // b_sz))
        return slots, slots

    free_b, total_b = mem_get_info(dev)
    # Reserve generous headroom for active layer weights + streaming/chunked 3D stand-in + packed forward scratch
    reserve_b = max(int(16 << 30), int(1.35 * max_layer_bf16_b) + int(14 << 30), int(total_b * 0.35))
    avail_vram = max(0, int(free_b) - reserve_b)
    if max_wavefront_gib is not None and float(max_wavefront_gib) > 0.0:
        gpu_budget_b = min(avail_vram, int(float(max_wavefront_gib) * float(1 << 30)))
    else:
        gpu_budget_b = int(avail_vram * 0.58)
    gpu_slots = max(0, gpu_budget_b // b_sz)

    # Stay 100% GPU-resident when VRAM holds >= 24 branches (avoids PCIe branch bounce); spill only on tighter cards
    host_b = available_host_ram_bytes(fallback=0, max_host_ram_bytes=max_host_ram_bytes) or 0
    host_budget_b = max(0, int(host_b * 0.35) - int(12 << 30))
    cpu_slots = max(0, min(48, host_budget_b // b_sz)) if (gpu_slots < 24 and host_budget_b > b_sz) else 0
    total_slots = max(4, gpu_slots + cpu_slots)
    return gpu_slots, total_slots


@torch.no_grad()
def _score_final_hiddens(
    *,
    arch: Any,
    clean_fin: torch.Tensor,
    arms_fin: dict[str, torch.Tensor],
    W_head: torch.Tensor,
    dev: torch.device,
    error_cls: type[Exception] = ValueError,
    logit_chunk: int = 512,
    arm_pack: int = 0,
) -> dict[str, float]:
    """Compute exact FP32/FP64 forward KL ``KL(P_clean || P_pert)`` via batched ``lm_head`` GEMM and in-place reduction.

    Packs up to ``arm_pack`` branches per ``arch.logits`` call (amortizing ``W_head`` HBM reads across
    branches), computes ``log_q``, ``log_p - log_q``, and ``p * (log_p - log_q)`` in-place on the
    transient logit buffer (zero extra full-vocab allocations), accumulates per-branch KL and finiteness
    flags on ``dev`` with zero inner-loop host syncs, and auto-halves ``arm_pack`` / ``logit_chunk`` on OOM.
    """
    n_tot = int(clean_fin.shape[0])
    arm_names = list(arms_fin.keys())
    n_arms = len(arm_names)
    if n_tot == 0 or n_arms == 0:
        return {}

    vocab_sz = max(1, int(W_head.shape[0]))
    if int(arm_pack) > 0:
        eff_pack = max(1, min(n_arms, int(arm_pack)))
    else:
        # Target <= ~512 MiB transient FP32 logit pack (e.g. 1024 rows on 128K vocab, 512 rows on 248K vocab)
        target_rows = max(64, min(2048, (128 << 20) // vocab_sz))
        eff_pack = max(1, min(n_arms, 8, max(1, target_rows // max(1, min(n_tot, int(logit_chunk))))))
    eff_chunk = max(1, min(n_tot, int(logit_chunk)))
    if int(arm_pack) <= 0 and eff_pack == 1 and vocab_sz >= 131072 and eff_chunk > 256:
        # Prefer packing 2-4 branches over wider single-branch token chunks to cut W_head reads 2-4x
        eff_chunk = 256
        target_rows = max(64, min(2048, (256 << 20) // vocab_sz))
        eff_pack = max(1, min(n_arms, 8, max(1, target_rows // eff_chunk)))

    while True:
        try:
            kl_sums_dev = torch.zeros(n_arms, dtype=torch.float64, device=dev)
            bad_arms_dev = torch.zeros(n_arms, dtype=torch.bool, device=dev)
            for c0 in range(0, n_tot, eff_chunk):
                c1 = min(n_tot, c0 + eff_chunk)
                c_len = c1 - c0
                tl = arch.logits(clean_fin[c0:c1].to(dev, dtype=W_head.dtype), W_head).float()
                if not torch.isfinite(tl).all():
                    raise error_cls(f"non-finite clean logits at scored token chunk {c0}:{c1}")
                log_p = F.log_softmax(tl, dim=-1)
                p = log_p.exp()
                del tl

                for b0 in range(0, n_arms, eff_pack):
                    b1 = min(n_arms, b0 + eff_pack)
                    k_pack = b1 - b0
                    if k_pack == 1:
                        h_in = arms_fin[arm_names[b0]][c0:c1].to(dev, dtype=W_head.dtype)
                    else:
                        h_in = torch.cat(
                            [arms_fin[arm_names[bi]][c0:c1] for bi in range(b0, b1)], dim=0,
                        ).to(dev, dtype=W_head.dtype)
                    ql_pack = arch.logits(h_in, W_head).float()
                    del h_in
                    if not ql_pack.is_contiguous():
                        ql_pack = ql_pack.contiguous()
                    ql_3d = ql_pack.view(k_pack, c_len, -1)
                    bad_arms_dev[b0:b1] |= (~torch.isfinite(ql_3d)).any(dim=(1, 2))
                    for ki in range(k_pack):
                        ql = ql_3d[ki]
                        lse = torch.logsumexp(ql, dim=-1, keepdim=True)
                        ql.sub_(lse)
                        torch.sub(log_p, ql, out=ql)
                        ql.mul_(p)
                        kl_sums_dev[b0 + ki] += ql.sum(dim=-1, dtype=torch.float64).clamp_min_(0.0).sum()
                    del ql_3d, ql_pack
                del log_p, p

            bad_flags = bad_arms_dev.to("cpu").tolist()
            for bi, is_bad in enumerate(bad_flags):
                if is_bad:
                    raise error_cls(f"non-finite perturbed logits for {arm_names[bi]!r}")
            kl_vals = (kl_sums_dev / float(n_tot)).to("cpu").tolist()
            return {nm: round(float(v), 10) for nm, v in zip(arm_names, kl_vals)}
        except torch.cuda.OutOfMemoryError:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            if eff_pack > 1:
                new_pack = max(1, eff_pack // 2)
                _say(f"OOM in KL scoring (arm_pack={eff_pack}, chunk={eff_chunk}); retrying arm_pack={new_pack}")
                eff_pack = new_pack
            elif eff_chunk > 32:
                new_chunk = max(32, eff_chunk // 2)
                _say(f"OOM in KL scoring (chunk={eff_chunk}); retrying chunk={new_chunk}")
                eff_chunk = new_chunk
            else:
                raise


@torch.no_grad()
def _score_head_widths(
    *,
    arch: Any,
    clean_fin: torch.Tensor,
    W_head: torch.Tensor,
    head_widths: tuple[str, ...],
    seed: int,
    rot_in_max: int | None,
    dev: torch.device,
    error_cls: type[Exception] = ValueError,
    logit_chunk: int = 512,
) -> dict[str, float]:
    """Measure exact forward KL for ``lm_head`` across ``head_widths`` directly on ``clean_fin``."""
    from fitq.budget.sens_clean import _unit_seed

    n_tot = int(clean_fin.shape[0])
    if n_tot == 0 or not head_widths:
        return {}
    specs = [PROBE_SPECS_20[f"{w}_eq"] for w in head_widths]
    h_seed = _unit_seed("head", seed)
    res_list = _rotated_standin_2d_multi(
        W_head, specs, seed=h_seed, rot_out=True, rot_in_max=rot_in_max, chunk_rows=8192,
    )
    q_heads = [r[0] for r in res_list]
    n_w = len(head_widths)
    kl_sums_dev = torch.zeros(n_w, dtype=torch.float64, device=dev)
    bad_w_dev = torch.zeros(n_w, dtype=torch.bool, device=dev)
    for c0 in range(0, n_tot, logit_chunk):
        c1 = min(n_tot, c0 + logit_chunk)
        cf = clean_fin[c0:c1].to(dev, dtype=W_head.dtype)
        tl = arch.logits(cf, W_head).float()
        if not torch.isfinite(tl).all():
            raise error_cls("non-finite clean logits while scoring lm_head")
        log_p = F.log_softmax(tl, dim=-1)
        p = log_p.exp()
        del tl
        for wi, qh in enumerate(q_heads):
            qh_d = qh.to(dev, dtype=W_head.dtype) if (qh.device != dev or qh.dtype != W_head.dtype) else qh
            ql = arch.logits(cf, qh_d).float()
            bad_w_dev[wi] |= (~torch.isfinite(ql)).any()
            lse = torch.logsumexp(ql, dim=-1, keepdim=True)
            ql.sub_(lse)
            torch.sub(log_p, ql, out=ql)
            ql.mul_(p)
            kl_sums_dev[wi] += ql.sum(dim=-1, dtype=torch.float64).clamp_min_(0.0).sum()
            del ql, lse
        del log_p, p
    del q_heads, res_list
    for wi, is_bad in enumerate(bad_w_dev.to("cpu").tolist()):
        if is_bad:
            raise error_cls(f"non-finite lm_head logits at width {head_widths[wi]!r}")
    kl_vals = (kl_sums_dev / float(n_tot)).to("cpu").tolist()
    return {w: round(float(v), 10) for w, v in zip(head_widths, kl_vals)}


@torch.no_grad()
def _extract_scored_final(
    arch: Any,
    h_buf: torch.Tensor,
    cal_lens: list[int],
    row_pos_dev: list[torch.Tensor],
    dev: torch.device,
) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for r, pos_d in enumerate(row_pos_dev):
        if int(pos_d.numel()) == 0:
            continue
        Sr = cal_lens[r]
        hr = h_buf[r : r + 1, :Sr]
        if hr.device != dev:
            hr = hr.to(dev)
        fr = arch.final(hr)[0].index_select(0, pos_d)
        parts.append(fr.to("cpu"))
    return torch.cat(parts, dim=0)


def _resolve_task_params(
    *,
    lmod: nn.Module,
    l_i: int,
    layer_pfx: str,
    task: dict[str, Any],
    st: Any,
    base_seed: int,
    error_cls: type[Exception],
) -> tuple[list[tuple[nn.Parameter, torch.Tensor, int]], int, bool]:
    """Resolve deduplicated parameters, original tensors, and deterministic stand-in seeds for ``task``."""
    from fitq.budget.sens_clean import _unit_seed
    from fitq.convert.runner import resolve_unit_params

    resolved_params: list[tuple[nn.Parameter, torch.Tensor, int]] = []
    seen_pids: set[int] = set()
    max_param_bytes = 0
    has_3d = False
    for u in task["units"]:
        params = resolve_unit_params(
            lmod, l_i, layer_pfx, u.keys, u.role, u.uid, st=st, error_cls=error_cls,
        )
        u_seed = _unit_seed(u.uid, base_seed)
        for p_ord, p in enumerate(params):
            pid = id(p)
            if pid in seen_pids:
                continue
            seen_pids.add(pid)
            W_orig = p.data
            max_param_bytes = max(max_param_bytes, int(W_orig.nbytes))
            has_3d = has_3d or (W_orig.ndim == 3)
            resolved_params.append((p, W_orig, u_seed + p_ord * 17))
    return resolved_params, max_param_bytes, has_3d


def _build_chunk_standins(
    resolved_params: list[tuple[nn.Parameter, torch.Tensor, int]],
    sub_specs: list[tuple[float, float | None]],
    *,
    dev: torch.device,
    rot_in_max: int | None,
) -> list[tuple[nn.Parameter, torch.Tensor, list[torch.Tensor]]]:
    """Build rotated stand-in tensors for one width chunk across ``resolved_params``."""
    param_entries: list[tuple[nn.Parameter, torch.Tensor, list[torch.Tensor]]] = []
    for p, W_orig, p_seed in resolved_params:
        if W_orig.ndim == 3:
            out_dev_3d = W_orig.device
            if dev.type == "cuda" and W_orig.device.type == "cuda":
                free_b, _ = mem_get_info(dev)
                if len(sub_specs) * int(W_orig.nbytes) > int(free_b * 0.45):
                    out_dev_3d = torch.device("cpu")
            q_list = _rotated_standin_3d_multi(
                W_orig, sub_specs, seed=p_seed, rot_out=True, rot_in_max=rot_in_max,
                expert_batch=32, compute_dev=dev, out_dev=out_dev_3d, weights_only=True,
            )
        elif W_orig.ndim == 2:
            q_list = [
                r[0]
                for r in _rotated_standin_2d_multi(
                    W_orig, sub_specs, seed=p_seed, rot_out=True, rot_in_max=rot_in_max, chunk_rows=8192,
                )
            ]
        else:
            q_list = [W_orig.clone() for _ in sub_specs]
        param_entries.append((p, W_orig, q_list))
    return param_entries


@torch.no_grad()
def _spawn_expert_task_streaming(
    *,
    arch: Any,
    lmod: nn.Module,
    ex_mod: nn.Module,
    l_i: int,
    task_id: str,
    p: nn.Parameter,
    W_orig: torch.Tensor,
    p_seed: int,
    widths: tuple[str, ...],
    pair_specs: list[tuple[float, float | None]],
    h_clean: torch.Tensor,
    cal_ids: torch.Tensor,
    cal_lens: list[int],
    app_idx: int,
    is_looped: bool,
    fwd_bs_box: list[int],
    dev: torch.device,
    rot_in_max: int | None,
    alloc_branch_fn: Any,
    expert_capture_cache: dict[str, Any],
    expert_batch: int = 16,
) -> list[tuple[str, torch.Tensor]]:
    """Bit-exact 1-pass chunked RHT expert-streaming spawn across all widths (zero full-size stand-in alloc)."""
    from fitq.budget.probe_math import _rht_signs_batched, _standin_scale_from_stats
    from fitq.convert.families import _apply_expert_gate
    from fitq.convert.hout import _ScatterSeqSum, _gmm
    from fitq.format.hadamard import hadamard_matrix, pow2_block

    is_gate_up = p is getattr(ex_mod, "gate_up_proj", None)
    is_down = p is getattr(ex_mod, "down_proj", None)
    if not (is_gate_up or is_down):
        raise ValueError(f"streaming expert spawn: parameter is neither gate_up_proj nor down_proj on L{l_i:02d}")

    # Capture clean expert inputs once per layer (reused across both gate_up and down tasks)
    if "x_ex" not in expert_capture_cache:
        captured: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        def _pre_cap(_m, args):
            captured.append((args[0].detach(), args[1].detach(), args[2].detach()))

        handle = ex_mod.register_forward_pre_hook(_pre_cap)
        try:
            h_cap_tmp = torch.empty_like(h_clean)
            _run_layer_rows(arch, lmod, l_i, h_clean, h_cap_tmp, cal_ids, cal_lens, app_idx, is_looped, fwd_bs_box)
            del h_cap_tmp
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError(f"streaming expert spawn expected 1 forward call, got {len(captured)}")
        x_ex, top_k_index, top_k_weights = captured[0]
        E_num = int(W_orig.shape[0])
        T, K_top = int(top_k_index.shape[0]), int(top_k_index.shape[1])
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts_t = torch.bincount(flat, minlength=E_num)[:E_num]
        offs_cpu = [0] + torch.cumsum(counts_t, 0).cpu().tolist()
        tok = order // K_top
        pos = torch.argsort(order).view(T, K_top).gather(1, torch.argsort(top_k_index, dim=1))
        x_sorted = x_ex.index_select(0, tok)
        w_sorted = top_k_weights.reshape(-1).index_select(0, order)[:, None]
        expert_capture_cache.update({
            "x_ex": x_ex,
            "top_k_weights": top_k_weights,
            "T": T,
            "K_top": K_top,
            "order": order,
            "counts_t": counts_t,
            "offs_cpu": offs_cpu,
            "tok": tok,
            "pos": pos,
            "x_sorted": x_sorted,
            "w_sorted": w_sorted,
        })

    x_ex = expert_capture_cache["x_ex"]
    top_k_weights = expert_capture_cache["top_k_weights"]
    T = expert_capture_cache["T"]
    K_top = expert_capture_cache["K_top"]
    order = expert_capture_cache["order"]
    counts_t = expert_capture_cache["counts_t"]
    offs_cpu = expert_capture_cache["offs_cpu"]
    tok = expert_capture_cache["tok"]
    pos = expert_capture_cache["pos"]
    x_sorted = expert_capture_cache["x_sorted"]
    w_sorted = expert_capture_cache["w_sorted"]

    E, N, K = int(W_orig.shape[0]), int(W_orig.shape[1]), int(W_orig.shape[2])
    orig_dtype = W_orig.dtype
    M = len(pair_specs)
    use_rot_in = K >= 16 and K % 16 == 0
    use_rot_out = N >= 16 and N % 16 == 0
    b_in = pow2_block(K, rot_in_max) if use_rot_in else 1
    b_out = pow2_block(N, 128) if use_rot_out else 1
    H_in = hadamard_matrix(b_in, dev, torch.float32) if use_rot_in else None
    H_out = hadamard_matrix(b_out, dev, torch.float32) if use_rot_out else None
    need_std = any(cs is not None for _qm, cs in pair_specs)
    seq = bool(getattr(ex_mod, "_seq_sum", True))

    y_dtype = torch.promote_types(torch.promote_types(x_ex.dtype, orig_dtype), top_k_weights.dtype)
    D_out = int(x_ex.shape[-1])
    y_all = [torch.empty((T * K_top, D_out), dtype=y_dtype, device=dev) for _ in range(M)]
    step = max(1, int(expert_batch))

    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        Be = e1 - e0
        Wf = W_orig[e0:e1].to(dev, dtype=torch.float32)
        si = _rht_signs_batched(Be, K, p_seed + e0 * 31, 31, dev) if use_rot_in else None
        Wr_in = ((Wf * si[:, None, :]).reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) if use_rot_in else Wf
        so = _rht_signs_batched(Be, N, p_seed + e0 * 31 + 1, 31, dev) if use_rot_out else None
        Wr = (
            ((Wr_in.transpose(-2, -1) * so[:, None, :]).reshape(Be, K, N // b_out, b_out) @ H_out)
            .reshape(Be, K, N)
            .transpose(-2, -1)
            .contiguous()
            if use_rot_out
            else Wr_in
        )
        if use_rot_out:
            Wr_in = None
        row_amax = Wr.abs().amax(dim=-1, keepdim=True)
        row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if need_std else None

        s0, s1 = offs_cpu[e0], offs_cpu[e1]
        has_toks = s1 > s0
        if has_toks:
            offs_c = torch.cumsum(counts_t[e0:e1], 0).to(torch.int32)
            x_c = x_sorted[s0:s1]
            w_c = w_sorted[s0:s1]
            if is_down:
                gu_clean = _gmm(x_c, ex_mod.gate_up_proj[e0:e1].transpose(-2, -1), offs_c)
                h_clean_c = _apply_expert_gate(ex_mod, gu_clean)
                del gu_clean
            else:
                down_c_t = ex_mod.down_proj[e0:e1].transpose(-2, -1)

        for j, (eff_qmax, clip_sigma) in enumerate(pair_specs):
            scale = _standin_scale_from_stats(row_amax, row_std, float(eff_qmax), clip_sigma)
            Qr = (Wr / scale).round().clamp(-float(eff_qmax), float(eff_qmax)) * scale
            Q_in = (
                ((Qr.transpose(-2, -1).reshape(Be, K, N // b_out, b_out) @ H_out).reshape(Be, K, N) * so[:, None, :])
                .transpose(-2, -1)
                if use_rot_out
                else Qr
            )
            Q = ((Q_in.reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) * si[:, None, :]) if use_rot_in else Q_in
            Q_t = Q.to(dtype=orig_dtype)
            if has_toks:
                if is_gate_up:
                    gu_c = _gmm(x_c, Q_t.transpose(-2, -1), offs_c)
                    h_c = _apply_expert_gate(ex_mod, gu_c)
                    y_c = _gmm(h_c, down_c_t, offs_c) * w_c
                    del gu_c, h_c
                else:
                    y_c = _gmm(h_clean_c, Q_t.transpose(-2, -1), offs_c) * w_c
                y_all[j][s0:s1].copy_(y_c)
                del y_c
            del scale, Qr, Q_in, Q, Q_t

        del Wf, Wr_in, Wr, row_amax, row_std, si, so
        if has_toks:
            del offs_c, x_c, w_c
            if is_down:
                del h_clean_c
            else:
                del down_c_t

    if seq:
        ex_outs: list[torch.Tensor | None] = [
            _ScatterSeqSum.apply(y_all[j], pos, tok, x_ex.dtype) for j in range(M)
        ]
    else:
        inv_order = torch.argsort(order)
        ex_outs = [
            y_all[j].index_select(0, inv_order).view(T, K_top, -1).sum(1, dtype=torch.float32).to(x_ex.dtype)
            for j in range(M)
        ]
    del y_all

    spawned: list[tuple[str, torch.Tensor]] = []
    orig_fwd = ex_mod.forward
    try:
        for wi, w_key in enumerate(widths):
            out_w = ex_outs[wi]
            assert out_w is not None
            ex_mod.forward = lambda *_a, _o=out_w, **_kw: _o
            h_tmp = torch.empty_like(h_clean)
            _run_layer_rows(arch, lmod, l_i, h_clean, h_tmp, cal_ids, cal_lens, app_idx, is_looped, fwd_bs_box)
            dst_buf = alloc_branch_fn(h_tmp)
            spawned.append((f"{task_id}@@{w_key}", dst_buf))
            del h_tmp
            ex_outs[wi] = None
    finally:
        ex_mod.forward = orig_fwd
        del ex_outs
    return spawned


@torch.no_grad()
def _spawn_task_branches(
    *,
    arch: Any,
    lmod: nn.Module,
    l_i: int,
    layer_pfx: str,
    task: dict[str, Any],
    st: Any,
    h_clean: torch.Tensor,
    cal_ids: torch.Tensor,
    cal_lens: list[int],
    app_idx: int,
    is_looped: bool,
    fwd_bs_box: list[int],
    dev: torch.device,
    base_seed: int,
    rot_in_max: int | None,
    alloc_branch_fn: Any,
    error_cls: type[Exception] = ValueError,
    ex_mod: nn.Module | None = None,
    expert_capture_cache: dict[str, Any] | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """Build rotated stand-in weights across ``task['widths']`` (streaming experts or chunking 3D tensors) and spawn branches."""
    widths: tuple[str, ...] = task["widths"]
    pair_specs = [PROBE_SPECS_20[f"{w}_eq"] for w in widths]
    task_id = str(task["task_id"])

    resolved_params, max_param_bytes, has_3d = _resolve_task_params(
        lmod=lmod, l_i=l_i, layer_pfx=layer_pfx, task=task, st=st, base_seed=base_seed, error_cls=error_cls,
    )

    # Fast bit-exact 1-pass expert-streaming path when probing a single 3D GPU expert weight across >= 2 widths
    if (
        ex_mod is not None
        and expert_capture_cache is not None
        and not getattr(ex_mod, "_custom_forward", False)
        and len(resolved_params) == 1
        and len(widths) >= 2
        and dev.type == "cuda"
        and hasattr(F, "grouped_mm")
        and not getattr(torch.version, "hip", None)
        and fwd_bs_box[0] >= int(h_clean.shape[0])
        and resolved_params[0][1].ndim == 3
        and resolved_params[0][1].device.type == "cuda"
        and resolved_params[0][1].dtype == torch.bfloat16
        and getattr(ex_mod, "gate_up_proj", None) is not None
        and getattr(ex_mod, "down_proj", None) is not None
        and ex_mod.gate_up_proj.device.type == "cuda"
        and ex_mod.down_proj.device.type == "cuda"
        and (resolved_params[0][0] is ex_mod.gate_up_proj or resolved_params[0][0] is ex_mod.down_proj)
    ):
        p0, W0, s0 = resolved_params[0]
        return _spawn_expert_task_streaming(
            arch=arch, lmod=lmod, ex_mod=ex_mod, l_i=l_i, task_id=task_id,
            p=p0, W_orig=W0, p_seed=s0, widths=widths, pair_specs=pair_specs,
            h_clean=h_clean, cal_ids=cal_ids, cal_lens=cal_lens, app_idx=app_idx,
            is_looped=is_looped, fwd_bs_box=fwd_bs_box, dev=dev, rot_in_max=rot_in_max,
            alloc_branch_fn=alloc_branch_fn, expert_capture_cache=expert_capture_cache,
        )

    # Chunk width specs for large 3D tensors so stand-ins stay in GPU VRAM without CPU/PCIe roundtrip or OOM.
    # Because _rotated_standin_3d_multi derives signs deterministically from p_seed, chunking is bit-exact.
    w_chunk = len(widths)
    if has_3d and dev.type == "cuda" and max_param_bytes > (256 << 20):
        free_b, _ = mem_get_info(dev)
        w_chunk = max(1, min(len(widths), int(free_b * 0.32) // max(1, max_param_bytes)))

    spawned: list[tuple[str, torch.Tensor]] = []
    for c0 in range(0, len(widths), w_chunk):
        c1 = min(len(widths), c0 + w_chunk)
        sub_widths = widths[c0:c1]
        sub_specs = pair_specs[c0:c1]
        param_entries = _build_chunk_standins(resolved_params, sub_specs, dev=dev, rot_in_max=rot_in_max)
        try:
            for wi, w_key in enumerate(sub_widths):
                for p, W_orig, q_list in param_entries:
                    q_t = q_list[wi]
                    p.data = (
                        q_t.to(W_orig.device, dtype=W_orig.dtype)
                        if (q_t.device != W_orig.device or q_t.dtype != W_orig.dtype)
                        else q_t
                    )
                h_tmp = torch.empty_like(h_clean)
                _run_layer_rows(arch, lmod, l_i, h_clean, h_tmp, cal_ids, cal_lens, app_idx, is_looped, fwd_bs_box)
                dst_buf = alloc_branch_fn(h_tmp)
                spawned.append((f"{task_id}@@{w_key}", dst_buf))
                del h_tmp
                for p, W_orig, q_list in param_entries:
                    p.data = W_orig
                    q_list[wi] = None  # type: ignore[call-overload]
        finally:
            for p, W_orig, _q_list in param_entries:
                p.data = W_orig
            del param_entries
            if has_3d and dev.type == "cuda":
                torch.cuda.empty_cache()
    return spawned


@torch.no_grad()
def _reapply_task_branches(
    *,
    arch: Any,
    lmod: nn.Module,
    l_i: int,
    layer_pfx: str,
    task: dict[str, Any],
    st: Any,
    branch_buf_by_name: dict[str, torch.Tensor],
    cal_ids: torch.Tensor,
    cal_lens: list[int],
    app_idx: int,
    is_looped: bool,
    fwd_bs_box: list[int],
    dev: torch.device,
    base_seed: int,
    rot_in_max: int | None,
    error_cls: type[Exception] = ValueError,
) -> int:
    """Re-apply identical rotated stand-in weights on subsequent loop passes (``pass_i > 0``) to existing branches."""
    widths: tuple[str, ...] = task["widths"]
    pair_specs = [PROBE_SPECS_20[f"{w}_eq"] for w in widths]
    task_id = str(task["task_id"])

    resolved_params, max_param_bytes, has_3d = _resolve_task_params(
        lmod=lmod, l_i=l_i, layer_pfx=layer_pfx, task=task, st=st, base_seed=base_seed, error_cls=error_cls,
    )

    w_chunk = len(widths)
    if has_3d and dev.type == "cuda" and max_param_bytes > (256 << 20):
        free_b, _ = mem_get_info(dev)
        w_chunk = max(1, min(len(widths), int(free_b * 0.32) // max(1, max_param_bytes)))

    reapplied = 0
    for c0 in range(0, len(widths), w_chunk):
        c1 = min(len(widths), c0 + w_chunk)
        sub_widths = widths[c0:c1]
        sub_specs = pair_specs[c0:c1]
        param_entries = _build_chunk_standins(resolved_params, sub_specs, dev=dev, rot_in_max=rot_in_max)
        try:
            for wi, w_key in enumerate(sub_widths):
                b_name = f"{task_id}@@{w_key}"
                if b_name not in branch_buf_by_name:
                    raise error_cls(
                        f"looped reapply at L{l_i:02d} app={app_idx}: active branch {b_name!r} missing"
                    )
                b_buf = branch_buf_by_name[b_name]
                for p, W_orig, q_list in param_entries:
                    q_t = q_list[wi]
                    p.data = (
                        q_t.to(W_orig.device, dtype=W_orig.dtype)
                        if (q_t.device != W_orig.device or q_t.dtype != W_orig.dtype)
                        else q_t
                    )
                on_cpu = b_buf.device.type != dev.type
                h_dev = b_buf.to(dev, non_blocking=on_cpu) if on_cpu else b_buf
                h_tmp = torch.empty_like(h_dev)
                _run_layer_rows(arch, lmod, l_i, h_dev, h_tmp, cal_ids, cal_lens, app_idx, is_looped, fwd_bs_box)
                if on_cpu:
                    b_buf.copy_(h_tmp, non_blocking=False)
                    del h_dev, h_tmp
                else:
                    b_buf.copy_(h_tmp)
                    del h_tmp
                reapplied += 1
                for p, W_orig, q_list in param_entries:
                    p.data = W_orig
                    q_list[wi] = None  # type: ignore[call-overload]
        finally:
            for p, W_orig, _q_list in param_entries:
                p.data = W_orig
            del param_entries
            if has_3d and dev.type == "cuda":
                torch.cuda.empty_cache()
    return reapplied


@torch.no_grad()
def _plain8_standin(W: torch.Tensor) -> torch.Tensor:
    """Symmetric per-row INT8 stand-in matching FITQ plain8 / int8row quantization."""
    wf = W.float()
    sc = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    q = (wf / sc).round().clamp(-127.0, 127.0) * sc
    return q.to(dtype=W.dtype)


def _resolve_alloc_width_tag(wm_groups: dict[str, str], u: AllocUnit) -> str:
    """Map an ``automap`` width_map entry for ``u`` to ``'exact'``, ``'8'``, or a FITQ 2.0 packed width."""
    raw = next((wm_groups.get(k) for k in u.keys if k in wm_groups), None)
    if raw is None:
        return "exact"
    s = str(raw).strip().lower()
    if s == "exact":
        return "exact"
    if s in ("8", "plain8", "int8", "int8row"):
        return "8"
    cw = SENS_WIDTH_ALIAS.get(s)
    if cw is not None and f"{cw}_eq" in PROBE_SPECS_20:
        return cw
    return "exact"


@torch.no_grad()
def _run_allocated_sigma_pass(
    *,
    model_path: Path,
    arch: Any,
    prefetcher: Any,
    sched: list[tuple[int, int]],
    is_looped: bool,
    info: dict[str, Any],
    units_meta: list[AllocUnit],
    ds_doc: dict[str, Any],
    bpw_grid: list[float],
    cal_ids: torch.Tensor,
    cal_vm: torch.Tensor,
    cal_lens: list[int],
    fwd_bs: int,
    dev: torch.device,
    dtype: torch.dtype,
    seed: int,
    model_settings: str | None,
    single_node: bool,
    noise_mode: str = "weight_rms",
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Run unit-level allocation from ``ds_doc`` + ONE real-rotated-standin shadow forward pass for ``bpw_grid``.

    Applies actual rotated stand-in weights (``_rotated_standin_3d_multi`` for ``experts.gate_up`` and
    ``experts.down`` at their exact independent allocated widths, ``_rotated_standin_2d_multi`` for
    quantized core linears, symmetric per-row INT8 for ``plain8``/``int8row``, and clean weights for
    ``exact``) directly onto ``lmod`` (restored in ``try/finally``) so downstream router-margin noise
    ``sigma_l`` reflects true non-Gaussian shrinkage and separate ``gate_up`` vs ``down`` width splits.
    """
    from fitq.budget import automap
    from fitq.budget.damage_scale import DamageScaleError, apply_damage_scale_to_curves
    from fitq.budget.router_stein import (
        _compute_choice_and_scores_from_gate_input,
        _extract_gate_hook_args,
        resolve_router_module,
    )
    from fitq.budget.sens_clean import _unit_seed
    from fitq.budget.sens_fast import fused_experts_module, release_layer_mod, stage_clean_experts_on_gpu
    from fitq.convert.families._common import topk_lowest
    from fitq.convert.runner import ple_ctx, resolve_unit_params, run_app

    rot_in_max: int | None = None if single_node else 128
    st = info.get("settings")
    is_moe_model = bool(info.get("is_moe") and int(info.get("n_experts") or 0) > 1)
    units_by_layer: dict[int, list[AllocUnit]] = defaultdict(list)
    for u in units_meta:
        if u.layer is not None and int(u.layer) >= 0:
            units_by_layer[int(u.layer)].append(u)

    # 1. Build a temporary sensitivity.json from ds_doc and run fast unit-level automap for every target bpw
    full_curves = apply_damage_scale_to_curves({}, ds_doc)
    tmp_sens_doc = {
        "format": "fitq-sensitivity/2",
        "schema": "fitq-sensitivity/2",
        "fitq_format": "2.0",
        "method": "fisher_1bwd",
        "model": str(model_path),
        "default_depth_rebalance_beta": 0.0,
        "units": full_curves,
    }
    alloc_summary_by_bpw: dict[str, dict[str, Any]] = {}
    alloc_expert_widths_by_bpw: dict[str, dict[str, dict[str, str]]] = {}
    unit_width_by_bpw: dict[str, dict[str, str]] = {}
    bpw_keys: list[str] = []

    with tempfile.TemporaryDirectory(prefix="fitq_ds_sigma_") as tmpdir:
        tmp_sens_p = Path(tmpdir) / "sensitivity.json"
        atomic_write_json(tmp_sens_p, tmp_sens_doc, indent=None, sort_keys=True)
        for bpw_v in bpw_grid:
            bk = f"{float(bpw_v):g}"
            bpw_keys.append(bk)
            am_res = automap.generate(
                model_path,
                bpw=float(bpw_v),
                alloc="sensitivity",
                sensitivity_dir=tmp_sens_p,
                model_settings=model_settings,
                per_expert=False,
                depth_rebalance_beta=0.0,
                rot_in_sharded_max=rot_in_max,
                fmt="2.0",
            )
            wm_groups = am_res["width_map"]["groups"]
            summ = am_res["summary"]
            alloc_summary_by_bpw[bk] = {
                "target_bpw": float(bpw_v),
                "predicted_bpw": summ.get("predicted_bpw"),
                "head_width": summ.get("head_width"),
                "code_shares": summ.get("code_shares"),
            }
            u_map: dict[str, str] = {}
            ex_w_map: dict[str, dict[str, str]] = {}
            for u in units_meta:
                if u.layer is None or int(u.layer) < 0:
                    continue
                w_tag = _resolve_alloc_width_tag(wm_groups, u)
                u_map[u.uid] = w_tag
                if u.is_expert:
                    lk = str(int(u.layer))
                    ek = "down" if (u.expert_kind == "down" or u.uid.endswith(".down")) else "gate_up"
                    ex_w_map.setdefault(lk, {})[ek] = w_tag
            unit_width_by_bpw[bk] = u_map
            alloc_expert_widths_by_bpw[bk] = ex_w_map

    # 2. Run ONE clean + G real-rotated-standin shadow forward pass across all layers
    n_cal = int(cal_ids.shape[0])
    h_clean = arch.embed(cal_ids).to(dev, dtype=dtype)
    h_shadows: dict[str, torch.Tensor] = {bk: h_clean.clone() for bk in bpw_keys}
    sigma_by_bpw: dict[str, dict[str, float]] = {bk: {} for bk in bpw_keys}
    diag_by_bpw: dict[str, dict[str, Any]] = {bk: {} for bk in bpw_keys}

    A = len(sched)
    t_sig0 = time.monotonic()
    for app_idx, (l_i, _pass_i) in enumerate(sched):
        nxt_l = sched[app_idx + 1][0] if app_idx + 1 < A else None
        with ple_ctx(arch, [l_i], cal_ids):
            lmod = prefetcher.build(l_i, nxt_l)
            if getattr(lmod, "_fitq_noop_passthrough", False):
                release_layer_mod(arch, lmod)
                continue
            if is_moe_model:
                from fitq.convert.hout import _set_experts
                _set_experts(arch, lmod, "grouped_seq" if dev.type == "cuda" else "loop")
            ex_mod, has_fused_ex = fused_experts_module(arch, lmod, is_moe=is_moe_model)
            gate_mod = resolve_router_module(lmod, arch)
            is_moe_l = bool(has_fused_ex and ex_mod is not None and gate_mod is not None)

            try:
                with (
                    stage_clean_experts_on_gpu(ex_mod, dev, bwd_bs=fwd_bs)
                    if (has_fused_ex and ex_mod is not None)
                    else contextlib.nullcontext(False)
                ):
                    # 2a. Single clean pass captures clean gate inputs once for ALL bpw_grid targets
                    clean_gates: list[tuple[torch.Tensor, torch.Tensor | None]] = []
                    cl_handles: list[Any] = []
                    if is_moe_l and gate_mod is not None:
                        def _cl_pre(_m, args):
                            xg, eb = _extract_gate_hook_args(args)
                            if xg is not None:
                                clean_gates.append((xg.detach(), eb.detach() if eb is not None else None))
                        cl_handles.append(gate_mod.register_forward_pre_hook(_cl_pre))
                    h_clean_next = torch.zeros_like(h_clean)
                    try:
                        for i in range(0, n_cal, fwd_bs):
                            j = min(n_cal, i + fwd_bs)
                            Si = max(cal_lens[i:j])
                            h_clean_next[i:j, :Si].copy_(
                                run_app(arch, lmod, l_i, h_clean[i:j, :Si], cal_ids[i:j, :Si], app_idx, is_looped)
                            )
                    finally:
                        for h in cl_handles:
                            h.remove()

                    # 2b. Build deduplicated real rotated stand-in tensors ONCE per unit across bpw_grid
                    lpfx = arch.layer_prefix(l_i)
                    layer_units = units_by_layer.get(int(l_i), [])
                    param_orig: dict[int, tuple[nn.Parameter, torch.Tensor]] = {}
                    param_standins: dict[tuple[int, str], torch.Tensor] = {}
                    param_width_for_bpw: dict[str, list[tuple[int, str]]] = {bk: [] for bk in bpw_keys}
                    seen_param_units: set[int] = set()

                    for u in layer_units:
                        w_by_bk = {bk: unit_width_by_bpw[bk].get(u.uid, "exact") for bk in bpw_keys}
                        active_ws = {w for w in w_by_bk.values() if w != "exact"}
                        if not active_ws:
                            continue
                        params = resolve_unit_params(
                            lmod, l_i, lpfx, u.keys, u.role, u.uid, st=st, error_cls=DamageScaleError,
                        )
                        u_seed = _unit_seed(u.uid, seed)
                        packed_ws = [w for w in WIDTH_ORDER if w in active_ws and w != "8"]
                        pair_specs = [PROBE_SPECS_20[f"{w}_eq"] for w in packed_ws]
                        need_p8 = "8" in active_ws

                        for p_ord, p in enumerate(params):
                            pid = id(p)
                            if pid in seen_param_units:
                                continue
                            seen_param_units.add(pid)
                            W_orig = p.data
                            param_orig[pid] = (p, W_orig)
                            p_seed = u_seed + p_ord * 17
                            if packed_ws:
                                if W_orig.ndim == 3:
                                    out_dev_3d = W_orig.device
                                    if dev.type == "cuda" and W_orig.device.type == "cuda":
                                        free_b, _ = mem_get_info(dev)
                                        if len(pair_specs) * int(W_orig.nbytes) > int(free_b * 0.45):
                                            out_dev_3d = torch.device("cpu")
                                    q_list = _rotated_standin_3d_multi(
                                        W_orig, pair_specs, seed=p_seed, rot_out=True, rot_in_max=rot_in_max,
                                        expert_batch=32, compute_dev=dev, out_dev=out_dev_3d, weights_only=True,
                                    )
                                elif W_orig.ndim == 2:
                                    q_list = [
                                        r[0]
                                        for r in _rotated_standin_2d_multi(
                                            W_orig, pair_specs, seed=p_seed, rot_out=True,
                                            rot_in_max=rot_in_max, chunk_rows=8192,
                                        )
                                    ]
                                else:
                                    q_list = [W_orig.clone() for _ in pair_specs]
                                for wk, qt in zip(packed_ws, q_list):
                                    param_standins[(pid, wk)] = qt
                            if need_p8:
                                param_standins[(pid, "8")] = _plain8_standin(W_orig)
                            for bk in bpw_keys:
                                wb = w_by_bk[bk]
                                if wb != "exact":
                                    param_width_for_bpw[bk].append((pid, wb))

                    # 2c. Advance each bpw_grid shadow trajectory under its exact allocated stand-in weights
                    for bk in bpw_keys:
                        shadow_gates: list[tuple[torch.Tensor, torch.Tensor | None]] = []
                        sh_handles: list[Any] = []
                        if is_moe_l and gate_mod is not None:
                            def _sh_pre(_m, args):
                                xg, eb = _extract_gate_hook_args(args)
                                if xg is not None:
                                    shadow_gates.append((xg.detach(), eb.detach() if eb is not None else None))
                            sh_handles.append(gate_mod.register_forward_pre_hook(_sh_pre))
                        swapped_pids: list[int] = []
                        try:
                            for pid, wb in param_width_for_bpw[bk]:
                                p, W_orig = param_orig[pid]
                                qt = param_standins[(pid, wb)]
                                p.data = (
                                    qt.to(W_orig.device, dtype=W_orig.dtype)
                                    if (qt.device != W_orig.device or qt.dtype != W_orig.dtype)
                                    else qt
                                )
                                swapped_pids.append(pid)
                            h_sh = h_shadows[bk]
                            h_sh_next = torch.zeros_like(h_sh)
                            for i in range(0, n_cal, fwd_bs):
                                j = min(n_cal, i + fwd_bs)
                                Si = max(cal_lens[i:j])
                                h_sh_next[i:j, :Si].copy_(
                                    run_app(arch, lmod, l_i, h_sh[i:j, :Si], cal_ids[i:j, :Si], app_idx, is_looped)
                                )
                            h_shadows[bk] = h_sh_next
                        finally:
                            for pid in swapped_pids:
                                p, W_orig = param_orig[pid]
                                p.data = W_orig
                            for h in sh_handles:
                                h.remove()

                        # Exact operating margin noise sigma_l + flip diagnostics on valid tokens
                        if is_moe_l and gate_mod is not None and clean_gates and len(clean_gates) == len(shadow_gates):
                            K = int(gate_mod.top_k)
                            dm_sq_sum = 0.0
                            n_tok_tot = 0
                            any_flip_cnt = 0
                            tot_flips = 0
                            b_idx = 0
                            for i in range(0, n_cal, fwd_bs):
                                j = min(n_cal, i + fwd_bs)
                                Si = max(cal_lens[i:j])
                                vm_b = cal_vm[i:j, :Si].reshape(-1)
                                xg_cl, eb_cl = clean_gates[b_idx]
                                xg_sh, eb_sh = shadow_gates[b_idx]
                                b_idx += 1
                                c_cl, _sc_cl, _ = _compute_choice_and_scores_from_gate_input(
                                    gate_mod, arch, xg_cl, extra_bias=eb_cl,
                                )
                                c_sh, _sc_sh, _ = _compute_choice_and_scores_from_gate_input(
                                    gate_mod, arch, xg_sh, extra_bias=eb_sh,
                                )
                                _, top_cl = topk_lowest(c_cl, K + 1)
                                _, top_sh = topk_lowest(c_sh, K)
                                idx_K = top_cl[:, K - 1]
                                idx_K1 = top_cl[:, K]
                                m_cl = c_cl.gather(1, idx_K[:, None]).squeeze(-1) - c_cl.gather(1, idx_K1[:, None]).squeeze(-1)
                                m_sh = c_sh.gather(1, idx_K[:, None]).squeeze(-1) - c_sh.gather(1, idx_K1[:, None]).squeeze(-1)
                                dm = (m_sh - m_cl)[vm_b].double()
                                n_v = int(dm.numel())
                                if n_v > 0:
                                    dm_sq_sum += float((dm * dm).sum().item())
                                    n_tok_tot += n_v
                                    ids_cl = top_cl[vm_b, :K]
                                    ids_sh = top_sh[vm_b, :K]
                                    matches = (ids_sh.unsqueeze(2) == ids_cl.unsqueeze(1)).any(dim=2).sum(dim=1)
                                    flips = K - matches
                                    any_flip_cnt += int((flips > 0).sum().item())
                                    tot_flips += int(flips.sum().item())
                            if n_tok_tot > 0:
                                sigma_l = max(math.sqrt(dm_sq_sum / float(n_tok_tot)), 1e-6)
                                sigma_by_bpw[bk][str(int(l_i))] = round(float(sigma_l), 8)
                                diag_by_bpw[bk][str(int(l_i))] = {
                                    "sigma_l": round(float(sigma_l), 8),
                                    "n_tokens": float(n_tok_tot),
                                    "shadow_any_flip_rate": round(float(any_flip_cnt) / float(n_tok_tot), 6),
                                    "shadow_mean_flips_per_tok": round(float(tot_flips) / float(n_tok_tot), 6),
                                    "shadow_slot_flip_rate": round(float(tot_flips) / float(n_tok_tot * K), 6),
                                }

                    h_clean = h_clean_next
                    del clean_gates, param_standins, param_orig, param_width_for_bpw
            finally:
                release_layer_mod(arch, lmod)
                del ex_mod, lmod
                if is_moe_model and dev.type == "cuda":
                    torch.cuda.empty_cache()

    del h_clean, h_shadows
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    sigma_meta = {
        "sigma_method": "allocated_rotated_standin",
        "grid": [float(b) for b in bpw_grid],
        "calib_rows": int(cal_ids.shape[0]),
        "noise_mode": str(noise_mode),
        "elapsed_s": round(time.monotonic() - t_sig0, 2),
        "alloc_summary_by_bpw": alloc_summary_by_bpw,
        "alloc_expert_widths_by_bpw": alloc_expert_widths_by_bpw,
        "shadow_diag_by_bpw": diag_by_bpw,
    }
    _say(
        f"allocated rotated-standin shadow sigma_l calibrated for bpw grid {bpw_grid} "
        f"({len(next(iter(sigma_by_bpw.values()), {}))} MoE layers) in {sigma_meta['elapsed_s']:.1f}s"
    )
    return sigma_by_bpw, sigma_meta
