# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fast expert pre/post-rounding helpers: batched 3D FWHT prep, lazy rotated-basis diagnostics,
SM-aware batch sizing, decoupled kind sweeps, and 1-slot VRAM-guarded chunk-ahead prefetch."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import math
import os
from typing import Any, Callable

import torch

from fitq.convert.capture import expert_hessians, shrink_alpha
from fitq.convert.clean_dead import (
    CleanDeadError,
    apply_zero_rows,
    expert_selection,
    note_zero_rows,
    select_stats,
    select_weight,
)
from fitq.convert.expert_batch import (
    batch_expert_fast_wmse,
    batch_expert_post_metrics,
    batch_rotate_weights_and_hessians,
)
from fitq.convert.expert_upload import expert_to_device
from fitq.convert.quantizers import Plain8Quantizer
from fitq.convert.rounding import _cuda_avail_bytes, proxy_error
from fitq.convert.runtime import prof
from fitq.convert.twosided import Item, prepare_hout_blocks, proxy2_blocks
from fitq.format.hadamard import unrotate_weight
from fitq.format.records import Plain8Tensor


def fast_stats_active(ctx) -> bool:
    """True when rotated-basis fast post-diagnostics should skip FP64 unrotation and diagnostic GEMMs."""
    if bool(getattr(ctx, "keep_orig", False)) or bool(getattr(ctx, "full_stats", False)):
        return False
    return os.environ.get("FITQ_FULL_STATS", "").strip().lower() not in ("1", "true", "on")


def yield_batch_cap(max_batch_exps: int, expert_chunk: int, I: int, D: int, dev) -> int:
    """Compute yield-responsive expert batch cap with SM tile-count floor ``B * R >= 8 * n_sm`` (bounded by VRAM)."""
    dev_obj = torch.device(dev)
    if dev_obj.type == "cuda" and torch.cuda.is_available():
        n_sm = max(1, int(torch.cuda.get_device_properties(dev_obj).multi_processor_count))
    else:
        n_sm = 1
    r_eff = max(1, min(int(I), int(D)) // 16)
    tile_floor = math.ceil((8 * n_sm) / r_eff)
    return min(int(max_batch_exps), max(int(expert_chunk), 16, tile_floor))


def _load_expert_proj_weights(ex, e: int, down: bool, gated: bool, I: int, projs: tuple[str, ...], dev,
                              sel=None) -> list[torch.Tensor]:
    """The projections of expert ``e`` in fp32; ``sel`` (clean_dead.expert_selection) rearranges its neurons."""
    Ws: list[torch.Tensor] = []
    for p in projs:
        src = (
            ex.down_proj[e]
            if down
            else (ex.gate_up_proj[e] if not gated else (ex.gate_up_proj[e, :I] if p == "gate" else ex.gate_up_proj[e, I:]))
        )
        Ws.append(expert_to_device(src, dev, torch.float32))
        if sel is not None:
            Ws[-1] = select_weight(Ws[-1], sel, down=down)
    return Ws


def _note_selection(st: dict, ctx, ex, key: str, e: int, I: int, down: bool = False) -> None:
    """Record in a rearranged expert's statistics how many of its ``I`` neurons it kept (nothing otherwise), and in
    those of a judged expert's ``down`` what the empirical rule allowed."""
    sel = expert_selection(ctx, ex, key, e)
    if sel is not None:
        st["clean_dead"] = {"full": int(I), "kept": int(sel[0].numel())}
    rule = getattr(ctx, "clean_dead_report", {}).get(f"{key}.{e}") if down else None
    if rule is not None:
        st["clean_dead_rule"] = rule


def _stats_in_kept_order(S, pos_n: int, sels: list, down: bool):
    """Per-expert ``[I, I]`` statistics of ``down`` rearranged like its neurons (unchanged when nothing is)."""
    if not down or all(s is None for s in sels):
        return S
    return [select_stats(S[i], sels[i]) for i in range(pos_n)]


@torch.no_grad()
def batch_prep_expert_sub(
    *,
    ex,
    eres: dict,
    hx: dict | None,
    ctx,
    pfx: str,
    rk: str,
    kp: str,
    xm: str,
    U_gu,
    I: int,
    D: int,
    gated: bool,
    two: bool,
    use_shared_down: bool,
    covN: int,
    dev,
    Ho_shared_prep,
    down: bool,
    pos_sub: list[int],
    es_sub: list[int],
    sign_record_fn: Callable,
    expert_out_blocks_fn: Callable,
    rotate_blocks_fn: Callable,
    expert_hessians_fn: Callable = expert_hessians,
    blk_size: int = 128,
    defer_shared_hop: bool = False,
    fast_post: bool = False,
):
    """Prepare one expert sub-chunk using batched 3D exact-FP64 FWHT rotation across all experts in ``es_sub``."""
    projs = ("down",) if down else (("gate", "up") if gated else ("up",))
    _ps = prof.start("experts.hessians")
    Hq, R = expert_hessians_fn(eres, pos_sub, down, ctx.moe_eps, covN, dev, mode=ctx.expert_stats, borrow=True)
    sels = [expert_selection(ctx, ex, f"{rk}.{kp}{xm}", e) for e in es_sub]
    if two and any(s is not None for s in sels):
        raise CleanDeadError(f"{pfx}{xm}: --clean-dead needs one-sided routed experts (--moe-experts onesided)")
    Hq, R = _stats_in_kept_order(Hq, len(es_sub), sels, down), _stats_in_kept_order(R, len(es_sub), sels, down)
    prof.stop(_ps)
    _ps = prof.start("experts.hout_blocks")
    hb = {p: expert_out_blocks_fn(hx, es_sub, p, D, device=dev) for p in projs} if two else None
    prof.stop(_ps)
    _ps = prof.start("experts.prep")

    n_sub = len(es_sub)
    n_projs = len(projs)
    items: list[Item] = []
    aux: dict = {}
    srec: list = []
    shared_dn_items: list[tuple[int, object]] = []

    if n_sub == 0:
        prof.stop(_ps)
        return down, Hq, R, items, aux, srec

    # Gather metadata, rotations, output H_out blocks, and raw weights per projection
    meta_rows: list[tuple] = []
    W_groups: list[list[torch.Tensor]] = [[] for _ in range(n_projs)]
    V_groups: list[list] = [[] for _ in range(n_projs)]
    U_list: list = []

    for i, e in enumerate(es_sub):
        kind = "down" if down else "gate_up"
        full = f"{pfx}{xm}.{e}.{kind}"
        c = ctx.choice_of("experts", full)
        k_dn = f"{rk}.in.{kp}{xm}.{e}.down"
        sel = sels[i]
        U = ctx.rots.get(k_dn, I if sel is None else sel[1]) if down else U_gu
        if down:
            sign_record_fn(ctx, k_dn, U, srec)
        plain = c if c == "plain8" else None
        two_e = two and not plain
        shared_dn_e = down and use_shared_down and not plain
        Ws = _load_expert_proj_weights(ex, e, down, gated, I, projs, dev, sel)
        Vs, Hps = [], []
        for pi, (p, Wp) in enumerate(zip(projs, Ws)):
            Vp = ctx.rots.get(f"{rk}.out.{kp}{xm}.{e}.{p}", Wp.shape[0])
            if two and (Vp.b <= 0 or Vp.b > blk_size or blk_size % Vp.b != 0):
                raise ValueError(
                    f"expert output rotation block {Vp.b} must divide {blk_size} (the experts' output "
                    f"statistics are {blk_size}-blocks: --rot-out-max must be <= {blk_size} with two-sided experts)"
                )
            if two:
                Hp = prepare_hout_blocks(hb[p][i], ctx.damp_out)
                Hps.append(rotate_blocks_fn(Hp, Vp.signs, v_block=Vp.b))
            W_groups[pi].append(Wp)
            V_groups[pi].append(Vp)
            Vs.append(Vp)
        if len(Vs) == 2 and Vs[0].b != Vs[1].b:
            raise ValueError(
                f"{full}: fused expert halves disagree on rot_out block size "
                f"({projs[0]}={Vs[0].b}, {projs[1]}={Vs[1].b}); FITQ 2.0 stores one rot_out per tensor"
            )
        Hob = torch.cat(Hps) if two else None
        U_list.append(U)
        meta_rows.append((i, e, kind, full, Ws, Vs, U, Hob, plain, c, two_e, shared_dn_e))

    # Batched 3D exact-FP64 FWHT rotation for weights and input Hessians across all experts in es_sub
    Wrs, Hrs = batch_rotate_weights_and_hessians(W_groups, U_list, V_groups, [Hq[i] for i in range(n_sub)])
    del W_groups, V_groups

    drop_raw_w = bool(fast_post and not two)
    for (i, e, kind, full, Ws, Vs, U, Hob, plain, c, two_e, shared_dn_e), Wr, Hr in zip(meta_rows, Wrs, Hrs):
        hop_item = Hob if two_e else None
        note_zero_rows(ctx, full, Wr)
        use_srow_refit = bool(ctx.fp32_scales and int(eres["n"][pos_sub[i]]) >= 2048)
        q = (
            Plain8Quantizer(full, fp32_scales=ctx.fp32_scales)
            if plain == "plain8"
            else c.quantizer(full, fp32_scales=ctx.fp32_scales, srow_refit=use_srow_refit)
        )
        # Keep it.W intact when fast_post computes rotated-basis wmse = ||Wr - r.Q||^2 / ||Wr||^2.
        need_it_w = bool(drop_raw_w or hop_item is not None or Hob is not None or shared_dn_e)
        item_obj = Item(name=full, W=Wr, H=Hr, q=q, Hop=hop_item, consume_w=(not need_it_w))
        if shared_dn_e and not defer_shared_hop:
            shared_dn_items.append((len(items), Vs[0]))
        items.append(item_obj)
        w_store = tuple(tuple(int(s) for s in Wp.shape) for Wp in Ws) if drop_raw_w else Ws
        aux[full] = (i, e, kind, w_store, Vs, U, Hob, plain, c, shared_dn_e)
    del meta_rows, Wrs, Hrs

    if shared_dn_items and Ho_shared_prep is not None:
        hops_b = Ho_shared_prep.prepare_batch([v for _, v in shared_dn_items])
        for (idx_it, _), hop_b in zip(shared_dn_items, hops_b):
            items[idx_it].Hop = hop_b
    prof.stop(_ps)
    return down, Hq, R, items, aux, srec


@torch.no_grad()
def expert_post_sub(
    *,
    ex,
    eres: dict,
    ctx,
    l: int,
    rk: str,
    kp: str,
    xm: str,
    k_gu: str,
    I: int,
    gated: bool,
    covN: int,
    dev,
    use_shared_down: bool,
    Ho_shared_norm,
    chunks,
    orig: dict | None,
    down: bool,
    Hq: torch.Tensor,
    R: torch.Tensor,
    items: list[Item],
    aux: dict,
    srec: list,
    res: dict,
    pos_sub: list[int],
    got_sub: dict,
    neg_fn: Callable,
    unrotate_weight_fn: Callable = unrotate_weight,
    fast_post: bool = False,
) -> None:
    """Post-process rounded expert items: lazy rotated-basis diagnostics when ``fast_post=True``
    (skipping FP64 unrotation and 433.7 TFLOPs/L diagnostic GEMMs unless ``wmse > 1.0``),
    or full original-basis unrotation + ``proxy``/``proxy2``/``err`` when ``keep_orig`` or ``full_stats``."""
    got_sub["records"].extend(srec)
    if not items:
        return
    for it in items:   # before any statistic or original-basis copy is taken from the result
        apply_zero_rows(ctx, it.name, res[it.name])

    projs = ("down",) if down else (("gate", "up") if gated else ("up",))
    if fast_post and all(aux[it.name][6] is None for it in items):
        Wrs = [it.W for it in items]
        Qrs = [res[it.name].Q for it in items]
        norms = batch_expert_fast_wmse(Wrs, Qrs)
        pending_batch: list[tuple[torch.Tensor, Any, dict[str, Any]]] = []
        for it, (w_norm2, diff_norm2) in zip(items, norms):
            r = res[it.name]
            i, e, kind, w_store, Vs, U, _Hob, plain, c, _shared_dn_e = aux[it.name]
            out_neg = torch.cat([neg_fn(v) for v in Vs]) if Vs[0].b > 1 else None
            if isinstance(w_store, tuple):
                w_shape = (sum(sh[0] for sh in w_store), int(w_store[0][1]))
                part_rows = [sh[0] for sh in w_store]
            else:
                w_shape = (sum(int(wp.shape[0]) for wp in w_store), int(w_store[0].shape[1]))
                part_rows = [int(wp.shape[0]) for wp in w_store]

            if not (math.isfinite(w_norm2) and math.isfinite(diff_norm2)):
                raise ValueError(
                    f"{it.name}: runaway quantization error "
                    f"(wmse=nan, proxy=nan); refusing to write damaged tensor"
                )
            wmse_e = (diff_norm2 / w_norm2) if w_norm2 > 0.0 else 0.0
            if not math.isfinite(wmse_e):
                raise ValueError(
                    f"{it.name}: runaway quantization error "
                    f"(wmse={wmse_e:.4g}, proxy=nan); refusing to write damaged tensor"
                )

            p1 = float(wmse_e)
            if w_norm2 > 0.0 and wmse_e > 1.0:
                # Rare runaway-error slow path: unrotate and verify exact proxy before refusing.
                Ws_chk = (
                    _load_expert_proj_weights(ex, e, down, gated, I, projs, dev,
                                              expert_selection(ctx, ex, f"{rk}.{kp}{xm}", e))
                    if isinstance(w_store, tuple)
                    else w_store
                )
                W_chk = torch.cat(Ws_chk)
                Qparts, r0 = [], 0
                for rows_p, Vp in zip(part_rows, Vs):
                    Qparts.append(unrotate_weight_fn(r.Q[r0 : r0 + rows_p], U, Vp))
                    r0 += rows_p
                Q_chk = torch.cat(Qparts)
                p1 = proxy_error(W_chk, Q_chk, Hq[i])
                del W_chk, Q_chk, Qparts
                if (not math.isfinite(p1)) or (wmse_e > 1.0 and p1 > 1.0):
                    raise ValueError(
                        f"{it.name}: runaway quantization error "
                        f"(wmse={wmse_e:.4g}, proxy={p1:.4g}); refusing to write damaged tensor"
                    )

            it.W = None
            st = dict(
                role="experts",
                shape=list(w_shape),
                expert=e,
                kind=kind,
                proxy=p1,
                proxy2=None,
                wmse=float(wmse_e),
                err=None,
                n=int(eres["n"][pos_sub[i]]),
                alpha=(
                    float(shrink_alpha(eres["n"][pos_sub[i]], covN))
                    if ctx.expert_stats == "blend"
                    else 1.0
                    if ctx.expert_stats == "routed"
                    else 0.0
                ),
                sec=r.sec,
            )
            _note_selection(st, ctx, ex, f"{rk}.{kp}{xm}", e, I, down)
            got_sub["stats"][it.name] = st
            si_exp = (f"{rk}.in.{kp}{xm}.{e}.down" if down else k_gu) if U.b > 1 else None
            s_row_raw = r.s.to(torch.float32) if ctx.fp32_scales else r.s.to(torch.float16)
            common = dict(
                name=it.name,
                layer=l,
                shape=tuple(w_shape),
                s_row=s_row_raw if (plain != "plain8" and chunks is not None) else s_row_raw.cpu(),
                sign_in=si_exp,
                rot_in=U.b,
                out_neg=out_neg,
                rot_out=Vs[0].b,
                role="experts",
                stats=st,
            )
            if plain == "plain8":
                got_sub["records"].append(Plain8Tensor(u8=r.u8.cpu(), **common))
            elif chunks is not None:
                pending_batch.append((r.states, c, common))
            else:
                from fitq.format.writer import expert_record
                got_sub["records"].append(
                    expert_record(r.states, c, common, None)
                )
        if pending_batch:
            from fitq.format.writer import expert_record_batch_async
            got_sub["records"].append(expert_record_batch_async(pending_batch, ctx.expert_names))
        return

    # Full-stats / keep_orig / block-H_out path: unrotate all items and evaluate full metrics in ONE GPU->CPU sync.
    unpacked: list[tuple] = []
    batched_W, batched_Q, batched_H, batched_R, batched_idx = [], [], [], [], []
    use_ho_norm = Ho_shared_norm if (down and use_shared_down and Ho_shared_norm is not None) else None
    for idx_u, it in enumerate(items):
        r = res[it.name]
        i, e, kind, w_store, Vs, U, Hob, plain, c, _shared_dn_e = aux[it.name]
        Ws = (
            _load_expert_proj_weights(ex, e, down, gated, I, projs, dev,
                                      expert_selection(ctx, ex, f"{rk}.{kp}{xm}", e))
            if isinstance(w_store, tuple)
            else w_store
        )
        W = torch.cat(Ws)
        out_neg = torch.cat([neg_fn(v) for v in Vs]) if Vs[0].b > 1 else None
        Qparts, r0 = [], 0
        for Wp, Vp in zip(Ws, Vs):
            Qparts.append(unrotate_weight_fn(r.Q[r0 : r0 + Wp.shape[0]], U, Vp))
            r0 += Wp.shape[0]
        Q = torch.cat(Qparts)
        unpacked.append((it, r, i, e, kind, W, Q, Vs, U, Hob, plain, c, out_neg))
        if Hob is None:
            batched_idx.append(idx_u)
            batched_W.append(W)
            batched_Q.append(Q)
            batched_H.append(Hq[i])
            batched_R.append(R[i])
    batched_metrics: dict[int, tuple[float, float | None, float, float, float]] = {}
    if batched_idx:
        m_list = batch_expert_post_metrics(
            batched_W, batched_Q, batched_H, batched_R, ho_norm=use_ho_norm
        )
        for idx_u, m_val in zip(batched_idx, m_list):
            batched_metrics[idx_u] = m_val
    for idx_u, (it, r, i, e, kind, W, Q, Vs, U, Hob, plain, c, out_neg) in enumerate(unpacked):
        if Hob is not None:
            p1 = proxy_error(W, Q, Hq[i])
            p2 = proxy2_blocks(it.W, r.Q, it.H, Hob)
            err_v = float((((W - Q) @ R[i]) * (W - Q)).sum())
            w_norm2 = float(W.pow(2).sum())
            diff_norm2 = float((W - Q).pow(2).sum())
        else:
            p1, p2, err_v, w_norm2, diff_norm2 = batched_metrics[idx_u]
        if w_norm2 == 0.0 and ctx.clean_dead != "none":   # an expert without a live neuron: no relative error
            p1, p2 = 0.0, (None if p2 is None else 0.0)
        st = dict(
            role="experts",
            shape=list(W.shape),
            expert=e,
            kind=kind,
            proxy=p1,
            proxy2=p2,
            err=err_v,
            n=int(eres["n"][pos_sub[i]]),
            alpha=(
                float(shrink_alpha(eres["n"][pos_sub[i]], covN))
                if ctx.expert_stats == "blend"
                else 1.0
                if ctx.expert_stats == "routed"
                else 0.0
            ),
            sec=r.sec,
        )
        _note_selection(st, ctx, ex, f"{rk}.{kp}{xm}", e, I, down)
        if w_norm2 > 0.0:
            wmse_e = diff_norm2 / w_norm2
            if (not (math.isfinite(st["proxy"]) and math.isfinite(wmse_e))) or (wmse_e > 1.0 and st["proxy"] > 1.0):
                raise ValueError(
                    f"{it.name}: runaway quantization error "
                    f"(wmse={wmse_e:.4g}, proxy={st['proxy']:.4g}); refusing to write damaged tensor"
                )
        got_sub["stats"][it.name] = st
        if orig is not None:
            got_sub["orig"][(kind, e)] = Q.cpu()
        si_exp = (f"{rk}.in.{kp}{xm}.{e}.down" if down else k_gu) if U.b > 1 else None
        s_row_e = (r.s.to(torch.float32) if ctx.fp32_scales else r.s.to(torch.float16)).cpu()
        common = dict(
            name=it.name,
            layer=l,
            shape=tuple(W.shape),
            s_row=s_row_e,
            sign_in=si_exp,
            rot_in=U.b,
            out_neg=out_neg,
            rot_out=Vs[0].b,
            role="experts",
            stats=st,
        )
        if plain == "plain8":
            got_sub["records"].append(Plain8Tensor(u8=r.u8.cpu(), **common))
        else:
            from fitq.format.writer import expert_record
            got_sub["records"].append(
                expert_record(r.states, c, common, ctx.expert_names if chunks is not None else None)
            )


def group_experts_by_single_kind(
    unsaved_tasks: list[tuple[int, int, str, list[int], list[int]]],
    ctx,
    pfx: str,
    xm: str,
    kind: str,
    max_batch: int,
    sort_key_fn: Callable,
) -> list[list[tuple[int, int]]]:
    """Group all ``(pos, e)`` experts in ``unsaved_tasks`` purely by ``c_gu`` or ``c_dn`` into batches ``<= max_batch``.

    Decouples ``gate_up`` and ``down`` code bucketing so mixed-pair experts never fragment into tiny buckets.
    """
    buckets: dict[tuple, list[tuple[int, int]]] = {}
    for _fc0, _e0, _fk, pos_sub, es_sub in unsaved_tasks:
        for pos, e in zip(pos_sub, es_sub):
            c = ctx.choice_of("experts", f"{pfx}{xm}.{e}.{kind}")
            buckets.setdefault(sort_key_fn(c), []).append((pos, e))
    batches: list[list[tuple[int, int]]] = []
    step = max(1, int(max_batch))
    for _k in sorted(buckets):
        pairs = buckets[_k]
        for s0 in range(0, len(pairs), step):
            batches.append(pairs[s0 : s0 + step])
    return batches


class ChunkAheadPrefetcher:
    """Strictly 1-slot double-buffered async chunk prefetcher with ``<= 45%`` VRAM guard.

    Overlaps chunk ``k+1`` preparation (e.g. ``SharedHoutPrep`` + ``hinv_chol`` or ``prep_sub``)
    with chunk ``k`` GPU rounding/packing on a dedicated side stream / background worker thread.
    """

    def __init__(self, dev, *, enabled: bool = True):
        self.dev = torch.device(dev)
        raw_env = os.environ.get("FITQ_CHUNK_PREFETCH", "").strip().lower()
        if raw_env in ("0", "off", "false", "no"):
            env_allow = False
        elif raw_env in ("1", "on", "true", "yes"):
            env_allow = True
        else:
            # On unified-memory GPUs (e.g. GB10), avoid double-buffering unswappable CUDA allocations by default.
            env_allow = True
            if self.dev.type == "cuda":
                try:
                    from fitq.convert.runtime.compat import is_unified_memory_device
                    if is_unified_memory_device(self.dev):
                        env_allow = False
                except Exception:
                    pass
        self.enabled = bool(enabled and env_allow)
        self._pool: ThreadPoolExecutor | None = None
        self._stream: torch.cuda.Stream | None = None
        self._slot: tuple[Any, Future] | None = None
        if self.enabled:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fitq-chunk-pf")
            if self.dev.type == "cuda" and torch.cuda.is_available():
                self._stream = torch.cuda.Stream(device=self.dev)

    def can_fit(self, est_bytes: int) -> bool:
        """True when ``est_bytes`` fits comfortably inside ``45%`` of live available VRAM
        (reserving >= 32 GiB free / 24 GiB OS headroom on unified-memory GPUs)."""
        if not self.enabled or self._pool is None:
            return False
        if self.dev.type != "cuda":
            return True
        avail_b = int(_cuda_avail_bytes(self.dev))
        try:
            from fitq.convert.runtime.compat import is_unified_memory_device
            is_uni = bool(is_unified_memory_device(self.dev))
        except Exception:
            is_uni = False
        if is_uni:
            if os.environ.get("FITQ_UMA_EXCLUDE_ACTIVE_FILE", "1").strip().lower() not in ("0", "off", "false", "no"):
                from fitq.convert.runner import meminfo_reclaimable_free_bytes

                reclaimable = meminfo_reclaimable_free_bytes()
                if reclaimable is not None:
                    avail_b = min(avail_b, int(reclaimable))
            return avail_b >= (32 << 30) and int(est_bytes) <= int(0.45 * max(0, avail_b - (24 << 30)))
        return avail_b >= (4 << 30) and int(est_bytes) <= int(0.45 * avail_b)

    def submit(self, key: Any, fn: Callable[[], Any], *, est_bytes: int = 0) -> bool:
        """Submit 1-slot prefetch work for ``key`` if budget permits; returns True if queued."""
        if not self.can_fit(est_bytes):
            return False
        if self._slot is not None:
            self.get(self._slot[0])
        assert self._pool is not None
        if self._stream is not None:
            main = torch.cuda.current_stream(self.dev)
            self._stream.wait_stream(main)

            def _run_cuda():
                with torch.cuda.device(self.dev), torch.cuda.stream(self._stream):
                    val = fn()
                    ev = self._stream.record_event()
                return val, ev

            self._slot = (key, self._pool.submit(_run_cuda))
        else:
            self._slot = (key, self._pool.submit(lambda: (fn(), None)))
        return True

    def get(self, key: Any) -> Any:
        """Wait for and return the prefetched result for ``key`` (fencing side stream onto current stream)."""
        if self._slot is None or self._slot[0] != key:
            raise KeyError(f"ChunkAheadPrefetcher: no inflight slot for {key!r}")
        _, fut = self._slot
        self._slot = None
        val, ev = fut.result()
        if ev is not None and self.dev.type == "cuda":
            torch.cuda.current_stream(self.dev).wait_event(ev)
        return val

    def has(self, key: Any) -> bool:
        return self._slot is not None and self._slot[0] == key

    def close(self) -> None:
        try:
            if self._slot is not None:
                _, fut = self._slot
                self._slot = None
                try:
                    fut.result()
                except Exception:
                    pass
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None

    def __enter__(self) -> ChunkAheadPrefetcher:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


@torch.no_grad()
def run_decoupled_expert_sweeps(
    *,
    unsaved_tasks: list[tuple[int, int, str, list[int], list[int]]],
    ctx,
    ex,
    pfx: str,
    rk: str,
    kp: str,
    xm: str,
    I: int,
    D: int,
    dev,
    max_batch_exps: int,
    max_dn_batch: int,
    fast_post: bool,
    chunks,
    got_by_chunk: dict[int, dict[int, dict]],
    prep_sub_fn: Callable,
    post_sub_fn: Callable,
    round_items_fn: Callable,
    release_fn: Callable,
    sort_key_fn: Callable,
) -> None:
    """Run decoupled pure-``c_gu`` (gate_up) and pure-``c_dn`` (down) sweeps with 1-slot chunk-ahead prefetch.

    Eliminates ``(c_gu, c_dn)`` pair fragmentation while reassembling every sub-chunk's records, signs,
    stats, and optional orig weights in exact canonical order.
    """
    from fitq.format.records import SignVector

    sub_got_map: dict[tuple[int, int], dict] = {
        (fc0, e0): {"records": [], "stats": {}, "orig": {}}
        for fc0, e0, _fk, _ps, _es in unsaved_tasks
    }
    rec_pfx_k = f"{pfx}{xm}."
    sign_pfx_k = f"{rk}.in.{kp}{xm}."

    for down in (False, True):
        kind_s = "down" if down else "gate_up"
        lim_k = max_dn_batch if down else max_batch_exps
        kind_batches = group_experts_by_single_kind(
            unsaved_tasks, ctx, pfx, xm, kind_s, lim_k, sort_key_fn
        )
        rec_by_e: dict[int, object] = {}
        srec_by_e: dict[int, object] = {}
        stat_by_e: dict[int, tuple[str, dict]] = {}
        orig_by_e: dict[int, torch.Tensor] = {}

        # Pre-resolve deterministic rotations on the main thread before optional chunk-ahead prep. A rotation's
        # width is fixed at its first use: an expert narrowed by --clean-dead has its kept width, as prep asks for it.
        if down:
            for kb in kind_batches:
                for _p, e_i in kb:
                    sel = expert_selection(ctx, ex, f"{rk}.{kp}{xm}", e_i)
                    ctx.rots.get(f"{rk}.in.{kp}{xm}.{e_i}.down", I if sel is None else sel[1])
                    ctx.rots.get(f"{rk}.out.{kp}{xm}.{e_i}.down", D)

        est_chunk_b = lim_k * (D * I * 12 + (D * D * 8 if down else D * D * 4))
        with ChunkAheadPrefetcher(dev, enabled=(len(kind_batches) > 1 and torch.device(dev).type == "cuda")) as pf:
            for kbi, kb in enumerate(kind_batches):
                if chunks is not None:
                    chunks.before()
                pos_b = [p for p, _ in kb]
                es_b = [e for _, e in kb]
                tmp_got = {"records": [], "stats": {}, "orig": {}}
                k_prep = pf.get(kbi) if pf.has(kbi) else prep_sub_fn(down, pos_b, es_b, tmp_got)
                if kbi + 1 < len(kind_batches):
                    nxt_kb = kind_batches[kbi + 1]
                    nxt_pos = [p for p, _ in nxt_kb]
                    nxt_es = [e for _, e in nxt_kb]
                    pf.submit(
                        kbi + 1,
                        lambda _d=down, _p=nxt_pos, _e=nxt_es: prep_sub_fn(_d, _p, _e, {}),
                        est_bytes=est_chunk_b,
                    )
                res_k = round_items_fn(k_prep[3], damp=ctx.damp, lazy=ctx.lazy) if k_prep[3] else {}
                release_fn(k_prep[3], k_prep[4], res_k, keep_w=fast_post)
                post_sub_fn(*k_prep, res_k, pos_b, tmp_got)
                recs_k = tmp_got["records"]
                if any(hasattr(r, "materialize") for r in recs_k):
                    from fitq.format.expert_pack_async import materialize_part_records
                    recs_k = materialize_part_records(recs_k)
                for r_obj in recs_k:
                    if isinstance(r_obj, SignVector):
                        if r_obj.key.startswith(sign_pfx_k) and r_obj.key.endswith(".down"):
                            srec_by_e[int(r_obj.key[len(sign_pfx_k) : -len(".down")])] = r_obj
                    else:
                        nm_r = r_obj.name
                        suf = f".{kind_s}"
                        if nm_r.startswith(rec_pfx_k) and nm_r.endswith(suf):
                            rec_by_e[int(nm_r[len(rec_pfx_k) : -len(suf)])] = r_obj
                for sk, sv in tmp_got["stats"].items():
                    stat_by_e[int(sv["expert"])] = (sk, sv)
                for (_ok, oe), ot in tmp_got["orig"].items():
                    orig_by_e[int(oe)] = ot
                del k_prep, res_k, tmp_got
                if torch.device(dev).type == "cuda" and torch.cuda.is_available():
                    try:
                        from fitq.convert.runtime.compat import is_unified_memory_device
                        if is_unified_memory_device(torch.device(dev)):
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

        for fc0, e0, _fk, _pos_sub, es_sub in unsaved_tasks:
            gs = sub_got_map[(fc0, e0)]
            if down:
                for e_i in es_sub:
                    if e_i in srec_by_e:
                        gs["records"].append(srec_by_e[e_i])
            for e_i in es_sub:
                if e_i in rec_by_e:
                    gs["records"].append(rec_by_e[e_i])
                if e_i in stat_by_e:
                    sk, sv = stat_by_e[e_i]
                    gs["stats"][sk] = sv
                if e_i in orig_by_e:
                    gs["orig"][(kind_s, e_i)] = orig_by_e[e_i]

    if chunks is not None:
        batch_items = [(fk, sub_got_map[(fc0, e0)]) for fc0, e0, fk, _ps, _es in unsaved_tasks]
        if ctx.expert_names is not None:
            from fitq.format.writer import pack_expert_part
            for _, part in batch_items:
                pack_expert_part(part, ctx.expert_names)
        if len(batch_items) > 1 and hasattr(chunks, "save_batch"):
            chunks.save_batch(batch_items)
        else:
            for key, got_sub in batch_items:
                chunks.save(key, got_sub)
    for fc0, e0, _fk, _ps, _es in unsaved_tasks:
        got_by_chunk[fc0][e0] = sub_got_map[(fc0, e0)]
