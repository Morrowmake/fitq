# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Wave 1 capture, prefetch, offloading, pool-pruning, and CPU-affinity helpers for ``fitq.convert``."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import torch

from fitq.convert.dense_io import BoundedLayerPrefetcher
from fitq.convert.runtime.workers import live_workers, multi_host_enabled

_DISABLED_ENV = frozenset({"0", "off", "false", "no"})
_ENABLED_ENV = frozenset({"1", "on", "true", "yes"})


# ----------------------------------------------------------------------------------------------------------------------
# 1. Affinity-aware worker CPU thread caps
# ----------------------------------------------------------------------------------------------------------------------
def get_affinity_cpu_count() -> int:
    """Return the number of CPUs available in this process's OS affinity mask (falls back to ``os.cpu_count``)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, int(os.cpu_count() or 1))


@dataclass(frozen=True)
class AffinityThreadPlan:
    """Per-rank CPU thread limits derived from process CPU affinity and local GPU rank count."""

    avail_cpus: int
    local_ranks: int
    per_rank_cpus: int
    torch_threads: int
    omp_threads: int
    read_threads: int
    stream_read_threads: int
    hash_threads: int
    capped: bool


def infer_local_worker_ranks(a, work: Path | None = None) -> int:
    """Infer local concurrent GPU worker ranks sharing this host's CPU affinity mask."""
    raw_explicit = os.environ.get("FITQ_LOCAL_RANKS", "").strip()
    if raw_explicit:
        try:
            return max(1, int(raw_explicit))
        except ValueError:
            pass
    ranks = 1
    raw_local = os.environ.get("LOCAL_WORLD_SIZE", "").strip()
    has_local_ws = False
    if raw_local:
        try:
            ranks = max(ranks, int(raw_local))
            has_local_ws = True
        except ValueError:
            pass
    if multi_host_enabled():
        if work is not None and (getattr(a, "worker", False) or getattr(a, "expert_workers", False)):
            try:
                idle_m = max(1.0, float(getattr(a, "lead_claim_idle_min", 5.0) or 5.0))
                local_w = len(live_workers(Path(work), idle_m, local_only=True))
                ranks = max(ranks, local_w + (0 if getattr(a, "worker", False) else 1))
            except Exception:
                pass
        return max(1, int(ranks))
    if not has_local_ws:
        raw_ws = os.environ.get("WORLD_SIZE", "").strip()
        if raw_ws:
            try:
                ranks = max(ranks, int(raw_ws))
            except ValueError:
                pass
    ranks = max(ranks, int(getattr(a, "capture_shards", 1) or 1))
    if getattr(a, "worker", False) or getattr(a, "expert_workers", False):
        ranks = max(ranks, 2)
        if work is not None:
            try:
                idle_m = max(1.0, float(getattr(a, "lead_claim_idle_min", 5.0) or 5.0))
                ranks = max(ranks, len(live_workers(Path(work), idle_m, local_only=True)) + 1)
            except Exception:
                pass
    return max(1, int(ranks))


def plan_affinity_worker_threads(
    requested_threads: int,
    requested_read_threads: int,
    *,
    local_ranks: int = 1,
    affinity_cpus: int | None = None,
) -> AffinityThreadPlan:
    """Compute bounded per-rank CPU thread counts preventing oversubscription on low-core multi-GPU hosts."""
    avail = max(1, int(get_affinity_cpu_count() if affinity_cpus is None else affinity_cpus))
    ranks = max(1, int(local_ranks))
    req_t = max(1, int(requested_threads))
    req_r = max(0, int(requested_read_threads))
    per_rank = max(1, avail // ranks)
    multi_or_tight = (ranks > 1) or (req_t > avail)

    if multi_or_tight:
        torch_t = max(1, min(req_t, per_rank))
        read_t = 0 if req_r == 0 else max(1, min(req_r, min(4, per_rank)))
        stream_read_t = max(1, min(8, per_rank))
        hash_t = max(1, min(4, per_rank))
        capped = (torch_t < req_t) or (read_t < req_r) or (stream_read_t < 8) or (ranks > 1 and avail < ranks * req_t)
    else:
        torch_t = max(1, min(req_t, avail))
        read_t = 0 if req_r == 0 else max(1, min(req_r, avail))
        stream_read_t = max(1, min(8, avail))
        hash_t = max(1, min(4, avail))
        capped = (torch_t < req_t) or (read_t < req_r)

    return AffinityThreadPlan(
        avail_cpus=avail,
        local_ranks=ranks,
        per_rank_cpus=per_rank,
        torch_threads=torch_t,
        omp_threads=torch_t,
        read_threads=read_t,
        stream_read_threads=stream_read_t,
        hash_threads=hash_t,
        capped=bool(capped),
    )


def apply_affinity_worker_threads(
    plan: AffinityThreadPlan,
    *,
    env: dict[str, str] | None = None,
    apply_torch: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> AffinityThreadPlan:
    """Apply an ``AffinityThreadPlan`` to PyTorch, OpenMP/BLAS env vars, and stream reader/hasher knobs."""
    target_env = os.environ if env is None else env
    if apply_torch:
        torch.set_num_threads(plan.torch_threads)
        try:
            torch.set_num_interop_threads(max(1, min(2, plan.per_rank_cpus)))
        except RuntimeError:
            pass
    if plan.capped:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            target_env[k] = str(plan.omp_threads)
        target_env.setdefault("FITQ_READ_THREADS", str(plan.stream_read_threads))
        target_env.setdefault("FITQ_HASH_THREADS", str(plan.hash_threads))
        if log_fn is not None:
            log_fn(
                f"cpu threads: affinity={plan.avail_cpus} cores / {plan.local_ranks} ranks -> "
                f"torch={plan.torch_threads}, read={plan.read_threads}, "
                f"stream_read={target_env.get('FITQ_READ_THREADS')}, hash={target_env.get('FITQ_HASH_THREADS')}"
            )
    else:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            target_env.setdefault(k, str(plan.omp_threads))
    return plan


# ----------------------------------------------------------------------------------------------------------------------
# 2. Right-pad S_eff batch trimming (0-bit exact for causal models)
# ----------------------------------------------------------------------------------------------------------------------
def compute_trimmed_seq_len(vm_b: torch.Tensor | None, seq_len: int, *, align: int = 64) -> int:
    """Return ``ceil_align(max_active_len(vm_b))`` capped at ``seq_len`` (0-bit exact for causal forwards)."""
    s_full = int(seq_len)
    if vm_b is None or s_full <= 0:
        return s_full
    if os.environ.get("FITQ_TRIM_PAD", "1").strip().lower() in _DISABLED_ENV:
        return s_full
    al = max(1, int(align))
    if s_full <= al:
        return s_full
    vm_bool = vm_b.to(dtype=torch.bool) if vm_b.dtype != torch.bool else vm_b
    active_cols = vm_bool.any(dim=0) if vm_bool.ndim >= 2 else vm_bool
    nz = torch.nonzero(active_cols, as_tuple=False)
    if nz.numel() == 0:
        return min(s_full, al)
    last_active = int(nz[-1].item()) + 1
    s_eff = ((last_active + al - 1) // al) * al
    return min(s_full, max(1, s_eff))


def pad_trimmed_output(y_eff: torch.Tensor, full_seq_len: int) -> torch.Tensor:
    """Right-pad ``y_eff`` ``[B, S_eff, ...]`` with zeros to ``[B, full_seq_len, ...]`` for fixed-row stream I/O."""
    s_full = int(full_seq_len)
    if int(y_eff.shape[1]) == s_full:
        return y_eff
    out = y_eff.new_zeros((int(y_eff.shape[0]), s_full, *y_eff.shape[2:]))
    out[:, : int(y_eff.shape[1])] = y_eff
    return out


# ----------------------------------------------------------------------------------------------------------------------
# 3. Super-batched PCIe sweep for genuinely CPU-offloaded MoE capture (24-32 GiB GPUs)
# ----------------------------------------------------------------------------------------------------------------------
class _CaptureSuperbatchAbort(Exception):
    """Internal control-flow signal raised during Phase A of offloaded MoE super-batched capture."""


def can_superbatch_offloaded_capture(ex, *, recd=None, with_up: bool = False, device=None) -> bool:
    """True when routed experts are genuinely CPU-offloaded and safe for M-batch super-batched PCIe sweeps."""
    raw_env = os.environ.get("FITQ_CAPTURE_SUPERBATCH_MOE", "auto").strip().lower()
    if raw_env in _DISABLED_ENV:
        return False
    if ex is None or with_up:
        return False
    if not hasattr(ex, "gate_up_proj") or not hasattr(ex, "down_proj"):
        return False
    if not callable(getattr(ex, "_fitq_eval_batch_fn", None)):
        return False
    if recd is not None and getattr(recd, "_online", None) is not None:
        return False
    dev_t = torch.device(device) if device is not None else torch.device("cpu")
    is_offloaded = bool(
        (ex.gate_up_proj.device.type == "cpu" or getattr(ex, "_offload_experts", False))
        and (dev_t.type == "cuda" or raw_env in _ENABLED_ENV)
    )
    return is_offloaded


def _eval_batch_with_oom_split(batch_fn, ex, calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], dev):
    try:
        return batch_fn(ex, calls, dev=dev)
    except torch.cuda.OutOfMemoryError:
        if len(calls) <= 1:
            raise
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mid = len(calls) // 2
    return _eval_batch_with_oom_split(batch_fn, ex, calls[:mid], dev) + _eval_batch_with_oom_split(
        batch_fn, ex, calls[mid:], dev
    )


def ensure_superbatch_proxy(ex) -> Callable[[], None]:
    """Ensure ``ex.forward`` checks ``ex._fitq_superbatch_override`` before delegating; returns restore callback."""
    if getattr(ex, "_fitq_superbatch_proxied", False):
        return lambda: None
    orig_fwd = ex.forward

    def _proxied_fwd(hidden_states, top_k_index, top_k_weights, *args, **kw):
        ov = getattr(ex, "_fitq_superbatch_override", None)
        if ov is not None:
            return ov(hidden_states, top_k_index, top_k_weights, *args, **kw)
        return orig_fwd(hidden_states, top_k_index, top_k_weights, *args, **kw)

    ex.forward = _proxied_fwd
    ex._fitq_superbatch_proxied = True

    def _restore() -> None:
        ex._fitq_superbatch_override = None
        if ex.forward is _proxied_fwd:
            ex.forward = orig_fwd
        ex._fitq_superbatch_proxied = False

    return _restore


def run_offloaded_capture_superbatch(
    *,
    arch,
    layer,
    l: int,
    ex,
    batches: list[dict[str, Any]],
    dev,
    hooks=None,
    recd=None,
    app_kw: dict | None = None,
    should_stop_fn: Callable[[], bool] | None = None,
    before_replay_fn: Callable[[dict[str, Any]], None] | None = None,
    after_replay_fn: Callable[[dict[str, Any], torch.Tensor], None] | None = None,
) -> bool:
    """Execute ``M`` capture batches with ONE PCIe sweep over CPU-offloaded expert chunks (0-bit exact).

    Each item in ``batches`` has ``{"i": int, "x": Tensor, "ids": Tensor, "vm": Tensor|None, "s_full": int, "s_eff": int}``.
    Returns ``True`` if executed via super-batch, or ``False`` if caller should run standard per-batch loop.
    """
    if len(batches) < 2:
        return False
    batch_fn = getattr(ex, "_fitq_eval_batch_fn", None)
    if not callable(batch_fn):
        return False
    kw = dict(app_kw or {})
    prev_hooks_on = hooks.on if hooks is not None else None
    prev_recd_on = recd.on if recd is not None else None
    captured_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    box: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _capture_abort(hs: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor, *_a, **_kw):
        box.append((hs.detach().cpu(), idx.detach().cpu(), wts.detach().cpu()))
        raise _CaptureSuperbatchAbort()

    try:
        # Phase A: run pre-MoE prefix per batch with hooks/recd paused to capture routed-expert inputs.
        import contextlib
        if hooks is not None:
            hooks.on = False
        if recd is not None:
            recd.on = False
        ex._fitq_superbatch_override = _capture_abort
        for item in batches:
            box.clear()
            x_in = item["x"].to(dev, non_blocking=False) if item["x"].device != torch.device(dev) else item["x"]
            sc_seq_len = item.get("sc_seq_len")
            sc_cm = (
                arch.bind_sidecar(
                    {k: v.to(dev, non_blocking=False) for k, v in (item.get("sc_in") or {}).items()},
                    None,
                    sc_seq_len,
                    valid_mask=item["vm"],
                )
                if sc_seq_len is not None
                else contextlib.nullcontext()
            )
            aborted = False
            try:
                with sc_cm:
                    arch.run_layer(layer, l, x_in, item["ids"], **kw)
            except _CaptureSuperbatchAbort:
                aborted = True
            finally:
                del x_in
            if not aborted or len(box) != 1:
                return False
            captured_calls.append(box[0])

        # Phase B: ONE PCIe sweep over CPU-offloaded expert chunks for all M captured batches.
        ex._fitq_superbatch_override = None
        routed_outs = _eval_batch_with_oom_split(batch_fn, ex, captured_calls, dev)
        del captured_calls

        # Phase C: replay each batch in exact row order with hooks/recd active and zero expert PCIe traffic.
        if hooks is not None:
            hooks.on = bool(prev_hooks_on)
        if recd is not None:
            recd.on = bool(prev_recd_on)
        for item, r_out_cpu in zip(batches, routed_outs):
            if should_stop_fn is not None and should_stop_fn():
                break
            used = [False]

            def _replay_one(hs: torch.Tensor, _idx: torch.Tensor, _wts: torch.Tensor, *_a, _ro=r_out_cpu, _u=used, **_kw):
                if _u[0]:
                    raise RuntimeError("offloaded capture super-batch replay invoked experts more than once")
                _u[0] = True
                return _ro.to(device=hs.device, dtype=hs.dtype)

            ex._fitq_superbatch_override = _replay_one
            if hooks is not None:
                hooks.valid_mask = item["vm"]
                hooks.reset_call()
            if recd is not None:
                recd.valid_mask = item["vm"]
            if before_replay_fn is not None:
                before_replay_fn(item)
            x_in = item["x"].to(dev, non_blocking=False) if item["x"].device != torch.device(dev) else item["x"]
            sc_seq_len = item.get("sc_seq_len")
            sc_out: dict[str, torch.Tensor] | None = {} if (sc_seq_len is not None and item.get("sc_want_out")) else None
            sc_cm = (
                arch.bind_sidecar(
                    {k: v.to(dev, non_blocking=False) for k, v in (item.get("sc_in") or {}).items()},
                    sc_out,
                    sc_seq_len,
                    valid_mask=item["vm"],
                )
                if sc_seq_len is not None
                else contextlib.nullcontext()
            )
            with sc_cm:
                y_eff = arch.run_layer(layer, l, x_in, item["ids"], **kw)
            del x_in
            if sc_out is not None and item.get("on_sc_out") is not None:
                item["on_sc_out"](item["i"], sc_out)
            y_out = y_eff if item.get("keep_trimmed") else pad_trimmed_output(y_eff, item["s_full"])
            if after_replay_fn is not None:
                after_replay_fn(item, y_out)
        return True
    finally:
        ex._fitq_superbatch_override = None
        if hooks is not None and prev_hooks_on is not None:
            hooks.on = prev_hooks_on
        if recd is not None and prev_recd_on is not None:
            recd.on = prev_recd_on


def run_serial_capture_stream(
    *,
    arch,
    layer,
    l: int,
    ai: int,
    par: int,
    st,
    bs: int,
    dev,
    streams: dict,
    hooks,
    recd,
    utap: dict,
    comp_input: Callable,
    app_kw: dict,
    low_disk_reclaim: bool,
    with_up: bool = False,
    stop_on_recd_done: bool = False,
    serial_receipts: dict | None = None,
    trimmed_receipts: set[str] | None = None,
    sidecar_store=None,
    sidecar_receipts: dict | None = None,
) -> None:
    """Run one serial capture stream pass with ``S_eff`` right-pad trimming and offloaded MoE super-batching."""
    import contextlib
    from fitq.convert.capture import UpstreamTap
    from fitq.convert.runtime.sidecar import stream_seq_lens_for_io
    from fitq.convert.runtime.streamio import stream_reader, stream_writer

    seq_full = int(st.ids.shape[1])
    use_sidecar = sidecar_store is not None
    has_carry_s = (
        ai in getattr(st, "carry", {})
        or (ai + 1) in getattr(st, "carry", {})
    )
    sl_s = stream_seq_lens_for_io(st) if (use_sidecar and not has_carry_s) else None
    ex = arch.experts(layer) if hasattr(arch, "experts") else None
    use_sb = bool(
        can_superbatch_offloaded_capture(ex, recd=recd, with_up=with_up, device=dev)
        and st.N > bs
    )
    sb_max_m = 4 if st.name == "pool" else 8

    def _stop_now() -> bool:
        return bool(
            stop_on_recd_done
            and recd is not None
            and recd.stop_at is not None
            and int(recd.counts.min()) >= recd.stop_at
        )

    def _embed_in(ids_in: torch.Tensor) -> torch.Tensor:
        return arch.sidecar_embed(ids_in, seq_full) if use_sidecar else arch.embed(ids_in)

    with (
        stream_writer(st, 1 - par, bs, dev, generation=ai + 1, compute_digest=True, seq_lens=sl_s) as out,
        (
            sidecar_store.open_step(st.name, ai, bs, dev, seq_lens=sl_s, skip_writers=bool(stop_on_recd_done))
            if use_sidecar
            else contextlib.nullcontext()
        ) as step_io,
        contextlib.ExitStack() as rd,
    ):
        it = (
            iter(rd.enter_context(stream_reader(
                st, par, bs, dev, drop=True, generation=ai, reclaim_consumed=low_disk_reclaim, seq_lens=sl_s
            )))
            if ai > 0
            else None
        )
        cit = (
            iter(rd.enter_context(stream_reader(streams["comp"], par, bs, dev, drop=False)))
            if (with_up and ai > 0)
            else None
        )

        def _run_one(i_b: int, rows_b: slice, x_b, hx_b, vm_raw) -> None:
            s_eff = compute_trimmed_seq_len(vm_raw, seq_full)
            ids_b = st.ids[rows_b]
            if s_eff < seq_full:
                ids_in = ids_b[:, :s_eff].contiguous()
                vm_in = vm_raw[:, :s_eff].contiguous() if vm_raw is not None else None
                if x_b is None:
                    x_in = _embed_in(ids_in)
                elif int(x_b.shape[1]) == s_eff:
                    x_in = x_b
                else:
                    x_in = x_b[:, :s_eff].contiguous()
            else:
                ids_in, vm_in = ids_b, vm_raw
                x_in = x_b if x_b is not None else _embed_in(ids_in)
            sc_in = step_io.next_inputs(s_eff) if step_io is not None else None
            sc_out: dict[str, torch.Tensor] | None = {} if (step_io is not None and step_io.has_writers) else None
            if hooks is not None:
                hooks.valid_mask = vm_in
                hooks.reset_call()
            if recd is not None:
                recd.valid_mask = vm_in
            tap = utap.get("t")
            with torch.no_grad():
                if with_up and tap is not None:
                    tap.valid_mask = vm_in
                    tap.first()
                sc_cm = arch.bind_sidecar(sc_in, sc_out, seq_full, valid_mask=vm_in) if use_sidecar else contextlib.nullcontext()
                with sc_cm:
                    y_eff = arch.run_layer(layer, l, x_in, ids_in, **app_kw)
                if with_up:
                    fwd = lambda h: arch.run_layer(layer, l, h, ids_in, **app_kw)  # noqa: E731
                    xt_raw = next(cit)[2] if cit is not None else comp_input(l, par, rows_b)
                    xt = xt_raw[:, :s_eff].contiguous() if s_eff < seq_full else xt_raw
                    hooks.on = False
                    if recd is not None:
                        recd.on = False
                    try:
                        if tap is None:
                            tap = utap["t"] = UpstreamTap(layer, dict(hooks.leader), force_fp64=hooks._force_fp64)
                            tap.valid_mask = vm_in
                            x0_up = arch.embed(ids_in) if l == 0 else (
                                hx_b[:, :s_eff].contiguous().to(dev) if s_eff < seq_full else hx_b.to(dev)
                            )
                            tap.pair(fwd, x0_up, xt)
                        else:
                            tap.valid_mask = vm_in
                            tap.second(fwd, xt)
                    finally:
                        hooks.on = True
                        if recd is not None:
                            recd.on = True
            if step_io is not None and sc_out is not None:
                step_io.put_outputs(i_b, sc_out)
            out.put(i_b, y_eff if out.seq_lens is not None else pad_trimmed_output(y_eff, seq_full))

        if use_sb:
            sb_buf: list[dict] = []
            sb_bytes = 0
            sb_cap_bytes = 2 << 30
            stopped = False

            def _flush() -> None:
                nonlocal use_sb, sb_bytes
                if not sb_buf:
                    return
                ran = False
                if len(sb_buf) >= 2:
                    with torch.no_grad():
                        ran = run_offloaded_capture_superbatch(
                            arch=arch, layer=layer, l=l, ex=ex, batches=sb_buf, dev=dev,
                            hooks=hooks, recd=recd, app_kw=app_kw, should_stop_fn=_stop_now,
                            after_replay_fn=lambda it_d, y_f: out.put(it_d["i"], y_f),
                        )
                if not ran:
                    use_sb = False
                    for item in sb_buf:
                        if _stop_now():
                            break
                        x_dev = item["x"].to(dev) if item["x"].device != torch.device(dev) else item["x"]
                        if hooks is not None:
                            hooks.valid_mask = item["vm"]
                            hooks.reset_call()
                        if recd is not None:
                            recd.valid_mask = item["vm"]
                        sc_out_f: dict[str, torch.Tensor] | None = {} if (step_io is not None and step_io.has_writers) else None
                        sc_cm_f = (
                            arch.bind_sidecar(
                                {k: v.to(dev) for k, v in (item.get("sc_in") or {}).items()},
                                sc_out_f,
                                seq_full,
                                valid_mask=item["vm"],
                            )
                            if use_sidecar
                            else contextlib.nullcontext()
                        )
                        with torch.no_grad(), sc_cm_f:
                            y_e = arch.run_layer(layer, l, x_dev, item["ids"], **app_kw)
                        if step_io is not None and sc_out_f is not None:
                            step_io.put_outputs(item["i"], sc_out_f)
                        out.put(item["i"], y_e if out.seq_lens is not None else pad_trimmed_output(y_e, item["s_full"]))
                sb_buf.clear()
                sb_bytes = 0

            for i in range(0, st.N, bs):
                if _stop_now():
                    stopped = True
                    break
                rows = slice(i, min(st.N, i + bs))
                vm_b = st.valid_mask[rows] if getattr(st, "valid_mask", None) is not None else None
                x_raw, hx_raw = (next(it)[2:] if it is not None else (None, None))
                if not use_sb:
                    _run_one(i, rows, x_raw, hx_raw, vm_b)
                    continue
                s_eff = compute_trimmed_seq_len(vm_b, seq_full)
                ids_in = st.ids[rows][:, :s_eff].contiguous() if s_eff < seq_full else st.ids[rows]
                vm_in = (vm_b[:, :s_eff].contiguous() if (vm_b is not None and s_eff < seq_full) else vm_b)
                if x_raw is not None:
                    x_cpu = (
                        x_raw.detach().cpu()
                        if int(x_raw.shape[1]) == s_eff
                        else (x_raw[:, :s_eff].contiguous().cpu() if s_eff < seq_full else x_raw.detach().cpu())
                    )
                else:
                    x_cpu = _embed_in(ids_in).detach().cpu()
                item_d: dict[str, Any] = {
                    "i": i, "x": x_cpu, "ids": ids_in, "vm": vm_in, "s_full": seq_full, "s_eff": s_eff,
                    "keep_trimmed": out.seq_lens is not None,
                }
                if use_sidecar and step_io is not None:
                    sc_in_b = {k: v.detach().cpu() for k, v in step_io.next_inputs(s_eff).items()}
                    item_d["sc_in"] = sc_in_b
                    item_d["sc_seq_len"] = seq_full
                    item_d["sc_want_out"] = step_io.has_writers
                    item_d["on_sc_out"] = step_io.put_outputs
                    sb_bytes += sum(int(v.numel()) * int(v.element_size()) for v in sc_in_b.values())
                sb_buf.append(item_d)
                sb_bytes += int(x_cpu.numel()) * int(x_cpu.element_size())
                if len(sb_buf) >= sb_max_m or sb_bytes >= sb_cap_bytes:
                    _flush()
            if not stopped:
                _flush()
        else:
            for i in range(0, st.N, bs):
                if _stop_now():
                    break
                rows = slice(i, min(st.N, i + bs))
                vm_b = st.valid_mask[rows] if getattr(st, "valid_mask", None) is not None else None
                x_raw, hx_raw = (next(it)[2:] if it is not None else (None, None))
                _run_one(i, rows, x_raw, hx_raw, vm_b)
    if out.digest is not None and serial_receipts is not None:
        serial_receipts[st.name] = (out.end_row, out.digest.hexdigest())
        if out.seq_lens is not None and trimmed_receipts is not None:
            trimmed_receipts.add(st.name)
    if step_io is not None and step_io.written_receipts and sidecar_receipts is not None:
        sidecar_receipts[st.name] = dict(step_io.written_receipts)


# ----------------------------------------------------------------------------------------------------------------------
# 4. Early last_pool_layer pruning from verified hout / sensitivity base routing counts
# ----------------------------------------------------------------------------------------------------------------------
def _normalize_route_counts_map(raw: Any, *, num_experts: int) -> dict[int, list[int]] | None:
    """Normalize either ``{layer: [E]}`` or ``{domain: {layer: [E]}}`` into ``{layer_int: [int_0..E-1]}``."""
    if not isinstance(raw, dict) or not raw or int(num_experts) <= 0:
        return None
    E = int(num_experts)
    out: dict[int, list[int]] = {}
    sample_val = next(iter(raw.values()))
    if isinstance(sample_val, dict):
        # Per-domain {dom: {layer_str: [E]}} -> sum across all domains
        for dom_map in raw.values():
            if not isinstance(dom_map, dict):
                continue
            for lk, vec in dom_map.items():
                try:
                    li = int(lk)
                except (TypeError, ValueError):
                    continue
                if not isinstance(vec, (list, tuple)) or len(vec) != E:
                    continue
                vals: list[int] = []
                valid = True
                for x in vec:
                    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or float(x) < 0:
                        valid = False
                        break
                    vals.append(int(x))
                if not valid:
                    continue
                prev = out.get(li)
                out[li] = [a + b for a, b in zip(prev, vals)] if prev is not None else vals
        return out or None
    for lk, vec in raw.items():
        try:
            li = int(lk)
        except (TypeError, ValueError):
            continue
        if isinstance(vec, torch.Tensor):
            vec = vec.detach().cpu().tolist()
        if not isinstance(vec, (list, tuple)) or len(vec) != E:
            continue
        vals = []
        valid = True
        for x in vec:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or float(x) < 0:
                valid = False
                break
            vals.append(int(x))
        if valid:
            out[li] = vals
    return out or None


def discover_verified_route_counts(
    *,
    hsrc=None,
    width_map_path: str | Path | None = None,
    ids_sha256: str | None = None,
    base_ids_sha256: str | None = None,
    calib_n: int = 0,
    num_experts: int = 0,
) -> dict[int, list[int]] | None:
    """Discover verified per-layer base routing counts (exact or guaranteed lower bound) from ``hout`` or ``sens``.

    Fail-closed: ignores any source whose text digest or row-count bound cannot be verified against this run.
    """
    if int(num_experts) <= 0:
        return None
    # 1. H_out manifest (already SHA-256 and model/text verified by HoutSource.__init__)
    manifest = getattr(hsrc, "manifest", None) if hsrc is not None else None
    if isinstance(manifest, dict):
        for key in ("base_route_counts", "route_counts"):
            norm = _normalize_route_counts_map(manifest.get(key), num_experts=num_experts)
            if norm:
                return norm
    # 2. Adjacent sensitivity report next to --width-map (only when ids_sha256 matches and rows <= calib_n)
    if width_map_path is not None and (ids_sha256 or base_ids_sha256):
        wm_dir = Path(width_map_path).resolve().parent
        cands = [wm_dir / "sensitivity.json", wm_dir / "sens.json", wm_dir / "sensitivity" / "sensitivity.json"]
        for cp in cands:
            if not cp.is_file():
                continue
            try:
                doc = json.loads(cp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(doc, dict):
                continue
            doc_text = doc.get("text") if isinstance(doc.get("text"), dict) else {}
            doc_sha = doc.get("ids_sha256") or doc_text.get("ids_sha256")
            doc_base_sha = doc.get("base_ids_sha256") or doc_text.get("base_ids_sha256")
            sha_ok = bool(
                (base_ids_sha256 and doc_base_sha == base_ids_sha256)
                or (ids_sha256 and doc_sha == ids_sha256)
            )
            if not sha_ok:
                continue
            doc_rows = doc.get("rows") or doc.get("calib_n") or doc_text.get("rows")
            if calib_n > 0 and doc_rows is not None:
                try:
                    if int(doc_rows) > int(calib_n):
                        continue
                except (TypeError, ValueError):
                    continue
            elif calib_n > 0 and doc_rows is None and not (base_ids_sha256 and doc_base_sha == base_ids_sha256):
                continue
            norm = _normalize_route_counts_map(doc.get("route_counts"), num_experts=num_experts)
            if norm:
                return norm
    return None


def compute_last_pool_layer(
    todo: set[int] | list[int],
    *,
    stop_at: int | None,
    num_experts: int,
    base_route_counts: dict[int, list[int]] | None = None,
    need_mtp_stream: bool = False,
    looped: bool = False,
    record_to: str | None = None,
) -> int | None:
    """Compute exact ``last_layer_needing_pool`` from verified base routing counts.

    - Returns ``None`` if ``todo`` is empty.
    - Returns ``max(todo)`` whenever pruning is unsafe (``looped``, ``need_mtp_stream``, ``record_to``,
      no verified ``base_route_counts``, or non-positive ``stop_at``).
    - Scans backwards from ``max(todo)``: any tail layer whose verified minimum per-expert base count
      is ``>= stop_at`` is mathematically guaranteed to take 0 pool calls and can skip the pool pass.
    - Returns ``-1`` when every layer in ``todo`` is provably covered by base rows alone.
    """
    if not todo:
        return None
    layers_desc = sorted((int(x) for x in todo), reverse=True)
    if (
        looped
        or need_mtp_stream
        or record_to
        or stop_at is None
        or int(stop_at) <= 0
        or int(num_experts) <= 0
        or not base_route_counts
    ):
        return layers_desc[0]
    E = int(num_experts)
    floor = int(stop_at)
    for l in layers_desc:
        cnt = base_route_counts.get(l)
        if cnt is None or len(cnt) != E:
            return l
        if min(cnt) < floor:
            return l
    return -1


# ----------------------------------------------------------------------------------------------------------------------
# 5. Unified DriverLayerPrefetcher wiring AsyncBlockFPPrefetcher + BoundedLayerPrefetcher
# ----------------------------------------------------------------------------------------------------------------------
class DriverLayerPrefetcher:
    """1-layer-ahead prefetcher composing ``AsyncBlockFPPrefetcher`` (GPU FP4/FP8 decode) + ``BoundedLayerPrefetcher``."""

    def __init__(
        self,
        arch,
        *,
        dev: torch.device | str | None = None,
        thread_prefix: str = "fitq-prefetch",
        enabled: bool | None = None,
        bfp_prefetch_kwargs: dict | None = None,
    ):
        self.arch = arch
        self._raw_pf = BoundedLayerPrefetcher(arch, dev=dev, enabled=enabled, thread_prefix=thread_prefix)
        self._bfp = None
        if self._raw_pf.enabled and getattr(arch, "offload_experts", "auto") != "always":
            from fitq.convert.blockfp_prefetch import AsyncBlockFPPrefetcher, arch_has_blockfp, resolve_arch_device

            bfp_kw = dict(bfp_prefetch_kwargs or {})
            bfp_dev = resolve_arch_device(arch, dev)
            allow_mock = bool(bfp_kw.get("allow_mock_device", False))
            if arch_has_blockfp(arch) and (allow_mock or (bfp_dev is not None and bfp_dev.type == "cuda")):
                self._bfp = AsyncBlockFPPrefetcher(
                    arch,
                    dev=bfp_dev,
                    thread_prefix=f"{thread_prefix}-bfp",
                    **bfp_kw,
                )

    @property
    def blockfp_prefetch(self):
        return self._bfp

    def prefetch(self, nxt: int | None) -> bool:
        if nxt is None:
            return False
        if self._bfp is not None and self._bfp.submit(nxt):
            self._raw_pf.clear()
            return True
        return self._raw_pf.prefetch(nxt)

    def build(self, l: int, nxt: int | None = None):
        if self._bfp is not None:
            mod, fb_raw = self._bfp.take(l)
            if mod is not None:
                if nxt is not None:
                    self.prefetch(nxt)
                return mod
            if fb_raw is not None:
                mod = self.arch.build_layer(int(l), fb_raw)
                self._bfp.observe_built_module(mod)
                if nxt is not None:
                    self._raw_pf.prefetch(nxt)
                return mod
        mod = self._raw_pf.build(l, None if self._bfp is not None else nxt)
        if self._bfp is not None:
            self._bfp.observe_built_module(mod)
            if nxt is not None:
                self.prefetch(nxt)
        return mod

    def discard_pending(self) -> None:
        if self._bfp is not None:
            self._bfp.discard_pending()
        self._raw_pf.clear()

    def clear(self) -> None:
        self.discard_pending()

    def close(self) -> None:
        try:
            if self._bfp is not None:
                self._bfp.close()
        finally:
            self._raw_pf.close()
