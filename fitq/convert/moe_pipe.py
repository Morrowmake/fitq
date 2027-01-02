# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Bounded cross-layer MoE lead/worker pipeline overlap and off-critical-path part persistence.

Provides:
  - ``resolve_moe_pipeline_plan`` / ``moe_pipe_effective_window``: auto-enables bounded
    cross-layer MoE lead/worker overlap (default ``K = 1`` extra layer in flight -> window 2)
    on multi-GPU streamed MoE runs when ``up_on=False``, strictly bounded by ``--max-host-ram``
    (``FITQ_MAX_HOST_RAM_BYTES`` + cgroup headroom via ``runner.available_host_ram_bytes``) and
    scratch disk headroom on ``capd``, falling back cleanly to ``K = 0`` sync when tight.
  - ``AsyncPartSaver``: strictly 1-slot RAM-bounded background part writer for ``ChunkStore``
    moving ``torch.save`` + ``os.link`` off the GPU rounding critical path with loud error
    propagation and read-after-write consistency on ``load()`` / ``flush()``.
  - ``publish_moe_layer_tasks``: concurrent atomic persistence of ``L###.dense.pt`` and
    ``L###.calls.pt`` before advancing the lead to layer ``L+1``.
  - ``moe_layer_parts_ready`` & ``assemble_saved_moe_parts``: fast readiness polling and
    parallel CPU part loading + canonical 0-bit-exact record assembly for ``AsyncLayerCommitter``.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable

import torch

from fitq.convert.runner import available_host_ram_bytes, count_reclaimable_cache_env
from fitq.format.records import SignVector

DEFAULT_MOE_PIPE_RAM_RESERVE_BYTES = 2 << 30    # >= 2 GiB free host RAM headroom
DEFAULT_MOE_PIPE_DISK_RESERVE_BYTES = 2 << 30   # >= 2 GiB free scratch disk headroom
DEFAULT_PART_SAVE_RAM_RESERVE_BYTES = 2 << 30   # >= 2 GiB free host RAM for 1-slot async part save
DEFAULT_MOE_PIPE_SPILL_RAM_CAP_BYTES = 1 << 30  # <= 1 GiB RAM buffer overhead per spilled layer on discrete GPUs
DEFAULT_UMA_PIPE_RESERVE_MIN_BYTES = 24 << 30   # matches expert_batch.unified_safe_avail_bytes minimum reserve
_MIN_LAYER_CALLS_EST_BYTES = 64 << 20           # 64 MiB floor for guard arithmetic on tiny fixtures


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "off", "false", "no")


def _default_free_disk_bytes(path: Path) -> int | None:
    p = Path(path)
    try:
        while not p.exists() and p != p.parent:
            p = p.parent
        return int(shutil.disk_usage(p).free)
    except OSError:
        return None


def _detect_unified_memory(device: str | torch.device | None) -> tuple[bool, int | None]:
    """Return ``(is_unified_cuda, total_bytes_or_None)`` for ``device`` without touching CUDA when ``device is None``."""
    if device is None:
        return False, None
    try:
        dev_obj = torch.device(device)
    except Exception:
        return False, None
    if dev_obj.type != "cuda":
        return False, None
    try:
        from fitq.convert.runtime.compat import is_unified_memory_device, mem_get_info

        if not is_unified_memory_device(dev_obj):
            return False, None
        try:
            _free, total = mem_get_info(dev_obj)
            return True, int(total)
        except Exception:
            return True, None
    except Exception:
        return False, None


def _is_on_shm(path: Path) -> bool:
    try:
        res = str(Path(path).resolve())
        return res == "/dev/shm" or res.startswith("/dev/shm/")
    except OSError:
        return False


def _resolve_uma_ram_budget(
    *,
    per_disk_bytes: int,
    est_layer_raw_bytes: int,
    capture_spill: bool,
    unified_memory: bool,
    unified_total_bytes: int | None,
    avail_ram_bytes: int | None,
    ram_reserve_bytes: int,
    capd_on_shm: bool = False,
) -> tuple[int, int, str]:
    """Return ``(per_layer_ram_bytes, effective_ram_reserve_bytes, ram_guard_reason)``.

    Distinguishes on-disk ``--capture-spill`` bytes from resident host RAM while reserving GPU
    working-set headroom on unified-memory CUDA devices so huge MoE layers clamp cleanly at startup.
    When ``capd_on_shm`` is True (``/dev/shm`` tmpfs), spilled calls remain RAM-backed and receive no discount.
    """
    per_disk = max(_MIN_LAYER_CALLS_EST_BYTES, int(per_disk_bytes))
    raw_b = max(0, int(est_layer_raw_bytes))
    if capture_spill and not capd_on_shm:
        if unified_memory:
            calls_ram = min(per_disk, max(DEFAULT_MOE_PIPE_SPILL_RAM_CAP_BYTES, per_disk // 4))
        else:
            calls_ram = min(per_disk, DEFAULT_MOE_PIPE_SPILL_RAM_CAP_BYTES)
        per_ram = calls_ram + raw_b
    else:
        per_ram = per_disk + raw_b
    if unified_memory:
        tot_b = (
            int(unified_total_bytes)
            if (unified_total_bytes is not None and int(unified_total_bytes) > 0)
            else int(avail_ram_bytes or 0)
        )
        uma_base = max(DEFAULT_UMA_PIPE_RESERVE_MIN_BYTES, int(0.20 * tot_b))
        # Unified pool simultaneously holds OS/CUDA reserve + active layer weights & capture/rounding workspace.
        eff_reserve = max(int(ram_reserve_bytes), uma_base + 2 * raw_b)
        return per_ram, eff_reserve, "unified_memory_guard"
    return per_ram, int(ram_reserve_bytes), "host_ram_guard"


class MoePipeClampLogger:
    """Deduplicates consecutive identical MoE pipeline clamp messages across layers."""

    def __init__(self) -> None:
        self._last_clamped_reason: str | None = None

    def update(self, layer: int, window: int, plan_window: int, reason: str) -> str | None:
        if int(window) == 1 and int(plan_window) > 1:
            if self._last_clamped_reason == reason:
                return None
            self._last_clamped_reason = reason
            return f"moe cross-layer pipeline: clamping to sync K=0 before layer {layer} ({reason})"
        if int(window) > 1 and self._last_clamped_reason is not None:
            self._last_clamped_reason = None
            return f"moe cross-layer pipeline: resumed window={window} before layer {layer} ({reason})"
        return None


@dataclass(frozen=True)
class MoePipePlan:
    """Resolved cross-layer MoE pipeline configuration and headroom diagnostics."""

    enabled: bool
    window: int                  # max pending captured layers (2 = 1 rounding + 1 extra in flight; 1 = K=0 sync)
    extra_inflight: int          # max extra layers in flight beyond the active rounding layer (window - 1)
    reason: str
    avail_ram_bytes: int | None
    free_disk_bytes: int | None
    per_layer_ram_bytes: int
    per_layer_disk_bytes: int
    capture_spill: bool = False
    unified_memory: bool = False
    unified_total_bytes: int | None = None


def estimate_moe_layer_calls_bytes(streams: dict, arch, st) -> int:
    """Conservative upper-bound estimate of one MoE layer's recorded calls + dense task + ExpertTap scratch."""
    n_tok = 0
    for key in ("base", "long", "pool"):
        s_obj = streams.get(key)
        if s_obj is not None and hasattr(s_obj, "ids"):
            n_tok += int(s_obj.ids.shape[0]) * int(s_obj.ids.shape[1])
    if n_tok <= 0:
        return 0
    d_model = 0
    for kname in ("expert_hidden_size", "hidden_size"):
        try:
            v = st.value(arch.tc, kname)
            if v:
                d_model = int(v)
                break
        except Exception:
            pass
    if d_model <= 0:
        d_model = int(getattr(arch, "D", 0) or getattr(arch, "W", 0) or 0)
    top_k = 0
    for kname in ("num_experts_per_tok", "top_k", "moe_k"):
        try:
            v = st.value(arch.tc, kname)
            if v:
                top_k = int(v)
                break
        except Exception:
            pass
    if top_k <= 0:
        top_k = 8
    elem_b = torch.empty((), dtype=getattr(arch, "dtype", torch.bfloat16)).element_size()
    # Recorded call payload: x [tok, D] in arch.dtype + idx [tok, top_k] int64 + w [tok, top_k] fp32
    calls_b = n_tok * (d_model * elem_b + top_k * 12)
    # Triu-packed dense H_in task (~6 symmetric D*D fp32 leaders / 2)
    dense_b = 3 * d_model * d_model * 4
    return int(calls_b + dense_b)


def _max_extra_slots_by_headroom(
    *,
    per_layer_ram_bytes: int,
    per_layer_disk_bytes: int,
    avail_ram_bytes: int | None,
    free_disk_bytes: int | None,
    ram_reserve_bytes: int,
    disk_reserve_bytes: int,
    cap_extra: int,
    ram_guard_reason: str = "host_ram_guard",
) -> tuple[int, str]:
    """Return ``(max_extra_slots, limiting_reason)`` bounded by host RAM and scratch disk headroom."""
    extra = max(0, int(cap_extra))
    reason = "ok"
    ram_unit = max(1, int(per_layer_ram_bytes))
    disk_unit = max(1, int(per_layer_disk_bytes))
    if avail_ram_bytes is not None:
        ram_headroom = int(avail_ram_bytes) - int(ram_reserve_bytes)
        if ram_headroom < ram_unit:
            return 0, ram_guard_reason
        ram_slots = ram_headroom // ram_unit
        if ram_slots < extra:
            extra = int(ram_slots)
            reason = "unified_memory_clamped" if ram_guard_reason == "unified_memory_guard" else "host_ram_clamped"
    if free_disk_bytes is not None:
        # Reserve disk for the active rounding layer + extra in-flight layers + disk_reserve_bytes
        disk_headroom = int(free_disk_bytes) - int(disk_reserve_bytes) - disk_unit
        if disk_headroom < disk_unit:
            return 0, "disk_guard"
        disk_slots = disk_headroom // disk_unit
        if disk_slots < extra:
            extra = int(disk_slots)
            reason = "disk_clamped"
    return max(0, extra), reason


def resolve_moe_pipeline_plan(
    *,
    is_moe: bool,
    expert_workers: bool,
    mode: str,
    up_on: bool,
    layer_diag_on: bool,
    looped: bool,
    record_to: str | None,
    dense_only: bool,
    n_todo: int,
    explicit_pipeline: int,
    est_calls_bytes: int,
    est_layer_raw_bytes: int,
    capd: Path,
    capture_spill: bool = False,
    device: str | torch.device | None = None,
    unified_memory: bool | None = None,
    unified_total_bytes: int | None = None,
    avail_ram_fn: Callable[[], int | None] | None = None,
    free_disk_fn: Callable[[Path], int | None] | None = None,
    ram_reserve_bytes: int = DEFAULT_MOE_PIPE_RAM_RESERVE_BYTES,
    disk_reserve_bytes: int = DEFAULT_MOE_PIPE_DISK_RESERVE_BYTES,
    env_enabled: bool | None = None,
) -> MoePipePlan:
    """Resolve bounded cross-layer MoE pipeline window (default ``K=1`` extra layer -> ``window=2``).

    Returns ``MoePipePlan(enabled=False, window=1, extra_inflight=0, ...)`` whenever:
      - Not a streamed multi-GPU MoE run with ``>= 2`` layers, or ``record_to`` / ``dense_only`` / ``looped`` /
        ``layer_diag_on`` is active.
      - ``up_on=True`` (upstream correction needs quantized layer ``L`` activations before capturing ``L+1``).
      - ``FITQ_MOE_PIPE=0|off`` (when ``explicit_pipeline == 0``).
      - Host RAM (honoring ``--max-host-ram`` / ``FITQ_MAX_HOST_RAM_BYTES``, cgroup caps, and unified-memory
        GPU working-set reserve) or ``capd`` free disk is below the safety threshold for 1 extra in-flight layer.
    """
    det_uma, det_tot = _detect_unified_memory(device) if unified_memory is None else (bool(unified_memory), None)
    uma_on = bool(det_uma)
    uma_tot = unified_total_bytes if unified_total_bytes is not None else det_tot
    per_disk = max(_MIN_LAYER_CALLS_EST_BYTES, int(est_calls_bytes))
    capd_on_shm = _is_on_shm(capd)
    per_ram, _, _ = _resolve_uma_ram_budget(
        per_disk_bytes=per_disk,
        est_layer_raw_bytes=est_layer_raw_bytes,
        capture_spill=bool(capture_spill),
        unified_memory=uma_on,
        unified_total_bytes=uma_tot,
        avail_ram_bytes=None,
        ram_reserve_bytes=ram_reserve_bytes,
        capd_on_shm=capd_on_shm,
    )

    def _off(why: str, aram: int | None = None, fdisk: int | None = None) -> MoePipePlan:
        return MoePipePlan(
            enabled=False,
            window=1,
            extra_inflight=0,
            reason=why,
            avail_ram_bytes=aram,
            free_disk_bytes=fdisk,
            per_layer_ram_bytes=per_ram,
            per_layer_disk_bytes=per_disk,
            capture_spill=bool(capture_spill),
            unified_memory=uma_on,
            unified_total_bytes=uma_tot,
        )

    if not is_moe:
        return _off("not_moe")
    if not expert_workers:
        return _off("single_gpu")
    if mode != "streamed":
        return _off("non_streamed")
    if up_on:
        return _off("upstream_correction")
    if layer_diag_on:
        return _off("layer_diag")
    if looped:
        return _off("looped")
    if record_to:
        return _off("record_to")
    if dense_only:
        return _off("dense_only")
    if int(n_todo) < 2:
        return _off("single_layer")

    want_env = _env_enabled("FITQ_MOE_PIPE", True) if env_enabled is None else bool(env_enabled)
    if int(explicit_pipeline) <= 0 and not want_env:
        return _off("env_disabled")

    get_ram = avail_ram_fn or (
        lambda: available_host_ram_bytes(
            fallback=None, use_sysconf_fallback=True, count_reclaimable_cache=count_reclaimable_cache_env()
        )
    )
    get_disk = free_disk_fn or _default_free_disk_bytes
    avail_ram = get_ram()
    free_disk = get_disk(capd)

    per_ram, eff_ram_reserve, ram_guard_why = _resolve_uma_ram_budget(
        per_disk_bytes=per_disk,
        est_layer_raw_bytes=est_layer_raw_bytes,
        capture_spill=bool(capture_spill),
        unified_memory=uma_on,
        unified_total_bytes=uma_tot,
        avail_ram_bytes=avail_ram,
        ram_reserve_bytes=ram_reserve_bytes,
        capd_on_shm=capd_on_shm,
    )

    target_extra = 1 if int(explicit_pipeline) <= 0 else max(0, int(explicit_pipeline) - 1)
    if target_extra == 0:
        return _off("explicit_k0", avail_ram, free_disk)

    allowed_extra, lim_reason = _max_extra_slots_by_headroom(
        per_layer_ram_bytes=per_ram,
        per_layer_disk_bytes=per_disk,
        avail_ram_bytes=avail_ram,
        free_disk_bytes=free_disk,
        ram_reserve_bytes=eff_ram_reserve,
        disk_reserve_bytes=disk_reserve_bytes,
        cap_extra=target_extra,
        ram_guard_reason=ram_guard_why,
    )
    if allowed_extra <= 0:
        return _off(lim_reason, avail_ram, free_disk)

    reason = (
        f"explicit_k{allowed_extra}" if int(explicit_pipeline) > 0 else f"auto_k{allowed_extra}"
    ) if lim_reason == "ok" else lim_reason
    return MoePipePlan(
        enabled=True,
        window=1 + allowed_extra,
        extra_inflight=allowed_extra,
        reason=reason,
        avail_ram_bytes=avail_ram,
        free_disk_bytes=free_disk,
        per_layer_ram_bytes=per_ram,
        per_layer_disk_bytes=per_disk,
        capture_spill=bool(capture_spill),
        unified_memory=uma_on,
        unified_total_bytes=uma_tot,
    )


def moe_pipe_effective_window(
    plan: MoePipePlan,
    *,
    measured_calls_bytes: int,
    est_layer_raw_bytes: int,
    capd: Path,
    capture_spill: bool | None = None,
    unified_memory: bool | None = None,
    unified_total_bytes: int | None = None,
    avail_ram_fn: Callable[[], int | None] | None = None,
    free_disk_fn: Callable[[Path], int | None] | None = None,
    ram_reserve_bytes: int = DEFAULT_MOE_PIPE_RAM_RESERVE_BYTES,
    disk_reserve_bytes: int = DEFAULT_MOE_PIPE_DISK_RESERVE_BYTES,
) -> tuple[int, str]:
    """Re-check live RAM/disk headroom before launching the next layer capture; returns ``(window, reason)``.

    Clamps dynamically to ``1`` (draining pending layers cleanly before capturing the next layer) if host
    RAM or scratch disk tightens mid-run.
    """
    if not plan.enabled or plan.extra_inflight <= 0:
        return 1, plan.reason
    get_ram = avail_ram_fn or (
        lambda: available_host_ram_bytes(
            fallback=None, use_sysconf_fallback=True, count_reclaimable_cache=count_reclaimable_cache_env()
        )
    )
    get_disk = free_disk_fn or _default_free_disk_bytes
    avail_ram = get_ram()
    free_disk = get_disk(capd)
    spill_on = plan.capture_spill if capture_spill is None else bool(capture_spill)
    uma_on = plan.unified_memory if unified_memory is None else bool(unified_memory)
    uma_tot = plan.unified_total_bytes if unified_total_bytes is None else unified_total_bytes
    per_disk = (
        max(_MIN_LAYER_CALLS_EST_BYTES, int(int(measured_calls_bytes) * 5 // 4))
        if int(measured_calls_bytes) > 0
        else int(plan.per_layer_disk_bytes)
    )
    per_ram_calc, eff_ram_reserve, ram_guard_why = _resolve_uma_ram_budget(
        per_disk_bytes=per_disk,
        est_layer_raw_bytes=est_layer_raw_bytes,
        capture_spill=spill_on,
        unified_memory=uma_on,
        unified_total_bytes=uma_tot,
        avail_ram_bytes=avail_ram,
        ram_reserve_bytes=ram_reserve_bytes,
        capd_on_shm=_is_on_shm(capd),
    )
    per_ram = (
        per_ram_calc
        if int(measured_calls_bytes) > 0
        else max(plan.per_layer_ram_bytes, per_ram_calc)
    )
    allowed_extra, lim_reason = _max_extra_slots_by_headroom(
        per_layer_ram_bytes=per_ram,
        per_layer_disk_bytes=per_disk,
        avail_ram_bytes=avail_ram,
        free_disk_bytes=free_disk,
        ram_reserve_bytes=eff_ram_reserve,
        disk_reserve_bytes=disk_reserve_bytes,
        cap_extra=plan.extra_inflight,
        ram_guard_reason=ram_guard_why,
    )
    return 1 + allowed_extra, lim_reason


def moe_layer_parts_ready(
    work: Path,
    l: int,
    E: int,
    tap_chunk: int,
    expert_chunk: int,
    ctx,
    pfx: str,
    experts_module: str,
) -> bool:
    """Fast filesystem readiness check: True iff ``L###.pt`` or every part of MoE layer ``l`` exists on disk."""
    if (work / "layers" / f"L{l:03d}.pt").exists():
        return True
    parts = work / "layers" / f"L{l:03d}.parts"
    if not (parts / "dense.pt").exists():
        return False
    from fitq.convert.layer import plan_expert_tap_chunks

    tp_f = plan_expert_tap_chunks(E, tap_chunk, expert_chunk, ctx, pfx, experts_module)
    return all((parts / f"{k}.pt").exists() for _, _, ks in tp_f for k in ks)


def recover_missing_captures(work, capd, todo, state, save_state, log, *, shard_root: Path | None = None) -> None:
    """Validate open indexes before workers start. Only the lead may reset capture."""
    from fitq.convert.capture import load_calls
    from fitq.convert.runtime import capshard
    from fitq.convert.runtime.workers import LayerStatus, RunPhase

    lost = []
    for layer in todo:
        name = f"L{layer:03d}"
        index = capd / f"{name}.calls.pt"
        if (work / "layers" / f"{name}.pt").is_file() or not index.is_file():
            continue
        try:
            load_calls(index)
        except FileNotFoundError as exc:
            log(f"{name}: lost capture backing ({exc}), recapturing")
            lost.append((layer, index))
    if not lost:
        return

    # Alternating hidden-state files can both have been overwritten. Replay
    # from embeddings, retaining committed layers and signature-matched parts.
    # Persist the rewind BEFORE unlinking so another kill cannot hide the loss,
    # and purge any stale capshard dirs so workers cannot claim a pre-rewind step.
    if any(layer < state["next"] for layer, _ in lost):
        state.update(next=0, parity=0, phase=RunPhase.TRUNK.value)
        capshard.prune_stale_dirs(shard_root if shard_root is not None else (work / "capshard"), keep_ord=None)
    for layer, _ in lost:
        state["layers"][str(layer)] = LayerStatus.UNCAPTURED.value
    save_state()
    for _, index in lost:
        index.unlink(missing_ok=True)


def publish_moe_layer_tasks(
    capd: Path,
    l: int,
    *,
    hres: dict | None,
    calls,
    save_dense: bool,
    capture_spill: bool,
    save_dense_fn: Callable[[Path, dict], None],
    save_calls_fn: Callable[[Any, Path, bool], int],
) -> int:
    """Atomically publish ``L###.dense.pt`` (when ``save_dense``) and ``L###.calls.pt`` concurrently.

    Both writes finish and are atomically renamed into ``capd`` before returning so crash-resume
    and worker discovery always observe consistent files. Returns the recorded calls byte size.
    """
    capd.mkdir(parents=True, exist_ok=True)
    dense_p = capd / f"L{l:03d}.dense.pt"
    calls_p = capd / f"L{l:03d}.calls.pt"
    if save_dense and hres is not None:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="moe-pub") as pool:
            f_dense = pool.submit(save_dense_fn, dense_p, hres)
            f_calls = pool.submit(save_calls_fn, calls, calls_p, capture_spill)
            f_dense.result()
            return int(f_calls.result())
    return int(save_calls_fn(calls, calls_p, capture_spill))


def assemble_saved_moe_parts(
    parts_dir: Path,
    *,
    l: int,
    E: int,
    I: int,
    I2: int,
    D: int,
    tap_chunk: int,
    expert_chunk: int,
    ctx,
    pfx: str,
    rk: str,
    kp: str,
    xm: str,
    gu_sign_rec: SignVector | None,
    load_workers: int = 4,
) -> tuple[list, dict, dict, dict | None, set[str]]:
    """Parallel CPU load + canonical 0-bit-exact assembly of a completed MoE layer's saved parts.

    Runs safely on a background worker thread (no CUDA allocations, no shared ``Rotations.cache``
    mutation): returns ``(records, stats, orig_dense, orig_experts, sign_keys)``.
    """
    from fitq.convert.layer import assemble_expert_chunk_outputs, plan_expert_tap_chunks

    tap_plans = plan_expert_tap_chunks(E, tap_chunk, expert_chunk, ctx, pfx, xm)
    flat_order = [e for _, es_tap, _ in tap_plans for e in es_tap]
    reordered = (flat_order != list(range(E))) or any(len(es) != tap_chunk for _, es, _ in tap_plans[:-1])
    part_keys = ["dense"] + [k for _, _, ks in tap_plans for k in ks]

    def _load_one(k: str) -> tuple[str, dict]:
        from fitq.format.writer import load_layer_part
        return k, load_layer_part(parts_dir / f"{k}.pt", getattr(ctx, "expert_names", None),
                                  mapped=getattr(ctx, "map_expert_parts", False) and k.startswith("e"))

    n_io = min(max(1, int(load_workers)), len(part_keys))
    if n_io > 1:
        with ThreadPoolExecutor(max_workers=n_io, thread_name_prefix="moe-load") as pool:
            loaded = dict(pool.map(_load_one, part_keys))
    else:
        loaded = dict(_load_one(k) for k in part_keys)

    got_dense = loaded["dense"]
    records = list(got_dense["records"])
    stats = dict(got_dense["stats"])
    orig_dense = got_dense["orig"]
    dense_signs = {r.key for r in records if isinstance(r, SignVector)}

    outs: dict[int, list] = {}
    for c0, _es_tap, keys in tap_plans:
        outs[c0] = [loaded[k] for k in keys]
    del loaded

    emit_gu = gu_sign_rec if (gu_sign_rec is not None and gu_sign_rec.key not in dense_signs) else None
    r2, s2, orig_exp = assemble_expert_chunk_outputs(
        outs,
        E=E,
        I=I,
        I2=I2,
        D=D,
        pfx=pfx,
        rk=rk,
        kp=kp,
        xm=xm,
        expert_chunk=expert_chunk,
        reordered=reordered,
        keep_orig=bool(ctx.keep_orig),
        gu_sign_rec=emit_gu,
    )
    records += r2
    stats.update(s2)
    sign_keys = {r.key for r in records if isinstance(r, SignVector)}
    return records, stats, orig_dense, orig_exp, sign_keys


class AsyncPartSaver:
    """Strictly 1-slot RAM-bounded background part writer for ``ChunkStore``.

    Overlaps ``torch.save`` + ``os.link`` part persistence off the GPU rounding critical path while
    preserving atomic create-if-absent semantics, read-after-write consistency on ``flush_key()``,
    and loud exception propagation on ``flush()`` / ``close()``.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        ram_reserve_bytes: int = DEFAULT_PART_SAVE_RAM_RESERVE_BYTES,
        avail_ram_fn: Callable[[], int | None] | None = None,
        thread_prefix: str = "fitq-partsave",
    ):
        self.enabled = _env_enabled("FITQ_ASYNC_PART_SAVE", True) if enabled is None else bool(enabled)
        self._ram_reserve_bytes = max(0, int(ram_reserve_bytes))
        self._avail_ram_fn = avail_ram_fn or (
            lambda: available_host_ram_bytes(
                fallback=None, use_sysconf_fallback=True, count_reclaimable_cache=count_reclaimable_cache_env()
            )
        )
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_prefix) if self.enabled else None
        self._inflight: tuple[Future, set[tuple[Path, str]]] | None = None
        self.async_saves: int = 0
        self.sync_saves: int = 0
        self.flush_wait_sec: float = 0.0

    @property
    def has_inflight(self) -> bool:
        return self._inflight is not None

    def _can_run_async(self, est_bytes: int) -> bool:
        if not self.enabled or self._pool is None:
            return False
        avail = self._avail_ram_fn()
        if avail is None:
            return True
        return int(avail) >= (2 * max(0, int(est_bytes)) + self._ram_reserve_bytes)

    def flush(self) -> None:
        """Wait for any in-flight part write to finish and propagate any error loudly."""
        if self._inflight is None:
            return
        fut, _keys = self._inflight
        self._inflight = None
        t0 = time.perf_counter()
        fut.result()
        self.flush_wait_sec += time.perf_counter() - t0

    def flush_key(self, part_dir: Path, key: str) -> None:
        """Flush only if ``(part_dir, key)`` is currently in flight (preserves read-after-write consistency)."""
        if self._inflight is not None and (part_dir, key) in self._inflight[1]:
            self.flush()

    def flush_dir(self, part_dir: Path) -> None:
        """Flush only if any in-flight part write targets ``part_dir`` (avoids missing a just-finished layer)."""
        if self._inflight is not None and any(d == part_dir for d, _k in self._inflight[1]):
            self.flush()

    def submit(
        self,
        write_fn: Callable[[], None],
        keys: set[tuple[Path, str]],
        *,
        est_bytes: int = 0,
    ) -> bool:
        """Drain any prior in-flight part write (depth <= 1), then run ``write_fn`` asynchronously if RAM allows."""
        self.flush()
        if not self._can_run_async(est_bytes):
            self.sync_saves += 1
            write_fn()
            return False
        assert self._pool is not None
        self.async_saves += 1
        fut = self._pool.submit(write_fn)
        self._inflight = (fut, set(keys))
        return True

    def close(self) -> None:
        try:
            self.flush()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None


def write_and_cleanup_layer_commit(
    *,
    name: str,
    work: Path,
    capd: Path,
    records: list,
    stats: dict,
    orig,
    orig_experts,
    use_prepacked: bool,
    file_names_hdr,
    save_prepacked_fn,
    atomic_torch_save_fn,
    atomic_write_json_fn,
    enc_total_fn,
    drop_spill_fn,
    round_from: str | None,
    save_orig: bool,
    fingerprint: bool,
    arch_dtype,
    shared_expert_store=None,
    low_disk_sig=None,
) -> None:
    """Atomically write ``L###.pt`` (or ``MTP.pt``), record encoder totals, and unlink transient part/capture files."""
    layer_out_p = work / "layers" / f"{name}.pt"
    keep = set()
    if use_prepacked:
        if low_disk_sig and name.startswith("L") and not (save_orig or fingerprint or round_from):
            from fitq.convert.runtime.low_disk import save_layer
            keep = save_layer(layer_out_p, records, stats, file_names_hdr, low_disk_sig)
        if not keep:
            save_prepacked_fn(layer_out_p, records, stats=stats, names=file_names_hdr, write_sidecar=True)
    else:
        atomic_torch_save_fn({"records": records, "stats": stats}, layer_out_p)
    from fitq.convert.runtime.atomic import evict_page_cache
    evict_page_cache(layer_out_p, sync=True)
    if shared_expert_store is not None:
        shared_expert_store.unlink_layer(name)
    enc_total_fn(name)
    parts_d = work / "layers" / f"{name}.parts"
    if parts_d.exists():
        for pf in parts_d.glob("*.pt"):
            if pf not in keep:
                pf.unlink(missing_ok=True)
    if not round_from:
        (capd / f"{name}.calls.pt").unlink(missing_ok=True)
        (capd / f"{name}.etap.json").unlink(missing_ok=True)
        (capd / f"{name}.hall.pt").unlink(missing_ok=True)
        drop_spill_fn(capd, name)
        (capd / f"{name}.dense.pt").unlink(missing_ok=True)
        from fitq.convert.dense_io import cleanup_dense_shards
        cleanup_dense_shards(capd / f"{name}.dshards")
    if save_orig:
        atomic_torch_save_fn({"dense": orig, "experts": orig_experts}, work / "orig" / f"{name}.pt")
    if fingerprint and name != "MTP":
        from fitq.convert.runtime.fingerprint import layer_fingerprint
        fp = layer_fingerprint(orig, orig_experts, arch_dtype)
        atomic_write_json_fn(work / "fp" / f"{name}.json", fp, indent=1, sort_keys=True)


def _call_bytes(calls) -> int:
    from fitq.convert.capture import SpilledCalls

    if isinstance(calls, SpilledCalls):
        return sum(int(s["bytes"]) for s in calls.shards)
    return sum(t.numel() * t.element_size() for c in calls for t in c if t is not None)


def _loop_sums_bytes(ex) -> int:
    """Stored size of one looped layer's expert sums (packed upper triangles in FP64, see ``ExpertTap.save_state``)."""
    E, _, D = (int(s) for s in ex.gate_up_proj.shape)
    inter = int(ex.down_proj.shape[2])
    return 8 * E * (D * (D + 1) // 2 + inter * (inter + 1))


def _keep_loop_calls(calls, capd: Path, name: str) -> dict:
    """Put one application's recorded calls aside under a name of their own, out of reach of the layer's later captures."""
    from fitq.convert.capture import SpilledCalls

    quota = dict(topup_start=getattr(calls, "topup_start", None), topup_quota=getattr(calls, "topup_quota", None))
    if not isinstance(calls, SpilledCalls):
        return dict(quota, calls=list(calls))
    calls.flush()
    kept = Path(capd) / f"loop.{name}"
    shutil.rmtree(kept, ignore_errors=True)   # an earlier attempt at this application
    if calls.dir.resolve() == Path(capd).resolve():   # merged slices: shards in several directories below capd
        kept.mkdir(parents=True)
        for sub in sorted({Path(s["file"]).parts[0] for s in calls.shards}):
            (calls.dir / sub).rename(kept / sub)
    else:
        calls.dir.rename(kept)
    return dict(quota, dir=kept.name, shards=list(calls.shards))


def _add_kept_loop_calls(l: int, apps: list[int], ex, etap_dir: Path, tap_plans, *, work: Path, capd: Path, dev: str,
                         sig: str, ad_cap: int) -> None:
    """Add the calls that ``apps`` kept to the layer's expert sums, application by application: the arithmetic and its
    order are those of adding each application right after its capture, so the sums are the same bits."""
    from fitq.convert.capture import SpilledCalls, _RecordedCallList, accumulate_loop_etap

    hall = etap_dir / "hall.pt"
    done = torch.load(hall, weights_only=False).get("apps") if hall.is_file() else []
    for i, j in enumerate(apps):
        kept = torch.load(work / "loop" / f"L{l:03d}.a{j:03d}.pt", weights_only=False).get("kept_calls")
        if kept is None or len(done) > i + 1:   # added at its capture, or by an interrupted later application
            continue
        quota = dict(topup_start=kept["topup_start"], topup_quota=kept["topup_quota"])
        if "dir" in kept:
            calls = SpilledCalls(Path(capd) / kept["dir"], kept["shards"], **quota)
        else:
            calls = _RecordedCallList(kept["calls"])
            for k, v in quota.items():
                setattr(calls, k, v)
        accumulate_loop_etap(ex, calls, etap_dir, tap_plans, device=dev, sig=sig, prev_apps=apps[:i], app_idx=j,
                             ad_cap=ad_cap)


def save_loop_application(
    l: int, ai: int, hres: dict, calls, ex, *,
    work: Path, capd: Path, sched, dense_only: bool, tap_chunk: int, expert_chunk: int,
    ctx, layer_prefix: str, experts_module: str, dev: str, sig: str,
    atomic_torch_save_fn, drop_spill_fn, log: Callable[[str], None],
) -> None:
    """Persist one non-final application of a looped layer.

    Expert statistics are kept as whichever is smaller: the recorded calls of the layer's applications so far, or their
    FP64 sums (``ExpertTap``). The sums grow with the experts' dimensions, the calls with the calibration tokens. Kept
    calls hold the experts' inputs in the activations' own dtype, unrounded, and are added before the layer is rounded."""
    from fitq.convert.capture import SpilledCalls, accumulate_loop_etap
    from fitq.convert.layer import plan_expert_tap_chunks

    d = work / "loop"
    d.mkdir(exist_ok=True)
    p = d / f"L{l:03d}.a{ai:03d}.pt"
    if ex is not None and calls is not None and not dense_only:
        prev_apps = [j for j, (m, _) in enumerate(sched) if m == l and j < ai]
        E = int(ex.gate_up_proj.shape[0])
        tp = plan_expert_tap_chunks(E, tap_chunk, expert_chunk, ctx, layer_prefix, experts_module)
        etap_dir = d / f"L{l:03d}.etap"
        earlier = [torch.load(d / f"L{l:03d}.a{j:03d}.pt", weights_only=False) for j in prev_apps]
        kept_b = _call_bytes(calls) + sum(int(e.get("kept_bytes", 0)) for e in earlier)
        if all("kept_calls" in e for e in earlier) and kept_b < _loop_sums_bytes(ex):
            own_b = _call_bytes(calls)
            kept = _keep_loop_calls(calls, capd, f"L{l:03d}.a{ai:03d}")
            atomic_torch_save_fn({"hres": hres, "calls": None, "kept_calls": kept, "kept_bytes": own_b}, p)
            log(f"  layer {l} application {ai}: expert calls kept ({own_b / 1e9:.2f} GB; the sums would take "
                f"{_loop_sums_bytes(ex) / 1e9:.2f} GB)")
            return
        ad_cap = int(getattr(ctx, "ad_cap", 0) or 0)
        _add_kept_loop_calls(l, prev_apps, ex, etap_dir, tp, work=work, capd=capd, dev=dev, sig=sig, ad_cap=ad_cap)
        etap_b = accumulate_loop_etap(
            ex, calls, etap_dir, tp, device=dev, sig=sig, prev_apps=prev_apps, app_idx=ai,
            ad_cap=ad_cap,
        )
        atomic_torch_save_fn(
            {"hres": hres, "calls": None, "etap_dir": str(etap_dir), "etap_apps": prev_apps + [ai]}, p
        )
        if isinstance(calls, SpilledCalls):
            calls.flush(raise_on_error=False)
            drop_spill_fn(capd, f"L{l:03d}")
            if calls.dir.resolve() != capd.resolve() and calls.dir.name.startswith(f"L{l:03d}.spill."):
                shutil.rmtree(calls.dir, ignore_errors=True)
        log(f"  layer {l} application {ai}: online ExpertTap accumulated ({etap_b / 1e9:.2f} GB in {etap_dir.name}; "
            f"raw pass activations dropped)")
        return
    if isinstance(calls, SpilledCalls):
        calls.flush()
        saved_calls = {"spilled_dir": str(calls.dir), "shards": list(calls.shards)}
    else:
        saved_calls = calls
    atomic_torch_save_fn({"hres": hres, "calls": saved_calls}, p)


def merge_loop_applications(
    l: int, ai: int, hres: dict, calls, ex=None, *,
    work: Path, capd: Path, sched, log: Callable[[str], None], ctx=None, tap_chunk: int = 0, expert_chunk: int = 0,
    layer_prefix: str = "", experts_module: str = "", dev: str = "cpu", sig: str = "",
):
    """Merge ``(statistics, expert calls, prior_etap_dir, prev_apps)`` of looped layer ``l`` over all applications."""
    from fitq.convert.capture import SpilledCalls, merge_results

    apps = [j for j, (m, _) in enumerate(sched) if m == l and j < ai]
    parts = [torch.load(work / "loop" / f"L{l:03d}.a{j:03d}.pt", weights_only=False) for j in apps]
    if calls is not None and any("kept_calls" in p for p in parts):
        from fitq.convert.layer import plan_expert_tap_chunks

        etap_dir = work / "loop" / f"L{l:03d}.etap"
        tp = plan_expert_tap_chunks(int(ex.gate_up_proj.shape[0]), tap_chunk, expert_chunk, ctx, layer_prefix, experts_module)
        _add_kept_loop_calls(l, apps, ex, etap_dir, tp, work=work, capd=capd, dev=dev, sig=sig,
                             ad_cap=int(getattr(ctx, "ad_cap", 0) or 0))
        for i, p in enumerate(parts):
            p.update(etap_dir=str(etap_dir), etap_apps=apps[: i + 1])
    etap_flags = [bool(p.get("etap_dir")) for p in parts]
    prior_etap, prior_apps = None, None
    if calls is None:
        all_calls = None
    elif parts and all(etap_flags):
        last_etap = parts[-1]
        if last_etap.get("etap_apps") != apps:
            raise RuntimeError(f"layer {l}: loop ExpertTap apps {last_etap.get('etap_apps')} != expected {apps}")
        prior_etap = Path(last_etap["etap_dir"])
        prior_apps = list(apps)
        all_calls = calls
    elif any(etap_flags):
        raise RuntimeError(f"layer {l}: mixed incremental ExpertTap and raw-calls loop state in {work / 'loop'}")
    elif isinstance(calls, SpilledCalls):
        calls.flush()
        sh = []
        for p in parts:
            pc = p["calls"]
            p_dir = Path(pc["spilled_dir"])
            if p_dir.resolve() == Path(capd).resolve():
                sh += [dict(e) for e in pc["shards"]]
            else:
                sdir_name = p_dir.name
                sh += [dict(e, file=f"{sdir_name}/{e['file']}") for e in pc["shards"]]
        c_dir = Path(calls.dir)
        if c_dir.resolve() == Path(capd).resolve():
            sh += [dict(e) for e in calls.shards]
        else:
            cur_name = c_dir.name
            sh += [dict(e, file=f"{cur_name}/{e['file']}") for e in calls.shards]
        all_calls = SpilledCalls(Path(capd), sh)
    else:
        all_calls = [c for p in parts for c in p["calls"]] + list(calls)
    merged = merge_results([p["hres"] for p in parts] + [hres])
    suffix = (
        f", online ExpertTap prior {prior_apps} + {len(all_calls)} final-pass calls)"
        if (prior_etap is not None and all_calls is not None)
        else (f", {len(all_calls)} expert calls)" if all_calls is not None else ")")
    )
    log(f"  layer {l}: statistics of applications {apps + [ai]} merged ({len(merged['leader'])} linears in "
        f"{len(merged['H'])} input groups{suffix}")
    return merged, all_calls, prior_etap, prior_apps


def drop_loop_state(work: Path, l: int, capd: Path) -> None:
    for d in Path(capd).glob(f"loop.L{l:03d}.a*"):
        shutil.rmtree(d, ignore_errors=True)
    for p in (work / "loop").glob(f"L{l:03d}.a*.pt"):
        p.unlink()
    shutil.rmtree(work / "loop" / f"L{l:03d}.etap", ignore_errors=True)


def commit_saved_moe_layer(
    *,
    l: int,
    parts: Path,
    E: int,
    I: int,
    I2: int,
    D: int,
    gu_sign_rec: SignVector | None,
    tap_chunk: int,
    expert_chunk: int,
    ctx,
    layer_prefix: str,
    experts_module: str,
    stored_types: tuple,
    use_prepacked: bool,
    async_ok: bool,
    committer,
    write_commit_fn,
    state: dict,
    work: Path,
    hsrc,
    hout_internal: bool,
    hout_state_fn,
    save_state_fn,
    prune_internal_hout_fn,
    clock,
    layers_done_fn,
    log: Callable[[str], None],
) -> None:
    """Load, canonically assemble, pack, and commit a completed MoE layer via ``AsyncLayerCommitter``."""
    import json
    import math

    name = f"L{l:03d}"
    task_p = parts / "dense.task.json"
    task_suffix = (
        ", dense task {sec:.0f}s by {by} {host}:{pid}".format(**json.loads(task_p.read_text()))
        if task_p.exists()
        else ""
    )
    est_b = sum(pf.stat().st_size for pf in parts.glob("*.pt")) if parts.exists() else 0

    def _do_write():
        records, stats, orig, o2, sign_keys = assemble_saved_moe_parts(
            parts, l=l, E=E, I=I, I2=I2, D=D, tap_chunk=tap_chunk, expert_chunk=expert_chunk,
            ctx=ctx, pfx=layer_prefix, rk=f"L{l}", kp="", xm=experts_module, gu_sign_rec=gu_sign_rec,
        )
        nw = sum(math.prod(r.shape) for r in records if isinstance(r, stored_types))
        write_commit_fn(name, records, stats, orig, o2, use_prepacked)
        return nw, stats, sign_keys

    def _on_done(res) -> None:
        nw_done, stats_done, sign_keys = res
        ctx.signs_done.update(sign_keys)
        state["stats"].update(stats_done)
        state.setdefault("layers", {})[str(l)] = "assembled"
        if hsrc is not None:
            hsrc.note(l, prior_files_read=(state.get("hout") or {}).get("files_read"), allow_pruned=bool(hout_internal))
        clock.progress(layers_done_fn(), nw_done)
        log(f"layer {l}: expert parts assembled{task_suffix}")

    def _on_async_done(_res) -> None:
        state["hout"] = hout_state_fn()
        save_state_fn()
        prune_internal_hout_fn(f"layer{l:03d}.pt", str(l), work / "layers" / f"{name}.pt", last_of_layer=True)

    committer.submit(
        _do_write, _on_done, on_async_complete=_on_async_done,
        est_bytes=int(est_b), sync=not (async_ok and use_prepacked),
    )
