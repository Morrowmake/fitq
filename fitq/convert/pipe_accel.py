# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-GPU pipeline decoupling and multi-stream ``by_code`` packing helpers.

Provides:
  - ``resolve_moe_window_plan`` / ``effective_moe_window``: raises the cross-layer MoE pipeline
    window to ``3`` (``extra_inflight=2``) on ``>= 3`` GPU runs when ``/dev/shm``, host RAM, and
    scratch disk headroom comfortably permit, clamping smoothly ``3 -> 2 -> 1`` under memory or
    disk pressure while preserving exact ``window=2`` behavior on 2-GPU runs.
  - ``AsyncCaptureMerger``: 1-slot background host thread for pure-CPU ``capture.merge`` + task
    publication so the lead GPU can pack pending layers while capture partials merge.
  - ``should_shard_moe_dense`` / ``moe_layer_ready_with_dshards`` /
    ``commit_saved_moe_layer_dshards``: enables intra-layer dense sharding (``dshards``) on MoE
    layers with canonical 0-bit-exact assembly and strict ``0, 1, 2, ...`` commit ordering.
  - ``plan_multistream_waves`` / ``run_multistream_wave``: VRAM-guarded persistent multi-stream
    dispatch for independent under-saturated ``by_code`` groups and ``two``/``one`` overlap.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import dataclasses
import json
import math
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable

import torch

from fitq.convert.dense_row_shard import validate_loaded_dense_part
from fitq.convert.moe_pipe import (
    DEFAULT_MOE_PIPE_DISK_RESERVE_BYTES,
    DEFAULT_MOE_PIPE_RAM_RESERVE_BYTES,
    MoePipePlan,
    _default_free_disk_bytes,
    _env_enabled,
    _max_extra_slots_by_headroom,
    _resolve_uma_ram_budget,
    moe_pipe_effective_window,
    publish_moe_layer_tasks,
    resolve_moe_pipeline_plan,
)
from fitq.convert.runner import available_host_ram_bytes, count_reclaimable_cache_env
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info
from fitq.format.records import SignVector

DEFAULT_SHM_PIPE_RESERVE_BYTES = 4 << 30          # keep >= 4 GiB free on /dev/shm for window=3
DEFAULT_MOE_DENSE_SHARD_MIN_NUMEL = 4_000_000     # opt-in threshold for FITQ_MOE_DENSE_SHARDS=1
AUTO_MOE_DENSE_SHARD_MIN_NUMEL = 64_000_000       # auto-enable threshold for heavy multi-code MoE dense layers
AUTO_MOE_DENSE_SHARD_HUGE_NUMEL = 128_000_000     # auto-enable threshold for ultra-heavy dense layers
AUTO_MOE_DENSE_SHARD_MIN_CODES = 3                # distinct dense codes to justify breaking by_code batching
AUTO_MOE_DENSE_SHARD_MIN_TASKS = 3
MAX_MULTISTREAM_GROUPS = 4
MULTISTREAM_VRAM_RESERVE_BYTES = 2 << 30          # keep >= 2 GiB free VRAM headroom
MULTISTREAM_PER_STREAM_OVERHEAD_BYTES = 192 << 20  # workspace + cuBLAS scratch per side stream

_BY_CODE_STREAMS: dict[tuple[int, int], torch.cuda.Stream] = {}
_BY_CODE_STREAMS_LOCK = threading.Lock()
_CUDA_LINALG_INIT: set[int] = set()


_CUDA_HANDLE_ERR_TOKENS = (
    "cusolverdncreate",
    "cusolver_status_internal_error",
    "cusolver_status_alloc_failed",
    "cublas_status_alloc_failed",
    "out of memory",
)


def _is_cuda_handle_alloc_error(exc: BaseException) -> bool:
    """True for CUDA OOM or cuSOLVER/cuBLAS handle-creation failures (never ``LinAlgError``)."""
    if isinstance(exc, torch.linalg.LinAlgError):
        return False
    for cls in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)):
        if isinstance(cls, type) and isinstance(exc, cls):
            return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(tok in msg for tok in _CUDA_HANDLE_ERR_TOKENS)
    return False


def _ensure_cuda_linalg_initialized(dev: torch.device) -> bool:
    """Warm up PyTorch's lazy cuSOLVER/linalg wrapper once on the main thread before multi-thread dispatch."""
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if dev_idx in _CUDA_LINALG_INIT:
        return True
    with _BY_CODE_STREAMS_LOCK:
        if dev_idx in _CUDA_LINALG_INIT:
            return True
        for attempt in range(2):
            try:
                eye = torch.eye(2, dtype=torch.float64, device=dev)
                L, _ = torch.linalg.cholesky_ex(eye, check_errors=False)
                _ = torch.linalg.solve_triangular(L, eye, upper=False)
                _CUDA_LINALG_INIT.add(dev_idx)
                return True
            except BaseException as exc:
                if not _is_cuda_handle_alloc_error(exc):
                    raise
                if attempt == 0:
                    torch.cuda.empty_cache()
                    continue
                return False
        return False


def multistream_pack_enabled() -> bool:
    """True unless explicitly disabled via ``FITQ_MULTISTREAM_PACK=0|off``."""
    return _env_enabled("FITQ_MULTISTREAM_PACK", True)


def _shm_total_bytes(shm_path: Path = Path("/dev/shm")) -> int | None:
    if not shm_path.exists():
        return None
    try:
        return int(shutil.disk_usage(shm_path).total)
    except OSError:
        return None


def _shm_free_bytes(shm_path: Path = Path("/dev/shm")) -> int | None:
    if not shm_path.exists():
        return None
    return _default_free_disk_bytes(shm_path)


def _is_on_shm(path: Path) -> bool:
    try:
        res = str(Path(path).resolve())
        return res == "/dev/shm" or res.startswith("/dev/shm/")
    except OSError:
        return False


def resolve_moe_window_plan(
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
    n_gpus: int = 2,
    auto_shm_active: bool = False,
    shared_expert_shm_bytes: int = 0,
    avail_ram_fn: Callable[[], int | None] | None = None,
    free_disk_fn: Callable[[Path], int | None] | None = None,
    free_shm_fn: Callable[[], int | None] | None = None,
    total_shm_fn: Callable[[], int | None] | None = None,
    ram_reserve_bytes: int = DEFAULT_MOE_PIPE_RAM_RESERVE_BYTES,
    disk_reserve_bytes: int = DEFAULT_MOE_PIPE_DISK_RESERVE_BYTES,
    shm_reserve_bytes: int = DEFAULT_SHM_PIPE_RESERVE_BYTES,
    env_enabled: bool | None = None,
) -> MoePipePlan:
    """Resolve cross-layer MoE pipeline window, upgrading to ``window=3`` on ``>= 3`` GPUs when safe.

    Preserves exact ``window=2`` (``reason='auto_k1'``) on 2-GPU runs and when headroom only
    covers 1 extra in-flight layer, and falls back to ``window=1`` under tight RAM/disk.
    """
    base = resolve_moe_pipeline_plan(
        is_moe=is_moe,
        expert_workers=expert_workers,
        mode=mode,
        up_on=up_on,
        layer_diag_on=layer_diag_on,
        looped=looped,
        record_to=record_to,
        dense_only=dense_only,
        n_todo=n_todo,
        explicit_pipeline=explicit_pipeline,
        est_calls_bytes=est_calls_bytes,
        est_layer_raw_bytes=est_layer_raw_bytes,
        capd=capd,
        capture_spill=capture_spill,
        device=device,
        unified_memory=unified_memory,
        unified_total_bytes=unified_total_bytes,
        avail_ram_fn=avail_ram_fn,
        free_disk_fn=free_disk_fn,
        ram_reserve_bytes=ram_reserve_bytes,
        disk_reserve_bytes=disk_reserve_bytes,
        env_enabled=env_enabled,
    )
    if not base.enabled or int(explicit_pipeline) > 0:
        return base

    raw_win = os.environ.get("FITQ_MOE_PIPE_WINDOW", "").strip()
    if raw_win:
        try:
            want_window = max(1, min(4, int(raw_win)))
        except ValueError:
            want_window = 2
    else:
        want_window = 3 if (int(n_gpus) >= 3 and int(n_todo) >= 3) else 2
    if want_window <= 2:
        return base

    target_extra = want_window - 1
    get_ram = avail_ram_fn or (
        lambda: available_host_ram_bytes(
            fallback=None, use_sysconf_fallback=True, count_reclaimable_cache=count_reclaimable_cache_env()
        )
    )
    get_disk = free_disk_fn or _default_free_disk_bytes
    avail_ram = get_ram()
    free_disk = get_disk(capd)
    per_ram_eff, eff_ram_reserve, ram_guard_why = _resolve_uma_ram_budget(
        per_disk_bytes=base.per_layer_disk_bytes,
        est_layer_raw_bytes=est_layer_raw_bytes,
        capture_spill=base.capture_spill,
        unified_memory=base.unified_memory,
        unified_total_bytes=base.unified_total_bytes,
        avail_ram_bytes=avail_ram,
        ram_reserve_bytes=ram_reserve_bytes,
        capd_on_shm=_is_on_shm(capd),
    )
    allowed_extra, lim_reason = _max_extra_slots_by_headroom(
        per_layer_ram_bytes=max(base.per_layer_ram_bytes, per_ram_eff),
        per_layer_disk_bytes=base.per_layer_disk_bytes,
        avail_ram_bytes=avail_ram,
        free_disk_bytes=free_disk,
        ram_reserve_bytes=eff_ram_reserve,
        disk_reserve_bytes=disk_reserve_bytes,
        cap_extra=target_extra,
        ram_guard_reason=ram_guard_why,
    )
    # Guard /dev/shm separately when auto-shm streams, shm-backed capture scratch, or shm-backed shared experts are active
    shx_shm_b = max(0, int(shared_expert_shm_bytes))
    if allowed_extra > 1 and (auto_shm_active or _is_on_shm(capd) or shx_shm_b > 0):
        get_shm = free_shm_fn or _shm_free_bytes
        free_shm = get_shm()
        if free_shm is not None:
            if shx_shm_b > 0:
                # Cap shared-expert blobs (window open layers + 1 prepop slot) to <= 75% of /dev/shm total
                # (leaves margin below per-user tmpfs quotas such as 100 GiB on 124 GiB /dev/shm).
                get_tot = total_shm_fn or _shm_total_bytes
                tot_shm = get_tot()
                eff_shm = min(int(free_shm), int(tot_shm * 0.75)) if (tot_shm is not None and tot_shm > 0) else int(free_shm)
                max_blobs_fit = max(0, (eff_shm - int(shm_reserve_bytes)) // shx_shm_b)
                # window open blobs + 1 prepop blob <= max_blobs_fit -> extra <= max_blobs_fit - 2
                shx_extra = max(1, max_blobs_fit - 2) if max_blobs_fit >= 3 else 1
                if shx_extra < allowed_extra:
                    allowed_extra = int(shx_extra)
                    lim_reason = "shm_clamped"
            if allowed_extra > 1 and (auto_shm_active or _is_on_shm(capd)):
                shm_unit = max(1, int(base.per_layer_disk_bytes))
                shm_headroom = int(free_shm) - int(shm_reserve_bytes) - shm_unit
                if shm_headroom < 2 * shm_unit:
                    allowed_extra = min(allowed_extra, 1)
                    lim_reason = "shm_clamped"
                else:
                    shm_slots = shm_headroom // shm_unit
                    if shm_slots < allowed_extra:
                        allowed_extra = max(1, int(shm_slots))
                        lim_reason = "shm_clamped"

    if allowed_extra <= 1:
        return base
    reason = f"auto_k{allowed_extra}" if lim_reason == "ok" else lim_reason
    return MoePipePlan(
        enabled=True,
        window=1 + allowed_extra,
        extra_inflight=allowed_extra,
        reason=reason,
        avail_ram_bytes=avail_ram,
        free_disk_bytes=free_disk,
        per_layer_ram_bytes=base.per_layer_ram_bytes,
        per_layer_disk_bytes=base.per_layer_disk_bytes,
        capture_spill=base.capture_spill,
        unified_memory=base.unified_memory,
        unified_total_bytes=base.unified_total_bytes,
    )


def effective_moe_window(
    plan: MoePipePlan,
    *,
    measured_calls_bytes: int,
    est_layer_raw_bytes: int,
    capd: Path,
    capture_spill: bool | None = None,
    unified_memory: bool | None = None,
    unified_total_bytes: int | None = None,
    auto_shm_active: bool = False,
    shared_expert_shm_bytes: int = 0,
    avail_ram_fn: Callable[[], int | None] | None = None,
    free_disk_fn: Callable[[Path], int | None] | None = None,
    free_shm_fn: Callable[[], int | None] | None = None,
    total_shm_fn: Callable[[], int | None] | None = None,
    ram_reserve_bytes: int = DEFAULT_MOE_PIPE_RAM_RESERVE_BYTES,
    disk_reserve_bytes: int = DEFAULT_MOE_PIPE_DISK_RESERVE_BYTES,
    shm_reserve_bytes: int = DEFAULT_SHM_PIPE_RESERVE_BYTES,
) -> tuple[int, str]:
    """Re-check live RAM, disk, and ``/dev/shm`` headroom before capturing the next MoE layer."""
    win, why = moe_pipe_effective_window(
        plan,
        measured_calls_bytes=measured_calls_bytes,
        est_layer_raw_bytes=est_layer_raw_bytes,
        capd=capd,
        capture_spill=capture_spill,
        unified_memory=unified_memory,
        unified_total_bytes=unified_total_bytes,
        avail_ram_fn=avail_ram_fn,
        free_disk_fn=free_disk_fn,
        ram_reserve_bytes=ram_reserve_bytes,
        disk_reserve_bytes=disk_reserve_bytes,
    )
    shx_shm_b = max(0, int(shared_expert_shm_bytes))
    if win > 2 and (auto_shm_active or _is_on_shm(capd) or shx_shm_b > 0):
        get_shm = free_shm_fn or _shm_free_bytes
        free_shm = get_shm()
        if free_shm is not None:
            if shx_shm_b > 0:
                get_tot = total_shm_fn or _shm_total_bytes
                tot_shm = get_tot()
                eff_shm = min(int(free_shm), int(tot_shm * 0.75)) if (tot_shm is not None and tot_shm > 0) else int(free_shm)
                max_blobs_fit = max(0, (eff_shm - int(shm_reserve_bytes)) // shx_shm_b)
                shx_win = max(2, max_blobs_fit - 1) if max_blobs_fit >= 3 else 2
                if shx_win < win:
                    win = int(shx_win)
                    why = "shm_clamped"
            if win > 2 and (auto_shm_active or _is_on_shm(capd)):
                per_disk = (
                    max(64 << 20, int(int(measured_calls_bytes) * 5 // 4))
                    if int(measured_calls_bytes) > 0
                    else int(plan.per_layer_disk_bytes)
                )
                shm_headroom = int(free_shm) - int(shm_reserve_bytes) - per_disk
                if shm_headroom < (win - 1) * per_disk:
                    extra = max(1, shm_headroom // max(1, per_disk)) if shm_headroom >= per_disk else 1
                    win = min(win, 1 + extra)
                    why = "shm_clamped"
    return win, why


def _count_plan_distinct_codes(plan: dict, heavy_tasks: list[dict], *, ctx=None, l: int | None = None, pfx: str | None = None) -> int:
    """Count distinct non-exact quantization codes across ``heavy_tasks`` (best-effort)."""
    if isinstance(plan.get("distinct_codes"), int):
        return int(plan["distinct_codes"])
    codes: set[Any] = set()
    for t in heavy_tasks:
        c = t.get("code") if t.get("code") is not None else t.get("batch_key")
        if c is not None:
            codes.add(c)
    if codes:
        return len(codes)
    if ctx is not None and pfx is not None and l is not None and getattr(ctx, "settings", None) is not None:
        from fitq.convert.layer import role_of
        ck = ctx.settings.checkpoint_local
        for t in heavy_tasks:
            for name in t.get("names") or ():
                role = role_of(name, ctx.settings, int(l))
                unit = f"{pfx}{ck(name)}"
                ch = ctx.choice_of(role, unit)
                if ch != "exact":
                    codes.add(ch if isinstance(ch, str) else getattr(ch, "name", str(ch)))
    return len(codes)


def should_shard_moe_dense(
    plan: dict,
    *,
    n_gpus: int,
    min_numel: int | None = None,
    ctx=None,
    l: int | None = None,
    pfx: str | None = None,
) -> bool:
    """Decide whether to shard an MoE layer's dense linears across multiple GPUs.

    - Explicit ``FITQ_MOE_DENSE_SHARDS=0|off`` disables; ``1|on`` enables using ``min_numel``
      (default 4M two-sided/packed params).
    - Default auto mode keeps small/homogeneous MoE dense layers unsharded (preserving monolithic
      ``by_code`` trellis batching) while automatically sharding heavy multi-code dense layers
      (``>= 3`` heavy tasks, ``>= 64M`` params, and ``>= 3`` distinct codes or ``>= 128M`` params or
      row-sharded wide linears) where multi-GPU speedup beats batching overhead.
    """
    if int(n_gpus) < 2:
        return False
    tasks = plan.get("tasks") or []
    if len(tasks) < 2:
        return False
    raw_env = os.environ.get("FITQ_MOE_DENSE_SHARDS", "").strip().lower()
    if raw_env in ("0", "off", "false", "no"):
        return False
    if raw_env in ("1", "on", "true", "yes"):
        if min_numel is None:
            raw_m = os.environ.get("FITQ_MOE_DENSE_SHARD_MIN_NUMEL", "").strip()
            try:
                min_numel = int(raw_m) if raw_m else DEFAULT_MOE_DENSE_SHARD_MIN_NUMEL
            except ValueError:
                min_numel = DEFAULT_MOE_DENSE_SHARD_MIN_NUMEL
        if int(min_numel) <= 0:
            return sum(int(t.get("numel", 0)) for t in tasks) > 0
        heavy_numel = sum(int(t.get("numel", 0)) for t in tasks if t.get("two") or t.get("packed"))
        return heavy_numel >= int(min_numel)
    # Smart auto mode: shard only heavy multi-code or row-sharded dense layers
    heavy_tasks = [t for t in tasks if t.get("two") or t.get("packed") or (t.get("row_range") is not None)]
    if len(heavy_tasks) < AUTO_MOE_DENSE_SHARD_MIN_TASKS:
        return False
    heavy_numel = sum(int(t.get("numel", 0)) for t in heavy_tasks)
    if heavy_numel < AUTO_MOE_DENSE_SHARD_MIN_NUMEL:
        return False
    max_task_numel = max(int(t.get("numel", 0)) for t in heavy_tasks)
    if heavy_numel > 0 and (max_task_numel / float(heavy_numel)) > 0.85:
        return False
    n_codes = _count_plan_distinct_codes(plan, heavy_tasks, ctx=ctx, l=l, pfx=pfx)
    has_row_shards = any(t.get("row_range") is not None for t in heavy_tasks)
    return bool(
        n_codes >= AUTO_MOE_DENSE_SHARD_MIN_CODES
        or heavy_numel >= AUTO_MOE_DENSE_SHARD_HUGE_NUMEL
        or has_row_shards
    )


def should_use_bg_capture_merge(
    *,
    cap_merger_enabled: bool,
    ex,
    in_todo: bool,
    pending: list[int],
    layer_committed: bool,
    keep_orig: bool,
) -> bool:
    """True when sharded MoE capture can overlap CPU merge/publish and idle-wait rounding on the lead GPU.

    Safe with ``--protect auto|on|off`` because ``ctx.protect`` is read-only during auto/on publish
    and isolated when ``mode == 'off'``.
    """
    return bool(
        cap_merger_enabled and ex is not None and in_todo and pending and not layer_committed and not keep_orig
    )


def publish_moe_tasks_maybe_dshards(
    *,
    capd: Path,
    l: int,
    layer,
    pfx: str,
    hres: dict | None,
    calls,
    hsrc,
    ctx,
    store,
    sig: str,
    n_gpus: int,
    save_dense: bool,
    allow_dshards: bool,
    capture_spill: bool,
    save_dense_fn: Callable[[Path, dict], None],
    save_calls_fn: Callable[[Any, Path, bool], int],
    log: Callable[[str], None],
) -> int:
    """Publish MoE layer tasks: uses intra-layer ``dshards`` when beneficial, else monolithic ``L###.dense.pt``."""
    from fitq.convert.driver_workers import _load_or_build_dense_plan, post_dense_shards

    if save_dense and allow_dshards and hres is not None and int(n_gpus) >= 2 and store is not None:
        hd_plan = (
            hsrc.layer_dense_keys(l)
            if (hsrc is not None and not getattr(hsrc, "legacy", True))
            else (hsrc.layer(l)["dense"] if hsrc is not None else None)
        )
        plan = _load_or_build_dense_plan(
            layer, l, pfx, hres, hd_plan, ctx, store, sig=sig, log=log, stage=0, hsrc=hsrc, n_gpus=int(n_gpus),
        )
        if should_shard_moe_dense(plan, n_gpus=int(n_gpus), ctx=ctx, l=l, pfx=pfx):
            capd.mkdir(parents=True, exist_ok=True)
            calls_p = capd / f"L{l:03d}.calls.pt"
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="moe-dpub") as pool:
                f_ds = pool.submit(
                    post_dense_shards,
                    layer, l, pfx, hres, hd_plan, ctx, store,
                    capd=capd, sig=sig, log=log, stage=0, hsrc=hsrc, n_gpus=int(n_gpus),
                )
                f_calls = pool.submit(save_calls_fn, calls, calls_p, capture_spill)
                f_ds.result()
                return int(f_calls.result())
    return publish_moe_layer_tasks(
        capd, l, hres=hres, calls=calls, save_dense=save_dense,
        capture_spill=capture_spill, save_dense_fn=save_dense_fn, save_calls_fn=save_calls_fn,
    )


def moe_dense_parts_ready(work: Path, capd: Path, l: int) -> tuple[bool, dict | None]:
    """Return ``(dense_ready, dshard_manifest_or_None)`` for MoE layer ``l``."""
    parts = work / "layers" / f"L{l:03d}.parts"
    if (parts / "dense.pt").exists():
        return True, None
    mp = capd / f"L{l:03d}.dshards" / "manifest_00.json"
    if not mp.is_file():
        return False, None
    try:
        man = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, None
    tasks = man.get("tasks") or []
    if not tasks:
        return True, man
    if all((parts / f"{mt['tag']}.pt").exists() for mt in tasks):
        return True, man
    return False, man


def moe_layer_ready_with_dshards(
    work: Path,
    capd: Path,
    l: int,
    E: int,
    tap_chunk: int,
    expert_chunk: int,
    ctx,
    pfx: str,
    experts_module: str,
) -> bool:
    """Fast filesystem readiness check supporting both monolithic ``dense.pt`` and ``dshards`` on MoE."""
    if (work / "layers" / f"L{l:03d}.pt").exists():
        return True
    dense_ok, _ = moe_dense_parts_ready(work, capd, l)
    if not dense_ok:
        return False
    from fitq.convert.layer import plan_expert_tap_chunks

    parts = work / "layers" / f"L{l:03d}.parts"
    tp_f = plan_expert_tap_chunks(E, tap_chunk, expert_chunk, ctx, pfx, experts_module)
    return all((parts / f"{k}.pt").exists() for _, _, ks in tp_f for k in ks)


def assemble_saved_moe_parts_dshards(
    parts_dir: Path,
    dense_man: dict,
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
    """Parallel CPU load + canonical 0-bit-exact assembly of dense shards + expert parts of MoE layer ``l``."""
    from fitq.convert.layer import (
        assemble_dense_tasks,
        assemble_expert_chunk_outputs,
        plan_expert_tap_chunks,
    )

    tap_plans = plan_expert_tap_chunks(E, tap_chunk, expert_chunk, ctx, pfx, xm)
    flat_order = [e for _, es_tap, _ in tap_plans for e in es_tap]
    reordered = (flat_order != list(range(E))) or any(len(es) != tap_chunk for _, es, _ in tap_plans[:-1])
    d_tasks = list(dense_man.get("tasks") or [])
    d_tags = [mt["tag"] for mt in d_tasks]
    e_keys = [k for _, _, ks in tap_plans for k in ks]
    all_keys = d_tags + e_keys

    def _load_one(k: str) -> tuple[str, dict]:
        from fitq.format.writer import load_layer_part
        return k, load_layer_part(parts_dir / f"{k}.pt", getattr(ctx, "expert_names", None),
                                  mapped=getattr(ctx, "map_expert_parts", False) and k.startswith("e"))

    n_io = min(max(1, int(load_workers)), max(1, len(all_keys)))
    if n_io > 1:
        with ThreadPoolExecutor(max_workers=n_io, thread_name_prefix="moe-load") as pool:
            loaded = dict(pool.map(_load_one, all_keys))
    else:
        loaded = dict(_load_one(k) for k in all_keys)

    dense_loaded = []
    for mt in d_tasks:
        part = loaded.pop(mt["tag"])
        validate_loaded_dense_part(mt, part)
        dense_loaded.append(part)
    # Use a fresh signs_done copy so background assembly never mutates shared ctx.signs_done
    ctx_local = dataclasses.replace(ctx, signs_done=set())
    records, stats, orig_dense = assemble_dense_tasks(
        dense_man["order"],
        dense_loaded,
        pfx,
        ctx_local,
        dense_man.get("pstats_exact"),
        expected_slices=dense_man.get("expected_slices"),
    )
    del dense_loaded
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
    records = list(records) + r2
    stats = dict(stats)
    stats.update(s2)
    sign_keys = {r.key for r in records if isinstance(r, SignVector)}
    return records, stats, orig_dense, orig_exp, sign_keys


def commit_saved_moe_layer_dshards(
    *,
    l: int,
    parts: Path,
    dense_man: dict,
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
    """Assemble and commit a completed MoE layer whose dense linears used ``dshards`` via ``AsyncLayerCommitter``."""
    name = f"L{l:03d}"
    n_dtags = len(dense_man.get("tasks") or [])
    est_b = sum(pf.stat().st_size for pf in parts.glob("*.pt")) if parts.exists() else 0

    def _do_write():
        records, stats, orig, o2, sign_keys = assemble_saved_moe_parts_dshards(
            parts,
            dense_man,
            l=l,
            E=E,
            I=I,
            I2=I2,
            D=D,
            tap_chunk=tap_chunk,
            expert_chunk=expert_chunk,
            ctx=ctx,
            pfx=layer_prefix,
            rk=f"L{l}",
            kp="",
            xm=experts_module,
            gu_sign_rec=gu_sign_rec,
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
        log(f"layer {l}: expert parts assembled ({n_dtags} dense shards)")

    def _on_async_done(_res) -> None:
        state["hout"] = hout_state_fn()
        save_state_fn()
        prune_internal_hout_fn(f"layer{l:03d}.pt", str(l), work / "layers" / f"{name}.pt", last_of_layer=True)

    committer.submit(
        _do_write,
        _on_done,
        on_async_complete=_on_async_done,
        est_bytes=int(est_b),
        sync=not (async_ok and use_prepacked),
    )


def finish_pure_dense_layer(
    *,
    l: int,
    block: bool,
    arch,
    ctx,
    work: Path,
    capd: Path,
    parts: Path,
    dcap: Path,
    mp: Path,
    worker_coord,
    shared_store_cls,
    drain_dense_shards_fn,
    commit_layer_fn,
    pending: list[int],
    clock,
    layers_done_fn,
    dev: str,
    log: Callable[[str], None],
    hsrc,
    hout_internal: bool,
    state: dict,
    hout_state_fn,
    save_state_fn,
    prune_internal_hout_fn,
    use_prepacked: bool,
) -> None:
    """Assemble a completed or blocking pipelined pure-dense layer (monolithic ``dense.pt`` or ``dshards``)."""
    def _fin_dense(_nw, _l=l):
        state["hout"] = hout_state_fn()
        save_state_fn()
        prune_internal_hout_fn(f"layer{_l:03d}.pt", str(_l), work / "layers" / f"L{_l:03d}.pt", last_of_layer=True)

    if not mp.is_file():
        dp_p = parts / "dense.pt"
        if not dp_p.exists() and (capd / f"L{l:03d}.dense.pt").is_file():
            if not block:
                return
            if not worker_coord.work_layer(f"L{l:03d}", who="lead"):
                st_wait = shared_store_cls(f"L{l:03d}", lead=True, defer=False)
                while not dp_p.exists():
                    if worker_coord.work_layer(f"L{l:03d}", who="lead"):
                        break
                    st_wait.poll(1)
        if dp_p.exists():
            dp = torch.load(dp_p, map_location="cpu", weights_only=False)
            recs, st_d, orig_d = dp["records"], dp["stats"], dp["orig"]
            ctx.signs_done.update(r.key for r in recs if isinstance(r, SignVector))
            if hsrc is not None:
                hsrc.note(l, prior_files_read=(state.get("hout") or {}).get("files_read"),
                          allow_pruned=bool(hout_internal))
            nw = commit_layer_fn(
                f"L{l:03d}", recs, st_d, orig_d, None,
                use_prepacked=use_prepacked,
                layer_key=str(l), async_ok=not block, on_committed=_fin_dense,
            )
            pending.remove(l)
            clock.progress(layers_done_fn(), nw)
            task = parts / "dense.task.json"
            log(f"layer {l}: dense task assembled" + (" ({sec:.0f}s by {by} {host}:{pid})".format(
                **json.loads(task.read_text())) if task.exists() else ""))
            return
        if block:
            raise SystemExit(f"layer {l}: no dense task or shard manifest: cannot assemble pipelined dense layer")
        return
    man = json.loads(mp.read_text())
    tags = [t["tag"] for t in man.get("tasks", [])]
    if not block and not all((parts / f"{tg}.pt").exists() for tg in tags):
        return
    records, stats, orig, n_tags = drain_dense_shards_fn(
        l=l, arch=arch, ctx=ctx, dcap=dcap, parts=parts, man=man,
        store=shared_store_cls(f"L{l:03d}", lead=True, defer=False),
        clock=clock, dev=dev, log=log, hsrc=hsrc,
    )
    if hsrc is not None:
        hsrc.note(l, prior_files_read=(state.get("hout") or {}).get("files_read"),
                  allow_pruned=bool(hout_internal))
    nw = commit_layer_fn(
        f"L{l:03d}", records, stats, orig, None,
        use_prepacked=use_prepacked,
        layer_key=str(l), async_ok=not block, on_committed=_fin_dense,
    )
    pending.remove(l)
    clock.progress(layers_done_fn(), nw)
    log(f"layer {l}: dense shards assembled ({n_tags} shards)")


def commit_moe_layer_parts(
    *,
    l: int,
    parts: Path,
    dense_man: dict | None,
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
    """Unified commit dispatcher for completed MoE layers (monolithic ``dense.pt`` or ``dshards``)."""
    from fitq.convert.moe_pipe import commit_saved_moe_layer

    common = dict(
        l=l, parts=parts, E=E, I=I, I2=I2, D=D, gu_sign_rec=gu_sign_rec,
        tap_chunk=tap_chunk, expert_chunk=expert_chunk, ctx=ctx, layer_prefix=layer_prefix,
        experts_module=experts_module, stored_types=stored_types, use_prepacked=use_prepacked,
        async_ok=async_ok, committer=committer, write_commit_fn=write_commit_fn,
        state=state, work=work, hsrc=hsrc, hout_internal=hout_internal, hout_state_fn=hout_state_fn,
        save_state_fn=save_state_fn, prune_internal_hout_fn=prune_internal_hout_fn,
        clock=clock, layers_done_fn=layers_done_fn, log=log,
    )
    if dense_man is not None:
        commit_saved_moe_layer_dshards(dense_man=dense_man, **common)
    else:
        commit_saved_moe_layer(**common)


def make_capture_idle_work(pending: list[int], lead_work_fn: Callable) -> Callable[[Callable[[], bool]], bool]:
    """Return a capture-wait callback that lets lead round open pending layers while waiting on worker slices."""
    def _wait_work(yield_fn: Callable[[], bool]) -> bool:
        for pj in sorted(pending):
            if yield_fn():
                return False
            if lead_work_fn(pj, extra_yield=yield_fn):
                return True
        return False

    return _wait_work


def run_bg_sharded_capture_and_publish(
    *,
    l: int,
    layer,
    ex,
    par: int,
    cap_coord,
    cap_merger: AsyncCaptureMerger,
    pending: list[int],
    lead_work_fn: Callable,
    coverage_file_fn: Callable,
    capd: Path,
    pfx: str,
    hsrc,
    ctx,
    store,
    sig: str,
    n_gpus: int,
    allow_dshards: bool,
    capture_spill: bool,
    save_dense_fn: Callable,
    save_calls_fn: Callable,
    log: Callable[[str], None],
):
    """Run sharded forward capture slices, then overlap pure-CPU merge + task publish with ``lead_work``."""
    from fitq.convert.runtime import capshard

    _wait_work = make_capture_idle_work(pending, lead_work_fn)

    ex_e_l = int(ex.gate_up_proj.shape[0])
    for att in range(2):
        d_dir, plan_l, stop_l, t0_l, t1_l, cerr = cap_coord.sharded_capture_slices_only(
            l, layer, ex, par, app=None, attempt=att, idle_work_fn=(_wait_work if pending else None),
        )
        if cerr is not None:
            if att == 0 and not plan_l.get("reclaim_input"):
                log(f"layer {l}: shared Gram accumulator corrupted ({cerr}); resetting layer capture cleanly")
                capshard.cleanup_accum(d_dir)
                shutil.rmtree(d_dir, ignore_errors=True)
                continue
            raise RuntimeError(f"layer {l}: shared Gram accumulator corrupted ({cerr}); aborting")

        def _bg_merge_pub(_d=d_dir, _p=plan_l, _sa=stop_l, _t0=t0_l, _t1=t1_l):
            hr, rc = cap_coord.merge_captured_slices(_d, _p, l, ex_e_l, _sa, _t0, _t1, merge_dev="cpu")
            if rc is not None:
                coverage_file_fn(l, rc.per_call, None)
            prot_pub = (
                dataclasses.replace(ctx.protect, would={})
                if (ctx.protect is not None and getattr(ctx.protect, "mode", None) == "off")
                else ctx.protect
            )
            ctx_pub = dataclasses.replace(ctx, signs_done=set(), protect=prot_pub)
            cb = publish_moe_tasks_maybe_dshards(
                capd=capd, l=l, layer=layer, pfx=pfx, hres=hr,
                calls=(rc.calls if rc is not None else None), hsrc=hsrc, ctx=ctx_pub,
                store=store, sig=sig, n_gpus=n_gpus, save_dense=True,
                allow_dshards=allow_dshards, capture_spill=capture_spill,
                save_dense_fn=save_dense_fn, save_calls_fn=save_calls_fn, log=log,
            )
            return hr, rc, cb

        cap_merger.submit(_bg_merge_pub)
        # Overlap CPU merge & publish with GPU rounding on an already-open pending layer
        for pj in sorted(pending):
            if cap_merger.is_done():
                break
            if lead_work_fn(pj, extra_yield=cap_merger.is_done):
                break
        try:
            return cap_merger.wait()
        except capshard.AccumCorruptError as exc:
            if att == 0 and not plan_l.get("reclaim_input"):
                log(f"layer {l}: shared Gram accumulator error ({exc}); resetting layer capture cleanly")
                capshard.cleanup_accum(d_dir)
                shutil.rmtree(d_dir, ignore_errors=True)
                continue
            raise
    raise RuntimeError(f"layer {l}: sharded capture failed after retry")


class AsyncCaptureMerger:
    """Strictly 1-slot background host thread for pure-CPU ``capture.merge`` + task publishing.

    Allows the lead GPU to execute ``lead_work`` on an already-open pending layer while CPU
    ``load_partials`` + ``finalize_accum('cpu')`` + ``merge_routing`` + ``merge_calls`` +
    ``publish_moe_layer_tasks`` run in parallel, then finalizes ``state.json`` on the main thread.
    """

    def __init__(self, *, enabled: bool = True, thread_prefix: str = "fitq-capmerge"):
        self.enabled = bool(enabled and _env_enabled("FITQ_BG_CAPTURE_MERGE", True))
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_prefix) if self.enabled else None
        self._inflight: Future | None = None
        self.bg_merges: int = 0
        self.wait_sec: float = 0.0

    @property
    def has_inflight(self) -> bool:
        return self._inflight is not None

    def is_done(self) -> bool:
        return self._inflight is None or self._inflight.done()

    def submit(self, fn: Callable[[], Any]) -> Future | None:
        """Launch ``fn`` on the background thread (caller must flush any prior slot first)."""
        if not self.enabled or self._pool is None:
            return None
        if self._inflight is not None:
            self.wait()
        self.bg_merges += 1
        self._inflight = self._pool.submit(fn)
        return self._inflight

    def wait(self) -> Any:
        if self._inflight is None:
            return None
        fut = self._inflight
        self._inflight = None
        t0 = time.perf_counter()
        res = fut.result()
        self.wait_sec += time.perf_counter() - t0
        return res

    def close(self) -> None:
        try:
            if self._inflight is not None:
                self.wait()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None


# ----------------------------------------------------------------------------------------------------------------------
# Multi-stream concurrent by_code packing (twosided.round_items)
# ----------------------------------------------------------------------------------------------------------------------
def get_by_code_streams(dev: torch.device, n: int) -> list[torch.cuda.Stream]:
    """Return ``n`` persistent side CUDA streams on ``dev`` (reusing caching-allocator blocks)."""
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with _BY_CODE_STREAMS_LOCK:
        out: list[torch.cuda.Stream] = []
        for i in range(int(n)):
            key = (dev_idx, i)
            st = _BY_CODE_STREAMS.get(key)
            if st is None:
                st = torch.cuda.Stream(dev)
                _BY_CODE_STREAMS[key] = st
            out.append(st)
        return out


def estimate_two_part_metrics(part: list) -> tuple[int, int]:
    """Return ``(peak_tiles, est_working_vram_bytes)`` for one two-sided ``by_code`` group."""
    peak_tiles = 0
    vram_b = MULTISTREAM_PER_STREAM_OVERHEAD_BYTES
    for it in part:
        m, n = int(it.W.shape[0]), int(it.W.shape[1])
        peak_tiles += min(m // 16, n // 16)
        hop_b = int(it.Hop.numel()) * 4 if it.Hop is not None else 0
        vram_b += m * n * 12 + hop_b + n * n * 8
    return peak_tiles, vram_b


def estimate_one_batch_metrics(batch: list[list]) -> tuple[int, int]:
    """Return ``(tiles_per_step, est_working_vram_bytes)`` for one one-sided ``by_code`` batch."""
    tiles = 0
    vram_b = MULTISTREAM_PER_STREAM_OVERHEAD_BYTES
    seen_h: set[int] = set()
    for u in batch:
        u_rows = sum(int(it.W.shape[0]) for it in u)
        u_cols = int(u[0].W.shape[1])
        tiles += max(1, u_rows // 16)
        vram_b += u_rows * u_cols * 8
        hid = id(u[0].H)
        if hid not in seen_h:
            seen_h.add(hid)
            vram_b += int(u[0].H.numel()) * 4
    return tiles, vram_b


def plan_multistream_waves(
    tasks: list[dict],
    *,
    max_grid: int,
    avail_vram_bytes: int,
    max_streams: int = MAX_MULTISTREAM_GROUPS,
) -> list[list[dict]]:
    """Group independent ``by_code`` tasks into sequential or concurrent multi-stream waves.

    Each task dict contains ``{"kind": "two"|"one", "peak_tiles": int, "est_vram": int, ...}``.
    Packs ``2..max_streams`` tasks into a concurrent wave when:
      1. Multiple tasks are under-saturated (``peak_tiles < 2 * max_grid``), OR
      2. A two-sided task (whose ramp wavefronts under-saturate the GPU) pairs with one-sided
         task(s) (e.g. ``down_proj`` overlapped concurrently with ``gate_up``).
    Strictly bounded by live free VRAM so 24 GB GPUs fall back cleanly to 1-stream waves.
    """
    if len(tasks) <= 1 or max_streams <= 1:
        return [[t] for t in tasks]

    vram_budget = max(0, int(0.55 * max(0, int(avail_vram_bytes))) - MULTISTREAM_VRAM_RESERVE_BYTES)
    if vram_budget <= 2 * MULTISTREAM_PER_STREAM_OVERHEAD_BYTES:
        return [[t] for t in tasks]

    sat_thresh = 2 * max(1, int(max_grid))
    under_idx = [i for i, t in enumerate(tasks) if int(t["peak_tiles"]) < sat_thresh]
    has_two = any(t["kind"] == "two" for t in tasks)
    has_one = any(t["kind"] == "one" for t in tasks)
    if len(under_idx) < 2 and not (has_two and has_one):
        return [[t] for t in tasks]

    # Greedy LPT wave packing: pair complementary two+one tasks and under-saturated by_code groups
    used = [False] * len(tasks)
    waves: list[list[dict]] = []

    # 1. Pair saturated or large two-sided tasks with available one-sided tasks first (hides gate_up under down ramp)
    if has_two and has_one:
        two_indices = sorted(
            [i for i, t in enumerate(tasks) if t["kind"] == "two"],
            key=lambda i: (-int(tasks[i]["peak_tiles"]), i),
        )
        one_indices = sorted(
            [i for i, t in enumerate(tasks) if t["kind"] == "one"],
            key=lambda i: (-int(tasks[i]["peak_tiles"]), i),
        )
        for ti in two_indices:
            if used[ti]:
                continue
            t_two = tasks[ti]
            wave = [t_two]
            cur_vram = int(t_two["est_vram"])
            picked_one = False
            for oi in one_indices:
                if used[oi] or len(wave) >= max_streams:
                    continue
                t_one = tasks[oi]
                if cur_vram + int(t_one["est_vram"]) <= vram_budget:
                    wave.append(t_one)
                    cur_vram += int(t_one["est_vram"])
                    used[oi] = True
                    picked_one = True
            # If this two-sided task itself is under-saturated, also pack other under-saturated two-sided tasks
            if int(t_two["peak_tiles"]) < sat_thresh:
                for tj in two_indices:
                    if tj == ti or used[tj] or len(wave) >= max_streams:
                        continue
                    t_other = tasks[tj]
                    if int(t_other["peak_tiles"]) < sat_thresh and cur_vram + int(t_other["est_vram"]) <= vram_budget:
                        wave.append(t_other)
                        cur_vram += int(t_other["est_vram"])
                        used[tj] = True
            if picked_one or len(wave) >= 2:
                used[ti] = True
                waves.append(wave)

    # 2. Pack remaining under-saturated tasks into concurrent waves of 2..max_streams
    rem_under = sorted(
        [i for i, t in enumerate(tasks) if not used[i] and int(t["peak_tiles"]) < sat_thresh],
        key=lambda i: (-int(tasks[i]["peak_tiles"]), i),
    )
    for idx in rem_under:
        if used[idx]:
            continue
        t0 = tasks[idx]
        wave = [t0]
        cur_vram = int(t0["est_vram"])
        used[idx] = True
        for idx2 in rem_under:
            if used[idx2] or len(wave) >= max_streams:
                continue
            t2 = tasks[idx2]
            if cur_vram + int(t2["est_vram"]) <= vram_budget:
                wave.append(t2)
                cur_vram += int(t2["est_vram"])
                used[idx2] = True
        waves.append(wave)

    # 3. Remaining saturated standalone tasks run on the default stream
    for i, t in enumerate(tasks):
        if not used[i]:
            waves.append([t])
    return waves


def _record_tensors_on_stream(tensors, stream: torch.cuda.Stream) -> None:
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            t.record_stream(stream)


def run_multistream_wave(
    wave: list[dict],
    dev: torch.device,
    run_task_fn: Callable[[dict], dict],
    extract_input_tensors_fn: Callable[[dict], list[torch.Tensor]],
    extract_output_tensors_fn: Callable[[dict], list[torch.Tensor]],
) -> dict:
    """Execute ``len(wave) >= 2`` independent tasks concurrently on persistent side CUDA streams.

    Synchronizes ``side.wait_stream(main)`` before launch and ``main.wait_stream(side)`` after
    thread join, records input/output tensor stream ownership for the CUDA caching allocator, and
    propagates any worker exception loudly.
    """
    if len(wave) == 1:
        return run_task_fn(wave[0])

    try:
        raw_free = int(_cap_mem_get_info(dev)[0])
        if (
            raw_free < MULTISTREAM_VRAM_RESERVE_BYTES
            and int(torch.cuda.memory_reserved(dev)) > int(torch.cuda.memory_allocated(dev))
        ):
            torch.cuda.empty_cache()
    except Exception:
        pass
    if not _ensure_cuda_linalg_initialized(dev):
        merged_seq: dict = {}
        for task in wave:
            merged_seq.update(run_task_fn(task))
        return merged_seq
    main = torch.cuda.current_stream(dev)
    streams = get_by_code_streams(dev, len(wave))
    for st in streams:
        st.wait_stream(main)
    for task, st in zip(wave, streams):
        _record_tensors_on_stream(extract_input_tensors_fn(task), st)

    results: list[dict | None] = [None] * len(wave)
    errs: list[BaseException] = []
    err_lock = threading.Lock()

    def _worker(slot: int, task: dict, st: torch.cuda.Stream) -> None:
        try:
            with torch.cuda.device(dev), torch.cuda.stream(st):
                results[slot] = run_task_fn(task)
        except BaseException as exc:
            with err_lock:
                errs.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(i, task, st), name=f"fitq-ms-{i}")
        for i, (task, st) in enumerate(zip(wave, streams))
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    for st in streams:
        main.wait_stream(st)
    if errs:
        raise errs[0]

    merged: dict = {}
    for res_d in results:
        assert res_d is not None
        _record_tensors_on_stream(extract_output_tensors_fn(res_d), main)
        merged.update(res_d)
    return merged
