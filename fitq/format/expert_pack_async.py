# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Batched asynchronous expert record packing: single pinned D2H transfer per batch + background CPU SHA-256."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

if TYPE_CHECKING:
    import torch

from fitq.format.header import (
    TILE,
    TILE_ORDER_V2,
    HxFormatError,
    Names,
    words_per_stream,
)
from fitq.format.records import PackedTensor


def _stage_cpu_tensor(
    t: torch.Tensor | None,
    *,
    pin_memory: bool,
    copy_stream: Any,
) -> torch.Tensor | None:
    if t is None:
        return None
    import torch

    if not t.is_cuda:
        return t
    src = t.detach().contiguous()
    dst = torch.empty(src.shape, dtype=src.dtype, pin_memory=pin_memory)
    if copy_stream is not None:
        with torch.cuda.stream(copy_stream):
            dst.copy_(src, non_blocking=True)
        src.record_stream(copy_stream)
    else:
        dst.copy_(src, non_blocking=True)
    return dst


def _stage_common_cpu(
    common: dict[str, Any],
    *,
    pin_memory: bool,
    copy_stream: Any,
) -> dict[str, Any]:
    import torch

    out = dict(common)
    if "s_row" in out and isinstance(out["s_row"], torch.Tensor):
        out["s_row"] = _stage_cpu_tensor(out["s_row"], pin_memory=pin_memory, copy_stream=copy_stream)
    if "out_neg" in out and isinstance(out["out_neg"], torch.Tensor):
        out["out_neg"] = _stage_cpu_tensor(out["out_neg"], pin_memory=pin_memory, copy_stream=copy_stream)
    return out


def _unpin_if_pinned(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is None:
        return None
    if t.is_pinned():
        return t.clone()
    return t


def _batch_pack_budget(device: torch.device) -> int:
    from fitq.format import writer as _w

    single = int(_w._expert_pack_budget(device))
    # Allow batching multiple experts into a single transfer on normal datacenter GPUs while
    # preserving tight-VRAM, unified-memory, and unit-test budget caps verbatim.
    if single >= (16 << 20):
        return single * 8
    return single


@dataclass
class _PackedItemPlan:
    choice: Any
    common: dict[str, Any]
    nr: int
    nc: int
    nw: int
    # List of (host_flat_tensor, status_idx, payload_offset_i32, row_start, row_end)
    segments: list[tuple[torch.Tensor, int, int, int, int]]


@dataclass
class _FallbackItemPlan:
    choice: Any
    common: dict[str, Any]
    states_host: torch.Tensor


class PendingExpertBatch:
    """In-flight batched expert transfer ready to be packed & SHA-256 hashed on a background CPU thread."""

    def __init__(
        self,
        *,
        names: Names | None,
        packed_plans: list[_PackedItemPlan] | None = None,
        fallback_plans: list[_FallbackItemPlan] | None = None,
        events: list[Any] | None = None,
        est_bytes: int = 0,
    ):
        self._names = names
        self._packed_plans = packed_plans
        self._fallback_plans = fallback_plans
        self._events = list(events or ())
        self._est_bytes = int(est_bytes)
        self._result: list[Any] | None = None
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        if self._result is not None:
            return len(self._result)
        if self._packed_plans is not None:
            return len(self._packed_plans)
        if self._fallback_plans is not None:
            return len(self._fallback_plans)
        return 0

    @property
    def est_bytes(self) -> int:
        return self._est_bytes

    @property
    def is_materialized(self) -> bool:
        return self._result is not None

    def materialize(self, *, workers: int = 1) -> list[Any]:
        """Wait for async D2H event(s), check status words, and run ``pack_packed_matrix_u32`` + CPU SHA-256."""
        if self._result is not None:
            return list(self._result)

        with self._lock:
            if self._result is not None:
                return list(self._result)

            for ev in self._events:
                if ev is not None:
                    ev.synchronize()
            self._events.clear()

            if self._fallback_plans is not None:
                fb_plans = self._fallback_plans
                out: list[Any] = []
                for fp in fb_plans:
                    common = dict(fp.common)
                    common["s_row"] = _unpin_if_pinned(common.get("s_row"))
                    common["out_neg"] = _unpin_if_pinned(common.get("out_neg"))
                    st = _unpin_if_pinned(fp.states_host)
                    out.append(PackedTensor(code=fp.choice.describe(), states=st, **common))
                # Publish _result BEFORE dropping _fallback_plans so concurrent readers never observe empty plans.
                self._result = out
                self._fallback_plans = None
                return list(out)

            plans = self._packed_plans or []
            names = self._names
            if not plans:
                self._result = []
                self._packed_plans = None
                return []

            from fitq.format.writer import pack_packed_matrix_u32

            def _build_one(plan: _PackedItemPlan):
                name = plan.common["name"]
                # Always copy out of any pinned staging tensor into pageable numpy memory so pinned
                # host buffers are released immediately after materialize() completes.
                if len(plan.segments) == 1:
                    host_flat, status_idx, off, r0, r1 = plan.segments[0]
                    if int(host_flat[status_idx].item()) != 0:
                        raise HxFormatError(f"{name}: invalid expert ring")
                    n_words = plan.nc * (r1 - r0) * plan.nw
                    sl = host_flat[off:off + n_words].numpy().view(np.uint32).reshape(plan.nc, plan.nr, plan.nw)
                    words = np.array(sl, dtype=np.uint32, copy=True)
                else:
                    words = np.empty((plan.nc, plan.nr, plan.nw), dtype=np.uint32)
                    for host_flat, status_idx, off, r0, r1 in plan.segments:
                        if int(host_flat[status_idx].item()) != 0:
                            raise HxFormatError(f"{name}: invalid expert ring")
                        n_words = plan.nc * (r1 - r0) * plan.nw
                        sl = host_flat[off:off + n_words].numpy().view(np.uint32).reshape(plan.nc, r1 - r0, plan.nw)
                        words[:, r0:r1] = sl
                common = dict(plan.common)
                common["s_row"] = _unpin_if_pinned(common.get("s_row"))
                common["out_neg"] = _unpin_if_pinned(common.get("out_neg"))
                return pack_packed_matrix_u32(
                    **common,
                    code=plan.choice.describe(),
                    streams_u32=words,
                    names=names,
                    tile_order=TILE_ORDER_V2,
                )

            nw = max(1, min(int(workers), len(plans)))
            try:
                if nw > 1:
                    with ThreadPoolExecutor(max_workers=nw, thread_name_prefix="fitq-epack") as ex:
                        out = list(ex.map(_build_one, plans))
                else:
                    out = [_build_one(p) for p in plans]
                self._result = out
            finally:
                # Release staging pinned buffers even if a planted invalid ring raises HxFormatError.
                self._packed_plans = None
            return list(out)


def expert_record_batch_async(
    items: Sequence[tuple[torch.Tensor, Any, dict[str, Any]]],
    names: Names | None,
    *,
    device_pack: bool | None = None,
    strip: int = 4096,
    pin_memory: bool = True,
    copy_stream: Any = None,
) -> PendingExpertBatch:
    """Pack a batch of expert tile states on device and launch ONE async pinned D2H copy per bounded buffer.

    Zero CPU SHA-256 and zero blocking ``.cpu()`` sync run on the caller (GPU) thread. Call
    ``pending.materialize()`` (or pass through :func:`submit_expert_part_async`) on the background
    CPU thread to finish ``pack_packed_matrix_u32`` + SHA-256. Produces 0-bit identical packed bytes
    and SHA-256 vs synchronous :func:`fitq.format.writer.expert_record`.
    """
    import torch
    from fitq.format.tables import _pack_rows_torch

    if not items:
        return PendingExpertBatch(names=names, packed_plans=[], est_bytes=0)

    first_states = items[0][0]
    dev = first_states.device
    is_cuda = (dev.type == "cuda")
    use_pin = bool(pin_memory and is_cuda)
    if device_pack is None:
        device_pack = is_cuda

    xfer_stream = copy_stream if (is_cuda and copy_stream is not None) else None
    cur_stream = torch.cuda.current_stream(dev) if is_cuda else None
    if xfer_stream is not None and cur_stream is not None:
        xfer_stream.wait_stream(cur_stream)

    if names is None or not device_pack:
        fb_plans: list[_FallbackItemPlan] = []
        est_b = 0
        for states, choice, common in items:
            dtype = torch.int64 if choice.pm.is_split else torch.int32
            st_dev = states.to(dtype)
            st_host = _stage_cpu_tensor(st_dev, pin_memory=use_pin, copy_stream=xfer_stream)
            assert st_host is not None
            c_cpu = _stage_common_cpu(common, pin_memory=use_pin, copy_stream=xfer_stream)
            fb_plans.append(_FallbackItemPlan(choice=choice, common=c_cpu, states_host=st_host))
            est_b += int(st_host.numel()) * int(st_host.element_size())
        events: list[Any] = []
        if is_cuda:
            ev = torch.cuda.Event()
            ev.record(xfer_stream if xfer_stream is not None else cur_stream)
            events.append(ev)
        return PendingExpertBatch(names=names, fallback_plans=fb_plans, events=events, est_bytes=est_b)

    # Validate every item upfront before launching GPU kernels.
    specs: list[tuple[int, torch.Tensor, Any, dict[str, Any], int, int, int, int]] = []
    for idx, (states, choice, common) in enumerate(items):
        if states.device != dev:
            raise HxFormatError(f"{common['name']}: mixed devices in expert_record_batch_async ({states.device} != {dev})")
        n, k = common["shape"]
        nr, nc, ns = n // TILE, k // TILE, 256 // choice.V
        if states.shape != (nr, nc, ns) or states.dtype not in (torch.int32, torch.int64):
            raise HxFormatError("invalid expert tile states")
        nw = words_per_stream(choice.V, choice.kS)
        specs.append((idx, states, choice, common, nr, nc, ns, nw))

    budget = max(8, _batch_pack_budget(dev))
    budget_words = max(2, budget // 4)

    plans: list[_PackedItemPlan] = [
        _PackedItemPlan(
            choice=choice,
            common=_stage_common_cpu(common, pin_memory=use_pin, copy_stream=xfer_stream),
            nr=nr,
            nc=nc,
            nw=nw,
            segments=[],
        )
        for _idx, _states, choice, common, nr, nc, _ns, nw in specs
    ]

    # Build bounded work chunks: each chunk is packed into ONE contiguous int32 GPU buffer
    # `[status_0, ..., status_{m-1}, payload_0, ..., payload_{m-1}]` and copied in ONE async D2H DMA!
    # Entry in pending_ops: (item_idx, states, choice, common, nc, ns, nw, r0, r1, step)
    pending_ops: list[tuple[int, torch.Tensor, Any, dict[str, Any], int, int, int, int, int, int]] = []
    events = []
    est_bytes = 0

    def _flush_ops() -> None:
        nonlocal est_bytes
        if not pending_ops:
            return
        m = len(pending_ops)
        total_payload_words = sum(nc * (r1 - r0) * nw for _, _, _, _, nc, _, nw, r0, r1, _ in pending_ops)
        dev_flat = torch.empty(m + total_payload_words, dtype=torch.int32, device=dev)
        dev_flat[:m].zero_()
        cursor = m
        seg_meta: list[tuple[int, int, int, int, int]] = []
        for op_i, (item_idx, states, choice, common, nc, ns, nw, r0, r1, step) in enumerate(pending_ops):
            status = dev_flat[op_i]
            n_rows = r1 - r0
            n_words = nc * n_rows * nw
            payload = dev_flat[cursor:cursor + n_words].view(nc, n_rows, nw)
            for start in range(r0, r1, step):
                block = states[start:min(start + step, r1)]
                flat = block.reshape(-1, ns).long()
                packed = _pack_rows_torch(flat, choice, len(flat), 256, status=status)
                if packed is None:
                    raise HxFormatError(f"{common['name']}: invalid expert ring")
                off_r = start - r0
                payload[:, off_r:off_r + len(block)].copy_(packed.view(len(block), nc, nw).transpose(0, 1))
                del flat, packed
            seg_meta.append((item_idx, op_i, cursor, r0, r1))
            cursor += n_words
        if is_cuda:
            host_flat = torch.empty(dev_flat.shape, dtype=torch.int32, pin_memory=use_pin)
            if xfer_stream is not None:
                assert cur_stream is not None
                xfer_stream.wait_stream(cur_stream)
                with torch.cuda.stream(xfer_stream):
                    host_flat.copy_(dev_flat, non_blocking=True)
                dev_flat.record_stream(xfer_stream)
                ev = torch.cuda.Event()
                ev.record(xfer_stream)
            else:
                host_flat.copy_(dev_flat, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(cur_stream)
            events.append(ev)
        else:
            host_flat = dev_flat
        del dev_flat
        est_bytes += total_payload_words * 4
        for item_idx, status_idx, off_w, r0, r1 in seg_meta:
            plans[item_idx].segments.append((host_flat, status_idx, off_w, r0, r1))
        pending_ops.clear()

    cur_words = 0
    for idx, states, choice, common, nr, nc, ns, nw in specs:
        row_words = nc * nw
        step = max(1, strip // nc)
        max_rows_in_buf = max(1, (budget_words - 1) // max(1, row_words))
        step = min(step, max_rows_in_buf)
        group = max(1, max_rows_in_buf // step) * step
        for r0 in range(0, nr, group):
            r1 = min(nr, r0 + group)
            need_words = 1 + nc * (r1 - r0) * nw
            if pending_ops and (cur_words + need_words > budget_words):
                _flush_ops()
                cur_words = 0
            pending_ops.append((idx, states, choice, common, nc, ns, nw, r0, r1, step))
            cur_words += need_words
    _flush_ops()

    if is_cuda and not events:
        ev = torch.cuda.Event()
        ev.record(xfer_stream if xfer_stream is not None else cur_stream)
        events.append(ev)

    return PendingExpertBatch(names=names, packed_plans=plans, events=events, est_bytes=est_bytes)


def materialize_part_records(records: Sequence[Any], *, workers: int = 1) -> list[Any]:
    """Expand any :class:`PendingExpertBatch` entries in ``records`` in-place in canonical order."""
    out: list[Any] = []
    for item in records:
        if isinstance(item, PendingExpertBatch):
            out.extend(item.materialize(workers=workers))
        else:
            out.append(item)
    return out


def submit_expert_part_async(
    part_saver: Any,
    write_part_fn: Callable[[list[tuple[str, dict[str, Any]]]], None],
    part_items: Sequence[tuple[str, dict[str, Any]]],
    *,
    keys: set[tuple[Path, str]],
    est_bytes: int | None = None,
    pack_workers: int = 1,
) -> bool:
    """Move ``PendingExpertBatch.materialize()`` (``pack_packed_matrix_u32`` + CPU SHA-256) and part save onto ``AsyncPartSaver``.

    Each entry in ``part_items`` is ``(part_key, part_dict)`` where ``part_dict["records"]`` may contain
    regular records and/or :class:`PendingExpertBatch` instances. Returns True if submitted asynchronously,
    False if executed synchronously (e.g. tight host RAM or disabled saver).
    """
    items_copy = list(part_items)
    if est_bytes is None:
        est = 0
        for _k, obj in items_copy:
            if isinstance(obj, dict):
                for rec in obj.get("records") or ():
                    if isinstance(rec, PendingExpertBatch):
                        est += rec.est_bytes
                    else:
                        est += sum(int(t.nbytes) for t in getattr(rec, "parts", {}).values())
        est_bytes = est

    def _run_bg() -> None:
        materialized: list[tuple[str, dict[str, Any]]] = []
        for k, obj in items_copy:
            if isinstance(obj, dict) and "records" in obj:
                new_obj = dict(obj)
                new_obj["records"] = materialize_part_records(obj["records"], workers=pack_workers)
                materialized.append((k, new_obj))
            else:
                materialized.append((k, obj))
        write_part_fn(materialized)

    if part_saver is None:
        _run_bg()
        return False
    return bool(part_saver.submit(_run_bg, set(keys), est_bytes=int(est_bytes)))
