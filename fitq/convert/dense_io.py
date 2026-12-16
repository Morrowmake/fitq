# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""RAM-bounded 1-layer-ahead weight prefetch and 1-slot async layer checkpoint committer.

Designed for zero-bubble layer I/O overlap during streamed conversion while preserving:
  - Strict <= 1 prefetched layer in flight, honoring ``--max-host-ram`` (``FITQ_MAX_HOST_RAM_BYTES``)
    and container cgroup caps via ``fitq.convert.runner.available_host_ram_bytes``.
  - Strict <= 1 in-flight background layer commit with main-thread state/pruning finalization,
    so crash-resume invariants and error propagation stay deterministic and loud.
  - 0-bit exact output parity regardless of whether prefetch or async commit is enabled or disabled.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import os
import time
from typing import Any, Callable

import torch

from fitq.convert.runner import available_host_ram_bytes

_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

DEFAULT_PREFETCH_RAM_RESERVE_BYTES = 2 << 30      # keep >= 2 GiB free host RAM headroom
DEFAULT_PIN_MAX_BYTES = 2 << 30                   # cap page-locked staging per layer at 2 GiB
DEFAULT_ASYNC_COMMIT_RAM_RESERVE_BYTES = 2 << 30  # keep >= 2 GiB free host RAM for async commit


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "off", "false", "no")


def estimate_layer_raw_bytes(arch, l: int) -> int:
    """Fast header-only estimate of raw checkpoint bytes for physical layer ``l`` (0 if unavailable)."""
    ck = getattr(arch, "ck", None)
    if ck is None or not hasattr(ck, "info") or not hasattr(arch, "layer_names"):
        return 0
    try:
        names = arch.layer_names(l)
    except Exception:
        return 0
    total = 0
    for k in names:
        try:
            info = ck.info(k)
        except Exception:
            continue
        shape = info.get("shape") or ()
        n = 1
        for s in shape:
            n *= int(s)
        eb = _DTYPE_BYTES.get(str(info.get("dtype", "BF16")).upper(), 2)
        total += n * eb
    return int(total)


def _raw_dict_nbytes(raw: dict | None) -> int:
    if not isinstance(raw, dict):
        return 0
    total = 0
    for v in raw.values():
        if isinstance(v, torch.Tensor):
            total += int(v.numel()) * int(v.element_size())
        elif hasattr(v, "nbytes"):
            total += int(v.nbytes)
    return total


def _try_pin_raw(raw: dict, *, dev_index: int | None, pin_cap_bytes: int) -> dict:
    """Best-effort pin of non-mmap CPU tensors for faster H2D DMA; falls back cleanly on any failure."""
    if pin_cap_bytes <= 0 or not torch.cuda.is_available():
        return raw
    nb = _raw_dict_nbytes(raw)
    if nb <= 0 or nb > pin_cap_bytes:
        return raw
    try:
        if dev_index is not None:
            torch.cuda.set_device(dev_index)
        pinned: dict = {}
        for k, v in raw.items():
            if (isinstance(v, torch.Tensor) and v.device.type == "cpu"
                    and not v.is_pinned() and v.is_contiguous()
                    and not getattr(v, "_fitq_ro_mmap", False)):
                # Avoid copying large mmap-backed / shared-expert tensors (their storage is file-backed)
                try:
                    if v.untyped_storage().nbytes() > 0:
                        pinned[k] = v.pin_memory()
                    else:
                        pinned[k] = v
                except Exception:
                    pinned[k] = v
            else:
                pinned[k] = v
        return pinned
    except Exception:
        return raw


class BoundedLayerPrefetcher:
    """Strictly 1-layer-ahead, host-RAM-bounded safetensors prefetcher with optional pinned CPU staging.

    - Never holds more than 1 prefetched layer in flight (``len(self._fut) <= 1``).
    - Checks ``available_host_ram_bytes()`` (honoring ``--max-host-ram`` / ``FITQ_MAX_HOST_RAM_BYTES``
      and cgroup limits) before submitting background reads; skips prefetch cleanly when tight.
    - Respects ``FITQ_LAYER_PREFETCH=0|off`` (or ``enabled=False``) for deterministic A/B parity tests.
    - Falls back directly to ``arch.build_layer(l)`` when ``arch`` lacks ``read_layer`` (unit-test mocks).
    """

    def __init__(
        self,
        arch,
        *,
        dev: torch.device | str | None = None,
        enabled: bool | None = None,
        pin_memory: bool = True,
        ram_reserve_bytes: int = DEFAULT_PREFETCH_RAM_RESERVE_BYTES,
        max_prefetch_bytes: int | None = None,
        pin_max_bytes: int = DEFAULT_PIN_MAX_BYTES,
        avail_ram_fn: Callable[[], int | None] | None = None,
        thread_prefix: str = "fitq-prefetch",
    ):
        self.arch = arch
        can_read = hasattr(arch, "read_layer")
        want = _env_enabled("FITQ_LAYER_PREFETCH", True) if enabled is None else bool(enabled)
        self.enabled = bool(can_read and want)
        self._dev = torch.device(dev) if dev is not None else None
        self._dev_is_cuda = bool(self._dev is not None and self._dev.type == "cuda" and torch.cuda.is_available())
        self._dev_index = self._dev.index if (self._dev_is_cuda and self._dev is not None) else None
        # Skip pin_memory when expert mmap is active so file-backed tensors are never duplicated
        self._pin_memory = bool(pin_memory and self._dev_is_cuda and getattr(arch, "expert_source", "copy") != "mmap")
        self._ram_reserve_bytes = max(0, int(ram_reserve_bytes))
        self._max_prefetch_bytes = None if max_prefetch_bytes is None else max(0, int(max_prefetch_bytes))
        self._pin_max_bytes = max(0, int(pin_max_bytes))
        self._avail_ram_fn = avail_ram_fn or (
            lambda: available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        )
        self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_prefix) if self.enabled else None
        self._fut: dict[int, Future] = {}
        self._est_cache: dict[int, int] = {}
        self._last_raw_bytes: int = 0
        # Diagnostics
        self.prefetched_hits: int = 0
        self.sync_misses: int = 0
        self.skipped_ram_guard: int = 0
        self.peak_inflight: int = 0
        self.prefetch_wait_sec: float = 0.0

    def _estimate_bytes(self, l: int) -> int:
        est = self._est_cache.get(l)
        if est is None:
            est = estimate_layer_raw_bytes(self.arch, l)
            self._est_cache[l] = est
        return est if est > 0 else self._last_raw_bytes

    def _can_prefetch_bytes(self, est_bytes: int) -> tuple[bool, int]:
        """Return ``(allow_prefetch, effective_pin_cap_bytes)`` under host RAM + ``--max-host-ram`` limits."""
        if self._max_prefetch_bytes is not None:
            if est_bytes > self._max_prefetch_bytes:
                return False, 0
        avail = self._avail_ram_fn()
        if avail is None:
            return True, self._pin_max_bytes
        avail_i = int(avail)
        # Need headroom for both the prefetched layer and runtime reserve (plus 2x safety for pin copy)
        budget = max(0, avail_i - self._ram_reserve_bytes)
        if self._max_prefetch_bytes is not None:
            budget = min(budget, self._max_prefetch_bytes)
        if est_bytes > 0 and est_bytes > budget:
            return False, 0
        # Allow pinning only when layer size fits comfortably in <= 1/8 of available host RAM
        pin_cap = min(self._pin_max_bytes, max(0, avail_i // 8))
        if est_bytes > 0 and 2 * est_bytes > budget:
            pin_cap = 0
        return True, pin_cap

    def _load_one(self, l: int, pin_cap: int) -> dict:
        raw = self.arch.read_layer(l, getattr(self.arch, "read_pool", None))
        if self._pin_memory and pin_cap > 0 and isinstance(raw, dict):
            raw = _try_pin_raw(raw, dev_index=self._dev_index, pin_cap_bytes=pin_cap)
        return raw

    def prefetch(self, nxt: int | None) -> bool:
        """Schedule at most 1 background read for physical layer ``nxt``; returns True if queued/already queued."""
        if not self.enabled or nxt is None or self._io is None:
            return False
        nxt_i = int(nxt)
        if nxt_i in self._fut:
            return True
        # Strictly <= 1 prefetched layer in flight: drop any stale entry before queuing nxt
        for k in list(self._fut):
            self._fut.pop(k).cancel()
        est_b = self._estimate_bytes(nxt_i)
        allow, pin_cap = self._can_prefetch_bytes(est_b)
        if not allow:
            self.skipped_ram_guard += 1
            return False
        self._fut[nxt_i] = self._io.submit(self._load_one, nxt_i, pin_cap)
        self.peak_inflight = max(self.peak_inflight, len(self._fut))
        return True

    def build(self, l: int, nxt: int | None = None):
        """Return built module for layer ``l`` (using prefetched raw dict when available) and prefetch ``nxt``."""
        if not self.enabled:
            return self.arch.build_layer(l)
        l_i = int(l)
        f = self._fut.pop(l_i, None)
        raw = None
        if f is not None:
            t0 = time.perf_counter()
            raw = f.result()
            self.prefetch_wait_sec += time.perf_counter() - t0
            self.prefetched_hits += 1
            nb = _raw_dict_nbytes(raw)
            if nb > 0:
                self._last_raw_bytes = nb
        else:
            self.sync_misses += 1
        # Cancel any other stale future so at most 1 layer is ever prefetched
        for k in list(self._fut):
            if nxt is None or k != int(nxt):
                self._fut.pop(k).cancel()
        if nxt is not None:
            self.prefetch(int(nxt))
        if raw is not None:
            return self.arch.build_layer(l_i, raw)
        return self.arch.build_layer(l_i)

    def clear(self) -> None:
        for f in self._fut.values():
            f.cancel()
        self._fut.clear()

    def close(self) -> None:
        self.clear()
        if self._io is not None:
            self._io.shutdown(wait=True)
            self._io = None


class AsyncLayerCommitter:
    """Strictly 1-slot background layer checkpoint writer with main-thread state finalization.

    Overlaps CPU prepacking and atomic disk writes (``_save_prepacked_source`` / ``atomic_torch_save``
    + part/capture cleanup) with the next layer's GPU work while keeping ``state.json`` updates,
    ``clock.progress``, and internal ``H_out`` pruning strictly serialized on the main thread.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        ram_reserve_bytes: int = DEFAULT_ASYNC_COMMIT_RAM_RESERVE_BYTES,
        avail_ram_fn: Callable[[], int | None] | None = None,
        thread_prefix: str = "fitq-commit",
    ):
        self.enabled = _env_enabled("FITQ_ASYNC_COMMIT", True) if enabled is None else bool(enabled)
        self._ram_reserve_bytes = max(0, int(ram_reserve_bytes))
        self._avail_ram_fn = avail_ram_fn or (
            lambda: available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        )
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_prefix) if self.enabled else None
        self._inflight: tuple[Future, Callable[[Any], None]] | None = None
        # Diagnostics
        self.async_commits: int = 0
        self.sync_commits: int = 0
        self.flush_wait_sec: float = 0.0

    @property
    def has_inflight(self) -> bool:
        return self._inflight is not None

    def _finish_inflight(self) -> None:
        if self._inflight is None:
            return
        fut, on_complete = self._inflight
        self._inflight = None
        t0 = time.perf_counter()
        result = fut.result()
        self.flush_wait_sec += time.perf_counter() - t0
        on_complete(result)

    def poll_completed(self) -> bool:
        """Non-blocking check: if the in-flight commit finished, run its main-thread finalizer immediately."""
        if self._inflight is None:
            return False
        fut, _ = self._inflight
        if not fut.done():
            return False
        self._finish_inflight()
        return True

    def flush(self) -> None:
        """Wait for any in-flight commit to finish, propagate any error, and run its main-thread finalizer."""
        self._finish_inflight()

    def _can_run_async(self, est_bytes: int) -> bool:
        if not self.enabled or self._pool is None:
            return False
        if est_bytes <= 0:
            return True
        avail = self._avail_ram_fn()
        if avail is None:
            return True
        # Require 2x est_bytes headroom (records + prepack buffer) plus reserve
        return int(avail) >= (2 * int(est_bytes) + self._ram_reserve_bytes)

    def submit(
        self,
        write_fn: Callable[[], Any],
        on_complete: Callable[[Any], None],
        *,
        on_async_complete: Callable[[Any], None] | None = None,
        est_bytes: int = 0,
        sync: bool = False,
    ) -> bool:
        """Commit one layer: drains any prior in-flight commit first (bounded depth = 1), then runs ``write_fn``.

        Returns ``True`` when dispatched asynchronously (``on_async_complete`` will also run on the main thread
        inside ``poll_completed()``/``flush()``), or ``False`` when executed synchronously inline.
        """
        self.flush()
        if sync or not self._can_run_async(est_bytes):
            self.sync_commits += 1
            res = write_fn()
            on_complete(res)
            return False
        assert self._pool is not None
        self.async_commits += 1

        def _both(res: Any) -> None:
            on_complete(res)
            if on_async_complete is not None:
                on_async_complete(res)

        fut = self._pool.submit(write_fn)
        self._inflight = (fut, _both)
        return True

    def close(self) -> None:
        try:
            self.flush()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None
