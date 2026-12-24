# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Hardware-guarded asynchronous GPU block-FP layer decode prefetcher.

Overlaps layer ``l+1`` block-scaled FP4/FP8 (MXFP4/NVFP4/MXFP8/FP8) host read and GPU
dequantization in ``arch.build_layer(l+1)`` with layer ``l`` GPU compute on a dedicated
CUDA stream while preserving:

  - 100% bit-exact, deterministic dequantized weights (``torch.equal`` vs sync ``build_layer``)
  - Strict CUDA stream/event ordering (``cur_stream.wait_event(done_ev)`` + ``record_stream``)
  - Strict ``<= 1`` prefetched layer in flight
  - Hardware-portable VRAM & host-RAM guards (skips unified-memory devices, ``< 24 GiB`` GPUs,
    tight free VRAM ``< max(8 GiB, 2.5 * layer_vram_bytes)``, and ``FITQ_BLOCKFP_PREFETCH=0``)
  - Leak-free cancellation & stream teardown on exceptions or normal loop exit
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import math
import os
import re
from typing import Any, Callable

from fitq._lazy import lazy_torch
from fitq.convert.runtime.compat import is_unified_memory_device, mem_get_info as _cap_mem_get_info

torch: Any = lazy_torch()

MIN_TOTAL_VRAM_BYTES = 24 << 30
MIN_FREE_VRAM_BYTES = 8 << 30
LAYER_VRAM_MULT = 2.5
MIN_FREE_HOST_RAM_BYTES = 8 << 30
LAYER_HOST_RAM_MULT = 2.5

_EXPERT_KEY_RE = re.compile(r"(?:^|\.)experts\.\d+\.(?:gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$")
_DISABLED_ENV_VALUES = frozenset({"0", "false", "no", "off"})


def blockfp_prefetch_env_enabled() -> bool:
    """Return False when ``FITQ_BLOCKFP_PREFETCH`` is explicitly disabled (``0|false|no|off``)."""
    raw = os.environ.get("FITQ_BLOCKFP_PREFETCH", "1").strip().lower()
    return raw not in _DISABLED_ENV_VALUES


def arch_has_blockfp(arch) -> bool:
    """True when ``arch`` loads a checkpoint containing block-scaled FP4/FP8 weights."""
    if arch is None:
        return False
    if bool(getattr(arch, "_has_blockfp", False)):
        return True
    ck = getattr(arch, "ck", None)
    blocks = getattr(ck, "blocks", None) if ck is not None else None
    return bool(blocks)


def raw_has_blockfp(raw: Any) -> bool:
    """True when a ``read_layer`` dict contains packed or lazy block-FP weights."""
    if not isinstance(raw, dict):
        return False
    if "_mxfp4_experts" in raw or "_mxfp4_experts_lazy" in raw:
        return True
    from fitq.format.blockfp_gpu import PackedBlockFP

    return any(isinstance(v, PackedBlockFP) for v in raw.values())


def resolve_arch_device(arch, dev: Any = None) -> torch.device | None:
    """Resolve effective target device from explicit ``dev`` or ``arch.dev``."""
    raw = dev if dev is not None else getattr(arch, "dev", None)
    if raw is None:
        return None
    d = raw if isinstance(raw, torch.device) else torch.device(raw)
    if d.type == "cuda" and d.index is None and torch.cuda.is_available():
        d = torch.device("cuda", torch.cuda.current_device())
    return d


def _iter_module_tensors(mod) -> list[Any]:
    """Return unique tensor objects owned by ``mod`` (parameters and non-None buffers)."""
    if mod is None or not hasattr(mod, "parameters"):
        return []
    seen: set[int] = set()
    out: list[Any] = []
    for t in list(mod.parameters()) + list(mod.buffers()):
        if isinstance(t, torch.Tensor) and id(t) not in seen:
            seen.add(id(t))
            out.append(t)
    return out


def measure_module_device_bytes(mod) -> tuple[int, int]:
    """Measure ``(gpu_bytes, private_cpu_bytes)`` held by ``mod`` (skips meta and shared ro-mmap storage)."""
    gpu_b = 0
    cpu_b = 0
    for t in _iter_module_tensors(mod):
        if t.device.type == "meta":
            continue
        nb = int(t.numel()) * int(t.element_size())
        if t.device.type == "cuda":
            gpu_b += nb
        elif t.device.type == "cpu":
            if getattr(t, "_fitq_ro_mmap", False) or getattr(t, "_fitq_shared_expert", False):
                continue
            cpu_b += nb
    # Account for private packed CPU expert buffers (e.g. PackedExperts without shared_expert_store).
    if mod is not None and hasattr(mod, "modules"):
        seen_parts: set[int] = set()
        for sub in mod.modules():
            ps = getattr(sub, "_packed_source", None)
            parts = getattr(ps, "_parts", None) if ps is not None else None
            if isinstance(parts, dict) and id(parts) not in seen_parts:
                seen_parts.add(id(parts))
                for pt in parts.values():
                    if isinstance(pt, torch.Tensor) and pt.device.type == "cpu":
                        if getattr(pt, "_fitq_ro_mmap", False) or getattr(pt, "_fitq_shared_expert", False):
                            continue
                        cpu_b += int(pt.numel()) * int(pt.element_size())
    return gpu_b, cpu_b


def estimate_layer_device_bytes(
    arch,
    l: int,
    *,
    last_gpu_bytes: int = 0,
    last_cpu_bytes: int = 0,
) -> tuple[int, int]:
    """Estimate ``(gpu_bytes, private_cpu_bytes)`` for physical layer ``l``."""
    est_gpu = 0
    est_cpu = 0
    ck = getattr(arch, "ck", None)
    if ck is not None and hasattr(arch, "layer_names") and hasattr(arch, "layer_prefix") and hasattr(ck, "info"):
        try:
            pfx = arch.layer_prefix(l)
            names = arch.layer_names(l)
            dtype = getattr(arch, "dtype", None)
            elem_b = int(dtype.itemsize) if isinstance(dtype, torch.dtype) else 2
            exp_full = set(arch.expert_tensor_names(pfx)) if hasattr(arch, "expert_tensor_names") else set()
            exp_b = 0
            dense_b = 0
            for k in names:
                if k.endswith("engram.embed.weight"):
                    continue
                info = ck.info(k)
                shape = info.get("shape") or ()
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                nb = numel * elem_b
                loc = k[len(pfx) :] if k.startswith(pfx) else k
                if k in exp_full or _EXPERT_KEY_RE.search(loc):
                    exp_b += nb
                else:
                    dense_b += nb
            has_shared = getattr(arch, "shared_expert_store", None) is not None
            if getattr(arch, "_packed_hout", False):
                est_gpu = dense_b
                # Packed MXFP4 experts occupy ~17/32 bytes per element in private CPU RAM when unshared.
                est_cpu = 0 if has_shared else (exp_b * 17) // (32 * max(1, elem_b))
            elif getattr(arch, "offload_experts", "auto") == "always":
                est_gpu = dense_b
                est_cpu = 0 if has_shared else exp_b
            else:
                est_gpu = dense_b + exp_b
                est_cpu = 0
        except Exception:
            est_gpu = 0
            est_cpu = 0
    return max(int(est_gpu), int(last_gpu_bytes)), max(int(est_cpu), int(last_cpu_bytes))


def can_async_gpu_prefetch(
    dev: torch.device | None,
    *,
    layer_gpu_bytes: int,
    layer_cpu_bytes: int = 0,
    free_vram_bytes_override: int | None = None,
    total_vram_bytes_override: int | None = None,
    avail_host_ram_bytes_override: int | None = None,
    unified_override: bool | None = None,
    allow_mock_device: bool = False,
) -> tuple[bool, str]:
    """Check hardware-portable VRAM, unified-memory, host-RAM, and env guards for GPU block-FP prefetch.

    Returns ``(allowed, reason)``. Skips cleanly (never OOMs) on:
      - ``FITQ_BLOCKFP_PREFETCH=0|false|no|off``
      - CPU / non-CUDA devices (unless ``allow_mock_device=True`` for unit tests)
      - Unified-memory GPUs (e.g. GB10 / Orin / Thor)
      - Consumer / tight-VRAM GPUs with ``total_vram < 24 GiB``
      - Insufficient live free VRAM: requires ``avail_vram >= max(8 GiB, 2.5 * layer_gpu_bytes)``
      - Insufficient host RAM when holding offloaded private CPU experts
    """
    if not blockfp_prefetch_env_enabled():
        return False, "env_disabled"

    if not allow_mock_device:
        if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
            return False, "non_cuda"

    is_uni = unified_override
    if is_uni is None:
        if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
            try:
                is_uni = bool(is_unified_memory_device(dev))
            except Exception:
                is_uni = False
        else:
            is_uni = False
    if is_uni:
        return False, "unified_memory"

    free_b = free_vram_bytes_override
    total_b = total_vram_bytes_override
    if free_b is None or total_b is None:
        if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
            return False, "non_cuda"
        try:
            raw_free, raw_total = _cap_mem_get_info(dev)
            cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
            if free_b is None:
                free_b = int(raw_free) + cached_free
            if total_b is None:
                total_b = int(raw_total)
        except Exception:
            return False, "vram_probe_failed"

    if int(total_b) < MIN_TOTAL_VRAM_BYTES:
        return False, "tight_total_vram"

    need_vram = max(MIN_FREE_VRAM_BYTES, int(math.ceil(LAYER_VRAM_MULT * max(0, int(layer_gpu_bytes)))))
    if int(free_b) < need_vram:
        return False, "insufficient_free_vram"

    if int(layer_cpu_bytes) > 0:
        avail_ram = avail_host_ram_bytes_override
        if avail_ram is None:
            from fitq.convert.runner import available_host_ram_bytes

            avail_ram = available_host_ram_bytes(fallback=None, use_sysconf_fallback=True)
        if avail_ram is not None:
            need_ram = max(
                MIN_FREE_HOST_RAM_BYTES,
                int(math.ceil(LAYER_HOST_RAM_MULT * max(0, int(layer_cpu_bytes)))),
            )
            if int(avail_ram) < need_ram:
                return False, "insufficient_host_ram"

    return True, "ok"


def describe_blockfp_prefetch_status(
    arch,
    *,
    dev: Any = None,
    layer_idx: int = 0,
    free_vram_bytes_override: int | None = None,
    total_vram_bytes_override: int | None = None,
    avail_host_ram_bytes_override: int | None = None,
    unified_override: bool | None = None,
) -> tuple[bool, str]:
    """Return ``(eligible, reason)`` summary for logging block-FP async GPU prefetch state."""
    if not arch_has_blockfp(arch):
        return False, "no_blockfp"
    d = resolve_arch_device(arch, dev)
    gpu_b, cpu_b = estimate_layer_device_bytes(arch, layer_idx)
    return can_async_gpu_prefetch(
        d,
        layer_gpu_bytes=gpu_b,
        layer_cpu_bytes=cpu_b,
        free_vram_bytes_override=free_vram_bytes_override,
        total_vram_bytes_override=total_vram_bytes_override,
        avail_host_ram_bytes_override=avail_host_ram_bytes_override,
        unified_override=unified_override,
    )


def _record_module_stream(mod, stream: Any, *, record_hook: Callable[[Any, Any], None] | None = None) -> None:
    for t in _iter_module_tensors(mod):
        if t.is_cuda:
            t.record_stream(stream)
        elif record_hook is not None:
            record_hook(t, stream)


def _release_module_safely(arch, mod) -> None:
    if mod is None:
        return
    try:
        from fitq.budget.sens_fast import release_layer_mod

        release_layer_mod(arch, mod)
    except Exception:
        pass


@dataclass
class _PrefetchedLayer:
    layer_idx: int
    module: Any | None
    raw: dict | None
    done_event: Any | None
    oom_fallback: bool = False


class AsyncBlockFPPrefetcher:
    """Strictly 1-layer-ahead async GPU block-FP layer decode prefetcher on a dedicated CUDA stream."""

    def __init__(
        self,
        arch,
        *,
        dev: Any = None,
        thread_prefix: str = "fitq-bfp-decode",
        stream_factory: Callable[[Any], Any] | None = None,
        current_stream_fn: Callable[[Any], Any] | None = None,
        event_factory: Callable[[], Any] | None = None,
        stream_ctx_fn: Callable[[Any], Any] | None = None,
        record_stream_hook: Callable[[Any, Any], None] | None = None,
        free_vram_fn: Callable[[], int | None] | None = None,
        total_vram_fn: Callable[[], int | None] | None = None,
        avail_host_ram_fn: Callable[[], int | None] | None = None,
        unified_override: bool | None = None,
        allow_mock_device: bool = False,
        force_blockfp: bool = False,
    ):
        self.arch = arch
        self._dev = resolve_arch_device(arch, dev)
        self._thread_prefix = str(thread_prefix)
        self._allow_mock = bool(allow_mock_device)
        self._force_blockfp = bool(force_blockfp)
        self._stream_factory = stream_factory
        self._current_stream_fn = current_stream_fn
        self._event_factory = event_factory
        self._stream_ctx_fn = stream_ctx_fn
        self._record_stream_hook = record_stream_hook
        self._free_vram_fn = free_vram_fn
        self._total_vram_fn = total_vram_fn
        self._avail_host_ram_fn = avail_host_ram_fn
        self._unified_override = unified_override

        self._stream: Any | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._pending: tuple[int, Future[_PrefetchedLayer]] | None = None
        self._luts_warmed: bool = False
        self._last_gpu_bytes: int = 0
        self._last_cpu_bytes: int = 0
        self._closed: bool = False

        # Diagnostics
        self.hits: int = 0
        self.misses: int = 0
        self.oom_fallbacks: int = 0
        self.peak_inflight: int = 0
        self.skipped_reasons: dict[str, int] = {}

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    @property
    def pending_layer(self) -> int | None:
        return self._pending[0] if self._pending is not None else None

    @property
    def stream(self) -> Any | None:
        return self._stream

    def observe_built_module(self, mod) -> None:
        """Record actual GPU/CPU bytes from a built layer to calibrate subsequent VRAM/RAM guards."""
        gpu_b, cpu_b = measure_module_device_bytes(mod)
        if gpu_b > 0:
            self._last_gpu_bytes = gpu_b
        if cpu_b >= 0:
            self._last_cpu_bytes = cpu_b

    def _is_real_cuda(self) -> bool:
        return bool(self._dev is not None and self._dev.type == "cuda" and torch.cuda.is_available())

    def _ensure_stream_and_pool(self) -> Any:
        if self._stream is None:
            if self._stream_factory is not None:
                self._stream = self._stream_factory(self._dev)
            else:
                self._stream = torch.cuda.Stream(device=self._dev)
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=self._thread_prefix)
        return self._stream

    def _current_stream(self) -> Any:
        if self._current_stream_fn is not None:
            return self._current_stream_fn(self._dev)
        return torch.cuda.current_stream(self._dev)

    def _make_event(self) -> Any:
        if self._event_factory is not None:
            return self._event_factory()
        return torch.cuda.Event()

    def _stream_ctx(self, stream: Any):
        if self._stream_ctx_fn is not None:
            return self._stream_ctx_fn(stream)
        return torch.cuda.stream(stream)

    def _warm_luts_on_main_stream(self) -> Any | None:
        """Ensure GPU LUT caches are materialized on the main stream before decode_stream reads them."""
        if self._luts_warmed:
            return None
        self._luts_warmed = True
        if self._is_real_cuda() and self._dev is not None:
            from fitq.format.blockfp_gpu import get_luts

            get_luts(self._dev)
        ev = self._make_event()
        ev.record(self._current_stream())
        return ev

    def _check_guards(self, l: int) -> tuple[bool, str]:
        if self._closed:
            return False, "closed"
        if not self._force_blockfp and not arch_has_blockfp(self.arch):
            return False, "no_blockfp"
        gpu_b, cpu_b = estimate_layer_device_bytes(
            self.arch, l, last_gpu_bytes=self._last_gpu_bytes, last_cpu_bytes=self._last_cpu_bytes,
        )
        return can_async_gpu_prefetch(
            self._dev,
            layer_gpu_bytes=gpu_b,
            layer_cpu_bytes=cpu_b,
            free_vram_bytes_override=self._free_vram_fn() if self._free_vram_fn is not None else None,
            total_vram_bytes_override=self._total_vram_fn() if self._total_vram_fn is not None else None,
            avail_host_ram_bytes_override=self._avail_host_ram_fn() if self._avail_host_ram_fn is not None else None,
            unified_override=self._unified_override,
            allow_mock_device=self._allow_mock,
        )

    def _worker_build(self, l: int, stream: Any, ready_ev: Any | None) -> _PrefetchedLayer:
        if self._is_real_cuda() and self._dev is not None:
            torch.cuda.set_device(self._dev)
        raw = self.arch.read_layer(l, getattr(self.arch, "read_pool", None))
        mod = None
        try:
            with torch.no_grad():
                with self._stream_ctx(stream):
                    if ready_ev is not None:
                        stream.wait_event(ready_ev)
                    mod = self.arch.build_layer(l, raw)
                    done_ev = self._make_event()
                    done_ev.record(stream)
            return _PrefetchedLayer(layer_idx=l, module=mod, raw=None, done_event=done_ev, oom_fallback=False)
        except torch.cuda.OutOfMemoryError:
            _release_module_safely(self.arch, mod)
            mod = None
            try:
                if hasattr(stream, "synchronize"):
                    stream.synchronize()
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return _PrefetchedLayer(layer_idx=l, module=None, raw=raw, done_event=None, oom_fallback=True)
        except Exception:
            _release_module_safely(self.arch, mod)
            mod = None
            try:
                if hasattr(stream, "synchronize"):
                    stream.synchronize()
            except Exception:
                pass
            raise

    def submit(self, nxt: int | None) -> bool:
        """Queue at most 1 layer ``nxt`` for async GPU block-FP decode; returns False if skipped by guards."""
        if nxt is None or self._closed:
            return False
        nxt_i = int(nxt)
        if self._pending is not None:
            if self._pending[0] == nxt_i:
                return True
            self.discard_pending()
        ok, reason = self._check_guards(nxt_i)
        if not ok:
            self.skipped_reasons[reason] = self.skipped_reasons.get(reason, 0) + 1
            return False
        stream = self._ensure_stream_and_pool()
        ready_ev = self._warm_luts_on_main_stream()
        assert self._pool is not None
        fut = self._pool.submit(self._worker_build, nxt_i, stream, ready_ev)
        self._pending = (nxt_i, fut)
        self.peak_inflight = max(self.peak_inflight, 1)
        return True

    def take(self, l: int) -> tuple[Any | None, dict | None]:
        """Consume prefetched layer ``l`` if pending, synchronizing the main stream via CUDA Event.

        Returns ``(module, fallback_raw)``:
          - ``(module, None)`` on async hit (ready to use on the caller's current stream)
          - ``(None, raw)`` when background decode hit OOM and preserved ``raw`` for sync fallback
          - ``(None, None)`` on cache miss
        """
        l_i = int(l)
        if self._pending is None:
            self.misses += 1
            return None, None
        pend_l, fut = self._pending
        if pend_l != l_i:
            self.discard_pending()
            self.misses += 1
            return None, None
        self._pending = None
        res = fut.result()  # Propagates worker errors (e.g. BlockFPError) loudly.
        if res.oom_fallback or res.module is None:
            self.oom_fallbacks += 1
            return None, res.raw
        cur_stream = self._current_stream()
        if res.done_event is not None:
            cur_stream.wait_event(res.done_event)
        _record_module_stream(res.module, cur_stream, record_hook=self._record_stream_hook)
        self.observe_built_module(res.module)
        self.hits += 1
        return res.module, None

    def discard_pending(self) -> None:
        """Safely cancel or drain any pending prefetched layer, waiting on its event before releasing buffers."""
        if self._pending is None:
            return
        _pend_l, fut = self._pending
        self._pending = None
        if fut.cancel():
            return
        res = None
        try:
            res = fut.result()
        except Exception:
            res = None
        if res is not None:
            try:
                if res.done_event is not None and hasattr(res.done_event, "synchronize"):
                    res.done_event.synchronize()
            except Exception:
                pass
            _release_module_safely(self.arch, res.module)
            res.module = None
            res.raw = None
            res.done_event = None

    def close(self) -> None:
        """Release all pending buffers, shut down worker thread, and synchronize/release the decode stream."""
        self._closed = True
        try:
            self.discard_pending()
        finally:
            try:
                if self._pool is not None:
                    self._pool.shutdown(wait=True)
            finally:
                self._pool = None
                stream = self._stream
                self._stream = None
                if stream is not None:
                    try:
                        if hasattr(stream, "synchronize"):
                            stream.synchronize()
                    except Exception:
                        pass
