# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""0-bit exact GPU-cast layer staging, VRAM-gated async layer build prefetching, and async clean-cache I/O for ``auto_sensitivity``."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import torch

from fitq.convert.runner import free_vram_bytes as _free_vram_bytes


def release_layer_mod(arch, layer_mod) -> None:
    """Break bound-method reference cycles on routed experts so ``del layer_mod`` releases VRAM immediately."""
    if layer_mod is None:
        return
    if hasattr(layer_mod, "_fitq_sens_packed_meta"):
        try:
            delattr(layer_mod, "_fitq_sens_packed_meta")
        except Exception:
            pass
    if not hasattr(arch, "experts"):
        return
    try:
        ex = arch.experts(layer_mod)
    except Exception:
        return
    if ex is not None and "forward" in getattr(ex, "__dict__", ()):
        del ex.__dict__["forward"]


def fast_build_layer(arch, l: int, raw: dict | None, dev: torch.device):
    """Build layer ``l`` widening CPU narrow-float tensors (BF16/FP16) on GPU HBM instead of CPU RAM (0-bit exact).

    Transfers half the PCIe bytes (e.g. 1.5 GiB BF16 instead of 3.0 GiB FP32) and casts on GPU HBM in ~1 ms
    when ``arch.dtype == torch.float32`` and sufficient VRAM headroom is available; falls back cleanly to
    ``arch.build_layer(l, raw)`` on CPU, tight VRAM, or offloaded experts.
    """
    if raw is None:
        raw = arch.read_layer(l, getattr(arch, "read_pool", None))
    if (
        dev.type != "cuda"
        or not torch.cuda.is_available()
        or getattr(arch, "dtype", None) != torch.float32
        or getattr(arch, "offload_experts", "auto") == "always"
    ):
        return arch.build_layer(l, raw)

    # Respect arch's expert-offload decision so tight consumer GPUs never over-stage onto VRAM.
    offload_names: set[str] = set()
    if hasattr(arch, "_plan_layer_offload"):
        try:
            offload_names, _ = arch._plan_layer_offload(raw, f"layer {l}")
        except Exception:
            offload_names = set()

    # Estimate exact FP32 bytes we would stage onto GPU; only stage when >= 3 GiB VRAM headroom remains.
    stage_bytes = 0
    for k, v in raw.items():
        if k in offload_names:
            continue
        if torch.is_tensor(v) and v.device.type == "cpu" and v.is_floating_point() and v.element_size() < 4:
            stage_bytes += int(v.numel()) * 4
    if stage_bytes <= 0:
        return arch.build_layer(l, raw)

    try:
        free_b = _free_vram_bytes(dev)
    except Exception:
        free_b = 0
    # Need room for FP32 destination + transient BF16 staging buffer (at most 1.5x of largest single tensor).
    if free_b < stage_bytes + (3 << 30):
        return arch.build_layer(l, raw)

    raw_staged: dict[str, Any] = {}
    for k, v in raw.items():
        if (
            k not in offload_names
            and torch.is_tensor(v)
            and v.device.type == "cpu"
            and v.is_floating_point()
            and v.element_size() < 4
        ):
            # Exact lossless widening (BF16/FP16 -> FP32) performed on GPU HBM after half-size H2D copy.
            tmp = v.to(device=dev, non_blocking=True)
            raw_staged[k] = tmp.to(torch.float32)
            del tmp
        else:
            raw_staged[k] = v
    return arch.build_layer(l, raw_staged)


class AsyncLayerBuildPrefetcher:
    """VRAM-gated 1-layer-ahead GPU ``build_layer`` prefetcher wrapping ``LayerPrefetcher``.

    When running non-looped on CUDA with >= ``min_free_gib`` headroom, overlaps the next layer's
    safetensors read + half-size H2D + GPU BF16->FP32 cast on a dedicated copy stream behind current-layer compute.
    Automatically degrades to synchronous ``fast_build_layer`` / ``LayerPrefetcher`` on CPU, looped models, or tight VRAM.
    """

    def __init__(
        self,
        base,
        arch,
        dev: torch.device,
        *,
        is_looped: bool = False,
        min_free_gib: float = 12.0,
        on_build: Callable[[Any], None] | None = None,
    ):
        self._base = base
        self.arch = arch
        self._dev = dev
        self._on_build = on_build
        self._min_free_bytes = int(min_free_gib * (1 << 30))
        self._async_ok = bool(
            not is_looped
            and dev.type == "cuda"
            and torch.cuda.is_available()
            and hasattr(arch, "read_layer")
            and getattr(arch, "offload_experts", "auto") != "always"
        )
        self._stream = torch.cuda.Stream(device=dev) if self._async_ok else None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sens-build-pref") if self._async_ok else None
        self._pending: tuple[int, Any] | None = None

    def _can_prefetch_build(self) -> bool:
        if not self._async_ok or self._pool is None or self._stream is None:
            return False
        try:
            return _free_vram_bytes(self._dev) >= self._min_free_bytes
        except Exception:
            return False

    def _build_on_stream(self, l: int):
        torch.cuda.set_device(self._dev)
        assert self._stream is not None
        with torch.cuda.stream(self._stream):
            raw = self.arch.read_layer(l, getattr(self.arch, "read_pool", None))
            mod = fast_build_layer(self.arch, l, raw, self._dev)
            del raw
            ev = torch.cuda.Event()
            ev.record(self._stream)
        return mod, ev

    def _drop_pending(self) -> None:
        if self._pending is None:
            return
        _l, fut = self._pending
        self._pending = None
        try:
            mod, _ev = fut.result()
            release_layer_mod(self.arch, mod)
            del mod
        except Exception:
            pass

    def build(self, l: int, next_l: int | None = None):
        if self._pending is not None and self._pending[0] == l:
            _l, fut = self._pending
            self._pending = None
            mod, ev = fut.result()
            cur_s = torch.cuda.current_stream(self._dev)
            cur_s.wait_event(ev)
            for p in mod.parameters():
                if p.is_cuda:
                    p.record_stream(cur_s)
            for b in mod.buffers():
                if b.is_cuda:
                    b.record_stream(cur_s)
        else:
            self._drop_pending()
            if self._async_ok and getattr(self.arch, "dtype", None) == torch.float32:
                fut_raw = getattr(self._base, "_fut", {}).pop(l, None)
                raw = fut_raw.result() if fut_raw is not None else self.arch.read_layer(l, getattr(self.arch, "read_pool", None))
                mod = fast_build_layer(self.arch, l, raw, self._dev)
                del raw
            else:
                mod = self._base.build(l, None if self._async_ok else next_l)
        if self._on_build is not None:
            self._on_build(mod)
        if next_l is not None and self._async_ok:
            if self._can_prefetch_build():
                assert self._pool is not None
                self._pending = (int(next_l), self._pool.submit(self._build_on_stream, int(next_l)))
            else:
                self._base.prefetch(next_l)
        return mod

    def clear_cache(self) -> None:
        self._drop_pending()
        self._base.clear_cache()

    def close(self) -> None:
        try:
            self._drop_pending()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
                self._pool = None
            self._base.close()


class AsyncCleanWriter:
    """Bounded background writer for clean-pass activation cache files (caps extra RAM at ``max_in_flight`` slots)."""

    def __init__(self, write_fn: Callable[[str, torch.Tensor], dict[str, Any]], *, max_workers: int = 2, max_in_flight: int = 2):
        self._write_fn = write_fn
        self._max_in_flight = max(1, int(max_in_flight))
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="sens-clean-wr")
        self._q: deque[tuple[str, Any]] = deque()

    def submit(self, key: str, filename: str, t_cpu: torch.Tensor, target_dict: dict[str, dict[str, Any]]) -> None:
        self._drain_to(self._max_in_flight - 1, target_dict)
        self._q.append((key, self._pool.submit(self._write_fn, filename, t_cpu)))

    def _drain_to(self, keep: int, target_dict: dict[str, dict[str, Any]]) -> None:
        while len(self._q) > keep:
            k, fut = self._q.popleft()
            target_dict[k] = fut.result()

    def drain(self, target_dict: dict[str, dict[str, Any]]) -> None:
        self._drain_to(0, target_dict)

    def close(self) -> None:
        for _k, fut in self._q:
            fut.cancel()
        self._q.clear()
        self._pool.shutdown(wait=True, cancel_futures=True)
