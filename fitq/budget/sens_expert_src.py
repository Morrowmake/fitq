# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""File-backed packed expert sources & chunked q-cache spill for ``auto_sensitivity`` (``FITQ_SENS_EXPERT_SOURCE``).

When enabled (``auto`` or ``force``), fused 3D routed-expert ``PackedBlockFP`` weights remain backed by
read-only ``np.memmap`` views of their checkpoint shard regions instead of anonymous NumPy copies,
parameter save/restore re-dequantizes from the packed source (gated per-layer by bit-exact ``equals()``),
and oversized stand-ins / q-cache spills operate in-place or in bounded row chunks.

Composes safely with S7 ``AsyncLayerBuildPrefetcher`` + ``fast_build_layer``: background layer builds attach
captured ``PackedBlockFP`` handles onto the returned module and never mutate main-thread active-layer state
until the main thread activates the module on ``prefetcher.build()`` return.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Any, Callable
import weakref

import numpy as np
import torch

from fitq.budget.sens_io import AutoSensitivityError, _fadvise_dontneed, _read_raw_tensor_slice
from fitq.convert.runner import same_device as _same_device
from fitq.format.blockfp_gpu import (
    DEFAULT_EXPERT_CHUNK,
    PackedBlockFP,
    _effective_expert_chunk,
    set_filebacked_block_source,
)

SENS_EXPERT_SOURCE_MODES = ("auto", "force", "off")
_PACKED_META_ATTR = "_fitq_sens_packed_meta"

_EXPERT_MODE: str = "off"
_EXPERT_PENDING: dict[str, Any] = {}   # {"mod": weakref(layer), "packed": {name: PackedBlockFP}, "dev": dev}
_EXPERT_SRC: dict[int, "_SourceSaved"] = {}
_EXPERT_STATS_LOCK = threading.Lock()
_EXPERT_STATS: dict[str, int] = {}


def _expert_stat(k: str) -> None:
    with _EXPERT_STATS_LOCK:
        _EXPERT_STATS[k] = _EXPERT_STATS.get(k, 0) + 1


def _expert_mode() -> str:
    """Return active ``FITQ_SENS_EXPERT_SOURCE`` mode (``off``, ``auto``, or ``force``)."""
    return _EXPERT_MODE


def _expert_stats_flush(tag: str) -> None:
    with _EXPERT_STATS_LOCK:
        if not _EXPERT_STATS:
            return
        items = sorted(_EXPERT_STATS.items())
        _EXPERT_STATS.clear()
    print(
        f"[fitq auto_sensitivity] sens-expert-src {tag}: " + ", ".join(f"{k}={v}" for k, v in items),
        file=sys.stderr,
        flush=True,
    )


def _sens_expert_source_mode() -> str:
    raw = os.environ.get("FITQ_SENS_EXPERT_SOURCE", "off").strip().lower()
    if raw not in SENS_EXPERT_SOURCE_MODES:
        raise AutoSensitivityError(
            f"FITQ_SENS_EXPERT_SOURCE={raw!r}: expected one of {SENS_EXPERT_SOURCE_MODES}"
        )
    return raw


def _expert_src_ok(src: Any) -> bool:
    if not isinstance(src, PackedBlockFP) or len(src.shape) != 3:
        return False
    if src.cat_parts is not None:
        return (
            (not src.transpose)
            and src.row_order is None
            and all(len(pp.shape) == 3 and pp.cat_parts is None for pp in src.cat_parts)
        )
    return True


def _dequant_expert_range(
    src: PackedBlockFP, e0: int, e1: int, dev: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize experts ``[e0, e1)`` of a packed 3D source identically to ``PackedBlockFP.dequant_to``."""
    E = int(src.shape[0])
    if src.cat_parts is not None:
        vals = []
        for part in src.cat_parts:
            ro_t = None if part.row_order is None else torch.from_numpy(part.row_order).to(device=dev, dtype=torch.long)
            vals.append(part._dequant_3d_slice(e0, e1, E, dev, dtype, ro_t))
        return torch.cat(vals, dim=-2)
    ro_t = None if src.row_order is None else torch.from_numpy(src.row_order).to(device=dev, dtype=torch.long)
    return src._dequant_3d_slice(e0, e1, E, dev, dtype, ro_t)


def _packed_backing_bytes(obj: Any) -> tuple[int, int]:
    """Return ``(anon_bytes, file_bytes)`` of one ``PackedBlockFP``'s data/scale storage."""
    if obj is None:
        return 0, 0
    if isinstance(obj, PackedBlockFP):
        if obj.cat_parts is not None:
            an = fi = 0
            for pp in obj.cat_parts:
                a2, f2 = _packed_backing_bytes(pp)
                an, fi = an + a2, fi + f2
            return an, fi

        def _one(x: Any) -> tuple[int, int]:
            if x is None:
                return 0, 0
            n = int(getattr(x, "nbytes", 0) or 0)
            return (0, n) if isinstance(x, np.memmap) else (n, 0)

        an = fi = 0
        for storage in (obj.data, obj.scale):
            if isinstance(storage, (list, tuple)):
                for x in storage:
                    a2, f2 = _one(x)
                    an, fi = an + a2, fi + f2
            else:
                a2, f2 = _one(storage)
                an, fi = an + a2, fi + f2
        return an, fi
    if isinstance(obj, (list, tuple)):
        an = fi = 0
        for x in obj:
            a2, f2 = _packed_backing_bytes(x)
            an, fi = an + a2, fi + f2
        return an, fi
    return 0, 0


def _rssanon_line(l: int, packed: dict) -> None:
    """Log per-layer ``/proc/self/status`` RssAnon/RssFile and captured packed-source backing inventory."""
    try:
        an = fi = n = 0
        for v in packed.values():
            a2, f2 = _packed_backing_bytes(v)
            an, fi = an + a2, fi + f2
            n += 1
        rss_anon = rss_file = -1
        if os.path.isfile("/proc/self/status"):
            with open("/proc/self/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("RssAnon:"):
                        rss_anon = int(line.split()[1])
                    elif line.startswith("RssFile:"):
                        rss_file = int(line.split()[1])
        print(
            f"[fitq auto_sensitivity] sens-expert-src: layer={l} rssanon_kib={rss_anon} rssfile_kib={rss_file} "
            f"src_tensors={n} src_anon_bytes={an} src_file_bytes={fi}",
            file=sys.stderr,
            flush=True,
        )
    except Exception:
        pass


class _SourceSaved:
    """Saved original of a fused expert parameter, re-dequantized from its packed source on demand (no copy)."""

    def __init__(self, src: PackedBlockFP, ref: torch.Tensor):
        self.src = src
        self.shape = tuple(ref.shape)
        self.dtype = ref.dtype
        self.device = ref.device
        self.chunk = _effective_expert_chunk(DEFAULT_EXPERT_CHUNK, int(ref.shape[1]), int(ref.shape[2]))

    def __getitem__(self, e: int) -> torch.Tensor:
        ei = int(e)
        return _dequant_expert_range(self.src, ei, ei + 1, self.device, self.dtype)[0]

    def restore_into(self, dst: torch.Tensor) -> None:
        _expert_stat("restore")
        for e0 in range(0, self.shape[0], self.chunk):
            e1 = min(self.shape[0], e0 + self.chunk)
            dst[e0:e1].copy_(_dequant_expert_range(self.src, e0, e1, dst.device, dst.dtype))

    def equals(self, t: torch.Tensor) -> bool:
        for e0 in range(0, self.shape[0], self.chunk):
            e1 = min(self.shape[0], e0 + self.chunk)
            if not torch.equal(t[e0:e1], _dequant_expert_range(self.src, e0, e1, t.device, t.dtype)):
                return False
        return True


def _expert_pending_set(mod: torch.nn.Module | None, packed: dict, dev: torch.device) -> None:
    """Track the active layer and its packed expert sources (weakref so ``del layer_mod`` frees GPU weights)."""
    _expert_stats_flush("layer done")
    _EXPERT_SRC.clear()
    _EXPERT_PENDING.clear()
    if _EXPERT_MODE != "off" and mod is not None and packed:
        _EXPERT_PENDING.update(mod=weakref.ref(mod), packed=packed, dev=dev)


def _expert_register_pending() -> None:
    if not _EXPERT_PENDING:
        return
    mod = _EXPERT_PENDING["mod"]()
    packed, dev = _EXPERT_PENDING["packed"], _EXPERT_PENDING["dev"]
    _EXPERT_PENDING.clear()
    if mod is None:
        return
    params = dict(mod.named_parameters())
    for name, src in packed.items():
        p = params.get(name)
        if p is None or p.ndim != 3 or tuple(p.shape) != tuple(src.shape) or not _expert_src_ok(src):
            continue
        if not _same_device(p.device, dev):
            continue
        h = _SourceSaved(src, p.data)
        if not h.equals(p.data):
            print(
                f"[fitq auto_sensitivity] sens-expert-src: {name} does not re-dequantize bit-exactly; original path kept",
                file=sys.stderr,
                flush=True,
            )
            continue
        _EXPERT_SRC[int(p.data_ptr())] = h
        _expert_stat("registered")


def _expert_saved_for_tensor(t: torch.Tensor) -> _SourceSaved | None:
    if _EXPERT_MODE == "off" or t.ndim != 3:
        return None
    _expert_register_pending()
    h = _EXPERT_SRC.get(int(t.data_ptr()))
    if h is not None and h.shape == tuple(t.shape) and h.dtype == t.dtype and _same_device(h.device, t.device):
        return h
    return None


def _activate_built_layer(mod: Any, dev: torch.device) -> None:
    """Main-thread activation of a module returned by ``prefetcher.build()`` (safe with async prefetch)."""
    if _EXPERT_MODE == "off" or mod is None:
        return
    meta = getattr(mod, _PACKED_META_ATTR, None)
    if meta is not None:
        try:
            delattr(mod, _PACKED_META_ATTR)
        except Exception:
            pass
        l_idx, packed = meta
        _expert_pending_set(mod, packed, dev)
        _rssanon_line(int(l_idx), packed)
    else:
        _expert_pending_set(None, {}, dev)


def clear_module_packed_meta(mod: Any) -> None:
    """Drop any attached packed-source memmaps on a discarded/released layer module immediately."""
    if mod is not None and hasattr(mod, _PACKED_META_ATTR):
        try:
            delattr(mod, _PACKED_META_ATTR)
        except Exception:
            pass


def start_expert_source_session(
    arch: Any, dev: torch.device
) -> tuple[str, Callable[[Any], None] | None, Callable[[], None]]:
    """Configure file-backed packed expert sources for one ``run_auto_sensitivity`` call.

    Returns ``(mode, on_build_cb, cleanup_fn)``. Always call ``cleanup_fn()`` in ``finally:`` so global
    ``blockfp_gpu`` toggles, ``arch.build_layer``, and memmap handles are restored deterministically.
    """
    global _EXPERT_MODE
    mode = _sens_expert_source_mode()
    _EXPERT_MODE = mode
    _expert_pending_set(None, {}, dev)
    if mode == "off" or not (hasattr(arch, "build_layer") and hasattr(arch, "read_layer")):
        def _noop() -> None:
            global _EXPERT_MODE
            _EXPERT_MODE = "off"
            _EXPERT_SRC.clear()
            _EXPERT_PENDING.clear()

        return mode, None, _noop

    prev_fb = set_filebacked_block_source(
        True,
        on_result=lambda ok: _expert_stat("src_filebacked" if ok else "src_kept_anon"),
    )
    had_inst_build = "build_layer" in getattr(arch, "__dict__", {})
    orig_build_layer = arch.build_layer

    def _build_layer_tap(l: int, raw: dict | None = None):
        raw_use = arch.read_layer(l, getattr(arch, "read_pool", None)) if raw is None else raw
        packed = {k: v for k, v in raw_use.items() if isinstance(v, PackedBlockFP) and len(v.shape) == 3}
        mod = orig_build_layer(l, raw_use)
        setattr(mod, _PACKED_META_ATTR, (int(l), packed))
        return mod

    arch.build_layer = _build_layer_tap
    print(f"[fitq auto_sensitivity] sens-expert-src: mode {mode}", file=sys.stderr, flush=True)

    def _on_build(mod: Any) -> None:
        _activate_built_layer(mod, dev)

    def _cleanup() -> None:
        global _EXPERT_MODE
        try:
            if had_inst_build:
                arch.build_layer = orig_build_layer
            elif "build_layer" in getattr(arch, "__dict__", {}):
                delattr(arch, "build_layer")
        except Exception:
            pass
        set_filebacked_block_source(*prev_fb)
        _expert_stats_flush("last layer")
        _EXPERT_SRC.clear()
        _EXPERT_PENDING.clear()
        _EXPERT_MODE = "off"

    return mode, _on_build, _cleanup


def _qcache_put(q_cache: Any, key: int, t: torch.Tensor) -> None:
    """``q_cache.put(first_wins=True)`` using chunked disk spill for oversized registered expert tensors."""
    if _expert_saved_for_tensor(t) is not None and (_EXPERT_MODE == "force" or not q_cache.can_fit_in_mem_or_vram(t)):
        _expert_stat("qcache_spill_chunked")
        _qcache_spill_chunked(q_cache, key, t)
        return
    q_cache.put(key, t, first_wins=True)


def _qcache_spill_chunked(q_cache: Any, key: int, t: torch.Tensor, chunk_bytes: int = 1 << 30) -> None:
    if key in q_cache._vram or key in q_cache._mem or key in q_cache._disk:
        return  # first_wins
    q_cache.spill_dir.mkdir(parents=True, exist_ok=True)
    fp = q_cache.spill_dir / f"{q_cache._prefix}{q_cache._seq:03d}.bin"
    q_cache._seq += 1
    n0 = int(t.shape[0])
    row_b = int(t[0].numel()) * int(t.element_size())
    step = max(1, int(chunk_bytes) // max(1, row_b))
    fd = os.open(fp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        for r0 in range(0, n0, step):
            c = t[r0 : min(n0, r0 + step)].detach().to("cpu", copy=True).contiguous()
            with memoryview(c.view(torch.uint8).numpy()).cast("B") as mv:
                off = 0
                while off < len(mv):
                    off += os.write(fd, mv[off:])
            del c
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)
    q_cache._disk[key] = (fp, tuple(t.shape), t.dtype, row_b)
    q_cache._disk_bytes += n0 * row_b
    q_cache._record_peak()


def _qcache_copy_into(q_cache: Any, key: int, dst: torch.Tensor, chunk_bytes: int = 1 << 30) -> bool:
    """Copy a q-cache entry into ``dst`` without materializing a full disk entry on host; False if absent."""
    if key in q_cache._vram or key in q_cache._mem:
        dst.copy_(q_cache.get(key, dst.device))
        return True
    meta = q_cache._disk.get(key)
    if meta is None:
        return False
    n0, row_b = int(meta[1][0]), int(meta[3])
    step = max(1, int(chunk_bytes) // max(1, row_b))
    for r0 in range(0, n0, step):
        r1 = min(n0, r0 + step)
        dst[r0:r1].copy_(_read_raw_tensor_slice(meta, r0, r1, drop_cache=True))
    return True
