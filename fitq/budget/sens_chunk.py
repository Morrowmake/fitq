# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Chunk sizing, CPU-staged ``G_cur`` policy, and atomic mid-shard crash-resume checkpoints for Fisher sensitivity."""
from __future__ import annotations

import errno
import hashlib
import io
import math
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import time
from typing import Any

import numpy as np
import torch

from fitq.convert.runtime.atomic import fadvise_dontneed_enabled as _fadvise_dontneed_enabled

CHUNK_CKPT_SCHEMA = "fitq-fisher-chunk-ckpt/1"

_HIGH_VRAM_DISCRETE_BYTES = 76 << 30  # 80 GB discrete GPUs with ECC report ~79.3 GiB
_HIGH_VRAM_GCUR_GPU_CAP_BYTES = 12 << 30
_DEFAULT_ACT_SPILL_SLICE_BYTES = 256 << 20
_UNIFIED_TIGHT_RAM_BYTES = 140 << 30
_AUTO_SPILL_MIN_CHUNK_REDUCTION = 4
_AUTO_SPILL_MIN_IO_SAVINGS_RATIO = 4


_IO_CHUNK_BYTES = 256 * 1024
_ENOMEM_MAX_RETRIES = 40
_ENOMEM_BACKOFF_STEP_S = 0.05
_ENOMEM_BACKOFF_MAX_S = 2.0
_O_BINARY = getattr(os, "O_BINARY", 0)


def _fadvise_dontneed_fd(fd: int, *, sync: bool = False) -> None:
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    try:
        if sync:
            if hasattr(os, "fdatasync"):
                os.fdatasync(fd)
            else:
                os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def _fadvise_dontneed_fh(fh: Any, *, sync: bool = False) -> None:
    if not hasattr(fh, "fileno"):
        return
    try:
        fd = fh.fileno()
    except (OSError, AttributeError, io.UnsupportedOperation):
        return
    _fadvise_dontneed_fd(fd, sync=sync)


def _tell_or_none(fh: Any) -> int | None:
    if not hasattr(fh, "tell"):
        return None
    try:
        return int(fh.tell())
    except (io.UnsupportedOperation, AttributeError):
        return None
    except OSError as e:
        if e.errno in (errno.ESPIPE, errno.EINVAL):
            return None
        raise


def _flush_fh_with_retry(fh: Any, *, retries: int = 0) -> int:
    if not hasattr(fh, "flush"):
        return retries
    while True:
        try:
            fh.flush()
            return retries
        except OSError as e:
            if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                retries += 1
                _fadvise_dontneed_fh(fh, sync=True)
                time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                continue
            raise


def _retry_prepare_fh(fh: Any, pos: int | None, *, flush: bool = False, retries: int = 0) -> int:
    if flush:
        retries = _flush_fh_with_retry(fh, retries=retries)
    _fadvise_dontneed_fh(fh, sync=flush)
    if pos is not None:
        if not hasattr(fh, "seek"):
            raise OSError(errno.ESPIPE, "cannot restore stream position after ENOMEM")
        fh.seek(pos)
    return retries


def _write_all_chunked(fh, mv: memoryview) -> None:
    """Write ``mv`` in bounded <=256 KiB chunks with transient ENOMEM retry and flushed tail safety."""
    mv_b = mv.cast("B")
    base_pos = _tell_or_none(fh)
    total = 0
    n = len(mv_b)
    retries = 0
    while total < n:
        end = min(n, total + _IO_CHUNK_BYTES)
        try:
            got = fh.write(mv_b[total:end])
            if not got:
                raise OSError(errno.EIO, "short write")
            total += int(got)
            retries = 0
        except OSError as e:
            if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                retries += 1
                pos = None if base_pos is None else base_pos + total
                retries = _retry_prepare_fh(fh, pos, flush=True, retries=retries)
                time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                continue
            raise
    _flush_fh_with_retry(fh)


def _readinto_full(fh, mv: memoryview) -> int:
    """Read into ``mv`` in bounded <=256 KiB chunks with transient ENOMEM retry; returns exact bytes read."""
    mv_b = mv.cast("B")
    base_pos = _tell_or_none(fh)
    total = 0
    n = len(mv_b)
    retries = 0
    while total < n:
        end = min(n, total + _IO_CHUNK_BYTES)
        try:
            got = fh.readinto(mv_b[total:end])
            if not got:
                break
            total += int(got)
            retries = 0
        except OSError as e:
            if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                retries += 1
                pos = None if base_pos is None else base_pos + total
                retries = _retry_prepare_fh(fh, pos, flush=False, retries=retries)
                time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                continue
            raise
    return total


class DiskActSpill:
    """Raw binary NVMe spill for per-application forward activations (0-bit exact, bounded row-slice streaming)."""

    def __init__(self, spill_dir: Path, *, slice_bytes: int = _DEFAULT_ACT_SPILL_SLICE_BYTES):
        self.dir = Path(spill_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._slice_bytes = max(1, int(slice_bytes))
        self._meta: dict[int, tuple[Path, tuple[int, ...], torch.dtype]] = {}

    def _slice_rows(self, shape: tuple[int, ...], elem_size: int) -> tuple[int, int]:
        row_elems = math.prod(int(s) for s in shape[1:]) if len(shape) > 1 else 1
        row_bytes = max(1, row_elems * max(1, int(elem_size)))
        slice_rows = max(1, self._slice_bytes // row_bytes)
        return row_bytes, slice_rows

    def put(self, app_idx: int, t: torch.Tensor) -> None:
        p = self.dir / f"app_{int(app_idx):04d}.bin"
        shape = tuple(int(s) for s in t.shape)
        dt = t.dtype
        n_elems = int(t.numel())
        try:
            with open(p, "wb") as fh:
                if n_elems == 0:
                    pass
                elif t.ndim == 0:
                    chunk = t.detach().to("cpu").contiguous()
                    raw = chunk.reshape(-1).view(torch.uint8).numpy()
                    _write_all_chunked(fh, memoryview(raw))
                    del chunk, raw
                else:
                    n_rows = int(shape[0])
                    _row_bytes, slice_rows = self._slice_rows(shape, int(t.element_size()))
                    for r0 in range(0, n_rows, slice_rows):
                        r1 = min(n_rows, r0 + slice_rows)
                        sl = t[r0:r1].detach()
                        chunk = sl if (sl.device.type == "cpu" and sl.is_contiguous()) else sl.to("cpu").contiguous()
                        raw = chunk.reshape(-1).view(torch.uint8).numpy()
                        _write_all_chunked(fh, memoryview(raw))
                        del sl, chunk, raw
                _flush_fh_with_retry(fh)
                if _fadvise_dontneed_enabled():
                    _fadvise_dontneed_fh(fh, sync=True)
        except Exception:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._meta[int(app_idx)] = (p, shape, dt)

    def pop(self, app_idx: int, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        p, shape, saved_dt = self._meta.pop(int(app_idx))
        dev = torch.device(dev)
        n_elems = math.prod(shape) if shape else 1
        elem_size = int(torch.empty((), dtype=saved_dt).element_size())
        try:
            if n_elems == 0:
                return torch.empty(shape, dtype=dtype, device=dev)
            if not shape:
                buf_u8 = torch.empty(elem_size, dtype=torch.uint8, device="cpu")
                with open(p, "rb") as fh:
                    n_read = _readinto_full(fh, memoryview(buf_u8.numpy()))
                if n_read != elem_size:
                    raise EOFError(
                        f"truncated activation spill {p}: expected {elem_size} bytes, got {n_read}"
                    )
                t = buf_u8.view(saved_dt).reshape(shape)
                return t.to(dev, dtype)

            n_rows = int(shape[0])
            row_bytes, slice_rows = self._slice_rows(shape, elem_size)

            if dev.type == "cpu" and dtype == saved_dt:
                out = torch.empty(shape, dtype=dtype, device=dev)
                out_u8 = out.reshape(-1).view(torch.uint8).numpy()
                with open(p, "rb") as fh:
                    for r0 in range(0, n_rows, slice_rows):
                        r1 = min(n_rows, r0 + slice_rows)
                        b0, b1 = r0 * row_bytes, r1 * row_bytes
                        n_read = _readinto_full(fh, memoryview(out_u8[b0:b1]))
                        if n_read != (b1 - b0):
                            raise EOFError(
                                f"truncated activation spill {p}: expected {b1 - b0} bytes for rows {r0}:{r1}, got {n_read}"
                            )
                return out

            out = torch.empty(shape, dtype=dtype, device=dev)
            buf_rows = min(n_rows, slice_rows)
            stage_u8 = torch.empty(buf_rows * row_bytes, dtype=torch.uint8, device="cpu")
            stage_np = stage_u8.numpy()
            with open(p, "rb") as fh:
                for r0 in range(0, n_rows, slice_rows):
                    r1 = min(n_rows, r0 + slice_rows)
                    rc = r1 - r0
                    need_b = rc * row_bytes
                    n_read = _readinto_full(fh, memoryview(stage_np[:need_b]))
                    if n_read != need_b:
                        raise EOFError(
                            f"truncated activation spill {p}: expected {need_b} bytes for rows {r0}:{r1}, got {n_read}"
                        )
                    chunk_t = stage_u8[:need_b].view(saved_dt).reshape((rc, *shape[1:]))
                    if dtype == saved_dt:
                        out[r0:r1].copy_(chunk_t, non_blocking=False)
                    else:
                        out[r0:r1].copy_(chunk_t.to(dtype), non_blocking=False)
            del stage_u8, stage_np
            return out
        finally:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def cleanup(self) -> None:
        self._meta.clear()
        shutil.rmtree(self.dir, ignore_errors=True)


def _pread_full(fd: int, mv: memoryview, offset: int, path: Path) -> None:
    mv_b = mv.cast("B")
    total, n, has_preadv = 0, len(mv_b), hasattr(os, "preadv")
    retries = 0
    while total < n:
        end = min(n, total + _IO_CHUNK_BYTES)
        try:
            if has_preadv:
                got = os.preadv(fd, [mv_b[total:end]], offset + total)
            else:
                chunk = os.pread(fd, end - total, offset + total)
                got = len(chunk)
                if got > 0:
                    mv_b[total : total + got] = chunk
            if got <= 0:
                raise EOFError(f"truncated history spill {path}: expected {n} bytes at {offset}, got {total}")
            total += int(got)
            retries = 0
        except OSError as e:
            if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                retries += 1
                _fadvise_dontneed_fd(fd, sync=False)
                time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                continue
            raise


def _pwrite_full(fd: int, mv: memoryview, offset: int) -> None:
    mv_b = mv.cast("B")
    total, n, has_pwritev = 0, len(mv_b), hasattr(os, "pwritev")
    retries = 0
    while total < n:
        end = min(n, total + _IO_CHUNK_BYTES)
        try:
            wrote = (
                os.pwritev(fd, [mv_b[total:end]], offset + total)
                if has_pwritev
                else os.pwrite(fd, mv_b[total:end], offset + total)
            )
            if wrote <= 0:
                raise OSError(errno.EIO, f"short pwrite to history spill fd at {offset + total}")
            total += int(wrote)
            retries = 0
        except OSError as e:
            if e.errno == errno.ENOMEM and retries < _ENOMEM_MAX_RETRIES:
                retries += 1
                _fadvise_dontneed_fd(fd, sync=True)
                time.sleep(min(_ENOMEM_BACKOFF_MAX_S, _ENOMEM_BACKOFF_STEP_S * retries))
                continue
            raise


def _discover_history_entry_refs(arch: Any, n_apps: int) -> tuple[dict[int, int], dict[int, int]]:
    """Return ``(entry_min_app, entry_ref_count)`` across applications ``0..n_apps-1``."""
    min_app: dict[int, int] = {}
    ref_cnt: dict[int, int] = {}
    for a in range(int(n_apps)):
        seen: set[int] = set()
        for js in arch.history_refs(a).values():
            for entry in js:
                ei = int(entry)
                if ei not in min_app or a < min_app[ei]:
                    min_app[ei] = a
                seen.add(ei)
        for ei in seen:
            ref_cnt[ei] = ref_cnt.get(ei, 0) + 1
    return min_app, ref_cnt


class DiskHistorySpill:
    """Whole-entry disk spill for compact-history / looped activations (0-bit exact, ~0 host RAM).

    Writes each referenced history entry ``(Bc, Sc, saved_w)`` sequentially, defers
    ``POSIX_FADV_DONTNEED`` eviction by 1 entry (keeping the previous entry, small ``< 512 MiB``
    entries, and multi-consumer cycle-start entries warm in OS page cache), and unlinks each
    entry immediately after its last backward consumer finishes.
    """

    def __init__(
        self,
        spill_dir: Path,
        arch: Any,
        n_apps: int,
        saved_w: int,
        *,
        slice_bytes: int = _DEFAULT_ACT_SPILL_SLICE_BYTES,
        evict_threshold_bytes: int = 512 << 20,
    ) -> None:
        self.dir = Path(spill_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._saved_w = int(saved_w)
        self._slice_bytes = max(1, int(slice_bytes))
        self._evict_threshold_bytes = max(1, int(evict_threshold_bytes))
        self._entry_min_app, self._entry_ref_count = _discover_history_entry_refs(arch, n_apps)
        self._meta: dict[int, tuple[Path, int, int, torch.dtype, int]] = {}
        self._write_fds: dict[int, int] = {}
        self._pending_evict_paths: list[Path] = []

    def _close_write_fds(self) -> None:
        for fd in list(self._write_fds.values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._write_fds.clear()

    def _evict_pending(self) -> None:
        if _fadvise_dontneed_enabled():
            for p in self._pending_evict_paths:
                try:
                    fd = os.open(p, os.O_RDONLY | _O_BINARY)
                except OSError:
                    continue
                try:
                    _fadvise_dontneed_fd(fd, sync=True)
                finally:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        self._pending_evict_paths.clear()

    def reset_chunk(self) -> None:
        self._close_write_fds()
        self._pending_evict_paths.clear()
        for p, *_ in list(self._meta.values()):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        self._meta.clear()

    def begin_entry(self, entry_idx: int, Bc: int, Sc: int, dtype: torch.dtype) -> None:
        ei = int(entry_idx)
        if ei not in self._entry_min_app:
            return
        elem_size = int(torch.empty((), dtype=dtype).element_size())
        p = self.dir / f"hist_{ei:04d}.bin"
        total_b = int(Bc) * int(Sc) * self._saved_w * elem_size
        fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_TRUNC | _O_BINARY, 0o600)
        try:
            if total_b > 0:
                os.ftruncate(fd, total_b)
        except Exception:
            os.close(fd)
            p.unlink(missing_ok=True)
            raise
        self._write_fds[ei] = fd
        self._meta[ei] = (p, int(Bc), int(Sc), dtype, elem_size)

    def write_rows(self, entry_idx: int, r0: int, r1: int, t: torch.Tensor) -> None:
        ei = int(entry_idx)
        fd = self._write_fds.get(ei)
        if fd is None:
            return
        n_rows = int(r1) - int(r0)
        if n_rows <= 0:
            return
        _p, _Bc, Sc, saved_dt, elem_size = self._meta[ei]
        row_bytes = Sc * self._saved_w * elem_size
        slice_rows = max(1, self._slice_bytes // max(1, row_bytes))
        for s0 in range(0, n_rows, slice_rows):
            s1 = min(n_rows, s0 + slice_rows)
            sl = t[s0:s1].detach()
            chunk = sl if (sl.device.type == "cpu" and sl.dtype == saved_dt and sl.is_contiguous()) else sl.to("cpu", dtype=saved_dt).contiguous()
            _pwrite_full(fd, memoryview(chunk.reshape(-1).view(torch.uint8).numpy()), (int(r0) + s0) * row_bytes)
            del sl, chunk

    def finish_entry(self, entry_idx: int) -> None:
        ei = int(entry_idx)
        self._evict_pending()
        fd = self._write_fds.pop(ei, None)
        if fd is None:
            return
        meta = self._meta.get(ei)
        if meta is not None:
            p, Bc, Sc, _dt, elem_size = meta
            if (Bc * Sc * self._saved_w * elem_size) >= self._evict_threshold_bytes and self._entry_ref_count.get(ei, 1) <= 1:
                self._pending_evict_paths.append(p)
        try:
            os.close(fd)
        except OSError:
            pass

    def read_rows(self, entry_idx: int, r0: int, r1: int, s_end: int, dtype: torch.dtype) -> torch.Tensor:
        ei, rc = int(entry_idx), int(r1) - int(r0)
        p, _Bc, Sc, saved_dt, elem_size = self._meta[ei]
        row_stride_b = Sc * self._saved_w * elem_size
        out = torch.empty((rc, int(s_end), self._saved_w), dtype=saved_dt, device="cpu")
        out_u8 = out.reshape(-1).view(torch.uint8).numpy()
        fd = os.open(p, os.O_RDONLY | _O_BINARY)
        try:
            if int(s_end) == Sc:
                _pread_full(fd, memoryview(out_u8), int(r0) * row_stride_b, p)
            else:
                seq_b = int(s_end) * self._saved_w * elem_size
                for k in range(rc):
                    _pread_full(fd, memoryview(out_u8[k * seq_b : (k + 1) * seq_b]), (int(r0) + k) * row_stride_b, p)
        finally:
            os.close(fd)
        return out if out.dtype == dtype else out.to(dtype)

    def release_unused_after_bwd(self, app_idx: int) -> None:
        """Unlink any entry whose minimum referencing application is >= ``app_idx`` (backward walks A-1..0)."""
        ai = int(app_idx)
        for ei in list(self._meta.keys()):
            min_a = self._entry_min_app.get(ei)
            if min_a is not None and min_a >= ai:
                p, *_ = self._meta.pop(ei)
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def cleanup(self) -> None:
        self.reset_chunk()
        shutil.rmtree(self.dir, ignore_errors=True)


class HistoryStore:
    """Unified in-RAM or disk-spilled compact-history store supporting per-microbatch ``history_pack``."""

    def __init__(self, arch: Any, n_apps: int, saved_w: int, spill_dir: Path | None = None) -> None:
        self._spill = DiskHistorySpill(spill_dir, arch, n_apps, saved_w) if spill_dir is not None else None
        self._entry_min_app, _ = _discover_history_entry_refs(arch, n_apps)
        self._ram: dict[int, torch.Tensor] = {}
        self._parts: dict[int, list[torch.Tensor]] = {}

    def reset_chunk(self) -> None:
        self._ram.clear()
        self._parts.clear()
        if self._spill is not None:
            self._spill.reset_chunk()

    def write_embed(self, arch: Any, c_ids: torch.Tensor, fwd_bs: int, dev: torch.device, dtype: torch.dtype) -> None:
        Bc, Sc = int(c_ids.shape[0]), int(c_ids.shape[1])
        self.reset_chunk()
        self.begin_entry(0, Bc, Sc, dtype)
        for i in range(0, Bc, fwd_bs):
            j = min(Bc, i + fwd_bs)
            h_emb = arch.embed(c_ids[i:j]).to(dev, dtype=dtype)
            self.write_rows(0, i, j, arch.history_out(h_emb))
            del h_emb
        self.finish_entry(0)

    def begin_entry(self, entry_idx: int, Bc: int, Sc: int, dtype: torch.dtype) -> None:
        ei = int(entry_idx)
        if self._spill is not None:
            self._spill.begin_entry(ei, Bc, Sc, dtype)
        elif ei in self._entry_min_app:
            self._parts[ei] = []

    def write_rows(self, entry_idx: int, r0: int, r1: int, t: torch.Tensor) -> None:
        ei = int(entry_idx)
        if self._spill is not None:
            self._spill.write_rows(ei, r0, r1, t)
        elif ei in self._parts:
            self._parts[ei].append(t.detach().cpu())

    def finish_entry(self, entry_idx: int) -> None:
        ei = int(entry_idx)
        if self._spill is not None:
            self._spill.finish_entry(ei)
        elif ei in self._parts:
            parts = self._parts.pop(ei)
            if parts:
                self._ram[ei] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def pack_mb(self, arch: Any, app_idx: int, need: list[int], r0: int, r1: int, s_end: int, dtype: torch.dtype) -> torch.Tensor:
        if self._spill is not None:
            return arch.history_pack(app_idx, {k: self._spill.read_rows(k, r0, r1, s_end, dtype) for k in need})
        return arch.history_pack(app_idx, {k: self._ram[k][r0:r1, :s_end] for k in need})

    def release_after_bwd(self, app_idx: int) -> None:
        if self._spill is not None:
            self._spill.release_unused_after_bwd(app_idx)
            return
        ai = int(app_idx)
        for ei in list(self._ram.keys()):
            min_a = self._entry_min_app.get(ei)
            if min_a is not None and min_a >= ai:
                self._ram.pop(ei, None)

    def run_app_forward(
        self,
        arch: Any,
        lmod: Any,
        l_i: int,
        app_idx: int,
        c_ids: torch.Tensor,
        row_lens: list[int],
        c0: int,
        Bc: int,
        Sc: int,
        fwd_bs: int,
        dtype: torch.dtype,
        is_looped: bool,
        is_last_app: bool,
        run_app_fn: Any,
    ) -> torch.Tensor | None:
        """Run one compact-history forward application per micro-batch, writing ``app_idx + 1`` (or returning final ``h_cur``)."""
        need = sorted({j for js in arch.history_refs(app_idx).values() for j in js})
        if not is_last_app:
            self.begin_entry(app_idx + 1, Bc, Sc, dtype)
        out_parts: list[torch.Tensor] = []
        for i in range(0, Bc, fwd_bs):
            j = min(Bc, i + fwd_bs)
            Si = max(row_lens[c0 + i : c0 + j])
            xb_mb = self.pack_mb(arch, app_idx, need, i, j, Si, dtype)
            yi = run_app_fn(arch, lmod, l_i, xb_mb, c_ids[i:j, :Si], app_idx, is_looped)
            del xb_mb
            if Si < Sc:
                pad_y = torch.zeros((j - i, Sc, *yi.shape[2:]), dtype=yi.dtype, device=yi.device)
                pad_y[:, :Si] = yi
                yi = pad_y
                del pad_y
            if not is_last_app:
                self.write_rows(app_idx + 1, i, j, arch.history_out(yi))
            else:
                out_parts.append(yi)
            del yi
        if not is_last_app:
            self.finish_entry(app_idx + 1)
            return None
        return out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0)

    def cleanup(self) -> None:
        self._ram.clear()
        self._parts.clear()
        if self._spill is not None:
            self._spill.cleanup()


def _spill_owner_scope() -> tuple[str, str]:
    """Return ``(host_tag, pidns_tag)`` scoping local PID liveness checks safely across hosts and containers."""
    host_raw = socket.gethostname() or "host"
    host_tag = re.sub(r"[^A-Za-z0-9.-]", "_", host_raw)[:48] or "host"
    try:
        ns_link = os.readlink("/proc/self/ns/pid")
        m = re.search(r"(\d+)", ns_link)
        pidns_tag = m.group(1) if m else (re.sub(r"[^A-Za-z0-9]", "", ns_link)[:24] or "ns0")
    except OSError:
        pidns_tag = "ns0"
    return host_tag, pidns_tag


def act_spill_dir_name(
    *, pid: int | None = None, host_tag: str | None = None, pidns_tag: str | None = None,
) -> str:
    """Return host- and PID-namespace-scoped spill directory name (``.act_spill_<host>_<pidns>_<pid>``)."""
    cur_host, cur_ns = _spill_owner_scope()
    h = cur_host if host_tag is None else str(host_tag)
    ns = cur_ns if pidns_tag is None else str(pidns_tag)
    p = os.getpid() if pid is None else int(pid)
    return f".act_spill_{h}_{ns}_{p}"


def remove_stale_act_spills(
    out_path: Path, *, host_tag: str | None = None, pidns_tag: str | None = None,
) -> None:
    """Delete activation spills directly inside ``out_path`` owned by a dead process on THIS host and PID namespace."""
    if not out_path.is_dir():
        return
    from fitq.convert.runtime.ux import _is_pid_live_owner

    cur_host, cur_ns = _spill_owner_scope()
    pfx = f".act_spill_{cur_host if host_tag is None else host_tag}_{cur_ns if pidns_tag is None else pidns_tag}_"
    for stale_sp in out_path.glob(".act_spill_*"):
        if not stale_sp.is_dir() or not stale_sp.name.startswith(pfx):
            continue
        pid_tok = stale_sp.name[len(pfx):].split("_", 1)[0]
        if pid_tok.isdigit() and not _is_pid_live_owner(int(pid_tok)):
            shutil.rmtree(stale_sp, ignore_errors=True)


def _resolve_vram_and_unified(
    dev: torch.device,
    *,
    vram_total_bytes: int | None = None,
    unified_override: bool | None = None,
) -> tuple[int | None, bool]:
    vram_tot = vram_total_bytes
    if vram_tot is None and dev.type == "cuda" and torch.cuda.is_available():
        try:
            vram_tot = int(torch.cuda.get_device_properties(dev).total_memory)
        except Exception:
            vram_tot = None
    is_uni = unified_override
    if is_uni is None and dev.type == "cuda":
        try:
            from fitq.convert.runtime.compat import is_unified_memory_device

            is_uni = bool(is_unified_memory_device(dev))
        except Exception:
            is_uni = False
    return vram_tot, bool(is_uni)


def _resolve_avail_host_ram(
    *,
    avail_host_ram_bytes: int | None = None,
    max_host_ram_bytes: int | None = None,
) -> int | None:
    avail_ram = avail_host_ram_bytes
    if avail_ram is None:
        from fitq.convert.runner import available_host_ram_bytes

        avail_ram = available_host_ram_bytes(fallback=None)
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        avail_ram = int(max_host_ram_bytes) if avail_ram is None else min(int(avail_ram), int(max_host_ram_bytes))
    return None if avail_ram is None else int(avail_ram)


def _high_vram_tight_host_ram(
    vram_tot: int | None,
    avail_ram: int | None,
    *,
    sh_num: int = 1,
) -> bool:
    """True on >= 80 GiB discrete GPUs whose per-shard available host/cgroup RAM is <= 1.5x VRAM."""
    if vram_tot is None or vram_tot < _HIGH_VRAM_DISCRETE_BYTES:
        return False
    if avail_ram is None or avail_ram < 0:
        return False
    per_sh_ram = int(avail_ram) // max(1, int(sh_num))
    return per_sh_ram <= int(vram_tot * 1.5)


def _high_vram_gcur_gpu_budget_bytes(vram_tot: int) -> int:
    return min(_HIGH_VRAM_GCUR_GPU_CAP_BYTES, int(vram_tot * 0.15))


def should_stage_g_cur_on_cpu(
    *,
    dev: torch.device,
    chunk_rows: int,
    S: int,
    n_probes: int,
    carry_w: int,
    elem_b: int,
    huge_layer_vram: bool,
    vram_total_bytes: int | None = None,
    unified_override: bool | None = None,
    max_host_ram_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    sh_num: int = 1,
) -> bool:
    """Decide whether Fisher backward gradient tensor ``G_cur`` should live in CPU RAM and stream per micro-batch.

    Respects ``FITQ_FISHER_GCUR_CPU=auto|1|0``. On discrete CUDA GPUs below 80 GiB, stages ``G_cur`` on CPU
    whenever ``huge_layer_vram`` is set or ``G_cur`` exceeds ``min(4 GiB, 10% VRAM)`` (preserving 16-64 GiB
    defaults). On >= 80 GiB discrete GPUs, allows GPU-resident ``G_cur`` up to ``min(12 GiB, 15% VRAM)``
    whenever layers are not huge OR per-shard available host/cgroup RAM is tight (``<= 1.5x VRAM``), avoiding
    spilling multi-GiB ``G_cur`` onto constrained host/container RAM while ample VRAM sits idle.
    On unified-memory devices (where CPU and GPU share one physical RAM pool), keeps ``G_cur`` single-copy on ``dev``.
    """
    if dev.type != "cuda":
        return False
    env_raw = os.environ.get("FITQ_FISHER_GCUR_CPU", "auto").strip().lower()
    if env_raw in ("0", "off", "false", "no"):
        return False
    if env_raw in ("1", "on", "true", "yes"):
        return True
    vram_tot, is_uni = _resolve_vram_and_unified(
        dev, vram_total_bytes=vram_total_bytes, unified_override=unified_override
    )
    if is_uni:
        return False
    g_cur_b = max(1, int(n_probes)) * max(1, int(chunk_rows)) * max(1, int(S)) * max(1, int(carry_w)) * max(1, int(elem_b))
    if vram_tot is not None and vram_tot >= _HIGH_VRAM_DISCRETE_BYTES:
        if not huge_layer_vram:
            return g_cur_b > _high_vram_gcur_gpu_budget_bytes(vram_tot)
        avail_ram = _resolve_avail_host_ram(
            avail_host_ram_bytes=avail_host_ram_bytes,
            max_host_ram_bytes=max_host_ram_bytes,
        )
        if _high_vram_tight_host_ram(vram_tot, avail_ram, sh_num=sh_num):
            return g_cur_b > _high_vram_gcur_gpu_budget_bytes(vram_tot)
        return True
    if huge_layer_vram:
        return True
    if vram_tot is not None and vram_tot > 0:
        if vram_tot >= (48 << 30):
            return g_cur_b > min(_HIGH_VRAM_GCUR_GPU_CAP_BYTES, int(vram_tot * 0.15))
        return g_cur_b > min(4 << 30, int(vram_tot * 0.10))
    return g_cur_b > (4 << 30)


def parse_chunk_rows_opt(
    cli_val: int | str | None = None,
    *,
    env_var: str = "FITQ_FISHER_CHUNK_ROWS",
    error_cls: type[Exception] = ValueError,
) -> int | None:
    """Parse ``--chunk-rows N|auto`` (or ``FITQ_FISHER_CHUNK_ROWS``) into a positive int or ``None``."""
    raw = cli_val
    if raw is None or (isinstance(raw, str) and raw.strip().lower() in ("", "auto")):
        raw = os.environ.get(env_var)
        if raw is None or raw.strip().lower() in ("", "auto"):
            return None
    if isinstance(raw, bool):
        raise error_cls(f"--chunk-rows must be a positive integer or 'auto', got {raw!r}")
    try:
        val = int(str(raw).strip())
    except ValueError:
        raise error_cls(f"--chunk-rows must be a positive integer or 'auto', got {raw!r}") from None
    if val <= 0:
        raise error_cls(f"--chunk-rows must be >= 1, got {raw!r}")
    return val


def parse_act_spill_opt(
    cli_val: bool | str | None = None,
    *,
    env_var: str = "FITQ_FISHER_ACT_SPILL",
    error_cls: type[Exception] = ValueError,
) -> bool | None:
    """Parse ``--act-spill auto|on|off`` (or ``FITQ_FISHER_ACT_SPILL``) into ``True|False|None``."""
    if isinstance(cli_val, bool):
        return cli_val
    raw = None if cli_val is None else str(cli_val).strip().lower()
    if raw in (None, "", "auto"):
        raw = (os.environ.get(env_var) or "").strip().lower() or None
    if raw in (None, "", "auto"):
        return None
    if raw in ("1", "on", "true", "yes"):
        return True
    if raw in ("0", "off", "false", "no"):
        return False
    raise error_cls(f"--act-spill must be one of ('auto', 'on', 'off'), got {cli_val or raw!r}")


def choose_spill_chunk_rows(
    *,
    B: int,
    S: int,
    A: int,
    n_probes: int,
    carry_w: int,
    saved_w: int,
    compact_history: bool,
    huge_layer_vram: bool,
    elem_b: int,
    dev: torch.device,
    sh_num: int,
    ram_chunk_rows: int,
    bwd_bs: int,
    spill_parent: Path,
    vram_total_bytes: int | None = None,
    disk_free_override: int | None = None,
    max_host_ram_bytes: int | None = None,
    avail_host_ram_bytes: int | None = None,
    unified_override: bool | None = None,
    max_layer_bytes: int = 0,
    explicit_act_spill: bool | None = None,
    stream_expert_standins: bool = False,
    ckpt_bytes: int = 0,
) -> tuple[bool, int]:
    """Decide whether spilling ``app_in_cpu`` to NVMe unlocks larger ``chunk_rows`` (up to ``min(B, 64)``).

    Returns ``(use_spill, target_chunk_rows)``. When ``G_cur`` is CPU-staged (not VRAM-limited), lifts the
    chunk cap dynamically up to ``min(B, 64)`` subject to strict disk (``>= 64 GiB`` free for ``<= 16`` rows;
    ``>= 128 GiB`` free AND ``<= 50%`` of free disk for ``> 16`` rows), host RAM (respecting unified-memory
    single-pool accounting and ``max_host_ram_bytes``), and forward carry-state VRAM ceilings. On >= 80 GiB
    discrete GPUs with tight per-shard host/cgroup RAM (``<= 1.5x VRAM``) under ``FITQ_FISHER_GCUR_CPU=auto``,
    sizes ``chunk_rows`` to keep ``G_cur`` GPU-resident within ``min(12 GiB, 15% VRAM)`` instead of staging a
    16+ GiB ``G_cur`` onto constrained host RAM. In auto mode, non-huge non-compact-history CUDA runs also
    enable spill when ``ckpt_bytes`` exceeds available host RAM (preventing page-cache reuse), chunk count
    drops by at least 4, and saved weight-read bytes are at least 4x total spill write+read I/O.
    """
    if explicit_act_spill is False:
        return False, int(ram_chunk_rows)
    env_raw = os.environ.get("FITQ_FISHER_ACT_SPILL", "auto").strip().lower()
    if explicit_act_spill is None and env_raw in ("0", "off", "false", "no"):
        return False, int(ram_chunk_rows)
    forced = bool(explicit_act_spill is True) or (explicit_act_spill is None and env_raw in ("1", "on", "true", "yes"))
    if B <= 0:
        return False, int(ram_chunk_rows)
    if compact_history and not forced and not huge_layer_vram:
        return False, int(ram_chunk_rows)

    is_cuda = dev.type == "cuda"
    vram_tot, is_uni = _resolve_vram_and_unified(
        dev, vram_total_bytes=vram_total_bytes, unified_override=unified_override
    )
    gcur_env = os.environ.get("FITQ_FISHER_GCUR_CPU", "auto").strip().lower()
    cpu_gcur_allowed = is_cuda and (not is_uni) and (gcur_env not in ("0", "off", "false", "no"))
    g_cur_per_row_b = max(1, int(n_probes) * int(S) * max(1, int(carry_w)) * max(1, int(elem_b)))
    h_cur_per_row_b = max(1, int(S) * max(1, int(carry_w)) * max(1, int(elem_b)))
    sh_n = max(1, int(sh_num))

    raw_avail_ram = (
        _resolve_avail_host_ram(
            avail_host_ram_bytes=avail_host_ram_bytes,
            max_host_ram_bytes=None,
        )
        if is_cuda else None
    )
    avail_ram = (
        _resolve_avail_host_ram(
            avail_host_ram_bytes=avail_host_ram_bytes,
            max_host_ram_bytes=max_host_ram_bytes,
        )
        if is_cuda else None
    )
    prefer_gpu_gcur = (
        is_cuda
        and (not is_uni)
        and gcur_env not in ("0", "off", "false", "no", "1", "on", "true", "yes")
        and _high_vram_tight_host_ram(vram_tot, avail_ram, sh_num=sh_n)
    )

    if is_cuda and S >= 1024:
        target = min(int(B), 64 if (cpu_gcur_allowed or is_uni) else 16)
    else:
        target = max(1, min(int(B), max(8, int(ram_chunk_rows))))

    if is_cuda and vram_tot is not None and vram_tot > 0:
        if not cpu_gcur_allowed and not is_uni:
            # Explicit FITQ_FISHER_GCUR_CPU=0: keep G_cur bounded within 15% / 8 GiB VRAM.
            g_cur_budget_b = min(8 << 30, int(vram_tot * 0.15))
            target = max(1, min(target, int(g_cur_budget_b // g_cur_per_row_b)))
        else:
            # Bound forward h_cur + backward x_app_all carry tensor on GPU (<= 8% VRAM each; keeps 16-24 GB safe).
            h_vram_budget = max(h_cur_per_row_b, int(vram_tot * 0.08))
            target = max(1, min(target, int(h_vram_budget // h_cur_per_row_b)))
            if prefer_gpu_gcur:
                gpu_gcur_budget_b = _high_vram_gcur_gpu_budget_bytes(vram_tot)
                target = max(1, min(target, int(gpu_gcur_budget_b // g_cur_per_row_b)))

    # Bound total G_cur across all shards inside available host RAM (single-pool aware on unified memory).
    # When G_cur stays GPU-resident on discrete VRAM (prefer_gpu_gcur or FITQ_FISHER_GCUR_CPU=0), G_cur uses 0 host RAM.
    if is_cuda and target > 1 and (cpu_gcur_allowed or is_uni) and not prefer_gpu_gcur:
        if avail_ram is not None and avail_ram > 0:
            if is_uni:
                if huge_layer_vram:
                    base_uni = int(raw_avail_ram) if (raw_avail_ram is not None and raw_avail_ram > 0) else int(avail_ram)
                    phys_uni = min(base_uni, int(vram_tot)) if (vram_tot is not None and vram_tot > 0) else base_uni
                    # Chunked stand-in streaming keeps only 1x clean layer resident (vs 2x clean + full stand-in copy).
                    layer_mult = 1 if stream_expert_standins else 2
                    usable_uni = max(0, phys_uni - layer_mult * int(max_layer_bytes))
                    g_ram_budget = int(usable_uni * 0.10)
                    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
                        cap_budget = int(max(0, int(max_host_ram_bytes) - int(max_layer_bytes)) * 0.25)
                        g_ram_budget = min(g_ram_budget, cap_budget)
                    if phys_uni <= _UNIFIED_TIGHT_RAM_BYTES:
                        target = min(target, 16)
                else:
                    usable_uni = max(0, min(int(avail_ram), int(vram_tot or avail_ram)) - int(max_layer_bytes))
                    g_ram_budget = int(usable_uni * 0.25)
            else:
                # Reserve >= 70% of available RAM for shared experts, dense stand-in cache, and OS cache.
                g_ram_budget = int(avail_ram * 0.30)
                if avail_ram < (64 << 30):
                    target = min(target, 16)
            ram_cap = max(1, int(g_ram_budget // max(1, g_cur_per_row_b * sh_n)))
            target = max(1, min(target, ram_cap))

    try:
        disk_free = (
            int(disk_free_override)
            if disk_free_override is not None
            else int(shutil.disk_usage(spill_parent).free)
        )
    except OSError:
        disk_free = 0

    n_saved_entries = (int(A) + 1) if compact_history else max(1, int(A))
    per_row_spill_all = max(1, n_saved_entries) * max(1, int(S)) * max(1, int(saved_w)) * max(1, int(elem_b)) * sh_n
    if not forced:
        if disk_free <= (64 << 30):
            return False, int(ram_chunk_rows)
        # Strict disk ceilings: >16 rows require BOTH >=128 GiB headroom AND <=50% of free disk; <=16 require >=64 GiB.
        hi_budget = min(max(0, disk_free - (128 << 30)), int(disk_free * 0.50))
        hi_rows = int(hi_budget // per_row_spill_all)
        lo_rows = min(16, int(max(0, disk_free - (64 << 30)) // per_row_spill_all))
        disk_cap = max(lo_rows, hi_rows) if hi_rows > 16 else lo_rows
        if disk_cap <= 0:
            return False, int(ram_chunk_rows)
        target = min(target, disk_cap)

    bs = max(1, int(bwd_bs))
    if target > bs:
        target = (target // bs) * bs
    target = max(1, target)

    # Balance uneven chunk remainders (e.g. B=64 with cap=36 -> 2 balanced chunks of 32 instead of 36+28).
    if target < int(B):
        n_chunks = int(math.ceil(int(B) / target))
        balanced = int(math.ceil(int(B) / n_chunks))
        if balanced > bs:
            balanced = int(math.ceil(balanced / bs)) * bs
        if 1 <= balanced <= target:
            target = balanced

    if not forced:
        ram_cr = max(1, int(ram_chunk_rows))
        huge_wide_trigger = bool(
            huge_layer_vram and (compact_history or saved_w > 16384) and target > ram_cr
        )
        io_amp_trigger = False
        if (
            not huge_wide_trigger
            and is_cuda
            and not compact_history
            and target > ram_cr
            and int(ckpt_bytes) > 0
            and avail_ram is not None
            and int(avail_ram) > 0
            and int(ckpt_bytes) > int(avail_ram)
        ):
            n_chunks_ram = int(math.ceil(int(B) / ram_cr))
            n_chunks_spill = int(math.ceil(int(B) / target))
            saved_chunks = n_chunks_ram - n_chunks_spill
            if saved_chunks >= _AUTO_SPILL_MIN_CHUNK_REDUCTION:
                saved_weight_read_b = 2 * saved_chunks * int(ckpt_bytes)
                total_spill_io_b = 2 * int(B) * per_row_spill_all
                io_amp_trigger = saved_weight_read_b >= (_AUTO_SPILL_MIN_IO_SAVINGS_RATIO * total_spill_io_b)
        if not (huge_wide_trigger or io_amp_trigger):
            return False, int(ram_chunk_rows)

    return True, int(target if target >= int(ram_chunk_rows) else ram_chunk_rows)


def chunk_ckpt_enabled() -> bool:
    raw = os.environ.get("FITQ_FISHER_CHUNK_CKPT", "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def chunk_ckpt_paths(out_path: Path, sh_idx: int, sh_num: int) -> tuple[Path, Path]:
    base = Path(out_path) / f"chunk_ckpt_s{int(sh_idx)}_of_{int(sh_num)}.pt"
    return base, Path(f"{base}.sha256")


def build_chunk_ckpt_signature(
    *,
    model_path: Path,
    text_path: Path,
    sh_idx: int,
    sh_num: int,
    B: int,
    S: int,
    n_probes: int,
    seed: int,
    ref_spec: str,
    specs: list[str],
    within_layer_mode: str,
    eff_exp_accum: str,
    rot_in_max: int | None,
    dtype: torch.dtype,
    n_layers: int,
    n_experts: int,
    domains: list[str],
    my_pos: list[int],
    unit_uids: list[str],
    has_head: bool,
    emit_hout_sig: dict[str, Any] | None = None,
    split_meta: dict[str, Any] | None = None,
    content_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Immutable run signature verified strictly before resuming any per-chunk checkpoint.

    When ``content_meta`` (``model_sha256`` / ``text_sha256``) or ``split_meta`` is supplied, model,
    text, and fused ``H_out`` outputs are identified by content hash rather than resolved paths so
    in-progress runs can resume cleanly after migrating across storage tiers (e.g. SSHFS -> NVMe)
    while still strictly refusing any changed model, tokens, masks, or options. ``split_meta``
    (multi-machine runs) additionally pins per-shard batch sizes.
    """
    sig: dict[str, Any] = {
        "schema": CHUNK_CKPT_SCHEMA,
        "model": str(model_path.resolve()),
        "text_path": str(text_path.resolve()),
        "sh_idx": int(sh_idx),
        "sh_num": int(sh_num),
        "B": int(B),
        "S": int(S),
        "n_probes": int(n_probes),
        "seed": int(seed),
        "ref_spec": str(ref_spec),
        "specs": list(specs),
        "within_layer_mode": str(within_layer_mode),
        "eff_exp_accum": str(eff_exp_accum),
        "rot_in_max": None if rot_in_max is None else int(rot_in_max),
        "dtype": str(dtype),
        "n_layers": int(n_layers),
        "n_experts": int(n_experts),
        "domains": list(domains),
        "row_global_ids": [int(x) for x in my_pos],
        "unit_uids": list(unit_uids),
        "has_head": bool(has_head),
    }
    if emit_hout_sig is not None:
        sig["emit_hout"] = emit_hout_sig
    if split_meta is not None:
        del sig["model"], sig["text_path"]
        sig.update({k: v for k, v in split_meta.items() if k != "shards_here"})
        if emit_hout_sig is not None:
            sig["emit_hout"] = {k: v for k, v in emit_hout_sig.items() if k != "out_dir"}
    elif content_meta is not None:
        del sig["model"], sig["text_path"]
        for k in ("model_sha256", "text_sha256"):
            if k in content_meta:
                sig[k] = content_meta[k]
        if emit_hout_sig is not None:
            sig["emit_hout"] = {k: v for k, v in emit_hout_sig.items() if k != "out_dir"}
    return sig


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def save_chunk_ckpt(
    out_path: Path,
    *,
    sh_idx: int,
    sh_num: int,
    signature: dict[str, Any],
    done_rows: int,
    a_unit_by_spec: dict[str, dict[str, np.ndarray]],
    a_head_by_spec: dict[str, np.ndarray] | None,
    route_counts: dict[str, dict[str, list[int]]],
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]],
    has_routed_energy: bool,
    exp_signed_coh: dict[str, dict[str, np.ndarray]],
    exp_incoh_dom_acc: dict[str, dict[str, dict[str, np.ndarray]]],
    exp_hits_dom_acc: dict[str, dict[str, np.ndarray]],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a SHA-256 verified mid-shard accumulator checkpoint keyed by ``done_rows``."""
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_p, sha_p = chunk_ckpt_paths(out_path, sh_idx, sh_num)
    payload = {
        "schema": CHUNK_CKPT_SCHEMA,
        "signature": signature,
        "done_rows": int(done_rows),
        "a_unit_by_spec": a_unit_by_spec,
        "a_head_by_spec": a_head_by_spec,
        "route_counts": route_counts,
        "routed_energy": routed_energy,
        "has_routed_energy": bool(has_routed_energy),
        "exp_signed_coh": exp_signed_coh,
        "exp_incoh_dom_acc": exp_incoh_dom_acc,
        "exp_hits_dom_acc": exp_hits_dom_acc,
    }
    if extra is not None:
        payload["extra"] = extra
    pid = os.getpid()
    tmp_p = ckpt_p.with_name(f".{ckpt_p.name}.{pid}.tmp")
    tmp_sha = sha_p.with_name(f".{sha_p.name}.{pid}.tmp")
    try:
        with open(tmp_p, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        digest = _file_sha256(tmp_p)
        with open(tmp_sha, "w", encoding="utf-8") as sf:
            sf.write(f"{digest}\n")
            sf.flush()
            os.fsync(sf.fileno())
        os.replace(tmp_p, ckpt_p)
        os.replace(tmp_sha, sha_p)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        tmp_sha.unlink(missing_ok=True)
        raise
    return ckpt_p


def load_chunk_ckpt(
    out_path: Path,
    *,
    sh_idx: int,
    sh_num: int,
    expected_signature: dict[str, Any],
    error_cls: type[Exception] = RuntimeError,
) -> dict[str, Any] | None:
    """Load & strictly verify a mid-shard chunk checkpoint; returns ``None`` if absent, raises on corruption/mismatch."""
    ckpt_p, sha_p = chunk_ckpt_paths(out_path, sh_idx, sh_num)
    has_pt, has_sha = ckpt_p.is_file(), sha_p.is_file()
    if not has_pt and not has_sha:
        return None
    if has_pt != has_sha:
        raise error_cls(
            f"corrupted fisher chunk checkpoint (missing companion file): pt={has_pt}, sha256={has_sha} ({ckpt_p})"
        )
    try:
        want_sha = sha_p.read_text(encoding="utf-8").strip().split()[0]
        got_sha = _file_sha256(ckpt_p)
    except Exception as exc:
        raise error_cls(f"failed reading fisher chunk checkpoint {ckpt_p}: {exc}") from exc
    if not want_sha or got_sha != want_sha:
        raise error_cls(
            f"corrupted fisher chunk checkpoint SHA-256 mismatch for {ckpt_p}: expected {want_sha}, got {got_sha}"
        )
    try:
        doc = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise error_cls(f"corrupted fisher chunk checkpoint payload {ckpt_p}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != CHUNK_CKPT_SCHEMA:
        raise error_cls(f"invalid fisher chunk checkpoint schema in {ckpt_p}")
    got_sig = doc.get("signature")
    if got_sig != expected_signature:
        diffs = [
            k for k in sorted(set(expected_signature) | (set(got_sig) if isinstance(got_sig, dict) else set()))
            if not isinstance(got_sig, dict) or got_sig.get(k) != expected_signature.get(k)
        ]
        raise error_cls(
            f"fisher chunk checkpoint signature mismatch in {ckpt_p} (differing keys: {diffs[:8]}). "
            "Refusing to resume with changed model/text/options."
        )
    done_rows = doc.get("done_rows")
    B_tot = int(expected_signature["B"])
    if not isinstance(done_rows, int) or isinstance(done_rows, bool) or done_rows < 0 or done_rows > B_tot:
        raise error_cls(f"invalid done_rows={done_rows!r} in fisher chunk checkpoint {ckpt_p} (expected 0..{B_tot})")
    return doc


def remove_chunk_ckpt(out_path: Path, sh_idx: int, sh_num: int) -> None:
    """Cleanly delete the per-chunk checkpoint and its SHA-256 sidecar once final shard/sensitivity JSON is committed."""
    ckpt_p, sha_p = chunk_ckpt_paths(out_path, sh_idx, sh_num)
    ckpt_p.unlink(missing_ok=True)
    sha_p.unlink(missing_ok=True)


def fisher_standin_cache_budget_bytes(
    num_shards: int,
    *,
    max_host_ram_bytes: int | None = None,
    reserved_host_bytes: int = 0,
    n_chunks: int = 0,
    is_looped: bool = False,
    huge_layer_vram: bool = False,
    avail_host_ram_bytes: int | None = None,
    dev: torch.device | None = None,
    vram_total_bytes: int | None = None,
    unified_override: bool | None = None,
) -> int:
    """Compute safe per-shard CPU cache budget for reusable Fisher stand-in weights (bytes).

    Deducts active host-RAM commitments (CPU-staged ``G_cur`` + shared-expert ``/dev/shm`` blobs) before
    sizing, skips caching non-expert stand-ins on non-looped huge-MoE runs with ``<= 2`` chunks
    (where duplicating 40 layers of dense stand-ins across N shards burns ~40-47 GiB RAM to save < 10s),
    and disables caching on tight ``<= 140 GiB`` unified-memory GPUs with ``huge_layer_vram=True``.
    """
    env_raw = os.environ.get("FITQ_FISHER_STANDIN_CACHE_GIB")
    if env_raw is not None and env_raw.strip() != "":
        try:
            return max(0, int(float(env_raw.strip()) * (1 << 30)))
        except ValueError:
            pass
    if huge_layer_vram and (not is_looped) and (0 < int(n_chunks) <= 2):
        return 0
    headroom = avail_host_ram_bytes
    if headroom is None:
        from fitq.convert.runner import available_host_ram_bytes

        headroom = available_host_ram_bytes(fallback=None)
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        cap_b = int(max_host_ram_bytes)
        headroom = cap_b if headroom is None else min(int(headroom), cap_b)
    if huge_layer_vram and (dev is not None or unified_override is not None):
        vram_tot, is_uni = _resolve_vram_and_unified(
            dev if dev is not None else torch.device("cpu"),
            vram_total_bytes=vram_total_bytes,
            unified_override=unified_override,
        )
        if is_uni:
            if vram_tot is not None and vram_tot > 0 and headroom is not None and headroom > 0:
                uni_ram_b: int | None = min(int(vram_tot), int(headroom))
            elif headroom is not None and headroom > 0:
                uni_ram_b = int(headroom)
            elif vram_tot is not None and vram_tot > 0:
                uni_ram_b = int(vram_tot)
            else:
                uni_ram_b = None
            if uni_ram_b is None or uni_ram_b <= _UNIFIED_TIGHT_RAM_BYTES:
                return 0
    if headroom is None:
        return 4 << 30
    headroom = max(0, int(headroom) - max(0, int(reserved_host_bytes)))
    if headroom < (8 << 30):
        return 0
    per_shard = int((headroom * 0.20) // max(1, int(num_shards)))
    return min(per_shard, 12 << 30)


def choose_fisher_chunk_and_batch(
    *,
    B: int,
    S: int,
    A: int,
    n_probes: int,
    carry_w: int,
    saved_w: int,
    compact_history: bool,
    huge_layer_vram: bool,
    elem_b: int,
    dev: torch.device,
    sh_num: int,
    max_host_ram_bytes: int | None = None,
    vram_total_bytes: int | None = None,
    target_bwd_bs: int | None = None,
) -> tuple[int, int]:
    """Choose ``(chunk_rows, bwd_bs)`` balancing host RAM, ``G_cur`` VRAM, and layer-rebuild amortization."""
    is_cuda = dev.type == "cuda"
    chunk_rows = max(1, min(int(B), 16 if (is_cuda and S >= 1024) else 8))
    if target_bwd_bs is not None and int(target_bwd_bs) > 0:
        bwd_bs = max(1, min(chunk_rows, int(target_bwd_bs)))
    else:
        bwd_bs = max(1, min(chunk_rows, 4 if (is_cuda and S >= 1024) else 2))
        if huge_layer_vram or (saved_w > 16384):
            bwd_bs = max(1, min(bwd_bs, 2))
        elif carry_w > 16384:
            bwd_bs = max(1, min(bwd_bs, 2))

    if huge_layer_vram or (saved_w > 16384):
        chunk_rows = max(1, min(chunk_rows, max(4, bwd_bs)))

    if is_cuda and carry_w > 0 and n_probes > 0 and S > 0:
        vram_tot = vram_total_bytes
        if vram_tot is None and torch.cuda.is_available():
            try:
                vram_tot = int(torch.cuda.get_device_properties(dev).total_memory)
            except Exception:
                vram_tot = None
        if vram_tot is not None and vram_tot > 0:
            g_cur_budget_b = min(8 << 30, int(vram_tot * 0.15))
            g_cur_per_row_b = max(1, int(n_probes) * int(S) * int(carry_w) * int(elem_b))
            max_rows_vram = max(1, int(g_cur_budget_b // g_cur_per_row_b))
            chunk_rows = max(1, min(chunk_rows, max_rows_vram))
            bwd_bs = max(1, min(bwd_bs, chunk_rows))

    host_cap_b = max_host_ram_bytes
    ram_frac = 0.35 if (host_cap_b is None or (not huge_layer_vram and int(host_cap_b) >= (128 << 30))) else 0.25
    if host_cap_b is None:
        from fitq.convert.runner import available_host_ram_bytes

        host_cap_b = available_host_ram_bytes(fallback=None)
    if host_cap_b is not None and int(host_cap_b) > 0:
        n_saved = (int(A) + 1) if compact_history else max(1, int(A))
        per_row_act_b = max(1, n_saved * int(S) * max(1, int(saved_w)) * int(elem_b))
        shard_ram_b = max(1, int(host_cap_b) // max(1, int(sh_num)))
        max_rows_ram = max(1, int((shard_ram_b * ram_frac) // per_row_act_b))
        chunk_rows = max(1, min(chunk_rows, max_rows_ram))
        bwd_bs = max(1, min(bwd_bs, chunk_rows))

    if chunk_rows > bwd_bs:
        chunk_rows = (chunk_rows // bwd_bs) * bwd_bs
    return int(chunk_rows), int(bwd_bs)


def choose_fisher_fwd_bs(
    *,
    chunk_rows: int,
    bwd_bs: int,
    huge_layer_vram: bool,
    is_offloaded: bool,
    dev: torch.device,
    vram_total_bytes: int | None = None,
) -> int:
    """Choose larger ``torch.no_grad()`` forward micro-batch for CPU-offloaded MoEs to cut PCIe expert sweeps."""
    env_raw = os.environ.get("FITQ_FISHER_FWD_BS")
    if env_raw is not None and env_raw.strip() != "":
        try:
            return max(1, min(int(chunk_rows), int(env_raw.strip())))
        except ValueError:
            pass
    if not (is_offloaded or huge_layer_vram) or dev.type != "cuda" or int(chunk_rows) <= int(bwd_bs):
        return int(bwd_bs)
    vram_tot = vram_total_bytes
    if vram_tot is None and torch.cuda.is_available():
        try:
            vram_tot = int(torch.cuda.get_device_properties(dev).total_memory)
        except Exception:
            vram_tot = None
    if vram_tot is None:
        return int(bwd_bs)
    if vram_tot >= (48 << 30):
        target = max(int(bwd_bs), 8)
    elif vram_tot >= (24 << 30):
        target = max(int(bwd_bs), 4)
    else:
        return int(bwd_bs)
    fwd_bs = min(int(chunk_rows), target)
    if fwd_bs > int(bwd_bs):
        fwd_bs = (fwd_bs // int(bwd_bs)) * int(bwd_bs)
    return max(int(bwd_bs), fwd_bs)


def chunk_progress_counts(B: int, done_rows: int, chunk_rows: int, n_rem_chunks: int) -> tuple[int, int]:
    """Return ``(done_chunks, total_chunks)`` for resumed-chunk progress banners and logs.

    When ``done_rows`` is a multiple of ``chunk_rows`` (including ``done_rows == 0``), ``total_chunks``
    equals ``math.ceil(B / chunk_rows)`` and 1-based global index ``done_chunks + chunk_idx + 1``
    equals ``(c0 // chunk_rows) + 1``.
    """
    cr = max(1, int(chunk_rows))
    dr = max(0, int(done_rows))
    done_chunks = int(math.ceil(dr / cr)) if dr > 0 else 0
    total_chunks = max(1, done_chunks + max(0, int(n_rem_chunks)))
    return done_chunks, total_chunks


def resolve_fisher_scratch_dirs(
    out_path: Path,
    emit_hout: Path | str | None,
    *,
    scratch_dir: Path | str | None = None,
    act_spill_dir: Path | str | None = None,
    hout_carry_dir: Path | str | None = None,
    sh_idx: int = 0,
    sh_num: int = 1,
) -> tuple[Path, Path | None]:
    """Resolve ``(act_spill_parent, hout_carry_dir)`` for ``fisher_sens`` and fused ``fisher_hout``.

    Precedence (highest to lowest):
      1. Explicit per-target flag (``--act-spill-dir`` / ``--hout-carry-dir``)
      2. Environment variable (``FITQ_ACT_SPILL_DIR`` / ``FITQ_HOUT_CARRY_DIR``)
      3. Unified ``--scratch-dir``
      4. Default inside ``out_path`` / ``emit_hout`` (returns ``None`` for ``hout_carry_dir``).

    When an override is active for ``hout_carry_dir``, always places carries in a dedicated hidden
    subdirectory (per-shard when ``sh_num > 1``) so cleanup never touches sibling files in the parent.
    """
    env_spill = (os.environ.get("FITQ_ACT_SPILL_DIR") or "").strip() or None
    env_carry = (os.environ.get("FITQ_HOUT_CARRY_DIR") or "").strip() or None
    spill_raw = act_spill_dir or env_spill or scratch_dir
    act_spill_root = Path(spill_raw) if spill_raw else Path(out_path)
    if emit_hout is None:
        return act_spill_root, None
    carry_raw = hout_carry_dir or env_carry or scratch_dir
    if not carry_raw:
        return act_spill_root, None
    carry_leaf = ".fisher_hout_carry" if int(sh_num) <= 1 else f".fisher_hout_carry_s{int(sh_idx)}_of_{int(sh_num)}"
    return act_spill_root, Path(carry_raw) / carry_leaf


def _unescape_mount_path(raw: str) -> str:
    return raw.replace("\\040", " ").replace("\\011", "\t").replace("\\012", "\n").replace("\\134", "\\")


def detect_fuse_mounts(
    paths: dict[str, Path | str | None],
    *,
    mounts_path: Path | str | None = "/proc/mounts",
    mounts_text: str | None = None,
) -> list[tuple[str, Path, str, str]]:
    """Inspect Linux mount table and return ``[(label, resolved_path, mountpoint, fstype)]`` on FUSE mounts.

    Matches each resolved path against the longest matching mountpoint prefix in ``/proc/mounts``
    (or injectable ``mounts_text`` / ``mounts_path`` for unit tests).
    """
    text = mounts_text
    if text is None:
        if mounts_path is None:
            return []
        mp_file = Path(mounts_path)
        if str(mounts_path) == "/proc/mounts" and not sys.platform.startswith("linux"):
            return []
        try:
            text = mp_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []

    mounts: list[tuple[str, str]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mp = _unescape_mount_path(parts[1])
        fstype = parts[2]
        if mp != "/":
            mp = mp.rstrip("/")
        mounts.append((mp, fstype))
    if not mounts:
        return []

    hits: list[tuple[str, Path, str, str]] = []
    for label, raw_p in paths.items():
        if raw_p is None:
            continue
        try:
            res = Path(raw_p).resolve()
        except OSError:
            res = Path(raw_p)
        res_s = str(res)
        best_mp: str | None = None
        best_fs: str | None = None
        best_len = -1
        for mp, fstype in mounts:
            matched = (res_s == mp) or (mp == "/") or res_s.startswith(mp + "/")
            if matched and len(mp) >= best_len:
                best_len = len(mp)
                best_mp = mp
                best_fs = fstype
        if best_mp is not None and best_fs is not None:
            if best_fs == "fuse.sshfs" or best_fs == "fuse" or best_fs.startswith("fuse."):
                hits.append((str(label), res, best_mp, best_fs))
    return hits


def warn_if_huge_layer_on_fuse(
    paths: dict[str, Path | str | None],
    *,
    max_layer_bytes: int,
    n_layers: int,
    ckpt_bytes: int = 0,
    chunk_rows: int = 0,
    S: int = 0,
    saved_w: int = 0,
    elem_b: int = 2,
    mounts_path: Path | str | None = "/proc/mounts",
    mounts_text: str | None = None,
) -> str | None:
    """Emit a one-line startup warning if any huge-layer model/output/scratch path resides on FUSE/SSHFS."""
    hits = detect_fuse_mounts(paths, mounts_path=mounts_path, mounts_text=mounts_text)
    if not hits:
        return None
    wt_chunk_b = (2 * int(ckpt_bytes)) if int(ckpt_bytes) > 0 else (2 * max(1, int(n_layers)) * max(0, int(max_layer_bytes)))
    spill_chunk_b = (
        2 * max(1, int(n_layers)) * max(0, int(chunk_rows)) * max(0, int(S)) * max(0, int(saved_w)) * max(1, int(elem_b))
        if int(chunk_rows) > 0 else 0
    )
    est_gib = (wt_chunk_b + spill_chunk_b) / float(1 << 30)
    desc = ", ".join(f"{lbl}={p} ({fs})" for lbl, p, _mp, fs in hits)
    msg = (
        f"[fitq fisher_sens] WARNING: huge-layer path(s) on FUSE ({desc}); "
        f"est. ~{est_gib:.0f} GiB/chunk sequential I/O may run 2.5-3x slower — "
        f"prefer local NVMe (or --scratch-dir) or kernel NFSv4 (nconnect=8)"
    )
    print(msg, flush=True)
    return msg


def warn_if_convert_paths_on_fuse(
    *,
    model: Path | str | None,
    out: Path | str | None,
    work: Path | str | None,
    transient: Path | str | None = None,
    log_fn=None,
    mounts_path: Path | str | None = "/proc/mounts",
    mounts_text: str | None = None,
) -> str | None:
    """Emit a one-line startup warning in ``fitq.convert.driver`` if model/output/work/transient sits on FUSE.

    Distinguishes ``--model`` weight reads from workspace/output paths (``--out``, ``--work``, ``--transient``)
    so operators know which I/O stream sits on FUSE/SSHFS. Skips non-existent relative HF repo IDs for ``--model``.
    """
    model_p: Path | str | None = None
    if model is not None:
        mp = Path(model)
        if mp.is_absolute() or mp.exists():
            model_p = mp
    paths: dict[str, Path | str | None] = {
        "--model": model_p,
        "--out": out,
        "--work": work,
    }
    if transient is not None:
        try:
            same_as_work = work is not None and Path(transient).resolve() == Path(work).resolve()
        except OSError:
            same_as_work = str(transient) == str(work)
        if not same_as_work:
            paths["--transient"] = transient
    hits = detect_fuse_mounts(paths, mounts_path=mounts_path, mounts_text=mounts_text)
    if not hits:
        return None
    model_hits = [f"{lbl}={p} ({fs})" for lbl, p, _mp, fs in hits if lbl == "--model"]
    work_hits = [f"{lbl}={p} ({fs})" for lbl, p, _mp, fs in hits if lbl != "--model"]
    sections: list[str] = []
    if model_hits:
        sections.append(f"weight reads: {', '.join(model_hits)}")
    if work_hits:
        sections.append(f"workspace/output: {', '.join(work_hits)}")
    msg = (
        f"WARNING: conversion path(s) on FUSE ({'; '.join(sections)}); "
        f"sequential I/O may degrade severely — prefer local NVMe or kernel NFSv4 (nconnect=8)"
    )
    if log_fn is not None:
        log_fn(msg)
    else:
        print(f"[fitq convert] {msg}", flush=True)
    return msg
