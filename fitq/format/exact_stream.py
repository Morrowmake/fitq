# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Bounded-thread parallel & pipelined streaming for large exact host tensors during DirectWriter plan() and put()."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import queue
import threading
from typing import Any

from fitq.format.header import HxFormatError, _as_bytes, part_sizes, torch

_DEFAULT_EXACT_WORKERS = 4
_PIPELINE_MIN_BYTES = 32 << 20  # 32 MiB: skip helper-thread startup for small tensors


class _StreamCancelled(Exception):
    """Internal control-flow signal raised by sibling workers after another tensor fails."""


def resolve_exact_workers(workers: int | None = None) -> int:
    """Resolve bounded worker thread count for exact-stream hashing/writing (default: min(4, available CPUs))."""
    avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    avail = max(1, int(avail))
    if workers is None:
        raw = os.environ.get("FITQ_EXACT_STREAM_WORKERS")
        if raw is not None and raw.strip() != "":
            try:
                workers = int(raw.strip())
            except ValueError as e:
                raise HxFormatError(f"invalid FITQ_EXACT_STREAM_WORKERS={raw!r}") from e
        else:
            workers = _DEFAULT_EXACT_WORKERS
    if int(workers) < 1:
        raise HxFormatError(f"exact stream workers must be >= 1, got {workers}")
    return max(1, min(int(workers), avail))


def try_fileno(f: Any) -> int | None:
    """Return an integer POSIX file descriptor suitable for ``os.pwrite``, or ``None`` if unsupported."""
    if not hasattr(os, "pwrite") or f is None or not hasattr(f, "fileno"):
        return None
    try:
        return int(f.fileno())
    except (OSError, ValueError, AttributeError):
        return None


def _pwrite_all(fd: int, b: memoryview, off: int) -> None:
    while len(b):
        n = os.pwrite(fd, b, off)
        if n <= 0:
            raise OSError("short shard write")
        b, off = b[n:], off + n


def _scan_disk_part_pipelined_plan(
    ref,
    name: str,
    limit: int,
    chunk_bytes: int,
    cancel: threading.Event | None,
) -> tuple[int, str]:
    """Overlap disk read with SHA-256 using two reusable chunk buffers (<= 2 * chunk_bytes RAM)."""
    p = Path(ref.path)
    if not p.is_file():
        raise HxFormatError(f"DiskPartRef missing file: {p}")
    buf_sz = min(int(chunk_bytes), max(1, int(limit)))
    free_q: queue.Queue[bytearray] = queue.Queue()
    ready_q: queue.Queue[tuple[bytearray | None, int]] = queue.Queue()
    for _ in range(2):
        free_q.put(bytearray(buf_sz))
    stop = threading.Event()
    err: list[BaseException] = []

    def _reader() -> None:
        try:
            rem = int(ref.nbytes)
            with open(p, "rb") as f:
                if ref.offset:
                    f.seek(int(ref.offset))
                while rem > 0:
                    if stop.is_set() or (cancel is not None and cancel.is_set()):
                        break
                    buf = free_q.get()
                    if stop.is_set() or (cancel is not None and cancel.is_set()):
                        break
                    mv = memoryview(buf)[:min(len(buf), rem)]
                    n = f.readinto(mv)
                    del mv
                    if not n:
                        raise HxFormatError(
                            f"DiskPartRef truncated file {p}: expected {ref.nbytes} bytes at offset {ref.offset}, "
                            f"short by {rem} bytes"
                        )
                    rem -= n
                    ready_q.put((buf, n))
        except BaseException as exc:
            err.append(exc)
        finally:
            ready_q.put((None, 0))

    reader_t = threading.Thread(target=_reader, name=f"fitq-exact-rd-{name[:20]}", daemon=True)
    reader_t.start()
    h = hashlib.sha256()
    count = 0
    try:
        while True:
            buf, n = ready_q.get()
            if buf is None:
                break
            if cancel is not None and cancel.is_set():
                stop.set()
                free_q.put(buf)
                raise _StreamCancelled()
            h.update(memoryview(buf)[:n])
            count += n
            free_q.put(buf)
    except BaseException:
        stop.set()
        free_q.put(bytearray(1))
        raise
    finally:
        stop.set()
        free_q.put(bytearray(1))
        reader_t.join()
    if err:
        raise err[0]
    return count, h.hexdigest()


def _scan_disk_part_pipelined_put(
    ref,
    name: str,
    limit: int,
    dst_fd: int,
    dst_off: int,
    chunk_bytes: int,
    cancel: threading.Event | None,
) -> tuple[int, str]:
    """Overlap disk read, SHA-256, and ``os.pwrite`` using two reusable chunk buffers (<= 2 * chunk_bytes RAM)."""
    p = Path(ref.path)
    if not p.is_file():
        raise HxFormatError(f"DiskPartRef missing file: {p}")
    buf_sz = min(int(chunk_bytes), max(1, int(limit)))
    buf_a = bytearray(buf_sz)
    buf_b = bytearray(buf_sz)
    h = hashlib.sha256()
    count = 0
    rem = int(ref.nbytes)
    cur_off = int(dst_off)

    def _do_write(buf: bytearray, n: int, off: int) -> None:
        _pwrite_all(dst_fd, memoryview(buf)[:n], off)

    with open(p, "rb") as f, ThreadPoolExecutor(max_workers=1) as wex:
        if ref.offset:
            f.seek(int(ref.offset))
        prev_fut = None
        try:
            while rem > 0:
                if cancel is not None and cancel.is_set():
                    raise _StreamCancelled()
                mv_a = memoryview(buf_a)[:min(buf_sz, rem)]
                n = f.readinto(mv_a)
                if not n:
                    del mv_a
                    raise HxFormatError(
                        f"DiskPartRef truncated file {p}: expected {ref.nbytes} bytes at offset {ref.offset}, "
                        f"short by {rem} bytes"
                    )
                if prev_fut is not None:
                    prev_fut.result()
                    prev_fut = None
                prev_fut = wex.submit(_do_write, buf_a, n, cur_off)
                h.update(mv_a[:n])
                del mv_a
                count += n
                cur_off += n
                rem -= n
                buf_a, buf_b = buf_b, buf_a
            if prev_fut is not None:
                prev_fut.result()
                prev_fut = None
        finally:
            if prev_fut is not None:
                try:
                    prev_fut.result()
                except BaseException:
                    pass
    return count, h.hexdigest()


def stream_entry(rec, names) -> dict:
    """The manifest entry of an ``ExactStream``, without its parts and shard."""
    e = dict(kind="exact", shape=list(rec.shape), dtype=rec.dtype or "F32", layer=names.layer_of(rec.name), role=rec.role)
    if rec.block_float is not None:
        e["block_float"] = rec.block_float
    return e


def scan_exact_stream(
    rec,
    names,
    *,
    dst=None,
    dst_fd: int | None = None,
    dst_off: int = 0,
    planned: dict | None = None,
    chunk_bytes: int = 8 << 20,
    pipeline: bool = False,
    cancel: threading.Event | None = None,
) -> tuple[str, dict, dict, str]:
    """Stream-hash (and optionally write to ``dst`` or ``dst_fd`` at ``dst_off``) one ``ExactStream``."""
    from fitq.format.writer import _iter_disk_part_chunks

    writing = (dst is not None) or (dst_fd is not None)
    entry = stream_entry(rec, names)
    limit = part_sizes(entry)["data"]
    if limit <= 0 or any(d <= 0 for d in rec.shape):
        raise HxFormatError(f"{rec.name}: invalid exact shape {rec.shape}")
    if writing:
        if planned is None or dict(entry, dtype=planned["dtype"]) != planned:
            raise HxFormatError(f"{rec.name}: exact stream metadata changed")
        limit = part_sizes(planned)["data"]

    if rec.dtype is not None:
        if rec.source.nbytes != limit or (planned and rec.dtype != planned["dtype"]):
            raise HxFormatError(f"{rec.name}: exact stream extent or dtype changed")
        if pipeline and limit >= _PIPELINE_MIN_BYTES and (not writing or dst_fd is not None):
            if dst_fd is not None:
                count, digest = _scan_disk_part_pipelined_put(
                    rec.source, rec.name, limit, dst_fd, dst_off, chunk_bytes, cancel,
                )
            else:
                count, digest = _scan_disk_part_pipelined_plan(
                    rec.source, rec.name, limit, chunk_bytes, cancel,
                )
        else:
            full = hashlib.sha256()
            count = 0
            cur_off = int(dst_off)
            for buf in _iter_disk_part_chunks(rec.source, chunk_bytes=chunk_bytes):
                if cancel is not None and cancel.is_set():
                    raise _StreamCancelled()
                full.update(buf)
                n = len(buf)
                count += n
                if dst_fd is not None:
                    _pwrite_all(dst_fd, memoryview(buf), cur_off)
                    cur_off += n
                elif dst is not None:
                    dst.write(buf)
                del buf
            digest = full.hexdigest()
        if count != limit:
            raise HxFormatError(f"{rec.name}: wrong exact byte count {count}, expected {limit}")
        return rec.name, entry, part_sizes(entry), digest

    full, narrow = hashlib.sha256(), hashlib.sha256()
    count = 0
    cur_off = int(dst_off)
    eligible = True
    for rows in rec.source():
        if cancel is not None and cancel.is_set():
            raise _StreamCancelled()
        if rows.dtype != torch.float32 or tuple(rows.shape[1:]) != rec.shape[1:]:
            raise HxFormatError(f"{rec.name}: invalid exact row block")
        bf = rows.to(torch.bfloat16)
        eligible = eligible and bool(torch.isfinite(bf).all())
        if not writing:
            full.update(_as_bytes(rows))
            if eligible:
                narrow.update(_as_bytes(bf))
            count += rows.numel() * rows.element_size()
        else:
            buf = _as_bytes(bf if planned["dtype"] == "BF16" else rows)
            count += buf.nbytes
            if count > limit:
                raise HxFormatError(f"{rec.name}: oversized exact stream")
            full.update(buf)
            if dst_fd is not None:
                _pwrite_all(dst_fd, memoryview(buf).cast("B"), cur_off)
                cur_off += buf.nbytes
            else:
                dst.write(buf)
            del buf
        del rows, bf
    if eligible:
        entry["dtype"] = "BF16"
        if not writing:
            full = narrow
    if count != limit:
        raise HxFormatError(f"{rec.name}: wrong exact byte count {count}, expected {limit}")
    return rec.name, entry, part_sizes(entry), full.hexdigest()


def _stream_est_bytes(rec) -> int:
    if rec.dtype is not None and hasattr(rec.source, "nbytes"):
        return int(rec.source.nbytes)
    n = 1
    for d in rec.shape:
        n *= max(1, int(d))
    return n * 2


def plan_exact_streams(
    streams: list,
    names,
    *,
    workers: int | None = None,
    chunk_bytes: int = 8 << 20,
) -> list[tuple[str, dict, dict, str]]:
    """Plan (hash) multiple ``ExactStream``s using bounded worker threads, returning results in input order."""
    if not streams:
        return []
    w = resolve_exact_workers(workers)
    if len(streams) == 1:
        return [scan_exact_stream(streams[0], names, chunk_bytes=chunk_bytes, pipeline=(w >= 2))]
    if w == 1:
        return [scan_exact_stream(rec, names, chunk_bytes=chunk_bytes, pipeline=False) for rec in streams]

    pool_w = min(w, len(streams))
    use_pipeline = (pool_w * 2 <= w)
    # Schedule largest streams first (LPT) to avoid straggler tails; return results in original input order.
    order = sorted(range(len(streams)), key=lambda i: _stream_est_bytes(streams[i]), reverse=True)
    cancel = threading.Event()
    results: list[tuple[str, dict, dict, str] | None] = [None] * len(streams)

    def _run_one(idx: int) -> tuple[int, tuple[str, dict, dict, str]]:
        if cancel.is_set():
            raise _StreamCancelled()
        try:
            return idx, scan_exact_stream(
                streams[idx], names, chunk_bytes=chunk_bytes, pipeline=use_pipeline, cancel=cancel,
            )
        except _StreamCancelled:
            raise
        except BaseException:
            cancel.set()
            raise

    first_err: BaseException | None = None
    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        futs = [ex.submit(_run_one, idx) for idx in order]
        for fut in futs:
            try:
                idx, res = fut.result()
                results[idx] = res
            except _StreamCancelled:
                continue
            except BaseException as exc:
                cancel.set()
                if first_err is None:
                    first_err = exc
    if first_err is not None:
        raise first_err
    return [r for r in results if r is not None]


def put_exact_streams(
    writer,
    streams: list,
    *,
    workers: int | None = None,
    chunk_bytes: int = 8 << 20,
) -> list[str]:
    """Stream-write & SHA-256-verify multiple ``ExactStream``s via ``os.pwrite`` using bounded worker threads."""
    if not streams:
        return []
    w = resolve_exact_workers(workers)
    # Check whether every target shard supports os.pwrite; fall back cleanly to serial file writes otherwise.
    targets: list[tuple[int, int, dict, dict, str]] = []
    can_pwrite = True
    flushed: set[int] = set()
    for rec in streams:
        name = rec.name
        dst, base = writer._dst_for(name)
        fd = try_fileno(dst)
        if fd is None:
            can_pwrite = False
            break
        if fd not in flushed:
            dst.flush()
            flushed.add(fd)
        targets.append((
            fd,
            int(base) + int(writer.offs[name]["data"]),
            writer.entries[name],
            writer.sizes[name],
            writer.hashes[name],
        ))

    if not can_pwrite:
        out_names: list[str] = []
        for rec in streams:
            name = rec.name
            dst, base = writer._dst_for(name)
            dst.seek(int(base) + int(writer.offs[name]["data"]))
            _, entry, sizes, sha = scan_exact_stream(
                rec, writer.names, dst=dst, planned=writer.entries[name], chunk_bytes=chunk_bytes, pipeline=False,
            )
            if (entry, sizes, sha) != (writer.entries[name], writer.sizes[name], writer.hashes[name]):
                raise HxFormatError(f"{name}: exact stream differs from planned bytes")
            writer._put.add(name)
            out_names.append(name)
        return out_names

    if w == 1:
        out_names = []
        for rec, (fd, abs_off, pe, ps, psha) in zip(streams, targets, strict=True):
            _, entry, sizes, sha = scan_exact_stream(
                rec, writer.names, dst_fd=fd, dst_off=abs_off, planned=pe, chunk_bytes=chunk_bytes, pipeline=False,
            )
            if (entry, sizes, sha) != (pe, ps, psha):
                raise HxFormatError(f"{rec.name}: exact stream differs from planned bytes")
            writer._put.add(rec.name)
            out_names.append(rec.name)
        return out_names

    if len(streams) == 1:
        rec = streams[0]
        fd, abs_off, pe, ps, psha = targets[0]
        _, entry, sizes, sha = scan_exact_stream(
            rec, writer.names, dst_fd=fd, dst_off=abs_off, planned=pe, chunk_bytes=chunk_bytes, pipeline=(w >= 2),
        )
        if (entry, sizes, sha) != (pe, ps, psha):
            raise HxFormatError(f"{rec.name}: exact stream differs from planned bytes")
        writer._put.add(rec.name)
        return [rec.name]

    pool_w = min(w, len(streams))
    use_pipeline = (pool_w * 2 <= w)
    order = sorted(range(len(streams)), key=lambda i: _stream_est_bytes(streams[i]), reverse=True)
    cancel = threading.Event()

    def _put_one(idx: int) -> str:
        if cancel.is_set():
            raise _StreamCancelled()
        rec = streams[idx]
        fd, abs_off, pe, ps, psha = targets[idx]
        try:
            _, entry, sizes, sha = scan_exact_stream(
                rec, writer.names, dst_fd=fd, dst_off=abs_off, planned=pe,
                chunk_bytes=chunk_bytes, pipeline=use_pipeline, cancel=cancel,
            )
            if (entry, sizes, sha) != (pe, ps, psha):
                raise HxFormatError(f"{rec.name}: exact stream differs from planned bytes")
            return rec.name
        except _StreamCancelled:
            raise
        except BaseException:
            cancel.set()
            raise

    first_err: BaseException | None = None
    done_ok: set[str] = set()
    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        futs = [ex.submit(_put_one, idx) for idx in order]
        for fut in futs:
            try:
                done_ok.add(fut.result())
            except _StreamCancelled:
                continue
            except BaseException as exc:
                cancel.set()
                if first_err is None:
                    first_err = exc
    if first_err is not None:
        raise first_err
    out_names = [rec.name for rec in streams]
    for name in out_names:
        if name not in done_ok:
            raise HxFormatError(f"{name}: exact stream did not complete")
        writer._put.add(name)
    return out_names
