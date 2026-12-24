# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Single-pass deferred ExactStream planning, streaming write, and singleton-shard dual SHA-256."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import threading
from typing import Any

from fitq.format.exact_stream import (
    _PIPELINE_MIN_BYTES,
    _StreamCancelled,
    _pwrite_all,
    _stream_est_bytes,
    resolve_exact_workers,
    try_fileno,
)
from fitq.format.header import HxFormatError, part_sizes

_ZERO_BLOCK = bytes(64 << 10)


def _feed_zeros(h: "hashlib._Hash", nbytes: int) -> None:
    """Feed ``nbytes`` zero bytes into ``h`` in bounded 64 KiB chunks."""
    rem = int(nbytes)
    if rem < 0:
        raise HxFormatError(f"negative zero-pad span: {rem}")
    zlen = len(_ZERO_BLOCK)
    while rem >= zlen:
        h.update(_ZERO_BLOCK)
        rem -= zlen
    if rem:
        h.update(memoryview(_ZERO_BLOCK)[:rem])


def verify_shard_layout_file(path: Path, lay: dict[str, Any]) -> None:
    """Verify shard extent, exact header prefix bytes, and zero padding spans on disk."""
    header = lay["header_prefix"]
    total = int(lay["total_bytes"])
    with open(path, "rb") as f:
        st_size = os.fstat(f.fileno()).st_size
        if st_size != total:
            raise HxFormatError(f"{path}: shard size {st_size} != expected {total}")
        f.seek(0)
        if f.read(len(header)) != header:
            raise HxFormatError(f"{path}: shard header prefix mismatch")
        for lo, hi, _ in lay["pad_spans"]:
            span = int(hi) - int(lo)
            if span <= 0:
                continue
            f.seek(int(lo))
            rem = span
            while rem > 0:
                take = min(rem, len(_ZERO_BLOCK))
                got = f.read(take)
                if len(got) != take or got != _ZERO_BLOCK[:take]:
                    raise HxFormatError(f"{path}: corrupt zero padding at [{lo}, {hi})")
                rem -= take


def can_defer_exact_stream(rec: Any) -> bool:
    """True when ``rec`` is a fixed-dtype DiskPartRef ExactStream whose size is known in O(1)."""
    from fitq.format.writer import DiskPartRef
    return getattr(rec, "dtype", None) is not None and isinstance(getattr(rec, "source", None), DiskPartRef)


def plan_deferred_exact_stream(rec: Any, names: Any) -> tuple[str, dict[str, Any], dict[str, int]]:
    """Validate and plan a fixed-dtype DiskPartRef ``ExactStream`` in O(1) without reading its payload."""
    if not can_defer_exact_stream(rec):
        raise HxFormatError(f"{rec.name}: deferred exact plan requires fixed-dtype DiskPartRef")
    entry = dict(
        kind="exact",
        shape=list(rec.shape),
        dtype=rec.dtype,
        layer=names.layer_of(rec.name),
        role=rec.role,
    )
    sizes = part_sizes(entry)
    limit = int(sizes["data"])
    if limit <= 0 or any(int(d) <= 0 for d in rec.shape):
        raise HxFormatError(f"{rec.name}: invalid exact shape {rec.shape}")
    if int(rec.source.nbytes) != limit:
        raise HxFormatError(f"{rec.name}: exact stream extent {rec.source.nbytes} != expected {limit}")
    p = Path(rec.source.path)
    if not p.is_file():
        raise HxFormatError(f"DiskPartRef missing file: {p}")
    return rec.name, entry, sizes


def _singleton_shard_layout(writer: Any, name: str) -> tuple[int, dict[str, Any]] | None:
    """Return ``(shard_idx, layout)`` iff ``name`` is the sole tensor in its shard."""
    plan = getattr(writer, "_v2_plan", None)
    if plan is None:
        return None
    si = int(writer.shard_map[name])
    count = sum(1 for idx in writer.shard_map.values() if int(idx) == si)
    if count != 1:
        return None
    if list(writer.sizes[name]) != ["data"]:
        return None
    return si, plan["shard_layouts"][si]


def _stream_disk_part_single_pass_pipelined(
    ref: Any,
    limit: int,
    dst_fd: int,
    dst_off: int,
    chunk_bytes: int,
    *,
    shard_h: "hashlib._Hash | None",
    cancel: threading.Event | None,
) -> tuple[int, str]:
    """Double-buffered pipelined read + ``os.pwrite`` + concurrent tensor/shard SHA-256."""
    p = Path(ref.path)
    if not p.is_file():
        raise HxFormatError(f"DiskPartRef missing file: {p}")
    buf_sz = min(int(chunk_bytes), max(1, int(limit)))
    buf_a = bytearray(buf_sz)
    buf_b = bytearray(buf_sz)
    tensor_h = hashlib.sha256()
    count = 0
    rem = int(ref.nbytes)
    cur_off = int(dst_off)

    def _do_write(buf: bytearray, n: int, off: int) -> None:
        _pwrite_all(dst_fd, memoryview(buf)[:n], off)

    def _do_shard_hash(buf: bytearray, n: int) -> None:
        assert shard_h is not None
        shard_h.update(memoryview(buf)[:n])

    max_bg = 2 if shard_h is not None else 1
    with open(p, "rb") as f, ThreadPoolExecutor(max_workers=max_bg) as bg:
        if ref.offset:
            f.seek(int(ref.offset))
        prev_w = None
        prev_sh = None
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
                if prev_w is not None:
                    prev_w.result()
                    prev_w = None
                if prev_sh is not None:
                    prev_sh.result()
                    prev_sh = None
                prev_w = bg.submit(_do_write, buf_a, n, cur_off)
                if shard_h is not None:
                    prev_sh = bg.submit(_do_shard_hash, buf_a, n)
                tensor_h.update(mv_a[:n])
                del mv_a
                count += n
                cur_off += n
                rem -= n
                buf_a, buf_b = buf_b, buf_a
            if prev_w is not None:
                prev_w.result()
                prev_w = None
            if prev_sh is not None:
                prev_sh.result()
                prev_sh = None
        finally:
            for fut in (prev_w, prev_sh):
                if fut is not None:
                    try:
                        fut.result()
                    except BaseException:
                        pass
    return count, tensor_h.hexdigest()


def stream_put_exact_single_pass(
    rec: Any,
    names: Any,
    *,
    dst: Any = None,
    dst_fd: int | None = None,
    dst_off: int = 0,
    planned: dict[str, Any],
    shard_layout: dict[str, Any] | None = None,
    chunk_bytes: int = 8 << 20,
    pipeline: bool = True,
    cancel: threading.Event | None = None,
) -> tuple[str, dict[str, Any], dict[str, int], str, str | None]:
    """Stream one fixed-dtype ``ExactStream`` to disk in a single pass, computing tensor & optional singleton shard SHA-256."""
    from fitq.format.writer import _iter_disk_part_chunks

    if not can_defer_exact_stream(rec):
        raise HxFormatError(f"{rec.name}: single-pass exact put requires fixed-dtype DiskPartRef")
    entry = dict(
        kind="exact",
        shape=list(rec.shape),
        dtype=rec.dtype,
        layer=names.layer_of(rec.name),
        role=rec.role,
    )
    if entry != planned:
        raise HxFormatError(f"{rec.name}: exact stream metadata changed")
    sizes = part_sizes(planned)
    limit = int(sizes["data"])
    if limit <= 0 or int(rec.source.nbytes) != limit:
        raise HxFormatError(f"{rec.name}: exact stream extent changed ({rec.source.nbytes} != {limit})")

    shard_h: "hashlib._Hash | None" = None
    if shard_layout is not None:
        hdr = shard_layout["header_prefix"]
        total_b = int(shard_layout["total_bytes"])
        if dst_off < len(hdr) or dst_off + limit > total_b:
            raise HxFormatError(f"{rec.name}: invalid singleton shard offset {dst_off}..{dst_off + limit} in {total_b}")
        shard_h = hashlib.sha256(hdr)
        _feed_zeros(shard_h, dst_off - len(hdr))

    if pipeline and limit >= _PIPELINE_MIN_BYTES and dst_fd is not None:
        count, tensor_sha = _stream_disk_part_single_pass_pipelined(
            rec.source, limit, dst_fd, dst_off, chunk_bytes, shard_h=shard_h, cancel=cancel,
        )
    else:
        tensor_h = hashlib.sha256()
        count = 0
        cur_off = int(dst_off)
        for buf in _iter_disk_part_chunks(rec.source, chunk_bytes=chunk_bytes):
            if cancel is not None and cancel.is_set():
                raise _StreamCancelled()
            tensor_h.update(buf)
            if shard_h is not None:
                shard_h.update(buf)
            n = len(buf)
            count += n
            if dst_fd is not None:
                _pwrite_all(dst_fd, memoryview(buf), cur_off)
                cur_off += n
            elif dst is not None:
                dst.write(buf)
            del buf
        tensor_sha = tensor_h.hexdigest()

    if count != limit:
        raise HxFormatError(f"{rec.name}: wrong exact byte count {count}, expected {limit}")

    shard_sha: str | None = None
    if shard_h is not None and shard_layout is not None:
        _feed_zeros(shard_h, int(shard_layout["total_bytes"]) - (dst_off + limit))
        shard_sha = shard_h.hexdigest()

    return rec.name, entry, sizes, tensor_sha, shard_sha


def put_deferred_exact_streams(
    writer: Any,
    streams: list[Any],
    *,
    workers: int | None = None,
    chunk_bytes: int = 8 << 20,
) -> list[str]:
    """Write deferred fixed-dtype ``ExactStream``s once, computing tensor & singleton-shard SHA-256s in-flight."""
    if not streams:
        return []
    w = resolve_exact_workers(workers)
    targets: list[tuple[int | None, Any, int, dict[str, Any], dict[str, int], tuple[int, dict[str, Any]] | None]] = []
    can_pwrite = True
    flushed: set[int] = set()
    for rec in streams:
        name = rec.name
        dst, base = writer._dst_for(name)
        fd = try_fileno(dst)
        if fd is None:
            can_pwrite = False
        elif fd not in flushed:
            dst.flush()
            flushed.add(fd)
        abs_off = int(base) + int(writer.offs[name]["data"])
        singleton = _singleton_shard_layout(writer, name)
        targets.append((fd, dst, abs_off, writer.entries[name], writer.sizes[name], singleton))

    if not can_pwrite or w == 1 or len(streams) == 1:
        use_pipe = can_pwrite and (w >= 2)
        out_names: list[str] = []
        for rec, (fd, dst, abs_off, pe, ps, singleton) in zip(streams, targets, strict=True):
            slay = singleton[1] if singleton is not None else None
            if fd is not None:
                _, entry, sizes, t_sha, s_sha = stream_put_exact_single_pass(
                    rec, writer.names, dst_fd=fd, dst_off=abs_off, planned=pe,
                    shard_layout=slay, chunk_bytes=chunk_bytes, pipeline=use_pipe,
                )
            else:
                dst.seek(abs_off)
                _, entry, sizes, t_sha, s_sha = stream_put_exact_single_pass(
                    rec, writer.names, dst=dst, dst_off=abs_off, planned=pe,
                    shard_layout=slay, chunk_bytes=chunk_bytes, pipeline=False,
                )
            if (entry, sizes) != (pe, ps):
                raise HxFormatError(f"{rec.name}: exact stream differs from planned metadata")
            writer.hashes[rec.name] = t_sha
            if s_sha is not None and singleton is not None:
                writer._precomputed_shard_sha[singleton[0]] = s_sha
            writer._put.add(rec.name)
            out_names.append(rec.name)
        return out_names

    pool_w = min(w, len(streams))
    use_pipeline = (pool_w * 2 <= w)
    order = sorted(range(len(streams)), key=lambda i: _stream_est_bytes(streams[i]), reverse=True)
    cancel = threading.Event()

    def _put_one(idx: int) -> tuple[str, str, tuple[int, str] | None]:
        if cancel.is_set():
            raise _StreamCancelled()
        rec = streams[idx]
        fd, _dst, abs_off, pe, ps, singleton = targets[idx]
        assert fd is not None
        slay = singleton[1] if singleton is not None else None
        try:
            _, entry, sizes, t_sha, s_sha = stream_put_exact_single_pass(
                rec, writer.names, dst_fd=fd, dst_off=abs_off, planned=pe,
                shard_layout=slay, chunk_bytes=chunk_bytes, pipeline=use_pipeline, cancel=cancel,
            )
            if (entry, sizes) != (pe, ps):
                raise HxFormatError(f"{rec.name}: exact stream differs from planned metadata")
            shard_pair = (singleton[0], s_sha) if (s_sha is not None and singleton is not None) else None
            return rec.name, t_sha, shard_pair
        except _StreamCancelled:
            raise
        except BaseException:
            cancel.set()
            raise

    first_err: BaseException | None = None
    done_map: dict[str, tuple[str, tuple[int, str] | None]] = {}
    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        futs = [ex.submit(_put_one, idx) for idx in order]
        for fut in futs:
            try:
                name, t_sha, shard_pair = fut.result()
                done_map[name] = (t_sha, shard_pair)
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
        if name not in done_map:
            raise HxFormatError(f"{name}: exact stream did not complete")
        t_sha, shard_pair = done_map[name]
        writer.hashes[name] = t_sha
        if shard_pair is not None:
            writer._precomputed_shard_sha[shard_pair[0]] = shard_pair[1]
        writer._put.add(name)
    return out_names
