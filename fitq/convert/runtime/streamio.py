# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Host I/O of the conversion's large transient data, kept off the GPUs' critical path via overlapped reads,
pinned host buffers, and asynchronous copy streams.

Hidden-state streams (convert.Stream: [N, S, D] files, two parities): a capture pass reads its input parity's rows in
order and writes the other parity's rows in order.
- punch(path): before a pass rewrites a whole parity file, its blocks are released (Linux fallocate PUNCH_HOLE |
  KEEP_SIZE; elsewhere a no-op). The old pages are neither read back nor kept in the page cache.
- RowReader: a thread reads the next batches with several concurrent preads into host buffers (pinned for a card);
  each batch is copied to the card on a copy stream one batch ahead, and the compute stream waits on its event. The
  pages read are dropped from the page cache (the parity is rewritten by the next layer).
- RowWriter: output rows go card -> pinned host buffer on a copy stream; a writer thread pwrites them; close() waits
  for every write and raises a writer error. A file too large to stay cached (CACHE_SHARE) is written behind: its
  pages are pushed to the disk and dropped, so the cache keeps the recorded calls and the layer weights.
Recorded expert calls (capture.SpilledCalls or a list): calls_on(calls, dev) loads the next calls in a thread, pins
them and copies them to the card one call ahead.
Same values as the memory-mapped path: only the I/O and copies change; the compute and its order are unchanged.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

import torch

PIECE = 4 << 20       # bytes per pread / pwrite call
READ_THREADS = 8      # concurrent preads of one reader (queue depth on the disk)
DEPTH = 3             # host buffers of a reader / writer (two held by the consumer, one in flight)


def _read_threads() -> int:
    """Effective reader-pool width: ``FITQ_READ_THREADS`` overrides ``READ_THREADS`` per host.

    Lets an operator dial reader concurrency down on hosts that need it (small pinned-memory
    budgets, IO contention with other tenants) or up on fast disks. Unset/empty/non-integer/<1
    keeps the stock default byte-for-byte. Note the free-queue buffer COUNT is DEPTH-bound and
    does not scale with this knob; this bounds concurrent piece preads and thread stacks.
    """
    try:
        n = int(os.environ.get("FITQ_READ_THREADS", ""))
    except ValueError:
        return READ_THREADS
    return n if n >= 1 else READ_THREADS

CALLS_AHEAD = 2       # recorded calls loaded ahead of the tap
CACHE_SHARE = 0.25    # a written stream file above this share of the available memory is not kept cached (RowWriter)
_PUNCH = 0x01 | 0x02  # FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE
_END = object()
_IS_HIP = bool(getattr(torch.version, "hip", None))


def _mem_available() -> int:
    """Available host RAM in bytes (cgroup-aware via runner.available_host_ram_bytes); huge fallback elsewhere."""
    from fitq.convert.runner import available_host_ram_bytes
    avail = available_host_ram_bytes(fallback=1 << 62)
    return int(avail) if avail is not None else (1 << 62)


def punch_fd(fd: int, off: int = 0, n: int | None = None) -> bool:
    """Release blocks of open writable descriptor ``fd`` over ``[off, off + n)`` via Linux ``PUNCH_HOLE | KEEP_SIZE``."""
    try:
        fn = ctypes.CDLL(None, use_errno=True).fallocate
    except (OSError, AttributeError):
        return False
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
    n = os.fstat(fd).st_size - off if n is None else n
    if n > 0 and fn(fd, _PUNCH, off, n) != 0:
        e = ctypes.get_errno()
        if e in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL, errno.EBADF, errno.EACCES, errno.EROFS):
            return False
        raise OSError(e, f"fallocate(PUNCH_HOLE) fd={fd}: {os.strerror(e)}")
    return True


def punch(path, off: int = 0, n: int | None = None) -> bool:
    """Releases every block of the file, or of bytes [off, off + n) (its size kept, reads give zeros). False where the
    system or file system has no hole punching (the caller's full rewrite is correct either way)."""
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return False
    try:
        return punch_fd(fd, off, n)
    finally:
        os.close(fd)


def _advise(fd: int, off: int, n: int, what: str) -> None:
    adv = getattr(os, f"POSIX_FADV_{what}", None)
    if adv is not None:
        os.posix_fadvise(fd, off, n, adv)


def _pieces(n: int):
    return [(a, min(n, a + PIECE)) for a in range(0, n, PIECE)]


def _pread_full(fd: int, mv: memoryview, off: int) -> None:
    got = 0
    while got < len(mv):
        k = os.preadv(fd, [mv[got:]], off + got)
        if k == 0:
            raise EOFError(f"stream file ends at byte {off + got}, {len(mv) - got} bytes short")
        got += k


def _pwrite_full(fd: int, mv: memoryview, off: int) -> None:
    put = 0
    while put < len(mv):
        wrote = os.pwritev(fd, [mv[put:]], off + put)
        if wrote <= 0:
            raise OSError("stream write made no progress")
        put += wrote


_POOL: list = []
_POOL_LOCK = threading.Lock()
_HASH_POOL: list = []
_HASH_POOL_LOCK = threading.Lock()

STREAM_DIGEST_PREFIX = "blake2b-4m:"
STREAM_DIGEST_PERSON = b"fitq.stream.b2v1"
STREAM_DIGEST_CHUNK = PIECE  # 4 MiB fixed leaf chunk size (batch-size independent)


def _hash_threads() -> int:
    try:
        avail = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    return min(4, max(1, int(avail)))


def _hash_pool() -> ThreadPoolExecutor:
    """Bounded worker pool for parallel GIL-releasing BLAKE2b-256 chunk digests."""
    with _HASH_POOL_LOCK:
        if not _HASH_POOL:
            _HASH_POOL.append(ThreadPoolExecutor(_hash_threads(), thread_name_prefix="streamhash"))
        return _HASH_POOL[0]


def _blake2b_leaf(chunk: memoryview | bytes | bytearray) -> bytes:
    return hashlib.blake2b(chunk, digest_size=32).digest()


class StreamDigest:
    """Deterministic, batch-size-independent 256-bit parallel BLAKE2b tree digest for transient capture receipts.

    Hashes fixed ``STREAM_DIGEST_CHUNK`` (4 MiB) leaves in parallel across up to 4 threads (releasing the Python GIL
    in C) and folds ordered 32-byte leaf digests plus exact total byte length into a 256-bit BLAKE2b root. Avoids
    single-core SHA-256 throttling on large hidden-state streams (e.g. 25-50 GiB/GPU/layer) while keeping full
    256-bit cryptographic collision/tamper resistance.
    """

    def __init__(self, chunk_size: int = STREAM_DIGEST_CHUNK):
        self._chunk = max(1, int(chunk_size))
        self._root = hashlib.blake2b(digest_size=32, person=STREAM_DIGEST_PERSON)
        self._tail = bytearray()
        self._total = 0

    def update(self, data: bytes | bytearray | memoryview) -> None:
        mv = memoryview(data)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        n = len(mv)
        if n == 0:
            return
        self._total += n
        pos = 0
        cs = self._chunk
        if self._tail:
            need = cs - len(self._tail)
            if n < need:
                self._tail.extend(mv)
                return
            self._tail.extend(mv[:need])
            self._root.update(_blake2b_leaf(self._tail))
            self._tail.clear()
            pos = need
        rem = n - pos
        n_full = rem // cs
        if n_full == 1:
            self._root.update(_blake2b_leaf(mv[pos : pos + cs]))
            pos += cs
        elif n_full > 1:
            chunks = [mv[pos + i * cs : pos + (i + 1) * cs] for i in range(n_full)]
            for leaf in _hash_pool().map(_blake2b_leaf, chunks):
                self._root.update(leaf)
            pos += n_full * cs
        if pos < n:
            self._tail.extend(mv[pos:])

    def hexdigest(self) -> str:
        h = self._root.copy()
        if self._tail:
            h.update(_blake2b_leaf(self._tail))
        h.update(self._total.to_bytes(8, "little"))
        return f"{STREAM_DIGEST_PREFIX}{h.hexdigest()}"


def _pool() -> ThreadPoolExecutor:
    """the process's pool of reader threads for whole files (read_file)"""
    with _POOL_LOCK:
        if not _POOL:
            _POOL.append(ThreadPoolExecutor(_read_threads(), thread_name_prefix="fileread"))
        return _POOL[0]


def read_file(path, scratch: list) -> memoryview:
    """The whole file read with READ_THREADS concurrent preads into scratch[0] (a bytearray, replaced by a larger one
    when the file does not fit; reuse it across files: no fresh pages per file); returns a view of the file's bytes."""
    fd = os.open(path, os.O_RDONLY)
    try:
        n = os.fstat(fd).st_size
        if not scratch or len(scratch[0]) < n:
            scratch[:] = [bytearray(n)]
        mv = memoryview(scratch[0])[:n]
        for f in [_pool().submit(_pread_full, fd, mv[a:b], a) for a, b in _pieces(n)]:
            f.result()
        return mv
    finally:
        os.close(fd)


def _cuda(dev) -> bool:
    return torch.device(dev).type == "cuda"


def _copy_stream(dev) -> torch.cuda.Stream:
    """one copy stream per card per process (reused by every reader / writer)"""
    d = torch.device(dev)
    i = d.index if d.index is not None else torch.cuda.current_device()
    s = _STREAMS.get(i)
    if s is None:
        s = _STREAMS[i] = torch.cuda.Stream(torch.device("cuda", i))
    return s


_STREAMS: dict = {}


def _host(nbytes: int, pin: bool) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=(pin and not _IS_HIP))


def _get(q: queue.Queue, stop: threading.Event):
    """q.get that gives up (None) once stop is set"""
    while True:
        try:
            return q.get(timeout=0.5)
        except queue.Empty:
            if stop.is_set():
                return None


class _ReaderState(str, Enum):
    READY = "ready"
    ITERATING = "iterating"
    CLOSED = "closed"


def _compact_transfer(carry, requested, dev):
    if not requested or carry is None or _IS_HIP:
        return False
    if _cuda(dev):
        from fitq.convert.runtime.compat import mem_get_info
        return mem_get_info(dev)[0] >= 1 << 30
    return torch.device(dev).type == "cpu"


class RowReader:
    """Rows of a stream file (shape [N, S, D], dtype) in batches of bs rows, in order: iterating yields (i0, i1, x, h),
    x = rows i0:i1 on dev (a card: copied ahead on the copy stream, the current stream waits for it; the CPU: a copy of
    h), h = the host rows (valid until the next step; a second copy to the card gives the same bytes). drop: the pages
    read are dropped from the page cache. rows (r0, r1): only those rows, batches from r0 (a capture slice,
    fitq.convert.runtime.capshard); None = all. Capture-only compact transfers omit h."""

    def __init__(self, path, shape, dtype, bs: int, dev, drop: bool = True, rows: tuple | None = None, *, carry=None, compact_io=False, reclaim_consumed: bool = False):
        self.carry = carry
        self.compact = _compact_transfer(carry, compact_io, dev)
        N, S, D = (int(s) for s in shape)
        r0, r1 = (0, N) if rows is None else (int(rows[0]), int(rows[1]))
        if not 0 <= r0 <= r1 <= N:
            raise ValueError(f"RowReader: rows {rows} outside 0..{N}")
        self.shape, self.dtype, self.dev, self.drop = (S, D), dtype, torch.device(dev), drop
        self.rowb = S * D * torch.empty((), dtype=dtype).element_size()
        self.batches = [(i, min(r1, i + bs)) for i in range(r0, r1, bs)]
        self.cuda = _cuda(dev)
        self.reclaim_consumed = bool(reclaim_consumed and len(self.batches) >= 2)
        self.reclaimed_bytes = 0
        if self.reclaim_consumed:
            try:
                self.fd = os.open(path, os.O_RDWR)
            except OSError:
                self.reclaim_consumed = False
                self.fd = os.open(path, os.O_RDONLY)
        else:
            self.fd = os.open(path, os.O_RDONLY)
        if self.reclaim_consumed:
            st_blk = int(getattr(os.fstat(self.fd), "st_blksize", 4096) or 4096)
            self._reclaim_blk = max(4096, st_blk)
            self._reclaim_cursor = ((r0 * self.rowb + self._reclaim_blk - 1) // self._reclaim_blk) * self._reclaim_blk
        else:
            self._reclaim_blk = 4096
            self._reclaim_cursor = 0
        _advise(self.fd, 0, 0, "SEQUENTIAL")
        self.free, self.ready, self.stop = queue.Queue(), queue.Queue(), threading.Event()
        for _ in range(min(DEPTH, len(self.batches))):
            self.free.put(_host(bs * (carry.size if self.compact else self.rowb), self.cuda))
        self.pool = ThreadPoolExecutor(_read_threads(), thread_name_prefix="rowread")
        self._state = _ReaderState.READY
        self.th = threading.Thread(target=self._produce, name="rowreader", daemon=True)
        self.th.start()

    def _produce(self):
        try:
            if self.carry and not self.compact:
                compact = memoryview(bytearray(self.carry.size))
            for i0, i1 in self.batches:
                buf = _get(self.free, self.stop)
                if buf is None:
                    return
                n, off = (i1 - i0) * self.rowb, i0 * self.rowb
                mv = memoryview(buf.numpy())[:n]
                if self.compact:
                    size = self.carry.size
                    for row in range(i0, i1):
                        start = (row - i0) * size
                        data = mv[start:start+size]
                        _pread_full(self.fd, data, row * self.rowb)
                        if data[-32:] != self.carry.digest(row, data[:-32]):
                            raise ValueError("history row digest or generation mismatch")
                elif self.carry:
                    for row in range(i0, i1):
                        _pread_full(self.fd, compact, row * self.rowb)
                        start = (row - i0) * self.rowb
                        self.carry.read(row, compact, mv[start:start+self.rowb])
                else:
                    for f in [self.pool.submit(_pread_full, self.fd, mv[a:b], off + a) for a, b in _pieces(n)]:
                        f.result()
                self.ready.put((i0, i1, buf))
        except BaseException as e:   # noqa: BLE001 - handed to the consumer
            self.ready.put(e)

    def _next(self):
        """the next batch read, its copy to the card issued: (i0, i1, buf, h, x, event) or None after the last"""
        if self._left == 0:
            return None
        self._left -= 1
        got = self.ready.get()
        if isinstance(got, BaseException):
            raise got
        i0, i1, buf = got
        if self.compact:
            x = torch.empty(i1-i0, *self.shape, dtype=self.dtype, device=self.dev)
            if not self.cuda:
                self.carry.transfer(buf, x, writing=False)
                return i0, i1, buf, None, x, None
            cs = _copy_stream(self.dev)
            cs.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(cs):
                self.carry.transfer(buf, x, writing=False)
            x.record_stream(cs)
            ev = torch.cuda.Event()
            ev.record(cs)
            return i0, i1, buf, None, x, ev
        h = buf[:(i1 - i0) * self.rowb].view(self.dtype).view(i1 - i0, *self.shape)
        if not self.cuda:
            return i0, i1, buf, h, h.clone(), None
        if _IS_HIP:
            x = h.to(self.dev)
            torch.cuda.current_stream(self.dev).synchronize()
            return i0, i1, buf, h, x, None
        cur = torch.cuda.current_stream(self.dev)
        cs = _copy_stream(self.dev)
        x = torch.empty(h.shape, dtype=self.dtype, device=self.dev)   # allocated on the compute stream
        cs.wait_stream(cur)                                           # its memory's earlier users are done
        with torch.cuda.stream(cs):
            x.copy_(h, non_blocking=True)
        x.record_stream(cs)
        ev = torch.cuda.Event()
        ev.record(cs)
        return i0, i1, buf, h, x, ev

    def __iter__(self):
        if self._state != _ReaderState.READY:
            raise RuntimeError(f"RowReader.__iter__() in state {self._state.value!r} (single-pass reader)")
        self._state = _ReaderState.ITERATING
        self._left = len(self.batches)
        cur = self._next()
        while cur is not None:
            nxt = self._next()        # the next batch's copy runs while this one is computed
            i0, i1, buf, h, x, ev = cur
            if ev is not None:
                torch.cuda.current_stream(self.dev).wait_event(ev)
            yield i0, i1, x, h
            if ev is not None:
                ev.synchronize()      # its copy is done before the buffer is refilled
            if self.reclaim_consumed and self.fd >= 0:
                hi = ((i1 * self.rowb) // self._reclaim_blk) * self._reclaim_blk
                if hi > self._reclaim_cursor:
                    span = hi - self._reclaim_cursor
                    if punch_fd(self.fd, self._reclaim_cursor, span):
                        self.reclaimed_bytes += span
                        self._reclaim_cursor = hi
                    else:
                        self.reclaim_consumed = False
            if self.drop and self.fd >= 0:
                _advise(self.fd, i0 * self.rowb, (i1 - i0) * self.rowb, "DONTNEED")
            del x, h
            self.free.put(buf)
            cur = nxt

    def close(self):
        if self._state == _ReaderState.CLOSED:
            return
        self._state = _ReaderState.CLOSED
        self.stop.set()
        self.th.join()
        self.pool.shutdown(wait=True)
        if self.fd >= 0:
            fd, self.fd = self.fd, -1
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _WriterState(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    ABORTED = "aborted"


class RowWriter:
    """Writes the rows of a stream file (shape [N, S, D], dtype), the whole file in one pass: the file's blocks are
    released first (punch). put(i0, y): rows i0:i0+len(y); y on a card is copied on the copy stream into a pinned
    buffer (the copy waits for the current stream; y stays allocated until it is done), a CPU y is copied at once;
    a writer thread pwrites the buffer. y of another dtype is converted on the host (y.cpu() then copy_, as the
    assignment into the memory-mapped stream did). close(): every row written (or the writer's error raised).
    A file larger than CACHE_SHARE of the host's available memory (it cannot stay cached until the next layer reads
    it): the rows written are pushed to the disk and dropped from the page cache behind the writer, so the cache keeps
    what is read again (the recorded calls the card workers read, the layer weights).
    rows (r0, r1): this pass writes only those rows (a capture slice, fitq.convert.runtime.capshard; other processes write the
    rest of the file at the same time): only their bytes are punched and dropped; None = the whole file."""

    def __init__(self, path, shape, dtype, bs: int, dev, rows: tuple | None = None, *, carry=None, compact_io=False, compute_digest: bool | None = None):
        self.carry = carry
        self.compact = _compact_transfer(carry, compact_io, dev)
        N, S, D = (int(s) for s in shape)
        r0, r1 = (0, N) if rows is None else (int(rows[0]), int(rows[1]))
        if not 0 <= r0 <= r1 <= N:
            raise ValueError(f"RowWriter: rows {rows} outside 0..{N}")
        self.shape, self.dtype, self.dev = (S, D), dtype, torch.device(dev)
        self.rowb = S * D * torch.empty((), dtype=dtype).element_size()
        self.cuda = _cuda(dev)
        self.span = (0, 0) if rows is None else (r0 * self.rowb, (r1 - r0) * self.rowb)   # (0, 0): the whole file
        want_digest = (rows is not None) if compute_digest is None else bool(compute_digest)
        self.digest = StreamDigest() if (want_digest and carry is None) else None
        self.end_row = r0
        self.punched = punch(path) if rows is None else punch(path, *self.span)
        self.drop = N * self.rowb > CACHE_SHARE * _mem_available()   # the whole file's bytes are written either way
        self.behind: list = []   # (offset, bytes) of the last batches written (drop)
        self.fd = os.open(path, os.O_WRONLY)
        self._state = _WriterState.OPEN
        self.free, self.work, self.stop = queue.Queue(), queue.Queue(), threading.Event()
        self.err: BaseException | None = None
        for _ in range(min(DEPTH, -(-(r1 - r0) // bs))):
            self.free.put(_host(bs * (carry.size if self.compact else self.rowb), self.cuda))
        self.th = threading.Thread(target=self._write, name="rowwriter", daemon=True)
        self.th.start()

    def _write(self):
        try:
            if self.carry and not self.compact:
                compact = memoryview(bytearray(self.carry.size))
            while True:
                it = _get(self.work, self.stop)
                if it is None or it is _END:
                    return
                off, n, buf, ev = it
                if ev is not None:
                    ev.synchronize()
                mv = memoryview(buf.numpy())[:n]
                if self.compact:
                    size = self.carry.size
                    if mv[size-1]:
                        raise ValueError("inconsistent duplicate or nonzero omitted history slot")
                    for k in range(n // self.rowb):
                        data = mv[k*size:(k+1)*size]
                        data[-32:] = self.carry.digest(off // self.rowb + k, data[:-32])
                        _pwrite_full(self.fd, data, off + k*self.rowb)
                elif self.carry:
                    for start in range(0, n, self.rowb):
                        self.carry.write((off+start)//self.rowb, mv[start:start+self.rowb], compact)
                        _pwrite_full(self.fd, compact, off+start)
                else:
                    if self.digest is not None:
                        if off != self.end_row * self.rowb:
                            raise ValueError("non-contiguous capture stream")
                        self.digest.update(mv)
                        self.end_row += n // self.rowb
                    for a, b in _pieces(n):
                        _pwrite_full(self.fd, mv[a:b], off + a)
                self.free.put(buf)
                if self.drop:   # start the writeback of the batch before; drop the one written DEPTH batches ago
                    self.behind.append((off, n))
                    if len(self.behind) > 1:
                        _advise(self.fd, *self.behind[-2], "DONTNEED")
                    if len(self.behind) > DEPTH:
                        _advise(self.fd, *self.behind.pop(0), "DONTNEED")
        except BaseException as e:   # noqa: BLE001 - raised by the next put / close
            self.err = e
            self.stop.set()

    def put(self, i0: int, y: torch.Tensor) -> None:
        if self._state != _WriterState.OPEN:
            raise RuntimeError(f"RowWriter.put() in state {self._state.value!r} (expected 'open')")
        if tuple(y.shape[1:]) != self.shape:
            raise ValueError(f"RowWriter: rows of shape {tuple(y.shape[1:])}, the stream's are {self.shape}")
        n = y.shape[0] * self.rowb
        buf = _get(self.free, self.stop)
        if buf is None or self.err is not None:
            raise RuntimeError("RowWriter: the writer thread failed") from self.err
        h = None if self.compact else buf[:n].view(self.dtype).view(y.shape)
        ev = None
        if y.is_cuda and y.dtype == self.dtype and not _IS_HIP:
            cs = _copy_stream(y.device)
            cs.wait_stream(torch.cuda.current_stream(y.device))
            with torch.cuda.stream(cs):
                if self.compact:
                    self.carry.transfer(buf, y, writing=True)
                else:
                    h.copy_(y, non_blocking=True)
            y.record_stream(cs)
            ev = torch.cuda.Event()
            ev.record(cs)
        else:
            if y.is_cuda:
                torch.cuda.current_stream(y.device).synchronize()
            if self.compact:
                self.carry.transfer(buf, y.cpu().to(self.dtype), writing=True)
            else:
                h.copy_(y.cpu())
        self.work.put((i0 * self.rowb, n, buf, ev))

    def close(self):
        if self._state != _WriterState.OPEN:
            return
        self._state = _WriterState.CLOSED
        if self.th.is_alive():
            self.work.put(_END)
            self.th.join()
        if self.drop and self.err is None and self.fd >= 0:
            _advise(self.fd, *self.span, "DONTNEED")   # the rest's writeback started, clean pages dropped
        if self.fd >= 0:
            fd, self.fd = self.fd, -1
            os.close(fd)
        if self.err is not None:
            raise RuntimeError("RowWriter: the writer thread failed") from self.err

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is not None:    # an error in the pass: stop without waiting for the queued writes (the layer reruns)
            if self._state == _WriterState.OPEN:
                self._state = _WriterState.ABORTED
                self.stop.set()
                self.th.join()
                if self.fd >= 0:
                    fd, self.fd = self.fd, -1
                    os.close(fd)
            return
        self.close()


def stream_reader(st, par: int, bs: int, dev, rows: tuple | None = None, *, drop: bool = True, generation=None, compact_io=False, reclaim_consumed: bool = False) -> RowReader:
    """RowReader over parity par of a convert.Stream (rows: RowReader's; drop: evict pages from page cache)"""
    t = st.h[par]
    return RowReader(st.path(par), t.shape, t.dtype, bs, dev, drop=drop, rows=rows,
                     carry=getattr(st, "carry", {}).get(generation), compact_io=compact_io,
                     reclaim_consumed=reclaim_consumed)


def stream_writer(st, par: int, bs: int, dev, rows: tuple | None = None, *, generation=None, compact_io=False, compute_digest: bool | None = None) -> RowWriter:
    """RowWriter of parity par of a convert.Stream (every row of it, or of rows (r0, r1), is written by the pass)"""
    t = st.h[par]
    return RowWriter(st.path(par), t.shape, t.dtype, bs, dev, rows=rows,
                     carry=getattr(st, "carry", {}).get(generation), compact_io=compact_io,
                     compute_digest=compute_digest)


def _pin(t, pool_slot: dict | None = None, idx: int = 0):
    """a host tensor in pinned memory (same values and layout), reusing ``pool_slot[idx]`` when shape/dtype match."""
    if t is None or not t.is_contiguous():
        return t
    if pool_slot is not None:
        p = pool_slot.get(idx)
        if p is not None and p.shape == t.shape and p.dtype == t.dtype:
            p.copy_(t)
            return p
    p = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    p.copy_(t)
    if pool_slot is not None:
        pool_slot[idx] = p
    return p


def calls_on(calls, dev):
    """The recorded calls (a list or capture.SpilledCalls) in order, every element on dev with t.to(dev)'s values,
    dtype and layout. A card: a thread loads (and verifies) the next calls into a recycled pinned ring buffer, and
    each call's copies run on the copy stream one call ahead of its use (the current stream waits for them)."""
    cuda = _cuda(dev)
    dev = torch.device(dev)
    q: queue.Queue = queue.Queue(maxsize=CALLS_AHEAD)
    n_slots = CALLS_AHEAD + 2
    free_slots: queue.Queue = queue.Queue()
    for si in range(n_slots):
        free_slots.put((si, {}))
    stop = threading.Event()

    def load():
        try:
            for c in calls:
                if cuda and not _IS_HIP:
                    slot = None
                    while not stop.is_set():
                        try:
                            slot = free_slots.get(timeout=0.5)
                            break
                        except queue.Empty:
                            pass
                    if stop.is_set():
                        return
                    _si, sbuf = slot
                    pinned = tuple(_pin(t, sbuf, ti) for ti, t in enumerate(c))
                    item = (pinned, slot)
                else:
                    item = (c, None)
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    return
            q.put(_END)
        except BaseException as e:   # noqa: BLE001 - handed to the consumer
            q.put(e)

    def h2d():
        item = q.get()
        if item is _END:
            return None
        if isinstance(item, BaseException):
            raise item
        c, slot = item
        if not cuda:
            return c, None, None
        if _IS_HIP:
            out = tuple(None if t is None else t.to(dev) for t in c)
            torch.cuda.current_stream(dev).synchronize()
            return out, None, None
        cur, cs = torch.cuda.current_stream(dev), _copy_stream(dev)
        with torch.cuda.stream(cs):
            out = [None if t is None else torch.empty_like(t, device=dev) for t in c]   # allocated on cs: no wait on cur
            for o, t in zip(out, c):
                if o is not None:
                    o.copy_(t, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(cs)
        return tuple(out), ev, slot

    th = threading.Thread(target=load, name="callsloader", daemon=True)
    th.start()
    try:
        cur = h2d()
        while cur is not None:
            nxt = h2d()
            c, ev, slot = cur
            if ev is not None:
                cur_s = torch.cuda.current_stream(dev)
                cur_s.wait_event(ev)
                for t in c:
                    if t is not None:
                        t.record_stream(cur_s)
                if slot is not None:
                    ev.synchronize()
                    free_slots.put(slot)
            yield c
            cur = nxt
    finally:
        stop.set()
        while th.is_alive():   # unblock a loader waiting on a full queue
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                free_slots.put_nowait((0, {}))
            except Exception:
                pass
            th.join(timeout=0.1)


def _call_tuple_bytes(call: tuple) -> int:
    total = 0
    for t in call:
        if t is not None:
            total += int(t.numel()) * int(t.element_size())
    return total


def _cuda_mem_budget(dev: torch.device) -> tuple[int, int]:
    """Return ``(avail_bytes, total_bytes)`` on ``dev`` (including PyTorch allocator free headroom)."""
    from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info

    try:
        free_b, total_b = _cap_mem_get_info(dev)
        cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
        return int(free_b) + cached_free, int(total_b)
    except Exception:
        return 0, 0


def _estimate_calls_total_bytes(calls) -> int | None:
    """Fast O(shards) upfront byte estimate for ``calls`` so DeviceCallCache skips uncacheable streams without allocating."""
    shards = getattr(calls, "shards", None)
    if isinstance(shards, (list, tuple)) and shards:
        tot = 0
        for s in shards:
            if isinstance(s, dict) and isinstance(s.get("bytes"), (int, float)):
                tot += int(s["bytes"])
            else:
                return None
        return tot if tot > 0 else None
    if isinstance(calls, (list, tuple)) and calls:
        tot = 0
        for c in calls:
            if isinstance(c, (list, tuple)):
                tot += _call_tuple_bytes(c)
            else:
                return None
        return tot if tot > 0 else None
    return None


class DeviceCallCache:
    """Layer-scoped VRAM-guarded device cache for ``calls_on(calls, dev)``.

    On the first pass over a layer's recorded calls, caches the on-device call tuples as ``calls_on``
    delivers them whenever live VRAM headroom stays safely above ``min_free_bytes`` and total cached
    bytes stay within ``max_cache_bytes``. If VRAM is tight at any point, drops the partial cache
    immediately and streams the rest normally. Every yielded tensor is 0-bit identical to ``calls_on``.
    Call ``clear()`` (or use as a context manager) as soon as the layer's taps finish.
    """

    def __init__(
        self,
        dev,
        *,
        min_free_bytes: int | None = None,
        max_cache_bytes: int | None = None,
        enabled: bool | None = None,
    ):
        self.dev = torch.device(dev)
        env_on = os.environ.get("FITQ_CALL_CACHE", "1").strip().lower() not in ("0", "false", "off", "no")
        self.enabled = bool(self.dev.type == "cuda" and env_on and (True if enabled is None else enabled))
        self._min_free_bytes = None if min_free_bytes is None else max(0, int(min_free_bytes))
        self._max_cache_bytes = None if max_cache_bytes is None else max(0, int(max_cache_bytes))
        self._items: list[tuple] = []
        self._bytes: int = 0
        self._ready: bool = False
        self._source_id: int | None = None
        self.hits: int = 0
        self.misses: int = 0
        self.aborted: bool = False

    @property
    def cached_bytes(self) -> int:
        return self._bytes

    @property
    def ready(self) -> bool:
        return self._ready

    def clear(self) -> None:
        self._items.clear()
        self._bytes = 0
        self._ready = False
        self._source_id = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.clear()

    def iter_calls(self, calls):
        """Yield on-device call tuples for ``calls``, populating or reusing the VRAM-guarded cache."""
        if not self.enabled or not _cuda(self.dev):
            yield from calls_on(calls, self.dev)
            return
        src_id = id(calls)
        if self._ready and self._source_id == src_id:
            self.hits += 1
            yield from self._items
            return
        if self._source_id is not None and self._source_id != src_id:
            self.clear()
        self.misses += 1
        avail_b, total_b = _cuda_mem_budget(self.dev)
        min_free = self._min_free_bytes if self._min_free_bytes is not None else max(8 << 30, int(0.18 * total_b))
        max_cap = self._max_cache_bytes if self._max_cache_bytes is not None else int(0.25 * total_b)
        budget = min(max_cap, max(0, avail_b - min_free))
        est_total = _estimate_calls_total_bytes(calls)
        if budget <= 0 or (est_total is not None and est_total > budget):
            self.enabled = False
            self.aborted = True
            yield from calls_on(calls, self.dev)
            return
        caching = True
        collected: list[tuple] = []
        collected_bytes = 0
        completed = False
        try:
            for c in calls_on(calls, self.dev):
                if caching:
                    cb = _call_tuple_bytes(c)
                    live_avail, _ = _cuda_mem_budget(self.dev)
                    if collected_bytes + cb <= budget and live_avail >= min_free + cb:
                        collected.append(c)
                        collected_bytes += cb
                    else:
                        collected.clear()
                        collected_bytes = 0
                        caching = False
                        self.enabled = False
                        self.aborted = True
                yield c
            completed = True
        finally:
            if completed and caching:
                self._items = collected
                self._bytes = collected_bytes
                self._source_id = src_id
                self._ready = True
            else:
                collected.clear()
