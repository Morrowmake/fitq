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
import mmap
import os
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

import torch

PIECE = 4 << 20       # bytes per pread / pwrite call
READ_THREADS = 8      # concurrent preads of one reader (queue depth on the disk)
WRITE_THREADS = 4     # cap on concurrent pwrites of one writer (bounded by CPU affinity)
DEPTH = 3             # host buffers of a reader / writer (two held by the consumer, one in flight)


def _read_threads(stock: int = READ_THREADS) -> int:
    """Effective reader-pool width: ``FITQ_READ_THREADS`` overrides the pool's ``stock`` width per host.

    Lets an operator dial reader concurrency down on hosts that need it (small pinned-memory
    budgets, IO contention with other tenants) or up on fast disks. Unset/empty/non-integer/<1
    keeps the stock default byte-for-byte. Note the free-queue buffer COUNT is DEPTH-bound and
    does not scale with this knob; this bounds concurrent piece preads and thread stacks.
    """
    try:
        n = int(os.environ.get("FITQ_READ_THREADS", ""))
    except ValueError:
        return stock
    return n if n >= 1 else stock


def _avail_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, int(os.cpu_count() or 1))


def _write_threads() -> int:
    """Effective writer-pool width for parallel disjoint ``pwrite`` calls, bounded by CPU affinity."""
    raw = os.environ.get("FITQ_WRITE_THREADS", "").strip()
    if raw:
        try:
            n = int(raw)
            if n >= 1:
                return n
        except ValueError:
            pass
    avail = _avail_cpus()
    return min(WRITE_THREADS, max(1, avail // 2))


def compute_valid_seq_lens(valid_mask: torch.Tensor | None, seq_len: int) -> list[int] | None:
    """Return per-row active prefix lengths ``S_eff`` (``0 <= s <= seq_len``) from bool ``valid_mask[N, S]``.

    Returns ``None`` when ``valid_mask`` is ``None`` or every row uses the full ``seq_len`` (no trimming).
    """
    if valid_mask is None:
        return None
    vm = valid_mask.detach().to(device="cpu", dtype=torch.bool)
    if vm.ndim != 2 or int(vm.shape[1]) != int(seq_len):
        raise ValueError(f"compute_valid_seq_lens: expected [N, {seq_len}] mask, got {tuple(vm.shape)}")
    S = int(seq_len)
    if S == 0 or bool(vm.all().item()):
        return None
    # Active prefix length per row = 1 + last True column index (0 when a row has no valid tokens).
    rev = vm.flip(dims=(1,))
    has_any = rev.any(dim=1)
    first_from_end = rev.to(dtype=torch.int64).argmax(dim=1)
    lens = torch.where(has_any, S - first_from_end, torch.zeros_like(first_from_end)).tolist()
    return None if all(l == S for l in lens) else [int(l) for l in lens]


def stream_valid_seq_lens(st, *, align: int = 64) -> list[int] | None:
    """Return cached ``align``-rounded active sequence lengths per row for ``st``, or ``None`` if full-width.

    Matches ``compute_trimmed_seq_len(..., align=align)`` so trimmed ``RowReader`` / ``RowWriter`` I/O
    transfers, hashes, and stores only active prefix tokens (0-bit exact for causal models).
    """
    if os.environ.get("FITQ_TRIM_PAD", "1").strip().lower() in _TMPFS_DISABLED:
        return None
    vm = getattr(st, "valid_mask", None)
    if vm is None or not hasattr(st, "h"):
        return None
    S = int(st.h[0].shape[1])
    al = max(1, int(align))
    cache = getattr(st, "_fitq_valid_seq_lens_cache", None)
    key = (id(vm), S, al)
    if isinstance(cache, tuple) and len(cache) == 2 and cache[0] == key:
        return cache[1]
    raw = compute_valid_seq_lens(vm, S)
    if raw is None:
        out = None
    else:
        aligned = [0 if l <= 0 else min(S, ((l + al - 1) // al) * al) for l in raw]
        out = None if all(l == S for l in aligned) else aligned
    try:
        st._fitq_valid_seq_lens_cache = (key, out)
    except Exception:
        pass
    return out


def digest_stream_rows(
    path,
    r0: int,
    r1: int,
    row_bytes: int,
    tok_bytes: int,
    want: str,
    *,
    seq_lens: list[int] | None = None,
) -> str | None:
    """Recompute the committed receipt digest over rows ``[r0, r1)`` (full-row or ``seq_lens``-trimmed)."""
    from pathlib import Path as _Path

    h = StreamDigest.from_receipt(want)
    use_stream_tree = h is not None
    if h is None:
        h = hashlib.sha256()
    read_chunk = (32 << 20) if use_stream_tree else (4 << 20)
    with _Path(path).open("rb") as f:
        if seq_lens is None:
            f.seek(int(r0) * int(row_bytes))
            left = (int(r1) - int(r0)) * int(row_bytes)
            while left > 0:
                data = f.read(min(left, read_chunk))
                if not data:
                    return None
                h.update(data)
                left -= len(data)
        else:
            for row in range(int(r0), int(r1)):
                left = int(seq_lens[row]) * int(tok_bytes)
                if left <= 0:
                    continue
                f.seek(row * int(row_bytes))
                while left > 0:
                    data = f.read(min(left, read_chunk))
                    if not data:
                        return None
                    h.update(data)
                    left -= len(data)
    return h.hexdigest()

CALLS_AHEAD = 2       # recorded calls loaded ahead of the tap
CACHE_SHARE = 0.25    # a written stream file above this share of the available memory is not kept cached (RowWriter)
_PUNCH = 0x01 | 0x02  # FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE
_TMPFS_MAGIC = 0x01021994
_TMPFS_DISABLED = frozenset({"0", "off", "false", "no"})
_TMPFS_WARM_MIN_BYTES = 64 << 20  # only skip hole-punching on large (>= 64 MiB) tmpfs streams
_END = object()


def _tmpfs_mmap_enabled() -> bool:
    return os.environ.get("FITQ_TMPFS_MMAP", "1").strip().lower() not in _TMPFS_DISABLED


def is_tmpfs_fd(fd: int) -> bool:
    """True on Linux when open descriptor ``fd`` resides on a ``tmpfs`` filesystem (e.g. ``/dev/shm``)."""
    if not sys.platform.startswith("linux") or fd < 0:
        return False
    try:
        fn = ctypes.CDLL(None, use_errno=True).fstatfs
        fn.argtypes = [ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        buf = (ctypes.c_long * 16)()
        if fn(int(fd), buf) != 0:
            return False
        return int(buf[0]) == _TMPFS_MAGIC
    except (OSError, AttributeError):
        return False


def is_tmpfs_path(path) -> bool:
    """True on Linux when ``path`` resides on a ``tmpfs`` filesystem."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        return is_tmpfs_fd(fd)
    finally:
        os.close(fd)


def tmpfs_keep_warm(path_or_fd, extra_bytes: int, *, min_bytes: int = _TMPFS_WARM_MIN_BYTES) -> bool:
    """True when a large ``tmpfs`` stream has ample ``/dev/shm`` AND cgroup RAM headroom to keep pages warm.

    Skipping ``fallocate(PUNCH_HOLE)`` on large (>= 64 MiB) roomy ``tmpfs`` streams eliminates per-layer
    4 KiB page zero-fault storms and ``inode->i_rwsem`` serialization across multi-GPU capture slices,
    while automatically falling back to hole-punching whenever ``tmpfs`` or cgroup RAM headroom is tight.
    """
    if not _tmpfs_mmap_enabled() or int(extra_bytes) < int(min_bytes):
        return False
    if isinstance(path_or_fd, int):
        if not is_tmpfs_fd(path_or_fd):
            return False
        try:
            stv = os.fstatvfs(path_or_fd)
        except OSError:
            return False
    else:
        if not is_tmpfs_path(path_or_fd):
            return False
        try:
            stv = os.statvfs(path_or_fd)
        except OSError:
            return False
    total = int(stv.f_blocks) * int(stv.f_frsize)
    avail = int(stv.f_bavail) * int(stv.f_frsize)
    need = max(8 << 30, 3 * max(1, int(extra_bytes)))
    if not (total > 0 and avail >= need and (avail / total) >= 0.30):
        return False
    return _mem_available() >= need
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

try:
    import xxhash as _XXHASH
except ImportError:
    _XXHASH = None

STREAM_DIGEST_PREFIX_XXH3 = "xxh3-128-4m:"
STREAM_DIGEST_PREFIX_BLAKE2B = "blake2b-4m:"
STREAM_DIGEST_PREFIX = STREAM_DIGEST_PREFIX_XXH3 if _XXHASH is not None else STREAM_DIGEST_PREFIX_BLAKE2B
STREAM_DIGEST_PREFIXES = (STREAM_DIGEST_PREFIX_XXH3, STREAM_DIGEST_PREFIX_BLAKE2B)
STREAM_DIGEST_PERSON = b"fitq.stream.b2v1"
STREAM_DIGEST_PERSON_XXH3 = b"fitq.stream.xxv1"
STREAM_DIGEST_CHUNK = PIECE  # 4 MiB fixed leaf chunk size (batch-size independent)


def _hash_threads() -> int:
    return min(4, _avail_cpus())


def _hash_pool() -> ThreadPoolExecutor:
    """Bounded worker pool for parallel GIL-releasing chunk digests."""
    with _HASH_POOL_LOCK:
        if not _HASH_POOL:
            _HASH_POOL.append(ThreadPoolExecutor(_hash_threads(), thread_name_prefix="streamhash"))
        return _HASH_POOL[0]


def _blake2b_leaf(chunk: memoryview | bytes | bytearray) -> bytes:
    return hashlib.blake2b(chunk, digest_size=32).digest()


def _xxh3_128_leaf(chunk: memoryview | bytes | bytearray) -> bytes:
    if _XXHASH is None:
        raise RuntimeError("xxh3_128 stream digest requested but 'xxhash' is not installed")
    return _XXHASH.xxh3_128_digest(chunk)


class StreamDigest:
    """Deterministic, batch-size-independent tree digest for transient capture receipts.

    Hashes fixed ``STREAM_DIGEST_CHUNK`` (4 MiB) leaves in parallel across up to 4 threads (releasing the Python GIL
    in C) using ``xxhash.xxh3_128`` when installed (prefix ``xxh3-128-4m:``) or ``hashlib.blake2b`` fallback
    (prefix ``blake2b-4m:``), and folds ordered leaf digests plus exact total byte length into a 256-bit BLAKE2b root.
    The digest algorithm is explicitly recorded in the receipt prefix so cross-environment verification never
    silently mismatches.
    """

    def __init__(self, chunk_size: int = STREAM_DIGEST_CHUNK, *, algo: str | None = None):
        self._chunk = max(1, int(chunk_size))
        eff_algo = ("xxh3_128" if _XXHASH is not None else "blake2b") if algo is None else str(algo)
        if eff_algo == "xxh3_128":
            if _XXHASH is None:
                raise RuntimeError("StreamDigest: algo='xxh3_128' requested but 'xxhash' is not installed")
            self.algo = "xxh3_128"
            self.prefix = STREAM_DIGEST_PREFIX_XXH3
            self._leaf_fn = _xxh3_128_leaf
            self._root = hashlib.blake2b(digest_size=32, person=STREAM_DIGEST_PERSON_XXH3)
        elif eff_algo == "blake2b":
            self.algo = "blake2b"
            self.prefix = STREAM_DIGEST_PREFIX_BLAKE2B
            self._leaf_fn = _blake2b_leaf
            self._root = hashlib.blake2b(digest_size=32, person=STREAM_DIGEST_PERSON)
        else:
            raise ValueError(f"StreamDigest: unknown algo {eff_algo!r} (expected 'xxh3_128' or 'blake2b')")
        self._tail = bytearray()
        self._total = 0

    @classmethod
    def from_receipt(cls, receipt: str | None, *, chunk_size: int = STREAM_DIGEST_CHUNK) -> "StreamDigest | None":
        """Instantiate a ``StreamDigest`` matching the algorithm header recorded in ``receipt`` (or ``None`` for legacy SHA-256)."""
        if not isinstance(receipt, str):
            return None
        if receipt.startswith(STREAM_DIGEST_PREFIX_XXH3):
            return cls(chunk_size=chunk_size, algo="xxh3_128")
        if receipt.startswith(STREAM_DIGEST_PREFIX_BLAKE2B):
            return cls(chunk_size=chunk_size, algo="blake2b")
        return None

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
        leaf_fn = self._leaf_fn
        if self._tail:
            need = cs - len(self._tail)
            if n < need:
                self._tail.extend(mv)
                return
            self._tail.extend(mv[:need])
            self._root.update(leaf_fn(self._tail))
            self._tail.clear()
            pos = need
        rem = n - pos
        n_full = rem // cs
        if n_full == 1:
            self._root.update(leaf_fn(mv[pos : pos + cs]))
            pos += cs
        elif n_full > 1:
            chunks = [mv[pos + i * cs : pos + (i + 1) * cs] for i in range(n_full)]
            for leaf in _hash_pool().map(leaf_fn, chunks):
                self._root.update(leaf)
            pos += n_full * cs
        if pos < n:
            self._tail.extend(mv[pos:])

    def hexdigest(self) -> str:
        h = self._root.copy()
        if self._tail:
            h.update(self._leaf_fn(self._tail))
        h.update(self._total.to_bytes(8, "little"))
        return f"{self.prefix}{h.hexdigest()}"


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


def _stream_pin_enabled() -> bool:
    return os.environ.get("FITQ_STREAM_PIN", "1").strip().lower() not in _TMPFS_DISABLED


def release_pinned_cache() -> None:
    """Release freed pinned host buffers from PyTorch CachingHostAllocator back to the OS."""
    fn = getattr(torch._C, "_host_emptyCache", None)
    if fn is not None:
        try:
            fn()
        except Exception:
            pass


def _drain_queue(q: queue.Queue) -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


def _host(nbytes: int, pin: bool) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=(pin and not _IS_HIP and _stream_pin_enabled()))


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

    def __init__(self, path, shape, dtype, bs: int, dev, drop: bool = True, rows: tuple | None = None, *, carry=None, compact_io=False, reclaim_consumed: bool = False, seq_lens=None):
        self.carry = carry
        self.compact = _compact_transfer(carry, compact_io, dev)
        N, S, D = (int(s) for s in shape)
        r0, r1 = (0, N) if rows is None else (int(rows[0]), int(rows[1]))
        if not 0 <= r0 <= r1 <= N:
            raise ValueError(f"RowReader: rows {rows} outside 0..{N}")
        self.shape, self.dtype, self.dev, self.drop = (S, D), dtype, torch.device(dev), drop
        self._tok_bytes = D * torch.empty((), dtype=dtype).element_size()
        self.rowb = S * self._tok_bytes
        self.seq_lens: list[int] | None = None
        if seq_lens is not None and carry is None:
            sl = [int(v) for v in (seq_lens.tolist() if isinstance(seq_lens, torch.Tensor) else seq_lens)]
            if len(sl) != N or any(v < 0 or v > S for v in sl):
                raise ValueError(f"RowReader: seq_lens must have length {N} with values in 0..{S}")
            if any(v < S for v in sl[r0:r1]):
                self.seq_lens = sl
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
        self._is_tmpfs = is_tmpfs_fd(self.fd)
        if self._is_tmpfs:
            self.drop = False
        if self.reclaim_consumed:
            st_blk = int(getattr(os.fstat(self.fd), "st_blksize", 4096) or 4096)
            self._reclaim_blk = max(4096, st_blk)
            self._reclaim_cursor = ((r0 * self.rowb + self._reclaim_blk - 1) // self._reclaim_blk) * self._reclaim_blk
        else:
            self._reclaim_blk = 4096
            self._reclaim_cursor = 0
        if not self._is_tmpfs:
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
                s_eff = self.shape[0]
                if self.seq_lens is not None:
                    s_eff = max((self.seq_lens[r] for r in range(i0, i1)), default=0)
                    batch_rowb = s_eff * self._tok_bytes
                    n = (i1 - i0) * batch_rowb
                    mv = memoryview(buf.numpy())[:n]
                    futs = []
                    for k, row in enumerate(range(i0, i1)):
                        row_len_b = self.seq_lens[row] * self._tok_bytes
                        dst0 = k * batch_rowb
                        if row_len_b > 0:
                            src0 = row * self.rowb
                            for a, b in _pieces(row_len_b):
                                futs.append(self.pool.submit(_pread_full, self.fd, mv[dst0 + a : dst0 + b], src0 + a))
                        if row_len_b < batch_rowb:
                            mv[dst0 + row_len_b : dst0 + batch_rowb] = bytes(batch_rowb - row_len_b)
                    for f in futs:
                        f.result()
                    self.ready.put((i0, i1, buf, s_eff))
                    continue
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
                self.ready.put((i0, i1, buf, s_eff))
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
        i0, i1, buf, s_eff = got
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
        eff_rowb = s_eff * self._tok_bytes
        eff_shape = (s_eff, self.shape[1])
        h = buf[:(i1 - i0) * eff_rowb].view(self.dtype).view(i1 - i0, *eff_shape)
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
        _drain_queue(self.free)
        _drain_queue(self.ready)
        if self.cuda:
            release_pinned_cache()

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

    def __init__(self, path, shape, dtype, bs: int, dev, rows: tuple | None = None, *, carry=None, compact_io=False, compute_digest: bool | None = None, write_threads: int | None = None, seq_lens=None):
        self.carry = carry
        self.compact = _compact_transfer(carry, compact_io, dev)
        N, S, D = (int(s) for s in shape)
        r0, r1 = (0, N) if rows is None else (int(rows[0]), int(rows[1]))
        if not 0 <= r0 <= r1 <= N:
            raise ValueError(f"RowWriter: rows {rows} outside 0..{N}")
        self.shape, self.dtype, self.dev = (S, D), dtype, torch.device(dev)
        self._tok_bytes = D * torch.empty((), dtype=dtype).element_size()
        self.rowb = S * self._tok_bytes
        self.seq_lens: list[int] | None = None
        if seq_lens is not None and carry is None:
            sl = [int(v) for v in (seq_lens.tolist() if isinstance(seq_lens, torch.Tensor) else seq_lens)]
            if len(sl) != N or any(v < 0 or v > S for v in sl):
                raise ValueError(f"RowWriter: seq_lens must have length {N} with values in 0..{S}")
            if any(v < S for v in sl[r0:r1]):
                self.seq_lens = sl
        self.cuda = _cuda(dev)
        self.span = (0, 0) if rows is None else (r0 * self.rowb, (r1 - r0) * self.rowb)   # (0, 0): the whole file
        want_digest = (rows is not None) if compute_digest is None else bool(compute_digest)
        self.digest = StreamDigest() if (want_digest and carry is None) else None
        self.end_row = r0
        self._mm: mmap.mmap | None = None
        self._mm_mv: memoryview | None = None
        self._mm_base: int = 0
        self._is_tmpfs = is_tmpfs_path(path)
        keep_warm = self._is_tmpfs and tmpfs_keep_warm(path, N * self.rowb)
        self.punched = False if keep_warm else (punch(path) if rows is None else punch(path, *self.span))
        self.drop = False if self._is_tmpfs else (N * self.rowb > CACHE_SHARE * _mem_available())
        self.behind: list = []   # (offset, bytes) of the last batches written (drop)
        use_mmap = bool(self._is_tmpfs and _tmpfs_mmap_enabled() and (r1 > r0) and self.rowb > 0)
        if use_mmap:
            try:
                self.fd = os.open(path, os.O_RDWR)
            except OSError:
                use_mmap = False
                self.fd = os.open(path, os.O_WRONLY)
        else:
            self.fd = os.open(path, os.O_WRONLY)
        if use_mmap:
            span_off = r0 * self.rowb
            span_len = (r1 - r0) * self.rowb
            page = mmap.ALLOCATIONGRANULARITY
            mm_off = (span_off // page) * page
            mm_len = (span_off - mm_off) + span_len
            try:
                if os.fstat(self.fd).st_size >= mm_off + mm_len:
                    self._mm = mmap.mmap(self.fd, mm_len, access=mmap.ACCESS_WRITE, offset=mm_off)
                    self._mm_mv = memoryview(self._mm)
                    self._mm_base = mm_off
            except OSError:
                self._mm = None
                self._mm_mv = None
                self._mm_base = 0
        self._state = _WriterState.OPEN
        wt = _write_threads() if write_threads is None else max(1, int(write_threads))
        # Lock-free tmpfs mmap writes need no per-slice thread pool unless packing non-compact carry rows.
        need_pool = wt > 1 and (self._mm_mv is None or (self.carry is not None and not self.compact))
        self._write_pool = ThreadPoolExecutor(wt, thread_name_prefix="rowwrite") if need_pool else None
        self.free, self.work, self.stop = queue.Queue(), queue.Queue(), threading.Event()
        self.err: BaseException | None = None
        for _ in range(min(DEPTH, -(-(r1 - r0) // bs))):
            self.free.put(_host(bs * (carry.size if self.compact else self.rowb), self.cuda))
        self.th = threading.Thread(target=self._write, name="rowwriter", daemon=True)
        self.th.start()

    def _write_one(self, mv: memoryview, off: int) -> None:
        if self._mm_mv is not None:
            rel = off - self._mm_base
            self._mm_mv[rel : rel + len(mv)] = mv
            return
        _pwrite_full(self.fd, mv, off)

    def _pwrite_disjoint(self, jobs: list[tuple[memoryview, int]]) -> None:
        if not jobs:
            return
        if self._mm_mv is not None:
            for mv, off in jobs:
                rel = off - self._mm_base
                self._mm_mv[rel : rel + len(mv)] = mv
            return
        if self._write_pool is not None and len(jobs) > 1:
            futs = [self._write_pool.submit(_pwrite_full, self.fd, mv, off) for mv, off in jobs]
            for f in futs:
                f.result()
        else:
            for mv, off in jobs:
                _pwrite_full(self.fd, mv, off)

    def _write(self):
        try:
            if self.carry and not self.compact:
                compact = memoryview(bytearray(self.carry.size))
            while True:
                it = _get(self.work, self.stop)
                if it is None or it is _END:
                    return
                if len(it) == 4:
                    off, n, buf, ev = it
                    s_batch = self.shape[0]
                    n_rows = n // self.rowb if self.rowb else 0
                else:
                    off, n, buf, ev, s_batch, n_rows = it
                if ev is not None:
                    ev.synchronize()
                mv = memoryview(buf.numpy())[:n]
                if self.compact:
                    size = self.carry.size
                    if mv[size-1]:
                        raise ValueError("inconsistent duplicate or nonzero omitted history slot")
                    jobs = []
                    for k in range(n // self.rowb):
                        data = mv[k*size:(k+1)*size]
                        data[-32:] = self.carry.digest(off // self.rowb + k, data[:-32])
                        jobs.append((data, off + k * self.rowb))
                    self._pwrite_disjoint(jobs)
                elif self.carry:
                    if self._write_pool is not None and (n // self.rowb) > 1:
                        def _pack_and_write(start_off: int) -> None:
                            row_buf = memoryview(bytearray(self.carry.size))
                            self.carry.write((off + start_off) // self.rowb, mv[start_off : start_off + self.rowb], row_buf)
                            self._write_one(row_buf, off + start_off)

                        futs = [self._write_pool.submit(_pack_and_write, start) for start in range(0, n, self.rowb)]
                        for f in futs:
                            f.result()
                    else:
                        for start in range(0, n, self.rowb):
                            self.carry.write((off+start)//self.rowb, mv[start:start+self.rowb], compact)
                            self._write_one(compact, off+start)
                elif self.seq_lens is not None:
                    i0 = off // self.rowb
                    if self.digest is not None and i0 != self.end_row:
                        raise ValueError("non-contiguous capture stream")
                    batch_rowb = s_batch * self._tok_bytes
                    jobs = []
                    for k in range(n_rows):
                        row = i0 + k
                        s_r = min(s_batch, self.seq_lens[row])
                        row_len_b = s_r * self._tok_bytes
                        src0 = k * batch_rowb
                        if self.digest is not None:
                            self.digest.update(mv[src0 : src0 + row_len_b])
                        dst0 = row * self.rowb
                        for a, b in _pieces(row_len_b):
                            jobs.append((mv[src0 + a : src0 + b], dst0 + a))
                    if self.digest is not None:
                        self.end_row += n_rows
                    self._pwrite_disjoint(jobs)
                else:
                    if self.digest is not None:
                        if off != self.end_row * self.rowb:
                            raise ValueError("non-contiguous capture stream")
                        self.digest.update(mv)
                        self.end_row += n // self.rowb
                    if self._mm_mv is not None:
                        self._write_one(mv, off)
                    else:
                        self._pwrite_disjoint([(mv[a:b], off + a) for a, b in _pieces(n)])
                self.free.put(buf)
                if self.drop:   # start the writeback of the batch before; drop the one written DEPTH batches ago
                    drop_span = n_rows * self.rowb if self.seq_lens is not None else n
                    self.behind.append((off, drop_span))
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
        if self.seq_lens is not None:
            if y.ndim != 3 or int(y.shape[2]) != self.shape[1] or int(y.shape[1]) > self.shape[0]:
                raise ValueError(f"RowWriter: rows of shape {tuple(y.shape[1:])}, the stream's are {self.shape}")
            s_batch = int(y.shape[1])
            n_rows = int(y.shape[0])
            need_s = max((self.seq_lens[r] for r in range(i0, i0 + n_rows)), default=0)
            if s_batch < need_s:
                raise ValueError(f"RowWriter: trimmed batch width {s_batch} < required seq_len {need_s}")
            n = n_rows * s_batch * self._tok_bytes
        else:
            if tuple(y.shape[1:]) != self.shape:
                raise ValueError(f"RowWriter: rows of shape {tuple(y.shape[1:])}, the stream's are {self.shape}")
            s_batch = self.shape[0]
            n_rows = int(y.shape[0])
            n = n_rows * self.rowb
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
        if self.seq_lens is not None:
            self.work.put((i0 * self.rowb, n, buf, ev, s_batch, n_rows))
        else:
            self.work.put((i0 * self.rowb, n, buf, ev))

    def _close_mmap(self) -> None:
        if self._mm_mv is not None:
            try:
                self._mm_mv.release()
            finally:
                self._mm_mv = None
        if self._mm is not None:
            try:
                self._mm.close()
            finally:
                self._mm = None

    def close(self):
        if self._state != _WriterState.OPEN:
            return
        self._state = _WriterState.CLOSED
        if self.th.is_alive():
            self.work.put(_END)
            self.th.join()
        if self._write_pool is not None:
            self._write_pool.shutdown(wait=True)
            self._write_pool = None
        self._close_mmap()
        if self.drop and self.err is None and self.fd >= 0:
            _advise(self.fd, *self.span, "DONTNEED")   # the rest's writeback started, clean pages dropped
        if self.fd >= 0:
            fd, self.fd = self.fd, -1
            os.close(fd)
        _drain_queue(self.free)
        _drain_queue(self.work)
        if self.cuda:
            release_pinned_cache()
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
                if self._write_pool is not None:
                    self._write_pool.shutdown(wait=True)
                    self._write_pool = None
                self._close_mmap()
                if self.fd >= 0:
                    fd, self.fd = self.fd, -1
                    os.close(fd)
                _drain_queue(self.free)
                _drain_queue(self.work)
                if self.cuda:
                    release_pinned_cache()
            return
        self.close()


def stream_reader(st, par: int, bs: int, dev, rows: tuple | None = None, *, drop: bool = True, generation=None, compact_io=False, reclaim_consumed: bool = False, seq_lens=None) -> RowReader:
    """RowReader over parity par of a convert.Stream (rows: RowReader's; drop: evict pages from page cache)"""
    t = st.h[par]
    return RowReader(st.path(par), t.shape, t.dtype, bs, dev, drop=drop, rows=rows,
                     carry=getattr(st, "carry", {}).get(generation), compact_io=compact_io,
                     reclaim_consumed=reclaim_consumed, seq_lens=seq_lens)


def stream_writer(st, par: int, bs: int, dev, rows: tuple | None = None, *, generation=None, compact_io=False, compute_digest: bool | None = None, write_threads: int | None = None, seq_lens=None) -> RowWriter:
    """RowWriter of parity par of a convert.Stream (every row of it, or of rows (r0, r1), is written by the pass)"""
    t = st.h[par]
    return RowWriter(st.path(par), t.shape, t.dtype, bs, dev, rows=rows,
                     carry=getattr(st, "carry", {}).get(generation), compact_io=compact_io,
                     compute_digest=compute_digest, write_threads=write_threads, seq_lens=seq_lens)


def _pin(t, pool_slot: dict | None = None, idx: int = 0):
    """a host tensor in pinned memory (same values and layout), reusing ``pool_slot[idx]`` when shape/dtype match."""
    if t is None or not t.is_contiguous() or not _stream_pin_enabled():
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
        _drain_queue(q)
        _drain_queue(free_slots)
        if cuda:
            release_pinned_cache()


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
