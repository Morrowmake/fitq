# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Completion receipts for disjoint table writes. Never infer completion from file lengths."""
import hashlib
import json
import os

from fitq.convert.runtime.atomic import atomic_write_json


def plan(directory, name, shape, codec, paths, ranges):
    state = directory.parents[2] / "state.json"
    sig = json.loads(state.read_bytes())["sig"] if state.exists() else None
    backing = []
    for path in paths:
        stat = path.stat()
        backing.append([path.name, stat.st_dev, stat.st_ino, stat.st_size])
    spec = dict(version=1, sig=sig, name=name, shape=list(shape), codec=codec, files=backing, ranges=ranges)
    data = json.dumps(spec, sort_keys=True).encode()
    # All workers must agree on geometry before touching even the first byte.
    tmp = directory / f".plan.{os.getpid()}"
    tmp.write_bytes(data)
    try:
        try:
            os.link(tmp, directory / "plan.json")
        except FileExistsError:
            if (directory / "plan.json").read_bytes() != data:
                raise ValueError(f"{name}: stripe plan or backing changed, refusing partial reuse")
    finally:
        tmp.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def receipt(directory, index, bounds, identity, digests=None):
    path = directory / f"s{index:04d}.done"
    expected = dict(plan=identity, index=index, rows=list(bounds))
    if digests is not None:
        atomic_write_json(path, dict(expected, digests=digests))
    if not path.exists():
        return None
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict):
        raise ValueError("malformed stripe completion")
    hashes = doc.pop("digests", None)
    if doc != expected or not isinstance(hashes, list) or len(hashes) != 2:
        raise ValueError("stale stripe completion or wrong row bounds")
    return hashes


def checked_digest(directory, identity, ranges, paths, widths, rows):
    """Verify receipts while computing the canonical scale-then-data tensor hash.

    Reads each backing file sequentially once in 16 MiB chunks, overlapping whole-tensor SHA-256
    updates on the reader thread with per-stripe SHA-256 verification on a worker thread (bounded
    to <= 64 MiB in-flight, 0-bit exact).
    """
    import queue
    import threading

    receipts = []
    cursor = 0
    for index, (lo, hi) in enumerate(ranges):
        hashes = receipt(directory, index, (lo, hi), identity)
        if hashes is None or lo != cursor or not lo < hi <= rows:
            raise ValueError("missing or overlapping table stripe")
        cursor = hi
        receipts.append((lo, hi, hashes))
    if cursor != rows:
        raise ValueError("incomplete table coverage")

    chunk_bytes = 16 << 20
    result = hashlib.sha256()

    for part, (path, width) in enumerate(zip(paths, widths, strict=True)):
        q: queue.Queue = queue.Queue(maxsize=4)
        stop = threading.Event()
        err: list[BaseException | None] = [None]

        def _verify_stripes(_part=part, _q=q, _stop=stop, _err=err) -> None:
            try:
                stripe = None
                expected_hex = None
                while True:
                    item = _q.get()
                    # A failing reader cannot enqueue None when the queue is full, so check _stop too.
                    if item is None or _stop.is_set():
                        break
                    kind, payload = item
                    if kind == 0:
                        stripe = hashlib.sha256()
                        expected_hex = payload
                    elif kind == 1:
                        stripe.update(payload)
                    elif kind == 2:
                        if stripe.hexdigest() != expected_hex:
                            raise ValueError("table stripe digest mismatch")
                        stripe = None
            except BaseException as exc:
                _err[0] = exc
                _stop.set()

        def _put(item) -> None:
            while True:
                if stop.is_set():
                    if err[0] is not None:
                        raise err[0]
                    return
                try:
                    q.put(item, timeout=0.05)
                    return
                except queue.Full:
                    continue

        worker = threading.Thread(target=_verify_stripes, daemon=True)
        worker.start()
        try:
            with path.open("rb") as source:
                for lo, hi, hashes in receipts:
                    _put((0, hashes[part]))
                    left = (hi - lo) * width
                    while left:
                        chunk = source.read(min(chunk_bytes, left))
                        if not chunk:
                            raise ValueError("truncated table stripe")
                        _put((1, chunk))
                        result.update(chunk)
                        left -= len(chunk)
                    _put((2, None))
                if source.read(1):
                    raise ValueError("incomplete table coverage")
            _put(None)
        except BaseException:
            stop.set()
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
            worker.join()
            raise
        worker.join()
        if err[0] is not None:
            raise err[0]
    return result.hexdigest()
