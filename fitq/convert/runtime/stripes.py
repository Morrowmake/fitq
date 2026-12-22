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
    """Verify receipts while computing the canonical scale-then-data tensor hash."""
    result = hashlib.sha256()
    for part, (path, width) in enumerate(zip(paths, widths, strict=True)):
        cursor = 0
        with path.open("rb") as source:
            for index, (lo, hi) in enumerate(ranges):
                hashes = receipt(directory, index, (lo, hi), identity)
                if hashes is None or lo != cursor or not lo < hi <= rows:
                    raise ValueError("missing or overlapping table stripe")
                cursor = hi
                stripe = hashlib.sha256()
                left = (hi - lo) * width
                while left:
                    chunk = source.read(min(4 << 20, left))
                    if not chunk:
                        raise ValueError("truncated table stripe")
                    result.update(chunk)
                    stripe.update(chunk)
                    left -= len(chunk)
                if stripe.hexdigest() != hashes[part]:
                    raise ValueError("table stripe digest mismatch")
            if cursor != rows or source.read(1):
                raise ValueError("incomplete table coverage")
    return result.hexdigest()
