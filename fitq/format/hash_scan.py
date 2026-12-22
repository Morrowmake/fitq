# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Verify shard and tensor digests in bounded physical windows."""
import hashlib
import mmap
from collections import defaultdict
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor


def hash_ranges(buffer, parts, *, workers=1, window=64 << 20):
    """Parts per tensor are (offset, length) pairs in logical digest order.

    A noncanonical physical permutation still has to hash in logical order.
    Revisit just those tensors instead of buffering out-of-order payloads.
    """
    if window <= 0:
        raise ValueError("invalid hash window")
    whole = hashlib.sha256()
    hashes = {name: hashlib.sha256() for name in parts}
    spans = []
    revisit = []
    for name, ranges in parts.items():
        if any(off < 0 or size < 0 or off+size > len(buffer) for off, size in ranges):
            raise ValueError(f"{name}: payload outside shard")
        if any(a+n > b for (a, n), (b, _) in zip(ranges, ranges[1:])):
            if ranges[-1][1] > sum(n for _, n in ranges[:-1]):
                # Feed small logical prefixes first, leaving the dominant payload in the physical pass.
                for off, size in ranges[:-1]:
                    for i in range(off, off+size, window):
                        hashes[name].update(memoryview(buffer)[i:min(i+window, off+size)])
                off, size = ranges[-1]
                spans.append((off, off+size, name))
            else:
                revisit.append(name)
        else:
            spans.extend((off, off+size, name) for off, size in ranges if size)
    spans.sort(reverse=True)

    def update(item):
        name, slices = item
        for start, end in slices:
            with memoryview(buffer)[start:end] as view:
                hashes[name].update(view)

    with (ThreadPoolExecutor(max_workers=workers-1) if workers > 1 else nullcontext()) as pool:
        for start in range(0, len(buffer), window):
            end = min(start+window, len(buffer))
            batch = defaultdict(list)
            carry = []
            while spans and spans[-1][0] < end:
                off, stop, name = spans.pop()
                batch[name].append((off, min(end, stop)))
                if stop > end:
                    carry.append((end, stop, name))
            spans.extend(carry)
            if pool:
                results = pool.map(update, batch.items())
            with memoryview(buffer)[start:end] as view:
                whole.update(view)
            if pool:
                for _ in results:
                    pass
            else:
                for item in batch.items():
                    update(item)
            if (len(buffer) > 256 << 20 and hasattr(buffer, "madvise")
                    and hasattr(mmap, "MADV_DONTNEED") and start % mmap.PAGESIZE == 0):
                try:
                    buffer.madvise(mmap.MADV_DONTNEED, start, end-start)
                except OSError:
                    pass
    for name in revisit:
        for off, size in parts[name]:
            for i in range(off, off+size, window):
                update((name, [(i, min(i+window, off+size))]))
    return whole.hexdigest(), {name: h.hexdigest() for name, h in hashes.items()}
