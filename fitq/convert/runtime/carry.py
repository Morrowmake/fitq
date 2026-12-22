# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Lossless history-slot storage within the original dual-parity row extents."""
from __future__ import annotations

import hashlib

import numpy as np


VERSION = "history-slots-v1"


class CarryLayout:
    """Each row contains distinct slots and a digest, followed by a sparse hole."""

    def __init__(self, stream, arch, generation, sig):
        t = stream.h[0]
        self.tokens = t.size(1)
        self.slot_bytes = arch.D * t.element_size()
        self.row_bytes = self.tokens * t.size(2) * t.element_size()
        slots = [None] * (t.size(2) // arch.D)
        for key, ids in arch.history_refs(generation).items():
            start, capacity = arch.slots[key]
            if len(ids) > capacity or start < 0 or start + capacity > len(slots):
                raise ValueError("invalid history slot range")
            for pos, idx in enumerate(ids, start):
                if slots[pos] is not None or not 0 <= idx <= generation:
                    raise ValueError("invalid history slot reference")
                slots[pos] = idx
        unique = list(dict.fromkeys(i for i in slots if i is not None))
        self.first = [slots.index(i) for i in unique]
        self.indices = [unique.index(i) if i is not None else None for i in slots]
        self.size = self.tokens * self.slot_bytes * len(unique) + 32
        identity = (VERSION, sig, stream.name, generation, tuple(t.shape), str(t.dtype), slots)
        self.tag = hashlib.sha256(repr(identity).encode()).digest()

    def digest(self, row, payload):
        h = hashlib.sha256(self.tag + row.to_bytes(8, "little"))
        h.update(payload)
        return h.digest()

    def write(self, row, full, dest):
        src = np.frombuffer(full, np.uint8).reshape(self.tokens, len(self.indices), self.slot_bytes)
        packed = np.frombuffer(dest[:-32], np.uint8).reshape(self.tokens, len(self.first), self.slot_bytes)
        for i, slot in enumerate(self.first):
            packed[:, i] = src[:, slot]
        for slot, idx in enumerate(self.indices):
            if idx is None:
                if src[:, slot].any():
                    raise ValueError("nonzero omitted history slot")
            elif slot != self.first[idx] and not np.array_equal(src[:, slot], packed[:, idx]):
                raise ValueError("inconsistent duplicate history slot")
        dest[-32:] = self.digest(row, dest[:-32])

    def transfer(self, buf, values, *, writing):
        """Transfer only distinct slots. Caller orders copies and checks the flag after completion."""
        import torch
        raw = buf[:len(values)*self.size].view(len(values), self.size)
        step = max(1, (4 << 20) // (len(self.indices) * self.slot_bytes))
        if writing:
            bad = torch.zeros((), dtype=torch.uint8, device=values.device)
        for row, full in zip(raw, values):
            host = row[:-32].view(self.tokens, len(self.first), self.slot_bytes)
            for start in range(0, self.tokens, step):
                sl = slice(start, start + step)
                wide = full[sl].contiguous().view(torch.uint8).view(-1, len(self.indices), self.slot_bytes)
                if writing:
                    packed = torch.stack([wide[:, slot] for slot in self.first], dim=1)
                    for slot, idx in enumerate(self.indices):
                        if idx is None or slot != self.first[idx]:
                            other = 0 if idx is None else packed[:, idx]
                            bad.bitwise_or_((wide[:, slot] != other).any().byte())
                    host[sl].copy_(packed, non_blocking=True)
                else:
                    packed = host[sl].to(values.device, non_blocking=True)
                    for slot, idx in enumerate(self.indices):
                        if idx is None:
                            wide[:, slot].zero_()
                        else:
                            wide[:, slot].copy_(packed[:, idx])
                del packed, wide
        if writing:
            raw[0, -1].copy_(bad, non_blocking=True)

    def read(self, row, src, full):
        if src[-32:] != self.digest(row, src[:-32]):
            raise ValueError("history row digest or generation mismatch")
        packed = np.frombuffer(src[:-32], np.uint8).reshape(self.tokens, len(self.first), self.slot_bytes)
        dst = np.frombuffer(full, np.uint8).reshape(self.tokens, len(self.indices), self.slot_bytes)
        for slot, idx in enumerate(self.indices):
            dst[:, slot] = 0 if idx is None else packed[:, idx]


def configure(stream, arch, sig):
    # The terminal generation must remain directly readable through the mmap.
    stream.carry = {}
    for generation in range(1, len(arch.schedule)):
        layout = CarryLayout(stream, arch, generation, sig)
        if layout.size < layout.row_bytes:
            stream.carry[generation] = layout


def verify_partial(stream, generation, parity, bounds):
    """Refuse stale or missing row payloads before reusing a completed slice."""
    layout = getattr(stream, "carry", {}).get(generation)
    if layout is None:
        return
    with stream.path(parity).open("rb") as f:
        for row in range(*bounds):
            f.seek(row * layout.row_bytes)
            data = memoryview(f.read(layout.size))
            if len(data) != layout.size or data[-32:] != layout.digest(row, data[:-32]):
                raise ValueError("invalid resumed history row")
