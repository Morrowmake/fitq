# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU tests for parallel BLAKE2b-256 StreamDigest capture-slice receipts and legacy SHA-256 resume parity."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch

from fitq.convert.runtime import capshard as cap
from fitq.convert.runtime.streamio import STREAM_DIGEST_PREFIX, RowWriter, StreamDigest


def test_stream_digest_chunk_boundary_invariance_and_idempotence():
    """StreamDigest must produce identical digests regardless of update chunk sizes or repeated hexdigest() calls."""
    # 13 MiB + 17 bytes spans multiple 4 MiB leaves plus a non-aligned tail.
    raw = (bytes(range(251)) * ((13 << 20) // 251 + 2))[: (13 << 20) + 17]

    d_whole = StreamDigest()
    d_whole.update(raw)
    want = d_whole.hexdigest()
    assert want.startswith(STREAM_DIGEST_PREFIX)
    assert len(want) == len(STREAM_DIGEST_PREFIX) + 64
    assert d_whole.hexdigest() == want  # idempotent

    # Odd multi-step splits crossing 4 MiB boundaries
    for step in (65537, (1 << 20) + 13, 4 << 20, (9 << 20) + 3):
        d = StreamDigest()
        for off in range(0, len(raw), step):
            d.update(memoryview(raw)[off : off + step])
        assert d.hexdigest() == want

    # Single-bit flip anywhere MUST change digest (planted-fault RED control)
    tampered = bytearray(raw)
    tampered[(8 << 20) + 77] ^= 0x01
    d_bad = StreamDigest()
    d_bad.update(tampered)
    assert d_bad.hexdigest() != want

    # Empty stream is deterministic
    d_empty = StreamDigest()
    assert d_empty.hexdigest() == StreamDigest().hexdigest()


def test_row_writer_parallel_receipt_and_legacy_sha256_resume_compat(tmp_path: Path):
    """RowWriter emits blake2b-4m receipts verified by capshard; legacy SHA-256 receipts remain resume-compatible."""
    # Multi-chunk slice (> 8 MiB) so parallel leaf hashing is exercised end-to-end.
    shape = (4, 1024, 1024)  # 4 rows x 2 MiB (bf16) = 8 MiB -> 2 full 4 MiB leaves
    nbytes = 4 * 1024 * 1024 * 2
    path = tmp_path / "rows.h0.bin"
    path.write_bytes(bytes(nbytes))
    plan = cap.make_plan(0, 0, 1, 2, 4, 0, True, False, False, None, "sig")
    streams = {"base": SimpleNamespace(path=lambda _: path, N=4, nbytes=nbytes)}

    t = torch.arange(4 * 1024 * 1024, dtype=torch.int32).fmod(127).to(torch.bfloat16).view(shape)
    with RowWriter(path, shape, torch.bfloat16, bs=2, dev="cpu", rows=(0, 4)) as w:
        w.put(0, t[:2])
        w.put(2, t[2:])
    digest_str = w.digest.hexdigest()
    assert digest_str.startswith(STREAM_DIGEST_PREFIX)
    cap.save_partial(
        tmp_path,
        0,
        dict(plan=cap.plan_id(plan), slice=0, receipts={"base": (w.end_row, digest_str)}),
    )
    assert cap.outputs_intact(tmp_path, plan, streams)

    # Planted 1-bit corruption in the second 4 MiB leaf MUST fail outputs_intact
    blob = bytearray(path.read_bytes())
    blob[(5 << 20) + 123] ^= 0x80
    path.write_bytes(blob)
    assert not cap.outputs_intact(tmp_path, plan, streams)

    # Restore exact bytes and verify legacy 64-hex SHA-256 receipt resume compatibility
    blob[(5 << 20) + 123] ^= 0x80
    path.write_bytes(blob)
    legacy_sha = hashlib.sha256(blob).hexdigest()
    cap.save_partial(
        tmp_path,
        0,
        dict(plan=cap.plan_id(plan), slice=0, receipts={"base": (4, legacy_sha)}),
    )
    assert cap.outputs_intact(tmp_path, plan, streams)

    # Planted corruption on legacy SHA-256 receipt MUST also fail
    blob[42] ^= 0x01
    path.write_bytes(blob)
    assert not cap.outputs_intact(tmp_path, plan, streams)
