# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for aligned active-token stream_valid_seq_lens and trimmed receipt verification."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fitq.convert.capture_accel import compute_trimmed_seq_len
from fitq.convert.runtime import streamio as sio
from fitq.convert.runtime.stream_budget import build_capshard_stream_receipts, verify_active_streams_for_resume
from fitq.convert.runtime.workers import Stream


def test_stream_valid_seq_lens_matches_compute_trimmed_seq_len_and_caches() -> None:
    N, S, D = 6, 256, 16
    vm = torch.zeros((N, S), dtype=torch.bool)
    raw_lens = [30, 64, 129, 256, 1, 100]
    for r, rl in enumerate(raw_lens):
        vm[r, :rl] = True
    st = SimpleNamespace(valid_mask=vm, h=[torch.empty((N, S, D), dtype=torch.bfloat16)])

    sl = sio.stream_valid_seq_lens(st, align=64)
    assert sl == [64, 64, 192, 256, 64, 128]
    # Batch max of aligned seq_lens matches compute_trimmed_seq_len(..., align=64) identically!
    for i in range(0, N, 2):
        assert max(sl[i : i + 2]) == compute_trimmed_seq_len(vm[i : i + 2], S, align=64)
    # Cached identity returned on second call.
    assert sio.stream_valid_seq_lens(st, align=64) is sl


def test_trimmed_row_writer_reader_and_resume_receipt_verification_with_planted_fault(tmp_path: Path) -> None:
    N, S, D = 8, 128, 16
    ids = torch.zeros((N, S), dtype=torch.int64)
    st = Stream(tmp_path, "base", ids, D, torch.bfloat16)
    vm = torch.zeros((N, S), dtype=torch.bool)
    raw_lens = [40, 50, 128, 60, 20, 90, 128, 32]
    for r, rl in enumerate(raw_lens):
        vm[r, :rl] = True
    st.valid_mask = vm

    sl = sio.stream_valid_seq_lens(st, align=64)
    assert sl == [64, 64, 128, 64, 64, 128, 128, 64]

    src = torch.arange(N * S * D, dtype=torch.int32).fmod(113).add(1).to(torch.bfloat16).view(N, S, D)
    receipts: dict[str, tuple[int, str]] = {}
    with sio.stream_writer(st, 1, bs=2, dev="cpu", rows=(0, N), compute_digest=True, seq_lens=sl) as out:
        for i in range(0, N, 2):
            s_eff = max(sl[i : i + 2])
            out.put(i, src[i : i + 2, :s_eff, :])
    receipts["base"] = (out.end_row, out.digest.hexdigest())

    # Trimmed reader yields exact [B, s_eff, D] matching active prefix bit-for-bit.
    with sio.stream_reader(st, 1, bs=2, dev="cpu", rows=(0, N), seq_lens=sl) as rdr:
        for i0, i1, x, _ in rdr:
            s_eff = max(sl[i0:i1])
            assert int(x.shape[1]) == s_eff
            for k, row in enumerate(range(i0, i1)):
                assert torch.equal(x[k, : sl[row]], src[row, : sl[row]])

    # Build committed receipts and verify via verify_active_streams_for_resume -> PASS!
    plan = {"base": [(0, N)]}
    parts = [{"slice": 0, "receipts": receipts, "trimmed_receipts": ["base"]}]
    doc = build_capshard_stream_receipts(1, 1, plan, parts, {"base": st})
    assert doc is not None and doc["streams"]["base"]["trimmed"] is True
    st.created[1] = False
    verify_active_streams_for_resume(
        {"base": st},
        {"next": 1, "parity": 1, "stream_receipts": doc},
        need_trunk=True,
        ends_too=True,
        need_mtp_stream=False,
        need_head_stream=False,
        last_app=0,
    )

    # Planted-fault RED control: flipping 1 byte inside an active token MUST fail resume loudly!
    p1 = st.path(1)
    raw = bytearray(p1.read_bytes())
    raw[10] ^= 0xFF
    p1.write_bytes(bytes(raw))
    with pytest.raises(SystemExit, match="failed integrity check"):
        verify_active_streams_for_resume(
            {"base": st},
            {"next": 1, "parity": 1, "stream_receipts": doc},
            need_trunk=True,
            ends_too=True,
            need_mtp_stream=False,
            need_head_stream=False,
            last_app=0,
        )
