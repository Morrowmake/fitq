# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for lock-free tmpfs mmap RowWriter and headroom-guarded warm tmpfs parity handling."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fitq.convert.runtime import streamio as sio
from fitq.convert.runtime.stream_budget import reclaim_dead_parity_streams, should_reclaim_input_inflight
from fitq.convert.runtime.workers import Stream


def _make_fake_statvfs(total_gib: float, avail_gib: float):
    frsize = 4096
    return SimpleNamespace(
        f_frsize=frsize,
        f_blocks=int(total_gib * (1 << 30)) // frsize,
        f_bavail=int(avail_gib * (1 << 30)) // frsize,
    )


def test_tmpfs_keep_warm_headroom_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "s.bin"
    p.write_bytes(b"\x00" * 4096)

    # Non-tmpfs always returns False.
    monkeypatch.setattr(sio, "is_tmpfs_path", lambda _p: False)
    monkeypatch.setattr(sio, "is_tmpfs_fd", lambda _fd: False)
    assert sio.tmpfs_keep_warm(p, 1 << 30) is False

    # Roomy tmpfs + roomy cgroup RAM (250 GiB total, 170 GiB free, 52 GiB extra) -> True.
    monkeypatch.setattr(sio, "is_tmpfs_path", lambda _p: True)
    monkeypatch.setattr(sio, "is_tmpfs_fd", lambda _fd: True)
    monkeypatch.setattr(os, "statvfs", lambda _p: _make_fake_statvfs(250, 170))
    monkeypatch.setattr(sio, "_mem_available", lambda: 240 << 30)
    assert sio.tmpfs_keep_warm(p, 52 << 30) is True

    # Small (< 64 MiB) streams keep hole-punching enabled by default.
    assert sio.tmpfs_keep_warm(p, 1 << 20) is False

    # Tight cgroup RAM even when tmpfs looks roomy -> False.
    monkeypatch.setattr(sio, "_mem_available", lambda: 60 << 30)
    assert sio.tmpfs_keep_warm(p, 52 << 30) is False
    monkeypatch.setattr(sio, "_mem_available", lambda: 240 << 30)

    # Tight tmpfs (64 GiB total, 40 GiB free, 25 GiB extra -> 3x=75 GiB > 40 GiB) -> False.
    monkeypatch.setattr(os, "statvfs", lambda _p: _make_fake_statvfs(64, 40))
    assert sio.tmpfs_keep_warm(p, 25 << 30) is False

    # Low free ratio (250 GiB total, 50 GiB free = 20% < 30%) -> False.
    monkeypatch.setattr(os, "statvfs", lambda _p: _make_fake_statvfs(250, 50))
    assert sio.tmpfs_keep_warm(p, 1 << 30) is False

    # Explicit opt-out via FITQ_TMPFS_MMAP=0 -> False.
    monkeypatch.setattr(os, "statvfs", lambda _p: _make_fake_statvfs(250, 170))
    monkeypatch.setenv("FITQ_TMPFS_MMAP", "0")
    assert sio.tmpfs_keep_warm(p, 1 << 30) is False


def test_row_writer_mmap_exact_unaligned_slices_and_seq_lens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lock-free mmap RowWriter matches pwritev bit-for-bit across unaligned slice boundaries and seq_lens."""
    monkeypatch.setattr(sio, "is_tmpfs_path", lambda _p: True)
    monkeypatch.setattr(sio, "is_tmpfs_fd", lambda _fd: True)
    monkeypatch.setattr(os, "statvfs", lambda _p: _make_fake_statvfs(250, 170))
    monkeypatch.setattr(sio, "_mem_available", lambda: 240 << 30)
    monkeypatch.setattr(sio, "_TMPFS_WARM_MIN_BYTES", 0)
    # Note: default param bound at def-time, so verify mmap is active even when punched=True on tiny files.

    # Unaligned row size: 16 * 32 * 2B = 1024 B/row (< 4096 B page).
    shape = (10, 16, 32)
    nbytes = 10 * 16 * 32 * 2
    src = torch.arange(10 * 16 * 32, dtype=torch.int32).fmod(127).add(1).to(torch.bfloat16).view(shape)

    p_mm = tmp_path / "mm.bin"
    p_mm.write_bytes(bytes(nbytes))
    with sio.RowWriter(p_mm, shape, torch.bfloat16, bs=2, dev="cpu", rows=(0, 3), compute_digest=True) as w0:
        assert w0._mm_mv is not None
        assert w0._write_pool is None
        assert w0.drop is False
        w0.put(0, src[0:2])
        w0.put(2, src[2:3])
    d0_mm = w0.digest.hexdigest()

    with sio.RowWriter(p_mm, shape, torch.bfloat16, bs=3, dev="cpu", rows=(3, 10), compute_digest=True) as w1:
        assert w1._mm_mv is not None
        for i in range(3, 10, 3):
            w1.put(i, src[i : min(10, i + 3)])
    d1_mm = w1.digest.hexdigest()

    with sio.RowReader(p_mm, shape, torch.bfloat16, bs=4, dev="cpu") as rdr:
        assert rdr.drop is False
        got = torch.cat([x.clone() for _, _, x, _ in rdr], dim=0)
    assert torch.equal(got, src)

    # Compare digests against standard pwritev path (FITQ_TMPFS_MMAP=0).
    monkeypatch.setenv("FITQ_TMPFS_MMAP", "0")
    p_pw = tmp_path / "pw.bin"
    p_pw.write_bytes(bytes(nbytes))
    with sio.RowWriter(p_pw, shape, torch.bfloat16, bs=2, dev="cpu", rows=(0, 3), compute_digest=True) as w0p:
        assert w0p._mm_mv is None
        w0p.put(0, src[0:2])
        w0p.put(2, src[2:3])
    assert w0p.digest.hexdigest() == d0_mm
    with sio.RowWriter(p_pw, shape, torch.bfloat16, bs=3, dev="cpu", rows=(3, 10), compute_digest=True) as w1p:
        for i in range(3, 10, 3):
            w1p.put(i, src[i : min(10, i + 3)])
    assert w1p.digest.hexdigest() == d1_mm
    assert p_mm.read_bytes() == p_pw.read_bytes()

    # Planted-fault control: flipping 1 byte breaks exact equality.
    bad = bytearray(p_mm.read_bytes())
    bad[1024] ^= 0xFF
    assert bytes(bad) != p_pw.read_bytes()

    # Also verify trimmed seq_lens writes via mmap.
    monkeypatch.setenv("FITQ_TMPFS_MMAP", "1")
    p_sl = tmp_path / "sl.bin"
    p_sl.write_bytes(bytes(nbytes))
    seq_lens = [8, 12, 16, 4, 10, 16, 6, 14, 12, 8]
    with sio.RowWriter(p_sl, shape, torch.bfloat16, bs=2, dev="cpu", seq_lens=seq_lens, compute_digest=True) as wsl:
        assert wsl._mm_mv is not None
        for i in range(0, 10, 2):
            s_eff = max(seq_lens[i : i + 2])
            wsl.put(i, src[i : i + 2, :s_eff, :])
    with sio.RowReader(p_sl, shape, torch.bfloat16, bs=2, dev="cpu", seq_lens=seq_lens) as rsl:
        for i0, i1, x, _ in rsl:
            for k, row in enumerate(range(i0, i1)):
                sr = seq_lens[row]
                assert torch.equal(x[k, :sr], src[row, :sr])


def test_stream_budget_skips_reclaim_on_roomy_tmpfs_but_keeps_pool_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = torch.zeros((8, 64), dtype=torch.int64)
    st_base = Stream(tmp_path, "base", ids, 128, torch.bfloat16)
    st_pool = Stream(tmp_path, "pool", ids, 128, torch.bfloat16)
    streams = {"base": st_base, "pool": st_pool}
    for st_obj in streams.values():
        for par in (0, 1):
            st_obj.h[par].fill_(1.0)

    monkeypatch.setattr(sio, "is_tmpfs_path", lambda _p: True)
    monkeypatch.setattr(os, "statvfs", lambda _p: _make_fake_statvfs(250, 170))
    monkeypatch.setattr(sio, "_mem_available", lambda: 240 << 30)
    # Simulate a large (>= 64 MiB) tmpfs stream where warm pages apply.
    orig_keep = sio.tmpfs_keep_warm
    monkeypatch.setattr(sio, "tmpfs_keep_warm", lambda p, eb: orig_keep(p, max(int(eb), 128 << 20)))

    assert should_reclaim_input_inflight(
        streams, low_disk=True, keep_work=False, record_to=None, calib_bs=2, long_bs=1,
    ) is False

    punched: list[Path] = []
    monkeypatch.setattr(sio, "punch", lambda p, *a, **kw: (punched.append(Path(p)), True)[1])
    reclaim_dead_parity_streams(streams, dead_parity=0, keep_work=False, drop_pool_both=False)
    assert punched == []

    # When pool is permanently retired (drop_pool_both=True), pool parities are still punched!
    reclaim_dead_parity_streams(streams, dead_parity=0, keep_work=False, drop_pool_both=True)
    assert set(punched) == {st_pool.path(0), st_pool.path(1)}

    # Tight tmpfs -> falls back to reclaiming!
    monkeypatch.setattr(os, "statvfs", lambda _p: _make_fake_statvfs(16, 4))
    assert should_reclaim_input_inflight(
        streams, low_disk=True, keep_work=False, record_to=None, calib_bs=2, long_bs=1,
    ) is True


def test_real_dev_shm_detection_when_present() -> None:
    shm = Path("/dev/shm")
    if not (shm.is_dir() and os.access(shm, os.W_OK)):
        pytest.skip("/dev/shm not writable")
    p = shm / f"fitq_test_tmpfs_{os.getpid()}.bin"
    try:
        p.write_bytes(b"\x00" * 8192)
        assert sio.is_tmpfs_path(p) is True
        shape = (4, 8, 128)
        src = torch.randn(shape, dtype=torch.bfloat16)
        p.write_bytes(bytes(4 * 8 * 128 * 2))
        with sio.RowWriter(p, shape, torch.bfloat16, bs=2, dev="cpu", compute_digest=True) as w:
            assert w._mm_mv is not None
            w.put(0, src[:2])
            w.put(2, src[2:])
        with sio.RowReader(p, shape, torch.bfloat16, bs=2, dev="cpu") as r:
            got = torch.cat([x.clone() for _, _, x, _ in r], dim=0)
        assert torch.equal(got, src)
    finally:
        p.unlink(missing_ok=True)
