# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for posix_fadvise page-cache drop and /dev/shm reaping."""
from __future__ import annotations

import json
import os
from pathlib import Path

from fitq.convert.ckpt import Checkpoint
from fitq.convert.runtime import ux as fq_ux


def test_checkpoint_fadvise_drop_page_cache(tmp_path: Path, monkeypatch) -> None:
    """Checkpoint.drop_page_cache() invokes os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) safely."""
    f1 = tmp_path / "model-00001.safetensors"
    f1.write_bytes(b"\x00" * 64)
    ck = object.__new__(Checkpoint)
    ck.path = tmp_path
    ck.map = {"w": f1.name}
    ck.companions = {}
    ck.drop_read_cache = True

    calls: list[tuple[int, int, int, int]] = []

    def _fake_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        calls.append((fd, offset, length, advice))

    dontneed = getattr(os, "POSIX_FADV_DONTNEED", 4)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", dontneed, raising=False)
    monkeypatch.setattr(os, "posix_fadvise", _fake_fadvise, raising=False)

    ck.drop_page_cache()
    assert len(calls) == 1
    assert calls[0][1:] == (0, 0, dontneed)

    # OSError from posix_fadvise must be ignored safely
    def _raising_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        raise OSError("not supported")

    monkeypatch.setattr(os, "posix_fadvise", _raising_fadvise, raising=False)
    ck.drop_page_cache()


def test_reap_stale_fitq_shm_reaps_dead_fitq_and_capshard_preserves_live(tmp_path: Path) -> None:
    """Dead fitq-* and fitq_capshard_* dirs are reaped; live PIDs and non-fitq dirs are never touched."""
    fake_shm = tmp_path / "shm"
    fake_proc = tmp_path / "proc"
    fake_shm.mkdir()
    fake_proc.mkdir()

    live_pid = 424242
    dead_pid = 919191
    dead_cap_pid = 929292

    # Populate fake /proc for live_pid
    p_live = fake_proc / str(live_pid)
    p_live.mkdir()
    (p_live / "stat").write_text(f"{live_pid} (python) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 12345 0 0\n")
    (p_live / "cmdline").write_bytes(b"python\x00-m\x00fitq\x00quantize\x00")

    def _fake_kill(pid: int, sig: int) -> None:
        if pid == live_pid:
            return
        raise ProcessLookupError(pid)

    d_dead_fitq = fake_shm / f"fitq-clean-{dead_pid}-abcd"
    d_dead_fitq.mkdir()
    (d_dead_fitq / fq_ux.FITQ_SHM_OWNER_FILE).write_text(json.dumps({"pid": dead_pid}))

    d_live_fitq = fake_shm / f"fitq-clean-{live_pid}-ef01"
    d_live_fitq.mkdir()
    (d_live_fitq / fq_ux.FITQ_SHM_OWNER_FILE).write_text(
        json.dumps({"pid": live_pid, "start_ticks": 12345, "cmdline": "python -m fitq quantize"})
    )

    d_dead_cap_by_name = fake_shm / f"fitq_capshard_{dead_cap_pid}_layer0"
    d_dead_cap_by_name.mkdir()

    d_dead_cap_by_meta = fake_shm / "fitq_capshard_hash123"
    d_dead_cap_by_meta.mkdir()
    (d_dead_cap_by_meta / fq_ux.FITQ_SHM_OWNER_FILE).write_text(json.dumps({"pid": dead_pid}))

    d_live_cap = fake_shm / f"fitq_capshard_{live_pid}_layer1"
    d_live_cap.mkdir()
    (d_live_cap / fq_ux.FITQ_SHM_OWNER_FILE).write_text(
        json.dumps({"pid": live_pid, "start_ticks": 12345, "cmdline": "python -m fitq quantize"})
    )

    d_unknown_cap = fake_shm / "fitq_capshard_noowner"
    d_unknown_cap.mkdir()

    d_unrelated = fake_shm / "other_app_dir"
    d_unrelated.mkdir()

    reaped = fq_ux.reap_stale_fitq_shm(fake_shm, proc_root=fake_proc, kill_fn=_fake_kill)
    reaped_names = {p.name for p in reaped}

    assert reaped_names == {d_dead_fitq.name, d_dead_cap_by_name.name, d_dead_cap_by_meta.name}
    assert not d_dead_fitq.exists()
    assert not d_dead_cap_by_name.exists()
    assert not d_dead_cap_by_meta.exists()
    assert d_live_fitq.exists()
    assert d_live_cap.exists()
    assert d_unknown_cap.exists()
    assert d_unrelated.exists()
