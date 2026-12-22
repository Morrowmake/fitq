# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & planted-fault tests for /dev/shm standardization, stale-PID reaper, and atomic writes."""
from __future__ import annotations

import json
import os
import re
import types
from pathlib import Path

import pytest
import torch

from fitq.convert import assembly as fq_assembly
from fitq.convert import hout_plan as fq_hout_plan
from fitq.convert.runtime import atomic as fq_atomic
from fitq.convert.runtime import capshard as fq_capshard
from fitq.convert.runtime import subprocess_orch as fq_orch
from fitq.convert.runtime import ux as fq_ux


_STD_SHM_RE = re.compile(r"^fitq-([a-z0-9_]+)-(\d+)-([a-zA-Z0-9_-]+)$")


def test_standardized_shm_dir_naming_across_all_subsystems(tmp_path: Path, monkeypatch):
    """All /dev/shm paths follow fitq-<kind>-<pid>-<hash>."""
    fake_shm = tmp_path / "shm"
    fake_shm.mkdir()
    pid = os.getpid()

    # 1. make_fitq_shm_dir
    p_std = fq_ux.make_fitq_shm_dir("clean", "abcdef12", shm_root=fake_shm)
    m = _STD_SHM_RE.match(p_std.name)
    assert m and m.group(1) == "clean" and int(m.group(2)) == pid and m.group(3) == "abcdef12"

    # 2. subprocess_orch.select_shm_clean_cache_dir
    p_clean = fq_orch.select_shm_clean_cache_dir(
        tmp_path / "work" / "clean_cache",
        1 << 20,
        shm_root=fake_shm,
        free_bytes_fn=lambda _p: 16 << 30,
        avail_ram_fn=lambda: 64 << 30,
    )
    assert p_clean is not None
    m_clean = _STD_SHM_RE.match(p_clean.name)
    assert m_clean and m_clean.group(1) == "clean" and int(m_clean.group(2)) == pid

    # 3. assembly.resolve_auto_stream_roots
    _, p_streams = fq_assembly.resolve_auto_stream_roots(
        stream_dirs=None, tdir=tmp_path / "tdir", work=tmp_path / "work", sig="deadbeef1234",
        est_stream_bytes=1 << 20, keep_work=False, is_worker=False, resumed=False,
        log=lambda *_: None, shm_root=fake_shm,
        shm_free_override=64 << 30, avail_ram_override=64 << 30,
    )
    assert p_streams is not None
    m_st = _STD_SHM_RE.match(p_streams.name)
    assert m_st and m_st.group(1) == "streams" and int(m_st.group(2)) == pid
    assert (p_streams / fq_ux.FITQ_SHM_OWNER_FILE).is_file()

    # 4. hout_plan._resolve_chunk_dir & capshard._shm_accum_dir (when /dev/shm exists on host)
    if Path("/dev/shm").is_dir():
        a_ns = types.SimpleNamespace(chunk_dir=None, work=str(tmp_path / "hw"), out=str(tmp_path / "ho"))
        p_hout = fq_hout_plan._resolve_chunk_dir(a_ns)
        assert p_hout is not None
        m_hout = _STD_SHM_RE.match(p_hout.name)
        assert m_hout and m_hout.group(1) == "hout" and int(m_hout.group(2)) == pid

        plan_cs = {"sig": "0123456789abcdef", "layer": 3, "slices": [{"rows": [0, 4]}]}
        p_cs = fq_capshard._shm_accum_dir(tmp_path / "cs", plan_cs, 1024)
        if p_cs.parent == Path("/dev/shm"):
            m_cs = _STD_SHM_RE.match(p_cs.name)
            assert m_cs and m_cs.group(1) == "capshard" and int(m_cs.group(2)) == pid


def _write_fake_proc(proc_root: Path, pid: int, *, state: str = "S", start_ticks: int = 12345, cmdline: str = "python -m fitq quantize"):
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    # /proc/<pid>/stat format: pid (comm) state f3..f21 start_ticks(f22 -> index 19 after ')')
    fields = [state] + ["0"] * 18 + [str(start_ticks), "0"]
    (pdir / "stat").write_text(f"{pid} (python) " + " ".join(fields) + "\n", encoding="utf-8")
    (pdir / "cmdline").write_bytes(cmdline.replace(" ", "\x00").encode("utf-8") + b"\x00")


def test_reap_stale_fitq_shm_reaps_dead_and_preserves_live_siblings(tmp_path: Path):
    """Dead/recycled/zombie fitq-* dirs are reaped; live sibling jobs, self, EPERM, and unrelated dirs are NEVER touched."""
    fake_shm = tmp_path / "shm"
    fake_proc = tmp_path / "proc"
    fake_shm.mkdir()
    fake_proc.mkdir()

    dead_pid = 400001
    recycled_pid = 400002
    zombie_pid = 400003
    live_sibling_pid = 400004
    other_user_pid = 400005
    self_pid = os.getpid()

    # Create directories
    d_dead = fq_ux.make_fitq_shm_dir("clean", "dead1", shm_root=fake_shm, pid=dead_pid)
    fq_ux.write_shm_owner_meta(d_dead, kind="clean", pid=dead_pid, proc_root=fake_proc)
    (d_dead / "payload.bin").write_bytes(b"stale")

    # Recycled PID: alive in kill_fn, but /proc/<pid>/stat has a DIFFERENT start_ticks & unrelated cmdline
    _write_fake_proc(fake_proc, recycled_pid, state="S", start_ticks=99999, cmdline="/usr/bin/unrelated_daemon")
    d_recycled = fq_ux.make_fitq_shm_dir("hout", "recyc1", shm_root=fake_shm, pid=recycled_pid)
    d_recycled.mkdir()
    fq_atomic.atomic_write_json(d_recycled / fq_ux.FITQ_SHM_OWNER_FILE, {
        "pid": recycled_pid, "kind": "hout", "start_ticks": 11111, "cmdline": "python -m fitq.convert.hout",
    })

    # Zombie PID: /proc/<pid>/stat state == 'Z'
    _write_fake_proc(fake_proc, zombie_pid, state="Z", start_ticks=22222, cmdline="python -m fitq quantize")
    d_zombie = fq_ux.make_fitq_shm_dir("capshard", "zomb1", shm_root=fake_shm, pid=zombie_pid)
    d_zombie.mkdir()
    fq_atomic.atomic_write_json(d_zombie / fq_ux.FITQ_SHM_OWNER_FILE, {
        "pid": zombie_pid, "kind": "capshard", "start_ticks": 22222, "cmdline": "python -m fitq quantize",
    })

    # Live sibling job: alive + matching start_ticks + fitq cmdline -> MUST NOT REAP
    _write_fake_proc(fake_proc, live_sibling_pid, state="R", start_ticks=55555, cmdline="python -m fitq quantize --model foo")
    d_live = fq_ux.make_fitq_shm_dir("streams", "live1", shm_root=fake_shm, pid=live_sibling_pid)
    fq_ux.write_shm_owner_meta(d_live, kind="streams", pid=live_sibling_pid, proc_root=fake_proc)
    # Verify overwrite=False preserves existing owner metadata
    fq_ux.write_shm_owner_meta(d_live, kind="streams", pid=dead_pid, proc_root=fake_proc, overwrite=False)
    assert json.loads((d_live / fq_ux.FITQ_SHM_OWNER_FILE).read_text())["pid"] == live_sibling_pid

    # EPERM process (another user) -> MUST NOT REAP
    d_eperm = fq_ux.make_fitq_shm_dir("clean", "eperm1", shm_root=fake_shm, pid=other_user_pid)
    d_eperm.mkdir()

    # Self PID -> MUST NOT REAP
    d_self = fq_ux.make_fitq_shm_dir("clean", "self1", shm_root=fake_shm, pid=self_pid)
    fq_ux.write_shm_owner_meta(d_self, kind="clean", pid=self_pid, proc_root=fake_proc)

    # Unrelated directory -> MUST NOT REAP
    d_unrelated = fake_shm / "not-fitq-dir"
    d_unrelated.mkdir()
    (d_unrelated / "keep.txt").write_text("keep")

    def _fake_kill(p: int, sig: int) -> None:
        assert sig == 0
        if p == dead_pid:
            raise ProcessLookupError(p)
        if p == other_user_pid:
            raise PermissionError(p)
        if p in (recycled_pid, zombie_pid, live_sibling_pid, self_pid):
            return
        raise ProcessLookupError(p)

    reaped = fq_ux.reap_stale_fitq_shm(fake_shm, proc_root=fake_proc, kill_fn=_fake_kill)
    assert set(reaped) == {d_dead, d_recycled, d_zombie}
    assert not d_dead.exists()
    assert not d_recycled.exists()
    assert not d_zombie.exists()
    # Planted safety controls: ALL live / self / EPERM / unrelated dirs remain intact!
    assert d_live.is_dir()
    assert d_eperm.is_dir()
    assert d_self.is_dir()
    assert d_unrelated.is_dir() and (d_unrelated / "keep.txt").read_text() == "keep"


def test_atomic_write_helpers_leave_zero_tmp_and_preserve_on_error(tmp_path: Path):
    p_bytes = tmp_path / "a.bin"
    fq_atomic.atomic_write_bytes(p_bytes, b"hello")
    assert p_bytes.read_bytes() == b"hello"
    assert not list(tmp_path.glob("*.tmp"))

    p_pt = tmp_path / "b.pt"
    fq_atomic.atomic_torch_save({"x": torch.tensor([1, 2, 3])}, p_pt)
    assert torch.equal(torch.load(p_pt, weights_only=True)["x"], torch.tensor([1, 2, 3]))
    assert not list(tmp_path.glob("*.tmp"))

    # Planted fault: serialization failure MUST NOT corrupt existing target file or leave .tmp behind!
    p_json = tmp_path / "c.json"
    fq_atomic.atomic_write_json(p_json, {"good": True})
    with pytest.raises(TypeError):
        fq_atomic.atomic_write_json(p_json, {"bad": object()})
    assert json.loads(p_json.read_text(encoding="utf-8")) == {"good": True}
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_atomic_jsonl_preserves_existing_output_and_gzip_bytes(tmp_path, suffix):
    import gzip

    path = tmp_path / ("records" + suffix)
    data = [{"name": "東京"}, {"id": 17}]
    assert fq_atomic.atomic_write_jsonl(path, data) == path
    original = path.read_bytes()
    decoded = gzip.decompress(original) if suffix.endswith(".gz") else original
    assert list(map(json.loads, decoded.splitlines())) == data
    fq_atomic.atomic_write_jsonl(path, data)
    assert path.read_bytes() == original
    with pytest.raises(TypeError):
        fq_atomic.atomic_write_jsonl(path, [{"id": 2}, {"bad": object()}])
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
