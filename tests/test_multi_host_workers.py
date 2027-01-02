# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for Issue #89: explicit opt-in FITQ_MULTI_HOST=1 cross-host worker & storage coordination."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from fitq.convert import capture_accel, dense_io, expert_tap_fast, shared_experts
from fitq.convert.capture import spill_dir
from fitq.convert.driver_workers import SharedChunkStore
from fitq.convert.runtime import atomic, capshard, clock, workers


def test_sanitize_host_dot_free_and_tmp_path_includes_host(monkeypatch):
    assert atomic.sanitize_host("node-b.cluster.example.net") == "node-b_cluster_example_net"
    assert "." not in atomic.host_tag()
    monkeypatch.delenv("FITQ_MULTI_HOST", raising=False)
    p_single = atomic._tmp_path(Path("/tmp/example.json"))
    assert p_single.name == f"example.json.{os.getpid()}.tmp"
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    p = atomic._tmp_path(Path("/tmp/example.json"))
    assert p.name == f"example.json.{atomic.host_tag()}.{os.getpid()}.tmp"


def test_default_off_keeps_single_host_behavior_untouched(tmp_path: Path, monkeypatch):
    """When FITQ_MULTI_HOST is unset, remote workers are ignored and local rank / shm defaults stay unchanged."""
    monkeypatch.delenv("FITQ_MULTI_HOST", raising=False)
    monkeypatch.delenv("FITQ_LOCAL_RANKS", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert workers.multi_host_enabled() is False

    work = tmp_path / "work"
    wdir = work / workers.WORKERS_DIR
    wdir.mkdir(parents=True)
    now = 10_000.0
    (wdir / "node-b.999999.json").write_text(json.dumps({
        "host": "node-b",
        "pid": 999999,
        "start": "12345",
        "t_start": now - 30.0,
        "t_active": now - 10.0,
    }))
    assert workers.live_workers(work, minutes=5.0, now=now) == []
    assert workers.registered_since(work, now - 100.0) is False

    cpath = work / "layers" / "L000" / "t0000.claim"
    cpath.parent.mkdir(parents=True)
    cpath.write_text(json.dumps({"host": "node-b", "pid": 999999, "start": "12345", "ts": now - 10_000.0}))
    assert workers.claim_owner(cpath, now=now) == "busy"

    args = SimpleNamespace(capture_shards=2, worker=False, expert_workers=True, lead_claim_idle_min=5.0)
    assert capture_accel.infer_local_worker_ranks(args, work) == 2


def test_live_workers_and_lead_may_claim_across_hosts(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    wdir = work / workers.WORKERS_DIR
    wdir.mkdir(parents=True)
    now = 10_000.0

    (wdir / "node-b.999999.json").write_text(json.dumps({
        "host": "node-b",
        "pid": 999999,
        "start": "12345",
        "t_start": now - 120.0,
        "t_active": now - 30.0,
    }))
    (wdir / "old-node.888888.json").write_text(json.dumps({
        "host": "old-node",
        "pid": 888888,
        "start": "54321",
        "t_start": now - 1200.0,
        "t_active": now - 900.0,
    }))

    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    monkeypatch.delenv("FITQ_LOCAL_RANKS", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    live = workers.live_workers(work, minutes=5.0, now=now)
    assert len(live) == 1 and live[0]["host"] == "node-b"
    assert workers.registered_since(work, now - 200.0) is True
    assert workers.lead_may_claim(work, minutes=5.0, t0=now - 200.0, now=now) is False

    # local_only=True excludes remote hosts so CPU thread budgeting uses full local cores
    assert workers.live_workers(work, minutes=5.0, now=now, local_only=True) == []
    a = SimpleNamespace(worker=False, expert_workers=True, capture_shards=2, lead_claim_idle_min=5.0)
    assert capture_accel.infer_local_worker_ranks(a, work) == 1

    # Once remote heartbeat ages past window, lead may claim open work
    assert workers.live_workers(work, minutes=5.0, now=now + 400.0) == []
    assert workers.lead_may_claim(work, minutes=5.0, t0=now - 200.0, now=now + 400.0) is True

    # Explicit FITQ_LOCAL_RANKS overrides even when FITQ_MULTI_HOST is unset
    monkeypatch.delenv("FITQ_MULTI_HOST", raising=False)
    monkeypatch.setenv("FITQ_LOCAL_RANKS", "1")
    assert capture_accel.infer_local_worker_ranks(a, work) == 1


def test_claim_owner_and_takeover_for_remote_workers(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    wdir = work / workers.WORKERS_DIR
    tdir = work / "layers" / "L000.parts"
    wdir.mkdir(parents=True)
    tdir.mkdir(parents=True)
    now = 20_000.0

    (wdir / "node-b.4242.json").write_text(json.dumps({
        "host": "node-b",
        "pid": 4242,
        "start": "999",
        "t_start": now - 100.0,
        "t_active": now - 20.0,
    }))
    cpath = tdir / "t0000.claim"
    cpath.write_text(json.dumps({"host": "node-b", "pid": 4242, "start": "999", "ts": now - 20.0}))

    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    monkeypatch.setenv("FITQ_REMOTE_WORKER_TTL_MIN", "5")
    assert workers.claim_owner(cpath, now=now) == "busy"
    assert workers.claim_owner(cpath, now=now + 400.0) == "stale"

    # Expired remote heartbeat -> local host takes over cleanly via claim_file
    old = time.time() - 600.0
    (wdir / "node-b.4242.json").write_text(json.dumps({
        "host": "node-b",
        "pid": 4242,
        "start": "999",
        "t_start": old,
        "t_active": old,
    }))
    os.utime(wdir / "node-b.4242.json", (old, old))
    cpath.write_text(json.dumps({"host": "node-b", "pid": 4242, "start": "999", "ts": old}))
    os.utime(cpath, (old, old))
    assert workers.claim_file(cpath) is True
    assert workers.claim_owner(cpath) == "me"

    # Positive-path control: SharedChunkStore targets L000.parts and releases our own claim
    st = SharedChunkStore("L000", lead=False, work=work)
    assert st.dir == tdir
    assert st.release_claim("t0000") is True
    assert not cpath.exists()

    # Negative-path control: active remote claim in L000.parts must NOT be stolen or released
    fresh = time.time()
    (wdir / "node-b.4242.json").write_text(json.dumps({
        "host": "node-b",
        "pid": 4242,
        "start": "999",
        "t_start": fresh,
        "t_active": fresh,
    }))
    cpath.write_text(json.dumps({"host": "node-b", "pid": 4242, "start": "999", "ts": fresh}))
    assert workers.claim_file(cpath) is False
    assert st.release_claim("t0000") is False
    assert cpath.is_file()


def test_single_host_dispatches_fcntl_flock_not_excl(tmp_path: Path, monkeypatch):
    """When FITQ_MULTI_HOST is unset, claims_lock / file_lock / Clock.save use kernel fcntl.flock, never .excl."""
    import fcntl

    monkeypatch.delenv("FITQ_MULTI_HOST", raising=False)
    flock_ops: list[int] = []
    real_flock = fcntl.flock

    def _spy_flock(fd, op):
        flock_ops.append(op)
        return real_flock(fd, op)

    def _forbid_excl(*_a, **_kw):
        raise AssertionError("exclusive_file_lock must not be used when FITQ_MULTI_HOST is unset")

    monkeypatch.setattr(fcntl, "flock", _spy_flock)
    monkeypatch.setattr(workers, "exclusive_file_lock", _forbid_excl)

    d = tmp_path / "task"
    d.mkdir()
    with workers.claims_lock(d):
        assert (d / ".claims.lock").is_file()
        assert not (d / ".claims.excl").exists()
    assert fcntl.LOCK_EX in flock_ops and fcntl.LOCK_UN in flock_ops

    clk_work = tmp_path / "clk_single"
    clk_work.mkdir()
    clk = clock.Clock(clk_work, {"model": "tiny"}, "cpu", time.time())
    clk.progress(layers_done=1, weights=10)
    assert (clk_work / "clock.lock").is_file()
    assert not (clk_work / "clock.excl").exists()


def test_exclusive_file_lock_and_claims_lock_recover_stale_remote(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    d = tmp_path / "task"
    d.mkdir()
    lock = d / ".claims.excl"
    old_ts = time.time() - 120.0
    lock.write_text(json.dumps({"host": "dead-node", "pid": 12345, "start": "1", "ts": old_ts}))
    os.utime(lock, (old_ts, old_ts))

    with workers.claims_lock(d, stale_sec=30.0):
        assert lock.is_file()
        holder = json.loads(lock.read_text())
        assert holder["pid"] == os.getpid()
        assert isinstance(holder.get("token"), str) and len(holder["token"]) >= 16
    assert not lock.exists()


def test_exclusive_file_lock_slow_holder_finally_cannot_unlink_replacement(tmp_path: Path):
    """Regression test: if a slow holder runs past stale_sec and a peer reclaims the lock,
    the slow holder's finally block must NOT unlink the peer's live replacement lock."""
    import threading

    lp = tmp_path / "shared.excl"
    h1_acquired = threading.Event()
    h2_acquired = threading.Event()
    h1_released = threading.Event()
    errors: list[BaseException] = []
    h2_info: dict = {}

    def _holder1():
        try:
            with workers.exclusive_file_lock(lp, stale_sec=0.05):
                # Age our own lock past stale_sec as a remote host to simulate a slow/paused remote holder.
                old = time.time() - 10.0
                data = json.loads(lp.read_text())
                data["host"] = "slow-remote-host"
                data["ts"] = old
                lp.write_text(json.dumps(data))
                os.utime(lp, (old, old))
                h1_acquired.set()
                assert h2_acquired.wait(timeout=5.0)
            h1_released.set()
        except BaseException as exc:
            errors.append(exc)
            h1_acquired.set()
            h1_released.set()

    def _holder2():
        try:
            assert h1_acquired.wait(timeout=5.0)
            with workers.exclusive_file_lock(lp, stale_sec=0.05):
                st_before = os.lstat(lp)
                tok_before = json.loads(lp.read_text())["token"]
                h2_info["ino"] = st_before.st_ino
                h2_info["token"] = tok_before
                h2_acquired.set()
                assert h1_released.wait(timeout=5.0)
                # Holder 1 has now exited its finally block; Holder 2's live lock MUST still exist untouched!
                assert lp.is_file(), "slow holder's finally unlinked replacement lock!"
                st_after = os.lstat(lp)
                tok_after = json.loads(lp.read_text())["token"]
                assert st_after.st_ino == st_before.st_ino
                assert tok_after == tok_before
        except BaseException as exc:
            errors.append(exc)
            h2_acquired.set()

    t1 = threading.Thread(target=_holder1)
    t2 = threading.Thread(target=_holder2)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not errors, f"unexpected errors: {errors!r}"
    assert h2_info.get("token")
    assert not lp.exists()


def test_exclusive_file_lock_concurrent_stale_reclaim_no_toctou(tmp_path: Path):
    """Concurrent contenders observing a stale lock simultaneously must serialize cleanly without unlinking each other."""
    import threading

    lp = tmp_path / "race.excl"
    old_ts = time.time() - 120.0
    lp.write_text(json.dumps({"host": "dead-node", "pid": 999999, "start": "1", "ts": old_ts, "token": "stale"}))
    os.utime(lp, (old_ts, old_ts))

    n_threads = 6
    barrier = threading.Barrier(n_threads)
    in_cs = 0
    max_in_cs = 0
    cs_guard = threading.Lock()
    entered = 0
    errors: list[BaseException] = []

    def _contender():
        nonlocal in_cs, max_in_cs, entered
        try:
            barrier.wait(timeout=5.0)
            with workers.exclusive_file_lock(lp, stale_sec=30.0):
                with cs_guard:
                    in_cs += 1
                    max_in_cs = max(max_in_cs, in_cs)
                    entered += 1
                tok = json.loads(lp.read_text())["token"]
                time.sleep(0.015)
                assert lp.is_file() and json.loads(lp.read_text())["token"] == tok
                with cs_guard:
                    in_cs -= 1
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_contender) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert not errors, f"unexpected errors: {errors!r}"
    assert entered == n_threads
    assert max_in_cs == 1
    assert not lp.exists()


def test_multi_host_disables_shm_serializes_etap_and_fsyncs_mmaps(tmp_path: Path, monkeypatch):
    """FITQ_MULTI_HOST=1 keeps shared artifacts off /dev/shm, serializes base_gram stripes, and fsyncs MAP_SHARED files."""
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    fsynced: list[Path] = []
    real_fsync = atomic.fsync_file

    def _track_fsync(path):
        fsynced.append(Path(path))
        real_fsync(path)

    monkeypatch.setattr(atomic, "fsync_file", _track_fsync)

    # 1. capshard accumulator stays on shared disk
    cs_dir = tmp_path / "capshard" / "L000"
    plan = capshard.make_plan(0, 0, 2, 4, 8, 0, True, False, False, None, "deadbeef1234")
    expected_accum = cs_dir / f"accum_{capshard.plan_id(plan)[:8]}"
    assert capshard._shm_accum_dir(cs_dir, plan, 1 << 20) == expected_accum

    # 2. expert_tap_fast stays on shared spill_dir
    spill = tmp_path / "spill"
    etap_dir, in_shm = expert_tap_fast._choose_etap_storage_dir(spill, 1 << 20, "tag1")
    assert in_shm is False and etap_dir == spill

    # 3. dense_io stays on shared dcap dir
    dcap = tmp_path / "dcap"
    dcap.mkdir()
    assert dense_io.choose_dense_shard_blob_dir(dcap, 64 << 20) == dcap

    # 4. shared_experts stays on shared disk
    store, shm_dir = shared_experts.resolve_shared_experts_store(
        tdir=tmp_path / "tdir",
        work=tmp_path / "work",
        sig="sig1234",
        est_layer_bytes=1 << 24,
        is_worker=False,
        log=lambda _m: None,
    )
    assert store is not None and shm_dir is None and store.is_shm is False

    # 5. reduce_slice_stats writes to shared disk and fsyncs H_0000.bin for each slice
    cs_dir.mkdir(parents=True, exist_ok=True)
    capshard.write_accum_state(cs_dir, capshard.AccumState.ACTIVE)
    a0 = torch.tensor([[2.0, 0.5], [0.5, 3.0]], dtype=torch.float64)
    a1 = torch.tensor([[1.0, -0.25], [-0.25, 4.0]], dtype=torch.float64)
    h0 = SimpleNamespace(H={"q": a0.clone()}, leader={"q": "q"}, n={"q": 4}, total_tokens=lambda: 4)
    h1 = SimpleNamespace(H={"q": a1.clone()}, leader={"q": "q"}, n={"q": 6}, total_tokens=lambda: 6)
    adir0 = capshard.reduce_slice_stats(cs_dir, plan, 0, h0)
    adir1 = capshard.reduce_slice_stats(cs_dir, plan, 1, h1)
    assert adir0 == expected_accum and adir1 == expected_accum
    meta = json.loads((adir0 / "meta.json").read_text())
    assert sorted(meta["slices"]) == [0, 1] and meta["n"]["q"] == 10
    got = capshard._read_bin(adir0 / "H_0000.bin", meta, (2, 2), "cpu")
    assert torch.allclose(got, a0 + a1, atol=0.0, rtol=0.0)
    assert (adir0 / "H_0000.bin") in fsynced

    # 6. reduce_online_base_gram uses eff_stripes=1, stays off /dev/shm, sums exact FP64, and fsyncs etap_base.bin
    E, D, I = 2, 4, 3
    _, _, tot_elems = expert_tap_fast._triu_layout(E, D, I)
    v0 = torch.arange(1, tot_elems + 1, dtype=torch.float64)
    v1 = torch.arange(1, tot_elems + 1, dtype=torch.float64) * 2.0

    class _StubOnlineTap:
        def __init__(self, vals: torch.Tensor):
            self.E, self.D, self.I = E, D, I
            self.N, self.Wsum, self.ad_cap = 6, None, 0
            self.gsum = torch.ones(E, dtype=torch.float64)
            self.n = torch.full((E,), 3, dtype=torch.long)
            self._vals = vals

        def flush(self) -> None:
            pass

        def pack_stripe_to_host(self, dst: torch.Tensor, _items, *, add_inplace: bool = False) -> None:
            if add_inplace:
                dst.add_(self._vals[: dst.numel()])
            else:
                dst.copy_(self._vals[: dst.numel()])

    out0 = capshard.reduce_online_base_gram(cs_dir, plan, 0, _StubOnlineTap(v0), spill_dir=spill)
    out1 = capshard.reduce_online_base_gram(cs_dir, plan, 1, _StubOnlineTap(v1), spill_dir=spill)
    assert out0["in_shm"] is False and out0["n_stripes"] == 1 and out1["n_stripes"] == 1
    assert Path(out0["bin"]) in fsynced
    saved = torch.from_file(out0["bin"], shared=False, size=tot_elems, dtype=torch.float64)
    assert torch.allclose(saved, v0 + v1, atol=0.0, rtol=0.0)

    # 7. PrecomputedExpertGrams.write_index fsyncs its binary file under FITQ_MULTI_HOST=1
    pg = expert_tap_fast.PrecomputedExpertGrams(
        E=E,
        D=D,
        I=I,
        N=12,
        Wsum=None,
        gvec=torch.ones(E, dtype=torch.float32),
        n=torch.full((E,), 6, dtype=torch.long),
        n_calls=2,
        finalized_f32=True,
        flat_cpu=torch.arange(tot_elems, dtype=torch.float32),
        spill_dir=spill,
    )
    idx_p = tmp_path / "L000.calls.pt"
    pg.write_index(idx_p)
    assert pg.bin_path is not None and pg.bin_path in fsynced

    # 8. Clock.save uses cross-host exclusive lock cleanly
    clk_work = tmp_path / "clk_work"
    clk_work.mkdir()
    clk = clock.Clock(clk_work, {"model": "tiny"}, "cpu", time.time())
    clk.progress(layers_done=1, weights=100)
    assert (clk_work / "clock.json").is_file()
    assert not (clk_work / "clock.excl").exists()


def test_prune_spill_preserves_fresh_remote_and_cleans_expired_and_legacy(tmp_path: Path, monkeypatch):
    capd = tmp_path / "capture"
    capd.mkdir()
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    monkeypatch.setenv("FITQ_REMOTE_WORKER_TTL_MIN", "5")

    local_dir = spill_dir(capd, "L000")
    assert len(local_dir.name.split(".")) == 5

    legacy_dead = capd / "L000.spill.999999.12345"
    legacy_dead.mkdir()

    remote_fresh = capd / "L000.spill.node-b.999999.123456789"
    remote_fresh.mkdir()

    remote_old = capd / "L000.spill.node-b.888888.123456789"
    remote_old.mkdir()
    old_t = time.time() - 600.0
    os.utime(remote_old, (old_t, old_t))

    gone = capshard.prune_spill(capd, "L000", used=set(), alive=lambda _pid: False)
    assert local_dir.name in gone
    assert legacy_dead.name in gone
    assert remote_old.name in gone
    assert remote_fresh.name not in gone
    assert remote_fresh.is_dir()


def test_save_part_cross_host_safe(tmp_path: Path):
    p = tmp_path / "e0000.pt"
    obj = {"w": torch.arange(8, dtype=torch.int32)}
    assert workers.save_part(p, obj) == "saved"
    assert workers.save_part(p, obj) == "same"
    assert workers.save_part(p, {"w": torch.ones(8, dtype=torch.int32)}) == "conflict"
    assert (tmp_path / "e0000.pt.conflict.json").is_file()


def test_infer_local_worker_ranks_prefers_local_world_size_under_multi_host(tmp_path: Path, monkeypatch):
    """Under FITQ_MULTI_HOST=1, global WORLD_SIZE must not divide a single-GPU host's local CPU threads."""
    a = SimpleNamespace(worker=False, expert_workers=True, capture_shards=2, lead_claim_idle_min=5.0)
    monkeypatch.delenv("FITQ_LOCAL_RANKS", raising=False)

    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert capture_accel.infer_local_worker_ranks(a, tmp_path) == 1

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("WORLD_SIZE", "8")
    assert capture_accel.infer_local_worker_ranks(a, tmp_path) == 2

    # Single-host mode also prefers LOCAL_WORLD_SIZE when explicitly provided
    monkeypatch.delenv("FITQ_MULTI_HOST", raising=False)
    a_single = SimpleNamespace(worker=False, expert_workers=False, capture_shards=1, lead_claim_idle_min=5.0)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert capture_accel.infer_local_worker_ranks(a_single, tmp_path) == 1


def test_exclusive_file_lock_poll_backoff_progression(tmp_path: Path, monkeypatch):
    """Contended exclusive_file_lock backs off polling from 5 ms up to 50 ms to reduce metadata RPC load."""
    lp = tmp_path / "backoff.excl"
    now = time.time()
    lp.write_text(json.dumps({"host": "other-node", "pid": 4242, "start": "1", "ts": now, "token": "live"}))
    sleeps: list[float] = []

    def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        if len(sleeps) >= 8:
            lp.unlink(missing_ok=True)

    monkeypatch.setattr(workers.time, "sleep", _fake_sleep)
    with workers.exclusive_file_lock(lp, stale_sec=60.0):
        pass
    assert len(sleeps) == 8
    assert sleeps[0] == 0.005
    assert sleeps[1] > sleeps[0]
    assert sleeps[-1] == 0.05


def test_remote_lock_and_spill_staleness_anchored_to_fs_clock_under_skew(tmp_path: Path, monkeypatch):
    """+120 s local wall-clock skew ahead of the NFS server must NOT reclaim a fresh remote lock or spill dir."""
    lp = tmp_path / "skew.excl"
    real_now = time.time()
    lp.write_text(json.dumps({
        "host": "remote-node",
        "pid": 4242,
        "start": "1",
        "ts": real_now,
        "token": "fresh-tok",
    }))
    snap = workers._read_lock_identity(lp)
    assert snap is not None

    # Simulate this host's local clock being +120 s ahead of the shared filesystem server clock
    monkeypatch.setattr(workers.time, "time", lambda: real_now + 120.0)
    assert workers._snapshot_stale(snap, 60.0, lock_dir=tmp_path) is False

    # Same skew check on a fresh remote spill directory; when FITQ_MULTI_HOST is unset, foreign spill
    # dirs are never touched at all.
    monkeypatch.setenv("FITQ_REMOTE_WORKER_TTL_MIN", "1")
    remote_spill = tmp_path / "L000.spill.remote-node.4242.123456"
    remote_spill.mkdir()
    monkeypatch.delenv("FITQ_MULTI_HOST", raising=False)
    assert workers.spill_dir_reclaimable(remote_spill, alive=lambda _pid: False) is False
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    assert workers.spill_dir_reclaimable(remote_spill, alive=lambda _pid: False) is False

    # Once the file's server-side mtime truly ages past stale_sec, it IS detected as stale
    old_t = real_now - 120.0
    os.utime(lp, (old_t, old_t))
    snap_old = workers._read_lock_identity(lp)
    assert snap_old is not None
    assert workers._snapshot_stale(snap_old, 60.0, lock_dir=tmp_path) is True
    os.utime(remote_spill, (old_t, old_t))
    assert workers.spill_dir_reclaimable(remote_spill, alive=lambda _pid: False) is True


def test_stream_budget_disables_shm_under_multi_host(tmp_path: Path, monkeypatch):
    """FITQ_MULTI_HOST=1 keeps hidden-state streams off /dev/shm even when /dev/shm has ample headroom."""
    from fitq.convert.runtime import stream_budget

    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    monkeypatch.delenv("FITQ_SHM_STREAMS", raising=False)
    tdir = tmp_path / "tdir"
    work = tmp_path / "work"
    tdir.mkdir()
    work.mkdir()

    eff_b, in_shm = stream_budget.effective_looped_disk_scratch_bytes(
        10 << 30,
        4 << 30,
        shm_root=tmp_path,
        shm_free_override=128 << 30,
        cgroup_headroom_override=128 << 30,
        host_avail_override=128 << 30,
        unified_override=False,
    )
    assert in_shm is False and eff_b == (10 << 30)

    roots, auto_shm = stream_budget.resolve_cgroup_aware_stream_roots(
        stream_dirs=None,
        tdir=tdir,
        work=work,
        sig="sig1234",
        est_stream_bytes=1 << 20,
        shm_root=tmp_path,
        shm_free_override=128 << 30,
        cgroup_headroom_override=128 << 30,
        host_avail_override=128 << 30,
        unified_override=False,
        log=lambda _m: None,
    )
    assert auto_shm is None
    assert roots == {0: tdir / "streams", 1: tdir / "streams"}


def test_missed_map_shared_fsync_sites_under_multi_host(tmp_path: Path, monkeypatch):
    """All 3 previously missed MAP_SHARED sites call fsync_file under FITQ_MULTI_HOST=1."""
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    fsynced: list[Path] = []
    real_fsync = atomic.fsync_file

    def _track_fsync(path):
        fsynced.append(Path(path))
        real_fsync(path)

    monkeypatch.setattr(atomic, "fsync_file", _track_fsync)

    # 1. _reduce_bin .expand path fsyncs .expand temp file before os.replace
    adir = tmp_path / "accum"
    adir.mkdir()
    meta = {"plan": "p1", "matrix_storage": "per-tag-v1"}
    bin_p = adir / "H_0000.bin"
    sym_x = torch.tensor([[2.0, 0.5], [0.5, 3.0]], dtype=torch.float64)
    asym_x = torch.tensor([[1.0, 0.25], [0.75, 4.0]], dtype=torch.float64)
    capshard._reduce_bin(bin_p, meta, sym_x, (2, 2), first=True, scratch=None)
    fsynced.clear()
    capshard._reduce_bin(bin_p, meta, asym_x, (2, 2), first=False, scratch=None)
    assert any(p.name.startswith("H_0000.bin.") and p.name.endswith(".expand") for p in fsynced)
    assert bin_p in fsynced
    got = capshard._read_bin(bin_p, meta, (2, 2), "cpu")
    assert torch.allclose(got, sym_x + asym_x, atol=0.0, rtol=0.0)

    # 2. reduce_online_base_gram initial zero-init fsyncs etap_base.bin before publishing etap_base.loc
    fsynced.clear()
    cs_dir = tmp_path / "cs_init"
    cs_dir.mkdir()
    capshard.write_accum_state(cs_dir, capshard.AccumState.ACTIVE)
    plan = capshard.make_plan(0, 0, 2, 4, 8, 0, True, True, True, None, "sig12345678")
    E, D, I = 2, 4, 3
    _, _, tot_elems = expert_tap_fast._triu_layout(E, D, I)

    class _StubTap:
        def __init__(self):
            self.E, self.D, self.I = E, D, I
            self.N, self.Wsum, self.ad_cap = 4, None, 0
            self.gsum = torch.ones(E, dtype=torch.float64)
            self.n = torch.full((E,), 2, dtype=torch.long)

        def flush(self):
            pass

        def pack_stripe_to_host(self, dst, _items, *, add_inplace=False):
            dst.fill_(1.0)

    out_m = capshard.reduce_online_base_gram(cs_dir, plan, 0, _StubTap(), spill_dir=tmp_path / "sp")
    # Expect >= 2 fsyncs on etap_base.bin: initial zero-init + stripe reduction
    assert fsynced.count(Path(out_m["bin"])) >= 2

    # 3. _merge_online_gram_calls fsyncs final merged etap_gram.bin
    fsynced.clear()
    capd = tmp_path / "capd"
    sp_dir = capd / "L000.spill.nodea.1.1"
    sp_dir.mkdir(parents=True)
    src_bin = sp_dir / "base_gram.bin"
    mm = expert_tap_fast._mmap_triu_bin(src_bin, tot_elems, torch.float64, shared=True, create_zero=True)
    mm.fill_(2.0)
    del mm
    parts = [{
        "slice": 0,
        "plan": capshard.plan_id(plan),
        "base_per_call": [torch.full((E,), 2, dtype=torch.long)],
        "pool_per_call": [],
        "calls": {
            "format": expert_tap_fast.ONLINE_GRAM_FORMAT,
            "dir": sp_dir.name,
            "base_gram": {
                "bin": str(src_bin), "E": E, "D": D, "I": I, "dtype": "float64",
                "N": 4, "Wsum": None, "gsum": torch.ones(E, dtype=torch.float64),
                "n": torch.full((E,), 2, dtype=torch.long),
            },
            "pool_gram": None,
            "pool_shards": [],
        },
    }]
    merged = capshard._merge_online_gram_calls(parts, [0], capd, stop_at=None)
    assert merged.bin_path is not None and merged.bin_path in fsynced


def test_shared_experts_multi_host_locks_host_tmp_and_remote_prune(tmp_path: Path, monkeypatch):
    """SharedExpertStore uses cross-host locks, host-tagged temps, fsync, and never deletes live remote .tmp files."""
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    monkeypatch.setenv("FITQ_REMOTE_WORKER_TTL_MIN", "5")
    work = tmp_path / "work"
    wdir = work / workers.WORKERS_DIR
    wdir.mkdir(parents=True)
    root = work / "shared_experts"
    root.mkdir(parents=True)

    store = shared_experts.SharedExpertStore(root, sig="sig1", is_shm=False, is_lead=True)

    # Create blob via get_or_create_striped under multi-host: delegates to get_or_create (no host-local flock), fsyncs
    fsynced: list[Path] = []
    real_fsync = atomic.fsync_file
    monkeypatch.setattr(shared_experts, "fsync_file", lambda p: (fsynced.append(Path(p)), real_fsync(p)))

    spec = [shared_experts.SharedTensorSpec("w", (2, 4), torch.float32)]
    out, created = store.get_or_create_striped(
        0, spec, lambda dst, _i, _n: dst["w"].fill_(3.0), sh_idx=0, sh_num=2,
    )
    assert created is True
    assert torch.allclose(out["w"], torch.full((2, 4), 3.0))
    assert any(f".bin.{atomic.host_tag()}.{os.getpid()}." in p.name for p in fsynced)
    assert not (root / "L000.lock").exists()

    # prune_stale_tmps preserves live remote .tmp (both fresh mtime and old mtime with live heartbeat)
    now = time.time()
    remote_fresh = root / "L001.bin.other-host.999999.111.tmp"
    remote_fresh.write_bytes(b"wip")

    remote_live_hb = root / "L002.bin.live-host.888888.222.tmp"
    remote_live_hb.write_bytes(b"wip")
    os.utime(remote_live_hb, (now - 900.0, now - 900.0))
    (wdir / "live-host.888888.json").write_text(json.dumps({
        "host": "live-host", "pid": 888888, "start": "1", "t_start": now - 60.0, "t_active": now - 5.0,
    }))

    remote_expired = root / "L003.bin.dead-host.777777.333.tmp"
    remote_expired.write_bytes(b"dead")
    os.utime(remote_expired, (now - 900.0, now - 900.0))

    local_dead = root / f"L004.bin.{atomic.host_tag()}.999999.444.tmp"
    local_dead.write_bytes(b"dead")

    removed = store.prune_stale_tmps(work=work)
    assert removed == 2
    assert remote_fresh.is_file()
    assert remote_live_hb.is_file()
    assert not remote_expired.exists()
    assert not local_dead.exists()


def test_exclusive_file_lock_live_same_host_no_reclaim_narrow_errnos_and_rate_limit(tmp_path: Path, monkeypatch):
    """Same-host live locks are never stale; _create_lock_file re-raises EIO; _fs_now handles age_m<0 & rate-limits."""
    import errno
    import platform

    # 1. Live same-host holder aged > stale_sec must return _snapshot_stale == False
    lp_same = tmp_path / "same_host.excl"
    old_t = time.time() - 3600.0
    lp_same.write_text(json.dumps({
        "host": platform.node(),
        "pid": os.getpid(),
        "start": workers.proc_start(os.getpid()),
        "ts": old_t,
        "token": "live-local",
    }))
    os.utime(lp_same, (old_t, old_t))
    snap_same = workers._read_lock_identity(lp_same)
    assert snap_same is not None
    assert workers._snapshot_stale(snap_same, 60.0, lock_dir=tmp_path) is False

    # 2. _create_lock_file must NOT swallow EIO/ENOSPC/EACCES, only NO_HARDLINK_ERRNOS
    def _boom_eio(_src, _dst):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(workers.os, "link", _boom_eio)
    try:
        workers._create_lock_file(tmp_path / "eio.excl", b"{}", "tok12345")
        raise AssertionError("expected OSError(EIO) to propagate")
    except OSError as exc:
        assert exc.errno == errno.EIO

    # NO_HARDLINK_ERRNOS (EOPNOTSUPP) falls back cleanly to O_CREAT|O_EXCL
    def _no_hardlink(_src, _dst):
        raise OSError(errno.EOPNOTSUPP, "no hardlinks")

    monkeypatch.setattr(workers.os, "link", _no_hardlink)
    res = workers._create_lock_file(tmp_path / "fallback.excl", b"{}", "tok12345")
    assert res is not None and (tmp_path / "fallback.excl").is_file()
    monkeypatch.undo()

    # 3. finally block skips unguarded unlink when reclaim_p acquisition fails (rguard is None)
    lp_guard = tmp_path / "rguard.excl"
    unlink_calls: list[Path] = []
    real_unlink_owned = workers._unlink_if_owned
    monkeypatch.setattr(workers, "_try_acquire_reclaim", lambda *_a, **_kw: None)
    monkeypatch.setattr(workers, "_unlink_if_owned", lambda p, *a: (unlink_calls.append(p), real_unlink_owned(p, *a))[1])
    # Shorten deadline inside finally via reclaim_p pre-existing and fast time step
    reclaim_p = lp_guard.with_name(f"{lp_guard.name}.reclaim")
    reclaim_p.write_text("{}")
    orig_time = time.time
    t_base = orig_time()
    step_t = [0.0]

    def _fast_time():
        step_t[0] += 0.6
        return t_base + step_t[0]

    with workers.exclusive_file_lock(lp_guard, stale_sec=60.0):
        monkeypatch.setattr(workers.time, "time", _fast_time)
    monkeypatch.undo()
    assert unlink_calls == [], f"must not call _unlink_if_owned when rguard is None, got {unlink_calls}"

    # 4. Negative skew (waiter clock BEHIND server: age_m < 0) probes _fs_now and rate-limits probes
    workers._FS_NOW_CACHE.clear()
    lp_neg = tmp_path / "neg_skew.excl"
    real_now = time.time()
    lp_neg.write_text(json.dumps({
        "host": "remote-node", "pid": 4242, "start": "1", "ts": real_now - 120.0, "token": "t",
    }))
    os.utime(lp_neg, (real_now - 120.0, real_now - 120.0))
    snap_neg = workers._read_lock_identity(lp_neg)
    assert snap_neg is not None

    probe_opens = [0]
    real_open = os.open

    def _count_probes(path, flags, *a, **kw):
        if ".clock_probe." in str(path):
            probe_opens[0] += 1
        return real_open(path, flags, *a, **kw)

    monkeypatch.setattr(workers.os, "open", _count_probes)
    # Waiter local clock is -300 s behind server -> age_m = (real_now - 300) - (real_now - 120) = -180 < 0
    monkeypatch.setattr(workers.time, "time", lambda: real_now - 300.0)
    for _ in range(20):
        assert workers._snapshot_stale(snap_neg, 60.0, lock_dir=tmp_path) is True
    assert probe_opens[0] == 1, f"expected 1 rate-limited probe, got {probe_opens[0]}"


def test_spill_dir_reclaimable_dotted_step_open_child_and_heartbeat(tmp_path: Path, monkeypatch):
    """spill_dir_reclaimable parses dotted step names, respects live child writes, and checks worker heartbeats."""
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    monkeypatch.setenv("FITQ_REMOTE_WORKER_TTL_MIN", "5")
    work = tmp_path / "work"
    wdir = work / workers.WORKERS_DIR
    capd = work / "capture"
    wdir.mkdir(parents=True)
    capd.mkdir(parents=True)
    now = time.time()
    old = now - 900.0

    # 1. Step name with '.' (L000.a001) + live remote heartbeat protects old spill dir
    sp_hb = capd / "L000.a001.spill.node-b.4242.123456"
    sp_hb.mkdir()
    os.utime(sp_hb, (old, old))
    (wdir / "node-b.4242.json").write_text(json.dumps({
        "host": "node-b", "pid": 4242, "start": "1", "t_start": now - 60.0, "t_active": now - 5.0,
    }))
    assert workers.spill_dir_reclaimable(sp_hb, alive=lambda _p: False) is False

    # 2. Old spill dir mtime with freshly-updated child file (active append) is NOT reclaimable
    sp_child = capd / "L000.a001.spill.node-c.5555.123456"
    sp_child.mkdir()
    child_f = sp_child / "s0000.pt"
    child_f.write_bytes(b"active")
    os.utime(sp_child, (old, old))
    assert workers.spill_dir_reclaimable(sp_child, alive=lambda _p: False) is False

    # 3. Once both child and dir age past TTL with no live heartbeat, it IS reclaimable
    os.utime(child_f, (old, old))
    assert workers.spill_dir_reclaimable(sp_child, alive=lambda _p: False) is True


def test_elastic_scheduler_no_collision_on_duplicate_multihost_pids_and_pcie_roots(tmp_path: Path):
    """ElasticScheduler keys workers by (host:pid) and host-qualified pcie_root so container PIDs never collide."""
    from fitq.convert.elastic_sched import ElasticRole, ElasticScheduler, read_elastic_state, resolve_worker_role

    # 4 GPUs across 2 hosts, ALL sharing identical container PID=42 or duplicate PIDs and identical pcie_root!
    w_entries = [
        {"host": "node-a", "pid": 42, "t_start": 1.0, "pcie_root": "pci0000:00/0000:00:02.0"},
        {"host": "node-a", "pid": 43, "t_start": 2.0, "pcie_root": "pci0000:00/0000:00:02.0"},
        {"host": "node-b", "pid": 42, "t_start": 3.0, "pcie_root": "pci0000:00/0000:00:02.0"},
        {"host": "node-b", "pid": 43, "t_start": 4.0, "pcie_root": "pci0000:00/0000:00:02.0"},
    ]
    sched = ElasticScheduler(
        tmp_path, "sig_mh",
        lead_pid=42, lead_host="node-a", lead_pcie_root="pci0000:00/0000:00:02.0",
        live_workers_fn=lambda _w, _m: w_entries,
    )
    plan = sched.refresh(window=2, pending_count=1)
    assert plan.enabled is True
    assert plan.n_gpus == 4
    assert plan.cap_gpus == 2 and plan.round_gpus == 2
    # Lead (node-a:42) + 1 worker from node-b (balanced across host-qualified pcie_root!)
    assert "node-a:42" in plan.capture_ids
    assert any(wid.startswith("node-b:") for wid in plan.capture_ids)
    assert len(set(plan.capture_ids) | set(plan.round_ids)) == 4

    st = read_elastic_state(tmp_path, sig="sig_mh")
    assert st is not None
    # node-a:42 is CAPTURE, node-b:43 is ROUND (even though node-a and node-b share identical PIDs 42 & 43!)
    assert resolve_worker_role(st, 42, sig="sig_mh", host="node-a") == ElasticRole.CAPTURE
    roles_b = {resolve_worker_role(st, 42, sig="sig_mh", host="node-b"), resolve_worker_role(st, 43, sig="sig_mh", host="node-b")}
    assert roles_b == {ElasticRole.CAPTURE, ElasticRole.ROUND}

    # Stolen capture attribution works with host:pid keys matching driver_workers CaptureShardCoordinator format
    # Verify p["host"] (NOT p["by"] == "worker"/"lead") is used to build per_worker_sec keys
    rnd_id = plan.round_ids[0]
    rnd_host, rnd_pid_s = rnd_id.rsplit(":", 1)
    parts = [
        {"by": "lead", "host": "node-a", "pid": 42, "slice": 0, "sec": 10.0},
        {"by": "worker", "host": rnd_host, "pid": int(rnd_pid_s), "slice": 1, "sec": 6.0},
    ]
    per_worker_sec: dict[int | str, float] = {}
    for p in parts:
        wkey: int | str = f"{p['host']}:{int(p.get('pid') or 0)}" if p.get("host") else int(p.get("pid") or 0)
        per_worker_sec[wkey] = per_worker_sec.get(wkey, 0.0) + max(0.0, float(p.get("sec") or 0.0))
    assert per_worker_sec == {"node-a:42": 10.0, rnd_id: 6.0}
    sched.record_capture_wall(10.0, slice_secs_by_pid=per_worker_sec)
    assert sched._stolen_cap_ema == 6.0

def test_lead_may_claim_uses_fs_clock_anchor_for_remote_workers(tmp_path: Path, monkeypatch):
    """Lead gating must not treat fresh remote heartbeats as expired under positive local clock skew."""
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    work = tmp_path / "work"
    wdir = work / workers.WORKERS_DIR
    wdir.mkdir(parents=True)
    real_now = time.time()
    hb = wdir / "node-b.4242.json"
    hb.write_text(json.dumps({
        "host": "node-b", "pid": 4242, "start": "999",
        "t_start": real_now - 100.0, "t_active": real_now - 10.0,
    }))
    monkeypatch.setattr(workers.time, "time", lambda: real_now + 300.0)
    assert workers.lead_may_claim(work, minutes=1.0, t0=real_now - 50.0) is False
    old = real_now - 300.0
    hb.write_text(json.dumps({
        "host": "node-b", "pid": 4242, "start": "999", "t_start": old, "t_active": old,
    }))
    os.utime(hb, (old, old))
    assert workers.lead_may_claim(work, minutes=1.0, t0=real_now - 50.0) is True


def test_default_single_host_filenames_match_main(tmp_path: Path, monkeypatch):
    """FITQ_MULTI_HOST unset keeps temp tags, worker registry names, and spill dirs identical to main."""
    monkeypatch.delenv("FITQ_MULTI_HOST", raising=False)
    assert atomic.tmp_tag() == str(os.getpid())
    assert atomic._tmp_path(tmp_path / "x.json").name == f"x.json.{os.getpid()}.tmp"
    sp = spill_dir(tmp_path, "L000")
    assert sp.name.split(".")[:2] == ["L000", "spill"] and len(sp.name.split(".")) == 4
    work = tmp_path / "work"
    workers.worker_beat(work, 1.0)
    assert (work / workers.WORKERS_DIR / f"{workers.platform.node()}.{os.getpid()}.json").is_file()
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    assert atomic.tmp_tag() == f"{atomic.host_tag()}.{os.getpid()}"
    sp_mh = spill_dir(tmp_path, "L000")
    assert len(sp_mh.name.split(".")) == 5 and sp_mh.name.split(".")[2] == atomic.host_tag()


def test_claim_owner_and_live_workers_anchor_remote_clocks_to_fs(tmp_path: Path, monkeypatch):
    """Positive local clock skew must not expire fresh remote heartbeats/claims; aged server mtimes do."""
    monkeypatch.setenv("FITQ_MULTI_HOST", "1")
    monkeypatch.setenv("FITQ_REMOTE_WORKER_TTL_MIN", "1")
    work = tmp_path / "work"
    wdir = work / workers.WORKERS_DIR
    tdir = work / "layers" / "L000.parts"
    wdir.mkdir(parents=True)
    tdir.mkdir(parents=True)
    real_now = time.time()
    hb = wdir / "node-b.4242.json"
    hb.write_text(json.dumps({
        "host": "node-b", "pid": 4242, "start": "999",
        "t_start": real_now - 100.0, "t_active": real_now - 10.0,
    }))
    cpath = tdir / "t0000.claim"
    cpath.write_text(json.dumps({"host": "node-b", "pid": 4242, "start": "999", "ts": real_now - 10.0}))
    monkeypatch.setattr(workers.time, "time", lambda: real_now + 300.0)
    assert workers.claim_owner(cpath, work=work) == "busy"
    assert len(workers.live_workers(work, minutes=1.0)) == 1
    # Claim timestamp fallback (no heartbeat) also anchors to shared-FS mtime.
    hb.unlink()
    assert workers.claim_owner(cpath, work=work) == "busy"
    old = real_now - 300.0
    os.utime(cpath, (old, old))
    assert workers.claim_owner(cpath, work=work) == "stale"
    hb.write_text(json.dumps({
        "host": "node-b", "pid": 4242, "start": "999", "t_start": old, "t_active": old,
    }))
    os.utime(hb, (old, old))
    assert workers.live_workers(work, minutes=1.0) == []


def test_unlink_layer_preserves_live_excl_lock(tmp_path: Path):
    """unlink_layer must not remove the shared .excl lock file that a live worker may hold."""
    from fitq.convert.shared_experts import SharedExpertStore

    store = SharedExpertStore(tmp_path)
    excl = store.lock_path("L000").with_suffix(".excl")
    excl.write_text("held")
    store.unlink_layer("L000")
    assert excl.is_file()
