# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fault-injection regression tests for crash-resume durability and premature-deletion guards."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.convert import assembly as fq_assembly
from fitq.convert import capture as fq_capture
from fitq.convert import expert_tap_fast as fq_etap
from fitq.convert import hout as fq_hout
from fitq.convert import hout_plan as fq_hout_plan
from fitq.convert import hout_reduce as fq_hout_reduce
from fitq.convert import shared_experts as fq_shx
from fitq.convert.runtime import atomic as fq_atomic
from fitq.convert.runtime import capshard as fq_capshard
from fitq.convert.runtime import preflight as fq_preflight
from fitq.convert.runtime import subprocess_orch as fq_orch
from fitq.convert.runtime import ux as fq_ux
from fitq.convert.runtime import workers as fq_workers
from fitq.eval_shards import save_shard_payload
from fitq.format import writer as fq_writer
from fitq.text import ingest as fq_ingest


def _write_fake_proc(
    proc_root: Path,
    pid: int,
    *,
    state: str = "S",
    start_ticks: int = 12345,
    cmdline: str = "python -m fitq quantize",
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    fields = [state] + ["0"] * 18 + [str(start_ticks), "0"]
    (pdir / "stat").write_text(f"{pid} (python) " + " ".join(fields) + "\n", encoding="utf-8")
    (pdir / "cmdline").write_bytes(cmdline.replace(" ", "\x00").encode("utf-8") + b"\x00")


def test_reap_stale_shm_preserves_resumable_work_streams_etap_capshard_and_ex(tmp_path: Path):
    """collect_resumable_shm_paths protects streams, shared_experts, etap, and capshard shm dirs across crash-resume."""
    fake_shm = tmp_path / "shm"
    fake_proc = tmp_path / "proc"
    work = tmp_path / "work"
    fake_shm.mkdir()
    fake_proc.mkdir()
    work.mkdir()

    dead_pid = 410001
    d_streams = fq_ux.make_fitq_shm_dir("streams", "st1", shm_root=fake_shm, pid=dead_pid)
    d_ex = fq_ux.make_fitq_shm_dir("ex", "ex1", shm_root=fake_shm, pid=dead_pid)
    d_etap = fq_ux.make_fitq_shm_dir("etap", "et1", shm_root=fake_shm, pid=dead_pid)
    d_cap = fq_ux.make_fitq_shm_dir("capshard", "cs1", shm_root=fake_shm, pid=dead_pid)
    d_orphan = fq_ux.make_fitq_shm_dir("clean", "orp1", shm_root=fake_shm, pid=dead_pid)
    for d, kind in ((d_streams, "streams"), (d_ex, "ex"), (d_etap, "etap"), (d_cap, "capshard"), (d_orphan, "clean")):
        fq_ux.write_shm_owner_meta(d, kind=kind, pid=dead_pid, proc_root=fake_proc)
        (d / "data.bin").write_bytes(b"payload")

    # Wire durable work-dir crash-resume pointers to all 4 active resumable dirs
    (work / "streams").mkdir()
    (work / "streams" / "placement.json").write_text(
        json.dumps({"h0": str(d_streams), "h1": str(d_streams)}), encoding="utf-8"
    )
    (work / "shared_experts").mkdir()
    (work / "shared_experts" / "placement.json").write_text(
        json.dumps({"sig": "abc", "dir": str(d_ex), "is_shm": True}), encoding="utf-8"
    )
    spill = work / "capture" / "L000.spill.1.2"
    spill.mkdir(parents=True)
    (spill / "etap_gram.shm.loc").write_text(str(d_etap), encoding="utf-8")
    cs_l = work / "capshard" / "L000"
    cs_l.mkdir(parents=True)
    (cs_l / "accum.loc").write_text(str(d_cap), encoding="utf-8")

    def _dead_kill(_p: int, _s: int) -> None:
        raise ProcessLookupError(_p)

    preserved = fq_ux.collect_resumable_shm_paths(work)
    assert preserved == {d_streams, d_ex, d_etap, d_cap}

    reaped = fq_ux.reap_stale_fitq_shm(fake_shm, proc_root=fake_proc, kill_fn=_dead_kill, preserve=preserved)
    assert reaped == [d_orphan]
    assert not d_orphan.exists()
    for d in (d_streams, d_ex, d_etap, d_cap):
        assert d.is_dir() and (d / "data.bin").read_bytes() == b"payload"


def test_multi_owner_shm_survives_creator_exit_and_resume_refreshes_owner(tmp_path: Path):
    """Multi-peer SHM dirs stay live if ANY peer is alive, and stream resume refreshes dead creator PID."""
    fake_shm = tmp_path / "shm"
    fake_proc = tmp_path / "proc"
    fake_shm.mkdir()
    fake_proc.mkdir()

    pid_creator = 420001
    pid_peer = 420002
    _write_fake_proc(fake_proc, pid_creator, state="S", start_ticks=1001, cmdline="python -m fitq.convert.hout")
    _write_fake_proc(fake_proc, pid_peer, state="S", start_ticks=2002, cmdline="python -m fitq.convert.hout")

    live_pids = {pid_creator, pid_peer}

    def _kill(p: int, sig: int) -> None:
        assert sig == 0
        if p not in live_pids:
            raise ProcessLookupError(p)

    d_ex = fq_ux.make_fitq_shm_dir("ex", "peer1", shm_root=fake_shm, pid=pid_creator)
    fq_ux.register_shm_owner(d_ex, kind="ex", pid=pid_creator, proc_root=fake_proc, kill_fn=_kill)
    fq_ux.register_shm_owner(d_ex, kind="ex", pid=pid_peer, proc_root=fake_proc, kill_fn=_kill)

    # Creator finishes and exits while peer is still active: reaper MUST NOT delete d_ex!
    live_pids.remove(pid_creator)
    assert fq_ux.reap_stale_fitq_shm(fake_shm, proc_root=fake_proc, kill_fn=_kill) == []
    assert d_ex.is_dir()

    # Once BOTH creator and peer exit, reaper cleans d_ex cleanly.
    live_pids.remove(pid_peer)
    assert fq_ux.reap_stale_fitq_shm(fake_shm, proc_root=fake_proc, kill_fn=_kill) == [d_ex]
    assert not d_ex.exists()

    # Stream resume: placement.json points to a shm dir whose original creator PID is now dead.
    # resolve_auto_stream_roots must refresh .fitq_owner.json to current live PID so a subsequent reap spares it.
    tdir = tmp_path / "tdir"
    (tdir / "streams").mkdir(parents=True)
    d_st = fq_ux.make_fitq_shm_dir("streams", "res1", shm_root=fake_shm, pid=pid_creator)
    fq_ux.write_shm_owner_meta(d_st, kind="streams", pid=pid_creator, proc_root=fake_proc)
    (tdir / "streams" / "placement.json").write_text(json.dumps({"h0": str(d_st), "h1": str(d_st)}), encoding="utf-8")

    roots, auto_dir = fq_assembly.resolve_auto_stream_roots(
        stream_dirs=None,
        tdir=tdir,
        work=tmp_path / "work",
        sig="sig1",
        est_stream_bytes=1 << 20,
        resumed=True,
        log=lambda *_: None,
        shm_root=fake_shm,
    )
    assert auto_dir == d_st and roots[0] == d_st
    meta = json.loads((d_st / fq_ux.FITQ_SHM_OWNER_FILE).read_text(encoding="utf-8"))
    assert meta["pid"] == os.getpid()
    # Even without preserve, concurrent reaper sees our live PID and leaves d_st untouched!
    assert fq_ux.reap_stale_fitq_shm(fake_shm, proc_root=fake_proc, kill_fn=_kill) == []
    assert d_st.is_dir()


def test_attach_peer_shared_experts_recovers_after_vanished_shm_reboot(tmp_path: Path, monkeypatch):
    """After reboot wipes /dev/shm/fitq-ex-*, attach_peer_shared_experts re-initializes cleanly instead of stuck peer."""
    root = tmp_path / "sr_work"
    (root / "shared_experts").mkdir(parents=True)
    vanished = tmp_path / "gone_shm" / "fitq-ex-999999-vanished"
    place_p = root / "shared_experts" / fq_shx.PLACEMENT_FILE
    sig = hashlib.sha256(f"test_seed:{tmp_path / 'model'}:torch.bfloat16".encode()).hexdigest()[:24]
    place_p.write_text(json.dumps({"sig": sig, "dir": str(vanished), "is_shm": True}), encoding="utf-8")

    # Force disk placement for the recreated store so test doesn't depend on /dev/shm size
    monkeypatch.setenv("FITQ_SHARED_EXPERTS", "disk")
    configured: list = []

    class _FakeArch:
        moe = True
        path = tmp_path / "model"
        dtype = torch.bfloat16

        def configure_shared_experts(self, store):
            configured.append(store)

    store = fq_shx.attach_peer_shared_experts(
        _FakeArch(),
        root,
        sig=sig,
        est_layer_bytes=1 << 20,
        log=lambda *_: None,
    )
    assert store is not None
    assert len(configured) == 1
    assert store.is_lead is True
    # placement.json must have been rewritten to the live recreated directory, NOT left pointing at vanished!
    new_doc = json.loads(place_p.read_text(encoding="utf-8"))
    assert new_doc["dir"] != str(vanished)
    assert Path(new_doc["dir"]).is_dir()
    store.cleanup()


def test_precomputed_etap_write_index_survives_sigint_cleanup_guard(tmp_path: Path):
    """Once PrecomputedExpertGrams.write_index publishes cp, SIGINT cleanup must NOT delete its shm gram binary."""
    fake_shm = tmp_path / "shm"
    fake_shm.mkdir()
    sdir = fq_ux.make_fitq_shm_dir("etap", "layer0", shm_root=fake_shm)
    fq_ux.register_shm_owner(sdir, kind="etap")
    fq_ux.register_shm_cleanup_path(sdir)

    spill_dir = tmp_path / "capture" / "L000.spill.1.2"
    spill_dir.mkdir(parents=True)
    E, D, I = 2, 4, 4
    _, _, tot_elems = fq_etap._triu_layout(E, D, I)
    bp = sdir / "L000.calls.etap_gram.bin"
    mm = fq_etap._mmap_triu_bin(bp, tot_elems, torch.float32, shared=True, create_zero=True)
    mm.fill_(1.0)
    del mm

    grams = fq_etap.PrecomputedExpertGrams(
        E=E,
        D=D,
        I=I,
        N=8,
        Wsum=None,
        gvec=torch.ones(E),
        n=torch.tensor([4, 4]),
        n_calls=1,
        finalized_f32=True,
        bin_path=bp,
        spill_dir=spill_dir,
        shm_dir=sdir,
    )
    cp = tmp_path / "capture" / "L000.calls.pt"
    grams.write_index(cp)

    # Simulate SIGINT/SIGTERM calling cleanup_registered_shm_paths(): indexed shm binary MUST survive for resume!
    fq_ux.cleanup_registered_shm_paths()
    assert bp.is_file()
    loaded = fq_capture.load_calls(cp)
    assert isinstance(loaded, fq_etap.PrecomputedExpertGrams)

    # Once the layer commits, drop_spill() cleans up the shm dir cleanly.
    fq_capture.drop_spill(tmp_path / "capture", "L000")
    assert not sdir.exists()


def test_capshard_accum_resume_detects_missing_or_truncated_bin(tmp_path: Path):
    """_accum_healthy_for_resume rejects missing/truncated H_*.bin files so open_plan resets cleanly."""
    d = tmp_path / "L000"
    d.mkdir()
    plan = {"format": fq_capshard.FORMAT, "sig": "s1", "layer": 0, "k": 2, "stats": True, "slices": [[0, 2], [2, 4]]}
    pid = fq_capshard.plan_id(plan)
    fq_capshard.write_accum_state(d, fq_capshard.AccumState.ACTIVE)
    (d / "plan.json").write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")

    adir = tmp_path / "shm_acc"
    adir.mkdir()
    (d / "accum.loc").write_text(str(adir), encoding="utf-8")
    (adir / "meta.json").write_text(
        json.dumps({"plan": pid, "keys": ["q"], "shapes": {"q": [4, 4]}, "slices": [0], "has_up": False}),
        encoding="utf-8",
    )
    h_bin = adir / "H_0000.bin"
    h_bin.write_bytes(b"\x00" * (4 * 4 * 8))
    fq_capshard.save_partial(d, 0, {"format": fq_capshard.FORMAT, "plan": pid, "slice": 0, "reduced": True})

    assert fq_capshard._accum_healthy_for_resume(d, plan) is True

    # Truncate H_0000.bin -> must be detected as unhealthy and reset by open_plan!
    h_bin.write_bytes(b"\x00" * 16)
    assert fq_capshard._accum_healthy_for_resume(d, plan) is False
    assert fq_capshard.open_plan(d, plan) is False
    assert not (d / "part_0.pt").exists()


def test_hout_bwd_drains_async_save_before_state_advances_and_x_unlinks(tmp_path: Path, monkeypatch):
    """Fault injection: slow async save in hout backward MUST finish & record in state.json BEFORE state advances."""
    from fitq.convert.families.base import FamilyAdapter
    from tests.test_crash_resume_fault import _make_tiny_multilayer_qwen3

    mdir = _make_tiny_multilayer_qwen3(tmp_path, n_layers=2, hidden=32, inter=64, vocab=64)
    from fitq.convert.families import load_arch

    arch = load_arch(mdir, device="cpu", dtype=torch.bfloat16)
    ids = torch.randint(4, 60, (2, 16), dtype=torch.int64)
    text = {
        "text_id": "t1",
        "ids_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        "rows": 2,
        "base_ids_sha256": fq_hout.ids_sha256(ids),
    }
    out_dir = tmp_path / "hout_out"
    work_dir = tmp_path / "hout_work"

    orig_save = fq_hout.atomic_hash_torch_save
    orig_json = fq_hout._atomic_json
    violations: list[str] = []

    def _slow_save(obj, dst_path, *args, **kw):
        time.sleep(0.12)
        return orig_save(obj, dst_path, *args, **kw)

    def _check_state_write(p: Path, obj: dict):
        if Path(p).name == "state.json" and isinstance(obj, dict):
            # When backward advances past layer 1 (next == 0 in bwd), layer001.pt MUST already be saved & recorded!
            if obj.get("phase") == "bwd" and obj.get("next") == 0:
                if "layer001.pt" not in (obj.get("files") or {}):
                    violations.append("state.json advanced to layer 0 before layer001.pt was recorded in st['files']")
                if not (out_dir / "layer001.pt").is_file():
                    violations.append("state.json advanced to layer 0 before layer001.pt existed on disk")
        return orig_json(p, obj)

    monkeypatch.setattr(fq_hout, "atomic_hash_torch_save", _slow_save)
    monkeypatch.setattr(fq_hout, "_atomic_json", _check_state_write)

    fq_hout.build(
        arch, ids, out_dir, seed=0, text=text, work_dir=work_dir,
        budget_min=None, log=lambda *_: None, row_chunk=2, segment=1,
    )
    assert violations == [], f"hout async-save crash-resume violations: {violations}"
    assert (out_dir / "manifest.json").is_file()


def test_hout_reduce_single_atomic_manifest_and_valid_check(tmp_path: Path, monkeypatch):
    """SharedHoutReducer.finalize_manifest writes out/manifest.json ONCE with shared_reduce metadata included."""
    out_dir = tmp_path / "hout_out"
    work_dir = tmp_path / "sr_work"
    out_dir.mkdir()
    work_dir.mkdir()

    ids = torch.randint(0, 32, (4, 8), dtype=torch.int64)
    text = {
        "text_id": "t",
        "ids_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        "rows": 4,
        "base_ids_sha256": fq_hout.ids_sha256(ids),
    }
    l0 = out_dir / "layer000.pt"
    sha0 = fq_orch.atomic_hash_torch_save({"dense": {}}, l0)

    # Create rank metadata for 2 ranks covering 2 rows each
    for r, (r0, r1) in enumerate(((0, 2), (2, 4))):
        meta = {
            "builder": fq_hout_plan.BUILDER,
            "version": fq_hout_plan.VERSION,
            "model": {"path": "/fake/model"},
            "row0": r0,
            "rows": r1 - r0,
            "seq_len": 8,
            "seed": 0,
            "rows_sha256": fq_hout.ids_sha256(ids[r0:r1]),
            "commit": "0" * 12,
            "seconds": 1.0,
            "labels": "sampled",
            "arithmetic": "fp32",
            "code_sha256": "0" * 64,
            "signature": {
                "builder": fq_hout_plan.BUILDER,
                "version": fq_hout_plan.VERSION,
                "model": {"path": "/fake/model"},
                "seq_len": 8,
                "seed": 0,
            },
        }
        (work_dir / f"rank_{r}_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    reducer = fq_hout_reduce.SharedHoutReducer(
        work_dir=work_dir,
        stage_dir=work_dir / "stage",
        out_dir=out_dir,
        n_ranks=2,
        n_chunks=1,
        ids=ids,
        text=text,
        seed=0,
        n_layers=1,
        has_mtp=False,
        log=lambda *_: None,
    )
    reducer.reconcile_on_startup()
    reducer.state["final_files"]["layer000.pt"] = sha0
    assert hasattr(reducer, "_state_lock")

    man_writes: list[dict] = []
    orig_atomic = fq_hout_plan._atomic_json

    def _spy_atomic(p: Path, obj: dict):
        if Path(p) == out_dir / "manifest.json":
            man_writes.append(dict(obj))
        return orig_atomic(p, obj)

    monkeypatch.setattr(fq_hout_plan, "_atomic_json", _spy_atomic)
    reducer.finalize_manifest(["layer000.pt"])

    # MUST be written exactly ONCE, already containing shared_reduce!
    assert len(man_writes) == 1
    assert "shared_reduce" in man_writes[0]
    assert man_writes[0]["shared_reduce"]["n_ranks"] == 2

    # Corrupt manifest.json MUST NOT pass has_valid_hout_manifest
    (out_dir / "manifest.json").write_text("{truncated", encoding="utf-8")
    assert fq_orch.has_valid_hout_manifest(out_dir) is False


def test_preflight_recovers_mid_publish_and_post_convert_crash_while_refusing_unrelated(tmp_path: Path):
    """Preflight allows recovery from post-convert / mid-publish crash of THIS run, refuses unrelated checkpoints."""
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    out_dir.mkdir()
    work_dir.mkdir()
    plan = {"work": str(work_dir), "out": str(out_dir)}
    sig_fn = lambda _p: "plan-sig-123"  # noqa: E731

    # 1. Unrelated existing shard -> MUST REFUSE!
    (out_dir / "model-00001-of-00002.safetensors").write_bytes(b"unrelated")
    with pytest.raises(RuntimeError):
        fq_preflight.check_out_overwrite_preflight(plan, plan_signature_fn=sig_fn)

    # 2. Matching pipeline_state (convert=running) + state.json phase=write + NO manifest -> mid-publish crash -> ALLOW!
    (work_dir / "pipeline_state.json").write_text(
        json.dumps({"format": "fitq-pipeline-state/1", "signature": "plan-sig-123", "stages": {"convert": {"state": "running"}}}),
        encoding="utf-8",
    )
    (work_dir / "state.json").write_text(json.dumps({"phase": "write", "sig": "s1"}), encoding="utf-8")
    fq_preflight.check_out_overwrite_preflight(plan, plan_signature_fn=sig_fn)

    # 3. Existing fitq_manifest.json while state.json is NOT 'done' -> MUST REFUSE!
    (out_dir / "fitq_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        fq_preflight.check_out_overwrite_preflight(plan, plan_signature_fn=sig_fn)

    # 4. Crash right after driver marked state.json phase=done + wrote fitq_manifest.json -> ALLOW recovery!
    (work_dir / "state.json").write_text(json.dumps({"phase": "done", "sig": "s1"}), encoding="utf-8")
    fq_preflight.check_out_overwrite_preflight(plan, plan_signature_fn=sig_fn)


def test_ingest_corrupt_tokens_pt_raises_ingest_error_for_clean_rebuild(tmp_path: Path):
    """Truncated/corrupted tokens.pt raises IngestError in _verify_prebuilt_calib_dir so ingest rebuilds cleanly."""
    cdir = tmp_path / "calib"
    cdir.mkdir()
    (cdir / "tokens.pt").write_bytes(b"not-a-valid-torch-archive")
    (cdir / "manifest.json").write_text(
        json.dumps({"format": "fitq-calib-ingest/1", "files": {"tokens.pt": {"ids_sha256": "0" * 64}}}),
        encoding="utf-8",
    )
    with pytest.raises(fq_ingest.IngestError):
        fq_ingest._verify_prebuilt_calib_dir(cdir)


def test_subprocess_orch_skips_valid_hybrid_shard_and_reruns_malformed_shard(tmp_path: Path):
    """Sensitivity shard skip handles hybrid_shard_*_of_*.json and refuses malformed {} shard files."""
    s0 = tmp_path / "sh0"
    s1 = tmp_path / "sh1"
    s0.mkdir()
    s1.mkdir()
    # Shard 0: valid hybrid shard JSON -> MUST be skipped
    (s0 / "hybrid_shard_0_of_2.json").write_text(
        json.dumps({"schema": "fitq-sensitivity-hybrid-shard/1", "shard": 0, "num_shards": 2}),
        encoding="utf-8",
    )
    # Shard 1: malformed empty JSON -> MUST NOT be skipped!
    (s1 / "hybrid_shard_1_of_2.json").write_text("{}", encoding="utf-8")

    spawned: list[str] = []

    class _DoneProc:
        def wait(self) -> int:
            return 0

    def _fake_spawn(_mod, argv, extra_env=None):
        spawned.append(" ".join(argv))
        return _DoneProc()

    stage = {
        "name": "sensitivity",
        "module": "fitq.budget.looped_hybrid_sens",
        "multi_gpu": {
            "mode": "shard_merge",
            "shards": [
                {"shard": "0/2", "out": str(s0), "argv": ["--shard", "0/2"]},
                {"shard": "1/2", "out": str(s1), "argv": ["--shard", "1/2"]},
            ],
            "merge_argv": ["--merge", str(s0), str(s1), "--out", str(tmp_path / "merged")],
        },
    }
    rc = fq_orch.run_parallel_shard_merge(
        stage,
        spawn_stage_fn=_fake_spawn,
        run_stage_fn=lambda _m, _a, extra_env=None: 0,
        terminate_procs_fn=lambda _ps: None,
    )
    assert rc == 0
    assert len(spawned) == 1 and "--shard 1/2" in spawned[0]


def test_atomic_save_helpers_unlink_tmp_on_exception(tmp_path: Path, monkeypatch):
    """Failing writes across atomic save helpers leave zero stale .tmp files and preserve existing targets."""
    def _boom(*_a, **_kw):
        raise OSError("injected ENOSPC")

    # 1. atomic_hash_torch_save
    p1 = tmp_path / "a.pt"
    p1.write_bytes(b"orig")
    with monkeypatch.context() as mp:
        mp.setattr(torch, "save", _boom)
        with pytest.raises(OSError):
            fq_orch.atomic_hash_torch_save({"x": 1}, p1)
    assert p1.read_bytes() == b"orig"
    assert not list(tmp_path.glob("*.tmp"))

    # 2. workers.save_part & save_dense_task
    p2 = tmp_path / "part.pt"
    with monkeypatch.context() as mp:
        mp.setattr(torch, "save", _boom)
        with pytest.raises(OSError):
            fq_workers.save_part(p2, {"x": 1})
        with pytest.raises(OSError):
            fq_workers.save_dense_task(tmp_path / "dense.pt", {"H": {}})
    assert not list(tmp_path.glob("*.tmp"))

    # 3. eval_shards.save_shard_payload
    with monkeypatch.context() as mp:
        mp.setattr(np, "savez", _boom)
        with pytest.raises(OSError):
            save_shard_payload(tmp_path / "ev.npz", {"ok": True}, {})
    assert not list(tmp_path.glob("*.tmp"))

    # 4. capture.SpilledCalls.write_index
    sc = fq_capture.SpilledCalls(tmp_path / "sp")
    with monkeypatch.context() as mp:
        mp.setattr(torch, "save", _boom)
        with pytest.raises(OSError):
            sc.write_index(tmp_path / "L000.calls.pt")
    assert not list(tmp_path.glob("*.tmp"))

    # 5. writer.save_prepacked_source
    from fitq.format.records import ExactTensor

    with monkeypatch.context() as mp:
        mp.setattr(torch, "save", _boom)
        with pytest.raises(OSError):
            fq_writer.save_prepacked_source(
                tmp_path / "L000.pt",
                ExactTensor(name="a.0.norm.weight", tensor=torch.ones(4, dtype=torch.bfloat16)),
                names=fq_writer.Names("a.", "b", "c", "d"),
            )
    assert not list(tmp_path.glob("*.tmp*"))


def test_write_stats_sidecar_atomic_no_corrupt_on_error(tmp_path: Path, monkeypatch):
    """write_stats_sidecar writes atomically via atomic_write_bytes and preserves prior file on error."""
    from fitq.format.header import STATS_NAME, write_stats_sidecar

    folder = tmp_path / "ckpt"
    folder.mkdir()
    ent = write_stats_sidecar(folder, {"a": 1})
    orig = (folder / STATS_NAME).read_bytes()
    assert ent["bytes"] == len(orig)

    # Non-finite float must fail cleanly without truncating or corrupting the existing stats sidecar!
    with pytest.raises(Exception):
        write_stats_sidecar(folder, {"bad": float("nan")})
    assert (folder / STATS_NAME).read_bytes() == orig
    assert not list(folder.glob("*.tmp*"))



def test_resume_after_expert_gram_loss(tmp_path):
    """Crash behind the capture pointer, lose only the indexed binary, then replay on CPU."""
    import subprocess
    import sys
    import tempfile

    from tests.test_speed_s6_moe_pipe import _logical_fitq_digest, _make_calib_dir, _make_moe_fixture
    from fitq.format.container import MANIFEST_NAME

    model = _make_moe_fixture(tmp_path / "model", n_layers=2, E=4, top_k=2)
    calib = _make_calib_dir(tmp_path / "calib", torch.arange(64).reshape(4, 16))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", FITQ_SHM_STREAMS="0", FITQ_UPSTREAM="0", FITQ_SHARED_EXPERTS="0")
    args = ["--model", str(model), "--text", str(calib), "--calib-n", "4", "--coverage", "none",
            "--format", "2.0-dev", "--bits", "4", "--code", "fq4", "--rounding", "onesided",
            "--role-code", "attn=plain8", "--role-code", "mlp=plain8", "--role-code", "experts=plain8",
            "--role-code", "shared=plain8",
            "--head", "int8row", "--mtp", "omit", "--device", "cpu", "--write-procs", "1",
            "--expert-workers", "--pipeline", "1", "--lead-claim-idle-min", "0", "--keep-work"]

    def run(label, script, rc):
        isolated = "from fitq.convert.runtime import ux; ux.reap_stale_fitq_shm = lambda **kw: []\n"
        cmd = [sys.executable, "-c", isolated + script, *args, "--out", str(tmp_path / label),
               "--work", str(tmp_path / (label + "_work"))]
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        assert proc.returncode == rc, proc.stdout
        return proc.stdout

    normal = "from fitq.convert import driver; driver.main()"
    run("clean", normal, 0)
    work = tmp_path / "retry_work"
    cp = work / "capture/L001.calls.pt"
    shm = Path("/dev/shm")
    with tempfile.TemporaryDirectory(dir=shm if os.access(shm, os.W_OK) else tmp_path) as scratch:
        blob = Path(scratch) / "gram.bin"
        env["TEST_GRAM"] = str(blob)
        # CPU capture normally spills calls. Publish an online index at the same
        # commit boundary to exercise the shared-memory protocol without a GPU.
        run("retry", """
import os, torch
from pathlib import Path
from fitq.convert import driver, expert_tap_fast as tap
from fitq.convert.runtime import atomic
save = atomic.atomic_write_json
def crash(path, obj, *args, **kwargs):
    save(path, obj, *args, **kwargs)
    if path.name == "state.json" and obj.get("next") == 2:
        cp = path.parent / "capture/L001.calls.pt"
        assert cp.is_file() and (path.parent / "layers/L000.pt").is_file()
        bp = Path(os.environ["TEST_GRAM"])
        bp.write_bytes(bytes(4 * tap._triu_layout(4, 128, 64)[2]))
        tap.PrecomputedExpertGrams(E=4, D=128, I=64, N=64, Wsum=None, gvec=torch.ones(4),
            n=torch.ones(4), n_calls=1, finalized_f32=True, bin_path=bp).write_index(cp)
        os._exit(99)
atomic.atomic_write_json = crash
driver.main()
""", 99)
        assert fq_capture.load_calls(cp).bin_path == blob
        blob.unlink()
        with pytest.raises(FileNotFoundError, match="gram binary"):
            fq_capture.load_calls(cp)
    committed = work / "layers/L000.pt"
    stamp = committed.stat().st_mtime_ns
    assert "L001: lost capture backing" in run("retry", normal, 0)
    assert not cp.exists() and committed.stat().st_mtime_ns == stamp
    ref = _logical_fitq_digest(tmp_path / "clean" / MANIFEST_NAME)
    assert ref[1] and _logical_fitq_digest(tmp_path / "retry" / MANIFEST_NAME) == ref


def test_recover_missing_captures_purges_stale_capshard_dirs(tmp_path: Path):
    """Rewinding state['next'] to 0 must purge pre-rewind capshard/L* dirs so workers cannot claim them."""
    from fitq.convert import expert_tap_fast as tap
    from fitq.convert.moe_pipe import recover_missing_captures
    from fitq.convert.runtime import capshard

    work = tmp_path / "work"
    tdir = tmp_path / "transient"
    capd = tdir / "capture"
    sroot = tdir / "capshard"
    (work / "layers").mkdir(parents=True)
    capd.mkdir(parents=True)
    sroot.mkdir(parents=True)

    # Plant an open L001 capture whose backing gram binary is missing.
    cp = capd / "L001.calls.pt"
    missing_bin = tmp_path / "gone_gram.bin"
    missing_bin.write_bytes(bytes(4 * tap._triu_layout(4, 128, 64)[2]))
    tap.PrecomputedExpertGrams(
        E=4, D=128, I=64, N=64, Wsum=None, gvec=torch.ones(4),
        n=torch.ones(4), n_calls=1, finalized_f32=True, bin_path=missing_bin,
    ).write_index(cp)
    missing_bin.unlink()

    # Plant a stale pre-rewind capshard/L003 dir + a card lock file that must survive.
    stale_dir = capshard.layer_dir(sroot, 3)
    plan3 = capshard.make_plan(3, 1, 2, 4, 8, 8, True, True, True, None, "sig_test")
    capshard.open_plan(stale_dir, plan3)
    (sroot / "card.test-uuid.lock").write_text("")

    state = {"next": 3, "parity": 1, "phase": "trunk", "layers": {"1": "captured", "3": "uncaptured"}}
    saved: list[dict] = []
    logs: list[str] = []
    recover_missing_captures(
        work, capd, {0, 1, 2, 3}, state,
        lambda: saved.append(dict(state)),
        logs.append,
        shard_root=sroot,
    )

    assert state["next"] == 0 and state["parity"] == 0 and state["phase"] == "trunk"
    assert saved and not cp.exists()
    assert not stale_dir.exists(), "stale pre-rewind capshard/L003 must be purged on rewind"
    assert (sroot / "card.test-uuid.lock").is_file(), "card lock files must not be removed"
    assert any("L001: lost capture backing" in line for line in logs)


def test_prune_stale_capshard_dirs_and_missing_etap_base_backing(tmp_path: Path):
    """prune_stale_dirs removes off-step, wrong-parity, and missing-etap-backing capshard dirs."""
    from fitq.convert.runtime import capshard

    sroot = tmp_path / "capshard"
    sroot.mkdir()
    sig = "sig_abc"

    # 1) Intact current-step dir (layer 2, parity 0) -> kept.
    d_keep = capshard.layer_dir(sroot, 2)
    plan_keep = capshard.make_plan(2, 0, 2, 4, 8, 8, True, True, True, None, sig)
    capshard.open_plan(d_keep, plan_keep)

    # 2) Future-step stale dir (layer 5) -> pruned.
    d_future = capshard.layer_dir(sroot, 5)
    capshard.open_plan(d_future, capshard.make_plan(5, 1, 2, 4, 8, 8, True, True, True, None, sig))

    # 3) Past-step stale dir (layer 0) -> pruned.
    d_past = capshard.layer_dir(sroot, 0)
    capshard.open_plan(d_past, capshard.make_plan(0, 0, 2, 4, 8, 8, True, True, True, None, sig))

    # 4) Card lock file -> untouched.
    lock_f = sroot / "card.keep.lock"
    lock_f.write_text("")

    removed = capshard.prune_stale_dirs(sroot, keep_ord=2, keep_parity=0, sig=sig)
    assert removed == 2
    assert d_keep.is_dir()
    assert not d_future.exists() and not d_past.exists()
    assert lock_f.is_file()

    # 5) Missing etap_base.loc backing dir on current step -> pruned before workers can race into it.
    gone_etap = tmp_path / "deleted_etap_shm"
    (d_keep / "etap_base.loc").write_text(str(gone_etap))
    assert not capshard._accum_healthy_for_resume(d_keep, plan_keep)
    assert capshard.prune_stale_dirs(sroot, keep_ord=2, keep_parity=0, sig=sig) == 1
    assert not d_keep.exists()

    # 6) reduce_online_base_gram raises AccumCorruptError (not raw FileNotFoundError) if backing vanishes.
    d_corrupt = capshard.layer_dir(sroot, 2)
    capshard.open_plan(d_corrupt, plan_keep)
    (d_corrupt / "etap_base.loc").write_text(str(gone_etap))

    class _FakeOnline:
        E, D, I = 2, 4, 4
        n_calls = 1
        finalized_f32 = False
        def flush(self):
            pass
        def triu_size(self):
            return 2 * (4 * 5 // 2 + 4 * 5 // 2)

    with pytest.raises(capshard.AccumCorruptError, match="shared base_gram backing missing"):
        capshard.reduce_online_base_gram(d_corrupt, plan_keep, 0, _FakeOnline())

    # 7) Truncated etap_base.bin raises AccumCorruptError instead of silently zeroing via mmap.
    trunc_dir = tmp_path / "trunc_etap"
    trunc_dir.mkdir()
    (trunc_dir / "etap_base.bin").write_bytes(b"\x00" * 16)
    (d_corrupt / "etap_base.loc").write_text(str(trunc_dir))
    with pytest.raises(capshard.AccumCorruptError, match="size mismatch"):
        capshard.reduce_online_base_gram(d_corrupt, plan_keep, 0, _FakeOnline())

    # 8) Wrong parity, wrong sig, non-dict plan.json, unknown format, and recreated COMP stream -> all pruned.
    d_bad_par = capshard.layer_dir(sroot, 2)
    capshard.open_plan(d_bad_par, capshard.make_plan(2, 1, 2, 4, 8, 8, True, True, True, None, sig))
    assert capshard.prune_stale_dirs(sroot, keep_ord=2, keep_parity=0, sig=sig) == 1
    assert not d_bad_par.exists()

    d_nondict = capshard.layer_dir(sroot, 2)
    d_nondict.mkdir()
    (d_nondict / "plan.json").write_text("[]")
    assert capshard.read_plan(d_nondict) is None
    assert capshard.prune_stale_dirs(sroot, keep_ord=2, keep_parity=0, sig=sig) == 1
    assert not d_nondict.exists()

    d_comp = capshard.comp_dir(sroot, 2)
    d_comp.mkdir()
    (d_comp / "plan.json").write_text(json.dumps({"format": capshard.COMP_FORMAT, "layer": 2, "parity": 0, "sig": sig}))
    fake_comp = type("_S", (), {"created": {1: True}})()
    assert capshard.prune_stale_dirs(sroot, keep_ord=2, keep_parity=0, sig=sig, streams={"comp": fake_comp}) == 1
    assert not d_comp.exists()

    # 9) Empty .loc file must NOT resolve to CWD during cleanup_accum.
    d_empty_loc = tmp_path / "empty_loc_dir"
    d_empty_loc.mkdir()
    (d_empty_loc / "accum.loc").write_text("   \n")
    (d_empty_loc / "etap_base.loc").write_text("")
    cwd_before = Path.cwd()
    capshard.cleanup_accum(d_empty_loc)
    assert cwd_before.exists()
    assert not (d_empty_loc / "accum.loc").exists() and not (d_empty_loc / "etap_base.loc").exists()

    # 10) collect_resumable_shm_paths preserves capshard/**/etap_base.loc.
    from fitq.convert.runtime.ux import collect_resumable_shm_paths
    w_res = tmp_path / "w_res"
    cs_l = w_res / "capshard" / "L002"
    cs_l.mkdir(parents=True)
    shm_fake = Path("/dev/shm/fitq-etap-999999-test")
    (cs_l / "etap_base.loc").write_text(str(shm_fake))
    assert shm_fake in collect_resumable_shm_paths(w_res, w_res)

    # 11) Non-zero epoch FORMAT dir is pruned before lead.ready (resumed lead always starts at attempt=0).
    d_ep1 = capshard.layer_dir(sroot, 2)
    capshard.open_plan(d_ep1, capshard.make_plan(2, 0, 2, 4, 8, 8, True, True, True, None, sig, epoch=1))
    assert capshard.prune_stale_dirs(sroot, keep_ord=2, keep_parity=0, sig=sig) == 1
    assert not d_ep1.exists()


def test_etap_base_healthy_for_resume_and_stale_epoch_guards(tmp_path: Path):
    """Exercise _etap_base_healthy_for_resume with a real saved reduced partial plus stale-epoch/CORRUPT guards."""
    from fitq.convert.expert_tap_fast import ONLINE_GRAM_FORMAT, _triu_layout
    from fitq.convert.runtime import capshard

    sroot = tmp_path / "capshard"
    d = capshard.layer_dir(sroot, 4)
    plan = capshard.make_plan(4, 0, 2, 4, 8, 8, True, True, True, None, "sig_etap")
    capshard.open_plan(d, plan)
    pid_hash = capshard.plan_id(plan)

    # Create valid shared dense accumulator + saved reduced s000.pt referencing shared_accum base_gram.
    adir = tmp_path / "dense_acc"
    adir.mkdir()
    (d / "accum.loc").write_text(str(adir))
    (adir / "H_0000.bin").write_bytes(b"\x00" * (4 * 4 * 8))
    (adir / "H_0000.slices.json").write_text("[0]")
    (adir / "meta.json").write_text(json.dumps({
        "format": capshard.FORMAT, "plan": pid_hash, "keys": ["k0"],
        "shapes": {"k0": [4, 4]}, "leader": {"k0": "k0"}, "n": {"k0": 1}, "slices": [0], "has_up": False,
    }))
    capshard.save_partial(d, 0, {
        "format": capshard.FORMAT, "plan": pid_hash, "slice": 0, "reduced": True,
        "calls": {"format": ONLINE_GRAM_FORMAT, "base_gram": {"shared_accum": True}},
    })

    # Build a valid etap_base backing dir.
    bdir = tmp_path / "etap_acc"
    bdir.mkdir()
    E, D, I = 2, 4, 4
    _, _, tot_elems = _triu_layout(E, D, I)
    (bdir / "etap_base.bin").write_bytes(b"\x00" * (tot_elems * 8))
    (bdir / "stripe_000.slices.json").write_text("[0]")
    (bdir / "stripe_001.slices.json").write_text("[0]")
    meta_p = bdir / "meta.json"
    valid_meta = {"format": capshard.FORMAT, "plan": pid_hash, "E": E, "D": D, "I": I, "n_stripes": 2, "slices": [0]}
    meta_p.write_text(json.dumps(valid_meta))
    (d / "etap_base.loc").write_text(str(bdir))

    # Valid -> healthy.
    assert capshard._accum_healthy_for_resume(d, plan)

    # Zero n_stripes -> unhealthy (must not fail-open).
    meta_p.write_text(json.dumps({**valid_meta, "n_stripes": 0}))
    assert not capshard._accum_healthy_for_resume(d, plan)

    # Mismatched stripe slices.json -> unhealthy.
    meta_p.write_text(json.dumps(valid_meta))
    (bdir / "stripe_001.slices.json").write_text("[]")
    assert not capshard._accum_healthy_for_resume(d, plan)

    # Missing slice 0 in meta["slices"] when s000.pt references shared_accum -> unhealthy.
    (bdir / "stripe_001.slices.json").write_text("[0]")
    meta_p.write_text(json.dumps({**valid_meta, "slices": []}))
    assert not capshard._accum_healthy_for_resume(d, plan)

    # Truncated etap_base.bin -> unhealthy.
    meta_p.write_text(json.dumps(valid_meta))
    (bdir / "etap_base.bin").write_bytes(b"\x00" * 8)
    assert not capshard._accum_healthy_for_resume(d, plan)

    # Restore valid size, then dirty sentinel -> unhealthy.
    (bdir / "etap_base.bin").write_bytes(b"\x00" * (tot_elems * 8))
    (bdir / "stripe_000.dirty").write_text("dirty")
    assert not capshard._accum_healthy_for_resume(d, plan)
    (bdir / "stripe_000.dirty").unlink()
    assert capshard._accum_healthy_for_resume(d, plan)

    # Stale-epoch worker calling reduce_online_base_gram after plan rolled to epoch=1 must raise AccumCorruptError.
    plan_ep1 = capshard.make_plan(4, 0, 2, 4, 8, 8, True, True, True, None, "sig_etap", epoch=1)
    capshard.open_plan(d, plan_ep1)

    class _FakeOnline:
        E, D, I = 2, 4, 4
        n_calls = 1
        finalized_f32 = False
        def flush(self):
            pass

    with pytest.raises(capshard.AccumCorruptError, match="plan changed"):
        capshard.reduce_online_base_gram(d, plan, 0, _FakeOnline())
    assert not (d / "etap_base.loc").exists(), "stale epoch must not plant locator into epoch=1 dir"

    # Section 2/3 FileNotFoundError when bdir vanishes mid-reduction while plan.json still matches -> AccumCorruptError.
    d_mid = capshard.layer_dir(sroot, 5)
    plan5 = capshard.make_plan(5, 0, 2, 4, 8, 8, True, True, True, None, "sig_mid")
    capshard.open_plan(d_mid, plan5)

    class _VanishingOnline(_FakeOnline):
        def pack_stripe_to_host(self, dst, items, *, add_inplace=False):
            raise FileNotFoundError("bdir vanished mid-stripe")

    with pytest.raises(capshard.AccumCorruptError, match="vanished during reduction"):
        capshard.reduce_online_base_gram(d_mid, plan5, 0, _VanishingOnline())

    # finalize_reduced missing or empty accum.loc -> AccumCorruptError (not FileNotFoundError).
    d_fin = capshard.layer_dir(sroot, 6)
    plan6 = capshard.make_plan(6, 0, 1, 4, 8, 8, True, True, True, None, "sig_fin")
    capshard.open_plan(d_fin, plan6)
    parts6 = [{
        "calls": {
            "format": ONLINE_GRAM_FORMAT,
            "base_gram": {"E": 2, "D": 4, "I": 4, "bin": str(tmp_path / "nonexistent.bin")},
        },
        "pool_per_call": [],
    }]
    with pytest.raises(capshard.AccumCorruptError, match="missing shared Gram locator"):
        capshard.finalize_reduced(d_fin, plan6, "cpu", parts6, 2, tmp_path, None)
    (d_fin / "accum.loc").write_text("  \n")
    with pytest.raises(capshard.AccumCorruptError, match="empty shared Gram locator"):
        capshard.finalize_reduced(d_fin, plan6, "cpu", parts6, 2, tmp_path, None)




