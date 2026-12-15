# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression & fault-injection tests for Tier 1 + Tier 2 explicit state machines."""
from __future__ import annotations

import json
import os
import types
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn

from fitq.format import header as hx
from fitq.format.records import ExactTensor
from fitq.format.writer import DirectWriter, WritePool, Writer


_NAMES_DICT = {
    "layers": "model.layers.",
    "experts": "mlp.experts",
    "embedding": "model.embed_tokens.weight",
    "head": "lm_head.weight",
}
_NAMES = hx.Names.of(_NAMES_DICT)
_META = {"snapshot": "1.0", "partial": None, "names": _NAMES_DICT, "model": {"model_type": "qwen3"}}


# ====================================================================================================
# Tier 2: Container Writers (Writer, DirectWriter, WritePool)
# ====================================================================================================

def test_sm_direct_writer_and_writer_and_writepool_lifecycle(tmp_path):
    rec = ExactTensor(name="model.norm.weight", tensor=torch.ones(16, dtype=torch.float32), role="norms")

    # 1. DirectWriter: finish() before begin() raises HxFormatError (not AttributeError)
    dw0 = DirectWriter(tmp_path / "a.fitq", _NAMES)
    with pytest.raises(hx.HxFormatError, match="phase 'planning'"):
        dw0.finish()
    with pytest.raises(hx.HxFormatError, match="phase 'planning'"):
        dw0.put(rec)
    dw0.abort()
    dw0.abort()  # idempotent
    with pytest.raises(hx.HxFormatError, match="phase 'aborted'"):
        dw0.plan(rec)

    # 2. DirectWriter: double begin() refused, post-finish put/put_done/finish refused, abort idempotent
    dw = DirectWriter(tmp_path / "b.fitq", _NAMES)
    dw.plan(rec)
    dw.begin(_META)
    with pytest.raises(hx.HxFormatError, match="phase 'writing'"):
        dw.begin(_META)
    dw.put(rec)
    dw.finish()
    dw.abort()  # idempotent after finish, stays finished
    with pytest.raises(hx.HxFormatError, match="phase 'finished'"):
        dw.put(rec)
    with pytest.raises(hx.HxFormatError, match="phase 'finished'"):
        dw.put_done("model.norm.weight")
    with pytest.raises(hx.HxFormatError, match="phase 'finished'"):
        dw.finish()

    # 3. Writer: post-close add/close refused, abort idempotent
    wr = Writer(tmp_path / "c.fitq", tmp_path / "spool", _NAMES)
    wr.add(rec)
    wr.close(_META)
    wr.abort()
    with pytest.raises(hx.HxFormatError, match="phase 'closed'"):
        wr.add(rec)
    with pytest.raises(hx.HxFormatError, match="phase 'closed'"):
        wr.close(_META)

    # 4. WritePool: plan() after close() raises HxFormatError (no silent 1-proc fallback)
    dw_p = DirectWriter(tmp_path / "d.fitq", _NAMES)
    wp = WritePool(dw_p, [], procs=1, threads=1)
    wp.close()
    with pytest.raises(hx.HxFormatError, match="phase 'closed'"):
        wp.plan(lambda _names: [])


# ====================================================================================================
# Tier 2: StreamIO & Capture Lifecycles (RowReader, RowWriter, UpstreamTap, SpilledCalls)
# ====================================================================================================

def test_sm_row_reader_and_writer_guards(tmp_path):
    from fitq.convert.runtime.streamio import RowReader, RowWriter

    p = tmp_path / "stream.bin"
    shape = (4, 8, 16)
    nbytes = 4 * 8 * 16 * 2
    p.write_bytes(b"\0" * nbytes)

    # RowWriter: put after close raises RuntimeError; double close is safe
    rw = RowWriter(p, shape, torch.bfloat16, bs=2, dev="cpu")
    rw.put(0, torch.ones(2, 8, 16, dtype=torch.bfloat16))
    rw.put(2, torch.full((2, 8, 16), 2.0, dtype=torch.bfloat16))
    rw.close()
    rw.close()  # idempotent (no EBADF!)
    with pytest.raises(RuntimeError, match="state 'closed'"):
        rw.put(0, torch.zeros(2, 8, 16, dtype=torch.bfloat16))

    # RowReader: 2nd iteration raises RuntimeError (no deadlock); double close is safe
    rr = RowReader(p, shape, torch.bfloat16, bs=2, dev="cpu", drop=False)
    batches = list(rr)
    assert len(batches) == 2
    with pytest.raises(RuntimeError, match="single-pass"):
        list(rr)
    rr.close()
    rr.close()  # idempotent (no EBADF!)


def test_sm_upstream_tap_and_spilled_calls(tmp_path):
    from fitq.convert.capture import SpilledCalls, UpstreamTap

    class _Mini(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(8, 8, bias=False)
            self.b = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.b(self.a(x))

    m = _Mini()
    tap = UpstreamTap(m, {"a": "a", "b": "b"})

    # Exception inside pair() must reset state to IDLE and clear X
    def _boom(_x):
        m.a(_x)
        raise ValueError("injected forward failure")

    x = torch.randn(2, 8)
    with pytest.raises(ValueError, match="injected"):
        tap.pair(_boom, x, x)
    assert tap.mode is None and not tap.X

    # Double first() refused
    tap.first()
    with pytest.raises(RuntimeError, match="state 'x'"):
        tap.first()
    # Clean recovery via failed second()
    with pytest.raises(RuntimeError, match="leaders seen"):
        tap.second(m, x)
    assert tap.mode is None and not tap.X

    # Normal pair() succeeds after recovery
    tap.pair(m, x, x + 0.1)
    res = tap.result()
    assert set(res) == {"a", "b"}
    tap.remove()
    tap.remove()  # idempotent

    # SpilledCalls context manager joins writer thread even on exception
    sdir = tmp_path / "spill"
    sdir.mkdir()
    sc = SpilledCalls(sdir)
    assert isinstance(sc._verified, set)
    with pytest.raises(RuntimeError, match="body boom"):
        with sc:
            sc.append((torch.zeros(2, 4), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1)), behind=True)
            raise RuntimeError("body boom")
    assert sc._th is None
    assert len(sc) == 1


# ====================================================================================================
# Tier 2: LayerQuality parity-keyed checkpointing
# ====================================================================================================

def test_sm_layer_quality_parity_preserves_input_on_mid_layer_crash(tmp_path):
    from fitq.convert.quality import LayerQuality, QualityState

    class _FakeArch:
        def embed(self, ids):
            return torch.ones(ids.shape[0], ids.shape[1], 8)

        def run_layer(self, _layer, l, x, _ids):
            return x + float(l + 1)

    arch = _FakeArch()
    q = LayerQuality(rows=2, tokens=4, warn=3.0, log=lambda _m: None, work=tmp_path)
    assert q._state == QualityState.CONFIGURED
    q.set_rows(None, torch.zeros(4, 8, dtype=torch.long), explicit=False)
    q.start(arch, 0, "cpu")
    assert q._state == QualityState.TRACKING
    q.capture(arch, None, 0, measure=True, device="cpu")  # writes quality_x.1.pt (next=1)
    q.capture(arch, None, 1, measure=True, device="cpu")  # writes quality_x.0.pt (next=2), leaving quality_x.1.pt (next=1) INTACT!

    # Simulate crash during layer 1 rounding (state["next"] is still 1!)
    q_resume = LayerQuality(rows=2, tokens=4, warn=3.0, log=lambda _m: None, work=tmp_path)
    q_resume.set_rows(None, torch.zeros(4, 8, dtype=torch.long), explicit=False)
    q_resume.start(arch, 1, "cpu")
    assert q_resume._state == QualityState.TRACKING
    assert q_resume.x_next == 1
    assert torch.allclose(q_resume.x, torch.full((2, 4, 8), 2.0))


# ====================================================================================================
# Tier 1 #2: capshard AccumState + epoch + unified TaskStatus / is_claimable
# ====================================================================================================

def test_sm_capshard_epoch_accum_state_and_task_status(tmp_path):
    from fitq.convert.runtime import capshard
    from fitq.convert.runtime.workers import TaskStatus, claim_file, is_claimable, task_status

    # 1. Epoch changes plan_id (attempt-0 worker cannot write into attempt-1)
    p0 = capshard.make_plan(0, 0, 2, 2, 4, 0, True, True, False, None, "sig123", epoch=0)
    p1 = capshard.make_plan(0, 0, 2, 2, 4, 0, True, True, False, None, "sig123", epoch=1)
    assert capshard.plan_id(p0) != capshard.plan_id(p1)

    # 2. open_plan refuses reuse when AccumState is CORRUPT or reduced=True partial lost its accum
    d = tmp_path / "L000"
    assert capshard.open_plan(d, p0) is False
    assert capshard.read_accum_state(d) == capshard.AccumState.ACTIVE
    assert capshard.open_plan(d, p0) is True  # healthy reuse

    # Mark corrupt -> open_plan resets cleanly
    capshard.mark_accum_corrupt(d, "injected crash")
    assert capshard.read_accum_state(d) == capshard.AccumState.CORRUPT
    assert capshard.open_plan(d, p0) is False
    assert capshard.read_accum_state(d) == capshard.AccumState.ACTIVE

    # Save reduced=True partial with NO accum.loc (simulating vanished /dev/shm) -> open_plan refuses reuse
    capshard.save_partial(d, 0, {"plan": capshard.plan_id(p0), "reduced": True})
    assert capshard.open_plan(d, p0) is False
    assert not capshard.part_path(d, 0).exists()

    # 3. Unified TaskStatus & is_claimable treat OPEN, CLAIMED_SELF, STALE uniformly
    tdir = tmp_path / "tasks"
    tdir.mkdir()
    cpath = tdir / "t0.claim"
    dpath = tdir / "t0.pt"
    assert task_status(cpath, dpath) == TaskStatus.OPEN
    assert is_claimable(cpath, dpath) is True
    assert claim_file(cpath) is True
    assert task_status(cpath, dpath) == TaskStatus.CLAIMED_SELF
    assert is_claimable(cpath, dpath) is True  # self-held claim is resumable across all loops!
    # Dead PID claim -> STALE -> claimable
    cpath.write_text(json.dumps({"host": os.uname().nodename, "pid": 99999999, "start": None}))
    assert task_status(cpath, dpath) == TaskStatus.STALE
    assert is_claimable(cpath, dpath) is True
    # Completed -> DONE -> not claimable
    dpath.write_bytes(b"ok")
    assert task_status(cpath, dpath) == TaskStatus.DONE
    assert is_claimable(cpath, dpath) is False


def test_sm_capshard_concurrent_dir_removal_race(tmp_path):
    """Multi-GPU race: lead removes a completed capshard/L### dir while a worker polls _take_shard_slice."""
    import contextlib
    import shutil
    from fitq.convert.driver_workers import CaptureShardCoordinator
    from fitq.convert.runtime import capshard
    from fitq.convert.runtime.workers import claim_file

    # 1. claim_file returns False cleanly when task dir was removed concurrently
    gone = tmp_path / "L021"
    assert claim_file(gone / "s000.claim") is False
    assert not gone.exists()

    # 2. _take_shard_slice skips without crashing or running when dir disappears between open_ scan and lock
    d = tmp_path / "capshard" / "L021"
    plan = capshard.make_plan(21, 0, 2, 2, 4, 0, True, True, False, None, "sig_race", epoch=0)
    capshard.open_plan(d, plan)

    coord = CaptureShardCoordinator.__new__(CaptureShardCoordinator)
    coord.dev = "cpu"
    coord.shard_root = tmp_path / "capshard"
    coord.worker_active = lambda: None
    ran = []

    def _racy_card_lock():
        shutil.rmtree(d)
        return contextlib.nullcontext()

    coord.card_lock = _racy_card_lock
    assert coord._take_shard_slice(d, plan["k"], capshard.part_path, ran.append, plan=plan) is False
    assert ran == []

    # 3. Half-removed dir (plan.json and s000.pt already unlinked, dir still present) must NOT be claimed
    capshard.open_plan(d, plan)
    (d / "plan.json").unlink()
    coord.card_lock = lambda: contextlib.nullcontext()
    assert coord._take_shard_slice(d, plan["k"], capshard.part_path, ran.append, plan=plan) is False
    assert ran == []
    assert not (d / "s000.claim").exists()

    # 4. Control: healthy active plan dir IS claimed and runs normally
    capshard.open_plan(d, plan)
    assert coord._take_shard_slice(d, plan["k"], capshard.part_path, ran.append, plan=plan) is True
    assert ran == [0]


# ====================================================================================================
# Tier 1 #1: RunRole, RunPhase, LayerStatus, MTP stats restore
# ====================================================================================================

def test_sm_run_role_phase_and_mtp_stats_restore(tmp_path):
    from fitq.convert.runtime.workers import (
        WORKER_EXIT_PHASES,
        LayerStatus,
        RunPhase,
        RunRole,
        resolve_run_role,
        restore_layer_stats,
    )

    assert resolve_run_role(types.SimpleNamespace(worker=True)) == RunRole.WORKER
    assert resolve_run_role(types.SimpleNamespace(worker=False, record_to="/x")) == RunRole.LEAD_RECORD
    assert resolve_run_role(types.SimpleNamespace(worker=False, record_to=None, round_from="/y")) == RunRole.LEAD_ROUND_FROM
    assert resolve_run_role(types.SimpleNamespace(worker=False, record_to=None, round_from=None, dense_only=True)) == RunRole.LEAD_DENSE_ONLY
    assert resolve_run_role(types.SimpleNamespace(worker=False, record_to=None, round_from=None, dense_only=False)) == RunRole.LEAD_CONVERT

    # Workers must stay alive during TRUNK, DRAIN_PENDING, MTP, TABLES, HEAD and exit on WRITE/DONE/RECORDED/DENSE_CHECKED
    assert RunPhase.HEAD.value not in WORKER_EXIT_PHASES
    assert RunPhase.MTP.value not in WORKER_EXIT_PHASES
    assert RunPhase.WRITE.value in WORKER_EXIT_PHASES
    assert RunPhase.DONE.value in WORKER_EXIT_PHASES

    # restore_layer_stats restores BOTH decoder layer and MTP stats after crash window
    ldir = tmp_path / "layers"
    ldir.mkdir()
    torch.save({"records": [], "stats": {"model.layers.0.mlp.down_proj": {"bits": 4}}}, ldir / "L000.pt")
    torch.save({"records": [], "stats": {"mtp.layers.0.mlp.down_proj": {"bits": 4}}}, ldir / "MTP.pt")
    st = {"stats": {}, "layers": {}}
    got = restore_layer_stats(st, ldir, [0], "model.layers.", mtp_prefix="mtp.")
    assert got == [0, "MTP"]
    assert "model.layers.0.mlp.down_proj" in st["stats"]
    assert "mtp.layers.0.mlp.down_proj" in st["stats"]
    assert st["layers"]["0"] == LayerStatus.ASSEMBLED.value
    assert st["layers"]["MTP"] == LayerStatus.ASSEMBLED.value


# ====================================================================================================
# Tier 1 #3: quantize.py MergeMode / --follow resume / plan_map refusal & hout.py _next_hout_step
# ====================================================================================================

def test_sm_quantize_follow_resume_sensitivity_skip_and_plan_map_refusal(tmp_path):
    from fitq import quantize as q

    # 1. _patch_convert_argv_from_plan_map refuses missing result when required=True
    with pytest.raises(q.QuantizeError, match="missing"):
        q._patch_convert_argv_from_plan_map(["--bits", "4"], tmp_path / "nope.json", required=True)

    # 2. --follow --consume resume when all shards finished & follow.json exists MUST run --follow --consume (NOT plain --merge!)
    hout_out = tmp_path / "hout"
    hout_out.mkdir()
    (hout_out / "follow.json").write_text(json.dumps({"format": "fitq.hout.follow/1"}), encoding="utf-8")
    sh0 = tmp_path / "hout_shard_0"
    sh1 = tmp_path / "hout_shard_1"
    for sdir, r0, rows in ((sh0, 0, 8), (sh1, 8, 8)):
        sdir.mkdir()
        (sdir / "manifest.json").write_text(json.dumps({"row0": r0, "rows": rows}), encoding="utf-8")

    stage = {
        "name": "hout",
        "module": "fitq.convert.hout",
        "multi_gpu": {
            "mode": "row_range_merge",
            "gpus": ["0", "1"],
            "waves": [[
                {"gpu": "0", "out": str(sh0), "row_range": "0:8", "argv": ["--out", str(sh0)]},
                {"gpu": "1", "out": str(sh1), "row_range": "8:16", "argv": ["--out", str(sh1)]},
            ]],
            "merge_argv": ["--merge", str(sh0), str(sh1), "--out", str(hout_out)],
        },
    }
    captured_calls = []

    def _fake_run(mod, argv, extra_env=None):
        captured_calls.append((mod, list(argv)))
        return 0

    with mock.patch.object(q, "_run_stage_subprocess", side_effect=_fake_run):
        rc = q._run_parallel_shard_merge(stage, keep_work=True)
    assert rc == 0
    assert len(captured_calls) == 1
    assert "--follow" in captured_calls[0][1] and "--consume" in captured_calls[0][1]

    # 3. Completed sensitivity shard is skipped on resume
    s0 = tmp_path / "sens_shard_0"
    s1 = tmp_path / "sens_shard_1"
    s0.mkdir()
    (s0 / "shard_0_of_2.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    sens_stage = {
        "name": "sensitivity",
        "module": "fitq.budget.auto_sensitivity",
        "multi_gpu": {
            "mode": "shard_merge",
            "gpus": ["0", "1"],
            "shards": [
                {"gpu": "0", "out": str(s0), "shard": "0/2", "argv": ["--shard", "0/2"]},
                {"gpu": "1", "out": str(s1), "shard": "1/2", "argv": ["--shard", "1/2"]},
            ],
            "merge_argv": ["--merge", str(s0), str(s1), "--out", str(tmp_path / "sens")],
        },
    }
    spawned = []

    class _DoneProc:
        def wait(self):
            return 0

    def _fake_spawn(mod, argv, extra_env=None):
        spawned.append(list(argv))
        return _DoneProc()

    with mock.patch.object(q, "_spawn_stage_subprocess", side_effect=_fake_spawn), \
         mock.patch.object(q, "_run_stage_subprocess", return_value=0):
        rc = q._run_parallel_shard_merge(sens_stage)
    assert rc == 0
    assert spawned == [["--shard", "1/2"]]  # shard 0/2 was skipped!


def test_sm_hout_next_step_transitions():
    from fitq.convert.hout import HoutError, HoutPhase, _next_hout_step

    # 2-layer, 1-draw Fisher, 2 chunks, with MTP: trace full state machine from (fwd, 0, chunk=0) -> FINAL
    st = dict(phase=HoutPhase.FWD.value, next=0, gpar=0, chunk=0, ce_acc=[1.0], ce_mtp_acc=[0.5])
    seen = []
    while st["phase"] != HoutPhase.FINAL.value:
        seen.append((st["phase"], st["next"], st["chunk"]))
        upd = _next_hout_step(
            st["phase"], cur_next=st["next"], gpar=st["gpar"], chunk=st["chunk"],
            A=2, nchunks=2, mtp=True, ce_acc=st["ce_acc"], ce_mtp_acc=st["ce_mtp_acc"],
        )
        st.update(upd)
    assert seen == [
        ("fwd", 0, 0), ("fwd", 1, 0),
        ("head", 2, 0), ("mtp", 2, 0), ("bwd", 1, 0), ("bwd", 0, 0),
        ("fwd", 0, 1), ("fwd", 1, 1),
        ("head", 2, 1), ("mtp", 2, 1), ("bwd", 1, 1), ("bwd", 0, 1),
    ]
    assert st["phase"] == HoutPhase.FINAL.value and st["next"] == -1
    with pytest.raises(HoutError, match="terminal phase"):
        _next_hout_step(HoutPhase.FINAL, cur_next=-1, gpar=0, chunk=1, A=2, nchunks=2, mtp=True)


# ====================================================================================================
# Round-3 Correctness Fix Regression Tests
# ====================================================================================================

def test_r3_h1_blockfp_2d_fp8_slice_non128_perrow_scalar_empty(tmp_path):
    import numpy as np
    from fitq.format import blockfp

    rng = np.random.default_rng(77)
    N, K = 256, 512
    w_bytes = rng.integers(0, 120, size=(N, K), dtype=np.uint8)
    w_file = tmp_path / "w.bin"
    w_file.write_bytes(w_bytes.tobytes())

    def _make_src(s_arr: np.ndarray, block_size=None):
        s_file = tmp_path / f"s_{s_arr.shape}_{block_size}.bin"
        s_file.write_bytes(s_arr.tobytes())
        raw = {
            "w": {"file": str(w_file), "base": 0, "data_offsets": [0, w_bytes.nbytes], "dtype": "F8_E4M3", "shape": [N, K]},
            "w_scale_inv": {"file": str(s_file), "base": 0, "data_offsets": [0, s_arr.nbytes], "dtype": "F32", "shape": list(s_arr.shape)},
        }
        return blockfp.BlockSource("w", "fp8_f32", "E4M3", (N, K), raw, scale_name="w_scale_inv", block_size=block_size)

    # 1. Non-128 2D block-scaled (64x64) with block_size=None (previously silently corrupted!)
    s_64 = rng.uniform(0.5, 2.0, size=(N // 64, K // 64)).astype(np.float32)
    src_64 = _make_src(s_64, block_size=None)
    full_64 = src_64.values()
    np.testing.assert_allclose(src_64.values(rows=slice(0, 128)), full_64[0:128], rtol=0, atol=0)
    np.testing.assert_allclose(src_64.values(rows=slice(128, 256)), full_64[128:256], rtol=0, atol=0)

    # 2. Per-row scales (N,) and (N, 1) with block_size=None (previously crashed!)
    for s_row in (rng.uniform(0.5, 2.0, size=(N,)).astype(np.float32),
                  rng.uniform(0.5, 2.0, size=(N, 1)).astype(np.float32)):
        src_r = _make_src(s_row, block_size=None)
        full_r = src_r.values()
        np.testing.assert_allclose(src_r.values(rows=slice(0, 128)), full_r[0:128], rtol=0, atol=0)
        np.testing.assert_allclose(src_r.values(rows=slice(128, 256)), full_r[128:256], rtol=0, atol=0)

    # 3. Scalar scale (1,)
    s_sc = np.array([1.25], dtype=np.float32)
    src_sc = _make_src(s_sc, block_size=None)
    full_sc = src_sc.values()
    np.testing.assert_allclose(src_sc.values(rows=slice(0, 128)), full_sc[0:128], rtol=0, atol=0)

    # 4. Empty slice returns empty (0, K) float32 without crashing
    empty = src_64.values(rows=slice(128, 128))
    assert empty.shape == (0, K) and empty.dtype == np.float32


def test_r3_h2_h3_driver_coverage_auto_and_dense_only_with_round_from():
    from fitq.convert.driver import resolve_moe_cover_stop_at

    src = (Path(__file__).resolve().parents[1] / "fitq" / "convert" / "driver.py").read_text(encoding="utf-8")
    # H2: sharded_capture and serial capture both use resolve_moe_cover_stop_at
    assert src.count("resolve_moe_cover_stop_at(a.moe_cover_n, a.coverage, ex.gate_up_proj.shape[2])") >= 2
    assert resolve_moe_cover_stop_at(None, "auto", 64) == 256
    assert resolve_moe_cover_stop_at(None, "auto", 512) == 1024
    assert resolve_moe_cover_stop_at(None, "auto", 2048) == 4096
    assert resolve_moe_cover_stop_at(512, "auto", 2048) == 512
    assert resolve_moe_cover_stop_at(None, "/some/dir", 64) == 128
    # H3: --round-from --dense-only reaches DENSE_CHECKED return
    assert "    if a.dense_only:\n        set_phase(RunPhase.DENSE_CHECKED)" in src


def test_r3_m1_m2_clock_power_cap_na_and_deleted_work_dir(tmp_path):
    import shutil
    from fitq.convert.runtime.clock import Clock, _power_cap_w

    wdir = tmp_path / "work"
    wdir.mkdir()
    clk = Clock(wdir, {"model": "m", "moe": False, "bits": 4, "code": "t4", "effort": None, "layers_total": 1}, "cpu", 0.0)
    shutil.rmtree(wdir)
    # Must NOT raise FileNotFoundError when work dir was cleaned up before atexit
    clk.save()

    # _power_cap_w returns None on [N/A] or missing nvidia-smi
    fake_props = types.SimpleNamespace(pci_domain_id=0, pci_bus_id=1, pci_device_id=0)
    fake_proc = types.SimpleNamespace(stdout="00000000:01:00.0, [N/A]\n")
    with mock.patch("torch.cuda.is_available", return_value=True), \
         mock.patch("torch.cuda.get_device_properties", return_value=fake_props), \
         mock.patch("subprocess.run", return_value=fake_proc):
        assert _power_cap_w("cuda:0") is None
    with mock.patch("torch.cuda.is_available", return_value=True), \
         mock.patch("torch.cuda.get_device_properties", return_value=fake_props), \
         mock.patch("subprocess.run", side_effect=FileNotFoundError("no nvidia-smi")):
        assert _power_cap_w("cuda:0") is None


def test_st4_sharded_capture_empty_and_nonempty_slices_finalize_accum(tmp_path):
    """Stress-test ST-4: when K > ceil(n_base / calib_bs), some capture slices have empty base
    rows (reduced=False) while non-empty slices reduce into the shared Gram accumulator (reduced=True).
    sharded_capture must finalize_accum() whenever all non-empty base slices reduced, instead of
    falling back to an empty HessianSum."""
    import torch
    from fitq.convert.runtime import capshard

    d = tmp_path / "L000"
    plan = capshard.make_plan(l=0, parity=0, k=4, bs=8, n_base=16, n_pool=16, stats=True, inputs=True, spill=False, stop_at=256, sig="st4")
    capshard.open_plan(d, plan)
    # Confirm plan actually has empty and non-empty base slices (mixed slice count)
    nonempty = [j for j, (r0, r1) in enumerate(plan["base"]) if r1 > r0]
    empty = [j for j, (r0, r1) in enumerate(plan["base"]) if r1 == r0]
    assert nonempty and empty, f"expected mix of empty & non-empty slices, got {plan['base']}"

    H_ref = torch.zeros(4, 4, dtype=torch.float64)
    parts = []
    for j in range(4):
        if j in nonempty:
            h_j = torch.eye(4, dtype=torch.float64) * (j + 1)
            H_ref += h_j
            hooks = types.SimpleNamespace(
                H={"proj": h_j.clone()},
                leader={"proj": "proj"},
                n={"proj": 10},
                total_tokens=lambda: 10,
            )
            red = capshard.reduce_slice_stats(d, plan, j, hooks, utap=None) is not None
            assert red is True
        else:
            hooks = types.SimpleNamespace(H={}, leader={}, n={}, total_tokens=lambda: 0)
            red = capshard.reduce_slice_stats(d, plan, j, hooks, utap=None) is not None
            assert red is False
        parts.append({"slice": j, "reduced": red, "H": None})

    need_reduced = [p for p in parts if plan["base"][int(p["slice"])][1] > plan["base"][int(p["slice"])][0]]
    assert need_reduced and all(p.get("reduced") for p in need_reduced)
    hres = capshard.finalize_accum(d, plan, "cpu")
    assert hres is not None and "proj" in hres["H"]
    expected = (H_ref / (10 * len(nonempty))).float()
    assert torch.allclose(hres["H"]["proj"], expected)


def test_hout_shard_cleanup_after_verified_merge_and_preserved_on_failure(tmp_path):
    """Merged hout_shard_* dirs are removed once merge succeeds and hout/manifest.json is on disk
    (even when keep_work=True), and preserved when merge fails or manifest.json is missing."""
    from fitq import quantize as q

    def _make_stage(base: Path):
        hout_out = base / "hout"
        hout_out.mkdir(parents=True)
        sh0 = base / "hout_shard_0"
        sh1 = base / "hout_shard_1"
        for sdir, r0, rows in ((sh0, 0, 8), (sh1, 8, 8)):
            sdir.mkdir()
            (sdir / "manifest.json").write_text(json.dumps({"row0": r0, "rows": rows}), encoding="utf-8")
            (sdir / "payload.bin").write_bytes(b"shard")
        stage = {
            "name": "hout",
            "module": "fitq.convert.hout",
            "multi_gpu": {
                "mode": "row_range_merge",
                "gpus": ["0", "1"],
                "waves": [[
                    {"gpu": "0", "out": str(sh0), "row_range": "0:8", "argv": ["--out", str(sh0)]},
                    {"gpu": "1", "out": str(sh1), "row_range": "8:16", "argv": ["--out", str(sh1)]},
                ]],
                "merge_argv": ["--merge", str(sh0), str(sh1), "--out", str(hout_out)],
            },
        }
        return hout_out, sh0, sh1, stage

    # 1. Merge succeeds and writes hout/manifest.json -> shards cleaned even when keep_work=True
    hout_ok, sh0_ok, sh1_ok, st_ok = _make_stage(tmp_path / "ok_keep")

    def _fake_merge_ok(mod, argv, extra_env=None):
        (hout_ok / "manifest.json").write_text(json.dumps({"rows": 16}), encoding="utf-8")
        return 0

    with mock.patch.object(q, "_run_stage_subprocess", side_effect=_fake_merge_ok):
        rc = q._run_parallel_shard_merge(st_ok, keep_work=True)
    assert rc == 0
    assert (hout_ok / "manifest.json").is_file()
    assert not sh0_ok.exists()
    assert not sh1_ok.exists()

    # 2. Merge fails (non-zero rc) -> shards MUST be preserved even if a manifest exists
    hout_fail, sh0_fail, sh1_fail, st_fail = _make_stage(tmp_path / "fail")

    def _fake_merge_fail(mod, argv, extra_env=None):
        (hout_fail / "manifest.json").write_text(json.dumps({"rows": 16}), encoding="utf-8")
        return 1

    with mock.patch.object(q, "_run_stage_subprocess", side_effect=_fake_merge_fail):
        rc = q._run_parallel_shard_merge(st_fail, keep_work=False)
    assert rc == 1
    assert sh0_fail.is_dir()
    assert sh1_fail.is_dir()

    # 3. Merge returns 0 but hout/manifest.json was NOT written -> shards MUST be preserved
    _hout_noman, sh0_noman, sh1_noman, st_noman = _make_stage(tmp_path / "no_manifest")
    with mock.patch.object(q, "_run_stage_subprocess", return_value=0):
        rc = q._run_parallel_shard_merge(st_noman, keep_work=False)
    assert rc == 0
    assert sh0_noman.is_dir()
    assert sh1_noman.is_dir()


def test_mtp_defaults_to_keep_and_omit_is_optional():
    """fitq plan / fitq quantize keep built-in MTP heads by default (--mtp keep -> packed4);
    --mtp omit is an explicit opt-in."""
    import inspect
    from fitq import plan, quantize
    from fitq.budget import automap

    p_plan = plan.parser()
    a_default = p_plan.parse_args(["--model", "/tmp/m", "--bpw", "4.0"])
    assert a_default.mtp == "keep"
    assert plan.parse_targeting_options(a_default)["mtp"] == "keep"

    a_omit = p_plan.parse_args(["--model", "/tmp/m", "--bpw", "4.0", "--mtp", "omit"])
    assert a_omit.mtp == "omit"
    assert plan.parse_targeting_options(a_omit)["mtp"] == "omit"

    p_q = quantize.parser()
    q_default = p_q.parse_args(["--model", "/tmp/m", "--bpw", "4.0", "--out", "/tmp/o"])
    assert q_default.mtp == "keep"
    assert quantize._MTP_TO_DRIVER[q_default.mtp] == "packed4"

    q_omit = p_q.parse_args(["--model", "/tmp/m", "--bpw", "4.0", "--out", "/tmp/o", "--mtp", "omit"])
    assert q_omit.mtp == "omit"
    assert quantize._MTP_TO_DRIVER[q_omit.mtp] == "omit"

    sig = inspect.signature(automap.generate)
    assert sig.parameters["mtp"].default == "keep"




