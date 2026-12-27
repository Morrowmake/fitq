# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for Track C: 4-GPU pipeline decoupling and multi-stream ``by_code`` packing.

Covers:
  1. Lead/worker ``n_workers_hint`` parity and fair ``super_tap_limit`` sizing.
  2. Fine-grained ``should_yield`` checkpoints in ``round_experts`` (between ``run_batches`` and
     between ``gate_up``/``down``), atomic ``SharedChunkStore.release_claim``, and 0-bit exact
     takeover/resume by another worker.
  3. 2-slot LRU layer cache in ``WorkerCoordinator`` (zero reload thrashing on ``L <-> L+1``
     switches, selective eviction of committed layers, and strict low-RAM 1-slot clamping).
  4. ``moe_cross_pipe`` ``window=3`` policy (``>= 3`` GPUs, ``/dev/shm``/RAM/disk guards,
     dynamic ``3 -> 2 -> 1`` clamping) and ``AsyncCaptureMerger`` overlap + error propagation.
  5. MoE intra-layer ``dshards`` + non-blocking ``AsyncPartSaver`` (no synchronous flush on
     ``work_layer`` return, in-flight key skipping, loud error propagation, and end-to-end 0-bit
     exact parity + deterministic commit order).
  6. Multi-stream concurrent ``by_code`` packing in ``twosided.round_items`` and shared-``H_out``
     ``gate_up``/``down`` overlap (wave planner VRAM guards + CUDA 0-bit exact parity vs
     ``FITQ_MULTISTREAM_PACK=0``).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from fitq.convert import driver
from fitq.convert.driver_workers import (
    SharedChunkStore,
    WorkerCoordinator,
    _part_saver_is_inflight,
    _part_saver_poll_error,
)
from fitq.convert.expert_batch import super_tap_limit
from fitq.convert.layer import LayerCtx, round_experts
from fitq.convert.moe_pipe import AsyncPartSaver
from fitq.convert.pipe_accel import (
    AsyncCaptureMerger,
    effective_moe_window,
    plan_multistream_waves,
    resolve_moe_window_plan,
    should_shard_moe_dense,
)
from fitq.convert.runtime.workers import claim_file, worker_beat
from fitq.convert.twosided import Item, prepare_hout, round_items
from fitq.format.codes import CodeChoice
from fitq.format.container import WEIGHTS_NAME
from fitq.format.hadamard import Rotations
from fitq.verify import verify_target
from tests._enc_guard import needs_trellis_encoder
from tests.test_speed_s6_moe_pipe import (
    _gpu_pair,
    _logical_fitq_digest,
    _make_calib_dir,
    _make_moe_fixture,
    _spawn_lead_and_worker,
)


def _make_spd(n: int, seed: int, dev: torch.device, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn((n, n), generator=g, dtype=torch.float32).to(dev)
    h = (a.T @ a) / n + 0.5 * torch.eye(n, device=dev, dtype=torch.float32)
    return h.to(dtype=dtype)


class _DummyExperts(nn.Module):
    def __init__(self, E: int, I: int, D: int, dev: torch.device, dtype=torch.float32):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(2026)
        self.gate_up_proj = nn.Parameter(
            (torch.randn((E, 2 * I, D), generator=g, dtype=torch.float32) * 0.05).to(dev, dtype),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            (torch.randn((E, D, I), generator=g, dtype=torch.float32) * 0.05).to(dev, dtype),
            requires_grad=False,
        )
        self.act_fn = nn.SiLU()


def _make_dummy_calls(E: int, D: int, n_calls: int = 4, tok: int = 64):
    g = torch.Generator(device="cpu").manual_seed(17)
    calls = []
    for _ in range(n_calls):
        x = torch.randn((tok, D), generator=g, dtype=torch.float32)
        idx = torch.randint(0, E, (tok, 4), generator=g, dtype=torch.long)
        w = torch.rand((tok, 4), generator=g, dtype=torch.float32) + 0.1
        calls.append((x, idx, w))
    return calls


# ----------------------------------------------------------------------------------------------------
# 1. Lead/worker n_workers_hint parity + fair super_tap_limit
# ----------------------------------------------------------------------------------------------------
def test_n_workers_hint_and_fair_super_tap(tmp_path: Path):
    work = tmp_path / "work"
    work.mkdir()
    worker_beat(work, time.time())
    wc = WorkerCoordinator(
        a=SimpleNamespace(worker=False, expert_workers=True, capture_shards=4, lead_claim_idle_min=5.0, mode="streamed"),
        arch=SimpleNamespace(build_layer=lambda l: f"L{l}"),
        st=SimpleNamespace(), ctx=None, hsrc=None, dev="cpu", work=work, tdir=work, capd=work / "cap",
        sig="s", todo={0, 1, 2, 3}, last_app=3, ends_too=False, mtp_choice=None, head_choice="int8row",
        clock=None, t0=time.time(), log=lambda _m: None, worker_active=lambda: None,
        shared_store_cls=SharedChunkStore, dense_part_fn=lambda *a, **k: {}, cap_coord=None,
    )
    try:
        assert wc._active_n_workers_hint() == 4
        # 256 experts on 4 GPUs with 64 GiB VRAM: fair share = ceil(256 / 4) = 64 (never 128!)
        assert super_tap_limit(256, 2048, 512, 48 << 30, 32, n_workers_hint=4) == 64
        assert super_tap_limit(256, 2048, 512, 48 << 30, 32, n_workers_hint=1) == 128
    finally:
        wc.close()


# ----------------------------------------------------------------------------------------------------
# 2. Atomic SharedChunkStore.release_claim + fine-grained round_experts should_yield + 0-bit resume
# ----------------------------------------------------------------------------------------------------
def test_release_claim_atomic_and_owner_guard(tmp_path: Path):
    work = tmp_path / "work"
    (work / "layers").mkdir(parents=True)
    st = SharedChunkStore("L000", lead=False, work=work)
    assert st.claim("t0000") is True
    assert (st.dir / "t0000.claim").is_file()
    assert st.release_claim("t0000") is True
    assert not (st.dir / "t0000.claim").exists()

    # Planted busy-owner RED control: must NOT unlink a claim owned by another host/process
    other_claim = st.dir / "t0032.claim"
    other_claim.write_text(json.dumps({"host": "other-host-never-match", "pid": 999999, "start": "0"}), encoding="utf-8")
    assert st.release_claim("t0032") is False
    assert other_claim.is_file()


def test_round_experts_mid_batch_yield_flushes_and_releases_claims_0bit(tmp_path: Path, monkeypatch):
    """Yielding mid-group between run_batches & between gate_up/down flushes completed sub-chunks,
    releases unfinished claims cleanly, and produces 0-bit identical records after completion."""
    dev = torch.device("cpu")
    E, I, D = 8, 32, 64
    ex = _DummyExperts(E, I, D, dev)
    calls = _make_dummy_calls(E, D, n_calls=4, tok=48)
    ctx_ref = LayerCtx(choice="plain8", rots=Rotations(11, "cpu"), device="cpu", twosided=False, expert_chunk=2, fp32_scales=True)
    r_ref, s_ref, _ = round_experts(ex, 0, "m.0.", "L0", "", calls, None, ctx_ref, lambda _m: None, tap_chunk=4)

    # Case A: live ExpertTap (rec_calls present, no prior_etap) must NOT discard already-tapped single-batch
    # work mid-chunk; it finishes t0000 cleanly and yields BEFORE starting the second tap chunk (t0004)!
    work_a = tmp_path / "work_yield_between_chunks"
    (work_a / "layers").mkdir(parents=True)
    saver_a = AsyncPartSaver(enabled=True, ram_reserve_bytes=0, avail_ram_fn=lambda: 16 << 30)
    try:
        st_a = SharedChunkStore("L000", lead=False, work=work_a, part_saver=saver_a)
        ctx_a = LayerCtx(choice="plain8", rots=Rotations(11, "cpu"), device="cpu", twosided=False, expert_chunk=2, fp32_scales=True)
        round_experts(
            ex, 0, "m.0.", "L0", "", calls, None, ctx_a, lambda _m: None,
            tap_chunk=4, chunks=st_a, should_yield=lambda: True, n_workers_hint=2,
        )
        saver_a.flush()
        assert (st_a.dir / "e0000.pt").is_file() and (st_a.dir / "e0002.pt").is_file(), "finished tapped chunk must be saved"
        assert not (st_a.dir / "e0004.pt").exists(), "worker must yield before tapping second chunk"
        assert not (st_a.dir / "t0004.claim").exists(), "unclaimed second chunk stays open for siblings"
    finally:
        saver_a.close()

    # Case B: multi-batch VRAM-split fuse_group yields between run_batch 0 (e0000) and run_batch 1 (e0002) ->
    # flushes completed e0000.pt BEFORE releasing unfinished t0000.claim, and lead finishes 0-bit identically!
    monkeypatch.setattr("fitq.convert.layer._max_onesided_expert_batch", lambda _I, _D, _dev: 2)
    work = tmp_path / "work_yield"
    (work / "layers").mkdir(parents=True)
    saver = AsyncPartSaver(enabled=True, ram_reserve_bytes=0, avail_ram_fn=lambda: 16 << 30)
    try:
        st_w = SharedChunkStore("L000", lead=False, work=work, part_saver=saver)
        ctx_w = LayerCtx(choice="plain8", rots=Rotations(11, "cpu"), device="cpu", twosided=False, expert_chunk=2, fp32_scales=True)
        round_experts(
            ex, 0, "m.0.", "L0", "", calls, None, ctx_w, lambda _m: None,
            tap_chunk=4, chunks=st_w, should_yield=lambda: True, n_workers_hint=2,
        )
        assert (st_w.dir / "e0000.pt").is_file(), "finished run_batch 0 sub-chunk must be flushed before releasing claim"
        assert not (st_w.dir / "e0002.pt").exists(), "run_batch 1 should have been yielded"
        assert not (st_w.dir / "t0000.claim").exists(), "unfinished t0000.claim must be released on mid-group yield"

        # Lead claims remaining sub-chunks (reusing flushed e0000.pt) and assembles: 0-bit identical to serial!
        st_lead = SharedChunkStore("L000", lead=True, work=work, part_saver=saver)
        ctx_l = LayerCtx(choice="plain8", rots=Rotations(11, "cpu"), device="cpu", twosided=False, expert_chunk=2, fp32_scales=True)
        r_got, s_got, _ = round_experts(
            ex, 0, "m.0.", "L0", "", calls, None, ctx_l, lambda _m: None,
            tap_chunk=4, chunks=st_lead, n_workers_hint=2,
        )
    finally:
        saver.close()

    assert len(r_got) == len(r_ref)
    for a, b in zip(r_got, r_ref):
        assert type(a) is type(b)
        if hasattr(a, "u8"):
            assert a.name == b.name and torch.equal(a.u8, b.u8) and torch.equal(a.s_row, b.s_row)
        elif hasattr(a, "neg"):
            assert a.key == b.key and torch.equal(a.neg, b.neg)
    assert set(s_got.keys()) == set(s_ref.keys())


# ----------------------------------------------------------------------------------------------------
# 3. 2-slot LRU layer cache in WorkerCoordinator + strict low-RAM clamping
# ----------------------------------------------------------------------------------------------------
def test_worker_coordinator_2slot_lru_cache_and_ram_guard(tmp_path: Path, monkeypatch):
    work = tmp_path / "work_lru"
    (work / "layers").mkdir(parents=True)
    builds: list[int] = []

    class _MockArch:
        def build_layer(self, l: int):
            builds.append(l)
            return {"layer": l}

    monkeypatch.setattr("fitq.convert.driver_workers.available_host_ram_bytes", lambda **kw: 64 << 30)
    monkeypatch.setattr("fitq.convert.driver_workers.estimate_layer_raw_bytes", lambda _a, _l: 1 << 30)
    wc = WorkerCoordinator(
        a=SimpleNamespace(worker=True, expert_workers=True, capture_shards=4, lead_claim_idle_min=5.0, mode="inmemory"),
        arch=_MockArch(), st=SimpleNamespace(), ctx=None, hsrc=None, dev="cpu",
        work=work, tdir=work, capd=work / "cap", sig="s", todo={0, 1, 2}, last_app=2,
        ends_too=False, mtp_choice=None, head_choice="int8row", clock=None, t0=time.time(),
        log=lambda _m: None, worker_active=lambda: None, shared_store_cls=SharedChunkStore,
        dense_part_fn=lambda *a, **k: {}, cap_coord=None,
    )
    try:
        b0 = wc.get_layer(0)
        b1 = wc.get_layer(1)
        # Switching back and forth between L0 and L1 must hit the 2-slot LRU with ZERO reloads!
        assert wc.get_layer(0) is b0
        assert wc.get_layer(1) is b1
        assert builds == [0, 1]
        assert wc.is_cached(b0) and wc.is_cached(b1)

        # Marking L0 as committed evicts ONLY L0, keeping L1 hot!
        (work / "layers" / "L000.pt").write_bytes(b"ok")
        wc.evict_committed_layer()
        assert not wc.is_cached(b0) and wc.is_cached(b1)

        # put_layer caches a pre-built layer for lead reuse
        b2 = {"layer": 2, "from_lead": True}
        wc.put_layer(2, b2)
        assert wc.get_layer(2) is b2 and wc.get_layer(1) is b1
        assert builds == [0, 1]

        # Tight host RAM guard MUST clamp cleanly to 1 slot
        monkeypatch.setattr("fitq.convert.driver_workers.available_host_ram_bytes", lambda **kw: 2 << 30)
        assert wc._max_cache_slots(0) == 1
        _ = wc.get_layer(0)
        assert len(wc._cache_lru) == 1
    finally:
        wc.close()


# ----------------------------------------------------------------------------------------------------
# 4. moe_cross_pipe window=3 policy + /dev/shm guard + AsyncCaptureMerger
# ----------------------------------------------------------------------------------------------------
def test_moe_window3_policy_and_shm_ram_guards(tmp_path: Path):
    common = dict(
        is_moe=True, expert_workers=True, mode="streamed", up_on=False, layer_diag_on=False,
        looped=False, record_to=None, dense_only=False, n_todo=12, explicit_pipeline=0,
        est_calls_bytes=512 << 20, est_layer_raw_bytes=512 << 20, capd=tmp_path,
        ram_reserve_bytes=2 << 30, disk_reserve_bytes=2 << 30, shm_reserve_bytes=4 << 30,
        env_enabled=True,
    )
    # 2-GPU stays window=2 (auto_k1)
    p2 = resolve_moe_window_plan(
        **common, n_gpus=2, auto_shm_active=True,
        avail_ram_fn=lambda: 64 << 30, free_disk_fn=lambda _p: 64 << 30, free_shm_fn=lambda: 64 << 30,
    )
    assert p2.enabled and p2.window == 2 and p2.extra_inflight == 1 and p2.reason == "auto_k1"

    # 4-GPU + ample RAM/disk/shm upgrades to window=3 (auto_k2)
    p4 = resolve_moe_window_plan(
        **common, n_gpus=4, auto_shm_active=True,
        avail_ram_fn=lambda: 64 << 30, free_disk_fn=lambda _p: 64 << 30, free_shm_fn=lambda: 64 << 30,
    )
    assert p4.enabled and p4.window == 3 and p4.extra_inflight == 2 and p4.reason == "auto_k2"

    # Tight /dev/shm clamps cleanly back to window=2
    p4_shm = resolve_moe_window_plan(
        **common, n_gpus=4, auto_shm_active=True,
        avail_ram_fn=lambda: 64 << 30, free_disk_fn=lambda _p: 64 << 30, free_shm_fn=lambda: 5 << 30,
    )
    assert p4_shm.enabled and p4_shm.window == 2 and p4_shm.extra_inflight == 1

    # Dynamic mid-run clamping 3 -> 2 (shm) and 3 -> 1 (RAM)
    w_mid, why_mid = effective_moe_window(
        p4, measured_calls_bytes=2 << 30, est_layer_raw_bytes=512 << 20, capd=tmp_path,
        auto_shm_active=True, avail_ram_fn=lambda: 64 << 30, free_disk_fn=lambda _p: 64 << 30,
        free_shm_fn=lambda: 9 << 30,
    )
    assert w_mid == 2 and why_mid == "shm_clamped"

    w_low, why_low = effective_moe_window(
        p4, measured_calls_bytes=2 << 30, est_layer_raw_bytes=1 << 30, capd=tmp_path,
        auto_shm_active=True, avail_ram_fn=lambda: 3 << 30, free_disk_fn=lambda _p: 64 << 30,
        free_shm_fn=lambda: 64 << 30,
    )
    assert w_low == 1 and why_low == "host_ram_guard"


def test_async_capture_merger_overlap_and_planted_fault():
    merger = AsyncCaptureMerger(enabled=True)
    events: list[str] = []
    try:
        def _bg():
            time.sleep(0.03)
            events.append("bg_done")
            return 42

        merger.submit(_bg)
        events.append("fg_work")
        assert merger.wait() == 42
        assert events == ["fg_work", "bg_done"]
        assert merger.bg_merges == 1

        # Planted-fault RED control: background exception propagates loudly
        def _boom():
            raise RuntimeError("planted capture merge failure")

        merger.submit(_boom)
        with pytest.raises(RuntimeError, match="planted capture merge failure"):
            merger.wait()
    finally:
        merger.close()


# ----------------------------------------------------------------------------------------------------
# 5. MoE dshards policy + non-blocking AsyncPartSaver + end-to-end 0-bit parity
# ----------------------------------------------------------------------------------------------------
def test_moe_dshards_policy_and_nonblocking_partsaver(tmp_path: Path, monkeypatch):
    plan_small = {"tasks": [{"numel": 50_000, "two": True}, {"numel": 50_000, "two": True}]}
    plan_plain8_big = {"tasks": [{"numel": 8_000_000, "two": False}, {"numel": 8_000_000, "two": False}]}
    plan_big_two = {"tasks": [{"numel": 4_000_000, "two": True}, {"numel": 4_000_000, "two": True}]}
    # Default off on MoE layers (preserves monolithic by_code dense batching & 0-bit parity)
    monkeypatch.delenv("FITQ_MOE_DENSE_SHARDS", raising=False)
    assert should_shard_moe_dense(plan_big_two, n_gpus=4) is False
    # Opt-in via FITQ_MOE_DENSE_SHARDS=1 respects two-sided parameter threshold & n_gpus
    monkeypatch.setenv("FITQ_MOE_DENSE_SHARDS", "1")
    assert should_shard_moe_dense(plan_small, n_gpus=4) is False
    assert should_shard_moe_dense(plan_small, n_gpus=4, min_numel=0) is True
    assert should_shard_moe_dense(plan_plain8_big, n_gpus=4) is False
    assert should_shard_moe_dense(plan_big_two, n_gpus=4) is True
    assert should_shard_moe_dense(plan_big_two, n_gpus=1) is False

    # Non-blocking AsyncPartSaver in-flight check + planted-fault error polling
    saver = AsyncPartSaver(enabled=True, ram_reserve_bytes=0, avail_ram_fn=lambda: 16 << 30)
    try:
        d = tmp_path / "parts"
        d.mkdir()
        saver.submit(lambda: time.sleep(0.05), {(d, "e0000")}, est_bytes=128)
        assert _part_saver_is_inflight(saver, d, "e0000") is True
        assert _part_saver_is_inflight(saver, d, "e0008") is False
        saver.flush()
        assert _part_saver_is_inflight(saver, d, "e0000") is False

        def _err():
            raise RuntimeError("planted nonblocking partsaver error")

        saver.submit(_err, {(d, "bad")}, est_bytes=128)
        time.sleep(0.05)
        with pytest.raises(RuntimeError, match="planted nonblocking partsaver error"):
            _part_saver_poll_error(saver)
    finally:
        saver.close()


def test_moe_dshards_and_window3_end_to_end_cpu_zero_bit_parity(tmp_path: Path):
    """CPU-capable end-to-end 4-layer MoE conversion (plain8) with MoE dshards + window=3 +
    non-blocking AsyncPartSaver proves 0-bit exact weights_sha256 parity and deterministic 0..3 commit."""
    model_dir = _make_moe_fixture(tmp_path / "model_cpu", n_layers=4, D=128, I=64, E=16, top_k=4, V=128)
    ids = torch.randint(0, 128, (4, 16), generator=torch.Generator().manual_seed(127), dtype=torch.int64)
    calib_dir = _make_calib_dir(tmp_path / "calib_cpu", ids)

    # Compare pipeline scheduling at the same CPU reduction thread count.
    def _argv(out_d: Path, work_d: Path, extra: list[str] | None = None) -> list[str]:
        av = [
            "--model", str(model_dir), "--text", str(calib_dir), "--calib-n", "4", "--coverage", "none",
            "--format", "2.0-dev", "--bits", "4", "--rounding", "onesided",
            "--role-code", "attn=plain8", "--role-code", "mlp=plain8",
            "--role-code", "shared=plain8", "--role-code", "experts=plain8",
            "--head", "int8row", "--mtp", "omit", "--tap-chunk", "8",
            "--calib-bs", "2", "--write-procs", "1", "--device", "cpu", "--threads", "1",
            "--out", str(out_d), "--work", str(work_d),
        ]
        return av + list(extra or [])

    out_1g, work_1g = tmp_path / "out_1g_cpu", tmp_path / "work_1g_cpu"
    prev_threads = torch.get_num_threads()
    try:
        driver.main(_argv(out_1g, work_1g))
    finally:
        torch.set_num_threads(prev_threads)
    assert verify_target(out_1g)["ok"] is True
    dig_1g, blobs_1g = _logical_fitq_digest(out_1g)

    out_c, work_c = tmp_path / "out_c_cpu", tmp_path / "work_c_cpu"
    lead_log, _ = _spawn_lead_and_worker(
        _argv(out_c, work_c, ["--defer-work-cleanup"]),
        work_c,
        extra_env={
            "FITQ_MOE_PIPE": "1",
            "FITQ_MOE_PIPE_WINDOW": "3",
            "FITQ_MOE_DENSE_SHARDS": "1",
            "FITQ_MOE_DENSE_SHARD_MIN_NUMEL": "0",
        },
    )
    assert "moe cross-layer pipeline: on (window=3, extra_inflight=2, reason=auto_k2)" in lead_log, lead_log
    assert "dense shards)" in lead_log, f"expected MoE dense shards assembly in lead log:\n{lead_log}"
    assembled = [int(m) for m in re.findall(r"layer (\d+): expert parts assembled", lead_log)]
    assert assembled == [0, 1, 2, 3], f"non-deterministic commit order: {assembled}"
    assert verify_target(out_c)["ok"] is True
    dig_c, blobs_c = _logical_fitq_digest(out_c)
    assert dig_c == dig_1g
    assert blobs_c == blobs_1g


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FITQ 2.0 trellis encoder requires CUDA")
@needs_trellis_encoder
def test_moe_dshards_and_window3_end_to_end_zero_bit_parity(tmp_path: Path):
    """End-to-end 4-layer MoE conversion with MoE dshards + window=3 + non-blocking AsyncPartSaver
    proves 0-bit exact weights_sha256 parity vs 1-GPU serial reference and deterministic 0..3 commit."""
    dev, lead_gpu, worker_gpu = _gpu_pair()
    model_dir = _make_moe_fixture(tmp_path / "model", n_layers=4, D=128, I=64, E=32, top_k=4, V=128)
    ids = torch.randint(0, 128, (4, 16), generator=torch.Generator().manual_seed(123), dtype=torch.int64)
    calib_dir = _make_calib_dir(tmp_path / "calib", ids)

    def _argv(out_d: Path, work_d: Path, extra: list[str] | None = None) -> list[str]:
        av = [
            "--model", str(model_dir), "--text", str(calib_dir), "--calib-n", "4", "--coverage", "none",
            "--format", "2.0-dev", "--bits", "4", "--code", "fq4", "--starts", "1", "--effort", "1x",
            "--kernel", "auto", "--head", "int8row", "--mtp", "omit", "--tap-chunk", "16",
            "--calib-bs", "2", "--write-procs", "1", "--device", dev,
            "--out", str(out_d), "--work", str(work_d),
        ]
        return av + list(extra or [])

    out_1g, work_1g = tmp_path / "out_1g", tmp_path / "work_1g"
    driver.main(_argv(out_1g, work_1g, ["--keep-work"]))
    assert verify_target(out_1g)["ok"] is True
    hout_shared = tmp_path / "hout_shared"
    shutil.copytree(work_1g / "hout", hout_shared)
    dig_1g, blobs_1g = _logical_fitq_digest(out_1g)

    out_c, work_c = tmp_path / "out_track_c", tmp_path / "work_track_c"
    lead_log, _work_log = _spawn_lead_and_worker(
        _argv(out_c, work_c, ["--hout", str(hout_shared), "--defer-work-cleanup"]),
        work_c,
        extra_env={
            "FITQ_MOE_PIPE": "1",
            "FITQ_MOE_PIPE_WINDOW": "3",
            "FITQ_MOE_DENSE_SHARDS": "1",
            "FITQ_MOE_DENSE_SHARD_MIN_NUMEL": "0",
        },
        lead_gpu=lead_gpu,
        worker_gpu=worker_gpu,
    )
    assert "moe cross-layer pipeline: on (window=3, extra_inflight=2, reason=auto_k2)" in lead_log, lead_log
    assert "dense shards)" in lead_log, f"expected MoE dense shards assembly in lead log:\n{lead_log}"
    assembled = [int(m) for m in re.findall(r"layer (\d+): expert parts assembled", lead_log)]
    assert assembled == [0, 1, 2, 3], f"non-deterministic commit order: {assembled}"
    assert verify_target(out_c)["ok"] is True
    dig_c, blobs_c = _logical_fitq_digest(out_c)
    assert dig_c == dig_1g, "Track C MoE dshards + window=3 weights_sha256 differed from 1-GPU reference!"
    assert blobs_c == blobs_1g


# ----------------------------------------------------------------------------------------------------
# 6. Multi-stream concurrent by_code packing: wave planner VRAM guards + CUDA 0-bit parity
# ----------------------------------------------------------------------------------------------------
def test_plan_multistream_waves_saturation_and_vram_guards():
    # Under-saturated by_code groups pack into a concurrent wave when VRAM permits
    tasks_under = [
        {"kind": "two", "idx": 0, "peak_tiles": 64, "est_vram": 512 << 20},
        {"kind": "two", "idx": 1, "peak_tiles": 64, "est_vram": 512 << 20},
        {"kind": "two", "idx": 2, "peak_tiles": 32, "est_vram": 512 << 20},
    ]
    waves_ok = plan_multistream_waves(tasks_under, max_grid=196, avail_vram_bytes=40 << 30)
    assert len(waves_ok) == 1 and len(waves_ok[0]) == 3

    # Tight VRAM (e.g. 24 GB GPU with only 3 GiB free) MUST fall back cleanly to 1-stream waves
    waves_tight = plan_multistream_waves(tasks_under, max_grid=196, avail_vram_bytes=3 << 30)
    assert all(len(w) == 1 for w in waves_tight)

    # Mixed two (down_proj) + one (gate_up) overlap into a single concurrent wave
    tasks_mixed = [
        {"kind": "two", "idx": 0, "peak_tiles": 512, "est_vram": 2 << 30},
        {"kind": "one", "idx": 0, "peak_tiles": 1024, "est_vram": 1 << 30},
    ]
    waves_mix = plan_multistream_waves(tasks_mixed, max_grid=196, avail_vram_bytes=40 << 30)
    assert len(waves_mix) == 1 and len(waves_mix[0]) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-stream by_code parity")
def test_multistream_by_code_round_items_and_shared_down_0bit_parity(monkeypatch):
    """Multi-stream by_code packing (mixed two-sided codes + one-sided overlap) is 100% 0-bit identical."""
    dev = torch.device("cuda:0")
    c2 = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)
    c3 = CodeChoice("fq3", "1x", snapshot="2.0-dev", starts=1)
    c4 = CodeChoice("fq4", "1x", snapshot="2.0-dev", starts=1)

    g = torch.Generator(device="cpu").manual_seed(202612)
    h_shared = _make_spd(128, seed=10, dev=dev)
    h_other = _make_spd(128, seed=11, dev=dev)
    hop_a = prepare_hout(_make_spd(128, seed=20, dev=dev), 1.0)
    hop_b = prepare_hout(_make_spd(128, seed=21, dev=dev), 1.0)
    hop_c = prepare_hout(_make_spd(128, seed=22, dev=dev), 1.0)
    ws = [torch.randn((128, 128), generator=g, dtype=torch.float32).to(dev) for _ in range(5)]

    def _build_items():
        return [
            Item(name="t_fq2", W=ws[0].clone(), H=h_shared, Hop=hop_a.clone(), q=c2.quantizer("t_fq2", fp32_scales=True, srow_refit=True)),
            Item(name="t_fq3", W=ws[1].clone(), H=h_shared, Hop=hop_b.clone(), q=c3.quantizer("t_fq3", fp32_scales=True, srow_refit=True)),
            Item(name="t_fq4", W=ws[2].clone(), H=h_other, Hop=hop_c.clone(), q=c4.quantizer("t_fq4", fp32_scales=True, srow_refit=True)),
            Item(name="o_fq2", W=ws[3].clone(), H=h_shared, Hop=None, q=c2.quantizer("o_fq2", fp32_scales=True, srow_refit=True)),
            Item(name="o_fq3", W=ws[4].clone(), H=h_other, Hop=None, q=c3.quantizer("o_fq3", fp32_scales=True, srow_refit=True)),
        ]

    monkeypatch.setenv("FITQ_MULTISTREAM_PACK", "0")
    ref = round_items(_build_items(), damp=0.01)

    monkeypatch.setenv("FITQ_MULTISTREAM_PACK", "1")
    got = round_items(_build_items(), damp=0.01)

    assert list(got.keys()) == list(ref.keys())
    for k in ref:
        assert torch.equal(got[k].states, ref[k].states), f"{k}: states differed under multi-stream!"
        assert torch.equal(got[k].s, ref[k].s), f"{k}: row scales differed under multi-stream!"
        assert torch.equal(got[k].Q, ref[k].Q), f"{k}: decoded Q differed under multi-stream!"

    # Also prove round_experts with use_shared_down=True overlap is 0-bit identical
    E, I, D = 8, 64, 128
    ex = _DummyExperts(E, I, D, dev, dtype=torch.bfloat16)
    calls = [(x.to(dev, torch.bfloat16), idx.to(dev), w.to(dev)) for x, idx, w in _make_dummy_calls(E, D, n_calls=4, tok=64)]
    ho_shared = _make_spd(D, seed=99, dev=dev, dtype=torch.float32)

    def _run_exp(ms_flag: str):
        monkeypatch.setenv("FITQ_MULTISTREAM_PACK", ms_flag)
        wmap = {}
        for e in range(E):
            c_e = c2 if (e % 2 == 0) else c3
            wmap[f"m.0.mlp.experts.{e}.gate_up"] = c_e
            wmap[f"m.0.mlp.experts.{e}.down"] = c_e
        ctx = LayerCtx(
            choice=c2, rots=Rotations(33, dev), device=str(dev), twosided=True, experts_twosided=False,
            expert_chunk=4, width_choice=wmap, fp32_scales=True,
        )
        return round_experts(ex, 0, "m.0.", "L0", "", calls, None, ctx, lambda _m: None, tap_chunk=8, shared_down_hout=ho_shared)

    r0, _, _ = _run_exp("0")
    r1, _, _ = _run_exp("1")
    assert len(r0) == len(r1)
    for a, b in zip(r0, r1):
        assert type(a) is type(b)
        if hasattr(a, "states"):
            assert a.name == b.name and torch.equal(a.states, b.states) and torch.equal(a.s_row, b.s_row)
        elif hasattr(a, "neg"):
            assert a.key == b.key and torch.equal(a.neg, b.neg)
