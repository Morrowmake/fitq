# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU tests for MoE cross-layer pipeline calls sizing, live window yield, and targeted part flush."""
from __future__ import annotations

from pathlib import Path
import time
from types import SimpleNamespace

import pytest
import torch

from fitq.convert.moe_pipe import (
    AsyncPartSaver,
    MoePipeClampLogger,
    MoePipePlan,
    estimate_moe_layer_calls_bytes,
    moe_pipe_effective_window,
    resolve_moe_pipeline_plan,
)
from fitq.convert.pipe_accel import effective_moe_window, resolve_moe_window_plan
from fitq.convert.runtime.workers import pipeline_wait


def test_estimate_moe_calls_uses_hidden_size_not_carry_width():
    """Hyper-connection architectures (arch.W = 4 * hidden_size) must size MoE calls from hidden_size."""
    st = SimpleNamespace(
        value=lambda tc, k: {
            "hidden_size": 2048,
            "num_experts_per_tok": 8,
        }.get(k)
    )
    arch = SimpleNamespace(W=8192, D=2048, tc={}, dtype=torch.bfloat16)
    streams = {
        "base": SimpleNamespace(ids=torch.empty((781, 2048), dtype=torch.int64)),
        "pool": SimpleNamespace(ids=torch.empty((781, 2048), dtype=torch.int64)),
    }
    est = estimate_moe_layer_calls_bytes(streams, arch, st)
    n_tok = 2 * 781 * 2048
    expected = n_tok * (2048 * 2 + 8 * 12) + 3 * 2048 * 2048 * 4
    assert est == expected
    # Must NOT inflate 4x by arch.W=8192 (~53 GiB vs ~13.4 GiB).
    assert est < (15 << 30)


def test_effective_window_uses_measured_calls_instead_of_stale_pre_l0_upper_bound(tmp_path: Path):
    """After Layer 0 measures actual calls (~4.5 GiB), effective_moe_window must not stay falsely shm-clamped."""
    plan = MoePipePlan(
        enabled=True,
        window=3,
        extra_inflight=2,
        reason="explicit_k2",
        avail_ram_bytes=350 << 30,
        free_disk_bytes=250 << 30,
        per_layer_ram_bytes=56 << 30,
        per_layer_disk_bytes=54 << 30,
    )
    # With 120 GiB free /dev/shm and 4.5 GiB measured calls, window=3 must NOT falsely clamp to 2.
    w, why = effective_moe_window(
        plan,
        measured_calls_bytes=int(4.5 * (1 << 30)),
        est_layer_raw_bytes=int(1.5 * (1 << 30)),
        capd=tmp_path,
        auto_shm_active=True,
        avail_ram_fn=lambda: 350 << 30,
        free_disk_fn=lambda _p: 200 << 30,
        free_shm_fn=lambda: 120 << 30,
    )
    assert w == 3 and why == "ok"

    # Tight /dev/shm (12 GiB free vs 4 GiB reserve + 5.6 GiB/slot) MUST still clamp cleanly to 2.
    w_tight, why_tight = effective_moe_window(
        plan,
        measured_calls_bytes=int(4.5 * (1 << 30)),
        est_layer_raw_bytes=int(1.5 * (1 << 30)),
        capd=tmp_path,
        auto_shm_active=True,
        avail_ram_fn=lambda: 350 << 30,
        free_disk_fn=lambda _p: 200 << 30,
        free_shm_fn=lambda: 12 << 30,
    )
    assert w_tight == 2 and why_tight == "shm_clamped"

    # Tight host RAM MUST still clamp cleanly to 1.
    w_ram, why_ram = moe_pipe_effective_window(
        plan,
        measured_calls_bytes=int(4.5 * (1 << 30)),
        est_layer_raw_bytes=int(1.5 * (1 << 30)),
        capd=tmp_path,
        avail_ram_fn=lambda: 4 << 30,
        free_disk_fn=lambda _p: 200 << 30,
    )
    assert w_ram == 1 and why_ram == "host_ram_guard"


def test_async_part_saver_flush_dir_eliminates_ready_layer_miss_and_propagates_fault(tmp_path: Path):
    """Targeted flush_dir waits only for the matching layer's part dir and prevents jumping to L+1."""
    d0 = tmp_path / "L000.parts"
    d1 = tmp_path / "L001.parts"
    d0.mkdir()
    d1.mkdir()
    saver = AsyncPartSaver(enabled=True, ram_reserve_bytes=1 << 20, avail_ram_fn=lambda: 16 << 30)
    try:
        done_marker = d0 / "ex_000.pt"

        def _slow_save():
            time.sleep(0.04)
            done_marker.write_bytes(b"ok")

        assert saver.submit(_slow_save, {(d0, "ex_000")}, est_bytes=1024) is True
        # Flushing an unrelated directory must NOT block on d0.
        saver.flush_dir(d1)
        assert saver.has_inflight is True
        # Flushing d0 waits for the matching in-flight part so readiness sees it immediately.
        saver.flush_dir(d0)
        assert done_marker.is_file()
        assert saver.has_inflight is False

        # Simulate pipeline_wait: after lead finishes last chunk of L000 (async save), assemble(0) flushes d0
        # and pops 0 from pending BEFORE work(1) is ever invoked.
        pending = [0, 1]
        worked: list[int] = []
        p0_last = d0 / "ex_001.pt"

        def _work(j: int) -> bool:
            worked.append(j)
            if j == 0 and not p0_last.exists():
                saver.submit(lambda: (time.sleep(0.03), p0_last.write_bytes(b"ok")), {(d0, "ex_001")}, est_bytes=1024)
                return True
            return False

        def _assemble(j: int) -> None:
            if j == 0:
                saver.flush_dir(d0)
                if p0_last.is_file() and 0 in pending:
                    pending.remove(0)

        pipeline_wait(pending, 2, _work, _assemble, lambda: None)
        assert pending == [1]
        assert worked == [0]  # NEVER jumped prematurely into layer 1!

        # Planted-fault RED control: write error propagates loudly through flush_dir.
        def _boom():
            raise RuntimeError("planted flush_dir failure")

        saver.submit(_boom, {(d1, "ex_bad")}, est_bytes=1024)
        with pytest.raises(RuntimeError, match="planted flush_dir failure"):
            saver.flush_dir(d1)
    finally:
        saver.close()


def test_uma_startup_guard_clamps_huge_moe_layers_and_keeps_small_moe_enabled(tmp_path: Path):
    """Issue #132: 121.6 GiB UMA GPU reserves working-set headroom at startup so huge MoE layers disable
    cross-layer pipelining cleanly once (unified_memory_guard), while small MoE models stay enabled."""
    gb10_tot = int(121.6 * (1 << 30))
    common = dict(
        is_moe=True,
        expert_workers=True,
        mode="streamed",
        up_on=False,
        layer_diag_on=False,
        looped=False,
        record_to=None,
        dense_only=False,
        n_todo=40,
        explicit_pipeline=0,
        capd=tmp_path,
        capture_spill=True,
        unified_memory=True,
        unified_total_bytes=gb10_tot,
        avail_ram_fn=lambda: 100 << 30,
        free_disk_fn=lambda _p: 500 << 30,
    )
    # Huge layer (DeepSeek-V4.1: 25.3 GiB raw weights, 38 GiB spilled calls) must clamp cleanly at startup.
    p_huge = resolve_moe_pipeline_plan(
        est_calls_bytes=38 << 30,
        est_layer_raw_bytes=int(25.3 * (1 << 30)),
        **common,
    )
    assert p_huge.enabled is False
    assert p_huge.window == 1
    assert p_huge.reason == "unified_memory_guard"

    # Small MoE layer (1.5 GiB raw weights, 4 GiB spilled calls) still fits comfortably on 121.6 GiB UMA.
    p_small = resolve_moe_pipeline_plan(
        est_calls_bytes=4 << 30,
        est_layer_raw_bytes=int(1.5 * (1 << 30)),
        **common,
    )
    assert p_small.enabled is True
    assert p_small.window == 2
    assert p_small.reason == "auto_k1"

    # Runtime re-check on UMA clamps with unified_memory_guard when live unified RAM tightens.
    w_tight, why_tight = effective_moe_window(
        p_small,
        measured_calls_bytes=4 << 30,
        est_layer_raw_bytes=int(1.5 * (1 << 30)),
        capd=tmp_path,
        avail_ram_fn=lambda: 20 << 30,
        free_disk_fn=lambda _p: 500 << 30,
    )
    assert w_tight == 1 and why_tight == "unified_memory_guard"


def test_capture_spill_distinguishes_disk_bytes_from_host_ram_on_discrete_gpu(tmp_path: Path):
    """Issue #132: under --capture-spill on discrete GPUs, spilled call bytes guard disk space rather than host RAM."""
    plan = resolve_moe_window_plan(
        is_moe=True,
        expert_workers=True,
        mode="streamed",
        up_on=False,
        layer_diag_on=False,
        looped=False,
        record_to=None,
        dense_only=False,
        n_todo=16,
        explicit_pipeline=0,
        est_calls_bytes=38 << 30,
        est_layer_raw_bytes=25 << 30,
        capd=tmp_path,
        capture_spill=True,
        unified_memory=False,
        avail_ram_fn=lambda: 48 << 30,
        free_disk_fn=lambda _p: 200 << 30,
    )
    assert plan.enabled is True and plan.window == 2 and plan.capture_spill is True

    # With 38 GiB measured spilled calls on disk and 48 GiB free host RAM, discrete GPU must NOT falsely clamp.
    w_ok, why_ok = effective_moe_window(
        plan,
        measured_calls_bytes=38 << 30,
        est_layer_raw_bytes=25 << 30,
        capd=tmp_path,
        avail_ram_fn=lambda: 48 << 30,
        free_disk_fn=lambda _p: 200 << 30,
    )
    assert w_ok == 2 and why_ok == "ok"

    # Tight disk STILL guards against spilled-call exhaustion.
    w_disk, why_disk = effective_moe_window(
        plan,
        measured_calls_bytes=38 << 30,
        est_layer_raw_bytes=25 << 30,
        capd=tmp_path,
        avail_ram_fn=lambda: 48 << 30,
        free_disk_fn=lambda _p: 60 << 30,
    )
    assert w_disk == 1 and why_disk == "disk_guard"

    # Without capture_spill, 38 GiB in-RAM calls + 25 GiB raw weights MUST clamp on 48 GiB host RAM.
    w_nospill, why_nospill = moe_pipe_effective_window(
        plan,
        measured_calls_bytes=38 << 30,
        est_layer_raw_bytes=25 << 30,
        capd=tmp_path,
        capture_spill=False,
        avail_ram_fn=lambda: 48 << 30,
        free_disk_fn=lambda _p: 200 << 30,
    )
    assert w_nospill == 1 and why_nospill == "host_ram_guard"


def test_moe_pipe_clamp_logger_deduplicates_consecutive_clamps_and_logs_resume():
    """Issue #132: repeated identical clamp states log once; reason changes and resumes log transitions."""
    cl = MoePipeClampLogger()
    assert cl.update(1, 1, 2, "host_ram_guard") == (
        "moe cross-layer pipeline: clamping to sync K=0 before layer 1 (host_ram_guard)"
    )
    assert cl.update(2, 1, 2, "host_ram_guard") is None
    assert cl.update(3, 1, 2, "host_ram_guard") is None
    assert cl.update(4, 1, 2, "disk_guard") == (
        "moe cross-layer pipeline: clamping to sync K=0 before layer 4 (disk_guard)"
    )
    assert cl.update(5, 2, 2, "ok") == (
        "moe cross-layer pipeline: resumed window=2 before layer 5 (ok)"
    )
    assert cl.update(6, 2, 2, "ok") is None
    assert cl.update(7, 1, 2, "host_ram_guard") == (
        "moe cross-layer pipeline: clamping to sync K=0 before layer 7 (host_ram_guard)"
    )


def test_capture_spill_on_shm_disables_disk_ram_discount(tmp_path: Path):
    """When capd lives on RAM-backed /dev/shm, --capture-spill must NOT discount spilled calls from RAM."""
    from fitq.convert.moe_pipe import _resolve_uma_ram_budget

    per_ram_disk, _, _ = _resolve_uma_ram_budget(
        per_disk_bytes=38 << 30,
        est_layer_raw_bytes=25 << 30,
        capture_spill=True,
        unified_memory=False,
        unified_total_bytes=None,
        avail_ram_bytes=48 << 30,
        ram_reserve_bytes=2 << 30,
        capd_on_shm=False,
    )
    per_ram_shm, _, _ = _resolve_uma_ram_budget(
        per_disk_bytes=38 << 30,
        est_layer_raw_bytes=25 << 30,
        capture_spill=True,
        unified_memory=False,
        unified_total_bytes=None,
        avail_ram_bytes=48 << 30,
        ram_reserve_bytes=2 << 30,
        capd_on_shm=True,
    )
    assert per_ram_disk == (1 << 30) + (25 << 30)
    assert per_ram_shm == (38 << 30) + (25 << 30)

    # End-to-end via resolve_moe_window_plan with /dev/shm capd: 38 GiB shm spill + 25 GiB raw > 48 GiB RAM -> clamps!
    p_shm = resolve_moe_window_plan(
        is_moe=True,
        expert_workers=True,
        mode="streamed",
        up_on=False,
        layer_diag_on=False,
        looped=False,
        record_to=None,
        dense_only=False,
        n_todo=16,
        explicit_pipeline=0,
        est_calls_bytes=38 << 30,
        est_layer_raw_bytes=25 << 30,
        capd=Path("/dev/shm/fitq_test_capd"),
        capture_spill=True,
        unified_memory=False,
        avail_ram_fn=lambda: 48 << 30,
        free_disk_fn=lambda _p: 200 << 30,
    )
    assert p_shm.enabled is False and p_shm.window == 1 and p_shm.reason == "host_ram_guard"
