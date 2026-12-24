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
    MoePipePlan,
    estimate_moe_layer_calls_bytes,
    moe_pipe_effective_window,
)
from fitq.convert.pipe_accel import effective_moe_window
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
