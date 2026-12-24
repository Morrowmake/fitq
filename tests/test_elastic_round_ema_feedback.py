# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for ElasticScheduler split-invariant card-second EMA feedback (capture + rounding)."""
from __future__ import annotations

from pathlib import Path

from fitq.convert.elastic_sched import ElasticScheduler


def _make_sched(tmp_path: Path, n_workers: int = 7) -> ElasticScheduler:
    workers = [{"pid": 200 + i, "t_start": float(i)} for i in range(n_workers)]
    return ElasticScheduler(
        tmp_path, "sig_ema", lead_pid=100, live_workers_fn=lambda _w, _m: workers,
    )


def test_elastic_ema_activates_and_rebalances_capture_heavy_without_oscillation(tmp_path: Path) -> None:
    """Capture-heavy workload (180 card-s cap vs 60 card-s round) converges to 6 cap / 2 round without oscillating."""
    sched = _make_sched(tmp_path, n_workers=7)
    p0 = sched.refresh(window=5, pending_count=0, pending_layers=[])
    assert (p0.cap_gpus, p0.round_gpus, p0.reason) == (4, 4, "default_split")

    t = 100.0
    for l in range(6):
        cap_g = max(1, sched.last_plan.cap_gpus)
        rnd_g = max(1, sched.last_plan.round_gpus)
        cap_wall = 180.0 / cap_g
        rnd_wall = 60.0 / rnd_g
        # Layer l opens after capture; layer l-1 completes rounding in rnd_wall.
        sched.sync_pending([l], now=t)
        sched.record_capture_wall(cap_wall)
        t += rnd_wall
        sched.sync_pending([], now=t)
        plan = sched.refresh(window=5, pending_count=0, pending_layers=[])
        assert plan.reason == "ema_balanced"
        assert (plan.cap_gpus, plan.round_gpus) == (6, 2)


def test_elastic_ema_rebalances_round_heavy_workload_to_2_cap_6_round(tmp_path: Path) -> None:
    """Round-heavy workload (60 card-s cap vs 180 card-s round) converges to 2 cap / 6 round."""
    sched = _make_sched(tmp_path, n_workers=7)
    sched.refresh(window=5, pending_count=0, pending_layers=[])

    t = 50.0
    for l in range(4):
        cap_g = max(1, sched.last_plan.cap_gpus)
        rnd_g = max(1, sched.last_plan.round_gpus)
        sched.sync_pending([l], now=t)
        sched.record_capture_wall(60.0 / cap_g)
        t += 180.0 / rnd_g
        sched.sync_pending([], now=t)
        plan = sched.refresh(window=5, pending_count=0, pending_layers=[])
        assert plan.reason == "ema_balanced"
        assert (plan.cap_gpus, plan.round_gpus) == (2, 6)
