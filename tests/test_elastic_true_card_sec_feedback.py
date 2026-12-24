"""Tests for true per-PID capture card-second feedback and stolen-capture subtraction in ElasticScheduler."""
from __future__ import annotations

from pathlib import Path

from fitq.convert.elastic_sched import ElasticScheduler


def _workers(n_workers: int = 7) -> list[dict]:
    return [
        {"pid": 200 + i, "t_start": float(i), "pcie_root": f"root_{i % 2}"}
        for i in range(n_workers)
    ]


def test_elastic_escapes_2_6_fixed_point_trap_when_rounding_workers_steal_capture(tmp_path: Path) -> None:
    """When 6 rounding GPUs steal ~52 card-s of capture slices each layer, scheduler converges to 3/5 (not stuck at 2/6)."""
    workers = _workers(7)  # 8 GPUs total: lead=100 + 7 workers
    sched = ElasticScheduler(
        tmp_path, "sig1", enabled=True, lead_pid=100, lead_pcie_root="root_0",
        live_workers_fn=lambda _w, _m: workers,
    )
    # Seed initial state at suboptimal 2 capture / 6 round
    sched.record_timings(cap_sec=76.0, round_sec=246.0)
    plan0 = sched.refresh(window=2, pending_count=2, pending_layers=[0, 1], persist=False)
    assert plan0.cap_gpus == 2 and plan0.round_gpus == 6

    # Simulate realistic 8-GPU layers where true capture = 104 card-s (52 on 2 cap GPUs + 52 stolen by 4 round GPUs)
    # and true rounding = 168 card-s (layer cycle wall time = 41s while stuck at 2/6).
    t = 100.0
    sched.sync_pending([0, 1], now=t)
    cur_plan = plan0
    for step in range(6):
        t += 41.0
        cap_pids = list(cur_plan.capture_pids)
        rnd_pids = list(cur_plan.round_pids)
        # 8 slices totaling 104s: capture GPUs do 2 slices each (26s each), rounding GPUs steal the rest.
        slice_secs: dict[int, float] = {}
        rem_slices = 8
        for p in cap_pids:
            take = min(2, rem_slices)
            slice_secs[p] = 13.0 * take
            rem_slices -= take
        for p in rnd_pids[:rem_slices]:
            slice_secs[p] = 13.0
        sched.record_capture_wall(39.0, slice_secs_by_pid=slice_secs)
        sched.sync_pending([step + 1, step + 2], now=t)
        cur_plan = sched.refresh(window=2, pending_count=2, persist=False)

    # Must escape 2/6 and converge cleanly to the true 38% capture optimum: 3 capture / 5 round!
    assert cur_plan.cap_gpus == 3 and cur_plan.round_gpus == 5


def test_elastic_stays_at_2_6_when_capture_is_genuinely_light(tmp_path: Path) -> None:
    """Control test: when true capture is genuinely light (~40 card-s vs ~240 card-s rounding), stays at 2/6."""
    workers = _workers(7)
    sched = ElasticScheduler(
        tmp_path, "sig2", enabled=True, lead_pid=100, lead_pcie_root="root_0",
        live_workers_fn=lambda _w, _m: workers,
    )
    t = 50.0
    plan = sched.refresh(window=2, pending_count=2, persist=False)
    sched.sync_pending([0, 1], now=t)
    for step in range(4):
        t += 42.0
        # 40 card-s total capture (all done by capture GPUs, 0 stolen) vs 42*round_gpus rounding
        slice_secs = {p: 40.0 / len(plan.capture_pids) for p in plan.capture_pids}
        sched.record_capture_wall(20.0, slice_secs_by_pid=slice_secs)
        sched.sync_pending([step + 1, step + 2], now=t)
        plan = sched.refresh(window=2, pending_count=2, persist=False)
    assert plan.cap_gpus == 2 and plan.round_gpus == 6


def test_elastic_legacy_wall_fallback_preserved_when_no_slice_secs(tmp_path: Path) -> None:
    """Passing slice_secs_by_pid=None preserves exact backward-compatible cap_wall * cap_gpus behavior."""
    workers = _workers(7)
    sched = ElasticScheduler(
        tmp_path, "sig3", enabled=True, lead_pid=100, lead_pcie_root="root_0",
        live_workers_fn=lambda _w, _m: workers,
    )
    plan = sched.refresh(window=2, pending_count=0, persist=False)
    assert plan.cap_gpus == 4  # cold start 8//2
    sched.record_capture_wall(25.0)
    assert sched._cap_ema == 100.0
