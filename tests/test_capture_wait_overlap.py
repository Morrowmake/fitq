# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & fault tests verifying lead GPU overlaps capture-slice waits with open pending rounding work."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from fitq.convert.driver_workers import CaptureShardCoordinator
from fitq.convert.runtime import capshard


def _make_stub_coord(tmp_path: Path, *, k: int = 2) -> tuple[CaptureShardCoordinator, Path, nn.Module]:
    coord = object.__new__(CaptureShardCoordinator)
    coord.dev = "cpu"
    coord.shard_root = tmp_path / "shards"
    coord.shard_root.mkdir(parents=True, exist_ok=True)
    coord.work = tmp_path / "work"
    (coord.work / "layers").mkdir(parents=True, exist_ok=True)
    coord.sig = "test_sig"
    coord.up_on = False
    coord.todo = {0, 1}
    coord.need_mtp_stream = False
    coord.streams = {
        "base": SimpleNamespace(N=8, ids=torch.zeros((8, 16), dtype=torch.long)),
    }
    coord.a = SimpleNamespace(
        capture_shards=k, calib_bs=4, capture_spill=False, record_to=None,
        moe_cover_n=None, coverage=None, budget_min=None,
    )
    coord.t0 = 0.0
    coord._active_accum_dirs = set()
    coord.log = lambda _m: None

    layer = nn.Linear(4, 4, bias=False)
    return coord, coord.shard_root, layer


def test_sharded_capture_runs_idle_work_while_waiting_for_worker_slice(tmp_path, monkeypatch):
    """When lead finishes slice 0/2 and slice 1/2 is still in flight on a worker, lead executes idle_work_fn."""
    coord, shard_root, layer = _make_stub_coord(tmp_path, k=2)
    ex = SimpleNamespace(gate_up_proj=torch.zeros((4, 8, 4)))

    take_calls = []

    def _fake_take(d, k, part_fn, fn, plan=None):
        take_calls.append(len(take_calls))
        if len(take_calls) == 1:
            # Lead completes slice 0/2 on the first iteration
            part_fn(d, 0).write_bytes(b"p0")
            return True
        # Slice 1/2 is claimed by worker -> lead cannot take it
        return False

    monkeypatch.setattr(coord, "_take_shard_slice", _fake_take)

    idle_calls = []

    def _idle_work(yield_fn):
        assert yield_fn() is False
        idle_calls.append(1)
        # Simulate worker completing slice 1/2 while lead was doing useful rounding work!
        d = capshard.layer_dir(shard_root, 1, None)
        capshard.part_path(d, 1).write_bytes(b"p1")
        assert yield_fn() is True
        return True

    d, plan, _stop, _t0, _t1, cerr = coord.sharded_capture_slices_only(
        1, layer, ex, par=0, app=None, attempt=0, idle_work_fn=_idle_work,
    )
    assert cerr is None
    assert len(idle_calls) == 1
    assert capshard.part_path(d, 0).is_file() and capshard.part_path(d, 1).is_file()


def test_sharded_capture_yields_immediately_on_corrupt_accum(tmp_path, monkeypatch):
    """Planted fault control: CORRUPT accumulator immediately trips yield_fn and aborts wait loop."""
    coord, shard_root, layer = _make_stub_coord(tmp_path, k=2)
    ex = SimpleNamespace(gate_up_proj=torch.zeros((4, 8, 4)))

    monkeypatch.setattr(coord, "_take_shard_slice", lambda *_a, **_kw: False)

    idle_seen = []

    def _idle_work(yield_fn):
        idle_seen.append(yield_fn())
        d = capshard.layer_dir(shard_root, 1, None)
        capshard.write_accum_state(d, capshard.AccumState.CORRUPT, reason="planted fault")
        assert yield_fn() is True
        return True

    _d, _plan, _stop, _t0, _t1, cerr = coord.sharded_capture_slices_only(
        1, layer, ex, par=0, app=None, attempt=0, idle_work_fn=_idle_work,
    )
    assert cerr == "lock-verified dirty matrix accumulator"
    assert idle_seen == [False]


def test_sharded_capture_sync_path_forwards_idle_work_fn_and_helper_respects_yield(tmp_path, monkeypatch):
    """Sync default sharded_capture() must forward idle_work_fn so lead overlaps worker-slice waits."""
    from fitq.convert.pipe_accel import make_capture_idle_work

    coord, _shard_root, layer = _make_stub_coord(tmp_path, k=2)
    ex = SimpleNamespace(gate_up_proj=torch.zeros((4, 8, 4)))

    seen_idle = []

    def _fake_slices_only(l, layer, ex, par, app=None, attempt=0, idle_work_fn=None):
        seen_idle.append(idle_work_fn)
        assert idle_work_fn is not None
        assert idle_work_fn(lambda: False) is True
        return tmp_path / "d", {"k": 2}, None, 0.0, 1.0, None

    monkeypatch.setattr(coord, "sharded_capture_slices_only", _fake_slices_only)
    monkeypatch.setattr(coord, "merge_captured_slices", lambda *_a, **_kw: ({"H": {}}, None))

    worked = []

    def _lead_work(pj, *, extra_yield=None):
        worked.append((pj, extra_yield()))
        return pj == 0

    idle_fn = make_capture_idle_work([2, 0, 1], _lead_work)
    hres, recd = coord.sharded_capture(3, layer, ex, par=0, idle_work_fn=idle_fn)
    assert hres == {"H": {}} and recd is None
    assert len(seen_idle) == 1
    assert worked == [(0, False)]

    # Planted-fault / immediate-yield control: when yield_fn() is already True, no lead_work is invoked.
    worked.clear()
    assert idle_fn(lambda: True) is False
    assert worked == []
