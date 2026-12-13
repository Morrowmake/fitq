# SPDX-License-Identifier: Apache-2.0
"""Tests for ROCm GPU pinning and multi-wave hout orchestration: --hout-segment reaches multi-GPU / multi-wave
hout and can change on resume, --max-hours reaches multi-GPU hout shards (and must be > 0), and GPU pins
set HIP_VISIBLE_DEVICES alongside CUDA_VISIBLE_DEVICES on ROCm.
CPU only: stage subprocesses are stubbed; no GPU is touched."""
from __future__ import annotations

import time
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fitq import quantize  # noqa: E402
from fitq.convert.runtime import subprocess_orch as so


# --- GPU pinning -----------------------------------------------------------------------------------------------

def test_gpu_env_pins_hip_too_on_rocm(monkeypatch):
    monkeypatch.setattr(so, "_on_rocm", lambda: True)
    assert so.gpu_env(7) == {"CUDA_VISIBLE_DEVICES": "7", "HIP_VISIBLE_DEVICES": "7"}
    monkeypatch.setattr(so, "_on_rocm", lambda: False)
    assert so.gpu_env(7) == {"CUDA_VISIBLE_DEVICES": "7"}


def test_inherited_hip_visible_devices_decides_on_rocm(monkeypatch):
    monkeypatch.setattr(so, "_on_rocm", lambda: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,6")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "7,8")
    assert so.visible_devices_var() == "HIP_VISIBLE_DEVICES"
    assert so.parse_gpus("auto") == ["7", "8"]
    assert so.parse_gpus("1") == ["8"]
    assert so.detect_visible_gpus() == ["7", "8"]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")          # empty (CPU-only test runs): CUDA_VISIBLE_DEVICES decides
    assert so.parse_gpus("auto") == ["5", "6"]
    monkeypatch.setattr(so, "_on_rocm", lambda: False)     # NVIDIA: HIP_VISIBLE_DEVICES means nothing
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "7,8")
    assert so.parse_gpus("auto") == ["5", "6"]


# --- --hout-segment ----------------------------------------------------------------------------------------------

def _waves(tmp_path, segment_arg):
    return quantize._build_hout_waves_plan(
        work_dir=tmp_path, hout_dir=tmp_path / "hout", model_dir=tmp_path / "m", effective_text_dir=tmp_path / "t",
        gpus=["7", "8"], stage_device="cuda:0", threads=4, hout_row_chunk="auto", hout_rows=8, n_est_rows=8,
        n_apps=4, seq_len=64, hidden_size=64, hc_mult=1, is_looped=False, model_settings=None, segment_arg=segment_arg)


def _seg(argv):
    return argv[argv.index("--segment") + 1]


def test_hout_segment_reaches_every_shard(tmp_path):
    mg = _waves(tmp_path, "2")
    assert mg and len(mg["shards"]) == 2
    assert all(_seg(sh["argv"]) == "2" for sh in mg["shards"])
    assert mg["wave_plan_params"]["segment_arg"] == "2"
    assert all(_seg(sh["argv"]) == "auto" for sh in _waves(tmp_path, None)["shards"])


def test_hout_segment_is_not_part_of_the_resume_signature(tmp_path):
    a = {"name": "hout", "module": "fitq.convert.hout", "argv": ["--out", "x", "--segment", "auto", "--rows", "8"]}
    b = dict(a, argv=["--out", "x", "--segment", "2", "--rows", "8"])
    assert quantize._normalize_stage_for_signature(a) == quantize._normalize_stage_for_signature(b)
    c = dict(a, argv=["--out", "x", "--segment", "auto", "--rows", "9"])     # other hout options still count
    assert quantize._normalize_stage_for_signature(a) != quantize._normalize_stage_for_signature(c)


def test_rerun_segment_applies_to_a_saved_hout_plan(tmp_path):
    single = {"name": "hout", "module": "fitq.convert.hout", "argv": ["--segment", "auto", "--max-minutes", "0"]}
    assert _seg(quantize._hout_stage_with_segment(single, "1")["argv"]) == "1"
    multi = {"name": "hout", "module": "fitq.convert.hout", "argv": ["--segment", "auto"],
             "multi_gpu": _waves(tmp_path, None)}
    st = quantize._hout_stage_with_segment(multi, "1")
    assert all(_seg(sh["argv"]) == "1" for ws in st["multi_gpu"]["waves"] for sh in ws)
    assert all(_seg(sh["argv"]) == "1" for sh in st["multi_gpu"]["shards"])
    assert all(_seg(sh["argv"]) == "auto" for sh in multi["multi_gpu"]["shards"])          # the saved plan is untouched


# --- --max-hours on multi-GPU hout --------------------------------------------------------------------------------

class _P:
    def __init__(self, rc):
        self.rc, self.killed, self.pid = rc, False, 1

    def wait(self):
        return self.rc

    def poll(self):
        return self.rc


def _orch(tmp_path, rcs, deadline):
    stage = {"name": "hout", "module": "fitq.convert.hout", "multi_gpu": _waves(tmp_path, None)}
    spawned, termed, ran = [], [], []

    def spawn(mod, argv, extra_env=None):
        p = _P(rcs[len(spawned)] if len(spawned) < len(rcs) else 0)
        spawned.append((list(argv), dict(extra_env or {}), p))
        return p
    rc = so.run_parallel_shard_merge(
        stage, keep_work=True, deadline=deadline, spawn_stage_fn=spawn,
        run_stage_fn=lambda mod, argv, extra_env=None: ran.append(argv) or 0,
        terminate_procs_fn=lambda ps: termed.extend(ps), shm_root=tmp_path)
    return rc, spawned, termed, ran


def test_shards_get_the_time_left_and_a_pause_is_a_pause(tmp_path):
    rc, spawned, termed, ran = _orch(tmp_path, [3, 0], deadline=time.time() + 90 * 60)
    assert rc == 3
    assert len(spawned) == 2
    for argv, _env, _p in spawned:
        assert 88.0 < float(argv[argv.index("--max-minutes") + 1]) <= 90.0
    assert not [p for p in termed if p is spawned[1][2]]       # the other shard was left to reach its own pause
    assert ran == []                                           # no merge of a paused hout


def test_used_up_budget_starts_no_wave(tmp_path):
    rc, spawned, _t, ran = _orch(tmp_path, [], deadline=time.time() + 20)
    assert rc == 3 and spawned == [] and ran == []


def test_no_budget_keeps_unlimited_shards(tmp_path):
    rc, spawned, _t, ran = _orch(tmp_path, [0, 0], deadline=None)
    assert rc == 0 and len(ran) == 1
    for argv, _env, _p in spawned:
        assert argv[argv.index("--max-minutes") + 1] == "0"


def test_failed_shard_still_stops_the_others(tmp_path):
    rc, spawned, termed, ran = _orch(tmp_path, [2, 0], deadline=time.time() + 3600)
    assert rc == 2 and spawned[1][2] in termed and ran == []


# --- --max-hours must be > 0 ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("h", ["0", "-1"])
def test_max_hours_must_be_positive(tmp_path, h, capsys, monkeypatch):
    from test_max_hours import _args, _setup, _stub
    _setup(tmp_path)
    calls = _stub(monkeypatch, {})
    rc = quantize.main(_args(tmp_path, "--max-hours", h))
    assert calls == []
    assert rc != 0 and rc != 3
    assert "--max-hours must be > 0" in capsys.readouterr().err
