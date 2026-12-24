"""Tests for looped convert scratch preflight accounting for /dev/shm stream routing."""
from __future__ import annotations

from pathlib import Path

import pytest

from fitq import quantize as qmod
from fitq.convert.runtime import stream_budget as sb


def test_effective_looped_disk_scratch_discounts_streams_when_shm_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FITQ_SHM_STREAMS", raising=False)
    work_b = 130_460_000_000
    streams_b = 97_840_000_000
    total_b = work_b + streams_b

    # Roomy /dev/shm + host RAM (uncapped cgroup): 2-parity streams fit -> disk needs only work/loop.
    eff_b, in_shm = sb.effective_looped_disk_scratch_bytes(
        total_b,
        streams_b,
        keep_work=False,
        low_disk=False,
        shm_free_override=250 << 30,
        cgroup_headroom_override=340 << 30,
        host_avail_override=450 << 30,
        unified_override=False,
        hole_punch_override=True,
    )
    assert in_shm is True
    assert eff_b == work_b

    # Tighter 140 GiB cgroup with --low-disk-noresume (1.25x hole-punched streams = ~57 GiB <= 77 GiB).
    eff_ld, in_shm_ld = sb.effective_looped_disk_scratch_bytes(
        total_b,
        streams_b,
        keep_work=False,
        low_disk=True,
        shm_free_override=250 << 30,
        cgroup_headroom_override=140 << 30,
        host_avail_override=450 << 30,
        unified_override=False,
        hole_punch_override=True,
    )
    assert in_shm_ld is True
    assert eff_ld == work_b

    # Same 140 GiB cgroup WITHOUT --low-disk-noresume: 2-parity (~91 GiB) > 77 GiB -> stays on disk.
    eff_no_ld, in_shm_no_ld = sb.effective_looped_disk_scratch_bytes(
        total_b,
        streams_b,
        keep_work=False,
        low_disk=False,
        shm_free_override=250 << 30,
        cgroup_headroom_override=140 << 30,
        host_avail_override=450 << 30,
        unified_override=False,
        hole_punch_override=True,
    )
    assert in_shm_no_ld is False
    assert eff_no_ld == total_b


def test_effective_looped_disk_scratch_fails_closed_on_tight_shm_keep_work_or_env_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_b = 130_460_000_000
    streams_b = 97_840_000_000
    total_b = work_b + streams_b

    # 1. Tight /dev/shm (64 GiB): cannot hold streams -> full total_b checked on disk.
    eff_b, in_shm = sb.effective_looped_disk_scratch_bytes(
        total_b,
        streams_b,
        low_disk=True,
        shm_free_override=64 << 30,
        cgroup_headroom_override=256 << 30,
        host_avail_override=450 << 30,
        unified_override=False,
        hole_punch_override=True,
    )
    assert in_shm is False
    assert eff_b == total_b

    # 2. keep_work=True disables /dev/shm auto-routing -> full total_b checked on disk.
    eff_kw, in_shm_kw = sb.effective_looped_disk_scratch_bytes(
        total_b,
        streams_b,
        keep_work=True,
        low_disk=True,
        shm_free_override=250 << 30,
        cgroup_headroom_override=340 << 30,
        host_avail_override=450 << 30,
        unified_override=False,
        hole_punch_override=True,
    )
    assert in_shm_kw is False
    assert eff_kw == total_b

    # 3. FITQ_SHM_STREAMS=0 disables /dev/shm auto-routing -> full total_b checked on disk.
    monkeypatch.setenv("FITQ_SHM_STREAMS", "0")
    eff_env, in_shm_env = sb.effective_looped_disk_scratch_bytes(
        total_b,
        streams_b,
        low_disk=True,
        shm_free_override=250 << 30,
        cgroup_headroom_override=340 << 30,
        host_avail_override=450 << 30,
        unified_override=False,
        hole_punch_override=True,
    )
    assert in_shm_env is False
    assert eff_env == total_b

    # 4. Backward compatibility when looped_streams_bytes == 0 -> full total_b checked on disk.
    monkeypatch.delenv("FITQ_SHM_STREAMS", raising=False)
    eff_zero, in_shm_zero = sb.effective_looped_disk_scratch_bytes(
        total_b,
        0,
        low_disk=True,
        shm_free_override=250 << 30,
        cgroup_headroom_override=340 << 30,
        host_avail_override=450 << 30,
        unified_override=False,
        hole_punch_override=True,
    )
    assert in_shm_zero is False
    assert eff_zero == total_b


def _make_looped_convert_plan(tmp_path: Path, *, work_b: int, streams_b: int, low_disk: bool = True) -> dict:
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out"
    model_dir = tmp_path / "model"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    argv = ["--work", str(work_dir), "--out", str(out_dir)]
    if low_disk:
        argv.append("--low-disk-noresume")
    return {
        "model": str(model_dir),
        "work": str(work_dir),
        "out": str(out_dir),
        "gpus": ["0"],
        "keep_work": False,
        "low_disk": low_disk,
        "stages": [
            {
                "name": "convert",
                "module": "fitq.convert.driver",
                "argv": argv,
                "looped_work_bytes": work_b,
                "looped_streams_bytes": streams_b,
                "looped_scratch_bytes": work_b + streams_b,
            }
        ],
    }


def test_quantize_main_looped_preflight_passes_with_shm_and_refuses_tight_disk_or_tight_shm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    work_b = 130_460_000_000
    streams_b = 97_840_000_000
    called: list[str] = []

    monkeypatch.setattr(qmod, "_preflight_checks", lambda *_a, **_kw: None)
    monkeypatch.setattr(qmod, "_write_pipeline_state", lambda *_a, **_kw: None)
    monkeypatch.setattr(qmod, "probe_hardware", lambda **_kw: {})
    monkeypatch.setattr(qmod, "format_convert_preflight_card", lambda *_a, **_kw: "")
    monkeypatch.setattr(qmod, "confirm_long_run", lambda *_a, **_kw: True)
    monkeypatch.setattr(qmod, "_run_stage_subprocess", lambda mod, argv, extra_env=None: (called.append(mod), 0)[1])

    def _run_with_plan(plan: dict) -> int:
        state_p = Path(plan["work"]) / "pipeline_state.json"
        monkeypatch.setattr(qmod, "_build_plan_with_automap", lambda _a: (plan, None))
        monkeypatch.setattr(qmod, "_init_or_resume_state", lambda _p: (state_p, {"stages": {}}))
        return qmod.main([plan["model"], plan["out"], "-y"])

    # Case A: 231.2 GB free disk + roomy /dev/shm -> passes preflight & invokes convert.
    plan_ok = _make_looped_convert_plan(tmp_path / "ok", work_b=work_b, streams_b=streams_b, low_disk=True)
    monkeypatch.setattr(qmod, "_free_disk_bytes", lambda _p: 231_200_000_000)
    monkeypatch.setattr(sb, "effective_looped_disk_scratch_bytes", lambda tot, st, **_kw: (work_b, True))
    rc = _run_with_plan(plan_ok)
    assert rc == 0
    assert called == ["fitq.convert.driver"]

    # Case B (planted fault): 231.2 GB free disk + tight /dev/shm -> refuses loudly (228.3 GB > 0.95 * 231.2 GB).
    called.clear()
    capsys.readouterr()
    plan_tight_shm = _make_looped_convert_plan(tmp_path / "tight_shm", work_b=work_b, streams_b=streams_b, low_disk=True)
    monkeypatch.setattr(sb, "effective_looped_disk_scratch_bytes", lambda tot, st, **_kw: (tot, False))
    rc_shm = _run_with_plan(plan_tight_shm)
    assert rc_shm == 2
    assert called == []
    err_shm = capsys.readouterr().err
    assert "work/loop + streams" in err_shm

    # Case C (planted fault): genuinely tight disk (100 GB free) even with roomy /dev/shm -> refuses loudly.
    called.clear()
    plan_tight_disk = _make_looped_convert_plan(tmp_path / "tight_disk", work_b=work_b, streams_b=streams_b, low_disk=True)
    monkeypatch.setattr(qmod, "_free_disk_bytes", lambda _p: 100_000_000_000)
    monkeypatch.setattr(sb, "effective_looped_disk_scratch_bytes", lambda tot, st, **_kw: (work_b, True))
    rc_disk = _run_with_plan(plan_tight_disk)
    assert rc_disk == 2
    assert called == []
    err_disk = capsys.readouterr().err
    assert "work/loop (streams in /dev/shm)" in err_disk
