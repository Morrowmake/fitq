# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for Issue #92: FUSE/SSHFS startup warning in fitq.convert.driver."""
from __future__ import annotations

from pathlib import Path

from fitq.budget.sens_chunk import warn_if_convert_paths_on_fuse


_SAMPLE_MOUNTS = (
    "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
    "host-a:/srv/models /mnt/sshfs_models fuse.sshfs rw,nosuid,nodev 0 0\n"
    "host-a:/srv/fitq_workspace /mnt/sshfs_work fuse.sshfs rw,nosuid,nodev 0 0\n"
    "10.1.1.11:/srv/fitq_workspace /mnt/nfs_work nfs4 rw,nconnect=8 0 0\n"
    "/dev/nvme1n1 /mnt/sshfs_work/local_nvme xfs rw,relatime 0 0\n"
)


def test_convert_fuse_warning_distinguishes_model_and_workspace():
    """Warning separates --model weight reads from workspace/output paths and skips duplicated --transient."""
    logged: list[str] = []
    msg = warn_if_convert_paths_on_fuse(
        model="/mnt/sshfs_models/deepseek_v41",
        out="/mnt/sshfs_work/out/run1",
        work="/mnt/sshfs_work/work/run1",
        transient="/mnt/sshfs_work/work/run1",
        log_fn=logged.append,
        mounts_text=_SAMPLE_MOUNTS,
    )
    assert msg is not None
    assert logged == [msg]
    assert "weight reads: --model=/mnt/sshfs_models/deepseek_v41 (fuse.sshfs)" in msg
    assert "workspace/output: --out=/mnt/sshfs_work/out/run1 (fuse.sshfs), --work=/mnt/sshfs_work/work/run1 (fuse.sshfs)" in msg
    assert "--transient=" not in msg
    assert "kernel NFSv4 (nconnect=8)" in msg


def test_convert_fuse_warning_reports_distinct_transient_only():
    """Separate --transient on FUSE is reported while local NVMe / NFSv4 paths stay silent."""
    logged: list[str] = []
    msg = warn_if_convert_paths_on_fuse(
        model="/mnt/sshfs_work/local_nvme/model",
        out="/mnt/nfs_work/out",
        work="/mnt/nfs_work/work",
        transient="/mnt/sshfs_work/transient",
        log_fn=logged.append,
        mounts_text=_SAMPLE_MOUNTS,
    )
    assert msg is not None
    assert "weight reads:" not in msg
    assert "workspace/output: --transient=/mnt/sshfs_work/transient (fuse.sshfs)" in msg


def test_convert_fuse_warning_silent_on_nvme_nfs_and_hf_repo_id(monkeypatch, tmp_path: Path):
    """No warning when all local paths are NVMe/NFSv4 and --model is a non-existent relative HF repo ID."""
    # Even if cwd itself were mounted on FUSE, a relative HF repo ID must not falsely trigger --model.
    fuse_cwd_mounts = f"remote:/cwd {tmp_path.resolve()} fuse.sshfs rw 0 0\n" + _SAMPLE_MOUNTS
    monkeypatch.chdir(tmp_path)
    logged: list[str] = []
    msg = warn_if_convert_paths_on_fuse(
        model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        out="/mnt/nfs_work/out",
        work="/mnt/nfs_work/work",
        transient=None,
        log_fn=logged.append,
        mounts_text=fuse_cwd_mounts,
    )
    assert msg is None
    assert logged == []


def test_driver_startup_wires_convert_fuse_warning(monkeypatch, tmp_path: Path):
    """fitq.convert.driver.main invokes warn_if_convert_paths_on_fuse with resolved startup paths."""
    from fitq.budget import sens_chunk
    from fitq.convert import driver, settings as conv_settings

    captured: list[dict] = []

    class _StopAfterWarn(RuntimeError):
        pass

    def _spy_warn(*, model, out, work, transient=None, log_fn=None, **_kw):
        captured.append({"model": model, "out": out, "work": work, "transient": transient, "log_fn": log_fn})
        raise _StopAfterWarn("verified")

    monkeypatch.setattr(sens_chunk, "warn_if_convert_paths_on_fuse", _spy_warn)
    monkeypatch.setattr(conv_settings, "for_model", lambda *_a, **_kw: None)
    monkeypatch.setattr(driver, "apply_model_recipe", lambda *_a, **_kw: None)
    monkeypatch.setattr(driver, "kind_defaults", lambda *_a, **_kw: None)
    monkeypatch.setattr(driver, "_resolve_default_tap_chunk", lambda *_a, **_kw: None)

    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    trans_dir = tmp_path / "trans"
    try:
        driver.main([
            "--model", str(tmp_path / "model"),
            "--out", str(out_dir),
            "--work", str(work_dir),
            "--transient", str(trans_dir),
            "--text", str(tmp_path / "calib"),
            "--bits", "3",
        ])
    except _StopAfterWarn:
        pass
    assert len(captured) == 1
    assert captured[0]["model"] == str(tmp_path / "model")
    assert Path(captured[0]["out"]) == out_dir
    assert Path(captured[0]["work"]) == work_dir
    assert Path(captured[0]["transient"]) == trans_dir
    assert callable(captured[0]["log_fn"])
