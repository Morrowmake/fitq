# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for parallel CUDA extension prebuild & driver startup background pre-warm."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fitq.convert.runtime import build as bmod


def test_is_built_and_missing_kernels_detect_warm_vs_cold(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FITQ_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(bmod, "HERE", tmp_path / "pkg")
    # Ensure no prebuilt dir exists inside fake pkg; only cache_root() is checked.
    monkeypatch.setattr(bmod, "kernel_sha", lambda name: f"{name:0<12}")
    monkeypatch.setattr(bmod, "recipe", lambda name, arch: "rec123456789")
    monkeypatch.setattr(bmod, "is_hip", lambda: False)
    monkeypatch.setattr(bmod, "stamp", lambda: {"torch": "2.9", "cuda": "13.3", "python": [3, 12]})

    miss_cold = bmod.missing_kernels(["fitq2_v4_fused", "fitq2_v8_fused"], arch=(8, 0))
    assert miss_cold == ["fitq2_v4_fused", "fitq2_v8_fused"]

    # Populate matching .so + BUILT.json for fitq2_v4_fused only.
    d_v4 = bmod.build_dir("fitq2_v4_fused", (8, 0))
    d_v4.mkdir(parents=True)
    (d_v4 / "fitq2_v4_fused.so").write_bytes(b"fake_so")
    (d_v4 / bmod.STAMP).write_text(json.dumps(bmod.stamp()))

    assert bmod.is_built("fitq2_v4_fused", (8, 0)) is True
    assert bmod.is_built("fitq2_v8_fused", (8, 0)) is False
    assert bmod.missing_kernels(["fitq2_v4_fused", "fitq2_v8_fused"], arch=(8, 0)) == ["fitq2_v8_fused"]


def test_prebuild_missing_runs_parallel_subprocesses_and_raises_on_failure(monkeypatch) -> None:
    monkeypatch.setattr(bmod, "is_built", lambda name, arch: name == "fitq2_enc")
    monkeypatch.setattr(bmod, "is_hip", lambda: False)

    seen_cmds: list[list[str]] = []
    seen_envs: list[str | None] = []

    def _fake_run(cmd, env=None, capture_output=False, text=False):
        seen_cmds.append(list(cmd))
        seen_envs.append((env or {}).get("CUDA_VISIBLE_DEVICES"))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    logs: list[str] = []
    built = bmod.prebuild_missing(
        ["fitq2_enc", "fitq2_v4_fused", "fitq2_v8_fused", "fitq2_v16_fused"],
        arch=(8, 0),
        max_workers=3,
        log=logs.append,
    )
    assert set(built) == {"fitq2_v4_fused", "fitq2_v8_fused", "fitq2_v16_fused"}
    assert len(seen_cmds) == 3
    assert all(e == "" for e in seen_envs)
    assert any("prebuilding 3 missing kernel(s) in parallel" in m for m in logs)

    # Planted fault RED control: non-zero subprocess exit MUST raise RuntimeError loudly!
    def _fail_run(cmd, env=None, capture_output=False, text=False):
        return SimpleNamespace(returncode=2, stdout="", stderr="nvcc fatal: synthetic error")

    monkeypatch.setattr(subprocess, "run", _fail_run)
    with pytest.raises(RuntimeError, match="synthetic error"):
        bmod.prebuild_missing(["fitq2_v4_fused"], arch=(8, 0), max_workers=1)


def test_start_background_prebuild_noop_when_warm_or_disabled(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
    monkeypatch.setattr(bmod, "missing_kernels", lambda arch=None: [])
    assert bmod.start_background_prebuild(torch.device("cuda", 0)) is None
    assert bmod.start_background_prebuild("cuda:0") is None
    assert bmod.start_background_prebuild("cpu") is None

    monkeypatch.setattr(bmod, "missing_kernels", lambda arch=None: ["fitq2_v4_fused"])
    monkeypatch.setenv("FITQ_PREBUILD_CUDA_EXT", "0")
    assert bmod.start_background_prebuild("cuda:0") is None
