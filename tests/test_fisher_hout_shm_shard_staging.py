# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for roomy /dev/shm staging of transient multi-GPU fisher_hout shards."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from fitq.budget import fisher_hout as fh


def _fake_stv(total_gib: float, avail_gib: float):
    frsize = 4096
    return SimpleNamespace(
        f_frsize=frsize,
        f_blocks=int(total_gib * (1 << 30)) // frsize,
        f_bavail=int(avail_gib * (1 << 30)) // frsize,
    )


def test_resolve_multigpu_hout_staging_root_headroom_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Roomy shm (250 GiB avail) + roomy RAM (360 GiB avail) for 8 shards (est 64 GiB -> need 128 GiB shm, 160 GiB RAM).
    monkeypatch.setattr(os, "statvfs", lambda _p: _fake_stv(250, 245))
    assert fh.resolve_multigpu_hout_staging_root(8, shm_root=tmp_path, avail_ram_bytes=360 << 30) == tmp_path

    # Tight /dev/shm (64 GiB avail < 128 GiB) -> falls back to disk (None).
    monkeypatch.setattr(os, "statvfs", lambda _p: _fake_stv(64, 60))
    assert fh.resolve_multigpu_hout_staging_root(8, shm_root=tmp_path, avail_ram_bytes=360 << 30) is None

    # Tight cgroup RAM (120 GiB < 160 GiB) even with huge /dev/shm -> falls back to disk (None).
    monkeypatch.setattr(os, "statvfs", lambda _p: _fake_stv(250, 245))
    assert fh.resolve_multigpu_hout_staging_root(8, shm_root=tmp_path, avail_ram_bytes=120 << 30) is None

    # Single shard -> None.
    assert fh.resolve_multigpu_hout_staging_root(1, shm_root=tmp_path, avail_ram_bytes=360 << 30) is None

    # Explicit opt-out via FITQ_FISHER_HOUT_SHM_SHARDS=0 -> None.
    monkeypatch.setenv("FITQ_FISHER_HOUT_SHM_SHARDS", "0")
    assert fh.resolve_multigpu_hout_staging_root(8, shm_root=tmp_path, avail_ram_bytes=360 << 30) is None


def test_configure_multigpu_hout_uses_shm_staging_and_falls_back_to_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = SimpleNamespace(emit_hout=str(tmp_path / "hout_out"), hout_sums="split", hout_width_map=None, max_host_ram=None)

    # 1. Roomy shm -> shard --emit-hout points into fitq-fhout-* under shm_root.
    monkeypatch.setattr(fh, "resolve_multigpu_hout_staging_root", lambda *_a, **_kw: tmp_path)
    shards = [{"out": str(tmp_path / f"shard_{i}"), "argv": ["--shard", f"{i}/2"]} for i in range(2)]
    merge_argv: list[str] = []
    fh.configure_multigpu_hout(a, shards, merge_argv)
    for i, sh in enumerate(shards):
        idx = sh["argv"].index("--emit-hout")
        hdir = Path(sh["argv"][idx + 1])
        assert hdir.parent.name.startswith("fitq-fhout-")
        assert hdir.name == f"shard_{i}"
    assert "--prune-hout-shards" in merge_argv

    # 2. Tight shm (None) -> shard --emit-hout falls back to shard_i/hout on disk.
    monkeypatch.setattr(fh, "resolve_multigpu_hout_staging_root", lambda *_a, **_kw: None)
    shards2 = [{"out": str(tmp_path / f"shard_{i}"), "argv": ["--shard", f"{i}/2"]} for i in range(2)]
    merge_argv2: list[str] = []
    fh.configure_multigpu_hout(a, shards2, merge_argv2)
    for i, sh in enumerate(shards2):
        idx = sh["argv"].index("--emit-hout")
        assert Path(sh["argv"][idx + 1]) == tmp_path / f"shard_{i}" / "hout"
