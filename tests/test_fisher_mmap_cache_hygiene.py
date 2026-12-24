# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for mmap-safe checkpoint page-cache drop hygiene in Checkpoint and fisher_sens."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fitq.budget.sens_fast import should_drop_fisher_read_cache
from fitq.convert.ckpt import Checkpoint
from fitq.convert.families._common import read_layer_tensors


def _build_two_shard_ckpt(tmp_path: Path) -> Path:
    mdir = tmp_path / "model"
    mdir.mkdir()
    save_file(
        {
            "layers.0.dense.weight": torch.randn(4, 4, dtype=torch.float32),
            "layers.0.experts.gate_up_proj": torch.randn(2, 4, 4, dtype=torch.float32),
        },
        mdir / "shard_0.safetensors",
    )
    save_file(
        {
            "layers.0.other.weight": torch.randn(4, 4, dtype=torch.float32),
        },
        mdir / "shard_1.safetensors",
    )
    return mdir


def test_mmapped_shard_never_fadvise_evicted_by_get_many_or_close(tmp_path: Path, monkeypatch) -> None:
    """Shards backing mmap_tensor/memmap views are exempt from POSIX_FADV_DONTNEED; non-mmapped shards still drop."""
    mdir = _build_two_shard_ckpt(tmp_path)
    ck = Checkpoint(mdir)
    ck.drop_read_cache = True

    advised_inodes: list[int] = []

    def _spy_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        advised_inodes.append(os.fstat(fd).st_ino)

    dontneed = getattr(os, "POSIX_FADV_DONTNEED", 4)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", dontneed, raising=False)
    monkeypatch.setattr(os, "posix_fadvise", _spy_fadvise, raising=False)

    ino_mm = (mdir / "shard_0.safetensors").stat().st_ino
    ino_plain = (mdir / "shard_1.safetensors").stat().st_ino

    with ThreadPoolExecutor(max_workers=2) as pool:
        raw = read_layer_tensors(
            ck,
            "layers.0.",
            ["layers.0.dense.weight", "layers.0.other.weight", "layers.0.experts.gate_up_proj"],
            pool=pool,
            mmap_names={"layers.0.experts.gate_up_proj"},
        )

    assert "dense.weight" in raw and "other.weight" in raw and "experts.gate_up_proj" in raw
    assert getattr(raw["experts.gate_up_proj"], "_fitq_ro_mmap", False) is True
    # Control: non-mmapped shard_1 WAS advised DONTNEED, while mmapped shard_0 was NOT evicted.
    assert ino_plain in advised_inodes
    assert ino_mm not in advised_inodes

    # Closing handles and default drop_page_cache() must still skip mmapped shards unless include_mmapped=True.
    advised_inodes.clear()
    ck.close()
    ck.drop_page_cache()
    assert ino_plain in advised_inodes
    assert ino_mm not in advised_inodes

    advised_inodes.clear()
    ck.drop_page_cache(include_mmapped=True)
    assert ino_mm in advised_inodes


def test_total_weight_bytes_exact(tmp_path: Path) -> None:
    mdir = _build_two_shard_ckpt(tmp_path)
    ck = Checkpoint(mdir)
    want = (mdir / "shard_0.safetensors").stat().st_size + (mdir / "shard_1.safetensors").stat().st_size
    assert ck.total_weight_bytes() == want
    assert ck.total_weight_bytes() == want  # cached path


@pytest.mark.parametrize(
    "expert_source,ple_layers,ckpt_gib,avail_gib,expected",
    [
        ("mmap", None, 400, 128, False),       # mmap experts always preserve page cache
        ("copy", [1, 5], 400, 128, False),     # host-side PLE memmap tables preserve page cache
        ("copy", None, 60, 240, False),        # <= 50% available RAM: keep model hot across sweeps
        ("copy", None, 180, 240, True),        # > 50% available RAM & non-mmap: drop read-once cache
    ],
)
def test_should_drop_fisher_read_cache_policy(
    monkeypatch, expert_source, ple_layers, ckpt_gib, avail_gib, expected,
) -> None:
    monkeypatch.delenv("FITQ_FISHER_DROP_READ_CACHE", raising=False)
    ck = SimpleNamespace(total_weight_bytes=lambda: int(ckpt_gib * (1 << 30)))
    arch = SimpleNamespace(ck=ck, expert_source=expert_source, ple_layers=ple_layers, engram_layout=None)
    got = should_drop_fisher_read_cache(arch, avail_host_ram_bytes=int(avail_gib * (1 << 30)))
    assert got is expected


def test_should_drop_fisher_read_cache_env_override(monkeypatch) -> None:
    ck = SimpleNamespace(total_weight_bytes=lambda: 10 << 30)
    arch = SimpleNamespace(ck=ck, expert_source="mmap", ple_layers=[0], engram_layout=None)
    monkeypatch.setenv("FITQ_FISHER_DROP_READ_CACHE", "1")
    assert should_drop_fisher_read_cache(arch, avail_host_ram_bytes=500 << 30) is True
    monkeypatch.setenv("FITQ_FISHER_DROP_READ_CACHE", "0")
    assert should_drop_fisher_read_cache(arch, avail_host_ram_bytes=1 << 30) is False
