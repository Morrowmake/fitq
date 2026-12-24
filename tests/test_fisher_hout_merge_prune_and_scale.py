# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for multi-GPU fused H_out shard pruning on merge and RAM/CPU-aware merge parallelism."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fitq.budget import fisher_sens as fs
from fitq.budget.fisher_hout import (
    SHARD_MANIFEST_NAME,
    _resolve_merge_workers,
    configure_multigpu_hout,
)
from fitq.budget.fisher_sens import run_fisher_sensitivity
from fitq.convert.sources import HoutSource
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir


def test_configure_multigpu_hout_enables_prune_hout_shards_by_default(tmp_path: Path) -> None:
    ns = SimpleNamespace(emit_hout=str(tmp_path / "hout"), hout_sums="split", hout_width_map=None)
    shards = [{"out": str(tmp_path / "sh0"), "argv": []}, {"out": str(tmp_path / "sh1"), "argv": []}]
    merge_argv: list[str] = []
    configure_multigpu_hout(ns, shards, merge_argv)
    assert "--prune-hout-shards" in merge_argv
    assert "--emit-hout" in merge_argv


def test_cli_merge_with_prune_hout_shards_unlinks_shard_layers_and_matches_exact(tmp_path: Path, monkeypatch) -> None:
    """`fisher_sens --merge --emit-hout --prune-hout-shards` removes shard layerNNN.pt files after exact merge."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_mp", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "cal_mp", n_rows=8, seq_len=12, vocab=64, seed=61)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (4, 4))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 4)

    sh0, sh1 = tmp_path / "sh0", tmp_path / "sh1"
    run_fisher_sensitivity(
        model_dir, text_dir, sh0, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=7,
        shard="0/2", emit_hout=sh0 / "hout", hout_sums="ieee",
    )
    run_fisher_sensitivity(
        model_dir, text_dir, sh1, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=7,
        shard="1/2", emit_hout=sh1 / "hout", hout_sums="ieee",
    )
    assert (sh0 / "hout" / "layer000.pt").is_file()
    assert (sh1 / "hout" / "layer001.pt").is_file()

    # Reference merge WITHOUT pruning
    hout_keep = tmp_path / "hout_keep"
    rc_keep = fs.main(["--merge", str(sh0), str(sh1), "--out", str(tmp_path / "sens_keep"), "--emit-hout", str(hout_keep)])
    assert rc_keep == 0
    assert (sh0 / "hout" / "layer000.pt").is_file()
    assert (sh1 / "hout" / "layer001.pt").is_file()

    # Merge WITH --prune-hout-shards: shard layer files & manifests are unlinked, output is 0-bit identical!
    hout_pruned = tmp_path / "hout_pruned"
    rc_prune = fs.main([
        "--merge", str(sh0), str(sh1), "--out", str(tmp_path / "sens_pruned"),
        "--emit-hout", str(hout_pruned), "--prune-hout-shards",
    ])
    assert rc_prune == 0
    for sd in (sh0 / "hout", sh1 / "hout"):
        assert not (sd / "layer000.pt").exists()
        assert not (sd / "layer001.pt").exists()
        assert not (sd / SHARD_MANIFEST_NAME).exists()

    sk, sp = HoutSource(hout_keep, legacy=False), HoutSource(hout_pruned, legacy=False)
    for l in range(2):
        dk, dp = sk.layer(l)["dense"], sp.layer(l)["dense"]
        assert set(dk.keys()) == set(dp.keys())
        for k in dk:
            assert torch.equal(dk[k], dp[k])
    sk.close()
    sp.close()


def test_resolve_merge_workers_scales_with_cpus_and_bounds_ram(monkeypatch) -> None:
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: set(range(32)), raising=False)
    monkeypatch.setattr("fitq.convert.runner.available_host_ram_bytes", lambda **kw: 256 << 30)
    # 178 MiB layers on 32 cores + 256 GiB RAM -> scales cleanly to 24 workers with GIL-free streaming I/O
    assert _resolve_merge_workers(None, 40, sample_bytes=178 << 20) == 24
    # Tight 2 GiB RAM with 256 MiB layers -> 0.25 * 2 GiB / (512 MiB) = 1 worker (OOM-safe!)
    monkeypatch.setattr("fitq.convert.runner.available_host_ram_bytes", lambda **kw: 2 << 30)
    assert _resolve_merge_workers(None, 40, sample_bytes=256 << 20) == 1
    # Explicit procs override honored
    assert _resolve_merge_workers(6, 40, sample_bytes=256 << 20) == 6
