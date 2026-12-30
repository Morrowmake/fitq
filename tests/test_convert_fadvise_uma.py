# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for Issue #131: Phase 3 POSIX_FADV_DONTNEED eviction and UMA Active(file) page-cache guard."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import torch

from fitq.convert import capture, expert_batch, expert_post_fast, moe_pipe, runner
from fitq.convert.runtime import atomic, compat, workers
from fitq.format import writer


def test_evict_page_cache_linux_opt_out_and_platform_guard(tmp_path: Path, monkeypatch):
    f = tmp_path / "artifact.pt"
    f.write_bytes(b"fitq-artifact-bytes")

    events: list[tuple] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "fdatasync", lambda fd: events.append(("fdatasync", fd)), raising=False)
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, ln, adv: events.append(("fadvise", fd, off, ln, adv)), raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.delenv("FITQ_CONVERT_FADVISE_DONTNEED", raising=False)

    assert atomic.evict_page_cache(f) is True
    assert len(events) == 1 and events[0][0] == "fadvise" and events[0][2:] == (0, 0, 4)

    # Write-side sync=True calls fdatasync before posix_fadvise so dirty pages are actually evicted
    events.clear()
    assert atomic.evict_page_cache(f, sync=True) is True
    assert [e[0] for e in events] == ["fdatasync", "fadvise"]
    assert events[1][2:] == (0, 0, 4)

    # Explicit env opt-out disables eviction
    events.clear()
    monkeypatch.setenv("FITQ_CONVERT_FADVISE_DONTNEED", "0")
    assert atomic.evict_page_cache(f, sync=True) is False
    assert len(events) == 0

    # Non-Linux platforms are clean no-ops
    monkeypatch.setenv("FITQ_CONVERT_FADVISE_DONTNEED", "1")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert atomic.evict_page_cache(f, sync=True) is False
    assert len(events) == 0

    # Missing file returns False without raising
    monkeypatch.setattr(sys, "platform", "linux")
    assert atomic.evict_page_cache(tmp_path / "missing.pt", sync=True) is False


def test_phase3_artifacts_evict_page_cache_on_write_and_read(tmp_path: Path, monkeypatch):
    """Part saves/reads, dense task saves, assembled layer commits, and SpilledCalls all issue best-effort eviction."""
    evicted: list[tuple[Path, bool]] = []
    monkeypatch.setattr(atomic, "evict_page_cache", lambda p, *, sync=False: (evicted.append((Path(p), bool(sync))) or True))

    # 1. workers.save_part
    part_p = tmp_path / "L000.parts" / "e0000.pt"
    part_p.parent.mkdir(parents=True)
    assert workers.save_part(part_p, {"records": [], "stats": {}}) == "saved"
    assert (part_p, True) in evicted

    # 2. writer.load_layer_part: mapped=False evicts (sync=False); mapped=True does NOT evict while tensors stay mapped
    evicted.clear()
    writer.load_layer_part(part_p, names=None, mapped=False)
    assert (part_p, False) in evicted
    evicted.clear()
    writer.load_layer_part(part_p, names=None, mapped=True)
    assert not evicted

    # 3. workers.save_dense_task
    evicted.clear()
    dense_p = tmp_path / "capture" / "L000.dense.pt"
    dense_p.parent.mkdir(parents=True)
    workers.save_dense_task(dense_p, {"H": {"q": torch.eye(4)}, "n": {"q": 1}})
    assert (dense_p, True) in evicted

    # 4. moe_pipe.write_and_cleanup_layer_commit (non-prepacked path)
    evicted.clear()
    work = tmp_path / "work"
    capd = tmp_path / "cap"
    (work / "layers").mkdir(parents=True)
    capd.mkdir(parents=True)
    moe_pipe.write_and_cleanup_layer_commit(
        name="L000",
        work=work,
        capd=capd,
        records=[],
        stats={},
        orig=None,
        orig_experts=None,
        use_prepacked=False,
        file_names_hdr=None,
        save_prepacked_fn=lambda *_a, **_kw: None,
        atomic_torch_save_fn=atomic.atomic_torch_save,
        atomic_write_json_fn=atomic.atomic_write_json,
        enc_total_fn=lambda _n: None,
        drop_spill_fn=lambda *_a: None,
        round_from=None,
        save_orig=False,
        fingerprint=False,
        arch_dtype=torch.bfloat16,
    )
    assert (work / "layers" / "L000.pt", True) in evicted

    # 5. capture.SpilledCalls write (sync=True) + iterate (sync=False)
    evicted.clear()
    sdir = tmp_path / "spill"
    sc = capture.SpilledCalls(sdir)
    call_tuple = (
        torch.zeros((4, 8), dtype=torch.bfloat16),
        torch.zeros((4, 2), dtype=torch.int64),
        torch.ones((4, 2), dtype=torch.float32),
    )
    sc.append(call_tuple, behind=False)
    shard_p = sdir / "c000000.pt"
    assert (shard_p, True) in evicted

    evicted.clear()
    got1 = list(sc)
    assert len(got1) == 1
    assert (shard_p, False) in evicted

    evicted.clear()
    got2 = list(sc)  # second pass takes verified mmap=True branch
    assert len(got2) == 1
    assert (shard_p, False) in evicted


def test_uma_safe_avail_and_prefetch_can_fit_cap_against_sticky_active_file(tmp_path: Path, monkeypatch):
    """Issue #131: sticky Active(file) page cache reduces UMA safe headroom and prefetch eligibility,
    while leaving discrete-GPU behavior 100% untouched."""
    # Simulate 121.6 GiB GB10 with 60 GiB MemAvailable, of which 22 GiB is sticky Active(file),
    # leaving only MemFree (10 GiB) + Inactive(file) (18 GiB) = 28 GiB immediately reclaimable.
    mi = tmp_path / "meminfo"
    mi.write_text(
        f"MemTotal:       {122 * 1024 * 1024} kB\n"
        f"MemFree:        {10 * 1024 * 1024} kB\n"
        f"MemAvailable:   {60 * 1024 * 1024} kB\n"
        f"Active(file):   {22 * 1024 * 1024} kB\n"
        f"Inactive(file): {16 * 1024 * 1024} kB\n"
        f"SReclaimable:   {2 * 1024 * 1024} kB\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "_PROC_MEMINFO_PATH", mi)
    monkeypatch.delenv("FITQ_UMA_EXCLUDE_ACTIVE_FILE", raising=False)
    assert runner.meminfo_reclaimable_free_bytes() == 28 << 30  # 10 MemFree + 16 Inactive(file) + 2 SReclaimable

    tot = int(121.6 * (1 << 30))
    # UMA unified_safe_avail_bytes caps 60 GiB cudaMemGetInfo down to 28 GiB (MemFree + Inactive(file)),
    # then subtracts max(24 GiB, 20% total = 24.32 GiB) -> ~3.68 GiB instead of ~35.68 GiB.
    monkeypatch.setattr(expert_batch, "is_unified_cuda", lambda _d: True)
    safe_uma = expert_batch.unified_safe_avail_bytes(torch.device("cuda:0"), 60 << 30, tot)
    assert safe_uma == (28 << 30) - max(24 << 30, int(0.20 * tot))

    # Opt-out env restores raw cudaMemGetInfo behavior
    monkeypatch.setenv("FITQ_UMA_EXCLUDE_ACTIVE_FILE", "0")
    safe_optout = expert_batch.unified_safe_avail_bytes(torch.device("cuda:0"), 60 << 30, tot)
    assert safe_optout == (60 << 30) - max(24 << 30, int(0.20 * tot))
    monkeypatch.delenv("FITQ_UMA_EXCLUDE_ACTIVE_FILE", raising=False)

    # Discrete GPU is 100% untouched even when /proc/meminfo has low MemFree + Inactive(file)
    monkeypatch.setattr(expert_batch, "is_unified_cuda", lambda _d: False)
    assert expert_batch.unified_safe_avail_bytes(torch.device("cuda:0"), 60 << 30, 80 << 30) == 60 << 30

    # ChunkAheadPrefetcher.can_fit on UMA refuses prefetch when MemFree + Inactive(file) = 28 GiB < 32 GiB floor,
    # even though cudaMemGetInfo reports 60 GiB.
    monkeypatch.setattr(compat, "is_unified_memory_device", lambda _d: True)
    monkeypatch.setenv("FITQ_CHUNK_PREFETCH", "1")
    monkeypatch.setattr(expert_post_fast, "_cuda_avail_bytes", lambda _d: 60 << 30)
    pf_uma = expert_post_fast.ChunkAheadPrefetcher("cuda:0", enabled=True)
    try:
        assert pf_uma.can_fit(4 << 30) is False
    finally:
        pf_uma.close()

    # Discrete GPU ChunkAheadPrefetcher.can_fit ignores /proc/meminfo completely
    monkeypatch.setattr(compat, "is_unified_memory_device", lambda _d: False)
    pf_disc = expert_post_fast.ChunkAheadPrefetcher("cuda:0", enabled=True)
    try:
        assert pf_disc.can_fit(10 << 30) is True
    finally:
        pf_disc.close()
