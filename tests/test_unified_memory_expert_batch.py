# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for unified-memory (UMA) expert batch caps, safety reserve, and chunk prefetch guards."""
from __future__ import annotations

import torch

from fitq.convert import expert_batch, expert_post_fast, layer, runner
from fitq.convert.runtime import compat


def test_unified_memory_reserves_headroom_and_caps_expert_batches(monkeypatch):
    tot = int(121.6 * (1 << 30))
    free = int(110.0 * (1 << 30))
    monkeypatch.setattr(expert_batch, "is_unified_cuda", lambda _d: True)
    monkeypatch.setattr(runner, "meminfo_reclaimable_free_bytes", lambda **_kw: free)
    monkeypatch.setattr(layer, "_cuda_avail_vram_bytes", lambda _d: free)
    monkeypatch.setattr(layer, "_cap_mem_get_info", lambda _d: (free, tot))
    monkeypatch.delenv("FITQ_MAX_EXPERT_BATCH", raising=False)

    # Safety reserve subtracts max(24 GiB, 20% total) on UMA devices
    safe = expert_batch.unified_safe_avail_bytes(torch.device("cuda:0"), free, tot)
    assert safe == free - max(24 << 30, int(0.20 * tot))

    # Default UMA cap is <= 24 experts/batch across one-sided, two-sided, and shared-down paths
    b_one = layer._max_onesided_expert_batch(2304, 5120, "cuda:0")
    b_two = layer._max_twosided_expert_batch(2304, 5120, "cuda:0", 16)
    b_dn = layer._max_shared_down_expert_batch(2304, 5120, "cuda:0")
    assert 1 <= b_one <= 24
    assert 1 <= b_two <= 24
    assert 1 <= b_dn <= 24

    # Tight UMA free RAM below the reserve clamps cleanly to 1 (no negative budgets)
    monkeypatch.setattr(layer, "_cuda_avail_vram_bytes", lambda _d: 16 << 30)
    assert layer._max_onesided_expert_batch(2304, 5120, "cuda:0") == 1
    assert layer._max_shared_down_expert_batch(2304, 5120, "cuda:0") == 1

    # Explicit FITQ_MAX_EXPERT_BATCH override is honored (both smaller and larger than default 24)
    monkeypatch.setattr(layer, "_cuda_avail_vram_bytes", lambda _d: free)
    monkeypatch.setenv("FITQ_MAX_EXPERT_BATCH", "8")
    assert layer._max_onesided_expert_batch(2304, 5120, "cuda:0") == 8
    assert layer._max_twosided_expert_batch(2304, 5120, "cuda:0", 16) == 8
    assert layer._max_shared_down_expert_batch(2304, 5120, "cuda:0") == 8

    monkeypatch.setenv("FITQ_MAX_EXPERT_BATCH", "32")
    assert layer._max_onesided_expert_batch(2304, 5120, "cuda:0") <= 32
    assert layer._max_shared_down_expert_batch(2304, 5120, "cuda:0") == 32


def test_discrete_cuda_preserves_full_unreserved_budget(monkeypatch):
    tot = int(80.0 * (1 << 30))
    free = int(76.0 * (1 << 30))
    monkeypatch.setattr(expert_batch, "is_unified_cuda", lambda _d: False)
    monkeypatch.setattr(layer, "_cuda_avail_vram_bytes", lambda _d: free)
    monkeypatch.setattr(layer, "_cap_mem_get_info", lambda _d: (free, tot))
    monkeypatch.delenv("FITQ_MAX_EXPERT_BATCH", raising=False)

    assert expert_batch.unified_safe_avail_bytes(torch.device("cuda:0"), free, tot) == free
    assert layer._max_shared_down_expert_batch(2304, 5120, "cuda:0") > 24


def test_chunk_ahead_prefetcher_defaults_off_on_unified_memory(monkeypatch):
    monkeypatch.setattr(compat, "is_unified_memory_device", lambda _d: True)
    monkeypatch.delenv("FITQ_CHUNK_PREFETCH", raising=False)
    pf = expert_post_fast.ChunkAheadPrefetcher("cuda:0", enabled=True)
    assert pf.enabled is False
    pf.close()

    # Explicit opt-out always disables prefetch even on CPU/discrete devices
    monkeypatch.setattr(compat, "is_unified_memory_device", lambda _d: False)
    monkeypatch.setenv("FITQ_CHUNK_PREFETCH", "0")
    pf_off = expert_post_fast.ChunkAheadPrefetcher("cpu", enabled=True)
    assert pf_off.enabled is False
    pf_off.close()

    # Explicit opt-in overrides UMA default on non-CUDA or CUDA devices
    monkeypatch.setattr(compat, "is_unified_memory_device", lambda _d: True)
    monkeypatch.setenv("FITQ_CHUNK_PREFETCH", "1")
    pf_on = expert_post_fast.ChunkAheadPrefetcher("cpu", enabled=True)
    assert pf_on.enabled is True
    pf_on.close()

    # On UMA CUDA, explicit FITQ_CHUNK_PREFETCH=1 still enforces a 32 GiB free floor and 24 GiB OS reserve
    pf_uma = expert_post_fast.ChunkAheadPrefetcher("cuda:0", enabled=True)
    assert pf_uma.enabled is True
    monkeypatch.setattr(runner, "meminfo_reclaimable_free_bytes", lambda **_kw: 60 << 30)
    monkeypatch.setattr(expert_post_fast, "_cuda_avail_bytes", lambda _d: 60 << 30)
    assert pf_uma.can_fit(10 << 30) is True
    assert pf_uma.can_fit(20 << 30) is False  # exceeds 0.45 * (60 - 24) = 16.2 GiB
    monkeypatch.setattr(expert_post_fast, "_cuda_avail_bytes", lambda _d: 28 << 30)
    assert pf_uma.can_fit(4 << 30) is False  # below 32 GiB free floor
    pf_uma.close()
