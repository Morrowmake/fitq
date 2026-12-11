# SPDX-License-Identifier: Apache-2.0
"""Tests for multi-GPU PLE & offloaded-MoE host RAM budgeting in auto_sensitivity."""
from __future__ import annotations

import contextlib
import torch

from fitq.budget import auto_sensitivity, probe_math
from fitq.convert.runner import ple_ctx


def test_default_ple_cache_bytes_scales_on_64gb_and_honors_env(monkeypatch):
    monkeypatch.delenv("PLE_CACHE_BYTES", raising=False)
    # 60 GiB dual-GPU workstation -> ~1.25-1.5 GiB per shard (far below hardcoded 8 GiB x 2 = 16 GiB)
    cap_60g_2 = auto_sensitivity._default_ple_cache_bytes(50 << 30, 2)
    assert cap_60g_2 is not None
    assert (512 << 20) <= cap_60g_2 <= (2 << 30)

    # High-RAM 512 GiB 2-GPU server keeps the full 8 GiB PLE cache
    cap_512g_2 = auto_sensitivity._default_ple_cache_bytes(480 << 30, 2)
    assert cap_512g_2 == (8 << 30)

    # Tight 8 GiB box floors cleanly at 512 MiB
    cap_8g_2 = auto_sensitivity._default_ple_cache_bytes(8 << 30, 2)
    assert cap_8g_2 == (512 << 20)

    # Explicit PLE_CACHE_BYTES env override returns None so user setting wins
    monkeypatch.setenv("PLE_CACHE_BYTES", str(2 << 30))
    assert auto_sensitivity._default_ple_cache_bytes(50 << 30, 2) is None


def test_stream_ram_cap_accounts_for_ple_and_offload_experts_without_swap():
    avail_50g = 50 << 30
    base_cap = auto_sensitivity._default_stream_ram_cap_bytes(avail_50g, 2)
    ple_plus_moe_cap = auto_sensitivity._default_stream_ram_cap_bytes(
        avail_50g, 2, extra_per_shard_bytes=(1300 << 20) + (3 << 30),
    )
    # Accounting for PLE + offloaded MoE experts MUST strictly reduce per-shard stream cap on 60 GiB dual-GPU
    assert ple_plus_moe_cap < base_cap
    # Resulting auto wave size for 1 GiB 4-stream carry tensors stays bounded (<= 6 instead of 11)
    w_auto = probe_math.resolve_stream_wave_size(
        "auto",
        stream_ram_cap_bytes=ple_plus_moe_cap * 2,
        slot_bytes=1 << 30,
        est_live_slots_per_stream=1,
        total_streams=64,
        has_history=False,
        num_shards=2,
    )
    assert 2 <= w_auto <= 7

    # High-RAM 450 GiB 4-GPU server still gets ample per-shard stream cap (>= 30 GiB)
    big_cap = auto_sensitivity._default_stream_ram_cap_bytes(
        450 << 30, 4, extra_per_shard_bytes=(8 << 30) + (3 << 30),
    )
    assert big_cap >= (30 << 30)


def test_ple_ctx_forwards_max_bytes_when_supported():
    seen = []

    class _ArchWithMax:
        @contextlib.contextmanager
        def ple_cache(self, layers, *ids_list, max_bytes=None):
            seen.append((list(layers), max_bytes))
            yield

    class _ArchLegacy:
        @contextlib.contextmanager
        def ple_cache(self, layers, *ids_list):
            seen.append((list(layers), "legacy"))
            yield

    ids = torch.zeros((2, 4), dtype=torch.long)
    with ple_ctx(_ArchWithMax(), [0, 1], ids, max_bytes=1234):
        pass
    with ple_ctx(_ArchLegacy(), [2], ids, max_bytes=1234):
        pass
    assert seen == [([0, 1], 1234), ([2], "legacy")]
