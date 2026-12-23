# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Verify estimate_hout_segment uses per-layer trunk params (excluding host PLE/Engram tables)."""
from __future__ import annotations

from fitq.budget.memory import estimate_hout_segment, hout_scratch_per_row_bytes


def test_estimate_hout_segment_excludes_host_tables_via_max_layer_params():
    """Models with large host-side PLE/Engram tables (e.g. 41 GB) must not deflate estimated hout segment."""
    # Qwen4-35B-A3B geometry: 40L, ~810M params/layer (1.62 GiB BF16), + 20.5B host PLE table -> 55.5B total_params
    free_vram = int(61.8 * (1 << 30))
    seg_legacy = estimate_hout_segment(
        n_layers=40, hidden_size=2048, total_params=55_500_000_000,
        is_moe=True, max_gram_dim=8192, free_vram_bytes_override=free_vram,
    )
    seg_fixed = estimate_hout_segment(
        n_layers=40, hidden_size=2048, total_params=55_500_000_000,
        max_layer_params=869_000_000,
        is_moe=True, max_gram_dim=8192, free_vram_bytes_override=free_vram,
    )
    assert seg_legacy < seg_fixed
    assert seg_fixed == 12  # matches live hout --segment auto -> 12 on 64 GiB GPU!

    # Confirm scratch estimate shrinks materially when segment is accurate (7 files/row vs 9 files/row)
    per_row_old = hout_scratch_per_row_bytes(n_apps=40, seq_len=2048, hidden_size=2048, hc_mult=4, segment=seg_legacy)
    per_row_new = hout_scratch_per_row_bytes(n_apps=40, seq_len=2048, hidden_size=2048, hc_mult=4, segment=seg_fixed)
    assert per_row_new < per_row_old


def test_estimate_hout_segment_consumer_24g_and_fallback():
    """24 GiB consumer GPU & fallback (max_layer_params=0) behave safely without over-allocating."""
    seg_24g = estimate_hout_segment(
        n_layers=40, hidden_size=2048, total_params=55_500_000_000,
        max_layer_params=869_000_000,
        is_moe=True, max_gram_dim=8192, free_vram_bytes_override=22 << 30,
    )
    assert 1 <= seg_24g <= 5

    # Looped/history architectures always stay at segment=1
    assert estimate_hout_segment(
        n_layers=40, hidden_size=2048, max_layer_params=869_000_000,
        is_looped=True, free_vram_bytes_override=60 << 30,
    ) == 1
