# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit, bit-exact parity, unified-memory cap, and fault tests for hoisted PLE/Engram caching in fisher_sens."""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fitq.budget.sens_fast import choose_fisher_ple_hoist
from fitq.convert.families._common import HostTableCache


class _FakeQwen4Arch:
    def __init__(self, *, ple_layers=(1,), ngram_size=3, heads_per_ngram=8, dim=128):
        self.ple_layers = list(ple_layers)
        self.tc = SimpleNamespace(ngram_size=ngram_size, heads_per_ngram=heads_per_ngram, ngram_head_dim=dim)

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes=None):
        yield


class _FakeEngramArch:
    def __init__(self, *, layer_ids=(1, 15), n_cols=16, head_dim=128):
        self.engram_layout = SimpleNamespace(layer_ids=tuple(layer_ids), n_cols=n_cols, head_dim=head_dim)

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes=None):
        yield


def test_choose_fisher_ple_hoist_non_ple_returns_none():
    arch = SimpleNamespace()
    mode, budget = choose_fisher_ple_hoist(
        arch, [0, 1, 2], n_rem_rows=128, seq_len=2048, elem_b=2, dev=torch.device("cpu"),
    )
    assert mode == "none" and budget is None

    # PLE arch whose PLE layers are not in sched_layers also returns none.
    q4 = _FakeQwen4Arch(ple_layers=(5,))
    mode2, budget2 = choose_fisher_ple_hoist(
        q4, [0, 1, 2], n_rem_rows=128, seq_len=2048, elem_b=2, dev=torch.device("cpu"),
    )
    assert mode2 == "none" and budget2 is None


def test_choose_fisher_ple_hoist_shard_vs_chunk_and_gb10_unified():
    q4 = _FakeQwen4Arch(ple_layers=(1,), ngram_size=3, heads_per_ngram=8, dim=128)
    # 128 rows * 2048 tok * 16 heads * 256 B = 1.0 GiB upper bound -> fits easily in 256 GiB / 2 shards discrete host
    mode, budget = choose_fisher_ple_hoist(
        q4, list(range(40)), n_rem_rows=128, seq_len=2048, elem_b=2,
        dev=torch.device("cpu"), sh_num=2, avail_host_ram_bytes=256 << 30, unified_override=False,
    )
    assert mode == "shard"
    assert budget == (8 << 30)

    # GB10 unified memory (128 GiB total, 1 shard): capped at <= 4 GiB & <= 10% host RAM -> 1.0 GiB still fits shard!
    mode_u, budget_u = choose_fisher_ple_hoist(
        q4, list(range(40)), n_rem_rows=128, seq_len=2048, elem_b=2,
        dev=torch.device("cpu"), sh_num=1, avail_host_ram_bytes=120 << 30, unified_override=True,
    )
    assert mode_u == "shard"
    assert budget_u == (4 << 30)

    # Tight unified memory (16 GiB avail across 2 shards -> budget = 800 MiB < 1.0 GiB) -> safely falls back to chunk!
    mode_tight, budget_tight = choose_fisher_ple_hoist(
        q4, list(range(40)), n_rem_rows=128, seq_len=2048, elem_b=2,
        dev=torch.device("cpu"), sh_num=2, avail_host_ram_bytes=16 << 30, unified_override=True,
    )
    assert mode_tight == "chunk"
    assert budget_tight == ((8 << 30) // 10)

    # Multi-layer Engram (2 layers -> 2.0 GiB upper bound) fits in 64 GiB discrete, falls back to chunk on 16 GiB
    engram = _FakeEngramArch(layer_ids=(1, 15), n_cols=16, head_dim=128)
    m_e1, _ = choose_fisher_ple_hoist(
        engram, list(range(32)), n_rem_rows=128, seq_len=2048, elem_b=2,
        dev=torch.device("cpu"), sh_num=2, avail_host_ram_bytes=128 << 30, unified_override=False,
    )
    assert m_e1 == "shard"
    m_e2, _ = choose_fisher_ple_hoist(
        engram, list(range(32)), n_rem_rows=128, seq_len=2048, elem_b=2,
        dev=torch.device("cpu"), sh_num=2, avail_host_ram_bytes=16 << 30, unified_override=False,
    )
    assert m_e2 == "chunk"


def test_choose_fisher_ple_hoist_env_override(monkeypatch):
    q4 = _FakeQwen4Arch()
    monkeypatch.setenv("FITQ_FISHER_PLE_HOIST", "off")
    mode, _ = choose_fisher_ple_hoist(
        q4, [0, 1], n_rem_rows=16, seq_len=256, elem_b=2, dev=torch.device("cpu"),
    )
    assert mode == "off"
    monkeypatch.setenv("FITQ_FISHER_PLE_HOIST", "chunk")
    mode2, _ = choose_fisher_ple_hoist(
        q4, [0, 1], n_rem_rows=16, seq_len=256, elem_b=2, dev=torch.device("cpu"),
    )
    assert mode2 == "chunk"


def test_shard_hoisted_host_table_cache_bit_exact_parity_with_chunk_and_prefix():
    """Hoisted shard-level HostTableCache produces 0-bit identical lookups vs per-chunk ragged prefixes."""
    rng = np.random.default_rng(42)
    table = torch.from_numpy(rng.standard_normal((1024, 16)).astype(np.float32)).to(torch.bfloat16)
    shard_rows = rng.integers(0, 1024, size=(8, 64), dtype=np.int64)

    fetch_calls = []

    def _fetch(uniq: np.ndarray) -> torch.Tensor:
        fetch_calls.append(int(uniq.size))
        return table.index_select(0, torch.from_numpy(uniq))

    shard_cache = HostTableCache.build(shard_rows, _fetch, max_bytes=None, row_bytes=32)
    assert len(fetch_calls) == 1

    # Compare against 4 chunks x 2 passes (fwd + bwd) with ragged prefixes Si <= 64
    chunk_fetches = 0
    for c0, Si in ((0, 40), (2, 64), (4, 32), (6, 55)):
        sub = shard_rows[c0 : c0 + 2, :Si]
        c_cache = HostTableCache.build(sub, _fetch, max_bytes=None, row_bytes=32)
        chunk_fetches += 1
        out_shard = shard_cache.lookup(sub, fetch_miss=None)
        out_chunk = c_cache.lookup(sub, fetch_miss=None)
        assert torch.equal(out_shard, out_chunk)
    assert chunk_fetches == 4


def test_qwen4_ple_cache_divides_budget_across_multiple_layers():
    """Qwen4ExpArch.ple_cache splits max_bytes across multiple PLE layers instead of giving each the full budget."""
    from fitq.convert.families.qwen4x import Qwen4ExpArch

    seen_budgets: list[int | None] = []

    class _StubNG:
        def __init__(self):
            self._cache = None

        def preload(self, *_ids, max_bytes=None):
            seen_budgets.append(max_bytes)
            self._cache = "loaded"
            return 1

    arch = object.__new__(Qwen4ExpArch)
    arch.ple_layers = [1, 5, 9]
    ngs = {l: _StubNG() for l in arch.ple_layers}
    arch.ngram = lambda l: ngs[l]  # type: ignore[method-assign]

    with arch.ple_cache([1, 5, 9], torch.zeros((2, 4), dtype=torch.long), max_bytes=3000):
        assert all(ngs[l]._cache == "loaded" for l in arch.ple_layers)
    assert seen_budgets == [1000, 1000, 1000]
    assert all(ngs[l]._cache is None for l in arch.ple_layers)
