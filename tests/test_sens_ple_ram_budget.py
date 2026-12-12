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


def test_free_mem_collects_bound_method_cycles_even_when_vram_has_headroom(monkeypatch):
    """Regression test: bound-method patches (e.g. attn.forward / ex.forward) create reference
    cycles that keep CPU-offloaded expert layers alive if _free_mem skips gc.collect() when
    free VRAM >= 25%."""
    import gc
    import weakref
    import torch.nn as nn
    from fitq.convert import runner

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (16 << 30, 32 << 30))
    monkeypatch.setattr(runner, "free_vram_bytes", lambda _dev=None: 16 << 30)
    empty_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))

    class _CyclicLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4, 4))

    def _patched_fwd(self, x):
        return x

    gc.disable()
    try:
        m = _CyclicLayer()
        m.forward = _patched_fwd.__get__(m)  # reference cycle: m -> bound method -> m
        ref = weakref.ref(m)
        del m
        assert ref() is not None  # CPython refcount alone cannot free the cycle!
        auto_sensitivity._free_mem(torch.device("cuda"))
        assert ref() is None  # _free_mem MUST collect the cycle even with 50% VRAM free
        assert empty_calls == []  # while still skipping unnecessary torch.cuda.empty_cache()

        # Same guarantee for runner.free_cuda_mem(dev, min_free_gib=8.0)
        m2 = _CyclicLayer()
        m2.forward = _patched_fwd.__get__(m2)
        ref2 = weakref.ref(m2)
        del m2
        assert ref2() is not None
        runner.free_cuda_mem(torch.device("cuda"), min_free_gib=8.0)
        assert ref2() is None
        assert empty_calls == []
    finally:
        gc.enable()


def test_readonly_clean_store_uses_readonly_mmap_and_bounded_lru(tmp_path):
    """_ReadOnlyCleanStore must open read-only shared mmap views (zero COW on H2D) and bound
    cached views so 40-layer checkpoints never accumulate 40+ GiB of open mappings per shard."""
    import json
    sig = {"schedule": [[i, 0] for i in range(6)]}
    entries = {}
    tensors = {}
    for i in range(7):
        t = torch.arange(i * 16, (i + 1) * 16, dtype=torch.bfloat16).reshape(4, 4)
        fp = tmp_path / f"h{i:03d}.bin"
        fp.write_bytes(t.contiguous().view(torch.uint8).numpy().tobytes())
        entries[str(i)] = {"file": fp.name, "shape": [4, 4], "dtype": "torch.bfloat16", "nbytes": 32, "row_bytes": 8}
        tensors[i] = t
    fn_t = torch.ones((4, 4), dtype=torch.bfloat16)
    fn_p = tmp_path / "h_final_norm.bin"
    fn_p.write_bytes(fn_t.contiguous().view(torch.uint8).numpy().tobytes())
    meta = {
        "signature": sig,
        "entries": entries,
        "final_norm": {"file": fn_p.name, "shape": [4, 4], "dtype": "torch.bfloat16", "nbytes": 32, "row_bytes": 8},
    }
    (tmp_path / "clean_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    store = probe_math._ReadOnlyCleanStore(tmp_path, sig)
    for i in range(7):
        got = store.get_full(i)
        assert torch.equal(got, tensors[i])
        assert len(store._views) <= store._max_views
    assert torch.equal(store.get_final_norm(), fn_t)
    assert len(store._views) <= store._max_views
    store.close()
    assert len(store._views) == 0


def test_rotated_standin_wr_contiguous_before_std(monkeypatch) -> None:
    """Output-rotated Wr must be contiguous along the reduction dim before Wr.std(dim=-1)."""
    orig_std = torch.Tensor.std
    seen_contig: list[bool] = []

    def _spy_std(self, *args, **kwargs):
        seen_contig.append(bool(self.is_contiguous()))
        return orig_std(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "std", _spy_std)
    w3 = torch.randn(4, 32, 64, dtype=torch.float32)
    res3 = probe_math._rotated_standin_3d_multi(w3, [(6.0, 2.88), (31.0, 3.85)], seed=7, rot_out=True, expert_batch=2)
    assert len(res3) == 2
    assert seen_contig and all(seen_contig)

    seen_contig.clear()
    w2 = torch.randn(32, 64, dtype=torch.float32)
    res2 = probe_math._rotated_standin_2d_multi(w2, [(6.0, 2.88), (31.0, 3.85)], seed=7, rot_out=True)
    assert len(res2) == 2
    assert seen_contig and all(seen_contig)


def test_stream_ram_cap_subtracts_shm_clean_cache_and_bounds_wave_size(tmp_path, monkeypatch) -> None:
    """/dev/shm clean_cache shares cgroup memory (anon + shmem) and must be subtracted before wave sizing."""
    cgroup_cap = 198 << 30
    shm_cache = 52 << 30
    extra = 3 << 30

    cap_no_shm = probe_math._default_stream_ram_cap_bytes(cgroup_cap, 4, extra_per_shard_bytes=extra)
    cap_with_shm = probe_math._default_stream_ram_cap_bytes(
        cgroup_cap, 4, extra_per_shard_bytes=extra, shm_cache_bytes=shm_cache,
    )
    assert cap_with_shm < cap_no_shm
    # Total aggregate stream budget + /dev/shm cache + 4*extra + base headroom must fit inside cgroup_cap!
    assert (4 * cap_with_shm + shm_cache + 4 * extra) < cgroup_cap
    # Under single-doc scaled slot size (~1.27 GiB), wave size shrinks cleanly to prevent cgroup OOM
    slot_b = int(1.27 * (1 << 30))
    w_no_shm = probe_math.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=cap_no_shm * 4, slot_bytes=slot_b,
        est_live_slots_per_stream=1, total_streams=48, has_history=False, num_shards=4,
    )
    w_with_shm = probe_math.resolve_stream_wave_size(
        "auto", stream_ram_cap_bytes=cap_with_shm * 4, slot_bytes=slot_b,
        est_live_slots_per_stream=1, total_streams=48, has_history=False, num_shards=4,
    )
    assert w_with_shm < w_no_shm
    assert (4 * w_with_shm * slot_b + shm_cache) < int(cgroup_cap * 0.85)

    # _shm_dir_bytes returns 0 on non-tmpfs paths, exact sum on populated tmpfs, and fallback when empty
    (tmp_path / "h000.bin").write_bytes(b"\x00" * 4096)
    (tmp_path / "h001.bin").write_bytes(b"\x00" * 2048)
    monkeypatch.setattr(probe_math, "_is_tmpfs_path", lambda _p: False)
    assert probe_math._shm_dir_bytes(tmp_path, fallback_bytes=99999) == 0
    monkeypatch.setattr(probe_math, "_is_tmpfs_path", lambda _p: True)
    assert probe_math._shm_dir_bytes(tmp_path, fallback_bytes=99999) == 6144
    empty_dir = tmp_path / "empty_shm"
    empty_dir.mkdir()
    assert probe_math._shm_dir_bytes(empty_dir, fallback_bytes=99999) == 99999




