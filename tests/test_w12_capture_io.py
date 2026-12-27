# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU unit tests and planted-fault RED controls for Wave 1 + Wave 2 capture & stream I/O optimizations."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from fitq.convert import capture as cap_mod
from fitq.convert import expert_tap_fast as et
from fitq.convert import hout_hin_cache as hin_mod
from fitq.convert.runtime import capshard as cs
from fitq.convert.runtime import streamio as sio


class _SyntheticMoE(nn.Module):
    def __init__(self, E: int = 8, D: int = 32, I: int = 16, seed: int = 101, gated: bool = True):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self._experts_gated = gated
        i2 = 2 * I if gated else I
        self.gate_up_proj = nn.Parameter(torch.randn((E, i2, D), generator=g) * 0.12, requires_grad=False)
        self.down_proj = nn.Parameter(torch.randn((E, D, I), generator=g) * 0.12, requires_grad=False)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return hidden_states


def _make_dispatch(ex: _SyntheticMoE, hs: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor):
    E = int(ex.gate_up_proj.shape[0])
    K = int(idx.shape[1])
    flat = idx.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    counts_t = torch.bincount(flat, minlength=E)[:E]
    offs = torch.cumsum(counts_t, 0)
    tok = torch.div(order, K, rounding_mode="floor")
    w_ord = wts.reshape(-1)[order]
    x_r = hs[tok]
    h_parts = []
    s0 = 0
    for e, c in enumerate(counts_t.tolist()):
        if c > 0:
            h_parts.append(cap_mod.down_input(ex, x_r[s0 : s0 + c], e))
            s0 += c
    I = int(ex.down_proj.shape[2])
    h_r = torch.cat(h_parts, dim=0) if h_parts else torch.empty((0, I), dtype=hs.dtype)
    return hs, x_r, h_r, tok, w_ord, counts_t, offs


# ---------------------------------------------------------------------------------------------------- 1. Sparse pool_gram
def test_sparse_pool_gram_exact_parity_size_and_planted_fault(tmp_path: Path, monkeypatch):
    """Sparse pool_gram stores only cold experts (R/Rd only), matches dense 0-bit, and fails closed on missing cold expert."""
    monkeypatch.setattr(et, "_choose_etap_storage_dir", lambda d, _n, _t: (d, False))
    E, D, I, stop_at = 8, 24, 12, 20
    ex = _SyntheticMoE(E=E, D=D, I=I, seed=7)
    g = torch.Generator(device="cpu").manual_seed(13)

    # Experts 0..5 are hot (>=20 in base); experts 6,7 are cold (<20 in base).
    base_probs = torch.tensor([0.20, 0.18, 0.17, 0.16, 0.14, 0.12, 0.015, 0.015])
    pool_probs = torch.tensor([0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.05, 0.05])

    def _gen_call(probs, T=80):
        hs = torch.randn((T, D), generator=g)
        idx = torch.multinomial(probs, T * 2, replacement=True, generator=g).view(T, 2)
        wts = torch.rand((T, 2), generator=g) + 0.1
        return hs, idx, wts

    base_calls = [_gen_call(base_probs, T=120) for _ in range(2)]
    pool_calls = [_gen_call(pool_probs, T=40) for _ in range(2)]

    # Build dense and sparse pool_gram from identical OnlineExpertTap states across 2 slices.
    plan = cs.make_plan(0, 0, 2, 1, 2, 2, True, True, True, stop_at, "sparse-sig")
    parts_dense, parts_sparse = [], []
    dense_pool_bytes, sparse_pool_bytes = 0, 0

    # Precompute base_counts across both slices so lb is known.
    cap_d = tmp_path / "cap_dense"
    cap_s = tmp_path / "cap_sparse"
    sdir_d = tmp_path / "sh_dense"
    sdir_s = tmp_path / "sh_sparse"
    for p in (cap_d, cap_s, sdir_d, sdir_s):
        p.mkdir(parents=True)

    base_taps, pool_taps = [], []
    base_pc, pool_pc = [], []
    for j in range(2):
        tb = et.OnlineExpertTap(ex, device="cpu")
        bn = tb.feed_from_dispatch(*_make_dispatch(ex, *base_calls[j]))
        base_taps.append(tb)
        base_pc.append(bn)
        cs.save_slice_counts(cs.base_counts_path(sdir_s, j), bn, plan=plan)

        tp = et.OnlineExpertTap(ex, device="cpu")
        pn = tp.feed_from_dispatch(*_make_dispatch(ex, *pool_calls[j]), topup_only=True)
        pool_taps.append(tp)
        pool_pc.append(pn)

    base_tot = base_pc[0] + base_pc[1]
    cold = [e for e in range(E) if int(base_tot[e]) < stop_at]
    assert len(cold) >= 1 and len(cold) < E, f"expected mix of hot and cold experts, got base_tot={base_tot.tolist()}"
    # Ensure no expert crosses stop_at before final call of either slice (single pool call per slice -> always foldable).
    for j in range(2):
        ddir = cap_d / f"s{j}"
        sdir = cap_s / f"s{j}"
        ddir.mkdir()
        sdir.mkdir()
        bg_d = base_taps[j].write_packed_bin(ddir / "base.bin", dtype=torch.float32)
        pg_d = pool_taps[j].write_packed_bin(ddir / "pool.bin", dtype=torch.float32)
        dense_pool_bytes += Path(pg_d["bin"]).stat().st_size

        bg_s = base_taps[j].write_packed_bin(sdir / "base.bin", dtype=torch.float32)
        cold_active = [e for e in cold if int(pool_pc[j][e]) > 0]
        pg_s = pool_taps[j].write_packed_sparse_bin(sdir / "pool_sparse.bin", cold_active, dtype=torch.float32)
        sparse_pool_bytes += Path(pg_s["bin"]).stat().st_size

        parts_dense.append(
            dict(
                plan=cs.plan_id(plan), slice=j,
                base_per_call=[base_pc[j]], base_ntok=[int(base_calls[j][0].shape[0])],
                pool_per_call=[pool_pc[j]], pool_ntok=[int(pool_calls[j][0].shape[0])], pool_calls=1,
                calls=dict(format=et.ONLINE_GRAM_FORMAT, dir=f"s{j}", base_gram=bg_d, pool_gram=pg_d,
                           replay=None, base_includes_pool=False, pool_shards=[None]),
            )
        )
        parts_sparse.append(
            dict(
                plan=cs.plan_id(plan), slice=j,
                base_per_call=[base_pc[j]], base_ntok=[int(base_calls[j][0].shape[0])],
                pool_per_call=[pool_pc[j]], pool_ntok=[int(pool_calls[j][0].shape[0])], pool_calls=1,
                calls=dict(format=et.ONLINE_GRAM_FORMAT, dir=f"s{j}", base_gram=bg_s, pool_gram=pg_s,
                           replay=None, base_includes_pool=False, pool_shards=[None]),
            )
        )

    assert sparse_pool_bytes < dense_pool_bytes // 3, f"expected >=3x sparse reduction, got {sparse_pool_bytes} vs {dense_pool_bytes}"

    routed_d = cs.merge_routing(parts_dense, E, stop_at)
    routed_s = cs.merge_routing(parts_sparse, E, stop_at)
    assert routed_d.keep == routed_s.keep
    m_dense = cs.merge_calls(parts_dense, routed_d.keep, cap_d, stop_at=stop_at)
    m_sparse = cs.merge_calls(parts_sparse, routed_s.keep, cap_s, stop_at=stop_at)

    res_d = m_dense.extract_subset(list(range(E)), "cpu")
    res_s = m_sparse.extract_subset(list(range(E)), "cpu")
    for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(res_d[k], res_s[k]), f"sparse pool_gram drifted on {k}"

    # Planted-fault RED control #1: missing an active needed cold expert from sparse_ids MUST raise AccumCorruptError.
    bad_dir = tmp_path / "bad_sparse"
    bad_dir.mkdir()
    bg_b = base_taps[0].write_packed_bin(bad_dir / "base.bin", dtype=torch.float32)
    active_cold0 = [e for e in cold if int(pool_pc[0][e]) > 0]
    assert active_cold0, "need at least one active cold expert for planted-fault test"
    pg_bad = pool_taps[0].write_packed_sparse_bin(bad_dir / "pool.bin", active_cold0[1:], dtype=torch.float32)
    bad_parts = [
        dict(
            plan=cs.plan_id(plan), slice=0,
            base_per_call=[base_tot], base_ntok=[240],
            pool_per_call=[pool_pc[0]], pool_ntok=[40], pool_calls=1,
            calls=dict(format=et.ONLINE_GRAM_FORMAT, dir=".", base_gram=bg_b, pool_gram=pg_bad,
                       replay=None, base_includes_pool=False, pool_shards=[None]),
        )
    ]
    with pytest.raises(cs.AccumCorruptError, match="missing active needed expert"):
        cs.merge_calls(bad_parts, [1], bad_dir, stop_at=stop_at)

    # Planted-fault RED control #2: sparse pool_gram without coverage mask (stop_at=None) MUST raise AccumCorruptError.
    with pytest.raises(cs.AccumCorruptError, match="without a coverage mask"):
        cs.merge_calls(bad_parts, [1], bad_dir, stop_at=None)


# ---------------------------------------------------------------------------------------------------- 2. Striped base_gram
def test_striped_inplace_base_gram_parallel_exact_and_dirty_red(tmp_path: Path, monkeypatch):
    """Parallel striped in-place base_gram reduction matches per-slice FP64 merge, cuts storage to 1x, and detects crashes."""
    monkeypatch.setattr(et, "_choose_etap_storage_dir", lambda d, _n, _t: (d, False))
    E, D, I, K_SLICES = 6, 24, 12, 4
    ex = _SyntheticMoE(E=E, D=D, I=I, seed=21)
    g = torch.Generator(device="cpu").manual_seed(31)

    taps = []
    counts = []
    for _ in range(K_SLICES):
        hs = torch.randn((32, D), generator=g)
        idx = torch.randint(0, E, (32, 2), generator=g)
        wts = torch.rand((32, 2), generator=g) + 0.1
        t = et.OnlineExpertTap(ex, device="cpu")
        n_c = t.feed_from_dispatch(*_make_dispatch(ex, hs, idx, wts))
        taps.append(t)
        counts.append(n_c)

    # Reference: per-slice FP64 write + legacy merge.
    ref_cap = tmp_path / "ref_cap"
    ref_cap.mkdir()
    plan = cs.make_plan(0, 0, K_SLICES, 1, K_SLICES, 0, True, True, True, None, "base-sig")
    ref_parts = []
    for j in range(K_SLICES):
        sd = ref_cap / f"s{j}"
        sd.mkdir()
        bg = taps[j].write_packed_bin(sd / "base.bin", dtype=torch.float64)
        ref_parts.append(
            dict(
                plan=cs.plan_id(plan), slice=j,
                base_per_call=[counts[j]], base_ntok=[32],
                pool_per_call=[], pool_ntok=[], pool_calls=0,
                calls=dict(format=et.ONLINE_GRAM_FORMAT, dir=f"s{j}", base_gram=bg, pool_gram=None,
                           replay=None, base_includes_pool=False, pool_shards=[]),
            )
        )
    ref_merged = cs.merge_calls(ref_parts, [0] * K_SLICES, ref_cap, stop_at=None)
    ref_res = ref_merged.extract_subset(list(range(E)), "cpu")

    # Striped in-place parallel reduction across K_SLICES threads.
    sh_d = tmp_path / "sh_dir"
    cs.open_plan(sh_d, plan)
    cap_d = tmp_path / "sh_cap"
    cap_d.mkdir()
    metas: list[dict | None] = [None] * K_SLICES
    errs: list[BaseException] = []

    def _worker(j: int) -> None:
        try:
            metas[j] = cs.reduce_online_base_gram(sh_d, plan, j, taps[j], spill_dir=cap_d / f"s{j}", n_stripes=5)
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(j,)) for j in range(K_SLICES)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errs, f"parallel striped base_gram worker error: {errs}"

    # All K slices share ONE single bin path (1x storage instead of Kx).
    bins = {m["bin"] for m in metas}
    assert len(bins) == 1
    assert all(m["shared_accum"] for m in metas)

    sh_parts = [
        dict(
            plan=cs.plan_id(plan), slice=j,
            base_per_call=[counts[j]], base_ntok=[32],
            pool_per_call=[], pool_ntok=[], pool_calls=0,
            calls=dict(format=et.ONLINE_GRAM_FORMAT, dir=f"s{j}", base_gram=metas[j], pool_gram=None,
                       replay=None, base_includes_pool=False, pool_shards=[]),
        )
        for j in range(K_SLICES)
    ]

    # Planted-fault RED control #1: dirty stripe marker MUST fail health check and merge loudly.
    bdir = Path(metas[0]["accum_dir"])
    dirty_p = bdir / "stripe_000.dirty"
    dirty_p.write_text("99999\n")
    assert not cs._accum_healthy_for_resume(sh_d, plan)
    with pytest.raises(cs.AccumCorruptError, match="dirty"):
        cs.merge_calls(sh_parts, [0] * K_SLICES, cap_d, stop_at=None)
    dirty_p.unlink()

    # Planted-fault RED control #2: incomplete slice set on a stripe MUST raise AccumCorruptError.
    sl0 = bdir / "stripe_000.slices.json"
    orig_sl0 = sl0.read_text()
    sl0.write_text(json.dumps([0, 1]))
    with pytest.raises(cs.AccumCorruptError, match="incomplete slice set"):
        cs.merge_calls(sh_parts, [0] * K_SLICES, cap_d, stop_at=None)
    sl0.write_text(orig_sl0)

    # Clean merge matches reference bitwise / within FP64 reassociation (<1e-6 in FP32).
    sh_merged = cs.merge_calls(sh_parts, [0] * K_SLICES, cap_d, stop_at=None)
    sh_res = sh_merged.extract_subset(list(range(E)), "cpu")
    for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        torch.testing.assert_close(sh_res[k], ref_res[k], atol=1e-6, rtol=1e-6)
    cs.cleanup_accum(sh_d)


# ---------------------------------------------------------------------------------------------------- 3. Compact pool spills & base_counts sync
@pytest.mark.parametrize("weighted", [False, True])
def test_compact_pool_spills_write_time_and_planted_fault(tmp_path: Path, weighted: bool):
    """Write-time compact pool spills shrink shard size, match uncompacted 0-bit in CompactTail & legacy iter, and fail closed on missing row."""
    E, D, I, stop_at = 6, 32, 16, 10
    ex = _SyntheticMoE(E=E, D=D, I=I, seed=41)
    g = torch.Generator(device="cpu").manual_seed(42)

    # Experts 0..4 are saturated (>=10); only expert 5 is cold (count=6 < 10).
    start_counts = torch.tensor([20, 20, 20, 20, 20, 6], dtype=torch.long)

    # Build 2 pool calls where only ~10% of rows route to cold expert 5.
    calls_raw = []
    for _ in range(2):
        T = 100
        hs = torch.randn((T, D), generator=g)
        idx = torch.randint(0, 5, (T, 2), generator=g, dtype=torch.int32)
        idx[:8, 0] = 5  # only 8/100 tokens touch cold expert 5
        wts = torch.rand((T, 2), generator=g) + 0.1
        pw = (torch.rand((T,), generator=g) + 0.5) if weighted else None
        calls_raw.append((hs, idx, wts, pw))

    raw_dir = tmp_path / "raw"
    cmp_dir = tmp_path / "cmp"
    raw_dir.mkdir()
    cmp_dir.mkdir()
    sp_raw = cap_mod.SpilledCalls(raw_dir)
    sp_cmp = cap_mod.SpilledCalls(cmp_dir)

    for hs, idx, wts, pw in calls_raw:
        sp_raw.append((hs, idx, wts) if pw is None else (hs, idx, wts, pw), behind=False)
        elig = start_counts < stop_at
        used = elig[idx.long()].any(dim=1)
        sp_cmp.append_compact(hs[used], idx, wts, pw, used, behind=False)

    raw_bytes = sum(s["bytes"] for s in sp_raw.shards)
    cmp_bytes = sum(s["bytes"] for s in sp_cmp.shards)
    assert cmp_bytes < raw_bytes * 0.5, f"expected >2x compact pool spill shrinkage, got {cmp_bytes} vs {raw_bytes}"

    # Verify CompactTail (zero expansion!) and legacy SpilledCalls.__iter__ both give 0-bit exact ExpertTap results.
    src_raw = SimpleNamespace(n=start_counts.clone(), topup_quota=stop_at, tail_calls=sp_raw)
    src_cmp = SimpleNamespace(n=start_counts.clone(), topup_quota=stop_at, tail_calls=sp_cmp)

    def _run_tap(stream, use_tail_rows: bool):
        tap = cap_mod.ExpertTap(ex, list(range(E)), device="cpu")
        tap.app_n.copy_(start_counts)
        for ci, item in enumerate(stream):
            if use_tail_rows:
                x, idx, w, pw, mapping = item
                tap.feed(x, idx.long(), w, pw, call_idx=ci, topup_quota=stop_at, tail_rows=mapping)
            else:
                x, idx, w, *rest = item
                tap.feed(x, idx.long(), w, rest[0] if rest else None, call_idx=ci, topup_quota=stop_at)
        return tap.result()

    r_raw = _run_tap(cap_mod.CompactTail(src_raw), True)
    r_cmp = _run_tap(cap_mod.CompactTail(src_cmp), True)
    r_leg = _run_tap(sp_cmp, False)
    for k in ("R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(r_raw[k].view(torch.uint8), r_cmp[k].view(torch.uint8)), f"CompactTail mismatch on {k}"
        assert torch.equal(r_raw[k].view(torch.uint8), r_leg[k].view(torch.uint8)), f"legacy iter mismatch on {k}"

    # Planted-fault RED control: drop an eligible row from write_used -> CompactTail MUST fail loudly.
    bad_dir = tmp_path / "bad_cmp"
    bad_dir.mkdir()
    sp_bad = cap_mod.SpilledCalls(bad_dir)
    hs0, idx0, wts0, pw0 = calls_raw[0]
    bad_used = torch.zeros(hs0.shape[0], dtype=torch.bool)
    bad_used[:3] = True  # misses rows 3..7 that route to cold expert 5!
    sp_bad.append_compact(hs0[bad_used], idx0, wts0, pw0, bad_used, behind=False)
    with pytest.raises(RuntimeError, match="missing required eligible row"):
        list(cap_mod.CompactTail(SimpleNamespace(n=start_counts.clone(), topup_quota=stop_at, tail_calls=sp_bad)))


def test_base_counts_sync_waits_for_live_sibling_and_skips_unclaimed(tmp_path: Path, monkeypatch):
    """cross_slice_pool_met waits for live busy siblings without 2s premature timeout, and returns immediately when no sibling is busy."""
    from fitq.convert.runtime import workers

    d = tmp_path / "L000"
    d.mkdir()
    b0 = torch.tensor([6, 6, 6, 6], dtype=torch.long)
    b1 = torch.tensor([6, 6, 6, 6], dtype=torch.long)
    cs.save_slice_counts(cs.base_counts_path(d, 0), b0)

    # 1. No sibling claim file -> returns immediately (< 0.1s), never wastes 2s!
    t0 = time.monotonic()
    met_no_claim = cs.cross_slice_pool_met(d, 2, 0, b0, torch.zeros(4, dtype=torch.long), 10, cache={})
    assert not met_no_claim
    assert (time.monotonic() - t0) < 0.25

    # 2. Live busy sibling publishes base_counts after 0.18s -> slice 0 waits and immediately sees stop_at met!
    claim1 = d / "s001.claim"
    claim1.write_text(json.dumps({"host": "localhost", "pid": os.getpid()}))
    monkeypatch.setattr(workers, "claim_owner", lambda p: "busy" if Path(p) == claim1 else "none")

    def _delayed_publish():
        time.sleep(0.18)
        cs.save_slice_counts(cs.base_counts_path(d, 1), b1)

    th = threading.Thread(target=_delayed_publish)
    th.start()
    try:
        met = cs.cross_slice_pool_met(d, 2, 0, b0, torch.zeros(4, dtype=torch.long), 10, cache={})
    finally:
        th.join()
    assert met is True


# ---------------------------------------------------------------------------------------------------- 4. StreamDigest, RowWriter pwrite, S_eff
def test_stream_digest_xxh3_blake2b_header_and_fallback(tmp_path: Path, monkeypatch):
    """StreamDigest uses xxh3_128 when installed, records algo in prefix, supports fallback & cross-algo verify, and fails closed."""
    raw = (bytes(range(251)) * ((9 << 20) // 251 + 2))[: (9 << 20) + 19]

    # Always test explicit blake2b mode
    d_b2 = sio.StreamDigest(algo="blake2b")
    d_b2.update(raw)
    h_b2 = d_b2.hexdigest()
    assert h_b2.startswith(sio.STREAM_DIGEST_PREFIX_BLAKE2B)
    assert len(h_b2) == len(sio.STREAM_DIGEST_PREFIX_BLAKE2B) + 64
    r_b2 = sio.StreamDigest.from_receipt(h_b2)
    assert r_b2 is not None and r_b2.algo == "blake2b"
    r_b2.update(raw)
    assert r_b2.hexdigest() == h_b2

    if sio._XXHASH is not None:
        d_xx = sio.StreamDigest()
        assert d_xx.algo == "xxh3_128"
        d_xx.update(raw)
        h_xx = d_xx.hexdigest()
        assert h_xx.startswith(sio.STREAM_DIGEST_PREFIX_XXH3)
        assert len(h_xx) == len(sio.STREAM_DIGEST_PREFIX_XXH3) + 64
        assert h_xx != h_b2
        # Chunk-boundary invariance across odd splits
        d_xx2 = sio.StreamDigest(algo="xxh3_128")
        for off in range(0, len(raw), (1 << 20) + 17):
            d_xx2.update(memoryview(raw)[off : off + (1 << 20) + 17])
        assert d_xx2.hexdigest() == h_xx
        # Planted-fault: 1-bit flip changes digest
        bad = bytearray(raw)
        bad[(5 << 20) + 3] ^= 0x04
        d_bad = sio.StreamDigest(algo="xxh3_128")
        d_bad.update(bad)
        assert d_bad.hexdigest() != h_xx

    # Planted-fault RED control: when xxhash is absent, default falls back to blake2b,
    # AND verifying an xxh3-128-4m receipt refuses loudly instead of silently mismatching.
    monkeypatch.setattr(sio, "_XXHASH", None)
    d_fb = sio.StreamDigest()
    assert d_fb.algo == "blake2b"
    with pytest.raises(RuntimeError, match="xxhash"):
        sio.StreamDigest.from_receipt(f"{sio.STREAM_DIGEST_PREFIX_XXH3}{'0' * 64}")


def test_row_writer_multithread_pwrite_and_trimmed_s_eff(tmp_path: Path, monkeypatch):
    """Multi-threaded pwrite matches single-threaded bitwise; seq_lens trimming preserves all valid tokens and refuses under-sized batch."""
    # 1. Multi-piece (> 8 MiB) parallel pwrite parity
    shape = (4, 1024, 1024)  # 16 MiB bf16 -> 4 x 4 MiB pieces
    nbytes = 4 * 1024 * 1024 * 2
    p1 = tmp_path / "w1.bin"
    p4 = tmp_path / "w4.bin"
    p1.write_bytes(bytes(nbytes))
    p4.write_bytes(bytes(nbytes))
    data = torch.arange(4 * 1024 * 1024, dtype=torch.int32).fmod(113).to(torch.bfloat16).view(shape)

    with sio.RowWriter(p1, shape, torch.bfloat16, bs=4, dev="cpu", rows=(0, 4), write_threads=1) as w1:
        w1.put(0, data)
    with sio.RowWriter(p4, shape, torch.bfloat16, bs=4, dev="cpu", rows=(0, 4), write_threads=4) as w4:
        w4.put(0, data)
    assert p1.read_bytes() == p4.read_bytes()
    assert w1.digest.hexdigest() == w4.digest.hexdigest()

    # FITQ_WRITE_THREADS env override
    monkeypatch.setenv("FITQ_WRITE_THREADS", "3")
    assert sio._write_threads() == 3
    monkeypatch.delenv("FITQ_WRITE_THREADS", raising=False)
    assert 1 <= sio._write_threads() <= sio.WRITE_THREADS

    # 2. Optional trimmed S_eff row support
    N, S, D = 4, 16, 8
    vm = torch.zeros((N, S), dtype=torch.bool)
    lens_want = [6, 10, 4, 12]
    for r, Lr in enumerate(lens_want):
        vm[r, :Lr] = True
    seq_lens = sio.compute_valid_seq_lens(vm, S)
    assert seq_lens == lens_want
    assert sio.compute_valid_seq_lens(torch.ones((N, S), dtype=torch.bool), S) is None

    pt = tmp_path / "trim.bin"
    pt.write_bytes(bytes(N * S * D * 4))
    full = torch.randn((N, S, D), dtype=torch.float32)
    # Write trimmed batches (batch 0 has max len 10, batch 1 has max len 12)
    with sio.RowWriter(pt, (N, S, D), torch.float32, bs=2, dev="cpu", seq_lens=seq_lens, write_threads=2) as wt:
        wt.put(0, full[0:2, :10, :])
        wt.put(2, full[2:4, :12, :])
    # Read trimmed batches back
    with sio.RowReader(pt, (N, S, D), torch.float32, bs=2, dev="cpu", seq_lens=seq_lens) as rt:
        batches = list(rt)
    assert len(batches) == 2
    assert batches[0][2].shape == (2, 10, D)
    assert batches[1][2].shape == (2, 12, D)
    for bi, (r0, r1, xb, _hb) in enumerate(batches):
        for k, r in enumerate(range(r0, r1)):
            Lr = lens_want[r]
            assert torch.equal(xb[k, :Lr], full[r, :Lr])
            if Lr < xb.shape[1]:
                assert torch.equal(xb[k, Lr:], torch.zeros_like(xb[k, Lr:]))

    # Planted-fault RED control: passing a batch narrower than required seq_len MUST raise ValueError.
    with pytest.raises(ValueError, match="trimmed batch width"):
        with sio.RowWriter(pt, (N, S, D), torch.float32, bs=2, dev="cpu", seq_lens=seq_lens) as wt:
            wt.put(0, full[0:2, :8, :])  # row 1 requires 10!


def test_streamio_reclaim_pinned_host_cache_and_stream_pin_toggle(tmp_path: Path, monkeypatch):
    """RowReader/RowWriter close drains queues & releases CachingHostAllocator; FITQ_STREAM_PIN=0 disables pinning."""
    from fitq.convert import runner

    # 1. FITQ_STREAM_PIN toggle controls pin_memory flag in _host() and _pin() (0-bit identical tensor data).
    seen_pins: list[bool] = []
    orig_empty = torch.empty

    def _spy_empty(*args, **kwargs):
        if "pin_memory" in kwargs:
            seen_pins.append(bool(kwargs["pin_memory"]))
            kwargs = dict(kwargs, pin_memory=False)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(sio, "_IS_HIP", False)
    monkeypatch.setattr(torch, "empty", _spy_empty)

    monkeypatch.setenv("FITQ_STREAM_PIN", "0")
    _ = sio._host(64, True)
    src = torch.arange(16, dtype=torch.float32)
    got_unpinned = sio._pin(src)
    assert got_unpinned is src
    assert seen_pins == [False]

    # Planted control: default FITQ_STREAM_PIN=1 requests pin_memory=True in both _host() and _pin().
    seen_pins.clear()
    monkeypatch.delenv("FITQ_STREAM_PIN", raising=False)
    _ = sio._host(64, True)
    got_pinned = sio._pin(src)
    assert torch.equal(got_pinned, src)
    assert seen_pins == [True, True]
    monkeypatch.setattr(torch, "empty", orig_empty)

    # 2. RowWriter.close() and RowReader.close() drain staging queues and call release_pinned_cache().
    p = tmp_path / "drain.bin"
    shape = (4, 4, 8)
    data = torch.randn(shape, dtype=torch.float32)
    p.write_bytes(b"\0" * (data.numel() * data.element_size()))
    rw = sio.RowWriter(p, shape, torch.float32, bs=2, dev="cpu")
    rw.put(0, data[:2])
    rw.put(2, data[2:])
    rw.close()
    assert rw.free.empty() and rw.work.empty()

    rr = sio.RowReader(p, shape, torch.float32, bs=2, dev="cpu", drop=False)
    chunks = [item[2].clone() for item in rr]
    rr.close()
    assert torch.equal(torch.cat(chunks, dim=0), data)
    assert rr.free.empty() and rr.ready.empty()

    # 3. Single-sourced release_pinned_host_cache() is guarded on torch.cuda.is_initialized() and called by free_cuda_mem().
    assert sio.release_pinned_cache is runner.release_pinned_host_cache
    calls = {"n": 0}
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: calls.__setitem__("n", calls["n"] + 1), raising=False)

    # Planted guard: when CUDA is NOT initialized, _host_emptyCache MUST NOT be called (avoids lazy CUDA init).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    runner.release_pinned_host_cache()
    sio.release_pinned_cache()
    assert calls["n"] == 0

    # When CUDA is available and initialized, both release_pinned_host_cache() and free_cuda_mem() invoke it.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    runner.release_pinned_host_cache()
    assert calls["n"] == 1

    monkeypatch.setattr(runner, "free_vram_bytes", lambda _d: 64 << 30)
    runner.free_cuda_mem(torch.device("cuda:0"), min_free_gib=16.0, collect_gc=False)
    assert calls["n"] == 2


# ---------------------------------------------------------------------------------------------------- 5. Vectorized OnlineExpertTap & bmm_f32 Ad
def test_online_etap_segmented_sum_vectorized_loop_and_bmm_ad():
    """Segmented FP64 gsum, vectorized slab scaling, and batched bmm_f32 Ad match exact reference."""
    E, D, I, T = 8, 32, 16, 96
    ex = _SyntheticMoE(E=E, D=D, I=I, seed=55)
    g = torch.Generator(device="cpu").manual_seed(56)
    hs = torch.randn((T, D), generator=g, dtype=torch.float32)
    idx = torch.randint(0, E, (T, 2), generator=g)
    wts = torch.rand((T, 2), generator=g) + 0.05
    pw = torch.rand((T,), generator=g) + 0.2

    # 1. Verify _segmented_cumsum_diff_f64 & _segmented_sum_f64 against math.fsum (< 1e-13)
    d_args = _make_dispatch(ex, hs, idx, wts)
    w_ord = d_args[4].float()
    counts_t = d_args[5]
    counts_l = counts_t.tolist()
    ref_gsum = []
    s0 = 0
    w_list = w_ord.double().tolist()
    for c in counts_l:
        ref_gsum.append(math.fsum(w_list[s0 : s0 + c]) if c else 0.0)
        s0 += c
    ref_t = torch.tensor(ref_gsum, dtype=torch.float64)
    got_cs = et._segmented_cumsum_diff_f64(w_ord, counts_t)
    got_seg = et._segmented_sum_f64(w_ord, counts_t, counts_l)
    torch.testing.assert_close(got_cs, ref_t, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(got_seg, ref_t, atol=1e-13, rtol=1e-13)

    # 2. Vectorized OnlineExpertTap matches offline ExpertTap with and without pw
    for use_pw in (None, pw):
        on = et.OnlineExpertTap(ex, device="cpu")
        on.feed_from_dispatch(*d_args, pw=use_pw)
        res_on = on.to_precomputed(n_calls=1).extract_subset(list(range(E)), "cpu")

        off = cap_mod.ExpertTap(ex, list(range(E)), device="cpu")
        off.feed(hs, idx, wts, pw=use_pw)
        res_off = off.result()
        for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
            torch.testing.assert_close(res_on[k], res_off[k], atol=1e-5, rtol=1e-5)

    # 3. Batched bmm_f32 Ad math parity vs serial mm_f32
    from fitq.convert.runtime.compat import bmm_f32, mm_f32

    a_tgi = torch.randn((64, 6, I), generator=g, dtype=torch.bfloat16)
    grams_bmm = bmm_f32(a_tgi.permute(1, 2, 0), a_tgi.permute(1, 0, 2))
    for k_loc in range(6):
        ak = a_tgi[:, k_loc, :]
        ref_g = mm_f32(ak.T, ak)
        torch.testing.assert_close(grams_bmm[k_loc], ref_g, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------------------------------- 6. L0 Kronecker & exact linear skip
def test_l0_kronecker_fp64_gram_and_skip_unshared_exact_hooks(monkeypatch):
    """4x-repeated L0 HC inputs use 16x smaller FP64 Kronecker Gram; unshared exact linears skip syrk_gram cleanly."""
    from fitq.convert import syrk as syrk_mod

    # 1. Block-Kronecker 4x-repeated input: exact match to full FP64 + 16x smaller syrk_gram call
    d_sub, m = 16, 4
    D_full = d_sub * m
    g = torch.Generator(device="cpu").manual_seed(71)
    x0 = torch.randn((2, 12, d_sub), generator=g, dtype=torch.bfloat16)
    x_rep = x0.repeat(1, 1, m)  # [2, 12, 64]

    seen_widths: list[int] = []
    orig_syrk = syrk_mod.syrk_gram

    def _spy_syrk(X, *args, **kwargs):
        seen_widths.append(int(X.shape[1]))
        return orig_syrk(X, *args, **kwargs)

    monkeypatch.setattr(syrk_mod, "syrk_gram", _spy_syrk)

    mod = nn.Sequential(nn.Linear(D_full, 8, bias=False).to(torch.bfloat16))
    hooks = cap_mod.HessianHooks(mod)
    hooks.reset_call()
    with torch.no_grad():
        mod(x_rep)
    assert seen_widths == [d_sub], f"expected 16x smaller Kronecker syrk width {d_sub}, got {seen_widths}"
    assert hooks._kronecker_m.get("0") == 4

    # Batch 2: non-repeated input MUST trigger automatic fallback to full D_full (no silent corruption!)
    x_nonrep = torch.randn((2, 12, D_full), generator=g, dtype=torch.bfloat16)
    hooks.reset_call()
    with torch.no_grad():
        mod(x_nonrep)
    assert seen_widths == [d_sub, D_full]
    assert "0" not in hooks._kronecker_m

    hres = hooks.result()
    hooks.remove()
    X_all = torch.cat([x_rep.reshape(-1, D_full), x_nonrep.reshape(-1, D_full)], dim=0).double()
    ref_H = (X_all.T @ X_all) / X_all.shape[0]
    torch.testing.assert_close(hres["H"]["0"].double(), ref_H, atol=1e-5, rtol=1e-5)

    # 2. Skip unshared exact linears (router, weights_proj, block_inject_weight) without shadowing following linears
    seen_widths.clear()

    class _MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(32, 4, bias=False)
            self.mlp.gate_proj = nn.Linear(32, 16, bias=False)
            self.mlp.up_proj = nn.Linear(32, 16, bias=False)
            self.attn_hyper_connection = nn.Module()
            self.attn_hyper_connection.block_inject_weight = nn.Linear(32, 4, bias=False)
            self.self_attn = nn.Module()
            self.self_attn.indexer = nn.Module()
            self.self_attn.indexer.weights_proj = nn.Linear(32, 4, bias=False)

        def forward(self, x):
            # Router runs BEFORE gate_proj on the same tensor x -> MUST NOT shadow gate_proj!
            _ = self.mlp.gate(x)
            _ = self.mlp.gate_proj(x)
            _ = self.mlp.up_proj(x)
            y = x + 1.0
            _ = self.attn_hyper_connection.block_inject_weight(y)
            z = x + 2.0
            _ = self.self_attn.indexer.weights_proj(z)
            return y

    blk = _MiniBlock()
    monkeypatch.setattr(sys, "argv", ["fitq", "convert"])
    hk = cap_mod.HessianHooks(blk)
    hk.reset_call()
    with torch.no_grad():
        blk(torch.randn(2, 10, 32))
    res = hk.result()
    hk.remove()
    # ONLY mlp.gate_proj should have invoked syrk_gram (up_proj shared x with gate_proj; exact linears skipped!)
    assert len(seen_widths) == 1
    assert set(res["leader"]) == {
        "mlp.gate", "mlp.gate_proj", "mlp.up_proj",
        "attn_hyper_connection.block_inject_weight", "self_attn.indexer.weights_proj",
    }
    assert res["leader"]["mlp.up_proj"] == "mlp.gate_proj"
    assert res["H"]["mlp.gate_proj"].shape == (32, 32)
    assert res["H"]["mlp.gate"].shape == (1, 1)
    assert res["H"]["self_attn.indexer.weights_proj"].shape == (1, 1)
    assert res["n"]["mlp.gate"] == 20

    # When --role-code linear_gate=plain8 is passed, weights_proj MUST compute its full Gram!
    seen_widths.clear()
    monkeypatch.setattr(sys, "argv", ["fitq", "convert", "--role-code", "linear_gate=plain8"])
    hk2 = cap_mod.HessianHooks(blk)
    hk2.reset_call()
    with torch.no_grad():
        blk(torch.randn(2, 10, 32))
    res2 = hk2.result()
    hk2.remove()
    assert len(seen_widths) == 2
    assert res2["H"]["self_attn.indexer.weights_proj"].shape == (32, 32)


# ---------------------------------------------------------------------------------------------------- 7. Wave 2 Dense H_in Cache
@pytest.mark.parametrize("row_chunk", [5, 2, None])  # None: chunk_plan's "one pass" (--row-chunk off)
def test_hout_dense_hin_cache_emit_verify_and_planted_faults(tmp_path: Path, row_chunk: int | None):
    """DenseHinEmitter captures 0-bit exact triu H_in in 1-chunk and multi-chunk hout forward passes; corrupt/stale caches fail loudly."""
    N, S, D, L = 5, 8, 16, 2
    g = torch.Generator(device="cpu").manual_seed(91)
    ids = torch.randint(0, 100, (N, S), generator=g, dtype=torch.long)
    vm = torch.ones((N, S), dtype=torch.bool)
    vm[0, 5:] = False
    vm[3, 6:] = False

    emb_w = torch.randn((100, D), generator=g)

    class _DenseLayer(nn.Module):
        def __init__(self, seed: int):
            super().__init__()
            torch.manual_seed(seed)
            self.q_proj = nn.Linear(D, D, bias=False)
            self.k_proj = nn.Linear(D, D, bias=False)
            self.o_proj = nn.Linear(D, D, bias=False)

        def forward(self, x):
            return x + self.o_proj(self.q_proj(x) + self.k_proj(x))

    layers = [_DenseLayer(10 + l) for l in range(L)]

    class _FakeArch:
        n_layers = L
        dtype = torch.float32
        moe = False
        model_id = "fake-dense-v1"

        def embed(self, row_ids):
            return emb_w[row_ids]

        def run_layer(self, layer, l, x, row_ids, **kw):
            return layer(x)

    arch = _FakeArch()

    # Ground-truth serial HessianHooks reference over all N rows.
    ref_h = []
    cur = arch.embed(ids)
    for l in range(L):
        hk = cap_mod.HessianHooks(layers[l])
        hk.valid_mask = vm
        hk.reset_call()
        with torch.no_grad():
            cur = arch.run_layer(layers[l], l, cur, ids)
        ref_h.append(hk.result())
        hk.remove()

    # Simulated hout.build forward + backward across chunks (backward MUST NOT double-count H_in!).
    cache_dir = tmp_path / f"hin_c{row_chunk}"
    work_dir = tmp_path / f"work_c{row_chunk}"
    work_dir.mkdir(parents=True)

    emitter = hin_mod.DenseHinEmitter(
        arch, ids, cache_dir, work_dir,
        model_id=arch.model_id, row_chunk=row_chunk, valid_mask=vm, text_id="calib-v1",
        log=lambda _m: None,
    )
    step = N if row_chunk is None else row_chunk
    nchunks = (N + step - 1) // step
    with emitter:
        for c in range(nchunks):
            r0 = c * step
            r1 = min(N, r0 + step)
            # Phase FWD
            (work_dir / "state.json").write_text(json.dumps({"phase": "fwd", "chunk": c}))
            x_in = [arch.embed(ids[r : r + 1]) for r in range(r0, r1)]
            for l in range(L):
                x_next = []
                with torch.no_grad():
                    for k, r in enumerate(range(r0, r1)):
                        x_next.append(arch.run_layer(layers[l], l, x_in[k], ids[r : r + 1]))
                x_in = x_next
            # Phase BWD (with enable_grad AND a no_grad checkpoint recompute — neither may pollute H_in!)
            (work_dir / "state.json").write_text(json.dumps({"phase": "bwd", "chunk": c}))
            for l in range(L - 1, -1, -1):
                with torch.enable_grad():
                    _ = arch.run_layer(layers[l], l, arch.embed(ids[r0 : r0 + 1]).requires_grad_(True), ids[r0 : r0 + 1])
                with torch.no_grad():
                    _ = arch.run_layer(layers[l], l, arch.embed(ids[r0 : r0 + 1]), ids[r0 : r0 + 1])
        emitter.finalize()

    sig = hin_mod.compute_hin_signature(
        model_id=arch.model_id, ids=ids, n_layers=L, dtype=arch.dtype, valid_mask=vm, text_id="calib-v1",
    )
    reader = hin_mod.try_open_hin_cache(cache_dir, expected_signature=sig, n_layers=L)
    assert reader is not None
    reader.verify_all()
    for l in range(L):
        got = reader.load_layer(l)
        assert got["leader"] == ref_h[l]["leader"]
        assert got["n"] == ref_h[l]["n"]
        assert got["n_tok"] == ref_h[l]["n_tok"]
        for k in ref_h[l]["H"]:
            torch.testing.assert_close(got["H"][k], ref_h[l]["H"][k], atol=1e-5, rtol=1e-5)

    # Planted-fault RED control #1: mismatched signature (different ids / valid_mask / model_id) MUST raise HinCacheError.
    bad_sig = hin_mod.compute_hin_signature(
        model_id="other-model", ids=ids, n_layers=L, dtype=arch.dtype, valid_mask=vm, text_id="calib-v1",
    )
    with pytest.raises(hin_mod.HinCacheError, match="signature mismatch"):
        hin_mod.try_open_hin_cache(cache_dir, expected_signature=bad_sig, n_layers=L)

    # Planted-fault RED control #2: 1-byte corruption in L000.pt MUST raise HinCacheError on SHA-256 check.
    lp0 = cache_dir / "L000.pt"
    orig_bytes = lp0.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[len(tampered) // 2] ^= 0xFF
    lp0.write_bytes(tampered)
    with pytest.raises(hin_mod.HinCacheError, match="sha256 mismatch"):
        reader.load_layer(0)
    lp0.write_bytes(orig_bytes)

    # Planted-fault RED control #3: missing manifest.json (incomplete cache dir) MUST refuse loudly.
    inc_dir = tmp_path / "incomplete"
    inc_dir.mkdir()
    with pytest.raises(hin_mod.HinCacheError, match="missing manifest.json"):
        hin_mod.try_open_hin_cache(inc_dir, expected_signature=sig, n_layers=L)

    # Planted-fault RED control #4: misaligned row_ids under valid_mask MUST raise HinCacheError.
    em_bad = hin_mod.DenseHinEmitter(
        arch, ids, tmp_path / "bad_align", tmp_path / "bad_work",
        model_id=arch.model_id, row_chunk=N, valid_mask=vm, log=lambda _m: None,
    )
    (tmp_path / "bad_work").mkdir(parents=True)
    (tmp_path / "bad_work" / "state.json").write_text(json.dumps({"phase": "fwd", "chunk": 0}))
    with em_bad:
        with pytest.raises(hin_mod.HinCacheError, match="misaligned"):
            with torch.no_grad():
                arch.run_layer(layers[0], 0, arch.embed(ids[1:2]), ids[1:2])  # passed row 1 where row 0 expected!
