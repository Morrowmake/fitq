# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit, determinism, and parity tests for Track B convert tap speedups:
1. Deterministic per-expert Gram flush (BufferedGramAccum) across N=1,2,4 GPU groupings.
2. VRAM-guarded DeviceCallCache (0-bit identical, single-pass reuse, tight-VRAM fallback).
3. Capture-fused OnlineExpertTap + PrecomputedExpertGrams + N-GPU capshard exact serial-prefix merge.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from fitq.convert.capture import ExpertRecorder, ExpertTap, SpilledCalls, drop_spill, load_calls, spill_dir
from fitq.convert.expert_tap_fast import (
    ONLINE_GRAM_FORMAT,
    BufferedGramAccum,
    OnlineExpertTap,
    PrecomputedExpertGrams,
    pack_sym_triu,
    should_enable_online_etap,
    unpack_sym_triu,
)
from fitq.convert.families._common import dispatch_grouped_experts
from fitq.convert.layer import LayerCtx, round_experts
from fitq.convert.runtime import capshard
from fitq.convert.runtime.streamio import DeviceCallCache
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import Rotations


def _dev() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class _GroupedExperts(nn.Module):
    def __init__(self, E: int, I: int, D: int, dev: torch.device, dtype=torch.bfloat16, seed: int = 42):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(
            torch.randn((E, 2 * I, D), generator=g, dtype=torch.float32).to(dev, dtype) * 0.05,
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.randn((E, D, I), generator=g, dtype=torch.float32).to(dev, dtype) * 0.05,
            requires_grad=False,
        )
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return dispatch_grouped_experts(self, hidden_states, top_k_index, top_k_weights)


def _make_calls(n_calls: int, T: int, D: int, E: int, K: int, dev: torch.device, dtype, *, seed: int = 7, with_pw: bool = False):
    g = torch.Generator(device="cpu").manual_seed(seed)
    calls = []
    for _ in range(n_calls):
        x = torch.randn((T, D), generator=g, dtype=torch.float32).to(dev, dtype)
        idx = torch.randint(0, E, (T, K), generator=g, dtype=torch.long).to(dev)
        w = (torch.rand((T, K), generator=g, dtype=torch.float32) + 0.1).to(dev)
        if with_pw:
            pw = (torch.rand((T,), generator=g, dtype=torch.float32) + 0.25).to(dev)
            calls.append((x, idx, w, pw))
        else:
            calls.append((x, idx, w))
    return calls


def test_buffered_gram_accum_deterministic_across_group_sizes():
    """Expert e's buffered Gram accumulation must be 0-bit identical regardless of group size E=1,4,8,16."""
    dev = _dev()
    D = 512
    g = torch.Generator(device="cpu").manual_seed(101)
    # Skewed routing: expert 0 gets small batches, other experts get huge batches
    steps_e0 = [torch.randn((113, D), generator=g, dtype=torch.float32).to(dev) for _ in range(18)]
    steps_other = [torch.randn((370, D), generator=g, dtype=torch.float32).to(dev) for _ in range(18)]

    results = []
    for E_grp in (1, 4, 8, 16):
        dst = torch.zeros((E_grp, D, D), dtype=torch.float64, device=dev)
        buf = BufferedGramAccum(E_grp, D, flush_rows=640)
        for s in range(len(steps_e0)):
            buf.add(0, steps_e0[s], dst)
            for j in range(1, E_grp):
                buf.add(j, steps_other[s], dst)
        buf.flush_all(dst)
        assert buf.emergency_evictions == 0
        results.append(dst[0].clone())

    for k in range(1, len(results)):
        assert torch.equal(results[0], results[k]), f"group size index {k} diverged from E=1"


def test_buffered_gram_accum_emergency_guard_explicit_cap():
    dev = _dev()
    E, D = 6, 128
    g = torch.Generator(device="cpu").manual_seed(11)
    dst_ref = torch.zeros((E, D, D), dtype=torch.float64, device=dev)
    dst_buf = torch.zeros((E, D, D), dtype=torch.float64, device=dev)
    buf = BufferedGramAccum(E, D, flush_rows=1024, max_buf_bytes=256 * 1024)
    for _ in range(10):
        for j in range(E):
            X = torch.randn((80, D), generator=g, dtype=torch.float32).to(dev)
            dst_ref[j].add_(X.T @ X)
            buf.add(j, X, dst_buf)
    buf.flush_all(dst_buf)
    if dev.type == "cuda":
        assert buf.emergency_evictions > 0
    rel = float((dst_buf - dst_ref).abs().max() / dst_ref.abs().max().clamp_min(1e-12))
    assert rel < 1e-5


def test_pack_unpack_sym_triu_roundtrip():
    dev = _dev()
    g = torch.Generator(device="cpu").manual_seed(5)
    a = torch.randn((4, 64, 64), generator=g, dtype=torch.float64).to(dev)
    sym = 0.5 * (a + a.transpose(-1, -2))
    pk = pack_sym_triu(sym, dtype=torch.float64)
    assert pk.shape == (4, 64 * 65 // 2)
    unpk = unpack_sym_triu(pk, 64, device=dev, dtype=torch.float64)
    assert torch.equal(unpk, sym)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for DeviceCallCache")
def test_device_call_cache_exact_parity_hit_reuse_and_fallback():
    dev = torch.device("cuda:0")
    raw = [(torch.randn((32, 64)), torch.randint(0, 4, (32, 2), dtype=torch.int32), torch.rand((32, 2))) for _ in range(4)]

    class _CountingCalls:
        def __init__(self, items):
            self.items = items
            self.iter_count = 0

        def __iter__(self):
            self.iter_count += 1
            yield from self.items

    # 1. Normal cache: iterates source ONCE, second pass is 0-bit identical cache hit
    src = _CountingCalls(raw)
    cache = DeviceCallCache(dev, min_free_bytes=1 << 20, max_cache_bytes=64 << 20, enabled=True)
    pass1 = [tuple(t.clone() for t in c) for c in cache.iter_calls(src)]
    assert src.iter_count == 1
    assert cache.ready and cache.misses == 1 and cache.hits == 0 and cache.cached_bytes > 0
    pass2 = [tuple(t.clone() for t in c) for c in cache.iter_calls(src)]
    assert src.iter_count == 1, "Pass 2 must NOT re-iterate underlying calls"
    assert cache.hits == 1
    for c1, c2 in zip(pass1, pass2):
        for t1, t2 in zip(c1, c2):
            assert torch.equal(t1, t2)
    cache.clear()
    assert not cache.ready and cache.cached_bytes == 0

    # 2. Tight VRAM guard: aborts caching cleanly, falls back to streaming, still 0-bit identical
    src2 = _CountingCalls(raw)
    tight = DeviceCallCache(dev, min_free_bytes=1 << 20, max_cache_bytes=128, enabled=True)
    p1 = [tuple(t.clone() for t in c) for c in tight.iter_calls(src2)]
    assert tight.aborted and not tight.ready and tight.cached_bytes == 0
    p2 = [tuple(t.clone() for t in c) for c in tight.iter_calls(src2)]
    assert src2.iter_count == 2
    for c1, c2 in zip(p1, p2):
        for t1, t2 in zip(c1, c2):
            assert torch.equal(t1, t2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for OnlineExpertTap")
@pytest.mark.parametrize("use_valid_mask", [False, True])
@pytest.mark.parametrize("use_pw", [False, True])
def test_online_expert_tap_matches_reference_expert_tap(use_valid_mask: bool, use_pw: bool):
    dev = torch.device("cuda:0")
    E, I, D = 8, 256, 512
    ex = _GroupedExperts(E=E, I=I, D=D, dev=dev, dtype=torch.bfloat16)
    calls = _make_calls(5, 192, D, E, 2, dev, torch.bfloat16, seed=31, with_pw=use_pw)
    masks = None
    if use_valid_mask:
        g = torch.Generator(device="cpu").manual_seed(99)
        masks = [torch.rand((192,), generator=g) > 0.3 for _ in range(len(calls))]

    # Online capture through real dispatch_grouped_experts
    rec = ExpertRecorder(ex, inputs=True, spill=None, online=True)
    assert rec._online is not None
    with torch.no_grad():
        for ci, c in enumerate(calls):
            rec.valid_mask = masks[ci] if masks is not None else None
            rec.w = c[3] if use_pw else None
            _ = ex(c[0], c[1], c[2])
    rec.remove()
    assert isinstance(rec.calls, PrecomputedExpertGrams)
    assert len(rec.calls) == len(calls)

    # Reference ExpertTap over the same calls
    tap_ref = ExpertTap(ex, list(range(E)), device=dev)
    with torch.no_grad():
        for ci, c in enumerate(calls):
            tap_ref.feed(
                c[0],
                c[1].long(),
                c[2],
                c[3] if use_pw else None,
                call_idx=ci,
                valid_mask=(masks[ci] if masks is not None else None),
            )
    r_ref = tap_ref.result()
    r_on = rec.calls.extract_subset(list(range(E)), dev)

    assert torch.equal(r_on["n"], r_ref["n"])
    assert r_on["ntok"] == r_ref["ntok"]
    for key in ("Hall", "R", "Rd", "Ad", "gbar"):
        assert torch.isfinite(r_on[key]).all(), f"non-finite in {key}"
        rel = float((r_on[key] - r_ref[key]).abs().max() / r_ref[key].abs().max().clamp_min(1e-12))
        assert rel < 2e-3, f"online vs ref {key} rel_err={rel} (vm={use_valid_mask}, pw={use_pw})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for OnlineExpertTap persistence")
def test_online_precomputed_write_index_load_calls_and_cleanup(tmp_path: Path):
    dev = torch.device("cuda:0")
    E, I, D = 8, 256, 512
    ex = _GroupedExperts(E=E, I=I, D=D, dev=dev, dtype=torch.bfloat16)
    calls = _make_calls(3, 128, D, E, 2, dev, torch.bfloat16, seed=17)

    capd = tmp_path / "capture"
    capd.mkdir()
    sp = spill_dir(capd, "L000")
    rec = ExpertRecorder(ex, inputs=True, spill=sp, online=True)
    with torch.no_grad():
        for x, idx, w in calls:
            _ = ex(x, idx, w)
    rec.remove()
    assert isinstance(rec.calls, PrecomputedExpertGrams)
    # 0 raw c000000.pt call shards written on 1-GPU!
    assert list(sp.glob("c*.pt")) == []

    cp = capd / "L000.calls.pt"
    rec.calls.write_index(cp)
    assert cp.is_file()
    shm_dir = rec.calls.shm_dir
    loaded = load_calls(cp)
    assert isinstance(loaded, PrecomputedExpertGrams)
    assert not loaded.has_tail_calls
    sub = loaded.extract_subset([1, 3, 7], dev)
    assert sub["experts"] == [1, 3, 7]
    assert sub["R"].shape == (3, D, D) and sub["Rd"].shape == (3, I, I) and sub["Ad"].shape == (3, I, I)
    assert torch.isfinite(sub["R"]).all() and torch.isfinite(sub["Ad"]).all()

    cp.unlink()
    drop_spill(capd, "L000")
    assert not sp.exists()
    if shm_dir is not None:
        assert not shm_dir.exists(), f"shm dir leaked after drop_spill: {shm_dir}"


def test_online_etap_auto_guards(monkeypatch):
    dev = _dev()
    ex = _GroupedExperts(E=4, I=64, D=128, dev=dev, dtype=torch.float32)
    assert not should_enable_online_etap(ex, inputs=False, spill=Path("/tmp"))
    assert not should_enable_online_etap(ex, inputs=True, spill=None)
    assert not should_enable_online_etap(ex, inputs=True, spill=Path("/tmp"), is_looped=True)
    monkeypatch.setenv("FITQ_ONLINE_ETAP", "0")
    assert not should_enable_online_etap(ex, inputs=True, spill=Path("/tmp"))
    monkeypatch.delenv("FITQ_ONLINE_ETAP", raising=False)
    if dev.type == "cuda":
        # Impossible free VRAM threshold forces clean fallback
        assert not should_enable_online_etap(ex, inputs=True, spill=Path("/tmp"), min_post_free_bytes=1 << 50)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for capshard online merge test")
@pytest.mark.parametrize("stop_at_mode", ["all_kept", "slice_boundary", "mid_slice_boundary"])
def test_capshard_online_merge_exact_serial_prefix(tmp_path: Path, stop_at_mode: str):
    """Verify N=4 sharded online capture matches 1-GPU serial stop_at prefix across all 3 boundary regimes."""
    dev = torch.device("cuda:0")
    E, I, D = 8, 256, 512
    ex = _GroupedExperts(E=E, I=I, D=D, dev=dev, dtype=torch.bfloat16, seed=55)

    base_calls = _make_calls(4, 128, D, E, 2, dev, torch.bfloat16, seed=1)
    pool_calls = _make_calls(8, 128, D, E, 2, dev, torch.bfloat16, seed=2)

    # First compute exact per-call counts to pick deterministic stop_at targets for each regime
    ref_counts = []
    for x, idx, _w in base_calls:
        ref_counts.append(torch.bincount(idx.reshape(-1), minlength=E)[:E].cpu())
    base_sum = sum(ref_counts)
    pool_counts = [torch.bincount(idx.reshape(-1), minlength=E)[:E].cpu() for _x, idx, _w in pool_calls]

    if stop_at_mode == "all_kept":
        stop_at = int((base_sum + sum(pool_counts)).min().item()) + 1000
    elif stop_at_mode == "slice_boundary":
        # Exactly met after slice 0 + slice 1 (4 pool calls)
        stop_at = int((base_sum + sum(pool_counts[:4])).min().item())
    else:
        # Met mid-way through slice 1 (after 3 pool calls -> keep=[2, 1, 0, 0])
        c2 = base_sum + sum(pool_counts[:2])
        c3 = base_sum + sum(pool_counts[:3])
        stop_at = int(c2.min().item()) + 1
        if int(c3.min().item()) < stop_at:
            stop_at = int(c3.min().item())

    # 1. Serial 1-GPU reference
    rec_ser = ExpertRecorder(ex, inputs=True, spill=None, online=False)
    with torch.no_grad():
        for x, idx, w in base_calls:
            _ = ex(x, idx, w)
        rec_ser.stop_at = stop_at
        for x, idx, w in pool_calls:
            _ = ex(x, idx, w)
    rec_ser.remove()
    tap_ser = ExpertTap(ex, list(range(E)), device=dev)
    _t_start = getattr(rec_ser.calls, "topup_start", None)
    _t_quota = getattr(rec_ser.calls, "topup_quota", None)
    for ci, (x, idx, w) in enumerate(rec_ser.calls):
        _q_eff = _t_quota if (_t_quota is not None and _t_start is not None and ci >= _t_start) else None
        tap_ser.feed(x.to(dev), idx.long().to(dev), w.to(dev), call_idx=ci, topup_quota=_q_eff)
    eres_ser = tap_ser.result()

    # 2. Simulated K=4 sharded online capture (running slices in reverse order j=3,2,1,0 to stress uncertain pool!)
    capd = tmp_path / "capture"
    sdir = tmp_path / "capshard" / "L000"
    capd.mkdir(parents=True)
    sdir.mkdir(parents=True)
    plan = capshard.make_plan(0, 0, 4, 1, 4, 8, True, True, True, stop_at, "testsig")
    parts_by_j: dict[int, dict] = {}
    for j in (3, 2, 1, 0):
        sp = spill_dir(capd, f"L000_s{j}")
        rec = ExpertRecorder(ex, inputs=True, spill=sp, online=True)
        clog = capshard.CallLog(rec)
        xslice_cache: dict = {}
        with torch.no_grad():
            for bi in range(plan["base"][j][0], plan["base"][j][1]):
                clog.before()
                _ = ex(*base_calls[bi])
                clog.after("base")
            base_c = rec.counts.clone()
            capshard.save_slice_counts(capshard.base_counts_path(sdir, j), base_c)
            rec.stop_at = stop_at
            early = False
            for pi in range(plan["pool"][j][0], plan["pool"][j][1]):
                if rec.on and capshard.cross_slice_pool_met(sdir, 4, j, base_c, rec.counts - base_c, stop_at, cache=xslice_cache):
                    rec.on = False
                    early = True
                clog.before()
                _ = ex(*pool_calls[pi])
                clog.after("pool")
            capshard.save_slice_counts(capshard.pool_counts_path(sdir, j), rec.counts - base_c, early_stopped=early)
        rec.remove()
        rec.calls.flush()
        parts_by_j[j] = capshard.partial(plan, j, None, rec, clog, sp, reduced=False)

    parts = [parts_by_j[j] for j in range(4)]
    routed = capshard.merge_routing(parts, E, stop_at)
    assert torch.equal(routed.counts, rec_ser.counts)
    assert routed.ntok == rec_ser.ntok

    merged = capshard.merge_calls(parts, routed.keep, capd, stop_at=stop_at)
    capshard.drop_unkept(parts, routed.keep, capd)
    assert isinstance(merged, PrecomputedExpertGrams)

    if stop_at_mode == "all_kept":
        assert merged.finalized_f32 and not merged.has_tail_calls
        eres_sh = merged.extract_subset(list(range(E)), dev)
    else:
        if merged.has_tail_calls:
            assert not merged.finalized_f32
            tap_sh = ExpertTap(ex, list(range(E)), device=dev)
            merged.load_into_tap(tap_sh)
            for ci, (x, idx, w) in enumerate(merged.tail_calls):
                tap_sh.feed(x.to(dev), idx.long().to(dev), w.to(dev), call_idx=ci, topup_quota=merged.topup_quota)
            eres_sh = tap_sh.result()
        else:
            eres_sh = merged.extract_subset(list(range(E)), dev)

    assert torch.equal(eres_sh["n"], eres_ser["n"])
    assert eres_sh["ntok"] == eres_ser["ntok"]
    for key in ("Hall", "R", "Rd", "Ad", "gbar"):
        rel = float((eres_sh[key] - eres_ser[key]).abs().max() / eres_ser[key].abs().max().clamp_min(1e-12))
        assert rel < 2e-3, f"capshard {stop_at_mode} {key} rel_err={rel}"

    # Cleanup
    for j in range(4):
        drop_spill(capd, f"L000_s{j}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for round_experts cache parity test")
def test_round_experts_device_call_cache_zero_bit_identical(monkeypatch):
    """Fallback path with DeviceCallCache ON vs OFF must be 100% 0-bit identical."""
    dev = torch.device("cuda:0")
    E, I, D = 8, 128, 256
    ex = _GroupedExperts(E=E, I=I, D=D, dev=dev, dtype=torch.bfloat16, seed=73)
    calls = [(x.cpu(), idx.to(torch.int32).cpu(), w.cpu()) for x, idx, w in _make_calls(4, 128, D, E, 2, dev, torch.bfloat16, seed=9)]
    cc = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)

    def _run(cache_flag: str):
        monkeypatch.setenv("FITQ_CALL_CACHE", cache_flag)
        ctx = LayerCtx(
            choice=cc,
            rots=Rotations(0, str(dev), max_block_in=128, max_block_out=128),
            device=str(dev),
            expert_chunk=4,
            twosided=False,
            experts_twosided=False,
        )
        recs, stats, _ = round_experts(ex, 0, "model.layers.0.", "L0", "", calls, None, ctx, lambda _m: None, tap_chunk=4)
        return recs, stats

    recs_off, _ = _run("0")
    recs_on, _ = _run("1")
    assert len(recs_on) == len(recs_off)
    for r0, r1 in zip(recs_off, recs_on):
        assert type(r0) is type(r1)
        for attr in ("states", "s_row", "out_neg", "neg", "u8"):
            v0, v1 = getattr(r0, attr, None), getattr(r1, attr, None)
            if isinstance(v0, torch.Tensor):
                assert isinstance(v1, torch.Tensor) and torch.equal(v0, v1), f"{attr} mismatch on {getattr(r0, 'name', '')}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for ExpertTap grouping determinism")
def test_expert_tap_per_expert_determinism_across_group_sizes():
    """ExpertTap R/Rd per expert must be bit-identical across tap group sizes (1-GPU vs 4-GPU)."""
    dev = torch.device("cuda:0")
    E, I, D = 16, 256, 512
    ex = _GroupedExperts(E=E, I=I, D=D, dev=dev, dtype=torch.bfloat16, seed=89)
    calls = _make_calls(6, 160, D, E, 2, dev, torch.bfloat16, seed=21)

    tap_full = ExpertTap(ex, list(range(E)), device=dev)
    for ci, (x, idx, w) in enumerate(calls):
        tap_full.feed(x, idx, w, call_idx=ci)
    r_full = tap_full.result()

    for grp in ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]):
        tap_sub = ExpertTap(ex, grp, device=dev)
        for ci, (x, idx, w) in enumerate(calls):
            tap_sub.feed(x, idx, w, call_idx=ci)
        r_sub = tap_sub.result()
        for k_loc, e in enumerate(grp):
            assert torch.equal(r_sub["R"][k_loc], r_full["R"][e]), f"R mismatch for expert {e}"
            assert torch.equal(r_sub["Rd"][k_loc], r_full["Rd"][e]), f"Rd mismatch for expert {e}"
            assert torch.equal(r_sub["n"][k_loc], r_full["n"][e]), f"n mismatch for expert {e}"
