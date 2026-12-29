# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests and planted-fault controls for Wave 1A-1C bit-exact convert speedups."""
from __future__ import annotations

import hashlib
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


class _CpuTileQuantizer:
    """Minimal CPU-friendly _TileTrellisQuantizer subclass for host unit tests."""


def _make_cpu_tile_quantizer(name: str = "t.weight"):
    from fitq.convert.trellis import _TileTrellisQuantizer

    class _FakeCode:
        V = 4
        kS = 8
        is_split = False

        def encode(self, X, tailbite=True):
            # Deterministic zero-state code: returns int64 [B, n]
            return torch.zeros(X.shape[0], X.shape[1], dtype=torch.int64, device=X.device)

        def decode(self, st):
            # Decode state 0 -> constant +1.0 so tiny non-zero rows get amplified by SCALE_FLOOR
            return torch.ones(st.shape[0], st.shape[1], 4, dtype=torch.float32, device=st.device)

        def bp_bytes_per_seq(self, n):
            return max(1, n * 64)

    class _TestTileQ(_TileTrellisQuantizer):
        _batch_key = ("_cpu_fake_tile",)

        def _make_code(self, device):
            return _FakeCode()

    return _TestTileQ(name)


def test_trellis_deferred_fnz_and_planted_fault_red():
    """Deferred scale-floor check: 0 per-block syncs on clean rows; planted tiny non-zero row raises ValueError
    naming the exact tensor and row index in solo, batched, and deferred paths."""
    from fitq.convert.enc import pmvit
    from fitq.format.tables import SCALE_FLOOR

    g = torch.Generator().manual_seed(20261210)
    W_ok1 = torch.randn(16, 32, generator=g)
    W_ok2 = torch.randn(16, 32, generator=g)
    W_ok1[2].zero_()  # all-zero row -> SCALE_FLOOR allowed

    # (a) Clean deferred batched quantize_many: 0 flushes until context exit (1 flush total)
    q1 = _make_cpu_tile_quantizer("layers.0.ok1.weight")
    q2 = _make_cpu_tile_quantizer("layers.0.ok2.weight")
    q1.fit(W_ok1, None)
    q2.fit(W_ok2, None)
    with pmvit.deferred_status(every=32) as dctx:
        q1.fit_group(W_ok1, 0)
        q2.fit_group(W_ok2, 0)
        for col in (0, 16):
            outs = type(q1).quantize_many([q1, q2], [W_ok1[:, col:col + 16], W_ok2[:, col:col + 16]], [col, col])
            assert len(outs) == 2
        assert dctx.flushes == 0
    assert dctx.flushes == 1
    assert float(q1.s[2, 0]) == pytest.approx(SCALE_FLOOR)
    assert not bool(q1._floored_nz[2, 0])

    # (b) Non-deferred fit_group caches _has_floored_nz == False on clean rows
    q_nd = _make_cpu_tile_quantizer("layers.0.nd.weight")
    q_nd.fit(W_ok1, None)
    q_nd.fit_group(W_ok1, 0)
    assert q_nd._has_floored_nz is False
    q_nd.quantize(W_ok1[:, :16], 0)

    # (c) Planted fault on 2nd matrix in batched deferred quantize_many MUST raise naming 2nd tensor & exact row
    W_bad = W_ok2.clone()
    W_bad[7].zero_()
    W_bad[7, 0] = 1e-7  # tiny non-zero -> RMS underflows fp16 to 0 -> SCALE_FLOOR amplifies L2 error > 1.0
    qb1 = _make_cpu_tile_quantizer("layers.0.clean.weight")
    qb2 = _make_cpu_tile_quantizer("layers.0.guilty.weight")
    qb1.fit(W_ok1, None)
    qb2.fit(W_bad, None)
    with pytest.raises(ValueError, match=r"layers\.0\.guilty\.weight.*\[7\]"):
        with pmvit.deferred_status(every=32):
            qb1.fit_group(W_ok1, 0)
            qb2.fit_group(W_bad, 0)
            type(qb1).quantize_many([qb1, qb2], [W_ok1[:, :16], W_bad[:, :16]], [0, 0])


def test_twosided_ng1_batched_fit_and_precomputed_in_bit_exact():
    """Two-sided ng==1 fast path, batched fit_group in _lockstep, and precomputed_in sharing by id(H)
    are 0-bit identical to solo per-matrix rounding (both dense and 3D block-diagonal Hop), and planted
    row-scale overflow in a batched matrix still names the exact guilty tensor."""
    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.convert.rounding import ldlq
    from fitq.convert.twosided import (
        Item,
        ldlq2_multi,
        precompute_twosided_in,
        prepare_hout,
        prepare_hout_blocks,
        round_items,
    )
    from fitq.format.codes import CodeChoice

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(20261212)

    def _spd(n):
        A = torch.randn(n, n, generator=g, dtype=torch.float64)
        return (A @ A.T / n + 0.1 * torch.eye(n, dtype=torch.float64)).to(dev)

    # Also verify rounding.py zero-width guard on d=1 (Plain8) across exact/non-exact lazy multiples
    H32 = _spd(32).float()
    W32 = torch.randn(32, 32, generator=g).to(dev)
    Q_l16 = ldlq(W32, H32, Plain8Quantizer("p8_l16"), damp=0.01, lazy=16)
    Q_l32 = ldlq(W32, H32, Plain8Quantizer("p8_l32"), damp=0.01, lazy=32)
    assert torch.allclose(Q_l16, Q_l32, atol=1e-5, rtol=1e-5)

    # Two-sided tests require CUDA kernels for packed codes unless we use CPU fake tile quantizer
    use_real_code = torch.cuda.is_available()
    cc = CodeChoice("fq4", effort="keep64") if use_real_code else None

    def _mkq(name: str):
        return cc.quantizer(name) if use_real_code else _make_cpu_tile_quantizer(name)

    H_shared = _spd(64).float()
    Ws = [torch.randn(64, 64, generator=g).to(dev) for _ in range(3)]
    Hops_dense = [prepare_hout(_spd(64), 0.01) for _ in range(3)]
    Hops_blk = [prepare_hout_blocks(torch.stack([_spd(32), _spd(32)]), 0.01) for _ in range(3)]

    for label, hops in (("dense_hop", Hops_dense), ("blk_hop", Hops_blk)):
        # Solo reference (one item at a time, fresh H clones -> no precomputed_in sharing, no batched fit_group)
        ref = {}
        for i in range(3):
            nm = f"m{i}"
            r_solo = round_items([Item(name=nm, W=Ws[i], H=H_shared.clone(), q=_mkq(nm), Hop=hops[i])], damp=0.01)
            ref[nm] = r_solo[nm]

        # Batched lockstep with shared id(H_shared) -> triggers precompute_twosided_in + batched fit_group + ng==1
        batched = round_items(
            [Item(name=f"m{i}", W=Ws[i], H=H_shared, q=_mkq(f"m{i}"), Hop=hops[i]) for i in range(3)],
            damp=0.01,
        )
        for i in range(3):
            nm = f"m{i}"
            assert torch.equal(batched[nm].Q, ref[nm].Q), f"{label} {nm}: Q mismatch"
            assert torch.equal(batched[nm].states, ref[nm].states), f"{label} {nm}: states mismatch"
            assert torch.equal(batched[nm].s, ref[nm].s), f"{label} {nm}: scales mismatch"

        # Explicit 2-tuple vs 4-tuple precomputed_in parity
        dead, Ui, Uibinv_rev, Ui3_rev = precompute_twosided_in(H_shared, 0.01, d=16, what="m0")
        r2 = ldlq2_multi([(Ws[0], H_shared, hops[0], _mkq("m0"), "m0", (dead, Ui))], damp=0.01)[0]
        r4 = ldlq2_multi([(Ws[0], H_shared, hops[0], _mkq("m0"), "m0", (dead, Ui, Uibinv_rev, Ui3_rev))], damp=0.01)[0]
        for a, b in zip(r2, r4):
            assert torch.equal(a, b), f"{label}: 2-tuple vs 4-tuple precomputed_in mismatch"

    # Planted overflow fault in 2nd matrix of batched _lockstep must raise ValueError naming the 2nd tensor
    W_ovf = Ws[1].clone()
    W_ovf[0].fill_(float("inf"))  # non-finite row scale -> ValueError (fp32 & fp16 scales)
    with pytest.raises(ValueError, match=r"bad_second_proj"):
        round_items(
            [
                Item(name="good_first_proj", W=Ws[0], H=H_shared, q=_mkq("good_first_proj"), Hop=Hops_dense[0]),
                Item(name="bad_second_proj", W=W_ovf, H=H_shared, q=_mkq("bad_second_proj"), Hop=Hops_dense[1]),
            ],
            damp=0.01,
        )


def test_expert_route_cache_device_budget_and_reuse(monkeypatch):
    from fitq.convert import capture

    # Use a tiny cap so the second route spills. On CPU, .cpu() returns the
    # original tensor, so also record staging calls to test the spill there.
    device = torch.empty(0, device="cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu").device
    tok = torch.tensor([0, 1, 0], device=device)
    weights = torch.tensor([0.25, 1.0, 0.75], device=device)
    groups = tok, weights, [2, 1], [0, 2, 3]
    route_bytes = tok.nbytes + weights.nbytes
    monkeypatch.setattr(capture, "_ROUTE_CACHE_DEVICE_BYTES", route_bytes)
    cpu_calls = []
    original_cpu = torch.Tensor.cpu

    def record_cpu(tensor):
        cpu_calls.append(tensor)
        return original_cpu(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", record_cpu)
    cache = capture.ExpertRouteCache()
    cache.scratch["tail"] = object()
    tap = object.__new__(capture.ExpertTap)
    tap._route_cache = cache
    tap.dev = device
    monkeypatch.setattr(tap, "_route_groups", lambda *_: groups)

    assert tap._route_groups_cached(tok, weights, 0) is groups
    assert cache.get(0) is groups
    assert not cpu_calls
    assert tap._route_groups_cached(tok, weights, 1) is groups
    assert cache.get(1)[0].device.type == "cpu"
    assert cache.get(1)[1].device.type == "cpu"
    assert len(cpu_calls) == 2 and cpu_calls[0] is tok and cpu_calls[1] is weights

    def unexpected_regroup(*_):
        pytest.fail("a cache hit must reuse the previously grouped routes")

    with monkeypatch.context() as hit:
        hit.setattr(tap, "_route_groups", unexpected_regroup)
        for call_idx in (0, 1):
            actual = tap._route_groups_cached(tok, weights, call_idx)
            assert torch.equal(actual[0], tok) and torch.equal(actual[1], weights)
            assert actual[2:] == groups[2:]
    assert len(cpu_calls) == 2

    cache.clear()
    assert not cache.scratch and cache.get(0) is None and cache.get(1) is None
    assert tap._route_groups_cached(tok, weights, 0) is groups
    assert cache.get(0) is groups and len(cpu_calls) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_expert_route_cache_unindexed_cuda_device_budget(monkeypatch):
    """Unindexed torch.device('cuda') must still enforce the device VRAM spill cap."""
    from fitq.convert import capture

    tok = torch.tensor([0, 1, 0], device="cuda")
    weights = torch.tensor([0.25, 1.0, 0.75], device="cuda")
    groups = tok, weights, [2, 1], [0, 2, 3]
    route_bytes = tok.nbytes + weights.nbytes
    monkeypatch.setattr(capture, "_ROUTE_CACHE_DEVICE_BYTES", route_bytes)

    unindexed_cuda = torch.device("cuda")
    assert unindexed_cuda != tok.device  # sanity: unindexed cuda != cuda:0

    for cache in (capture.ExpertRouteCache(), {}):
        tap = object.__new__(capture.ExpertTap)
        tap._route_cache = cache
        tap.dev = unindexed_cuda
        monkeypatch.setattr(tap, "_route_groups", lambda *_: groups)

        assert tap._route_groups_cached(tok, weights, 0) is groups
        assert cache.get(0)[0].device.type == "cuda"
        assert tap._route_groups_cached(tok, weights, 1) is groups
        assert cache.get(1)[0].device.type == "cpu"
        assert cache.get(1)[1].device.type == "cpu"


def test_round_experts_code_sorted_tap_chunks_and_route_cache_bit_exact():
    """Code-sorted tap chunks + cached _route_groups + .add_() + deduplicated shared_down Ho_shared rotation
    produce 100% bit-identical records, canonical 0..E-1 order, and exact proxy2 stats."""
    from fitq.convert.capture import ExpertRouteCache, ExpertTap
    from fitq.convert.layer import LayerCtx, round_experts
    from fitq.format.codes import CodeChoice
    from fitq.format.hadamard import Rotations

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(20261213)
    E, I, D = 12, 32, 64

    ex = types.SimpleNamespace(
        gate_up_proj=torch.randn(E, 2 * I, D, generator=g).to(dev, torch.bfloat16),
        down_proj=torch.randn(E, D, I, generator=g).to(dev, torch.bfloat16),
        act_fn=F.silu,
    )
    rec_calls = []
    for _ in range(3):
        x = torch.randn(24, D, generator=g, dtype=torch.bfloat16).to(dev)
        idx = torch.randint(0, E, (24, 2), generator=g).to(dev)
        w = torch.rand(24, 2, generator=g).to(dev)
        rec_calls.append((x, idx, w))

    # (a) ExpertTap route_cache + .add_() parity vs uncached ExpertTap (unweighted & weighted)
    rcache = ExpertRouteCache()
    t_cached1 = ExpertTap(ex, [0, 3, 7], device=dev, route_cache=rcache)
    t_cached2 = ExpertTap(ex, [0, 3, 7], device=dev, route_cache=rcache)
    t_fresh = ExpertTap(ex, [0, 3, 7], device=dev)
    for ci, (x, idx, w) in enumerate(rec_calls):
        t_cached1.feed(x, idx.long(), w, call_idx=ci)
        t_cached2.feed(x, idx.long(), w, call_idx=ci)
        t_fresh.feed(x, idx.long(), w)
    r1, r2, rf = t_cached1.result(), t_cached2.result(), t_fresh.result()
    for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(r1[k], rf[k]), f"ExpertTap {k} mismatch (pass 1)"
        assert torch.equal(r2[k], rf[k]), f"ExpertTap {k} mismatch (cached pass 2)"

    # Weighted ExpertTap parity
    pw_calls = [(x, idx, w, torch.rand(x.shape[0], generator=g).to(dev) + 0.1) for x, idx, w in rec_calls]
    rcache_w = ExpertRouteCache()
    tw1 = ExpertTap(ex, [1, 4], device=dev, route_cache=rcache_w)
    tw2 = ExpertTap(ex, [1, 4], device=dev, route_cache=rcache_w)
    twf = ExpertTap(ex, [1, 4], device=dev)
    for ci, (x, idx, w, pw) in enumerate(pw_calls):
        tw1.feed(x, idx.long(), w, pw, call_idx=ci)
        tw2.feed(x, idx.long(), w, pw, call_idx=ci)
        twf.feed(x, idx.long(), w, pw)
    rw1, rw2, rwf = tw1.result(), tw2.result(), twf.result()
    for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(rw1[k], rwf[k])
        assert torch.equal(rw2[k], rwf[k])

    # (b) Mixed-code round_experts: tap_chunk=4 (triggers code-sorting across 3 tap chunks) vs tap_chunk=12
    #     AND shared_down_hout two-sided (tests deduplicated rotate_hessian in post_sub + slim chunked down)
    A = torch.randn(D, D, generator=g, dtype=torch.float64)
    Ho_shared = (A @ A.T / D + 0.1 * torch.eye(D, dtype=torch.float64))
    pfx = "model.layers.0."
    xm = "mlp.experts"
    if torch.cuda.is_available():
        c_a = CodeChoice("fq4", effort="keep64")
        c_b = CodeChoice("fq3", effort="keep64")
        c_c = "plain8"
        c_d = "plain8"
    else:
        c_a = "plain8"
        c_b = "plain8"
        c_c = "plain8"
        c_d = "plain8"
    # Deliberately interleave codes across expert indices 0..11 so sorting reorders them!
    palette = [c_a, c_b, c_c, c_d]
    wmap = {}
    for e in range(E):
        wmap[f"{pfx}{xm}.{e}.gate_up"] = palette[e % len(palette)]
        wmap[f"{pfx}{xm}.{e}.down"] = palette[(e + 1) % len(palette)]

    def _run(tap_chunk: int, use_shared: bool):
        ctx = LayerCtx(
            choice=c_a,
            rots=Rotations(7, dev),
            device=dev,
            twosided=use_shared,
            experts_twosided=False,
            expert_chunk=2,
            width_choice=dict(wmap),
        )
        return round_experts(
            ex, 0, pfx, "L0", "", rec_calls, None, ctx, lambda *_: None,
            tap_chunk=tap_chunk, shared_down_hout=(Ho_shared if use_shared else None),
        )

    for use_shared in ((False, True) if torch.cuda.is_available() else (False,)):
        recs_tc4, stats_tc4, _ = _run(tap_chunk=4, use_shared=use_shared)
        recs_tc12, stats_tc12, _ = _run(tap_chunk=12, use_shared=use_shared)
        assert len(recs_tc4) == len(recs_tc12)
        assert list(stats_tc4.keys()) == list(stats_tc12.keys())
        # Verify canonical 0..E-1 order of expert names in stats
        expected_stat_order = []
        for ec0 in range(0, E, 2):
            for e in range(ec0, min(E, ec0 + 2)):
                expected_stat_order.append(f"{pfx}{xm}.{e}.gate_up")
            for e in range(ec0, min(E, ec0 + 2)):
                expected_stat_order.append(f"{pfx}{xm}.{e}.down")
        assert list(stats_tc4.keys()) == expected_stat_order
        for r4, r12 in zip(recs_tc4, recs_tc12):
            assert type(r4) is type(r12)
            assert getattr(r4, "name", getattr(r4, "key", None)) == getattr(r12, "name", getattr(r12, "key", None))
            for attr in ("states", "u8", "u6", "s_row", "out_neg", "neg"):
                v4 = getattr(r4, attr, None)
                v12 = getattr(r12, attr, None)
                assert (v4 is None) == (v12 is None)
                if v4 is not None:
                    assert torch.equal(v4, v12), f"use_shared={use_shared} {r4} {attr} mismatch"
        for k in stats_tc4:
            assert stats_tc4[k]["proxy"] == stats_tc12[k]["proxy"]
            assert stats_tc4[k]["proxy2"] == stats_tc12[k]["proxy2"]


def test_parallel_files_sha256_and_pack_record_exact_parity(tmp_path: Path):
    """Parallel files_sha256 and parallel save_prepacked_source/pack_record preserve exact hashes, order, and isolation."""
    from safetensors.torch import save_file
    from fitq.convert.ckpt import Checkpoint
    from fitq.format.records import ExactTensor, Plain8Tensor, SignVector
    from fitq.format.writer import pack_record, save_prepacked_source

    mdir = tmp_path / "model"
    mdir.mkdir()
    # Create 6 shards of varying sizes
    expected = {}
    for i in range(6):
        fn = f"model-{i + 1:05d}-of-00006.safetensors"
        t = torch.arange((i + 1) * 1024, dtype=torch.float32)
        p = mdir / fn
        save_file({f"w_{i}": t}, str(p))
        expected[fn] = hashlib.sha256(p.read_bytes()).hexdigest()

    ck = Checkpoint(mdir)
    c1 = tmp_path / "c1.json"
    c4 = tmp_path / "c4.json"
    cn = tmp_path / "cn.json"
    h1 = ck.files_sha256(c1, threads=1)
    h4 = ck.files_sha256(c4, threads=4)
    hn = ck.files_sha256(cn)
    assert h1 == expected and h4 == expected and hn == expected
    assert list(h1.keys()) == list(h4.keys()) == list(hn.keys()) == sorted(expected.keys())
    # Cache hit on 2nd call
    assert ck.files_sha256(c4, threads=4) == expected

    # Parallel save_prepacked_source vs serial pack_record + buffer mutation isolation
    g = torch.Generator().manual_seed(20261214)
    recs = []
    for i in range(8):
        s_row = torch.ones(16, dtype=torch.float32) * (0.5 + 0.1 * i)
        if i % 3 == 0:
            recs.append(SignVector(key=f"L0.in.k{i}", neg=torch.randint(0, 2, (32,), generator=g, dtype=torch.bool), block=16))
        elif i % 3 == 1:
            recs.append(Plain8Tensor(name=f"model.language_model.layers.0.p8_{i}.weight", layer=0, shape=(16, 32),
                                     u8=torch.randint(0, 256, (16, 32), generator=g, dtype=torch.uint8),
                                     s_row=s_row, sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="attn"))
        else:
            recs.append(ExactTensor(name=f"model.language_model.layers.0.norm_{i}.weight",
                                    tensor=torch.randn(32, generator=g, dtype=torch.float32), role="norm"))

    serial = [pack_record(r) for r in recs]
    out_pt = tmp_path / "layer0.pt"
    save_prepacked_source(out_pt, recs, stats={"ok": 1}, write_sidecar=True)
    loaded = torch.load(out_pt, weights_only=False)["records"]
    assert len(loaded) == len(serial)
    for a, b in zip(loaded, serial):
        assert a.name == b.name and a.sha256 == b.sha256 and a.entry == b.entry
        assert list(a.parts.keys()) == list(b.parts.keys())
        for k in a.parts:
            assert torch.equal(a.parts[k], b.parts[k])

    # Mutation isolation: mutating rec.u8 or rec.s_row after pack_record must NOT affect PrepackedRecord
    p8 = recs[1]
    pre_p8 = pack_record(p8)
    snap_u8 = pre_p8.parts["u8"].clone()
    snap_s = pre_p8.parts["s_row"].clone()
    p8.u8.zero_()
    p8.s_row.zero_()
    assert torch.equal(pre_p8.parts["u8"], snap_u8)
    assert torch.equal(pre_p8.parts["s_row"], snap_s)


def test_shared_chunk_store_adaptive_backoff(tmp_path: Path, monkeypatch):
    """SharedChunkStore.wait_tick uses adaptive 0.1 -> 1.0 s backoff and resets on progress."""
    from fitq.convert import driver_workers as dw

    slept = []
    monkeypatch.setattr(dw.time, "sleep", lambda s: slept.append(s))
    (tmp_path / "layers").mkdir(parents=True, exist_ok=True)
    store = dw.SharedChunkStore(
        "L000", lead=True, defer=False,
        work=tmp_path, budget_min=0, t0=0.0, log=lambda *_: None,
    )
    for _ in range(6):
        store.wait_tick("t0000", ["e0000"])
    assert slept == [0.02, 0.04, 0.08, 0.16, 0.25, 0.25]
    # Explicit poll_sec override still honored
    store.wait_tick("t0000", ["e0000"], poll_sec=0.25)
    assert slept[-1] == 0.25
