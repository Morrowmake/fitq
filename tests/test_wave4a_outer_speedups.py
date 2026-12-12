# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit, bit-exactness, and planted-fault RED control tests for Wave 4A outer-loop,
batching, two-sided, and multi-GPU pipeline speedups."""
from __future__ import annotations

import os
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def _make_cpu_tile_quantizer(name: str = "t.weight"):
    from fitq.convert.trellis import _TileTrellisQuantizer

    class _FakeCode:
        V = 4
        kS = 8
        is_split = False

        def encode(self, X, tailbite=True):
            return torch.zeros(X.shape[0], X.shape[1], dtype=torch.int64, device=X.device)

        def decode(self, st):
            return torch.ones(st.shape[0], st.shape[1], 4, dtype=torch.float32, device=st.device)

        def bp_bytes_per_seq(self, n):
            return max(1, n * 64)

    class _TestTileQ(_TileTrellisQuantizer):
        _batch_key = ("_wave4a_fake_tile",)

        def _make_code(self, device):
            return _FakeCode()

    return _TestTileQ(name)


def _make_spd(n: int, seed: int, device: str | torch.device = "cpu", dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float64)
    H = (A @ A.T) / n + 0.25 * torch.eye(n, dtype=torch.float64)
    return (0.5 * (H + H.T)).to(device=device, dtype=dtype)


def test_trellis_zero_copy_and_zero_fp64_when_clean_with_planted_fault_red(monkeypatch):
    """Zero-copy single-chunk encode/decode, zero FP64 casts in scale_floor_amp when floored_nz is
    all-False (one-sided AND two-sided batched), and planted tiny-row faults still raise RED."""
    from fitq.convert import trellis as tr_mod
    from fitq.convert.enc import pmvit
    from fitq.convert.twosided import Item, prepare_hout, round_items
    from fitq.format.codes import CodeChoice

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.type == "cuda"
    cc = CodeChoice("t4", effort="keep64", snapshot="1.0") if use_cuda else None

    def _mkq(name: str):
        return cc.quantizer(name) if use_cuda else _make_cpu_tile_quantizer(name)

    g = torch.Generator(device="cpu").manual_seed(20261210)
    W1 = torch.randn(64, 64, generator=g).to(dev)
    W2 = torch.randn(64, 64, generator=g).to(dev)
    H = _make_spd(64, seed=1, device=dev, dtype=torch.float32)
    Ho1 = prepare_hout(_make_spd(64, seed=2, device=dev), 0.01)
    Ho2 = prepare_hout(_make_spd(64, seed=3, device=dev), 0.01)

    # Spy on _compute_amp_fp64: MUST be called 0 times when no rows are scale-floored!
    amp_fp64_calls = []
    orig_amp = tr_mod._compute_amp_fp64

    def spy_amp(*args, **kwargs):
        amp_fp64_calls.append(1)
        return orig_amp(*args, **kwargs)

    monkeypatch.setattr(tr_mod, "_compute_amp_fp64", spy_amp)

    # (a) One-sided deferred quantize_many: 0 FP64 amp calls on clean matrices
    q1, q2 = _mkq("clean1"), _mkq("clean2")
    q1.fit(W1, None)
    q2.fit(W2, None)
    with pmvit.deferred_status(every=32) as dctx:
        q1.fit_group(W1, 0)
        q2.fit_group(W2, 0)
        for col in (0, 16, 32, 48):
            type(q1).quantize_many([q1, q2], [W1[:, col:col + 16], W2[:, col:col + 16]], [col, col])
        assert dctx.flushes == 0
    assert len(amp_fp64_calls) == 0, f"expected 0 FP64 amp checks on clean one-sided batch, got {len(amp_fp64_calls)}"

    # (b) Two-sided lockstep with AsyncAmpGuard: 0 FP64 amp calls on clean matrices
    res_clean = round_items(
        [
            Item(name="ts1", W=W1, H=H, q=_mkq("ts1"), Hop=Ho1),
            Item(name="ts2", W=W2, H=H, q=_mkq("ts2"), Hop=Ho2),
        ],
        damp=0.01,
    )
    assert len(res_clean) == 2
    assert len(amp_fp64_calls) == 0, f"expected 0 FP64 amp checks on clean two-sided batch, got {len(amp_fp64_calls)}"

    # (c) Planted-fault RED control: tiny 1e-7 non-zero row in row-block 0 (s=0 -> Fg=0) of 2nd matrix MUST raise!
    W_bad = W2.clone()
    W_bad[3].zero_()
    W_bad[3, 0] = 1e-7
    amp_fp64_calls.clear()
    with pytest.raises(ValueError, match=r"guilty_ts_proj"):
        round_items(
            [
                Item(name="ok_ts_proj", W=W1, H=H, q=_make_cpu_tile_quantizer("ok_ts_proj"), Hop=Ho1),
                Item(name="guilty_ts_proj", W=W_bad, H=H, q=_make_cpu_tile_quantizer("guilty_ts_proj"), Hop=Ho2),
            ],
            damp=0.01,
        )
    assert len(amp_fp64_calls) >= 1, "planted floored row must trigger exact FP64 amp check"


def test_adaptive_pipe_groups_and_sibling_dense_pairing(monkeypatch):
    """Adaptive PIPE_GROUPS keeps ng=1 when peak_tiles < 1024; _partition_pipe_groups keeps
    sibling identical-shape dense projections (gate_proj + up_proj) in the SAME group."""
    from fitq.convert import twosided as ts

    # 0. Default PIPE_GROUPS is 1 (fused kernels saturate SMs better without halving batch sizes)
    assert ts.PIPE_GROUPS == 1

    # 1. _partition_pipe_groups: gate_proj + up_proj share input H (sk=100) and shape (10240, 2560)
    def _fake_job(name: str, m: int, n: int):
        return types.SimpleNamespace(
            name=name, m=m, n=n, R=m // 16, C=n // 16,
            W=types.SimpleNamespace(numel=lambda m=m, n=n: m * n),
        )

    jobs = [
        _fake_job("q_proj", 4096, 2560),
        _fake_job("k_proj", 1024, 2560),
        _fake_job("v_proj", 1024, 2560),
        _fake_job("o_proj", 2560, 4096),
        _fake_job("gate_proj", 10240, 2560),
        _fake_job("up_proj", 10240, 2560),
        _fake_job("down_proj", 2560, 10240),
    ]
    # q/k/v share sk=1; gate/up share sk=2; o/down are solo
    shared_keys = [1, 1, 1, None, 2, 2, None]
    groups = ts._partition_pipe_groups(jobs, 2, shared_keys)
    assert len(groups) == 2
    g_names = [{j.name for j in g} for g in groups]
    assert any({"gate_proj", "up_proj"}.issubset(s) for s in g_names), f"gate_proj & up_proj split across {g_names}"
    assert any({"k_proj", "v_proj"}.issubset(s) for s in g_names), f"k_proj & v_proj split across {g_names}"

    # Planted-fault RED control: dropping shared_keys splits gate_proj and up_proj into separate bins!
    bad_groups = ts._partition_pipe_groups(jobs, 2, [None] * len(jobs))
    bad_names = [{j.name for j in g} for g in bad_groups]
    assert not any({"gate_proj", "up_proj"}.issubset(s) for s in bad_names), "RED control failed"

    # 2. Adaptive PIPE_GROUPS threshold: small two-sided batch (peak_tiles < 1024) stays single-stream
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipelined_called = []
    orig_pipe = ts._pipelined
    monkeypatch.setattr(ts, "_pipelined", lambda *a, **kw: (pipelined_called.append(1), orig_pipe(*a, **kw))[1])
    monkeypatch.setattr(ts, "PIPE_GROUPS", 2)
    g = torch.Generator(device="cpu").manual_seed(42)
    H = _make_spd(32, seed=4, device=dev, dtype=torch.float32)
    Ho = ts.prepare_hout(_make_spd(32, seed=5, device=dev), 0.01)
    specs = [
        (torch.randn(32, 32, generator=g).to(dev), H, Ho, _make_cpu_tile_quantizer(f"s{i}"), f"s{i}")
        for i in range(4)
    ]
    ts.ldlq2_multi(specs, damp=0.01)
    assert len(pipelined_called) == 0, "small peak_tiles=8 (< 1024) must not split across PIPE_GROUPS=2"


def test_twosided_and_onesided_lockstep_0bit_exact(monkeypatch):
    """Two-sided lockstep (PIPE_GROUPS=1 with AsyncAmpGuard) and one-sided lockstep (uniform-shape
    batched tile/untile + zero-copy encode/decode) are 0-bit identical to solo round_items."""
    from fitq.convert import twosided as ts
    from fitq.convert.twosided import Item, prepare_hout, round_items
    from fitq.format.codes import CodeChoice

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.type == "cuda"
    cc = CodeChoice("t4", effort="keep64", snapshot="1.0") if use_cuda else None

    def _mkq(name: str):
        return cc.quantizer(name) if use_cuda else _make_cpu_tile_quantizer(name)

    g = torch.Generator(device="cpu").manual_seed(20261215)
    m, n = (256, 256) if use_cuda else (64, 64)
    K = 3
    Ws = [torch.randn(m, n, generator=g).to(dev) for _ in range(K)]
    Hs = [_make_spd(n, seed=10 + i, device=dev, dtype=torch.float32) for i in range(K)]
    Hos = [prepare_hout(_make_spd(m, seed=20 + i, device=dev), 0.1) for i in range(K)]

    # Two-sided solo reference vs lockstep PIPE_GROUPS=1
    ref_two = {
        f"m{i}": round_items([Item(name=f"m{i}", W=Ws[i], H=Hs[i], q=_mkq(f"m{i}"), Hop=Hos[i].clone())], damp=0.01)[f"m{i}"]
        for i in range(K)
    }
    monkeypatch.setattr(ts, "PIPE_GROUPS", 1)
    bat_two = round_items(
        [Item(name=f"m{i}", W=Ws[i], H=Hs[i], q=_mkq(f"m{i}"), Hop=Hos[i].clone()) for i in range(K)],
        damp=0.01,
    )
    for i in range(K):
        nm = f"m{i}"
        assert torch.equal(bat_two[nm].Q, ref_two[nm].Q), f"two-sided {nm}: Q differs"
        assert torch.equal(bat_two[nm].states, ref_two[nm].states), f"two-sided {nm}: states differ"
        assert torch.equal(bat_two[nm].s, ref_two[nm].s), f"two-sided {nm}: s differs"

    # One-sided solo reference vs lockstep quantize_many (uniform-shape batched tile/untile + zero-copy)
    ref_one = {
        f"o{i}": round_items([Item(name=f"o{i}", W=Ws[i], H=Hs[i], q=_mkq(f"o{i}"))], damp=0.01)[f"o{i}"]
        for i in range(K)
    }
    bat_one = round_items(
        [Item(name=f"o{i}", W=Ws[i], H=Hs[i], q=_mkq(f"o{i}")) for i in range(K)],
        damp=0.01,
    )
    for i in range(K):
        nm = f"o{i}"
        assert torch.equal(bat_one[nm].Q, ref_one[nm].Q), f"one-sided {nm}: Q differs"
        assert torch.equal(bat_one[nm].states, ref_one[nm].states), f"one-sided {nm}: states differ"
        assert torch.equal(bat_one[nm].s, ref_one[nm].s), f"one-sided {nm}: s differs"


def test_code_homogeneous_lpt_tap_chunks_and_uncapped_shared_down_batch(monkeypatch):
    """plan_expert_tap_chunks produces code-pure LPT-ordered chunks on mixed-width MoE,
    and _max_shared_down_expert_batch uncaps above 32 on 64 GiB GPUs."""
    from fitq.convert import layer as fq_layer
    from fitq.convert.layer import LayerCtx, _max_shared_down_expert_batch, plan_expert_tap_chunks
    from fitq.format.codes import CodeChoice, resolve_effort
    from fitq.format.hadamard import Rotations

    pfx, xm = "model.layers.0.", "mlp.experts"
    palette = [
        CodeChoice("t2", effort=resolve_effort("t2", "2x"), snapshot="1.0"),
        CodeChoice("t2p5", effort=resolve_effort("t2p5", "2x"), snapshot="1.0"),
        CodeChoice("t3", effort="keep512", snapshot="1.0"),
        CodeChoice("t3p5", effort="keep512", snapshot="1.0"),
        CodeChoice("t4", effort="keep512", snapshot="1.0"),
        CodeChoice("t5", effort="keep512", snapshot="1.0"),
    ]
    E = 64
    wmap = {}
    for e in range(E):
        c = palette[e % len(palette)]
        wmap[f"{pfx}{xm}.{e}.gate_up"] = c
        wmap[f"{pfx}{xm}.{e}.down"] = c

    ctx = LayerCtx(choice=palette[4], rots=Rotations(0, "cpu"), device="cpu", expert_chunk=8, width_choice=wmap)
    plans = plan_expert_tap_chunks(E, tap_chunk=16, expert_chunk=8, ctx=ctx, pfx=pfx, xm=xm)
    # 6 code buckets (11, 11, 11, 11, 10, 10) -> 6 code-pure tap chunks, zero mixing!
    assert len(plans) == 6
    all_e = [e for _, es, _ in plans for e in es]
    assert sorted(all_e) == list(range(E))
    chunk_codes = []
    for _c0, es, _ks in plans:
        names = {ctx.choice_of("experts", f"{pfx}{xm}.{e}.gate_up").name for e in es}
        assert len(names) == 1, f"tap chunk mixed codes: {names}"
        chunk_codes.append(next(iter(names)))
    # LPT order: heaviest t2 first, t2p5 second!
    assert chunk_codes[0] == "t2"
    assert chunk_codes[1] == "t2p5"

    # Uniform code preserves exact legacy chunk offsets & keys
    ctx_uni = LayerCtx(choice=palette[4], rots=Rotations(0, "cpu"), device="cpu", expert_chunk=8)
    plans_uni = plan_expert_tap_chunks(E, tap_chunk=16, expert_chunk=8, ctx=ctx_uni, pfx=pfx, xm=xm)
    assert [c0 for c0, _, _ in plans_uni] == [0, 16, 32, 48]
    assert [k for _, _, ks in plans_uni for k in ks] == [f"e{e:04d}" for e in range(0, E, 8)]

    # Uncapped _max_shared_down_expert_batch on simulated 64 GiB GPU returns >= 64 (was capped at 32!)
    monkeypatch.setattr(fq_layer, "_cuda_avail_vram_bytes", lambda _d: 55 * (1 << 30))
    batch_q38 = _max_shared_down_expert_batch(512, 2560, torch.device("cuda:0"))
    batch_q4 = _max_shared_down_expert_batch(512, 2048, torch.device("cuda:0"))
    assert batch_q38 >= 64, f"expected >= 64 on 64 GiB for Qwen3.8, got {batch_q38}"
    assert batch_q4 >= 64, f"expected >= 64 on 64 GiB for Qwen4, got {batch_q4}"


def test_orthogonal_invariance_proxy2_matches_rotated_basis():
    """Original-basis proxy_errors matches rotated-basis proxy2 within < 1e-5 without storing rotated Ho."""
    from fitq.convert.rounding import proxy_error, proxy_errors
    from fitq.convert.twosided import proxy2
    from fitq.format.hadamard import Rotations, rotate_hessian, rotate_weight

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device="cpu").manual_seed(20261216)
    m, n = 128, 64
    W = torch.randn(m, n, generator=g).to(dev)
    Q = W + 0.05 * torch.randn(m, n, generator=g).to(dev)
    H = _make_spd(n, seed=31, device=dev, dtype=torch.float32)
    Ho = _make_spd(m, seed=32, device=dev, dtype=torch.float32)
    rots = Rotations(7, dev)
    U = rots.get("L0.in.x", n)
    V = rots.get("L0.out.x", m)

    Wr = rotate_weight(W, U, V)
    Qr = rotate_weight(Q, U, V)
    Hr = rotate_hessian(H, U)
    Hoq = rotate_hessian(Ho, V)
    p2_rot = proxy2(Wr, Qr, Hr, Hoq / torch.diagonal(Hoq).mean().clamp_min(1e-30))
    Ho_norm = Ho / torch.diagonal(Ho).mean().clamp_min(1e-30)
    p1_new, p2_new = proxy_errors(W, Q, H, Ho_norm)
    assert p1_new == proxy_error(W, Q, H)
    assert abs(p2_new - p2_rot) / max(abs(p2_rot), 1e-30) < 1e-5


def test_pipeline_wait_no_hol_blocking_and_spilled_verified_and_plain_row_separable(tmp_path: Path, monkeypatch):
    """pipeline_wait avoids HOL blocking; _compute_moe_pipeline_depth scales to max(3, len(gpus));
    SpilledCalls._verified persists across load_calls() while still catching corruption RED;
    Plain8/Plain6Quantizer.row_separable is True and stacks bit-identically."""
    from fitq import quantize as fq_q
    from fitq.convert import capture as cap
    from fitq.convert.quantizers import Plain6Quantizer, Plain8Quantizer
    from fitq.convert.runtime.workers import pipeline_wait
    from fitq.convert.twosided import Item, round_items

    # 1. pipeline_wait: layer 0 held by worker (work(0)->False), layer 1 has open chunk -> 0 idle() calls!
    pending = [0, 1, 2]
    open_work = {0: 0, 1: 1, 2: 0}
    worked = []
    idled = []

    def work(j):
        if open_work[j] > 0:
            open_work[j] -= 1
            worked.append(j)
            return True
        return False

    def assemble(j):
        if j == 1 and open_work[1] == 0 and j in pending:
            pending.remove(j)

    def idle():
        idled.append(1)
        raise AssertionError("pipeline_wait must NOT idle while layer 1 has open work!")

    pipeline_wait(pending, 3, work, assemble, idle)
    assert worked == [1]
    assert idled == []
    assert pending == [0, 2]

    # 2. _compute_moe_pipeline_depth & plan_signature invariance to --pipeline
    assert fq_q._compute_moe_pipeline_depth(2, tmp_path, n_rows=256, seq_len=2048, hidden_size=2048, free_bytes_override=500 << 30) == 3
    assert fq_q._compute_moe_pipeline_depth(4, tmp_path, n_rows=256, seq_len=2048, hidden_size=2048, free_bytes_override=500 << 30) == 4
    assert fq_q._compute_moe_pipeline_depth(8, tmp_path, n_rows=256, seq_len=2048, hidden_size=2048, free_bytes_override=2 << 30) == 2
    st_p2 = {"name": "convert", "module": "fitq.convert.driver", "argv": ["--bits", "4"],
             "multi_gpu": {"lead": {"argv": ["--bits", "4", "--pipeline", "2"]}}}
    st_p4 = {"name": "convert", "module": "fitq.convert.driver", "argv": ["--bits", "4"],
             "multi_gpu": {"lead": {"argv": ["--bits", "4", "--pipeline", "4"]}}}
    assert fq_q._normalize_stage_for_signature(st_p2) == fq_q._normalize_stage_for_signature(st_p4)

    # 3. SpilledCalls._verified persists across fresh load_calls() AND catches planted disk corruption RED!
    sdir = tmp_path / "spill"
    sdir.mkdir()
    sc = cap.SpilledCalls(sdir)
    call_t = (torch.randn(4, 8), torch.zeros(4, 2, dtype=torch.int32), torch.ones(4, 2))
    sc.append(call_t, behind=False)
    idx_p = tmp_path / "L000.calls.pt"
    sc.write_index(idx_p)

    dig_calls = []
    orig_dig = cap.shard_digest
    monkeypatch.setattr(cap, "shard_digest", lambda *a, **kw: (dig_calls.append(1), orig_dig(*a, **kw))[1])

    sc1 = cap.load_calls(idx_p)
    assert len(list(sc1)) == 1
    assert len(dig_calls) == 1  # verified once on first read
    sc2 = cap.load_calls(idx_p)
    assert len(list(sc2)) == 1
    assert len(dig_calls) == 1  # persisted across load_calls -> 0 extra hashes!

    # Planted corruption RED control: flipping a byte in shard file invalidates stat cache & raises RuntimeError!
    shard_p = sdir / sc1.shards[0]["file"]
    raw = bytearray(shard_p.read_bytes())
    raw[-1] ^= 0xFF
    shard_p.write_bytes(bytes(raw))
    os.utime(shard_p, ns=(shard_p.stat().st_atime_ns, shard_p.stat().st_mtime_ns + 1_000_000))
    sc3 = cap.load_calls(idx_p)
    with pytest.raises(RuntimeError, match="differs from its index entry"):
        list(sc3)

    # 4. Plain8Quantizer / Plain6Quantizer row_separable == True and bit-exact stacking
    assert Plain8Quantizer.row_separable is True
    assert Plain6Quantizer.row_separable is True
    g = torch.Generator(device="cpu").manual_seed(99)
    H = _make_spd(32, seed=77, dtype=torch.float32)
    W_a = torch.randn(16, 32, generator=g)
    W_b = torch.randn(16, 32, generator=g)
    for cls in (Plain8Quantizer, Plain6Quantizer):
        r_solo = {
            "a": round_items([Item("a", W_a, H, cls("a"))], damp=0.01)["a"],
            "b": round_items([Item("b", W_b, H, cls("b"))], damp=0.01)["b"],
        }
        r_grp = round_items(
            [Item("a", W_a, H, cls("a"), group="g0"), Item("b", W_b, H, cls("b"), group="g0")],
            damp=0.01,
        )
        for k in ("a", "b"):
            assert torch.equal(r_grp[k].u8, r_solo[k].u8)
            assert torch.equal(r_grp[k].s, r_solo[k].s)
            assert torch.equal(r_grp[k].Q, r_solo[k].Q)

    # 5. driver.py & driver_workers.py pass min_free_gib=16.0 to per-layer/per-task free_cuda_mem
    root = Path(__file__).resolve().parents[1]
    drv_src = (root / "fitq" / "convert" / "driver.py").read_text(encoding="utf-8")
    dw_src = (root / "fitq" / "convert" / "driver_workers.py").read_text(encoding="utf-8")
    assert drv_src.count("min_free_gib=16.0") >= 2
    assert dw_src.count("min_free_gib=16.0") >= 4


def test_onesided_reuses_packed_scales_until_job_exit(monkeypatch):
    """One scale pack per live set, even if the fused encoder declines every block."""
    from fitq.convert.twosided import Item, round_items

    g = torch.Generator().manual_seed(20261212)
    jobs = []
    for i, n in enumerate((64, 32, 64)):
        name = f"w{i}"
        q = _make_cpu_tile_quantizer(name)
        code = q._make_code("cpu")
        code.ldlq_fused_ok = lambda x: False
        q._make_code = lambda device, code=code: code
        jobs.append(Item(name, torch.randn(32, n, generator=g), _make_spd(n, i), q))
    refs = [round_items([Item(j.name, j.W, j.H, _make_cpu_tile_quantizer(j.name))], 0.01)[j.name]
            for j in jobs]

    packs, stacks = [], []
    cat, stack = torch.cat, torch.stack

    def count_cat(xs, *args, **kwargs):
        if xs[0].shape == (32, 1) and xs[0].dtype == torch.float32:
            packs.append(len(xs))
        return cat(xs, *args, **kwargs)

    def count_stack(xs, *args, **kwargs):
        if xs[0].shape == (32, 16):
            stacks.append(len(xs))
        return stack(xs, *args, **kwargs)

    monkeypatch.setattr(torch, "cat", count_cat)
    monkeypatch.setattr(torch, "stack", count_stack)
    results = round_items(jobs, 0.01)
    assert packs == [3, 2]
    assert stacks == [3, 3, 2, 2]
    for j, ref in zip(jobs, refs):
        got = results[j.name]
        assert torch.equal(got.Q, ref.Q)
        assert torch.equal(got.s, ref.s)
        assert torch.equal(got.states, ref.states)


def test_lockstep_scales_refit_and_reorder():
    from fitq.convert.trellis import _LockstepScales

    g = torch.Generator().manual_seed(20261212)
    qs = [_make_cpu_tile_quantizer(f"w{i}") for i in range(2)]
    for q, rows in zip(qs, (32, 16)):
        q.fit_group(torch.randn(rows, 64, generator=g), 0)

    cache = _LockstepScales()
    first = cache.get(qs)
    assert cache.get(qs) is first
    qs[1].fit_group(torch.randn(16, 64, generator=g), 0)
    assert torch.equal(cache.get(qs), torch.cat([q.s for q in qs]))
    assert torch.equal(cache.get(qs[::-1]), torch.cat([q.s for q in qs[::-1]]))
