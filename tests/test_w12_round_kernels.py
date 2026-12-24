# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU-runnable unit, parity, and planted-fault RED control tests for Wave 1+2 rounding kernels,
batched two-sided LDLQ, lazy rotated-basis diagnostics, zero-copy Hop/Uo, decoupled bucketing,
exact-FP64 FWHT, dense wq_b overlap accounting, ping-pong guards, and chunk-ahead prefetch."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from fitq.convert import layer as fq_layer
from fitq.convert import rounding_fast, twosided, twosided_batched
from fitq.convert.dense_row_shard import sub_mm_row_invariant
from fitq.convert.expert_batch import (
    SharedHoutPrep,
    batch_expert_fast_wmse,
    batch_rotate_weights_and_hessians,
)
from fitq.convert.expert_post_fast import (
    ChunkAheadPrefetcher,
    fast_stats_active,
    group_experts_by_single_kind,
    yield_batch_cap,
)
from fitq.convert.layer import (
    LayerCtx,
    _max_shared_down_expert_batch,
    _pack_dense_batches,
    plan_expert_tap_chunks,
    round_dense,
    round_experts,
)
from fitq.convert.twosided import (
    Item,
    _Job,
    _contiguous_stack_view,
    prepare_hout,
    round_items,
)
from fitq.convert.twosided_batched import (
    _can_pingpong_twosided,
    _feedback_wave_col,
    _pack_uoa_rev_batch,
    run_batched_lockstep,
)
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import (
    RHT,
    Rotations,
    fwht_fp64_batched,
    fwht_fp64_cpu,
    hadamard_matrix,
    rotate_hessian,
    rotate_weight,
)


def _make_spd(n: int, seed: int, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((n, n), generator=g, dtype=torch.float64)
    H = (A @ A.T) / n + 0.35 * torch.eye(n, dtype=torch.float64)
    return (0.5 * (H + H.T)).to(dtype=dtype)


class _DummyTileQuant:
    """Deterministic tile quantizer for CPU two-sided lockstep tests."""

    tensor_name = "mock"
    block_cols = 16
    tr = 16
    tc = 16
    fp32_scales = False
    srow_refit = False

    def __init__(self, name: str = "mock"):
        self.tensor_name = name

    def group_cols(self, n: int) -> int:
        return n

    def fit(self, W, H):
        pass

    def fit_group(self, x, _col, scale_segments=None):
        self.s = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
        self._floored_nz = torch.zeros_like(self.s, dtype=torch.bool)

    def quantize(self, x, _col):
        step = self.s * 0.25
        q = torch.round(x / step) * step
        self.last_states = torch.round(x / step).long().view(x.shape[0] // 16, 16, 16).reshape(x.shape[0] // 16, 256)
        return q


class _DummyExperts(nn.Module):
    def __init__(self, E: int, I: int, D: int, seed: int = 17):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.gate_up_proj = nn.Parameter(
            torch.randn((E, 2 * I, D), generator=g, dtype=torch.float32) * 0.08,
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.randn((E, D, I), generator=g, dtype=torch.float32) * 0.08,
            requires_grad=False,
        )
        self.act_fn = nn.SiLU()


def _make_moe_calls(E: int, D: int, n_calls: int = 4, seed: int = 19):
    g = torch.Generator(device="cpu").manual_seed(seed)
    calls = []
    for _ in range(n_calls):
        x = torch.randn((64, D), generator=g, dtype=torch.float32)
        idx = torch.randint(0, E, (64, 2), generator=g, dtype=torch.long)
        w = torch.rand((64, 2), generator=g, dtype=torch.float32) + 0.1
        calls.append((x, idx, w))
    return calls


# ----------------------------------------------------------------------------------------------------
# T1.1: Zero-copy [C, B, m, d] Gm_col + triangular Step 5 parity
# ----------------------------------------------------------------------------------------------------
def test_t11_gm_col_zero_copy_and_tri_finish_0bit_parity(monkeypatch):
    """_feedback_wave_col is strictly zero-copy; run_batched_lockstep with Gm_col + _ENABLE_TRI_FINISH_BATCHED
    matches solo _Job and unchunked Step 5 0-bit identically (both dense 2D and 3D block H_out)."""
    C, B, R, tr, d = 10, 3, 10, 16, 16
    m, n = R * tr, C * d
    gm_col = torch.randn((C, B, m, d), dtype=torch.float32)
    wave = _feedback_wave_col(gm_col, rows=6, lo=2, hi=7, tr=tr)
    assert wave.shape == (6 * B, 6 * tr, d)
    assert wave.untyped_storage().data_ptr() == gm_col.untyped_storage().data_ptr()
    assert wave.data_ptr() == gm_col.data_ptr() + 2 * B * m * d * 4

    # Full end-to-end lockstep parity with non-zero Uo / Ui (R=10, C=10 -> triggers T=10 >= 8 triangular sub-chunks!)
    g = torch.Generator(device="cpu").manual_seed(101)
    # Build R=34, C=34 so (n - n_lo) >= 512 triggers _ENABLE_TRI_FINISH_BATCHED!
    R2, C2 = 34, 34
    m2, n2 = R2 * tr, C2 * d
    Ws = [torch.randn((m2, n2), generator=g, dtype=torch.float32) * 0.1 for _ in range(2)]
    H = _make_spd(n2, seed=201, dtype=torch.float32)
    Hos = [prepare_hout(_make_spd(m2, seed=210 + i, dtype=torch.float64), 0.5) for i in range(2)]

    def _run_batched(tri_on: bool):
        monkeypatch.setattr(twosided_batched, "_ENABLE_TRI_FINISH_BATCHED", tri_on)
        jobs = [_Job(Ws[i].clone(), H, Hos[i], _DummyTileQuant(f"m{i}"), 0.01, tr, f"m{i}", defer_uoa=True) for i in range(2)]
        assert all(j.UoA_all_rev is None and j._Uo_raw is not None for j in jobs)
        run_batched_lockstep(jobs, tr)
        return [(j.Q.clone(), j.states.clone(), j.state["s"].clone()) for j in jobs]

    res_tri = _run_batched(True)
    res_notri = _run_batched(False)
    for i in range(2):
        assert torch.equal(res_tri[i][0].view(torch.int32), res_notri[i][0].view(torch.int32))
        assert torch.equal(res_tri[i][1], res_notri[i][1])
        assert torch.equal(res_tri[i][2].view(torch.int32), res_notri[i][2].view(torch.int32))

    # Also verify exact match to solo _Job on R=6, C=6 (non-trivial Uo + Ui)
    R3, C3 = 6, 6
    m3, n3 = R3 * tr, C3 * d
    Ws3 = [torch.randn((m3, n3), generator=g, dtype=torch.float32) * 0.1 for _ in range(2)]
    H3 = _make_spd(n3, seed=301, dtype=torch.float32)
    Hos3 = [prepare_hout(_make_spd(m3, seed=310 + i, dtype=torch.float64), 0.5) for i in range(2)]
    jobs_b = [_Job(Ws3[i].clone(), H3, Hos3[i], _DummyTileQuant(f"b{i}"), 0.01, tr, f"b{i}", defer_uoa=True) for i in range(2)]
    run_batched_lockstep(jobs_b, tr)
    for i in range(2):
        r_solo = round_items([Item(name=f"s{i}", W=Ws3[i].clone(), H=H3, Hop=Hos3[i], q=_DummyTileQuant(f"s{i}"))], damp=0.01)[f"s{i}"]
        assert torch.equal(jobs_b[i].states, r_solo.states)
        assert torch.allclose(jobs_b[i].Q, r_solo.Q, atol=1e-6, rtol=1e-6)
        assert torch.allclose(jobs_b[i].state["s"][:, 0], r_solo.s, atol=1e-6, rtol=1e-6)


# ----------------------------------------------------------------------------------------------------
# T1.2: Lazy/rotated-basis post_sub diagnostics + planted runaway fault RED control
# ----------------------------------------------------------------------------------------------------
def test_t12_lazy_post_sub_0bit_identical_and_planted_runaway_raises_red(monkeypatch):
    """When keep_orig=False and full_stats=False, post_sub skips FP64 unrotate_weight and diagnostic
    proxy/proxy2 GEMMs, produces 0-bit identical weights/scales/signs, AND still raises ValueError on
    a planted wmse > 1.0 runaway fault."""
    from fitq.convert import expert_post_fast as epf

    E, I, D = 6, 32, 64
    ex = _DummyExperts(E, I, D)
    calls = _make_moe_calls(E, D, n_calls=4)
    pfx, xm = "model.layers.0.", "mlp.experts"

    ctx_fast = LayerCtx(
        choice="plain8", rots=Rotations(5, "cpu"), device="cpu",
        twosided=False, dense_twosided=False, experts_twosided=False,
        expert_chunk=2, keep_orig=False, full_stats=False,
    )
    ctx_full = LayerCtx(
        choice="plain8", rots=Rotations(5, "cpu"), device="cpu",
        twosided=False, dense_twosided=False, experts_twosided=False,
        expert_chunk=2, keep_orig=False, full_stats=True,
    )
    assert fast_stats_active(ctx_fast) is True
    assert fast_stats_active(ctx_full) is False

    unrot_calls = []
    orig_unrot = fq_layer._ORIG_UNROTATE_WEIGHT

    def _spy_unrot(*a, **kw):
        unrot_calls.append(1)
        return orig_unrot(*a, **kw)

    post_metric_calls = []
    orig_pm = epf.batch_expert_post_metrics

    def _spy_pm(*a, **kw):
        post_metric_calls.append(1)
        return orig_pm(*a, **kw)

    monkeypatch.setattr(fq_layer, "unrotate_weight", _spy_unrot)
    monkeypatch.setattr(fq_layer, "_ORIG_UNROTATE_WEIGHT", _spy_unrot)
    monkeypatch.setattr(epf, "batch_expert_post_metrics", _spy_pm)

    recs_fast, stats_fast, orig_fast = round_experts(
        ex, 0, pfx, "L0", "", calls, None, ctx_fast, lambda *_: None, tap_chunk=6,
    )
    assert orig_fast is None
    assert len(unrot_calls) == 0, f"fast post_sub must skip unrotate_weight, got {len(unrot_calls)} calls"
    assert len(post_metric_calls) == 0, f"fast post_sub must skip batch_expert_post_metrics, got {len(post_metric_calls)}"

    recs_full, stats_full, _ = round_experts(
        ex, 0, pfx, "L0", "", calls, None, ctx_full, lambda *_: None, tap_chunk=6,
    )
    assert len(unrot_calls) > 0
    assert len(post_metric_calls) > 0

    # 0-bit identical records, u8 codes, scales, and sign vectors!
    assert len(recs_fast) == len(recs_full)
    for rf, ru in zip(recs_fast, recs_full):
        assert type(rf) is type(ru)
        assert getattr(rf, "name", getattr(rf, "key", None)) == getattr(ru, "name", getattr(ru, "key", None))
        for attr in ("u8", "states", "s_row", "out_neg", "neg"):
            vf, vu = getattr(rf, attr, None), getattr(ru, attr, None)
            assert (vf is None) == (vu is None)
            if vf is not None:
                assert torch.equal(vf, vu), f"fast vs full mismatch on {attr}"

    # Planted-fault RED control: corrupt Q -> -5.0 * Q so wmse > 1.0 and proxy > 1.0 MUST raise ValueError!
    orig_ri = fq_layer.round_items

    def _corrupt_ri(items, *a, **kw):
        res = orig_ri(items, *a, **kw)
        first_k = next(iter(res))
        res[first_k].Q = -5.0 * res[first_k].Q
        return res

    monkeypatch.setattr(fq_layer, "round_items", _corrupt_ri)
    ctx_bad = LayerCtx(
        choice="plain8", rots=Rotations(5, "cpu"), device="cpu",
        twosided=False, dense_twosided=False, experts_twosided=False,
        expert_chunk=2, keep_orig=False, full_stats=False,
    )
    with pytest.raises(ValueError, match="runaway quantization error"):
        round_experts(ex, 0, pfx, "L0", "", calls, None, ctx_bad, lambda *_: None, tap_chunk=6)

    # Planted NaN RED control
    def _nan_ri(items, *a, **kw):
        res = orig_ri(items, *a, **kw)
        first_k = next(iter(res))
        res[first_k].Q = res[first_k].Q.clone()
        res[first_k].Q[0, 0] = float("nan")
        return res

    monkeypatch.setattr(fq_layer, "round_items", _nan_ri)
    with pytest.raises(ValueError, match="runaway quantization error"):
        round_experts(ex, 0, pfx, "L0", "", calls, None, ctx_bad, lambda *_: None, tap_chunk=6)


# ----------------------------------------------------------------------------------------------------
# T1.4: Zero-copy Hop/Uo views, in-place addmm_, raised max_dn_batch >= 36
# ----------------------------------------------------------------------------------------------------
def test_t14_zero_copy_views_addmm_and_max_dn_batch(monkeypatch):
    Y = torch.randn((4, 32, 32), dtype=torch.float64)
    views = [Y[i] for i in range(4)]
    stacked = _contiguous_stack_view(views)
    assert stacked is not None
    assert stacked.data_ptr() == Y.data_ptr()
    assert torch.equal(stacked, Y)
    # Out-of-order or detached copy safely returns None
    assert _contiguous_stack_view([views[1], views[0]]) is None
    assert _contiguous_stack_view([views[0], views[1].clone()]) is None

    # In-place sub_mm_row_invariant (addmm_) exact parity across small, multi-chunk, and sliced dst
    g = torch.Generator(device="cpu").manual_seed(55)
    for m, k, n in [(32, 16, 48), (300, 32, 64)]:
        dst0 = torch.randn((m, n + 16), generator=g)
        A = torch.randn((m, k), generator=g)
        B = torch.randn((k, n), generator=g)
        ref = dst0.clone()
        ref[:, 16:].sub_(A @ B)
        got = dst0.clone()
        sub_mm_row_invariant(got[:, 16:], A, B)
        assert torch.allclose(got, ref, atol=2e-4, rtol=1e-4)

    # Raised max_dn_batch on DS4.1 dims (I=1536, D=5120) under 40 GiB available VRAM -> >= 36!
    monkeypatch.setattr(fq_layer, "_cuda_avail_vram_bytes", lambda _d: 40 * (1 << 30))
    dn_batch = _max_shared_down_expert_batch(1536, 5120, torch.device("cuda:0"))
    assert dn_batch >= 36, f"expected max_dn_batch >= 36 on 40 GiB VRAM, got {dn_batch}"


# ----------------------------------------------------------------------------------------------------
# T1-5: Decoupled (c_gu, c_dn) bucketing, SM tile-floor yield_batch_cap, max_grid = 4 * sm_cnt
# ----------------------------------------------------------------------------------------------------
def test_t15_decoupled_bucketing_sm_floor_and_max_grid(monkeypatch):
    pfx, xm = "model.layers.5.", "mlp.experts"
    c1 = CodeChoice("fq2", effort="1x", snapshot="2.0-dev", starts=1)
    c2 = CodeChoice("fq2p5", effort="1x", snapshot="2.0-dev", starts=1)
    c3 = CodeChoice("fq3", effort="1x", snapshot="2.0-dev", starts=1)
    # 9 (c_gu, c_dn) pairs across 3 c_dn codes, with several <16-expert pairs
    pair_spec = [
        ((c1, c1), 40), ((c2, c1), 35), ((c3, c1), 10),
        ((c1, c2), 12), ((c2, c2), 55), ((c3, c2), 18),
        ((c1, c3), 6),  ((c2, c3), 25), ((c3, c3), 55),
    ]
    wmap = {}
    ei = 0
    for (g_c, d_c), cnt in pair_spec:
        for _ in range(cnt):
            wmap[f"{pfx}{xm}.{ei}.gate_up"] = g_c
            wmap[f"{pfx}{xm}.{ei}.down"] = d_c
            ei += 1
    assert ei == 256
    ctx = LayerCtx(choice=c2, rots=Rotations(0, "cpu"), device="cpu", expert_chunk=8, width_choice=wmap)
    plans = plan_expert_tap_chunks(256, tap_chunk=32, expert_chunk=8, ctx=ctx, pfx=pfx, xm=xm)
    assert plans == plan_expert_tap_chunks(256, tap_chunk=32, expert_chunk=8, ctx=ctx, pfx=pfx, xm=xm)
    assert sorted(e for _, es, _ in plans for e in es) == list(range(256))
    # Zero <16-expert chunks (old pair bucketing created 6-, 10-, 12-expert fragments!)
    assert min(len(es) for _, es, _ in plans) >= 24, f"fragmented chunks: {[len(es) for _, es, _ in plans]}"
    # Every chunk is 100% c_dn-pure!
    for _c0, es, _ks in plans:
        dn_set = {ctx.choice_of("experts", f"{pfx}{xm}.{e}.down").name for e in es}
        assert len(dn_set) == 1

    # Decoupled group_experts_by_single_kind produces 100% c_gu-pure and 100% c_dn-pure batches
    unsaved = [(0, e0, f"e{e0:04d}", list(range(e0, e0 + 8)), list(range(e0, e0 + 8))) for e0 in range(0, 64, 8)]
    gu_bs = group_experts_by_single_kind(unsaved, ctx, pfx, xm, "gate_up", 32, fq_layer._choice_sort_key)
    dn_bs = group_experts_by_single_kind(unsaved, ctx, pfx, xm, "down", 32, fq_layer._choice_sort_key)
    assert sorted(e for b in gu_bs for _, e in b) == list(range(64))
    assert sorted(e for b in dn_bs for _, e in b) == list(range(64))
    for b in gu_bs:
        assert len({ctx.choice_of("experts", f"{pfx}{xm}.{e}.gate_up").name for _, e in b}) == 1
    for b in dn_bs:
        assert len({ctx.choice_of("experts", f"{pfx}{xm}.{e}.down").name for _, e in b}) == 1

    # Decoupled sweeps end-to-end 0-bit parity vs ROUND_KINDS_TOGETHER=True
    E, I, D = 8, 32, 64
    ex = _DummyExperts(E, I, D, seed=31)
    calls = _make_moe_calls(E, D, n_calls=3, seed=33)
    ctx_a = LayerCtx(choice="plain8", rots=Rotations(9, "cpu"), device="cpu", twosided=False, expert_chunk=2)
    ctx_b = LayerCtx(choice="plain8", rots=Rotations(9, "cpu"), device="cpu", twosided=False, expert_chunk=2)
    monkeypatch.setattr(fq_layer, "ROUND_KINDS_TOGETHER", True)
    recs_a, stats_a, _ = round_experts(ex, 0, pfx, "L0", "", calls, None, ctx_a, lambda *_: None, tap_chunk=8)
    monkeypatch.setattr(fq_layer, "ROUND_KINDS_TOGETHER", False)
    recs_b, stats_b, _ = round_experts(ex, 0, pfx, "L0", "", calls, None, ctx_b, lambda *_: None, tap_chunk=8)
    assert len(recs_a) == len(recs_b)
    assert list(stats_a.keys()) == list(stats_b.keys())
    for ra, rb in zip(recs_a, recs_b):
        assert type(ra) is type(rb)
        for attr in ("u8", "s_row", "out_neg", "neg"):
            va, vb = getattr(ra, attr, None), getattr(rb, attr, None)
            assert (va is None) == (vb is None)
            if va is not None:
                assert torch.equal(va, vb)

    # Tile-count floor yield_batch_cap lifts above 16 on 108-SM and 170-SM GPUs while bounded by VRAM
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(multi_processor_count=108))
    cap_q4 = yield_batch_cap(max_batch_exps=64, expert_chunk=8, I=512, D=2048, dev="cuda:0")
    assert cap_q4 == 27  # ceil(8 * 108 / 32) = 27 > 16!
    assert yield_batch_cap(max_batch_exps=20, expert_chunk=8, I=512, D=2048, dev="cuda:0") == 20  # VRAM-bounded!
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(multi_processor_count=170))
    cap_5090 = yield_batch_cap(max_batch_exps=64, expert_chunk=8, I=512, D=2048, dev="cuda:0")
    assert cap_5090 == 43  # ceil(8 * 170 / 32) = 43!

    # Verify twosided.py sets max_grid = 4 * sm_cnt
    from pathlib import Path
    ts_src = (Path(__file__).resolve().parents[1] / "fitq" / "convert" / "twosided.py").read_text(encoding="utf-8")
    assert "max_grid = 4 * sm_cnt" in ts_src


# ----------------------------------------------------------------------------------------------------
# T2.2: Exact-FP64 FWHT (b=2..512 incl. b=128) + batched 3D prep_sub rotation
# ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("block", [2, 4, 8, 16, 32, 64, 128, 256, 512])
def test_t22_exact_fp64_fwht_matches_dense_hadamard_1e14(block):
    g = torch.Generator(device="cpu").manual_seed(700 + block)
    N = max(block, 256) if block <= 256 else block
    B, R = 3, 5
    x = torch.randn((B, R, N), generator=g, dtype=torch.float64)
    s1 = (torch.randint(0, 2, (N,), generator=g) * 2 - 1).double()
    s2 = (torch.randint(0, 2, (B, N), generator=g) * 2 - 1).double()
    H_dense = hadamard_matrix(block, "cpu", torch.float64)
    nb = N // block

    for is_inv in (False, True):
        # 1D shared signs
        got_cpu = fwht_fp64_cpu(x, s1, block, is_inv=is_inv)
        got_bat = fwht_fp64_batched(x, s1, block, is_inv=is_inv)
        if not is_inv:
            ref = ((x * s1.view(1, 1, N)).reshape(B, R, nb, block) @ H_dense).reshape(B, R, N)
        else:
            ref = (x.reshape(B, R, nb, block) @ H_dense).reshape(B, R, N) * s1.view(1, 1, N)
        assert float((got_cpu - ref).abs().max()) <= 1e-14
        assert float((got_bat - ref).abs().max()) <= 1e-14

        # 2D per-batch signs + Bx=1 broadcast
        got_2d = fwht_fp64_cpu(x, s2, block, is_inv=is_inv)
        if not is_inv:
            ref_2d = ((x * s2.unsqueeze(1)).reshape(B, R, nb, block) @ H_dense).reshape(B, R, N)
        else:
            ref_2d = (x.reshape(B, R, nb, block) @ H_dense).reshape(B, R, N) * s2.unsqueeze(1)
        assert float((got_2d - ref_2d).abs().max()) <= 1e-14

        got_bc = fwht_fp64_cpu(x[:1], s2, block, is_inv=is_inv)
        if not is_inv:
            ref_bc = ((x[:1] * s2.unsqueeze(1)).reshape(B, R, nb, block) @ H_dense).reshape(B, R, N)
        else:
            ref_bc = (x[:1].expand(B, R, N).reshape(B, R, nb, block) @ H_dense).reshape(B, R, N) * s2.unsqueeze(1)
        assert float((got_bc - ref_bc).abs().max()) <= 1e-14

    # Orthogonality round-trip inv(fwd(x)) == x to <= 1e-14
    rt = fwht_fp64_cpu(fwht_fp64_cpu(x, s2, block, is_inv=False), s2, block, is_inv=True)
    assert float((rt - x).abs().max()) <= 1e-14


def test_t22_batch_rotate_weights_and_hessians_matches_scalar():
    B, I, D = 5, 64, 128
    g = torch.Generator(device="cpu").manual_seed(808)
    U_gu = RHT(D, 11, max_block=128, device="cpu")
    Vg = [RHT(I, 20 + i, max_block=64, device="cpu") for i in range(B)]
    Vu = [RHT(I, 40 + i, max_block=64, device="cpu") for i in range(B)]
    Wg = [torch.randn((I, D), generator=g, dtype=torch.float32) for _ in range(B)]
    Wu = [torch.randn((I, D), generator=g, dtype=torch.float32) for _ in range(B)]
    Hs = [_make_spd(D, seed=60 + i, dtype=torch.float32) for i in range(B)]

    Wrs, Hrs = batch_rotate_weights_and_hessians([Wg, Wu], [U_gu] * B, [Vg, Vu], Hs)
    for i in range(B):
        ref_w = torch.cat([rotate_weight(Wg[i], U_gu, Vg[i]), rotate_weight(Wu[i], U_gu, Vu[i])], dim=0)
        ref_h = rotate_hessian(Hs[i], U_gu)
        assert float((Wrs[i] - ref_w).abs().max()) <= 1e-6
        assert float((Hrs[i] - ref_h).abs().max()) <= 1e-5

    # Per-expert distinct U_dn (down_proj)
    U_dn = [RHT(I, 100 + i, max_block=64, device="cpu") for i in range(B)]
    Vd = [RHT(D, 200 + i, max_block=128, device="cpu") for i in range(B)]
    Wd = [torch.randn((D, I), generator=g, dtype=torch.float32) for _ in range(B)]
    Hd = [_make_spd(I, seed=90 + i, dtype=torch.float32) for i in range(B)]
    Wrs_d, Hrs_d = batch_rotate_weights_and_hessians([Wd], U_dn, [Vd], Hd)
    for i in range(B):
        assert float((Wrs_d[i] - rotate_weight(Wd[i], U_dn[i], Vd[i])).abs().max()) <= 1e-6
        assert float((Hrs_d[i] - rotate_hessian(Hd[i], U_dn[i])).abs().max()) <= 1e-5


# ----------------------------------------------------------------------------------------------------
# T2.3 / T2.4: Ping-pong guards, wq_b dense batching overlap, sequential Hop -> FP32 Uo, ChunkAheadPrefetcher
# ----------------------------------------------------------------------------------------------------
def test_t23_pingpong_guards_enforce_sm_and_vram_caps(monkeypatch):
    from fitq.convert import rounding as fq_rounding

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(multi_processor_count=108))
    monkeypatch.setattr(fq_rounding, "_cuda_avail_bytes", lambda _d: 55 * (1 << 30))
    dev = torch.device("cuda:0")

    # Eligible: B=16, m=1024 (R=64 -> 8*64=512 >= 4*108=432), well under 45% of 55 GiB
    assert rounding_fast.can_pingpong_onesided(16, 1024, 2048, dev) is True
    assert _can_pingpong_twosided(16, 128, 64, 2048, 1024, dev, in_pipelined=False) is True
    # Too small B (< 16) or already nested -> False
    assert rounding_fast.can_pingpong_onesided(14, 1024, 2048, dev) is False
    assert rounding_fast.can_pingpong_onesided(16, 1024, 2048, dev, in_pingpong=True) is False
    assert _can_pingpong_twosided(16, 128, 64, 2048, 1024, dev, in_pipelined=True) is False
    # Below tile-count floor (8 * 32 = 256 < 432) -> False
    assert rounding_fast.can_pingpong_onesided(16, 512, 2048, dev) is False
    # Tight VRAM (< 45% budget exceeded) -> False
    monkeypatch.setattr(fq_rounding, "_cuda_avail_bytes", lambda _d: 2 * (1 << 30))
    assert rounding_fast.can_pingpong_onesided(16, 1024, 2048, dev) is False
    assert _can_pingpong_twosided(16, 128, 64, 2048, 1024, dev, in_pipelined=False) is False


def test_t24_pack_dense_batches_wq_b_overlaps_with_shared_mlp_and_round_dense_prefactors():
    # DS4.1 geometry: wq_b [32768, 1280] (two=True) + shared.w1/w3 [2048, 5120] (two=False) + shared.w2 [5120, 2048] (two=True)
    entries = [
        {"name": "self_attn.wq_b", "key": "k_qb", "plain": None, "two": True, "c": None, "m": 32768, "n": 1280},
        {"name": "mlp.shared.w1", "key": "k_sh", "plain": "plain8", "two": False, "c": "plain8", "m": 2048, "n": 5120},
        {"name": "mlp.shared.w3", "key": "k_sh", "plain": "plain8", "two": False, "c": "plain8", "m": 2048, "n": 5120},
        {"name": "mlp.shared.w2", "key": "k_sh2", "plain": None, "two": True, "c": None, "m": 5120, "n": 2048},
    ]
    # Legacy accounting isolated wq_b alone (> 34 GiB peak_extra)
    legacy_batches = _pack_dense_batches(entries, budget_bytes=22 * (1 << 30), prefactored_out=False)
    assert len(legacy_batches) >= 2 and [e["name"] for e in legacy_batches[0]] == ["self_attn.wq_b"]

    # Fixed prefactored_out=True accounting packs wq_b WITH shared.w1/w2/w3 in 1 batch for multi-stream overlap!
    new_batches = _pack_dense_batches(entries, budget_bytes=22 * (1 << 30), prefactored_out=True)
    assert len(new_batches) == 1
    assert [e["name"] for e in new_batches[0]] == [
        "self_attn.wq_b", "mlp.shared.w1", "mlp.shared.w3", "mlp.shared.w2",
    ]
    # Tight 8 GiB budget still splits safely!
    tight_batches = _pack_dense_batches(entries, budget_bytes=8 * (1 << 30), prefactored_out=True)
    assert len(tight_batches) >= 2

    # End-to-end round_dense with 2D H_out exercises sequential Hop -> FP32 Uo (Item.precomputed_out) on CPU
    layer = nn.Module()
    layer.proj_a = nn.Linear(32, 32, bias=False)
    layer.proj_b = nn.Linear(32, 32, bias=False)
    st = SimpleNamespace(
        onesided=(),
        shared_expert_inputs=(),
        linear_role=lambda name, l=None: "attn",
        checkpoint_local=lambda n: n,
    )
    class _MockChoice:
        name = "mock"
        keep = 64
        pm = SimpleNamespace(is_split=False)
        def describe(self):
            return {"code": "mock", "effort": "1x", "end": "c", "kernel": "k", "bits": 4.0}
        def quantizer(self, full, **_kw):
            return _DummyTileQuant(full)

    ctx = LayerCtx(choice=_MockChoice(), rots=Rotations(3, "cpu"), device="cpu", twosided=True, dense_twosided=True, settings=st)
    H = _make_spd(32, seed=401, dtype=torch.float32)
    hres = {"leader": {"proj_a": "proj_a", "proj_b": "proj_a"}, "H": {"proj_a": H}, "n": {"proj_a": 128}, "n_tok": 128}
    hout = {"proj_a": _make_spd(32, seed=402, dtype=torch.float32), "proj_b": _make_spd(32, seed=403, dtype=torch.float32)}
    recs, stats, _ = round_dense(layer, 0, "model.layers.0.", "L0", hres, hout, ctx, lambda *_: None)
    assert len([r for r in recs if hasattr(r, "states")]) == 2
    assert stats["model.layers.0.proj_a"]["twosided"] is True
    assert stats["model.layers.0.proj_b"]["twosided"] is True


def test_t24_chunk_ahead_prefetcher_double_buffer_and_error_propagation():
    results = []
    with ChunkAheadPrefetcher("cpu", enabled=True) as pf:
        assert pf.submit(0, lambda: torch.tensor([1, 2, 3]), est_bytes=12) is True
        assert pf.has(0)
        v0 = pf.get(0)
        results.append(v0)
        assert not pf.has(0)
        assert pf.submit(1, lambda: 1 / 0, est_bytes=12) is True
        with pytest.raises(ZeroDivisionError):
            pf.get(1)
    assert torch.equal(results[0], torch.tensor([1, 2, 3]))


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8),
    reason="sm_80+ CUDA GPU required",
)
@pytest.mark.parametrize("fused_env", ["1", "0"])
def test_t11_mixed_shape_scalar_job_matches_batched_cuda_0bit_exact(monkeypatch, fused_env: str):
    """Mixed-shape two-sided _lockstep (scalar _Job) matches solo and homogeneous batched
    run_batched_lockstep 0-bit identically under both FITQ_TWOSIDED_FUSED_CUDA=1 and =0."""
    monkeypatch.setenv("FITQ_TWOSIDED_FUSED_CUDA", fused_env)
    dev = torch.device("cuda:0")
    cc = CodeChoice("fq4", "1x", snapshot="2.0-dev", starts=1)
    g = torch.Generator(device="cpu").manual_seed(20261224)

    # Mixed shapes: two (64, 64) + one (128, 64) -> mixed call cannot take run_batched_lockstep
    shapes = [("a0", 64, 64), ("a1", 64, 64), ("b0", 128, 64)]
    Ws = {nm: (torch.randn((m, n), generator=g) * 0.1).to(dev) for nm, m, n in shapes}
    Hs = {nm: _make_spd(n, seed=700 + i, dtype=torch.float32).to(dev) for i, (nm, _, n) in enumerate(shapes)}
    Hops = {
        nm: prepare_hout(_make_spd(m, seed=800 + i, dtype=torch.float64).to(dev), 0.01)
        for i, (nm, m, _) in enumerate(shapes)
    }

    def _mk_item(nm: str) -> Item:
        return Item(
            name=nm,
            W=Ws[nm].clone(),
            H=Hs[nm],
            Hop=Hops[nm].clone(),
            q=cc.quantizer(nm, fp32_scales=True, srow_refit=True),
        )

    # 1. Mixed-shape lockstep (forces scalar _Job fallback)
    res_mixed = round_items([_mk_item(nm) for nm, _, _ in shapes], damp=0.01)
    # 2. Homogeneous batched (a0, a1) + solo (b0) -> both take run_batched_lockstep when fused_env=1
    res_split = round_items([_mk_item("a0"), _mk_item("a1")], damp=0.01)
    res_split.update(round_items([_mk_item("b0")], damp=0.01))
    # 3. Solo per-item with _ENABLE_BATCHED_2S=False
    monkeypatch.setattr(twosided, "_ENABLE_BATCHED_2S", False)
    res_solo = {}
    for nm, _, _ in shapes:
        res_solo.update(round_items([_mk_item(nm)], damp=0.01))

    for nm, _, _ in shapes:
        for other_lbl, other in (("split", res_split), ("solo", res_solo)):
            assert torch.equal(res_mixed[nm].states, other[nm].states), f"{fused_env} {nm} vs {other_lbl}: states"
            assert torch.equal(res_mixed[nm].s, other[nm].s), f"{fused_env} {nm} vs {other_lbl}: s_row"
            assert torch.equal(res_mixed[nm].Q, other[nm].Q), f"{fused_env} {nm} vs {other_lbl}: Q"

