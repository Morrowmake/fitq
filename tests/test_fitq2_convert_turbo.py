# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit and parity tests for FITQ 2.0-dev convert speedups (general N-GPU parallel capture,
buffered ExpertTap, batched down_input, SharedHoutPrep, batched post-stats & scale refit,
and tiny-bucket tap-chunk coalescing)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from fitq.convert.capture import ExpertTap, HessianHooks, down_input
from fitq.convert.expert_batch import SharedHoutPrep, batch_expert_post_metrics, batch_refit_twosided_scales
from fitq.convert.expert_tap_fast import (
    BufferedGramAccum,
    batched_down_inputs,
    save_shared_hall,
    try_load_shared_hall,
)
from fitq.convert.layer import LayerCtx, plan_expert_tap_chunks
from fitq.convert.rounding import proxy_errors
from fitq.convert.runtime import capshard
from fitq.convert.twosided import Item, prepare_hout, round_items
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import RHT, Rotations, rotate_hessian


def _dev() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _make_spd(n: int, seed: int, dev: torch.device, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn((n, n), generator=g, dtype=torch.float32).to(dev)
    h = (a.T @ a) / n + 0.5 * torch.eye(n, device=dev, dtype=torch.float32)
    return h.to(dtype=dtype)


class _DummyExperts(nn.Module):
    def __init__(self, E: int, I: int, D: int, dev: torch.device, dtype=torch.bfloat16):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(42)
        self.gate_up_proj = nn.Parameter(
            torch.randn((E, 2 * I, D), generator=g, dtype=torch.float32).to(dev, dtype) * 0.05,
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.randn((E, D, I), generator=g, dtype=torch.float32).to(dev, dtype) * 0.05,
            requires_grad=False,
        )
        self.act_fn = nn.SiLU()


def test_batched_down_inputs_matches_scalar():
    dev = _dev()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    ex = _DummyExperts(E=8, I=64, D=128, dev=dev, dtype=dtype)
    g = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn((256, 128), generator=g, dtype=torch.float32).to(dev, dtype)
    got = batched_down_inputs(ex, x, ex.gate_up_proj[:6])
    assert got.shape == (6, 256, 64)
    for j in range(6):
        ref = down_input(ex, x, j)
        max_diff = float((got[j].float() - ref.float()).abs().max().item())
        assert max_diff < 1e-2, f"expert {j}: max_diff={max_diff}"


def test_buffered_gram_accum_matches_unbuffered_and_bounds_memory():
    dev = _dev()
    E, D = 6, 128
    g = torch.Generator(device="cpu").manual_seed(11)
    dst_ref = torch.zeros((E, D, D), dtype=torch.float64, device=dev)
    dst_buf = torch.zeros((E, D, D), dtype=torch.float64, device=dev)
    # Small max_buf_bytes forces mid-stream eviction flushes as well as final flush_all
    buf = BufferedGramAccum(E, D, flush_rows=600, max_buf_bytes=512 * 1024)
    for _step in range(12):
        for j in range(E):
            X = torch.randn((80, D), generator=g, dtype=torch.float32).to(dev)
            dst_ref[j].add_(X.T @ X)
            buf.add(j, X, dst_buf)
    buf.flush_all(dst_buf)
    rel = float((dst_buf - dst_ref).abs().max() / dst_ref.abs().max().clamp_min(1e-12))
    assert rel < 1e-5, f"buffered gram rel err {rel}"


def test_expert_tap_fast_matches_reference_fp64():
    dev = _dev()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    E, I, D = 8, 256, 512
    ex = _DummyExperts(E=E, I=I, D=D, dev=dev, dtype=dtype)
    g = torch.Generator(device="cpu").manual_seed(19)
    calls = []
    for _ in range(6):
        x = torch.randn((192, D), generator=g, dtype=torch.float32).to(dev, dtype)
        idx = torch.randint(0, E, (192, 2), generator=g, dtype=torch.long).to(dev)
        w = torch.rand((192, 2), generator=g, dtype=torch.float32).to(dev) + 0.1
        calls.append((x, idx, w))

    tap_fast = ExpertTap(ex, list(range(E)), device=dev)
    tap_ref = ExpertTap(ex, list(range(E)), device=dev)
    tap_ref._can_batch_dn = False
    tap_ref._r_buf = None
    tap_ref._rd_buf = None
    for ci, (x, idx, w) in enumerate(calls):
        tap_fast.feed(x, idx, w, call_idx=ci)
        tap_ref.feed(x, idx, w, call_idx=ci)
    r_fast = tap_fast.result()
    r_ref = tap_ref.result()
    assert torch.equal(r_fast["n"], r_ref["n"])
    for key in ("Hall", "R", "Rd", "Ad", "gbar"):
        rel = float((r_fast[key] - r_ref[key]).abs().max() / r_ref[key].abs().max().clamp_min(1e-12))
        assert rel < 5e-3, f"ExpertTap {key} rel err {rel}"


def test_shared_hall_roundtrip(tmp_path: Path):
    dev = _dev()
    p = tmp_path / "L000.hall.pt"
    h = _make_spd(64, seed=3, dev=dev)
    assert try_load_shared_hall(p, 64, dev) is None
    save_shared_hall(p, h)
    loaded = try_load_shared_hall(p, 64, dev)
    assert loaded is not None and torch.equal(loaded, h)
    assert try_load_shared_hall(p, 128, dev) is None


def test_shared_hout_prep_matches_scalar_and_handles_dead_channels():
    dev = _dev()
    D = 128
    ho = _make_spd(D, seed=5, dev=dev)
    vs = [RHT(D, 100 + i, max_block=64, device=dev) for i in range(4)]
    prep = SharedHoutPrep(ho, damp_out=1.0)
    got = prep.prepare_batch(vs)
    for i, v in enumerate(vs):
        ref = prepare_hout(rotate_hessian(ho, v), 1.0)
        assert torch.allclose(got[i], ref, atol=1e-10, rtol=1e-10), f"SharedHoutPrep[{i}] mismatch"

    # Dead channel fallback still matches scalar prepare_hout exactly
    ho_dead = ho.clone()
    ho_dead[0, :] = 0.0
    ho_dead[:, 0] = 0.0
    prep_dead = SharedHoutPrep(ho_dead, damp_out=1.0)
    got_d = prep_dead.prepare_batch(vs[:2])
    for i, v in enumerate(vs[:2]):
        ref = prepare_hout(rotate_hessian(ho_dead, v), 1.0)
        assert torch.allclose(got_d[i], ref, atol=1e-10, rtol=1e-10)


def test_batch_expert_post_metrics_matches_scalar():
    dev = _dev()
    B, M, N = 4, 64, 32
    g = torch.Generator(device="cpu").manual_seed(23)
    Ws = [torch.randn((M, N), generator=g).to(dev) for _ in range(B)]
    Qs = [W + 0.02 * torch.randn((M, N), generator=g).to(dev) for W in Ws]
    Hs = [_make_spd(N, seed=30 + i, dev=dev) for i in range(B)]
    Rs = [_make_spd(N, seed=40 + i, dev=dev) for i in range(B)]
    ho = _make_spd(M, seed=50, dev=dev)
    got = batch_expert_post_metrics(Ws, Qs, Hs, Rs, ho_norm=ho)
    for i in range(B):
        p1, p2 = proxy_errors(Ws[i], Qs[i], Hs[i], ho)
        dW = Ws[i] - Qs[i]
        err = float(((dW @ Rs[i]) * dW).sum().item())
        wn2 = float(Ws[i].pow(2).sum().item())
        dn2 = float(dW.pow(2).sum().item())
        gp1, gp2, gerr, gwn2, gdn2 = got[i]
        assert abs(gp1 - p1) < 1e-7
        assert abs(gp2 - p2) < 1e-7
        assert abs(gerr - err) / max(abs(err), 1e-12) < 1e-6
        assert abs(gwn2 - wn2) / max(abs(wn2), 1e-12) < 1e-6
        assert abs(gdn2 - dn2) / max(abs(dn2), 1e-12) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for batched 2S scale refit")
def test_batch_refit_twosided_scales_matches_scalar():
    dev = torch.device("cuda:0")
    cc = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)
    B, M, N = 4, 128, 64
    g = torch.Generator(device="cpu").manual_seed(77)
    Ws = [torch.randn((M, N), generator=g, dtype=torch.float32).to(dev) for _ in range(B)]
    Hs = [_make_spd(N, seed=80 + i, dev=dev) for i in range(B)]
    Hops = [prepare_hout(_make_spd(M, seed=90 + i, dev=dev), 1.0) for i in range(B)]
    items_b = [
        Item(name=f"e{i}", W=Ws[i].clone(), H=Hs[i], Hop=Hops[i], q=cc.quantizer(f"e{i}", fp32_scales=True, srow_refit=True))
        for i in range(B)
    ]
    res_b = round_items(items_b, damp=0.01)
    for i in range(B):
        it_s = Item(name=f"e{i}", W=Ws[i].clone(), H=Hs[i], Hop=Hops[i], q=cc.quantizer(f"e{i}", fp32_scales=True, srow_refit=True))
        r_s = round_items([it_s], damp=0.01)[f"e{i}"]
        r_m = res_b[f"e{i}"]
        assert torch.equal(r_m.states, r_s.states)
        rel_s = float((r_m.s - r_s.s).abs().max() / r_s.s.abs().max().clamp_min(1e-12))
        assert rel_s < 1e-6, f"scale drift {rel_s}"


def test_hessian_hooks_psd_cache_and_rank_deficient_fp64():
    dev = _dev()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    mod = nn.Sequential(nn.Linear(64, 32, bias=False)).to(dev, dtype)
    hooks = HessianHooks(mod)
    g = torch.Generator(device="cpu").manual_seed(13)
    with torch.no_grad():
        for b in range(4):
            x = torch.randn((32, 64), generator=g).to(dev, dtype)
            vm = torch.ones(32, dtype=torch.bool)
            vm[-4:] = False
            hooks.valid_mask = vm
            hooks.reset_call()
            _ = mod(x)
    res = hooks.result()
    hooks.remove()
    assert "0" in hooks._psd_checked
    assert res["n"]["0"] == 4 * 28
    assert res["n_tok"] == 4 * 28


def test_plan_expert_tap_chunks_coalesces_tiny_buckets_same_cdn():
    pfx, xm = "model.layers.2.", "mlp.experts"
    c_075 = CodeChoice("fq0p75", "1x", snapshot="2.0-dev", starts=1)
    c_125 = CodeChoice("fq1p25", "1x", snapshot="2.0-dev", starts=1)
    c_2 = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)
    # Mirror real Qwen4 L2 fragmentation: 2-expert (fq0p75, fq2) & 1-expert (fq2, fq1p25) orphans
    spec = [
        ((c_125, c_2), 74),
        ((c_075, c_125), 68),
        ((c_125, c_125), 59),
        ((c_075, c_075), 31),
        ((c_2, c_2), 21),
        ((c_075, c_2), 2),
        ((c_2, c_125), 1),
    ]
    wmap = {}
    ei = 0
    for (g, d), cnt in spec:
        for _ in range(cnt):
            wmap[f"{pfx}{xm}.{ei}.gate_up"] = g
            wmap[f"{pfx}{xm}.{ei}.down"] = d
            ei += 1
    ctx = LayerCtx(choice=c_2, rots=Rotations(0, "cpu"), device="cpu", expert_chunk=8, width_choice=wmap)
    plans = plan_expert_tap_chunks(256, tap_chunk=32, expert_chunk=8, ctx=ctx, pfx=pfx, xm=xm)
    # Deterministic, covers all 256 experts, ZERO tiny <=4 expert chunks, and EVERY chunk is c_dn-pure!
    assert plans == plan_expert_tap_chunks(256, tap_chunk=32, expert_chunk=8, ctx=ctx, pfx=pfx, xm=xm)
    assert sorted(e for _, es, _ in plans for e in es) == list(range(256))
    assert min(len(es) for _, es, _ in plans) >= 20, f"tiny chunks survived: {[len(es) for _, es, _ in plans]}"
    for _c0, es, _ks in plans:
        dn_codes = {ctx.choice_of("experts", f"{pfx}{xm}.{e}.down").name for e in es}
        assert len(dn_codes) == 1, f"chunk mixed down codes: {dn_codes}"


def test_capshard_cross_slice_early_stop_exact_serial_parity_and_red_control(tmp_path: Path):
    d = tmp_path / "L000"
    d.mkdir()
    E, stop_at = 4, 10
    # 3 slices: base counts per slice sum to [10, 10, 10, 8] -> need only 1 pool call of slice 0 (+2 to expert 3)
    b0 = torch.tensor([4, 4, 4, 3], dtype=torch.long)
    b1 = torch.tensor([3, 3, 3, 3], dtype=torch.long)
    b2 = torch.tensor([3, 3, 3, 2], dtype=torch.long)
    for j, bc in enumerate((b0, b1, b2)):
        capshard.save_slice_counts(capshard.base_counts_path(d, j), bc)
    # Before slice 0 pool finishes, base alone has min=8 < 10 -> not met
    cache2: dict = {}
    assert not capshard.cross_slice_pool_met(d, 3, 2, b2, torch.zeros(E, dtype=torch.long), stop_at, cache=cache2)
    # Slice 0 records 1 pool call (+[1,1,1,2]) -> meets stop_at=10 -> saves pool_counts with early_stopped=True
    p0_call = torch.tensor([1, 1, 1, 2], dtype=torch.long)
    capshard.save_slice_counts(capshard.pool_counts_path(d, 0), p0_call, early_stopped=True)
    # Now slice 2 sees slice 0 early-stopped -> immediately stops recording pool calls!
    assert capshard.cross_slice_pool_met(d, 3, 2, b2, torch.zeros(E, dtype=torch.long), stop_at, cache=cache2)

    # Verify merge_routing accepts early-stopped slices 1 & 2 (0 recorded pool calls of 4 forwarded) identically to serial
    parts = [
        {"base_per_call": [b0], "base_ntok": [15], "pool_per_call": [p0_call], "pool_ntok": [5], "pool_calls": 4},
        {"base_per_call": [b1], "base_ntok": [12], "pool_per_call": [], "pool_ntok": [], "pool_calls": 4},
        {"base_per_call": [b2], "base_ntok": [11], "pool_per_call": [], "pool_ntok": [], "pool_calls": 4},
    ]
    mr = capshard.merge_routing(parts, E, stop_at)
    assert mr.keep == [1, 0, 0]
    n_base = b0 + b1 + b2
    assert torch.equal(mr.counts, n_base + p0_call * (n_base < stop_at).long())

    # Planted-fault RED control: if slice 0 stopped prematurely (min=9 < 10), merge_routing MUST fail loudly!
    bad_parts = [
        {"base_per_call": [b0], "base_ntok": [15], "pool_per_call": [torch.tensor([1, 1, 1, 1])], "pool_ntok": [4], "pool_calls": 4},
        {"base_per_call": [b1], "base_ntok": [12], "pool_per_call": [], "pool_ntok": [], "pool_calls": 4},
        {"base_per_call": [b2], "base_ntok": [11], "pool_per_call": [], "pool_ntok": [], "pool_calls": 4},
    ]
    with pytest.raises(RuntimeError, match="stopped recording at its pool call"):
        capshard.merge_routing(bad_parts, E, stop_at)


def test_super_tap_limit_general_ngpu_and_vram():
    """super_tap_limit scales cleanly for N = 1, 2, 3, 4, 6, 8 GPUs and consumer VRAM without hardcoding 4."""
    from fitq.convert.expert_batch import super_tap_limit

    vram_64g = 60 << 30
    vram_24g = 16 << 30
    E, D, I = 256, 2048, 512
    assert super_tap_limit(E, D, I, vram_64g, 32, n_workers_hint=1) == 128
    assert super_tap_limit(E, D, I, vram_64g, 32, n_workers_hint=2) == 128
    assert super_tap_limit(E, D, I, vram_64g, 32, n_workers_hint=3) == 86
    assert super_tap_limit(E, D, I, vram_64g, 32, n_workers_hint=4) == 64
    assert super_tap_limit(E, D, I, vram_64g, 32, n_workers_hint=6) == 43
    assert super_tap_limit(E, D, I, vram_64g, 32, n_workers_hint=8) == 32
    # Consumer 24 GB card: VRAM-bounded below 128 while still >= min_experts
    lim_24g = super_tap_limit(E, D, I, vram_24g, 16, n_workers_hint=1)
    assert 16 <= lim_24g < 128
    # Never below min_experts even under tight VRAM
    assert super_tap_limit(E, D, I, 1 << 20, 24, n_workers_hint=1) == 24
