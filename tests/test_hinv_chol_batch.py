# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for batched FP64 Cholesky inverse (hinv_chol_batch, precompute_ldlq_batch, precompute_twosided_in_batch)."""
from __future__ import annotations

import pytest
import torch

from fitq.convert import rounding, twosided
from fitq.convert.quantizers import Plain8Quantizer
from fitq.convert.rounding import (
    HessianError,
    _prepare_hessians_batch_fp64,
    hinv_chol,
    hinv_chol_batch,
    ldlq,
    ldlq_multi,
    precompute_ldlq,
    precompute_ldlq_batch,
    prepare_hessian,
)
from fitq.convert.twosided import (
    ldlq2_multi,
    precompute_twosided_in,
    precompute_twosided_in_batch,
    prepare_hout,
    prepare_hout_blocks,
)
from fitq.format.codes import CodeChoice


def _rand_spd_batch(B: int, n: int, device: torch.device, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(B, n, min(n, 32), generator=g, dtype=torch.float64)
    H = torch.bmm(A, A.transpose(1, 2)) / max(1, A.shape[-1])
    H += 0.25 * torch.eye(n, dtype=torch.float64).unsqueeze(0)
    return H.to(device=device, dtype=torch.float32)


def test_validation_and_label_count_enforced_all_paths():
    empty = torch.empty((0, 16, 16), dtype=torch.float32)
    out = hinv_chol_batch(empty, out_dtype=torch.float32)
    assert out.shape == (0, 16, 16)
    assert out.dtype == torch.float32

    with pytest.raises(ValueError, match="expected \\[B, n, n\\]"):
        hinv_chol_batch(torch.eye(16))
    with pytest.raises(ValueError, match="expected \\[B, n, n\\]"):
        hinv_chol_batch(torch.zeros((2, 16, 32)))
    with pytest.raises(ValueError, match="len\\(whats\\)"):
        hinv_chol_batch(torch.eye(16).unsqueeze(0).repeat(2, 1, 1), whats=["only_one"])

    # Missing/excess labels must fail loudly on empty, singleton, and CPU paths (never silently truncated by zip)
    H2 = [torch.eye(16), torch.eye(16)]
    H2[1][0, 0] = float("nan")
    for fn in (
        lambda hs, ws: precompute_ldlq_batch(hs, 0.01, 16, ws),
        lambda hs, ws: precompute_twosided_in_batch(hs, 0.01, 16, ws),
    ):
        with pytest.raises(ValueError, match="len\\(whats\\)"):
            fn([], ["extra"])
        with pytest.raises(ValueError, match="len\\(whats\\)"):
            fn(H2, ["only_one"])
        with pytest.raises(ValueError, match="len\\(whats\\)"):
            fn([torch.eye(16)], ["a", "b"])


def test_dead_column_damping_and_extreme_offdiag_exact_parity_cpu():
    # Scalar-identical damping parity with 4 dead columns (no 1-ULP reduction-order drift)
    n = 16
    H = torch.diag(torch.linspace(0.5, 1.5, n, dtype=torch.float64))
    for idx in (2, 5, 9, 13):
        H[idx, idx] = 0.0
    # Extreme finite off-diagonal on a dead row/col must be zeroed cleanly (never Inf * 0 -> NaN)
    H_ext = torch.eye(n, dtype=torch.float64)
    H_ext[0, 0] = 0.0
    H_ext[0, 1] = 1e308
    H_ext[1, 0] = 1e308

    Hc_bat, dead_bat = _prepare_hessians_batch_fp64([H, H_ext], damp=0.01, whats=["d1", "d2"])
    for i, Hi in enumerate((H, H_ext)):
        H_seq, _ = prepare_hessian(Hi, torch.zeros((n, n), dtype=torch.float32), damp=0.01)
        assert torch.equal(Hc_bat[i], H_seq)
        assert torch.equal(dead_bat[i], torch.diagonal(Hi) <= 0)
        assert bool(torch.isfinite(Hc_bat[i]).all())

    # All-live batch must also match scalar damping to 0 ULP (no diag.mean(dim=1) reduction drift)
    g = torch.Generator(device="cpu").manual_seed(14)
    H_live = torch.diag(torch.rand(32, generator=g, dtype=torch.float64))
    Hc_live, _ = _prepare_hessians_batch_fp64([H_live, H_live], damp=0.01, whats=["l0", "l1"])
    H_live_seq, _ = prepare_hessian(H_live, torch.zeros((32, 32), dtype=torch.float32), damp=0.01)
    assert torch.equal(Hc_live[0], H_live_seq)
    assert torch.equal(Hc_live[1], H_live_seq)


def test_hinv_chol_batch_planted_faults_and_strides_cpu():
    Hs = _rand_spd_batch(4, 32, torch.device("cpu"), seed=7)
    whats = [f"expert.{i}" for i in range(4)]

    # Singleton and multi-item CPU must preserve column-major inner stride (1, n)
    out1 = hinv_chol_batch(Hs[:1], whats[:1], out_dtype=torch.float32)
    out4 = hinv_chol_batch(Hs, whats, out_dtype=torch.float32)
    assert out1.stride(-2) == 1 and out1.stride(-1) == 32
    assert out4.stride(-2) == 1 and out4.stride(-1) == 32

    Hs_npd = Hs.clone()
    Hs_npd[2] = -torch.eye(32)
    with pytest.raises(HessianError, match="expert\\.2"):
        hinv_chol_batch(Hs_npd, whats)

    Hs_nan = Hs.clone()
    Hs_nan[1, 3, 3] = float("nan")
    with pytest.raises(HessianError, match="expert\\.1"):
        hinv_chol_batch(Hs_nan, whats)


@pytest.mark.parametrize("mode", ["fp64", "stock"])
def test_hinv_chol_batch_parity_cpu(mode: str):
    Hs = _rand_spd_batch(4, 32, torch.device("cpu"), seed=11)
    seq = torch.stack([hinv_chol(Hs[i], f"m.{i}", mode=mode, out_dtype=torch.float64) for i in range(4)])
    bat = hinv_chol_batch(Hs, [f"m.{i}" for i in range(4)], mode=mode, out_dtype=torch.float64)
    torch.testing.assert_close(bat, seq, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["fp64", "stock"])
def test_hinv_chol_batch_parity_chunking_strides_and_faults_cuda(mode: str, monkeypatch):
    dev = torch.device("cuda:0")
    Hs = _rand_spd_batch(6, 64, dev, seed=19)
    whats = [f"layer.0.expert.{i}" for i in range(6)]

    seq64 = torch.stack([hinv_chol(Hs[i], whats[i], mode=mode, out_dtype=torch.float64) for i in range(6)])
    bat64 = hinv_chol_batch(Hs, whats, mode=mode, out_dtype=torch.float64)
    torch.testing.assert_close(bat64, seq64, rtol=1e-12, atol=1e-12)
    assert bat64.stride(-2) == 1 and bat64.stride(-1) == 64

    # Singleton CUDA stride matches multi-item CUDA stride
    bat1 = hinv_chol_batch(Hs[:1], whats[:1], mode=mode, out_dtype=torch.float32)
    assert bat1.stride(-2) == 1 and bat1.stride(-1) == 64

    # Forced chunking (chunk_b = 2) produces bit-identical output & strides to unchunked batch
    bat32_full = hinv_chol_batch(Hs, whats, mode=mode, out_dtype=torch.float32)
    monkeypatch.setattr(rounding, "_cuda_batch_chunk_size", lambda *a, **kw: 2)
    bat32_chunked = hinv_chol_batch(Hs, whats, mode=mode, out_dtype=torch.float32)
    assert torch.equal(bat32_chunked, bat32_full)
    assert bat32_chunked.stride(-2) == 1 and bat32_chunked.stride(-1) == 64

    # Planted non-PD fault inside CUDA batch must name exact failing expert
    Hs_bad = Hs.clone()
    Hs_bad[5] = -torch.eye(64, device=dev)
    with pytest.raises(HessianError, match="layer\\.0\\.expert\\.5"):
        hinv_chol_batch(Hs_bad, whats, mode=mode)

    # Planted Inf fault inside CUDA batch must name exact failing expert
    Hs_inf = Hs.clone()
    Hs_inf[3, 0, 0] = float("inf")
    with pytest.raises(HessianError, match="layer\\.0\\.expert\\.3"):
        hinv_chol_batch(Hs_inf, whats, mode=mode)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hinv_chol_batch_and_precompute_oom_fallbacks_cuda(monkeypatch):
    dev = torch.device("cuda:0")
    Hs = _rand_spd_batch(4, 48, dev, seed=23)
    H_list = list(Hs.unbind(0))
    whats = [f"oom.{i}" for i in range(4)]

    # 1) OOM in hinv_chol_batch preserves exact values and column-major inner stride
    expected = torch.stack([hinv_chol(Hs[i], whats[i], out_dtype=torch.float32) for i in range(4)])
    calls = {"chol": 0, "prep1": 0, "prep2": 0, "out2": 0}

    def _boom_chol(*args, **kwargs):
        calls["chol"] += 1
        raise torch.cuda.OutOfMemoryError("simulated batched chol OOM")

    monkeypatch.setattr(rounding, "_hinv_chol_batch_try", _boom_chol)
    got = hinv_chol_batch(Hs, whats, out_dtype=torch.float32)
    assert calls["chol"] >= 1
    assert got.stride(-2) == 1 and got.stride(-1) == 48
    assert torch.equal(got, expected)

    # 2) OOM in precompute_ldlq_batch outer chunk falls back cleanly to per-item precompute_ldlq
    monkeypatch.undo()
    seq1 = [precompute_ldlq(H_list[i], 0.01, 16, whats[i]) for i in range(4)]

    def _boom_p1(*args, **kwargs):
        calls["prep1"] += 1
        raise torch.cuda.OutOfMemoryError("simulated prep1 OOM")

    monkeypatch.setattr(rounding, "_precompute_ldlq_chunk_try", _boom_p1)
    got1 = precompute_ldlq_batch(H_list, 0.01, 16, whats)
    assert calls["prep1"] >= 1
    for i in range(4):
        assert torch.equal(got1[i][0], seq1[i][0])
        assert torch.equal(got1[i][1], seq1[i][1])
        assert torch.equal(got1[i][2], seq1[i][2])

    # 3) OOM in precompute_twosided_in_batch falls back cleanly to per-item precompute_twosided_in
    monkeypatch.undo()
    seq2 = [precompute_twosided_in(H_list[i], 0.01, 16, whats[i]) for i in range(4)]

    def _boom_p2(*args, **kwargs):
        calls["prep2"] += 1
        raise torch.cuda.OutOfMemoryError("simulated prep2 OOM")

    monkeypatch.setattr(twosided, "_precompute_twosided_in_chunk_try", _boom_p2)
    got2 = precompute_twosided_in_batch(H_list, 0.01, 16, whats)
    assert calls["prep2"] >= 1
    for i in range(4):
        for k in range(4):
            assert torch.equal(got2[i][k], seq2[i][k])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_precompute_ldlq_batch_dead_cols_and_all_dead_cuda():
    dev = torch.device("cuda:0")
    Hs = _rand_spd_batch(4, 64, dev, seed=31)
    Hs[1, 5, :] = 0.0
    Hs[1, :, 5] = 0.0
    Hs[1, 19, :] = 0.0
    Hs[1, :, 19] = 0.0
    Hs[2].zero_()
    Hs[3, 0, 1] += 1e-4

    whats = [f"e.{i}" for i in range(4)]
    H_list = [Hs[i] for i in range(4)]
    seq = [precompute_ldlq(H_list[i], damp=0.01, d=16, what=whats[i]) for i in range(4)]
    bat = precompute_ldlq_batch(H_list, damp=0.01, d=16, whats=whats)

    for i in range(4):
        assert torch.equal(bat[i][0], seq[i][0])
        assert torch.equal(bat[i][1], seq[i][1])
        assert torch.equal(bat[i][2], seq[i][2])

    seq2 = [precompute_twosided_in(H_list[i], damp=0.01, d=16, what=whats[i]) for i in range(4)]
    bat2 = precompute_twosided_in_batch(H_list, damp=0.01, d=16, whats=whats)
    for i in range(4):
        for k in range(4):
            assert torch.equal(bat2[i][k], seq2[i][k])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ldlq_multi_and_ldlq2_multi_exact_0bit_parity_and_planted_corrupt_cuda(monkeypatch):
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(41)
    B, m, n = 4, 64, 64
    Ws = [torch.randn(m, n, generator=g).to(dev) for _ in range(B)]
    Hs_t = _rand_spd_batch(B, n, dev, seed=42)
    Hs = [Hs_t[i] for i in range(B)]

    # Spy to prove batched functions actually execute
    fired = {"p1": 0, "p2": 0, "chol": 0}
    orig_p1 = rounding.precompute_ldlq_batch
    orig_p2 = twosided.precompute_twosided_in_batch
    orig_ch = twosided.hinv_chol_batch

    def _spy_p1(*a, **kw):
        fired["p1"] += 1
        return orig_p1(*a, **kw)

    def _spy_p2(*a, **kw):
        fired["p2"] += 1
        return orig_p2(*a, **kw)

    def _spy_ch(*a, **kw):
        fired["chol"] += 1
        return orig_ch(*a, **kw)

    monkeypatch.setattr(rounding, "precompute_ldlq_batch", _spy_p1)
    monkeypatch.setattr(twosided, "precompute_twosided_in_batch", _spy_p2)
    monkeypatch.setattr(twosided, "hinv_chol_batch", _spy_ch)

    # One-sided ldlq_multi vs single ldlq on Plain8Quantizer: exact Q, u8, and s_row equality
    qs_seq = [Plain8Quantizer(f"p8.{i}") for i in range(B)]
    Qs_seq = [ldlq(Ws[i], Hs[i], qs_seq[i], damp=0.01, lazy=32, what=f"p8.{i}") for i in range(B)]

    qs_mul = [Plain8Quantizer(f"p8.{i}") for i in range(B)]
    jobs = [(Ws[i], Hs[i], qs_mul[i], f"p8.{i}") for i in range(B)]

    def _qmany(qs, wbs, cols):
        return [q.quantize(wb, col) for q, wb, col in zip(qs, wbs, cols)]

    Qs_mul = ldlq_multi(jobs, _qmany, damp=0.01, lazy=32)
    assert fired["p1"] == 1
    for i in range(B):
        assert torch.equal(Qs_mul[i], Qs_seq[i])
        assert torch.equal(qs_mul[i]._u8, qs_seq[i]._u8)
        assert torch.equal(qs_mul[i].s, qs_seq[i].s)

    # Two-sided ldlq2_multi (2D Hop and 3D block-diagonal Hop) vs singleton calls: exact Q, states, s_row
    Hos_t = _rand_spd_batch(B, m, dev, seed=43)
    Hops_2d = [prepare_hout(Hos_t[i], 0.01) for i in range(B)]
    cc = CodeChoice("fq4")
    res_seq = [ldlq2_multi([(Ws[i], Hs[i], Hops_2d[i], cc.quantizer(f"ts2d.{i}"), f"ts2d.{i}")], damp=0.01)[0] for i in range(B)]
    res_bat = ldlq2_multi(
        [(Ws[i], Hs[i], Hops_2d[i], cc.quantizer(f"ts2d.{i}"), f"ts2d.{i}") for i in range(B)],
        damp=0.01,
    )
    assert fired["p2"] == 1
    assert fired["chol"] >= 1
    for i in range(B):
        assert torch.equal(res_bat[i][0], res_seq[i][0])
        assert torch.equal(res_bat[i][1], res_seq[i][1])
        assert torch.equal(res_bat[i][2], res_seq[i][2])

    # Planted 1-bit state corruption must fail exact state parity check
    corrupted = res_bat[0][1].clone()
    corrupted[0, 0, 0] ^= 1
    assert not torch.equal(corrupted, res_seq[0][1])

    # 3D block-diagonal Hop ([2, 32, 32])
    Hobs_raw = _rand_spd_batch(B * 2, 32, dev, seed=44).view(B, 2, 32, 32)
    Hops_3d = [prepare_hout_blocks(Hobs_raw[i], 0.01) for i in range(B)]
    res3_seq = [ldlq2_multi([(Ws[i], Hs[i], Hops_3d[i], cc.quantizer(f"ts3d.{i}"), f"ts3d.{i}")], damp=0.01)[0] for i in range(B)]
    res3_bat = ldlq2_multi(
        [(Ws[i], Hs[i], Hops_3d[i], cc.quantizer(f"ts3d.{i}"), f"ts3d.{i}") for i in range(B)],
        damp=0.01,
    )
    assert fired["p2"] == 2
    for i in range(B):
        assert torch.equal(res3_bat[i][0], res3_seq[i][0])
        assert torch.equal(res3_bat[i][1], res3_seq[i][1])
        assert torch.equal(res3_bat[i][2], res3_seq[i][2])
