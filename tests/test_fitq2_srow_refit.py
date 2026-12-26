# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for guarded closed-form FP32 post-LDLQ s_row refit and _TileTrellisQuantizer.batch_key()."""
from __future__ import annotations

import copy
import pytest
import torch

from tests._enc_guard import needs_trellis_encoder

from fitq.convert.rounding import ldlq
from fitq.convert.trellis import _TileTrellisQuantizer
from fitq.convert.twosided import Item, _Capture, prepare_hout, prepare_hout_blocks, round_items
from fitq.format.codes import CodeChoice


def _dev() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def _make_spd_hessian(k: int, *, seed: int, dev: torch.device, cond: float = 50.0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(k, k, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    eigs = torch.logspace(0.0, torch.log10(torch.tensor(cond, dtype=torch.float64)).item(), k, dtype=torch.float64)
    H = (Q * eigs.unsqueeze(0)) @ Q.T
    H = 0.5 * (H + H.T)
    return H.to(device=dev, dtype=torch.float32)


def _row_hessian_errors_fp64(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    dW = W.double() - Q.double()
    H64 = 0.5 * (H.double() + H.double().T)
    return ((dW @ H64) * dW).sum(dim=1)


@needs_trellis_encoder
def test_fp16_scales_never_enables_srow_refit_and_is_bit_identical() -> None:
    dev = _dev()
    g = torch.Generator(device="cpu").manual_seed(11)
    W = torch.randn(64, 64, generator=g, dtype=torch.float32).to(dev)
    H = _make_spd_hessian(64, seed=12, dev=dev)
    c = CodeChoice("fq3", "1x")

    q_off = c.quantizer("w", fp32_scales=False, srow_refit=False)
    q_req = c.quantizer("w", fp32_scales=False, srow_refit=True)
    assert q_off.srow_refit is False
    assert q_req.srow_refit is False
    assert getattr(q_off, "refit_row_scales", None) is None
    assert getattr(q_req, "refit_row_scales", None) is None
    assert q_off.batch_key() == q_req.batch_key()

    cap_off = _Capture(q_off, *W.shape)
    Q_off = ldlq(W, H, q_off, damp=0.01, lazy=64, what="t3_off")
    cap_req = _Capture(q_req, *W.shape)
    Q_req = ldlq(W, H, q_req, damp=0.01, lazy=64, what="t3_req")

    assert torch.equal(Q_off, Q_req)
    assert torch.equal(q_off.s, q_req.s)
    assert torch.equal(cap_off.states, cap_req.states)


@needs_trellis_encoder
@pytest.mark.parametrize("code_name", ["fq0p75", "fq1p5", "fq2"])
def test_one_sided_ldlq_srow_refit_improves_error_and_preserves_states(
    code_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "0")
    dev = _dev()
    g = torch.Generator(device="cpu").manual_seed(101)
    W = torch.randn(64, 64, generator=g, dtype=torch.float32).to(dev)
    H = _make_spd_hessian(64, seed=102, dev=dev, cond=100.0)
    c = CodeChoice(code_name, "1x", snapshot="2.0-dev", starts=1)

    q_base = c.quantizer("w", fp32_scales=True, srow_refit=False)
    cap_base = _Capture(q_base, *W.shape)
    Q_base = ldlq(W, H, q_base, damp=0.01, lazy=64, what="base")

    q_ref = c.quantizer("w", fp32_scales=True, srow_refit=True)
    assert callable(getattr(q_ref, "refit_row_scales", None))
    cap_ref = _Capture(q_ref, *W.shape)
    Q_ref = ldlq(W, H, q_ref, damp=0.01, lazy=64, what="refit")

    assert torch.equal(cap_base.states, cap_ref.states)
    err_base = _row_hessian_errors_fp64(W, Q_base, H)
    err_ref = _row_hessian_errors_fp64(W, Q_ref, H)
    Q_exact64 = Q_base.double() * (q_ref.s.view(-1).double() / q_base.s.view(-1).double())[:, None]
    err_exact64 = _row_hessian_errors_fp64(W, Q_exact64, H)
    assert bool((err_exact64 <= err_base + 1e-12 * err_base.clamp_min(1.0)).all())
    assert bool((err_ref <= err_base + 1e-5 * err_base.clamp_min(1.0)).all())
    assert float(err_ref.sum()) < float(err_base.sum())

    ratio = (q_ref.s.view(-1) / q_base.s.view(-1)).cpu()
    assert bool((ratio >= 0.8 - 1e-6).all() and (ratio <= 1.25 + 1e-6).all())
    # Q_ref must match Q_base rescaled by (s_ref / s_base)
    Q_recon = (Q_base.double() * (q_ref.s.view(-1).double() / q_base.s.view(-1).double())[:, None]).float()
    assert torch.allclose(Q_ref, Q_recon, rtol=1e-6, atol=1e-6)


@needs_trellis_encoder
def test_round_items_ldlq_multi_and_mixed_refit_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "0")
    dev = _dev()
    g = torch.Generator(device="cpu").manual_seed(201)
    W0 = torch.randn(64, 64, generator=g, dtype=torch.float32).to(dev)
    W1 = torch.randn(64, 64, generator=g, dtype=torch.float32).to(dev)
    W2 = torch.randn(64, 64, generator=g, dtype=torch.float32).to(dev)
    H = _make_spd_hessian(64, seed=202, dev=dev, cond=80.0)
    c = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)

    # Standalone baselines
    q0_solo = c.quantizer("m0", fp32_scales=True, srow_refit=False)
    r0_solo = round_items([Item(name="m0", W=W0.clone(), H=H, q=q0_solo)], damp=0.01, lazy=64)["m0"]

    q1_solo = c.quantizer("m1", fp32_scales=True, srow_refit=False)
    r1_solo = round_items([Item(name="m1", W=W1.clone(), H=H, q=q1_solo)], damp=0.01, lazy=64)["m1"]

    # Mixed call: m0 (refit=False) and m1/m2 (refit=True, sharing group) must NOT alias
    items = [
        Item(name="m0", W=W0.clone(), H=H, q=c.quantizer("m0", fp32_scales=True, srow_refit=False), group="g0"),
        Item(name="m1", W=W1.clone(), H=H, q=c.quantizer("m1", fp32_scales=True, srow_refit=True), group="g0"),
        Item(name="m2", W=W2.clone(), H=H, q=c.quantizer("m2", fp32_scales=True, srow_refit=True), group="g1"),
    ]
    res = round_items(items, damp=0.01, lazy=64)

    # Non-refit item m0 is 100% bit-identical to standalone
    assert torch.equal(res["m0"].Q, r0_solo.Q)
    assert torch.equal(res["m0"].s, r0_solo.s)
    assert torch.equal(res["m0"].states, r0_solo.states)

    # Refit items m1, m2 keep states identical and strictly reduce total FP64 Hessian error
    assert torch.equal(res["m1"].states, r1_solo.states)
    err_b1 = _row_hessian_errors_fp64(W1, r1_solo.Q, H)
    err_r1 = _row_hessian_errors_fp64(W1, res["m1"].Q, H)
    Q1_exact64 = r1_solo.Q.double() * (res["m1"].s.double() / r1_solo.s.double())[:, None]
    err_e1 = _row_hessian_errors_fp64(W1, Q1_exact64, H)
    assert bool((err_e1 <= err_b1 + 1e-12 * err_b1.clamp_min(1.0)).all())
    assert bool((err_r1 <= err_b1 + 1e-5 * err_b1.clamp_min(1.0)).all())
    assert float(err_r1.sum()) < float(err_b1.sum())


@needs_trellis_encoder
@pytest.mark.parametrize("block_hout", [False, True])
def test_twosided_ldlq2_multi_srow_refit(block_hout: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "0")
    dev = _dev()
    g = torch.Generator(device="cpu").manual_seed(301)
    W0 = torch.randn(64, 64, generator=g, dtype=torch.float32).to(dev)
    W1 = torch.randn(64, 64, generator=g, dtype=torch.float32).to(dev)
    W0_orig = W0.clone()
    W1_orig = W1.clone()
    H = _make_spd_hessian(64, seed=302, dev=dev, cond=80.0)
    if block_hout:
        Hb0 = torch.stack([_make_spd_hessian(32, seed=303 + i, dev=dev, cond=20.0) for i in range(2)], dim=0)
        Hb1 = torch.stack([_make_spd_hessian(32, seed=313 + i, dev=dev, cond=20.0) for i in range(2)], dim=0)
        Hop0_a, Hop0_b = prepare_hout_blocks(Hb0, 0.01), prepare_hout_blocks(Hb0, 0.01)
        Hop1_a, Hop1_b = prepare_hout_blocks(Hb1, 0.01), prepare_hout_blocks(Hb1, 0.01)
    else:
        Ho0 = _make_spd_hessian(64, seed=305, dev=dev, cond=20.0)
        Ho1 = _make_spd_hessian(64, seed=306, dev=dev, cond=20.0)
        Hop0_a, Hop0_b = prepare_hout(Ho0, 0.01), prepare_hout(Ho0, 0.01)
        Hop1_a, Hop1_b = prepare_hout(Ho1, 0.01), prepare_hout(Ho1, 0.01)

    c = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)
    res_base = round_items(
        [
            Item(name="p0", W=W0.clone(), H=H, Hop=Hop0_a, q=c.quantizer("p0", fp32_scales=True, srow_refit=False)),
            Item(name="p1", W=W1.clone(), H=H, Hop=Hop1_a, q=c.quantizer("p1", fp32_scales=True, srow_refit=False)),
        ],
        damp=0.01,
        lazy=64,
    )
    it0 = Item(name="p0", W=W0, H=H, Hop=Hop0_b, q=c.quantizer("p0", fp32_scales=True, srow_refit=True))
    it1 = Item(name="p1", W=W1, H=H, Hop=Hop1_b, q=c.quantizer("p1", fp32_scales=True, srow_refit=True))
    res_ref = round_items([it0, it1], damp=0.01, lazy=64)

    # W inputs are untouched
    assert torch.equal(W0, W0_orig)
    assert torch.equal(W1, W1_orig)

    for name, W_ref in (("p0", W0_orig), ("p1", W1_orig)):
        rb, rr = res_base[name], res_ref[name]
        assert rr.twosided is True
        assert torch.equal(rb.states, rr.states)
        assert rr.s.shape == rb.s.shape
        err_b = _row_hessian_errors_fp64(W_ref, rb.Q, H)
        err_r = _row_hessian_errors_fp64(W_ref, rr.Q, H)
        Q_exact64 = rb.Q.double() * (rr.s.double() / rb.s.double())[:, None]
        err_e = _row_hessian_errors_fp64(W_ref, Q_exact64, H)
        assert bool((err_e <= err_b + 1e-12 * err_b.clamp_min(1.0)).all())
        assert bool((err_r <= err_b + 1e-5 * err_b.clamp_min(1.0)).all())
        assert float(err_r.sum()) < float(err_b.sum())
        ratio = (rr.s / rb.s).cpu()
        assert bool((ratio >= 0.8 - 1e-6).all() and (ratio <= 1.25 + 1e-6).all())
        Q_recon = (rb.Q.double() * (rr.s.double() / rb.s.double())[:, None]).float()
        assert torch.allclose(rr.Q, Q_recon, rtol=1e-6, atol=1e-6)


def test_refit_clamp_and_edge_cases_zero_dead_nonfinite_and_large_m(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "0")
    dev = _dev()
    c = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)
    q = c.quantizer("edge", fp32_scales=True, srow_refit=True)

    H = _make_spd_hessian(64, seed=401, dev=dev, cond=10.0)
    # Add a dead column in H
    H[:, 0] = 0.0
    H[0, :] = 0.0

    g = torch.Generator(device="cpu").manual_seed(402)
    Q = torch.randn(16, 64, generator=g, dtype=torch.float32).to(dev)
    W = Q.clone()
    # Row 0: optimal alpha = 3.0 -> clamped to 1.25
    W[0] = 3.0 * Q[0]
    # Row 1: optimal alpha = 0.2 -> clamped to 0.8
    W[1] = 0.2 * Q[1]
    # Row 2: optimal alpha = 1.1 -> exact ~1.1
    W[2] = 1.1 * Q[2]
    # Row 3: all-zero W -> num == 0 -> rejected (alpha = 1.0)
    W[3] = 0.0
    # Row 4: all-zero Q -> den == 0 -> rejected (alpha = 1.0)
    Q[4] = 0.0
    # Row 5: negative correlation -> num < 0 -> rejected (alpha = 1.0)
    W[5] = -1.5 * Q[5]
    # Row 6: NaN in W -> non-finite num -> rejected (alpha = 1.0)
    W[6, 5] = float("nan")
    # Row 7: Inf in W -> non-finite num -> rejected (alpha = 1.0)
    W[7, 5] = float("inf")

    s_init = torch.full((16, 1), 0.5, dtype=torch.float32, device=dev)
    q.s = s_init.clone()
    Q_new = q.refit_row_scales(W, H, Q)

    s_got = q.s.view(-1).cpu()
    assert torch.isfinite(s_got).all() and (s_got > 0).all()
    assert float(s_got[0]) == pytest.approx(0.5 * 1.25, rel=1e-6)
    assert float(s_got[1]) == pytest.approx(0.5 * 0.8, rel=1e-6)
    assert float(s_got[2]) == pytest.approx(0.5 * 1.1, rel=1e-5)
    for idx in (3, 4, 5, 6, 7):
        assert float(s_got[idx]) == pytest.approx(0.5, rel=0.0, abs=0.0)
        assert torch.equal(Q_new[idx], Q[idx])

    # Exercise M > 4096 row-chunking path and compare against single-row formula
    M_big = 4112
    Q_big = torch.randn(M_big, 64, generator=g, dtype=torch.float32).to(dev)
    W_big = (Q_big * 1.07) + 0.05 * torch.randn(M_big, 64, generator=g, dtype=torch.float32).to(dev)
    s_big = torch.full((M_big,), 0.25, dtype=torch.float32, device=dev)
    Q_big_new, s_big_new = q.refit_row_scales(W_big, H, Q_big, s_init=s_big)
    assert s_big_new.shape == (M_big,)
    err_before = _row_hessian_errors_fp64(W_big, Q_big, H)
    err_after = _row_hessian_errors_fp64(W_big, Q_big_new, H)
    Q_big_exact64 = Q_big.double() * (s_big_new.double() / s_big.double())[:, None]
    err_big_e = _row_hessian_errors_fp64(W_big, Q_big_exact64, H)
    assert bool((err_big_e <= err_before + 1e-12 * err_before.clamp_min(1.0)).all())
    assert bool((err_after <= err_before + 1e-5 * err_before.clamp_min(1.0)).all())
    assert float(err_after.sum()) < float(err_before.sum())
    # Boundary row 4096 must match standalone call on row 4096 bit-for-bit
    Q_one, s_one = q.refit_row_scales(W_big[4096:4097], H, Q_big[4096:4097], s_init=s_big[4096:4097])
    assert torch.equal(s_big_new[4096:4097], s_one)
    assert torch.equal(Q_big_new[4096:4097], Q_one)


def test_batch_key_distinguishes_fp32_starts_srow_refit_and_fitq2_params() -> None:
    # 1. CodeChoice.quantizer() cached subclasses
    c_s1 = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)
    c_s2 = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=2)
    c_s4 = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=4)
    c_fq1p5 = CodeChoice("fq1p5", "1x", snapshot="2.0-dev", starts=1)

    keys = {
        c_s1.quantizer("a", fp32_scales=False, srow_refit=False).batch_key(),
        c_s1.quantizer("a", fp32_scales=True, srow_refit=False).batch_key(),
        c_s1.quantizer("a", fp32_scales=True, srow_refit=True).batch_key(),
        c_s2.quantizer("a", fp32_scales=True, srow_refit=False).batch_key(),
        c_s4.quantizer("a", fp32_scales=True, srow_refit=False).batch_key(),
        c_fq1p5.quantizer("a", fp32_scales=True, srow_refit=False).batch_key(),
    }
    assert len(keys) == 6

    # 2. Direct _TileTrellisQuantizer subclass without _batch_key (exercises fallback path in trellis.py)
    class _RawTile(_TileTrellisQuantizer):
        def __init__(self, pm, *, fp32_scales: bool = False, srow_refit: bool = False):
            super().__init__("raw", fp32_scales=fp32_scales, srow_refit=srow_refit)
            self.code = pm

        def _make_code(self, device):
            return self.code

    base_pm = copy.copy(c_s1.pm)
    base_pm.fitq2 = dict(c_s1.pm.fitq2)

    q_base = _RawTile(base_pm, fp32_scales=True, srow_refit=False)
    q_fp16 = _RawTile(base_pm, fp32_scales=False, srow_refit=False)
    q_ref = _RawTile(base_pm, fp32_scales=True, srow_refit=True)
    assert len({q_base.batch_key(), q_fp16.batch_key(), q_ref.batch_key()}) == 3

    pm_s4 = copy.copy(base_pm)
    pm_s4.starts = 4
    assert _RawTile(pm_s4, fp32_scales=True, srow_refit=False).batch_key() != q_base.batch_key()

    # Mutating each fitq2 parameter individually must yield a distinct batch_key
    for field in ("mode_id", "kS_c", "f_bits", "sc", "delta", "max_c"):
        pm_mut = copy.copy(base_pm)
        pm_mut.fitq2 = dict(base_pm.fitq2)
        pm_mut.fitq2[field] = int(pm_mut.fitq2[field]) + 1
        assert _RawTile(pm_mut, fp32_scales=True, srow_refit=False).batch_key() != q_base.batch_key(), field
