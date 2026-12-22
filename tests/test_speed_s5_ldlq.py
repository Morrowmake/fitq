# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""0-bit exact parity and planted-fault regression tests for Track S5 LDLQ / wavefront / s_row / FWHT speedups."""
from __future__ import annotations

import pytest
import torch

from fitq.convert import rounding as fq_rounding
from fitq.convert import rounding_fast as fq_rfast
from fitq.convert import twosided as fq_twosided
from fitq.convert.quantizers import Plain8Quantizer
from fitq.convert.rounding import HessianError, ldlq
from fitq.convert.twosided import Item, _Capture, prepare_hout, prepare_hout_blocks, round_items
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import RHT, rotate_hessian, rotate_weight, unrotate_weight


def _sm80_plus() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


needs_sm80 = pytest.mark.skipif(not _sm80_plus(), reason="sm_80+ CUDA GPU required")


def _make_spd(n: int, seed: int, dev: torch.device, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float32) * (1.0 / (n ** 0.5))
    H = A @ A.T + 0.15 * torch.eye(n, dtype=torch.float32)
    return (0.5 * (H + H.T)).to(device=dev, dtype=dtype)


@needs_sm80
@pytest.mark.parametrize("code_name", ["fq1", "fq2", "fq4", "fq6"])
def test_s5_onesided_batched_0bit_exact_all_codes(monkeypatch, code_name: str) -> None:
    """Batched uniform one-sided LDLQ matches scalar lockstep 0-bit exact across fq1/fq2/fq4/fq6 and tail shapes."""
    dev = torch.device("cuda:0")
    cc = CodeChoice(code_name, "1x", snapshot="2.0-dev", starts=1)
    n_compared = 0
    for m, n, B in ((128, 256, 4), (64, 192, 3)):
        g = torch.Generator(device="cpu").manual_seed(1000 + m + n)
        Ws = [torch.randn(m, n, generator=g, dtype=torch.float32).to(dev) for _ in range(B)]
        Hs = [_make_spd(n, seed=1100 + i, dev=dev) for i in range(B)]
        # Exercise dead-channel handling on item 1
        Hs[1][:, 0] = 0.0
        Hs[1][0, :] = 0.0

        monkeypatch.setattr(fq_rfast, "_ENABLE_BATCHED_1S", False)
        ref_items = [
            Item(name=f"e{i}", W=Ws[i].clone(), H=Hs[i], q=cc.quantizer(f"e{i}", fp32_scales=True, srow_refit=True), consume_w=True)
            for i in range(B)
        ]
        res_ref = round_items(ref_items, damp=0.01, lazy=128)

        monkeypatch.setattr(fq_rfast, "_ENABLE_BATCHED_1S", True)
        fast_items = [
            Item(name=f"e{i}", W=Ws[i].clone(), H=Hs[i], q=cc.quantizer(f"e{i}", fp32_scales=True, srow_refit=True), consume_w=True)
            for i in range(B)
        ]
        res_fast = round_items(fast_items, damp=0.01, lazy=128)

        for i in range(B):
            k = f"e{i}"
            assert torch.equal(res_fast[k].states, res_ref[k].states), f"{code_name} {m}x{n} {k}: states drift"
            assert torch.equal(res_fast[k].s, res_ref[k].s), f"{code_name} {m}x{n} {k}: s_row drift"
            assert torch.equal(res_fast[k].Q, res_ref[k].Q), f"{code_name} {m}x{n} {k}: Q drift"
            n_compared += 1
    assert n_compared > 0


@needs_sm80
@pytest.mark.parametrize("code_name", ["fq1", "fq2", "fq4", "fq6"])
@pytest.mark.parametrize("block_hout", [False, True])
def test_s5_twosided_batched_0bit_exact_all_codes(monkeypatch, code_name: str, block_hout: bool) -> None:
    """Batched two-sided wavefront matches per-job lockstep 0-bit exact for dense and block-diag H_out across fq1/fq2/fq4/fq6."""
    dev = torch.device("cuda:0")
    cc = CodeChoice(code_name, "1x", snapshot="2.0-dev", starts=1)
    B, m, n = 4, 256, 128
    g = torch.Generator(device="cpu").manual_seed(2000 + int(block_hout))
    Ws = [torch.randn(m, n, generator=g, dtype=torch.float32).to(dev) for _ in range(B)]
    Hs = [_make_spd(n, seed=2100 + i, dev=dev) for i in range(B)]
    if block_hout:
        Hops = [
            prepare_hout_blocks(
                torch.stack([_make_spd(128, seed=2200 + i * 4 + k, dev=dev) for k in range(m // 128)], dim=0),
                0.01,
            )
            for i in range(B)
        ]
    else:
        Hops = [prepare_hout(_make_spd(m, seed=2300 + i, dev=dev), 0.01) for i in range(B)]

    monkeypatch.setattr(fq_twosided, "_ENABLE_BATCHED_2S", False)
    res_ref = round_items(
        [
            Item(name=f"d{i}", W=Ws[i].clone(), H=Hs[i], Hop=Hops[i].clone(), q=cc.quantizer(f"d{i}", fp32_scales=True, srow_refit=True))
            for i in range(B)
        ],
        damp=0.01,
    )

    monkeypatch.setattr(fq_twosided, "_ENABLE_BATCHED_2S", True)
    res_fast = round_items(
        [
            Item(name=f"d{i}", W=Ws[i].clone(), H=Hs[i], Hop=Hops[i].clone(), q=cc.quantizer(f"d{i}", fp32_scales=True, srow_refit=True))
            for i in range(B)
        ],
        damp=0.01,
    )

    for i in range(B):
        k = f"d{i}"
        assert torch.equal(res_fast[k].states, res_ref[k].states), f"{code_name} blk={block_hout} {k}: states drift"
        assert torch.equal(res_fast[k].s, res_ref[k].s), f"{code_name} blk={block_hout} {k}: s_row drift"
        assert torch.equal(res_fast[k].Q, res_ref[k].Q), f"{code_name} blk={block_hout} {k}: Q drift"


@needs_sm80
@pytest.mark.parametrize("code_name", ["fq2", "fq4"])
def test_s5_twosided_triangular_finish_0bit_exact(monkeypatch, code_name: str) -> None:
    """Triangular chunked finish() on wide dense (T >= 64, n >= 2048) matches unchunked bmm 0-bit exact."""
    dev = torch.device("cuda:0")
    cc = CodeChoice(code_name, "1x", snapshot="2.0-dev", starts=1)
    m, n = 1088, 2560  # R=68 -> T up to 68 (>= 64), n=2560 (>= 2048) triggers triangular chunking
    g = torch.Generator(device="cpu").manual_seed(3000)
    W = torch.randn(m, n, generator=g, dtype=torch.float32).to(dev)
    H = _make_spd(n, seed=3001, dev=dev)
    Hop = prepare_hout(_make_spd(m, seed=3002, dev=dev), 0.01)

    monkeypatch.setattr(fq_twosided, "_ENABLE_TRI_FINISH", False)
    r_ref = round_items(
        [Item(name="w", W=W.clone(), H=H, Hop=Hop.clone(), q=cc.quantizer("w", fp32_scales=True, srow_refit=True))],
        damp=0.01,
    )["w"]

    monkeypatch.setattr(fq_twosided, "_ENABLE_TRI_FINISH", True)
    r_fast = round_items(
        [Item(name="w", W=W.clone(), H=H, Hop=Hop.clone(), q=cc.quantizer("w", fp32_scales=True, srow_refit=True))],
        damp=0.01,
    )["w"]

    assert torch.equal(r_fast.states, r_ref.states)
    assert torch.equal(r_fast.s, r_ref.s)
    assert torch.equal(r_fast.Q, r_ref.Q)


@needs_sm80
@pytest.mark.parametrize("fp32_scales", [False, True])
@pytest.mark.parametrize("shape", [(10240, 256), (256, 512), (128, 192)])
def test_s5_plain8_triton_0bit_exact(monkeypatch, fp32_scales: bool, shape: tuple[int, int]) -> None:
    """Triton d=1 lazy-block kernel matches scalar Plain8 LDLQ 0-bit exact across large m and tail shapes."""
    dev = torch.device("cuda:0")
    m, n = shape
    g = torch.Generator(device="cpu").manual_seed(4000 + m + n)
    W = torch.randn(m, n, generator=g, dtype=torch.float32).to(dev)
    H = _make_spd(n, seed=4100 + n, dev=dev)
    H[:, 3] = 0.0
    H[3, :] = 0.0

    # Plain8
    monkeypatch.setattr(fq_rfast, "_ENABLE_PLAIN_TRITON", False)
    r_ref = round_items(
        [Item(name="p8", W=W.clone(), H=H, q=Plain8Quantizer("p8", fp32_scales=fp32_scales), consume_w=True)],
        damp=0.01,
    )["p8"]

    monkeypatch.setattr(fq_rfast, "_ENABLE_PLAIN_TRITON", True)
    r_fast = round_items(
        [Item(name="p8", W=W.clone(), H=H, q=Plain8Quantizer("p8", fp32_scales=fp32_scales), consume_w=True)],
        damp=0.01,
    )["p8"]

    assert torch.equal(r_fast.u8, r_ref.u8), f"plain8 {shape} fp32={fp32_scales}: u8 drift"
    assert torch.equal(r_fast.s, r_ref.s), f"plain8 {shape} fp32={fp32_scales}: s drift"
    assert torch.equal(r_fast.Q, r_ref.Q), f"plain8 {shape} fp32={fp32_scales}: Q drift"


@needs_sm80
def test_s5_srow_refit_algebraic_hout_guard_accept_and_reject() -> None:
    """Algebraic H_out guard matches direct quadratic evaluation on accept and rejects H_out-worsening refits."""
    dev = torch.device("cuda:0")
    cc = CodeChoice("fq4", "1x", snapshot="2.0-dev", starts=1)
    q = cc.quantizer("w", fp32_scales=True, srow_refit=True)
    m, n = 256, 256
    g = torch.Generator(device="cpu").manual_seed(5000)
    W = torch.randn(m, n, generator=g, dtype=torch.float32).to(dev)
    H = _make_spd(n, seed=5001, dev=dev)
    Ho_dense = prepare_hout(_make_spd(m, seed=5002, dev=dev), 0.01)
    Ho_blk = prepare_hout_blocks(torch.stack([_make_spd(128, seed=5010 + k, dev=dev) for k in range(2)], dim=0), 0.01)
    Q = W * 0.92 + 0.05 * torch.randn(m, n, generator=g, dtype=torch.float32).to(dev)
    s_init = torch.full((m,), 0.5, dtype=torch.float32, device=dev)

    # 1. Accept case (both 2D dense and 3D block H_out)
    for Ho in (Ho_dense, Ho_blk):
        Q_new, s_new = q.refit_row_scales(W, H, Q, s_init=s_init, H_out=Ho)
        assert not torch.equal(s_new, s_init)
        H32 = 0.5 * (H + H.T)
        D_old = (Q - W).double()
        D_new = (Q_new - W).double()
        if Ho.ndim == 2:
            Ho64 = 0.5 * (Ho.double() + Ho.double().T)
            e_old = float(((Ho64 @ D_old) * (D_old @ H32.double())).sum().item())
            e_new = float(((Ho64 @ D_new) * (D_new @ H32.double())).sum().item())
        else:
            nb, bs, _ = Ho.shape
            Ho64 = 0.5 * (Ho.double() + Ho.double().mT)
            e_old = float((torch.bmm(Ho64, D_old.view(nb, bs, n)).view(m, n) * (D_old @ H32.double())).sum().item())
            e_new = float((torch.bmm(Ho64, D_new.view(nb, bs, n)).view(m, n) * (D_new @ H32.double())).sum().item())
        assert e_new < e_old

    # 2. Planted H_out-worsening case: strongly coupled off-diagonal Ho makes row-independent scaling worse -> MUST reject!
    m2, n2 = 32, 32
    H2 = torch.eye(n2, device=dev, dtype=torch.float32)
    Q2 = torch.ones(m2, n2, device=dev, dtype=torch.float32)
    W2 = Q2.clone()
    W2[0] = 1.2 * Q2[0]
    W2[1] = 0.8 * Q2[1]
    # Construct SPD Ho where rows 0 and 1 have strong negative coupling with large residual on row 1
    # Make row 0 want alpha > 1 while row 1 has large error in opposite direction coupled to row 0:
    W2[1] = -2.0 * Q2[1]  # row 1 rejected (num < 0), D[1] = +3*Q2[1]; row 0 wants alpha=1.2, dQ[0]=+0.2*Q2[0]
    Ho_bad = torch.eye(m2, device=dev, dtype=torch.float64)
    Ho_bad[0, 1] = Ho_bad[1, 0] = 0.99  # positive coupling: D_old[1] = +3, dQ[0] = +0.2 -> cross term +2*0.99*3*0.2 > 0!
    s2 = torch.ones(m2, device=dev, dtype=torch.float32)
    Q2_out, s2_out = q.refit_row_scales(W2, H2, Q2, s_init=s2, H_out=Ho_bad)
    assert torch.equal(s2_out, s2), "planted H_out-worsening refit must be rejected!"
    assert torch.equal(Q2_out, Q2)


@needs_sm80
def test_s5_hadamard_cached_and_b1_0bit_exact() -> None:
    """Cached signs and b==1 identity fast path match direct Hadamard rotation 0-bit exact."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(6000)
    W = torch.randn(128, 256, generator=g, dtype=torch.float32).to(dev)
    H = _make_spd(256, seed=6001, dev=dev)
    U = RHT(256, seed=11, max_block=128, device=dev)
    V = RHT(128, seed=12, max_block=128, device=dev)
    Wr1 = rotate_weight(W, U, V)
    Wr2 = rotate_weight(W, U, V)  # hits cached fp64 signs
    assert torch.equal(Wr1, Wr2)
    assert torch.allclose(unrotate_weight(Wr1, U, V), W, rtol=1e-6, atol=1e-6)
    Hr1 = rotate_hessian(H, U)
    Hr2 = rotate_hessian(H, U)
    assert torch.equal(Hr1, Hr2)

    # b == 1 identity fast path
    U1 = RHT(256, seed=13, max_block=1, device=dev)
    V1 = RHT(128, seed=14, max_block=1, device=dev)
    assert U1.b == 1 and V1.b == 1
    assert torch.equal(rotate_weight(W, U1, V1), W)
    assert torch.equal(unrotate_weight(W, U1, V1), W)
    assert torch.equal(rotate_hessian(H, U1), H)


@needs_sm80
def test_s5_planted_faults_go_red() -> None:
    """Planted NaN/Inf in Triton plain8, batched 1-sided LDLQ, and 1-bit state flip control MUST fail."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(7000)
    W = torch.randn(64, 128, generator=g, dtype=torch.float32).to(dev)
    H = _make_spd(128, seed=7001, dev=dev)

    # 1. Planted NaN / Inf in Triton plain8 -> MUST raise HessianError
    for bad in (float("nan"), float("inf")):
        W_bad = W.clone()
        W_bad[17, 42] = bad
        with pytest.raises(HessianError):
            ldlq(W_bad, H, Plain8Quantizer("bad_p8", fp32_scales=True), damp=0.01)

    # 2. Planted NaN in batched 1-sided LDLQ -> MUST raise ValueError/HessianError
    cc = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)
    W_nan = W.clone()
    W_nan[3, 9] = float("nan")
    with pytest.raises((ValueError, HessianError)):
        round_items(
            [
                Item(name="ok", W=W.clone(), H=H, q=cc.quantizer("ok", fp32_scales=True)),
                Item(name="bad", W=W_nan, H=H, q=cc.quantizer("bad", fp32_scales=True)),
            ],
            damp=0.01,
        )

    # 3. Planted 1-bit state flip control: assert parity detector catches 1-bit corruption
    r = round_items([Item(name="ctrl", W=W.clone(), H=H, q=cc.quantizer("ctrl", fp32_scales=True))], damp=0.01)["ctrl"]
    corrupted = r.states.clone()
    corrupted[0, 0, 0] ^= 1
    assert not torch.equal(r.states, corrupted)


@pytest.mark.parametrize("rows,cols", [(3, 5), (5, 3), (5, 1), (1, 5)])
def test_feedback_prefix_storage_and_waves(rows, cols):
    from fitq.convert.twosided_batched import _feedback_prefix, _feedback_wave

    old = torch.randn(rows, 3, 16, cols * 16)
    gm = old.transpose(0, 1).contiguous().transpose(0, 1)
    for s in range(rows + cols - 1):
        k = min(rows, s + 1)
        lo, hi = max(0, s - rows + 1), min(cols - 1, s)
        ref = old[:k].transpose(0, 1).reshape(3, k * 16, -1)
        got = _feedback_prefix(gm, k)
        assert got.data_ptr() == gm.data_ptr()
        assert got[1].unsqueeze(0).stride() == ref[1:2].stride()
        assert torch.equal(got, ref) and not torch.equal(got.roll(1, 0), ref)
        wave = _feedback_wave(gm, k, lo, hi, 16)
        expected = old[:k].view(k, 3, 16, cols, 16)[:, :, :, lo:hi+1].permute(
            3, 1, 0, 2, 4).reshape(-1, k * 16, 16)
        assert torch.equal(wave, expected)
        if lo == hi:
            assert wave[1].unsqueeze(0).stride() == expected[1:2].stride()
        else:
            assert wave.stride() == expected.stride()
        if cols > 1 and s == rows + cols - 2:
            assert not torch.equal(wave, _feedback_wave(gm, k, lo-1, hi-1, 16))
        update = torch.randn_like(old[:k, :, :, lo*16:])
        old[:k, :, :, lo*16:].add_(update)
        gm[:k, :, :, lo*16:].add_(update)
        assert torch.equal(gm, old)


@pytest.mark.parametrize("bad", range(6))
def test_deferred_job_validation_before_wave(monkeypatch, bad):
    mod = fq_twosided
    class Quant:
        block_cols = 16

        def fit(self, *args):
            pass

        def group_cols(self, n):
            return n

    specs, inputs, outputs = [], {}, {}
    for i in range(3):
        w, h, hop, ui, uo = [torch.eye(16) for _ in range(5)]
        dead = torch.ones(16, dtype=torch.bool)
        rev, ui3 = torch.eye(16)[None], torch.eye(16)[None]
        if i == 1 and bad != 2:
            [w, uo, None, ui, rev, ui3][bad].flatten()[0] = float("nan")
        if i == 2:
            w[0, 0] = float("inf")
        specs.append((w, h, hop, Quant(), f"job{i}"))
        inputs[id(h)] = (dead, ui, rev, ui3)
        outputs[id(hop)] = uo
    if bad == 2:
        inv = mod._diag_block_inv
        target = outputs[id(specs[1][2])]
        monkeypatch.setattr(mod, "_diag_block_inv", lambda u, b: inv(u, b) * (float("inf") if u is target else 1))
    monkeypatch.setattr(mod, "_batch_precompute_ldlq2_multi", lambda *_: (inputs, outputs))
    monkeypatch.setattr(mod, "_lockstep", lambda *a, **kw: pytest.fail("wave entered"))
    message = "weight matrix contains non-finite values" if bad == 0 else "non-finite two-sided Hessian factor"
    for enabled in (False, True):
        monkeypatch.setattr(mod, "_can_batch_validation", lambda *_: enabled)
        with pytest.raises(ValueError, match=f"^job1: {message}$"):
            mod.ldlq2_multi(specs, 0.01)
