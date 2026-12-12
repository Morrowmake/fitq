# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for T1 encoder occupancy gating, fused out_dec, unchunked persistent batching,
fused row-major 16x16 LDLQ prologue/epilogue, and 1-sync device status_acc across all 7 FITQ 1.0 codes."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.convert.enc.pmvit import KernelStatusError, deferred_status
from fitq.convert.rounding import ldlq, ldlq_multi
from fitq.convert.runtime.build import load
from fitq.convert.trellis import _TileTrellisQuantizer
from fitq.convert.twosided import Item, prepare_hout, prepare_hout_blocks, round_items
from fitq.format.codes import CodeChoice


def _sm80_plus() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


needs_sm80 = pytest.mark.skipif(not _sm80_plus(), reason="sm_80+ CUDA GPU required")


def _make_spd(n: int, seed: int, device: torch.device, dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float64)
    H = (A @ A.T) / n + 0.25 * torch.eye(n, dtype=torch.float64)
    return (0.5 * (H + H.T)).to(device=device, dtype=dtype)


def test_t1_source_and_99kib_occupancy_invariants():
    """Verify 99 KiB SMEM occupancy gating, encode_tiles_ldlq, status_acc, and zero host sync in all 3 fused kernels."""
    enc_dir = Path(pmvit.__file__).resolve().parent
    sm12x_src = (enc_dir / "pmsplit_sm12x.cu").read_text(encoding="utf-8")
    q2_src = (enc_dir / "pmsplit_q2_fused.cu").read_text(encoding="utf-8")
    syav_src = (enc_dir / "syav_fused.cu").read_text(encoding="utf-8")

    for name, src in (("pmsplit_sm12x.cu", sm12x_src), ("pmsplit_q2_fused.cu", q2_src), ("syav_fused.cu", syav_src)):
        assert "cudaStreamSynchronize(" not in src, f"{name}: forbidden host sync"
        assert "encode_tiles_ldlq" in src, f"{name}: missing encode_tiles_ldlq"
        assert "status_acc" in src, f"{name}: missing status_acc"
        assert "__fdiv_rn(" in src and "__fmul_rn(" in src and "__fsub_rn(" in src, f"{name}: missing IEEE-754 intrinsics"

    # 99 KiB SMEM occupancy guards on pmsplit_sm12x.cu and pmsplit_q2_fused.cu
    assert "6 * (smem_512 + 1024) <= di.smem_per_sm" in sm12x_src
    assert "3 * (smem_1024 + 1024) <= di.smem_per_sm" in sm12x_src
    assert "2 * (smem_2048 + 1024) <= di.smem_per_sm" in sm12x_src

    assert "6 * (smem_512 + 1024) <= di.smem_per_sm" in q2_src
    assert "3 * (smem_1024 + 1024) <= di.smem_per_sm" in q2_src
    assert "2 * (smem_2048 + 1024) <= di.smem_per_sm" in q2_src
    assert "dispatch_one<1024, 512, 2, 2>" in q2_src
    assert "dispatch_one<2048, 1024, 1, 2>" in q2_src

    # syav_fused must never set F->T_hi on duplicate-inflated (!mate && Kcur > 1) overflow
    assert "if (mate || Kcur == 1)" in syav_src
    assert "if (mate || Kcur == 1 || rho <= 1.25f)" not in syav_src


def test_t1_python_dispatch_helpers_cpu():
    """Verify uses_bounded_bt and ldlq_fused_ok return False cleanly on CPU tensors."""
    pm = CodeChoice("t4", effort="keep512", snapshot="1.0").pm
    X = torch.zeros(4, 64, 4, dtype=torch.float32)
    X_raw = torch.zeros(64, 16, dtype=torch.float32)
    assert not pm.uses_bounded_bt(X)
    assert not pm.ldlq_fused_ok(X_raw)


@needs_sm80
def test_cuda_encode_and_decode_all_7_codes_exact():
    """PMCode.encode_and_decode matches encode + decode bit-for-bit across all 7 FITQ 1.0 codes."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(20261211)
    X = torch.randn(32, 64, 4, generator=g, dtype=torch.float32).to(dev)
    X[5] *= 1e18  # exercise on-stream retry path too!

    n_compared = 0
    for cname, K in (
        ("t2", 2048),
        ("t2p5", 1024),
        ("t3", 512),
        ("t3p5", 512),
        ("t3p5", 1024),
        ("t4", 512),
        ("t4", 1024),
        ("t5", 512),
        ("t6", 512),
    ):
        pm = CodeChoice(cname, effort=f"keep{K}", snapshot="1.0").pm
        assert pm.uses_bounded_bt(X, K), f"expected uses_bounded_bt=True for {cname} K={K}"
        st_ed, dec_ed = pm.encode_and_decode(X, True)
        st_ref = pm.encode(X, True)
        dec_ref = pm.decode(st_ref)
        assert torch.equal(st_ed, st_ref), f"{cname} K={K}: encode_and_decode states mismatch"
        assert float((dec_ed - dec_ref).abs().max().item()) == 0.0, f"{cname} K={K}: out_dec drift"
        n_compared += X.shape[0]
    assert n_compared > 0


@needs_sm80
def test_cuda_encode_tiles_ldlq_all_7_codes_strided_and_retry_exact():
    """Fused row-major 16x16 encode_tiles_ldlq matches unfused (X_raw / s) -> encode -> decode * s
    and (X_raw - out_dec) with 0-bit states and 0.0 max_abs across all 7 codes, strided buffers, and retry tiles."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(20261212)
    B = 24
    m = B * 16
    # Non-contiguous strided parent buffers matching rounding.py W1[:, j:j+16] (stride 128) & Q[:, col:col+16] (stride 256)
    W_parent = torch.randn(m, 128, generator=g, dtype=torch.float32).to(dev)
    W_parent[3 * 16 + 5, 32 + 9] = 1e18  # single huge element (> X_LIMIT=1e15) forces on-stream retry
    W_parent[7 * 16 : 8 * 16, 32:48] *= 1e16  # whole-tile huge (> X_LIMIT=1e15, finite sum of squares) forces retry
    X_raw_strided = W_parent[:, 32:48]
    assert X_raw_strided.stride() == (128, 1)

    s_row = (torch.rand(m, generator=g, dtype=torch.float32) * 1.5 + 0.25).half().float().to(dev)
    X_scaled_ref = (X_raw_strided / s_row[:, None]).reshape(B, 64, 4).contiguous()

    n_compared = 0
    for cname, K in (
        ("t2", 2048),
        ("t2p5", 1024),
        ("t3", 512),
        ("t3p5", 512),
        ("t3p5", 2048),
        ("t4", 512),
        ("t4", 1024),
        ("t5", 512),
        ("t6", 512),
    ):
        pm = CodeChoice(cname, effort=f"keep{K}", snapshot="1.0").pm
        assert pm.ldlq_fused_ok(X_raw_strided, K)

        Q_parent = torch.full((m, 256), -123.0, dtype=torch.float32, device=dev)
        out_strided = Q_parent[:, 64:80]
        diff_out = torch.empty((m, 16), dtype=torch.float32, device=dev)

        with deferred_status(every=32) as dctx:
            st_f = pm.encode_ldlq_fused(X_raw_strided, s_row, out_dec=out_strided, diff_out=diff_out)
            assert dctx.flushes == 0
        assert dctx.flushes == 1

        st_ref = pm.encode(X_scaled_ref, True)
        dec_ref = pm.decode(st_ref).reshape(m, 16) * s_row[:, None]
        diff_ref = X_raw_strided - dec_ref

        assert torch.equal(st_f, st_ref), f"{cname} K={K}: fused LDLQ states != unfused"
        assert float((out_strided - dec_ref).abs().max().item()) == 0.0, f"{cname} K={K}: strided out_dec drift"
        assert float((diff_out - diff_ref).abs().max().item()) == 0.0, f"{cname} K={K}: diff_out drift"
        # Neighbor columns in Q_parent must remain completely untouched
        assert float((Q_parent[:, :64] + 123.0).abs().max().item()) == 0.0
        assert float((Q_parent[:, 80:] + 123.0).abs().max().item()) == 0.0
        n_compared += B
    assert n_compared > 0


@needs_sm80
@pytest.mark.parametrize("name,keep", [("t2", 2048), ("t3", 128)])
def test_cuda_syav_ldlq_matches_pmfast32(name, keep, monkeypatch):
    """Check fused states, scaled decode and residuals above the SM12x dispatch boundary."""
    pm = CodeChoice(name, effort=f"keep{keep}", snapshot="1.0").pm
    B = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count + 1
    g = torch.Generator().manual_seed(keep)
    X = torch.randn(B * 16, 16, generator=g).cuda()
    scales = (torch.rand(B * 16, generator=g) + 0.5).cuda()
    dec, diff = torch.empty_like(X), torch.empty_like(X)
    assert pm.ldlq_fused_ok(X, keep)
    # A spot-check fallback could replace the outputs under test.
    monkeypatch.setattr(pmvit, "SPOT_CALLS", 0)
    monkeypatch.setattr(pmvit, "SPOT_EVERY", 0)
    states = pm.encode_ldlq_fused(X, scales, out_dec=dec, diff_out=diff)
    monkeypatch.setattr(pmvit, "SYAV_FUSED_KERNEL", False)
    ref = pm.encode((X / scales[:, None]).reshape(B, 64, 4), True)
    ref_dec = pm.decode(ref).reshape_as(X) * scales[:, None]
    assert torch.equal(states, ref)
    assert torch.equal(dec, ref_dec)
    assert torch.equal(diff, X - ref_dec)


@needs_sm80
def test_cuda_onesided_and_twosided_ldlq_0bit_parity(monkeypatch):
    """Full one-sided (ldlq, ldlq_multi) and two-sided (row-major & col-major, dense & block-diag Hop)
    LDLQ runs with T1 fused kernel produce 0-bit identical Q, states, and scales vs unfused reference."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(20261213)
    W1 = torch.randn(128, 128, generator=g, dtype=torch.float32).to(dev)
    W2 = torch.randn(128, 128, generator=g, dtype=torch.float32).to(dev)
    W_col = W1.T.contiguous().T  # col-major stride (1, 128)
    assert W_col.stride() == (1, 128)
    H = _make_spd(128, seed=11, device=dev, dtype=torch.float32)
    Ho1 = prepare_hout(_make_spd(128, seed=12, device=dev), 0.01)
    Ho2 = prepare_hout(_make_spd(128, seed=13, device=dev), 0.01)
    Hob = prepare_hout_blocks(
        torch.stack([_make_spd(64, seed=20 + i, device=dev) for i in range(2)], dim=0), 0.01
    )

    for cname, K in (("t2p5", 1024), ("t3p5", 512), ("t4", 512)):
        cc = CodeChoice(cname, effort=f"keep{K}", snapshot="1.0")

        # 1. One-sided solo + multi-job + two-sided (row-major, col-major, block-diag) WITH fused LDLQ
        res_fused = round_items(
            [
                Item(name="os_solo", W=W1.clone(), H=H, q=cc.quantizer("os_solo"), Hop=None),
                Item(name="os_m1", W=W1.clone(), H=H, q=cc.quantizer("os_m1"), Hop=None),
                Item(name="os_m2", W=W2.clone(), H=H, q=cc.quantizer("os_m2"), Hop=None),
                Item(name="ts_rm1", W=W1.clone(), H=H, q=cc.quantizer("ts_rm1"), Hop=Ho1),
                Item(name="ts_rm2", W=W2.clone(), H=H, q=cc.quantizer("ts_rm2"), Hop=Ho2),
                Item(name="ts_blk", W=W1.clone(), H=H, q=cc.quantizer("ts_blk"), Hop=Hob),
            ],
            damp=0.01,
        )
        res_col_fused = round_items(
            [Item(name="ts_cm", W=W_col.clone(), H=H, q=cc.quantizer("ts_cm"), Hop=Ho1)],
            damp=0.01,
        )

        # 2. Same items with ldlq_fused_ok forced False (pure unfused path)
        monkeypatch.setattr(pmvit.PMCode, "ldlq_fused_ok", lambda self, X_raw, keep=None: False)
        res_unfused = round_items(
            [
                Item(name="os_solo", W=W1.clone(), H=H, q=cc.quantizer("os_solo"), Hop=None),
                Item(name="os_m1", W=W1.clone(), H=H, q=cc.quantizer("os_m1"), Hop=None),
                Item(name="os_m2", W=W2.clone(), H=H, q=cc.quantizer("os_m2"), Hop=None),
                Item(name="ts_rm1", W=W1.clone(), H=H, q=cc.quantizer("ts_rm1"), Hop=Ho1),
                Item(name="ts_rm2", W=W2.clone(), H=H, q=cc.quantizer("ts_rm2"), Hop=Ho2),
                Item(name="ts_blk", W=W1.clone(), H=H, q=cc.quantizer("ts_blk"), Hop=Hob),
            ],
            damp=0.01,
        )
        res_col_unfused = round_items(
            [Item(name="ts_cm", W=W_col.clone(), H=H, q=cc.quantizer("ts_cm"), Hop=Ho1)],
            damp=0.01,
        )
        monkeypatch.undo()

        for k in res_fused:
            assert torch.equal(res_fused[k].states, res_unfused[k].states), f"{cname} {k}: states drift"
            assert torch.equal(res_fused[k].Q, res_unfused[k].Q), f"{cname} {k}: Q bit drift"
            assert torch.equal(res_fused[k].s, res_unfused[k].s), f"{cname} {k}: scale drift"
        assert torch.equal(res_col_fused["ts_cm"].states, res_col_unfused["ts_cm"].states), f"{cname} ts_cm: states drift"
        assert torch.equal(res_col_fused["ts_cm"].Q, res_col_unfused["ts_cm"].Q), f"{cname} ts_cm: Q drift"


@needs_sm80
def test_cuda_status_acc_and_spot_check_planted_controls_red(monkeypatch):
    """Planted NaN/+Inf/-Inf, 1e25 overflow, spot-check mismatch, and 1-bit flip MUST go RED."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(20261214)

    # 1. Planted NaN / +Inf / -Inf under 1-sync deferred status_acc across all 3 fused kernels
    for cname, K in (("t3", 512), ("t3p5", 512), ("t4", 512)):
        pm = CodeChoice(cname, effort=f"keep{K}", snapshot="1.0").pm
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            X_raw = torch.randn(64, 16, generator=g, dtype=torch.float32).to(dev)
            s_row = torch.ones(64, dtype=torch.float32, device=dev)
            X_raw[23, 7] = bad_val
            with pytest.raises(KernelStatusError, match="non-finite"):
                with deferred_status(every=32):
                    pm.encode_ldlq_fused(X_raw, s_row, out_dec=torch.empty_like(X_raw))

    # 2. Planted 1e25 overflow on syav_fused under 1-sync deferred status_acc
    pm_t3 = CodeChoice("t3", effort="keep512", snapshot="1.0").pm
    X_ov = torch.randn(64, 16, generator=g, dtype=torch.float32).to(dev)
    X_ov[10, 3] = 1e25
    with pytest.raises(KernelStatusError):
        with deferred_status(every=32):
            pm_t3.encode_ldlq_fused(X_ov, torch.ones(64, device=dev), out_dec=torch.empty_like(X_ov))

    # 3. Standing spot-check fallback in encode_ldlq_fused (forced SPOT_CALLS=1 + injected mismatch)
    pm_t4 = CodeChoice("t4", effort="keep512", snapshot="1.0").pm
    X_ok = torch.randn(64, 16, generator=g, dtype=torch.float32).to(dev)
    s_ok = torch.full((64,), 0.5, dtype=torch.float32, device=dev)
    out_dec = torch.empty_like(X_ok)
    diff_out = torch.empty_like(X_ok)
    monkeypatch.setattr(pmvit, "SPOT_CALLS", 1)
    monkeypatch.setattr(pmvit, "SPOT_RULE", "calls")
    orig_ref_enc = pm_t4._reference()._encode
    calls_seen = []

    def fake_ref_enc(X_in, keep, info):
        calls_seen.append(X_in.shape[0])
        res = orig_ref_enc(X_in, keep, info)
        if len(calls_seen) == 1:
            return res ^ 1  # force mismatch on spot sample to exercise full reference fallback!
        return res

    monkeypatch.setattr(pm_t4._reference(), "_encode", fake_ref_enc)
    st_fb = pm_t4.encode_ldlq_fused(X_ok, s_ok, out_dec=out_dec, diff_out=diff_out)
    assert len(calls_seen) == 2 and pm_t4.stats["spot_mismatch"] == 1
    dec_ref = pm_t4.decode(st_fb).reshape(64, 16) * s_ok[:, None]
    assert float((out_dec - dec_ref).abs().max().item()) == 0.0
    assert float((diff_out - (X_ok - dec_ref)).abs().max().item()) == 0.0

    # 4. Unchunked persistent batching: B=5120 on t4 K=1024 uses 1 call (vs legacy 2 chunks)
    monkeypatch.setattr(pmvit, "SPOT_CALLS", 0)
    cc_t4 = CodeChoice("t4", effort="keep1024", snapshot="1.0")
    q_big = cc_t4.quantizer("big")
    W_big = torch.randn(5120 * 16, 16, generator=g, dtype=torch.float32).to(dev)
    q_big.fit(W_big, None)
    q_big.fit_group(W_big, 0)
    orig_fused = pmvit.PMCode.encode_ldlq_fused
    fused_calls = []

    def spy_fused(self, *args, **kwargs):
        fused_calls.append(args[0].shape[0] // 16)
        return orig_fused(self, *args, **kwargs)

    monkeypatch.setattr(pmvit.PMCode, "encode_ldlq_fused", spy_fused)
    out_big = type(q_big).quantize_many([q_big], [W_big], [0])[0]
    assert fused_calls == [5120], f"expected single unchunked 5120-tile launch, got {fused_calls}"
    assert out_big.shape == W_big.shape

    # 5. syav_fused t2 poisoned-T_hi fix: tile 1129 (K=1024) & tile 382 (K=2048) stay on fast path
    #    (previously triggered 175-328 ms syav_retry_kern<8>) and remain 0-bit identical to pmfast32.
    import time

    for K, seed, idx, max_ms in ((1024, 20261211, 1129, 40.0), (2048, 123, 382, 50.0)):
        gt = torch.Generator(device="cpu").manual_seed(seed)
        Xt = torch.randn(idx + 1, 64, 4, generator=gt, dtype=torch.float32)[idx : idx + 1].contiguous().to(dev)
        pm_t2 = CodeChoice("t2", effort=f"keep{K}", snapshot="1.0").pm
        # Warmup once, then measure
        st_fast = pm_t2.encode(Xt, True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        st_fast = pm_t2.encode(Xt, True)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < max_ms, f"t2 K={K} tile {idx} took {dt_ms:.1f} ms (>= {max_ms} ms; regressed to retry kernel)"
        monkeypatch.setattr(pmvit, "SYAV_FUSED_KERNEL", False)
        st_ref = pm_t2.encode(Xt, True)
        monkeypatch.setattr(pmvit, "SYAV_FUSED_KERNEL", True)
        assert torch.equal(st_fast, st_ref), f"t2 K={K} tile {idx}: syav_fused != pmfast32"

    pmvit.clear_workspaces()
