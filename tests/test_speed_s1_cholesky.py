# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for Track S1: hardware FP64-tier detection, overlapped CPU-BLAS FP64 Cholesky, and GPU fast path."""
from __future__ import annotations

import pytest
import torch

from fitq.convert import cholesky as fq_chol
from fitq.convert.cholesky import (
    CholeskyPrefetcher,
    _classify_compute_capability,
    cholesky_device_mode,
    clear_cholesky_cache,
    is_low_fp64_gpu,
    probe_fp64_cholesky_speed,
    should_use_cpu_cholesky,
)
from fitq.convert.rounding import (
    HessianError,
    hinv_chol,
    hinv_chol_batch,
    ldlq,
    ldlq_multi,
    precompute_ldlq,
    precompute_ldlq_batch,
    proxy_error,
)
from fitq.convert.twosided import (
    Item,
    _Capture,
    precompute_twosided_in,
    precompute_twosided_in_batch,
    prepare_hout,
    prepare_hout_blocks,
    round_items,
)
from fitq.format.codes import CodeChoice


def _make_spd(n: int, *, seed: int, device: torch.device, cond: float = 50.0, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    eigs = torch.logspace(0.0, torch.log10(torch.tensor(cond, dtype=torch.float64)).item(), n, dtype=torch.float64)
    H = (Q * eigs.unsqueeze(0)) @ Q.T
    H = 0.5 * (H + H.T)
    return H.to(device=device, dtype=dtype)


def _make_spd_batch(B: int, n: int, *, seed: int, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(B, n, min(n, 48), generator=g, dtype=torch.float64)
    H = torch.bmm(A, A.transpose(1, 2)) / max(1, A.shape[-1])
    H += 0.25 * torch.eye(n, dtype=torch.float64).unsqueeze(0)
    return H.to(device=device, dtype=dtype)


def test_compute_capability_classification_and_env_validation(monkeypatch):
    # Full-rate 1/2-FP64 datacenter architectures -> False
    for cap in ((6, 0), (7, 0), (8, 0), (9, 0), (10, 0), (10, 3)):
        assert _classify_compute_capability(*cap) is False, f"datacenter cap {cap} misclassified"

    # 1/64-FP64 consumer / workstation / inference architectures -> True
    for cap in ((7, 5), (8, 6), (8, 7), (8, 9), (12, 0), (12, 1)):
        assert _classify_compute_capability(*cap) is True, f"consumer cap {cap} misclassified"

    # Unknown future architecture -> None (triggers micro-probe fallback)
    assert _classify_compute_capability(13, 0) is None

    # Non-CUDA devices always return False
    assert is_low_fp64_gpu(torch.device("cpu")) is False
    assert should_use_cpu_cholesky(torch.device("cpu"), 4096) is False

    # Env override validation (refuses unknown strings loudly)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "auto")
    assert cholesky_device_mode() == "auto"
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "CPU")
    assert cholesky_device_mode() == "cpu"
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
    assert cholesky_device_mode() == "gpu"
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "fp32_bogus")
    with pytest.raises(ValueError, match="FITQ_CHOLESKY_DEVICE"):
        cholesky_device_mode()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_is_low_fp64_gpu_and_auto_routing_with_mocked_skus_cuda(monkeypatch):
    dev = torch.device("cuda:0")
    clear_cholesky_cache()

    # Verify actual device matches its compute capability
    real_cap = torch.cuda.get_device_capability(dev)
    expected_real = _classify_compute_capability(*real_cap)
    if expected_real is not None:
        assert is_low_fp64_gpu(dev) is expected_real
        if expected_real is False:
            monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "auto")
            assert should_use_cpu_cholesky(dev, 4096) is False

    # Mock a 1/64-FP64 consumer GPU (e.g. RTX 3090 sm_86 and RTX 5090 sm_120) with CPU faster in probe
    for consumer_cap in ((8, 6), (8, 9), (12, 0), (12, 1)):
        clear_cholesky_cache()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None, c=consumer_cap: c)
        monkeypatch.setattr(
            fq_chol,
            "probe_fp64_cholesky_speed",
            lambda _d=None, dim=4096: {"dim": dim, "gpu_ms": 40.0, "cpu_ms": 8.0, "cpu_faster": True},
        )
        assert is_low_fp64_gpu(dev) is True
        monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "auto")
        # Small/MoE matrices (D <= 2048) stay on GPU; large dense matrices (D >= 4096) route to CPU-BLAS
        assert should_use_cpu_cholesky(dev, 128) is False
        assert should_use_cpu_cholesky(dev, 512) is False
        assert should_use_cpu_cholesky(dev, 2048) is False
        assert should_use_cpu_cholesky(dev, 4096) is True
        assert should_use_cpu_cholesky(dev, 17408) is True
        # Explicit overrides always win
        monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
        assert should_use_cpu_cholesky(dev, 4096) is False
        monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "cpu")
        assert should_use_cpu_cholesky(dev, 128) is True

    # Async background prefetch activates for D >= 4096 on 1/64-FP64 GPUs even if single-call CPU is slower
    clear_cholesky_cache()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 6))
    monkeypatch.setattr(
        fq_chol,
        "probe_fp64_cholesky_speed",
        lambda _d=None, dim=4096: {"dim": dim, "gpu_ms": 10.0, "cpu_ms": 30.0, "cpu_faster": False},
    )
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "auto")
    assert should_use_cpu_cholesky(dev, 4096, for_async_prefetch=False) is False
    assert should_use_cpu_cholesky(dev, 4096, for_async_prefetch=True) is True
    assert should_use_cpu_cholesky(dev, 2048, for_async_prefetch=True) is False

    # Unknown future SM (13, 0) falls back to micro-probe
    clear_cholesky_cache()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (13, 0))
    monkeypatch.setattr(
        fq_chol,
        "probe_fp64_cholesky_speed",
        lambda _d=None, dim=4096: {"dim": dim, "gpu_ms": 50.0, "cpu_ms": 10.0, "cpu_faster": True},
    )
    assert is_low_fp64_gpu(dev) is True
    clear_cholesky_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_probe_fp64_cholesky_speed_contract_cuda():
    res = probe_fp64_cholesky_speed(torch.device("cuda:0"), dim=512)
    assert res["dim"] == 512
    assert res["gpu_ms"] > 0.0
    assert res["cpu_ms"] > 0.0
    assert isinstance(res["cpu_faster"], bool)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_planted_fp32_cholesky_control_is_red_and_exact_fp64_is_green_cuda(monkeypatch):
    """Planted-fault RED control: FP32 Cholesky fails catastrophically while CPU/GPU FP64 stay exact."""
    dev = torch.device("cuda:0")
    # 1) Well-conditioned (cond=1e4): CPU vs GPU FP64 <= 1e-12 relative error
    H4 = _make_spd(128, seed=76, device=dev, cond=1e4, dtype=torch.float64)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
    U4_gpu = hinv_chol(H4, "cond1e4-gpu", mode="fp64", out_dtype=torch.float64)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "cpu")
    U4_cpu = hinv_chol(H4, "cond1e4-cpu", mode="fp64", out_dtype=torch.float64)
    rel_err4 = float(((U4_cpu - U4_gpu).abs().max() / U4_gpu.abs().max()).item())
    assert rel_err4 <= 1e-12, f"CPU vs GPU FP64 exceeded 1e-12 at cond=1e4: rel_err={rel_err4:.3e}"
    assert U4_cpu.device == dev
    assert U4_cpu.stride(-2) == 1 and U4_cpu.stride(-1) == 128

    # 2) Ill-conditioned (cond=1e6): CPU vs GPU FP64 <= 1e-10 while planted FP32 diverges > 1e-3 (RED!)
    H6 = _make_spd(128, seed=77, device=dev, cond=1e6, dtype=torch.float64)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
    U_gpu = hinv_chol(H6, "cond1e6-gpu", mode="fp64", out_dtype=torch.float64)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "cpu")
    U_cpu = hinv_chol(H6, "cond1e6-cpu", mode="fp64", out_dtype=torch.float64)
    rel_err6 = float(((U_cpu - U_gpu).abs().max() / U_gpu.abs().max()).item())
    assert rel_err6 <= 1e-10, f"CPU vs GPU FP64 exceeded 1e-10 at cond=1e6: rel_err={rel_err6:.3e}"

    # Planted-fault RED control: FP32 Cholesky on same matrix diverges wildly (> 1e-3 relative error)
    Hrev32 = H6.float().flip(-2, -1)
    Lrev32 = torch.linalg.cholesky(Hrev32)
    eye32 = torch.eye(128, dtype=torch.float32, device=dev)
    U_fp32_bad = torch.linalg.solve_triangular(Lrev32, eye32, upper=False).flip(-2, -1).double()
    bad_rel_err = float(((U_fp32_bad - U_gpu).abs().max() / U_gpu.abs().max()).item())
    assert bad_rel_err > 1e-3, f"Planted FP32 fault failed to trigger RED control (err={bad_rel_err:.3e})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["fp64", "stock"])
def test_gpu_vs_cpu_fp64_parity_single_3d_and_batched_cuda(monkeypatch, mode: str):
    dev = torch.device("cuda:0")

    # 1) 2D single matrix
    H = _make_spd(256, seed=101, device=dev, cond=100.0, dtype=torch.float32)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
    U_gpu = hinv_chol(H, "s2d", mode=mode, out_dtype=torch.float64)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "cpu")
    U_cpu = hinv_chol(H, "s2d", mode=mode, out_dtype=torch.float64)
    max_err = float((U_cpu - U_gpu).abs().max().item())
    assert max_err <= 1e-12, f"2D {mode} max_err={max_err:.3e}"
    assert U_cpu.device == dev and U_cpu.stride(-2) == 1 and U_cpu.stride(-1) == 256

    # 2) 3D block-diagonal Hop ([4, 64, 64])
    H3 = _make_spd_batch(4, 64, seed=102, device=dev, dtype=torch.float64)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
    U3_gpu = hinv_chol(H3, "s3d", mode=mode, out_dtype=torch.float64)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "cpu")
    U3_cpu = hinv_chol(H3, "s3d", mode=mode, out_dtype=torch.float64)
    max_err3 = float((U3_cpu - U3_gpu).abs().max().item())
    assert max_err3 <= 1e-12, f"3D {mode} max_err={max_err3:.3e}"
    assert U3_cpu.stride(-2) == 1 and U3_cpu.stride(-1) == 64

    # 3) Batched hinv_chol_batch ([8, 128, 128])
    Hb = _make_spd_batch(8, 128, seed=103, device=dev, dtype=torch.float32)
    whats = [f"exp.{i}" for i in range(8)]
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
    Ub_gpu = hinv_chol_batch(Hb, whats, mode=mode, out_dtype=torch.float64)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "cpu")
    Ub_cpu = hinv_chol_batch(Hb, whats, mode=mode, out_dtype=torch.float64)
    max_err_b = float((Ub_cpu - Ub_gpu).abs().max().item())
    assert max_err_b <= 1e-12, f"batch {mode} max_err={max_err_b:.3e}"
    assert Ub_cpu.device == dev and Ub_cpu.stride(-2) == 1 and Ub_cpu.stride(-1) == 128


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("chol_dev", ["gpu", "cpu"])
def test_planted_psd_and_nan_failures_refuse_in_both_modes_cuda(monkeypatch, chol_dev: str):
    dev = torch.device("cuda:0")
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", chol_dev)

    H_bad = -torch.eye(64, dtype=torch.float32, device=dev)
    with pytest.raises(HessianError, match="planted\\.single"):
        hinv_chol(H_bad, "planted.single")

    Hb = _make_spd_batch(6, 64, seed=201, device=dev, dtype=torch.float32)
    whats = [f"layer.0.expert.{i}" for i in range(6)]
    Hb_npd = Hb.clone()
    Hb_npd[4] = -torch.eye(64, dtype=torch.float32, device=dev)
    with pytest.raises(HessianError, match="layer\\.0\\.expert\\.4"):
        hinv_chol_batch(Hb_npd, whats)

    Hb_nan = Hb.clone()
    Hb_nan[2, 5, 5] = float("nan")
    with pytest.raises(HessianError, match="layer\\.0\\.expert\\.2"):
        hinv_chol_batch(Hb_nan, whats)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("code_name", ["fq0p75", "fq1", "fq2", "fq4", "fq6"])
def test_ldlq_onesided_and_twosided_parity_gpu_vs_cpu_all_families_cuda(monkeypatch, code_name: str):
    """Verify 0-bit exact (or < 1e-6 proxy-neutral 1-ULP tie) LDLQ parity across all FITQ 2.0 families."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(300 + len(code_name))
    W = (torch.randn(64, 64, generator=g, dtype=torch.float32) * 0.08).to(dev)
    H = _make_spd(64, seed=310, device=dev, cond=40.0, dtype=torch.float32)
    Ho = _make_spd(64, seed=320, device=dev, cond=20.0, dtype=torch.float32)
    Hop = prepare_hout(Ho, 0.01)

    c = CodeChoice(code_name, "1x", snapshot="2.0-dev", starts=1)

    # One-sided LDLQ
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
    q_g = c.quantizer("w1", fp32_scales=True, srow_refit=False)
    cap_g = _Capture(q_g, *W.shape)
    Q_g = ldlq(W.clone(), H, q_g, damp=0.01, lazy=64, what="w1")

    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "cpu")
    q_c = c.quantizer("w1", fp32_scales=True, srow_refit=False)
    cap_c = _Capture(q_c, *W.shape)
    Q_c = ldlq(W.clone(), H, q_c, damp=0.01, lazy=64, what="w1")

    if not torch.equal(cap_g.states, cap_c.states):
        p_g = proxy_error(W, Q_g, H)
        p_c = proxy_error(W, Q_c, H)
        assert abs(p_g - p_c) / max(p_g, 1e-12) < 1e-6, f"{code_name} 1-sided proxy drift: {p_g} vs {p_c}"
    else:
        torch.testing.assert_close(Q_g, Q_c, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(q_g.s, q_c.s, rtol=1e-6, atol=1e-6)

    # Two-sided LDLQ
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
    r_g = round_items(
        [Item(name="w2", W=W.clone(), H=H, Hop=Hop.clone(), q=c.quantizer("w2", fp32_scales=True))],
        damp=0.01,
        lazy=64,
    )["w2"]
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "cpu")
    r_c = round_items(
        [Item(name="w2", W=W.clone(), H=H, Hop=Hop.clone(), q=c.quantizer("w2", fp32_scales=True))],
        damp=0.01,
        lazy=64,
    )["w2"]

    if not torch.equal(r_g.states, r_c.states):
        p_g = proxy_error(W, r_g.Q, H)
        p_c = proxy_error(W, r_c.Q, H)
        assert abs(p_g - p_c) / max(p_g, 1e-12) < 1e-6, f"{code_name} 2-sided proxy drift: {p_g} vs {p_c}"
    else:
        torch.testing.assert_close(r_g.Q, r_c.Q, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(r_g.s, r_c.s, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_twosided_multicode_prefetcher_and_batched_precompute_parity_cuda(monkeypatch):
    """Exercise multi-code CholeskyPrefetcher path in round_items + precompute_*_batch under CPU vs GPU."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(404)
    W0 = (torch.randn(64, 64, generator=g) * 0.05).to(dev)
    W1 = (torch.randn(64, 64, generator=g) * 0.05).to(dev)
    W2 = (torch.randn(64, 64, generator=g) * 0.05).to(dev)
    W3 = (torch.randn(64, 64, generator=g) * 0.05).to(dev)
    H_a = _make_spd(64, seed=410, device=dev, cond=30.0)
    H_b = _make_spd(64, seed=411, device=dev, cond=30.0)
    Hops = [prepare_hout(_make_spd(64, seed=420 + i, device=dev, cond=15.0), 0.01) for i in range(4)]

    c2 = CodeChoice("fq2", "1x", snapshot="2.0-dev", starts=1)
    c4 = CodeChoice("fq4", "1x", snapshot="2.0-dev", starts=1)

    def _run(chol_dev: str):
        monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", chol_dev)
        items = [
            Item(name="a0", W=W0.clone(), H=H_a, Hop=Hops[0].clone(), q=c2.quantizer("a0", fp32_scales=True)),
            Item(name="a1", W=W1.clone(), H=H_a, Hop=Hops[1].clone(), q=c2.quantizer("a1", fp32_scales=True)),
            Item(name="b0", W=W2.clone(), H=H_b, Hop=Hops[2].clone(), q=c4.quantizer("b0", fp32_scales=True)),
            Item(name="b1", W=W3.clone(), H=H_b, Hop=Hops[3].clone(), q=c4.quantizer("b1", fp32_scales=True)),
        ]
        return round_items(items, damp=0.01, lazy=64)

    res_gpu = _run("gpu")
    res_cpu = _run("cpu")
    for k, W_ref, H_ref in (("a0", W0, H_a), ("a1", W1, H_a), ("b0", W2, H_b), ("b1", W3, H_b)):
        if not torch.equal(res_gpu[k].states, res_cpu[k].states):
            pg = proxy_error(W_ref, res_gpu[k].Q, H_ref)
            pc = proxy_error(W_ref, res_cpu[k].Q, H_ref)
            assert abs(pg - pc) / max(pg, 1e-12) < 1e-6
        else:
            torch.testing.assert_close(res_gpu[k].Q, res_cpu[k].Q, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(res_gpu[k].s, res_cpu[k].s, rtol=1e-6, atol=1e-6)

    # Also exercise one-sided multi-batch CholeskyPrefetcher (e.g. gate_proj -> down_proj async prefetch)
    def _run_one(chol_dev: str):
        monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", chol_dev)
        items = [
            Item(name="g0", W=W0.clone(), H=H_a, q=c2.quantizer("g0", fp32_scales=True)),
            Item(name="d0", W=W2.clone(), H=H_b, q=c4.quantizer("d0", fp32_scales=True)),
        ]
        return round_items(items, damp=0.01, lazy=64)

    one_gpu = _run_one("gpu")
    one_cpu = _run_one("cpu")
    for k, W_ref, H_ref in (("g0", W0, H_a), ("d0", W2, H_b)):
        if not torch.equal(one_gpu[k].states, one_cpu[k].states):
            pg = proxy_error(W_ref, one_gpu[k].Q, H_ref)
            pc = proxy_error(W_ref, one_cpu[k].Q, H_ref)
            assert abs(pg - pc) / max(pg, 1e-12) < 1e-6
        else:
            torch.testing.assert_close(one_gpu[k].Q, one_cpu[k].Q, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(one_gpu[k].s, one_cpu[k].s, rtol=1e-6, atol=1e-6)

    # Also test CholeskyPrefetcher directly + precompute_ldlq_batch / precompute_twosided_in_batch CPU vs GPU
    with CholeskyPrefetcher(max_workers=2) as pf:
        pf.submit("x", lambda v: v + 1, 41)
        assert pf.get("x") == 42
        pf.submit("dup", lambda: 1)
        with pytest.raises(ValueError, match="duplicate key"):
            pf.submit("dup", lambda: 2)
        assert pf.get("dup") == 1

    Hs = [_make_spd(64, seed=500 + i, device=dev, cond=40.0) for i in range(4)]
    whats = [f"e.{i}" for i in range(4)]
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "gpu")
    p1_gpu = precompute_ldlq_batch(Hs, 0.01, 16, whats)
    p2_gpu = precompute_twosided_in_batch(Hs, 0.01, 16, whats)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "cpu")
    p1_cpu = precompute_ldlq_batch(Hs, 0.01, 16, whats)
    p2_cpu = precompute_twosided_in_batch(Hs, 0.01, 16, whats)
    for i in range(4):
        assert torch.equal(p1_gpu[i][0], p1_cpu[i][0])
        torch.testing.assert_close(p1_cpu[i][1], p1_gpu[i][1], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(p1_cpu[i][2], p1_gpu[i][2], rtol=1e-6, atol=1e-6)
        assert torch.equal(p2_gpu[i][0], p2_cpu[i][0])
        torch.testing.assert_close(p2_cpu[i][1], p2_gpu[i][1], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(p2_cpu[i][2], p2_gpu[i][2], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(p2_cpu[i][3], p2_gpu[i][3], rtol=1e-6, atol=1e-6)
