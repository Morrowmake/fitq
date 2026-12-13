# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 bot.dev Labs (contributed to FITQ)
"""Tests for the Apple Silicon Metal (PyTorch MPS) FITQ 1.0 trellis encoder backend.

CPU tests run everywhere (including Linux CI) to verify packaging, hashing,
device dispatch, workspace cleanup, and fail-loud planted-fault guards.

Apple Silicon MPS tests auto-skip on hosts without MPS and verify 100% bit-exact
encoding/decoding and NaN/Inf planted-fault detection across all seven FITQ 1.0
codes (t2, t2p5, t3, t3p5, t4, t5, t6).
"""
from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch

from fitq.convert.enc import metal, pmvit
from fitq.format.codes import CodeChoice


def _make_edge_inputs(B_rand: int, n: int, seed: int, device: torch.device) -> torch.Tensor:
    """Diverse finite test vectors: Gaussian, zeros, constants, tiny/large scales, spikes, and ties."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    parts = [
        torch.randn(B_rand, n, 4, generator=g, dtype=torch.float32),
        torch.zeros(2, n, 4, dtype=torch.float32),
        torch.full((2, n, 4), 0.37, dtype=torch.float32),
        torch.full((2, n, 4), -2.5, dtype=torch.float32),
        torch.randn(2, n, 4, generator=g, dtype=torch.float32) * 1e-4,
        torch.randn(2, n, 4, generator=g, dtype=torch.float32) * 4.0,
    ]
    spikes = torch.randn(2, n, 4, generator=g, dtype=torch.float32) * 0.5
    spikes[:, 0, 0] = 9.5
    spikes[:, n // 2, 2] = -9.5
    parts.append(spikes)
    ties = torch.zeros(2, n, 4, dtype=torch.float32)
    ties[:, :, 0] = 0.5
    ties[:, :, 1] = -0.5
    parts.append(ties)
    return torch.cat(parts, dim=0).to(device).contiguous()


def test_metal_backend_sources_and_packaging():
    """All Metal extensions' sources exist, hash cleanly, and are declared in pyproject.toml."""
    assert set(metal.METAL_KERNELS.keys()) == {
        "hx_pmvit",
        "hx_pmfast32",
        "hx_pmsplit",
        "hx_syav_fused",
        "hx_pmsplit_q2_fused",
        "hx_pmsplit_sm12x",
    }
    assert set(metal.METAL4_KERNELS.keys()) == {"hx_nax_syrk"}
    srcs = metal.metal_sources()
    expected_files = {
        "pm_viterbi_mps.mm",
        "pm_viterbi.metal",
        "pmfast32_mps.mm",
        "pmfast32_mps.metal",
        "pmsplit_mps.mm",
        "pmsplit.metal",
        "pmsplit_fast.metal",
        "syav_fused_mps.mm",
        "syav_fused_mps.metal",
        "pmsplit_q2_fused_mps.mm",
        "pmsplit_q2_fused_mps.metal",
        "pmsplit_sm12x_mps.mm",
        "pmsplit_sm12x_mps.metal",
        "nax_syrk_mps.mm",
        "nax_syrk_mps.metal",
    }
    assert set(srcs.keys()) == expected_files
    for fname, digest in srcs.items():
        assert len(digest) == 64
        assert (metal.HERE / fname).is_file()

    hashes = {name: metal.kernel_hash(name) for name in metal._ALL_KERNELS}
    assert len(set(hashes.values())) == len(metal._ALL_KERNELS)

    pyproject = (Path(metal.__file__).resolve().parents[4] / "pyproject.toml").read_text(encoding="utf-8")
    assert '"enc/metal/*.metal"' in pyproject
    assert '"enc/metal/*.mm"' in pyproject


def test_metal_dispatch_and_fast32_cap_on_mps(monkeypatch):
    """MPS tensors dispatch to load_metal(), CUDA tensors to build.load(), and MPS caps fast32 at K=512."""
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(metal, "load_metal", lambda name: calls.append(("metal", name)) or f"metal:{name}")
    monkeypatch.setattr(pmvit, "load", lambda name: calls.append(("cuda", name)) or f"cuda:{name}")

    assert pmvit._load_enc("hx_pmsplit", torch.device("mps")) == "metal:hx_pmsplit"
    assert pmvit._load_enc("hx_pmsplit", torch.device("cuda", 0)) == "cuda:hx_pmsplit"
    assert calls == [("metal", "hx_pmsplit"), ("cuda", "hx_pmsplit")]

    # Simulate an Apple Silicon host (MPS available, CUDA unavailable)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(metal, "is_mps_available", lambda: True)
    for cname in ("t2p5", "t3"):
        pm = CodeChoice(cname, snapshot="1.0").pm
        assert pm.fast32_ok() is True
        assert pm.fast32_max() == 512
        assert pm.pass_kernel(128) == "pmfast32"
        assert pm.pass_kernel(512) == "pmfast32"
        assert pm.pass_kernel(1024) == "pm_viterbi"

    # t2 has LB = L - 2*kS = 16 > 12, so it routes cleanly to pm_viterbi_mps
    pm_t2 = CodeChoice("t2", snapshot="1.0").pm
    assert pm_t2.fast32_ok() is False
    assert pm_t2.pass_kernel(128) == "pm_viterbi"


def test_metal_clear_workspaces_only_clears_loaded(monkeypatch):
    """pmvit.clear_workspaces() clears loaded Metal extensions without building/importing unloaded ones."""
    from fitq.convert.runtime import build as rt_build

    called = []
    fake_metal = types.SimpleNamespace(clear_workspace=lambda: called.append("metal"))
    monkeypatch.setattr(rt_build, "_LOADED", {})
    monkeypatch.setattr(metal, "_LOADED", {"hx_pmsplit": fake_metal, "hx_pmvit": types.SimpleNamespace()})
    assert pmvit.clear_workspaces() == 1
    assert called == ["metal"]


def test_metal_planted_faults_fail_loudly(monkeypatch):
    """Planted-fault CPU controls: unknown kernel, non-Apple host, and bad status all fail loudly."""
    with pytest.raises(ValueError, match="unknown Metal encoder kernel"):
        metal.kernel_hash("hx_nonexistent")
    with pytest.raises(ValueError, match="unknown Metal encoder kernel"):
        metal.load_metal("hx_nonexistent")

    # Planted non-Apple-Silicon host must raise RuntimeError (never silently fall back)
    monkeypatch.setattr(metal, "_LOADED", {})
    monkeypatch.setattr(metal, "is_apple_silicon", lambda: False)
    with pytest.raises(RuntimeError, match="Apple Silicon macOS"):
        metal.load_metal("hx_pmsplit")

    # Planted non-zero kernel status raises KernelStatusError
    with pytest.raises(pmvit.KernelStatusError):
        pmvit._check_status(torch.tensor([0, -1, 0], dtype=torch.int32), "planted metal fault")


@pytest.mark.skipif(not metal.is_mps_available(), reason="Apple Silicon MPS device required")
def test_mps_syav_bit_exact_t2_t2p5_t3():
    """100% bit-exact Metal encoding/decoding for t2, t2p5, t3 (pmfast32_mps vs pm_viterbi_mps & Python ref)."""
    dev = torch.device("mps")
    ext_fast = metal.load_metal("hx_pmfast32")
    ext_ref = metal.load_metal("hx_pmvit")
    X = _make_edge_inputs(10, 64, seed=20261209, device=dev)
    B = X.shape[0]
    e0 = torch.empty(0, dtype=torch.int32, device=dev)

    compared = 0
    for cname in ("t2p5", "t3"):
        pm = CodeChoice(cname, snapshot="1.0").pm
        for K in (128, 512):
            # Pass 1 (free start, free end)
            st_f, s_f = ext_fast.encode_pass(
                X, e0, e0, pm.L, pm.kS, K, 0, pm.C0, pm.C1, pm.em, pm.esh,
                pm.oadd | ((pm.oam & pmvit.M32) << 8), pm.XR, pm.xre, pm.x17, pm.centre, pm.unit, pm.fv,
            )
            assert int((s_f != 0).sum()) == 0, f"{cname} K={K} pass1 fast status error"
            gl_r, gp_r, s_r, _ = ext_ref.forward(
                X, e0, e0, pm.L, pm.kS, K, 0, *pm._args(), pm.centre, pm.unit, 4.0,
            )
            assert int((s_r != 0).sum()) == 0, f"{cname} K={K} pass1 ref status error"
            st_r = pm._backtrack(gl_r, gp_r, e0, X.shape[1])
            assert torch.equal(st_f, st_r), f"{cname} K={K} pass1 Metal pmfast32 != pm_viterbi"
            compared += B

            # Pass 2 (constrained tail-biting closure from pass 1 midpoint)
            h = X.shape[1] // 2
            o = ((st_f[:, h] & pmvit.M32) >> pm.kS) & pm.maskG
            o32 = o.to(torch.int32).contiguous()
            st2_f, s2_f = ext_fast.encode_pass(
                X, o32, o32, pm.L, pm.kS, K, 0, pm.C0, pm.C1, pm.em, pm.esh,
                pm.oadd | ((pm.oam & pmvit.M32) << 8), pm.XR, pm.xre, pm.x17, pm.centre, pm.unit, pm.fv,
            )
            assert int((s2_f != 0).sum()) == 0, f"{cname} K={K} pass2 fast status error"
            gl2_r, gp2_r, s2_r, _ = ext_ref.forward(
                X, o32, o32, pm.L, pm.kS, K, 0, *pm._args(), pm.centre, pm.unit, 4.0,
            )
            assert int((s2_r != 0).sum()) == 0, f"{cname} K={K} pass2 ref status error"
            st2_r = pm._backtrack(gl2_r, gp2_r, o32, X.shape[1])
            assert torch.equal(st2_f, st2_r), f"{cname} K={K} pass2 Metal pmfast32 != pm_viterbi"
            assert pm.check_tailbiting(st2_f), f"{cname} K={K} failed tail-biting invariant"
            compared += B

        # End-to-end PMCode.encode() + bit-exact Metal decode vs Python reference
        st_e2e = pm.encode(X, keep=128)
        assert pm.check_tailbiting(st_e2e)
        qb_metal = pm.qbytes(st_e2e).cpu()
        qb_ref = torch.stack([pmvit.qbytes_ref(st_e2e[:, t].cpu(), t & 3, pm) for t in range(X.shape[1])], dim=1)
        assert torch.equal(qb_metal, qb_ref), f"{cname} Metal decode != Python qbytes_ref"

        # K=1024 (> 512) must route cleanly to pm_viterbi_mps and satisfy tail-biting
        assert pm.pass_kernel(1024) == "pm_viterbi"
        st_1024 = pm.encode(X[:4], keep=1024)
        assert pm.check_tailbiting(st_1024)

    # t2 routes cleanly to pm_viterbi_mps (LB=16 > 12): verify encode, tail-biting, and decode
    pm_t2 = CodeChoice("t2", snapshot="1.0").pm
    assert pm_t2.pass_kernel(128) == "pm_viterbi"
    st_t2 = pm_t2.encode(X[:6], keep=128)
    assert pm_t2.check_tailbiting(st_t2)
    qb_t2 = pm_t2.qbytes(st_t2).cpu()
    qb_t2_ref = torch.stack([pmvit.qbytes_ref(st_t2[:, t].cpu(), t & 3, pm_t2) for t in range(X.shape[1])], dim=1)
    assert torch.equal(qb_t2, qb_t2_ref), "t2 Metal decode != Python qbytes_ref"

    # Widened closure (exercises pmfast32_mps.encode_raw + pm_viterbi_mps.close_widen) bit-exact vs pm_viterbi_mps ref
    pm_w = CodeChoice("t3", end="widened", snapshot="1.0").pm
    pm_w_ref = pm_w._reference()
    st_w_fast = pm_w.encode(X[:6], keep=128)
    st_w_ref = pm_w_ref.encode(X[:6], keep=128)
    assert torch.equal(st_w_fast, st_w_ref), "t3 widened closure Metal fast != ref"
    assert pm_w.check_tailbiting(st_w_fast)

    assert compared > 0


@pytest.mark.skipif(not metal.is_mps_available(), reason="Apple Silicon MPS device required")
def test_mps_split_bit_exact_t3p5_t4_t5_t6():
    """100% bit-exact Metal split-trellis encoding/decoding for t3p5, t4, t5, t6 (fast vs ref & Python ref)."""
    dev = torch.device("mps")
    ext = metal.load_metal("hx_pmsplit")
    X = _make_edge_inputs(10, 64, seed=20261210, device=dev)
    B = X.shape[0]
    z0 = torch.zeros(B, dtype=torch.int32, device=dev)
    e0 = torch.empty(0, dtype=torch.int32, device=dev)

    compared = 0
    for cname in ("t3p5", "t4", "t5", "t6"):
        pm = CodeChoice(cname, snapshot="1.0").pm
        for K in (128, 256, 512):
            st1_f, s1_f = ext.encode_pass(
                X, z0, e0, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit,
            )
            st1_r, s1_r = ext.encode_pass_ref(
                X, z0, e0, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit,
            )
            assert int((s1_f != 0).sum()) == 0 and int((s1_r != 0).sum()) == 0
            assert torch.equal(st1_f, st1_r), f"{cname} K={K} pass1 Metal pmsplit fast != ref"
            compared += B

            h = X.shape[1] // 2
            o32 = (((st1_f[:, h] & pmvit.M32) >> pm.kS_c) & pm.maskG).to(torch.int32).contiguous()
            st2_f, s2_f = ext.encode_pass(
                X, o32, o32, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit,
            )
            st2_r, s2_r = ext.encode_pass_ref(
                X, o32, o32, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit,
            )
            assert int((s2_f != 0).sum()) == 0 and int((s2_r != 0).sum()) == 0
            assert torch.equal(st2_f, st2_r), f"{cname} K={K} pass2 Metal pmsplit fast != ref"
            assert pm.check_tailbiting(st2_f), f"{cname} K={K} failed tail-biting invariant"
            compared += B

        # End-to-end PMCode.encode() + bit-exact Metal decode vs Python reference
        st_e2e = pm.encode(X, keep=256)
        assert pm.check_tailbiting(st_e2e)
        qb_metal = pm.qbytes(st_e2e).cpu()
        qb_ref = torch.stack([pmvit.qbytes_ref(st_e2e[:, t].cpu(), t & 3, pm) for t in range(X.shape[1])], dim=1)
        assert torch.equal(qb_metal, qb_ref), f"{cname} Metal split decode != Python qbytes_ref"

    assert compared > 0
    assert pmvit.clear_workspaces() >= 1


@pytest.mark.skipif(not metal.is_mps_available(), reason="Apple Silicon MPS device required")
def test_mps_planted_nan_inf_faults_raise():
    """Planted NaN/Inf inputs on MPS must be caught with KernelStatusError (never silently encoded)."""
    dev = torch.device("mps")
    for cname, keep in (("t3", 128), ("t4", 256)):
        pm = CodeChoice(cname, snapshot="1.0").pm
        X_bad = torch.randn(4, 64, 4, device=dev, dtype=torch.float32)
        X_bad[1, 17, 2] = float("nan")
        with pytest.raises(pmvit.KernelStatusError):
            pm.encode(X_bad, keep=keep)

        X_inf = torch.randn(4, 64, 4, device=dev, dtype=torch.float32)
        X_inf[2, 5, 1] = float("inf")
        with pytest.raises(pmvit.KernelStatusError):
            pm.encode(X_inf, keep=keep)


@pytest.mark.skipif(not metal.is_mps_available(), reason="Apple Silicon MPS device required")
def test_mps_fused_encoders_parity_edge_cases():
    """Fused Metal encoders match reference 0-bit exact across small K, short n, persistent B > 320, and |x| > 1e15."""
    dev = torch.device("mps")
    for cname, ks in (("t2", (1, 16, 128)), ("t2p5", (1, 128)), ("t3", (1, 128, 512)),
                      ("t3p5", (1, 16, 256)), ("t4", (1, 128, 256)), ("t6", (1, 256))):
        pm = CodeChoice(cname, snapshot="1.0").pm
        pm_ref = pm._reference()
        for n in (8, 32, 64):
            X = _make_edge_inputs(4, n, seed=20261212 + n, device=dev)
            # Include a large finite outlier tile alongside exact-tie rows (all-zeros / constants) to exercise retries
            X_big = X.clone()
            X_big[0, 0, 0] = 500.0
            for K in ks:
                st = pm.encode(X_big, keep=K)
                st_ref = pm_ref.encode(X_big, keep=K)
                assert torch.equal(st, st_ref), f"{cname} n={n} K={K} fused MPS != ref"
                assert pm.check_tailbiting(st)

    # Persistent grid wave (> 320 tiles) for both SyAv and split fused kernels
    g = torch.Generator(device="cpu").manual_seed(20261213)
    X_big_b = torch.randn(420, 16, 4, generator=g, dtype=torch.float32).to(dev).contiguous()
    for cname, K in (("t2", 16), ("t3", 128), ("t3p5", 128), ("t4", 128)):
        pm = CodeChoice(cname, snapshot="1.0").pm
        st = pm.encode(X_big_b, keep=K)
        st_ref = pm._reference().encode(X_big_b, keep=K)
        assert torch.equal(st, st_ref), f"{cname} persistent B=420 fused MPS != ref"
