# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Wave 1 + Wave 2 exact-FP64 Cholesky tests (T1.3 TRTRI, T1.5 probe+cache, T2.3 AsyncCholeskyPrefetcher)."""
from __future__ import annotations

import threading
import time

import pytest
import torch

from fitq.convert import cholesky as fq_chol
from fitq.convert import rounding as fq_round
from fitq.convert.cholesky import (
    AsyncCholeskyPrefetcher,
    CholeskyFactorCache,
    ExpertChunkCholesky,
    clear_cholesky_cache,
    hessian_fingerprint,
    hinv_onepass_fp64,
    should_use_cpu_cholesky,
    trtri_lower_fp64,
)
from fitq.convert.rounding import (
    HessianError,
    _batch_precompute_ldlq_multi,
    hinv_chol,
    hinv_chol_batch,
    precompute_ldlq,
)


def _make_spd(n: int, *, seed: int, cond: float = 50.0, dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    eigs = torch.logspace(0.0, torch.log10(torch.tensor(cond, dtype=torch.float64)).item(), n, dtype=torch.float64)
    H = (Q * eigs.unsqueeze(0)) @ Q.T
    H = 0.5 * (H + H.T)
    return H.to(dtype=dtype)


def _make_spd_fast(n: int, *, seed: int, dtype=torch.float64) -> torch.Tensor:
    """Fast SPD builder for large matrices (D=1024..4096) without O(n^3) QR setup."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rank = min(n, 96)
    A = torch.randn(n, rank, generator=g, dtype=torch.float64)
    H = (A @ A.T) / float(rank)
    diag_boost = torch.linspace(0.5, 5.0, n, dtype=torch.float64)
    H.diagonal().add_(diag_boost)
    return H.to(dtype=dtype)


def _make_spd_batch(B: int, n: int, *, seed: int, dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    rank = min(n, 64)
    A = torch.randn(B, n, rank, generator=g, dtype=torch.float64)
    H = torch.bmm(A, A.transpose(1, 2)) / float(rank)
    H += 0.35 * torch.eye(n, dtype=torch.float64).unsqueeze(0)
    return H.to(dtype=dtype)


def _ref_hinv_solve_triangular(H: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Reference exact-FP64 implementation using full solve_triangular(Lrev, eye)."""
    n = int(H.shape[-1])
    Hrev = H.flip(-2, -1) if H.dtype == torch.float64 else H.flip(-2, -1).double()
    Lrev = torch.linalg.cholesky(Hrev)
    eye = torch.eye(n, dtype=torch.float64, device=Lrev.device).expand_as(Lrev)
    Urev = torch.linalg.solve_triangular(Lrev, eye, upper=False)
    if out_dtype is not None and out_dtype != torch.float64:
        return Urev.to(dtype=out_dtype).flip(-2, -1)
    return Urev.flip(-2, -1)


# ----------------------------------------------------------------------------------------------------------------------
# T1.3: Exact-FP64 Blocked TRTRI (LAPACK dtrtri + Recursive Blocked PyTorch TRTRI)
# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [128, 300, 512, 1024, 2048, 4096])
def test_t13_trtri_exact_fp64_parity_2d_cpu(dim: int):
    """Exact 53-bit FP64 TRTRI (both SciPy dtrtri and blocked PyTorch) matches solve_triangular(L, I) <= 1e-13."""
    H = _make_spd(dim, seed=100 + dim, cond=1e4) if dim <= 512 else _make_spd_fast(dim, seed=100 + dim)
    U_ref = _ref_hinv_solve_triangular(H, out_dtype=torch.float64)
    ref_norm = float(U_ref.abs().max().item())

    for use_scipy in (True, False):
        U_new = hinv_onepass_fp64(H, out_dtype=torch.float64, use_scipy=use_scipy)
        assert U_new.dtype == torch.float64
        assert U_new.shape == (dim, dim)
        assert U_new.stride(-2) == 1 and U_new.stride(-1) == dim
        rel_err = float(((U_new - U_ref).abs().max() / ref_norm).item())
        assert rel_err <= 1e-13, f"D={dim} use_scipy={use_scipy}: rel_err={rel_err:.3e} > 1e-13"

    # Also verify hinv_chol public entrypoint (FP32 input -> FP64 / FP32 output)
    U_pub = hinv_chol(H.float(), f"d{dim}", mode="fp64", out_dtype=torch.float64)
    U_pub_ref = _ref_hinv_solve_triangular(H.float(), out_dtype=torch.float64)
    rel_pub = float(((U_pub - U_pub_ref).abs().max() / U_pub_ref.abs().max()).item())
    assert rel_pub <= 1e-13, f"hinv_chol D={dim}: rel_err={rel_pub:.3e}"


def test_t13_trtri_exact_fp64_parity_batched_and_ill_conditioned_cpu():
    """Verify batched [4, 512, 512] TRTRI (both SciPy & blocked) and ill-conditioned cond=1e6 + FP32 RED control."""
    Hb = _make_spd_batch(4, 512, seed=202, dtype=torch.float64)
    Ub_ref = _ref_hinv_solve_triangular(Hb, out_dtype=torch.float64)
    ref_norm = float(Ub_ref.abs().max().item())

    for use_scipy in (True, False):
        Ub = hinv_onepass_fp64(Hb, out_dtype=torch.float64, use_scipy=use_scipy)
        assert Ub.shape == (4, 512, 512)
        assert Ub.stride(-2) == 1 and Ub.stride(-1) == 512
        rel = float(((Ub - Ub_ref).abs().max() / ref_norm).item())
        assert rel <= 1e-13, f"batched [4,512,512] use_scipy={use_scipy}: rel_err={rel:.3e}"

    Ub_api = hinv_chol_batch(Hb, [f"exp.{i}" for i in range(4)], mode="fp64", out_dtype=torch.float64)
    rel_api = float(((Ub_api - Ub_ref).abs().max() / ref_norm).item())
    assert rel_api <= 1e-13, f"hinv_chol_batch rel_err={rel_api:.3e}"

    # Verify trtri_lower_fp64 zeroes non-zero strict upper triangle when assume_lower_zero=False
    L = torch.linalg.cholesky(_make_spd(384, seed=203, cond=100.0))
    L_dirty = L.clone() + torch.full_like(L, 99.0).triu(diagonal=1)
    for use_scipy in (True, False):
        Linv = trtri_lower_fp64(L_dirty, inplace=False, assume_lower_zero=False, use_scipy=use_scipy)
        assert float(Linv.triu(diagonal=1).abs().max().item()) == 0.0
        ident_err = float((L @ Linv - torch.eye(384, dtype=torch.float64)).abs().max().item())
        assert ident_err <= 1e-12

    # Ill-conditioned cond=1e6: exact FP64 TRTRI stays accurate while planted FP32 diverges (> 1e-3 RED control!)
    H6 = _make_spd(256, seed=204, cond=1e6, dtype=torch.float64)
    U6_ref = _ref_hinv_solve_triangular(H6, out_dtype=torch.float64)
    for use_scipy in (True, False):
        U6 = hinv_onepass_fp64(H6, out_dtype=torch.float64, use_scipy=use_scipy)
        rel6 = float(((U6 - U6_ref).abs().max() / U6_ref.abs().max()).item())
        assert rel6 <= 1e-12, f"cond=1e6 use_scipy={use_scipy}: rel_err={rel6:.3e}"

    # Planted-fault RED control: FP32 Cholesky loses precision badly on cond=1e6
    H6_rev32 = H6.float().flip(-2, -1)
    L6_32 = torch.linalg.cholesky(H6_rev32)
    U6_fp32_bad = torch.linalg.solve_triangular(L6_32, torch.eye(256, dtype=torch.float32), upper=False).flip(-2, -1).double()
    bad_rel = float(((U6_fp32_bad - U6_ref).abs().max() / U6_ref.abs().max()).item())
    assert bad_rel > 1e-3, f"Planted FP32 fault failed to trigger RED control (bad_rel={bad_rel:.3e})"


def test_t13_non_pd_singular_and_nan_planted_fault_controls_red_cpu():
    """Planted-fault RED controls: non-PD, singular triangular, and NaN inputs MUST refuse loudly."""
    H_npd = -torch.eye(256, dtype=torch.float64)
    with pytest.raises(torch.linalg.LinAlgError):
        hinv_onepass_fp64(H_npd)
    with pytest.raises(HessianError, match="planted\\.npd"):
        hinv_chol(H_npd, "planted.npd")

    # Indefinite symmetric matrix (one negative eigenvalue)
    H_indef = _make_spd(256, seed=210, cond=20.0)
    H_indef[0, 0] = -10.0
    with pytest.raises(HessianError, match="planted\\.indef"):
        hinv_chol(H_indef, "planted.indef")

    # Singular lower-triangular matrix (zero diagonal) directly into trtri_lower_fp64
    L_sing = torch.eye(300, dtype=torch.float64)
    L_sing[137, 137] = 0.0
    if fq_chol._get_scipy_dtrtri() is not None:
        with pytest.raises(torch.linalg.LinAlgError, match="singular"):
            trtri_lower_fp64(L_sing, use_scipy=True)
    Linv_bad = trtri_lower_fp64(L_sing, use_scipy=False)
    assert not bool(torch.isfinite(Linv_bad).all())

    # Batched non-PD and NaN pinpoint exact failing label
    Hb = _make_spd_batch(4, 256, seed=211, dtype=torch.float64)
    whats = [f"layer.2.expert.{i}" for i in range(4)]
    Hb_bad = Hb.clone()
    Hb_bad[3] = -torch.eye(256, dtype=torch.float64)
    with pytest.raises(HessianError, match="layer\\.2\\.expert\\.3"):
        hinv_chol_batch(Hb_bad, whats)

    Hb_nan = Hb.clone()
    Hb_nan[1, 10, 10] = float("nan")
    with pytest.raises(HessianError, match="layer\\.2\\.expert\\.1"):
        hinv_chol_batch(Hb_nan, whats)


# ----------------------------------------------------------------------------------------------------------------------
# T1.5: Consumer-GPU Probe Fix (_PROBE_DIM = 4096) + Row-Sharded Dense H_in Cholesky Cache
# ----------------------------------------------------------------------------------------------------------------------


def test_t15_mock_low_fp64_gpu_probe_selects_cpu_when_cpu_wins_and_gpu_when_gpu_wins(monkeypatch):
    """Prove _PROBE_DIM=4096 fixes small-matrix D=768 false negatives on mocked 1/64-FP64 consumer GPUs."""
    assert fq_chol._PROBE_DIM == 4096
    assert fq_chol._PROBE_FALLBACK_DIM == 2048

    dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setenv("FITQ_CHOLESKY_DEVICE", "auto")

    # Simulate realistic consumer GPU (RTX 3090 sm_86 / RTX 4090 sm_89 / RTX 5090 sm_120):
    # At D=768, PCIe + thread overhead made cpu_ms > gpu_ms (false negative!), while at D>=2048/4096 CPU wins.
    probed_dims: list[int] = []

    def _realistic_consumer_probe(_d=None, *, dim=None):
        n = int(fq_chol._PROBE_DIM if dim is None else dim)
        probed_dims.append(n)
        # Fixed 4 ms PCIe+thread overhead on CPU, cubic FP64 compute (consumer GPU 5x slower per FLOP)
        gpu_ms = 0.2 + 220.0 * (n / 4096.0) ** 3
        cpu_ms = 4.0 + 45.0 * (n / 4096.0) ** 3
        return {"dim": n, "gpu_ms": gpu_ms, "cpu_ms": cpu_ms, "cpu_faster": bool(cpu_ms < gpu_ms)}

    # Confirm the simulated curve really reproduces the old D=768 false-negative bug
    assert _realistic_consumer_probe(dev, dim=768)["cpu_faster"] is False
    assert _realistic_consumer_probe(dev, dim=4096)["cpu_faster"] is True
    probed_dims.clear()

    for cap in ((8, 6), (8, 9), (12, 0)):
        clear_cholesky_cache()
        probed_dims.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None, c=cap: c)
        monkeypatch.setattr(fq_chol, "probe_fp64_cholesky_speed", _realistic_consumer_probe)
        # Mock plenty of free VRAM (16 GiB) so probe selects 4096
        monkeypatch.setattr(fq_chol, "_select_probe_dim", lambda _d, req=None: int(4096 if req is None else req))

        # Small/MoE matrices stay on GPU; D >= 4096 routes to CPU because probe at D=4096 sees CPU wins!
        assert should_use_cpu_cholesky(dev, 1024) is False
        assert should_use_cpu_cholesky(dev, 2048) is False
        assert should_use_cpu_cholesky(dev, 4096) is True
        assert should_use_cpu_cholesky(dev, 22016) is True
        assert probed_dims == [4096], f"Expected single cached probe at D=4096 for cap {cap}, got {probed_dims}"

    # Now mock a host where GPU wins even at D=4096 (e.g. very weak CPU): sync stays GPU, async prefetch still uses CPU
    clear_cholesky_cache()
    probed_dims.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 0))
    monkeypatch.setattr(
        fq_chol,
        "probe_fp64_cholesky_speed",
        lambda _d=None, *, dim=None: {
            "dim": int(dim or 4096),
            "gpu_ms": 60.0,
            "cpu_ms": 180.0,
            "cpu_faster": False,
        },
    )
    assert should_use_cpu_cholesky(dev, 4096, for_async_prefetch=False) is False
    assert should_use_cpu_cholesky(dev, 4096, for_async_prefetch=True) is True

    # Datacenter 1/2-FP64 GPU (sm_80) never triggers CPU routing or probe
    clear_cholesky_cache()
    called = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 0))
    monkeypatch.setattr(fq_chol, "probe_fp64_cholesky_speed", lambda *a, **kw: called.append(1) or {})
    assert should_use_cpu_cholesky(dev, 4096) is False
    assert should_use_cpu_cholesky(dev, 22016, for_async_prefetch=True) is False
    assert called == []
    clear_cholesky_cache()


def test_t15_cholesky_factor_cache_leader_and_fingerprint_deduplication(monkeypatch):
    """Deduplicate row-sharded dense H_in Cholesky by (leader, damp) and exact matrix fingerprint."""
    H = _make_spd(128, seed=301, cond=40.0, dtype=torch.float32)
    cache = CholeskyFactorCache(max_entries=4)

    chol_calls = 0
    orig_impl = fq_round._hinv_chol_impl

    def _counted_impl(mat, m, *, out_dtype=None):
        nonlocal chol_calls
        chol_calls += 1
        return orig_impl(mat, m, out_dtype=out_dtype)

    monkeypatch.setattr(fq_round, "_hinv_chol_impl", _counted_impl)

    # 1) Semantic (leader, damp) deduplication across 4 row shards of the same dense linear
    r0 = precompute_ldlq(H, 0.01, 16, "mlp.gate_proj[0:4096]", cache=cache, leader=("L0.mlp.gate_proj", "s0"))
    r1 = precompute_ldlq(H, 0.01, 16, "mlp.gate_proj[4096:8192]", cache=cache, leader=("L0.mlp.gate_proj", "s0"))
    r2 = precompute_ldlq(H, 0.01, 16, "mlp.up_proj[0:4096]", cache=cache, leader=("L0.mlp.gate_proj", "s0"))
    assert chol_calls == 1, f"Expected 1 Cholesky across 3 shared-leader row shards, got {chol_calls}"
    assert r0[1] is r1[1] and r1[1] is r2[1]
    assert cache.stats()["hits"] == 2 and cache.stats()["misses"] == 1

    # Different damp MUST miss cache and compute fresh factor
    r_damp2 = precompute_ldlq(H, 0.05, 16, "mlp.gate_proj.damp2", cache=cache, leader=("L0.mlp.gate_proj", "s0"))
    assert chol_calls == 2
    assert not torch.allclose(r0[1], r_damp2[1])

    # 2) Exact content fingerprint deduplication across DISTINCT tensor objects (id(H1) != id(H2))
    H_clone = H.clone()
    assert id(H_clone) != id(H)
    assert hessian_fingerprint(H) == hessian_fingerprint(H_clone)
    fp_cache = CholeskyFactorCache(max_entries=2)
    f0 = precompute_ldlq(H, 0.01, 16, "shard0", cache=fp_cache, use_fingerprint=True)
    f1 = precompute_ldlq(H_clone, 0.01, 16, "shard1", cache=fp_cache, use_fingerprint=True)
    assert chol_calls == 3, f"Expected fingerprint dedup to reuse factor across clones, got {chol_calls}"
    assert f0[1] is f1[1]

    # Planted-fault RED control: 1e-5 perturbation MUST miss fingerprint cache and produce distinct U
    H_perturbed = H.clone()
    H_perturbed[0, 0] += 1e-5
    assert hessian_fingerprint(H_perturbed) != hessian_fingerprint(H)
    f_pert = precompute_ldlq(H_perturbed, 0.01, 16, "shard_pert", cache=fp_cache, use_fingerprint=True)
    assert chol_calls == 4
    assert f_pert[1] is not f0[1]

    # 3) hinv_chol cache + LRU eviction cap
    U0 = hinv_chol(H, "h0", cache=fp_cache, leader="dense_A", out_dtype=torch.float32)
    U1 = hinv_chol(H, "h1", cache=fp_cache, leader="dense_A", out_dtype=torch.float32)
    assert U0 is U1
    assert fp_cache.stats()["entries"] <= 2
    assert fp_cache.stats()["evictions"] >= 1


def test_t15_batch_precompute_ldlq_multi_dedups_shared_single_hessian(monkeypatch):
    """When >= 2 jobs share the same H (e.g. row-sharded dense linears), precompute ONCE instead of K times."""
    H = _make_spd(64, seed=305, cond=20.0, dtype=torch.float32)
    H_view = H.view(64, 64)  # distinct Python object sharing identical storage/layout

    class _DummyQ:
        block_cols = 16

    W0 = torch.randn(32, 64)
    W1 = torch.randn(32, 64)
    W2 = torch.randn(32, 64)
    jobs = [(W0, H, _DummyQ(), "shard0"), (W1, H, _DummyQ(), "shard1"), (W2, H_view, _DummyQ(), "shard2")]

    calls = 0
    orig_pre = fq_round.precompute_ldlq

    def _counted_pre(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_pre(*args, **kwargs)

    monkeypatch.setattr(fq_round, "precompute_ldlq", _counted_pre)
    pre_map = _batch_precompute_ldlq_multi(jobs, damp=0.01)
    assert calls == 1, f"Expected 1 precompute for 3 shared-H jobs, got {calls}"
    assert (id(H), 16) in pre_map and (id(H_view), 16) in pre_map
    assert pre_map[(id(H), 16)][1] is pre_map[(id(H_view), 16)][1]


# ----------------------------------------------------------------------------------------------------------------------
# T2.3: AsyncCholeskyPrefetcher (1-Slot Double Buffer, <= 45% VRAM Cap, Dense + Expert Chunks, Fault Propagation)
# ----------------------------------------------------------------------------------------------------------------------


def _prefetch_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("fitq-async-chol-pf") and t.is_alive()]


def test_t23_async_prefetcher_dense_and_expert_chunk_exact_parity():
    """Verify exact FP64 parity (<= 1e-13) for dense H_in/H_out and chunk-ahead expert (Hq, Hop) prefetch."""
    H_in = _make_spd(256, seed=401, cond=1e4, dtype=torch.float64)
    H_out = _make_spd(192, seed=402, cond=1e3, dtype=torch.float64)

    U_in_ref = hinv_chol(H_in, "dense.in", mode="fp64", out_dtype=torch.float64)
    U_out_ref = hinv_chol(H_out, "dense.out", mode="fp64", out_dtype=torch.float64)
    ldlq_ref = precompute_ldlq(H_in.float(), 0.01, 16, "dense.ldlq")

    # 3 expert chunks simulating run_batch[0..2] with both 3D Hop and 4D block-diag Hop
    chunks = [
        (
            _make_spd_batch(3, 128, seed=410 + c, dtype=torch.float64),
            _make_spd_batch(3, 96, seed=420 + c, dtype=torch.float64)
            if c != 1
            else _make_spd_batch(6, 64, seed=420 + c, dtype=torch.float64).view(3, 2, 64, 64),
        )
        for c in range(3)
    ]

    with AsyncCholeskyPrefetcher(max_workers=1, max_inflight=1, max_vram_frac=0.45) as pf:
        # 1) Single dense H_in & H_out
        assert pf.submit_dense_hinv("hin", H_in, what="dense.in", out_dtype=torch.float64, err_cls=HessianError) is True
        U_in_pf = pf.get("hin")
        rel_in = float(((U_in_pf - U_in_ref).abs().max() / U_in_ref.abs().max()).item())
        assert rel_in <= 1e-13, f"dense H_in prefetch rel_err={rel_in:.3e}"

        assert pf.submit_dense_hinv("hout", H_out, what="dense.out", out_dtype=torch.float64, err_cls=HessianError) is True
        U_out_pf = pf.get("hout")
        rel_out = float(((U_out_pf - U_out_ref).abs().max() / U_out_ref.abs().max()).item())
        assert rel_out <= 1e-13, f"dense H_out prefetch rel_err={rel_out:.3e}"

        assert pf.submit_dense_ldlq("ldlq", H_in.float(), 0.01, 16, "dense.ldlq", err_cls=HessianError) is True
        dead_pf, u_pf, ubinv_pf = pf.get("ldlq")
        assert torch.equal(dead_pf, ldlq_ref[0])
        torch.testing.assert_close(u_pf, ldlq_ref[1], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ubinv_pf, ldlq_ref[2], rtol=1e-6, atol=1e-6)

        # 2) Chunk-ahead expert loop: prefetch run_batch[rbi + 1] while processing run_batch[rbi]
        assert pf.submit_expert_chunk(
            0,
            chunks[0][0],
            chunks[0][1],
            labels_q=[f"c0.q.{i}" for i in range(3)],
            labels_op=[f"c0.op.{i}" for i in range(3)],
            out_dtype=torch.float64,
            err_cls=HessianError,
        ) is True

        for rbi in range(len(chunks)):
            res: ExpertChunkCholesky = pf.get(rbi)
            if rbi + 1 < len(chunks):
                ok = pf.submit_expert_chunk(
                    rbi + 1,
                    chunks[rbi + 1][0],
                    chunks[rbi + 1][1],
                    labels_q=[f"c{rbi + 1}.q.{i}" for i in range(3)],
                    labels_op=[f"c{rbi + 1}.op.{i}" for i in range(3)],
                    damp=(0.01 if rbi + 1 == 2 else None),
                    d=16,
                    out_dtype=(torch.float32 if rbi + 1 == 2 else torch.float64),
                    err_cls=HessianError,
                )
                assert ok is True
                assert pf.pending_count == 1

            Hq_cur, Hop_cur = chunks[rbi]
            if rbi == 2:
                # Verify damped expert chunk parity against precompute_ldlq
                for i in range(3):
                    d_ref64, u_ref64, ub_ref64 = precompute_ldlq(Hq_cur[i], 0.01, 16, f"c2.q.{i}")
                    assert torch.equal(res.dead_q[i], d_ref64)
                    torch.testing.assert_close(res.Uq[i], u_ref64, rtol=1e-6, atol=1e-6)
                    torch.testing.assert_close(res.Ubinv_q[i], ub_ref64, rtol=1e-6, atol=1e-6)
                op_ref = hinv_chol_batch(Hop_cur, out_dtype=torch.float32)
                torch.testing.assert_close(res.Uop, op_ref, rtol=1e-6, atol=1e-6)
            else:
                uq_ref = hinv_chol_batch(Hq_cur, out_dtype=torch.float64)
                rel_q = float(((res.Uq - uq_ref).abs().max() / uq_ref.abs().max()).item())
                assert rel_q <= 1e-13, f"chunk {rbi} Uq rel_err={rel_q:.3e}"
                if Hop_cur.dim() == 4:
                    B_o, nb_o, blk_o, _ = Hop_cur.shape
                    op_ref = hinv_chol_batch(Hop_cur.reshape(B_o * nb_o, blk_o, blk_o), out_dtype=torch.float64).view(
                        B_o, nb_o, blk_o, blk_o
                    )
                else:
                    op_ref = hinv_chol_batch(Hop_cur, out_dtype=torch.float64)
                rel_op = float(((res.Uop - op_ref).abs().max() / op_ref.abs().max()).item())
                assert rel_op <= 1e-13, f"chunk {rbi} Uop rel_err={rel_op:.3e}"

    assert _prefetch_threads() == [], "Leaked prefetcher worker threads after close()"


def test_t23_async_prefetcher_one_slot_vram_cap_and_clean_shutdown():
    """Verify strict 1-slot double buffer, <= 45% VRAM cap gating, and zero leaked threads on shutdown."""
    total_vram = 1000 << 20  # 1000 MiB simulated GPU
    used_state = {"used": 300 << 20}  # 30% used

    def _vram_probe(_dev):
        return (total_vram - used_state["used"], total_vram)

    gate = threading.Event()
    H_small = _make_spd(64, seed=430, dtype=torch.float32)

    pf = AsyncCholeskyPrefetcher(max_workers=1, max_inflight=1, max_vram_frac=0.45, vram_query_fn=_vram_probe)
    try:
        # 30% used + 10% est = 40% <= 45% -> allowed
        assert pf.submit("slot0", lambda: (gate.wait(2.0), 42)[1], est_vram_bytes=100 << 20) is True
        assert pf.pending_count == 1
        assert pf.has("slot0") is True

        # Duplicate key raises ValueError
        with pytest.raises(ValueError, match="duplicate key"):
            pf.submit("slot0", lambda: 0)

        # 1-slot double buffer full -> second key returns False (no unbounded buffering)
        assert pf.submit("slot1", lambda: 99, est_vram_bytes=10 << 20) is False
        assert pf.has("slot1") is False

        gate.set()
        assert pf.get("slot0") == 42
        assert pf.pending_count == 0

        # VRAM cap enforcement: 42% used + 5% est = 47% > 45% -> refused (returns False)
        used_state["used"] = 420 << 20
        assert pf.can_prefetch(50 << 20) is False
        assert pf.submit("over_cap", lambda: 1, est_vram_bytes=50 << 20) is False

        # Drop used to 35%: 35% + 10% = 45% <= 45% -> allowed!
        used_state["used"] = 350 << 20
        assert pf.submit_dense_hinv("ok_dense", H_small, out_dtype=torch.float32) is True
        assert pf.get("ok_dense").shape == (64, 64)

        # Leave an unconsumed future pending at close() and confirm zero leaked threads
        assert pf.submit("dangling", lambda: time.sleep(0.02) or 7) is True
    finally:
        pf.close(wait=True)

    assert pf.closed is True
    assert pf.pending_count == 0
    # Idempotent close
    pf.close(wait=True)
    with pytest.raises(RuntimeError, match="closed|close"):
        pf.submit("after_close", lambda: 1)
    assert _prefetch_threads() == [], "Leaked prefetcher worker threads after close()"


def test_t23_async_prefetcher_propagates_non_pd_and_nan_exceptions():
    """Planted-fault RED controls: non-PD and NaN inputs propagate HessianError cleanly without leaking threads."""
    H_good = _make_spd(64, seed=440, dtype=torch.float64)
    H_npd = -torch.eye(64, dtype=torch.float64)
    # Positive-diagonal indefinite matrix (no dead channels, eigenvalue -1 -> must fail damped LDLQ Cholesky!)
    H_indef_posdiag = torch.eye(64, dtype=torch.float64)
    H_indef_posdiag[0, 1] = 2.0
    H_indef_posdiag[1, 0] = 2.0
    Hb = _make_spd_batch(3, 64, seed=441, dtype=torch.float64)
    Hb_bad_q = Hb.clone()
    Hb_bad_q[2] = -torch.eye(64, dtype=torch.float64)
    Hb_bad_op = Hb.clone()
    Hb_bad_op[1, 3, 3] = float("nan")

    with AsyncCholeskyPrefetcher(max_workers=1, max_inflight=1, max_vram_frac=0.45) as pf:
        assert pf.submit_dense_hinv("bad_dense", H_npd, what="dense.npd", err_cls=HessianError) is True
        with pytest.raises(HessianError, match="dense\\.npd"):
            pf.get("bad_dense")
        assert pf.pending_count == 0

        assert pf.submit_dense_ldlq("bad_ldlq", H_indef_posdiag, 0.01, 16, what="ldlq.npd", err_cls=HessianError) is True
        with pytest.raises(HessianError, match="ldlq\\.npd"):
            pf.get("bad_ldlq")

        assert pf.submit_expert_chunk(
            "bad_exp_q",
            Hb_bad_q,
            Hb,
            labels_q=["e.0", "e.1", "e.2.bad_q"],
            labels_op=["op.0", "op.1", "op.2"],
            err_cls=HessianError,
        ) is True
        with pytest.raises(HessianError, match="e\\.2\\.bad_q"):
            pf.get("bad_exp_q")

        assert pf.submit_expert_chunk(
            "bad_exp_op",
            Hb,
            Hb_bad_op,
            labels_q=["e.0", "e.1", "e.2"],
            labels_op=["op.0", "op.1.nan", "op.2"],
            err_cls=HessianError,
        ) is True
        with pytest.raises(HessianError, match="op\\.1\\.nan"):
            pf.get("bad_exp_op")

        # Prefetcher remains healthy after exceptions
        assert pf.submit_dense_hinv("ok_after", H_good, what="ok", out_dtype=torch.float64, err_cls=HessianError) is True
        U_ok = pf.get("ok_after")
        assert bool(torch.isfinite(U_ok).all())

    assert _prefetch_threads() == [], "Leaked prefetcher worker threads after exception tests"
