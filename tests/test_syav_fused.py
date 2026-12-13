# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Bit-exact parity, planted-fault controls, fallback guards, and source invariants for syav_fused.cu.

CPU-only tests verify kernel source invariants (warp-uniform loop bounds, zero host cudaStreamSynchronize,
dynamic opt-in SMEM sizing, single unified tile loop, multi-arch SMEM budgets, build registration, and
dispatch gating).
CUDA tests (run when an sm_80+ GPU is visible) prove:
  - 100% bit-exact equality (`torch.equal` on states, tail-biting rings, decoded fp32 `max_abs == 0.0`,
    exact N > 0 asserted) vs stock `pmfast32.cu` across FITQ 1.0 low-bit SyAv codes (`t2`, `t2p5`, `t3`),
    stress batches at K=512, 1024 and 2048 and tile lengths n in (8, 16, 32, 48, 64).
  - State and tail-biting parity at mid and large batch sizes, including t3 K=128 at B=4*SM+1.
  - Optional fused `out_dec` buffer matches `pm.decode(st)` with `max_abs == 0.0` on both fast and retry paths.
  - Bit-exact agreement with float64 `beam_ref` on small `K` (`t3 K=64`).
  - Clean on-stream retry handling on `|x| > 1e15` inputs and non-standard `fv` status reporting.
  - All planted fault controls go RED: `NaN`, `+Inf`, `-Inf`, and `1e25` (all-Inf cost overflow) across
    `t2`/`t2p5`/`t3` raise `KernelStatusError`, and a 1-bit state flip fails `torch.equal`.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.convert.enc.pmvit import KernelStatusError
from fitq.convert.runtime import build
from fitq.format.codes import CodeChoice


def _syav_fused_smem_bytes(kS: int, KM: int, BUF: int, NT: int, CAP: int, HS: int) -> int:
    """Mirror of Lay<KS, KM, BUF_V, NT, CAP, HS>::total in syav_fused.cu."""
    def up(o: int) -> int:
        return (o + 15) & ~15

    fixed = 3424
    nw = NT // 32
    sym_sz = 1 if kS == 8 else 2
    head_bytes = max(KM * 4, BUF * 2)
    o_xs = fixed
    o_bG = up(o_xs + 64 * 16)
    o_bM = up(o_bG + KM * 4)
    o_buf = up(o_bM + KM * 4)
    o_head = up(o_buf + BUF * 8)
    o_ring = up(o_head + head_bytes)
    o_perm = up(o_ring + KM * 2)
    o_lst_e = max(up(o_perm + KM * 2), up(o_head + BUF * 4))
    o_lst_s = o_lst_e + nw * CAP * 4
    u_eval = up(o_lst_s + nw * CAP * sym_sz)
    u_hhead = up(o_lst_e + HS * 4)
    return max(u_eval, u_hhead)


def test_syav_fused_source_and_registration_invariants():
    """Verify source invariants, multi-arch SMEM budgets, async launch, and build.py / pmvit.py wiring."""
    assert "hx_syav_fused" in build.KERNELS
    assert build.KERNELS["hx_syav_fused"][0] == "enc/syav_fused.cu"
    assert hasattr(pmvit, "SYAV_FUSED_KERNEL")

    cu_path = Path(pmvit.__file__).resolve().parent / "syav_fused.cu"
    src = cu_path.read_text(encoding="utf-8")

    # Public SPDX & safety invariants
    assert "SPDX-License-Identifier: Apache-2.0" in src
    assert "cudaDevAttrMaxSharedMemoryPerBlockOptin" in src
    assert "cudaDevAttrMaxSharedMemoryPerMultiprocessor" in src
    assert "cudaSharedmemCarveoutMaxShared" in src
    assert "clear_workspace" in src
    # Zero host stream synchronize in hot path (fully async with on-stream conditional retry kernel)
    assert "cudaStreamSynchronize(" not in src
    assert "if (io.hdr[0] == 0) return;" in src
    # sm_80 warp-uniform loop guards & convergence barriers
    assert "const int cnt_u = (cnt + NT - 1) & ~(NT - 1);" in src
    assert "const int Kcur_u = (Kcur + NT - 1) & ~(NT - 1);" in src
    assert "__syncwarp(FULL);" in src
    # Single unified encode_one_tile call site inside syav_fused_kern
    kern_body = src.split("syav_fused_kern(", 1)[1].split("// ---", 1)[0]
    assert kern_body.count("encode_one_tile<") == 1

    # Multi-arch SMEM budgets: fit 99 KiB (sm_86/89/120) and target multi-block occupancy in 164 KiB (sm_80)
    smem_99k = 99 * 1024
    smem_164k = 164 * 1024
    for kS in (8, 10, 12):
        s_2k = _syav_fused_smem_bytes(kS, 2048, 4096, 512, 96, 2048)
        s_1k = _syav_fused_smem_bytes(kS, 1024, 2048, 512, 96, 2048)
        assert s_2k <= smem_99k and (s_2k + 1024) * 2 <= smem_164k
        assert (s_1k + 1024) * 2 <= smem_99k and (s_1k + 1024) * 3 <= smem_164k
    # SM120/121 specializations, including the 2048-hit t3 retry threshold.
    assert _syav_fused_smem_bytes(8, 2048, 5120, 1024, 64, 4096) <= smem_99k
    assert _syav_fused_smem_bytes(12, 128, 2048, 256, 64, 512) <= smem_99k
    s_t3_512 = _syav_fused_smem_bytes(12, 512, 2048, 256, 96, 1024)
    assert (s_t3_512 + 1024) * 2 <= smem_99k and (s_t3_512 + 1024) * 4 <= smem_164k
    s_t3_1024 = _syav_fused_smem_bytes(12, 512, 2048, 1024, 96, 2048)
    assert s_t3_1024 <= smem_99k


def _fwht_tiles(B: int, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(B, 16, 16, generator=g, dtype=torch.float32)
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(16.0)
    rot = h @ w @ h.T
    rms = rot.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    out = (rot / rms).reshape(B, 64, 4)
    return out[:, :n, :].contiguous()


def _stress_batch(n: int = 64, seed: int = 20261210) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed + n)
    u = torch.rand(6, n, 4, generator=g, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
    lap = -torch.sign(u - 0.5) * torch.log1p(-2.0 * (u - 0.5).abs())
    sp = torch.randn(6, n, 4, generator=g, dtype=torch.float32)
    sp[torch.rand(6, n, 4, generator=g) < 0.85] = 0.0
    spk = torch.randn(4, n, 4, generator=g, dtype=torch.float32)
    spk[:, 0, :] *= 1e5
    spk[:, n - 1, :] *= 1e5
    parts = [
        torch.randn(16, n, 4, generator=g, dtype=torch.float32),
        _fwht_tiles(8, n, seed + 17),
        lap,
        (torch.rand(6, n, 4, generator=g, dtype=torch.float32) * 4.0 - 2.0),
        sp,
        spk,
        torch.zeros(4, n, 4, dtype=torch.float32),
        torch.full((2, n, 4), 0.25, dtype=torch.float32),
        torch.full((2, n, 4), 1e-7, dtype=torch.float32),
        torch.randn(4, n, 4, generator=g, dtype=torch.float32) * 1e4,
        torch.randint(-2, 3, (4, n, 4), generator=g).float() * 0.25,
    ]
    return torch.cat(parts, dim=0).contiguous()


def _cuda_sm80_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def _encode_pair(pm, X: torch.Tensor):
    orig = pmvit.SYAV_FUSED_KERNEL
    try:
        pmvit.SYAV_FUSED_KERNEL = True
        assert pm.syav_fused_ok(X), f"expected syav_fused_ok=True for {pm.kS} K={pm.keep} shape={tuple(X.shape)}"
        st_f = pm.encode(X)
        pmvit.SYAV_FUSED_KERNEL = False
        st_r = pm.encode(X)
        return st_f, st_r
    finally:
        pmvit.SYAV_FUSED_KERNEL = orig


@pytest.mark.skipif(not _cuda_sm80_available(), reason="sm_80+ CUDA GPU required")
def test_cuda_syav_fused_bit_exact_parity_all_codes_and_lengths():
    """Bit-exact states, tail-biting ring, and decoded fp32 == 0.0 max_abs across t2/t2p5/t3 and n in 8..64."""
    cases = [
        ("t2", 2048, (8, 16, 32, 48, 64)),
        ("t2", 512, (64,)),
        ("t2p5", 1024, (8, 16, 32, 48, 64)),
        ("t2p5", 512, (64,)),
        ("t3", 512, (8, 16, 32, 48, 64)),
        ("t3", 1024, (64,)),
    ]
    n_compared = 0
    for code_name, K, ns in cases:
        pm = CodeChoice(code_name, effort=f"keep{K}", kernel="auto", snapshot="1.0").pm
        for n in ns:
            X = _stress_batch(n=n, seed=1000 + K + n).cuda()
            st_f, st_r = _encode_pair(pm, X)
            assert torch.equal(st_f, st_r), f"mismatch for {code_name} K={K} n={n}"
            assert pm.check_tailbiting(st_f), f"tail-biting broken for {code_name} K={K} n={n}"
            dec_f = pm.decode(st_f)
            dec_r = pm.decode(st_r)
            assert float((dec_f - dec_r).abs().max().item()) == 0.0
            n_compared += int(X.shape[0])
    # Exceed the resident block count for persistent t3 keep128 on SM120/121.
    sm = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    for code_name, K in (("t2", 2048), ("t2p5", 1024), ("t3", 512), ("t3", 128)):
        pm = CodeChoice(code_name, effort=f"keep{K}", kernel="auto", snapshot="1.0").pm
        for B in (128, 256, 4 * sm + 1 if K == 128 else 512):
            Xb = torch.randn(B, 64, 4, generator=torch.Generator().manual_seed(9000 + K + B), dtype=torch.float32).cuda()
            st_f, st_r = _encode_pair(pm, Xb)
            assert torch.equal(st_f, st_r), f"B={B} mismatch for {code_name} K={K}"
            assert pm.check_tailbiting(st_f)
            n_compared += B
    assert n_compared > 0


@pytest.mark.skipif(not _cuda_sm80_available(), reason="sm_80+ CUDA GPU required")
@pytest.mark.parametrize("name,keep", [("t2", 2048), ("t3", 128)])
def test_cuda_syav_fused_beam_boundary(name, keep):
    """Compare the same tiles at B=SM and SM+1, where t3 switches on SM120/121."""
    pm = CodeChoice(name, effort=f"keep{keep}", kernel="auto", snapshot="1.0").pm
    sm = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    X = _fwht_tiles(sm + 1, 64, seed=keep)
    # Exercise both sides of the FP32 rounding boundary between adjacent levels.
    mid = ((torch.arange(256, dtype=torch.float64).clamp_max(254) + 0.5 - pm.centre)
           * pm.unit).float().view(64, 4)
    X[0] = mid
    X[1] = torch.nextafter(mid, mid - 1)
    X[2] = torch.nextafter(mid, mid + 1)
    # Pass one starts at 32. At step two every symbol rounds to the same
    # cost, overflowing the hit buffer even at the smaller beam width.
    X[3, 33] = 2**28
    X = X.cuda()
    large, reference = _encode_pair(pm, X)
    assert torch.equal(large, reference)
    assert pm.check_tailbiting(large)
    small, _ = _encode_pair(pm, X[:sm])
    assert torch.equal(small, reference[:sm])


@pytest.mark.skipif(not _cuda_sm80_available(), reason="sm_80+ CUDA GPU required")
def test_cuda_syav_fused_out_dec_exact():
    """Optional fused out_dec matches pm.decode(st) with 0.0 max_abs across t2/t2p5/t3."""
    ext = build.load("hx_syav_fused")
    for code_name, K in (("t2", 2048), ("t2p5", 1024), ("t3", 512)):
        pm = CodeChoice(code_name, effort=f"keep{K}", kernel="auto", snapshot="1.0").pm
        X = _stress_batch(n=64, seed=4242 + K).cuda()
        out_dec = torch.empty_like(X)
        st, status = ext.encode_tiles(X, pm.kS, K, pm.C0, pm.C1, pm.fv, pm.centre, pm.unit, out_dec)
        assert bool((status == 0).all())
        dec_ref = pm.decode(st)
        assert float((out_dec - dec_ref).abs().max().item()) == 0.0


@pytest.mark.skipif(not _cuda_sm80_available(), reason="sm_80+ CUDA GPU required")
def test_cuda_syav_fused_matches_float64_beam_ref():
    """Bit-exact match against the Python float64 reference on t3 K=64."""
    pm = CodeChoice("t3", effort="keep64", kernel="auto", snapshot="1.0").pm
    X = torch.randn(4, 16, 4, generator=torch.Generator().manual_seed(777), dtype=torch.float32).cuda()
    st_f, st_r = _encode_pair(pm, X)
    assert torch.equal(st_f, st_r)
    h = X.shape[1] // 2
    X_roll = torch.roll(X, h, dims=1).contiguous()
    st1, _ = pmvit.beam_ref(pm, X_roll, 64, start=None, end=None)
    o = ((st1[:, h] >> pm.kS) & pm.maskG).to(torch.int32).contiguous()
    st2, _ = pmvit.beam_ref(pm, X, 64, start=o, end=o)
    assert torch.equal(st_f, st2)


@pytest.mark.skipif(not _cuda_sm80_available(), reason="sm_80+ CUDA GPU required")
def test_cuda_syav_fused_fallback_and_planted_controls_red():
    """Verify clean on-stream retry (|x| > 1e15), non-standard fv guard, and planted fault controls go RED."""
    ext = build.load("hx_syav_fused")

    # 1. Non-standard fv -> status == 1 for all tiles with zero silent corruption
    pm_t2 = CodeChoice("t2", effort="keep512", kernel="auto", snapshot="1.0").pm
    X16 = torch.randn(16, 16, 4, generator=torch.Generator().manual_seed(55), dtype=torch.float32).cuda()
    bad_fv = pm_t2.fv.clone()
    bad_fv[0] = (int(bad_fv[0]) ^ 2)
    _, status = ext.encode_tiles(X16, pm_t2.kS, 512, pm_t2.C0, pm_t2.C1, bad_fv, pm_t2.centre, pm_t2.unit)
    assert int(status.numel()) == 16 and bool((status == 1).all())

    # 2. |x| > 1e15 -> handled on-stream by syav_retry_kern, bit-exact states & out_dec
    for code_name, K in (("t2", 512), ("t2p5", 512), ("t3", 512)):
        pm = CodeChoice(code_name, effort=f"keep{K}", kernel="auto", snapshot="1.0").pm
        X_big = torch.randn(8, 32, 4, generator=torch.Generator().manual_seed(99 + K), dtype=torch.float32).cuda()
        X_big[3, 5, 2] = 1e18
        st_f, st_r = _encode_pair(pm, X_big)
        assert torch.equal(st_f, st_r), f"retry |x|=1e18 mismatch for {code_name}"
        out_dec = torch.empty_like(X_big)
        st_d, st_stat = ext.encode_tiles(X_big, pm.kS, K, pm.C0, pm.C1, pm.fv, pm.centre, pm.unit, out_dec)
        assert bool((st_stat == 0).all()) and torch.equal(st_d, st_r)
        assert float((out_dec - pm.decode(st_d)).abs().max().item()) == 0.0

    # 3. Planted NaN / +Inf / -Inf / 1e25 overflow MUST raise KernelStatusError across all 3 codes
    for code_name, K in (("t2", 2048), ("t2p5", 1024), ("t3", 512)):
        pm = CodeChoice(code_name, effort=f"keep{K}", kernel="auto", snapshot="1.0").pm
        for bad_val in (float("nan"), float("inf"), float("-inf"), 1e25):
            Xb = torch.randn(4, 16, 4, generator=torch.Generator().manual_seed(123), dtype=torch.float32).cuda()
            Xb[2, 7, 1] = bad_val
            with pytest.raises(KernelStatusError):
                pm.encode(Xb)

    # 4. Planted 1-bit state flip control MUST go RED
    st_clean, st_ref = _encode_pair(pm_t2, X16)
    assert torch.equal(st_clean, st_ref)
    st_flip = st_clean.clone()
    st_flip[0, 0] ^= 1
    assert not torch.equal(st_flip, st_ref)


def _t2_tie_and_retry_tiles(pm):
    """Keep the mixtures deterministic across devices and batch sizes."""
    g = torch.Generator().manual_seed(20261212)
    q = torch.randperm(256, generator=g).reshape(64, 4)
    mid = ((q.double() + 0.5 - pm.centre) * pm.unit).float()
    tail = _fwht_tiles(1, 64, seed=20261213)[0]
    tail[32:] = 0.0
    hits = _fwht_tiles(1, 64, seed=20261214)[0]
    hits[33] = 2**28  # Step two of pass one rounds every candidate to the same cost.
    return torch.stack([
        torch.randn(64, 4, generator=g),
        torch.zeros(64, 4),
        torch.full((64, 4), -0.0),
        torch.full((64, 4), -2.5),
        torch.full((64, 4), 19.5),
        mid,
        torch.nextafter(mid, mid + 1.0),
        torch.nextafter(mid, mid - 1.0),
        ((q.double() - pm.centre) * pm.unit).float(),
        torch.randn(64, 4, generator=g) * 1e-6,
        torch.randn(64, 4, generator=g) * 1e4,
        torch.randint(-2, 3, (64, 4), generator=g).float() * 0.25,
        torch.randn(1, 4, generator=g).expand(64, 4),
        torch.randn(2, 4, generator=g).repeat(32, 1),
        torch.full((64, 4), (126.5 - pm.centre) * pm.unit),
        torch.randint(-1, 2, (64, 4), generator=g).float() * pm.unit,
        tail,
        hits,
        torch.randn(64, 4, generator=g) * 1e16,  # Exceeds X_LIMIT without overflowing FP32 costs.
    ])


def test_t2_stress_boundaries():
    pm = CodeChoice("t2", effort="keep2048", kernel="auto", snapshot="1.0").pm
    x = _t2_tie_and_retry_tiles(pm)
    assert x.shape[0] % 2 and x.shape[1:] == (64, 4)
    assert x[:-1].abs().max() < 1e15 < x[-1].abs().max()
    assert torch.isfinite(x.square().sum((1, 2))).all()
    assert (x[7] < x[5]).all() and (x[5] < x[6]).all()
    assert torch.equal(x[12, 1:], x[12, :-1]) and torch.equal(x[13, 2:], x[13, :-2])


@pytest.mark.skipif(not _cuda_sm80_available(), reason="sm_80+ CUDA GPU required")
def test_cuda_t2_keep2048_mixed_retries_and_ties():
    """Check states-only encoding against pmfast32, including persistent tile reuse."""
    pm = CodeChoice("t2", effort="keep2048", kernel="auto", snapshot="1.0").pm
    x = _t2_tie_and_retry_tiles(pm).cuda()
    assert pm.pass_kernel(device=x.device) == "pmfast32"
    fast, ref = _encode_pair(pm, x)
    assert torch.equal(fast, ref) and pm.check_tailbiting(fast)
    ext = build.load("hx_syav_fused")
    args = (pm.kS, pm.keep, pm.C0, pm.C1, pm.fv, pm.centre, pm.unit)
    sm = torch.cuda.get_device_properties(x.device).multi_processor_count
    # Make the final tile a retry even beyond three resident blocks per SM.
    waves = 2 * (3 * sm // (2 * len(x)) + 1) + 1
    for batch, expected in ((x[:1], ref[:1]), (x[:7], ref[:7]),
                            (x.repeat(waves, 1, 1), ref.repeat(waves, 1))):
        states, status = ext.encode_tiles(batch, *args)
        assert status.tolist() == [0] * len(batch)
        assert torch.equal(states, expected) and pm.check_tailbiting(states)
    for n in (8, 32):
        short, expected = _encode_pair(pm, x[:, :n].contiguous())
        assert torch.equal(short, expected) and pm.check_tailbiting(short)
    for keep in (1025, 1536, 2047):
        other = CodeChoice("t2", effort=f"keep{keep}", kernel="auto", snapshot="1.0").pm
        general, expected = _encode_pair(other, x[:3])
        assert torch.equal(general, expected) and other.check_tailbiting(general)

    # Nonfinite input and finite cost overflow have distinct per-tile and
    # accumulated error codes. Neither may contaminate neighboring retry tiles.
    bad = x.clone()
    bad[1:5, 5, 1] = x.new_tensor([math.nan, math.inf, -math.inf, 1e25])
    states, status = ext.encode_tiles(bad, *args)
    assert status[1:4].tolist() == [-999999] * 3
    assert -64 <= status[4].item() < 0
    valid = [0, *range(5, len(x))]
    assert status[valid].tolist() == [0] * len(valid)
    assert torch.equal(states[valid], ref[valid])
    acc = x.new_zeros(1, dtype=torch.int32)
    states, _ = ext.encode_tiles(bad, *args, None, acc)
    assert acc.item() == 3 and torch.equal(states[valid], ref[valid])


@pytest.mark.skipif(not _cuda_sm80_available(), reason="sm_80+ CUDA GPU required")
def test_cuda_syav_early_done_persistent_and_unaligned_out_dec():
    """Verify midpoint early-exit persistence (K=1, n=8), PACK_UV t3 K=128/512, and unaligned out_dec."""
    ext = build.load("hx_syav_fused")
    sm = torch.cuda.get_device_properties(0).multi_processor_count

    # 1. Persistent K=1, n=8 stresses pass-1 early_done convergence across repeated waves.
    pm_k1 = CodeChoice("t3", effort="keep1", kernel="auto", snapshot="1.0").pm
    X_k1 = torch.randn(max(256, 4 * sm + 17), 8, 4, generator=torch.Generator().manual_seed(301), dtype=torch.float32).cuda()
    st_f, st_r = _encode_pair(pm_k1, X_k1)
    assert torch.equal(st_f, st_r) and pm_k1.check_tailbiting(st_f)

    # 2. Persistent t3 K=128 and K=512 (B > 3*sm) with unaligned out_dec view (offset by 1 float = 4 B).
    for K in (128, 512):
        pm = CodeChoice("t3", effort=f"keep{K}", kernel="auto", snapshot="1.0").pm
        B = max(64, 3 * sm + 19)
        X = torch.randn(B, 64, 4, generator=torch.Generator().manual_seed(400 + K), dtype=torch.float32).cuda()
        st_f, st_r = _encode_pair(pm, X)
        assert torch.equal(st_f, st_r) and pm.check_tailbiting(st_f)

        backing = torch.empty(X.numel() + 1, dtype=torch.float32, device=X.device)
        out_unaligned = backing[1:].view_as(X)
        assert (out_unaligned.data_ptr() & 15) != 0
        acc = torch.zeros(1, dtype=torch.int32, device=X.device)
        st_u, _ = ext.encode_tiles(X, pm.kS, K, pm.C0, pm.C1, pm.fv, pm.centre, pm.unit, out_unaligned, acc)
        assert acc.item() == 0 and torch.equal(st_u, st_r)
        assert torch.equal(out_unaligned, pm.decode(st_r))
