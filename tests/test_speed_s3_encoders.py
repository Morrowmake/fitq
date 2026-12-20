# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Track S3 GPU/CPU proof gate for FITQ 2.0 fused encoders (V16, V8, V4).

Verifies:
- 15/15 FITQ 2.0 codes achieve strict 0-bit exact parity vs reference fitq2_viterbi.cu
  across starts in {1, 2, 4} (including all-zero, constant, and 1e18 retry tiles).
- 15/15 FITQ 2.0 codes achieve strict 0-bit exact parity on strided encode_ldlq_fused
  with fused out_dec, diff_out, and deferred status_acc.
- Planted-fault RED controls catch both 1-bit state corruptions and NaN/Inf targets.
- Source invariants: V8/V4 scratch overlay, dynamic occupancy grid sizing (CUDA + HIP),
  HIP guards intact, and pmvit.py <= 2,050 lines.
"""
from __future__ import annotations

from pathlib import Path
import re

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.format.codes import CODES_20, CodeChoice

ALL_FITQ2_CODES = tuple(CODES_20.keys())
ENC_DIR = Path(pmvit.__file__).resolve().parent


def _cuda_ok() -> bool:
    return torch.cuda.is_available()


# ---------------------------------------------------------------------------
# CPU-runnable source & layout invariants
# ---------------------------------------------------------------------------


def test_s3_source_invariants():
    v16 = (ENC_DIR / "fitq2_v16_fused.cu").read_text(encoding="utf-8")
    v8 = (ENC_DIR / "fitq2_v8_fused.cu").read_text(encoding="utf-8")
    v4 = (ENC_DIR / "fitq2_v4_fused.cu").read_text(encoding="utf-8")

    # 1. All three fused encoders use occupancy-sized persistent grids (CUDA + HIP)
    for name, src in (("v16", v16), ("v8", v8), ("v4", v4)):
        assert "cudaOccupancyMaxActiveBlocksPerMultiprocessor" in src, f"{name}: missing CUDA occupancy query"
        assert "hipOccupancyMaxActiveBlocksPerMultiprocessor" in src, f"{name}: missing HIP occupancy query"
        assert "__HIP_PLATFORM_AMD__" in src, f"{name}: missing HIP/ROCm guard"

    # 2. V8 and V4 overlay fallback retry scratch inside ws.pool (no separate fb_gcost/ex_cost tensors)
    m_v8 = re.search(r"struct V8Workspace\s*\{([^}]*)\}", v8, re.S)
    assert m_v8 is not None
    for forbidden in ("fb_gcost", "fb_gtag", "fb_gl", "fb_gp", "fb_cand"):
        assert forbidden not in m_v8.group(1), f"V8Workspace still allocates separate {forbidden}"

    m_v4 = re.search(r"struct V4Workspace\s*\{([^}]*)\}", v4, re.S)
    assert m_v4 is not None
    for forbidden in ("ex_cost", "ex_tag", "ex_gl", "ex_gp", "ex_cand"):
        assert forbidden not in m_v4.group(1), f"V4Workspace still allocates separate {forbidden}"

    # 3. S3B Wave-2 invariants: native VABSDIFF4 bimodal screen (V4),
    #    and NT=256 / 4 CTAs/SM + streaming bt stores (V16) with HIP/ROCm guards preserved.
    assert "__vabsdiffu4" in v4, "v4: missing native VABSDIFF4.U8 bimodal screen for fq3"
    assert "__stcs" in v16, "v16: missing streaming L2-evict-first bt_tile stores"
    assert "template <int KM, bool IS_TERN, int NT = 256>" in v16, "v16: expected multi-tier NT=256/512 template"
    assert "fitq2_v16_fused_kernel<2048, false, 256, 4>" in v16, "v16: expected 4 CTAs/SM (NT=256) launch bounds for LIN"
    assert "fitq2_v16_fused_kernel<512, true, 256, 4>" in v16, "v16: expected 4 CTAs/SM (NT=256) launch bounds for TERN"
    assert "fitq2_v16_fused_kernel<2048, false, 512, 2>" in v16, "v16: expected 2 CTAs/SM (NT=512) launch bounds for LIN"
    assert "fitq2_v16_fused_kernel<512, true, 512, 2>" in v16, "v16: expected 2 CTAs/SM (NT=512) launch bounds for TERN"
    assert "__CUDA_ARCH__ >= 1000" in v4, (
        "v4: must guard named barrier.sync 2 away from Blackwell (sm_100+/sm_120) to keep EIATTR_NUM_BARRIERS=1"
    )

    # 4. pmvit.py stays within the <= 2,050-line budget
    pmvit_lines = len((ENC_DIR / "pmvit.py").read_text(encoding="utf-8").splitlines())
    assert pmvit_lines <= 2050, f"pmvit.py exceeded 2050 lines ({pmvit_lines})"


# ---------------------------------------------------------------------------
# GPU 0-bit exact parity across all 15 FITQ 2.0 codes (standalone + LDLQ)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _cuda_ok(), reason="CUDA GPU required for FITQ 2.0 encoder parity")
@pytest.mark.parametrize("code_name", ALL_FITQ2_CODES)
def test_s3_all15_standalone_exact_parity(code_name: str):
    dev = torch.device("cuda:0")
    cc1 = CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=1)
    V = cc1.V
    nsteps = 256 // V

    g = torch.Generator(device="cpu").manual_seed(2026 + sum(ord(ch) for ch in code_name))
    X = torch.randn((24, nsteps, V), generator=g, dtype=torch.float32).to(dev)
    # Edge cases: all-zero, constant, extreme 1e18 (forces on-stream exact retry path), high-variance
    X[0].zero_()
    X[1].fill_(0.5)
    X[2, 0, 0] = 1e18
    X[3].mul_(4.0)

    old_calls, old_every = pmvit.SPOT_CALLS, pmvit.SPOT_EVERY
    pmvit.SPOT_CALLS = 0
    pmvit.SPOT_EVERY = 0
    try:
        for starts in (1, 2, 4):
            pm_fast = CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=starts).pm
            pm_ref = pm_fast._reference()
            st_fast = pm_fast.encode(X, tailbite=True)
            st_ref = pm_ref.encode(X, tailbite=True)
            assert st_fast.shape == (24, nsteps)
            assert torch.equal(st_fast, st_ref), (
                f"{code_name} starts={starts}: {(st_fast != st_ref).sum().item()} state mismatches vs generic ref"
            )
            assert pm_fast.check_tailbiting(st_fast), f"{code_name} starts={starts}: tail-biting broken"
    finally:
        pmvit.SPOT_CALLS, pmvit.SPOT_EVERY = old_calls, old_every


@pytest.mark.skipif(not _cuda_ok(), reason="CUDA GPU required for FITQ 2.0 fused LDLQ parity")
@pytest.mark.parametrize("code_name", ALL_FITQ2_CODES)
def test_s3_all15_ldlq_fused_exact_parity(code_name: str):
    dev = torch.device("cuda:0")
    cc1 = CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=1)
    V = cc1.V
    nsteps = 256 // V
    B = 16
    M = B * 16

    g = torch.Generator(device="cpu").manual_seed(7777 + sum(ord(ch) for ch in code_name))
    # Strided non-contiguous view (stride(0)=32, stride(1)=1) like real LDLQ 16-col strips
    X_big = torch.randn((M, 32), generator=g, dtype=torch.float32).to(dev)
    X_raw = X_big[:, :16]
    s_row = (torch.rand((M,), generator=g, dtype=torch.float32).to(dev) * 0.5 + 0.5)

    old_calls, old_every = pmvit.SPOT_CALLS, pmvit.SPOT_EVERY
    pmvit.SPOT_CALLS = 0
    pmvit.SPOT_EVERY = 0
    try:
        for starts in (1, 2):
            pm_fast = CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=starts).pm
            pm_ref = pm_fast._reference()
            out_dec_big = torch.empty_like(X_big)
            out_dec = out_dec_big[:, :16]
            diff_out = torch.empty((M, 16), dtype=torch.float32, device=dev)
            with pmvit.deferred_status():
                st_fast = pm_fast.encode_ldlq_fused(
                    X_raw, s_row, out_dec=out_dec, diff_out=diff_out
                )
            X_scaled = (X_raw / s_row.unsqueeze(1)).reshape(B, nsteps, V)
            st_ref = pm_ref.encode(X_scaled, tailbite=True)
            assert torch.equal(st_fast, st_ref), f"{code_name} ldlq starts={starts}: state mismatch"
            dec_ref = pm_fast.decode(st_ref).reshape(M, 16) * s_row.unsqueeze(1)
            assert torch.equal(out_dec, dec_ref), f"{code_name} ldlq starts={starts}: out_dec mismatch"
            assert torch.equal(diff_out, X_raw - dec_ref), f"{code_name} ldlq starts={starts}: diff_out mismatch"
    finally:
        pmvit.SPOT_CALLS, pmvit.SPOT_EVERY = old_calls, old_every


@pytest.mark.skipif(not _cuda_ok(), reason="CUDA GPU required for planted-fault RED controls")
@pytest.mark.parametrize("code_name", ("fq0p75", "fq1p5", "fq3", "fq4p5"))
def test_s3_planted_fault_red_controls(code_name: str):
    dev = torch.device("cuda:0")
    pm_fast = CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=2).pm
    V = pm_fast.V
    nsteps = 256 // V
    B = 8
    M = B * 16

    g = torch.Generator(device="cpu").manual_seed(999)
    X = torch.randn((B, nsteps, V), generator=g, dtype=torch.float32).to(dev)
    st_good = pm_fast.encode(X, tailbite=True)

    # Control 1: 1-bit state corruption MUST be detected as non-equal
    st_bad = st_good.clone()
    st_bad[0, 0] ^= 1
    assert not torch.equal(st_bad, st_good), "Planted 1-bit flip control failed to go RED"

    # Control 2: Planted NaN target in standalone encode MUST raise KernelStatusError
    X_nan = X.clone()
    X_nan[1, 0, 0] = float("nan")
    with pytest.raises(pmvit.KernelStatusError):
        pm_fast.encode(X_nan, tailbite=True)

    # Control 3: Planted Inf target in fused LDLQ with deferred_status (fused status_acc!) MUST raise
    X_raw = torch.randn((M, 16), generator=g, dtype=torch.float32).to(dev)
    X_raw[17, 3] = float("inf")
    s_row = torch.ones((M,), dtype=torch.float32, device=dev)
    out_dec = torch.empty_like(X_raw)
    diff_out = torch.empty_like(X_raw)
    with pytest.raises(pmvit.KernelStatusError):
        with pmvit.deferred_status():
            pm_fast.encode_ldlq_fused(X_raw, s_row, out_dec=out_dec, diff_out=diff_out)
