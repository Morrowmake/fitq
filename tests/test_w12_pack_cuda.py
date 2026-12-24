# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit and CUDA 0-bit exact parity tests for FITQ 2.0 trellis packing kernels."""
from __future__ import annotations

from unittest import mock

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.format.codes import CodeChoice


def _pm(code_name: str) -> pmvit.PMCode:
    return CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=1).pm


def test_spot_calls_raised_to_8192():
    assert pmvit.SPOT_CALLS == 8192


def test_encode_ldlq_fused_spot_mismatch_recovers():
    """Planted-fault RED control: corrupted fast output triggers spot-check mismatch and recovers."""
    code = _pm("fq3p5")
    n_steps = 256 // code.V
    x2 = torch.randn(32, 16)
    s2 = torch.ones(32)
    ref_states = torch.arange(2 * n_steps, dtype=torch.int64).reshape(2, n_steps)
    bad_states = torch.full((2, n_steps), 777, dtype=torch.int64)
    fake_dec = torch.ones((2, 256), dtype=torch.float32) * 0.25

    fake_ext = mock.MagicMock()
    fake_ext.encode_tiles_ldlq.return_value = (bad_states.clone(), torch.zeros((2,), dtype=torch.int32))
    fake_ref = mock.MagicMock()
    fake_ref._encode.side_effect = lambda Xi, keep, info: ref_states[: Xi.shape[0]]

    prev_spot = pmvit.SPOT_CALLS
    try:
        pmvit.SPOT_CALLS = 1
        with mock.patch.object(pmvit, "load", return_value=fake_ext), \
             mock.patch.object(code, "_spot_eligible_cached", return_value=True), \
             mock.patch.object(code, "_reference", return_value=fake_ref), \
             mock.patch.object(code, "decode", return_value=fake_dec):
            before_mm = code.stats["spot_mismatch"]
            out_dec = torch.zeros_like(x2)
            diff_out = torch.zeros_like(x2)
            st = code.encode_ldlq_fused(x2, s2, out_dec=out_dec, diff_out=diff_out)
            assert code.stats["spot_mismatch"] == before_mm + 1
            assert torch.equal(st, ref_states)
            assert torch.allclose(out_dec, torch.full_like(x2, 0.25))
            assert torch.allclose(diff_out, x2 - 0.25)
    finally:
        pmvit.SPOT_CALLS = prev_spot


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize(
    "code_name,K",
    [
        ("fq0p5", 2048),
        ("fq0p75", 512),
        ("fq1", 1024),
        ("fq1p25", 1024),
        ("fq1p5", 512),
        ("fq1p75", 2048),
        ("fq2", 512),
        ("fq2p5", 512),
        ("fq3", 512),
        ("fq3p5", 512),
        ("fq4", 512),
        ("fq4p5", 512),
        ("fq5", 512),
        ("fq6", 512),
        ("fq3", 1024),
        ("fq3p5", 1024),
        ("fq4", 1024),
    ],
)
def test_cuda_0bit_exact_ldlq_fused(code_name, K):
    dev = torch.device("cuda")
    code = _pm(code_name)
    ref = code._reference()
    torch.manual_seed(20261224)

    # Normal, negative out-of-range, positive out-of-range, and huge fallback tiles
    M = 192
    X = torch.randn(M, 16, device=dev, dtype=torch.float32) * 1.5
    X[0:16] = -200.0
    X[16:32] = 200.0
    X[32:48] = 1e16
    s_row = torch.rand(M, device=dev, dtype=torch.float32) * 0.5 + 0.5

    n_steps = 256 // code.V
    B = M // 16
    X_ref = (X.reshape(B, 16, 16) / s_row.reshape(B, 16, 1)).reshape(B, n_steps, code.V)
    st_ref = ref._encode(X_ref, K, None)
    dec_ref = code.decode(st_ref).reshape(M, 16) * s_row.unsqueeze(1)

    out_dec = torch.zeros_like(X)
    diff_out = torch.zeros_like(X)
    with pmvit.deferred_status():
        st = code.encode_ldlq_fused(X, s_row, out_dec=out_dec, diff_out=diff_out, keep=K)
    assert torch.equal(st, st_ref), f"0-bit mismatch for {code_name} K={K}"
    assert torch.equal(out_dec, dec_ref)
    assert torch.equal(diff_out, X - dec_ref)
