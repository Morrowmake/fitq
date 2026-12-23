# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit and CUDA parity tests for Wave 1+2 FITQ 2.0 trellis packing optimizations."""
from __future__ import annotations

from unittest import mock

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.format.codes import CodeChoice


def _pm(code_name: str) -> pmvit.PMCode:
    return CodeChoice(code_name, effort="1x", snapshot="2.0-dev", starts=1).pm


class _FakeCudaTensor:
    """Minimal tensor double to exercise CPU dispatch/validation without a GPU."""

    def __init__(self, shape, strides=None, dtype=torch.float32, is_cuda=True):
        self.shape = tuple(shape)
        if strides is None:
            st = []
            acc = 1
            for s in reversed(self.shape):
                st.append(acc)
                acc *= max(1, s)
            self._strides = tuple(reversed(st))
        else:
            self._strides = tuple(strides)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = torch.device("cpu")

    def dim(self) -> int:
        return len(self.shape)

    def stride(self, d: int) -> int:
        return self._strides[d]

    def is_contiguous(self) -> bool:
        acc = 1
        for s, st in zip(reversed(self.shape), reversed(self._strides)):
            if s > 1 and st != acc:
                return False
            acc *= max(1, s)
        return True


def test_spot_calls_raised_to_8192():
    assert pmvit.SPOT_CALLS == 8192


@pytest.mark.parametrize("code_name", ["fq3p5", "fq1p5", "fq0p5"])
def test_ldlq_fused_ok_accepts_2d_and_3d_strided(code_name):
    code = _pm(code_name)
    with mock.patch.object(pmvit, "max_smem_optin", return_value=163840):
        # 2D [M, 16] valid
        assert code.ldlq_fused_ok(_FakeCudaTensor((64, 16))) is True
        # 3D strided [B_exp, m, 16] with stride(2)==1 valid (e.g. slice of [B_exp, m, n])
        assert code.ldlq_fused_ok(_FakeCudaTensor((4, 32, 16), strides=(32 * 128, 128, 1))) is True
        # Reject stride(2) != 1
        assert code.ldlq_fused_ok(_FakeCudaTensor((4, 32, 16), strides=(32 * 32, 32, 2))) is False
        # Reject m not divisible by 16
        assert code.ldlq_fused_ok(_FakeCudaTensor((4, 24, 16), strides=(24 * 16, 16, 1))) is False
        # Reject wrong last dim or 4D
        assert code.ldlq_fused_ok(_FakeCudaTensor((4, 32, 8))) is False
        assert code.ldlq_fused_ok(_FakeCudaTensor((2, 4, 32, 16))) is False
        # Reject non-CUDA
        assert code.ldlq_fused_ok(_FakeCudaTensor((64, 16), is_cuda=False)) is False


def test_encode_ldlq_fused_dispatch_2d_vs_strided():
    code = _pm("fq3p5")
    n_steps = 256 // code.V
    fake_ext = mock.MagicMock()

    def _fake_2d(X_raw, s_row, *args):
        B = X_raw.shape[0] // 16
        return torch.zeros((B, n_steps), dtype=torch.int64), torch.zeros((B,), dtype=torch.int32)

    def _fake_strided(X_raw, s_row, *args):
        out_states = args[-1]
        if out_states is not None:
            st = out_states
        elif X_raw.dim() == 3:
            st = torch.zeros((X_raw.shape[0], X_raw.shape[1] // 16, n_steps), dtype=torch.int64)
        else:
            st = torch.zeros((X_raw.shape[0] // 16, n_steps), dtype=torch.int64)
        B = (X_raw.shape[0] // 16) if X_raw.dim() == 2 else (X_raw.shape[0] * (X_raw.shape[1] // 16))
        return st, torch.zeros((B,), dtype=torch.int32)

    fake_ext.encode_tiles_ldlq.side_effect = _fake_2d
    fake_ext.encode_tiles_ldlq_strided.side_effect = _fake_strided

    with mock.patch.object(pmvit, "load", return_value=fake_ext), \
         mock.patch.object(code, "_spot_eligible_cached", return_value=False):
        # 1. Plain 2D -> backward-compatible encode_tiles_ldlq
        x2 = torch.randn(32, 16)
        s2 = torch.ones(32)
        st2 = code.encode_ldlq_fused(x2, s2)
        assert st2.shape == (2, n_steps)
        assert fake_ext.encode_tiles_ldlq.call_count == 1
        assert fake_ext.encode_tiles_ldlq_strided.call_count == 0

        # 2. 3D strided with out_states -> encode_tiles_ldlq_strided
        x3_full = torch.randn(3, 32, 48)
        x3 = x3_full[:, :, 16:32]
        s3 = torch.ones(3, 32, 1)
        st_all = torch.zeros(3, 2, 4, n_steps, dtype=torch.int64)
        st_slice = st_all[:, :, 1, :]
        st3 = code.encode_ldlq_strided(x3, s3, out_states=st_slice)
        assert st3.data_ptr() == st_slice.data_ptr()
        assert fake_ext.encode_tiles_ldlq_strided.call_count == 1

        # 3. 2D with non-contiguous diff_out -> encode_tiles_ldlq_strided
        diff_full = torch.zeros(32, 32)
        code.encode_ldlq_fused(x2, s2, diff_out=diff_full[:, :16])
        assert fake_ext.encode_tiles_ldlq_strided.call_count == 2


def test_encode_ldlq_strided_spot_mismatch_recovers_in_place():
    """Planted-fault RED control: corrupted fast output triggers spot-check mismatch and recovers."""
    code = _pm("fq3p5")
    n_steps = 256 // code.V
    x3 = torch.randn(2, 16, 16)
    s3 = torch.ones(2, 16, 1)
    out_dec = torch.zeros_like(x3)
    diff_out = torch.zeros_like(x3)
    out_states = torch.full((2, 1, n_steps), -1, dtype=torch.int64)
    ref_states = torch.arange(2 * n_steps, dtype=torch.int64).reshape(2, n_steps)
    fake_dec = torch.ones((2, 256), dtype=torch.float32) * 0.25

    fake_ext = mock.MagicMock()

    def _corrupt_strided(*args):
        out_states.fill_(777)
        return out_states, torch.zeros((2,), dtype=torch.int32)

    fake_ext.encode_tiles_ldlq_strided.side_effect = _corrupt_strided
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
            st = code.encode_ldlq_strided(x3, s3, out_dec=out_dec, diff_out=diff_out, out_states=out_states)
            assert code.stats["spot_mismatch"] == before_mm + 1
            assert st.data_ptr() == out_states.data_ptr()
            assert torch.equal(out_states.reshape(2, n_steps), ref_states)
            assert torch.allclose(out_dec, torch.full_like(x3, 0.25))
            assert torch.allclose(diff_out, x3 - 0.25)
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
def test_cuda_0bit_exact_and_strided_ldlq(code_name, K):
    dev = torch.device("cuda")
    code = _pm(code_name)
    ref = code._reference()
    torch.manual_seed(20261224)

    # Include normal, negative out-of-range, positive out-of-range (>63.75 / >31.875), and huge fallback tiles
    B_exp, m, n = 3, 64, 48
    X_full = torch.randn(B_exp, m, n, device=dev, dtype=torch.float32) * 1.5
    X_full[0, 0:16, 16:32] = -200.0
    X_full[1, 16:32, 16:32] = 200.0
    X_full[2, 32:48, 16:32] = 1e16  # triggers exact retry fallback
    X_slice = X_full[:, :, 16:32]
    s_row = torch.rand(B_exp, m, 1, device=dev, dtype=torch.float32) * 0.5 + 0.5

    n_steps = 256 // code.V
    B = B_exp * (m // 16)
    X_ref = (X_slice.reshape(B, 16, 16) / s_row.reshape(B, 16, 1)).reshape(B, n_steps, code.V)
    st_ref = ref._encode(X_ref, K, None)
    dec_ref = code.decode(st_ref).reshape(B_exp, m, 16) * s_row

    # Run twice back-to-back to prove atomic d_meta self-reset (no stale counters without cudaMemsetAsync!)
    for _ in range(2):
        out_dec_full = torch.zeros_like(X_full)
        out_dec = out_dec_full[:, :, 16:32]
        diff_full = torch.zeros(B_exp, m, 32, device=dev, dtype=torch.float32)
        diff_out = diff_full[:, :, 0:16]
        st_all = torch.zeros(B_exp, m // 16, 2, n_steps, device=dev, dtype=torch.int64)
        out_states = st_all[:, :, 1, :]
        with pmvit.deferred_status():
            st = code.encode_ldlq_strided(
                X_slice, s_row, out_dec=out_dec, diff_out=diff_out, out_states=out_states, keep=K
            )
        assert st.data_ptr() == out_states.data_ptr()
        assert torch.equal(out_states.reshape(B, n_steps), st_ref), f"0-bit mismatch for {code_name} K={K}"
        assert torch.equal(out_dec, dec_ref)
        assert torch.equal(diff_out, X_slice - dec_ref)
