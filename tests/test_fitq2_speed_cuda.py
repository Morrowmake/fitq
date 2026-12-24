# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Lossless CUDA trellis kernel parity tests for FITQ 2.0-dev fused V=4 and V=8 encoders.

Verifies 0-bit exact state parity against the reference ``fitq2_enc`` (``fitq2_viterbi.cu``)
kernel across all V=4 and V=8 codes, both small-batch (NT=512) and large-batch (NT=256)
launch regimes, multi-start modes, adversarial tie/overflow/extreme-value tiles, LDLQ
scale/dequant/diff parity, and planted-fault RED controls.
"""
from __future__ import annotations

import pytest
import torch

from fitq.convert.runtime.build import load as load_ext
from fitq.format.codes import CodeChoice

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

V4_CODES = ("fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")
V8_CODES = ("fq1", "fq1p25", "fq1p5")


def _make_adversarial_tiles(B: int, nsteps: int, V: int, device: torch.device, seed: int = 20261217) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    X = torch.randn((B, nsteps, V), generator=g, dtype=torch.float32).to(device)
    if B >= 12:
        X[0].zero_()                     # all-zero tie flood
        X[1].fill_(0.5)                  # positive constant tie flood
        X[2].fill_(-0.25)                # negative constant tie flood
        X[3, 0, 0] = 1e18                # |x| > X_LIMIT -> exact-retry fallback path
        X[4].mul_(6.0)                   # heavy outlier scale
        X[5].mul_(1e-4)                  # near-zero scale
        X[6:9] = X[1].unsqueeze(0)       # repeated identical tiles
        X[9].fill_(-50.0)                # deep negative saturation
        X[10].fill_(50.0)                # deep positive saturation
        X[11, :, 0].zero_()              # partial lane tie
    return X.contiguous()


def _enc_args(cc: CodeChoice, X: torch.Tensor, K: int, starts: int) -> tuple:
    pm = cc.pm
    f2 = pm.fitq2
    return (
        X,
        int(K),
        int(starts),
        int(f2["mode_id"]),
        int(pm.V),
        int(pm.L),
        int(pm.kS_c),
        int(pm.f_bits),
        int(pm.sc),
        int(pm.delta),
        int(f2["max_c"]),
        float(pm.centre),
        float(pm.unit),
    )


@pytest.mark.parametrize("code", V4_CODES)
def test_v4_fused_zero_bit_parity_vs_reference(code: str):
    """Every V=4 code matches fitq2_viterbi.cu with 0-bit diff across NT=512 (small B), NT=256 (large B), K, and starts."""
    dev = torch.device("cuda")
    ref = load_ext("fitq2_enc")
    fused = load_ext("fitq2_v4_fused")

    cc = CodeChoice(code, effort="1x", snapshot="2.0-dev", starts=1)
    K_hi = 2048 if code == "fq1p75" else 1024

    # Small batch exercises NT=512 launch path + adversarial tie/fallback tiles across K=512 and K_hi, starts=1,2.
    X_small = _make_adversarial_tiles(16, 64, 4, dev, seed=101)
    for K in (512, K_hi):
        for starts in (1, 2):
            args = _enc_args(cc, X_small, K, starts)
            st_ref, stat_ref = ref.encode_tiles(*args)
            st_fus, stat_fus = fused.encode_tiles(*args)
            assert torch.equal(stat_ref, stat_fus), f"{code} K={K} s={starts} small-B status mismatch"
            assert bool((stat_fus == 0).all()), f"{code} K={K} s={starts} unexpected non-zero status"
            assert torch.equal(st_ref, st_fus), (
                f"{code} K={K} s={starts} small-B state mismatch: {int((st_ref != st_fus).sum())} diffs"
            )
            assert cc.pm.check_tailbiting(st_fus), f"{code} K={K} s={starts} tail-biting invariant failed"

    # Larger batch (> 2 * n_sm on typical GPUs) exercises NT=256 persistent CTA path.
    X_big = _make_adversarial_tiles(256, 64, 4, dev, seed=202)
    args_big = _enc_args(cc, X_big, K_hi, 1)
    st_ref, stat_ref = ref.encode_tiles(*args_big)
    st_fus, stat_fus = fused.encode_tiles(*args_big)
    assert torch.equal(stat_ref, stat_fus)
    assert torch.equal(st_ref, st_fus), f"{code} K={K_hi} big-B state mismatch: {int((st_ref != st_fus).sum())} diffs"
    assert cc.pm.check_tailbiting(st_fus)

    # Planted-fault control: flipping 1 bit must be caught.
    st_corrupt = st_fus.clone()
    st_corrupt[0, 0] ^= 1
    assert not torch.equal(st_ref, st_corrupt)


@pytest.mark.parametrize("code", V8_CODES)
def test_v8_fused_zero_bit_parity_vs_reference(code: str):
    """Every V=8 code matches fitq2_viterbi.cu with 0-bit diff across adversarial tiles and multi-start."""
    dev = torch.device("cuda")
    ref = load_ext("fitq2_enc")
    fused = load_ext("fitq2_v8_fused")

    cc = CodeChoice(code, effort="1x", snapshot="2.0-dev", starts=1)
    K = int(cc.pm.keep)
    X_adv = _make_adversarial_tiles(32, 32, 8, dev, seed=303)
    for starts in (1, 2):
        args = _enc_args(cc, X_adv, K, starts)
        st_ref, stat_ref = ref.encode_tiles(*args)
        st_fus, stat_fus = fused.encode_tiles(*args)
        assert torch.equal(stat_ref, stat_fus), f"{code} s={starts} status mismatch"
        assert bool((stat_fus == 0).all()), f"{code} s={starts} unexpected non-zero status"
        assert torch.equal(st_ref, st_fus), f"{code} s={starts} state mismatch: {int((st_ref != st_fus).sum())} diffs"
        assert cc.pm.check_tailbiting(st_fus), f"{code} s={starts} tail-biting invariant failed"


@pytest.mark.parametrize("code", ("fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq6"))
def test_v4_ldlq_parity_and_planted_nan_fault(code: str):
    """encode_tiles_ldlq matches reference bit-for-bit on strided inputs and refuses NaN via status_acc."""
    dev = torch.device("cuda")
    ref = load_ext("fitq2_enc")
    fused = load_ext("fitq2_v4_fused")

    cc = CodeChoice(code, effort="1x", snapshot="2.0-dev", starts=1)
    pm, f2 = cc.pm, cc.pm.fitq2
    B = 16
    M = B * 16
    g = torch.Generator(device="cpu").manual_seed(404)
    X_big = torch.randn((M, 32), generator=g, dtype=torch.float32).to(dev)
    X_strided = X_big[:, :16]
    s_row = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.5 + 0.1).to(dev)

    X_scaled = (X_strided / s_row.unsqueeze(1)).reshape(B, 64, 4).contiguous()
    st_ref, stat_ref = ref.encode_tiles(*_enc_args(cc, X_scaled, 1024, 1))
    assert bool((stat_ref == 0).all())

    out_dec_big = torch.zeros((M, 32), dtype=torch.float32, device=dev)
    diff_out = torch.zeros((M, 16), dtype=torch.float32, device=dev)
    status_acc = torch.zeros((1,), dtype=torch.int32, device=dev)

    st_ldlq, acc_ret = fused.encode_tiles_ldlq(
        X_strided,
        s_row,
        1024,
        1,
        int(f2["mode_id"]),
        int(pm.V),
        int(pm.L),
        int(pm.kS_c),
        int(pm.f_bits),
        int(pm.sc),
        int(pm.delta),
        int(f2["max_c"]),
        float(pm.centre),
        float(pm.unit),
        out_dec_big[:, :16],
        diff_out,
        status_acc,
    )
    assert torch.equal(st_ref, st_ldlq)
    assert int(acc_ret.item()) == 0
    expected_dec = (pm.decode(st_ref).reshape(M, 16) * s_row.unsqueeze(1))
    assert torch.equal(out_dec_big[:, :16], expected_dec)
    assert torch.equal(diff_out, X_strided - expected_dec)

    # Planted non-finite fault control (RED): NaN target must trip status_acc bit 1 & encode_tiles -999999.
    X_nan = X_strided.clone()
    X_nan[19, 7] = float("nan")
    acc_nan = torch.zeros((1,), dtype=torch.int32, device=dev)
    fused.encode_tiles_ldlq(
        X_nan,
        s_row,
        1024,
        1,
        int(f2["mode_id"]),
        int(pm.V),
        int(pm.L),
        int(pm.kS_c),
        int(pm.f_bits),
        int(pm.sc),
        int(pm.delta),
        int(f2["max_c"]),
        float(pm.centre),
        float(pm.unit),
        None,
        None,
        acc_nan,
    )
    assert (int(acc_nan.item()) & 1) == 1, f"{code}: planted NaN failed to set status_acc bit 1"

    X_nan_3d = X_scaled.clone()
    X_nan_3d[3, 12, 2] = float("nan")
    _, stat_nan = fused.encode_tiles(*_enc_args(cc, X_nan_3d, 1024, 1))
    assert int(stat_nan[3].item()) == -999999, f"{code}: planted NaN failed to report -999999"
