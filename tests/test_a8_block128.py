# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit and planted-fault tests for FITQ 2.0-dev block-128 dynamic INT8 activation quantization."""
from __future__ import annotations

import pytest
import torch

from fitq.convert.a8 import (
    A8_BLOCK_SIZE_20,
    a8_block_size_for,
    a8_matmul_hilo,
    clear_a8_memo,
    quantize_activation_a8,
    quantize_activation_a8_orig_basis,
    rescale_a8_activation,
)
from fitq.format.hadamard import RHT


def test_snapshot_a8_block_size_routing():
    assert a8_block_size_for("1.0") is None
    assert a8_block_size_for("0.2") is None
    assert a8_block_size_for(None) is None
    assert a8_block_size_for("2.0-dev") == A8_BLOCK_SIZE_20 == 128
    assert a8_block_size_for("2.0") == 128
    # Explicit meta.a8_block_size takes precedence over snapshot
    assert a8_block_size_for("2.0-dev", meta={"a8_block_size": 512}) == 512
    assert a8_block_size_for("2.0-dev", meta={"a8_block_size": None}) is None
    assert a8_block_size_for("1.0", meta={"a8_block_size": 128}) == 128
    with pytest.raises(ValueError, match="a8_block_size"):
        a8_block_size_for("2.0-dev", meta={"a8_block_size": 96})


def test_block128_quarantines_spike_and_matches_tp1_tp2_tp4():
    torch.manual_seed(17)
    T, K, N = 8, 512, 64
    x = torch.randn(T, K, dtype=torch.float32) * 0.5
    # Plant a 200x spike inside block 0 only (channels 0..127)
    x[:, 3] = 100.0
    U128 = RHT(K, 42, 128)
    W = torch.randn(N, K, dtype=torch.float32) * 0.1

    clear_a8_memo()
    a_blk, sc_blk = quantize_activation_a8(x, U128, tp_ranks=1, block_size=128)
    a_tok, sc_tok = quantize_activation_a8(x, U128, tp_ranks=1, block_size=None)
    assert sc_blk.shape == (T, K // 128, 1)
    assert sc_tok.shape == (T, 1)

    # Spike isolation: blocks 1..3 keep tiny quantization error under block-128 vs >10x larger under whole-token
    x_rot = U128.fwd(x)
    err_blk_tail = (rescale_a8_activation(a_blk, sc_blk)[:, 128:] - x_rot[:, 128:]).pow(2).mean().item()
    err_tok_tail = (rescale_a8_activation(a_tok, sc_tok)[:, 128:] - x_rot[:, 128:]).pow(2).mean().item()
    assert err_blk_tail * 20.0 < err_tok_tail, (
        f"Expected block-128 to quarantine block-0 spike (>20x lower tail MSE), "
        f"got blk={err_blk_tail:.3e} vs tok={err_tok_tail:.3e}"
    )

    # Exact TP invariance across TP=1, 2, 4 (bit-identical a and scale, exact FP32 matmul sum)
    y_tp1 = a8_matmul_hilo(a_blk, W, None, sc_blk, tp_ranks=1, block_size=128)
    for tp in (2, 4):
        clear_a8_memo()
        a_tp, sc_tp = quantize_activation_a8(x, U128, tp_ranks=tp, block_size=128)
        assert torch.equal(a_tp, a_blk)
        assert torch.equal(sc_tp, sc_blk)
        y_tp = a8_matmul_hilo(a_tp, W, None, sc_tp, tp_ranks=tp, block_size=128)
        assert torch.allclose(y_tp, y_tp1, atol=1e-5, rtol=1e-5)

    # Memo isolation: calling block_size=None right after block_size=128 must not collide
    clear_a8_memo()
    a1, s1 = quantize_activation_a8(x, U128, block_size=128)
    a2, s2 = quantize_activation_a8(x, U128, block_size=None)
    assert s1.shape == (T, K // 128, 1)
    assert s2.shape == (T, 1)
    assert not torch.equal(a1, a2)


def test_block128_orig_basis_and_small_k_divisor():
    torch.manual_seed(99)
    # Non-multiple of 128 (K=192 -> pow2_block(192, 128)=64) works cleanly
    x = torch.randn(4, 192, dtype=torch.float32)
    U = RHT(192, 7, 64)
    a, sc = quantize_activation_a8(x, U, block_size=128)
    assert sc.shape == (4, 3, 1)
    x_q = quantize_activation_a8_orig_basis(x, U, block_size=128)
    assert x_q.shape == x.shape
    assert torch.isfinite(x_q).all()


def test_block128_planted_faults_refused():
    x = torch.randn(2, 256, dtype=torch.float32)
    U = RHT(256, 1, 128)
    with pytest.raises(ValueError, match="power of 2"):
        quantize_activation_a8(x, U, block_size=100)
    with pytest.raises(ValueError, match="power of 2"):
        quantize_activation_a8(x, U, block_size=0)
    # TP=4 on K=256 gives K/tp=64, which is not divisible by block_size=128 (or rot_in=128)
    U64 = RHT(256, 1, 64)
    with pytest.raises(ValueError, match="block_size"):
        quantize_activation_a8(x, U64, tp_ranks=4, block_size=128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 hi/lo GPU parity test")
def test_block128_cuda_bf16_hilo_matches_fp64_reference():
    torch.manual_seed(123)
    dev = torch.device("cuda")
    T, K, N = 16, 1024, 128
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    x[:, 5] = 50.0
    U = RHT(K, 11, 128, device=dev)
    W_f32 = torch.randn(N, K, device=dev, dtype=torch.float32) * 0.2
    w_hi = W_f32.to(torch.bfloat16)
    w_lo = (W_f32 - w_hi.float()).to(torch.bfloat16)

    clear_a8_memo()
    a, sc = quantize_activation_a8(x, U, block_size=128)
    y_gpu = a8_matmul_hilo(a, w_hi, w_lo, sc, block_size=128)

    # Exact FP64 per-block reference
    n_blk = K // 128
    y_ref = torch.zeros(T, N, device=dev, dtype=torch.float64)
    W_rec = (w_hi.double() + w_lo.double())
    for b in range(n_blk):
        k0, k1 = b * 128, (b + 1) * 128
        y_ref += (a[:, k0:k1].double() @ W_rec[:, k0:k1].T) * sc[:, b, :].double()
    max_err = (y_gpu.double() - y_ref).abs().max().item()
    assert max_err < 5e-4, f"CUDA BF16 hi/lo block-128 matmul drifted from FP64 ref: max_err={max_err:.3e}"
