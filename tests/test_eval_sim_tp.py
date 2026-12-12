# SPDX-License-Identifier: Apache-2.0
"""Tests for serving-faithful TP=N A8 activation simulation (--sim-tp) in fitq eval."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from fitq import eval as fitq_eval
from fitq.convert.a8 import (
    a8_matmul_hilo,
    bind_a8_linear,
    clear_a8_memo,
    quantize_activation_a8,
)
from fitq.eval_text import EvalError
from fitq.format.hadamard import RHT


def test_quantize_activation_a8_tp2_matches_explicit_per_rank_reference():
    torch.manual_seed(0)
    clear_a8_memo()
    K = 64
    N = 32
    # TP=2 safe input rotation (block=32 divides K/2=32)
    U = RHT(K, seed=42, max_block=32)
    # Construct x with a large outlier in rank 0 only so TP=2 gives rank 1 much finer scale than TP=1
    x = torch.randn(4, K, dtype=torch.bfloat16) * 0.1
    x[:, 0] = 25.0

    a1, s1 = quantize_activation_a8(x, U, tp_ranks=1)
    a2, s2 = quantize_activation_a8(x, U, tp_ranks=2)
    assert s1.shape == (4, 1)
    assert s2.shape == (4, 2, 1)

    # Explicit per-rank reference
    x_rot = U.fwd(x.float())
    for r in range(2):
        xr = x_rot[:, r * 32 : (r + 1) * 32]
        amax_r = xr.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        ar_ref = torch.round(xr * (127.0 / amax_r)).clamp(-127.0, 127.0)
        sr_ref = amax_r / 127.0
        assert torch.equal(a2[:, r * 32 : (r + 1) * 32], ar_ref)
        assert torch.equal(s2[:, r, :], sr_ref)

    # Rank 1 scale must be dramatically smaller than rank 0 scale (outlier isolated to rank 0!)
    assert float(s2[:, 1, :].max()) < float(s2[:, 0, :].min()) * 0.25

    # Matmul parity with explicit rank-local BF16 partial sum + AllReduce
    w = torch.randn(N, K, dtype=torch.float32)
    w_hi = w.to(torch.bfloat16)
    w_lo = (w - w_hi.float()).to(torch.bfloat16)
    y_tp2 = a8_matmul_hilo(a2, w_hi, w_lo, s2, tp_ranks=2, partial_dtype=torch.bfloat16)

    y_ref = torch.zeros(4, N, dtype=torch.float32)
    for r in range(2):
        k0, k1 = r * 32, (r + 1) * 32
        yr = a8_matmul_hilo(a2[:, k0:k1], w_hi[:, k0:k1], w_lo[:, k0:k1], s2[:, r, :])
        y_ref = y_ref + yr.to(torch.bfloat16).float()
    assert torch.equal(y_tp2, y_ref)

    # Bound nn.Linear matches a8_matmul_hilo
    lin = nn.Linear(K, N, bias=False, dtype=torch.bfloat16)
    lin.weight.data.copy_(w_hi)
    bind_a8_linear(lin, U, w_lo=w_lo, tp_ranks=2)
    assert torch.equal(lin(x), y_tp2.to(torch.bfloat16))


def test_quantize_activation_a8_tp2_refuses_non_tp_safe_rot_in():
    """Planted fault: rot_in=64 cannot be split across TP=2 for K=64 (K/tp=32 < rot_in=64)."""
    U_unsafe = RHT(64, seed=7, max_block=64)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="tp-safe 2"):
        quantize_activation_a8(x, U_unsafe, tp_ranks=2)


def test_eval_cli_sim_tp_validation():
    a = fitq_eval.build_parser().parse_args(["--orig", "m", "--quant", "q", "--sim-tp", "2"])
    assert a.sim_tp == 2

    # Planted faults: --sim-tp < 1 or --sim-tp > 1 with --activation a16 must fail loudly
    with pytest.raises(EvalError, match="--sim-tp must be >= 1"):
        fitq_eval.evaluate_checkpoint("m", "q", [], sim_tp=0)
    with pytest.raises(EvalError, match="requires --activation a8"):
        fitq_eval.evaluate_checkpoint("m", "q", [], activation="a16", sim_tp=2)
