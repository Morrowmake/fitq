# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU tests for Looped/Inkling P0 fixes: softcap+vocab head VJP, paired QBG calibration, dense splits, depth mass."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fitq.budget.fisher_sens import FisherSensitivityError, compute_head_fisher_probes
from fitq.budget.global_alloc import apply_depth_rebalance
from fitq.budget.looped_hybrid_sens import fuse_qbg_direct_and_fisher, paired_standin_mse_scale


def test_head_fisher_probes_matches_exact_autograd_with_softcap_and_vocab_truncation() -> None:
    """Architecture-correct logits_fn (Inkling-style softcap + unpadded vocab) matches exact FP32 autograd < 1e-5."""
    torch.manual_seed(7)
    B, S, D = 2, 6, 16
    V_pad, V_unpad = 40, 31
    cap = 15.0

    h = torch.randn((B, S, D), dtype=torch.float32) * 1.8
    W = torch.randn((V_pad, D), dtype=torch.float32) * 1.5
    dW = torch.randn((V_pad, D), dtype=torch.float32) * 0.05
    # Put huge garbage in padded vocab rows [V_unpad:] -> exact logits_fn MUST ignore them completely!
    W_poison = W.clone()
    W_poison[V_unpad:] = 1e4
    dW_poison = dW.clone()
    dW_poison[V_unpad:] = 1e4

    scored = torch.tensor([[False, True, True, False, True], [True, False, True, True, False]], dtype=torch.bool)

    def inkling_logits(hx: torch.Tensor, Wx: torch.Tensor) -> torch.Tensor:
        y = F.linear(hx, Wx[:V_unpad]).float()
        return torch.tanh(y / cap) * cap

    g_clean, a_clean = compute_head_fisher_probes(
        h, W, scored, n_probes=3, base_seed=11, head_dW=dW, logits_fn=inkling_logits,
    )
    g_poison, a_poison = compute_head_fisher_probes(
        h, W_poison, scored, n_probes=3, base_seed=11, head_dW=dW_poison, logits_fn=inkling_logits,
    )
    # Padded vocab rows must have ZERO effect!
    assert torch.allclose(g_clean, g_poison, atol=1e-6, rtol=1e-6)
    assert np.allclose(a_clean, a_poison, atol=1e-6, rtol=1e-6)

    # Planted control: omitting logits_fn (raw linear path) differs dramatically on poisoned padded vocab + softcap!
    g_raw, _ = compute_head_fisher_probes(h, W_poison, scored, n_probes=3, base_seed=11, head_dW=dW_poison)
    assert float((g_raw - g_clean).abs().max().item()) > 1.0

    # Verify exact analytical softcap Jacobian g_h = W[:V_unpad]^T ((1 - tanh^2(y/cap)) * v_t) and a_head
    for r in range(B):
        idx = torch.nonzero(scored[r], as_tuple=False).squeeze(-1)
        hc = h[r].index_select(0, idx)
        y_raw = F.linear(hc, W[:V_unpad])
        z = torch.tanh(y_raw / cap) * cap
        sech2 = 1.0 - torch.tanh(y_raw / cap).pow(2)
        p_t = F.softmax(z, dim=-1)
        sqrt_p = p_t.sqrt()
        gen = torch.Generator(device="cpu").manual_seed((11 + 1009 * r) & 0x7FFFFFFF)
        dz_ref = sech2 * F.linear(hc, dW[:V_unpad])
        for p_i in range(3):
            xi = torch.randint(0, 2, (idx.numel(), V_unpad), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0
            sp_xi = sqrt_p * xi
            v_t = sp_xi - sp_xi.sum(dim=-1, keepdim=True) * p_t
            g_ref = torch.matmul(v_t * sech2, W[:V_unpad])
            g_got = g_clean[p_i, r].index_select(0, idx)
            rel_err = float((g_got - g_ref).abs().max().item() / max(1e-8, float(g_ref.abs().max().item())))
            assert rel_err < 1e-5, f"softcap VJP rel_err={rel_err}"
            a_ref = float((v_t.double() * dz_ref.double()).sum().item())
            assert abs(a_clean[p_i, r] - a_ref) / max(1e-8, abs(a_ref)) < 1e-5


def test_paired_standin_mse_scale_fixes_2x_qbg_calibration_error() -> None:
    """Exact paired displacement scale E[e_2^2]/E[(e_2-e_3)^2] is ~0.675 (vs old buggy 1.356 naive diff)."""
    scale = paired_standin_mse_scale("fq2_eq", "fq3_eq")
    assert 0.60 < scale < 0.76, f"expected ~0.675 paired scale, got {scale}"


def test_fuse_qbg_uses_fisher_dense_shares_and_refuses_missing_layers() -> None:
    units = [
        SimpleNamespace(uid="L0.exp_gu", layer=0, is_expert=True, numel=1000),
        SimpleNamespace(uid="L0.exp_dn", layer=0, is_expert=True, numel=1000),
        SimpleNamespace(uid="L0.qkv", layer=0, is_expert=False, numel=100),
        SimpleNamespace(uid="L0.o_proj", layer=0, is_expert=False, numel=100),
    ]
    fisher_doc = {
        "units": {
            "L0.exp_gu": {"fq3": 3.0},
            "L0.exp_dn": {"fq3": 1.0},
            "L0.qkv": {"fq3": 9.0},
            "L0.o_proj": {"fq3": 1.0},
            "head": {"fq5": 0.01},
        }
    }
    fused = fuse_qbg_direct_and_fisher(
        {0: 0.04}, {0: 0.02}, fisher_doc, units, n_layers=1,
    )
    # Dense units with identical numel MUST follow 9:1 Fisher shares (not 1:1 numel split!)
    ratio_dense = fused["units"]["L0.qkv"]["fq2"] / fused["units"]["L0.o_proj"]["fq2"]
    assert ratio_dense == pytest.approx(9.0, rel=1e-6)
    ratio_exp = fused["units"]["L0.exp_gu"]["fq2"] / fused["units"]["L0.exp_dn"]["fq2"]
    assert ratio_exp == pytest.approx(3.0, rel=1e-6)

    # Planted fault: missing QBG layer MUST raise FisherSensitivityError (no silent 1e-9 fill!)
    with pytest.raises(FisherSensitivityError, match="missing QBG direct"):
        fuse_qbg_direct_and_fisher({}, {0: 0.02}, fisher_doc, units, n_layers=1)
    with pytest.raises(FisherSensitivityError, match="missing QBG direct"):
        fuse_qbg_direct_and_fisher({0: 0.04}, {}, fisher_doc, units, n_layers=1)


def test_depth_rebalance_separates_detrend_vs_tilt_and_preserves_expert_mass() -> None:
    units = [SimpleNamespace(uid=f"L{l}.exp", layer=l, is_expert=True) for l in range(8)]
    base_vals = [10.0, 6.0, 3.0, 2.0, 1.5, 1.2, 1.0, 0.8]
    def _make_curves():
        return {f"L{l}.exp": {"fq2": 3.8 * v, "fq3": v, "fq4": 0.3 * v} for l, v in enumerate(base_vals)}

    # 1. Detrend-only (detrend=True, beta=0.0) flattens the curve while preserving total expert mass!
    c_det = _make_curves()
    raw_tot = sum(sum(r.values()) for r in c_det.values())
    m_det = apply_depth_rebalance(c_det, units, fmt="2.0-dev", beta=0.0, detrend=True)
    assert len(m_det) == 8
    assert sum(sum(r.values()) for r in c_det.values()) == pytest.approx(raw_tot, rel=1e-9)
    # After detrending, spread should shrink dramatically
    fq3_det = [c_det[f"L{l}.exp"]["fq3"] for l in range(8)]
    assert max(fq3_det) / min(fq3_det) < 1.5

    # 2. Tilt-only (detrend=False, beta=0.8) applies pure exp(0.8*(d-0.5)) tilt (ratio e^0.8) & preserves mass!
    c_tilt = _make_curves()
    m_tilt = apply_depth_rebalance(c_tilt, units, fmt="2.0-dev", beta=0.8, detrend=False)
    assert m_tilt[7] / m_tilt[0] == pytest.approx(float(np.exp(0.8)), rel=1e-6)
    assert sum(sum(r.values()) for r in c_tilt.values()) == pytest.approx(raw_tot, rel=1e-9)

    # 3. Default beta=0.0, detrend=None is still a no-op
    c_noop = _make_curves()
    assert apply_depth_rebalance(c_noop, units, fmt="2.0-dev", beta=0.0) == {}
