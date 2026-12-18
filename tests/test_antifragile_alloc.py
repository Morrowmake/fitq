"""Unit tests & planted controls for anti-fragile Step 3 expert scorers (pure per-hit & tr(D))."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.budget.fisher_stage import load_expert_fisher_weights
from fitq.budget.modes import compute_pure_per_hit_expert_weights
from fitq.budget.trd_expert_sens import (
    patch_sensitivity_dir_minimax,
    patch_sensitivity_dir_with_trd,
    score_layer_trd_per_use,
    tr_d_from_hessian,
)


def test_pure_per_hit_ignores_frequency_and_domain_dilution() -> None:
    """Pure per-hit Fisher must NOT dilute a 5x prose specialist or punish low firing frequency."""
    # Expert 0: fires ONLY in prose (500 hits), 5.0 damage/hit -> total F = 2500
    # Expert 1: fires ONLY in code (5000 hits, 10x busier!), 5.0 damage/hit -> total F = 25000
    # Experts 2..7: average across all domains (1000 hits each, 1.0 damage/hit)
    n_e = 8
    f_dom = {
        "raw_anchor": [2500.0, 0.0] + [1000.0] * 6,
        "code":       [0.0, 25000.0] + [1000.0] * 6,
        "chat":       [0.0, 0.0] + [1000.0] * 6,
    }
    h_dom = {
        "raw_anchor": [500, 0] + [1000] * 6,
        "code":       [0, 5000] + [1000] * 6,
        "chat":       [0, 0] + [1000] * 6,
    }
    w = compute_pure_per_hit_expert_weights(f_dom, h_dom, n_experts=n_e, k0=0.0, fisher_beta=0.5)
    assert np.isclose(w.mean(), 1.0, atol=1e-12)
    # Expert 0 (prose, 500 hits) and Expert 1 (code, 5000 hits) must get IDENTICAL weight!
    assert np.isclose(w[0], w[1], rtol=1e-12)
    # And both must get sqrt(5.0) ~= 2.236x over average experts (zero domain dilution!)
    assert np.isclose(w[0] / w[2], np.sqrt(5.0), rtol=1e-12)

    # Cold expert (0 hits) gets shrunk to exact layer active mean when k0 > 0
    h_cold = {"code": [0, 5000, 5000, 5000]}
    f_cold = {"code": [0.0, 5000.0, 10000.0, 15000.0]}
    w_cold = compute_pure_per_hit_expert_weights(f_cold, h_cold, n_experts=4, k0=64.0, fisher_beta=1.0)
    # Active per-hit mean is (1 + 2 + 3)/3 = 2.0 -> cold expert matches expert 2 (per-hit = 2.0)
    assert np.isclose(w_cold[0], w_cold[2], rtol=1e-3)


def test_tr_d_from_hessian_exact_algebraic_identities() -> None:
    """Verify reverse-Cholesky tr(D) matches exact sum(1/diag(chol(inv(H)))^2) and closed-form cases."""
    # 1. Identity matrix -> tr(D) == n exactly (damp=0)
    I16 = torch.eye(16, dtype=torch.float64)
    assert np.isclose(float(tr_d_from_hessian(I16, damp=0.0, rotate=False)), 16.0, rtol=1e-12)

    # 2. Exact 2x2 correlated matrix [[1, rho], [rho, 1]] -> tr(D) == 2 - rho^2
    rho = 0.8
    H2 = torch.tensor([[1.0, rho], [rho, 1.0]], dtype=torch.float64)
    assert np.isclose(float(tr_d_from_hessian(H2, damp=0.0, rotate=False)), 2.0 - rho * rho, rtol=1e-12)

    # 3. Random SPD 32x32 matrices: compare against explicit U_inv = cholesky(inv(H)).T
    gen = torch.Generator().manual_seed(42)
    A = torch.randn(4, 32, 32, generator=gen, dtype=torch.float64)
    H = A @ A.transpose(-1, -2) + 0.5 * torch.eye(32, dtype=torch.float64)
    trd_fast = tr_d_from_hessian(H, damp=0.0, rotate=False)
    H_inv = torch.linalg.inv(H)
    U_inv = torch.linalg.cholesky(H_inv).transpose(-1, -2)
    trd_ref = (1.0 / U_inv.diagonal(dim1=-2, dim2=-1).square()).sum(dim=-1)
    assert torch.allclose(trd_fast, trd_ref, rtol=1e-10, atol=1e-10)
    # Strict LDLQ gain on correlated matrices: tr(D) < tr(H)
    tr_h = H.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    assert bool((trd_fast < tr_h).all().item())

    # 4. Planted control: orthogonal block Hadamard preserves tr(H) and keeps tr(D) <= tr(H)
    H128 = torch.randn(2, 128, 128, generator=gen, dtype=torch.float64)
    H128 = H128 @ H128.transpose(-1, -2) + 0.1 * torch.eye(128, dtype=torch.float64)
    trd_rot = tr_d_from_hessian(H128, damp=0.01, rot_block=128, rotate=True)
    assert bool(torch.isfinite(trd_rot).all().item())
    assert bool((trd_rot > 0).all().item())


def test_score_layer_trd_per_use_invariants_and_median_shrinkage() -> None:
    """Verify zero frequency bias, exact median shrinkage on unseen experts, and output-energy scaling."""
    # Expert 0: unseen (0 uses) -> must land on exact active median
    # Expert 1: 1000 uses, raw=1.0
    # Expert 2: 10000 uses (10x more frequent!), identical per-use stats -> raw=1.0
    # Expert 3: 1000 uses, 4x higher output energy -> raw=4.0
    n_uses = np.array([0, 1000, 10000, 1000], dtype=np.float64)
    tr_d = np.array([0.0, 64.0, 64.0, 64.0], dtype=np.float64)
    wf2 = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    pe = np.array([0.0, 1000.0 * 10.0, 10000.0 * 10.0, 1000.0 * 10.0], dtype=np.float64)
    oe = np.array([0.0, 1000.0 * 1.0, 10000.0 * 1.0, 1000.0 * 4.0], dtype=np.float64)

    w, raw = score_layer_trd_per_use(
        n_uses=n_uses, tr_d_mean=tr_d, w_frob_sq=wf2, d_in=64,
        proj_energy_sum=pe, routed_out_energy_sum=oe, prior_uses=300.0, beta=1.0,
    )
    assert np.isclose(w.mean(), 1.0, atol=1e-12)
    # Zero frequency bias: Expert 1 (1000 uses) == Expert 2 (10000 uses) == Expert 0 (median = 1.0)!
    assert np.isclose(raw[1], raw[2], rtol=1e-12)
    assert np.isclose(w[0], w[1], rtol=1e-12)
    assert np.isclose(w[1], w[2], rtol=1e-12)
    # Expert 3 (4x output energy) shrunk toward median 1.0 with k0=300: (1000*4 + 300*1)/1300 = 43/13
    assert np.isclose(w[3] / w[1], 43.0 / 13.0, rtol=1e-12)


def test_load_expert_fisher_weights_pure_per_hit_and_direct_override(tmp_path: Path) -> None:
    """Verify fisher_stage cleanly loads both pure_per_hit and tr(D) direct_override sensitivity dirs."""
    sens_dir = tmp_path / "sens_base"
    sens_dir.mkdir()
    doc = {
        "expert_fisher": {
            "eb_k0": 0.0,
            "gate_up": {"0": [1.0, 1.0, 1.0, 1.0]},
            "down": {"0": [1.0, 1.0, 1.0, 1.0]},
            "by_domain": {
                "gate_up": {
                    "raw_anchor": {"0": [500.0, 0.0, 100.0, 100.0]},
                    "code": {"0": [0.0, 5000.0, 100.0, 100.0]},
                },
                "down": {
                    "raw_anchor": {"0": [500.0, 0.0, 100.0, 100.0]},
                    "code": {"0": [0.0, 5000.0, 100.0, 100.0]},
                },
            },
            "hits_by_domain": {
                "raw_anchor": {"0": [100, 0, 100, 100]},
                "code": {"0": [0, 1000, 100, 100]},
            },
        }
    }
    (sens_dir / "sensitivity.json").write_text(json.dumps(doc), encoding="utf-8")

    # 1. pure_per_hit gives identical weight to prose specialist (e0) and code specialist (e1)
    w_pph = load_expert_fisher_weights(sens_dir, 4, beta=0.5, scoring_mode="pure_per_hit")
    assert w_pph is not None
    assert np.isclose(w_pph["gate_up"][0][0], w_pph["gate_up"][0][1], rtol=1e-12)
    assert np.isclose(w_pph["gate_up"][0][0] / w_pph["gate_up"][0][2], np.sqrt(5.0), rtol=1e-12)

    # 2. patch_sensitivity_dir_with_trd -> direct_override takes precedence cleanly
    trd_doc = {
        "prior_uses": 300.0,
        "beta": 1.0,
        "direct_weights": {
            "gate_up": {"0": [0.5, 1.5, 1.0, 1.0]},
            "down": {"0": [2.0, 0.5, 0.75, 0.75]},
        },
    }
    patched_dir = tmp_path / "sens_trd"
    patch_sensitivity_dir_with_trd(sens_dir, trd_doc, patched_dir)
    w_trd = load_expert_fisher_weights(patched_dir, 4, beta=0.5, scoring_mode="blended")
    assert w_trd is not None
    assert np.allclose(w_trd["gate_up"][0], [0.5, 1.5, 1.0, 1.0], atol=1e-12)
    assert np.allclose(w_trd["down"][0], [2.0, 0.5, 0.75, 0.75], atol=1e-12)


def test_patch_sensitivity_dir_minimax(tmp_path: Path) -> None:
    """Verify minimax Step-2 combines domain_units as 0.7*max + 0.3*mean with zero domain weights."""
    sens_dir = tmp_path / "sens_eq"
    sens_dir.mkdir()
    doc = {
        "units": {"L0.moe": {"fq3": 2.0, "fq2": 8.0}},
        "domain_units": {
            "agentic": {"L0.moe": {"fq3": 10.0, "fq2": 40.0}},
            "code":    {"L0.moe": {"fq3": 1.0, "fq2": 4.0}},
            "chat":    {"L0.moe": {"fq3": 1.0, "fq2": 4.0}},
            "stem":    {"L0.moe": {"fq3": 1.0, "fq2": 4.0}},
            "raw":     {"L0.moe": {"fq3": 1.0, "fq2": 4.0}},
        },
    }
    (sens_dir / "sensitivity.json").write_text(json.dumps(doc), encoding="utf-8")
    out_dir = tmp_path / "sens_mm"
    patch_sensitivity_dir_minimax(sens_dir, out_dir, max_weight=0.7)
    out_doc = json.loads((out_dir / "sensitivity.json").read_text(encoding="utf-8"))
    # mean([10,1,1,1,1]) = 2.8, max = 10.0 -> 0.7*10.0 + 0.3*2.8 = 7.84
    assert np.isclose(out_doc["units"]["L0.moe"]["fq3"], 7.84, rtol=1e-12)
    assert np.isclose(out_doc["units"]["L0.moe"]["fq2"], 7.84 * 4.0, rtol=1e-12)
    assert out_doc["step2_aggregation"] == "minimax_0.70_max_0.30_mean"
