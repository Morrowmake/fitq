# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fitq.budget.fisher_math import (
    FISHER_SHARD_SCHEMA,
    AllocUnit,
    _finalize_fisher_document,
    merge_fisher_shards,
    project_single_width_curve,
    width_mse_map,
)


def test_shrink_kl_isotropic_matches_linear_down():
    """When alpha == 1 (K_l == F_noise), orthogonal m(1-m) + alpha*m^2 reduces identically to linear m/m_ref."""
    w_mse = width_mse_map("2.0")
    m_ref = float(w_mse["fq3"])
    kl_ref = 0.002
    k_iso = kl_ref / m_ref  # alpha = 1.0
    c_lin = project_single_width_curve(kl_ref, "fq3", fmt="2.0")
    c_shr = project_single_width_curve(kl_ref, "fq3", fmt="2.0", shrink_kl=k_iso)
    for w in c_lin:
        assert c_shr[w] == pytest.approx(c_lin[w], rel=1e-6, abs=1e-9), f"mismatch at {w}: {c_shr[w]} vs {c_lin[w]}"


def test_shrink_kl_early_layer_lifts_low_bit_ratio_and_preserves_high_bit():
    """With early-layer alpha=4.5, fq0p5/fq1 jumps sharply above 1.95x while fq3..fq6 barely shift; alpha<1 clamps to linear."""
    w_mse = width_mse_map("2.0")
    m_ref = float(w_mse["fq3"])
    kl_ref = 0.002
    k_early = 4.5 * (kl_ref / m_ref)
    k_sub = 0.4 * (kl_ref / m_ref)

    c_lin = project_single_width_curve(kl_ref, "fq3", fmt="2.0")
    c_dn = project_single_width_curve(kl_ref, "fq3", fmt="2.0", shrink_kl=k_early)
    c_sub = project_single_width_curve(kl_ref, "fq3", fmt="2.0", shrink_kl=k_sub)

    ratio_lin = c_lin["fq0p5"] / c_lin["fq1"]
    ratio_dn = c_dn["fq0p5"] / c_dn["fq1"]
    assert 1.90 < ratio_lin < 2.00
    assert ratio_dn > 2.75, f"expected strong fq0p5/fq1 lift for alpha=4.5, got {ratio_dn}"
    assert c_dn["fq0p5"] > 2.5 * c_lin["fq0p5"]
    # Sub-isotropic alpha < 1.0 clamps to exact linear (never discounts below linear)
    for w in c_lin:
        assert c_sub[w] == pytest.approx(c_lin[w], rel=1e-6, abs=1e-9)
    # High-bit codes remain nearly identical
    assert c_dn["fq4"] == pytest.approx(c_lin["fq4"], rel=0.03)
    assert c_dn["8"] == pytest.approx(c_lin["8"], rel=1e-3)


def test_shrink_kl_merge_parity_and_flag_off_exact(tmp_path: Path, monkeypatch):
    """1-shard vs 2-shard merge produces exact parity with flag ON, and exact stock curves with flag OFF."""
    rng = np.random.default_rng(42)
    P, B = 4, 8
    uids = ["L0.down", "L0.gate_up"]
    a_unit = {"fq3_eq": {u: rng.normal(0.0, 1.0, size=(P, B)) for u in uids}}
    a_shrink = {u: rng.normal(0.0, 15.0, size=(P, B)) for u in uids}
    row_domains = ["code"] * 4 + ["chat"] * 4
    row_toks = np.full(B, 1000.0, dtype=np.float64)
    row_sids = [f"s{i}" for i in range(B)]

    units_meta = [AllocUnit(u, 0, "mlp", (u,), 1, 1, 1.0) for u in uids]

    # Build 2 shards splitting rows 0..3 and 4..7
    shard_dirs = []
    for si, (r0, r1) in enumerate([(0, 4), (4, 8)]):
        sd = tmp_path / f"s{si}"
        sd.mkdir()
        sdoc = {
            "format": FISHER_SHARD_SCHEMA,
            "schema": FISHER_SHARD_SCHEMA,
            "fitq_format": "2.0",
            "method": "fisher_1bwd",
            "model": "toy",
            "model_sha256": "msha",
            "text_sha256": "tsha",
            "batch_sizes": [4, 4],
            "shard": si,
            "num_shards": 2,
            "rows": r1 - r0,
            "seq_len": 1024,
            "probes": P,
            "seed": 0,
            "ref_spec": "fq3_eq",
            "specs": ["fq3_eq"],
            "within_layer_mode": "blended",
            "expert_accum_mode": "incoherent",
            "eb_k0": 64.0,
            "n_layers": 1,
            "n_experts": 4,
            "domains": ["chat", "code"],
            "domain_weighting": "session",
            "row_domains": row_domains[r0:r1],
            "row_session_ids": row_sids[r0:r1],
            "row_global_ids": list(range(r0, r1)),
            "row_scored_tokens": [int(x) for x in row_toks[r0:r1]],
            "kl_mask": {"source": "test"},
            "unit_uids": uids,
            "has_head": False,
            "a_unit_by_spec": {"fq3_eq": {u: a_unit["fq3_eq"][u][:, r0:r1].tolist() for u in uids}},
            "a_shrink": {u: a_shrink[u][:, r0:r1].tolist() for u in uids},
            "shrink_gated_uids": ["L0.gate_up"],
            "a_head_by_spec": None,
            "route_counts": None,
            "routed_energy": None,
            "exp_fisher_dom": None,
            "exp_hits_dom": None,
        }
        (sd / f"shard_{si}_of_2.json").write_text(json.dumps(sdoc))
        shard_dirs.append(sd)

    # Flag OFF: exact stock curves
    monkeypatch.setenv("FITQ_SHRINK_KL_PRICING", "0")
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "0")
    ref_off = _finalize_fisher_document(
        model_path="toy", units_meta=units_meta, head_unit=None, specs=["fq3_eq"], ref_spec="fq3_eq",
        domains=["chat", "code"], row_domains=row_domains, row_scored_tokens=row_toks,
        a_unit_by_spec=a_unit, a_head_by_spec=None, route_counts=None, routed_energy=None,
        exp_fisher_dom=None, exp_hits_dom=None, n_layers=1, n_experts=4, n_probes=P,
        seq_len=1024, seed=0, within_layer_mode="blended", expert_accum_mode="incoherent",
        eb_k0=64.0, kl_mask_summary={"source": "test"}, domain_weighting="session",
        row_session_ids=row_sids,
    )
    m_off = merge_fisher_shards(shard_dirs, tmp_path / "m_off")["document"]
    assert m_off["units"] == ref_off["units"]
    assert "shrink_diagnostics" in m_off

    # Default (env unset) enables BOTH shrink pricing and energy-preserving s_row
    monkeypatch.delenv("FITQ_SHRINK_KL_PRICING", raising=False)
    monkeypatch.delenv("FITQ_ENERGY_PRESERVE_SROW", raising=False)
    from fitq.budget.fisher_math import shrink_kl_pricing_enabled
    from fitq.convert.trellis import energy_preserve_srow_mode
    assert shrink_kl_pricing_enabled() is True
    assert energy_preserve_srow_mode() == "h"

    # Flag ON (both default-ON combined curve and LS-only): 2-shard merge matches 1-shard bit-for-bit
    monkeypatch.setenv("FITQ_SHRINK_KL_PRICING", "1")
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "0")
    ref_on = _finalize_fisher_document(
        model_path="toy", units_meta=units_meta, head_unit=None, specs=["fq3_eq"], ref_spec="fq3_eq",
        domains=["chat", "code"], row_domains=row_domains, row_scored_tokens=row_toks,
        a_unit_by_spec=a_unit, a_head_by_spec=None, route_counts=None, routed_energy=None,
        exp_fisher_dom=None, exp_hits_dom=None, n_layers=1, n_experts=4, n_probes=P,
        seq_len=1024, seed=0, within_layer_mode="blended", expert_accum_mode="incoherent",
        eb_k0=64.0, kl_mask_summary={"source": "test"}, domain_weighting="session",
        row_session_ids=row_sids, a_shrink_by_uid=a_shrink, shrink_gated_uids={"L0.gate_up"},
    )
    m_on = merge_fisher_shards(shard_dirs, tmp_path / "m_on")["document"]
    assert m_on["units"] == ref_on["units"]
    assert m_on["domain_units"] == ref_on["domain_units"]
    assert m_on["units"]["L0.down"]["fq0p5"] > 2.0 * m_off["units"]["L0.down"]["fq0p5"]
    assert m_on["units"]["L0.gate_up"]["fq0p5"] > 2.0 * m_off["units"]["L0.gate_up"]["fq0p5"]


def test_looped_hybrid_fusion_propagates_shrink_alpha(monkeypatch):
    """fuse_qbg_direct_and_fisher carries shrink_diagnostics alpha when FITQ_SHRINK_KL_PRICING=1."""
    from fitq.budget.looped_hybrid_sens import fuse_qbg_direct_and_fisher

    units = [
        AllocUnit("L0.down", 0, "mlp", ("L0.down",), 1024, 1, 1.0, is_expert=True),
        AllocUnit("L0.gate_up", 0, "mlp", ("L0.gate_up",), 2048, 1, 1.0, is_expert=True),
    ]
    fisher_doc = {
        "units": {
            "L0.down": {"fq3": 0.001},
            "L0.gate_up": {"fq3": 0.002},
        },
        "shrink_diagnostics": {
            "L0.down": {"alpha": 4.5, "kl_ref": 0.001, "shrink_kl": 0.17},
            "L0.gate_up": {"alpha": 0.5, "kl_ref": 0.002, "shrink_kl": 0.03},
        },
    }
    monkeypatch.setenv("FITQ_SHRINK_KL_PRICING", "0")
    monkeypatch.setenv("FITQ_ENERGY_PRESERVE_SROW", "0")
    off = fuse_qbg_direct_and_fisher({0: 0.01}, {}, fisher_doc, units, n_layers=1)
    monkeypatch.setenv("FITQ_SHRINK_KL_PRICING", "1")
    on_ls = fuse_qbg_direct_and_fisher({0: 0.01}, {}, fisher_doc, units, n_layers=1)

    assert on_ls["units"]["L0.down"]["fq0p5"] > 2.5 * off["units"]["L0.down"]["fq0p5"]
    # alpha=0.5 < 1 clamps to exact linear under LS mode
    assert on_ls["units"]["L0.gate_up"]["fq0p5"] == pytest.approx(off["units"]["L0.gate_up"]["fq0p5"], rel=1e-6)

    # Under default energy-preserving gamma_H mode, uses combined m + K*(1-sqrt(1-m))^2 curve
    monkeypatch.delenv("FITQ_ENERGY_PRESERVE_SROW", raising=False)
    on_ep = fuse_qbg_direct_and_fisher({0: 0.01}, {}, fisher_doc, units, n_layers=1)
    assert 1.75 * off["units"]["L0.down"]["fq0p5"] < on_ep["units"]["L0.down"]["fq0p5"] < on_ls["units"]["L0.down"]["fq0p5"]


def test_energy_preserving_srow_restores_norm_and_block_shard_invariant():
    """apply_energy_preserving_srow restores ||Q||_F == ||W||_F, clamps <=1.5, never shrinks, and is block-invariant."""
    import torch
    from fitq.convert.trellis import apply_energy_preserving_srow

    torch.manual_seed(0)
    W = torch.randn(128, 64, dtype=torch.float32)
    s_old = torch.full((128, 1), 0.25, dtype=torch.float32)
    # Simulate 0.72x least-squares shrinkage + orthogonal noise -> ||Q|| < ||W||
    Q_shrunk = 0.72 * W + 0.20 * torch.randn_like(W)
    Q_new, s_new = apply_energy_preserving_srow(W, Q_shrunk, s_old)

    assert float(torch.linalg.vector_norm(Q_new.double())) == pytest.approx(
        float(torch.linalg.vector_norm(W.double())), rel=1e-5
    )
    ratio = (s_new / s_old).squeeze()
    assert float(ratio.min()) == pytest.approx(float(ratio.max()), rel=1e-6)
    assert 1.15 < float(ratio[0]) < 1.50

    # Already louder than W -> strict no-op (never shrinks below 1.0)
    Q_loud = 1.25 * W
    Q_noop, s_noop = apply_energy_preserving_srow(W, Q_loud, s_old)
    assert torch.equal(Q_noop, Q_loud)
    assert torch.equal(s_noop, s_old)

    # 3D block-diagonal H_out (block_rows=64): full vs split slices are 0-bit identical
    Q_blk_full, s_blk_full = apply_energy_preserving_srow(W, Q_shrunk, s_old, block_rows=64)
    Q_b0, s_b0 = apply_energy_preserving_srow(W[:64], Q_shrunk[:64], s_old[:64], block_rows=64)
    Q_b1, s_b1 = apply_energy_preserving_srow(W[64:], Q_shrunk[64:], s_old[64:], block_rows=64)
    assert torch.equal(Q_blk_full, torch.cat([Q_b0, Q_b1], dim=0))
    assert torch.equal(s_blk_full, torch.cat([s_b0, s_b1], dim=0))


def test_combined_energy_preserving_shrink_curve_exact():
    """When energy_preserving=True, curve follows F_noise*m + K_l*(1 - sqrt(1-m))^2 without double-pricing."""
    w_mse = width_mse_map("2.0")
    m_ref = float(w_mse["fq3"])
    kl_ref = 0.002
    f_noise = kl_ref / m_ref
    k_early = 5.0 * f_noise

    c_lin = project_single_width_curve(kl_ref, "fq3", fmt="2.0")
    c_ls = project_single_width_curve(kl_ref, "fq3", fmt="2.0", shrink_kl=k_early, energy_preserving=False)
    c_ep = project_single_width_curve(kl_ref, "fq3", fmt="2.0", shrink_kl=k_early, energy_preserving=True)
    c_zero = project_single_width_curve(kl_ref, "fq3", fmt="2.0", shrink_kl=0.0, energy_preserving=True)

    # K_l=0 under energy_preserving reduces identically to linear F_noise * m
    for w in c_lin:
        assert c_zero[w] == pytest.approx(c_lin[w], rel=1e-6, abs=1e-9)
    # Combined curve lifts fq0p5 sharply above linear, yet strictly less than un-rescaled LS shrink curve
    assert c_ep["fq0p5"] > 1.8 * c_lin["fq0p5"]
    assert c_ep["fq0p5"] < c_ls["fq0p5"]
    assert c_ep["fq0p5"] / c_ep["fq1"] > 2.7
    # High-bit fq3 anchor shifts < 3.5% even at alpha=5
    assert c_ep["fq3"] == pytest.approx(c_lin["fq3"], rel=0.035)


def test_activation_weighted_energy_preserving_srow_prevents_nullspace_overshoot():
    """H-weighted gamma_H avoids overshooting active directions when error sits in H's nullspace."""
    import torch
    from fitq.convert.trellis import apply_energy_preserving_srow

    torch.manual_seed(7)
    # Strong anisotropy: first 16 input dims carry 99% of activation energy, remaining 48 are near-nullspace
    diag = torch.cat([torch.full((16,), 100.0), torch.full((48,), 0.01)])
    H = torch.diag(diag)
    W = torch.randn(128, 64, dtype=torch.float32)
    s_old = torch.full((128, 1), 0.25, dtype=torch.float32)
    # Q matches W almost perfectly on active dims (0.995x), shrinks heavily only on inactive dims (0.5x)
    Q = W.clone()
    Q[:, :16] = 0.995 * W[:, :16]
    Q[:, 16:] = 0.50 * W[:, 16:]

    Q_frob, s_frob = apply_energy_preserving_srow(W, Q, s_old, H=H, mode="frob")
    Q_h, s_h = apply_energy_preserving_srow(W, Q, s_old, H=H, mode="h")

    g_frob = float((s_frob / s_old)[0].item())
    g_h = float((s_h / s_old)[0].item())
    # Plain Frobenius wildly overshoots active dims (> 1.25x!), whereas H-weighted stays ~1.005x (exact active energy)
    assert g_frob > 1.25
    assert 1.002 < g_h < 1.010
    e_w = float(((W.double() @ H.double()) * W.double()).sum())
    e_qh = float(((Q_h.double() @ H.double()) * Q_h.double()).sum())
    assert e_qh == pytest.approx(e_w, rel=1e-5)

    # 3D block-diagonal H_out invariance under H-weighted mode
    Q_bf, s_bf = apply_energy_preserving_srow(W, Q, s_old, H=H, mode="h", block_rows=64)
    Q_b0, s_b0 = apply_energy_preserving_srow(W[:64], Q[:64], s_old[:64], H=H, mode="h", block_rows=64)
    Q_b1, s_b1 = apply_energy_preserving_srow(W[64:], Q[64:], s_old[64:], H=H, mode="h", block_rows=64)
    assert torch.equal(Q_bf, torch.cat([Q_b0, Q_b1], dim=0))
    assert torch.equal(s_bf, torch.cat([s_b0, s_b1], dim=0))
