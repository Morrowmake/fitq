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
    c_shr = project_single_width_curve(kl_ref, "fq3", fmt="2.0", shrink_kl=k_iso, shrink_gated=False)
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
    c_dn = project_single_width_curve(kl_ref, "fq3", fmt="2.0", shrink_kl=k_early, shrink_gated=False)
    c_sub = project_single_width_curve(kl_ref, "fq3", fmt="2.0", shrink_kl=k_sub, shrink_gated=True)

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

    # Flag ON: 2-shard merge matches 1-shard reference bit-for-bit AND diverges meaningfully from flag OFF (planted control)
    monkeypatch.setenv("FITQ_SHRINK_KL_PRICING", "1")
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
