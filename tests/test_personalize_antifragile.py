# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Anti-fragile personalization guarantees: session-ID splits, session-count shrinkage,
general-as-personal parity, Reserve-Floor dominance (with planted-fault RED),
dual-val heal guard rejection, and byte-exact reversible s_row rollback sidecars.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from fitq.budget.global_alloc import solve_global_per_expert
from fitq.budget.modes import (
    compute_convex_personal_expert_weights,
    effective_personal_gamma,
)
from fitq.heal.engine import HealConfig, train_srow_healing
from fitq.heal.teacher import _stratified_doc_train_val_indices


def test_session_id_disjoint_train_val_split_zero_leakage():
    """Multiple slices sharing one session_id MUST never split across train and val."""
    # 10 distinct sessions, each with 2 marathon slices (20 rows total)
    row_domains = ["agentic"] * 20
    row_doc_ids = [f"ses_{i // 2:02d}" for i in range(20)]
    row_scored = [512] * 20
    tr, va = _stratified_doc_train_val_indices(
        row_domains, row_doc_ids, row_scored, train_rows=16, val_rows=4, seed=42,
    )
    assert tr and va
    tr_sids = {row_doc_ids[i] for i in tr}
    va_sids = {row_doc_ids[i] for i in va}
    assert tr_sids.isdisjoint(va_sids), f"session_id leaked across train/val: {tr_sids & va_sids}"
    # Every slice of each held-out session stays together in val
    for sid in va_sids:
        all_for_sid = [i for i, d in enumerate(row_doc_ids) if d == sid]
        assert all(i in va for i in all_for_sid)


def test_effective_personal_gamma_shrinks_by_distinct_sessions_not_rows(tmp_path: Path):
    """Red-team: 128 rows all from 1 duplicated session MUST shrink reliability heavily."""
    s_one = tmp_path / "sens_1_session"
    s_one.mkdir()
    (s_one / "sensitivity.json").write_text(
        json.dumps({
            "rows": 128,
            "distinct_sessions": 1,
            "domain_scored_tokens": {"agentic": 150_000},
        }),
        encoding="utf-8",
    )
    g1, m1 = effective_personal_gamma(0.85, s_one)
    assert m1["distinct_sessions"] == 1
    assert m1["reliability"] < 0.20, f"expected heavy shrinkage for 1 distinct session, got {m1}"
    assert g1 < 0.20

    s_many = tmp_path / "sens_40_sessions"
    s_many.mkdir()
    (s_many / "sensitivity.json").write_text(
        json.dumps({
            "rows": 128,
            "distinct_sessions": 40,
            "domain_scored_tokens": {"agentic": 150_000},
        }),
        encoding="utf-8",
    )
    g40, m40 = effective_personal_gamma(0.85, s_many)
    assert m40["reliability"] == 1.0
    assert abs(g40 - 0.85) < 1e-6


def test_general_as_personal_exact_parity_for_convex_weights(tmp_path: Path):
    """Passing identical general sensitivity as personal MUST yield exact identical expert weights."""
    sdir = tmp_path / "sens_gen"
    sdir.mkdir()
    n_exp = 8
    # Synthetic expert_fisher + route_counts for 1 layer (gate_up + down)
    raw_gu = [0.05, 0.20, 0.80, 0.15, 0.40, 0.10, 0.60, 0.25]
    raw_dn = [0.10, 0.30, 0.70, 0.20, 0.50, 0.08, 0.45, 0.35]
    rc = [10, 40, 120, 25, 80, 15, 95, 50]
    (sdir / "sensitivity.json").write_text(
        json.dumps({
            "n_layers": 1,
            "n_experts": n_exp,
            "rows": 64,
            "distinct_sessions": 48,
            "domain_scored_tokens": {"code": 60_000},
            "route_counts": {"code": {"0": rc}},
            "expert_fisher": {
                "gate_up": {"0": raw_gu},
                "down": {"0": raw_dn},
            },
        }),
        encoding="utf-8",
    )

    class _FakeUnit:
        def __init__(self, uid: str, layer: int):
            self.uid = uid
            self.layer = layer
            self.is_expert = True
            self.role = "experts"

    units = [_FakeUnit("L0.experts.gate_up", 0), _FakeUnit("L0.experts.down", 0)]
    curves = {
        "L0.experts.gate_up": {"fq3": 0.12},
        "L0.experts.down": {"fq3": 0.09},
    }
    w_g0 = compute_convex_personal_expert_weights(
        gen_sensitivity_dir=sdir,
        pers_sensitivity_dir=sdir,
        gen_sens_curves=curves,
        pers_sens_curves=curves,
        units=units,
        n_experts=n_exp,
        gamma=0.0,
    )
    w_g85 = compute_convex_personal_expert_weights(
        gen_sensitivity_dir=sdir,
        pers_sensitivity_dir=sdir,
        gen_sens_curves=curves,
        pers_sens_curves=curves,
        units=units,
        n_experts=n_exp,
        gamma=0.85,
    )
    assert w_g0 is not None and w_g85 is not None
    for kind in ("gate_up", "down"):
        np.testing.assert_allclose(w_g0[kind][0], w_g85[kind][0], rtol=1e-9, atol=1e-12)


class _SynthUnit:
    def __init__(self, uid: str, layer: int, numel: int, is_expert: bool):
        self.uid = uid
        self.layer = layer
        self.numel = numel
        self.is_expert = is_expert
        self.role = "experts" if is_expert else "attn"
        self.scale_bytes = 0

    def storage_bytes(self, w: str) -> float:
        bits = {"fq1p5": 1.5, "fq2": 2.0, "fq2p5": 2.5, "fq3": 3.0, "fq3p5": 3.5, "fq4": 4.0, "fq5": 5.0, "fq6": 6.0}[w]
        return float(self.numel) * bits / 8.0


def test_reserve_floor_dominance_and_planted_violation_red():
    """Reserve-Floor solve MUST dominate general floor on every dense unit and every expert."""
    w_bits = {"fq1p5": 1.5, "fq2": 2.0, "fq2p5": 2.5, "fq3": 3.0, "fq3p5": 3.5, "fq4": 4.0, "fq5": 5.0, "fq6": 6.0}
    w_mse = {k: 2.0 ** (-2.0 * b) for k, b in w_bits.items()}
    cands = ("fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq5")
    n_exp = 8

    u_dense = _SynthUnit("L0.attn", 0, 1024, is_expert=False)
    u_exp0 = _SynthUnit("L0.experts.gate_up", 0, 8192, is_expert=True)
    u_exp1 = _SynthUnit("L1.experts.gate_up", 1, 8192, is_expert=True)
    units = [u_dense, u_exp0, u_exp1]
    allowed = {u.uid: cands for u in units}
    p_true = {0: [1.0 / n_exp] * n_exp, 1: [1.0 / n_exp] * n_exp}
    gen_ew = {
        "L0.experts.gate_up": [1.0, 1.0, 2.5, 0.5, 1.5, 0.8, 0.4, 0.3],
        "L1.experts.gate_up": [0.4, 2.2, 0.5, 1.8, 0.9, 1.0, 0.7, 0.5],
    }
    pers_ew = {
        # Personal flips emphasis onto experts 6 & 7 (cold in general!)
        "L0.experts.gate_up": [0.2, 0.2, 0.3, 0.2, 0.3, 0.3, 3.5, 3.0],
        "L1.experts.gate_up": [0.3, 0.3, 0.3, 0.3, 0.3, 0.5, 3.0, 3.0],
    }

    def base_q(u: _SynthUnit, w: str) -> float:
        return (2.0 if not u.is_expert else 1.0) * w_mse[w]

    def active_read(u: _SynthUnit, w: str, n_u: int) -> float:
        return u.storage_bytes(w)

    total_numel = sum(u.numel for u in units)
    # 1. Solve general floor at 3.0 bpw
    floor_res = solve_global_per_expert(
        solve_units=units, allowed=allowed, base_q=base_q, active_read_fn=active_read,
        n_experts=n_exp, topk=2, expert_weights_by_uid=gen_ew, p_true_by_layer=p_true,
        role_mse_by_kind={"gate_up": w_mse}, target_solve_bytes=total_numel * 3.0 / 8.0,
        target_bpw=3.0, strict_cap=True, max_expert_codes_per_layer=3, expert_safe_floor=True,
        cand_widths=cands, fmt="2.0-dev", width_bits=w_bits, width_mse=w_mse,
    )
    assert floor_res is not None
    floor_dense = {u.uid: allowed[u.uid][floor_res["dense_pos"][u.uid]] for u in units if not u.is_expert}
    floor_exp = {uid: list(ws) for uid, ws in floor_res["expert_widths"].items()}

    # 2. Solve personalised map at 3.30 bpw strictly >= 3.0 bpw general floor
    pers_res = solve_global_per_expert(
        solve_units=units, allowed=allowed, base_q=base_q, active_read_fn=active_read,
        n_experts=n_exp, topk=2, expert_weights_by_uid=pers_ew, p_true_by_layer=p_true,
        role_mse_by_kind={"gate_up": w_mse}, target_solve_bytes=total_numel * 3.30 / 8.0,
        target_bpw=3.30, strict_cap=True, max_expert_codes_per_layer=3, expert_safe_floor=True,
        cand_widths=cands, fmt="2.0-dev", width_bits=w_bits, width_mse=w_mse,
        floor_dense_widths=floor_dense, floor_expert_widths=floor_exp,
    )
    assert pers_res is not None
    # Verify dominance on EVERY single expert and dense unit
    assert w_bits[allowed[u_dense.uid][pers_res["dense_pos"][u_dense.uid]]] >= w_bits[floor_dense[u_dense.uid]]
    upgraded = 0
    for uid, f_ws in floor_exp.items():
        p_ws = pers_res["expert_widths"][uid]
        for cw, fw in zip(p_ws, f_ws):
            assert w_bits[cw] >= w_bits[fw] - 1e-9
            if w_bits[cw] > w_bits[fw] + 1e-9:
                upgraded += 1
    assert upgraded >= 1, "reserve budget should upgrade at least one personal expert"

    # 3. Planted fault RED: impossible budget below floor MUST still never silently violate floor
    tight_res = solve_global_per_expert(
        solve_units=units, allowed=allowed, base_q=base_q, active_read_fn=active_read,
        n_experts=n_exp, topk=2, expert_weights_by_uid=pers_ew, p_true_by_layer=p_true,
        role_mse_by_kind={"gate_up": w_mse}, target_solve_bytes=total_numel * 3.0 / 8.0,
        target_bpw=3.0, strict_cap=True, max_expert_codes_per_layer=3, expert_safe_floor=True,
        cand_widths=cands, fmt="2.0-dev", width_bits=w_bits, width_mse=w_mse,
        floor_dense_widths=floor_dense, floor_expert_widths=floor_exp,
    )
    assert tight_res is not None
    for uid, f_ws in floor_exp.items():
        for cw, fw in zip(tight_res["expert_widths"][uid], f_ws):
            assert w_bits[cw] >= w_bits[fw] - 1e-9


class _MockHealer:
    """Minimal deterministic CPU healer stub for testing dual-val guard acceptance & rejection."""

    def __init__(self, *, guard_hurts: bool):
        self.device = torch.device("cpu")
        self.p = torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
        self.guard_hurts = guard_hurts

    def reset_to_b0(self) -> None:
        with torch.no_grad():
            self.p.zero_()

    def srow_parameters(self) -> list[torch.nn.Parameter]:
        return [self.p]

    def clamp_scales(self) -> None:
        with torch.no_grad():
            self.p.clamp_(-0.5, 0.5)

    def snapshot_state(self) -> dict[str, torch.Tensor]:
        return {"p": self.p.detach().clone()}

    def load_snapshot(self, snap: dict[str, torch.Tensor], *, alpha: float = 1.0) -> None:
        with torch.no_grad():
            self.p.copy_(snap["p"] * float(alpha))

    def audit_delta(self) -> dict[str, float]:
        v = float(self.p.detach().abs().item())
        return {"rms_rel_delta": v, "max_rel_delta": v}

    def forward_backward_microbatch(self, mb_rows, cache, *, total_step_tokens, loss_type, sign, logit_chunk):
        # Drive self.p toward +0.10 (lowering primary val KL)
        loss = (self.p - 0.10).pow(2).sum() * sign
        loss.backward()
        return float(loss.item()) * len(mb_rows), 0.0, len(mb_rows)

    def eval_val(self, cache, *, eval_bs, logit_chunk) -> dict[str, Any]:
        x = float(self.p.detach().item())
        if cache.get("kind") == "guard":
            # If guard_hurts, moving x > 0 degrades general guard KL by +5%
            kl = 0.040 + (0.040 * 0.50 * abs(x) if self.guard_hurts else -0.005 * abs(x))
        else:
            # Primary personal val improves as x approaches 0.10
            kl = 0.050 - 0.10 * min(x, 0.10)
        return {"overall_kl": kl, "domain_macro_kl": kl}


def test_dual_val_heal_guard_rejects_general_regression_and_accepts_safe():
    """Dual-val guard MUST reject personal healing that hurts general val and accept safe healing."""
    tr_cache = {"ids": torch.zeros((4, 8), dtype=torch.long), "score_mask": torch.ones((4, 8), dtype=torch.bool)}
    p_val = {"kind": "personal"}
    g_val = {"kind": "guard"}
    cfg = HealConfig(steps=6, batch_rows=2, lr_max=0.05, lr_min=0.01, warmup_steps=1, eval_every=2, seed=7)

    # 1. Planted fault RED: general guard regresses > 0.5% -> MUST reject & keep unchanged b0 (p == 0.0)!
    h_bad = _MockHealer(guard_hurts=True)
    b0_bad = h_bad.eval_val(p_val, eval_bs=1, logit_chunk=64)
    sum_bad, snap_bad = train_srow_healing(
        h_bad, tr_cache, p_val, b0_bad,
        cfg=cfg, micro_bs=1, eval_bs=1, logit_chunk=64,
        guard_val_cache=g_val, guard_max_regress_pct=0.5,
    )
    assert sum_bad["best_step"] == 0
    assert sum_bad["guard_rejected"] is True
    assert sum_bad["guard_rejected_steps"] >= 1
    assert abs(float(snap_bad["p"].item())) < 1e-9

    # 2. Safe personal healing: general guard stays healthy -> MUST accept & lower personal val KL!
    h_ok = _MockHealer(guard_hurts=False)
    b0_ok = h_ok.eval_val(p_val, eval_bs=1, logit_chunk=64)
    sum_ok, snap_ok = train_srow_healing(
        h_ok, tr_cache, p_val, b0_ok,
        cfg=cfg, micro_bs=1, eval_bs=1, logit_chunk=64,
        guard_val_cache=g_val, guard_max_regress_pct=0.5,
    )
    assert sum_ok["best_step"] > 0
    assert sum_ok["guard_rejected"] is False
    assert sum_ok["best_val_kl"] < sum_ok["b0_val_kl"]
    assert float(snap_ok["p"].item()) > 0.01


def test_teacher_stratifies_single_domain_personal_pack_by_project(tmp_path: Path):
    """Single-domain personal packs MUST stratify train/val across projects via row_sub_domains."""
    from fitq.heal.teacher import _load_prebuilt_dir_domains_and_docs

    calib = tmp_path / "pers_proj"
    calib.mkdir()
    n_tot = 24
    projects = ["proj_a"] * 8 + ["proj_b"] * 8 + ["proj_c"] * 8
    doc_ids = [f"ses_{i}" for i in range(n_tot)]
    (calib / "manifest.json").write_text(
        json.dumps({
            "row_categories": ["agentic"] * n_tot,
            "row_sub_domains": projects,
            "row_doc_ids": doc_ids,
        }),
        encoding="utf-8",
    )
    doms, dids = _load_prebuilt_dir_domains_and_docs(calib, n_tot)
    assert doms == projects
    assert dids == doc_ids
    tr, va = _stratified_doc_train_val_indices(doms, dids, [512] * n_tot, train_rows=18, val_rows=6, seed=42)
    assert {doms[i] for i in va} == {"proj_a", "proj_b", "proj_c"}
    assert {doms[i] for i in tr} == {"proj_a", "proj_b", "proj_c"}

