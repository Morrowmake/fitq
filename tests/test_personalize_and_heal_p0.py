# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU tests for P0 fixes in fitq heal teacher masking and --personalize Unified Convex continuity."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fitq.budget.fisher_sens import FisherSensitivityError
from fitq.budget.fisher_stage import load_expert_fisher_weights, load_unshrunk_expert_fisher
from fitq.budget.modes import (
    build_all_sensitivity_stages,
    compute_convex_personal_expert_weights,
    effective_personal_gamma,
)
from fitq.heal.teacher import (
    assemble_teacher_cache,
    load_train_val_tokens,
    teacher_cache_is_current,
)


def _write_sens(d: Path, *, rows: int = 64, scored_toks: int = 80000, scale: float = 1.0,
                hits: list[int] | None = None, by_dom_vals: list[float] | None = None,
                eb_vals: list[float] | None = None, blended_vals: list[float] | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    hits = hits if hits is not None else [100, 80, 60, 40]
    by_dom_vals = by_dom_vals if by_dom_vals is not None else [4.0, 2.0, 1.0, 0.5]
    eb_vals = eb_vals if eb_vals is not None else [4.0, 2.0, 1.0, 0.5]
    blended_vals = blended_vals if blended_vals is not None else [1.6, 1.1, 0.8, 0.5]
    doc = {
        "schema": "fitq-sensitivity/2",
        "method": "fisher_1bwd",
        "rows": rows,
        "domain_scored_tokens": {"code": scored_toks},
        "units": {
            "L0.exp_gu": {"fq2": 3.8 * scale, "fq3": 1.0 * scale, "fq4": 0.3 * scale},
        },
        "expert_fisher": {
            "eb_k0": 64.0,
            "gate_up": {"0": [v * scale for v in eb_vals]},
            "down": {"0": [v * scale for v in eb_vals]},
            "by_domain": {
                "gate_up": {"code": {"0": [v * scale for v in by_dom_vals]}},
                "down": {"code": {"0": [v * scale for v in by_dom_vals]}},
            },
            "hits_by_domain": {"code": {"0": hits}},
            "blended_weights": {
                "gate_up": {"0": blended_vals},
                "down": {"0": blended_vals},
            },
        },
    }
    (d / "sensitivity.json").write_text(json.dumps(doc), encoding="utf-8")
    return d


def test_heal_prebuilt_dir_applies_causal_masks_domains_and_doc_groups(tmp_path: Path) -> None:
    calib = tmp_path / "calib"
    calib.mkdir()
    n_rows, seq_len = 20, 16
    ids = torch.arange(n_rows * seq_len, dtype=torch.long).view(n_rows, seq_len)
    # Right-pad last 6 tokens; prompt-mask first 4 tokens -> only positions 3..8 predict valid assistant tokens 4..9!
    vm = torch.zeros((n_rows, seq_len), dtype=torch.bool)
    vm[:, :10] = True
    sm = torch.zeros((n_rows, seq_len), dtype=torch.bool)
    sm[:, 4:10] = True
    torch.save(ids, calib / "tokens.pt")
    torch.save(vm, calib / "valid_mask.pt")
    torch.save(sm, calib / "score_mask.pt")
    doms = ["code" if i % 2 == 0 else "chat" for i in range(n_rows)]
    doc_ids = [f"doc_{i // 2}" for i in range(n_rows)]
    (calib / "meta.json").write_text(json.dumps({"row_domains": doms, "row_doc_ids": doc_ids}), encoding="utf-8")

    tr_ids, tr_sm, tr_cats, va_ids, va_sm, va_cats = load_train_val_tokens(
        tmp_path, calib, calib, train_rows=16, val_rows=4, seq_len=seq_len,
    )
    # Must NOT be all-True; exact 6 scored next-token positions (indices 3..8) per row
    assert tr_sm.shape == (tr_ids.shape[0], seq_len - 1)
    assert va_sm.shape == (va_ids.shape[0], seq_len - 1)
    assert not bool(tr_sm.all())
    assert int(tr_sm[0].sum().item()) == 6
    assert bool(tr_sm[:, :3].any()) is False
    assert bool(tr_sm[:, 9:].any()) is False
    assert set(tr_cats) == {"code", "chat"}
    assert set(va_cats) <= {"code", "chat"}
    # Zero document leakage between train and val (identified via first token id // seq_len)
    tr_doc_set = {doc_ids[int(r[0].item()) // seq_len] for r in tr_ids}
    va_doc_set = {doc_ids[int(r[0].item()) // seq_len] for r in va_ids}
    assert tr_doc_set.isdisjoint(va_doc_set)


def test_heal_prebuilt_dir_refuses_zero_scored_tokens_and_stale_cache(tmp_path: Path) -> None:
    calib = tmp_path / "empty_calib"
    calib.mkdir()
    torch.save(torch.ones((4, 8), dtype=torch.long), calib / "tokens.pt")
    torch.save(torch.zeros((4, 8), dtype=torch.bool), calib / "score_mask.pt")
    with pytest.raises(RuntimeError, match="0 scored tokens"):
        load_train_val_tokens(tmp_path, calib, calib, train_rows=3, val_rows=1, seq_len=8)

    stale_p = tmp_path / "stale_cache.pt"
    torch.save({"meta": {"train_rows": 4}}, stale_p)
    assert teacher_cache_is_current(stale_p) is False

    tr_ids = torch.ones((2, 6), dtype=torch.long)
    va_ids = torch.ones((1, 6), dtype=torch.long)
    tr_sm = torch.ones((2, 5), dtype=torch.bool)
    va_sm = torch.ones((1, 5), dtype=torch.bool)
    cur_obj = assemble_teacher_cache(
        tmp_path, tr_ids, tr_sm, ["code", "chat"], va_ids, va_sm, ["code"],
        torch.zeros((15, 4)), {}, meta_extra={},
    )
    cur_p = tmp_path / "cur_cache.pt"
    torch.save(cur_obj, cur_p)
    assert teacher_cache_is_current(cur_p) is True


def test_personalize_gamma_zero_continuity_and_scale_invariance(tmp_path: Path) -> None:
    gen_d = _write_sens(tmp_path / "gen", hits=[100, 100, 100, 100], blended_vals=[1.9, 1.1, 0.7, 0.3])
    # Personal corpus only hits expert 0; EB-shrunk vector still gives active mean to experts 1..3!
    pers_d = _write_sens(
        tmp_path / "pers",
        hits=[500, 0, 0, 0],
        by_dom_vals=[10.0, 0.0, 0.0, 0.0],
        eb_vals=[10.0, 10.0, 10.0, 10.0],
    )
    pers_10k = _write_sens(
        tmp_path / "pers_10k",
        scale=10000.0,
        hits=[500, 0, 0, 0],
        by_dom_vals=[10.0, 0.0, 0.0, 0.0],
        eb_vals=[10.0, 10.0, 10.0, 10.0],
    )
    units = [SimpleNamespace(uid="L0.exp_gu", layer=0, is_expert=True, role="moe_gate_up")]
    g_curves = {"L0.exp_gu": {"fq3": 1.0}}
    p_curves = {"L0.exp_gu": {"fq3": 1.0}}
    p_curves_10k = {"L0.exp_gu": {"fq3": 10000.0}}

    # 1. Unshrunk loader strictly zeros unseen experts (1..3) despite EB-shrunk table
    unshrunk = load_unshrunk_expert_fisher(pers_d, 4)
    assert unshrunk is not None
    assert unshrunk["gate_up"][0][0] > 0.0
    assert unshrunk["gate_up"][0][1:] == [0.0, 0.0, 0.0]

    # 2. Exact continuity at gamma = 0.0 vs general blended baseline
    w_gen = load_expert_fisher_weights(gen_d, 4, scoring_mode="blended")["gate_up"][0]
    w_g0 = compute_convex_personal_expert_weights(
        gen_sensitivity_dir=gen_d, pers_sensitivity_dir=pers_d,
        gen_sens_curves=g_curves, pers_sens_curves=p_curves,
        units=units, n_experts=4, gamma=0.0, beta=0.25,
    )["gate_up"][0]
    assert np.allclose(w_g0, w_gen, atol=1e-12)

    # Tiny gamma stays continuous (no discontinuous estimator switch!)
    w_eps = compute_convex_personal_expert_weights(
        gen_sensitivity_dir=gen_d, pers_sensitivity_dir=pers_d,
        gen_sens_curves=g_curves, pers_sens_curves=p_curves,
        units=units, n_experts=4, gamma=1e-5, beta=0.25,
    )["gate_up"][0]
    assert np.allclose(w_eps, w_gen, atol=1e-3)

    # 3. Exact global rescaling invariance (10,000x personal table -> identical weights)
    w_85 = compute_convex_personal_expert_weights(
        gen_sensitivity_dir=gen_d, pers_sensitivity_dir=pers_d,
        gen_sens_curves=g_curves, pers_sens_curves=p_curves,
        units=units, n_experts=4, gamma=0.85, beta=0.25,
    )["gate_up"][0]
    w_85_10k = compute_convex_personal_expert_weights(
        gen_sensitivity_dir=gen_d, pers_sensitivity_dir=pers_10k,
        gen_sens_curves=g_curves, pers_sens_curves=p_curves_10k,
        units=units, n_experts=4, gamma=0.85, beta=0.25,
    )["gate_up"][0]
    assert np.allclose(w_85, w_85_10k, atol=1e-12)
    # Cold experts 1..3 retain strictly positive general ranking (1 > 2 > 3)
    assert w_85[0] > w_85[1] > w_85[2] > w_85[3] > 0.0
    # Must NOT collapse cold experts to near-zero (prevents fq1p5 cliff) and must NOT apply 1/beta power blowup
    assert min(w_85) >= 0.50


def test_personalize_no_fourth_power_blowup_or_cold_cliff(tmp_path: Path) -> None:
    # General weights spanning 4x; personal hits expert 0 heavily, expert 3 lightly (EB shrunk)
    gen_d = _write_sens(tmp_path / "gen2", hits=[100, 100, 100, 100], blended_vals=[2.0, 1.0, 0.5, 0.5])
    pers_d = _write_sens(
        tmp_path / "pers2",
        hits=[400, 50, 20, 1],
        by_dom_vals=[100.0, 5.0, 1.0, 0.01],
        eb_vals=[100.0, 10.0, 4.0, 1.0],
    )
    units = [SimpleNamespace(uid="L0.exp_gu", layer=0, is_expert=True, role="moe_gate_up")]
    g_curves = {"L0.exp_gu": {"fq3": 1.0}}
    p_curves = {"L0.exp_gu": {"fq3": 1.0}}
    w = compute_convex_personal_expert_weights(
        gen_sensitivity_dir=gen_d, pers_sensitivity_dir=pers_d,
        gen_sens_curves=g_curves, pers_sens_curves=p_curves,
        units=units, n_experts=4, gamma=0.85, beta=0.25,
    )["gate_up"][0]
    # Expert 0 gets boosted, but cold expert 3 stays well above 0.45x mean (no fq1p5 starvation cliff)
    assert w[0] > w[1] > w[2] > w[3] > 0.45
    assert max(w) / min(w) < 4.5


def test_small_sample_shrinkage_and_legacy_bypass_refusal(tmp_path: Path) -> None:
    full_d = _write_sens(tmp_path / "full", rows=116, scored_toks=120000)
    tiny_d = _write_sens(tmp_path / "tiny", rows=4, scored_toks=4000)
    zero_d = _write_sens(tmp_path / "zero", rows=4, scored_toks=0)

    g_full, m_full = effective_personal_gamma(0.85, full_d)
    assert g_full == pytest.approx(0.85) and m_full["reliability"] == 1.0

    g_tiny, m_tiny = effective_personal_gamma(0.85, tiny_d)
    assert 0.0 < g_tiny < 0.45 and m_tiny["reliability"] < 0.55

    with pytest.raises(FisherSensitivityError, match="0 scored tokens"):
        effective_personal_gamma(0.85, zero_d)

    # Legacy silent bypass (personal_data with no general sensitivity stage and no --sensitivity) MUST refuse!
    with pytest.raises(ValueError, match="requires a general sensitivity baseline"):
        build_all_sensitivity_stages(
            personal_data=str(tmp_path / "p.jsonl"), personal_is_prebuilt=False,
            uses_looped_hybrid=False, uses_fisher_sens=False, uses_smart_moe=False,
            runs_auto_sensitivity=False, model_dir=tmp_path, effective_text_dir=tmp_path,
            work_dir=tmp_path, effective_width_map=None, stage_device="cpu", gpus="0",
            quality="standard", opts={"sensitivity": None}, offload_argv=[], eff_seq_len=2048,
            eff_calib_rows=64, eff_base_rows=64, pack_mode="single-doc", no_stitch=False,
            trust_remote_code=False, eff_probe_pair="fq3_eq", seed_explicit=False, seed_val=0,
            max_host_ram_bytes=None, starts=1, sens_max_tokens_arg="2048", stream_wave_size="1",
            clean_shard="off", per_expert_opt=None, eff_allow_lowbit=True, fitq_fmt="2.0-dev",
        )
