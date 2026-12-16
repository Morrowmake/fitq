# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for v1.0.4 sensitivity guardrails and own-model calibration upgrades."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.budget import auto_sensitivity, automap, probe_math
from fitq.budget.rules import WIDTH_BITS
from fitq.convert.sources import _mask_sha256
from fitq.text import self_calib as sc


# ---------------------------------------------------------------------------------------------------- Part A.1
def test_scored_token_weighted_domain_kl_kills_short_row_spike():
    """A 68-token row with a 5.7x KL spike must carry 68/3068 weight, not 1/5 unweighted."""
    # 1 tiny 68-token row with 5.7x spike (0.285) + 4 long 750-token rows at normal KL (0.050)
    row_kls = [0.285, 0.050, 0.050, 0.050, 0.050]
    row_weights = [68, 750, 750, 750, 750]
    r_idxs = [0, 1, 2, 3, 4]

    # Old unweighted behavior blows up by +94% (0.097 vs 0.050)
    unweighted = sum(row_kls[r] for r in r_idxs) / float(len(r_idxs))
    assert unweighted == pytest.approx(0.097, rel=1e-6)
    assert unweighted > 0.090

    # New scored-token-weighted aggregation keeps the domain KL near true token mean (0.0552)
    weighted = probe_math._weighted_domain_mean(row_kls, r_idxs, row_weights)
    expected = (0.285 * 68 + 0.050 * 3000) / 3068.0
    assert weighted == pytest.approx(expected, rel=1e-9)
    assert weighted < 0.056

    # On equal-length rows (packed mode without mask), weighted == exact standard unweighted mean
    eq_weights = [1024, 1024, 1024, 1024, 1024]
    assert probe_math._weighted_domain_mean(row_kls, r_idxs, eq_weights) == pytest.approx(unweighted, abs=1e-12)

    # _row_scored_token_counts follows exact causal t+1 alignment & valid_mask intersection
    km = torch.zeros((3, 16), dtype=torch.bool)
    vm = torch.zeros((3, 16), dtype=torch.bool)
    vm[0, :10] = True
    km[0, 3:12] = True  # positions 3..9 are both kl_mask and valid_mask -> 7 causal targets (t=2..8)
    vm[1, :16] = True
    km[1, 0] = True  # only pos 0 is True -> 0 causal targets in [1:] (no silent prompt fallback!)
    vm[2, :8] = True
    # km[2] all False -> 0 causal targets (no silent prompt fallback!)
    cnts = probe_math._row_scored_token_counts(3, 16, kl_mask=km, valid_mask=vm)
    assert cnts == [7, 0, 0]
    assert probe_math._row_scored_token_counts(3, 16, kl_mask=None, valid_mask=None) == [16, 16, 16]


# ---------------------------------------------------------------------------------------------------- Part A.2
def test_single_doc_active_token_scaling_and_rich_row_preference(tmp_path: Path):
    """single-doc mode scales sensitivity rows up (cap 64) when active fraction < 0.90 and prefers >=256 scored-token rows."""
    doms = ["agentic", "chat", "code", "long_context", "multilingual", "stem", "structured"]
    n_per_dom = 20
    N = len(doms) * n_per_dom
    S = 1024
    ids = torch.randint(10, 1000, (N, S), dtype=torch.int64)
    vm = torch.zeros((N, S), dtype=torch.bool)
    km = torch.zeros((N, S), dtype=torch.bool)
    row_cats: list[str] = []
    for di, d in enumerate(doms):
        for j in range(n_per_dom):
            r = di * n_per_dom + j
            row_cats.append(d)
            if j < 5:
                # Short 120-token doc with only 68 scored tokens (put FIRST to prove tiering beats file order!)
                vm[r, :120] = True
                km[r, 52:120] = True
            elif j < 10:
                # Medium 300-token doc with 160 scored tokens
                vm[r, :300] = True
                km[r, 140:300] = True
            else:
                # Rich 920-token doc with 600 scored tokens
                vm[r, :920] = True
                km[r, 320:920] = True
    # Mean active fraction = (5*120 + 5*300 + 10*920) / (20*1024) = 11300 / 20480 = 0.5518 < 0.90!

    sdoc_dir = tmp_path / "sdoc_calib"
    sdoc_dir.mkdir()
    torch.save(ids, sdoc_dir / "tokens.pt")
    torch.save(vm, sdoc_dir / "valid_mask.pt")
    torch.save(km, sdoc_dir / "kl_mask.pt")
    (sdoc_dir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "pack_mode": "single-doc",
        "rows": N,
        "base_rows": N,
        "seq_len": S,
        "row_categories": row_cats,
        "files": {
            "tokens.pt": {"rows": N, "seq_len": S},
            "valid_mask.pt": {"rows": N, "seq_len": S, "mask_sha256": _mask_sha256(vm)},
            "kl_mask.pt": {"rows": N, "seq_len": S, "mask_sha256": _mask_sha256(km)},
        },
    }), encoding="utf-8")

    sel_ids, sel_doms, chosen, _ex, _ed, _ei, sel_km, _src, sel_vm, _evm = auto_sensitivity._load_calib_tokens_stratified_plan(
        sdoc_dir, max_rows=32, max_tokens=1024, route_rows=120, return_kl_mask=True, return_valid_mask=True,
    )
    # Scaled up from 32 to ~58 rows (<= 64 cap) to match 32*1024 active tokens
    assert 48 <= len(chosen) <= 64, f"expected active-token-matched row scaling in [48, 64], got {len(chosen)}"
    assert sel_ids.shape == (len(chosen), 1024)
    assert sel_vm is not None and sel_km is not None

    # Every chosen row must come from the >=256 scored-token rich tier (j >= 10), never the 68-token stubs!
    for r in chosen:
        assert (r % n_per_dom) >= 10, f"expected rich >=256-token row, picked stub row {r} (local {r % n_per_dom})"
    # Every domain achieves >= 2,500 scored tokens
    for d in doms:
        d_toks = sum(int(sel_km[i].sum().item()) for i, dm in enumerate(sel_doms) if dm == d)
        assert d_toks >= 2500, f"domain {d} scored tokens {d_toks} < 2500"

    # Packed mode (no valid_mask.pt) MUST stay at exact 32 rows (no surprise scaling)
    pack_dir = tmp_path / "pack_calib"
    pack_dir.mkdir()
    torch.save(ids, pack_dir / "tokens.pt")
    torch.save(km, pack_dir / "kl_mask.pt")
    (pack_dir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "pack_mode": "pack",
        "rows": N,
        "base_rows": N,
        "seq_len": S,
        "row_categories": row_cats,
        "files": {
            "tokens.pt": {"rows": N, "seq_len": S},
            "kl_mask.pt": {"rows": N, "seq_len": S, "mask_sha256": _mask_sha256(km)},
        },
    }), encoding="utf-8")
    _pids, _pdoms, p_chosen, *_ = auto_sensitivity._load_calib_tokens_stratified_plan(
        pack_dir, max_rows=32, max_tokens=1024, return_kl_mask=True, return_valid_mask=True,
    )
    assert len(p_chosen) == 32
    assert all((r % n_per_dom) >= 10 for r in p_chosen)


# ---------------------------------------------------------------------------------------------------- Part A.3
def test_routed_energy_32813x_outlier_winsorized():
    """A 32,813x single-domain routed_energy outlier must not collapse L2 voting or hijack per-expert bit budget."""
    E = 256
    doms = ["agentic", "chat", "code", "long_context", "multilingual", "stem", "structured"]
    rc = {d: {39: [100.0] * E} for d in doms}
    re_down: dict[str, dict[int, list[float]]] = {}
    for d in doms:
        vec = [1.0 * 100.0] * E
        vec[68] = 15.0 * 100.0  # genuine multi-domain super-expert (15x median across all 7 domains)
        if d == "long_context":
            vec[200] = 32813.0 * 100.0  # catastrophic single-domain outlier (32,813x median!)
        re_down[d] = {39: vec}
    re = {"down": re_down, "counts": rc}

    # Verify old unclipped behavior would crush non-outlier experts in long_context to ~0
    raw_lc = np.asarray(re_down["long_context"][39], dtype=float)
    cnt_lc = np.asarray(rc["long_context"][39], dtype=float)
    med_lc = float(np.median(raw_lc / cnt_lc))
    old_sm = (raw_lc + 16.0 * med_lc) / (cnt_lc + 16.0)
    old_l2 = old_sm / float(np.linalg.norm(old_sm))
    assert old_l2[200] > 0.9999 and old_l2[68] < 0.001  # old unclipped completely erased E68's long_context vote!

    # Winsorized within-domain _compute_per_expert_joint_usage_energy caps raw hit at 20x nonzero median
    e_hit = automap._compute_per_expert_joint_usage_energy(39, "down", E, rc, re, beta=1.0)
    assert e_hit is not None and len(e_hit) == E
    assert float(np.mean(e_hit)) == pytest.approx(1.0, rel=1e-6)
    # Outlier E200 is bounded (<= 20x normal experts, not 32,813x!) and stays close to genuine super-expert E68
    med_ehit = float(np.median(e_hit))
    assert e_hit[200] / med_ehit <= 21.0, f"outlier E200 still unbounded: {e_hit[200] / med_ehit:.1f}x median"
    assert e_hit[200] / e_hit[68] <= 2.5, f"outlier E200 overwhelmed real super-expert E68: {e_hit[200] / e_hit[68]:.2f}x"

    # End-to-end per-expert allocation: E68 still protected and E200 cannot hijack t6 while crushing others
    u = automap.AllocUnit("L39.mlp.experts.down", 39, "experts", ("model.layers.39.mlp.experts.down_proj",), E * 64, E * 8, 1.0, is_expert=True)
    opt = automap._evaluate_per_expert_option(u, "3", E, 8, rc, routed_energy=re, allow_lowbit=True)
    assert opt is not None
    ws = opt["widths"]
    assert WIDTH_BITS[ws[68]] >= 3.5, f"real super-expert E68 lost protection: {ws[68]}"
    assert WIDTH_BITS[ws[200]] <= 4.0, f"single-domain outlier E200 hijacked high width: {ws[200]}"

    # Zero-median edge case: >50% zeros must still cap outlier using nonzero median
    re_zero = {
        "down": {"d0": {0: [0.0] * 12 + [10.0, 10.0, 10.0, 328130.0]}},
        "counts": {"d0": {0: [10.0] * 16}},
    }
    eh_z = automap._compute_per_expert_joint_usage_energy(0, "down", 16, re_zero["counts"], re_zero, beta=1.0)
    assert eh_z is not None and all(np.isfinite(eh_z))
    assert eh_z[15] / max(eh_z[12], 1e-12) <= 21.0


# ---------------------------------------------------------------------------------------------------- Part B
def test_self_calib_v104_anchor_gap_filling_and_thinking_policy():
    """v1.0.4 self-calib: 35% external anchor backfills missing sub-domains; thinking disabled on multilingual & trimmed on chat_general."""
    assert sc.DEFAULT_EXTERNAL_ANCHOR == pytest.approx(0.35)
    assert sc.DEFAULT_TURNS == 1

    seeds = sc.load_prompt_seeds()
    selected = sc.select_balanced_prompts(seeds, 600, seed=0)
    assert len(selected) == 600

    # 1. Thinking mode policy: 0% thinking on multilingual, <=15% on chat_general, ~50/50 on stem/code/agentic/structured
    mix = sc.parse_thinking_mix(sc.DEFAULT_THINKING_MIX)
    scheduled = sc.assign_thinking_modes(selected, mix, use_toggle=True, seed=0)
    ml_modes = [m for p, m in scheduled if p["category"] == "multilingual"]
    assert len(ml_modes) > 0
    assert all(m == "off" for m in ml_modes), f"multilingual must be 100% off, got {Counter(ml_modes)}"

    cg_modes = [m for p, m in scheduled if p.get("sub_domain") == "chat_general"]
    assert len(cg_modes) > 0
    cg_think_frac = sum(1 for m in cg_modes if m != "off") / float(len(cg_modes))
    assert cg_think_frac <= 0.15 + 1e-9, f"chat_general thinking share {cg_think_frac:.3f} > 0.15"

    for dom in ("stem", "code", "agentic", "structured"):
        d_modes = Counter(m for p, m in scheduled if p["category"] == dom)
        assert abs(d_modes["low"] - d_modes["off"]) <= 1, f"{dom} lost 50/50 thinking balance: {d_modes}"

    # 2. Sub-domain gap-filling in sample_external_anchor(600, 0.35, onpolicy_records=...)
    anchors = sc.sample_external_anchor(
        len(selected), sc.DEFAULT_EXTERNAL_ANCHOR, seed=0, onpolicy_records=selected,
    )
    assert len(anchors) == int(round(600 * 0.35 / 0.65))  # 323
    assert all(r.get("source") == "external_anchor" for r in anchors)
    # Zero foreign <think> traces injected
    assert not any(sc._has_reasoning_trace(r["messages"]) for r in anchors if isinstance(r.get("messages"), list))

    anc_sd = Counter((r.get("category"), r.get("sub_domain")) for r in anchors)
    assert anc_sd[("multilingual", "multilingual_prose")] >= 40, f"multilingual_prose underfilled: {anc_sd}"
    assert anc_sd[("long_context", "long_agentic_swe")] >= 20, f"long_agentic_swe underfilled: {anc_sd}"
    assert anc_sd[("chat", "chat_general")] >= 5, f"chat_general anchors missing: {anc_sd}"
    assert anc_sd[("chat", "constraints")] >= 10, f"constraints anchors missing: {anc_sd}"

    # Multilingual prose reaches ~35%+ of rows and >=45% of combined multilingual characters
    combined = selected + anchors
    ml_all = [r for r in combined if r.get("category") == "multilingual"]
    ml_prose = [r for r in ml_all if r.get("sub_domain") == "multilingual_prose"]
    assert len(ml_prose) / float(len(ml_all)) >= 0.34
    # Without onpolicy_records (standalone call), all 4 gap sub-domains still get > 0 anchor records!
    standalone = sc.sample_external_anchor(600, sc.DEFAULT_EXTERNAL_ANCHOR, seed=0)
    st_sd = Counter((r.get("category"), r.get("sub_domain")) for r in standalone)
    for pair in (
        ("multilingual", "multilingual_prose"),
        ("long_context", "long_agentic_swe"),
        ("chat", "chat_general"),
        ("chat", "constraints"),
    ):
        assert st_sd[pair] > 0, f"standalone anchor missed {pair}: {st_sd}"
