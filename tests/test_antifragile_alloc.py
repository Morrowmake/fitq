"""Unit & invariant tests locking FITQ 2.0 anti-fragile allocation defaults (Equal-Domain + Neighbouring-Width Cap)."""
from __future__ import annotations

import math

from fitq.budget.automap import _PEREXPERT_CAND_WIDTHS_20, WIDTH_BITS_20
from fitq.budget.modes import resolve_alloc_mode, resolve_automap_mode_state
from fitq.text.schema import (
    CANONICAL_V5_DOMAINS,
    DEFAULT_V5_CALIB_DOMAIN_WEIGHTS,
    DEFAULT_V5_EVAL_DOMAIN_WEIGHTS,
)


def test_v5_calib_domain_weights_are_equal_domain() -> None:
    """Default v5 calibration weights must be exact uniform 1/D with zero hardcoded tilt."""
    expected = 1.0 / float(len(CANONICAL_V5_DOMAINS))
    assert set(DEFAULT_V5_CALIB_DOMAIN_WEIGHTS) == set(CANONICAL_V5_DOMAINS)
    assert DEFAULT_V5_CALIB_DOMAIN_WEIGHTS == DEFAULT_V5_EVAL_DOMAIN_WEIGHTS
    for dom, w in DEFAULT_V5_CALIB_DOMAIN_WEIGHTS.items():
        assert math.isclose(w, expected, rel_tol=0.0, abs_tol=1e-12), f"{dom}: {w} != {expected}"
    assert math.isclose(sum(DEFAULT_V5_CALIB_DOMAIN_WEIGHTS.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)


def test_neighboring_width_cap_defaults_on_fitq2_moe() -> None:
    """FITQ 2.0 MoE enables neighbouring-width cap (expert_safe_floor) by default for K=2,3 and disables for K=0,1 & 1.0."""
    # General default (no --max-expert-codes) -> enabled
    r_def = resolve_alloc_mode(None, fitq_fmt="2.0-dev")
    assert r_def["expert_safe_floor"] is True
    assert r_def["expert_fisher_scoring"] == "blended"

    # --personalize default -> K=3 + enabled
    r_pers = resolve_alloc_mode("/tmp/pers.jsonl", fitq_fmt="2.0-dev")
    assert r_pers["max_expert_codes_per_layer"] == 3
    assert r_pers["expert_safe_floor"] is True
    assert r_pers["expert_fisher_scoring"] == "convex"

    # Explicit overrides: K=2,3 enabled; K=0,1 disabled
    for mec, want_sf in ((0, False), (1, False), (2, True), (3, True)):
        r = resolve_alloc_mode(None, fitq_fmt="2.0-dev", max_expert_codes_per_layer=mec)
        assert r["expert_safe_floor"] is want_sf

    # Frozen FITQ 1.0 stays untouched (expert_safe_floor=False)
    r_10 = resolve_alloc_mode(None, fitq_fmt="1.0")
    assert r_10["expert_safe_floor"] is False

    # resolve_automap_mode_state defaults None -> True on FITQ 2.0 MoE, False on Dense
    mec_m, sf_m, sc_m = resolve_automap_mode_state(is_20=True, is_moe=True, max_expert_codes_per_layer=None)
    assert (mec_m, sf_m, sc_m) == (3, True, "blended")
    mec_d, sf_d, _ = resolve_automap_mode_state(is_20=True, is_moe=False, max_expert_codes_per_layer=None)
    assert mec_d is None and sf_d is False
    # Explicit expert_safe_floor=False still overrides
    _, sf_off, _ = resolve_automap_mode_state(
        is_20=True, is_moe=True, max_expert_codes_per_layer=3, expert_safe_floor=False,
    )
    assert sf_off is False


def test_neighboring_3_step_window_prevents_v16_q3_cross_family_mixing() -> None:
    """Every 3-step contiguous window on the FITQ 2.0 per-expert ladder makes V16 + Q3 mixing impossible."""
    cands = list(_PEREXPERT_CAND_WIDTHS_20)
    assert len(cands) >= 3
    for i in range(len(cands) - 2):
        win = cands[i : i + 3]
        bits = [float(WIDTH_BITS_20[c]) for c in win]
        has_v16 = any(b <= 1.0 + 1e-9 for b in bits)
        has_q3 = any(b >= 4.0 - 1e-9 for b in bits)
        assert not (has_v16 and has_q3), f"window {win} mixes V16 and Q3 families"


def test_eval_domain_geometric_mean_and_core_split() -> None:
    """_summarize_domain_macro computes exact scale-invariant geometric mean KL across domains."""
    from fitq.eval import _summarize_domain_macro

    dom_map = {
        "code": {"kl_mean": 0.02, "kl_macro_mean": 0.02, "top1_match": 0.95},
        "chat": {"kl_mean": 0.08, "kl_macro_mean": 0.08, "top1_match": 0.90},
    }
    res = _summarize_domain_macro(dom_map)
    assert math.isclose(res["kl_mean"], 0.05, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(res["kl_geom_mean"], 0.04, rel_tol=0.0, abs_tol=1e-12)

