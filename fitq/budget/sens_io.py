# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Sensitivity error type and calibration mask-tier row-budget helpers."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from fitq._lazy import lazy_torch

if TYPE_CHECKING:
    import torch
else:
    torch: Any = lazy_torch()

SENS_RICH_SCORED_TOKENS = 256
SENS_ACTIVE_FRAC_THRESHOLD = 0.90
SENS_SINGLE_DOC_MAX_ROWS_CAP = 64
SENS_MIN_DOMAIN_SCORED_TOKENS = 2500


class AutoSensitivityError(ValueError):
    """Hard refusal for invalid sensitivity inputs, unmatched units, or non-finite measurements."""


def _cpu_bool_rows(mask: torch.Tensor) -> bool:
    return (type(mask) is torch.Tensor and mask.device.type == "cpu" and mask.dtype == torch.bool
            and mask.layout == torch.strided and not mask.is_nested and mask.ndim == 2
            and not mask.is_neg() and not any(getattr(mask, "names", ())))


def _row_counts(mask: torch.Tensor) -> torch.Tensor:
    if _cpu_bool_rows(mask):
        return mask.count_nonzero(dim=1)
    return mask.bool().sum(dim=1)


def _sens_kl_mask_tiers(full_kl_mask: torch.Tensor | None, n_pool: int, seq: int, min_pref: int) -> list[int] | None:
    """3-tier priority (0: >=256 scored tokens, 1: >=min_pref, 2: fallback) for sensitivity row selection."""
    if full_kl_mask is None:
        return None
    rich_pref = min(SENS_RICH_SCORED_TOKENS, max(int(min_pref), int(seq) // 4))
    pool = int(n_pool)
    if _cpu_bool_rows(full_kl_mask) and 0 < pool <= full_kl_mask.shape[0]:
        counts = _row_counts(full_kl_mask[:pool]).tolist()
    else:
        counts = (int(full_kl_mask[i].bool().sum().item()) for i in range(pool))
    return [0 if n >= rich_pref else (1 if n >= int(min_pref) else 2) for n in counts]


def _resolve_sens_max_rows(
    max_rows: int, seq: int, n_pool: int, *,
    valid_mask: torch.Tensor | None, kl_mask: torch.Tensor | None = None,
    domains: list[str] | None = None, cap: int = SENS_SINGLE_DOC_MAX_ROWS_CAP,
) -> int:
    """Scale sensitivity row budget in variable-length ``single-doc`` mode to match packed active tokens."""
    req = min(max(1, int(max_rows)), max(1, int(n_pool)))
    if valid_mask is None or int(n_pool) <= req or int(seq) <= 0:
        return req
    act = torch.clamp(_row_counts(valid_mask[: int(n_pool)]), max=int(seq)).float()
    mean_frac = float(act.mean().item()) / float(seq)
    if mean_frac >= SENS_ACTIVE_FRAC_THRESHOLD:
        return req
    eff_cap = min(int(n_pool), max(req, min(int(cap), req * 2)))
    scaled = int(math.ceil(float(req) / max(0.25, mean_frac)))
    if kl_mask is not None and domains and int(seq) >= 256:
        dom_scored: dict[str, list[int]] = {}
        km_cnts = torch.clamp(_row_counts(kl_mask[: int(n_pool)]), max=int(seq)).tolist()
        for d, c in zip(domains[: int(n_pool)], km_cnts):
            dom_scored.setdefault(d, []).append(int(c))
        n_doms = max(1, len(dom_scored))
        min_dom_mean = min(
            (sum(sorted(vs, reverse=True)[: max(1, eff_cap // n_doms)]) / float(max(1, min(len(vs), eff_cap // n_doms))))
            for vs in dom_scored.values() if vs
        )
        if min_dom_mean > 0.0:
            per_dom_need = int(math.ceil(float(SENS_MIN_DOMAIN_SCORED_TOKENS) / max(64.0, min_dom_mean)))
            scaled = max(scaled, per_dom_need * n_doms)
    return min(eff_cap, max(req, scaled))
