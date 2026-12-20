# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Stratified calibration loading and deterministic unit seeding for FITQ 2.0 sensitivity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from fitq.budget.probe_math import (
    AutoSensitivityError,
    _resolve_sens_max_rows,
    _sens_kl_mask_tiers,
)
from fitq.convert.sources import load_valid_mask as _load_valid_mask
from fitq.text.kl_mask import (
    effective_window_thresholds as _effective_window_thresholds,
    load_or_infer_kl_mask as _load_or_infer_kl_mask,
    select_chat_window_start as _select_chat_window_start,
)
from fitq.text.schema import (
    extract_row_domains as _extract_row_domains,
    stratified_row_indices as _stratified_row_indices,
)

DEFAULT_MAX_ROWS = 32
DEFAULT_MAX_TOKENS = 1024


def _load_calib_tokens_stratified_plan(
    text_dir: Path, max_rows: int = DEFAULT_MAX_ROWS, max_tokens: int | str = DEFAULT_MAX_TOKENS,
    *, route_rows: int | None = None, model_dir: Path | str | None = None,
    tokenizer: Any = None, return_kl_mask: bool = False, return_valid_mask: bool = False,
):
    """Load stratified KL token IDs ``[B, S]`` plus strictly disjoint extra routing rows up to ``route_rows``.

    When ``kl_mask.pt`` is present (or inferred via ``tokenizer``/``model_dir``), prefers rows with sufficient
    scored tokens and shifts ``max_tokens`` windows around the first assistant span when the prefix is prompt-only.
    """
    p = Path(text_dir)
    man: dict | None = None
    if p.is_file():
        tok_path = p
    elif (p / "tokens.pt").is_file():
        tok_path = p / "tokens.pt"
        if (p / "manifest.json").is_file():
            try:
                man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                man = None
    elif (p / "manifest.json").is_file():
        man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        first = next((k for k in (man.get("files") or {}) if k != "kl_mask.pt"), None)
        if first is None or not (p / first).is_file():
            raise AutoSensitivityError(f"--text {text_dir}: manifest lists no readable token file")
        tok_path = p / first
    else:
        raise AutoSensitivityError(f"--text {text_dir}: tokens.pt or manifest.json not found")

    if p.is_dir() and (p / "manifest.json").is_file():
        from fitq.text.ingest import IngestError as _IngestError, _verify_prebuilt_calib_dir
        try:
            _verify_prebuilt_calib_dir(p)
        except _IngestError as e:
            raise AutoSensitivityError(str(e)) from None
    ids = torch.load(tok_path, map_location="cpu", weights_only=True)
    if isinstance(ids, dict):
        ids = next((ids[k] for k in ("ids", "input_ids") if ids.get(k) is not None), next(iter(ids.values()), None))
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.numel() == 0:
        raise AutoSensitivityError(f"--text {tok_path}: expected non-empty 2D int token tensor")
    ids = ids.to(torch.int64)
    n_total, full_seq = int(ids.shape[0]), int(ids.shape[1])
    n_pool = min(n_total, int(man["base_rows"])) if (isinstance(man, dict) and isinstance(man.get("base_rows"), int) and man["base_rows"] > 0) else n_total
    raw_unb = man.get("row_is_unbroken") if isinstance(man, dict) else None
    raw_sds = man.get("row_sub_domains") if isinstance(man, dict) else None

    full_valid_mask = _load_valid_mask(p if p.is_dir() else None, ids)
    if full_valid_mask is not None and bool(full_valid_mask.all().item()):
        full_valid_mask = None
    full_kl_mask, kl_mask_source = _load_or_infer_kl_mask(
        p if p.is_dir() else None, ids, model_dir=model_dir, tokenizer=tokenizer,
    )
    if full_kl_mask is not None and full_valid_mask is not None:
        full_kl_mask = (full_kl_mask & full_valid_mask).contiguous()
    from fitq.text.schema import resolve_sensitivity_max_tokens
    eff_max_tokens = resolve_sensitivity_max_tokens(
        max_tokens, model_dir, available_seq_len=full_seq, default=DEFAULT_MAX_TOKENS, error_cls=AutoSensitivityError,
    )
    seq = max(2, min(eff_max_tokens, full_seq))
    min_pref, _ = _effective_window_thresholds(seq)
    kl_ok = _sens_kl_mask_tiers(full_kl_mask, n_pool, seq, min_pref)

    all_domains = _extract_row_domains(man, n_pool)
    row_unb = [bool(x) for x in raw_unb[:n_pool]] if (isinstance(raw_unb, list) and len(raw_unb) >= n_pool) else None
    row_sds = list(raw_sds[:n_pool]) if (isinstance(raw_sds, list) and len(raw_sds) >= n_pool) else None
    eff_max_rows = _resolve_sens_max_rows(
        max_rows, seq, n_pool, valid_mask=full_valid_mask, kl_mask=full_kl_mask, domains=all_domains,
    )
    chosen = _stratified_row_indices(
        all_domains, max_rows=eff_max_rows, is_unbroken=row_unb, sub_domains=row_sds, kl_mask_ok=kl_ok,
    )
    sel_domains = [all_domains[i] for i in chosen]
    if full_kl_mask is not None and full_seq > seq:
        starts = [_select_chat_window_start(full_kl_mask[i], seq) for i in chosen]
        sel_ids = torch.stack([ids[i, st : st + seq] for i, st in zip(chosen, starts)], dim=0).contiguous()
        sel_kl_mask: torch.Tensor | None = torch.stack(
            [full_kl_mask[i, st : st + seq] for i, st in zip(chosen, starts)], dim=0
        ).contiguous()
        sel_valid_mask: torch.Tensor | None = (
            torch.stack([full_valid_mask[i, st : st + seq] for i, st in zip(chosen, starts)], dim=0).contiguous()
            if full_valid_mask is not None else None
        )
    else:
        sel_ids = ids[chosen, :seq].contiguous()
        sel_kl_mask = full_kl_mask[chosen, :seq].contiguous() if full_kl_mask is not None else None
        sel_valid_mask = full_valid_mask[chosen, :seq].contiguous() if full_valid_mask is not None else None
    if sel_valid_mask is not None and bool(sel_valid_mask.all().item()):
        sel_valid_mask = None

    extra_ids: torch.Tensor | None = None
    extra_valid_mask: torch.Tensor | None = None
    extra_domains: list[str] = []
    extra_indices: list[int] = []
    target_route = int(route_rows) if route_rows is not None else len(chosen)
    if target_route > len(chosen):
        kl_set = set(chosen)
        chosen_base_route = _stratified_row_indices(
            all_domains, max_rows=min(target_route, n_pool), is_unbroken=row_unb, sub_domains=row_sds, kl_mask_ok=kl_ok,
        )
        if chosen_base_route[: len(chosen)] != chosen:
            raise AutoSensitivityError("internal error: stratified route prefix mismatch against KL row selection")
        extra_base = [i for i in chosen_base_route if i not in kl_set]
        extra_indices.extend(extra_base)
        extra_domains.extend(all_domains[i] for i in extra_base)
        if len(chosen) + len(extra_indices) < target_route and n_total > n_pool:
            rem = target_route - (len(chosen) + len(extra_indices))
            full_domains = _extract_row_domains(man, n_total)
            tail_unb = [bool(x) for x in raw_unb[n_pool:n_total]] if (isinstance(raw_unb, list) and len(raw_unb) >= n_total) else None
            seen_all = kl_set | set(extra_indices)
            for ri in _stratified_row_indices(full_domains[n_pool:n_total], max_rows=rem, is_unbroken=tail_unb):
                abs_i = n_pool + ri
                if abs_i not in seen_all:
                    seen_all.add(abs_i)
                    extra_indices.append(abs_i)
                    extra_domains.append(full_domains[abs_i])
        if len(extra_indices) != len(set(extra_indices)) or not kl_set.isdisjoint(extra_indices):
            raise AutoSensitivityError("internal error: extra routing row indices overlap KL rows or contain duplicates")
        if extra_indices:
            extra_ids = ids[extra_indices, :seq].contiguous()
            if full_valid_mask is not None:
                evm = full_valid_mask[extra_indices, :seq].contiguous()
                extra_valid_mask = None if bool(evm.all().item()) else evm
    if return_kl_mask and return_valid_mask:
        return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices, sel_kl_mask, kl_mask_source, sel_valid_mask, extra_valid_mask
    if return_kl_mask:
        return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices, sel_kl_mask, kl_mask_source
    if return_valid_mask:
        return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices, sel_valid_mask, extra_valid_mask
    return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices


def _unit_seed(uid: str, base_seed: int) -> int:
    return int(hashlib.sha256(f"{base_seed}:{uid}".encode("utf-8")).hexdigest()[:8], 16)
