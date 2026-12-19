# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Proportional group interleaving and sub-language stratification helpers for text ingest."""
from __future__ import annotations

import random
from typing import Any


def proportional_interleave_groups(
    groups: dict[str, list[Any]],
    keys: list[str],
    weights: dict[str, float] | None = None,
) -> list[Any]:
    """Interleave items across ``keys`` proportionally to ``weights`` (default: group lengths).

    For equal weights/lengths this reduces to exact 1-for-1 round-robin in ``keys`` order.
    For unequal weights it uses largest-deficit scheduling so any prefix preserves exact pool
    proportions instead of flattening rare minority tags to equal 1:1 shares.
    """
    active = [k for k in keys if groups.get(k)]
    if not active:
        return []
    pos = {k: 0 for k in active}
    rem = {k: len(groups[k]) for k in active}
    raw_w = {
        k: max(1e-12, float(weights[k]) if (weights is not None and k in weights) else float(rem[k]))
        for k in active
    }
    w_sum = sum(raw_w.values())
    norm_w = {k: raw_w[k] / w_sum for k in active}
    total = sum(rem.values())
    out: list[Any] = []
    emitted = {k: 0 for k in active}
    for step in range(1, total + 1):
        best_k: str | None = None
        best_def = -1e30
        for k in active:
            if pos[k] >= rem[k]:
                continue
            deficit = step * norm_w[k] - emitted[k]
            if deficit > best_def + 1e-12:
                best_def = deficit
                best_k = k
        if best_k is None:
            break
        out.append(groups[best_k][pos[best_k]])
        pos[best_k] += 1
        emitted[best_k] += 1
    return out


def stratified_doc_order(
    n: int,
    sub_langs: list[str | None] | None,
    rng: random.Random,
) -> tuple[list[int], list[str] | None]:
    """Return ``(doc_order, active_group_keys_or_None)``.

    When ``sub_langs`` provides at least 2 distinct non-empty groups, shuffles deterministically
    within each ``sub_lang`` group and interleaves indices proportionally to each group's pool
    share (reducing to exact 1:1 round-robin when groups are equal-sized, while preserving
    intentional non-uniform language proportions such as CJK-primary pools). When ``sub_langs``
    is absent or has < 2 groups, falls back to a single uniform ``rng.shuffle``.
    """
    if sub_langs is None or len(sub_langs) != n:
        order = list(range(n))
        rng.shuffle(order)
        return order, None
    non_empty = {s for s in sub_langs if isinstance(s, str) and s}
    if len(non_empty) < 2:
        order = list(range(n))
        rng.shuffle(order)
        return order, None

    groups: dict[str, list[int]] = {}
    for idx, sl in enumerate(sub_langs):
        key = sl if (isinstance(sl, str) and sl) else ""
        groups.setdefault(key, []).append(idx)
    keys = sorted(groups.keys())
    for k in keys:
        rng.shuffle(groups[k])
    rng.shuffle(keys)

    order = proportional_interleave_groups(groups, keys)
    return order, keys


def parse_domain_weights_impl(
    raw: str | dict[str, float] | None,
    *,
    error_cls: type[Exception] = ValueError,
) -> dict[str, float] | None:
    """Parse ``code=0.6,chat=0.4`` into normalized positive weights."""
    import math

    if raw is None:
        return None
    if isinstance(raw, dict):
        items = {}
        for k, v in raw.items():
            ks = str(k).strip()
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise error_cls(f"--domain-weights {k!r}={v!r}: weight must be a number") from None
            if not ks or not math.isfinite(fv) or fv <= 0.0:
                raise error_cls(f"--domain-weights {k!r}={v!r}: weight must be finite and > 0")
            items[ks] = fv
    else:
        s = str(raw).strip()
        if not s:
            return None
        items = {}
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise error_cls(f"--domain-weights {part!r}: expected category=weight (e.g. code=0.6,chat=0.4)")
            k, v = part.split("=", 1)
            k = k.strip()
            try:
                fv = float(v.strip())
            except ValueError:
                raise error_cls(f"--domain-weights {part!r}: weight must be a number") from None
            if not k or not math.isfinite(fv) or fv <= 0.0:
                raise error_cls(f"--domain-weights {part!r}: weight must be finite and > 0")
            items[k] = fv
    if not items:
        return None
    tot = sum(items.values())
    return {k: v / tot for k, v in sorted(items.items())}


def parse_text_specs_impl(
    specs: str | list[str] | tuple[str, ...],
    *,
    error_cls: type[Exception] = ValueError,
) -> list[tuple[str | None, str]]:
    """Parse ``--text`` specs into ``[(category_or_None, source_str), ...]``."""
    from pathlib import Path

    raw_list = [specs] if isinstance(specs, (str, Path)) else list(specs)
    out: list[tuple[str | None, str]] = []
    for item in raw_list:
        s = str(item).strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")] if ("," in s and ("=" in s or not Path(s).exists())) else [s]
        for p in parts:
            if not p:
                continue
            if "=" in p and not Path(p).exists():
                cat, src = p.split("=", 1)
                cat, src = cat.strip(), src.strip()
                if not cat or not src:
                    raise error_cls(f"invalid category=path text spec: {p!r}")
                out.append((cat, src))
            else:
                out.append((None, p))
    if not out:
        raise error_cls("no calibration text sources provided")
    return out

