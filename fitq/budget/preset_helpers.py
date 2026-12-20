# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Role-width shorthand parsing and pinned-role helpers for FITQ 2.0 allocation."""
from __future__ import annotations

import re
from typing import Any

from fitq.budget import rules

CORE_ROLES: tuple[str, ...] = ("attn", "linear_attn", "shared", "mlp")

# Split comma-separated ROLE=W1,W2 pairs ONLY before a new `<role>=` token so multi-width sets
# like `experts=fq3,fq4,attn=fq6,8` parse without ambiguity.
_ROLE_PAIR_SPLIT_RE = re.compile(r",(?=\s*[^,=]+=)")


def split_role_width_specs(
    specs: list[str] | tuple[str, ...] | dict[str, tuple[str, ...] | list[str]] | None,
) -> list[tuple[str, list[str]]]:
    """Parse raw ``--role-widths`` list or dict into ``[(role_lower, [width_tok, ...]), ...]``."""
    if not specs:
        return []
    raw_items: list[tuple[str, list[str]]] = []
    if isinstance(specs, dict):
        for k, v in specs.items():
            role = str(k).strip().lower()
            toks = (
                [str(t).strip() for t in v if str(t).strip()]
                if isinstance(v, (list, tuple, set))
                else [t.strip() for t in str(v).split(",") if t.strip()]
            )
            raw_items.append((role, toks))
        return raw_items

    for spec in specs:
        s = str(spec).strip()
        if not s:
            continue
        for part in _ROLE_PAIR_SPLIT_RE.split(s):
            p = part.strip()
            if "=" not in p:
                raise ValueError(
                    f"--role-widths {spec!r}: expected ROLE=W1,W2,... (e.g. core=6,experts=4 or experts=fq3,fq4)"
                )
            role_s, widths_s = p.split("=", 1)
            raw_items.append((role_s.strip().lower(), [t.strip() for t in widths_s.split(",") if t.strip()]))
    return raw_items


def parse_role_widths_with_core(
    specs: list[str] | tuple[str, ...] | dict[str, tuple[str, ...] | list[str]] | None,
    *,
    width_alias: dict[str, str],
    width_order: tuple[str, ...],
    head_allowed: tuple[str, ...],
    fmt_label: str = "2.0",
) -> dict[str, tuple[str, ...]]:
    """Parse ``--role-widths`` supporting comma-separated pairs and ``core=`` shorthand.

    ``core`` expands to ``("attn", "linear_attn", "shared", "mlp")``; any explicit role
    (e.g. ``mlp=4``, ``attn=fq6``) overrides ``core`` regardless of ordering.
    """
    raw_items = split_role_width_specs(specs)
    if not raw_items:
        return {}

    core_widths: tuple[str, ...] | None = None
    explicit_out: dict[str, tuple[str, ...]] = {}
    valid_roles = (*rules.CONSTRAINABLE_ROLES, "core")
    for role, toks in raw_items:
        if role in rules.PLAIN8_PINNED_ROLES or role in rules.EXACT_PINNED_ROLES:
            raise ValueError(f"--role-widths: role {role!r} is pinned by contract and cannot be overridden")
        if role not in valid_roles:
            raise ValueError(
                f"--role-widths: unknown role {role!r}; expected one of {', '.join(valid_roles)}"
            )
        if not toks:
            raise ValueError(f"--role-widths: role {role!r} must specify at least one width")
        parsed_set: set[str] = set()
        for tok in toks:
            canon = width_alias.get(tok.lower())
            if canon is None:
                raise ValueError(
                    f"--role-widths: unknown width {tok!r} for role {role!r} in FITQ {fmt_label}; "
                    f"expected values from {', '.join(width_order)}"
                )
            if role == "lm_head" and canon not in head_allowed:
                raise ValueError(
                    f"--role-widths: lm_head only supports widths in {head_allowed}, got {tok!r}"
                )
            parsed_set.add(canon)
        ordered = tuple(w for w in width_order if w in parsed_set)
        if role == "core":
            core_widths = ordered
        else:
            explicit_out[role] = ordered

    out: dict[str, tuple[str, ...]] = {}
    if core_widths is not None:
        for r in CORE_ROLES:
            out[r] = core_widths
    out.update(explicit_out)
    return out


def is_all_model_roles_pinned(
    info: dict[str, Any],
    role_widths: dict[str, tuple[str, ...] | list[str]] | None,
) -> bool:
    """True when every non-pinned trunk role present in ``info['units']`` (and optional ``lm_head``) is pinned to 1 width."""
    if not role_widths:
        return False
    trunk_roles = {
        str(u.role)
        for u in (info.get("units") or ())
        if str(u.role) not in rules.PLAIN8_PINNED_ROLES
    }
    if not trunk_roles:
        return False
    for r in trunk_roles:
        ws = role_widths.get(r)
        if not ws or len(ws) != 1:
            return False
    if "lm_head" in role_widths and len(role_widths["lm_head"]) != 1:
        return False
    return True


def implied_pinned_bpw(
    info: dict[str, Any],
    role_widths: dict[str, tuple[str, ...] | list[str]],
    *,
    width_bits: dict[str, float],
) -> float:
    """Compute the exact trunk average bits/weight implied when every model role is pinned to 1 width."""
    units = info.get("units") or ()
    mapped_params = int(info.get("mapped_params") or 0)
    if mapped_params <= 0:
        return 4.0
    weighted_bits = 0.0
    for u in units:
        if u.role in rules.PLAIN8_PINNED_ROLES:
            w = "8"
        else:
            w = str(role_widths[u.role][0])
        weighted_bits += float(u.numel) * float(width_bits[w])
    return round(weighted_bits / float(mapped_params), 6)


def price_lm_head_from_trunk(
    *,
    lm_head_unit,
    head_allowed: tuple[str, ...],
    solve_units,
    allowed: dict[str, tuple[str, ...]],
    pos: dict[str, int],
    raw_q,
    base_q,
    global_pe_res: dict | None,
    speed_weight: float = 0.0,
) -> tuple[str, float]:
    """Price ``lm_head`` consistently under ``--bpw`` using the trunk's marginal KL-per-byte cutoff."""
    import statistics

    if not head_allowed:
        return "8", 0.0
    if len(head_allowed) == 1:
        return head_allowed[0], 0.0

    lam_trunk: float
    if global_pe_res is not None and "lagrange_lambda" in global_pe_res:
        lam_star = max(0.0, float(global_pe_res.get("lagrange_lambda", 0.0)))
        s_q = max(1e-18, float(global_pe_res.get("s_q", 1.0)))
        lam_trunk = lam_star * s_q / max(1e-12, 1.0 - float(speed_weight))
    else:
        taken_slopes: list[float] = []
        skipped_slopes: list[float] = []
        for u in solve_units:
            al = allowed.get(u.uid) or ()
            if len(al) < 2 or u.uid not in pos:
                continue
            j = int(pos[u.uid])
            if j > 0:
                dq = float(raw_q(u, al[j - 1]) - raw_q(u, al[j]))
                db = float(u.storage_bytes(al[j]) - u.storage_bytes(al[j - 1]))
                if db > 1e-9 and dq > 0.0:
                    taken_slopes.append(dq / db)
            if j + 1 < len(al):
                dq = float(raw_q(u, al[j]) - raw_q(u, al[j + 1]))
                db = float(u.storage_bytes(al[j + 1]) - u.storage_bytes(al[j]))
                if db > 1e-9 and dq > 0.0:
                    skipped_slopes.append(dq / db)
        if not skipped_slopes:
            lam_trunk = 0.0
        elif not taken_slopes:
            lam_trunk = max(skipped_slopes)
        else:
            ts = sorted(taken_slopes)
            ss = sorted(skipped_slopes)
            k_t = max(1, min(len(ts), len(ts) // 6))
            k_s = max(1, min(len(ss), len(ss) // 6))
            hi = float(statistics.median(ts[:k_t]))
            lo = float(statistics.median(ss[-k_s:]))
            lam_trunk = max(0.0, 0.5 * (lo + hi))

    best_w = min(
        head_allowed,
        key=lambda w: (
            float(base_q(lm_head_unit, w)) + lam_trunk * float(lm_head_unit.storage_bytes(w)),
            float(lm_head_unit.storage_bytes(w)),
        ),
    )
    return best_w, float(lam_trunk)

