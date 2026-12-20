# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Canonical domain and sub-domain schema for FITQ evaluation and text ingestion."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterator
import zlib

# Canonical v4 top-level domains (7 total; 6 standard 2K domains + long_context).
CANONICAL_V4_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "multilingual",
    "stem",
    "long_context",
    "structured",
)

CANONICAL_V4_2K_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "multilingual",
    "stem",
    "structured",
)

# Canonical v4 21 sub-domains grouped by top-level domain.
CANONICAL_V4_SUB_DOMAINS: dict[str, tuple[str, ...]] = {
    "agentic": (
        "tools_multistep",
        "tools_nocall",
        "tools_parallel",
        "tools_single",
    ),
    "chat": (
        "chat_general",
        "constraints",
        "creative_prose",
        "factual_knowledge",
    ),
    "code": (
        "code_edit",
        "code_gen",
    ),
    "long_context": (
        "long_agentic_swe",
        "long_code_trees",
        "long_papers",
        "long_qa_synthesis",
    ),
    "multilingual": (
        "multilingual_chat",
        "multilingual_prose",
    ),
    "stem": (
        "stem_math",
        "stem_science",
    ),
    "structured": (
        "extraction_conversion",
        "json_schema",
        "sql_tables",
    ),
}

# Legacy v2 -> canonical v4 domain alias map.
# Used ONLY when comparing across v2/v4 reports in `fitq eval-compare`; standalone
# `fitq eval` never mutates legacy `category` labels on a v2 input file.
LEGACY_DOMAIN_ALIASES: dict[str, str] = {
    "tools": "agentic",
    "math": "stem",
    "raw_anchor": "prose",
}

DEFAULT_V3_CALIB_DOMAIN_WEIGHTS: dict[str, float] = {
    "code": 0.20,
    "tools": 0.20,
    "math": 0.15,
    "multilingual": 0.15,
    "chat": 0.15,
    "structured": 0.15,
}

DEFAULT_V3_EVAL_DOMAIN_WEIGHTS: dict[str, float] = {
    d: 1.0 / float(len(DEFAULT_V3_CALIB_DOMAIN_WEIGHTS))
    for d in DEFAULT_V3_CALIB_DOMAIN_WEIGHTS
}

DEFAULT_V4_CALIB_DOMAIN_WEIGHTS: dict[str, float] = {
    "agentic": 0.20,
    "code": 0.16,
    "chat": 0.15,
    "multilingual": 0.14,
    "stem": 0.13,
    "long_context": 0.12,
    "structured": 0.10,
}

DEFAULT_V4_EVAL_DOMAIN_WEIGHTS: dict[str, float] = {
    d: 1.0 / float(len(CANONICAL_V4_DOMAINS)) for d in CANONICAL_V4_DOMAINS
}

CANONICAL_V5_CORE_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "stem",
    "structured",
    "prose",
)

CANONICAL_V5_CHAT_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "stem",
    "structured",
)

CANONICAL_V5_DOMAINS: tuple[str, ...] = CANONICAL_V5_CORE_DOMAINS

_LEGACY_V5_7D_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "stem",
    "structured",
    "raw_anchor",
    "multilingual",
)
_LEGACY_V5_6D_RAW_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "stem",
    "structured",
    "raw_anchor",
)
_LEGACY_V5_6D_CHAT_MULTI_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "stem",
    "structured",
    "multilingual",
)

CANONICAL_V5_SEED_SUB_DOMAINS: dict[str, tuple[str, ...]] = {
    "agentic": (
        "agentic_swe",
        "long_agentic_swe",
        "tools_multistep",
        "tools_nocall",
        "tools_parallel",
        "tools_single",
    ),
    "code": (
        "code_debug_recovery",
        "code_edit",
        "code_gen",
        "code_patch",
        "long_code_trees",
    ),
    "chat": (
        "chat_general",
        "constraints",
        "creative_prose",
        "ethical_reasoning",
        "factual_knowledge",
        "factual_qa",
        "grounded_qa",
        "long_qa_synthesis",
        "technical_discussion",
    ),
    "multilingual": (
        "multilingual_ar",
        "multilingual_chat",
        "multilingual_hi",
        "multilingual_ko",
        "multilingual_ru",
        "multilingual_table_analysis",
        "multilingual_vi",
        "multilingual_zh_hans",
        "multilingual_zh_hant",
    ),
    "stem": (
        "long_papers_qa",
        "stem_formal",
        "stem_science",
        "stem_worked_solution",
    ),
    "structured": (
        "extraction_conversion",
        "extraction_logs",
        "html_tables",
        "json_schema",
        "sql_debug_recovery",
        "sql_tables",
        "yaml_config",
    ),
}

DEFAULT_V5_CORE_CALIB_DOMAIN_WEIGHTS: dict[str, float] = {
    d: 1.0 / float(len(CANONICAL_V5_CORE_DOMAINS)) for d in CANONICAL_V5_CORE_DOMAINS
}

DEFAULT_V5_CHAT_DOMAIN_WEIGHTS: dict[str, float] = {
    d: 1.0 / float(len(CANONICAL_V5_CHAT_DOMAINS)) for d in CANONICAL_V5_CHAT_DOMAINS
}

DEFAULT_V5_CALIB_DOMAIN_WEIGHTS: dict[str, float] = {
    d: 1.0 / float(len(CANONICAL_V5_DOMAINS)) for d in CANONICAL_V5_DOMAINS
}

DEFAULT_V5_EVAL_DOMAIN_WEIGHTS: dict[str, float] = {
    d: 1.0 / float(len(CANONICAL_V5_DOMAINS)) for d in CANONICAL_V5_DOMAINS
}

CALIB_DOMAIN_WEIGHTS_V4: dict[str, float] = DEFAULT_V4_CALIB_DOMAIN_WEIGHTS
EVAL_DOMAIN_WEIGHTS_V4: dict[str, float] = DEFAULT_V4_EVAL_DOMAIN_WEIGHTS
NON_THINK_FLOOR_DOMAINS: tuple[str, ...] = ("agentic", "code", "tools", "multilingual", "structured")

DEFAULT_HC_THRESHOLD: float = 0.90
CODE_SUB_DOMAIN_HC_THRESHOLD: float = 0.70


def default_calib_domain_weights_for(categories: Any, *, exact: bool = False) -> dict[str, float] | None:
    """Return canonical default calibration weights matching ``categories`` (v5 6-domain, v4 7-domain, or v3 6-domain), else None.

    When ``exact=True``, requires ``set(categories)`` to match the canonical domain set exactly so extra custom
    user categories are never assigned zero weight.
    """
    cats = set(categories)
    v5_keys = set(DEFAULT_V5_CALIB_DOMAIN_WEIGHTS)
    v5_plus_long = v5_keys | {"long_context"}
    v5_core_keys = set(DEFAULT_V5_CORE_CALIB_DOMAIN_WEIGHTS)
    v5_chat_keys = set(DEFAULT_V5_CHAT_DOMAIN_WEIGHTS)
    leg_v5_7d = set(_LEGACY_V5_7D_DOMAINS)
    leg_v5_6d_raw = set(_LEGACY_V5_6D_RAW_DOMAINS)
    leg_v5_6d_cm = set(_LEGACY_V5_6D_CHAT_MULTI_DOMAINS)
    v4_keys = set(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
    v3_keys = set(DEFAULT_V3_CALIB_DOMAIN_WEIGHTS)
    if exact:
        if cats == v5_plus_long:
            return {d: 1.0 / float(len(v5_plus_long)) for d in sorted(v5_plus_long)}
        if cats == v5_keys:
            return dict(DEFAULT_V5_CALIB_DOMAIN_WEIGHTS)
        if cats == v5_core_keys:
            return dict(DEFAULT_V5_CORE_CALIB_DOMAIN_WEIGHTS)
        if cats == v5_chat_keys:
            return dict(DEFAULT_V5_CHAT_DOMAIN_WEIGHTS)
        if cats == leg_v5_7d:
            return {d: 1.0 / float(len(leg_v5_7d)) for d in sorted(leg_v5_7d)}
        if cats == leg_v5_6d_raw:
            return {d: 1.0 / float(len(leg_v5_6d_raw)) for d in sorted(leg_v5_6d_raw)}
        if cats == leg_v5_6d_cm:
            return {d: 1.0 / float(len(leg_v5_6d_cm)) for d in sorted(leg_v5_6d_cm)}
        if cats == v4_keys:
            return dict(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
        if cats == v3_keys:
            return dict(DEFAULT_V3_CALIB_DOMAIN_WEIGHTS)
        return None
    if v5_plus_long.issubset(cats):
        return {d: 1.0 / float(len(v5_plus_long)) for d in sorted(v5_plus_long)}
    if v5_keys.issubset(cats):
        return dict(DEFAULT_V5_CALIB_DOMAIN_WEIGHTS)
    if leg_v5_7d.issubset(cats):
        return {d: 1.0 / float(len(leg_v5_7d)) for d in sorted(leg_v5_7d)}
    if leg_v5_6d_raw.issubset(cats):
        return {d: 1.0 / float(len(leg_v5_6d_raw)) for d in sorted(leg_v5_6d_raw)}
    if v5_core_keys.issubset(cats):
        return dict(DEFAULT_V5_CORE_CALIB_DOMAIN_WEIGHTS)
    if v4_keys.issubset(cats):
        return dict(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
    if leg_v5_6d_cm.issubset(cats):
        return {d: 1.0 / float(len(leg_v5_6d_cm)) for d in sorted(leg_v5_6d_cm)}
    if v5_chat_keys.issubset(cats):
        return dict(DEFAULT_V5_CHAT_DOMAIN_WEIGHTS)
    if v3_keys.issubset(cats):
        return dict(DEFAULT_V3_CALIB_DOMAIN_WEIGHTS)
    return None


def canonical_compare_domain(domain: str | None) -> str | None:
    """Map legacy v2 domain aliases (``tools -> agentic``, ``math -> stem``) for cross-version comparison."""
    if domain is None:
        return None
    d = str(domain).strip()
    if not d:
        return None
    return LEGACY_DOMAIN_ALIASES.get(d, d)


def hc_threshold_for_sub_domain(sub_domain: str | None, *, default: float = DEFAULT_HC_THRESHOLD) -> float:
    """Return high-confidence flip probability threshold for a sub-domain (0.70 for ``code_*``, else 0.90)."""
    if isinstance(sub_domain, str) and sub_domain.strip().startswith("code_"):
        return CODE_SUB_DOMAIN_HC_THRESHOLD
    return float(default)


def extract_sub_domain(obj: dict[str, Any]) -> str | None:
    """Extract optional normalized ``sub_domain`` tag from a JSONL / HF record, else ``None``."""
    raw = obj.get("sub_domain")
    if isinstance(raw, str):
        s = raw.strip()
        if s:
            return s
    return None


def validate_or_resolve_calib_domain_weights(
    categories: Any,
    explicit_weights: dict[str, float] | None,
) -> dict[str, float] | None:
    """Resolve canonical calibration domain weights or refuse malformed canonical schemas loudly.

    - If ``explicit_weights`` is given, validates every weighted domain exists in ``categories``.
    - If ``explicit_weights`` is None, applies exact canonical v5/v4/v3 weights when matched.
    - If ``categories`` has >= 5 domains that heavily overlap a canonical bank (>= 4 canonical domains)
      without matching any canonical schema (e.g., a dropped or misspelled domain), raises ValueError
      instead of silently falling back to character-proportional sampling.
    """
    cats = set(categories)
    if explicit_weights is not None:
        missing = sorted(k for k in explicit_weights if k not in cats)
        if missing:
            raise ValueError(
                f"domain_weights references domain(s) absent from calibration text: {missing} (present: {sorted(cats)})"
            )
        return dict(explicit_weights)
    auto_w = default_calib_domain_weights_for(cats, exact=True)
    if auto_w is not None:
        return auto_w
    canonical_union = (
        set(DEFAULT_V5_CALIB_DOMAIN_WEIGHTS)
        | set(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
        | set(DEFAULT_V3_CALIB_DOMAIN_WEIGHTS)
    )
    # Refuse strict canonical subsets with >= 4 canonical domains (e.g., 1 or 2 dropped canonical domains),
    # while allowing legitimate user supersets that add custom domains alongside canonical names.
    if len(cats) >= 4 and cats.issubset(canonical_union):
        raise ValueError(
            f"unrecognized multi-domain calibration schema {sorted(cats)} is an incomplete canonical subset "
            "matching none of v5/v4/v3 exactly; pass explicit --domain-weights or restore missing canonical domains "
            "(refusing silent char-proportional fallback)"
        )
    return None


def extract_sub_lang(obj: dict[str, Any]) -> str | None:
    """Extract optional normalized ``sub_lang`` (or ``language``) tag from a JSONL / HF record, else ``None``."""
    for key in ("sub_lang", "language"):
        raw = obj.get(key)
        if isinstance(raw, str):
            s = raw.strip()
            if s:
                return s
    return None


def extract_record_tags(obj: dict[str, Any]) -> tuple[str | None, str | None]:
    """Extract optional ``(sub_domain, sub_lang)`` metadata tags from a record."""
    return extract_sub_domain(obj), extract_sub_lang(obj)


def allocate_counts(
    avail: dict[str, int],
    target: int,
    weights: dict[str, float] | None,
    *,
    strict_missing: bool = False,
    error_cls: type[Exception] = ValueError,
) -> dict[str, int]:
    """Largest-remainder water-filling integer allocation across categories respecting availability caps."""
    cats = sorted(k for k, v in avail.items() if v > 0)
    if not cats:
        return {}
    if target <= 0:
        return {c: 0 for c in cats}
    total_avail = sum(avail[c] for c in cats)
    target = min(int(target), total_avail)
    if weights is None:
        w = {c: float(avail[c]) / float(total_avail) for c in cats}
    else:
        if strict_missing:
            missing = [c for c in weights if c not in avail]
            if missing:
                raise error_cls(
                    f"--domain-weights references categories not found in text input: {missing} (have {cats})"
                )
        w_sum = sum(weights.get(c, 0.0) for c in cats)
        if w_sum <= 0.0:
            if strict_missing:
                raise error_cls("--domain-weights leaves 0 weight on available categories")
            w = {c: float(avail[c]) / float(total_avail) for c in cats}
        else:
            w = {c: weights.get(c, 0.0) / w_sum for c in cats}

    take = {c: 0 for c in cats}
    rem = target
    active = [c for c in cats if w[c] > 0.0]
    while rem > 0 and active:
        w_tot = sum(w[c] for c in active)
        exact = {c: rem * (w[c] / w_tot) for c in active}
        progressed = False
        for c in active:
            add = min(avail[c] - take[c], int(math.floor(exact[c])))
            if add > 0:
                take[c] += add
                rem -= add
                progressed = True
        if rem <= 0:
            break
        frac_order = sorted(
            [c for c in active if take[c] < avail[c]],
            key=lambda c: (-(exact[c] - math.floor(exact[c])), c),
        )
        if not frac_order:
            break
        for c in frac_order:
            if rem <= 0:
                break
            take[c] += 1
            rem -= 1
            progressed = True
        active = [c for c in active if take[c] < avail[c]]
        if not progressed:
            break
    return take


def extract_row_domains(man: dict | None, total_rows: int) -> list[str]:
    """Extract per-row domain labels from ``manifest.json`` when available, else ``['all'] * total_rows``."""
    if not isinstance(man, dict):
        return ["all"] * total_rows
    for key in ("row_categories", "rows_kind", "row_kinds", "kinds"):
        raw = man.get(key)
        if isinstance(raw, list) and len(raw) >= total_rows and all(isinstance(x, str) and x for x in raw[:total_rows]):
            return [str(x) for x in raw[:total_rows]]
    cats = man.get("categories")
    if isinstance(cats, dict) and len(cats) == 1:
        only_cat = next(iter(cats))
        return [str(only_cat)] * total_rows
    return ["all"] * total_rows


def stratified_row_indices(
    domains: list[str],
    max_rows: int,
    *,
    is_unbroken: list[bool] | None = None,
    sub_domains: list[str | None] | None = None,
    kl_mask_ok: list[bool] | list[int] | None = None,
) -> list[int]:
    """Select up to ``max_rows`` row indices balanced round-robin across all domains (and sub-domains).

    Within each domain (or sub-domain when ``sub_domains`` has >= 2 distinct groups), prioritizes rows with
    sufficient valid KL-mask tokens (``kl_mask_ok`` — bool or integer tier where lower sorts first) and
    unbroken single-document rows (``is_unbroken``) ahead of fallback rows while preserving deterministic
    prefix-consistency across any ``max_rows``.
    """
    n = len(domains)
    if n == 0 or int(max_rows) <= 0:
        return []
    target = min(max(1, int(max_rows)), n)
    has_unb = is_unbroken is not None and len(is_unbroken) >= n
    has_kl = kl_mask_ok is not None and len(kl_mask_ok) >= n
    has_sd = sub_domains is not None and len(sub_domains) >= n

    def _kl_rank(i: int) -> int:
        v = kl_mask_ok[i]  # type: ignore[index]
        return (0 if v else 1) if isinstance(v, bool) else int(v)

    def _order_group(idxs: list[int]) -> list[int]:
        if not has_kl and not has_unb:
            return idxs
        return sorted(
            idxs,
            key=lambda i: (
                _kl_rank(i) if has_kl else 0,
                (0 if is_unbroken[i] else 1) if has_unb else 0,
            ),
        )

    by_dom: dict[str, list[int]] = {}
    for idx, dom in enumerate(domains):
        by_dom.setdefault(dom, []).append(idx)
    for dom, idxs in by_dom.items():
        if has_sd:
            sd_groups: dict[str, list[int]] = {}
            for i in idxs:
                raw_sd = sub_domains[i]
                key = raw_sd if (isinstance(raw_sd, str) and raw_sd) else ""
                sd_groups.setdefault(key, []).append(i)
            if len({k for k in sd_groups if k}) >= 2:
                sd_keys = sorted(sd_groups.keys())
                for k in sd_keys:
                    sd_groups[k] = _order_group(sd_groups[k])
                merged: list[int] = []
                sd_pos = 0
                while True:
                    progressed = False
                    for k in sd_keys:
                        if sd_pos < len(sd_groups[k]):
                            merged.append(sd_groups[k][sd_pos])
                            progressed = True
                    if not progressed:
                        break
                    sd_pos += 1
                by_dom[dom] = merged
                continue
        by_dom[dom] = _order_group(idxs)
    dom_order = sorted(by_dom.keys())
    selected: list[int] = []
    pos = {d: 0 for d in dom_order}
    while len(selected) < target:
        progressed = False
        for d in dom_order:
            if len(selected) >= target:
                break
            p = pos[d]
            if p < len(by_dom[d]):
                selected.append(by_dom[d][p])
                pos[d] = p + 1
                progressed = True
        if not progressed:
            break
    return selected


def peek_calib_meta(text_dir: Path) -> tuple[int | None, int | None, int | None]:
    """Return ``(rows, base_rows, seq_len)`` from a prebuilt calibration directory's ``manifest.json`` (or ``tokens.pt``)."""
    rows: int | None = None
    base_rows: int | None = None
    seq_len: int | None = None
    mp = Path(text_dir) / "manifest.json"
    if mp.is_file():
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            man = None
        if isinstance(man, dict):
            frec = (man.get("files") or {}).get("tokens.pt") or {}
            r = man.get("rows") if man.get("rows") is not None else frec.get("rows")
            b = man.get("base_rows")
            sl = man.get("seq_len") if man.get("seq_len") is not None else frec.get("seq_len")
            if isinstance(r, int) and r > 0:
                rows = int(r)
            if isinstance(b, int) and b > 0:
                base_rows = int(b)
            if isinstance(sl, int) and sl > 0:
                seq_len = int(sl)
    if rows is None or seq_len is None:
        tp = Path(text_dir) / "tokens.pt"
        if tp.is_file():
            try:
                import torch
                obj = torch.load(tp, map_location="cpu", weights_only=True)
                if isinstance(obj, torch.Tensor) and obj.ndim >= 1 and int(obj.shape[0]) > 0:
                    if rows is None:
                        rows = int(obj.shape[0])
                    if seq_len is None and obj.ndim >= 2 and int(obj.shape[1]) > 0:
                        seq_len = int(obj.shape[1])
            except Exception:
                pass
    return rows, base_rows, seq_len


DEFAULT_REASONING_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("<thought>", "</thought>"),
    ("<|thought_start|>", "<|thought_end|>"),
    ("<|think|>", "<|/think|>"),
    ("<|channel|>analysis<|message|>", "<|end|>"),
    ("<|content_thinking|>", "<|end_message|>"),
    ("<|start|>assistant to=self<|message|>", "<|eom|>"),
)

REASONING_BLOCK_TYPES: frozenset[str] = frozenset({"thinking", "redacted_thinking", "reasoning"})


def reasoning_tag_pairs(st: Any = None) -> tuple[tuple[str, str], ...]:
    """Return ordered ``(start_tag, end_tag)`` reasoning pairs for ``st`` (model-declared first, then canonical defaults)."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(start: Any, end: Any) -> None:
        if isinstance(start, str) and isinstance(end, str) and start.strip() and end.strip():
            pair = (start, end)
            if pair not in seen:
                seen.add(pair)
                pairs.append(pair)

    chat = getattr(st, "chat", None) if st is not None else None
    if isinstance(chat, dict):
        _add(chat.get("think_start"), chat.get("think_end"))
        for extra in chat.get("extra_think_tags") or ():
            if isinstance(extra, (list, tuple)) and len(extra) == 2:
                _add(extra[0], extra[1])
    for s, e in DEFAULT_REASONING_TAG_PAIRS:
        _add(s, e)
    return tuple(pairs)


def compile_think_patterns(st: Any = None) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Compile ``(closed_block_re, unclosed_tail_re)`` matching all reasoning tag pairs for ``st``."""
    pairs = reasoning_tag_pairs(st)
    closed_alt = "|".join(f"{re.escape(s)}.*?{re.escape(e)}" for s, e in pairs)
    open_alt = "|".join(re.escape(s) for s, _ in pairs)
    return (
        re.compile(f"(?:{closed_alt})", re.DOTALL),
        re.compile(f"(?:{open_alt}).*$", re.DOTALL),
    )


DEFAULT_THINK_BLOCK_RE, DEFAULT_UNCLOSED_THINK_RE = compile_think_patterns(None)

TEXT_IO_ERRORS: tuple[type[BaseException], ...] = (OSError, EOFError, zlib.error, gzip.BadGzipFile)


def open_text_maybe_gz(path: Path | str, *, errors: str | None = None):
    """Open a plain UTF-8 or ``.gz`` compressed text file for reading."""
    p = Path(path)
    err_mode = errors or "strict"
    if p.name.lower().endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors=err_mode)
    return open(p, "r", encoding="utf-8", errors=err_mode)


def iter_jsonl_objects(
    path: Path | str,
    *,
    strict: bool = False,
    errors: str | None = None,
    error_cls: type[Exception] = ValueError,
    io_error_prefix: str | None = None,
    ignore_io_errors: bool = False,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream ``(lineno, dict_obj)`` records from a ``.jsonl`` or ``.jsonl.gz`` file."""
    p = Path(path)
    try:
        with open_text_maybe_gz(p, errors=errors) as f:
            for lineno, raw_line in enumerate(f, 1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    if strict:
                        raise error_cls(f"{p}:{lineno}: invalid JSON ({exc})") from None
                    continue
                if not isinstance(obj, dict):
                    if strict:
                        raise error_cls(f"{p}:{lineno}: expected JSON object")
                    continue
                yield lineno, obj
    except TEXT_IO_ERRORS as exc:
        if ignore_io_errors:
            return
        prefix = io_error_prefix or "failed to read JSONL file"
        raise error_cls(f"{prefix} {p}: {exc}") from None


def load_hf_tokenizer(
    model_dir: Path | str,
    *,
    trust_remote_code: bool = False,
    local_only: bool = False,
    error_cls: type[Exception] = RuntimeError,
    import_error_msg: str | None = None,
) -> Any:
    """Load an HF ``AutoTokenizer`` local-first, with ``tokenizer-compat`` and optional online fallback."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        msg = f"{import_error_msg}: {exc}" if import_error_msg else f"transformers is required to load tokenizer: {exc}"
        raise error_cls(msg) from exc
    trc = bool(trust_remote_code) or os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
    mp = Path(model_dir)
    compat_dir = mp / "tokenizer-compat"
    try:
        return AutoTokenizer.from_pretrained(str(mp), trust_remote_code=trc, local_files_only=True)
    except Exception as first_err:
        if compat_dir.is_dir():
            try:
                return AutoTokenizer.from_pretrained(str(compat_dir), trust_remote_code=False, local_files_only=True)
            except Exception:
                pass
        if not local_only:
            try:
                return AutoTokenizer.from_pretrained(str(mp), trust_remote_code=trc)
            except Exception:
                pass
        raise first_err


def _read_model_cfg_dict(model_dir_or_cfg: Path | str | dict[str, Any] | None) -> dict[str, Any] | None:
    if model_dir_or_cfg is None:
        return None
    if isinstance(model_dir_or_cfg, dict):
        return model_dir_or_cfg
    p = Path(model_dir_or_cfg)
    cfg_path = p / "config.json" if p.is_dir() else p
    if not cfg_path.is_file():
        return None
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def detect_sparse_attention_threshold(model_dir_or_cfg: Path | str | dict[str, Any] | None) -> int | None:
    """Return sparse-indexer activation threshold ``S_sparse = budget + compress_ratio - 1`` from generic config keys."""
    cfg = _read_model_cfg_dict(model_dir_or_cfg)
    if cfg is None:
        return None
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    layer_types = tc.get("layer_types") or cfg.get("layer_types") or ()
    has_indexed_lt = any(
        any(tok in str(lt).lower() for tok in ("indexed_attention", "sparse_attention"))
        for lt in layer_types
    )
    has_indexer_key = any(
        (tc.get(k) is not None or cfg.get(k) is not None)
        for k in ("indexer_budget", "indexer_compress_ratio", "indexer_n_heads")
    )
    budget = tc.get("indexer_budget", tc.get("token_budget", cfg.get("indexer_budget", cfg.get("token_budget"))))
    cr = tc.get("indexer_compress_ratio", tc.get("compress_ratio", cfg.get("indexer_compress_ratio", cfg.get("compress_ratio"))))
    if budget is None or (not has_indexed_lt and not has_indexer_key):
        return None
    try:
        b_i = int(budget)
        cr_i = max(1, int(cr) if cr is not None else 1)
    except (TypeError, ValueError):
        return None
    return (b_i + cr_i - 1) if b_i > 0 else None


def recommended_seq_len(model_dir_or_cfg: Path | str | dict[str, Any] | None, *, default: int = 2048) -> int:
    """Return recommended calibration ``seq_len`` (strictly above ``S_sparse`` for sparse-indexer models)."""
    s_sparse = detect_sparse_attention_threshold(model_dir_or_cfg)
    if s_sparse is None or default > s_sparse:
        return int(default)
    cand = int(default)
    while cand <= s_sparse:
        cand *= 2
    return max(cand, s_sparse + 1)


def resolve_sensitivity_max_tokens(
    max_tokens: int | str | None,
    model_dir: Path | str | None = None,
    *,
    available_seq_len: int | None = None,
    default: int = 1024,
    error_cls: type[Exception] = ValueError,
) -> int:
    """Resolve ``--max-tokens`` (``auto`` or explicit int) with generic sparse-attention guard."""
    if max_tokens is None or (isinstance(max_tokens, str) and max_tokens.strip().lower() == "auto"):
        s_sparse = detect_sparse_attention_threshold(model_dir)
        if s_sparse is not None:
            want = max(int(default), ((s_sparse + 256) // 256 + 1) * 256)
            if available_seq_len is not None and available_seq_len >= 2:
                return max(2, min(want, int(available_seq_len)))
            return want
        return int(default)
    if isinstance(max_tokens, bool):
        raise error_cls(f"--max-tokens must be 'auto' or an integer >= 2, got {max_tokens!r}")
    try:
        val = int(max_tokens)
    except (TypeError, ValueError) as exc:
        raise error_cls(f"--max-tokens must be 'auto' or an integer >= 2, got {max_tokens!r}") from exc
    if val < 2:
        raise error_cls(f"--max-tokens must be >= 2, got {val}")
    return val


_CONV_SEAM_KEYS: tuple[str, ...] = ("linear_conv_kernel_dim", "conv_kernel_size", "d_conv", "ple_conv_kernel_size")


def detect_ssm_or_linear_attention(model_dir_or_cfg: Path | str | dict[str, Any] | None) -> tuple[bool, list[str]]:
    """Detect recurrent SSM / linear-attention / conv1d layers from generic HF config keys."""
    cfg = _read_model_cfg_dict(model_dir_or_cfg)
    if cfg is None:
        return False, []
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    reasons: list[str] = []
    lts = tc.get("layer_types") or cfg.get("layer_types") or ()
    if any(any(tok in str(lt).lower() for tok in ("linear_attention", "ssm", "recurrent")) for lt in lts):
        reasons.append("layer_types:linear_attention/ssm")
    for k in _CONV_SEAM_KEYS:
        v = tc.get(k, cfg.get(k))
        if isinstance(v, int) and not isinstance(v, bool) and v > 1:
            reasons.append(f"{k}={v}")
    return bool(reasons), reasons


def detect_conv_seam_width(model_dir_or_cfg: Path | str | dict[str, Any] | None, *, default: int = 1) -> int:
    """Return ``conv1d`` seam width ``k`` for recurrent/linear-attention models from generic config keys, else ``default`` (1)."""
    is_ssm, _ = detect_ssm_or_linear_attention(model_dir_or_cfg)
    if not is_ssm:
        return max(1, int(default))
    cfg = _read_model_cfg_dict(model_dir_or_cfg) or {}
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    ks = [
        int(v)
        for k in _CONV_SEAM_KEYS
        if isinstance((v := tc.get(k, cfg.get(k))), int) and not isinstance(v, bool) and v > 1
    ]
    return max(ks) if ks else 4


def normalize_doc_text(text: str) -> str:
    """Normalize document text for duplicate/overlap detection by collapsing all whitespace."""
    return " ".join(str(text).split())


def doc_text_hash(text: str) -> str | None:
    """Return a compact 16-hex-char SHA-256 digest of whitespace-normalized text (``None`` when empty)."""
    norm = normalize_doc_text(text)
    if not norm:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def structured_doc_hash(doc: Any) -> str | None:
    """Return a compact 16-hex-char SHA-256 digest for a ``StructuredDoc`` or raw text/chat dict."""
    msgs = getattr(doc, "messages", None)
    if msgs is None and isinstance(doc, dict):
        msgs = doc.get("messages")
    if isinstance(msgs, list) and msgs:
        parts: list[str] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip().lower()
            rc = str(m.get("reasoning_content", "") or "")
            content = str(m.get("content", "") or "")
            tc = m.get("tool_calls") or m.get("function_call")
            tc_s = json.dumps(tc, sort_keys=True, separators=(",", ":")) if tc else ""
            parts.append(f"{role}:{rc}\n{content}\n{tc_s}")
        return doc_text_hash("\n".join(parts))
    text = getattr(doc, "text", None)
    if text is None and isinstance(doc, dict):
        text = doc.get("text")
    if isinstance(text, str):
        return doc_text_hash(text)
    return None


