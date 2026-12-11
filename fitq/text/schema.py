# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Canonical domain and sub-domain schema for FITQ evaluation and text ingestion."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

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

CALIB_DOMAIN_WEIGHTS_V4: dict[str, float] = DEFAULT_V4_CALIB_DOMAIN_WEIGHTS
EVAL_DOMAIN_WEIGHTS_V4: dict[str, float] = DEFAULT_V4_EVAL_DOMAIN_WEIGHTS
NON_THINK_FLOOR_DOMAINS: tuple[str, ...] = ("agentic", "code", "tools", "multilingual", "structured")

DEFAULT_HC_THRESHOLD: float = 0.90
CODE_SUB_DOMAIN_HC_THRESHOLD: float = 0.70


def default_calib_domain_weights_for(categories: Any, *, exact: bool = False) -> dict[str, float] | None:
    """Return canonical default calibration weights matching ``categories`` (v4 7-domain or v3 6-domain), else None.

    When ``exact=True``, requires ``set(categories)`` to match the canonical domain set exactly so extra custom
    user categories are never assigned zero weight.
    """
    cats = set(categories)
    v4_keys = set(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
    v3_keys = set(DEFAULT_V3_CALIB_DOMAIN_WEIGHTS)
    if exact:
        if cats == v4_keys:
            return dict(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
        if cats == v3_keys:
            return dict(DEFAULT_V3_CALIB_DOMAIN_WEIGHTS)
        return None
    if v4_keys.issubset(cats):
        return dict(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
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


def extract_sub_lang(obj: dict[str, Any]) -> str | None:
    """Extract optional normalized ``sub_lang`` tag from a JSONL / HF record, else ``None``."""
    raw = obj.get("sub_lang")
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
    kl_mask_ok: list[bool] | None = None,
) -> list[int]:
    """Select up to ``max_rows`` row indices balanced round-robin across all domains (and sub-domains).

    Within each domain (or sub-domain when ``sub_domains`` has >= 2 distinct groups), prioritizes rows with
    sufficient valid KL-mask tokens (``kl_mask_ok``) and unbroken single-document rows (``is_unbroken``)
    ahead of fallback rows while preserving deterministic prefix-consistency across any ``max_rows``.
    """
    n = len(domains)
    if n == 0 or int(max_rows) <= 0:
        return []
    target = min(max(1, int(max_rows)), n)
    has_unb = is_unbroken is not None and len(is_unbroken) >= n
    has_kl = kl_mask_ok is not None and len(kl_mask_ok) >= n
    has_sd = sub_domains is not None and len(sub_domains) >= n

    def _order_group(idxs: list[int]) -> list[int]:
        if not has_kl and not has_unb:
            return idxs
        return sorted(
            idxs,
            key=lambda i: (
                (0 if kl_mask_ok[i] else 1) if has_kl else 0,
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
    ("<|channel|>analysis<|message|>", "<|end|>"),
    ("<|content_thinking|>", "<|end_message|>"),
    ("<|start|>assistant to=self<|message|>", "<|eom|>"),
)


def reasoning_tag_pairs(st: Any = None) -> tuple[tuple[str, str], ...]:
    """Return ordered ``(start_tag, end_tag)`` reasoning pairs for ``st`` (model-declared first, then canonical defaults)."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(start: Any, end: Any) -> None:
        if isinstance(start, str) and isinstance(end, str) and start and end:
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


def detect_sparse_attention_threshold(model_dir_or_cfg: Path | str | dict[str, Any] | None) -> int | None:
    """Return the QSA / sparse-indexer activation threshold ``S_sparse = budget + compress_ratio - 1`` if the
    model configures block-sparse indexed attention, else ``None``.

    Models such as ``qwen4_exp`` / ``qwen4_moe`` run dense causal attention whenever ``S <= S_sparse``
    (e.g. ``2048 + 4 - 1 = 2051``) and only activate top-k block selection strictly above ``S_sparse``.
    """
    if model_dir_or_cfg is None:
        return None
    cfg: dict[str, Any] | None = None
    if isinstance(model_dir_or_cfg, dict):
        cfg = model_dir_or_cfg
    else:
        p = Path(model_dir_or_cfg)
        cfg_path = p / "config.json" if p.is_dir() else p
        if not cfg_path.is_file():
            return None
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg = raw
        except Exception:
            return None
    if not isinstance(cfg, dict):
        return None
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    layer_types = tc.get("layer_types") or cfg.get("layer_types") or ()
    has_indexed = any(
        str(lt) in ("indexed_attention", "qwen_sparse_attention", "deepseek_sparse_attention")
        for lt in layer_types
    )
    budget = tc.get("indexer_budget", tc.get("token_budget", cfg.get("indexer_budget", cfg.get("token_budget"))))
    cr = tc.get("indexer_compress_ratio", tc.get("compress_ratio", cfg.get("indexer_compress_ratio", cfg.get("compress_ratio"))))
    if budget is None:
        return None
    if not has_indexed and str(cfg.get("model_type", "")) not in ("qwen4_exp", "qwen4_moe"):
        return None
    try:
        b_i = int(budget)
        cr_i = max(1, int(cr) if cr is not None else 1)
    except (TypeError, ValueError):
        return None
    if b_i <= 0:
        return None
    return b_i + cr_i - 1


def recommended_seq_len(model_dir_or_cfg: Path | str | dict[str, Any] | None, *, default: int = 2048) -> int:
    """Return recommended calibration ``seq_len`` (strictly above ``S_sparse`` for sparse-indexer models)."""
    s_sparse = detect_sparse_attention_threshold(model_dir_or_cfg)
    if s_sparse is None or default > s_sparse:
        return int(default)
    cand = int(default)
    while cand <= s_sparse:
        cand *= 2
    return max(cand, s_sparse + 1)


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


def detect_ssm_or_linear_attention(model_dir_or_cfg: Path | str | dict[str, Any] | None) -> tuple[bool, list[str]]:
    """Detect whether a model configures recurrent SSM / Gated DeltaNet / linear-attention layers."""
    cfg = _read_model_cfg_dict(model_dir_or_cfg)
    if cfg is None:
        return False, []
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    reasons: list[str] = []
    mt = str(cfg.get("model_type") or tc.get("model_type") or "").lower()
    if any(tok in mt for tok in ("mamba", "jamba", "rwkv", "qwen3_5", "qwen4", "gla", "deltanet", "hybrid")):
        reasons.append(f"model_type={mt}")
    lts = tc.get("layer_types") or cfg.get("layer_types") or ()
    if any(any(tok in str(lt).lower() for tok in ("linear_attention", "mamba", "ssm", "deltanet", "recurrent")) for lt in lts):
        reasons.append("layer_types:linear_attention/ssm")
    for k in ("linear_conv_kernel_dim", "conv_kernel_size", "d_conv", "ple_conv_kernel_size"):
        v = tc.get(k, cfg.get(k))
        if isinstance(v, int) and v > 1:
            reasons.append(f"{k}={v}")
    return bool(reasons), reasons


def detect_conv_seam_width(model_dir_or_cfg: Path | str | dict[str, Any] | None, *, default: int = 1) -> int:
    """Return ``conv1d`` seam width ``k`` for SSM/GDN/linear-attention models (e.g. 4 on Qwen4), else ``default`` (1)."""
    is_ssm, _ = detect_ssm_or_linear_attention(model_dir_or_cfg)
    if not is_ssm:
        return max(1, int(default))
    cfg = _read_model_cfg_dict(model_dir_or_cfg) or {}
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    ks: list[int] = []
    for k in ("linear_conv_kernel_dim", "conv_kernel_size", "d_conv", "ple_conv_kernel_size"):
        v = tc.get(k, cfg.get(k))
        if isinstance(v, int) and v > 1:
            ks.append(int(v))
    return max(ks) if ks else 4


# Named 7-domain calibration corpus profiles mapped onto CANONICAL_V4_DOMAINS with >=0.05 non-gutting floors.
CALIB_PROFILES_V4: dict[str, dict[str, float]] = {
    "default": dict(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS),
    "coding-agent": {
        "code": 0.30,
        "agentic": 0.28,
        "long_context": 0.12,
        "structured": 0.10,
        "stem": 0.08,
        "chat": 0.07,
        "multilingual": 0.05,
    },
    "reasoning-stem": {
        "stem": 0.32,
        "code": 0.22,
        "agentic": 0.14,
        "long_context": 0.10,
        "structured": 0.08,
        "chat": 0.08,
        "multilingual": 0.06,
    },
    "long-context": {
        "long_context": 0.32,
        "agentic": 0.18,
        "code": 0.14,
        "stem": 0.10,
        "chat": 0.10,
        "structured": 0.08,
        "multilingual": 0.08,
    },
    "general": {
        "chat": 0.26,
        "multilingual": 0.18,
        "agentic": 0.14,
        "code": 0.12,
        "stem": 0.12,
        "long_context": 0.10,
        "structured": 0.08,
    },
    "creative": {
        "chat": 0.34,
        "multilingual": 0.18,
        "long_context": 0.16,
        "agentic": 0.10,
        "code": 0.08,
        "stem": 0.07,
        "structured": 0.07,
    },
}


def resolve_calib_profile(name: str | None) -> dict[str, float] | None:
    """Resolve a named ``--calib-profile`` preset into a 7-domain calibration weight dict (or None if omitted)."""
    if name is None:
        return None
    key = str(name).strip().lower().replace("_", "-")
    if not key:
        return None
    if key not in CALIB_PROFILES_V4:
        valid = ", ".join(sorted(CALIB_PROFILES_V4))
        raise ValueError(f"unknown --calib-profile {name!r}; expected one of: {valid}")
    return dict(CALIB_PROFILES_V4[key])
