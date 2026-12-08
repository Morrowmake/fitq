# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Held-out quality evaluation for FITQ checkpoints (``fitq eval``).

Compares a quantized FITQ model folder (or standalone ``.fitq`` file) against its
original Hugging Face checkpoint on held-out text, streaming one decoder layer at a
time so arbitrarily large dense or MoE models can be evaluated on a single GPU.

Reported metrics (exact fp32 logits over next-token predictions):
  - Forward KL divergence D_KL(P_orig || P_quant): token-weighted mean, equal-row macro mean, p95, p99, max (nats/token)
  - Reverse KL divergence D_KL(P_quant || P_orig): token-weighted mean, equal-row macro mean, p95, p99, max (nats/token)
  - Top-1 and top-5 argmax agreement vs. the original model
  - High-confidence flip rate (original top-1 probability >= 0.90 and argmax changed)
  - Next-token perplexity (original, quantized, and delta)
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.format.container import HxFile, resolve_weights_path
from fitq.format.hadamard import RHT, unrotate_weight
from fitq.format.header import (
    MATRIX_KINDS,
    ROW_CHUNK,
    ROW_CHUNK_ABOVE,
    rht_from_signs,
    split_streams_to_states,
    streams_to_states,
    unpack_signs,
    untile,
)
from fitq.plan import PlanError, resolve_model_dir
from fitq.text.ingest import (
    DEFAULT_EVAL_DOMAIN_WEIGHTS,
    IngestError,
    _allocate_counts,
    _apply_chat_template_safe,
    _encode_tokens,
    _fingerprint_sources,
    _has_reasoning_trace,
    _load_plan_structured_documents,
    _load_tokenizer,
    _merge_leading_system_messages,
    _message_char_len,
    _render_chat_messages,
    default_eval_source,
    parse_domain_weights,
    parse_text_specs,
)

ACTIVATION_ROUTES = ("a8", "a16")
SCORE_TOKEN_MODES = ("auto", "assistant", "all")
LOW_DOMAIN_TOKENS = 8192
DEFAULT_TEACHER_NOISE_ROWS = 12
DEFAULT_EVAL_ROWS = 48
EVAL_PRESETS: dict[str, int] = {
    "fast": 24,   # 4 docs/domain across the 6 bundled domains
    "full": 180,  # 30 docs/domain across the 6 bundled domains
}
_POSITION_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0-2K", 0, 2048),
    ("2K-8K", 2048, 8192),
    ("8K-16K", 8192, 16384),
    ("16K-32K", 16384, 32768),
    ("32K-64K", 32768, 65536),
    ("64K+", 65536, 1 << 60),
)


class EvalError(ValueError):
    """Raised on invalid eval inputs, mismatched checkpoints, or non-finite logits."""


def resolve_eval_rows(rows: int | None, preset: str | None) -> int:
    """Resolve evaluation row count from explicit ``--rows`` or ``--preset`` (mutually exclusive)."""
    if preset is not None:
        p_key = str(preset).strip().lower()
        if p_key not in EVAL_PRESETS:
            raise EvalError(
                f"Unsupported --preset {preset!r}: expected one of {tuple(EVAL_PRESETS.keys())}"
            )
        if rows is not None:
            raise EvalError(
                f"Cannot combine --preset {p_key!r} with explicit --rows {rows}; specify one or the other."
            )
        return int(EVAL_PRESETS[p_key])
    eff_rows = DEFAULT_EVAL_ROWS if rows is None else int(rows)
    if eff_rows < 1:
        raise EvalError(f"--rows must be >= 1, got {eff_rows}")
    return eff_rows


def _kish_eff_n(weights: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum(w^2)`` over positive row token counts."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[w > 0]
    if w.size == 0:
        return 0.0
    s = float(w.sum())
    sq = float(np.dot(w, w))
    return (s * s) / sq if sq > 0.0 else 0.0


def _free_vram_bytes(dev: torch.device | None) -> int:
    if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        free_b, _ = torch.cuda.mem_get_info(dev)
        return int(free_b)
    except Exception:
        return 0


def _effective_batch_size(batch_size: int | None, seq_len: int, *, device: torch.device | None = None) -> int:
    """Resolve layer forward batch size: explicit positive int, or VRAM-aware auto cap."""
    if batch_size is not None and int(batch_size) > 0:
        return int(batch_size)
    sl = max(1, int(seq_len))
    free_gib = _free_vram_bytes(device) / float(1 << 30)
    if free_gib >= 48.0:
        return max(1, min(16, 32768 // sl))
    if free_gib >= 24.0:
        return max(1, min(8, 16384 // sl))
    return max(1, min(4, 8192 // sl))


def _maybe_clear_cuda(dev: torch.device, *, min_free_gib: float = 8.0) -> None:
    if dev.type != "cuda":
        return
    if _free_vram_bytes(dev) < int(min_free_gib * (1 << 30)):
        gc.collect()
        torch.cuda.empty_cache()


def _common_prefix_len_str(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _common_prefix_len_ids(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _tool_call_anchor(msg: dict[str, Any]) -> str:
    """Extract a short literal anchor string from OpenAI/HF ``tool_calls`` or ``function_call`` for fallback span alignment."""
    tc = msg.get("tool_calls")
    if isinstance(tc, list):
        for item in tc:
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
                return fn["name"].strip()
            if isinstance(item.get("name"), str) and item["name"].strip():
                return item["name"].strip()
    fc = msg.get("function_call")
    if isinstance(fc, dict) and isinstance(fc.get("name"), str) and fc["name"].strip():
        return fc["name"].strip()
    return ""


def _find_assistant_token_spans(
    msgs: list[dict[str, Any]],
    tok: Any,
    full_str: str,
    full_ids: list[int],
    *,
    enable_thinking: bool | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> list[tuple[int, int]]:
    """Locate ``[tok_start, tok_end)`` token spans of assistant turns inside ``full_ids``.

    Aligns against ``apply_chat_template(..., add_generation_prompt=True, enable_thinking=...)``
    when available, with turn-ordered cursor advancement and content/reasoning/tool-call fallback
    for thinking templates (including templates that strip reasoning from historical turns) or
    custom/stub tokenizers.
    """
    norm_msgs = _merge_leading_system_messages(msgs)
    want_thinking = _has_reasoning_trace(norm_msgs) if enable_thinking is None else bool(enable_thinking)
    char_spans: list[tuple[int, int]] = []
    n_full = len(full_str)
    cursor = 0

    for i, msg in enumerate(norm_msgs):
        role = str(msg.get("role", "")).strip().lower()
        if role != "assistant":
            # Advance cursor past non-assistant turns so short assistant replies (e.g. "YES")
            # can never accidentally match identical text inside a preceding user/system prompt.
            non_asst = str(msg.get("content", "")).strip()
            if non_asst:
                pos_na = full_str.find(non_asst, cursor)
                if pos_na >= 0:
                    cursor = pos_na + len(non_asst)
            continue
        content = str(msg.get("content", ""))
        content_s = content.strip()
        rc = str(msg.get("reasoning_content", ""))
        rc_s = rc.strip()
        tc_anchor = _tool_call_anchor(msg)
        has_tc = bool(msg.get("tool_calls") or msg.get("function_call"))
        if not content_s and not rc_s and not has_tc:
            continue

        # Candidate anchors in display order: reasoning (if retained by template), content, tool_call name.
        anchor = rc if rc_s else (content if content_s else tc_anchor)
        anchor_s = rc_s if rc_s else (content_s if content_s else tc_anchor)

        before_str = _render_chat_messages(norm_msgs[:i], tok, enable_thinking=want_thinking, tools=tools) if i > 0 else ""
        after_str = _render_chat_messages(norm_msgs[: i + 1], tok, enable_thinking=want_thinking, tools=tools)

        c_start: int | None = None
        c_end: int | None = None

        if after_str and full_str.startswith(after_str) and after_str.startswith(before_str):
            c_end = len(after_str)
            gen_str = (
                _apply_chat_template_safe(
                    tok,
                    norm_msgs[:i],
                    add_generation_prompt=True,
                    enable_thinking=want_thinking,
                    tools=tools,
                )
                if i > 0
                else None
            )
            if gen_str is not None and after_str.startswith(gen_str) and len(gen_str) < c_end:
                c_start = len(gen_str)
            else:
                idx = after_str.find(anchor, len(before_str)) if anchor else -1
                if idx < 0 and anchor_s and anchor_s != anchor:
                    idx = after_str.find(anchor_s, len(before_str))
                if idx < 0 and content_s and content_s != anchor_s:
                    idx = after_str.find(content_s, len(before_str))
                if idx >= len(before_str):
                    c_start = idx
                elif gen_str is not None:
                    lcp = _common_prefix_len_str(gen_str, after_str)
                    if len(before_str) < lcp < c_end:
                        c_start = lcp
                if c_start is None:
                    c_start = len(before_str)
        else:
            # Fallback when template alters earlier turns in multi-turn conversations (e.g. stripping
            # <think>/reasoning_content from historical assistant turns).
            # Bound search before the next non-assistant turn's content when visible to avoid skipping a turn.
            next_bound = n_full
            for j in range(i + 1, len(norm_msgs)):
                nxt_txt = str(norm_msgs[j].get("content", "")).strip()
                if nxt_txt:
                    nb = full_str.find(nxt_txt, cursor)
                    if nb >= 0:
                        next_bound = nb
                        break

            def _find_in_window(needle: str, start_at: int) -> int:
                if not needle:
                    return -1
                return full_str.find(needle, start_at, next_bound)

            rc_idx = _find_in_window(rc, cursor) if rc_s else -1
            if rc_idx < 0 and rc_s and rc_s != rc:
                rc_idx = _find_in_window(rc_s, cursor)

            c_idx = -1
            c_len = 0
            if content_s:
                search_from = (rc_idx + len(rc_s)) if rc_idx >= 0 else cursor
                c_idx = _find_in_window(content, search_from)
                c_len = len(content)
                if c_idx < 0 and content_s != content:
                    c_idx = _find_in_window(content_s, search_from)
                    c_len = len(content_s)

            tc_idx = -1
            if tc_anchor:
                search_from = max(cursor, (c_idx + c_len) if c_idx >= 0 else (rc_idx + len(rc_s) if rc_idx >= 0 else cursor))
                tc_idx = _find_in_window(tc_anchor, search_from)

            starts = [p for p in (rc_idx, c_idx, tc_idx) if p >= 0]
            if starts:
                c_start = min(starts)
                end_candidates = []
                if rc_idx >= 0:
                    end_candidates.append(rc_idx + len(rc_s))
                if c_idx >= 0:
                    end_candidates.append(c_idx + c_len)
                if tc_idx >= 0:
                    end_candidates.append(min(next_bound, tc_idx + len(tc_anchor)))
                c_end = min(n_full, max(end_candidates))

        if c_start is not None and c_end is not None and c_end > c_start:
            char_spans.append((c_start, c_end))
            cursor = max(cursor, c_end)

    tok_spans: list[tuple[int, int]] = []
    n_ids = len(full_ids)
    for c_start, c_end in char_spans:
        p_start = _encode_tokens(tok, full_str[:c_start]) if c_start > 0 else []
        t_start = _common_prefix_len_ids(full_ids, p_start)
        if c_end >= n_full:
            t_end = n_ids
        else:
            p_end = _encode_tokens(tok, full_str[:c_end])
            t_end = _common_prefix_len_ids(full_ids, p_end)
            if t_end <= t_start:
                t_end = min(n_ids, len(p_end))
        if t_end > t_start:
            tok_spans.append((t_start, t_end))
    return tok_spans


def _resolve_pad_token_id(tok: Any) -> int:
    for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
        raw = getattr(tok, attr, None)
        if isinstance(raw, (list, tuple)):
            raw = raw[0] if raw else None
        if raw is not None:
            try:
                val = int(raw)
                if val >= 0:
                    return val
            except (TypeError, ValueError):
                pass
    return 0


def _load_eval_tokens(
    text_specs: list[str],
    model_dir: Path,
    *,
    max_rows: int,
    seq_len: int,
    domain_weights: str | dict[str, float] | None = None,
    score_tokens: str = "auto",
    trust_remote_code: bool = False,
    tokenizer: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Load held-out evaluation token IDs ``[rows, seq_len]`` plus ``(valid_mask, score_mask, info)``.

    For JSONL / chat / text / HF dataset inputs, each row contains at most ONE single document
    (never concatenating unrelated documents across boundaries) with right-padding excluded via
    ``valid_mask`` and optional assistant-turn selection via ``score_mask``.
    Bare ``.pt`` tensors and pre-packed directories remain backward-compatible (all tokens scored).
    """
    if not text_specs:
        raise EvalError(
            "No held-out evaluation text specified. Pass --text FILE.jsonl, --text packed_dir/, "
            "or --text hf:Salesforce/wikitext:wikitext-2-raw-v1:test."
        )
    if int(max_rows) < 1:
        raise EvalError(f"--rows must be >= 1, got {max_rows}")
    if int(seq_len) < 2:
        raise EvalError(f"--seq-len must be >= 2 for next-token evaluation, got {seq_len}")
    score_mode = str(score_tokens).strip().lower()
    if score_mode not in SCORE_TOKEN_MODES:
        raise EvalError(f"Unsupported --score-tokens mode {score_tokens!r}: expected one of {SCORE_TOKEN_MODES}")

    # Fast path: single bare .pt token tensor or pre-packed calibration/eval directory
    if len(text_specs) == 1:
        p = Path(text_specs[0])
        if p.is_file() and p.suffix == ".pt":
            if score_mode == "assistant":
                raise EvalError(
                    f"--score-tokens assistant cannot be used with a bare token tensor ({p}) that has no chat turn metadata"
                )
            ids = torch.load(p, weights_only=True)
            if not isinstance(ids, torch.Tensor) or ids.dim() != 2:
                raise EvalError(f"--text {p}: expected 2D int64 token tensor [rows, seq_len]")
            ids = ids.to(torch.int64).contiguous()
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            ids_sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
            if domain_weights is not None:
                raise EvalError(f"--domain-weights cannot be used with a bare token tensor ({p}) that has no domain tags")
            trimmed, info = _trim_tokens(
                ids,
                max_rows=max_rows,
                seq_len=seq_len,
                source=str(p),
                sha256=sha,
                ids_sha256=ids_sha,
                score_tokens_mode=score_mode,
            )
            full_mask = torch.ones((trimmed.shape[0], trimmed.shape[1] - 1), dtype=torch.bool)
            return trimmed, full_mask, full_mask.clone(), info
        if p.is_dir() and (p / "tokens.pt").is_file():
            if score_mode == "assistant":
                raise EvalError(
                    f"--score-tokens assistant cannot be used with pre-packed directory ({p}) that has no chat turn metadata"
                )
            tok_file = p / "tokens.pt"
            ids = torch.load(tok_file, weights_only=True).to(torch.int64).contiguous()
            sha = hashlib.sha256(tok_file.read_bytes()).hexdigest()
            ids_sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
            row_cats = None
            man_path = p / "manifest.json"
            if man_path.is_file():
                try:
                    man = json.loads(man_path.read_text(encoding="utf-8"))
                    rc = man.get("row_categories")
                    if isinstance(rc, list) and len(rc) >= int(ids.shape[0]):
                        row_cats = [str(c) for c in rc[: int(ids.shape[0])]]
                except Exception:
                    row_cats = None
            if domain_weights is not None:
                if row_cats is None:
                    raise EvalError(
                        f"--domain-weights requested on packed directory {p}, but manifest.json has no row_categories"
                    )
                try:
                    w_parsed = parse_domain_weights(domain_weights)
                    by_cat_idx: dict[str, list[int]] = {}
                    for idx_r, c_r in enumerate(row_cats):
                        by_cat_idx.setdefault(c_r, []).append(idx_r)
                    avail = {c: len(idxs) for c, idxs in by_cat_idx.items()}
                    take = _allocate_counts(avail, min(int(max_rows), int(ids.shape[0])), w_parsed)
                except IngestError as e:
                    raise EvalError(str(e)) from None
                picked: list[int] = []
                for c_r in sorted(take):
                    picked.extend(by_cat_idx[c_r][: take[c_r]])
                picked.sort()
                ids = ids[picked].contiguous()
                row_cats = [row_cats[i] for i in picked]
            trimmed, info = _trim_tokens(
                ids,
                max_rows=max_rows,
                seq_len=seq_len,
                source=str(p),
                sha256=sha,
                ids_sha256=ids_sha,
                row_categories=row_cats,
                score_tokens_mode=score_mode,
            )
            full_mask = torch.ones((trimmed.shape[0], trimmed.shape[1] - 1), dtype=torch.bool)
            return trimmed, full_mask, full_mask.clone(), info

    # Auto-balance rows evenly across categories when >= 2 explicitly named domains are passed (never dropping unnamed sources!)
    try:
        parsed = parse_text_specs(text_specs)
    except IngestError as e:
        raise EvalError(f"Failed to parse evaluation text specs: {e}") from None

    eff_weights = domain_weights
    if eff_weights is None:
        named = list(dict.fromkeys(cat for cat, _ in parsed if cat is not None))
        if len(named) >= 2:
            all_cats = list(dict.fromkeys((cat or "general") for cat, _ in parsed))
            eff_weights = {c: 1.0 for c in all_cats}

    try:
        weights = parse_domain_weights(eff_weights)
        src_meta, plan_items = _fingerprint_sources(parsed)
        tok = tokenizer if tokenizer is not None else _load_tokenizer(model_dir, trust_remote_code=trust_remote_code)
        max_chars_src = max(64 << 20, int(max_rows) * int(seq_len) * 16)
        docs = _load_plan_structured_documents(plan_items, max_chars_per_source=max_chars_src)
    except IngestError as e:
        raise EvalError(f"Failed to ingest evaluation text: {e}") from None

    pad_id = _resolve_pad_token_id(tok)

    # Group single documents by category; NEVER concatenate unrelated documents into the same eval row.
    by_cat: dict[str, list[tuple[list[dict[str, Any]] | None, str, list[dict[str, Any]] | None]]] = {}
    for cat, msgs, plain, tools in docs:
        by_cat.setdefault(cat, []).append((msgs, plain, tools))

    # Balance rows equally across surviving categories when a single multi-category file (e.g. JSONL
    # with embedded "category" tags) is evaluated without explicit --domain-weights, matching bundled
    # default_eval and multi-file cat=path inputs instead of skewing by raw character length.
    auto_equal_cats = weights is None and len(by_cat) >= 2

    cat_chars: dict[str, int] = {}
    for cat, items in by_cat.items():
        cat_chars[cat] = sum(
            sum(_message_char_len(m) for m in msgs) if msgs is not None else len(plain)
            for msgs, plain, _tools in items
        )
    tot_chars = max(1, sum(cat_chars.values()))
    rng = random.Random(0)

    rows_by_cat: dict[str, list[tuple[list[int], list[tuple[int, int]], bool, bool]]] = {}
    any_capped_unweighted = False
    skipped_no_asst = 0

    for cat in sorted(by_cat):
        cat_docs = by_cat[cat]
        if len(by_cat) == 1 or weights is not None or auto_equal_cats:
            cap_c = int(max_rows)
        else:
            share = float(cat_chars[cat]) / float(tot_chars)
            cap_c = min(int(max_rows), max(1, int(math.ceil(int(max_rows) * share * 1.5)) + 16))
        order = list(range(len(cat_docs)))
        rng.shuffle(order)
        picked_cat: list[tuple[list[int], list[tuple[int, int]], bool, bool]] = []
        extra_raw_windows: list[list[list[int]]] = []
        for idx in order:
            msgs, plain, tools = cat_docs[idx]
            if msgs is not None:
                want_thinking = _has_reasoning_trace(msgs)
                full_str = _render_chat_messages(msgs, tok, enable_thinking=want_thinking, tools=tools)
                full_ids = _encode_tokens(tok, full_str)
                has_asst_role = any(str(m.get("role", "")).strip().lower() == "assistant" for m in msgs)
                asst_tok_spans = (
                    _find_assistant_token_spans(
                        msgs, tok, full_str, full_ids, enable_thinking=want_thinking, tools=tools
                    )
                    if (has_asst_role and score_mode != "all")
                    else []
                )
                is_chat = True
            else:
                full_ids = _encode_tokens(tok, plain)
                has_asst_role = False
                asst_tok_spans = []
                is_chat = False

            doc_ids = full_ids[: int(seq_len)]
            doc_len = len(doc_ids)
            if doc_len < 2:
                continue

            asst_pred_spans: list[tuple[int, int]] = []
            for ts, te in asst_tok_spans:
                ps = max(0, ts - 1)
                pe = min(doc_len - 1, te - 1)
                if pe > ps:
                    asst_pred_spans.append((ps, pe))

            if score_mode == "all":
                scored_spans = [(0, doc_len - 1)]
                asst_masked = False
            elif score_mode == "assistant":
                if not asst_pred_spans:
                    skipped_no_asst += 1
                    continue
                scored_spans = asst_pred_spans
                asst_masked = True
            else:  # auto
                if is_chat and has_asst_role:
                    if not asst_pred_spans:
                        skipped_no_asst += 1
                        continue
                    scored_spans = asst_pred_spans
                    asst_masked = True
                else:
                    scored_spans = [(0, doc_len - 1)]
                    asst_masked = False

            picked_cat.append((doc_ids, scored_spans, is_chat, asst_masked))
            # For long continuous raw text documents (e.g., a single user .txt book/article), collect
            # non-overlapping contiguous seq_len windows (never stitching across documents!) in case
            # the file has fewer distinct docs than requested rows.
            if not is_chat and len(full_ids) >= 2 * int(seq_len):
                n_full_w = len(full_ids) // int(seq_len)
                extra_raw_windows.append(
                    [full_ids[k * int(seq_len) : (k + 1) * int(seq_len)] for k in range(1, n_full_w)]
                )
            if len(picked_cat) >= cap_c:
                break

        if len(picked_cat) < cap_c and extra_raw_windows:
            round_idx = 0
            while len(picked_cat) < cap_c:
                progressed = False
                for wins in extra_raw_windows:
                    if round_idx < len(wins):
                        w_ids = wins[round_idx]
                        picked_cat.append((w_ids, [(0, len(w_ids) - 1)], False, False))
                        progressed = True
                        if len(picked_cat) >= cap_c:
                            break
                if not progressed:
                    break
                round_idx += 1

        if weights is None and len(by_cat) > 1 and len(picked_cat) >= cap_c:
            any_capped_unweighted = True
        if picked_cat:
            rows_by_cat[cat] = picked_cat

    avail = {c: len(rs) for c, rs in rows_by_cat.items()}
    total_avail = sum(avail.values())
    if total_avail == 0:
        if score_mode == "assistant" or skipped_no_asst > 0:
            raise EvalError(
                f"Evaluation text produced 0 scoreable documents under --score-tokens {score_mode} "
                f"within --seq-len {seq_len} ({skipped_no_asst} chat document(s) had no assistant tokens within seq_len); "
                "increase --seq-len or pass --score-tokens all."
            )
        raise EvalError(f"Evaluation text sources produced 0 valid documents with >= 2 tokens")

    eff_alloc_weights = weights
    if eff_alloc_weights is None and auto_equal_cats and len(avail) >= 2:
        eff_alloc_weights = {c: 1.0 / float(len(avail)) for c in sorted(avail)}
    elif eff_alloc_weights is None and any_capped_unweighted:
        c_sum = float(sum(cat_chars[c] for c in avail))
        eff_alloc_weights = {c: float(cat_chars[c]) / max(1.0, c_sum) for c in avail}

    try:
        take = _allocate_counts(avail, min(int(max_rows), total_avail), eff_alloc_weights)
    except IngestError as e:
        raise EvalError(str(e)) from None

    selected: list[tuple[str, list[int], list[tuple[int, int]], bool, bool]] = []
    for cat in sorted(take):
        for doc_ids, scored_spans, is_chat, asst_masked in rows_by_cat[cat][: take[cat]]:
            selected.append((cat, doc_ids, scored_spans, is_chat, asst_masked))
    rng.shuffle(selected)

    r = len(selected)
    s = min(int(seq_len), max(len(item[1]) for item in selected))
    ids = torch.full((r, s), pad_id, dtype=torch.int64)
    valid_mask = torch.zeros((r, s - 1), dtype=torch.bool)
    score_mask = torch.zeros((r, s - 1), dtype=torch.bool)
    row_cats: list[str] = []
    n_chat_rows = 0
    n_asst_masked_rows = 0

    for row_i, (cat, doc_ids, scored_spans, is_chat, asst_masked) in enumerate(selected):
        dlen = len(doc_ids)
        ids[row_i, :dlen] = torch.tensor(doc_ids, dtype=torch.int64)
        valid_mask[row_i, : dlen - 1] = True
        for ps, pe in scored_spans:
            score_mask[row_i, ps:pe] = True
        row_cats.append(cat)
        if is_chat:
            n_chat_rows += 1
        if asst_masked:
            n_asst_masked_rows += 1

    if len(src_meta) == 1 and isinstance(src_meta[0].get("sha256"), str):
        sha = str(src_meta[0]["sha256"])
    else:
        sha = hashlib.sha256(json.dumps(src_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    ids_sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    scored_n = int(score_mask.sum().item())
    valid_n = int(valid_mask.sum().item())

    counts: dict[str, int] = {}
    for c in row_cats:
        counts[c] = counts.get(c, 0) + 1

    info: dict = {
        "source": ", ".join(text_specs),
        "rows": r,
        "seq_len": s,
        "tokens_evaluated": scored_n,
        "scored_tokens": scored_n,
        "total_valid_tokens": valid_n,
        "score_tokens_mode": score_mode,
        "unpacked_single_doc": True,
        "chat_rows": n_chat_rows,
        "assistant_masked_rows": n_asst_masked_rows,
        "skipped_no_asst_docs": int(skipped_no_asst),
        "sha256": sha,
        "ids_sha256": ids_sha,
        "trimmed_ids_sha256": ids_sha,
        "row_categories": row_cats,
        "domains": dict(sorted(counts.items())),
    }
    return ids, valid_mask, score_mask, info


def _trim_tokens(
    ids: torch.Tensor,
    *,
    max_rows: int,
    seq_len: int,
    source: str,
    sha256: str,
    ids_sha256: str | None = None,
    row_categories: list[str] | None = None,
    score_tokens_mode: str = "auto",
) -> tuple[torch.Tensor, dict]:
    if ids.dim() != 2 or ids.shape[0] < 1 or ids.shape[1] < 2:
        raise EvalError(
            f"Evaluation tokens from {source!r} must have shape [rows>=1, seq_len>=2], got {tuple(ids.shape)}"
        )
    r = min(int(ids.shape[0]), int(max_rows))
    s = min(int(ids.shape[1]), int(seq_len))
    if s < 2:
        raise EvalError(f"--seq-len must be >= 2 for next-token evaluation, got {s}")
    trimmed = ids[:r, :s].contiguous()
    trimmed_ids_sha = hashlib.sha256(trimmed.numpy().tobytes()).hexdigest()
    n_tok = r * (s - 1)
    info: dict = {
        "source": source,
        "rows": r,
        "seq_len": s,
        "tokens_evaluated": n_tok,
        "scored_tokens": n_tok,
        "total_valid_tokens": n_tok,
        "score_tokens_mode": score_tokens_mode,
        "unpacked_single_doc": False,
        "sha256": sha256,
        "ids_sha256": ids_sha256 or trimmed_ids_sha,
        "trimmed_ids_sha256": trimmed_ids_sha,
    }
    if row_categories is not None:
        cats = [str(c) for c in row_categories[:r]]
        info["row_categories"] = cats
        counts: dict[str, int] = {}
        for c in cats:
            counts[c] = counts.get(c, 0) + 1
        info["domains"] = dict(sorted(counts.items()))
    return trimmed, info


def _check_calib_overlap(
    quant_path: Path,
    text_sha256: str,
    *,
    ids_sha256: str | None = None,
    trimmed_ids_sha256: str | None = None,
    hx_meta: dict | None = None,
) -> bool:
    """Return True if the eval text hash matches the checkpoint's recorded calibration text hash."""
    eval_hashes = {h for h in (text_sha256, ids_sha256, trimmed_ids_sha256) if isinstance(h, str) and h}
    if isinstance(hx_meta, dict):
        for txt_node in (
            hx_meta.get("text"),
            (hx_meta.get("signature_inputs") or {}).get("text") if isinstance(hx_meta.get("signature_inputs"), dict) else None,
        ):
            if isinstance(txt_node, dict):
                for key in ("ids_sha256", "base_ids_sha256", "file_sha256", "sha256"):
                    val = txt_node.get(key)
                    if isinstance(val, str) and val in eval_hashes:
                        return True
    stats_candidates = [quant_path.parent / "fitq_stats.json"]
    for cand in stats_candidates:
        if cand.is_file():
            try:
                st = json.loads(cand.read_text(encoding="utf-8"))
                sig = st.get("signature_inputs") or {}
                txt = sig.get("text") or {}
                if isinstance(txt, dict):
                    for key in ("ids_sha256", "base_ids_sha256", "file_sha256", "sha256"):
                        val = txt.get(key)
                        if isinstance(val, str) and val in eval_hashes:
                            return True
            except Exception:
                pass
    return False


def quantize_activation_a8(x: torch.Tensor, U: RHT) -> tuple[torch.Tensor, torch.Tensor]:
    """FORMAT.md §9.2 per-token symmetric INT8 activation quantization in the input-rotated basis.

    Returns ``(a_fp32, scale_fp32)`` where ``a_fp32`` holds exact integer values in ``[-127, 127]``
    and ``scale_fp32 = amax / 127`` has shape ``[..., 1]``.
    """
    if U.signs.device != x.device:
        U.to(x.device)
    x_rot = U.fwd(x.float())
    amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    s_inv = 127.0 / amax
    a = torch.round(x_rot * s_inv).clamp(-127.0, 127.0)
    return a, amax / 127.0


def _input_rht(hx: HxFile, tname: str, device) -> RHT | None:
    """Return input RHT ``U`` for a packed/plain8 record with ``rot_in > 1``, else None (A16 route)."""
    e = hx.entry(tname)
    if e["kind"] not in MATRIX_KINDS or int(e.get("rot_in", 1)) <= 1:
        return None
    return RHT.from_signs(hx.signs(e["sign_in"]), int(e["rot_in"]), device=device)


def _weight_in_rotated(hx: HxFile, tname: str) -> torch.Tensor:
    """FORMAT.md §9.2 step 1: ``W_c = V^T W~ = W U^T`` (input-rotated basis, fp32 on ``hx.device``)."""
    e = hx.entry(tname)
    N, K = e["shape"]
    U_id = rht_from_signs(K, 1, None, hx.device)
    neg = unpack_signs(hx._raw(tname, "out_signs"), N, tname) if int(e["rot_out"]) > 1 else None
    if N * K <= ROW_CHUNK_ABOVE:
        Wr = hx.rotated(tname, device=hx.device)
        V = rht_from_signs(N, int(e["rot_out"]), neg, hx.device)
        return unrotate_weight(Wr, U_id, V)
    Wr = hx.rotated(tname)
    out = torch.empty(N, K, dtype=torch.float32, device=hx.device)
    step = max(ROW_CHUNK, int(e["rot_out"]))
    for a in range(0, N, step):
        b = min(N, a + step)
        V = rht_from_signs(b - a, int(e["rot_out"]), neg[a:b] if neg is not None else None, hx.device)
        out[a:b] = unrotate_weight(Wr[a:b].to(hx.device), U_id, V)
    return out


def _a8_matmul_hilo(a: torch.Tensor, w_hi: torch.Tensor, w_lo: torch.Tensor | None, scale: torch.Tensor) -> torch.Tensor:
    """FORMAT.md §9.2 exact A8 matmul: ``(fl32(a @ hi^T) + fl32(a @ lo^T)) * scale`` (fp32 output before rescale)."""
    from fitq.convert.runtime.compat import mm_f32
    if w_lo is not None:
        if a.is_cuda and w_hi.dtype == torch.bfloat16:
            a2 = a.reshape(-1, a.shape[-1]).to(torch.bfloat16)
            y2 = mm_f32(a2, w_hi.T) + mm_f32(a2, w_lo.T)
            return y2.reshape(*a.shape[:-1], w_hi.shape[0]) * scale
        return (F.linear(a, w_hi.float()) + F.linear(a, w_lo.float())) * scale
    if a.is_cuda and w_hi.dtype == torch.bfloat16:
        a2 = a.reshape(-1, a.shape[-1]).to(torch.bfloat16)
        y2 = mm_f32(a2, w_hi.T)
        return y2.reshape(*a.shape[:-1], w_hi.shape[0]) * scale
    return F.linear(a.to(w_hi.dtype), w_hi).float() * scale


def _bind_a8_linear(mod: nn.Module, U: RHT, w_lo: torch.Tensor | None = None) -> None:
    """Bind FORMAT.md §9.2 A8 forward onto an ``nn.Linear`` (weight already in input-rotated basis ``W_c``)."""
    if w_lo is not None:
        mod.register_buffer("_fitq_w_lo", w_lo, persistent=False)

    def _fwd(self, x: torch.Tensor) -> torch.Tensor:
        a, scale = quantize_activation_a8(x, U)
        y = _a8_matmul_hilo(a, self.weight, getattr(self, "_fitq_w_lo", None), scale)
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(x.dtype)

    mod.forward = types.MethodType(_fwd, mod)


def _attach_a8_input_hook(mod: nn.Module, U: RHT) -> None:
    """Attach equivalent A8 input quantization pre-hook for custom ``nn.Linear`` subclasses (original-basis weight)."""
    def _pre(_m, args):
        x = args[0]
        a, scale = quantize_activation_a8(x, U)
        x_q = U.inv(a * scale).to(x.dtype)
        return (x_q, *args[1:])

    mod.register_forward_pre_hook(_pre)


def _bind_a8_experts(
    ex_mod: nn.Module,
    u_gu_list: list[RHT | None],
    u_dn_list: list[RHT | None],
    shared_u_gu: RHT | None,
    *,
    gu_lo: torch.Tensor | None = None,
    dn_lo: torch.Tensor | None = None,
) -> None:
    """Bind FORMAT.md §9.2 A8 forward onto a fused MoE experts module (supports gated SiLU, ReLU², post_expert_norm)."""
    if gu_lo is not None:
        ex_mod.register_buffer("_fitq_gu_lo", gu_lo, persistent=False)
    if dn_lo is not None:
        ex_mod.register_buffer("_fitq_dn_lo", dn_lo, persistent=False)

    def _fwd(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        dev = hidden_states.device
        T, K = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        tok = order // K
        wts = top_k_weights.reshape(-1)[order].float()
        out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=dev)
        if shared_u_gu is not None and shared_u_gu.signs.device != dev:
            shared_u_gu.to(dev)
        shared_a, shared_s = (
            quantize_activation_a8(hidden_states, shared_u_gu) if shared_u_gu is not None else (None, None)
        )
        has_gate = hasattr(self, "_apply_gate")
        has_post_norm = hasattr(self, "post_expert_norm")
        gu_lo_buf = getattr(self, "_fitq_gu_lo", None)
        dn_lo_buf = getattr(self, "_fitq_dn_lo", None)
        a0 = 0
        for e, c in enumerate(counts[: self.num_experts]):
            if not c:
                continue
            t = tok[a0 : a0 + c]
            w_gu = self.gate_up_proj[e]
            if w_gu.device != dev:
                w_gu = w_gu.to(dev)
            u_gu = u_gu_list[e]
            if u_gu is not None:
                if shared_a is not None:
                    a_gu, s_gu = shared_a[t], shared_s[t]
                else:
                    if u_gu.signs.device != dev:
                        u_gu.to(dev)
                    a_gu, s_gu = quantize_activation_a8(hidden_states[t], u_gu)
                w_gu_lo = gu_lo_buf[e] if gu_lo_buf is not None else None
                if w_gu_lo is not None and w_gu_lo.device != dev:
                    w_gu_lo = w_gu_lo.to(dev)
                gu = _a8_matmul_hilo(a_gu, w_gu, w_gu_lo, s_gu).to(hidden_states.dtype)
            else:
                gu = F.linear(hidden_states[t], w_gu)
            if has_gate:
                h = self._apply_gate(gu)
            else:
                g, u = gu.chunk(2, -1)
                h = self.act_fn(g) * u
            w_dn = self.down_proj[e]
            if w_dn.device != dev:
                w_dn = w_dn.to(dev)
            u_dn = u_dn_list[e]
            if u_dn is not None:
                if u_dn.signs.device != dev:
                    u_dn.to(dev)
                a_dn, s_dn = quantize_activation_a8(h, u_dn)
                w_dn_lo = dn_lo_buf[e] if dn_lo_buf is not None else None
                if w_dn_lo is not None and w_dn_lo.device != dev:
                    w_dn_lo = w_dn_lo.to(dev)
                y = _a8_matmul_hilo(a_dn, w_dn, w_dn_lo, s_dn).to(hidden_states.dtype)
            else:
                y = F.linear(h, w_dn)
            if has_post_norm:
                y = self.post_expert_norm(y, e)
            out.index_add_(0, t, y.float() * wts[a0 : a0 + c, None])
            a0 += c
        return out.to(hidden_states.dtype)

    ex_mod.forward = types.MethodType(_fwd, ex_mod)


def _decode_packed_batch(
    hx: HxFile,
    items: list[tuple[int, str]],
    *,
    device: torch.device,
    chunk: int = 32,
):
    """Yield ``(e, tname, Wr)`` for packed experts sharing ``(code, N, K, V, centre, unit)`` decoded in GPU batches."""
    if not items:
        return
    e0 = hx.entry(items[0][1])
    N, K = int(e0["shape"][0]), int(e0["shape"][1])
    L, kS, V = int(e0["L"]), int(e0["kS"]), int(e0["V"])
    centre, unit = float(e0["centre"]), float(e0["unit"])
    cc = hx._cc(e0["code"], V=V, centre=centre)
    c32 = torch.tensor(centre, dtype=torch.float32, device=device)
    u32 = torch.tensor(unit, dtype=torch.float32, device=device)
    for start in range(0, len(items), chunk):
        sub = items[start : start + chunk]
        M = len(sub)
        raw_all = np.concatenate([hx._raw(tn, "streams").view("<u4") for _, tn in sub])
        s_all = torch.stack([hx._fp16(tn, "s_row") for _, tn in sub], dim=0).to(device).float().unsqueeze(-1)
        if cc.pm.is_split:
            st = split_streams_to_states(raw_all, cc, M * N, K, sub[0][1], device=device)
        else:
            st = streams_to_states(raw_all, L, kS, V, M * N, K, device=device)
        q = untile(cc.qbytes_cpu(st)).reshape(M, N, K)
        Wr = ((q.float() - c32) * u32) * s_all
        del st, q, s_all
        for idx, (e_idx, tn) in enumerate(sub):
            yield e_idx, tn, Wr[idx]
        del Wr


def _apply_hx_layer(
    arch,
    layer,
    layer_idx: int,
    hx: HxFile,
    lin_names: dict,
    *,
    activation: str = "a8",
    skipped_tables: list[str] | None = None,
) -> tuple[int, int]:
    """Overwrite quantized weights in decoder ``layer`` from ``hx``.

    Under ``activation="a8"`` (FORMAT.md §9.2), rotated packed/plain8 matrices (``rot_in > 1``)
    are loaded in their input-rotated basis ``W_c`` (with exact BF16 ``hi/lo`` split when running
    in BF16) and paired with per-token rotated INT8 activation quantization.
    Returns ``(tensors_applied, a8_matrices_bound)``.
    """
    params = dict(layer.named_parameters())
    modules = dict(layer.named_modules())
    renames = (arch.st.arch.get("checkpoint_renames") or {}) if hasattr(arch, "st") else {}
    ckpt_local = (arch.st.arch.get("checkpoint_local") or {}) if hasattr(arch, "st") else {}
    ckpt_local_inv = {v: k for k, v in ckpt_local.items()}
    use_a8 = activation == "a8"
    applied = 0
    a8_bound = 0

    for (li, short_name), tname in sorted(lin_names.items()):
        if li != layer_idx:
            continue
        if hx.entry(tname).get("role") == "table":
            # Host-side n-gram tables (PLE / Engram) are gathered on host via ple_cache, not layer parameters
            if skipped_tables is not None and tname not in skipped_tables:
                skipped_tables.append(tname)
            continue
        candidates = [f"{short_name}.weight", short_name]
        if short_name in ckpt_local_inv:
            mod_name = ckpt_local_inv[short_name]
            candidates.extend([f"{mod_name}.weight", mod_name])
        for a, b in renames.items():
            if a in f"{short_name}.weight":
                renamed_w = f"{short_name}.weight".replace(a, b)
                candidates.append(renamed_w)
                if renamed_w.endswith(".weight"):
                    candidates.append(renamed_w[: -len(".weight")])
            if a in short_name:
                renamed = short_name.replace(a, b)
                candidates.extend([f"{renamed}.weight", renamed])
        target_key = next((c for c in candidates if c in params), None)
        if target_key is None:
            raise EvalError(
                f"Layer {layer_idx}: quantized tensor {tname!r} (short={short_name!r}) "
                f"does not match any parameter on {type(layer).__name__}"
            )
        p = params[target_key]
        mod_path = target_key[: -len(".weight")] if target_key.endswith(".weight") else target_key
        mod = modules.get(mod_path)
        u_in = _input_rht(hx, tname, p.device) if use_a8 else None
        if u_in is not None and type(mod) is nn.Linear:
            w = _weight_in_rotated(hx, tname)
            if tuple(w.shape) != tuple(p.shape):
                raise EvalError(
                    f"Layer {layer_idx}: shape mismatch for {tname!r}: FITQ {tuple(w.shape)} != model {tuple(p.shape)}"
                )
            w_hi = w.to(device=p.device, dtype=p.dtype)
            w_lo = (w.to(device=p.device, dtype=torch.float32) - w_hi.float()).to(torch.bfloat16) if p.dtype == torch.bfloat16 else None
            p.data.copy_(w_hi)
            _bind_a8_linear(mod, u_in, w_lo=w_lo)
            a8_bound += 1
        else:
            w = hx.weight(tname)
            if tuple(w.shape) != tuple(p.shape):
                raise EvalError(
                    f"Layer {layer_idx}: shape mismatch for {tname!r}: FITQ {tuple(w.shape)} != model {tuple(p.shape)}"
                )
            p.data.copy_(w.to(device=p.device, dtype=p.dtype))
            if u_in is not None and isinstance(mod, nn.Module):
                _attach_a8_input_hook(mod, u_in)
                a8_bound += 1
        applied += 1

    ex_map = hx._experts.get(layer_idx)
    if ex_map is not None:
        ex_mod = arch.experts(layer)
        if ex_mod is None:
            raise EvalError(f"Layer {layer_idx}: FITQ file contains routed experts but model layer has none")
        E = len(ex_map)
        p_gu = ex_mod.gate_up_proj
        p_dn = ex_mod.down_proj
        # When experts are CPU-offloaded (--offload-experts), p_gu/p_dn live on CPU while hidden_states run on arch.dev.
        # Keep A8 input RHTs (shared_u_gu / u_gu_list / u_dn_list) on the execution device, not p_all.device!
        raw_exec_dev = getattr(arch, "dev", None)
        exec_dev = torch.device(raw_exec_dev) if raw_exec_dev is not None else p_gu.device
        gu_lo = torch.zeros_like(p_gu.data) if (use_a8 and p_gu.dtype == torch.bfloat16) else None
        dn_lo = torch.zeros_like(p_dn.data) if (use_a8 and p_dn.dtype == torch.bfloat16) else None
        u_gu_list: list[RHT | None] = [None] * E
        u_dn_list: list[RHT | None] = [None] * E
        u_cache: dict[tuple[str, int, str], RHT] = {}
        u_id_cache: dict[tuple[int, str], RHT] = {}
        gu_keys: set[tuple[str, int, str] | None] = set()
        any_ex_a8 = False

        def _get_u_id(k_dim: int, dev_: torch.device) -> RHT:
            id_key = (k_dim, str(dev_))
            u0 = u_id_cache.get(id_key)
            if u0 is None:
                u0 = rht_from_signs(k_dim, 1, None, dev_)
                u_id_cache[id_key] = u0
            return u0

        def _get_u_in(ent_: dict, dev_: torch.device) -> tuple[tuple[str, int, str], RHT]:
            rot_in_ = int(ent_["rot_in"])
            ckey_ = (str(ent_["sign_in"]), rot_in_, str(dev_))
            u_obj_ = u_cache.get(ckey_)
            if u_obj_ is None:
                u_obj_ = RHT.from_signs(hx.signs(ent_["sign_in"]), rot_in_, device=dev_)
                u_cache[ckey_] = u_obj_
            return ckey_, u_obj_

        def _store_expert(
            e_idx: int,
            kind_: str,
            w_e: torch.Tensor,
            p_all: torch.nn.Parameter,
            lo_all: torch.Tensor | None,
            is_a8_ex: bool,
        ) -> None:
            nonlocal applied
            if tuple(w_e.shape) != tuple(p_all.shape[1:]):
                raise EvalError(
                    f"Layer {layer_idx}: expert {e_idx} {kind_} shape mismatch: "
                    f"FITQ {tuple(w_e.shape)} != model {tuple(p_all.shape[1:])}"
                )
            w_hi_e = w_e.to(device=p_all.device, dtype=p_all.dtype)
            p_all.data[e_idx].copy_(w_hi_e)
            if lo_all is not None and is_a8_ex:
                lo_all[e_idx].copy_(
                    (w_e.to(device=p_all.device, dtype=torch.float32) - w_hi_e.float()).to(torch.bfloat16)
                )
            applied += 1

        for kind, p_all, lo_all, u_list, is_gu in (
            ("gate_up", p_gu, gu_lo, u_gu_list, True),
            ("down", p_dn, dn_lo, u_dn_list, False),
        ):
            packed_groups: dict[tuple, list[tuple[int, str]]] = {}
            other_items: list[tuple[int, str]] = []
            for e in range(E):
                tn = ex_map[e][kind]
                ent = hx.entry(tn)
                N_e, K_e = int(ent["shape"][0]), int(ent["shape"][1])
                if p_all.device.type == "cuda" and ent["kind"] == "packed" and N_e * K_e <= ROW_CHUNK_ABOVE:
                    gkey = (str(ent["code"]), N_e, K_e, int(ent["V"]), float(ent["centre"]), float(ent["unit"]))
                    packed_groups.setdefault(gkey, []).append((e, tn))
                else:
                    other_items.append((e, tn))

            for items in packed_groups.values():
                for e, tn, Wr in _decode_packed_batch(hx, items, device=p_all.device):
                    ent = hx.entry(tn)
                    N_e, K_e = int(ent["shape"][0]), int(ent["shape"][1])
                    rot_in = int(ent.get("rot_in", 1))
                    rot_out = int(ent.get("rot_out", 1))
                    neg = unpack_signs(hx._raw(tn, "out_signs"), N_e, tn) if rot_out > 1 else None
                    V = rht_from_signs(N_e, rot_out, neg, p_all.device)
                    if use_a8 and rot_in > 1:
                        ckey, u_obj = _get_u_in(ent, exec_dev)
                        w_e = unrotate_weight(Wr, _get_u_id(K_e, p_all.device), V)
                        u_list[e] = u_obj
                        if is_gu:
                            gu_keys.add(ckey)
                        any_ex_a8 = True
                        a8_bound += 1
                        _store_expert(e, kind, w_e, p_all, lo_all, True)
                    else:
                        if rot_in > 1:
                            _, u_obj = _get_u_in(ent, p_all.device)
                            U = u_obj
                        else:
                            U = _get_u_id(K_e, p_all.device)
                        w_e = unrotate_weight(Wr, U, V)
                        if is_gu:
                            gu_keys.add(None)
                        _store_expert(e, kind, w_e, p_all, lo_all, False)

            for e, tn in other_items:
                ent = hx.entry(tn)
                rot_in = int(ent.get("rot_in", 1))
                if use_a8 and ent["kind"] in MATRIX_KINDS and rot_in > 1:
                    ckey, u_obj = _get_u_in(ent, exec_dev)
                    w_e = _weight_in_rotated(hx, tn)
                    u_list[e] = u_obj
                    if is_gu:
                        gu_keys.add(ckey)
                    any_ex_a8 = True
                    a8_bound += 1
                    _store_expert(e, kind, w_e, p_all, lo_all, True)
                else:
                    w_e = hx.weight(tn)
                    if is_gu:
                        gu_keys.add(None)
                    _store_expert(e, kind, w_e, p_all, lo_all, False)

        if use_a8 and any_ex_a8:
            only_key = next(iter(gu_keys)) if len(gu_keys) == 1 else None
            shared_u_gu = u_cache[only_key] if only_key is not None else None
            _bind_a8_experts(ex_mod, u_gu_list, u_dn_list, shared_u_gu, gu_lo=gu_lo, dn_lo=dn_lo)

    return applied, a8_bound


def _run_batched_embed(arch, ids: torch.Tensor, batch_size: int) -> torch.Tensor:
    out: torch.Tensor | None = None
    n = int(ids.shape[0])
    for i in range(0, n, batch_size):
        yb = arch.embed(ids[i : i + batch_size]).cpu()
        if out is None:
            out = torch.empty((n, *yb.shape[1:]), dtype=yb.dtype, device="cpu")
        out[i : i + yb.shape[0]].copy_(yb)
    assert out is not None
    return out


def _loop_cache_budget_bytes() -> int:
    """Host-RAM budget for caching repeated physical layers on looped architectures (max 32 GiB or 35% available)."""
    if os.environ.get("FITQ_EVAL_NO_LOOP_CACHE", "").strip() == "1":
        return 0
    avail = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    avail = int(ln.split()[1]) * 1024
                    break
    except OSError:
        pass
    if avail <= 0:
        try:
            avail = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))
        except (AttributeError, OSError, ValueError):
            avail = 0
    return min(32 << 30, int(avail * 0.35)) if avail > 0 else 0


def _module_bytes(mod: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for t in list(mod.parameters()) + list(mod.buffers()):
        if id(t) not in seen:
            seen.add(id(t))
            total += int(t.numel()) * int(t.element_size())
    return total


def _run_batched_layer(
    arch,
    layer,
    layer_idx: int,
    h_buf: torch.Tensor,
    ids: torch.Tensor,
    batch_size: int,
    *,
    app: int | None,
    takes_app: bool,
) -> torch.Tensor:
    """Run ``layer`` over hidden states (GPU-resident when VRAM allows, else CPU) in batches, updating in-place
    when shape/dtype match and automatically halving batch size on CUDA OOM."""
    n = int(h_buf.shape[0])
    store_dev = h_buf.device
    out: torch.Tensor | None = None
    cur_bs = max(1, int(batch_size))
    i = 0
    while i < n:
        j = min(n, i + cur_bs)
        xb = h_buf[i:j] if store_dev == arch.dev else h_buf[i:j].to(arch.dev)
        ib = ids[i:j]
        try:
            if takes_app:
                yb = arch.run_layer(layer, layer_idx, xb, ib, app=app)
            else:
                yb = arch.run_layer(layer, layer_idx, xb, ib)
        except torch.cuda.OutOfMemoryError:
            del xb
            if cur_bs <= 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            torch.cuda.empty_cache()
            continue
        if store_dev != yb.device:
            yb = yb.to(store_dev)
        del xb
        if out is None:
            if yb.shape[1:] == h_buf.shape[1:] and yb.dtype == h_buf.dtype:
                out = h_buf
            else:
                out = torch.empty((n, *yb.shape[1:]), dtype=yb.dtype, device=store_dev)
        out[i:j].copy_(yb)
        del yb
        i = j
    assert out is not None
    return out


def _compute_logit_tensors(
    orig_logits: torch.Tensor,
    quant_logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    hc_threshold: float = 0.90,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute per-token metric tensors on-device (zero per-chunk GPU->CPU syncs).

    Computes both forward KL ``D_KL(P || Q)`` and exact full-vocab reverse KL
    ``D_KL(Q || P)`` from the same ``log_p`` / ``log_q`` tensors with zero extra forward passes.
    When ``mask`` (1D bool ``[T]``) is provided, masked-out positions (``False``) are zeroed and
    excluded from finiteness/non-negativity checks so padded or non-scored tokens cannot corrupt metrics.
    """
    if orig_logits.shape != quant_logits.shape:
        raise EvalError(f"Logit shape mismatch: orig {tuple(orig_logits.shape)} != quant {tuple(quant_logits.shape)}")
    if orig_logits.dim() != 2 or orig_logits.shape[0] == 0:
        raise EvalError(f"Expected non-empty 2D logits [T, V], got {tuple(orig_logits.shape)}")

    m_dev: torch.Tensor | None = None
    if mask is not None:
        m_dev = mask.to(device=orig_logits.device, dtype=torch.bool).reshape(-1)
        if m_dev.shape[0] != orig_logits.shape[0]:
            raise EvalError(f"Mask length {m_dev.shape[0]} != logit rows {orig_logits.shape[0]}")

    if m_dev is not None:
        fin_row = torch.isfinite(orig_logits).all(dim=-1) & torch.isfinite(quant_logits).all(dim=-1)
        fin_ok = torch.where(m_dev, fin_row, torch.ones_like(fin_row)).all()
    else:
        fin_ok = torch.isfinite(orig_logits).all() & torch.isfinite(quant_logits).all()
    log_p = F.log_softmax(orig_logits.float(), dim=-1)
    log_q = F.log_softmax(quant_logits.float(), dim=-1)
    p = log_p.exp()
    q = log_q.exp()

    kl_raw = (p * (log_p - log_q)).sum(dim=-1)
    rev_kl_raw = (q * (log_q - log_p)).sum(dim=-1)
    if m_dev is not None:
        val_ok = (
            torch.isfinite(kl_raw)
            & torch.isfinite(rev_kl_raw)
            & (kl_raw >= -1e-3)
            & (rev_kl_raw >= -1e-3)
        )
        neg_ok = torch.where(m_dev, val_ok, torch.ones_like(m_dev)).all()
    else:
        neg_ok = (
            torch.isfinite(kl_raw).all()
            & torch.isfinite(rev_kl_raw).all()
            & (kl_raw.min() >= -1e-3)
            & (rev_kl_raw.min() >= -1e-3)
        )
    kl_tok = kl_raw.clamp_min(0.0)
    rev_kl_tok = rev_kl_raw.clamp_min(0.0)

    orig_top1_val, orig_top1_idx = p.max(dim=-1)
    quant_top1_idx = log_q.argmax(dim=-1)
    top1_hit_tok = orig_top1_idx == quant_top1_idx

    k5 = min(5, log_q.shape[-1])
    quant_top5_idx = log_q.topk(k5, dim=-1).indices
    top5_hit_tok = (quant_top5_idx == orig_top1_idx.unsqueeze(-1)).any(dim=-1)

    hc_mask = orig_top1_val >= hc_threshold
    hc_flip_tok = hc_mask & (~top1_hit_tok)

    targets = target_ids.to(device=log_p.device, dtype=torch.long)
    nll_orig_tok = -log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    nll_quant_tok = -log_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    if m_dev is not None:
        z_f = torch.zeros_like(kl_tok)
        kl_tok = torch.where(m_dev, kl_tok, z_f)
        rev_kl_tok = torch.where(m_dev, rev_kl_tok, z_f)
        top1_hit_tok = top1_hit_tok & m_dev
        top5_hit_tok = top5_hit_tok & m_dev
        hc_mask = hc_mask & m_dev
        hc_flip_tok = hc_flip_tok & m_dev
        nll_orig_tok = torch.where(m_dev, nll_orig_tok, z_f)
        nll_quant_tok = torch.where(m_dev, nll_quant_tok, z_f)

    return kl_tok, rev_kl_tok, top1_hit_tok, top5_hit_tok, hc_mask, hc_flip_tok, nll_orig_tok, nll_quant_tok, (fin_ok & neg_ok)


def compute_logit_metrics(
    orig_logits: torch.Tensor,
    quant_logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    hc_threshold: float = 0.90,
) -> dict:
    """Compute exact fp32 next-token forward/reverse KL, top-1/top-5 match, high-confidence flips, and NLL sums.

    Args:
        orig_logits:  [T, V] float32 logits from the reference model.
        quant_logits: [T, V] float32 logits from the quantized model.
        target_ids:   [T] int64 ground-truth next token IDs.
    """
    if orig_logits.shape != quant_logits.shape:
        raise EvalError(f"Logit shape mismatch: orig {tuple(orig_logits.shape)} != quant {tuple(quant_logits.shape)}")
    if orig_logits.dim() != 2 or orig_logits.shape[0] == 0:
        raise EvalError(f"Expected non-empty 2D logits [T, V], got {tuple(orig_logits.shape)}")
    if not bool(torch.isfinite(orig_logits).all()):
        raise EvalError("Non-finite (NaN/Inf) logits produced by original model")
    if not bool(torch.isfinite(quant_logits).all()):
        raise EvalError("Non-finite (NaN/Inf) logits produced by quantized model")

    kl_tok, rev_kl_tok, top1_hit_tok, top5_hit_tok, hc_mask, hc_flip_tok, nll_orig_tok, nll_quant_tok, ok = _compute_logit_tensors(
        orig_logits, quant_logits, target_ids, hc_threshold=hc_threshold
    )
    if not bool(ok.item()):
        raise EvalError("Unexpected negative or non-finite KL divergence")

    kl_np = kl_tok.detach().cpu().numpy().astype(np.float64)
    rev_kl_np = rev_kl_tok.detach().cpu().numpy().astype(np.float64)
    top1_np = top1_hit_tok.detach().cpu().numpy().astype(np.bool_)
    top5_np = top5_hit_tok.detach().cpu().numpy().astype(np.bool_)
    hc_mask_np = hc_mask.detach().cpu().numpy().astype(np.bool_)
    hc_flip_np = hc_flip_tok.detach().cpu().numpy().astype(np.bool_)
    nll_o_np = nll_orig_tok.detach().cpu().numpy().astype(np.float64)
    nll_q_np = nll_quant_tok.detach().cpu().numpy().astype(np.float64)

    return {
        "kl_per_token": kl_np,
        "rev_kl_per_token": rev_kl_np,
        "top1_per_token": top1_np,
        "top5_per_token": top5_np,
        "hc_mask_per_token": hc_mask_np,
        "hc_flip_per_token": hc_flip_np,
        "nll_orig_per_token": nll_o_np,
        "nll_quant_per_token": nll_q_np,
        "n_tokens": int(orig_logits.shape[0]),
        "top1_hits": int(top1_np.sum()),
        "top5_hits": int(top5_np.sum()),
        "hc_total": int(hc_mask_np.sum()),
        "hc_flips": int(hc_flip_np.sum()),
        "nll_orig_sum": float(nll_o_np.sum()),
        "nll_quant_sum": float(nll_q_np.sum()),
    }


def _summarize_token_slice(
    kl: np.ndarray,
    top1: np.ndarray,
    top5: np.ndarray,
    hc_mask: np.ndarray,
    hc_flip: np.ndarray,
    nll_orig: np.ndarray,
    nll_quant: np.ndarray,
    *,
    rev_kl: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    hc_threshold: float = 0.90,
) -> dict:
    """Summarize exact distribution metrics over any 1D or 2D slice of per-token arrays."""
    if mask is not None:
        m_flat = mask.reshape(-1).astype(np.bool_, copy=False)
        kl_flat = kl.reshape(-1)[m_flat]
        rev_kl_flat = rev_kl.reshape(-1)[m_flat] if rev_kl is not None else None
        top1_flat = top1.reshape(-1)[m_flat]
        top5_flat = top5.reshape(-1)[m_flat]
        hc_mask_flat = hc_mask.reshape(-1)[m_flat]
        hc_flip_flat = hc_flip.reshape(-1)[m_flat]
        nll_o_flat = nll_orig.reshape(-1)[m_flat]
        nll_q_flat = nll_quant.reshape(-1)[m_flat]
    else:
        kl_flat = kl.reshape(-1)
        rev_kl_flat = rev_kl.reshape(-1) if rev_kl is not None else None
        top1_flat = top1.reshape(-1)
        top5_flat = top5.reshape(-1)
        hc_mask_flat = hc_mask.reshape(-1)
        hc_flip_flat = hc_flip.reshape(-1)
        nll_o_flat = nll_orig.reshape(-1)
        nll_q_flat = nll_quant.reshape(-1)
    n_tokens = int(kl_flat.size)
    if n_tokens <= 0:
        raise EvalError("Zero tokens evaluated in metric slice")
    kl_mean = float(kl_flat.mean())
    kl_p95 = float(np.percentile(kl_flat, 95))
    kl_p99 = float(np.percentile(kl_flat, 99))
    kl_max = float(kl_flat.max())
    top1_hits = int(top1_flat.sum())
    top5_hits = int(top5_flat.sum())
    hc_total = int(hc_mask_flat.sum())
    hc_flips = int(hc_flip_flat.sum())
    nll_o_sum = float(nll_o_flat.sum())
    nll_q_sum = float(nll_q_flat.sum())
    ppl_orig = float(math.exp(min(nll_o_sum / n_tokens, 80.0)))
    ppl_quant = float(math.exp(min(nll_q_sum / n_tokens, 80.0)))
    checks: list[tuple[str, float]] = [
        ("kl_mean", kl_mean),
        ("kl_p95", kl_p95),
        ("kl_p99", kl_p99),
        ("kl_max", kl_max),
        ("ppl_orig", ppl_orig),
        ("ppl_quant", ppl_quant),
    ]
    rev_extra: dict[str, float] = {}
    if rev_kl_flat is not None:
        rev_kl_mean = float(rev_kl_flat.mean())
        rev_kl_p95 = float(np.percentile(rev_kl_flat, 95))
        rev_kl_p99 = float(np.percentile(rev_kl_flat, 99))
        rev_kl_max = float(rev_kl_flat.max())
        checks.extend([
            ("rev_kl_mean", rev_kl_mean),
            ("rev_kl_p95", rev_kl_p95),
            ("rev_kl_p99", rev_kl_p99),
            ("rev_kl_max", rev_kl_max),
        ])
        rev_extra = {
            "rev_kl_mean": rev_kl_mean,
            "rev_kl_p95": rev_kl_p95,
            "rev_kl_p99": rev_kl_p99,
            "rev_kl_max": rev_kl_max,
        }
    for name, val in checks:
        if not math.isfinite(val):
            raise EvalError(f"Non-finite evaluation metric {name}={val!r}")
    out: dict[str, Any] = {
        "tokens_evaluated": n_tokens,
        "kl_mean": kl_mean,
        "kl_p95": kl_p95,
        "kl_p99": kl_p99,
        "kl_max": kl_max,
        **rev_extra,
        "top1_match": top1_hits / n_tokens,
        "top5_match": top5_hits / n_tokens,
        "hc_threshold": hc_threshold,
        "hc_total": hc_total,
        "hc_flips": hc_flips,
        "hc_flip_rate": (hc_flips / hc_total) if hc_total > 0 else 0.0,
        "ppl_orig": ppl_orig,
        "ppl_quant": ppl_quant,
        "delta_ppl": ppl_quant - ppl_orig,
        "rel_delta_ppl_pct": (100.0 * (ppl_quant - ppl_orig) / ppl_orig) if ppl_orig > 0 else 0.0,
    }
    return out


def _position_buckets(pred_len: int) -> list[tuple[str, int, int]]:
    """Return active long-context position buckets when pred_len exceeds 2,048 tokens."""
    if pred_len <= 2048:
        return []
    out: list[tuple[str, int, int]] = []
    for label, lo, hi in _POSITION_BUCKETS:
        if lo >= pred_len:
            break
        out.append((label, lo, min(hi, pred_len)))
    return out


def _select_teacher_noise_indices(
    n_rows: int,
    row_categories: list[str] | None,
    max_rows: int = DEFAULT_TEACHER_NOISE_ROWS,
) -> list[int]:
    """Deterministically pick up to ``max_rows`` row indices balanced round-robin across domains."""
    cap = min(max(0, int(max_rows)), int(n_rows))
    if cap <= 0:
        return []
    if not isinstance(row_categories, list) or len(row_categories) < n_rows:
        return list(range(cap))
    by_cat: dict[str, list[int]] = {}
    for i in range(n_rows):
        by_cat.setdefault(str(row_categories[i]), []).append(i)
    cats = sorted(by_cat.keys())
    pos = {c: 0 for c in cats}
    chosen: list[int] = []
    while len(chosen) < cap:
        progressed = False
        for c in cats:
            if len(chosen) >= cap:
                break
            p = pos[c]
            if p < len(by_cat[c]):
                chosen.append(by_cat[c][p])
                pos[c] = p + 1
                progressed = True
        if not progressed:
            break
    chosen.sort()
    return chosen


def _safe_kl_ratio(kl_quant: float, kl_floor: float) -> float | None:
    if not (math.isfinite(kl_quant) and math.isfinite(kl_floor)) or kl_floor < 1e-6:
        return None
    return round(float(kl_quant) / float(kl_floor), 3)


@torch.no_grad()
def evaluate_checkpoint(
    orig_model: str | Path,
    quant_model: str | Path,
    text_specs: list[str],
    *,
    rows: int | None = None,
    preset: str | None = None,
    seq_len: int = 2048,
    batch_size: int | None = None,
    logit_chunk: int = 256,
    domain_weights: str | dict[str, float] | None = None,
    score_tokens: str = "auto",
    activation: str = "a8",
    device: str = "auto",
    dtype: str = "bf16",
    model_settings: str | Path | None = None,
    trust_remote_code: bool = False,
    tokenizer: Any = None,
    teacher_noise: bool = True,
    teacher_noise_rows: int = DEFAULT_TEACHER_NOISE_ROWS,
    quiet: bool = False,
) -> dict:
    """Run layer-by-layer streaming evaluation of ``quant_model`` vs. ``orig_model``."""
    t0 = time.time()
    eff_rows = resolve_eval_rows(rows, preset)
    activation = str(activation).strip().lower()
    if activation not in ACTIVATION_ROUTES:
        raise EvalError(f"Unsupported activation route {activation!r}: expected one of {ACTIVATION_ROUTES}")
    score_mode = str(score_tokens).strip().lower()
    if score_mode not in SCORE_TOKEN_MODES:
        raise EvalError(f"Unsupported --score-tokens mode {score_tokens!r}: expected one of {SCORE_TOKEN_MODES}")
    if trust_remote_code:
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"

    try:
        orig_dir = resolve_model_dir(orig_model)
    except PlanError as e:
        raise EvalError(str(e)) from None

    quant_path = resolve_weights_path(quant_model)
    if not quant_path.is_file():
        raise EvalError(f"FITQ weights file not found: {quant_path}")

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dev = torch.device(dev_str)
    dt = torch.bfloat16 if dtype == "bf16" else torch.float32

    ids, valid_mask, score_mask, text_info = _load_eval_tokens(
        text_specs,
        orig_dir,
        max_rows=eff_rows,
        seq_len=seq_len,
        domain_weights=domain_weights,
        score_tokens=score_mode,
        trust_remote_code=trust_remote_code,
        tokenizer=tokenizer,
    )
    eff_bs = _effective_batch_size(batch_size, int(ids.shape[1]), device=dev)

    from fitq.convert.arch import load_arch

    arch = load_arch(orig_dir, device=dev, dtype=dt, settings=model_settings)
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    schedule = list(getattr(arch, "schedule", [(l, 0) for l in range(arch.n_layers)]))

    if not quiet:
        doc_tag = "unpacked-single-doc" if text_info.get("unpacked_single_doc") else "prepacked"
        print(
            f"[fitq eval] orig={orig_dir.name} quant={quant_path.name} "
            f"rows={text_info['rows']} seq_len={text_info['seq_len']} batch_size={eff_bs} "
            f"scored={text_info['scored_tokens']:,}/{text_info['total_valid_tokens']:,} "
            f"score_tokens={text_info['score_tokens_mode']} ({doc_tag}) "
            f"activation={activation} device={dev_str} dtype={dtype}",
            flush=True,
        )

    tensors_applied = 0
    a8_matrices = 0
    skipped_tables: list[str] = []
    eval_warnings: list[str] = []
    if not text_info.get("unpacked_single_doc", False):
        msg = (
            "Evaluating pre-packed token tensor (not raw documents): cross-document stitching and "
            "system/user prompt tokens are not masked, which can inflate KL on chat or hybrid linear-attention/SSM "
            "models. Pass raw .jsonl/.txt for clean single-document assistant-token evaluation."
        )
        eval_warnings.append(msg)
        if not quiet:
            print(f"WARNING: {msg}", file=sys.stderr)
    skipped_na = int(text_info.get("skipped_no_asst_docs") or 0)
    if skipped_na > 0:
        msg = (
            f"Skipped {skipped_na} chat document(s) whose prompt exceeded --seq-len {seq_len} "
            "(leaving 0 assistant tokens inside the window; increase --seq-len to include them)."
        )
        eval_warnings.append(msg)
        if not quiet:
            print(f"WARNING: {msg}", file=sys.stderr)
    with HxFile(quant_path, device=dev) as hx:
        in_sample_warning = _check_calib_overlap(
            quant_path,
            text_info["sha256"],
            ids_sha256=text_info.get("ids_sha256"),
            trimmed_ids_sha256=text_info.get("trimmed_ids_sha256"),
            hx_meta=hx.header.get("meta"),
        )
        if in_sample_warning and not quiet:
            print(
                "WARNING: evaluation text hash matches the checkpoint's calibration text "
                "(results are in-sample, not held-out).",
                file=sys.stderr,
            )
        lin_names = hx.linear_names()

        # 1. Embeddings (original vs. quantized)
        orig_h = _run_batched_embed(arch, ids, eff_bs)
        embed_tname = lin_names.get((-1, "embed_tokens"))
        if embed_tname is None and arch.st.embedding_name in hx.tensors:
            if hx.entry(arch.st.embedding_name)["kind"] != "exact":
                embed_tname = arch.st.embedding_name
        q_embed_w = None
        if embed_tname is not None:
            q_embed_w = hx.weight(embed_tname).to(device=arch.dev, dtype=arch.dtype)
            orig_embed_w = arch.embed_w
            try:
                arch.embed_w = q_embed_w
                quant_h = _run_batched_embed(arch, ids, eff_bs)
            finally:
                arch.embed_w = orig_embed_w
            del orig_embed_w
            tensors_applied += 1
        else:
            quant_h = orig_h.clone()

        if getattr(arch, "model_type", None) == "qwen3_5" and not arch.tied:
            # These decoder layers only use hidden states and the untied head has its own weights.
            # Release both embedding tables before the trunk and the large-vocabulary logits.
            arch.embed_w = None
            q_embed_w = None

        # Keep hidden states resident on GPU when VRAM headroom is ample (eliminating 2*L CPU<->GPU copies)
        if dev.type == "cuda":
            h_bytes = int(orig_h.numel()) * int(orig_h.element_size())
            if 2 * h_bytes <= int(_free_vram_bytes(dev) * 0.15):
                orig_h = orig_h.to(dev)
                quant_h = quant_h.to(dev)

        # Optional (opt-out) teacher BF16 self-noise floor: runs unquantized orig at bs=1 on a stratified
        # subset while each orig layer is already resident (zero extra disk reads), measuring orig(bs=1) vs orig(eff_bs).
        noise_idx: list[int] = []
        noise_h: torch.Tensor | None = None
        noise_ids: torch.Tensor | None = None
        if bool(teacher_noise) and dtype == "bf16" and int(ids.shape[0]) >= 2 and eff_bs >= 2 and int(teacher_noise_rows) > 0:
            noise_idx = _select_teacher_noise_indices(
                int(ids.shape[0]), text_info.get("row_categories"), max_rows=int(teacher_noise_rows)
            )
            if noise_idx:
                noise_idx_t = torch.tensor(noise_idx, dtype=torch.long, device=orig_h.device)
                noise_h = orig_h.index_select(0, noise_idx_t).clone()
                noise_ids = ids[noise_idx].contiguous()

        # 2. Decoder trunk (layer-by-layer; prefetches next uncached layer & caches repeated physical layers on looped models)
        seen_phys: set[int] = set()
        rem_uses = Counter(phys_l for phys_l, _ in schedule)
        max_cache_bytes = _loop_cache_budget_bytes() if any(v > 1 for v in rem_uses.values()) else 0
        orig_cache: dict[int, nn.Module] = {}
        quant_cache: dict[int, nn.Module] = {}
        cached_bytes = 0
        can_prefetch = (
            hasattr(arch, "read_layer")
            and "raw" in inspect.signature(arch.build_layer).parameters
        )
        own_read_pool: ThreadPoolExecutor | None = None
        pf_pool: ThreadPoolExecutor | None = None
        pf_item: tuple[int, object] | None = None
        if can_prefetch:
            if getattr(arch, "read_pool", None) is None:
                own_read_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="eval-ck-read")
                arch.read_pool = own_read_pool
            pf_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eval-prefetch")

        def _kick_prefetch(after_step: int, *, skip_phys: int | None = None) -> None:
            nonlocal pf_item
            if pf_pool is None or pf_item is not None:
                return
            for nxt_idx in range(after_step + 1, len(schedule)):
                nxt_l = schedule[nxt_idx][0]
                if (nxt_l in orig_cache and nxt_l in quant_cache) or nxt_l == skip_phys:
                    continue
                pf_item = (nxt_l, pf_pool.submit(arch.read_layer, nxt_l, getattr(arch, "read_pool", None)))
                return

        try:
            _kick_prefetch(-1)
            for step_idx, (phys_l, _pass_idx) in enumerate(schedule):
                rem_uses[phys_l] -= 1
                keep_after = rem_uses[phys_l] > 0
                ple_ctx = arch.ple_cache([phys_l], ids) if hasattr(arch, "ple_cache") else contextlib.nullcontext()
                with ple_ctx:
                    if phys_l in orig_cache and phys_l in quant_cache:
                        orig_layer = orig_cache[phys_l].to(dev)
                        orig_h = _run_batched_layer(
                            arch, orig_layer, phys_l, orig_h, ids, eff_bs, app=step_idx, takes_app=takes_app
                        )
                        if noise_h is not None and noise_ids is not None:
                            noise_h = _run_batched_layer(
                                arch, orig_layer, phys_l, noise_h, noise_ids, 1, app=step_idx, takes_app=takes_app
                            )
                        if keep_after:
                            orig_layer.to("cpu")
                        else:
                            cached_bytes -= _module_bytes(orig_layer)
                            del orig_cache[phys_l], orig_layer
                        quant_layer = quant_cache[phys_l].to(dev)
                        quant_h = _run_batched_layer(
                            arch, quant_layer, phys_l, quant_h, ids, eff_bs, app=step_idx, takes_app=takes_app
                        )
                        if keep_after:
                            quant_layer.to("cpu")
                        else:
                            cached_bytes -= _module_bytes(quant_layer)
                            del quant_cache[phys_l], quant_layer
                        if not keep_after:
                            _maybe_clear_cuda(dev)
                        continue

                    skip_p = phys_l if (keep_after and max_cache_bytes > 0) else None
                    if pf_item is not None and pf_item[0] == phys_l:
                        raw = pf_item[1].result()  # type: ignore[attr-defined]
                        pf_item = None
                        _kick_prefetch(step_idx, skip_phys=skip_p)
                        layer = arch.build_layer(phys_l, raw=raw)
                        del raw
                    else:
                        layer = arch.build_layer(phys_l)
                        _kick_prefetch(step_idx, skip_phys=skip_p)
                    orig_h = _run_batched_layer(
                        arch, layer, phys_l, orig_h, ids, eff_bs, app=step_idx, takes_app=takes_app
                    )
                    if noise_h is not None and noise_ids is not None:
                        noise_h = _run_batched_layer(
                            arch, layer, phys_l, noise_h, noise_ids, 1, app=step_idx, takes_app=takes_app
                        )
                    ex_mod_l = arch.experts(layer) if hasattr(arch, "experts") else None
                    has_offload = bool(ex_mod_l is not None and getattr(ex_mod_l, "_offload_experts", False))
                    lbytes = _module_bytes(layer) if (keep_after and max_cache_bytes > 0 and not has_offload) else 0
                    will_cache = (
                        keep_after
                        and not has_offload
                        and max_cache_bytes > 0
                        and (cached_bytes + 2 * lbytes <= max_cache_bytes)
                    )
                    if will_cache:
                        orig_cpu = copy.deepcopy(layer).to("cpu")
                        orig_cache[phys_l] = orig_cpu
                        cached_bytes += _module_bytes(orig_cpu)
                    n_swapped, n_a8 = _apply_hx_layer(
                        arch, layer, phys_l, hx, lin_names, activation=activation, skipped_tables=skipped_tables
                    )
                    if phys_l not in seen_phys:
                        tensors_applied += n_swapped
                        a8_matrices += n_a8
                        seen_phys.add(phys_l)
                    quant_h = _run_batched_layer(
                        arch, layer, phys_l, quant_h, ids, eff_bs, app=step_idx, takes_app=takes_app
                    )
                    if will_cache:
                        layer.to("cpu")
                        quant_cache[phys_l] = layer
                        cached_bytes += _module_bytes(layer)
                    else:
                        del layer
                    _maybe_clear_cuda(dev)
        finally:
            if pf_item is not None:
                try:
                    pf_item[1].result()  # type: ignore[attr-defined]
                except Exception:
                    pass
                pf_item = None
            if pf_pool is not None:
                pf_pool.shutdown(wait=True)
            if own_read_pool is not None:
                own_read_pool.shutdown(wait=True)
                if getattr(arch, "read_pool", None) is own_read_pool:
                    arch.read_pool = None
        orig_cache.clear()
        quant_cache.clear()

        # Warn explicitly when quantized host-side n-gram tables (PLE / Engram) exist outside layer parameters
        if skipped_tables:
            msg = (
                f"{len(skipped_tables)} quantized host-side table tensor(s) ({skipped_tables[0]}"
                + (f", ..." if len(skipped_tables) > 1 else "")
                + ") are evaluated via original host lookup; table quantization error is not included in these logits."
            )
            eval_warnings.append(msg)
            if not quiet:
                print(f"WARNING: {msg}", file=sys.stderr)

        # 3. Final norm + output head + chunked fp32 logit metrics
        orig_head = arch.head_weight().to(device=dev, dtype=dt)
        head_tname = lin_names.get((-1, "lm_head"))
        if head_tname is None and hasattr(arch, "st") and arch.st.head_name in hx.tensors:
            head_tname = arch.st.head_name
        if head_tname is None and arch.head_name in hx.tensors:
            head_tname = arch.head_name
        head_u: RHT | None = None
        if head_tname is not None:
            head_u = _input_rht(hx, head_tname, dev) if activation == "a8" else None
            if head_u is not None:
                quant_head = _weight_in_rotated(hx, head_tname).to(device=dev, dtype=torch.float32)
                a8_matrices += 1
            else:
                quant_head = hx.weight(head_tname).to(device=dev, dtype=dt)
            if hx.entry(head_tname)["kind"] != "exact":
                tensors_applied += 1
        elif getattr(arch, "tied", False) and q_embed_w is not None:
            quant_head = q_embed_w.to(device=dev, dtype=dt)
        else:
            quant_head = orig_head

        if tensors_applied == 0 and any(
            e["kind"] not in ("exact", "signs") for e in hx.tensors.values()
        ):
            raise EvalError(
                "Zero quantized tensors were applied from the FITQ file despite non-exact tensors being present "
                "(likely checkpoint / architecture mismatch)."
            )

        n_rows, s_len = int(ids.shape[0]), int(ids.shape[1])
        pred_len = s_len - 1
        score_mask_np = score_mask.cpu().numpy().astype(np.bool_)
        if not bool(score_mask_np.any()):
            raise EvalError("Zero scored tokens evaluated")

        kl_2d = np.zeros((n_rows, pred_len), dtype=np.float64)
        rev_kl_2d = np.zeros((n_rows, pred_len), dtype=np.float64)
        top1_2d = np.zeros((n_rows, pred_len), dtype=np.bool_)
        top5_2d = np.zeros((n_rows, pred_len), dtype=np.bool_)
        hc_mask_2d = np.zeros((n_rows, pred_len), dtype=np.bool_)
        hc_flip_2d = np.zeros((n_rows, pred_len), dtype=np.bool_)
        nll_o_2d = np.zeros((n_rows, pred_len), dtype=np.float64)
        nll_q_2d = np.zeros((n_rows, pred_len), dtype=np.float64)

        for r0 in range(0, n_rows, eff_bs):
            r1 = min(n_rows, r0 + eff_bs)
            b_mask_1d = score_mask[r0:r1].reshape(-1)
            active_idx = torch.nonzero(b_mask_1d, as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                continue
            oh_f = arch.final(orig_h[r0:r1])[:, :pred_len, :]
            qh_f = arch.final(quant_h[r0:r1])[:, :pred_len, :]
            oh_flat = oh_f.reshape(-1, oh_f.shape[-1])
            qh_flat = qh_f.reshape(-1, qh_f.shape[-1])
            tgt_flat = ids[r0:r1, 1:].reshape(-1)
            oh_act = oh_flat.index_select(0, active_idx.to(device=oh_flat.device))
            qh_act = qh_flat.index_select(0, active_idx.to(device=qh_flat.device))
            tgt_act = tgt_flat.index_select(0, active_idx.to(device=tgt_flat.device))
            total_b = int(oh_act.shape[0])
            b_kl, b_rkl, b_t1, b_t5, b_hm, b_hf, b_no, b_nq = [], [], [], [], [], [], [], []
            b_ok = torch.tensor(True, device=dev)
            for c0 in range(0, total_b, logit_chunk):
                c1 = min(total_b, c0 + logit_chunk)
                ol = arch.logits(oh_act[c0:c1], orig_head).float()
                if head_u is not None:
                    a_h, sc_h = quantize_activation_a8(qh_act[c0:c1], head_u)
                    ql = arch.logits(a_h * sc_h, quant_head).float()
                else:
                    ql = arch.logits(qh_act[c0:c1], quant_head).float()
                kt, rkt, t1, t5, hm, hf, no, nq, cok = _compute_logit_tensors(ol, ql, tgt_act[c0:c1])
                b_kl.append(kt)
                b_rkl.append(rkt)
                b_t1.append(t1)
                b_t5.append(t5)
                b_hm.append(hm)
                b_hf.append(hf)
                b_no.append(no)
                b_nq.append(nq)
                b_ok = b_ok & cok
            if not bool(b_ok.item()):
                raise EvalError("Non-finite or invalid negative KL divergence encountered in logit evaluation")
            bm_2d = score_mask_np[r0:r1]
            kl_2d[r0:r1][bm_2d] = torch.cat(b_kl).detach().cpu().numpy().astype(np.float64)
            rev_kl_2d[r0:r1][bm_2d] = torch.cat(b_rkl).detach().cpu().numpy().astype(np.float64)
            top1_2d[r0:r1][bm_2d] = torch.cat(b_t1).detach().cpu().numpy().astype(np.bool_)
            top5_2d[r0:r1][bm_2d] = torch.cat(b_t5).detach().cpu().numpy().astype(np.bool_)
            hc_mask_2d[r0:r1][bm_2d] = torch.cat(b_hm).detach().cpu().numpy().astype(np.bool_)
            hc_flip_2d[r0:r1][bm_2d] = torch.cat(b_hf).detach().cpu().numpy().astype(np.bool_)
            nll_o_2d[r0:r1][bm_2d] = torch.cat(b_no).detach().cpu().numpy().astype(np.float64)
            nll_q_2d[r0:r1][bm_2d] = torch.cat(b_nq).detach().cpu().numpy().astype(np.float64)

        # Optional teacher BF16 noise-floor scoring: orig(bs=1) vs orig(eff_bs) on noise_idx
        tn_kl_2d: np.ndarray | None = None
        tn_rev_kl_2d: np.ndarray | None = None
        tn_top1_2d: np.ndarray | None = None
        tn_top5_2d: np.ndarray | None = None
        tn_hcm_2d: np.ndarray | None = None
        tn_hcf_2d: np.ndarray | None = None
        tn_no_2d: np.ndarray | None = None
        tn_nq_2d: np.ndarray | None = None
        tn_mask_np: np.ndarray | None = None
        if noise_h is not None and noise_idx:
            n_sub = len(noise_idx)
            tn_mask = score_mask[noise_idx]
            tn_mask_np = tn_mask.cpu().numpy().astype(np.bool_)
            if bool(tn_mask_np.any()):
                tn_kl_2d = np.zeros((n_sub, pred_len), dtype=np.float64)
                tn_rev_kl_2d = np.zeros((n_sub, pred_len), dtype=np.float64)
                tn_top1_2d = np.zeros((n_sub, pred_len), dtype=np.bool_)
                tn_top5_2d = np.zeros((n_sub, pred_len), dtype=np.bool_)
                tn_hcm_2d = np.zeros((n_sub, pred_len), dtype=np.bool_)
                tn_hcf_2d = np.zeros((n_sub, pred_len), dtype=np.bool_)
                tn_no_2d = np.zeros((n_sub, pred_len), dtype=np.float64)
                tn_nq_2d = np.zeros((n_sub, pred_len), dtype=np.float64)
                orig_idx_t = torch.tensor(noise_idx, dtype=torch.long, device=orig_h.device)
                orig_sub_h = orig_h.index_select(0, orig_idx_t)
                for r0 in range(0, n_sub, eff_bs):
                    r1 = min(n_sub, r0 + eff_bs)
                    b_mask_1d = tn_mask[r0:r1].reshape(-1)
                    active_idx = torch.nonzero(b_mask_1d, as_tuple=False).squeeze(-1)
                    if active_idx.numel() == 0:
                        continue
                    ref_f = arch.final(noise_h[r0:r1])[:, :pred_len, :]
                    cmp_f = arch.final(orig_sub_h[r0:r1])[:, :pred_len, :]
                    ref_flat = ref_f.reshape(-1, ref_f.shape[-1])
                    cmp_flat = cmp_f.reshape(-1, cmp_f.shape[-1])
                    tgt_flat = ids[noise_idx[r0:r1], 1:].reshape(-1)
                    ref_act = ref_flat.index_select(0, active_idx.to(device=ref_flat.device))
                    cmp_act = cmp_flat.index_select(0, active_idx.to(device=cmp_flat.device))
                    tgt_act = tgt_flat.index_select(0, active_idx.to(device=tgt_flat.device))
                    total_b = int(ref_act.shape[0])
                    b_kl, b_rkl, b_t1, b_t5, b_hm, b_hf, b_no, b_nq = [], [], [], [], [], [], [], []
                    b_ok = torch.tensor(True, device=dev)
                    for c0 in range(0, total_b, logit_chunk):
                        c1 = min(total_b, c0 + logit_chunk)
                        ol = arch.logits(ref_act[c0:c1], orig_head).float()
                        ql = arch.logits(cmp_act[c0:c1], orig_head).float()
                        kt, rkt, t1, t5, hm, hf, no, nq, cok = _compute_logit_tensors(ol, ql, tgt_act[c0:c1])
                        b_kl.append(kt)
                        b_rkl.append(rkt)
                        b_t1.append(t1)
                        b_t5.append(t5)
                        b_hm.append(hm)
                        b_hf.append(hf)
                        b_no.append(no)
                        b_nq.append(nq)
                        b_ok = b_ok & cok
                    if not bool(b_ok.item()):
                        raise EvalError("Non-finite or invalid negative KL divergence encountered in teacher noise-floor evaluation")
                    bm_2d = tn_mask_np[r0:r1]
                    tn_kl_2d[r0:r1][bm_2d] = torch.cat(b_kl).detach().cpu().numpy().astype(np.float64)
                    tn_rev_kl_2d[r0:r1][bm_2d] = torch.cat(b_rkl).detach().cpu().numpy().astype(np.float64)
                    tn_top1_2d[r0:r1][bm_2d] = torch.cat(b_t1).detach().cpu().numpy().astype(np.bool_)
                    tn_top5_2d[r0:r1][bm_2d] = torch.cat(b_t5).detach().cpu().numpy().astype(np.bool_)
                    tn_hcm_2d[r0:r1][bm_2d] = torch.cat(b_hm).detach().cpu().numpy().astype(np.bool_)
                    tn_hcf_2d[r0:r1][bm_2d] = torch.cat(b_hf).detach().cpu().numpy().astype(np.bool_)
                    tn_no_2d[r0:r1][bm_2d] = torch.cat(b_no).detach().cpu().numpy().astype(np.float64)
                    tn_nq_2d[r0:r1][bm_2d] = torch.cat(b_nq).detach().cpu().numpy().astype(np.float64)

    overall = _summarize_token_slice(
        kl_2d, top1_2d, top5_2d, hc_mask_2d, hc_flip_2d, nll_o_2d, nll_q_2d,
        rev_kl=rev_kl_2d, mask=score_mask_np,
    )
    n_tokens = overall.pop("tokens_evaluated")
    row_counts = score_mask_np.sum(axis=1)
    active_rows = row_counts > 0
    row_means = (kl_2d * score_mask_np).sum(axis=1)[active_rows] / row_counts[active_rows]
    row_rev_means = (rev_kl_2d * score_mask_np).sum(axis=1)[active_rows] / row_counts[active_rows]
    overall["kl_macro_mean"] = float(row_means.mean())
    overall["rev_kl_macro_mean"] = float(row_rev_means.mean())
    overall["doc_count"] = int(active_rows.sum())
    overall["eff_n"] = float(_kish_eff_n(row_counts[active_rows]))
    overall["row_kl_min"] = float(row_means.min())
    overall["row_kl_median"] = float(np.median(row_means))
    overall["row_kl_p90"] = float(np.percentile(row_means, 90))
    overall["row_kl_max"] = float(row_means.max())

    # Optional per-domain breakdown when >= 2 distinct domains are tagged
    by_domain: dict[str, dict] | None = None
    row_cats = text_info.get("row_categories")
    has_row_cats = isinstance(row_cats, list) and len(row_cats) == n_rows
    per_row: list[dict] = []
    active_idx = np.flatnonzero(active_rows)
    for r_pos, r_idx in enumerate(active_idx.tolist()):
        entry: dict[str, Any] = {
            "row": int(r_idx),
            "tokens": int(row_counts[r_idx]),
            "kl_mean": float(row_means[r_pos]),
            "rev_kl": float(row_rev_means[r_pos]),
        }
        if has_row_cats:
            entry["domain"] = str(row_cats[r_idx])
        per_row.append(entry)
    if has_row_cats:
        unique_cats = sorted(set(row_cats))
        if len(unique_cats) >= 2:
            by_domain = {}
            for cat in unique_cats:
                idx = np.array([i for i, c in enumerate(row_cats) if c == cat], dtype=np.int64)
                if not bool(score_mask_np[idx].any()):
                    continue
                dm = _summarize_token_slice(
                    kl_2d[idx], top1_2d[idx], top5_2d[idx], hc_mask_2d[idx], hc_flip_2d[idx],
                    nll_o_2d[idx], nll_q_2d[idx],
                    rev_kl=rev_kl_2d[idx], mask=score_mask_np[idx],
                )
                dom_active_idx = idx[row_counts[idx] > 0]
                dom_row_kl = (kl_2d[dom_active_idx] * score_mask_np[dom_active_idx]).sum(axis=1) / row_counts[dom_active_idx]
                dom_row_rkl = (rev_kl_2d[dom_active_idx] * score_mask_np[dom_active_idx]).sum(axis=1) / row_counts[dom_active_idx]
                dm["kl_macro_mean"] = float(dom_row_kl.mean())
                dm["rev_kl_macro_mean"] = float(dom_row_rkl.mean())
                dm["rows"] = int(idx.size)
                dm["doc_count"] = int(dom_active_idx.size)
                dm["eff_n"] = float(_kish_eff_n(row_counts[dom_active_idx]))
                dm["low_sample_warning"] = bool(dm["tokens_evaluated"] < LOW_DOMAIN_TOKENS)
                by_domain[cat] = dm

    # Summarize teacher BF16 noise floor (overall + per-domain when applicable)
    teacher_noise_report: dict | None = None
    if tn_kl_2d is not None and tn_mask_np is not None and bool(tn_mask_np.any()):
        assert tn_top1_2d is not None and tn_top5_2d is not None and tn_hcm_2d is not None
        assert tn_hcf_2d is not None and tn_no_2d is not None and tn_nq_2d is not None
        tn_sum = _summarize_token_slice(
            tn_kl_2d, tn_top1_2d, tn_top5_2d, tn_hcm_2d, tn_hcf_2d, tn_no_2d, tn_nq_2d,
            rev_kl=tn_rev_kl_2d, mask=tn_mask_np,
        )
        # Also compute quant KL on the exact same noise_idx subset for an exact apples-to-apples ratio!
        q_sub_mask = score_mask_np[noise_idx]
        q_sub_kl = float((kl_2d[noise_idx] * q_sub_mask).sum() / max(1, int(q_sub_mask.sum())))
        teacher_noise_report = {
            "method": "orig_bf16_bs1_vs_batch",
            "ref_batch_size": 1,
            "cmp_batch_size": int(eff_bs),
            "rows": len(noise_idx),
            **tn_sum,
            "quant_kl_on_subset": q_sub_kl,
            "quant_to_floor_kl_ratio": _safe_kl_ratio(overall["kl_mean"], tn_sum["kl_mean"]),
            "subset_quant_to_floor_kl_ratio": _safe_kl_ratio(q_sub_kl, tn_sum["kl_mean"]),
        }
        if by_domain is not None and isinstance(row_cats, list):
            tn_cats = [row_cats[i] for i in noise_idx]
            tn_by_dom: dict[str, dict] = {}
            for cat in sorted(by_domain):
                sub_i = np.array([j for j, c in enumerate(tn_cats) if c == cat], dtype=np.int64)
                if sub_i.size == 0 or not bool(tn_mask_np[sub_i].any()):
                    continue
                tdm = _summarize_token_slice(
                    tn_kl_2d[sub_i], tn_top1_2d[sub_i], tn_top5_2d[sub_i],
                    tn_hcm_2d[sub_i], tn_hcf_2d[sub_i], tn_no_2d[sub_i], tn_nq_2d[sub_i],
                    rev_kl=tn_rev_kl_2d[sub_i] if tn_rev_kl_2d is not None else None,
                    mask=tn_mask_np[sub_i],
                )
                tdm["rows"] = int(sub_i.size)
                tdm["quant_to_floor_kl_ratio"] = _safe_kl_ratio(by_domain[cat]["kl_mean"], tdm["kl_mean"])
                tn_by_dom[cat] = tdm
            if tn_by_dom:
                teacher_noise_report["by_domain"] = tn_by_dom

    # Optional long-context position breakdown when sequence length > 2048
    by_position: dict[str, dict] | None = None
    buckets = _position_buckets(pred_len)
    if buckets:
        by_position = {}
        for label, lo, hi in buckets:
            sub_mask = score_mask_np[:, lo:hi]
            if not bool(sub_mask.any()):
                continue
            pm = _summarize_token_slice(
                kl_2d[:, lo:hi], top1_2d[:, lo:hi], top5_2d[:, lo:hi],
                hc_mask_2d[:, lo:hi], hc_flip_2d[:, lo:hi],
                nll_o_2d[:, lo:hi], nll_q_2d[:, lo:hi],
                rev_kl=rev_kl_2d[:, lo:hi], mask=sub_mask,
            )
            pm["pos_start"] = lo
            pm["pos_end"] = hi
            by_position[label] = pm

    text_report = {k: v for k, v in text_info.items() if k != "row_categories"}
    report: dict = {
        "format": "fitq-eval/1",
        "orig_model": str(orig_dir),
        "quant_model": str(quant_path),
        "device": dev_str,
        "dtype": dtype,
        "activation_route": activation,
        "a8_matrices": a8_matrices,
        "batch_size": eff_bs,
        "score_tokens_mode": str(text_info["score_tokens_mode"]),
        "unpacked_single_doc": bool(text_info["unpacked_single_doc"]),
        "scored_tokens": int(n_tokens),
        "total_valid_tokens": int(text_info["total_valid_tokens"]),
        "text": text_report,
        "in_sample_warning": in_sample_warning,
        "layers_evaluated": len(schedule),
        "tensors_applied": tensors_applied,
        "tokens_evaluated": n_tokens,
        "metrics": overall,
        "elapsed_s": round(time.time() - t0, 2),
    }
    if preset is not None:
        report["preset"] = str(preset).strip().lower()
    if teacher_noise_report is not None:
        report["teacher_noise_floor"] = teacher_noise_report
    if eval_warnings:
        report["warnings"] = eval_warnings
    if by_domain is not None:
        report["by_domain"] = by_domain
    if by_position is not None:
        report["by_position"] = by_position
    if per_row:
        report["per_row"] = per_row
    return report


def format_eval_report(r: dict) -> str:
    m = r["metrics"]
    act = str(r.get("activation_route", "a16")).upper()
    a8_n = int(r.get("a8_matrices", 0))
    act_str = f"{act} (FORMAT.md §9.2, {a8_n:,} rotated matrices)" if act == "A8" else f"{act} ({r.get('dtype', 'bf16')})"
    score_mode = str(r.get("score_tokens_mode", r.get("text", {}).get("score_tokens_mode", "all")))
    unpacked = bool(r.get("unpacked_single_doc", r.get("text", {}).get("unpacked_single_doc", False)))
    scored_n = int(r.get("scored_tokens", r.get("tokens_evaluated", 0)))
    valid_n = int(r.get("total_valid_tokens", scored_n))
    doc_mode = "unpacked single-doc" if unpacked else "pre-packed"
    lines = [
        "FITQ Held-Out Evaluation Report",
        "=" * 72,
        f"  Original model:     {r['orig_model']}",
        f"  Quantized model:    {r['quant_model']}",
        f"  Evaluation text:    {r['text']['source']} ({r['text']['rows']} rows x {r['text']['seq_len']} tok, {doc_mode})",
        f"  Token scoring:      mode={score_mode}, scored={scored_n:,} / {valid_n:,} valid predictions",
        f"  Activation route:   {act_str}",
        f"  Tensors applied:    {r['tensors_applied']:,} across {r['layers_evaluated']} layer pass(es) ({r['elapsed_s']:.1f}s)",
        "-" * 72,
        f"  Forward KL (mean):  {m['kl_mean']:.6f} nats/tok  (p95={m['kl_p95']:.4f}, p99={m['kl_p99']:.4f}, max={m['kl_max']:.4f})",
    ]
    if "kl_macro_mean" in m:
        doc_n = m.get("doc_count", r.get("text", {}).get("rows"))
        eff_n = m.get("eff_n")
        if isinstance(doc_n, (int, float)) and isinstance(eff_n, (int, float)):
            doc_s = f"  (docs={int(doc_n)}, eff_n={eff_n:.1f})"
        elif isinstance(doc_n, (int, float)):
            doc_s = f"  (docs={int(doc_n)})"
        else:
            doc_s = ""
        lines.append(f"  Forward KL (macro): {m['kl_macro_mean']:.6f} nats/doc{doc_s}")
    if "rev_kl_mean" in m:
        rmac = m.get("rev_kl_macro_mean")
        parts: list[str] = []
        if isinstance(rmac, (int, float)):
            parts.append(f"macro={rmac:.6f}")
        if isinstance(m.get("rev_kl_p95"), (int, float)):
            parts.append(f"p95={m['rev_kl_p95']:.4f}")
        if isinstance(m.get("rev_kl_max"), (int, float)):
            parts.append(f"max={m['rev_kl_max']:.4f}")
        suffix = f"  ({', '.join(parts)})" if parts else ""
        lines.append(f"  Reverse KL (mean):  {m['rev_kl_mean']:.6f} nats/tok{suffix}")
    tn = r.get("teacher_noise_floor")
    if isinstance(tn, dict):
        ratio_val = tn.get("quant_to_floor_kl_ratio")
        ratio_s = f", quant/floor={ratio_val:.2f}x" if isinstance(ratio_val, (int, float)) else ""
        lines.append(
            f"  Teacher BF16 floor: {tn['kl_mean']:.6f} nats/tok  "
            f"(orig bs={tn.get('ref_batch_size', 1)} vs bs={tn.get('cmp_batch_size', '?')} on {tn.get('rows', '?')} rows"
            f"{ratio_s}, top-1={tn['top1_match'] * 100:.2f}%, dPPL={tn['rel_delta_ppl_pct']:+.2f}%)"
        )
    if "row_kl_median" in m and "row_kl_max" in m:
        lines.append(
            f"  Row KL spread:      median={m['row_kl_median']:.6f}  worst_row={m['row_kl_max']:.6f} nats/tok"
        )
    lines.extend([
        f"  Top-1 agreement:    {m['top1_match'] * 100:.2f}%  (top-5: {m['top5_match'] * 100:.2f}%)",
        f"  HC flips (p>=0.90): {m['hc_flip_rate'] * 100:.4f}%  ({m['hc_flips']:,} / {m['hc_total']:,})",
        f"  Perplexity:         {m['ppl_quant']:.3f} vs. {m['ppl_orig']:.3f} orig  ({m['delta_ppl']:+.3f} / {m['rel_delta_ppl_pct']:+.2f}%)",
    ])
    by_domain = r.get("by_domain")
    if by_domain:
        tn_dom = tn.get("by_domain") if isinstance(tn, dict) else None
        has_tn_dom = isinstance(tn_dom, dict) and bool(tn_dom)
        lines.append("-" * 72)
        lines.append("  By Domain:")
        if has_tn_dom:
            lines.append(
                f"  {'Domain':<13s} {'Docs':>4s} {'Tokens':>8s} {'KL mean':>9s} {'KL macro':>9s} {'RevKL':>9s} "
                f"{'BF16 floor':>14s} {'Top-1':>7s} {'HC flips':>13s} {'dPPL':>7s}"
            )
        else:
            lines.append(
                f"  {'Domain':<13s} {'Docs':>4s} {'Tokens':>8s} {'KL mean':>9s} {'KL macro':>9s} {'RevKL':>9s} "
                f"{'Top-1':>7s} {'HC flips':>13s} {'dPPL':>7s}"
            )
        low_domains: list[str] = []
        for cat, dm in by_domain.items():
            hc_s = f"{dm['hc_flip_rate'] * 100:.3f}% ({dm['hc_flips']})"
            docs_n = int(dm.get("doc_count", dm.get("rows", 0)))
            kmac_s = f"{dm['kl_macro_mean']:.5f}" if isinstance(dm.get("kl_macro_mean"), (int, float)) else "-"
            rkl_s = f"{dm['rev_kl_mean']:.5f}" if isinstance(dm.get("rev_kl_mean"), (int, float)) else "-"
            if has_tn_dom:
                td = tn_dom.get(cat)  # type: ignore[union-attr]
                if isinstance(td, dict):
                    rv = td.get("quant_to_floor_kl_ratio")
                    fl_s = f"{td['kl_mean']:.4f} ({rv:.1f}x)" if isinstance(rv, (int, float)) else f"{td['kl_mean']:.4f}"
                else:
                    fl_s = "-"
                lines.append(
                    f"  {cat:<13s} {docs_n:>4d} {dm['tokens_evaluated']:>8,d} {dm['kl_mean']:>9.5f} {kmac_s:>9s} {rkl_s:>9s} "
                    f"{fl_s:>14s} {dm['top1_match'] * 100:>6.2f}% {hc_s:>13s} {dm['rel_delta_ppl_pct']:>+6.2f}%"
                )
            else:
                lines.append(
                    f"  {cat:<13s} {docs_n:>4d} {dm['tokens_evaluated']:>8,d} {dm['kl_mean']:>9.5f} {kmac_s:>9s} {rkl_s:>9s} "
                    f"{dm['top1_match'] * 100:>6.2f}% {hc_s:>13s} {dm['rel_delta_ppl_pct']:>+6.2f}%"
                )
            if dm.get("low_sample_warning"):
                low_domains.append(cat)
        if low_domains:
            lines.append(
                f"  Note: low token count (<{LOW_DOMAIN_TOKENS:,} tok) in domain(s): {', '.join(low_domains)} "
                f"(increase --rows for tighter per-domain confidence)."
            )
    by_pos = r.get("by_position")
    if by_pos:
        lines.append("-" * 72)
        lines.append("  By Position Bucket:")
        lines.append(f"  {'Positions':<16s} {'Tokens':>9s} {'KL mean':>10s} {'Top-1':>8s} {'HC flips':>14s} {'dPPL':>8s}")
        for label, pm in by_pos.items():
            hc_s = f"{pm['hc_flip_rate'] * 100:.3f}% ({pm['hc_flips']})"
            lines.append(
                f"  {label:<16s} {pm['tokens_evaluated']:>9,d} {pm['kl_mean']:>10.6f} "
                f"{pm['top1_match'] * 100:>7.2f}% {hc_s:>14s} {pm['rel_delta_ppl_pct']:>+7.2f}%"
            )
    lines.append("=" * 72)
    if r.get("in_sample_warning"):
        lines.append("  WARNING: evaluation text SHA-256 matches calibration text (in-sample, not held-out).")
    for w in r.get("warnings") or ():
        lines.append(f"  WARNING: {w}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq eval",
        description="Measure held-out forward KL divergence, top-1 agreement, and perplexity of a FITQ model vs. its original checkpoint.",
    )
    p.add_argument("--orig", required=True, help="Original Hugging Face model directory or Hub repo ID")
    p.add_argument("--quant", required=True, help="Quantized FITQ model folder or standalone .fitq file")
    p.add_argument(
        "--text",
        action="append",
        required=False,
        default=None,
        metavar="SRC",
        help="Held-out evaluation text: .jsonl/.jsonl.gz, .txt, dir, domain=file.jsonl, packed dir, .pt tensor, or hf:dataset[:config[:split]] (default: bundled 6-domain held-out set)",
    )
    p.add_argument(
        "--domain-weights",
        default=None,
        metavar="SPEC",
        help="Optional per-domain row weights (e.g. code=0.5,chat=0.5); named domains default to equal balance",
    )
    p.add_argument(
        "--preset",
        choices=list(EVAL_PRESETS.keys()),
        default=None,
        help=(
            "Evaluation row preset (mutually exclusive with --rows): "
            "fast (24 rows / 4 per bundled domain) or full (180 rows / 30 per bundled domain)"
        ),
    )
    p.add_argument(
        "--rows",
        type=int,
        default=None,
        help=f"Number of evaluation rows / documents (default: {DEFAULT_EVAL_ROWS} / 8 per bundled domain when --preset is not set)",
    )
    p.add_argument("--seq-len", type=int, default=2048, help="Maximum sequence length per row (default: 2048)")
    p.add_argument(
        "--score-tokens",
        choices=list(SCORE_TOKEN_MODES),
        default="auto",
        help=(
            "Which tokens to score: auto (default: assistant response tokens on chat/messages records, "
            "all valid tokens on raw text records), assistant (assistant response tokens only), "
            "or all (all valid non-padding tokens)"
        ),
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Rows per layer forward batch (default: auto, VRAM-aware up to 32K tokens/step with OOM backoff)",
    )
    p.add_argument("--logit-chunk", type=int, default=256, help="Tokens per fp32 logit scoring chunk (default: 256)")
    p.add_argument(
        "--activation",
        choices=list(ACTIVATION_ROUTES),
        default="a8",
        help="Activation route: a8 (default, FORMAT.md §9.2 rotated INT8 activations) or a16 (16-bit activations)",
    )
    p.add_argument(
        "--no-teacher-noise",
        action="store_true",
        help=(
            "Skip measuring the unquantized teacher BF16 noise floor (orig bs=1 vs batched orig on a stratified subset). "
            "Enabled by default in bf16 mode so users can compare quantization KL against the teacher's own batching jitter."
        ),
    )
    p.add_argument(
        "--teacher-noise-rows",
        type=int,
        default=DEFAULT_TEACHER_NOISE_ROWS,
        help=f"Stratified rows used for the teacher BF16 noise-floor reference (default: {DEFAULT_TEACHER_NOISE_ROWS})",
    )
    p.add_argument("--device", default="auto", help="Execution device: auto (default), cuda, cuda:0, or cpu")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help="Layer execution dtype (default: bf16)")
    p.add_argument("--model-settings", default=None, metavar="FILE", help="Optional explicit model settings JSON path")
    p.add_argument("--trust-remote-code", action="store_true", help="Allow custom HF model/tokenizer code")
    p.add_argument("--out", default=None, metavar="REPORT.json", help="Optional path to write fitq-eval/1 JSON report")
    p.add_argument("--json", action="store_true", help="Print JSON report to stdout instead of formatted table")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    text_specs = a.text
    eff_domain_weights = a.domain_weights
    if not text_specs:
        def_ev = default_eval_source()
        if def_ev is not None:
            text_specs = [def_ev]
            if eff_domain_weights is None:
                eff_domain_weights = dict(DEFAULT_EVAL_DOMAIN_WEIGHTS)
            if not a.json:
                print(
                    "[fitq eval] no --text supplied; using bundled 6-domain held-out default eval set "
                    "(code/tools/math/multilingual/chat/structured; pass --text for your own benchmark)",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            text_specs = []
    try:
        report = evaluate_checkpoint(
            a.orig,
            a.quant,
            text_specs,
            rows=a.rows,
            preset=a.preset,
            seq_len=a.seq_len,
            batch_size=a.batch_size,
            logit_chunk=a.logit_chunk,
            domain_weights=eff_domain_weights,
            score_tokens=a.score_tokens,
            activation=a.activation,
            device=a.device,
            dtype=a.dtype,
            model_settings=a.model_settings,
            trust_remote_code=a.trust_remote_code,
            teacher_noise=not bool(a.no_teacher_noise),
            teacher_noise_rows=a.teacher_noise_rows,
            quiet=a.json,
        )
    except (EvalError, FileNotFoundError, KeyError, ValueError) as e:
        print(f"fitq eval: error: {e}", file=sys.stderr)
        return 2

    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if a.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_eval_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
