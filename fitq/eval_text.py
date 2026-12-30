# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Held-out evaluation text loading, sub-domain/sub-language stratification, and overlap checks."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import torch

from fitq.text.ingest import (
    IngestError,
    StructuredDoc,
    _allocate_counts,
    _encode_tokens,
    _fingerprint_sources,
    _load_plan_structured_documents,
    _load_tokenizer,
    _message_char_len,
    _render_chat_messages,
    _stratified_doc_order,
    find_assistant_token_spans as _find_assistant_token_spans,
    parse_domain_weights,
    parse_text_specs,
    resolve_pad_token_id as _resolve_pad_token_id,
)
from fitq.text.kl_mask import (
    build_raw_token_kl_mask as _build_raw_token_kl_mask,
    build_token_kl_mask_from_spans as _build_token_kl_mask_from_spans,
    load_or_infer_kl_mask as _load_or_infer_kl_mask,
    select_chat_window_start as _select_chat_window_start,
)
from fitq.text.schema import DEFAULT_HC_THRESHOLD, structured_doc_hash

SCORE_TOKEN_MODES = ("auto", "assistant", "all")
KL_MASK_MODES = ("auto", "off")
LOW_DOMAIN_TOKENS = 8192


class EvalError(ValueError):
    """Raised on invalid eval inputs, mismatched checkpoints, or non-finite logits."""


def resolve_eval_mask_modes(score_tokens: str = "auto", kl_mask: str = "auto") -> tuple[str, str]:
    """Validate and reconcile ``--score-tokens`` and ``--kl-mask`` into ``(score_mode, kl_mask_mode)``."""
    score_mode = str(score_tokens).strip().lower()
    if score_mode not in SCORE_TOKEN_MODES:
        raise EvalError(f"Unsupported --score-tokens mode {score_tokens!r}: expected one of {SCORE_TOKEN_MODES}")
    km_mode = str(kl_mask).strip().lower()
    if km_mode not in KL_MASK_MODES:
        raise EvalError(f"Unsupported --kl-mask mode {kl_mask!r}: expected one of {KL_MASK_MODES}")
    if km_mode == "off":
        if score_mode == "assistant":
            raise EvalError("Cannot combine --kl-mask off with --score-tokens assistant")
        return "all", "off"
    if score_mode == "all":
        return "all", "off"
    return score_mode, "auto"


def build_kl_mask_summary(
    scored_tokens: int,
    total_tokens: int,
    fallback_unmasked_rows: int = 0,
    *,
    empty_masked_rows: int = 0,
) -> dict[str, Any]:
    """Build concise ``kl_mask_summary`` dict for ``fitq-eval/1`` JSON reports."""
    sc = max(0, int(scored_tokens))
    tot = max(0, int(total_tokens))
    return {
        "scored_tokens": sc,
        "total_tokens": tot,
        "scored_fraction": round(float(sc) / float(max(1, tot)), 6) if tot > 0 else 0.0,
        "empty_masked_rows": max(0, int(empty_masked_rows)),
        "fallback_unmasked_rows": max(0, int(fallback_unmasked_rows)),
    }


def _bool_mask_to_spans(mask: list[bool]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = -1
    for i, flag in enumerate(mask):
        if flag and start < 0:
            start = i
        elif not flag and start >= 0:
            spans.append((start, i))
            start = -1
    if start >= 0:
        spans.append((start, len(mask)))
    return spans


def _attach_tag_summaries(
    info: dict,
    *,
    row_categories: list[str] | None = None,
    row_sub_domains: list[str | None] | None = None,
    row_sub_langs: list[str | None] | None = None,
    n_rows: int | None = None,
) -> None:
    if row_categories is not None:
        cats = [str(c) for c in (row_categories[:n_rows] if n_rows is not None else row_categories)]
        info["row_categories"] = cats
        info["domains"] = dict(sorted(Counter(cats).items()))
    if row_sub_domains is not None:
        sds = list(row_sub_domains[:n_rows] if n_rows is not None else row_sub_domains)
        if any(sd is not None for sd in sds):
            info["row_sub_domains"] = sds
            info["sub_domains"] = dict(sorted(Counter(sd for sd in sds if sd is not None).items()))
    if row_sub_langs is not None:
        sls = list(row_sub_langs[:n_rows] if n_rows is not None else row_sub_langs)
        if any(sl is not None for sl in sls):
            info["row_sub_langs"] = sls


def _report_text_info(
    text_info: dict[str, Any], score_mask: np.ndarray, row_lens: list[int],
) -> dict[str, Any]:
    """Keep public text metadata and identify the unpadded predictions scored in each row."""
    strip_keys = {
        "row_categories", "row_sub_domains", "row_sub_langs", "row_lengths", "kl_mask_summary", "row_doc_hashes",
    }
    info = {k: v for k, v in text_info.items() if k not in strip_keys}
    # Equal token IDs and counts need not mean the same predictions were scored.
    # Ignore right padding introduced when combining passes of different widths.
    h = hashlib.sha256()
    for mask, length in zip(score_mask, row_lens, strict=True):
        h.update(int(length).to_bytes(8, "little"))
        h.update(mask[:length - 1].tobytes())
    info["score_mask_sha256"] = h.hexdigest()
    return info


def _combined_trimmed_sha256(
    passes: list[tuple[torch.Tensor, list[int]]],
) -> str:
    """Deterministic SHA-256 across concatenated trimmed unpadded token rows of multiple passes."""
    h = hashlib.sha256()
    for p_ids, p_lens in passes:
        arr = p_ids.detach().cpu().numpy()
        for r_i, r_len in enumerate(p_lens):
            ln = int(r_len)
            h.update(ln.to_bytes(8, "little"))
            h.update(arr[r_i, :ln].astype(np.int64, copy=False).tobytes())
    return h.hexdigest()


def _load_eval_tokens(
    text_specs: list[str],
    model_dir: Path,
    *,
    max_rows: int,
    seq_len: int,
    domain_weights: str | dict[str, float] | None = None,
    score_tokens: str = "auto",
    kl_mask: str = "auto",
    trust_remote_code: bool = False,
    tokenizer: Any = None,
    include_sub_domains: set[str] | tuple[str, ...] | None = None,
    exclude_sub_domains: set[str] | tuple[str, ...] | None = None,
    per_sub_domain: int | None = None,
    override_category: str | None = None,
    raw_burn_in: int = 0,
    _preloaded: tuple[list[dict], list[StructuredDoc]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Load held-out evaluation token IDs ``[rows, seq_len]`` plus ``(valid_mask, score_mask, info)``.

    For JSONL / chat / text / HF dataset inputs, each row contains at most ONE single document
    (never concatenating unrelated documents across boundaries) with right-padding excluded via
    ``valid_mask`` and optional assistant-turn selection via ``score_mask`` when ``kl_mask="auto"``.
    Bare ``.pt`` tensors and pre-packed directories apply ``kl_mask.pt`` / inferred chat masks under
    ``kl_mask="auto"`` when available, or score all tokens under ``kl_mask="off"``.
    """
    if not text_specs:
        raise EvalError(
            "No held-out evaluation text specified. Pass --eval-set FILE.jsonl, --eval-set packed_dir/, "
            "or --eval-set hf:Salesforce/wikitext:wikitext-2-raw-v1:test."
        )
    if int(max_rows) < 1:
        raise EvalError(f"--rows must be >= 1, got {max_rows}")
    if int(seq_len) < 2:
        raise EvalError(f"--seq-len must be >= 2 for next-token evaluation, got {seq_len}")
    score_mode, kl_mask_mode = resolve_eval_mask_modes(score_tokens, kl_mask)

    if len(text_specs) == 1:
        p = Path(text_specs[0])
        is_pt = p.is_file() and p.suffix == ".pt"
        is_dir = p.is_dir() and (p / "tokens.pt").is_file()
        if is_pt or is_dir:
            if score_mode == "assistant":
                kind_s = "a bare token tensor" if is_pt else "pre-packed directory"
                raise EvalError(f"--score-tokens assistant cannot be used with {kind_s} ({p}) that has no chat turn metadata")
            tok_file = p if is_pt else (p / "tokens.pt")
            ids = torch.load(tok_file, weights_only=True)
            if is_pt and (not isinstance(ids, torch.Tensor) or ids.dim() != 2):
                raise EvalError(f"--eval-set {p}: expected 2D int64 token tensor [rows, seq_len]")
            ids = ids.to(torch.int64).contiguous()
            ids_full = ids
            sha = hashlib.sha256(tok_file.read_bytes()).hexdigest()
            ids_sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
            row_cats: list[str] | None = None
            row_sub_doms: list[str | None] | None = None
            row_sub_langs: list[str | None] | None = None
            picked_idx: list[int] | None = None
            if is_pt:
                if domain_weights is not None:
                    raise EvalError(f"--domain-weights cannot be used with a bare token tensor ({p}) that has no domain tags")
            else:
                man_path = p / "manifest.json"
                if man_path.is_file():
                    try:
                        man = json.loads(man_path.read_text(encoding="utf-8"))
                        nr = int(ids.shape[0])
                        def _opt_tags(key: str) -> list[str | None] | None:
                            raw_t = man.get(key)
                            if isinstance(raw_t, list) and len(raw_t) >= nr:
                                return [(str(x).strip() if isinstance(x, str) and x.strip() else None) for x in raw_t[:nr]]
                            return None
                        rc = man.get("row_categories")
                        if isinstance(rc, list) and len(rc) >= nr:
                            row_cats = [str(c) for c in rc[:nr]]
                        row_sub_doms, row_sub_langs = _opt_tags("row_sub_domains"), _opt_tags("row_sub_langs")
                    except Exception:
                        row_cats = row_sub_doms = row_sub_langs = None
                if domain_weights is not None:
                    if row_cats is None:
                        raise EvalError(f"--domain-weights requested on packed directory {p}, but manifest.json has no row_categories")
                    try:
                        w_parsed = parse_domain_weights(domain_weights)
                        by_cat_idx: dict[str, list[int]] = {}
                        for idx_r, c_r in enumerate(row_cats):
                            by_cat_idx.setdefault(c_r, []).append(idx_r)
                        take = _allocate_counts({c: len(ix) for c, ix in by_cat_idx.items()}, min(int(max_rows), int(ids.shape[0])), w_parsed)
                    except IngestError as e:
                        raise EvalError(str(e)) from None
                    picked_idx = sorted(i for c_r in sorted(take) for i in by_cat_idx[c_r][: take[c_r]])
                    ids = ids[picked_idx].contiguous()
                    row_cats = [row_cats[i] for i in picked_idx]
                    if row_sub_doms is not None:
                        row_sub_doms = [row_sub_doms[i] for i in picked_idx]
                    if row_sub_langs is not None:
                        row_sub_langs = [row_sub_langs[i] for i in picked_idx]
            trimmed, info = _trim_tokens(
                ids, max_rows=max_rows, seq_len=seq_len, source=str(p), sha256=sha, ids_sha256=ids_sha,
                row_categories=row_cats, row_sub_domains=row_sub_doms, row_sub_langs=row_sub_langs,
                score_tokens_mode=score_mode, kl_mask_mode=kl_mask_mode,
            )
            if is_dir and (p / "manifest.json").is_file():
                from fitq.text.ingest import _verify_prebuilt_calib_dir
                try:
                    _verify_prebuilt_calib_dir(p)
                except IngestError as e:
                    raise EvalError(str(e)) from None
            full_mask = torch.ones((trimmed.shape[0], trimmed.shape[1] - 1), dtype=torch.bool)
            if is_dir:
                from fitq.convert.sources import InputError as _SrcInputError, load_valid_mask as _load_valid_mask
                try:
                    loaded_vm = _load_valid_mask(p, ids_full)
                except _SrcInputError as e:
                    raise EvalError(str(e)) from None
                if loaded_vm is not None:
                    if picked_idx is not None:
                        loaded_vm = loaded_vm[picked_idx]
                    vm_sub = loaded_vm[: int(trimmed.shape[0]), : int(trimmed.shape[1])].to(torch.bool).contiguous()
                    full_mask = (vm_sub[:, :-1] & vm_sub[:, 1:]).contiguous()
            score_mask = full_mask.clone()
            empty_rows = 0
            if kl_mask_mode == "auto":
                raw_km: torch.Tensor | None = None
                if is_dir and (p / "kl_mask.pt").is_file():
                    loaded_km = torch.load(p / "kl_mask.pt", map_location="cpu", weights_only=True)
                    if not (isinstance(loaded_km, torch.Tensor) and loaded_km.ndim == 2):
                        raise EvalError(f"{p / 'kl_mask.pt'}: expected 2D bool tensor")
                    if picked_idx is not None:
                        loaded_km = loaded_km[picked_idx]
                    if int(loaded_km.shape[0]) < int(trimmed.shape[0]) or int(loaded_km.shape[1]) < int(trimmed.shape[1]):
                        raise EvalError(
                            f"{p / 'kl_mask.pt'}: shape {tuple(loaded_km.shape)} smaller than tokens {tuple(trimmed.shape)}"
                        )
                    raw_km = loaded_km[: int(trimmed.shape[0]), : int(trimmed.shape[1])].to(torch.bool).contiguous()
                if raw_km is None:
                    raw_km, _ = _load_or_infer_kl_mask(
                        None, trimmed, model_dir=model_dir, tokenizer=tokenizer, raw_burn_in=raw_burn_in,
                        trust_remote_code=trust_remote_code,
                    )
                if raw_km is not None:
                    pred_m = (raw_km[:, 1:].to(torch.bool) & full_mask).clone()
                    for r_i in range(int(pred_m.shape[0])):
                        if not bool(pred_m[r_i].any()):
                            empty_rows += 1
                    score_mask = pred_m
                    if empty_rows > 0:
                        warnings.warn(
                            f"_load_eval_tokens: {empty_rows}/{int(pred_m.shape[0])} row(s) had 0 masked assistant "
                            "tokens and were left all-False (0 scored tokens).",
                            UserWarning,
                            stacklevel=2,
                        )
            scored_n = int(score_mask.sum().item())
            valid_n = int(full_mask.sum().item())
            info["tokens_evaluated"] = scored_n
            info["scored_tokens"] = scored_n
            info["total_valid_tokens"] = valid_n
            info["kl_mask_mode"] = kl_mask_mode
            info["empty_masked_rows"] = empty_rows
            info["fallback_unmasked_rows"] = 0
            info["kl_mask_summary"] = build_kl_mask_summary(scored_n, valid_n, 0, empty_masked_rows=empty_rows)
            return trimmed, full_mask, score_mask, info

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
        tok = tokenizer if tokenizer is not None else _load_tokenizer(model_dir, trust_remote_code=trust_remote_code)
        if _preloaded is not None:
            src_meta, raw_docs = _preloaded
            docs = list(raw_docs)
        else:
            src_meta, plan_items = _fingerprint_sources(parsed)
            max_chars_src = max(64 << 20, int(max_rows) * int(seq_len) * 16)
            docs = _load_plan_structured_documents(plan_items, max_chars_per_source=max_chars_src)
    except IngestError as e:
        raise EvalError(f"Failed to ingest evaluation text: {e}") from None

    if include_sub_domains is not None:
        inc_set = {str(s) for s in include_sub_domains}
        docs = [d for d in docs if d.sub_domain in inc_set]
    if exclude_sub_domains is not None:
        exc_set = {str(s) for s in exclude_sub_domains}
        docs = [d for d in docs if d.sub_domain not in exc_set]
    if not docs:
        raise EvalError("Evaluation text produced 0 matching documents after sub-domain filtering")

    pad_id = _resolve_pad_token_id(tok)
    rng = random.Random(0)

    # Per picked row: (doc_ids, scored_spans, is_chat, asst_masked, sub_domain, sub_lang, was_truncated, was_fallback, doc_hash)
    PickedItem = tuple[list[int], list[tuple[int, int]], bool, bool, str | None, str | None, bool, bool, str | None]
    ExtraWin = tuple[list[list[int]], str | None, str | None, str | None]
    skipped_no_asst = 0

    def _encode_and_score_doc(d: StructuredDoc) -> tuple[PickedItem | None, ExtraWin | None]:
        nonlocal skipped_no_asst
        d_hash = structured_doc_hash(d)
        msgs, plain, tools = d.messages, d.text, d.tools
        if msgs is not None:
            full_str = _render_chat_messages(
                msgs, tok, enable_thinking=d.enable_thinking, tools=tools,
                reasoning_effort=d.reasoning_effort, preserve_thinking=d.preserve_thinking,
            )
            full_ids = _encode_tokens(tok, full_str)
            has_asst_role = any(str(m.get("role", "")).strip().lower() == "assistant" for m in msgs)
            asst_tok_spans = (
                _find_assistant_token_spans(
                    msgs, tok, full_str, full_ids, enable_thinking=d.enable_thinking, tools=tools,
                    reasoning_effort=d.reasoning_effort, preserve_thinking=d.preserve_thinking,
                )
                if (has_asst_role and kl_mask_mode == "auto")
                else []
            )
            is_chat = True
        else:
            full_ids = _encode_tokens(tok, plain)
            has_asst_role = False
            asst_tok_spans = []
            is_chat = False

        was_trunc = len(full_ids) > int(seq_len)
        w0 = 0
        asst_pred_spans: list[tuple[int, int]] = []
        if is_chat and has_asst_role and kl_mask_mode == "auto":
            doc_mask = _build_token_kl_mask_from_spans(len(full_ids), asst_tok_spans)
            if was_trunc:
                w0 = _select_chat_window_start(doc_mask, int(seq_len))
            doc_ids = full_ids[w0 : w0 + int(seq_len)]
            doc_len = len(doc_ids)
            if doc_len < 2:
                return None, None
            win_mask = doc_mask[w0 : w0 + doc_len]
            asst_pred_spans = _bool_mask_to_spans(win_mask[1:])
        else:
            doc_ids = full_ids[: int(seq_len)]
            doc_len = len(doc_ids)
            if doc_len < 2:
                return None, None

        was_empty_chat = False
        if kl_mask_mode == "off" or score_mode == "all":
            scored_spans = [(0, doc_len - 1)]
            asst_masked = False
        elif score_mode == "assistant":
            if not asst_pred_spans:
                skipped_no_asst += 1
                return None, None
            scored_spans = asst_pred_spans
            asst_masked = True
        else:  # auto
            if is_chat:
                if not asst_pred_spans:
                    # Empty/unmatched chat row: keep all-False (0 scored tokens, never silently score prompt).
                    scored_spans = []
                    asst_masked = False
                    was_empty_chat = True
                else:
                    scored_spans = asst_pred_spans
                    asst_masked = True
            else:
                if int(raw_burn_in) > 0:
                    raw_m = _build_raw_token_kl_mask(doc_len, raw_burn_in=raw_burn_in)
                    scored_spans = _bool_mask_to_spans(raw_m[1:])
                else:
                    scored_spans = [(0, doc_len - 1)]
                asst_masked = False

        item: PickedItem = (
            doc_ids, scored_spans, is_chat, asst_masked, d.sub_domain, d.sub_lang, was_trunc, was_empty_chat, d_hash
        )
        # For long continuous raw text documents (e.g., a single user .txt book/article), collect
        # non-overlapping contiguous seq_len windows (never stitching across documents!) in case
        # the file has fewer distinct docs than requested rows.
        extra: ExtraWin | None = None
        if not is_chat and len(full_ids) >= 2 * int(seq_len):
            n_full_w = len(full_ids) // int(seq_len)
            extra = (
                [full_ids[k * int(seq_len) : (k + 1) * int(seq_len)] for k in range(1, n_full_w)],
                d.sub_domain,
                d.sub_lang,
                d_hash,
            )
        return item, extra

    selected: list[tuple[str, list[int], list[tuple[int, int]], bool, bool, str | None, str | None, bool, bool, str | None]] = []

    if per_sub_domain is not None:
        if int(per_sub_domain) < 1:
            raise EvalError(f"per_sub_domain must be >= 1, got {per_sub_domain}")
        by_sd: dict[str, list[StructuredDoc]] = {}
        for doc in docs:
            sd_key = doc.sub_domain if (isinstance(doc.sub_domain, str) and doc.sub_domain) else doc.category
            by_sd.setdefault(sd_key, []).append(doc)
        quota_sd = int(per_sub_domain)
        for sd_key in sorted(by_sd):
            sd_docs = by_sd[sd_key]
            order, _ = _stratified_doc_order(len(sd_docs), [d.sub_lang for d in sd_docs], rng)
            picked_sd: list[tuple[str, PickedItem]] = []
            extra_raw_windows: list[tuple[str, ExtraWin]] = []
            for idx in order:
                d = sd_docs[idx]
                item, extra = _encode_and_score_doc(d)
                if item is None:
                    continue
                picked_sd.append((d.category, item))
                if extra is not None:
                    extra_raw_windows.append((d.category, extra))
                if len(picked_sd) >= quota_sd:
                    break
            if len(picked_sd) < quota_sd and extra_raw_windows:
                round_idx = 0
                while len(picked_sd) < quota_sd:
                    progressed = False
                    for w_cat, (wins, w_sd, w_sl, w_dh) in extra_raw_windows:
                        if round_idx < len(wins):
                            w_ids = wins[round_idx]
                            picked_sd.append((w_cat, (w_ids, [(0, len(w_ids) - 1)], False, False, w_sd, w_sl, False, False, w_dh)))
                            progressed = True
                            if len(picked_sd) >= quota_sd:
                                break
                    if not progressed:
                        break
                    round_idx += 1
            for w_cat, (doc_ids, scored_spans, is_chat, asst_masked, sub_dom, sub_lang, was_trunc, was_fb, d_hash) in picked_sd:
                selected.append((w_cat, doc_ids, scored_spans, is_chat, asst_masked, sub_dom, sub_lang, was_trunc, was_fb, d_hash))
        if not selected:
            if score_mode == "assistant" or skipped_no_asst > 0:
                raise EvalError(
                    f"Evaluation text produced 0 scoreable documents under --score-tokens {score_mode} "
                    f"within --seq-len {seq_len} ({skipped_no_asst} chat document(s) had no assistant tokens within seq_len); "
                    "increase --seq-len or pass --score-tokens all."
                )
            raise EvalError("Evaluation text sources produced 0 valid documents with >= 2 tokens")
        rng.shuffle(selected)
        if len(selected) > int(max_rows):
            selected = selected[: int(max_rows)]
    else:
        # Group single documents by category; NEVER concatenate unrelated documents into the same eval row.
        by_cat: dict[str, list[StructuredDoc]] = {}
        for doc in docs:
            by_cat.setdefault(doc.category, []).append(doc)

        # Balance rows equally across surviving categories when a single multi-category file (e.g. JSONL
        # with embedded "category" tags) is evaluated without explicit --domain-weights, matching bundled
        # default_eval and multi-file cat=path inputs instead of skewing by raw character length.
        auto_equal_cats = weights is None and len(by_cat) >= 2

        cat_chars: dict[str, int] = {}
        for cat, items in by_cat.items():
            cat_chars[cat] = sum(
                sum(_message_char_len(m) for m in d.messages) if d.messages is not None else len(d.text)
                for d in items
            )
        tot_chars = max(1, sum(cat_chars.values()))

        # Build two-level (sub_domain -> sub_lang) round-robin pullers per category so every draw
        # stays balanced across sub-domains and languages even if individual chat prompts skip.
        cat_state: dict[str, dict[str, Any]] = {}
        for cat in sorted(by_cat):
            cat_docs = by_cat[cat]
            sd_groups: dict[str, list[int]] = {}
            for i_d, d in enumerate(cat_docs):
                k_sd = d.sub_domain if (isinstance(d.sub_domain, str) and d.sub_domain) else ""
                sd_groups.setdefault(k_sd, []).append(i_d)
            non_empty_sds = {k for k in sd_groups if k}
            if len(non_empty_sds) >= 2:
                sd_keys = sorted(sd_groups.keys())
                ordered_groups: list[list[int]] = []
                for k_sd in sd_keys:
                    g = sd_groups[k_sd]
                    sub_ord, _ = _stratified_doc_order(len(g), [cat_docs[i].sub_lang for i in g], rng)
                    ordered_groups.append([g[j] for j in sub_ord])
                perm = list(range(len(ordered_groups)))
                rng.shuffle(perm)
                ordered_groups = [ordered_groups[p_i] for p_i in perm]
            else:
                ord_all, _ = _stratified_doc_order(len(cat_docs), [d.sub_lang for d in cat_docs], rng)
                ordered_groups = [ord_all]
            cat_state[cat] = {
                "docs": cat_docs,
                "groups": ordered_groups,
                "pos": [0] * len(ordered_groups),
                "rr": 0,
                "picked": [],
                "extra_raw": [],
                "extra_round": 0,
                "extra_idx": 0,
                "exhausted": False,
            }

        allow_extra_raw = not (
            weights is None
            and len(by_cat) >= 2
            and int(max_rows) == sum(len(v) for v in by_cat.values())
        )

        def _fill_cat(cat: str, target_n: int) -> None:
            st = cat_state[cat]
            picked_cat: list[PickedItem] = st["picked"]
            if st["exhausted"] or len(picked_cat) >= target_n:
                return
            cat_docs: list[StructuredDoc] = st["docs"]
            groups: list[list[int]] = st["groups"]
            pos: list[int] = st["pos"]
            extra_raw: list[ExtraWin] = st["extra_raw"]
            n_g = len(groups)
            while len(picked_cat) < target_n:
                got_one = False
                for step in range(n_g):
                    g_i = (st["rr"] + step) % n_g
                    g_list = groups[g_i]
                    while pos[g_i] < len(g_list):
                        doc_idx = g_list[pos[g_i]]
                        pos[g_i] += 1
                        item, extra = _encode_and_score_doc(cat_docs[doc_idx])
                        if item is None:
                            continue
                        picked_cat.append(item)
                        if extra is not None:
                            extra_raw.append(extra)
                        st["rr"] = (g_i + 1) % n_g
                        got_one = True
                        break
                    if got_one:
                        break
                if not got_one:
                    break

            while allow_extra_raw and len(picked_cat) < target_n and extra_raw:
                progressed = False
                while st["extra_idx"] < len(extra_raw):
                    wins, w_sd, w_sl, w_dh = extra_raw[st["extra_idx"]]
                    st["extra_idx"] += 1
                    if st["extra_round"] < len(wins):
                        w_ids = wins[st["extra_round"]]
                        picked_cat.append((w_ids, [(0, len(w_ids) - 1)], False, False, w_sd, w_sl, False, False, w_dh))
                        progressed = True
                        if len(picked_cat) >= target_n:
                            break
                if st["extra_idx"] >= len(extra_raw):
                    st["extra_idx"] = 0
                    st["extra_round"] += 1
                if not progressed:
                    if not any(st["extra_round"] < len(w[0]) for w in extra_raw):
                        break
            if len(picked_cat) < target_n:
                st["exhausted"] = True

        # Initial pull: draw tentative per-category quotas first to avoid scanning/skipping unneeded extra docs,
        # then top up non-exhausted categories if any category ran short.
        if weights is not None or auto_equal_cats:
            tent_w = weights if weights is not None else {c: 1.0 / float(len(by_cat)) for c in sorted(by_cat)}
            try:
                init_caps = _allocate_counts({c: int(max_rows) for c in sorted(by_cat)}, int(max_rows), tent_w)
            except IngestError as e:
                raise EvalError(str(e)) from None
            for cat in sorted(by_cat):
                _fill_cat(cat, init_caps.get(cat, 0))
            if sum(len(cat_state[c]["picked"]) for c in by_cat) < int(max_rows):
                for cat in sorted(by_cat):
                    if not cat_state[cat]["exhausted"]:
                        _fill_cat(cat, int(max_rows))
        else:
            for cat in sorted(by_cat):
                if len(by_cat) == 1:
                    cap_c = int(max_rows)
                else:
                    share = float(cat_chars[cat]) / float(tot_chars)
                    cap_c = min(int(max_rows), max(1, int(math.ceil(int(max_rows) * share * 1.5)) + 16))
                _fill_cat(cat, cap_c)

        rows_by_cat: dict[str, list[PickedItem]] = {}
        any_capped_unweighted = False
        for cat in sorted(by_cat):
            picked_cat = cat_state[cat]["picked"]
            if weights is None and len(by_cat) > 1 and not cat_state[cat]["exhausted"]:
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
            raise EvalError("Evaluation text sources produced 0 valid documents with >= 2 tokens")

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

        for cat in sorted(take):
            for doc_ids, scored_spans, is_chat, asst_masked, sub_dom, sub_lang, was_trunc, was_fb, d_hash in rows_by_cat[cat][: take[cat]]:
                selected.append((cat, doc_ids, scored_spans, is_chat, asst_masked, sub_dom, sub_lang, was_trunc, was_fb, d_hash))
        rng.shuffle(selected)

    r = len(selected)
    s = min(int(seq_len), max(len(item[1]) for item in selected))
    ids = torch.full((r, s), pad_id, dtype=torch.int64)
    valid_mask = torch.zeros((r, s - 1), dtype=torch.bool)
    score_mask = torch.zeros((r, s - 1), dtype=torch.bool)
    row_cats: list[str] = []
    row_sub_domains: list[str | None] = []
    row_sub_langs_out: list[str | None] = []
    row_doc_hashes: list[str | None] = []
    row_lengths: list[int] = []
    n_chat_rows = 0
    n_asst_masked_rows = 0
    n_empty_masked = 0
    n_trunc_long_ctx = 0

    for row_i, (cat, doc_ids, scored_spans, is_chat, asst_masked, sub_dom, sub_lang, was_trunc, was_empty, d_hash) in enumerate(selected):
        dlen = len(doc_ids)
        ids[row_i, :dlen] = torch.tensor(doc_ids, dtype=torch.int64)
        valid_mask[row_i, : dlen - 1] = True
        for ps, pe in scored_spans:
            score_mask[row_i, ps:pe] = True
        eff_cat = str(override_category) if override_category is not None else cat
        row_cats.append(eff_cat)
        row_sub_domains.append(sub_dom)
        row_sub_langs_out.append(sub_lang)
        row_doc_hashes.append(d_hash)
        row_lengths.append(dlen)
        if is_chat:
            n_chat_rows += 1
        if asst_masked:
            n_asst_masked_rows += 1
        if was_empty:
            n_empty_masked += 1
        if eff_cat == "long_context" and was_trunc:
            n_trunc_long_ctx += 1
    if n_empty_masked > 0:
        warnings.warn(
            f"_load_eval_tokens: {n_empty_masked}/{r} chat row(s) had 0 assistant tokens in window "
            "and were masked all-False (0 scored tokens).",
            UserWarning,
            stacklevel=2,
        )

    if len(src_meta) == 1 and isinstance(src_meta[0].get("sha256"), str):
        sha = str(src_meta[0]["sha256"])
    else:
        sha = hashlib.sha256(json.dumps(src_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    ids_sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    scored_n = int(score_mask.sum().item())
    valid_n = int(valid_mask.sum().item())

    info: dict = {
        "source": ", ".join(text_specs), "rows": r, "seq_len": s,
        "tokens_evaluated": scored_n, "scored_tokens": scored_n, "total_valid_tokens": valid_n,
        "score_tokens_mode": score_mode, "kl_mask_mode": kl_mask_mode,
        "kl_mask_summary": build_kl_mask_summary(scored_n, valid_n, 0, empty_masked_rows=n_empty_masked),
        "empty_masked_rows": int(n_empty_masked),
        "fallback_unmasked_rows": 0,
        "unpacked_single_doc": True,
        "chat_rows": n_chat_rows, "assistant_masked_rows": n_asst_masked_rows,
        "skipped_no_asst_docs": int(skipped_no_asst), "truncated_long_context_docs": int(n_trunc_long_ctx),
        "sha256": sha, "ids_sha256": ids_sha, "trimmed_ids_sha256": ids_sha, "row_lengths": row_lengths,
        "row_doc_hashes": row_doc_hashes,
    }
    _attach_tag_summaries(info, row_categories=row_cats, row_sub_domains=row_sub_domains, row_sub_langs=row_sub_langs_out)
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
    row_sub_domains: list[str | None] | None = None,
    row_sub_langs: list[str | None] | None = None,
    score_tokens_mode: str = "auto",
    kl_mask_mode: str = "auto",
) -> tuple[torch.Tensor, dict]:
    if ids.dim() != 2 or ids.shape[0] < 1 or ids.shape[1] < 2:
        raise EvalError(f"Evaluation tokens from {source!r} must have shape [rows>=1, seq_len>=2], got {tuple(ids.shape)}")
    r, s = min(int(ids.shape[0]), int(max_rows)), min(int(ids.shape[1]), int(seq_len))
    if s < 2:
        raise EvalError(f"--seq-len must be >= 2 for next-token evaluation, got {s}")
    trimmed = ids[:r, :s].contiguous()
    trimmed_ids_sha = hashlib.sha256(trimmed.numpy().tobytes()).hexdigest()
    n_tok = r * (s - 1)
    info: dict = {
        "source": source, "rows": r, "seq_len": s, "tokens_evaluated": n_tok, "scored_tokens": n_tok,
        "total_valid_tokens": n_tok, "score_tokens_mode": score_tokens_mode, "kl_mask_mode": kl_mask_mode,
        "kl_mask_summary": build_kl_mask_summary(n_tok, n_tok, 0, empty_masked_rows=0),
        "empty_masked_rows": 0,
        "fallback_unmasked_rows": 0,
        "unpacked_single_doc": False,
        "sha256": sha256, "ids_sha256": ids_sha256 or trimmed_ids_sha, "trimmed_ids_sha256": trimmed_ids_sha,
        "row_lengths": [s] * r,
    }
    _attach_tag_summaries(info, row_categories=row_categories, row_sub_domains=row_sub_domains, row_sub_langs=row_sub_langs, n_rows=r)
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


def check_calib_doc_overlap(
    quant_path: Path,
    eval_doc_hashes: list[str | None] | None,
    *,
    row_categories: list[str] | None = None,
) -> tuple[int, dict[str, int]]:
    """Cross-check normalized eval document hashes against ``fitq_stats.json`` ``calib_doc_hashes``.

    Returns ``(overlap_count, overlap_by_domain)``. Safe no-op ``(0, {})`` when ``fitq_stats.json``
    or ``calib_doc_hashes`` is absent (older checkpoints) or ``eval_doc_hashes`` is empty.
    """
    if not eval_doc_hashes:
        return 0, {}
    stats_path = Path(quant_path).parent / "fitq_stats.json"
    if not stats_path.is_file():
        return 0, {}
    try:
        st = json.loads(stats_path.read_text(encoding="utf-8"))
    except Exception:
        return 0, {}
    raw_hashes = st.get("calib_doc_hashes") if isinstance(st, dict) else None
    if not isinstance(raw_hashes, list) or not raw_hashes:
        return 0, {}
    calib_set = {str(h) for h in raw_hashes if isinstance(h, str) and h}
    if not calib_set:
        return 0, {}

    overlap_count = 0
    by_dom: dict[str, int] = {}
    has_cats = isinstance(row_categories, list) and len(row_categories) == len(eval_doc_hashes)
    for idx, dh in enumerate(eval_doc_hashes):
        if isinstance(dh, str) and dh in calib_set:
            overlap_count += 1
            if has_cats:
                dom = str(row_categories[idx])
                by_dom[dom] = by_dom.get(dom, 0) + 1
    return overlap_count, dict(sorted(by_dom.items()))


def compute_token_diagnostics(
    scored: dict[str, Any],
    score_mask_np,
    *,
    by_domain: dict[str, dict] | None = None,
    by_sub_domain: dict[str, dict] | None = None,
) -> dict[str, Any] | None:
    """Compute lightweight token diagnostics (high-entropy pivot-token KL & reasoning domain summary).

    Uses already-computed per-token ``kl``, ``top1``, and ``top1_prob`` arrays with zero extra forward passes.
    """
    mask = np.asarray(score_mask_np, dtype=np.bool_).reshape(-1)
    n_tot = int(mask.sum())
    if n_tot <= 0:
        return None
    diag: dict[str, Any] = {}
    top1_prob = scored.get("top1_prob")
    kl_arr = scored.get("kl")
    top1_arr = scored.get("top1")
    if top1_prob is not None and kl_arr is not None and top1_arr is not None:
        p1 = np.asarray(top1_prob, dtype=np.float64).reshape(-1)[mask]
        kl_f = np.asarray(kl_arr, dtype=np.float64).reshape(-1)[mask]
        t1_f = np.asarray(top1_arr, dtype=np.bool_).reshape(-1)[mask]
        piv = p1 < 0.50
        conf = p1 >= 0.90
        n_piv = int(piv.sum())
        n_conf = int(conf.sum())
        if n_piv > 0:
            piv_kl = float(kl_f[piv].mean())
            diag["pivot_tokens"] = {
                "threshold_top1_prob_lt": 0.50,
                "count": n_piv,
                "share": round(n_piv / float(n_tot), 4),
                "kl_mean": piv_kl,
                "top1_match": float(t1_f[piv].mean()),
            }
        if n_conf > 0:
            conf_kl = float(kl_f[conf].mean())
            diag["confident_tokens"] = {
                "threshold_top1_prob_ge": 0.90,
                "count": n_conf,
                "share": round(n_conf / float(n_tot), 4),
                "kl_mean": conf_kl,
            }
            if n_piv > 0 and conf_kl > 1e-9:
                diag["pivot_to_confident_kl_ratio"] = round(float(kl_f[piv].mean()) / conf_kl, 3)

    if isinstance(by_domain, dict) and by_domain:
        reasoning_keys = [k for k in ("agentic", "code", "stem") if k in by_domain]
        if reasoning_keys:
            diag["reasoning_domains"] = {
                "domains": reasoning_keys,
                "kl_mean": float(sum(float(by_domain[k]["kl_mean"]) for k in reasoning_keys) / len(reasoning_keys)),
                "by_domain": {k: float(by_domain[k]["kl_mean"]) for k in reasoning_keys},
            }
    if isinstance(by_sub_domain, dict) and by_sub_domain:
        cot_keys = [k for k in sorted(by_sub_domain) if any(t in k.lower() for t in ("math", "stem", "code", "tool", "agent", "reason"))]
        if cot_keys:
            diag["reasoning_sub_domains"] = {
                "count": len(cot_keys),
                "kl_mean": float(sum(float(by_sub_domain[k]["kl_mean"]) for k in cot_keys) / len(cot_keys)),
            }
    return diag or None


compute_ext11_diagnostics = compute_token_diagnostics


class EvalArgumentParser(argparse.ArgumentParser):
    """Support positional ``fitq eval ORIG QUANT`` alongside ``--orig`` / ``--quant`` and ``--help-all``."""

    def parse_args(self, args=None, namespace=None):
        raw = list(sys.argv[1:] if args is None else args)
        if "--help-all" in raw:
            kw = getattr(self, "_eval_help_all_kwargs", None)
            if kw is not None:
                build_eval_parser(**kw, show_all=True).print_help()
                raise SystemExit(0)
        ns = super().parse_args(raw, namespace)
        po, oo = getattr(ns, "orig_pos", None), getattr(ns, "orig", None)
        pq, oq = getattr(ns, "quant_pos", None), getattr(ns, "quant", None)
        if po and oo and po != oo:
            self.error(f"orig model specified twice: positional {po!r} and --orig {oo!r}")
        if pq and oq and pq != oq:
            self.error(f"quant model specified twice: positional {pq!r} and --quant {oq!r}")
        ns.orig = oo or po
        ns.quant = oq or pq
        if not ns.orig:
            self.error("ORIG model is required (pass positional ORIG QUANT or --orig PATH --quant PATH)")
        if not ns.quant:
            self.error("QUANT model is required (pass positional ORIG QUANT or --orig PATH --quant PATH)")
        return ns


class _ExplicitEvalFlagAction(argparse.Action):
    """Store an option value while recording ``_<dest>_explicit = True``."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def build_eval_parser(
    *,
    default_eval_rows: int,
    default_long_eval_rows: int,
    default_eval_seq_len: int,
    default_long_eval_seq_len: int,
    activation_routes: tuple[str, ...],
    show_all: bool = False,
) -> argparse.ArgumentParser:
    H = (lambda text: text) if show_all else (lambda _text: argparse.SUPPRESS)
    p = EvalArgumentParser(
        prog="fitq eval",
        description="Measure held-out accuracy (KL divergence, top-1 match, and perplexity) of a FITQ 2.0 model vs. its original checkpoint.",
        epilog=(None if show_all else "Run 'fitq eval --help-all' for advanced evaluation flags."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p._eval_help_all_kwargs = {
        "default_eval_rows": default_eval_rows,
        "default_long_eval_rows": default_long_eval_rows,
        "default_eval_seq_len": default_eval_seq_len,
        "default_long_eval_seq_len": default_long_eval_seq_len,
        "activation_routes": activation_routes,
    }
    g_core = p.add_argument_group("Everyday Options")
    g_core.add_argument("orig_pos", nargs="?", default=None, metavar="ORIG", help="Original Hugging Face model directory or Hub repo ID")
    g_core.add_argument("quant_pos", nargs="?", default=None, metavar="QUANT", help="Quantized FITQ 2.0 model folder")
    p.add_argument("--orig", default=None, help=argparse.SUPPRESS)
    p.add_argument("--quant", default=None, help=argparse.SUPPRESS)
    g_core.add_argument("--eval-set", dest="text", action="append", required=False, default=None, metavar="SRC",
                        help="Custom held-out evaluation set (.jsonl/.jsonl.gz/.txt/dir/packed/hf:dataset; default: bundled 7-domain held-out set)")
    p.add_argument("--text", dest="text", action="append", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    g_core.add_argument("--suite", dest="suites", action="append", required=False, default=None, metavar="NAME=SRC",
                        help="Evaluate multiple named suites in a single pass over model layers (repeatable, e.g. --suite wiki=wiki.jsonl --suite default=default)")
    g_core.add_argument("--out-dir", dest="out_dir", default=None, metavar="DIR",
                        help="Write per-suite JSON reports (DIR/<name>.json) when using --suite")
    g_core.add_argument("--full", action="store_true",
                        help=(
                            f"Evaluate all bundled rows (mutually exclusive with --rows; default is "
                            f"{default_eval_rows} @ {default_eval_seq_len} + {default_long_eval_rows} @ {default_long_eval_seq_len})"
                        ))
    g_core.add_argument("--rows", type=int, default=None,
                        help=f"Number of evaluation documents; disables the {default_long_eval_seq_len}-token long-context pass (default: {default_eval_rows} @ {default_eval_seq_len} + {default_long_eval_rows} @ {default_long_eval_seq_len})")
    g_core.add_argument("--no-long", action="store_true",
                        help=f"Skip the {default_long_eval_seq_len}-token long-context pass")
    g_core.add_argument("--gpus", default="auto", metavar="auto|IDS", action=_ExplicitEvalFlagAction,
                        help="GPUs to use: auto (default: all visible GPUs) or comma-separated IDs (e.g. 0,1)")
    g_core.add_argument("-o", "--out", default=None, metavar="REPORT.json", help="Write JSON evaluation report to FILE")
    g_core.add_argument("--json", action="store_true", help="Print JSON report to stdout instead of formatted table")
    g_core.add_argument("--help-all", action="store_true", help=argparse.SUPPRESS)

    g_adv = p.add_argument_group("Advanced")
    g_adv.add_argument("--seq-len", type=int, default=None,
                       help=H(f"Maximum sequence length per row (default: {default_eval_seq_len} + {default_long_eval_seq_len} on bundled eval; {default_eval_seq_len} for custom --eval-set)"))
    g_adv.add_argument("--domain-weights", default=None, metavar="SPEC",
                       help=H("Optional per-domain row weights (e.g. code=0.5,chat=0.5)"))
    g_adv.add_argument("--score-tokens", choices=list(SCORE_TOKEN_MODES), default="auto",
                       help=H("Which tokens to score: auto (default: assistant replies on chat, all tokens on raw text), assistant, or all"))
    g_adv.add_argument("--activation", choices=list(activation_routes), default="a8",
                       help=H("Activation quantization simulation: a8 (default, rotated INT8) or a16 (16-bit)"))
    g_adv.add_argument("--sim-tp", type=int, default=1, metavar="N",
                       help=H("Simulate TP=N per-rank A8 activation quantization & reduction (default: 1)"))
    g_adv.add_argument("--logit-chunk", type=int, default=256, help=H("Tokens per fp32 logit scoring chunk (default: 256)"))
    g_adv.add_argument("--device", default="auto", help=H("Single-device override: auto (default), cuda, mps, cuda:0, or cpu"))
    g_adv.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help=H("Layer execution dtype (default: bf16)"))
    g_adv.add_argument("--model-settings", default=None, metavar="FILE", help=H("Explicit model settings JSON path"))
    g_adv.add_argument("--max-ram", "--max-host-ram", dest="max_host_ram", default=None, metavar="SIZE",
                       help=H("Cap host RAM used for evaluation hidden states (e.g. 64G); excess passes spill cleanly to disk"))
    g_adv.add_argument("--ref-cache", dest="ref_cache", default="auto", metavar="auto|PATH|off",
                       help=H("BF16 teacher hidden-state cache: auto (default, bounded LRU), explicit dir PATH, or off"))
    g_adv.add_argument("--dump-flips", default=None, metavar="FLIPS.jsonl", help=H("Dump per-token high-confidence flip records as JSONL"))
    g_adv.add_argument("--shard", dest="mh_shard", default=None, metavar="K/M",
                       help=H("Multi-host shard index/count (e.g. 0/2 on lead host, 1/2 on peer host; requires --shard-dir)"))
    g_adv.add_argument("--shard-dir", dest="shard_dir", default=None, metavar="DIR",
                       help=H("Shared directory (e.g. NFS) for multi-host eval plan and shard .npz receipts"))
    g_adv.add_argument("--shard-timeout", dest="shard_timeout", type=float, default=7200.0, metavar="SEC",
                       help=H("Max seconds to wait for peer multi-host eval plan/shards (default: 7200)"))
    g_adv.add_argument("--trust-remote-code", action="store_true", help=H("Allow custom HF model/tokenizer code"))
    p.add_argument("--_shard", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_shard-plan", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_shard-out", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_quiet", action="store_true", help=argparse.SUPPRESS)
    return p


def format_eval_report(r: dict) -> str:
    m = r["metrics"]
    act = str(r.get("activation_route", "a16")).upper()
    a8_n = int(r.get("a8_matrices", 0))
    a8_blk = r.get("a8_block_size")
    if act == "A8":
        if a8_blk is not None:
            act_str = f"{act} (block-{int(a8_blk)}, FORMAT.md, {a8_n:,} rotated matrices)"
        else:
            act_str = f"{act} (FORMAT.md, {a8_n:,} rotated matrices)"
    else:
        act_str = f"{act} ({r.get('dtype', 'bf16')})"
    score_mode = str(r.get("score_tokens_mode", r.get("text", {}).get("score_tokens_mode", "all")))
    kl_mask_mode = str(r.get("kl_mask_mode", "off" if score_mode == "all" else "auto"))
    unpacked = bool(r.get("unpacked_single_doc", r.get("text", {}).get("unpacked_single_doc", False)))
    scored_n = int(r.get("scored_tokens", r.get("tokens_evaluated", 0)))
    valid_n = int(r.get("total_valid_tokens", scored_n))
    doc_mode = "unpacked single-doc" if unpacked else "pre-packed"
    passes = r.get("text", {}).get("passes")
    if isinstance(passes, list) and len(passes) >= 2:
        pass_desc = " + ".join(f"{int(p['rows'])}x{int(p['seq_len'])}" for p in passes)
        text_summary = f"{r['text']['rows']} rows ({pass_desc}), {doc_mode}"
    else:
        text_summary = f"{r['text']['rows']} rows x {r['text']['seq_len']} tok, {doc_mode}"
    lines = [
        "FITQ Held-Out Evaluation Report",
        "=" * 72,
        f"  Original model:     {r['orig_model']}",
        f"  Quantized model:    {r['quant_model']}",
        f"  Evaluation text:    {r['text']['source']} ({text_summary})",
        f"  Token scoring:      mode={score_mode}, kl_mask={kl_mask_mode}, scored={scored_n:,} / {valid_n:,} valid predictions",
        f"  Activation route:   {act_str}",
        f"  Tensors applied:    {r['tensors_applied']:,} across {r['layers_evaluated']} layer pass(es) ({r['elapsed_s']:.1f}s)",
        "-" * 72,
    ]
    dom_mac_top = r.get("domain_macro")
    if isinstance(dom_mac_top, dict) and isinstance(dom_mac_top.get("all_domains"), dict):
        dm_all = dom_mac_top["all_domains"]
        dm_core = dom_mac_top.get("core_domains") if isinstance(dom_mac_top.get("core_domains"), dict) else None
        dm_2k = dom_mac_top.get("domains_2k") if isinstance(dom_mac_top.get("domains_2k"), dict) else None
        if isinstance(dm_all.get("kl_geom_mean"), (int, float)) and float(dm_all["kl_geom_mean"]) > 0.0:
            core_s = ""
            if dm_core and isinstance(dm_core.get("kl_geom_mean"), (int, float)):
                ml_kl = m.get("multilingual_kl_mean")
                ml_s = f", multilingual={float(ml_kl):.6f}" if isinstance(ml_kl, (int, float)) else ""
                core_s = f"; core-{dm_core['domain_count']}={float(dm_core['kl_geom_mean']):.6f}{ml_s}"
            lines.append(
                f"  Domain Geom Mean:   {float(dm_all['kl_geom_mean']):.6f} nats/tok  "
                f"({dm_all['domain_count']} domains{core_s})"
            )
        extra_2k = f"; 2K domains={dm_2k['kl_mean']:.6f}" if dm_2k else ""
        lines.append(
            f"  Equal-Domain Macro: {dm_all['kl_mean']:.6f} nats/tok  "
            f"({dm_all['domain_count']} domains{extra_2k})"
        )
    elif isinstance(m.get("domain_macro_kl_mean"), (int, float)):
        lines.append(f"  Equal-Domain Macro: {float(m['domain_macro_kl_mean']):.6f} nats/tok")
    if "row_kl_median" in m:
        p90_s = f"p90={m['row_kl_p90']:.4f}, " if isinstance(m.get("row_kl_p90"), (int, float)) else ""
        max_s = f"worst_row={m['row_kl_max']:.4f}" if isinstance(m.get("row_kl_max"), (int, float)) else ""
        spread_s = f"  ({p90_s}{max_s})" if (p90_s or max_s) else ""
        lines.append(f"  Doc Median KL:      {m['row_kl_median']:.6f} nats/doc{spread_s}")
    if "kl_macro_mean" in m:
        doc_n, eff_n = m.get("doc_count", r.get("text", {}).get("rows")), m.get("eff_n")
        doc_s = (
            f"  (docs={int(doc_n)}, eff_n={eff_n:.1f})" if isinstance(doc_n, (int, float)) and isinstance(eff_n, (int, float))
            else (f"  (docs={int(doc_n)})" if isinstance(doc_n, (int, float)) else "")
        )
        lines.append(f"  Forward KL (macro): {m['kl_macro_mean']:.6f} nats/doc{doc_s}")
    lines.append(
        f"  Forward KL (pooled):{m['kl_mean']:10.6f} nats/tok  (p95={m['kl_p95']:.4f}, p99={m['kl_p99']:.4f}, max={m['kl_max']:.4f})"
    )
    if "rev_kl_mean" in m:
        parts = [
            f"{lbl}={m[k]:{fmt}}"
            for k, lbl, fmt in (("rev_kl_macro_mean", "macro", ".6f"), ("rev_kl_p95", "p95", ".4f"), ("rev_kl_max", "max", ".4f"))
            if isinstance(m.get(k), (int, float))
        ]
        lines.append(f"  Reverse KL (mean):  {m['rev_kl_mean']:.6f} nats/tok" + (f"  ({', '.join(parts)})" if parts else ""))
    if "row_kl_median" in m and "row_kl_max" in m:
        lines.append(f"  Row KL spread:      median={m['row_kl_median']:.6f}  worst_row={m['row_kl_max']:.6f} nats/tok")
    if isinstance(diag := r.get("diagnostics"), dict) and diag:
        piv = diag.get("pivot_tokens")
        conf = diag.get("confident_tokens")
        rdom = diag.get("reasoning_domains")
        d_parts: list[str] = []
        if isinstance(piv, dict):
            d_parts.append(f"pivot(p<0.5) KL={piv['kl_mean']:.5f} ({piv['share'] * 100:.1f}% tok, top1={piv['top1_match'] * 100:.1f}%)")
        if isinstance(conf, dict):
            d_parts.append(f"confident(p>=0.9) KL={conf['kl_mean']:.5f}")
        if isinstance(rdom, dict):
            d_parts.append(f"reasoning({'/'.join(rdom['domains'])}) KL={rdom['kl_mean']:.5f}")
        if d_parts:
            lines.append(f"  Token Diagnostics:  {'; '.join(d_parts)}")
    lines.extend([
        f"  Top-1 agreement:    {m['top1_match'] * 100:.2f}%  (top-5: {m['top5_match'] * 100:.2f}%)",
        f"  HC flips (p>=0.90): {m['hc_flip_rate'] * 100:.4f}%  ({m['hc_flips']:,} / {m['hc_total']:,})",
        f"  Perplexity:         {m['ppl_quant']:.3f} vs. {m['ppl_orig']:.3f} orig  ({m['delta_ppl']:+.3f} / {m['rel_delta_ppl_pct']:+.2f}%)",
    ])
    if by_domain := r.get("by_domain"):
        lines.extend([
            "-" * 72, "  By Domain:",
            f"  {'Domain':<13s} {'Docs':>4s} {'Tokens':>8s} {'KL mean':>9s} {'KL macro':>9s} {'RevKL':>9s} {'Top-1':>7s} {'HC flips':>13s} {'dPPL':>7s}",
        ])
        low_domains: list[str] = []
        for cat, dm in by_domain.items():
            hc_s = f"{dm['hc_flip_rate'] * 100:.3f}% ({dm['hc_flips']})"
            kmac_s = f"{dm['kl_macro_mean']:.5f}" if isinstance(dm.get("kl_macro_mean"), (int, float)) else "-"
            rkl_s = f"{dm['rev_kl_mean']:.5f}" if isinstance(dm.get("rev_kl_mean"), (int, float)) else "-"
            lines.append(
                f"  {cat:<13s} {int(dm.get('doc_count', dm.get('rows', 0))):>4d} {dm['tokens_evaluated']:>8,d} {dm['kl_mean']:>9.5f} {kmac_s:>9s} {rkl_s:>9s}"
                f" {dm['top1_match'] * 100:>6.2f}% {hc_s:>13s} {dm['rel_delta_ppl_pct']:>+6.2f}%"
            )
            if dm.get("low_sample_warning"):
                low_domains.append(cat)
        if low_domains:
            lines.append(f"  Note: low token count (<{LOW_DOMAIN_TOKENS:,} tok) in domain(s): {', '.join(low_domains)} (increase --rows for tighter per-domain confidence).")
        if isinstance(dom_mac := r.get("domain_macro"), dict):
            for m_key, m_lbl in (("all_domains", "domains"), ("domains_2k", "2K domains, excl. long_context")):
                if isinstance(dm_i := dom_mac.get(m_key), dict):
                    rkl_s = f", RevKL={dm_i['rev_kl_mean']:.5f}" if isinstance(dm_i.get("rev_kl_mean"), (int, float)) else ""
                    lines.append(
                        f"  Equal-domain macro ({dm_i['domain_count']} {m_lbl}): KL={dm_i['kl_mean']:.5f} (item={dm_i['kl_macro_mean']:.5f}){rkl_s}, Top-1={dm_i['top1_match'] * 100:.2f}%"
                    )
    if by_sub_domain := r.get("by_sub_domain"):
        lines.extend([
            "-" * 72, "  By Sub-Domain:",
            f"  {'Sub-Domain':<22s} {'Domain':<12s} {'Docs':>4s} {'EffN':>5s} {'Tokens':>8s} {'KL mean':>9s} {'KL macro':>9s} {'KL p99':>8s} {'Top-1':>7s} {'HC flips':>19s}",
        ])
        for sd, sm in by_sub_domain.items():
            hc_s = f"{sm['hc_flip_rate'] * 100:.3f}% ({sm['hc_flips']}, >={float(sm.get('hc_threshold', DEFAULT_HC_THRESHOLD)):.1f})"
            lines.append(
                f"  {sd:<22s} {str(sm.get('domain', '-')):<12s} {int(sm.get('doc_count', sm.get('rows', 0))):>4d} "
                f"{float(sm.get('eff_n', 0.0)):>5.1f} {int(sm.get('scored_tokens', sm.get('tokens_evaluated', 0))):>8,d} "
                f"{sm['kl_mean']:>9.5f} {sm['kl_macro_mean']:>9.5f} {sm['kl_p99']:>8.4f} {sm['top1_match'] * 100:>6.2f}% {hc_s:>19s}"
            )
    if by_pos := r.get("by_position"):
        lines.extend([
            "-" * 72, "  By Position Bucket:",
            f"  {'Positions':<16s} {'Tokens':>9s} {'KL mean':>10s} {'Top-1':>8s} {'HC flips':>14s} {'dPPL':>8s}",
        ])
        for label, pm in by_pos.items():
            hc_s = f"{pm['hc_flip_rate'] * 100:.3f}% ({pm['hc_flips']})"
            lines.append(f"  {label:<16s} {pm['tokens_evaluated']:>9,d} {pm['kl_mean']:>10.6f} {pm['top1_match'] * 100:>7.2f}% {hc_s:>14s} {pm['rel_delta_ppl_pct']:>+7.2f}%")
    lines.append("=" * 72)
    if r.get("in_sample_warning"):
        lines.append("  WARNING: evaluation text SHA-256 matches calibration text (in-sample, not held-out).")
    for w in r.get("warnings") or ():
        lines.append(f"  WARNING: {w}")
    return "\n".join(lines)


def split_mixed_length_eval_tensors(
    ids: torch.Tensor,
    score_mask: torch.Tensor,
    text_info: dict[str, Any],
    *,
    short_cap: int = 4096,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[str, Any],
    torch.Tensor | None,
    torch.Tensor | None,
    dict[str, Any] | None,
]:
    """Auto-split a mixed-length single-doc eval tensor into short (``<= short_cap``) and long (``> short_cap``) passes.

    Prevents padding hundreds of short documents up to a few 16K/32K documents (which otherwise inflates
    streaming hidden-state host RAM by 4-8x on large MoE/mHC models) while remaining bit-identical.
    """
    if not text_info.get("unpacked_single_doc", False):
        return ids, score_mask, text_info, None, None, None
    n_rows, seq_w = int(ids.shape[0]), int(ids.shape[1])
    if n_rows < 2 or seq_w <= int(short_cap):
        return ids, score_mask, text_info, None, None, None
    raw_lens = text_info.get("row_lengths")
    if not isinstance(raw_lens, list) or len(raw_lens) != n_rows:
        return ids, score_mask, text_info, None, None, None

    lens = [int(x) for x in raw_lens]
    short_idx = [i for i, l in enumerate(lens) if l <= int(short_cap)]
    long_idx = [i for i, l in enumerate(lens) if l > int(short_cap)]
    if not short_idx or not long_idx:
        return ids, score_mask, text_info, None, None, None

    def _slice_pass(idxs: list[int], pass_idx: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        sub_lens = [lens[i] for i in idxs]
        w = max(2, min(seq_w, max(sub_lens)))
        idx_t = torch.tensor(idxs, dtype=torch.long)
        sub_ids = ids.index_select(0, idx_t)[:, :w].contiguous()
        sub_sm = score_mask.index_select(0, idx_t)[:, : w - 1].contiguous()
        sub_ti: dict[str, Any] = dict(text_info)
        sc_tok = int(sub_sm.sum().item())
        val_tok = sum(max(0, min(l, w) - 1) for l in sub_lens)
        fb_rows = int(text_info.get("fallback_unmasked_rows", 0)) if pass_idx == 0 else 0
        emp_rows = int(text_info.get("empty_masked_rows", 0)) if pass_idx == 0 else 0
        sha = _combined_trimmed_sha256([(sub_ids, sub_lens)])
        sub_ti.update({
            "rows": len(idxs),
            "seq_len": int(w),
            "tokens_evaluated": sc_tok,
            "scored_tokens": sc_tok,
            "total_valid_tokens": val_tok,
            "fallback_unmasked_rows": fb_rows,
            "empty_masked_rows": emp_rows,
            "kl_mask_summary": build_kl_mask_summary(sc_tok, val_tok, fb_rows, empty_masked_rows=emp_rows),
            "row_lengths": sub_lens,
            "ids_sha256": sha,
            "trimmed_ids_sha256": sha,
            # Keep aggregate counters on pass 0 only so _build_eval_report sums stay exact
            "chat_rows": int(text_info.get("chat_rows", 0)) if pass_idx == 0 else 0,
            "assistant_masked_rows": int(text_info.get("assistant_masked_rows", 0)) if pass_idx == 0 else 0,
            "skipped_no_asst_docs": int(text_info.get("skipped_no_asst_docs", 0)) if pass_idx == 0 else 0,
            "truncated_long_context_docs": int(text_info.get("truncated_long_context_docs", 0)) if pass_idx == 0 else 0,
        })
        for key in ("row_categories", "row_sub_domains", "row_sub_langs", "row_doc_hashes"):
            vals = text_info.get(key)
            if isinstance(vals, list) and len(vals) == n_rows:
                sub_ti[key] = [vals[i] for i in idxs]
        _attach_tag_summaries(
            sub_ti,
            row_categories=sub_ti.get("row_categories"),
            row_sub_domains=sub_ti.get("row_sub_domains"),
            row_sub_langs=sub_ti.get("row_sub_langs"),
        )
        return sub_ids, sub_sm, sub_ti

    ids_1, sm_1, ti_1 = _slice_pass(short_idx, 0)
    ids_2, sm_2, ti_2 = _slice_pass(long_idx, 1)
    return ids_1, sm_1, ti_1, ids_2, sm_2, ti_2
