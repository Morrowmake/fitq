# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Outside-user calibration text ingestion (D1): plain text, JSONL, directories, categories, or HF datasets.

Accepts any of:
  1. Existing ``sampletext`` or ``fitq-calib-ingest/1`` directory (``tokens.pt`` + ``manifest.json``) -> used directly.
  2. Plain ``.jsonl`` file (lines with ``{"text": ...}``, ``{"content": ...}``, ``{"code": ...}``,
     ``{"messages": [...]}``, ``{"conversations": [...]}``, ``{"prompt": ..., "completion"|"response": ...}``,
     ``{"instruction": ..., "output": ...}``, ``{"question": ..., "answer": ...}``, or
     ``{"problem": ..., "solution": ...}``; optional ``"category"`` / ``"kind"`` tag per record).
  3. Plain ``.txt`` file (paragraphs/text chunked into fixed-length calibration rows).
  4. Directory of ``.jsonl`` / ``.txt`` files (plain uncategorized files work as one uniform bucket!).
  5. ``category=path.jsonl`` (or ``category=path.txt``) pairs (comma-separated or list), with optional
     ``--domain-weights code=0.6,chat=0.4`` weighting.
  6. HuggingFace dataset identifier (``hf:<dataset>`` or ``org/dataset``) when online/cached.

Deterministically tokenizes with the source model's tokenizer and packs into:
  ``<out_dir>/tokens.pt`` (``int64 [rows, seq_len]``) + ``<out_dir>/manifest.json`` (``fitq-calib-ingest/1``).
Resumable when the input signature matches an existing packed directory.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json
from fitq.text.chat import (
    _SHAREGPT_ROLE_MAP,
    _extract_message_content,
    _extract_reasoning_text,
    _extract_record_chat_or_text,
    _extract_record_tools,
    _has_reasoning_trace,
    _merge_leading_system_messages,
    _message_char_len,
    _normalize_tool_calls,
)
from fitq.text.hf_calib import (
    HFDatasetSpec,
    LOCAL_FILE_EXTS as _LOCAL_FILE_EXTS,
    effective_vocab_size,
    find_local_calibration_jsonl,
    is_hf_dataset_spec,
    parse_hf_dataset_spec,
    resolve_hf_calibration_repo,
    validate_token_ids_and_masks,
)
from fitq.text.kl_mask import (
    DEFAULT_RAW_BURN_IN,
    allocate_single_doc_rows_by_tokens,
    build_raw_token_kl_mask,
    build_token_kl_mask_from_spans,
    select_chat_window_start,
    window_truncates_inside_think,
)
from fitq.text.long_calib import (
    DEFAULT_LONG_CALIB_ROWS, DEFAULT_LONG_CALIB_SEQ_LEN,
    select_long_context_rows as _select_long_context_rows_impl,
    validate_long_calib_args as _validate_long_calib_args,
    write_long_calib_files as _write_long_calib_files,
)
from fitq.text.schema import (
    DEFAULT_V4_CALIB_DOMAIN_WEIGHTS,
    DEFAULT_V4_EVAL_DOMAIN_WEIGHTS,
    DEFAULT_V5_CALIB_DOMAIN_WEIGHTS,
    DEFAULT_V5_EVAL_DOMAIN_WEIGHTS,
    allocate_counts as _schema_allocate_counts,
    default_calib_domain_weights_for,
    extract_record_tags,
    load_hf_tokenizer,
    open_text_maybe_gz as _open_text_auto,
    reasoning_tag_pairs,
    structured_doc_hash,
    validate_or_resolve_calib_domain_weights,
)


from fitq.text.stream import (
    StructuredDoc,
    extract_thinking_controls as _extract_thinking_controls,
    iter_jsonl_structured as _stream_iter_jsonl_structured,
    iter_plan_structured_documents as _stream_iter_plan_structured_documents,
)

INGEST_FORMAT = "fitq-calib-ingest/1"
TEXT_EXTS = (".jsonl", ".txt", ".jsonl.gz", ".txt.gz")
DEFAULT_CALIB_PATH = Path(__file__).resolve().parent / "default_calib.jsonl.gz"
DEFAULT_EVAL_PATH = Path(__file__).resolve().parent / "default_eval.jsonl.gz"
FALLBACK_HF_CALIB = "hf:Salesforce/wikitext:wikitext-2-raw-v1"
DEFAULT_CALIB_DOMAIN_WEIGHTS: dict[str, float] = dict(DEFAULT_V5_CALIB_DOMAIN_WEIGHTS)
DEFAULT_EVAL_DOMAIN_WEIGHTS: dict[str, float] = dict(DEFAULT_V5_EVAL_DOMAIN_WEIGHTS)


def default_calib_source() -> tuple[str, bool]:
    """Return ``(source_spec, is_bundled)`` for default calibration text.

    Refuses loudly when the bundled calibration pack is missing instead of silently falling back
    to WikiText (set ``FITQ_ALLOW_HF_FALLBACK=1`` only for explicit dev/fallback use).
    """
    if DEFAULT_CALIB_PATH.is_file():
        return str(DEFAULT_CALIB_PATH), True
    if os.environ.get("FITQ_ALLOW_HF_FALLBACK", "").strip().lower() in ("1", "true", "yes"):
        return FALLBACK_HF_CALIB, False
    raise IngestError(
        f"bundled default calibration corpus not found at {DEFAULT_CALIB_PATH}; "
        "pass --calib <path> explicitly (refusing silent WikiText fallback)"
    )


def default_eval_source() -> str | None:
    """Return bundled default held-out evaluation text path when present, else None."""
    return str(DEFAULT_EVAL_PATH) if DEFAULT_EVAL_PATH.is_file() else None


def _text_file_kind(path: Path) -> str | None:
    """Return ``'jsonl'`` or ``'txt'`` for supported plain or gzipped text files, else None."""
    name = path.name.lower()
    if name.endswith(".jsonl") or name.endswith(".jsonl.gz"):
        return "jsonl"
    if name.endswith(".txt") or name.endswith(".txt.gz"):
        return "txt"
    return None
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "spiece.model",
    "special_tokens_map.json",
    "chat_template.jinja",
)


class IngestError(ValueError):
    """Hard refusal for invalid or empty calibration text inputs."""


def is_prebuilt_calib_dir(path: Path | str) -> bool:
    """True when ``path`` is an existing packed calibration directory (``tokens.pt`` + ``manifest.json``)."""
    p = Path(path)
    return p.is_dir() and (p / "tokens.pt").is_file() and (p / "manifest.json").is_file()


def parse_domain_weights(raw: str | dict[str, float] | None) -> dict[str, float] | None:
    """Parse ``code=0.6,chat=0.4`` into normalized positive weights."""
    from fitq.text.stratify import parse_domain_weights_impl

    return parse_domain_weights_impl(raw, error_cls=IngestError)


def parse_text_specs(specs: str | list[str] | tuple[str, ...]) -> list[tuple[str | None, str]]:
    """Parse ``--text`` specs into ``[(category_or_None, source_str), ...]``."""
    from fitq.text.stratify import parse_text_specs_impl

    return parse_text_specs_impl(specs, error_cls=IngestError)


_CHAT_TEMPLATE_TOOLS_FALLBACKS: int = 0


_EFFORT_OFF_ALIASES = frozenset({"off", "none", "disabled", "no_think"})
_EFFORT_OFF_CANDIDATES = ("no_think", "none", "off", "disabled", "minimal", "low")


def _effort_only_off_kwarg(tok: Any) -> tuple[str, str] | None:
    """Return ``(kwarg_name, off_or_min_value)`` for templates that ignore ``enable_thinking`` and
    control reasoning only via ``reasoning_effort`` or ``reasoning_strength`` (e.g. Hy4 ``no_think``,
    Inkling-2 ``none``, GLM / Mistral-Large-4 / Muse ``low``).

    Returns ``None`` when the template already handles ``enable_thinking`` or ``thinking_mode``, or
    when no recognized off / lowest-effort literal appears in the template source.
    """
    t = getattr(tok, "chat_template", None)
    if not isinstance(t, str) or "enable_thinking" in t or "thinking_mode" in t:
        return None
    if "reasoning_effort" in t:
        kw = "reasoning_effort"
    elif "reasoning_strength" in t:
        kw = "reasoning_strength"
    else:
        return None
    for val in _EFFORT_OFF_CANDIDATES:
        if f"'{val}'" in t or f'"{val}"' in t:
            return kw, val
    return None


def _apply_chat_template_safe(
    tok: Any,
    msgs: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
) -> str | None:
    """Call ``tok.apply_chat_template`` passing ``enable_thinking`` and optional ``tools`` / ``reasoning_effort`` /
    ``preserve_thinking`` when accepted.

    Strict ``ValueError``s raised on explicit ``reasoning_effort`` / ``preserve_thinking`` controls are
    propagated rather than silently swallowed; ``TypeError`` falls back cleanly on tokenizers that do not accept them.
    """
    global _CHAT_TEMPLATE_TOOLS_FALLBACKS
    if not hasattr(tok, "apply_chat_template"):
        return None
    norm = _merge_leading_system_messages(msgs)
    has_tools = isinstance(tools, list) and len(tools) > 0
    explicit_rc: dict[str, Any] = {}
    inferred_rc: dict[str, Any] = {}
    if reasoning_effort is not None:
        re_str = str(reasoning_effort)
        tmpl_s = str(getattr(tok, "chat_template", "") or "")
        if (
            re_str.strip().lower() in _EFFORT_OFF_ALIASES
            and f"'{re_str}'" not in tmpl_s
            and f'"{re_str}"' not in tmpl_s
        ):
            inferred = _effort_only_off_kwarg(tok)
            if inferred is not None:
                inferred_rc[inferred[0]] = inferred[1]
            else:
                explicit_rc["reasoning_effort"] = re_str
        else:
            explicit_rc["reasoning_effort"] = re_str
    elif not enable_thinking:
        inferred = _effort_only_off_kwarg(tok)
        if inferred is not None:
            inferred_rc[inferred[0]] = inferred[1]
    if preserve_thinking is not None:
        explicit_rc["preserve_thinking"] = bool(preserve_thinking)

    def _try_call(*, strict_value_err: bool = False, **kwargs: Any) -> tuple[bool, str | None, BaseException | None]:
        try:
            rendered = tok.apply_chat_template(
                norm, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs,
            )
            if isinstance(rendered, str) and rendered.strip():
                return True, rendered, None
            return True, None, None
        except ValueError as exc:
            if strict_value_err:
                raise
            return False, None, exc
        except Exception as exc:
            return False, None, exc

    def _call_with_rc(base_kw: dict[str, Any]) -> tuple[bool, str | None, BaseException | None]:
        if inferred_rc:
            ok, rendered, exc = _try_call(strict_value_err=False, **base_kw, **explicit_rc, **inferred_rc)
            if ok:
                return True, rendered, None
            if not isinstance(exc, (TypeError, ValueError)):
                return False, None, exc
        if explicit_rc:
            ok, rendered, exc = _try_call(strict_value_err=True, **base_kw, **explicit_rc)
            if ok:
                return True, rendered, None
            if not isinstance(exc, TypeError):
                return False, None, exc
        return _try_call(strict_value_err=False, **base_kw)

    if has_tools:
        ok, rendered, exc = _call_with_rc({"enable_thinking": enable_thinking, "tools": tools})
        if ok:
            return rendered
        if isinstance(exc, TypeError):
            ok2, rendered2, _ = _call_with_rc({"tools": tools})
            if ok2:
                return rendered2
        _CHAT_TEMPLATE_TOOLS_FALLBACKS += 1
        ok3, rendered3, exc3 = _call_with_rc({"enable_thinking": enable_thinking})
        if ok3:
            return rendered3
        if isinstance(exc3, TypeError):
            ok4, rendered4, _ = _call_with_rc({})
            if ok4:
                return rendered4
        return None

    ok, rendered, exc = _call_with_rc({"enable_thinking": enable_thinking})
    if ok:
        return rendered
    if isinstance(exc, TypeError):
        ok2, rendered2, _ = _call_with_rc({})
        if ok2:
            return rendered2
    return None


def _render_chat_messages(
    msgs: list[dict[str, Any]],
    tok: Any,
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool | None = None,
    tools: list[dict[str, Any]] | None = None,
    st: Any = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
) -> str:
    """Format normalized chat messages using the model's chat template when available."""
    if not msgs:
        return ""
    norm = _merge_leading_system_messages(msgs)
    want_thinking = _has_reasoning_trace(norm, st=st) if enable_thinking is None else bool(enable_thinking)
    rendered = _apply_chat_template_safe(
        tok, norm, add_generation_prompt=add_generation_prompt, enable_thinking=want_thinking,
        tools=tools, reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking,
    )
    if rendered is not None:
        return rendered
    t_start, t_end = reasoning_tag_pairs(st)[0]
    lines: list[str] = []
    if isinstance(tools, list) and tools:
        lines.append(f"tools: {json.dumps(tools, ensure_ascii=False, sort_keys=True)}")
    for m in norm:
        body = str(m.get("content", ""))
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and rc.strip():
            body = f"{t_start}\n{rc.strip()}\n{t_end}\n{body}" if body.strip() else f"{t_start}\n{rc.strip()}\n{t_end}"
        tc = m.get("tool_calls") or m.get("function_call")
        if tc and not body.strip():
            body = json.dumps(tc, ensure_ascii=False, sort_keys=True)
        elif tc:
            body = f"{body}\n{json.dumps(tc, ensure_ascii=False, sort_keys=True)}"
        lines.append(f"{m['role']}: {body}")
    return "\n".join(lines)


def _render_record_text(obj: dict, tok: Any) -> str:
    """Extract plain text from a JSONL / Hugging Face record."""
    msgs, plain = _extract_record_chat_or_text(obj)
    if msgs is not None:
        tools = _extract_record_tools(obj)
        re_val, pt_val, et_val = _extract_thinking_controls(obj)
        return _render_chat_messages(
            msgs, tok, enable_thinking=et_val, tools=tools,
            reasoning_effort=re_val, preserve_thinking=pt_val,
        )
    return plain


def _read_jsonl_file(
    path: Path,
    default_cat: str,
    tok: Any,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for d in _iter_jsonl_structured(path, default_cat, explicit_cat=explicit_cat, max_chars=max_chars):
        txt = _render_structured_doc(d, tok)
        if txt.strip():
            out.append((d.category, txt))
    return out


_SHA_CHUNK = 1 << 24  # 16 MiB streaming SHA-256 chunks (never loads multi-GB files into RAM!)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_SHA_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint_sources(
    specs: list[tuple[str | None, str]],
    *,
    resolve_hf: bool = True,
) -> tuple[list[dict], list[tuple[str, str, Path | str, bool]]]:
    """Stream-hash all local input sources BEFORE reading/parsing/tokenizing (enables instant cache-hit resume!).

    Returns ``(src_meta, plan_items)`` where each plan item is ``(kind, category, path_or_hf_spec, explicit_cat)``.
    """
    from fitq.text import sessions as text_sessions

    src_meta: list[dict] = []
    plan_items: list[tuple[str, str, Path | str, bool]] = []
    for cat_override, src in specs:
        explicit = cat_override is not None
        p = Path(src).expanduser()
        if p.exists() and text_sessions.is_native_session_path(p):
            cat = cat_override or "agentic"
            base = p if p.is_dir() else p.parent
            for nf in text_sessions.iter_hashable_files_for_native_path(p):
                rel = str(nf.relative_to(base)) if nf.is_relative_to(base) else nf.name
                src_meta.append({"kind": "native_session", "name": rel, "category": cat, "sha256": _sha256_file(nf)})
            plan_items.append(("native_session", cat, p, explicit))
        elif p.is_file():
            kind = _text_file_kind(p)
            if kind is None:
                raise IngestError(f"{p}: unsupported text file extension {p.suffix!r} (expected .jsonl, .jsonl.gz, .txt, or .txt.gz)")
            cat = cat_override or "general"
            sha = _sha256_file(p)
            src_meta.append({"kind": kind, "name": p.name, "category": cat, "sha256": sha})
            plan_items.append((kind, cat, p, explicit))
        elif p.is_dir():
            root_cal = find_local_calibration_jsonl(p)
            if root_cal is not None:
                cat = cat_override or "general"
                sha = _sha256_file(root_cal)
                src_meta.append({"kind": "jsonl", "name": root_cal.name, "category": cat, "sha256": sha})
                plan_items.append(("jsonl", cat, root_cal, explicit))
                continue
            files = sorted(f for f in p.rglob("*") if f.is_file() and _text_file_kind(f) is not None)
            if not files:
                raise IngestError(f"{p}: directory contains no .jsonl/.jsonl.gz or .txt/.txt.gz calibration files")
            for f in files:
                stem = f.name[:-len(".jsonl.gz")] if f.name.lower().endswith(".jsonl.gz") else (
                    f.name[:-len(".txt.gz")] if f.name.lower().endswith(".txt.gz") else f.stem
                )
                cat = cat_override or ("general" if len(files) == 1 else stem)
                sha = _sha256_file(f)
                kind = _text_file_kind(f) or "txt"
                src_meta.append({"kind": kind, "name": str(f.relative_to(p)), "category": cat, "sha256": sha})
                plan_items.append((kind, cat, f, explicit))
        elif is_hf_dataset_spec(src):
            cat = cat_override or "general"
            hf_spec = parse_hf_dataset_spec(src, error_cls=IngestError)
            resolved = (
                resolve_hf_calibration_repo(hf_spec, error_cls=IngestError)
                if (resolve_hf and hf_spec is not None)
                else None
            )
            if resolved is not None:
                local_cal, hf_meta = resolved
                sha = _sha256_file(local_cal)
                src_meta.append({
                    "kind": "hf_calib_jsonl",
                    "name": src,
                    "repo_id": hf_meta["repo_id"],
                    "revision": hf_meta.get("revision"),
                    "filename": hf_meta["filename"],
                    "category": cat,
                    "sha256": sha,
                })
                plan_items.append(("jsonl", cat, local_cal, explicit))
            else:
                rec: dict[str, Any] = {"kind": "hf_dataset", "name": src, "category": cat}
                if hf_spec is not None and hf_spec.revision is not None:
                    rec["revision"] = hf_spec.revision
                src_meta.append(rec)
                plan_items.append(("hf_dataset", cat, src, explicit))
        else:
            raise IngestError(f"calibration text source not found: {src!r}")
    return src_meta, plan_items


def _iter_jsonl_structured(
    path: Path,
    default_cat: str,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
):
    """Lazily stream ``StructuredDoc`` records from a ``.jsonl`` or ``.jsonl.gz`` file."""
    return _stream_iter_jsonl_structured(
        path, default_cat, explicit_cat=explicit_cat, max_chars=max_chars, error_cls=IngestError,
    )


def _iter_plan_structured_documents(
    plan_items: list[tuple[str, str, Path | str, bool]],
    *,
    max_chars_per_source: int | None = None,
    max_total_chars: int | None = None,
):
    """Lazily stream ``StructuredDoc`` items across all plan items without slurping multi-GB corpora into RAM."""
    return _stream_iter_plan_structured_documents(
        plan_items, max_chars_per_source=max_chars_per_source, max_total_chars=max_total_chars, error_cls=IngestError,
    )


def _load_plan_structured_documents(
    plan_items: list[tuple[str, str, Path | str, bool]],
    *,
    max_chars_per_source: int | None = None,
) -> list[StructuredDoc]:
    """Load all plan items preserving structured chat turns, optional tools, and sub_domain/sub_lang tags."""
    docs = list(_iter_plan_structured_documents(plan_items, max_chars_per_source=max_chars_per_source))
    if not docs:
        raise IngestError("text sources contained 0 non-empty documents")
    return docs


def _encode_tokens(tok: Any, text: str) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False)
    if hasattr(ids, "flatten") and hasattr(ids, "tolist"):
        return [int(x) for x in ids.flatten().tolist()]
    return [int(x) for x in ids]


def _encode_batch(tok: Any, texts: list[str]) -> list[list[int]]:
    """Fast batched tokenization with clean fallback to per-document ``tok.encode`` for custom/stub tokenizers."""
    if not texts:
        return []
    if callable(tok):
        try:
            enc = tok(texts, add_special_tokens=False)
            raw = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "__getitem__") else None
            if isinstance(raw, list) and len(raw) == len(texts):
                return [[int(x) for x in row] for row in raw]
        except Exception:
            pass
    return [_encode_tokens(tok, t) for t in texts]


def _tokenizer_identity(model_path: Path, tok: Any) -> dict:
    """Deterministic tokenizer fingerprint so switching models never silently reuses another model's tokens."""
    vocab_size = getattr(tok, "vocab_size", None)
    if vocab_size is None and hasattr(tok, "__len__"):
        try:
            vocab_size = len(tok)
        except Exception:
            vocab_size = None
    eff_vocab = effective_vocab_size(tok)
    file_hashes: dict[str, str] = {}
    if model_path.is_dir():
        for fname in _TOKENIZER_FILES:
            fp = model_path / fname
            if fp.is_file():
                file_hashes[fname] = _sha256_file(fp)
    out: dict[str, Any] = {
        "model_name": model_path.name,
        "tokenizer_class": type(tok).__name__,
        "vocab_size": int(vocab_size) if isinstance(vocab_size, int) else None,
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "bos_token_id": getattr(tok, "bos_token_id", None),
        "files_sha256": file_hashes,
    }
    if eff_vocab is not None and eff_vocab != out["vocab_size"]:
        out["effective_vocab_size"] = int(eff_vocab)
    return out


from fitq.text.stratify import (
    proportional_interleave_groups as _proportional_interleave_groups,
    stratified_doc_order as _stratified_doc_order,
)


def _render_structured_doc(doc: StructuredDoc, tok: Any) -> str:
    """Render a ``StructuredDoc`` into text using the model's chat template for chat records."""
    if doc.messages is not None:
        return _render_chat_messages(
            doc.messages, tok, enable_thinking=doc.enable_thinking, tools=doc.tools,
            reasoning_effort=doc.reasoning_effort, preserve_thinking=doc.preserve_thinking,
        )
    return doc.text


def _doc_kl_mask(
    doc: StructuredDoc | None,
    rendered: str,
    ids: list[int],
    tok: Any,
    *,
    raw_burn_in: int = DEFAULT_RAW_BURN_IN,
) -> list[bool]:
    """Compute token-aligned KL mask for one document (assistant-only for chat, burn-in raw mask for raw text)."""
    if doc is None or doc.messages is None:
        return build_raw_token_kl_mask(len(ids), raw_burn_in=raw_burn_in)
    min_turn = max(0, int(getattr(doc, "unscored_prefix_turns", 0) or 0))
    has_asst = any(
        str(m.get("role", "")).strip().lower() == "assistant"
        for idx, m in enumerate(doc.messages)
        if idx >= min_turn
    )
    if not has_asst:
        return [False] * len(ids)
    spans = find_assistant_token_spans(
        doc.messages, tok, rendered, ids,
        enable_thinking=doc.enable_thinking, tools=doc.tools, min_turn_index=min_turn,
        reasoning_effort=doc.reasoning_effort, preserve_thinking=doc.preserve_thinking,
    )
    return build_token_kl_mask_from_spans(len(ids), spans)


def _pack_single_bucket(
    texts: list[str],
    tok: Any,
    seq_len: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    sub_langs: list[str | None] | None = None,
    sub_domains: list[str | None] | None = None,
    chat_docs: list[StructuredDoc | None] | None = None,
    doc_ids: list[str] | None = None,
    bucket_sd: str | None = None,
    raw_burn_in: int = DEFAULT_RAW_BURN_IN,
    endings: dict | None = None,
) -> tuple[list[list[int]], list[list[bool]], list[bool], list[tuple[Any, ...]], list[int]]:
    """Build single-document right-padded ``seq_len`` rows with aligned ``kl_mask`` for one bucket."""
    order, strat_keys = _stratified_doc_order(len(texts), sub_langs, rng)
    step = max(1, int(batch_size))
    cap = int(max_rows) if (max_rows is not None and max_rows > 0) else None
    pad_id = resolve_pad_token_id(tok)

    RowRec = tuple[list[int], list[bool], tuple[Any, ...], int]
    first_unbroken: list[RowRec] = []
    first_unbroken_by_sl: dict[str, list[RowRec]] = {k: [] for k in strat_keys} if strat_keys else {}
    deferred_think_overflow: list[RowRec] = []
    import heapq

    # Negative keys put the least preferred continuation at the heap root.
    extras: list[tuple[int, int, RowRec]] = []
    primary_count = 0
    sl_pool_counts: dict[str, int] = {}
    if strat_keys is not None and sub_langs is not None:
        for sl in sub_langs:
            k_sl = sl if (isinstance(sl, str) and sl) else ""
            sl_pool_counts[k_sl] = sl_pool_counts.get(k_sl, 0) + 1
    n_pool_sl = max(1, sum(sl_pool_counts.values()))
    sl_weights: dict[str, float] | None = (
        {k: float(max(1, sl_pool_counts.get(k, 1))) for k in strat_keys} if strat_keys else None
    )
    per_sl_caps: dict[str, int] | None = (
        {
            k: max(1, int(math.ceil(cap * (sl_pool_counts.get(k, 1) / float(n_pool_sl))))) + 1
            for k in strat_keys
        }
        if (strat_keys and cap is not None)
        else None
    )

    for off in range(0, len(order), step):
        batch_indices = order[off : off + step]
        batch_texts = [texts[idx] for idx in batch_indices]
        for doc_idx, txt, ids in zip(batch_indices, batch_texts, _encode_batch(tok, batch_texts)):
            n_tok = len(ids)
            if n_tok < 2:
                continue
            cdoc = chat_docs[doc_idx] if (chat_docs is not None and doc_idx < len(chat_docs)) else None
            is_chat_doc = cdoc is not None and cdoc.messages is not None
            dmask = _doc_kl_mask(cdoc, txt, ids, tok, raw_burn_in=raw_burn_in)
            doc_sd = sub_domains[doc_idx] if (sub_domains is not None and doc_idx < len(sub_domains)) else bucket_sd
            doc_sl = sub_langs[doc_idx] if (sub_langs is not None and doc_idx < len(sub_langs)) else None
            doc_rid = doc_ids[doc_idx] if (doc_ids is not None and doc_idx < len(doc_ids)) else None
            meta = (doc_sd if doc_sd is not None else bucket_sd, doc_sl, doc_rid)
            sl_key = (doc_sl if (isinstance(doc_sl, str) and doc_sl) else "") if strat_keys is not None else ""
            if n_tok >= seq_len:
                w0 = select_chat_window_start(dmask, seq_len, doc_ids=ids, tok=tok) if is_chat_doc else 0
                # A short reply can fall below the ordinary window-shift threshold.
                # Rescue it only if the chosen window has no predictable target.
                # Leave genuinely prompt-only documents masked for input calibration.
                if is_chat_doc and not any(dmask[w0+1:w0+seq_len]):
                    target = next((i for i, flag in enumerate(dmask) if i and flag), None)
                    if target is not None:
                        w0 = min(n_tok-seq_len, max(0, target-seq_len//2))
                item0: RowRec = (ids[w0 : w0 + seq_len], dmask[w0 : w0 + seq_len], meta, seq_len)
                if is_chat_doc and window_truncates_inside_think(item0[0], item0[1], tok):
                    # Demote chat docs whose seq_len window cuts off mid-<think> behind complete replies.
                    deferred_think_overflow.append(item0)
                    continue
                if strat_keys is not None and sub_langs is not None:
                    first_unbroken_by_sl[sl_key].append(item0)
                else:
                    first_unbroken.append(item0)
                scored_chat = is_chat_doc and any(item0[1][1:])
                primary_count += 1
                room = None if cap is None else max(0, cap - primary_count)
                while room is not None and len(extras) > room:
                    heapq.heappop(extras)
                ordinal = 0
                for co in range(w0 + seq_len, n_tok - seq_len + 1, seq_len):
                    key = (-ordinal, -primary_count)
                    if room == 0 or (room == len(extras) and key <= extras[0][:2]):
                        break
                    if scored_chat and not any(dmask[co+1:co+seq_len]):
                        continue
                    rec = (ids[co:co+seq_len], dmask[co:co+seq_len], meta, seq_len)
                    if room == len(extras):
                        heapq.heapreplace(extras, (*key, rec))
                    else:
                        heapq.heappush(extras, (*key, rec))
                    ordinal += 1
                if endings is not None and doc_rid and doc_rid not in endings:
                    # Retain only a disjoint final fragment. It must have its own
                    # context and enough answer targets to stand alone.
                    start = n_tok - (n_tok-w0) % seq_len
                    if (n_tok-start >= 128 and sum(dmask[start+64:]) >= 64
                            and any(dmask[start-seq_len+1:start])):
                        endings[doc_rid] = (ids[start:], [False]*64 + dmask[start+64:], meta)
                if strat_keys is None and cap is not None and len(first_unbroken) >= cap:
                    break
            else:
                primary_count += 1
                if cap is not None and extras and len(extras) > cap - primary_count:
                    heapq.heappop(extras)
                pad_n = seq_len - n_tok
                item_short: RowRec = (ids + [pad_id] * pad_n, dmask + [False] * pad_n, meta, n_tok)
                if strat_keys is not None and sub_langs is not None:
                    first_unbroken_by_sl[sl_key].append(item_short)
                else:
                    first_unbroken.append(item_short)
                if strat_keys is None and cap is not None and len(first_unbroken) >= cap:
                    break
        if strat_keys is None:
            if cap is not None and len(first_unbroken) >= cap:
                break
        elif per_sl_caps is not None and all(
            len(first_unbroken_by_sl[k]) >= min(per_sl_caps[k], sl_pool_counts.get(k, 0)) for k in strat_keys
        ) and sum(len(first_unbroken_by_sl[k]) for k in strat_keys) >= cap:
            break

    if strat_keys is not None:
        first_unbroken = _proportional_interleave_groups(first_unbroken_by_sl, strat_keys, weights=sl_weights)

    unbroken_items = list(first_unbroken[:cap] if cap is not None else first_unbroken)
    unbroken_items.extend(item for _, _, item in sorted(extras, reverse=True))

    if deferred_think_overflow and (cap is None or len(unbroken_items) < cap):
        need_ov = None if cap is None else (cap - len(unbroken_items))
        unbroken_items.extend(deferred_think_overflow[:need_ov])
    kept = unbroken_items[:cap] if cap is not None else unbroken_items
    return (
        [r for r, _, _, _ in kept],
        [m for _, m, _, _ in kept],
        [True] * len(kept),
        [mt for _, _, mt, _ in kept],
        [rl for _, _, _, rl in kept],
    )


def _pack_category_rows_with_masks(
    texts: list[str],
    tok: Any,
    seq_len: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    sub_langs: list[str | None] | None = None,
    sub_domains: list[str | None] | None = None,
    chat_docs: list[StructuredDoc | None] | None = None,
    doc_ids: list[str] | None = None,
    raw_burn_in: int = DEFAULT_RAW_BURN_IN,
    endings: dict | None = None,
) -> tuple[list[list[int]], list[list[bool]], list[bool], list[tuple[Any, ...]], list[int]]:
    """Build single-doc rows of one category stratified across sub-domains and sub-langs with aligned ``kl_mask``."""
    n = len(texts)
    has_multi_sd = (
        sub_domains is not None
        and len(sub_domains) == n
        and len({s for s in sub_domains if isinstance(s, str) and s}) >= 2
    )
    if not has_multi_sd:
        single_sd = next((s for s in (sub_domains or ()) if isinstance(s, str) and s), None)
        return _pack_single_bucket(
            texts, tok, seq_len, rng, max_rows=max_rows, batch_size=batch_size,
            sub_langs=sub_langs, sub_domains=sub_domains, chat_docs=chat_docs, doc_ids=doc_ids, bucket_sd=single_sd,
            raw_burn_in=raw_burn_in, endings=endings,
        )

    assert sub_domains is not None
    cap = int(max_rows) if (max_rows is not None and max_rows > 0) else None
    sd_groups: dict[str, list[int]] = {}
    for idx, sd in enumerate(sub_domains):
        key = sd if (isinstance(sd, str) and sd) else ""
        sd_groups.setdefault(key, []).append(idx)
    sd_keys = sorted(sd_groups.keys())
    sd_pool_weights = {k: float(len(sd_groups[k])) for k in sd_keys}
    sd_init_caps: dict[str, int | None] = {
        k: (max(1, int(math.ceil(cap * (len(sd_groups[k]) / float(n)))) + 1) if cap is not None else None)
        for k in sd_keys
    }
    sd_seeds = {k: rng.randrange(0, 1 << 63) for k in sd_keys}

    def _pack_sd(k: str, sd_cap: int | None):
        idxs = sd_groups[k]
        return _pack_single_bucket(
            [texts[i] for i in idxs],
            tok,
            seq_len,
            random.Random(sd_seeds[k]),
            max_rows=sd_cap,
            batch_size=batch_size,
            sub_langs=([sub_langs[i] for i in idxs] if sub_langs is not None else None),
            sub_domains=[sub_domains[i] for i in idxs],
            chat_docs=([chat_docs[i] for i in idxs] if chat_docs is not None else None),
            doc_ids=([doc_ids[i] for i in idxs] if doc_ids is not None else None),
            bucket_sd=(k if k else None),
            raw_burn_in=raw_burn_in, endings=endings,
        )

    packed_sd = {k: _pack_sd(k, sd_init_caps[k]) for k in sd_keys}
    if cap is not None and sum(len(packed_sd[k][0]) for k in sd_keys) < cap:
        for k in sd_keys:
            init_k = sd_init_caps[k]
            if init_k is not None and len(packed_sd[k][0]) >= init_k:
                packed_sd[k] = _pack_sd(k, cap)

    avail_sd = {k: len(packed_sd[k][0]) for k in sd_keys if len(packed_sd[k][0]) > 0}
    if not avail_sd:
        return [], [], [], [], []
    # Allocate sub-domain rows proportionally to each sub-domain's pool share (not equal 1.0 per
    # arbitrary label name) so curated corpus ratios are faithfully preserved into the packed rows.
    sd_take = (
        _schema_allocate_counts(
            avail_sd, cap, {k: sd_pool_weights[k] for k in avail_sd}, strict_missing=False
        )
        if cap is not None
        else avail_sd
    )
    sd_order = [k for k in sd_keys if sd_take.get(k, 0) > 0]
    rng.shuffle(sd_order)

    sd_items: dict[str, list[tuple[list[int], list[bool], bool, tuple[Any, ...], int]]] = {}
    for k in sd_order:
        r_k, m_k, u_k, mt_k, rl_k = packed_sd[k]
        take_k = sd_take[k]
        sd_items[k] = [(r_k[i], m_k[i], u_k[i], mt_k[i], rl_k[i]) for i in range(take_k)]
    interleaved = _proportional_interleave_groups(
        sd_items, sd_order, weights={k: float(sd_take[k]) for k in sd_order}
    )
    rows = [x[0] for x in interleaved]
    masks = [x[1] for x in interleaved]
    unb_flags = [x[2] for x in interleaved]
    metas = [x[3] for x in interleaved]
    row_lens = [x[4] for x in interleaved]
    return rows, masks, unb_flags, metas, row_lens


def _allocate_counts(avail: dict[str, int], target: int, weights: dict[str, float] | None) -> dict[str, int]:
    """Allocate ``target`` rows across categories respecting ``weights`` (or natural proportions when None)."""
    return _schema_allocate_counts(avail, target, weights, strict_missing=True, error_cls=IngestError)


def _load_tokenizer(model_dir: Path, *, trust_remote_code: bool = False) -> Any:
    return load_hf_tokenizer(
        model_dir,
        trust_remote_code=trust_remote_code,
        local_only=False,
        error_cls=IngestError,
        import_error_msg="transformers is required to tokenize plain calibration text",
    )


def _norm_dedup_text(text: str) -> str:
    return " ".join(text.lower().split())


def _dedup_shingles(norm_text: str, *, k: int = 100, stride: int = 25) -> set[str]:
    if len(norm_text) < k:
        return set()
    return {norm_text[i : i + k] for i in range(0, len(norm_text) - k + 1, stride)}


def _is_same_local_file(plan_items: list[tuple[str, str, Path | str, bool]], target: Path) -> bool:
    if len(plan_items) != 1 or plan_items[0][0] != "jsonl":
        return False
    try:
        return Path(plan_items[0][2]).resolve() == target.resolve()
    except OSError:
        return False


def _verify_prebuilt_calib_dir(calib_dir: Path) -> dict:
    """Validate prebuilt calibration directory manifest and recorded token/mask SHA-256 digests."""
    man_p = calib_dir / "manifest.json"
    if not man_p.is_file():
        raise IngestError(f"prebuilt calibration dir {calib_dir} missing manifest.json")
    try:
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise IngestError(f"failed reading {man_p}: {e}") from e
    files_rec = man.get("files") if isinstance(man, dict) else None
    if isinstance(files_rec, dict):
        import torch
        for fname, key in (
            ("tokens.pt", "ids_sha256"),
            ("kl_mask.pt", "mask_sha256"),
            ("valid_mask.pt", "mask_sha256"),
            ("tokens_long.pt", "ids_sha256"),
            ("valid_mask_long.pt", "mask_sha256"),
            ("kl_mask_long.pt", "mask_sha256"),
        ):
            rec = files_rec.get(fname)
            if not isinstance(rec, dict) or not rec.get(key):
                continue
            fp = calib_dir / fname
            if not fp.is_file():
                raise IngestError(f"prebuilt calibration dir {calib_dir} manifest declares {fname} but file is missing")
            try:
                t = torch.load(fp, map_location="cpu", weights_only=True)
            except Exception as e:
                raise IngestError(f"prebuilt calibration file {fp} is unreadable or corrupted: {e}") from e
            if not isinstance(t, torch.Tensor):
                raise IngestError(f"prebuilt calibration file {fp} is not a Tensor")
            arr = t.detach().cpu().contiguous()
            if fname in ("tokens.pt", "tokens_long.pt"):
                actual = hashlib.sha256(arr.numpy().tobytes()).hexdigest()
            else:
                actual = hashlib.sha256(arr.to(torch.bool).numpy().tobytes()).hexdigest()
            if actual != str(rec[key]):
                raise IngestError(
                    f"prebuilt calibration {fp} SHA-256 mismatch: expected {str(rec[key])[:12]}..., got {actual[:12]}..."
                )
    return man


def _coverage_endings(pool, selected, shortfall, limit, width, pad_id):
    """Spend the fewest extra rows possible, never displacing a normal window."""
    if shortfall <= 0 or limit <= 0 or not pool:
        return []
    from array import array

    def digest(row):
        return hashlib.sha256(array("q",row)).digest()

    seen = {digest(row[:n]) for _,row,_,_,_,_,n,_ in selected}
    parents = {(c,did) for c,_,_,_,_,_,n,did in selected if n==width}
    available = [(c,row,mask,meta) for c,ends in pool.items()
                 for did,(row,mask,meta) in ends.items() if (c,did) in parents]
    out = []
    used = set()
    for c,row,mask,(sd,sl,did) in sorted(available,key=lambda item:-len(item[1])):
        key = digest(row)
        if key in seen or did in used:
            continue
        seen.add(key)
        used.add(did)
        n = len(row)
        out.append((c,row+[pad_id]*(width-n),mask+[False]*(width-n),True,sd,sl,n,did))
        shortfall -= n
        if shortfall <= 0 or len(out) >= limit:
            break
    return out


def _streamed_doc_cache_key(doc: StructuredDoc) -> str:
    payload: dict[str, Any] = {
        "messages": doc.messages,
        "text": doc.text,
        "tools": doc.tools,
        "reasoning_effort": doc.reasoning_effort,
        "preserve_thinking": doc.preserve_thinking,
        "enable_thinking": doc.enable_thinking,
        "unscored_prefix_turns": doc.unscored_prefix_turns,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _ingest_streamed_documents(
    docs: list[StructuredDoc],
    tok: Any,
    out_path: Path,
    *,
    seq_len: int,
    long_seq_len: int,
    seed: int,
    pack_mode_s: str,
    src_meta: list[dict],
    tok_identity: dict,
    ingest_sig: str,
    weights: dict[str, float] | None,
    prefer_unbroken: bool,
    no_stitch: bool,
    pad_coverage_from_default: bool,
    eff_raw_burn_in: int,
) -> dict:
    """Ingest explicitly stream-partitioned (``base`` / ``long`` / ``reserve``) records in deterministic ordinal order."""
    import torch

    seen_ordinals: set[tuple[str, int]] = set()
    by_stream: dict[str, list[tuple[int, StructuredDoc]]] = {"base": [], "long": [], "reserve": []}
    for idx, d in enumerate(docs):
        if d.stream is None:
            raise IngestError("mixed streamed and un-streamed calibration records in the same input")
        if d.ordinal is not None:
            ord_key = (d.stream, d.ordinal)
            if ord_key in seen_ordinals:
                raise IngestError(f"duplicate ordinal {d.ordinal} in stream {d.stream!r} of streamed calibration input")
            seen_ordinals.add(ord_key)
        by_stream[d.stream].append((idx, d))

    if not by_stream["base"]:
        raise IngestError("streamed calibration input contains 0 'base' rows")
    if by_stream["long"] and int(long_seq_len) < 16:
        raise IngestError(
            f"long_seq_len ({long_seq_len}) must be >= 16 when streamed calibration input contains 'long' rows"
        )

    for sname in by_stream:
        by_stream[sname].sort(key=lambda item: (item[1].ordinal is None, item[1].ordinal or 0, item[0]))

    pad_id = resolve_pad_token_id(tok)
    raw_eos = getattr(tok, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple)):
        raw_eos = raw_eos[0] if raw_eos else None
    eos_id = int(raw_eos) if isinstance(raw_eos, int) and not isinstance(raw_eos, bool) and raw_eos >= 0 else None
    eff_vocab = effective_vocab_size(tok)
    if eff_vocab is not None and not (0 <= int(pad_id) < eff_vocab):
        raise IngestError(f"pad_token_id ({pad_id}) outside effective vocabulary [0, {eff_vocab})")

    # Cache full rendered tokenizations so multiple windows over the same source document tokenize once.
    render_cache: dict[str, tuple[str, list[int], list[bool], str]] = {}
    calib_doc_hashes_set: set[str] = set()

    def _tokenize_doc(d: StructuredDoc) -> tuple[str, list[int], list[bool], str]:
        ck = _streamed_doc_cache_key(d)
        cached = render_cache.get(ck)
        if cached is not None:
            return cached
        dh = structured_doc_hash(d)
        txt = _render_structured_doc(d, tok)
        if not txt.strip():
            raise IngestError(f"streamed record {d.record_id or d.ordinal!r} rendered to empty text")
        full_ids = _encode_tokens(tok, txt)
        if len(full_ids) < 2:
            raise IngestError(f"streamed record {d.record_id or d.ordinal!r} produced < 2 tokens")
        if eff_vocab is not None:
            lo, hi = min(full_ids), max(full_ids)
            if lo < 0 or hi >= eff_vocab:
                raise IngestError(
                    f"streamed record {d.record_id or d.ordinal!r} contains token ID outside "
                    f"effective vocabulary [0, {eff_vocab}): min={lo}, max={hi}"
                )
        full_mask = _doc_kl_mask(
            d if d.messages is not None else None, txt, full_ids, tok, raw_burn_in=eff_raw_burn_in,
        )
        doc_hash = dh or hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest()[:16]
        calib_doc_hashes_set.add(doc_hash)
        res_t = (txt, full_ids, full_mask, doc_hash)
        render_cache[ck] = res_t
        return res_t

    def _slice_doc(
        d: StructuredDoc,
        target_width: int,
    ) -> tuple[list[int], list[bool], int, dict[str, int], str]:
        _txt, full_ids, full_mask, doc_hash = _tokenize_doc(d)
        n_full = len(full_ids)
        is_chat = d.messages is not None
        if d.window_start is not None and d.window_tokens is not None:
            w_start = int(d.window_start)
            w_tokens = int(d.window_tokens)
            if w_start >= n_full:
                raise IngestError(
                    f"streamed record {d.record_id or d.ordinal!r}: window.start ({w_start}) >= "
                    f"tokenized length ({n_full})"
                )
            w_end = min(n_full, w_start + min(w_tokens, int(target_width)))
            s_ids = list(full_ids[w_start:w_end])
            s_mask = list(full_mask[w_start:w_end])
            cut_burn = int(d.cut_burn_in) if d.cut_burn_in is not None else (eff_raw_burn_in if w_start > 0 else 0)
        else:
            if n_full > int(target_width):
                w_start = (
                    select_chat_window_start(full_mask, int(target_width), doc_ids=full_ids, tok=tok)
                    if is_chat else 0
                )
                w_end = w_start + int(target_width)
            else:
                w_start = 0
                w_end = n_full
            s_ids = list(full_ids[w_start:w_end])
            s_mask = list(full_mask[w_start:w_end])
            cut_burn = int(d.cut_burn_in) if d.cut_burn_in is not None else (eff_raw_burn_in if w_start > 0 else 0)
        if len(s_ids) < 2:
            raise IngestError(
                f"streamed record {d.record_id or d.ordinal!r} window yielded < 2 tokens "
                f"(start={w_start}, end={w_end}, full={n_full})"
            )
        if cut_burn > 0:
            for j in range(min(len(s_mask), cut_burn)):
                s_mask[j] = False
        rlen = len(s_ids)
        win_meta = {"start": int(w_start), "tokens": int(rlen), "cut_burn_in": int(cut_burn)}
        return s_ids, s_mask, rlen, win_meta, doc_hash

    all_rows: list[list[int]] = []
    all_masks: list[list[bool]] = []
    row_lengths: list[int] = []
    row_categories: list[str] = []
    row_sub_domains: list[str | None] = []
    row_sub_langs: list[str | None] = []
    row_doc_ids: list[str] = []
    row_ids: list[str] = []
    row_ordinals: list[int | None] = []
    row_streams: list[str] = []
    row_root_keys: list[str | None] = []
    row_source_ids: list[str | None] = []
    row_licenses: list[str | None] = []
    row_sources: list[str | None] = []
    row_windows: list[dict[str, int]] = []
    cat_counts: dict[str, int] = {}

    n_base = len(by_stream["base"])
    n_reserve = len(by_stream["reserve"])
    for stream_name in ("base", "reserve"):
        for _orig_i, d in by_stream[stream_name]:
            s_ids, s_mask, rlen, win_meta, doc_hash = _slice_doc(d, int(seq_len))
            pad_n = int(seq_len) - rlen
            all_rows.append(s_ids + [pad_id] * pad_n)
            all_masks.append(s_mask + [False] * pad_n)
            row_lengths.append(rlen)
            row_categories.append(d.category)
            cat_counts[d.category] = cat_counts.get(d.category, 0) + 1
            row_sub_domains.append(d.sub_domain or d.project)
            row_sub_langs.append(d.sub_lang)
            row_doc_ids.append(d.root_key or d.source_id or d.session_id or d.record_id or doc_hash)
            row_ids.append(d.record_id or f"{stream_name}_{len(row_ids)}")
            row_ordinals.append(d.ordinal)
            row_streams.append(stream_name)
            row_root_keys.append(d.root_key)
            row_source_ids.append(d.source_id)
            row_licenses.append(d.license)
            row_sources.append(d.source)
            row_windows.append(win_meta)

    tensor = torch.tensor(all_rows, dtype=torch.int64).contiguous()
    mask_tensor = torch.tensor(all_masks, dtype=torch.bool).contiguous()
    rl_t = torch.tensor(row_lengths, dtype=torch.int64).unsqueeze(1)
    valid_mask_tensor = (torch.arange(int(seq_len), dtype=torch.int64).unsqueeze(0) < rl_t).contiguous()
    mask_tensor = (mask_tensor & valid_mask_tensor).contiguous()
    validate_token_ids_and_masks(
        tensor,
        valid_mask_tensor,
        mask_tensor,
        row_lengths=row_lengths,
        effective_vocab=eff_vocab,
        pad_id=pad_id,
        error_cls=IngestError,
    )

    valid_mask_sha = hashlib.sha256(valid_mask_tensor.numpy().tobytes()).hexdigest()
    ids_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    mask_sha = hashlib.sha256(mask_tensor.numpy().tobytes()).hexdigest()
    targets = mask_tensor[:, 1:].sum(dim=1)
    kl_scored_tok = int(targets.sum().item())
    kl_total_tok = int(sum(row_lengths))

    # Build optional explicit 'long' stream rows without re-shuffling or re-slicing.
    long_rows_ids: list[list[int]] = []
    long_row_lens: list[int] = []
    long_row_cats: list[str] = []
    long_row_sds: list[str | None] = []
    long_row_ids: list[str] = []
    long_row_ordinals: list[int | None] = []
    long_row_windows: list[dict[str, int]] = []
    long_row_masks: list[list[bool]] = []
    long_kl_t: Any = None
    eff_long_width = int(long_seq_len)
    if by_stream["long"]:
        raw_long_slices = []
        for _orig_i, d in by_stream["long"]:
            s_ids, s_mask, rlen, win_meta, _dh = _slice_doc(d, int(long_seq_len))
            raw_long_slices.append((d, s_ids, s_mask, rlen, win_meta))
        eff_long_width = max(16, min(int(long_seq_len), max(item[3] for item in raw_long_slices)))
        for d, s_ids, s_mask, rlen, win_meta in raw_long_slices:
            pad_n = eff_long_width - rlen
            long_rows_ids.append(s_ids + [pad_id] * pad_n)
            long_row_masks.append(s_mask + [False] * pad_n)
            long_row_lens.append(rlen)
            long_row_cats.append(d.category)
            long_row_sds.append(d.sub_domain or d.project)
            long_row_ids.append(d.record_id or f"long_{len(long_row_ids)}")
            long_row_ordinals.append(d.ordinal)
            long_row_windows.append(win_meta)
        long_t = torch.tensor(long_rows_ids, dtype=torch.int64).contiguous()
        lrl_t = torch.tensor(long_row_lens, dtype=torch.int64).unsqueeze(1)
        lvm_t = (torch.arange(eff_long_width, dtype=torch.int64).unsqueeze(0) < lrl_t).contiguous()
        long_kl_t = (torch.tensor(long_row_masks, dtype=torch.bool).contiguous() & lvm_t).contiguous()
        validate_token_ids_and_masks(
            long_t, lvm_t, long_kl_t, row_lengths=long_row_lens,
            effective_vocab=eff_vocab, pad_id=pad_id, error_cls=IngestError,
        )

    out_path.mkdir(parents=True, exist_ok=True)
    tok_path = out_path / "tokens.pt"
    mask_path = out_path / "kl_mask.pt"
    valid_mask_path = out_path / "valid_mask.pt"
    man_path = out_path / "manifest.json"
    atomic_torch_save(tensor, tok_path)
    atomic_torch_save(mask_tensor, mask_path)
    atomic_torch_save(valid_mask_tensor, valid_mask_path)
    files_rec: dict[str, Any] = {
        "tokens.pt": {"rows": int(tensor.shape[0]), "seq_len": int(seq_len), "ids_sha256": ids_sha},
        "kl_mask.pt": {"rows": int(mask_tensor.shape[0]), "seq_len": int(seq_len), "mask_sha256": mask_sha},
        "valid_mask.pt": {"rows": int(valid_mask_tensor.shape[0]), "seq_len": int(seq_len), "mask_sha256": valid_mask_sha},
    }
    dom_lens: dict[str, list[int]] = {}
    for c_i, rl_i in zip(row_categories, row_lengths):
        dom_lens.setdefault(c_i, []).append(rl_i)

    manifest: dict[str, Any] = {
        "format": INGEST_FORMAT,
        "stream_mode": "explicit",
        "streams": {"base": n_base, "long": len(long_rows_ids), "reserve": n_reserve},
        "text_id": f"ingest_{ids_sha[:16]}",
        "ingest_signature": ingest_sig,
        "pack_mode": pack_mode_s,
        "tokenizer": tok_identity,
        "rows": int(tensor.shape[0]),
        "base_rows": n_base,
        "extra_coverage_rows": n_reserve,
        "coverage_padded_rows": 0,
        "coverage_pad_source": None,
        "coverage_ending_rows": 0,
        "pad_coverage_from_default": bool(pad_coverage_from_default),
        "unbroken_rows": int(tensor.shape[0]),
        "stitched_rows": 0,
        "base_unbroken_rows": n_base,
        "base_stitched_rows": 0,
        "row_is_unbroken": [True] * int(tensor.shape[0]),
        "seq_len": int(seq_len),
        "seed": int(seed),
        "prefer_unbroken": bool(prefer_unbroken),
        "no_stitch": bool(no_stitch),
        "categories": cat_counts,
        "row_categories": row_categories,
        "domain_weights": weights,
        "sources": src_meta,
        "kl_scored_tokens": kl_scored_tok,
        "kl_mask_tokens": int(mask_tensor.sum().item()),
        "zero_target_rows": int((targets == 0).sum().item()),
        "kl_total_tokens": kl_total_tok,
        "kl_scored_fraction": round(float(kl_scored_tok) / float(max(1, kl_total_tok)), 6),
        "raw_burn_in": eff_raw_burn_in,
        "files": files_rec,
        "pad_token_id": int(pad_id),
        "eos_equals_pad": bool(eos_id is not None and eos_id == int(pad_id)),
        **({"effective_vocab_size": int(eff_vocab)} if eff_vocab is not None else {}),
        "row_lengths": row_lengths,
        "active_tokens": int(sum(row_lengths)),
        "base_active_tokens": int(sum(row_lengths[:n_base])),
        "mean_row_len": round(float(sum(row_lengths)) / float(max(1, len(row_lengths))), 2),
        "mean_row_len_by_domain": {
            c: round(float(sum(v)) / float(len(v)), 2) for c, v in sorted(dom_lens.items())
        },
        "active_tokens_by_domain": {c: int(sum(v)) for c, v in sorted(dom_lens.items())},
        "row_ids": row_ids,
        "row_streams": row_streams,
        "row_windows": row_windows,
        "row_doc_ids": row_doc_ids,
        "distinct_sessions": len(set(row_doc_ids)),
        "base_distinct_sessions": len(set(row_doc_ids[:n_base])),
    }
    if any(o is not None for o in row_ordinals):
        manifest["row_ordinals"] = row_ordinals
    if any(rk is not None for rk in row_root_keys):
        manifest["row_root_keys"] = row_root_keys
    if any(si is not None for si in row_source_ids):
        manifest["row_source_ids"] = row_source_ids
    if any(lc is not None for lc in row_licenses):
        manifest["row_licenses"] = row_licenses
    if any(sr is not None for sr in row_sources):
        manifest["row_sources"] = row_sources
    if any(sd is not None for sd in row_sub_domains):
        sd_counts: dict[str, int] = {}
        for sd in row_sub_domains:
            if sd is not None:
                sd_counts[sd] = sd_counts.get(sd, 0) + 1
        manifest["sub_domains"] = dict(sorted(sd_counts.items()))
        manifest["row_sub_domains"] = row_sub_domains
    if any(sl is not None for sl in row_sub_langs):
        manifest["row_sub_langs"] = row_sub_langs

    _write_long_calib_files(
        out_path,
        long_rows_ids=long_rows_ids,
        long_row_lens=long_row_lens,
        long_row_cats=long_row_cats,
        long_row_sds=long_row_sds,
        long_seq_len=eff_long_width,
        files_rec=files_rec,
        manifest=manifest,
    )
    if long_rows_ids:
        assert long_kl_t is not None
        manifest["long_row_ids"] = long_row_ids
        if any(o is not None for o in long_row_ordinals):
            manifest["long_row_ordinals"] = long_row_ordinals
        manifest["long_row_windows"] = long_row_windows
        long_kl_path = out_path / "kl_mask_long.pt"
        atomic_torch_save(long_kl_t, long_kl_path)
        files_rec["kl_mask_long.pt"] = {
            "rows": int(long_kl_t.shape[0]),
            "seq_len": int(eff_long_width),
            "mask_sha256": hashlib.sha256(long_kl_t.numpy().tobytes()).hexdigest(),
        }
    else:
        (out_path / "kl_mask_long.pt").unlink(missing_ok=True)

    calib_doc_hashes = sorted(calib_doc_hashes_set)
    if calib_doc_hashes:
        manifest["calib_doc_hashes"] = calib_doc_hashes
    atomic_write_json(man_path, manifest, indent=2, sort_keys=True, trailing_newline=True)
    return {"dir": str(out_path), "prebuilt": False, "resumed": False, "manifest": manifest}


def ingest_calibration_text(
    specs: str | list[str] | tuple[str, ...],
    model_dir: Path | str,
    out_dir: Path | str,
    *,
    rows: int = 128,
    extra_coverage_rows: int = 0,
    seq_len: int = 2048,
    long_rows: int = 0,
    long_seq_len: int = DEFAULT_LONG_CALIB_SEQ_LEN,
    extra_hin_specs: str | list[str] | tuple[str, ...] | None = None,
    extra_hin_rows: int = 0,
    domain_weights: str | dict[str, float] | None = None,
    seed: int = 0,
    tokenizer: Any = None,
    trust_remote_code: bool = False,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    pack_mode: str = "single-doc",
    target_tokens: int | None = None,
    max_rows: int | None = None,
    pad_coverage_from_default: bool = True,
    default_coverage_path: Path | str | None = None,
    raw_burn_in: int = DEFAULT_RAW_BURN_IN,
    coverage_endings: bool = False,
) -> dict:
    """Ingest calibration text into ``out_dir/tokens.pt`` + ``out_dir/manifest.json`` (deterministic & resumable).

    If ``specs`` is already a single pre-built calibration directory (``tokens.pt`` + ``manifest.json``),
    validates its recorded token/mask SHA-256 digests and returns its path and manifest directly.

    Always emits single-document right-padded rows (``pack_mode="single-doc"``): zero cross-document
    stitching, ``row_lengths`` persisted in ``manifest.json``, ``valid_mask.pt`` written,
    ``kl_mask[r, row_len:] == False``, and automatic active-token budget parity via
    ``target_tokens`` / ``max_rows``.
    With ``coverage_endings=True``, shortfalls in extra coverage may use
    non-overlapping document endings after exhausting ordinary windows.
    """
    parsed = parse_text_specs(specs)
    if len(parsed) == 1 and parsed[0][0] is None and is_prebuilt_calib_dir(parsed[0][1]):
        existing = Path(parsed[0][1])
        man = _verify_prebuilt_calib_dir(existing)
        return {"dir": str(existing), "prebuilt": True, "manifest": man}

    if rows < 1 or seq_len < 16:
        raise IngestError(f"rows ({rows}) must be >= 1 and seq_len ({seq_len}) must be >= 16")
    want_long_rows, eff_long_seq_len = _validate_long_calib_args(long_rows, long_seq_len, seq_len, IngestError)
    pack_mode_s = str(pack_mode or "single-doc").strip().lower()
    if pack_mode_s != "single-doc":
        raise IngestError(f"unsupported pack_mode {pack_mode!r} (only 'single-doc' is supported)")
    if target_tokens is not None and int(target_tokens) < 0:
        raise IngestError(f"target_tokens ({target_tokens}) must be >= 0")
    if max_rows is not None and int(max_rows) < 1:
        raise IngestError(f"max_rows ({max_rows}) must be >= 1")
    eff_raw_burn_in = int(raw_burn_in)
    if eff_raw_burn_in < 0:
        raise IngestError(f"raw_burn_in ({raw_burn_in}) must be >= 0")

    weights = parse_domain_weights(domain_weights)
    model_path = Path(model_dir)
    out_path = Path(out_dir)
    tok = tokenizer if tokenizer is not None else _load_tokenizer(model_path, trust_remote_code=trust_remote_code)

    # Fingerprint input files (streaming 16 MiB SHA-256) and check cache hit BEFORE reading/parsing/tokenizing.
    src_meta, plan_items = _fingerprint_sources(parsed)
    want_extra = max(0, int(extra_coverage_rows))
    pad_src = Path(default_coverage_path) if default_coverage_path is not None else DEFAULT_CALIB_PATH
    is_already_default = _is_same_local_file(plan_items, pad_src)
    pad_src_sha: str | None = None
    if want_extra > 0 and pad_coverage_from_default and not is_already_default and pad_src.is_file():
        pad_src_sha = _sha256_file(pad_src)

    # Signature for resumable cache hit (includes tokenizer identity so switching models never reuses wrong tokens)
    tok_identity = _tokenizer_identity(model_path, tok)
    sig_payload: dict[str, Any] = {
        "format": INGEST_FORMAT,
        "packing_v": 8,
        "coverage_endings": bool(coverage_endings),
        "pack_mode": pack_mode_s,
        "sources": src_meta,
        "tokenizer": tok_identity,
        "rows": int(rows),
        "extra_coverage_rows": want_extra,
        "seq_len": int(seq_len),
        "domain_weights": weights,
        "seed": int(seed),
        "prefer_unbroken": bool(prefer_unbroken),
        "no_stitch": bool(no_stitch),
        "pad_coverage_from_default": bool(pad_coverage_from_default),
        "pad_source_sha256": pad_src_sha,
        "raw_burn_in": eff_raw_burn_in,
        "target_tokens": int(target_tokens) if target_tokens is not None else None,
        "max_rows": int(max_rows) if max_rows is not None else None,
    }
    if want_long_rows > 0:
        sig_payload["long_rows"] = want_long_rows
        sig_payload["long_seq_len"] = eff_long_seq_len
    elif int(long_seq_len) != DEFAULT_LONG_CALIB_SEQ_LEN:
        sig_payload["long_seq_len"] = int(long_seq_len)
    extra_hin_plan = None
    if extra_hin_specs and int(extra_hin_rows) > 0:
        hin_src_meta, extra_hin_plan = _fingerprint_sources(parse_text_specs(extra_hin_specs))
        sig_payload["extra_hin_sources"] = hin_src_meta
        sig_payload["extra_hin_rows"] = int(extra_hin_rows)
    ingest_sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    man_path = out_path / "manifest.json"
    tok_path = out_path / "tokens.pt"
    mask_path = out_path / "kl_mask.pt"
    valid_mask_path = out_path / "valid_mask.pt"
    long_tok_path = out_path / "tokens_long.pt"
    long_vm_path = out_path / "valid_mask_long.pt"
    if man_path.is_file() and tok_path.is_file() and mask_path.is_file() and valid_mask_path.is_file():
        try:
            prev = json.loads(man_path.read_text(encoding="utf-8"))
            long_ok = int(prev.get("long_rows") or 0) == 0 or (long_tok_path.is_file() and long_vm_path.is_file())
            prev_cats = prev.get("categories") or {}
            # Invalidate cache if canonical domain weights changed since pack was written (even when caller passed None!)
            weights_ok = True
            if weights is None and prev.get("stream_mode") != "explicit" and isinstance(prev_cats, dict) and prev_cats:
                expected_auto_w = default_calib_domain_weights_for(prev_cats, exact=True)
                if prev.get("domain_weights") != expected_auto_w:
                    weights_ok = False
            if prev.get("format") == INGEST_FORMAT and prev.get("ingest_signature") == ingest_sig and long_ok and weights_ok:
                _verify_prebuilt_calib_dir(out_path)
                return {"dir": str(out_path), "prebuilt": False, "resumed": True, "manifest": prev}
        except (OSError, json.JSONDecodeError, IngestError):
            pass

    want_total = int(rows) + want_extra
    eff_target_base_tokens = (int(rows) * int(seq_len)) if target_tokens is None else int(target_tokens)
    eff_max_base_rows = (
        max(int(rows), int(max_rows)) if max_rows is not None else max(int(rows), int(rows) * 4)
    )
    eff_target_extra_tokens = want_extra * int(seq_len)
    eff_max_extra_rows = max(want_extra, want_extra * 4) if want_extra > 0 else 0
    cap_pack_total = eff_max_base_rows + eff_max_extra_rows
    # Stream raw text lazily with bounded per-source + aggregate caps so multi-GB JSONL/JSONL.GZ files never OOM host RAM
    max_chars_src = max(64 << 20, cap_pack_total * int(seq_len) * 16)
    max_total_chars = max(256 << 20, max_chars_src * 2)

    doc_iter = _iter_plan_structured_documents(
        plan_items, max_chars_per_source=max_chars_src, max_total_chars=max_total_chars,
    )
    first_doc = next(doc_iter, None)
    if first_doc is None:
        raise IngestError("calibration text sources contained 0 non-empty documents")

    if first_doc.stream is not None:
        if extra_hin_plan is not None and int(extra_hin_rows) > 0:
            doc_iter.close()
            raise IngestError(
                "extra_hin_specs with extra_hin_rows > 0 is not supported with explicitly "
                "stream-partitioned calibration inputs; place long rows in the 'long' stream instead"
            )
        has_hf_stream = any(kind == "hf_dataset" for kind, _, _, _ in plan_items)
        if has_hf_stream:
            streamed_docs = [first_doc, *doc_iter]
        else:
            doc_iter.close()
            streamed_docs = list(_iter_plan_structured_documents(plan_items))
        return _ingest_streamed_documents(
            streamed_docs,
            tok,
            out_path,
            seq_len=int(seq_len),
            long_seq_len=int(long_seq_len),
            seed=int(seed),
            pack_mode_s=pack_mode_s,
            src_meta=src_meta,
            tok_identity=tok_identity,
            ingest_sig=ingest_sig,
            weights=weights,
            prefer_unbroken=bool(prefer_unbroken),
            no_stitch=bool(no_stitch),
            pad_coverage_from_default=bool(pad_coverage_from_default),
            eff_raw_burn_in=eff_raw_burn_in,
        )

    by_cat: dict[str, list[str]] = {}
    by_cat_docs: dict[str, list[StructuredDoc | None]] = {}
    by_cat_sub_domains: dict[str, list[str | None]] = {}
    by_cat_sub_langs: dict[str, list[str | None]] = {}
    by_cat_doc_ids: dict[str, list[str]] = {}
    calib_doc_hashes_set: set[str] = set()
    for d in itertools.chain((first_doc,), doc_iter):
        if d.stream is not None:
            raise IngestError("mixed streamed and un-streamed calibration records in the same input")
        dh = structured_doc_hash(d)
        if dh:
            calib_doc_hashes_set.add(dh)
        txt = _render_structured_doc(d, tok)
        if not txt.strip():
            continue
        row_dh = d.session_id or dh or hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest()[:16]
        by_cat.setdefault(d.category, []).append(txt)
        by_cat_docs.setdefault(d.category, []).append(d if d.messages is not None else None)
        by_cat_sub_domains.setdefault(d.category, []).append(d.sub_domain or d.project)
        by_cat_sub_langs.setdefault(d.category, []).append(d.sub_lang)
        by_cat_doc_ids.setdefault(d.category, []).append(row_dh)
    if not by_cat:
        raise IngestError("calibration text sources contained 0 non-empty documents")

    # Resolve locked canonical calibration domain weights or refuse malformed canonical schemas loudly.
    try:
        weights = validate_or_resolve_calib_domain_weights(by_cat, weights)
    except ValueError as e:
        raise IngestError(str(e)) from None

    # Cap tokenization per category: exact cap_pack_total when single-cat or weighted, or proportional char-budget cap
    # when unweighted multi-cat so huge multi-GB corpora don't tokenize 100% of unused rows.
    cat_chars = {c: sum(len(t) for t in ts) for c, ts in by_cat.items()}
    tot_chars = max(1, sum(cat_chars.values()))
    rng = random.Random(seed)
    PackedRow = tuple[list[int], list[bool], bool, str | None, str | None, int, str | None]
    packed_by_cat: dict[str, list[PackedRow]] = {}
    ending_pool = {}
    any_capped_unweighted = False
    for cat in sorted(by_cat):
        if len(by_cat) == 1 or weights is not None:
            cap_c = cap_pack_total
        else:
            share = float(cat_chars[cat]) / float(tot_chars)
            cap_c = min(cap_pack_total, max(1, int(math.ceil(cap_pack_total * share * 1.5)) + 16))
        cat_rows, cat_masks, cat_unb, cat_metas, cat_rlens = _pack_category_rows_with_masks(
            by_cat[cat],
            tok,
            seq_len,
            rng,
            max_rows=cap_c,
            sub_langs=by_cat_sub_langs[cat],
            sub_domains=by_cat_sub_domains[cat],
            chat_docs=by_cat_docs[cat],
            doc_ids=by_cat_doc_ids[cat],
            raw_burn_in=eff_raw_burn_in,
            endings=ending_pool.setdefault(cat,{}) if coverage_endings and want_extra else None,
        )
        if weights is None and len(by_cat) > 1 and len(cat_rows) >= cap_c:
            any_capped_unweighted = True
        if cat_rows:
            packed_by_cat[cat] = [
                (
                    r, cat_masks[idx], bool(cat_unb[idx]), cat_metas[idx][0], cat_metas[idx][1], int(cat_rlens[idx]),
                    (cat_metas[idx][2] if len(cat_metas[idx]) > 2 else None),
                )
                for idx, r in enumerate(cat_rows)
            ]

    avail = {c: len(rs) for c, rs in packed_by_cat.items()}
    total_avail = sum(avail.values())
    if total_avail == 0:
        raise IngestError("pack_mode='single-doc' produced 0 documents with >= 2 tokens")

    eff_alloc_weights = weights
    if eff_alloc_weights is None and any_capped_unweighted:
        c_sum = float(sum(cat_chars[c] for c in avail))
        eff_alloc_weights = {c: float(cat_chars[c]) / max(1.0, c_sum) for c in avail}

    TaggedRow = tuple[str, list[int], list[bool], bool, str | None, str | None, int, str | None]
    selected_base: list[TaggedRow] = []
    selected_extra_user: list[TaggedRow] = []
    cat_counts: dict[str, int] = {}

    if eff_target_base_tokens > 0:
        base_quota = allocate_single_doc_rows_by_tokens(
            {c: [x[5] for x in rs] for c, rs in packed_by_cat.items()},
            eff_target_base_tokens,
            eff_alloc_weights,
            max_rows=eff_max_base_rows,
            strict_missing=True,
            error_cls=IngestError,
        )
    else:
        base_quota = _allocate_counts(avail, min(int(rows), total_avail), eff_alloc_weights)
    rem_by_cat = {c: packed_by_cat[c][base_quota.get(c, 0) :] for c in packed_by_cat}
    rem_nonempty = {c: rs for c, rs in rem_by_cat.items() if rs}
    if want_extra > 0 and rem_nonempty:
        if eff_target_base_tokens > 0:
            extra_quota = allocate_single_doc_rows_by_tokens(
                {c: [x[5] for x in rs] for c, rs in rem_nonempty.items()},
                eff_target_extra_tokens,
                eff_alloc_weights,
                max_rows=eff_max_extra_rows,
                strict_missing=False,
                error_cls=IngestError,
            )
        else:
            extra_quota = _schema_allocate_counts(
                {c: len(rs) for c, rs in rem_nonempty.items()}, want_extra, eff_alloc_weights, strict_missing=False
            )
    else:
        extra_quota = {}
    for cat in sorted(packed_by_cat):
        n_base = base_quota.get(cat, 0)
        n_ext = extra_quota.get(cat, 0)
        if n_base + n_ext > 0:
            cat_counts[cat] = n_base + n_ext
        selected_base.extend((cat, *row_t) for row_t in packed_by_cat[cat][:n_base])
        selected_extra_user.extend((cat, *row_t) for row_t in packed_by_cat[cat][n_base : n_base + n_ext])

    selected_extra_padded: list[TaggedRow] = []
    selected_endings: list[TaggedRow] = []
    coverage_padded_rows = 0
    coverage_pad_source: str | None = None
    if eff_target_base_tokens > 0:
        extra_tok_got = sum(x[6] for x in selected_extra_user)
        if ending_pool and extra_tok_got < eff_target_extra_tokens:
            selected_endings = _coverage_endings(
                ending_pool, selected_base + selected_extra_user, eff_target_extra_tokens-extra_tok_got,
                eff_max_extra_rows-len(selected_extra_user), int(seq_len), resolve_pad_token_id(tok),
            )
            for item in selected_endings:
                cat_counts[item[0]] += 1
                extra_tok_got += item[6]
        extra_tok_shortfall = max(0, eff_target_extra_tokens - extra_tok_got)
        extra_shortfall = (
            int(math.ceil(extra_tok_shortfall / float(seq_len)))
            if (extra_tok_shortfall > 0 and len(selected_extra_user)+len(selected_endings) < eff_max_extra_rows)
            else 0
        )
    else:
        extra_tok_shortfall = 0
        extra_shortfall = max(0, want_extra - len(selected_extra_user))
    base_shortfall = max(0, int(rows) - len(selected_base))

    if want_extra > 0 and extra_shortfall > 0:
        if not pad_coverage_from_default:
            total_got = len(selected_base) + len(selected_extra_user) + len(selected_endings)
            detail = (
                f"base={len(selected_base)}/{int(rows)}, extra_coverage={len(selected_extra_user)+len(selected_endings)}/{want_extra}, "
                f"shortfall={extra_shortfall} extra coverage row(s)"
            )
            if base_shortfall > 0:
                detail += f" and {base_shortfall} base row(s)"
            raise IngestError(
                f"calibration text supplied {total_got}/{want_total} rows ({detail}), and --no-coverage-pad was set; "
                f"provide more calibration text via --calib, lower --coverage-rows, "
                f"or omit --no-coverage-pad to pad extra MoE coverage rows from bundled default_calib"
            )
        if not is_already_default:
            if not pad_src.is_file():
                raise IngestError(
                    f"calibration text ran short by {extra_shortfall}/{want_extra} extra MoE coverage row(s), "
                    f"and bundled default_calib was not found at {pad_src}"
                )
            # Deduplicate bundled default_calib against user's --text (exact + 100-char shingles + token rows)
            user_norms: set[str] = set()
            user_shingles: set[str] = set()
            for ts in by_cat.values():
                for txt in ts:
                    nt = _norm_dedup_text(txt)
                    if nt:
                        user_norms.add(nt)
                        user_shingles.update(_dedup_shingles(nt, k=100, stride=25))
            existing_row_keys = {tuple(row[1]) for row in selected_base + selected_endings}
            existing_row_keys.update(tuple(row[1]) for row in selected_extra_user)

            pad_row_cap = eff_max_extra_rows - len(selected_extra_user) - len(selected_endings)
            pad_max_chars = max(64 << 20, max(extra_shortfall, pad_row_cap) * int(seq_len) * 20)
            pad_by_cat: dict[str, list[str]] = {}
            pad_by_cat_docs: dict[str, list[StructuredDoc | None]] = {}
            pad_by_cat_sd: dict[str, list[str | None]] = {}
            pad_by_cat_sl: dict[str, list[str | None]] = {}
            for pd in _iter_jsonl_structured(pad_src, "general", max_chars=pad_max_chars):
                p_txt = _render_structured_doc(pd, tok)
                nt = _norm_dedup_text(p_txt)
                if not nt or nt in user_norms:
                    continue
                if user_shingles and (_dedup_shingles(nt, k=100, stride=10) & user_shingles):
                    continue
                pad_by_cat.setdefault(pd.category, []).append(p_txt)
                pad_by_cat_docs.setdefault(pd.category, []).append(pd if pd.messages is not None else None)
                pad_by_cat_sd.setdefault(pd.category, []).append(pd.sub_domain)
                pad_by_cat_sl.setdefault(pd.category, []).append(pd.sub_lang)

            pad_rng = random.Random(seed + 1337)
            pad_packed_by_cat: dict[str, list[PackedRow]] = {}
            for p_cat in sorted(pad_by_cat):
                p_rows, p_masks, p_unb, p_metas, p_rlens = _pack_category_rows_with_masks(
                    pad_by_cat[p_cat],
                    tok,
                    seq_len,
                    pad_rng,
                    max_rows=pad_row_cap,
                    sub_langs=pad_by_cat_sl[p_cat],
                    sub_domains=pad_by_cat_sd[p_cat],
                    chat_docs=pad_by_cat_docs[p_cat],
                    raw_burn_in=eff_raw_burn_in,
                )
                deduped_rows: list[PackedRow] = []
                for idx_r, r in enumerate(p_rows):
                    rk = tuple(r)
                    if rk not in existing_row_keys:
                        existing_row_keys.add(rk)
                        deduped_rows.append(
                            (
                                r, p_masks[idx_r], bool(p_unb[idx_r]), p_metas[idx_r][0], p_metas[idx_r][1], int(p_rlens[idx_r]),
                                (p_metas[idx_r][2] if len(p_metas[idx_r]) > 2 else None),
                            )
                        )
                if deduped_rows:
                    pad_packed_by_cat[p_cat] = deduped_rows

            pad_avail = {c: len(rs) for c, rs in pad_packed_by_cat.items()}
            if sum(pad_avail.values()) > 0:
                pad_weights = default_calib_domain_weights_for(pad_avail)
                if eff_target_base_tokens > 0:
                    pad_take = allocate_single_doc_rows_by_tokens(
                        {c: [x[5] for x in rs] for c, rs in pad_packed_by_cat.items()},
                        extra_tok_shortfall,
                        pad_weights,
                        max_rows=pad_row_cap,
                        strict_missing=False,
                        error_cls=IngestError,
                    )
                else:
                    pad_take = _allocate_counts(pad_avail, extra_shortfall, pad_weights)
                for p_cat in sorted(pad_take):
                    n_p = pad_take[p_cat]
                    if n_p > 0:
                        cat_counts[p_cat] = cat_counts.get(p_cat, 0) + n_p
                        selected_extra_padded.extend((p_cat, *row_t) for row_t in pad_packed_by_cat[p_cat][:n_p])
                coverage_padded_rows = len(selected_extra_padded)
                if coverage_padded_rows > 0:
                    coverage_pad_source = str(pad_src)
                    src_label = ", ".join(s for _, s in parsed)
                    print(
                        f"[fitq] MoE coverage pool: padded {coverage_padded_rows}/{want_extra} extra coverage rows "
                        f"from bundled default_calib (base rows 100% from {src_label}; "
                        f"pass --no-coverage-pad to require all rows from --text)",
                        file=sys.stderr,
                        flush=True,
                    )

    rng.shuffle(selected_base)
    rng.shuffle(selected_extra_user)
    rng.shuffle(selected_extra_padded)
    # Keep user --text extra coverage rows ahead of padded rows so MoE early-stop consumes on-policy rows first!
    selected_extra = selected_extra_user + selected_endings + selected_extra_padded
    all_tagged = selected_base + selected_extra
    all_rows = [r for _, r, _, _, _, _, _, _ in all_tagged]
    all_masks = [m for _, _, m, _, _, _, _, _ in all_tagged]
    row_categories = [c for c, _, _, _, _, _, _, _ in all_tagged]
    row_is_unbroken = [True] * len(all_tagged)
    row_sub_domains = [sd for _, _, _, _, sd, _, _, _ in all_tagged]
    row_sub_langs = [sl for _, _, _, _, _, sl, _, _ in all_tagged]
    row_lengths = [int(rl) for _, _, _, _, _, _, rl, _ in all_tagged]
    row_doc_ids = [
        (did if did else hashlib.sha256(bytes(str(r[: min(len(r), 256)]).encode("ascii"))).hexdigest()[:16])
        for _, r, _, _, _, _, _, did in all_tagged
    ]
    base_distinct_sessions = len(set(row_doc_ids[: len(selected_base)])) if selected_base else 0
    total_distinct_sessions = len(set(row_doc_ids)) if row_doc_ids else 0
    base_unbroken_rows = len(selected_base)
    base_stitched_rows = 0
    total_unbroken_rows = len(all_tagged)
    total_stitched_rows = 0
    import torch
    tensor = torch.tensor(all_rows, dtype=torch.int64).contiguous()
    mask_tensor = torch.tensor(all_masks, dtype=torch.bool).contiguous()
    rl_t = torch.tensor(row_lengths, dtype=torch.int64).unsqueeze(1)
    valid_mask_tensor = (torch.arange(int(seq_len), dtype=torch.int64).unsqueeze(0) < rl_t).contiguous()
    mask_tensor = (mask_tensor & valid_mask_tensor).contiguous()
    valid_mask_sha = hashlib.sha256(valid_mask_tensor.numpy().tobytes()).hexdigest()
    ids_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    mask_sha = hashlib.sha256(mask_tensor.numpy().tobytes()).hexdigest()
    # The first token has no preceding logit within its window.
    targets = mask_tensor[:, 1:].sum(dim=1)
    kl_scored_tok = int(targets.sum().item())
    kl_total_tok = int(sum(row_lengths))

    long_rows_ids, long_row_lens, long_row_cats, long_row_sds = (
        _select_long_context_rows_impl(
            by_cat, by_cat_docs, by_cat_sub_domains, tok, long_rows=want_long_rows, long_seq_len=eff_long_seq_len,
            min_seq_len=int(seq_len), seed=int(seed), pad_id=resolve_pad_token_id(tok),
            encode_batch=_encode_batch,
            doc_kl_mask=lambda d, r, i, t: _doc_kl_mask(d, r, i, t, raw_burn_in=eff_raw_burn_in),
            exclude_rows=all_rows,
        )
        if want_long_rows > 0
        else ([], [], [], [])
    )
    if extra_hin_plan is not None and int(extra_hin_rows) > 0:
        hin_plan = extra_hin_plan
        hin_seq_len = len(long_rows_ids[0]) if long_rows_ids else int(seq_len)
        hin_pad_id = resolve_pad_token_id(tok)
        hin_by_cat: dict[str, list[str]] = {}
        hin_by_cat_docs: dict[str, list[StructuredDoc | None]] = {}
        hin_by_cat_sd: dict[str, list[str | None]] = {}
        hin_by_cat_sl: dict[str, list[str | None]] = {}
        hin_max_chars = max(64 << 20, int(extra_hin_rows) * hin_seq_len * 20)
        for hd in _iter_plan_structured_documents(
            hin_plan, max_chars_per_source=hin_max_chars, max_total_chars=hin_max_chars * 2,
        ):
            htxt = _render_structured_doc(hd, tok)
            if not htxt.strip():
                continue
            hin_by_cat.setdefault(hd.category, []).append(htxt)
            hin_by_cat_docs.setdefault(hd.category, []).append(hd if hd.messages is not None else None)
            hin_by_cat_sd.setdefault(hd.category, []).append(hd.sub_domain)
            hin_by_cat_sl.setdefault(hd.category, []).append(hd.sub_lang)
        hin_rng = random.Random(int(seed) + 4242)
        hin_selected: list[tuple[list[int], int, str, str | None]] = []
        seen_hin = {tuple(r[: min(64, len(r))]) for r in all_rows}
        seen_hin.update(tuple(r[: min(64, len(r))]) for r in long_rows_ids)
        for h_cat in sorted(hin_by_cat):
            h_rows, _hm, _hu, h_metas, h_rlens = _pack_category_rows_with_masks(
                hin_by_cat[h_cat],
                tok,
                hin_seq_len,
                hin_rng,
                max_rows=int(extra_hin_rows),
                sub_langs=hin_by_cat_sl[h_cat],
                sub_domains=hin_by_cat_sd[h_cat],
                chat_docs=hin_by_cat_docs[h_cat],
                raw_burn_in=eff_raw_burn_in,
            )
            for idx_h, hr in enumerate(h_rows):
                pref = tuple(hr[: min(64, len(hr))])
                if pref in seen_hin:
                    continue
                seen_hin.add(pref)
                if len(hr) < hin_seq_len:
                    hr = list(hr) + [hin_pad_id] * (hin_seq_len - len(hr))
                hin_selected.append((hr[:hin_seq_len], int(h_rlens[idx_h]), f"hin_{h_cat}", h_metas[idx_h][0]))
        hin_rng.shuffle(hin_selected)
        for hr, hrl, hcat, hsd in hin_selected[: int(extra_hin_rows)]:
            long_rows_ids.append(hr)
            long_row_lens.append(hrl)
            long_row_cats.append(hcat)
            long_row_sds.append(hsd)
        if long_rows_ids:
            eff_long_seq_len = len(long_rows_ids[0])

    out_path.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(tensor, tok_path)
    atomic_torch_save(mask_tensor, mask_path)
    atomic_torch_save(valid_mask_tensor, valid_mask_path)
    files_rec: dict[str, Any] = {
        "tokens.pt": {
            "rows": int(tensor.shape[0]),
            "seq_len": int(seq_len),
            "ids_sha256": ids_sha,
        },
        "kl_mask.pt": {
            "rows": int(mask_tensor.shape[0]),
            "seq_len": int(seq_len),
            "mask_sha256": mask_sha,
        },
        "valid_mask.pt": {
            "rows": int(valid_mask_tensor.shape[0]),
            "seq_len": int(seq_len),
            "mask_sha256": valid_mask_sha,
        },
    }
    dom_lens: dict[str, list[int]] = {}
    for c_i, rl_i in zip(row_categories, row_lengths):
        dom_lens.setdefault(c_i, []).append(rl_i)
    manifest: dict[str, Any] = {
        "format": INGEST_FORMAT,
        "text_id": f"ingest_{ids_sha[:16]}",
        "ingest_signature": ingest_sig,
        "pack_mode": pack_mode_s,
        "tokenizer": tok_identity,
        "rows": int(tensor.shape[0]),
        "base_rows": len(selected_base),
        "extra_coverage_rows": len(selected_extra),
        "coverage_padded_rows": int(coverage_padded_rows),
        "coverage_pad_source": coverage_pad_source,
        "coverage_ending_rows": len(selected_endings),
        "pad_coverage_from_default": bool(pad_coverage_from_default),
        "unbroken_rows": int(total_unbroken_rows),
        "stitched_rows": int(total_stitched_rows),
        "base_unbroken_rows": int(base_unbroken_rows),
        "base_stitched_rows": int(base_stitched_rows),
        "row_is_unbroken": row_is_unbroken,
        "seq_len": int(seq_len),
        "seed": int(seed),
        "prefer_unbroken": bool(prefer_unbroken),
        "no_stitch": bool(no_stitch),
        "categories": cat_counts,
        "row_categories": row_categories,
        "domain_weights": weights,
        "sources": src_meta,
        "kl_scored_tokens": kl_scored_tok,
        "kl_mask_tokens": int(mask_tensor.sum().item()),
        "zero_target_rows": int((targets == 0).sum().item()),
        "kl_total_tokens": kl_total_tok,
        "kl_scored_fraction": round(float(kl_scored_tok) / float(max(1, kl_total_tok)), 6),
        "raw_burn_in": eff_raw_burn_in,
        "files": files_rec,
        "pad_token_id": int(resolve_pad_token_id(tok)),
        "row_lengths": row_lengths,
        "active_tokens": int(sum(row_lengths)),
        "base_active_tokens": int(sum(row_lengths[: len(selected_base)])),
        "mean_row_len": round(float(sum(row_lengths)) / float(max(1, len(row_lengths))), 2),
        "mean_row_len_by_domain": {
            c: round(float(sum(v)) / float(len(v)), 2) for c, v in sorted(dom_lens.items())
        },
        "active_tokens_by_domain": {c: int(sum(v)) for c, v in sorted(dom_lens.items())},
    }
    if any(sd is not None for sd in row_sub_domains):
        sd_counts: dict[str, int] = {}
        for sd in row_sub_domains:
            if sd is not None:
                sd_counts[sd] = sd_counts.get(sd, 0) + 1
        manifest["sub_domains"] = dict(sorted(sd_counts.items()))
        manifest["row_sub_domains"] = row_sub_domains
    if any(sl is not None for sl in row_sub_langs):
        manifest["row_sub_langs"] = row_sub_langs
    # Persist true root document/session IDs per emitted row (shared across multi-window chunks & marathon slices)
    manifest["row_doc_ids"] = row_doc_ids
    manifest["distinct_sessions"] = int(total_distinct_sessions)
    manifest["base_distinct_sessions"] = int(base_distinct_sessions)
    _write_long_calib_files(
        out_path, long_rows_ids=long_rows_ids, long_row_lens=long_row_lens, long_row_cats=long_row_cats,
        long_row_sds=long_row_sds, long_seq_len=eff_long_seq_len, files_rec=files_rec, manifest=manifest,
    )
    calib_doc_hashes = sorted(calib_doc_hashes_set)
    if calib_doc_hashes:
        manifest["calib_doc_hashes"] = calib_doc_hashes
    atomic_write_json(man_path, manifest, indent=2, sort_keys=True, trailing_newline=True)
    return {"dir": str(out_path), "prebuilt": False, "resumed": False, "manifest": manifest}


from fitq.text.kl_mask import (
    common_prefix_len as _common_prefix_len,
    find_assistant_token_spans,
    locate_fallback_assistant_span as _locate_fallback_assistant_span,
    resolve_pad_token_id,
    tool_call_anchor as _tool_call_anchor,
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m fitq.text.ingest",
        description="Pack calibration text specifications into tokenized rows (tokens.pt + kl_mask.pt + manifest.json).",
    )
    p.add_argument("--json-config", default=None, help="JSON object matching fitq quantize --dry-run ingest stage config")
    p.add_argument("--specs", nargs="+", default=None, help="One or more calibration text specs (e.g. default or path)")
    p.add_argument("--model", default=None, help="HF model directory (for tokenizer & chat template)")
    p.add_argument("--out", default=None, help="Output directory for tokens.pt / kl_mask.pt / manifest.json")
    p.add_argument("--rows", type=int, default=128, help="Base calibration rows (default: 128)")
    p.add_argument("--extra-coverage-rows", type=int, default=0, help="Extra MoE coverage rows (default: 0)")
    p.add_argument("--seq-len", type=int, default=2048, help="Tokens per row (default: 2048)")
    p.add_argument("--long-calib-rows", type=int, default=0,
                   help="Optional unpacked long-context calibration rows (default: 0; e.g. 16)")
    p.add_argument("--long-seq-len", type=int, default=DEFAULT_LONG_CALIB_SEQ_LEN,
                   help=f"Tokens per long-context calibration row (default: {DEFAULT_LONG_CALIB_SEQ_LEN})")
    p.add_argument("--extra-hin-specs", nargs="+", default=None,
                   help="Optional input-only extra H_in prose/long text specs appended to tokens_long.pt (never scored in H_out/Fisher)")
    p.add_argument("--extra-hin-rows", type=int, default=0,
                   help="Number of input-only extra H_in rows from --extra-hin-specs (default: 0)")
    p.add_argument("--pack-mode", choices=("single-doc",), default="single-doc", help=argparse.SUPPRESS)
    p.add_argument("--target-tokens", type=int, default=None,
                   help="Target base active tokens in single-doc mode (default: rows*seq_len; 0 disables auto-scaling)")
    p.add_argument("--max-rows", type=int, default=None,
                   help="Maximum base rows cap when auto-scaling in single-doc mode (default: 4*rows)")
    p.add_argument("--domain-weights", default=None, help="Optional category=weight pairs (e.g. code=0.6,chat=0.4)")
    p.add_argument("--seed", type=int, default=0, help="Deterministic packing seed (default: 0)")
    p.add_argument("--no-stitch", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-coverage-pad", action="store_true", help="Refuse to pad missing coverage rows from default_calib")
    p.add_argument("--trust-remote-code", action="store_true", help="Allow custom tokenizer code")
    a = p.parse_args(argv)

    if a.json_config is not None:
        cfg = json.loads(a.json_config)
        if not isinstance(cfg, dict):
            p.error("--json-config must decode to a JSON object")
        for req in ("specs", "model", "out"):
            if req not in cfg:
                p.error(f"--json-config missing required key {req!r}")
        res = ingest_calibration_text(
            cfg["specs"],
            cfg["model"],
            cfg["out"],
            rows=int(cfg.get("rows", 128)),
            extra_coverage_rows=int(cfg.get("extra_coverage_rows", 0)),
            seq_len=int(cfg.get("seq_len", 2048)),
            long_rows=int(cfg.get("long_rows", 0)),
            long_seq_len=int(cfg.get("long_seq_len", DEFAULT_LONG_CALIB_SEQ_LEN)),
            extra_hin_specs=cfg.get("extra_hin_specs"),
            extra_hin_rows=int(cfg.get("extra_hin_rows", 0)),
            domain_weights=cfg.get("domain_weights"),
            seed=int(cfg.get("seed", 0)),
            no_stitch=bool(cfg.get("no_stitch", False)),
            pack_mode=str(cfg.get("pack_mode", "single-doc")),
            target_tokens=(int(cfg["target_tokens"]) if cfg.get("target_tokens") is not None else None),
            max_rows=(int(cfg["max_rows"]) if cfg.get("max_rows") is not None else None),
            pad_coverage_from_default=bool(cfg.get("pad_coverage_from_default", True)),
            trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        )
    else:
        if not (a.specs and a.model and a.out):
            p.error("provide either --json-config or all of --specs, --model, and --out")
        res = ingest_calibration_text(
            a.specs,
            a.model,
            a.out,
            rows=a.rows,
            extra_coverage_rows=a.extra_coverage_rows,
            seq_len=a.seq_len,
            long_rows=a.long_calib_rows,
            long_seq_len=a.long_seq_len,
            extra_hin_specs=a.extra_hin_specs,
            extra_hin_rows=a.extra_hin_rows,
            domain_weights=a.domain_weights,
            seed=a.seed,
            no_stitch=a.no_stitch,
            pack_mode=a.pack_mode,
            target_tokens=a.target_tokens,
            max_rows=a.max_rows,
            pad_coverage_from_default=not a.no_coverage_pad,
            trust_remote_code=a.trust_remote_code,
        )
    man = res["manifest"]
    mode_tag = f" ({man['pack_mode']}, active_tokens={man['active_tokens']})" if man.get("pack_mode") == "single-doc" else ""
    print(f"[fitq.text.ingest] packed {man['rows']}x{man['seq_len']} rows{mode_tag} -> {res['dir']}", flush=True)
    return 0


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main

    run_stage_main(main)   # ensure a failed stage exits even if a worker thread is blocked
