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

from dataclasses import dataclass
import gzip
import hashlib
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
from fitq.text.kl_mask import (
    DEFAULT_RAW_BURN_IN,
    allocate_single_doc_rows_by_tokens,
    build_raw_token_kl_mask,
    build_token_kl_mask_from_spans,
    pack_stream_docs_guarded,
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
    structured_doc_hash,
    allocate_counts as _schema_allocate_counts,
    default_calib_domain_weights_for,
    extract_record_tags,
    extract_sub_domain,
    extract_sub_lang,
    validate_or_resolve_calib_domain_weights,
)


from fitq.text.stream import (
    StructuredDoc,
    extract_thinking_controls as _extract_thinking_controls,
    iter_hf_structured as _stream_iter_hf_structured,
    iter_jsonl_structured as _stream_iter_jsonl_structured,
    iter_plan_structured_documents as _stream_iter_plan_structured_documents,
    iter_txt_file as _stream_iter_txt_file,
    open_text_auto as _open_text_auto,
)

INGEST_FORMAT = "fitq-calib-ingest/1"
TEXT_EXTS = (".jsonl", ".txt", ".jsonl.gz", ".txt.gz")
DEFAULT_CALIB_PATH = Path(__file__).resolve().parent / "default_calib.jsonl.gz"
DEFAULT_EVAL_PATH = Path(__file__).resolve().parent / "default_eval.jsonl.gz"
FALLBACK_HF_CALIB = "hf:Salesforce/wikitext:wikitext-2-raw-v1"
DEFAULT_CALIB_DOMAIN_WEIGHTS: dict[str, float] = dict(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
DEFAULT_EVAL_DOMAIN_WEIGHTS: dict[str, float] = dict(DEFAULT_V4_EVAL_DOMAIN_WEIGHTS)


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
_LOCAL_FILE_EXTS = frozenset({
    ".jsonl", ".txt", ".json", ".csv", ".tsv", ".parquet", ".pt", ".pth", ".bin",
    ".gz", ".bz2", ".xz", ".tar", ".zip", ".md", ".yaml", ".yml",
})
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


def is_hf_dataset_spec(src: str) -> bool:
    """True iff ``src`` is an explicit HuggingFace dataset spec (``hf:...``) or an extensionless ``org/repo`` hub ID.

    Missing local file paths like ``data/calib.jsonl``, ``./foo/bar.txt``, ``/abs/path``, or multi-segment
    ``a/b/c`` are NEVER mistaken for HuggingFace datasets.
    """
    s = str(src).strip()
    if not s:
        return False
    if s.startswith("hf:"):
        return True
    if Path(s).exists():
        return False
    if s.startswith(("/", ".", "~")):
        return False
    base = s.split(":", 1)[0]
    if base.count("/") != 1:
        return False
    org, repo = base.split("/", 1)
    if not org or not repo:
        return False
    if Path(repo).suffix.lower() in _LOCAL_FILE_EXTS:
        return False
    return True


class IngestError(ValueError):
    """Hard refusal for invalid or empty calibration text inputs."""


def is_prebuilt_calib_dir(path: Path | str) -> bool:
    """True when ``path`` is an existing packed calibration directory (``tokens.pt`` + ``manifest.json``)."""
    p = Path(path)
    return p.is_dir() and (p / "tokens.pt").is_file() and (p / "manifest.json").is_file()


def parse_domain_weights(raw: str | dict[str, float] | None) -> dict[str, float] | None:
    """Parse ``code=0.6,chat=0.4`` into normalized positive weights."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        items = {}
        for k, v in raw.items():
            ks = str(k).strip()
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise IngestError(f"--domain-weights {k!r}={v!r}: weight must be a number") from None
            if not ks or not math.isfinite(fv) or fv <= 0.0:
                raise IngestError(f"--domain-weights {k!r}={v!r}: weight must be finite and > 0")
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
                raise IngestError(f"--domain-weights {part!r}: expected category=weight (e.g. code=0.6,chat=0.4)")
            k, v = part.split("=", 1)
            k = k.strip()
            try:
                fv = float(v.strip())
            except ValueError:
                raise IngestError(f"--domain-weights {part!r}: weight must be a number") from None
            if not k or not math.isfinite(fv) or fv <= 0.0:
                raise IngestError(f"--domain-weights {part!r}: weight must be finite and > 0")
            items[k] = fv
    if not items:
        return None
    tot = sum(items.values())
    return {k: v / tot for k, v in sorted(items.items())}


def parse_text_specs(specs: str | list[str] | tuple[str, ...]) -> list[tuple[str | None, str]]:
    """Parse ``--text`` specs into ``[(category_or_None, source_str), ...]``.

    Supports:
      - single path: ``/path/to/calib.jsonl`` -> ``[(None, '/path/to/calib.jsonl')]``
      - category pair: ``code=/path/code.jsonl`` -> ``[('code', '/path/code.jsonl')]``
      - comma-separated pairs: ``code=a.jsonl,chat=b.jsonl`` -> ``[('code', 'a.jsonl'), ('chat', 'b.jsonl')]``
      - list of specs (from repeatable ``--text``)
    """
    raw_list = [specs] if isinstance(specs, (str, Path)) else list(specs)
    out: list[tuple[str | None, str]] = []
    for item in raw_list:
        s = str(item).strip()
        if not s:
            continue
        # Only split on commas when at least one part has category=path or multiple existing paths
        parts = [p.strip() for p in s.split(",")] if ("," in s and ("=" in s or not Path(s).exists())) else [s]
        for p in parts:
            if not p:
                continue
            if "=" in p and not Path(p).exists():
                cat, src = p.split("=", 1)
                cat, src = cat.strip(), src.strip()
                if not cat or not src:
                    raise IngestError(f"invalid category=path text spec: {p!r}")
                out.append((cat, src))
            else:
                out.append((None, p))
    if not out:
        raise IngestError("no calibration text sources provided")
    return out


_CHAT_TEMPLATE_TOOLS_FALLBACKS: int = 0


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
    extra_rc: dict[str, Any] = {}
    if reasoning_effort is not None:
        extra_rc["reasoning_effort"] = str(reasoning_effort)
    if preserve_thinking is not None:
        extra_rc["preserve_thinking"] = bool(preserve_thinking)

    def _try_call(**kwargs: Any) -> tuple[bool, str | None, BaseException | None]:
        try:
            rendered = tok.apply_chat_template(
                norm, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs,
            )
            if isinstance(rendered, str) and rendered.strip():
                return True, rendered, None
            return True, None, None
        except ValueError:
            if extra_rc:
                raise
            return False, None, None
        except Exception as exc:
            return False, None, exc

    def _call_with_rc(base_kw: dict[str, Any]) -> tuple[bool, str | None, BaseException | None]:
        if extra_rc:
            ok, rendered, exc = _try_call(**base_kw, **extra_rc)
            if ok:
                return True, rendered, None
            if not isinstance(exc, TypeError):
                return False, None, exc
        return _try_call(**base_kw)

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
    from fitq.text.schema import reasoning_tag_pairs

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


def _extract_record_sub_domain(obj: dict) -> str | None:
    """Extract optional normalized ``sub_domain`` tag from a JSONL / HF record, else ``None``."""
    return extract_sub_domain(obj)


def _extract_record_sub_lang(obj: dict) -> str | None:
    """Extract optional normalized ``sub_lang`` tag from a JSONL / HF record, else ``None``."""
    return extract_sub_lang(obj)


def _read_jsonl_file_meta(
    path: Path,
    default_cat: str,
    tok: Any,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str, str | None, str | None]]:
    out: list[tuple[str, str, str | None, str | None]] = []
    for d in _iter_jsonl_structured(path, default_cat, explicit_cat=explicit_cat, max_chars=max_chars):
        txt = _render_structured_doc(d, tok)
        if txt.strip():
            out.append((d.category, txt, d.sub_domain, d.sub_lang))
    return out


def _read_jsonl_file_tagged(
    path: Path,
    default_cat: str,
    tok: Any,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str, str | None]]:
    return [
        (cat, txt, sl)
        for cat, txt, _sd, sl in _read_jsonl_file_meta(
            path, default_cat, tok, explicit_cat=explicit_cat, max_chars=max_chars
        )
    ]


def _read_jsonl_file(
    path: Path,
    default_cat: str,
    tok: Any,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str]]:
    return [
        (cat, txt)
        for cat, txt, _ in _read_jsonl_file_tagged(
            path, default_cat, tok, explicit_cat=explicit_cat, max_chars=max_chars
        )
    ]


def _read_txt_file(path: Path, default_cat: str, *, max_chars: int | None = None) -> list[tuple[str, str]]:
    """Read a plain or gzipped ``.txt`` file preserving continuous documents intact."""
    return list(_stream_iter_txt_file(path, default_cat, max_chars=max_chars))


def _load_hf_dataset_meta(
    spec: str,
    default_cat: str,
    tok: Any,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str, str | None, str | None]]:
    out: list[tuple[str, str, str | None, str | None]] = []
    for d in _iter_hf_structured(spec, default_cat, max_docs=max_docs, explicit_cat=explicit_cat, max_chars=max_chars):
        txt = _render_structured_doc(d, tok)
        if txt.strip():
            out.append((d.category, txt, d.sub_domain, d.sub_lang))
    return out


def _load_hf_dataset_tagged(
    spec: str,
    default_cat: str,
    tok: Any,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str, str | None]]:
    return [
        (cat, txt, sl)
        for cat, txt, _sd, sl in _load_hf_dataset_meta(
            spec, default_cat, tok, max_docs=max_docs, explicit_cat=explicit_cat, max_chars=max_chars
        )
    ]


def _load_hf_dataset(
    spec: str,
    default_cat: str,
    tok: Any,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[tuple[str, str]]:
    return [
        (cat, txt)
        for cat, txt, _ in _load_hf_dataset_tagged(
            spec, default_cat, tok, max_docs=max_docs, explicit_cat=explicit_cat, max_chars=max_chars
        )
    ]


_SHA_CHUNK = 1 << 24  # 16 MiB streaming SHA-256 chunks (never loads multi-GB files into RAM!)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_SHA_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint_sources(specs: list[tuple[str | None, str]]) -> tuple[list[dict], list[tuple[str, str, Path | str, bool]]]:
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
            src_meta.append({"kind": "hf_dataset", "name": src, "category": cat})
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


def _read_jsonl_structured(
    path: Path,
    default_cat: str,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[StructuredDoc]:
    """Read a JSONL/JSONL.GZ file into ``StructuredDoc`` items preserving optional ``sub_domain``/``sub_lang``."""
    return list(_iter_jsonl_structured(path, default_cat, explicit_cat=explicit_cat, max_chars=max_chars))


def _iter_hf_structured(
    spec: str,
    default_cat: str,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
):
    return _stream_iter_hf_structured(
        spec, default_cat, max_docs=max_docs, explicit_cat=explicit_cat, max_chars=max_chars, error_cls=IngestError,
    )


def _load_hf_structured(
    spec: str,
    default_cat: str,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
) -> list[StructuredDoc]:
    return list(
        _iter_hf_structured(spec, default_cat, max_docs=max_docs, explicit_cat=explicit_cat, max_chars=max_chars)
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


def _load_plan_documents_meta(
    plan_items: list[tuple[str, str, Path | str, bool]],
    tok: Any,
    *,
    max_chars_per_source: int | None = None,
) -> list[tuple[str, str, str | None, str | None]]:
    docs: list[tuple[str, str, str | None, str | None]] = []
    for kind, cat, target, explicit in plan_items:
        if kind == "jsonl":
            docs.extend(_read_jsonl_file_meta(Path(target), cat, tok, explicit_cat=explicit, max_chars=max_chars_per_source))
        elif kind == "txt":
            for c, txt in _read_txt_file(Path(target), cat, max_chars=max_chars_per_source):
                docs.append((c, txt, None, None))
        elif kind == "hf_dataset":
            docs.extend(_load_hf_dataset_meta(str(target), cat, tok, explicit_cat=explicit, max_chars=max_chars_per_source))
        elif kind == "native_session":
            from fitq.text.sessions import iter_native_session_structured_docs

            for d in iter_native_session_structured_docs(Path(target), cat, explicit_cat=explicit, max_chars=max_chars_per_source):
                txt = _render_structured_doc(d, tok)
                if txt.strip():
                    docs.append((d.category, txt, d.sub_domain, d.sub_lang))
    if not docs:
        raise IngestError("calibration text sources contained 0 non-empty documents")
    return docs


def _load_plan_documents_tagged(
    plan_items: list[tuple[str, str, Path | str, bool]],
    tok: Any,
    *,
    max_chars_per_source: int | None = None,
) -> list[tuple[str, str, str | None]]:
    return [
        (cat, txt, sl)
        for cat, txt, _sd, sl in _load_plan_documents_meta(plan_items, tok, max_chars_per_source=max_chars_per_source)
    ]


def _load_plan_documents(
    plan_items: list[tuple[str, str, Path | str, bool]],
    tok: Any,
    *,
    max_chars_per_source: int | None = None,
) -> list[tuple[str, str]]:
    return [
        (cat, txt)
        for cat, txt, _ in _load_plan_documents_tagged(plan_items, tok, max_chars_per_source=max_chars_per_source)
    ]


def _collect_documents(specs: list[tuple[str | None, str]], tok: Any) -> tuple[list[tuple[str, str]], list[dict]]:
    """Collect ``[(category, text), ...]`` and source fingerprints from all specs."""
    src_meta, plan_items = _fingerprint_sources(specs)
    docs = _load_plan_documents(plan_items, tok)
    return docs, src_meta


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
    file_hashes: dict[str, str] = {}
    if model_path.is_dir():
        for fname in _TOKENIZER_FILES:
            fp = model_path / fname
            if fp.is_file():
                file_hashes[fname] = _sha256_file(fp)
    return {
        "model_name": model_path.name,
        "tokenizer_class": type(tok).__name__,
        "vocab_size": int(vocab_size) if isinstance(vocab_size, int) else None,
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "bos_token_id": getattr(tok, "bos_token_id", None),
        "files_sha256": file_hashes,
    }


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
    want_thinking = _has_reasoning_trace(doc.messages)
    spans = find_assistant_token_spans(
        doc.messages, tok, rendered, ids,
        enable_thinking=want_thinking, tools=doc.tools, min_turn_index=min_turn,
    )
    return build_token_kl_mask_from_spans(len(ids), spans)


def _pack_single_bucket(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    pack_mode: str = "pack",
    sub_langs: list[str | None] | None = None,
    sub_domains: list[str | None] | None = None,
    chat_docs: list[StructuredDoc | None] | None = None,
    doc_ids: list[str] | None = None,
    bucket_sd: str | None = None,
    conv_seam_width: int = 1,
    raw_burn_in: int = DEFAULT_RAW_BURN_IN,
) -> tuple[list[list[int]], list[list[bool]], list[bool], list[tuple[Any, ...]], list[int]]:
    """Pack one homogeneous bucket (category or sub-domain) into ``seq_len`` rows with aligned ``kl_mask``."""
    order, strat_keys = _stratified_doc_order(len(texts), sub_langs, rng)
    step = max(1, int(batch_size))
    cap = int(max_rows) if (max_rows is not None and max_rows > 0) else None
    need_tokens = (cap * int(seq_len)) if cap is not None else None
    is_single_doc = pack_mode == "single-doc"
    pad_id = resolve_pad_token_id(tok) if is_single_doc else eos_id

    if not is_single_doc and not prefer_unbroken and not no_stitch:
        docs_stream: list[tuple[list[int], list[bool], bool]] = []
        tot_tok = 0
        for off in range(0, len(order), step):
            batch_indices = order[off : off + step]
            batch_texts = [texts[idx] for idx in batch_indices]
            for doc_idx, txt, ids in zip(batch_indices, batch_texts, _encode_batch(tok, batch_texts)):
                if not ids:
                    continue
                cdoc = chat_docs[doc_idx] if (chat_docs is not None and doc_idx < len(chat_docs)) else None
                is_chat_doc = cdoc is not None and cdoc.messages is not None
                docs_stream.append((ids, _doc_kl_mask(cdoc, txt, ids, tok, raw_burn_in=raw_burn_in), is_chat_doc))
                tot_tok += len(ids) + 1
                if need_tokens is not None and tot_tok >= need_tokens + seq_len:
                    break
            if need_tokens is not None and tot_tok >= need_tokens + seq_len:
                break
        rows, masks, _ = pack_stream_docs_guarded(
            docs_stream, seq_len, eos_id, tok, max_rows=cap, think_guard_fn=window_truncates_inside_think,
            conv_seam_width=conv_seam_width,
        )
        return rows, masks, [False] * len(rows), [(bucket_sd, None)] * len(rows), [seq_len] * len(rows)

    RowRec = tuple[list[int], list[bool], tuple[str | None, str | None], int]
    first_unbroken: list[RowRec] = []
    first_unbroken_by_sl: dict[str, list[RowRec]] = {k: [] for k in strat_keys} if strat_keys else {}
    deferred_think_overflow: list[RowRec] = []
    extra_doc_chunks: list[list[RowRec]] = []
    DocStreamItem = tuple[list[int], list[bool], bool]
    fb_docs_by_sl: dict[str, list[DocStreamItem]] = {k: [] for k in strat_keys} if strat_keys else {}
    fb_tok_by_sl: dict[str, int] = {k: 0 for k in strat_keys} if strat_keys else {}
    fallback_docs: list[DocStreamItem] = []
    fb_tok_tot = 0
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
    per_sl_tok_needs: dict[str, int] | None = (
        {k: ((c_k * int(seq_len)) + int(seq_len)) for k, c_k in per_sl_caps.items()}
        if per_sl_caps is not None
        else None
    )
    fb_tok_limit = (need_tokens + int(seq_len)) if need_tokens is not None else None

    for off in range(0, len(order), step):
        batch_indices = order[off : off + step]
        batch_texts = [texts[idx] for idx in batch_indices]
        for doc_idx, txt, ids in zip(batch_indices, batch_texts, _encode_batch(tok, batch_texts)):
            if not ids:
                continue
            n_tok = len(ids)
            if is_single_doc and n_tok < 2:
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
                item0: RowRec = (ids[w0 : w0 + seq_len], dmask[w0 : w0 + seq_len], meta, seq_len)
                if is_chat_doc and window_truncates_inside_think(item0[0], item0[1], tok):
                    # Demote chat docs whose seq_len window cuts off mid-<think> behind complete replies.
                    deferred_think_overflow.append(item0)
                    continue
                if strat_keys is not None and sub_langs is not None:
                    first_unbroken_by_sl[sl_key].append(item0)
                else:
                    first_unbroken.append(item0)
                chunks: list[RowRec] = [
                    (ids[co : co + seq_len], dmask[co : co + seq_len], meta, seq_len)
                    for co in range(w0 + seq_len, n_tok - seq_len + 1, seq_len)
                ]
                if chunks:
                    extra_doc_chunks.append(chunks)
                if strat_keys is None and cap is not None and len(first_unbroken) >= cap:
                    break
                if not is_single_doc and not no_stitch:
                    end_cov = w0 + seq_len * (1 + len(chunks))
                    rem_tok, rem_m = ids[end_cov:], dmask[end_cov:]
                    if rem_tok:
                        if strat_keys is not None:
                            if per_sl_tok_needs is None or fb_tok_by_sl[sl_key] < per_sl_tok_needs[sl_key]:
                                fb_docs_by_sl[sl_key].append((rem_tok, rem_m, is_chat_doc))
                                fb_tok_by_sl[sl_key] += len(rem_tok) + 1
                        elif fb_tok_limit is None or fb_tok_tot < fb_tok_limit:
                            fallback_docs.append((rem_tok, rem_m, is_chat_doc))
                            fb_tok_tot += len(rem_tok) + 1
            elif is_single_doc:
                pad_n = seq_len - n_tok
                item_short: RowRec = (ids + [pad_id] * pad_n, dmask + [False] * pad_n, meta, n_tok)
                if strat_keys is not None and sub_langs is not None:
                    first_unbroken_by_sl[sl_key].append(item_short)
                else:
                    first_unbroken.append(item_short)
                if strat_keys is None and cap is not None and len(first_unbroken) >= cap:
                    break
            elif not no_stitch:
                if strat_keys is not None:
                    if per_sl_tok_needs is None or fb_tok_by_sl[sl_key] < per_sl_tok_needs[sl_key]:
                        fb_docs_by_sl[sl_key].append((ids, dmask, is_chat_doc))
                        fb_tok_by_sl[sl_key] += n_tok + 1
                elif fb_tok_limit is None or fb_tok_tot < fb_tok_limit:
                    fallback_docs.append((ids, dmask, is_chat_doc))
                    fb_tok_tot += n_tok + 1
        if strat_keys is None:
            if cap is not None and len(first_unbroken) >= cap:
                break
        elif per_sl_caps is not None and all(
            len(first_unbroken_by_sl[k]) >= min(per_sl_caps[k], sl_pool_counts.get(k, 0)) for k in strat_keys
        ) and sum(len(first_unbroken_by_sl[k]) for k in strat_keys) >= cap:
            break

    if strat_keys is not None and not is_single_doc and not no_stitch:
        # Combine unbroken + stitched per sub_lang BEFORE cross-language interleaving so a
        # language whose docs happen to be >= seq_len cannot crowd out shorter-doc languages
        # (e.g. 2K Korean docs starving 800-token Japanese/Chinese docs in multilingual_chat).
        combined_by_sl: dict[str, list[tuple[list[int], list[bool], bool, tuple[str | None, str | None], int]]] = {}
        for k in strat_keys:
            unb_k = [(r, m, True, mt, rl) for r, m, mt, rl in first_unbroken_by_sl[k]]
            need_st_k = (
                max(0, per_sl_caps[k] - len(unb_k))
                if per_sl_caps is not None
                else None
            )
            st_k: list[tuple[list[int], list[bool], bool, tuple[str | None, str | None], int]] = []
            if need_st_k is None or need_st_k > 0:
                sl_rows, sl_masks, sl_left = pack_stream_docs_guarded(
                    fb_docs_by_sl[k], seq_len, eos_id, tok,
                    max_rows=need_st_k,
                    think_guard_fn=window_truncates_inside_think,
                    conv_seam_width=conv_seam_width,
                )
                sl_val = k if k else None
                st_k = [
                    (sl_rows[j], sl_masks[j], False, (bucket_sd, sl_val), seq_len)
                    for j in range(len(sl_rows))
                ]
                fallback_docs.extend(sl_left)
            combined_by_sl[k] = unb_k + st_k

        interleaved_sl = _proportional_interleave_groups(combined_by_sl, strat_keys, weights=sl_weights)
        kept_sl = interleaved_sl[:cap] if cap is not None else interleaved_sl
        rows = [x[0] for x in kept_sl]
        masks = [x[1] for x in kept_sl]
        unb_flags = [x[2] for x in kept_sl]
        metas = [x[3] for x in kept_sl]
        row_lens = [x[4] for x in kept_sl]

        if (cap is None or len(rows) < cap) and extra_doc_chunks:
            round_idx = 0
            while cap is None or len(rows) < cap:
                progressed = False
                for chunks in extra_doc_chunks:
                    if round_idx < len(chunks):
                        r_c, m_c, mt_c, rl_c = chunks[round_idx]
                        rows.append(r_c)
                        masks.append(m_c)
                        unb_flags.append(True)
                        metas.append(mt_c)
                        row_lens.append(rl_c)
                        progressed = True
                        if cap is not None and len(rows) >= cap:
                            break
                if not progressed:
                    break
                round_idx += 1
    else:
        if strat_keys is not None:
            first_unbroken = _proportional_interleave_groups(first_unbroken_by_sl, strat_keys, weights=sl_weights)

        unbroken_items = list(first_unbroken[:cap] if cap is not None else first_unbroken)
        if (cap is None or len(unbroken_items) < cap) and extra_doc_chunks:
            round_idx = 0
            while cap is None or len(unbroken_items) < cap:
                progressed = False
                for chunks in extra_doc_chunks:
                    if round_idx < len(chunks):
                        unbroken_items.append(chunks[round_idx])
                        progressed = True
                        if cap is not None and len(unbroken_items) >= cap:
                            break
                if not progressed:
                    break
                round_idx += 1

        if is_single_doc or no_stitch or (cap is not None and len(unbroken_items) >= cap):
            if (is_single_doc or no_stitch) and deferred_think_overflow and (cap is None or len(unbroken_items) < cap):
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

        rows = [r for r, _, _, _ in unbroken_items]
        masks = [m for _, m, _, _ in unbroken_items]
        unb_flags = [True] * len(unbroken_items)
        metas = [mt for _, _, mt, _ in unbroken_items]
        row_lens = [rl for _, _, _, rl in unbroken_items]

    if (cap is None or len(rows) < cap) and fallback_docs:
        need_fb = None if cap is None else (cap - len(rows))
        fb_rows, fb_masks, _ = pack_stream_docs_guarded(
            fallback_docs, seq_len, eos_id, tok, max_rows=need_fb, think_guard_fn=window_truncates_inside_think,
            conv_seam_width=conv_seam_width,
        )
        for r_fb, m_fb in zip(fb_rows, fb_masks):
            rows.append(r_fb)
            masks.append(m_fb)
            unb_flags.append(False)
            metas.append((bucket_sd, None))
            row_lens.append(seq_len)
    if deferred_think_overflow and (cap is None or len(rows) < cap):
        for r_ov, m_ov, mt_ov, rl_ov in deferred_think_overflow:
            rows.append(r_ov)
            masks.append(m_ov)
            unb_flags.append(True)
            metas.append(mt_ov)
            row_lens.append(rl_ov)
            if cap is not None and len(rows) >= cap:
                break
    return rows, masks, unb_flags, metas, row_lens


def _pack_category_rows_with_masks(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    pack_mode: str = "pack",
    sub_langs: list[str | None] | None = None,
    sub_domains: list[str | None] | None = None,
    chat_docs: list[StructuredDoc | None] | None = None,
    doc_ids: list[str] | None = None,
    conv_seam_width: int = 1,
    raw_burn_in: int = DEFAULT_RAW_BURN_IN,
) -> tuple[list[list[int]], list[list[bool]], list[bool], list[tuple[Any, ...]], list[int]]:
    """Pack documents of one category stratified across sub-domains and sub-langs with aligned ``kl_mask``."""
    n = len(texts)
    has_multi_sd = (
        sub_domains is not None
        and len(sub_domains) == n
        and len({s for s in sub_domains if isinstance(s, str) and s}) >= 2
    )
    if not has_multi_sd:
        single_sd = next((s for s in (sub_domains or ()) if isinstance(s, str) and s), None)
        return _pack_single_bucket(
            texts, tok, seq_len, eos_id, rng, max_rows=max_rows, batch_size=batch_size,
            prefer_unbroken=prefer_unbroken, no_stitch=no_stitch, pack_mode=pack_mode,
            sub_langs=sub_langs, sub_domains=sub_domains, chat_docs=chat_docs, doc_ids=doc_ids, bucket_sd=single_sd,
            conv_seam_width=conv_seam_width, raw_burn_in=raw_burn_in,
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
            eos_id,
            random.Random(sd_seeds[k]),
            max_rows=sd_cap,
            batch_size=batch_size,
            prefer_unbroken=prefer_unbroken,
            no_stitch=no_stitch,
            pack_mode=pack_mode,
            sub_langs=([sub_langs[i] for i in idxs] if sub_langs is not None else None),
            sub_domains=[sub_domains[i] for i in idxs],
            chat_docs=([chat_docs[i] for i in idxs] if chat_docs is not None else None),
            doc_ids=([doc_ids[i] for i in idxs] if doc_ids is not None else None),
            bucket_sd=(k if k else None),
            conv_seam_width=conv_seam_width,
            raw_burn_in=raw_burn_in,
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

    sd_items: dict[str, list[tuple[list[int], list[bool], bool, tuple[str | None, str | None], int]]] = {}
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


def _pack_category_rows_with_meta(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    sub_langs: list[str | None] | None = None,
    sub_domains: list[str | None] | None = None,
) -> tuple[list[list[int]], int, list[tuple[str | None, str | None]]]:
    """Pack documents of one category into ``seq_len`` token rows, stratified across sub-domains and sub-langs."""
    rows, _masks, unb_flags, metas, _row_lens = _pack_category_rows_with_masks(
        texts, tok, seq_len, eos_id, rng, max_rows=max_rows, batch_size=batch_size,
        prefer_unbroken=prefer_unbroken, no_stitch=no_stitch, sub_langs=sub_langs, sub_domains=sub_domains,
    )
    return rows, sum(1 for u in unb_flags if u), metas


def _pack_category_rows_with_stats(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    sub_langs: list[str | None] | None = None,
) -> tuple[list[list[int]], int]:
    """Deterministically tokenize (in batches) and pack documents of one category into fixed ``seq_len`` token rows.

    Returns ``(rows, n_unbroken)`` where the first ``n_unbroken`` entries are unbroken single-document windows
    (zero cross-document concatenation) and any remaining entries are EOS-separated stitched fallback rows.

    When ``no_stitch=True``, never concatenates unrelated documents across boundaries; only single documents
    with ``len(ids) >= seq_len`` contribute unbroken ``seq_len`` chunks.
    When ``prefer_unbroken=True`` (default, with ``no_stitch=False``), prefers unbroken single-document chunks
    first — taking the first window from each distinct long document before taking additional windows round-robin
    so a single giant document never crowds out smaller documents — and only falls back to EOS-separated stream
    stitching when fewer than ``max_rows`` unbroken rows exist.
    When ``sub_langs`` carries 2+ distinct language tags, interleaves both document order and first-window
    unbroken selection round-robin across ``sub_lang`` groups.
    """
    rows, n_unbroken, _ = _pack_category_rows_with_meta(
        texts,
        tok,
        seq_len,
        eos_id,
        rng,
        max_rows=max_rows,
        batch_size=batch_size,
        prefer_unbroken=prefer_unbroken,
        no_stitch=no_stitch,
        sub_langs=sub_langs,
    )
    return rows, n_unbroken


def _pack_category_rows(
    texts: list[str],
    tok: Any,
    seq_len: int,
    eos_id: int,
    rng: random.Random,
    *,
    max_rows: int | None = None,
    batch_size: int = 64,
    prefer_unbroken: bool = True,
    no_stitch: bool = False,
    sub_langs: list[str | None] | None = None,
) -> list[list[int]]:
    rows, _ = _pack_category_rows_with_stats(
        texts,
        tok,
        seq_len,
        eos_id,
        rng,
        max_rows=max_rows,
        batch_size=batch_size,
        prefer_unbroken=prefer_unbroken,
        no_stitch=no_stitch,
        sub_langs=sub_langs,
    )
    return rows


def _allocate_counts(avail: dict[str, int], target: int, weights: dict[str, float] | None) -> dict[str, int]:
    """Allocate ``target`` rows across categories respecting ``weights`` (or natural proportions when None)."""
    return _schema_allocate_counts(avail, target, weights, strict_missing=True, error_cls=IngestError)


def _load_tokenizer(model_dir: Path, *, trust_remote_code: bool = False) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise IngestError(f"transformers is required to tokenize plain calibration text: {e}") from e
    trc = bool(trust_remote_code) or os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
    compat_dir = Path(model_dir) / "tokenizer-compat"
    try:
        return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trc, local_files_only=True)
    except Exception as first_err:
        if compat_dir.is_dir():
            try:
                return AutoTokenizer.from_pretrained(str(compat_dir), trust_remote_code=False, local_files_only=True)
            except Exception:
                pass
        try:
            return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trc)
        except Exception:
            raise first_err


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
        ):
            rec = files_rec.get(fname)
            if not isinstance(rec, dict) or not rec.get(key):
                continue
            fp = calib_dir / fname
            if not fp.is_file():
                raise IngestError(f"prebuilt calibration dir {calib_dir} manifest declares {fname} but file is missing")
            t = torch.load(fp, map_location="cpu", weights_only=True)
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
) -> dict:
    """Ingest calibration text into ``out_dir/tokens.pt`` + ``out_dir/manifest.json`` (deterministic & resumable).

    If ``specs`` is already a single pre-built calibration directory (``tokens.pt`` + ``manifest.json``),
    validates its recorded token/mask SHA-256 digests and returns its path and manifest directly.

    ``pack_mode``:
      - ``"single-doc"`` (default): causal right-padded variable-length single-document rows (0 cross-EOS stitching,
        ``row_lengths`` persisted in ``manifest.json``, ``valid_mask.pt`` written, ``kl_mask[r, row_len:] == False``,
        and automatic active-token budget parity via ``target_tokens`` / ``max_rows``).
      - ``"pack"``: legacy fixed-length packed rows (unbroken-first, guarded EOS stitching fallback).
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
    if pack_mode_s not in ("pack", "single-doc"):
        raise IngestError(f"unsupported pack_mode {pack_mode!r} (expected 'pack' or 'single-doc')")
    is_single_doc = pack_mode_s == "single-doc"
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
    raw_eos = getattr(tok, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple)):
        raw_eos = raw_eos[0] if raw_eos else None
    if raw_eos is None:
        raw_eos = getattr(tok, "bos_token_id", None)
        if isinstance(raw_eos, (list, tuple)):
            raw_eos = raw_eos[0] if raw_eos else None
    eos_id = int(raw_eos) if raw_eos is not None else 0

    # B5: Fingerprint input files (streaming 16 MiB SHA-256) and check cache hit BEFORE reading/parsing/tokenizing!
    src_meta, plan_items = _fingerprint_sources(parsed)
    want_extra = max(0, int(extra_coverage_rows))
    pad_src = Path(default_coverage_path) if default_coverage_path is not None else DEFAULT_CALIB_PATH
    is_already_default = _is_same_local_file(plan_items, pad_src)
    pad_src_sha: str | None = None
    if want_extra > 0 and pad_coverage_from_default and not is_already_default and pad_src.is_file():
        pad_src_sha = _sha256_file(pad_src)

    # Signature for resumable cache hit (includes tokenizer identity so switching models never reuses wrong tokens)
    from fitq.text.schema import detect_conv_seam_width
    seam_w = detect_conv_seam_width(model_path, default=1)
    tok_identity = _tokenizer_identity(model_path, tok)
    sig_payload: dict[str, Any] = {
        "format": INGEST_FORMAT,
        "packing_v": 7,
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
    }
    if seam_w > 1 and not is_single_doc:
        sig_payload["conv_seam_width"] = int(seam_w)
    if is_single_doc:
        sig_payload["target_tokens"] = int(target_tokens) if target_tokens is not None else None
        sig_payload["max_rows"] = int(max_rows) if max_rows is not None else None
    if want_long_rows > 0:
        sig_payload["long_rows"] = want_long_rows
        sig_payload["long_seq_len"] = eff_long_seq_len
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
    if man_path.is_file() and tok_path.is_file() and mask_path.is_file() and (not is_single_doc or valid_mask_path.is_file()):
        try:
            prev = json.loads(man_path.read_text(encoding="utf-8"))
            long_ok = int(prev.get("long_rows") or 0) == 0 or (long_tok_path.is_file() and long_vm_path.is_file())
            prev_cats = prev.get("categories") or {}
            # Invalidate cache if canonical domain weights changed since pack was written (even when caller passed None!)
            weights_ok = True
            if weights is None and isinstance(prev_cats, dict) and prev_cats:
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
    ) if is_single_doc else int(rows)
    eff_target_extra_tokens = want_extra * int(seq_len)
    eff_max_extra_rows = (
        max(want_extra, want_extra * 4) if (is_single_doc and want_extra > 0) else want_extra
    )
    cap_pack_total = (eff_max_base_rows + eff_max_extra_rows) if is_single_doc else want_total
    # Stream raw text lazily with bounded per-source + aggregate caps so multi-GB JSONL/JSONL.GZ files never OOM host RAM
    max_chars_src = max(64 << 20, cap_pack_total * int(seq_len) * 16)
    max_total_chars = max(256 << 20, max_chars_src * 2)

    by_cat: dict[str, list[str]] = {}
    by_cat_docs: dict[str, list[StructuredDoc | None]] = {}
    by_cat_sub_domains: dict[str, list[str | None]] = {}
    by_cat_sub_langs: dict[str, list[str | None]] = {}
    by_cat_doc_ids: dict[str, list[str]] = {}
    calib_doc_hashes_set: set[str] = set()
    for d in _iter_plan_structured_documents(
        plan_items, max_chars_per_source=max_chars_src, max_total_chars=max_total_chars,
    ):
        dh = structured_doc_hash(d)
        if dh:
            calib_doc_hashes_set.add(dh)
        txt = _render_structured_doc(d, tok)
        if not txt.strip():
            continue
        row_dh = dh or hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest()[:16]
        by_cat.setdefault(d.category, []).append(txt)
        by_cat_docs.setdefault(d.category, []).append(d if d.messages is not None else None)
        by_cat_sub_domains.setdefault(d.category, []).append(d.sub_domain)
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
            eos_id,
            rng,
            max_rows=cap_c,
            prefer_unbroken=prefer_unbroken,
            no_stitch=no_stitch,
            pack_mode=pack_mode_s,
            sub_langs=by_cat_sub_langs[cat],
            sub_domains=by_cat_sub_domains[cat],
            chat_docs=by_cat_docs[cat],
            doc_ids=by_cat_doc_ids[cat],
            conv_seam_width=seam_w,
            raw_burn_in=eff_raw_burn_in,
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
        if is_single_doc:
            raise IngestError("pack_mode='single-doc' produced 0 documents with >= 2 tokens")
        if no_stitch:
            raise IngestError(
                f"no_stitch=True produced 0 single-document rows of length >= {seq_len} tokens; "
                "provide longer single documents, lower seq_len, or disable no_stitch"
            )
        raise IngestError(
            f"tokenized text produced 0 full rows of length {seq_len} tokens; provide more calibration text or lower seq_len"
        )

    eff_alloc_weights = weights
    if eff_alloc_weights is None and any_capped_unweighted:
        c_sum = float(sum(cat_chars[c] for c in avail))
        eff_alloc_weights = {c: float(cat_chars[c]) / max(1.0, c_sum) for c in avail}

    TaggedRow = tuple[str, list[int], list[bool], bool, str | None, str | None, int, str | None]
    selected_base: list[TaggedRow] = []
    selected_extra_user: list[TaggedRow] = []
    cat_counts: dict[str, int] = {}

    if is_single_doc:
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
    else:
        take = _allocate_counts(avail, want_total, eff_alloc_weights)
        base_quota = _allocate_counts(take, min(int(rows), sum(take.values())), weights)
        for cat in sorted(take):
            n_tot = take[cat]
            n_base = base_quota.get(cat, 0)
            cat_counts[cat] = n_tot
            selected_base.extend((cat, *row_t) for row_t in packed_by_cat[cat][:n_base])
            selected_extra_user.extend((cat, *row_t) for row_t in packed_by_cat[cat][n_base:n_tot])

    selected_extra_padded: list[TaggedRow] = []
    coverage_padded_rows = 0
    coverage_pad_source: str | None = None
    if is_single_doc and eff_target_base_tokens > 0:
        extra_tok_got = sum(x[6] for x in selected_extra_user)
        extra_tok_shortfall = max(0, eff_target_extra_tokens - extra_tok_got)
        extra_shortfall = (
            int(math.ceil(extra_tok_shortfall / float(seq_len)))
            if (extra_tok_shortfall > 0 and len(selected_extra_user) < eff_max_extra_rows)
            else 0
        )
    else:
        extra_tok_shortfall = 0
        extra_shortfall = max(0, want_extra - len(selected_extra_user))
    base_shortfall = max(0, int(rows) - len(selected_base))

    if want_extra > 0 and extra_shortfall > 0:
        if not pad_coverage_from_default:
            total_got = len(selected_base) + len(selected_extra_user)
            detail = (
                f"base={len(selected_base)}/{int(rows)}, extra_coverage={len(selected_extra_user)}/{want_extra}, "
                f"shortfall={extra_shortfall} extra coverage row(s)"
            )
            if base_shortfall > 0:
                detail += f" and {base_shortfall} base row(s)"
            raise IngestError(
                f"calibration text supplied {total_got}/{want_total} rows ({detail}), and --no-coverage-pad was set; "
                f"provide more calibration text (e.g. fitq self-calib --preset large), lower --coverage-rows, "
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
            existing_row_keys = {tuple(row[1]) for row in selected_base}
            existing_row_keys.update(tuple(row[1]) for row in selected_extra_user)

            pad_row_cap = (eff_max_extra_rows - len(selected_extra_user)) if is_single_doc else extra_shortfall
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
                    eos_id,
                    pad_rng,
                    max_rows=pad_row_cap,
                    prefer_unbroken=prefer_unbroken,
                    no_stitch=no_stitch,
                    pack_mode=pack_mode_s,
                    sub_langs=pad_by_cat_sl[p_cat],
                    sub_domains=pad_by_cat_sd[p_cat],
                    chat_docs=pad_by_cat_docs[p_cat],
                    conv_seam_width=seam_w,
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
                if is_single_doc and eff_target_base_tokens > 0:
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
    selected_extra = selected_extra_user + selected_extra_padded
    all_tagged = selected_base + selected_extra
    all_rows = [r for _, r, _, _, _, _, _, _ in all_tagged]
    all_masks = [m for _, _, m, _, _, _, _, _ in all_tagged]
    row_categories = [c for c, _, _, _, _, _, _, _ in all_tagged]
    row_is_unbroken = [bool(u) for _, _, _, u, _, _, _, _ in all_tagged]
    row_sub_domains = [sd for _, _, _, _, sd, _, _, _ in all_tagged]
    row_sub_langs = [sl for _, _, _, _, _, sl, _, _ in all_tagged]
    row_lengths = [int(rl) for _, _, _, _, _, _, rl, _ in all_tagged]
    row_doc_ids = [
        (did if did else hashlib.sha256(bytes(str(r[: min(len(r), 256)]).encode("ascii"))).hexdigest()[:16])
        for _, r, _, _, _, _, _, did in all_tagged
    ]
    base_unbroken_rows = sum(1 for _, _, _, u, _, _, _, _ in selected_base if u)
    base_stitched_rows = len(selected_base) - base_unbroken_rows
    total_unbroken_rows = sum(1 for u in row_is_unbroken if u)
    total_stitched_rows = len(row_is_unbroken) - total_unbroken_rows
    import torch
    tensor = torch.tensor(all_rows, dtype=torch.int64).contiguous()
    mask_tensor = torch.tensor(all_masks, dtype=torch.bool).contiguous()
    valid_mask_tensor: Any = None
    valid_mask_sha: str | None = None
    if is_single_doc:
        rl_t = torch.tensor(row_lengths, dtype=torch.int64).unsqueeze(1)
        valid_mask_tensor = (torch.arange(int(seq_len), dtype=torch.int64).unsqueeze(0) < rl_t).contiguous()
        mask_tensor = (mask_tensor & valid_mask_tensor).contiguous()
        valid_mask_sha = hashlib.sha256(valid_mask_tensor.numpy().tobytes()).hexdigest()
    ids_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    mask_sha = hashlib.sha256(mask_tensor.numpy().tobytes()).hexdigest()
    kl_scored_tok = int(mask_tensor.sum().item())
    kl_total_tok = int(sum(row_lengths)) if is_single_doc else int(mask_tensor.numel())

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
                eos_id,
                hin_rng,
                max_rows=int(extra_hin_rows),
                prefer_unbroken=True,
                no_stitch=True,
                pack_mode="single-doc",
                sub_langs=hin_by_cat_sl[h_cat],
                sub_domains=hin_by_cat_sd[h_cat],
                chat_docs=hin_by_cat_docs[h_cat],
                conv_seam_width=seam_w,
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
    if valid_mask_tensor is not None:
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
    }
    if valid_mask_tensor is not None and valid_mask_sha is not None:
        files_rec["valid_mask.pt"] = {
            "rows": int(valid_mask_tensor.shape[0]),
            "seq_len": int(seq_len),
            "mask_sha256": valid_mask_sha,
        }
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
        "kl_total_tokens": kl_total_tok,
        "kl_scored_fraction": round(float(kl_scored_tok) / float(max(1, kl_total_tok)), 6),
        "raw_burn_in": eff_raw_burn_in,
        "files": files_rec,
    }
    if is_single_doc:
        dom_lens: dict[str, list[int]] = {}
        for c_i, rl_i in zip(row_categories, row_lengths):
            dom_lens.setdefault(c_i, []).append(rl_i)
        manifest["pad_token_id"] = int(resolve_pad_token_id(tok))
        manifest["row_lengths"] = row_lengths
        manifest["active_tokens"] = int(sum(row_lengths))
        manifest["base_active_tokens"] = int(sum(row_lengths[: len(selected_base)]))
        manifest["mean_row_len"] = round(float(sum(row_lengths)) / float(max(1, len(row_lengths))), 2)
        manifest["mean_row_len_by_domain"] = {
            c: round(float(sum(v)) / float(len(v)), 2) for c, v in sorted(dom_lens.items())
        }
        manifest["active_tokens_by_domain"] = {c: int(sum(v)) for c, v in sorted(dom_lens.items())}
    if any(sd is not None for sd in row_sub_domains):
        sd_counts: dict[str, int] = {}
        for sd in row_sub_domains:
            if sd is not None:
                sd_counts[sd] = sd_counts.get(sd, 0) + 1
        manifest["sub_domains"] = dict(sorted(sd_counts.items()))
        manifest["row_sub_domains"] = row_sub_domains
    if any(sl is not None for sl in row_sub_langs):
        manifest["row_sub_langs"] = row_sub_langs
    # Persist true root document IDs per emitted row (shared across multi-window chunks of the same doc)
    manifest["row_doc_ids"] = row_doc_ids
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
    locate_fallback_assistant_span as _locate_fallback_assistant_span,
    resolve_pad_token_id,
    tool_call_anchor as _tool_call_anchor,
)


def find_assistant_token_spans(
    msgs: list[dict[str, Any]],
    tok: Any,
    full_str: str,
    full_ids: list[int],
    *,
    enable_thinking: bool | None = None,
    tools: list[dict[str, Any]] | None = None,
    min_turn_index: int = 0,
) -> list[tuple[int, int]]:
    """Locate ``[tok_start, tok_end)`` token spans of assistant turns inside ``full_ids``."""
    orig_n = len(msgs)
    norm_msgs = _merge_leading_system_messages(msgs)
    eff_min_turn = max(0, int(min_turn_index) - (orig_n - len(norm_msgs)))
    want_thinking = _has_reasoning_trace(norm_msgs) if enable_thinking is None else bool(enable_thinking)
    char_spans: list[tuple[int, int]] = []
    n_full = len(full_str)
    cursor = 0

    for i, msg in enumerate(norm_msgs):
        role = str(msg.get("role", "")).strip().lower()
        if role != "assistant" or i < eff_min_turn:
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
                    tok, norm_msgs[:i], add_generation_prompt=True, enable_thinking=want_thinking, tools=tools
                )
                if i > 0
                else None
            )
            if gen_str is not None and after_str.startswith(gen_str) and len(gen_str) < c_end:
                c_start = len(gen_str)
            else:
                if has_tc and not content_s and not rc_s:
                    tc_open = after_str.find("<tool_call>", len(before_str))
                    if tc_open >= len(before_str):
                        c_start = tc_open
                    elif gen_str is not None:
                        lcp = _common_prefix_len(gen_str, after_str)
                        if len(before_str) < lcp < c_end:
                            c_start = lcp
                if c_start is None:
                    idx = after_str.find(anchor, len(before_str)) if anchor else -1
                    if idx < 0 and anchor_s and anchor_s != anchor:
                        idx = after_str.find(anchor_s, len(before_str))
                    if idx < 0 and content_s and content_s != anchor_s:
                        idx = after_str.find(content_s, len(before_str))
                    if idx >= len(before_str):
                        c_start = idx
                    elif gen_str is not None:
                        lcp = _common_prefix_len(gen_str, after_str)
                        if len(before_str) < lcp < c_end:
                            c_start = lcp
                if c_start is None:
                    c_start = len(before_str)
        else:
            c_start, c_end = _locate_fallback_assistant_span(
                full_str,
                norm_msgs,
                i,
                cursor,
                rc=rc,
                rc_s=rc_s,
                content=content,
                content_s=content_s,
                has_tc=has_tc,
                tc_anchor=tc_anchor,
            )

        if c_start is not None and c_end is not None and c_end > c_start:
            char_spans.append((c_start, c_end))
            cursor = max(cursor, c_end)

    tok_spans: list[tuple[int, int]] = []
    n_ids = len(full_ids)
    for c_start, c_end in char_spans:
        p_start = _encode_tokens(tok, full_str[:c_start]) if c_start > 0 else []
        t_start = _common_prefix_len(full_ids, p_start)
        if c_end >= n_full:
            t_end = n_ids
        else:
            p_end = _encode_tokens(tok, full_str[:c_end])
            t_end = _common_prefix_len(full_ids, p_end)
            if t_end <= t_start:
                t_end = min(n_ids, len(p_end))
        if t_end > t_start:
            tok_spans.append((t_start, t_end))
    return tok_spans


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
    p.add_argument("--pack-mode", choices=("pack", "single-doc"), default="single-doc",
                   help="Row packing mode: 'single-doc' (default right-padded variable-length, 0 stitching) or 'pack' (legacy fixed-length)")
    p.add_argument("--target-tokens", type=int, default=None,
                   help="Target base active tokens in single-doc mode (default: rows*seq_len; 0 disables auto-scaling)")
    p.add_argument("--max-rows", type=int, default=None,
                   help="Maximum base rows cap when auto-scaling in single-doc mode (default: 4*rows)")
    p.add_argument("--domain-weights", default=None, help="Optional category=weight pairs (e.g. code=0.6,chat=0.4)")
    p.add_argument("--seed", type=int, default=0, help="Deterministic packing seed (default: 0)")
    p.add_argument("--no-stitch", action="store_true", help="Refuse to stitch short documents across EOS boundaries")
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
