# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Lazy streaming readers for calibration and evaluation text corpora (``.jsonl``, ``.jsonl.gz``, ``.txt``, HF)."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Any, Iterator

from fitq.text.chat import (
    _extract_record_chat_or_text,
    _extract_record_tools,
    _message_char_len,
)
from fitq.text.schema import extract_record_tags


@dataclass(frozen=True)
class StructuredDoc:
    """Single document loaded for calibration or evaluation with optional chat turns, tools, and domain tags."""

    category: str
    messages: list[dict[str, Any]] | None
    text: str
    tools: list[dict[str, Any]] | None = None
    sub_domain: str | None = None
    sub_lang: str | None = None
    reasoning_effort: str | None = None
    preserve_thinking: bool | None = None
    enable_thinking: bool | None = None
    unscored_prefix_turns: int = 0
    session_id: str | None = None
    project: str | None = None


def open_text_auto(path: Path, *, errors: str | None = None):
    """Open plain UTF-8 or gzip-compressed text files transparently."""
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors=errors or "strict")
    return open(path, "r", encoding="utf-8", errors=errors or "strict")


def extract_thinking_controls(obj: dict) -> tuple[str | None, bool | None, bool | None]:
    raw_re = obj.get("reasoning_effort")
    re_val = str(raw_re).strip() if isinstance(raw_re, str) and raw_re.strip() else None
    raw_pt = obj.get("preserve_thinking")
    pt_val = bool(raw_pt) if isinstance(raw_pt, bool) else None
    raw_et = obj.get("enable_thinking")
    et_val = bool(raw_et) if isinstance(raw_et, bool) else None
    if et_val is None and re_val is not None:
        et_val = re_val.lower() not in ("off", "none", "disabled", "no_think")
    return re_val, pt_val, et_val


def _record_to_structured_doc(
    obj: dict[str, Any],
    default_cat: str,
    *,
    explicit_cat: bool = False,
) -> tuple[StructuredDoc | None, int]:
    if explicit_cat:
        cat = default_cat
    else:
        cat = str(obj.get("category") or obj.get("kind") or default_cat).strip() or default_cat
    sub_dom, sub_lang = extract_record_tags(obj)
    raw_sid = obj.get("session_id")
    sid_val = str(raw_sid).strip() if isinstance(raw_sid, str) and raw_sid.strip() else None
    raw_proj = obj.get("project")
    proj_val = str(raw_proj).strip() if isinstance(raw_proj, str) and raw_proj.strip() else None
    msgs, plain = _extract_record_chat_or_text(obj)
    if msgs is not None:
        tools = _extract_record_tools(obj)
        re_val, pt_val, et_val = extract_thinking_controls(obj)
        raw_up = obj.get("unscored_prefix_turns")
        up_val = max(0, int(raw_up)) if isinstance(raw_up, int) and not isinstance(raw_up, bool) else 0
        doc = StructuredDoc(
            cat, msgs, "", tools, sub_dom, sub_lang, re_val, pt_val, et_val, up_val,
            session_id=sid_val, project=proj_val,
        )
        return doc, sum(_message_char_len(m) for m in msgs)
    if plain.strip():
        return StructuredDoc(cat, None, plain, None, sub_dom, sub_lang, session_id=sid_val, project=proj_val), len(plain)
    return None, 0


def iter_jsonl_structured(
    path: Path,
    default_cat: str,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> Iterator[StructuredDoc]:
    """Stream a ``.jsonl`` or ``.jsonl.gz`` file lazily one ``StructuredDoc`` at a time without slurping into RAM."""
    seen_chars = 0
    with open_text_auto(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise error_cls(f"{path}:{lineno}: invalid JSON ({e})") from None
            if not isinstance(obj, dict):
                raise error_cls(f"{path}:{lineno}: expected JSON object")
            doc, n_chars = _record_to_structured_doc(obj, default_cat, explicit_cat=explicit_cat)
            if doc is not None:
                yield doc
                seen_chars += n_chars
            if max_chars is not None and seen_chars >= max_chars:
                break


def iter_txt_file(
    path: Path,
    default_cat: str,
    *,
    max_chars: int | None = None,
) -> Iterator[tuple[str, str]]:
    """Read a bounded prefix of a plain or gzipped ``.txt`` file preserving continuous documents intact."""
    if max_chars is not None and (path.name.lower().endswith(".gz") or path.stat().st_size > max_chars):
        with open_text_auto(path, errors="replace") as f:
            raw = f.read(max_chars)
    else:
        with open_text_auto(path) as f:
            raw = f.read()
    if not raw.strip():
        return
    for sep in ("\f", "<|endoftext|>"):
        if sep in raw:
            chunks = [c.strip() for c in raw.split(sep) if c.strip()]
            if chunks:
                for c in chunks:
                    yield (default_cat, c)
                return
    yield (default_cat, raw.strip())


def iter_hf_structured(
    spec: str,
    default_cat: str,
    max_docs: int = 8192,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> Iterator[StructuredDoc]:
    """Stream a HuggingFace dataset lazily (``streaming=True``) one ``StructuredDoc`` at a time."""
    ds_name = spec[3:] if spec.startswith("hf:") else spec
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as e:
        raise error_cls(
            f"HuggingFace dataset {ds_name!r} requires the 'datasets' package (pip install datasets)"
        ) from e
    parts = ds_name.split(":", 2)
    name = parts[0]
    subset = (parts[1] or None) if len(parts) >= 2 else None
    split = (parts[2] or "train") if len(parts) == 3 else "train"
    try:
        ds = load_dataset(name, subset, split=split, streaming=True)
    except Exception as e:
        raise error_cls(f"failed to load HuggingFace dataset {ds_name!r}: {e}") from None
    yielded = 0
    seen_chars = 0
    for idx, row in enumerate(ds):
        if idx >= max_docs:
            break
        if isinstance(row, dict):
            doc, n_chars = _record_to_structured_doc(row, default_cat, explicit_cat=explicit_cat)
            if doc is not None:
                yield doc
                yielded += 1
                seen_chars += n_chars
            if max_chars is not None and seen_chars >= max_chars:
                break
    if yielded == 0:
        raise error_cls(
            f"HuggingFace dataset {ds_name!r} yielded 0 non-empty text records "
            "(supported columns: text, content, code, messages, conversations, "
            "prompt+completion/response/code, instruction+output, question+answer, problem+solution)"
        )


def iter_plan_structured_documents(
    plan_items: list[tuple[str, str, Path | str, bool]],
    *,
    max_chars_per_source: int | None = None,
    max_total_chars: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> Iterator[StructuredDoc]:
    """Lazily stream ``StructuredDoc`` records across all plan items with optional per-source and aggregate char caps."""
    eff_per_src = max_chars_per_source
    if max_total_chars is not None and len(plan_items) > 1:
        share_cap = max(4 << 20, int(max_total_chars) // len(plan_items))
        eff_per_src = share_cap if eff_per_src is None else min(eff_per_src, share_cap)
    for kind, cat, target, explicit in plan_items:
        if kind == "jsonl":
            yield from iter_jsonl_structured(
                Path(target), cat, explicit_cat=explicit, max_chars=eff_per_src, error_cls=error_cls,
            )
        elif kind == "txt":
            for c, txt in iter_txt_file(Path(target), cat, max_chars=eff_per_src):
                yield StructuredDoc(c, None, txt)
        elif kind == "hf_dataset":
            yield from iter_hf_structured(
                str(target), cat, explicit_cat=explicit, max_chars=eff_per_src, error_cls=error_cls,
            )
        elif kind == "native_session":
            from fitq.text.sessions import iter_native_session_structured_docs

            yield from iter_native_session_structured_docs(
                Path(target), cat, explicit_cat=explicit, max_chars=eff_per_src,
            )
