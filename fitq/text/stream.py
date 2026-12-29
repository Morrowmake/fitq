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
from fitq.text.hf_calib import parse_hf_dataset_spec
from fitq.text.schema import extract_record_tags

VALID_CALIB_STREAMS: tuple[str, ...] = ("base", "long", "reserve")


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
    record_id: str | None = None
    root_key: str | None = None
    source_id: str | None = None
    license: str | None = None
    source: str | None = None
    stream: str | None = None
    ordinal: int | None = None
    window_start: int | None = None
    window_tokens: int | None = None
    cut_burn_in: int | None = None


def open_text_auto(path: Path, *, errors: str | None = None):
    """Open plain UTF-8 or gzip-compressed text files transparently."""
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors=errors or "strict")
    return open(path, "r", encoding="utf-8", errors=errors or "strict")


def extract_thinking_controls(obj: dict) -> tuple[str | None, bool | None, bool | None]:
    raw_re = obj.get("reasoning_effort")
    re_val = str(raw_re).strip() if isinstance(raw_re, str) and raw_re.strip() else None
    raw_pt = obj.get("preserve_thinking")
    if raw_pt is None:
        raw_pt = obj.get("preserved_thinking")
    pt_val = bool(raw_pt) if isinstance(raw_pt, bool) else None
    raw_et = obj.get("enable_thinking")
    et_val = bool(raw_et) if isinstance(raw_et, bool) else None
    if et_val is None and re_val is not None:
        et_val = re_val.lower() not in ("off", "none", "disabled", "no_think")
    return re_val, pt_val, et_val


def _opt_str(val: Any) -> str | None:
    if isinstance(val, str):
        s = val.strip()
        if s:
            return s
    return None


def _parse_stream_window_meta(
    obj: dict[str, Any],
    *,
    error_cls: type[Exception] = ValueError,
) -> tuple[str | None, int | None, int | None, int | None, int | None]:
    raw_stream = obj.get("stream")
    stream_val: str | None = None
    if raw_stream is not None:
        if not isinstance(raw_stream, str) or raw_stream.strip() not in VALID_CALIB_STREAMS:
            raise error_cls(
                f"invalid calibration stream {raw_stream!r}; expected one of {VALID_CALIB_STREAMS}"
            )
        stream_val = raw_stream.strip()

    raw_ord = obj.get("ordinal")
    ord_val: int | None = None
    if raw_ord is not None:
        if isinstance(raw_ord, bool) or not isinstance(raw_ord, int) or raw_ord < 0:
            raise error_cls(f"invalid calibration ordinal {raw_ord!r}; expected non-negative int")
        ord_val = int(raw_ord)

    win_start: int | None = None
    win_tokens: int | None = None
    cut_burn_in: int | None = None
    raw_win = obj.get("window")
    if raw_win is not None:
        if not isinstance(raw_win, dict):
            raise error_cls(f"invalid calibration window {raw_win!r}; expected JSON object with start/tokens")
        rs = raw_win.get("start")
        rt = raw_win.get("tokens")
        if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0:
            raise error_cls(f"invalid window.start {rs!r}; expected non-negative int")
        if isinstance(rt, bool) or not isinstance(rt, int) or rt < 1:
            raise error_cls(f"invalid window.tokens {rt!r}; expected positive int")
        win_start = int(rs)
        win_tokens = int(rt)
        raw_wb = raw_win.get("cut_burn_in", raw_win.get("burn_in"))
        if raw_wb is not None:
            if isinstance(raw_wb, bool) or not isinstance(raw_wb, int) or raw_wb < 0:
                raise error_cls(f"invalid window cut_burn_in {raw_wb!r}; expected non-negative int")
            cut_burn_in = int(raw_wb)

    if cut_burn_in is None and obj.get("cut_burn_in") is not None:
        raw_cb = obj.get("cut_burn_in")
        if isinstance(raw_cb, bool) or not isinstance(raw_cb, int) or raw_cb < 0:
            raise error_cls(f"invalid cut_burn_in {raw_cb!r}; expected non-negative int")
        cut_burn_in = int(raw_cb)

    return stream_val, ord_val, win_start, win_tokens, cut_burn_in


def _record_to_structured_doc(
    obj: dict[str, Any],
    default_cat: str,
    *,
    explicit_cat: bool = False,
    error_cls: type[Exception] = ValueError,
) -> tuple[StructuredDoc | None, int]:
    if explicit_cat:
        cat = default_cat
    else:
        cat = str(obj.get("category") or obj.get("domain") or obj.get("kind") or default_cat).strip() or default_cat
    sub_dom, sub_lang = extract_record_tags(obj)
    sid_val = _opt_str(obj.get("session_id"))
    proj_val = _opt_str(obj.get("project"))
    rec_id = _opt_str(obj.get("id"))
    root_key = _opt_str(obj.get("root_key"))
    source_id = _opt_str(obj.get("source_id"))
    lic_val = _opt_str(obj.get("license"))
    src_val = _opt_str(obj.get("source"))
    stream_val, ord_val, win_start, win_tokens, cut_burn = _parse_stream_window_meta(obj, error_cls=error_cls)
    common_meta: dict[str, Any] = {
        "session_id": sid_val,
        "project": proj_val,
        "record_id": rec_id,
        "root_key": root_key,
        "source_id": source_id,
        "license": lic_val,
        "source": src_val,
        "stream": stream_val,
        "ordinal": ord_val,
        "window_start": win_start,
        "window_tokens": win_tokens,
        "cut_burn_in": cut_burn,
    }
    msgs, plain = _extract_record_chat_or_text(obj)
    if msgs is not None:
        tools = _extract_record_tools(obj)
        re_val, pt_val, et_val = extract_thinking_controls(obj)
        raw_up = obj.get("unscored_prefix_turns")
        up_val = max(0, int(raw_up)) if isinstance(raw_up, int) and not isinstance(raw_up, bool) else 0
        doc = StructuredDoc(
            cat, msgs, "", tools, sub_dom, sub_lang, re_val, pt_val, et_val, up_val,
            **common_meta,
        )
        return doc, sum(_message_char_len(m) for m in msgs)
    if plain.strip():
        return StructuredDoc(cat, None, plain, None, sub_dom, sub_lang, **common_meta), len(plain)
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
            doc, n_chars = _record_to_structured_doc(obj, default_cat, explicit_cat=explicit_cat, error_cls=error_cls)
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
    parsed = parse_hf_dataset_spec(spec, error_cls=error_cls)
    if parsed is not None:
        name = parsed.repo_id
        subset = parsed.subset
        split = parsed.split or "train"
        revision = parsed.revision
    else:
        parts = ds_name.split(":", 2)
        name = parts[0]
        subset = (parts[1] or None) if len(parts) >= 2 else None
        split = (parts[2] or "train") if len(parts) == 3 else "train"
        revision = None
    try:
        load_kw: dict[str, Any] = {"split": split, "streaming": True}
        if revision is not None:
            load_kw["revision"] = revision
        ds = load_dataset(name, subset, **load_kw)
    except Exception as e:
        raise error_cls(f"failed to load HuggingFace dataset {ds_name!r}: {e}") from None
    yielded = 0
    seen_chars = 0
    for idx, row in enumerate(ds):
        if idx >= max_docs:
            break
        if isinstance(row, dict):
            doc, n_chars = _record_to_structured_doc(row, default_cat, explicit_cat=explicit_cat, error_cls=error_cls)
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
