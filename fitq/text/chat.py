# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Stateless chat-record normalization, tool-call parsing, and schema extraction helpers for ``fitq.text.ingest``."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import sys
from typing import Any
import warnings

_SHAREGPT_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "bot": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


def _has_reasoning_trace(msgs: list[dict[str, Any]], *, st: Any = None) -> bool:
    """Return True when any assistant turn carries an explicit reasoning trace (``reasoning_content`` or think tags)."""
    from fitq.text.schema import reasoning_tag_pairs

    tags = reasoning_tag_pairs(st)
    for m in msgs:
        if str(m.get("role", "")).strip().lower() != "assistant":
            continue
        for rk in ("reasoning_content", "thinking", "reasoning"):
            rc = m.get(rk)
            if isinstance(rc, str) and rc.strip():
                return True
        content = str(m.get("content", ""))
        if any((s in content or e in content) for s, e in tags):
            return True
    return False


def _normalize_tool_calls(tc: list[Any]) -> list[Any]:
    """Parse JSON-string ``function.arguments`` into dicts when valid JSON objects so strict HF Jinja templates render cleanly."""
    out: list[Any] = []
    for item in tc:
        if not isinstance(item, dict):
            out.append(item)
            continue
        item_c = dict(item)
        fn = item_c.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
            raw_args = fn["arguments"].strip()
            if raw_args.startswith("{"):
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        fn_c = dict(fn)
                        fn_c["arguments"] = parsed
                        item_c["function"] = fn_c
                except json.JSONDecodeError:
                    pass
        out.append(item_c)
    return out


def _merge_leading_system_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse consecutive leading ``system`` messages into one so templates never emit duplicate system blocks."""
    if len(msgs) <= 1 or str(msgs[0].get("role", "")).strip().lower() != "system":
        return msgs
    i = 0
    sys_parts: list[str] = []
    while i < len(msgs) and str(msgs[i].get("role", "")).strip().lower() == "system":
        part = str(msgs[i].get("content", "")).strip()
        if part:
            sys_parts.append(part)
        i += 1
    if i <= 1:
        return msgs
    merged: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(sys_parts)}] if sys_parts else []
    merged.extend(msgs[i:])
    return merged


def _extract_record_tools(obj: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Extract optional non-empty OpenAI/HF tool definitions from a record's ``tools`` field.

    Accepts a list of tool definition dicts or a JSON-encoded string representing such a list.
    Returns ``None`` when absent, empty, or not a valid list of tool dicts.
    """
    raw = obj.get("tools")
    if isinstance(raw, str):
        s = raw.strip()
        if not s.startswith("["):
            return None
        try:
            raw = json.loads(s)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list) or not raw:
        return None
    tools = [t for t in raw if isinstance(t, dict) and t]
    return tools if tools else None


def _extract_message_content(raw: Any) -> str:
    """Extract plain text from a message content field (string or OpenAI/VLM list of content blocks)."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def _extract_reasoning_text(m: dict[str, Any]) -> str | None:
    """Extract non-empty reasoning text from OpenAI/HF chat turn keys (reasoning_content / thinking / reasoning)."""
    for key in ("reasoning_content", "thinking", "reasoning"):
        val = m.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _message_char_len(m: dict[str, Any]) -> int:
    n = len(str(m.get("content", "")))
    rc = m.get("reasoning_content")
    if isinstance(rc, str):
        n += len(rc)
    tc = m.get("tool_calls") or m.get("function_call")
    if tc:
        try:
            n += len(json.dumps(tc, ensure_ascii=False))
        except Exception:
            n += 32
    return n


def _extract_record_chat_or_text(obj: dict) -> tuple[list[dict[str, Any]] | None, str]:
    """Extract normalized ``(chat_messages, plain_text)`` from a JSONL / Hugging Face record.

    Structured chat schemas (``messages``, ``conversations``) are checked BEFORE generic ``text``/``content``
    so user/HF chat datasets that also carry a summary ``text`` field still receive proper chat-template
    formatting and assistant-turn evaluation masking.
    Returns ``(msgs, "")`` for structured chat/turn schemas (``messages``, ``conversations``,
    ``prompt``+``response``/``code``, ``instruction``+``output``, ``question``+``answer``,
    ``problem``+``solution``), ``(None, text)`` for plain-text schemas (``text``, ``content``,
    ``prompt``+``completion``, ``code``), or ``(None, "")`` when empty/unrecognized.
    """
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        norm: list[dict[str, Any]] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            content_s = _extract_message_content(m.get("content"))
            rc_s = _extract_reasoning_text(m)
            tc = m.get("tool_calls")
            has_tc = isinstance(tc, list) and len(tc) > 0
            fc = m.get("function_call")
            has_fc = isinstance(fc, dict) and len(fc) > 0
            if content_s.strip() or rc_s is not None or has_tc or has_fc:
                entry: dict[str, Any] = {
                    "role": str(m.get("role") or "user").strip() or "user",
                    "content": content_s,
                }
                if rc_s is not None:
                    entry["reasoning_content"] = rc_s
                if has_tc:
                    entry["tool_calls"] = _normalize_tool_calls(tc)
                if has_fc:
                    entry["function_call"] = fc
                for meta_k in ("name", "tool_call_id"):
                    mv = m.get(meta_k)
                    if isinstance(mv, str) and mv.strip():
                        entry[meta_k] = mv.strip()
                norm.append(entry)
        if norm:
            return norm, ""

    convs = obj.get("conversations")
    if isinstance(convs, list) and convs:
        norm = []
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            raw_role = str(turn.get("from") or turn.get("role") or "user").strip().lower()
            role = _SHAREGPT_ROLE_MAP.get(raw_role, raw_role or "user")
            raw_val = turn.get("value") if turn.get("value") is not None else turn.get("content")
            val_s = _extract_message_content(raw_val).strip()
            rc_s = _extract_reasoning_text(turn)
            tc = turn.get("tool_calls")
            has_tc = isinstance(tc, list) and len(tc) > 0
            fc = turn.get("function_call")
            has_fc = isinstance(fc, dict) and len(fc) > 0
            if val_s or rc_s is not None or has_tc or has_fc:
                entry = {"role": role, "content": val_s}
                if rc_s is not None:
                    entry["reasoning_content"] = rc_s
                if has_tc:
                    entry["tool_calls"] = _normalize_tool_calls(tc)
                if has_fc:
                    entry["function_call"] = fc
                for meta_k in ("name", "tool_call_id"):
                    mv = turn.get(meta_k)
                    if isinstance(mv, str) and mv.strip():
                        entry[meta_k] = mv.strip()
                norm.append(entry)
        if norm:
            return norm, ""

    if isinstance(obj.get("text"), str) and obj["text"].strip():
        return None, obj["text"]
    if isinstance(obj.get("content"), str) and obj["content"].strip():
        return None, obj["content"]
    if isinstance(obj.get("prompt"), str) and isinstance(obj.get("completion"), str):
        combined = obj["prompt"] + obj["completion"]
        if combined.strip():
            return None, combined
    if isinstance(obj.get("prompt"), str) and isinstance(obj.get("response"), str):
        if obj["prompt"].strip() and obj["response"].strip():
            return [
                {"role": "user", "content": obj["prompt"].strip()},
                {"role": "assistant", "content": obj["response"].strip()},
            ], ""

    if isinstance(obj.get("instruction"), str) and isinstance(obj.get("output"), str):
        instr = obj["instruction"].strip()
        out = obj["output"].strip()
        if instr and out:
            inp = obj.get("input")
            user_text = f"{instr}\n\n{inp.strip()}" if isinstance(inp, str) and inp.strip() else instr
            return [{"role": "user", "content": user_text}, {"role": "assistant", "content": out}], ""

    for q_key, a_key in (("question", "answer"), ("problem", "solution"), ("prompt", "code")):
        if isinstance(obj.get(q_key), str) and isinstance(obj.get(a_key), str):
            q_val = obj[q_key].strip()
            a_val = obj[a_key].strip()
            if q_val and a_val:
                return [{"role": "user", "content": q_val}, {"role": "assistant", "content": a_val}], ""

    if isinstance(obj.get("code"), str) and obj["code"].strip():
        return None, obj["code"]
    return None, ""


_EFFORT_OFF_ALIASES = frozenset({"off", "none", "disabled", "no_think"})
_EFFORT_OFF_CANDIDATES = ("no_think", "none", "off", "disabled", "minimal", "low")
_EFFORT_POSITIVE_PREFS: dict[str, tuple[str, ...]] = {
    "max": ("max", "xhigh", "high", "medium", "low", "minimal", "on", "auto"),
    "xhigh": ("xhigh", "high", "max", "medium", "low", "minimal", "on", "auto"),
    "high": ("high", "xhigh", "max", "medium", "low", "minimal", "on", "auto"),
    "medium": ("medium", "high", "low", "xhigh", "max", "minimal", "on", "auto"),
    "low": ("low", "minimal", "medium", "high", "xhigh", "max", "on", "auto"),
    "minimal": ("minimal", "low", "medium", "high", "xhigh", "max", "on", "auto"),
    "on": ("max", "xhigh", "high", "medium", "on", "auto", "low", "minimal"),
    "auto": ("auto", "high", "medium", "xhigh", "max", "on", "low", "minimal"),
}
_EFFORT_HIGH_ALIASES = frozenset(_EFFORT_POSITIVE_PREFS)
_EFFORT_KWARG_NAMES = ("reasoning_effort", "reasoning_strength", "thinking_effort")
_JINJA_COMMENT_RE = re.compile(r"\{#.*?#\}", flags=re.DOTALL)
_TEMPLATE_REASONING_FIELD_RE = re.compile(
    r"\breasoning_content\b|\.(?:reasoning|thinking)\b|\[\s*['\"](?:reasoning|thinking)['\"]\s*\]"
)
_WARNED_EFFORT_ONLY_NO_OFF: set[tuple[str, str]] = set()


def _chat_template_source(tok: Any) -> str:
    """Return Jinja template source text when ``tok.chat_template`` is configured (str or dict), else ``''``."""
    t = getattr(tok, "chat_template", None)
    if isinstance(t, str):
        return t
    if isinstance(t, dict):
        parts = [v for v in t.values() if isinstance(v, str) and v.strip()]
        return "\n".join(parts)
    return ""


def _strip_jinja_comments(tmpl_s: str) -> str:
    """Remove ``{# ... #}`` Jinja comments so literal scans inspect executable template logic only."""
    return _JINJA_COMMENT_RE.sub("", tmpl_s) if "{#" in tmpl_s else tmpl_s


def _tokenizer_has_chat_template(tok: Any) -> bool:
    """True when ``tok`` exposes ``apply_chat_template`` with a non-empty configured ``chat_template``."""
    return hasattr(tok, "apply_chat_template") and bool(_chat_template_source(tok).strip())


def _template_effort_kwarg_name(tmpl_code: str) -> str | None:
    for kw in _EFFORT_KWARG_NAMES:
        if kw in tmpl_code:
            return kw
    return None


def _template_has_literal(tmpl_code: str, value: str) -> bool:
    return (f"'{value}'" in tmpl_code) or (f'"{value}"' in tmpl_code)


def _effort_only_off_kwarg(tok: Any) -> tuple[str, str] | None:
    """Return ``(kwarg_name, off_or_min_value)`` for templates that ignore ``enable_thinking`` and
    control reasoning only via ``reasoning_effort``, ``reasoning_strength``, or ``thinking_effort``.

    Returns ``None`` when the template already handles ``enable_thinking`` or ``thinking_mode``, or
    when no recognized off / lowest-effort literal appears in the template source.
    """
    tmpl_code = _strip_jinja_comments(_chat_template_source(tok))
    if not tmpl_code or "enable_thinking" in tmpl_code or "thinking_mode" in tmpl_code:
        return None
    kw = _template_effort_kwarg_name(tmpl_code)
    if kw is None:
        return None
    for val in _EFFORT_OFF_CANDIDATES:
        if _template_has_literal(tmpl_code, val):
            return kw, val
    return None


def _effort_only_missing_off_kwarg(tok: Any) -> str | None:
    """Return the effort kwarg name when ``tok.chat_template`` exposes an effort control without
    ``enable_thinking`` / ``thinking_mode`` and declares no recognized off/minimal/low literal."""
    tmpl_code = _strip_jinja_comments(_chat_template_source(tok))
    if not tmpl_code or "enable_thinking" in tmpl_code or "thinking_mode" in tmpl_code:
        return None
    kw = _template_effort_kwarg_name(tmpl_code)
    if kw is None or _effort_only_off_kwarg(tok) is not None:
        return None
    return kw


def _warn_effort_only_missing_off_once(tok: Any) -> str | None:
    """Emit a loud one-time warning when a non-reasoning chat doc cannot disable reasoning on an effort-only template."""
    kw = _effort_only_missing_off_kwarg(tok)
    if kw is None:
        return None
    tmpl_code = _strip_jinja_comments(_chat_template_source(tok))
    key = (tmpl_code, kw)
    if key not in _WARNED_EFFORT_ONLY_NO_OFF:
        _WARNED_EFFORT_ONLY_NO_OFF.add(key)
        msg = (
            f"tokenizer.chat_template exposes {kw!r} without 'enable_thinking'/'thinking_mode' "
            f"and declares no recognized off literal ({', '.join(_EFFORT_OFF_CANDIDATES)}); "
            f"non-reasoning chat documents (enable_thinking=False, reasoning_effort=None) cannot "
            f"turn reasoning off and may render out-of-distribution (e.g. reasoning_effort='high' "
            f"without reasoning blocks)."
        )
        warnings.warn(msg, UserWarning, stacklevel=3)
        print(f"[fitq chat] WARNING: {msg}", file=sys.stderr, flush=True)
    return kw


def _effort_alias_candidates(tok: Any, reasoning_effort: str) -> tuple[str, bool, list[str]] | None:
    """Resolve an explicit ``reasoning_effort`` value against the tokenizer's template literals.

    Returns ``(kwarg_name, is_exact_literal, ordered_candidate_values)`` when the template declares
    an effort kwarg and recognizes either the exact value or a canonical off/positive alias; returns
    ``None`` for genuinely unknown values (or template-less tokenizers) so strict validation still fires.
    """
    tmpl_code = _strip_jinja_comments(_chat_template_source(tok))
    if not tmpl_code:
        return None
    kw = _template_effort_kwarg_name(tmpl_code)
    if kw is None:
        return None
    re_str = reasoning_effort.strip() or reasoning_effort
    re_low = re_str.lower()
    if _template_has_literal(tmpl_code, re_str):
        return kw, True, [re_str]
    if re_low in _EFFORT_OFF_ALIASES:
        cands = [v for v in _EFFORT_OFF_CANDIDATES if _template_has_literal(tmpl_code, v)]
        return (kw, False, cands) if cands else None
    prefs = _EFFORT_POSITIVE_PREFS.get(re_low)
    if prefs is not None:
        cands = [v for v in prefs if _template_has_literal(tmpl_code, v)]
        return (kw, False, cands) if cands else None
    return None


def _preserve_thinking_kwarg(tok: Any) -> str:
    """Return ``'preserved_thinking'`` when the template uses that spelling exclusively, else ``'preserve_thinking'``."""
    tmpl_code = _strip_jinja_comments(_chat_template_source(tok))
    if "preserved_thinking" in tmpl_code and "preserve_thinking" not in tmpl_code:
        return "preserved_thinking"
    return "preserve_thinking"


def _resolve_template_reasoning_controls(
    tok: Any,
    *,
    enable_thinking: bool,
    reasoning_effort: str | None,
    preserve_thinking: bool | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Compute ``(explicit_rc, inferred_candidates, explicit_effort_translated)`` for ``apply_chat_template``."""
    explicit_rc: dict[str, Any] = {}
    inferred_candidates: list[dict[str, Any]] = []
    explicit_translated = False
    if reasoning_effort is not None:
        re_str = str(reasoning_effort)
        resolved = _effort_alias_candidates(tok, re_str)
        if resolved is not None:
            kw, is_exact, cands = resolved
            if is_exact and kw == "reasoning_effort":
                explicit_rc["reasoning_effort"] = cands[0]
            else:
                inferred_candidates = [{kw: v} for v in cands]
                explicit_translated = True
        else:
            explicit_rc["reasoning_effort"] = re_str
    elif not enable_thinking:
        inferred = _effort_only_off_kwarg(tok)
        if inferred is not None:
            inferred_candidates = [{inferred[0]: inferred[1]}]
        else:
            _warn_effort_only_missing_off_once(tok)
    if preserve_thinking is not None:
        explicit_rc[_preserve_thinking_kwarg(tok)] = bool(preserve_thinking)
    return explicit_rc, inferred_candidates, explicit_translated


def _is_template_error(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    return any("TemplateError" in cls.__name__ for cls in type(exc).__mro__)


def _summarize_template_kwargs(call_kw: dict[str, Any]) -> dict[str, Any]:
    return {
        k: (f"<{len(v)} tools>" if k == "tools" and isinstance(v, list) else v)
        for k, v in call_kw.items()
    }


def _raise_chat_template_error(
    norm: list[dict[str, Any]],
    call_kw: dict[str, Any],
    exc: BaseException | None,
    *,
    error_cls: type[Exception],
    empty_output: bool = False,
) -> None:
    roles = [str(m.get("role", "?")) for m in norm[:8]]
    if len(norm) > 8:
        roles.append(f"...(+{len(norm) - 8})")
    kw_summary = _summarize_template_kwargs(call_kw)
    if empty_output:
        raise error_cls(
            f"tokenizer.chat_template rendered empty output for non-empty chat messages "
            f"(kwargs={kw_summary}, roles={roles}); refusing silent plain-text fallback"
        )
    detail = f"{type(exc).__name__}: {exc}" if exc is not None else "unknown error"
    raise error_cls(
        f"tokenizer.chat_template rendering failed ({detail}; kwargs={kw_summary}, roles={roles}); "
        f"refusing silent plain-text fallback"
    ) from exc


def _apply_chat_template_impl(
    tok: Any,
    msgs: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
    strict_template: bool = True,
    error_cls: type[Exception] = ValueError,
) -> tuple[str | None, bool]:
    """Render ``msgs`` through ``tok.apply_chat_template``, returning ``(rendered_or_None, used_tools_fallback)``."""
    if not hasattr(tok, "apply_chat_template"):
        return None, False
    has_template_attr = hasattr(tok, "chat_template")
    has_template = _tokenizer_has_chat_template(tok)
    if has_template_attr and not has_template:
        return None, False

    norm = _merge_leading_system_messages(msgs)
    has_tools = isinstance(tools, list) and len(tools) > 0
    explicit_rc, inferred_candidates, explicit_translated = _resolve_template_reasoning_controls(
        tok,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
    )

    def _try_call(*, strict_value_err: bool = False, **kwargs: Any) -> tuple[bool, str | None, BaseException | None]:
        try:
            rendered = tok.apply_chat_template(
                norm, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs,
            )
            if isinstance(rendered, str) and rendered.strip():
                return True, rendered, None
            return True, None, None
        except ValueError as exc:
            if strict_value_err and strict_template:
                raise
            return False, None, exc
        except Exception as exc:
            if strict_value_err and strict_template and _is_template_error(exc):
                _raise_chat_template_error(norm, kwargs, exc, error_cls=error_cls)
            return False, None, exc

    def _call_with_rc(
        base_kw: dict[str, Any], *, allow_tools_retry: bool = False,
    ) -> tuple[bool, str | None, BaseException | None, dict[str, Any]]:
        last_exc: BaseException | None = None
        last_kw: dict[str, Any] = dict(base_kw)
        if inferred_candidates:
            for cand in inferred_candidates:
                call_kw = {**base_kw, **explicit_rc, **cand}
                ok, rendered, exc = _try_call(strict_value_err=False, **call_kw)
                if ok:
                    return True, rendered, None, call_kw
                last_exc, last_kw = exc, call_kw
                if isinstance(exc, TypeError):
                    break
            if isinstance(last_exc, TypeError) and explicit_rc:
                # Preserve translated effort candidate if a custom stub rejected preserve_thinking/explicit_rc.
                for cand in inferred_candidates:
                    call_kw = {**base_kw, **cand}
                    ok, rendered, exc = _try_call(strict_value_err=False, **call_kw)
                    if ok:
                        return True, rendered, None, call_kw
                    last_exc, last_kw = exc, call_kw
                    if isinstance(exc, TypeError):
                        break
            if explicit_translated and not isinstance(last_exc, TypeError):
                return False, None, last_exc, last_kw
        if explicit_rc:
            call_kw = {**base_kw, **explicit_rc}
            ok, rendered, exc = _try_call(strict_value_err=not allow_tools_retry, **call_kw)
            if ok:
                return True, rendered, None, call_kw
            last_exc, last_kw = exc, call_kw
            if not isinstance(exc, TypeError):
                return False, None, exc, call_kw
        ok, rendered, exc = _try_call(strict_value_err=False, **base_kw)
        if ok:
            return True, rendered, None, dict(base_kw)
        return False, None, exc or last_exc, dict(base_kw) if exc is not None else last_kw

    def _run_tier(
        extra_kw: dict[str, Any], *, allow_tools_retry: bool,
    ) -> tuple[bool, str | None, BaseException | None, dict[str, Any]]:
        ok, rendered, exc, call_kw = _call_with_rc(
            {"enable_thinking": enable_thinking, **extra_kw}, allow_tools_retry=allow_tools_retry,
        )
        if ok:
            return True, rendered, None, call_kw
        if isinstance(exc, TypeError):
            ok2, rendered2, exc2, call_kw2 = _call_with_rc(extra_kw, allow_tools_retry=allow_tools_retry)
            if ok2:
                return True, rendered2, None, call_kw2
            exc, call_kw = exc2 or exc, call_kw2
        return False, None, exc, call_kw

    def _finalize(
        ok: bool, rendered: str | None, exc: BaseException | None, call_kw: dict[str, Any], tools_fb: bool,
    ) -> tuple[str | None, bool]:
        if ok:
            if rendered is None and has_template and strict_template and norm:
                _raise_chat_template_error(norm, call_kw, None, error_cls=error_cls, empty_output=True)
            return rendered, tools_fb
        if has_template and strict_template:
            _raise_chat_template_error(norm, call_kw, exc, error_cls=error_cls)
        return None, False

    if has_tools:
        ok, rendered, exc, call_kw = _run_tier({"tools": tools}, allow_tools_retry=True)
        if ok:
            return _finalize(True, rendered, None, call_kw, False)
        ok2, rendered2, exc2, call_kw2 = _run_tier({}, allow_tools_retry=False)
        return _finalize(ok2, rendered2, exc2 or exc, call_kw2, ok2)

    ok, rendered, exc, call_kw = _run_tier({}, allow_tools_retry=False)
    return _finalize(ok, rendered, exc, call_kw, False)


def _format_plain_chat_fallback(
    norm: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    st: Any = None,
) -> str:
    """Format chat messages as plain ``role: content`` text for template-less base models."""
    from fitq.text.schema import reasoning_tag_pairs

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


def _template_references_reasoning_field(tok: Any) -> bool:
    code = _strip_jinja_comments(_chat_template_source(tok))
    return bool(code and _TEMPLATE_REASONING_FIELD_RE.search(code))


def _template_supports_preserve_thinking(tok: Any) -> bool:
    code = _strip_jinja_comments(_chat_template_source(tok))
    return bool(code and ("preserve_thinking" in code or "preserved_thinking" in code))


def _reasoning_anchor(rc: str) -> str | None:
    for line in rc.splitlines():
        s = line.strip()
        if s:
            return s[:48]
    return None


@dataclass
class _ChatRenderStats:
    """Per-ingest diagnostics for chat-template rendering, fallbacks, and thinking preservation."""

    has_chat_template: bool
    chat_docs: int = 0
    template_rendered: int = 0
    plain_fallbacks: int = 0
    tools_docs: int = 0
    tools_fallbacks: int = 0
    reasoning_expected_docs: int = 0
    reasoning_rendered_docs: int = 0
    preserved_reasoning_expected_docs: int = 0
    preserved_reasoning_rendered_docs: int = 0
    effort_only_missing_off_docs: int = 0

    def record(
        self,
        msgs: list[dict[str, Any]],
        rendered: str,
        *,
        used_template: bool,
        want_thinking: bool,
        has_tools: bool,
        tools_fallback_delta: int,
        preserve_thinking: bool | None,
        effort_only_missing_off: bool = False,
    ) -> None:
        self.chat_docs += 1
        if used_template:
            self.template_rendered += 1
        else:
            self.plain_fallbacks += 1
        if has_tools:
            self.tools_docs += 1
        self.tools_fallbacks += max(0, int(tools_fallback_delta))
        if effort_only_missing_off:
            self.effort_only_missing_off_docs += 1
        if not want_thinking or not msgs:
            return
        last_user_idx = -1
        for i, m in enumerate(msgs):
            if str(m.get("role", "")).strip().lower() == "user":
                last_user_idx = i
        exp_anchors: list[str] = []
        hist_anchors: list[str] = []
        for i, m in enumerate(msgs):
            if str(m.get("role", "")).strip().lower() != "assistant":
                continue
            rc = _extract_reasoning_text(m)
            if rc is None:
                continue
            anc = _reasoning_anchor(rc)
            if anc is None:
                continue
            if i > last_user_idx:
                exp_anchors.append(anc)
            elif preserve_thinking is True:
                exp_anchors.append(anc)
                hist_anchors.append(anc)
        if exp_anchors:
            self.reasoning_expected_docs += 1
            if any(a in rendered for a in exp_anchors):
                self.reasoning_rendered_docs += 1
        if hist_anchors:
            self.preserved_reasoning_expected_docs += 1
            if any(a in rendered for a in hist_anchors):
                self.preserved_reasoning_rendered_docs += 1

    def validate(self, tok: Any, *, error_cls: type[Exception]) -> None:
        if self.has_chat_template and self.plain_fallbacks > 0:
            raise error_cls(
                f"chat_template fell back to plain 'user:/assistant:' text on "
                f"{self.plain_fallbacks}/{self.chat_docs} chat document(s)"
            )
        if self.has_chat_template and _template_references_reasoning_field(tok):
            if self.reasoning_expected_docs > 0 and self.reasoning_rendered_docs == 0:
                raise error_cls(
                    f"chat_template dropped reasoning_content on all "
                    f"{self.reasoning_expected_docs}/{self.reasoning_expected_docs} reasoning chat document(s) "
                    f"even though tokenizer.chat_template references reasoning fields; "
                    f"check reasoning_effort / thinking template kwargs"
                )
            if (
                self.preserved_reasoning_expected_docs > 0
                and self.preserved_reasoning_rendered_docs == 0
                and _template_supports_preserve_thinking(tok)
            ):
                raise error_cls(
                    f"chat_template stripped historical reasoning_content on all "
                    f"{self.preserved_reasoning_expected_docs}/{self.preserved_reasoning_expected_docs} "
                    f"preserve_thinking=True multi-turn document(s); check preserve_thinking / preserved_thinking kwarg"
                )

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "has_chat_template": bool(self.has_chat_template),
            "chat_docs": int(self.chat_docs),
            "template_rendered": int(self.template_rendered),
            "plain_fallbacks": int(self.plain_fallbacks),
            "tools_docs": int(self.tools_docs),
            "tools_fallbacks": int(self.tools_fallbacks),
            "reasoning_expected_docs": int(self.reasoning_expected_docs),
            "reasoning_rendered_docs": int(self.reasoning_rendered_docs),
            "preserved_reasoning_expected_docs": int(self.preserved_reasoning_expected_docs),
            "preserved_reasoning_rendered_docs": int(self.preserved_reasoning_rendered_docs),
            "effort_only_missing_off_docs": int(self.effort_only_missing_off_docs),
        }
