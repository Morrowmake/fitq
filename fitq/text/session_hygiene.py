# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Hygiene, redaction, tool-argument canonicalization, and interrupted-turn repair for coding-agent sessions."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

REDACTED_TOKEN = "[REDACTED_SECRET]"
IMAGE_OMITTED_TOKEN = "[image omitted]"
BINARY_OMITTED_TOKEN = "[binary omitted]"

DEFAULT_MAX_TOOL_CHARS = 8192
DEFAULT_MAX_SYSTEM_CHARS = 4096

# ---------------------------------------------------------------------------
# Secret Redaction Patterns (preserving valid JSON when run over parsed values)
# ---------------------------------------------------------------------------
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.MULTILINE,
)

# Standalone high-confidence credential token formats
_SECRET_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic / Stripe-like sk- keys (sk-..., sk-proj-..., sk-ant-...)
    re.compile(r"(?<![A-Za-z0-9_])sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{16,}(?![A-Za-z0-9_\-])"),
    # GitHub personal / OAuth / app / fine-grained tokens
    re.compile(r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
    re.compile(r"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}(?![A-Za-z0-9_])"),
    # AWS access key IDs
    re.compile(r"(?<![A-Za-z0-9_])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9_])"),
    # Google API keys
    re.compile(r"(?<![A-Za-z0-9_])AIza[0-9A-Za-z\-_]{35}(?![A-Za-z0-9_\-])"),
    # Slack tokens (xoxb-, xoxp-, xoxa-, xoxr-, xoxs-)
    re.compile(r"(?<![A-Za-z0-9_])xox[baprs]-[0-9A-Za-z\-]{10,}(?![A-Za-z0-9_\-])"),
    # JWTs (three base64url segments starting with eyJ)
    re.compile(r"(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}(?![A-Za-z0-9_\-])"),
)

# Bearer authorization headers
_BEARER_RE = re.compile(
    r"(?i)(\bBearer\s+)(?!\[REDACTED_SECRET\])[A-Za-z0-9\-._~+/=]{16,}",
)

# .env-style assignments: FOO_API_KEY=..., DB_PASSWORD="...", AUTH_TOKEN: ...
_ENV_ASSIGN_RE = re.compile(
    r"(?i)(\b[A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY|APIKEY|PRIVATE_KEY|ACCESS_KEY|AUTH_KEY)[A-Z0-9_]*"
    r"\s*[=:]\s*)([\"']?)(?!\[REDACTED_SECRET\])([^\"'\s,;}\]\n]{8,})(\2)",
)

_SENSITIVE_JSON_KEY_RE = re.compile(
    r"(?i)(?:^|_|-)(?:secret|token|password|passwd|api_?key|private_?key|access_?key|auth_?token|authorization)(?:$|_|-)",
)

# ---------------------------------------------------------------------------
# Image / Binary / Foreign-Thinking Scrubbing Patterns
# ---------------------------------------------------------------------------
_DATA_IMAGE_RE = re.compile(
    r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{16,}",
)
_DATA_BINARY_RE = re.compile(
    r"data:application/(?:octet-stream|pdf|zip|gzip)[a-zA-Z0-9.+-]*;base64,[A-Za-z0-9+/=\s]{32,}",
)

_THINK_BLOCK_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE),
    re.compile(r"<thought>[\s\S]*?</thought>", re.IGNORECASE),
    re.compile(r"<\|begin_of_thought\|>[\s\S]*?<\|end_of_thought\|>"),
    re.compile(r"<\|thought_start\|>[\s\S]*?<\|thought_end\|>"),
    re.compile(r"<\|think\|>[\s\S]*?<\|/think\|>"),
    re.compile(r"<\|channel\|>analysis<\|message\|>[\s\S]*?<\|end\|>"),
)
_UNCLOSED_THINK_RE = re.compile(
    r"(?:<think>|<thought>|<\|begin_of_thought\|>|<\|thought_start\|>|<\|think\|>)[\s\S]*$",
    re.IGNORECASE,
)
_STRAY_CLOSE_THINK_RE = re.compile(
    r"</think>|</thought>|<\|end_of_thought\|>|<\|thought_end\|>|<\|/think\|>",
    re.IGNORECASE,
)

_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning", "thought"})
_IMAGE_BLOCK_TYPES = frozenset({"image", "image_url", "input_image"})


def redact_secrets(text: str) -> tuple[str, int]:
    """Redact API keys, tokens, JWTs, PEM keys, Bearer headers, and .env secrets.

    Returns ``(redacted_text, replacement_count)``.
    """
    if not text:
        return text, 0
    total = 0
    out = text

    out, n = _PEM_PRIVATE_KEY_RE.subn(REDACTED_TOKEN, out)
    total += n

    out, n = _BEARER_RE.subn(rf"\1{REDACTED_TOKEN}", out)
    total += n

    for pat in _SECRET_TOKEN_PATTERNS:
        out, n = pat.subn(REDACTED_TOKEN, out)
        total += n

    def _env_repl(m: re.Match[str]) -> str:
        val = m.group(3)
        # Skip obvious placeholders/paths/template expressions
        if val.startswith(("$", "{", "<", "/")) or val.lower() in ("true", "false", "none", "null", "placeholder", "changeme"):
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{REDACTED_TOKEN}{m.group(4)}"

    new_out = _ENV_ASSIGN_RE.sub(_env_repl, out)
    if new_out != out:
        # Count actual env replacements precisely
        before_c = out.count(REDACTED_TOKEN)
        after_c = new_out.count(REDACTED_TOKEN)
        total += max(0, after_c - before_c)
        out = new_out

    return out, total


def redact_json_value(val: Any, *, key_hint: str | None = None) -> tuple[Any, int]:
    """Recursively redact secrets inside parsed JSON values without ever breaking JSON syntax."""
    if isinstance(val, str):
        red, cnt = redact_secrets(val)
        if cnt == 0 and key_hint and _SENSITIVE_JSON_KEY_RE.search(key_hint):
            s = red.strip()
            if len(s) >= 8 and s != REDACTED_TOKEN and not s.startswith(("$", "{", "<", "/")):
                return REDACTED_TOKEN, 1
        return red, cnt
    if isinstance(val, dict):
        out_d: dict[str, Any] = {}
        tot = 0
        for k, v in val.items():
            ks = str(k)
            nv, c = redact_json_value(v, key_hint=ks)
            out_d[ks] = nv
            tot += c
        return out_d, tot
    if isinstance(val, list):
        out_l: list[Any] = []
        tot = 0
        for item in val:
            ni, c = redact_json_value(item)
            out_l.append(ni)
            tot += c
        return out_l, tot
    return val, 0


def scrub_base64_and_images(text: str) -> tuple[str, int]:
    """Replace inline base64 data-URI images and binary blobs with clean text placeholders."""
    if not text:
        return text, 0
    out, n1 = _DATA_IMAGE_RE.subn(IMAGE_OMITTED_TOKEN, text)
    out, n2 = _DATA_BINARY_RE.subn(BINARY_OMITTED_TOKEN, out)
    return out, n1 + n2


def strip_foreign_thinking(text: str) -> str:
    """Strip foreign hidden thinking/reasoning XML/special-token blocks while preserving visible text."""
    if not text:
        return text
    out = text
    for pat in _THINK_BLOCK_RES:
        out = pat.sub("", out)
    out = _UNCLOSED_THINK_RE.sub("", out)
    out = _STRAY_CLOSE_THINK_RE.sub("", out)
    return out.strip()


def flatten_content_blocks(blocks: Any) -> tuple[str, int]:
    """Flatten string or structured content blocks into clean text.

    Strips hidden thinking/reasoning blocks and replaces image/base64 blocks with
    ``[image omitted]``. Returns ``(flattened_text, omitted_image_count)``.
    """
    if blocks is None:
        return "", 0
    if isinstance(blocks, str):
        return scrub_base64_and_images(blocks)
    if not isinstance(blocks, list):
        return scrub_base64_and_images(str(blocks))

    parts: list[str] = []
    omitted = 0
    for blk in blocks:
        if isinstance(blk, str):
            txt, n_img = scrub_base64_and_images(blk)
            omitted += n_img
            if txt.strip():
                parts.append(txt)
            continue
        if not isinstance(blk, dict):
            continue
        btype = str(blk.get("type") or "").strip().lower()
        if btype in _THINKING_BLOCK_TYPES:
            continue
        if btype in _IMAGE_BLOCK_TYPES:
            parts.append(IMAGE_OMITTED_TOKEN)
            omitted += 1
            continue
        if btype in ("document", "file", "audio", "video"):
            src = blk.get("source")
            has_b64 = isinstance(src, dict) and str(src.get("type") or "").lower() == "base64"
            if has_b64 or btype in ("audio", "video"):
                parts.append(IMAGE_OMITTED_TOKEN if btype == "document" else BINARY_OMITTED_TOKEN)
                omitted += 1
                continue
        if btype in ("text", "input_text", "output_text", ""):
            txt_raw = blk.get("text")
            if isinstance(txt_raw, str) and txt_raw.strip():
                txt, n_img = scrub_base64_and_images(txt_raw)
                omitted += n_img
                parts.append(txt)
            continue
        # Fallback for custom text-carrying blocks
        txt_raw = blk.get("text")
        if isinstance(txt_raw, str) and txt_raw.strip():
            txt, n_img = scrub_base64_and_images(txt_raw)
            omitted += n_img
            parts.append(txt)
    return "\n".join(parts).strip(), omitted


def canonicalize_tool_arguments(
    raw_args: Any,
    *,
    redact: bool = True,
) -> tuple[str, int, int]:
    """Normalize tool call arguments into a guaranteed valid JSON object string.

    - Parses JSON object strings into dicts so redaction happens on values without ever breaking JSON.
    - Wraps freeform non-JSON strings (e.g. Codex ``apply_patch`` raw unified diffs) into ``{"input": "..."}``.
    - Wraps non-dict JSON values (lists/scalars) into ``{"input": value}`` so strict templates always get an object.
    - Empty/None arguments become ``"{}"``.

    Returns ``(json_object_str, secrets_redacted_count, omitted_image_count)``.
    """
    obj: dict[str, Any]
    if raw_args is None:
        obj = {}
    elif isinstance(raw_args, dict):
        obj = dict(raw_args)
    elif isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            obj = {}
        else:
            parsed: Any = None
            parsed_ok = False
            if s.startswith(("{", "[", '"')) or s in ("true", "false", "null"):
                try:
                    parsed = json.loads(s)
                    parsed_ok = True
                except json.JSONDecodeError:
                    parsed_ok = False
            if parsed_ok:
                obj = parsed if isinstance(parsed, dict) else {"input": parsed}
            else:
                obj = {"input": raw_args}
    else:
        obj = {"input": raw_args}

    omitted_images = 0

    def _scrub_val(v: Any) -> Any:
        nonlocal omitted_images
        if isinstance(v, str):
            cleaned, n_img = scrub_base64_and_images(v)
            omitted_images += n_img
            return cleaned
        if isinstance(v, dict):
            return {str(k): _scrub_val(vv) for k, vv in v.items()}
        if isinstance(v, list):
            return [_scrub_val(x) for x in v]
        return v

    obj = _scrub_val(obj)
    n_redacted = 0
    if redact:
        obj, n_redacted = redact_json_value(obj)
    return json.dumps(obj, ensure_ascii=False), n_redacted, omitted_images


def trim_tool_result(text: str, max_chars: int = DEFAULT_MAX_TOOL_CHARS) -> tuple[str, bool]:
    """Head+tail trim oversized tool results so giant build logs do not drown out tool calls."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    # Reserve space for the truncation notice
    approx_dropped = len(text) - max_chars
    marker = f"\n... [truncated {approx_dropped} chars] ...\n"
    avail = max(32, max_chars - len(marker))
    head_len = max(16, int(avail * 0.6))
    tail_len = max(16, avail - head_len)
    actual_dropped = len(text) - head_len - tail_len
    if actual_dropped <= 0:
        return text, False
    marker = f"\n... [truncated {actual_dropped} chars] ...\n"
    return text[:head_len] + marker + text[-tail_len:], True


def normalize_openai_tool_schema(raw_tools: Any) -> list[dict[str, Any]]:
    """Normalize Anthropic or OpenAI tool schemas into strict OpenAI ``{"type": "function", "function": ...}`` dicts."""
    if not isinstance(raw_tools, list):
        return []
    out: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), dict):
            fn = dict(item["function"])
        elif isinstance(item.get("function"), dict):
            fn = dict(item["function"])
        else:
            fn = dict(item)
        name = str(fn.get("name") or "").strip()
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        params = fn.get("parameters")
        if params is None:
            params = fn.get("input_schema")
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        fn_clean: dict[str, Any] = {"name": name, "parameters": params}
        desc = fn.get("description")
        if isinstance(desc, str) and desc.strip():
            fn_clean["description"] = desc.strip()
        out.append({"type": "function", "function": fn_clean})
    return out


def dedup_and_cap_system_prompt(
    text: str,
    seen_blocks: dict[str, int] | None,
    *,
    max_chars: int = DEFAULT_MAX_SYSTEM_CHARS,
    dedup_min_block_chars: int = 180,
) -> str:
    """Deduplicate repeated large system-prompt boilerplate across sessions while keeping unique instructions."""
    raw = text.strip()
    if not raw:
        return ""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw) if p.strip()]
    kept: list[str] = []
    for para in paragraphs:
        if seen_blocks is not None and len(para) >= dedup_min_block_chars:
            norm = " ".join(para.split())
            h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
            prev = seen_blocks.get(h, 0)
            seen_blocks[h] = prev + 1
            if prev > 0:
                continue
        kept.append(para)

    if not kept:
        return ""
    joined = "\n\n".join(kept).strip()
    if max_chars > 0 and len(joined) > max_chars:
        joined, _ = trim_tool_result(joined, max_chars=max_chars)
    return joined


def repair_tool_turn_sequence(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Repair orphaned / Ctrl-C interrupted tool calls and stray tool results so strict templates never crash.

    Guarantees:
    - Every ``assistant`` message's ``tool_calls`` have matching immediately-following ``role: "tool"`` replies.
    - Every ``role: "tool"`` message matches an active preceding ``assistant`` ``tool_call.id`` (no strays/dups).
    - Parallel ``tool_calls`` have their corresponding ``tool`` responses ordered to match call order.
    - Interrupted ``tool_calls`` missing responses are cleanly trimmed; if an assistant message becomes empty
      after trimming, it is removed.
    - Leading ``system`` messages are merged into a single leading system message; stray mid-conversation
      system messages are folded cleanly or dropped if empty.

    Returns ``(repaired_messages, repaired_turn_count)``.
    """
    out: list[dict[str, Any]] = []
    repaired = 0

    pending_asst_idx: int | None = None
    pending_ids: list[str] = []
    pending_tools_by_id: dict[str, dict[str, Any]] = {}

    def _flush_pending() -> None:
        nonlocal pending_asst_idx, pending_ids, pending_tools_by_id, repaired
        if pending_asst_idx is None:
            return
        asst = out[pending_asst_idx]
        tcs = list(asst.get("tool_calls") or [])
        answered_tcs = [tc for tc in tcs if str(tc.get("id") or "") in pending_tools_by_id]
        if len(answered_tcs) < len(tcs):
            repaired += 1
        if answered_tcs:
            asst["tool_calls"] = answered_tcs
            # Emit matched tool responses in exact tool_calls order
            for tc in answered_tcs:
                out.append(pending_tools_by_id[str(tc["id"])])
        else:
            asst.pop("tool_calls", None)
            if not str(asst.get("content") or "").strip():
                out.pop(pending_asst_idx)
        pending_asst_idx = None
        pending_ids = []
        pending_tools_by_id = {}

    sys_parts: list[str] = []
    started_dialogue = False

    for raw_m in messages:
        if not isinstance(raw_m, dict):
            continue
        role = str(raw_m.get("role") or "").strip().lower()
        if role not in ("system", "user", "assistant", "tool"):
            continue

        if role == "system":
            sc = str(raw_m.get("content") or "").strip()
            if sc and not started_dialogue:
                sys_parts.append(sc)
            continue

        if role == "tool":
            tid = str(raw_m.get("tool_call_id") or "").strip()
            if pending_asst_idx is None or not tid or tid not in pending_ids or tid in pending_tools_by_id:
                repaired += 1
                continue
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": tid,
                "content": str(raw_m.get("content") or ""),
            }
            tname = raw_m.get("name")
            if isinstance(tname, str) and tname.strip():
                tool_msg["name"] = tname.strip()
            pending_tools_by_id[tid] = tool_msg
            continue

        # Flush any open assistant tool-call turn before starting a user or new assistant message
        _flush_pending()
        started_dialogue = True

        if role == "user":
            uc = str(raw_m.get("content") or "").strip()
            if not uc:
                continue
            if out and out[-1].get("role") == "user":
                out[-1]["content"] = f"{out[-1]['content']}\n\n{uc}"
            else:
                out.append({"role": "user", "content": uc})
            continue

        if role == "assistant":
            ac = str(raw_m.get("content") or "").strip()
            tcs_raw = raw_m.get("tool_calls")
            tcs_clean: list[dict[str, Any]] = []
            seen_call_ids: set[str] = set()
            if isinstance(tcs_raw, list):
                for idx_c, tc in enumerate(tcs_raw):
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    fname = str(fn.get("name") or tc.get("name") or "").strip()
                    if not fname:
                        continue
                    cid = str(tc.get("id") or f"call_{len(out)}_{idx_c + 1}").strip()
                    if cid in seen_call_ids:
                        cid = f"{cid}_{idx_c + 1}"
                    seen_call_ids.add(cid)
                    fargs = fn.get("arguments", "{}")
                    if not isinstance(fargs, str):
                        fargs = json.dumps(fargs, ensure_ascii=False)
                    tcs_clean.append({
                        "id": cid,
                        "type": "function",
                        "function": {"name": fname, "arguments": fargs},
                    })
            if not ac and not tcs_clean:
                continue
            # Merge consecutive plain assistant messages without tool calls
            if out and out[-1].get("role") == "assistant" and not out[-1].get("tool_calls") and not tcs_clean:
                out[-1]["content"] = f"{out[-1]['content']}\n\n{ac}".strip()
                continue
            entry: dict[str, Any] = {"role": "assistant", "content": ac}
            if tcs_clean:
                entry["tool_calls"] = tcs_clean
                pending_asst_idx = len(out)
                pending_ids = [tc["id"] for tc in tcs_clean]
                pending_tools_by_id = {}
            out.append(entry)

    _flush_pending()

    # Prepend merged system prompt if we have dialogue turns
    if sys_parts and out:
        out.insert(0, {"role": "system", "content": "\n\n".join(sys_parts)})

    return out, repaired
