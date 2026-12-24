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
LATE_SLICE_USER_BRIDGE = "[Earlier conversation context omitted]"

DEFAULT_MAX_TOOL_CHARS = 2048
DEFAULT_MAX_SYSTEM_CHARS = 4096
DEFAULT_MAX_TOKENS = 2_000_000
DEFAULT_MAX_SESSION_TOKENS = 16_384
DEFAULT_MIN_SESSION_TOKENS = 200
DEFAULT_DEDUP_COSINE = 0.92

_TOKEN_COUNT_RE = re.compile(r"^\s*([0-9][0-9_,]*(?:\.[0-9]+)?)\s*([kmgb]|ki|mi|gi)?\s*$", re.IGNORECASE)
_TOKEN_SUFFIX_MULT: dict[str, int] = {
    "": 1,
    "k": 1_000,
    "m": 1_000_000,
    "g": 1_000_000_000,
    "b": 1_000_000_000,
    "ki": 1024,
    "mi": 1024 * 1024,
    "gi": 1024 * 1024 * 1024,
}


def parse_token_count(raw: str | int, *, flag_name: str = "token count") -> int:
    """Parse integer or human-suffixed token counts (e.g. ``2M``, ``500K``, ``16K``, ``16_384``, ``0``)."""
    if isinstance(raw, bool):
        raise ValueError(f"{flag_name} must be a non-negative integer or size string (e.g. 2M, 500K, 0)")
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(f"{flag_name} must be >= 0, got {raw}")
        return raw
    s = str(raw).strip()
    m = _TOKEN_COUNT_RE.match(s)
    if not m:
        raise ValueError(f"invalid {flag_name} {raw!r} (expected non-negative number with optional K/M/G suffix, or 0)")
    num_s = m.group(1).replace("_", "").replace(",", "")
    suffix = (m.group(2) or "").lower()
    mult = _TOKEN_SUFFIX_MULT[suffix]
    val_f = float(num_s) * mult
    if val_f < 0:
        raise ValueError(f"{flag_name} must be >= 0, got {raw!r}")
    return int(round(val_f))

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
    # Hugging Face access tokens
    re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
    # GitLab personal / project / group access tokens
    re.compile(r"(?<![A-Za-z0-9_])glpat-[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])"),
    # npm access tokens
    re.compile(r"(?<![A-Za-z0-9_])npm_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
    # PyPI API tokens
    re.compile(r"(?<![A-Za-z0-9_])pypi-[A-Za-z0-9_\-]{30,}(?![A-Za-z0-9_\-])"),
    # xAI API keys
    re.compile(r"(?<![A-Za-z0-9_])xai-[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])"),
    # Groq API keys
    re.compile(r"(?<![A-Za-z0-9_])gsk_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
    # JWTs (three base64url segments starting with eyJ)
    re.compile(r"(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}(?![A-Za-z0-9_\-])"),
)

# URL basic-auth credentials: scheme://user:password@host -> scheme://[REDACTED_SECRET]@host
_URL_BASIC_AUTH_RE = re.compile(
    r"(://)(?!\[REDACTED_SECRET\]@)[^:@/\s\"']+:[^@/\s\"']+(@)",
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
    r"(?i)(?:^|_|-)(?:secrets?|tokens?|passwords?|passwd|api_?keys?|private_?keys?|access_?keys?|auth_?tokens?|authorization)(?:$|_|-)",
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

    out, n = _URL_BASIC_AUTH_RE.subn(rf"\1{REDACTED_TOKEN}\2", out)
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
            ni, c = redact_json_value(item, key_hint=key_hint)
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


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*(?:\x07|\x1b\\)")
_BRAILLE_SPINNER_RE = re.compile(r"[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏⣾⣽⣻⢿⡿⣟⣯⣷]+")
_EXCESS_BLANKS_RE = re.compile(r"\n{4,}")


def strip_terminal_noise(text: str) -> str:
    """Strip ANSI color/control codes and carriage-return spinner/progress redraw noise from tool output."""
    if not text:
        return text
    out = _ANSI_ESCAPE_RE.sub("", text)
    if "\r" in out:
        cleaned_lines: list[str] = []
        for raw_line in out.split("\n"):
            if "\r" in raw_line:
                # Keep the final non-spinner segment after carriage-return overwrites
                segs = [
                    _BRAILLE_SPINNER_RE.sub("", seg).strip()
                    for seg in raw_line.split("\r")
                ]
                non_empty = [seg for seg in segs if seg]
                if non_empty:
                    cleaned_lines.append(non_empty[-1])
            else:
                cleaned_lines.append(raw_line)
        out = "\n".join(cleaned_lines)
    out = _EXCESS_BLANKS_RE.sub("\n\n\n", out)
    return out


def _infer_json_schema_type(val: Any) -> str:
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return "string"


def synthesize_tool_schemas_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesize minimal OpenAI tool schemas from observed ``tool_calls`` when a harness omits declarations.

    Zero tool whitelisting: every tool name and parameter key observed in the session is preserved
    so model chat templates render valid ``<tools>`` headers instead of scoring undeclared schemas.
    """
    props_by_tool: dict[str, dict[str, str]] = {}
    tool_order: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            if name not in props_by_tool:
                props_by_tool[name] = {}
                tool_order.append(name)
            raw_args = fn.get("arguments")
            parsed: Any = None
            if isinstance(raw_args, dict):
                parsed = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed = None
            if isinstance(parsed, dict):
                pdict = props_by_tool[name]
                for k, v in parsed.items():
                    ks = str(k)
                    if ks not in pdict and v is not None:
                        pdict[ks] = _infer_json_schema_type(v)
                    elif ks not in pdict:
                        pdict[ks] = "string"

    out: list[dict[str, Any]] = []
    for name in tool_order:
        props = {k: {"type": t} for k, t in sorted(props_by_tool[name].items())}
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "type": "object",
                    "properties": props,
                },
            },
        })
    return out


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
            # Merge consecutive assistant messages when previous assistant has no tool_calls
            if out and out[-1].get("role") == "assistant" and not out[-1].get("tool_calls"):
                merged_txt = "\n\n".join(p for p in (str(out[-1].get("content") or "").strip(), ac) if p)
                out[-1]["content"] = merged_txt
                if tcs_clean:
                    out[-1]["tool_calls"] = tcs_clean
                    pending_asst_idx = len(out) - 1
                    pending_ids = [tc["id"] for tc in tcs_clean]
                    pending_tools_by_id = {}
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


# ---------------------------------------------------------------------------
# Token Estimation & Early+Late Marathon Slicing
# ---------------------------------------------------------------------------
def message_char_count(msg: dict[str, Any]) -> int:
    """Estimate character length of a single normalized chat message (including tool calls)."""
    tot = len(str(msg.get("content") or ""))
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list):
        for tc in tcs:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict):
                tot += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
    return tot


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Fast character-based token estimate (~4 chars/token) for normalized chat messages."""
    if not messages:
        return 0
    return max(1, sum(message_char_count(m) for m in messages) // 4)


def partition_atomic_turn_groups(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[list[dict[str, Any]]]]:
    """Split a repaired conversation into ``(optional_system_msg, atomic_turn_groups)``.

    An atomic turn group never separates an assistant ``tool_calls`` message from its
    matching immediately-following ``role: "tool"`` result messages.
    """
    sys_msg: dict[str, Any] | None = None
    idx = 0
    if messages and messages[0].get("role") == "system":
        sys_msg = dict(messages[0])
        idx = 1

    groups: list[list[dict[str, Any]]] = []
    n = len(messages)
    while idx < n:
        m = messages[idx]
        role = str(m.get("role") or "").strip().lower()
        if role == "tool":
            # Defensive skip: repaired messages have no stray leading tool rows
            idx += 1
            continue
        if role == "assistant" and m.get("tool_calls"):
            grp = [dict(m)]
            j = idx + 1
            while j < n and str(messages[j].get("role") or "").strip().lower() == "tool":
                grp.append(dict(messages[j]))
                j += 1
            groups.append(grp)
            idx = j
            continue
        groups.append([dict(m)])
        idx += 1
    return sys_msg, groups


def _group_has_assistant(group: list[dict[str, Any]]) -> bool:
    return any(str(m.get("role") or "") == "assistant" for m in group)


def _build_late_bridge_content(first_user_content: str | None, *, max_task_chars: int = 600) -> str:
    """Build a context-preserving late-slice user bridge so autonomous tool tails retain the task goal."""
    raw = str(first_user_content or "").strip()
    if not raw or raw == LATE_SLICE_USER_BRIDGE:
        return LATE_SLICE_USER_BRIDGE
    if len(raw) > max_task_chars:
        excerpt = raw[: max_task_chars - 3].rstrip() + "..."
    else:
        excerpt = raw
    return f"{excerpt}\n\n{LATE_SLICE_USER_BRIDGE}"


def _flatten_groups(
    sys_msg: dict[str, Any] | None,
    groups: list[list[dict[str, Any]]],
    *,
    ensure_user_start: bool = True,
    bridge_user_content: str | None = None,
) -> list[dict[str, Any]]:
    body: list[dict[str, Any]] = []
    for g in groups:
        for m in g:
            body.append(dict(m))
    if not body:
        return []
    if ensure_user_start and body[0].get("role") != "user":
        body.insert(0, {"role": "user", "content": bridge_user_content or LATE_SLICE_USER_BRIDGE})
    if sys_msg is not None:
        body.insert(0, dict(sys_msg))
    repaired, _ = repair_tool_turn_sequence(body)
    return repaired


def slice_marathon_messages(
    messages: list[dict[str, Any]],
    max_session_tokens: int,
) -> tuple[list[list[dict[str, Any]]], bool]:
    """Slice an oversized marathon session into clean early+late windows without breaking tool pairs.

    When ``max_session_tokens <= 0`` or the session already fits within ``max_session_tokens``,
    returns ``([messages], False)``. Otherwise emits up to two self-contained windows
    (each targeting ``~max_session_tokens // 2`` tokens):
      - **Early slice:** optional ``system`` + earliest complete atomic turn groups.
      - **Late slice:** optional ``system`` + latest complete atomic turn groups starting cleanly
        on a ``user`` turn (or with a clean ``[Earlier conversation context omitted]`` user bridge
        when the tail consists solely of autonomous assistant+tool loops).
    """
    if max_session_tokens <= 0 or estimate_messages_tokens(messages) <= max_session_tokens:
        return [messages], False

    sys_msg, groups = partition_atomic_turn_groups(messages)
    if not groups:
        return [messages], False

    group_toks = [max(1, sum(message_char_count(m) for m in g) // 4) for g in groups]
    half_cap = max(1, max_session_tokens // 2)
    sys_tok = estimate_messages_tokens([sys_msg]) if sys_msg is not None else 0
    eff_sys = sys_msg if (sys_msg is not None and sys_tok < half_cap) else None
    avail = max(1, half_cap - (sys_tok if eff_sys is not None else 0))

    # --- 1. Early slice: greedy forward on atomic turn groups up to ~half_cap ---
    early_end = 0
    used = 0
    has_asst = False
    while early_end < len(groups):
        gt = group_toks[early_end]
        if early_end > 0 and has_asst and (used + gt) > avail:
            break
        used += gt
        if _group_has_assistant(groups[early_end]):
            has_asst = True
        early_end += 1
        # Stop right after capturing the first assistant group if it already exceeded avail
        if has_asst and used >= avail:
            break

    # Drop any trailing bare user turn from the early slice if we already have an assistant turn
    while early_end > 1 and groups[early_end - 1][0].get("role") == "user":
        if any(_group_has_assistant(g) for g in groups[: early_end - 1]):
            early_end -= 1
        else:
            break

    early_groups = groups[:early_end]

    # --- 2. Late slice: greedy backward from the tail, disjoint from early slice ---
    tail_end = len(groups)
    while tail_end > early_end and groups[tail_end - 1][0].get("role") == "user":
        tail_end -= 1

    late_groups: list[list[dict[str, Any]]] = []
    if tail_end > early_end and any(_group_has_assistant(g) for g in groups[early_end:tail_end]):
        late_start = tail_end
        used_late = 0
        has_late_asst = False
        while late_start > early_end:
            gt = group_toks[late_start - 1]
            if late_start < tail_end and has_late_asst and (used_late + gt) > avail:
                break
            late_start -= 1
            used_late += gt
            if _group_has_assistant(groups[late_start]):
                has_late_asst = True
            if has_late_asst and used_late >= avail:
                break

        # Prefer starting cleanly on a real user turn without discarding most of the late window
        if groups[late_start][0].get("role") != "user":
            if (
                late_start > early_end
                and groups[late_start - 1][0].get("role") == "user"
                and (used_late + group_toks[late_start - 1]) <= int(avail * 1.25)
            ):
                late_start -= 1
                used_late += group_toks[late_start]
            else:
                first_user_rel: int | None = None
                for rel_i in range(late_start, tail_end):
                    if groups[rel_i][0].get("role") == "user":
                        first_user_rel = rel_i
                        break
                if first_user_rel is not None and any(_group_has_assistant(g) for g in groups[first_user_rel:tail_end]):
                    kept_toks = sum(group_toks[first_user_rel:tail_end])
                    if kept_toks >= int(used_late * 0.45):
                        late_start = first_user_rel

        late_groups = groups[late_start:tail_end]

    first_user_content: str | None = None
    for g in groups:
        if g and g[0].get("role") == "user":
            uc = str(g[0].get("content") or "").strip()
            if uc and uc != LATE_SLICE_USER_BRIDGE:
                first_user_content = uc
                break
    late_bridge = _build_late_bridge_content(first_user_content)

    slices: list[list[dict[str, Any]]] = []
    early_msgs = _flatten_groups(eff_sys, early_groups, ensure_user_start=True)
    if any(m.get("role") == "assistant" for m in early_msgs):
        slices.append(early_msgs)
    if late_groups:
        late_msgs = _flatten_groups(
            eff_sys,
            late_groups,
            ensure_user_start=True,
            bridge_user_content=late_bridge,
        )
        if any(m.get("role") == "assistant" for m in late_msgs):
            slices.append(late_msgs)

    if not slices:
        return [messages], False
    return slices, True


# ---------------------------------------------------------------------------
# Fast CPU Near-Duplicate Collapse & Active-Repo Worktree-Collapsed Discovery
# ---------------------------------------------------------------------------
_WORD_TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,31}")


def _session_visible_text(messages: list[dict[str, Any]], *, max_chars: int = 16_000) -> str:
    """Extract user + assistant text (plus tool names/args, skipping bulky tool stdout) for near-dup fingerprinting."""
    parts: list[str] = []
    tot = 0
    for m in messages:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        c = str(m.get("content") or "").strip()
        if c and c != LATE_SLICE_USER_BRIDGE:
            parts.append(c)
            tot += len(c)
        if role == "assistant":
            for tc in (m.get("tool_calls") or []):
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    nm = str(fn.get("name") or "")
                    ar = str(fn.get("arguments") or "")[:300]
                    if nm or ar:
                        parts.append(f"{nm} {ar}")
                        tot += len(nm) + len(ar)
        if tot >= max_chars:
            break
    return "\n".join(parts)[:max_chars]


def _hashed_tfidf_vec(text: str, *, dim: int = 2048) -> tuple["Any", int]:
    """Zero-dependency L2-normalized hashed word+bigram feature vector (numpy float32) + unique word count."""
    import numpy as np

    vec = np.zeros(dim, dtype=np.float32)
    toks = _WORD_TOK_RE.findall(text.lower())
    if not toks:
        return vec, 0
    if len(toks) > 2500:
        toks = toks[:2500]
    n_uniq = len(set(toks))
    prev = ""
    for w in toks:
        h1 = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest(), "little") % dim
        vec[h1] += 1.0
        if prev:
            bg = f"{prev}_{w}"
            h2 = int.from_bytes(hashlib.blake2b(bg.encode("utf-8"), digest_size=4).digest(), "little") % dim
            vec[h2] += 0.7
        prev = w
    np.log1p(vec, out=vec)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec, n_uniq


def dedup_near_duplicate_sessions(
    sessions: list[Any],
    *,
    max_cosine: float = DEFAULT_DEDUP_COSINE,
    min_unique_words: int = 25,
) -> tuple[list[Any], int]:
    """Collapse exact and near-duplicate sessions on CPU while preserving priority order and marathon siblings.

    Drops exact text clones unconditionally and drops fuzzy near-duplicates (cosine >= ``max_cosine``)
    for rich sessions (>= ``min_unique_words`` unique tokens) from different ``session_id``s.
    Returns ``(kept_sessions, dropped_count)``.
    """
    if max_cosine <= 0.0 or max_cosine >= 1.0 or len(sessions) <= 1:
        return list(sessions), 0

    import numpy as np

    kept: list[Any] = []
    kept_vecs: list[np.ndarray] = []
    kept_sids: set[str] = set()
    kept_hashes: set[str] = set()
    dropped = 0
    thresh = float(max_cosine)

    for seg in sessions:
        sid = getattr(seg, "session_id", None)
        if sid is not None and sid in kept_sids:
            kept.append(seg)
            continue
        txt = _session_visible_text(getattr(seg, "messages", []))
        thash = hashlib.sha256(txt.encode("utf-8")).hexdigest() if txt else ""
        if thash and thash in kept_hashes:
            dropped += 1
            continue
        vec, n_uniq = _hashed_tfidf_vec(txt)
        is_dup = False
        if n_uniq >= min_unique_words and kept_vecs and float(np.dot(vec, vec)) > 0.5:
            mat = np.stack(kept_vecs, axis=0)
            sims = mat @ vec
            if float(sims.max()) >= thresh:
                is_dup = True
        if is_dup:
            dropped += 1
            continue
        kept.append(seg)
        if thash:
            kept_hashes.add(thash)
        if n_uniq >= min_unique_words:
            kept_vecs.append(vec)
        if sid is not None:
            kept_sids.add(sid)

    return kept, dropped


_CODE_EXTS: frozenset[str] = frozenset({
    ".py", ".rs", ".zig", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".cuh", ".metal",
    ".ts", ".tsx", ".js", ".jsx", ".go", ".java", ".kt", ".swift", ".rb", ".sh", ".sql",
    ".toml", ".yaml", ".yml", ".cmake", ".mk",
})
_IGNORE_DIRS: frozenset[str] = frozenset({
    ".git", ".hg", ".svn", "node_modules", "target", "build", "dist", "out",
    "__pycache__", ".venv", "venv", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "vendor", "third_party", "zig-cache", "zig-out", ".next", ".turbo",
})


def resolve_canonical_git_root(cwd: str | "Any") -> "Any":
    """Walk up from ``cwd`` to find its canonical git repository root, collapsing git worktrees."""
    from pathlib import Path

    try:
        cur = Path(str(cwd)).expanduser().resolve()
    except OSError:
        return None
    if cur.is_file():
        cur = cur.parent
    if not cur.is_dir():
        return None
    for parent in (cur, *cur.parents):
        dot_git = parent / ".git"
        if dot_git.is_dir():
            return parent
        if dot_git.is_file():
            try:
                raw = dot_git.read_text(encoding="utf-8", errors="replace").strip()
                if raw.lower().startswith("gitdir:"):
                    gpath = Path(raw.split(":", 1)[1].strip())
                    if not gpath.is_absolute():
                        gpath = (parent / gpath).resolve()
                    else:
                        gpath = gpath.resolve()
                    # Linked worktree: <main_repo>/.git/worktrees/<name>
                    parts = list(gpath.parts)
                    for i in range(len(parts) - 2, 0, -1):
                        if parts[i] == ".git" and i + 1 < len(parts) and parts[i + 1] == "worktrees":
                            return Path(*parts[:i])
                    return parent
            except OSError:
                return parent
    return None


def collect_active_repo_code_chunks(
    cwds: list[str],
    *,
    max_tokens: int,
    redact: bool = True,
    chunk_chars: int = 8000,
    max_line_len: int = 400,
    max_file_bytes: int = 256_000,
) -> list[dict[str, Any]]:
    """Collect clean, worktree-collapsed source code chunks from active repos discovered in session ``cwd``s."""
    import os
    from pathlib import Path

    if max_tokens <= 0 or not cwds:
        return []

    roots: list[Path] = []
    seen_roots: set[Path] = set()
    for raw_c in cwds:
        if not raw_c:
            continue
        r = resolve_canonical_git_root(raw_c)
        if r is not None and r not in seen_roots:
            seen_roots.add(r)
            roots.append(r)
    if not roots:
        return []

    # Round-robin across canonical repos (newest-modified code files first)
    repo_files: list[list[tuple[float, Path, Path]]] = []
    for r in roots:
        files_r: list[tuple[float, Path, Path]] = []
        for dirpath, dirnames, filenames in os.walk(r):
            dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS and not d.startswith("."))
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                if fp.suffix.lower() not in _CODE_EXTS:
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if st.st_size < 200 or st.st_size > max_file_bytes:
                    continue
                files_r.append((float(st.st_mtime), r, fp))
        files_r.sort(key=lambda t: (-t[0], str(t[2])))
        if files_r:
            repo_files.append(files_r)

    out: list[dict[str, Any]] = []
    used_toks = 0
    idxs = [0] * len(repo_files)
    active = list(range(len(repo_files)))

    while active and used_toks < max_tokens:
        next_active: list[int] = []
        for ri in active:
            if used_toks >= max_tokens:
                break
            flist = repo_files[ri]
            while idxs[ri] < len(flist) and used_toks < max_tokens:
                mtime, root_p, fp = flist[idxs[ri]]
                idxs[ri] += 1
                try:
                    raw = fp.read_text(encoding="utf-8", errors="strict")
                except (OSError, UnicodeDecodeError):
                    continue
                if "\x00" in raw:
                    continue
                lines = raw.splitlines()
                if not lines or any(len(ln) > max_line_len for ln in lines[:200]):
                    continue
                text = raw[:chunk_chars].strip()
                if len(text) < 200:
                    continue
                n_red = 0
                if redact:
                    text, n_red = redact_secrets(text)
                rel = str(fp.relative_to(root_p))
                proj = root_p.name
                est_tok = max(1, len(text) // 4)
                sid = f"repo_{hashlib.sha256(f'{proj}\0{rel}'.encode('utf-8')).hexdigest()[:16]}"
                out.append({
                    "category": "code",
                    "source": "local_repo",
                    "project": proj,
                    "session_id": sid,
                    "timestamp": int(round(mtime)),
                    "secrets_redacted": n_red,
                    "estimated_tokens": est_tok,
                    "messages": [
                        {"role": "user", "content": f"Show the source file `{rel}` from project `{proj}`."},
                        {"role": "assistant", "content": f"```{fp.suffix.lstrip('.')}\n{text}\n```"},
                    ],
                })
                used_toks += est_tok
                break
            if idxs[ri] < len(flist):
                next_active.append(ri)
        active = next_active

    return out
