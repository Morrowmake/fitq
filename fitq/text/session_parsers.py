# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Native session parsers for Claude, Codex, Antigravity, Pi, OhMyPi, OpenCode, and generic chat JSONL."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any
from urllib.parse import unquote
import zlib

from fitq.text.session_hygiene import (
    BINARY_OMITTED_TOKEN,
    DEFAULT_MAX_SYSTEM_CHARS,
    DEFAULT_MAX_TOOL_CHARS,
    IMAGE_OMITTED_TOKEN,
    canonicalize_tool_arguments,
    dedup_and_cap_system_prompt,
    estimate_messages_tokens,
    flatten_content_blocks,
    message_char_count,
    normalize_openai_tool_schema,
    redact_json_value,
    redact_secrets,
    repair_tool_turn_sequence,
    scrub_base64_and_images,
    slice_marathon_messages,
    strip_foreign_thinking,
    strip_terminal_noise,
    synthesize_tool_schemas_from_messages,
    trim_tool_result,
)

_T3_INSTRUCTIONS_RE = re.compile(r"<t3_code_instructions>[\s\S]*?</t3_code_instructions>", re.IGNORECASE)
_T3_RUNTIME_INFO_RE = re.compile(r"<runtime_info>[\s\S]*?</runtime_info>", re.IGNORECASE)
_T3_ADDITIONAL_META_RE = re.compile(r"<ADDITIONAL_METADATA>[\s\S]*?</ADDITIONAL_METADATA>", re.IGNORECASE)
_USER_REQ_TAG_RE = re.compile(r"</?USER_REQUEST>", re.IGNORECASE)
_AG_SYS_MSG_CONTENT_RE = re.compile(
    r"\[Message\][^\n]*?\bcontent=(.+)",
    re.DOTALL,
)
_AG_SYS_NOISE_PREFIXES = (
    "Task id ",
    "Tool execution was canceled",
    "Background task ",
)


def _clean_antigravity_user_text(txt: str) -> str:
    """Strip repeated harness wrapper blocks (e.g. T3 instructions/runtime metadata) from Antigravity user turns."""
    if not txt:
        return txt
    out = _T3_INSTRUCTIONS_RE.sub("", txt)
    out = _T3_RUNTIME_INFO_RE.sub("", out)
    out = _T3_ADDITIONAL_META_RE.sub("", out)
    out = _USER_REQ_TAG_RE.sub("", out)
    return out.strip()


def _extract_antigravity_system_task(txt: str) -> str | None:
    """Extract an opening subagent task brief from an Antigravity ``SYSTEM_MESSAGE`` ``[Message] ... content=...`` block."""
    if not txt or "[Message]" not in txt or "content=" not in txt:
        return None
    m = _AG_SYS_MSG_CONTENT_RE.search(txt)
    if not m:
        return None
    body = m.group(1)
    body = re.sub(r"</SYSTEM_MESSAGE>\s*$", "", body, flags=re.IGNORECASE).strip()
    if len(body) < 20:
        return None
    if any(body.startswith(pfx) for pfx in _AG_SYS_NOISE_PREFIXES):
        return None
    return body

_WORKSPACE_URI_RE = re.compile(r"file://(/[^\s\"'<>}\]]+)")
_ACTIVE_WORKSPACES_RE = re.compile(
    r"(?:Active Workspaces|Command Working Directory)\s*:\s*(?:\n\s*-\s*)?(/[^\s\"'<>}\]]+)",
    re.IGNORECASE,
)
_SLUG_HOME_PREFIX_RE = re.compile(
    r"^-+(?:Users|home)-[^-]+-(?:Projects|projects|Code|code|Repos|repos|Work|work|src|dev)-",
)
_SLUG_SIMPLE_PREFIX_RE = re.compile(r"^-+(?:Users|home)-[^-]+-|^-+workspace-")


def normalize_workspace_uri(raw: str | None) -> str | None:
    """Normalize a workspace path or ``file://`` URI into a clean path string."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s.startswith("file://"):
        s = unquote(s[len("file://"):])
        # Windows-style file:///C:/...
        if len(s) >= 3 and s[0] == "/" and s[2] == ":":
            s = s[1:]
    s = s.rstrip("/\\")
    return s or "/"


def project_name_from_slug(slug: str | None) -> str | None:
    """Extract a clean human-readable project name from an encoded directory slug."""
    if not isinstance(slug, str):
        return None
    s = slug.strip()
    if not s:
        return None
    cleaned = _SLUG_HOME_PREFIX_RE.sub("", s)
    if cleaned == s:
        cleaned = _SLUG_SIMPLE_PREFIX_RE.sub("", s)
    cleaned = cleaned.strip("-").strip()
    if not cleaned:
        cleaned = s.strip("-")
    return cleaned or None


def project_name_from_cwd(cwd: str | None) -> str | None:
    """Extract a concise display project name from a workspace/cwd path."""
    norm = normalize_workspace_uri(cwd)
    if not norm:
        return None
    parts = [p for p in norm.replace("\\", "/").split("/") if p]
    if not parts:
        return norm
    return parts[-1]


def extract_encoded_project_slug(path: Path, harness: str) -> tuple[str | None, bool]:
    """Extract ``(raw_slug, is_unambiguous_encoded_cwd_dir)`` from a session file's path.

    Returns ``is_unambiguous_encoded_cwd_dir=True`` only when the harness guarantees the
    directory name encodes the session's ``cwd`` (Claude ``projects/-...`` or Pi/OMP
    ``sessions/--...--``).
    """
    parts = path.parts
    low_parts = [p.lower() for p in parts]
    if harness == "claude":
        for i in range(len(low_parts) - 2, -1, -1):
            if low_parts[i] == "projects" and i + 1 < len(parts) - 1:
                slug = parts[i + 1]
                return slug, slug.startswith("-")
    if harness in ("pi", "omp"):
        for i in range(len(low_parts) - 2, -1, -1):
            if low_parts[i] == "sessions" and i + 1 < len(parts) - 1:
                slug = parts[i + 1]
                return slug, (slug.startswith("--") and slug.endswith("--") and len(slug) > 4)
    return None, False


def infer_project_hint_from_path(path: Path, harness: str) -> str:
    """Fast metadata-only project bucket name inferred solely from path structure."""
    slug, _ = extract_encoded_project_slug(path, harness)
    if slug:
        return project_name_from_slug(slug) or slug
    if harness in ("codex", "antigravity", "opencode"):
        return f"_{harness}"
    parent_name = path.parent.name.strip()
    return parent_name or f"_{harness}"


def recompute_tool_counts(messages: list[dict[str, Any]]) -> dict[str, int]:
    """Count tool calls across normalized messages."""
    tcounts: Counter[str] = Counter()
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    tcounts[str(fn["name"])] += 1
    return dict(tcounts)


@dataclass
class ParsedSession:
    """Single normalized conversation segment ready for FITQ calibration or personal ingestion."""

    source: str
    origin_path: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    category: str = "agentic"
    timestamp: float | None = None
    cwd: str | None = None
    project: str | None = None
    session_id: str | None = None
    slice_index: int = 0
    repaired_turns: int = 0
    secrets_redacted: int = 0
    truncated_tool_results: int = 0
    omitted_images: int = 0
    tool_counts: dict[str, int] = field(default_factory=dict)

    def char_count(self) -> int:
        return sum(message_char_count(m) for m in self.messages)

    def estimated_tokens(self) -> int:
        return estimate_messages_tokens(self.messages)

    def to_jsonl_record(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "category": self.category,
            "source": self.source,
            "messages": self.messages,
        }
        if self.session_id:
            rec["session_id"] = self.session_id
        if self.slice_index > 0:
            rec["slice_index"] = int(self.slice_index)
        if self.project:
            rec["project"] = self.project
        if self.timestamp is not None and self.timestamp > 0:
            rec["timestamp"] = int(round(float(self.timestamp)))
        if self.tools:
            rec["tools"] = self.tools
        return rec


def slice_parsed_session(seg: ParsedSession, max_session_tokens: int) -> tuple[list[ParsedSession], bool]:
    """Apply early+late marathon slicing to a ``ParsedSession`` if it exceeds ``max_session_tokens``."""
    sliced_msgs, was_sliced = slice_marathon_messages(seg.messages, max_session_tokens)
    if not was_sliced:
        return [seg], False
    out: list[ParsedSession] = []
    for idx, msgs in enumerate(sliced_msgs):
        out.append(
            ParsedSession(
                source=seg.source,
                origin_path=seg.origin_path,
                messages=msgs,
                tools=list(seg.tools),
                category=seg.category,
                timestamp=seg.timestamp,
                cwd=seg.cwd,
                project=seg.project,
                session_id=seg.session_id,
                slice_index=idx,
                repaired_turns=seg.repaired_turns if idx == 0 else 0,
                secrets_redacted=seg.secrets_redacted if idx == 0 else 0,
                truncated_tool_results=seg.truncated_tool_results if idx == 0 else 0,
                omitted_images=seg.omitted_images if idx == 0 else 0,
                tool_counts=recompute_tool_counts(msgs),
            )
        )
    return out, True


def open_text_ro(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def read_jsonl_tolerant(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read JSONL tolerating truncated or corrupted lines; returns ``(rows, corrupt_line_count)``."""
    rows: list[dict[str, Any]] = []
    corrupt = 0
    try:
        with open_text_ro(path) as f:
            for raw_line in f:
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    corrupt += 1
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
                else:
                    corrupt += 1
    except (OSError, EOFError, zlib.error, gzip.BadGzipFile):
        corrupt += 1
    return rows, corrupt


def finalize_segment(
    raw_messages: list[dict[str, Any]],
    raw_tools: list[dict[str, Any]],
    *,
    source: str,
    origin_path: str,
    timestamp: float | None,
    cwd: str | None = None,
    project: str | None = None,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    max_system_chars: int = DEFAULT_MAX_SYSTEM_CHARS,
    redact: bool = True,
    seen_system_blocks: dict[str, int] | None = None,
    category: str = "agentic",
    session_id: str | None = None,
    prior_omitted_images: int = 0,
) -> ParsedSession | None:
    """Apply full hygiene pipeline to one raw message list and return a ``ParsedSession`` or ``None``."""
    cleaned: list[dict[str, Any]] = []
    n_redacted = 0
    n_truncated = 0
    n_omitted_img = max(0, int(prior_omitted_images))

    for m in raw_messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").strip().lower()
        if role not in ("system", "user", "assistant", "tool"):
            continue

        content_raw = m.get("content", "")
        if isinstance(content_raw, list):
            txt, _n_img = flatten_content_blocks(content_raw)
        elif isinstance(content_raw, str):
            txt, _n_img = scrub_base64_and_images(content_raw)
        elif content_raw is None:
            txt, _n_img = "", 0
        else:
            txt, _n_img = scrub_base64_and_images(str(content_raw))
        n_omitted_img += _n_img

        if role == "assistant":
            txt = strip_foreign_thinking(txt)

        if role == "tool":
            txt = strip_terminal_noise(txt)
            txt, was_trunc = trim_tool_result(txt, max_chars=max_tool_chars)
            if was_trunc:
                n_truncated += 1

        if redact and txt:
            txt, c_red = redact_secrets(txt)
            n_redacted += c_red

        if role == "system":
            txt = dedup_and_cap_system_prompt(txt, seen_system_blocks, max_chars=max_system_chars)
            if txt:
                cleaned.append({"role": "system", "content": txt})
            continue

        entry: dict[str, Any] = {"role": role, "content": txt}

        if role == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            tcs_norm: list[dict[str, Any]] = []
            for idx_c, tc in enumerate(m["tool_calls"]):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fname = str(fn.get("name") or tc.get("name") or "").strip()
                if not fname:
                    continue
                cid = str(tc.get("id") or f"call_{len(cleaned)}_{idx_c + 1}").strip()
                raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments", tc.get("input", {}))
                args_str, c_red, c_img = canonicalize_tool_arguments(raw_args, redact=redact)
                n_redacted += c_red
                n_omitted_img += c_img
                tcs_norm.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": fname, "arguments": args_str},
                })
            if tcs_norm:
                entry["tool_calls"] = tcs_norm

        if role == "tool":
            entry["tool_call_id"] = str(m.get("tool_call_id") or "").strip()
            tname = m.get("name")
            if isinstance(tname, str) and tname.strip():
                entry["name"] = tname.strip()

        cleaned.append(entry)

    repaired_msgs, repaired_turns = repair_tool_turn_sequence(cleaned)

    has_asst = any(
        m.get("role") == "assistant" and (str(m.get("content") or "").strip() or m.get("tool_calls"))
        for m in repaired_msgs
    )
    if not has_asst:
        return None

    tcounts = recompute_tool_counts(repaired_msgs)

    norm_tools = normalize_openai_tool_schema(raw_tools)
    if not norm_tools and tcounts:
        norm_tools = synthesize_tool_schemas_from_messages(repaired_msgs)
    if redact and norm_tools:
        for t in norm_tools:
            fn = t.get("function")
            if isinstance(fn, dict):
                if isinstance(fn.get("description"), str):
                    fn["description"], c_red = redact_secrets(fn["description"])
                    n_redacted += c_red
                if "parameters" in fn and fn["parameters"] is not None:
                    fn["parameters"], c_red = redact_json_value(fn["parameters"])
                    n_redacted += c_red

    norm_cwd = normalize_workspace_uri(cwd)
    eff_project = (project.strip() if isinstance(project, str) and project.strip() else None) or project_name_from_cwd(norm_cwd)
    eff_sid = (
        session_id.strip()
        if isinstance(session_id, str) and session_id.strip()
        else f"{source}_{hashlib.sha256(f'{source}\0{origin_path}'.encode('utf-8')).hexdigest()[:16]}"
    )

    return ParsedSession(
        source=source,
        origin_path=origin_path,
        messages=repaired_msgs,
        tools=norm_tools,
        category=category,
        timestamp=timestamp,
        cwd=norm_cwd,
        project=eff_project,
        session_id=eff_sid,
        slice_index=0,
        repaired_turns=repaired_turns,
        secrets_redacted=n_redacted,
        truncated_tool_results=n_truncated,
        omitted_images=n_omitted_img,
        tool_counts=tcounts,
    )


# ---------------------------------------------------------------------------
# 1. Claude (CLI + Desktop ~/.claude/projects/**/*.jsonl + conversations.json)
# ---------------------------------------------------------------------------
def _is_claude_compact_boundary(obj: dict[str, Any]) -> bool:
    otype = obj.get("type")
    if otype == "compact_boundary":
        return True
    if otype == "system" and str(obj.get("subtype") or "").lower() == "compact_boundary":
        return True
    return False


def _resolve_claude_active_rows(rows: list[dict[str, Any]], *, is_subagent: bool) -> list[dict[str, Any]]:
    """Resolve active ``parentUuid`` chain(s), discarding abandoned rewind branches."""
    filtered = [obj for obj in rows if is_subagent or not obj.get("isSidechain")]
    conv_types = {"user", "assistant", "system", "compact_boundary"}
    by_uuid: dict[str, tuple[int, dict[str, Any]]] = {}
    ordered_uuids: list[str] = []
    for idx, obj in enumerate(filtered):
        u = obj.get("uuid")
        if isinstance(u, str) and u:
            by_uuid[u] = (idx, obj)
            ordered_uuids.append(u)

    if not by_uuid:
        return filtered

    root_cache: dict[str, str] = {}

    def _find_root(u: str) -> str:
        if u in root_cache:
            return root_cache[u]
        seen: set[str] = set()
        cur = u
        while cur not in seen:
            seen.add(cur)
            pu = by_uuid[cur][1].get("parentUuid")
            if isinstance(pu, str) and pu in by_uuid:
                cur = pu
            else:
                break
        for node in seen:
            root_cache[node] = cur
        return cur

    comp_best_leaf: dict[str, tuple[int, str]] = {}
    comp_root_idx: dict[str, int] = {}
    for u in ordered_uuids:
        idx, obj = by_uuid[u]
        r = _find_root(u)
        if r not in comp_root_idx or by_uuid[r][0] < comp_root_idx[r]:
            comp_root_idx[r] = by_uuid[r][0]
        if obj.get("type") in conv_types:
            prev = comp_best_leaf.get(r)
            if prev is None or idx >= prev[0]:
                comp_best_leaf[r] = (idx, u)

    if not comp_best_leaf:
        return filtered

    active_rows: list[dict[str, Any]] = [
        obj for obj in filtered if obj.get("type") == "api-request-shape" and not obj.get("uuid")
    ]
    for r in sorted(comp_best_leaf.keys(), key=lambda rk: comp_root_idx.get(rk, 0)):
        _leaf_idx, leaf_u = comp_best_leaf[r]
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        cur: str | None = leaf_u
        while cur and cur in by_uuid and cur not in seen:
            seen.add(cur)
            chain.append(by_uuid[cur][1])
            pu = by_uuid[cur][1].get("parentUuid")
            cur = pu if isinstance(pu, str) and pu in by_uuid else None
        chain.reverse()
        active_rows.extend(chain)
    return active_rows


def parse_claude_jsonl(
    path: Path,
    *,
    max_tool_chars: int,
    max_system_chars: int,
    redact: bool,
    seen_system_blocks: dict[str, int] | None,
) -> tuple[list[ParsedSession], int]:
    rows, corrupt = read_jsonl_tolerant(path)
    if not rows:
        return [], corrupt

    is_subagent = "subagents" in [p.lower() for p in path.parts]
    active = _resolve_claude_active_rows(rows, is_subagent=is_subagent)

    global_system = ""
    global_sys_omitted = 0
    global_tools: list[dict[str, Any]] = []
    session_cwd: str | None = None
    for obj in rows:
        if not session_cwd and isinstance(obj.get("cwd"), str) and obj["cwd"].strip():
            session_cwd = obj["cwd"].strip()
        if obj.get("type") == "api-request-shape":
            sh = obj.get("shape") or {}
            if isinstance(sh, dict):
                if not global_system and sh.get("system"):
                    global_system, global_sys_omitted = flatten_content_blocks(sh.get("system"))
                if not global_tools and isinstance(sh.get("tools"), list):
                    global_tools = list(sh["tools"])
        if global_system and global_tools and session_cwd:
            break

    claude_slug, _ = extract_encoded_project_slug(path, "claude")
    claude_project = project_name_from_cwd(session_cwd) or project_name_from_slug(claude_slug)

    segments_raw: list[list[dict[str, Any]]] = [[]]
    for obj in active:
        if _is_claude_compact_boundary(obj):
            if segments_raw[-1]:
                segments_raw.append([])
            continue
        segments_raw[-1].append(obj)

    mtime = path.stat().st_mtime if path.exists() else None
    sessions: list[ParsedSession] = []

    for seg in segments_raw:
        if not seg:
            continue
        msgs: list[dict[str, Any]] = []
        seg_omitted_img = global_sys_omitted
        if global_system.strip():
            msgs.append({"role": "system", "content": global_system.strip()})

        cur_asst_id: str | None = None
        cur_asst_texts: list[str] = []
        cur_asst_calls: list[dict[str, Any]] = []

        def _flush_asst() -> None:
            nonlocal cur_asst_id, cur_asst_texts, cur_asst_calls
            if cur_asst_texts or cur_asst_calls:
                am: dict[str, Any] = {"role": "assistant", "content": "\n".join(cur_asst_texts).strip()}
                if cur_asst_calls:
                    am["tool_calls"] = list(cur_asst_calls)
                msgs.append(am)
            cur_asst_id = None
            cur_asst_texts = []
            cur_asst_calls = []

        for obj in seg:
            otype = obj.get("type")
            if otype == "system":
                raw_sys = obj.get("content")
                if raw_sys is None and isinstance(obj.get("message"), dict):
                    raw_sys = obj["message"].get("content")
                stxt, _n_i = flatten_content_blocks(raw_sys)
                seg_omitted_img += _n_i
                if stxt.strip():
                    msgs.append({"role": "system", "content": stxt.strip()})
                continue

            if otype == "assistant":
                m = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                mid = str(m.get("id") or "")
                if cur_asst_id is not None and mid and mid != cur_asst_id:
                    _flush_asst()
                if mid:
                    cur_asst_id = mid
                c = m.get("content")
                if isinstance(c, str) and c.strip():
                    cur_asst_texts.append(c.strip())
                elif isinstance(c, list):
                    for blk in c:
                        if not isinstance(blk, dict):
                            continue
                        btype = str(blk.get("type") or "").strip().lower()
                        if btype in ("thinking", "redacted_thinking", "reasoning"):
                            continue
                        if btype == "text":
                            t = blk.get("text")
                            if isinstance(t, str) and t.strip():
                                cur_asst_texts.append(t.strip())
                        elif btype in ("image", "image_url"):
                            cur_asst_texts.append(IMAGE_OMITTED_TOKEN)
                            seg_omitted_img += 1
                        elif btype in ("tool_use", "server_tool_use"):
                            tid = str(blk.get("id") or f"call_{len(cur_asst_calls) + 1:04d}")
                            tname = str(blk.get("name") or "").strip()
                            tinp = blk.get("input", {})
                            if tname:
                                cur_asst_calls.append({
                                    "id": tid,
                                    "type": "function",
                                    "function": {"name": tname, "arguments": tinp},
                                })
                continue

            if otype == "user":
                _flush_asst()
                m = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                c = m.get("content")
                if isinstance(c, str):
                    if c.strip():
                        msgs.append({"role": "user", "content": c.strip()})
                elif isinstance(c, list):
                    user_texts: list[str] = []
                    for blk in c:
                        if isinstance(blk, str) and blk.strip():
                            user_texts.append(blk.strip())
                        elif isinstance(blk, dict):
                            btype = str(blk.get("type") or "").strip().lower()
                            if btype == "tool_result":
                                tid = str(blk.get("tool_use_id") or "")
                                rc, _n_i = flatten_content_blocks(blk.get("content"))
                                seg_omitted_img += _n_i
                                msgs.append({
                                    "role": "tool",
                                    "tool_call_id": tid,
                                    "content": rc,
                                })
                            elif btype in ("image", "image_url", "document"):
                                user_texts.append(IMAGE_OMITTED_TOKEN)
                                seg_omitted_img += 1
                            elif btype == "text":
                                t = blk.get("text")
                                if isinstance(t, str) and t.strip():
                                    user_texts.append(t.strip())
                    if user_texts:
                        msgs.append({"role": "user", "content": "\n".join(user_texts)})
                continue

        _flush_asst()
        ps = finalize_segment(
            msgs,
            global_tools,
            source="claude",
            origin_path=str(path),
            timestamp=mtime,
            cwd=session_cwd,
            project=claude_project,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
            prior_omitted_images=seg_omitted_img,
        )
        if ps is not None:
            sessions.append(ps)

    return sessions, corrupt


def parse_claude_export_json(
    path: Path,
    *,
    max_tool_chars: int,
    max_system_chars: int,
    redact: bool,
    seen_system_blocks: dict[str, int] | None,
) -> tuple[list[ParsedSession], int]:
    """Parse Claude.ai / Claude Desktop ``conversations.json`` export (``chat_messages[]``)."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:
        return [], 1

    convs = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
    mtime = path.stat().st_mtime if path.exists() else None
    sessions: list[ParsedSession] = []

    for conv in convs:
        if not isinstance(conv, dict):
            continue
        chat_msgs = conv.get("chat_messages")
        if not isinstance(chat_msgs, list) or not chat_msgs:
            continue
        msgs: list[dict[str, Any]] = []
        conv_omitted_img = 0
        for cm in chat_msgs:
            if not isinstance(cm, dict):
                continue
            sender = str(cm.get("sender") or cm.get("role") or "").strip().lower()
            role = "user" if sender in ("human", "user") else ("assistant" if sender in ("assistant", "model") else "")
            if not role:
                continue
            cblocks = cm.get("content")
            if isinstance(cblocks, list) and cblocks:
                if role == "assistant":
                    tparts: list[str] = []
                    tcalls: list[dict[str, Any]] = []
                    tresults: list[dict[str, Any]] = []
                    for blk in cblocks:
                        if not isinstance(blk, dict):
                            continue
                        bt = str(blk.get("type") or "").strip().lower()
                        if bt in ("thinking", "redacted_thinking", "reasoning"):
                            continue
                        if bt == "text":
                            t = blk.get("text")
                            if isinstance(t, str) and t.strip():
                                tparts.append(t.strip())
                        elif bt in ("image", "image_url"):
                            tparts.append(IMAGE_OMITTED_TOKEN)
                            conv_omitted_img += 1
                        elif bt in ("tool_use", "server_tool_use"):
                            tid = str(blk.get("id") or f"call_{len(tcalls) + 1:04d}")
                            tname = str(blk.get("name") or "").strip()
                            if tname:
                                tcalls.append({
                                    "id": tid,
                                    "type": "function",
                                    "function": {"name": tname, "arguments": blk.get("input", {})},
                                })
                        elif bt == "tool_result":
                            tid = str(blk.get("tool_use_id") or "")
                            rc, _n_i = flatten_content_blocks(blk.get("content"))
                            conv_omitted_img += _n_i
                            tresults.append({"role": "tool", "tool_call_id": tid, "content": rc})
                    am: dict[str, Any] = {"role": "assistant", "content": "\n".join(tparts).strip()}
                    if tcalls:
                        am["tool_calls"] = tcalls
                    if am["content"] or tcalls:
                        msgs.append(am)
                    msgs.extend(tresults)
                else:
                    utxt, _n_i = flatten_content_blocks(cblocks)
                    conv_omitted_img += _n_i
                    if utxt:
                        msgs.append({"role": "user", "content": utxt})
            else:
                txt = str(cm.get("text") or "").strip()
                if txt:
                    msgs.append({"role": role, "content": txt})

        conv_cwd = conv.get("cwd") if isinstance(conv.get("cwd"), str) else None
        conv_proj = (
            conv.get("project_name")
            if isinstance(conv.get("project_name"), str)
            else (conv.get("project") if isinstance(conv.get("project"), str) else None)
        )
        ps = finalize_segment(
            msgs,
            [],
            source="claude",
            origin_path=str(path),
            timestamp=mtime,
            cwd=conv_cwd,
            project=conv_proj,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
            prior_omitted_images=conv_omitted_img,
        )
        if ps is not None:
            sessions.append(ps)
    return sessions, 0


# ---------------------------------------------------------------------------
# 2. Codex (CLI + Desktop rollout JSONL)
# ---------------------------------------------------------------------------
def parse_codex_jsonl(
    path: Path,
    *,
    max_tool_chars: int,
    max_system_chars: int,
    redact: bool,
    seen_system_blocks: dict[str, int] | None,
) -> tuple[list[ParsedSession], int]:
    rows, corrupt = read_jsonl_tolerant(path)
    if not rows:
        return [], corrupt

    has_response_messages = any(
        obj.get("type") == "response_item"
        and isinstance(obj.get("payload"), dict)
        and obj["payload"].get("type") == "message"
        for obj in rows
    )

    system_parts: list[str] = []
    sys_omitted_img = 0
    session_cwd: str | None = None
    segments_msgs: list[list[dict[str, Any]]] = [[]]
    segments_omitted: list[int] = [0]
    cur_asst_texts: list[str] = []
    cur_asst_calls: list[dict[str, Any]] = []

    def _flush_asst() -> None:
        nonlocal cur_asst_texts, cur_asst_calls
        if cur_asst_texts or cur_asst_calls:
            am: dict[str, Any] = {"role": "assistant", "content": "\n".join(cur_asst_texts).strip()}
            if cur_asst_calls:
                am["tool_calls"] = list(cur_asst_calls)
            segments_msgs[-1].append(am)
        cur_asst_texts = []
        cur_asst_calls = []

    for obj in rows:
        otype = obj.get("type")
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}

        if otype == "session_meta":
            if not session_cwd and isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                session_cwd = payload["cwd"].strip()
            bi = payload.get("base_instructions")
            if isinstance(bi, dict) and isinstance(bi.get("text"), str) and bi["text"].strip():
                system_parts.append(bi["text"].strip())
            elif isinstance(bi, str) and bi.strip():
                system_parts.append(bi.strip())
            continue

        if otype == "turn_context":
            if not session_cwd and isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                session_cwd = payload["cwd"].strip()
            continue

        if otype == "compacted" or (otype == "event_msg" and payload.get("type") in ("context_compacted", "compacted")):
            _flush_asst()
            if segments_msgs[-1]:
                segments_msgs.append([])
                segments_omitted.append(0)
            continue

        if otype == "event_msg":
            etype = str(payload.get("type") or "").strip().lower()
            if etype in ("agent_reasoning", "reasoning"):
                continue
            if not has_response_messages:
                if etype == "user_message":
                    _flush_asst()
                    txt = str(payload.get("message") or payload.get("text") or "").strip()
                    if txt:
                        segments_msgs[-1].append({"role": "user", "content": txt})
                elif etype == "agent_message":
                    txt = str(payload.get("message") or payload.get("text") or "").strip()
                    if txt:
                        cur_asst_texts.append(txt)
            continue

        if otype != "response_item":
            continue

        ptype = str(payload.get("type") or "").strip().lower()
        if ptype == "reasoning":
            continue

        if ptype == "message":
            role = str(payload.get("role") or "").strip().lower()
            txt, _n_i = flatten_content_blocks(payload.get("content"))
            if role in ("developer", "system"):
                sys_omitted_img += _n_i
                if txt:
                    system_parts.append(txt)
            elif role == "user":
                _flush_asst()
                segments_omitted[-1] += _n_i
                if txt:
                    segments_msgs[-1].append({"role": "user", "content": txt})
            elif role == "assistant":
                segments_omitted[-1] += _n_i
                if txt:
                    cur_asst_texts.append(txt)
            continue

        if ptype == "function_call":
            cid = str(payload.get("call_id") or payload.get("id") or f"call_{len(cur_asst_calls) + 1:04d}")
            name = str(payload.get("name") or "").strip()
            args = payload.get("arguments", "{}")
            if name:
                cur_asst_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                })
            continue

        if ptype == "custom_tool_call":
            cid = str(payload.get("call_id") or payload.get("id") or f"call_{len(cur_asst_calls) + 1:04d}")
            name = str(payload.get("name") or "").strip()
            inp = payload.get("input", "")
            if name:
                cur_asst_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": inp},
                })
            continue

        if ptype in ("function_call_output", "custom_tool_call_output"):
            _flush_asst()
            cid = str(payload.get("call_id") or payload.get("id") or "")
            out_val = payload.get("output", "")
            if isinstance(out_val, list):
                out_str, _n_i = flatten_content_blocks(out_val)
                segments_omitted[-1] += _n_i
            elif isinstance(out_val, str):
                out_str = out_val
            else:
                out_str = json.dumps(out_val, ensure_ascii=False)
            segments_msgs[-1].append({
                "role": "tool",
                "tool_call_id": cid,
                "content": out_str,
            })
            continue

    _flush_asst()

    mtime = path.stat().st_mtime if path.exists() else None
    sys_joined = "\n\n".join(system_parts).strip()
    sessions: list[ParsedSession] = []
    for seg_msgs, seg_om in zip(segments_msgs, segments_omitted):
        if not seg_msgs:
            continue
        full_msgs = ([{"role": "system", "content": sys_joined}] if sys_joined else []) + seg_msgs
        ps = finalize_segment(
            full_msgs,
            [],
            source="codex",
            origin_path=str(path),
            timestamp=mtime,
            cwd=session_cwd,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
            prior_omitted_images=sys_omitted_img + seg_om,
        )
        if ps is not None:
            sessions.append(ps)
    return sessions, corrupt


# ---------------------------------------------------------------------------
# 3. Antigravity (CLI + Desktop transcript.jsonl / transcript_full.jsonl)
# ---------------------------------------------------------------------------
def parse_antigravity_jsonl(
    path: Path,
    *,
    max_tool_chars: int,
    max_system_chars: int,
    redact: bool,
    seen_system_blocks: dict[str, int] | None,
) -> tuple[list[ParsedSession], int]:
    """Parse Antigravity transcript JSONL (skipping SYSTEM/CHECKPOINT/ERROR/thinking metadata)."""
    rows, corrupt = read_jsonl_tolerant(path)
    if not rows:
        return [], corrupt

    msgs: list[dict[str, Any]] = []
    ag_omitted_img = 0
    # Queue of (call_id, tool_name) awaiting matching tool output steps
    pending_calls: list[tuple[str, str]] = []
    session_cwd: str | None = None

    def _extract_ag_workspace(obj: dict[str, Any]) -> str | None:
        for k in ("cwd", "workspace_uri", "workspaceUri", "workspace", "workspace_path"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                return normalize_workspace_uri(v)
        meta = obj.get("metadata")
        if isinstance(meta, dict):
            for k in ("cwd", "workspace_uri", "workspaceUri", "workspace", "workspace_path"):
                v = meta.get(k)
                if isinstance(v, str) and v.strip():
                    return normalize_workspace_uri(v)
            wlist = meta.get("workspace_uris") or meta.get("workspaces")
            if isinstance(wlist, list) and wlist and isinstance(wlist[0], str):
                return normalize_workspace_uri(wlist[0])
        raw_c = obj.get("content")
        if isinstance(raw_c, str) and raw_c:
            m_ws = _ACTIVE_WORKSPACES_RE.search(raw_c)
            if m_ws:
                return normalize_workspace_uri(m_ws.group(1))
            m_uri = _WORKSPACE_URI_RE.search(raw_c)
            if m_uri:
                return normalize_workspace_uri("file://" + m_uri.group(1))
        return None

    for row_idx, obj in enumerate(rows):
        if session_cwd is None:
            session_cwd = _extract_ag_workspace(obj)
        src = str(obj.get("source") or "").strip().upper()
        otype = str(obj.get("type") or "").strip().upper()

        # Skip internal checkpoints/error markers; recover opening subagent task brief if present
        if otype in ("CHECKPOINT", "ERROR_MESSAGE"):
            continue
        if src in ("SYSTEM", "SYSTEM_SDK") or otype == "SYSTEM_MESSAGE":
            if not msgs:
                raw_sys_txt, _n_i = flatten_content_blocks(obj.get("content"))
                task_brief = _extract_antigravity_system_task(raw_sys_txt)
                if task_brief:
                    ag_omitted_img += _n_i
                    msgs.append({"role": "user", "content": task_brief})
            continue

        if src in ("USER", "USER_EXPLICIT") or otype == "USER_INPUT":
            pending_calls.clear()
            txt, _n_i = flatten_content_blocks(obj.get("content"))
            ag_omitted_img += _n_i
            txt = _clean_antigravity_user_text(txt)
            if txt:
                msgs.append({"role": "user", "content": txt})
            continue

        if otype == "PLANNER_RESPONSE":
            pending_calls.clear()
            # Explicitly ignore hidden `thinking` field; keep visible `content` + `tool_calls`
            txt, _n_i = flatten_content_blocks(obj.get("content"))
            ag_omitted_img += _n_i
            step_id = obj.get("step_index", row_idx)
            raw_tcs = obj.get("tool_calls")
            tcs_out: list[dict[str, Any]] = []
            if isinstance(raw_tcs, list):
                for tc_idx, tc in enumerate(raw_tcs):
                    if not isinstance(tc, dict):
                        continue
                    tname = str(tc.get("name") or (tc.get("function") or {}).get("name") or "").strip()
                    if not tname:
                        continue
                    cid = str(tc.get("id") or f"ag_{step_id}_{tc_idx + 1}")
                    targs = tc.get("args")
                    if targs is None:
                        targs = tc.get("arguments")
                    if targs is None and isinstance(tc.get("function"), dict):
                        targs = tc["function"].get("arguments", {})
                    if targs is None:
                        targs = {}
                    tcs_out.append({
                        "id": cid,
                        "type": "function",
                        "function": {"name": tname, "arguments": targs},
                    })
                    pending_calls.append((cid, tname))
            if txt or tcs_out:
                am: dict[str, Any] = {"role": "assistant", "content": txt}
                if tcs_out:
                    am["tool_calls"] = tcs_out
                msgs.append(am)
            continue

        # Tool output steps (e.g. source == "MODEL", type == "GENERIC" or tool step types)
        if src == "MODEL" or otype in ("GENERIC", "TOOL_RESULT", "TOOL_OUTPUT"):
            if pending_calls:
                cid, tname = pending_calls.pop(0)
                raw_out = obj.get("content")
                if raw_out is None:
                    raw_out = obj.get("output", "")
                out_s, _n_i = flatten_content_blocks(raw_out)
                ag_omitted_img += _n_i
                if not out_s and obj.get("exit_code") is not None:
                    out_s = f"exit_code={obj['exit_code']}"
                msgs.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": tname,
                    "content": out_s,
                })
            continue

    mtime = path.stat().st_mtime if path.exists() else None
    ps = finalize_segment(
        msgs,
        [],
        source="antigravity",
        origin_path=str(path),
        timestamp=mtime,
        cwd=session_cwd,
        max_tool_chars=max_tool_chars,
        max_system_chars=max_system_chars,
        redact=redact,
        seen_system_blocks=seen_system_blocks,
        prior_omitted_images=ag_omitted_img,
    )
    return ([ps] if ps is not None else []), corrupt


# ---------------------------------------------------------------------------
# 4. Pi & OhMyPi (omp) Tree-Structured Parser
# ---------------------------------------------------------------------------
def _resolve_pi_omp_active_branch(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, tuple[int, dict[str, Any]]] = {}
    latest_leaf_id: str | None = None
    latest_leaf_idx = -1
    committed_heads: list[dict[str, Any]] = []

    for idx, obj in enumerate(rows):
        if obj.get("type") == "custom" and obj.get("customType") == "committed-head":
            committed_heads.append(obj)
        nid = obj.get("id")
        if isinstance(nid, str) and nid and obj.get("type") != "session":
            by_id[nid] = (idx, obj)
            if obj.get("type") in ("message", "compaction", "branch_summary"):
                if idx >= latest_leaf_idx:
                    latest_leaf_idx = idx
                    latest_leaf_id = nid

    if not by_id or latest_leaf_id is None:
        return rows

    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur: str | None = latest_leaf_id
    while cur and cur in by_id and cur not in seen:
        seen.add(cur)
        chain.append(by_id[cur][1])
        pid = by_id[cur][1].get("parentId")
        cur = pid if isinstance(pid, str) and pid in by_id else None
    chain.reverse()

    chain_ids = {obj.get("id") for obj in chain if obj.get("id")}
    prefix = [h for h in committed_heads if h.get("id") not in chain_ids]
    return prefix + chain


def parse_pi_omp_jsonl(
    path: Path,
    harness: str,
    *,
    max_tool_chars: int,
    max_system_chars: int,
    redact: bool,
    seen_system_blocks: dict[str, int] | None,
) -> tuple[list[ParsedSession], int]:
    rows, corrupt = read_jsonl_tolerant(path)
    if not rows:
        return [], corrupt

    active = _resolve_pi_omp_active_branch(rows)

    session_cwd: str | None = None
    for obj in rows:
        if obj.get("type") == "session" and isinstance(obj.get("cwd"), str) and obj["cwd"].strip():
            session_cwd = obj["cwd"].strip()
            break
    pi_slug, _ = extract_encoded_project_slug(path, harness)
    pi_project = project_name_from_cwd(session_cwd) or project_name_from_slug(pi_slug)

    system_text = ""
    segments_rows: list[list[dict[str, Any]]] = [[]]
    for obj in active:
        otype = obj.get("type")
        if otype == "custom" and obj.get("customType") == "committed-head" and not system_text:
            sp = (obj.get("data") or {}).get("systemPrompt")
            if isinstance(sp, list):
                system_text = "\n\n".join(str(x) for x in sp if x).strip()
            elif isinstance(sp, str):
                system_text = sp.strip()
            continue
        if otype == "compaction":
            if segments_rows[-1]:
                segments_rows.append([])
            continue
        segments_rows[-1].append(obj)

    mtime = path.stat().st_mtime if path.exists() else None
    sessions: list[ParsedSession] = []

    for seg in segments_rows:
        if not seg:
            continue
        msgs: list[dict[str, Any]] = []
        seg_sys_captured = False
        pi_omitted_img = 0
        if system_text:
            msgs.append({"role": "system", "content": system_text})
            seg_sys_captured = True

        for obj in seg:
            if obj.get("type") != "message":
                continue
            m = obj.get("message")
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").strip()

            if role == "system":
                if seg_sys_captured:
                    continue
                secs = m.get("sections")
                if isinstance(secs, dict) and secs:
                    sp_text = "\n\n".join(str(v).strip() for v in secs.values() if v and str(v).strip())
                else:
                    sp_text, _n_i = flatten_content_blocks(m.get("content"))
                    pi_omitted_img += _n_i
                if sp_text.strip():
                    msgs.append({"role": "system", "content": sp_text.strip()})
                    seg_sys_captured = True
                continue

            if role == "user":
                txt, _n_i = flatten_content_blocks(m.get("content"))
                pi_omitted_img += _n_i
                if txt:
                    msgs.append({"role": "user", "content": txt})
                continue

            if role == "assistant":
                c = m.get("content")
                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                if isinstance(c, str):
                    if c.strip():
                        text_parts.append(c.strip())
                elif isinstance(c, list):
                    for blk in c:
                        if not isinstance(blk, dict):
                            continue
                        btype = str(blk.get("type") or "").strip()
                        btype_low = btype.lower()
                        if btype_low in ("thinking", "redacted_thinking", "reasoning"):
                            continue
                        if btype_low == "text":
                            t = blk.get("text")
                            if isinstance(t, str) and t.strip():
                                text_parts.append(t.strip())
                        elif btype_low in ("image", "image_url"):
                            text_parts.append(IMAGE_OMITTED_TOKEN)
                            pi_omitted_img += 1
                        elif btype in ("toolCall", "tool_use", "tool_call"):
                            tid = str(blk.get("id") or f"call_{len(tool_calls) + 1:04d}")
                            tname = str(blk.get("name") or "").strip()
                            targs = blk.get("arguments")
                            if targs is None:
                                targs = blk.get("input", {})
                            if tname:
                                tool_calls.append({
                                    "id": tid,
                                    "type": "function",
                                    "function": {"name": tname, "arguments": targs},
                                })
                am: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts).strip()}
                if tool_calls:
                    am["tool_calls"] = tool_calls
                if am["content"] or tool_calls:
                    msgs.append(am)
                continue

            if role in ("toolResult", "tool"):
                tid = str(m.get("toolCallId") or m.get("tool_call_id") or "")
                txt, _n_i = flatten_content_blocks(m.get("content"))
                pi_omitted_img += _n_i
                tm: dict[str, Any] = {"role": "tool", "tool_call_id": tid, "content": txt}
                tname = m.get("toolName") or m.get("name")
                if isinstance(tname, str) and tname.strip():
                    tm["name"] = tname.strip()
                msgs.append(tm)
                continue

        ps = finalize_segment(
            msgs,
            [],
            source=harness,
            origin_path=str(path),
            timestamp=mtime,
            cwd=session_cwd,
            project=pi_project,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
            prior_omitted_images=pi_omitted_img,
        )
        if ps is not None:
            sessions.append(ps)
    return sessions, corrupt


# ---------------------------------------------------------------------------
# 5. OpenCode (storage/ JSON, SQLite DB, and exported JSON/JSONL)
# ---------------------------------------------------------------------------
def _opencode_messages_to_openai(
    msg_entries: list[tuple[dict[str, Any], list[dict[str, Any]]]]
) -> tuple[list[dict[str, Any]], int]:
    msgs: list[dict[str, Any]] = []
    n_omitted = 0
    for info, parts in msg_entries:
        role = str(info.get("role") or "").strip().lower()
        if role not in ("system", "user", "assistant"):
            continue
        sys_txt = info.get("system")
        if isinstance(sys_txt, str) and sys_txt.strip() and not any(x.get("role") == "system" for x in msgs):
            msgs.append({"role": "system", "content": sys_txt.strip()})

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []

        if not parts and info.get("content"):
            c_txt, _n_i = flatten_content_blocks(info.get("content"))
            n_omitted += _n_i
            if c_txt:
                text_parts.append(c_txt)

        for idx_p, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "").strip().lower()
            if ptype in ("reasoning", "thinking", "step-start", "step-finish"):
                continue
            if ptype == "text":
                t = part.get("text")
                if isinstance(t, str) and t.strip():
                    text_parts.append(t.strip())
            elif ptype in ("file", "image", "image_url"):
                mime = str(part.get("mime") or "").lower()
                url = str(part.get("url") or "")
                if mime.startswith("image/") or url.startswith("data:image/") or ptype in ("image", "image_url"):
                    text_parts.append(IMAGE_OMITTED_TOKEN)
                    n_omitted += 1
                elif isinstance(part.get("filename"), str) and part["filename"].strip():
                    text_parts.append(f"[file: {part['filename'].strip()}]")
            elif ptype in ("tool", "tool-invocation", "tool_use"):
                tname = str(part.get("tool") or part.get("toolName") or part.get("name") or "").strip()
                cid = str(part.get("callID") or part.get("call_id") or part.get("id") or f"call_{idx_p + 1:04d}")
                state = part.get("state") if isinstance(part.get("state"), dict) else {}
                tinp = state.get("input") if "input" in state else part.get("input", part.get("args", {}))
                if tname:
                    tool_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {"name": tname, "arguments": tinp},
                    })
                    status = str(state.get("status") or "").lower()
                    has_out = "output" in state or "error" in state or "result" in part
                    if has_out and status not in ("pending", "running"):
                        raw_out = state.get("output")
                        if raw_out is None:
                            raw_out = state.get("error") if state.get("error") is not None else part.get("result", "")
                        if isinstance(raw_out, list):
                            out_s, _n_i = flatten_content_blocks(raw_out)
                            n_omitted += _n_i
                        elif isinstance(raw_out, str):
                            out_s = raw_out
                        else:
                            out_s = json.dumps(raw_out, ensure_ascii=False)
                        tool_results.append({
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": tname,
                            "content": out_s,
                        })

        if role == "assistant":
            am: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts).strip()}
            if tool_calls:
                am["tool_calls"] = tool_calls
            if am["content"] or tool_calls:
                msgs.append(am)
            msgs.extend(tool_results)
        else:
            joined = "\n".join(text_parts).strip()
            if joined:
                msgs.append({"role": role, "content": joined})
    return msgs, n_omitted


def _opencode_sort_key(info: dict[str, Any], fallback_id: str) -> tuple[float, str]:
    tm = info.get("time")
    created = 0.0
    if isinstance(tm, dict) and isinstance(tm.get("created"), (int, float)):
        created = float(tm["created"])
    elif isinstance(info.get("time_created"), (int, float)):
        created = float(info["time_created"])
    return (created, str(info.get("id") or fallback_id))


def _opencode_cwd_from_dict(obj: dict[str, Any]) -> str | None:
    for k in ("directory", "cwd", "worktree", "projectDir", "project_dir"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            return normalize_workspace_uri(v)
    p = obj.get("path")
    if isinstance(p, dict):
        for k in ("cwd", "root", "directory"):
            v = p.get(k)
            if isinstance(v, str) and v.strip():
                return normalize_workspace_uri(v)
    return None


def parse_opencode_storage_dir(
    storage_dir: Path,
    *,
    max_tool_chars: int,
    max_system_chars: int,
    redact: bool,
    seen_system_blocks: dict[str, int] | None,
) -> tuple[list[ParsedSession], int]:
    msg_root = storage_dir / "message"
    part_root = storage_dir / "part"
    if not msg_root.is_dir():
        return [], 0

    # Index session metadata JSONs (storage/session/<project>/<ses_id>.json) for cwd/project
    ses_meta_cwd: dict[str, str] = {}
    ses_meta_proj: dict[str, str] = {}
    ses_meta_root = storage_dir / "session"
    if ses_meta_root.is_dir():
        for sfile in sorted(ses_meta_root.rglob("*.json")):
            try:
                sobj = json.loads(sfile.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(sobj, dict):
                continue
            sid = str(sobj.get("id") or sfile.stem)
            scwd = _opencode_cwd_from_dict(sobj)
            if scwd:
                ses_meta_cwd[sid] = scwd
            sproj = sobj.get("project") or sobj.get("projectID")
            if isinstance(sproj, str) and sproj.strip():
                ses_meta_proj[sid] = sproj.strip()
            elif sfile.parent != ses_meta_root:
                ses_meta_proj.setdefault(sid, sfile.parent.name)

    corrupt = 0
    sessions: list[ParsedSession] = []
    ses_dirs = sorted(d for d in msg_root.iterdir() if d.is_dir()) or [msg_root]

    for sdir in ses_dirs:
        entries: list[tuple[tuple[float, str], dict[str, Any], list[dict[str, Any]]]] = []
        latest_mtime: float | None = None
        ses_id_key = sdir.name
        msg_cwd: str | None = None
        for mfile in sorted(sdir.glob("*.json")):
            try:
                latest_mtime = max(latest_mtime or 0.0, mfile.stat().st_mtime)
                info = json.loads(mfile.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                corrupt += 1
                continue
            if not isinstance(info, dict):
                corrupt += 1
                continue
            if msg_cwd is None:
                msg_cwd = _opencode_cwd_from_dict(info)
            if info.get("sessionID") and ses_id_key == msg_root.name:
                ses_id_key = str(info["sessionID"])
            mid = str(info.get("id") or mfile.stem)
            parts: list[dict[str, Any]] = []
            pdir = part_root / mid
            if pdir.is_dir():
                for pfile in sorted(pdir.glob("*.json")):
                    try:
                        pobj = json.loads(pfile.read_text(encoding="utf-8", errors="replace"))
                    except Exception:
                        corrupt += 1
                        continue
                    if isinstance(pobj, dict):
                        parts.append(pobj)
            entries.append((_opencode_sort_key(info, mid), info, parts))

        entries.sort(key=lambda x: x[0])
        msgs, oc_omitted = _opencode_messages_to_openai([(info, parts) for _, info, parts in entries])
        eff_cwd = ses_meta_cwd.get(ses_id_key) or msg_cwd
        eff_proj = project_name_from_cwd(eff_cwd) or ses_meta_proj.get(ses_id_key)
        ps = finalize_segment(
            msgs,
            [],
            source="opencode",
            origin_path=str(sdir),
            timestamp=latest_mtime,
            cwd=eff_cwd,
            project=eff_proj,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
            prior_omitted_images=oc_omitted,
        )
        if ps is not None:
            sessions.append(ps)
    return sessions, corrupt


def parse_opencode_sqlite(
    db_path: Path,
    *,
    max_tool_chars: int,
    max_system_chars: int,
    redact: bool,
    seen_system_blocks: dict[str, int] | None,
) -> tuple[list[ParsedSession], int]:
    corrupt = 0
    sessions: list[ParsedSession] = []
    mtime = db_path.stat().st_mtime if db_path.exists() else None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    except Exception:
        return [], 1

    try:
        ses_cwd_by_id: dict[str, str] = {}
        ses_proj_by_id: dict[str, str] = {}
        try:
            for srow in conn.execute("SELECT * FROM session"):
                srd = dict(srow)
                sid_k = str(srd.get("id") or "")
                if not sid_k:
                    continue
                scwd = _opencode_cwd_from_dict(srd)
                sdata: dict[str, Any] = {}
                if isinstance(srd.get("data"), str):
                    try:
                        parsed_sd = json.loads(srd["data"])
                        if isinstance(parsed_sd, dict):
                            sdata = parsed_sd
                    except json.JSONDecodeError:
                        pass
                if not scwd and sdata:
                    scwd = _opencode_cwd_from_dict(sdata)
                if scwd:
                    ses_cwd_by_id[sid_k] = scwd
                sproj = sdata.get("project") or sdata.get("projectID") or srd.get("project_id")
                if isinstance(sproj, str) and sproj.strip():
                    ses_proj_by_id[sid_k] = sproj.strip()
        except Exception:
            pass

        msg_cols = {str(r["name"]).lower() for r in conn.execute("PRAGMA table_info(message)").fetchall()}
        part_cols = {str(r["name"]).lower() for r in conn.execute("PRAGMA table_info(part)").fetchall()}

        parts_by_msg: dict[str, list[dict[str, Any]]] = {}
        p_order = "time_created, id" if "time_created" in part_cols else "id"
        for row in conn.execute(f"SELECT * FROM part ORDER BY {p_order}"):
            rd = dict(row)
            mid = str(rd.get("message_id") or rd.get("messageID") or "")
            if "data" in rd and isinstance(rd["data"], str):
                try:
                    pobj = json.loads(rd["data"])
                except json.JSONDecodeError:
                    corrupt += 1
                    continue
                if isinstance(pobj, dict):
                    parts_by_msg.setdefault(mid, []).append(pobj)
            else:
                parts_by_msg.setdefault(mid, []).append(rd)

        msgs_by_ses: dict[str, list[tuple[tuple[float, str], dict[str, Any], list[dict[str, Any]]]]] = {}
        m_order = "time_created, id" if "time_created" in msg_cols else "id"
        for row in conn.execute(f"SELECT * FROM message ORDER BY {m_order}"):
            rd = dict(row)
            sid = str(rd.get("session_id") or rd.get("sessionID") or "default")
            mid = str(rd.get("id") or "")
            if "data" in rd and isinstance(rd["data"], str):
                try:
                    info = json.loads(rd["data"])
                except json.JSONDecodeError:
                    corrupt += 1
                    continue
                if not isinstance(info, dict):
                    corrupt += 1
                    continue
            else:
                info = rd
            if "time_created" in rd and "time_created" not in info:
                info["time_created"] = rd["time_created"]
            msgs_by_ses.setdefault(sid, []).append((_opencode_sort_key(info, mid), info, parts_by_msg.get(mid, [])))

        for sid in sorted(msgs_by_ses.keys()):
            entries = sorted(msgs_by_ses[sid], key=lambda x: x[0])
            msgs, oc_omitted = _opencode_messages_to_openai([(info, parts) for _, info, parts in entries])
            eff_cwd = ses_cwd_by_id.get(sid)
            if not eff_cwd:
                for _, info, _ in entries:
                    eff_cwd = _opencode_cwd_from_dict(info)
                    if eff_cwd:
                        break
            eff_proj = project_name_from_cwd(eff_cwd) or ses_proj_by_id.get(sid)
            ps = finalize_segment(
                msgs,
                [],
                source="opencode",
                origin_path=f"{db_path}#{sid}",
                timestamp=mtime,
                cwd=eff_cwd,
                project=eff_proj,
                max_tool_chars=max_tool_chars,
                max_system_chars=max_system_chars,
                redact=redact,
                seen_system_blocks=seen_system_blocks,
                prior_omitted_images=oc_omitted,
            )
            if ps is not None:
                sessions.append(ps)
    finally:
        conn.close()
    return sessions, corrupt


def parse_opencode_json_or_jsonl(
    path: Path,
    *,
    max_tool_chars: int,
    max_system_chars: int,
    redact: bool,
    seen_system_blocks: dict[str, int] | None,
) -> tuple[list[ParsedSession], int]:
    corrupt = 0
    raw_records: list[dict[str, Any]] = []
    if path.name.lower().endswith(".json"):
        try:
            obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, dict):
                raw_records = [obj]
            elif isinstance(obj, list):
                raw_records = [x for x in obj if isinstance(x, dict)]
        except json.JSONDecodeError:
            return [], 1
    else:
        raw_records, corrupt = read_jsonl_tolerant(path)

    mtime = path.stat().st_mtime if path.exists() else None
    sessions: list[ParsedSession] = []
    for rec in raw_records:
        raw_ms = rec.get("messages")
        if not isinstance(raw_ms, list):
            continue
        entries: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        for item in raw_ms:
            if not isinstance(item, dict):
                continue
            info = item.get("info") if isinstance(item.get("info"), dict) else item
            parts = item.get("parts") if isinstance(item.get("parts"), list) else []
            entries.append((info, parts))
        msgs, oc_omitted = _opencode_messages_to_openai(entries)
        rec_info = rec.get("info") if isinstance(rec.get("info"), dict) else {}
        eff_cwd = _opencode_cwd_from_dict(rec_info) or _opencode_cwd_from_dict(rec)
        eff_proj = project_name_from_cwd(eff_cwd) or (
            str(rec_info.get("project") or rec_info.get("projectID") or "").strip() or None
        )
        ps = finalize_segment(
            msgs,
            [],
            source="opencode",
            origin_path=str(path),
            timestamp=mtime,
            cwd=eff_cwd,
            project=eff_proj,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
            prior_omitted_images=oc_omitted,
        )
        if ps is not None:
            sessions.append(ps)
    return sessions, corrupt


# ---------------------------------------------------------------------------
# 6. Generic OpenAI / ShareGPT JSONL Fallback
# ---------------------------------------------------------------------------
_SHAREGPT_ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


def parse_generic_chat_jsonl(
    path: Path,
    *,
    max_tool_chars: int,
    max_system_chars: int,
    redact: bool,
    seen_system_blocks: dict[str, int] | None,
) -> tuple[list[ParsedSession], int]:
    rows, corrupt = read_jsonl_tolerant(path)
    mtime = path.stat().st_mtime if path.exists() else None
    sessions: list[ParsedSession] = []

    for obj in rows:
        raw_msgs: list[dict[str, Any]] = []
        if isinstance(obj.get("messages"), list):
            raw_msgs = [m for m in obj["messages"] if isinstance(m, dict)]
        elif isinstance(obj.get("conversations"), list):
            for t in obj["conversations"]:
                if not isinstance(t, dict):
                    continue
                r = _SHAREGPT_ROLES.get(str(t.get("from") or t.get("role") or "user").strip().lower(), "user")
                val = t.get("value") if t.get("value") is not None else t.get("content", "")
                nm: dict[str, Any] = {"role": r, "content": val}
                if t.get("tool_calls"):
                    nm["tool_calls"] = t["tool_calls"]
                if t.get("tool_call_id"):
                    nm["tool_call_id"] = t["tool_call_id"]
                if t.get("name"):
                    nm["name"] = t["name"]
                raw_msgs.append(nm)
        if not raw_msgs:
            continue
        raw_tools = obj.get("tools") if isinstance(obj.get("tools"), list) else []
        cat = str(obj.get("category") or "agentic").strip() or "agentic"
        obj_cwd = obj.get("cwd") if isinstance(obj.get("cwd"), str) else (
            obj.get("workspace") if isinstance(obj.get("workspace"), str) else None
        )
        obj_proj = obj.get("project") if isinstance(obj.get("project"), str) else None
        ps = finalize_segment(
            raw_msgs,
            raw_tools,
            source="generic",
            origin_path=str(path),
            timestamp=mtime,
            cwd=obj_cwd,
            project=obj_proj,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
            category=cat,
        )
        if ps is not None:
            sessions.append(ps)
    return sessions, corrupt
