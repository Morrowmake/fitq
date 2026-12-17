# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Native session parsers for Claude, Codex, Antigravity, Pi, OhMyPi, OpenCode, and generic chat JSONL."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import sqlite3
from typing import Any

from fitq.text.session_hygiene import (
    BINARY_OMITTED_TOKEN,
    DEFAULT_MAX_SYSTEM_CHARS,
    DEFAULT_MAX_TOOL_CHARS,
    IMAGE_OMITTED_TOKEN,
    canonicalize_tool_arguments,
    dedup_and_cap_system_prompt,
    flatten_content_blocks,
    normalize_openai_tool_schema,
    redact_secrets,
    repair_tool_turn_sequence,
    scrub_base64_and_images,
    strip_foreign_thinking,
    trim_tool_result,
)


@dataclass
class ParsedSession:
    """Single normalized conversation segment ready for FITQ calibration or personal ingestion."""

    source: str
    origin_path: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    category: str = "agentic"
    timestamp: float | None = None
    repaired_turns: int = 0
    secrets_redacted: int = 0
    truncated_tool_results: int = 0
    omitted_images: int = 0
    tool_counts: dict[str, int] = field(default_factory=dict)

    def char_count(self) -> int:
        tot = 0
        for m in self.messages:
            tot += len(str(m.get("content") or ""))
            tcs = m.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict):
                        tot += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
        return tot

    def estimated_tokens(self) -> int:
        return max(1, self.char_count() // 4)

    def to_jsonl_record(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "category": self.category,
            "source": self.source,
            "messages": self.messages,
        }
        if self.tools:
            rec["tools"] = self.tools
        return rec


def open_text_ro(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def read_jsonl_tolerant(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read JSONL tolerating truncated or corrupted lines; returns ``(rows, corrupt_line_count)``."""
    rows: list[dict[str, Any]] = []
    corrupt = 0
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
    return rows, corrupt


def finalize_segment(
    raw_messages: list[dict[str, Any]],
    raw_tools: list[dict[str, Any]],
    *,
    source: str,
    origin_path: str,
    timestamp: float | None,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    max_system_chars: int = DEFAULT_MAX_SYSTEM_CHARS,
    redact: bool = True,
    seen_system_blocks: dict[str, int] | None = None,
    category: str = "agentic",
) -> ParsedSession | None:
    """Apply full hygiene pipeline to one raw message list and return a ``ParsedSession`` or ``None``."""
    cleaned: list[dict[str, Any]] = []
    n_redacted = 0
    n_truncated = 0
    n_omitted_img = 0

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
            txt = ""
        else:
            txt, _n_img = scrub_base64_and_images(str(content_raw))
        n_omitted_img += txt.count(IMAGE_OMITTED_TOKEN) + txt.count(BINARY_OMITTED_TOKEN)

        if role == "assistant":
            txt = strip_foreign_thinking(txt)

        if role == "tool":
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

    tcounts: Counter[str] = Counter()
    for m in repaired_msgs:
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    tcounts[str(fn["name"])] += 1

    norm_tools = normalize_openai_tool_schema(raw_tools)
    if redact and norm_tools:
        for t in norm_tools:
            fn = t.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("description"), str):
                fn["description"], c_red = redact_secrets(fn["description"])
                n_redacted += c_red

    return ParsedSession(
        source=source,
        origin_path=origin_path,
        messages=repaired_msgs,
        tools=norm_tools,
        category=category,
        timestamp=timestamp,
        repaired_turns=repaired_turns,
        secrets_redacted=n_redacted,
        truncated_tool_results=n_truncated,
        omitted_images=n_omitted_img,
        tool_counts=dict(tcounts),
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
    global_tools: list[dict[str, Any]] = []
    for obj in rows:
        if obj.get("type") == "api-request-shape":
            sh = obj.get("shape") or {}
            if isinstance(sh, dict):
                if not global_system and sh.get("system"):
                    global_system, _ = flatten_content_blocks(sh.get("system"))
                if not global_tools and isinstance(sh.get("tools"), list):
                    global_tools = list(sh["tools"])
                if global_system and global_tools:
                    break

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
                stxt, _ = flatten_content_blocks(raw_sys)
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
                                rc, _ = flatten_content_blocks(blk.get("content"))
                                msgs.append({
                                    "role": "tool",
                                    "tool_call_id": tid,
                                    "content": rc,
                                })
                            elif btype in ("image", "image_url", "document"):
                                user_texts.append(IMAGE_OMITTED_TOKEN)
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
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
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
                            rc, _ = flatten_content_blocks(blk.get("content"))
                            tresults.append({"role": "tool", "tool_call_id": tid, "content": rc})
                    am: dict[str, Any] = {"role": "assistant", "content": "\n".join(tparts).strip()}
                    if tcalls:
                        am["tool_calls"] = tcalls
                    if am["content"] or tcalls:
                        msgs.append(am)
                    msgs.extend(tresults)
                else:
                    utxt, _ = flatten_content_blocks(cblocks)
                    if utxt:
                        msgs.append({"role": "user", "content": utxt})
            else:
                txt = str(cm.get("text") or "").strip()
                if txt:
                    msgs.append({"role": role, "content": txt})

        ps = finalize_segment(
            msgs,
            [],
            source="claude",
            origin_path=str(path),
            timestamp=mtime,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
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
    segments_msgs: list[list[dict[str, Any]]] = [[]]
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
            bi = payload.get("base_instructions")
            if isinstance(bi, dict) and isinstance(bi.get("text"), str) and bi["text"].strip():
                system_parts.append(bi["text"].strip())
            elif isinstance(bi, str) and bi.strip():
                system_parts.append(bi.strip())
            continue

        if otype == "compacted" or (otype == "event_msg" and payload.get("type") in ("context_compacted", "compacted")):
            _flush_asst()
            if segments_msgs[-1]:
                segments_msgs.append([])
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
            txt, _ = flatten_content_blocks(payload.get("content"))
            if role in ("developer", "system"):
                if txt:
                    system_parts.append(txt)
            elif role == "user":
                _flush_asst()
                if txt:
                    segments_msgs[-1].append({"role": "user", "content": txt})
            elif role == "assistant":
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
                out_str, _ = flatten_content_blocks(out_val)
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
    for seg_msgs in segments_msgs:
        if not seg_msgs:
            continue
        full_msgs = ([{"role": "system", "content": sys_joined}] if sys_joined else []) + seg_msgs
        ps = finalize_segment(
            full_msgs,
            [],
            source="codex",
            origin_path=str(path),
            timestamp=mtime,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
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
    # Queue of (call_id, tool_name) awaiting matching tool output steps
    pending_calls: list[tuple[str, str]] = []

    for row_idx, obj in enumerate(rows):
        src = str(obj.get("source") or "").strip().upper()
        otype = str(obj.get("type") or "").strip().upper()

        # Skip internal system messages, checkpoints, error markers
        if src in ("SYSTEM", "SYSTEM_SDK") or otype in ("SYSTEM_MESSAGE", "CHECKPOINT", "ERROR_MESSAGE"):
            continue

        if src in ("USER", "USER_EXPLICIT") or otype == "USER_INPUT":
            pending_calls.clear()
            txt, _ = flatten_content_blocks(obj.get("content"))
            if txt:
                msgs.append({"role": "user", "content": txt})
            continue

        if otype == "PLANNER_RESPONSE":
            pending_calls.clear()
            # Explicitly ignore hidden `thinking` field; keep visible `content` + `tool_calls`
            txt, _ = flatten_content_blocks(obj.get("content"))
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
                out_s, _ = flatten_content_blocks(raw_out)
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
        max_tool_chars=max_tool_chars,
        max_system_chars=max_system_chars,
        redact=redact,
        seen_system_blocks=seen_system_blocks,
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
                    sp_text, _ = flatten_content_blocks(m.get("content"))
                if sp_text.strip():
                    msgs.append({"role": "system", "content": sp_text.strip()})
                    seg_sys_captured = True
                continue

            if role == "user":
                txt, _ = flatten_content_blocks(m.get("content"))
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
                txt, _ = flatten_content_blocks(m.get("content"))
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
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
        )
        if ps is not None:
            sessions.append(ps)
    return sessions, corrupt


# ---------------------------------------------------------------------------
# 5. OpenCode (storage/ JSON, SQLite DB, and exported JSON/JSONL)
# ---------------------------------------------------------------------------
def _opencode_messages_to_openai(msg_entries: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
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
            c_txt, _ = flatten_content_blocks(info.get("content"))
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
                            out_s, _ = flatten_content_blocks(raw_out)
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
    return msgs


def _opencode_sort_key(info: dict[str, Any], fallback_id: str) -> tuple[float, str]:
    tm = info.get("time")
    created = 0.0
    if isinstance(tm, dict) and isinstance(tm.get("created"), (int, float)):
        created = float(tm["created"])
    elif isinstance(info.get("time_created"), (int, float)):
        created = float(info["time_created"])
    return (created, str(info.get("id") or fallback_id))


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

    corrupt = 0
    sessions: list[ParsedSession] = []
    ses_dirs = sorted(d for d in msg_root.iterdir() if d.is_dir()) or [msg_root]

    for sdir in ses_dirs:
        entries: list[tuple[tuple[float, str], dict[str, Any], list[dict[str, Any]]]] = []
        latest_mtime: float | None = None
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
        msgs = _opencode_messages_to_openai([(info, parts) for _, info, parts in entries])
        ps = finalize_segment(
            msgs,
            [],
            source="opencode",
            origin_path=str(sdir),
            timestamp=latest_mtime,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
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
            msgs = _opencode_messages_to_openai([(info, parts) for _, info, parts in entries])
            ps = finalize_segment(
                msgs,
                [],
                source="opencode",
                origin_path=f"{db_path}#{sid}",
                timestamp=mtime,
                max_tool_chars=max_tool_chars,
                max_system_chars=max_system_chars,
                redact=redact,
                seen_system_blocks=seen_system_blocks,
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
        msgs = _opencode_messages_to_openai(entries)
        ps = finalize_segment(
            msgs,
            [],
            source="opencode",
            origin_path=str(path),
            timestamp=mtime,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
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
        ps = finalize_segment(
            raw_msgs,
            raw_tools,
            source="generic",
            origin_path=str(path),
            timestamp=mtime,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
            category=cat,
        )
        if ps is not None:
            sessions.append(ps)
    return sessions, corrupt
