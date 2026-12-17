# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Schema-agnostic native coding-agent session discovery, detection, and collection.

Supports 6 coding-agent harnesses out of the box (CLI + Desktop):
  1. ``claude``      -- Claude Code / Claude Desktop (``~/.claude/projects/**/*.jsonl`` & ``conversations.json``)
  2. ``codex``       -- Codex CLI / Codex Desktop (``~/.codex/sessions/**/*.jsonl`` & desktop app dirs)
  3. ``antigravity`` -- Antigravity CLI / Desktop (``transcript_full.jsonl`` / ``transcript.jsonl``)
  4. ``pi``          -- Pi coding agent (``~/.pi/agent/sessions/**/*.jsonl``)
  5. ``omp``         -- OhMyPi (``~/.omp/agent/sessions/**/*.jsonl``)
  6. ``opencode``    -- OpenCode (``~/.local/share/opencode/storage/`` JSON/JSONL or ``opencode.db`` SQLite)
Plus generic OpenAI / ShareGPT JSONL fallback when explicit files are passed to ``fitq collect``.
Zero tool whitelisting: all custom tools, MCP tools (``mcp__*``), skills, and parallel tool calls are preserved.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterator

from fitq.text.session_hygiene import DEFAULT_MAX_SYSTEM_CHARS, DEFAULT_MAX_TOOL_CHARS
from fitq.text.session_parsers import (
    ParsedSession,
    open_text_ro,
    parse_antigravity_jsonl,
    parse_claude_export_json,
    parse_claude_jsonl,
    parse_codex_jsonl,
    parse_generic_chat_jsonl,
    parse_opencode_json_or_jsonl,
    parse_opencode_sqlite,
    parse_opencode_storage_dir,
    parse_pi_omp_jsonl,
)

HARNESS_NAMES: tuple[str, ...] = ("claude", "codex", "antigravity", "pi", "omp", "opencode")
NATIVE_FORMATS: frozenset[str] = frozenset({
    "claude",
    "claude_export",
    "codex",
    "antigravity",
    "pi",
    "omp",
    "opencode_dir",
    "opencode_json",
    "opencode_sqlite",
})

_SQLITE_MAGIC = b"SQLite format 3\x00"
_ANTIGRAVITY_SOURCES = frozenset({"SYSTEM", "SYSTEM_SDK", "USER", "USER_EXPLICIT", "MODEL"})
_ANTIGRAVITY_TYPES = frozenset({
    "SYSTEM_MESSAGE",
    "CHECKPOINT",
    "ERROR_MESSAGE",
    "USER_INPUT",
    "PLANNER_RESPONSE",
    "GENERIC",
    "TOOL_RESULT",
    "TOOL_OUTPUT",
})


@dataclass
class CollectStats:
    """Aggregate summary counters from scanning and normalizing coding-agent sessions."""

    files_scanned: int = 0
    files_by_harness: dict[str, int] = field(default_factory=dict)
    sessions_found: int = 0
    sessions_parsed: int = 0
    sessions_emitted: int = 0
    sessions_skipped: int = 0
    corrupt_lines: int = 0
    corrupt_files: list[str] = field(default_factory=list)
    repaired_turns: int = 0
    secrets_redacted: int = 0
    truncated_tool_results: int = 0
    omitted_images: int = 0
    estimated_tokens: int = 0
    tool_counts: dict[str, int] = field(default_factory=dict)
    redaction_enabled: bool = True


@dataclass
class CollectResult:
    """Normalized records and summary stats produced by :func:`collect_sessions`."""

    sessions: list[ParsedSession]
    stats: CollectStats


# ---------------------------------------------------------------------------
# Default Discovery Paths & Fast Format Sniffing
# ---------------------------------------------------------------------------
def default_harness_roots(home_dir: Path | str | None = None) -> dict[str, list[Path]]:
    """Return standard local session root directories/files per coding harness (CLI + Desktop)."""
    home = Path(home_dir) if home_dir is not None else Path.home()
    return {
        "claude": [home / ".claude" / "projects"],
        "codex": [
            home / ".codex" / "sessions",
            home / "Library" / "Application Support" / "Codex",
            home / ".config" / "Codex",
        ],
        "antigravity": [
            home / ".gemini" / "antigravity" / "brain",
            home / ".antigravity" / "brain",
        ],
        "pi": [home / ".pi" / "agent" / "sessions"],
        "omp": [home / ".omp" / "agent" / "sessions"],
        "opencode": [
            home / ".local" / "share" / "opencode" / "storage",
            home / ".local" / "share" / "opencode" / "opencode.db",
        ],
    }


def _is_sqlite_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, "rb") as f:
            return f.read(len(_SQLITE_MAGIC)) == _SQLITE_MAGIC
    except OSError:
        return False


def _is_opencode_sqlite(path: Path) -> bool:
    if not _is_sqlite_file(path):
        return False
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = {str(r[0]).lower() for r in cur.fetchall()}
        finally:
            conn.close()
        return {"session", "message", "part"}.issubset(tables)
    except Exception:
        return False


def is_opencode_storage_dir(path: Path) -> bool:
    """True if ``path`` looks like an OpenCode ``storage/`` directory (``message/`` + ``part/`` or ``session/``)."""
    if not path.is_dir():
        return False
    has_msg = (path / "message").is_dir()
    return (has_msg and (path / "part").is_dir()) or (has_msg and (path / "session").is_dir())


def _path_harness_hint(path: Path) -> str | None:
    low = str(path).replace("\\", "/").lower()
    if "/.omp/" in low:
        return "omp"
    if "/.pi/" in low:
        return "pi"
    if "/.claude/" in low:
        return "claude"
    if "/.codex/" in low or "/codex/" in low:
        return "codex"
    if "/antigravity/" in low:
        return "antigravity"
    if "/opencode/" in low:
        return "opencode"
    return None


def _classify_jsonl_objects(objs: list[dict[str, Any]], path: Path) -> str | None:
    hint = _path_harness_hint(path)
    for obj in objs:
        # Antigravity transcript.jsonl / transcript_full.jsonl
        src_u = str(obj.get("source") or "").upper()
        type_u = str(obj.get("type") or "").upper()
        if "step_index" in obj and src_u in _ANTIGRAVITY_SOURCES and type_u in _ANTIGRAVITY_TYPES:
            return "antigravity"
        if src_u in ("USER_EXPLICIT", "MODEL", "SYSTEM_SDK") and type_u in ("PLANNER_RESPONSE", "USER_INPUT", "CHECKPOINT"):
            return "antigravity"

        otype = obj.get("type")
        if otype in ("session_meta", "response_item", "event_msg", "turn_context"):
            if "payload" in obj or otype == "session_meta":
                return "codex"
        if otype == "session" and ("version" in obj or "cwd" in obj or "id" in obj):
            return "omp" if hint == "omp" else "pi"
        if otype in ("compaction", "branch_summary", "model_change", "thinking_level_change"):
            return "omp" if hint == "omp" else "pi"
        if otype == "custom" and obj.get("customType") == "committed-head":
            return "omp"
        if otype == "message" and isinstance(obj.get("message"), dict):
            m = obj["message"]
            if m.get("role") in ("user", "assistant", "toolResult", "system", "tool") and (
                "parentId" in obj or "id" in obj or "sections" in m or isinstance(m.get("content"), list)
            ):
                return "omp" if ("sections" in m or hint == "omp") else "pi"
        if otype in (
            "user",
            "assistant",
            "system",
            "progress",
            "file-history-snapshot",
            "api-request-shape",
            "summary",
            "compact_boundary",
        ):
            if any(k in obj for k in ("uuid", "parentUuid", "sessionId", "isSidechain", "message", "shape", "subtype")):
                return "claude"
        if isinstance(obj.get("info"), dict) and (isinstance(obj.get("messages"), list) or isinstance(obj.get("parts"), list)):
            return "opencode_json"
        if isinstance(obj.get("messages"), list) and obj["messages"]:
            return "generic_chat"
        if isinstance(obj.get("conversations"), list) and obj["conversations"]:
            return "generic_chat"
    return None


def _is_claude_export_obj(obj: Any) -> bool:
    if isinstance(obj, dict):
        return isinstance(obj.get("chat_messages"), list)
    if isinstance(obj, list):
        for item in obj[:8]:
            if isinstance(item, dict) and isinstance(item.get("chat_messages"), list):
                return True
    return False


def detect_session_file_format(path: Path) -> str | None:
    """Fast format sniffer for a single file.

    Returns one of ``"claude"``, ``"claude_export"``, ``"codex"``, ``"antigravity"``,
    ``"pi"``, ``"omp"``, ``"opencode_sqlite"``, ``"opencode_json"``, ``"generic_chat"``,
    or ``None`` for plain text / unrecognized files.
    """
    if not path.is_file():
        return None
    name_low = path.name.lower()
    if name_low.endswith((".db", ".sqlite", ".sqlite3")) or _is_sqlite_file(path):
        return "opencode_sqlite" if _is_opencode_sqlite(path) else None

    if name_low.endswith(".json"):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read(262144)
            # Quick structural sniff before full JSON load on large exports
            if '"chat_messages"' in raw:
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                if _is_claude_export_obj(obj):
                    return "claude_export"
                return None
            obj = json.loads(raw)
        except Exception:
            return None
        if _is_claude_export_obj(obj):
            return "claude_export"
        if isinstance(obj, dict):
            if isinstance(obj.get("info"), dict) and (isinstance(obj.get("messages"), list) or isinstance(obj.get("parts"), list)):
                return "opencode_json"
            if isinstance(obj.get("messages"), list) and obj["messages"]:
                return "generic_chat"
        return None

    if not (name_low.endswith(".jsonl") or name_low.endswith(".jsonl.gz")):
        return None

    objs: list[dict[str, Any]] = []
    try:
        with open_text_ro(path) as f:
            for _ in range(32):
                line = f.readline()
                if not line:
                    break
                s = line.strip()
                if not s:
                    continue
                try:
                    val = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(val, dict):
                    objs.append(val)
                    if len(objs) >= 12:
                        break
    except OSError:
        return None
    return _classify_jsonl_objects(objs, path)


def _walk_session_files(root_dir: Path, *, include_generic: bool = False) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    if is_opencode_storage_dir(root_dir):
        return [("opencode_dir", root_dir)]

    for root, dirs, files in os.walk(root_dir):
        dirs.sort()
        rpath = Path(root)
        if is_opencode_storage_dir(rpath):
            found.append(("opencode_dir", rpath))
            dirs[:] = []
            continue
        file_set = set(files)
        has_full_transcript = "transcript_full.jsonl" in file_set
        for fname in sorted(files):
            # Prefer untruncated transcript_full.jsonl over companion transcript.jsonl in the same dir
            if has_full_transcript and fname == "transcript.jsonl":
                continue
            low = fname.lower()
            if not low.endswith((".jsonl", ".jsonl.gz", ".json", ".db", ".sqlite", ".sqlite3")):
                continue
            fp = rpath / fname
            fmt = detect_session_file_format(fp)
            if fmt in NATIVE_FORMATS or (include_generic and fmt == "generic_chat"):
                found.append((fmt, fp))
    found.sort(key=lambda item: str(item[1]))
    return found


def discover_native_session_files(path: Path) -> list[tuple[str, Path]]:
    """Return deterministic sorted ``[(format_tag, path), ...]`` for all native session files under ``path``."""
    p = Path(path)
    if p.is_file():
        fmt = detect_session_file_format(p)
        return [(fmt, p)] if fmt in NATIVE_FORMATS else []
    if not p.is_dir():
        return []
    return _walk_session_files(p, include_generic=False)


def is_native_session_path(path: Path | str) -> bool:
    """True when ``path`` is a native coding-agent session file or directory."""
    p = Path(path)
    if not p.exists():
        return False
    if p.is_dir() and (p / "tokens.pt").is_file() and (p / "manifest.json").is_file():
        return False
    return bool(discover_native_session_files(p))


def iter_hashable_files_for_native_path(path: Path) -> list[Path]:
    """Return sorted concrete files inside a native session path for deterministic SHA-256 hashing."""
    items = discover_native_session_files(path)
    out: list[Path] = []
    seen: set[Path] = set()
    for fmt, target in items:
        if fmt == "opencode_dir":
            for fp in sorted(target.rglob("*.json")):
                if fp.is_file() and fp not in seen:
                    seen.add(fp)
                    out.append(fp)
        elif target.is_file() and target not in seen:
            seen.add(target)
            out.append(target)
    out.sort()
    return out


# ---------------------------------------------------------------------------
# Unified Parse Dispatcher & Collection API
# ---------------------------------------------------------------------------
def parse_session_source(
    path: Path,
    *,
    fmt: str | None = None,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    max_system_chars: int = DEFAULT_MAX_SYSTEM_CHARS,
    redact: bool = True,
    seen_system_blocks: dict[str, int] | None = None,
) -> tuple[list[ParsedSession], int, str]:
    """Parse a single session file or OpenCode storage directory into ``(sessions, corrupt_lines, harness)``."""
    p = Path(path)
    eff_fmt = fmt or ("opencode_dir" if is_opencode_storage_dir(p) else detect_session_file_format(p))
    kw = dict(
        max_tool_chars=max_tool_chars,
        max_system_chars=max_system_chars,
        redact=redact,
        seen_system_blocks=seen_system_blocks,
    )
    if eff_fmt == "claude":
        segs, bad = parse_claude_jsonl(p, **kw)
        return segs, bad, "claude"
    if eff_fmt == "claude_export":
        segs, bad = parse_claude_export_json(p, **kw)
        return segs, bad, "claude"
    if eff_fmt == "codex":
        segs, bad = parse_codex_jsonl(p, **kw)
        return segs, bad, "codex"
    if eff_fmt == "antigravity":
        segs, bad = parse_antigravity_jsonl(p, **kw)
        return segs, bad, "antigravity"
    if eff_fmt in ("pi", "omp"):
        segs, bad = parse_pi_omp_jsonl(p, eff_fmt, **kw)
        return segs, bad, eff_fmt
    if eff_fmt == "opencode_dir":
        segs, bad = parse_opencode_storage_dir(p, **kw)
        return segs, bad, "opencode"
    if eff_fmt == "opencode_sqlite":
        segs, bad = parse_opencode_sqlite(p, **kw)
        return segs, bad, "opencode"
    if eff_fmt == "opencode_json":
        segs, bad = parse_opencode_json_or_jsonl(p, **kw)
        return segs, bad, "opencode"
    if eff_fmt == "generic_chat":
        segs, bad = parse_generic_chat_jsonl(p, **kw)
        return segs, bad, "generic"
    return [], 0, "unknown"


def _discover_inputs_for_collect(
    *,
    sources: list[str] | tuple[str, ...] | None,
    paths: list[str | Path] | tuple[str | Path, ...] | None,
    home_dir: Path | str | None = None,
) -> list[tuple[str, Path]]:
    candidates: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()

    def _add(fmt: str, fp: Path) -> None:
        try:
            key = fp.resolve()
        except OSError:
            key = fp
        if key not in seen_paths:
            seen_paths.add(key)
            candidates.append((fmt, fp))

    if paths:
        for raw_p in paths:
            p = Path(raw_p).expanduser()
            if not p.exists():
                raise FileNotFoundError(f"session path not found: {raw_p}")
            if p.is_file():
                fmt = detect_session_file_format(p)
                if fmt is not None:
                    _add(fmt, p)
            elif p.is_dir():
                for fmt, fp in _walk_session_files(p, include_generic=True):
                    _add(fmt, fp)

    want_harnesses = list(sources) if sources is not None else ([] if paths else list(HARNESS_NAMES))
    if want_harnesses:
        roots = default_harness_roots(home_dir=home_dir)
        for h in want_harnesses:
            h_low = h.strip().lower()
            if h_low not in roots:
                raise ValueError(f"unknown harness {h!r} (expected one of {', '.join(HARNESS_NAMES)})")
            for root_p in roots[h_low]:
                if not root_p.exists():
                    continue
                for fmt, fp in discover_native_session_files(root_p):
                    _add(fmt, fp)
    return candidates


def collect_sessions(
    *,
    sources: list[str] | tuple[str, ...] | None = None,
    paths: list[str | Path] | tuple[str | Path, ...] | None = None,
    days: float | None = None,
    max_tokens: int | None = None,
    max_sessions: int | None = None,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    max_system_chars: int = DEFAULT_MAX_SYSTEM_CHARS,
    redact: bool = True,
    home_dir: Path | str | None = None,
    sort_newest_first: bool = True,
    now_ts: float | None = None,
) -> CollectResult:
    """Discover, parse, repair, redact, and filter coding-agent sessions."""
    candidates = _discover_inputs_for_collect(sources=sources, paths=paths, home_dir=home_dir)

    cutoff_ts: float | None = None
    if days is not None:
        if days <= 0:
            raise ValueError(f"--days must be > 0, got {days!r}")
        ref_now = time.time() if now_ts is None else float(now_ts)
        cutoff_ts = ref_now - float(days) * 86400.0

    def _mtime_of(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    if sort_newest_first:
        candidates.sort(key=lambda item: (-_mtime_of(item[1]), str(item[1])))
    else:
        candidates.sort(key=lambda item: str(item[1]))

    stats = CollectStats(redaction_enabled=bool(redact))
    seen_system_blocks: dict[str, int] = {}
    emitted: list[ParsedSession] = []
    tool_totals: Counter[str] = Counter()

    for fmt, fp in candidates:
        if cutoff_ts is not None and fmt not in ("opencode_dir", "opencode_sqlite") and _mtime_of(fp) < cutoff_ts:
            continue

        stats.files_scanned += 1
        segs, bad_lines, canon_src = parse_session_source(
            fp,
            fmt=fmt,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
        )
        stats.files_by_harness[canon_src] = stats.files_by_harness.get(canon_src, 0) + 1
        if bad_lines > 0:
            stats.corrupt_lines += bad_lines
            stats.corrupt_files.append(f"{fp} ({bad_lines} line{'s' if bad_lines != 1 else ''})")

        if not segs:
            stats.sessions_skipped += 1
            continue

        for seg in segs:
            if cutoff_ts is not None and seg.timestamp is not None and seg.timestamp < cutoff_ts:
                stats.sessions_skipped += 1
                continue
            stats.sessions_found += 1
            stats.sessions_parsed += 1

            est_tok = seg.estimated_tokens()
            if max_sessions is not None and len(emitted) >= max_sessions:
                stats.sessions_skipped += 1
                continue
            if max_tokens is not None and stats.estimated_tokens > 0 and (stats.estimated_tokens + est_tok) > max_tokens:
                stats.sessions_skipped += 1
                continue

            emitted.append(seg)
            stats.sessions_emitted += 1
            stats.repaired_turns += seg.repaired_turns
            stats.secrets_redacted += seg.secrets_redacted
            stats.truncated_tool_results += seg.truncated_tool_results
            stats.omitted_images += seg.omitted_images
            stats.estimated_tokens += est_tok
            tool_totals.update(seg.tool_counts)

    stats.tool_counts = dict(tool_totals.most_common())
    return CollectResult(sessions=emitted, stats=stats)


def iter_native_session_structured_docs(
    path: Path,
    default_cat: str,
    *,
    explicit_cat: bool = False,
    max_chars: int | None = None,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    max_system_chars: int = DEFAULT_MAX_SYSTEM_CHARS,
    redact: bool = True,
) -> Iterator[Any]:
    """Stream normalized ``StructuredDoc`` records directly from a native coding-agent session file or directory."""
    from fitq.text.chat import _message_char_len, _normalize_tool_calls
    from fitq.text.stream import StructuredDoc

    items = discover_native_session_files(path)
    seen_system_blocks: dict[str, int] = {}
    seen_chars = 0

    for fmt, fp in items:
        segs, _bad, _src = parse_session_source(
            fp,
            fmt=fmt,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
        )
        for seg in segs:
            norm_msgs: list[dict[str, Any]] = []
            for m in seg.messages:
                mc = dict(m)
                if isinstance(mc.get("tool_calls"), list):
                    mc["tool_calls"] = _normalize_tool_calls(mc["tool_calls"])
                norm_msgs.append(mc)
            cat = default_cat if explicit_cat else (seg.category or default_cat)
            doc = StructuredDoc(
                category=cat,
                messages=norm_msgs,
                text="",
                tools=seg.tools if seg.tools else None,
                sub_domain=None,
                sub_lang=None,
            )
            yield doc
            seen_chars += sum(_message_char_len(m) for m in norm_msgs)
            if max_chars is not None and seen_chars >= max_chars:
                return
