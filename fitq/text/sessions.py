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

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterator

from fitq.text.schema import TEXT_IO_ERRORS

from fitq.text.session_hygiene import (
    DEFAULT_DEDUP_COSINE,
    DEFAULT_MAX_SESSION_TOKENS,
    DEFAULT_MAX_SYSTEM_CHARS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_SESSION_TOKENS,
    DEFAULT_MAX_TOOL_CHARS,
    collect_active_repo_code_chunks,
    dedup_near_duplicate_sessions,
    parse_token_count,
)
from fitq.text.session_parsers import (
    ParsedSession,
    extract_encoded_project_slug,
    infer_project_hint_from_path,
    normalize_workspace_uri,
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
    project_name_from_cwd,
    slice_parsed_session,
)

HARNESS_NAMES: tuple[str, ...] = ("claude", "codex", "antigravity", "pi", "omp", "opencode")
SAMPLING_MODES: tuple[str, ...] = ("balanced", "recent", "all")
DEFAULT_SAMPLING_MODE = "balanced"
SMALL_SAMPLE_MIN_SESSIONS = 20
SMALL_SAMPLE_MIN_TOKENS = 100_000
DEFAULT_AUTO_RECENCY_DAYS: float = 90.0
DEFAULT_MAX_PROJECT_SHARE: float = 0.50
_TOOL_ERROR_RE = re.compile(
    r"(?i)(?:\btraceback\b|\bexception\b|\berror:\s|\bfatal:\s|command exited with code [1-9]|"
    r"exit (?:code|status) [1-9]|\bpermission denied\b|\bnot found\b|\bfailed\b)"
)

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
_SLUG_SEP_RE = re.compile(r"[/\\._\s]+")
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

    files_discovered: int = 0
    files_scanned: int = 0
    files_by_harness: dict[str, int] = field(default_factory=dict)
    sessions_found: int = 0
    sessions_parsed: int = 0
    sessions_emitted: int = 0
    sessions_skipped: int = 0
    skipped_short: int = 0
    skipped_project: int = 0
    skipped_dead_loops: int = 0
    capped_project_sessions: int = 0
    deduped_sessions: int = 0
    code_chunks_added: int = 0
    recency_days_applied: float | None = None
    recency_widened: bool = False
    sample_tasks: list[tuple[str, str]] = field(default_factory=list)
    sliced_marathons: int = 0
    stopped_early: bool = False
    sampling_mode: str = DEFAULT_SAMPLING_MODE
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_session_tokens: int = DEFAULT_MAX_SESSION_TOKENS
    min_session_tokens: int = DEFAULT_MIN_SESSION_TOKENS
    project_filters: list[str] = field(default_factory=list)
    exclude_project_filters: list[str] = field(default_factory=list)
    sessions_by_harness: dict[str, int] = field(default_factory=dict)
    tokens_by_harness: dict[str, int] = field(default_factory=dict)
    project_counts: dict[str, int] = field(default_factory=dict)
    earliest_timestamp: float | None = None
    latest_timestamp: float | None = None
    weeks_covered: int = 0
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
    ag_roots: list[Path] = [
        home / ".gemini" / "antigravity" / "brain",
        home / ".antigravity" / "brain",
    ]
    t3_ag_base = home / ".t3" / "userdata" / "providers" / "antigravity"
    if t3_ag_base.is_dir():
        for brain_dir in sorted(t3_ag_base.glob("*/antigravity-acp/brain")):
            if brain_dir.is_dir():
                ag_roots.append(brain_dir)
    return {
        "claude": [home / ".claude" / "projects"],
        "codex": [
            home / ".codex" / "sessions",
            home / "Library" / "Application Support" / "Codex",
            home / ".config" / "Codex",
        ],
        "antigravity": ag_roots,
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
    except TEXT_IO_ERRORS:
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


# ---------------------------------------------------------------------------
# Metadata-First Candidate Discovery, Multi-Project Filtering & Stratification
# ---------------------------------------------------------------------------
@dataclass
class _SessionCandidate:
    path: Path
    harness: str
    fmt_hint: str | None
    mtime: float
    size: int
    week_bucket: str
    project_hint: str
    encoded_slug: str | None = None
    slug_unambiguous: bool = False
    include_generic: bool = False


def _iso_week_bucket(ts: float) -> str:
    try:
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        iso = dt.isocalendar()
        return f"{iso[0]:04d}-W{iso[1]:02d}"
    except (OSError, OverflowError, ValueError):
        return "0000-W00"


def _slugify_path_text(text: str) -> str:
    return _SLUG_SEP_RE.sub("-", text.strip().lower()).strip("-")


def _norm_posix_lower(raw: str) -> str:
    s = normalize_workspace_uri(raw) or raw.strip()
    return s.replace("\\", "/").rstrip("/").lower() or "/"


def _is_path_like_project_spec(raw: str) -> bool:
    s = raw.strip()
    return s in (".", "..") or s.startswith(("~", "/", "./", "../", ".\\", "..\\")) or "/" in s or "\\" in s


@dataclass
class _ProjectRule:
    raw: str
    is_path: bool
    needle_low: str
    slug_needle: str
    path_variants: tuple[str, ...] = ()
    slug_variants: tuple[str, ...] = ()


class _ProjectFilter:
    """Multi-project matcher supporting repeatable/comma-separated substrings and folder paths."""

    def __init__(self, specs: list[str] | tuple[str, ...] | None) -> None:
        self.rules: list[_ProjectRule] = []
        self.raw_specs: list[str] = []
        if not specs:
            return
        seen: set[str] = set()
        for item in specs:
            for part in str(item).split(","):
                s = part.strip()
                if not s or s in seen:
                    continue
                seen.add(s)
                self.raw_specs.append(s)
                if _is_path_like_project_spec(s):
                    expanded = Path(s).expanduser()
                    p_variants: list[str] = []
                    for cand_p in (Path(os.path.abspath(str(expanded))), expanded.resolve()):
                        norm = _norm_posix_lower(str(cand_p))
                        if norm not in p_variants:
                            p_variants.append(norm)
                    # Some session directories replace each separator separately
                    # ("/.local" becomes "--local"). Keep the older compact spelling
                    # too, without collapsing literal dashes in discovered slugs.
                    s_variants = tuple(dict.fromkeys(
                        slug for v in p_variants
                        for slug in (_slugify_path_text(v), re.sub(r"[/\\._\s]", "-", v).strip("-"))
                        if slug
                    ))
                    self.rules.append(
                        _ProjectRule(
                            raw=s,
                            is_path=True,
                            needle_low=p_variants[0],
                            slug_needle=s_variants[0] if s_variants else "",
                            path_variants=tuple(p_variants),
                            slug_variants=s_variants,
                        )
                    )
                else:
                    low = s.lower()
                    self.rules.append(
                        _ProjectRule(
                            raw=s,
                            is_path=False,
                            needle_low=low,
                            slug_needle=_slugify_path_text(low),
                        )
                    )

    def __bool__(self) -> bool:
        return bool(self.rules)

    def _matches_rule(
        self,
        rule: _ProjectRule,
        *,
        cwd: str | None,
        project: str | None,
        path_str: str | None,
        encoded_slug: str | None,
    ) -> bool:
        cwd_variants: list[str] = []
        if cwd:
            nc = _norm_posix_lower(cwd)
            cwd_variants.append(nc)
            try:
                p_obj = Path(cwd)
                if p_obj.exists():
                    rc = _norm_posix_lower(str(p_obj.resolve()))
                    if rc not in cwd_variants:
                        cwd_variants.append(rc)
            except OSError:
                pass

        path_norm = _norm_posix_lower(path_str) if path_str else ""
        proj_low = (project or "").strip().lower()
        slug_norm = _slugify_path_text(encoded_slug) if encoded_slug else ""

        if rule.is_path:
            for pv in rule.path_variants:
                for cv in cwd_variants:
                    if cv == pv or cv.startswith(pv + "/"):
                        return True
                if path_norm and (path_norm == pv or path_norm.startswith(pv + "/")):
                    return True
            if slug_norm:
                for sv in rule.slug_variants:
                    if slug_norm == sv or slug_norm.startswith(sv + "-"):
                        return True
            return False

        # Plain case-insensitive name/substring rule
        needle = rule.needle_low
        s_needle = rule.slug_needle
        for cv in cwd_variants:
            if needle in cv:
                return True
        if proj_low and (needle in proj_low or (s_needle and s_needle in _slugify_path_text(proj_low))):
            return True
        if path_norm and needle in path_norm:
            return True
        if slug_norm and s_needle and s_needle in slug_norm:
            return True
        return False

    def matches(
        self,
        *,
        cwd: str | None = None,
        project: str | None = None,
        path: Path | str | None = None,
        encoded_slug: str | None = None,
    ) -> bool:
        if not self.rules:
            return True
        p_str = str(path) if path is not None else None
        return any(
            self._matches_rule(r, cwd=cwd, project=project, path_str=p_str, encoded_slug=encoded_slug)
            for r in self.rules
        )

    def can_fast_reject_candidate(self, cand: _SessionCandidate) -> bool:
        if not self.rules:
            return False
        if cand.slug_unambiguous and cand.encoded_slug:
            return not self.matches(
                cwd=None,
                project=cand.project_hint,
                path=cand.path,
                encoded_slug=cand.encoded_slug,
            )
        return False

    def peek_jsonl_cwd_reject(self, cand: _SessionCandidate) -> bool:
        """Fast 1-line header check for Codex/Pi/OMP JSONL so non-matching huge files skip full parsing."""
        if not self.rules or cand.slug_unambiguous:
            return False
        cwd_val = _peek_jsonl_cwd(cand.path, cand.harness)
        if cwd_val:
            return not self.matches(
                cwd=cwd_val,
                project=project_name_from_cwd(cwd_val),
                path=cand.path,
                encoded_slug=cand.encoded_slug,
            )
        return False


def _peek_jsonl_cwd(path: Path, harness: str) -> str | None:
    """Fast 1-line header check for Codex/Pi/OMP JSONL to read ``cwd`` without full parsing."""
    if harness not in ("codex", "pi", "omp"):
        return None
    low = path.name.lower()
    if not (low.endswith(".jsonl") or low.endswith(".jsonl.gz")):
        return None
    try:
        with open_text_ro(path) as f:
            for _ in range(3):
                line = f.readline()
                if not line:
                    break
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if not isinstance(obj, dict):
                    continue
                otype = obj.get("type")
                if otype == "session_meta" and isinstance(obj.get("payload"), dict):
                    raw_c = obj["payload"].get("cwd")
                    if isinstance(raw_c, str) and raw_c.strip():
                        return raw_c.strip()
                elif otype == "session" and isinstance(obj.get("cwd"), str) and obj["cwd"].strip():
                    return obj["cwd"].strip()
                break
    except Exception:
        return None
    return None


def _harness_accepts_filename(harness: str, fname: str) -> bool:
    low = fname.lower()
    if harness == "claude":
        return low.endswith((".jsonl", ".jsonl.gz")) or low == "conversations.json"
    if harness in ("codex", "antigravity", "pi", "omp"):
        return low.endswith((".jsonl", ".jsonl.gz"))
    if harness == "opencode":
        return low.endswith((".db", ".sqlite", ".sqlite3", ".json", ".jsonl", ".jsonl.gz"))
    return low.endswith((".jsonl", ".jsonl.gz", ".json", ".db", ".sqlite", ".sqlite3"))


def _make_candidate(
    fp: Path,
    *,
    harness: str,
    fmt_hint: str | None,
    include_generic: bool,
) -> _SessionCandidate | None:
    try:
        st = fp.stat()
    except OSError:
        return None
    if fmt_hint != "opencode_dir" and st.st_size == 0:
        return None
    slug, unambiguous = extract_encoded_project_slug(fp, harness)
    proj_hint = infer_project_hint_from_path(fp, harness)
    return _SessionCandidate(
        path=fp,
        harness=harness,
        fmt_hint=fmt_hint,
        mtime=float(st.st_mtime),
        size=int(st.st_size),
        week_bucket=_iso_week_bucket(float(st.st_mtime)),
        project_hint=proj_hint,
        encoded_slug=slug,
        slug_unambiguous=unambiguous,
        include_generic=include_generic,
    )


def _walk_candidates_fast(
    root_dir: Path,
    *,
    default_harness: str | None,
    include_generic: bool,
) -> list[_SessionCandidate]:
    """Metadata-only filesystem walk (``os.walk`` + ``os.stat``) with zero file reads."""
    out: list[_SessionCandidate] = []
    if is_opencode_storage_dir(root_dir):
        cand = _make_candidate(root_dir, harness="opencode", fmt_hint="opencode_dir", include_generic=include_generic)
        return [cand] if cand is not None else []

    for root, dirs, files in os.walk(root_dir):
        dirs.sort()
        rpath = Path(root)
        if is_opencode_storage_dir(rpath):
            cand = _make_candidate(rpath, harness="opencode", fmt_hint="opencode_dir", include_generic=include_generic)
            if cand is not None:
                out.append(cand)
            dirs[:] = []
            continue
        file_set = set(files)
        has_full_transcript = "transcript_full.jsonl" in file_set
        for fname in sorted(files):
            if has_full_transcript and fname == "transcript.jsonl":
                continue
            fp = rpath / fname
            h_eff = default_harness or _path_harness_hint(fp) or "generic"
            if default_harness is not None:
                if not _harness_accepts_filename(default_harness, fname):
                    continue
            else:
                if not fname.lower().endswith((".jsonl", ".jsonl.gz", ".json", ".db", ".sqlite", ".sqlite3")):
                    continue
            cand = _make_candidate(fp, harness=h_eff, fmt_hint=None, include_generic=include_generic)
            if cand is not None:
                out.append(cand)
    return out


def _discover_candidates_fast(
    *,
    sources: list[str] | tuple[str, ...] | None,
    paths: list[str | Path] | tuple[str | Path, ...] | None,
    home_dir: Path | str | None = None,
) -> list[_SessionCandidate]:
    candidates: list[_SessionCandidate] = []
    seen_paths: set[Path] = set()

    def _add(cand: _SessionCandidate | None) -> None:
        if cand is None:
            return
        try:
            key = cand.path.resolve()
        except OSError:
            key = cand.path
        if key not in seen_paths:
            seen_paths.add(key)
            candidates.append(cand)

    if paths:
        for raw_p in paths:
            p = Path(raw_p).expanduser()
            if not p.exists():
                raise FileNotFoundError(f"session path not found: {raw_p}")
            if p.is_file():
                h_eff = _path_harness_hint(p) or "generic"
                _add(_make_candidate(p, harness=h_eff, fmt_hint=None, include_generic=True))
            elif p.is_dir():
                for cand in _walk_candidates_fast(p, default_harness=None, include_generic=True):
                    _add(cand)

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
                if root_p.is_file():
                    if _harness_accepts_filename(h_low, root_p.name):
                        _add(_make_candidate(root_p, harness=h_low, fmt_hint=None, include_generic=False))
                elif root_p.is_dir():
                    for cand in _walk_candidates_fast(root_p, default_harness=h_low, include_generic=False):
                        _add(cand)
    return candidates


def _is_multi_session_container(cand: _SessionCandidate) -> bool:
    if cand.fmt_hint in ("opencode_dir", "opencode_sqlite"):
        return True
    low = cand.path.name.lower()
    return low.endswith((".db", ".sqlite", ".sqlite3")) or low == "conversations.json"


def _build_harness_stratified_queue(items: list[_SessionCandidate]) -> deque[_SessionCandidate]:
    """Order one harness's candidates by ``(week_bucket, project_bucket)`` round-robin, favoring fresher weeks slightly."""
    by_week_proj: dict[str, dict[str, deque[_SessionCandidate]]] = {}
    for c in items:
        by_week_proj.setdefault(c.week_bucket, {}).setdefault(c.project_hint, deque()).append(c)

    # Sort each leaf bucket newest-first deterministically
    weeks_ordered = sorted(by_week_proj.keys(), reverse=True)
    week_proj_rings: dict[str, deque[deque[_SessionCandidate]]] = {}
    for wk in weeks_ordered:
        proj_map = by_week_proj[wk]
        sorted_buckets: list[tuple[float, str, deque[_SessionCandidate]]] = []
        for p_name, dq in proj_map.items():
            ordered = sorted(dq, key=lambda c: (-c.mtime, str(c.path)))
            sorted_buckets.append((ordered[0].mtime, p_name, deque(ordered)))
        sorted_buckets.sort(key=lambda t: (-t[0], t[1]))
        week_proj_rings[wk] = deque(b for _, _, b in sorted_buckets)

    out: deque[_SessionCandidate] = deque()
    active_weeks = list(weeks_ordered)
    while active_weeks:
        next_active: list[str] = []
        for w_idx, wk in enumerate(active_weeks):
            ring = week_proj_rings[wk]
            if not ring:
                continue
            # Slight recency preference: newest week gets up to 2 picks per cycle when >= 3 weeks exist
            picks = 2 if (w_idx == 0 and len(active_weeks) >= 3) else 1
            for _ in range(picks):
                if not ring:
                    break
                proj_dq = ring.popleft()
                out.append(proj_dq.popleft())
                if proj_dq:
                    ring.append(proj_dq)
            if ring:
                next_active.append(wk)
        active_weeks = next_active
    return out


def _is_dead_loop_session(seg: ParsedSession) -> bool:
    """True for degenerate retry spin-loops (0 real assistant text, or >=6 tool errors with >=75% failure & tiny prose)."""
    asst_chars = 0
    tool_total = 0
    tool_errors = 0
    for m in seg.messages:
        role = str(m.get("role") or "")
        content = m.get("content")
        txt = content if isinstance(content, str) else ""
        if role == "assistant":
            asst_chars += len(txt.strip())
        elif role == "tool":
            tool_total += 1
            if txt and _TOOL_ERROR_RE.search(txt[:800]):
                tool_errors += 1
    if asst_chars == 0 and tool_total == 0:
        return True
    if tool_total >= 6 and (tool_errors / float(tool_total)) >= 0.75 and asst_chars < 160:
        return True
    return False


def _extract_sample_task_title(seg: ParsedSession, *, max_chars: int = 88) -> str | None:
    """Extract a clean single-line redacted opening user prompt snippet for human sanity-checking."""
    for m in seg.messages:
        if m.get("role") != "user":
            continue
        raw = m.get("content")
        if not isinstance(raw, str):
            continue
        s = " ".join(raw.strip().split())
        if len(s) < 8:
            continue
        if len(s) > max_chars:
            s = s[: max_chars - 1].rstrip() + "…"
        return s
    return None


def _apply_project_dominance_cap(
    sessions: list[ParsedSession],
    *,
    max_share: float = DEFAULT_MAX_PROJECT_SHARE,
) -> tuple[list[ParsedSession], int]:
    """Cap any single project to <= ``max_share`` of total tokens when >= 3 distinct projects exist."""
    if not sessions or max_share <= 0.0 or max_share >= 1.0:
        return sessions, 0
    by_proj_tok: dict[str, int] = {}
    for s in sessions:
        p = str(s.project or "").strip()
        if p:
            by_proj_tok[p] = by_proj_tok.get(p, 0) + s.estimated_tokens()
    if len(by_proj_tok) < 3:
        return sessions, 0

    tot_tok = sum(s.estimated_tokens() for s in sessions)
    if tot_tok <= 0:
        return sessions, 0
    # Compute token budget per project from the non-dominant remainder so no project exceeds max_share
    over_projs = {p for p, t in by_proj_tok.items() if t > max_share * tot_tok}
    if not over_projs:
        return sessions, 0

    other_tok = sum(s.estimated_tokens() for s in sessions if str(s.project or "").strip() not in over_projs)
    # Never choke a main repo down to match tiny stub projects; only cap when other projects have real substance
    if other_tok < max(25_000, SMALL_SAMPLE_MIN_TOKENS // 4):
        return sessions, 0
    # If one project has budget B and rest has O, B / (B + O) <= s => B <= O * s / (1 - s)
    per_proj_cap = max(1, int(other_tok * (max_share / max(1e-6, 1.0 - max_share)) / max(1, len(over_projs))))

    kept: list[ParsedSession] = []
    acc_tok: dict[str, int] = {}
    acc_cnt: dict[str, int] = {}
    dropped = 0
    for s in sessions:
        p = str(s.project or "").strip()
        if p in over_projs:
            et = s.estimated_tokens()
            if acc_cnt.get(p, 0) >= 1 and (acc_tok.get(p, 0) + et) > per_proj_cap:
                dropped += 1
                continue
            acc_tok[p] = acc_tok.get(p, 0) + et
            acc_cnt[p] = acc_cnt.get(p, 0) + 1
        kept.append(s)
    return kept, dropped


def split_sessions_chronological(
    sessions: list[ParsedSession],
    *,
    eval_frac: float = 0.15,
    min_eval_sessions: int = 2,
) -> tuple[list[ParsedSession], list[ParsedSession]]:
    """Split sessions by whole ``session_id`` holding out the newest ``eval_frac`` chronologically."""
    if not sessions or eval_frac <= 0.0:
        return list(sessions), []
    by_sid: dict[str, list[ParsedSession]] = {}
    for s in sessions:
        sid = s.session_id or s.origin_path or f"idx_{id(s)}"
        by_sid.setdefault(sid, []).append(s)
    if len(by_sid) < max(2, min_eval_sessions + 1):
        return list(sessions), []
    # Sort distinct sessions oldest -> newest by max timestamp
    ordered_sids = sorted(
        by_sid.keys(),
        key=lambda sid: (max(float(x.timestamp or 0.0) for x in by_sid[sid]), sid),
    )
    n_eval = max(int(min_eval_sessions), int(round(len(ordered_sids) * float(eval_frac))))
    n_eval = min(n_eval, len(ordered_sids) - 1)
    eval_sid_set = set(ordered_sids[-n_eval:])
    train_out = [s for s in sessions if (s.session_id or s.origin_path or f"idx_{id(s)}") not in eval_sid_set]
    eval_out = [s for s in sessions if (s.session_id or s.origin_path or f"idx_{id(s)}") in eval_sid_set]
    return train_out, eval_out


def list_discovered_projects(
    *,
    sources: list[str] | tuple[str, ...] | None = None,
    paths: list[str | Path] | tuple[str | Path, ...] | None = None,
    days: float | None = None,
    home_dir: Path | str | None = None,
    now_ts: float | None = None,
) -> list[dict[str, Any]]:
    """Fast metadata-only inventory of discovered projects across harnesses (zero full session parses)."""
    ref_now = time.time() if now_ts is None else float(now_ts)
    cutoff_ts: float | None = None
    if days is not None:
        if days <= 0:
            raise ValueError(f"--days must be > 0, got {days!r}")
        cutoff_ts = ref_now - float(days) * 86400.0

    raw_candidates = _discover_candidates_fast(sources=sources, paths=paths, home_dir=home_dir)
    agg: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for c in raw_candidates:
        if cutoff_ts is not None and not _is_multi_session_container(c) and c.mtime < cutoff_ts:
            continue
        pname = c.project_hint
        if (not pname or pname.startswith("_")) and c.harness in ("codex", "pi", "omp"):
            cwd_val = _peek_jsonl_cwd(c.path, c.harness)
            if cwd_val:
                pname = project_name_from_cwd(cwd_val)
        pname = pname or f"_{c.harness}"
        entry = agg.get(pname)
        if entry is None:
            entry = {
                "project": pname,
                "files": 0,
                "bytes": 0,
                "harnesses": Counter(),
                "latest_mtime": c.mtime,
                "_recent_paths": [],
            }
            agg[pname] = entry
        entry["files"] += 1
        entry["bytes"] += int(c.size)
        total_bytes += int(c.size)
        entry["harnesses"][c.harness] += 1
        entry["_recent_paths"].append((c.mtime, str(c.path)))
        if c.mtime > entry["latest_mtime"]:
            entry["latest_mtime"] = c.mtime

    out: list[dict[str, Any]] = []
    for entry in agg.values():
        entry["harnesses"] = dict(entry["harnesses"].most_common())
        entry["age_days"] = round(max(0.0, (ref_now - float(entry["latest_mtime"])) / 86400.0), 1)
        entry["share_bytes_pct"] = round(100.0 * float(entry["bytes"]) / float(max(1, total_bytes)), 1)
        rec = sorted(entry.pop("_recent_paths"), key=lambda x: -x[0])[:3]
        entry["sample_paths"] = [p for _, p in rec]
        out.append(entry)
    out.sort(key=lambda e: (-e["files"], -e["latest_mtime"], e["project"]))
    return out


def collect_sessions(
    *,
    sources: list[str] | tuple[str, ...] | None = None,
    paths: list[str | Path] | tuple[str | Path, ...] | None = None,
    days: float | None = None,
    max_tokens: int | str | None = None,
    max_session_tokens: int | str | None = DEFAULT_MAX_SESSION_TOKENS,
    min_session_tokens: int = DEFAULT_MIN_SESSION_TOKENS,
    max_sessions: int | None = None,
    sampling: str = DEFAULT_SAMPLING_MODE,
    projects: list[str] | tuple[str, ...] | None = None,
    exclude_projects: list[str] | tuple[str, ...] | None = None,
    dedup_cosine: float = DEFAULT_DEDUP_COSINE,
    include_code: bool = False,
    code_share: float = 0.20,
    auto_recency_days: float | None = None,
    max_project_share: float = DEFAULT_MAX_PROJECT_SHARE,
    filter_dead_loops: bool = True,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    max_system_chars: int = DEFAULT_MAX_SYSTEM_CHARS,
    redact: bool = True,
    home_dir: Path | str | None = None,
    sort_newest_first: bool = True,
    now_ts: float | None = None,
) -> CollectResult:
    """Discover, stratify, filter, slice, repair, redact, and collect coding-agent sessions."""
    sampling_low = str(sampling or DEFAULT_SAMPLING_MODE).strip().lower()
    if sampling_low not in SAMPLING_MODES:
        raise ValueError(f"unknown --sampling mode {sampling!r} (expected one of: {', '.join(SAMPLING_MODES)})")

    if max_tokens is None:
        eff_max_tokens = 0 if sampling_low == "all" else DEFAULT_MAX_TOKENS
    else:
        eff_max_tokens = parse_token_count(max_tokens, flag_name="--max-tokens")

    if max_session_tokens is None:
        eff_max_session_tokens = 0
    else:
        eff_max_session_tokens = parse_token_count(max_session_tokens, flag_name="--max-session-tokens")

    if min_session_tokens < 0:
        raise ValueError(f"--min-session-tokens must be >= 0, got {min_session_tokens!r}")
    if max_sessions is not None and max_sessions <= 0:
        raise ValueError(f"--max-sessions must be > 0, got {max_sessions!r}")
    if not (0.0 <= float(dedup_cosine) <= 1.0):
        raise ValueError(f"--dedup-threshold must be in [0.0, 1.0], got {dedup_cosine!r}")

    ref_now = time.time() if now_ts is None else float(now_ts)
    cutoff_ts: float | None = None
    recency_days_applied: float | None = None
    recency_widened = False
    if days is not None:
        if days < 0:
            raise ValueError(f"--days must be >= 0, got {days!r}")
        if days > 0:
            cutoff_ts = ref_now - float(days) * 86400.0
            recency_days_applied = float(days)

    proj_filter = _ProjectFilter(projects)
    excl_filter = _ProjectFilter(exclude_projects)
    # Reserve optional code share from conversation cap when --include-code is enabled (shortfall waterfall fills remainder)
    eff_convo_max_tokens = (
        int(round(eff_max_tokens * max(0.0, 1.0 - float(code_share))))
        if (include_code and eff_max_tokens > 0 and 0.0 < float(code_share) < 1.0)
        else eff_max_tokens
    )

    # 1. Fast metadata-only candidate discovery (os.walk + os.stat; zero file reads!)
    raw_candidates = _discover_candidates_fast(sources=sources, paths=paths, home_dir=home_dir)

    if cutoff_ts is None and auto_recency_days is not None and auto_recency_days > 0 and not paths:
        auto_cut = ref_now - float(auto_recency_days) * 86400.0
        recent_cands = [c for c in raw_candidates if _is_multi_session_container(c) or c.mtime >= auto_cut]
        if len(recent_cands) >= SMALL_SAMPLE_MIN_SESSIONS:
            cutoff_ts = auto_cut
            recency_days_applied = float(auto_recency_days)
        elif len(raw_candidates) > len(recent_cands):
            recency_widened = True

    candidates: list[_SessionCandidate] = []
    for c in raw_candidates:
        if cutoff_ts is not None and not _is_multi_session_container(c) and c.mtime < cutoff_ts:
            continue
        candidates.append(c)

    stats = CollectStats(
        files_discovered=len(candidates),
        sampling_mode=sampling_low,
        max_tokens=eff_max_tokens,
        max_session_tokens=eff_max_session_tokens,
        min_session_tokens=int(min_session_tokens),
        project_filters=list(proj_filter.raw_specs),
        exclude_project_filters=list(excl_filter.raw_specs),
        redaction_enabled=bool(redact),
        recency_days_applied=recency_days_applied,
        recency_widened=recency_widened,
    )

    seen_system_blocks: dict[str, int] = {}
    emitted: list[ParsedSession] = []
    tool_totals: Counter[str] = Counter()
    project_totals: Counter[str] = Counter()
    weeks_seen: set[tuple[int, int]] = set()
    budget_reached = False
    consecutive_over_cap = 0

    def _process_candidate(cand: _SessionCandidate) -> int:
        """Inspect and parse one candidate; returns estimated tokens added to emitted set."""
        nonlocal budget_reached, consecutive_over_cap

        # Fast-reject by unambiguous encoded directory slug without opening the file
        if proj_filter.can_fast_reject_candidate(cand):
            stats.skipped_project += 1
            return 0
        if excl_filter and cand.slug_unambiguous and cand.encoded_slug and excl_filter.matches(
            cwd=None, project=cand.project_hint, path=cand.path, encoded_slug=cand.encoded_slug,
        ):
            stats.skipped_project += 1
            return 0

        # Fast 1-line cwd header reject for Codex/Pi/OMP JSONL
        if proj_filter.peek_jsonl_cwd_reject(cand):
            stats.skipped_project += 1
            return 0

        eff_fmt = cand.fmt_hint or detect_session_file_format(cand.path)
        if eff_fmt is None:
            return 0
        if eff_fmt == "generic_chat" and not cand.include_generic:
            return 0

        stats.files_scanned += 1
        segs, bad_lines, canon_src = parse_session_source(
            cand.path,
            fmt=eff_fmt,
            max_tool_chars=max_tool_chars,
            max_system_chars=max_system_chars,
            redact=redact,
            seen_system_blocks=seen_system_blocks,
        )
        stats.files_by_harness[canon_src] = stats.files_by_harness.get(canon_src, 0) + 1
        if bad_lines > 0:
            stats.corrupt_lines += bad_lines
            stats.corrupt_files.append(f"{cand.path} ({bad_lines} line{'s' if bad_lines != 1 else ''})")

        if not segs:
            stats.sessions_skipped += 1
            return 0

        added_tokens = 0
        for seg in segs:
            if cutoff_ts is not None and seg.timestamp is not None and seg.timestamp < cutoff_ts:
                stats.sessions_skipped += 1
                continue
            if proj_filter and not proj_filter.matches(
                cwd=seg.cwd,
                project=seg.project,
                path=seg.origin_path,
                encoded_slug=cand.encoded_slug,
            ):
                stats.skipped_project += 1
                stats.sessions_skipped += 1
                continue
            if excl_filter and excl_filter.matches(
                cwd=seg.cwd,
                project=seg.project,
                path=seg.origin_path,
                encoded_slug=cand.encoded_slug,
            ):
                stats.skipped_project += 1
                stats.sessions_skipped += 1
                continue

            stats.sessions_found += 1
            stats.sessions_parsed += 1

            # Skip micro-stub sessions (< 200 estimated tokens) and dead retry spin-loops
            raw_tok = seg.estimated_tokens()
            if min_session_tokens > 0 and raw_tok < min_session_tokens:
                stats.skipped_short += 1
                stats.sessions_skipped += 1
                continue
            if filter_dead_loops and _is_dead_loop_session(seg):
                stats.skipped_dead_loops += 1
                stats.sessions_skipped += 1
                continue

            slices, was_sliced = slice_parsed_session(seg, eff_max_session_tokens)
            if was_sliced:
                stats.sliced_marathons += 1

            for sl in slices:
                if max_sessions is not None and len(emitted) >= max_sessions:
                    stats.sessions_skipped += 1
                    budget_reached = True
                    break

                est_tok = sl.estimated_tokens()
                if eff_convo_max_tokens > 0 and stats.estimated_tokens > 0 and (stats.estimated_tokens + est_tok) > eff_convo_max_tokens:
                    stats.sessions_skipped += 1
                    consecutive_over_cap += 1
                    remaining = eff_convo_max_tokens - stats.estimated_tokens
                    if (
                        remaining < max(min_session_tokens, 512)
                        or stats.estimated_tokens >= int(eff_convo_max_tokens * 0.95)
                        or consecutive_over_cap >= 5
                    ):
                        budget_reached = True
                        break
                    continue

                consecutive_over_cap = 0
                emitted.append(sl)
                added_tokens += est_tok
                stats.sessions_emitted += 1
                stats.repaired_turns += sl.repaired_turns
                stats.secrets_redacted += sl.secrets_redacted
                stats.truncated_tool_results += sl.truncated_tool_results
                stats.omitted_images += sl.omitted_images
                stats.estimated_tokens += est_tok
                stats.sessions_by_harness[sl.source] = stats.sessions_by_harness.get(sl.source, 0) + 1
                stats.tokens_by_harness[sl.source] = stats.tokens_by_harness.get(sl.source, 0) + est_tok
                tool_totals.update(sl.tool_counts)
                if sl.project:
                    project_totals[sl.project] += 1
                if sl.timestamp is not None and sl.timestamp > 0:
                    if stats.earliest_timestamp is None or sl.timestamp < stats.earliest_timestamp:
                        stats.earliest_timestamp = sl.timestamp
                    if stats.latest_timestamp is None or sl.timestamp > stats.latest_timestamp:
                        stats.latest_timestamp = sl.timestamp
                    try:
                        iso = datetime.fromtimestamp(sl.timestamp, tz=timezone.utc).isocalendar()
                        weeks_seen.add((iso[0], iso[1]))
                    except (OSError, OverflowError, ValueError):
                        pass

                if max_sessions is not None and len(emitted) >= max_sessions:
                    budget_reached = True
                    break
                if eff_convo_max_tokens > 0 and stats.estimated_tokens >= eff_convo_max_tokens:
                    budget_reached = True
                    break

            if budget_reached:
                break
        return added_tokens

    # 2. Iterate in chosen sampling order with immediate early stopping
    if sampling_low == "balanced":
        by_harness: dict[str, list[_SessionCandidate]] = {}
        for c in candidates:
            by_harness.setdefault(c.harness, []).append(c)

        queues: dict[str, deque[_SessionCandidate]] = {
            h: _build_harness_stratified_queue(items) for h, items in by_harness.items() if items
        }
        canonical_rank = {h: i for i, h in enumerate(HARNESS_NAMES)}
        harness_tokens: dict[str, int] = {h: 0 for h in queues}
        harness_tries: dict[str, int] = {h: 0 for h in queues}

        while queues and not budget_reached:
            # Deficit round-robin by emitted tokens prevents 1 giant harness from monopolizing the pack
            best_h = min(
                queues.keys(),
                key=lambda h: (harness_tokens[h], harness_tries[h], canonical_rank.get(h, 100), h),
            )
            cand = queues[best_h].popleft()
            if not queues[best_h]:
                del queues[best_h]
            harness_tries[best_h] += 1
            added = _process_candidate(cand)
            harness_tokens[best_h] += added

        if budget_reached and queues:
            stats.stopped_early = True
    else:
        if sort_newest_first:
            candidates.sort(key=lambda c: (-c.mtime, str(c.path)))
        else:
            candidates.sort(key=lambda c: str(c.path))

        for idx_c, cand in enumerate(candidates):
            if budget_reached:
                stats.stopped_early = True
                break
            _process_candidate(cand)
            if budget_reached and idx_c + 1 < len(candidates):
                stats.stopped_early = True
                break

    # 3. CPU near-duplicate session collapse (preserves sibling marathon slices & priority order)
    recount_needed = False
    if dedup_cosine > 0.0 and len(emitted) > 1:
        emitted, n_dedup = dedup_near_duplicate_sessions(emitted, max_cosine=float(dedup_cosine))
        if n_dedup > 0:
            stats.deduped_sessions = n_dedup
            recount_needed = True

    # 3b. Per-project dominance cap (disabled when user passed explicit --project filter)
    if not proj_filter and max_project_share > 0.0 and len(emitted) > 2:
        emitted, n_capped = _apply_project_dominance_cap(emitted, max_share=float(max_project_share))
        if n_capped > 0:
            stats.capped_project_sessions = n_capped
            recount_needed = True

    if recount_needed:
        stats.sessions_emitted = len(emitted)
        stats.estimated_tokens = sum(s.estimated_tokens() for s in emitted)
        stats.sessions_by_harness = {}
        stats.tokens_by_harness = {}
        stats.repaired_turns = 0
        stats.secrets_redacted = 0
        stats.truncated_tool_results = 0
        stats.omitted_images = 0
        stats.earliest_timestamp = None
        stats.latest_timestamp = None
        weeks_seen = set()
        tool_totals = Counter()
        project_totals = Counter()
        for s in emitted:
            et = s.estimated_tokens()
            stats.sessions_by_harness[s.source] = stats.sessions_by_harness.get(s.source, 0) + 1
            stats.tokens_by_harness[s.source] = stats.tokens_by_harness.get(s.source, 0) + et
            stats.repaired_turns += s.repaired_turns
            stats.secrets_redacted += s.secrets_redacted
            stats.truncated_tool_results += s.truncated_tool_results
            stats.omitted_images += s.omitted_images
            tool_totals.update(s.tool_counts)
            if s.project:
                project_totals[s.project] += 1
            if s.timestamp is not None and s.timestamp > 0:
                if stats.earliest_timestamp is None or s.timestamp < stats.earliest_timestamp:
                    stats.earliest_timestamp = s.timestamp
                if stats.latest_timestamp is None or s.timestamp > stats.latest_timestamp:
                    stats.latest_timestamp = s.timestamp
                try:
                    iso = datetime.fromtimestamp(s.timestamp, tz=timezone.utc).isocalendar()
                    weeks_seen.add((iso[0], iso[1]))
                except (OSError, OverflowError, ValueError):
                    pass

    # 4. Optional worktree-collapsed active-repo code slice with shortfall waterfall
    if include_code and emitted:
        cwds = [s.cwd for s in emitted if s.cwd]
        if eff_max_tokens > 0:
            code_budget = max(0, eff_max_tokens - stats.estimated_tokens)
        else:
            code_budget = int(round(stats.estimated_tokens * (float(code_share) / max(0.05, 1.0 - float(code_share)))))
        if code_budget > 0 and cwds:
            code_recs = collect_active_repo_code_chunks(cwds, max_tokens=code_budget, redact=redact)
            for cr in code_recs:
                if max_sessions is not None and len(emitted) >= max_sessions:
                    break
                ps_code = ParsedSession(
                    source=cr["source"],
                    origin_path=cr["session_id"],
                    messages=cr["messages"],
                    tools=[],
                    category=cr["category"],
                    timestamp=float(cr["timestamp"]),
                    cwd=None,
                    project=cr["project"],
                    session_id=cr["session_id"],
                    slice_index=0,
                    secrets_redacted=int(cr["secrets_redacted"]),
                )
                emitted.append(ps_code)
                et = int(cr["estimated_tokens"])
                stats.code_chunks_added += 1
                stats.sessions_emitted += 1
                stats.estimated_tokens += et
                stats.secrets_redacted += int(cr["secrets_redacted"])
                stats.sessions_by_harness["local_repo"] = stats.sessions_by_harness.get("local_repo", 0) + 1
                stats.tokens_by_harness["local_repo"] = stats.tokens_by_harness.get("local_repo", 0) + et
                if cr["project"]:
                    project_totals[cr["project"]] += 1

    stats.tool_counts = dict(tool_totals.most_common())
    stats.project_counts = dict(project_totals.most_common())
    stats.weeks_covered = len(weeks_seen)
    seen_samp: set[str] = set()
    for s in emitted:
        if len(stats.sample_tasks) >= 5:
            break
        if s.source == "local_repo":
            continue
        title = _extract_sample_task_title(s)
        if title and title not in seen_samp:
            seen_samp.add(title)
            stats.sample_tasks.append((str(s.project or s.source), title))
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
                session_id=seg.session_id,
                project=seg.project,
            )
            yield doc
            seen_chars += sum(_message_char_len(m) for m in norm_msgs)
            if max_chars is not None and seen_chars >= max_chars:
                return
