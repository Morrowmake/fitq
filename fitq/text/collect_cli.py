# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Standalone ``fitq collect`` CLI: gather and clean local coding-agent sessions for personal calibration."""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from fitq.text.session_hygiene import DEFAULT_MAX_SYSTEM_CHARS, DEFAULT_MAX_TOOL_CHARS
from fitq.text.sessions import CollectResult, HARNESS_NAMES, collect_sessions

DEFAULT_OUT_FILE = "fitq_personal_sessions.jsonl"


def _parse_from_list(raw_items: list[str] | None) -> list[str] | None:
    if not raw_items:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for part in str(item).split(","):
            name = part.strip().lower()
            if not name:
                continue
            if name not in HARNESS_NAMES:
                raise ValueError(
                    f"unknown --from harness {name!r} (expected comma-separated values from: {', '.join(HARNESS_NAMES)})"
                )
            if name not in seen:
                seen.add(name)
                out.append(name)
    return out or None


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq collect",
        description=(
            "Collect and normalize local coding-agent sessions into clean OpenAI-format JSONL "
            "for FITQ personal calibration (fitq convert MODEL OUT --personal-data FILE).\n\n"
            "Supports Claude (CLI + Desktop), Codex (CLI + Desktop), Antigravity (CLI + Desktop), "
            "Pi, OhMyPi (omp), and OpenCode out of the box, preserving all custom MCP tools, "
            "skills, and parallel tool calls while automatically redacting secrets."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  fitq collect --dry-run\n"
            "  fitq collect --from claude,codex,antigravity --days 30 --out my_sessions.jsonl\n"
            "  fitq collect ~/.claude/projects ~/.codex/sessions --max-tokens 500000 --out coding.jsonl\n"
            "  fitq convert MODEL OUT --bpw 3.2 --personal-data my_sessions.jsonl"
        ),
    )
    p.add_argument(
        "--from",
        dest="sources",
        action="append",
        default=None,
        metavar="HARNESSES",
        help=(
            f"Comma-separated harnesses to auto-discover from standard local folders "
            f"({', '.join(HARNESS_NAMES)}). Defaults to all 6 when no PATHS are given."
        ),
    )
    p.add_argument(
        "paths",
        nargs="*",
        metavar="PATHS",
        help="Optional session files or directories to scan directly (auto-detected by format).",
    )
    p.add_argument(
        "--out",
        default=None,
        metavar="FILE",
        help=f"Output .jsonl or .jsonl.gz file (default: {DEFAULT_OUT_FILE}; never written under --dry-run).",
    )
    p.add_argument(
        "--days",
        type=float,
        default=None,
        metavar="N",
        help="Only include sessions modified within the last N days.",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="Stop adding sessions once estimated tokens would exceed N.",
    )
    p.add_argument(
        "--max-sessions",
        type=int,
        default=None,
        metavar="N",
        help="Maximum number of normalized sessions to emit.",
    )
    p.add_argument(
        "--max-tool-chars",
        type=int,
        default=DEFAULT_MAX_TOOL_CHARS,
        metavar="N",
        help=f"Head+tail trim oversized tool results to N characters (default: {DEFAULT_MAX_TOOL_CHARS}; 0 disables).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Read-only scan: report sessions, detected tools, repaired turns, tokens, and redactions without writing.",
    )
    p.add_argument(
        "--no-redact",
        action="store_true",
        help="Disable built-in secret redaction (NOT recommended; secrets are redacted by default).",
    )
    return p


def _write_jsonl_atomic(sessions: list[Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    is_gz = out_path.name.lower().endswith(".gz")
    fd, tmp_name = tempfile.mkstemp(prefix=".fitq_collect_", suffix=".tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        if is_gz:
            with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
                for seg in sessions:
                    f.write(json.dumps(seg.to_jsonl_record(), ensure_ascii=False) + "\n")
        else:
            with open(tmp_path, "w", encoding="utf-8") as f:
                for seg in sessions:
                    f.write(json.dumps(seg.to_jsonl_record(), ensure_ascii=False) + "\n")
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def format_summary(res: CollectResult, *, dry_run: bool, out_path: Path | None) -> str:
    st = res.stats
    mode_tag = "DRY RUN (read-only, no files written)" if dry_run else "COLLECTED"
    lines: list[str] = [f"fitq collect — {mode_tag}"]

    if st.files_by_harness:
        by_h = ", ".join(f"{k}={v}" for k, v in sorted(st.files_by_harness.items()))
        lines.append(f"  Files scanned:          {st.files_scanned} ({by_h})")
    else:
        lines.append(f"  Files scanned:          {st.files_scanned}")

    lines.append(
        f"  Sessions:               found={st.sessions_found}, parsed={st.sessions_parsed}, "
        f"emitted={st.sessions_emitted}, skipped={st.sessions_skipped}"
    )
    lines.append(f"  Repaired turns:         {st.repaired_turns} (orphaned/interrupted tool calls cleaned)")
    lines.append(f"  Estimated tokens:       ~{st.estimated_tokens:,}")

    if st.redaction_enabled:
        verb = "would be redacted" if dry_run else "redacted"
        lines.append(f"  Secrets {verb}:  {st.secrets_redacted}")
    else:
        lines.append("  Secrets redaction:      DISABLED (--no-redact)")

    if st.truncated_tool_results or st.omitted_images:
        lines.append(
            f"  Hygiene cleanup:        truncated_tool_results={st.truncated_tool_results}, "
            f"omitted_images={st.omitted_images}"
        )

    if st.tool_counts:
        top_items = list(st.tool_counts.items())[:15]
        top_str = ", ".join(f"{name} ({cnt})" for name, cnt in top_items)
        extra = f" (+{len(st.tool_counts) - len(top_items)} more)" if len(st.tool_counts) > len(top_items) else ""
        lines.append(f"  Top detected tools:     {top_str}{extra}")
    else:
        lines.append("  Top detected tools:     none")

    if st.corrupt_lines > 0:
        lines.append(
            f"  WARNING: tolerated {st.corrupt_lines} corrupted/truncated JSON line(s) across "
            f"{len(st.corrupt_files)} file(s):"
        )
        for cf in st.corrupt_files[:10]:
            lines.append(f"    - {cf}")
        if len(st.corrupt_files) > 10:
            lines.append(f"    ... (+{len(st.corrupt_files) - 10} more)")

    if not dry_run and out_path is not None:
        lines.append(f"  Output written:         {out_path}")
        lines.append(f"  Next step:              fitq convert MODEL OUT --bpw 3.2 --personal-data {out_path}")
    return "\n".join(lines)


def main(argv: list[str] | None = None, *, home_dir: Path | str | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        sources = _parse_from_list(a.sources)
        if a.max_tokens is not None and a.max_tokens <= 0:
            raise ValueError(f"--max-tokens must be > 0, got {a.max_tokens}")
        if a.max_sessions is not None and a.max_sessions <= 0:
            raise ValueError(f"--max-sessions must be > 0, got {a.max_sessions}")
        if a.max_tool_chars < 0:
            raise ValueError(f"--max-tool-chars must be >= 0, got {a.max_tool_chars}")

        res = collect_sessions(
            sources=sources,
            paths=a.paths or None,
            days=a.days,
            max_tokens=a.max_tokens,
            max_sessions=a.max_sessions,
            max_tool_chars=a.max_tool_chars,
            max_system_chars=DEFAULT_MAX_SYSTEM_CHARS,
            redact=not a.no_redact,
            home_dir=home_dir,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"fitq collect: {exc}", file=sys.stderr)
        return 2

    out_path: Path | None = None
    if not a.dry_run:
        out_path = Path(a.out or DEFAULT_OUT_FILE).expanduser()
        if res.sessions:
            _write_jsonl_atomic(res.sessions, out_path)
        else:
            print(format_summary(res, dry_run=False, out_path=None))
            print("fitq collect: no usable sessions found; output file was not written.", file=sys.stderr)
            return 1

    print(format_summary(res, dry_run=bool(a.dry_run), out_path=out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
