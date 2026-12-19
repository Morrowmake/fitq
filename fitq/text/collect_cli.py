# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Standalone ``fitq collect`` CLI: gather and clean local coding-agent sessions for personal calibration."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from fitq.text.session_hygiene import (
    DEFAULT_DEDUP_COSINE,
    DEFAULT_MAX_SESSION_TOKENS,
    DEFAULT_MAX_SYSTEM_CHARS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_TOOL_CHARS,
    DEFAULT_MIN_SESSION_TOKENS,
    parse_token_count,
)
from fitq.text.sessions import (
    CollectResult,
    DEFAULT_AUTO_RECENCY_DAYS,
    DEFAULT_MAX_PROJECT_SHARE,
    DEFAULT_SAMPLING_MODE,
    HARNESS_NAMES,
    SAMPLING_MODES,
    SMALL_SAMPLE_MIN_SESSIONS,
    SMALL_SAMPLE_MIN_TOKENS,
    collect_sessions,
    list_discovered_projects,
    split_sessions_chronological,
)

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


def _parse_project_list(raw_items: list[str] | None) -> list[str] | None:
    if not raw_items:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for part in str(item).split(","):
            s = part.strip()
            if not s:
                continue
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out or None


def _fmt_tok_short(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq collect",
        description=(
            "Collect and normalize local coding-agent sessions into clean OpenAI-format JSONL "
            "for FITQ personalized quantization (fitq convert MODEL OUT --bpw 3.2 --personalize FILE).\n\n"
            "Supports Claude (CLI + Desktop), Codex (CLI + Desktop), Antigravity (CLI + Desktop), "
            "Pi, OhMyPi (omp), and OpenCode out of the box, preserving all custom MCP tools, "
            "skills, and parallel tool calls while automatically redacting secrets."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  fitq collect --dry-run\n"
            "  fitq collect --from claude,codex,antigravity --days 30 --out my_sessions.jsonl\n"
            "  fitq collect --project my-rust-app --project . --max-tokens 2M --out app.jsonl\n"
            "  fitq collect --sampling recent --max-tokens 500K --max-session-tokens 16K --out coding.jsonl\n"
            "  fitq convert MODEL OUT --bpw 3.2 --personalize my_sessions.jsonl"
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
        "-o",
        "--out",
        default=None,
        metavar="FILE",
        help=f"Output .jsonl or .jsonl.gz file (default: {DEFAULT_OUT_FILE}; never written under --dry-run).",
    )
    p.add_argument(
        "--sampling",
        choices=SAMPLING_MODES,
        default=DEFAULT_SAMPLING_MODE,
        help=(
            f"Session sampling strategy (default: {DEFAULT_SAMPLING_MODE}): "
            "'balanced' stratifies across harnesses/weeks/projects and stops early at --max-tokens; "
            "'recent' takes newest files first; 'all' scans all matching files (unlimited tokens unless --max-tokens is set)."
        ),
    )
    p.add_argument(
        "--project",
        dest="projects",
        action="append",
        default=None,
        metavar="NAME_OR_PATH",
        help=(
            "Filter to specific project(s). Repeatable and comma-separated (e.g. --project api,frontend --project .). "
            "Accepts case-insensitive substrings or folder paths."
        ),
    )
    p.add_argument(
        "--exclude-project",
        dest="exclude_projects",
        action="append",
        default=None,
        metavar="NAME_OR_PATH",
        help=(
            "Exclude specific project(s). Repeatable and comma-separated (e.g. --exclude-project tmp,personal-notes)."
        ),
    )
    p.add_argument(
        "--list-projects",
        action="store_true",
        help="Read-only metadata inventory of discovered projects/harnesses without parsing or writing.",
    )
    p.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit machine-readable JSON (with --list-projects).",
    )
    p.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Non-interactive mode: skip the interactive project picker on TTY.",
    )
    p.add_argument(
        "--max-project-share",
        type=float,
        default=DEFAULT_MAX_PROJECT_SHARE,
        metavar="FRAC",
        help=(
            f"Cap any single project to <= FRAC of emitted tokens when >= 3 projects exist "
            f"(default: {DEFAULT_MAX_PROJECT_SHARE}; 0 disables; auto-disabled with explicit --project)."
        ),
    )
    p.add_argument(
        "--keep-dead-loops",
        action="store_true",
        help="Keep degenerate 0-text aborts and high-error retry spin-loops (filtered by default).",
    )
    p.add_argument(
        "--eval-out",
        default=None,
        metavar="FILE",
        help="Hold out the newest sessions chronologically (by whole session_id) into FILE for personal eval.",
    )
    p.add_argument(
        "--eval-frac",
        type=float,
        default=0.15,
        metavar="FRAC",
        help="Fraction of newest distinct sessions held out for --eval-out (default: 0.15).",
    )
    p.add_argument(
        "--dedup-threshold",
        type=float,
        default=DEFAULT_DEDUP_COSINE,
        metavar="COS",
        help=(
            f"Collapse near-duplicate sessions above cosine similarity COS on CPU "
            f"(default: {DEFAULT_DEDUP_COSINE}; 0 disables)."
        ),
    )
    p.add_argument(
        "--include-code",
        action="store_true",
        help=(
            "Also include ~20%% clean source files from active git repos discovered in session cwds "
            "(worktrees collapsed to canonical roots, shortfall waterfall fills remaining budget)."
        ),
    )
    p.add_argument(
        "--days",
        type=float,
        default=None,
        metavar="N",
        help=(
            f"Only include sessions modified within the last N days "
            f"(default: auto last {int(DEFAULT_AUTO_RECENCY_DAYS)}d, widening if < {SMALL_SAMPLE_MIN_SESSIONS} files; 0 = all time)."
        ),
    )
    p.add_argument(
        "--all-time",
        action="store_true",
        help="Include all historical sessions regardless of age (same as --days 0).",
    )
    p.add_argument(
        "--max-tokens",
        type=str,
        default=None,
        metavar="N",
        help=(
            f"Stop collecting once estimated tokens reach N (default: {DEFAULT_MAX_TOKENS:,} / 2M; "
            "accepts K/M/G suffixes like 500K or 2M; 0 = unlimited; defaults to 0 under --sampling all)."
        ),
    )
    p.add_argument(
        "--max-session-tokens",
        type=str,
        default=str(DEFAULT_MAX_SESSION_TOKENS),
        metavar="N",
        help=(
            f"Slice oversized marathon sessions into clean early+late windows (~N/2 each; "
            f"default: {DEFAULT_MAX_SESSION_TOKENS:,}; accepts K/M suffixes like 16K or 64K; 0 = uncapped)."
        ),
    )
    p.add_argument(
        "--min-session-tokens",
        type=int,
        default=DEFAULT_MIN_SESSION_TOKENS,
        metavar="N",
        help=f"Skip micro-stub sessions below N estimated tokens (default: {DEFAULT_MIN_SESSION_TOKENS}; 0 disables).",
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
        help="Read-only scan: report sampling coverage, projects, tools, tokens, and redactions without writing.",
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

    tok_cap_s = f"{st.max_tokens:,}" if st.max_tokens > 0 else "unlimited"
    ses_cap_s = f"{st.max_session_tokens:,}" if st.max_session_tokens > 0 else "uncapped"
    lines.append(
        f"  Sampling & caps:        mode={st.sampling_mode}, max_tokens={tok_cap_s}, "
        f"max_session_tokens={ses_cap_s}, min_session_tokens={st.min_session_tokens}"
    )

    if st.project_filters:
        lines.append(f"  Project filter:         {', '.join(st.project_filters)}")
    if st.exclude_project_filters:
        lines.append(f"  Excluded projects:      {', '.join(st.exclude_project_filters)}")

    early_tag = " (early stop)" if st.stopped_early else ""
    disc_part = f" / {st.files_discovered:,} discovered{early_tag}" if st.files_discovered > 0 else ""
    if st.files_by_harness:
        by_h = ", ".join(f"{k}={v}" for k, v in sorted(st.files_by_harness.items()))
        lines.append(f"  Files inspected:        {st.files_scanned:,}{disc_part} ({by_h})")
    else:
        lines.append(f"  Files inspected:        {st.files_scanned:,}{disc_part}")

    extra_ses = f"skipped_short={st.skipped_short}, sliced_marathons={st.sliced_marathons}"
    if st.skipped_project > 0:
        extra_ses += f", skipped_project={st.skipped_project}"
    lines.append(
        f"  Sessions:               emitted={st.sessions_emitted}, found={st.sessions_found}, "
        f"parsed={st.sessions_parsed}, skipped={st.sessions_skipped} ({extra_ses})"
    )
    lines.append(f"  Estimated tokens:       ~{st.estimated_tokens:,}")

    if st.tokens_by_harness:
        tot_t = max(1, st.estimated_tokens)
        parts: list[str] = []
        for h_name, h_tok in sorted(st.tokens_by_harness.items(), key=lambda kv: (-kv[1], kv[0])):
            pct = 100.0 * h_tok / tot_t
            h_ses = st.sessions_by_harness.get(h_name, 0)
            parts.append(f"{h_name}={pct:.1f}% (~{_fmt_tok_short(h_tok)} tok, {h_ses} ses)")
        lines.append(f"  Harness share:          {', '.join(parts)}")

    if st.project_counts:
        top_proj = list(st.project_counts.items())[:8]
        proj_str = ", ".join(f"{name} ({cnt})" for name, cnt in top_proj)
        extra_p = f" (+{len(st.project_counts) - len(top_proj)} more)" if len(st.project_counts) > len(top_proj) else ""
        lines.append(f"  Projects covered:       {len(st.project_counts)} distinct — {proj_str}{extra_p}")
    else:
        lines.append("  Projects covered:       0 distinct")

    if st.earliest_timestamp is not None and st.latest_timestamp is not None:
        d_start = datetime.fromtimestamp(st.earliest_timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
        d_end = datetime.fromtimestamp(st.latest_timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
        wk_lbl = "week" if st.weeks_covered == 1 else "weeks"
        lines.append(f"  Date span:              {d_start} .. {d_end} ({st.weeks_covered} {wk_lbl})")
    else:
        lines.append("  Date span:              none")

    lines.append(f"  Repaired turns:         {st.repaired_turns} (orphaned/interrupted tool calls cleaned)")

    if st.redaction_enabled:
        verb = "would be redacted" if dry_run else "redacted"
        lines.append(f"  Secrets {verb}:  {st.secrets_redacted}")
    else:
        lines.append("  Secrets redaction:      DISABLED (--no-redact)")

    if st.truncated_tool_results or st.omitted_images or st.sliced_marathons or st.skipped_short or st.skipped_dead_loops or st.capped_project_sessions or st.deduped_sessions or st.code_chunks_added:
        extra_hc = ""
        if st.skipped_dead_loops:
            extra_hc += f", skipped_dead_loops={st.skipped_dead_loops}"
        if st.capped_project_sessions:
            extra_hc += f", capped_project_sessions={st.capped_project_sessions}"
        if st.deduped_sessions:
            extra_hc += f", deduped_sessions={st.deduped_sessions}"
        if st.code_chunks_added:
            extra_hc += f", code_chunks_added={st.code_chunks_added}"
        lines.append(
            f"  Hygiene cleanup:        truncated_tool_results={st.truncated_tool_results}, "
            f"omitted_images={st.omitted_images}, sliced_marathons={st.sliced_marathons}, "
            f"skipped_short={st.skipped_short}{extra_hc}"
        )

    if st.recency_days_applied is not None:
        lines.append(f"  Recency window:         last {st.recency_days_applied:g} days")
    elif st.recency_widened:
        lines.append(f"  Recency window:         auto-widened to all history (< {SMALL_SAMPLE_MIN_SESSIONS} recent files)")

    if st.sample_tasks:
        lines.append("  Sample tasks (sanity check):")
        for proj_lbl, title in st.sample_tasks[:5]:
            lines.append(f"    - [{proj_lbl}] {title}")

    if st.tool_counts:
        top_items = list(st.tool_counts.items())[:15]
        top_str = ", ".join(f"{name} ({cnt})" for name, cnt in top_items)
        extra = f" (+{len(st.tool_counts) - len(top_items)} more)" if len(st.tool_counts) > len(top_items) else ""
        lines.append(f"  Top detected tools:     {top_str}{extra}")
    else:
        lines.append("  Top detected tools:     none")

    if st.sessions_emitted < SMALL_SAMPLE_MIN_SESSIONS or st.estimated_tokens < SMALL_SAMPLE_MIN_TOKENS:
        lines.append(
            f"  WARNING: small sample ({st.sessions_emitted} sessions, ~{st.estimated_tokens:,} estimated tokens; "
            f"recommended >= {SMALL_SAMPLE_MIN_SESSIONS} sessions and >= {SMALL_SAMPLE_MIN_TOKENS:,} tokens) "
            "— consider widening --days or adding harnesses."
        )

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
        lines.append(f"  Next step:              fitq convert MODEL OUT --bpw 3.2 --personalize {out_path}")
    return "\n".join(lines)


def _format_project_inventory_table(inv: list[dict[str, Any]], *, numbered: bool = False) -> str:
    lines = [f"fitq collect — PROJECT INVENTORY ({len(inv)} project bucket(s))"]
    for idx, row in enumerate(inv[:40], start=1):
        h_str = ", ".join(f"{k}={v}" for k, v in row["harnesses"].items())
        dt_s = datetime.fromtimestamp(row["latest_mtime"], tz=timezone.utc).strftime("%Y-%m-%d")
        mb = row["bytes"] / (1024.0 * 1024.0)
        flags: list[str] = []
        if float(row.get("share_bytes_pct") or 0.0) >= 50.0 and len(inv) >= 3:
            flags.append(f"{row['share_bytes_pct']:.0f}% share")
        if float(row.get("age_days") or 0.0) > DEFAULT_AUTO_RECENCY_DAYS:
            flags.append(f">{int(DEFAULT_AUTO_RECENCY_DAYS)}d old")
        flag_s = f"  [{', '.join(flags)}]" if flags else ""
        pfx = f"  [{idx:2d}] " if numbered else "  "
        lines.append(
            f"{pfx}{row['project']:30s} files={row['files']:4d} size={mb:6.1f} MB  latest={dt_s}  ({h_str}){flag_s}"
        )
    if len(inv) > 40:
        lines.append(f"  ... (+{len(inv) - 40} more)")
    return "\n".join(lines)


def _prompt_interactive_projects(
    inv: list[dict[str, Any]],
    *,
    input_fn: Any = input,
) -> tuple[list[str] | None, list[str] | None, bool, bool]:
    """Prompt on TTY to confirm/select discovered projects. Returns (include, exclude, all_time, cancelled)."""
    print(_format_project_inventory_table(inv, numbered=True))
    print(
        f"Select projects [Enter = active last {int(DEFAULT_AUTO_RECENCY_DAYS)}d, "
        "'all' = all history, numbers e.g. 1,2, '-3,-4' to exclude, 'q' to cancel]: ",
        end="",
        flush=True,
    )
    try:
        raw = str(input_fn("")).strip()
    except (EOFError, KeyboardInterrupt):
        print("")
        return None, None, False, True
    if not raw:
        return None, None, False, False
    low = raw.lower()
    if low in ("q", "quit", "cancel"):
        return None, None, False, True
    if low in ("all", "*"):
        return None, None, True, False

    inc: list[str] = []
    exc: list[str] = []
    shown = inv[:40]
    for tok in raw.replace(" ", ",").split(","):
        t = tok.strip()
        if not t:
            continue
        is_neg = t.startswith("-")
        body = t[1:] if is_neg else t
        if body.isdigit():
            i = int(body)
            if 1 <= i <= len(shown):
                pname = str(shown[i - 1]["project"])
                (exc if is_neg else inc).append(pname)
        else:
            (exc if is_neg else inc).append(body)
    return (inc or None), (exc or None), False, False


def main(argv: list[str] | None = None, *, home_dir: Path | str | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        sources = _parse_from_list(a.sources)
        projects = _parse_project_list(a.projects)
        exclude_projects = _parse_project_list(a.exclude_projects)
        eff_days = 0.0 if a.all_time else a.days
        if a.list_projects:
            inv = list_discovered_projects(
                sources=sources,
                paths=a.paths or None,
                days=(eff_days if (eff_days is not None and eff_days > 0) else None),
                home_dir=home_dir,
            )
            if a.json_output:
                print(json.dumps({"projects": inv}, indent=2))
            else:
                print(_format_project_inventory_table(inv, numbered=False))
            return 0
        if not (0.0 <= float(a.max_project_share) < 1.0):
            raise ValueError(f"--max-project-share must be in [0.0, 1.0), got {a.max_project_share}")
        if not (0.0 < float(a.eval_frac) < 0.5):
            raise ValueError(f"--eval-frac must be in (0.0, 0.5), got {a.eval_frac}")
        max_tokens_val = (
            parse_token_count(a.max_tokens, flag_name="--max-tokens")
            if a.max_tokens is not None
            else None
        )
        max_session_tokens_val = parse_token_count(a.max_session_tokens, flag_name="--max-session-tokens")
        if a.max_sessions is not None and a.max_sessions <= 0:
            raise ValueError(f"--max-sessions must be > 0, got {a.max_sessions}")
        if a.min_session_tokens < 0:
            raise ValueError(f"--min-session-tokens must be >= 0, got {a.min_session_tokens}")
        if a.max_tool_chars < 0:
            raise ValueError(f"--max-tool-chars must be >= 0, got {a.max_tool_chars}")

        # Interactive TTY project picker when user didn't pass explicit filters, paths, --yes, or --dry-run
        if (
            not a.yes
            and not a.dry_run
            and not projects
            and not exclude_projects
            and not a.paths
            and sys.stdin.isatty()
            and sys.stdout.isatty()
        ):
            inv = list_discovered_projects(
                sources=sources,
                days=(eff_days if (eff_days is not None and eff_days > 0) else None),
                home_dir=home_dir,
            )
            if len(inv) >= 2:
                inc_p, exc_p, pick_all, cancelled = _prompt_interactive_projects(inv)
                if cancelled:
                    print("fitq collect: cancelled.", file=sys.stderr)
                    return 0
                if inc_p:
                    projects = inc_p
                if exc_p:
                    exclude_projects = exc_p
                if pick_all:
                    eff_days = 0.0

        auto_rec = DEFAULT_AUTO_RECENCY_DAYS if (eff_days is None and not a.paths) else None
        res = collect_sessions(
            sources=sources,
            paths=a.paths or None,
            days=eff_days,
            max_tokens=max_tokens_val,
            max_session_tokens=max_session_tokens_val,
            min_session_tokens=a.min_session_tokens,
            max_sessions=a.max_sessions,
            sampling=a.sampling,
            projects=projects,
            exclude_projects=exclude_projects,
            dedup_cosine=a.dedup_threshold,
            include_code=bool(a.include_code),
            auto_recency_days=auto_rec,
            max_project_share=float(a.max_project_share),
            filter_dead_loops=not bool(a.keep_dead_loops),
            max_tool_chars=a.max_tool_chars,
            max_system_chars=DEFAULT_MAX_SYSTEM_CHARS,
            redact=not a.no_redact,
            home_dir=home_dir,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"fitq collect: {exc}", file=sys.stderr)
        return 2

    out_path: Path | None = None
    eval_out_path: Path | None = None
    eval_count = 0
    if not a.dry_run:
        out_path = Path(a.out or DEFAULT_OUT_FILE).expanduser()
        if res.sessions:
            if a.eval_out:
                train_s, eval_s = split_sessions_chronological(res.sessions, eval_frac=float(a.eval_frac))
                _write_jsonl_atomic(train_s, out_path)
                if eval_s:
                    eval_out_path = Path(a.eval_out).expanduser()
                    _write_jsonl_atomic(eval_s, eval_out_path)
                    eval_count = len(eval_s)
            else:
                _write_jsonl_atomic(res.sessions, out_path)
        else:
            print(format_summary(res, dry_run=False, out_path=None))
            print("fitq collect: no usable sessions found; output file was not written.", file=sys.stderr)
            return 1

    print(format_summary(res, dry_run=bool(a.dry_run), out_path=out_path))
    if eval_out_path is not None:
        print(f"  Held-out eval written:  {eval_out_path} ({eval_count} newest session slice(s), zero session overlap)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
