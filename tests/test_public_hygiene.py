# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Public repository hygiene gate: verifies zero local paths, private infrastructure references,
AI attribution headers, or internal codenames leak into tracked public source/spec/doc files."""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SCAN_DIRS = ("fitq", "reader2", "docs")
SCAN_ROOT_FILES = (
    "README.md",
    "SKILL.md",
    "CONTRIBUTING.md",
    "FORMAT.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "check_spec_20.py",
)
SKIP_SUFFIXES = frozenset({".pyc", ".pyo", ".so", ".dylib", ".dll", ".gz", ".npz", ".png", ".jpg", ".bin", ".fitq"})

# Generic public-safe patterns (never hardcode private hostnames or personal usernames in public tests;
# extra site-specific tokens may be passed via FITQ_HYGIENE_FORBIDDEN="tok1,tok2").
BANNED_PATTERNS: tuple[tuple[str, str], ...] = (
    ("local_users_path", r"/" + r"Users/[A-Za-z0-9._-]+"),
    ("local_home_path", r"/" + r"home/[A-Za-z0-9._-]+"),
    ("local_mnt_path", r"/" + r"mnt/[A-Za-z0-9._-]+"),
    ("scratch_ssd_path", r"scratch-" + r"ssd"),
    ("tailnet_domain", r"\.ts\.net\b"),
    ("ssh_config_ref", r"\.sshconfig\b"),
    ("private_ssh_host", r"\bssh-[a-z0-9_-]+\.[a-z0-9.-]+"),
    ("co_authored_by", r"Co-Authored-By\s*:"),
    (
        "ai_attribution",
        r"\b(?:generated|written|authored)\s+by\s+(?:an?\s+)?(?:ai|llm|claude|chatgpt|gpt-?\d|anthropic)\b",
    ),
    ("chatgpt_mention", r"\bchatgpt\b"),
    ("internal_ext_codename", r"\bEXT-\d+\b"),
    ("private_moat_ref", r"\bprivate[-_ ]?(?:heal|moat)\b|\boption\s+a\s+moat\b"),
)

# Legitimate files where session-collector parser names or API-key redaction patterns appear.
ANTHROPIC_ALLOWLIST = frozenset({
    "fitq/text/session_hygiene.py",
})
CLAUDE_ALLOWLIST = frozenset({
    "fitq/text/sessions.py",
    "fitq/text/session_parsers.py",
    "fitq/text/collect_cli.py",
    "fitq/budget/modes.py",
    "SKILL.md",
    "README.md",
    "CHANGELOG.md",
    "docs/CONVERTING.md",
})


def _collect_scan_files(root: Path = REPO_ROOT) -> list[Path]:
    files: list[Path] = []
    for dname in SCAN_DIRS:
        dpath = root / dname
        if not dpath.is_dir():
            continue
        for p in sorted(dpath.rglob("*")):
            if not p.is_file() or p.suffix.lower() in SKIP_SUFFIXES:
                continue
            if "__pycache__" in p.parts:
                continue
            files.append(p)
    for fname in SCAN_ROOT_FILES:
        fpath = root / fname
        if fpath.is_file():
            files.append(fpath)
    return files


def scan_text(
    rel_path: str,
    text: str,
    *,
    extra_tokens: tuple[str, ...] = (),
) -> list[tuple[str, str, str]]:
    """Return list of ``(rel_path, rule_name, matched_snippet)`` violations for ``text``."""
    violations: list[tuple[str, str, str]] = []
    for rule_name, pat in BANNED_PATTERNS:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m is not None:
            violations.append((rel_path, rule_name, m.group(0)))

    if rel_path not in ANTHROPIC_ALLOWLIST:
        m = re.search(r"\banthropic\b", text, flags=re.IGNORECASE)
        if m is not None:
            violations.append((rel_path, "anthropic_mention", m.group(0)))

    if rel_path not in CLAUDE_ALLOWLIST:
        m = re.search(r"\bclaude\b", text, flags=re.IGNORECASE)
        if m is not None:
            violations.append((rel_path, "claude_mention", m.group(0)))

    for tok in extra_tokens:
        if not tok:
            continue
        m = re.search(re.escape(tok), text, flags=re.IGNORECASE)
        if m is not None:
            violations.append((rel_path, f"env_forbidden:{tok}", m.group(0)))

    return violations


def test_public_repo_hygiene_zero_leaks():
    """Active public repo files contain zero local paths, private infra refs, AI attribution, or internal codenames."""
    files = _collect_scan_files(REPO_ROOT)
    assert len(files) >= 50, f"expected >= 50 scanned files, got {len(files)}"

    raw_extra = os.environ.get("FITQ_HYGIENE_FORBIDDEN", "")
    extra_tokens = tuple(t.strip() for t in raw_extra.split(",") if t.strip())

    offenders: list[tuple[str, str, str]] = []
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        txt = p.read_text(encoding="utf-8", errors="ignore")
        offenders.extend(scan_text(rel, txt, extra_tokens=extra_tokens))

    assert not offenders, (
        f"Public hygiene violations ({len(offenders)}): "
        + "; ".join(f"{path} [{rule}]={match!r}" for path, rule, match in offenders[:20])
    )


def test_public_hygiene_planted_faults_go_red():
    """Planted-fault RED controls: scanner catches synthetic local paths, AI attribution, SSH hosts, and codenames."""
    planted_cases = [
        ("fitq/example.py", "path = '" + "/Users" + "/alice/work'", "local_users_path"),
        ("fitq/example.py", "path = '" + "/home" + "/dev/repo'", "local_home_path"),
        ("fitq/example.py", "cache = '" + "/mnt" + "/data/cache'", "local_mnt_path"),
        ("docs/GUIDE.md", "Co-Authored-By: Example Bot <bot@example.com>", "co_authored_by"),
        ("docs/GUIDE.md", "See EXT-11 for internal diagnostics.", "internal_ext_codename"),
        ("README.md", "Connect to ssh-node01.internal.example for runs.", "private_ssh_host"),
        ("FORMAT.md", "Generated by ChatGPT during drafting.", "chatgpt_mention"),
        ("FORMAT.md", "Anthropic notes.", "anthropic_mention"),
        ("fitq/cli.py", "Claude helper output.", "claude_mention"),
    ]
    for rel, text, expected_rule in planted_cases:
        hits = scan_text(rel, text)
        hit_rules = {rule for _, rule, _ in hits}
        assert expected_rule in hit_rules, f"Planted fault {expected_rule!r} missed on {rel!r}: got {hits}"

    # Verify env-supplied forbidden tokens are enforced
    env_hits = scan_text("README.md", "host = labnode99", extra_tokens=("labnode99",))
    assert any(rule == "env_forbidden:labnode99" for _, rule, _ in env_hits)

    # Verify allowlisted session-collector files do not false-positive
    assert scan_text("fitq/text/session_hygiene.py", "Redacts Anthropic API keys.") == []
    assert scan_text("fitq/text/sessions.py", "Parse Claude session transcripts.") == []
