# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Torture-test suite for ``fitq collect``, 6 native coding-agent parsers, hygiene/redaction, and ``--personal-data`` auto-detect."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from typing import Any

import pytest

from fitq import cli as fq_cli
from fitq import quantize as fq_quantize
from fitq.budget import modes as fq_modes
from fitq.text import collect_cli, ingest as fq_ingest, sessions as fq_sessions
from fitq.text.session_hygiene import (
    IMAGE_OMITTED_TOKEN,
    LATE_SLICE_USER_BRIDGE,
    REDACTED_TOKEN,
    canonicalize_tool_arguments,
    dedup_and_cap_system_prompt,
    parse_token_count,
    redact_secrets,
    repair_tool_turn_sequence,
    slice_marathon_messages,
    trim_tool_result,
)

# Synthetic planted secrets (obviously fake, matching real credential shapes)
PLANTED_SECRETS = {
    "openai_sk": "sk-proj-TestKey9876543210abcdefghijklmnop",
    "anthropic_sk": "sk-ant-api03-FakeSecretValue1234567890abcd",
    "gh_pat": "ghp_1234567890abcdefghijklmnopqrstuvwxyz",
    "gh_oauth": "gho_ZYXWVUTSRQPONMLKJIHGFEDCBA0987654321",
    "aws_key": "AKIAIOSFODNN7EXAMPLE",
    "google_key": "AIzaSyD-FakeTestKey1234567890abcdefghij",
    "slack_bot": "xoxb-123456789012-1234567890123-FakeSlackTokenXYZ",
    "bearer_val": "eyFakeBearerSecretToken9876543210abcdef",
    "jwt": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkRldiJ9.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
    "pem_body": "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQCtestFakeKey",
    "env_pw": "SuperSecretProdPass9911!",
    "env_api": "my_live_vendor_secret_key_778899",
}

FAKE_B64_PNG = "data:image/png;base64," + ("iVBORw0KGgoAAAANSUhEUgAA" * 8)


def _write_jsonl(path: Path, rows: list[dict[str, Any]], *, trailing_corrupt: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    if trailing_corrupt is not None:
        lines.append(trailing_corrupt)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Fixture Builders for All 6 Harnesses
# ---------------------------------------------------------------------------
def build_claude_fixture(home: Path) -> tuple[Path, Path, Path]:
    """Create Claude Code main session (with branches, compaction, MCP, Skill, Ctrl-C, secrets, corrupt tail),
    a subagent session, and a Claude Desktop conversations.json export."""
    proj = home / ".claude" / "projects" / "-workspace-demo"
    main_file = proj / "session_main.jsonl"
    rows: list[dict[str, Any]] = [
        {
            "type": "api-request-shape",
            "shape": {
                "system": [{"type": "text", "text": "You are a coding assistant in /workspace/demo."}],
                "tools": [
                    {
                        "name": "mcp__db__query",
                        "description": f"Run SQL query (do not leak {PLANTED_SECRETS['openai_sk']})",
                        "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
                    },
                    {
                        "name": "mcp__browser__click",
                        "description": "Click DOM selector",
                        "input_schema": {"type": "object", "properties": {"selector": {"type": "string"}}},
                    },
                    {
                        "name": "Skill",
                        "description": "Invoke custom skill",
                        "input_schema": {"type": "object", "properties": {"skill": {"type": "string"}, "args": {"type": "string"}}},
                    },
                ],
            },
        },
        # Root user turn with Claude Code slash command & SKILL.md injection + base64 image
        {
            "type": "user",
            "uuid": "u1",
            "parentUuid": None,
            "sessionId": "ses_claude_1",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "<command-name>/deploy-check</command-name>\n"
                            "<command-args>--env staging</command-args>\n"
                            "SKILL.md: Always inspect DB rows and UI button before deploy. "
                            f"Token note: {PLANTED_SECRETS['gh_pat']}"
                        ),
                    },
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA" * 32}},
                ],
            },
        },
        # Dead abandoned branch off u1 (MUST be excluded by parentUuid resolution!)
        {
            "type": "assistant",
            "uuid": "a_dead",
            "parentUuid": "u1",
            "message": {
                "id": "msg_dead",
                "role": "assistant",
                "content": [{"type": "text", "text": "DEAD_BRANCH_MARKER_SHOULD_NOT_APPEAR"}],
            },
        },
        # Sidechain row inside main file (MUST be excluded from main file!)
        {
            "type": "assistant",
            "uuid": "a_side",
            "parentUuid": "u1",
            "isSidechain": True,
            "message": {
                "id": "msg_side",
                "role": "assistant",
                "content": [{"type": "text", "text": "SIDECHAIN_IN_MAIN_SHOULD_NOT_APPEAR"}],
            },
        },
        # Active branch streaming chunks sharing msg_1: thinking + text + 2 parallel MCP tool_use calls
        {
            "type": "assistant",
            "uuid": "a1_chunk1",
            "parentUuid": "u1",
            "message": {
                "id": "msg_1",
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "SECRET_HIDDEN_THOUGHT_CLAUDE"},
                    {"type": "text", "text": "Checking staging database and UI button in parallel."},
                ],
            },
        },
        {
            "type": "assistant",
            "uuid": "a1_chunk2",
            "parentUuid": "a1_chunk1",
            "message": {
                "id": "msg_1",
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_db_1",
                        "name": "mcp__db__query",
                        "input": {
                            "sql": "SELECT count(*) FROM deployments WHERE env='staging'",
                            "api_key": PLANTED_SECRETS["anthropic_sk"],
                        },
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_ui_2",
                        "name": "mcp__browser__click",
                        "input": {"selector": "#deploy-status-btn"},
                    },
                ],
            },
        },
        # Parallel tool_results + oversized 200 KB stdout on first tool
        {
            "type": "user",
            "uuid": "u2",
            "parentUuid": "a1_chunk2",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_db_1",
                        "content": "HEADER_START\n" + ("row_ok_padding_0123456789\n" * 8000) + "\nTAIL_SUMMARY_COUNT=42",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_ui_2",
                        "content": [
                            {"type": "text", "text": f"Clicked OK. Header: Bearer {PLANTED_SECRETS['bearer_val']}"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "BBBB" * 32}},
                        ],
                    },
                ],
            },
        },
        # Assistant invokes Skill tool + Ctrl-C interrupted dangling tool call!
        {
            "type": "assistant",
            "uuid": "a2",
            "parentUuid": "u2",
            "message": {
                "id": "msg_2",
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Invoking custom skill and health check."},
                    {"type": "tool_use", "id": "toolu_skill_3", "name": "Skill", "input": {"skill": "deploy-check", "args": "staging"}},
                    {"type": "tool_use", "id": "toolu_ctrlc_orphan", "name": "mcp__db__query", "input": {"sql": "SELECT 1"}},
                ],
            },
        },
        # Only toolu_skill_3 answered; toolu_ctrlc_orphan was Ctrl-C interrupted + stray unknown tool_result!
        {
            "type": "user",
            "uuid": "u3",
            "parentUuid": "a2",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_skill_3", "content": "Skill deploy-check passed all checks."},
                    {"type": "tool_result", "tool_use_id": "toolu_stray_unknown", "content": "Stray orphaned tool result"},
                ],
            },
        },
        {
            "type": "assistant",
            "uuid": "a3",
            "parentUuid": "u3",
            "message": {
                "id": "msg_3",
                "role": "assistant",
                "content": [{"type": "text", "text": "Staging check succeeded with 42 deployments."}],
            },
        },
        # Compact boundary splitting into segment 2
        {
            "type": "system",
            "subtype": "compact_boundary",
            "uuid": "cb1",
            "parentUuid": "a3",
            "content": "Conversation compacted",
        },
        {
            "type": "user",
            "uuid": "u4",
            "parentUuid": "cb1",
            "message": {"role": "user", "content": "Continue with post-compaction smoke test."},
        },
        {
            "type": "assistant",
            "uuid": "a4",
            "parentUuid": "u4",
            "message": {
                "id": "msg_4",
                "role": "assistant",
                "content": [{"type": "text", "text": "Post-compaction smoke test is green."}],
            },
        },
    ]
    _write_jsonl(main_file, rows, trailing_corrupt='{"type":"assistant","uuid":"trunc_line')

    # Subagent file inside subagents/
    sub_file = proj / "subagents" / "agent_sub1.jsonl"
    _write_jsonl(
        sub_file,
        [
            {
                "type": "user",
                "uuid": "su1",
                "parentUuid": None,
                "isSidechain": True,
                "message": {"role": "user", "content": "Subagent: verify schema migration."},
            },
            {
                "type": "assistant",
                "uuid": "sa1",
                "parentUuid": "su1",
                "isSidechain": True,
                "message": {
                    "id": "smsg_1",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Subagent verified schema migration cleanly."}],
                },
            },
        ],
    )

    # Claude Desktop / Claude.ai conversations.json export
    export_file = home / "claude_exports" / "conversations.json"
    export_file.parent.mkdir(parents=True, exist_ok=True)
    export_file.write_text(
        json.dumps(
            [
                {
                    "uuid": "conv-desktop-1",
                    "name": "Desktop MCP Debug",
                    "chat_messages": [
                        {
                            "sender": "human",
                            "text": f"Check cluster status. AWS={PLANTED_SECRETS['aws_key']}",
                        },
                        {
                            "sender": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "HIDDEN_DESKTOP_THINK"},
                                {"type": "text", "text": "Querying cluster via MCP."},
                                {
                                    "type": "tool_use",
                                    "id": "dt_1",
                                    "name": "mcp__cluster__status",
                                    "input": {"namespace": "prod"},
                                },
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "dt_1",
                                    "content": "All 6 pods healthy.",
                                },
                            ],
                        },
                        {
                            "sender": "assistant",
                            "text": "Cluster is healthy with 6 pods running.",
                        },
                    ],
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    return main_file, sub_file, export_file


def build_codex_fixture(home: Path) -> tuple[Path, Path]:
    """Create Codex CLI rollout JSONL (with freeform apply_patch, MCP call, reasoning, secrets)
    plus Codex Desktop app session JSONL."""
    cli_file = home / ".codex" / "sessions" / "2026" / "12" / "rollout-001.jsonl"
    patch_diff = (
        "*** Begin Patch\n"
        "*** Update File: app.py\n"
        "@@ -1,2 +1,3 @@\n"
        " def greet():\n"
        "-    return 'hi'\n"
        f"+    # key={PLANTED_SECRETS['google_key']}\n"
        "+    return 'hello'\n"
        "*** End Patch\n"
    )
    rows = [
        {"type": "session_meta", "payload": {"cwd": "/workspace/demo", "base_instructions": {"text": "Codex base system instructions for engineering tasks and database verification."}}},
        {"type": "response_item", "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Use apply_patch for source edits and verify database migrations before concluding."}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"Patch app.py to return a proper greeting, check database server version, and summarize compatibility with our connection pool settings. {FAKE_B64_PNG}"}]}},
        {"type": "event_msg", "payload": {"type": "user_message", "message": "DUPLICATE_EVENT_MSG_SHOULD_NOT_REPEAT"}},
        {"type": "response_item", "payload": {"type": "reasoning", "summary": [{"type": "summary_text", "text": "HIDDEN_CODEX_REASONING"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Applying patch to app.py and running MCP database version lookup in parallel so we can confirm server compatibility."}]}},
        {"type": "response_item", "payload": {"type": "custom_tool_call", "call_id": "cx_patch_1", "name": "apply_patch", "input": patch_diff}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "cx_mcp_2", "name": "mcp__db__query", "arguments": json.dumps({"sql": "SELECT version()", "jwt": PLANTED_SECRETS["jwt"]})}},
        {"type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "cx_patch_1", "output": "Success. Updated app.py cleanly with 1 hunk applied and zero merge conflicts."}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "cx_mcp_2", "output": "PostgreSQL 16.4 (Ubuntu 16.4-1.pgdg24.04+1) on x86_64-pc-linux-gnu, compiled by gcc 13.2.0, 64-bit"}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Updated app.py cleanly via apply_patch and confirmed the database is running PostgreSQL 16.4, which supports all required connection pool features and prepared statement caching."}]}},
        # Ctrl-C dangling call at EOF
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "cx_orphan_eof", "name": "shell", "arguments": '{"cmd": "sleep 999"}'}},
    ]
    _write_jsonl(cli_file, rows)

    desktop_file = home / "Library" / "Application Support" / "Codex" / "sessions" / "desktop-rollout.jsonl"
    _write_jsonl(
        desktop_file,
        [
            {"type": "session_meta", "payload": {"base_instructions": "Codex desktop instructions."}},
            {"type": "event_msg", "payload": {"type": "user_message", "message": "Summarize test failures."}},
            {"type": "event_msg", "payload": {"type": "agent_reasoning", "text": "HIDDEN_EVENT_REASONING"}},
            {"type": "event_msg", "payload": {"type": "agent_message", "message": "All 12 unit tests pass after retry."}},
        ],
    )
    return cli_file, desktop_file


def build_antigravity_fixture(home: Path) -> tuple[Path, Path]:
    """Create Antigravity transcript_full.jsonl + sibling transcript.jsonl to test deduplication,
    SYSTEM/CHECKPOINT/thinking skipping, parallel tool_calls matching, and orphan repair."""
    logs_dir = home / ".gemini" / "antigravity" / "brain" / "conv-sample-001" / ".system_generated" / "logs"
    full_file = logs_dir / "transcript_full.jsonl"
    compact_file = logs_dir / "transcript.jsonl"

    pem_key = (
        "-----BEGIN PRIVATE KEY-----\n"
        f"{PLANTED_SECRETS['pem_body']}\n"
        "-----END PRIVATE KEY-----"
    )
    rows = [
        {"step_index": 0, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": "INTERNAL_SYSTEM_BOOT_SKIP"},
        {"step_index": 1, "source": "SYSTEM_SDK", "type": "SYSTEM_MESSAGE", "content": "INTERNAL_SDK_SKIP"},
        {"step_index": 2, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": f"Check service metrics and run tests. Key:\n{pem_key}"},
        {
            "step_index": 3,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "thinking": "HIDDEN_ANTIGRAVITY_THINKING",
            "content": "Fetching metrics via custom MCP tool and running pytest.",
            "tool_calls": [
                {"name": "mcp__metrics__fetch", "args": {"service": "api", "window": "5m"}},
                {"name": "run_command", "args": {"CommandLine": "pytest -q", "WaitMsBeforeAsync": 5000}},
            ],
        },
        {"step_index": 4, "source": "MODEL", "type": "GENERIC", "status": "DONE", "content": '{"p99_ms": 14.2, "errors": 0}'},
        {"step_index": 5, "source": "MODEL", "type": "GENERIC", "status": "DONE", "exit_code": 0, "content": "18 passed in 0.42s"},
        {"step_index": 6, "source": "SYSTEM", "type": "CHECKPOINT", "content": "CHECKPOINT_SHOULD_SKIP"},
        {"step_index": 7, "source": "SYSTEM", "type": "ERROR_MESSAGE", "content": "TRANSIENT_ERROR_SKIP"},
        # Interrupted tool call with no following GENERIC output
        {
            "step_index": 8,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "thinking": "HIDDEN_SECOND_THINKING",
            "content": "Metrics p99=14.2ms and all 18 tests passed.",
            "tool_calls": [
                {"name": "mcp__metrics__export", "args": {"format": "csv"}},
            ],
        },
    ]
    _write_jsonl(full_file, rows)
    # Companion compact transcript in the same directory MUST NOT be double-counted
    _write_jsonl(
        compact_file,
        [
            {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "COMPACT_DUPLICATE_MARKER"},
            {"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "content": "COMPACT_DUPLICATE_REPLY"},
        ],
    )
    return full_file, compact_file


def build_pi_and_omp_fixtures(home: Path) -> tuple[Path, Path]:
    """Create tree-structured Pi and OhMyPi sessions with branches, compaction, MCP tools, and skills."""
    pi_file = home / ".pi" / "agent" / "sessions" / "proj" / "pi_tree.jsonl"
    pi_rows = [
        {"type": "session", "version": 3, "id": "pi_ses_1", "cwd": "/workspace/demo"},
        {"type": "message", "id": "p1", "parentId": None, "message": {"role": "user", "content": [{"type": "text", "text": "Inspect git history via custom MCP tool."}]}},
        # Dead abandoned branch off p1
        {"type": "message", "id": "p_dead", "parentId": "p1", "message": {"role": "assistant", "content": [{"type": "text", "text": "PI_DEAD_BRANCH_IGNORE"}]}},
        # Active branch
        {
            "type": "message",
            "id": "p2",
            "parentId": "p1",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "PI_HIDDEN_THINK"},
                    {"type": "text", "text": "Running mcp__git__blame on core.py."},
                    {"type": "toolCall", "id": "pi_tc_1", "name": "mcp__git__blame", "arguments": {"path": "core.py", "token": PLANTED_SECRETS["slack_bot"]}},
                ],
            },
        },
        {
            "type": "message",
            "id": "p3",
            "parentId": "p2",
            "message": {
                "role": "toolResult",
                "toolCallId": "pi_tc_1",
                "toolName": "mcp__git__blame",
                "content": [
                    {"type": "text", "text": f"line 12: commit abc123 DATABASE_PASSWORD={PLANTED_SECRETS['env_pw']}"},
                    {"type": "image", "data": "CCCC" * 24, "mimeType": "image/png"},
                ],
            },
        },
        {"type": "message", "id": "p4", "parentId": "p3", "message": {"role": "assistant", "content": [{"type": "text", "text": "Found regression in commit abc123."}]}},
        # Compaction boundary splitting into segment 2
        {"type": "compaction", "id": "pc1", "parentId": "p4", "summary": "Compacted git blame investigation"},
        {"type": "message", "id": "p5", "parentId": "pc1", "message": {"role": "user", "content": "Write the minimal fix."}},
        {"type": "message", "id": "p6", "parentId": "p5", "message": {"role": "assistant", "content": [{"type": "text", "text": "Applied guard check in core.py."}]}},
    ]
    _write_jsonl(pi_file, pi_rows)

    omp_file = home / ".omp" / "agent" / "sessions" / "proj" / "omp_session.jsonl"
    omp_rows = [
        {"type": "session", "version": 3, "id": "omp_ses_1", "cwd": "/workspace/demo"},
        {"type": "custom", "customType": "committed-head", "id": "h0", "parentId": None, "data": {"systemPrompt": ["OMP system prompt.", "Custom skill guidelines."]}},
        {"type": "message", "id": "o1", "parentId": "h0", "message": {"role": "user", "content": "Run custom lint skill."}},
        {
            "type": "message",
            "id": "o2",
            "parentId": "o1",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "toolCall", "id": "omp_tc_1", "name": "Skill", "arguments": {"name": "strict-lint"}},
                ],
            },
        },
        {"type": "message", "id": "o3", "parentId": "o2", "message": {"role": "toolResult", "toolCallId": "omp_tc_1", "toolName": "Skill", "content": [{"type": "text", "text": "0 lint warnings."}]}},
        {"type": "message", "id": "o4", "parentId": "o3", "message": {"role": "assistant", "content": [{"type": "text", "text": "<think>INTERNAL_INLINE_THINK</think>Strict lint passed with 0 warnings."}]}},
    ]
    _write_jsonl(omp_file, omp_rows)
    return pi_file, omp_file


def build_opencode_fixtures(home: Path) -> tuple[Path, Path, Path]:
    """Create OpenCode storage/ dir, read-only opencode.db SQLite, and exported JSON."""
    storage = home / ".local" / "share" / "opencode" / "storage"
    (storage / "session" / "proj1").mkdir(parents=True, exist_ok=True)
    (storage / "session" / "proj1" / "ses_oc1.json").write_text(json.dumps({"id": "ses_oc1", "title": "K8s check"}), encoding="utf-8")

    m_dir = storage / "message" / "ses_oc1"
    m_dir.mkdir(parents=True, exist_ok=True)
    (m_dir / "msg_01.json").write_text(json.dumps({"id": "msg_01", "sessionID": "ses_oc1", "role": "user", "time": {"created": 1000}}), encoding="utf-8")
    (m_dir / "msg_02.json").write_text(json.dumps({"id": "msg_02", "sessionID": "ses_oc1", "role": "assistant", "time": {"created": 1001}}), encoding="utf-8")

    p1_dir = storage / "part" / "msg_01"
    p1_dir.mkdir(parents=True, exist_ok=True)
    (p1_dir / "prt_01.json").write_text(json.dumps({"id": "prt_01", "type": "text", "text": f"Check pods. STRIPE_API_KEY=\"{PLANTED_SECRETS['env_api']}\""}), encoding="utf-8")
    (p1_dir / "prt_02.json").write_text(json.dumps({"id": "prt_02", "type": "file", "mime": "image/png", "url": FAKE_B64_PNG}), encoding="utf-8")

    p2_dir = storage / "part" / "msg_02"
    p2_dir.mkdir(parents=True, exist_ok=True)
    (p2_dir / "prt_01.json").write_text(json.dumps({"id": "prt_01", "type": "reasoning", "text": "OPENCODE_HIDDEN_REASONING"}), encoding="utf-8")
    (p2_dir / "prt_02.json").write_text(json.dumps({"id": "prt_02", "type": "text", "text": "Listing pods via MCP."}), encoding="utf-8")
    (p2_dir / "prt_03.json").write_text(
        json.dumps({
            "id": "prt_03",
            "type": "tool",
            "tool": "mcp__k8s__pods",
            "callID": "oc_call_1",
            "state": {"status": "completed", "input": {"ns": "default"}, "output": "api-0 Running\nworker-0 Running"},
        }),
        encoding="utf-8",
    )
    # Interrupted running tool call (MUST be repaired!)
    (p2_dir / "prt_04.json").write_text(
        json.dumps({
            "id": "prt_04",
            "type": "tool",
            "tool": "mcp__k8s__logs",
            "callID": "oc_call_interrupted",
            "state": {"status": "running", "input": {"pod": "api-0"}},
        }),
        encoding="utf-8",
    )

    # SQLite DB fixture
    db_path = home / ".local" / "share" / "opencode" / "opencode.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE session (id TEXT PRIMARY KEY, time_created INTEGER, data TEXT)")
        conn.execute("CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT)")
        conn.execute("CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, time_created INTEGER, data TEXT)")
        conn.execute("INSERT INTO session VALUES (?, ?, ?)", ("ses_db1", 2000, json.dumps({"id": "ses_db1"})))
        conn.execute("INSERT INTO message VALUES (?, ?, ?, ?)", ("m_db1", "ses_db1", 2001, json.dumps({"id": "m_db1", "role": "user"})))
        conn.execute("INSERT INTO message VALUES (?, ?, ?, ?)", ("m_db2", "ses_db1", 2002, json.dumps({"id": "m_db2", "role": "assistant"})))
        conn.execute("INSERT INTO part VALUES (?, ?, ?, ?)", ("p_db1", "m_db1", 2001, json.dumps({"type": "text", "text": "Query Redis cache."})))
        conn.execute(
            "INSERT INTO part VALUES (?, ?, ?, ?)",
            (
                "p_db2",
                "m_db2",
                2002,
                json.dumps({
                    "type": "tool",
                    "tool": "mcp__redis__info",
                    "callID": "db_call_1",
                    "state": {"status": "completed", "input": {"section": "memory"}, "output": "used_memory_human:12M"},
                }),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    # Exported JSON fixture
    exp_path = home / "opencode_export.json"
    exp_path.write_text(
        json.dumps({
            "info": {"id": "ses_exp1"},
            "messages": [
                {"info": {"id": "me1", "role": "user"}, "parts": [{"type": "text", "text": "Check disk usage."}]},
                {
                    "info": {"id": "me2", "role": "assistant"},
                    "parts": [
                        {"type": "text", "text": "Disk usage is 41%."},
                    ],
                },
            ],
        }),
        encoding="utf-8",
    )
    return storage, db_path, exp_path


# ---------------------------------------------------------------------------
# 1. Hygiene & Secret Redaction Unit Torture Tests
# ---------------------------------------------------------------------------
def test_secret_redaction_and_json_validity():
    sample = "\n".join([
        f"openai={PLANTED_SECRETS['openai_sk']}",
        f"anthropic={PLANTED_SECRETS['anthropic_sk']}",
        f"ghp={PLANTED_SECRETS['gh_pat']} gho={PLANTED_SECRETS['gh_oauth']}",
        f"aws={PLANTED_SECRETS['aws_key']} google={PLANTED_SECRETS['google_key']}",
        f"slack={PLANTED_SECRETS['slack_bot']}",
        f"Authorization: Bearer {PLANTED_SECRETS['bearer_val']}",
        f"jwt={PLANTED_SECRETS['jwt']}",
        f"-----BEGIN RSA PRIVATE KEY-----\n{PLANTED_SECRETS['pem_body']}\n-----END RSA PRIVATE KEY-----",
        f"DATABASE_PASSWORD={PLANTED_SECRETS['env_pw']}",
        f'STRIPE_API_KEY="{PLANTED_SECRETS["env_api"]}"',
    ])
    redacted, count = redact_secrets(sample)
    assert count >= 11
    for name, secret in PLANTED_SECRETS.items():
        assert secret not in redacted, f"secret {name} leaked after redaction!"
    assert redacted.count(REDACTED_TOKEN) >= 11

    # Freeform Codex apply_patch & nested JSON tool args MUST stay 100% valid JSON dicts after redaction!
    freeform_args = f"*** Begin Patch\n+TOKEN={PLANTED_SECRETS['gh_pat']}\n+Bearer {PLANTED_SECRETS['bearer_val']}\n*** End Patch"
    args_json, c_red, _ = canonicalize_tool_arguments(freeform_args, redact=True)
    parsed = json.loads(args_json)
    assert isinstance(parsed, dict) and "input" in parsed
    assert c_red >= 2
    assert PLANTED_SECRETS["gh_pat"] not in args_json
    assert PLANTED_SECRETS["bearer_val"] not in args_json

    nested = {"query": "SELECT 1", "headers": {"Authorization": f"Bearer {PLANTED_SECRETS['bearer_val']}"}, "password": "plain_password_value"}
    args_json2, c_red2, _ = canonicalize_tool_arguments(json.dumps(nested), redact=True)
    parsed2 = json.loads(args_json2)
    assert isinstance(parsed2, dict)
    assert c_red2 >= 2
    assert parsed2["password"] == REDACTED_TOKEN
    assert PLANTED_SECRETS["bearer_val"] not in args_json2


def test_tool_trim_orphan_repair_and_system_dedup():
    # Oversized 200 KB tool stdout -> head+tail trim
    huge = "HEAD_MARKER\n" + ("x" * 200_000) + "\nTAIL_ERROR_SUMMARY"
    trimmed, was_trunc = trim_tool_result(huge, max_chars=4096)
    assert was_trunc is True
    assert len(trimmed) <= 4096
    assert "HEAD_MARKER" in trimmed
    assert "TAIL_ERROR_SUMMARY" in trimmed
    assert "truncated" in trimmed

    # Interrupted parallel calls + stray tool result + fully unanswered empty assistant turn
    dirty = [
        {"role": "user", "content": "Run two tools"},
        {
            "role": "assistant",
            "content": "Calling two tools",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "mcp__a__ok", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "mcp__a__ctrlc", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "tool", "tool_call_id": "stray_99", "content": "orphan"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c3", "type": "function", "function": {"name": "mcp__a__eof", "arguments": "{}"}},
            ],
        },
    ]
    repaired, n_rep = repair_tool_turn_sequence(dirty)
    assert n_rep == 3  # c2 dropped, stray_99 dropped, c3 empty assistant removed
    assts = [m for m in repaired if m["role"] == "assistant"]
    tools = [m for m in repaired if m["role"] == "tool"]
    assert len(assts) == 1
    assert [tc["id"] for tc in assts[0]["tool_calls"]] == ["c1"]
    assert [t["tool_call_id"] for t in tools] == ["c1"]

    # Smart system prompt deduplication across sessions preserves unique skill/repo instructions
    boilerplate = ("Standard global assistant boilerplate guidelines. " * 20).strip()
    seen: dict[str, int] = {}
    s1 = dedup_and_cap_system_prompt(f"{boilerplate}\n\nRepo Alpha SKILL.md: run cargo test.", seen, max_chars=4096)
    s2 = dedup_and_cap_system_prompt(f"{boilerplate}\n\nRepo Beta SKILL.md: run zig build test.", seen, max_chars=4096)
    assert "Standard global assistant boilerplate" in s1
    assert "Repo Alpha SKILL.md" in s1
    assert "Standard global assistant boilerplate" not in s2
    assert "Repo Beta SKILL.md" in s2


# ---------------------------------------------------------------------------
# 2. All 6 Native Harness Parsers + Generic Fallback End-to-End Torture
# ---------------------------------------------------------------------------
def test_all_six_harnesses_and_generic_fallback(tmp_path: Path):
    home = tmp_path / "home"
    claude_main, claude_sub, claude_export = build_claude_fixture(home)
    codex_cli, codex_desktop = build_codex_fixture(home)
    ag_full, _ag_compact = build_antigravity_fixture(home)
    pi_file, omp_file = build_pi_and_omp_fixtures(home)
    oc_storage, oc_db, oc_export = build_opencode_fixtures(home)

    # Generic OpenAI + ShareGPT JSONL fallback
    generic_file = tmp_path / "generic_chats.jsonl"
    _write_jsonl(
        generic_file,
        [
            {
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "<think>SECRET_GENERIC_THINK</think>World"},
                ]
            },
            {
                "conversations": [
                    {"from": "human", "value": "Check health"},
                    {"from": "gpt", "value": "Healthy"},
                ]
            },
        ],
    )

    # Auto-discovery across all 6 harnesses + explicit export & generic files (min_session_tokens=0 to verify tiny mock fixtures too)
    res = fq_sessions.collect_sessions(
        sources=list(fq_sessions.HARNESS_NAMES),
        paths=[claude_export, oc_export, generic_file],
        home_dir=home,
        redact=True,
        max_tool_chars=4096,
        min_session_tokens=0,
    )
    st = res.stats

    # Every one of the 6 harnesses + generic must be represented
    assert {"claude", "codex", "antigravity", "pi", "omp", "opencode", "generic"}.issubset(set(st.files_by_harness.keys()))
    assert st.corrupt_lines == 1
    assert st.repaired_turns >= 4
    assert st.secrets_redacted >= 8
    assert st.truncated_tool_results >= 1
    assert st.omitted_images >= 4

    # Custom MCP tools, Skill tool, apply_patch, Antigravity tools MUST all survive with zero whitelisting!
    for expected_tool in (
        "mcp__db__query",
        "mcp__browser__click",
        "mcp__cluster__status",
        "mcp__metrics__fetch",
        "mcp__git__blame",
        "mcp__k8s__pods",
        "mcp__redis__info",
        "Skill",
        "apply_patch",
        "run_command",
    ):
        assert expected_tool in st.tool_counts, f"expected tool {expected_tool!r} missing from {st.tool_counts}"

    # Verify global invariants across EVERY emitted session
    all_text = json.dumps([s.to_jsonl_record() for s in res.sessions], ensure_ascii=False)
    # 1. Zero leaked planted secrets
    for name, secret in PLANTED_SECRETS.items():
        assert secret not in all_text, f"secret {name} leaked into collected output!"
    # 2. Zero foreign hidden thinking, dead branches, sidechain leaks, or duplicate compact transcript
    for forbidden in (
        "SECRET_HIDDEN_THOUGHT_CLAUDE",
        "HIDDEN_DESKTOP_THINK",
        "HIDDEN_CODEX_REASONING",
        "HIDDEN_EVENT_REASONING",
        "HIDDEN_ANTIGRAVITY_THINKING",
        "HIDDEN_SECOND_THINKING",
        "PI_HIDDEN_THINK",
        "INTERNAL_INLINE_THINK",
        "OPENCODE_HIDDEN_REASONING",
        "SECRET_GENERIC_THINK",
        "DEAD_BRANCH_MARKER_SHOULD_NOT_APPEAR",
        "SIDECHAIN_IN_MAIN_SHOULD_NOT_APPEAR",
        "PI_DEAD_BRANCH_IGNORE",
        "DUPLICATE_EVENT_MSG_SHOULD_NOT_REPEAT",
        "INTERNAL_SYSTEM_BOOT_SKIP",
        "CHECKPOINT_SHOULD_SKIP",
        "COMPACT_DUPLICATE_MARKER",
        "data:image/png;base64,",
    ):
        assert forbidden not in all_text, f"forbidden artifact {forbidden!r} leaked!"

    # 3. Slash command + SKILL.md + subagent + compaction segments preserved!
    assert "<command-name>/deploy-check</command-name>" in all_text
    assert "SKILL.md:" in all_text
    assert "Subagent verified schema migration cleanly." in all_text
    assert "Post-compaction smoke test is green." in all_text
    assert "Applied guard check in core.py." in all_text
    assert IMAGE_OMITTED_TOKEN in all_text

    # 4. Every tool_call has valid JSON dict arguments AND exact matching tool responses!
    for seg in res.sessions:
        msgs = seg.messages
        idx = 0
        while idx < len(msgs):
            m = msgs[idx]
            if m["role"] == "assistant" and m.get("tool_calls"):
                expected_ids = []
                for tc in m["tool_calls"]:
                    args_obj = json.loads(tc["function"]["arguments"])
                    assert isinstance(args_obj, dict), f"non-dict tool args in {seg.source}: {tc}"
                    expected_ids.append(tc["id"])
                got_ids = []
                j = idx + 1
                while j < len(msgs) and msgs[j]["role"] == "tool":
                    got_ids.append(msgs[j]["tool_call_id"])
                    j += 1
                assert got_ids == expected_ids, f"mismatched tool_call_ids in {seg.source}: {got_ids} != {expected_ids}"
                idx = j
            else:
                assert m["role"] != "tool", f"stray tool message in {seg.source}: {m}"
                idx += 1

    # Verify Claude compaction produced 2 segments and Pi compaction produced 2 segments
    claude_main_segs = [s for s in res.sessions if Path(s.origin_path) == claude_main]
    pi_segs = [s for s in res.sessions if Path(s.origin_path) == pi_file]
    assert len(claude_main_segs) == 2
    assert len(pi_segs) == 2

    # Sanity check Codex Desktop + Claude subagent + OpenCode SQLite all contributed
    assert any(Path(s.origin_path) == codex_desktop for s in res.sessions)
    assert any(Path(s.origin_path) == claude_sub for s in res.sessions)
    assert any(str(oc_db) in s.origin_path for s in res.sessions)
    assert any(Path(s.origin_path) == ag_full for s in res.sessions)
    assert any(Path(s.origin_path) == omp_file for s in res.sessions)
    assert any(str(oc_storage) in s.origin_path for s in res.sessions)


# ---------------------------------------------------------------------------
# 3. Standalone CLI ``fitq collect`` Tests (--dry-run, filters, --no-redact, gzip)
# ---------------------------------------------------------------------------
def test_collect_cli_dry_run_filters_and_write(tmp_path: Path, capsys):
    home = tmp_path / "home"
    claude_main, _sub, _exp = build_claude_fixture(home)
    build_codex_fixture(home)
    build_antigravity_fixture(home)

    # Help check: plain English, zero internal jargon, lists all 6 harnesses; advanced flags in --help-all
    help_txt = collect_cli.parser().format_help()
    help_all_txt = collect_cli.parser(show_all=True).format_help()
    for h in fq_sessions.HARNESS_NAMES:
        assert h in help_txt
    assert "--dry-run" in help_txt
    assert "--no-redact" in help_all_txt

    # Top-level fitq --help exposes fitq collect
    r_top = subprocess.run([sys.executable, "-m", "fitq", "--help"], capture_output=True, text=True)
    assert r_top.returncode == 0
    assert "fitq collect" in r_top.stdout

    # --dry-run MUST be strictly read-only (does not create --out or its parent dir!)
    out_dry = tmp_path / "should_not_exist" / "collected.jsonl"
    rc = collect_cli.main(["--dry-run", "--out", str(out_dry)], home_dir=home)
    assert rc == 0
    assert not out_dry.exists()
    assert not out_dry.parent.exists()
    dry_out = capsys.readouterr().out
    assert "DRY RUN" in dry_out
    assert "mcp__db__query" in dry_out
    assert "Skill" in dry_out
    assert "WARNING: tolerated 1 corrupted/truncated JSON line" in dry_out
    assert "Secrets would be redacted:" in dry_out

    # Write real .jsonl.gz with --from + --max-sessions
    out_gz = tmp_path / "out" / "my_sessions.jsonl.gz"
    rc2 = collect_cli.main(
        ["--from", "claude,codex", "--max-sessions", "2", "--max-tool-chars", "2048", "--out", str(out_gz)],
        home_dir=home,
    )
    assert rc2 == 0
    assert out_gz.is_file()
    with gzip.open(out_gz, "rt", encoding="utf-8") as f:
        written = [json.loads(line) for line in f if line.strip()]
    assert len(written) == 2

    # --days filter excludes old files
    old_ts = time.time() - 40 * 86400
    os.utime(claude_main, (old_ts, old_ts))
    res_recent = fq_sessions.collect_sessions(paths=[claude_main], days=7)
    assert len(res_recent.sessions) == 0

    # --no-redact opt-out leaves secrets intact
    out_raw = tmp_path / "out" / "raw.jsonl"
    rc3 = collect_cli.main([str(claude_main), "--no-redact", "--out", str(out_raw)], home_dir=home)
    assert rc3 == 0
    raw_txt = out_raw.read_text(encoding="utf-8")
    assert PLANTED_SECRETS["gh_pat"] in raw_txt


# ---------------------------------------------------------------------------
# 4. Direct --personal-data Auto-Detection, Deterministic Hashing & Ingest
# ---------------------------------------------------------------------------
class _StubChatTokenizer:
    """Minimal deterministic tokenizer + chat template for fast unit ingest verification."""

    eos_token_id = 2
    bos_token_id = 1
    vocab_size = 4096

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, tools=None, **_kw):
        parts = []
        if tools:
            parts.append("<|im_start|>tools\n" + json.dumps(tools, sort_keys=True) + "<|im_end|>\n")
        for m in msgs:
            role = m["role"]
            body = str(m.get("content") or "")
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    fn = tc["function"]
                    assert isinstance(fn["arguments"], dict), "template requires dict tool arguments"
                    body += f"\n<tool_call>{fn['name']}({json.dumps(fn['arguments'], sort_keys=True)})</tool_call>"
            parts.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (b % 2000) for b in text.encode("utf-8")]


def test_personal_data_direct_autodetect_hash_and_ingest(tmp_path: Path):
    home = tmp_path / "home"
    build_claude_fixture(home)
    build_codex_fixture(home)
    build_antigravity_fixture(home)
    build_pi_and_omp_fixtures(home)
    oc_storage, oc_db, _oc_exp = build_opencode_fixtures(home)

    # All 6 native session roots are detected & deterministically hashed by validate_personal_data_path
    native_paths = [
        home / ".claude" / "projects",
        home / ".codex" / "sessions",
        home / ".gemini" / "antigravity" / "brain",
        home / ".pi" / "agent" / "sessions",
        home / ".omp" / "agent" / "sessions",
        oc_storage,
        oc_db,
        home / "claude_exports" / "conversations.json",
    ]
    for np_path in native_paths:
        assert fq_sessions.is_native_session_path(np_path), f"failed to detect native session path: {np_path}"
        h1, is_pre1 = fq_modes.validate_personal_data_path(np_path)
        h2, is_pre2 = fq_modes.hash_personal_data_source(np_path)
        assert is_pre1 is False and is_pre2 is False
        assert len(h1) == 64 and h1 == h2

    # Hash changes when an underlying session file changes
    h_before, _ = fq_modes.validate_personal_data_path(home / ".codex" / "sessions")
    extra_cx = home / ".codex" / "sessions" / "extra.jsonl"
    _write_jsonl(
        extra_cx,
        [
            {"type": "session_meta", "payload": {"base_instructions": "x"}},
            {"type": "event_msg", "payload": {"type": "user_message", "message": "hi"}},
            {"type": "event_msg", "payload": {"type": "agent_message", "message": "hello"}},
        ],
    )
    h_after, _ = fq_modes.validate_personal_data_path(home / ".codex" / "sessions")
    assert h_after != h_before

    # Plain non-session JSONL is NOT hijacked as a native session path
    plain_jsonl = tmp_path / "plain.jsonl"
    plain_jsonl.write_text('{"text": "hello plain calibration text"}\n', encoding="utf-8")
    assert fq_sessions.is_native_session_path(plain_jsonl) is False

    # Direct ingest of a native session directory produces tokens.pt + kl_mask.pt with >0 scored assistant tokens & cache-hit resume!
    tok = _StubChatTokenizer()
    model_stub = tmp_path / "stub_model"
    model_stub.mkdir()
    out_ing = tmp_path / "ingested_claude"
    res1 = fq_ingest.ingest_calibration_text(
        str(home / ".claude" / "projects"),
        model_stub,
        out_ing,
        rows=2,
        seq_len=128,
        pack_mode="single-doc",
        tokenizer=tok,
        pad_coverage_from_default=False,
    )
    assert res1["resumed"] is False
    assert res1["manifest"]["rows"] >= 1
    assert res1["manifest"]["kl_scored_tokens"] > 0

    # Cache hit on exact same native dir
    res2 = fq_ingest.ingest_calibration_text(
        str(home / ".claude" / "projects"),
        model_stub,
        out_ing,
        rows=2,
        seq_len=128,
        pack_mode="single-doc",
        tokenizer=tok,
        pad_coverage_from_default=False,
    )
    assert res2["resumed"] is True

    # Also verify direct ingest on OpenCode SQLite DB + Antigravity brain dir
    for label, src_p in [("opencode_db", oc_db), ("antigravity", home / ".gemini" / "antigravity" / "brain")]:
        res_x = fq_ingest.ingest_calibration_text(
            str(src_p),
            model_stub,
            tmp_path / f"ing_{label}",
            rows=1,
            seq_len=128,
            pack_mode="single-doc",
            tokenizer=tok,
            pad_coverage_from_default=False,
        )
        assert res_x["manifest"]["kl_scored_tokens"] > 0

    # Verify fitq quantize --dry-run accepts native session directory directly for --personal-data (and FITQ 1.0 still refuses!)
    import math
    (model_stub / "config.json").write_text(
        json.dumps({
            "model_type": "qwen3_moe",
            "hidden_size": 256,
            "intermediate_size": 512,
            "moe_intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 1024,
            "num_experts": 4,
            "num_experts_per_tok": 2,
        }),
        encoding="utf-8",
    )
    shapes = {
        "model.embed_tokens.weight": (1024, 256),
        "model.norm.weight": (256,),
        "lm_head.weight": (1024, 256),
    }
    for l in range(2):
        pfx = f"model.layers.{l}"
        shapes[f"{pfx}.input_layernorm.weight"] = (256,)
        shapes[f"{pfx}.post_attention_layernorm.weight"] = (256,)
        shapes[f"{pfx}.self_attn.q_proj.weight"] = (256, 256)
        shapes[f"{pfx}.self_attn.k_proj.weight"] = (128, 256)
        shapes[f"{pfx}.self_attn.v_proj.weight"] = (128, 256)
        shapes[f"{pfx}.self_attn.o_proj.weight"] = (256, 256)
        shapes[f"{pfx}.mlp.gate.weight"] = (4, 256)
        for e in range(4):
            shapes[f"{pfx}.mlp.experts.{e}.gate_proj.weight"] = (128, 256)
            shapes[f"{pfx}.mlp.experts.{e}.up_proj.weight"] = (128, 256)
            shapes[f"{pfx}.mlp.experts.{e}.down_proj.weight"] = (256, 128)
    hdr = {}
    off = 0
    for nm, shp in shapes.items():
        nb = math.prod(shp) * 2
        hdr[nm] = {"dtype": "BF16", "shape": list(shp), "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(hdr).encode("utf-8")
    with open(model_stub / "model.safetensors", "wb") as f:
        f.write(len(hb).to_bytes(8, "little"))
        f.write(hb)

    plan = fq_quantize.build_plan(
        fq_quantize.parser().parse_args([
            str(model_stub),
            str(tmp_path / "q_out"),
            "--bpw", "3.2",
            "--personalize", str(home / ".claude" / "projects"),
            "--calib", str(out_ing),
            "--device", "cpu",
            "--dry-run",
        ])
    )
    assert plan["max_expert_codes_per_layer"] == 3
    assert plan.get("expert_safe_floor", False) is True
    assert plan["personalize_sha256"] and len(plan["personalize_sha256"]) == 64



def test_real_multi_tokenizer_roundtrip_and_mcp_kl_mask(tmp_path: Path):
    """End-to-end round-trip through real HF chat templates + ``kl_mask`` when ``FITQ_REAL_TOKENIZER_DIRS`` is set.

    Verifies 0 chat-template crashes across every parsed session from all 6 harnesses and confirms
    custom MCP tool names, custom arguments (including Codex ``apply_patch``), and ``Skill`` calls
    are genuinely scored (``kl_mask == True`` with ``> 0`` scored tokens on those tool-call spans).
    """
    raw_dirs = os.environ.get("FITQ_REAL_TOKENIZER_DIRS", "").strip()
    if not raw_dirs:
        pytest.skip("set FITQ_REAL_TOKENIZER_DIRS=dir1:dir2:... to run real HF tokenizer round-trip checks")

    from transformers import AutoTokenizer
    from fitq.text.chat import _normalize_tool_calls
    from fitq.text.stream import StructuredDoc

    tok_dirs = [Path(p.strip()) for p in raw_dirs.split(os.pathsep) if p.strip()]
    assert tok_dirs

    home = tmp_path / "home"
    _c1, _c2, claude_export = build_claude_fixture(home)
    build_codex_fixture(home)
    build_antigravity_fixture(home)
    build_pi_and_omp_fixtures(home)
    _oc_s, _oc_db, oc_export = build_opencode_fixtures(home)

    res = fq_sessions.collect_sessions(
        sources=list(fq_sessions.HARNESS_NAMES),
        paths=[claude_export, oc_export],
        home_dir=home,
        redact=True,
        max_tool_chars=4096,
        min_session_tokens=0,
    )
    assert len(res.sessions) >= 10

    # Also build BOTH multi-user and pure-autonomous-tail sliced marathons to prove real tokenizers format them cleanly!
    marathon_multi = _build_marathon_messages(n_turns=24, autonomous_tail=False)
    marathon_auto = _build_marathon_messages(n_turns=24, autonomous_tail=True)
    multi_slices, multi_sliced = slice_marathon_messages(marathon_multi, max_session_tokens=2000)
    auto_slices, auto_sliced = slice_marathon_messages(marathon_auto, max_session_tokens=2000)
    assert multi_sliced and len(multi_slices) == 2
    assert auto_sliced and len(auto_slices) == 2
    assert auto_slices[1][1]["role"] == "user"
    assert LATE_SLICE_USER_BRIDGE in auto_slices[1][1]["content"]
    assert "EARLY_AUTO_PROMPT" in auto_slices[1][1]["content"]

    marathon_sessions = [
        fq_sessions.ParsedSession(
            source="claude",
            origin_path=str(tmp_path / f"marathon_{kind}_{i}.jsonl"),
            messages=sl,
            tool_counts={"mcp__db__query": 1},
        )
        for kind, sls in (("multi", multi_slices), ("auto", auto_slices))
        for i, sl in enumerate(sls)
    ]
    all_sessions_to_check = list(res.sessions) + marathon_sessions

    # Write collected JSONL so we also prove ingest_calibration_text end-to-end on real tokenizers
    collected_jsonl = tmp_path / "all_6_harnesses.jsonl"
    collected_jsonl.write_text(
        "\n".join(json.dumps(s.to_jsonl_record(), ensure_ascii=False) for s in all_sessions_to_check) + "\n",
        encoding="utf-8",
    )

    must_score_tools = {
        "mcp__db__query",
        "mcp__browser__click",
        "mcp__cluster__status",
        "mcp__metrics__fetch",
        "mcp__git__blame",
        "mcp__k8s__pods",
        "mcp__redis__info",
        "Skill",
        "apply_patch",
    }

    trc = os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
    for tdir in tok_dirs:
        assert tdir.is_dir(), f"tokenizer directory not found: {tdir}"
        tok = AutoTokenizer.from_pretrained(str(tdir), local_files_only=True, trust_remote_code=trc)

        scored_tools_seen: set[str] = set()
        scored_arg_snips_seen: set[str] = set()
        arg_snips_to_check = ("SELECT count(*)", "#deploy-status-btn", "deploy-check", "*** Begin Patch", "core.py")

        for idx, seg in enumerate(all_sessions_to_check):
            norm_msgs = []
            for m in seg.messages:
                mc = dict(m)
                if isinstance(mc.get("tool_calls"), list):
                    mc["tool_calls"] = _normalize_tool_calls(mc["tool_calls"])
                norm_msgs.append(mc)
            doc = StructuredDoc(category=seg.category, messages=norm_msgs, text="", tools=seg.tools or None)

            # 1. Direct apply_chat_template MUST NOT crash (no silent fallback to plain text!)
            rendered = fq_ingest._apply_chat_template_safe(
                tok,
                norm_msgs,
                add_generation_prompt=False,
                enable_thinking=False,
                tools=doc.tools,
            )
            assert isinstance(rendered, str) and rendered.strip(), (
                f"{tdir.name}: chat template crashed/returned None on session #{idx} (source={seg.source})"
            )

            # 2. Tokenize + compute kl_mask
            ids = fq_ingest._encode_tokens(tok, rendered)
            assert len(ids) > 0
            mask = fq_ingest._doc_kl_mask(doc, rendered, ids, tok)
            assert len(mask) == len(ids)
            scored_count = sum(1 for v in mask if v)
            assert scored_count > 0, f"{tdir.name}: 0 scored tokens for session #{idx} (source={seg.source})"

            # 3. Decode ONLY the kl_mask==True tokens and confirm custom MCP tool names, Skill, and args are genuinely scored!
            scored_ids = [tid for tid, keep in zip(ids, mask) if keep]
            scored_text = tok.decode(scored_ids, skip_special_tokens=False)
            for tname in seg.tool_counts:
                if tname in must_score_tools:
                    assert tname in scored_text, (
                        f"{tdir.name}: tool {tname!r} NOT scored in kl_mask==True tokens for source={seg.source}!"
                    )
                    scored_tools_seen.add(tname)
            for snip in arg_snips_to_check:
                if snip in rendered and snip in scored_text:
                    scored_arg_snips_seen.add(snip)

        assert must_score_tools.issubset(scored_tools_seen), (
            f"{tdir.name}: missing scored tools: {must_score_tools - scored_tools_seen}"
        )
        assert set(arg_snips_to_check).issubset(scored_arg_snips_seen), (
            f"{tdir.name}: missing scored custom args: {set(arg_snips_to_check) - scored_arg_snips_seen}"
        )

        # 4. Full ingest_calibration_text round-trip on the collected JSONL + direct native Claude dir
        ing_out = tmp_path / f"ing_{tdir.parent.name}_{tdir.name}"
        ing_res = fq_ingest.ingest_calibration_text(
            str(collected_jsonl),
            tdir,
            ing_out,
            rows=4,
            seq_len=512,
            pack_mode="single-doc",
            tokenizer=tok,
            pad_coverage_from_default=False,
        )
        assert ing_res["manifest"]["rows"] >= 4
        assert ing_res["manifest"]["kl_scored_tokens"] > 0


# ---------------------------------------------------------------------------
# 5. Marathon Slicing, Stratified Sampling, Multi-Project Filtering & Receipt
# ---------------------------------------------------------------------------
def _assert_strict_slice_integrity(msgs: list[dict[str, Any]]) -> None:
    """Assert every slice starts cleanly (optional system -> user), has zero orphaned tools, and valid JSON args."""
    assert msgs, "slice must not be empty"
    start_idx = 1 if msgs[0]["role"] == "system" else 0
    assert start_idx < len(msgs), "slice must contain dialogue turns"
    assert msgs[start_idx]["role"] == "user", f"slice must start on user turn, got {msgs[start_idx]['role']!r}"
    assert any(m["role"] == "assistant" for m in msgs), "slice must include at least one assistant turn"

    idx = start_idx
    while idx < len(msgs):
        m = msgs[idx]
        if m["role"] == "assistant" and m.get("tool_calls"):
            want_ids = []
            for tc in m["tool_calls"]:
                args_obj = json.loads(tc["function"]["arguments"])
                assert isinstance(args_obj, dict)
                want_ids.append(tc["id"])
            got_ids = []
            j = idx + 1
            while j < len(msgs) and msgs[j]["role"] == "tool":
                got_ids.append(msgs[j]["tool_call_id"])
                j += 1
            assert got_ids == want_ids, f"orphaned/mismatched tool_call_ids: {got_ids} != {want_ids}"
            idx = j
        else:
            assert m["role"] != "tool", f"dangling tool result found: {m}"
            idx += 1


def _build_marathon_messages(*, n_turns: int = 24, autonomous_tail: bool = False) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a senior systems engineer maintaining production services."}
    ]
    pad = "Detailed diagnostic context and module trace details for calibration fidelity. " * 6
    if autonomous_tail:
        msgs.append({"role": "user", "content": f"EARLY_AUTO_PROMPT: Refactor the entire storage layer end-to-end. {pad}"})
        for step in range(1, n_turns + 1):
            marker = f"AUTO_STEP_{step:02d}"
            c1 = f"auto_call_{step}_a"
            c2 = f"auto_call_{step}_b"
            msgs.append({
                "role": "assistant",
                "content": f"Executing {marker} edits and checks. {pad}",
                "tool_calls": [
                    {"id": c1, "type": "function", "function": {"name": "mcp__db__query", "arguments": json.dumps({"sql": f"SELECT {step}"})}},
                    {"id": c2, "type": "function", "function": {"name": "run_tests", "arguments": json.dumps({"suite": marker})}},
                ],
            })
            msgs.append({"role": "tool", "tool_call_id": c1, "name": "mcp__db__query", "content": f"rows_ok={step} {pad}"})
            msgs.append({"role": "tool", "tool_call_id": c2, "name": "run_tests", "content": f"passed={step} {pad}"})
        msgs.append({"role": "assistant", "content": f"LATE_AUTO_SUMMARY: All {n_turns} autonomous steps finished green. {pad}"})
    else:
        for step in range(1, n_turns + 1):
            marker = f"TURN_{step:02d}"
            cid = f"turn_call_{step}"
            msgs.append({"role": "user", "content": f"USER_{marker}: Inspect module {step} and verify invariants. {pad}"})
            msgs.append({
                "role": "assistant",
                "content": f"Checking {marker} with MCP tool. {pad}",
                "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": "mcp__db__query", "arguments": json.dumps({"step": step})}},
                ],
            })
            msgs.append({"role": "tool", "tool_call_id": cid, "name": "mcp__db__query", "content": f"result_{marker}: ok {pad}"})
            msgs.append({"role": "assistant", "content": f"Completed {marker} verification cleanly. {pad}"})
    return msgs


def _write_sized_codex(path: Path, *, cwd: str, tag: str, approx_tokens: int = 400, mtime: float | None = None) -> Path:
    body = (f"Analysis for {tag} in {cwd}: " + ("code_token_segment " * max(10, (approx_tokens * 4) // 38))).strip()
    rows = [
        {"type": "session_meta", "payload": {"cwd": cwd, "base_instructions": f"Instructions for {tag}."}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"Fix issue in {tag}: {body}"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": f"Resolved {tag}: {body}"}]}},
    ]
    _write_jsonl(path, rows)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _write_sized_claude(path: Path, *, cwd: str | None = None, tag: str, approx_tokens: int = 400, mtime: float | None = None) -> Path:
    body = (f"Engineering session for {tag}: " + ("impl_details_token " * max(10, (approx_tokens * 4) // 38))).strip()
    u_row: dict[str, Any] = {
        "type": "user",
        "uuid": "u1",
        "parentUuid": None,
        "message": {"role": "user", "content": f"Work on {tag}: {body}"},
    }
    a_row: dict[str, Any] = {
        "type": "assistant",
        "uuid": "a1",
        "parentUuid": "u1",
        "message": {"id": "m1", "role": "assistant", "content": [{"type": "text", "text": f"Finished {tag}: {body}"}]},
    }
    if cwd:
        u_row["cwd"] = cwd
        a_row["cwd"] = cwd
    _write_jsonl(path, [u_row, a_row])
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _write_sized_pi(path: Path, *, cwd: str, tag: str, approx_tokens: int = 400, mtime: float | None = None) -> Path:
    body = (f"Pi session {tag}: " + ("refactor_unit_token " * max(10, (approx_tokens * 4) // 40))).strip()
    rows = [
        {"type": "session", "version": 3, "id": f"pi_{tag}", "cwd": cwd},
        {"type": "message", "id": "m1", "parentId": None, "message": {"role": "user", "content": f"Audit {tag}: {body}"}},
        {"type": "message", "id": "m2", "parentId": "m1", "message": {"role": "assistant", "content": [{"type": "text", "text": f"Audited {tag}: {body}"}]}},
    ]
    _write_jsonl(path, rows)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _write_sized_antigravity(path: Path, *, workspace_uri: str, tag: str, approx_tokens: int = 400, mtime: float | None = None) -> Path:
    body = (f"Antigravity session {tag}: " + ("planner_step_token " * max(10, (approx_tokens * 4) // 38))).strip()
    rows = [
        {"step_index": 0, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "workspace_uri": workspace_uri, "content": f"Active Workspaces:\n- {workspace_uri}"},
        {"step_index": 1, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": f"Inspect {tag}: {body}"},
        {"step_index": 2, "source": "MODEL", "type": "PLANNER_RESPONSE", "content": f"Verified {tag}: {body}"},
    ]
    _write_jsonl(path, rows)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_human_size_parsing_and_stub_filtering(tmp_path: Path, capsys):
    # Human size suffix parsing
    assert parse_token_count("2M") == 2_000_000
    assert parse_token_count("2m") == 2_000_000
    assert parse_token_count("1.5M") == 1_500_000
    assert parse_token_count("500K") == 500_000
    assert parse_token_count("16K") == 16_000
    assert parse_token_count("16_384") == 16_384
    assert parse_token_count("16,384") == 16_384
    assert parse_token_count("0") == 0
    assert parse_token_count(0) == 0

    for bad in ("-5", "abc", "2X", "", "1.2.3M"):
        with pytest.raises(ValueError):
            parse_token_count(bad)

    # Micro-stub (< 200 tokens) skipping vs real (>= 200 tokens) keeping
    home = tmp_path / "home"
    proj = home / ".claude" / "projects" / "-workspace-stubcheck"
    # 2 micro-stubs (< 50 tokens each)
    for idx in range(2):
        _write_jsonl(
            proj / f"stub_{idx}.jsonl",
            [
                {"type": "user", "uuid": "u1", "parentUuid": None, "message": {"role": "user", "content": "hi"}},
                {"type": "assistant", "uuid": "a1", "parentUuid": "u1", "message": {"id": "m1", "role": "assistant", "content": [{"type": "text", "text": "hello"}]}},
            ],
        )
    # 2 substantial sessions (~450 tokens each)
    _write_sized_claude(proj / "real_1.jsonl", tag="real_1", approx_tokens=450)
    _write_sized_claude(proj / "real_2.jsonl", tag="real_2", approx_tokens=450)

    rc = collect_cli.main(["--dry-run", "--max-tokens", "500K", "--max-session-tokens", "16K"], home_dir=home)
    assert rc == 0
    out = capsys.readouterr().out
    assert "emitted=2" in out
    assert "skipped_short=2" in out
    assert "max_tokens=500,000" in out
    assert "max_session_tokens=16,000" in out

    # --max-tokens 0 and --max-session-tokens 0 mean unlimited / uncapped
    rc2 = collect_cli.main(["--dry-run", "--max-tokens", "0", "--max-session-tokens", "0"], home_dir=home)
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "max_tokens=unlimited" in out2
    assert "max_session_tokens=uncapped" in out2


def test_early_late_marathon_slicing_and_autonomous_tail(tmp_path: Path):
    # 1. Multi-user marathon: BOTH early and late turns preserved, middle dropped, zero orphaned tool calls
    multi_msgs = _build_marathon_messages(n_turns=24, autonomous_tail=False)
    multi_slices, was_sliced = slice_marathon_messages(multi_msgs, max_session_tokens=2000)
    assert was_sliced is True
    assert len(multi_slices) == 2

    early_s, late_s = multi_slices
    _assert_strict_slice_integrity(early_s)
    _assert_strict_slice_integrity(late_s)

    early_txt = json.dumps(early_s)
    late_txt = json.dumps(late_s)
    assert "USER_TURN_01" in early_txt
    assert "USER_TURN_24" not in early_txt
    assert "USER_TURN_24" in late_txt
    assert "USER_TURN_01" not in late_txt
    # Real user turn naturally starts the late slice (no bridge needed!)
    assert late_s[0]["role"] == "system"
    assert late_s[1]["role"] == "user"
    assert late_s[1]["content"] != LATE_SLICE_USER_BRIDGE

    # 2. Pure autonomous assistant+tool tail: late slice MUST start on clean user bridge (never assistant/tool!)
    auto_msgs = _build_marathon_messages(n_turns=24, autonomous_tail=True)
    auto_slices, was_sliced_a = slice_marathon_messages(auto_msgs, max_session_tokens=2000)
    assert was_sliced_a is True
    assert len(auto_slices) == 2

    early_a, late_a = auto_slices
    _assert_strict_slice_integrity(early_a)
    _assert_strict_slice_integrity(late_a)

    early_a_txt = json.dumps(early_a)
    late_a_txt = json.dumps(late_a)
    assert "EARLY_AUTO_PROMPT" in early_a_txt
    assert "AUTO_STEP_01" in early_a_txt
    assert "LATE_AUTO_SUMMARY" in late_a_txt
    assert "AUTO_STEP_24" in late_a_txt
    assert late_a[0]["role"] == "system"
    assert late_a[1]["role"] == "user"
    assert LATE_SLICE_USER_BRIDGE in late_a[1]["content"]
    assert "EARLY_AUTO_PROMPT" in late_a[1]["content"]

    # 3. End-to-end via collect_sessions with max_session_tokens="2K" vs "0"
    marathon_file = tmp_path / "marathon.jsonl"
    _write_jsonl(marathon_file, [{"messages": auto_msgs, "cwd": "/workspace/marathon-repo"}])

    res_sliced = fq_sessions.collect_sessions(paths=[marathon_file], max_session_tokens="2K")
    assert res_sliced.stats.sliced_marathons == 1
    assert res_sliced.stats.sessions_emitted == 2
    for seg in res_sliced.sessions:
        _assert_strict_slice_integrity(seg.messages)

    res_uncapped = fq_sessions.collect_sessions(paths=[marathon_file], max_session_tokens=0)
    assert res_uncapped.stats.sliced_marathons == 0
    assert res_uncapped.stats.sessions_emitted == 1


def test_stratified_sampling_balanced_vs_recent_vs_all_and_early_stop(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    now = 1_797_500_000.0  # fixed deterministic timestamp (Dec 2026)

    # 1 giant harness: Claude has 80 files across 4 weeks and 4 projects (including the 10 newest files!)
    claude_projects = ["alpha", "beta", "gamma", "delta"]
    for i in range(80):
        wk = i % 4
        proj_name = claude_projects[i % len(claude_projects)]
        # Make first 10 files strictly newest (within last 2 hours)
        ts = (now - i * 300.0) if i < 10 else (now - wk * 7 * 86400.0 - (i + 10) * 600.0)
        fp = home / ".claude" / "projects" / f"-Users-dev-Projects-{proj_name}" / f"c_{i:03d}.jsonl"
        _write_sized_claude(fp, cwd=f"/Users/dev/Projects/{proj_name}", tag=f"claude_{i}", approx_tokens=600, mtime=ts)

    # Smaller sibling harnesses across multiple weeks & projects
    for i in range(10):
        wk = i % 3
        proj_name = "codex-api" if i % 2 == 0 else "codex-cli"
        ts = now - wk * 7 * 86400.0 - (i + 20) * 900.0
        fp = home / ".codex" / "sessions" / "2026" / "12" / f"rollout_{i:02d}.jsonl"
        _write_sized_codex(fp, cwd=f"/Users/dev/Projects/{proj_name}", tag=f"codex_{i}", approx_tokens=600, mtime=ts)

    for i in range(10):
        wk = i % 3
        proj_name = "pi-core" if i % 2 == 0 else "pi-ui"
        ts = now - wk * 7 * 86400.0 - (i + 25) * 900.0
        fp = home / ".pi" / "agent" / "sessions" / f"--Users-dev-Projects-{proj_name}--" / f"pi_{i:02d}.jsonl"
        _write_sized_pi(fp, cwd=f"/Users/dev/Projects/{proj_name}", tag=f"pi_{i}", approx_tokens=600, mtime=ts)

    for i in range(6):
        wk = i % 2
        ts = now - wk * 7 * 86400.0 - (i + 30) * 900.0
        fp = home / ".gemini" / "antigravity" / "brain" / f"conv-{i:02d}" / ".system_generated" / "logs" / "transcript_full.jsonl"
        _write_sized_antigravity(fp, workspace_uri="file:///Users/dev/Projects/ag-service", tag=f"ag_{i}", approx_tokens=600, mtime=ts)

    total_files = 80 + 10 + 10 + 6

    # Spy on parse_session_source to prove balanced mode early-stops WITHOUT parsing all 106 files!
    parse_calls = 0
    orig_parse = fq_sessions.parse_session_source

    def _spy_parse(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(*args, **kwargs)

    monkeypatch.setattr(fq_sessions, "parse_session_source", _spy_parse)

    # 1. balanced mode with max_tokens="12K": fast early stop + balanced across all 4 harnesses/weeks/projects!
    res_bal = fq_sessions.collect_sessions(home_dir=home, sampling="balanced", max_tokens="12K", now_ts=now)
    st_bal = res_bal.stats
    assert st_bal.files_discovered == total_files
    assert st_bal.stopped_early is True
    assert st_bal.files_scanned < 35, f"balanced mode should early-stop fast, scanned {st_bal.files_scanned}/{total_files}"
    assert parse_calls == st_bal.files_scanned
    # All 4 harnesses represented, and giant Claude (75% of files!) CANNOT monopolize token share!
    assert set(st_bal.tokens_by_harness.keys()) == {"claude", "codex", "pi", "antigravity"}
    claude_share = st_bal.tokens_by_harness["claude"] / max(1, st_bal.estimated_tokens)
    assert claude_share < 0.45, f"giant harness monopolized balanced pack: claude_share={claude_share:.2%}"
    assert st_bal.weeks_covered >= 2
    assert len(st_bal.project_counts) >= 4

    # 2. recent mode with max_tokens="6K": strictly newest-first (all from the 10 newest Claude files!) & early stop
    parse_calls = 0
    res_rec = fq_sessions.collect_sessions(home_dir=home, sampling="recent", max_tokens="6K", now_ts=now)
    st_rec = res_rec.stats
    assert st_rec.stopped_early is True
    assert st_rec.files_scanned < 20
    assert set(st_rec.sessions_by_harness.keys()) == {"claude"}

    # 3. all mode (no max_tokens passed): sets unlimited (0) and scans ALL 106 files!
    parse_calls = 0
    res_all = fq_sessions.collect_sessions(home_dir=home, sampling="all", now_ts=now)
    st_all = res_all.stats
    assert st_all.max_tokens == 0
    assert st_all.stopped_early is False
    assert st_all.files_scanned == total_files
    assert st_all.sessions_emitted == total_files

    # 4. all mode WITH explicit max_tokens="6K" still honors the explicit cap
    res_all_cap = fq_sessions.collect_sessions(home_dir=home, sampling="all", max_tokens="6K", now_ts=now)
    assert res_all_cap.stats.max_tokens == 6_000
    assert res_all_cap.stats.stopped_early is True
    assert res_all_cap.stats.files_scanned < 20


def test_encoded_project_paths_keep_adjacent_separators():
    # A slash followed by a dot and repeated underscores each encode as two dashes.
    filt = fq_sessions._ProjectFilter(["/workspace/.local/my__app"])
    for slug in ("-workspace--local-my--app", "-workspace--local-my--app-src", "-workspace-local-my-app"):
        assert filt.matches(cwd=None, project=None, path=None, encoded_slug=slug)
    for slug in ("-different--local-my--app", "-workspace--local-my--application"):
        assert not filt.matches(cwd=None, project=None, path=None, encoded_slug=slug)
    # A literal repeated dash in the source slug must not become a looser project filter.
    ordinary = fq_sessions._ProjectFilter(["/workspace/my-app"])
    assert not ordinary.matches(cwd=None, project=None, path=None, encoded_slug="-workspace-my--app")


def test_multi_project_filtering_substrings_paths_and_fast_reject(tmp_path: Path, monkeypatch, capsys):
    home = tmp_path / "home"
    real_repo = tmp_path / "live-local-repo"
    real_repo.mkdir()
    real_sub = real_repo / "packages" / "core"
    real_sub.mkdir(parents=True)
    sibling_repo = tmp_path / "live-local-repo-other"
    sibling_repo.mkdir()

    # Claude projects (unambiguous encoded slugs!)
    _write_sized_claude(home / ".claude" / "projects" / "-Users-dev-Projects-my-rust-app" / "s1.jsonl", tag="cl_rust")
    _write_sized_claude(home / ".claude" / "projects" / "-Users-dev-Projects-api" / "s2.jsonl", tag="cl_api")
    _write_sized_claude(home / ".claude" / "projects" / "-Users-dev-Projects-unrelated-other" / "s3.jsonl", tag="cl_other")
    # Claude slug matching real_repo resolved path
    repo_slug = "-" + str(real_repo.resolve()).strip("/").replace("/", "-").replace("_", "-").replace(".", "-")
    _write_sized_claude(home / ".claude" / "projects" / repo_slug / "s_local.jsonl", tag="cl_local_repo")

    # Codex sessions (cwd inside session_meta)
    _write_sized_codex(home / ".codex" / "sessions" / "2026" / "12" / "cx_fe.jsonl", cwd="/workspace/frontend", tag="cx_fe")
    _write_sized_codex(home / ".codex" / "sessions" / "2026" / "12" / "cx_local.jsonl", cwd=str(real_sub), tag="cx_local_sub")
    _write_sized_codex(home / ".codex" / "sessions" / "2026" / "12" / "cx_sib.jsonl", cwd=str(sibling_repo), tag="cx_sibling")

    # Pi sessions (cwd inside session header)
    _write_sized_pi(home / ".pi" / "agent" / "sessions" / "proj" / "pi_api.jsonl", cwd="/workspace/api", tag="pi_api")
    _write_sized_pi(home / ".pi" / "agent" / "sessions" / "proj" / "pi_other.jsonl", cwd="/workspace/unrelated-other", tag="pi_other")

    # Antigravity sessions (workspace_uri)
    _write_sized_antigravity(
        home / ".gemini" / "antigravity" / "brain" / "conv-rust" / ".system_generated" / "logs" / "transcript_full.jsonl",
        workspace_uri="file:///Users/dev/Projects/my-rust-app",
        tag="ag_rust",
    )
    _write_sized_antigravity(
        home / ".gemini" / "antigravity" / "brain" / "conv-other" / ".system_generated" / "logs" / "transcript_full.jsonl",
        workspace_uri="file:///Users/dev/Projects/unrelated-other",
        tag="ag_other",
    )

    # OpenCode storage dir (session metadata directory)
    oc_storage = home / ".local" / "share" / "opencode" / "storage"
    (oc_storage / "session" / "fe_proj").mkdir(parents=True, exist_ok=True)
    (oc_storage / "session" / "fe_proj" / "ses_fe.json").write_text(
        json.dumps({"id": "ses_fe", "directory": "/workspace/frontend"}), encoding="utf-8"
    )
    (oc_storage / "message" / "ses_fe").mkdir(parents=True, exist_ok=True)
    (oc_storage / "message" / "ses_fe" / "m1.json").write_text(
        json.dumps({"id": "m1", "sessionID": "ses_fe", "role": "user", "time": {"created": 100}}), encoding="utf-8"
    )
    (oc_storage / "message" / "ses_fe" / "m2.json").write_text(
        json.dumps({"id": "m2", "sessionID": "ses_fe", "role": "assistant", "time": {"created": 101}}), encoding="utf-8"
    )
    (oc_storage / "part" / "m1").mkdir(parents=True, exist_ok=True)
    (oc_storage / "part" / "m2").mkdir(parents=True, exist_ok=True)
    (oc_storage / "part" / "m1" / "p1.json").write_text(
        json.dumps({"id": "p1", "type": "text", "text": "Inspect frontend bundle sizes. " + ("bundle_metrics " * 30)}), encoding="utf-8"
    )
    (oc_storage / "part" / "m2" / "p2.json").write_text(
        json.dumps({"id": "p2", "type": "text", "text": "Reduced frontend bundle by 35%. " + ("bundle_opt " * 30)}), encoding="utf-8"
    )

    # 1. Case-insensitive substring filter + prove Claude unrelated-other was fast-rejected without parsing!
    parsed_paths: list[str] = []
    orig_parse = fq_sessions.parse_session_source

    def _spy_parse(p, *args, **kwargs):
        parsed_paths.append(str(p))
        return orig_parse(p, *args, **kwargs)

    monkeypatch.setattr(fq_sessions, "parse_session_source", _spy_parse)

    res_rust = fq_sessions.collect_sessions(home_dir=home, projects=["MY-RUST-APP"])
    assert {s.source for s in res_rust.sessions} == {"claude", "antigravity"}
    assert len(res_rust.sessions) == 2
    assert not any("unrelated-other" in p and ".claude" in p for p in parsed_paths), "Claude non-matching slug should fast-reject!"
    assert not any("cx_fe" in p for p in parsed_paths), "Codex non-matching line-1 cwd should fast-reject!"

    # 2. Comma-separated AND repeatable CLI --project api,frontend vs --project api --project frontend
    out1 = tmp_path / "proj_comma.jsonl"
    rc1 = collect_cli.main(["--project", "api,frontend", "--out", str(out1)], home_dir=home)
    assert rc1 == 0
    recs1 = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs1) == 4  # claude api, pi api, codex frontend, opencode frontend
    assert {r["source"] for r in recs1} == {"claude", "pi", "codex", "opencode"}

    out2 = tmp_path / "proj_repeat.jsonl"
    rc2 = collect_cli.main(["--project", "api", "--project", "frontend", "--out", str(out2)], home_dir=home)
    assert rc2 == 0
    recs2 = [json.loads(line) for line in out2.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs2) == 4
    assert {r["source"] for r in recs2} == {"claude", "pi", "codex", "opencode"}

    # 3. Folder path resolution with `--project .` (matches real_repo + real_sub, rejects sibling_repo!)
    monkeypatch.chdir(real_repo)
    rc3 = collect_cli.main(["--dry-run", "--project", "."], home_dir=home)
    assert rc3 == 0
    txt3 = capsys.readouterr().out
    assert "emitted=2" in txt3
    res_dot = fq_sessions.collect_sessions(home_dir=home, projects=["."])
    assert len(res_dot.sessions) == 2
    assert {s.source for s in res_dot.sessions} == {"claude", "codex"}
    all_dot_txt = json.dumps([s.to_jsonl_record() for s in res_dot.sessions])
    assert "cx_sibling" not in all_dot_txt


def test_representativeness_receipt_and_thin_sample_warning(tmp_path: Path, capsys):
    home = tmp_path / "home"
    base_ts = 1_797_500_000.0

    # Create 10 distinct projects across 4 weeks (10 sessions -> triggers thin-sample warning + top-8 project truncation)
    for i in range(10):
        ts = base_ts - (i % 4) * 7 * 86400.0
        _write_sized_claude(
            home / ".claude" / "projects" / f"-Users-dev-Projects-proj-{i:02d}" / f"s_{i}.jsonl",
            cwd=f"/Users/dev/Projects/proj-{i:02d}",
            tag=f"p{i}",
            approx_tokens=500,
            mtime=ts,
        )

    rc = collect_cli.main(["--dry-run"], home_dir=home)
    assert rc == 0
    receipt = capsys.readouterr().out
    assert "Sampling & caps:" in receipt
    assert "mode=balanced" in receipt
    assert "Files inspected:" in receipt and "discovered" in receipt
    assert "Harness share:" in receipt and "claude=100.0%" in receipt
    assert "Projects covered:       10 distinct" in receipt
    assert "(+2 more)" in receipt  # Top 8 shown + 2 more
    assert "Date span:" in receipt and "weeks)" in receipt
    assert "WARNING: small sample" in receipt
    assert "consider widening --days or adding harnesses" in receipt

    # Now add enough sessions/tokens (>= 20 sessions AND >= 100K tokens) -> thin-sample warning MUST clear!
    for i in range(10, 26):
        ts = base_ts - (i % 3) * 7 * 86400.0
        _write_sized_codex(
            home / ".codex" / "sessions" / "2026" / "12" / f"big_{i}.jsonl",
            cwd="/Users/dev/Projects/big-service",
            tag=f"big_{i}",
            approx_tokens=6500,
            mtime=ts,
        )

    rc_big = collect_cli.main(["--dry-run"], home_dir=home)
    assert rc_big == 0
    receipt_big = capsys.readouterr().out
    assert "WARNING: small sample" not in receipt_big
    assert "Harness share:" in receipt_big and "codex=" in receipt_big and "claude=" in receipt_big


def test_tool_schema_synthesis_terminal_noise_and_antigravity_subagent_recovery(tmp_path: Path):
    from fitq.text.session_hygiene import strip_terminal_noise, synthesize_tool_schemas_from_messages

    # 1. Terminal noise stripping cleans ANSI escapes & braille spinner \r redraws
    noisy = "\x1b[32mOK\x1b[0m\n\r\r⣾\r\r⣽\r\r⣻\rPreflight: ready\n\n\n\n\nDone"
    cleaned = strip_terminal_noise(noisy)
    assert "\x1b" not in cleaned
    assert "⣾" not in cleaned and "⣽" not in cleaned
    assert "OK" in cleaned and "Preflight: ready" in cleaned and "Done" in cleaned

    # 2. Synthesized OpenAI tool schemas from observed tool_calls preserve custom params/types
    synth = synthesize_tool_schemas_from_messages([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "run_command",
                        "arguments": json.dumps({"CommandLine": "pytest -q", "WaitMsBeforeAsync": 5000, "IsDaemon": False}),
                    },
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {
                        "name": "mcp__custom__inspect",
                        "arguments": json.dumps({"path": "a/b.py", "tags": ["v2"]}),
                    },
                },
            ],
        }
    ])
    by_name = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in synth}
    assert set(by_name) == {"run_command", "mcp__custom__inspect"}
    assert by_name["run_command"] == {
        "CommandLine": {"type": "string"},
        "IsDaemon": {"type": "boolean"},
        "WaitMsBeforeAsync": {"type": "integer"},
    }
    assert by_name["mcp__custom__inspect"] == {
        "path": {"type": "string"},
        "tags": {"type": "array"},
    }

    # 3. T3 Code Antigravity auto-discovery + subagent SYSTEM_MESSAGE task recovery + T3 wrapper stripping
    home = tmp_path / "home"
    t3_brain = (
        home / ".t3" / "userdata" / "providers" / "antigravity"
        / "provhash01" / "antigravity-acp" / "brain"
    )
    sub_log = t3_brain / "sub-001" / ".system_generated" / "logs" / "transcript_full.jsonl"
    _write_jsonl(
        sub_log,
        [
            {
                "step_index": 0,
                "source": "SYSTEM",
                "type": "SYSTEM_MESSAGE",
                "content": (
                    "The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n"
                    "<SYSTEM_MESSAGE>\n"
                    "[Message] timestamp=2026-12-18T05:27:23Z sender=parent-1 priority=MESSAGE_PRIORITY_HIGH "
                    "content=Implement sharded safetensors support in fitq/format/safetensors_v2.py and verify.\n"
                    "</SYSTEM_MESSAGE>"
                ),
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "content": "",
                "tool_calls": [{"name": "read_file", "args": {"Path": "/repo/safetensors_v2.py", "EndLine": 120}}],
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "GENERIC",
                "content": "\r\r⣾\r\r⣽\rShowing lines 1-120",
            },
        ],
    )
    main_log = t3_brain / "main-001" / ".system_generated" / "logs" / "transcript_full.jsonl"
    _write_jsonl(
        main_log,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "content": (
                    "<USER_REQUEST>\n<t3_code_instructions>\nGIANT_T3_BOILERPLATE\n</t3_code_instructions>\n"
                    "Fix the parser bug in sessions.py\n</USER_REQUEST>"
                    "<runtime_info>harness meta</runtime_info>"
                ),
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "content": "Checking sessions.py now.",
                "tool_calls": [{"name": "run_command", "args": {"CommandLine": "git status"}}],
            },
            {"step_index": 2, "source": "MODEL", "type": "GENERIC", "content": "On branch main"},
        ],
    )

    res = fq_sessions.collect_sessions(
        sources=["antigravity"],
        home_dir=home,
        min_session_tokens=0,
    )
    assert len(res.sessions) == 2
    by_origin = {Path(s.origin_path).parent.parent.parent.name: s for s in res.sessions}
    sub_s = by_origin["sub-001"]
    assert sub_s.messages[0]["role"] == "user"
    assert "Implement sharded safetensors support" in sub_s.messages[0]["content"]
    assert LATE_SLICE_USER_BRIDGE not in sub_s.messages[0]["content"]
    assert "⣾" not in sub_s.messages[2]["content"]
    assert sub_s.tools and sub_s.tools[0]["function"]["name"] == "read_file"

    main_s = by_origin["main-001"]
    assert main_s.messages[0]["role"] == "user"
    assert main_s.messages[0]["content"] == "Fix the parser bug in sessions.py"
    assert "GIANT_T3_BOILERPLATE" not in main_s.messages[0]["content"]
    assert main_s.tools and main_s.tools[0]["function"]["name"] == "run_command"


def test_lineage_exclude_list_projects_dedup_and_worktree_code_slice(tmp_path: Path, capsys):
    from fitq.text.session_hygiene import dedup_near_duplicate_sessions, resolve_canonical_git_root

    # 1. Lineage preserved across marathon slices (same session_id, slice_index 0 vs 1)
    m_file = tmp_path / "marathon_lineage.jsonl"
    _write_jsonl(m_file, [{"messages": _build_marathon_messages(n_turns=24, autonomous_tail=False), "cwd": "/workspace/alpha"}])
    res_m = fq_sessions.collect_sessions(paths=[m_file], max_session_tokens="2K", dedup_cosine=0.0)
    assert len(res_m.sessions) == 2
    r0, r1 = res_m.sessions[0].to_jsonl_record(), res_m.sessions[1].to_jsonl_record()
    assert r0["session_id"] == r1["session_id"]
    assert "slice_index" not in r0 and r1["slice_index"] == 1
    assert r0["project"] == "alpha" and r1["project"] == "alpha"

    # 2. --list-projects and --exclude-project
    home = tmp_path / "home"
    ts = 1_797_500_000.0
    _write_sized_claude(
        home / ".claude" / "projects" / "-Users-dev-Projects-keep-engine" / "k1.jsonl",
        cwd="/Users/dev/Projects/keep-engine", tag="keep_eng", approx_tokens=500, mtime=ts,
    )
    _write_sized_claude(
        home / ".claude" / "projects" / "-Users-dev-Projects-personal-notes" / "p1.jsonl",
        cwd="/Users/dev/Projects/personal-notes", tag="p_notes", approx_tokens=500, mtime=ts,
    )
    assert collect_cli.main(["--list-projects"], home_dir=home) == 0
    inv_out = capsys.readouterr().out
    assert "keep-engine" in inv_out and "personal-notes" in inv_out

    res_ex = fq_sessions.collect_sessions(
        sources=["claude"], exclude_projects=["personal-notes"], home_dir=home, min_session_tokens=0,
    )
    assert len(res_ex.sessions) == 1
    assert res_ex.sessions[0].project == "keep-engine"

    # 3. CPU near-duplicate collapse drops rich clones while keeping distinct sessions and sibling slices
    rich_a = (
        "Refactor the CUDA Ampere warp shuffle kernel for two-sided LDLQ block quantization across "
        "grouped MoE experts, aligning shared memory bank stride padding and verifying bit-exact "
        "dequantization against the Python reference harness on sm_80 with compute-sanitizer memcheck."
    )
    rich_a_near = rich_a + " Also check racecheck zero errors."
    rich_b = (
        "Configure PostgreSQL logical replication slots with wal2json streaming into Apache Kafka "
        "partitions, tuning consumer group rebalance timeouts, schema registry Avro compatibility, "
        "and Prometheus alerting thresholds for dead-letter queue lag."
    )
    s1 = fq_sessions.ParsedSession(source="omp", origin_path="a1", session_id="sid_a1", messages=[{"role": "user", "content": rich_a}, {"role": "assistant", "content": rich_a}])
    s1_sib = fq_sessions.ParsedSession(source="omp", origin_path="a1", session_id="sid_a1", slice_index=1, messages=[{"role": "user", "content": rich_a}, {"role": "assistant", "content": rich_a}])
    s2_dup = fq_sessions.ParsedSession(source="omp", origin_path="a2", session_id="sid_a2", messages=[{"role": "user", "content": rich_a_near}, {"role": "assistant", "content": rich_a_near}])
    s3_diff = fq_sessions.ParsedSession(source="omp", origin_path="b1", session_id="sid_b1", messages=[{"role": "user", "content": rich_b}, {"role": "assistant", "content": rich_b}])
    kept, n_drop = dedup_near_duplicate_sessions([s1, s1_sib, s2_dup, s3_diff], max_cosine=0.92)
    assert n_drop == 1
    assert [x.session_id for x in kept] == ["sid_a1", "sid_a1", "sid_b1"]

    # 4. Worktree-collapsed active-repo code slice (--include-code) + secret redaction
    main_repo = tmp_path / "my-engine"
    (main_repo / ".git" / "worktrees" / "wt1").mkdir(parents=True)
    (main_repo / "src").mkdir(parents=True)
    (main_repo / "src" / "kernel.zig").write_text(
        'const std = @import("std");\n'
        f'// API_KEY={PLANTED_SECRETS["openai_sk"]}\n'
        + ("pub fn gemv_tile(x: f32) f32 { return x * 2.0; }\n" * 20),
        encoding="utf-8",
    )
    wt_repo = tmp_path / "my-engine-wt1"
    wt_repo.mkdir()
    (wt_repo / ".git").write_text(f"gitdir: {main_repo / '.git' / 'worktrees' / 'wt1'}\n", encoding="utf-8")
    assert resolve_canonical_git_root(wt_repo) == main_repo.resolve()

    wt_ses = tmp_path / "wt_ses.jsonl"
    _write_sized_claude(wt_ses, cwd=str(wt_repo), tag="wt_zig", approx_tokens=400, mtime=ts)
    res_code = fq_sessions.collect_sessions(
        paths=[wt_ses], include_code=True, max_tokens="2K", min_session_tokens=0, dedup_cosine=0.0,
    )
    assert res_code.stats.code_chunks_added >= 1
    code_segs = [s for s in res_code.sessions if s.source == "local_repo"]
    assert code_segs and code_segs[0].category == "code" and code_segs[0].project == "my-engine"
    code_txt = json.dumps(code_segs[0].to_jsonl_record())
    assert PLANTED_SECRETS["openai_sk"] not in code_txt
    assert REDACTED_TOKEN in code_txt


def test_collect_smart_curation_picker_caps_dead_loops_and_chrono_eval(tmp_path: Path, capsys):
    """Verify --list-projects --json, interactive picker, project cap, dead-loop filter, and --eval-out."""
    # 1. Dead-loop filter drops pure error spin-loops while keeping normal coding sessions
    spin_msgs = [{"role": "user", "content": "Run cargo test please"}]
    for i in range(7):
        spin_msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": {"cmd": "cargo test"}}}]})
        spin_msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "bash", "content": "Error: command exited with code 1\nTraceback: failed"})
    spin_seg = fq_sessions.ParsedSession(source="claude", origin_path="spin.jsonl", session_id="spin", messages=spin_msgs)
    good_seg = fq_sessions.ParsedSession(
        source="claude", origin_path="good.jsonl", session_id="good",
        messages=[
            {"role": "user", "content": "Refactor the async worker pool to eliminate shutdown races"},
            {"role": "assistant", "content": "I fixed the shutdown race by closing the channel before joining worker threads and verified all tests pass."},
        ],
    )
    assert fq_sessions._is_dead_loop_session(spin_seg) is True
    assert fq_sessions._is_dead_loop_session(good_seg) is False

    # 2. Per-project dominance cap limits a 90%-dominant project when >= 3 substantial projects exist
    mk_msg = lambda txt: [{"role": "user", "content": txt * 15}, {"role": "assistant", "content": txt * 15}]
    big_msg = lambda txt: [{"role": "user", "content": txt * 4000}, {"role": "assistant", "content": txt * 4000}]
    many_dom = [
        fq_sessions.ParsedSession(source="claude", origin_path=f"a{i}", session_id=f"a{i}", project="giant_repo", timestamp=1000.0 + i, messages=big_msg(f"giant work {i} "))
        for i in range(18)
    ]
    few_b = [
        fq_sessions.ParsedSession(source="claude", origin_path="b0", session_id="b0", project="repo_b", timestamp=1020.0, messages=big_msg("beta work ")),
        fq_sessions.ParsedSession(source="claude", origin_path="b1", session_id="b1", project="repo_b", timestamp=1021.0, messages=big_msg("beta work 2 ")),
    ]
    few_c = [
        fq_sessions.ParsedSession(source="claude", origin_path="c0", session_id="c0", project="repo_c", timestamp=1022.0, messages=big_msg("gamma work ")),
        fq_sessions.ParsedSession(source="claude", origin_path="c1", session_id="c1", project="repo_c", timestamp=1023.0, messages=big_msg("gamma work 2 ")),
    ]
    capped, n_drop = fq_sessions._apply_project_dominance_cap(many_dom + few_b + few_c, max_share=0.50)
    assert n_drop >= 10
    g_tok = sum(s.estimated_tokens() for s in capped if s.project == "giant_repo")
    tot_tok = sum(s.estimated_tokens() for s in capped)
    assert g_tok / float(tot_tok) <= 0.55

    # 3. Chronological split holds out newest distinct sessions with zero session_id overlap
    all_chrono = [
        fq_sessions.ParsedSession(source="claude", origin_path=f"s{i}", session_id=f"sid_{i}", slice_index=sl, project="app", timestamp=1000.0 + i * 100.0, messages=mk_msg(f"task {i} "))
        for i in range(10)
        for sl in (0, 1)
    ]
    tr_s, ev_s = fq_sessions.split_sessions_chronological(all_chrono, eval_frac=0.20)
    tr_ids = {s.session_id for s in tr_s}
    ev_ids = {s.session_id for s in ev_s}
    assert tr_ids.isdisjoint(ev_ids)
    assert ev_ids == {"sid_8", "sid_9"}
    assert len(ev_s) == 4  # both slices of sid_8 and sid_9 kept together in eval

    # 4. Interactive project picker parsing
    inv_stub = [
        {"project": "alpha", "files": 10, "bytes": 100000, "harnesses": {"claude": 10}, "latest_mtime": time.time(), "age_days": 1.0, "share_bytes_pct": 60.0},
        {"project": "beta", "files": 5, "bytes": 50000, "harnesses": {"codex": 5}, "latest_mtime": time.time() - 100 * 86400, "age_days": 100.0, "share_bytes_pct": 40.0},
    ]
    assert collect_cli._prompt_interactive_projects(inv_stub, input_fn=lambda _: "1") == (["alpha"], None, False, False)
    assert collect_cli._prompt_interactive_projects(inv_stub, input_fn=lambda _: "-2") == (None, ["beta"], False, False)
    assert collect_cli._prompt_interactive_projects(inv_stub, input_fn=lambda _: "all") == (None, None, True, False)
    assert collect_cli._prompt_interactive_projects(inv_stub, input_fn=lambda _: "q") == (None, None, False, True)
    capsys.readouterr()

    # 5. --list-projects --json and --eval-out CLI end-to-end
    home = tmp_path / "home_smart"
    ts_base = time.time() - 5 * 86400
    for i in range(6):
        p = home / ".claude" / "projects" / f"-Users-dev-proj{i % 3}" / f"s{i}.jsonl"
        _write_sized_claude(p, cwd=f"/Users/dev/proj{i % 3}", tag=f"smart_task_{i}", approx_tokens=300, mtime=ts_base + i * 3600)
    rc_j = collect_cli.main(["--list-projects", "--json"], home_dir=home)
    assert rc_j == 0
    inv_json = json.loads(capsys.readouterr().out)
    assert len(inv_json["projects"]) == 3
    assert all("age_days" in r and "share_bytes_pct" in r and r["sample_paths"] for r in inv_json["projects"])

    out_tr = tmp_path / "train.jsonl"
    out_ev = tmp_path / "eval.jsonl"
    rc_w = collect_cli.main(
        ["-y", "--out", str(out_tr), "--eval-out", str(out_ev), "--eval-frac", "0.33", "--dedup-threshold", "0"],
        home_dir=home,
    )
    assert rc_w == 0
    out_summary = capsys.readouterr().out
    assert "Sample tasks (sanity check):" in out_summary
    assert "Held-out eval written:" in out_summary
    tr_recs = [json.loads(l) for l in out_tr.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev_recs = [json.loads(l) for l in out_ev.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert tr_recs and ev_recs
    assert {r["session_id"] for r in tr_recs}.isdisjoint({r["session_id"] for r in ev_recs})




