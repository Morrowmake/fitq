# SPDX-License-Identifier: Apache-2.0
"""Unit tests for direct HF calibration dataset loading and stream-aware native JSONL ingest."""
from __future__ import annotations

import gzip
import json
import struct
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from fitq import quantize
from fitq.text import hf_calib, ingest
from fitq.text.stream import StructuredDoc


class _AddedVocabChatTok:
    """Offline stub tokenizer with added special tokens (where EOS == PAD >= base vocab_size).

    Models a tokenizer whose base ``vocab_size`` is 200, while added special tokens live at
    IDs 200..209 (``effective_vocab_size == 210``) with ``eos_token_id == pad_token_id == 200``.
    """

    vocab_size = 200
    eos_token_id = 200
    pad_token_id = 200
    bos_token_id = None
    added_tokens_encoder = {
        "<|eos|>": 200,
        "<|user|>": 201,
        "<|assistant|>": 202,
        "<|tool|>": 203,
        "<think>": 204,
        "</think>": 205,
        "<tool_call>": 206,
        "</tool_call>": 207,
        "<|system|>": 208,
    }
    added_tokens_decoder = {v: k for k, v in added_tokens_encoder.items()}

    def __init__(self) -> None:
        self.template_calls: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return 210

    def apply_chat_template(
        self,
        msgs: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = None,
    ) -> str:
        assert tokenize is False
        self.template_calls.append({
            "roles": [m["role"] for m in msgs],
            "add_generation_prompt": add_generation_prompt,
            "enable_thinking": enable_thinking,
            "has_tools": bool(tools),
            "reasoning_effort": reasoning_effort,
            "preserve_thinking": preserve_thinking,
        })
        parts: list[str] = []
        if tools:
            parts.append(f"<|system|>TOOLS:{json.dumps(tools, ensure_ascii=False)}<|eos|>")
        for m in msgs:
            role = m["role"]
            body = str(m.get("content", ""))
            if role == "assistant":
                rc = m.get("reasoning_content")
                tc = m.get("tool_calls")
                seg = "<|assistant|>"
                if isinstance(rc, str) and rc.strip():
                    seg += f"<think>{rc}</think>"
                if body:
                    seg += body
                if tc:
                    seg += f"<tool_call>{json.dumps(tc, ensure_ascii=False)}</tool_call>"
                seg += "<|eos|>"
                parts.append(seg)
            elif role == "user":
                parts.append(f"<|user|>{body}<|eos|>")
            elif role == "tool":
                parts.append(f"<|tool|>{body}<|eos|>")
            else:
                parts.append(f"<|system|>{body}<|eos|>")
        if add_generation_prompt:
            parts.append("<|assistant|>")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        ids: list[int] = []
        tokens_sorted = sorted(self.added_tokens_encoder.items(), key=lambda kv: len(kv[0]), reverse=True)
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for tok_str, tid in tokens_sorted:
                if text.startswith(tok_str, i):
                    ids.append(tid)
                    i += len(tok_str)
                    matched = True
                    break
            if not matched:
                ids.append(10 + (ord(text[i]) % 180))
                i += 1
        return ids


def test_parse_hf_dataset_spec_revisions_and_local_exclusions(tmp_path: Path):
    # Basic owner/repo and @revision forms
    s1 = hf_calib.parse_hf_dataset_spec("example-org/fitq-panel-v1")
    assert s1 == hf_calib.HFDatasetSpec(repo_id="example-org/fitq-panel-v1", revision=None, subset=None, split=None)

    s2 = hf_calib.parse_hf_dataset_spec("example-org/fitq-panel-v1@a1b2c3d4")
    assert s2 == hf_calib.HFDatasetSpec(repo_id="example-org/fitq-panel-v1", revision="a1b2c3d4", subset=None, split=None)

    s3 = hf_calib.parse_hf_dataset_spec("hf:example-org/fitq-panel-v1@v1.0.0")
    assert s3 == hf_calib.HFDatasetSpec(repo_id="example-org/fitq-panel-v1", revision="v1.0.0", subset=None, split=None)

    s4 = hf_calib.parse_hf_dataset_spec("hf:example-org/corpus@main:en:validation")
    assert s4 == hf_calib.HFDatasetSpec(repo_id="example-org/corpus", revision="main", subset="en", split="validation")

    assert ingest.is_hf_dataset_spec("example-org/fitq-panel-v1@a1b2c3d4")
    assert ingest.is_hf_dataset_spec("hf:example-org/fitq-panel-v1@v1.0")

    # Local paths and missing local files with known extensions (including '@' in filename or backslashes)
    # are never treated as HF repos and never raise on parse.
    for non_hf in (
        "data/calibration.jsonl",
        "data/calib@2026.jsonl",
        "runs/panel@v1.jsonl.gz",
        "data/file@2.txt",
        "./dir/file.txt",
        "/tmp/nonexistent/calib.jsonl",
        "a/b/c",
        "a/b/c@",
        "data/calib.jsonl@",
        r"foo\bar/baz",
        r"foo\bar/baz@",
        ".hidden/repo@",
        "org/.hidden@",
        "org name/repo@",
        "org/repo name@",
    ):
        assert hf_calib.parse_hf_dataset_spec(non_hf) is None, f"expected None for {non_hf!r}"
        assert not ingest.is_hf_dataset_spec(non_hf), f"expected False for {non_hf!r}"

    local_dir = tmp_path / "org" / "repo"
    local_dir.mkdir(parents=True)
    assert hf_calib.parse_hf_dataset_spec(str(local_dir)) is None

    # Empty/malformed revision on a valid owner/repo fails closed (and is_hf_dataset_spec stays True so callers fail closed)
    assert ingest.is_hf_dataset_spec("example-org/fitq-panel-v1@")
    with pytest.raises(ValueError, match="revision"):
        hf_calib.parse_hf_dataset_spec("example-org/fitq-panel-v1@")
    with pytest.raises(ValueError, match="revision"):
        hf_calib.parse_hf_dataset_spec("hf:example-org/fitq-panel-v1@../bad")
    with pytest.raises(ValueError, match="repo ID"):
        hf_calib.parse_hf_dataset_spec("hf:a/b/c@")


def test_hf_repo_resolution_with_revision_offline_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sha_40 = "deadbeef" * 5
    cal_file = tmp_path / "hub_cache" / "snapshots" / sha_40 / "calibration.jsonl"
    cal_file.parent.mkdir(parents=True)
    records = [
        {
            "id": "row-base-0",
            "root_key": "root-0",
            "domain": "code",
            "sub_domain": "code_edit",
            "language": "en",
            "license": "Apache-2.0",
            "source": "example/source-a",
            "stream": "base",
            "ordinal": 0,
            "window": {"start": 0, "tokens": 24},
            "text": "def solve(x): return x * x + 1234567890",
        },
        {
            "id": "row-res-1",
            "root_key": "root-1",
            "domain": "chat",
            "sub_domain": "chat_general",
            "language": "en",
            "license": "MIT",
            "source": "example/source-b",
            "stream": "reserve",
            "ordinal": 1,
            "window": {"start": 0, "tokens": 20},
            "text": "another clean calibration passage for reserve",
        },
    ]
    cal_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    calls: list[tuple[str, Any]] = []

    def fake_list(repo_id: str, *, revision: str | None = None):
        calls.append(("list", (repo_id, revision)))
        return ["README.md", "calibration.jsonl", "licenses/NOTICE.md"], sha_40

    def fake_download(repo_id: str, filename: str, *, revision: str | None = None, local_files_only: bool = False, cache_dir=None):
        calls.append(("download", (repo_id, filename, revision, local_files_only)))
        assert filename == "calibration.jsonl"
        return cal_file

    monkeypatch.setattr(hf_calib, "list_hf_dataset_files", fake_list)
    monkeypatch.setattr(hf_calib, "download_hf_calibration_file", fake_download)

    tok = _AddedVocabChatTok()
    out_dir = tmp_path / "ingested_hf"
    res = ingest.ingest_calibration_text(
        ["example-org/fitq-panel-v1@v1.0.0"],
        tmp_path,
        out_dir,
        rows=1,
        seq_len=32,
        raw_burn_in=4,
        tokenizer=tok,
    )
    assert calls[0] == ("list", ("example-org/fitq-panel-v1", "v1.0.0"))
    # Online download passes spec.revision so huggingface_hub populates refs/v1.0.0 for offline fallback.
    assert calls[1] == ("download", ("example-org/fitq-panel-v1", "calibration.jsonl", "v1.0.0", False))

    man = res["manifest"]
    assert man["stream_mode"] == "explicit"
    assert man["streams"] == {"base": 1, "long": 0, "reserve": 1}
    assert man["base_rows"] == 1
    assert man["extra_coverage_rows"] == 1
    assert man["row_ids"] == ["row-base-0", "row-res-1"]
    assert man["row_ordinals"] == [0, 1]
    assert man["row_root_keys"] == ["root-0", "root-1"]
    assert man["row_licenses"] == ["Apache-2.0", "MIT"]
    assert man["row_sources"] == ["example/source-a", "example/source-b"]
    assert man["sources"][0]["kind"] == "hf_calib_jsonl"
    assert man["sources"][0]["repo_id"] == "example-org/fitq-panel-v1"
    assert man["sources"][0]["revision"] == sha_40
    assert man["sources"][0]["filename"] == "calibration.jsonl"

    # Re-running offline (list_hf_dataset_files raises ConnectionError) resolves the exact same
    # snapshot SHA from local_path.parent.name and resumes the online cache hit cleanly!
    def offline_list(repo_id: str, *, revision: str | None = None):
        raise ConnectionError("network unreachable")

    monkeypatch.setattr(hf_calib, "list_hf_dataset_files", offline_list)
    res2 = ingest.ingest_calibration_text(
        ["example-org/fitq-panel-v1@v1.0.0"],
        tmp_path,
        out_dir,
        rows=1,
        seq_len=32,
        raw_burn_in=4,
        tokenizer=tok,
    )
    assert res2["resumed"] is True
    assert res2["manifest"]["ingest_signature"] == man["ingest_signature"]


def test_hf_repo_offline_cache_fallback_unpinned_tag_and_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Offline cache fallback resolves unpinned, tag-pinned, and SHA-pinned repos with real HF cache layout."""
    hf_cache = tmp_path / "hf_hub_cache"
    repo_root = hf_cache / "datasets--example-org--panel-offline"
    sha_main = "1" * 40
    sha_tag = "2" * 40
    sha_pin = "3" * 40
    (repo_root / "refs").mkdir(parents=True)
    (repo_root / "refs" / "main").write_text(sha_main, encoding="utf-8")
    (repo_root / "refs" / "v1.0.0").write_text(sha_tag, encoding="utf-8")
    for sha, tag_lbl in ((sha_main, "main"), (sha_tag, "v1.0.0"), (sha_pin, "pinned")):
        sdir = repo_root / "snapshots" / sha
        sdir.mkdir(parents=True)
        (sdir / "calibration.jsonl").write_text(
            json.dumps({"id": f"row-{tag_lbl}", "stream": "base", "ordinal": 0, "text": f"offline {tag_lbl} text body"}) + "\n",
            encoding="utf-8",
        )

    def offline_list(repo_id: str, *, revision: str | None = None):
        raise ConnectionError("offline")

    monkeypatch.setattr(hf_calib, "list_hf_dataset_files", offline_list)

    # 1. Unpinned (via refs/main)
    spec_main = hf_calib.parse_hf_dataset_spec("example-org/panel-offline")
    assert spec_main is not None
    p_main, m_main = hf_calib.resolve_hf_calibration_repo(spec_main, cache_dir=hf_cache)
    assert p_main.is_file() and p_main.parent.name == sha_main
    assert m_main == {"repo_id": "example-org/panel-offline", "revision": sha_main, "filename": "calibration.jsonl"}

    # 2. Tag-pinned (via refs/v1.0.0)
    spec_tag = hf_calib.parse_hf_dataset_spec("example-org/panel-offline@v1.0.0")
    assert spec_tag is not None
    p_tag, m_tag = hf_calib.resolve_hf_calibration_repo(spec_tag, cache_dir=hf_cache)
    assert p_tag.is_file() and p_tag.parent.name == sha_tag
    assert m_tag == {"repo_id": "example-org/panel-offline", "revision": sha_tag, "filename": "calibration.jsonl"}

    # 3. SHA-pinned (direct snapshots/<sha>)
    spec_sha = hf_calib.parse_hf_dataset_spec(f"example-org/panel-offline@{sha_pin}")
    assert spec_sha is not None
    p_sha, m_sha = hf_calib.resolve_hf_calibration_repo(spec_sha, cache_dir=hf_cache)
    assert p_sha.is_file() and p_sha.parent.name == sha_pin
    assert m_sha == {"repo_id": "example-org/panel-offline", "revision": sha_pin, "filename": "calibration.jsonl"}

    # 4. Unpinned fallback when refs/main is absent (snapshot-only cache)
    (repo_root / "refs" / "main").unlink()
    p_fb, m_fb = hf_calib.resolve_hf_calibration_repo(spec_main, cache_dir=hf_cache)
    assert p_fb.is_file()
    assert m_fb["repo_id"] == "example-org/panel-offline"
    assert len(m_fb["revision"]) == 40

    # 5. Uncached explicit tag must NOT silently pick an unrelated snapshot
    spec_missing = hf_calib.parse_hf_dataset_spec("example-org/panel-offline@v9.9.9")
    assert spec_missing is not None
    assert hf_calib.resolve_hf_calibration_repo(spec_missing, cache_dir=hf_cache) is None


def test_local_dir_with_calibration_jsonl_ignores_auxiliary_license_txt(tmp_path: Path):
    # Mimics a local clone of a calibration dataset repo containing licenses/*.txt alongside calibration.jsonl
    ds_dir = tmp_path / "panel_clone"
    (ds_dir / "licenses").mkdir(parents=True)
    (ds_dir / "licenses" / "Apache-2.0.txt").write_text("Apache License Version 2.0 " * 50, encoding="utf-8")
    (ds_dir / "README.md").write_text("# Dataset Card\n", encoding="utf-8")

    rec = {
        "id": "only-real-row",
        "root_key": "rk-real",
        "domain": "stem",
        "sub_domain": "stem_math",
        "language": "en",
        "license": "Apache-2.0",
        "source": "example/math",
        "stream": "base",
        "ordinal": 0,
        "text": "Let f(x) = x^2 + 2x + 1 for every real number x.",
    }
    (ds_dir / "calibration.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    tok = _AddedVocabChatTok()
    res = ingest.ingest_calibration_text(
        [str(ds_dir)], tmp_path, tmp_path / "out_local_dir", rows=1, seq_len=64, raw_burn_in=4, tokenizer=tok,
    )
    man = res["manifest"]
    assert man["rows"] == 1
    assert man["base_rows"] == 1
    assert man["row_ids"] == ["only-real-row"]
    assert man["row_categories"] == ["stem"]
    assert len(man["sources"]) == 1
    assert man["sources"][0]["name"] == "calibration.jsonl"

    # Also verify calibration.jsonl.gz in a local directory
    ds_gz_dir = tmp_path / "panel_gz"
    (ds_gz_dir / "licenses").mkdir(parents=True)
    (ds_gz_dir / "licenses" / "NOTICE.txt").write_text("Notice text " * 20, encoding="utf-8")
    with gzip.open(ds_gz_dir / "calibration.jsonl.gz", "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(rec) + "\n")
    res_gz = ingest.ingest_calibration_text(
        [str(ds_gz_dir)], tmp_path, tmp_path / "out_gz_dir", rows=1, seq_len=64, raw_burn_in=4, tokenizer=tok,
    )
    assert res_gz["manifest"]["row_ids"] == ["only-real-row"]
    assert res_gz["manifest"]["sources"][0]["name"] == "calibration.jsonl.gz"


def test_streamed_windows_ordinal_multiwindow_burnin_toolcalls_and_reasoning(tmp_path: Path):
    tok = _AddedVocabChatTok()
    shared_raw_text = "".join(chr(ord("A") + (i % 26)) for i in range(160))

    # Chat with plain reasoning_content (no literal <think> tags in raw JSON)
    reasoning_msgs = [
        {"role": "user", "content": "Compute 12 * 13 carefully."},
        {
            "role": "assistant",
            "reasoning_content": "Ten times thirteen is 130 and two times thirteen is 26 so sum is 156.",
            "content": "The product is 156.",
        },
    ]

    # Chat ending in a terminal assistant tool call (empty content, non-empty tool_calls)
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "lookup_metric",
                "description": "Fetch a metric",
                "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
            },
        }
    ]
    terminal_tool_msgs = [
        {"role": "user", "content": "Check latency metric."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_01",
                    "type": "function",
                    "function": {"name": "lookup_metric", "arguments": '{"key": "p99_ms", "unit": "ms"}'},
                }
            ],
        },
    ]

    # Long multi-turn session with reasoning where cut-start lands mid-assistant turn to prove burn-in suppression
    long_session_msgs = [
        {"role": "user", "content": "Patch parser bug."},
        {
            "role": "assistant",
            "reasoning_content": "Inspecting tokenizer state transitions across blocks." + " trace" * 8,
            "content": "Found off-by-one boundary condition in block header decoding." + " detail" * 10,
        },
    ]

    # Intentionally write records OUT OF ordinal order in the JSONL file to verify deterministic ordinal sorting
    records = [
        {
            "id": "res-win-1",
            "source_id": "shared-raw-doc",
            "root_key": "root:shared-raw",
            "domain": "raw_anchor",
            "sub_domain": "book",
            "language": "en",
            "license": "CC-BY-4.0",
            "source": "example/raw",
            "stream": "reserve",
            "ordinal": 4,
            "window": {"start": 40, "tokens": 40},
            "text": shared_raw_text,
        },
        {
            "id": "base-tool-terminal",
            "source_id": "tool-doc-1",
            "root_key": "root:tool-1",
            "domain": "agentic",
            "sub_domain": "tools_single",
            "language": "en",
            "license": "Apache-2.0",
            "source": "example/tools",
            "stream": "base",
            "ordinal": 2,
            "tools": tools_spec,
            "messages": terminal_tool_msgs,
        },
        {
            "id": "long-cut-session",
            "source_id": "long-sess-1",
            "root_key": "root:long-1",
            "domain": "agentic",
            "sub_domain": "long_agentic_swe",
            "language": "en",
            "license": "CC-BY-4.0",
            "source": "example/sessions",
            "stream": "long",
            "ordinal": 3,
            "reasoning_effort": "max",
            "preserve_thinking": True,
            "window": {"start": 40, "tokens": 96},
            "messages": long_session_msgs,
        },
        {
            "id": "base-reasoning",
            "source_id": "reason-doc-1",
            "root_key": "root:reason-1",
            "domain": "code",
            "sub_domain": "code_repair",
            "language": "en",
            "license": "MIT",
            "source": "example/code",
            "stream": "base",
            "ordinal": 1,
            "reasoning_effort": "max",
            "preserve_thinking": True,
            "messages": reasoning_msgs,
        },
        {
            "id": "base-raw-win-0",
            "source_id": "shared-raw-doc",
            "root_key": "root:shared-raw",
            "domain": "raw_anchor",
            "sub_domain": "book",
            "language": "en",
            "license": "CC-BY-4.0",
            "source": "example/raw",
            "stream": "base",
            "ordinal": 0,
            "window": {"start": 0, "tokens": 40},
            "text": shared_raw_text,
        },
    ]

    cal_p = tmp_path / "streamed.jsonl"
    cal_p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_streamed"
    res = ingest.ingest_calibration_text(
        [str(cal_p)],
        tmp_path,
        out_dir,
        rows=1,  # Deliberately smaller than stream size; streamed mode preserves all stream rows verbatim
        seq_len=256,
        long_seq_len=128,
        raw_burn_in=8,
        tokenizer=tok,
    )
    man = res["manifest"]
    ids = torch.load(out_dir / "tokens.pt", weights_only=True)
    km = torch.load(out_dir / "kl_mask.pt", weights_only=True)
    vm = torch.load(out_dir / "valid_mask.pt", weights_only=True)
    long_ids = torch.load(out_dir / "tokens_long.pt", weights_only=True)
    long_vm = torch.load(out_dir / "valid_mask_long.pt", weights_only=True)
    long_km = torch.load(out_dir / "kl_mask_long.pt", weights_only=True)

    # 1. Exact stream partitioning and deterministic ordinal order (base: 0,1,2; reserve: 4; long: 3)
    assert man["stream_mode"] == "explicit"
    assert man["streams"] == {"base": 3, "long": 1, "reserve": 1}
    assert man["base_rows"] == 3
    assert man["extra_coverage_rows"] == 1
    assert man["row_ids"] == ["base-raw-win-0", "base-reasoning", "base-tool-terminal", "res-win-1"]
    assert man["row_ordinals"] == [0, 1, 2, 4]
    assert man["row_streams"] == ["base", "base", "base", "reserve"]
    assert man["long_row_ids"] == ["long-cut-session"]
    assert man["long_row_ordinals"] == [3]

    # 2. Multiple windows from same source document preserve distinct slices and shared root_key
    full_raw_ids = tok.encode(shared_raw_text, add_special_tokens=False)
    assert ids[0, :40].tolist() == full_raw_ids[0:40]
    assert ids[3, :40].tolist() == full_raw_ids[40:80]
    assert man["row_root_keys"][0] == "root:shared-raw"
    assert man["row_root_keys"][3] == "root:shared-raw"
    assert man["row_doc_ids"][0] == man["row_doc_ids"][3] == "root:shared-raw"
    assert man["distinct_sessions"] == 3  # 4 rows across 3 unique root_keys!

    # 3. Cut-start burn-in on both reserve window (start=40) and long window (start=30)
    assert man["row_windows"][0] == {"start": 0, "tokens": 40, "cut_burn_in": 0}
    assert man["row_windows"][3] == {"start": 40, "tokens": 40, "cut_burn_in": 8}
    assert not bool(km[3, :8].any()), "cut-start reserve window must suppress first 8 positions"
    assert bool(km[3, 8:40].all()), "positions after cut-start burn-in must stay scored"
    assert bool(vm[3, :40].all()) and not bool(vm[3, 40:].any())

    assert man["long_row_windows"][0] == {"start": 40, "tokens": 96, "cut_burn_in": 8}
    assert long_ids.shape == (1, 96)
    assert bool(long_vm[0, :96].all())
    assert not bool(long_km[0, :8].any()), "cut-start long session must suppress first 8 assistant positions"
    assert bool(long_km[0, 8:96].all()), "all post-burn-in assistant tokens in mid-turn long slice must stay scored"

    # 4. Plain reasoning_content preserved via chat template & scored
    rl_reason = man["row_lengths"][1]
    row_reason_ids = ids[1, :rl_reason].tolist()
    assert 204 in row_reason_ids and 205 in row_reason_ids  # <think> ... </think> added tokens
    assert bool(km[1, :rl_reason].any()) and not bool(km[1, rl_reason:].any())

    # 5. Terminal assistant tool call is rendered and scored (non-zero assistant mask tokens)
    rl_tool = man["row_lengths"][2]
    row_tool_ids = ids[2, :rl_tool].tolist()
    assert 206 in row_tool_ids and 207 in row_tool_ids  # <tool_call> ... </tool_call>
    tc_pos = row_tool_ids.index(206)
    assert bool(km[2, tc_pos:rl_tool].any()), "terminal assistant tool_call turn must be scored in kl_mask"
    assert not bool(km[2, rl_tool:].any())

    # 6. EOS == PAD handling: interior EOS (ID=200) inside active span stays valid_mask=True while trailing PAD=200 is False
    assert man["eos_equals_pad"] is True
    assert man["effective_vocab_size"] == 210
    assert 200 in ids[1, :rl_reason].tolist()
    assert bool(vm[1, :rl_reason].all())
    assert not bool(vm[1, rl_reason:].any())
    assert all(x == 200 for x in ids[1, rl_reason:].tolist())


def test_effective_vocab_and_explicit_mask_validation():
    tok = _AddedVocabChatTok()
    assert hf_calib.effective_vocab_size(tok) == 210

    # Valid sequence using added token 209 and interior EOS == PAD (200)
    ids = torch.tensor([[15, 200, 209, 200, 200]], dtype=torch.int64)
    vm = torch.tensor([[True, True, True, False, False]], dtype=torch.bool)
    km = torch.tensor([[False, True, True, False, False]], dtype=torch.bool)
    hf_calib.validate_token_ids_and_masks(ids, vm, km, row_lengths=[3], effective_vocab=210, pad_id=200)

    # Token ID >= effective_vocab is rejected loudly
    bad_ids = torch.tensor([[15, 210, 200, 200, 200]], dtype=torch.int64)
    with pytest.raises(ValueError, match="effective vocabulary"):
        hf_calib.validate_token_ids_and_masks(bad_ids, vm, km, row_lengths=[3], effective_vocab=210, pad_id=200)

    # kl_mask outside valid_mask is rejected loudly
    bad_km = torch.tensor([[False, True, True, True, False]], dtype=torch.bool)
    with pytest.raises(ValueError, match="outside valid_mask"):
        hf_calib.validate_token_ids_and_masks(ids, vm, bad_km, row_lengths=[3], effective_vocab=210, pad_id=200)


def test_streamed_validation_errors_and_legacy_unstreamed_unchanged(tmp_path: Path):
    tok = _AddedVocabChatTok()

    # Mixed streamed + un-streamed fails closed
    mixed_p = tmp_path / "mixed_stream.jsonl"
    mixed_p.write_text(
        json.dumps({"id": "a", "stream": "base", "ordinal": 0, "text": "hello world from base stream"}) + "\n"
        + json.dumps({"id": "b", "text": "unstreamed record"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ingest.IngestError, match="mixed streamed and un-streamed"):
        ingest.ingest_calibration_text([str(mixed_p)], tmp_path, tmp_path / "out_mix", rows=2, seq_len=32, tokenizer=tok)

    # Duplicate ordinal fails closed
    dup_p = tmp_path / "dup_ord.jsonl"
    dup_p.write_text(
        json.dumps({"id": "a", "stream": "base", "ordinal": 0, "text": "first base record text here"}) + "\n"
        + json.dumps({"id": "b", "stream": "base", "ordinal": 0, "text": "second base record text here"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ingest.IngestError, match="duplicate ordinal"):
        ingest.ingest_calibration_text([str(dup_p)], tmp_path, tmp_path / "out_dup", rows=2, seq_len=32, tokenizer=tok)

    # Invalid stream name fails closed
    bad_s = tmp_path / "bad_stream.jsonl"
    bad_s.write_text(
        json.dumps({"id": "a", "stream": "unknown_split", "ordinal": 0, "text": "bad stream text"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ingest.IngestError, match="invalid calibration stream"):
        ingest.ingest_calibration_text([str(bad_s)], tmp_path, tmp_path / "out_bads", rows=1, seq_len=32, tokenizer=tok)

    # Legacy un-streamed JSONL keeps identical legacy behavior (no stream_mode, standard packing)
    legacy_p = tmp_path / "legacy.jsonl"
    legacy_recs = [
        {"text": f"legacy document number {i} " * 5, "category": "code" if i % 2 == 0 else "chat"}
        for i in range(6)
    ]
    legacy_p.write_text("\n".join(json.dumps(r) for r in legacy_recs) + "\n", encoding="utf-8")
    out_leg = tmp_path / "out_legacy"
    res_leg = ingest.ingest_calibration_text(
        [str(legacy_p)],
        tmp_path,
        out_leg,
        rows=4,
        seq_len=32,
        target_tokens=0,
        seed=7,
        tokenizer=tok,
    )
    assert "stream_mode" not in res_leg["manifest"]
    assert res_leg["manifest"]["rows"] == 4
    assert res_leg["manifest"]["base_rows"] == 4
    assert set(res_leg["manifest"]["categories"]) == {"code", "chat"}


def test_terminal_tool_call_non_xml_tag_family_and_hf_dry_run_no_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Verify non-<tool_call> tag family (e.g. [TOOL_CALLS]) when generation prompt diverges from tool turn
    class _BracketToolTok:
        vocab_size = 256
        eos_token_id = 2

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False, tools=None):
            parts = []
            for m in msgs:
                if m["role"] == "user":
                    parts.append(f"[INST]{m['content']}[/INST]")
                elif m["role"] == "assistant":
                    tc = m.get("tool_calls")
                    if tc:
                        parts.append(f"[TOOL_CALLS]{json.dumps(tc)}</s>")
                    else:
                        parts.append(f"{m.get('content', '')}</s>")
            if add_generation_prompt:
                # Deliberately differs from [TOOL_CALLS] prefix to exercise tag-family scanning
                parts.append("<think>\n")
            return "".join(parts)

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 200) for c in s]

    btok = _BracketToolTok()
    rec = {
        "id": "term-bracket-tc",
        "domain": "agentic",
        "stream": "base",
        "ordinal": 0,
        "messages": [
            {"role": "user", "content": "Run status check"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "status", "arguments": "{}"}}],
            },
        ],
    }
    p = tmp_path / "bracket_tc.jsonl"
    p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    out = tmp_path / "out_btc"
    res = ingest.ingest_calibration_text([str(p)], tmp_path, out, rows=1, seq_len=256, tokenizer=btok)
    km = torch.load(out / "kl_mask.pt", weights_only=True)
    rl = res["manifest"]["row_lengths"][0]
    assert int(km[0, :rl].sum().item()) > 10, "terminal [TOOL_CALLS] assistant turn must be scored"

    # Verify _fingerprint_sources(resolve_hf=False) never touches HF Hub (used by quantize --dry-run)
    def _boom(*args, **kwargs):
        raise AssertionError("network/hub call must not happen when resolve_hf=False")

    monkeypatch.setattr(hf_calib, "list_hf_dataset_files", _boom)
    monkeypatch.setattr(hf_calib, "download_hf_calibration_file", _boom)
    parsed = ingest.parse_text_specs(["example-org/fitq-panel-v1@rev42"])
    src_meta, plan_items = ingest._fingerprint_sources(parsed, resolve_hf=False)
    assert src_meta == [{"kind": "hf_dataset", "name": "example-org/fitq-panel-v1@rev42", "category": "general", "revision": "rev42"}]
    assert plan_items == [("hf_dataset", "general", "example-org/fitq-panel-v1@rev42", False)]

    # Verify fallback to hf_dataset when HF repo does not contain calibration.jsonl[.gz]
    monkeypatch.setattr(hf_calib, "list_hf_dataset_files", lambda repo_id, revision=None: (["README.md", "train.parquet"], "abc"))
    src_meta2, plan_items2 = ingest._fingerprint_sources(parsed, resolve_hf=True)
    assert src_meta2[0]["kind"] == "hf_dataset"
    assert plan_items2[0][0] == "hf_dataset"


def test_per_stream_zero_based_ordinals_and_streamed_guards(tmp_path: Path):
    """Per-stream 0-based ordinals (base: 0..B-1, long: 0..L-1, reserve: 0..R-1) succeed while intra-stream dups fail."""
    tok = _AddedVocabChatTok()
    records = [
        {"id": "res-1", "stream": "reserve", "ordinal": 1, "text": "reserve record one with content"},
        {"id": "base-1", "stream": "base", "ordinal": 1, "text": "base record one with content"},
        {"id": "long-1", "stream": "long", "ordinal": 1, "text": "long context record one with extra words"},
        {"id": "res-0", "stream": "reserve", "ordinal": 0, "text": "reserve record zero with content"},
        {"id": "long-0", "stream": "long", "ordinal": 0, "text": "long context record zero with extra words"},
        {"id": "base-0", "stream": "base", "ordinal": 0, "text": "base record zero with content"},
    ]
    p = tmp_path / "per_stream_ord.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    res = ingest.ingest_calibration_text(
        [str(p)], tmp_path, tmp_path / "out_per_stream", rows=1, seq_len=64, long_seq_len=64, tokenizer=tok,
    )
    man = res["manifest"]
    assert man["streams"] == {"base": 2, "long": 2, "reserve": 2}
    assert man["row_ids"] == ["base-0", "base-1", "res-0", "res-1"]
    assert man["row_ordinals"] == [0, 1, 0, 1]
    assert man["long_row_ids"] == ["long-0", "long-1"]
    assert man["long_row_ordinals"] == [0, 1]

    # Duplicate ordinal within the SAME stream ('long') still fails closed
    dup_long = tmp_path / "dup_long_ord.jsonl"
    dup_long.write_text(
        json.dumps({"id": "b0", "stream": "base", "ordinal": 0, "text": "base row zero text"}) + "\n"
        + json.dumps({"id": "l0a", "stream": "long", "ordinal": 0, "text": "long row zero a"}) + "\n"
        + json.dumps({"id": "l0b", "stream": "long", "ordinal": 0, "text": "long row zero b"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ingest.IngestError, match="duplicate ordinal 0 in stream 'long'"):
        ingest.ingest_calibration_text([str(dup_long)], tmp_path, tmp_path / "out_dupl", rows=1, seq_len=64, tokenizer=tok)

    # long_seq_len < 16 fails closed when streamed input has 'long' rows
    with pytest.raises(ingest.IngestError, match="long_seq_len"):
        ingest.ingest_calibration_text(
            [str(p)], tmp_path, tmp_path / "out_bad_lseq", rows=1, seq_len=64, long_seq_len=8, tokenizer=tok,
        )

    # extra_hin_specs + extra_hin_rows > 0 fails closed instead of silently dropping
    extra_p = tmp_path / "extra_hin.jsonl"
    extra_p.write_text(json.dumps({"text": "extra hin prose record"}) + "\n", encoding="utf-8")
    with pytest.raises(ingest.IngestError, match="extra_hin_specs"):
        ingest.ingest_calibration_text(
            [str(p)],
            tmp_path,
            tmp_path / "out_extra_hin",
            rows=1,
            seq_len=64,
            extra_hin_specs=[str(extra_p)],
            extra_hin_rows=1,
            tokenizer=tok,
        )


def test_hf_datasets_streaming_opens_once_and_quantize_build_plan_dry_run_no_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Streaming datasets.load_dataset is called once per ingest (not twice), and quantize.build_plan uses zero network."""
    tok = _AddedVocabChatTok()
    load_calls: list[tuple[Any, Any, dict[str, Any]]] = []

    def fake_load_dataset(name, subset=None, **kwargs):
        load_calls.append((name, subset, kwargs))
        return iter([
            {"text": "streaming unstreamed row one with enough tokens for calibration"},
            {"text": "streaming unstreamed row two with enough tokens for calibration"},
        ])

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)
    monkeypatch.setattr(
        hf_calib, "list_hf_dataset_files", lambda repo_id, revision=None: (["README.md", "data.parquet"], "abc"),
    )

    res = ingest.ingest_calibration_text(
        ["example-org/generic-corpus@rev1"],
        tmp_path,
        tmp_path / "out_hf_stream_once",
        rows=2,
        seq_len=32,
        target_tokens=0,
        tokenizer=tok,
    )
    assert res["manifest"]["rows"] == 2
    assert len(load_calls) == 1, f"expected datasets.load_dataset called once, got {len(load_calls)}"
    assert load_calls[0][2].get("revision") == "rev1"

    # End-to-end quantize.build_plan dry-run with --calib example-org/panel@rev makes zero network calls
    def _boom(*args, **kwargs):
        raise AssertionError("network/hub call must not happen during quantize.build_plan")

    monkeypatch.setattr(hf_calib, "list_hf_dataset_files", _boom)
    monkeypatch.setattr(hf_calib, "download_hf_calibration_file", _boom)

    mdir = tmp_path / "tiny_model"
    mdir.mkdir(parents=True)
    D, V = 256, 1024
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": D,
        "intermediate_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": V,
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [V, D], "data_offsets": [0, 0]},
        "model.norm.weight": {"dtype": "BF16", "shape": [D], "data_offsets": [0, 0]},
        "lm_head.weight": {"dtype": "BF16", "shape": [V, D], "data_offsets": [0, 0]},
    }
    for l in range(2):
        pref = f"model.layers.{l}."
        tensors[pref + "self_attn.q_proj.weight"] = {"dtype": "BF16", "shape": [D, D], "data_offsets": [0, 0]}
        tensors[pref + "self_attn.k_proj.weight"] = {"dtype": "BF16", "shape": [D // 2, D], "data_offsets": [0, 0]}
        tensors[pref + "self_attn.v_proj.weight"] = {"dtype": "BF16", "shape": [D // 2, D], "data_offsets": [0, 0]}
        tensors[pref + "self_attn.o_proj.weight"] = {"dtype": "BF16", "shape": [D, D], "data_offsets": [0, 0]}
        tensors[pref + "mlp.gate_proj.weight"] = {"dtype": "BF16", "shape": [512, D], "data_offsets": [0, 0]}
        tensors[pref + "mlp.up_proj.weight"] = {"dtype": "BF16", "shape": [512, D], "data_offsets": [0, 0]}
        tensors[pref + "mlp.down_proj.weight"] = {"dtype": "BF16", "shape": [D, 512], "data_offsets": [0, 0]}
        tensors[pref + "input_layernorm.weight"] = {"dtype": "BF16", "shape": [D], "data_offsets": [0, 0]}
        tensors[pref + "post_attention_layernorm.weight"] = {"dtype": "BF16", "shape": [D], "data_offsets": [0, 0]}
    raw_hdr = json.dumps(tensors).encode("utf-8")
    (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr)

    ns = quantize.parser().parse_args([
        str(mdir),
        str(tmp_path / "out_q"),
        "--bpw", "4.0",
        "--calib", "example-org/panel@rev",
        "--dry-run",
    ])
    plan = quantize.build_plan(ns)
    ingest_stages = [s for s in plan["stages"] if s.get("name") == "ingest"]
    assert len(ingest_stages) == 1
    assert ingest_stages[0]["config"]["specs"] == ["example-org/panel@rev"]
