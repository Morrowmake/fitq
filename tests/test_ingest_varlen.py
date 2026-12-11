# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests & planted-fault controls for single-doc varlen ingest, <think> boundary guards,
sources.load_text/load_valid_mask, and fitq self-calib stub filtering + multi-turn generation."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from fitq import cli
from fitq.convert import sources
from fitq.text import ingest
from fitq.text import kl_mask as km
from fitq.text import self_calib as sc
from tests.test_self_calib import _MockOpenAIServer


class _ThinkChatMLTok:
    """Deterministic tokenizer with ChatML + <think> special tokens and decode() support."""

    eos_token_id = 3
    pad_token_id = 3
    vocab_size = 2048
    IM_START = 1500
    IM_END = 1501
    THINK_OPEN = 1502
    THINK_CLOSE = 1503

    def __init__(self) -> None:
        self.all_special_tokens = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        self.added_tokens_encoder = {
            "<|im_start|>": self.IM_START,
            "<|im_end|>": self.IM_END,
            "<think>": self.THINK_OPEN,
            "</think>": self.THINK_CLOSE,
        }
        self._rev = {v: k for k, v in self.added_tokens_encoder.items()}

    def apply_chat_template(
        self,
        msgs: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
        tools: list[dict[str, Any]] | None = None,
    ) -> str:
        parts: list[str] = []
        if tools:
            names = ",".join(t["function"]["name"] for t in tools)
            parts.append(f"<|im_start|>system\nTools: {names}<|im_end|>\n")
        for m in msgs:
            role = m["role"]
            body = m.get("content", "")
            if role == "assistant":
                rc = m.get("reasoning_content")
                if rc:
                    body = f"<think>\n{rc}\n</think>\n\n{body}"
                elif enable_thinking is False:
                    body = f"<think>\n\n</think>\n\n{body}"
                if m.get("tool_calls"):
                    body = f"{body}<tool_call>{json.dumps(m['tool_calls'], sort_keys=True)}</tool_call>"
            elif role == "tool":
                body = f"<tool_response name={m.get('name', 'tool')}>{body}</tool_response>"
            parts.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        specials = (
            ("<|im_start|>", self.IM_START),
            ("<|im_end|>", self.IM_END),
            ("<think>", self.THINK_OPEN),
            ("</think>", self.THINK_CLOSE),
        )
        while i < len(s):
            hit = False
            for tag, tid in specials:
                if s.startswith(tag, i):
                    out.append(tid)
                    i += len(tag)
                    hit = True
                    break
            if not hit:
                out.append(10 + (ord(s[i]) % 200))
                i += 1
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        chars: list[str] = []
        for tid in ids:
            if tid in self._rev:
                if not skip_special_tokens:
                    chars.append(self._rev[tid])
            elif tid == self.eos_token_id:
                if not skip_special_tokens:
                    chars.append("<eos>")
            elif tid >= 10:
                chars.append(chr(tid - 10))
        return "".join(chars)


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# -------------------------------------------------------------------------------------- 1. single-doc + sources
def test_single_doc_mode_zero_stitch_exact_lengths_masks_and_sources_roundtrip(tmp_path: Path):
    """pack_mode='single-doc' emits 0 stitched rows, exact row_lengths, right-padded pad_id,
    kl_mask[r, row_len:]==False, valid_mask.pt, resumable cache hit, and strict sources.load_text round-trip."""
    tok = _ThinkChatMLTok()
    recs = [
        {
            "category": "agentic",
            "sub_domain": "tools_single",
            "messages": [
                {"role": "user", "content": "Check status of node-A"},
                {"role": "assistant", "content": "Node-A is healthy."},
            ],
        },
        {
            "category": "agentic",
            "sub_domain": "tools_single",
            "messages": [
                {"role": "user", "content": "Check status of node-B"},
                {"role": "assistant", "reasoning_content": "Inspect node-B metrics.", "content": "Node-B is warm."},
            ],
        },
        {
            "category": "code",
            "sub_domain": "code_gen",
            "text": "def f(x):\n    return x * 2\n" * 2,
        },
        {
            "category": "long_context",
            "sub_domain": "long_papers",
            "text": "L" * 240,
        },
    ]
    src_p = tmp_path / "mixed.jsonl"
    src_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    out_dir = tmp_path / "single_doc_out"
    res = ingest.ingest_calibration_text(
        [str(src_p)],
        tmp_path,
        out_dir,
        rows=4,
        seq_len=160,
        target_tokens=0,  # exact 4 rows without scaling up
        pack_mode="single-doc",
        tokenizer=tok,
        seed=0,
    )
    man = res["manifest"]
    assert man["pack_mode"] == "single-doc"
    assert man["rows"] == 4
    assert man["base_rows"] == 4
    assert man["stitched_rows"] == 0
    assert man["base_stitched_rows"] == 0
    assert man["unbroken_rows"] == 4
    assert man["row_is_unbroken"] == [True, True, True, True]
    assert (out_dir / "valid_mask.pt").is_file()
    assert "valid_mask.pt" in man["files"]

    ids = torch.load(out_dir / "tokens.pt", weights_only=True)
    k_mask = torch.load(out_dir / "kl_mask.pt", weights_only=True)
    v_mask = torch.load(out_dir / "valid_mask.pt", weights_only=True)
    r_lens = man["row_lengths"]
    assert ids.shape == k_mask.shape == v_mask.shape == (4, 160)
    assert len(r_lens) == 4
    assert man["active_tokens"] == sum(r_lens)
    assert man["base_active_tokens"] == sum(r_lens)
    assert any(rl < 160 for rl in r_lens), "short docs must preserve natural variable length < seq_len"
    assert any(rl == 160 for rl in r_lens), "long doc must fill exact seq_len"

    pad_id = man["pad_token_id"]
    for r, rl in enumerate(r_lens):
        assert 2 <= rl <= 160
        assert bool(v_mask[r, :rl].all())
        if rl < 160:
            assert not bool(v_mask[r, rl:].any())
            assert not bool(k_mask[r, rl:].any()), f"row {r}: kl_mask must be False on padded suffix"
            assert all(t == pad_id for t in ids[r, rl:].tolist()), f"row {r}: padded suffix must be pad_id"
        # Zero cross-EOS stitching: eos_token_id never appears inside active doc tokens
        assert tok.eos_token_id not in ids[r, :rl].tolist()

    # Cache hit resume preserves single-doc manifest & valid_mask.pt
    res_resume = ingest.ingest_calibration_text(
        [str(src_p)],
        tmp_path,
        out_dir,
        rows=4,
        seq_len=160,
        target_tokens=0,
        pack_mode="single-doc",
        tokenizer=tok,
        seed=0,
    )
    assert res_resume["resumed"] is True
    assert res_resume["manifest"]["row_lengths"] == r_lens

    # sources.load_text + sources.load_valid_mask round-trip
    loaded_ids, trec = sources.load_text(str(out_dir), None, str(tmp_path), None, row_len=160)
    assert torch.equal(loaded_ids, ids)
    assert trec["pack_mode"] == "single-doc"
    assert trec["row_lengths"] == r_lens
    assert trec["active_tokens"] == sum(r_lens)
    assert trec["pad_token_id"] == pad_id
    assert trec["valid_mask_sha256"] == man["files"]["valid_mask.pt"]["mask_sha256"]

    vm_loaded = sources.load_valid_mask(out_dir, loaded_ids, trec)
    assert vm_loaded is not None and torch.equal(vm_loaded, v_mask)
    # Also derives cleanly from text_rec['row_lengths'] when text_dir=None
    vm_derived = sources.load_valid_mask(None, loaded_ids, trec)
    assert vm_derived is not None and torch.equal(vm_derived, v_mask)

    # Planted-fault RED control: corrupted valid_mask.pt MUST refuse with InputError!
    bad_dir = tmp_path / "single_doc_corrupt"
    bad_dir.mkdir()
    for fname in ("tokens.pt", "kl_mask.pt", "manifest.json"):
        (bad_dir / fname).write_bytes((out_dir / fname).read_bytes())
    corrupt_vm = v_mask.clone()
    corrupt_vm[0, -1] = not corrupt_vm[0, -1]
    torch.save(corrupt_vm, bad_dir / "valid_mask.pt")
    with pytest.raises(sources.InputError, match="valid_mask.pt"):
        sources.load_text(str(bad_dir), None, str(tmp_path), None)

    # Planted-fault RED control: invalid row_lengths entry (> seq_len) MUST refuse!
    bad_rl_dir = tmp_path / "single_doc_bad_rl"
    bad_rl_dir.mkdir()
    for fname in ("tokens.pt", "kl_mask.pt", "valid_mask.pt"):
        (bad_rl_dir / fname).write_bytes((out_dir / fname).read_bytes())
    bad_man = dict(man)
    bad_man["row_lengths"] = [999, *r_lens[1:]]
    (bad_rl_dir / "manifest.json").write_text(json.dumps(bad_man), encoding="utf-8")
    with pytest.raises(sources.InputError, match="row_lengths"):
        sources.load_text(str(bad_rl_dir), None, str(tmp_path), None)


# -------------------------------------------------------------------------------------- 2. Active-token parity & CLI
def test_single_doc_active_token_budget_parity_domain_balance_and_max_rows_cap(tmp_path: Path):
    """single-doc auto-scaling matches target active tokens (rows*seq_len), preserves domain token-share
    proportions across short vs long domains, respects max_rows cap, and works via CLI."""
    tok = _ThinkChatMLTok()
    # 30 short agentic docs (~32 tok each) + 12 long_context docs (128+ tok each)
    recs = [
        {"category": "agentic", "text": f"A{i:02d}_" + ("a" * 28)}
        for i in range(30)
    ] + [
        {"category": "long_context", "text": f"L{i:02d}_" + ("l" * 160)}
        for i in range(12)
    ]
    src_p = tmp_path / "parity.jsonl"
    src_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    # Request rows=8, seq_len=128 -> target active base tokens = 1024, weights 50/50!
    # Expect ~512 tokens from agentic (~16 short rows of 32 tok) + ~512 tokens from long_context (4 rows of 128 tok)!
    res = ingest.ingest_calibration_text(
        [str(src_p)],
        tmp_path,
        tmp_path / "parity_out",
        rows=8,
        seq_len=128,
        domain_weights="agentic=0.5,long_context=0.5",
        pack_mode="single-doc",
        tokenizer=tok,
        seed=0,
    )
    man = res["manifest"]
    assert man["stitched_rows"] == 0
    assert man["base_active_tokens"] >= 1024
    dom_toks = man["active_tokens_by_domain"]
    assert dom_toks["agentic"] == 512
    assert dom_toks["long_context"] == 512
    assert man["categories"]["agentic"] == 16
    assert man["categories"]["long_context"] == 4
    assert man["mean_row_len_by_domain"]["agentic"] == pytest.approx(32.0)
    assert man["mean_row_len_by_domain"]["long_context"] == pytest.approx(128.0)

    # Explicit max_rows cap bounds total base rows cleanly
    res_cap = ingest.ingest_calibration_text(
        [str(src_p)],
        tmp_path,
        tmp_path / "parity_capped",
        rows=8,
        seq_len=128,
        domain_weights="agentic=0.5,long_context=0.5",
        pack_mode="single-doc",
        max_rows=10,
        tokenizer=tok,
        seed=0,
    )
    assert res_cap["manifest"]["rows"] == 10
    assert res_cap["manifest"]["stitched_rows"] == 0

    # CLI --pack-mode single-doc + --json-config round-trip (with monkeypatched tokenizer loader)
    orig_load = ingest._load_tokenizer
    ingest._load_tokenizer = lambda *a, **kw: tok  # type: ignore[assignment]
    try:
        cli_out = tmp_path / "cli_single_doc"
        rc = ingest.main([
            "--specs", str(src_p),
            "--model", str(tmp_path),
            "--out", str(cli_out),
            "--rows", "8",
            "--seq-len", "128",
            "--domain-weights", "agentic=0.5,long_context=0.5",
            "--pack-mode", "single-doc",
        ])
        assert rc == 0
        cli_man = json.loads((cli_out / "manifest.json").read_text(encoding="utf-8"))
        assert cli_man["pack_mode"] == "single-doc"
        assert cli_man["stitched_rows"] == 0
        assert cli_man["base_active_tokens"] >= 1024
    finally:
        ingest._load_tokenizer = orig_load  # type: ignore[assignment]


# -------------------------------------------------------------------------------------- 3. Packed <think> guard
def test_packed_mode_think_boundary_guard_and_planted_fault_control(tmp_path: Path, monkeypatch):
    """Packed-mode guarded stream packing produces 0 mid-<think> boundary slices on short reasoning docs,
    while disabling the guard (planted fault) reproduces mid-<think> slicing RED."""
    tok = _ThinkChatMLTok()
    seq_len = 512
    # Each short chat doc is ~200 tokens: ~40 prompt + <think> + 110 think + </think> + 45 answer.
    # Two docs = ~402 tokens, leaving ~110 tokens in Row 0; naively slicing Doc 3 at 110 cuts mid-<think>!
    recs = [
        {
            "category": "stem",
            "sub_domain": "stem_math",
            "messages": [
                {"role": "user", "content": f"Solve problem {i:02d}: " + ("Q" * 20)},
                {"role": "assistant", "reasoning_content": "R" * 110, "content": "A" * 45},
            ],
        }
        for i in range(8)
    ]
    src_p = tmp_path / "short_think.jsonl"
    src_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    # Fixed pack mode: 0 rows truncate mid-<think>!
    out_ok = tmp_path / "pack_guarded"
    res_ok = ingest.ingest_calibration_text(
        [str(src_p)], tmp_path, out_ok, rows=2, seq_len=seq_len, pack_mode="pack", tokenizer=tok, seed=0
    )
    assert res_ok["manifest"]["rows"] == 2
    ids_ok = torch.load(out_ok / "tokens.pt", weights_only=True)
    km_ok = torch.load(out_ok / "kl_mask.pt", weights_only=True)
    cut_ok = sum(1 for r in range(ids_ok.shape[0]) if km.window_truncates_inside_think(ids_ok[r], km_ok[r], tok))
    assert cut_ok == 0, f"guarded pack mode leaked {cut_ok} mid-<think> truncated row(s)"

    # Planted-fault RED control: disabling ingest.window_truncates_inside_think reproduces mid-<think> cut!
    monkeypatch.setattr(ingest, "window_truncates_inside_think", lambda *a, **kw: False)
    out_bad = tmp_path / "pack_fault"
    ingest.ingest_calibration_text(
        [str(src_p)], tmp_path, out_bad, rows=2, seq_len=seq_len, pack_mode="pack", tokenizer=tok, seed=0
    )
    monkeypatch.undo()
    ids_bad = torch.load(out_bad / "tokens.pt", weights_only=True)
    km_bad = torch.load(out_bad / "kl_mask.pt", weights_only=True)
    cut_bad = sum(1 for r in range(ids_bad.shape[0]) if km.window_truncates_inside_think(ids_bad[r], km_bad[r], tok))
    assert cut_bad >= 1, "planted fault control MUST produce at least 1 mid-<think> sliced row!"


# -------------------------------------------------------------------------------------- 4. kl_mask guards & shift
def test_kl_mask_empty_think_natural_eos_and_window_shift_past_think():
    """window_truncates_inside_think ignores empty <think></think> and natural-EOS short replies while
    catching genuine cutoffs; select_chat_window_start shifts cleanly past </think> when prompt fits."""
    tok = _ThinkChatMLTok()
    seq_len = 512

    # 4a. Qwen4 off-mode empty <think>\n\n</think>\n\n + short 12-token natural-EOS reply -> NOT truncated!
    nl = tok.encode("\n")[0]
    w_empty_think = (
        [20] * 60
        + [tok.THINK_OPEN, nl, nl, tok.THINK_CLOSE, nl, nl]
        + [40] * 12
        + [tok.IM_END]
        + [tok.pad_token_id] * (seq_len - 79)
    )
    m_empty_think = [False] * 66 + [True] * 13 + [False] * (seq_len - 79)
    assert km.window_truncates_inside_think(w_empty_think, m_empty_think, tok) is False

    # 4b. Non-empty <think>plan</think> + short 14-token natural-EOS agentic reply -> NOT truncated!
    w_nat_short = (
        [20] * 60
        + [tok.THINK_OPEN] + [30] * 80 + [tok.THINK_CLOSE]
        + [40] * 14
        + [tok.IM_END]
        + [tok.pad_token_id] * (seq_len - 157)
    )
    m_nat_short = [False] * 60 + [True] * 97 + [False] * (seq_len - 157)
    assert km.window_truncates_inside_think(w_nat_short, m_nat_short, tok) is False

    # 4c. Non-empty <think>plan</think> + only 8 masked tokens cut off mid-reply (no EOS, mask stays True) -> TRUNCATED!
    w_cut_short = [20] * 60 + [tok.THINK_OPEN] + [30] * (seq_len - 70) + [tok.THINK_CLOSE] + [40] * 8
    m_cut_short = [False] * 60 + [True] * (seq_len - 60)
    assert km.window_truncates_inside_think(w_cut_short, m_cut_short, tok) is True

    # 4d. select_chat_window_start shifts cleanly past </think> on long-prompt + moderate-think doc!
    # Prompt=350, <think>=200 (closes at 552), Answer=150 (total=702, seq_len=512).
    # At start=0, window [0:512] has 162 masked tokens (all inside <think>!) and truncates mid-<think>!
    doc_ids = [20] * 350 + [tok.THINK_OPEN] + [30] * 200 + [tok.THINK_CLOSE] + [40] * 150
    doc_mask = [False] * 350 + [True] * (len(doc_ids) - 350)
    assert km.select_chat_window_start(doc_mask, seq_len) == 0  # legacy mask-only stays 0
    shifted = km.select_chat_window_start(doc_mask, seq_len, doc_ids=doc_ids, tok=tok)
    assert 0 < shifted < 350, f"expected shift preserving prompt + </think> + answer, got {shifted}"
    assert km.window_truncates_inside_think(doc_ids[shifted : shifted + seq_len], doc_mask[shifted : shifted + seq_len], tok) is False
    assert doc_ids[shifted : shifted + seq_len].count(40) >= 100

    # 4e. Giant <think> (> seq_len) after short prompt: default allow_drop_prompt=False stays at 0 (so ingest demotes),
    #     while explicit allow_drop_prompt=True shifts to capture </think> + answer!
    giant_ids = [20] * 60 + [tok.THINK_OPEN] + [30] * 600 + [tok.THINK_CLOSE] + [40] * 120
    giant_mask = [False] * 60 + [True] * (len(giant_ids) - 60)
    assert km.select_chat_window_start(giant_mask, seq_len, doc_ids=giant_ids, tok=tok) == 0
    forced = km.select_chat_window_start(giant_mask, seq_len, doc_ids=giant_ids, tok=tok, allow_drop_prompt=True)
    assert forced > 60
    assert giant_ids[forced : forced + seq_len].count(40) >= 100


# -------------------------------------------------------------------------------------- 5. self_calib stub filter
def test_self_calib_min_answer_tokens_stub_rejection_and_backfill(tmp_path: Path):
    """--min-answer-tokens 32 rejects degenerate <32-token stubs (plain or behind <think>), exempts valid
    tool_calls, and backfills cleanly from domain spares."""
    # Unit checks on validate_completion
    resp_ok_stub = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": " ОК"}}]}
    assert sc.validate_completion(resp_ok_stub)[1] == "answer_too_short"

    resp_json_stub = {
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": ' {"output_value": "1-2"}'}}]
    }
    assert sc.validate_completion(resp_json_stub)[1] == "answer_too_short"

    # Long <think> + 1-token final answer + large usage.completion_tokens MUST still be rejected as stub!
    resp_think_stub = {
        "usage": {"prompt_tokens": 50, "completion_tokens": 400, "total_tokens": 450},
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "reasoning_content": "Detailed reasoning step " * 25, "content": "OK"},
        }],
    }
    assert sc.validate_completion(resp_think_stub)[1] == "answer_too_short"

    # Valid tool_calls reply is exempt from text stub filter!
    resp_tc = {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"id":"42"}'},
                }],
            },
        }]
    }
    tc_msg, tc_rej, tc_fr = sc.validate_completion(resp_tc)
    assert tc_msg is not None and tc_rej is None and tc_fr == "tool_calls"

    # min_answer_tokens=0 disables the stub filter
    assert sc.validate_completion(resp_ok_stub, min_answer_tokens=0)[1] is None

    # End-to-end backfill test with mock OpenAI server
    prompts_p = tmp_path / "stub_pool.jsonl"
    pool = [
        {"id": f"st_{i:02d}", "category": "structured", "messages": [{"role": "user", "content": f"Extract item {i:02d}"}]}
        for i in range(10)
    ]
    prompts_p.write_text("\n".join(json.dumps(r) for r in pool) + "\n", encoding="utf-8")

    init_sel, _ = sc.select_balanced_prompts_with_spares(sc.load_prompt_seeds(prompts_p), 4, seed=0)
    stub_ids = {init_sel[0]["id"], init_sel[1]["id"]}

    def _handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        num = payload["messages"][-1]["content"].split()[-1]
        pid = f"st_{num}"
        if pid in stub_ids:
            return 200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": '{"v":"1"}'}}]}
        good_body = (
            f'{{"item_id": "{pid}", "status": "verified", "summary": "Complete structured extraction with '
            'explicit schema fields, validation rules, provenance notes, and deterministic unit values."}}'
        )
        return 200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": good_body}}]}

    out_gz = tmp_path / "stub_filtered.jsonl.gz"
    with _MockOpenAIServer(_handler) as srv:
        summ = sc.run_self_calib(
            base_url=srv.base_url,
            model="demo-bf16",
            out_path=out_gz,
            prompts_path=prompts_p,
            count=4,
            concurrency=2,
            min_answer_tokens=32,
            external_anchor=0.0,
            seed=0,
        )
    assert summ["wrote_output"] is True
    assert summ["accepted"] == 4
    assert summ["rejections"] == {"answer_too_short": 2}
    assert summ["backfills_attempted"] == 2
    assert summ["backfills_accepted"] == 2
    written = _read_jsonl_gz(out_gz)
    assert len(written) == 4
    assert all(r["id"] not in stub_ids for r in written)


# -------------------------------------------------------------------------------------- 6. self_calib --turns 2
def test_self_calib_multiturn_turns2_followup_and_tool_observation_to_single_doc_ingest(tmp_path: Path):
    """--turns 2 appends simulated role:tool observations for agentic tool calls and domain follow-ups
    for short chat/code/structured docs (< min_doc_tokens), skips already-long or ineligible domains,
    falls back cleanly if Turn 2 fails validation, and ingests cleanly in single-doc mode."""
    prompts_p = tmp_path / "mt2_prompts.jsonl"
    prompts = [
        {
            "id": "ag_tool",
            "category": "agentic",
            "sub_domain": "tools_single",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "query_metrics",
                    "description": "Query live cluster metrics",
                    "parameters": {"type": "object", "properties": {"cluster": {"type": "string"}}},
                },
            }],
            "messages": [{"role": "user", "content": "Check latency for cluster prod-east."}],
        },
        {
            "id": "code_short",
            "category": "code",
            "sub_domain": "code_gen",
            "messages": [{"role": "user", "content": "Write a bounded ring buffer in Python."}],
        },
        {
            "id": "chat_fail_t2",
            "category": "chat",
            "sub_domain": "chat_general",
            "messages": [{"role": "user", "content": "Explain backpressure in streaming queues."}],
        },
        {
            "id": "long_inelig",
            "category": "long_context",
            "sub_domain": "long_papers",
            "messages": [{"role": "user", "content": "Summarize the methodology section."}],
        },
        {
            "id": "code_already_long",
            "category": "code",
            "sub_domain": "code_edit",
            "messages": [{"role": "user", "content": "Refactor this module: " + ("context " * 260)}],
        },
    ]
    prompts_p.write_text("\n".join(json.dumps(r) for r in prompts) + "\n", encoding="utf-8")

    long_t1 = (
        "Here is a complete, well-structured explanation covering core invariants, edge-case handling, "
        "bounded resource complexity, error recovery paths, and deterministic verification examples."
    )
    long_t2 = (
        "Following up with deep verification: all boundary conditions, malformed inputs, timeout recovery, "
        "unit test assertions, and operational rollback steps are verified against the observed state."
    )

    def _mt2_handler(payload: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        msgs = payload["messages"]
        first_u = msgs[0]["content"]
        # Turn 2 requests have len(msgs) >= 3
        if len(msgs) >= 3:
            if "prod-east" in first_u:
                assert msgs[-1]["role"] == "tool"
                assert msgs[-1]["name"] == "query_metrics"
                assert msgs[-1]["tool_call_id"] == "call_prod_1"
                return 200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": long_t2}}]}
            if "backpressure" in first_u:
                # Simulate Turn-2 length truncation -> must cleanly keep valid Turn 1!
                return 200, {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "cut..."}}]}
            assert msgs[-1]["role"] == "user"
            return 200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": long_t2}}]}

        # Turn 1 requests
        if "prod-east" in first_u:
            return 200, {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_prod_1",
                            "type": "function",
                            "function": {"name": "query_metrics", "arguments": '{"cluster":"prod-east"}'},
                        }],
                    },
                }]
            }
        return 200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": long_t1}}]}

    out_gz = tmp_path / "mt2_out.jsonl.gz"
    rep_p = tmp_path / "mt2_rep.json"
    with _MockOpenAIServer(_mt2_handler) as srv:
        rc = cli.main([
            "self-calib",
            "--base-url", srv.base_url,
            "--model", "demo-bf16",
            "--prompts", str(prompts_p),
            "--out", str(out_gz),
            "--count", "5",
            "--concurrency", "2",
            "--turns", "2",
            "--min-doc-tokens", "400",
            "--min-answer-tokens", "32",
            "--external-anchor", "0.0",
            "--no-thinking-toggle",
            "--report-json", str(rep_p),
        ])
        assert rc == 0
        # Turn 1 = 5 calls; Turn 2 = 3 calls (ag_tool, code_short, chat_fail_t2); skipped stem_inelig + code_already_long!
        assert len(srv.requests) == 8

    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["turns"] == 2
    assert rep["min_doc_tokens"] == 400
    assert rep["accepted"] == 5
    assert rep["turn2_attempted"] == 3
    assert rep["turn2_accepted"] == 2
    assert rep["turn2_rejections"] == {"length": 1}

    by_id = {r["id"]: r for r in _read_jsonl_gz(out_gz)}
    # ag_tool: [user, assistant(tool_calls), tool(simulated obs), assistant(final)]
    ag_msgs = by_id["ag_tool"]["messages"]
    assert [m["role"] for m in ag_msgs] == ["user", "assistant", "tool", "assistant"]
    assert by_id["ag_tool"]["turns_generated"] == 2
    assert ag_msgs[2]["tool_call_id"] == "call_prod_1" and ag_msgs[2]["name"] == "query_metrics"

    # code_short: [user, assistant, user(followup), assistant]
    assert [m["role"] for m in by_id["code_short"]["messages"]] == ["user", "assistant", "user", "assistant"]
    assert by_id["code_short"]["turns_generated"] == 2

    # chat_fail_t2 fell back cleanly to validated Turn 1
    assert [m["role"] for m in by_id["chat_fail_t2"]["messages"]] == ["user", "assistant"]
    assert "turns_generated" not in by_id["chat_fail_t2"]

    # long_inelig & code_already_long stayed 1 turn
    assert [m["role"] for m in by_id["long_inelig"]["messages"]] == ["user", "assistant"]
    assert [m["role"] for m in by_id["code_already_long"]["messages"]] == ["user", "assistant"]

    # Verify all 6 short-reply domains have 8 distinct follow-up prompts + native prompts for all 10 multilingual langs
    from fitq.text.self_calib import (
        DEFAULT_TURNS,
        _DOMAIN_FOLLOWUP_PROMPTS,
        _MULTILINGUAL_FOLLOWUP_BY_LANG,
        build_followup_turns,
    )
    assert DEFAULT_TURNS == 1
    for dom in ("code", "structured", "agentic", "chat", "stem", "multilingual"):
        opts = _DOMAIN_FOLLOWUP_PROMPTS[dom]
        assert len(opts) == 8 and len(set(opts)) == 8
    for lang in ("ar", "zh", "es", "ja", "fr", "de", "ru", "ko", "pt", "hi"):
        lopts = _MULTILINGUAL_FOLLOWUP_BY_LANG[lang]
        assert len(lopts) == 4 and len(set(lopts)) == 4
        msg = build_followup_turns({"id": f"ml_{lang}", "category": "multilingual", "sub_lang": lang}, {"role": "assistant", "content": "ok"})
        assert msg[0]["role"] == "user" and msg[0]["content"] in lopts

    # Plug directly into single-doc ingest!
    tok = _ThinkChatMLTok()
    ing = ingest.ingest_calibration_text(
        [str(out_gz)],
        tmp_path,
        tmp_path / "mt2_ingested",
        rows=5,
        seq_len=512,
        target_tokens=0,
        pack_mode="single-doc",
        tokenizer=tok,
    )
    man = ing["manifest"]
    assert man["pack_mode"] == "single-doc"
    assert man["rows"] == 5
    assert man["stitched_rows"] == 0
    assert (tmp_path / "mt2_ingested" / "valid_mask.pt").is_file()
