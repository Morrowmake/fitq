# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests & planted-fault controls for single-doc varlen ingest, <think> boundary guards,
and sources.load_text/load_valid_mask."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from fitq.convert import sources
from fitq.text import ingest
from fitq.text import kl_mask as km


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


# -------------------------------------------------------------------------------------- 1. single-doc + sources
@pytest.mark.parametrize("filename", ["tokens.pt", "valid_mask.pt", "kl_mask.pt"])
def test_prebuilt_rejects_same_bytes_with_wrong_layout_and_rebuilds(tmp_path: Path, filename: str):
    src = tmp_path / "input.jsonl"
    src.write_text("".join(json.dumps({"category": "code", "text": str(i) * 140}) + "\n" for i in range(8)))
    out = tmp_path / "cache"

    def ingest_from(path):
        return ingest.ingest_calibration_text(
            [str(path)], tmp_path, out, rows=4, seq_len=160, target_tokens=0, tokenizer=_ThinkChatMLTok(),
        )

    ingest_from(src)
    path = out / filename
    original = torch.load(path, weights_only=True)
    faults = [original.reshape(8, 80)]
    if filename == "tokens.pt":
        faults.append(original.view(torch.float64))
    for bad in faults:
        assert bad.numpy().tobytes() == original.numpy().tobytes()
        torch.save(bad, path)
        with pytest.raises(ingest.IngestError, match=filename):
            ingest_from(out)
        assert not ingest_from(src)["resumed"]
        restored = torch.load(path, weights_only=True)
        assert restored.dtype == original.dtype and torch.equal(restored, original)
        assert ingest_from(src)["resumed"]


def test_prebuilt_legacy_and_blended_shapes(tmp_path: Path):
    ids = torch.arange(64, dtype=torch.int32).reshape(2, 32)
    path = tmp_path / "tokens.pt"
    torch.save(ids, path)
    record = {"ids_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest()}
    manifest = tmp_path / "manifest.json"
    for fields in ({}, {"shape": [2, 32]}):
        manifest.write_text(json.dumps({"files": {"tokens.pt": {**record, **fields}}}))
        assert ingest._verify_prebuilt_calib_dir(tmp_path)["files"]
    torch.save(ids.reshape(4, 16), path)
    with pytest.raises(ingest.IngestError, match="tokens.pt"):
        ingest._verify_prebuilt_calib_dir(tmp_path)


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
    loaded_ids, trec = sources.load_text(str(out_dir), str(tmp_path), row_len=160)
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
        sources.load_text(str(bad_dir), str(tmp_path))

    # Planted-fault RED control: invalid row_lengths entry (> seq_len) MUST refuse!
    bad_rl_dir = tmp_path / "single_doc_bad_rl"
    bad_rl_dir.mkdir()
    for fname in ("tokens.pt", "kl_mask.pt", "valid_mask.pt"):
        (bad_rl_dir / fname).write_bytes((out_dir / fname).read_bytes())
    bad_man = dict(man)
    bad_man["row_lengths"] = [999, *r_lens[1:]]
    (bad_rl_dir / "manifest.json").write_text(json.dumps(bad_man), encoding="utf-8")
    with pytest.raises(sources.InputError, match="row_lengths"):
        sources.load_text(str(bad_rl_dir), str(tmp_path))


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


# -------------------------------------------------------------------------------------- 3. kl_mask guards & shift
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
