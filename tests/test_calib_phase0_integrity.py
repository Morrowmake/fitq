# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Phase 0 calibration integrity regression tests (unscored prefix turns, empty-row masking, first-decision edge, raw burn-in)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from fitq.budget import probe_math
from fitq.eval_text import _load_eval_tokens
from fitq.text import ingest
from fitq.text.kl_mask import (
    DEFAULT_RAW_BURN_IN,
    build_raw_token_kl_mask,
    infer_kl_mask_from_tokens,
    kl_mask_to_hout_scale,
    summarize_kl_mask,
)


class _ChatMLTok:
    """Minimal deterministic tokenizer with native ChatML special tokens for exact span/edge verification."""

    eos_token_id = 2
    vocab_size = 512

    def __init__(self) -> None:
        self._special = {
            "<|im_start|>": 3,
            "<|im_end|>": 4,
            "assistant": 5,
            "user": 6,
            "system": 7,
            "\n": 8,
        }
        self.added_tokens_encoder = {"<|im_start|>": 3, "<|im_end|>": 4}
        self.all_special_tokens = ["<|im_start|>", "<|im_end|>"]

    def apply_chat_template(
        self,
        msgs: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs: Any,
    ) -> str:
        parts: list[str] = []
        for m in msgs:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        keys = sorted(self._special.keys(), key=len, reverse=True)
        while i < n:
            matched = False
            for k in keys:
                if text.startswith(k, i):
                    ids.append(self._special[k])
                    i += len(k)
                    matched = True
                    break
            if not matched:
                ids.append(10 + (ord(text[i]) % 200))
                i += 1
        return ids

    def __call__(self, texts: list[str], add_special_tokens: bool = False, return_attention_mask: bool = False):
        return {"input_ids": [self.encode(t) for t in texts]}


def test_unscored_prefix_turns_excludes_imported_assistant_from_kl_mask(tmp_path: Path):
    """Records with unscored_prefix_turns exclude imported off-policy assistant turns from kl_mask while scoring new turns."""
    gen_rec = {
        "id": "prefix_001",
        "category": "chat",
        "unscored_prefix_turns": 3,
        "messages": [
            {"role": "user", "content": "Explain binary search."},
            {"role": "assistant", "content": "Off-policy reply from another model."},
            {"role": "user", "content": "Give an example."},
            {"role": "assistant", "content": "ON_POLICY_REPLY_XYZ"},
        ],
    }
    gen_p = tmp_path / "gen_with_prefix.jsonl"
    gen_p.write_text(json.dumps(gen_rec) + "\n", encoding="utf-8")
    tok = _ChatMLTok()
    res = ingest.ingest_calibration_text(
        [str(gen_p)], tmp_path, tmp_path / "ing_prefix", rows=1, seq_len=160,
        pack_mode="single-doc", tokenizer=tok,
    )
    ids = torch.load(Path(res["dir"]) / "tokens.pt", weights_only=True)[0].tolist()
    km = torch.load(Path(res["dir"]) / "kl_mask.pt", weights_only=True)[0].tolist()
    off_seq = tok.encode("Off-policy")
    on_seq = tok.encode("ON_POLICY_REPLY_XYZ")
    def _find(seq: list[int], sub: list[int]) -> int:
        return next(i for i in range(len(seq) - len(sub) + 1) if seq[i : i + len(sub)] == sub)
    off_pos = _find(ids, off_seq)
    on_pos = _find(ids, on_seq)
    # Imported off-policy assistant turn is NEVER scored; newly generated turn IS scored!
    assert all(m is False for m in km[off_pos : off_pos + len(off_seq)])
    assert all(m is True for m in km[on_pos : on_pos + len(on_seq)])


def test_empty_chat_row_never_falls_back_to_all_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Empty/unmatched chat rows MUST stay all-False (0 scored tokens, explicit warning/counter),
    never silently falling back to scoring prompt tokens across kl_mask, hout, sensitivity, and eval."""
    tok = _ChatMLTok()

    # 1. kl_mask_to_hout_scale: empty row stays all 0.0 and emits warning
    km = torch.zeros((2, 12), dtype=torch.bool)
    km[0, 6:10] = True
    with pytest.warns(UserWarning, match="0 scored tokens"):
        sc_hout = kl_mask_to_hout_scale(km)
    assert float(sc_hout[1].abs().sum().item()) == 0.0
    assert sc_hout[0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]

    # 2. summarize_kl_mask: reports empty_masked_rows=1 and fallback_unmasked_rows=0
    summ = summarize_kl_mask(km, ["chat", "agentic"], 12, source="file")
    assert summ["empty_masked_rows"] == 1
    assert summ["fallback_unmasked_rows"] == 0
    assert summ["by_domain"]["agentic"]["empty_masked_rows"] == 1
    assert summ["by_domain"]["agentic"]["scored_tokens"] == 0

    # 3. infer_kl_mask_from_tokens: prompt-only chat row stays all-False and emits warning
    prompt_only_str = tok.apply_chat_template([{"role": "user", "content": "ONLY_PROMPT_TOKENS_HERE"}])
    valid_chat_str = tok.apply_chat_template([
        {"role": "user", "content": "HI"},
        {"role": "assistant", "content": "ANSWER_BODY"},
    ])
    p_ids = tok.encode(prompt_only_str)
    v_ids = tok.encode(valid_chat_str)
    s_len = max(len(p_ids), len(v_ids))
    ids_2 = torch.full((2, s_len), tok.eos_token_id, dtype=torch.int64)
    ids_2[0, : len(p_ids)] = torch.tensor(p_ids)
    ids_2[1, : len(v_ids)] = torch.tensor(v_ids)
    with pytest.warns(UserWarning, match="0 assistant tokens"):
        inferred = infer_kl_mask_from_tokens(ids_2, tok)
    assert inferred is not None
    assert int(inferred[0].sum().item()) == 0
    assert int(inferred[1].sum().item()) > 0

    # 4. eval_text._load_eval_tokens: both prompt-only and unmatched chat docs produce all-False mask (0 scored tokens)
    ev_p = tmp_path / "empty_eval.jsonl"
    recs = [
        {"category": "chat", "messages": [{"role": "user", "content": "PROMPT_ONLY_CHAT_RECORD"}]},
        {"category": "chat", "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]},
    ]
    ev_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    monkeypatch.setattr("fitq.eval_text._find_assistant_token_spans", lambda *a, **kw: [])
    with pytest.warns(UserWarning, match="0 assistant tokens"):
        _, _, score_mask, info = _load_eval_tokens(
            [str(ev_p)], tmp_path, max_rows=2, seq_len=64, kl_mask="auto", tokenizer=tok,
        )
    assert int(score_mask.sum().item()) == 0
    assert info["empty_masked_rows"] == 2
    assert info["fallback_unmasked_rows"] == 0
    assert info["kl_mask_summary"]["empty_masked_rows"] == 2
    assert info["kl_mask_summary"]["fallback_unmasked_rows"] == 0


def test_first_emitted_decision_edge_is_scored_and_prior_prompt_is_not():
    """Causal next-token alignment scores the exact successor edge (p-1 -> p) predicting the first
    emitted assistant token at index p, while excluding all earlier prompt edges [0..p-2]."""
    tok = _ChatMLTok()
    msgs = [
        {"role": "system", "content": "SYS_CONTEXT"},
        {"role": "user", "content": "USER_QUERY"},
        {"role": "assistant", "content": "FIRST_EMITTED_REPLY"},
    ]
    full_str = tok.apply_chat_template(msgs)
    gen_prefix = tok.apply_chat_template(msgs[:2], add_generation_prompt=True)
    full_ids = tok.encode(full_str)
    prefix_ids = tok.encode(gen_prefix)
    p = len(prefix_ids)
    assert full_ids[:p] == prefix_ids

    spans = ingest.find_assistant_token_spans(msgs, tok, full_str, full_ids)
    assert len(spans) == 1 and spans[0][0] == p
    mask_list = ingest.build_token_kl_mask_from_spans(len(full_ids), spans)
    assert mask_list[p - 1] is False
    assert mask_list[p] is True

    # infer_kl_mask_from_tokens matches exact first-decision index p
    ids_t = torch.tensor([full_ids], dtype=torch.int64)
    inferred = infer_kl_mask_from_tokens(ids_t, tok)
    assert inferred is not None
    assert bool(inferred[0, p - 1].item()) is False
    assert bool(inferred[0, p].item()) is True

    # kl_mask_to_hout_scale puts 1.0 at hidden position t = p - 1 (predicting first emitted token p) and 0.0 before!
    km_t = torch.tensor([mask_list], dtype=torch.bool)
    sc_h = kl_mask_to_hout_scale(km_t)
    assert float(sc_h[0, p - 1].item()) == 1.0
    assert float(sc_h[0, : p - 1].abs().sum().item()) == 0.0


def test_raw_text_64_token_burn_in_default_and_zero_parity(tmp_path: Path):
    """Raw unformatted documents exclude the first 64 tokens by default (raw_burn_in=64), while supporting
    raw_burn_in=0 for legacy parity and keeping chat-formatted rows unaffected."""
    assert DEFAULT_RAW_BURN_IN == 64

    # 1. Direct helper checks
    m200 = build_raw_token_kl_mask(200)
    assert m200[:64] == [False] * 64 and m200[64:] == [True] * 136
    assert build_raw_token_kl_mask(64) == [False] * 64
    assert build_raw_token_kl_mask(65) == [False] * 64 + [True]
    assert build_raw_token_kl_mask(200, raw_burn_in=0) == [True] * 200

    # 2. ingest_calibration_text default raw_burn_in=64 vs raw_burn_in=0 (distinct cache signatures!)
    tok = _ChatMLTok()
    raw_p = tmp_path / "raw_docs.jsonl"
    raw_p.write_text(json.dumps({"category": "code", "text": "X" * 160}) + "\n", encoding="utf-8")

    out_def = tmp_path / "ing_raw_def"
    res_def = ingest.ingest_calibration_text([str(raw_p)], tmp_path, out_def, rows=1, seq_len=128, tokenizer=tok)
    km_def = torch.load(out_def / "kl_mask.pt", weights_only=True)[0].tolist()
    assert res_def["manifest"]["raw_burn_in"] == 64
    assert km_def[:64] == [False] * 64 and km_def[64:] == [True] * 64

    out_zero = tmp_path / "ing_raw_zero"
    res_zero = ingest.ingest_calibration_text(
        [str(raw_p)], tmp_path, out_zero, rows=1, seq_len=128, tokenizer=tok, raw_burn_in=0,
    )
    km_zero = torch.load(out_zero / "kl_mask.pt", weights_only=True)[0].tolist()
    assert res_zero["manifest"]["raw_burn_in"] == 0
    assert km_zero == [True] * 128
    assert res_def["manifest"]["ingest_signature"] != res_zero["manifest"]["ingest_signature"]

    # 3. infer_kl_mask_from_tokens applies 64-token burn-in to raw rows only, NOT chat rows
    ids_raw = torch.load(out_def / "tokens.pt", weights_only=True)
    inf_64 = infer_kl_mask_from_tokens(ids_raw, tok)
    inf_0 = infer_kl_mask_from_tokens(ids_raw, tok, raw_burn_in=0)
    assert inf_64 is not None and inf_0 is not None
    assert inf_64[0, :64].tolist() == [False] * 64 and inf_64[0, 64:].tolist() == [True] * 64
    assert inf_0[0].tolist() == [True] * 128

    # 4. eval_text._load_eval_tokens supports explicit raw_burn_in=64 while preserving raw_burn_in=0 default
    _, _, sm_ev0, _ = _load_eval_tokens([str(raw_p)], tmp_path, max_rows=1, seq_len=128, kl_mask="auto", tokenizer=tok)
    _, _, sm_ev64, _ = _load_eval_tokens(
        [str(raw_p)], tmp_path, max_rows=1, seq_len=128, kl_mask="auto", tokenizer=tok, raw_burn_in=64,
    )
    assert int(sm_ev0.sum().item()) == 127
    assert int(sm_ev64.sum().item()) == 64
    assert sm_ev64[0, :63].tolist() == [False] * 63 and sm_ev64[0, 63:].tolist() == [True] * 64
