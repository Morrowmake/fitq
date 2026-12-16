# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Phase 0 calibration integrity regression tests (seed purge, empty-row masking, first-decision edge, raw burn-in)."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from fitq.budget import auto_sensitivity
from fitq.eval_text import _load_eval_tokens
from fitq.text import ingest, self_calib as sc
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


def test_bundled_self_calib_seeds_zero_assistant_turns_and_valid_user_prompts(tmp_path: Path):
    """Bundled self_calib_seeds.jsonl.gz contains 0 off-policy assistant turns, every seed has a non-empty
    user prompt and only system/user roles, manifest SHA-256 matches, and load_prompt_seeds refuses assistant turns."""
    seeds_path = sc.DEFAULT_SEEDS_PATH
    assert seeds_path.is_file()
    man = json.loads((seeds_path.parent / "default_corpora_manifest.json").read_text(encoding="utf-8"))
    raw = seeds_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == man["self_calib_seeds"]["sha256"]
    assert len(raw) == man["self_calib_seeds"]["bytes"]

    n_records = 0
    with gzip.open(seeds_path, "rt", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            n_records += 1
            msgs = obj.get("messages")
            assert isinstance(msgs, list) and len(msgs) >= 1, f"line {lineno}: missing messages"
            roles = [str(m.get("role", "")).strip().lower() for m in msgs]
            assert "assistant" not in roles, f"line {lineno} ({obj.get('id')}): off-policy assistant turn found"
            assert all(r in ("system", "user") for r in roles), f"line {lineno}: unexpected roles {roles}"
            user_texts = [str(m.get("content", "")).strip() for m in msgs if str(m.get("role", "")).strip().lower() == "user"]
            assert user_texts and any(user_texts), f"line {lineno} ({obj.get('id')}): empty user prompt"

    assert n_records == man["self_calib_seeds"]["records"] == 2091
    loaded = sc.load_prompt_seeds()
    assert len(loaded) == 2091

    # Planted-fault control: seed file with an assistant turn MUST refuse by default
    bad_seed_p = tmp_path / "contaminated_seed.jsonl"
    bad_rec = {
        "id": "bad_001",
        "category": "chat",
        "messages": [
            {"role": "user", "content": "Explain binary search."},
            {"role": "assistant", "content": "Off-policy reply from another model."},
            {"role": "user", "content": "Give an example."},
        ],
    }
    bad_seed_p.write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
    with pytest.raises(sc.SelfCalibError, match="off-policy 'assistant' turn"):
        sc.load_prompt_seeds(bad_seed_p)

    # Explicit opt-in warns, tags unscored_prefix_turns, and ingest excludes imported assistant turn from kl_mask
    with pytest.warns(UserWarning, match="imported assistant turns"):
        opt_seeds = sc.load_prompt_seeds(bad_seed_p, allow_assistant_turns=True)
    assert opt_seeds[0]["unscored_prefix_turns"] == 3

    gen_rec = {
        **opt_seeds[0],
        "messages": [
            *opt_seeds[0]["messages"],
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

    # 4. auto_sensitivity._stream_kl_batched + _row_scored_token_counts: empty row contributes exact 0.0 KL
    torch.manual_seed(0)
    W = torch.randn(16, 8)
    h_ref = torch.randn(2, 12, 8)
    h_pert = h_ref.clone()
    h_pert[1] += 100.0  # massive perturbation on empty row 1
    class _MinArch:
        def logits(self, h, w):
            return h @ w.T
    kls = auto_sensitivity._stream_kl_batched(
        _MinArch(), h_ref, W, [h_pert], torch.device("cpu"), torch.float32, mode="hidden", kl_mask=km,
    )[0]
    assert kls[1] == 0.0
    assert auto_sensitivity._row_scored_token_counts(2, 12, kl_mask=km) == [4, 0]

    # 5. eval_text._load_eval_tokens: both prompt-only and unmatched chat docs produce all-False mask (0 scored tokens)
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

    # Sensitivity KL reacts to perturbation at t = p - 1 and is exact 0.0 for perturbation at t < p - 1
    torch.manual_seed(3)
    S = len(full_ids)
    W = torch.randn(24, 8)
    h_ref = torch.randn(1, S, 8)
    h_before = h_ref.clone()
    h_before[0, : p - 1] += 50.0
    h_edge = h_ref.clone()
    h_edge[0, p - 1] += 2.0

    class _MinArch:
        def logits(self, h, w):
            return h @ w.T

    kl_before, kl_edge = auto_sensitivity._stream_kl_batched(
        _MinArch(), h_ref, W, [h_before, h_edge], torch.device("cpu"), torch.float32, mode="hidden", kl_mask=km_t,
    )
    assert kl_before[0] == 0.0
    assert kl_edge[0] > 0.0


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
