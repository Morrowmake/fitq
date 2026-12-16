# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for lazy streaming calibration text ingestion (``.jsonl`` / ``.jsonl.gz``) and 0-bit exact token parity."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
import torch

from fitq.text import ingest


class _AsciiTok:
    eos_token_id = 2
    pad_token_id = 0
    vocab_size = 256

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 200) for c in s]


class _ChatTok(_AsciiTok):
    def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = False):
        assert tokenize is False
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "|".join(parts)


@pytest.mark.parametrize("gz", [False, True])
def test_iter_jsonl_structured_true_lazy_streaming_and_planted_tail_fault(tmp_path: Path, gz: bool):
    """_iter_jsonl_structured yields lazily one line at a time without parsing past the consumed prefix."""
    p = tmp_path / ("corpus.jsonl.gz" if gz else "corpus.jsonl")
    lines = [json.dumps({"text": f"doc_{i}_" + ("A" * 64), "category": "prose"}) for i in range(5)]
    # Planted corrupt JSON on line 6: an eager slurp would crash immediately before yielding doc 0!
    lines.append("{broken_json_at_line_6")
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    if gz:
        p.write_bytes(gzip.compress(payload))
    else:
        p.write_bytes(payload)

    # 1. Lazy consumption of first 5 valid docs succeeds without touching line 6
    it = ingest._iter_jsonl_structured(p, "general")
    got = [next(it) for _ in range(5)]
    assert len(got) == 5
    assert got[0].text.startswith("doc_0_") and got[4].text.startswith("doc_4_")

    # 2. Planted-fault RED control: advancing into line 6 raises IngestError loudly
    with pytest.raises(ingest.IngestError, match="invalid JSON"):
        next(it)

    # 3. max_chars stops streaming cleanly BEFORE reaching line 6
    bounded = list(ingest._iter_jsonl_structured(p, "general", max_chars=200))
    assert 1 <= len(bounded) <= 4


def test_ingest_large_jsonl_gz_stops_lazily_without_decompressing_tail(tmp_path: Path):
    """Multi-100MB-style ``.jsonl.gz`` streams lazily and stops at the char budget without reading past it."""
    gz_path = tmp_path / "huge_corpus.jsonl.gz"
    # Build ~72 MiB of uncompressed JSONL (compresses to ~120 KB in <0.2s) followed by a planted corrupt tail line.
    # ingest_calibration_text caps single-source reads at max(64 MiB, cap*seq_len*16) = 64 MiB for 4x32 rows.
    rec_text = "the quick brown fox jumps over the lazy dog " * 1400  # ~61.6 KB per record
    rec_line = (json.dumps({"text": rec_text, "category": "prose"}) + "\n").encode("utf-8")
    with gzip.open(gz_path, "wb", compresslevel=1) as fh:
        for _ in range(1200):  # ~74 MiB uncompressed
            fh.write(rec_line)
        fh.write(b"{corrupt_tail_must_never_be_reached\n")

    out_dir = tmp_path / "out_huge"
    res = ingest.ingest_calibration_text(
        [str(gz_path)],
        tmp_path,
        out_dir,
        rows=4,
        seq_len=32,
        seed=7,
        tokenizer=_AsciiTok(),
    )
    toks = torch.load(Path(res["dir"]) / "tokens.pt", weights_only=True)
    assert toks.shape == (4, 32)
    assert res["manifest"]["rows"] == 4
    assert res["manifest"]["seq_len"] == 32


def test_streaming_ingest_zero_bit_exact_parity_plain_gz_chat_and_single_doc(tmp_path: Path):
    """Streaming ingest keeps 0-bit exact parity across plain vs .jsonl.gz, chat/KL masks, single-doc, and resume."""
    records = [
        {"text": "Alpha beta gamma delta " * 6, "category": "prose", "sub_domain": "wiki", "sub_lang": "en"},
        {"text": "def solve(x): return x * 2 + 1\n" * 6, "category": "code", "sub_domain": "python", "sub_lang": "py"},
        {
            "messages": [
                {"role": "user", "content": "Compute 21 + 21 carefully."},
                {"role": "assistant", "content": "The exact sum of twenty-one and twenty-one is forty-two. " * 4},
            ],
            "category": "chat",
            "sub_domain": "qa",
            "sub_lang": "en",
        },
        {"text": "Bonjour le monde et salutations cordiales " * 5, "category": "prose", "sub_domain": "news", "sub_lang": "fr"},
        {"text": "fn main() { println!(\"hello world\"); }\n" * 6, "category": "code", "sub_domain": "rust", "sub_lang": "rs"},
        {
            "messages": [
                {"role": "user", "content": "Explain binary search."},
                {"role": "assistant", "content": "Binary search halves a sorted search interval on every step. " * 4},
            ],
            "category": "chat",
            "sub_domain": "qa",
            "sub_lang": "en",
        },
    ]
    raw_bytes = ("\n".join(json.dumps(r) for r in records) + "\n").encode("utf-8")
    p_plain = tmp_path / "calib.jsonl"
    p_gz = tmp_path / "calib.jsonl.gz"
    p_plain.write_bytes(raw_bytes)
    p_gz.write_bytes(gzip.compress(raw_bytes))

    tok = _ChatTok()
    for pack_mode in ("pack", "single-doc"):
        out_a = tmp_path / f"out_plain_{pack_mode}"
        out_b = tmp_path / f"out_gz_{pack_mode}"
        res_a = ingest.ingest_calibration_text(
            [str(p_plain)], tmp_path, out_a, rows=4, seq_len=32, seed=13, tokenizer=tok, pack_mode=pack_mode,
        )
        res_b = ingest.ingest_calibration_text(
            [str(p_gz)], tmp_path, out_b, rows=4, seq_len=32, seed=13, tokenizer=tok, pack_mode=pack_mode,
        )
        # 0-bit exact token, KL mask, valid mask, and calib_doc_hashes parity between plain & gzip streaming!
        ta = torch.load(out_a / "tokens.pt", weights_only=True)
        tb = torch.load(out_b / "tokens.pt", weights_only=True)
        ma = torch.load(out_a / "kl_mask.pt", weights_only=True)
        mb = torch.load(out_b / "kl_mask.pt", weights_only=True)
        assert torch.equal(ta, tb)
        assert torch.equal(ma, mb)
        assert res_a["manifest"]["files"]["tokens.pt"]["ids_sha256"] == res_b["manifest"]["files"]["tokens.pt"]["ids_sha256"]
        assert res_a["manifest"]["files"]["kl_mask.pt"]["mask_sha256"] == res_b["manifest"]["files"]["kl_mask.pt"]["mask_sha256"]
        assert res_a["manifest"]["calib_doc_hashes"] == res_b["manifest"]["calib_doc_hashes"]
        assert len(res_a["manifest"]["calib_doc_hashes"]) == len(records)
        if pack_mode == "single-doc":
            va = torch.load(out_a / "valid_mask.pt", weights_only=True)
            vb = torch.load(out_b / "valid_mask.pt", weights_only=True)
            assert torch.equal(va, vb)

        # Cache-hit resume returns resumed=True without re-packing
        res_resume = ingest.ingest_calibration_text(
            [str(p_gz)], tmp_path, out_b, rows=4, seq_len=32, seed=13, tokenizer=tok, pack_mode=pack_mode,
        )
        assert res_resume["resumed"] is True
