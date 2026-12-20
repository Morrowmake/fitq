# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for automatic document-level calibration/eval overlap detection."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


class _FakeTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Deterministic word-level token IDs in [2, 250]
        toks = [2 + (sum(ord(ch) for ch in w) % 240) for w in text.split()]
        return toks if len(toks) >= 2 else [2, 3]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_doc_hash_normalization_and_check_calib_doc_overlap_helper(tmp_path: Path):
    from fitq.eval_text import check_calib_doc_overlap
    from fitq.text.schema import doc_text_hash, structured_doc_hash

    h1 = doc_text_hash("The quick brown fox jumps over the lazy dog.")
    h2 = doc_text_hash("  The   quick\tbrown\nfox   jumps over  the lazy dog.  ")
    h3 = doc_text_hash("Completely disjoint held-out evaluation document.")
    assert h1 is not None and len(h1) == 16
    assert h1 == h2, "Whitespace-normalized duplicates must produce identical 16-hex hashes"
    assert h1 != h3

    # Chat document normalization matches whitespace-perturbed chat records
    c1 = {"messages": [{"role": "user", "content": "Solve  2+2"}, {"role": "assistant", "content": "4"}]}
    c2 = {"messages": [{"role": "user", "content": "Solve 2+2\n"}, {"role": "assistant", "content": "  4  "}]}
    c3 = {"messages": [{"role": "user", "content": "Solve 3+3"}, {"role": "assistant", "content": "6"}]}
    assert structured_doc_hash(c1) == structured_doc_hash(c2)
    assert structured_doc_hash(c1) != structured_doc_hash(c3)

    q_path = tmp_path / "model.fitq"
    q_path.write_bytes(b"")

    # 1. Older checkpoint without fitq_stats.json -> safe (0, {})
    assert check_calib_doc_overlap(q_path, [h1, h3], row_categories=["code", "stem"]) == (0, {})

    # 2. Older fitq_stats.json without calib_doc_hashes -> safe (0, {})
    (tmp_path / "fitq_stats.json").write_text(json.dumps({"stats": {}}), encoding="utf-8")
    assert check_calib_doc_overlap(q_path, [h1, h3], row_categories=["code", "stem"]) == (0, {})

    # 3. Exact & whitespace-normalized overlap detected with domain breakdown
    (tmp_path / "fitq_stats.json").write_text(
        json.dumps({"stats": {}, "calib_doc_hashes": [h1, structured_doc_hash(c1)]}),
        encoding="utf-8",
    )
    cnt, doms = check_calib_doc_overlap(
        q_path,
        [h2, h3, structured_doc_hash(c2)],
        row_categories=["code", "stem", "chat"],
    )
    assert cnt == 2
    assert doms == {"chat": 1, "code": 1}

    # 4. Strictly disjoint eval hashes -> (0, {})
    assert check_calib_doc_overlap(q_path, [h3, structured_doc_hash(c3)], row_categories=["stem", "chat"]) == (0, {})


def test_ingest_propagates_calib_doc_hashes_and_eval_warns_end_to_end(tmp_path: Path, capsys):
    from fitq.eval import evaluate_checkpoint
    from fitq.format.header import write_stats_sidecar
    from fitq.text.ingest import ingest_calibration_text
    from tests.test_eval import _write_fitq_from_sd, _write_tiny_qwen3_ckpt

    tok = _FakeTokenizer()
    doc_a = "def quicksort(arr): return arr if len(arr) <= 1 else quicksort([x for x in arr[1:] if x <= arr[0]]) + [arr[0]] + quicksort([x for x in arr[1:] if x > arr[0]])"
    doc_b = "Prove that there are infinitely many prime numbers by assuming a finite list p1 through pn and considering N = p1 * ... * pn + 1."
    doc_c = "A completely fresh held out paragraph about distributed consensus algorithms, Raft leader election, and log replication safety."
    doc_d = "Another completely distinct held out text covering numerical linear algebra, Cholesky factorization, and symmetric positive definite matrices."

    calib_jsonl = _write_jsonl(tmp_path / "calib.jsonl", [
        {"category": "code", "text": doc_a},
        {"category": "stem", "text": doc_b},
    ])
    eval_overlap_jsonl = _write_jsonl(tmp_path / "eval_overlap.jsonl", [
        {"category": "code", "text": f"   {doc_a.replace(' ', '   ')}  \n"},  # whitespace-normalized duplicate!
        {"category": "stem", "text": doc_c},
    ])
    eval_clean_jsonl = _write_jsonl(tmp_path / "eval_clean.jsonl", [
        {"category": "code", "text": doc_c},
        {"category": "stem", "text": doc_d},
    ])

    orig_dir = tmp_path / "orig"
    sd, _cfg = _write_tiny_qwen3_ckpt(orig_dir, seed=19)
    q_dir = tmp_path / "quant"
    _write_fitq_from_sd(q_dir, orig_dir, sd, quantize_linears=False)

    # 1. Ingest writes calib_doc_hashes into manifest.json
    calib_out = tmp_path / "calib_packed"
    res = ingest_calibration_text(
        [str(calib_jsonl)], orig_dir, calib_out,
        rows=2, seq_len=16, pack_mode="single-doc", tokenizer=tok,
    )
    man = res["manifest"]
    assert "calib_doc_hashes" in man and len(man["calib_doc_hashes"]) == 2

    # 2. Propagate calib_doc_hashes into fitq_stats.json via write_stats_sidecar
    write_stats_sidecar(q_dir, {}, extra={"calib_doc_hashes": man["calib_doc_hashes"]})
    sidecar = json.loads((q_dir / "fitq_stats.json").read_text(encoding="utf-8"))
    assert sidecar["calib_doc_hashes"] == man["calib_doc_hashes"]
    assert sidecar["stats"] == {}

    # 3. Overlapping eval doc MUST trigger in_sample_warning, JSON fields, and loud stderr warning
    capsys.readouterr()
    rep_ov = evaluate_checkpoint(
        orig_dir, q_dir, [str(eval_overlap_jsonl)],
        rows=2, seq_len=16, activation="a16", device="cpu", dtype="fp32",
        tokenizer=tok, quiet=False,
    )
    stderr_ov = capsys.readouterr().err
    assert rep_ov["in_sample_warning"] is True
    assert rep_ov["calib_doc_overlap_count"] == 1
    assert rep_ov["calib_doc_overlap_domains"] == {"code": 1}
    assert "row_doc_hashes" not in rep_ov["text"]
    assert "WARNING: 1 of 2 eval documents exactly match calibration documents" in stderr_ov

    # 4. Disjoint eval docs -> 0 overlaps, in_sample_warning is False, no overlap keys
    capsys.readouterr()
    rep_ok = evaluate_checkpoint(
        orig_dir, q_dir, [str(eval_clean_jsonl)],
        rows=2, seq_len=16, activation="a16", device="cpu", dtype="fp32",
        tokenizer=tok, quiet=False,
    )
    stderr_ok = capsys.readouterr().err
    assert rep_ok["in_sample_warning"] is False
    assert "calib_doc_overlap_count" not in rep_ok
    assert "exactly match calibration documents" not in stderr_ok
