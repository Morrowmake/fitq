# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for opt-in ``fitq eval --dump-flips PATH`` JSONL diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch


REQUIRED_FLIP_KEYS = {
    "doc_id",
    "domain",
    "sub_domain",
    "pos",
    "teacher_p1",
    "teacher_margin",
    "quant_margin",
    "kl",
    "top1_id",
    "quant_top1_id",
}


def test_extract_and_write_flips_jsonl_exact_math_and_dual_pass_order(tmp_path: Path):
    from fitq.eval import _compute_logit_tensors
    from fitq.eval_shards import extract_flip_records, write_flips_jsonl

    V = 16
    orig = torch.full((4, V), -6.0, dtype=torch.float32)
    orig[0, 3] = 4.0   # p1 > 0.999, top2 = -6.0 -> teacher_margin = 10.0
    orig[1, 5] = 3.5   # p1 > 0.999, no flip
    orig[2, :] = 0.0   # uniform low-confidence (~0.08 < 0.90), flipped -> must NOT be dumped
    orig[2, 2] = 0.2
    orig[3, 7] = 5.0   # p1 > 0.999, flipped
    orig[3, 8] = 1.0   # runner-up -> teacher_margin = 4.0

    quant = orig.clone()
    quant[0, 3] = 1.0
    quant[0, 9] = 3.0  # flip: quant_margin = log_q[3] - log_q[9] = -2.0
    quant[2, 2] = -1.0
    quant[2, 11] = 2.0
    quant[3, 7] = 0.5
    quant[3, 4] = 2.0  # flip: quant_margin = -1.5

    targets = torch.tensor([3, 5, 2, 7], dtype=torch.long)
    kt, _rkt, _t1, _t5, _hm, hf, _no, _nq, ok = _compute_logit_tensors(orig, quant, targets)
    assert bool(ok.item())
    assert int(hf.sum().item()) == 2

    # 2 rows x pred_len=5; active tokens at (row=0,pos=1), (row=0,pos=4), (row=1,pos=0), (row=1,pos=3)
    active_idx = torch.tensor([1, 4, 5, 8], dtype=torch.long)
    r1_flips = extract_flip_records(orig, quant, kt, hf, active_idx, r0=0, b_pred=5)
    assert len(r1_flips) == 2
    assert (r1_flips[0]["row"], r1_flips[0]["pos"]) == (0, 1)
    assert (r1_flips[1]["row"], r1_flips[1]["pos"]) == (1, 3)

    # Second pass flip at local row=0 -> global doc_id = n1 + 0 = 2
    r2_flips = [{
        "row": 0, "pos": 2, "teacher_p1": 0.96, "teacher_margin": 3.2,
        "quant_margin": -0.4, "kl": 0.85, "top1_id": 6, "quant_top1_id": 1,
    }]
    out_p = tmp_path / "flips.jsonl"
    n_written = write_flips_jsonl(
        out_p,
        r1_flips,
        r2_flips,
        n1=2,
        text_info={
            "row_categories": ["code", "stem", "long_context"],
            "row_sub_domains": ["code_python", "stem_math", "long_papers"],
        },
    )
    assert n_written == 3
    recs = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) == 3
    for rec in recs:
        assert set(rec.keys()) == REQUIRED_FLIP_KEYS
        assert rec["teacher_p1"] >= 0.90
        assert rec["teacher_margin"] >= 0.0
        assert rec["quant_margin"] <= 0.0
        assert rec["kl"] > 0.0
        assert rec["top1_id"] != rec["quant_top1_id"]

    assert recs[0]["doc_id"] == 0 and recs[0]["pos"] == 1
    assert recs[0]["domain"] == "code" and recs[0]["sub_domain"] == "code_python"
    assert recs[0]["top1_id"] == 3 and recs[0]["quant_top1_id"] == 9
    assert recs[0]["teacher_margin"] == pytest.approx(10.0, abs=1e-4)
    assert recs[0]["quant_margin"] == pytest.approx(-2.0, abs=1e-4)

    assert recs[1]["doc_id"] == 1 and recs[1]["pos"] == 3
    assert recs[1]["domain"] == "stem" and recs[1]["sub_domain"] == "stem_math"
    assert recs[1]["top1_id"] == 7 and recs[1]["quant_top1_id"] == 4
    assert recs[1]["teacher_margin"] == pytest.approx(4.0, abs=1e-4)
    assert recs[1]["quant_margin"] == pytest.approx(-1.5, abs=1e-4)

    assert recs[2]["doc_id"] == 2 and recs[2]["pos"] == 2
    assert recs[2]["domain"] == "long_context" and recs[2]["sub_domain"] == "long_papers"


def test_eval_cli_dump_flips_parity_zero_bit_when_omitted_and_zero_flip_control(tmp_path: Path):
    from safetensors.torch import save_file
    from fitq.eval import build_parser, evaluate_checkpoint
    from tests.test_eval import _write_fitq_from_sd, _write_tiny_qwen3_ckpt

    # Parser exposes --dump-flips with default None
    ns_def = build_parser().parse_args(["--orig", "m", "--quant", "q"])
    assert ns_def.dump_flips is None
    ns_set = build_parser().parse_args(["--orig", "m", "--quant", "q", "--dump-flips", "/tmp/f.jsonl"])
    assert ns_set.dump_flips == "/tmp/f.jsonl"

    orig_dir = tmp_path / "orig"
    sd, _cfg = _write_tiny_qwen3_ckpt(orig_dir, seed=7)
    # Sharpen lm_head so teacher produces high-confidence (>0.90) predictions on deterministic tokens
    sd_sharp = dict(sd)
    sd_sharp["lm_head.weight"] = sd["lm_head.weight"] * 25.0
    save_file(sd_sharp, str(orig_dir / "model.safetensors"))

    # Exact-copy quant checkpoint -> 0 flips control
    q_exact = tmp_path / "quant_exact"
    _write_fitq_from_sd(q_exact, orig_dir, sd_sharp, quantize_linears=False)

    # Perturbed lm_head quant checkpoint -> guaranteed HC flips
    sd_pert = dict(sd_sharp)
    sd_pert["lm_head.weight"] = -sd_sharp["lm_head.weight"]
    q_pert = tmp_path / "quant_pert"
    _write_fitq_from_sd(q_pert, orig_dir, sd_pert, quantize_linears=False)

    # Prepacked text dir with domain + sub-domain metadata
    tdir = tmp_path / "eval_toks"
    tdir.mkdir()
    ids = torch.randint(0, 256, (4, 16), generator=torch.Generator().manual_seed(11), dtype=torch.int64)
    torch.save(ids, tdir / "tokens.pt")
    (tdir / "manifest.json").write_text(
        json.dumps({
            "format": "fitq-calib-ingest/1",
            "rows": 4,
            "seq_len": 16,
            "row_categories": ["code", "code", "stem", "chat"],
            "row_sub_domains": ["code_py", "code_rs", "stem_math", "chat_gen"],
        }),
        encoding="utf-8",
    )

    rep_without = evaluate_checkpoint(
        orig_dir, q_pert, [str(tdir)], rows=4, seq_len=16,
        activation="a16", device="cpu", dtype="fp32", quiet=True,
    )
    flips_p = tmp_path / "pert_flips.jsonl"
    rep_with = evaluate_checkpoint(
        orig_dir, q_pert, [str(tdir)], rows=4, seq_len=16,
        activation="a16", device="cpu", dtype="fp32", quiet=True,
        dump_flips=flips_p,
    )

    # Strictly 0-bit identical report metrics with vs without --dump-flips
    assert rep_with["metrics"] == rep_without["metrics"]
    assert rep_with["by_domain"] == rep_without["by_domain"]
    assert rep_with["per_row"] == rep_without["per_row"]

    n_hc_flips = int(rep_with["metrics"]["hc_flips"])
    assert n_hc_flips > 0, "Perturbed checkpoint must induce > 0 high-confidence flips"
    lines = [ln for ln in flips_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == n_hc_flips
    parsed = [json.loads(ln) for ln in lines]
    assert [(r["doc_id"], r["pos"]) for r in parsed] == sorted((r["doc_id"], r["pos"]) for r in parsed)
    for r in parsed:
        assert set(r.keys()) == REQUIRED_FLIP_KEYS
        assert r["domain"] in {"code", "stem", "chat"}
        assert r["sub_domain"] in {"code_py", "code_rs", "stem_math", "chat_gen"}
        assert r["teacher_p1"] >= 0.90
        assert r["teacher_margin"] >= 0.0
        assert r["quant_margin"] <= 0.0
        assert r["top1_id"] != r["quant_top1_id"]

    # Control: exact weights -> 0 flips -> empty JSONL file
    flips_zero = tmp_path / "zero_flips.jsonl"
    rep_zero = evaluate_checkpoint(
        orig_dir, q_exact, [str(tdir)], rows=4, seq_len=16,
        activation="a16", device="cpu", dtype="fp32", quiet=True,
        dump_flips=flips_zero,
    )
    assert rep_zero["metrics"]["hc_flips"] == 0
    assert flips_zero.is_file() and flips_zero.read_text(encoding="utf-8") == ""


def test_shard_payload_roundtrip_merges_flips_in_global_row_order(tmp_path: Path):
    from fitq.eval_shards import (
        EVAL_SHARD_FORMAT,
        SCORED_ARRAY_SPECS,
        merge_shard_payloads,
        pack_pass_result,
        save_shard_payload,
    )

    n_rows, pred_len = 4, 6
    mask_full = np.ones((n_rows, pred_len), dtype=np.bool_)

    def _mk_shard(k: int, r0: int, r1: int, local_flips: list[dict]) -> Path:
        n_loc = r1 - r0
        scored = {key: np.zeros((n_loc, pred_len), dtype=dt) for key, dt in SCORED_ARRAY_SPECS}
        scored["top1"][:] = True
        scored["top5"][:] = True
        pass_res = {
            "scored": scored,
            "score_mask_np": mask_full[r0:r1],
            "tn_scored": None,
            "tn_mask_np": None,
            "noise_idx": [],
            "eff_bs": 2,
            "tensors_applied": 1,
            "a8_matrices": 0,
            "skipped_tables": [],
            "row_lens": [pred_len + 1] * n_loc,
            "flips": local_flips,
        }
        p_meta, arrs = pack_pass_result(
            "p1",
            pass_res,
            pass_name=None,
            status="ok",
            total_rows=n_rows,
            seq_len=pred_len + 1,
            eff_bs=2,
            trimmed_ids_sha256="abc",
            r0=r0,
            r1=r1,
            row_token_sha256=f"sha{k}",
            row_lengths=[pred_len + 1] * n_loc,
            row_categories=None,
            row_sub_domains=None,
            row_sub_langs=None,
        )
        meta = {
            "format": EVAL_SHARD_FORMAT,
            "shard_idx": k,
            "num_shards": 2,
            "plan_signature": "sig",
            "orig_model": "/orig",
            "quant_model": "/quant",
            "activation": "a16",
            "dtype": "fp32",
            "score_tokens_mode": "all",
            "in_sample_warning": False,
            "layers_evaluated": 2,
            "tensors_applied": 1,
            "a8_matrices": 0,
            "skipped_tables": [],
            "passes": {"pass1": p_meta},
        }
        sp = tmp_path / f"s{k}.npz"
        save_shard_payload(sp, meta, arrs)
        return sp

    sp0 = _mk_shard(0, 0, 2, [{
        "row": 1, "pos": 2, "teacher_p1": 0.95, "teacher_margin": 3.0,
        "quant_margin": -0.5, "kl": 0.4, "top1_id": 1, "quant_top1_id": 2,
    }])
    sp1 = _mk_shard(1, 2, 4, [{
        "row": 0, "pos": 1, "teacher_p1": 0.98, "teacher_margin": 4.2,
        "quant_margin": -1.1, "kl": 0.9, "top1_id": 5, "quant_top1_id": 8,
    }])
    r1_m, r2_m, _warns, _in_s, _nl = merge_shard_payloads([sp1, sp0])
    assert r2_m is None
    assert "flips" in r1_m
    assert [(f["row"], f["pos"]) for f in r1_m["flips"]] == [(1, 2), (2, 1)]
