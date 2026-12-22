# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Positive and planted-fault RED contract tests for FITQ 2.0 calibration pipeline."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from fitq.budget.fisher_sens import FisherSensitivityError, aggregate_linear_macro_kl
from fitq.budget.modes import compute_blended_expert_weights
from fitq.convert.capture import ExpertRecorder, ExpertTap
from fitq.convert.cli_args import hout_expect
from fitq.convert.expert_tap_fast import OnlineExpertTap
from fitq.convert.sources import HoutSource, InputError
from fitq.eval_text import _load_eval_tokens
from fitq.heal.teacher import (
    _stratified_doc_train_val_indices,
    load_train_val_tokens,
    prepare_train_val_splits,
    teacher_cache_fingerprint,
    teacher_cache_is_current,
)
from fitq.text import ingest as text_ingest
from fitq.text.kl_mask import (
    compute_hout_domain_row_scales,
    hout_domain_scales_sha256,
    kl_mask_sha256,
    load_or_infer_kl_mask,
    resolve_active_domain_weights,
)
from fitq.text.schema import (
    DEFAULT_V5_CALIB_DOMAIN_WEIGHTS,
    extract_sub_lang,
    validate_or_resolve_calib_domain_weights,
)


class _DummyTok:
    eos_token_id = 1
    pad_token_id = 0
    bos_token_id = None
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out = [2 + (abs(hash(w)) % 900) for w in str(text).split()]
        return out or [2]

    def __call__(self, texts, add_special_tokens: bool = False, return_attention_mask: bool = False):
        if isinstance(texts, str):
            return {"input_ids": self.encode(texts)}
        return {"input_ids": [self.encode(t) for t in texts]}


class _MiniExperts(nn.Module):
    def __init__(self, E: int = 2, D: int = 8, I: int = 6):
        super().__init__()
        torch.manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D) * 0.2, requires_grad=False)
        self.down_proj = nn.Parameter(torch.randn(E, D, I) * 0.2, requires_grad=False)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return hidden_states


# ---------------------------------------------------------------------------
# 1. Schema validation, language extraction, missing bundled default refusal
# ---------------------------------------------------------------------------
def test_schema_refuses_malformed_canonical_weights_and_extracts_language():
    assert extract_sub_lang({"sub_lang": "ja"}) == "ja"
    assert extract_sub_lang({"language": "fr"}) == "fr"
    assert extract_sub_lang({"sub_lang": "de", "language": "en"}) == "de"

    # Full v5 canonical set resolves exact locked weights
    full_v5 = {k: ["doc"] for k in DEFAULT_V5_CALIB_DOMAIN_WEIGHTS}
    got = validate_or_resolve_calib_domain_weights(full_v5, None)
    assert got == DEFAULT_V5_CALIB_DOMAIN_WEIGHTS

    # Planted fault: canonical corpus missing one required domain -> REFUSED loudly!
    broken_v5 = {k: ["doc"] for k in DEFAULT_V5_CALIB_DOMAIN_WEIGHTS if k != "agentic"}
    with pytest.raises(ValueError, match="unrecognized multi-domain"):
        validate_or_resolve_calib_domain_weights(broken_v5, None)


def test_missing_bundled_default_refuses_without_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(text_ingest, "DEFAULT_CALIB_PATH", tmp_path / "does_not_exist.jsonl.gz")
    monkeypatch.delenv("FITQ_ALLOW_HF_FALLBACK", raising=False)
    with pytest.raises(text_ingest.IngestError, match="bundled default calibration"):
        text_ingest.default_calib_source()

    monkeypatch.setenv("FITQ_ALLOW_HF_FALLBACK", "1")
    spec, is_bundled = text_ingest.default_calib_source()
    assert not is_bundled and spec == text_ingest.FALLBACK_HF_CALIB


# ---------------------------------------------------------------------------
# 2. Single-doc default, root row_doc_ids, mask integrity, hout_expect, extra_hin
# ---------------------------------------------------------------------------
def test_ingest_single_doc_default_doc_ids_mask_integrity_and_extra_hin(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen2", "vocab_size": 1000}))

    src = tmp_path / "calib.jsonl"
    long_doc_a = " ".join(f"alpha_{i}" for i in range(90))
    long_doc_b = " ".join(f"beta_{i}" for i in range(90))
    short_doc = " ".join(f"gamma_{i}" for i in range(20))
    lines = [
        json.dumps({"category": "chat", "text": long_doc_a}),
        json.dumps({"category": "chat", "text": short_doc}),
        json.dumps({"category": "code", "text": long_doc_b}),
        json.dumps({"category": "code", "text": " ".join(f"delta_{i}" for i in range(25))}),
    ]
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")

    hin_src = tmp_path / "prose.jsonl"
    hin_src.write_text(
        "\n".join(
            json.dumps({"category": "raw_anchor", "text": " ".join(f"prose_{k}_{i}" for i in range(40))})
            for k in range(4)
        ) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "packed"
    res = text_ingest.ingest_calibration_text(
        [str(src)],
        model_dir,
        out_dir,
        rows=4,
        seq_len=32,
        domain_weights="chat=0.5,code=0.5",
        extra_hin_specs=[str(hin_src)],
        extra_hin_rows=2,
        seed=0,
        tokenizer=_DummyTok(),
    )
    man = res["manifest"]
    assert man["pack_mode"] == "single-doc"
    assert man["base_stitched_rows"] == 0
    assert len(man["row_doc_ids"]) == man["rows"]
    # Input-only extra H_in rows wrote tokens_long.pt without altering base tokens.pt
    assert (out_dir / "tokens_long.pt").is_file()
    long_t = torch.load(out_dir / "tokens_long.pt", weights_only=True)
    assert long_t.shape == (2, 32)
    assert all(str(c).startswith("hin_") for c in man["long_row_categories"])

    # Planted fault 1: corrupt 1 bit in kl_mask.pt -> load_or_infer_kl_mask AND _verify_prebuilt_calib_dir REFUSE!
    km_p = out_dir / "kl_mask.pt"
    orig_km = torch.load(km_p, weights_only=True)
    bad_km = orig_km.clone()
    bad_km[0, 0] = ~bad_km[0, 0]
    torch.save(bad_km, km_p)
    ids_t = torch.load(out_dir / "tokens.pt", weights_only=True)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_or_infer_kl_mask(out_dir, ids_t)
    with pytest.raises(text_ingest.IngestError, match="kl_mask.pt SHA-256 mismatch"):
        text_ingest._verify_prebuilt_calib_dir(out_dir)

    # Planted fault 2: delete kl_mask.pt when declared in manifest -> REFUSED!
    km_p.unlink()
    with pytest.raises(RuntimeError, match="kl_mask.pt"):
        load_or_infer_kl_mask(out_dir, ids_t)
    torch.save(orig_km, km_p)

    # Planted fault 3: corrupt valid_mask.pt -> REFUSED!
    vm_p = out_dir / "valid_mask.pt"
    orig_vm = torch.load(vm_p, weights_only=True)
    bad_vm = orig_vm.clone()
    bad_vm[0, -1] = ~bad_vm[0, -1]
    torch.save(bad_vm, vm_p)
    with pytest.raises(text_ingest.IngestError, match="valid_mask.pt SHA-256 mismatch"):
        text_ingest._verify_prebuilt_calib_dir(out_dir)
    torch.save(orig_vm, vm_p)

    # Positive verify passes cleanly after restoration
    text_ingest._verify_prebuilt_calib_dir(out_dir)


def test_hout_expect_refuses_mask_and_domain_weight_mismatch(tmp_path):
    hdir = tmp_path / "hout"
    hdir.mkdir()
    model_id = {"model_type": "qwen2", "n_layers": 1}
    rows_text = {"text_id": "t", "ids_sha256": "abc", "rows": 4, "base_ids_sha256": "abc"}
    man = {
        "model": model_id,
        "text": rows_text,
        "seed": 0,
        "position_weights": None,
        "kl_mask_sha256": "sha_kl_a",
        "valid_mask_sha256": "sha_vm_a",
        "domain_weight_sha256": "sha_dw_a",
        "arith": None,
        "labels_k": 1,
        "files": {},
    }
    (hdir / "manifest.json").write_text(json.dumps(man))

    # Exact match passes
    exp_ok = hout_expect(
        model_id, rows_text, 0, None, experts="loop", sums="ieee",
        kl_mask_sha256="sha_kl_a", valid_mask_sha256="sha_vm_a", domain_weight_sha256="sha_dw_a",
    )
    HoutSource(hdir, legacy=False, expect=exp_ok)

    # Planted fault: changed kl_mask_sha256 -> REFUSED
    exp_bad_kl = hout_expect(
        model_id, rows_text, 0, None, experts="loop", sums="ieee",
        kl_mask_sha256="sha_kl_WRONG", valid_mask_sha256="sha_vm_a", domain_weight_sha256="sha_dw_a",
    )
    with pytest.raises(InputError, match="kl_mask_sha256"):
        HoutSource(hdir, legacy=False, expect=exp_bad_kl)

    # Planted fault: changed domain_weight_sha256 -> REFUSED
    exp_bad_dw = hout_expect(
        model_id, rows_text, 0, None, experts="loop", sums="ieee",
        kl_mask_sha256="sha_kl_a", valid_mask_sha256="sha_vm_a", domain_weight_sha256=None,
    )
    with pytest.raises(InputError, match="domain_weight_sha256"):
        HoutSource(hdir, legacy=False, expect=exp_bad_dw)


# ---------------------------------------------------------------------------
# 3. Scored-token domain weighting (Fisher + Blended Experts + H_out)
# ---------------------------------------------------------------------------
def test_scored_token_domain_weighting_fisher_blended_and_hout():
    # Domain A ("chat") has 100 scored tokens & kl=0.10; Domain B ("raw_anchor") has 300 scored tokens & kl=1.00.
    # Equal weighting gives 0.55; explicit weights {chat: 0.25, raw_anchor: 0.05} (5:1) must give
    # (5/6)*0.10 + (1/6)*1.00 = 0.25 exactly!
    vals = np.array([[math.sqrt(2.0 * 0.10 * 100.0), math.sqrt(2.0 * 1.00 * 300.0)]], dtype=np.float64)
    toks = np.array([100.0, 300.0], dtype=np.float64)
    doms = ["chat", "raw_anchor"]

    agg_eq = aggregate_linear_macro_kl(vals, toks, doms)
    assert math.isclose(agg_eq["macro_kl"], 0.55, rel_tol=1e-9)

    agg_w = aggregate_linear_macro_kl(vals, toks, doms, domain_weights={"chat": 0.25, "raw_anchor": 0.05})
    assert math.isclose(agg_w["macro_kl"], (5.0 / 6.0) * 0.10 + (1.0 / 6.0) * 1.00, rel_tol=1e-9)

    # Planted fault: declared domain_weights omits an active domain -> REFUSED!
    with pytest.raises(FisherSensitivityError, match="missing active"):
        aggregate_linear_macro_kl(vals, toks, doms, domain_weights={"chat": 1.0})

    # Blended expert weights respect domain_weights
    f_dom = {"chat": np.array([10.0, 1.0]), "raw_anchor": np.array([1.0, 10.0])}
    h_dom = {"chat": np.array([100.0, 100.0]), "raw_anchor": np.array([100.0, 100.0])}
    w_eq = compute_blended_expert_weights(f_dom, h_dom, n_experts=2, k0=0.0)
    w_chat = compute_blended_expert_weights(
        f_dom, h_dom, n_experts=2, k0=0.0, domain_weights={"chat": 0.9, "raw_anchor": 0.1},
    )
    assert math.isclose(w_eq[0], w_eq[1], rel_tol=1e-6)
    assert w_chat[0] > w_chat[1] * 1.5

    # H_out domain gradient scales: quadratic mass share sum_{r in d} S_r * alpha_r^2 / S_tot == w_d EXACTLY!
    # Row 0 (chat): 4 scored positions; Row 1 (raw_anchor): 20 scored positions (5x higher density!)
    km = torch.zeros((2, 24), dtype=torch.bool)
    km[0, 1:5] = True     # 4 next-token scored positions
    km[1, 1:21] = True    # 20 next-token scored positions
    scales, meta = compute_hout_domain_row_scales(
        None, 2, 24, kl_mask=km,
        domain_weights={"chat": 0.25, "raw_anchor": 0.05},
        row_categories=["chat", "raw_anchor"],
    )
    assert scales is not None and meta is not None
    mass_chat = 4.0 * float(scales[0].item()) ** 2
    mass_raw = 20.0 * float(scales[1].item()) ** 2
    assert math.isclose(mass_chat + mass_raw, 24.0, rel_tol=1e-5)
    assert math.isclose(mass_chat / (mass_chat + mass_raw), 5.0 / 6.0, rel_tol=1e-5)
    assert math.isclose(mass_raw / (mass_chat + mass_raw), 1.0 / 6.0, rel_tol=1e-5)
    assert meta["sha256"] == hout_domain_scales_sha256(scales)


def test_stale_domain_weighting_cli_flags_removed():
    """Disproved --domain-weighting / --hout-domain-weighting CLI flags must be rejected across all stage parsers."""
    from fitq.budget.fisher_sens import parser as fisher_parser
    from fitq.convert.cli_args import parser as driver_parser

    for p, argv in (
        (driver_parser(), ["--model", "M", "--text", "T", "--out", "O", "--hout-domain-weighting", "auto"]),
        (fisher_parser(), ["--model", "M", "--text", "T", "--out", "O", "--domain-weighting", "auto"]),
    ):
        with pytest.raises(SystemExit) as exc:
            p.parse_args(argv)
        assert exc.value.code != 0


# ---------------------------------------------------------------------------
# 4. Isolated MoE coverage top-up (OnlineExpertTap AND ExpertTap!)
# ---------------------------------------------------------------------------
def test_moe_coverage_topup_isolation_online_and_offline():
    ex = _MiniExperts(E=2, D=8, I=6)
    torch.manual_seed(11)
    # Base batch: 6 tokens routed to expert 0 (>= quota=5), 2 tokens routed to expert 1 (< quota=5)
    x_base = torch.randn(8, 8)
    idx_base = torch.tensor([[0], [0], [0], [0], [0], [0], [1], [1]], dtype=torch.long)
    wt_base = torch.ones(8, 1)

    # Extreme skewed top-up batch: 100x magnitude activations routed to BOTH expert 0 and expert 1
    x_top1 = torch.randn(6, 8) * 100.0
    idx_top1 = torch.tensor([[0], [0], [0], [1], [1], [1]], dtype=torch.long)
    wt_top1 = torch.ones(6, 1)

    # Second top-up batch AFTER expert 1 hits quota (2 + 3 = 5 >= 5): must touch NOTHING!
    x_top2 = torch.randn(4, 8) * 500.0
    idx_top2 = torch.tensor([[0], [0], [1], [1]], dtype=torch.long)
    wt_top2 = torch.ones(4, 1)

    # --- Offline ExpertTap reference (base-only vs base + isolated top-up) ---
    tap_base = ExpertTap(ex, [0, 1])
    tap_base.feed(x_base, idx_base, wt_base)
    res_base = tap_base.result()

    tap_iso = ExpertTap(ex, [0, 1])
    tap_iso.feed(x_base, idx_base, wt_base)
    tap_iso.feed(x_top1, idx_top1, wt_top1, topup_quota=5)
    tap_iso.feed(x_top2, idx_top2, wt_top2, topup_quota=5)
    res_iso = tap_iso.result()

    # Shared priors Hall and Ad are 100% BIT-IDENTICAL to base-only!
    assert torch.equal(res_iso["Hall"], res_base["Hall"])
    assert torch.equal(res_iso["Ad"], res_base["Ad"])
    assert res_iso["ntok"] == res_base["ntok"] == 8
    # Covered expert 0 is 100% BIT-IDENTICAL to base-only!
    assert torch.equal(res_iso["R"][0], res_base["R"][0])
    assert torch.equal(res_iso["Rd"][0], res_base["Rd"][0])
    assert torch.equal(res_iso["gbar"][0], res_base["gbar"][0])
    assert int(res_iso["n"][0]) == int(res_base["n"][0]) == 6
    # Unresolved expert 1 received top1 (2 + 3 = 5), then froze before top2!
    assert int(res_iso["n"][1]) == 5
    assert not torch.equal(res_iso["R"][1], res_base["R"][1])

    # --- OnlineExpertTap matches ExpertTap identically (zero Hall/Ad/covered-expert contamination)! ---
    on_tap = OnlineExpertTap(ex)
    c0 = on_tap.feed_fallback(x_base, idx_base, wt_base)
    c1 = on_tap.feed_fallback(x_top1, idx_top1, wt_top1, topup_mask=(c0 < 5))
    c2 = on_tap.feed_fallback(x_top2, idx_top2, wt_top2, topup_mask=((c0 + c1) < 5))
    assert int(c1[0]) == 0 and int(c1[1]) == 3
    assert int(c2[0]) == 0 and int(c2[1]) == 0
    precomp = on_tap.to_precomputed(n_calls=3)
    res_on = precomp.extract_subset([0, 1], torch.device("cpu"))
    assert torch.allclose(res_on["Hall"], res_base["Hall"], atol=1e-6)
    assert torch.allclose(res_on["Ad"], res_base["Ad"], atol=1e-6)
    assert torch.allclose(res_on["R"][0], res_base["R"][0], atol=1e-6)
    assert torch.allclose(res_on["Rd"][0], res_base["Rd"][0], atol=1e-6)
    assert int(res_on["n"][0]) == 6 and int(res_on["n"][1]) == 5
    assert torch.allclose(res_on["R"][1], res_iso["R"][1], atol=1e-4)

    # --- ExpertRecorder offline path sets topup_start / topup_quota cleanly ---
    recd = ExpertRecorder(ex, online=False)
    ex(x_base, idx_base, wt_base)
    recd.stop_at = 5
    ex(x_top1, idx_top1, wt_top1)
    ex(x_top2, idx_top2, wt_top2)
    recd.remove()
    assert recd.calls.topup_start == 1 and recd.calls.topup_quota == 5
    assert int(recd.counts[0]) == 6 and int(recd.counts[1]) == 5
    assert len(recd.calls) == 2  # stopped recording before top2!


# ---------------------------------------------------------------------------
# 5. Heal & eval_text calibration contract fixes
# ---------------------------------------------------------------------------
def test_heal_preserves_raw_anchor_enforces_doc_disjoint_honors_val_and_invalidates_cache(tmp_path):
    # 5a. prepare_train_val_splits preserves raw_anchor (no legacy _V4_DOMAINS drop!)
    raw_p = tmp_path / "v5.jsonl"
    recs = []
    for dom in ("chat", "code", "raw_anchor"):
        for i in range(10):
            recs.append(json.dumps({"category": dom, "doc_id": f"{dom}_{i}", "text": f"{dom} unique sample {i} " * 20}))
    raw_p.write_text("\n".join(recs) + "\n", encoding="utf-8")
    tr_p, va_p = prepare_train_val_splits(raw_p, None, tmp_path / "w1", train_rows=18, val_rows=6, seed=0)
    va_doms = {json.loads(ln)["category"] for ln in gzip.open(va_p, "rt", encoding="utf-8")}
    tr_doms = {json.loads(ln)["category"] for ln in gzip.open(tr_p, "rt", encoding="utf-8")}
    assert "raw_anchor" in va_doms and "raw_anchor" in tr_doms

    # 5b. _stratified_doc_train_val_indices NEVER breaks a doc_id across train & val
    tr_i, va_i = _stratified_doc_train_val_indices(
        ["chat", "chat", "code", "code"], ["doc_a", "doc_a", "doc_b", "doc_b"], [10, 10, 10, 10],
        train_rows=4, val_rows=2, seed=0,
    )
    doc_ids = ["doc_a", "doc_a", "doc_b", "doc_b"]
    assert {doc_ids[i] for i in tr_i}.isdisjoint({doc_ids[i] for i in va_i})
    # Planted fault: only 1 distinct doc_id -> REFUSED instead of splitting chunks!
    with pytest.raises(RuntimeError, match="< 2 distinct doc_ids"):
        _stratified_doc_train_val_indices(["chat", "chat"], ["same_doc", "same_doc"], [10, 10], train_rows=1, val_rows=1)

    # 5c. Prebuilt train dir honors explicit separate val dir AND restricts to base_rows!
    def _mk_prebuilt(d: Path, n_rows: int, base_rows: int, val_token: int):
        d.mkdir(parents=True, exist_ok=True)
        toks = torch.full((n_rows, 16), val_token, dtype=torch.int64)
        km = torch.ones((n_rows, 16), dtype=torch.bool)
        vm = torch.ones((n_rows, 16), dtype=torch.bool)
        vm[:, 10:] = False
        km = km & vm
        torch.save(toks, d / "tokens.pt")
        torch.save(km, d / "kl_mask.pt")
        torch.save(vm, d / "valid_mask.pt")
        import hashlib
        man = {
            "format": "fitq-calib-ingest/1",
            "rows": n_rows,
            "base_rows": base_rows,
            "seq_len": 16,
            "row_categories": ["chat"] * n_rows,
            "row_doc_ids": [f"d_{val_token}_{i}" for i in range(n_rows)],
            "files": {
                "tokens.pt": {"rows": n_rows, "seq_len": 16, "ids_sha256": hashlib.sha256(toks.numpy().tobytes()).hexdigest()},
                "kl_mask.pt": {"rows": n_rows, "seq_len": 16, "mask_sha256": hashlib.sha256(km.numpy().tobytes()).hexdigest()},
                "valid_mask.pt": {"rows": n_rows, "seq_len": 16, "mask_sha256": hashlib.sha256(vm.numpy().tobytes()).hexdigest()},
            },
        }
        (d / "manifest.json").write_text(json.dumps(man))

    tr_dir = tmp_path / "pb_train"
    va_dir = tmp_path / "pb_val"
    _mk_prebuilt(tr_dir, n_rows=12, base_rows=6, val_token=7)
    _mk_prebuilt(va_dir, n_rows=4, base_rows=4, val_token=9)
    tr_ids, tr_sm, _, va_ids, va_sm, _ = load_train_val_tokens(
        tmp_path, tr_dir, va_dir, train_rows=10, val_rows=4, seq_len=16,
    )
    assert tr_ids.shape[0] == 6  # restricted to base_rows=6, excluding 6 coverage rows!
    assert va_ids.shape[0] == 4 and int(va_ids[0, 0]) == 9  # honored explicit val_dir!

    # 5d. TeacherCache fingerprint invalidates on text or mask change
    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    (orig_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    fp1 = teacher_cache_fingerprint(orig_dir, tr_dir, va_dir, train_rows=6, val_rows=4, seq_len=16)
    fp2 = teacher_cache_fingerprint(orig_dir, tr_dir, va_dir, train_rows=6, val_rows=3, seq_len=16)
    assert fp1 != fp2
    cpath = tmp_path / "tcache.pt"
    torch.save({"meta": {"mask_semantics": "causal_next_token_v2", "fingerprint": fp1}}, cpath)
    assert teacher_cache_is_current(cpath, expected_fingerprint=fp1)
    assert not teacher_cache_is_current(cpath, expected_fingerprint=fp2)

    # 5e. eval_text._load_eval_tokens masks right-padding via valid_mask.pt on prebuilt dir!
    e_ids, e_full_m, e_score_m, e_info = _load_eval_tokens(
        [str(tr_dir)], orig_dir, max_rows=6, seq_len=16, kl_mask="off", score_tokens="all",
    )
    # valid_mask was True for [0..9] (10 tokens), so next-token valid positions are [0..8] (9 per row, NOT 15!)
    assert e_full_m.shape == (6, 15)
    assert int(e_full_m.sum().item()) == 6 * 9
    assert int(e_score_m.sum().item()) == 6 * 9
    assert not bool(e_full_m[:, 9:].any().item())


# ---------------------------------------------------------------------------
# 6. Astra P0/P1 adversarial tests (coverage pad, mid-slice crossing, reload,
#    looped app_n, reducer rank verify, eval mask corrupt, heal leakage, shards)
# ---------------------------------------------------------------------------
def test_p0_1_coverage_padding_and_extra_hin_in_place_cache_invalidation(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen2", "vocab_size": 1000}))

    src = tmp_path / "short_user.jsonl"
    src.write_text(
        "\n".join(json.dumps({"category": "chat", "text": f"user_doc_{i} " * 40}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    pad_src = tmp_path / "pad_default.jsonl"
    pad_src.write_text(
        "\n".join(json.dumps({"category": "code", "text": f"pad_doc_{i} " * 40}) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    hin_src = tmp_path / "hin.jsonl"
    hin_src.write_text(
        "\n".join(json.dumps({"category": "raw_anchor", "text": f"hin_v1_{i} " * 40}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_pad"
    res1 = text_ingest.ingest_calibration_text(
        [str(src)], model_dir, out_dir,
        rows=2, extra_coverage_rows=6, seq_len=32,
        extra_hin_specs=[str(hin_src)], extra_hin_rows=2,
        default_coverage_path=pad_src, tokenizer=_DummyTok(), seed=0,
    )
    assert res1["manifest"]["coverage_padded_rows"] > 0

    # In-place edit of extra_hin file must invalidate ingest cache!
    hin_src.write_text(
        "\n".join(json.dumps({"category": "raw_anchor", "text": f"hin_v2_CHANGED_{i} " * 40}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    res2 = text_ingest.ingest_calibration_text(
        [str(src)], model_dir, out_dir,
        rows=2, extra_coverage_rows=6, seq_len=32,
        extra_hin_specs=[str(hin_src)], extra_hin_rows=2,
        default_coverage_path=pad_src, tokenizer=_DummyTok(), seed=0,
    )
    assert not res2.get("resumed")
    assert res2["manifest"]["ingest_signature"] != res1["manifest"]["ingest_signature"]


def test_p0_2_3_4_capshard_mid_slice_crossing_reload_and_looped_app_n(tmp_path):
    from fitq.convert.capture import SpilledCalls, load_calls
    from fitq.convert.expert_tap_fast import ONLINE_GRAM_FORMAT
    from fitq.convert.runtime import capshard

    ex = _MiniExperts(E=2, D=8, I=6)
    torch.manual_seed(19)
    # Astra exact counterexample: Quota=5, Base=[4,1], CallA=[+1,+1], CallB=[+10,+3] -> serial MUST be [5,5] NOT [15,5]!
    x_base = torch.randn(5, 8)
    idx_base = torch.tensor([[0], [0], [0], [0], [1]], dtype=torch.long)
    wt_base = torch.ones(5, 1)

    x_a = torch.randn(2, 8) * 10.0
    idx_a = torch.tensor([[0], [1]], dtype=torch.long)
    wt_a = torch.ones(2, 1)

    x_b = torch.randn(13, 8) * 200.0
    idx_b = torch.tensor([[0]] * 10 + [[1]] * 3, dtype=torch.long)
    wt_b = torch.ones(13, 1)

    # Serial ground truth
    tap_ser = ExpertTap(ex, [0, 1])
    tap_ser.feed(x_base, idx_base, wt_base)
    tap_ser.feed(x_a, idx_a, wt_a, topup_quota=5)
    tap_ser.feed(x_b, idx_b, wt_b, topup_quota=5)
    res_ser = tap_ser.result()
    assert int(res_ser["n"][0]) == 5 and int(res_ser["n"][1]) == 5

    # Capshard online + mid-slice crossing -> must route slice to tail_calls and match serial!
    capd = tmp_path / "cap"
    sdir = capd / "s0"
    sdir.mkdir(parents=True)
    on_base = OnlineExpertTap(ex)
    on_base.feed_fallback(x_base, idx_base, wt_base)
    bg_meta = on_base.write_packed_bin(sdir / "base_gram.bin", dtype=torch.float32)

    on_pool = OnlineExpertTap(ex)
    on_pool.feed_fallback(x_a, idx_a, wt_a, topup_only=True)
    on_pool.feed_fallback(x_b, idx_b, wt_b, topup_only=True)
    pg_meta = on_pool.write_packed_bin(sdir / "pool_gram.bin", dtype=torch.float32)

    sp = SpilledCalls(sdir)
    sp.append((x_a, idx_a, wt_a))
    sp.append((x_b, idx_b, wt_b))
    sp.flush()

    part = {
        "slice": 0,
        "base_per_call": [torch.tensor([4, 1], dtype=torch.long)],
        "base_ntok": [5],
        "pool_per_call": [torch.tensor([1, 1], dtype=torch.long), torch.tensor([10, 3], dtype=torch.long)],
        "pool_ntok": [2, 13],
        "pool_calls": 2,
        "calls": {
            "format": ONLINE_GRAM_FORMAT,
            "dir": "s0",
            "base_gram": bg_meta,
            "pool_gram": pg_meta,
            "base_includes_pool": False,
            "pool_shards": list(sp.shards),
        },
    }
    recd_m = capshard.merge_routing([part], 2, stop_at=5)
    assert recd_m.keep == [2]
    assert int(recd_m.counts[0]) == 5 and int(recd_m.counts[1]) == 5

    merged = capshard.merge_calls([part], recd_m.keep, capd, stop_at=5)
    assert merged.has_tail_calls and merged.topup_quota == 5

    # P0-3: serialize & reload PrecomputedExpertGrams + SpilledCalls preserves topup_quota/topup_start
    idx_p = capd / "L000.calls.pt"
    merged.write_index(idx_p)
    reloaded = load_calls(idx_p)
    assert reloaded.topup_quota == 5 and reloaded.has_tail_calls

    tap_re = ExpertTap(ex, [0, 1])
    reloaded.load_into_tap(tap_re)
    for ci, (x, idx, w, *pw) in enumerate(reloaded.tail_calls):
        tap_re.feed(x, idx.long(), w, pw[0] if pw else None, call_idx=ci, topup_quota=reloaded.topup_quota)
    res_re = tap_re.result()
    assert int(res_re["n"][0]) == 5 and int(res_re["n"][1]) == 5
    assert torch.allclose(res_re["Hall"], res_ser["Hall"], atol=1e-5)
    assert torch.allclose(res_re["Ad"], res_ser["Ad"], atol=1e-5)
    assert torch.allclose(res_re["R"][0], res_ser["R"][0], atol=1e-3)
    assert torch.allclose(res_re["R"][1], res_ser["R"][1], atol=1e-3)

    # SpilledCalls write_index / load_calls preserves topup_start & topup_quota
    sp_idx = capd / "L001.calls.pt"
    sp.topup_start = 1
    sp.topup_quota = 5
    sp.write_index(sp_idx)
    sp_re = load_calls(sp_idx)
    assert sp_re.topup_start == 1 and sp_re.topup_quota == 5

    # P0-4: Looped MoE app 2 uses app_n (starts at 0 after load_state) instead of cumulative n=10!
    tap_app1 = ExpertTap(ex, [0, 1])
    tap_app1.feed(x_base, idx_base, wt_base)
    tap_app1.feed(x_base, idx_base, wt_base)
    st1 = tap_app1.save_state(include_hall=True)

    tap_app2 = ExpertTap(ex, [0, 1])
    tap_app2.load_state(st1)
    assert int(tap_app2.n[0]) == 8 and int(tap_app2.app_n[0]) == 0
    tap_app2.feed(x_base, idx_base, wt_base)              # app2 base: app_n=[4, 1], total n=[12, 3]
    tap_app2.feed(x_a, idx_a, wt_a, topup_quota=5)        # app2 topup: both < 5 -> app_n=[5, 2], total n=[13, 4]
    tap_app2.feed(x_b, idx_b, wt_b, topup_quota=5)        # expert 0 app_n==5 frozen; expert 1 gets +3 -> total n=[13, 7]
    res_app2 = tap_app2.result()
    assert int(res_app2["n"][0]) == 13 and int(res_app2["n"][1]) == 7


def test_p0_5_6_7_reducer_validation_eval_mask_corrupt_heal_leakage_and_fisher_merge(tmp_path):
    from fitq.budget.fisher_sens import FISHER_SHARD_SCHEMA, merge_fisher_shards
    from fitq.convert.hout_plan import HoutError
    from fitq.convert.hout_reduce import SharedHoutReducer
    from fitq.eval_text import EvalError

    # P0-5: SharedHoutReducer._validate_rank_metas rejects mismatched domain_weight_sha256
    ids = torch.ones((4, 8), dtype=torch.int64)
    km = torch.ones((4, 8), dtype=torch.bool)
    ds = torch.tensor([1.2, 1.2, 0.8, 0.8], dtype=torch.float32)
    red = SharedHoutReducer(
        out_dir=tmp_path / "hout_out", work_dir=tmp_path / "hout_w", stage_dir=tmp_path / "hout_s",
        n_ranks=2, n_chunks=1, ids=ids, text={"text_id": "t", "ids_sha256": "x", "rows": 4},
        seed=0, kl_mask=km, domain_scales=ds,
    )
    sig_w = red._base_sig()
    red_unw = SharedHoutReducer(
        out_dir=tmp_path / "hout_out2", work_dir=tmp_path / "hout_w2", stage_dir=tmp_path / "hout_s2",
        n_ranks=2, n_chunks=1, ids=ids, text={"text_id": "t", "ids_sha256": "x", "rows": 4},
        seed=0, kl_mask=km, domain_scales=None,
    )
    assert sig_w["domain_weight_sha256"] != red_unw._base_sig()["domain_weight_sha256"]

    from fitq.convert.sources import ids_sha256
    metas_bad = [
        {
            "row0": 0, "rows": 2, "seq_len": 8, "seed": 0, "builder": "fitq.convert.hout", "version": 2,
            "model": {"m": 1}, "rows_sha256": ids_sha256(ids[:2]),
            "kl_mask_sha256": kl_mask_sha256(km[:2]),
            "domain_weight_sha256": hout_domain_scales_sha256(ds[:2]),
        },
        {
            "row0": 2, "rows": 2, "seq_len": 8, "seed": 0, "builder": "fitq.convert.hout", "version": 2,
            "model": {"m": 1}, "rows_sha256": ids_sha256(ids[2:]),
            "kl_mask_sha256": kl_mask_sha256(km[2:]),
            "domain_weight_sha256": None,  # planted fault: unweighted rank 1!
        },
    ]
    with pytest.raises(HoutError, match="domain_weight_sha256"):
        red._validate_rank_metas(metas_bad)

    # P0-6: eval_text refuses corrupted valid_mask.pt outside selected max_rows prefix!
    d_corrupt = tmp_path / "eval_corrupt"
    d_corrupt.mkdir()
    toks = torch.full((4, 16), 5, dtype=torch.int64)
    vm = torch.ones((4, 16), dtype=torch.bool)
    km2 = torch.ones((4, 16), dtype=torch.bool)
    import hashlib
    torch.save(toks, d_corrupt / "tokens.pt")
    torch.save(vm, d_corrupt / "valid_mask.pt")
    torch.save(km2, d_corrupt / "kl_mask.pt")
    (d_corrupt / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "rows": 4, "seq_len": 16,
        "files": {
            "tokens.pt": {"rows": 4, "seq_len": 16, "ids_sha256": hashlib.sha256(toks.numpy().tobytes()).hexdigest()},
            "valid_mask.pt": {"rows": 4, "seq_len": 16, "mask_sha256": hashlib.sha256(vm.numpy().tobytes()).hexdigest()},
            "kl_mask.pt": {"rows": 4, "seq_len": 16, "mask_sha256": hashlib.sha256(km2.numpy().tobytes()).hexdigest()},
        },
    }))
    bad_vm = vm.clone()
    bad_vm[3, 15] = False  # row 3 is outside max_rows=2 prefix!
    torch.save(bad_vm, d_corrupt / "valid_mask.pt")
    with pytest.raises(EvalError, match="valid_mask.pt SHA-256 mismatch"):
        _load_eval_tokens([str(d_corrupt)], tmp_path, max_rows=2, seq_len=8, kl_mask="off", score_tokens="all")

    # P0-7: One-document JSONL corpus refuses loudly (never reuses val in train!), and cross-dir shared doc_id refuses!
    one_doc = tmp_path / "one.jsonl"
    one_doc.write_text(json.dumps({"category": "chat", "doc_id": "only", "text": "hello world " * 20}) + "\n")
    with pytest.raises(RuntimeError, match=">= 2 distinct documents"):
        prepare_train_val_splits(one_doc, None, tmp_path / "w_one", train_rows=4, val_rows=2, seed=0)

    def _mk_pb(d: Path, doc_ids: list[str], seq_l: int, tok_v: int):
        d.mkdir(parents=True, exist_ok=True)
        t = torch.full((len(doc_ids), seq_l), tok_v, dtype=torch.int64)
        m = torch.ones((len(doc_ids), seq_l), dtype=torch.bool)
        torch.save(t, d / "tokens.pt")
        torch.save(m, d / "kl_mask.pt")
        (d / "manifest.json").write_text(json.dumps({
            "format": "fitq-calib-ingest/1", "rows": len(doc_ids), "base_rows": len(doc_ids), "seq_len": seq_l,
            "row_categories": ["chat"] * len(doc_ids), "row_doc_ids": doc_ids,
            "files": {
                "tokens.pt": {"rows": len(doc_ids), "seq_len": seq_l, "ids_sha256": hashlib.sha256(t.numpy().tobytes()).hexdigest()},
                "kl_mask.pt": {"rows": len(doc_ids), "seq_len": seq_l, "mask_sha256": hashlib.sha256(m.numpy().tobytes()).hexdigest()},
            },
        }))

    pb_tr = tmp_path / "pb_tr"
    pb_va_leak = tmp_path / "pb_va_leak"
    pb_va_ok = tmp_path / "pb_va_ok"
    _mk_pb(pb_tr, ["doc_1", "doc_2"], seq_l=16, tok_v=3)
    _mk_pb(pb_va_leak, ["doc_2", "doc_3"], seq_l=16, tok_v=4)
    _mk_pb(pb_va_ok, ["doc_4", "doc_5"], seq_l=12, tok_v=5)  # narrower seq_len=12!
    with pytest.raises(RuntimeError, match="train/val leakage"):
        load_train_val_tokens(tmp_path, pb_tr, pb_va_leak, train_rows=2, val_rows=2, seq_len=16)
    tr_i, tr_m, _, va_i, va_m, _ = load_train_val_tokens(tmp_path, pb_tr, pb_va_ok, train_rows=2, val_rows=2, seq_len=16)
    assert tr_i.shape[1] == va_i.shape[1] == 16  # right-padded cleanly!
    assert not bool(va_m[:, 11:].any().item())   # padded tail masked False!

    # P1 Fisher shard merge: refuses incomplete global rows and preserves explicit eb_k0=0.0
    base_sh = {
        "schema": FISHER_SHARD_SCHEMA, "model": "m", "num_shards": 2, "ref_spec": "fq3_eq",
        "specs": ["fq3_eq"], "probes": 1, "seed": 0, "seq_len": 16, "n_layers": 1, "n_experts": 0,
        "unit_uids": ["u0"], "has_head": False, "within_layer_mode": "linear",
        "expert_accum_mode": "incoherent", "eb_k0": 0.0, "domains": ["chat"], "kl_mask": None,
        "row_domains": ["chat"], "row_scored_tokens": [10],
        "a_unit_by_spec": {"fq3_eq": {"u0": [[1.0]]}},
    }
    sh0 = tmp_path / "sh0.json"
    sh1 = tmp_path / "sh1.json"
    sh0.write_text(json.dumps({**base_sh, "shard": 0, "row_global_ids": [0]}))
    sh1.write_text(json.dumps({**base_sh, "shard": 1, "row_global_ids": [2]}))  # missing row 1!
    with pytest.raises(FisherSensitivityError, match="incomplete global row coverage"):
        merge_fisher_shards([sh0, sh1], tmp_path / "merged_bad")
    sh1.write_text(json.dumps({**base_sh, "shard": 1, "row_global_ids": [1]}))
    res_m = merge_fisher_shards([sh0, sh1], tmp_path / "merged_ok")
    assert res_m["document"]["eb_k0"] == 0.0

