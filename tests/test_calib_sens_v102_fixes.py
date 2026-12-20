# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests & planted-failure controls for v1.0.2 calibration, sensitivity, and H_out fixes."""
from __future__ import annotations

import gzip
import json
import random
from collections import Counter
import contextlib
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import probe_math, sens_clean
from fitq.budget.rules import WIDTH_ORDER
from fitq.convert import hout
from fitq.text import ingest
from fitq.text.kl_mask import (
    infer_kl_mask_from_tokens,
    kl_mask_sha256,
    kl_mask_to_hout_scale,
    select_chat_window_start,
    window_truncates_inside_think,
)
from fitq.text.schema import CANONICAL_V4_SUB_DOMAINS


class _ChatMLCharTok:
    """Deterministic character tokenizer with ChatML template for exact assistant-span & windowing tests."""

    eos_token_id = 3
    vocab_size = 256

    def apply_chat_template(
        self,
        msgs,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
        tools=None,
    ) -> str:
        parts = []
        for m in msgs:
            parts.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 200) for c in s]


# ---------------------------------------------------------------------------------------------------- Fix 2
def test_combine_domain_curves_zero_domain_does_not_distort_scales():
    """Zero curves in 1 of 2 domains do not distort dom_scales in _combine_domain_curves."""
    comb = probe_math._combine_domain_curves(
        {
            "d0": {"u1": {"4": 0.0, "2": 0.0}, "u2": {"4": 1.0, "2": 4.0}},
            "d1": {"u1": {"4": 1.0, "2": 4.0}, "u2": {"4": 1.0, "2": 4.0}},
        },
        ["u1", "u2"],
    )
    # dom_scales = {d0: 1.0, d1: 1.0}, global_scale = 1.0; u1 at "4": 0.3*1.0 + 0.7*0.5 = 0.65
    assert comb["u1"]["4"] == pytest.approx(0.65, rel=1e-6)


# ---------------------------------------------------------------------------------------------------- Fix 1
def test_ingest_kl_mask_generation_chat_windowing_eos_and_inference(tmp_path: Path):
    """ingest.py builds exact token-level kl_mask.pt (assistant-only chat, all-True raw, False on EOS,
    smart windowing past long system prompts), and infer_kl_mask_from_tokens handles prebuilt dirs."""
    tok = _ChatMLCharTok()
    # 1) Long system prompt (> seq_len=64) followed by a real assistant turn -> smart window shifts into assistant!
    long_sys = {
        "category": "long_context",
        "sub_domain": "long_agentic_swe",
        "messages": [
            {"role": "system", "content": "S" * 120},
            {"role": "user", "content": "U" * 20},
            {"role": "assistant", "content": "A" * 40},
        ],
    }
    raw_doc = {"category": "code", "sub_domain": "code_gen", "text": "R" * 90}
    short_chat = {
        "category": "chat",
        "sub_domain": "chat_general",
        "messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "B"},
        ],
    }
    no_asst_chat = {
        "category": "chat",
        "sub_domain": "constraints",
        "messages": [{"role": "system", "content": "P" * 90}],
    }
    p = tmp_path / "mix.jsonl"
    p.write_text(
        "\n".join(json.dumps(r) for r in [long_sys, raw_doc, short_chat, short_chat, short_chat, no_asst_chat]) + "\n",
        encoding="utf-8",
    )

    out = tmp_path / "calib_out"
    res = ingest.ingest_calibration_text([str(p)], tmp_path, out, rows=4, seq_len=80, pack_mode="single-doc", target_tokens=0, tokenizer=tok, seed=0)
    man = res["manifest"]
    assert (out / "kl_mask.pt").is_file()
    assert "kl_mask.pt" in man["files"]
    assert 0.0 < man["kl_scored_fraction"] < 1.0

    ids = torch.load(out / "tokens.pt", weights_only=True)
    km = torch.load(out / "kl_mask.pt", weights_only=True)
    assert km.dtype == torch.bool and km.shape == ids.shape == (4, 80)

    for r in range(4):
        cat = man["row_categories"][r]
        sd = man["row_sub_domains"][r]
        row_ids = ids[r].tolist()
        row_m = km[r].tolist()
        if cat == "code":
            # Raw non-chat doc excludes the first 64 burn-in tokens and scores the remaining 16!
            assert row_m[:64] == [False] * 64 and row_m[64:] == [True] * 16, (
                f"raw non-chat doc must apply default 64-token burn-in, got sum={sum(row_m)}"
            )
        elif sd == "long_agentic_swe":
            # Smart windowing MUST have shifted past the 120-char system prompt to include the 'A'*40 assistant turn!
            a_tok = 10 + (ord("A") % 200)
            s_tok = 10 + (ord("S") % 200)
            u_tok = 10 + (ord("U") % 200)
            assert a_tok in row_ids, "long system-prompt chat doc was not windowed into assistant turn!"
            assert u_tok in row_ids, "window should retain preceding prompt context too"
            assert sum(row_m) >= 40
            # System/user prompt tokens must be False, assistant 'A' tokens must be True!
            assert all(not m for t, m in zip(row_ids, row_m) if t in (s_tok, u_tok))
            assert all(m for t, m in zip(row_ids, row_m) if t == a_tok)
        elif sd == "constraints":
            # Prompt-only chat doc (0 assistant turns) MUST be all-False (never silently all-True!)
            assert not any(row_m)
        elif sd == "chat_general":
            # Single-doc short chat rows: padded tail is False, assistant tokens are True!
            assert any(row_m)
            assert not all(row_m)

    # 2) Fallback _infer_kl_mask_from_tokens on prebuilt tokens without kl_mask.pt
    inferred = infer_kl_mask_from_tokens(ids, tok)
    assert inferred is not None and inferred.shape == ids.shape
    for r in range(4):
        if man["row_categories"][r] == "code":
            assert not bool(inferred[r, :64].any()) and bool(inferred[r, 64:].all())
        elif man["row_sub_domains"][r] == "constraints":
            assert not bool(inferred[r].any())
        else:
            assert bool(inferred[r].any()) and not bool(inferred[r].all())
    # Legacy parity with raw_burn_in=0 scores all tokens on raw rows
    inferred_noburn = infer_kl_mask_from_tokens(ids, tok, raw_burn_in=0)
    assert inferred_noburn is not None
    for r in range(4):
        if man["row_categories"][r] == "code":
            assert bool(inferred_noburn[r].all())


def test_window_selection_with_kl_mask(tmp_path: Path):
    """Smart sensitivity row & window selection prefers assistant-scored rows and shifts windows around them."""
    # Smart sensitivity row & window selection (2048 -> 1024 style: 64 -> 32)
    cdir = tmp_path / "prebuilt_sens"
    cdir.mkdir()
    ids_p = torch.arange(4 * 64, dtype=torch.int64).reshape(4, 64)
    km_p = torch.zeros((4, 64), dtype=torch.bool)
    km_p[1, 40:60] = True
    km_p[2, :] = True
    torch.save(ids_p, cdir / "tokens.pt")
    torch.save(km_p, cdir / "kl_mask.pt")
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "rows": 4, "base_rows": 4, "seq_len": 64,
        "row_categories": ["agentic", "agentic", "code", "code"],
    }), encoding="utf-8")

    sel_ids, sel_doms, chosen, _, _, _, sel_km, km_src = sens_clean._load_calib_tokens_stratified_plan(
        cdir, max_rows=2, max_tokens=32, return_kl_mask=True,
    )
    assert km_src == "file"
    assert chosen == [1, 2], f"expected valid kl_mask rows [1, 2], got {chosen}"
    assert sel_km is not None and sel_km.shape == (2, 32)
    assert int(sel_km[0].sum().item()) == 16
    assert int(sel_ids[0, 0].item()) == 64 + 24


# ---------------------------------------------------------------------------------------------------- Fix 4
def test_pack_category_sub_domain_stratification_never_starves_short_sub_domains(tmp_path: Path):
    """Mixed long (>= seq_len) and short (< seq_len) sub-domains in one category stay evenly balanced
    across base_rows and extra_coverage_rows so code_edit / json_schema / constraints are NEVER starved to 0."""
    tok = _ChatMLCharTok()
    recs = []
    # 20 long code_gen docs (>= seq_len=32) + 40 short code_edit docs (12 chars < 32) across 2 languages!
    for i in range(20):
        recs.append({"category": "code", "sub_domain": "code_gen", "sub_lang": ("python" if i % 2 == 0 else "rust"), "text": "G" * 48})
    for i in range(40):
        recs.append({"category": "code", "sub_domain": "code_edit", "sub_lang": ("python" if i % 2 == 0 else "rust"), "text": "E" * 12})

    # 1) Direct _pack_category_rows_with_masks check (single-doc equalizes active tokens, giving short code_edit >= 5 rows)
    rows, _masks, unb_flags, metas, _rlens = ingest._pack_category_rows_with_masks(
        [r["text"] for r in recs], tok, seq_len=32, rng=random.Random(0),
        max_rows=10, sub_domains=[r["sub_domain"] for r in recs], sub_langs=[r["sub_lang"] for r in recs],
    )
    assert len(rows) == 10
    sd_counts = Counter(m[0] for m in metas)
    assert sd_counts["code_edit"] >= 5 and sd_counts["code_gen"] >= 3, f"sub_domain starved: {sd_counts}"
    assert sum(1 for u in unb_flags if u) == 10

    # 2) Full ingest_calibration_text check across base_rows (4) + extra_coverage_rows (6)
    p = tmp_path / "code_mix.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    res = ingest.ingest_calibration_text(
        [str(p)], tmp_path, tmp_path / "out_sd", rows=4, extra_coverage_rows=6, seq_len=32,
        tokenizer=tok, seed=0, pack_mode="single-doc", target_tokens=0,
    )
    man = res["manifest"]
    base_sds = Counter(man["row_sub_domains"][:4])
    extra_sds = Counter(man["row_sub_domains"][4:])
    assert base_sds["code_gen"] >= 1 and base_sds["code_edit"] >= 1
    assert extra_sds["code_gen"] >= 1 and extra_sds["code_edit"] >= 1
    assert set(man["row_sub_langs"]) == {"python", "rust"}


# ---------------------------------------------------------------------------------------------------- Fix 3 & Fix 6
def test_bundled_corpora_canonical_category_sub_domain_consistency():
    """All 3 bundled corpora (v5 calib, eval, and self_calib_seeds) match default_corpora_manifest.json exactly,
    with canonical v5 domains and valid sub-domain mapping."""
    from fitq.text.schema import CANONICAL_V5_CHAT_DOMAINS, CANONICAL_V5_DOMAINS, CANONICAL_V5_SEED_SUB_DOMAINS

    text_dir = ingest.DEFAULT_CALIB_PATH.parent
    man = json.loads((text_dir / "default_corpora_manifest.json").read_text(encoding="utf-8"))
    sd_to_dom_v5_seeds = {sd: dom for dom, sds in CANONICAL_V5_SEED_SUB_DOMAINS.items() for sd in sds}

    for sec, fname in (
        ("calib", "default_calib.jsonl.gz"),
        ("eval", "default_eval.jsonl.gz"),
        ("self_calib_seeds", "self_calib_seeds.jsonl.gz"),
    ):
        cats: Counter[str] = Counter()
        sds: Counter[str] = Counter()
        with gzip.open(text_dir / fname, "rt", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                cat, sd = obj["category"], obj.get("sub_domain")
                cats[cat] += 1
                if sd:
                    sds[sd] += 1
                    if sec == "self_calib_seeds":
                        assert sd_to_dom_v5_seeds.get(sd) == cat, f"{fname}: misfiled ({cat!r}, {sd!r})"
        assert dict(cats) == man[sec]["records_by_domain"], f"{fname} domain count mismatch"
        assert dict(sorted(sds.items())) == man[sec]["records_by_sub_domain"], f"{fname} sub_domain mismatch"

    assert set(man["calib"]["records_by_domain"].keys()) == set(CANONICAL_V5_DOMAINS)
    assert set(man["eval"]["records_by_domain"].keys()) == set(CANONICAL_V5_DOMAINS)
    assert set(man["self_calib_seeds"]["records_by_domain"].keys()) == set(CANONICAL_V5_CHAT_DOMAINS)
    assert man["calib"]["records_by_domain"]["agentic"] == 491
    assert man["calib"]["records_by_domain"]["prose"] == 123
    assert "multilingual" not in man["calib"]["records_by_domain"]
    assert "long_context" not in man["self_calib_seeds"]["records_by_domain"]
    assert man["self_calib_seeds"]["records_by_split"] == {"self_calib_v5": 1750, "self_eval_v5": 200}
    assert man["self_calib_seeds"]["records_by_sub_domain"]["code_debug_recovery"] == 88
    assert man["self_calib_seeds"]["records_by_sub_domain"]["sql_debug_recovery"] == 60
    assert man["self_calib_seeds"]["records_by_sub_domain"]["yaml_config"] == 66
    assert "ODC-BY-1.0" not in man["self_calib_seeds"]["licenses"]


# ---------------------------------------------------------------------------------------------------- Fix 5
def test_hout_kl_mask_sampled_grad_planted_control_and_resume_signature(tmp_path: Path):
    """hout.sampled_grad with kl_mask_to_hout_scale emits exact 0.0 gradient on prompt positions,
    exact non-zero gradient on assistant positions, falls back safely on all-False rows, and
    hout.build records kl_mask_sha256 in signature/manifest (refusing masked/unmasked mismatch!)."""
    torch.manual_seed(11)
    N, S, V, D = 2, 10, 16, 8
    logits = torch.randn(S, V)

    # Row 0: assistant tokens at [5, 8) -> predicted by positions t in [4, 7)!
    # Row 1: all-False -> exact 0.0 gradient (no silent prompt fallback!) + explicit warning.
    km = torch.zeros((N, S), dtype=torch.bool)
    km[0, 5:8] = True
    with pytest.warns(UserWarning, match="0 scored tokens"):
        sc = kl_mask_to_hout_scale(km)
    assert sc[0].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert sc[1].tolist() == [0.0] * S

    g_masked, _ = hout.sampled_grad(logits, gen_seed=123, scale=sc[0])
    g_unmasked, _ = hout.sampled_grad(logits, gen_seed=123, scale=None)
    # Planted control: EXACT 0.0 on masked-out prompt positions [0..3] and [7..9]!
    assert float(g_masked[:4].abs().max().item()) == 0.0
    assert float(g_masked[7:].abs().max().item()) == 0.0
    # Assistant prediction positions [4..6] MUST match unmasked gradient bit-for-bit!
    assert torch.equal(g_masked[4:7], g_unmasked[4:7])
    assert float(g_masked[4:7].abs().max().item()) > 0.0

    # End-to-end tiny hout.build with kl_mask vs without kl_mask + resume signature mismatch guard!
    class _TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(D, D, bias=False)

        def forward(self, x):
            return x + self.lin(x) * 0.1

    dim = D

    class _TinyArch:
        model_type = "tiny"
        n_layers = 1
        D = dim
        W = dim
        dev = torch.device("cpu")
        dtype = torch.float32
        has_mtp = False
        schedule = [(0, 0)]
        st = type("_St", (), {"code_file": "families/__init__.py", "arch": {}})()

        def __init__(self):
            torch.manual_seed(99)
            self._emb = nn.Embedding(V, D)
            self._head = torch.randn(V, D) * 0.2
            self._layer = _TinyLayer()

        def identity(self):
            return {"model": "tiny"}

        def embed(self, ids):
            return self._emb(ids)

        def read_layer(self, l):
            return {k: v.detach().clone() for k, v in self._layer.state_dict().items()}

        def build_layer(self, l, raw=None):
            m = _TinyLayer()
            m.load_state_dict(raw if raw is not None else self._layer.state_dict())
            return m

        def experts(self, mod):
            return None

        def run_layer(self, mod, l, x, ids):
            return mod(x)

        def ple_cache(self, seq, ids):
            return contextlib.nullcontext()

        def final(self, x):
            return x

        def head_weight(self):
            return self._head

        def logits(self, h, w):
            return h @ w.T

    ids = torch.randint(0, V, (N, S), dtype=torch.int64)
    text_rec = {"text_id": "t_km", "ids_sha256": hout.ids_sha256(ids), "rows": N}
    out_m = tmp_path / "hout_masked"
    out_u = tmp_path / "hout_unmasked"
    arch = _TinyArch()
    hout.build(arch, ids, out_m, seed=0, text=text_rec, kl_mask=km, log=lambda _: None)
    hout.build(arch, ids, out_u, seed=0, text=text_rec, kl_mask=None, log=lambda _: None)

    man_m = json.loads((out_m / "manifest.json").read_text())
    man_u = json.loads((out_u / "manifest.json").read_text())
    assert man_m["kl_mask_sha256"] == kl_mask_sha256(km)
    assert "kl_mask_sha256" not in man_u
    h_m = torch.load(out_m / "layer000.pt", map_location="cpu", weights_only=True)["dense"]["lin"]
    h_u = torch.load(out_u / "layer000.pt", map_location="cpu", weights_only=True)["dense"]["lin"]
    assert not torch.allclose(h_m, h_u), "masked H_out must differ from unmasked H_out"

    # Planted control: reusing masked output dir with kl_mask=None MUST refuse cleanly!
    with pytest.raises(hout.HoutError, match="kl_mask_sha256"):
        hout.build(arch, ids, out_m, seed=0, text=text_rec, kl_mask=None, log=lambda _: None)

    # Multiplicative composition with posw["sqrt"]
    out_mp = tmp_path / "hout_masked_posw"
    posw_obj = {"sqrt": torch.full((N, S), 2.0, dtype=torch.float32), "rec": {"kind": "const", "val": 4.0}}
    hout.build(arch, ids, out_mp, seed=0, text=text_rec, posw=posw_obj, kl_mask=km, log=lambda _: None)
    h_mp = torch.load(out_mp / "layer000.pt", map_location="cpu", weights_only=True)["dense"]["lin"]
    # Scaling grad by 2x scales H_out = sum(g g^T) by 4x!
    assert torch.allclose(h_mp, h_m * 4.0, rtol=1e-5, atol=1e-6)
    man_mp = json.loads((out_mp / "manifest.json").read_text())
    assert man_mp["kl_mask_sha256"] == kl_mask_sha256(km)
    assert man_mp["position_weights"] == posw_obj["rec"]


# ---------------------------------------------------------------------------------------------------- EXT-10 Indexer
def test_standalone_sparse_indexer_pinned_plain8_while_grouped_qwen4_stays_attn():
    """Standalone sparse-attention indexers (DeepSeek-V4.1 / GLM-5.3-Flash indexer.wq_b / wk) are
    pinned to plain8 even under --prefer-speed and zero sensitivity, while Qwen4's engine-grouped
    attn_in ([q_proj, k_proj, v_proj, index_qk_proj]) stays role='attn'."""
    from fitq.budget import automap, rules

    assert "indexer" in rules.PLAIN8_PINNED_ROLES
    assert rules.allowed_widths_for_unit(
        "indexer", 0, 40, is_moe=True, alloc="sensitivity"
    ) == ("8",)
    assert rules.allowed_widths_for_unit(
        "indexer", 5, 40, is_moe=True, alloc="fast"
    ) == ("8",)
    assert rules.allowed_widths_for_unit(
        "indexer", 5, 40, is_moe=False, alloc="sensitivity"
    ) == ("8",)
    assert automap._map_settings_role("indexer") == "indexer"
    assert automap._fallback_classify("model.layers.3.self_attn.indexer.wq_b.weight") == ("indexer", "packed")

    # Precedence inside mixed engine_group (Qwen4 attn_in: q/k/v + index_qk_proj): attn > indexer
    assert automap.ROLE_IMPORTANCE_MOE["attn"] > automap.ROLE_IMPORTANCE_MOE["indexer"]
    assert automap.ROLE_IMPORTANCE_DENSE["attn"] > automap.ROLE_IMPORTANCE_DENSE["indexer"]
    mixed_roles = ["attn", "attn", "attn", "indexer"]
    assert max(mixed_roles, key=lambda r: automap.ROLE_IMPORTANCE_MOE.get(r, 1.0)) == "attn"
    standalone_roles = ["indexer", "indexer"]
    assert max(standalone_roles, key=lambda r: automap.ROLE_IMPORTANCE_MOE.get(r, 1.0)) == "indexer"


# ---------------------------------------------------------------------------------------------------- Audit #1 & #2 P0s
def test_cross_family_kl_mask_inference_windowing_and_fallback_spans():
    """Verify Audit #1 P0-2/P0-3/P1-2/P1-3:
    1) Inkling-2, GLM-5.3 (<|observation|>), Mistral, and Llama-3 BPE false-match guard in infer_kl_mask_from_tokens.
    2) Multi-turn fallback assistant-span locator preserves turns when next user msg appears earlier AND scores full
       non-Qwen tool-call arguments.
    3) select_chat_window_start rescues short-Turn-1 + huge-observation + long-Turn-2 docs.
    """
    from fitq.text.kl_mask import locate_fallback_assistant_span

    class _SpecialTok:
        def __init__(self, specials: list[str]):
            self.all_special_tokens = list(specials)
            self.added_tokens_encoder = {s: 1000 + i for i, s in enumerate(specials)}

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            out: list[int] = []
            i = 0
            keys = sorted(self.added_tokens_encoder.keys(), key=len, reverse=True)
            while i < len(s):
                matched = False
                for k in keys:
                    if s.startswith(k, i):
                        out.append(self.added_tokens_encoder[k])
                        i += len(k)
                        matched = True
                        break
                if not matched:
                    out.append(10 + (ord(s[i]) % 200))
                    i += 1
            return out

    # 1a) Inkling-2 chat markers mask user/system/tool to False and model reply to True
    ink_tok = _SpecialTok([
        "<|message_system|>", "<|message_user|>", "<|message_model|>",
        "<|message_tool|>", "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>",
    ])
    ink_str = "<|message_user|>ask<|end_message|><|message_model|>ANSWER<|content_model_end_sampling|><|message_tool|>obs"
    ink_ids = torch.tensor([ink_tok.encode(ink_str)], dtype=torch.long)
    ink_m = infer_kl_mask_from_tokens(ink_ids, ink_tok)
    assert ink_m is not None
    assert not bool(ink_m[0, 0])  # <|message_user|>
    assert not bool(ink_m[0, -1])  # trailing tool obs
    assert int(ink_m.sum()) == len("ANSWER") + 1  # ANSWER + end_sampling

    # 1b) GLM-5.3 <|observation|> closes assistant turn so tool output is False
    glm_tok = _SpecialTok(["<|user|>", "<|assistant|>", "<|observation|>"])
    glm_str = "<|user|>q<|assistant|>CALL<|observation|>TOOL_OUT<|assistant|>FINAL"
    glm_ids = torch.tensor([glm_tok.encode(glm_str)], dtype=torch.long)
    glm_m = infer_kl_mask_from_tokens(glm_ids, glm_tok)
    assert glm_m is not None
    assert int(glm_m.sum()) == len("CALL") + len("FINAL")

    # 1c) Llama-3 row mentioning literal "<|im_start|>" does NOT false-match ChatML
    llama_tok = _SpecialTok(["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"])
    llama_str = "<|start_header_id|>user<|end_header_id|>explain <|im_start|><|eot_id|><|start_header_id|>assistant<|end_header_id|>OK!<|eot_id|>"
    llama_ids = torch.tensor([llama_tok.encode(llama_str)], dtype=torch.long)
    llama_m = infer_kl_mask_from_tokens(llama_ids, llama_tok)
    assert llama_m is not None
    assert int(llama_m.sum()) == len("OK!") + 1  # OK! + <|eot_id|>

    # 2) Fallback span locator: short next user msg ("300") appearing earlier never drops current turn,
    #    and DeepSeek tool-call arguments stay fully inside span.
    msgs = [
        {"role": "user", "content": "price is 300 dollars"},
        {"role": "assistant", "content": "calling", "tool_calls": [{"function": {"name": "calc"}}]},
        {"role": "user", "content": "300"},
    ]
    full_s = "U: price is 300 dollars\nA: calling <｜tool▁calls▁begin｜>calc({'x': 12345})<｜tool▁calls▁end｜>\nU: 300"
    cs, ce = locate_fallback_assistant_span(
        full_s, msgs, 1, 0, rc="", rc_s="", content="calling", content_s="calling", has_tc=True, tc_anchor="calc"
    )
    assert cs is not None and ce is not None
    span_txt = full_s[cs:ce]
    assert "calling" in span_txt and "12345" in span_txt and "<｜tool▁calls▁end｜>" in span_txt

    # 3) Short Turn-1 tool call + huge observation + long Turn-2 rescues Turn-2 window
    m_list = [False] * 40 + [True] * 20 + [False] * 300 + [True] * 200
    st = select_chat_window_start(m_list, seq_len=256)
    assert sum(1 for v in m_list[st : st + 256] if v) >= 150


def test_deepseek_v41_16k_unoffset_topk_carry_and_p0_guards(tmp_path: Path):
    """Verify Audit #1 P0-1 (DeepSeek-V4.1 16K carry encoding), Audit #2 P0-2 (ingest CLI),
    P0-4 (merge_shards kl_mask_sha256 guard), and P0-5 (hinv_chol out_dtype=fp32)."""
    from fitq.convert.families.deepseek_v41 import _decode_topk_pair, _encode_topk_pair
    from fitq.convert.rounding import hinv_chol

    # 1) DeepSeek-V4.1 un-offset compressed indices at seqlen=16384 (comp_len=4096) encode/decode bit-exact!
    comp_idxs = torch.tensor([[[0, 100, 4095, -1]]], dtype=torch.int32)
    lo, hi = _encode_topk_pair(comp_idxs, 4, torch.bfloat16)
    dec = _decode_topk_pair(lo, hi, 4)
    assert torch.equal(dec, comp_idxs)
    # Applying +kv_offset=16384 AFTER decoding yields exact attention indices without 14-bit overflow
    attn_idxs = torch.where(dec >= 0, dec + 16384, dec)
    assert attn_idxs.tolist() == [[[16384, 16484, 20479, -1]]]

    # 2) fitq.text.ingest exposes callable main() CLI
    assert callable(getattr(ingest, "main", None))
    with pytest.raises(SystemExit) as exc:
        ingest.main(["--help"])
    assert exc.value.code == 0

    # 3) hinv_chol supports out_dtype=torch.float32 cleanly
    A = torch.eye(8, dtype=torch.float64) * 4.0
    U32 = hinv_chol(A, "test", out_dtype=torch.float32)
    assert U32.dtype == torch.float32
    assert torch.allclose(U32, torch.eye(8, dtype=torch.float32) * 0.5, atol=1e-6)


# ---------------------------------------------------------------------------------------------------- Think-Truncation Demotion
def test_think_truncation_demotion_and_planted_control(tmp_path: Path, monkeypatch):
    """window_truncates_inside_think + ingest.py deferred_think_overflow demote cut-off <think> essays
    behind intact complete docs so every core row starts cleanly at token 0 with question + answer intact."""

    class _ThinkSpecialTok:
        eos_token_id = 3
        vocab_size = 2048
        THINK_OPEN = 1500
        THINK_CLOSE = 1501
        CUSTOM_OPEN = 1502
        CUSTOM_CLOSE = 1503

        def apply_chat_template(
            self,
            msgs,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
            tools=None,
        ) -> str:
            parts = []
            for m in msgs:
                body = m.get("content", "")
                if m.get("reasoning_content"):
                    body = f"<think>{m['reasoning_content']}</think>{body}"
                parts.append(f"<|im_start|>{m['role']}\n{body}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
            return "".join(parts)

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            out: list[int] = []
            i = 0
            specials = (
                ("<think>", self.THINK_OPEN),
                ("</think>", self.THINK_CLOSE),
                ("<custom_think>", self.CUSTOM_OPEN),
                ("</custom_think>", self.CUSTOM_CLOSE),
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

    tok = _ThinkSpecialTok()
    seq_len = 512

    # 1) Unit checks on window_truncates_inside_think (list & torch.Tensor)
    # 1a. Unclosed <think> inside seq_len window -> True (must demote!)
    w_unclosed = [20] * 60 + [tok.THINK_OPEN] + [30] * (seq_len - 61)
    m_unclosed = [False] * 60 + [True] * (seq_len - 60)
    assert window_truncates_inside_think(w_unclosed, m_unclosed, tok) is True
    assert window_truncates_inside_think(torch.tensor(w_unclosed), torch.tensor(m_unclosed), tok) is True

    # 1a-ii. Qwen3/Qwen4 template boundary: <think>\n emitted in add_generation_prompt (unmasked) right before assistant tokens!
    m_genprompt_boundary = [False] * 62 + [True] * (seq_len - 62)
    assert window_truncates_inside_think(w_unclosed, m_genprompt_boundary, tok) is True

    # 1b. Closed </think> but < 32 masked answer tokens left before cutoff -> True (must demote!)
    w_barely = [20] * 60 + [tok.THINK_OPEN] + [30] * (seq_len - 70) + [tok.THINK_CLOSE] + [40] * 8
    m_barely = [False] * 60 + [True] * (seq_len - 60)
    assert window_truncates_inside_think(w_barely, m_barely, tok) is True

    # 1c. Closed </think> with >= 32 masked final-answer tokens intact -> False (keep!)
    w_complete = [20] * 60 + [tok.THINK_OPEN] + [30] * 150 + [tok.THINK_CLOSE] + [40] * (seq_len - 212)
    m_complete = [False] * 60 + [True] * (seq_len - 60)
    assert window_truncates_inside_think(w_complete, m_complete, tok) is False

    # 1d. Non-thinking chat doc & <think> inside unmasked user prompt -> False!
    w_nothink = [20] * 60 + [40] * (seq_len - 60)
    assert window_truncates_inside_think(w_nothink, m_complete, tok) is False
    w_prompt_think = [20] * 10 + [tok.THINK_OPEN] + [20] * 49 + [40] * (seq_len - 60)
    assert window_truncates_inside_think(w_prompt_think, m_complete, tok) is False

    # 1e. Custom think_start/think_end from st.chat
    st_custom = type("_St", (), {"chat": {"think_start": "<custom_think>", "think_end": "</custom_think>"}})()
    w_cust = [20] * 60 + [tok.CUSTOM_OPEN] + [30] * (seq_len - 61)
    assert window_truncates_inside_think(w_cust, m_unclosed, tok, st=st_custom) is True

    # 1f. select_chat_window_start NEVER jumps past a normal user prompt to chase </think>
    long_doc_mask = [False] * 100 + [True] * 2900
    assert select_chat_window_start(long_doc_mask, 2048) == 0

    # 2) End-to-end ingest demotion + planted-fault RED control:
    #    3 overflow <think> docs (n_tok > 512, cut off mid-<think>) + 3 intact shorter complete docs (n_tok ~ 280)
    #    Requesting rows=1 @ seq_len=512 MUST select the intact complete docs (starting from token 0 with Q + </think> + A)
    #    and demote the 3 overflow <think> docs!
    recs = [
        {
            "category": "stem",
            "sub_domain": "stem_math",
            "messages": [
                {"role": "user", "content": f"Overflow question {i}: " + ("Q" * 30)},
                {"role": "assistant", "reasoning_content": "T" * 600, "content": "FINAL_OVERFLOW_ANS"},
            ],
        }
        for i in range(3)
    ] + [
        {
            "category": "stem",
            "sub_domain": "stem_math",
            "messages": [
                {"role": "user", "content": f"Clean question {i}: " + ("U" * 30)},
                {"role": "assistant", "reasoning_content": "R" * 80, "content": "C" * 160},
            ],
        }
        for i in range(3)
    ]
    p = tmp_path / "mixed_think_overflow.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    # Fixed ingest: demotes all 3 overflow <think> docs and picks all 3 intact complete docs!
    out_fixed = tmp_path / "ing_fixed"
    ingest.ingest_calibration_text([str(p)], tmp_path, out_fixed, rows=3, seq_len=512, pack_mode="single-doc", target_tokens=0, tokenizer=tok, seed=0)
    rows_fixed = torch.load(out_fixed / "tokens.pt", weights_only=True).tolist()
    c_tok = 10 + (ord("C") % 200)
    u_tok = 10 + (ord("U") % 200)
    assert len(rows_fixed) == 3
    for row_fixed in rows_fixed:
        assert tok.THINK_CLOSE in row_fixed, "selected row must contain closing </think>"
        assert row_fixed.count(u_tok) >= 30, "selected row must keep intact user question from token 0"
        assert row_fixed.count(c_tok) >= 160, "selected row must contain intact final answer"

    # Planted-fault RED control: disabling window_truncates_inside_think causes ingest to admit cut-off <think> docs!
    monkeypatch.setattr(ingest, "window_truncates_inside_think", lambda *a, **kw: False)
    out_fault = tmp_path / "ing_planted_fault"
    ingest.ingest_calibration_text([str(p)], tmp_path, out_fault, rows=3, seq_len=512, pack_mode="single-doc", target_tokens=0, tokenizer=tok, seed=0)
    rows_fault = torch.load(out_fault / "tokens.pt", weights_only=True).tolist()
    assert any(tok.THINK_OPEN in r and tok.THINK_CLOSE not in r for r in rows_fault), (
        "planted fault control: without demotion, overflow <think> docs must enter first_unbroken and truncate!"
    )
    monkeypatch.undo()

    # 3) Last-resort fallback: if a domain ONLY has overflow <think> docs (e.g. long_context), ingest still fills rows
    p_only = tmp_path / "only_overflow.jsonl"
    p_only.write_text("\n".join(json.dumps(r) for r in recs[:2]) + "\n", encoding="utf-8")
    out_fb = tmp_path / "ing_overflow_fallback"
    ingest.ingest_calibration_text([str(p_only)], tmp_path, out_fb, rows=1, seq_len=512, pack_mode="single-doc", target_tokens=0, tokenizer=tok, seed=0)
    ids_fb = torch.load(out_fb / "tokens.pt", weights_only=True)
    assert ids_fb.shape == (1, 512)


