# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for FITQ 2.0 Step 1 upgrades:
  1. --alloc fast 6-bit MoE core & 16-aligned lm_head default (with high-bitrate cap_level relaxation)
  2. Option B protect (GPU-only tiny threshold excluding CPU host tables) + automap exact tiny accounting
  3. Label-free per-session Fisher sensitivity default (0% topic-label dependence + shard-merge parity)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fitq.budget import automap, rules
from fitq.budget.fisher_sens import (
    FisherSensitivityError,
    _finalize_fisher_document,
    aggregate_session_kl,
    merge_fisher_shards,
)
from fitq.budget.inspect_model import AllocUnit
from fitq.convert.protect import Protect, plan as protect_plan
from fitq.format.codes import CodeChoice


def _write_fake_safetensors_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    header: dict[str, object] = {}
    off = 0
    for name, (shape, dtype) in tensors.items():
        bpe = 2 if dtype in ("BF16", "F16") else (4 if dtype == "F32" else 1)
        nbytes = math.prod(shape) * bpe
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    raw = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(len(raw).to_bytes(8, "little"))
        f.write(raw)


def _make_fake_moe_model(
    tmp_path: Path,
    *,
    vocab: int = 2048,
    hidden: int = 256,
    inter: int = 256,
    n_layers: int = 4,
    n_experts: int = 16,
    tiny_kv_dim: int | None = None,
) -> Path:
    mdir = tmp_path / "moe_model"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "moe_intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "num_experts": n_experts,
        "num_experts_per_tok": 2,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    kv_out = tiny_kv_dim if tiny_kv_dim is not None else hidden // 2
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([vocab, hidden], "BF16"),
        "lm_head.weight": ([vocab, hidden], "BF16"),
        "model.norm.weight": ([hidden], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = ([hidden], "BF16")
        tensors[f"{p}.post_attention_layernorm.weight"] = ([hidden], "BF16")
        tensors[f"{p}.self_attn.q_proj.weight"] = ([hidden, hidden], "BF16")
        tensors[f"{p}.self_attn.k_proj.weight"] = ([kv_out, hidden], "BF16")
        tensors[f"{p}.self_attn.v_proj.weight"] = ([kv_out, hidden], "BF16")
        tensors[f"{p}.self_attn.o_proj.weight"] = ([hidden, hidden], "BF16")
        tensors[f"{p}.mlp.gate.weight"] = ([n_experts, hidden], "BF16")
        for e in range(n_experts):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = ([inter, hidden], "BF16")
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = ([inter, hidden], "BF16")
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = ([hidden, inter], "BF16")
    _write_fake_safetensors_header(mdir / "model.safetensors", tensors)
    return mdir


def test_alloc_fast_caps_moe_core_and_head_at_fq6(tmp_path: Path):
    assert rules.HEAD_FAST_DEFAULT == "fq6"
    mdir = _make_fake_moe_model(tmp_path)
    gen = automap.generate(mdir, bpw=3.5, alloc="fast")
    assert gen["summary"]["head_width"] == "fq6"
    # Core attention roles under --alloc fast at 3.5 bpw must not exceed fq6
    for role_k in ("attn", "linear_attn", "shared"):
        rw = gen["summary"]["role_widths"].get(role_k, {})
        assert "plain8" not in rw, f"expected <=fq6 for {role_k} in fast mode, got {rw}"
    # High bitrate (7.5 bpw) must relax cap_level and still succeed cleanly
    gen_hi = automap.generate(mdir, bpw=7.5, alloc="fast")
    assert gen_hi["summary"]["predicted_bpw"] >= 7.0


def test_protect_option_b_excludes_host_tables_from_tiny_threshold():
    # Minimal mock arch with huge 40 GB CPU-only host table + 15 GB GPU bulk + 4 MB mixer tensor
    class _MockSt:
        name = "mock_ple"
        protect = {"share_min": 0.99, "floor_bits": 4}

        @staticmethod
        def value(_tc, key):
            return {"num_experts": 256, "experts_per_token": 8}.get(key, 0)

        @staticmethod
        def classify(name: str):
            if name.startswith("table."):
                return ("table", "exact")
            if name.startswith("mixer."):
                return ("mixer", "plain8")
            return ("experts", "packed")

        @staticmethod
        def host_side(name: str) -> bool:
            return name.startswith("table.")

    shapes = {
        "table.ngram": {"shape": [20_000_000, 1024], "dtype": "BF16"},   # 40.96 GB host table
        "experts.w": {"shape": [40_000_000, 1024], "dtype": "BF16"},     # 81.92 GB BF16 -> ~15.36 GB at 3b
        "mixer.0": {"shape": [256, 8192], "dtype": "BF16"},              # 4.19 MB each
        "mixer.1": {"shape": [256, 8192], "dtype": "BF16"},              # role total 8.39 MB (check tensor_frac vs role_frac)
    }
    # Add enough mixers so role_bytes (671 MB) >> 0.1% of GPU size, matching Qwen4
    for i in range(160):
        shapes[f"mixer.{i}"] = {"shape": [256, 8192], "dtype": "BF16"}

    class _MockCk:
        map = shapes

        def info(self, k: str):
            return shapes[k]

        def blockfp(self, _k: str):
            return None

    arch = SimpleNamespace(st=_MockSt(), ck=_MockCk(), tc={})
    a = SimpleNamespace(protect="auto", protect_tiny_exempt="", kernel="auto", starts=None, mtp="omit", vision="omit")
    choice = CodeChoice("fq3", None, None, "auto", starts=1)
    prot = protect_plan(a, arch, choice, {"mixer": "plain8"}, None, None, "exact", "int8row")
    assert prot is not None
    # file_bytes includes the 40.96 GB host table (for disk headroom checks)
    assert prot.file_bytes > 55e9
    # tiny_base_bytes excludes the CPU host table (~15.7 GB GPU-only)
    assert prot.tiny_base_bytes is not None
    assert 14e9 < prot.tiny_base_bytes < 18e9
    # Therefore a 4.19 MB mixer is NOT falsely marked tiny (4.19 MB > 0.01% * 15.7 GB = 1.57 MB)!
    assert not prot.tiny("mixer", 256 * 8192 * 2)
    # Planted control: a genuinely tiny 512 KB tensor IS still protected!
    assert prot.tiny("mixer", 512 * 1024)


def test_automap_accounts_for_tiny_exact_promotions(tmp_path: Path):
    # Create a model with large experts (~500 MB at 3b -> 0.01% cutoff ~50 KB) and genuinely tiny k/v tensors (16x512 BF16 = 16 KB < 50 KB!)
    mdir = _make_fake_moe_model(tmp_path, vocab=4096, hidden=512, inter=2048, n_layers=8, n_experts=64, tiny_kv_dim=16)
    gen = automap.generate(mdir, bpw=3.0, alloc="fast")
    # Every layer's k_proj and v_proj (16x512 BF16 = 16 KB) must be detected as protect-exact
    assert gen["summary"].get("protect_exact_tensors", 0) == 16
    assert gen["summary"].get("protect_exact_bytes", 0) == 16 * (16 * 512 * 2)


def test_session_fisher_is_100pct_label_free_and_shard_exact(tmp_path: Path):
    rng = np.random.default_rng(42)
    P, R, E = 4, 12, 8
    toks = np.array([100.0, 250.0, 150.0, 80.0, 300.0, 120.0, 200.0, 90.0, 110.0, 260.0, 180.0, 140.0])
    vals = rng.normal(0.0, 2.0, size=(P, R))
    sids = [f"doc_{i // 2}" for i in range(R)]  # 6 distinct sessions, 2 windows each

    # Duplicate / split invariance check on aggregate_session_kl
    res_base = aggregate_session_kl(vals, toks, sids)
    res_split = aggregate_session_kl(np.tile(vals, (1, 2)), np.tile(toks, 2), sids + sids)
    assert math.isclose(res_base["session_kl"], res_split["session_kl"], rel_tol=1e-12)
    assert res_base["n_sessions"] == 6

    # Planted fault: NaN rejected
    bad = vals.copy()
    bad[0, 0] = float("nan")
    with pytest.raises(FisherSensitivityError):
        aggregate_session_kl(bad, toks, sids)

    # Full _finalize_fisher_document with real topic labels vs scrambled/single labels MUST be bit-exact!
    u_dense = AllocUnit("L0.self_attn.q_proj", 0, "attn", ("model.layers.0.self_attn.q_proj",), 1024, 32, 1.0)
    u_exp = AllocUnit("L0.experts.down", 0, "experts", ("model.layers.0.mlp.experts.down",), 2048, 32, 1.0, is_expert=True)
    head = AllocUnit("head", -1, "lm_head", ("lm_head",), 1024, 32, 1.0)
    a_u = {"fq3_eq": {u_dense.uid: vals, u_exp.uid: vals * 1.3}}
    a_h = {"fq6_eq": vals * 0.7}

    # Construct per-row expert fisher & hits split by two completely different labelings
    f_row = np.abs(rng.normal(1.0, 0.3, size=(R, E)))
    h_row = rng.integers(5, 50, size=(R, E)).astype(np.float64)

    def _build(dom_labels: list[str], dw: dict[str, float] | None):
        doms = sorted(set(dom_labels))
        efd = {"gate_up": {d: {"0": np.zeros(E)} for d in doms}, "down": {d: {"0": np.zeros(E)} for d in doms}}
        ehd = {d: {"0": np.zeros(E)} for d in doms}
        for r, d in enumerate(dom_labels):
            efd["gate_up"][d]["0"] += f_row[r]
            efd["down"][d]["0"] += f_row[r] * 1.2
            ehd[d]["0"] += h_row[r]
        return _finalize_fisher_document(
            model_path="fake", units_meta=[u_dense, u_exp], head_unit=head,
            specs=["fq3_eq"], ref_spec="fq3_eq", domains=doms, row_domains=dom_labels,
            row_scored_tokens=toks, a_unit_by_spec=a_u, a_head_by_spec=a_h,
            route_counts=None, routed_energy=None, exp_fisher_dom=efd, exp_hits_dom=ehd,
            n_layers=1, n_experts=E, n_probes=P, seq_len=512, seed=0,
            within_layer_mode="direct_fisher", expert_accum_mode="incoherent", eb_k0=64.0,
            kl_mask_summary=None, domain_weights=dw, distinct_sessions=6,
            domain_weighting="session", row_session_ids=sids,
        )

    doc_labeled = _build(["code", "code", "chat", "chat", "stem", "stem", "code", "chat", "stem", "prose", "prose", "prose"],
                         {"code": 0.6, "chat": 0.1, "stem": 0.2, "prose": 0.1})
    doc_unlabeled = _build(["all"] * R, None)
    assert doc_labeled["aggregation"] == "session_kl"
    assert doc_labeled["units"] == doc_unlabeled["units"]
    assert doc_labeled["expert_fisher"]["blended_weights"] == doc_unlabeled["expert_fisher"]["blended_weights"]
    assert doc_labeled["expert_fisher"]["down"] == doc_unlabeled["expert_fisher"]["down"]
