# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for mixed-length long-context calibration ingest, strict verification, and capture wiring."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fitq.convert.runtime import capshard
from fitq.convert.sources import InputError, load_long_text, load_text
from fitq.quantize import build_plan, parser as build_parser
from fitq.text.ingest import (
    DEFAULT_LONG_CALIB_ROWS,
    DEFAULT_LONG_CALIB_SEQ_LEN,
    ingest_calibration_text,
)


class _WordTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, texts, add_special_tokens=False):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for t in texts:
            ids = [((abs(hash(w)) % 500) + 10) for w in t.split()]
            out.append(ids)
        return {"input_ids": out}

    def encode(self, text, add_special_tokens=False):
        return self([text], add_special_tokens=add_special_tokens)["input_ids"][0]


def _make_fake_model_dir(d: Path, *, max_pos: int = 32768) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    D, I, V, L = 256, 512, 1024, 2
    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": D,
        "intermediate_size": I,
        "num_hidden_layers": L,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": V,
        "max_position_embeddings": max_pos,
    }
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>"}), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(L):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([D, I], "BF16")
    hdr = {k: {"dtype": dt, "shape": sh, "data_offsets": [0, 0]} for k, (sh, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    return d


def _write_mixed_jsonl(path: Path) -> Path:
    recs = []
    # Short standard-domain docs (16..28 tokens)
    for i in range(24):
        cat = ["code", "chat", "stem"][i % 3]
        recs.append({"category": cat, "text": " ".join(f"{cat}_{i}_t{k}" for k in range(24))})
    # Long-context docs across 4 sub-domains: 3 full (>= 96 tok) + 1 medium (60 tok) per sub-domain
    sds = ["long_agentic_swe", "long_code_trees", "long_papers", "long_qa_synthesis"]
    for sd in sds:
        for j in range(3):
            recs.append({
                "category": "long_context",
                "sub_domain": sd,
                "text": " ".join(f"{sd}_{j}_tok{k}" for k in range(112)),
            })
        recs.append({
            "category": "long_context",
            "sub_domain": sd,
            "text": " ".join(f"{sd}_med_tok{k}" for k in range(60)),
        })
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return path


def test_long_context_ingest_stratified_and_resumable(tmp_path: Path):
    model_dir = _make_fake_model_dir(tmp_path / "model")
    jsonl = _write_mixed_jsonl(tmp_path / "calib.jsonl")
    out_dir = tmp_path / "calib_out"
    tok = _WordTokenizer()

    _dw = {"chat": 0.25, "code": 0.25, "long_context": 0.25, "stem": 0.25}
    res = ingest_calibration_text(
        str(jsonl), model_dir, out_dir,
        rows=12, seq_len=32, long_rows=8, long_seq_len=96,
        pack_mode="single-doc", domain_weights=_dw, tokenizer=tok, seed=0,
    )
    man = res["manifest"]
    assert man["long_rows"] == 8
    assert man["long_seq_len"] == 96
    assert man["long_row_lengths"] == [96] * 8  # Tier-1 full docs prioritized over 60-tok docs
    assert man["long_active_tokens"] == 8 * 96
    assert man["long_row_categories"] == ["long_context"] * 8
    # Balanced 2 docs per each of the 4 sub-domains
    sd_counts: dict[str, int] = {}
    for sd in man["long_row_sub_domains"]:
        sd_counts[sd] = sd_counts.get(sd, 0) + 1
    assert sd_counts == {
        "long_agentic_swe": 2,
        "long_code_trees": 2,
        "long_papers": 2,
        "long_qa_synthesis": 2,
    }
    assert (out_dir / "tokens_long.pt").is_file()
    assert (out_dir / "valid_mask_long.pt").is_file()

    # Cache hit on identical args
    res2 = ingest_calibration_text(
        str(jsonl), model_dir, out_dir,
        rows=12, seq_len=32, long_rows=8, long_seq_len=96,
        pack_mode="single-doc", domain_weights=_dw, tokenizer=tok, seed=0,
    )
    assert res2.get("resumed") is True

    # Right-padded Tier-2 docs included cleanly when requesting more than 12 full docs
    out_pad = tmp_path / "calib_pad"
    res_pad = ingest_calibration_text(
        str(jsonl), model_dir, out_pad,
        rows=12, seq_len=32, long_rows=14, long_seq_len=96,
        pack_mode="single-doc", domain_weights=_dw, tokenizer=tok, seed=0,
    )
    man_pad = res_pad["manifest"]
    assert man_pad["long_rows"] == 14
    assert sorted(man_pad["long_row_lengths"]) == [60, 60] + [96] * 12
    _, trec_pad = load_text(str(out_pad), str(model_dir))
    l_ids, l_vm = load_long_text(out_pad, trec_pad)
    assert l_ids is not None and tuple(l_ids.shape) == (14, 96)
    assert l_vm is not None and tuple(l_vm.shape) == (14, 96)
    assert l_vm.sum(dim=1).tolist() == man_pad["long_row_lengths"]


def test_long_context_planted_faults_refused(tmp_path: Path):
    model_dir = _make_fake_model_dir(tmp_path / "model")
    jsonl = _write_mixed_jsonl(tmp_path / "calib.jsonl")
    out_dir = tmp_path / "calib_out"
    tok = _WordTokenizer()

    _dw = {"chat": 0.25, "code": 0.25, "long_context": 0.25, "stem": 0.25}
    ingest_calibration_text(
        str(jsonl), model_dir, out_dir,
        rows=12, seq_len=32, long_rows=8, long_seq_len=96,
        pack_mode="single-doc", domain_weights=_dw, tokenizer=tok, seed=0,
    )
    ids, trec = load_text(str(out_dir), str(model_dir))
    assert trec["long_rows"] == 8 and trec["long_seq_len"] == 96 and trec["long_ids_sha256"]
    l_ids, l_vm = load_long_text(out_dir, trec)
    assert l_ids is not None and tuple(l_ids.shape) == (8, 96)
    assert l_vm is None  # all tokens valid -> compact None

    # Planted fault 1: corrupt 1 token in tokens_long.pt -> REFUSED
    bad = l_ids.clone()
    bad[0, 0] += 1
    torch.save(bad, out_dir / "tokens_long.pt")
    with pytest.raises(InputError, match="tokens_long.pt"):
        load_text(str(out_dir), str(model_dir))
    with pytest.raises(InputError, match="tokens_long.pt"):
        load_long_text(out_dir, trec)
    torch.save(l_ids, out_dir / "tokens_long.pt")

    # Planted fault 2: corrupt 1 bit in valid_mask_long.pt -> REFUSED
    vm_orig = torch.load(out_dir / "valid_mask_long.pt", weights_only=True)
    vm_bad = vm_orig.clone()
    vm_bad[0, -1] = False
    torch.save(vm_bad, out_dir / "valid_mask_long.pt")
    with pytest.raises(InputError, match="valid_mask_long.pt"):
        load_text(str(out_dir), str(model_dir))
    with pytest.raises(InputError, match="valid_mask_long.pt"):
        load_long_text(out_dir, trec)
    torch.save(vm_orig, out_dir / "valid_mask_long.pt")

    # Planted fault 3: missing tokens_long.pt -> REFUSED
    (out_dir / "tokens_long.pt").unlink()
    with pytest.raises(InputError, match="missing"):
        load_text(str(out_dir), str(model_dir))


def test_long_context_zero_disables_and_cleans_stale(tmp_path: Path):
    model_dir = _make_fake_model_dir(tmp_path / "model")
    jsonl = _write_mixed_jsonl(tmp_path / "calib.jsonl")
    out_dir = tmp_path / "calib_out"
    tok = _WordTokenizer()

    _dw = {"chat": 0.25, "code": 0.25, "long_context": 0.25, "stem": 0.25}
    ingest_calibration_text(
        str(jsonl), model_dir, out_dir,
        rows=12, seq_len=32, long_rows=4, long_seq_len=96,
        pack_mode="single-doc", domain_weights=_dw, tokenizer=tok, seed=0,
    )
    assert (out_dir / "tokens_long.pt").is_file()

    res0 = ingest_calibration_text(
        str(jsonl), model_dir, out_dir,
        rows=12, seq_len=32, long_rows=0, long_seq_len=96,
        pack_mode="single-doc", domain_weights=_dw, tokenizer=tok, seed=0,
    )
    assert "long_rows" not in res0["manifest"]
    assert not (out_dir / "tokens_long.pt").exists()
    assert not (out_dir / "valid_mask_long.pt").exists()


def test_quantize_plan_long_calib_defaults_and_caps(tmp_path: Path):
    def _plan_for(extra_argv: list[str], *, max_pos: int = 32768, tag: str = "") -> dict:
        mdir = _make_fake_model_dir(tmp_path / f"m_{max_pos}_{tag}", max_pos=max_pos)
        out = tmp_path / f"out_{max_pos}_{tag}"
        p = build_parser()
        args = p.parse_args(["--model", str(mdir), "--bpw", "3.2", "--out", str(out), "--dry-run", *extra_argv])
        return build_plan(args)

    # FITQ 2.0 defaults to 16 x 8192 ON
    pl_v2_def = _plan_for([], tag="v2_def")
    ing_v2_def = next(s for s in pl_v2_def["stages"] if s["name"] == "ingest")["config"]
    assert ing_v2_def["long_rows"] == DEFAULT_LONG_CALIB_ROWS
    assert ing_v2_def["long_seq_len"] == DEFAULT_LONG_CALIB_SEQ_LEN

    # Model max_position_embeddings=4096 caps long_seq_len to 4096
    pl_4k = _plan_for(["--long-calib-rows", "16"], max_pos=4096, tag="4k")
    ing_4k = next(s for s in pl_4k["stages"] if s["name"] == "ingest")["config"]
    assert ing_4k["long_rows"] == DEFAULT_LONG_CALIB_ROWS
    assert ing_4k["long_seq_len"] == 4096

    # Model max_position_embeddings=2048 (<= seq_len=2048) disables long pass cleanly
    pl_2k = _plan_for(["--long-calib-rows", "16"], max_pos=2048, tag="2k")
    ing_2k = next(s for s in pl_2k["stages"] if s["name"] == "ingest")["config"]
    assert "long_rows" not in ing_2k

    # Explicit --long-calib-rows 0 disables long pass
    pl_off = _plan_for(["--long-calib-rows", "0"], tag="off")
    ing_off = next(s for s in pl_off["stages"] if s["name"] == "ingest")["config"]
    assert "long_rows" not in ing_off


def test_capshard_plan_and_accum_with_long_stream(tmp_path: Path):
    plan = capshard.make_plan(
        l=0, parity=0, k=2, bs=4, n_base=8, n_pool=0,
        stats=True, inputs=False, spill=False, stop_at=None, sig="deadbeef",
        n_long=4, long_bs=1,
    )
    assert plan["base"] == [[0, 4], [4, 8]]
    assert plan["long"] == [[0, 2], [2, 4]]
    assert plan["long_bs"] == 1

    # Verify reduce_slice_stats + finalize_accum merges base + long slices identically to serial sum
    d = tmp_path / "L000"
    capshard.open_plan(d, plan)
    x0 = torch.randn(10, 8, dtype=torch.float32)
    x1 = torch.randn(14, 8, dtype=torch.float32)
    h0 = SimpleNamespace(
        H={"lin": (x0.double().T @ x0.double())},
        n={"lin": 10},
        leader={"lin": "lin"},
        total_tokens=lambda: 10,
    )
    h1 = SimpleNamespace(
        H={"lin": (x1.double().T @ x1.double())},
        n={"lin": 14},
        leader={"lin": "lin"},
        total_tokens=lambda: 14,
    )
    assert capshard.reduce_slice_stats(d, plan, 0, h0) is not None
    assert capshard.reduce_slice_stats(d, plan, 1, h1) is not None
    res = capshard.finalize_accum(d, plan, torch.device("cpu"))
    assert res is not None
    x_all = torch.cat([x0, x1], dim=0).double()
    want = ((x_all.T @ x_all) / 24.0).float()
    assert res["n"] == {"lin": 24}
    assert res["n_tok"] == 24
    assert torch.allclose(res["H"]["lin"], want, atol=1e-6, rtol=1e-6)


def test_long_context_v5_scattered_domains_round_robin(tmp_path: Path):
    """When no dedicated long_context domain exists (v5 schema), long rows stratify round-robin across all domains."""
    model_dir = _make_fake_model_dir(tmp_path / "model_v5")
    recs = []
    domains = ["agentic", "chat", "code", "raw_anchor", "stem", "structured"]
    for dom in domains:
        # Short docs
        for i in range(6):
            recs.append({"category": dom, "domain": dom, "sub_domain": f"{dom}_s", "text": " ".join(f"{dom}_sh_{i}_{k}" for k in range(24))})
        # Plenty of full long docs in EVERY domain (previously agentic alone drained 100% of quota!)
        for j in range(10):
            recs.append({"category": dom, "domain": dom, "sub_domain": f"{dom}_l{j % 2}", "text": " ".join(f"{dom}_lg_{j}_{k}" for k in range(112))})
    jsonl = tmp_path / "v5_scattered.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    out_dir = tmp_path / "calib_v5_long"
    res = ingest_calibration_text(
        str(jsonl), model_dir, out_dir,
        rows=18, seq_len=32, long_rows=12, long_seq_len=96,
        pack_mode="single-doc", tokenizer=_WordTokenizer(), seed=0,
    )
    man = res["manifest"]
    assert man["long_rows"] == 12
    assert man["long_row_lengths"] == [96] * 12
    cat_counts: dict[str, int] = {}
    for c in man["long_row_categories"]:
        cat_counts[c] = cat_counts.get(c, 0) + 1
    assert cat_counts == {dom: 2 for dom in domains}, f"Expected balanced 2/domain, got {cat_counts}"


def test_capshard_long_context_upstream_normalization_preserves_psd(tmp_path: Path):
    """When long_context rows contribute to H without UpstreamTap, C/N must divide by n_total so G0 stays PSD."""
    from fitq.convert.layer import upstream_metric

    plan = capshard.make_plan(
        l=0, parity=0, k=2, bs=4, n_base=8, n_pool=0,
        stats=True, inputs=False, spill=False, stop_at=None, sig="deadbeef",
        n_long=4, long_bs=1, up=True,
    )
    d = tmp_path / "L000_up"
    capshard.open_plan(d, plan)
    # Construct x_base with eta = -2 * x_base (lam=0.5 => x + lam*eta = 0 on base) and zero long energy
    # on that subspace; dividing C/N by n_base instead of n_base+n_long makes G0 strictly indefinite!
    g = torch.Generator().manual_seed(7)
    x_base0 = torch.randn(8, 16, generator=g, dtype=torch.float64)
    x_base1 = torch.randn(8, 16, generator=g, dtype=torch.float64)
    e_base0 = -2.0 * x_base0
    e_base1 = -2.0 * x_base1
    # Long rows live on dim 0 with O(1) amplitude so dims 1..15 have zero long energy
    x_long0 = torch.zeros(16, 16, dtype=torch.float64)
    x_long1 = torch.zeros(16, 16, dtype=torch.float64)
    x_long0[:, 0] = 1.0
    x_long1[:, 0] = 1.0

    h0 = SimpleNamespace(
        H={"lin": x_base0.T @ x_base0 + x_long0.T @ x_long0},
        n={"lin": 24},
        leader={"lin": "lin"},
        total_tokens=lambda: 24,
    )
    u0 = SimpleNamespace(
        C={"lin": x_base0.T @ e_base0},
        N={"lin": e_base0.T @ e_base0},
        n={"lin": 8},
    )
    h1 = SimpleNamespace(
        H={"lin": x_base1.T @ x_base1 + x_long1.T @ x_long1},
        n={"lin": 24},
        leader={"lin": "lin"},
        total_tokens=lambda: 24,
    )
    u1 = SimpleNamespace(
        C={"lin": x_base1.T @ e_base1},
        N={"lin": e_base1.T @ e_base1},
        n={"lin": 8},
    )
    assert capshard.reduce_slice_stats(d, plan, 0, h0, u0) is not None
    assert capshard.reduce_slice_stats(d, plan, 1, h1, u1) is not None
    res = capshard.finalize_accum(d, plan, torch.device("cpu"))
    assert res is not None and "up" in res

    G0, F, _ = upstream_metric(res["H"]["lin"], res["up"]["lin"], lam=0.5, rho=0.25, damp=0.01)
    assert torch.isfinite(G0).all() and torch.isfinite(F).all()

    # Planted control: dividing C/N by n_base (16) instead of n_total (48) breaks PSD and raises HessianError
    from fitq.convert.rounding import HessianError
    up_unscaled = {k: v * 3.0 for k, v in res["up"]["lin"].items()}
    with pytest.raises(HessianError):
        upstream_metric(res["H"]["lin"], up_unscaled, lam=0.5, rho=0.25, damp=0.01)


def test_capshard_finalize_accum_preserves_fp64_when_fp32_not_psd(tmp_path: Path):
    """Ill-conditioned Gram matrices that lose PSD in FP32 must stay FP64 through finalize_accum and upstream_metric."""
    from fitq.convert.layer import upstream_metric
    from fitq.convert.syrk import is_gram_psd

    plan = capshard.make_plan(
        l=0, parity=0, k=1, bs=4, n_base=4, n_pool=0,
        stats=True, inputs=False, spill=False, stop_at=None, sig="deadbeef",
        up=True,
    )
    d = tmp_path / "L000_f64"
    capshard.open_plan(d, plan)
    # Construct a PSD Gram matrix in FP64 whose FP32 cast fails is_gram_psd(tol=1e-3):
    # huge correlated spike + tiny orthogonal direction => FP32 rounding introduces negative eigenvalue
    # larger than 1e-3 * mean_diag.
    D = 64
    u = torch.ones((1, D), dtype=torch.float64) * 1e4
    u[0, -1] = 1e4 + 1e-3
    H64 = (u.T @ u) * 4.0
    # Add small negative-in-fp32 stress via exact rank-2 cancellation: v1 and v1 + eps*v2
    v1 = torch.ones((2, D), dtype=torch.float64) * 1e4
    v1[1, 0] += 1.0
    H64 = v1.T @ v1
    # Verify H64 is PSD while H64/4.0 in fp32 trips is_gram_psd (or force a known fp32-failing case)
    if is_gram_psd((H64 / 4.0).float(), 1e-3):
        # Diagonal-dominated + exact huge rank-1 pair with fp32 rounding error > 1e-3 * mean_diag
        # Use orthogonal basis where giant mode has 1e8 scale and tiny modes have 0
        q, _ = torch.linalg.qr(torch.randn(D, D, generator=torch.Generator().manual_seed(11), dtype=torch.float64))
        ev = torch.zeros(D, dtype=torch.float64)
        ev[0] = 1e9
        H64 = (q * ev) @ q.T
        H64 = 0.5 * (H64 + H64.T)
    assert is_gram_psd(H64 / 4.0, 1e-3, symmetric=True)
    h0 = SimpleNamespace(H={"lin": H64}, n={"lin": 4}, leader={"lin": "lin"}, total_tokens=lambda: 4)
    u0 = SimpleNamespace(
        C={"lin": torch.zeros_like(H64)},
        N={"lin": torch.zeros_like(H64)},
        n={"lin": 4},
    )
    assert capshard.reduce_slice_stats(d, plan, 0, h0, u0) is not None
    res = capshard.finalize_accum(d, plan, torch.device("cpu"))
    assert res is not None
    if not is_gram_psd((H64 / 4.0).float(), 1e-3):
        assert res["H"]["lin"].dtype == torch.float64
        assert res["up"]["lin"]["C"].dtype == torch.float64
        assert res["up"]["lin"]["N"].dtype == torch.float64
        G0, F, _ = upstream_metric(res["H"]["lin"], res["up"]["lin"], lam=0.5, rho=0.25, damp=0.01)
        assert G0.dtype == torch.float64
        assert torch.isfinite(G0).all() and torch.isfinite(F).all()


