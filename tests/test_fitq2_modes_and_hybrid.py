# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for FITQ 2.0 allocation modes, blended per-expert Fisher, looped-MoE fast hybrid sensitivity, and out_signs byte accounting."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq import plan as fq_plan
from fitq import quantize as fq_quantize
from fitq.budget import automap, fisher_sens, fisher_stage, global_alloc, looped_hybrid_sens, memory as mem, modes
from fitq.budget.inspect_model import AllocUnit, inspect_model
from fitq.format import header as fq_header
from fitq.format.codes import CODES_20


# ---------------------------------------------------------------------------------------------------- Stub model helpers
def _write_safetensors_headers(path: Path, shapes: dict[str, tuple[int, ...]], dtype: str = "BF16") -> None:
    """Write a minimal valid safetensors header-only file (matching inspect_model's header reader)."""
    hdr: dict = {}
    off = 0
    for name, shp in shapes.items():
        nbytes = math.prod(shp) * 2
        hdr[name] = {"dtype": dtype, "shape": list(shp), "data_offsets": [off, off + nbytes]}
        off += nbytes
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(len(hb).to_bytes(8, "little"))
        f.write(hb)


def _make_stub_moe(
    root: Path,
    *,
    n_layers: int = 8,
    n_experts: int = 16,
    hidden: int = 512,
    inter: int = 256,
    vocab: int = 1024,
    loop: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg: dict = {
        "model_type": "qwen3_moe",
        "hidden_size": hidden,
        "intermediate_size": inter * 2,
        "moe_intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": hidden // 8,
        "vocab_size": vocab,
        "num_experts": n_experts,
        "num_experts_per_tok": 2,
        "tie_word_embeddings": False,
    }
    if loop:
        cfg["num_loop_passes"] = 3
        cfg["loop_start_layer"] = max(1, n_layers // 4)
        cfg["loop_end_layer"] = max(2, n_layers - 1)
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (vocab, hidden),
        "model.norm.weight": (hidden,),
        "lm_head.weight": (vocab, hidden),
    }
    for l in range(n_layers):
        pfx = f"model.layers.{l}"
        shapes[f"{pfx}.input_layernorm.weight"] = (hidden,)
        shapes[f"{pfx}.post_attention_layernorm.weight"] = (hidden,)
        shapes[f"{pfx}.self_attn.q_proj.weight"] = (hidden, hidden)
        shapes[f"{pfx}.self_attn.k_proj.weight"] = (hidden // 2, hidden)
        shapes[f"{pfx}.self_attn.v_proj.weight"] = (hidden // 2, hidden)
        shapes[f"{pfx}.self_attn.o_proj.weight"] = (hidden, hidden)
        shapes[f"{pfx}.mlp.gate.weight"] = (n_experts, hidden)
        for e in range(n_experts):
            shapes[f"{pfx}.mlp.experts.{e}.gate_proj.weight"] = (inter, hidden)
            shapes[f"{pfx}.mlp.experts.{e}.up_proj.weight"] = (inter, hidden)
            shapes[f"{pfx}.mlp.experts.{e}.down_proj.weight"] = (hidden, inter)
    _write_safetensors_headers(root / "model.safetensors", shapes)
    return root


def _make_prebuilt_calib(root: Path, n_rows: int = 8, seq_len: int = 64) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    toks = torch.randint(0, 128, (n_rows, seq_len), dtype=torch.int64)
    torch.save(toks, root / "tokens.pt")
    doms = ["code", "chat", "stem", "agentic"]
    man = {
        "schema": "fitq-calib/1",
        "rows": n_rows,
        "base_rows": n_rows,
        "seq_len": seq_len,
        "row_domains": [doms[i % len(doms)] for i in range(n_rows)],
    }
    (root / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return root


def _make_fisher_sens_dir(
    root: Path,
    model_dir: Path,
    *,
    expert_weights_fn=None,
    method: str = "fisher_1bwd",
    default_depth_beta: float | None = None,
) -> Path:
    """Create a realistic fitq-sensitivity/2 directory with per-domain Fisher & hit counts."""
    root.mkdir(parents=True, exist_ok=True)
    info = inspect_model(model_dir, fmt="2.0-dev")
    n_experts = int(info["n_experts"])
    units_out: dict[str, dict[str, float]] = {}
    mse_by_w = automap.WIDTH_MSE_20

    for u in info["units"]:
        depth_factor = 1.0 + 0.25 * (float(u.layer) / max(1.0, float(info["n_layers"] - 1)))
        base_f = float(u.importance) * depth_factor * 1e-2
        units_out[u.uid] = {w: base_f * float(mse_by_w[w]) for w in automap.WIDTH_ORDER_20}
    if info["lm_head_unit"] is not None:
        hu = info["lm_head_unit"]
        units_out["head"] = {w: 0.05 * float(mse_by_w[w]) for w in automap.WIDTH_ORDER_20}

    domains = ["agentic", "code", "chat", "multilingual", "stem", "long_context", "structured"]
    ef_by_kind: dict[str, dict[str, list[float]]] = {"gate_up": {}, "down": {}}
    ef_by_domain: dict[str, dict[str, dict[str, list[float]]]] = {
        "gate_up": {d: {} for d in domains},
        "down": {d: {} for d in domains},
    }
    hits_by_domain: dict[str, dict[str, list[int]]] = {d: {} for d in domains}
    rc_by_domain: dict[str, dict[str, list[int]]] = {d: {} for d in domains}
    blended_out: dict[str, dict[str, list[float]]] = {"gate_up": {}, "down": {}}

    for l in range(info["n_layers"]):
        ls = str(l)
        if expert_weights_fn is not None:
            raw_f, raw_h = expert_weights_fn(l, n_experts, domains)
        else:
            raw_f = {}
            raw_h = {}
            for d_i, dom in enumerate(domains):
                h_vec = [120 + 20 * ((e + d_i + l) % 5) for e in range(n_experts)]
                f_vec = [float(h_vec[e]) * (1.0 + 0.5 * ((e + l) % 4)) for e in range(n_experts)]
                raw_f[dom] = f_vec
                raw_h[dom] = h_vec

        tot_h = np.zeros(n_experts, dtype=np.float64)
        tot_f = np.zeros(n_experts, dtype=np.float64)
        for dom in domains:
            h_v = [int(x) for x in raw_h[dom]]
            f_v = [float(x) for x in raw_f[dom]]
            hits_by_domain[dom][ls] = h_v
            rc_by_domain[dom][ls] = h_v
            ef_by_domain["gate_up"][dom][ls] = f_v
            ef_by_domain["down"][dom][ls] = [v * 1.1 for v in f_v]
            tot_h += np.asarray(h_v, dtype=np.float64)
            tot_f += np.asarray(f_v, dtype=np.float64)

        eb_gu, _ = fisher_sens.shrink_expert_fisher_eb(tot_f, tot_h, k0=64.0)
        eb_dn, _ = fisher_sens.shrink_expert_fisher_eb(tot_f * 1.1, tot_h, k0=64.0)
        ef_by_kind["gate_up"][ls] = eb_gu.tolist()
        ef_by_kind["down"][ls] = eb_dn.tolist()
        blended_out["gate_up"][ls] = modes.compute_blended_expert_weights(
            {d: ef_by_domain["gate_up"][d][ls] for d in domains},
            {d: hits_by_domain[d][ls] for d in domains},
            n_experts=n_experts,
        ).tolist()
        blended_out["down"][ls] = modes.compute_blended_expert_weights(
            {d: ef_by_domain["down"][d][ls] for d in domains},
            {d: hits_by_domain[d][ls] for d in domains},
            n_experts=n_experts,
        ).tolist()

    doc = {
        "schema": "fitq-sensitivity/2",
        "method": method,
        "fitq_format": "2.0-dev",
        "within_layer_mode": "direct_fisher",
        "units": units_out,
        "route_counts": rc_by_domain,
        "expert_fisher": {
            "eb_k0": 64.0,
            "gate_up": ef_by_kind["gate_up"],
            "down": ef_by_kind["down"],
            "by_domain": ef_by_domain,
            "hits_by_domain": hits_by_domain,
            "blended_weights": blended_out,
        },
    }
    if default_depth_beta is not None:
        doc["default_depth_rebalance_beta"] = float(default_depth_beta)
    (root / "sensitivity.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return root


# ---------------------------------------------------------------------------------------------------- 1. CLI --personalize & --max-expert-codes Validation
def test_cli_personalize_help_and_strict_validation(tmp_path: Path):
    m = _make_stub_moe(tmp_path / "m", n_layers=4, n_experts=8)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    pdata = tmp_path / "user_sessions.jsonl"
    pdata.write_text('{"text": "hello world"}\n', encoding="utf-8")
    out = tmp_path / "out"

    # --help exposes --personalize in plain English with zero --mode / --personal-data / internal jargon
    import re
    for help_text in (fq_quantize.parser().format_help(), fq_plan.parser().format_help()):
        low = help_text.lower()
        assert "--personalize" in help_text
        assert not re.search(r"--mode\b", help_text)
        assert not re.search(r"--personal-data\b", help_text)
        for forbidden in ("arm 5", "arm5", "lodo", "run 1"):
            assert forbidden not in low, f"internal jargon {forbidden!r} leaked into --help"

    # Default on 2.0-dev: <= 3 codes/layer, no alloc_mode
    p_def = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert "alloc_mode" not in p_def
    assert p_def.get("max_expert_codes_per_layer") in (None, 3)

    # --personalize defaults to safe 2-step floor (max_expert_codes=2, expert_safe_floor=True)
    p_auto = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--personalize", str(pdata),
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert p_auto["max_expert_codes_per_layer"] == 2
    assert p_auto["expert_safe_floor"] is True
    assert p_auto["personalize_sha256"] and len(p_auto["personalize_sha256"]) == 64

    # Same default works on fitq plan
    plan_auto = fq_plan.compute_plan(m, fq_plan.parse_targeting_options(
        fq_plan.parser().parse_args([str(m), "--bpw", "3.2", "--personalize", str(pdata)])
    ))
    assert plan_auto["summary"]["max_expert_codes_per_layer"] == 2
    assert plan_auto["summary"]["expert_safe_floor"] is True

    # --personalize works cleanly with explicit --max-expert-codes 1, 2, 3, and 0
    for mec_s, want_floor in (("1", False), ("2", True), ("3", True), ("0", False)):
        p_ov = fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(m), str(out), "--bpw", "3.2", "--personalize", str(pdata), "--max-expert-codes", mec_s,
            "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))
        assert p_ov["max_expert_codes_per_layer"] == int(mec_s)
        assert bool(p_ov.get("expert_safe_floor", False)) is want_floor
        assert p_ov["personalize_sha256"] and len(p_ov["personalize_sha256"]) == 64
        assert any(s["name"] == "sensitivity_personal" for s in p_ov["stages"])

    plan_m1_p = fq_plan.compute_plan(m, fq_plan.parse_targeting_options(
        fq_plan.parser().parse_args([str(m), "--bpw", "3.2", "--personalize", str(pdata), "--max-expert-codes", "1"])
    ))
    assert plan_m1_p["summary"]["max_expert_codes_per_layer"] == 1
    assert not plan_m1_p["summary"].get("expert_safe_floor")

    # --max-expert-codes 1 standalone (uniform experts/layer)
    p_m1 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--max-expert-codes", "1",
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert p_m1["max_expert_codes_per_layer"] == 1

    # Fail-fast: FITQ 1.0 refuses --personalize
    with pytest.raises(fq_quantize.QuantizeError, match="2.0-dev"):
        fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(m), str(out), "--bpw", "4.0", "--format", "1.0", "--personalize", str(pdata),
            "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))

    # Fail-fast: nonexistent --personalize and fixed --bits conflict
    with pytest.raises(fq_quantize.QuantizeError, match="not found"):
        fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(m), str(out), "--bpw", "3.2", "--personalize", str(tmp_path / "missing.jsonl"),
            "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))
    with pytest.raises(fq_quantize.QuantizeError, match="fixed --bits"):
        fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(m), str(out), "--bits", "4", "--personalize", str(pdata),
            "--calib", str(cdir), "--device", "cpu", "--dry-run",
        ]))


def test_plan_signature_tracks_max_expert_codes_personalize_hash_and_multigpu_shards(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    m = _make_stub_moe(tmp_path / "m", n_layers=4, n_experts=8)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    pdata = tmp_path / "personal.jsonl"
    pdata.write_text('{"text": "alpha session"}\n', encoding="utf-8")
    out = tmp_path / "out"

    p_def = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2",
        "--calib", str(cdir), "--gpus", "0,1", "--dry-run",
    ]))
    p_m1 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--max-expert-codes", "1",
        "--calib", str(cdir), "--gpus", "0,1", "--dry-run",
    ]))
    p_pers1 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--personalize", str(pdata),
        "--calib", str(cdir), "--gpus", "0,1", "--dry-run",
    ]))
    p_pers_m3 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--personalize", str(pdata), "--max-expert-codes", "3",
        "--calib", str(cdir), "--gpus", "0,1", "--dry-run",
    ]))

    # Modify 1 byte of personalize file -> signature MUST change!
    pdata.write_text('{"text": "alpha session!"}\n', encoding="utf-8")
    p_pers2 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--personalize", str(pdata),
        "--calib", str(cdir), "--gpus", "0,1", "--dry-run",
    ]))

    sigs = {
        fq_quantize.plan_signature(p_def),
        fq_quantize.plan_signature(p_m1),
        fq_quantize.plan_signature(p_pers1),
        fq_quantize.plan_signature(p_pers_m3),
        fq_quantize.plan_signature(p_pers2),
    }
    assert len(sigs) == 5, "every max-expert-codes and personalize content change must produce a distinct plan_signature"

    # Personal stages sit right before plan_map, and sensitivity_personal shards across GPUs 0,1
    snames = [s["name"] for s in p_pers1["stages"]]
    assert snames.index("sensitivity") < snames.index("ingest_personal") < snames.index("sensitivity_personal") < snames.index("plan_map")
    st_map = {s["name"]: s for s in p_pers1["stages"]}
    mg_ps = st_map["sensitivity_personal"]["multi_gpu"]
    assert mg_ps["mode"] == "shard_merge"
    assert mg_ps["gpus"] == ["0", "1"]
    assert [sh["shard"] for sh in mg_ps["shards"]] == ["0/2", "1/2"]
    assert st_map["plan_map"]["config"]["personal_sensitivity_dir"].endswith("sensitivity_personal")
    assert st_map["plan_map"]["config"]["max_expert_codes_per_layer"] == 2
    assert st_map["plan_map"]["config"]["expert_safe_floor"] is True

    # Prebuilt personalize dir skips ingest_personal while keeping sensitivity_personal
    p_pre = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--personalize", str(cdir),
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    snames_pre = [s["name"] for s in p_pre["stages"]]
    assert "ingest_personal" not in snames_pre
    assert snames_pre.index("sensitivity") < snames_pre.index("sensitivity_personal") < snames_pre.index("plan_map")


# ---------------------------------------------------------------------------------------------------- 2. Blended Per-Expert Fisher Exact Parity
def test_blended_expert_fisher_exact_formula_and_cold_expert_protection():
    n_e = 6
    k0 = 64.0
    domains = ["d0", "d1", "d2", "d3", "d4", "d5", "d6"]
    # Expert 0: specialist in d0 only (high per-hit Fisher, moderate hits)
    # Expert 1: high-frequency generalist in all domains
    # Expert 5: zero hits across all domains (cold expert must be protected by floor 0.75^0.25 and EB prior!)
    hits = {
        "d0": [200, 100, 50, 30, 10, 0],
        "d1": [0, 300, 100, 50, 20, 0],
        "d2": [0, 250, 80, 60, 15, 0],
        "d3": [0, 220, 70, 40, 25, 0],
        "d4": [0, 180, 90, 30, 30, 0],
        "d5": [0, 210, 60, 50, 10, 0],
        "d6": [0, 190, 80, 40, 20, 0],
    }
    fisher = {
        "d0": [2000.0, 200.0, 100.0, 60.0, 20.0, 0.0],
        "d1": [0.0, 600.0, 200.0, 100.0, 40.0, 0.0],
        "d2": [0.0, 500.0, 160.0, 120.0, 30.0, 0.0],
        "d3": [0.0, 440.0, 140.0, 80.0, 50.0, 0.0],
        "d4": [0.0, 360.0, 180.0, 60.0, 60.0, 0.0],
        "d5": [0.0, 420.0, 120.0, 100.0, 20.0, 0.0],
        "d6": [0.0, 380.0, 160.0, 80.0, 40.0, 0.0],
    }

    got = modes.compute_blended_expert_weights(fisher, hits, n_experts=n_e)

    # Independent reference implementation matching the exact mathematical specification
    k_in = k0 / float(len(domains))
    dom_vecs = []
    tot_h = np.zeros(n_e, dtype=np.float64)
    for d in domains:
        h = np.asarray(hits[d], dtype=np.float64)
        f = np.asarray(fisher[d], dtype=np.float64)
        tot_h += h
        act = h > 0.0
        r = np.where(act, f / np.maximum(h, 1e-12), 0.0)
        mu_act = float(r[act].mean())
        r_eb = (h * r + k_in * mu_act) / (h + k_in)
        dom_vecs.append(r_eb / float(r_eb.mean()))
    f_eq = np.mean(dom_vecs, axis=0)
    mu_outer = float(f_eq[tot_h > 0.0].mean())
    f_eb = (tot_h * f_eq + k0 * mu_outer) / (tot_h + k0)
    h_norm = tot_h / float(tot_h.mean())
    w_raw = (np.maximum(h_norm, 0.75) ** 0.25) * (f_eb ** 0.5)
    expected = w_raw / float(w_raw.mean())

    assert np.allclose(got, expected, rtol=1e-12, atol=1e-12)
    assert abs(float(got.mean()) - 1.0) < 1e-12
    # Specialist expert 0 gets strictly higher weight than generic low-hit expert 4
    assert got[0] > got[4]
    # Zero-hit cold expert 5 is protected (strictly positive, > 0.5x mean) rather than zeroed out
    assert got[5] > 0.5

    # Planted-fault control: wrong vector length or non-finite value must fail loudly
    with pytest.raises(fisher_sens.FisherSensitivityError):
        modes.compute_blended_expert_weights({"d0": [1.0, 2.0]}, {"d0": [1, 2, 3]}, n_experts=3)
    with pytest.raises(fisher_sens.FisherSensitivityError):
        modes.compute_blended_expert_weights({"d0": [1.0, float("nan"), 1.0]}, {"d0": [10, 10, 10]}, n_experts=3)


def test_load_expert_fisher_weights_scoring_modes(tmp_path: Path):
    m = _make_stub_moe(tmp_path / "m", n_layers=4, n_experts=8)
    sdir = _make_fisher_sens_dir(tmp_path / "sens", m)

    w_blend = fisher_stage.load_expert_fisher_weights(sdir, 8, beta=0.5, scoring_mode="blended")
    w_usage = fisher_stage.load_expert_fisher_weights(sdir, 8, beta=0.5, scoring_mode="usage_weighted")
    w_unif = fisher_stage.load_expert_fisher_weights(sdir, 8, beta=0.5, scoring_mode="uniform")

    assert w_blend is not None and w_usage is not None
    assert w_unif is None
    # Blended weights match the stored blended_weights exactly
    doc = json.loads((sdir / "sensitivity.json").read_text(encoding="utf-8"))
    assert np.allclose(w_blend["gate_up"][0], doc["expert_fisher"]["blended_weights"]["gate_up"]["0"], rtol=1e-12)
    # Usage-weighted differs from blended when hits vary across domains
    assert not np.allclose(w_blend["gate_up"][0], w_usage["gate_up"][0])


# ---------------------------------------------------------------------------------------------------- 3. Uniform Experts per Layer (--max-expert-codes 1)
def test_max_expert_codes_1_enforces_uniform_experts_per_layer_while_varying_across_layers(tmp_path: Path):
    m = _make_stub_moe(tmp_path / "m", n_layers=8, n_experts=16)
    sdir = _make_fisher_sens_dir(tmp_path / "sens", m)

    res_u = automap.generate(
        m, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir, max_expert_codes_per_layer=1,
    )
    s_u = res_u["summary"]
    assert "alloc_mode" not in s_u
    assert s_u["max_expert_codes_per_layer"] == 1
    assert s_u["expert_codes_per_layer_max"] == 1

    # Verify every single MoE layer uses exactly 1 routed-expert code across BOTH gate_up and down
    by_layer = global_alloc.count_expert_codes_per_layer(res_u["width_map"])
    assert len(by_layer) == 8
    for l, codes in by_layer.items():
        assert len(codes) == 1, f"max_expert_codes=1 layer {l} used {len(codes)} codes: {codes}"

    # Still varies codes across layers / dense trunk (not a flat uniform map)
    all_codes = set(res_u["width_map"]["groups"].values())
    assert len(all_codes) >= 2


# ---------------------------------------------------------------------------------------------------- 4. --personalize Safe Floor & Personal Routing
def test_personalize_safe_floor_and_personal_hot_expert_allocation(tmp_path: Path):
    m = _make_stub_moe(tmp_path / "m", n_layers=8, n_experts=16)

    # General sensitivity favors experts 12..15
    def _gen_fn(l, n_e, doms):
        rf, rh = {}, {}
        for d in doms:
            rh[d] = [500 if e >= 12 else 20 for e in range(n_e)]
            rf[d] = [5000.0 if e >= 12 else 10.0 for e in range(n_e)]
        return rf, rh

    # Personal sensitivity strongly favors ONLY experts 0..1 (1000x Fisher skew to stress-test safe floor!)
    def _pers_fn(l, n_e, doms):
        rf, rh = {}, {}
        for d in doms:
            rh[d] = [1000 if e < 2 else 1 for e in range(n_e)]
            rf[d] = [1e6 if e < 2 else 1e-2 for e in range(n_e)]
        return rf, rh

    s_gen = _make_fisher_sens_dir(tmp_path / "sens_gen", m, expert_weights_fn=_gen_fn)
    s_pers = _make_fisher_sens_dir(tmp_path / "sens_pers", m, expert_weights_fn=_pers_fn)

    res_pers = automap.generate(
        m, bpw=3.2, fmt="2.0-dev", alloc="sensitivity",
        sensitivity_dir=s_gen, personal_sensitivity_dir=s_pers,
    )
    s_p = res_pers["summary"]
    assert "alloc_mode" not in s_p
    assert s_p["max_expert_codes_per_layer"] == 2
    assert s_p["expert_safe_floor"] is True
    assert s_p["expert_codes_per_layer_max"] <= 2

    # Explicit max_expert_codes_per_layer=3 with personal_sensitivity_dir uses consecutive 3-step safe floor [step, step+1, step+2]
    res_pers3 = automap.generate(
        m, bpw=3.2, fmt="2.0-dev", alloc="sensitivity",
        sensitivity_dir=s_gen, personal_sensitivity_dir=s_pers,
        max_expert_codes_per_layer=3,
    )
    assert res_pers3["summary"]["max_expert_codes_per_layer"] == 3
    assert res_pers3["summary"]["expert_safe_floor"] is True
    assert res_pers3["summary"]["expert_codes_per_layer_max"] <= 3
    ladder_check = list(automap._PEREXPERT_CAND_WIDTHS_20)
    by_layer_3 = global_alloc.count_expert_codes_per_layer(res_pers3["width_map"])
    for l3, cs3 in by_layer_3.items():
        idxs3 = sorted(ladder_check.index(c) for c in cs3)
        assert len(idxs3) <= 3, f"K=3 layer {l3} exceeded 3 codes: {cs3}"
        assert (idxs3[-1] - idxs3[0]) <= 2, f"K=3 layer {l3} codes {cs3} span outside [step, step+1, step+2]"
        assert automap.WIDTH_BITS_20[ladder_check[idxs3[0]]] >= 2.0, f"K=3 layer {l3} dropped below safe floor: {cs3}"

    # Check EVERY MoE layer strictly obeys adjacent ladder pair [base_step, base_step + 1] and never crushes cold experts!
    ladder = list(automap._PEREXPERT_CAND_WIDTHS_20)
    by_layer = global_alloc.count_expert_codes_per_layer(res_pers["width_map"])
    for l, cs in by_layer.items():
        idxs = sorted(ladder.index(c) for c in cs)
        assert len(idxs) <= 2, f"layer {l} exceeded 2 codes: {cs}"
        if len(idxs) == 2:
            assert idxs[1] == idxs[0] + 1, f"layer {l} codes {cs} are NOT adjacent [step, step+1]"
        # Cold experts must never collapse to extreme ultra-low widths like fq0p5/fq1 at 3.2 bpw!
        assert automap.WIDTH_BITS_20[ladder[idxs[0]]] >= 2.0, f"layer {l} dropped below safe floor: {cs}"

    # Verify personal hot experts (0, 1) get strictly higher average bits than personal cold experts (12..15)
    # even though general sensitivity favored 12..15!
    groups = res_pers["width_map"]["groups"]
    hot_bits, cold_bits = [], []
    for k, w in groups.items():
        if ".experts." not in k:
            continue
        parts = k.split(".")
        tok = parts[parts.index("experts") + 1]
        b = automap.WIDTH_BITS_20[w]
        if tok.isdigit():
            e_idx = int(tok)
            if e_idx in (0, 1):
                hot_bits.append(b)
            elif e_idx >= 12:
                cold_bits.append(b)
        else:
            # Uniform layer group applies to all experts
            hot_bits.extend([b] * 2)
            cold_bits.extend([b] * 4)
    assert hot_bits and cold_bits
    assert float(np.mean(hot_bits)) > float(np.mean(cold_bits)), (
        f"personal hot experts ({np.mean(hot_bits):.3f}) must beat cold experts ({np.mean(cold_bits):.3f})"
    )


def test_personalize_changes_layer_widths_on_pure_dense_model(tmp_path: Path):
    """On a pure-dense model, personal_sensitivity_dir blends 50/50 cross-layer curves instead of being a no-op."""
    root = tmp_path / "m_dense"
    root.mkdir(parents=True, exist_ok=True)
    n_layers, hidden, inter, vocab = 8, 512, 1024, 1024
    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": hidden // 8,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (vocab, hidden),
        "model.norm.weight": (hidden,),
        "lm_head.weight": (vocab, hidden),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}"
        shapes[f"{p}.input_layernorm.weight"] = (hidden,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (hidden,)
        shapes[f"{p}.self_attn.q_proj.weight"] = (hidden, hidden)
        shapes[f"{p}.self_attn.k_proj.weight"] = (hidden // 2, hidden)
        shapes[f"{p}.self_attn.v_proj.weight"] = (hidden // 2, hidden)
        shapes[f"{p}.self_attn.o_proj.weight"] = (hidden, hidden)
        shapes[f"{p}.mlp.gate_proj.weight"] = (inter, hidden)
        shapes[f"{p}.mlp.up_proj.weight"] = (inter, hidden)
        shapes[f"{p}.mlp.down_proj.weight"] = (hidden, inter)
    _write_safetensors_headers(root / "model.safetensors", shapes)

    info = inspect_model(root, fmt="2.0-dev")
    mse_by_w = automap.WIDTH_MSE_20

    def _write_dense_sens(sdir: Path, late_heavy: bool) -> Path:
        sdir.mkdir(parents=True, exist_ok=True)
        units_out: dict[str, dict[str, float]] = {}
        for u in info["units"]:
            # Strongly oppose sensitivity between layers 1..3 vs layers 4..6 so 50/50 blend shifts widths clearly
            if late_heavy:
                sc = 50.0 if u.layer >= 4 else 1.0
            else:
                sc = 50.0 if u.layer <= 3 else 1.0
            units_out[u.uid] = {w: sc * float(mse_by_w[w]) for w in automap.WIDTH_ORDER_20}
        if info["lm_head_unit"] is not None:
            units_out["head"] = {w: 0.05 * float(mse_by_w[w]) for w in automap.WIDTH_ORDER_20}
        doc = {"schema": "fitq-sensitivity/2", "method": "fisher_1bwd", "fitq_format": "2.0-dev", "units": units_out}
        (sdir / "sensitivity.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return sdir

    s_gen = _write_dense_sens(tmp_path / "sens_gen_dense", late_heavy=False)
    s_pers = _write_dense_sens(tmp_path / "sens_pers_dense", late_heavy=True)

    res_base = automap.generate(root, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=s_gen)
    res_pers = automap.generate(
        root, bpw=3.2, fmt="2.0-dev", alloc="sensitivity",
        sensitivity_dir=s_gen, personal_sensitivity_dir=s_pers,
    )
    g_base = res_base["width_map"]["groups"]
    g_pers = res_pers["width_map"]["groups"]
    assert g_base != g_pers, "--personalize on pure-dense model must shift layer/projection widths"

    late_base = [automap.WIDTH_BITS_20[w] for k, w in g_base.items() if any(f"layers.{l}." in k for l in (4, 5, 6))]
    late_pers = [automap.WIDTH_BITS_20[w] for k, w in g_pers.items() if any(f"layers.{l}." in k for l in (4, 5, 6))]
    assert float(np.mean(late_pers)) > float(np.mean(late_base)), (
        f"personalized dense late layers ({np.mean(late_pers):.3f}) must gain bits over baseline ({np.mean(late_base):.3f})"
    )


# ---------------------------------------------------------------------------------------------------- 5. Looped-MoE Fast Hybrid Sensitivity
def test_looped_hybrid_stratified_order_fusion_shard_merge_and_automap(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    # Stratified round-robin row ordering across domains
    doms = ["a", "a", "a", "b", "b", "c", "c", "c", "d"]
    order = looped_hybrid_sens.select_stratified_rr_order(doms, max_rows=6)
    assert len(order) == 6
    assert [doms[i] for i in order[:4]] == ["a", "b", "c", "d"]
    assert len(set(order)) == 6

    # Build a synthetic 1-bwd Fisher doc + synthetic QBG-16 direct shard payloads on a stub looped MoE
    m_loop = _make_stub_moe(tmp_path / "m_loop", n_layers=8, n_experts=8, loop=True)
    fisher_dir = _make_fisher_sens_dir(tmp_path / "f1bwd", m_loop)
    fisher_doc = json.loads((fisher_dir / "sensitivity.json").read_text(encoding="utf-8"))
    info = inspect_model(m_loop, fmt="2.0-dev")
    n_layers = info["n_layers"]
    units = list(info["units"])

    rng = np.random.default_rng(42)
    qbg_exp_dkl = {l: float(rng.uniform(0.05, 0.40)) for l in range(n_layers)}
    qbg_dense_dkl = {l: float(rng.uniform(0.02, 0.20)) for l in range(n_layers)}

    fused_1gpu = looped_hybrid_sens.fuse_qbg_direct_and_fisher(
        qbg_exp_dkl, qbg_dense_dkl, fisher_doc, units, n_layers=n_layers, depth_rebalance_beta=0.8,
    )
    assert fused_1gpu["schema"] == "fitq-sensitivity/2"
    assert fused_1gpu["method"] == "looped_qbg_fisher_hybrid"
    assert fused_1gpu["default_depth_rebalance_beta"] == pytest.approx(0.8)
    assert "head" in fused_1gpu["units"]
    assert "expert_fisher" in fused_1gpu and "route_counts" in fused_1gpu

    # Verify exact dmse_2m3 = mse(fq2) - mse(fq3) math and layer total conservation
    dmse_2m3 = float(automap.WIDTH_MSE_20["fq2"]) - float(automap.WIDTH_MSE_20["fq3"])
    for l in range(n_layers):
        gu_u = fused_1gpu["units"][f"L{l}.experts.gate_up"]
        dn_u = fused_1gpu["units"][f"L{l}.experts.down"]
        kl_diff = (gu_u["fq2"] - gu_u["fq3"]) + (dn_u["fq2"] - dn_u["fq3"])
        assert kl_diff == pytest.approx(qbg_exp_dkl[l], rel=1e-9)
        assert (gu_u["fq2"] + dn_u["fq2"]) == pytest.approx(
            (qbg_exp_dkl[l] / dmse_2m3) * float(automap.WIDTH_MSE_20["fq2"]), rel=1e-9
        )

    # Verify multi-GPU 2-shard merge matches 1-GPU run to < 1e-12
    s0 = tmp_path / "shard_0"
    s1 = tmp_path / "shard_1"
    row_toks = [100] * 16
    tot_tok = sum(row_toks)
    full_streams: dict[str, list[float]] = {}
    for l in range(n_layers):
        full_streams[f"qbg_exp_L{l:02d}"] = [qbg_exp_dkl[l] * tot_tok / 16.0] * 16
        full_streams[f"qbg_dense_L{l:02d}"] = [qbg_dense_dkl[l] * tot_tok / 16.0] * 16

    unit_uids = [u.uid for u in units]
    domains_f = sorted(fisher_doc["route_counts"].keys())
    for si, sdir in enumerate((s0, s1)):
        sdir.mkdir(parents=True)
        f_dir = sdir / "fisher"
        f_dir.mkdir(parents=True)
        my_ids = list(range(si, 16, 2))
        f_shard_path = f_dir / f"shard_{si}_of_2.json"
        f_shard_doc = {
            "format": fisher_sens.FISHER_SHARD_SCHEMA,
            "schema": fisher_sens.FISHER_SHARD_SCHEMA,
            "fitq_format": "2.0-dev",
            "method": fisher_sens.FISHER_METHOD,
            "model": str(m_loop),
            "shard": si,
            "num_shards": 2,
            "rows": len(my_ids),
            "seq_len": 100,
            "probes": 2,
            "seed": 0,
            "ref_spec": "fq3_eq",
            "specs": ["fq3_eq"],
            "within_layer_mode": "direct_fisher",
            "expert_accum_mode": "incoherent",
            "eb_k0": 64.0,
            "n_layers": n_layers,
            "n_experts": 8,
            "domains": domains_f,
            "row_domains": [domains_f[r % len(domains_f)] for r in my_ids],
            "row_global_ids": my_ids,
            "row_scored_tokens": [100] * len(my_ids),
            "kl_mask": {"mode": "all"},
            "unit_uids": unit_uids,
            "has_head": True,
            "a_unit_by_spec": {
                "fq3_eq": {
                    uid: [[math.sqrt(float(fisher_doc["units"][uid]["fq3"]) / float(automap.WIDTH_MSE_20["fq3"]))] * len(my_ids)] * 2
                    for uid in unit_uids
                }
            },
            "a_head_by_spec": {
                fisher_sens.DEFAULT_HEAD_SPEC: [
                    [math.sqrt(float(fisher_doc["units"]["head"]["fq4"]) / float(automap.WIDTH_MSE_20["fq4"]))] * len(my_ids)
                ] * 2
            },
            "route_counts": {
                d: {ls: [x // 2 for x in v] for ls, v in lmap.items()}
                for d, lmap in fisher_doc["route_counts"].items()
            },
            "routed_energy": None,
            "exp_fisher_dom": {
                k: {d: {ls: [x * 0.5 for x in v] for ls, v in lmap.items()} for d, lmap in dmap.items()}
                for k, dmap in fisher_doc["expert_fisher"]["by_domain"].items()
            },
            "exp_hits_dom": {
                d: {ls: [x // 2 for x in v] for ls, v in lmap.items()}
                for d, lmap in fisher_doc["expert_fisher"]["hits_by_domain"].items()
            },
        }
        f_shard_path.write_text(json.dumps(f_shard_doc), encoding="utf-8")
        hyb_shard_doc = {
            "format": looped_hybrid_sens.LOOPED_HYBRID_SHARD_SCHEMA,
            "schema": looped_hybrid_sens.LOOPED_HYBRID_SHARD_SCHEMA,
            "fitq_format": "2.0-dev",
            "method": looped_hybrid_sens.LOOPED_HYBRID_METHOD,
            "model": str(m_loop),
            "model_settings": None,
            "shard": si,
            "num_shards": 2,
            "depth_rebalance_beta": 0.8,
            "qbg": {
                "n_layers": n_layers,
                "qbg_rows": 16,
                "qbg_max_tokens": 1024,
                "bg_spec": "fq3_eq",
                "pert_spec": "fq2_eq",
                "row_global_ids": my_ids,
                "n_scored_by_row": [row_toks[r] for r in my_ids],
                "stream_kl_sums": {sn: [vals[r] for r in my_ids] for sn, vals in full_streams.items()},
            },
            "fisher_shard_path": str(f_shard_path),
        }
        (sdir / f"hybrid_shard_{si}_of_2.json").write_text(json.dumps(hyb_shard_doc), encoding="utf-8")

    merged_dir = tmp_path / "merged_hybrid"
    merged = looped_hybrid_sens.merge_looped_hybrid_shards([s0, s1], merged_dir)["document"]
    assert merged["method"] == "looped_qbg_fisher_hybrid"
    assert fisher_stage.detect_sensitivity_method(merged_dir) == ("looped_qbg_fisher_hybrid", "direct_fisher")
    assert fisher_stage.detect_default_depth_beta(merged_dir, "looped_qbg_fisher_hybrid") == pytest.approx(0.8)

    # Layer experts KL after 2-shard merge matches 1-GPU fusion identically (exact parity)!
    for l in range(n_layers):
        m_gu = merged["units"][f"L{l}.experts.gate_up"]
        m_dn = merged["units"][f"L{l}.experts.down"]
        assert (m_gu["fq2"] - m_gu["fq3"]) + (m_dn["fq2"] - m_dn["fq3"]) == pytest.approx(qbg_exp_dkl[l], rel=1e-8)
        assert m_gu["fq2"] == pytest.approx(fused_1gpu["units"][f"L{l}.experts.gate_up"]["fq2"], rel=1e-6)
        assert m_dn["fq2"] == pytest.approx(fused_1gpu["units"][f"L{l}.experts.down"]["fq2"], rel=1e-6)

    # End-to-end automap consumes merged looped_qbg_fisher_hybrid dir with default depth_rebalance_beta=0.8
    am_res = automap.generate(m_loop, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=merged_dir)
    assert am_res["summary"]["sensitivity_method"] == "looped_qbg_fisher_hybrid"
    assert am_res["summary"]["depth_rebalance_beta"] == pytest.approx(0.8)
    assert am_res["summary"]["depth_rebalance_layers"] == n_layers

    # Multi-GPU build_plan on looped MoE wires looped_hybrid_sens shard_merge cleanly
    cdir = _make_prebuilt_calib(tmp_path / "calib_loop")
    p_mg = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m_loop), str(tmp_path / "out_loop"), "--bpw", "3.2",
        "--calib", str(cdir), "--gpus", "0,1", "--dry-run",
    ]))
    st_mg = {s["name"]: s for s in p_mg["stages"]}
    assert st_mg["sensitivity"]["module"] == "fitq.budget.looped_hybrid_sens"
    assert st_mg["sensitivity"]["multi_gpu"]["mode"] == "shard_merge"
    assert [sh["shard"] for sh in st_mg["sensitivity"]["multi_gpu"]["shards"]] == ["0/2", "1/2"]

    # Planted-fault control: missing shard fails loudly
    with pytest.raises(fisher_sens.FisherSensitivityError):
        looped_hybrid_sens.merge_looped_hybrid_shards([s0], tmp_path / "bad_merge")


# ---------------------------------------------------------------------------------------------------- 6. out_signs & in_signs Byte Accounting Accuracy
def test_automap_storage_bytes_includes_exact_out_signs_and_in_signs(tmp_path: Path):
    m = _make_stub_moe(tmp_path / "m_bytes", n_layers=4, n_experts=8, hidden=512, inter=256, vocab=1024)
    info20 = inspect_model(m, fmt="2.0-dev")
    info10 = inspect_model(m, fmt="1.0")

    # Exact byte match against fitq.format.header.part_sizes for every single trunk unit & lm_head
    for u in info20["units"]:
        assert u.out_signs_bytes > 0, f"trunk unit {u.uid} must include non-zero out_signs_bytes"
        if u.is_expert:
            n_e = info20["n_experts"]
            per_n = u.out_rows // n_e
            per_k = u.in_dim
            for w_key, kind in (("fq3", "packed"), ("8", "plain8")):
                rec = {
                    "kind": kind,
                    "shape": [per_n, per_k],
                    "rot_out": 128,
                    "scale_dtype": "fp32",
                    **({"code": w_key} if kind == "packed" else {}),
                }
                exact_bytes = n_e * sum(fq_header.part_sizes(rec, snapshot="2.0-dev", version=2).values())
                assert u.storage_bytes(w_key) == pytest.approx(float(exact_bytes), abs=1e-6), (
                    f"{u.uid}@{w_key}: storage_bytes={u.storage_bytes(w_key)} != exact part_sizes={exact_bytes}"
                )
        else:
            if len(u.keys) == 1:
                for w_key, kind in (("fq4", "packed"), ("8", "plain8")):
                    rec = {
                        "kind": kind,
                        "shape": [u.out_rows, u.in_dim],
                        "rot_out": 128,
                        "scale_dtype": "fp32",
                        **({"code": w_key} if kind == "packed" else {}),
                    }
                    exact_bytes = sum(fq_header.part_sizes(rec, snapshot="2.0-dev", version=2).values())
                    assert u.storage_bytes(w_key) == pytest.approx(float(exact_bytes), abs=1e-6)

    # lm_head has rot_out=1 -> ZERO out_signs bytes!
    hu20 = info20["lm_head_unit"]
    assert hu20 is not None and hu20.out_signs_bytes == 0
    rec_head = {"kind": "plain8", "shape": [hu20.out_rows, hu20.in_dim], "rot_out": 1, "scale_dtype": "fp32"}
    assert hu20.storage_bytes("8") == pytest.approx(
        float(sum(fq_header.part_sizes(rec_head, snapshot="2.0-dev", version=2).values())), abs=1e-6
    )

    # Verify out_signs_bytes and in_signs_bytes are exposed and non-zero
    assert info20["out_signs_bytes"] > 0.0
    assert info20["in_signs_bytes"] > 0.0
    # 2.0-dev vs 1.0 scale delta remains EXACTLY +2 B per output row (out_signs identical across 1.0 & 2.0-dev)
    for u2, u1 in zip(info20["units"], info10["units"]):
        assert u2.out_signs_bytes == u1.out_signs_bytes
        assert u2.storage_bytes("fq4") - u1.storage_bytes("4") == pytest.approx(float(u1.out_rows * 2), abs=1e-6)

    # Verify global_alloc per-expert byte accounting includes out_signs cleanly (matches automap predicted bytes!)
    sdir = _make_fisher_sens_dir(tmp_path / "sens_b", m)
    res_pe = automap.generate(m, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=sdir)
    wm_groups = res_pe["width_map"]["groups"]
    recomputed_trunk = 0.0
    for u in info20["units"]:
        if u.is_expert:
            n_e = info20["n_experts"]
            per_n = u.out_rows // n_e
            per_k = u.in_dim
            base_k, suf = u.keys[0].rsplit(".", 1)
            for e in range(n_e):
                wk = wm_groups.get(f"{base_k}.{e}.{suf}", wm_groups.get(u.keys[0]))
                kind = "plain8" if wk == "8" else "packed"
                rec = {
                    "kind": kind, "shape": [per_n, per_k], "rot_out": 128, "scale_dtype": "fp32",
                    **({"code": wk} if kind == "packed" else {}),
                }
                recomputed_trunk += float(sum(fq_header.part_sizes(rec, snapshot="2.0-dev", version=2).values()))
        else:
            wk = wm_groups[u.keys[0]]
            recomputed_trunk += float(u.storage_bytes(wk))

    head_w = res_pe["summary"]["head_width"]
    head_wk = next(k for k, v in automap.WIDTH_CODE_20.items() if v == head_w)
    recomputed_text_bytes = info20["fixed_text_non_head_bytes"] + hu20.storage_bytes(head_wk) + recomputed_trunk
    assert res_pe["summary"]["text_gpu_vram_gib"] == pytest.approx(recomputed_text_bytes / float(mem.GIB), abs=1e-4)


# ---------------------------------------------------------------------------------------------------- 7. Cross-Layer Safe Floor (-0.5 bpw) + K=3 Personalization
def test_safe_floor_index_edge_cases():
    w_order = automap.WIDTH_ORDER_20
    w_bits = automap.WIDTH_BITS_20
    # Already at lowest allowed -> 0 drop
    assert modes.safe_floor_index(w_order, 0, w_bits) == 0
    # Mid-ladder 0.5-bit step -> exact -0.5 bpw (-1 step)
    i_fq3 = w_order.index("fq3")
    assert w_order[modes.safe_floor_index(w_order, i_fq3, w_bits)] == "fq2p5"
    # Low-rate 0.25-bit step -> -1 step (-0.25 bpw <= 0.5 bpw)
    i_fq2 = w_order.index("fq2")
    assert w_order[modes.safe_floor_index(w_order, i_fq2, w_bits)] == "fq1p75"
    # Top plain8 -> 0 drop (dropping to fq6 would be -2.0 bpw > 0.5 bpw)
    i_p8 = w_order.index("8")
    assert w_order[modes.safe_floor_index(w_order, i_p8, w_bits)] == "8"
    # Mean-based layer safe floor: always within [mean - 0.5, mean] on [0.5, 6.0]
    assert modes.safe_floor_width_from_mean(w_order, 3.00, w_bits) == "fq2p5"
    assert modes.safe_floor_width_from_mean(w_order, 3.25, w_bits) == "fq3"
    assert modes.safe_floor_width_from_mean(w_order, 2.45, w_bits) == "fq2"
    assert modes.safe_floor_width_from_mean(w_order, 0.50, w_bits) == "fq0p5"
    # Planted-fault control: invalid personal_layer_weight rejected loudly
    for bad in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            modes.validate_personal_layer_weight(bad)


def _layer_expert_mean_bits(groups: dict[str, str], n_layers: int, n_experts: int) -> dict[int, float]:
    w_bits = automap.WIDTH_BITS_20
    by_l: dict[int, list[float]] = {l: [] for l in range(n_layers)}
    for k, w in groups.items():
        if ".experts." not in k:
            continue
        parts = k.split(".")
        l_idx = int(parts[parts.index("layers") + 1])
        tok = parts[parts.index("experts") + 1]
        if tok.isdigit():
            by_l[l_idx].append(float(w_bits[w]))
        else:
            by_l[l_idx].extend([float(w_bits[w])] * n_experts)
    return {l: float(np.mean(vs)) for l, vs in by_l.items() if vs}


def test_personalize_cross_layer_safe_floor_and_k3_moe(tmp_path: Path):
    n_layers, n_experts = 10, 16
    m = _make_stub_moe(tmp_path / "m_xl", n_layers=n_layers, n_experts=n_experts)

    def _gen_fn(l, n_e, doms):
        rf, rh = {}, {}
        for d in doms:
            rh[d] = [500 if e >= 12 else 20 for e in range(n_e)]
            rf[d] = [5000.0 if e >= 12 else 10.0 for e in range(n_e)]
        return rf, rh

    def _pers_fn(l, n_e, doms):
        rf, rh = {}, {}
        for d in doms:
            rh[d] = [1000 if e < 2 else 1 for e in range(n_e)]
            rf[d] = [1e6 if e < 2 else 1e-2 for e in range(n_e)]
        return rf, rh

    s_gen = _make_fisher_sens_dir(tmp_path / "sens_gen_xl", m, expert_weights_fn=_gen_fn)
    s_pers = _make_fisher_sens_dir(tmp_path / "sens_pers_xl", m, expert_weights_fn=_pers_fn)

    # Opposing cross-layer curves: general favors early layers 0..4, personal strongly favors late layers 5..9 (1000x vs 1e-4x)
    for sdir, late_heavy in ((s_gen, False), (s_pers, True)):
        sp = sdir / "sensitivity.json"
        doc = json.loads(sp.read_text(encoding="utf-8"))
        for uid, curve in doc["units"].items():
            if uid == "head":
                continue
            l_idx = int(uid.split(".")[0][1:])
            if late_heavy:
                mult = 1000.0 if l_idx >= 5 else 1e-4
            else:
                if l_idx < 5:
                    mult = 20.0
                else:
                    mult = 0.05 if "attn" in uid else 1.0
            doc["units"][uid] = {w: float(v) * mult for w, v in curve.items()}
        sp.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    res_gen = automap.generate(m, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=s_gen)
    g_gen = res_gen["width_map"]["groups"]
    gen_layer_means = _layer_expert_mean_bits(g_gen, n_layers, n_experts)
    w_bits = automap.WIDTH_BITS_20
    ladder = list(automap._PEREXPERT_CAND_WIDTHS_20)

    for lw in (0.5, 1.0):
        res_p = automap.generate(
            m, bpw=3.2, fmt="2.0-dev", alloc="sensitivity",
            sensitivity_dir=s_gen, personal_sensitivity_dir=s_pers,
            max_expert_codes_per_layer=3, personal_layer_weight=lw,
        )
        sp_sum = res_p["summary"]
        assert sp_sum["cross_layer_safe_floor"] is True
        assert sp_sum["personal_layer_weight"] == pytest.approx(lw)
        assert sp_sum["expert_safe_floor"] is True
        assert sp_sum["max_expert_codes_per_layer"] == 3
        assert sp_sum["expert_codes_per_layer_max"] <= 3

        g_p = res_p["width_map"]["groups"]
        # 1. No dense/attention unit EVER drops > 0.5 bpw below general-calibration baseline (even at lw=1.0!)
        for k, w_g in g_gen.items():
            if ".experts." in k:
                continue
            assert k in g_p
            drop = float(w_bits[w_g]) - float(w_bits[g_p[k]])
            assert drop <= 0.5 + 1e-9, f"lw={lw}: dense/attn unit {k} dropped {drop:.3f} bpw ({w_g} -> {g_p[k]})"

        # 2. No MoE layer mean or lowest expert code drops > 0.5 bpw below general baseline, and all respect K=3 consecutive safe floor
        p_layer_means = _layer_expert_mean_bits(g_p, n_layers, n_experts)
        by_layer_codes = global_alloc.count_expert_codes_per_layer(res_p["width_map"])
        for l in range(n_layers):
            drop_l = gen_layer_means[l] - p_layer_means[l]
            assert drop_l <= 0.5 + 1e-9, f"lw={lw}: MoE L{l} mean dropped {drop_l:.3f} bpw ({gen_layer_means[l]:.3f} -> {p_layer_means[l]:.3f})"
            cs = sorted(by_layer_codes[l], key=lambda c: w_bits[c])
            idxs = [ladder.index(c) for c in cs]
            assert len(idxs) <= 3, f"lw={lw}: L{l} exceeded K=3 codes: {cs}"
            assert (idxs[-1] - idxs[0]) <= 2, f"lw={lw}: L{l} codes {cs} outside K=3 consecutive [floor,+0.5,+1.0] window"
            assert float(w_bits[cs[0]]) >= gen_layer_means[l] - 0.5 - 1e-9, (
                f"lw={lw}: L{l} cold-expert code {cs[0]} dropped >0.5 bpw below general mean {gen_layer_means[l]:.3f}"
            )

        # 3. Late layers (5..9, heavily used by personal logs) genuinely get boosted on BOTH experts and attention!
        late_exp_gen = float(np.mean([gen_layer_means[l] for l in range(5, n_layers)]))
        late_exp_p = float(np.mean([p_layer_means[l] for l in range(5, n_layers)]))
        assert late_exp_p > late_exp_gen + 0.05, f"lw={lw}: personal late MoE layers ({late_exp_p:.3f}) did not boost over baseline ({late_exp_gen:.3f})"

        late_attn_gen = float(np.mean([w_bits[w] for k, w in g_gen.items() if ".self_attn." in k and any(f"layers.{l}." in k for l in range(5, n_layers))]))
        late_attn_p = float(np.mean([w_bits[w] for k, w in g_p.items() if ".self_attn." in k and any(f"layers.{l}." in k for l in range(5, n_layers))]))
        assert late_attn_p >= late_attn_gen, f"lw={lw}: personal late attention ({late_attn_p:.3f}) regressed vs baseline ({late_attn_gen:.3f})"

        # 4. Personal hot experts (0, 1) get strictly higher bits than personal cold experts (12..15)
        hot_b, cold_b = [], []
        for k, w in g_p.items():
            if ".experts." not in k:
                continue
            parts = k.split(".")
            tok = parts[parts.index("experts") + 1]
            if tok.isdigit():
                ei = int(tok)
                if ei in (0, 1):
                    hot_b.append(w_bits[w])
                elif ei >= 12:
                    cold_b.append(w_bits[w])
        assert hot_b and cold_b and float(np.mean(hot_b)) > float(np.mean(cold_b))

    # CLI plan_signature tracks --personal-layer-weight distinctly
    cdir = _make_prebuilt_calib(tmp_path / "calib_xl")
    pdata = tmp_path / "pers_xl.jsonl"
    pdata.write_text('{"text": "coding session"}\n', encoding="utf-8")
    p50 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(tmp_path / "out_p50"), "--bpw", "3.2", "--personalize", str(pdata),
        "--max-expert-codes", "3", "--personal-layer-weight", "0.5",
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    p100 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(tmp_path / "out_p100"), "--bpw", "3.2", "--personalize", str(pdata),
        "--max-expert-codes", "3", "--personal-layer-weight", "1.0",
        "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert fq_quantize.plan_signature(p50) != fq_quantize.plan_signature(p100)


def test_personalize_cross_layer_safe_floor_dense_100pct(tmp_path: Path):
    """On a pure-dense model at 100% personal weight, NO unit drops > 0.5 bpw while personal-heavy layers boost."""
    root = tmp_path / "m_dense_xl"
    root.mkdir(parents=True, exist_ok=True)
    n_layers, hidden, inter, vocab = 8, 512, 1024, 1024
    cfg = {
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": hidden,
        "intermediate_size": inter, "num_hidden_layers": n_layers, "num_attention_heads": 8,
        "num_key_value_heads": 4, "head_dim": hidden // 8, "vocab_size": vocab, "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (vocab, hidden), "model.norm.weight": (hidden,), "lm_head.weight": (vocab, hidden),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}"
        shapes[f"{p}.input_layernorm.weight"] = (hidden,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (hidden,)
        shapes[f"{p}.self_attn.q_proj.weight"] = (hidden, hidden)
        shapes[f"{p}.self_attn.k_proj.weight"] = (hidden // 2, hidden)
        shapes[f"{p}.self_attn.v_proj.weight"] = (hidden // 2, hidden)
        shapes[f"{p}.self_attn.o_proj.weight"] = (hidden, hidden)
        shapes[f"{p}.mlp.gate_proj.weight"] = (inter, hidden)
        shapes[f"{p}.mlp.up_proj.weight"] = (inter, hidden)
        shapes[f"{p}.mlp.down_proj.weight"] = (hidden, inter)
    _write_safetensors_headers(root / "model.safetensors", shapes)

    info = inspect_model(root, fmt="2.0-dev")
    mse_by_w = automap.WIDTH_MSE_20

    def _write_s(sdir: Path, late_heavy: bool) -> Path:
        sdir.mkdir(parents=True, exist_ok=True)
        units_out = {}
        for u in info["units"]:
            sc = (1000.0 if u.layer >= 4 else 1e-4) if late_heavy else (50.0 if u.layer < 4 else 1.0)
            units_out[u.uid] = {w: sc * float(mse_by_w[w]) for w in automap.WIDTH_ORDER_20}
        units_out["head"] = {w: 0.05 * float(mse_by_w[w]) for w in automap.WIDTH_ORDER_20}
        (sdir / "sensitivity.json").write_text(json.dumps({"schema": "fitq-sensitivity/2", "method": "fisher_1bwd", "fitq_format": "2.0-dev", "units": units_out}, indent=2), encoding="utf-8")
        return sdir

    s_gen = _write_s(tmp_path / "sg_d", late_heavy=False)
    s_pers = _write_s(tmp_path / "sp_d", late_heavy=True)
    res_gen = automap.generate(root, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=s_gen)
    res_p100 = automap.generate(
        root, bpw=3.2, fmt="2.0-dev", alloc="sensitivity",
        sensitivity_dir=s_gen, personal_sensitivity_dir=s_pers, personal_layer_weight=1.0,
    )
    g_gen, g_p = res_gen["width_map"]["groups"], res_p100["width_map"]["groups"]
    w_bits = automap.WIDTH_BITS_20
    for k, wg in g_gen.items():
        drop = float(w_bits[wg]) - float(w_bits[g_p[k]])
        assert drop <= 0.5 + 1e-9, f"dense unit {k} dropped {drop:.3f} bpw ({wg} -> {g_p[k]}) at 100% personal weight"
    late_gen = float(np.mean([w_bits[w] for k, w in g_gen.items() if any(f"layers.{l}." in k for l in range(4, 8))]))
    late_p = float(np.mean([w_bits[w] for k, w in g_p.items() if any(f"layers.{l}." in k for l in range(4, 8))]))
    assert late_p > late_gen + 0.1, f"late dense layers ({late_p:.3f}) must boost over general ({late_gen:.3f})"


def test_personalize_looped_model_uses_looped_hybrid_sens(tmp_path: Path):
    """Looped models must run looped_hybrid_sens (not plain fisher_sens) for sensitivity_personal."""
    pers_dir = tmp_path / "pers_pre"
    pers_dir.mkdir()
    common = dict(
        personal_data=pers_dir, is_prebuilt=True, model_dir=tmp_path / "m",
        work_dir=tmp_path / "w", stage_device="cuda:0", gpus=["0", "1"],
        opts={}, offload_argv=[], eff_seq_len=2048, eff_calib_rows=128,
        pack_mode="single", no_stitch=True, trust_remote_code=False,
        seed_explicit=False, seed_val=0, max_host_ram_bytes=None, fitq_fmt="2.0-dev",
    )
    st_looped, _ = modes.build_personal_calibration_stages(**common, uses_looped_hybrid=True)
    assert len(st_looped) == 1 and st_looped[0]["name"] == "sensitivity_personal"
    assert st_looped[0]["module"] == "fitq.budget.looped_hybrid_sens"
    assert "--qbg-rows" in st_looped[0]["argv"] and "--depth-rebalance-beta" in st_looped[0]["argv"]
    assert all("--qbg-rows" in sh["argv"] for sh in st_looped[0]["multi_gpu"]["shards"])

    st_std, _ = modes.build_personal_calibration_stages(**common, uses_looped_hybrid=False)
    assert st_std[0]["module"] == "fitq.budget.fisher_sens"
    assert "--qbg-rows" not in st_std[0]["argv"]

