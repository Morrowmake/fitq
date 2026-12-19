# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive CPU unit tests + planted-fault controls for the Unified FITQ 1.0 Allocator Overhaul.

Covers:
  1. Exact DP knapsack optimality vs greedy on tight byte budgets + strict cap compliance.
  2. lm_head policy: pinned plain8 in --alloc fast (and when unmeasured); unlocked {t6, plain8} in
     --alloc sensitivity when head curve is present; fitq quantize passes --head t6 / plain8.
  3. tie_word_embeddings=true (missing lm_head.weight) adds untied lm_head to disk & GPU VRAM.
  4. --include-vision-vram counts 1x int8row on disk and 2x BF16 expanded VRAM on GPU.
  5. PLE n-gram table defaults to int8row in automap & quantize; mixers/ple_proj pinned to plain8.
  6. Universal tiny-exact protection under --protect auto when model settings protect is None.
  7. Generic fallback pins tiny (min(shape) < 16), non-16-aligned 2D weights, and router/gate/Mamba/MLA norms to exact.
  8. L0 / L_last soft floor holds >= 3.5-bit on tight budgets and relaxes only when infeasible.
  9. fitq quantize --quality max stage ordering + real CPU end-to-end auto_sensitivity sweep on tiny Llama.
 10. Audit Fix #1: plan.write_map & plan.plan_widths handle head t6/6p/t5 & emit t6 instead of legacy pdf6.
 11. Audit Fix #2: full sensitivity unit aliases (la_in/out, sh_in/out, mix_attn, ple, head) + calibrated scale
     for unmatched units (eliminating 10^8x unit mismatch).
 12. Audit Fix #3: active_read_gb_1u / active_read_gb_8u include lm_head storage bytes / users.
 13. Audit Fix #4: multi-GPU replicated weights (embed/norms/routers/vision) 1x per card + MLA state_replicated
     + generic HF DeltaNet / Mamba recurrent+conv state estimation.
 14. Audit Fix #5: calc.py _measured_widths never silently clamps positive non-exact damage to 0.0.
 15. Unified rules.py single source of truth imported across automap, calc, cli.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import types
from pathlib import Path

import pytest
import torch


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_prebuilt_calib(path: Path, n_rows: int = 4, seq_len: int = 16, vocab: int = 64) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(42)
    ids = torch.randint(0, vocab, (n_rows, seq_len), generator=g, dtype=torch.int64)
    torch.save(ids, path / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "text_id": f"ingest_{sha[:16]}",
        "rows": n_rows,
        "base_rows": max(1, n_rows // 2),
        "seq_len": seq_len,
        "files": {"tokens.pt": {"rows": n_rows, "seq_len": seq_len, "ids_sha256": sha}},
    }))
    return path


def _make_dense_headers(
    model_dir: Path,
    *,
    n_layers: int = 8,
    D: int = 1024,
    I: int = 3072,
    V: int = 32768,
    tied: bool = False,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": D // 16,
        "vocab_size": V,
        "tie_word_embeddings": tied,
    }))
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
    }
    if not tied:
        tensors["lm_head.weight"] = ([V, D], "BF16")
    for L in range(n_layers):
        p = f"model.layers.{L}."
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 4, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 4, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([D, I], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    _write_st_header(model_dir / "model.safetensors", tensors)


def _make_flash_next_like_headers(model_dir: Path, n_layers: int = 4) -> None:
    """Synthetic Flash-Next (qwen4_exp) checkpoint with linear_attn, shared, mixers, ple_proj, PLE table & vision."""
    model_dir.mkdir(parents=True, exist_ok=True)
    D, Ie, Is, V, E = 512, 256, 512, 8192, 16
    layer_types = ["linear_attention" if L % 2 == 0 else "full_attention" for L in range(n_layers)]
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": n_layers,
            "hidden_size": D,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "num_experts": E,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": Ie,
            "shared_expert_intermediate_size": Is,
            "vocab_size": V,
            "layer_types": layer_types,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "indexer_num_kv_heads": 1,
            "indexer_head_dim": 64,
        },
    }))
    tensors: dict[str, tuple[list[int], str]] = {
        "model.language_model.embed_tokens.weight": ([V, D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
        "model.language_model.norm.weight": ([D], "BF16"),
        "model.visual.blocks.0.proj.weight": ([1024, 1024], "BF16"),
        "model.visual.norm.weight": ([1024], "BF16"),
    }
    for L in range(n_layers):
        p = f"model.language_model.layers.{L}."
        if layer_types[L] == "linear_attention":
            tensors[p + "linear_attn.in_proj_qkv.weight"] = ([D * 2, D], "BF16")
            tensors[p + "linear_attn.in_proj_z.weight"] = ([D, D], "BF16")
            tensors[p + "linear_attn.out_proj.weight"] = ([D, D], "BF16")
            tensors[p + "linear_attn.in_proj_a.weight"] = ([16, D], "BF16")
            tensors[p + "linear_attn.in_proj_b.weight"] = ([16, D], "BF16")
            tensors[p + "linear_attn.conv1d.weight"] = ([D * 2, 1, 4], "BF16")
            tensors[p + "linear_attn.A_log"] = ([16], "F32")
            tensors[p + "linear_attn.dt_bias"] = ([16], "BF16")
        else:
            tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
            tensors[p + "self_attn.k_proj.weight"] = ([128, D], "BF16")
            tensors[p + "self_attn.v_proj.weight"] = ([128, D], "BF16")
            tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "attn_hyper_connection.input_mix_weight_down.weight"] = ([64, D], "BF16")
        tensors[p + "attn_hyper_connection.input_mix_weight_up.weight"] = ([D, 64], "BF16")
        tensors[p + "attn_hyper_connection.block_inject_weight.weight"] = ([4, D], "BF16")
        tensors[p + "mlp.shared_expert.gate_proj.weight"] = ([Is, D], "BF16")
        tensors[p + "mlp.shared_expert.up_proj.weight"] = ([Is, D], "BF16")
        tensors[p + "mlp.shared_expert.down_proj.weight"] = ([D, Is], "BF16")
        tensors[p + "mlp.shared_expert_gate.weight"] = ([1, D], "BF16")
        tensors[p + "mlp.gate.weight"] = ([E, D], "BF16")
        tensors[p + "mlp.experts.gate_up_proj"] = ([E, 2 * Ie, D], "BF16")
        tensors[p + "mlp.experts.down_proj"] = ([E, D, Ie], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    # PLE n-gram table + projections on layer 1
    p1 = "model.language_model.layers.1."
    tensors[p1 + "ple.key_proj.weight"] = ([256, D], "BF16")
    tensors[p1 + "ple.value_proj.weight"] = ([D, 256], "BF16")
    tensors[p1 + "ple.ple_embedding.ngram_embedding.shard_0.weight"] = ([16384, 256], "BF16")
    _write_st_header(model_dir / "model.safetensors", tensors)


def _make_real_tiny_llama_ckpt(model_dir: Path, n_layers: int = 2, D: int = 32, I: int = 64, V: int = 64) -> None:
    """Create a real tiny LlamaForCausalLM safetensors checkpoint loadable on CPU by arch.load_arch."""
    from safetensors.torch import save_file

    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "vocab_size": V,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "attention_bias": False,
        "mlp_bias": False,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg))
    g = torch.Generator().manual_seed(7)

    def w(shape):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.08).to(torch.bfloat16)

    tensors = {
        "model.embed_tokens.weight": w((V, D)),
        "lm_head.weight": w((V, D)),
        "model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
    }
    for L in range(n_layers):
        p = f"model.layers.{L}."
        tensors[p + "self_attn.q_proj.weight"] = w((D, D))
        tensors[p + "self_attn.k_proj.weight"] = w((D // 2, D))
        tensors[p + "self_attn.v_proj.weight"] = w((D // 2, D))
        tensors[p + "self_attn.o_proj.weight"] = w((D, D))
        tensors[p + "mlp.gate_proj.weight"] = w((I, D))
        tensors[p + "mlp.up_proj.weight"] = w((I, D))
        tensors[p + "mlp.down_proj.weight"] = w((D, I))
        tensors[p + "input_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    save_file(tensors, str(model_dir / "model.safetensors"))


# ---------------------------------------------------------------------------------------------------- 1. Exact DP
def test_exact_dp_knapsack_beats_greedy_and_obeys_strict_cap(tmp_path):
    """Exact DP + polish beats pure greedy on a classic tight-budget knapsack AND obeys strict caps."""
    from fitq.budget import automap

    # Classic knapsack trap:
    #   Unit A: delta_bytes = 60, damage saving = 60 (ratio 1.000) -> greedy takes A and wastes 20 bytes
    #   Unit B: delta_bytes = 40, damage saving = 39 (ratio 0.975)
    #   Unit C: delta_bytes = 40, damage saving = 39 (ratio 0.975)
    #   Slack budget = 80 bytes -> exact DP takes B + C (saving 78 > 60) with 0 wasted bytes!
    # storage_bytes(4) - storage_bytes(2) = numel * (2/8) = numel / 4 -> numel = 4 * delta_bytes
    uA = automap.AllocUnit("A", 0, "mlp", ("a",), numel=240, out_rows=0, importance=1.0)
    uB = automap.AllocUnit("B", 1, "mlp", ("b",), numel=160, out_rows=0, importance=1.0)
    uC = automap.AllocUnit("C", 2, "mlp", ("c",), numel=160, out_rows=0, importance=1.0)
    units = [uA, uB, uC]
    allowed = {"A": ("2", "4"), "B": ("2", "4"), "C": ("2", "4")}
    dmg = {
        "A": {"2": 100.0, "4": 40.0},  # saving 60 for 60 bytes
        "B": {"2": 100.0, "4": 61.0},  # saving 39 for 40 bytes
        "C": {"2": 100.0, "4": 61.0},  # saving 39 for 40 bytes
    }
    min_b = sum(u.storage_bytes("2") for u in units)  # 60 + 40 + 40 = 140
    budget = min_b + 80.0  # 220 bytes

    pos_dp, used_dp = automap._solve_exact_dp_with_polish(
        units, allowed, lambda u, w: dmg[u.uid][w], budget, strict_cap=True
    )
    dp_cost = sum(dmg[u.uid][allowed[u.uid][pos_dp[u.uid]]] for u in units)
    assert used_dp <= budget + 1e-6
    assert (pos_dp["A"], pos_dp["B"], pos_dp["C"]) == (0, 1, 1), pos_dp
    assert dp_cost == pytest.approx(100.0 + 61.0 + 61.0)  # 222 vs greedy's 240!

    # End-to-end strict cap check on --target-gb and --vram
    mdir = tmp_path / "dense_cap"
    _make_dense_headers(mdir)
    g_gb = automap.generate(mdir, target_gb=0.11)
    assert g_gb["summary"]["solver"] == "dp_knapsack"
    assert g_gb["summary"]["predicted_gb"] <= 0.11 + 1e-6
    g_vram = automap.generate(mdir, vram_gib=4.0, cards=1, context_tokens=2048, reserve_gib=1.0)
    assert g_vram["summary"]["serving_vram"]["fits"] is True


# ---------------------------------------------------------------------------------------------------- 2. lm_head policy
def test_lm_head_fast_vs_sensitivity_and_quantize_flag(tmp_path, capsys):
    """lm_head stays plain8 in --alloc fast (and when unmeasured); unlocks {t6, plain8} in sensitivity mode;
    fitq quantize passes --head t6 automatically when selected."""
    from fitq import quantize
    from fitq.budget import automap

    mdir = tmp_path / "dense_head"
    _make_dense_headers(mdir, n_layers=4, D=512, I=1536, V=32768)
    calib = _make_prebuilt_calib(tmp_path / "calib")

    # 1. --alloc fast -> lm_head pinned to plain8, NOT in width_map["groups"]
    g_fast = automap.generate(mdir, bpw=3.5, alloc="fast")
    assert g_fast["summary"]["head_width"] == "plain8"
    assert "lm_head" not in g_fast["width_map"]["groups"]

    # 2. --alloc sensitivity WITHOUT head row -> lm_head stays pinned to plain8
    sens_no_head = tmp_path / "sens_no_head"
    sens_no_head.mkdir()
    rows = {f"L{L}.mlp_in": {"3": 0.01, "4": 0.0025, "t6": 0.0002, "8": 0.00005} for L in range(4)}
    (sens_no_head / "s.json").write_text(json.dumps({"units": rows}))
    g_no_head = automap.generate(mdir, bpw=3.5, alloc="sensitivity", sensitivity_dir=sens_no_head)
    assert g_no_head["summary"]["head_width"] == "plain8"

    # 3. --alloc sensitivity WITH cheap-t6 head row -> selects t6 and quantize passes --head t6!
    sens_t6 = tmp_path / "sens_t6"
    sens_t6.mkdir()
    rows_t6 = {}
    for L in range(4):
        rows_t6[f"L{L}.mlp_in"] = {"3": 0.05, "4": 0.012, "t6": 0.001, "8": 0.0002}
        rows_t6[f"L{L}.mlp_out"] = {"3": 0.05, "4": 0.012, "t6": 0.001, "8": 0.0002}
        rows_t6[f"L{L}.attn_in"] = {"3.5": 0.04, "4": 0.02, "t6": 0.002, "8": 0.0004}
        rows_t6[f"L{L}.attn_out"] = {"3.5": 0.04, "4": 0.02, "t6": 0.002, "8": 0.0004}
    rows_t6["head"] = {"t6": 0.00002, "8": 0.00001}  # tiny t6 penalty -> DP prefers t6 to upgrade trunk!
    (sens_t6 / "s.json").write_text(json.dumps({"units": rows_t6}))

    # 3a. Under --bpw, trunk bits are fixed so lm_head stays plain8 (saved head bytes aren't reinvested into trunk)
    g_bpw = automap.generate(mdir, bpw=3.5, alloc="sensitivity", sensitivity_dir=sens_t6)
    assert g_bpw["summary"]["head_width"] == "plain8"

    # 3b. Under --target-gb (or --vram), DP sensitivity-prices lm_head in {t6, plain8} to reinvest bytes into trunk!
    tgb = round(g_bpw["summary"]["disk_gb"], 4)
    g_t6 = automap.generate(mdir, target_gb=tgb, alloc="sensitivity", sensitivity_dir=sens_t6)
    assert g_t6["summary"]["head_width"] == "t6"
    assert "lm_head" not in g_t6["width_map"]["groups"]

    assert quantize.main([
        "--format", "1.0",
        "--model", str(mdir), "--out", str(tmp_path / "out_t6"), "--text", str(calib),
        "--target-gb", str(tgb), "--alloc", "sensitivity", "--sensitivity", str(sens_t6), "--dry-run",
    ]) == 0
    qp_t6 = json.loads(capsys.readouterr().out)
    conv_argv = next(s["argv"] for s in qp_t6["stages"] if s["name"] == "convert")
    assert conv_argv[conv_argv.index("--head") + 1] == "t6"

    # 4. Planted control: expensive-t6 head row -> DP keeps head at plain8 and quantize passes --head plain8!
    sens_p8 = tmp_path / "sens_p8"
    sens_p8.mkdir()
    rows_p8 = dict(rows_t6, head={"t6": 5.0, "8": 0.00001})
    (sens_p8 / "s.json").write_text(json.dumps({"units": rows_p8}))
    g_p8 = automap.generate(mdir, target_gb=tgb, alloc="sensitivity", sensitivity_dir=sens_p8)
    assert g_p8["summary"]["head_width"] == "plain8"
    assert quantize.main([
        "--format", "1.0",
        "--model", str(mdir), "--out", str(tmp_path / "out_p8"), "--text", str(calib),
        "--target-gb", str(tgb), "--alloc", "sensitivity", "--sensitivity", str(sens_p8), "--dry-run",
    ]) == 0
    qp_p8 = json.loads(capsys.readouterr().out)
    conv_argv_p8 = next(s["argv"] for s in qp_p8["stages"] if s["name"] == "convert")
    assert conv_argv_p8[conv_argv_p8.index("--head") + 1] == "plain8"


# ---------------------------------------------------------------------------------------------------- 3. Tied embeddings
def test_tied_word_embeddings_adds_untied_lm_head_to_disk_and_vram(tmp_path):
    """tie_word_embeddings=true (no lm_head.weight in safetensors) accounts for untied lm_head in disk & VRAM."""
    from fitq.budget import automap

    d_tied = tmp_path / "tied"
    d_untied = tmp_path / "untied"
    _make_dense_headers(d_tied, n_layers=4, D=1024, I=2048, V=131072, tied=True)
    _make_dense_headers(d_untied, n_layers=4, D=1024, I=2048, V=131072, tied=False)

    info_t = automap.inspect_model(d_tied)
    info_u = automap.inspect_model(d_untied)
    assert info_t["tied_embeddings"] is True
    assert info_u["tied_embeddings"] is False
    assert info_t["lm_head_bytes_plain8"] == info_u["lm_head_bytes_plain8"] > 130_000_000
    assert info_t["fixed_text_vram_bytes"] == info_u["fixed_text_vram_bytes"]

    g_t = automap.generate(d_tied, bpw=4.0)
    g_u = automap.generate(d_untied, bpw=4.0)
    assert g_t["summary"]["disk_gb"] == pytest.approx(g_u["summary"]["disk_gb"], abs=1e-4)
    assert g_t["summary"]["text_gpu_vram_gib"] == pytest.approx(g_u["summary"]["text_gpu_vram_gib"], abs=1e-4)


# ---------------------------------------------------------------------------------------------------- 4. Vision 2x VRAM
def test_include_vision_vram_1x_disk_vs_2x_bf16_vram(tmp_path):
    """--vision int8 sizes vision 1x int8row on disk, and 2x BF16 in GPU VRAM under --include-vision-vram."""
    from fitq.budget import automap, memory as mem

    fn_dir = tmp_path / "fn_vis"
    _make_flash_next_like_headers(fn_dir, n_layers=2)

    g_no_vis = automap.generate(fn_dir, bpw=4.0, vision="int8", include_vision_vram=False)
    g_vis = automap.generate(fn_dir, bpw=4.0, vision="int8", include_vision_vram=True)

    # 1024x1024 weight + 1024 norm:
    want_disk = (1024 * 1024 + 1024 * 2) + (1024 * 2)
    want_vram_bf16 = (1024 * 1024 * 2) + (1024 * 2)
    assert g_vis["summary"]["vision_disk_gb"] == pytest.approx(want_disk / 1e9, abs=1e-4)
    assert g_no_vis["summary"]["serving_vram"]["vision_vram_gib"] == 0.0
    assert g_vis["summary"]["serving_vram"]["vision_vram_gib"] == pytest.approx(want_vram_bf16 / float(mem.GIB), rel=1e-3)
    # Planted control: GPU vision VRAM MUST be ~2x larger than 1x int8row disk size!
    assert g_vis["summary"]["serving_vram"]["vision_vram_gib"] * mem.GIB > 1.9 * want_disk

    # card_tensor_bytes also expands int8row vision weights to 2x BF16 when include_vision_vram=True
    e_vis = {"role": "vision", "kind": "int8row", "shape": [1024, 1024]}
    assert mem.card_tensor_bytes("model.visual.blocks.0.proj.weight", e_vis, 1024 * 1024 + 2048, None, include_vision_vram=False) == 0
    assert mem.card_tensor_bytes("model.visual.blocks.0.proj.weight", e_vis, 1024 * 1024 + 2048, None, include_vision_vram=True) == 2 * 1024 * 1024


# ---------------------------------------------------------------------------------------------------- 5. PLE table & mixers
def test_ple_ngram_table_defaults_to_int8row_and_mixers_pinned_plain8(tmp_path, capsys):
    """PLE n-gram table defaults to int8row in automap & quantize; mixers & ple_proj pinned to plain8."""
    from fitq import quantize
    from fitq.budget import automap, memory as mem

    fn_dir = tmp_path / "fn_ple"
    _make_flash_next_like_headers(fn_dir, n_layers=4)
    calib = _make_prebuilt_calib(tmp_path / "calib")

    info = automap.inspect_model(fn_dir)
    want_table_b = mem.tensor_storage_bytes([16384, 256], "int8row")
    assert info["has_table"] is True
    assert info["host_table_bytes"] == pytest.approx(want_table_b)
    # Half the size of BF16 exact (2x)
    assert info["host_table_bytes"] < 0.55 * (16384 * 256 * 2)

    gen = automap.generate(fn_dir, bpw=3.0)
    assert gen["summary"]["table_mode"] == "int8row"
    # Mixers and ple_proj stay pinned to plain8 ("8") even at tight 3.0 bpw
    # (ple.key_proj + ple.value_proj fuse into 1 engine group unit containing 2 keys, both "8")
    assert gen["summary"]["role_widths"]["mixer"] == {"plain8": 4}
    assert gen["summary"]["role_widths"]["ple_proj"] == {"plain8": 1}
    ple_keys = [k for k in gen["width_map"]["groups"] if ".ple." in k]
    assert len(ple_keys) == 2
    for k, w in gen["width_map"]["groups"].items():
        if "hyper_connection" in k or ".ple." in k:
            assert w == "8", (k, w)

    # fitq quantize passes --table int8row automatically when model has table tensors
    assert quantize.main([
        "--model", str(fn_dir), "--out", str(tmp_path / "out_fn"), "--text", str(calib),
        "--bpw", "3.5", "--dry-run",
    ]) == 0
    qp = json.loads(capsys.readouterr().out)
    conv_argv = next(s["argv"] for s in qp["stages"] if s["name"] == "convert")
    assert "--table" in conv_argv and conv_argv[conv_argv.index("--table") + 1] == "int8row"

    # Model without table does NOT pass --table
    dense_dir = tmp_path / "dense_notable"
    _make_dense_headers(dense_dir, n_layers=2, D=256, I=512, V=1024)
    assert quantize.main([
        "--model", str(dense_dir), "--out", str(tmp_path / "out_d"), "--text", str(calib),
        "--bpw", "3.5", "--dry-run",
    ]) == 0
    qp_d = json.loads(capsys.readouterr().out)
    conv_argv_d = next(s["argv"] for s in qp_d["stages"] if s["name"] == "convert")
    assert "--table" not in conv_argv_d


# ---------------------------------------------------------------------------------------------------- 6. Universal tiny-exact
def test_universal_tiny_exact_protection_when_settings_protect_is_none():
    """--protect auto activates universal tiny-exact on ALL models with protect=None (and --protect off disables it)."""
    from fitq.convert import driver, protect, settings
    from fitq.format.codes import CodeChoice

    c3 = CodeChoice("t3")
    no_protect_files = (
        "glm5_next.json", "nanbeige43_33b.json", "llama.json",
        "olmoe.json", "phi3.json", "muse_glimmer.json", "kolibri1.json",
    )
    a_auto = driver.parser().parse_args(["--model", "m", "--bits", "3", "--out", "o", "--protect", "auto"])
    a_off = driver.parser().parse_args(["--model", "m", "--bits", "3", "--out", "o", "--protect", "off"])

    for fname in no_protect_files:
        st = settings.load(settings.DIR / fname)
        assert st.protect is None, fname
        p_key = st.layer_prefix(0)
        # Include embedding + candidate tiny/bulk layer tensors so file_bytes > 10 MB on every family
        shapes = {
            st.embedding_name: ([32768, 1024], "BF16"),                  # 32 MB int8row -> file_bytes > 30 MB
            f"{p_key}self_attn.q_proj.weight": ([64, 64], "BF16"),       # 8 KB -> tiny!
            f"{p_key}self_attn.q_a_proj.weight": ([64, 64], "BF16"),     # GLM-5 MLA tiny bottleneck
            f"{p_key}mlp.gate_proj.weight": ([4096, 4096], "BF16"),      # 32 MB -> bulk
        }
        # Only test tensors classified by this family
        valid_shapes = {}
        for k, v in shapes.items():
            try:
                st.classify(k)
                valid_shapes[k] = v
            except Exception:
                pass
        assert valid_shapes, fname
        ck = types.SimpleNamespace(
            map={k: "x" for k in valid_shapes},
            info=lambda n, vs=valid_shapes: {"shape": vs[n][0], "dtype": vs[n][1]},
        )
        arch = types.SimpleNamespace(ck=ck, tc=types.SimpleNamespace(), st=st)
        p = protect.plan(a_auto, arch, c3, {}, None, None)
        assert p is not None, f"{fname} silently turned off --protect auto!"
        assert p.file_bytes > 10_000_000, (fname, p.file_bytes)
        assert (p.share_min, p.floor_bits, p.tensor_frac, p.role_frac) == (0.99, 4, 1e-4, 1e-3)
        # Tiny every-token tensor (< 1e-4 of file) MUST be protected as exact
        choice_out, info_out = p.decide("attn", c3, 1.0, 100, 50)
        assert choice_out == "exact" and info_out["protect_why"] == "tiny"
        # Explicit --protect off disables cleanly
        assert protect.plan(a_off, arch, c3, {}, None, None) is None


# ---------------------------------------------------------------------------------------------------- 7. Generic fallback
def test_generic_fallback_pins_non16_tiny_and_mamba_mla_patterns(tmp_path):
    """Generic fallback pins tiny (<16), non-16-aligned 2D matrices, and Mamba/MLA gate/norm patterns to exact."""
    from fitq.budget import automap

    mdir = tmp_path / "weird_custom_llm"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["WeirdCustomForCausalLM"],
        "model_type": "weird_custom_arch",
        "num_hidden_layers": 2,
        "hidden_size": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 512,
    }))
    tensors = {
        "model.embed_tokens.weight": ([512, 256], "BF16"),
        "lm_head.weight": ([512, 256], "BF16"),
        "model.norm.weight": ([256], "BF16"),
    }
    for L in range(2):
        p = f"model.layers.{L}."
        tensors[p + "self_attn.q_proj.weight"] = ([256, 256], "BF16")           # valid 16-aligned
        tensors[p + "self_attn.o_proj.weight"] = ([256, 256], "BF16")           # valid 16-aligned
        tensors[p + "mlp.gate_proj.weight"] = ([512, 256], "BF16")              # valid 16-aligned
        tensors[p + "mlp.down_proj.weight"] = ([256, 512], "BF16")              # valid 16-aligned
        # Tiny (<16) and non-16-aligned matrices + Mamba/MLA patterns MUST be pinned exact!
        tensors[p + "self_attn.tiny_gate_proj.weight"] = ([8, 256], "BF16")
        tensors[p + "mlp.odd_up_proj.weight"] = ([250, 256], "BF16")
        tensors[p + "mlp.gate.e_score_correction_bias"] = ([16], "F32")
        tensors[p + "linear_attn.dt_proj.weight"] = ([32, 16], "BF16")
        tensors[p + "linear_attn.x_proj.weight"] = ([64, 256], "BF16")
        tensors[p + "self_attn.kv_a_layernorm.weight"] = ([64], "BF16")
        tensors[p + "self_attn.q_a_layernorm.weight"] = ([64], "BF16")
    _write_st_header(mdir / "model.safetensors", tensors)

    info = automap.inspect_model(mdir)
    gen = automap.generate(mdir, bpw=4.0)
    groups = gen["width_map"]["groups"]
    assert "model.layers.0.self_attn.tiny_gate_proj" not in groups
    assert "model.layers.0.mlp.odd_up_proj" not in groups
    assert "model.layers.0.linear_attn.dt_proj" not in groups
    assert "model.layers.0.linear_attn.x_proj" not in groups
    assert "model.layers.0.self_attn.kv_a_layernorm" not in groups
    assert "model.layers.0.self_attn.q_a_layernorm" not in groups
    assert "model.layers.0.self_attn.tiny_gate_proj.weight" in info["pinned_non16_exact"]
    assert "model.layers.0.mlp.odd_up_proj.weight" in info["pinned_non16_exact"]


# ---------------------------------------------------------------------------------------------------- 8. L0/L_last floor
def test_end_layer_soft_floor_holds_3p5_and_relaxes_only_when_infeasible(tmp_path):
    """L0 and L_last hold >= 3.5-bit in --alloc fast when budget allows, relaxing ONLY when literally infeasible."""
    from fitq.budget import automap
    from fitq.budget.rules import WIDTH_BITS

    mdir = tmp_path / "dense_ends"
    _make_dense_headers(mdir, n_layers=8, D=512, I=1536, V=4096)

    # Tight budget (2.6 bpw) where middle layers can absorb 2-bit while L0/L7 hold >= 3.5-bit!
    g_tight = automap.generate(mdir, bpw=2.6, alloc="fast")
    assert g_tight["summary"]["end_floor_relax"] == 0
    groups = g_tight["width_map"]["groups"]
    for k, w in groups.items():
        if ".layers.0." in k or ".layers.7." in k:
            assert WIDTH_BITS[w] >= 3.5, f"end-layer collapsed below 3.5b: {k}={w}"
    # Middle layers absorb lower bits
    mid_bits = [WIDTH_BITS[w] for k, w in groups.items() if ".layers.4.mlp." in k]
    assert min(mid_bits) < 3.5, f"middle layers should absorb low bits: {mid_bits}"

    # Extreme budget (2.1 bpw) literally impossible with L0/L7 >= 3.5 -> relaxes gracefully without error!
    g_extreme = automap.generate(mdir, bpw=2.1, alloc="fast")
    assert g_extreme["summary"]["end_floor_relax"] > 0
    assert g_extreme["summary"]["predicted_bpw"] <= 2.25


# ---------------------------------------------------------------------------------------------------- 9. --quality max & auto_sensitivity
def test_quantize_quality_max_dry_run_and_auto_sensitivity_end_to_end(tmp_path, capsys):
    """fitq quantize --quality max wires ingest -> sensitivity -> plan_map -> hout -> convert -> verify,
    and auto_sensitivity runs cleanly on CPU on a real tiny Llama checkpoint."""
    from fitq import quantize
    from fitq.budget import auto_sensitivity, automap

    mdir = tmp_path / "tiny_llama"
    _make_real_tiny_llama_ckpt(mdir, n_layers=2, D=32, I=64, V=64)
    calib = _make_prebuilt_calib(tmp_path / "calib", n_rows=2, seq_len=8, vocab=64)
    raw_txt = tmp_path / "raw.txt"
    raw_txt.write_text("hello world test calibration text " * 20, encoding="utf-8")

    # 1. Dry-run with prebuilt calib (2.0-dev dense defaults to structural fast; explicit --sensitivity-method fisher uses fisher_sens; legacy uses auto_sensitivity)
    assert quantize.main([
        "--model", str(mdir), "--out", str(tmp_path / "out_qmax_def"), "--text", str(calib),
        "--bpw", "4.0", "--quality", "max", "--device", "cpu", "--dry-run",
    ]) == 0
    qm_def = json.loads(capsys.readouterr().out)
    assert [s["name"] for s in qm_def["stages"]] == ["hout", "convert", "verify"]

    assert quantize.main([
        "--model", str(mdir), "--out", str(tmp_path / "out_qmax"), "--text", str(calib),
        "--bpw", "4.0", "--quality", "max", "--sensitivity-method", "fisher", "--device", "cpu", "--dry-run",
    ]) == 0
    qm = json.loads(capsys.readouterr().out)
    assert [s["name"] for s in qm["stages"]] == ["sensitivity", "plan_map", "hout", "convert", "verify"]
    assert qm["stages"][0]["module"] == "fitq.budget.fisher_sens"
    assert qm["stages"][1]["module"] == "fitq.budget.automap"

    assert quantize.main([
        "--model", str(mdir), "--out", str(tmp_path / "out_qmax_leg"), "--text", str(calib),
        "--bpw", "4.0", "--quality", "max", "--sensitivity-method", "legacy", "--device", "cpu", "--dry-run",
    ]) == 0
    qm_leg = json.loads(capsys.readouterr().out)
    assert qm_leg["stages"][0]["module"] == "fitq.budget.auto_sensitivity"

    # 2. Dry-run with raw text includes ingest first
    assert quantize.main([
        "--model", str(mdir), "--out", str(tmp_path / "out_qmax_raw"), "--text", str(raw_txt),
        "--bpw", "4.0", "--quality", "max", "--device", "cpu", "--dry-run",
    ]) == 0
    qm_raw = json.loads(capsys.readouterr().out)
    assert [s["name"] for s in qm_raw["stages"]] == ["ingest", "hout", "convert", "verify"]

    # 3. Real CPU execution of auto_sensitivity on tiny Llama checkpoint
    sens_dir = tmp_path / "sens_out"
    rc = auto_sensitivity.main([
        "--model", str(mdir), "--text", str(calib), "--out", str(sens_dir),
        "--device", "cpu", "--max-rows", "2", "--max-tokens", "8", "--seed", "0",
    ])
    assert rc == 0
    sens_file = sens_dir / "sensitivity.json"
    assert sens_file.is_file()
    sdoc = json.loads(sens_file.read_text())
    assert sdoc["format"] == "fitq-sensitivity/1"
    assert "head" in sdoc["units"] and "t6" in sdoc["units"]["head"] and "8" in sdoc["units"]["head"]
    assert sdoc["units"]["head"]["t6"] >= sdoc["units"]["head"]["8"] >= 0.0
    for uid, curve in sdoc["units"].items():
        for w, v in curve.items():
            assert math.isfinite(v) and v >= 0.0, (uid, w, v)

    # 4. automap consumes sensitivity.json natively with 0 unmatched units!
    gen = automap.generate(mdir, bpw=4.0, alloc="sensitivity", sensitivity_dir=sens_dir)
    assert gen["summary"]["allocation_source"] == "sensitivity_measured"
    assert gen["summary"]["sensitivity_unmatched_units"] == 0
    assert gen["summary"]["head_width"] in ("t6", "plain8")

    # 5. quantize plan_map stage + convert argv patching work end-to-end
    plan_stage = qm["stages"][1]
    plan_stage["config"]["sensitivity_dir"] = str(sens_dir)
    assert quantize._run_plan_map_stage(plan_stage) == 0
    res_path = Path(plan_stage["config"]["out_result"])
    assert res_path.is_file()
    conv_argv = next(s["argv"] for s in qm["stages"] if s["name"] == "convert")
    patched = quantize._patch_convert_argv_from_plan_map(conv_argv, res_path)
    saved_head = json.loads(res_path.read_text())["head_width"]
    assert patched[patched.index("--head") + 1] == saved_head


# ---------------------------------------------------------------------------------------------------- 11. Audit Fix #2
def test_audit_fix_2_sensitivity_aliases_and_no_1e8_unit_mismatch(tmp_path):
    """_load_sensitivity_costs matches linear_attn/shared/mixer/ple_proj/head aliases + measure.py dicts,
    and calibrates unmatched units onto the median KL scale instead of raw 10^8x numel*MSE."""
    from fitq.budget import automap

    fn_dir = tmp_path / "fn_alias"
    _make_flash_next_like_headers(fn_dir, n_layers=2)
    info = automap.inspect_model(fn_dir)

    # Use canonical budget unit names + measure.py {"kl": ...} dict format
    sens_dir = tmp_path / "sens_alias"
    sens_dir.mkdir()
    table = {
        "L0.la_in": {"3": {"kl": 0.004}, "4": {"kl": 0.001}},
        "L0.la_out": {"3": 0.004, "4": 0.001},
        "L0.sh_in": {"4": 0.002, "8": 0.0001},
        "L0.sh_out": {"4": 0.002, "8": 0.0001},
        "L0.mix_attn": {"8": 0.0001},
        "L0.ex_gate_up": {"3": 0.005, "4": 0.0012},
        "L0.ex_down": {"3": 0.005, "4": 0.0012},
        "L1.attn_in": {"4": 0.002, "8": 0.0001},
        "L1.attn_out": {"4": 0.002, "8": 0.0001},
        "L1.sh_in": {"4": 0.002, "8": 0.0001},
        "L1.sh_out": {"4": 0.002, "8": 0.0001},
        "L1.mix_attn": {"8": 0.0001},
        "L1.ple": {"8": 0.0001},
        "L1.ex_gate_up": {"3": 0.50, "4": 0.12},  # 100x more sensitive than L0!
        # Deliberately omit L1.ex_down so 1 unit is unmatched!
        "head": {"t6": 0.0002, "8": 0.0001},
    }
    (sens_dir / "sens.json").write_text(json.dumps({"units": table}))

    gen = automap.generate(fn_dir, bpw=3.5, alloc="sensitivity", sensitivity_dir=sens_dir)
    s = gen["summary"]
    assert s["sensitivity_unmatched_units"] == 1
    assert s["warnings"]  # warning emitted for the unmatched unit
    # Planted control: without scale calibration, unmatched L1.ex_down (~1e5 proxy) would steal budget from
    # L1.ex_gate_up (KL 0.50 -> 100x sensitivity)! With calibration, L1.ex_gate_up MUST beat L1.ex_down!
    g = gen["width_map"]["groups"]
    w_hot = automap.WIDTH_BITS[g["model.language_model.layers.1.mlp.experts.gate_up"]]
    w_unm = automap.WIDTH_BITS[g["model.language_model.layers.1.mlp.experts.down"]]
    assert w_hot >= w_unm, f"unmatched unit hijacked budget: L1.ex_gate_up={w_hot} vs unmatched L1.ex_down={w_unm}"


# ---------------------------------------------------------------------------------------------------- 12. Audit Fix #3
def test_audit_fix_3_active_read_bytes_includes_lm_head(tmp_path):
    """active_read_gb_1u and active_read_gb_8u include lm_head storage bytes / users."""
    from fitq.budget import automap

    mdir = tmp_path / "moe_read"
    _make_flash_next_like_headers(mdir, n_layers=2)
    info = automap.inspect_model(mdir)
    lm_p8 = info["lm_head_bytes_plain8"]
    assert lm_p8 > 0

    gen_fast = automap.generate(mdir, bpw=3.5, alloc="fast")
    # Recompute trunk-only read bytes at the exact chosen widths
    groups = gen_fast["width_map"]["groups"]
    trunk_1u = 0.0
    trunk_8u = 0.0
    for u in info["units"]:
        w = groups[u.keys[0]]
        trunk_1u += automap._active_read_bytes(u, w, 1, info["topk"], info["n_experts"])
        trunk_8u += automap._active_read_bytes(u, w, 8, info["topk"], info["n_experts"])

    assert gen_fast["summary"]["active_read_gb_1u"] == pytest.approx((trunk_1u + lm_p8) / 1e9, rel=1e-4)
    assert gen_fast["summary"]["active_read_gb_8u"] == pytest.approx((trunk_8u + lm_p8 / 8.0) / 1e9, rel=1e-4)


# ---------------------------------------------------------------------------------------------------- 13. Audit Fix #4
def test_audit_fix_4_multi_gpu_replicated_weights_mla_state_and_generic_deltanet_mamba(tmp_path):
    """Multi-GPU counts replicated weights (embed/norms/routers/vision) 1x per card; MLA replicates state;
    generic HF DeltaNet/Mamba models get non-zero recurrent+conv state estimates."""
    from fitq.budget import automap, memory as mem

    # 1. Replicated text weights + vision under --cards 2 / 4
    mdir = tmp_path / "rep_vlm"
    _make_flash_next_like_headers(mdir, n_layers=2)
    info_rep = automap.inspect_model(mdir)
    g1 = automap.generate(mdir, bpw=4.0, cards=1, vision="int8", include_vision_vram=True)
    g4 = automap.generate(mdir, bpw=4.0, cards=4, vision="int8", include_vision_vram=True)
    sv1 = g1["summary"]["serving_vram"]
    sv4 = g4["summary"]["serving_vram"]
    rep_gib = info_rep["replicated_text_vram_bytes"] / float(mem.GIB)
    vis_vram_gib = sv4["vision_vram_gib"]
    assert rep_gib > 0.0 and vis_vram_gib > 0.0
    # Replicated text + vision stay 1x per card on 4 cards (NOT divided by 4!)
    assert sv4["replicated_weights_per_card_gib"] == pytest.approx(rep_gib + vis_vram_gib, rel=1e-6)
    assert sv4["weights_per_card_gib"] == pytest.approx(
        sv1["sharded_weights_per_card_gib"] / 4.0 + rep_gib + vis_vram_gib, rel=1e-3
    )
    # Planted control: strictly higher than naive total/4!
    assert sv4["weights_per_card_gib"] > (sv1["weights_per_card_gib"] / 4.0) + 0.7 * (rep_gib + vis_vram_gib)

    # 2. MLA kv_replicated=True -> state_gib_per_card stays replicated across cards
    kv_mla = {"kv_caches": None, "kv_bytes_per_token": {"bf16": 13056}, "kv_replicated": True, "state_gib_per_seq": 0.27}
    r_mla = mem.compute_kv_and_state(kv_mla, context_tokens=4096, users=4, kv_dtype="bf16", cards=4)
    assert r_mla["state_replicated"] is True
    assert r_mla["state_gib_per_card"] == pytest.approx(0.27 * 4)

    # 3. Generic HF DeltaNet & Mamba configs without explicit state_gib_per_seq get non-zero estimate
    dn_cfg = {
        "model_type": "custom_hybrid_deltanet",
        "num_hidden_layers": 48,
        "hidden_size": 2560,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention"] * 36 + ["full_attention"] * 12,
    }
    dn_spec = mem.extract_kv_spec(dn_cfg, None)
    assert 0.08 <= dn_spec["state_gib_per_seq"] <= 0.14, dn_spec

    mamba_cfg = {
        "model_type": "mamba2",
        "num_hidden_layers": 24,
        "hidden_size": 2048,
        "state_size": 64,
        "conv_kernel": 4,
        "expand": 2,
    }
    mamba_spec = mem.extract_kv_spec(mamba_cfg, None)
    assert mamba_spec["state_gib_per_seq"] > 0.01, mamba_spec


# ---------------------------------------------------------------------------------------------------- 15. Canonical rules
def test_unified_rules_single_source_of_truth():
    """automap and auto_sensitivity import canonical definitions from fitq.budget.rules."""
    from fitq.budget import auto_sensitivity, automap, rules

    assert automap.OPTION2_LADDER is rules.OPTION2_LADDER
    assert automap.WIDTH_BITS is rules.WIDTH_BITS
    assert auto_sensitivity.WIDTH_ORDER is rules.WIDTH_ORDER
    assert rules.PROTECT_DEFAULTS["tensor_frac"] == 1e-4
    assert rules.PROTECT_DEFAULTS["role_frac"] == 1e-3


def test_plan_allow_lowbit_matches_quantize_default(tmp_path: Path):
    """fitq plan defaults allow_lowbit=False (matching fitq quantize) and exposes --allow-lowbit explicitly."""
    from fitq import plan as fitq_plan

    mdir = tmp_path / "model"
    _make_dense_headers(mdir, n_layers=6, D=1024, I=3072, V=32768)

    # Skew sensitivity 1000x between L0/L1 and L3/L4 so allow_lowbit=True would drop cold layers to 2/2.5-bit.
    sdir = tmp_path / "sens"
    sdir.mkdir()
    units = {}
    for L in range(6):
        scale = 1.0 if L <= 1 else (0.0005 if L in (3, 4) else 0.05)
        for grp in ("attn_qkv", "attn_o", "mlp_in", "mlp_out"):
            units[f"L{L}.{grp}"] = {
                "2": scale * 1.0,
                "2.5": scale * 0.5,
                "3": scale * 0.25,
                "3.5": scale * 0.12,
                "4": scale * 0.06,
                "t5": scale * 0.015,
                "t6": scale * 0.004,
                "8": scale * 0.0005,
            }
    (sdir / "sensitivity.json").write_text(json.dumps({"units": units}), encoding="utf-8")

    # Default FITQ 1.0 fitq plan (no --allow-lowbit): zero 2/2.5-bit weights at 4.5 bpw
    a_def = fitq_plan.parser().parse_args([
        "--format", "1.0", "--model", str(mdir), "--bpw", "4.5", "--sensitivity", str(sdir),
    ])
    p_def = fitq_plan.compute_plan(mdir, fitq_plan.parse_targeting_options(a_def))
    assert p_def["summary"]["lowbit_params"] == 0
    assert "t2" not in p_def["summary"]["code_shares"]
    assert "t2p5" not in p_def["summary"]["code_shares"]

    # Explicit --allow-lowbit on FITQ 1.0: unlocks 2/2.5-bit on ultra-cold layers
    a_lb = fitq_plan.parser().parse_args([
        "--format", "1.0", "--model", str(mdir), "--bpw", "4.5", "--sensitivity", str(sdir), "--allow-lowbit",
    ])
    p_lb = fitq_plan.compute_plan(mdir, fitq_plan.parse_targeting_options(a_lb))
    assert p_lb["summary"]["lowbit_params"] > 0

    # FITQ 2.0-dev fitq plan (default): always unlocks full ladder without --allow-lowbit
    a_20 = fitq_plan.parser().parse_args([
        "--format", "2.0-dev", "--model", str(mdir), "--bpw", "4.5", "--sensitivity", str(sdir),
    ])
    p_20 = fitq_plan.compute_plan(mdir, fitq_plan.parse_targeting_options(a_20))
    assert p_20["summary"]["lowbit_params"] > 0
    assert p_20["summary"]["needs_lowbit"] is False
