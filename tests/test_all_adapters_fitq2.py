# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive FITQ 2.0-dev audit & end-to-end GPU verification across ALL 9 model family adapters.

Covers every family adapter under ``fitq/convert/families/``:
  1. ``decoder.py``      (Llama / Qwen2 / Qwen3 / Mixtral / Gemma / Phi3 / OLMoE / Kolibri1 / Nanbeige)
  2. ``qwen35.py``       (Qwen3.5 / Qwen3.8 hybrid GDN + MoE + MTP + vision)
  3. ``qwen4x.py``       (Qwen4-35B-A3B 4-stream carry + PLE n-gram host tables + QSA + MTP + vision)
  4. ``inkling2.py``     (Inkling-2-Mini looped AttnRes + Inkling-2-Small unlooped AttnRes + vision)
  5. ``glm5n.py``        (GLM-5.3-Flash 4-stream HC + MLA + sparse indexer + MoE + layer-N MTP)
  6. ``glimmer.py``      (Muse-Glimmer sliding/full + gated attn + embed_norm + vision)
  7. ``ergo.py``         (Ergo ungated ReLU^2 MoE + post_expert_norm + 3:1 SWA/NoPE)
  8. ``hy_v4_flash.py``  (Hy4-Flash 4-stream IHC + DSA/SWA gated MLA + Engram host tables + latent MoE)
  9. ``deepseek_v41.py`` (DeepSeek-V4.1-Flash Sinkhorn HC + packed KV/indexer carry + Engram + MXFP4/FP8)
"""
from __future__ import annotations

import hashlib
import importlib
import json
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from fitq import plan as plan_mod
from fitq.budget import automap
from fitq.budget.inspect_model import AutoMapError, inspect_model
from fitq.budget.probe_math import PROBE_SPECS_20, probe_points_for, select_probe_pair_for_budget
from fitq.convert import driver as fitq_driver
from fitq.convert import settings as fitq_settings
from fitq.convert import widthmap as fitq_widthmap
from fitq.convert.ckpt import Checkpoint
from fitq.convert.families.registry import discover_family_code_paths
from fitq.eval import evaluate_checkpoint
from fitq.format import codes as fitq_codes
from fitq.format.container import (
    FORMAT_VERSION_20,
    NAMES_01,
    ExactTensor,
    HxFormatError,
    PackedTensor,
    Plain8Tensor,
    SignVector,
    Writer,
    classify_shard_group,
    plan_shards,
    read as fitq_read,
)
from fitq.format.tables import int8_rows, rows_refusal
from fitq.verify import VerifyError, verify_target

ALL_9_ADAPTER_FILES = (
    "decoder.py",
    "qwen35.py",
    "qwen4x.py",
    "inkling2.py",
    "glm5n.py",
    "glimmer.py",
    "ergo.py",
    "hy_v4_flash.py",
    "deepseek_v41.py",
)

ALL_10_CODE_PATHS = (
    "decoder",
    "qwen35",
    "qwen4x",
    "inkling2_loop",
    "inkling2_small",
    "glm5n",
    "glimmer",
    "ergo",
    "hy_v4_flash",
    "deepseek_v41",
)


# ----------------------------------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------------------------------
def _write_st_header_only(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_calib_dir(root: Path, *, n_rows: int = 4, seq_len: int = 16, vocab: int = 128, seed: int = 123) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, vocab - 4, (n_rows, seq_len), generator=g, dtype=torch.int64)
    torch.save(ids, root / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "text_id": f"audit20_{sha[:12]}",
        "rows": n_rows,
        "base_rows": n_rows,
        "seq_len": seq_len,
        "files": {"tokens.pt": {"rows": n_rows, "seq_len": seq_len, "ids_sha256": sha}},
    }, indent=2), encoding="utf-8")
    return root


def _write_minimal_tokenizer(root: Path, vocab: int = 128) -> None:
    (root / "tokenizer.json").write_text(json.dumps({"version": "1.0", "vocab_size": vocab}), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>"}), encoding="utf-8")


def _init_rand_tensors(state_dict: dict[str, torch.Tensor], seed: int, *, dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if v.is_floating_point():
            if v.ndim == 1 and ("norm" in k.lower() or "gamma" in k.lower() or k.endswith(".weight") and "bias" not in k.lower() and "scale" not in k.lower()):
                t = torch.ones(v.shape, dtype=v.dtype)
            elif "bias" in k.lower() or "base" in k.lower() or "sink" in k.lower():
                t = torch.zeros(v.shape, dtype=v.dtype)
            else:
                t = (torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.04).to(dtype if v.dtype != torch.float32 else torch.float32)
            out[k] = t.contiguous()
        else:
            out[k] = v.clone().contiguous()
    return out


def _run_driver_20_sharded(
    model_dir: Path,
    calib_dir: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    bits: str = "4",
    extra_args: list[str] | None = None,
    device: str = "cuda",
) -> None:
    argv = [
        "--model", str(model_dir),
        "--text", str(calib_dir),
        "--bits", bits,
        "--format", "2.0-dev",
        "--starts", "1",
        "--shard-gb", "0.0001",
        "--out", str(out_dir),
        "--work", str(work_dir),
        "--device", device,
        "--calib-bs", "2",
        "--quality-rows", "0",
        "--write-procs", "1",
        "--threads", "2",
        "--allow-lowbit",
        "--protect", "off",
    ]
    if extra_args:
        argv.extend(extra_args)
    prev_snap = fitq_codes.SNAPSHOT
    try:
        fitq_driver.main(argv)
    finally:
        fitq_codes.set_snapshot(prev_snap)


def _eval_ckpt_ids(
    model_dir: Path,
    out_dir: Path,
    text_dir: Path,
    *,
    device: str = "cuda",
    activation: str = "a8",
    model_settings: str | Path | None = None,
    table_row_permute: bool = False,
) -> dict:
    return evaluate_checkpoint(
        model_dir,
        out_dir,
        [str(text_dir)],
        rows=4,
        seq_len=16,
        device=device,
        activation=activation,
        model_settings=model_settings,
        batch_size=2,
        teacher_noise=False,
        quiet=True,
        table_row_permute=table_row_permute,
    )


# ----------------------------------------------------------------------------------------------------
# 1. Static / Header-only FITQ 2.0-dev Audit across ALL 9 Adapters (ALL 10 code_paths, ALL 18 profiles)
# ----------------------------------------------------------------------------------------------------
def _build_header_stub_for_settings(st: fitq_settings.ModelSettings, root: Path) -> Path:
    """Create a valid config.json + header-only model.safetensors for any registered ModelSettings."""
    root.mkdir(parents=True, exist_ok=True)
    mt = st.model_types[0]
    arch = st.arch
    pfx = st.prefix
    D, I, V, E, topk, n_layers = 256, 512, 512, 8, 2, 4
    lt_keys = list((arch.get("layer_types") or {"full_attention": "create_causal_mask"}).keys())
    ltypes = [lt_keys[i % len(lt_keys)] for i in range(n_layers)]
    tc: dict = {
        "model_type": mt,
        "hidden_size": D,
        "intermediate_size": I,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": V,
        "layer_types": ltypes,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
    }
    if st.moe:
        tc.update({
            "num_experts": E, "n_routed_experts": E, "num_local_experts": E,
            "num_experts_per_tok": topk, "moe_intermediate_size": 128,
            "shared_intermediate_size": 128, "shared_expert_intermediate_size": 128,
            "first_k_dense_replace": 1, "num_dense_blocks": 1,
            "mlp_layer_types": ["dense"] + ["sparse"] * (n_layers - 1),
        })
    if arch["code_path"] == "qwen4x":
        tc.update({"hc_count": 4, "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 4, "ngram_vocab_size_base": 64})
    elif arch["code_path"] == "glm5n":
        tc.update({"hc_mult": 4, "kv_lora_rank": 64, "q_lora_rank": 64, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 32, "indexer_types": ["full"] * n_layers})
    elif arch["code_path"] == "inkling2_loop":
        tc.update({"loop_layer_index_start": 1, "loop_layer_index_end": 3, "loop_num_passes": 2, "n_layers_per_attn_res_block": 2, "unpadded_vocab_size": 480})
    elif arch["code_path"] == "inkling2_small":
        tc.update({"n_layers_per_attn_res_block": 2, "unpadded_vocab_size": 480})
    elif arch["code_path"] == "hy_v4_flash":
        tc.update({"hc_mult": 4, "kv_lora_rank": 64, "q_lora_rank": 64, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 32, "engram_layer_ids": [2]})
    elif arch["code_path"] == "deepseek_v41":
        tc.update({"hc_mult": 4, "q_lora_rank": 64, "o_lora_rank": 64, "o_groups": 4, "qk_rope_head_dim": 32, "compress_ratios": [0, 4, 0, 4], "engram_layer_ids": [1]})

    tc_key = arch.get("text_config")
    cfg = {"model_type": mt, tc_key: tc} if tc_key else dict(tc)
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Match template_contains if required by settings disambiguation
    if st.template_contains:
        tfile = st.chat.get("file") or "tokenizer_config.json"
        body = " ".join(st.template_contains)
        if tfile == "tokenizer_config.json":
            (root / tfile).write_text(json.dumps({"chat_template": body}), encoding="utf-8")
        else:
            (root / tfile).write_text(body, encoding="utf-8")

    # Build tensors matching linear_roles + experts + ends + optional table/vision/mtp
    st_bound = st.bind(cfg)
    tensors: dict[str, tuple[list[int], str]] = {
        st_bound.embedding_name: ([V, D], "BF16"),
        st_bound.head_name: ([V, D], "BF16"),
    }
    if not st_bound.final_norm_name.endswith("."):
        tensors[st_bound.final_norm_name] = ([D], "BF16")
    else:
        for cand_fn in ("weight", "pre_norm.weight", "norm.weight"):
            cand_t = st_bound.final_norm_name + cand_fn
            try:
                st_bound.classify(cand_t)
                tensors[cand_t] = ([D], "BF16")
                break
            except Exception:
                pass

    xm = st_bound.experts_module
    ex_cfg = arch.get("experts") or {}
    for l in range(n_layers):
        lp = st_bound.layer_prefix(l)
        lt = st_bound.layer_type(l) if st_bound.by_type else None
        lin_map = dict(st_bound.linear_roles)
        if lt and lt in st_bound.linear_roles_by_type:
            lin_map.update(st_bound.linear_roles_by_type[lt])
        for mod_name, role in sorted(lin_map.items()):
            if role not in ("attn", "linear_attn", "mlp", "shared", "indexer", "mixer", "ple_proj"):
                continue
            ckpt_loc = st_bound.checkpoint_local(mod_name)
            tname = f"{lp}{ckpt_loc}.weight"
            # Verify this tensor actually classifies cleanly under the bound settings
            try:
                c_role, _ = st_bound.classify(tname)
            except Exception:
                continue
            if c_role in ("attn", "linear_attn", "mlp", "shared", "indexer", "mixer", "ple_proj"):
                tensors[tname] = ([D, D], "BF16")
        if st_bound.moe:
            if ex_cfg.get("layout") == "per_expert_checkpoint":
                # Pick w1/w2/w3 vs gate/up/down based on what the profile's own classify() accepts
                w1_probe = f"{lp}{xm}.0.w1.weight"
                use_w123 = False
                try:
                    use_w123 = st_bound.classify(w1_probe)[0] == "experts"
                except Exception:
                    use_w123 = False
                for e in range(E):
                    if use_w123:
                        tensors[f"{lp}{xm}.{e}.w1.weight"] = ([128, D], "BF16")
                        tensors[f"{lp}{xm}.{e}.w3.weight"] = ([128, D], "BF16")
                        tensors[f"{lp}{xm}.{e}.w2.weight"] = ([D, 128], "BF16")
                    else:
                        tensors[f"{lp}{xm}.{e}.gate_proj.weight"] = ([128, D], "BF16")
                        tensors[f"{lp}{xm}.{e}.up_proj.weight"] = ([128, D], "BF16")
                        tensors[f"{lp}{xm}.{e}.down_proj.weight"] = ([D, 128], "BF16")
            else:
                fused = ex_cfg.get("fused") or {}
                gu_suf = fused.get("gate_up") or f"{xm}.gate_up_proj"
                dn_suf = fused.get("down") or f"{xm}.down_proj"
                if arch["code_path"] == "ergo":
                    gu_suf, dn_suf = "feed_forward.up_proj", "feed_forward.down_proj"
                gu_tname = f"{lp}{gu_suf}"
                dn_tname = f"{lp}{dn_suf}"
                try:
                    st_bound.classify(gu_tname)
                    st_bound.classify(dn_tname)
                    if arch["code_path"] == "ergo":
                        tensors[gu_tname] = ([E, D, 128], "BF16")
                        tensors[dn_tname] = ([E, 128, D], "BF16")
                    else:
                        tensors[gu_tname] = ([E, 256, D], "BF16")
                        tensors[dn_tname] = ([E, D, 128], "BF16")
                except Exception:
                    pass

    # Add host table tensor for all 3 table-bearing adapters
    if arch["code_path"] == "qwen4x":
        tensors[f"{st_bound.layer_prefix(1)}ple.ple_embedding.ngram_embedding.shard_0.weight"] = ([256, 64], "BF16")
        tensors[f"{st_bound.layer_prefix(1)}ple.ple_embedding.layer_multipliers"] = ([3], "I64")
    elif arch["code_path"] == "hy_v4_flash":
        tensors[f"{st_bound.layer_prefix(1)}engram_layer.multi_head_embedding.embedding.weight"] = ([256, 96], "BF16")
        tensors[f"{st_bound.layer_prefix(1)}engram_layer.lookup_table"] = ([V], "I64")
    elif arch["code_path"] == "deepseek_v41":
        tensors[f"{st_bound.layer_prefix(1)}engram.embed.weight"] = ([256, 256], "BF16")

    _write_st_header_only(root / "model.safetensors", tensors)
    return root


def test_all_9_adapters_fitq2_static_discovery_automap_widthmap_and_shards(tmp_path: Path):
    """Verify ALL 9 family adapters (all 10 code_paths & all 18 model JSONs) under FITQ 2.0-dev:
    discovery, inspect_model FP32 scales, automap.generate + fitq plan parity, widthmap resolution,
    budget-matched probe brackets, and sharded Container v2 storage-group classification."""
    # 1. Registry auto-discovery covers all 9 family files / 10 code paths
    discovered = discover_family_code_paths(force=True)
    for cp in ALL_10_CODE_PATHS:
        assert cp in discovered, f"missing code_path {cp!r} in registry: {sorted(discovered)}"
    fam_files = {Path(mod.replace(".", "/") + ".py").name for mod, _ in discovered.values()}
    for fn in ALL_9_ADAPTER_FILES:
        assert fn in fam_files, f"adapter file {fn!r} not discovered via @register_family"

    # 2. Check all 18 profiles under FITQ 2.0-dev
    all_profiles = fitq_settings.available()
    seen_code_paths: set[str] = set()
    valid_20_widths = set(fitq_codes.CODES_20.keys()) | {"8"}

    for st in all_profiles:
        cp = st.arch["code_path"]
        seen_code_paths.add(cp)
        mdir = _build_header_stub_for_settings(st, tmp_path / f"stub_{st.name}")

        info_10 = inspect_model(mdir, model_settings=str(st.path), fmt="1.0")
        info_20 = inspect_model(mdir, model_settings=str(st.path), fmt="2.0-dev")
        assert info_20["units"], f"{st.name}: inspect_model returned 0 units"
        assert all(u.scale_bytes_per_row == 4 for u in info_20["units"]), f"{st.name}: expected FP32 scale_bytes_per_row=4"
        assert all(u.scale_bytes_per_row == 2 for u in info_10["units"]), f"{st.name}: expected FP16 scale_bytes_per_row=2"
        assert info_20["lm_head_unit"].scale_bytes_per_row == 4
        assert info_20["lm_head_bytes_plain8"] > info_10["lm_head_bytes_plain8"]

        # Table-bearing adapters expose fq2..fq6 + packed4row in 2.0-dev (never t4/t6)
        if cp in ("qwen4x", "hy_v4_flash", "deepseek_v41"):
            assert info_20["has_table"] is True, f"{st.name}: expected has_table=True"
            t20 = info_20["table_bytes_by_mode"]
            assert {"int8row", "packed4row", "fq2", "fq4", "fq6", "exact"}.issubset(t20.keys())
            assert "t4" not in t20 and "t6" not in t20

        # automap.generate(..., fmt="2.0-dev") emits strictly fq* / "8" widths (zero t2..t6 leakage)
        gen = automap.generate(
            mdir, bpw=3.25, fmt="2.0-dev", model_settings=str(st.path), allow_lowbit=True,
        )
        groups = gen["width_map"]["groups"]
        assert groups, f"{st.name}: empty width_map groups"
        bad_w = {k: w for k, w in groups.items() if w not in valid_20_widths}
        assert not bad_w, f"{st.name}: non-2.0-dev widths emitted: {list(bad_w.items())[:5]}"
        assert gen["summary"]["fitq_format"] == "2.0-dev"

        # fitq plan --format 2.0-dev parity with automap.generate
        p_args = plan_mod.parser().parse_args([
            "--model", str(mdir), "--bpw", "3.25", "--format", "2.0-dev",
            "--model-settings", str(st.path), "--allow-lowbit",
        ])
        p_res = plan_mod.compute_plan(mdir, plan_mod.parse_targeting_options(p_args))
        assert p_res["width_map"] == gen["width_map"], f"{st.name}: fitq plan --format 2.0-dev drifted from automap!"
        assert p_res["summary"]["fitq_format"] == "2.0-dev"

        # widthmap.load + widthmap.resolve under SNAPSHOT="2.0-dev"
        wm_path = tmp_path / f"wm_{st.name}.json"
        automap.write_width_map(gen["width_map"], wm_path)
        prev_snap = fitq_codes.SNAPSHOT
        try:
            fitq_codes.set_snapshot("2.0-dev")
            fitq_settings.for_model(mdir, file=st.path)
            loaded_groups, _ = fitq_widthmap.load(wm_path)
            ck = Checkpoint(mdir)
            unit_roles = fitq_widthmap.units(ck)
            base_c = fitq_codes.CodeChoice("fq3", snapshot="2.0-dev", starts=2)
            resolved = fitq_widthmap.resolve(
                loaded_groups, unit_roles, base_c, {}, allow_split=False, st=ck.settings,
            )
            assert resolved, f"{st.name}: widthmap.resolve returned empty dict"
            for u_name, ch in resolved.items():
                if isinstance(ch, fitq_codes.CodeChoice):
                    assert ch.name in fitq_codes.CODES_20, f"{st.name}: {u_name} resolved to non-2.0 code {ch.name}"
                    assert ch.snapshot == "2.0-dev"
                else:
                    assert ch in ("plain8", "exact"), f"{st.name}: unexpected resolved choice {ch!r}"
        finally:
            fitq_codes.set_snapshot(prev_snap)

    assert set(ALL_10_CODE_PATHS).issubset(seen_code_paths)

    # 3. Sharded Container v2 storage-group classification (including MTP dense/experts/signs & glm5n layer-45 MTP)
    shard_cases = [
        ("model.language_model.layers.0.input_layernorm.weight", {"kind": "exact", "role": "norms"}, "native"),
        ("model.language_model.embed_tokens.weight", {"kind": "int8row", "role": "embedding"}, "native"),
        ("model.language_model.layers.0.self_attn.q_proj.weight", {"kind": "packed", "role": "attn"}, "core"),
        ("model.language_model.layers.0.mlp.experts.0.gate_up", {"kind": "packed", "role": "experts"}, "experts"),
        ("L0.in.mlp.experts.0.down", {"kind": "signs", "role": "signs"}, "experts"),
        ("L0.in.ffn.experts.0.down", {"kind": "signs", "role": "signs"}, "experts"),
        ("L0.in.feed_forward.experts.0.down", {"kind": "signs", "role": "signs"}, "experts"),
        ("L0.in.block_sparse_moe.experts.0.down", {"kind": "signs", "role": "signs"}, "experts"),
        ("mtp.fc.weight", {"kind": "packed", "role": "mtp_fc", "sign_in": "MTP.in.fc"}, "mtp"),
        ("mtp.layers.0.self_attn.q_proj.weight", {"kind": "packed", "role": "attn", "sign_in": "MTP.in.layers.0.self_attn.q_proj"}, "mtp"),
        ("mtp.layers.0.mlp.experts.0.gate_up", {"kind": "packed", "role": "experts", "sign_in": "MTP.in.layers.0.mlp.experts.gate_up"}, "mtp"),
        ("MTP.in.layers.0.mlp.experts.0.down", {"kind": "signs", "role": "signs"}, "mtp"),
        ("MTP.in.fc", {"kind": "signs", "role": "signs"}, "mtp"),
        ("model.language_model.layers.45.self_attn.q_a_proj.weight", {"kind": "packed", "role": "attn", "sign_in": "MTP.in.self_attn.q_a_proj"}, "mtp"),
        ("model.language_model.layers.45.mlp.experts.0.down", {"kind": "packed", "role": "experts", "sign_in": "MTP.in.mlp.experts.0.down"}, "mtp"),
        ("model.visual.blocks.0.attn.qkv.weight", {"kind": "int8row", "role": "vision"}, "vision"),
        ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", {"kind": "packedrow", "role": "table"}, "tables"),
        ("model.layers.1.engram_layer.multi_head_embedding.embedding.weight", {"kind": "packedrow", "role": "table"}, "tables"),
        ("layers.1.engram.embed.weight", {"kind": "packedrow", "role": "table"}, "tables"),
        ("model.layers.1.engram_layer.lookup_table", {"kind": "exact", "role": "table_const"}, "tables"),
    ]
    for tname, ent, want_grp in shard_cases:
        got_grp = classify_shard_group(tname, ent)
        assert got_grp == want_grp, f"classify_shard_group({tname!r}) = {got_grp!r}, expected {want_grp!r}"

    # 4. Budget-matched probe brackets across FITQ 2.0-dev operating points
    for bpw_v, want_pair in ((1.25, "fq0p5_fq1p75"), (2.0, "fq1_fq2p5"), (3.2, "fq2_fq4"), (4.5, "fq3_fq5")):
        pair_name = select_probe_pair_for_budget(bpw_v, fmt="2.0-dev")
        assert pair_name == want_pair
        pts = probe_points_for(pair_name, fmt="2.0-dev")
        for spec_name in pts.values():
            assert spec_name in PROBE_SPECS_20


# ----------------------------------------------------------------------------------------------------
# 2. Planted-Fault RED Controls (cross-snapshot codes, V16 d%64 refusal, corrupted v2 shard)
# ----------------------------------------------------------------------------------------------------
def test_fitq2_adapter_planted_faults_all_red(tmp_path: Path):
    """Planted faults across FITQ 2.0-dev widthmap, plan, V16 packedrow table, and sharded v2 MUST fail loudly."""
    # Fault A: V=16 packedrow (fq0p5) on Hy4-Flash Engram width d=96 (not divisible by 64) MUST refuse upfront
    c_fq0p5 = fitq_codes.CodeChoice("fq0p5", snapshot="2.0-dev", starts=1)
    refusal_96 = rows_refusal(96, c_fq0p5)
    assert refusal_96 is not None and "64" in refusal_96, f"expected d=96 V16 refusal, got {refusal_96!r}"
    # Control: d=64 and d=256 are accepted for fq4 (V=4)
    c_fq4 = fitq_codes.CodeChoice("fq4", snapshot="2.0-dev", starts=1)
    assert rows_refusal(64, c_fq4) is None
    assert rows_refusal(96, c_fq4) is None
    assert rows_refusal(256, c_fq4) is None

    # Fault B: FITQ 1.0 code 't4' in a 2.0-dev widthmap MUST refuse under SNAPSHOT='2.0-dev'
    prev_snap = fitq_codes.SNAPSHOT
    try:
        fitq_codes.set_snapshot("2.0-dev")
        with pytest.raises(SystemExit):
            fitq_widthmap.width_choice("t4", c_fq4, None, "auto")
    finally:
        fitq_codes.set_snapshot(prev_snap)

    # Fault C: fitq plan --format 2.0-dev --table t4 (cross-snapshot table) MUST refuse
    st_hy = fitq_settings.load(fitq_settings.DIR / "hy_v4_flash.json")
    mdir = _build_header_stub_for_settings(st_hy, tmp_path / "hy_fault")
    p_bad = plan_mod.parser().parse_args([
        "--model", str(mdir), "--bpw", "3.5", "--format", "2.0-dev", "--table", "t4",
    ])
    with pytest.raises(plan_mod.PlanError, match="--table"):
        plan_mod.compute_plan(mdir, plan_mod.parse_targeting_options(p_bad))

    # Fault D: FP16 linear s_row in a Container v2 file MUST refuse at write time
    bad_dir = tmp_path / "bad_v2_fp16"
    bad_dir.mkdir()
    rec_fp16 = Plain8Tensor(
        name="model.language_model.layers.0.self_attn.q_proj.weight",
        layer=0, shape=(32, 32), u8=torch.full((32, 32), 128, dtype=torch.uint8),
        s_row=torch.ones(32, dtype=torch.float16),
        sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="attn",
    )
    w = Writer(bad_dir / "model.fitq", tmp_path / "sp_bad", names=NAMES_01)
    w.add(rec_fp16)
    with pytest.raises(HxFormatError, match="FP32 linear s_row"):
        w.close({"snapshot": "2.0-dev", "names": NAMES_01.as_dict(), "partial": None})


# ----------------------------------------------------------------------------------------------------
# 3. Synthetic Model Builders for Full GPU FITQ 2.0-dev Sharded Convert -> Verify -> Eval (ALL 9 Adapters!)
# ----------------------------------------------------------------------------------------------------
def _make_tiny_llama_dir(root: Path, *, n_layers: int = 2, D: int = 64, I: int = 128, V: int = 128) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": n_layers, "hidden_size": D, "intermediate_size": I,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": D // 4,
        "vocab_size": V, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_minimal_tokenizer(root, V)
    g = torch.Generator().manual_seed(101)
    kv_d = (D // 4) * 2
    t = {
        "model.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        t[p + "input_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        t[p + "post_attention_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        t[p + "self_attn.q_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        t[p + "self_attn.k_proj.weight"] = (torch.randn(kv_d, D, generator=g) * 0.05).to(torch.bfloat16)
        t[p + "self_attn.v_proj.weight"] = (torch.randn(kv_d, D, generator=g) * 0.05).to(torch.bfloat16)
        t[p + "self_attn.o_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        t[p + "mlp.gate_proj.weight"] = (torch.randn(I, D, generator=g) * 0.05).to(torch.bfloat16)
        t[p + "mlp.up_proj.weight"] = (torch.randn(I, D, generator=g) * 0.05).to(torch.bfloat16)
        t[p + "mlp.down_proj.weight"] = (torch.randn(D, I, generator=g) * 0.05).to(torch.bfloat16)
    save_file(t, str(root / "model.safetensors"))
    return root


def _make_tiny_glimmer_dir(root: Path, *, D: int = 64, I: int = 128, V: int = 128) -> Path:
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

    root.mkdir(parents=True, exist_ok=True)
    tc_d = {
        "model_type": "muse_glimmer_text", "vocab_size": V, "hidden_size": D, "intermediate_size": I,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "rms_norm_eps": 1e-6, "sliding_window": 16, "tie_word_embeddings": False,
        "layer_types": ["sliding_attention", "full_attention"],
        "layer_rope_theta": [10000.0, 0.0],
        "output_multiplier": 0.5, "final_logit_softcapping": 20.0,
    }
    cfg = MuseGlimmerConfig(text_config=tc_d, tie_word_embeddings=False)
    cfg.save_pretrained(root)
    _write_minimal_tokenizer(root, V)
    tc = cfg.text_config
    g = torch.Generator().manual_seed(202)
    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.vision_tower.proj.weight": (torch.randn(32, 32, generator=g) * 0.05).to(torch.bfloat16),
    }
    for l in range(2):
        lay = MuseGlimmerTextDecoderLayer(tc, l)
        sd = _init_rand_tensors(lay.state_dict(), seed=210 + l)
        for k, v in sd.items():
            tensors[f"model.language_model.layers.{l}.{k}"] = v
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _make_tiny_qwen35_moe_dir(root: Path, *, D: int = 64, V: int = 128, E: int = 4) -> Path:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer

    root.mkdir(parents=True, exist_ok=True)
    tc_d = {
        "model_type": "qwen3_5_moe_text", "vocab_size": V, "hidden_size": D,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
        "num_experts": E, "num_experts_per_tok": 2, "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 2, 2]},
    }
    cfg = Qwen3_5MoeConfig(text_config=tc_d, tie_word_embeddings=False)
    cfg.save_pretrained(root)
    _write_minimal_tokenizer(root, V)
    tc = cfg.text_config
    g = torch.Generator().manual_seed(303)
    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.visual.patch_embed.proj.weight": (torch.randn(32, 32, generator=g) * 0.05).to(torch.bfloat16),
    }
    for l in range(2):
        lay = Qwen3_5MoeDecoderLayer(tc, l)
        sd = _init_rand_tensors(lay.state_dict(), seed=310 + l)
        for k, v in sd.items():
            tensors[f"model.language_model.layers.{l}.{k}"] = v
    # Add MTP block (layer 2 full_attention)
    import copy as _copy
    tc_m = _copy.deepcopy(tc)
    tc_m.layer_types = list(tc.layer_types) + ["full_attention"]
    tc_m.num_hidden_layers = 3
    mtp_lay = Qwen3_5MoeDecoderLayer(tc_m, 2)
    tensors["mtp.fc.weight"] = (torch.randn(D, 2 * D, generator=g) * 0.04).to(torch.bfloat16)
    tensors["mtp.pre_fc_norm_embedding.weight"] = torch.ones(D, dtype=torch.bfloat16)
    tensors["mtp.pre_fc_norm_hidden.weight"] = torch.ones(D, dtype=torch.bfloat16)
    tensors["mtp.norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    for k, v in _init_rand_tensors(mtp_lay.state_dict(), seed=320).items():
        tensors[f"mtp.layers.0.{k}"] = v
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _make_tiny_qwen4x_dir(root: Path, *, D: int = 64, V: int = 128, E: int = 4) -> Path:
    import copy as _copy
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
    from transformers.models.qwen4_exp import modeling_qwen4_exp as q4m

    root.mkdir(parents=True, exist_ok=True)
    tc_d = {
        "model_type": "qwen4_exp_text", "vocab_size": V, "hidden_size": D,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
        "num_experts": E, "num_experts_per_tok": 2, "norm_topk_prob": True,
        "rms_norm_eps": 1e-6, "layer_types": ["linear_attention", "indexed_attention"],
        "tie_word_embeddings": False,
        "hc_count": 4, "hc_lowrank": 32,
        "ple_layer_ids": [1], "ple_embed_dim": 256, "ple_conv_kernel_size": 4,
        "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 32,
        "make_ngram_vocab_size_divisible_by": 16, "seed": 7, "split_ngram_parts": 2,
        "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16,
        "indexer_budget": 32, "indexer_compress_ratio": 4,
        "eos_token_id": 1,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 2, 2]},
    }
    cfg = Qwen4ExpConfig(text_config=tc_d, tie_word_embeddings=False)
    cfg.save_pretrained(root)
    _write_minimal_tokenizer(root, V)
    tc = cfg.text_config
    g = torch.Generator().manual_seed(404)
    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "lm_head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.visual.patch_embed.proj.weight": (torch.randn(32, 32, generator=g) * 0.05).to(torch.bfloat16),
    }
    mixer = q4m.Qwen4ExpTextGatedResidual(tc, use_combine=False)
    for k, v in _init_rand_tensors(mixer.state_dict(), seed=405).items():
        tensors[f"model.language_model.hyper_connection_mixer.{k}"] = v
    for l in range(2):
        lay = q4m.Qwen4ExpTextDecoderLayer(tc, l)
        sd = _init_rand_tensors(lay.state_dict(), seed=410 + l)
        for k, v in sd.items():
            if k.startswith("ple.ple_embedding."):
                continue
            tensors[f"model.language_model.layers.{l}.{k}"] = v
    # Build exact PLE n-gram host table tensors for layer 0 (ple_layer_ids=[1] -> 0-based layer 0, linear_attention)
    heads = (tc.ngram_size - 1) * tc.heads_per_ngram
    sizes, offs, tot = [], [], 0
    for h in range(heads):
        s = q4m._find_nth_prime_after(tc.ngram_vocab_size_base - 1, h + 1)
        sizes.append(s)
        offs.append(tot)
        tot += s
    rows_per_shard = ((tot + 1) // 2 + 15) // 16 * 16
    ple_dim_per_head = tc.ple_embed_dim // heads
    assert ple_dim_per_head == 64
    base = "model.language_model.layers.0.ple.ple_embedding."
    tensors[base + "layer_multipliers"] = q4m._build_layer_multipliers(V, tc.ngram_size, 0, tc.seed).long()
    tensors[base + "ngram_heads_vocab_sizes"] = torch.tensor(sizes, dtype=torch.long)
    tensors[base + "ngram_heads_offsets"] = torch.tensor(offs, dtype=torch.long)
    for si in range(2):
        tensors[base + f"ngram_embedding.shard_{si}.weight"] = (
            torch.randn(rows_per_shard, ple_dim_per_head, generator=g) * 0.8
        ).to(torch.bfloat16)
    # Add FlashMTP block
    tc_m = _copy.deepcopy(tc)
    tc_m.layer_types = list(tc.layer_types) + ["indexed_attention"]
    tc_m.num_hidden_layers = 3
    mtp_lay = q4m.Qwen4ExpTextDecoderLayer(tc_m, 2)
    tensors["mtp.fc_embedding.weight"] = (torch.randn(D, D, generator=g) * 0.04).to(torch.bfloat16)
    tensors["mtp.fc_hidden.weight"] = (torch.randn(D, D, generator=g) * 0.04).to(torch.bfloat16)
    tensors["mtp.pre_fc_norm_embedding.weight"] = torch.ones(D, dtype=torch.bfloat16)
    tensors["mtp.pre_fc_norm_hidden.weight"] = torch.ones(4 * D, dtype=torch.bfloat16)
    for k, v in _init_rand_tensors(q4m.Qwen4ExpTextGatedResidual(tc, use_combine=False).state_dict(), seed=420).items():
        tensors[f"mtp.hyper_connection_mixer.{k}"] = v
    for k, v in _init_rand_tensors(mtp_lay.state_dict(), seed=421).items():
        tensors[f"mtp.layers.0.{k}"] = v
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _make_tiny_glm5n_dir(root: Path, *, D: int = 64, V: int = 128, E: int = 4) -> Path:
    import copy as _copy
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
    from transformers.models.glm5_next import modeling_glm5_next as g5m
    from fitq.convert.families.glm5n import DraftLayer

    root.mkdir(parents=True, exist_ok=True)
    tc_d = {
        "model_type": "glm5_next_text", "vocab_size": V, "hidden_size": D,
        "intermediate_size": 128, "moe_intermediate_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
        "n_shared_experts": 1, "n_routed_experts": E, "num_experts_per_tok": 2,
        "routed_scaling_factor": 1.0, "norm_topk_prob": True, "n_group": 1, "topk_group": 1,
        "kv_lora_rank": 32, "q_lora_rank": 32, "qk_rope_head_dim": 0, "qk_nope_head_dim": 32, "v_head_dim": 32,
        "index_topk": 32, "index_head_dim": 16, "index_n_heads": 2, "head_dim": 32,
        "layer_types": ["indexed_attention", "indexed_attention"],
        "mlp_layer_types": ["dense", "sparse"],
        "indexer_types": ["full", "full"],
        "hc_mult": 4, "hc_eps": 1e-6, "hc_sinkhorn_iters": 4,
        "rms_norm_eps": 1e-6, "tie_word_embeddings": False,
        "linear_head_dim": 16, "linear_num_heads": 4, "linear_conv_kernel_dim": 4,
    }
    cfg = Glm5NextConfig(text_config=tc_d, tie_word_embeddings=False)
    cfg.save_pretrained(root)
    _write_minimal_tokenizer(root, V)
    tc = cfg.text_config
    g = torch.Generator().manual_seed(505)
    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
    }
    _inv_renames = {
        "attn_hc.fn": "hc_attn_fn", "attn_hc.base": "hc_attn_base", "attn_hc.scale": "hc_attn_scale",
        "ffn_hc.fn": "hc_ffn_fn", "ffn_hc.base": "hc_ffn_base", "ffn_hc.scale": "hc_ffn_scale",
        "self_attn.forget_gate.f_a_proj.": "self_attn.f_a_proj.",
        "self_attn.forget_gate.f_b_proj.": "self_attn.f_b_proj.",
        "self_attn.forget_gate.dt_bias": "self_attn.dt_bias",
        "self_attn.forget_gate.A_log": "self_attn.A_log",
    }

    def _emit_glm5_layer_sd(prefix: str, sd: dict[str, torch.Tensor]) -> None:
        for k, v in sd.items():
            if k == "mlp.experts.gate_up_proj":
                inter = v.shape[1] // 2
                for e in range(v.shape[0]):
                    tensors[f"{prefix}mlp.experts.{e}.gate_proj.weight"] = v[e, :inter].contiguous()
                    tensors[f"{prefix}mlp.experts.{e}.up_proj.weight"] = v[e, inter:].contiguous()
                continue
            if k == "mlp.experts.down_proj":
                for e in range(v.shape[0]):
                    tensors[f"{prefix}mlp.experts.{e}.down_proj.weight"] = v[e].contiguous()
                continue
            ck_k = k
            for src_s, dst_s in _inv_renames.items():
                ck_k = ck_k.replace(src_s, dst_s)
            tensors[f"{prefix}{ck_k}"] = v

    for l in range(2):
        lay = g5m.Glm5NextTextDecoderLayer(tc, l)
        _emit_glm5_layer_sd(f"model.language_model.layers.{l}.", _init_rand_tensors(lay.state_dict(), seed=510 + l))
    # Add layer-2 drafting layer (matches glm5_next.json drafting prefix override in settings)
    tc_m = _copy.deepcopy(tc)
    tc_m.num_hidden_layers = 3
    tc_m.layer_types = list(tc.layer_types) + ["indexed_attention"]
    tc_m.mlp_layer_types = list(tc.mlp_layer_types) + ["sparse"]
    tc_m.indexer_types = list(tc.indexer_types) + ["full"]
    draft = DraftLayer(g5m, tc_m, 2, moe=True)
    _emit_glm5_layer_sd("model.language_model.layers.2.", _init_rand_tensors(draft.state_dict(), seed=520))
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _install_stub_inkling2_loop_module(monkeypatch, *, D: int = 64, I: int = 32, E: int = 4):
    """Install a lightweight pure-PyTorch stub for transformers.models.inkling2_loop so Inkling2LoopArch
    can run a genuine full FITQ 2.0-dev sharded convert -> verify -> eval round-trip with looped AttnRes!"""
    mod = types.ModuleType("transformers.models.inkling2_loop.modeling_inkling2_loop")
    cfg_mod = types.ModuleType("transformers.models.inkling2_loop.configuration_inkling2_loop")
    pkg_mod = types.ModuleType("transformers.models.inkling2_loop")

    class Inkling2LoopRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)

    class Inkling2LoopBlockAttentionResidual(nn.Module):
        def __init__(self, tc):
            super().__init__()
            self.query = nn.Parameter(torch.zeros(tc.hidden_size))

        def forward(self, blocks, h):
            # Combine block history with h using learned query dot weights
            stack = torch.cat([blocks, h.unsqueeze(-2)], dim=-2).float()
            w = torch.softmax((stack * self.query.float()).sum(dim=-1), dim=-1)
            return (stack * w.unsqueeze(-1)).sum(dim=-2).to(h.dtype), None

    class Inkling2LoopMessageAttentionResidual(nn.Module):
        def __init__(self, tc):
            super().__init__()
            self.query = nn.Parameter(torch.zeros(tc.hidden_size))

        def forward(self, prev_blocks, prev_h, offset):
            stack = torch.cat([prev_blocks, prev_h.unsqueeze(-2)], dim=-2).float()
            w = torch.softmax((stack * self.query.float()).sum(dim=-1), dim=-1)
            return (stack * w.unsqueeze(-1)).sum(dim=-2).to(prev_h.dtype)

    class _StubRouter(nn.Module):
        def __init__(self, d: int, num_experts: int, top_k: int):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(num_experts, d))
            self.top_k = top_k
            self.norm_topk_prob = True

        def forward(self, hidden_states):
            x = hidden_states.reshape(-1, self.weight.shape[1])
            logits = F.linear(x, self.weight)
            probs = F.softmax(logits.float(), dim=-1)
            idx = torch.sort(probs, dim=-1, descending=True, stable=True).indices[..., : self.top_k]
            val = probs.gather(-1, idx)
            val = val / val.sum(dim=-1, keepdim=True)
            return logits, val, idx

    class _StubExperts(nn.Module):
        def __init__(self, d: int, inter: int, num_experts: int):
            super().__init__()
            self.num_experts = num_experts
            self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * inter, d))
            self.down_proj = nn.Parameter(torch.empty(num_experts, d, inter))
            self.act_fn = F.silu

        def forward(self, hidden_states, top_k_index, top_k_weights):
            from fitq.convert.families._common import dispatch_grouped_experts
            return dispatch_grouped_experts(self, hidden_states, top_k_index, top_k_weights, accum_dtype=torch.float32)

    class _StubAttn(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x):
            B, S, d = x.shape
            q = self.q_proj(x).view(B, S, 4, d // 4).transpose(1, 2)
            k = self.k_proj(x).view(B, S, 4, d // 4).transpose(1, 2)
            v = self.v_proj(x).view(B, S, 4, d // 4).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.o_proj(o.transpose(1, 2).reshape(B, S, d))

    class _StubMoE(nn.Module):
        def __init__(self, d: int, inter: int, num_experts: int, top_k: int):
            super().__init__()
            self.router = _StubRouter(d, num_experts, top_k)
            self.experts = _StubExperts(d, inter, num_experts)

        def forward(self, x):
            sh = x.shape
            _, wts, idx = self.router(x)
            return self.experts(x.reshape(-1, sh[-1]), idx, wts).view(*sh)

    class _StubLayer(nn.Module):
        def __init__(self, tc, layer_idx: int, is_loop: bool = False):
            super().__init__()
            d = int(tc.hidden_size)
            self.input_layernorm = Inkling2LoopRMSNorm(d, tc.rms_norm_eps)
            self.post_attention_layernorm = Inkling2LoopRMSNorm(d, tc.rms_norm_eps)
            self.self_attn = _StubAttn(d)
            self.mlp = _StubMoE(d, int(tc.moe_intermediate_size), int(tc.num_experts), int(tc.num_experts_per_tok))
            self.is_loop_layer = is_loop

        def forward(self, h, blocks, *args, **kwargs):
            msg = args[0] if (self.is_loop_layer and args) else None
            x = h + (0.1 * msg if msg is not None else 0.0)
            x = x + self.self_attn(self.input_layernorm(x))
            return x + self.mlp(self.post_attention_layernorm(x))

    class Inkling2LoopSlidingDecoderLayer(_StubLayer):
        def __init__(self, tc, l):
            super().__init__(tc, l, is_loop=False)

    class Inkling2LoopFullDecoderLayer(_StubLayer):
        def __init__(self, tc, l):
            super().__init__(tc, l, is_loop=False)

    class Inkling2LoopSlidingLoopDecoderLayer(_StubLayer):
        def __init__(self, tc, l):
            super().__init__(tc, l, is_loop=True)

    class Inkling2LoopFullLoopDecoderLayer(_StubLayer):
        def __init__(self, tc, l):
            super().__init__(tc, l, is_loop=True)

    mod.Inkling2LoopRMSNorm = Inkling2LoopRMSNorm
    mod.Inkling2LoopBlockAttentionResidual = Inkling2LoopBlockAttentionResidual
    mod.Inkling2LoopMessageAttentionResidual = Inkling2LoopMessageAttentionResidual
    mod.Inkling2LoopSlidingDecoderLayer = Inkling2LoopSlidingDecoderLayer
    mod.Inkling2LoopFullDecoderLayer = Inkling2LoopFullDecoderLayer
    mod.Inkling2LoopSlidingLoopDecoderLayer = Inkling2LoopSlidingLoopDecoderLayer
    mod.Inkling2LoopFullLoopDecoderLayer = Inkling2LoopFullLoopDecoderLayer
    mod.create_causal_mask = lambda **kw: None
    mod.create_sliding_window_causal_mask = lambda **kw: None
    mod.create_recurrent_attention_mask = lambda **kw: None
    mod.create_conv_mask = lambda **kw: None
    mod.get_relative_distance = lambda x, cache, is_sliding=False: None
    pkg_mod.modeling_inkling2_loop = mod
    pkg_mod.configuration_inkling2_loop = cfg_mod

    monkeypatch.setitem(sys.modules, "transformers.models.inkling2_loop", pkg_mod)
    monkeypatch.setitem(sys.modules, "transformers.models.inkling2_loop.modeling_inkling2_loop", mod)
    monkeypatch.setitem(sys.modules, "transformers.models.inkling2_loop.configuration_inkling2_loop", cfg_mod)
    return mod


def _make_tiny_inkling2_loop_dir(root: Path, *, D: int = 64, I: int = 32, V: int = 128, E: int = 4) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "vocab_size": V, "unpadded_vocab_size": V - 8,
            "hidden_size": D, "moe_intermediate_size": I,
            "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "num_experts": E, "num_experts_per_tok": 2,
            "layer_types": ["hybrid_sliding", "hybrid", "hybrid"],
            "loop_layer_index_start": 1, "loop_layer_index_end": 2, "loop_num_passes": 2,
            "n_layers_per_attn_res_block": 1, "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0, "tie_word_embeddings": False,
        },
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_minimal_tokenizer(root, V)
    g = torch.Generator().manual_seed(606)
    tensors: dict[str, torch.Tensor] = {
        "model.llm.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.llm.embed_tokens.embed_norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "model.llm.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "model.llm.final_input.query": torch.zeros(D, dtype=torch.float32),
        "model.llm.message_input.query": torch.zeros(D, dtype=torch.float32),
        "model.llm.unembed.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.vision.proj.weight": (torch.randn(32, 32, generator=g) * 0.05).to(torch.bfloat16),
    }
    for l in range(3):
        p = f"model.llm.layers.{l}."
        tensors[p + "input_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "self_attn.q_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.k_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.v_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.o_proj.weight"] = (torch.randn(D, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "mlp.router.weight"] = (torch.randn(E, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "mlp.experts.gate_up_proj"] = (torch.randn(E, 2 * I, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "mlp.experts.down_proj"] = (torch.randn(E, D, I, generator=g) * 0.05).to(torch.bfloat16)
    save_file(tensors, str(root / "model.safetensors"))
    return root


# ----------------------------------------------------------------------------------------------------
# 4. Full GPU End-to-End FITQ 2.0-dev Sharded Convert -> Verify -> Eval Round-Trip (ALL 9 ADAPTERS)
# ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("adapter_name", [
    "decoder",
    "glimmer",
    "qwen35",
    "qwen4x",
    "glm5n",
    "ergo",
    "hy_v4_flash",
    "deepseek_v41",
    "inkling2",
])
def test_gpu_e2e_fitq2_sharded_convert_verify_eval_all_9_adapters(
    tmp_path: Path, monkeypatch, adapter_name: str,
):
    """Run a real GPU FITQ 2.0-dev sharded conversion -> fitq verify -> fitq eval round-trip
    on EVERY SINGLE ONE of the 9 family adapters!"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for full FITQ 2.0-dev sharded convert/verify/eval round-trip")

    extra_args: list[str] = ["--rounding", "onesided"]
    expect_groups = {"native", "core"}
    check_host_table_b2 = False
    vocab = 128
    eval_model_settings: Path | None = None

    if adapter_name == "decoder":
        mdir = _make_tiny_llama_dir(tmp_path / "m_decoder")
        # Exercise full two-sided B3 triangle H_out on decoder!
        extra_args = ["--rounding", "twosided"]
    elif adapter_name == "glimmer":
        mdir = _make_tiny_glimmer_dir(tmp_path / "m_glimmer")
        extra_args = ["--rounding", "onesided", "--vision", "int8row"]
        expect_groups |= {"vision"}
    elif adapter_name == "qwen35":
        mdir = _make_tiny_qwen35_moe_dir(tmp_path / "m_qwen35")
        extra_args = ["--rounding", "onesided", "--coverage", "none", "--mtp", "packed4", "--vision", "int8row"]
        expect_groups |= {"experts", "mtp", "vision"}
    elif adapter_name == "qwen4x":
        mdir = _make_tiny_qwen4x_dir(tmp_path / "m_qwen4x")
        extra_args = [
            "--rounding", "onesided", "--coverage", "none",
            "--table", "fq4", "--mtp", "packed4", "--vision", "int8row",
        ]
        expect_groups |= {"experts", "mtp", "vision", "tables"}
        check_host_table_b2 = True
    elif adapter_name == "glm5n":
        mdir = _make_tiny_glm5n_dir(tmp_path / "m_glm5n")
        # Patch glm5_next.json drafting prefix & role regexes to layer 2 for this 2-layer tiny model
        st_doc = json.loads((fitq_settings.DIR / "glm5_next.json").read_text(encoding="utf-8"))
        st_doc["architecture"]["drafting"]["prefix"] = "model.language_model.layers.2."
        st_doc["architecture"]["drafting"]["marker"] = "model.language_model.layers.2.eh_proj.weight"
        for rule in st_doc["roles"]:
            if isinstance(rule.get("match"), str):
                rule["match"] = rule["match"].replace(r"layers\.45\.", r"layers\.2\.")
        st_path = tmp_path / "glm5_tiny_settings.json"
        st_path.write_text(json.dumps(st_doc), encoding="utf-8")
        eval_model_settings = st_path
        extra_args = [
            "--model-settings", str(st_path),
            "--rounding", "onesided", "--coverage", "none", "--mtp", "packed4",
        ]
        expect_groups |= {"experts", "mtp"}
    elif adapter_name == "ergo":
        from tests.test_ergo_family import _make_synthetic_ergo_dir
        mdir = _make_synthetic_ergo_dir(tmp_path / "m_ergo", mxfp4=False, n_layers=2)
        _write_minimal_tokenizer(mdir, 128)
        extra_args = ["--rounding", "onesided", "--coverage", "none"]
        expect_groups |= {"experts"}
    elif adapter_name == "hy_v4_flash":
        from safetensors.torch import load_file as st_load_file
        from tests.test_hy_v4_flash_family import _make_synthetic_hy4_dir
        mdir = _make_synthetic_hy4_dir(tmp_path / "m_hy4")
        # Upgrade synthetic Engram head dim 16 -> 32 (SPEC §5.6) and qk_rope 8 -> 16 (multiple of 16)
        cfg_h = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        tc_h = cfg_h["text_config"]
        tc_h["engram_n_embed_per_ngram"] = 64  # 2 heads * 32 -> total ple_dim=128
        tc_h["qk_nope_head_dim"] = 16
        tc_h["qk_rope_head_dim"] = 16
        tc_h["swa_qk_nope_head_dim"] = 16
        tc_h["swa_qk_rope_head_dim"] = 16
        tc_h["rope_parameters"]["sliding_attention"]["mrope_section"] = [4, 2, 2]
        tc_h["rope_parameters"]["deepseek_sparse_attention"]["mrope_section"] = [4, 2, 2]
        (mdir / "config.json").write_text(json.dumps(cfg_h, indent=2), encoding="utf-8")
        sd_h = st_load_file(str(mdir / "model.safetensors"))
        g_h = torch.Generator().manual_seed(777)
        D_h = tc_h["hidden_size"]
        kv_rank_h = tc_h["kv_lora_rank"]
        for l_i in range(4):
            nh_i = tc_h["swa_num_attention_heads"] if l_i == 2 else tc_h["num_attention_heads"]
            sd_h[f"model.layers.{l_i}.self_attn.kv_a_proj_with_mqa.weight"] = (
                torch.randn(kv_rank_h + 16, D_h, generator=g_h) * 0.05
            ).to(torch.bfloat16)
            sd_h[f"model.layers.{l_i}.self_attn.kv_b_proj.weight"] = (
                torch.randn(nh_i * (16 + tc_h["v_head_dim"]), kv_rank_h, generator=g_h) * 0.05
            ).to(torch.bfloat16)
        ep = "model.layers.1.engram_layer."
        n_rows_e = sd_h[ep + "multi_head_embedding.embedding.weight"].shape[0]
        sd_h[ep + "multi_head_embedding.embedding.weight"] = (torch.randn(n_rows_e, 32, generator=g_h) * 0.8).to(torch.bfloat16)
        for hi in range(4):
            sd_h[ep + f"lookup_per_head_norms.{hi}.weight"] = torch.ones(32, dtype=torch.bfloat16)
        for si in range(4):
            sd_h[ep + f"key_projs.{si}.weight"] = (torch.randn(D_h, 128, generator=g_h) * 0.05).to(torch.bfloat16)
        sd_h[ep + "value_proj.weight"] = (torch.randn(D_h, 128, generator=g_h) * 0.05).to(torch.bfloat16)
        save_file(sd_h, str(mdir / "model.safetensors"))
        _write_minimal_tokenizer(mdir, 128)
        vocab = 100
        extra_args = ["--rounding", "onesided", "--coverage", "none", "--table", "fq4"]
        expect_groups |= {"experts", "tables"}
        check_host_table_b2 = True
    elif adapter_name == "deepseek_v41":
        from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir
        mdir = _make_synthetic_dsv41_dir(tmp_path / "m_dsv41", quantized_src=True)
        _write_minimal_tokenizer(mdir, 128)
        extra_args = ["--rounding", "onesided", "--coverage", "none", "--table", "fq4"]
        expect_groups |= {"experts", "tables"}
        check_host_table_b2 = True
    elif adapter_name == "inkling2":
        _install_stub_inkling2_loop_module(monkeypatch)
        mdir = _make_tiny_inkling2_loop_dir(tmp_path / "m_inkling2")
        # Build lightweight settings profile using Inkling2LoopArch + exact stub names
        st_doc = json.loads((fitq_settings.DIR / "inkling2_loop.json").read_text(encoding="utf-8"))
        st_doc["architecture"]["embedding"] = "embed_tokens.weight"
        st_doc["architecture"]["module_layer_prefix"] = "model.llm.layers."
        st_doc["architecture"]["routers"] = {"_StubRouter": "softmax_topk_renorm_f32"}
        st_doc["architecture"]["experts"]["module"] = "mlp.experts"
        st_doc["architecture"]["experts"]["router"] = "mlp.router"
        st_doc["architecture"]["experts"]["fused"] = {"gate_up": "mlp.experts.gate_up_proj", "down": "mlp.experts.down_proj"}
        st_doc["architecture"]["model_names"] = {
            "embedding": "model.llm.embed_tokens.weight",
            "embed_norm": "model.llm.embed_tokens.embed_norm.weight",
            "final_norm": "model.llm.norm.weight",
            "final_input": "model.llm.final_input.query",
            "message_input": "model.llm.message_input.query",
        }
        st_doc["roles"] = [
            {"role": "attn", "match": r"{layer}self_attn\.(q|k|v|o)_proj\.weight$", "kind": "packed"},
            {"role": "experts", "match": r"{layer}mlp\.experts\.(gate_up|down)_proj$", "kind": "packed"},
            {"role": "router", "match": r"{layer}mlp\.router\.weight$", "kind": "exact"},
            {"role": "norms", "match": r"{layer}(input_layernorm|post_attention_layernorm)\.weight$", "kind": "exact"},
            {"role": "norms", "match": r"{prefix}(norm\.weight|embed_tokens\.embed_norm\.weight)$", "kind": "exact"},
            {"role": "exact_misc", "match": r"{prefix}(final_input|message_input)\.query$", "kind": "exact"},
            {"role": "embedding", "match": r"{prefix}embed_tokens\.weight$", "kind": "int8row"},
            {"role": "head", "match": r"^{prefix}unembed\.weight$", "kind": "plain8"},
            {"role": "vision", "match": r"^model\.vision\.", "kind": "exact"},
        ]
        st_doc["linear_roles"] = {
            "self_attn.q_proj": "attn", "self_attn.k_proj": "attn",
            "self_attn.v_proj": "attn", "self_attn.o_proj": "attn",
        }
        st_doc["engine_groups"] = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]]
        st_doc["rounding"] = {"onesided": ["self_attn.v_proj"], "shared_expert_inputs": []}
        st_path = tmp_path / "inkling2_tiny_settings.json"
        st_path.write_text(json.dumps(st_doc), encoding="utf-8")
        eval_model_settings = st_path

        import transformers
        import transformers.conversion_mapping as _cm
        from fitq.convert.families.inkling2 import Inkling2LoopArch

        monkeypatch.setattr(_cm, "get_checkpoint_conversion_mapping", lambda name: [])
        monkeypatch.setattr(
            Inkling2LoopArch,
            "_load_config",
            lambda self: (
                json.loads((self.path / "config.json").read_text()),
                "inkling2_loop",
                types.SimpleNamespace(**json.loads((self.path / "config.json").read_text())["text_config"]),
            ),
        )
        extra_args = [
            "--model-settings", str(st_path),
            "--rounding", "onesided", "--coverage", "none", "--vision", "int8row",
        ]
        expect_groups |= {"experts", "vision"}
    else:
        raise AssertionError(adapter_name)

    calib_dir = _make_calib_dir(tmp_path / f"calib_{adapter_name}", n_rows=4, seq_len=16, vocab=vocab)
    out_dir = tmp_path / f"out_{adapter_name}"
    work_dir = tmp_path / f"work_{adapter_name}"

    # 1. Full GPU FITQ 2.0-dev sharded conversion
    _run_driver_20_sharded(mdir, calib_dir, out_dir, work_dir, bits="4", extra_args=extra_args, device="cuda")

    # 2. Strict fitq verify on Container v2 sharded output
    rec = verify_target(out_dir, check_payloads=True)
    assert rec["ok"] is True
    assert rec["version"] == FORMAT_VERSION_20
    assert rec["snapshot"] == "2.0-dev"
    assert rec["shards"] >= 2, f"{adapter_name}: expected sharded v2 output, got {rec['shards']} shards"
    assert "fq4" in rec["codes"], f"{adapter_name}: expected fq4 codes in v2 output, got {rec['codes']}"
    assert not (set(rec["codes"]) & set(fitq_codes.CODES_10)), f"{adapter_name}: FITQ 1.0 codes leaked: {rec['codes']}"

    with fitq_read(out_dir, device="cuda") as hx:
        got_groups = {s.get("group") for s in hx.shards}
        assert expect_groups.issubset(got_groups), f"{adapter_name}: missing shard groups {expect_groups - got_groups} (got {got_groups})"
        for tname, ent in hx.tensors.items():
            if ent["kind"] in ("packed", "plain8"):
                assert hx._s_row(tname).dtype == torch.float32, f"{adapter_name}: {tname} s_row not FP32!"
            if ent["kind"] == "packedrow":
                assert ent["code"] == "fq4"
                assert hx.table_rows(tname, [0, 1]).shape == (2, ent["shape"][1])

    # 3. Full GPU fitq eval round-trip (A8 route)
    rep = _eval_ckpt_ids(
        mdir, out_dir, calib_dir, device="cuda", activation="a8", model_settings=eval_model_settings,
    )
    kl_a8 = float(rep["metrics"]["kl_mean"])
    assert np.isfinite(kl_a8) and kl_a8 >= 0.0, f"{adapter_name}: invalid eval KL {kl_a8}"
    assert kl_a8 < 0.5, f"{adapter_name}: unexpectedly high fq4 KL={kl_a8:.4f}"

    # 4. B2 Host Table Evaluation + Planted-Fault RED proof for ALL 3 table-bearing adapters
    if check_host_table_b2:
        warnings_list = rep.get("warnings") or []
        assert not any("original host lookup" in w for w in warnings_list), (
            f"{adapter_name}: quantized host table fell back to original host lookup! warnings={warnings_list}"
        )
        rep_bad = _eval_ckpt_ids(
            mdir, out_dir, calib_dir, device="cuda", activation="a8",
            model_settings=eval_model_settings, table_row_permute=True,
        )
        kl_bad = float(rep_bad["metrics"]["kl_mean"])
        assert np.isfinite(kl_bad) and kl_bad > kl_a8, (
            f"{adapter_name}: planted-fault table_row_permute=True did not increase KL "
            f"(good={kl_a8:.6f}, permuted={kl_bad:.6f})"
        )

    # 5. Planted-fault RED: flipping 1 bit in a v2 shard MUST fail verify_target
    first_shard = next(out_dir.glob("*.fitq.shard"))
    orig_bytes = first_shard.read_bytes()
    try:
        corrupted = bytearray(orig_bytes)
        corrupted[0] ^= 0x01
        first_shard.write_bytes(bytes(corrupted))
        with pytest.raises(VerifyError):
            verify_target(out_dir, check_payloads=True)
    finally:
        first_shard.write_bytes(orig_bytes)
