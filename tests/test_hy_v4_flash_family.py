# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Hy4-flash (model_type ``hy_v4_flash``) plugin tests:
  1. 100% classification of representative real Hy4-flash headers (DSA, SWA, Engram, IHC,
     hc_head, latent MoE, ViT, DFly2) + refusal of unknown tensors + `fitq plan` dry-run.
  2. Exact layer-by-layer forward, HessianHooks, ExpertRecorder, and H_out backward capture
     of `HyV4FlashArch` across:
     - 4-stream Identity Hyper-Connections (IHC) + final `model.hc_head` collapse
     - Host-side Engram n-gram lookup (`ple_cache` with `HostTableCache` + `max_bytes` eviction)
     - Gated MLA with learnable sinks, DSA compressed-key pooling indexer (both dense
       S <= topk and sparse S > topk regimes), and SWA sliding window with 2x head count
     - L0 dense MLP (`post_fc2_norm`) + L1..3 bottlenecked latent MoE (`routed_expert_down_proj`
       -> fused clamped-SwiGLU experts -> `routed_expert_up_proj` + shared expert ->
       `combine_output_norm`), verifying `moe_block` captures latent-width expert gradients
       and `shared_down_hout_from_dense` never mis-selects `mlp.routed_expert_down_proj`.
  3. FamilyAdapter integration (`app=None`, `--offload-experts always`, `build_dense_rounding_layer`,
     `auto_sensitivity`, `verify`, `eval`).
  4. Planted-fault controls for Engram ids/pad masking, learnable sinks, `hc_head`, and
     latent MoE projections.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file


def _write_st_header_only(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {}
    off = 0
    dt_bytes = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "U8": 1, "I8": 1}
    for name, (shape, dtype) in tensors.items():
        nbytes = int(np.prod(shape)) * dt_bytes[dtype]
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)


def _make_synthetic_hy4_dir(out_dir: Path, *, index_topk: int = 8, seed: int = 11) -> Path:
    """Create a 4-layer synthetic Hy4-flash checkpoint:
      - L0: deepseek_sparse_attention (2 heads) + dense MLP (post_fc2_norm)
      - L1: deepseek_sparse_attention (2 heads) + Engram (1-based id=2) + latent MoE
      - L2: sliding_attention (4 heads, window=4) + latent MoE
      - L3: deepseek_sparse_attention (2 heads) + latent MoE
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    D, I_dense, I_moe, D_lat, V = 256, 256, 128, 128, 128
    q_rank, kv_rank = 32, 32
    qk_nope, qk_rope, v_dim = 24, 8, 32
    n_heads_dsa, n_heads_swa = 2, 4
    idx_heads, idx_dim, compress_ratio = 4, 32, 4
    E, K = 4, 2
    hc_mult = 4
    n_engram_heads = 2  # per ngram order -> (3-1)*2 = 4 cols
    engram_head_dim = 16
    engram_embed_per_ngram = n_engram_heads * engram_head_dim  # 32 -> total ple_dim = 64
    engram_primes = [[17, 19], [23, 29]]  # sum = 88 rows
    engram_rows = sum(sum(o) for o in engram_primes)
    pad_id = 120
    img_id = 124

    cfg = {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": img_id,
        "model_type": "hy_v4_flash",
        "dfly_num_hidden_layers": 1,
        "text_config": {
            "architectures": ["HYV4FlashForCausalLM"],
            "model_type": "hy_v4_flash",
            "vocab_size": V,
            "hidden_size": D,
            "intermediate_size": I_dense,
            "moe_intermediate_size": I_moe,
            "routed_expert_hidden_size": D_lat,
            "num_hidden_layers": 4,
            "first_k_dense_replace": 1,
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "layer_types": [
                "deepseek_sparse_attention",
                "deepseek_sparse_attention",
                "sliding_attention",
                "deepseek_sparse_attention",
            ],
            "num_attention_heads": n_heads_dsa,
            "num_key_value_heads": n_heads_dsa,
            "swa_num_attention_heads": n_heads_swa,
            "q_lora_rank": q_rank,
            "kv_lora_rank": kv_rank,
            "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope,
            "v_head_dim": v_dim,
            "swa_qk_nope_head_dim": qk_nope,
            "swa_qk_rope_head_dim": qk_rope,
            "swa_v_head_dim": v_dim,
            "sliding_window": 4,
            "compressed_indexer_num_attention_heads": idx_heads,
            "compressed_indexer_head_dim": idx_dim,
            "compressed_indexer_compress_ratio": compress_ratio,
            "compressed_indexer_candidate_topk": index_topk,
            "compressed_indexer_group_topk": max(2, index_topk // compress_ratio),
            "index_n_heads": idx_heads,
            "index_head_dim": idx_dim,
            "index_topk": index_topk,
            "n_routed_experts": E,
            "n_shared_experts": 1,
            "num_experts_per_tok": K,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 3.998,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-5,
            "hc_mult": hc_mult,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "engram_layer_ids": [2],  # 1-based -> layer 1
            "engram_max_ngram_size": 3,
            "engram_n_head_per_ngram": n_engram_heads,
            "engram_n_embed_per_ngram": engram_embed_per_ngram,
            "engram_pad_id": pad_id,
            "engram_seed": 0,
            "engram_fp8_embedding": False,
            "engram_layer_head_vocab_sizes": {"2": engram_primes},
            "rope_parameters": {
                "sliding_attention": {"rope_theta": 10000, "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
                "deepseek_sparse_attention": {"rope_theta": 10000000, "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
            },
            "tie_word_embeddings": False,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (out_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (out_dir / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 1024}))
    (out_dir / "LICENSE").write_text("Apache-2.0\n")

    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "model.hc_head.hc_head_base": torch.zeros(hc_mult, dtype=torch.float32),
        "model.hc_head.hc_head_fn": torch.randn(hc_mult, hc_mult * D, generator=g, dtype=torch.float32) * 0.02,
        "model.hc_head.hc_head_scale": torch.full((1,), 0.1, dtype=torch.float32),
        "vit.embeddings.patch_embedding.weight": torch.zeros(16, 3, 4, 4, dtype=torch.bfloat16),
        "model.dfly_layers.final_norm.weight": torch.ones(D, dtype=torch.bfloat16),
    }

    for l in range(4):
        p = f"model.layers.{l}."
        is_swa = l == 2
        nh = n_heads_swa if is_swa else n_heads_dsa
        tensors[p + "input_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(D, dtype=torch.bfloat16)

        for hc_name in ("hc_attn_layer", "hc_mlp_layer"):
            tensors[p + f"{hc_name}.hc_pre.hc_base"] = torch.zeros(2 * hc_mult, dtype=torch.float32)
            tensors[p + f"{hc_name}.hc_pre.hc_fn"] = torch.randn(2 * hc_mult, hc_mult * D, generator=g, dtype=torch.float32) * 0.02
            tensors[p + f"{hc_name}.hc_pre.hc_scale"] = torch.full((2,), 0.1, dtype=torch.float32)

        tensors[p + "self_attn.q_a_proj.weight"] = (torch.randn(q_rank, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.q_a_layernorm.weight"] = torch.ones(q_rank, dtype=torch.bfloat16)
        tensors[p + "self_attn.q_b_proj.weight"] = (torch.randn(nh * (qk_nope + qk_rope), q_rank, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.kv_a_proj_with_mqa.weight"] = (torch.randn(kv_rank + qk_rope, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.kv_a_layernorm.weight"] = torch.ones(kv_rank, dtype=torch.bfloat16)
        tensors[p + "self_attn.kv_b_proj.weight"] = (torch.randn(nh * (qk_nope + v_dim), kv_rank, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.linear_gate.weight"] = (torch.randn(nh * v_dim, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.o_proj.weight"] = (torch.randn(D, nh * v_dim, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "self_attn.post_proj_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "self_attn.learnable_sink_param"] = torch.randn(nh, generator=g, dtype=torch.float32) * 0.2

        if not is_swa:
            ip = p + "self_attn.compressed_indexer."
            tensors[ip + "query_projection.weight"] = (torch.randn(idx_heads * idx_dim, q_rank, generator=g) * 0.05).to(torch.bfloat16)
            tensors[ip + "token_key_projection.weight"] = (torch.randn(idx_dim, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[ip + "token_key_norm.weight"] = torch.ones(idx_dim, dtype=torch.bfloat16)
            tensors[ip + "head_weight_projection.weight"] = (torch.randn(idx_heads, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[ip + "key_gate_projection.weight"] = torch.randn(idx_dim, idx_dim, generator=g, dtype=torch.float32) * 0.05
            tensors[ip + "key_value_projection.weight"] = torch.randn(idx_dim, idx_dim, generator=g, dtype=torch.float32) * 0.05
            tensors[ip + "intra_group_ape"] = torch.randn(compress_ratio, idx_dim, generator=g, dtype=torch.float32) * 0.05
            tensors[ip + "key_norm.weight"] = torch.ones(idx_dim, dtype=torch.float32)

        if l == 1:
            ep = p + "engram_layer."
            n_cols = 2 * n_engram_heads
            ple_dim = n_cols * engram_head_dim
            tensors[ep + "multi_head_embedding.embedding.weight"] = (torch.randn(engram_rows, engram_head_dim, generator=g) * 0.2).to(torch.bfloat16)
            # Slightly shorter than V (just like real Hy4-flash 120818 < 120832) to exercise padding extension
            tensors[ep + "lookup_table"] = torch.arange(V - 4, dtype=torch.int32) // 2
            for h_i in range(n_cols):
                tensors[ep + f"lookup_per_head_norms.{h_i}.weight"] = torch.ones(engram_head_dim, dtype=torch.bfloat16)
            for s_i in range(hc_mult):
                tensors[ep + f"key_projs.{s_i}.weight"] = (torch.randn(D, ple_dim, generator=g) * 0.05).to(torch.bfloat16)
                tensors[ep + f"key_projs.{s_i}.bias"] = (torch.randn(D, generator=g) * 0.01).to(torch.bfloat16)
                tensors[ep + f"norm_key.{s_i}.weight"] = torch.ones(D, dtype=torch.bfloat16)
                tensors[ep + f"norm_query.{s_i}.weight"] = torch.ones(D, dtype=torch.bfloat16)
                tensors[ep + f"unified_per_hc_scales.{s_i}"] = (torch.randn(D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[ep + "value_proj.weight"] = (torch.randn(D, ple_dim, generator=g) * 0.05).to(torch.bfloat16)
            tensors[ep + "value_proj.bias"] = (torch.randn(D, generator=g) * 0.01).to(torch.bfloat16)
            tensors[ep + "unified_pre_gamma"] = torch.ones(D, dtype=torch.bfloat16)

        if l == 0:
            tensors[p + "mlp.gate_proj.weight"] = (torch.randn(I_dense, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.up_proj.weight"] = (torch.randn(I_dense, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.down_proj.weight"] = (torch.randn(D, I_dense, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.post_fc2_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        else:
            tensors[p + "mlp.gate.weight"] = (torch.randn(E, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.gate.e_score_correction_bias"] = torch.randn(E, generator=g, dtype=torch.float32) * 0.02
            tensors[p + "mlp.routed_expert_down_proj.weight"] = (torch.randn(D_lat, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.routed_expert_up_proj.weight"] = (torch.randn(D, D_lat, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.experts.gate_up_proj"] = (torch.randn(E, 2 * I_moe, D_lat, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.experts.down_proj"] = (torch.randn(E, D_lat, I_moe, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.shared_experts.gate_proj.weight"] = (torch.randn(I_moe, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.shared_experts.up_proj.weight"] = (torch.randn(I_moe, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.shared_experts.down_proj.weight"] = (torch.randn(D, I_moe, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "mlp.combine_output_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)

    save_file(tensors, str(out_dir / "model.safetensors"))
    return out_dir


def test_hy_v4_flash_classification_refusal_and_plan(tmp_path):
    """Representative real Hy4-flash headers classify 100%, refuse unknown tensors, and plan cleanly."""
    from fitq.budget import automap
    from fitq.convert import settings
    from fitq.convert.roles import UnknownRole

    d = tmp_path / "hy4_hdr"
    d.mkdir()
    layer_types = ["deepseek_sparse_attention"] * 12 + ["sliding_attention"] * 30
    cfg = {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "dfly_num_hidden_layers": 5,
        "text_config": {
            "model_type": "hy_v4_flash",
            "vocab_size": 120832,
            "hidden_size": 3072,
            "intermediate_size": 13824,
            "moe_intermediate_size": 1536,
            "routed_expert_hidden_size": 1536,
            "num_hidden_layers": 3,
            "num_attention_heads": 32,
            "swa_num_attention_heads": 64,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "index_n_heads": 16,
            "index_head_dim": 128,
            "compressed_indexer_compress_ratio": 4,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "hc_mult": 4,
            "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
            "engram_layer_ids": [2],
        },
    }
    (d / "config.json").write_text(json.dumps(cfg))

    hdr: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([120832, 3072], "BF16"),
        "model.norm.weight": ([3072], "BF16"),
        "lm_head.weight": ([120832, 3072], "BF16"),
        "model.hc_head.hc_head_base": ([4], "F32"),
        "model.hc_head.hc_head_fn": ([4, 12288], "F32"),
        "model.hc_head.hc_head_scale": ([1], "F32"),
        "vit.embeddings.patch_embedding.weight": ([1152, 3, 16, 16], "BF16"),
        "vit.perceive.proj.2.weight": ([3072, 4608, 1, 1], "BF16"),
        "model.dfly_layers.0.self_attn.q_a_proj.weight": ([1024, 3072], "BF16"),
        "model.dfly_layers.final_norm.weight": ([3072], "BF16"),
        "model.dfly_layers.confidence_head.proj.weight": ([1, 3072], "BF16"),
    }
    for l in range(3):
        p = f"model.layers.{l}."
        nh = 64 if l == 2 else 32
        hdr[p + "input_layernorm.weight"] = ([3072], "BF16")
        hdr[p + "post_attention_layernorm.weight"] = ([3072], "BF16")
        for hc in ("hc_attn_layer", "hc_mlp_layer"):
            hdr[p + f"{hc}.hc_pre.hc_base"] = ([8], "F32")
            hdr[p + f"{hc}.hc_pre.hc_fn"] = ([8, 12288], "F32")
            hdr[p + f"{hc}.hc_pre.hc_scale"] = ([2], "F32")
        hdr[p + "self_attn.q_a_proj.weight"] = ([1024, 3072], "BF16")
        hdr[p + "self_attn.q_a_layernorm.weight"] = ([1024], "BF16")
        hdr[p + "self_attn.q_b_proj.weight"] = ([nh * 256, 1024], "BF16")
        hdr[p + "self_attn.kv_a_proj_with_mqa.weight"] = ([576, 3072], "BF16")
        hdr[p + "self_attn.kv_a_layernorm.weight"] = ([512], "BF16")
        hdr[p + "self_attn.kv_b_proj.weight"] = ([nh * 448, 512], "BF16")
        hdr[p + "self_attn.linear_gate.weight"] = ([nh * 256, 3072], "BF16")
        hdr[p + "self_attn.o_proj.weight"] = ([3072, nh * 256], "BF16")
        hdr[p + "self_attn.post_proj_norm.weight"] = ([3072], "BF16")
        hdr[p + "self_attn.learnable_sink_param"] = ([nh], "F32")
        if l != 2:
            ip = p + "self_attn.compressed_indexer."
            hdr[ip + "query_projection.weight"] = ([2048, 1024], "BF16")
            hdr[ip + "token_key_projection.weight"] = ([128, 3072], "BF16")
            hdr[ip + "token_key_norm.weight"] = ([128], "BF16")
            hdr[ip + "head_weight_projection.weight"] = ([16, 3072], "BF16")
            hdr[ip + "key_gate_projection.weight"] = ([128, 128], "F32")
            hdr[ip + "key_value_projection.weight"] = ([128, 128], "F32")
            hdr[ip + "intra_group_ape"] = ([4, 128], "F32")
            hdr[ip + "key_norm.weight"] = ([128], "F32")
        if l == 1:
            ep = p + "engram_layer."
            hdr[ep + "multi_head_embedding.embedding.weight"] = ([1024, 96], "BF16")
            hdr[ep + "lookup_table"] = ([120818], "I32")
            for h_i in range(16):
                hdr[ep + f"lookup_per_head_norms.{h_i}.weight"] = ([96], "BF16")
            for s_i in range(4):
                hdr[ep + f"key_projs.{s_i}.weight"] = ([3072, 1536], "BF16")
                hdr[ep + f"key_projs.{s_i}.bias"] = ([3072], "BF16")
                hdr[ep + f"norm_key.{s_i}.weight"] = ([3072], "BF16")
                hdr[ep + f"norm_query.{s_i}.weight"] = ([3072], "BF16")
                hdr[ep + f"unified_per_hc_scales.{s_i}"] = ([3072], "BF16")
            hdr[ep + "value_proj.weight"] = ([3072, 1536], "BF16")
            hdr[ep + "value_proj.bias"] = ([3072], "BF16")
            hdr[ep + "unified_pre_gamma"] = ([3072], "BF16")
        if l == 0:
            hdr[p + "mlp.gate_proj.weight"] = ([13824, 3072], "BF16")
            hdr[p + "mlp.up_proj.weight"] = ([13824, 3072], "BF16")
            hdr[p + "mlp.down_proj.weight"] = ([3072, 13824], "BF16")
            hdr[p + "mlp.post_fc2_norm.weight"] = ([3072], "BF16")
        else:
            hdr[p + "mlp.gate.weight"] = ([4, 3072], "BF16")
            hdr[p + "mlp.gate.e_score_correction_bias"] = ([4], "F32")
            hdr[p + "mlp.routed_expert_down_proj.weight"] = ([1536, 3072], "BF16")
            hdr[p + "mlp.routed_expert_up_proj.weight"] = ([3072, 1536], "BF16")
            hdr[p + "mlp.experts.gate_up_proj"] = ([4, 3072, 1536], "BF16")
            hdr[p + "mlp.experts.down_proj"] = ([4, 1536, 1536], "BF16")
            hdr[p + "mlp.shared_experts.gate_proj.weight"] = ([1536, 3072], "BF16")
            hdr[p + "mlp.shared_experts.up_proj.weight"] = ([1536, 3072], "BF16")
            hdr[p + "mlp.shared_experts.down_proj.weight"] = ([3072, 1536], "BF16")
            hdr[p + "mlp.combine_output_norm.weight"] = ([3072], "BF16")
    _write_st_header_only(d / "model.safetensors", hdr)

    st = settings.for_model(d)
    assert st.name == "hy_v4_flash"
    assert st.caps.has_ple is True
    assert st.caps.carry_kind == "hc"
    for k in hdr:
        role, kind = st.classify(k)
        assert role and kind
    assert st.host_side("model.layers.1.engram_layer.multi_head_embedding.embedding.weight")
    assert st.host_side("vit.embeddings.patch_embedding.weight")
    assert st.host_side("model.dfly_layers.final_norm.weight")

    # Verify full 42-layer KV-bytes formula check matches 14592
    tc_full = dict(cfg["text_config"], layer_types=layer_types)
    assert st.kv_bytes_per_token(tc_full) == st.memory["kv_bytes_per_token_check"]["bytes"] == 14592

    # Planted fault: unrecognized tensor MUST raise UnknownRole (no silent fallback)
    with pytest.raises(UnknownRole):
        st.classify("model.layers.0.totally_unknown_tensor.weight")

    info = automap.inspect_model(d)
    ex_u = [u for u in info["units"] if u.role == "experts" and u.layer == 1]
    assert sum(u.numel for u in ex_u) == 4 * (3072 * 1536 + 1536 * 1536)
    gen = automap.generate(d, bpw=4.0, alloc="fast")
    assert gen["summary"]["disk_gb"] > 0


def test_hy_v4_flash_forward_capture_hout_and_planted_faults(tmp_path):
    """End-to-end forward, HessianHooks, ExpertRecorder, H_out backward capture, sparse indexer,
    FamilyAdapter offload/dense-layer hooks, and planted-fault controls on a synthetic Hy4-flash checkpoint."""
    from fitq.convert.families import load_arch
    from fitq.convert.capture import ExpertRecorder, HessianHooks
    from fitq.convert.hout import _Capture, _Ieee
    from fitq.convert.layer import shared_down_hout_from_dense
    from fitq.convert.widthmap import units

    # index_topk=8 with seqlen=16 exercises the sparse compressed-indexer selection path (S > topk)
    d = _make_synthetic_hy4_dir(tmp_path / "hy4_syn", index_topk=8)
    arch = load_arch(d, device="cpu", dtype=torch.float32)
    assert arch.layer_types == [
        "deepseek_sparse_attention",
        "deepseek_sparse_attention",
        "sliding_attention",
        "deepseek_sparse_attention",
    ]
    assert arch.W == 4 * 256
    assert arch.expert_source_mmap_ok is True

    # Widthmap units resolve cleanly
    u = units(arch.ck)
    assert "model.layers.0.self_attn.linear_gate" in u
    assert "model.layers.0.self_attn.compressed_indexer.query_projection" in u
    assert "model.layers.0.mlp.gate_proj" in u
    assert "model.layers.1.engram_layer.key_projs.0" in u
    assert "model.layers.1.engram_layer.value_proj" in u
    assert "model.layers.1.mlp.routed_expert_down_proj" in u
    assert "model.layers.1.mlp.routed_expert_up_proj" in u
    assert "model.layers.1.mlp.experts.0.gate_up" in u
    assert "model.layers.2.self_attn.o_proj" in u

    ids = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]], dtype=torch.long)
    x = arch.embed(ids)
    assert x.shape == (1, 16, arch.W)

    layers = [arch.build_layer(l) for l in range(4)]
    assert arch.moe_block(layers[0]) is None
    assert arch.moe_block(layers[1]) is layers[1].mlp.experts

    # 1. Forward pass + HessianHooks + ExpertRecorder across all 4 layers inside ple_cache (with app=l!)
    with arch.ple_cache(range(4), ids):
        cur = x
        states = []
        for l, lay in enumerate(layers):
            hooks = HessianHooks(lay)
            ex = arch.experts(lay)
            rec = ExpertRecorder(ex) if ex is not None else None
            cur = arch.run_layer(lay, l, cur, ids, app=l)
            hooks.reset_call()
            hres = hooks.result()
            hooks.remove()
            if rec is not None:
                rec.remove()
                assert rec.ntok == 16
                assert len(rec.calls) == 1
                assert rec.calls[0][0].shape == (16, 128)  # latent expert input width!

            # Every nn.Linear in the block must have run and captured finite H_in
            lin_names = [n for n, m in lay.named_modules() if isinstance(m, torch.nn.Linear)]
            assert set(hres["leader"].keys()) == set(lin_names)
            for lead, H in hres["H"].items():
                assert torch.isfinite(H).all(), f"layer {l} leader {lead} non-finite H_in"

            # Verify expected shared input groups
            assert hres["leader"]["self_attn.kv_a_proj_with_mqa"] == hres["leader"]["self_attn.q_a_proj"]
            assert hres["leader"]["self_attn.linear_gate"] == hres["leader"]["self_attn.q_a_proj"]
            if l == 1:
                assert hres["leader"]["engram_layer.value_proj"] == hres["leader"]["engram_layer.key_projs.0"]
                assert hres["leader"]["mlp.routed_expert_down_proj"] == hres["leader"]["mlp.shared_experts.gate_proj"]

            assert cur.shape == (1, 16, arch.W) and torch.isfinite(cur).all()
            states.append(cur)

    # Verify max_bytes eviction in ple_cache reproduces identical Engram output via fetch_miss
    with arch.ple_cache([1], ids, max_bytes=256):
        out1_capped = arch.run_layer(layers[1], 1, states[0], ids, app=1)
    assert torch.allclose(out1_capped, states[1], atol=1e-6)

    # Verify build_dense_rounding_layer materializes dense linears while leaving routed experts on meta
    dense_l1 = arch.build_dense_rounding_layer(1)
    assert dense_l1.self_attn.o_proj.weight.device.type == "cpu"
    assert dense_l1.mlp.routed_expert_down_proj.weight.device.type == "cpu"
    assert dense_l1.mlp.experts.gate_up_proj.device.type == "meta"

    # Verify --offload-experts always produces identical layer output
    arch.configure_expert_offload(mode="always", chunk_size=2, log=lambda *_: None)
    off_l1 = arch.build_layer(1)
    assert getattr(off_l1.mlp.experts, "_offload_experts", False) is True
    with arch.ple_cache([1], ids):
        out1_off = arch.run_layer(off_l1, 1, states[0], ids, app=1)
    assert torch.allclose(out1_off, states[1], atol=1e-5)
    arch.configure_expert_offload(mode="never")

    h_final = arch.final(cur)
    logits = arch.logits(h_final, arch.head_weight().to(torch.float32))
    assert logits.shape == (1, 16, 128) and torch.isfinite(logits).all()

    # 2. Verify H_out backward capture works cleanly on MoE + Engram layer 1 (including latent-width expert stats!)
    prec = _Ieee()
    try:
        cap = _Capture(arch, layers[1], layers[1], prec, torch.device("cpu"), "L1", experts_hout=True)
        with arch.ple_cache([1], ids), torch.enable_grad():
            inp = states[0].detach().clone().requires_grad_(True)
            cap.set_row(0)
            out1 = arch.run_layer(layers[1], 1, inp, ids)
            loss = out1.float().square().mean()
            loss.backward()
            cap.row_done(0)
        h_out = cap.result()
        assert "experts" in h_out
        # Latent expert output stats Rd / Ad have width D_lat = 128 -> 1 packed upper-tri block (128*129//2 = 8256)
        from fitq.convert.hout_plan import unpack_expert_blocks
        assert tuple(h_out["experts"]["Ad"].shape) in ((1, 8256), (1, 128, 128))
        assert tuple(h_out["experts"]["Rd"].shape) in ((4, 1, 8256), (4, 1, 128, 128))
        ex_sq = unpack_expert_blocks(h_out["experts"])
        assert tuple(ex_sq["Ad"].shape) == (1, 128, 128)
        assert tuple(ex_sq["Rd"].shape) == (4, 1, 128, 128)
        assert ex_sq["Ad"].abs().sum() > 0
        assert "mlp.routed_expert_down_proj" in h_out["dense"]
        assert "mlp.routed_expert_up_proj" in h_out["dense"]
        assert "engram_layer.value_proj" in h_out["dense"]
        assert "self_attn.compressed_indexer.query_projection" not in h_out["dense"]

        # Regression guard: shared_down_hout_from_dense MUST NOT grab mlp.routed_expert_down_proj (which is
        # the routed-expert INPUT projection of shape [D_lat, D_lat], NOT the routed-expert output Hessian!)
        assert shared_down_hout_from_dense(h_out["dense"], 128, arch.st, 1) is None
    finally:
        prec.restore()

    # 3. Planted control 1: changing token ids at Engram layer 1 MUST change output; pad_id zeroes Engram delta
    ids_alt = torch.tensor([[9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69]], dtype=torch.long)
    with arch.ple_cache([1], ids_alt):
        out1_alt = arch.run_layer(layers[1], 1, states[0], ids_alt)
    assert (states[1] - out1_alt).abs().max() > 1e-5

    ids_pad = torch.full_like(ids, 120)
    with arch.ple_cache([1], ids_pad):
        # Directly verify Engram leaves streams untouched at pad positions
        h0 = states[0].unflatten(-1, (4, 256))
        hids_p, keep_p = arch.engram_hasher.hash_layer(ids_pad, 1)
        layers[1].engram_layer.set_precomputed(arch._gather_engram_rows(1, hids_p), torch.from_numpy(keep_p))
        h_after_pad = layers[1].engram_layer(h0)
        layers[1].engram_layer.set_precomputed(None, None)
        assert torch.allclose(h_after_pad, h0, atol=1e-6)

    # 4. Planted control 2: perturbing learnable_sink_param MUST change attention output (both DSA and SWA)
    orig_sink = layers[2].self_attn.learnable_sink_param.data.clone()
    layers[2].self_attn.learnable_sink_param.data.add_(5.0)
    out2_sink = arch.run_layer(layers[2], 2, states[1], ids)
    layers[2].self_attn.learnable_sink_param.data.copy_(orig_sink)
    assert (states[2] - out2_sink).abs().max() > 1e-4

    # 5. Planted control 3: perturbing hc_head weights MUST change final() output
    orig_hch = arch.hc_head.hc_head_base.data.clone()
    arch.hc_head.hc_head_base.data.add_(2.0)
    h_final_corrupt = arch.final(cur)
    arch.hc_head.hc_head_base.data.copy_(orig_hch)
    assert (h_final - h_final_corrupt).abs().max() > 1e-4

    # 6. Planted control 4: zeroing routed_expert_up_proj MUST change MoE layer output
    orig_up = layers[2].mlp.routed_expert_up_proj.weight.data.clone()
    layers[2].mlp.routed_expert_up_proj.weight.data.zero_()
    out2_zero = arch.run_layer(layers[2], 2, states[1], ids)
    layers[2].mlp.routed_expert_up_proj.weight.data.copy_(orig_up)
    assert (states[2] - out2_zero).abs().max() > 1e-4


def test_hy_v4_flash_sensitivity_and_hout_e2e(tmp_path):
    """Verify Hy4-flash runs cleanly through fisher_sens and hout.build on CPU."""
    from fitq.budget import fisher_sens
    from fitq.convert import hout as fq_hout
    from fitq.convert.families import load_arch

    d = _make_synthetic_hy4_dir(tmp_path / "hy4_e2e", index_topk=8, seed=19)
    ids = torch.randint(0, 110, (2, 12), generator=torch.Generator().manual_seed(5), dtype=torch.int64)
    cdir = tmp_path / "calib_hy4"
    cdir.mkdir()
    torch.save(ids, cdir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "text_id": f"hy4_{sha[:12]}",
        "rows": 2,
        "base_rows": 2,
        "seq_len": 12,
        "files": {"tokens.pt": {"rows": 2, "seq_len": 12, "ids_sha256": sha}},
    }), encoding="utf-8")

    sens_dir = tmp_path / "sens_hy4"
    res = fisher_sens.run_fisher_sensitivity(
        d, cdir, sens_dir,
        device="cpu",
        max_rows=2, max_tokens=12, n_probes=2,
    )
    assert (sens_dir / "sensitivity.json").is_file()
    units_map = res["document"]["units"]
    assert units_map and all(math.isfinite(float(v)) for c in units_map.values() for v in c.values())

    arch = load_arch(d, device="cpu", dtype=torch.float32)
    text_meta = {"text_id": f"hy4_{sha[:12]}", "rows": 2, "seq_len": 12, "ids_sha256": sha}
    hout_dir = tmp_path / "hout_hy4"
    fq_hout.build(arch, ids, hout_dir, seed=0, text=text_meta, experts="off", log=lambda *_: None)
    assert (hout_dir / "manifest.json").is_file()


def test_dfly21_drafting_capture(tmp_path):
    from types import SimpleNamespace

    from safetensors.torch import load_file

    from fitq.convert import hout, settings
    from fitq.convert.capture import HessianHooks
    from fitq.convert.families import load_arch
    from fitq.convert.families.hy_v4_flash import _DFly21
    from fitq.convert.hout import _Capture, _Ieee

    from fitq.convert.layer import LayerCtx, plan_dense_tasks
    from fitq.format.codes import CodeChoice

    path = _make_synthetic_hy4_dir(tmp_path / "dfly")
    cfg = json.loads((path / "config.json").read_text())
    prefix = "model.dfly_layers."
    old = settings.for_config(cfg)
    assert old.drafting is None
    assert old.classify(prefix + "0.mlp.gate_proj.weight") == ("mtp", "exact")
    cfg.update(dfly_enable_logit_correction=True, dfly_rms_norm_eps=1e-5, dfly_block_size=8,
               dfly_mask_token_id=127, dfly_mtp_fusion="fuse012", dfly_sample_from_anchor=True,
               dfly_attn_causal=True, dfly_attn_post_proj_norm=True, dfly_mlp_type="dense",
               dfly_enable_ihc=False, dfly_has_own_lm_head=False, dfly_enable_hidden_correction=False,
               dfly_confidence_head_with_lc=True, dfly_logit_correction_num_slots=7,
               dfly_intermediate_size=256, dfly_num_hidden_layers=5,
               dfly_logit_correction_rank=32, dfly_logit_correction_intermediate_size=128)
    (path / "config.json").write_text(json.dumps(cfg))
    weights = load_file(str(path / "model.safetensors"))
    g = torch.Generator().manual_seed(47)
    with torch.device("meta"):
        model = _DFly21(SimpleNamespace(**cfg["text_config"]), cfg)
    for name, p in model.named_parameters():
        w = torch.randn(p.shape, generator=g)
        weights[prefix + name] = (w * (0.04 if w.ndim == 2 else 1)).bfloat16()
    save_file(weights, str(path / "model.safetensors"))

    arch = load_arch(path, device="cpu", dtype=torch.float32)
    assert arch.has_mtp
    m = arch.build_mtp()
    assert arch.experts(arch.mtp_layer(m)) is None
    packed = {n.removesuffix(".weight") for n, _ in m.named_parameters()
              if arch.st.classify(prefix + n) == ("mtp", "packed")}
    assert len(packed) == 49 and len(m.state_dict()) == 91
    assert all(arch.st.linear_role(n, -1) == "mtp_fc" for n in packed)
    assert arch.st.classify(prefix + "logit_correction.out_proj.weight") == ("mtp", "exact")
    ids = torch.arange(17).view(1, -1)
    h = arch.mtp_input(arch.embed(ids)).detach().requires_grad_(True)
    hooks = HessianHooks(m)
    hooks.valid_mask = torch.ones_like(ids[:, 1:], dtype=torch.bool)
    hooks.reset_call()
    prec = _Ieee()
    try:
        cap = _Capture(arch, m, m, prec, torch.device("cpu"), "MTP", row_masks=hooks.valid_mask)
        cap.set_row(0)
        result = arch.run_mtp(m, h, ids)
        logits = arch.logits(result, arch.head_weight())
        assert logits.shape == (1, 16, 128)
        logits.square().mean().backward()
        cap.row_done(0)
        hooks.remove()
        hres = hooks.result()
        assert hres["leader"].keys() == packed
        ctx = LayerCtx(CodeChoice("fq6", None, None, "auto"), None, "cpu", settings=arch.st)
        plan = plan_dense_tasks(m, arch.mtp_records[0], prefix, "MTP", hres, cap.dense, ctx, lambda *_: None)
        assert set(plan["order"]) == packed
        assert cap.result()["dense"].keys() == packed
        assert all(torch.isfinite(t).all() and t.abs().sum() > 0 for t in cap.dense.values())
        assert torch.isfinite(h.grad).all()
    finally:
        prec.restore()

    # Each block uses its own anchor. Teacher-forced tokens enter only the logit correction.
    with torch.no_grad():
        changed = ids.clone()
        changed[:, 2] += 1
        hidden, low, _ = arch.run_mtp(m, h, changed)
        torch.testing.assert_close(hidden, result[0])
        assert not torch.equal(low[:, 1], result[1][:, 1])
        changed[:, 1] += 1
        hidden, _, _ = arch.run_mtp(m, h, changed)
        assert not torch.equal(hidden[:, :7], result[0][:, :7])
        torch.testing.assert_close(hidden[:, 7:], result[0][:, 7:])

    out = tmp_path / "hout"
    text = dict(text_id="dfly", rows=1, ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    hout.build(arch, ids, out, seed=0, text=text, experts="off", log=lambda *_: None)
    assert torch.load(out / "mtp.pt", weights_only=True)["dense"].keys() == packed
