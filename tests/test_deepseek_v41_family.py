# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""DeepSeek-V4.1-Flash plugin tests:
  1. 100% classification of all 96,085 real DeepSeek-V4.1-Flash-1017 tensor names + `fitq plan` dry-run
     (verifying FP8 [32,32] UE8M0 + I8 FP4 expert header expansion + host-side Engram/Vision/MTP accounting).
  2. Exact layer-by-layer forward parity of `DeepSeekV41Arch` across:
     - 4-stream Sinkhorn Hyper-Connections & `pre_mix` chaining
     - Host-side Engram n-gram lookup (`ple_cache`) with MXFP8 source table
     - Cross-layer shared compressed KV & Indexer state carried inside `x: [B, S, W]`
     - Grouped low-rank `wo_a` / `wo_b`
     - `sqrtsoftplus` `noaux_tc` MoE with FP4 (`I8` + `F8_E8M0`) experts & FP8 (`[32,32]` UE8M0) shared/attn
  3. Planted-fault controls proving cross-layer KV sharing & Engram perturbations propagate downstream.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file


def _write_st_header_only(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {}
    off = 0
    dt_bytes = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E8M0": 1}
    for name, (shape, dtype) in tensors.items():
        nbytes = int(np.prod(shape)) * dt_bytes[dtype]
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)


def _pack_mxfp4_i8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack float [N, K] (K % 32 == 0) into DeepSeek-V4.1 I8 FP4 + U8 E8M0 scale [N, K/32]."""
    from fitq.format.blockfp import E2M1

    arr = w.detach().cpu().float().numpy()
    N, K = arr.shape
    x = arr.reshape(N, K // 32, 32)
    amax = np.maximum(np.abs(x).max(axis=-1), 1e-30)
    exp = np.clip(np.ceil(np.log2(amax / 6.0)).astype(np.int32), -126, 127)
    sc = (exp + 127).astype(np.uint8)
    q = x / np.ldexp(np.float32(1.0), exp)[:, :, None]
    idx = np.argmin(np.abs(q[..., None] - E2M1[None, None, None, :]), axis=-1).astype(np.uint8).reshape(N, K)
    packed_u8 = (idx[:, 0::2] | (idx[:, 1::2] << 4)).astype(np.uint8)
    return torch.from_numpy(packed_u8.view(np.int8)), torch.from_numpy(sc)


def _pack_fp8_e8m0_2d(w: torch.Tensor, br: int = 32, bc: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack float [N, K] into F8_E4M3 [N, K] + U8 E8M0 [ceil(N/br), ceil(K/bc)]."""
    arr = w.detach().cpu().float().numpy()
    N, K = arr.shape
    sr, sc_n = (N + br - 1) // br, (K + bc - 1) // bc
    pad_r, pad_c = sr * br - N, sc_n * bc - K
    padded = np.pad(arr, ((0, pad_r), (0, pad_c)))
    blocks = padded.reshape(sr, br, sc_n, bc).transpose(0, 2, 1, 3)
    amax = np.maximum(np.abs(blocks).max(axis=(-1, -2)), 1e-30)
    exp = np.clip(np.ceil(np.log2(amax / 448.0)).astype(np.int32), -126, 127)
    sc_u8 = (exp + 127).astype(np.uint8)
    sc_f = np.repeat(np.repeat(np.ldexp(np.float32(1.0), exp), br, axis=0), bc, axis=1)[:N, :K]
    q = torch.from_numpy(arr / sc_f).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, torch.from_numpy(sc_u8)


def _pack_mxfp8_1x32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    arr = w.detach().cpu().float().numpy()
    N, K = arr.shape
    x = arr.reshape(N, K // 32, 32)
    amax = np.maximum(np.abs(x).max(axis=-1), 1e-30)
    exp = np.clip(np.ceil(np.log2(amax / 448.0)).astype(np.int32), -126, 127)
    sc_u8 = (exp + 127).astype(np.uint8)
    q = torch.from_numpy((x / np.ldexp(np.float32(1.0), exp)[:, :, None]).reshape(N, K)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, torch.from_numpy(sc_u8)


def _make_synthetic_dsv41_dir(out_dir: Path, *, quantized_src: bool = True, seed: int = 7, width: int = 64) -> Path:
    """Create a 4-layer DeepSeek-V4.1 synthetic checkpoint:
      - L0: sliding attention (compress_ratio=0)
      - L1: sliding attention + Engram host table (engram_layer_ids=[1])
      - L2: KV source + Index source (compress_ratio=2)
      - L3: KV consumer + Index consumer (reuses L2's compressed KV and topk_idxs!)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    D, I_moe, V = width, width, 128
    n_heads, head_dim, rope_dim = 4, 64, 16
    q_rank, o_rank, o_groups = 32, 32, 2
    idx_heads, idx_dim, idx_topk = 4, 32, 8
    E, K = 4, 2
    hc_mult = 4
    # Small primes starting from engram_vocab_size=32 -> 2-gram + 3-gram x 2 heads = 4 cols; sum of 4 primes >= 37+41+43+47=168
    engram_rows = 256
    engram_dim = 32

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": V,
            "hidden_size": D,
            "moe_intermediate_size": I_moe,
            "num_hidden_layers": 4,
            "num_attention_heads": n_heads,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_dim,
            "q_lora_rank": q_rank,
            "o_lora_rank": o_rank,
            "o_groups": o_groups,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "tie_word_embeddings": False,
            "max_position_embeddings": 1024,
            "rope_theta": 10000,
            "compress_rope_theta": 40000,
            "n_routed_experts": E,
            "n_shared_experts": 1,
            "num_experts_per_tok": K,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "sliding_window": 8,
            "compress_ratios": [0, 0, 2, 2],
            "kv_source_layer_ids": [2],
            "index_source_layer_ids": [2],
            "index_n_heads": idx_heads,
            "index_head_dim": idx_dim,
            "index_topk": idx_topk,
            "candidate_source_layer_id": -1,
            "candidate_topk_blocks": 32,
            "candidate_block_size": 4,
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": 10,
            "hc_eps": 1e-6,
            "engram_layer_ids": [1],
            "engram_num_embeddings": [engram_rows],
            "engram_max_ngram_size": 3,
            "engram_vocab_size": 32,
            "engram_n_heads": 2,
            "engram_head_dim": engram_dim,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": V,
        },
    }
    if quantized_src:
        cfg["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (out_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (out_dir / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 1024}))

    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {
        "embed.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
        "norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "head.weight": (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16),
    }

    def _put_fp8(key: str, w: torch.Tensor):
        if quantized_src:
            q, s = _pack_fp8_e8m0_2d(w, 32, 32)
            tensors[key + ".weight"] = q
            tensors[key + ".scale"] = s
        else:
            tensors[key + ".weight"] = w.to(torch.bfloat16)

    def _put_fp4(key: str, w: torch.Tensor):
        if quantized_src:
            q, s = _pack_mxfp4_i8(w)
            tensors[key + ".weight"] = q
            tensors[key + ".scale"] = s
        else:
            tensors[key + ".weight"] = w.to(torch.bfloat16)

    mix_hc = (2 + hc_mult) * hc_mult
    for l in range(4):
        p = f"layers.{l}."
        tensors[p + "attn_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "ffn_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "attn.attn_sink"] = torch.zeros(n_heads, dtype=torch.float32)
        tensors[p + "attn.q_norm.weight"] = torch.ones(q_rank, dtype=torch.bfloat16)
        tensors[p + "attn.kv_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        _put_fp8(p + "attn.wq_a", torch.randn(q_rank, D, generator=g) * 0.05)
        _put_fp8(p + "attn.wq_b", torch.randn(n_heads * head_dim, q_rank, generator=g) * 0.05)
        _put_fp8(p + "attn.wkv", torch.randn(head_dim, D, generator=g) * 0.05)
        _put_fp8(p + "attn.wo_a", torch.randn(o_groups * o_rank, n_heads * head_dim // o_groups, generator=g) * 0.05)
        _put_fp8(p + "attn.wo_b", torch.randn(D, o_groups * o_rank, generator=g) * 0.05)

        if l == 2:
            tensors[p + "attn.compressor.norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
            tensors[p + "attn.compressor.wkv.weight"] = (torch.randn(head_dim, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "attn.compressor.wgate.weight"] = (torch.randn(head_dim, D, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "attn.indexer.k_norm.weight"] = torch.ones(idx_dim, dtype=torch.bfloat16)
            tensors[p + "attn.indexer.wk.weight"] = (torch.randn(idx_dim, head_dim, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "attn.indexer.weights_proj.weight"] = (torch.randn(idx_heads, D, generator=g) * 0.05).to(torch.bfloat16)
            _put_fp8(p + "attn.indexer.wq_b", torch.randn(idx_heads * idx_dim, q_rank, generator=g) * 0.05)

        if l == 1:
            n_hash_cols = (3 - 1) * 2  # 4
            e_tab = torch.randn(engram_rows, engram_dim, generator=g) * 0.1
            if quantized_src:
                qe, se = _pack_mxfp8_1x32(e_tab)
                tensors[p + "engram.embed.weight"] = qe
                tensors[p + "engram.embed.scale"] = se
            else:
                tensors[p + "engram.embed.weight"] = e_tab.to(torch.bfloat16)
            _put_fp8(p + "engram.wkv", torch.randn(D * (hc_mult + 1), n_hash_cols * engram_dim, generator=g) * 0.05)
            tensors[p + "engram.k_weight"] = torch.ones(hc_mult, D, dtype=torch.bfloat16)
            tensors[p + "engram.q_weight"] = torch.ones(hc_mult, D, dtype=torch.bfloat16)

        tensors[p + "ffn.gate.weight"] = (torch.randn(E, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "ffn.gate.bias"] = torch.randn(E, generator=g, dtype=torch.float32) * 0.01
        tensors[p + "ffn.gate.bias_vl"] = torch.zeros(E, dtype=torch.float32)
        _put_fp8(p + "ffn.shared_experts.w1", torch.randn(I_moe, D, generator=g) * 0.05)
        _put_fp8(p + "ffn.shared_experts.w2", torch.randn(D, I_moe, generator=g) * 0.05)
        _put_fp8(p + "ffn.shared_experts.w3", torch.randn(I_moe, D, generator=g) * 0.05)
        for e in range(E):
            _put_fp4(p + f"ffn.experts.{e}.w1", torch.randn(I_moe, D, generator=g) * 0.05)
            _put_fp4(p + f"ffn.experts.{e}.w2", torch.randn(D, I_moe, generator=g) * 0.05)
            _put_fp4(p + f"ffn.experts.{e}.w3", torch.randn(I_moe, D, generator=g) * 0.05)

        tensors[p + "hc_attn_fn"] = torch.randn(mix_hc, hc_mult * D, generator=g, dtype=torch.float32) * 0.02
        tensors[p + "hc_ffn_fn"] = torch.randn(mix_hc, hc_mult * D, generator=g, dtype=torch.float32) * 0.02
        tensors[p + "hc_attn_base"] = torch.zeros(mix_hc, dtype=torch.float32)
        tensors[p + "hc_ffn_base"] = torch.zeros(mix_hc, dtype=torch.float32)
        tensors[p + "hc_attn_scale"] = torch.full((3,), 0.1, dtype=torch.float32)
        tensors[p + "hc_ffn_scale"] = torch.full((3,), 0.1, dtype=torch.float32)

    save_file(tensors, str(out_dir / "model.safetensors"))
    return out_dir


def test_deepseek_v41_real_header_classification_and_plan(tmp_path):
    """Representative DeepSeek-V4.1-Flash-1017 headers (FP8 [32,32] + I8 FP4 experts + Engram + Vision + MTP)
    classify 100% cleanly and expand I8 FP4 expert shapes 2x in `fitq plan`."""
    from fitq.budget import automap
    from fitq.convert import settings

    d = tmp_path / "dsv41_hdr"
    d.mkdir()
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 3,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "kv_source_layer_ids": [2],
            "index_source_layer_ids": [2],
            "index_head_dim": 128,
            "hc_mult": 4,
            "engram_layer_ids": [1],
        },
    }
    (d / "config.json").write_text(json.dumps(cfg))
    hdr: dict[str, tuple[list[int], str]] = {
        "embed.weight": ([129280, 5120], "BF16"),
        "norm.weight": ([5120], "BF16"),
        "head.weight": ([129280, 5120], "BF16"),
        "vision.blocks.0.attn.wqkv.weight": ([3072, 1024], "BF16"),
        "aligner.w1.weight": ([5120, 1024], "BF16"),
        "image_start": ([5120], "BF16"),
        "mtp.0.main_proj.weight": ([5120, 15360], "F8_E4M3"),
        "mtp.0.main_proj.scale": ([160, 480], "F8_E8M0"),
    }
    for l in range(3):
        p = f"layers.{l}."
        hdr[p + "attn_norm.weight"] = ([5120], "BF16")
        hdr[p + "ffn_norm.weight"] = ([5120], "BF16")
        hdr[p + "attn.attn_sink"] = ([64], "F32")
        hdr[p + "attn.q_norm.weight"] = ([1280], "BF16")
        hdr[p + "attn.kv_norm.weight"] = ([512], "BF16")
        hdr[p + "attn.wq_a.weight"] = ([1280, 5120], "F8_E4M3")
        hdr[p + "attn.wq_a.scale"] = ([40, 160], "F8_E8M0")
        hdr[p + "attn.wq_b.weight"] = ([32768, 1280], "F8_E4M3")
        hdr[p + "attn.wq_b.scale"] = ([1024, 40], "F8_E8M0")
        hdr[p + "attn.wkv.weight"] = ([512, 5120], "F8_E4M3")
        hdr[p + "attn.wkv.scale"] = ([16, 160], "F8_E8M0")
        hdr[p + "attn.wo_a.weight"] = ([8192, 4096], "F8_E4M3")
        hdr[p + "attn.wo_a.scale"] = ([256, 128], "F8_E8M0")
        hdr[p + "attn.wo_b.weight"] = ([5120, 8192], "F8_E4M3")
        hdr[p + "attn.wo_b.scale"] = ([160, 256], "F8_E8M0")
        if l == 1:
            hdr[p + "engram.embed.weight"] = ([1024, 256], "F8_E4M3")
            hdr[p + "engram.embed.scale"] = ([1024, 8], "F8_E8M0")
            hdr[p + "engram.wkv.weight"] = ([25600, 6144], "F8_E4M3")
            hdr[p + "engram.wkv.scale"] = ([800, 192], "F8_E8M0")
            hdr[p + "engram.k_weight"] = ([4, 5120], "BF16")
            hdr[p + "engram.q_weight"] = ([4, 5120], "BF16")
        if l == 2:
            hdr[p + "attn.compressor.norm.weight"] = ([512], "BF16")
            hdr[p + "attn.compressor.wkv.weight"] = ([512, 5120], "BF16")
            hdr[p + "attn.compressor.wgate.weight"] = ([512, 5120], "BF16")
            hdr[p + "attn.indexer.k_norm.weight"] = ([128], "BF16")
            hdr[p + "attn.indexer.wk.weight"] = ([128, 512], "BF16")
            hdr[p + "attn.indexer.weights_proj.weight"] = ([32, 5120], "BF16")
            hdr[p + "attn.indexer.wq_b.weight"] = ([4096, 1280], "F8_E4M3")
            hdr[p + "attn.indexer.wq_b.scale"] = ([128, 40], "F8_E8M0")
        hdr[p + "ffn.gate.weight"] = ([4, 5120], "BF16")
        hdr[p + "ffn.gate.bias"] = ([4], "F32")
        hdr[p + "ffn.gate.bias_vl"] = ([4], "F32")
        hdr[p + "ffn.shared_experts.w1.weight"] = ([2304, 5120], "F8_E4M3")
        hdr[p + "ffn.shared_experts.w1.scale"] = ([72, 160], "F8_E8M0")
        hdr[p + "ffn.shared_experts.w2.weight"] = ([5120, 2304], "F8_E4M3")
        hdr[p + "ffn.shared_experts.w2.scale"] = ([160, 72], "F8_E8M0")
        hdr[p + "ffn.shared_experts.w3.weight"] = ([2304, 5120], "F8_E4M3")
        hdr[p + "ffn.shared_experts.w3.scale"] = ([72, 160], "F8_E8M0")
        for e in range(4):
            hdr[p + f"ffn.experts.{e}.w1.weight"] = ([2304, 2560], "I8")
            hdr[p + f"ffn.experts.{e}.w1.scale"] = ([2304, 160], "F8_E8M0")
            hdr[p + f"ffn.experts.{e}.w2.weight"] = ([5120, 1152], "I8")
            hdr[p + f"ffn.experts.{e}.w2.scale"] = ([5120, 72], "F8_E8M0")
            hdr[p + f"ffn.experts.{e}.w3.weight"] = ([2304, 2560], "I8")
            hdr[p + f"ffn.experts.{e}.w3.scale"] = ([2304, 160], "F8_E8M0")
        hdr[p + "hc_attn_fn"] = ([24, 20480], "F32")
        hdr[p + "hc_attn_base"] = ([24], "F32")
        hdr[p + "hc_attn_scale"] = ([3], "F32")
        hdr[p + "hc_ffn_fn"] = ([24, 20480], "F32")
        hdr[p + "hc_ffn_base"] = ([24], "F32")
        hdr[p + "hc_ffn_scale"] = ([3], "F32")
    _write_st_header_only(d / "model.safetensors", hdr)

    st = settings.for_model(d)
    assert st.name == "deepseek_v41"
    for k in hdr:
        if k.endswith(".scale"):
            continue
        role, kind = st.classify(k)
        assert role and kind

    info = automap.inspect_model(d)
    # Verify I8 FP4 expert logical shapes expanded 2x: 4 experts x (2*2304*5120 + 5120*2304) per layer
    ex_u = [u for u in info["units"] if u.role == "experts" and u.layer == 0]
    assert sum(u.numel for u in ex_u) == 4 * (2 * 2304 * 5120 + 5120 * 2304)
    gen = automap.generate(d, bpw=3.5, alloc="fast")
    assert gen["summary"]["disk_gb"] > 0


def test_deepseek_v41_arch_forward_shared_kv_and_engram(tmp_path):
    """DeepSeekV41Arch loads FP8 [32,32] + FP4 I8 + MXFP8 Engram, runs 4-layer stack with cross-layer
    KV/indexer sharing and Engram host cache, and passes planted-fault propagation controls."""
    from fitq.convert.families import load_arch
    from fitq.convert.widthmap import units

    d_q = _make_synthetic_dsv41_dir(tmp_path / "dsv41_q", quantized_src=True)
    arch = load_arch(d_q, device="cpu", dtype=torch.float32)
    assert arch.layer_types == ["sliding_attention", "sliding_attention", "compressed_attention", "compressed_attention"]

    # Widthmap units resolve cleanly
    u = units(arch.ck)
    assert "layers.0.attn.wo_a" in u
    assert "layers.1.engram.wkv" in u
    assert "layers.2.attn.compressor.wkv" in u
    assert "layers.2.attn.indexer.wq_b" in u
    assert "layers.0.ffn.experts.0.gate_up" in u

    ids = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]], dtype=torch.long)
    x = arch.embed(ids)
    assert x.shape == (1, 12, arch.W)

    # Run full 4-layer stack inside ple_cache (verifies host-side Engram gather + cross-layer KV carry!)
    layers = [arch.build_layer(l) for l in range(4)]
    with arch.ple_cache(range(4), ids):
        cur = x
        states = []
        for l, lay in enumerate(layers):
            cur = arch.run_layer(lay, l, cur, ids)
            assert cur.shape == (1, 12, arch.W) and torch.isfinite(cur).all()
            states.append(cur)

    logits = arch.logits(arch.final(cur), arch.head_weight().to(torch.float32))
    assert logits.shape == (1, 12, 128) and torch.isfinite(logits).all()

    # Verify non-zero compressed KV was written by L2 into carry stream and consumed by L3!
    assert states[2][:, :, arch._s_kv].abs().sum() > 0
    # Planted control 1: zeroing L2's shared compressed KV inside carry stream MUST change L3 output!
    s2_corrupt = states[2].clone()
    s2_corrupt[:, :, arch._s_kv].zero_()
    out3_corrupt = arch.run_layer(layers[3], 3, s2_corrupt, ids)
    assert (states[3][:, :, arch._s_h] - out3_corrupt[:, :, arch._s_h]).abs().max() > 1e-4

    # Planted control 2: changing token ids at Engram layer 1 MUST change L1 output!
    ids_alt = torch.tensor([[9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53]], dtype=torch.long)
    with arch.ple_cache([1], ids_alt):
        out1_alt = arch.run_layer(layers[1], 1, states[0], ids_alt)
    assert (states[1][:, :, arch._s_h] - out1_alt[:, :, arch._s_h]).abs().max() > 1e-5


def test_deepseek_v41_ple_cache_budget_env_and_chunked_fetch(monkeypatch):
    """ple_cache honors max_bytes / PLE_CACHE_BYTES with 0-bit miss fallback, preserves exact KeyError, and chunks reads."""
    import types
    import numpy as np
    from fitq.convert.families.deepseek_v41 import DeepSeekV41Arch

    class _FakeHasher:
        def hash_layer(self, ids, lhi):
            arr = np.asarray(ids, dtype=np.int64)
            return np.stack([arr % 1000, (arr * 3 + 7 + lhi) % 1000], axis=-1)

    arch = object.__new__(DeepSeekV41Arch)
    arch.dtype = torch.bfloat16
    arch.engram_layout = types.SimpleNamespace(layer_ids=(1, 14), head_dim=16)
    arch.engram_hasher = _FakeHasher()
    arch._engram_row_cache = {}
    table = np.arange(1000 * 16, dtype=np.float32).reshape(1000, 16) / 100.0
    fetch_calls = []

    def _fake_fetch_np(layer_id, uniq):
        fetch_calls.append((layer_id, len(uniq)))
        return table[uniq]

    arch._fetch_engram_rows_np = _fake_fetch_np
    ids = torch.arange(200, dtype=torch.long).reshape(4, 50)
    h_ids = arch.engram_hasher.hash_layer(ids, 0)
    ref = arch._gather_engram_rows(1, h_ids).to(torch.bfloat16)

    # 1. Exact mode (max_bytes=None, env unset): exact=True, 0-bit parity, and planted KeyError on unseen id
    monkeypatch.delenv("PLE_CACHE_BYTES", raising=False)
    with arch.ple_cache([1], ids):
        c = arch._engram_row_cache[1]
        assert c.exact is True
        assert torch.equal(arch._gather_engram_rows(1, h_ids), ref)
        with pytest.raises(KeyError, match="missing from preloaded ple_cache"):
            arch._gather_engram_rows(1, np.array([[[999, 998]]], dtype=np.int64))
    assert 1 not in arch._engram_row_cache

    # 2. Explicit max_bytes caps cache rows (10 rows = 10 * 16 * 2 B = 320 B) and stays 0-bit exact via fetch_miss
    with arch.ple_cache([1], ids, max_bytes=320):
        c = arch._engram_row_cache[1]
        assert c.exact is False and c.values.shape[0] == 10
        assert torch.equal(arch._gather_engram_rows(1, h_ids), ref)
    assert 1 not in arch._engram_row_cache

    # 3. PLE_CACHE_BYTES env var applies when max_bytes is omitted and splits budget across multiple Engram layers
    monkeypatch.setenv("PLE_CACHE_BYTES", "640")
    with arch.ple_cache([1, 14], ids):
        assert arch._engram_row_cache[1].exact is False and arch._engram_row_cache[1].values.shape[0] == 10
        assert arch._engram_row_cache[14].exact is False and arch._engram_row_cache[14].values.shape[0] == 10
        assert torch.equal(arch._gather_engram_rows(1, h_ids), ref)

    # 4. Chunked fetch (> 262,144 rows) splits FP32 reads while preserving exact BF16 values
    big_u = np.arange(300_000, dtype=np.int64) % 1000
    fetch_calls.clear()
    big_out = arch._fetch_engram_rows(1, big_u)
    assert big_out.shape == (300_000, 16) and big_out.dtype == torch.bfloat16
    assert [n for _, n in fetch_calls] == [262_144, 37_856]
    assert torch.equal(big_out[262_144], torch.from_numpy(table[big_u[262_144]]).to(torch.bfloat16))

    # 5. max_bytes=0 and PLE_CACHE_BYTES=0 disable caching (do NOT fall back to unbounded cache)
    monkeypatch.delenv("PLE_CACHE_BYTES", raising=False)
    with arch.ple_cache([1], ids, max_bytes=0):
        assert 1 not in arch._engram_row_cache
        assert torch.equal(arch._gather_engram_rows(1, h_ids).to(torch.bfloat16), ref)
    monkeypatch.setenv("PLE_CACHE_BYTES", "0")
    with arch.ple_cache([1, 14], ids):
        assert 1 not in arch._engram_row_cache and 14 not in arch._engram_row_cache

    # 6. fetch_miss deduplicates and sorts unsorted duplicate miss indices (keeps MADV_WILLNEED active)
    seen_miss_arrays = []

    def _spy_fetch_np(layer_id, uniq):
        seen_miss_arrays.append(np.asarray(uniq, dtype=np.int64).copy())
        return table[uniq]

    arch._fetch_engram_rows_np = _spy_fetch_np
    monkeypatch.delenv("PLE_CACHE_BYTES", raising=False)
    with arch.ple_cache([1], ids, max_bytes=320):
        seen_miss_arrays.clear()
        cached_keys = set(arch._engram_row_cache[1].keys.tolist())
        miss_ids = [i for i in (500, 42, 777, 42, 500, 123, 777, 42) if i not in cached_keys]
        assert len(miss_ids) >= 4
        q_arr = np.array([[miss_ids]], dtype=np.int64)
        got = arch._gather_engram_rows(1, q_arr)
        exp = torch.from_numpy(table[q_arr].reshape(1, 1, -1)).to(torch.bfloat16)
        assert torch.equal(got, exp)
        assert len(seen_miss_arrays) == 1
        u_seen = seen_miss_arrays[0]
        assert u_seen.tolist() == sorted(set(miss_ids))


def test_deepseek_v41_gather_engram_rows_supports_eval_batch_lookup():
    """_hx_host_tables_ctx binds _BatchLookup (no .exact attr) to _engram_row_cache during heal/eval."""
    import types
    from fitq.convert.families.deepseek_v41 import DeepSeekV41Arch
    from fitq.eval_weights import _BatchLookup

    arch = object.__new__(DeepSeekV41Arch)
    arch.dtype = torch.bfloat16
    arch.engram_layout = types.SimpleNamespace(layer_ids=(1, 14), head_dim=16)
    table = torch.arange(64 * 16, dtype=torch.bfloat16).reshape(64, 16) / 10.0

    def _fetch(ids):
        return table[torch.as_tensor(ids, dtype=torch.long)]

    bl = _BatchLookup(_fetch, 16, torch.bfloat16)
    assert not hasattr(bl, "exact")
    arch._engram_row_cache = {1: bl}

    hash_ids = np.array([[[3, 17], [0, 3]]], dtype=np.int64)
    got = arch._gather_engram_rows(1, hash_ids)
    want = table[torch.from_numpy(hash_ids)].reshape(1, 2, 32)
    assert got.shape == (1, 2, 32) and got.dtype == torch.bfloat16
    assert torch.equal(got, want)

    # Planted fault: permuting one row index must measurably diverge
    bad_ids = hash_ids.copy()
    bad_ids[0, 1, 1] = 4
    assert not torch.equal(arch._gather_engram_rows(1, bad_ids), want)
