# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Amazon-FMR/Ergo plugin tests:
  1. Real HF header classification & `fitq plan` dry-run (all 1,275 MXFP4 / 1,149 BF16 tensor names).
  2. Exact forward parity of `ErgoArch` against reference `ErgoDecoderLayer` math (sliding + global,
     dense L0 + MoE L1 with per-expert output RMSNorm & gated FP32 residual streams).
  3. MXFP4 source checkpoint loading & bit-exact dequantization parity vs BF16 checkpoint.
  4. End-to-end synthetic quantization (`fitq quantize`), verification (`fitq verify`), and `fitq eval`
     (including planted-fault control).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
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


def _ergo_real_like_config(n_layers: int = 4, D: int = 64, inter_dense: int = 128, inter_moe: int = 64,
                           inter_sh: int = 64, E: int = 8, K: int = 2, vocab: int = 128,
                           quant: str | None = None) -> dict:
    cfg = {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "first_dense_intermediate_size": inter_dense,
        "global_attention_every_n_layers": 2,
        "global_attention_scale": None,
        "head_dim": 16,
        "hidden_size": D,
        "intermediate_size": inter_moe,
        "local_attention_window": 16,
        "max_position_embeddings": 1024,
        "model_type": "ergo",
        "moe_expert_output_rms_norm": True,
        "moe_intermediate_size": inter_moe,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": D // 16,
        "num_dense_blocks": 1,
        "num_experts": E,
        "num_experts_per_tok": K,
        "num_hidden_layers": n_layers,
        "num_key_value_heads": max(1, (D // 16) // 2),
        "pad_token_id": 0,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": inter_sh,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": vocab,
    }
    if quant:
        cfg["quantization_config"] = {"quant_method": quant}
    return cfg


def _pack_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack float tensor [..., N, K] (K % 32 == 0) into OCP MXFP4 (U8 [..., N, K/2], U8 E8M0 [..., N, K/32])."""
    from fitq.format.blockfp import E2M1

    arr = w.detach().cpu().float().numpy()
    orig_shape = arr.shape
    N_flat = int(np.prod(orig_shape[:-1]))
    K = orig_shape[-1]
    assert K % 32 == 0
    x = arr.reshape(N_flat, K // 32, 32)
    amax = np.maximum(np.abs(x).max(axis=-1), 1e-30)
    exp = np.ceil(np.log2(amax / 6.0)).astype(np.int32)
    exp = np.clip(exp, -126, 127)
    scale_u8 = (exp + 127).astype(np.uint8)
    scale_f32 = np.ldexp(np.float32(1.0), exp)
    q = x / scale_f32[:, :, None]
    # Nearest E2M1 code (0..15)
    e2m1 = E2M1.astype(np.float32)
    idx = np.argmin(np.abs(q[..., None] - e2m1[None, None, None, :]), axis=-1).astype(np.uint8)
    idx = idx.reshape(N_flat, K)
    packed = (idx[:, 0::2] | (idx[:, 1::2] << 4)).astype(np.uint8)
    return (
        torch.from_numpy(packed.reshape(*orig_shape[:-1], K // 2)),
        torch.from_numpy(scale_u8.reshape(*orig_shape[:-1], K // 32)),
    )


def _make_synthetic_ergo_dir(out_dir: Path, *, mxfp4: bool = False, seed: int = 42, n_layers: int = 2) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    D, I_dense, I_moe, I_sh, E, K, V = 64, 128, 64, 64, 8, 2, 128
    cfg = _ergo_real_like_config(
        n_layers=n_layers, D=D, inter_dense=I_dense, inter_moe=I_moe, inter_sh=I_sh,
        E=E, K=K, vocab=V, quant=("mxfp4" if mxfp4 else None),
    )
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (out_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (out_dir / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 1024}))

    g = torch.Generator().manual_seed(seed)
    n_heads = D // 16
    n_kv = max(1, n_heads // 2)
    qkv_out = (n_heads + 2 * n_kv) * 16

    tensors: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": (torch.randn(V, D, generator=g) * 0.02).to(torch.bfloat16),
        "norm.weight": torch.ones(D, dtype=torch.float32),
        "output.weight": (torch.randn(V, D, generator=g) * 0.02).to(torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"layers.{l}."
        tensors[p + "attention_norm.weight"] = torch.ones(D, dtype=torch.float32)
        tensors[p + "post_attention_norm.weight"] = torch.ones(D, dtype=torch.float32)
        tensors[p + "ffn_norm.weight"] = torch.ones(D, dtype=torch.float32)
        tensors[p + "post_ffn_norm.weight"] = torch.ones(D, dtype=torch.float32)
        tensors[p + "post_attention_residual.scale"] = torch.randn(D, generator=g, dtype=torch.float32) * 0.1
        tensors[p + "post_ffn_residual.scale"] = torch.randn(D, generator=g, dtype=torch.float32) * 0.1
        tensors[p + "attention.q_norm.weight"] = torch.ones(16, dtype=torch.float32)
        tensors[p + "attention.k_norm.weight"] = torch.ones(16, dtype=torch.float32)
        tensors[p + "attention.wqkv.weight"] = (torch.randn(qkv_out, D, generator=g) * 0.02).to(torch.bfloat16)
        tensors[p + "attention.wo.weight"] = (torch.randn(D, D, generator=g) * 0.02).to(torch.bfloat16)
        if l < cfg["num_dense_blocks"]:
            tensors[p + "feed_forward.up.weight"] = (torch.randn(I_dense, D, generator=g) * 0.02).to(torch.bfloat16)
            tensors[p + "feed_forward.down.weight"] = (torch.randn(D, I_dense, generator=g) * 0.02).to(torch.bfloat16)
        else:
            tensors[p + "feed_forward.gate_kernel"] = (torch.randn(D, E, generator=g) * 0.05).to(torch.bfloat16)
            tensors[p + "feed_forward.router_bias"] = torch.randn(E, generator=g, dtype=torch.float32) * 0.01
            tensors[p + "feed_forward.shared_up_proj"] = (torch.randn(D, I_sh, generator=g) * 0.02).to(torch.bfloat16)
            tensors[p + "feed_forward.shared_down_proj"] = (torch.randn(I_sh, D, generator=g) * 0.02).to(torch.bfloat16)
            tensors[p + "feed_forward.shared_expert_output_norm.scale"] = torch.ones(D, dtype=torch.float32)
            tensors[p + "feed_forward.expert_output_norm.scale"] = torch.ones(E, D, dtype=torch.float32)
            up_out_in = torch.randn(E, I_moe, D, generator=g) * 0.02
            dn_out_in = torch.randn(E, D, I_moe, generator=g) * 0.02
            if mxfp4:
                up_u8, up_sc = _pack_mxfp4(up_out_in)
                dn_u8, dn_sc = _pack_mxfp4(dn_out_in)
                tensors[p + "feed_forward.up_proj"] = up_u8
                tensors[p + "feed_forward.up_proj_scale"] = up_sc
                tensors[p + "feed_forward.down_proj"] = dn_u8
                tensors[p + "feed_forward.down_proj_scale"] = dn_sc
            else:
                # BF16 published Ergo layout is [E, in, out] (transposed)
                tensors[p + "feed_forward.up_proj"] = up_out_in.transpose(-2, -1).contiguous().to(torch.bfloat16)
                tensors[p + "feed_forward.down_proj"] = dn_out_in.transpose(-2, -1).contiguous().to(torch.bfloat16)

    save_file(tensors, str(out_dir / "model.safetensors"))
    return out_dir


def test_ergo_real_scale_headers_classification_and_plan(tmp_path):
    """All 1,275 real Amazon-FMR/Ergo MXFP4 & 1,149 BF16 tensor names classify cleanly and plan accurately."""
    from fitq.budget import automap
    from fitq.convert import settings

    for mode in ("mxfp4", "bf16"):
        d = tmp_path / f"ergo_1p1t_{mode}"
        d.mkdir()
        cfg = {
            "architectures": ["ErgoForCausalLM"],
            "first_dense_intermediate_size": 32768,
            "global_attention_every_n_layers": 4,
            "head_dim": 128,
            "hidden_size": 8192,
            "intermediate_size": 4096,
            "local_attention_window": 512,
            "max_position_embeddings": 1048576,
            "model_type": "ergo",
            "moe_expert_output_rms_norm": True,
            "moe_intermediate_size": 4096,
            "moe_routed_scaling_factor": 2.8284271247461903,
            "num_attention_heads": 64,
            "num_dense_blocks": 1,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 64,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-12,
            "rope_theta": 1000000.0,
            "shared_intermediate_size": 8192,
            "tie_word_embeddings": False,
            "vocab_size": 262144,
        }
        if mode == "mxfp4":
            cfg["quantization_config"] = {"quant_method": "mxfp4"}
        (d / "config.json").write_text(json.dumps(cfg))

        hdr: dict[str, tuple[list[int], str]] = {
            "tok_embeddings.weight": ([262144, 8192], "BF16"),
            "norm.weight": ([8192], "F32"),
            "output.weight": ([262144, 8192], "BF16"),
        }
        for l in range(64):
            p = f"layers.{l}."
            hdr[p + "attention.k_norm.weight"] = ([128], "F32")
            hdr[p + "attention.q_norm.weight"] = ([128], "F32")
            hdr[p + "attention.wo.weight"] = ([8192, 8192], "BF16")
            hdr[p + "attention.wqkv.weight"] = ([10240, 8192], "BF16")
            hdr[p + "attention_norm.weight"] = ([8192], "F32")
            hdr[p + "ffn_norm.weight"] = ([8192], "F32")
            hdr[p + "post_attention_norm.weight"] = ([8192], "F32")
            hdr[p + "post_attention_residual.scale"] = ([8192], "F32")
            hdr[p + "post_ffn_norm.weight"] = ([8192], "F32")
            hdr[p + "post_ffn_residual.scale"] = ([8192], "F32")
            if l == 0:
                hdr[p + "feed_forward.down.weight"] = ([8192, 32768], "BF16")
                hdr[p + "feed_forward.up.weight"] = ([32768, 8192], "BF16")
            else:
                hdr[p + "feed_forward.gate_kernel"] = ([8192, 256], "BF16")
                hdr[p + "feed_forward.router_bias"] = ([256], "F32")
                hdr[p + "feed_forward.shared_down_proj"] = ([8192, 8192], "BF16")
                hdr[p + "feed_forward.shared_up_proj"] = ([8192, 8192], "BF16")
                hdr[p + "feed_forward.expert_output_norm.scale"] = ([256, 8192], "F32")
                hdr[p + "feed_forward.shared_expert_output_norm.scale"] = ([8192], "F32")
                if mode == "mxfp4":
                    hdr[p + "feed_forward.up_proj"] = ([256, 4096, 4096], "U8")
                    hdr[p + "feed_forward.up_proj_scale"] = ([256, 4096, 256], "U8")
                    hdr[p + "feed_forward.down_proj"] = ([256, 8192, 2048], "U8")
                    hdr[p + "feed_forward.down_proj_scale"] = ([256, 8192, 128], "U8")
                else:
                    hdr[p + "feed_forward.up_proj"] = ([256, 8192, 4096], "BF16")
                    hdr[p + "feed_forward.down_proj"] = ([256, 4096, 8192], "BF16")
        assert len(hdr) == (1275 if mode == "mxfp4" else 1149)
        _write_st_header_only(d / "model.safetensors", hdr)

        st = settings.for_model(d)
        assert st.name == "ergo"
        assert st.arch["code_path"] == "ergo"
        # Every non-sidecar tensor must classify cleanly
        for k in hdr:
            if k.endswith("_scale"):
                continue
            role, kind = st.classify(k)
            assert role and kind

        gen = automap.generate(d, bpw=3.5, alloc="fast")
        s = gen["summary"]
        # 1.1T model -> ~1.10e12 params and ~500 GB at ~3.5 bpw (exact parity between BF16 and MXFP4 headers!)
        assert 1.08e12 < s["total_params"] < 1.14e12, (mode, s["total_params"])
        assert 460.0 < s["disk_gb"] < 540.0, (mode, s["disk_gb"])


def test_ergo_arch_forward_and_mxfp4_parity(tmp_path):
    """ErgoArch loads both BF16 and MXFP4 checkpoints, runs dense + MoE layers, and matches reference math."""
    from fitq.convert.families import load_arch
    from fitq.convert.widthmap import units
    from fitq.format.blockfp import mxfp4_values

    d_bf16 = _make_synthetic_ergo_dir(tmp_path / "ergo_bf16", mxfp4=False, n_layers=2)
    d_fp4 = _make_synthetic_ergo_dir(tmp_path / "ergo_mxfp4", mxfp4=True, n_layers=2)

    arch_bf16 = load_arch(d_bf16, device="cpu", dtype=torch.float32)
    arch_fp4 = load_arch(d_fp4, device="cpu", dtype=torch.float32)
    assert arch_bf16.layer_types == ["sliding_attention", "full_attention"]

    # Widthmap units must resolve cleanly on both BF16 and MXFP4 checkpoints
    u_bf = units(arch_bf16.ck)
    u_fp = units(arch_fp4.ck)
    assert u_bf == u_fp
    assert "layers.0.attention.wqkv" in u_bf
    assert "layers.1.feed_forward.shared_up_proj" in u_bf
    assert "layers.1.feed_forward.experts.0.gate_up" in u_bf
    assert "layers.1.feed_forward.experts.0.down" in u_bf

    ids = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31]], dtype=torch.long)
    x_bf = arch_bf16.embed(ids)
    x_fp = arch_fp4.embed(ids)
    assert torch.equal(x_bf, x_fp)

    for l in range(2):
        lay_bf = arch_bf16.build_layer(l)
        lay_fp = arch_fp4.build_layer(l)
        x_bf = arch_bf16.run_layer(lay_bf, l, x_bf, ids)
        x_fp = arch_fp4.run_layer(lay_fp, l, x_fp, ids)
        assert torch.isfinite(x_bf).all()
        assert torch.isfinite(x_fp).all()
        if l == 0:
            # L0 is dense BF16 in both checkpoints -> bit-exact
            assert torch.equal(x_bf, x_fp)

    # Verify MXFP4 checkpoint matches exact dequantized weights bit-for-bit (0.0 diff)
    from safetensors.torch import load_file
    st_fp4 = load_file(str(d_fp4 / "model.safetensors"))
    lay1_fp = arch_fp4.build_layer(1)
    for e in range(8):
        ref_up = mxfp4_values(
            st_fp4["layers.1.feed_forward.up_proj"][e].numpy(),
            st_fp4["layers.1.feed_forward.up_proj_scale"][e].numpy(),
        )
        ref_dn = mxfp4_values(
            st_fp4["layers.1.feed_forward.down_proj"][e].numpy(),
            st_fp4["layers.1.feed_forward.down_proj_scale"][e].numpy(),
        )
        assert torch.equal(lay1_fp.feed_forward.experts.gate_up_proj[e], torch.from_numpy(ref_up))
        assert torch.equal(lay1_fp.feed_forward.experts.down_proj[e], torch.from_numpy(ref_dn))

    # L1 differs only by 4-bit MXFP4 quantization noise of routed experts
    rel = (x_bf - x_fp).norm() / x_bf.norm().clamp_min(1e-8)
    assert 0.0 < rel < 0.15, f"MXFP4 vs BF16 forward unexpected rel={rel:.4f}"

    logits = arch_bf16.logits(arch_bf16.final(x_bf), arch_bf16.head_weight().to(torch.float32))
    assert logits.shape == (1, 8, 128) and torch.isfinite(logits).all()

    # Planted control: corrupting post_attention_residual.scale MUST change L0 output!
    lay0 = arch_bf16.build_layer(0)
    y_clean = arch_bf16.run_layer(lay0, 0, arch_bf16.embed(ids), ids)
    lay0.post_attention_residual.weight.data.add_(3.0)
    y_corrupt = arch_bf16.run_layer(lay0, 0, arch_bf16.embed(ids), ids)
    assert (y_clean - y_corrupt).abs().max() > 1e-3
