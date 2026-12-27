# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive tests for FITQ 2.0 low-RAM healing: stream_packed, zero-expert-read init,
host-RAM/unified-memory planner, TeacherCache sidecar & zero ple_emb, and planted RED controls."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.shared_experts import SharedExpertStore
from fitq.format import container as hx
from fitq.format.hadamard import RHT
from fitq.format.header import HxFormatError, states_from_symbols, write_stats_sidecar
from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor, SignVector
from fitq.format.tables import TableRowsTensor
from fitq.format.writer import Writer
from fitq.heal.engine import (
    Fitq2SRowHealer,
    HealConfig,
    plan_vram_config,
    train_srow_healing,
)
from fitq.heal.teacher import (
    _configure_teacher_expert_offload,
    assemble_teacher_cache,
    compute_teacher_ref_activations_shard,
    save_teacher_cache,
    teacher_cache_is_current,
    teacher_cache_meta_path,
)
from fitq.verify import verify_target

REPO_ROOT = Path(__file__).resolve().parent.parent


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Synthetic Builders (Dense Llama + Mixed-Code/Plain8 MoE Qwen2Moe)
# =============================================================================
def _build_tiny_dense_pair(tmp_path: Path) -> tuple[Path, Path, dict]:
    """Create a real tiny 2-layer LlamaForCausalLM + FITQ 2.0-dev checkpoint + TeacherCache."""
    orig_dir = tmp_path / "tiny_dense_orig"
    orig_dir.mkdir(parents=True, exist_ok=True)
    D, I, V, L = 128, 256, 256, 2
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": L,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": V,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (orig_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (orig_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    gen = torch.Generator(device="cpu").manual_seed(777)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16),
        "model.norm.weight": torch.ones((D,), dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16),
    }
    for l in range(L):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = torch.ones((D,), dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones((D,), dtype=torch.bfloat16)
        for nm, sh in (
            ("self_attn.q_proj.weight", (D, D)),
            ("self_attn.k_proj.weight", (D // 2, D)),
            ("self_attn.v_proj.weight", (D // 2, D)),
            ("self_attn.o_proj.weight", (D, D)),
            ("mlp.gate_proj.weight", (I, D)),
            ("mlp.up_proj.weight", (I, D)),
            ("mlp.down_proj.weight", (D, I)),
        ):
            tensors[p + nm] = (torch.randn(sh, generator=gen) * (1.0 / np.sqrt(sh[1]))).to(torch.bfloat16)
    save_file(tensors, str(orig_dir / "model.safetensors"))

    quant_dir = tmp_path / "tiny_dense_fq2"
    quant_dir.mkdir(parents=True, exist_ok=True)
    (quant_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (quant_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    names = hx.Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    rng = np.random.default_rng(7771)
    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "names": names.as_dict(),
        "a8_block_size": 64,
        "source_files": {
            "config.json": hx._file_entry(quant_dir / "config.json"),
            "tokenizer.json": hx._file_entry(quant_dir / "tokenizer.json"),
        },
    }
    meta["source_files"][hx.STATS_NAME] = write_stats_sidecar(quant_dir, {})

    w = Writer(quant_dir, tmp_path / "spool_dense", names=names, shard_bytes=0)
    w.add(ExactTensor(name="model.embed_tokens.weight", tensor=tensors["model.embed_tokens.weight"], role="embedding"))
    w.add(ExactTensor(name="model.norm.weight", tensor=tensors["model.norm.weight"], role="norms"))
    w.add(ExactTensor(name="lm_head.weight", tensor=tensors["lm_head.weight"], role="head"))
    for l in range(L):
        p = f"model.layers.{l}."
        w.add(ExactTensor(name=p + "input_layernorm.weight", tensor=tensors[p + "input_layernorm.weight"], role="norms"))
        w.add(ExactTensor(name=p + "post_attention_layernorm.weight", tensor=tensors[p + "post_attention_layernorm.weight"], role="norms"))
        for sk, slen in ((f"L{l}.in.attn", D), (f"L{l}.in.o", D), (f"L{l}.in.mlp", D), (f"L{l}.in.dn", I)):
            w.add(SignVector(key=sk, neg=torch.from_numpy(rng.integers(0, 2, size=(slen,), dtype=np.int8).astype(bool)), block=64))
        for proj, sh, sk, code_nm, role in (
            ("self_attn.q_proj.weight", (D, D), f"L{l}.in.attn", "fq3", "attn"),
            ("self_attn.k_proj.weight", (D // 2, D), f"L{l}.in.attn", "fq4", "attn"),
            ("self_attn.v_proj.weight", (D // 2, D), f"L{l}.in.attn", "fq4", "attn"),
            ("self_attn.o_proj.weight", (D, D), f"L{l}.in.o", "fq3", "attn"),
            ("mlp.gate_proj.weight", (I, D), f"L{l}.in.mlp", "fq3", "mlp"),
            ("mlp.up_proj.weight", (I, D), f"L{l}.in.mlp", "fq3", "mlp"),
            ("mlp.down_proj.weight", (D, I), f"L{l}.in.dn", "fq4", "mlp"),
        ):
            w.add(_pack_random_record(p + proj, l, sh, code_nm, sk, 64, rng, role))
    w.close(meta)
    verify_target(quant_dir, write_sha256=True, check_payloads=True, require_folder_files=True)

    dev = _device()
    ids_all = torch.randint(0, V, (10, 24), generator=gen, dtype=torch.long)
    tr_ids, va_ids = ids_all[:6].contiguous(), ids_all[6:10].contiguous()
    tr_sm, va_sm = torch.ones((6, 23), dtype=torch.bool), torch.ones((4, 23), dtype=torch.bool)
    ref_all, ple_emb, st = compute_teacher_ref_activations_shard(
        orig_dir, ids_all, torch.ones((10, 23), dtype=torch.bool), device=dev, eval_bs=4, rank_label="dense-test",
    )
    assert ple_emb == {}
    tcache = assemble_teacher_cache(
        orig_dir, tr_ids, tr_sm, ["default"] * 6, va_ids, va_sm, ["default"] * 4, ref_all, ple_emb, meta_extra=st,
    )
    return orig_dir, quant_dir, tcache


def _pack_random_record(
    name: str,
    layer: int,
    shape: tuple[int, int],
    code_name: str,
    sign_in: str,
    rot_in: int,
    rng: np.random.Generator,
    role: str,
    rot_out: int = 1,
) -> PackedTensor:
    cc = hx.code_choice(code_name, snapshot="2.0-dev")
    N, K = shape
    n_tiles = (N // 16) * (K // 16)
    n_steps = 256 // int(cc.V)
    if cc.pm.is_split:
        kS_c = int(cc.pm.kS_c)
        f_bits = int(cc.pm.f_bits)
        sym_c = torch.from_numpy(rng.integers(0, 1 << kS_c, size=(n_tiles, n_steps), dtype=np.int64))
        coarse = states_from_symbols(sym_c, kS_c, int(cc.L))
        f_nib = torch.from_numpy(rng.integers(0, 1 << f_bits, size=(n_tiles, n_steps, 4), dtype=np.int64))
        fp = f_nib[..., 0] | (f_nib[..., 1] << 4) | (f_nib[..., 2] << 8) | (f_nib[..., 3] << 12)
        states = (coarse | (fp << 32)).reshape(N // 16, K // 16, n_steps)
    else:
        sym = torch.from_numpy(rng.integers(0, 1 << int(cc.kS), size=(n_tiles, n_steps), dtype=np.int64))
        states = states_from_symbols(sym, int(cc.kS), int(cc.L)).reshape(N // 16, K // 16, n_steps)
    s_row = torch.from_numpy(rng.uniform(0.03, 0.25, size=(N,)).astype(np.float32))
    out_neg = torch.from_numpy(rng.integers(0, 2, size=(N,), dtype=np.int8).astype(bool)) if rot_out > 1 else None
    return PackedTensor(
        name=name,
        layer=layer,
        shape=shape,
        code=cc.describe(),
        states=states,
        s_row=s_row,
        sign_in=sign_in,
        rot_in=rot_in,
        out_neg=out_neg,
        rot_out=rot_out,
        role=role,
    )


def _build_tiny_moe_mixed_pair(tmp_path: Path) -> tuple[Path, Path, dict]:
    """Create a real tiny 2-layer Qwen2MoeForCausalLM + FITQ 2.0-dev checkpoint with MIXED expert codes + plain8."""
    orig_dir = tmp_path / "tiny_moe_orig"
    orig_dir.mkdir(parents=True, exist_ok=True)
    D, I_sh, I_e, E, V, L = 128, 128, 64, 4, 256, 2
    cfg = {
        "architectures": ["Qwen2MoeForCausalLM"],
        "model_type": "qwen2_moe",
        "num_hidden_layers": L,
        "hidden_size": D,
        "intermediate_size": I_sh,
        "shared_expert_intermediate_size": I_sh,
        "moe_intermediate_size": I_e,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_experts": E,
        "num_experts_per_tok": 2,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "vocab_size": V,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (orig_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (orig_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    gen = torch.Generator(device="cpu").manual_seed(909)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16),
        "model.norm.weight": torch.ones((D,), dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16),
    }
    for l in range(L):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = (1.0 + 0.05 * torch.randn((D,), generator=gen)).to(torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = (1.0 + 0.05 * torch.randn((D,), generator=gen)).to(torch.bfloat16)
        for nm, sh in (
            ("self_attn.q_proj.weight", (D, D)),
            ("self_attn.k_proj.weight", (D // 2, D)),
            ("self_attn.v_proj.weight", (D // 2, D)),
            ("self_attn.o_proj.weight", (D, D)),
            ("mlp.shared_expert.gate_proj.weight", (I_sh, D)),
            ("mlp.shared_expert.up_proj.weight", (I_sh, D)),
            ("mlp.shared_expert.down_proj.weight", (D, I_sh)),
            ("mlp.shared_expert_gate.weight", (1, D)),
            ("mlp.gate.weight", (E, D)),
        ):
            tensors[p + nm] = (torch.randn(sh, generator=gen) * (1.0 / np.sqrt(sh[1]))).to(torch.bfloat16)
        for bnm, bsz in (
            ("self_attn.q_proj.bias", D),
            ("self_attn.k_proj.bias", D // 2),
            ("self_attn.v_proj.bias", D // 2),
        ):
            tensors[p + bnm] = (torch.randn((bsz,), generator=gen) * 0.02).to(torch.bfloat16)
        for e in range(E):
            ep = f"{p}mlp.experts.{e}."
            tensors[ep + "gate_proj.weight"] = (torch.randn((I_e, D), generator=gen) * 0.08).to(torch.bfloat16)
            tensors[ep + "up_proj.weight"] = (torch.randn((I_e, D), generator=gen) * 0.08).to(torch.bfloat16)
            tensors[ep + "down_proj.weight"] = (torch.randn((D, I_e), generator=gen) * 0.08).to(torch.bfloat16)
    save_file(tensors, str(orig_dir / "model.safetensors"))

    # Build genuine FITQ 2.0-dev checkpoint directly with MIXED expert codes (fq2, fq3, fq4) + plain8 expert 3!
    quant_dir = tmp_path / "tiny_moe_fq2"
    quant_dir.mkdir(parents=True, exist_ok=True)
    (quant_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (quant_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    names = hx.Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    rng = np.random.default_rng(4242)
    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "names": names.as_dict(),
        "a8_block_size": 64,
        "source_files": {
            "config.json": hx._file_entry(quant_dir / "config.json"),
            "tokenizer.json": hx._file_entry(quant_dir / "tokenizer.json"),
        },
    }
    meta["source_files"][hx.STATS_NAME] = write_stats_sidecar(quant_dir, {})

    w = Writer(quant_dir, tmp_path / "spool_moe", names=names, shard_bytes=0)
    w.add(ExactTensor(name="model.embed_tokens.weight", tensor=tensors["model.embed_tokens.weight"], role="embedding"))
    w.add(ExactTensor(name="model.norm.weight", tensor=tensors["model.norm.weight"], role="norms"))
    w.add(ExactTensor(name="lm_head.weight", tensor=tensors["lm_head.weight"], role="head"))

    expert_codes = ("fq2", "fq3", "fq4", "plain8")
    for l in range(L):
        p = f"model.layers.{l}."
        # Exact norms, router, biases
        for k_ex in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.bias",
            "mlp.shared_expert_gate.weight",
            "mlp.gate.weight",
        ):
            w.add(ExactTensor(name=p + k_ex, tensor=tensors[p + k_ex], role="norms"))

        # Sign vectors for dense & experts
        s_in_attn = f"L{l}.in.attn"
        s_in_o = f"L{l}.in.o"
        s_in_sh = f"L{l}.in.sh"
        s_in_sh_dn = f"L{l}.in.sh_dn"
        s_in_ex_gu = f"L{l}.in.ex_gu"
        for sk, slen, blk in (
            (s_in_attn, D, 64),
            (s_in_o, D, 64),
            (s_in_sh, D, 64),
            (s_in_sh_dn, I_sh, 64),
            (s_in_ex_gu, D, 64),
        ):
            neg = torch.from_numpy(rng.integers(0, 2, size=(slen,), dtype=np.int8).astype(bool))
            w.add(SignVector(key=sk, neg=neg, block=blk))

        # Dense packed linears
        for proj, sh, sk, role in (
            ("self_attn.q_proj.weight", (D, D), s_in_attn, "attn"),
            ("self_attn.k_proj.weight", (D // 2, D), s_in_attn, "attn"),
            ("self_attn.v_proj.weight", (D // 2, D), s_in_attn, "attn"),
            ("self_attn.o_proj.weight", (D, D), s_in_o, "attn"),
            ("mlp.shared_expert.gate_proj.weight", (I_sh, D), s_in_sh, "mlp"),
            ("mlp.shared_expert.up_proj.weight", (I_sh, D), s_in_sh, "mlp"),
            ("mlp.shared_expert.down_proj.weight", (D, I_sh), s_in_sh_dn, "mlp"),
        ):
            w.add(_pack_random_record(p + proj, l, sh, "fq4", sk, 64, rng, role))

        # Mixed-code + plain8 routed experts (with rot_out=64 on gate_up to exercise fast_hadamard too!)
        for e in range(E):
            s_dn = f"L{l}.in.ex{e}.dn"
            w.add(SignVector(key=s_dn, neg=torch.from_numpy(rng.integers(0, 2, size=(I_e,), dtype=np.int8).astype(bool)), block=64))
            gu_name = f"{p}mlp.experts.{e}.gate_up.weight"
            dn_name = f"{p}mlp.experts.{e}.down.weight"
            code_e = expert_codes[e]
            if code_e == "plain8":
                out_neg_gu = torch.from_numpy(rng.integers(0, 2, size=(2 * I_e,), dtype=np.int8).astype(bool))
                w.add(Plain8Tensor(
                    name=gu_name, layer=l, shape=(2 * I_e, D),
                    u8=torch.from_numpy(rng.integers(64, 192, size=(2 * I_e, D), dtype=np.uint8)),
                    s_row=torch.from_numpy(rng.uniform(0.01, 0.05, size=(2 * I_e,)).astype(np.float32)),
                    sign_in=s_in_ex_gu, rot_in=64, out_neg=out_neg_gu, rot_out=64, role="expert",
                ))
                w.add(Plain8Tensor(
                    name=dn_name, layer=l, shape=(D, I_e),
                    u8=torch.from_numpy(rng.integers(64, 192, size=(D, I_e), dtype=np.uint8)),
                    s_row=torch.from_numpy(rng.uniform(0.01, 0.05, size=(D,)).astype(np.float32)),
                    sign_in=s_dn, rot_in=64, out_neg=None, rot_out=1, role="expert",
                ))
            else:
                w.add(_pack_random_record(gu_name, l, (2 * I_e, D), code_e, s_in_ex_gu, 64, rng, "expert", rot_out=64))
                w.add(_pack_random_record(dn_name, l, (D, I_e), code_e, s_dn, 64, rng, "expert", rot_out=1))

    w.close(meta)
    verify_target(quant_dir, write_sha256=True, check_payloads=True, require_folder_files=True)

    dev = _device()
    ids_all = torch.randint(0, V, (8, 16), generator=gen, dtype=torch.long)
    tr_ids, va_ids = ids_all[:5].contiguous(), ids_all[5:8].contiguous()
    tr_sm, va_sm = torch.ones((5, 15), dtype=torch.bool), torch.ones((3, 15), dtype=torch.bool)
    ref_all, ple_emb, st = compute_teacher_ref_activations_shard(
        orig_dir, ids_all, torch.ones((8, 15), dtype=torch.bool), device=dev, eval_bs=4, rank_label="moe-test",
    )
    assert ple_emb == {}
    tcache = assemble_teacher_cache(
        orig_dir, tr_ids, tr_sm, ["default"] * 5, va_ids, va_sm, ["default"] * 3, ref_all, ple_emb, meta_extra=st,
    )
    return orig_dir, quant_dir, tcache


# =============================================================================
# 1. Exact Parity Across resident / offload / stream (Dense + Mixed MoE + Shared Offload)
# =============================================================================
def test_dense_resident_offload_stream_exact_parity_and_zero_q_u8(tmp_path: Path):
    """Dense checkpoint: resident, offload, and stream match exactly on B0 KL, gradients, and multi-step AdamW."""
    dev = _device()
    orig_dir, quant_dir, tcache = _build_tiny_dense_pair(tmp_path)

    with (
        Fitq2SRowHealer(orig_dir, quant_dir, device=dev, offload_q=False, stream_packed=False, ckpt_mask=[True, True], quiet=True) as h_res,
        Fitq2SRowHealer(orig_dir, quant_dir, device=dev, offload_q=True, stream_packed=False, ckpt_mask=[True, True], quiet=True) as h_off,
        Fitq2SRowHealer(orig_dir, quant_dir, device=dev, offload_q=False, stream_packed=True, ckpt_mask=[True, True], quiet=True) as h_str,
    ):
        assert h_res.resident_q_u8_bytes() > 0
        assert h_off.resident_q_u8_bytes() == h_res.resident_q_u8_bytes()
        assert h_str.resident_q_u8_bytes() == 0, "stream mode must store ZERO resident q_u8 bytes"
        assert h_str._hx is not None

        # 1. B0 val KL parity
        b0_res = h_res.eval_val(tcache["val"], eval_bs=2, logit_chunk=64)
        b0_off = h_off.eval_val(tcache["val"], eval_bs=2, logit_chunk=64)
        b0_str = h_str.eval_val(tcache["val"], eval_bs=2, logit_chunk=64)
        assert abs(b0_str["overall_kl"] - b0_res["overall_kl"]) < 1e-5
        assert abs(b0_off["overall_kl"] - b0_res["overall_kl"]) < 1e-5

        # 2. Exact s_row gradient parity
        tot_toks = int(tcache["train"]["score_mask"][[0, 1]].sum().item())
        grads = []
        for h in (h_res, h_off, h_str):
            ps = h.srow_parameters()
            for p in ps:
                p.grad = None
            h.forward_backward_microbatch([0, 1], tcache["train"], total_step_tokens=tot_toks, logit_chunk=64)
            grads.append(h.flat_srow_grads_cpu(ps))
        assert float(grads[0].abs().max().item()) > 0.0
        assert float((grads[2] - grads[0]).abs().max().item()) < 1e-4
        assert float((grads[1] - grads[0]).abs().max().item()) < 1e-4

        # 3. Multi-step AdamW update parity
        cfg = HealConfig(
            steps=3, batch_rows=2, lr_max=2e-3, lr_min=2e-4, warmup_steps=1,
            eval_every=3, seq_len=24, micro_bs=1, eval_bs=2, logit_chunk=64, ckpt_every=1, seed=99,
        )
        sum_res, snap_res = train_srow_healing(h_res, tcache["train"], tcache["val"], b0_res, cfg=cfg, micro_bs=1, eval_bs=2, logit_chunk=64)
        sum_off, snap_off = train_srow_healing(h_off, tcache["train"], tcache["val"], b0_off, cfg=cfg, micro_bs=1, eval_bs=2, logit_chunk=64)
        sum_str, snap_str = train_srow_healing(h_str, tcache["train"], tcache["val"], b0_str, cfg=cfg, micro_bs=1, eval_bs=2, logit_chunk=64)

        assert abs(sum_str["best_val_kl"] - sum_res["best_val_kl"]) < 1e-4
        assert abs(sum_off["best_val_kl"] - sum_res["best_val_kl"]) < 1e-4
        for tn in snap_res["dense_delta"]:
            diff_s = float((snap_str["dense_delta"][tn] - snap_res["dense_delta"][tn]).abs().max().item())
            diff_o = float((snap_off["dense_delta"][tn] - snap_res["dense_delta"][tn]).abs().max().item())
            assert diff_s < 1e-4, f"{tn}: stream vs resident delta diff={diff_s}"
            assert diff_o < 1e-4, f"{tn}: offload vs resident delta diff={diff_o}"

    # Context exit cleanly closes HxFile
    assert h_str._hx is None


def test_moe_mixed_codes_plain8_parity_chunked_and_zero_original_expert_reads(tmp_path: Path, monkeypatch):
    """MoE (mixed fq2/fq3/fq4 + plain8): exact parity across modes, 0 resident q_u8 in stream, 0 original expert disk reads."""
    dev = _device()
    orig_dir, quant_dir, tcache = _build_tiny_moe_mixed_pair(tmp_path)

    # Spy on Checkpoint.get / Checkpoint.get_many / FamilyAdapter.read_layer during Fitq2SRowHealer.__init__!
    from fitq.convert.families import base as fam_base
    from fitq.convert.families import decoder as fam_dec

    read_keys: list[str] = []
    skip_flags: list[bool] = []
    orig_dec_read = fam_dec.DecoderArch.read_layer

    def _spy_read_layer(self, l: int, pool=None, *, skip_routed_experts: bool = False):
        skip_flags.append(bool(skip_routed_experts))
        orig_get = self.ck.get
        orig_get_many = self.ck.get_many

        def _rec_get(k, *a, **kw):
            read_keys.append(str(k))
            return orig_get(k, *a, **kw)

        def _rec_get_many(ks, *a, **kw):
            read_keys.extend(str(k) for k in ks)
            return orig_get_many(ks, *a, **kw)

        self.ck.get = _rec_get
        self.ck.get_many = _rec_get_many
        try:
            return orig_dec_read(self, l, pool=pool, skip_routed_experts=skip_routed_experts)
        finally:
            self.ck.get = orig_get
            self.ck.get_many = orig_get_many

    monkeypatch.setattr(fam_dec.DecoderArch, "read_layer", _spy_read_layer)

    # Tiny chunk_bytes forces 1-expert-at-a-time streaming chunking!
    tiny_chunk = 2 * 64 * 128 * 3
    with (
        Fitq2SRowHealer(orig_dir, quant_dir, device=dev, offload_q=False, stream_packed=False, ckpt_mask=[True, True], quiet=True) as h_res,
        Fitq2SRowHealer(orig_dir, quant_dir, device=dev, offload_q=True, stream_packed=False, ckpt_mask=[True, True], quiet=True) as h_off,
        Fitq2SRowHealer(
            orig_dir, quant_dir, device=dev, offload_q=False, stream_packed=True,
            stream_chunk_bytes=tiny_chunk, ckpt_mask=[True, True], quiet=True,
        ) as h_str,
    ):
        # Verify ZERO original routed expert tensors were ever read from disk across all 3 healer inits!
        assert skip_flags and all(skip_flags), f"Expected skip_routed_experts=True for every MoE layer, got {skip_flags}"
        expert_reads = [k for k in read_keys if "mlp.experts." in k]
        assert not expert_reads, f"Fitq2SRowHealer.__init__ must NEVER read original routed experts, read: {expert_reads[:5]}"

        # Verify ZERO resident q_u8 bytes in stream mode
        assert h_res.resident_q_u8_bytes() > 0
        assert h_off.resident_q_u8_bytes() == h_res.resident_q_u8_bytes()
        assert h_str.resident_q_u8_bytes() == 0

        # Verify norms/routers/biases match original checkpoint bit-for-bit
        with hx.HxFile(quant_dir, device="cpu") as f_chk:
            for l in range(2):
                p = f"model.layers.{l}."
                assert torch.equal(
                    h_str.layers[l].input_layernorm.weight.detach().cpu(),
                    f_chk.weight(p + "input_layernorm.weight").to(torch.bfloat16),
                )
                assert torch.equal(
                    h_str.layers[l].mlp.gate.weight.detach().cpu(),
                    f_chk.weight(p + "mlp.gate.weight").to(torch.bfloat16),
                )

        # Verify B0 val KL parity
        b0_res = h_res.eval_val(tcache["val"], eval_bs=2, logit_chunk=64)
        b0_off = h_off.eval_val(tcache["val"], eval_bs=2, logit_chunk=64)
        b0_str = h_str.eval_val(tcache["val"], eval_bs=2, logit_chunk=64)
        assert abs(b0_str["overall_kl"] - b0_res["overall_kl"]) < 1e-5
        assert abs(b0_off["overall_kl"] - b0_res["overall_kl"]) < 1e-5

        # Verify exact gradients on both dense and MoE experts (and plain8 expert 3 has EXACTLY 0 grad!)
        tot_toks = int(tcache["train"]["score_mask"][[0, 1]].sum().item())
        grads = []
        for h in (h_res, h_off, h_str):
            ps = h.srow_parameters()
            for p in ps:
                p.grad = None
            h.forward_backward_microbatch([0, 1], tcache["train"], total_step_tokens=tot_toks, logit_chunk=64)
            grads.append(h.flat_srow_grads_cpu(ps))
            for ex in h.expert_mods:
                assert float(ex.delta_gu.grad[3].abs().max().item()) == 0.0, "plain8 expert 3 must receive 0 grad"
                assert float(ex.delta_dn.grad[3].abs().max().item()) == 0.0, "plain8 expert 3 must receive 0 grad"
        assert float(grads[0].abs().max().item()) > 0.0
        assert float((grads[2] - grads[0]).abs().max().item()) < 1e-4
        assert float((grads[1] - grads[0]).abs().max().item()) < 1e-4

        # Verify multi-step AdamW parity across resident / offload / chunked stream
        cfg = HealConfig(
            steps=3, batch_rows=2, lr_max=2e-3, lr_min=2e-4, warmup_steps=1,
            eval_every=3, seq_len=16, micro_bs=1, eval_bs=2, logit_chunk=64, ckpt_every=1, seed=17,
        )
        s_res, sn_res = train_srow_healing(h_res, tcache["train"], tcache["val"], b0_res, cfg=cfg, micro_bs=1, eval_bs=2, logit_chunk=64)
        s_str, sn_str = train_srow_healing(h_str, tcache["train"], tcache["val"], b0_str, cfg=cfg, micro_bs=1, eval_bs=2, logit_chunk=64)
        assert abs(s_str["best_val_kl"] - s_res["best_val_kl"]) < 1e-4
        for g_r, g_s in zip(sn_res["ex_delta_gu"], sn_str["ex_delta_gu"]):
            assert float((g_s - g_r).abs().max().item()) < 1e-4
            assert float(g_s[3].abs().max().item()) == 0.0

    # Verify SharedExpertStore read-only offload_q sharing across 2 simulated ranks!
    sh_store = SharedExpertStore(tmp_path / "sh_offload", sig="test_moe_q", is_shm=False, is_lead=True)
    try:
        with (
            Fitq2SRowHealer(
                orig_dir, quant_dir, device=dev, offload_q=True, pin_offload_q=False,
                shared_q_store=sh_store, ckpt_mask=[True, True], quiet=True,
            ) as h_r0,
            Fitq2SRowHealer(
                orig_dir, quant_dir, device=dev, offload_q=True, pin_offload_q=False,
                shared_q_store=sh_store, ckpt_mask=[True, True], quiet=True,
            ) as h_r1,
        ):
            assert sh_store.created_count > 0
            assert sh_store.opened_count >= 2 * sh_store.created_count
            b0_r0 = h_r0.eval_val(tcache["val"], eval_bs=2, logit_chunk=64)
            b0_r1 = h_r1.eval_val(tcache["val"], eval_bs=2, logit_chunk=64)
            assert abs(b0_r0["overall_kl"] - b0_r1["overall_kl"]) < 1e-6
    finally:
        sh_store.cleanup()


# =============================================================================
# 2. On-Demand Quantized Host Table Lookup (Zero Pre-Materialized q_ple_*)
# =============================================================================
def test_on_demand_quantized_host_table_lookup_no_prematerialization(tmp_path: Path, monkeypatch):
    """Quantized host tables (PLE/Engram pattern) decode strictly on demand per microbatch with bounded LRU cache."""
    dev = _device()
    D, V = 64, 128
    orig_dir = tmp_path / "tbl_orig"
    orig_dir.mkdir(parents=True, exist_ok=True)
    (orig_dir / "config.json").write_text(json.dumps({"model_type": "stub_tbl", "hidden_size": D, "vocab_size": V}), encoding="utf-8")
    (orig_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    quant_dir = tmp_path / "tbl_fq2"
    quant_dir.mkdir(parents=True, exist_ok=True)
    (quant_dir / "config.json").write_text((orig_dir / "config.json").read_text(), encoding="utf-8")
    (quant_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    names = hx.Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    rng = np.random.default_rng(314)
    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "names": names.as_dict(),
        "a8_block_size": 64,
        "source_files": {
            "config.json": hx._file_entry(quant_dir / "config.json"),
            "tokenizer.json": hx._file_entry(quant_dir / "tokenizer.json"),
        },
    }
    meta["source_files"][hx.STATS_NAME] = write_stats_sidecar(quant_dir, {})

    w = Writer(quant_dir, tmp_path / "spool_tbl", names=names, shard_bytes=0)
    w.add(SignVector(key="L0.in.proj", neg=torch.zeros(D, dtype=torch.bool), block=64))
    w.add(_pack_random_record("model.layers.0.proj.weight", 0, (D, D), "fq4", "L0.in.proj", 64, rng, "mlp"))
    w.add(TableRowsTensor(
        name="model.layers.0.host_table.weight",
        kind="int8row",
        shape=(V, D),
        scale=torch.from_numpy(rng.uniform(0.01, 0.05, size=(V,)).astype(np.float16)),
        data=torch.from_numpy(rng.integers(32, 224, size=(V, D), dtype=np.uint8)),
        role="table",
    ))
    w.add(ExactTensor(name="model.norm.weight", tensor=torch.ones(D, dtype=torch.bfloat16), role="norms"))
    w.close(meta)
    verify_target(quant_dir, write_sha256=True, check_payloads=True, require_folder_files=True)

    gen = torch.Generator().manual_seed(55)
    embed_w = (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16)
    head_w = (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16)
    fetch_calls: list[int] = []

    class _StubTblLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(D, D, bias=False)

        def forward(self, x: torch.Tensor, tbl_emb: torch.Tensor) -> torch.Tensor:
            return x + self.proj(x + tbl_emb.to(x.device, x.dtype))

    class _StubTblArch:
        n_layers = 1
        tied = False
        head_name = "lm_head.weight"
        st = types.SimpleNamespace(moe=False, arch={}, head_name="lm_head.weight", embedding_name="model.embed_tokens.weight", prefix="model.", final_norm_name="model.norm.weight", caps=types.SimpleNamespace(logit_scale_key=None, logit_softcap_key=None))
        tc = types.SimpleNamespace()

        def __init__(self):
            self.D = D
            self.dev = dev
            self.dtype = torch.bfloat16
            self.embed_w = embed_w.clone()
            self.norm = nn.Identity()
            self._table_fetcher = None
            self.read_pool = None

        def layer_prefix(self, l: int) -> str:
            return f"model.layers.{l}."

        def read_layer(self, l: int, pool=None) -> dict:
            return {}

        def build_layer(self, l: int, raw=None) -> nn.Module:
            return _StubTblLayer().to(device=self.dev, dtype=self.dtype)

        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids.to(self.dev), self.embed_w)

        def final(self, x: torch.Tensor) -> torch.Tensor:
            return x

        def head_weight(self) -> torch.Tensor:
            return head_w.clone()

        def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
            return F.linear(h.float(), W.float())

        @contextlib.contextmanager
        def bind_hx_table_fetcher(self, layer_idx: int, quant_tnames: list[str], cache):
            prev = self._table_fetcher
            self._table_fetcher = lambda ids_np: cache.fetch(quant_tnames[0], ids_np)
            try:
                yield quant_tnames
            finally:
                self._table_fetcher = prev

        def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor, ids: torch.Tensor | None = None, app=None) -> torch.Tensor:
            assert ids is not None and self._table_fetcher is not None
            flat_np = ids.detach().cpu().numpy().reshape(-1)
            fetch_calls.append(int(flat_np.size))
            tbl = self._table_fetcher(flat_np).reshape(ids.shape[0], ids.shape[1], D)
            if torch.is_grad_enabled():
                tbl = tbl.requires_grad_(True)
            return layer(x, tbl)

    monkeypatch.setattr("fitq.heal.engine.load_arch", lambda *_a, **_kw: _StubTblArch())

    ids = torch.randint(0, V, (4, 8), generator=gen, dtype=torch.long)
    sm = torch.ones((4, 7), dtype=torch.bool)
    ref_act = torch.randn((28, D), dtype=torch.bfloat16, generator=gen)
    cache = assemble_teacher_cache(orig_dir, ids[:2], sm[:2], ["d"] * 2, ids[2:], sm[2:], ["d"] * 2, ref_act, None, meta_extra={})
    assert cache["train"]["ple_emb"] == {} and cache["val"]["ple_emb"] == {}

    with (
        Fitq2SRowHealer(orig_dir, quant_dir, device=dev, offload_q=False, stream_packed=False, ckpt_mask=[True], quiet=True) as h_res,
        Fitq2SRowHealer(orig_dir, quant_dir, device=dev, offload_q=False, stream_packed=True, ckpt_mask=[True], quiet=True) as h_str,
    ):
        # No pre-materialized q_ple_train / q_ple_val attributes!
        assert not hasattr(h_str, "q_ple_train")
        assert not hasattr(h_str, "q_ple_val")
        assert h_str._layer_has_hx_tables == {0}
        assert h_str._table_row_cache is not None
        assert len(fetch_calls) == 0, "Table rows must NOT be decoded during __init__"

        ev_r = h_res.eval_val(cache["val"], eval_bs=1, logit_chunk=32)
        ev_s = h_str.eval_val(cache["val"], eval_bs=1, logit_chunk=32)
        assert abs(ev_s["overall_kl"] - ev_r["overall_kl"]) < 1e-5
        assert len(fetch_calls) > 0 and max(fetch_calls) == 8, f"Expected per-microbatch fetches of 8 tokens, got {fetch_calls}"

        ps_r, ps_s = h_res.srow_parameters(), h_str.srow_parameters()
        h_res.forward_backward_microbatch([0], cache["train"], total_step_tokens=7, logit_chunk=32)
        h_str.forward_backward_microbatch([0], cache["train"], total_step_tokens=7, logit_chunk=32)
        gr = h_res.flat_srow_grads_cpu(ps_r)
        gs = h_str.flat_srow_grads_cpu(ps_s)
        assert float(gr.abs().max().item()) > 0.0
        assert float((gs - gr).abs().max().item()) < 1e-4


# =============================================================================
# 3. Planner Auto-Selection: Resident, Offload, Unified Memory (GB10), Huge MoE
# =============================================================================
def test_plan_vram_config_auto_selection_matrix(tmp_path: Path, monkeypatch):
    orig = tmp_path / "orig_plan"
    orig.mkdir()
    (orig / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 61,
        "vocab_size": 163840,
    }), encoding="utf-8")
    dummy_q = tmp_path / "dummy_q"

    # Case A: 64 GB discrete GPU + 33 GiB model + 128 GiB host RAM -> resident
    monkeypatch.setattr("fitq.heal.engine.estimate_checkpoint_q_bytes", lambda _p: (33 << 30, 52, False))
    monkeypatch.setattr("fitq.heal.engine.mem_get_info", lambda _d: (63 << 30, 64 << 30))
    monkeypatch.setattr("fitq.heal.engine.is_unified_memory_device", lambda _d: False)
    monkeypatch.setattr("fitq.heal.engine.available_host_ram_bytes", lambda **_kw: 128 << 30)
    p_res = plan_vram_config(orig, dummy_q, device=torch.device("cuda:0"), local_batch_rows=2, seq_len=2048, cfg=HealConfig())
    assert p_res["weight_mode"] == "resident"
    assert p_res["offload_q"] is False and p_res["stream_packed"] is False

    # Case B: 24 GB discrete GPU + 33 GiB model + 192 GiB host RAM (1 GPU) -> offload WITH pinning (33 <= 25% of 192)
    monkeypatch.setattr("fitq.heal.engine.mem_get_info", lambda _d: (23 << 30, 24 << 30))
    monkeypatch.setattr("fitq.heal.engine.available_host_ram_bytes", lambda **_kw: 192 << 30)
    p_off_pin = plan_vram_config(orig, dummy_q, device=torch.device("cuda:0"), local_batch_rows=4, seq_len=2048, cfg=HealConfig(), world_size=1)
    assert p_off_pin["weight_mode"] == "offload"
    assert p_off_pin["offload_q"] is True and p_off_pin["stream_packed"] is False
    assert p_off_pin["pin_offload_q"] is True

    # Case B2: Same 24 GB GPU + 192 GiB host RAM on 4-GPU DP -> offload WITHOUT pinning (shared mmap across ranks!)
    p_off_mp = plan_vram_config(orig, dummy_q, device=torch.device("cuda:0"), local_batch_rows=1, seq_len=2048, cfg=HealConfig(), world_size=4)
    assert p_off_mp["weight_mode"] == "offload"
    assert p_off_mp["pin_offload_q"] is False

    # Case C: 24 GB discrete GPU + 35 GiB Qwen4 on tight 64 GiB host RAM (56 GiB avail: 35 > 40% * 56) -> stream!
    monkeypatch.setattr("fitq.heal.engine.estimate_checkpoint_q_bytes", lambda _p: (35 << 30, 40, True))
    monkeypatch.setattr("fitq.heal.engine.available_host_ram_bytes", lambda **_kw: 56 << 30)
    p_tight = plan_vram_config(orig, dummy_q, device=torch.device("cuda:0"), local_batch_rows=4, seq_len=2048, cfg=HealConfig())
    assert p_tight["weight_mode"] == "stream"
    assert p_tight["stream_packed"] is True and p_tight["offload_q"] is False
    assert p_tight["ckpt_every"] == 1 and p_tight["micro_bs"] == 1

    # Case D: Unified memory (DGX Spark / GB10, 128 GiB total, 116 GiB avail) + 120 GiB model -> stream (NEVER offload!)
    monkeypatch.setattr("fitq.heal.engine.estimate_checkpoint_q_bytes", lambda _p: (120 << 30, 61, True))
    monkeypatch.setattr("fitq.heal.engine.mem_get_info", lambda _d: (116 << 30, 128 << 30))
    monkeypatch.setattr("fitq.heal.engine.is_unified_memory_device", lambda _d: True)
    monkeypatch.setattr("fitq.heal.engine.available_host_ram_bytes", lambda **_kw: 116 << 30)
    p_gb10 = plan_vram_config(orig, dummy_q, device=torch.device("cuda:0"), local_batch_rows=4, seq_len=2048, cfg=HealConfig())
    assert p_gb10["weight_mode"] == "stream"
    assert p_gb10["unified_memory"] is True
    assert p_gb10["stream_packed"] is True and p_gb10["offload_q"] is False
    assert p_gb10["pin_offload_q"] is False
    assert p_gb10["ckpt_every"] == 1 and p_gb10["micro_bs"] == 1

    # Case E: DeepSeek-V4.1-Flash (~550 GiB q_bytes) on 64 GB GPU + 512 GiB host RAM -> stream!
    monkeypatch.setattr("fitq.heal.engine.estimate_checkpoint_q_bytes", lambda _p: (550 << 30, 61, True))
    monkeypatch.setattr("fitq.heal.engine.mem_get_info", lambda _d: (63 << 30, 64 << 30))
    monkeypatch.setattr("fitq.heal.engine.is_unified_memory_device", lambda _d: False)
    monkeypatch.setattr("fitq.heal.engine.available_host_ram_bytes", lambda **_kw: 480 << 30)
    p_ds = plan_vram_config(orig, dummy_q, device=torch.device("cuda:0"), local_batch_rows=1, seq_len=2048, cfg=HealConfig(), world_size=4)
    assert p_ds["weight_mode"] == "stream"
    assert p_ds["stream_packed"] is True and p_ds["offload_q"] is False
    assert p_ds["ckpt_every"] == 1 and p_ds["micro_bs"] == 1
    assert p_ds["est_host_ram_gib"] < 10.0, f"Expected low host RAM in stream mode, got {p_ds['est_host_ram_gib']} GiB"


def test_estimate_checkpoint_q_bytes_excludes_host_tables_vision_mtp(monkeypatch, tmp_path: Path):
    """Exact/packed host tables, vision, and MTP drafter never reside on heal GPUs and must not inflate q_bytes."""
    from fitq.heal.engine import estimate_checkpoint_q_bytes

    class _FakeHx:
        def __init__(self, *_a, **_kw):
            self._experts = {0: {0: {"gate_up": "l0.ex.gu"}}}
            self.tensors = {
                "l0.ex.gu": {"layer": 0, "role": "experts", "kind": "packed", "shape": [1024, 1024]},
                "l0.attn.q": {"layer": 0, "role": "attn", "kind": "packed", "shape": [512, 512]},
                "l0.router": {"layer": 0, "role": "router", "kind": "exact", "dtype": "bf16", "shape": [256, 64]},
                "l0.ple.exact": {"layer": 0, "role": "table", "kind": "exact", "dtype": "bf16", "shape": [100000, 1024]},
                "l0.ple.packed": {"layer": 0, "role": "table", "kind": "packed", "shape": [100000, 1024]},
                "l0.ple.const": {"layer": 0, "role": "table_const", "kind": "exact", "dtype": "bf16", "shape": [10000, 64]},
                "vision.w": {"layer": -1, "role": "vision", "kind": "packed", "shape": [4096, 4096]},
                "mtp.w": {"layer": -1, "role": "mtp", "kind": "packed", "shape": [4096, 4096]},
            }

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr("fitq.heal.engine.HxFile", _FakeHx)
    q_b, n_l, is_moe = estimate_checkpoint_q_bytes(tmp_path / "dummy")
    want = (1024 * 1024) + (512 * 512) + (256 * 64 * 2)
    assert q_b == want, f"Expected {want} B (excluding table/vision/mtp), got {q_b} B"
    assert n_l == 1 and is_moe is True


# =============================================================================
# 4. TeacherCache Sidecar (Zero torch.load Double-Load), Zero ple_emb & Offload Guard
# =============================================================================
def test_teacher_cache_sidecar_no_torch_load_and_zero_ple_emb(tmp_path: Path, monkeypatch):
    orig_dir = tmp_path / "orig_model"
    orig_dir.mkdir()
    (orig_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    work_dir = tmp_path / "heal_work"
    work_dir.mkdir()

    tr_ids = torch.ones((2, 8), dtype=torch.long)
    va_ids = torch.ones((1, 8), dtype=torch.long)
    tr_sm = torch.ones((2, 7), dtype=torch.bool)
    va_sm = torch.ones((1, 7), dtype=torch.bool)
    ref_all = torch.zeros((21, 16), dtype=torch.bfloat16)

    # Even if a caller passes a dummy non-empty ple_emb, assemble_teacher_cache MUST NOT save any ple_emb blobs!
    fake_ple = {0: torch.ones((3, 8, 16), dtype=torch.bfloat16)}
    cache_obj = assemble_teacher_cache(
        orig_dir, tr_ids, tr_sm, ["code", "chat"], va_ids, va_sm, ["code"],
        ref_all, fake_ple, meta_extra={"fingerprint": "abc123", "requested_seq_len": 8, "requested_train_rows": 2, "requested_val_rows": 1},
    )
    assert cache_obj["train"]["ple_emb"] == {}
    assert cache_obj["val"]["ple_emb"] == {}

    cache_p = work_dir / "teacher_cache_test.pt"
    meta_p = save_teacher_cache(cache_obj, cache_p)
    assert meta_p == teacher_cache_meta_path(cache_p)
    assert meta_p.is_file() and meta_p.stat().st_size < 4096

    # Poison torch.load: teacher_cache_is_current MUST use the 1 KB JSON sidecar without calling torch.load!
    def _forbid_torch_load(*_a, **_kw):
        raise AssertionError("teacher_cache_is_current() must NOT call torch.load when valid sidecar exists!")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)
    assert teacher_cache_is_current(
        cache_p, expected_fingerprint="abc123", expected_orig_dir=orig_dir, expected_seq_len=8, expected_train_rows=2, expected_val_rows=1
    ) is True
    assert teacher_cache_is_current(cache_p, expected_fingerprint="wrong_fp") is False
    assert teacher_cache_is_current(cache_p, expected_seq_len=16) is False


def test_teacher_offload_guard_forces_always_on_huge_moe(monkeypatch):
    """When one MoE layer's experts exceed free VRAM / 3 (e.g. 25.3 GiB on 64 GB GPU), force offload_experts='always'."""
    modes: list[str] = []
    stub_arch = types.SimpleNamespace(
        moe=True,
        expert_taps_alloc=True,
        configure_expert_offload=lambda mode="auto", **_kw: modes.append(mode),
    )
    monkeypatch.setattr("fitq.heal.teacher.estimate_layer_expert_bytes", lambda _a: int(25.3 * (1 << 30)))
    monkeypatch.setattr("fitq.heal.teacher.mem_get_info", lambda _d: (63 << 30, 64 << 30))

    _configure_teacher_expert_offload(stub_arch, torch.device("cuda:0"))
    assert stub_arch.expert_taps_alloc is False
    assert modes == ["always"]

    # Small MoE (1 GiB on 64 GB GPU) stays on auto
    modes.clear()
    monkeypatch.setattr("fitq.heal.teacher.estimate_layer_expert_bytes", lambda _a: 1 << 30)
    _configure_teacher_expert_offload(stub_arch, torch.device("cuda:0"))
    assert modes == []


# =============================================================================
# 5. Planted Negative Controls & Torch-Free CLI Help / Dry-Run
# =============================================================================
def test_planted_negative_controls_raise_loudly(tmp_path: Path):
    # 1. Invalid weight_mode raises ValueError
    with pytest.raises(ValueError, match="weight_mode"):
        HealConfig(weight_mode="bogus_mode")

    # 2. Conflicting weight_mode and offload_q raises ValueError
    with pytest.raises(ValueError, match="Conflicting"):
        HealConfig(weight_mode="stream", offload_q=True)
    with pytest.raises(ValueError, match="Conflicting"):
        HealConfig(weight_mode="resident", offload_q=True)

    # 3. Mutually exclusive offload_q + stream_packed on Fitq2SRowHealer raises ValueError
    with pytest.raises(ValueError, match="mutually exclusive"):
        Fitq2SRowHealer(tmp_path, tmp_path, device=torch.device("cpu"), offload_q=True, stream_packed=True)

    # 4. Closed HxFile mid-stream raises HxFormatError loudly (zero silent fallback)
    orig_dir, quant_dir, tcache = _build_tiny_moe_mixed_pair(tmp_path)
    h_closed = Fitq2SRowHealer(orig_dir, quant_dir, device=torch.device("cpu"), stream_packed=True, quiet=True)
    h_closed.close()
    with pytest.raises(HxFormatError, match="closed"):
        h_closed.eval_val(tcache["val"], eval_bs=1, logit_chunk=64)

    # 5. Corrupted safetensors streams byte raises HxFormatError loudly in stream mode
    st_file = quant_dir / "model.safetensors"
    raw_b = bytearray(st_file.read_bytes())
    raw_b[-17] ^= 0xFF
    st_file.write_bytes(bytes(raw_b))
    prev_v = os.environ.get("HXFILE_VERIFIED")
    os.environ["HXFILE_VERIFIED"] = ""
    try:
        with pytest.raises(HxFormatError):
            Fitq2SRowHealer(orig_dir, quant_dir, device=torch.device("cpu"), stream_packed=True, quiet=True)
    finally:
        if prev_v is None:
            os.environ.pop("HXFILE_VERIFIED", None)
        else:
            os.environ["HXFILE_VERIFIED"] = prev_v


def test_heal_cli_help_and_dry_run_work_without_torch(tmp_path: Path):
    """fitq heal --help, --help-all, and --dry-run (with --weight-mode) never import torch."""
    bootstrap = r"""
import importlib.abc, sys

class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError(f"blocked torch: {fullname}")
        return None

sys.meta_path.insert(0, _BlockTorch())
for k in list(sys.modules):
    if k == "torch" or k.startswith("torch."):
        del sys.modules[k]

from fitq.cli import main
raise SystemExit(main(sys.argv[1:]))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_VISIBLE_DEVICES"] = ""

    for args in (
        ["heal", "--help"],
        ["heal", "--help-all"],
        ["heal", str(tmp_path / "m"), str(tmp_path / "q"), "--weight-mode", "stream", "--dry-run"],
    ):
        r = subprocess.run([sys.executable, "-c", bootstrap, *args], capture_output=True, text=True, env=env, timeout=30)
        assert r.returncode == 0, f"args={args} failed:\nstdout={r.stdout}\nstderr={r.stderr}"
        if "--help-all" in args:
            assert "--weight-mode" in r.stdout
        if "--dry-run" in args:
            doc = json.loads(r.stdout)
            assert doc["weight_mode"] == "stream"


def test_teacher_only_offload_threshold_and_stream_eval_bs_and_sync_guards(tmp_path: Path, monkeypatch):
    """teacher_only=True keeps 25.3 GiB experts resident on 64 GiB GPUs while still offloading on 24-32 GiB GPUs."""
    from fitq.heal.multi_gpu import _compute_stream_layer_sync_flags
    from fitq.heal.teacher import _teacher_ple_cache_bytes

    modes: list[str] = []
    stub_arch = types.SimpleNamespace(
        moe=True,
        expert_taps_alloc=True,
        configure_expert_offload=lambda mode="auto", **_kw: modes.append(mode),
    )
    monkeypatch.setattr("fitq.heal.teacher.estimate_layer_expert_bytes", lambda _a: int(25.3 * (1 << 30)))

    # 64 GiB GPU: teacher_only=True keeps experts resident (30.6 GiB peak < 63 GiB); teacher_only=False still offloads
    monkeypatch.setattr("fitq.heal.teacher.mem_get_info", lambda _d: (63 << 30, 64 << 30))
    _configure_teacher_expert_offload(stub_arch, torch.device("cuda:0"), teacher_only=True)
    assert modes == []
    _configure_teacher_expert_offload(stub_arch, torch.device("cuda:0"), teacher_only=False)
    assert modes == ["always"]

    # Planted tight-VRAM guard: 32 GiB GPU STILL forces offload for 25.3 GiB experts even with teacher_only=True
    modes.clear()
    monkeypatch.setattr("fitq.heal.teacher.mem_get_info", lambda _d: (31 << 30, 32 << 30))
    _configure_teacher_expert_offload(stub_arch, torch.device("cuda:0"), teacher_only=True)
    assert modes == ["always"]

    # Small MoE on 16 GiB GPU must NOT regress into unnecessary offload (preserves free_b // 3 floor)
    modes.clear()
    monkeypatch.setattr("fitq.heal.teacher.estimate_layer_expert_bytes", lambda _a: int(2 << 30))
    monkeypatch.setattr("fitq.heal.teacher.mem_get_info", lambda _d: (15 << 30, 16 << 30))
    _configure_teacher_expert_offload(stub_arch, torch.device("cuda:0"), teacher_only=True)
    assert modes == []

    # FITQ_TEACHER_PLE_CACHE_BYTES override + default
    monkeypatch.delenv("FITQ_TEACHER_PLE_CACHE_BYTES", raising=False)
    assert _teacher_ple_cache_bytes() == (256 << 20)
    monkeypatch.setenv("FITQ_TEACHER_PLE_CACHE_BYTES", str(1 << 30))
    assert _teacher_ple_cache_bytes() == (1 << 30)

    # Stream mode auto-scales eval_bs on high-VRAM GPUs while keeping eval_bs=1 on 24 GiB cards
    orig = tmp_path / "orig_eb"
    orig.mkdir()
    (orig / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "hidden_size": 5120,
        "intermediate_size": 1024,
        "moe_intermediate_size": 2304,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "vocab_size": 151936,
    }), encoding="utf-8")
    monkeypatch.setattr("fitq.heal.engine.estimate_checkpoint_q_bytes", lambda _p: (515 << 30, 40, True))
    monkeypatch.setattr("fitq.heal.engine.is_unified_memory_device", lambda _d: False)
    monkeypatch.setattr("fitq.heal.engine.available_host_ram_bytes", lambda **_kw: 56 << 30)

    monkeypatch.setattr("fitq.heal.engine.mem_get_info", lambda _d: (23 << 30, 24 << 30))
    p24 = plan_vram_config(orig, tmp_path / "q", device=torch.device("cuda:0"), local_batch_rows=1, seq_len=2048, cfg=HealConfig(), world_size=4)
    assert p24["weight_mode"] == "stream" and p24["eval_bs"] == 1

    monkeypatch.setattr("fitq.heal.engine.mem_get_info", lambda _d: (63 << 30, 64 << 30))
    p64 = plan_vram_config(orig, tmp_path / "q", device=torch.device("cuda:0"), local_batch_rows=1, seq_len=2048, cfg=HealConfig(), world_size=4)
    assert p64["weight_mode"] == "stream" and p64["eval_bs"] >= 4

    # Layer-sync barrier agreement vs planted heterogeneous/empty-row mismatches (must disable sync to avoid deadlock)
    equal_peers = [
        {"stream": True, "micro_bs": 1, "ckpt": [True, True], "val_iters": 2, "gval_iters": 1},
        {"stream": True, "micro_bs": 1, "ckpt": [True, True], "val_iters": 2, "gval_iters": 1},
    ]
    assert _compute_stream_layer_sync_flags(
        equal_peers, batch_rows=4, world_size=2, n_train_rows=16, all_train_rows_nonempty=True
    ) == (True, True, True)
    # Planted short dataset or zero-scored train row disables train_sync while keeping val/gval sync
    assert _compute_stream_layer_sync_flags(
        equal_peers, batch_rows=4, world_size=2, n_train_rows=3, all_train_rows_nonempty=True
    ) == (False, True, True)
    assert _compute_stream_layer_sync_flags(
        equal_peers, batch_rows=4, world_size=2, n_train_rows=16, all_train_rows_nonempty=False
    ) == (False, True, True)

    # Planted mismatch: unequal val_iters or odd batch_rows must disable the mismatched sync flag
    skew_peers = [
        {"stream": True, "micro_bs": 1, "ckpt": [True, True], "val_iters": 3, "gval_iters": 0},
        {"stream": True, "micro_bs": 1, "ckpt": [True, True], "val_iters": 2, "gval_iters": 0},
    ]
    assert _compute_stream_layer_sync_flags(
        skew_peers, batch_rows=3, world_size=2, n_train_rows=16, all_train_rows_nonempty=True
    ) == (False, False, False)

    # Barrier hook fires only when _layer_sync_active is True
    waits: list[int] = []
    fake_healer = object.__new__(Fitq2SRowHealer)
    fake_healer._layer_sync_barrier = None
    fake_healer._layer_sync_active = False
    fake_healer.layers = [object()]
    fake_healer._layer_has_hx_tables = set()
    fake_healer._hx = None
    fake_healer._sched_info = types.SimpleNamespace(is_looped=False)
    fake_healer.arch = types.SimpleNamespace(run_layer=lambda _layer, _l, x, ids=None: x)
    fake_healer.attach_layer_sync_barrier(types.SimpleNamespace(wait=lambda: waits.append(1)))
    fake_healer._run_layer_forward(0, torch.zeros(1), torch.zeros(1, dtype=torch.long))
    assert waits == []
    fake_healer._layer_sync_active = True
    fake_healer._run_layer_forward(0, torch.zeros(1), torch.zeros(1, dtype=torch.long))
    assert waits == [1]
