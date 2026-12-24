# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & contract tests for the 1-Backward-Pass Hutchinson-Fisher engine (``fitq.budget.fisher_sens``)
and locked FITQ 2.0-dev 3-preset wiring (CPU-only, zero GPU required)."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq import quantize as fq_quantize
from fitq.budget import automap, fisher_sens, fisher_stage, probe_math


# ---------------------------------------------------------------------------------------------------- synthetic transformers
class _CausalBlock(nn.Module):
    """Minimal causal self-attention + SwiGLU MLP block (exact FP64-compatible)."""

    def __init__(self, d_model: int, n_heads: int, d_mlp: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.triu(torch.ones((S, S), device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        w = F.softmax(att, dim=-1)
        ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.o_proj(ctx)
        m = self.ln2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))
        return x


class _SyntheticCausalLM(nn.Module):
    """2-layer causal transformer for exact FP64 KL vs Hutchinson-Fisher verification."""

    def __init__(self, vocab: int = 32, d_model: int = 24, n_heads: int = 4, d_mlp: int = 48, n_layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([_CausalBlock(d_model, n_heads, d_mlp) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


class _SyntheticLoopedLM(nn.Module):
    """Looped 3-pass transformer reusing one physical layer with per-pass signed gains.

    When ``pass_gains = (+1.0, +1.0, +1.0)``, the 3 visits interfere **constructively**
    (true KL ~ 9x single-visit vs naive square-then-sum ~ 3x).
    When ``pass_gains = (+1.0, -2.0, +1.0)`` (or opposite-signed symmetric gains), visits
    interfere **destructively** (signed sum cancels while naive square-then-sum explodes!).
    """

    def __init__(self, vocab: int = 24, d_model: int = 16, pass_gains: tuple[float, ...] = (1.0, 1.0, 1.0)):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.shared_proj = nn.Linear(d_model, d_model, bias=False)
        self.pass_gains = tuple(float(g) for g in pass_gains)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for g in self.pass_gains:
            x = x + g * self.shared_proj(x)
        return self.head(x)


@torch.no_grad()
def _exact_fp64_kl(
    model: nn.Module,
    ids: torch.Tensor,
    kl_mask: torch.Tensor,
    perturbs: list[tuple[nn.Linear, torch.Tensor]],
) -> float:
    """Exact FP64 forward KL(p_clean || p_perturbed) over causal next-token masked positions."""
    logits_c = model(ids).double()
    scored_next = kl_mask[:, 1:].bool()
    n_scored = int(scored_next.sum().item())
    if n_scored == 0:
        return 0.0

    saved: list[tuple[nn.Linear, torch.Tensor]] = []
    for mod, dW in perturbs:
        saved.append((mod, mod.weight.data.clone()))
        mod.weight.data.add_(dW.to(mod.weight.dtype))
    try:
        logits_p = model(ids).double()
    finally:
        for mod, orig in saved:
            mod.weight.data.copy_(orig)

    kl_sum = 0.0
    for r in range(ids.shape[0]):
        pos = torch.nonzero(scored_next[r], as_tuple=False).squeeze(-1)
        if pos.numel() == 0:
            continue
        lp_c = F.log_softmax(logits_c[r, pos], dim=-1)
        lp_p = F.log_softmax(logits_p[r, pos], dim=-1)
        kl_sum += float((lp_c.exp() * (lp_c - lp_p)).sum().item())
    return kl_sum / float(n_scored)


def _write_header_st(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr, off = {}, 0
    for k, (sh, dt) in tensors.items():
        n = 1
        for d in sh:
            n *= d
        nb = n * (2 if dt in ("BF16", "F16") else 4)
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + nb]}
        off += nb
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_stub_dense_headers(mdir: Path, *, n_layers: int = 4, D: int = 256, I: int = 512, V: int = 1024) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": n_layers, "hidden_size": D, "intermediate_size": I,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": D // 4, "vocab_size": V,
    }), encoding="utf-8")
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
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
    _write_header_st(mdir / "model.safetensors", tensors)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def _make_stub_moe_headers(mdir: Path, *, n_layers: int = 10, n_experts: int = 16, D: int = 256, I_e: int = 128, V: int = 1024) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": D, "intermediate_size": 256, "moe_intermediate_size": I_e,
            "shared_expert_intermediate_size": 128, "num_hidden_layers": n_layers,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": D // 4,
            "num_experts": n_experts, "num_experts_per_tok": 4, "vocab_size": V,
            "tie_word_embeddings": False,
        },
    }), encoding="utf-8")
    p0 = "model.language_model."
    tensors: dict[str, tuple[list[int], str]] = {
        f"{p0}embed_tokens.weight": ([V, D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
        f"{p0}norm.weight": ([D], "BF16"),
    }
    for l in range(n_layers):
        lp = f"{p0}layers.{l}."
        tensors[f"{lp}input_layernorm.weight"] = ([D], "BF16")
        tensors[f"{lp}post_attention_layernorm.weight"] = ([D], "BF16")
        tensors[f"{lp}self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[f"{lp}self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[f"{lp}self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[f"{lp}self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[f"{lp}mlp.gate.weight"] = ([n_experts, D], "BF16")
        tensors[f"{lp}mlp.shared_expert.gate_proj.weight"] = ([128, D], "BF16")
        tensors[f"{lp}mlp.shared_expert.up_proj.weight"] = ([128, D], "BF16")
        tensors[f"{lp}mlp.shared_expert.down_proj.weight"] = ([D, 128], "BF16")
        tensors[f"{lp}mlp.experts.gate_up_proj"] = ([n_experts, 2 * I_e, D], "BF16")
        tensors[f"{lp}mlp.experts.down_proj"] = ([n_experts, D, I_e], "BF16")
    _write_header_st(mdir / "model.safetensors", tensors)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def _make_prebuilt_calib(cdir: Path, rows: int = 8, seq_len: int = 32) -> Path:
    cdir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.zeros((rows, seq_len), dtype=torch.long), cdir / "tokens.pt")
    (cdir / "manifest.json").write_text(json.dumps({"rows": rows, "seq_len": seq_len}), encoding="utf-8")
    return cdir


# ---------------------------------------------------------------------------------------------------- Test 1: Synthetic 2-layer causal transformer
def test_synthetic_2layer_causal_exact_kl_kv_flow_quadratic_and_empty_mask():
    """Exact FP64 KL vs Hutchinson-Fisher (<10% err) on full-seq AND prompt-only KV-flow,
    exact 4.000000x quadratic scaling, and exact 0.0 for empty-masked rows."""
    torch.manual_seed(2026)
    model = _SyntheticCausalLM(vocab=32, d_model=24, n_heads=4, d_mlp=48, n_layers=2).double().eval()
    B, S = 4, 24
    ids = torch.randint(0, 32, (B, S), dtype=torch.long)

    # First half of each row is prompt (False), second half is assistant response (True)
    kl_mask = torch.zeros((B, S), dtype=torch.bool)
    kl_mask[:, S // 2 :] = True

    # Small perturbation in quadratic regime for exact 2nd-order Taylor check:
    #   (a) L1 down_proj (direct full-seq residual perturbation)
    #   (b) L0 k_proj & v_proj (KV-flow perturbation: prompt keys/values affect scored assistant tokens!)
    g_w = torch.Generator().manual_seed(123)
    dW_l1_dn = 1e-2 * torch.randn(model.blocks[1].down_proj.weight.shape, generator=g_w, dtype=torch.float64)
    dW_l0_v = 1e-2 * torch.randn(model.blocks[0].v_proj.weight.shape, generator=g_w, dtype=torch.float64)
    dW_l0_k = 1e-2 * torch.randn(model.blocks[0].k_proj.weight.shape, generator=g_w, dtype=torch.float64)

    unit_specs = {
        "L1.mlp.down_proj": [(model.blocks[1].down_proj, dW_l1_dn)],
        "L0.attn.v_proj": [(model.blocks[0].v_proj, dW_l0_v)],
        "L0.attn.k_proj": [(model.blocks[0].k_proj, dW_l0_k)],
        "L1.mlp.down_proj_2x": [(model.blocks[1].down_proj, 2.0 * dW_l1_dn)],
    }
    res = fisher_sens.score_module_fisher_1bwd(
        model, unit_specs, ids, kl_mask=kl_mask, n_probes=512, seed=42, accum_mode="coherent",
    )

    kl_ex_l1 = _exact_fp64_kl(model, ids, kl_mask, [(model.blocks[1].down_proj, dW_l1_dn)])
    kl_ex_l0v = _exact_fp64_kl(model, ids, kl_mask, [(model.blocks[0].v_proj, dW_l0_v)])
    kl_ex_l0k = _exact_fp64_kl(model, ids, kl_mask, [(model.blocks[0].k_proj, dW_l0_k)])

    f_l1 = res["units"]["L1.mlp.down_proj"]["macro_kl"]
    f_l0v = res["units"]["L0.attn.v_proj"]["macro_kl"]
    f_l0k = res["units"]["L0.attn.k_proj"]["macro_kl"]
    f_l1_2x = res["units"]["L1.mlp.down_proj_2x"]["macro_kl"]

    assert kl_ex_l1 > 1e-9 and kl_ex_l0v > 1e-9 and kl_ex_l0k > 1e-9
    assert abs(f_l1 / kl_ex_l1 - 1.0) < 0.10, f"L1 down_proj ratio={f_l1 / kl_ex_l1:.4f}"
    assert abs(f_l0v / kl_ex_l0v - 1.0) < 0.10, f"L0 v_proj KV-flow ratio={f_l0v / kl_ex_l0v:.4f}"
    assert abs(f_l0k / kl_ex_l0k - 1.0) < 0.10, f"L0 k_proj KV-flow ratio={f_l0k / kl_ex_l0k:.4f}"

    # Exact quadratic scaling: 2x perturbation == 4.000000x Fisher KL!
    assert abs(f_l1_2x / f_l1 - 4.0) < 1e-6, f"quadratic scaling ratio={f_l1_2x / f_l1:.8f}"

    # Pure prompt-only perturbation (ONLY prompt positions [0:S//2] perturbed via KV cache -> assistant positions!)
    prompt_only_mask_vec = torch.zeros((1, S, 1), dtype=torch.float64)
    prompt_only_mask_vec[:, : S // 2, :] = 1.0

    class _PromptOnlyVWrapper(nn.Module):
        def __init__(self, base: _SyntheticCausalLM):
            super().__init__()
            self.base = base
            self.v_delta_proj = nn.Linear(24, 24, bias=False).double()
            nn.init.zeros_(self.v_delta_proj.weight)

        def forward(self, tok_ids: torch.Tensor) -> torch.Tensor:
            x = self.base.emb(tok_ids)
            blk = self.base.blocks[0]
            B_i, S_i, D_i = x.shape
            h = blk.ln1(x)
            q = blk.q_proj(h).view(B_i, S_i, blk.n_heads, blk.head_dim).transpose(1, 2)
            k = blk.k_proj(h).view(B_i, S_i, blk.n_heads, blk.head_dim).transpose(1, 2)
            # Perturbation strictly on prompt positions [0:S//2] ONLY!
            v_raw = blk.v_proj(h) + self.v_delta_proj(h * prompt_only_mask_vec)
            v = v_raw.view(B_i, S_i, blk.n_heads, blk.head_dim).transpose(1, 2)
            att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(blk.head_dim)
            causal = torch.triu(torch.ones((S_i, S_i), dtype=torch.bool), diagonal=1)
            att = att.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
            ctx = torch.matmul(F.softmax(att, dim=-1), v).transpose(1, 2).contiguous().view(B_i, S_i, D_i)
            x = x + blk.o_proj(ctx)
            m = blk.ln2(x)
            x = x + blk.down_proj(F.silu(blk.gate_proj(m)) * blk.up_proj(m))
            x = self.base.blocks[1](x)
            return self.base.head(self.base.ln_f(x))

    wrap = _PromptOnlyVWrapper(model).eval()
    kl_ex_pv = _exact_fp64_kl(wrap, ids, kl_mask, [(wrap.v_delta_proj, dW_l0_v)])
    res_pv = fisher_sens.score_module_fisher_1bwd(
        wrap, {"prompt_only_v": [(wrap.v_delta_proj, dW_l0_v)]},
        ids, kl_mask=kl_mask, n_probes=512, seed=42, accum_mode="coherent",
    )
    f_pv = res_pv["units"]["prompt_only_v"]["macro_kl"]
    assert kl_ex_pv > 1e-9
    assert abs(f_pv / kl_ex_pv - 1.0) < 0.10, f"prompt-only KV-flow ratio={f_pv / kl_ex_pv:.4f}"

    # Empty-masked row contributes exact 0.0 (never falls back to unmasked!)
    empty_mask = torch.zeros((B, S), dtype=torch.bool)
    res_empty = fisher_sens.score_module_fisher_1bwd(
        model, {"L1.mlp.down_proj": [(model.blocks[1].down_proj, dW_l1_dn)]},
        ids, kl_mask=empty_mask, n_probes=16, seed=7, accum_mode="coherent",
    )
    assert res_empty["units"]["L1.mlp.down_proj"]["macro_kl"] == 0.0
    assert res_empty["units"]["L1.mlp.down_proj"]["total_scored_tokens"] == 0
    assert np.all(res_empty["units"]["L1.mlp.down_proj"]["a_signed"] == 0.0)

    # Mixed batch with 1 empty row: row 0 contributes exact 0.0, other rows match exact scored subset
    mixed_mask = kl_mask.clone()
    mixed_mask[0, :] = False
    res_mix = fisher_sens.score_module_fisher_1bwd(
        model, {"L1.mlp.down_proj": [(model.blocks[1].down_proj, dW_l1_dn)]},
        ids, kl_mask=mixed_mask, n_probes=16, seed=7, accum_mode="coherent",
    )
    assert np.all(res_mix["units"]["L1.mlp.down_proj"]["a_signed"][:, 0] == 0.0)
    assert res_mix["row_scored_tokens"][0] == 0.0


# ---------------------------------------------------------------------------------------------------- Test 2: Looped 3-pass transformer + planted control RED
def test_looped_3pass_signed_sum_then_square_and_naive_control_red():
    """Looped 3-pass transformer: signed-sum-then-square matches exact FP64 KL (<10% err)
    on BOTH constructive and destructive interference; naive square-then-sum fails sharply (RED control)."""
    torch.manual_seed(99)
    B, S, V, D = 3, 16, 24, 16
    ids = torch.randint(0, V, (B, S), dtype=torch.long)
    kl_mask = torch.ones((B, S), dtype=torch.bool)
    kl_mask[:, :4] = False

    def _naive_square_then_sum_kl(model: _SyntheticLoopedLM, dW: torch.Tensor, n_probes: int, seed: int) -> float:
        """Planted-fault naive baseline: squares each visit's inner product separately before summing."""
        scored_next, _ = fisher_sens.compute_next_token_masks(B, S, kl_mask=kl_mask)
        n_scored = float(scored_next.sum().item())
        visit_dots: list[list[torch.Tensor]] = [[] for _ in range(n_probes)]
        cur_p = [0]

        def _fh(_m, inp, out):
            dy = F.linear(inp[0].detach().double(), dW.double())
            def _bh(g):
                dot_r = (g.detach().double() * dy).sum(dim=(-1, -2))  # [B]
                visit_dots[cur_p[0]].append(dot_r)
            out.register_hook(_bh)

        h = model.shared_proj.register_forward_hook(_fh)
        try:
            with torch.enable_grad():
                logits = model(ids)
            v_probes = torch.zeros((n_probes, B, S, V), dtype=torch.float64)
            with torch.no_grad():
                for r in range(B):
                    pos = torch.nonzero(scored_next[r], as_tuple=False).squeeze(-1)
                    gen = torch.Generator().manual_seed((seed + 1009 * r) & 0x7FFFFFFF)
                    v_probes[:, r].index_copy_(1, pos, fisher_sens.sample_hutchinson_head_probe_v(
                        logits[r, pos], n_probes=n_probes, generator=gen,
                    ).double())
            for p_i in range(n_probes):
                cur_p[0] = p_i
                (logits * v_probes[p_i]).sum().backward(retain_graph=(p_i < n_probes - 1))
        finally:
            h.remove()
        # Naive WRONG formula: sum_v (a_v)^2 instead of (sum_v a_v)^2!
        tot = 0.0
        for p_i in range(n_probes):
            tot += sum(float((dv ** 2).sum().item()) for dv in visit_dots[p_i])
        return 0.5 * tot / (n_probes * n_scored)

    # Case A: Constructive interference (+1, +1, +1) with tiny base weight so visits are aligned!
    m_con = _SyntheticLoopedLM(vocab=V, d_model=D, pass_gains=(1.0, 1.0, 1.0)).double().eval()
    with torch.no_grad():
        m_con.shared_proj.weight.mul_(0.05)
    dW_con = 1e-2 * torch.randn_like(m_con.shared_proj.weight)
    kl_ex_con = _exact_fp64_kl(m_con, ids, kl_mask, [(m_con.shared_proj, dW_con)])
    res_con = fisher_sens.score_module_fisher_1bwd(
        m_con, {"shared": [(m_con.shared_proj, dW_con)]},
        ids, kl_mask=kl_mask, n_probes=512, seed=11, accum_mode="coherent",
    )
    f_con = res_con["units"]["shared"]["macro_kl"]
    naive_con = _naive_square_then_sum_kl(m_con, dW_con, n_probes=512, seed=11)
    assert res_con["units"]["shared"]["visits"] == 3
    assert abs(f_con / kl_ex_con - 1.0) < 0.10, f"looped constructive ratio={f_con / kl_ex_con:.4f}"
    # Planted control RED: naive square-then-sum underpredicts by ~3x!
    assert naive_con / kl_ex_con < 0.50, f"expected naive control to diverge on constructive interference, got {naive_con / kl_ex_con:.4f}"

    # Case B: Destructive interference (+1, -2, +1) -> net first-order sum strongly cancels!
    # Keep ||dW|| << ||W_base|| (1e-4 vs 0.15) so 2nd-order weight cross-terms are negligible vs Fisher.
    m_des = _SyntheticLoopedLM(vocab=V, d_model=D, pass_gains=(1.0, -2.0, 1.0)).double().eval()
    with torch.no_grad():
        m_des.shared_proj.weight.mul_(0.15)
    dW_des = 1e-4 * torch.randn_like(m_des.shared_proj.weight)
    kl_ex_des = _exact_fp64_kl(m_des, ids, kl_mask, [(m_des.shared_proj, dW_des)])
    res_des = fisher_sens.score_module_fisher_1bwd(
        m_des, {"shared": [(m_des.shared_proj, dW_des)]},
        ids, kl_mask=kl_mask, n_probes=512, seed=11, accum_mode="coherent",
    )
    f_des = res_des["units"]["shared"]["macro_kl"]
    naive_des = _naive_square_then_sum_kl(m_des, dW_des, n_probes=512, seed=11)
    assert abs(f_des / kl_ex_des - 1.0) < 0.10, f"looped destructive ratio={f_des / kl_ex_des:.4f}"
    # Planted control RED: naive square-then-sum massively overpredicts (>10x too high)!
    assert naive_des / kl_ex_des > 10.0, f"expected naive control to explode on destructive interference, got {naive_des / kl_ex_des:.4f}"


# ---------------------------------------------------------------------------------------------------- Test 3: EB shrinkage + Linear Macro-KL + Single-width scaling
def test_empirical_bayes_shrinkage_negative_clamping_and_linear_macro_kl():
    """EB shrinkage (k0=64): 0-hit == exact layer_mean; 10,000-hit keeps >99% direct Fisher;
    negative values/marginals clamped cleanly; Linear Macro-KL equalizes domain token skew."""
    s_raw = np.array([0.0, 10.0, 2.0, -3.5, 4.0], dtype=np.float64)
    hits = np.array([0, 10_000, 64, 100, 100], dtype=np.float64)
    s_eb, mu = fisher_sens.shrink_expert_fisher_eb(s_raw, hits, k0=64.0)

    # Active clamped scores are [10.0, 2.0, 0.0, 4.0] -> exact layer_mean = 4.0
    assert mu == pytest.approx(4.0, rel=1e-12)
    # 0-hit expert == exact layer mean!
    assert s_eb[0] == pytest.approx(mu, rel=1e-12)
    # 10,000-hit expert keeps > 99% of direct Fisher score (10000/10064 = 99.364% weight on 10.0)
    assert s_eb[1] > 0.99 * 10.0
    assert s_eb[1] == pytest.approx((10_000 * 10.0 + 64.0 * 4.0) / 10_064.0, rel=1e-12)
    # Equal hits=k0=64 gives exact 50/50 blend between raw and layer_mean
    assert s_eb[2] == pytest.approx(0.5 * 2.0 + 0.5 * 4.0, rel=1e-12)
    # Negative raw score clamped to 0 before shrinkage (never negative!)
    assert s_eb[3] >= 0.0 and s_eb[3] == pytest.approx((100.0 * 0.0 + 64.0 * 4.0) / 164.0, rel=1e-12)
    assert np.all(s_eb >= 0.0)

    # Power damping w_e proportional to s_eb ** 0.5 (per_expert_beta=0.5 prevents unseen-domain blowup!)
    w_half = fisher_sens.damp_expert_fisher_weights([1.0, 100.0], beta=0.5)
    w_lin = fisher_sens.damp_expert_fisher_weights([1.0, 100.0], beta=1.0)
    assert float(w_half.mean()) == pytest.approx(1.0, rel=1e-12)
    assert float(w_lin.mean()) == pytest.approx(1.0, rel=1e-12)
    assert (w_half[1] / w_half[0]) == pytest.approx(10.0, rel=1e-12)   # sqrt(100/1) = 10x
    assert (w_lin[1] / w_lin[0]) == pytest.approx(100.0, rel=1e-12)    # linear = 100x
    assert fisher_sens.DEFAULT_EXPERT_BETA == pytest.approx(0.5)

    # Negative marginal clamping on multi-width curve
    noisy = {"fq2": 0.05, "fq3": 0.08, "fq4": -0.01, "8": 0.0}
    clamped = fisher_sens.clamp_monotone_curve(noisy, fmt="2.0-dev")
    assert clamped["fq2"] == pytest.approx(0.05)
    assert clamped["fq3"] == pytest.approx(0.05)  # clamped down to fq2 -> non-negative marginal!
    assert clamped["fq4"] == 0.0                # negative clamped cleanly to 0.0

    # Per-workload equalized Linear Macro-KL vs raw token-pooled skew
    # Domain A has 1,000 tokens with KL=0.01; Domain B has 100 tokens with KL=0.05 -> macro=(0.01+0.05)/2=0.03
    vals_pr = np.array([
        [math.sqrt(2.0 * 0.01 * 1000.0), math.sqrt(2.0 * 0.05 * 100.0), 999.0],
    ], dtype=np.float64)
    row_toks = np.array([1000.0, 100.0, 0.0], dtype=np.float64)  # row 2 is empty-masked -> ignored!
    agg = fisher_sens.aggregate_linear_macro_kl(vals_pr, row_toks, ["dom_a", "dom_b", "dom_empty"])
    assert agg["macro_kl"] == pytest.approx(0.03, rel=1e-9)
    assert agg["per_domain"]["dom_a"] == pytest.approx(0.01, rel=1e-9)
    assert agg["per_domain"]["dom_b"] == pytest.approx(0.05, rel=1e-9)
    assert agg["per_domain"]["dom_empty"] == 0.0
    assert agg["pooled_kl"] == pytest.approx((10.0 + 5.0) / 1100.0, rel=1e-9)


def test_single_width_projection_codes_fitq20_exact_ratios():
    """fq3_eq single-width scaling projects all 15 FITQ 2.0-dev codes via exact codes_fitq20.json ratios."""
    kl_fq3 = 0.012345
    curve = fisher_sens.project_single_width_curve(kl_fq3, "fq3", fmt="2.0-dev")
    w_order = probe_math.width_order_for("2.0-dev")
    w_mse = probe_math.width_mse_map("2.0-dev")

    assert tuple(curve.keys()) == w_order
    assert len(curve) == len(w_order) >= 15  # all FITQ 2.0-dev trellis codes (fq0p5..fq6) + plain8 ("8")
    assert curve["fq3"] == pytest.approx(kl_fq3, rel=1e-7)
    for w in w_order:
        want = kl_fq3 * (w_mse[w] / w_mse["fq3"])
        assert curve[w] == pytest.approx(want, rel=1e-6, abs=1e-9), f"mismatch on {w}"
    # Strictly non-increasing with bitrate (0 negative marginals)
    vals = [curve[w] for w in w_order]
    assert all(vals[i] >= vals[i + 1] >= 0.0 for i in range(len(vals) - 1))


# ---------------------------------------------------------------------------------------------------- Test 4: End-to-end CPU MoE run + 2-shard merge parity
def test_end_to_end_cpu_moe_single_and_2shard_merge_parity(tmp_path: Path):
    """Real tiny Qwen3.5 MoE model on CPU: run_fisher_sensitivity single vs 2-shard CPU merge parity,
    schema fitq-sensitivity/2, and automap.generate integration (auto beta=0.0, direct_fisher vs route_energy)."""
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    moe_dir = _make_tiny_qwen35_moe_dir(tmp_path / "q35_moe", D=64, V=128, E=8)
    cal_dir = _make_calib_dir(tmp_path / "cal", n_rows=4, seq_len=16, vocab=128)

    r_single = fisher_sens.run_fisher_sensitivity(
        moe_dir, cal_dir, tmp_path / "fs_single",
        device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=7,
    )
    d_single = r_single["document"]
    assert d_single["schema"] == fisher_sens.FISHER_SENS_SCHEMA == "fitq-sensitivity/2"
    assert d_single["method"] == fisher_sens.FISHER_METHOD == "fisher_1bwd"
    assert d_single["ref_spec"] == "fq3_eq"
    assert d_single["within_layer_mode"] == "direct_fisher"
    assert d_single["expert_fisher"] is not None
    assert d_single["route_counts"] is not None
    assert d_single["routed_energy"] is not None
    assert "head" in d_single["units"]
    assert any(".experts." in u for u in d_single["units"])
    assert any(".experts." not in u and u != "head" for u in d_single["units"])

    # 2-shard CPU-staged merge must match single-process exact results!
    fisher_sens.run_fisher_sensitivity(
        moe_dir, cal_dir, tmp_path / "fs_sh0",
        device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=7, shard="0/2",
    )
    fisher_sens.run_fisher_sensitivity(
        moe_dir, cal_dir, tmp_path / "fs_sh1",
        device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=7, shard="1/2",
    )
    r_merged = fisher_sens.merge_fisher_shards([tmp_path / "fs_sh0", tmp_path / "fs_sh1"], tmp_path / "fs_merged")
    d_merged = r_merged["document"]
    assert d_merged["rows"] == d_single["rows"] == 4
    assert d_merged["route_counts"] == d_single["route_counts"]
    for uid, curve in d_single["units"].items():
        for w, v in curve.items():
            assert d_merged["units"][uid][w] == pytest.approx(v, rel=1e-5, abs=1e-7), f"shard mismatch {uid}[{w}]"
    for kind in ("gate_up", "down"):
        for ls, vec in d_single["expert_fisher"][kind].items():
            assert d_merged["expert_fisher"][kind][ls] == pytest.approx(vec, rel=1e-5, abs=1e-7)

    # automap.generate integration: beta=0.0 auto-enforced, max_expert_codes=3 respected, direct_fisher vs route_energy!
    gen_df = automap.generate(
        moe_dir, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=tmp_path / "fs_single",
    )
    assert gen_df["summary"]["sensitivity_method"] == "fisher_1bwd"
    assert gen_df["summary"]["within_layer_mode"] == "direct_fisher"
    assert gen_df["summary"]["depth_rebalance_beta"] == 0.0
    assert gen_df["summary"]["depth_rebalance_layers"] == 0
    assert gen_df["summary"]["max_expert_codes_per_layer"] == 3
    assert gen_df["summary"]["expert_codes_per_layer_max"] <= 3

    gen_re = automap.generate(
        moe_dir, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=tmp_path / "fs_single",
        within_layer_mode="route_energy",
    )
    assert gen_re["summary"]["within_layer_mode"] == "route_energy"
    assert gen_re["summary"]["depth_rebalance_beta"] == 0.0


# ---------------------------------------------------------------------------------------------------- Test 5: automap auto beta=0.0 on 10-layer MoE + 3-preset matrix + 1.0 untouched
def test_automap_auto_beta_zero_and_locked_3_preset_matrix(tmp_path: Path, monkeypatch):
    """Verifies auto beta=0.0 vs legacy beta=1.2, all 3 FITQ 2.0-dev presets (fast=128x2,
    balanced=128x4, max=256x4), orthogonal --max-expert-codes 3, multi-GPU sharding, and FITQ 1.0 untouched."""
    moe_dir = _make_stub_moe_headers(tmp_path / "moe_10l", n_layers=10, n_experts=16)
    dense_dir = _make_stub_dense_headers(tmp_path / "dense_4l", n_layers=4)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    out = tmp_path / "out"

    # 1. Synthetic 10-layer MoE sensitivity JSON: Fisher auto-sets beta=0.0, legacy keeps beta=1.2!
    info_m = automap.inspect_model(moe_dir, fmt="2.0-dev")
    units_sens = {
        u.uid: fisher_sens.project_single_width_curve(0.02 * (1.0 + 0.1 * max(0, u.layer)), "fq3", fmt="2.0-dev")
        for u in info_m["units"]
    }
    rc = {"dom0": {str(l): [10 + e for e in range(16)] for l in range(10)}}
    ef = {
        "mode": "incoherent", "eb_k0": 64.0,
        "gate_up": {str(l): [float(1 + (e % 4)) for e in range(16)] for l in range(10)},
        "down": {str(l): [float(1 + ((e + 1) % 4)) for e in range(16)] for l in range(10)},
    }
    s_fisher = tmp_path / "s_fisher"
    s_fisher.mkdir()
    (s_fisher / "sensitivity.json").write_text(json.dumps({
        "format": "fitq-sensitivity/2", "schema": "fitq-sensitivity/2",
        "fitq_format": "2.0-dev", "method": "fisher_1bwd", "within_layer_mode": "direct_fisher",
        "units": units_sens, "route_counts": rc, "expert_fisher": ef,
    }), encoding="utf-8")

    s_legacy = tmp_path / "s_legacy"
    s_legacy.mkdir()
    (s_legacy / "sensitivity.json").write_text(json.dumps({
        "format": "fitq-sensitivity/1", "fitq_format": "2.0-dev",
        "units": units_sens, "route_counts": rc,
    }), encoding="utf-8")

    g_f = automap.generate(moe_dir, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=s_fisher)
    g_l = automap.generate(moe_dir, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=s_legacy)
    assert g_f["summary"]["depth_rebalance_beta"] == 0.0
    assert g_f["summary"]["depth_rebalance_layers"] == 0
    assert g_f["summary"]["max_expert_codes_per_layer"] == 3
    assert g_f["summary"]["expert_codes_per_layer_max"] <= 3
    assert g_l["summary"]["depth_rebalance_beta"] == pytest.approx(1.2)
    assert g_l["summary"]["depth_rebalance_layers"] == 10

    # Verify load_expert_fisher_weights applies per_expert_beta=0.5 damping by default
    w_loaded = fisher_stage.load_expert_fisher_weights(s_fisher, 16)
    assert w_loaded is not None
    # ef["gate_up"]["0"] has values cycling [1, 2, 3, 4] -> sqrt ratio (4/1)^0.5 == 2.0 (NOT 4.0!)
    v0 = w_loaded["gate_up"][0]
    assert (v0[3] / v0[0]) == pytest.approx(2.0, rel=1e-9)
    w_loaded_lin = fisher_stage.load_expert_fisher_weights(s_fisher, 16, beta=1.0)
    assert w_loaded_lin is not None
    assert (w_loaded_lin["gate_up"][0][3] / w_loaded_lin["gate_up"][0][0]) == pytest.approx(4.0, rel=1e-9)

    # 2. Locked 3-Preset Matrix on FITQ 2.0-dev: MoE defaults to 1-bwd Fisher; pure Dense defaults to structural fast alloc
    def _plan(mdir: Path, *extra: str) -> dict:
        return fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(mdir), str(out), "--bpw", "3.2", "--device", "cpu", "--dry-run", *extra,
        ]))

    # Standard MoE: fused 1-bwd Fisher+H_out across default (256x4) and --fast-conversion (128x2), both 2-sided + 1x beams
    p_fast = _plan(moe_dir, "--fast-conversion", "--calib", str(cdir))
    st_f = {s["name"]: s for s in p_fast["stages"]}
    assert p_fast["fast_conversion"] is True
    assert p_fast["starts"] == 1
    assert p_fast["sensitivity_method"] == "fisher"
    assert st_f["sensitivity"]["module"] == "fitq.budget.fisher_sens"
    av_f = st_f["sensitivity"]["argv"]
    assert av_f[av_f.index("--max-rows") + 1] == "128"
    assert av_f[av_f.index("--probes") + 1] == "2"
    assert "--emit-hout" in av_f
    assert "plan_map" in st_f and "hout" not in st_f
    assert st_f["convert"]["argv"][st_f["convert"]["argv"].index("--rounding") + 1] == "twosided"
    assert "--hout" in st_f["convert"]["argv"]
    assert "--effort" not in st_f["convert"]["argv"]

    p_bal = _plan(moe_dir, "--calib", str(cdir))
    st_b = {s["name"]: s for s in p_bal["stages"]}
    assert p_bal["fast_conversion"] is False
    assert "alloc_mode" not in p_bal
    assert p_bal["sensitivity_method"] == "fisher"
    assert p_bal.get("expert_safe_floor") is True
    assert st_b["sensitivity"]["module"] == "fitq.budget.fisher_sens"
    av_b = st_b["sensitivity"]["argv"]
    assert av_b[av_b.index("--max-rows") + 1] == "256"
    assert av_b[av_b.index("--probes") + 1] == "4"
    assert "--emit-hout" in av_b
    assert "plan_map" in st_b and "hout" not in st_b
    assert st_b["convert"]["argv"][st_b["convert"]["argv"].index("--rounding") + 1] == "twosided"
    assert "--hout" in st_b["convert"]["argv"]
    assert "--effort" not in st_b["convert"]["argv"]

    # Pure Dense: default auto uses fast structural allocation (0 s sensitivity), while explicit --sensitivity-method fisher fuses H_out
    p_d_auto = _plan(dense_dir, "--calib", str(cdir))
    st_da = {s["name"]: s for s in p_d_auto["stages"]}
    assert p_d_auto["sensitivity_method"] == "fast"
    assert "sensitivity" not in st_da and "plan_map" not in st_da and "hout" in st_da
    assert not p_d_auto.get("expert_safe_floor")

    p_d_fish = _plan(dense_dir, "--sensitivity-method", "fisher", "--calib", str(cdir))
    st_df = {s["name"]: s for s in p_d_fish["stages"]}
    assert p_d_fish["sensitivity_method"] == "fisher"
    assert st_df["sensitivity"]["module"] == "fitq.budget.fisher_sens"
    assert "--emit-hout" in st_df["sensitivity"]["argv"]
    assert "plan_map" in st_df and "hout" not in st_df

    # --max-expert-codes stays orthogonal to --fast-conversion
    for extra_fc in ((), ("--fast-conversion",)):
        p_k2 = _plan(moe_dir, *extra_fc, "--max-expert-codes", "2", "--calib", str(cdir))
        pm_cfg = next(s for s in p_k2["stages"] if s["name"] == "plan_map")["config"]
        assert p_k2["max_expert_codes_per_layer"] == 2
        assert pm_cfg["max_expert_codes_per_layer"] == 2

    # Multi-GPU row sharding plan emits shard_merge on fitq.budget.fisher_sens (no clean_cache needed)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    p_mg = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(moe_dir), str(out), "--bpw", "3.2",
        "--calib", str(cdir), "--gpus", "0,1", "--dry-run",
    ]))
    s_mg = next(s for s in p_mg["stages"] if s["name"] == "sensitivity")
    assert s_mg["module"] == "fitq.budget.fisher_sens"
    assert s_mg["multi_gpu"]["mode"] == "shard_merge"
    assert len(s_mg["multi_gpu"]["shards"]) == 2
    assert "--shard" in s_mg["multi_gpu"]["shards"][0]["argv"]
    assert "--merge" in s_mg["multi_gpu"]["merge_argv"]


def test_aggregate_linear_macro_kl_outlier_winsorization():
    """Per-domain median outlier cap stops 1-3 extreme coherent-sum rows from hijacking a layer
    while leaving clean normal distributions and sparse units intact."""
    # 1. Clean domain (16 rows, max/median = 4x < 10x cap) -> 0 clipped, exact uncapped parity
    toks_clean = np.full(16, 100.0, dtype=np.float64)
    kl_clean = np.linspace(0.0005, 0.0020, 16, dtype=np.float64)
    vals_clean = np.sqrt(2.0 * kl_clean * toks_clean)[None, :]
    doms_clean = ["chat"] * 16
    agg_clean = fisher_sens.aggregate_linear_macro_kl(vals_clean, toks_clean, doms_clean)
    agg_clean_raw = fisher_sens.aggregate_linear_macro_kl(
        vals_clean, toks_clean, doms_clean, row_outlier_median_cap=None,
    )
    assert agg_clean["n_clipped_rows"] == 0
    assert agg_clean["macro_kl"] == pytest.approx(agg_clean_raw["macro_kl"], rel=1e-12)

    # 2. Planted 1000x rogue row (15 normal rows @ 0.001, 1 rogue row @ 1.0)
    kl_rogue = np.full(16, 0.001, dtype=np.float64)
    kl_rogue[7] = 1.0  # 1000x median
    vals_rogue = np.sqrt(2.0 * kl_rogue * toks_clean)[None, :]
    agg_cap = fisher_sens.aggregate_linear_macro_kl(vals_rogue, toks_clean, doms_clean)
    agg_uncap = fisher_sens.aggregate_linear_macro_kl(
        vals_rogue, toks_clean, doms_clean, row_outlier_median_cap=None,
    )
    assert agg_cap["n_clipped_rows"] == 1
    assert agg_uncap["macro_kl"] > 0.06  # uncapped explodes ~63x
    # Capped at 10x median (0.010): (15*0.001 + 0.010)/16 = 0.0015625
    assert agg_cap["macro_kl"] == pytest.approx((15.0 * 0.001 + 0.010) / 16.0, rel=1e-9)
    assert agg_cap["pooled_kl"] == pytest.approx(agg_cap["macro_kl"], rel=1e-9)

    # 3. Sparse unit (>50% zero rows): falls back to non-zero median, never zeroes out valid rows
    kl_sparse = np.array([0.0] * 10 + [0.002, 0.002, 0.002, 0.002, 0.002, 2.0], dtype=np.float64)
    vals_sparse = np.sqrt(2.0 * kl_sparse * toks_clean)[None, :]
    agg_sp = fisher_sens.aggregate_linear_macro_kl(vals_sparse, toks_clean, doms_clean)
    assert agg_sp["n_clipped_rows"] == 1
    # Non-zero median is 0.002 -> cap is 0.020 -> (5*0.002 + 0.020)/16 = 0.001875
    assert agg_sp["macro_kl"] == pytest.approx((5.0 * 0.002 + 0.020) / 16.0, rel=1e-9)


