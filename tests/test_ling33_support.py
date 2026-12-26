# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 Flash family adapter tests: CSA sparse indexer parity, config/tensor contract, and E2E convert+verify."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from fitq import eval as fq_eval
from fitq import verify as fq_verify
from fitq.budget import automap, fisher_sens
from fitq.convert import driver as fq_driver
from fitq.convert import settings as fq_settings
from fitq.convert.capture import HessianHooks
from fitq.convert.families import load_arch
from fitq.convert.families.ling3 import BailingCSAIndexer, LingArch, LingLayer, MLA, _layer_types
from fitq.convert.roles import UnknownRole
from fitq.format import codes as fq_codes
from fitq.format.container import read as fq_read


# ----------------------------------------------------------------------------------------------------
# Upstream modeling_bailing_moe_v3_3.py reference equations (independent oracle)
# ----------------------------------------------------------------------------------------------------
def _ref_rotary_cos_sin(seq_len: int, rotary_dim: int, theta: float, dtype: torch.dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.int64).float() / rotary_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _ref_apply_rope_interleave(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    pairs = x.reshape(*x.shape[:-1], half, 2)
    x_even, x_odd = pairs.unbind(dim=-1)
    c = cos[..., :half]
    s = sin[..., :half]
    return torch.stack((x_even * c - x_odd * s, x_odd * c + x_even * s), dim=-1).flatten(-2)


def _ref_apply_rope_split(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_ref_rotate_half(x) * sin)


def _ref_csa_indexer_mask(idx: BailingCSAIndexer, x: torch.Tensor, q_lora: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Reference BailingCSAIndexer.forward from modeling_bailing_moe_v3_3.py."""
    bsz, seq_len = x.shape[:2]
    r = idx.ratio
    rd = idx.rotary_dim
    positions = torch.arange(seq_len, device=x.device)
    visible = (positions[None, :] <= positions[:, None]).expand(bsz, -1, -1)
    if seq_len < (idx.budget + 1) * r:
        return visible

    def _idx_rot(t, c, s):
        rot, rest = t[..., :rd], t[..., rd:]
        if idx.interleave:
            rot = _ref_apply_rope_interleave(rot, c, s)
        else:
            rot = _ref_apply_rope_split(rot, c, s)
        return torch.cat((rot, rest), dim=-1)

    q_raw = idx.wq_b(q_lora).view(bsz, seq_len, idx.heads, idx.dim).transpose(1, 2)
    queries = _idx_rot(q_raw, cos[None, None], sin[None, None])
    weights = idx.weights_proj(x).float()

    raw_k = idx.wk(x)
    raw_g = idx.wk_gate(x) if idx.wk_gate is not None else None
    selected = visible.clone()
    count = seq_len // r
    stop = count * r
    for b in range(bsz):
        blocks_k = raw_k[b, :stop].view(count, r, idx.dim)
        if idx.wk_gate is None:
            pooled = blocks_k.float().mean(dim=1)
        else:
            logits = raw_g[b, :stop].view(count, r, idx.dim).float() + idx.wk_gate_ape.float()
            pooled = (blocks_k.float() * logits.softmax(dim=1)).sum(dim=1)
        keys = idx.k_norm(pooled.to(raw_k.dtype))
        keys = _idx_rot(keys[None, None], cos[:stop:r][None, None], sin[:stop:r][None, None])[0, 0]

        scores = torch.einsum("hqd,kd->qhk", queries[b].float(), keys.float())
        scores = (scores.relu() * weights[b, :, :, None]).sum(1)
        tokens = visible[b, :, :stop].reshape(seq_len, count, r)
        complete = tokens.all(-1)
        scores.masked_fill_(~complete, -torch.inf)
        top = scores.topk(idx.budget, dim=-1).indices
        keep = (~complete).scatter(1, top, True)
        selected[b, :, :stop] = (tokens & keep[..., None]).flatten(1)
    return selected


def _ref_kda(a, x: torch.Tensor, c) -> torch.Tensor:
    h, d = c.num_attention_heads, c.head_dim
    ksize = c.short_conv_kernel_size

    def proj(name):
        z = getattr(a, name + "_proj")(x)
        w = getattr(a, name + "_conv1d").weight[:, 0]
        windows = F.pad(z, (0, 0, ksize - 1, 0)).unfold(1, ksize, 1)
        return F.silu((windows * w).sum(-1)).view(*x.shape[:2], h, d)

    q, k, v = map(proj, "qkv")
    q, k = (t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt() for t in (q, k))
    f = (a.f_proj(x) + a.dt_bias).view_as(q)
    decay = torch.exp(c.kda_lower_bound * torch.sigmoid(f * a.A_log.exp()[:, None]))
    beta = a.b_proj(x).sigmoid()
    state = x.new_zeros(x.size(0), h, d, d)
    out = []
    for t in range(x.size(1)):
        state = state * decay[:, t, :, None, :]
        pred = torch.einsum("bhvk,bhk->bhv", state, k[:, t])
        diff = (v[:, t] - pred) * beta[:, t, :, None]
        state = state + torch.einsum("bhv,bhk->bhvk", diff, k[:, t])
        out.append(torch.einsum("bhvk,bhk->bhv", state, q[:, t]) / math.sqrt(d))
    y = F.rms_norm(torch.stack(out, 1), (d,), a.o_norm.weight, c.rms_norm_eps)
    return a.o_proj(y.flatten(2) * a.g_proj(x).sigmoid())


def _ref_mla_csa(a: MLA, x: torch.Tensor, c, *, force_dense: bool = False) -> torch.Tensor:
    bsz, seq_len, _ = x.shape
    h = c.num_attention_heads
    cos, sin = _ref_rotary_cos_sin(seq_len, c.qk_rope_head_dim, c.rope_theta, x.dtype)

    q_lora = a.q_a_layernorm(a.q_a_proj(x))
    q_states = a.q_b_proj(q_lora).view(bsz, seq_len, h, -1).transpose(1, 2)
    q_pass, q_rot = q_states.split((c.qk_nope_head_dim, c.qk_rope_head_dim), dim=-1)

    compressed_kv = a.kv_a_proj_with_mqa(x)
    k_pass, k_rot = compressed_kv.split((c.kv_lora_rank, c.qk_rope_head_dim), dim=-1)
    latent = a.kv_a_layernorm(k_pass)
    k_rot = k_rot.view(bsz, 1, seq_len, c.qk_rope_head_dim)

    if getattr(c, "rope_interleave", True):
        q_rot = _ref_apply_rope_interleave(q_rot, cos[None, None], sin[None, None])
        k_rot = _ref_apply_rope_interleave(k_rot, cos[None, None], sin[None, None])
    else:
        q_rot = _ref_apply_rope_split(q_rot, cos[None, None], sin[None, None])
        k_rot = _ref_apply_rope_split(k_rot, cos[None, None], sin[None, None])

    q_abs = torch.einsum("bhqd,hdr->bhqr", q_pass, a.w_kc)
    query = torch.cat((q_abs, q_rot), dim=-1)
    key = torch.cat((latent.unsqueeze(1), k_rot), dim=-1)
    values = latent.unsqueeze(1)
    if force_dense:
        pos = torch.arange(seq_len, device=x.device)
        keep = (pos[None, :] <= pos[:, None]).expand(bsz, -1, -1)
    else:
        with torch.no_grad():
            keep = _ref_csa_indexer_mask(a.indexer, x, q_lora, cos, sin)
    scaling = (c.qk_nope_head_dim + c.qk_rope_head_dim) ** -0.5
    logits = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scaling
    logits = logits.masked_fill(~keep[:, None], torch.finfo(logits.dtype).min)
    attn_w = logits.softmax(-1).masked_fill(~keep[:, None], 0).to(query.dtype)
    context = torch.matmul(attn_w, values)
    attn_out = torch.einsum("bhqr,hrd->bqhd", context, a.w_vc)
    gate = F.sigmoid(a.g_proj(x).float()).to(x.dtype)
    attn_out = attn_out * gate[:, :, :, None]
    return a.dense(attn_out.reshape(bsz, seq_len, -1))


def _ref_moe(m, x: torch.Tensor, c, layer_idx: int) -> torch.Tensor:
    e_lim = (c.expert_swiglu_limit_list[layer_idx] or None) if c.expert_swiglu_limit_list else None
    s_lim = (c.share_expert_swiglu_limit_list[layer_idx] or None) if c.share_expert_swiglu_limit_list else None
    scores = F.linear(x.float(), m.gate.weight.float()).sigmoid()
    routed = scores + m.gate.expert_bias.float()
    gscores = routed.view(*x.shape[:2], c.n_group, -1).topk(2, dim=-1)[0].sum(-1)
    gidx = gscores.topk(c.topk_group, dim=-1).indices
    gmask = torch.zeros_like(gscores, dtype=torch.bool).scatter(-1, gidx, True)
    smask = gmask.unsqueeze(-1).expand(*x.shape[:2], c.n_group, c.num_experts // c.n_group).reshape(*x.shape[:2], -1)
    top_idx = routed.masked_fill(~smask, -torch.inf).topk(c.num_experts_per_tok, dim=-1).indices
    top_w = scores.gather(-1, top_idx)
    if c.num_experts_per_tok > 1:
        top_w = top_w / (top_w.sum(-1, keepdim=True) + 1e-20)
    top_w = top_w * c.routed_scaling_factor

    def ff(g, u, d, lim):
        gate = F.silu(g)
        if lim is not None:
            gate = gate.clamp(max=lim)
            u = u.clamp(-lim, lim)
        return F.linear(gate * u, d)

    sh = m.shared_experts
    out = ff(sh.gate_proj(x), sh.up_proj(x), sh.down_proj.weight, s_lim)
    flat_x = x.reshape(-1, x.shape[-1])
    flat_idx = top_idx.reshape(-1, c.num_experts_per_tok)
    flat_w = top_w.reshape(-1, c.num_experts_per_tok)
    routed_out = torch.zeros_like(flat_x)
    for e in range(c.num_experts):
        mask = flat_idx == e
        if not mask.any():
            continue
        tok_ids, slot_ids = mask.nonzero(as_tuple=True)
        g, u = F.linear(flat_x[tok_ids], m.experts.gate_up_proj[e]).chunk(2, dim=-1)
        y_e = ff(g, u, m.experts.down_proj[e], e_lim)
        routed_out.index_add_(0, tok_ids, y_e * flat_w[tok_ids, slot_ids, None].to(y_e.dtype))
    return out + routed_out.view_as(x)


# ----------------------------------------------------------------------------------------------------
# Tiny synthetic Ling-3.3 checkpoint builder
# ----------------------------------------------------------------------------------------------------
def _tiny_ling33_config(**overrides) -> SimpleNamespace:
    base = dict(
        model_type="bailing_hybrid",
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-6,
        layer_group_size=[1, 1, 1, 0],
        short_conv_kernel_size=4,
        no_kda_lora=True,
        kda_safe_gate=True,
        kda_lower_bound=-5.0,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=64,
        qk_head_dim=64,
        rope_theta=20000000,
        rope_interleave=True,
        max_position_embeddings=1048576,
        gated_attention_proj_granularity_type="head_wise",
        first_k_dense_replace=1,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        num_shared_experts=1,
        num_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=2.5,
        score_function="sigmoid",
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        norm_topk_prob=True,
        router_dtype="fp32",
        moe_router_enable_expert_bias=True,
        expert_swiglu_limit_list=[0, 0, 0, 0.25],
        share_expert_swiglu_limit_list=[0, 0, 0, 0.25],
        index_n_heads=4,
        index_head_dim=64,
        index_topk=8,
        index_compress_ratio=4,
        index_weighted_pooling=True,
        index_k_norm_type="LayerNorm",
        index_k_norm_eps=1e-6,
        indexer_rope_interleave=True,
        num_nextn_predict_layers=0,
        mtp_loss_scaling_factor=0,
        use_attention_residual=False,
        use_latent_moe=False,
        use_power_adaptive_activation=False,
        use_interleaved_frame_timestamp=True,
        mrope_section=[4, 6, 6],
        use_qkv_bias=False,
        use_bias=False,
        hidden_act="silu",
        tie_word_embeddings=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _write_tiny_ling33_model(
    path: Path,
    *,
    seed: int = 19,
    with_vision: bool = True,
    with_tokenizer: bool = True,
    dtype: torch.dtype = torch.float32,
    **cfg_overrides,
) -> tuple[Path, SimpleNamespace, dict[str, torch.Tensor]]:
    c = _tiny_ling33_config(**cfg_overrides)
    path.mkdir(parents=True, exist_ok=True)
    full_cfg = {
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": vars(c),
    }
    (path / "config.json").write_text(json.dumps(full_cfg, indent=2), encoding="utf-8")
    if with_tokenizer:
        (path / "tokenizer.json").write_text(
            json.dumps({"version": "1.0", "vocab_size": c.vocab_size}), encoding="utf-8"
        )
        (path / "tokenizer_config.json").write_text(
            json.dumps({"eos_token": "<|role_end|>"}), encoding="utf-8"
        )
        (path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    rng = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {
        "model.norm.weight": torch.ones(c.hidden_size, dtype=dtype),
        "model.word_embeddings.weight": (torch.randn(c.vocab_size, c.hidden_size, generator=rng) / 12).to(dtype),
        "lm_head.weight": (torch.randn(c.vocab_size, c.hidden_size, generator=rng) / 12).to(dtype),
    }
    if with_vision:
        tensors["model.visual.patch_embed.proj.weight"] = (
            torch.randn(32, 3, 2, 2, 2, generator=rng) / 12
        ).to(dtype)
        tensors["model.visual.patch_embed.proj.bias"] = torch.zeros(32, dtype=dtype)
        tensors["model.visual.blocks.0.attn.qkv.weight"] = (torch.randn(96, 32, generator=rng) / 12).to(dtype)
        tensors["model.visual.blocks.0.attn.qkv.bias"] = torch.zeros(96, dtype=dtype)
        tensors["linear_proj.0.weight"] = (torch.randn(c.hidden_size, 32, generator=rng) / 12).to(dtype)
        tensors["linear_proj.0.bias"] = torch.zeros(c.hidden_size, dtype=dtype)

    fp32_leaves = {"A_log", "dt_bias", "expert_bias"}
    for i in range(c.num_hidden_layers):
        prefix = f"model.layers.{i}."
        with torch.device("meta"):
            layer = LingLayer(c, i)
        for name, p in layer.named_parameters():
            w = torch.randn(p.shape, generator=rng) / 12
            if "norm" in name and name.endswith(".weight"):
                w = w * 0.25 + 1.0
            elif "norm" in name and name.endswith(".bias"):
                w = w * 0.1
            is_fp32 = name.rsplit(".", 1)[-1] in fp32_leaves or name == "mlp.gate.weight"
            t_dt = torch.float32 if is_fp32 else dtype
            if name.startswith("mlp.experts."):
                for e, expert in enumerate(w):
                    if name.endswith("gate_up_proj"):
                        gate, up = expert.chunk(2)
                        tensors[prefix + f"mlp.experts.{e}.gate_proj.weight"] = gate.to(t_dt).contiguous()
                        tensors[prefix + f"mlp.experts.{e}.up_proj.weight"] = up.to(t_dt).contiguous()
                    else:
                        tensors[prefix + f"mlp.experts.{e}.down_proj.weight"] = expert.to(t_dt).contiguous()
            else:
                tensors[prefix + name] = w.to(t_dt).contiguous()

    save_file(tensors, str(path / "model.safetensors"))
    return path, c, tensors


# ----------------------------------------------------------------------------------------------------
# 1. Exact FP32 Forward & Backward Numerical Oracle Parity (seq_len > index_topk AND <= index_topk)
# ----------------------------------------------------------------------------------------------------
def test_ling33_layer_forward_backward_parity_with_sparse_indexer(tmp_path: Path):
    """Verify FP32 forward & backward parity of LingLayer (KDA + MLA/CSA + clamped MoE) vs upstream equations."""
    model_dir, c, _ = _write_tiny_ling33_model(
        tmp_path / "ling33_oracle",
        layer_group_size=[1, 1, 0, 0],
        first_k_dense_replace=1,
        index_compress_ratio=4,
        index_topk=8,  # budget = 2 blocks; sparse eviction activates for S >= (2 + 1) * 4 = 12
        expert_swiglu_limit_list=[0, 0, 0, 0.25],
        share_expert_swiglu_limit_list=[0, 0, 0, 0.25],
    )
    arch = load_arch(model_dir, device="cpu", dtype=torch.float32)
    assert isinstance(arch, LingArch)
    assert arch.layer_types == ["kda", "kda", "mla", "mla"]
    assert not arch.has_mtp

    # Sequence length 22 > (budget + 1) * ratio = 12, and 22 % 4 == 2 so BOTH:
    #   - complete-block sparse top-k eviction executes, AND
    #   - trailing incomplete block + trailing < r remainder tokens are exercised!
    ids_long = torch.randint(0, c.vocab_size, (2, 22), generator=torch.Generator().manual_seed(3), dtype=torch.int64)
    x_long = arch.embed(ids_long).requires_grad_()
    actual = ref = x_long
    max_iso_err = 0.0
    max_chained_err = 0.0
    for i in range(c.num_hidden_layers):
        layer = arch.build_layer(i)
        x_in = actual.detach()
        actual = arch.run_layer(layer, i, actual)

        # 1. Per-layer isolated parity (identical input into LingLayer vs upstream equations)
        with torch.no_grad():
            ai_iso = layer.input_layernorm(x_in)
            if arch.layer_types[i] == "kda":
                y_iso = x_in + _ref_kda(layer.attention, ai_iso, c)
            else:
                y_iso = x_in + _ref_mla_csa(layer.attention, ai_iso, c, force_dense=False)
            mi_iso = layer.post_attention_layernorm(y_iso)
            y_iso = y_iso + (layer.mlp(mi_iso) if i < c.first_k_dense_replace else _ref_moe(layer.mlp, mi_iso, c, i))
            iso_err = float((actual.detach() - y_iso).abs().max())
            max_iso_err = max(max_iso_err, iso_err)
            assert iso_err < 1e-5, f"Layer {i} ({arch.layer_types[i]}): isolated max_abs_diff={iso_err:.3e} >= 1e-5"

        # 2. Full 4-layer chained parity (forward + backward autograd graph)
        attn_in = layer.input_layernorm(ref)
        if arch.layer_types[i] == "kda":
            ref = ref + _ref_kda(layer.attention, attn_in, c)
        else:
            sparse_ref = _ref_mla_csa(layer.attention, attn_in, c, force_dense=False)
            dense_ref = _ref_mla_csa(layer.attention, attn_in, c, force_dense=True)
            # Non-vacuous check: sparse top-k selection actually evicted blocks on S=22!
            assert float((sparse_ref - dense_ref).detach().abs().max()) > 1e-3, (
                f"Layer {i}: sparse CSA output did not differ from dense causal attention"
            )
            ref = ref + sparse_ref
        mlp_in = layer.post_attention_layernorm(ref)
        ref = ref + (layer.mlp(mlp_in) if i < c.first_k_dense_replace else _ref_moe(layer.mlp, mlp_in, c, i))
        chained_err = float((actual - ref).detach().abs().max())
        max_chained_err = max(max_chained_err, chained_err)
        assert chained_err < 2e-5, f"Layer {i} ({arch.layer_types[i]}): chained max_abs_diff={chained_err:.3e} >= 2e-5"

    # Backward gradient parity through all 4 layers (KDA + sparse absorbed MLA + clamped MoE)
    da, dr = (torch.autograd.grad(y.square().mean(), x_long)[0] for y in (actual, ref))
    grad_err = float((da - dr).detach().abs().max())
    assert grad_err < 1e-5, f"Backward input grad max_abs_diff={grad_err:.3e} >= 1e-5"
    assert max_iso_err < 1e-5 and max_chained_err < 2e-5

    # Short sequence (S=8 <= index_topk=8): dense causal path also matches bit-tightly AND all linears execute!
    ids_short = ids_long[:, :8]
    x_short = arch.embed(ids_short)
    mla_layer = arch.build_layer(3)
    hooks = HessianHooks(mla_layer)
    try:
        y_short = arch.run_layer(mla_layer, 3, x_short)
        hooks.reset_call()
    finally:
        hooks.remove()
    lin_names = {n for n, m in mla_layer.named_modules() if isinstance(m, torch.nn.Linear)}
    assert lin_names == set(hooks.leader.keys()), (
        f"Short sequence skipped linears: {sorted(lin_names - set(hooks.leader))}"
    )
    # Verify engine_groups input sharing: q_a_proj and kv_a_proj_with_mqa share one leader
    assert hooks.leader["attention.kv_a_proj_with_mqa"] == hooks.leader["attention.q_a_proj"]
    ref_short = x_short + _ref_mla_csa(mla_layer.attention, mla_layer.input_layernorm(x_short), c, force_dense=True)
    ref_short = ref_short + _ref_moe(mla_layer.mlp, mla_layer.post_attention_layernorm(ref_short), c, 3)
    assert float((y_short - ref_short).abs().max()) < 1e-5


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("k_norm_type", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("idx_interleave", [True, False])
def test_ling33_csa_indexer_config_variants(tmp_path: Path, weighted: bool, k_norm_type: str, idx_interleave: bool):
    """Verify BailingCSAIndexer variants (mean vs weighted pooling, LayerNorm vs RMSNorm, interleaved vs split RoPE)."""
    model_dir, c, _ = _write_tiny_ling33_model(
        tmp_path / f"var_{weighted}_{k_norm_type}_{idx_interleave}",
        num_hidden_layers=1,
        layer_group_size=[0],
        first_k_dense_replace=1,
        index_compress_ratio=4,
        index_topk=8,
        index_weighted_pooling=weighted,
        index_k_norm_type=k_norm_type,
        indexer_rope_interleave=idx_interleave,
        rope_interleave=idx_interleave,
        expert_swiglu_limit_list=[0],
        share_expert_swiglu_limit_list=[0],
    )
    arch = load_arch(model_dir, device="cpu", dtype=torch.float32)
    layer = arch.build_layer(0)
    x = torch.randn(2, 21, c.hidden_size, generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        actual = layer.attention(x)
        ref = _ref_mla_csa(layer.attention, x, c, force_dense=False)
    err = float((actual - ref).abs().max())
    assert err < 1e-5, f"variant mismatch max_abs_diff={err:.3e}"


# ----------------------------------------------------------------------------------------------------
# 2. Real Ling-3.3-flash Config & Tensor-Name Contract + Ling-3.2 Regression Check
# ----------------------------------------------------------------------------------------------------
def _real_ling33_text_config() -> dict:
    lgs = [0 if (i + 1) % 8 == 0 else 1 for i in range(72)]
    sw_lim = [0] * 64 + [10] * 8
    return {
        "model_type": "bailing_hybrid",
        "num_hidden_layers": 72,
        "hidden_size": 4096,
        "intermediate_size": 10240,
        "first_k_dense_replace": 4,
        "max_position_embeddings": 1048576,
        "moe_intermediate_size": 1280,
        "moe_shared_expert_intermediate_size": 1280,
        "num_shared_experts": 1,
        "num_experts": 512,
        "num_experts_per_tok": 8,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "head_dim": 128,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "qk_head_dim": 192,
        "v_head_dim": 128,
        "rope_theta": 20000000,
        "rope_interleave": True,
        "rms_norm_eps": 1e-6,
        "vocab_size": 157184,
        "router_dtype": "fp32",
        "moe_router_enable_expert_bias": True,
        "routed_scaling_factor": 2.5,
        "n_group": 8,
        "topk_group": 4,
        "score_function": "sigmoid",
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "layer_group_size": lgs,
        "short_conv_kernel_size": 4,
        "gated_attention_proj_granularity_type": "head_wise",
        "no_kda_lora": True,
        "kda_safe_gate": True,
        "kda_lower_bound": -5.0,
        "use_attention_residual": False,
        "use_latent_moe": False,
        "use_power_adaptive_activation": False,
        "expert_swiglu_limit_list": sw_lim,
        "share_expert_swiglu_limit_list": sw_lim,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_compress_ratio": 4,
        "index_weighted_pooling": True,
        "index_k_norm_type": "LayerNorm",
        "index_k_norm_eps": 1e-6,
        "indexer_rope_interleave": True,
        "num_nextn_predict_layers": 0,
        "mtp_loss_scaling_factor": 0,
        "use_interleaved_frame_timestamp": True,
        "mrope_section": [8, 12, 12],
        "rope_scaling": None,
    }


def test_ling33_real_config_and_tensor_contract():
    """Verify full 72-layer Ling-3.3-flash config, layer_types, KV bytes, and every tensor role classification."""
    tc = _real_ling33_text_config()
    cfg = {"model_type": "bailing_moe_v3_vl", "text_config": tc}
    st = fq_settings.for_config(cfg)
    assert st.name == "ling3"

    ltypes = _layer_types(SimpleNamespace(**tc))
    assert len(ltypes) == 72
    assert ltypes.count("kda") == 63
    assert ltypes.count("mla") == 9
    assert [i for i, t in enumerate(ltypes) if t == "mla"] == [7, 15, 23, 31, 39, 47, 55, 63, 71]
    # 9 MLA layers * ((512 + 64) * 2 + 128 * 2 // 4) = 9 * 1216 = 10944
    assert st.kv_bytes_per_token(tc) == 10944

    # Exact tensor contract for KDA (layer 0 dense + layer 4 MoE), MLA+CSA (layer 7), and vision/ends
    expected_roles = {
        # KDA layer 0 (dense)
        "model.layers.0.attention.q_proj.weight": ("linear_attn", "packed"),
        "model.layers.0.attention.k_proj.weight": ("linear_attn", "packed"),
        "model.layers.0.attention.v_proj.weight": ("linear_attn", "packed"),
        "model.layers.0.attention.o_proj.weight": ("linear_attn", "packed"),
        "model.layers.0.attention.b_proj.weight": ("linear_gate", "exact"),
        "model.layers.0.attention.f_proj.weight": ("linear_gate", "exact"),
        "model.layers.0.attention.g_proj.weight": ("linear_gate", "exact"),
        "model.layers.0.attention.q_conv1d.weight": ("exact_misc", "exact"),
        "model.layers.0.attention.k_conv1d.weight": ("exact_misc", "exact"),
        "model.layers.0.attention.v_conv1d.weight": ("exact_misc", "exact"),
        "model.layers.0.attention.A_log": ("exact_misc", "exact"),
        "model.layers.0.attention.dt_bias": ("exact_misc", "exact"),
        "model.layers.0.attention.o_norm.weight": ("norms", "exact"),
        "model.layers.0.mlp.gate_proj.weight": ("mlp", "packed"),
        "model.layers.0.mlp.up_proj.weight": ("mlp", "packed"),
        "model.layers.0.mlp.down_proj.weight": ("mlp", "packed"),
        "model.layers.0.input_layernorm.weight": ("norms", "exact"),
        "model.layers.0.post_attention_layernorm.weight": ("norms", "exact"),
        # MLA + CSA layer 7 (MoE)
        "model.layers.7.attention.q_a_proj.weight": ("attn", "packed"),
        "model.layers.7.attention.q_b_proj.weight": ("attn", "packed"),
        "model.layers.7.attention.kv_a_proj_with_mqa.weight": ("attn", "packed"),
        "model.layers.7.attention.dense.weight": ("attn", "packed"),
        "model.layers.7.attention.g_proj.weight": ("linear_gate", "exact"),
        "model.layers.7.attention.w_kc": ("exact_misc", "exact"),
        "model.layers.7.attention.w_vc": ("exact_misc", "exact"),
        "model.layers.7.attention.indexer.wq_b.weight": ("exact_misc", "exact"),
        "model.layers.7.attention.indexer.wk.weight": ("exact_misc", "exact"),
        "model.layers.7.attention.indexer.wk_gate.weight": ("exact_misc", "exact"),
        "model.layers.7.attention.indexer.wk_gate_ape": ("exact_misc", "exact"),
        "model.layers.7.attention.indexer.weights_proj.weight": ("exact_misc", "exact"),
        "model.layers.7.attention.indexer.k_norm.weight": ("norms", "exact"),
        "model.layers.7.attention.indexer.k_norm.bias": ("norms", "exact"),
        "model.layers.7.attention.q_a_layernorm.weight": ("norms", "exact"),
        "model.layers.7.attention.kv_a_layernorm.weight": ("norms", "exact"),
        "model.layers.7.mlp.gate.weight": ("router", "exact"),
        "model.layers.7.mlp.gate.expert_bias": ("router", "exact"),
        "model.layers.7.mlp.shared_experts.gate_proj.weight": ("shared", "packed"),
        "model.layers.7.mlp.shared_experts.up_proj.weight": ("shared", "packed"),
        "model.layers.7.mlp.shared_experts.down_proj.weight": ("shared", "packed"),
        "model.layers.7.mlp.experts.0.gate_proj.weight": ("experts", "packed"),
        "model.layers.7.mlp.experts.511.down_proj.weight": ("experts", "packed"),
        # Ends & vision tower
        "model.word_embeddings.weight": ("embedding", "int8row"),
        "model.norm.weight": ("norms", "exact"),
        "lm_head.weight": ("head", "plain8"),
        "model.visual.patch_embed.proj.weight": ("vision", "exact"),
        "model.visual.blocks.26.mlp.linear_fc2.bias": ("vision", "exact"),
        "model.visual.merger.norm.weight": ("vision", "exact"),
        "linear_proj.0.weight": ("vision", "exact"),
        "linear_proj.2.bias": ("vision", "exact"),
    }
    for name, want in expected_roles.items():
        assert st.classify(name) == want, f"{name}: got {st.classify(name)}, expected {want}"

    with pytest.raises(UnknownRole):
        st.classify("model.layers.7.attention.indexer.unexpected_proj.weight")


def test_ling32_backward_compat_contract():
    """Verify scalar layer_group_size=8 + layer-72 MTP + kv_b_proj remain 100% backward compatible."""
    tc32 = _real_ling33_text_config()
    tc32["layer_group_size"] = 8
    tc32["num_nextn_predict_layers"] = 1
    for k in (
        "index_n_heads", "index_head_dim", "index_topk", "index_compress_ratio",
        "index_weighted_pooling", "index_k_norm_type", "index_k_norm_eps", "indexer_rope_interleave",
    ):
        tc32.pop(k, None)

    st = fq_settings.for_config({"model_type": "bailing_moe_v3_vl", "text_config": tc32})
    assert st.name == "ling3"
    ltypes = _layer_types(SimpleNamespace(**tc32))
    assert ltypes.count("kda") == 63 and [i for i, t in enumerate(ltypes) if t == "mla"] == [7, 15, 23, 31, 39, 47, 55, 63, 71]
    # (72 // 8 + 1) * (512 + 64) * 2 = 10 * 1152 = 11520
    assert st.kv_bytes_per_token(tc32) == 11520
    assert st.classify("model.layers.7.attention.kv_b_proj.weight") == ("attn", "packed")
    assert st.classify("model.layers.72.eh_proj.weight") == ("mtp", "packed")
    assert st.classify("model.layers.72.attention.kv_b_proj.weight") == ("mtp", "packed")
    assert st.classify("model.layers.72.mlp.experts.0.gate_proj.weight") == ("mtp_experts", "packed")


def test_ling33_invalid_config_guards(tmp_path: Path):
    """Fail-closed validation on malformed layer_group_size, CSA params, or unsupported Ling 3.x variants."""
    bad_cases = [
        ({"layer_group_size": [1, 0]}, "layer_group_size list"),
        ({"layer_group_size": [1, 1, 2, 0]}, "layer_group_size list"),
        ({"index_topk": 7, "index_compress_ratio": 4}, "multiple of index_compress_ratio"),
        ({"use_attention_residual": True}, "Unsupported Ling 3.x"),
        ({"use_latent_moe": True}, "Unsupported Ling 3.x"),
        ({"use_power_adaptive_activation": True}, "Unsupported Ling 3.x"),
    ]
    for idx, (overrides, match) in enumerate(bad_cases):
        p = tmp_path / f"bad_{idx}"
        _write_tiny_ling33_model(p, seed=21 + idx, with_vision=False, with_tokenizer=False)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        cfg["text_config"].update(overrides)
        (p / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_arch(p, device="cpu", dtype=torch.float32)


# ----------------------------------------------------------------------------------------------------
# 3. End-to-End Tiny Checkpoint: fitq budget + fitq convert + fitq verify + fitq eval
# ----------------------------------------------------------------------------------------------------
def test_ling33_budget_convert_verify_e2e(tmp_path: Path):
    """Full CPU pipeline: inspect_model + automap + fisher_sens + hout + convert + verify + eval."""
    model_dir, c, src_tensors = _write_tiny_ling33_model(
        tmp_path / "ling33_tiny",
        seed=31,
        dtype=torch.bfloat16,
        layer_group_size=[1, 1, 1, 0],
        first_k_dense_replace=1,
        index_compress_ratio=4,
        index_topk=8,
        expert_swiglu_limit_list=[0, 0, 0, 10],
        share_expert_swiglu_limit_list=[0, 0, 0, 10],
    )

    # Stage 1: fitq budget (inspect_model + automap + fisher_sens)
    info = automap.inspect_model(model_dir)
    assert info["model_settings"] == "ling3"
    assert info["n_layers"] == 4
    assert info["is_moe"] is True
    assert info["has_mtp"] is False
    assert info["has_vision"] is True
    unit_keys = {k for u in info["units"] for k in u.keys}
    # Indexer, w_kc/w_vc, b_proj, g_proj, f_proj must NEVER become quantized allocation units
    for untouchable in (
        "model.layers.3.attention.indexer.wq_b",
        "model.layers.3.attention.indexer.wk",
        "model.layers.3.attention.indexer.wk_gate",
        "model.layers.3.attention.indexer.weights_proj",
        "model.layers.3.attention.w_kc",
        "model.layers.3.attention.w_vc",
        "model.layers.0.attention.b_proj",
        "model.layers.0.attention.f_proj",
        "model.layers.0.attention.g_proj",
        "model.layers.3.attention.g_proj",
    ):
        assert untouchable not in unit_keys, f"{untouchable} must stay exact, not an AllocUnit"

    am = automap.generate(model_dir, bpw=4.0)
    assert am["width_map"]
    assert am["summary"]["has_mtp"] is False

    # Calibration sequences with seq_len=16 > (budget + 1) * ratio = 12 so CSA top-k eviction executes during convert!
    ids = torch.randint(0, c.vocab_size, (2, 16), generator=torch.Generator().manual_seed(7), dtype=torch.int64)
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    torch.save(ids, calib_dir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (calib_dir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1",
        "text_id": f"ling33_{sha[:12]}",
        "rows": 2,
        "base_rows": 2,
        "seq_len": 16,
        "files": {"tokens.pt": {"rows": 2, "seq_len": 16, "ids_sha256": sha}},
    }), encoding="utf-8")

    sens_dir = tmp_path / "sens"
    sens_res = fisher_sens.run_fisher_sensitivity(
        model_dir, calib_dir, sens_dir,
        device="cpu", max_rows=2, max_tokens=16, n_probes=2,
    )
    assert (sens_dir / "sensitivity.json").is_file()
    units_sens = sens_res["document"]["units"]
    assert units_sens and all(math.isfinite(float(v)) for curve in units_sens.values() for v in curve.values())

    # Stage 1b: hout.build (dense + routed experts H_out backward through KDA + MLA/CSA + clamped MoE)
    from fitq.convert import hout as fq_hout

    arch_hout = load_arch(model_dir, device="cpu", dtype=torch.float32)
    text_meta = {"text_id": f"ling33_{sha[:12]}", "rows": 2, "seq_len": 16, "ids_sha256": sha}
    hout_dir = tmp_path / "hout"
    fq_hout.build(arch_hout, ids, hout_dir, seed=0, text=text_meta, experts="loop", log=lambda *_: None)
    assert (hout_dir / "manifest.json").is_file()

    # Stage 2: fitq convert (real driver.main on CPU)
    out_dir = tmp_path / "ling33_fitq"
    work_dir = tmp_path / "ling33_work"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    argv = [
        "--model", str(model_dir),
        "--text", str(calib_dir),
        "--bits", "4",
        "--format", "2.0-dev",
        "--starts", "1",
        "--out", str(out_dir),
        "--work", str(work_dir),
        "--device", dev,
        "--calib-bs", "2",
        "--write-procs", "1",
        "--threads", "2",
        "--allow-lowbit",
        "--protect", "off",
        "--coverage", "none",
        "--vision", "exact",
    ]
    if dev == "cpu":
        # Exercise full driver.main + assembly + verify without a GPU trellis encoder.
        argv += [
            "--role-code", "attn=plain8",
            "--role-code", "linear_attn=plain8",
            "--role-code", "mlp=plain8",
            "--role-code", "shared=plain8",
            "--role-code", "experts=plain8",
        ]
    prev_snap = fq_codes.SNAPSHOT
    try:
        fq_driver.main(argv)
    finally:
        fq_codes.set_snapshot(prev_snap)

    assert (out_dir / "fitq_manifest.json").is_file()

    # Stage 3: fitq verify (full payload checksum + conformance check)
    vrep = fq_verify.verify_target(out_dir, check_payloads=True, require_folder_files=True)
    assert vrep["ok"] is True, f"fitq verify failed: {vrep}"

    # Verify manifest kinds + bit-exact preservation of ALL indexer, w_kc/w_vc, b_proj/g_proj/f_proj, and vision weights
    hx = fq_read(out_dir)
    shard_tensors: dict[str, torch.Tensor] = {}
    for sf in sorted(out_dir.glob("*.safetensors")):
        shard_tensors.update(load_file(str(sf)))

    exact_must_preserve = [
        "model.layers.3.attention.indexer.wq_b.weight",
        "model.layers.3.attention.indexer.wk.weight",
        "model.layers.3.attention.indexer.wk_gate.weight",
        "model.layers.3.attention.indexer.wk_gate_ape",
        "model.layers.3.attention.indexer.weights_proj.weight",
        "model.layers.3.attention.indexer.k_norm.weight",
        "model.layers.3.attention.indexer.k_norm.bias",
        "model.layers.3.attention.w_kc",
        "model.layers.3.attention.w_vc",
        "model.layers.0.attention.b_proj.weight",
        "model.layers.0.attention.f_proj.weight",
        "model.layers.0.attention.g_proj.weight",
        "model.layers.3.attention.g_proj.weight",
        "model.visual.patch_embed.proj.weight",
        "linear_proj.0.weight",
    ]
    for name in exact_must_preserve:
        assert name in hx.tensors, f"Missing exact tensor {name} in output manifest"
        assert hx.tensors[name]["kind"] == "exact", f"{name} was quantized ({hx.tensors[name]['kind']}), expected exact"
        part_key = hx.tensors[name]["parts"]["data"]
        assert torch.equal(shard_tensors[part_key], src_tensors[name]), f"{name} bytes changed during conversion"

    quant_kind = "plain8" if dev == "cpu" else "packed"
    for quant_name in (
        "model.layers.0.attention.q_proj.weight",
        "model.layers.0.attention.o_proj.weight",
        "model.layers.3.attention.q_a_proj.weight",
        "model.layers.3.attention.q_b_proj.weight",
        "model.layers.3.attention.kv_a_proj_with_mqa.weight",
        "model.layers.3.attention.dense.weight",
        "model.layers.3.mlp.shared_experts.down_proj.weight",
    ):
        assert hx.tensors[quant_name]["kind"] == quant_kind, (
            f"Expected {quant_name} kind={quant_kind}, got {hx.tensors[quant_name]['kind']}"
        )

    # Stage 4: fitq eval sanity check against original synthetic checkpoint
    ev = fq_eval.evaluate_checkpoint(
        model_dir, out_dir, [str(calib_dir)],
        rows=2, seq_len=16, batch_size=2,
        activation="a16", device="cpu", dtype="fp32", quiet=True,
    )
    assert math.isfinite(float(ev["metrics"]["kl_mean"])) and float(ev["metrics"]["kl_mean"]) >= 0.0
    assert int(ev["tensors_applied"]) > 0


def test_ling33_fp8_source_checkpoint_inspect_and_load(tmp_path: Path):
    """Verify FP8 block-scaled Ling-3.3 checkpoint (F8_E4M3 + weight_scale_inv + modules_to_not_convert) loads cleanly."""
    model_dir, c, src_tensors = _write_tiny_ling33_model(
        tmp_path / "ling33_fp8",
        seed=43,
        dtype=torch.bfloat16,
        layer_group_size=[1, 0],
        num_hidden_layers=2,
        first_k_dense_replace=1,
        index_compress_ratio=4,
        index_topk=8,
        expert_swiglu_limit_list=[0, 10],
        share_expert_swiglu_limit_list=[0, 10],
    )
    # Quantize linear weights outside modules_to_not_convert to block-128 F8_E4M3 + F32 weight_scale_inv
    fp8_tensors: dict[str, torch.Tensor] = {}
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    not_fp8 = ("indexer.", ".w_kc", ".w_vc", ".b_proj.", "layers.1.attention.g_proj.", ".mlp.gate.",
               "word_embeddings", "lm_head", "norm", "conv1d", "A_log", "dt_bias", "visual.", "linear_proj.")
    for k, v in src_tensors.items():
        if v.ndim == 2 and k.endswith(".weight") and not any(tok in k for tok in not_fp8):
            r, col = v.shape
            br, bc = 64, 64
            sr, sc = (r + br - 1) // br, (col + bc - 1) // bc
            vf = v.float()
            scales = torch.empty((sr, sc), dtype=torch.float32)
            q = torch.empty((r, col), dtype=torch.float8_e4m3fn)
            for ri in range(sr):
                r0, r1 = ri * br, min(r, (ri + 1) * br)
                for ci in range(sc):
                    c0, c1 = ci * bc, min(col, (ci + 1) * bc)
                    blk = vf[r0:r1, c0:c1]
                    s = max(float(blk.abs().max()) / fp8_max, 1e-6)
                    scales[ri, ci] = s
                    q[r0:r1, c0:c1] = (blk / s).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            fp8_tensors[k] = q.contiguous()
            fp8_tensors[k + "_scale_inv"] = scales.contiguous()
        else:
            fp8_tensors[k] = v
    save_file(fp8_tensors, str(model_dir / "model.safetensors"))
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [64, 64],
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    info = automap.inspect_model(model_dir)
    assert info["model_settings"] == "ling3"
    assert info["has_mtp"] is False
    arch = load_arch(model_dir, device="cpu", dtype=torch.float32)
    x = arch.embed(torch.arange(24).view(2, 12))
    for i in range(2):
        layer = arch.build_layer(i)
        x = arch.run_layer(layer, i, x)
        assert torch.isfinite(x).all()
