# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Nanbeige4.3-3B looped transformer plugin tests: profile, independent-reference FP64 parity,
rope_scaling, loop_loss_weights consistency, attention_bias, two-loop H_in / H_out accumulation,
real looped_hybrid_sens, planted-fault controls, conversion, verify, and eval."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from fitq.budget.fisher_stage import is_looped_architecture
from fitq.budget.inspect_model import inspect_model
from fitq.budget import looped_hybrid_sens
from fitq.convert import cli_args, hout, settings
from fitq.convert.capture import HessianHooks, merge_results
from fitq.convert.families import load_arch
from fitq.convert.families.nanbeige_loop import NanbeigeLoopArch, NanbeigeRotaryEmbedding
from fitq.convert.roles import UnknownRole
from fitq.convert.runner import arch_schedule_info, has_history_arch
from fitq.convert.sources import ids_sha256

LAYERS = 3
NUM_LOOPS = 2
HIDDEN = 64
INTER = 128
HEADS = 6
KV_HEADS = 2
HEAD_DIM = 16
VOCAB = 128
ROWS = 2
LENGTH = 24


# ----------------------------------------------------------------------------------------------------
# Independent PyTorch reference (zero shared layer/norm/rotary code with nanbeige_loop.py)
# ----------------------------------------------------------------------------------------------------
class _IndepRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.to(torch.float32)
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(orig_dtype) * self.weight


def _indep_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    base: float,
    max_pos: int,
    rope_scaling: dict | None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    eff_base = float(base)
    if rope_scaling:
        stype = rope_scaling.get("rope_type") or rope_scaling.get("type") or "default"
        if stype == "linear":
            pos = pos / float(rope_scaling["factor"])
        elif stype == "dynamic":
            factor = float(rope_scaling["factor"])
            if seq_len > max_pos:
                eff_base = eff_base * ((factor * seq_len / max_pos) - (factor - 1.0)) ** (head_dim / (head_dim - 2))
        elif stype != "default":
            raise ValueError(f"unsupported reference rope_scaling type: {stype!r}")
    inv_freq = 1.0 / (eff_base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    angles = torch.outer(pos, inv_freq)  # [S, D/2]
    emb = torch.cat((angles, angles), dim=-1)  # [S, D]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _indep_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [S, D]
    half = x.shape[-1] // 2
    x_first = x[..., :half]
    x_second = x[..., half:]
    c = cos[None, None, :, :half]
    s = sin[None, None, :, :half]
    return torch.cat((x_first * c - x_second * s, x_second * c + x_first * s), dim=-1)


class _IndepAttention(nn.Module):
    """Independent GQA causal attention using explicit matmul + mask + softmax (not SDPA)."""

    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.n_rep = self.num_heads // self.num_kv_heads
        bias = bool(cfg.attention_bias)
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=bias)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, slen, _ = x.shape
        q = self.q_proj(x).reshape(bsz, slen, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).reshape(bsz, slen, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape(bsz, slen, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)

        q = _indep_apply_rope(q, cos, sin)
        k = _indep_apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if slen > 1:
            causal = torch.triu(torch.ones(slen, slen, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal[None, None, :, :], float("-inf"))
        attn_dtype = torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
        probs = torch.softmax(scores.to(attn_dtype), dim=-1).to(q.dtype)
        out = torch.matmul(probs, v).permute(0, 2, 1, 3).reshape(bsz, slen, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _IndepMLP(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _IndepDecoderLayer(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.self_attn = _IndepAttention(cfg)
        self.mlp = _IndepMLP(cfg)
        self.input_layernorm = _IndepRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = _IndepRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _ReferenceNanbeigeModel(nn.Module):
    """Independent pure-PyTorch reference matching upstream NanbeigeModel + NanbeigeForCausalLM."""

    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([_IndepDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = _IndepRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward_hidden(self, input_ids: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        cos, sin = _indep_rope_cos_sin(
            h.shape[1],
            self.cfg.head_dim,
            self.cfg.rope_theta,
            self.cfg.max_position_embeddings,
            self.cfg.rope_scaling,
            h.device,
            h.dtype,
        )
        for _ in range(self.cfg.num_loops):
            for layer in self.layers:
                h = layer(h, cos, sin)
            if not self.cfg.skip_loop_final_norm:
                h = self.norm(h)
        if self.cfg.skip_loop_final_norm:
            h = self.norm(h)
        return h

    def forward(self, input_ids: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids=input_ids, inputs_embeds=inputs_embeds))


def _make_model(
    path: Path,
    *,
    num_loops: int = NUM_LOOPS,
    loop_loss_weights: list[float] | None = None,
    skip_loop_final_norm: bool = False,
    attention_bias: bool = False,
    rope_scaling: dict | None = None,
    max_position_embeddings: int = 524288,
    dtype: torch.dtype = torch.float32,
) -> SimpleNamespace:
    cfg_dict = {
        "architectures": ["NanbeigeForCausalLM"],
        "attention_bias": attention_bias,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "kv_channels": HEAD_DIM,
        "loop_loss_weights": [] if loop_loss_weights is None else list(loop_loss_weights),
        "max_position_embeddings": max_position_embeddings,
        "model_type": "nanbeige",
        "num_attention_heads": HEADS,
        "num_hidden_layers": LAYERS,
        "num_key_value_heads": KV_HEADS,
        "num_loops": num_loops,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-5,
        "rope_scaling": rope_scaling,
        "rope_theta": 120000000,
        "skip_loop_final_norm": skip_loop_final_norm,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16" if dtype == torch.bfloat16 else "float32",
        "vocab_size": VOCAB,
    }
    cfg = SimpleNamespace(**cfg_dict)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        ref = _ReferenceNanbeigeModel(cfg).eval().requires_grad_(False)
        for name, p in ref.named_parameters():
            if p.dim() > 1:
                p.normal_(0.0, 0.08)
            elif name.endswith(".bias"):
                p.normal_(0.0, 0.05)
            else:
                p.uniform_(0.7, 1.3)

    tensors = {}
    for name, w in ref.state_dict().items():
        ckpt_name = name if name == "lm_head.weight" else f"model.{name}"
        tensors[ckpt_name] = w.to(dtype).clone()

    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    (path / "tokenizer.json").write_text(json.dumps({"version": "1.0", "vocab_size": VOCAB}), encoding="utf-8")
    (path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
    return SimpleNamespace(path=path, ref=ref, cfg=cfg_dict)


def _calib_dir(path: Path, ids: torch.Tensor) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(ids, path / "tokens.pt")
    meta = dict(rows=ids.shape[0], seq_len=ids.shape[1], ids_sha256=ids_sha256(ids))
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "fitq-calib-ingest/1",
                "text_id": "nanbeige_loop_test",
                "base_rows": ids.shape[0],
                "files": {"tokens.pt": meta},
                **meta,
            }
        ),
        encoding="utf-8",
    )
    return dict(text_id="nanbeige_loop_test", **meta)


def _run_trunk(arch: NanbeigeLoopArch, ids: torch.Tensor, start: torch.Tensor | None = None) -> torch.Tensor:
    x = arch.embed(ids) if start is None else start
    for a, (l, _) in enumerate(arch.schedule):
        x = arch.run_layer(arch.build_layer(l), l, x, app=a)
    return x


def test_profile_classification_kv_and_carry_spec():
    real_cfg = {
        "model_type": "nanbeige",
        "num_hidden_layers": 22,
        "num_loops": 2,
        "loop_loss_weights": [],
        "hidden_size": 3072,
        "intermediate_size": 10752,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 166144,
        "tie_word_embeddings": False,
        "skip_loop_final_norm": False,
    }
    st = settings.for_config(real_cfg)
    assert st.name == "nanbeige43_3b"
    assert st.arch["code_path"] == "nanbeige_loop"

    for name, expected in (
        ("model.layers.0.self_attn.q_proj.weight", ("attn", "packed")),
        ("model.layers.21.self_attn.o_proj.weight", ("attn", "packed")),
        ("model.layers.0.self_attn.q_proj.bias", ("exact_misc", "exact")),
        ("model.layers.0.self_attn.k_proj.bias", ("exact_misc", "exact")),
        ("model.layers.0.self_attn.v_proj.bias", ("exact_misc", "exact")),
        ("model.layers.0.self_attn.o_proj.bias", ("exact_misc", "exact")),
        ("model.layers.5.mlp.gate_proj.weight", ("mlp", "packed")),
        ("model.layers.5.mlp.down_proj.weight", ("mlp", "packed")),
        ("model.layers.5.input_layernorm.weight", ("norms", "exact")),
        ("model.layers.5.post_attention_layernorm.weight", ("norms", "exact")),
        ("model.norm.weight", ("norms", "exact")),
        ("model.embed_tokens.weight", ("embedding", "int8row")),
        ("lm_head.weight", ("head", "plain8")),
    ):
        assert st.classify(name) == expected

    # Planted-fault RED controls: unrecognized weight or bias name MUST fail loudly
    with pytest.raises(UnknownRole):
        st.classify("model.layers.0.self_attn.mystery_proj.weight")
    with pytest.raises(UnknownRole):
        st.classify("model.layers.0.self_attn.mystery_proj.bias")

    spec = settings.compute_carry_spec(real_cfg, st, 22)
    assert spec.loop_passes == {l: 2 for l in range(22)}
    assert spec.n_apps == 44
    assert spec.carry_mult == 1
    assert st.kv_bytes_per_token(real_cfg) == st.memory["kv_bytes_per_token_check"]["bytes"] == 180224

    # Fallback KV formula when optional head_dim / num_key_value_heads are omitted
    minimal_cfg = {
        "model_type": "nanbeige",
        "num_hidden_layers": 4,
        "num_loops": 2,
        "hidden_size": 256,
        "num_attention_heads": 8,
    }
    assert st.kv_bytes_per_token(minimal_cfg) == 4 * 2 * 2 * 8 * 32 * 2


def test_rope_scaling_variants_and_loud_refusals(tmp_path: Path):
    pos = torch.arange(LENGTH).unsqueeze(0)

    # {"rope_type": "default"} and {"type": "default"} must not crash on missing "factor"
    base_rot = NanbeigeRotaryEmbedding(HEAD_DIM, max_position_embeddings=16, base=10000.0, rope_scaling=None)
    cos_none, sin_none = base_rot(pos, torch.float64)
    for rs in ({"rope_type": "default"}, {"type": "default"}, {}):
        rot = NanbeigeRotaryEmbedding(HEAD_DIM, max_position_embeddings=16, base=10000.0, rope_scaling=rs)
        c, s = rot(pos, torch.float64)
        torch.testing.assert_close(c, cos_none, rtol=0.0, atol=0.0)
        torch.testing.assert_close(s, sin_none, rtol=0.0, atol=0.0)

    # Linear and dynamic scaling must support both "rope_type" and "type" and match independent FP64 reference
    for rs in (
        {"rope_type": "linear", "factor": 2.0},
        {"type": "linear", "factor": 2.0},
        {"rope_type": "dynamic", "factor": 2.0},
        {"type": "dynamic", "factor": 2.0},
    ):
        rot = NanbeigeRotaryEmbedding(HEAD_DIM, max_position_embeddings=8, base=10000.0, rope_scaling=rs)
        got_c, got_s = rot(pos, torch.float64)
        want_c, want_s = _indep_rope_cos_sin(LENGTH, HEAD_DIM, 10000.0, 8, rs, torch.device("cpu"), torch.float64)
        torch.testing.assert_close(got_c, want_c.unsqueeze(0), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(got_s, want_s.unsqueeze(0), rtol=1e-12, atol=1e-12)
        # Confirm scaling actually changed frequencies relative to unscaled RoPE
        assert (got_c - cos_none).abs().max() > 1e-2

    # End-to-end FP64 forward parity with dynamic scaling triggered (max_pos=8 < LENGTH=24)
    model = _make_model(
        tmp_path / "dyn_model",
        num_loops=2,
        rope_scaling={"rope_type": "dynamic", "factor": 2.0},
        max_position_embeddings=8,
        dtype=torch.float64,
    )
    ids = torch.randint(0, VOCAB, (ROWS, LENGTH), generator=torch.Generator().manual_seed(31))
    arch = load_arch(model.path, device="cpu", dtype=torch.float64)
    got = arch.final(_run_trunk(arch, ids))
    want = model.ref.double().forward_hidden(ids)
    torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-11)

    # Autocast safety: FP32 trig math must be preserved under bfloat16 autocast (matching upstream)
    c_ref_bf16, s_ref_bf16 = base_rot(pos, torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        c_ac_bf16, s_ac_bf16 = base_rot(pos, torch.bfloat16)
    torch.testing.assert_close(c_ac_bf16, c_ref_bf16, rtol=0.0, atol=0.0)
    torch.testing.assert_close(s_ac_bf16, s_ref_bf16, rtol=0.0, atol=0.0)

    # Unsupported / malformed rope_scaling MUST raise ValueError loudly
    for bad_rs in (
        {"rope_type": "yarn", "factor": 4.0},
        {"type": "llama3", "factor": 8.0},
        {"rope_type": "longrope", "factor": 4.0},
        {"rope_type": "linear"},
        {"rope_type": "linear", "factor": 0.5},
        {"rope_type": "linear", "type": "dynamic", "factor": 2.0},
        {"factor": 2.0},
    ):
        with pytest.raises(ValueError):
            NanbeigeRotaryEmbedding(HEAD_DIM, max_position_embeddings=16, base=10000.0, rope_scaling=bad_rs)


def test_loop_loss_weights_and_num_loops_consistency(tmp_path: Path):
    base = {
        "model_type": "nanbeige",
        "num_hidden_layers": LAYERS,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
    }
    st = settings.for_config(base)

    # Consistent: num_loops == len(loop_loss_weights) + 1 -> adapter, carry spec, KV, and is_looped all agree
    ok_model = _make_model(tmp_path / "ok_lw", num_loops=2, loop_loss_weights=[0.5], dtype=torch.float32)
    spec = settings.compute_carry_spec(ok_model.cfg, st, LAYERS)
    assert spec.loop_passes == {l: 2 for l in range(LAYERS)}
    assert spec.n_apps == LAYERS * 2
    assert is_looped_architecture(None, st=st, model_dir=ok_model.path) is True
    assert st.kv_bytes_per_token(ok_model.cfg) == LAYERS * 2 * 2 * KV_HEADS * HEAD_DIM * 2
    arch = load_arch(ok_model.path, device="cpu", dtype=torch.float32)
    assert arch.num_loops == 2

    # Disagreement or missing num_loops with non-empty loop_loss_weights MUST fail loudly everywhere
    for tag, bad_patch in (
        ("mismatch_1", {"num_loops": 1, "loop_loss_weights": [0.5]}),
        ("mismatch_3", {"num_loops": 2, "loop_loss_weights": [0.3, 0.7]}),
        ("missing_num_loops", {"num_loops": None, "loop_loss_weights": [0.5]}),
    ):
        bad_dir = tmp_path / tag
        _make_model(bad_dir, num_loops=2, dtype=torch.float32)
        bad_cfg = json.loads((bad_dir / "config.json").read_text(encoding="utf-8"))
        if bad_patch["num_loops"] is None:
            bad_cfg.pop("num_loops", None)
        else:
            bad_cfg["num_loops"] = bad_patch["num_loops"]
        bad_cfg["loop_loss_weights"] = bad_patch["loop_loss_weights"]
        (bad_dir / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")

        with pytest.raises(settings.SettingsError):
            settings.compute_carry_spec(bad_cfg, st, LAYERS)
        with pytest.raises(settings.SettingsError):
            st.kv_bytes_per_token(bad_cfg)
        with pytest.raises(settings.SettingsError):
            is_looped_architecture(None, st=st, model_dir=bad_dir)
        with pytest.raises(settings.SettingsError):
            is_looped_architecture(None, st=None, model_dir=bad_dir)
        with pytest.raises(settings.SettingsError):
            cli_args.kind_defaults(SimpleNamespace(model=str(bad_dir)), st, [])
        with pytest.raises(ValueError):
            load_arch(bad_dir, device="cpu", dtype=torch.float32)

    # Missing num_hidden_layers must still reject mismatched loop_loss_weights
    no_layers_dir = tmp_path / "no_layers_bad"
    no_layers_dir.mkdir()
    (no_layers_dir / "config.json").write_text(
        json.dumps({"model_type": "nanbeige", "num_loops": 1, "loop_loss_weights": [0.5]}),
        encoding="utf-8",
    )
    with pytest.raises(settings.SettingsError):
        is_looped_architecture(None, st=st, model_dir=no_layers_dir)

    # Invalid / non-integer num_loops (0, <0, bool, float, str) MUST fail loudly everywhere (even with empty loop_loss_weights)
    for idx, bad_nl in enumerate((0, -2, False, True, 2.5, "2")):
        inv_dir = tmp_path / f"bad_nl_{idx}"
        _make_model(inv_dir, num_loops=2, dtype=torch.float32)
        inv_cfg = json.loads((inv_dir / "config.json").read_text(encoding="utf-8"))
        inv_cfg["num_loops"] = bad_nl
        inv_cfg["loop_loss_weights"] = []
        (inv_dir / "config.json").write_text(json.dumps(inv_cfg), encoding="utf-8")

        with pytest.raises(settings.SettingsError):
            settings.compute_carry_spec(inv_cfg, st, LAYERS)
        with pytest.raises(settings.SettingsError):
            st.kv_bytes_per_token(inv_cfg)
        with pytest.raises(settings.SettingsError):
            is_looped_architecture(None, st=st, model_dir=inv_dir)
        with pytest.raises(settings.SettingsError):
            is_looped_architecture(None, st=None, model_dir=inv_dir)
        with pytest.raises(ValueError):
            load_arch(inv_dir, device="cpu", dtype=torch.float32)

    # Blast-radius guard: VLM settings with text_config key on minimal config missing text_config must not KeyError
    vlm_st = settings.load(settings.DIR / "qwen3_5.json")
    vlm_dir = tmp_path / "vlm_missing_tc"
    vlm_dir.mkdir()
    (vlm_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    assert is_looped_architecture(None, st=vlm_st, model_dir=vlm_dir) is False


def test_single_loop_has_no_history_and_supports_segmented_hout(tmp_path: Path):
    """When num_loops=1, adapter must agree with compute_carry_spec (is_looped=False, has_history=False)."""
    model = _make_model(tmp_path / "single_loop", num_loops=1, skip_loop_final_norm=False, dtype=torch.float32)
    st = settings.for_config(model.cfg)
    carry = settings.compute_carry_spec(model.cfg, st, LAYERS)
    assert carry.loop_passes == {} and carry.has_history is False and carry.n_apps == LAYERS
    assert is_looped_architecture(None, st=st, model_dir=model.path) is False

    arch = load_arch(model.path, device="cpu", dtype=torch.float32)
    assert arch.is_looped is False
    assert arch.has_history is False
    assert has_history_arch(arch) is False

    ids = torch.randint(0, VOCAB, (ROWS, LENGTH), generator=torch.Generator().manual_seed(41))
    hout_dir = tmp_path / "hout_seg2"
    hout.build(arch, ids, hout_dir, text=_calib_dir(tmp_path / "calib_seg2", ids), segment=2, experts="off")
    for l in range(LAYERS):
        assert (hout_dir / f"layer{l:03d}.pt").is_file()


@pytest.mark.parametrize("skip_loop_final_norm", [False, True])
@pytest.mark.parametrize("attention_bias", [False, True])
def test_forward_and_backward_parity_fp64(tmp_path: Path, skip_loop_final_norm: bool, attention_bias: bool):
    model = _make_model(
        tmp_path / f"model_skip{int(skip_loop_final_norm)}_bias{int(attention_bias)}",
        num_loops=2,
        skip_loop_final_norm=skip_loop_final_norm,
        attention_bias=attention_bias,
        dtype=torch.float64,
    )
    info = inspect_model(model.path, fmt="2.0-dev")
    assert info["n_apps"] == LAYERS * 2

    ids = torch.randint(0, VOCAB, (ROWS, LENGTH), generator=torch.Generator().manual_seed(7))
    arch = load_arch(model.path, device="cpu", dtype=torch.float64)
    assert isinstance(arch, NanbeigeLoopArch)
    sched_info = arch_schedule_info(arch)
    assert sched_info.is_looped and len(sched_info.sched) == LAYERS * 2

    ref = model.ref.double()
    inputs = ref.embed_tokens(ids).requires_grad_()
    expected = ref.forward_hidden(inputs_embeds=inputs)

    start = arch.embed(ids).requires_grad_()
    got = arch.final(_run_trunk(arch, ids, start))
    torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-11)

    probe = torch.randn(got.shape, generator=torch.Generator().manual_seed(19), dtype=torch.float64)
    grad_got = torch.autograd.grad(got, start, probe)[0]
    grad_want = torch.autograd.grad(expected, inputs, probe)[0]
    torch.testing.assert_close(grad_got, grad_want, rtol=1e-11, atol=1e-11)

    # Planted-fault RED control: flipping skip_loop_final_norm MUST cause clear divergence
    arch.skip_loop_final_norm = not skip_loop_final_norm
    corrupted = arch.final(_run_trunk(arch, ids))
    assert (corrupted - expected).abs().max() > 1e-2


def test_input_hessians_and_hout_sum_both_loops(tmp_path: Path):
    model = _make_model(tmp_path / "model", num_loops=2, skip_loop_final_norm=False, dtype=torch.float32)
    ids = torch.randint(0, VOCAB, (ROWS, LENGTH), generator=torch.Generator().manual_seed(11))
    arch = load_arch(model.path, device="cpu", dtype=torch.float32)
    ref = model.ref

    # Reference H_in summed across both loops
    ref_in = {}
    handles = []
    for l, layer in enumerate(ref.layers):
        for name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear):
                def _hook(_m, inp, _out, key=(l, name)):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
                    H, n = ref_in.get(key, (0, 0))
                    ref_in[key] = (H + x.T @ x, n + len(x))
                handles.append(mod.register_forward_hook(_hook))
    ref.forward_hidden(ids)
    for h in handles:
        h.remove()

    # Adapter H_in merged across both loop applications
    parts = {}
    x = arch.embed(ids)
    for a, (l, _) in enumerate(arch.schedule):
        layer = arch.build_layer(l)
        hooks = HessianHooks(layer)
        hooks.reset_call()
        x = arch.run_layer(layer, l, x, app=a)
        hooks.remove()
        parts.setdefault(l, []).append(hooks.result())
    merged = {l: merge_results(p) for l, p in parts.items()}

    tokens = ids.numel()
    for (l, name), (H, n) in ref_in.items():
        assert n == 2 * tokens
        lead = merged[l]["leader"][name]
        assert merged[l]["n"][lead] == n
        torch.testing.assert_close(merged[l]["H"][lead].double(), H / n, rtol=2e-4, atol=2e-5)

    # Reference H_out summed across both loops
    ref_out = {}
    for r in range(ROWS):
        handles = []
        for l, layer in enumerate(ref.layers):
            for name, mod in layer.named_modules():
                if isinstance(mod, nn.Linear):
                    def _ohook(_m, _inp, out, key=(l, name)):
                        if out.requires_grad:
                            def _back(g):
                                g2 = g.reshape(-1, g.shape[-1]).double()
                                ref_out[key] = ref_out.get(key, 0) + g2.T @ g2
                            out.register_hook(_back)
                    handles.append(mod.register_forward_hook(_ohook))
        emb = ref.embed_tokens(ids[r : r + 1]).requires_grad_()
        logits = ref(inputs_embeds=emb)[0]
        grad, _ = hout.sampled_grad(logits, 0 * hout.SEED_MUL + r)
        logits.backward(grad)
        for h in handles:
            h.remove()

    hout_dir = tmp_path / "hout"
    hout.build(arch, ids, hout_dir, text=_calib_dir(tmp_path / "calib", ids), experts="off")
    for l in range(LAYERS):
        doc = torch.load(hout_dir / f"layer{l:03d}.pt", weights_only=False)
        dims = doc.get(hout.HOUT_DENSE_TRIU_KEY) or {}
        for name, got in doc["dense"].items():
            got = hout.unpack_sym_triu_fast(got, int(dims[name])) if name in dims else got
            want = ref_out[l, name]
            torch.testing.assert_close(got.double(), want, rtol=1e-3, atol=float(want.abs().max()) * 1e-4)


def test_looped_hybrid_sensitivity_real_step(tmp_path: Path):
    """Exercise a real CPU looped_hybrid_sens pass (QBG direct probe + 1-Bwd Fisher + fusion)."""
    model = _make_model(tmp_path / "model", num_loops=2, skip_loop_final_norm=False, dtype=torch.float32)
    ids = torch.randint(0, VOCAB, (ROWS, LENGTH), generator=torch.Generator().manual_seed(29))
    calib = tmp_path / "calib"
    _calib_dir(calib, ids)

    sens_out = tmp_path / "sens_hybrid"
    res = looped_hybrid_sens.run_looped_hybrid_sensitivity(
        model.path,
        calib,
        sens_out,
        device="cpu",
        max_rows=ROWS,
        max_tokens=LENGTH,
        n_probes=1,
        qbg_rows=ROWS,
        qbg_max_tokens=LENGTH,
        seed=5,
    )
    assert Path(res["path"]).is_file()
    doc = res["document"]
    assert doc["method"] == looped_hybrid_sens.LOOPED_HYBRID_METHOD
    qbg_meta = doc.get("qbg_direct") or doc.get("qbg") or {}
    dense_dkl = qbg_meta.get("dense_dkl_by_layer") or {}
    assert set(dense_dkl.keys()) == {str(l) for l in range(LAYERS)}
    for l in range(LAYERS):
        v = float(dense_dkl[str(l)])
        assert math.isfinite(v) and v > 0.0

    units = doc["units"]
    for l in range(LAYERS):
        for proj in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"):
            uid = f"L{l}.{proj}"
            assert uid in units, f"missing fused sensitivity unit {uid}"
            assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in units[uid].values())


def test_end_to_end_inspect_convert_verify_and_eval(tmp_path: Path):
    from fitq import verify as fq_verify
    from fitq.eval import evaluate_checkpoint

    model = _make_model(
        tmp_path / "model",
        num_loops=2,
        skip_loop_final_norm=False,
        attention_bias=True,
        dtype=torch.bfloat16,
    )
    ids = torch.randint(0, VOCAB, (ROWS, LENGTH), generator=torch.Generator().manual_seed(23))
    calib = tmp_path / "calib"
    _calib_dir(calib, ids)

    info = inspect_model(model.path, fmt="2.0-dev")
    assert info["loop_passes"] == {l: 2 for l in range(LAYERS)}
    assert info["n_apps"] == LAYERS * 2
    assert is_looped_architecture(info, model_dir=model.path)

    # Dry-run through fitq quantize CLI
    dry = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(model.path),
            "--out", str(tmp_path / "dry_out"),
            "--bpw", "4.5",
            "--calib", str(calib),
            "--dry-run",
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert dry.returncode == 0, dry.stderr[-3000:]
    plan = json.loads(dry.stdout[dry.stdout.index("{") :])
    assert plan["looped"] is True

    # Real end-to-end conversion on CPU with attention_bias=True -> verify -> eval (a8)
    # (FITQ 2.0 Viterbi trellis codes require CUDA/ROCm/MPS; CPU uses rotated plain8 + block-128 a8 eval.)
    out_dir = tmp_path / "fitq_out"
    cmd = [
        sys.executable, "-c",
        "from fitq.convert.runtime import ux; ux.reap_stale_fitq_shm = lambda **kw: []; "
        "from fitq.convert import driver; driver.main()",
        "--model", str(model.path),
        "--text", str(calib),
        "--calib-n", str(ROWS),
        "--calib-bs", "1",
        "--format", "2.0-dev",
        "--bits", "4",
        "--code", "fq4",
        "--rounding", "onesided",
        "--head", "plain8",
        "--role-code", "attn=plain8",
        "--role-code", "mlp=plain8",
        "--device", "cpu",
        "--write-procs", "1",
        "--threads", "1",
        "--out", str(out_dir),
        "--work", str(tmp_path / "work"),
    ]
    proc = subprocess.run(
        cmd,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", FITQ_SHM_STREAMS="0"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-4000:]
    for l in range(LAYERS):
        assert f"layer {l}: statistics of applications [{l}, {l + LAYERS}] merged" in proc.stdout

    rep = fq_verify.verify_target(out_dir)
    assert rep["ok"] is True

    manifest = json.loads((out_dir / "fitq_manifest.json").read_text(encoding="utf-8"))
    by_name = manifest["tensors"]
    assert by_name["model.layers.0.self_attn.q_proj.weight"]["kind"] == "plain8"
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        b_ent = by_name[f"model.layers.0.self_attn.{proj}.bias"]
        assert b_ent["kind"] == "exact" and b_ent["role"] == "exact_misc"

    ev = evaluate_checkpoint(
        model.path, out_dir, [str(calib)],
        rows=ROWS, seq_len=LENGTH, device="cpu",
        activation="a8", batch_size=1, quiet=True, ref_cache=None,
    )
    assert ev["layers_evaluated"] == LAYERS * 2
    assert math.isfinite(ev["metrics"]["kl_mean"]) and ev["metrics"]["kl_mean"] < 0.05


def test_is_looped_architecture_safe_on_extra_width_and_falsy_loop_weights(tmp_path):
    """Non-looped extra_width profiles (e.g. glm5) must not fail when hidden_size is absent, and falsy non-list loop_loss_weights must raise."""
    import types
    from fitq.budget.fisher_stage import is_looped_architecture
    from fitq.convert import settings as fq_settings
    from fitq.convert.families.nanbeige_loop import _get_num_loops

    glm_dir = tmp_path / "glm5_minimal"
    glm_dir.mkdir()
    glm_cfg = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4}
    (glm_dir / "config.json").write_text(json.dumps(glm_cfg), encoding="utf-8")
    glm_st = fq_settings.for_config(glm_cfg)
    assert is_looped_architecture(glm_st, model_dir=glm_dir) is False

    nb_st = fq_settings.for_config({"model_type": "nanbeige", "num_loops": 2})
    for bad_lw in (False, 0, "", {}):
        with pytest.raises(ValueError, match="loop_loss_weights"):
            _get_num_loops(types.SimpleNamespace(num_loops=2, loop_loss_weights=bad_lw))
        d = tmp_path / f"bad_lw_{type(bad_lw).__name__}"
        d.mkdir()
        (d / "config.json").write_text(
            json.dumps({"model_type": "nanbeige", "num_hidden_layers": 2, "num_loops": 2, "loop_loss_weights": bad_lw}),
            encoding="utf-8",
        )
        with pytest.raises(fq_settings.SettingsError, match="loop_loss_weights"):
            is_looped_architecture(nb_st, model_dir=d)
        with pytest.raises(fq_settings.SettingsError, match="loop_loss_weights"):
            is_looped_architecture(None, model_dir=d)
