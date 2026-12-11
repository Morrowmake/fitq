# SPDX-License-Identifier: Apache-2.0
"""Tests for second-order MoE router-weight Hessian exponent (--moe-router-power {1,2})."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq import quantize as fitq_quantize
from fitq.convert.capture import ExpertTap, down_input


class _TinyExperts(nn.Module):
    def __init__(self, E: int = 4, D: int = 16, I: int = 8):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(E, D, I) * 0.1)
        self.act_fn = F.silu


def test_expert_tap_router_power_2_matches_exact_squared_weighting_and_planted_fault():
    torch.manual_seed(0)
    ex = _TinyExperts(E=4, D=16, I=8)
    T, K = 12, 2
    x = torch.randn(T, 16)
    idx = torch.randint(0, 4, (T, K))
    # Strongly skewed router weights so power=1 vs power=2 differ noticeably
    wts = torch.tensor([[0.9, 0.1]] * T, dtype=torch.float32)
    pw = torch.linspace(0.5, 1.5, T)

    # Planted fault: invalid router_power must fail loudly
    with pytest.raises(ValueError, match="router_power must be 1 or 2"):
        ExpertTap(ex, [0, 1, 2, 3], router_power=3)

    tap1 = ExpertTap(ex, [0, 1, 2, 3], router_power=1)
    tap2 = ExpertTap(ex, [0, 1, 2, 3], router_power=2)
    tap1.feed(x, idx, wts)
    tap2.feed(x, idx, wts)
    r1, r2 = tap1.result(), tap2.result()

    # Verify exact g_te^2 weighting for both gate_up (R) and down (Rd), plus gbar
    for e in range(4):
        mask = idx == e
        rows, cols = torch.where(mask)
        if rows.numel() == 0:
            continue
        ge = wts[rows, cols].double()
        xe = x[rows].double()
        ae = down_input(ex, x, e)[rows].double()
        R_ref = ((xe * ge[:, None]).T @ (xe * ge[:, None])) / T
        Rd_ref = ((ae * ge[:, None]).T @ (ae * ge[:, None])) / T
        assert torch.allclose(r2["R"][e].double(), R_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(r2["Rd"][e].double(), Rd_ref, atol=1e-5, rtol=1e-5)
        assert torch.isclose(r2["gbar"][e].double(), (ge * ge).sum() / T, atol=1e-6)
        assert not torch.allclose(r1["R"][e], r2["R"][e])

    # Verify position-weighted path (_feed_w) also uses g_te^2 * pw_t
    tap2_w = ExpertTap(ex, [0, 1, 2, 3], router_power=2)
    tap2_w.feed(x, idx, wts, pw=pw)
    r2_w = tap2_w.result()
    wsum = float(pw.double().sum())
    for e in range(4):
        rows, cols = torch.where(idx == e)
        if rows.numel() == 0:
            continue
        ge2_pw = (wts[rows, cols].double() ** 2) * pw[rows].double()
        xe = x[rows].double()
        R_ref = ((xe * ge2_pw.sqrt()[:, None]).T @ (xe * ge2_pw.sqrt()[:, None])) / wsum
        assert torch.allclose(r2_w["R"][e].double(), R_ref, atol=1e-5, rtol=1e-5)
        assert torch.isclose(r2_w["gbar"][e].double(), ge2_pw.sum() / wsum, atol=1e-6)


def test_quantize_wires_moe_router_power_and_plan_signature(tmp_path):
    mdir = tmp_path / "m"
    mdir.mkdir()
    cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "vocab_size": 256,
        "tie_word_embeddings": False,
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": ("BF16", [256, 128]),
        "lm_head.weight": ("BF16", [256, 128]),
        "model.norm.weight": ("BF16", [128]),
    }
    for l in range(2):
        p = f"model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = ("BF16", [128])
        tensors[f"{p}.post_attention_layernorm.weight"] = ("BF16", [128])
        tensors[f"{p}.self_attn.q_proj.weight"] = ("BF16", [128, 128])
        tensors[f"{p}.self_attn.k_proj.weight"] = ("BF16", [64, 128])
        tensors[f"{p}.self_attn.v_proj.weight"] = ("BF16", [64, 128])
        tensors[f"{p}.self_attn.o_proj.weight"] = ("BF16", [128, 128])
        tensors[f"{p}.mlp.gate.weight"] = ("BF16", [4, 128])
        for e in range(4):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = ("BF16", [64, 128])
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = ("BF16", [64, 128])
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = ("BF16", [128, 64])
    header = {}
    off = 0
    for name, (dt, shp) in tensors.items():
        n = 1
        for d in shp:
            n *= d
        nb = n * 2
        header[name] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(mdir / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)

    p1 = fitq_quantize.build_plan(
        fitq_quantize.parser().parse_args([
            "--model", str(mdir), "--out", str(tmp_path / "o1"), "--bpw", "4.0", "--quality", "standard",
        ])
    )
    p2 = fitq_quantize.build_plan(
        fitq_quantize.parser().parse_args([
            "--model", str(mdir), "--out", str(tmp_path / "o1"), "--bpw", "4.0", "--quality", "standard",
            "--moe-router-power", "2",
        ])
    )
    conv1 = [st for st in p1["stages"] if st["name"] == "convert"][0]["argv"]
    conv2 = [st for st in p2["stages"] if st["name"] == "convert"][0]["argv"]
    assert "--moe-router-power" not in conv1
    assert conv2[conv2.index("--moe-router-power") + 1] == "2"
    assert fitq_quantize.plan_signature(p1) != fitq_quantize.plan_signature(p2)
