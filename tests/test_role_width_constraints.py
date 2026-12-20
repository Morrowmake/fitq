# SPDX-License-Identifier: Apache-2.0
"""Tests for per-role allowed-width constraints (--role-widths)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from fitq import plan as fitq_plan
from fitq import quantize as fitq_quantize
from fitq.budget import automap, rules


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header: dict[str, object] = {}
    off = 0
    for name, (dtype, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        bpe = 2 if dtype in ("BF16", "F16") else 4
        nb = n * bpe
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)


def _make_fake_moe_model(tmp_path: Path, n_layers: int = 2, n_experts: int = 8) -> Path:
    mdir = tmp_path / "fake_moe"
    mdir.mkdir()
    cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": 256,
        "intermediate_size": 512,
        "moe_intermediate_size": 128,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_experts": n_experts,
        "num_experts_per_tok": 2,
        "vocab_size": 512,
        "tie_word_embeddings": False,
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": ("BF16", [512, 256]),
        "lm_head.weight": ("BF16", [512, 256]),
        "model.norm.weight": ("BF16", [256]),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = ("BF16", [256])
        tensors[f"{p}.post_attention_layernorm.weight"] = ("BF16", [256])
        tensors[f"{p}.self_attn.q_proj.weight"] = ("BF16", [256, 256])
        tensors[f"{p}.self_attn.k_proj.weight"] = ("BF16", [128, 256])
        tensors[f"{p}.self_attn.v_proj.weight"] = ("BF16", [128, 256])
        tensors[f"{p}.self_attn.o_proj.weight"] = ("BF16", [256, 256])
        tensors[f"{p}.mlp.gate.weight"] = ("BF16", [n_experts, 256])
        for e in range(n_experts):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = ("BF16", [128, 256])
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = ("BF16", [128, 256])
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = ("BF16", [256, 128])
    _write_fake_safetensors(mdir / "model.safetensors", tensors)
    return mdir


def test_parse_role_widths_canonical_and_planted_faults():
    parsed = rules.parse_role_widths(["experts=fq6,4", "attn=plain8", "lm_head=8"])
    assert parsed == {"experts": ("fq4", "fq6"), "attn": ("8",), "lm_head": ("8",)}

    # Planted faults: malformed spec, unknown role, pinned role, legacy/unknown width, invalid lm_head width
    with pytest.raises(ValueError, match="expected ROLE=W1,W2"):
        rules.parse_role_widths(["experts:4,fq6"])
    with pytest.raises(ValueError, match="unknown role"):
        rules.parse_role_widths(["bogus_role=4,fq6"])
    with pytest.raises(ValueError, match="pinned by contract"):
        rules.parse_role_widths(["mixer=4"])
    with pytest.raises(ValueError, match="unknown width"):
        rules.parse_role_widths(["experts=t6,4"])
    with pytest.raises(ValueError, match="unknown width"):
        rules.parse_role_widths(["experts=4,t9"])
    with pytest.raises(ValueError, match="lm_head only supports"):
        rules.parse_role_widths(["lm_head=3"])


def test_automap_enforces_role_widths_in_dp_and_per_expert(tmp_path):
    mdir = _make_fake_moe_model(tmp_path, n_layers=2, n_experts=8)
    res = automap.generate(
        mdir,
        bpw=5.0,
        role_widths={"experts": ("fq4", "fq6"), "attn": ("8",)},
    )
    groups = res["width_map"]["groups"]
    summary = res["summary"]
    assert summary["role_width_constraints"] == {"attn": ["8"], "experts": ["fq4", "fq6"]}
    for k, w in groups.items():
        if ".self_attn." in k:
            assert w == "8", f"expected attn pinned to 8, got {k}={w}"
        if ".experts" in k:
            assert w in ("fq4", "fq6"), f"expected expert in {{fq4, fq6}}, got {k}={w}"

    # Verify per-expert solver also strictly respects allowed_widths
    sens_dir = tmp_path / "sens"
    sens_dir.mkdir()
    sens_doc = {
        "route_counts": {
            "chat": {
                str(l): [100 * (e + 1) for e in range(8)]
                for l in range(2)
            }
        }
    }
    (sens_dir / "sensitivity.json").write_text(json.dumps(sens_doc), encoding="utf-8")
    res_pe = automap.generate(
        mdir,
        bpw=5.0,
        per_expert=True,
        sensitivity_dir=sens_dir,
        role_widths={"experts": ("fq4", "fq6"), "attn": ("8",)},
    )
    exp_widths = {w for k, w in res_pe["width_map"]["groups"].items() if ".experts." in k}
    assert exp_widths.issubset({"fq4", "fq6"})
    assert len(exp_widths) == 2  # mixed per-expert across fq4 and fq6


def test_plan_and_quantize_cli_wire_role_widths_and_signature(tmp_path, capsys):
    mdir = _make_fake_moe_model(tmp_path, n_layers=2, n_experts=8)
    rc = fitq_plan.main([
        "--model", str(mdir), "--bpw", "5.0", "--json",
        "--role-widths", "experts=fq4,fq6", "--role-widths", "attn=8",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    s = out["summary"]
    assert s["role_width_constraints"] == {"attn": ["8"], "experts": ["fq4", "fq6"]}
    assert set(s["role_widths"]["experts"].keys()).issubset({"fq4", "fq6"})
    assert set(s["role_widths"]["attn"].keys()) == {"plain8"}

    # Verify quantize plan_signature changes when --role-widths changes
    p1 = fitq_quantize.build_plan(
        fitq_quantize.parser().parse_args([
            "--model", str(mdir), "--out", str(tmp_path / "o1"), "--bpw", "5.0",
        ])
    )
    p2 = fitq_quantize.build_plan(
        fitq_quantize.parser().parse_args([
            "--model", str(mdir), "--out", str(tmp_path / "o1"), "--bpw", "5.0",
            "--role-widths", "experts=fq4,fq6",
        ])
    )
    assert fitq_quantize.plan_signature(p1) != fitq_quantize.plan_signature(p2)


def test_role_widths_lm_head_pin_or_refuse_when_head_not_in_dp(tmp_path):
    """When head_in_dp is False (--bpw or fast alloc), single-width lm_head pin applies cleanly and multi-width refuses."""
    mdir = _make_fake_moe_model(tmp_path, n_layers=2, n_experts=8)

    # Single-width pin lm_head=fq6 under --bpw MUST actually pin head_width='fq6' (not silently stay plain8!)
    res_base = automap.generate(mdir, bpw=4.0)
    res_pin = automap.generate(mdir, bpw=4.0, role_widths={"lm_head": ("fq6",)})
    assert res_base["summary"]["head_width"] == "plain8"
    assert res_pin["summary"]["head_width"] == "fq6"
    assert res_pin["summary"]["role_widths"]["lm_head"] == {"fq6": 1}
    assert res_pin["summary"]["disk_gb"] <= res_base["summary"]["disk_gb"]

    # Multi-width lm_head=fq6,8 when head_in_dp is False MUST refuse loudly instead of silently ignoring!
    with pytest.raises(automap.AutoMapError, match="lm_head"):
        automap.generate(mdir, bpw=4.0, role_widths={"lm_head": ("fq6", "8")})

