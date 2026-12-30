# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for proportional VRAM reserves (12-24 GiB consumer GPUs vs 64-80 GiB cards)
and pre-flight linear-attention (Triton) advisory warnings.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from fitq import plan as plan_mod
from fitq import quantize as quant_mod
from fitq.budget import memory as mem
from fitq.convert import runner, settings as fq_settings

GIB = 1 << 30


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_prebuilt_calib(path: Path, n_rows: int = 4, seq_len: int = 16, vocab: int = 64) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    ids = torch.randint(0, vocab, (n_rows, seq_len), generator=torch.Generator().manual_seed(7), dtype=torch.int64)
    torch.save(ids, path / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "fitq-calib-ingest/1",
                "text_id": f"la_{sha[:12]}",
                "rows": n_rows,
                "base_rows": n_rows,
                "seq_len": seq_len,
                "files": {"tokens.pt": {"rows": n_rows, "seq_len": seq_len, "ids_sha256": sha}},
            }
        ),
        encoding="utf-8",
    )
    return path


def _make_model_headers(mdir: Path, *, linear_attention: bool) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    D, I, V, n_layers = 256, 512, 1024, 2
    if linear_attention:
        cfg = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "num_hidden_layers": n_layers,
                "hidden_size": D,
                "intermediate_size": I,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": V,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
            },
        }
        pfx = "model.language_model."
    else:
        cfg = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": n_layers,
            "hidden_size": D,
            "intermediate_size": I,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": V,
        }
        pfx = "model."
    tensors: dict[str, tuple[list[int], str]] = {
        pfx + "embed_tokens.weight": ([V, D], "BF16"),
        pfx + "norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"{pfx}layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[p + "self_attn.k_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.v_proj.weight"] = ([D // 2, D], "BF16")
        tensors[p + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[p + "mlp.gate_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.up_proj.weight"] = ([I, D], "BF16")
        tensors[p + "mlp.down_proj.weight"] = ([D, I], "BF16")
        tensors[p + "input_layernorm.weight"] = ([D], "BF16")
        tensors[p + "post_attention_layernorm.weight"] = ([D], "BF16")
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_st_header(mdir / "model.safetensors", tensors)
    return mdir


# ---------------------------------------------------------------------------------------------------- 1. Proportional VRAM reserves
@pytest.mark.parametrize(
    "total_gib,want_8_15,want_18_35",
    [
        (16, 2.4, 5.6),
        (24, 3.6, 8.4),
        (48, 7.2, 16.8),
        (64, 8.0, 18.0),
        (80, 8.0, 18.0),
    ],
)
def test_proportional_vram_reserve_gib_scales_across_gpu_sizes(
    monkeypatch, total_gib: int, want_8_15: float, want_18_35: float
):
    """proportional_vram_reserve_gib scales smoothly on 16/24/48 GiB GPUs and stays capped on 64/80 GiB cards."""
    dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (int((total_gib - 2) * GIB), int(total_gib * GIB)))

    assert runner.proportional_vram_reserve_gib(dev, max_gib=8.0, frac=0.15) == pytest.approx(want_8_15, abs=1e-9)
    assert runner.proportional_vram_reserve_gib(dev, max_gib=18.0, frac=0.35) == pytest.approx(want_18_35, abs=1e-9)


def test_proportional_vram_reserve_cpu_and_oom_guard_integrity(monkeypatch, tmp_path: Path):
    """CPU/unavailable CUDA fall back to max_gib; 24 GiB prefetch gets positive budget while 64/80 GiB OOM guards stay intact."""
    # CPU and unavailable CUDA fall back conservatively to max_gib
    assert runner.proportional_vram_reserve_gib(torch.device("cpu"), max_gib=8.0, frac=0.15) == 8.0
    assert runner.proportional_vram_reserve_gib(None, max_gib=18.0, frac=0.35) == 18.0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runner.proportional_vram_reserve_gib(torch.device("cuda:0"), max_gib=8.0, frac=0.15) == 8.0

    # Mock CUDA for 24 GiB RTX 3090 vs 64 GiB / 80 GiB cards
    dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)

    # 24 GiB GPU with 16 GiB free: flat 18 GiB reserve gave 0 prefetch budget; proportional 8.4 GiB leaves 7.6 GiB!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (16 * GIB, 24 * GIB))
    assert runner.vram_budget_bytes(dev, reserve_gib=18.0) == 0
    pref_res_24 = runner.proportional_vram_reserve_gib(dev, max_gib=18.0, frac=0.35)
    assert pref_res_24 == pytest.approx(8.4, abs=1e-9)
    assert runner.vram_budget_bytes(dev, reserve_gib=pref_res_24) == pytest.approx(int(7.6 * GIB), abs=4096)


# ---------------------------------------------------------------------------------------------------- 2. Linear-attention advisory
def test_linear_attention_dependency_warning_fires_and_stays_silent(monkeypatch):
    from fitq.convert.runtime import ux

    monkeypatch.delenv("FITQ_FAST_GDN", raising=False)
    def _mock_specs(present):
        monkeypatch.setattr(ux, "_module_spec_present", lambda name: present and name == "triton")

    la_cfgs = [
        {"layer_types": ["linear_attention", "full_attention"], "num_hidden_layers": 2},
        {"text_config": {"layer_types": ["linear_attention", "indexed_attention"], "num_hidden_layers": 2}},
        {"layer_types": ["gated_deltanet", "full_attention"], "num_hidden_layers": 2},
        {"layer_types": ["kda", "full_attention"], "num_hidden_layers": 2},
        {"state_size": 128, "num_hidden_layers": 24},
        {"linear_num_value_heads": 32, "linear_key_head_dim": 128, "num_hidden_layers": 24},
    ]

    _mock_specs(False)
    for cfg in la_cfgs:
        w = mem.linear_attention_dependency_warning(None, cfg)
        assert w is not None, f"expected warning for {cfg}"
        assert "\n" not in w
        assert "pip install triton" in w and "PyTorch fallback" in w

    _mock_specs(True)
    for cfg in la_cfgs:
        assert mem.linear_attention_dependency_warning(None, cfg) is None

    # Registered linear-attention profiles fire when packages missing; standard profiles stay silent!
    _mock_specs(False)
    for profile_name in ("qwen3_5.json", "qwen3_5_moe.json", "qwen4_exp.json", "glm5_next.json"):
        st = fq_settings.load(fq_settings.DIR / profile_name)
        assert mem.linear_attention_dependency_warning(st, None) is not None, profile_name

    # Standard dense/GQA/MLA/MoE models MUST stay completely silent even with Triton missing!
    for profile_name in ("llama.json", "nanbeige43_33b.json", "mixtral.json", "gemma.json", "deepseek_v41.json", "ergo.json"):
        st = fq_settings.load(fq_settings.DIR / profile_name)
        assert mem.linear_attention_dependency_warning(st, {"num_hidden_layers": 32, "hidden_size": 4096}) is None, profile_name

    # Generic Qwen3 / Llama configs stay silent
    for std_cfg in (
        {"model_type": "llama", "num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 32000},
        {"model_type": "qwen3", "num_hidden_layers": 36, "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 151936},
        {"model_type": "qwen3_moe", "num_hidden_layers": 48, "hidden_size": 2048, "num_attention_heads": 32, "num_key_value_heads": 4, "vocab_size": 151936, "num_experts": 128, "num_experts_per_tok": 8},
    ):
        st = fq_settings.for_config(std_cfg)
        assert mem.linear_attention_dependency_warning(st, std_cfg) is None


def test_plan_and_quantize_cli_print_linear_attention_advisory(monkeypatch, tmp_path: Path, capsys):
    """fitq plan and fitq quantize print the advisory to stderr for linear-attention models when deps are missing,
    stay silent when deps are present or for standard Llama models, and keep JSON stdout valid."""
    monkeypatch.delenv("FITQ_FAST_GDN", raising=False)
    la_dir = _make_model_headers(tmp_path / "m_la", linear_attention=True)
    llama_dir = _make_model_headers(tmp_path / "m_llama", linear_attention=False)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    orig_find_spec = importlib.util.find_spec

    def _set_missing(missing: bool):
        def _fake(name: str, package=None):
            if name == "triton":
                return None if missing else object()
            return orig_find_spec(name, package)
        monkeypatch.setattr(importlib.util, "find_spec", _fake)

    # 1. Missing deps + linear-attention model -> advisory printed on stderr in plan (table, --json, menu) & quantize
    _set_missing(True)
    assert plan_mod.main(["--model", str(la_dir), "--bpw", "4.0"]) == 0
    cap = capsys.readouterr()
    assert "pip install triton" in cap.err
    assert "Quantization Plan" in cap.out

    assert plan_mod.main(["--model", str(la_dir), "--bpw", "4.0", "--json"]) == 0
    cap = capsys.readouterr()
    assert json.loads(cap.out)["format"] == "fitq-plan/1"
    assert "pip install triton" in cap.err

    assert plan_mod.main(["--model", str(la_dir)]) == 0
    cap = capsys.readouterr()
    assert "FITQ 2.0 Bitrate Plan" in cap.out
    assert "pip install triton" in cap.err

    assert quant_mod.main([
        "--model", str(la_dir), "--bpw", "4.0", "--out", str(tmp_path / "out_la"),
        "--text", str(cdir), "--dry-run",
    ]) == 0
    cap = capsys.readouterr()
    assert json.loads(cap.out)["format"] == "fitq-quantize-plan/2"
    assert "pip install triton" in cap.err

    # 2. Missing deps + standard Llama model -> completely silent!
    assert plan_mod.main(["--model", str(llama_dir), "--bpw", "4.0"]) == 0
    cap = capsys.readouterr()
    assert "pip install triton" not in cap.err and "pip install triton" not in cap.out

    assert quant_mod.main([
        "--model", str(llama_dir), "--bpw", "4.0", "--out", str(tmp_path / "out_llama"),
        "--text", str(cdir), "--dry-run",
    ]) == 0
    cap = capsys.readouterr()
    assert "pip install triton" not in cap.err and "pip install triton" not in cap.out

    # 3. Deps present + linear-attention model -> completely silent!
    _set_missing(False)
    assert plan_mod.main(["--model", str(la_dir), "--bpw", "4.0"]) == 0
    cap = capsys.readouterr()
    assert "pip install triton" not in cap.err

    assert quant_mod.main([
        "--model", str(la_dir), "--bpw", "4.0", "--out", str(tmp_path / "out_la2"),
        "--text", str(cdir), "--dry-run",
    ]) == 0
    cap = capsys.readouterr()
    assert "pip install triton" not in cap.err


def test_reference_gdn_shrinks_auto_segment(monkeypatch):
    from types import SimpleNamespace
    from fitq.convert import hout_plan
    from fitq.convert.runtime import gdn_fast

    arch = SimpleNamespace(dev="cuda", dtype=torch.bfloat16, n_layers=48, D=4096, moe=False,
                           tc=SimpleNamespace(layer_types=["linear_attention"], intermediate_size=11008))
    args = SimpleNamespace(segment="auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hout_plan, "_cap_mem_get_info", lambda d: (40 * GIB, 40 * GIB))
    monkeypatch.setattr(gdn_fast, "_HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 0))
    monkeypatch.setenv("FITQ_FAST_GDN", "1")

    def plan():
        return hout_plan.segment_plan(args, arch, None, 64, log=lambda _: None)

    arch.M = SimpleNamespace(torch_chunk_gated_delta_rule=lambda *a: None)
    fallback = plan()
    gdn_fast.install_fast_gdn(arch.M)
    fused = plan()
    assert 1 <= fallback <= 8 and fallback < fused
    monkeypatch.setenv("FITQ_FAST_GDN", "0")
    assert plan() == fallback
    arch.tc.layer_types = ["full_attention"]
    assert plan() == fused
