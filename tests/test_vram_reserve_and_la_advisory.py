# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for proportional VRAM reserves (12-24 GiB consumer GPUs vs 64-80 GiB cards)
and pre-flight linear-attention (flash-linear-attention / causal-conv1d) advisory warnings.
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
from fitq.budget import auto_sensitivity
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
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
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
        }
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
    tensors: dict[str, tuple[list[int], str]] = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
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

    # Verify _save_params passes proportional reserve (~3.6 GiB on 24 GiB vs 8.0 GiB on 64/80 GiB)
    seen_reserves: list[float] = []
    orig_budget = runner.vram_budget_bytes

    def _spy_budget(d: torch.device, reserve_gib: float = 6.0) -> int:
        seen_reserves.append(float(reserve_gib))
        return orig_budget(d, reserve_gib=reserve_gib)

    monkeypatch.setattr(auto_sensitivity, "_vram_budget_bytes", _spy_budget)
    monkeypatch.setattr(runner, "vram_budget_bytes", _spy_budget)
    p = nn.Parameter(torch.zeros(4, 4, dtype=torch.float32))

    # On 24 GiB card with 16 GiB free -> reserve 3.6 GiB
    auto_sensitivity._save_params([p], dev)
    assert seen_reserves[-1] == pytest.approx(3.6, abs=1e-9)

    # On 64 GiB card with 11 GiB free (tight 180B / 512-expert headroom) -> reserve capped at 8.0 GiB
    # and vram_budget_bytes enforces >= 10 GiB headroom (leaving 1 GiB -> 4 GiB expert tensor falls back to CPU!)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (11 * GIB, 64 * GIB))
    auto_sensitivity._save_params([p], dev)
    assert seen_reserves[-1] == pytest.approx(8.0, abs=1e-9)
    assert orig_budget(dev, reserve_gib=seen_reserves[-1]) == 1 * GIB

    # On 80 GiB card with 12 GiB free -> reserve stays capped at 8.0 GiB (OOM guard intact!)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (12 * GIB, 80 * GIB))
    auto_sensitivity._save_params([p], dev)
    assert seen_reserves[-1] == pytest.approx(8.0, abs=1e-9)
    assert orig_budget(dev, reserve_gib=seen_reserves[-1]) == 2 * GIB

    # Verify _TensorSpillStore.put uses proportional reserve too (when tensor device matches vram_dev)
    store = auto_sensitivity._TensorSpillStore(tmp_path / "spill", mem_cap_bytes=1 << 20, vram_dev=dev, vram_cap_bytes=1 << 30)
    monkeypatch.setattr(auto_sensitivity, "_same_device", lambda _a, _b: True)
    monkeypatch.setattr(runner, "same_device", lambda _a, _b: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (10 * GIB, 16 * GIB))
    store.put(1, torch.zeros(4, 4, dtype=torch.float32))
    assert seen_reserves[-1] == pytest.approx(2.4, abs=1e-9)
    store.clear()


# ---------------------------------------------------------------------------------------------------- 2. Linear-attention advisory
def test_linear_attention_dependency_warning_fires_and_stays_silent(monkeypatch):
    """Advisory fires iff model has linear-attention/DeltaNet/KDA/Mamba layers and lacks fla or causal_conv1d."""
    orig_find_spec = importlib.util.find_spec

    def _mock_specs(*, has_fla: bool, has_cc1d: bool):
        def _fake(name: str, package=None):
            if name == "fla":
                return object() if has_fla else None
            if name == "causal_conv1d":
                return object() if has_cc1d else None
            return orig_find_spec(name, package)
        monkeypatch.setattr(importlib.util, "find_spec", _fake)

    la_cfgs = [
        {"layer_types": ["linear_attention", "full_attention"], "num_hidden_layers": 2},
        {"text_config": {"layer_types": ["linear_attention", "indexed_attention"], "num_hidden_layers": 2}},
        {"layer_types": ["gated_deltanet", "full_attention"], "num_hidden_layers": 2},
        {"layer_types": ["kda", "full_attention"], "num_hidden_layers": 2},
        {"state_size": 128, "num_hidden_layers": 24},
        {"linear_num_value_heads": 32, "linear_key_head_dim": 128, "num_hidden_layers": 24},
    ]

    # Missing both -> clear 1-paragraph advisory with fallback note & pip install hint
    _mock_specs(has_fla=False, has_cc1d=False)
    for cfg in la_cfgs:
        w = mem.linear_attention_dependency_warning(None, cfg)
        assert w is not None, f"expected warning for {cfg}"
        assert "\n" not in w
        assert "flash-linear-attention" in w and "causal-conv1d" in w
        assert "pip install flash-linear-attention causal-conv1d" in w
        assert "significantly slower" in w

    # Missing only fla -> warns
    _mock_specs(has_fla=False, has_cc1d=True)
    w_fla = mem.linear_attention_dependency_warning(None, la_cfgs[0])
    assert w_fla is not None and "flash-linear-attention" in w_fla

    # Missing only causal_conv1d -> warns
    _mock_specs(has_fla=True, has_cc1d=False)
    w_cc = mem.linear_attention_dependency_warning(None, la_cfgs[0])
    assert w_cc is not None and "causal-conv1d" in w_cc

    # Both installed -> silent!
    _mock_specs(has_fla=True, has_cc1d=True)
    for cfg in la_cfgs:
        assert mem.linear_attention_dependency_warning(None, cfg) is None

    # Registered linear-attention profiles fire when packages missing; standard profiles stay silent!
    _mock_specs(has_fla=False, has_cc1d=False)
    for profile_name in ("qwen3_5.json", "qwen3_5_moe.json", "qwen4_exp.json", "glm5_next.json"):
        st = fq_settings.load(fq_settings.DIR / profile_name)
        assert mem.linear_attention_dependency_warning(st, None) is not None, profile_name

    # Standard dense/GQA/MLA/MoE models MUST stay completely silent even with both packages missing!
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
    la_dir = _make_model_headers(tmp_path / "m_la", linear_attention=True)
    llama_dir = _make_model_headers(tmp_path / "m_llama", linear_attention=False)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    orig_find_spec = importlib.util.find_spec

    def _set_missing(missing: bool):
        def _fake(name: str, package=None):
            if name in ("fla", "causal_conv1d"):
                return None if missing else object()
            return orig_find_spec(name, package)
        monkeypatch.setattr(importlib.util, "find_spec", _fake)

    # 1. Missing deps + linear-attention model -> advisory printed on stderr in plan (table, --json, menu) & quantize
    _set_missing(True)
    assert plan_mod.main(["--model", str(la_dir), "--bpw", "4.0"]) == 0
    cap = capsys.readouterr()
    assert "pip install flash-linear-attention causal-conv1d" in cap.err
    assert "FITQ Quantization Plan" in cap.out

    assert plan_mod.main(["--model", str(la_dir), "--bpw", "4.0", "--json"]) == 0
    cap = capsys.readouterr()
    assert json.loads(cap.out)["format"] == "fitq-plan/1"
    assert "pip install flash-linear-attention causal-conv1d" in cap.err

    assert plan_mod.main(["--model", str(la_dir), "--vram", "24GB"]) == 0
    cap = capsys.readouterr()
    assert "FITQ Context Tradeoff Menu" in cap.out
    assert "pip install flash-linear-attention causal-conv1d" in cap.err

    assert quant_mod.main([
        "--model", str(la_dir), "--bpw", "4.0", "--out", str(tmp_path / "out_la"),
        "--text", str(cdir), "--dry-run",
    ]) == 0
    cap = capsys.readouterr()
    assert json.loads(cap.out)["format"] == "fitq-quantize-plan/2"
    assert "pip install flash-linear-attention causal-conv1d" in cap.err

    # 2. Missing deps + standard Llama model -> completely silent!
    assert plan_mod.main(["--model", str(llama_dir), "--bpw", "4.0"]) == 0
    cap = capsys.readouterr()
    assert "flash-linear-attention" not in cap.err and "flash-linear-attention" not in cap.out

    assert quant_mod.main([
        "--model", str(llama_dir), "--bpw", "4.0", "--out", str(tmp_path / "out_llama"),
        "--text", str(cdir), "--dry-run",
    ]) == 0
    cap = capsys.readouterr()
    assert "flash-linear-attention" not in cap.err and "flash-linear-attention" not in cap.out

    # 3. Deps present + linear-attention model -> completely silent!
    _set_missing(False)
    assert plan_mod.main(["--model", str(la_dir), "--bpw", "4.0"]) == 0
    cap = capsys.readouterr()
    assert "flash-linear-attention" not in cap.err

    assert quant_mod.main([
        "--model", str(la_dir), "--bpw", "4.0", "--out", str(tmp_path / "out_la2"),
        "--text", str(cdir), "--dry-run",
    ]) == 0
    cap = capsys.readouterr()
    assert "flash-linear-attention" not in cap.err
