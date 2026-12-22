# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for torch-free CPU-only CLI commands (probe, plan, verify, convert --help)
and CPU-only PyTorch CUDA warning in ``fitq probe``."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import types
from pathlib import Path

from fitq import probe as fq_probe

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_without_torch(cli_args: list[str], *, env_extra: dict[str, str] | None = None, mock_nvidia_smi: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``fitq.cli.main(cli_args)`` in a clean subprocess with ``torch`` imports blocked via ``sys.meta_path``."""
    bootstrap = r"""
import importlib.abc, os, subprocess, sys

class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError(f"No module named '{fullname}' (blocked by test)")
        return None

sys.meta_path.insert(0, _BlockTorch())
for k in list(sys.modules):
    if k == "torch" or k.startswith("torch."):
        del sys.modules[k]

mock_smi = os.environ.get("_FITQ_TEST_MOCK_NVIDIA_SMI")
if mock_smi is not None:
    import shutil
    _orig_which = shutil.which
    _orig_run = subprocess.run
    shutil.which = lambda name, *a, **kw: ("/usr/bin/nvidia-smi" if name == "nvidia-smi" else _orig_which(name, *a, **kw))
    def _fake_run(cmd, *a, **kw):
        if cmd and "nvidia-smi" in str(cmd[0]):
            return subprocess.CompletedProcess(cmd, 0, stdout=mock_smi, stderr="")
        return _orig_run(cmd, *a, **kw)
    subprocess.run = _fake_run

from fitq.cli import main
rc = main(sys.argv[1:])
raise SystemExit(rc)
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    if mock_nvidia_smi is not None:
        env["_FITQ_TEST_MOCK_NVIDIA_SMI"] = mock_nvidia_smi
        env.pop("CUDA_VISIBLE_DEVICES", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-c", bootstrap, *cli_args],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def _make_header_only_model(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    D, V = 256, 1024
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": D,
        "intermediate_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": V,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [V, D], "data_offsets": [0, 0]},
        "model.norm.weight": {"dtype": "BF16", "shape": [D], "data_offsets": [0, 0]},
        "lm_head.weight": {"dtype": "BF16", "shape": [V, D], "data_offsets": [0, 0]},
    }
    for l in range(2):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = {"dtype": "BF16", "shape": [D, D], "data_offsets": [0, 0]}
        tensors[p + "self_attn.k_proj.weight"] = {"dtype": "BF16", "shape": [D // 2, D], "data_offsets": [0, 0]}
        tensors[p + "self_attn.v_proj.weight"] = {"dtype": "BF16", "shape": [D // 2, D], "data_offsets": [0, 0]}
        tensors[p + "self_attn.o_proj.weight"] = {"dtype": "BF16", "shape": [D, D], "data_offsets": [0, 0]}
        tensors[p + "mlp.gate_proj.weight"] = {"dtype": "BF16", "shape": [512, D], "data_offsets": [0, 0]}
        tensors[p + "mlp.up_proj.weight"] = {"dtype": "BF16", "shape": [512, D], "data_offsets": [0, 0]}
        tensors[p + "mlp.down_proj.weight"] = {"dtype": "BF16", "shape": [D, 512], "data_offsets": [0, 0]}
        tensors[p + "input_layernorm.weight"] = {"dtype": "BF16", "shape": [D], "data_offsets": [0, 0]}
        tensors[p + "post_attention_layernorm.weight"] = {"dtype": "BF16", "shape": [D], "data_offsets": [0, 0]}
    raw = json.dumps(tensors).encode("utf-8")
    (model_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    return model_dir


def test_cpu_only_commands_run_without_torch(tmp_path: Path):
    """probe (with NVIDIA GPU), verify, plan, and convert --help all exit 0 when torch is absent."""
    # 1. fitq convert --help
    r_help = _run_without_torch(["convert", "--help"])
    assert r_help.returncode == 0, f"stdout={r_help.stdout}\nstderr={r_help.stderr}"
    assert "--bpw" in r_help.stdout

    # 2. fitq probe --json with mocked NVIDIA GPU (exercises _classify_fp64_tier + host RAM without torch)
    smi_line = "0, NVIDIA RTX 4090, 24564, 24000, 8.9, GPU-11111111-2222-3333-4444-555555555555\n"
    r_probe = _run_without_torch(["probe", "--json"], mock_nvidia_smi=smi_line)
    assert r_probe.returncode == 0, f"stdout={r_probe.stdout}\nstderr={r_probe.stderr}"
    pdoc = json.loads(r_probe.stdout)
    assert pdoc["backend"] == "cuda"
    assert pdoc["gpu_count"] == 1
    assert pdoc["packages"]["torch"] is None
    assert pdoc["packages"]["torch_cuda"] is False
    # Must NOT blindly recommend --device cuda when torch is absent
    assert pdoc["recommended_device"] == "cpu"
    assert any("pip install" in w for w in pdoc.get("warnings") or [])

    # 3. fitq verify vectors_v2/sharded and vectors_v2/single
    r_ver = _run_without_torch(["verify", str(REPO_ROOT / "vectors_v2" / "sharded"), "--json"])
    assert r_ver.returncode == 0, f"stdout={r_ver.stdout}\nstderr={r_ver.stderr}"
    vdoc = json.loads(r_ver.stdout)
    assert vdoc["ok"] is True

    r_ver_s = _run_without_torch(["verify", str(REPO_ROOT / "vectors_v2" / "single"), "--json"])
    assert r_ver_s.returncode == 0, f"stdout={r_ver_s.stdout}\nstderr={r_ver_s.stderr}"
    assert json.loads(r_ver_s.stdout)["ok"] is True

    # 4. fitq plan MODEL --bpw 4.0 --json
    mdir = _make_header_only_model(tmp_path / "tiny_llama")
    r_plan = _run_without_torch(["plan", str(mdir), "--bpw", "4.0", "--json"])
    assert r_plan.returncode == 0, f"stdout={r_plan.stdout}\nstderr={r_plan.stderr}"
    pldoc = json.loads(r_plan.stdout)
    assert pldoc["format"] == "fitq-plan/1"
    assert pldoc["summary"]["predicted_bpw"] > 0


def test_probe_warns_and_avoids_cuda_rec_with_cpu_only_torch(monkeypatch):
    """When NVIDIA GPU is visible via nvidia-smi but torch is CPU-only, probe must not recommend --device cuda."""
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.6.0+cpu"
    fake_torch.version = types.SimpleNamespace(cuda=None, hip=None)
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(fq_probe, "_module_present", lambda name: name == "torch")
    monkeypatch.setattr(fq_probe, "_query_rocm_gpus", lambda: [])
    monkeypatch.setattr(fq_probe, "_detect_apple_mps", lambda: None)
    monkeypatch.setattr(
        fq_probe,
        "_query_nvidia_smi_detailed",
        lambda: [{
            "id": "0",
            "name": "NVIDIA RTX 4090",
            "uuid": "GPU-11111111-2222-3333-4444-555555555555",
            "vram_total_gib": 24.0,
            "vram_free_gib": 23.5,
            "compute_capability": "8.9",
            "fp64_tier": "1/64",
            "is_low_fp64": True,
        }],
    )

    info = fq_probe.probe_hardware()
    assert info["backend"] == "cuda"
    assert info["gpu_count"] == 1
    assert info["packages"]["torch"] == "2.6.0+cpu"
    assert info["packages"]["torch_cuda"] is False
    assert info["recommended_device"] == "cpu"
    assert fq_probe.detect_best_device(probe=info) == "cpu"
    assert any("CPU-only" in w and "pip install" in w for w in info["warnings"])

    tbl = fq_probe.format_probe_table(info)
    assert "recommended --device cuda" not in tbl
    assert "recommended --device cpu" in tbl
    assert "CPU-only" in tbl
    assert "WARNING:" in tbl
