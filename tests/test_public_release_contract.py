# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Public FITQ package contract tests: generic HF model support, defaults, CLI, and clean scope."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_public_scope_excludes_bench_preflight_and_pmprune():
    import fitq
    from fitq.convert.runtime.build import ARCH_KERNELS, KERNELS

    pkg_root = Path(fitq.__file__).resolve().parent
    repo_root = pkg_root.parent
    assert (pkg_root / "heal" / "engine.py").is_file()
    assert not (pkg_root / "bench").exists()
    assert not (pkg_root / "convert" / "preflight").exists()
    assert not (pkg_root / "convert" / "enc" / "pmprune32.cu").exists()
    # FITQ 1.0 kernels and t2..t6 spec modules are permanently removed in FITQ 2.0
    for old_cu in ("pm_viterbi.cu", "pmfast32.cu", "pmsplit.cu", "pmsplit_q2_fused.cu", "pmsplit_sm12x.cu", "syav_fused.cu"):
        assert not (pkg_root / "convert" / "enc" / old_cu).exists(), f"stale 1.0 kernel {old_cu}"
    for old_code in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"):
        assert not (pkg_root / "format" / "specs" / old_code).exists(), f"stale 1.0 spec {old_code}"
    assert (repo_root / "FORMAT.md").is_file()
    assert (repo_root / "check_spec_20.py").is_file()
    assert not (repo_root / "check_spec.py").exists()
    assert set(KERNELS.keys()) == {
        "fitq2_enc",
        "fitq2_v16_fused",
        "fitq2_v8_fused",
        "fitq2_v4_fused",
        "fitq2_fast_cuda",
    }
    assert ARCH_KERNELS == {}


def test_cli_help_and_version():
    import fitq

    r_help = subprocess.run([sys.executable, "-m", "fitq", "--help"], capture_output=True, text=True)
    assert r_help.returncode == 0
    assert "fitq plan" in r_help.stdout
    assert "fitq convert" in r_help.stdout
    assert "fitq verify" in r_help.stdout
    assert "fitq heal" in r_help.stdout

    r_ver = subprocess.run([sys.executable, "-m", "fitq", "--version"], capture_output=True, text=True)
    assert r_ver.returncode == 0
    assert f"fitq {fitq.__version__}" in r_ver.stdout


@pytest.mark.parametrize(
    "model_type,extra_cfg,expect_moe",
    [
        ("qwen2", {}, False),
        ("qwen3", {}, False),
        ("mistral", {}, False),
        ("gemma2", {"final_logit_softcapping": 30.0}, False),
        ("gemma3_text", {"sliding_window": 1024}, False),
        ("qwen3_moe", {"num_experts": 64, "num_experts_per_tok": 8, "moe_intermediate_size": 768}, True),
        ("mixtral", {"num_local_experts": 8, "num_experts_per_tok": 2}, True),
        (
            "deepseek_v3",
            {
                "n_routed_experts": 64,
                "num_experts_per_tok": 6,
                "moe_intermediate_size": 1024,
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 64,
                "scoring_func": "sigmoid",
                "n_group": 8,
            },
            True,
        ),
        (
            "custom_future_llm",
            {"architectures": ["CustomFutureLlmForCausalLM"]},
            False,
        ),
    ],
)
def test_generic_hf_model_detection_and_roles(model_type: str, extra_cfg: dict, expect_moe: bool):
    from fitq.convert.settings import for_config

    cfg = {
        "model_type": model_type,
        "num_hidden_layers": 4,
        "hidden_size": 1024,
        "intermediate_size": 2816,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "vocab_size": 32000,
        **extra_cfg,
    }
    st = for_config(cfg)
    assert st.moe is expect_moe
    assert st.classify("model.layers.0.self_attn.q_proj.weight") == ("attn", "packed")
    assert st.classify("model.layers.0.mlp.down_proj.weight") == ("mlp", "packed")
    assert st.classify("model.layers.0.input_layernorm.weight") == ("norms", "exact")
    # Extra biases & novel norm names should classify cleanly instead of raising UnknownRole
    assert st.classify("model.layers.0.mlp.down_proj.bias") == ("exact_misc", "exact")
    assert st.classify("model.layers.0.custom_extra_layernorm.weight") == ("norms", "exact")
    assert st.classify("model.embed_tokens.weight") == ("embedding", "int8row")
    assert st.classify("lm_head.weight") == ("head", "plain8")


def test_quantize_dry_run_default_text_when_omitted(tmp_path: Path):
    """`fitq convert --model M --bpw 4.0 --out O --dry-run` works with --calib omitted (uses default HF dataset)."""
    import numpy as np
    from safetensors.numpy import save_file

    m = tmp_path / "tiny_qwen3"
    m.mkdir()
    (m / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "num_hidden_layers": 2,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 1024,
                "tie_word_embeddings": True,
            }
        )
    )
    tensors = {
        "model.embed_tokens.weight": np.zeros((1024, 256), dtype=np.float16),
        "model.norm.weight": np.ones((256,), dtype=np.float16),
    }
    for l in range(2):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = np.ones((256,), dtype=np.float16)
        tensors[p + "post_attention_layernorm.weight"] = np.ones((256,), dtype=np.float16)
        tensors[p + "self_attn.q_norm.weight"] = np.ones((64,), dtype=np.float16)
        tensors[p + "self_attn.k_norm.weight"] = np.ones((64,), dtype=np.float16)
        tensors[p + "self_attn.q_proj.weight"] = np.zeros((256, 256), dtype=np.float16)
        tensors[p + "self_attn.k_proj.weight"] = np.zeros((128, 256), dtype=np.float16)
        tensors[p + "self_attn.v_proj.weight"] = np.zeros((128, 256), dtype=np.float16)
        tensors[p + "self_attn.o_proj.weight"] = np.zeros((256, 256), dtype=np.float16)
        tensors[p + "mlp.gate_proj.weight"] = np.zeros((512, 256), dtype=np.float16)
        tensors[p + "mlp.up_proj.weight"] = np.zeros((512, 256), dtype=np.float16)
        tensors[p + "mlp.down_proj.weight"] = np.zeros((256, 512), dtype=np.float16)
    save_file(tensors, str(m / "model.safetensors"))

    out = tmp_path / "out_fitq"
    r = subprocess.run(
        [sys.executable, "-m", "fitq", "quantize", "--model", str(m), "--bpw", "4.0", "--out", str(out), "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"stdout={r.stdout}\nstderr={r.stderr}"
    plan = json.loads(r.stdout)
    assert plan["model_settings"] == "generic_qwen3"
    stage_names = [s["name"] for s in plan["stages"]]
    assert "ingest" in stage_names
    assert "convert" in stage_names
    assert "verify" in stage_names
    assert "heal_train" not in stage_names
    ingest_stage = next(s for s in plan["stages"] if s["name"] == "ingest")
    from fitq.text import ingest as ti

    want_spec, is_bundled = ti.default_calib_source()
    assert ingest_stage["config"]["specs"] == [want_spec]
    if is_bundled:
        assert ingest_stage["config"]["domain_weights"] == ti.DEFAULT_CALIB_DOMAIN_WEIGHTS
        # Explicitly passing the bundled calibration file also keeps the locked 7-domain weights
        r_exp = subprocess.run(
            [
                sys.executable, "-m", "fitq", "convert",
                "--model", str(m), "--bpw", "4.0", "--out", str(out),
                "--calib", want_spec, "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert r_exp.returncode == 0, f"stdout={r_exp.stdout}\nstderr={r_exp.stderr}"
        plan_exp = json.loads(r_exp.stdout)
        ing_exp = next(s for s in plan_exp["stages"] if s["name"] == "ingest")
        assert ing_exp["config"]["domain_weights"] == ti.DEFAULT_CALIB_DOMAIN_WEIGHTS
