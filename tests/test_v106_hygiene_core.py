# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & planted-fault tests for --max-host-ram, layer.py dense dedup/live-VRAM offload, and model-agnostic history detection."""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.numpy import save_file

from fitq import eval_shards as fq_eval_shards
from fitq import quantize as fq_quantize
from fitq.budget.probe_math import _default_stream_ram_cap_bytes
from fitq.convert import layer as fq_layer
from fitq.convert import runner as fq_runner


def test_parse_byte_size_and_planted_invalid_controls():
    assert fq_runner.parse_byte_size("64G") == 64 << 30
    assert fq_runner.parse_byte_size("64GiB") == 64 << 30
    assert fq_runner.parse_byte_size("512M") == 512 << 20
    assert fq_runner.parse_byte_size("1.5G") == int(1.5 * (1 << 30))
    assert fq_runner.parse_byte_size("1048576") == 1048576
    assert fq_runner.parse_byte_size(2048) == 2048

    # Planted-fault RED controls
    for bad in ("0", "-8G", "64X", "nan", "inf", "", "abc", False):
        with pytest.raises(ValueError):
            fq_runner.parse_byte_size(bad)


def test_max_host_ram_caps_available_ram_and_sens_stream_budget(tmp_path: Path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       262144000 kB\nMemAvailable:   200000000 kB\n", encoding="utf-8")
    no_cg = tmp_path / "missing"

    raw = fq_runner.available_host_ram_bytes(
        meminfo_path=meminfo, cgroup_v2_max=no_cg, cgroup_v2_cur=no_cg, cgroup_v1_lim=no_cg, cgroup_v1_use=no_cg,
    )
    assert raw == 200_000_000 * 1024

    # Explicit parameter cap
    capped = fq_runner.available_host_ram_bytes(
        meminfo_path=meminfo, cgroup_v2_max=no_cg, cgroup_v2_cur=no_cg, cgroup_v1_lim=no_cg, cgroup_v1_use=no_cg,
        max_host_ram_bytes=64 << 30,
    )
    assert capped == 64 << 30

    # Env var cap
    monkeypatch.setenv("FITQ_MAX_HOST_RAM_BYTES", "48G")
    capped_env = fq_runner.available_host_ram_bytes(
        meminfo_path=meminfo, cgroup_v2_max=no_cg, cgroup_v2_cur=no_cg, cgroup_v1_lim=no_cg, cgroup_v1_use=no_cg,
    )
    assert capped_env == 48 << 30
    monkeypatch.delenv("FITQ_MAX_HOST_RAM_BYTES", raising=False)

    # Sensitivity stream RAM cap honors both --max-host-ram and FITQ_SENS_STREAM_RAM_CAP_BYTES
    uncapped_s = fq_runner.resolve_sens_stream_ram_cap_bytes(
        256 << 30, 4, extra_per_shard_bytes=0, shm_cache_bytes=0, default_cap_fn=_default_stream_ram_cap_bytes,
    )
    capped_s = fq_runner.resolve_sens_stream_ram_cap_bytes(
        256 << 30, 4, extra_per_shard_bytes=0, shm_cache_bytes=0, default_cap_fn=_default_stream_ram_cap_bytes,
        max_host_ram_bytes=64 << 30,
    )
    assert capped_s < uncapped_s
    # Explicit FITQ_SENS_STREAM_RAM_CAP_BYTES tighter than --max-host-ram wins
    tight_env = fq_runner.resolve_sens_stream_ram_cap_bytes(
        256 << 30, 4, extra_per_shard_bytes=0, shm_cache_bytes=0, default_cap_fn=_default_stream_ram_cap_bytes,
        raw_env_cap=str(2 << 30), max_host_ram_bytes=64 << 30,
    )
    assert tight_env == 2 << 30
    # Explicit FITQ_SENS_STREAM_RAM_CAP_BYTES larger than --max-host-ram/shards is clamped by --max-host-ram
    clamped_env = fq_runner.resolve_sens_stream_ram_cap_bytes(
        256 << 30, 4, extra_per_shard_bytes=0, shm_cache_bytes=0, default_cap_fn=_default_stream_ram_cap_bytes,
        raw_env_cap=str(32 << 30), max_host_ram_bytes=64 << 30,
    )
    assert clamped_env == 16 << 30
    # Planted-fault RED control: invalid FITQ_SENS_STREAM_RAM_CAP_BYTES raises
    with pytest.raises(ValueError, match="FITQ_SENS_STREAM_RAM_CAP_BYTES"):
        fq_runner.resolve_sens_stream_ram_cap_bytes(
            256 << 30, 4, extra_per_shard_bytes=0, shm_cache_bytes=0, default_cap_fn=_default_stream_ram_cap_bytes,
            raw_env_cap="not_an_int",
        )


def test_quantize_cli_max_host_ram_threads_into_plan_and_sensitivity_argv(tmp_path: Path):
    m = tmp_path / "tiny_dense"
    m.mkdir()
    (m / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 2, "hidden_size": 256, "intermediate_size": 512,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024,
    }), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": np.zeros((1024, 256), dtype=np.float16),
        "model.norm.weight": np.ones((256,), dtype=np.float16),
        "lm_head.weight": np.zeros((1024, 256), dtype=np.float16),
    }
    for l in range(2):
        p = f"model.layers.{l}."
        for n, sh in (
            ("self_attn.q_proj.weight", (256, 256)), ("self_attn.k_proj.weight", (128, 256)),
            ("self_attn.v_proj.weight", (128, 256)), ("self_attn.o_proj.weight", (256, 256)),
            ("mlp.gate_proj.weight", (512, 256)), ("mlp.up_proj.weight", (512, 256)),
            ("mlp.down_proj.weight", (256, 512)),
        ):
            tensors[p + n] = np.zeros(sh, dtype=np.float16)
        tensors[p + "input_layernorm.weight"] = np.ones((256,), dtype=np.float16)
        tensors[p + "post_attention_layernorm.weight"] = np.ones((256,), dtype=np.float16)
    save_file(tensors, str(m / "model.safetensors"))

    cdir = tmp_path / "calib"
    cdir.mkdir()
    ids = torch.randint(0, 1024, (4, 32), dtype=torch.int64)
    torch.save(ids, cdir / "tokens.pt")
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": "t1", "rows": 4, "base_rows": 4, "seq_len": 32,
        "files": {"tokens.pt": {"rows": 4, "seq_len": 32}},
    }), encoding="utf-8")

    args = fq_quantize.parser().parse_args([
        "--model", str(m), "--bpw", "4.0", "--sensitivity-method", "fisher",
        "--out", str(tmp_path / "out"), "--calib", str(cdir),
        "--max-host-ram", "64G", "--dry-run",
    ])
    plan = fq_quantize.build_plan(args)
    assert plan["max_host_ram_bytes"] == 64 << 30
    sens_stage = next(s for s in plan["stages"] if s["name"] == "sensitivity")
    assert "--max-host-ram" in sens_stage["argv"]
    idx = sens_stage["argv"].index("--max-host-ram")
    assert sens_stage["argv"][idx + 1] == str(64 << 30)

    # Planted-fault RED control: invalid --max-host-ram refuses with QuantizeError
    bad_args = fq_quantize.parser().parse_args([
        "--model", str(m), "--bpw", "4.0", "--out", str(tmp_path / "out2"), "--text", str(cdir),
        "--max-host-ram", "nope", "--dry-run",
    ])
    with pytest.raises(fq_quantize.QuantizeError, match="--max-host-ram"):
        fq_quantize.build_plan(bad_args)


def test_layer_classify_dense_linear_dedup_and_no_hardcoded_24576():
    """round_dense and plan_dense_tasks share _classify_dense_linear (exact pstats parity) and drop hardcoded 24576."""
    layer_src = Path(fq_layer.__file__).read_text(encoding="utf-8")
    assert "24576" not in layer_src, "hardcoded 24576 threshold must be replaced with runner.wide_fp64_to_host"
    assert hasattr(fq_layer, "_classify_dense_linear")

    class _FakeLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(32, 32, bias=False)
            self.self_attn.k_proj = nn.Linear(32, 32, bias=False)
            self.self_attn.zero_proj = nn.Linear(32, 32, bias=False)
            nn.init.ones_(self.self_attn.q_proj.weight)
            nn.init.ones_(self.self_attn.k_proj.weight)
            nn.init.zeros_(self.self_attn.zero_proj.weight)

    class _FakeProtect:
        mode = "auto"

        def __init__(self):
            self.would = {}

        def decide(self, role, cur, share, nbytes, numel, mapped=False, **kwargs):
            if share < 0.5:
                return "exact", {"protected": "exact", "protect_from": "plain8", "protect_why": "tiny", "share": share, "delta_bytes": 0}
            return "plain8", {"protected": "plain8", "protect_from": "t4", "protect_why": "floor", "share": share, "delta_bytes": 16}

    layer = _FakeLayer()
    hres = {
        "leader": {
            "self_attn.q_proj": "self_attn.q_proj",
            "self_attn.k_proj": "self_attn.k_proj",
            "self_attn.zero_proj": "self_attn.zero_proj",
        },
        "H": {
            "self_attn.q_proj": torch.eye(32),
            "self_attn.k_proj": torch.eye(32),
            "self_attn.zero_proj": torch.eye(32),
        },
        "n": {
            "self_attn.q_proj": 100,
            "self_attn.k_proj": 10,
            "self_attn.zero_proj": 100,
        },
        "n_tok": 100,
    }
    ctx = types.SimpleNamespace(
        settings=None,
        choice_of=lambda role, unit: "plain8",
        protect=_FakeProtect(),
        width_choice={},
        twosided=False,
        dense_twosided=False,
        onesided=set(),
        shared_expert_inputs=set(),
        experts_module="mlp.experts",
        in_rot_shared=False,
    )
    st_fake = types.SimpleNamespace(
        linear_role=lambda name, l: "attn",
        checkpoint_local=lambda name: name,
    )
    ctx.settings = st_fake

    planned = fq_layer.plan_dense_tasks(layer, 0, "model.layers.0.", "L0", hres, None, ctx, lambda *_: None)
    assert planned["order"] == ["self_attn.q_proj"]
    assert "model.layers.0.self_attn.k_proj" in planned["pstats_exact"]
    assert "model.layers.0.self_attn.zero_proj" in planned["pstats_exact"]
    assert planned["pstats_exact"]["model.layers.0.self_attn.zero_proj"]["protect_why"] == "all_zero"
    # Direct _classify_dense_linear call for floored q_proj returns BOTH entry AND pstat (no divergence!)
    unit_q, ent_q, pstat_q = fq_layer._classify_dense_linear(
        layer, "self_attn.q_proj", 0, "model.layers.0.", "L0", hres, None, ctx, 100, lambda n: n, lambda *_: None,
    )
    assert unit_q == "model.layers.0.self_attn.q_proj"
    assert ent_q is not None and ent_q["c"] == "plain8"
    assert pstat_q is not None and pstat_q["protect_why"] == "floor"


def test_model_dir_uses_eager_or_history_via_settings_without_hardcoded_family(tmp_path: Path):
    """_model_dir_uses_eager_or_history derives history from ModelSettings carry_stream (zero hardcoded family names)."""
    mdir = tmp_path / "custom_attn_res"
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps({
        "model_type": "_custom_future_attn_res",
        "num_hidden_layers": 8,
        "hidden_size": 256,
    }), encoding="utf-8")
    prof_path = tmp_path / "custom_attn_res.json"
    prof_path.write_text(json.dumps({
        "format": "fitq-model/1",
        "name": "_custom_future_attn_res",
        "match": {"model_type": ["_custom_future_attn_res"]},
        "prefix": "model.",
        "roles": [],
        "linear_roles": {},
        "rounding": {"onesided": [], "shared_expert_inputs": []},
        "engine_groups": [],
        "budget": {"groups": {}, "group_patterns": []},
        "architecture": {
            "code_path": "decoder",
            "transformers_module": None,
            "classes": {},
            "text_config": None,
            "layer_types": {"full_attention": "create_causal_mask"},
            "default_layer_type": "full_attention",
            "moe": False,
            "embedding": "embed_tokens.weight",
            "final_norm": "norm.weight",
            "head": "lm_head.weight",
            "drafting": None,
            "no_grad_linears": [],
            "inmemory": False,
            "carry_stream": {"kind": "attn_res"},
        },
        "config_keys": {"layers": ["num_hidden_layers"], "hidden_size": ["hidden_size"]},
        "chat_template": {"file": None, "roles": {}, "tool_call": {}, "stop": []},
        "sampling": {"thinking": None, "plain": None, "template_kwargs": {}, "source": "test"},
        "memory": {"kv_bytes_per_token": "0", "state_gib_per_seq": 0.0, "runtime_base_gib": 1.0},
    }), encoding="utf-8")
    assert fq_eval_shards._model_dir_uses_eager_or_history(mdir, model_settings=prof_path) is True


def test_fp64_gram_add_and_blocked_symmetrize_exact():
    """In-place FP64 Gram accumulation and blocked symmetrization match exact (X.T @ X) without a full D x D copy."""
    from fitq.convert.syrk import _fp64_gram, _fp64_gram_add_, _symmetrize_inplace

    g = torch.Generator().manual_seed(42)
    X = torch.randn(37, 96, generator=g, dtype=torch.float32)
    ref = (X.double().T @ X.double())
    ref = (ref + ref.T).mul(0.5)

    acc = torch.zeros(96, 96, dtype=torch.float64)
    _fp64_gram_add_(acc, X[:19])
    _fp64_gram_add_(acc, X[19:])
    _symmetrize_inplace(acc)
    assert torch.allclose(acc, ref, atol=1e-11, rtol=1e-11)
    assert torch.equal(acc, acc.T)

    # Exercise the blocked path (> 64 MiB threshold) directly via a small monkeypatch of math isn't needed:
    # test exact symmetry on a deliberate asymmetric matrix with the helper.
    A = torch.randn(130, 130, generator=g, dtype=torch.float64)
    expected = (A + A.T).mul(0.5)
    assert not torch.equal(A, expected)  # planted asymmetry control
    out = _symmetrize_inplace(A.clone())
    assert torch.equal(out, expected)
    assert torch.allclose(_fp64_gram(X), ref, atol=1e-11, rtol=1e-11)
