# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""End-to-end CPU tests for ``fitq plan ... --time-probe`` and ``fitq.budget.time_probe``."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from fitq import plan as fq_plan
from fitq.budget import automap
from fitq.budget import time_probe as tp


def _make_prebuilt_calib(
    cdir: Path,
    *,
    n_rows: int = 8,
    seq_len: int = 32,
    vocab: int = 256,
    seed: int = 42,
) -> Path:
    cdir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, vocab, (n_rows, seq_len), generator=gen, dtype=torch.int64)
    torch.save(ids, cdir / "tokens.pt")
    ids_sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    kl_mask = torch.ones((n_rows, seq_len), dtype=torch.bool)
    kl_mask[:, :4] = False
    torch.save(kl_mask, cdir / "kl_mask.pt")
    kl_sha = hashlib.sha256(kl_mask.numpy().tobytes()).hexdigest()
    valid_mask = torch.ones((n_rows, seq_len), dtype=torch.bool)
    torch.save(valid_mask, cdir / "valid_mask.pt")
    vm_sha = hashlib.sha256(valid_mask.numpy().tobytes()).hexdigest()
    manifest = {
        "format": "fitq-calib-ingest/1",
        "text_id": f"tp_test_{ids_sha[:12]}",
        "rows": n_rows,
        "base_rows": n_rows,
        "seq_len": seq_len,
        "unbroken_rows": n_rows,
        "stitched_rows": 0,
        "base_stitched_rows": 0,
        "row_domains": ["code" if (i % 2 == 0) else "chat" for i in range(n_rows)],
        "files": {
            "tokens.pt": {"rows": n_rows, "seq_len": seq_len, "ids_sha256": ids_sha},
            "kl_mask.pt": {"rows": n_rows, "seq_len": seq_len, "mask_sha256": kl_sha},
            "valid_mask.pt": {"rows": n_rows, "seq_len": seq_len, "mask_sha256": vm_sha},
        },
    }
    (cdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return cdir


def _make_tiny_dense(mdir: Path, *, n_layers: int = 2, D: int = 64, I: int = 128, V: int = 256) -> Path:
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": D,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "vocab_size": V,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    gen = torch.Generator(device="cpu").manual_seed(101)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16),
        "model.norm.weight": torch.ones((D,), dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn((V, D), generator=gen) * 0.1).to(torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = torch.ones((D,), dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones((D,), dtype=torch.bfloat16)
        for nm, sh in (
            ("self_attn.q_proj.weight", (D, D)),
            ("self_attn.k_proj.weight", (D // 2, D)),
            ("self_attn.v_proj.weight", (D // 2, D)),
            ("self_attn.o_proj.weight", (D, D)),
            ("mlp.gate_proj.weight", (I, D)),
            ("mlp.up_proj.weight", (I, D)),
            ("mlp.down_proj.weight", (D, I)),
        ):
            tensors[p + nm] = (torch.randn(sh, generator=gen) * (1.0 / np.sqrt(sh[1]))).to(torch.bfloat16)
    save_file(tensors, str(mdir / "model.safetensors"))
    return mdir


def _make_tiny_moe(mdir: Path, *, n_layers: int = 2, D: int = 64, I_e: int = 64, E: int = 4, V: int = 256) -> Path:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer

    mdir.mkdir(parents=True, exist_ok=True)
    tc_d = {
        "model_type": "qwen3_5_moe_text",
        "vocab_size": V,
        "hidden_size": D,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": D // 4,
        "linear_value_head_dim": D // 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "moe_intermediate_size": I_e,
        "shared_expert_intermediate_size": I_e,
        "num_experts": E,
        "num_experts_per_tok": 2,
        "rms_norm_eps": 1e-6,
        "layer_types": ["full_attention"] * n_layers,
        "tie_word_embeddings": False,
        "max_position_embeddings": 256,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 2, 2]},
    }
    cfg = Qwen3_5MoeConfig(text_config=tc_d, tie_word_embeddings=False)
    cfg.save_pretrained(mdir)
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (mdir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (mdir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

    tc = cfg.text_config
    gen = torch.Generator(device="cpu").manual_seed(202)
    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": (torch.randn((V, D), generator=gen) * 0.05).to(torch.bfloat16),
        "model.language_model.norm.weight": torch.ones((D,), dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn((V, D), generator=gen) * 0.05).to(torch.bfloat16),
    }
    for l in range(n_layers):
        lay = Qwen3_5MoeDecoderLayer(tc, l)
        g_l = torch.Generator(device="cpu").manual_seed(600 + l)
        for k, v in lay.state_dict().items():
            if v.is_floating_point():
                if v.ndim >= 2:
                    t = (torch.randn(v.shape, generator=g_l) * (1.0 / np.sqrt(max(1, v.shape[-1])))).to(torch.bfloat16)
                else:
                    t = torch.ones(v.shape, dtype=torch.bfloat16)
            else:
                t = v.clone()
            tensors[f"model.language_model.layers.{l}.{k}"] = t
    save_file(tensors, str(mdir / "model.safetensors"))
    return mdir


def _stages_by_name(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["name"]: s for s in doc["stages"]}


def _assert_valid_probe_schema(doc: dict[str, Any]) -> None:
    assert doc["format"] == "fitq-time-probe/1"
    assert isinstance(doc["stages"], list) and len(doc["stages"]) == 5
    for s in doc["stages"]:
        for key in ("name", "active", "measured_probe_s", "scale_factor", "estimated_s", "low_s", "high_s", "mode", "notes"):
            assert key in s, f"stage {s.get('name')} missing key {key}"
        assert isinstance(s["active"], bool)
        if s["active"]:
            assert s["measured_probe_s"] > 0.0
            assert s["estimated_s"] > 0.0
            assert s["low_s"] <= s["estimated_s"] <= s["high_s"]
    assert doc["total_estimated_s"] > 0.0
    assert doc["total_low_s"] <= doc["total_estimated_s"] <= doc["total_high_s"]
    assert isinstance(doc["warnings"], list)
    assert isinstance(doc["hardware"], dict)
    assert "cholesky_mode" in doc["hardware"]


# =============================================================================
# 1. End-to-End CLI Tests (Dense + MoE: standard, --fast-conversion, --heal, --personalize)
# =============================================================================
def test_time_probe_dense_e2e_standard_heal_and_personalize(tmp_path: Path):
    mdir = _make_tiny_dense(tmp_path / "dense_m", n_layers=2)
    cdir = _make_prebuilt_calib(tmp_path / "calib_gen", n_rows=6, seq_len=32, seed=11)
    pdir = _make_prebuilt_calib(tmp_path / "calib_pers", n_rows=6, seq_len=32, seed=22)

    # 1a. Standard Dense (no --heal): structural alloc skips sensitivity, keeps H_out + convert
    r_std = subprocess.run(
        [
            sys.executable, "-m", "fitq", "plan", str(mdir),
            "--bpw", "4.0", "--calib", str(cdir), "--device", "cpu",
            "--time-probe", "--time-probe-rows", "2", "--json",
        ],
        capture_output=True, text=True,
    )
    assert r_std.returncode == 0, f"stderr:\n{r_std.stderr}\nstdout:\n{r_std.stdout}"
    doc_std = json.loads(r_std.stdout)
    _assert_valid_probe_schema(doc_std)
    st_std = _stages_by_name(doc_std)
    assert st_std["sensitivity"]["active"] is False
    assert st_std["hout"]["active"] is True
    assert st_std["convert"]["active"] is True
    assert st_std["heal"]["active"] is False

    # 1b. Dense + --fast-conversion + --heal + --personalize: activates sensitivity (2 passes!), hout, convert, AND heal!
    r_full = subprocess.run(
        [
            sys.executable, "-m", "fitq", "plan", str(mdir),
            "--bpw", "3.5", "--calib", str(cdir), "--personalize", str(pdir),
            "--fast-conversion", "--heal", "--device", "cpu",
            "--time-probe", "--time-probe-rows", "2", "--json",
        ],
        capture_output=True, text=True,
    )
    assert r_full.returncode == 0, f"stderr:\n{r_full.stderr}\nstdout:\n{r_full.stdout}"
    doc_full = json.loads(r_full.stdout)
    _assert_valid_probe_schema(doc_full)
    st_full = _stages_by_name(doc_full)
    assert st_full["sensitivity"]["active"] is True
    assert "gen+pers" in st_full["sensitivity"]["mode"]
    assert st_full["hout"]["active"] is True
    assert st_full["convert"]["active"] is True
    assert "effort=fast" in st_full["convert"]["mode"]
    assert st_full["heal"]["active"] is True
    assert st_full["heal"]["mode"] in ("resident", "offload", "stream")
    assert doc_full["heal_vram_plan"]["weight_mode"] == st_full["heal"]["mode"]

    # Plain-English table formatting works cleanly
    tbl = tp.format_time_probe_table(doc_full)
    assert "FITQ 2.0 Real-Hardware Timing Probe" in tbl
    assert "TOTAL ETA" in tbl
    assert "Heal mode:" in tbl


def test_time_probe_moe_standard_vs_fast_conversion_and_heal(tmp_path: Path):
    """Proof: standard MoE has hout active=True; MoE --fast-conversion has hout active=False; --heal activates heal."""
    mdir = _make_tiny_moe(tmp_path / "moe_m", n_layers=2)
    cdir = _make_prebuilt_calib(tmp_path / "calib_moe", n_rows=6, seq_len=32, seed=33)

    # Standard MoE: sensitivity=True, hout=True, convert=True, heal=False
    r_std = subprocess.run(
        [
            sys.executable, "-m", "fitq", "plan", str(mdir),
            "--bpw", "3.5", "--calib", str(cdir), "--device", "cpu",
            "--time-probe", "--time-probe-rows", "2", "--json",
        ],
        capture_output=True, text=True,
    )
    assert r_std.returncode == 0, f"stderr:\n{r_std.stderr}"
    doc_std = json.loads(r_std.stdout)
    _assert_valid_probe_schema(doc_std)
    st_std = _stages_by_name(doc_std)
    assert st_std["sensitivity"]["active"] is True
    assert st_std["hout"]["active"] is True
    assert st_std["convert"]["active"] is True
    assert "twosided" in st_std["convert"]["mode"]
    assert st_std["heal"]["active"] is False

    # MoE --fast-conversion + --heal: sensitivity=True (128x2), hout=False, convert=True (onesided), heal=True
    r_fast = subprocess.run(
        [
            sys.executable, "-m", "fitq", "plan", str(mdir),
            "--bpw", "3.5", "--calib", str(cdir), "--fast-conversion", "--heal", "--device", "cpu",
            "--time-probe", "--time-probe-rows", "2", "--json",
        ],
        capture_output=True, text=True,
    )
    assert r_fast.returncode == 0, f"stderr:\n{r_fast.stderr}"
    doc_fast = json.loads(r_fast.stdout)
    _assert_valid_probe_schema(doc_fast)
    st_fast = _stages_by_name(doc_fast)
    assert st_fast["sensitivity"]["active"] is True
    assert "128x2" in st_fast["sensitivity"]["mode"]
    assert st_fast["hout"]["active"] is False
    assert st_fast["hout"]["estimated_s"] == 0.0
    assert st_fast["convert"]["active"] is True
    assert "onesided" in st_fast["convert"]["mode"]
    assert st_fast["heal"]["active"] is True
    assert st_fast["heal"]["mode"] == "resident"
    assert doc_fast["heal_vram_plan"]["weight_mode"] == "resident"


# =============================================================================
# 2. Heal Mode Detection (resident vs offload vs stream) & q_bytes Exclusion
# =============================================================================
def test_heal_mode_selection_resident_offload_stream_and_qbytes_exclusion(tmp_path: Path, monkeypatch):
    """Verify --heal surfaces resident, offload, and stream cleanly and excludes table/vision/mtp from q_bytes."""
    from fitq.heal import engine as heal_eng

    mdir = _make_tiny_dense(tmp_path / "dense_hm", n_layers=2)
    cdir = _make_prebuilt_calib(tmp_path / "calib_hm", n_rows=4, seq_len=32, seed=44)
    opts = fq_plan.parse_targeting_options(fq_plan.parser().parse_args([str(mdir), "--bpw", "4.0"]))

    # Verify estimate_planned_heal_q_bytes excludes table/table_const/vision/mtp
    info = automap.inspect_model(mdir)
    q_base, n_l, is_moe = tp.estimate_planned_heal_q_bytes(info)
    assert q_base > 0 and n_l == 2 and is_moe is False

    class _FakeUnit:
        def __init__(self, role: str, numel: int):
            self.role = role
            self.numel = numel
            self.keys = ()
            self.is_expert = False

    info_with_extras = dict(info)
    info_with_extras["units"] = [
        *info["units"],
        _FakeUnit("table", 500_000_000),
        _FakeUnit("table_const", 10_000_000),
        _FakeUnit("vision", 100_000_000),
        _FakeUnit("mtp", 80_000_000),
    ]
    q_with_extras, _, _ = tp.estimate_planned_heal_q_bytes(info_with_extras)
    assert q_with_extras == q_base, f"Expected host tables/vision/mtp excluded ({q_base}), got {q_with_extras}"

    # Verify resident, offload, and stream modes all run through _benchmark_heal_stage and surface exact mode
    real_plan_vram = heal_eng.plan_vram_config
    for forced_mode in ("resident", "offload", "stream"):
        def _patched_plan(*args, _fm=forced_mode, **kwargs):
            vp = real_plan_vram(*args, **kwargs)
            vp["weight_mode"] = _fm
            vp["offload_q"] = (_fm == "offload")
            vp["stream_packed"] = (_fm == "stream")
            vp["pin_offload_q"] = False
            return vp

        monkeypatch.setattr(heal_eng, "plan_vram_config", _patched_plan)
        res = tp.run_time_probe(
            mdir, opts, probe_rows=2, device="cpu", calib_specs=[str(cdir)], heal=True,
        )
        st = _stages_by_name(res)
        assert st["heal"]["active"] is True
        assert st["heal"]["mode"] == forced_mode
        assert res["heal_vram_plan"]["weight_mode"] == forced_mode
        if forced_mode in ("offload", "stream"):
            assert any(forced_mode in w for w in res["warnings"]), f"expected warning for {forced_mode}: {res['warnings']}"


# =============================================================================
# 3. Planted-Control Scaling Proof (Proportionality to Layer Count & Row Count)
# =============================================================================
def test_planted_control_scaling_proportional_to_layers_and_rows(tmp_path: Path, monkeypatch):
    """Planted control: fixed synthetic probe durations scale strictly proportionally with target rows and n_layers."""
    mdir_2l = _make_tiny_dense(tmp_path / "m_2l", n_layers=2)
    mdir_6l = _make_tiny_dense(tmp_path / "m_6l", n_layers=6)
    cdir_16 = _make_prebuilt_calib(tmp_path / "c_16", n_rows=16, seq_len=32, seed=55)
    cdir_64 = _make_prebuilt_calib(tmp_path / "c_64", n_rows=64, seq_len=32, seed=66)

    # Plant fixed deterministic stage timings (1.0s each, 0.2s capture + 0.8s dense round) so scaling math is isolated!
    def _fake_subproc(module: str, argv: list[str], *, stage_name: str, extra_env=None):
        if stage_name == "convert" and "--work" in argv:
            wdir = Path(argv[argv.index("--work") + 1])
            pdir = wdir / "prof"
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "lead_1.json").write_text(
                json.dumps({
                    "format": "convprof/1",
                    "pid": 1,
                    "sections": {
                        "capture.base": {"s": 0.2, "packing_s": 0.0, "n": 1},
                        "capture.hessians": {"s": 0.0, "packing_s": 0.0, "n": 1},
                        "dense.prep": {"s": 0.3, "packing_s": 0.0, "n": 1},
                        "dense.round_items": {"s": 0.5, "packing_s": 0.5, "n": 1},
                        "lead.quantise_layer": {"s": 0.8, "packing_s": 0.5, "n": 1},
                    },
                }),
                encoding="utf-8",
            )
        return 1.0, "", ""

    monkeypatch.setattr(tp, "_run_probe_subprocess", _fake_subproc)

    opts_2l = fq_plan.parse_targeting_options(
        fq_plan.parser().parse_args([str(mdir_2l), "--bpw", "4.0", "--sensitivity-method", "fisher"])
    )
    opts_6l = fq_plan.parse_targeting_options(
        fq_plan.parser().parse_args([str(mdir_6l), "--bpw", "4.0", "--sensitivity-method", "fisher"])
    )

    res_2l_16 = tp.run_time_probe(mdir_2l, opts_2l, probe_rows=4, device="cpu", calib_specs=[str(cdir_16)])
    res_2l_64 = tp.run_time_probe(mdir_2l, opts_2l, probe_rows=4, device="cpu", calib_specs=[str(cdir_64)])
    res_6l_16 = tp.run_time_probe(mdir_6l, opts_6l, probe_rows=4, device="cpu", calib_specs=[str(cdir_16)])

    st_2l_16 = _stages_by_name(res_2l_16)
    st_2l_64 = _stages_by_name(res_2l_64)
    st_6l_16 = _stages_by_name(res_6l_16)

    # Row-count proportionality: 64 rows vs 16 rows -> EXACT 4.0x H_out ETA!
    hout_ratio = st_2l_64["hout"]["estimated_s"] / st_2l_16["hout"]["estimated_s"]
    assert hout_ratio == pytest.approx(4.0, rel=1e-3), f"Expected 4.0x H_out scaling, got {hout_ratio}"
    assert st_2l_64["hout"]["scale_factor"] == pytest.approx(4.0 * st_2l_16["hout"]["scale_factor"], rel=1e-3)

    # Layer-count proportionality: 6 layers vs 2 layers -> 3.0x layer compute in convert!
    conv_2l_proj = st_2l_16["convert"]["breakdown_s"]["projected_capture_s"] + st_2l_16["convert"]["breakdown_s"]["projected_round_s"]
    conv_6l_proj = st_6l_16["convert"]["breakdown_s"]["projected_capture_s"] + st_6l_16["convert"]["breakdown_s"]["projected_round_s"]
    layer_ratio = conv_6l_proj / conv_2l_proj
    assert layer_ratio == pytest.approx(3.0, rel=1e-3), f"Expected 3.0x convert layer scaling, got {layer_ratio}"
    assert st_6l_16["convert"]["estimated_s"] > 2.5 * st_2l_16["convert"]["estimated_s"]


# =============================================================================
# 4. Temp Scratch Cleanup (Normal Completion AND Planted Exception)
# =============================================================================
def test_temp_scratch_cleaned_on_normal_and_exception(tmp_path: Path, monkeypatch):
    mdir = _make_tiny_dense(tmp_path / "m_clean", n_layers=2)
    cdir = _make_prebuilt_calib(tmp_path / "c_clean", n_rows=4, seq_len=32, seed=77)
    scratch_parent = tmp_path / "scratch_watch"
    scratch_parent.mkdir(parents=True, exist_ok=True)
    opts = fq_plan.parse_targeting_options(fq_plan.parser().parse_args([str(mdir), "--bpw", "4.0"]))

    # Normal completion -> zero leftover scratch dirs
    res = tp.run_time_probe(
        mdir, opts, probe_rows=2, device="cpu", calib_specs=[str(cdir)], scratch_parent=scratch_parent,
    )
    assert res["total_estimated_s"] > 0.0
    assert list(scratch_parent.iterdir()) == [], f"Leftover scratch after normal run: {list(scratch_parent.iterdir())}"

    # Planted exception mid-probe -> MUST fail loudly AND still clean up 100% of scratch dirs!
    def _boom(*_a, **_kw):
        raise tp.TimeProbeError("planted stage failure")

    monkeypatch.setattr(tp, "_run_probe_subprocess", _boom)
    with pytest.raises(tp.TimeProbeError, match="planted stage failure"):
        tp.run_time_probe(
            mdir, opts, probe_rows=2, device="cpu", calib_specs=[str(cdir)], scratch_parent=scratch_parent,
        )
    assert list(scratch_parent.iterdir()) == [], f"Leftover scratch after exception: {list(scratch_parent.iterdir())}"


# =============================================================================
# 5. CLI --help & Invalid-Arg Refusals
# =============================================================================
def test_plan_time_probe_help_and_invalid_arg_refusals(tmp_path: Path):
    r_help = subprocess.run([sys.executable, "-m", "fitq", "plan", "--help"], capture_output=True, text=True)
    assert r_help.returncode == 0
    for f in ("--time-probe", "--heal", "--calib", "--gpus", "--help-all"):
        assert f in r_help.stdout, f"missing {f} in fitq plan --help"

    r_all = subprocess.run([sys.executable, "-m", "fitq", "plan", "--help-all"], capture_output=True, text=True)
    assert r_all.returncode == 0
    for f in ("--time-probe-rows", "--starts", "--device"):
        assert f in r_all.stdout, f"missing {f} in fitq plan --help-all"

    # Missing model directory refused loudly (non-zero)
    r_missing = subprocess.run(
        [sys.executable, "-m", "fitq", "plan", str(tmp_path / "does_not_exist"), "--bpw", "4.0", "--time-probe", "--device", "cpu"],
        capture_output=True, text=True,
    )
    assert r_missing.returncode != 0
    assert "not found" in r_missing.stderr.lower()

    # Invalid --time-probe-rows <= 0 refused loudly
    mdir = _make_tiny_dense(tmp_path / "m_badarg", n_layers=2)
    cdir = _make_prebuilt_calib(tmp_path / "c_badarg", n_rows=4, seq_len=32)
    r_bad_rows = subprocess.run(
        [
            sys.executable, "-m", "fitq", "plan", str(mdir), "--bpw", "4.0",
            "--calib", str(cdir), "--device", "cpu", "--time-probe", "--time-probe-rows", "0",
        ],
        capture_output=True, text=True,
    )
    assert r_bad_rows.returncode != 0
    assert "time-probe-rows" in r_bad_rows.stderr.lower()

    # Invalid --starts refused loudly
    r_bad_starts = subprocess.run(
        [sys.executable, "-m", "fitq", "plan", str(mdir), "--bpw", "4.0", "--starts", "3"],
        capture_output=True, text=True,
    )
    assert r_bad_starts.returncode != 0
