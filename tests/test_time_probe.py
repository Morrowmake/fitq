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
    assert "+fused H_out" in st_full["sensitivity"]["mode"]
    assert st_full["hout"]["active"] is False
    assert st_full["hout"]["mode"] == "fused"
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
    """Proof: standard MoE and MoE --fast-conversion both fuse H_out into sensitivity (2-sided convert); --heal activates heal."""
    mdir = _make_tiny_moe(tmp_path / "moe_m", n_layers=2)
    cdir = _make_prebuilt_calib(tmp_path / "calib_moe", n_rows=6, seq_len=32, seed=33)

    # Standard MoE: sensitivity=True (+fused H_out), standalone hout=False (fused), convert=True (twosided), heal=False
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
    assert "+fused H_out" in st_std["sensitivity"]["mode"]
    assert st_std["hout"]["active"] is False
    assert st_std["hout"]["mode"] == "fused"
    assert st_std["convert"]["active"] is True
    assert "twosided" in st_std["convert"]["mode"]
    assert st_std["heal"]["active"] is False

    # MoE --fast-conversion + --heal: sensitivity=True (128x2+fused H_out), standalone hout=False (fused), convert=True (twosided), heal=True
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
    assert "+fused H_out" in st_fast["sensitivity"]["mode"]
    assert st_fast["hout"]["active"] is False
    assert st_fast["hout"]["mode"] == "fused"
    assert st_fast["hout"]["estimated_s"] == 0.0
    assert st_fast["convert"]["active"] is True
    assert "twosided" in st_fast["convert"]["mode"]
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
        fq_plan.parser().parse_args([str(mdir_2l), "--bpw", "4.0"])
    )
    opts_6l = fq_plan.parse_targeting_options(
        fq_plan.parser().parse_args([str(mdir_6l), "--bpw", "4.0"])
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


# =============================================================================
# 6. Calibrated Physics Equations (Log Parsing, Width-Map Beam Ratios & 40L MoE)
# =============================================================================
def test_log_parsers_and_widthmap_beam_cost_ratios():
    """Verify log parsers extract exact fixed vs compute timers and width-map beam ratios catch --moe-keep."""
    sens_log = (
        "[fitq fisher_sens] single start: 7 rows x 2048 tok, 1 chunks "
        "(chunk_rows=7, fwd_bs=4, bwd_bs=4, A=40, P=2, act_spill=off, g_cur=gpu)\n"
        "[fitq fisher_sens] single chunk 1/1 (rows 0..7/7, Sc=2048): "
        "fwd=34.0s head=2.0s bwd=213.0s elapsed=249.0s\n"
    )
    sp = tp.parse_sensitivity_log(sens_log)
    assert sp["parsed"] is True
    assert sp["n_chunks"] == 1
    assert sp["fwd_s"] == pytest.approx(34.0)
    assert sp["head_s"] == pytest.approx(2.0)
    assert sp["bwd_s"] == pytest.approx(213.0)
    assert sp["elapsed_s"] == pytest.approx(249.0)
    assert sp["fwd_bs"] == 4

    # Synthetic 40L H_out log with cold-start JIT spike on first fwd & bwd layers
    hout_lines = [
        "hout: forward layer 0/40 4s (layer read 0.4s, rows 2.0s, files closed 0.0s)",
        *[f"hout: forward layer {l}/40 1s (layer read 0.4s, rows 0.35s, files closed 0.0s)" for l in range(1, 40)],
        "hout: head gradient 0.5s (CE 1.23)",
        "hout: backward layer 39 4s (layer read 0.4s, rows 2.6s, files closed 0.0s, statistics + saved 0.05s) -> x",
        *[
            f"hout: backward layer {l} 1s (layer read 0.4s, rows 0.65s, files closed 0.0s, statistics + saved 0.05s) -> x"
            for l in range(38, -1, -1)
        ],
    ]
    hp = tp.parse_hout_log("\n".join(hout_lines))
    assert hp["parsed"] is True
    assert hp["n_fwd_steps"] == 40 and hp["n_bwd_steps"] == 40
    assert hp["fwd_layer_read_s"] == pytest.approx(16.0, rel=1e-4)
    assert hp["layer_read_s"] == pytest.approx(32.0, rel=1e-4)
    assert hp["jit_s"] > 2.5  # cold L0 fwd + L39 bwd spikes isolated from warm rows
    assert hp["rows_warm_s"] == pytest.approx(40 * 0.35 + 40 * 0.65 + (0.525 - 0.35) + (0.975 - 0.65), rel=0.05)

    # Width-map beam-cost ratios: L0/L39 experts at fq4 (moe_keep=512) vs L1..L38 experts at fq2p5 (keep=1024)
    class _U:
        def __init__(self, layer: int, role: str, numel: int, key: str, is_expert: bool = False):
            self.layer, self.role, self.numel, self.keys, self.is_expert = layer, role, numel, (key,), is_expert

    units = [_U(-1, "lm_head", 300_000_000, "lm_head")]
    groups: dict[str, str] = {"lm_head": "fq6"}
    for l in range(40):
        units.append(_U(l, "attn", 50_000_000, f"L{l}.dense", is_expert=False))
        groups[f"L{l}.dense"] = "fq4"
        units.append(_U(l, "experts", 800_000_000, f"L{l}.exp", is_expert=True))
        groups[f"L{l}.exp"] = "fq4" if l in (0, 39) else "fq2p5"

    ratios = tp.compute_widthmap_layer_cost_ratios(
        {"n_layers": 40, "units": units}, {"groups": groups}, effort="1x", moe_keep=512,
    )
    assert ratios["dense_layer_mult"] == pytest.approx(40.0, rel=1e-4)
    assert ratios["expert_layer_mult"] == pytest.approx(78.0, rel=1e-4)  # (1 + 38*2 + 1) / 1
    assert ratios["head_to_l0_dense"] == pytest.approx(6.0, rel=1e-4)

    # CPU plain8 probe forces uniform cost -> exact 40.0x across both dense and experts
    ratios_cpu = tp.compute_widthmap_layer_cost_ratios(
        {"n_layers": 40, "units": units}, {"groups": groups}, cpu_plain8_probe=True,
    )
    assert ratios_cpu["dense_layer_mult"] == pytest.approx(40.0, rel=1e-4)
    assert ratios_cpu["expert_layer_mult"] == pytest.approx(40.0, rel=1e-4)


def test_calibrated_physics_40l_moe_4gpu_and_8gpu_within_25pct():
    """Regression proof: calibrated physics match real 40L 256-expert MoE timings within +/-25% across all 4 stages."""
    # Ground truth measured on 4x/8x 64 GiB datacenter GPUs for a 40L 35B MoE (2.75 bpw, exact host tables + heal):
    #   sensitivity: actual ~1520s (4 GPU) / 759.6s (8 GPU) from 269.2s (7 rows x P=2) probe
    #   hout:        actual ~2930s (4 GPU) / 1465.6s (8 GPU) from 87.9s (2 rows x 40L) probe
    #   convert:     actual 3924s (4 GPU) from L0=169.7s (cap=3.10s, dense=10.35s, exp=65.18s)
    #   heal:        actual 1237.8s (teacher=625.8s, train+val=612s, 4.50s/step) from L0 step=0.070s, teacher_row=0.0153s
    sens_parsed = tp.parse_sensitivity_log(
        "[fitq fisher_sens] single start: 7 rows x 2048 tok, 1 chunks "
        "(chunk_rows=7, fwd_bs=4, bwd_bs=4, A=40, P=2, act_spill=off, g_cur=gpu)\n"
        "[fitq fisher_sens] single chunk 1/1 (rows 0..7/7, Sc=2048): "
        "fwd=34.0s head=2.0s bwd=213.0s elapsed=249.0s\n"
    )
    hout_lines = [
        "hout: forward layer 0/40 3s (layer read 0.45s, rows 2.0s, files closed 0.0s)",
        *[f"hout: forward layer {l}/40 1s (layer read 0.45s, rows 0.35s, files closed 0.0s)" for l in range(1, 40)],
        "hout: head gradient 0.5s (CE 1.2)",
        "hout: backward layer 39 3s (layer read 0.40s, rows 2.6s, files closed 0.0s, statistics + saved 0.05s) -> x",
        *[
            f"hout: backward layer {l} 1s (layer read 0.40s, rows 0.65s, files closed 0.0s, statistics + saved 0.05s) -> x"
            for l in range(38, -1, -1)
        ],
    ]
    hout_parsed = tp.parse_hout_log("\n".join(hout_lines))

    # 1) Sensitivity (4 GPUs and 8 GPUs, both with parsed logs and fallback without logs)
    for use_log in (True, False):
        s4 = tp.project_sensitivity_eta(
            t_sens_s=269.2, probe_rows=7, probe_probes=2, target_rows=256, target_probes=4,
            n_gpus=4, n_sens_passes=1, is_moe=True, is_cuda=True, seq_len=2048, n_apps=40,
            hidden_size=2048, model_weight_gb=70.0, host_ram_avail_gib=450.0,
            parsed_log=(sens_parsed if use_log else None),
            measured_fwd_read_s=(hout_parsed["fwd_layer_read_s"] if use_log else None),
        )
        assert abs(s4["estimated_s"] - 1520.0) / 1520.0 <= 0.25, f"sens 4-GPU (log={use_log}): {s4}"
        s8 = tp.project_sensitivity_eta(
            t_sens_s=269.2, probe_rows=7, probe_probes=2, target_rows=256, target_probes=4,
            n_gpus=8, n_sens_passes=1, is_moe=True, is_cuda=True, seq_len=2048, n_apps=40,
            hidden_size=2048, model_weight_gb=70.0, host_ram_avail_gib=450.0,
            parsed_log=(sens_parsed if use_log else None),
            measured_fwd_read_s=(hout_parsed["fwd_layer_read_s"] if use_log else None),
        )
        assert abs(s8["estimated_s"] - 759.6) / 759.6 <= 0.25, f"sens 8-GPU (log={use_log}): {s8}"

    # 2) Two-sided H_out (4 GPUs and 8 GPUs, both with parsed logs and fallback without logs)
    for use_log in (True, False):
        h4 = tp.project_hout_eta(
            t_hout_s=87.9, probe_hout_rows=2, target_hout_rows=512, n_gpus=4, n_layers=40,
            seq_len=2048, hidden_size=2048, model_weight_gb=70.0, row_chunk_flag="auto",
            n_waves=1, host_ram_avail_gib=450.0, parsed_log=(hout_parsed if use_log else None),
        )
        assert abs(h4["estimated_s"] - 2930.0) / 2930.0 <= 0.25, f"hout 4-GPU (log={use_log}): {h4}"
        h8 = tp.project_hout_eta(
            t_hout_s=87.9, probe_hout_rows=2, target_hout_rows=512, n_gpus=8, n_layers=40,
            seq_len=2048, hidden_size=2048, model_weight_gb=70.0, row_chunk_flag="auto",
            n_waves=1, host_ram_avail_gib=450.0, parsed_log=(hout_parsed if use_log else None),
        )
        assert abs(h8["estimated_s"] - 1465.6) / 1465.6 <= 0.25, f"hout 8-GPU (log={use_log}): {h8}"

    # 3) Convert (4 GPUs, both with H_out warm-forward reference and cold-JIT fallback)
    hout_fwd_row = hout_parsed["fwd_rows_warm_s"] / 2.0
    for use_ref in (True, False):
        c4 = tp.project_convert_eta(
            t_conv_s=169.7, cap_base_s=2.95, cap_hess_s=0.15, dense_round_s=10.35,
            expert_tap_s=0.18, expert_encode_s=65.0, quant_layer_s=81.2,
            convert_probe_rows=2, target_cap_rows=832.0, calib_bs=8, seq_len=2048,
            n_layers=40, n_apps=40, n_gpus=4, is_moe=True, is_looped=False, is_cuda=True,
            predicted_disk_gb=54.0, model_weight_gb=70.0, n_experts=256, top_k=8,
            dense_layer_mult=40.0, expert_layer_mult=78.0, head_to_l0_dense=6.0,
            warm_fwd_row_per_layer_s=(hout_fwd_row / 40.0 if use_ref else None),
            warm_fwd_ref_bs=1,
            measured_layer_read_per_layer_s=(hout_parsed["fwd_layer_read_s"] / 40.0 if use_ref else None),
        )
        assert abs(c4["estimated_s"] - 3924.0) / 3924.0 <= 0.25, f"convert 4-GPU (ref={use_ref}): {c4}"
        assert 900.0 <= c4["projected_capture_s"] <= 1900.0, f"capture out of range: {c4}"
        assert 1800.0 <= c4["projected_round_s"] <= 2900.0, f"round out of range: {c4}"

    # 4) Heal (4 GPUs resident, both with H_out forward reference and fallback)
    for use_ref in (True, False):
        hl4 = tp.project_heal_eta(
            teacher_s_per_row_layer=0.0153, step_layer0_s=0.070, val_fwd_layer0_s=0.0282,
            micro_bs_probe=1, local_batch_rows=1, n_gpus=4, n_layers=40, n_apps=40,
            n_checkpointed_layers=31, ckpt_l0=False, train_rows=256, val_rows=42, guard_rows=28,
            has_personal=False, steps=60, eval_every=20, alpha_candidates=(1.0, 0.75, 0.5),
            has_table=True, q_bytes_gib=35.0, predicted_disk_gb=54.0, model_weight_gb=70.0,
            host_table_gb=14.0,
            hout_fwd_row_s=(hout_fwd_row if use_ref else None),
            hout_fwd_layer_read_s=(hout_parsed["fwd_layer_read_s"] if use_ref else None),
        )
        assert abs(hl4["teacher_s"] - 625.8) / 625.8 <= 0.25, f"heal teacher (ref={use_ref}): {hl4}"
        train_val_s = hl4["train_s"] + hl4["val_s"] + hl4["load_patch_s"]
        assert abs(train_val_s - 612.0) / 612.0 <= 0.25, f"heal train+val (ref={use_ref}): {hl4}"
        assert abs(hl4["train_step_est_s"] - 4.50) / 4.50 <= 0.25, f"heal step_s (ref={use_ref}): {hl4}"
        assert abs(hl4["estimated_s"] - 1237.8) / 1237.8 <= 0.25, f"heal total (ref={use_ref}): {hl4}"


def test_physics_invariants_capture_hessians_and_non_table_heal():
    """Verify capture.hessians does not scale by row count and non-table models pay zero host-table tax."""
    c_low = tp.project_convert_eta(
        t_conv_s=20.0, cap_base_s=0.2, cap_hess_s=1.0, dense_round_s=5.0,
        expert_tap_s=0.0, expert_encode_s=0.0, quant_layer_s=5.0,
        convert_probe_rows=2, target_cap_rows=100.0, calib_bs=8, seq_len=2048,
        n_layers=4, n_apps=4, n_gpus=1, is_moe=False, is_looped=False, is_cuda=False,
        predicted_disk_gb=0.0, model_weight_gb=0.01,
    )
    c_hi = tp.project_convert_eta(
        t_conv_s=20.0, cap_base_s=0.2, cap_hess_s=1.0, dense_round_s=5.0,
        expert_tap_s=0.0, expert_encode_s=0.0, quant_layer_s=5.0,
        convert_probe_rows=2, target_cap_rows=400.0, calib_bs=8, seq_len=2048,
        n_layers=4, n_apps=4, n_gpus=1, is_moe=False, is_looped=False, is_cuda=False,
        predicted_disk_gb=0.0, model_weight_gb=0.01,
    )
    # Only cap_base_s (0.2s) scales 4x across 100->400 rows; cap_hess_s (1.0s * 4L = 4.0s) stays constant!
    assert (c_hi["projected_capture_s"] - 4.0) / (c_low["projected_capture_s"] - 4.0) == pytest.approx(4.0, rel=1e-4)

    # Non-table model has strictly lower teacher/step/val projection than host-table model with identical L0 timings
    hl_notbl = tp.project_heal_eta(
        teacher_s_per_row_layer=0.02, step_layer0_s=0.08, val_fwd_layer0_s=0.03,
        micro_bs_probe=1, local_batch_rows=1, n_gpus=4, n_layers=32, n_apps=32,
        n_checkpointed_layers=16, ckpt_l0=False, train_rows=256, val_rows=42, guard_rows=28,
        has_personal=False, steps=60, eval_every=20, alpha_candidates=(1.0, 0.75, 0.5),
        has_table=False, q_bytes_gib=20.0, predicted_disk_gb=20.0, model_weight_gb=40.0, host_table_gb=0.0,
    )
    hl_tbl = tp.project_heal_eta(
        teacher_s_per_row_layer=0.02, step_layer0_s=0.08, val_fwd_layer0_s=0.03,
        micro_bs_probe=1, local_batch_rows=1, n_gpus=4, n_layers=32, n_apps=32,
        n_checkpointed_layers=16, ckpt_l0=False, train_rows=256, val_rows=42, guard_rows=28,
        has_personal=False, steps=60, eval_every=20, alpha_candidates=(1.0, 0.75, 0.5),
        has_table=True, q_bytes_gib=20.0, predicted_disk_gb=20.0, model_weight_gb=40.0, host_table_gb=10.0,
    )
    assert hl_notbl["teacher_s"] < hl_tbl["teacher_s"]
    assert hl_notbl["train_s"] < hl_tbl["train_s"]
    assert hl_notbl["val_s"] < hl_tbl["val_s"]
