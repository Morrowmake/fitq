# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for independent MTP routed-expert quantization (``--drafter-experts`` / ``--mtp-experts``)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fitq import plan as fq_plan
from fitq import quantize as fq_quantize
from fitq.budget import automap
from fitq.budget.inspect_model import (
    drafter_bytes_for_modes,
    inspect_model,
    normalize_drafter_experts_mode,
)
from fitq.convert import cli_args, driver as fitq_driver, driver_workers as dw, protect as fq_protect
from fitq.convert.enc.pmvit import PMCode
from fitq.convert.families import load_arch
from fitq.convert.layer import LayerCtx
from fitq.convert.settings import for_model
from fitq.convert.widthmap import lowbit_weights
from fitq.format.codes import CodeChoice
from fitq.format.container import MANIFEST_NAME, read as fitq_read
from fitq.verify import VerifyError, verify_target
from tests.test_multi_output_convert import _cpu_fitq2_encode
from tests.test_nemochonk_family import _checkpoint as _make_nemochonk_ckpt, _params as _nemochonk_params


@pytest.fixture
def cpu_trellis(monkeypatch: pytest.MonkeyPatch):
    """Route CPU test tensors through deterministic FITQ 2.0 tail-biting encoding."""
    orig_encode = PMCode._encode

    def _dispatch_encode(self: PMCode, X: torch.Tensor, keep=None, info=None, out_dec=None):
        if not X.is_cuda and not X.is_mps:
            return _cpu_fitq2_encode(self, X, keep=keep, info=info, out_dec=out_dec)
        return orig_encode(self, X, keep, info, out_dec=out_dec)

    monkeypatch.setattr(PMCode, "_encode", _dispatch_encode)


def _write_st_header(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    hdr = {name: {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]} for name, (shape, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_calib_dir(path: Path, *, rows: int = 4, seq_len: int = 16, vocab: int = 128, seed: int = 11) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    ids = torch.randint(0, vocab, (rows, seq_len), generator=torch.Generator().manual_seed(seed), dtype=torch.int64)
    torch.save(ids, path / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    meta = dict(text_id=f"de_{sha[:12]}", rows=rows, seq_len=seq_len, ids_sha256=sha)
    (path / "manifest.json").write_text(
        json.dumps({"format": "fitq-calib-ingest/1", **meta, "base_rows": rows, "files": {"tokens.pt": meta}}),
        encoding="utf-8",
    )
    return path


def _make_header_moe_mtp_dir(root: Path, family: str) -> Path:
    """Create a header-only synthetic checkpoint for each of the 7 MoE+MTP model JSON families."""
    root.mkdir(parents=True, exist_ok=True)
    D, I, E, V = 512, 512, 16, 256

    if family == "nemochonk":
        from fitq.convert.families.nemochonk import config_from_params
        p_cfg = _nemochonk_params()
        p_cfg["dim"] = D
        p_cfg["moe"]["num_experts"] = E
        p_cfg["moe"]["expert_hidden_dim"] = I
        p_cfg["moe"]["expert_latent_dim"] = 256
        cfg = config_from_params(p_cfg)
        tensors = {
            "tok_embeddings.weight": ([V, D], "BF16"),
            "output.weight": ([V, D], "BF16"),
            "norm.weight": ([D], "BF16"),
            "layers.3.attention.wq.weight": ([D, D], "BF16"),
            "layers.3.shared_experts.w1.weight": ([I, D], "BF16"),
            "layers.3.shared_experts.w2.weight": ([D, I], "BF16"),
            "mtp_linear.weight": ([D, 2 * D], "BF16"),
            "mtp_norm.weight": ([D], "BF16"),
            "mtp_layers.0.attention.wq.weight": ([D, D], "BF16"),
            "mtp_layers.0.attention.wo.weight": ([D, D], "BF16"),
            "mtp_layers.0.shared_experts.w1.weight": ([I, D], "BF16"),
            "mtp_layers.0.shared_experts.w2.weight": ([D, I], "BF16"),
            "mtp_layers.0.routed_expert_down_proj.weight": ([256, D], "BF16"),
            "mtp_layers.0.routed_expert_up_proj.weight": ([D, 256], "BF16"),
            "mtp_layers.0.gate.weight": ([E, D], "BF16"),
        }
        for e in range(E):
            tensors[f"layers.3.experts.{e}.w1.weight"] = ([I, 256], "BF16")
            tensors[f"layers.3.experts.{e}.w2.weight"] = ([256, I], "BF16")
            tensors[f"mtp_layers.0.experts.{e}.w1.weight"] = ([I, 256], "BF16")
            tensors[f"mtp_layers.0.experts.{e}.w2.weight"] = ([256, I], "BF16")
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        _write_st_header(root / "model.safetensors", tensors)
        return root

    if family in ("qwen3_5_moe", "qwen4_exp"):
        mt = family
        cfg = {
            "model_type": mt,
            "text_config": {
                "model_type": f"{mt}_text",
                "vocab_size": V,
                "hidden_size": D,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "moe_intermediate_size": I,
                "shared_expert_intermediate_size": I,
                "num_experts": E,
                "num_experts_per_tok": 2,
                "layer_types": ["full_attention", "full_attention"],
            },
        }
        tensors = {
            "model.language_model.embed_tokens.weight": ([V, D], "BF16"),
            "model.language_model.norm.weight": ([D], "BF16"),
            "lm_head.weight": ([V, D], "BF16"),
        }
        for l in range(2):
            p = f"model.language_model.layers.{l}."
            for k, sh in (
                ("self_attn.q_proj.weight", [D, D]),
                ("self_attn.k_proj.weight", [64, D]),
                ("self_attn.v_proj.weight", [64, D]),
                ("self_attn.o_proj.weight", [D, D]),
                ("mlp.gate.weight", [E, D]),
                ("mlp.shared_expert.gate_proj.weight", [I, D]),
                ("mlp.shared_expert.up_proj.weight", [I, D]),
                ("mlp.shared_expert.down_proj.weight", [D, I]),
                ("mlp.experts.gate_up_proj", [E, 2 * I, D]),
                ("mlp.experts.down_proj", [E, D, I]),
                ("input_layernorm.weight", [D]),
                ("post_attention_layernorm.weight", [D]),
            ):
                tensors[p + k] = (sh, "BF16")
        tensors["mtp.fc.weight"] = ([D, 2 * D], "BF16")
        tensors["mtp.norm.weight"] = ([D], "BF16")
        mp = "mtp.layers.0."
        tensors[mp + "self_attn.q_proj.weight"] = ([D, D], "BF16")
        tensors[mp + "self_attn.o_proj.weight"] = ([D, D], "BF16")
        tensors[mp + "mlp.shared_expert.gate_proj.weight"] = ([I, D], "BF16")
        tensors[mp + "mlp.gate.weight"] = ([E, D], "BF16")
        tensors[mp + "mlp.experts.gate_up_proj"] = ([E, 2 * I, D], "BF16")
        tensors[mp + "mlp.experts.down_proj"] = ([E, D, I], "BF16")
    elif family in ("glm5", "glm5_next", "glm_loop", "ling3"):
        spec_map = {
            "glm5": ("glm_moe_dsa", "model.layers.", 78, "self_attn.o_proj", "model.embed_tokens.weight"),
            "glm5_next": ("glm5_next", "model.language_model.layers.", 45, "self_attn.o_proj", "model.language_model.embed_tokens.weight"),
            "glm_loop": ("glm_loop", "model.language_model.layers.", 78, "self_attn.o_proj", "model.language_model.embed_tokens.weight"),
            "ling3": ("bailing_moe_v3_vl", "model.layers.", 72, "attention.dense", "model.word_embeddings.weight"),
        }
        mt, pfx, mtp_l, attn_o, emb_k = spec_map[family]
        if family in ("glm5_next", "glm_loop", "ling3"):
            tc_sub = {
                "model_type": mt,
                "vocab_size": V,
                "hidden_size": D,
                "num_hidden_layers": mtp_l,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "n_routed_experts": E,
                "num_experts": E,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": I,
                "num_nextn_predict_layers": 1,
            }
            if family == "glm5_next":
                tc_sub["layer_types"] = ["indexed_attention"] * mtp_l
            if family == "ling3":
                tc_sub["layer_group_size"] = 2
            cfg = {"model_type": mt, "text_config": tc_sub}
        else:
            cfg = {
                "model_type": mt,
                "vocab_size": V,
                "hidden_size": D,
                "num_hidden_layers": mtp_l,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "n_routed_experts": E,
                "num_experts": E,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": I,
                "num_nextn_predict_layers": 1,
            }
        norm_k = "model.language_model.norm.weight" if "language_model" in pfx else "model.norm.weight"
        tensors = {
            emb_k: ([V, D], "BF16"),
            norm_k: ([D], "BF16"),
            "lm_head.weight": ([V, D], "BF16"),
        }
        # One trunk MoE layer + the MTP layer
        for l in (3, mtp_l):
            lp = f"{pfx}{l}."
            tensors[lp + f"{attn_o}.weight"] = ([D, D], "BF16")
            tensors[lp + "mlp.shared_experts.gate_proj.weight"] = ([I, D], "BF16")
            tensors[lp + "mlp.shared_experts.down_proj.weight"] = ([D, I], "BF16")
            tensors[lp + "mlp.gate.weight"] = ([E, D], "BF16")
            for e in range(E):
                tensors[f"{lp}mlp.experts.{e}.gate_proj.weight"] = ([I, D], "BF16")
                tensors[f"{lp}mlp.experts.{e}.up_proj.weight"] = ([I, D], "BF16")
                tensors[f"{lp}mlp.experts.{e}.down_proj.weight"] = ([D, I], "BF16")
        tensors[f"{pfx}{mtp_l}.eh_proj.weight"] = ([D, 2 * D], "BF16")
        tensors[f"{pfx}{mtp_l}.enorm.weight"] = ([D], "BF16")
    else:
        raise ValueError(family)

    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_st_header(root / "model.safetensors", tensors)
    return root


def _make_dense_no_mtp_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    D, I, V = 64, 128, 128
    cfg = {
        "model_type": "qwen3",
        "hidden_size": D,
        "intermediate_size": I,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": V,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
        "model.layers.0.self_attn.q_proj.weight": ([D, D], "BF16"),
        "model.layers.0.mlp.gate_proj.weight": ([I, D], "BF16"),
    }
    _write_st_header(root / "model.safetensors", tensors)
    return root


def _make_exact_mtp_deepseek_v41_dir(root: Path) -> Path:
    """DeepSeek-V4.1 has MTP tensors classified as kind='exact' (no quantized mtp_experts)."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "num_hidden_layers": 1,
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 64,
            "num_nextn_predict_layers": 1,
            "vocab_size": 128,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "embed.weight": ([128, 128], "BF16"),
        "head.weight": ([128, 128], "BF16"),
        "norm.weight": ([128], "BF16"),
        "layers.0.attn.wq_a.weight": ([128, 128], "BF16"),
        "mtp.0.ffn.experts.0.w1.weight": ([64, 128], "BF16"),
        "mtp.0.attn.wq_a.weight": ([128, 128], "BF16"),
    }
    _write_st_header(root / "model.safetensors", tensors)
    return root


# ----------------------------------------------------------------------------------------------------------------------
# 1. CLI parsing, validation, and fail-closed refusals across plan, quantize, automap, and driver
# ----------------------------------------------------------------------------------------------------------------------
def test_cli_parsing_normalization_and_omitted_parity(tmp_path: Path) -> None:
    m = _make_header_moe_mtp_dir(tmp_path / "q35", "qwen3_5_moe")
    calib = _make_calib_dir(tmp_path / "calib")

    assert normalize_drafter_experts_mode(None) is None
    assert normalize_drafter_experts_mode("fq3") == "fq3"
    assert normalize_drafter_experts_mode("plain8") == "int8"
    assert normalize_drafter_experts_mode("packed4") == "fq4"
    assert normalize_drafter_experts_mode("FQ3:FAST") == "fq3:fast"

    # Both --drafter-experts and --mtp-experts aliases work identically across plan, quantize, driver
    for d_flag, de_flag in (("--drafter", "--drafter-experts"), ("--mtp", "--mtp-experts")):
        p_args = fq_plan.parser().parse_args([str(m), "--bpw", "4.0", d_flag, "fq6", de_flag, "fq3"])
        p_opts = fq_plan.parse_targeting_options(p_args)
        assert p_opts["drafter"] == "fq6"
        assert p_opts["drafter_experts"] == "fq3"
        assert p_opts["mtp_experts"] == "fq3"

        q_args = fq_quantize.parser().parse_args([
            str(m), str(tmp_path / f"out_{d_flag}"), "--bpw", "4.0",
            d_flag, "fq6", de_flag, "fq3", "--calib", str(calib), "--device", "cpu", "--dry-run",
        ])
        q_plan = fq_quantize.build_plan(q_args)
        assert q_plan["mtp"] == "fq6"
        assert q_plan["mtp_experts"] == "fq3"
        conv_argv = next(s for s in q_plan["stages"] if s["name"] == "convert")["argv"]
        assert conv_argv[conv_argv.index("--mtp") + 1] == "fq6"
        assert conv_argv[conv_argv.index("--mtp-experts") + 1] == "fq3"
        # plan_map stage config preserves drafter_experts for post-sensitivity allocation
        pm_stage = next((s for s in q_plan["stages"] if s["name"] == "plan_map"), None)
        if pm_stage is not None:
            assert pm_stage["config"]["drafter_experts"] == "fq3"

    # --drafter-experts int8 maps cleanly to --mtp-experts plain8 in driver argv
    q_i8 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(tmp_path / "out_i8"), "--bpw", "4.0",
        "--drafter", "fq6", "--drafter-experts", "int8", "--calib", str(calib), "--device", "cpu", "--dry-run",
    ]))
    conv_i8 = next(s for s in q_i8["stages"] if s["name"] == "convert")["argv"]
    assert conv_i8[conv_i8.index("--mtp-experts") + 1] == "plain8"

    # Omitting --drafter-experts adds ZERO keys to opts, plan, signature, recipe, or driver argv
    p_def_opts = fq_plan.parse_targeting_options(fq_plan.parser().parse_args([str(m), "--bpw", "4.0"]))
    assert "drafter_experts" not in p_def_opts and "mtp_experts" not in p_def_opts
    q_def = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(tmp_path / "out_def"), "--bpw", "4.0", "--calib", str(calib), "--device", "cpu", "--dry-run",
    ]))
    assert "mtp_experts" not in q_def
    assert "--mtp-experts" not in next(s for s in q_def["stages"] if s["name"] == "convert")["argv"]
    # plan_signature changes when --drafter-experts is added or changed
    q_e3 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(tmp_path / "out_def"), "--bpw", "4.0",
        "--drafter-experts", "fq3", "--calib", str(calib), "--device", "cpu", "--dry-run",
    ]))
    q_e4 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(tmp_path / "out_def"), "--bpw", "4.0",
        "--drafter-experts", "fq4", "--calib", str(calib), "--device", "cpu", "--dry-run",
    ]))
    assert fq_quantize.plan_signature(q_def) != fq_quantize.plan_signature(q_e3)
    assert fq_quantize.plan_signature(q_e3) != fq_quantize.plan_signature(q_e4)

    # Driver parser + resolve_mtp_choices + recipe_of
    def _parse_driver(argv: list[str]):
        ns = cli_args.parser().parse_args(argv)
        for fk in cli_args.FIXED:
            setattr(ns, fk, cli_args.DEFAULTS[fk])
        return ns

    da_def = _parse_driver(["--model", str(m), "--bits", "4", "--out", str(tmp_path / "d1"), "--mtp", "fq6"])
    mc_def, me_def = cli_args.resolve_mtp_choices(da_def)
    assert isinstance(mc_def, CodeChoice) and mc_def.name == "fq6" and me_def is None
    rec_def = cli_args.recipe_of(da_def, CodeChoice("fq4", None, None, "auto"))
    assert "mtp_experts" not in rec_def and "mtp_experts" not in rec_def["deviations"]

    for flag in ("--mtp-experts", "--drafter-experts"):
        da = _parse_driver([
            "--model", str(m), "--bits", "4", "--out", str(tmp_path / "d2"), "--mtp", "fq6", flag, "fq3:fast",
        ])
        mc, me = cli_args.resolve_mtp_choices(da)
        assert isinstance(mc, CodeChoice) and mc.name == "fq6"
        assert isinstance(me, CodeChoice) and me.name == "fq3" and me.effort == "fast"
        rec = cli_args.recipe_of(da, CodeChoice("fq4", None, None, "auto"))
        assert rec["mtp_experts"] == "fq3:fast"
        assert rec["deviations"]["mtp_experts"] == "fq3:fast"

    da_i8 = _parse_driver([
        "--model", str(m), "--bits", "4", "--out", str(tmp_path / "d3"), "--mtp", "fq6", "--mtp-experts", "int8",
    ])
    _, me_i8 = cli_args.resolve_mtp_choices(da_i8)
    assert me_i8 == "plain8" and da_i8.mtp_experts == "plain8"


@pytest.mark.parametrize("bad_drafter", ["omit", "exact", "asshipped"])
def test_refuses_drafter_experts_with_non_quantized_drafter(tmp_path: Path, bad_drafter: str) -> None:
    m = _make_header_moe_mtp_dir(tmp_path / "q35", "qwen3_5_moe")
    calib = _make_calib_dir(tmp_path / "calib")

    with pytest.raises(fq_plan.PlanError, match="--drafter-experts cannot be combined"):
        fq_plan.compute_plan(m, fq_plan.parse_targeting_options(
            fq_plan.parser().parse_args([str(m), "--bpw", "4.0", "--drafter", bad_drafter, "--drafter-experts", "fq3"])
        ))
    with pytest.raises(fq_quantize.QuantizeError, match="--drafter-experts cannot be combined"):
        fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(m), str(tmp_path / "o"), "--bpw", "4.0", "--drafter", bad_drafter,
            "--drafter-experts", "fq3", "--calib", str(calib), "--device", "cpu", "--dry-run",
        ]))
    with pytest.raises(automap.AutoMapError, match="--drafter-experts cannot be combined"):
        automap.generate(m, bpw=4.0, mtp=bad_drafter, drafter_experts="fq3")
    with pytest.raises(SystemExit, match="cannot be combined"):
        da = cli_args.parser().parse_args([
            "--model", str(m), "--bits", "4", "--out", str(tmp_path / "o"),
            "--mtp", bad_drafter, "--mtp-experts", "fq3",
        ])
        cli_args.resolve_mtp_choices(da)


@pytest.mark.parametrize("bad_code", ["exact", "asshipped", "omit", "keep", "t4", "bogus", "fq3:badeffort"])
def test_refuses_invalid_drafter_experts_values(tmp_path: Path, bad_code: str) -> None:
    m = _make_header_moe_mtp_dir(tmp_path / "q35", "qwen3_5_moe")
    calib = _make_calib_dir(tmp_path / "calib")

    with pytest.raises(fq_plan.PlanError, match="--drafter-experts"):
        fq_plan.compute_plan(m, fq_plan.parse_targeting_options(
            fq_plan.parser().parse_args([str(m), "--bpw", "4.0", "--drafter", "fq6", "--drafter-experts", bad_code])
        ))
    with pytest.raises(fq_quantize.QuantizeError, match="--drafter-experts"):
        fq_quantize.build_plan(fq_quantize.parser().parse_args([
            str(m), str(tmp_path / "o"), "--bpw", "4.0", "--drafter", "fq6",
            "--drafter-experts", bad_code, "--calib", str(calib), "--device", "cpu", "--dry-run",
        ]))
    with pytest.raises(automap.AutoMapError, match="--drafter-experts"):
        automap.generate(m, bpw=4.0, mtp="fq6", drafter_experts=bad_code)
    with pytest.raises(SystemExit):
        da = cli_args.parser().parse_args([
            "--model", str(m), "--bits", "4", "--out", str(tmp_path / "o"),
            "--mtp", "fq6", "--mtp-experts", bad_code,
        ])
        cli_args.resolve_mtp_choices(da)


def test_refuses_drafter_experts_when_model_lacks_quantized_mtp_experts(tmp_path: Path) -> None:
    """Models without quantized mtp_experts (dense, no-MTP, or exact-only MTP like deepseek_v41) fail closed."""
    calib = _make_calib_dir(tmp_path / "calib")
    m_dense = _make_dense_no_mtp_dir(tmp_path / "dense")
    m_ds41 = _make_exact_mtp_deepseek_v41_dir(tmp_path / "ds41")

    from fitq.budget.inspect_model import validate_drafter_experts_for_model

    for mdir, am_rx, cli_rx in (
        (m_dense, "mtp_experts", "mtp_experts"),
        (m_ds41, "can't quantize the built-in drafter|mtp_experts", "cannot be combined with --drafter 'exact'|mtp_experts"),
    ):
        info = inspect_model(mdir)
        assert info["has_mtp_experts"] is False
        with pytest.raises(automap.AutoMapError, match="mtp_experts"):
            validate_drafter_experts_for_model(info, "fq3", error_cls=automap.AutoMapError)
        with pytest.raises(automap.AutoMapError, match=am_rx):
            automap.generate(mdir, bpw=4.0, mtp="fq6", drafter_experts="fq3")
        with pytest.raises(fq_plan.PlanError, match=cli_rx):
            fq_plan.compute_plan(mdir, fq_plan.parse_targeting_options(
                fq_plan.parser().parse_args([str(mdir), "--bpw", "4.0", "--drafter-experts", "fq3"])
            ))
        for target_flags in (["--bpw", "4.0"], ["--bits", "4"]):
            with pytest.raises(fq_quantize.QuantizeError, match=cli_rx):
                fq_quantize.build_plan(fq_quantize.parser().parse_args([
                    str(mdir), str(tmp_path / "o"), *target_flags,
                    "--drafter-experts", "fq3", "--calib", str(calib), "--device", "cpu", "--dry-run",
                ]))

    # Driver check_mtp_experts_present fails closed too
    fake_arch = SimpleNamespace(has_mtp=False, ck=SimpleNamespace(map={}))
    fake_st = SimpleNamespace(classify=lambda _k: ("mtp", "exact"))
    with pytest.raises(SystemExit, match="mtp_experts"):
        cli_args.check_mtp_experts_present(fake_arch, fake_st, CodeChoice("fq3", None, None, "auto"))


# ----------------------------------------------------------------------------------------------------------------------
# 2. Sizing accuracy across all 7 MoE+MTP model JSON families + protect/lowbit/worker checks
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", [
    "nemochonk", "glm5", "glm5_next", "glm_loop", "ling3", "qwen3_5_moe", "qwen4_exp",
])
def test_all_moe_mtp_families_inspect_and_automap_sizing(tmp_path: Path, family: str) -> None:
    """Every MoE+MTP model JSON accurately splits mtp_core vs mtp_experts bytes in inspect_model/automap/plan."""
    mdir = _make_header_moe_mtp_dir(tmp_path / family, family)
    info = inspect_model(mdir)
    assert info["has_mtp"] is True
    assert info["has_mtp_experts"] is True
    assert info["mtp_core_bytes_by_mode"]["fq6"] > 0.0
    assert info["mtp_experts_bytes_by_mode"]["fq6"] > info["mtp_experts_bytes_by_mode"]["fq3"] > 0.0

    # Exact additive identity: core + experts == combined for every mode
    for mode in ("omit", "keep", "fq6", "fq5", "fq4", "fq3", "fq2", "int8", "exact"):
        assert info["mtp_core_bytes_by_mode"][mode] + info["mtp_experts_bytes_by_mode"][mode] == pytest.approx(
            info["mtp_bytes_by_mode"][mode], rel=0, abs=1e-6,
        )

    expected_split = info["mtp_core_bytes_by_mode"]["fq6"] + info["mtp_experts_bytes_by_mode"]["fq3"]
    assert drafter_bytes_for_modes(info, "fq6", "fq3") == pytest.approx(expected_split, rel=0, abs=1e-6)
    assert expected_split < info["mtp_bytes_by_mode"]["fq6"]

    # automap.generate prices MTP core at fq6 and MTP experts at fq3; plan & quantize match automap
    am_same = automap.generate(mdir, bpw=4.0, mtp="fq6")
    am_split = automap.generate(mdir, bpw=4.0, mtp="fq6", drafter_experts="fq3")
    assert "drafter_experts_mode" not in am_same["summary"]
    assert am_split["summary"]["drafter_experts_mode"] == "fq3"
    assert am_split["summary"]["mtp_disk_gb"] < am_same["summary"]["mtp_disk_gb"]
    expected_delta_gb = (info["mtp_bytes_by_mode"]["fq6"] - expected_split) / 1e9
    actual_delta_gb = am_same["summary"]["gpu_weights_gb"] - am_split["summary"]["gpu_weights_gb"]
    assert actual_delta_gb == pytest.approx(expected_delta_gb, abs=2e-4)

    # Plan table renders both codes when --drafter-experts is set, and single code when omitted
    p_args = fq_plan.parser().parse_args([str(mdir), "--bpw", "4.0", "--drafter", "fq6", "--drafter-experts", "fq3"])
    p_res = fq_plan.compute_plan(mdir, fq_plan.parse_targeting_options(p_args))
    assert p_res["summary"]["mtp_disk_gb"] == am_split["summary"]["mtp_disk_gb"]
    assert p_res["summary"]["gpu_weights_gb"] == am_split["summary"]["gpu_weights_gb"]
    tbl = fq_plan.format_plan_table(p_res)
    assert "drafter (fq6, experts=fq3)" in tbl

    # In --size mode, shrinking MTP experts from fq6 -> fq3 frees budget back into the trunk
    target_gb = round(am_same["summary"]["gpu_weights_gb"] * 0.90, 4)
    sz_same = automap.generate(mdir, target_gb=target_gb, mtp="fq6")
    sz_split = automap.generate(mdir, target_gb=target_gb, mtp="fq6", drafter_experts="fq3")
    assert sz_split["summary"]["mtp_disk_gb"] < sz_same["summary"]["mtp_disk_gb"]
    assert sz_split["summary"]["predicted_bpw"] > sz_same["summary"]["predicted_bpw"]


def test_mtp_ctx_protect_lowbit_and_worker_propagation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mdir = tmp_path / "nemo"
    _make_nemochonk_ckpt(mdir, _nemochonk_params())
    arch = load_arch(mdir, device="cpu", dtype=torch.float32)
    st = arch.st
    c4 = CodeChoice("fq4", None, None, "auto")
    c6 = CodeChoice("fq6", None, None, "auto")
    c2p5 = CodeChoice("fq2p5", None, None, "auto")

    # 1. _mtp_ctx routes experts to mtp_experts_choice while keeping all dense roles on mtp_choice
    base_ctx = LayerCtx(choice=c4, rots=None, device="cpu", settings=st, role_choice={"attn": c4}, moe_keep=512)
    a_ns = SimpleNamespace(moe_experts="onesided", rounding="twosided")
    ctx_m = cli_args._mtp_ctx(base_ctx, c6, a_ns, force_onesided=True, mtp_experts_choice=c2p5)
    assert ctx_m.choice is c6
    assert ctx_m.moe_keep == 0
    assert ctx_m.choice_of("attn", "mtp_layers.0.attention.wq") is c6
    assert ctx_m.choice_of("shared", "mtp_layers.0.shared_experts.w1") is c6
    assert ctx_m.choice_of("mtp_fc", "mtp_linear") is c6
    assert ctx_m.choice_of("experts", "mtp_layers.0.experts.0.gate_up") is c2p5

    # 2. protect.plan and lowbit_weights account for mtp_experts_choice separately from mtp_choice
    a_prot = SimpleNamespace(
        protect="auto", kernel="auto", mtp="fq6", vision="exact",
        protect_tiny_exempt="", protect_tensor_frac=1e-4, protect_role_frac=1e-3,
        protect_small="exact", protect_bulk_factor=2.0, starts=1,
    )
    p_same = fq_protect.plan(a_prot, arch, c4, {}, c6, None)
    p_split = fq_protect.plan(a_prot, arch, c4, {}, c6, None, mtp_experts_choice=c2p5)
    assert p_same is not None and p_split is not None
    assert p_split.file_bytes < p_same.file_bytes

    nlow_same = lowbit_weights(arch.ck, c4, {}, {}, ends={"mtp": c6, "mtp_experts": c6, "mtp_fc": c6})
    nlow_split = lowbit_weights(arch.ck, c4, {}, {}, ends={"mtp": c6, "mtp_experts": c2p5, "mtp_fc": c6})
    assert nlow_same == 0 and nlow_split > 0

    # 3. WorkerCoordinator.work_layer("MTP") passes mtp_experts_choice to BOTH plan_expert_tap_chunks and round_experts
    work = tmp_path / "work"
    capd = tmp_path / "cap"
    (work / "layers").mkdir(parents=True)
    capd.mkdir(parents=True)
    (capd / "MTP.calls.pt").write_bytes(b"stub")

    class _FakeStore:
        def __init__(self, name, lead=False, part_saver=None):
            self.dir = work / "layers" / f"{name}.parts"
            self.dir.mkdir(parents=True, exist_ok=True)

        def claim(self, _k):
            return True

    class _FakeClock:
        def phase(self, _name):
            return contextlib.nullcontext()

    fake_ex = SimpleNamespace(gate_up_proj=torch.zeros(4, 16, 8))
    w = object.__new__(dw.WorkerCoordinator)
    w.work, w.capd, w.sig, w.dev = work, capd, "sig_test", "cpu"
    w.arch = SimpleNamespace(
        moe=True, tc={"num_experts": 4}, mtp_records=(-1, "layers.0."),
        build_mtp=lambda: object(), mtp_layer=lambda b: b, experts=lambda _b: fake_ex,
    )
    w.st = SimpleNamespace(value=lambda tc, k: tc[k], drafting={"prefix": "mtp."}, experts_module="mlp.experts")
    w.ctx = base_ctx
    w.mtp_choice = c6
    w.mtp_experts_choice = c2p5
    w.a = SimpleNamespace(tap_chunk=4, expert_chunk=4, moe_experts="onesided", rounding="onesided", record_to=None)
    w.hsrc = None
    w.clock = _FakeClock()
    w.log = lambda _m: None
    w.shared_store_cls = _FakeStore
    w.lead_gate_fn = None
    w._part_saver = None
    w.poll_part_errors = lambda: None
    w.clear_layer = lambda: None

    seen_plan_ctx: list[LayerCtx] = []
    seen_round_ctx: list[LayerCtx] = []
    monkeypatch.setattr(dw, "load_calls", lambda _p: [("call0",)])
    monkeypatch.setattr(
        dw, "plan_expert_tap_chunks",
        lambda E, tc, ec, ctx, pfx, em: (seen_plan_ctx.append(ctx), [(0, list(range(E)), ["e0000"])])[1],
    )
    monkeypatch.setattr(dw, "is_claimable", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        dw, "round_experts",
        lambda exb, l, pfx, rk, kp, calls, hx, ctx, log, **kw: (seen_round_ctx.append(ctx), ([], {}, None))[1],
    )
    assert w.work_layer("MTP") is True
    assert len(seen_plan_ctx) == 1 and len(seen_round_ctx) == 1
    assert seen_plan_ctx[0].choice_of("experts", "mtp.layers.0.mlp.experts.0.gate_up") is c2p5
    assert seen_round_ctx[0].choice_of("experts", "mtp.layers.0.mlp.experts.0.gate_up") is c2p5
    assert seen_round_ctx[0].choice is c6


# ----------------------------------------------------------------------------------------------------------------------
# 3. End-to-end synthetic conversion (per-expert NemoChonk + fused-expert Qwen3.5-MoE) + MTP.pt resume invalidation
# ----------------------------------------------------------------------------------------------------------------------
def _read_manifest(out_dir: Path) -> dict:
    return json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))


def _mtp_tensor_codes(manifest: dict, mtp_exp_substr: str) -> tuple[dict[str, str], dict[str, str]]:
    """Split manifest MTP tensors into (mtp_core_codes, mtp_expert_codes)."""
    core, experts = {}, {}
    for name, entry in manifest["tensors"].items():
        if entry.get("role") != "mtp" or entry.get("kind") not in ("packed", "plain8"):
            continue
        code_v = entry.get("code")
        lbl = (code_v["code"] if isinstance(code_v, dict) else str(code_v)) if entry["kind"] == "packed" else "plain8"
        if mtp_exp_substr in name:
            experts[name] = lbl
        else:
            core[name] = lbl
    return core, experts


def test_e2e_nemochonk_per_expert_drafter_experts_and_resume_invalidation(tmp_path: Path, cpu_trellis) -> None:
    """End-to-end NemoChonk (per-expert MXFP4) conversion:
      - --mtp fq6 --drafter-experts fq3 encodes MTP core at fq6, MTP experts at fq3, leaves trunk bit-identical;
      - omitting --drafter-experts encodes both MTP core & experts at fq6 with identical recipe/no extra keys;
      - changing or dropping --drafter-experts against a cached --work / MTP.pt fails closed;
      - planted payload corruption fails fitq verify."""
    mdir = tmp_path / "nemochonk_model"
    _make_nemochonk_ckpt(mdir, _nemochonk_params())
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    calib = _make_calib_dir(tmp_path / "calib", rows=2, seq_len=16, vocab=128)

    def _argv(out_dir: Path, work_dir: Path, extra: list[str]) -> list[str]:
        return [
            "--model", str(mdir),
            "--text", str(calib),
            "--bits", "4",
            "--code", "fq4",
            "--effort", "1x",
            "--rounding", "onesided",
            "--coverage", "none",
            "--head", "int8row",
            "--vision", "omit",
            "--calib-bs", "2",
            "--write-procs", "1",
            "--threads", "2",
            "--device", "cpu",
            "--keep-work",
            "--out", str(out_dir),
            "--work", str(work_dir),
            *extra,
        ]

    # 1. Baseline without --drafter-experts (--mtp fq6)
    out_base, work_base = tmp_path / "out_base", tmp_path / "work_base"
    fitq_driver.main(_argv(out_base, work_base, ["--mtp", "fq6"]))
    assert verify_target(out_base, check_payloads=True)["ok"] is True
    assert (work_base / "layers" / "MTP.pt").is_file()

    man_base = _read_manifest(out_base)
    assert "mtp_experts" not in man_base["meta"]["recipe"]
    core_base, exp_base = _mtp_tensor_codes(man_base, "mtp_layers.0.experts.")
    assert len(core_base) >= 8 and set(core_base.values()) == {"fq6"}
    assert len(exp_base) == 8 and set(exp_base.values()) == {"fq6"}  # 4 experts x (gate_up, down)

    # 2. Split run: --mtp fq6 --drafter-experts fq3
    out_split, work_split = tmp_path / "out_split", tmp_path / "work_split"
    fitq_driver.main(_argv(out_split, work_split, ["--mtp", "fq6", "--drafter-experts", "fq3"]))
    assert verify_target(out_split, check_payloads=True)["ok"] is True

    man_split = _read_manifest(out_split)
    assert man_split["meta"]["recipe"]["mtp_experts"] == "fq3"
    core_split, exp_split = _mtp_tensor_codes(man_split, "mtp_layers.0.experts.")
    assert set(core_split.keys()) == set(core_base.keys())
    assert set(core_split.values()) == {"fq6"}
    assert len(exp_split) == 8 and set(exp_split.values()) == {"fq3"}

    # Every MTP core tensor and every trunk tensor is 100% bit-identical to baseline!
    sha_base = man_base["meta"]["tensor_sha256"]
    sha_split = man_split["meta"]["tensor_sha256"]
    trunk_checked = 0
    for k, entry in man_base["tensors"].items():
        if entry.get("role") == "mtp" and "mtp_layers.0.experts." in k:
            assert sha_split[k] != sha_base[k]
        elif k.startswith("MTP.in.layers.0.experts."):
            continue
        elif k in sha_base and k in sha_split:
            assert sha_split[k] == sha_base[k], f"unexpected drift on non-mtp-expert tensor {k}"
            if entry.get("role") in ("attn", "linear_attn", "mlp", "shared", "experts"):
                trunk_checked += 1
    assert trunk_checked > 10

    # Verify container reader decodes both MTP core and MTP experts cleanly
    with fitq_read(out_split) as r:
        ex_dec = r.experts("mtp")
        assert ex_dec["gate_up_proj"].shape[0] == 4 and ex_dec["down_proj"].shape[0] == 4
        assert torch.isfinite(ex_dec["gate_up_proj"]).all() and torch.isfinite(ex_dec["down_proj"]).all()

    # 3. MTP.pt / work-dir resume signature invalidation checks
    # 3a. Resuming stock work_base with --drafter-experts fq3 MUST fail closed (refuses stale MTP.pt)
    with pytest.raises(SystemExit, match="mtp_experts_code|another configuration"):
        fitq_driver.main(_argv(tmp_path / "out_bad1", work_base, ["--mtp", "fq6", "--drafter-experts", "fq3"]))
    # 3b. Resuming work_split with changed --drafter-experts fq4 MUST fail closed
    with pytest.raises(SystemExit, match="mtp_experts_code|another configuration"):
        fitq_driver.main(_argv(tmp_path / "out_bad2", work_split, ["--mtp", "fq6", "--drafter-experts", "fq4"]))
    # 3c. Resuming work_split with omitted --drafter-experts MUST fail closed
    with pytest.raises(SystemExit, match="recipe|another configuration"):
        fitq_driver.main(_argv(tmp_path / "out_bad3", work_split, ["--mtp", "fq6"]))
    # 3d. Resuming work_split with identical --drafter-experts fq3 succeeds and reuses MTP.pt
    out_res = tmp_path / "out_res"
    fitq_driver.main(_argv(out_res, work_split, ["--mtp", "fq6", "--drafter-experts", "fq3"]))
    assert verify_target(out_res, check_payloads=True)["ok"] is True
    assert _read_manifest(out_res)["meta"]["weights_sha256"] == man_split["meta"]["weights_sha256"]

    # 4. Planted-fault control: flipping one byte of model.safetensors fails verify_target(check_payloads=True)
    st_file = out_split / "model.safetensors"
    buf = bytearray(st_file.read_bytes())
    buf[-1] ^= 0xFF
    st_file.write_bytes(bytes(buf))
    with pytest.raises(VerifyError, match="SHA-256 mismatch"):
        verify_target(out_split, check_payloads=True)


def test_e2e_expert_workers_lead_and_worker_parity_with_drafter_experts(tmp_path: Path, cpu_trellis) -> None:
    """Real multi-process lead (--expert-workers) + worker (--worker) conversion with --mtp fq6 --drafter-experts fq3
    must produce 0-bit identical output (weights_sha256 + every MTP core/expert tensor) to single-process."""
    import subprocess

    mdir = tmp_path / "nemochonk_mw"
    _make_nemochonk_ckpt(mdir, _nemochonk_params())
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    calib = _make_calib_dir(tmp_path / "calib", rows=2, seq_len=16, vocab=128)

    def _base_argv(out_dir: Path, work_dir: Path) -> list[str]:
        return [
            "--model", str(mdir),
            "--text", str(calib),
            "--bits", "4",
            "--code", "fq4",
            "--effort", "1x",
            "--rounding", "onesided",
            "--coverage", "none",
            "--head", "int8row",
            "--vision", "omit",
            "--mtp", "fq6",
            "--drafter-experts", "fq3",
            "--tap-chunk", "2",
            "--calib-bs", "2",
            "--write-procs", "1",
            "--threads", "2",
            "--device", "cpu",
            "--out", str(out_dir),
            "--work", str(work_dir),
        ]

    # Single-process reference
    out_1p = tmp_path / "out_1p"
    fitq_driver.main(_base_argv(out_1p, tmp_path / "w_1p"))
    assert verify_target(out_1p, check_payloads=True)["ok"] is True
    man_1p = _read_manifest(out_1p)

    # Multi-process lead + worker using the exact same CPU trellis patch in child processes
    out_mw, work_mw = tmp_path / "out_mw", tmp_path / "w_mw"
    runner_code = (
        "import sys; "
        "from fitq.convert.enc.pmvit import PMCode; "
        "from tests.test_multi_output_convert import _cpu_fitq2_encode; "
        "PMCode._encode = _cpu_fitq2_encode; "
        "from fitq.convert import driver; "
        "driver.main(sys.argv[1:])"
    )
    mw_argv = _base_argv(out_mw, work_mw)
    lead_p = subprocess.Popen([sys.executable, "-c", runner_code, *mw_argv, "--expert-workers"])
    # Wait for state.json before launching worker
    import time
    t0 = time.time()
    while not (work_mw / "state.json").is_file():
        assert lead_p.poll() is None, f"lead exited early with rc={lead_p.returncode}"
        assert time.time() - t0 < 30.0, "timed out waiting for lead state.json"
        time.sleep(0.05)
    work_p = subprocess.Popen([sys.executable, "-c", runner_code, *mw_argv, "--worker"])
    lead_rc = lead_p.wait(timeout=120)
    work_rc = work_p.wait(timeout=120)
    assert lead_rc == 0 and work_rc == 0

    assert verify_target(out_mw, check_payloads=True)["ok"] is True
    man_mw = _read_manifest(out_mw)
    assert man_mw["meta"]["weights_sha256"] == man_1p["meta"]["weights_sha256"]
    assert man_mw["meta"]["tensor_sha256"] == man_1p["meta"]["tensor_sha256"]
    core_mw, exp_mw = _mtp_tensor_codes(man_mw, "mtp_layers.0.experts.")
    assert set(core_mw.values()) == {"fq6"}
    assert len(exp_mw) == 8 and set(exp_mw.values()) == {"fq3"}


def test_e2e_fused_experts_qwen35_moe_drafter_experts_fq3_and_plain8(tmp_path: Path, cpu_trellis) -> None:
    """End-to-end fused-expert MoE+MTP (Qwen3.5-MoE) conversion with --mtp-experts fq3 and int8/plain8."""
    pytest.importorskip("transformers.models.qwen3_5_moe")
    from tests.test_all_adapters_fitq2 import _make_tiny_qwen35_moe_dir

    mdir = _make_tiny_qwen35_moe_dir(tmp_path / "qwen35_model", D=64, V=128, E=4)
    calib = _make_calib_dir(tmp_path / "calib", rows=2, seq_len=16, vocab=128)

    def _argv(out_dir: Path, work_dir: Path, extra: list[str]) -> list[str]:
        return [
            "--model", str(mdir),
            "--text", str(calib),
            "--bits", "4",
            "--code", "fq4",
            "--effort", "1x",
            "--rounding", "onesided",
            "--coverage", "none",
            "--head", "int8row",
            "--vision", "omit",
            "--calib-bs", "2",
            "--write-procs", "1",
            "--threads", "2",
            "--device", "cpu",
            "--out", str(out_dir),
            "--work", str(work_dir),
            *extra,
        ]

    # 1. Baseline (--mtp fq6)
    out_base = tmp_path / "out_base"
    fitq_driver.main(_argv(out_base, tmp_path / "w_base", ["--mtp", "fq6"]))
    assert verify_target(out_base, check_payloads=True)["ok"] is True
    man_base = _read_manifest(out_base)
    core_base, exp_base = _mtp_tensor_codes(man_base, "mtp.layers.0.mlp.experts.")
    assert len(core_base) >= 7 and set(core_base.values()) == {"fq6"}
    assert len(exp_base) == 8 and set(exp_base.values()) == {"fq6"}

    # 2. Fused MTP experts at fq3 (--mtp fq6 --mtp-experts fq3)
    out_fq3 = tmp_path / "out_fq3"
    fitq_driver.main(_argv(out_fq3, tmp_path / "w_fq3", ["--mtp", "fq6", "--mtp-experts", "fq3"]))
    assert verify_target(out_fq3, check_payloads=True)["ok"] is True
    man_fq3 = _read_manifest(out_fq3)
    core_fq3, exp_fq3 = _mtp_tensor_codes(man_fq3, "mtp.layers.0.mlp.experts.")
    assert set(core_fq3.keys()) == set(core_base.keys()) and set(core_fq3.values()) == {"fq6"}
    assert len(exp_fq3) == 8 and set(exp_fq3.values()) == {"fq3"}

    # Trunk tensors remain 100% bit-identical to baseline
    for k, entry in man_base["tensors"].items():
        if entry.get("role") in ("attn", "linear_attn", "mlp", "shared", "experts"):
            assert man_fq3["meta"]["tensor_sha256"][k] == man_base["meta"]["tensor_sha256"][k]

    # 3. Fused MTP experts at int8/plain8 (--mtp fq6 --drafter-experts int8)
    out_p8 = tmp_path / "out_p8"
    fitq_driver.main(_argv(out_p8, tmp_path / "w_p8", ["--mtp", "fq6", "--drafter-experts", "int8"]))
    assert verify_target(out_p8, check_payloads=True)["ok"] is True
    man_p8 = _read_manifest(out_p8)
    core_p8, exp_p8 = _mtp_tensor_codes(man_p8, "mtp.layers.0.mlp.experts.")
    assert set(core_p8.values()) == {"fq6"}
    assert len(exp_p8) == 8 and set(exp_p8.values()) == {"plain8"}
