# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""High-level FITQ 2.0-dev workflow tests: inspect_model FP32 scale accounting, automap 2.0-dev ladder,
fitq quantize --format/--starts dry-run wiring, and fitq drafter 2.0-dev (plain8 + fq4/fq6 + verify + refusals)."""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq import quantize as fq_quantize
from fitq.budget import automap
from fitq.budget.inspect_model import AllocUnit, AutoMapError, inspect_model, nearest_valid_bits
from fitq.convert import drafter as fq_drafter
from fitq.format.container import NAMES_01, Plain8Tensor, Writer, read as fitq_read
from fitq.verify import verify_target


def _make_stub_hf_model(
    root: Path,
    *,
    vocab: int = 1024,
    hidden: int = 256,
    inter: int = 512,
    n_layers: int = 2,
    tied: bool = False,
) -> Path:
    mdir = root / "tiny_qwen3_wf"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
        "tie_word_embeddings": tied,
        "torch_dtype": "bfloat16",
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hdr = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, 0]},
        "model.norm.weight": {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]},
    }
    if not tied:
        hdr["lm_head.weight"] = {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, 0]}
    for l in range(n_layers):
        p = f"model.layers.{l}."
        hdr[f"{p}input_layernorm.weight"] = {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]}
        hdr[f"{p}post_attention_layernorm.weight"] = {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.q_proj.weight"] = {"dtype": "BF16", "shape": [hidden, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.k_proj.weight"] = {"dtype": "BF16", "shape": [hidden // 2, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.v_proj.weight"] = {"dtype": "BF16", "shape": [hidden // 2, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.o_proj.weight"] = {"dtype": "BF16", "shape": [hidden, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.gate_proj.weight"] = {"dtype": "BF16", "shape": [inter, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.up_proj.weight"] = {"dtype": "BF16", "shape": [inter, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.down_proj.weight"] = {"dtype": "BF16", "shape": [hidden, inter], "data_offsets": [0, 0]}
    hb = json.dumps(hdr).encode("utf-8")
    (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb)
    return mdir


def test_inspect_model_fp32_vs_fp16_scale_accounting_and_nearest_bits(tmp_path: Path):
    vocab, hidden, inter, n_layers = 1024, 256, 512, 2
    mdir = _make_stub_hf_model(tmp_path, vocab=vocab, hidden=hidden, inter=inter, n_layers=n_layers, tied=False)

    info_def = inspect_model(mdir)
    info_20 = inspect_model(mdir, fmt="2.0-dev")

    # Default and explicit fmt="2.0-dev" are identical
    assert info_def["units"] == info_20["units"]
    assert info_def["lm_head_bytes_plain8"] == info_20["lm_head_bytes_plain8"]

    # Every trunk AllocUnit uses 4 B/row FP32 scales in FITQ 2.0
    assert len(info_20["units"]) > 0
    total_trunk_rows = 0
    for u2 in info_20["units"]:
        assert u2.scale_bytes_per_row == 4
        assert u2.scale_bytes == u2.out_rows * 4
        total_trunk_rows += u2.out_rows

    # lm_head linear plain8 uses 4 B/row FP32 scales in FITQ 2.0
    assert info_20["lm_head_unit"].scale_bytes_per_row == 4
    assert info_20["lm_head_unit"].scale_bytes == vocab * 4
    assert info_20["lm_head_bytes_plain8"] > float(vocab * 4)

    # Table embeddings remain FP16 (int8row = 2 B/row)
    assert info_20["embed_bytes_by_mode"]["int8row"] > 0
    assert total_trunk_rows > 0

    # AllocUnit default scale_bytes_per_row is 4 (FP32) in FITQ 2.0
    u_direct = AllocUnit("u", 0, "mlp", ("k",), numel=256 * 256, out_rows=256, importance=1.0)
    assert u_direct.scale_bytes_per_row == 4
    assert u_direct.scale_bytes == 1024

    # nearest_valid_bits uses VALID_BITS_20 (0.5..6) in FITQ 2.0
    assert nearest_valid_bits(1.2) == 1.25
    assert nearest_valid_bits(4.5) == 4.5
    assert nearest_valid_bits(0.5, fmt="2.0-dev") == 0.5
    assert nearest_valid_bits(1.2, fmt="2.0-dev") == 1.25
    assert nearest_valid_bits(4.5, fmt="2.0-dev") == 4.5
    assert nearest_valid_bits(5.5, fmt="2.0-dev") == 5.5

    # Planted-fault RED: unknown format rejected
    with pytest.raises(AutoMapError, match="--format"):
        inspect_model(mdir, fmt="9.9")


def test_automap_generate_20_dev_codes_and_fp32_scale_accounting(tmp_path: Path):
    # Header-only stub (0 weight payload bytes) large enough that +2 B/row FP32 scale delta (~1.05 MB)
    # is cleanly visible above 4-decimal GB/GiB summary rounding (1e-4 GB = 100 KB).
    vocab, hidden, inter, n_layers = 131072, 4096, 12288, 8
    mdir = _make_stub_hf_model(tmp_path, vocab=vocab, hidden=hidden, inter=inter, n_layers=n_layers, tied=False)

    # 1. Uniform 4-bit emits fq4 with FP32 scale accounting
    g20_u4 = automap.generate(mdir, uniform_bits=4, fmt="2.0-dev")
    assert g20_u4["summary"]["fitq_format"] == "2.0-dev"
    assert set(g20_u4["width_map"]["groups"].values()) == {"fq4"}
    assert set(g20_u4["summary"]["code_shares"].keys()) == {"fq4"}

    # 2. Sub-2-bit 2.0-dev allocation works cleanly and emits fq* codes
    g20_low = automap.generate(mdir, bpw=1.5, fmt="2.0-dev")
    vals_low = set(g20_low["width_map"]["groups"].values())
    assert vals_low.issubset(set(automap.WIDTH_ORDER_20))
    assert any(v.startswith("fq") and automap.WIDTH_BITS_20[v] < 2.0 for v in vals_low)

    g20_u125 = automap.generate(mdir, uniform_bits=1.25, fmt="2.0-dev")
    assert set(g20_u125["width_map"]["groups"].values()) == {"fq1p25"}

    # 3. target_gb resolves cleanly on 2.0-dev
    g20_cap = automap.generate(mdir, target_gb=g20_u4["summary"]["disk_gb"], fmt="2.0-dev")
    assert g20_cap["summary"]["fitq_format"] == "2.0-dev"


def test_quantize_dry_run_format_20_dev_and_starts(tmp_path: Path):
    mdir = _make_stub_hf_model(tmp_path)
    txt_dir = tmp_path / "calib"
    txt_dir.mkdir()
    torch.save(torch.zeros((4, 32), dtype=torch.long), txt_dir / "tokens.pt")
    (txt_dir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 32}), encoding="utf-8")

    out_20 = tmp_path / "out_20"

    # 1. FITQ 2.0 default uses --starts 1 and threads through all stages (pure dense skips sens; explicit fisher runs 1-bwd Fisher)
    r20 = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--calib", str(txt_dir), "--bpw", "3.5",
            "--sensitivity-method", "fisher",
            "--out", str(out_20), "--device", "cpu", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r20.returncode == 0, f"stdout={r20.stdout}\nstderr={r20.stderr}"
    p20 = json.loads(r20.stdout)
    assert p20["fitq_format"] == "2.0-dev"
    assert p20["starts"] == 1
    assert p20["auto_width_map"]["fitq_format"] == "2.0-dev"
    conv20 = next(s for s in p20["stages"] if s["name"] == "convert")["argv"]
    assert conv20[conv20.index("--format") + 1] == "2.0-dev"
    assert conv20[conv20.index("--starts") + 1] == "1"
    pm20 = next(s for s in p20["stages"] if s["name"] == "plan_map")["config"]
    assert pm20["fitq_format"] == "2.0-dev"
    sens20_st = next(s for s in p20["stages"] if s["name"] == "sensitivity")
    assert sens20_st["module"] == "fitq.budget.fisher_sens"
    sens20 = sens20_st["argv"]
    assert sens20[sens20.index("--format") + 1] == "2.0-dev"
    assert sens20[sens20.index("--max-rows") + 1] == "256"
    assert sens20[sens20.index("--probes") + 1] == "4"

    # 2. --fast-conversion defaults to --starts 1
    r20_fast = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--calib", str(txt_dir), "--bpw", "3.5",
            "--fast-conversion",
            "--out", str(tmp_path / "out_20_fast"), "--device", "cpu", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r20_fast.returncode == 0, f"stdout={r20_fast.stdout}\nstderr={r20_fast.stderr}"
    p20_fast = json.loads(r20_fast.stdout)
    assert p20_fast["starts"] == 1
    conv20_fast = next(s for s in p20_fast["stages"] if s["name"] == "convert")["argv"]
    assert conv20_fast[conv20_fast.index("--starts") + 1] == "1"

    # 3. FITQ 2.0 supports sub-2-bit uniform --bits 1.5 --starts 4
    r20_b = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--calib", str(txt_dir), "--bits", "1.5",
            "--starts", "4",
            "--out", str(tmp_path / "out_20_b15"), "--device", "cpu", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r20_b.returncode == 0, f"stdout={r20_b.stdout}\nstderr={r20_b.stderr}"
    p20_b = json.loads(r20_b.stdout)
    assert p20_b["sizing"]["bits"] == 1.5
    conv20_b = next(s for s in p20_b["stages"] if s["name"] == "convert")["argv"]
    assert conv20_b[conv20_b.index("--bits") + 1] == "1.5"
    assert conv20_b[conv20_b.index("--format") + 1] == "2.0-dev"
    assert conv20_b[conv20_b.index("--starts") + 1] == "4"

    # Signatures distinguish starts even with identical --out
    a20_def = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--calib", str(txt_dir), "--bpw", "4.0", "--out", str(out_20), "--device", "cpu",
    ])
    a20_s1 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--calib", str(txt_dir), "--bpw", "4.0", "--starts", "1", "--out", str(out_20), "--device", "cpu",
    ])
    a20_s2 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--calib", str(txt_dir), "--bpw", "4.0", "--starts", "2", "--out", str(out_20), "--device", "cpu",
    ])
    a20_s4 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--calib", str(txt_dir), "--bpw", "4.0", "--starts", "4", "--out", str(out_20), "--device", "cpu",
    ])
    sig_20_def = fq_quantize.plan_signature(fq_quantize.build_plan(a20_def))
    sig_20_s1 = fq_quantize.plan_signature(fq_quantize.build_plan(a20_s1))
    sig_20_s2 = fq_quantize.plan_signature(fq_quantize.build_plan(a20_s2))
    sig_20_s4 = fq_quantize.plan_signature(fq_quantize.build_plan(a20_s4))
    assert sig_20_def == sig_20_s1
    assert len({sig_20_s1, sig_20_s2, sig_20_s4}) == 3


def _make_tiny_target_fitq(path: Path, *, fmt: str = "2.0-dev") -> Path:
    cfg_bytes = json.dumps({"model_type": "qwen3", "hidden_size": 32}).encode("utf-8")
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    u8 = torch.randint(1, 255, (32, 32), dtype=torch.uint8)
    s_row = (
        torch.linspace(0.01, 0.25, 32, dtype=torch.float32) + 1e-6
        if fmt == "2.0-dev"
        else torch.linspace(0.01, 0.25, 32, dtype=torch.float16)
    )
    rec = Plain8Tensor(
        name="model.language_model.layers.0.self_attn.q_proj.weight",
        layer=0, shape=(32, 32), u8=u8, s_row=s_row,
        sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="attn",
    )
    meta = {
        "snapshot": fmt,
        "names": NAMES_01.as_dict(),
        "partial": None,
        "model": {"model_type": "qwen3", "config_sha256": cfg_sha},
    }
    w = Writer(path, path.parent / f"spool_{path.stem}", names=NAMES_01)
    w.add(rec)
    w.close(meta)
    return path


def _make_tiny_drafter_ckpt(root: Path) -> Path:
    from safetensors.torch import save_file

    ddir = root / "tiny_drafter"
    ddir.mkdir(parents=True, exist_ok=True)
    (ddir / "config.json").write_text(json.dumps({"model_type": "dflash", "hidden_size": 32}), encoding="utf-8")
    torch.manual_seed(20261214)
    # Use fp32 values whose absmax/127 is not exact in fp16 so FP32 scale precision is verified directly
    q_w = torch.randn(32, 32, dtype=torch.float32) * 0.1234567 + 1e-5
    tensors = {
        "model.layers.0.self_attn.q_proj.weight": q_w,
        "model.layers.0.input_layernorm.weight": torch.ones(32, dtype=torch.bfloat16),
    }
    save_file(tensors, str(ddir / "model.safetensors"))
    return ddir


def test_drafter_20_dev_plain8_packed_verify_and_cross_snapshot_refusal(tmp_path: Path):
    target_20 = _make_tiny_target_fitq(tmp_path / "target20", fmt="2.0-dev")
    ddir = _make_tiny_drafter_ckpt(tmp_path)

    # 1. FITQ 2.0-dev plain8 drafter (safetensors folder + FP32 scales + verify PASS + pairs PASS)
    out_p8 = tmp_path / "drafter20_plain8"
    rc = fq_drafter.main([
        "--model", str(ddir), "--target", str(target_20), "--out", str(out_p8),
        "--linear", "plain8", "--device", "cpu",
    ])
    assert rc == 0
    assert (out_p8 / "fitq_manifest.json").is_file()
    assert (out_p8 / "model.safetensors").is_file()
    rep_p8 = verify_target(out_p8, check_payloads=True)
    assert rep_p8["ok"], f"verify_target failed: {rep_p8['errors']}"
    assert rep_p8["snapshot"] == "2.0-dev"
    assert rep_p8["is_drafter"] is True
    ok_pair, why_pair = fq_drafter.pairs(out_p8, target_20)
    assert ok_pair, why_pair

    with fitq_read(out_p8) as f:
        assert f.version == 2
        assert f.snapshot == "2.0-dev"
        assert "required_features" not in f.meta
        qname = "model.layers.0.self_attn.q_proj.weight"
        assert "s_row_dtype" not in f.entry(qname)
        s_row = f.packed(qname)["s_row"]
        assert s_row.dtype == torch.float32
        assert not torch.equal(s_row, s_row.to(torch.float16).to(torch.float32))

    # 2. FITQ 2.0-dev packed drafters (fq4 + fq6) with FP32 scales + verify PASS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for code_name in ("fq4", "fq6"):
        out_pk = tmp_path / f"drafter20_{code_name}"
        rc_pk = fq_drafter.main([
            "--model", str(ddir), "--target", str(target_20), "--out", str(out_pk),
            "--linear", code_name, "--effort", "keep64", "--device", dev,
        ])
        assert rc_pk == 0, f"drafter failed for {code_name}"
        rep_pk = verify_target(out_pk, check_payloads=True)
        assert rep_pk["ok"], f"verify_target failed for {code_name}: {rep_pk['errors']}"
        with fitq_read(out_pk) as f:
            assert f.version == 2
            assert f.snapshot == "2.0-dev"
            assert "required_features" not in f.meta
            qname = "model.layers.0.self_attn.q_proj.weight"
            assert f.entry(qname)["code"] == code_name
            assert f.entry(qname)["tile_order"] == "input_major"
            assert "s_row_dtype" not in f.entry(qname)
            assert f.packed(qname)["s_row"].dtype == torch.float32

    # 3. Planted-fault RED: removed --format and legacy FITQ 1.0 --linear t4 MUST be rejected!
    with pytest.raises(SystemExit):
        fq_drafter.parser().parse_args([str(ddir), str(target_20), str(tmp_path / "bad_fmt"), "--format", "1.0"])
    with pytest.raises(SystemExit):
        fq_drafter.parser().parse_args([str(ddir), str(target_20), str(tmp_path / "bad_t4"), "--linear", "t4"])


def test_codes_fitq20_preset_monotonic_mse_and_beats_fitq10():
    from fitq.budget import probe_math, rules

    preset_path = Path(automap.__file__).resolve().parent / "presets" / "codes_fitq20.json"
    assert preset_path.is_file()
    doc = json.loads(preset_path.read_text(encoding="utf-8"))
    assert doc["schema"] == "fitq20-calc-codes/1"

    expected_order = (
        "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
        "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "8",
    )
    assert automap.WIDTH_ORDER_20 == expected_order
    assert probe_math.width_order_for("2.0-dev") == expected_order

    mse_20 = probe_math.width_mse_map("2.0-dev")
    assert mse_20 == automap.WIDTH_MSE_20

    # Strictly monotonic MSE pricing from fq0p5 down to plain8 ("8")
    vals = [mse_20[w] for w in expected_order]
    assert all(a > b > 0.0 for a, b in zip(vals, vals[1:])), vals

    # FITQ 2.0-dev strictly beats FITQ 1.0 on identical Gaussian tiles at 2, 2.5, 3, and 6 bpw
    ref10 = doc["fitq10_ref_gauss_measured"]
    assert mse_20["fq2"] < ref10["t2"]
    assert doc["codes"]["2"]["vs_fitq10_gauss"] < 1.0
    assert mse_20["fq2p5"] < ref10["t2p5"]
    assert mse_20["fq3"] < ref10["t3"]
    assert mse_20["fq6"] < ref10["t6"]
    assert rules.preset_role_ratio("6", "head", preset="codes_fitq20.json") == pytest.approx(
        rules.preset_role_ratio("6", "head")
    )

    # Role-specific expert MSE curves for FITQ 2.0 cover all 15 fq* codes monotonically
    role_20 = automap._load_expert_role_mses("2.0-dev")
    assert set(role_20["down"].keys()) == set(automap._PEREXPERT_CAND_WIDTHS_20)
    for kind in ("gate_up", "down"):
        rvals = [role_20[kind][w] for w in automap._PEREXPERT_CAND_WIDTHS_20]
        assert all(a > b > 0.0 for a, b in zip(rvals, rvals[1:])), (kind, rvals)

    # Planted-fault RED: unknown format rejected by width_mse_map
    with pytest.raises(ValueError, match="unsupported FITQ format"):
        probe_math.width_mse_map("9.9")


def test_packedrow_budget_matches_serialized_stream_words():
    from fitq.budget.memory import tensor_storage_bytes
    from fitq.format.codes import CodeChoice
    from fitq.format.tables import row_words

    for code in ("fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"):
        choice = CodeChoice(code)
        for dim in (96, 128, 256, 352, 2048):
            expected = 7 * (4 * row_words(dim, choice.V, choice.kS) + 2)
            assert tensor_storage_bytes((7, dim), "packedrow", bits=choice.bits_per_weight) == expected
    with pytest.raises(ValueError):
        tensor_storage_bytes((7, 128), "packedrow", bits=float("nan"))


def test_quantize_table_embedding_20_dev_and_cross_snapshot_refusal(tmp_path: Path):
    # Build stub model WITH a host-side PLE n-gram table so --table pricing & forwarding are exercised end-to-end
    mdir = tmp_path / "tiny_qwen3_table"
    mdir.mkdir(parents=True, exist_ok=True)
    vocab, hidden, inter = 1024, 256, 512
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hdr = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, 0]},
        "model.norm.weight": {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]},
        "lm_head.weight": {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": [0, 0]},
        "model.ple_embedding.ngram_embedding.shard_0.weight": {
            "dtype": "BF16", "shape": [65536, hidden], "data_offsets": [0, 0],
        },
    }
    for l in range(2):
        p = f"model.layers.{l}."
        hdr[f"{p}input_layernorm.weight"] = {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]}
        hdr[f"{p}post_attention_layernorm.weight"] = {"dtype": "BF16", "shape": [hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.q_proj.weight"] = {"dtype": "BF16", "shape": [hidden, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.k_proj.weight"] = {"dtype": "BF16", "shape": [hidden // 2, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.v_proj.weight"] = {"dtype": "BF16", "shape": [hidden // 2, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}self_attn.o_proj.weight"] = {"dtype": "BF16", "shape": [hidden, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.gate_proj.weight"] = {"dtype": "BF16", "shape": [inter, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.up_proj.weight"] = {"dtype": "BF16", "shape": [inter, hidden], "data_offsets": [0, 0]}
        hdr[f"{p}mlp.down_proj.weight"] = {"dtype": "BF16", "shape": [hidden, inter], "data_offsets": [0, 0]}
    hb = json.dumps(hdr).encode("utf-8")
    (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb)

    txt_dir = tmp_path / "calib_tbl"
    txt_dir.mkdir()
    torch.save(torch.zeros((4, 32), dtype=torch.long), txt_dir / "tokens.pt")
    (txt_dir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 32}), encoding="utf-8")

    # 1. inspect_model sizes packed fq2..fq6 accurately in FITQ 2.0 (packed4row retired)
    info_20 = inspect_model(mdir, fmt="2.0-dev")
    t20 = info_20["table_bytes_by_mode"]
    assert "packed4row" not in t20
    assert t20["fq2"] < t20["fq4"] < t20["fq6"] < t20["int8row"] < t20["exact"]
    assert "t4" not in t20 and "t6" not in t20
    e20 = info_20["embed_bytes_by_mode"]
    assert e20["fq2"] < e20["fq4"] < e20["fq6"] < e20["int8row"] < e20["exact"]
    # Lookup rows use one FP16 scale each, independent of linear-layer scale precision.
    assert t20["fq4"] == 65536 * (hidden // 2 + 2)
    assert e20["fq4"] == vocab * (hidden // 2 + 2)

    # 2. quantize --table fq4 / --embedding fq4 --dry-run succeeds & prices accurately
    def _run_q(*extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable, "-m", "fitq", "quantize",
                "--model", str(mdir), "--calib", str(txt_dir), "--bpw", "3.5",
                "--out", str(tmp_path / "out_q"), "--device", "cpu", "--dry-run", *extra,
            ],
            capture_output=True, text=True,
        )

    r_fq4 = _run_q("--table", "fq4")
    assert r_fq4.returncode == 0, f"stdout={r_fq4.stdout}\nstderr={r_fq4.stderr}"
    p_fq4 = json.loads(r_fq4.stdout)
    assert p_fq4["table"] == "fq4"
    conv_fq4 = next(s for s in p_fq4["stages"] if s["name"] == "convert")["argv"]
    assert conv_fq4[conv_fq4.index("--table") + 1] == "fq4"

    r_p4 = _run_q("--table", "packed4row")
    assert r_p4.returncode != 0

    r_i8 = _run_q("--table", "int8row")
    assert r_i8.returncode == 0, r_i8.stderr
    p_i8 = json.loads(r_i8.stdout)
    assert p_fq4["auto_width_map"]["host_table_gb"] < p_i8["auto_width_map"]["host_table_gb"]

    r_emb = _run_q("--table", "int8", "--embedding", "fq4")
    assert r_emb.returncode == 0, r_emb.stderr
    p_emb = json.loads(r_emb.stdout)
    assert p_emb["embedding"] == "fq4"
    conv_emb = next(s for s in p_emb["stages"] if s["name"] == "convert")["argv"]
    assert conv_emb[conv_emb.index("--embedding") + 1] == "fq4"
    assert p_emb["auto_width_map"]["embedding_disk_gb"] < p_i8["auto_width_map"]["embedding_disk_gb"]

    # 3. Planted-fault RED: legacy FITQ 1.0 --table names MUST be refused!
    for bad_args in (
        ("--table", "t4"),
        ("--table", "t6"),
    ):
        r_bad = _run_q(*bad_args)
        assert r_bad.returncode == 2, f"expected refusal for {bad_args}, got rc={r_bad.returncode}\n{r_bad.stdout}\n{r_bad.stderr}"

    with pytest.raises(AutoMapError, match="--table"):
        automap.generate(mdir, bpw=4.0, table="t4", fmt="2.0-dev")
