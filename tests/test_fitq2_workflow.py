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
    info_10 = inspect_model(mdir, fmt="1.0")
    info_20 = inspect_model(mdir, fmt="2.0-dev")

    # 1.0 default and explicit fmt="1.0" are identical
    assert info_def["units"] == info_10["units"]
    assert info_def["lm_head_bytes_plain8"] == info_10["lm_head_bytes_plain8"]

    # Every trunk AllocUnit uses 2 B/row in 1.0 and 4 B/row in 2.0-dev
    assert len(info_10["units"]) == len(info_20["units"]) and len(info_20["units"]) > 0
    total_trunk_rows = 0
    for u1, u2 in zip(info_10["units"], info_20["units"]):
        assert u1.uid == u2.uid
        assert u1.out_rows == u2.out_rows
        assert u1.scale_bytes_per_row == 2
        assert u2.scale_bytes_per_row == 4
        assert u1.scale_bytes == u1.out_rows * 2
        assert u2.scale_bytes == u2.out_rows * 4
        assert u2.storage_bytes("fq4") - u1.storage_bytes("4") == float(u1.out_rows * 2)
        total_trunk_rows += u1.out_rows

    # lm_head linear plain8 uses 4 B/row in 2.0-dev vs 2 B/row in 1.0
    assert info_10["lm_head_unit"].scale_bytes_per_row == 2
    assert info_20["lm_head_unit"].scale_bytes_per_row == 4
    assert info_20["lm_head_unit"].scale_bytes - info_10["lm_head_unit"].scale_bytes == vocab * 2
    assert info_20["lm_head_bytes_plain8"] - info_10["lm_head_bytes_plain8"] == float(vocab * 2)

    # Table embeddings remain FP16 (int8row = 2 B/row) in both 1.0 and 2.0-dev
    assert info_20["embed_bytes_by_mode"]["int8row"] == info_10["embed_bytes_by_mode"]["int8row"]
    assert total_trunk_rows > 0

    # AllocUnit default scale_bytes_per_row remains 2 for direct callers
    u_direct = AllocUnit("u", 0, "mlp", ("k",), numel=256 * 256, out_rows=256, importance=1.0)
    assert u_direct.scale_bytes_per_row == 2
    assert u_direct.scale_bytes == 512

    # nearest_valid_bits: 1.0 uses VALID_BITS (2..6), 2.0-dev uses VALID_BITS_20 (0.5..6)
    assert nearest_valid_bits(1.2) == 2
    assert nearest_valid_bits(4.5) == 4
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

    # 1. Uniform 4-bit: exact byte delta between 2.0-dev and 1.0 is strictly +2 B/row for every linear row
    g10_u4 = automap.generate(mdir, uniform_bits=4, fmt="1.0")
    g20_u4 = automap.generate(mdir, uniform_bits=4, fmt="2.0-dev")
    assert "fitq_format" not in g10_u4["summary"]
    assert g20_u4["summary"]["fitq_format"] == "2.0-dev"
    assert set(g10_u4["width_map"]["groups"].values()) == {"4"}
    assert set(g20_u4["width_map"]["groups"].values()) == {"fq4"}
    assert set(g20_u4["summary"]["code_shares"].keys()) == {"fq4"}

    info10 = inspect_model(mdir, fmt="1.0")
    total_lin_rows = sum(u.out_rows for u in info10["units"]) + vocab
    expected_delta_bytes = float(total_lin_rows * 2)
    assert expected_delta_bytes > 5e5
    got_disk_delta = (g20_u4["summary"]["disk_gb"] - g10_u4["summary"]["disk_gb"]) * 1e9
    got_vram_delta = (g20_u4["summary"]["text_gpu_vram_gib"] - g10_u4["summary"]["text_gpu_vram_gib"]) * (1 << 30)
    assert abs(got_disk_delta - expected_delta_bytes) <= 1.1e5
    assert abs(got_vram_delta - expected_delta_bytes) <= 1.2e5

    # 2. Sub-2-bit 2.0-dev allocation works cleanly and emits fq* codes, while 1.0 refuses
    g20_low = automap.generate(mdir, bpw=1.5, fmt="2.0-dev", allow_lowbit=True)
    vals_low = set(g20_low["width_map"]["groups"].values())
    assert vals_low.issubset(set(automap.WIDTH_ORDER_20))
    assert any(v.startswith("fq") and automap.WIDTH_BITS_20[v] < 2.0 for v in vals_low)

    g20_u125 = automap.generate(mdir, uniform_bits=1.25, fmt="2.0-dev")
    assert set(g20_u125["width_map"]["groups"].values()) == {"fq1p25"}

    with pytest.raises(AutoMapError, match="--bpw"):
        automap.generate(mdir, bpw=1.5, fmt="1.0")
    with pytest.raises(ValueError):
        automap.generate(mdir, uniform_bits=1.25, fmt="1.0")

    # 3. target_gb with allow_lowbit=False exercises _resolve_targeting_budget_20 cleanly (no KeyError)
    g20_cap = automap.generate(mdir, target_gb=g20_u4["summary"]["disk_gb"], fmt="2.0-dev", allow_lowbit=False)
    assert g20_cap["summary"]["fitq_format"] == "2.0-dev"
    assert all(automap.WIDTH_BITS_20[w] >= 3.0 for w in g20_cap["width_map"]["groups"].values())


def test_quantize_dry_run_format_20_dev_and_starts(tmp_path: Path):
    mdir = _make_stub_hf_model(tmp_path)
    txt_dir = tmp_path / "calib"
    txt_dir.mkdir()
    torch.save(torch.zeros((4, 32), dtype=torch.long), txt_dir / "tokens.pt")
    (txt_dir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 32}), encoding="utf-8")

    out_10 = tmp_path / "out_10"
    out_20 = tmp_path / "out_20"

    # 1. Explicit FITQ 1.0 stays backward-compatible
    r10 = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0",
            "--format", "1.0",
            "--out", str(out_10), "--device", "cpu", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r10.returncode == 0, f"stdout={r10.stdout}\nstderr={r10.stderr}"
    p10 = json.loads(r10.stdout)
    assert p10["fitq_format"] == "1.0"
    assert "starts" not in p10
    conv10 = next(s for s in p10["stages"] if s["name"] == "convert")["argv"]
    assert conv10[conv10.index("--format") + 1] == "1.0"
    assert "--starts" not in conv10
    pm10 = next(s for s in p10["stages"] if s["name"] == "plan_map")["config"]
    assert "fitq_format" not in pm10
    sens10 = next(s for s in p10["stages"] if s["name"] == "sensitivity")["argv"]
    assert "--format" not in sens10
    assert "--starts" not in sens10

    # 2. FITQ 2.0-dev default defaults to --starts 1 and threads through all stages (1-Bwd Fisher 128x4)
    r20 = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--text", str(txt_dir), "--bpw", "3.5",
            "--format", "2.0-dev",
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
    assert sens20[sens20.index("--max-rows") + 1] == "128"
    assert sens20[sens20.index("--probes") + 1] == "4"

    # 2b. FITQ 2.0-dev --quality fast defaults to --starts 1 when --starts is omitted
    r20_fast = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--text", str(txt_dir), "--bpw", "3.5",
            "--format", "2.0-dev", "--quality", "fast",
            "--out", str(tmp_path / "out_20_fast"), "--device", "cpu", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r20_fast.returncode == 0, f"stdout={r20_fast.stdout}\nstderr={r20_fast.stderr}"
    p20_fast = json.loads(r20_fast.stdout)
    assert p20_fast["starts"] == 1
    conv20_fast = next(s for s in p20_fast["stages"] if s["name"] == "convert")["argv"]
    assert conv20_fast[conv20_fast.index("--starts") + 1] == "1"

    # 3. FITQ 2.0-dev supports sub-2-bit uniform --bits 1.5 --starts 4
    r20_b = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--text", str(txt_dir), "--bits", "1.5",
            "--format", "2.0-dev", "--starts", "4",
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

    # Signatures distinguish format and starts even with identical --out (default balanced -> starts=1, --preset max -> starts=2)
    a10 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0", "--format", "1.0", "--out", str(out_10), "--device", "cpu",
    ])
    a20_def = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0", "--format", "2.0-dev", "--out", str(out_10), "--device", "cpu",
    ])
    a20_s1 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0", "--format", "2.0-dev", "--starts", "1", "--out", str(out_10), "--device", "cpu",
    ])
    a20_s2 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0", "--format", "2.0-dev", "--starts", "2", "--out", str(out_10), "--device", "cpu",
    ])
    a20_s4 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0", "--format", "2.0-dev", "--starts", "4", "--out", str(out_10), "--device", "cpu",
    ])
    sig_10 = fq_quantize.plan_signature(fq_quantize.build_plan(a10))
    sig_20_def = fq_quantize.plan_signature(fq_quantize.build_plan(a20_def))
    sig_20_s1 = fq_quantize.plan_signature(fq_quantize.build_plan(a20_s1))
    sig_20_s2 = fq_quantize.plan_signature(fq_quantize.build_plan(a20_s2))
    sig_20_s4 = fq_quantize.plan_signature(fq_quantize.build_plan(a20_s4))
    assert sig_20_def == sig_20_s1
    assert len({sig_10, sig_20_s1, sig_20_s2, sig_20_s4}) == 4

    # 4. Planted-fault RED: --starts 2 or --bits 1.5 refused under --format 1.0
    r_bad_starts = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0",
            "--format", "1.0", "--starts", "2", "--out", str(tmp_path / "bad_s"), "--device", "cpu", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r_bad_starts.returncode == 2
    assert "2.0-dev" in r_bad_starts.stderr

    r_bad_bits = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--text", str(txt_dir), "--bits", "1.5",
            "--format", "1.0", "--out", str(tmp_path / "bad_b"), "--device", "cpu", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r_bad_bits.returncode == 2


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
    target_10 = _make_tiny_target_fitq(tmp_path / "target10.fitq", fmt="1.0")
    ddir = _make_tiny_drafter_ckpt(tmp_path)

    # 1. FITQ 2.0-dev plain8 drafter (safetensors folder + FP32 scales + verify PASS + pairs PASS)
    out_p8 = tmp_path / "drafter20_plain8"
    rc = fq_drafter.main([
        "--model", str(ddir), "--target", str(target_20), "--out", str(out_p8),
        "--format", "2.0-dev", "--linear", "plain8", "--device", "cpu",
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
            "--format", "2.0-dev", "--linear", code_name, "--effort", "keep64", "--device", dev,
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

    # 3. FITQ 1.0 plain8 drafter stays strict (FP16 scales, no required_features)
    out_10 = tmp_path / "drafter10_plain8.fitq"
    rc_10 = fq_drafter.main([
        "--model", str(ddir), "--target", str(target_10), "--out", str(out_10),
        "--format", "1.0", "--linear", "plain8", "--device", "cpu",
    ])
    assert rc_10 == 0
    rep_10 = verify_target(out_10, check_payloads=True)
    assert rep_10["ok"], f"verify_target failed for 1.0 drafter: {rep_10['errors']}"
    with fitq_read(out_10) as f:
        assert f.snapshot == "1.0"
        assert "required_features" not in f.meta
        qname = "model.layers.0.self_attn.q_proj.weight"
        assert "s_row_dtype" not in f.entry(qname)
        assert f.packed(qname)["s_row"].dtype == torch.float16

    # 4. Planted-fault RED: cross-snapshot codes & 1.0 multi-start MUST be refused!
    rc_bad1 = fq_drafter.main([
        "--model", str(ddir), "--target", str(target_10), "--out", str(tmp_path / "bad_10_fq4.fitq"),
        "--format", "1.0", "--linear", "fq4", "--device", "cpu",
    ])
    assert rc_bad1 == 2

    rc_bad2 = fq_drafter.main([
        "--model", str(ddir), "--target", str(target_20), "--out", str(tmp_path / "bad_20_t4.fitq"),
        "--format", "2.0-dev", "--linear", "t4", "--device", "cpu",
    ])
    assert rc_bad2 == 2

    rc_bad3 = fq_drafter.main([
        "--model", str(ddir), "--target", str(target_10), "--out", str(tmp_path / "bad_10_s2.fitq"),
        "--format", "1.0", "--linear", "t4", "--starts", "2", "--device", "cpu",
    ])
    assert rc_bad3 == 2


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
    assert probe_math.width_order_for("1.0") == rules.WIDTH_ORDER

    mse_20 = probe_math.width_mse_map("2.0-dev")
    assert mse_20 == automap.WIDTH_MSE_20
    assert probe_math.width_mse_map("1.0") == rules.WIDTH_MSE

    # Strictly monotonic MSE pricing from fq0p5 down to plain8 ("8")
    vals = [mse_20[w] for w in expected_order]
    assert all(a > b > 0.0 for a, b in zip(vals, vals[1:])), vals

    # FITQ 2.0-dev strictly beats FITQ 1.0 on identical Gaussian tiles at 2, 2.5, 3, and 6 bpw
    ref10 = doc["fitq10_ref_gauss_measured"]
    assert mse_20["fq2"] < ref10["t2"]
    assert doc["codes"]["2"]["vs_fitq10_gauss"] < 1.0
    assert mse_20["fq2p5"] < ref10["t2p5"]
    assert mse_20["fq3"] < ref10["t3"] and mse_20["fq3"] < rules.WIDTH_MSE["3"]
    assert mse_20["fq6"] < ref10["t6"] and mse_20["fq6"] < rules.WIDTH_MSE["t6"]
    assert rules.preset_role_ratio("6", "head", preset="codes_fitq20.json") < rules.preset_role_ratio("6", "head")

    # Role-specific expert MSE curves for 1.0 stay unchanged while 2.0-dev covers all 15 fq* codes monotonically
    role_10 = automap._load_expert_role_mses("1.0")
    role_20 = automap._load_expert_role_mses("2.0-dev")
    assert set(role_10["down"].keys()) == set(automap._PEREXPERT_CAND_WIDTHS)
    assert set(role_20["down"].keys()) == set(automap._PEREXPERT_CAND_WIDTHS_20)
    for kind in ("gate_up", "down"):
        rvals = [role_20[kind][w] for w in automap._PEREXPERT_CAND_WIDTHS_20]
        assert all(a > b > 0.0 for a, b in zip(rvals, rvals[1:])), (kind, rvals)

    # Planted-fault RED: unknown format rejected by width_mse_map
    with pytest.raises(ValueError, match="unsupported FITQ format"):
        probe_math.width_mse_map("9.9")


def test_auto_sensitivity_format_20_dev_cli_probes_and_assembly(tmp_path: Path):
    from fitq.budget import auto_sensitivity, probe_math, rules

    # 1. CLI parsing for --format 2.0-dev, --starts, and 2.0-dev probe pairs
    p = auto_sensitivity.parser()
    a_def = p.parse_args(["--out", str(tmp_path / "s10")])
    assert a_def.format == "1.0"
    assert a_def.starts is None

    a_20 = p.parse_args([
        "--out", str(tmp_path / "s20"), "--format", "2.0-dev", "--starts", "2", "--probe-pair", "fq2_fq4",
    ])
    assert a_20.format == "2.0-dev"
    assert a_20.starts == 2
    assert a_20.probe_pair == "fq2_fq4"

    # 2. Probe selection: 2.0-dev selects fq* specs; 1.0 stays on t* specs and refuses fq* pairs
    assert probe_math._probe_spec_for_unit("mlp", "lo", "fq2_fq4", fmt="2.0-dev")[0] == "fq2_eq"
    assert probe_math._probe_spec_for_unit("mlp", "hi", "fq2_fq4", fmt="2.0-dev")[0] == "fq4_eq"
    assert probe_math._probe_spec_for_unit("attn", "lo", "fq2_fq4", fmt="2.0-dev")[0] == "fq3_eq"
    assert probe_math._probe_spec_for_unit("attn", "hi", "fq2_fq4", fmt="2.0-dev")[0] == "fq5_eq"
    assert probe_math._probe_spec_for_unit("mlp", "lo", "t2p5_t5", fmt="2.0-dev")[0] == "fq2p5_eq"
    assert probe_math._probe_spec_for_unit("attn", "hi", "t2p5_t5", fmt="2.0-dev")[0] == "fq5_eq"
    assert probe_math._probe_spec_for_unit("mlp", "lo", "t2p5_t5", fmt="1.0")[0] == "t2p5_eq"
    with pytest.raises(ValueError, match="unknown probe_pair"):
        probe_math._probe_spec_for_unit("mlp", "lo", "fq2_fq4", fmt="1.0")

    # 3. 2-point curve & document assembly for 2.0-dev vs 1.0 backward compatibility
    c20, _ = probe_math._curve_from_2pt(0.08, 0.070, 0.01, 0.0045, fmt="2.0-dev")
    c10, _ = probe_math._curve_from_2pt(0.08, 0.070, 0.01, 0.0045, fmt="1.0")
    assert tuple(c20.keys()) == automap.WIDTH_ORDER_20
    assert tuple(c10.keys()) == rules.WIDTH_ORDER
    assert c20["fq0p5"] > c20["fq2"] > c20["fq4"] > c20["fq6"] > c20["8"] > 0.0

    mdir = _make_stub_hf_model(tmp_path)
    info = inspect_model(mdir, fmt="2.0-dev")
    units_meta = [{"uid": u.uid, "layer": int(u.layer), "role": str(u.role)} for u in info["units"]]
    probes_stub = {
        "lo": {
            "unit_iso_sq_by_domain": {"code": {u["uid"]: [0.1, 0.07] for u in units_meta}},
            "layer_iso_sq_by_domain": {"code": {0: 0.4, 1: 0.4}},
            "layer_map_kl_by_domain": {"code": {0: 0.08, 1: 0.08}},
            "sublayer_map_kl_by_domain": {"code": {g: {0: 0.04, 1: 0.04} for g in probe_math.ROLE_GROUPS_2PT}},
            "direct_unit_kl_by_domain": {"code": {}},
        },
        "hi": {
            "unit_iso_sq_by_domain": {"code": {u["uid"]: [0.01, 0.0045] for u in units_meta}},
            "layer_iso_sq_by_domain": {"code": {0: 0.04, 1: 0.04}},
            "layer_map_kl_by_domain": {"code": {0: 0.01, 1: 0.01}},
            "sublayer_map_kl_by_domain": {"code": {g: {0: 0.005, 1: 0.005} for g in probe_math.ROLE_GROUPS_2PT}},
            "direct_unit_kl_by_domain": {"code": {}},
        },
    }
    doc_20 = probe_math._assemble_sensitivity_doc_2pt(
        model_path=str(mdir), rows=4, seq_len=32, seed=0, n_layers=2, domains=["code"],
        units_meta=units_meta, probes=probes_stub, probe_pair="fq2_fq4", layer_regimes=None,
        head_curve_by_domain={"code": {"fq6": 0.002, "8": 0.0005}},
        route_counts=None, expert_errors=None, fitq_fmt="2.0-dev", starts=2,
    )
    assert doc_20["format"] == "fitq-sensitivity/1"
    assert doc_20["fitq_format"] == "2.0-dev"
    assert doc_20["starts"] == 2
    assert doc_20["probe_points"] == {
        "low_mlp": "fq2_eq", "high_mlp": "fq4_eq",
        "low_attn": "fq3_eq", "high_attn": "fq5_eq",
    }
    assert set(doc_20["units"][units_meta[0]["uid"]].keys()) == set(automap.WIDTH_ORDER_20)
    assert set(doc_20["units"]["head"].keys()) == {"fq6", "8"}

    # Sensitivity JSON feeds cleanly into automap.generate(..., alloc="sensitivity", fmt="2.0-dev")
    sdir = tmp_path / "sens_20"
    probe_math._write_sensitivity_json(sdir, doc_20)
    gen_20 = automap.generate(mdir, bpw=3.5, alloc="sensitivity", sensitivity_dir=sdir, fmt="2.0-dev")
    assert gen_20["summary"]["fitq_format"] == "2.0-dev"
    assert gen_20["summary"]["sensitivity_matched_units"] >= len(units_meta)

    # 1.0 sensitivity doc stays 100% backward-compatible (no fitq_format / starts keys)
    doc_10 = probe_math._assemble_sensitivity_doc_2pt(
        model_path=str(mdir), rows=4, seq_len=32, seed=0, n_layers=2, domains=["code"],
        units_meta=units_meta, probes=probes_stub, probe_pair="t2p5_t5", layer_regimes=None,
        head_curve_by_domain={"code": {"t6": 0.002, "8": 0.0005}},
        route_counts=None, expert_errors=None, fitq_fmt="1.0", starts=1,
    )
    assert doc_10["format"] == "fitq-sensitivity/1"
    assert "fitq_format" not in doc_10
    assert "starts" not in doc_10
    assert doc_10["probe_points"] == {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t5_eq"}

    # 4. Planted-fault RED: auto_sensitivity CLI refuses --format 1.0 --starts 2 and --format 1.0 --probe-pair fq2_fq4
    txt_dir = tmp_path / "calib_sens"
    txt_dir.mkdir()
    torch.save(torch.zeros((4, 32), dtype=torch.long), txt_dir / "tokens.pt")
    (txt_dir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 32}), encoding="utf-8")

    rc_bad_s = auto_sensitivity.main([
        "--model", str(mdir), "--text", str(txt_dir), "--out", str(tmp_path / "bad_s"),
        "--format", "1.0", "--starts", "2", "--device", "cpu",
    ])
    assert rc_bad_s == 2

    rc_bad_p = auto_sensitivity.main([
        "--model", str(mdir), "--text", str(txt_dir), "--out", str(tmp_path / "bad_p"),
        "--format", "1.0", "--probe-pair", "fq2_fq4", "--device", "cpu",
    ])
    assert rc_bad_p == 2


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

    # 1. inspect_model sizes packed fq2..fq6 / packed4row accurately in 2.0-dev while keeping 1.0 strict
    info_10 = inspect_model(mdir, fmt="1.0")
    info_20 = inspect_model(mdir, fmt="2.0-dev")
    assert set(info_10["table_bytes_by_mode"].keys()) == {"int8row", "t4", "t6", "exact"}
    assert set(info_10["embed_bytes_by_mode"].keys()) == {"int8row", "exact"}
    t20 = info_20["table_bytes_by_mode"]
    assert t20["fq4"] == t20["packed4row"]
    assert t20["fq2"] < t20["fq4"] < t20["fq6"] < t20["int8row"] < t20["exact"]
    assert "t4" not in t20 and "t6" not in t20
    e20 = info_20["embed_bytes_by_mode"]
    assert e20["fq2"] < e20["fq4"] < e20["fq6"] < e20["int8row"] < e20["exact"]

    # 2. quantize --format 2.0-dev --table fq4 / packed4row / --embedding fq4 --dry-run succeeds & prices accurately
    def _run_q(*extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable, "-m", "fitq", "quantize",
                "--model", str(mdir), "--text", str(txt_dir), "--bpw", "3.5",
                "--out", str(tmp_path / "out_q"), "--device", "cpu", "--dry-run", *extra,
            ],
            capture_output=True, text=True,
        )

    r_fq4 = _run_q("--format", "2.0-dev", "--table", "fq4")
    assert r_fq4.returncode == 0, f"stdout={r_fq4.stdout}\nstderr={r_fq4.stderr}"
    p_fq4 = json.loads(r_fq4.stdout)
    assert p_fq4["table"] == "fq4"
    conv_fq4 = next(s for s in p_fq4["stages"] if s["name"] == "convert")["argv"]
    assert conv_fq4[conv_fq4.index("--table") + 1] == "fq4"

    r_p4 = _run_q("--format", "2.0-dev", "--table", "packed4row")
    assert r_p4.returncode == 0, r_p4.stderr
    p_p4 = json.loads(r_p4.stdout)
    assert p_p4["auto_width_map"]["host_table_gb"] == p_fq4["auto_width_map"]["host_table_gb"]

    r_i8 = _run_q("--format", "2.0-dev", "--table", "int8row")
    assert r_i8.returncode == 0, r_i8.stderr
    p_i8 = json.loads(r_i8.stdout)
    assert p_fq4["auto_width_map"]["host_table_gb"] < p_i8["auto_width_map"]["host_table_gb"]

    r_emb = _run_q("--format", "2.0-dev", "--embedding", "fq4")
    assert r_emb.returncode == 0, r_emb.stderr
    p_emb = json.loads(r_emb.stdout)
    assert p_emb["embedding"] == "fq4"
    conv_emb = next(s for s in p_emb["stages"] if s["name"] == "convert")["argv"]
    assert conv_emb[conv_emb.index("--embedding") + 1] == "fq4"
    assert p_emb["auto_width_map"]["embedding_disk_gb"] < p_i8["auto_width_map"]["embedding_disk_gb"]

    # 3. Planted-fault RED: cross-snapshot --table and --embedding names MUST be refused!
    for bad_args in (
        ("--format", "1.0", "--table", "fq4"),
        ("--format", "1.0", "--table", "packed4row"),
        ("--format", "1.0", "--embedding", "fq4"),
        ("--format", "2.0-dev", "--table", "t4"),
        ("--format", "2.0-dev", "--table", "t6"),
    ):
        r_bad = _run_q(*bad_args)
        assert r_bad.returncode == 2, f"expected refusal for {bad_args}, got rc={r_bad.returncode}\n{r_bad.stdout}\n{r_bad.stderr}"

    with pytest.raises(AutoMapError, match="--table"):
        automap.generate(mdir, bpw=4.0, table="t4", fmt="2.0-dev")
    with pytest.raises(AutoMapError, match="--table"):
        automap.generate(mdir, bpw=4.0, table="fq4", fmt="1.0")
    with pytest.raises(AutoMapError, match="--embedding"):
        automap.generate(mdir, bpw=4.0, embedding="fq4", fmt="1.0")
