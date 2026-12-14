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

    # 1. Default (FITQ 1.0) stays backward-compatible
    r10 = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0",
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

    # 2. FITQ 2.0-dev with --starts 2 threads through plan, plan_map, and conv_argv
    r20 = subprocess.run(
        [
            sys.executable, "-m", "fitq", "quantize",
            "--model", str(mdir), "--text", str(txt_dir), "--bpw", "3.5",
            "--format", "2.0-dev", "--starts", "2",
            "--out", str(out_20), "--device", "cpu", "--dry-run",
        ],
        capture_output=True, text=True,
    )
    assert r20.returncode == 0, f"stdout={r20.stdout}\nstderr={r20.stderr}"
    p20 = json.loads(r20.stdout)
    assert p20["fitq_format"] == "2.0-dev"
    assert p20["starts"] == 2
    assert p20["auto_width_map"]["fitq_format"] == "2.0-dev"
    conv20 = next(s for s in p20["stages"] if s["name"] == "convert")["argv"]
    assert conv20[conv20.index("--format") + 1] == "2.0-dev"
    assert conv20[conv20.index("--starts") + 1] == "2"
    pm20 = next(s for s in p20["stages"] if s["name"] == "plan_map")["config"]
    assert pm20["fitq_format"] == "2.0-dev"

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

    # Signatures distinguish format and starts even with identical --out
    a10 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0", "--out", str(out_10), "--device", "cpu",
    ])
    a20_s1 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0", "--format", "2.0-dev", "--out", str(out_10), "--device", "cpu",
    ])
    a20_s2 = fq_quantize.parser().parse_args([
        "--model", str(mdir), "--text", str(txt_dir), "--bpw", "4.0", "--format", "2.0-dev", "--starts", "2", "--out", str(out_10), "--device", "cpu",
    ])
    sig_10 = fq_quantize.plan_signature(fq_quantize.build_plan(a10))
    sig_20_s1 = fq_quantize.plan_signature(fq_quantize.build_plan(a20_s1))
    sig_20_s2 = fq_quantize.plan_signature(fq_quantize.build_plan(a20_s2))
    assert len({sig_10, sig_20_s1, sig_20_s2}) == 3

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
        **({"required_features": ["fp32_scales"]} if fmt == "2.0-dev" else {}),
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
    target_20 = _make_tiny_target_fitq(tmp_path / "target20.fitq", fmt="2.0-dev")
    target_10 = _make_tiny_target_fitq(tmp_path / "target10.fitq", fmt="1.0")
    ddir = _make_tiny_drafter_ckpt(tmp_path)

    # 1. FITQ 2.0-dev plain8 drafter (FP32 scales + required_features + verify PASS + pairs PASS)
    out_p8 = tmp_path / "drafter20_plain8.fitq"
    rc = fq_drafter.main([
        "--model", str(ddir), "--target", str(target_20), "--out", str(out_p8),
        "--format", "2.0-dev", "--linear", "plain8", "--device", "cpu",
    ])
    assert rc == 0
    rep_p8 = verify_target(out_p8, check_payloads=True)
    assert rep_p8["ok"], f"verify_target failed: {rep_p8['errors']}"
    assert rep_p8["snapshot"] == "2.0-dev"
    assert rep_p8["is_drafter"] is True
    ok_pair, why_pair = fq_drafter.pairs(out_p8, target_20)
    assert ok_pair, why_pair

    with fitq_read(out_p8) as f:
        assert f.snapshot == "2.0-dev"
        assert f.meta["required_features"] == ["fp32_scales"]
        qname = "model.layers.0.self_attn.q_proj.weight"
        assert f.entry(qname)["s_row_dtype"] == "fp32"
        s_row = f.packed(qname)["s_row"]
        assert s_row.dtype == torch.float32
        assert not torch.equal(s_row, s_row.to(torch.float16).to(torch.float32))

    # 2. FITQ 2.0-dev packed drafters (fq4 + fq6) with FP32 scales + verify PASS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for code_name in ("fq4", "fq6"):
        out_pk = tmp_path / f"drafter20_{code_name}.fitq"
        rc_pk = fq_drafter.main([
            "--model", str(ddir), "--target", str(target_20), "--out", str(out_pk),
            "--format", "2.0-dev", "--linear", code_name, "--effort", "keep64", "--device", dev,
        ])
        assert rc_pk == 0, f"drafter failed for {code_name}"
        rep_pk = verify_target(out_pk, check_payloads=True)
        assert rep_pk["ok"], f"verify_target failed for {code_name}: {rep_pk['errors']}"
        with fitq_read(out_pk) as f:
            assert f.snapshot == "2.0-dev"
            assert f.meta["required_features"] == ["fp32_scales"]
            qname = "model.layers.0.self_attn.q_proj.weight"
            assert f.entry(qname)["code"] == code_name
            assert f.entry(qname)["s_row_dtype"] == "fp32"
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
