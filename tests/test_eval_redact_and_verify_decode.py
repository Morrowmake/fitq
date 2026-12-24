# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for eval_report.json local path redaction, fitq verify lightweight reader2 sample decode,
and fitq verify vectors_v2/single + --weights-only support."""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq import eval as fq_eval
from fitq.format import container as hx
from fitq.verify import VerifyError, verify_target

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_eval_report_redacts_local_filesystem_paths(tmp_path: Path):
    """_build_eval_report never leaks raw local paths like /home/... or /mnt/... into eval_report.json."""
    orig_local = Path("/home/alice/models/Qwen4-35B-A3B")
    quant_local = Path("/mnt/fast/out/Qwen4-35B-A3B-FITQ-3.5bpw/fitq_manifest.json")
    n_rows, pred_len = 2, 4
    scored = {
        "kl": np.full((n_rows, pred_len), 0.02, dtype=np.float64),
        "rev_kl": np.full((n_rows, pred_len), 0.02, dtype=np.float64),
        "top1": np.ones((n_rows, pred_len), dtype=np.float64),
        "top5": np.ones((n_rows, pred_len), dtype=np.float64),
        "hc_mask": np.ones((n_rows, pred_len), dtype=np.float64),
        "hc_flip": np.zeros((n_rows, pred_len), dtype=np.float64),
        "nll_o": np.full((n_rows, pred_len), 1.5, dtype=np.float64),
        "nll_q": np.full((n_rows, pred_len), 1.52, dtype=np.float64),
    }
    score_mask = np.ones((n_rows, pred_len), dtype=bool)
    r1 = {
        "tensors_applied": 1,
        "a8_matrices": 1,
        "a8_block_size": 128,
        "eff_bs": 1,
        "skipped_tables": [],
        "scored": scored,
        "score_mask_np": score_mask,
        "row_lens": [pred_len + 1] * n_rows,
    }
    ids_1 = torch.zeros((n_rows, pred_len + 1), dtype=torch.long)
    text_info = {
        "source": "code=/home/alice/data/my_eval.jsonl, hf:org/dataset",
        "rows": n_rows,
        "seq_len": pred_len + 1,
        "score_tokens_mode": "all",
        "total_valid_tokens": n_rows * pred_len,
        "unpacked_single_doc": True,
    }
    report = fq_eval._build_eval_report(
        r1=r1,
        r2=None,
        ids_1=ids_1,
        ids_2=None,
        text_info_1=text_info,
        text_info_2=None,
        orig_dir=orig_local,
        quant_path=quant_local,
        dev_str="cpu",
        dtype="bf16",
        activation="a8",
        sim_tp=1,
        preset_key=None,
        in_sample_warning=False,
        layers_evaluated=1,
        eval_warnings=[],
        warn_fn=lambda _m: None,
        t0=0.0,
        gpus=None,
    )
    assert report["orig_model"] == "Qwen4-35B-A3B"
    assert report["quant_model"] == "Qwen4-35B-A3B-FITQ-3.5bpw"
    assert report["text"]["source"] == "code=my_eval.jsonl, hf:org/dataset"
    dumped = json.dumps(report)
    assert "/home/" not in dumped
    assert "/mnt/" not in dumped

    # Also verify HF hub cache paths resolve cleanly to org/repo
    hf_cache_dir = Path("/home/bob/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/abcdef12")
    report2 = fq_eval._build_eval_report(
        r1=r1,
        r2=None,
        ids_1=ids_1,
        ids_2=None,
        text_info_1=text_info,
        text_info_2=None,
        orig_dir=hf_cache_dir,
        quant_path=quant_local,
        dev_str="cpu",
        dtype="bf16",
        activation="a8",
        sim_tp=1,
        preset_key=None,
        in_sample_warning=False,
        layers_evaluated=1,
        eval_warnings=[],
        warn_fn=lambda _m: None,
        t0=0.0,
        gpus=None,
    )
    assert report2["orig_model"] == "Qwen/Qwen3-8B"
    assert "/home/" not in json.dumps(report2)


def test_fitq_verify_vectors_v2_single_and_e2e_and_weights_only(tmp_path: Path):
    """fitq verify passes out of the box on vectors_v2/single and vectors_v2/e2e_256x512,
    supports --weights-only, and still fails on a real folder missing config.json."""
    # 1. CLI fitq verify vectors_v2/single PASSES
    r_single = subprocess.run(
        [sys.executable, "-m", "fitq", "verify", str(REPO_ROOT / "vectors_v2" / "single"), "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_single.returncode == 0, f"stdout={r_single.stdout}\nstderr={r_single.stderr}"
    rec_s = json.loads(r_single.stdout)
    assert rec_s["ok"] is True
    assert rec_s["sample_decode_checked"] >= 15

    # 2. CLI fitq verify vectors_v2/e2e_256x512 PASSES
    r_e2e = subprocess.run(
        [sys.executable, "-m", "fitq", "verify", str(REPO_ROOT / "vectors_v2" / "e2e_256x512"), "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_e2e.returncode == 0, f"stdout={r_e2e.stdout}\nstderr={r_e2e.stderr}"
    rec_e = json.loads(r_e2e.stdout)
    assert rec_e["ok"] is True
    assert rec_e["sample_decode_checked"] == 15

    # 3. Real model folder missing config.json / tokenizer FAILS by default, PASSES with --weights-only
    real_dir = tmp_path / "real_missing_cfg"
    shutil.copytree(REPO_ROOT / "vectors_v2" / "single", real_dir)
    man_p = real_dir / "fitq_manifest.json"
    hdr = json.loads(man_p.read_text(encoding="utf-8"))
    hdr["meta"]["model"]["model_type"] = "llama"
    meta_clean = {k: v for k, v in hdr["meta"].items() if k not in ("signature", "weights_sha256")}
    man_p.write_bytes(hx.header10_text(meta_clean, hdr["tensors"], version=hx.FORMAT_VERSION_20))

    r_fail = subprocess.run(
        [sys.executable, "-m", "fitq", "verify", str(real_dir)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_fail.returncode != 0
    assert "missing config.json" in r_fail.stderr

    r_wo = subprocess.run(
        [sys.executable, "-m", "fitq", "verify", "--weights-only", str(real_dir), "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_wo.returncode == 0, f"stdout={r_wo.stdout}\nstderr={r_wo.stderr}"
    assert json.loads(r_wo.stdout)["ok"] is True


def test_fitq_verify_sample_decode_catches_planted_overflow_payload_red(tmp_path: Path):
    """Planted-fault RED: even with recomputed SHA-256 and individually finite s_row & unit,
    sample decode via reader2 catches an s_row * unit * (q - centre) FP32 overflow payload RED."""
    dst = tmp_path / "corrupt_sample_decode"
    shutil.copytree(REPO_ROOT / "vectors_v2" / "single", dst)

    man_p = dst / "fitq_manifest.json"
    hdr = json.loads(man_p.read_text(encoding="utf-8"))
    tname = "model.language_model.layers.0.proj_fq6.weight"
    shard_p = dst / hdr["meta"]["shards"][0]["file"]
    with open(shard_p, "rb") as sf:
        doff, st_hdr, _ = hx.read_safetensors_header(sf, shard_p.stat().st_size, str(shard_p))

    raw = bytearray(shard_p.read_bytes())
    # Plant a large FINITE normal s_row (~1e38) so individual scale check passes, yet s_row * unit * (q - centre) overflows to Inf!
    s0, s1 = st_hdr[hdr["tensors"][tname]["parts"]["s_row"]]["data_offsets"]
    huge_finite = struct.pack("<f", 1.5e38)
    raw[doff + s0 : doff + s0 + 4] = huge_finite
    shard_p.write_bytes(bytes(raw))

    # Recompute shard sha256, tensor_sha256, weights_sha256, and signature so ONLY sample decode catches it!
    hdr["meta"]["shards"][0]["sha256"] = hashlib.sha256(bytes(raw)).hexdigest()
    th = hashlib.sha256()
    for pn in sorted(hdr["tensors"][tname]["parts"]):
        st_nm = hdr["tensors"][tname]["parts"][pn]
        p0, p1 = st_hdr[st_nm]["data_offsets"]
        th.update(raw[doff + p0 : doff + p1])
    hdr["meta"]["tensor_sha256"][tname] = th.hexdigest()
    meta_clean = {k: v for k, v in hdr["meta"].items() if k not in ("signature", "weights_sha256")}
    man_p.write_bytes(hx.header10_text(meta_clean, hdr["tensors"], version=hx.FORMAT_VERSION_20))

    with pytest.raises(VerifyError, match="sample decode failed"):
        verify_target(dst, check_payloads=True, require_folder_files=False)
