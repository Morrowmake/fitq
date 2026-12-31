# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for the full-size 256x512 128x128-rotated + INT8 A8 end-to-end test vectors."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.convert.a8 import quantize_activation_a8
from fitq.format.codes import CODES_20
from fitq.format.hadamard import RHT
from fitq.format.header import header10_text
from fitq.format.reader import read as fitq_read

REPO_ROOT = Path(__file__).resolve().parent.parent
READER2_DIR = REPO_ROOT / "reader2"
if str(READER2_DIR) not in sys.path:
    sys.path.insert(0, str(READER2_DIR))

import fitq_golden as r2_golden  # noqa: E402


def test_e2e_256x512_vectors_reader2_and_torch_parity():
    """vectors_v2/e2e_256x512 covers all 15 FITQ 2.0 codes (256x512, rot=128) and matches PyTorch A8 + reader."""
    e2e_dir = REPO_ROOT / "vectors_v2" / "e2e_256x512"
    assert e2e_dir.is_dir()
    assert r2_golden.check_e2e_256x512(str(e2e_dir)) == 0

    # Lean disk footprint check (< 2 MiB total for all 15 codes + references)
    total_bytes = sum(p.stat().st_size for p in e2e_dir.rglob("*") if p.is_file())
    assert total_bytes < 2 * (1 << 20), f"e2e_256x512 too large: {total_bytes} bytes"

    exp = json.loads((e2e_dir / "e2e_expected.json").read_text(encoding="utf-8"))
    assert exp["shape"] == [256, 512]
    assert exp["rot_in"] == 128 and exp["rot_out"] == 128 and exp["a8_block_size"] == 128
    assert set(exp["codes"]) == set(CODES_20)

    # Cross-check with PyTorch fitq.format.reader + fitq.convert.a8.quantize_activation_a8
    with fitq_read(e2e_dir) as fq, np.load(e2e_dir / exp["reference_npz"]) as ref:
        X_t = torch.from_numpy(ref["X"])
        sig_in_neg = fq.signs(exp["sign_in"])
        U = RHT(512, 0, max_block=128, device="cpu")
        U.signs = torch.where(sig_in_neg, -1.0, 1.0).to(torch.float32)

        a_t, sc_t = quantize_activation_a8(X_t, U, tp_ranks=1, block_size=128)
        assert np.array_equal(a_t.to(torch.int8).numpy(), ref["X_q"]), "PyTorch A8 X_q != e2e_reference X_q"
        assert np.allclose(sc_t.squeeze(-1).numpy(), ref["X_scale"], rtol=1e-6, atol=1e-7)

        # Spot-check representative codes across all families (V16, V8, Q2, Q3, Q4 + signed-i8 xor)
        for code in ("fq0p5", "fq0p75", "fq1", "fq2", "fq3", "fq4", "fq5", "fq6"):
            tname = exp["codes"][code]["tensor"]
            w_orig = fq.weight(tname).numpy()
            y_fp32_t = (ref["X"].astype(np.float64) @ w_orig.astype(np.float64).T).astype(np.float32)
            ok, mg = r2_golden.rowwise_ok(y_fp32_t, ref[f"y_fp32__{code}"])
            assert ok, f"{code}: PyTorch vs e2e y_fp32 mismatch (margin {mg})"


def test_e2e_256x512_planted_fault_goes_red(tmp_path: Path):
    """Planted-fault RED control: flipping 1 integer in dot_u8 makes check_e2e_256x512 return non-zero."""
    src = REPO_ROOT / "vectors_v2" / "e2e_256x512"
    dst = tmp_path / "e2e_corrupt"
    shutil.copytree(src, dst)
    npz_p = dst / "e2e_reference.npz"
    with np.load(npz_p) as ref:
        arrs = {k: ref[k].copy() for k in ref.files}
    arrs["dot_u8__fq4"][0, 0, 0] += 1
    np.savez_compressed(npz_p, **arrs)
    assert r2_golden.check_e2e_256x512(str(dst)) != 0


@pytest.mark.parametrize("block, effective", [(64, 64), (None, 512), (1024, 512), ("omitted", 128)])
def test_e2e_checks_manifest_a8_profile(tmp_path: Path, capsys, block, effective):
    """Valid activation profiles share a weights digest but can require different golden outputs."""
    dst = shutil.copytree(REPO_ROOT / "vectors_v2" / "e2e_256x512", tmp_path / "e2e")
    path = dst / "fitq_manifest.json"
    doc = json.loads(path.read_bytes())
    meta = doc["meta"]
    del meta["signature"]
    digest = meta.pop("weights_sha256")
    if block == "omitted":
        del meta["a8_block_size"]
    else:
        meta["a8_block_size"] = block
    path.write_bytes(header10_text(meta, doc["tensors"]))
    with fitq_read(dst) as fq:
        assert fq.weights_sha256 == digest

    rc = r2_golden.check_e2e_256x512(str(dst))
    if effective == 128:
        assert rc == 0
    else:
        assert rc == 1
        assert f"a8_block_size mismatch: manifest resolves to {effective}" in capsys.readouterr().out


@pytest.mark.parametrize("invalid", ["128", 128.5, None])
def test_e2e_rejects_invalid_expected_a8_block_size(tmp_path: Path, capsys, invalid):
    dst = shutil.copytree(REPO_ROOT / "vectors_v2" / "e2e_256x512", tmp_path / "e2e")
    path = dst / "e2e_expected.json"
    exp = json.loads(path.read_bytes())
    exp["a8_block_size"] = invalid
    path.write_text(json.dumps(exp), encoding="utf-8")
    assert r2_golden.check_e2e_256x512(str(dst)) == 1
    assert "a8_block_size" in capsys.readouterr().out
