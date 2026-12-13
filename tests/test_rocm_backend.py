# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""ROCm (AMD GPU) trellis encoder backend tests, modelled on tests/test_mps_backend.py.

Verifies that both the HIP reference paths (kernel="generic": pm_viterbi for t2/t2p5/t3, pmsplit REF for
t3p5/t4/t5/t6) and the fast HIP paths (kernel="auto": pmfast32 + pmsplit) reproduce every checked-in CUDA
golden 0-bit exact across all 7 FITQ 1.0 codes (constrained and widened ends, keeps 128..1024).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.convert.runtime.build import is_hip
from fitq.format.codes import CodeChoice

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "mps_cuda_goldens_v1.npz"
# every FITQ 1.0 code the reference paths cover (kernel="generic": pm_viterbi for t2/t2p5/t3, pmsplit ref for the rest)
ALL_CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")
ROCM_GPU = is_hip() and torch.cuda.is_available()


def _load_goldens():
    assert FIXTURE_PATH.is_file(), f"Missing checked-in CUDA golden fixture: {FIXTURE_PATH}"
    data = np.load(FIXTURE_PATH, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    return data["X"], meta, data


@pytest.mark.skipif(not ROCM_GPU, reason="ROCm AMD GPU required")
def test_rocm_reference_matches_checked_in_goldens_bit_exact():
    """The HIP reference paths (pm_viterbi + pmsplit ref, kernel="generic") reproduce every checked-in
    golden for all 7 FITQ 1.0 codes (constrained and widened ends, keeps 128..1024) 0-bit exact."""
    X_np, meta, data = _load_goldens()
    dev = torch.device("cuda", 0)
    X_gpu = torch.from_numpy(X_np.copy()).to(dev)

    compared = 0
    for entry in meta:
        assert entry["code"] in ALL_CODES, f"unknown golden code {entry['code']}"
        key = entry["key"]
        # kernel="generic" forces the reference paths (pm_viterbi; pmsplit's REF variant for split codes)
        pm = CodeChoice(entry["code"], end=entry["end"], kernel="generic", snapshot="1.0").pm
        Xi = X_gpu[:entry["nrows"]].contiguous()
        st, dec = pm.encode_and_decode(Xi, keep=entry["keep"])
        qb = pm.qbytes(st).to(torch.uint8).cpu()
        st_gold = torch.from_numpy(data[f"{key}__states"].copy())
        qb_gold = torch.from_numpy(data[f"{key}__qbytes"].copy())
        dec_gold = (qb_gold.float() - pm.centre) * pm.unit

        assert torch.equal(st.cpu(), st_gold), f"ROCm reference state mismatch vs golden on {key}"
        assert torch.equal(qb, qb_gold), f"ROCm reference qbytes mismatch vs golden on {key}"
        assert torch.equal(dec.cpu(), dec_gold), f"ROCm reference decoded mismatch vs golden on {key}"
        compared += entry["nrows"]
    assert compared > 0, "no golden cases compared"
    assert compared == sum(e["nrows"] for e in meta if e["code"] in ALL_CODES)


@pytest.mark.skipif(not ROCM_GPU, reason="ROCm AMD GPU required")
def test_rocm_fast_matches_checked_in_goldens_bit_exact():
    """The fast HIP paths (kernel="auto": pmfast32 for t2/t2p5/t3, pmsplit for the split codes)
    reproduce every checked-in golden 0-bit exact — the fast kernels equal the reference bit for bit."""
    X_np, meta, data = _load_goldens()
    dev = torch.device("cuda", 0)
    X_gpu = torch.from_numpy(X_np.copy()).to(dev)

    compared = 0
    for entry in meta:
        key = entry["key"]
        pm = CodeChoice(entry["code"], end=entry["end"], snapshot="1.0").pm
        Xi = X_gpu[:entry["nrows"]].contiguous()
        st, dec = pm.encode_and_decode(Xi, keep=entry["keep"])
        qb = pm.qbytes(st).to(torch.uint8).cpu()
        st_gold = torch.from_numpy(data[f"{key}__states"].copy())
        qb_gold = torch.from_numpy(data[f"{key}__qbytes"].copy())
        dec_gold = (qb_gold.float() - pm.centre) * pm.unit

        assert torch.equal(st.cpu(), st_gold), f"ROCm fast-path state mismatch vs golden on {key}"
        assert torch.equal(qb, qb_gold), f"ROCm fast-path qbytes mismatch vs golden on {key}"
        assert torch.equal(dec.cpu(), dec_gold), f"ROCm fast-path decoded mismatch vs golden on {key}"
        compared += entry["nrows"]
    assert compared > 0