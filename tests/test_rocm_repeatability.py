# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""ROCm trellis-encoder kernel repeatability.

Checks run-to-run determinism: each ported encoder kernel, run many times on one fixed input, must
return bit-identical states / qbytes / decoded every time. A mismatch would mean an atomics race,
an uninitialized read, or a non-deterministic reduction inside the HIP kernel.

Kernels covered (the three ported for ROCm):
  hx_pmvit     - low-bit codes t2/t2p5/t3, reference path (kernel="generic")
  hx_pmsplit   - split-trellis codes t3p5/t4/t5/t6, fast path (kernel="auto")
  hx_pmfast32  - low-bit codes t2/t2p5/t3, fast path (kernel="auto")

Run on an AMD GPU:
  pytest tests/test_rocm_repeatability.py -v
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
REPEATS = 20
ROCM_GPU = is_hip() and torch.cuda.is_available()

# (kernel label, code, kernel mode, expected pass_kernel dispatch)
_KERNEL_PLANS = [
    ("hx_pmvit", "t3", "generic", "pm_viterbi"),
    ("hx_pmsplit", "t4", "auto", "pmsplit"),
    ("hx_pmfast32", "t2", "auto", "pmfast32"),
]


@pytest.mark.skipif(not ROCM_GPU, reason="ROCm AMD GPU required")
@pytest.mark.parametrize("kern_label,code,kernel_mode,expect_kernel", _KERNEL_PLANS)
def test_encoder_kernel_is_bit_repeated(kern_label, code, kernel_mode, expect_kernel):
    data = np.load(FIXTURE_PATH, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    entry = next(e for e in meta if e["code"] == code)
    dev = torch.device("cuda", 0)
    X_gpu = torch.from_numpy(data["X"].copy()).to(dev)

    pm = CodeChoice(code, end=entry["end"], kernel=kernel_mode, snapshot="1.0").pm
    got_kernel = pm.pass_kernel(entry["keep"], device=dev)
    assert got_kernel == expect_kernel, f"{kern_label}: pass_kernel is {got_kernel}, expected {expect_kernel}"

    Xi = X_gpu[:entry["nrows"]].contiguous()
    st_gold = torch.from_numpy(data[f"{entry['key']}__states"].copy())
    qb_gold = torch.from_numpy(data[f"{entry['key']}__qbytes"].copy())

    ref_states = ref_qb = ref_dec = None
    for run in range(REPEATS):
        states, decoded = pm.encode_and_decode(Xi, keep=entry["keep"])
        qb = pm.qbytes(states).to(torch.uint8).cpu()
        states_c, decoded_c = states.cpu(), decoded.cpu()
        if ref_states is None:
            # the first run must also match the checked-in CUDA golden: correctness, not just self-consistency
            assert torch.equal(states_c, st_gold), f"{kern_label}: first-run states differ from the golden"
            assert torch.equal(qb, qb_gold), f"{kern_label}: first-run qbytes differ from the golden"
            ref_states, ref_qb, ref_dec = states_c.clone(), qb.clone(), decoded_c.clone()
            continue
        assert torch.equal(states_c, ref_states), f"{kern_label}: states differ on run {run}"
        assert torch.equal(qb, ref_qb), f"{kern_label}: qbytes differ on run {run}"
        assert torch.equal(decoded_c, ref_dec), f"{kern_label}: decoded differ on run {run}"