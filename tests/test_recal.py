# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU unit tests and planted-fault controls for ``fitq recal`` (post-quantization router & norm recalibration)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from fitq.cli import main as cli_main
from fitq.format.container import HxFile
from fitq.recal import (
    RecalError,
    _recal_router_module,
    patch_exact_tensors,
    run_recal,
)
from fitq.verify import VerifyError, verify_target as verify_fitq
from tests.test_eval import _write_fitq_from_sd, _write_tiny_qwen3_ckpt


def test_cli_recal_help_and_quantize_flag(capsys):
    assert cli_main(["recal", "--help"]) == 0
    out = capsys.readouterr().out
    assert "fitq recal" in out
    assert "--mode" in out

    assert cli_main(["quantize", "--help"]) == 0
    qout = capsys.readouterr().out
    assert "--recal" in qout


def test_router_kl_recalibration_improves_on_drifted_inputs():
    torch.manual_seed(7)
    D, E = 32, 8
    teacher_gate = nn.Linear(D, E, bias=False)
    x_clean = torch.randn(128, D)
    with torch.no_grad():
        teacher_logits = teacher_gate(x_clean)

    # Simulate systematic quantization drift in upstream hidden states
    drift_mat = torch.eye(D) + 0.15 * torch.randn(D, D)
    x_quant = x_clean @ drift_mat.T

    quant_gate = nn.Linear(D, E, bias=False)
    with torch.no_grad():
        quant_gate.weight.copy_(teacher_gate.weight)

    accepted, kl_before, kl_after = _recal_router_module(
        quant_gate, x_quant, teacher_logits, steps=120, lr=5e-2
    )
    assert accepted is True
    assert kl_before > 1e-3
    assert kl_after < kl_before * 0.25

    # Clean zero-drift input should be a safe no-op
    exact_gate = nn.Linear(D, E, bias=False)
    with torch.no_grad():
        exact_gate.weight.copy_(teacher_gate.weight)
    acc_noop, kl0, kl1 = _recal_router_module(exact_gate, x_clean, teacher_logits, steps=20, lr=1e-2)
    assert acc_noop is False
    assert kl0 == kl1


def test_recal_norms_end_to_end_zero_byte_growth_and_planted_faults(tmp_path: Path):
    orig_dir = tmp_path / "orig"
    quant_dir = tmp_path / "quant"
    recal_dir = tmp_path / "recal"
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir(parents=True)

    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=42)
    # Write a noisy quantized FITQ checkpoint so there is measurable hidden-state drift
    _write_fitq_from_sd(quant_dir, orig_dir, sd, quantize_linears=True, corrupt_noise=0.04)

    # Deterministic calibration tokens
    g = torch.Generator().manual_seed(99)
    toks = torch.randint(1, 250, (8, 32), generator=g, dtype=torch.long)
    torch.save(toks, calib_dir / "tokens.pt")

    res = run_recal(
        orig_dir,
        quant_dir,
        out_path=recal_dir,
        mode="norms",
        text_src=str(calib_dir),
        rows=8,
        steps=40,
        lr=2e-2,
        activation="a16",
        device="cpu",
        dtype="fp32",
        verify_out=True,
    )

    # 1. Exact +0 B container size & verify PASS
    assert res["patch"]["out_bytes"] == res["patch"]["src_bytes"]
    assert res["norm_layers_checked"] == 2
    assert res["norm_layers_updated"] >= 1
    assert res["patch"]["patched_tensors"] >= 1
    for st in res["norm_stats"]:
        if st["accepted"]:
            assert st["mse_after"] < st["mse_before"]

    v = verify_fitq(str(recal_dir), check_payloads=True)
    assert v["ok"] is True

    # 2. Quantized (plain8) payloads must be 100% byte-identical
    hx_src = HxFile(str(quant_dir / "model.fitq"), device="cpu")
    hx_dst = HxFile(str(recal_dir / "model.fitq"), device="cpu")
    try:
        for tname, rec in hx_src.tensors.items():
            if rec["kind"] != "exact":
                assert hx_src.meta["tensor_sha256"][tname] == hx_dst.meta["tensor_sha256"][tname]
    finally:
        hx_src.close()
        hx_dst.close()

    # 3. Planted fault A: refusing to patch a non-exact (quantized) tensor
    with pytest.raises(RecalError, match="kind='exact'"):
        patch_exact_tensors(
            quant_dir,
            tmp_path / "bad_kind",
            {"model.layers.0.self_attn.q_proj.weight": torch.zeros(64, 64)},
        )

    # 4. Planted fault B: refusing NaN values loudly
    bad_norm = torch.full((64,), float("nan"), dtype=torch.float32)
    with pytest.raises(RecalError, match="non-finite"):
        patch_exact_tensors(
            quant_dir,
            tmp_path / "bad_nan",
            {"model.layers.0.input_layernorm.weight": bad_norm},
        )

    # 5. Planted fault C: corrupting a patched payload byte causes fitq verify to FAIL
    corrupt_file = recal_dir / "model.fitq"
    raw = bytearray(corrupt_file.read_bytes())
    raw[-16] ^= 0xFF
    corrupt_file.write_bytes(bytes(raw))
    with pytest.raises(VerifyError):
        verify_fitq(str(recal_dir), check_payloads=True)
