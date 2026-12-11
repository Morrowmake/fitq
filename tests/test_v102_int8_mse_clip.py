# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for MSE-optimal int8_rows scale clipping (FITQ 1.0 format compatible)."""
from __future__ import annotations

import torch

from fitq.format.tables import SCALE_FLOOR, encode_table_streamed, int8_rows, rows_values


def test_int8_rows_mse_clip_strictly_reduces_mse_on_heavy_tailed_rows():
    torch.manual_seed(42)
    R, d = 128, 256
    # Heavy-tailed rows (Laplace / Student-t-like with single-entry spikes)
    E = torch.randn(R, d) * 0.05
    E[:, 0] = torch.sign(torch.randn(R)) * 0.22
    E[0].zero_()  # all-zero row -> SCALE_FLOOR

    rec_base, recon_base = int8_rows("embed", E, mse_clip=False)
    rec_clip, recon_clip = int8_rows("embed", E, mse_clip=True)

    assert rec_clip.kind == "int8row"
    assert rec_clip.data.dtype == torch.uint8
    assert rec_clip.scale.dtype == torch.float16
    assert torch.allclose(rows_values(rec_clip), recon_clip, atol=0.0, rtol=0.0)
    assert float(rec_clip.scale[0].item()) == SCALE_FLOOR
    assert torch.equal(recon_clip[0], torch.zeros(d))

    mse_base = (E.double() - recon_base.double()).pow(2).sum(dim=1)
    mse_clip = (E.double() - recon_clip.double()).pow(2).sum(dim=1)
    assert bool((mse_clip <= mse_base + 1e-12).all()), "MSE clipping must never worsen any row"
    assert int((mse_clip < mse_base).sum().item()) > R // 2
    assert float(mse_clip.mean()) < float(mse_base.mean()) * 0.985


def test_int8_rows_mse_clip_streamed_bit_exact_and_env_opt_out(monkeypatch):
    torch.manual_seed(7)
    E = torch.randn(300, 64) * 0.1
    E[:, 3] *= 5.0

    rec_full, _ = int8_rows("tbl", E, role="table", mse_clip=True)
    rec_stream = encode_table_streamed(
        "tbl", E.shape, lambda r0, r1: E[r0:r1], "int8row", role="table", device="cpu", chunk_rows=64
    )
    assert torch.equal(rec_full.scale, rec_stream.scale)
    assert torch.equal(rec_full.data, rec_stream.data)

    monkeypatch.setenv("FITQ_INT8_MSE_CLIP", "0")
    rec_env_off, _ = int8_rows("tbl", E)
    rec_explicit_off, _ = int8_rows("tbl", E, mse_clip=False)
    assert torch.equal(rec_env_off.scale, rec_explicit_off.scale)
    assert torch.equal(rec_env_off.data, rec_explicit_off.data)
