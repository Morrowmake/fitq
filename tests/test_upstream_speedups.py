# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for audited Apache-2.0 upstream converter speedups (pmfast32, twosided, deepseek_v41)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch


def _naive_blk_bmm_wavefront(job, a0: int, a1: int, s: int) -> torch.Tensor:
    blk = job.blk_size
    b_r = job.b_r
    Gm_c = job.Gm.view(job.m, job.C, job.d)
    parts = []
    cur = a0
    while cur <= a1:
        bid = cur // b_r
        end = min(a1, (bid + 1) * b_r - 1)
        b0 = bid * blk
        k_loc = (end % b_r + 1) * job.tr
        c_hi_b = s - cur
        c_lo_b = s - end
        uo_rev = job.UoA_blk[cur : end + 1, :, :k_loc].flip(0)
        gm_asc = Gm_c[b0 : b0 + k_loc, c_lo_b : c_hi_b + 1, :].permute(1, 0, 2)
        parts.append(torch.bmm(uo_rev, gm_asc).flip(0))
        cur = end + 1
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def test_diag_block_inv_3d_exact():
    from fitq.convert.twosided import _diag_block_inv, _diag_block_inv_3d

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device="cpu").manual_seed(11)
    nb, blk, tr = 12, 128, 16
    A = torch.randn(nb, blk, blk, generator=g, dtype=torch.float32)
    U_blk = torch.triu(A)
    U_blk.diagonal(dim1=-2, dim2=-1).abs_().add_(1.5)
    U_blk = U_blk.to(dev)

    ref = torch.cat([_diag_block_inv(U_blk[b], tr) for b in range(nb)], dim=0)
    got = _diag_block_inv_3d(U_blk, tr)
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)
    # Planted-fault control
    bad = got.clone()
    bad[0, 0, 0] += 1.0
    assert not torch.allclose(bad, ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("m,n", [(384, 256), (512, 512), (256, 512)])
def test_blk_bmm_wavefront_vectorized_exact(m: int, n: int):
    from fitq.convert.twosided import _Job, prepare_hout_blocks

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blk, tr, d = 128, 16, 16
    nb = m // blk
    g = torch.Generator(device="cpu").manual_seed(100 + m + n)

    class _DummyQ:
        block_cols = 16
        def group_cols(self, cols: int) -> int:
            return cols
        def fit(self, W, H):
            pass

    W = torch.randn(m, n, generator=g, dtype=torch.float32).to(dev)
    X = torch.randn(n, n, generator=g, dtype=torch.float64)
    H = (X.T @ X / n + 0.1 * torch.eye(n, dtype=torch.float64)).to(dev)
    Xb = torch.randn(nb, blk, blk, generator=g, dtype=torch.float64)
    Hb = (Xb.transpose(-1, -2) @ Xb / blk + 0.1 * torch.eye(blk, dtype=torch.float64)).to(dev)
    Hop = prepare_hout_blocks(Hb, 0.01)

    job = _Job(W, H, Hop, _DummyQ(), damp=0.01, tr=tr, what="wf_test")
    job.Gm.copy_(torch.randn(m, n, generator=g, dtype=torch.float32).to(dev))

    n_checked = 0
    for s in range(job.steps):
        a0, a1 = max(0, s - (job.C - 1)), min(job.R - 1, s)
        ref = _naive_blk_bmm_wavefront(job, a0, a1, s)
        got = job._blk_bmm_wavefront(a0, a1, s)
        assert got.shape == ref.shape
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5), (s, (got - ref).abs().max().item())
        n_checked += 1
    assert n_checked == job.steps and n_checked > 0


def test_precomputed_in_exact_and_guards():
    from fitq.convert.rounding import hinv_chol, prepare_hessian
    from fitq.convert.twosided import Item, _Job, prepare_hout, round_items

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, n = 64, 64
    g = torch.Generator(device="cpu").manual_seed(23)
    W = torch.randn(m, n, generator=g, dtype=torch.float32).to(dev)
    X = torch.randn(n, n, generator=g, dtype=torch.float64)
    H = (X.T @ X / n + 0.1 * torch.eye(n, dtype=torch.float64)).to(dev)
    H[3, :] = 0.0
    H[:, 3] = 0.0  # dead channel
    Xo = torch.randn(m, m, generator=g, dtype=torch.float64)
    Hop = prepare_hout((Xo.T @ Xo / m + 0.1 * torch.eye(m, dtype=torch.float64)).to(dev), 0.01)

    class _IdentityTileQ:
        block_cols = 16
        def group_cols(self, cols: int) -> int:
            return cols
        def fit(self, W_, H_):
            pass
        def fit_group(self, Xg, col0):
            self.s = torch.ones((Xg.shape[0], 1), device=Xg.device, dtype=torch.float32)
        def quantize(self, Xb, col0):
            self.last_states = torch.zeros((Xb.shape[0] // 16, 4), dtype=torch.int64, device=Xb.device)
            return torch.round(Xb * 8.0) / 8.0

    # Precompute dead + Ui exactly as prepare_hessian + hinv_chol
    Hd, _ = prepare_hessian(H, W, 0.01)
    dead = torch.diagonal(0.5 * (H.double() + H.double().T)) <= 0
    Ui = hinv_chol(Hd, "pre_test").float()

    r_ref = round_items([Item("a", W, H, _IdentityTileQ(), Hop=Hop)], damp=0.01)["a"]
    r_pre = round_items([Item("a", W, H, _IdentityTileQ(), Hop=Hop, precomputed_in=(dead, Ui))], damp=0.01)["a"]
    assert torch.equal(r_ref.Q, r_pre.Q)
    assert torch.equal(r_ref.s, r_pre.s)

    # Shape mismatch must refuse
    with pytest.raises(ValueError, match="precomputed_in shapes"):
        _Job(W, H, Hop, _IdentityTileQ(), damp=0.01, tr=16, what="bad", precomputed_in=(dead[:-1], Ui))


def test_deepseek_v41_mxfp4_gpu_lut_and_engram_guards(tmp_path: Path):
    from fitq.convert.families import load_arch
    from fitq.format import blockfp
    from fitq.format.blockfp import BlockFPError
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdir = _make_synthetic_dsv41_dir(tmp_path / "dsv41_mx", quantized_src=True, seed=19)
    arch = load_arch(mdir, device=dev, dtype=torch.bfloat16)

    # 1. Packed MXFP4 read_layer + GPU-LUT dequant must be bit-identical to CPU blockfp.mxfp4_values
    raw = arch.read_layer(0)
    assert "_mxfp4_experts" in raw
    mx = raw["_mxfp4_experts"]
    layer = arch.build_layer(0, raw)
    # Caller-owned raw dict must NOT be mutated (reusable across repeated build_layer calls)
    assert "_mxfp4_experts" in raw
    layer2 = arch.build_layer(0, raw)
    assert torch.equal(layer.ffn.experts.gate_up_proj, layer2.ffn.experts.gate_up_proj)
    assert torch.equal(layer.ffn.experts.down_proj, layer2.ffn.experts.down_proj)

    E = len(mx["w2"])
    gu_ref = torch.stack(
        [
            torch.cat(
                [
                    torch.from_numpy(blockfp.mxfp4_values(*mx["w1"][e])),
                    torch.from_numpy(blockfp.mxfp4_values(*mx["w3"][e])),
                ],
                dim=0,
            )
            for e in range(E)
        ]
    ).to(device=dev, dtype=torch.bfloat16)
    dn_ref = torch.stack([torch.from_numpy(blockfp.mxfp4_values(*mx["w2"][e])) for e in range(E)]).to(
        device=dev, dtype=torch.bfloat16
    )
    assert torch.equal(layer.ffn.experts.gate_up_proj, gu_ref)
    assert torch.equal(layer.ffn.experts.down_proj, dn_ref)

    # 2. All 16 E2M1 nibbles (including -0.0) and refusal controls (0xFF scale, overflow, bad shape)
    all_nib = np.arange(256, dtype=np.uint8).reshape(16, 16)  # 16 rows x 32 cols
    sc_ok = np.full((16, 1), 127, dtype=np.uint8)
    got_all = arch._dequant_mxfp4_batch([all_nib], [sc_ok])[0]
    ref_all = torch.from_numpy(blockfp.mxfp4_values(all_nib, sc_ok)).to(device=dev, dtype=torch.bfloat16)
    assert torch.equal(got_all, ref_all)

    sc_nan = np.full((16, 1), 255, dtype=np.uint8)
    with pytest.raises(BlockFPError, match="0xFF"):
        arch._dequant_mxfp4_batch([all_nib], [sc_nan])

    # 6.0 * 2^(254-127) = 6 * 2^127 overflows fp32 -> must raise BlockFPError
    data_six = np.full((16, 16), 0x77, dtype=np.uint8)
    sc_ovf = np.full((16, 1), 254, dtype=np.uint8)
    with pytest.raises(BlockFPError, match="non-finite"):
        arch._dequant_mxfp4_batch([data_six], [sc_ovf])

    with pytest.raises(BlockFPError, match="incompatible"):
        arch._dequant_mxfp4_batch([all_nib], [np.full((16, 2), 127, dtype=np.uint8)])

    # 3. Engram ple_cache searchsorted parity + missing-id KeyError guard
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    lhi = arch.engram_layout.layer_ids.index(1)
    hids = arch.engram_hasher.hash_layer(ids, lhi)
    uncached = arch._gather_engram_rows(1, hids).to(arch.dtype)
    with arch.ple_cache([1], ids):
        cached = arch._gather_engram_rows(1, hids)
        assert torch.equal(cached, uncached)
        # Missing hash id must raise KeyError (no silent searchsorted mismatch)
        bad_hids = np.full_like(hids, 999999999)
        with pytest.raises(KeyError, match="missing from preloaded ple_cache"):
            arch._gather_engram_rows(1, bad_hids)
