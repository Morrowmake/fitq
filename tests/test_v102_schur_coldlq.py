# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for coupled (H_in, H_out) Schur row-scale refit and split fine-bit Coordinate Descent."""
from __future__ import annotations

import torch

from fitq.convert.enc.pmvit import M32, PMCode
from fitq.convert.refit import post_ldlq_refit_item, schur_refit_on_norm, wmse_fp64
from fitq.convert.twosided import Item, prepare_hout, round_items
from fitq.format.codes import CodeChoice


def _make_spd(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float32)
    sc = torch.linspace(4.0, 0.25, n)
    A = A * sc[None, :]
    H = (A.T @ A) / n
    return 0.5 * (H + H.T)


def _cpu_split_code(name: str = "t4") -> CodeChoice:
    cc = CodeChoice(name, effort="keep32", kernel="generic")
    from fitq.convert.drafter import _split_pass_cpu

    def _cpu_encode(self, X, tailbiting=True):
        n = int(X.shape[1])
        h = n // 2
        z = torch.zeros(X.shape[0], dtype=torch.long)
        st1 = _split_pass_cpu(self, torch.roll(X, h, dims=1), z, None, 16)
        o = ((st1[:, h] & M32) >> self.kS_c) & self.maskG
        return _split_pass_cpu(self, X, o, o, 16)

    cc.pm.encode = _cpu_encode.__get__(cc.pm, PMCode)
    return cc


def test_schur_and_fine_cd_reduce_onesided_and_twosided_wmse_and_preserve_tailbiting():
    torch.manual_seed(11)
    m, n = 32, 64
    W = torch.randn(m, n) * 0.1
    H = _make_spd(n, 1)
    Ho = _make_spd(m, 2)
    Hop = prepare_hout(Ho, 0.25)
    cc = _cpu_split_code("t4")

    # One-sided
    r_base = round_items(
        [Item("w1", W.clone(), H, cc.quantizer("w1"))], damp=0.01, schur_refit=False, fine_coldlq=False
    )["w1"]
    r_ref = round_items(
        [Item("w1", W.clone(), H, cc.quantizer("w1"))], damp=0.01, schur_refit=True, fine_coldlq=True
    )["w1"]
    assert wmse_fp64(W, r_ref.Q, H) < wmse_fp64(W, r_base.Q, H)
    # Coarse tail-biting states (bits 0..31) must remain 100% invariant
    assert torch.equal(r_ref.states & M32, r_base.states & M32)
    assert cc.pm.check_tailbiting(r_ref.states.reshape(-1, cc.nsteps)) is True

    # Two-sided with undamped Ho_live stripping via damp_out
    r2_base = round_items(
        [Item("w2", W.clone(), H, cc.quantizer("w2"), Hop=Hop.clone(), damp_out=0.25)],
        damp=0.01, schur_refit=False, fine_coldlq=False,
    )["w2"]
    r2_schur = round_items(
        [Item("w2", W.clone(), H, cc.quantizer("w2"), Hop=Hop.clone(), damp_out=0.25)],
        damp=0.01, schur_refit=True, fine_coldlq=False,
    )["w2"]
    r2_both = round_items(
        [Item("w2", W.clone(), H, cc.quantizer("w2"), Hop=Hop.clone(), damp_out=0.25)],
        damp=0.01, schur_refit=True, fine_coldlq=True,
    )["w2"]
    e_base = wmse_fp64(W, r2_base.Q, H, Ho)
    e_schur = wmse_fp64(W, r2_schur.Q, H, Ho)
    e_both = wmse_fp64(W, r2_both.Q, H, Ho)
    assert e_schur < e_base
    assert e_both <= e_schur
    assert torch.equal(r2_both.states & M32, r2_base.states & M32)
    assert cc.pm.check_tailbiting(r2_both.states.reshape(-1, cc.nsteps)) is True


def test_schur_refit_3d_block_diagonal_hop_reduces_wmse():
    torch.manual_seed(19)
    m, n = 64, 64
    W = torch.randn(m, n) * 0.1
    H = _make_spd(n, 3)
    Hb = torch.stack([_make_spd(32, 10 + i) for i in range(2)], dim=0)
    cc = _cpu_split_code("t3p5")
    r_base = round_items(
        [Item("wb", W.clone(), H, cc.quantizer("wb"), Hop=Hb.clone())],
        damp=0.01, schur_refit=False, fine_coldlq=False,
    )["wb"]
    r_ref = round_items(
        [Item("wb", W.clone(), H, cc.quantizer("wb"), Hop=Hb.clone())],
        damp=0.01, schur_refit=True, fine_coldlq=True,
    )["wb"]
    assert wmse_fp64(W, r_ref.Q, H, Hb) < wmse_fp64(W, r_base.Q, H, Hb)
    assert torch.equal(r_ref.states & M32, r_base.states & M32)
