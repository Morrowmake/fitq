# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for 1D-FWHT dyadic MoE H_out, hybrid shared_down_hout preservation, damp_out=0.25, and qwen4 v_proj."""
from __future__ import annotations

import json
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from fitq.convert import cli_args, hout as fq_hout, layer as fq_layer
from fitq.convert.hout_plan import _needs_shared_down_hout
from fitq.convert.layer import LayerCtx, round_experts, rotate_blocks
from fitq.convert.twosided import prepare_hout, prepare_hout_blocks
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import Rotations, dyadic_hout_from_diag, fwht_1d, hadamard_matrix, rotate_hessian


def test_fwht_1d_and_dyadic_hout_exact_equivalence():
    torch.manual_seed(0)
    for b in (1, 2, 16, 64, 128):
        x = torch.randn(5, b, dtype=torch.float64)
        got = fwht_1d(x, normalize=True)
        want = x @ hadamard_matrix(b, "cpu", torch.float64)
        assert torch.allclose(got, want, atol=1e-12, rtol=1e-12), f"fwht_1d mismatch for b={b}"

    # Verify dyadic_hout_from_diag matches dense rotate_blocks(prepare_hout_blocks(diag(d))) to <1e-12
    M = 256
    d = torch.rand(M, dtype=torch.float64) * 5.0 + 0.1
    d[3] = 0.0  # dead channel
    for vb in (16, 64, 128):
        got = dyadic_hout_from_diag(d, 0.25, vb)
        Hb_diag = torch.diag_embed(d.view(M // vb, vb))
        Hp = prepare_hout_blocks(Hb_diag, 0.25)
        signs = (torch.randint(0, 2, (M,)) * 2 - 1).float()
        want = rotate_blocks(Hp, signs, v_block=vb)
        assert torch.allclose(got, want, atol=1e-12, rtol=1e-12), f"dyadic_hout_from_diag mismatch vb={vb}"


def test_expert_stats_diag_only_matches_full_blocks_diagonal():
    torch.manual_seed(5)
    E, I, D, T, K = 4, 128, 128, 24, 2
    ex = types.SimpleNamespace(
        gate_up_proj=torch.randn(E, 2 * I, D, dtype=torch.float32) * 0.1,
        down_proj=torch.randn(E, D, I, dtype=torch.float32) * 0.1,
    )
    x = torch.randn(T, D)
    dz = torch.randn(T, D)
    idx = torch.randint(0, E, (T, K))
    w = F.softmax(torch.randn(T, K), dim=-1)

    st_full = fq_hout._ExpertStats(ex, "cpu", diag_only=False)
    st_diag = fq_hout._ExpertStats(ex, "cpu", diag_only=True)
    st_full.add(ex, x, idx, w, dz)
    st_diag.add(ex, x, idx, w, dz)
    rf, rd = st_full.result(), st_diag.result()
    assert rd["format"] == "diag"
    for k in ("Rg", "Ru", "Rd"):
        diag_f = torch.diagonal(rf[k], dim1=-2, dim2=-1).reshape(E, -1)
        assert torch.allclose(rd[k], diag_f, atol=1e-4, rtol=1e-4), f"{k} diag mismatch"
    ad_f = torch.diagonal(rf["Ad"], dim1=-2, dim2=-1).reshape(-1)
    assert torch.allclose(rd["Ad"], ad_f, atol=1e-4, rtol=1e-4)


def test_round_experts_hybrid_diag_gate_up_preserves_full_shared_down_hout(monkeypatch):
    """In --experts diag mode: gate_up uses 3D dyadic H_out; down_proj prefers full [D, D] shared_down_hout
    when a shared expert exists and falls back to 3D dyadic Rd when shared_down_hout is None."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(17)
    E, I, D = 2, 32, 64
    ex = types.SimpleNamespace(
        gate_up_proj=torch.randn(E, 2 * I, D, device=dev) * 0.1,
        down_proj=torch.randn(E, D, I, device=dev) * 0.1,
        act_fn=F.silu,
    )
    rec_calls = [(torch.randn(32, D), torch.randint(0, E, (32, 2)), torch.full((32, 2), 0.5))]
    hx_diag = {
        "format": "diag",
        "Rg": torch.rand(E, I) + 0.1,
        "Ru": torch.rand(E, I) + 0.1,
        "Rd": torch.rand(E, D) + 0.1,
        "Ad": torch.rand(D) + 0.1,
        "gsum": torch.full((E,), 16.0, dtype=torch.float64),
        "n": torch.full((E,), 16, dtype=torch.long),
        "ntok": 32,
    }
    A = torch.randn(D, D)
    Ho_shared = 0.5 * ((A @ A.T) / D + ((A @ A.T) / D).T)
    c_t3 = CodeChoice("t3", effort="keep64", kernel="generic")
    st = types.SimpleNamespace(experts_module="mlp.experts", onesided=(), checkpoint_local=lambda n: n)

    seen_hybrid: dict[str, tuple[int, ...]] = {}
    orig_ri = fq_layer.round_items

    def spy_ri(items, *a, **kw):
        for it in items:
            seen_hybrid[it.name] = None if it.Hop is None else tuple(it.Hop.shape)
        return orig_ri(items, *a, **kw)

    monkeypatch.setattr(fq_layer, "round_items", spy_ri)
    ctx = LayerCtx(choice=c_t3, rots=Rotations(0, dev), device=dev, damp_out=0.25, twosided=True,
                   experts_twosided=True, expert_chunk=2, settings=st)
    round_experts(ex, 0, "L0.", "L0", "", rec_calls, hx_diag, ctx, lambda *_: None, tap_chunk=2,
                  shared_down_hout=Ho_shared)
    # gate_up: 3D dyadic [nb, blk, blk]; down: full 2D [D, D] shared_down_hout!
    assert len(seen_hybrid["L0.mlp.experts.0.gate_up"]) == 3
    assert seen_hybrid["L0.mlp.experts.0.down"] == (D, D)

    # Without shared_down_hout (shared-less MoE): both gate_up and down use 3D dyadic blocks!
    seen_hybrid.clear()
    ctx2 = LayerCtx(choice=c_t3, rots=Rotations(0, dev), device=dev, damp_out=0.25, twosided=True,
                    experts_twosided=True, expert_chunk=2, settings=st)
    round_experts(ex, 0, "L0.", "L0", "", rec_calls, hx_diag, ctx2, lambda *_: None, tap_chunk=2,
                  shared_down_hout=None)
    assert len(seen_hybrid["L0.mlp.experts.0.gate_up"]) == 3
    assert len(seen_hybrid["L0.mlp.experts.0.down"]) == 3


def test_defaults_qwen4_v_proj_and_shared_down_hout_plan():
    assert cli_args.DEFAULTS["damp_out"] == 0.25
    assert LayerCtx.damp_out == 0.25
    spec_path = Path(__file__).resolve().parents[1] / "fitq" / "format" / "models" / "qwen4_exp.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["rounding"]["onesided"] == []

    st_moe = types.SimpleNamespace(moe=True, layer_prefix=lambda l: f"L{l}.", experts_module="mlp.experts")
    assert _needs_shared_down_hout(st_moe, 0, None, "off") is True
    assert _needs_shared_down_hout(st_moe, 0, None, "diag") is True
    assert _needs_shared_down_hout(st_moe, 0, None, "diag_seq") is True
    assert _needs_shared_down_hout(st_moe, 0, None, "loop") is False
