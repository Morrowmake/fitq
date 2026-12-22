# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for the universal per-tensor reconstruction-error guard (recon_guard)."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from fitq.convert.cli_args import vision_records
from fitq.convert.drafter import rounded as drafter_rounded
from fitq.convert.protect import (
    RECON_GUARD_MIN_WMSE,
    check_recon_guard,
    recon_guard_limit,
)
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import DEFAULT_ROT_IN_MAX_20, Rotations
from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor


def _near_identity_joining_weight(d: int = 2048, seed: int = 0) -> torch.Tensor:
    """Synthetic replica of a draft joining layer (`[0.85 * I | small]`, shape [d, 2*d]).
    With d=2048 (32 blocks of 128 per row), block-128 Hadamard traps the 0.85 diagonal in 1 of 32
    blocks while per-row scaling must cover the entire row, reproducing the >5% 6-bit blowup."""
    g = torch.Generator().manual_seed(seed)
    left = 0.85 * torch.eye(d, dtype=torch.float32) + 0.005 * torch.randn(d, d, generator=g)
    right = 0.005 * torch.randn(d, d, generator=g)
    return torch.cat([left, right], dim=1)


def _normal_gaussian_weight(m: int = 128, n: int = 256, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return 0.02 * torch.randn(m, n, generator=g)


class _StubSettings:
    onesided: frozenset[str] = frozenset()

    def linear_role(self, name: str, layer: int | None = None) -> str:
        return "mtp_fc" if "mtp" in name else "attn"

    def checkpoint_local(self, name: str) -> str:
        return name


def _dev() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_recon_guard_limits_table():
    assert recon_guard_limit("exact") == float("inf")
    assert recon_guard_limit(None) == float("inf")
    assert math.isclose(recon_guard_limit("plain8"), RECON_GUARD_MIN_WMSE["plain8"])
    assert math.isclose(recon_guard_limit("int8"), RECON_GUARD_MIN_WMSE["plain8"])
    assert math.isclose(recon_guard_limit("fq6"), 0.010)
    assert math.isclose(recon_guard_limit("fq6:1x"), 0.010)
    # Normal 6-bit error (0.05%) passes cleanly; 5.6% near-identity error triggers.
    assert check_recon_guard("fq6", 0.0005)[0] is False
    assert check_recon_guard("fq6", 0.056)[0] is True
    assert check_recon_guard("fq6", float("nan"))[0] is True
    # Ultra-low-bit fq0p5 (nominal Gaussian distortion ~0.552) must NOT false-trigger.
    assert recon_guard_limit("fq0p5") >= 0.80
    assert check_recon_guard("fq0p5", 0.56)[0] is False
    assert check_recon_guard("fq0p5", 1.05)[0] is True


from tests._enc_guard import needs_trellis_encoder


@needs_trellis_encoder
def test_drafter_recon_guard_promotes_near_identity_and_keeps_normal():
    rots = Rotations(0, _dev(), DEFAULT_ROT_IN_MAX_20, None)
    choice = CodeChoice("fq6", None, None, "auto", snapshot="2.0-dev", starts=1)

    w_id = _near_identity_joining_weight(2048, seed=7)
    rec_id, sv_id = drafter_rounded(
        "mtp.mtp_linear.weight", w_id, "fq6", rots, layer=0, choice=choice, fp32_scales=True,
        orig_tensor=w_id.to(torch.bfloat16),
    )
    assert isinstance(rec_id, ExactTensor), f"Expected ExactTensor for near-identity weight, got {type(rec_id)}"
    assert sv_id is None
    assert rec_id.tensor.dtype == torch.bfloat16

    w_norm = _normal_gaussian_weight(128, 256, seed=8)
    rec_norm, sv_norm = drafter_rounded(
        "mtp.layers.0.self_attn.q_proj.weight", w_norm, "fq6", rots, layer=0, choice=choice, fp32_scales=True,
    )
    assert isinstance(rec_norm, PackedTensor), f"Normal Gaussian weight should stay PackedTensor, got {type(rec_norm)}"
    assert sv_norm is not None


@needs_trellis_encoder
def test_vision_recon_guard_promotes_near_identity_and_keeps_normal():
    rots = Rotations(0, _dev(), DEFAULT_ROT_IN_MAX_20, None)
    w_id = _near_identity_joining_weight(2048, seed=9).to(torch.bfloat16)
    recs_id = vision_records("visual.merger.proj.weight", w_id, "fq6", rots=rots, starts=1)
    assert len(recs_id) == 1 and isinstance(recs_id[0], ExactTensor)

    w_norm = _normal_gaussian_weight(128, 256, seed=10).to(torch.bfloat16)
    recs_norm = vision_records("visual.blocks.0.attn.qkv.weight", w_norm, "fq6", rots=rots, starts=1)
    assert isinstance(recs_norm[-1], PackedTensor)

    # Also verify unrotated plain8 path on vision
    recs_p8 = vision_records("visual.blocks.0.mlp.fc1.weight", w_norm, "plain8", rots=rots, starts=1)
    assert len(recs_p8) == 1 and isinstance(recs_p8[0], Plain8Tensor)


def test_vision_guard_cpu_reconstructs_before_promoting(monkeypatch):
    """Exercise the CPU decoder even on GPU hosts, with intentionally bad encoded tiles."""
    from fitq.convert import drafter

    def damaged_tiles(pm, tiles):
        assert tiles.device.type == "cpu"
        return torch.zeros(tiles.shape[:2], dtype=torch.int64)

    monkeypatch.setattr(drafter, "_encode_split_cpu", damaged_tiles)
    w = _normal_gaussian_weight(32, 48, seed=31).to(torch.bfloat16)
    rots = Rotations(0, "cpu", DEFAULT_ROT_IN_MAX_20, None)
    recs = vision_records("visual.merger.proj.weight", w, "fq6", rots=rots, starts=1)
    assert len(recs) == 1 and isinstance(recs[0], ExactTensor)
    assert recs[0].role == "vision" and torch.equal(recs[0].tensor, w)


@needs_trellis_encoder
def test_round_dense_recon_guard_auto_and_off():
    from fitq.convert.layer import LayerCtx, round_dense
    from fitq.convert.protect import Protect

    dev = _dev()

    class _MiniLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mtp_linear = nn.Linear(4096, 2048, bias=False)
            self.q_proj = nn.Linear(256, 128, bias=False)
            with torch.no_grad():
                self.mtp_linear.weight.copy_(_near_identity_joining_weight(2048, seed=11))
                self.q_proj.weight.copy_(_normal_gaussian_weight(128, 256, seed=12))

    layer = _MiniLayer()
    hres = {
        "H": {
            "mtp_linear": torch.eye(4096, dtype=torch.float64),
            "q_proj": torch.eye(256, dtype=torch.float64),
        },
        "leader": {"mtp_linear": "mtp_linear", "q_proj": "q_proj"},
        "n": {"mtp_linear": 4096, "q_proj": 4096},
        "n_tok": 4096,
    }
    choice = CodeChoice("fq6", None, None, "auto", snapshot="2.0-dev", starts=1)
    floor = CodeChoice("fq4", None, None, "auto", snapshot="2.0-dev", starts=1)

    for mode in ("auto", "off"):
        prot = Protect(
            mode=mode, tensor_frac=1e-9, role_frac=1e-9, small="exact",
            floor_bits=4, share_min=0.99, bulk_factor=10.0, floor_choice=floor,
            file_bytes=1e12, role_bytes={}, bulk_share=1.0,
        )
        ctx = LayerCtx(
            choice=choice,
            role_choice={"attn": choice, "mtp_fc": choice},
            width_choice={},
            rots=Rotations(0, dev, DEFAULT_ROT_IN_MAX_20, DEFAULT_ROT_IN_MAX_20),
            device=dev,
            damp=0.01,
            damp_out=1.0,
            lazy=128,
            twosided=False,
            dense_twosided=False,
            fp32_scales=True,
            protect=prot,
            keep_orig=True,
            settings=_StubSettings(),
        )
        logs: list[str] = []
        recs, stats, orig = round_dense(layer, 0, "mtp.layers.0.", "MTP0", hres, None, ctx, logs.append)
        rec_names = {r.name for r in recs if isinstance(r, (PackedTensor, Plain8Tensor))}
        if mode == "auto":
            assert "mtp.layers.0.mtp_linear.weight" not in rec_names
            assert "mtp.layers.0.q_proj.weight" in rec_names
            st_id = stats["mtp.layers.0.mtp_linear"]
            assert st_id["protected"] == "exact"
            assert st_id["protect_why"] == "recon_guard"
            assert st_id["wmse"] > 0.01
            assert torch.allclose(orig["mtp_linear"], layer.mtp_linear.weight.detach().float())
            assert any("recon_guard:" in m and "storing exact" in m for m in logs)
        else:
            assert "mtp.layers.0.mtp_linear.weight" in rec_names
            assert any("recon_guard would protect" in m for m in logs)
