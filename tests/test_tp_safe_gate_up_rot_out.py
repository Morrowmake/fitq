# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for TP-safe fused routed-expert gate_up output rotations.

When an MoE expert intermediate width is divisible by 64*tp but not 128*tp
(e.g. DeepSeek-V4.1-Flash: moe_intermediate_size=2304, tp_div=4 -> 2304/4=576=9*64),
both halves of a fused gate_up tensor (.gate and .up) must share the same TP-safe
rot_out block size (64), and round_experts must refuse mismatched half block sizes
rather than stamping Vs[0].b into a single FITQ 2.0 tensor entry.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fitq.convert.capture import ExpertRecorder
from fitq.convert.families import grouped_experts_forward
from fitq.convert.layer import LayerCtx, round_experts
from fitq.convert.settings import for_config
from fitq.format.hadamard import (
    RHT,
    UNIVERSAL_TP_ROW_SHARDED_SUFFIXES,
    Rotations,
    is_tp_row_sharded,
    unrotate_weight,
)
from fitq.format.header import dequant_u8
from fitq.format.records import Plain8Tensor, SignVector
from tests.test_expert_offload import _SyntheticExperts, _make_routing


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(-1).float(), b.reshape(-1).float(), dim=0).item())


def _capture_calls(ex: _SyntheticExperts, *, D: int, E: int, T: int = 32, K: int = 2):
    ex.forward = grouped_experts_forward.__get__(ex)
    rec = ExpertRecorder(ex)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for _ in range(2):
            x = torch.randn(T, D, generator=g) * 0.4
            idx, w = _make_routing(
                T, E, K, device=torch.device("cpu"), dtype=torch.float32,
                seed=int(torch.randint(0, 9999, (1,), generator=g)),
            )
            ex(x, idx, w)
    rec.remove()
    return rec.calls


def test_round_experts_fused_gate_up_n2304_tp4_single_rot_out_roundtrip():
    """Fused gate_up at I=2304, tp_div=4 decodes cleanly on both halves under the single stored rot_out=64."""
    E, D, I = 2, 64, 2304
    dsv41_st = for_config({"model_type": "deepseek_v41", "text_config": {"model_type": "deepseek_v41_text"}})
    assert ".up" in UNIVERSAL_TP_ROW_SHARDED_SUFFIXES
    assert is_tp_row_sharded("L0.out.ffn.experts.0.up", tp_spec=dsv41_st.caps.tp_spec)

    ex = _SyntheticExperts(E, D, I, dtype=torch.float32, device=torch.device("cpu"), seed=3)
    calls = _capture_calls(ex, D=D, E=E)

    rots = Rotations(
        seed=0, device="cpu", max_block_in=64, max_block_out=128,
        tp_div=4, tp_spec=dsv41_st.caps.tp_spec, max_block_in_sharded=128,
    )
    ctx = LayerCtx(choice="plain8", rots=rots, device="cpu", expert_chunk=2, settings=dsv41_st)
    recs, _, _ = round_experts(
        ex, 0, "layers.0.", "L0", "", calls, None, ctx, lambda _m: None,
        tap_chunk=2,
    )

    signs = {r.key: r for r in recs if isinstance(r, SignVector)}
    gu_recs = [r for r in recs if isinstance(r, Plain8Tensor) and r.name.endswith(".gate_up")]
    assert len(gu_recs) == E

    for e, rec in enumerate(gu_recs):
        assert rec.shape == (2 * I, D)
        assert rec.rot_out == 64
        assert rec.out_neg is not None and tuple(rec.out_neg.shape) == (2 * I,)

        # Decode with a single rot_out across all 2*I rows, matching FITQ 2.0 HxFile.weight().
        s_in = signs[rec.sign_in]
        U = RHT.from_signs(s_in.neg, rec.rot_in)
        V = RHT.from_signs(rec.out_neg, rec.rot_out)
        W_hat = unrotate_weight(dequant_u8(rec.u8, rec.s_row), U, V)
        W_ref = ex.gate_up_proj[e]

        assert _cos_sim(W_hat[:I], W_ref[:I]) > 0.999
        assert _cos_sim(W_hat[I:], W_ref[I:]) > 0.999


def test_round_experts_refuses_mismatched_fused_rot_out_planted_fault():
    """Planted-fault control: mismatched .gate (64) vs .up (128) rot_out must fail loudly in round_experts."""
    E, D, I = 2, 64, 2304
    ex = _SyntheticExperts(E, D, I, dtype=torch.float32, device=torch.device("cpu"), seed=7)
    calls = _capture_calls(ex, D=D, E=E)

    dsv41_st = for_config({"model_type": "deepseek_v41", "text_config": {"model_type": "deepseek_v41_text"}})
    bad_rots = Rotations(
        seed=0, device="cpu", max_block_in=64, max_block_out=128,
        tp_div=4, tp_spec={"replicated": ["up"]}, max_block_in_sharded=128,
    )
    assert bad_rots.get("L0.out.ffn.experts.0.gate", I).b == 64
    assert bad_rots.get("L0.out.ffn.experts.0.up", I).b == 128

    ctx = LayerCtx(choice="plain8", rots=bad_rots, device="cpu", expert_chunk=2, settings=dsv41_st)
    with pytest.raises(ValueError, match="rot_out"):
        round_experts(
            ex, 0, "layers.0.", "L0", "", calls, None, ctx, lambda _m: None,
            tap_chunk=2,
        )
