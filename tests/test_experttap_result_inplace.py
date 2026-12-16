# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for in-place FP64 release in ``ExpertTap.result()`` (bit-exact parity + double-call RED guard)."""
from __future__ import annotations

import types

import pytest
import torch
import torch.nn.functional as F

from fitq.convert.capture import ExpertTap


def _make_stub_experts(E: int, D: int, I: int, device: str, seed: int = 7) -> types.SimpleNamespace:
    g = torch.Generator().manual_seed(seed)
    gu = (torch.randn((E, 2 * I, D), generator=g, dtype=torch.float32) * 0.1).to(device=device, dtype=torch.bfloat16)
    dn = (torch.randn((E, D, I), generator=g, dtype=torch.float32) * 0.1).to(device=device, dtype=torch.bfloat16)
    return types.SimpleNamespace(
        num_experts=E,
        gate_up_proj=gu,
        down_proj=dn,
        act_fn=F.silu,
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
@pytest.mark.parametrize("weighted", [False, True])
def test_experttap_result_inplace_div_bit_exact_and_frees_fp64_buffers(device: str, weighted: bool):
    """ExpertTap.result() is 0-bit identical to out-of-place (x / N).float(), frees FP64 buffers, and guards re-use."""
    E, D, I, T, K = 4, 32, 24, 16, 2
    ex = _make_stub_experts(E, D, I, device=device)
    tap = ExpertTap(ex, list(range(E)), device=device)

    g = torch.Generator().manual_seed(123 if not weighted else 456)
    x = torch.randn((T, D), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    top_idx = torch.randint(0, E, (T, K), generator=g, dtype=torch.int64).to(device)
    top_w = torch.softmax(torch.randn((T, K), generator=g, dtype=torch.float32), dim=-1).to(device)
    pw = (torch.rand((T,), generator=g, dtype=torch.float32) + 0.25).to(device) if weighted else None

    tap.feed(x, top_idx, top_w, pw=pw)

    # Snapshot FP64 accumulators BEFORE result() to compute reference out-of-place (x / N).float()
    N_ref = max(tap.N, 1) if tap.Wsum is None else tap.Wsum
    ref = {
        "Hall": (tap.Hall.clone() / N_ref).float(),
        "R": (tap.R.clone() / N_ref).float(),
        "Rd": (tap.Rd.clone() / N_ref).float(),
        "Ad": (tap.Ad.clone() / N_ref).float(),
        "gbar": (tap.gsum.clone() / N_ref).float(),
    }

    got = tap.result()

    # 1. Bit-exact parity with out-of-place (x / N).float()
    for key, expected in ref.items():
        assert got[key].dtype == torch.float32
        assert torch.equal(got[key], expected), f"ExpertTap.result() mismatch on {key} (device={device}, weighted={weighted})"

    # 2. All FP64 accumulator buffers MUST be released immediately
    assert tap.Hall is None
    assert tap.R is None
    assert tap.Rd is None
    assert tap.Ad is None
    assert tap.gsum is None

    # 3. Planted-fault RED control: calling result() a second time MUST raise loudly
    with pytest.raises(RuntimeError, match="already consumed"):
        tap.result()
