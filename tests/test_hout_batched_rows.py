"""Tests for opt-in batched H_out rows (FITQ_HOUT_BATCH_ROWS) and zero-gradient row skipping."""
from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from fitq.convert.hout_fast import (
    hout_batch_rows, pack_sym_triu_fast, run_batched_hout_bwd, run_batched_hout_fwd, unpack_sym_triu_fast,
)


@pytest.mark.parametrize(
    ("dtype", "bits_dtype"),
    [(torch.float32, torch.int32), (torch.float64, torch.int64),
     (torch.bfloat16, torch.int16), (torch.float16, torch.int16)],
)
def test_cpu_hout_triangle_copies_preserve_raw_bits(dtype, bits_dtype):
    n = 1025  # Includes a partial tile in the lower triangle.
    rng = torch.Generator().manual_seed(96)
    source = torch.randn(n, n, generator=rng).to(dtype).T
    source[0, 1] = -0.0
    source[1, 0] = 1.0
    source[3, 5] = float("nan")
    r, c = torch.triu_indices(n, n)
    expected_packed = source[r, c].view(bits_dtype)
    packed = pack_sym_triu_fast(source)
    assert torch.equal(packed.view(bits_dtype), expected_packed)
    expected = torch.empty((n, n), dtype=bits_dtype)
    expected[r, c] = expected_packed
    expected[c, r] = expected_packed
    assert torch.equal(unpack_sym_triu_fast(packed, n).view(bits_dtype), expected)


class _ToyLayer(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        g = torch.Generator().manual_seed(42)
        self.proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(d, d, generator=g) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.relu(x))


class _ToyArch:
    def run_layer(self, layer: nn.Module, l0: int, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return layer(x)


class _ToyCap:
    def __init__(self, mod: nn.Module):
        self.dense: dict[str, torch.Tensor] = {}
        self.row_i = None
        self._h = mod.proj.register_forward_hook(self._fwd)

    def set_row(self, i) -> None:
        self.row_i = i

    def _fwd(self, _m, _inp, out):
        if out.requires_grad:
            out.register_hook(self._bwd)

    def _bwd(self, g):
        g2 = g.reshape(-1, g.shape[-1]).double()
        acc = self.dense.get("proj")
        if acc is None:
            self.dense["proj"] = g2.T @ g2
        else:
            acc.add_(g2.T @ g2)

    def close(self) -> None:
        self._h.remove()


class _RowCollector:
    def __init__(self):
        self.rows: dict[int, torch.Tensor] = {}

    def put(self, i: int, t: torch.Tensor) -> None:
        self.rows[i] = t.detach().clone()


def test_hout_batch_rows_env_default_and_parse(monkeypatch) -> None:
    monkeypatch.delenv("FITQ_HOUT_BATCH_ROWS", raising=False)
    assert hout_batch_rows() == 1
    monkeypatch.setenv("FITQ_HOUT_BATCH_ROWS", "4")
    assert hout_batch_rows() == 4
    monkeypatch.setenv("FITQ_HOUT_BATCH_ROWS", "invalid")
    assert hout_batch_rows() == 1


def test_batched_fwd_and_bwd_with_zero_grad_rows_parity() -> None:
    layer = _ToyLayer(16)
    arch = _ToyArch()
    g = torch.Generator().manual_seed(7)
    N, S, D = 7, 8, 16
    xs = [torch.randn(1, S, D, generator=g) for _ in range(N)]
    gs = [torch.randn(1, S, D, generator=g) for _ in range(N)]
    # Rows 1, 4, 5 have 0 scored tokens (zero gradient)
    for z in (1, 4, 5):
        gs[z] = torch.zeros_like(gs[z])
    ids = torch.zeros(N, S, dtype=torch.long)

    # Forward parity: B=1 vs B=4
    out1, out4 = {}, {}
    run_batched_hout_fwd(xs, ids, 0, 1, lambda xb, ib: layer(xb), lambda i, y: out1.__setitem__(i, y), lambda: None)
    run_batched_hout_fwd(xs, ids, 0, 4, lambda xb, ib: layer(xb), lambda i, y: out4.__setitem__(i, y), lambda: None)
    for i in range(N):
        assert torch.allclose(out1[i], out4[i], atol=1e-6, rtol=1e-6)

    # Backward parity: B=1 vs B=4 (with mixed active + zero-grad rows)
    cap1 = _ToyCap(layer)
    c1 = _RowCollector()
    try:
        run_batched_hout_bwd(zip(xs, gs), ids, 0, 1, arch, layer, 0, {}, cap1, None, c1, False, lambda: None)
    finally:
        cap1.close()
    cap4 = _ToyCap(layer)
    c4 = _RowCollector()
    try:
        run_batched_hout_bwd(zip(xs, gs), ids, 0, 4, arch, layer, 0, {}, cap4, None, c4, False, lambda: None)
    finally:
        cap4.close()

    assert list(c1.rows.keys()) == list(range(N))
    assert list(c4.rows.keys()) == list(range(N))
    for i in range(N):
        assert torch.allclose(c1.rows[i], c4.rows[i], atol=1e-5, rtol=1e-5)
    assert torch.allclose(cap1.dense["proj"], cap4.dense["proj"], atol=1e-5, rtol=1e-5)

    # Planted-fault control: perturbing one active row gradient must break parity
    gs_bad = list(gs)
    gs_bad[0] = gs[0] * 2.0
    cap_bad = _ToyCap(layer)
    c_bad = _RowCollector()
    try:
        run_batched_hout_bwd(zip(xs, gs_bad), ids, 0, 4, arch, layer, 0, {}, cap_bad, None, c_bad, False, lambda: None)
    finally:
        cap_bad.close()
    assert not torch.allclose(cap1.dense["proj"], cap_bad.dense["proj"], atol=1e-4)
