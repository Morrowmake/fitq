# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import pytest
import torch

from fitq.convert.rounding import HessianError, prepare_hessian
from fitq.convert.runtime.compat import all_finite
from fitq.convert.twosided import precompute_twosided_in, prepare_hout


@pytest.mark.parametrize("layout", ["contiguous", "transpose", "strided"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hessian_preparation_can_borrow_the_input(layout, dtype):
    h = torch.tensor([[3.0, 0.25, 0.25], [0.75, 5.0, 0.0], [0.5, 0.0, -0.0]], dtype=dtype)
    if layout == "transpose":
        h = h.T.contiguous().T
    elif layout == "strided":
        buf = torch.zeros((6, 6), dtype=dtype)
        buf[::2, ::2].copy_(h)
        h = buf[::2, ::2]
    before = h.clone()
    w = torch.ones(3, 3)
    expected_in = torch.tensor([[3.5, 0.5, 0.0], [0.5, 5.5, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    expected_out = torch.tensor([[0.875, 0.125, 0.0], [0.125, 1.375, 0.0], [0.0, 0.0, 1.125]], dtype=torch.float64)
    h_in, w_in = prepare_hessian(h, w, 0.125)
    h_out = prepare_hout(h, 0.125)
    assert torch.equal(h_in, expected_in)
    assert torch.equal(h_out, expected_out)
    assert torch.equal(w_in[:, 2], torch.zeros(3)) and torch.equal(w, torch.ones(3, 3))
    factors = precompute_twosided_in(h, 0.125, d=1)
    assert torch.equal(factors[0], torch.tensor([False, False, True]))
    reference = precompute_twosided_in(before, 0.125, d=1)
    assert all(torch.equal(a, b) for a, b in zip(factors, reference, strict=True))
    h_in.zero_()
    h_out.zero_()
    integer = torch.int64 if dtype == torch.float64 else torch.int32
    assert torch.equal(h.contiguous().view(integer), before.contiguous().view(integer))


@pytest.mark.parametrize("value", [torch.nan, torch.inf])
def test_hessian_preparation_refuses_nonfinite_input(value):
    h = torch.eye(16, dtype=torch.float64)
    h[0, 3] = value
    for prepare in (
        lambda: prepare_hessian(h, torch.ones(16, 16), 0.01),
        lambda: prepare_hout(h, 0.01),
        lambda: precompute_twosided_in(h, 0.01),
    ):
        with pytest.raises(HessianError, match="contains NaN or Inf"):
            prepare()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_finite_scan_checks_the_final_partial_strip(dtype):
    n = 1025
    h = torch.eye(n, dtype=dtype)
    assert torch.equal(all_finite(h), torch.isfinite(h).all())
    for value in (float("nan"), float("inf"), float("-inf")):
        h[-1, -1] = value
        assert torch.equal(all_finite(h), torch.isfinite(h).all())
        with pytest.raises(HessianError, match="input Hessian contains NaN or Inf"):
            prepare_hessian(h, torch.ones(1, n), 0.01)
