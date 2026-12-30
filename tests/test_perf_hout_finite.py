# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from fitq.convert.rounding import HessianError
from fitq.convert.twosided import prepare_hout


@pytest.mark.parametrize("n,dtype,transpose", [
    (1024, torch.float32, False),
    (1025, torch.float64, False),
    (17, torch.float64, True),
])
def test_hout_finite_parity(n, dtype, transpose):
    h = torch.randn(n, n, dtype=dtype, generator=torch.Generator().manual_seed(74))
    h.diagonal().fill_(2)
    h[0, 0] = -0.0
    if transpose:
        h = h.T
    before = h.clone()
    ref = (h.double() + h.double().T) * 0.5
    ref[0, :] = 0
    ref[:, 0] = 0
    ref /= 2
    ref[0, 0] = 1
    ref.diagonal().add_(0.125)
    out = prepare_hout(h, 0.125)
    assert out.numel() > 0 and out.dtype == torch.float64 and out.device == h.device
    assert out.stride() == ref.stride()
    assert torch.equal(out.view(torch.int64), ref.view(torch.int64))
    out.zero_()
    assert torch.equal(h, before)


@pytest.mark.parametrize("fault", [torch.nan, torch.inf, -torch.inf])
def test_hout_rejects_fault_in_last_row_before_dead_mask(fault):
    h = torch.eye(1025, dtype=torch.float64)
    h[0, 0] = 0
    assert prepare_hout(h, 0.0)[-1, 0] == 0
    h[-1, 0] = fault
    with pytest.raises(HessianError, match="output Hessian contains NaN or Inf"):
        prepare_hout(h, 0.0)


def test_hout_rejects_overflow_after_symmetrization():
    h = torch.eye(1024, dtype=torch.float64)
    h[0, 1] = h[1, 0] = torch.finfo(h.dtype).max
    with pytest.raises(HessianError, match="prepared output Hessian is non-finite"):
        prepare_hout(h, 0.01)
