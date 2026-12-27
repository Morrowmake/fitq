# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import pytest
import torch

from fitq.format.header import dequant_u8


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("centre", [0, 128, 255])
def test_byte_dequant_matches_integer_subtraction(dtype, centre):
    by = torch.arange(256, dtype=torch.uint8).repeat((8, 1)).T
    scales = torch.linspace(0.125, 2, 256, dtype=dtype)
    scales[0] = -0.0
    scales[1] = -0.5
    before = by.clone()
    exp = scales.float()[:, None] * (by.long() - centre).float()
    got = dequant_u8(by, scales, centre)
    assert got.dtype == exp.dtype and got.shape == exp.shape
    assert torch.equal(got.view(torch.int32), exp.view(torch.int32))
    assert torch.equal(by, before)
    assert dequant_u8(by[:0], scales[:0], centre).shape == (0, 8)


@pytest.mark.parametrize("centre", [128.5, (1 << 25) + 1])
def test_non_byte_centre_preserves_existing_conversion(centre):
    q = torch.arange(256, dtype=torch.uint8).reshape(4, 64)
    scales = torch.ones(4)
    assert torch.equal(dequant_u8(q, scales, centre),
                       scales[:, None] * (q.long() - centre).float())


def test_byte_dequant_scale_gradient():
    q = torch.tensor([[0, 3], [130, 255]], dtype=torch.uint8)
    scales = torch.tensor([1.0, 2.0], requires_grad=True)
    dequant_u8(q, scales).sum().backward()
    assert torch.equal(scales.grad, (q.long() - 128).sum(dim=1).float())
