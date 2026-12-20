# SPDX-License-Identifier: Apache-2.0
"""FITQ 2.0 NVIDIA CUDA sm_80+ fast-path dispatch and bitwise parity with reference encoders."""
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from fitq.convert.runtime import build
from fitq.format.codes import CODES_20, CodeChoice


@pytest.mark.parametrize("arch", [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1)])
def test_cuda_fast_ops_dispatch_sm80_plus(monkeypatch, arch):
    device = torch.device("cuda:1")
    monkeypatch.setattr(build, "is_hip", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: arch if dev == device else (8, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(build, "load", lambda name: name)
    expected = "fitq2_fast_cuda" if arch[0] >= 8 else None
    assert build.cuda_fast_ops(device) == expected
    assert build.cuda_fast_ops(torch.device("cpu")) is None
    monkeypatch.setattr(build, "is_hip", lambda: True)
    assert build.cuda_fast_ops(device) is None


requires_nvidia_sm80 = pytest.mark.skipif(
    not torch.cuda.is_available() or build.is_hip() or not build.is_supported_arch(torch.cuda.get_device_capability()),
    reason="NVIDIA CUDA sm_80+ required",
)


@requires_nvidia_sm80
@pytest.mark.parametrize("name", CODES_20)
def test_decode_matches_qbytes(monkeypatch, name):
    code = CodeChoice(name, effort="keep256", snapshot="2.0-dev").pm
    if code.V != 4:
        pytest.skip("V=4 only")
    torch.manual_seed(42)
    states = code.encode(torch.randn(6, 64, 4, device="cuda"), tailbite=True)
    ext = build.load("fitq2_fast_cuda")
    decode = Mock(wraps=ext.decode_v4)
    monkeypatch.setattr(ext, "decode_v4", decode)
    for phase in range(4):
        view = states[::2]
        ref = (code.qbytes(view, phase).float() - code.centre) * code.unit
        assert torch.equal(code.decode(view, phase).view(torch.int32), ref.view(torch.int32))
        assert decode.call_count == phase + 1


@requires_nvidia_sm80
@pytest.mark.parametrize(("lazy", "n"), [(1, 17), (33, 99), (128, 256)])
def test_plain8_matches_triton(monkeypatch, lazy, n):
    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.convert.rounding_fast import can_use_plain_triton, ldlq_plain_triton

    torch.manual_seed(42)
    W = torch.randn(17, n, device="cuda")
    X = torch.randn(320, W.size(1), device=W.device)
    H = X.T @ X
    q = Plain8Quantizer(fp32_scales=True)
    if not can_use_plain_triton(W, q, lazy):
        pytest.skip("Triton unavailable")
    ext = build.load("fitq2_fast_cuda")
    block = Mock(wraps=ext.plain8_block)
    refit = Mock(wraps=ext.plain8_refit)
    monkeypatch.setattr(ext, "plain8_block", block)
    monkeypatch.setattr(ext, "plain8_refit", refit)
    actual = ldlq_plain_triton(W, H, q, 0.01, lazy, "plain8")
    assert block.call_count == (n + lazy - 1) // lazy
    refit.assert_called_once()
    monkeypatch.setattr(build, "cuda_fast_ops", lambda device: None)
    baseline = Plain8Quantizer(fp32_scales=True)
    expected = ldlq_plain_triton(W, H, baseline, 0.01, lazy, "plain8")
    assert torch.equal(q._u8, baseline._u8)
    assert torch.equal(q.s.view(torch.int32), baseline.s.view(torch.int32))
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_plain8_uncertain_reduction_replays_full_reference(monkeypatch):
    from fitq.convert.quantizers import Plain8Quantizer

    torch.manual_seed(42)
    W = torch.randn(1031, 17)
    X = torch.randn(48, W.size(1))
    H = X.T @ X
    q = Plain8Quantizer(fp32_scales=True)
    q.fit(W, H)
    q.fit_group(W, 0)
    Q = q.quantize(W, 0)
    old = q.s.clone()
    expected = q.refit_row_scales(W, H, Q)
    expected_scales = q.s
    q.s = old
    calls = []

    class Uncertain:
        @staticmethod
        def plain8_refit(qH, Wf, codes, scales):
            calls.append(qH.shape)
            return torch.full_like(scales, float("nan")), torch.tensor([1])

    monkeypatch.setattr(build, "cuda_fast_ops", lambda device: Uncertain)
    actual = q.refit_row_scales(W, H, Q)
    assert calls == [W.shape]
    assert torch.equal(q.s.view(torch.int32), expected_scales.view(torch.int32))
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_nvidia_sm80)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_plain8_autocast_refit_uses_reference(monkeypatch, device, dtype):
    from fitq.convert.dense_row_shard import mm_row_invariant
    from fitq.convert.quantizers import Plain8Quantizer

    torch.manual_seed(42)
    W = torch.randn(17, 32, device=device)
    X = torch.randn(64, W.size(1), device=device)
    H = X.T @ X
    q = Plain8Quantizer(fp32_scales=True)
    q.fit(W, H)
    q.fit_group(W, 0)
    Q = q.quantize(W, 0)
    old = q.s.clone()
    with torch.autocast(device, dtype=dtype):
        qH = mm_row_invariant(q._u8.float() - q.z, (H + H.T).mul_(0.5))
        assert qH.dtype == dtype and qH.is_contiguous()
        monkeypatch.setattr(build, "cuda_fast_ops", lambda device: None)
        expected = q.refit_row_scales(W, H, Q)
        expected_scales = q.s
        q.s = old
        load = Mock(side_effect=AssertionError("autocast qH cannot enter the FP32 refit kernel"))
        monkeypatch.setattr(build, "cuda_fast_ops", load)
        actual = q.refit_row_scales(W, H, Q)
        load.assert_not_called()
    assert torch.equal(q.s.view(torch.int32), expected_scales.view(torch.int32))
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
