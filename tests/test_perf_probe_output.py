# SPDX-License-Identifier: Apache-2.0
import struct

import pytest
import torch

from fitq.budget.probe_math import _rotated_standin_2d_multi
from fitq.format.hadamard import RHT


def _bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape,with_nan", [
    ((13, 19), True),
    ((384, 64), False),
    ((384, 64), True),
    ((256, 512), False),
    ((256, 512), True),
])
def test_probe_outputs(dtype, shape, with_nan):
    rotate = shape[0] % 16 == 0
    w = torch.randn(*shape[::-1], generator=torch.Generator().manual_seed(3)).to(dtype).T
    w[0].zero_()
    if with_nan:
        # Keep the first block finite and contaminate the second packed block.
        w[129 if rotate else -1, 1] = float("nan")
    before = _bytes(w)
    specs = [(3.0, 2.74), (15.0, None)]
    step = 256 if rotate else 5
    results = _rotated_standin_2d_multi(w, specs, seed=7, chunk_rows=step)
    assert len(results) == len(specs)
    if rotate:
        ui = RHT(w.size(1), 7, None, device=w.device)
        uo = RHT(w.size(0), 8, 128, device=w.device)
    for (limit, sigma), (q, error, norm) in zip(specs, results):
        expected = torch.empty_like(w)
        err = total = 0.0
        for start in range(0, len(w), step):
            dst, src = expected[start:start + step], w[start:start + step]
            x = src.float()
            if rotate:
                block = RHT.from_signs(uo.signs[start:start + len(x)] < 0, uo.b, device=w.device)
                y = block.fwd(ui.fwd(x).T).T.contiguous()
            else:
                y = x
            peak = y.abs().amax(-1, keepdim=True)
            if sigma is not None:
                std = y.std(-1, unbiased=False, keepdim=True)
                peak = torch.where(std > 1e-12, sigma * std, peak)
            scale = (peak / limit).half().float().clamp_min(1e-30)
            z = (y / scale).round().clamp(-limit, limit) * scale
            out = ui.inv(block.inv(z.T).T) if rotate else z
            err += (out - x).pow(2).sum(dtype=torch.float64).item()
            total += x.pow(2).sum(dtype=torch.float64).item()
            dst.copy_(out.to(dtype))
        assert q.stride() == expected.stride() and q.dtype == dtype and q.device == w.device
        assert _bytes(q) == _bytes(expected)
        assert struct.pack("dd", error, norm) == struct.pack("dd", err, total)
        faulty = q.contiguous().clone()
        faulty.view(torch.uint8)[0, 0] ^= 1
        assert _bytes(faulty) != _bytes(expected)
    assert _bytes(w) == before
    assert len({t.data_ptr() for t in (w, results[0][0], results[1][0])}) == 3
