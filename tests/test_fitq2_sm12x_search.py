# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""The sm_120 / sm_121 search kernels of the fused encoders (enc/fitq2_*_sm12x.cuh): build selection on the CPU, and on a
GPU the same states as the reference encoder in both launch sizes, at short and full rings, small and large beams and
1, 2 and 4 starts. The GPU part runs on every card; only sm_120 / sm_121 builds contain the headers."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from fitq.convert.runtime import build
from fitq.format.codes import CodeChoice

ENC = Path(build.__file__).resolve().parents[1] / "enc"
CODES = {"fitq2_v16_fused": ("fq0p5", "fq0p75"), "fitq2_v8_fused": ("fq1", "fq1p25", "fq1p5")}
SM12X_CODES = [c for k in sorted(build.SM12X_KERNELS) for c in CODES[k]]
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_only_sm12x_builds_select_the_headers(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    for name in build.KERNELS:
        for arch in ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1), (13, 0)):
            want = name in build.SM12X_KERNELS and arch in ((12, 0), (12, 1))
            assert ("-DFITQ2_SM12X" in build.flags(name, arch, [])[1]) == want, (name, arch)
    monkeypatch.setattr(build, "is_hip", lambda: True)
    monkeypatch.setattr(build, "rocm_arch", lambda: "gfx1201")
    assert all("-DFITQ2_SM12X" not in build.flags(n, (12, 0), [])[1] for n in build.KERNELS)


@pytest.mark.parametrize("name", sorted(build.SM12X_KERNELS))
def test_header_is_guarded_and_part_of_the_build_key(name, monkeypatch, tmp_path):
    header = name.replace("_fused", "_sm12x") + ".cuh"
    src = (ENC / f"{name}.cu").read_text(encoding="utf-8")
    assert re.findall(r"(.*)\n#include \"" + re.escape(header) + r"\"\n(.*)", src) == [("#ifdef FITQ2_SM12X", "#else")]
    before = build.kernel_sha(name)
    (tmp_path / "enc").mkdir()
    for rel in (build.KERNELS[name][0], *build.EXTRA_DEPS[name]):
        (tmp_path / rel).write_bytes((build.HERE / rel).read_bytes())
    monkeypatch.setattr(build, "HERE", tmp_path)
    assert build.kernel_sha(name) == before
    with open(tmp_path / "enc" / header, "ab") as f:
        f.write(b"\n")
    assert build.kernel_sha(name) != before


def _tiles(batch: int, steps: int, c: CodeChoice) -> torch.Tensor:
    g = torch.Generator().manual_seed(1200 + batch + steps)
    x = torch.randn(batch, steps, c.V, generator=g)
    levels = torch.randint(0, 31, x.shape, generator=g).float()
    hard = [torch.zeros_like(x[0]), torch.full_like(x[0], 0.5), torch.full_like(x[0], -50.0), torch.full_like(x[0], 50.0),
            x[4] * 6, x[5] * 1e-4, x[6] * 1e6, torch.full_like(x[0], 1e-42), (levels[8] - c.centre) * c.unit,
            (levels[9] + 0.5 - c.centre) * c.unit, x[10]]
    hard[10][0, 0] = 1e18   # over the fast path's limit: the fallback kernel
    for i, t in enumerate(hard):
        x[i] = t
        if batch > 40:
            x[batch - 1 - i] = t
    return x.cuda().contiguous()


@gpu
@pytest.mark.parametrize("name", SM12X_CODES)
def test_states_match_the_reference_encoder(name: str):
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    full = 256 // CodeChoice(name).V
    default = CodeChoice(name).keep
    compared = 0
    # (tiles, steps, beam, starts): the batch size against 2 and 4 blocks per SM picks the launch
    for batch, steps, keep, starts in ((16, full, default, 1), (16, full, 1, 1), (16, full, 33, 4), (16, full, 512, 2),
                                       (16, full, 513, 1), (16, 8, 64, 4), (2 * sm + 5, full, 64, 1), (2 * sm + 5, 12, 512, 1),
                                       (4 * sm + 7, full, default, 1), (4 * sm + 7, full, 64, 2)):
        pm = CodeChoice(name, effort=f"keep{keep}", starts=starts).pm
        x = _tiles(batch, steps, CodeChoice(name))
        got, want = pm._encode(x, None, None), pm._reference()._encode(x, None, None)
        assert torch.equal(got, want), f"{name} {batch=} {steps=} {keep=} {starts=}: {int((got != want).any(1).sum())} tiles differ"
        assert pm.check_tailbiting(got)
        compared += batch
    assert compared > 16 * 6
    bad = got.clone()
    bad[-1, -1] ^= 1
    assert not torch.equal(bad, want)
