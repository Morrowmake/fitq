"""Tests for Fix #24: CPU-side FP64 normalization in capshard.finalize_accum (0-bit exact, zero C/N PCIe round-trips)."""
from __future__ import annotations

from pathlib import Path
import types

import pytest
import torch

from fitq.convert import syrk as syrk_mod
from fitq.convert.runtime import capshard


def _make_spd(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn((n, n), generator=g, dtype=torch.float64)
    return a @ a.T + torch.eye(n, dtype=torch.float64) * 2.0


def _populate_accum(d: Path, plan: dict, H0: torch.Tensor, H1: torch.Tensor, C0: torch.Tensor, C1: torch.Tensor, N0: torch.Tensor, N1: torch.Tensor) -> None:
    for j, (H, C, N, ntok) in enumerate(((H0, C0, N0, 37), (H1, C1, N1, 41))):
        hooks = types.SimpleNamespace(
            H={"q": H.clone()},
            leader={"q": "q"},
            n={"q": ntok},
            total_tokens=lambda _n=ntok: _n,
        )
        utap = types.SimpleNamespace(C={"q": C.clone()}, N={"q": N.clone()}, n={"q": ntok})
        capshard.reduce_slice_stats(d, plan, j, hooks, utap=utap)


def test_finalize_accum_cpu_norm_matches_bit_exact_and_skips_gpu_read_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "L000"
    plan = {"sig": "unit0000", "layer": 0, "base": [[0, 1], [1, 2]]}
    H0, H1 = _make_spd(24, 1), _make_spd(24, 2)
    N0, N1 = _make_spd(24, 3), _make_spd(24, 4)
    g = torch.Generator().manual_seed(5)
    C0 = torch.randn((24, 24), generator=g, dtype=torch.float64)
    C1 = torch.randn((24, 24), generator=g, dtype=torch.float64)
    _populate_accum(d, plan, H0, H1, C0, C1, N0, N1)

    # Planted guard: _read_bin must NOT be called during finalize_accum (C/N/H normalize on CPU directly).
    def _forbid_read_bin(*args, **kwargs):
        raise AssertionError("_read_bin should not be called by finalize_accum")

    monkeypatch.setattr(capshard, "_read_bin", _forbid_read_bin)
    res = capshard.finalize_accum(d, plan, torch.device("cpu"))
    assert res is not None
    tot = 37 + 41
    assert res["H"]["q"].dtype == torch.float32
    assert res["up"]["q"]["C"].dtype == torch.float32
    assert res["up"]["q"]["N"].dtype == torch.float32
    assert torch.equal(res["H"]["q"], ((H0 + H1) / float(tot)).float())
    assert torch.equal(res["up"]["q"]["C"], ((C0 + C1) / float(tot)).float())
    assert torch.equal(res["up"]["q"]["N"], ((N0 + N1) / float(tot)).float())


def test_finalize_accum_promotes_h_c_n_to_fp64_when_fp32_psd_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "L001"
    plan = {"sig": "unit0001", "layer": 1, "base": [[0, 1], [1, 2]]}
    H0, H1 = _make_spd(16, 11), _make_spd(16, 12)
    N0, N1 = _make_spd(16, 13), _make_spd(16, 14)
    g = torch.Generator().manual_seed(15)
    C0 = torch.randn((16, 16), generator=g, dtype=torch.float64)
    C1 = torch.randn((16, 16), generator=g, dtype=torch.float64)
    _populate_accum(d, plan, H0, H1, C0, C1, N0, N1)

    # Planted fault: simulate FP32 PSD failure while FP64 passes PSD -> H, C, and N must all stay exact FP64!
    monkeypatch.setattr(syrk_mod, "is_gram_psd", lambda t, tol=1e-3: t.dtype == torch.float64)
    res = capshard.finalize_accum(d, plan, torch.device("cpu"))
    assert res is not None
    tot = 37 + 41
    assert res["H"]["q"].dtype == torch.float64
    assert res["up"]["q"]["C"].dtype == torch.float64
    assert res["up"]["q"]["N"].dtype == torch.float64
    assert torch.equal(res["H"]["q"], (H0 + H1) / float(tot))
    assert torch.equal(res["up"]["q"]["C"], (C0 + C1) / float(tot))
    assert torch.equal(res["up"]["q"]["N"], (N0 + N1) / float(tot))


def test_read_norm_cpu_chunked_large_non_symmetric_matches_bit_exact(tmp_path: Path) -> None:
    p = tmp_path / "C_0000.bin"
    shape = (1100, 8)
    g = torch.Generator().manual_seed(99)
    src = torch.randn(shape, generator=g, dtype=torch.float64)
    mm = capshard._mmap_f64(p, shape, create_zero=False)
    mm.copy_(src)
    del mm
    meta = {"plan": "p0", "matrix_storage": "per-tag-v1"}
    capshard._layout(p, meta, shape, write=False)
    got32 = capshard._read_norm_cpu(p, meta, shape, 73, keep64=False)
    assert got32.dtype == torch.float32
    assert torch.equal(got32, (src / 73.0).float())
    got64 = capshard._read_norm_cpu(p, meta, shape, 73, keep64=True)
    assert got64.dtype == torch.float64
    assert torch.equal(got64, src / 73.0)
