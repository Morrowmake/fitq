# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for RAM-resident fused H_out carry, zero-sync warmup spike guard, and batched dense dot D2H."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fitq.budget import fisher_hout as fh_mod
from fitq.budget import fisher_sens as fs
from fitq.budget.fisher_math import FisherSensitivityError
from fitq.budget.fisher_sens import run_fisher_sensitivity
from fitq.convert.sources import HoutSource
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir


def test_ram_carry_eliminates_disk_reads_and_matches_disk_carry_bit_exact(tmp_path: Path, monkeypatch) -> None:
    """In-RAM packed H_out carry avoids carry disk reads on chunks 2..N and matches disk-carry 0-bit exact."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_rc", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "cal_rc", n_rows=8, seq_len=12, vocab=64, seed=43)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 2)
    monkeypatch.setenv("FITQ_FISHER_CHUNK_CKPT", "1")

    load_calls: list[Path] = []
    orig_load = fh_mod._load_verified_torch

    def _spy_load(path: Path, sha: str):
        load_calls.append(Path(path))
        return orig_load(path, sha)

    monkeypatch.setattr(fh_mod, "_load_verified_torch", _spy_load)

    # 1. Baseline: RAM carry disabled -> must read carry files back from disk on chunks 2..4.
    monkeypatch.setenv("FITQ_FISHER_HOUT_CARRY_RAM", "0")
    hout_disk = tmp_path / "hout_disk"
    res_disk = run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "sens_disk",
        device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=17,
        emit_hout=hout_disk, hout_sums="ieee",
    )
    assert len(load_calls) == 6  # 2 layers x 3 non-initial chunks

    # 2. Default-ON RAM carry (with chunk_ckpt=1 still active): 0 carry disk reads, 0-bit identical!
    load_calls.clear()
    monkeypatch.delenv("FITQ_FISHER_HOUT_CARRY_RAM", raising=False)
    hout_ram = tmp_path / "hout_ram"
    res_ram = run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "sens_ram",
        device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=17,
        emit_hout=hout_ram, hout_sums="ieee",
    )
    assert len(load_calls) == 0, f"expected 0 carry disk reads with RAM carry, got {len(load_calls)}"
    assert res_ram["document"] == res_disk["document"]

    sd = HoutSource(hout_disk, legacy=False)
    sr = HoutSource(hout_ram, legacy=False)
    for l in range(2):
        dd, dr = sd.layer(l)["dense"], sr.layer(l)["dense"]
        assert set(dd.keys()) == set(dr.keys())
        for k in dd:
            assert torch.equal(dd[k], dr[k]), f"L{l}.{k}: RAM carry drifted from disk carry"
    sd.close()
    sr.close()


def test_default_auto_ram_carry_writes_zero_carry_files_on_non_huge_model(tmp_path: Path, monkeypatch) -> None:
    """By default (unset env) on non-huge models with ample RAM, zero .fisher_hout_carry files are written."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_nc", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "cal_nc", n_rows=6, seq_len=12, vocab=64, seed=51)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 2)
    monkeypatch.delenv("FITQ_FISHER_CHUNK_CKPT", raising=False)
    monkeypatch.delenv("FITQ_FISHER_HOUT_DISK_CARRY", raising=False)
    monkeypatch.delenv("FITQ_FISHER_HOUT_CARRY_RAM", raising=False)

    saved_paths: list[Path] = []
    orig_save = fh_mod.atomic_hash_torch_save

    def _spy_save(obj, dst_path, **kw):
        saved_paths.append(Path(dst_path))
        return orig_save(obj, dst_path, **kw)

    monkeypatch.setattr(fh_mod, "atomic_hash_torch_save", _spy_save)

    hout_dir = tmp_path / "hout_nc"
    run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "sens_nc",
        device="cpu", max_rows=6, max_tokens=12, n_probes=2, seed=5,
        emit_hout=hout_dir, hout_sums="ieee",
    )
    assert all(p.parent == hout_dir and p.name.startswith("layer") for p in saved_paths)
    assert len(saved_paths) == 2  # only final layer000.pt and layer001.pt, zero .fisher_hout_carry writes!
    assert not (hout_dir / ".fisher_hout_carry").exists()


def test_deferred_warmup_energy_raises_on_planted_nan(tmp_path: Path) -> None:
    """Planted-fault RED control: deferred warmup gradient energy still refuses NaN in end_layer()."""
    import torch.nn as nn

    class _DummyArch:
        n_layers = 1
        no_grad_linears = ()
        st = None

        def identity(self):
            return {"model_type": "dummy", "layers": 1}

    mod = nn.Sequential(nn.Linear(8, 8, bias=False))
    cal = tmp_path / "cal_nan"
    cal.mkdir()
    ids = torch.zeros((2, 4), dtype=torch.int64)
    acc = fh_mod.FisherHoutAccumulator(
        tmp_path / "hout_nan",
        arch=_DummyArch(),
        ids_all=ids,
        text_dir=cal,
        n_probes=1,
        seed=0,
        sh_idx=0,
        sh_num=1,
        my_pos=[0, 1],
        sums="ieee",
        spike_cap=25.0,
    )
    acc.begin_chunk(0, 2, 2, [(0, 0)])
    acc.begin_layer(0, mod)
    x = torch.randn(2, 4, 8, requires_grad=True)
    hs = acc.attach_microbatch_hooks([0], None, has_pad=False, layer_input=x)
    try:
        y = mod(x)
        g = torch.randn_like(y)
        g[0, 0, 0] = float("nan")
        torch.autograd.grad(y, (x,), grad_outputs=g)
    finally:
        for h in hs:
            h.remove()
    with pytest.raises(FisherSensitivityError, match="non-finite gradient energy"):
        acc.end_layer(0)
    acc.cleanup_layer_on_error()
