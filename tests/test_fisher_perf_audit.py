# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & bit-exact parity tests for sensitivity performance optimizations."""
from __future__ import annotations

from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from fitq.budget import fisher_sens as fs
from fitq.budget.fisher_sens import (
    _build_layer_standin_deltas,
    _choose_fisher_chunk_and_batch,
    _compute_w_dn_col_energy,
    run_fisher_sensitivity,
)
from fitq.convert.shared_experts import SharedExpertStore


def test_choose_fisher_chunk_and_batch_compact_history_vs_wide_carry():
    dev_cuda = torch.device("cuda", 0)
    # Looped model with compact_history (e.g. Inkling-2-Mini: carry_w=23040, saved_w=2304, 64 GiB GPU)
    # should amortize into chunk_rows=16 (4x fewer chunks than 4) while keeping bwd_bs=2.
    cr_loop, bs_loop = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=48, n_probes=4,
        carry_w=23040, saved_w=2304, compact_history=True, huge_layer_vram=False,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=400 << 30, vram_total_bytes=64 << 30,
    )
    assert cr_loop == 16
    assert bs_loop == 2

    # Same looped model on a smaller 24 GiB GPU must respect G_cur 15% VRAM cap (3.6 GiB / 360 MiB -> 10).
    cr_24g, bs_24g = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=48, n_probes=4,
        carry_w=23040, saved_w=2304, compact_history=True, huge_layer_vram=False,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=400 << 30, vram_total_bytes=24 << 30,
    )
    assert cr_24g == 10
    assert bs_24g == 2

    # Huge-layer non-compact model (e.g. DS41: carry_w=saved_w=22148, huge_layer_vram=True)
    # stays strictly bounded at chunk_rows<=4, bwd_bs<=2 (and respects explicit max_host_ram).
    cr_huge, bs_huge = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=40, n_probes=4,
        carry_w=22148, saved_w=22148, compact_history=False, huge_layer_vram=True,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=240 << 30, vram_total_bytes=64 << 30,
    )
    assert cr_huge == 4
    assert bs_huge == 2

    # Tighter explicit host RAM cap on DS41 must clamp down cleanly to 2.
    cr_huge_tight, bs_huge_tight = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=40, n_probes=4,
        carry_w=22148, saved_w=22148, compact_history=False, huge_layer_vram=True,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=160 << 30, vram_total_bytes=64 << 30,
    )
    assert cr_huge_tight == 2
    assert bs_huge_tight == 2

    # Tight host RAM must still clamp chunk_rows cleanly and stay aligned to bwd_bs.
    cr_ram, bs_ram = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=48, n_probes=4,
        carry_w=23040, saved_w=2304, compact_history=True, huge_layer_vram=False,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=32 << 30, vram_total_bytes=64 << 30,
    )
    assert 1 <= cr_ram <= 4
    assert 1 <= bs_ram <= cr_ram
    assert cr_ram % bs_ram == 0


def test_compute_w_dn_col_energy_exact_parity():
    g = torch.Generator().manual_seed(42)
    w = torch.randn((17, 32, 16), generator=g, dtype=torch.bfloat16)
    ref = torch.stack([w[e].float().pow(2).sum() for e in range(17)]) / 16.0
    got = _compute_w_dn_col_energy(w, inter_dim=16, dev=torch.device("cpu"), chunk_size=5)
    assert torch.allclose(got, ref, rtol=1e-6, atol=1e-6)


def test_standin_cache_bit_exact_and_reduces_rebuilds(tmp_path: Path, monkeypatch):
    """Cached stand-ins produce bit-exact sensitivity scores while avoiding redundant quantization."""
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_moe", D=64, V=128, E=8)
    text_dir = _make_calib_dir(tmp_path / "calib", n_rows=12, seq_len=16, vocab=128)

    # Force 3 chunks (chunk_rows=4 on B=12) so cache reuse is exercised across chunks!
    orig_choose = fs._choose_fisher_chunk_and_batch
    monkeypatch.setattr(
        fs,
        "_choose_fisher_chunk_and_batch",
        lambda **kw: (4, 2),
    )

    call_count = [0]
    orig_standin = fs._rotated_standin_multi_detail

    def _counting_standin(*args, **kwargs):
        call_count[0] += 1
        return orig_standin(*args, **kwargs)

    monkeypatch.setattr(fs, "_rotated_standin_multi_detail", _counting_standin)

    # 1. Uncached run (budget = 0)
    monkeypatch.setenv("FITQ_FISHER_STANDIN_CACHE_GIB", "0")
    call_count[0] = 0
    res_uncached = run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_uncached",
        device="cpu", max_rows=12, max_tokens=16, n_probes=2, seed=7,
    )
    uncached_calls = call_count[0]

    # 2. Cached run (budget = 1 GiB)
    monkeypatch.setenv("FITQ_FISHER_STANDIN_CACHE_GIB", "1")
    call_count[0] = 0
    res_cached = run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_cached",
        device="cpu", max_rows=12, max_tokens=16, n_probes=2, seed=7,
    )
    cached_calls = call_count[0]

    # 3 chunks -> cached should cut per-layer stand-in calls by ~3x (1x + head vs 3x + head).
    assert cached_calls < uncached_calls, f"expected fewer stand-in calls: cached={cached_calls} vs uncached={uncached_calls}"
    # Bit-exact parity across all unit curves and per-expert Fisher scores!
    u_unc = res_uncached["document"]["units"]
    u_cac = res_cached["document"]["units"]
    assert set(u_unc.keys()) == set(u_cac.keys())
    for uid in u_unc:
        assert u_unc[uid] == u_cac[uid], f"mismatch on unit {uid}: {u_unc[uid]} != {u_cac[uid]}"
    assert res_uncached["document"]["expert_fisher"] == res_cached["document"]["expert_fisher"]
    # Restore helper sanity check
    assert callable(orig_choose)


def test_shared_store_standin_uses_chunked_copy(tmp_path: Path, monkeypatch):
    """Writing offloaded 3D expert stand-ins into SharedExpertStore uses copy_tensor_chunked."""
    import fitq.convert.shared_experts as se
    from fitq.budget.inspect_model import AllocUnit

    chunked_calls = [0]
    orig_copy = se.copy_tensor_chunked

    def _wrapped_copy(src, dst, *, chunk_bytes=128 << 20):
        chunked_calls[0] += 1
        return orig_copy(src, dst, chunk_bytes=chunk_bytes)

    monkeypatch.setattr(se, "copy_tensor_chunked", _wrapped_copy)

    class _DummyMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(4, 32, 16, dtype=torch.bfloat16), requires_grad=False)

    mod = _DummyMod()
    u = AllocUnit(
        uid="L00.experts.gate_up",
        layer=0,
        role="experts",
        keys=("gate_up_proj",),
        numel=int(mod.gate_up_proj.numel()),
        out_rows=32,
        importance=1.0,
        is_expert=True,
        expert_kind="gate_up",
    )
    monkeypatch.setattr("fitq.convert.runner.resolve_unit_params", lambda *a, **kw: [mod.gate_up_proj])
    store = SharedExpertStore(tmp_path / "shx", sig="test_sig", is_lead=True)
    spec_w, _, _ = _build_layer_standin_deltas(
        mod, 0, "model.layers.0.", [u], None, ["fq3_eq"],
        dev=torch.device("cpu"), base_seed=0, shared_store=store,
    )
    assert chunked_calls[0] == 1
    assert id(mod.gate_up_proj) in spec_w
    assert spec_w[id(mod.gate_up_proj)]["fq3_eq"].shape == (4, 32, 16)
    assert spec_w[id(mod.gate_up_proj)]["fq3_eq"].dtype == torch.bfloat16
