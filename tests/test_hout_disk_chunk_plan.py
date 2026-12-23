# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for disk-aware H_out chunk sizing when /dev/shm is rejected."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from fitq.convert import hout_plan, hout_reduce


GiB = 1 << 30


def test_auto_disk_chunk_budget_bytes_normal_and_low_disk(tmp_path: Path, monkeypatch):
    """Disk-backed H_out budget scales cleanly across large, medium, and tight SSDs in both normal and low-disk modes."""
    # Large 1.4 TiB free SSD, 4 GPUs
    b_norm = hout_plan.auto_disk_chunk_budget_bytes(
        tmp_path, 4, low_disk=False, disk_free_bytes_fn=lambda _p: 1400 * GiB,
    )
    assert b_norm == int(1400 * GiB * 0.45) // 4  # ~157.5 GiB/rank

    b_low = hout_plan.auto_disk_chunk_budget_bytes(
        tmp_path, 4, low_disk=True, disk_free_bytes_fn=lambda _p: 1400 * GiB,
    )
    assert b_low == int(1400 * GiB * 0.25) // 4  # ~87.5 GiB/rank (leaves >1 TiB free)

    # Tight 180 GiB free SSD: low-disk stays conservative (0), normal stays bounded with >= 25% floor
    assert hout_plan.auto_disk_chunk_budget_bytes(
        tmp_path, 4, low_disk=True, disk_free_bytes_fn=lambda _p: 180 * GiB,
    ) == 0
    b_med = hout_plan.auto_disk_chunk_budget_bytes(
        tmp_path, 4, low_disk=False, disk_free_bytes_fn=lambda _p: 180 * GiB,
    )
    assert b_med == int(180 * GiB * 0.45) // 4

    # Explicit disable via env var
    monkeypatch.setenv("FITQ_HOUT_DISK_CHUNK", "0")
    assert hout_plan.auto_disk_chunk_budget_bytes(
        tmp_path, 4, low_disk=False, disk_free_bytes_fn=lambda _p: 1400 * GiB,
    ) == 0


def test_compute_shared_chunk_count_upgrades_when_shm_rejected(tmp_path: Path):
    """When /dev/shm rejects 4x6-row chunks (33 chunks), shared reduce upgrades to disk-aware chunking (~5-9 chunks)."""
    per_row = int(3.633 * GiB)
    lens = [197, 197, 197, 198]

    # Stock (work_dir=None) stays at 33 chunks (backward compatible)
    k_stock, c_stock = hout_reduce.compute_shared_chunk_count(
        lens, "auto", per_row_bytes=per_row, mem_divisor=4, avail_ram_fn=lambda: 224 * GiB,
    )
    assert k_stock >= 25

    # Normal mode with 1.4 TiB free SSD & 124 GiB /dev/shm (which rejects 4*6*3.633*1.5=130.8 GiB)
    k_norm, c_norm = hout_reduce.compute_shared_chunk_count(
        lens, "auto", per_row_bytes=per_row, mem_divisor=4,
        avail_ram_fn=lambda: 224 * GiB,
        work_dir=tmp_path, low_disk=False,
        shm_root=tmp_path,
        shm_free_bytes_fn=lambda _p: 124 * GiB,
        disk_free_bytes_fn=lambda _p: 1433 * GiB,
    )
    assert k_norm == 5
    assert c_norm is not None and c_norm >= 40

    # --low-disk-resumeoff mode with 1.4 TiB free SSD: conservative ~9 chunks (>1.1 TiB free)
    k_low, c_low = hout_reduce.compute_shared_chunk_count(
        lens, "auto", per_row_bytes=per_row, mem_divisor=4,
        avail_ram_fn=lambda: 224 * GiB,
        work_dir=tmp_path, low_disk=True,
        shm_root=tmp_path,
        shm_free_bytes_fn=lambda _p: 124 * GiB,
        disk_free_bytes_fn=lambda _p: 1433 * GiB,
    )
    assert k_low == 9
    assert c_low is not None and c_low >= 22

    # When chunks DO fit in /dev/shm (small/medium model), /dev/shm path is preserved untouched
    k_small, c_small = hout_reduce.compute_shared_chunk_count(
        [64, 64, 64, 64], "auto", per_row_bytes=int(0.28 * GiB), mem_divisor=4,
        avail_ram_fn=lambda: 224 * GiB,
        work_dir=tmp_path, low_disk=False,
        shm_root=tmp_path,
        shm_free_bytes_fn=lambda _p: 124 * GiB,
        disk_free_bytes_fn=lambda _p: 1433 * GiB,
    )
    assert k_small == 1
    assert c_small is None


def test_chunk_plan_upgrades_when_shm_rejected_and_respects_explicit_cap(tmp_path: Path):
    """Standalone hout.chunk_plan upgrades to disk budget when shm rejects, while honoring explicit --chunk-mem-gib."""
    # Fake arch with ~3.63 GiB/row: (40 + 3) * W * 2048 * 2B -> W = 22148
    arch = SimpleNamespace(n_layers=40, W=22148, D=4096, dtype=torch.bfloat16)
    a_auto = SimpleNamespace(
        row_chunk="auto", chunk_mem_gib=None, chunk_dir=None, segment="1",
        mem_divisor=4, work=str(tmp_path / "work"), out=str(tmp_path / "out"), low_disk=True,
    )
    rows_disk, cdir_disk = hout_plan.chunk_plan(
        a_auto, arch, n_rows=198, seq_len=2048, log=lambda _m: None,
        mem_available_fn=lambda: 224 * GiB,
        shm_root=tmp_path,
        shm_free_bytes_fn=lambda _p: 124 * GiB,
        disk_free_bytes_fn=lambda _p: 1433 * GiB,
    )
    assert cdir_disk is None
    assert rows_disk is not None and rows_disk >= 22

    # Explicit --chunk-mem-gib must NEVER be overridden by disk budget
    a_exp = SimpleNamespace(
        row_chunk="auto", chunk_mem_gib=32.0, chunk_dir=None, segment="1",
        mem_divisor=4, work=str(tmp_path / "work"), out=str(tmp_path / "out"), low_disk=False,
    )
    rows_exp, _ = hout_plan.chunk_plan(
        a_exp, arch, n_rows=198, seq_len=2048, log=lambda _m: None,
        mem_available_fn=lambda: 224 * GiB,
        shm_root=tmp_path,
        shm_free_bytes_fn=lambda _p: 124 * GiB,
        disk_free_bytes_fn=lambda _p: 1433 * GiB,
    )
    assert rows_exp == 2  # 32 GiB / 4 = 8 GiB / 3.63 GiB = 2 rows


def test_sticky_fp64_names_and_capture_parity(monkeypatch):
    """Sticky FP64 promotion respects VRAM budget and matches full fp64_gram bit-exact on promoted linears."""
    from fitq.convert import hout as fq_hout

    class _ToyMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_b = torch.nn.Linear(8, 16, bias=False)
            self.wo = torch.nn.Linear(16, 8, bias=False)

        def forward(self, x):
            return self.wo(self.wq_b(x))

    m = _ToyMod()
    # CPU promotes all candidates
    assert hout_plan.select_sticky_fp64_names(m, ["wq_b"], "cpu") == frozenset({"wq_b"})
    # Tight simulated CUDA free memory skips oversized linear (out=24576 -> 2.25 GiB delta)
    class _BigMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_b = torch.nn.Linear(4, 24576, bias=False, device="meta")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hout_plan, "_cap_mem_get_info", lambda _d: (10 * GiB, 24 * GiB))
    assert hout_plan.select_sticky_fp64_names(_BigMod(), ["wq_b"], "cuda:0") == frozenset()
    monkeypatch.setattr(hout_plan, "_cap_mem_get_info", lambda _d: (32 * GiB, 64 * GiB))
    assert hout_plan.select_sticky_fp64_names(_BigMod(), ["wq_b"], "cuda:0") == frozenset({"wq_b"})

    # Numerical bit-exact parity: _Capture(fp64_names={"wq_b"}) == _Capture(fp64_gram=True) on wq_b
    arch = SimpleNamespace(experts=lambda _m: None, st=None, tc=SimpleNamespace(hidden_act="silu"))
    prec = fq_hout._Ieee()
    torch.manual_seed(0)
    x0 = torch.randn(4, 8, requires_grad=True)
    g0 = torch.randn(4, 8)

    cap_full = fq_hout._Capture(arch, m, m, prec, "cpu", "full", sums="ieee", experts_hout=False, fp64_gram=True)
    m(x0).backward(g0)
    cap_full._detach()

    x1 = x0.detach().clone().requires_grad_(True)
    cap_sel = fq_hout._Capture(arch, m, m, prec, "cpu", "sel", sums="split", experts_hout=False, fp64_names={"wq_b"})
    m(x1).backward(g0)
    cap_sel._detach()

    assert cap_sel.dense["wq_b"].dtype == torch.float64
    assert cap_sel.dense["wo"].dtype == torch.float32
    assert torch.equal(cap_sel.dense["wq_b"], cap_full.dense["wq_b"])

