# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for >=80 GiB discrete GPU Fisher defaults, cgroup RAM flow, and sliced _DiskActSpill."""
from __future__ import annotations

import builtins
from pathlib import Path

import pytest
import torch

from fitq.budget.fisher_sens import _DiskActSpill
from fitq.budget.sens_chunk import choose_spill_chunk_rows, should_stage_g_cur_on_cpu
from fitq.convert import runner as fq_runner


def test_cgroup_v2_v1_max_missing_and_reclaimable_cache_flow_into_sens_chunk(tmp_path: Path, monkeypatch):
    """Cgroup v2/v1 limits, 'max'/sentinel fallbacks, and reclaimable cache flow cleanly into Fisher sizing."""
    gib = 1 << 30
    mi = tmp_path / "meminfo"
    mi.write_text(
        f"MemTotal:       {256 * gib // 1024} kB\n"
        f"MemAvailable:   {256 * gib // 1024} kB\n",
        encoding="utf-8",
    )
    missing = tmp_path / "missing"
    monkeypatch.delenv("FITQ_MAX_HOST_RAM_BYTES", raising=False)
    monkeypatch.delenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", raising=False)
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "1")

    # 1. Finite cgroup v2 (72 GiB container, 4 GiB used) clamps avail to 68 GiB and flows into sens_chunk.
    cg_v2 = tmp_path / "cg_v2"
    cg_v2.mkdir()
    (cg_v2 / "memory.max").write_text(f"{72 * gib}\n", encoding="ascii")
    (cg_v2 / "memory.current").write_text(f"{4 * gib}\n", encoding="ascii")
    (cg_v2 / "memory.stat").write_text(f"anon {4 * gib}\ninactive_file 0\n", encoding="ascii")

    monkeypatch.setattr(fq_runner, "_PROC_MEMINFO_PATH", mi)
    monkeypatch.setattr(fq_runner, "_CGROUP_V2_MAX_PATH", cg_v2 / "memory.max")
    monkeypatch.setattr(fq_runner, "_CGROUP_V2_CUR_PATH", cg_v2 / "memory.current")
    monkeypatch.setattr(fq_runner, "_CGROUP_V1_LIM_PATH", missing)
    monkeypatch.setattr(fq_runner, "_CGROUP_V1_USE_PATH", missing)
    monkeypatch.setattr(fq_runner, "_PROC_CGROUP_PATH", missing)

    assert fq_runner.available_host_ram_bytes(fallback=None) == 68 * gib

    dev_cuda = torch.device("cuda", 0)
    use_sp, cr = choose_spill_chunk_rows(
        B=64, S=2048, A=45, n_probes=4, carry_w=16384, saved_w=16384,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib, unified_override=False,
    )
    assert (use_sp, cr) == (True, 32)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr, S=2048, n_probes=4, carry_w=16384, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=96 * gib, unified_override=False,
    ) is False

    # 2. Cache-saturated 72 GiB cgroup (raw headroom == 0, 66 GiB clean inactive_file):
    # raw default reads 0, FITQ_RAM_COUNT_RECLAIMABLE_CACHE=1 recovers 66 GiB, and both keep G_cur on 96 GiB GPU!
    (cg_v2 / "memory.current").write_text(f"{72 * gib}\n", encoding="ascii")
    (cg_v2 / "memory.stat").write_text(f"anon {6 * gib}\ninactive_file {66 * gib}\n", encoding="ascii")
    assert fq_runner.available_host_ram_bytes(fallback=None) == 0
    use_sp_zero, cr_zero = choose_spill_chunk_rows(
        B=64, S=2048, A=45, n_probes=4, carry_w=16384, saved_w=16384,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib, unified_override=False,
    )
    assert (use_sp_zero, cr_zero) == (True, 32)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_zero, S=2048, n_probes=4, carry_w=16384, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=96 * gib, unified_override=False,
    ) is False

    monkeypatch.setenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", "1")
    assert fq_runner.available_host_ram_bytes(fallback=None) == 66 * gib
    monkeypatch.delenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", raising=False)

    # 3. Unlimited cgroup v2 ("max") falls back cleanly to 256 GiB MemAvailable -> ample RAM allows 64 rows.
    (cg_v2 / "memory.max").write_text("max\n", encoding="ascii")
    assert fq_runner.available_host_ram_bytes(fallback=None) == 256 * gib
    use_sp_max, cr_max = choose_spill_chunk_rows(
        B=64, S=2048, A=45, n_probes=4, carry_w=16384, saved_w=16384,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib, unified_override=False,
    )
    assert (use_sp_max, cr_max) == (True, 64)

    # 4. Cgroup v1 finite limit clamps avail; v1 >= 1<<60 sentinel and missing files fall back to MemAvailable.
    cg_v1 = tmp_path / "cg_v1"
    cg_v1.mkdir()
    (cg_v1 / "memory.limit_in_bytes").write_text(f"{80 * gib}\n", encoding="ascii")
    (cg_v1 / "memory.usage_in_bytes").write_text(f"{10 * gib}\n", encoding="ascii")
    monkeypatch.setattr(fq_runner, "_CGROUP_V2_MAX_PATH", missing)
    monkeypatch.setattr(fq_runner, "_CGROUP_V2_CUR_PATH", missing)
    monkeypatch.setattr(fq_runner, "_CGROUP_V1_LIM_PATH", cg_v1 / "memory.limit_in_bytes")
    monkeypatch.setattr(fq_runner, "_CGROUP_V1_USE_PATH", cg_v1 / "memory.usage_in_bytes")
    assert fq_runner.available_host_ram_bytes(fallback=None) == 70 * gib

    (cg_v1 / "memory.limit_in_bytes").write_text("9223372036854771712\n", encoding="ascii")
    assert fq_runner.available_host_ram_bytes(fallback=None) == 256 * gib

    monkeypatch.setattr(fq_runner, "_CGROUP_V1_LIM_PATH", missing)
    monkeypatch.setattr(fq_runner, "_CGROUP_V1_USE_PATH", missing)
    assert fq_runner.available_host_ram_bytes(fallback=None) == 256 * gib


def test_24gb_and_48gb_discrete_defaults_100pct_unchanged(tmp_path: Path, monkeypatch):
    """16/24/32/48/64 GiB discrete GPU thresholds and spill chunk sizing remain 100% unchanged."""
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    monkeypatch.delenv("FITQ_FISHER_ACT_SPILL", raising=False)
    dev_cuda = torch.device("cuda", 0)
    gib = 1 << 30

    # Exact 10% VRAM threshold on 16/24/32 GiB and 15% VRAM (<=12 GiB) on 48/64 GiB discrete GPUs.
    # Each row at S=2048, P=4, carry_w=16384, elem_b=2 is 256 MiB (0.25 GiB).
    cases = [
        # (vram_gib, rows_stay_gpu, rows_stage_cpu)
        (16, 6, 7),    # 10% = 1.6 GiB -> 1.50 GiB <= 1.6 < 1.75 GiB
        (24, 9, 10),   # 10% = 2.4 GiB -> 2.25 GiB <= 2.4 < 2.50 GiB
        (32, 12, 13),  # 10% = 3.2 GiB -> 3.00 GiB <= 3.2 < 3.25 GiB
        (48, 28, 29),  # 15% = 7.2 GiB -> 7.00 GiB <= 7.2 < 7.25 GiB
        (64, 38, 39),  # 15% = 9.6 GiB -> 9.50 GiB <= 9.6 < 9.75 GiB
    ]
    for vram_g, stay_r, stage_r in cases:
        for avail_g in (32, 72, 256):
            assert should_stage_g_cur_on_cpu(
                dev=dev_cuda, chunk_rows=stay_r, S=2048, n_probes=4, carry_w=16384, elem_b=2,
                huge_layer_vram=False, vram_total_bytes=vram_g * gib,
                avail_host_ram_bytes=avail_g * gib, unified_override=False,
            ) is False, f"{vram_g} GiB @ {stay_r} rows (avail {avail_g} GiB) must stay on GPU"
            assert should_stage_g_cur_on_cpu(
                dev=dev_cuda, chunk_rows=stage_r, S=2048, n_probes=4, carry_w=16384, elem_b=2,
                huge_layer_vram=False, vram_total_bytes=vram_g * gib,
                avail_host_ram_bytes=avail_g * gib, unified_override=False,
            ) is True, f"{vram_g} GiB @ {stage_r} rows (avail {avail_g} GiB) must stage on CPU"
            # huge_layer_vram=True always stages on CPU below 80 GiB, even with tight host RAM.
            assert should_stage_g_cur_on_cpu(
                dev=dev_cuda, chunk_rows=4, S=2048, n_probes=4, carry_w=16384, elem_b=2,
                huge_layer_vram=True, vram_total_bytes=vram_g * gib,
                avail_host_ram_bytes=avail_g * gib, unified_override=False,
            ) is True

    # 24 GiB & 48 GiB spill chunk sizing on huge MoE unchanged (8% VRAM h_cur cap + host RAM cap).
    use_24, cr_24 = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=2, bwd_bs=1, spill_parent=tmp_path,
        vram_total_bytes=24 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=32 * gib, unified_override=False,
    )
    # h_vram=1.92 GiB -> 22 rows; avail<64 GiB -> min(16, 0.30*32G/346M=28) -> 16 rows
    assert (use_24, cr_24) == (True, 16)

    use_48, cr_48 = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=4, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=48 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=72 * gib, unified_override=False,
    )
    # h_vram=3.84 GiB -> 45 rows; g_ram=21.6 GiB -> 63 rows -> 44 aligned -> balanced ceil(64/2)=32
    assert (use_48, cr_48) == (True, 32)


def test_high_vram_96gb_and_80gb_glm53_flash_and_huge_moe_defaults(tmp_path: Path, monkeypatch):
    """80-96+ GiB discrete GPUs keep G_cur on GPU under tight host/cgroup RAM and pick balanced 32-row chunks."""
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    monkeypatch.delenv("FITQ_FISHER_ACT_SPILL", raising=False)
    dev_cuda = torch.device("cuda", 0)
    gib = 1 << 30

    # 1. Exact 4-stream HC GLM-5.3-Flash geometry (B=64, S=2048, A=45, P=4, carry_w=saved_w=16384, elem_b=2).
    # With FITQ_FISHER_ACT_SPILL=1 on 1x 96 GiB + 56/72/94 GiB host/cgroup RAM -> chunk_rows=32, G_cur=8 GiB on GPU!
    monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "1")
    for vram_g, avail_g in ((96, 56), (96, 72), (96, 94), (96, 128), (80, 72), (141, 128)):
        use_sp, cr = choose_spill_chunk_rows(
            B=64, S=2048, A=45, n_probes=4, carry_w=16384, saved_w=16384,
            compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
            ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
            vram_total_bytes=vram_g * gib, disk_free_override=1500 * gib,
            avail_host_ram_bytes=avail_g * gib, unified_override=False, max_layer_bytes=int(5.3 * gib),
        )
        assert (use_sp, cr) == (True, 32), f"{vram_g}G VRAM + {avail_g}G RAM expected (True, 32), got {(use_sp, cr)}"
        assert should_stage_g_cur_on_cpu(
            dev=dev_cuda, chunk_rows=cr, S=2048, n_probes=4, carry_w=16384, elem_b=2,
            huge_layer_vram=False, vram_total_bytes=vram_g * gib,
            avail_host_ram_bytes=avail_g * gib, unified_override=False,
        ) is False

    # Boundary of 12 GiB GPU-resident G_cur cap on 96 GiB (48 rows = 12 GiB stays on GPU; 49 rows = 12.25 GiB stages).
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=48, S=2048, n_probes=4, carry_w=16384, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=96 * gib, avail_host_ram_bytes=256 * gib, unified_override=False,
    ) is False
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=49, S=2048, n_probes=4, carry_w=16384, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=96 * gib, avail_host_ram_bytes=256 * gib, unified_override=False,
    ) is True

    # 1x 96 GiB + ample 256 GiB host RAM still unlocks 64 rows (single chunk) and stages 16 GiB G_cur on CPU.
    use_amp, cr_amp = choose_spill_chunk_rows(
        B=64, S=2048, A=45, n_probes=4, carry_w=16384, saved_w=16384,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=256 * gib, unified_override=False, max_layer_bytes=int(5.3 * gib),
    )
    assert (use_amp, cr_amp) == (True, 64)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_amp, S=2048, n_probes=4, carry_w=16384, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=96 * gib, avail_host_ram_bytes=256 * gib, unified_override=False,
    ) is True

    # 2x 96 GiB shards sharing 256 GiB host RAM (128 GiB/shard <= 144 GiB) keep G_cur on GPU at 32 rows.
    use_2sh, cr_2sh = choose_spill_chunk_rows(
        B=64, S=2048, A=45, n_probes=4, carry_w=16384, saved_w=16384,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=2,
        ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=256 * gib, unified_override=False,
    )
    assert (use_2sh, cr_2sh) == (True, 32)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_2sh, S=2048, n_probes=4, carry_w=16384, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=96 * gib, avail_host_ram_bytes=256 * gib,
        unified_override=False, sh_num=2,
    ) is False

    # 2. Explicit env overrides remain honored identically on 96 GiB + 72 GiB container.
    monkeypatch.setenv("FITQ_FISHER_GCUR_CPU", "1")
    use_f1, cr_f1 = choose_spill_chunk_rows(
        B=64, S=2048, A=45, n_probes=4, carry_w=16384, saved_w=16384,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=72 * gib, unified_override=False,
    )
    assert (use_f1, cr_f1) == (True, 64)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=32, S=2048, n_probes=4, carry_w=16384, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=96 * gib, avail_host_ram_bytes=72 * gib, unified_override=False,
    ) is True

    monkeypatch.setenv("FITQ_FISHER_GCUR_CPU", "0")
    use_f0, cr_f0 = choose_spill_chunk_rows(
        B=64, S=2048, A=45, n_probes=4, carry_w=16384, saved_w=16384,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=72 * gib, unified_override=False,
    )
    assert (use_f0, cr_f0) == (True, 16)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=64, S=2048, n_probes=4, carry_w=16384, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=96 * gib, avail_host_ram_bytes=256 * gib, unified_override=False,
    ) is False

    monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "0")
    assert choose_spill_chunk_rows(
        B=64, S=2048, A=45, n_probes=4, carry_w=16384, saved_w=16384,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=72 * gib, unified_override=False,
    ) == (False, 8)

    # 3. Auto spill on huge-layer MoE (saved_w=22148, huge_layer_vram=True):
    # tight 72/94 GiB container/host -> 32 rows GPU-resident G_cur; ample 256 GiB -> 64 rows CPU G_cur; GB10 -> 64 unchanged.
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    monkeypatch.delenv("FITQ_FISHER_ACT_SPILL", raising=False)

    use_h72, cr_h72 = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=4, bwd_bs=8, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=72 * gib, unified_override=False,
    )
    assert (use_h72, cr_h72) == (True, 32)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_h72, S=2048, n_probes=4, carry_w=22148, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=96 * gib, avail_host_ram_bytes=72 * gib, unified_override=False,
    ) is False

    use_h256, cr_h256 = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=4, bwd_bs=8, spill_parent=tmp_path,
        vram_total_bytes=96 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=256 * gib, unified_override=False,
    )
    assert (use_h256, cr_h256) == (True, 64)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_h256, S=2048, n_probes=4, carry_w=22148, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=96 * gib, avail_host_ram_bytes=256 * gib, unified_override=False,
    ) is True

    # 128 GiB unified-memory GB10 caps huge-layer chunk_rows to 16 (OOM-safe shared pool).
    use_gb, cr_gb = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=4, bwd_bs=2, spill_parent=tmp_path,
        vram_total_bytes=128 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=128 * gib, unified_override=True, max_layer_bytes=26 * gib,
    )
    assert (use_gb, cr_gb) == (True, 16)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_gb, S=2048, n_probes=4, carry_w=22148, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=128 * gib, avail_host_ram_bytes=128 * gib, unified_override=True,
    ) is False

    # 4. 80 GB ECC discrete GPU (~79.3 GiB reported) on 4-GPU tight-RAM host keeps G_cur on GPU (not clamped by RAM).
    ecc_80g = int(79.3 * gib)
    use_ecc, cr_ecc = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4,
        ram_chunk_rows=4, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=ecc_80g, disk_free_override=1500 * gib,
        avail_host_ram_bytes=48 * gib, unified_override=False,
    )
    assert (use_ecc, cr_ecc) == (True, 32)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_ecc, S=2048, n_probes=4, carry_w=22148, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=ecc_80g, avail_host_ram_bytes=48 * gib,
        unified_override=False, sh_num=4,
    ) is False

    # 5. Explicit FITQ_FISHER_GCUR_CPU=0 skips host-RAM G_cur cap even on a 64 GiB card in a 4-GPU tight-RAM host.
    monkeypatch.setenv("FITQ_FISHER_GCUR_CPU", "0")
    use_gpu0, cr_gpu0 = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4,
        ram_chunk_rows=4, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=64 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=48 * gib, unified_override=False,
    )
    assert (use_gpu0, cr_gpu0) == (True, 16)

    # Planted-fault control: with default env on a 64 GiB discrete GPU (< 76 GiB), G_cur still stages on CPU and obeys RAM cap.
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    use_64, cr_64 = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4,
        ram_chunk_rows=4, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=64 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=48 * gib, unified_override=False,
    )
    assert use_64 is True and cr_64 < 16
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_64, S=2048, n_probes=4, carry_w=22148, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=64 * gib, avail_host_ram_bytes=48 * gib,
        unified_override=False, sh_num=4,
    ) is True


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape,slice_bytes",
    [
        ((7, 11, 13), 512),     # non-divisible batch (7 rows) with multi-row slices
        ((13, 5, 17), 300),     # non-divisible batch (13 rows)
        ((5, 9, 19), 1),        # single row exceeds slice_bytes -> slice_rows == 1
        ((1, 8, 16), 64),       # single-row batch
        ((19,), 12),            # 1-D tensor with non-divisible length
        ((), 64),               # 0-D scalar tensor
        ((0, 8, 16), 64),       # empty batch tensor
    ],
)
def test_disk_act_spill_sliced_0bit_exact_across_dtypes_and_shapes(
    tmp_path: Path, dtype: torch.dtype, shape: tuple[int, ...], slice_bytes: int,
):
    """Sliced _DiskActSpill.put/pop preserves every bit across BF16/FP16/FP32 and non-divisible shapes."""
    g = torch.Generator().manual_seed(1234 + len(shape) * 17 + slice_bytes)
    t = torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)
    if t.numel() >= 3:
        flat = t.reshape(-1)
        flat[0] = -0.0
        flat[1] = torch.nextafter(torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype))
        flat[2] = -torch.finfo(dtype).max

    spill = _DiskActSpill(tmp_path / "spill", slice_bytes=slice_bytes)
    # Test both contiguous and non-contiguous inputs (when ndim >= 2 and shape[0] >= 2).
    src = t
    if t.ndim == 3 and t.shape[0] >= 2 and t.shape[1] >= 2:
        src = t.transpose(1, 2).contiguous().transpose(1, 2)
        assert not src.is_contiguous()

    spill.put(3, src)
    bin_path = spill.dir / "app_0003.bin"
    assert bin_path.is_file()
    assert bin_path.stat().st_size == src.numel() * src.element_size()

    got = spill.pop(3, torch.device("cpu"), dtype)
    assert not bin_path.exists(), "spill file must be unlinked on pop"
    assert got.shape == src.shape and got.dtype == dtype
    assert torch.equal(got, src)
    assert torch.equal(got.reshape(-1).view(torch.uint8), src.contiguous().reshape(-1).view(torch.uint8))

    # Also verify cross-dtype pop (exercises the bounded CPU staging buffer + copy_ path).
    if dtype != torch.float32:
        spill.put(4, src)
        got_f32 = spill.pop(4, torch.device("cpu"), torch.float32)
        assert torch.equal(got_f32, src.to(torch.float32))
        assert not (spill.dir / "app_0004.bin").exists()

    spill.cleanup()
    assert not spill.dir.exists()


def test_disk_act_spill_bounded_slice_io_and_planted_faults(tmp_path: Path, monkeypatch):
    """put()/pop() stream in bounded slices strictly smaller than the full tensor and reject truncated files."""
    # 11 rows x (8 x 16 x 2 B = 256 B/row) = 2816 B total; slice_bytes = 768 B -> 3 rows/slice (max 768 B/op).
    t = torch.randn((11, 8, 16), generator=torch.Generator().manual_seed(77), dtype=torch.bfloat16)
    spill = _DiskActSpill(tmp_path / "spill_io", slice_bytes=768)

    write_sizes: list[int] = []
    read_sizes: list[int] = []
    orig_open = builtins.open

    class _CountingIO:
        def __init__(self, fh):
            self._fh = fh

        def write(self, b):
            write_sizes.append(len(b))
            return self._fh.write(b)

        def readinto(self, b):
            read_sizes.append(len(b))
            return self._fh.readinto(b)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._fh.__exit__(exc_type, exc, tb)

    def _wrapped_open(path, mode="r", *args, **kwargs):
        fh = orig_open(path, mode, *args, **kwargs)
        if Path(path).parent == spill.dir:
            return _CountingIO(fh)
        return fh

    monkeypatch.setattr(builtins, "open", _wrapped_open)
    spill.put(0, t)
    # 11 rows at 3 rows/slice -> 4 writes: 3, 3, 3, 2 rows (768, 768, 768, 512 bytes).
    assert write_sizes == [768, 768, 768, 512]
    assert max(write_sizes) <= 768 < t.numel() * t.element_size()

    # Direct CPU matching-dtype pop streams in the same bounded slices.
    got_bf16 = spill.pop(0, torch.device("cpu"), torch.bfloat16)
    assert torch.equal(got_bf16, t)
    assert read_sizes == [768, 768, 768, 512]

    # Staging-buffer pop (bf16 -> f32) allocates a bounded staging buffer (<= 768 B) and reads in bounded slices.
    read_sizes.clear()
    spill.put(1, t)
    stage_allocs: list[int] = []
    orig_empty = torch.empty

    def _spy_empty(*args, **kwargs):
        res = orig_empty(*args, **kwargs)
        if kwargs.get("dtype") == torch.uint8:
            stage_allocs.append(int(res.numel()))
        return res

    monkeypatch.setattr(torch, "empty", _spy_empty)
    got_f32 = spill.pop(1, torch.device("cpu"), torch.float32)
    monkeypatch.setattr(torch, "empty", orig_empty)
    assert torch.equal(got_f32, t.to(torch.float32))
    assert read_sizes == [768, 768, 768, 512]
    assert stage_allocs == [768], f"expected single reusable 768 B staging buffer, got {stage_allocs}"

    # Planted fault: truncated spill file raises EOFError and still unlinks the corrupt file.
    monkeypatch.setattr(builtins, "open", orig_open)
    spill.put(2, t)
    p2 = spill.dir / "app_0002.bin"
    p2.write_bytes(p2.read_bytes()[:1000])
    with pytest.raises(EOFError, match="truncated activation spill"):
        spill.pop(2, torch.device("cpu"), torch.bfloat16)
    assert not p2.exists()

    # Planted fault: write error during put() cleans up partial file and does not record metadata.
    class _FailingWriter:
        def __init__(self, fh):
            self._fh = fh
            self._calls = 0

        def write(self, b):
            self._calls += 1
            if self._calls == 2:
                raise OSError("simulated ENOSPC")
            return self._fh.write(b)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._fh.__exit__(exc_type, exc, tb)

    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, mode="r", *a, **kw: _FailingWriter(orig_open(path, mode, *a, **kw))
        if (Path(path).parent == spill.dir and "w" in mode) else orig_open(path, mode, *a, **kw),
    )
    with pytest.raises(OSError, match="simulated ENOSPC"):
        spill.put(5, t)
    monkeypatch.setattr(builtins, "open", orig_open)
    assert not (spill.dir / "app_0005.bin").exists()
    assert 5 not in spill._meta
    spill.cleanup()
