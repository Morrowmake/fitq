# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for DGX Spark (NVIDIA GB10) ``[N/A]`` nvidia-smi detection and unified memory sizing."""
from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from fitq import cli_ux, plan as fq_plan, probe as fq_probe
from fitq.budget import memory as fq_mem
from fitq.convert import runner as fq_runner
from fitq.convert.runtime import compat as fq_compat
from fitq.convert.runtime import subprocess_orch as fq_orch

GB10_DETAILED_CSV = (
    "0, NVIDIA GB10, [N/A], [N/A], 12.1, GPU-aaaa1111-bbbb-2222-cccc-3333dddd4444\n"
)
GB10_SHORT_CSV = "0, [N/A], 12.1, NVIDIA GB10\n"
GB10_SHORT_NA_NO_BRACKETS = "0, N/A, 12.1\n"


def _write_fake_meminfo(tmp_path: Path, total_gib: int = 128, avail_gib: int = 116) -> Path:
    p = tmp_path / "meminfo"
    p.write_text(
        f"MemTotal:       {total_gib * 1024 * 1024} kB\n"
        f"MemFree:        {6 * 1024 * 1024} kB\n"
        f"MemAvailable:   {avail_gib * 1024 * 1024} kB\n",
        encoding="utf-8",
    )
    return p


def _patch_meminfo(monkeypatch, meminfo_path: Path, tmp_path: Path) -> None:
    missing = tmp_path / "no_cgroup"
    monkeypatch.setattr(fq_runner, "_PROC_MEMINFO_PATH", meminfo_path)
    monkeypatch.setattr(fq_runner, "_PROC_CGROUP_PATH", missing)
    monkeypatch.setattr(fq_runner, "_CGROUP_V2_MAX_PATH", missing)
    monkeypatch.setattr(fq_runner, "_CGROUP_V2_CUR_PATH", missing)
    monkeypatch.setattr(fq_runner, "_CGROUP_V1_LIM_PATH", missing)
    monkeypatch.setattr(fq_runner, "_CGROUP_V1_USE_PATH", missing)


def test_gb10_nvidia_smi_na_detected_and_auto_picks_cuda(monkeypatch, tmp_path: Path):
    """DGX Spark (GB10) reporting [N/A] VRAM is detected as CUDA with unified_memory=True and MemAvailable sizing."""
    meminfo_p = _write_fake_meminfo(tmp_path, total_gib=128, avail_gib=116)
    _patch_meminfo(monkeypatch, meminfo_p, tmp_path)

    def fake_which(name: str):
        return "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None

    def fake_run(cmd, **kw):
        if cmd and "nvidia-smi" in str(cmd[0]):
            return subprocess.CompletedProcess(cmd, 0, stdout=GB10_DETAILED_CSV, stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.9.0+cu130"
    fake_torch.version = types.SimpleNamespace(cuda="13.0", hip=None)
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda idx: types.SimpleNamespace(
            name="NVIDIA GB10",
            total_memory=128 * (1 << 30),
            is_integrated=True,
        ),
    )
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(fq_probe, "_module_present", lambda name: name == "torch")
    monkeypatch.setattr(fq_probe, "_query_rocm_gpus", lambda: [])
    monkeypatch.setattr(fq_probe, "_detect_apple_mps", lambda: None)
    monkeypatch.setattr(fq_probe.shutil, "which", fake_which)
    monkeypatch.setattr(fq_probe.subprocess, "run", fake_run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)

    info = fq_probe.probe_hardware(target_path=tmp_path)
    assert info["backend"] == "cuda"
    assert info["gpu_count"] == 1
    assert info["unified_memory"] is True
    assert info["recommended_device"] == "cuda"
    assert fq_probe.detect_best_device(probe=info) == "cuda"

    g0 = info["gpus"][0]
    assert g0["name"] == "NVIDIA GB10"
    assert g0["unified_memory"] is True
    assert g0["compute_capability"] == "12.1"
    assert g0["vram_total_gib"] == 128.0
    assert g0["vram_free_gib"] == 116.0
    assert info["gpu_vram_total_gib"] == 128.0
    assert info["gpu_vram_free_min_gib"] == 116.0

    tbl = fq_probe.format_probe_table(info)
    assert "NVIDIA GB10" in tbl
    assert "unified" in tbl
    assert "shared unified memory" in tbl

    # Preflight card also shows unified RAM cleanly
    card = cli_ux.format_convert_preflight_card(
        {"model": str(tmp_path / "Qwen3-8B"), "out": str(tmp_path / "out"), "gpus": ["0"], "device": "cuda:0"},
        probe_info=info,
    )
    assert "128 GiB unified" in card
    assert "116/128 GiB unified RAM" in card


def test_subprocess_orch_query_nvidia_smi_handles_na_and_gb10(monkeypatch, tmp_path: Path):
    """query_nvidia_smi_gpus accepts [N/A] and N/A memory fields and sizes free bytes from MemAvailable."""
    meminfo_p = _write_fake_meminfo(tmp_path, total_gib=128, avail_gib=116)
    _patch_meminfo(monkeypatch, meminfo_p, tmp_path)

    for csv_out in (GB10_SHORT_CSV, GB10_SHORT_NA_NO_BRACKETS):
        monkeypatch.setattr(
            fq_orch.subprocess,
            "run",
            lambda cmd, _out=csv_out, **kw: subprocess.CompletedProcess(cmd, 0, stdout=_out, stderr=""),
        )
        res = fq_orch.query_nvidia_smi_gpus()
        assert "0" in res, f"GB10 GPU was dropped for output {csv_out!r}"
        free_b, cc = res["0"]
        assert cc == (12, 1)
        assert free_b == 116 * (1 << 30)


def test_compat_mem_get_info_uses_memavailable_on_unified_cuda(monkeypatch, tmp_path: Path):
    """On GB10 unified memory, compat.mem_get_info uses MemAvailable (116 GiB), not cuda.mem_get_info (6 GiB)."""
    meminfo_p = _write_fake_meminfo(tmp_path, total_gib=128, avail_gib=116)
    _patch_meminfo(monkeypatch, meminfo_p, tmp_path)
    fq_compat.clear_unified_memory_cache()

    fake_cuda = types.SimpleNamespace(
        current_device=lambda: 0,
        get_device_properties=lambda d: types.SimpleNamespace(
            name="NVIDIA GB10",
            total_memory=128 * (1 << 30),
            is_integrated=True,
        ),
        # Simulates CUDA reporting only 6 GiB free while 110 GiB sits in reclaimable Linux page cache
        mem_get_info=lambda d: (6 * (1 << 30), 128 * (1 << 30)),
        get_per_process_memory_fraction=lambda d: 1.0,
        memory_reserved=lambda d: 0,
    )
    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        version=types.SimpleNamespace(hip=None, cuda="13.0"),
        device=lambda *a: types.SimpleNamespace(
            type="cuda",
            index=(a[1] if len(a) > 1 else (0 if str(a[0]).startswith("cuda") else None)),
        ),
    )
    monkeypatch.setattr(fq_compat, "torch", fake_torch)

    assert fq_compat.is_unified_memory_device(0) is True
    free_b, total_b = fq_compat.mem_get_info(0)
    assert total_b == 128 * (1 << 30)
    assert free_b == 116 * (1 << 30)

    # Per-process fraction cap still respected on top of unified memory
    fake_cuda.get_per_process_memory_fraction = lambda d: 0.75
    fake_cuda.memory_reserved = lambda d: 10 * (1 << 30)
    free_cap, total_cap = fq_compat.mem_get_info(0)
    assert total_cap == int(128 * (1 << 30) * 0.75)
    assert free_cap == total_cap - 10 * (1 << 30)
    fq_compat.clear_unified_memory_cache()


def _fake_gpu(monkeypatch, *, name: str, integrated: bool, free_gib: int, total_gib: int, fraction: float = 1.0) -> None:
    fq_compat.clear_unified_memory_cache()
    cuda = types.SimpleNamespace(
        current_device=lambda: 0,
        get_device_properties=lambda d: types.SimpleNamespace(
            name=name, total_memory=total_gib * (1 << 30), is_integrated=integrated),
        mem_get_info=lambda d: (free_gib * (1 << 30), total_gib * (1 << 30)),
        get_per_process_memory_fraction=lambda d: fraction,
        memory_reserved=lambda d: 0,
    )
    monkeypatch.setattr(fq_compat, "torch", types.SimpleNamespace(
        cuda=cuda, version=types.SimpleNamespace(hip=None, cuda="13.0"),
        device=lambda *a: types.SimpleNamespace(type="cuda", index=0)))


@pytest.fixture()
def container_40gib(monkeypatch, tmp_path: Path):
    """A 128 GiB machine with 116 GiB available, seen from a container limited to 40 GiB with 30 GiB charged."""
    _patch_meminfo(monkeypatch, _write_fake_meminfo(tmp_path, total_gib=128, avail_gib=116), tmp_path)
    for attr, gib in (("_CGROUP_V2_MAX_PATH", 40), ("_CGROUP_V2_CUR_PATH", 30)):
        (tmp_path / attr).write_text(str(gib * (1 << 30)), encoding="ascii")
        monkeypatch.setattr(fq_runner, attr, tmp_path / attr)
    for env in ("FITQ_UNIFIED_RESERVE_GIB", "FITQ_MAX_HOST_RAM_BYTES", "FITQ_RAM_COUNT_RECLAIMABLE_CACHE"):
        monkeypatch.delenv(env, raising=False)
    yield
    fq_compat.clear_unified_memory_cache()


def test_container_limit_does_not_shrink_unified_gpu_memory(monkeypatch, container_40gib):
    """The limit bounds host memory only: a unified GPU still has the machine's MemAvailable, minus the optional reserve."""
    gib = 1 << 30
    _fake_gpu(monkeypatch, name="NVIDIA GB10", integrated=True, free_gib=6, total_gib=128)
    assert fq_runner.available_host_ram_bytes() == 10 * gib   # the host budget keeps the limit
    assert fq_compat.mem_get_info(0) == (116 * gib, 128 * gib)
    for raw, free in (("16", 100), ("200", 0), ("", 116), ("abc", 116), ("-4", 116), ("inf", 116)):
        monkeypatch.setenv("FITQ_UNIFIED_RESERVE_GIB", raw)
        assert fq_compat.mem_get_info(0) == (free * gib, 128 * gib), raw
    monkeypatch.setenv("FITQ_UNIFIED_RESERVE_GIB", "16")
    _fake_gpu(monkeypatch, name="NVIDIA GB10", integrated=True, free_gib=6, total_gib=128, fraction=0.5)
    assert fq_compat.mem_get_info(0) == (64 * gib, 64 * gib)   # the per-process fraction still caps it


def test_container_limit_does_not_shrink_unified_backward_batch(monkeypatch, container_40gib):
    """The sensitivity stage's backward batch is sized from the same figure; an explicit value still wins."""
    from fitq.budget.sens_fast import choose_fisher_bwd_bs

    monkeypatch.delenv("FITQ_FISHER_BWD_BS", raising=False)
    kw = dict(dev=torch.device("cuda"), S=2048, huge_layer_vram=True, max_layer_bytes=5 << 30,
              vram_total_bytes=128 << 30, unified_override=True)
    assert choose_fisher_bwd_bs(**kw) == 8
    monkeypatch.setenv("FITQ_UNIFIED_RESERVE_GIB", "60")
    assert choose_fisher_bwd_bs(**kw) == 4
    assert choose_fisher_bwd_bs(**kw, avail_host_ram_bytes=10 << 30) == 1


def test_discrete_gpu_ignores_unified_settings(monkeypatch, container_40gib):
    """A GPU with its own memory keeps the driver's figure, whatever the host or the reserve says."""
    monkeypatch.setenv("FITQ_UNIFIED_RESERVE_GIB", "16")
    _fake_gpu(monkeypatch, name="NVIDIA GeForce RTX 5090", integrated=False, free_gib=30, total_gib=32)
    assert fq_compat.mem_get_info(0) == (30 * (1 << 30), 32 * (1 << 30))


def test_unified_memory_budget_does_not_double_count():
    """Planner/memory conversion resource estimate treats unified host+GPU memory as one shared budget."""
    est = fq_mem.estimate_conversion_resources(
        n_layers=32,
        hidden_size=4096,
        max_layer_params=250_000_000,
        max_linear_dim=14336,
        is_moe=False,
        unified_memory=True,
    )
    assert est["unified_memory"] is True
    assert est["estimated_unified_ram_gib"] >= max(est["estimated_host_ram_gib"], est["estimated_gpu_vram_gib"])
    assert est["estimated_unified_ram_gib"] < est["estimated_host_ram_gib"] + est["estimated_gpu_vram_gib"]

    # Plan table renders a single unified RAM line instead of separate Host RAM + GPU VRAM
    plan_doc = {
        "uniform_bits": None,
        "summary": {
            "is_moe": False,
            "n_layers": 32,
            "total_params": 8_000_000_000,
            "has_vision": False,
            "has_mtp": False,
            "disk_gb": 4.2,
            "gpu_weights_gb": 4.2,
            "host_table_gb": 0.0,
            "predicted_bpw": 4.0,
            "predicted_total_bpw": 4.1,
            "code_shares": {"fq4": 1.0},
            "alloc": "fast",
            "allocation_source": "heuristic_no_sensitivity",
            "native_tp": [1, 2, 4, 8],
            "rot_in_sharded_max": 128,
            "active_read_gb_1u": 4.2,
            "active_read_gb_8u": 4.2,
            "conversion_resources": est,
        },
    }
    tbl = fq_plan.format_plan_table(plan_doc)
    assert "Unified RAM (shared):" in tbl
    assert "Peak GPU VRAM:" not in tbl
