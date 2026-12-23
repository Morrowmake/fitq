# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Verify parent orchestrator VRAM queries never initialize CUDA contexts and resolve non-zero-based GPU IDs."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from fitq.convert.runtime import subprocess_orch as orch


def _fake_smi_run(stdout: str, returncode: int = 0):
    def _run(cmd, **_kw):
        assert cmd[0] == "nvidia-smi"
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")
    return _run


def test_query_gpu_total_vram_bytes_physical_ids_and_uuid_zero_cuda_init(monkeypatch):
    """Non-zero-based physical GPU IDs (e.g. CUDA_VISIBLE_DEVICES=2,3) and UUIDs resolve exact VRAM without torch.cuda."""
    smi_out = "\n".join([
        "0, 24576, NVIDIA GeForce RTX 3090, GPU-aaaa-0000",
        "1, 24576, NVIDIA GeForce RTX 3090, GPU-bbbb-1111",
        "2, 65536, NVIDIA CMP 170HX, GPU-cccc-2222",
        "3, 65536, NVIDIA CMP 170HX, GPU-dddd-3333",
    ])
    monkeypatch.setattr(subprocess, "run", _fake_smi_run(smi_out))

    import torch
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CUDA init forbidden")))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CUDA init forbidden")))

    got = orch.query_gpu_total_vram_bytes(["2", "3"])
    assert got == [65536 << 20, 65536 << 20]

    got_uuid = orch.query_gpu_total_vram_bytes(["GPU-aaaa-0000", "dddd-3333"])
    assert got_uuid == [24576 << 20, 65536 << 20]


def test_query_gpu_total_vram_bytes_unified_memory_gb10(monkeypatch):
    """Unified-memory GPUs (e.g. NVIDIA GB10 with [N/A] memory.total) size from host RAM without CUDA init."""
    smi_out = "0, [N/A], NVIDIA GB10, GPU-gb10-0000\n"
    monkeypatch.setattr(subprocess, "run", _fake_smi_run(smi_out))
    monkeypatch.setattr("fitq.convert.runner.available_host_ram_bytes", lambda **_kw: 96 << 30)

    import torch
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CUDA init forbidden")))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CUDA init forbidden")))

    got = orch.query_gpu_total_vram_bytes(["0"])
    assert got == [96 << 30]


def test_query_gpu_total_vram_bytes_planted_fault_missing_smi(monkeypatch):
    """Planted fault control: missing or failing nvidia-smi returns empty list cleanly without raising or initing CUDA."""
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("no nvidia-smi")))
    assert orch.query_gpu_total_vram_bytes(["0", "1"]) == []

    monkeypatch.setattr(subprocess, "run", _fake_smi_run("", returncode=1))
    assert orch.query_gpu_total_vram_bytes(["0", "1"]) == []
