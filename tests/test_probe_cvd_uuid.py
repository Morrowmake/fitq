# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for the CVD uuid-aware GPU filter in ``fitq.probe``.

A ``CUDA_VISIBLE_DEVICES`` pin may hold a ``GPU-<uuid>`` token rather than an index;
the filter used to match nvidia-smi index keys only, so every uuid-pinned host
filtered to zero GPUs and the convert ETA fell back to the CPU hardware multiplier.
"""
from __future__ import annotations

import subprocess

import pytest

from fitq.probe import _query_nvidia_smi_detailed

NVIDIA_CSV = (
    "0, NVIDIA CMP 170HX, 65536, 65000, 8.0, GPU-89d4a1ee-4270-4b64-0987-5a994bcf04fc\n"
    "1, NVIDIA A100-SXM4-40GB, 40960, 40000, 8.0, GPU-abcdef12-3456-789a-bcde-f01234567890\n"
)


@pytest.fixture
def fake_nvidia_smi(monkeypatch):
    """Canned ``nvidia-smi`` output; rocm-smi absent so the CUDA path is the only one."""

    def fake_which(name):
        return "C:/fake/nvidia-smi" if name == "nvidia-smi" else None

    def fake_run(cmd, **kw):
        if "nvidia-smi" in str(cmd[0]):
            return subprocess.CompletedProcess(cmd, 0, stdout=NVIDIA_CSV, stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not found")

    monkeypatch.setattr("fitq.probe.shutil.which", fake_which)
    monkeypatch.setattr("fitq.probe.subprocess.run", fake_run)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


class TestCvdUuidFilter:
    def test_unset_sees_all(self, fake_nvidia_smi):
        gpus = _query_nvidia_smi_detailed()
        assert [g["id"] for g in gpus] == ["0", "1"]

    def test_uuid_token_matches_case_insensitively(self, fake_nvidia_smi, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-89D4A1EE-4270-4B64-0987-5A994BCF04FC")
        gpus = _query_nvidia_smi_detailed()
        assert [g["id"] for g in gpus] == ["0"]
        assert gpus[0]["name"] == "NVIDIA CMP 170HX"

    def test_bare_uuid_token_matches(self, fake_nvidia_smi, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "abcdef12-3456-789a-bcde-f01234567890")
        assert [g["id"] for g in _query_nvidia_smi_detailed()] == ["1"]

    def test_index_token_still_works(self, fake_nvidia_smi, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        assert [g["id"] for g in _query_nvidia_smi_detailed()] == ["1"]

    def test_set_but_empty_filters_everything(self, fake_nvidia_smi, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        assert _query_nvidia_smi_detailed() == []

    def test_unknown_token_filters_everything(self, fake_nvidia_smi, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-00000000-0000-0000-0000-000000000000")
        assert _query_nvidia_smi_detailed() == []
