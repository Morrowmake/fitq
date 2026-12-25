from __future__ import annotations

import pytest
import torch

from fitq.convert import syrk

ENV = "FITQ_GRAM_PSD_CPU"


def _valid_gram() -> torch.Tensor:
    torch.manual_seed(7)
    x = torch.randn(32, 8, dtype=torch.float32)
    return x.T @ x + torch.eye(8)


def _planted_non_psd() -> torch.Tensor:
    h = _valid_gram()
    h[0, 1] = 3.0 * torch.sqrt(h[0, 0] * h[1, 1])
    h[1, 0] = h[0, 1]
    return h


def _record_float32_copy_devices(monkeypatch) -> list[str]:
    seen: list[str] = []
    orig_to = torch.Tensor.to

    def spy(self, *args, **kwargs):
        if kwargs.get("dtype") is torch.float32 and kwargs.get("copy") is True:
            seen.append(self.device.type)
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy)
    return seen


def test_cpu_path_accepts_valid_gram(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert syrk.is_gram_psd(_valid_gram(), 1e-3, symmetric=True) is True


def test_cpu_path_rejects_planted_non_psd(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    bad = _planted_non_psd()
    assert float(torch.linalg.eigvalsh(bad).min()) < 0.0
    assert syrk.is_gram_psd(bad, 1e-3, symmetric=True) is False


def test_env_unset_default_matches_cpu_result(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert syrk.is_gram_psd(_valid_gram(), 1e-3, symmetric=True) is True
    assert syrk.is_gram_psd(_planted_non_psd(), 1e-3, symmetric=True) is False


def test_env_unset_cpu_input_stays_on_cpu(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    seen = _record_float32_copy_devices(monkeypatch)
    syrk.is_gram_psd(_valid_gram(), 1e-3, symmetric=True)
    assert seen == ["cpu"]


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@needs_cuda
def test_env_unset_cuda_gram_default_path_unchanged(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    h = _valid_gram().cuda()
    seen = _record_float32_copy_devices(monkeypatch)
    ok = syrk.is_gram_psd(h, 1e-3, symmetric=True)
    assert ok is True
    assert seen == ["cuda"]
    assert h.is_cuda


@needs_cuda
@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_env_set_cuda_gram_moves_to_cpu(monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    good = _valid_gram().cuda()
    bad = _planted_non_psd().cuda()
    seen = _record_float32_copy_devices(monkeypatch)
    assert syrk.is_gram_psd(good, 1e-3, symmetric=True) is True
    assert syrk.is_gram_psd(bad, 1e-3, symmetric=True) is False
    assert seen == ["cpu", "cpu"]
    assert good.is_cuda and bad.is_cuda


@needs_cuda
def test_env_other_value_keeps_cuda_default(monkeypatch):
    monkeypatch.setenv(ENV, "0")
    seen = _record_float32_copy_devices(monkeypatch)
    syrk.is_gram_psd(_valid_gram().cuda(), 1e-3, symmetric=True)
    assert seen == ["cuda"]
