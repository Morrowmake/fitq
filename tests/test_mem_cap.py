# SPDX-License-Identifier: Apache-2.0
"""compat.mem_get_info: whole-card numbers without a cap, the capped budget with set_per_process_memory_fraction."""
from __future__ import annotations

import pytest
import torch

from fitq.convert.runtime import compat

GIB = 1 << 30


@pytest.fixture
def card(monkeypatch):
    st = {"free": 15 * GIB, "total": 16 * GIB, "frac": 1.0, "reserved": 0}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (st["free"], st["total"]))

    def _strict_frac(d=None):
        if isinstance(d, torch.device) and d.index is None:
            raise ValueError(f"Expected a torch.device with a specified index or an integer, but got:{d}")
        return st["frac"]

    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", _strict_frac)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: st["reserved"])
    monkeypatch.setattr(compat, "_amdgpu_card_free", lambda d, hip_total=None: st.get("card_free"))
    return st


def test_no_cap_is_unchanged(card):
    assert compat.mem_get_info("cuda:0") == (15 * GIB, 16 * GIB)


def test_indexless_cuda_device_resolves_current_index(card):
    card.update(frac=0.85, reserved=2 * GIB)
    expected = (int(16 * GIB * 0.85) - 2 * GIB, int(16 * GIB * 0.85))
    assert compat.mem_get_info("cuda") == expected
    assert compat.mem_get_info(torch.device("cuda")) == expected
    assert compat.mem_get_info(None) == expected
    assert compat.mem_get_info(0) == expected


def test_cap_limits_free_and_total(card):
    card.update(frac=0.85, reserved=2 * GIB)        # 85% memory-fraction cap with 2 GiB already reserved by PyTorch
    free, total = compat.mem_get_info("cuda:0")
    assert total == int(16 * GIB * 0.85)
    assert free == int(16 * GIB * 0.85) - 2 * GIB  # 11.6 GiB, not the card's 15 GiB


def test_cap_never_reports_more_than_the_card(card):
    card.update(frac=0.9, free=3 * GIB)             # other programs hold most of the card
    assert compat.mem_get_info("cuda:0")[0] == 3 * GIB


def test_cap_exhausted_is_zero(card):
    card.update(frac=0.5, reserved=9 * GIB)
    assert compat.mem_get_info("cuda:0")[0] == 0


def test_rocm_counts_other_programs(card):
    # hipMemGetInfo reported 15.77 of 15.98 GiB free with the desktop on the card; the driver said ~13.7
    card.update(free=15 * GIB, card_free=13 * GIB)
    assert compat.mem_get_info("cuda:0") == (13 * GIB, 16 * GIB)
    card.update(frac=0.85, reserved=0)
    assert compat.mem_get_info("cuda:0")[0] == 13 * GIB


def test_card_free_is_none_off_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    assert compat._amdgpu_card_free(torch.device("cuda", 0)) is None


def test_cpu_only_torch_assertion_error_falls_back_cleanly(monkeypatch):
    """CPU-only PyTorch wheels raise AssertionError from CUDA _lazy_init(); compat.mem_get_info handles it."""
    def _not_compiled(_d=None):
        raise AssertionError("Torch not compiled with CUDA enabled")

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (15 * GIB, 16 * GIB))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", _not_compiled)
    monkeypatch.setattr(compat, "_amdgpu_card_free", lambda d, hip_total=None: None)
    assert compat.mem_get_info("cuda:0") == (15 * GIB, 16 * GIB)

    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _not_compiled)
    assert compat._amdgpu_card_free(torch.device("cuda", 0)) is None
