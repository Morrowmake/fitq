# SPDX-License-Identifier: Apache-2.0
"""Tests that ``_apply_hx_layer`` safely detaches read-only (PROT_READ) mmap-backed CPU parameters."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from fitq.eval_weights import _apply_hx_layer
from fitq.format.hadamard import RHT


def _ro_mmap_bf16(path: Path, data: torch.Tensor) -> torch.Tensor:
    """Write ``data`` (bfloat16) to ``path`` and return a PROT_READ mmap-backed BF16 CPU tensor."""
    raw_u16 = data.detach().cpu().contiguous().view(torch.uint16).numpy()
    raw_u16.tofile(path)
    mm = np.memmap(path, dtype=np.uint16, mode="r", shape=raw_u16.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.from_numpy(mm).view(torch.bfloat16)


class _DummyExperts(nn.Module):
    def __init__(self, gu: torch.Tensor, dn: torch.Tensor):
        super().__init__()
        self.gate_up_proj = nn.Parameter(gu, requires_grad=False)
        self.down_proj = nn.Parameter(dn, requires_grad=False)

    def forward(self, x, *args, **kwargs):
        return x


class _DummyLayer(nn.Module):
    def __init__(self, w_rot: torch.Tensor, w_plain: torch.Tensor, gu: torch.Tensor, dn: torch.Tensor):
        super().__init__()
        self.proj_rot = nn.Linear(w_rot.shape[1], w_rot.shape[0], bias=False, dtype=torch.bfloat16)
        self.proj_plain = nn.Linear(w_plain.shape[1], w_plain.shape[0], bias=False, dtype=torch.bfloat16)
        self.proj_rot.weight = nn.Parameter(w_rot, requires_grad=False)
        self.proj_plain.weight = nn.Parameter(w_plain, requires_grad=False)
        self.experts = _DummyExperts(gu, dn)


class _StubArch:
    def __init__(self):
        self.dev = torch.device("cpu")
        self.st = types.SimpleNamespace(
            arch={"checkpoint_renames": {}},
            tp_sharding=None,
        )

    def experts(self, layer):
        return layer.experts


class _StubHx:
    """Minimal HxFile stand-in exposing rotated/plain weights and routed experts for ``_apply_hx_layer``."""

    def __init__(self, entries: dict[str, dict], weights_fp32: dict[str, torch.Tensor], signs: dict[str, torch.Tensor], ex_map: dict):
        self._entries = entries
        self._weights = weights_fp32
        self._signs = signs
        self._experts = {0: ex_map}
        self.device = torch.device("cpu")

    def entry(self, name: str) -> dict:
        return self._entries[name]

    def signs(self, key: str) -> torch.Tensor:
        return self._signs[key]

    def rotated(self, name: str, device=None) -> torch.Tensor:
        return self._weights[name].to(device=device or self.device, dtype=torch.float32)

    def weight(self, name: str) -> torch.Tensor:
        return self._weights[name].to(device=self.device, dtype=torch.float32)


def _make_stub_hx(D: int, I: int, E_map: int, *, activation_rot: int = 16):
    torch.manual_seed(123)
    signs = {
        "s_d": (RHT(D, seed=1, max_block=activation_rot).signs < 0).to(torch.uint8),
        "s_i": (RHT(I, seed=2, max_block=activation_rot).signs < 0).to(torch.uint8),
    }
    entries: dict[str, dict] = {
        "L0.proj_rot.weight": {"kind": "plain8", "role": "attn", "shape": [D, D], "rot_in": activation_rot, "rot_out": 1, "sign_in": "s_d"},
        "L0.proj_plain.weight": {"kind": "exact", "role": "attn", "shape": [D, D], "rot_in": 1, "rot_out": 1},
    }
    weights: dict[str, torch.Tensor] = {
        "L0.proj_rot.weight": torch.randn(D, D, dtype=torch.float32),
        "L0.proj_plain.weight": torch.randn(D, D, dtype=torch.float32),
    }
    ex_map: dict[int, dict[str, str]] = {}
    for e in range(E_map):
        gu_name = f"L0.experts.{e}.gate_up"
        dn_name = f"L0.experts.{e}.down"
        entries[gu_name] = {"kind": "plain8", "role": "experts", "shape": [2 * I, D], "rot_in": activation_rot, "rot_out": 1, "sign_in": "s_d"}
        entries[dn_name] = {"kind": "plain8", "role": "experts", "shape": [D, I], "rot_in": activation_rot, "rot_out": 1, "sign_in": "s_i"}
        weights[gu_name] = torch.randn(2 * I, D, dtype=torch.float32)
        weights[dn_name] = torch.randn(D, I, dtype=torch.float32)
        ex_map[e] = {"gate_up": gu_name, "down": dn_name}
    lin_names = {
        (0, "proj_rot"): "L0.proj_rot.weight",
        (0, "proj_plain"): "L0.proj_plain.weight",
    }
    return _StubHx(entries, weights, signs, ex_map), lin_names


@pytest.mark.parametrize("activation", ["a8", "a16"])
@pytest.mark.parametrize("transposed_experts", [False, True])
def test_apply_hx_layer_detaches_readonly_mmap_cpu_params(tmp_path: Path, activation: str, transposed_experts: bool):
    """_apply_hx_layer must not SIGSEGV on PROT_READ mmap CPU tensors and must match writable-copy parity bit-for-bit."""
    D, I, E = 32, 16, 4
    torch.manual_seed(7)
    orig_rot = torch.randn(D, D, dtype=torch.bfloat16)
    orig_plain = torch.randn(D, D, dtype=torch.bfloat16)
    orig_gu = torch.randn(E, 2 * I, D, dtype=torch.bfloat16)
    orig_dn = torch.randn(E, D, I, dtype=torch.bfloat16)

    p_rot_f, p_plain_f = tmp_path / "rot.bin", tmp_path / "plain.bin"
    p_gu_f, p_dn_f = tmp_path / "gu.bin", tmp_path / "dn.bin"

    mm_rot = _ro_mmap_bf16(p_rot_f, orig_rot)
    mm_plain = _ro_mmap_bf16(p_plain_f, orig_plain)
    if transposed_experts:
        # Simulate --expert-source mmap preserve_mmap_names non-contiguous transposed views
        mm_gu = _ro_mmap_bf16(p_gu_f, orig_gu.transpose(-2, -1)).transpose(-2, -1)
        mm_dn = _ro_mmap_bf16(p_dn_f, orig_dn.transpose(-2, -1)).transpose(-2, -1)
        assert not mm_gu.is_contiguous() and not mm_dn.is_contiguous()
    else:
        mm_gu = _ro_mmap_bf16(p_gu_f, orig_gu)
        mm_dn = _ro_mmap_bf16(p_dn_f, orig_dn)

    before_bytes = {p: p.read_bytes() for p in (p_rot_f, p_plain_f, p_gu_f, p_dn_f)}

    layer_mm = _DummyLayer(mm_rot, mm_plain, mm_gu, mm_dn)
    layer_ref = _DummyLayer(orig_rot.clone(), orig_plain.clone(), orig_gu.clone(), orig_dn.clone())

    hx, lin_names = _make_stub_hx(D, I, E)
    arch = _StubArch()

    app_mm, a8_mm = _apply_hx_layer(arch, layer_mm, 0, hx, lin_names, activation=activation)
    app_ref, a8_ref = _apply_hx_layer(arch, layer_ref, 0, hx, lin_names, activation=activation)

    assert app_mm == app_ref == 2 + 2 * E
    assert a8_mm == a8_ref
    assert torch.equal(layer_mm.proj_rot.weight.data, layer_ref.proj_rot.weight.data)
    assert torch.equal(layer_mm.proj_plain.weight.data, layer_ref.proj_plain.weight.data)
    assert torch.equal(layer_mm.experts.gate_up_proj.data, layer_ref.experts.gate_up_proj.data)
    assert torch.equal(layer_mm.experts.down_proj.data, layer_ref.experts.down_proj.data)
    assert layer_mm.experts.gate_up_proj.data.is_contiguous()
    assert layer_mm.experts.down_proj.data.is_contiguous()
    # Underlying read-only checkpoint files must remain byte-exact untouched
    for p, raw in before_bytes.items():
        assert p.read_bytes() == raw


def test_apply_hx_layer_partial_experts_preserves_untouched_slices(tmp_path: Path):
    """If ex_map covers fewer experts than p_ex.shape[0], untouched slices stay intact after RO-mmap detachment."""
    D, I, E_total, E_map = 32, 16, 4, 2
    torch.manual_seed(9)
    orig_rot = torch.randn(D, D, dtype=torch.bfloat16)
    orig_plain = torch.randn(D, D, dtype=torch.bfloat16)
    orig_gu = torch.randn(E_total, 2 * I, D, dtype=torch.bfloat16)
    orig_dn = torch.randn(E_total, D, I, dtype=torch.bfloat16)

    mm_gu = _ro_mmap_bf16(tmp_path / "gu_p.bin", orig_gu)
    mm_dn = _ro_mmap_bf16(tmp_path / "dn_p.bin", orig_dn)
    layer = _DummyLayer(orig_rot.clone(), orig_plain.clone(), mm_gu, mm_dn)
    hx, lin_names = _make_stub_hx(D, I, E_map)

    _apply_hx_layer(_StubArch(), layer, 0, hx, lin_names, activation="a16")
    assert torch.equal(layer.experts.gate_up_proj.data[E_map:], orig_gu[E_map:])
    assert torch.equal(layer.experts.down_proj.data[E_map:], orig_dn[E_map:])


@pytest.mark.skipif(os.name != "posix", reason="PROT_READ SIGSEGV planted-fault check requires POSIX mmap")
def test_readonly_mmap_inplace_copy_faults_without_detach(tmp_path: Path):
    """Planted-fault control: writing directly into a PROT_READ np.memmap tensor triggers SIGSEGV (SIGBUS on macOS)."""
    bin_path = tmp_path / "ro_fault.bin"
    np.zeros((2, 16, 16), dtype=np.uint16).tofile(bin_path)
    code = (
        "import warnings, numpy as np, torch\n"
        f"mm = np.memmap({str(bin_path)!r}, dtype=np.uint16, mode='r', shape=(2, 16, 16))\n"
        "with warnings.catch_warnings():\n"
        "    warnings.simplefilter('ignore')\n"
        "    t = torch.from_numpy(mm).view(torch.bfloat16)\n"
        "t[0].copy_(torch.ones(16, 16, dtype=torch.bfloat16))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=30)
    expected = signal.SIGBUS if sys.platform == "darwin" else signal.SIGSEGV
    assert proc.returncode == -expected, f"expected {expected.name} ({-expected}), got {proc.returncode}"
