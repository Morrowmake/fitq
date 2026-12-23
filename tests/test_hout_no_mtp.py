# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit, 0-bit trunk parity, crash-resume guard, and wave-plumbing tests for hout --no-mtp."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from fitq.convert import hout
from fitq.convert.hout_waves import build_hout_waves_plan
from fitq.convert.sources import HoutSource, InputError
from fitq.quantize import _hout_cmd


class _TinyLayer(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(d) * 0.5)

    def forward(self, x):
        return x + self.proj(x)


class _TinyMtpArch:
    """Minimal synthetic architecture with an MTP block that records whether build_mtp() was called."""

    def __init__(self, d: int = 16, v: int = 32, n_layers: int = 2):
        self.model_type = "tiny_mtp"
        self.n_layers = n_layers
        self.W = d
        self.D = d
        self.dev = "cpu"
        self.dtype = torch.float32
        self.moe = False
        self.has_mtp = True
        self.mtp_calls = 0
        self.st = SimpleNamespace(
            name="tiny",
            code_path="tiny",
            caps=SimpleNamespace(has_ple=False),
            arch={},
            layer_prefix=lambda l: f"layers.{l}.",
            checkpoint_local=lambda loc: loc,
        )
        g = torch.Generator().manual_seed(7)
        self._emb = torch.randn(v, d, generator=g) * 0.2
        self._head = torch.randn(v, d, generator=g) * 0.2
        self._layers = [_TinyLayer(d) for _ in range(n_layers)]
        self._mtp = _TinyLayer(d)

    def identity(self):
        return {"model_type": self.model_type, "n_layers": self.n_layers, "mtp": True, "config": {}}

    def embed(self, ids):
        return self._emb[ids]

    def final(self, x):
        return x

    def head_weight(self):
        return self._head

    def logits(self, x, W):
        return x @ W.t()

    def read_layer(self, l, pool=None):
        return {"l": l}

    def build_layer(self, l, raw=None):
        return self._layers[l]

    def run_layer(self, layer, l, x, ids, **kw):
        return layer(x)

    def experts(self, block):
        return None

    def linear_names(self, block):
        return {"proj": block.proj}

    def ple_cache(self, layers, *ids_list, max_bytes=None):
        import contextlib
        return contextlib.nullcontext()

    def build_mtp(self):
        self.mtp_calls += 1
        return self._mtp

    def mtp_layer(self, m):
        return m

    def mtp_input(self, h):
        return h

    def run_mtp(self, m, x, ids):
        return m(x[:, :-1])


def test_hout_build_no_mtp_skips_mtp_and_matches_trunk_bit_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(hout, "code_sha256", lambda _st: "test_sha")
    monkeypatch.setattr(hout, "converter_commit", lambda: "test_commit")

    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]], dtype=torch.int64)
    text = {"text_id": "t0", "ids_sha256": "abc", "rows": 2}

    arch_with = _TinyMtpArch()
    out_with = tmp_path / "with_mtp"
    hout.build(arch_with, ids, out_with, seed=0, text=text, experts="off", sums="ieee", include_mtp=True, log=lambda _: None)
    assert arch_with.mtp_calls == 1
    assert (out_with / "mtp.pt").is_file()

    arch_no = _TinyMtpArch()
    out_no = tmp_path / "no_mtp"
    hout.build(arch_no, ids, out_no, seed=0, text=text, experts="off", sums="ieee", include_mtp=False, log=lambda _: None)
    assert arch_no.mtp_calls == 0
    assert not (out_no / "mtp.pt").exists()

    # Every trunk layer H_out must be 0-bit identical!
    for l in range(arch_with.n_layers):
        d_with = torch.load(out_with / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)
        d_no = torch.load(out_no / f"layer{l:03d}.pt", map_location="cpu", weights_only=False)
        assert sorted(d_with.keys()) == sorted(d_no.keys())
        for k in d_with:
            if torch.is_tensor(d_with[k]):
                assert torch.equal(d_with[k], d_no[k])

    # Planted fault control: HoutSource with need_mtp=True MUST refuse a --no-mtp hout dir!
    hsrc = HoutSource(out_no, legacy=False)
    hsrc.verify_available([0, 1], need_mtp=False)
    with pytest.raises(InputError, match="mtp.pt missing"):
        hsrc.verify_available([0, 1], need_mtp=True)

    # Resume guard: re-invoking build with mismatched include_mtp=True on a --no-mtp dir MUST refuse!
    with pytest.raises(hout.HoutError, match="with MTP"):
        hout.build(arch_no, ids, out_no, seed=0, text=text, experts="off", sums="ieee", include_mtp=True, log=lambda _: None)


def test_hout_waves_and_cmd_propagate_no_mtp(tmp_path):
    cmd = _hout_cmd(tmp_path / "m", tmp_path / "t", tmp_path / "o", "cuda:0", 4, "auto", 64, None, no_mtp=True)
    assert "--no-mtp" in cmd
    cmd_default = _hout_cmd(tmp_path / "m", tmp_path / "t", tmp_path / "o", "cuda:0", 4, "auto", 64, None)
    assert "--no-mtp" not in cmd_default

    plan = build_hout_waves_plan(
        work_dir=tmp_path, hout_dir=tmp_path / "hout", model_dir=tmp_path / "m",
        effective_text_dir=tmp_path / "t", gpus=["0", "1"], stage_device="cuda:0",
        threads=4, hout_row_chunk="auto", hout_rows=64, n_est_rows=64, n_apps=4,
        seq_len=512, hidden_size=256, hc_mult=1, is_looped=False, model_settings=None,
        no_mtp=True, hout_cmd_fn=_hout_cmd, free_disk_bytes_fn=lambda _p: 500 << 30,
    )
    assert plan is not None
    assert plan["wave_plan_params"]["no_mtp"] is True
    assert all("--no-mtp" in sh["argv"] for sh in plan["shards"])
