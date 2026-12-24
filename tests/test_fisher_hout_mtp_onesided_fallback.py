# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for fused fisher_hutchinson H_out MTP one-sided fallback (lead + worker paths)."""
from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fitq.convert import driver_workers as dw
from fitq.convert.cli_args import _mtp_ctx
from fitq.convert.layer import LayerCtx, StatsError, _classify_dense_linear
from fitq.convert.sources import HoutSource, InputError


def _fake_hsrc(manifest: dict | None, tmp_path: Path) -> HoutSource:
    h = object.__new__(HoutSource)
    h.root = tmp_path
    h.legacy = False
    h.manifest = manifest
    h.read = {}
    return h


def _fake_ctx() -> LayerCtx:
    return LayerCtx(
        choice="fq2p5",
        rots=None,
        device="cpu",
        settings=SimpleNamespace(linear_role=lambda _n, _l=None: "mlp"),
        onesided=(),
        twosided=True,
        dense_twosided=True,
        experts_twosided=True,
    )


def test_fisher_hout_no_mtp_detection_and_planted_fault(tmp_path: Path) -> None:
    # Fused fisher_hutchinson manifest without mtp.pt -> True.
    fh = _fake_hsrc(
        {"estimator": "fisher_hutchinson", "labels": {"layers": 40}, "files": {"layer000.pt": "abc"}},
        tmp_path,
    )
    assert fh.fisher_hout_no_mtp() is True

    # Fused fisher_hutchinson WITH mtp.pt -> False (use mtp.pt normally!).
    fh_with = _fake_hsrc(
        {
            "estimator": "fisher_hutchinson",
            "labels": {"layers": 40, "mtp": "mtp.pt"},
            "files": {"layer000.pt": "abc", "mtp.pt": "def"},
        },
        tmp_path,
    )
    assert fh_with.fisher_hout_no_mtp() is False

    # Planted-fault control: standard non-fisher H_out missing mtp.pt MUST still return False and raise InputError!
    std = _fake_hsrc(
        {"estimator": "exact_hout", "labels": {"layers": 40}, "files": {"layer000.pt": "abc"}},
        tmp_path,
    )
    assert std.fisher_hout_no_mtp() is False
    with pytest.raises(InputError, match="mtp.pt missing"):
        std.mtp()


def test_mtp_ctx_and_lead_dense_classification_onesided_vs_planted_fault() -> None:
    base = _fake_ctx()
    a = SimpleNamespace(moe_experts="twosided", rounding="twosided")

    ctx_two = _mtp_ctx(base, "fq6", a, force_onesided=False)
    assert ctx_two.choice == "fq6"
    assert (ctx_two.twosided, ctx_two.dense_twosided, ctx_two.experts_twosided) == (True, True, True)

    ctx_one = _mtp_ctx(base, "fq6", a, force_onesided=True)
    assert ctx_one.choice == "fq6"
    assert (ctx_one.twosided, ctx_one.dense_twosided, ctx_one.experts_twosided) == (False, False, False)

    # Lead path: _classify_dense_linear for mtp.fc_embedding with hout=None succeeds when force_onesided=True...
    mod = torch.nn.Module()
    mod.fc_embedding = torch.nn.Linear(16, 16, bias=False)
    hres = {"leader": {"fc_embedding": "fc_embedding"}, "H": {"fc_embedding": torch.eye(16)}}
    _unit, entry, _pstat = _classify_dense_linear(
        mod, "fc_embedding", -1, "mtp.", "MTP", hres, None, ctx_one, 1024, lambda n: n, lambda _m: None,
    )
    assert entry is not None and entry["two"] is False

    # ...and raises StatsError when force_onesided=False (planted fault: missing H_out under two-sided!).
    with pytest.raises(StatsError, match="no output statistics for fc_embedding"):
        _classify_dense_linear(
            mod, "fc_embedding", -1, "mtp.", "MTP", hres, None, ctx_two, 1024, lambda n: n, lambda _m: None,
        )


def test_worker_work_layer_mtp_uses_onesided_fallback_for_fisher_hout_and_refuses_standard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker work_layer('MTP') skips hsrc.mtp() and rounds one-sided for fisher_hutchinson without mtp.pt,
    while loudly raising InputError for standard H_out missing mtp.pt."""
    work = tmp_path / "work"
    capd = tmp_path / "cap"
    (work / "layers").mkdir(parents=True)
    capd.mkdir(parents=True)
    (capd / "MTP.calls.pt").write_bytes(b"stub")

    class _FakeStore:
        def __init__(self, name, lead=False, part_saver=None):
            self.dir = work / "layers" / f"{name}.parts"
            self.dir.mkdir(parents=True, exist_ok=True)

        def claim(self, _k):
            return True

    class _FakeClock:
        def phase(self, _name):
            return contextlib.nullcontext()

    fake_ex = SimpleNamespace(gate_up_proj=torch.zeros(4, 16, 8))
    fake_arch = SimpleNamespace(
        moe=True,
        tc={"num_experts": 4},
        mtp_records=(-1, "layers.0."),
        build_mtp=lambda: object(),
        mtp_layer=lambda blk: blk,
        experts=lambda _blk: fake_ex,
    )
    fake_st = SimpleNamespace(
        value=lambda tc, k: tc[k],
        drafting={"prefix": "mtp."},
        experts_module="mlp.experts",
    )

    def _make_worker(hsrc: HoutSource):
        w = object.__new__(dw.WorkerCoordinator)
        w.work = work
        w.capd = capd
        w.arch = fake_arch
        w.st = fake_st
        w.ctx = _fake_ctx()
        w.mtp_choice = "fq6"
        w.a = SimpleNamespace(tap_chunk=4, expert_chunk=4, moe_experts="twosided", rounding="twosided", record_to=None)
        w.hsrc = hsrc
        w.sig = "sig_test"
        w.dev = "cpu"
        w.clock = _FakeClock()
        w.log = lambda _m: None
        w.shared_store_cls = _FakeStore
        w.lead_gate_fn = None
        w._part_saver = None
        w.poll_part_errors = lambda: None
        w.clear_layer = lambda: None
        return w

    captured: list[tuple[object, LayerCtx]] = []
    monkeypatch.setattr(dw, "load_calls", lambda _p: [("call0",)])
    monkeypatch.setattr(dw, "plan_expert_tap_chunks", lambda E, tc, ec, ctx, pfx, em: [(0, E, ["e0000"])])
    monkeypatch.setattr(dw, "is_claimable", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        dw,
        "round_experts",
        lambda exb, l, pfx, rk, kp, calls, hx, ctx, log, **kw: (captured.append((hx, ctx)), ([], {}, None))[1],
    )

    # 1. Fused fisher_hutchinson H_out without mtp.pt -> succeeds, hx=None, one-sided LayerCtx!
    fh = _fake_hsrc(
        {"estimator": "fisher_hutchinson", "labels": {"layers": 40}, "files": {"layer000.pt": "abc"}},
        tmp_path,
    )
    w_fh = _make_worker(fh)
    assert w_fh.work_layer("MTP") is True
    assert len(captured) == 1
    hx_got, ctx_got = captured[0]
    assert hx_got is None
    assert (ctx_got.twosided, ctx_got.dense_twosided, ctx_got.experts_twosided) == (False, False, False)

    # 2. Planted-fault control: standard non-fisher H_out missing mtp.pt -> MUST raise InputError!
    std = _fake_hsrc(
        {"estimator": "exact_hout", "labels": {"layers": 40}, "files": {"layer000.pt": "abc"}},
        tmp_path,
    )
    w_std = _make_worker(std)
    with pytest.raises(InputError, match="mtp.pt missing"):
        w_std.work_layer("MTP")
