# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 0xSandberg
"""FITQ_READ_THREADS knob: reader-pool width is host-tunable; unset/invalid keeps stock byte-for-byte."""
import numpy as np
import pytest
import torch

from fitq.convert.runtime import streamio


@pytest.fixture()
def stream_file(tmp_path):
    """Raw stream file of shape [N, S, D] float32 (RowReader preads row-major rows, no header)."""
    n, s, d = 12, 4, 8
    rows = torch.arange(n * s * d, dtype=torch.float32).reshape(n, s, d)
    p = tmp_path / "s.bin"
    p.write_bytes(rows.contiguous().numpy().tobytes())
    return p, rows


def test_default_is_stock(monkeypatch):
    monkeypatch.delenv("FITQ_READ_THREADS", raising=False)
    assert streamio._read_threads() == streamio.READ_THREADS == 8


@pytest.mark.parametrize("raw", ["0", "-2", "abc", "", "  "])
def test_invalid_falls_back_to_stock(monkeypatch, raw):
    monkeypatch.setenv("FITQ_READ_THREADS", raw)
    assert streamio._read_threads() == streamio.READ_THREADS


@pytest.mark.parametrize("raw, want", [("1", 1), ("2", 2), ("16", 16)])
def test_env_overrides(monkeypatch, raw, want):
    monkeypatch.setenv("FITQ_READ_THREADS", raw)
    assert streamio._read_threads() == want


def test_rowreader_pool_uses_knob(monkeypatch, stream_file):
    p, _ = stream_file
    monkeypatch.delenv("FITQ_READ_THREADS", raising=False)
    with streamio.RowReader(str(p), (12, 4, 8), torch.float32, 4, "cpu") as r:
        assert r.pool._max_workers == streamio.READ_THREADS
    monkeypatch.setenv("FITQ_READ_THREADS", "2")
    with streamio.RowReader(str(p), (12, 4, 8), torch.float32, 4, "cpu") as r:
        assert r.pool._max_workers == 2


def test_read_bytes_identical_across_widths(monkeypatch, stream_file):
    """Bit-identity: the row bytes a consumer sees do not depend on FITQ_READ_THREADS."""
    p, rows = stream_file

    def read_all(width_env):
        monkeypatch.setenv("FITQ_READ_THREADS", width_env)
        got = []
        with streamio.RowReader(str(p), (12, 4, 8), torch.float32, 4, "cpu") as r:
            for i0, i1, x, h in r:
                got.append(x.clone())
        return torch.cat(got)

    stock = read_all("8")
    narrow = read_all("1")
    assert stock.shape == rows.shape
    assert torch.equal(stock, rows)
    assert torch.equal(narrow, stock)


def _spy_pools(monkeypatch, *modules):
    """Record the width of every named thread pool the given modules create."""
    widths = {}
    for mod in modules:
        real = mod.ThreadPoolExecutor

        def make(max_workers=None, thread_name_prefix="", _real=real, **kw):
            widths[thread_name_prefix] = max_workers
            return _real(max_workers=max_workers, thread_name_prefix=thread_name_prefix, **kw)

        monkeypatch.setattr(mod, "ThreadPoolExecutor", make)
    return widths


@pytest.mark.parametrize("raw, want", [(None, 2), ("abc", 2), ("6", 6)])
def test_sensitivity_layer_reads_use_knob(monkeypatch, tmp_path, raw, want):
    """The sensitivity stage reads layers with 2 threads, or as many as FITQ_READ_THREADS says."""
    from fitq.budget import fisher_sens
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    model = _make_tiny_qwen35_moe_dir(tmp_path / "model", D=64, V=128, E=8)
    calib = _make_calib_dir(tmp_path / "calib", n_rows=2, seq_len=16, vocab=128)
    monkeypatch.delenv("FITQ_READ_THREADS", raising=False)
    if raw is not None:
        monkeypatch.setenv("FITQ_READ_THREADS", raw)
    widths = _spy_pools(monkeypatch, fisher_sens)
    fisher_sens.run_fisher_sensitivity(
        model, calib, tmp_path / "out", device="cpu", max_rows=2, max_tokens=16, n_probes=1, seed=7)
    assert widths["fsens-rd"] == want


@pytest.mark.parametrize("raw, want", [(None, 4), ("abc", 4), ("6", 6)])
def test_hout_layer_reads_use_knob(monkeypatch, tmp_path, raw, want):
    """The H_out stage reads layers with 4 threads, or as many as FITQ_READ_THREADS says."""
    from fitq.convert import hout, runner
    from tests.test_hout_no_mtp import _TinyMtpArch

    monkeypatch.setattr(hout, "code_sha256", lambda _st: "test_sha")
    monkeypatch.setattr(hout, "converter_commit", lambda: "test_commit")
    monkeypatch.delenv("FITQ_READ_THREADS", raising=False)
    if raw is not None:
        monkeypatch.setenv("FITQ_READ_THREADS", raw)
    widths = _spy_pools(monkeypatch, runner)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]])
    hout.build(_TinyMtpArch(), ids, tmp_path / "out", text={"text_id": "t0", "ids_sha256": "abc", "rows": 2},
               experts="off", sums="ieee", include_mtp=False, log=lambda _: None)
    assert widths["hout-layer-read-ck"] == want
