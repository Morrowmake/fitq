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
