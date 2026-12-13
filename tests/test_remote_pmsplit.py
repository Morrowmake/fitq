# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 bot.dev Labs (contributed to FITQ)
"""CPU loopback tests for opt-in remote trellis encoder offload (fitq.convert.enc.remote_pmsplit).

Verifies protocol framing (opcodes S and F, pipelined and non-pipelined), strict header-bounds
validation before allocation, failed-row zeroing, optional FITQ_REMOTE_TOKEN auth handshake,
default localhost bind, and zero-overhead/no-error local behavior when env vars are unset.
"""
from __future__ import annotations

import inspect
import socket
import struct
import threading

import numpy as np
import pytest
import torch

from fitq.convert.enc import remote_pmsplit as rp
from fitq.format.codes import CodeChoice


def _start_mock_worker(dispatch_fn, auth_token: bytes = b""):
    stop_ev = threading.Event()
    srv, th = rp._create_worker_server("127.0.0.1", 0, dispatch_fn, auth_token=auth_token, stop_event=stop_ev)
    port = srv.getsockname()[1]
    return f"127.0.0.1:{port}", srv, stop_ev, th


def _stop_mock_worker(srv, stop_ev, th):
    stop_ev.set()
    try:
        srv.close()
    except OSError:
        pass
    th.join(timeout=3.0)


def test_default_bind_is_loopback():
    """serve() must default to 127.0.0.1 (never 0.0.0.0 without explicit opt-in)."""
    sig = inspect.signature(rp.serve)
    assert sig.parameters["host"].default == "127.0.0.1"


def test_header_validation_rejects_malformed_and_oversized():
    """Protocol header validation rejects negative, non-finite, and oversized dimensions before allocation."""
    # Valid S header passes
    good_s = (8, 64, 32, 8, 4, 0, 1, 1, 256, 0xFFFFFF, 127.5, 0.01, *([1] * 8))
    assert rp._validate_hdr_s(good_s)[:2] == (8, 64)

    # Negative / zero B, oversized B*n*16, bad geometry/mask/f_bits, FP32-underflow unit all raise ValueError
    with pytest.raises(ValueError):
        rp._validate_hdr_s((-1, 64, 32, 8, 4, 0, 1, 1, 256, 0xFFFFFF, 127.5, 0.01, *([1] * 8)))
    with pytest.raises(ValueError):
        rp._validate_hdr_s((65536, 2048, 32, 8, 4, 0, 1, 1, 256, 0xFFFFFF, 127.5, 0.01, *([1] * 8)))
    with pytest.raises(ValueError):
        rp._validate_hdr_s((8, 64, 32, 8, 4, 0, 1, 1, 256, 0xFFFFFF, 127.5, float("nan"), *([1] * 8)))
    with pytest.raises(ValueError):
        rp._validate_hdr_s((8, 64, 32, 8, 4, 0, 1, 1, 256, 0xFFFFFF, 127.5, 1e-40, *([1] * 8)))
    with pytest.raises(ValueError):
        rp._validate_hdr_s((8, 64, 24, 8, 4, 1, 1, 1, 256, 0xFFFF, 127.5, 0.01, *([1] * 8)))
    with pytest.raises(ValueError):
        rp._validate_hdr_s((8, 64, 32, 8, 7, 0, 1, 1, 256, 0xFFFFFF, 127.5, 0.01, *([1] * 8)))
    with pytest.raises(ValueError):
        rp._validate_hdr_s((8, 64, 32, 8, 4, 0, 1, 1, 256, 0xFFFF, 127.5, 0.01, *([1] * 8)))
    with pytest.raises(ValueError):
        rp._validate_hdr_s((8192, 64, 32, 8, 4, 0, 1, 1, 2048, 0xFFFFFF, 127.5, 0.01, *([1] * 8)))

    # F header rejects unknown flags, bad fv_len, mismatched masks, and widened n <= 1 + J
    good_f = (
        8, 64, 32, 12, 128, 0, 0, (1 | (6 << 8)),
        1, 2, 3, 4, 5, 6, 5, 0xFFFFF, 0xFFFFFFFF, 127.5, 0.01, *([0] * 8),
    )
    assert rp._validate_hdr_f(good_f)[:2] == (8, 64)
    with pytest.raises(ValueError):
        bad_flags = list(good_f)
        bad_flags[7] = 0x10000
        rp._validate_hdr_f(tuple(bad_flags))
    with pytest.raises(ValueError):
        bad_fv = list(good_f)
        bad_fv[7] = 1 | (9 << 8)
        rp._validate_hdr_f(tuple(bad_fv))
    with pytest.raises(ValueError):
        bad_mask = list(good_f)
        bad_mask[15] = 0xFFFF
        rp._validate_hdr_f(tuple(bad_mask))
    with pytest.raises(ValueError):
        bad_widen = list(good_f)
        bad_widen[1] = 2
        bad_widen[7] = 1 | 2 | (6 << 8)
        rp._validate_hdr_f(tuple(bad_widen))

    # _safe_backtrack_worker skips failed rows so out-of-range parent entries are never indexed
    gl = torch.zeros((2, 4, 4), dtype=torch.int32)
    gp = torch.zeros((2, 4, 4), dtype=torch.int16)
    gp[0, :, :] = 999  # OOB parent index on failed row 0
    st = rp._safe_backtrack_worker(gl, gp, torch.empty(0, dtype=torch.int32), torch.tensor([-1, 0], dtype=torch.int32), 4, 12, 0xFFFFF, 0xFFFFFFFF)
    assert st.shape == (2, 4) and bool((st[0] == 0).all())


def test_loopback_framing_split_fast32_pipelined_and_failed_row_zeroing(monkeypatch):
    """End-to-end TCP loopback tests for opcodes S and F, pipelining, and zeroing of failed rows."""
    monkeypatch.delenv("FITQ_REMOTE_TOKEN", raising=False)
    received: list[tuple[bytes, int, int]] = []

    def _dispatch(op: bytes, parsed: tuple, x_bytes: bytearray):
        B, n = parsed[0], parsed[1]
        received.append((op, B, n))
        X = np.frombuffer(x_bytes, dtype=np.float32).reshape(B, n, 4)
        st = torch.full((B, n), 12345, dtype=torch.int64)
        # Mark row 0 as a simulated kernel failure with non-zero states to confirm server zeroes it
        s1 = torch.zeros(B, dtype=torch.int32)
        s2 = torch.zeros(B, dtype=torch.int32)
        if B >= 2 and float(X[0, 0, 0]) < -999.0:
            s1[0] = -100001
        return st, s1, s2

    addr, srv, stop_ev, th = _start_mock_worker(_dispatch)
    try:
        cli = rp._Client(addr)
        pm_s = CodeChoice("t4", snapshot="1.0").pm
        pm_f = CodeChoice("t3", snapshot="1.0").pm

        # Opcode S (non-pipelined) with row 0 planted failure -> row 0 states must be zeroed
        X_s = torch.ones((4, 64, 4), dtype=torch.float32)
        X_s[0, 0, 0] = -1000.0
        st, s1, s2, dt = cli.submit_split(X_s, pm_s, K=256).result(timeout=10.0)
        assert dt > 0.0
        assert int(s1[0]) == -100001 and int(s1[1]) == 0
        assert bool((st[0] == 0).all()), "failed row states must be zeroed before serialization"
        assert bool((st[1:] == 12345).all())

        # Opcode F (pipelined across 3 chunks of size 2)
        cli.pipe_chunk = 2
        X_f = torch.zeros((6, 64, 4), dtype=torch.float32)
        st_f, s1_f, s2_f, dt_f = cli.submit_fast32(X_f, pm_f, K=128).result(timeout=10.0)
        assert dt_f > 0.0
        assert st_f.shape == (6, 64) and bool((st_f == 12345).all())
        assert bool((s1_f == 0).all()) and bool((s2_f == 0).all())
        assert [r for r in received if r[0] == rp._OP_FAST32] == [(rp._OP_FAST32, 2, 64)] * 3
    finally:
        cli._close_sock()
        _stop_mock_worker(srv, stop_ev, th)


def test_loopback_shared_secret_auth(monkeypatch):
    """FITQ_REMOTE_TOKEN enforces shared-secret auth and rejects mismatched/missing clients."""
    def _dispatch(op: bytes, parsed: tuple, x_bytes: bytearray):
        B, n = parsed[0], parsed[1]
        return (
            torch.full((B, n), 7, dtype=torch.int64),
            torch.zeros(B, dtype=torch.int32),
            torch.zeros(B, dtype=torch.int32),
        )

    addr, srv, stop_ev, th = _start_mock_worker(_dispatch, auth_token=b"test-lan-secret")
    try:
        pm_s = CodeChoice("t4", snapshot="1.0").pm
        X = torch.zeros((2, 64, 4), dtype=torch.float32)

        # Wrong token -> rejected and returns None (local fallback)
        monkeypatch.setenv("FITQ_REMOTE_TOKEN", "wrong-secret")
        bad_cli = rp._Client(addr)
        assert bad_cli.submit_split(X, pm_s, K=256).result(timeout=10.0) is None
        bad_cli._close_sock()

        # Correct token -> succeeds
        monkeypatch.setenv("FITQ_REMOTE_TOKEN", "test-lan-secret")
        good_cli = rp._Client(addr)
        res = good_cli.submit_split(X, pm_s, K=256).result(timeout=10.0)
        assert res is not None and bool((res[0] == 7).all())
        good_cli._close_sock()
    finally:
        _stop_mock_worker(srv, stop_ev, th)


def test_worker_closes_on_oversized_header():
    """Sending an oversized header causes the worker to reject and close without allocating."""
    called = []

    def _dispatch(op: bytes, parsed: tuple, x_bytes: bytearray):
        called.append(op)
        return torch.zeros((1, 2), dtype=torch.int64), torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)

    addr, srv, stop_ev, th = _start_mock_worker(_dispatch)
    host, port_s = addr.rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port_s)), timeout=5.0) as s:
            bad_hdr = struct.pack(
                rp._HDR_S_FMT, 65536, 2048, 32, 8, 4, 0, 1, 1, 256, 0xFFFFFF, 127.5, 0.01, *([0] * 8)
            )
            s.sendall(rp._OP_SPLIT + bad_hdr)
            assert s.recv(16) == b""
        assert called == []
    finally:
        _stop_mock_worker(srv, stop_ev, th)


def test_pmvit_encode_and_decode_works_when_remote_disabled(monkeypatch):
    """Regression test: pmvit.encode_and_decode has no NameError when remote env vars are unset."""
    monkeypatch.delenv("FITQ_REMOTE_CONF", raising=False)
    monkeypatch.delenv("FITQ_REMOTE_PMSPLIT", raising=False)
    pm = CodeChoice("t4", snapshot="1.0").pm

    # Verify _remote_eligible returns False cleanly without raising NameError on os
    X = torch.zeros((4, 64, 4), dtype=torch.float32)
    assert pm._remote_eligible(X, 256) is False
    assert pm.ldlq_fused_ok(torch.zeros((64, 16), dtype=torch.float32), 256) is False
