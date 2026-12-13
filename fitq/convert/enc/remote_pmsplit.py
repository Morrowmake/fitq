# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 bot.dev Labs (contributed to FITQ)
"""Opt-in multi-host stateless TCP trellis encoder offload (pmsplit + pmfast32).

Bit-exact with local FITQ encoders (opcodes b"S" for split-trellis t3p5/t4/t5/t6 and
b"F" for Mode-5 low-bit SyAv t2/t2p5/t3). Supports heterogeneous Apple Silicon MPS
and CUDA workers simultaneously with automatic local fallback on disconnect, timeout,
or non-zero worker status.

Security note: this protocol is intended for trusted LAN / loopback networks only.
The worker binds ``127.0.0.1`` by default; pass ``--host 0.0.0.0`` (or a specific LAN
IP) to accept external connections. Optionally set ``FITQ_REMOTE_TOKEN`` on both
client and worker to require a shared-secret handshake on each connection.

Start a worker on a secondary machine:
  python -m fitq.convert.enc.remote_pmsplit 19840 --host 0.0.0.0

Enable on the primary driver with ``FITQ_REMOTE_CONF=/path/to/workers.conf``
(hot-reloaded every 3s) or ``FITQ_REMOTE_PMSPLIT="192.0.2.10:19840=0.40"``.
Optional environment variables:
  - ``FITQ_REMOTE_FRAC``: default total offload fraction when entries omit ``=frac`` (default ``0.5``).
  - ``FITQ_ADAPTIVE_FRAC=1``: auto-tune worker fractions from measured throughput.
  - ``FITQ_REMOTE_TOKEN``: optional shared-secret handshake token (max 256 UTF-8 bytes).

Example workers.conf lines:
  192.0.2.10:19840=0.40
  192.0.2.11:19840=0.25:maxk=512:nowiden=1:maxlb=12
  192.0.2.12:19840=0.20:pipe=1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hmac
import math
import os
import queue
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

_M32 = 0xFFFFFFFF
_OP_AUTH = b"A"
_OP_SPLIT = b"S"
_OP_FAST32 = b"F"
_AUTH_OK = b"K"
_AUTH_ERR = b"E"

# Protocol safety limits validated before allocating request buffers.
MAX_BATCH = 65536
MAX_STEPS = 2048
MAX_K = 4096
MAX_PAYLOAD_BYTES = 64 << 20
MAX_WORK_ELEMENTS = 512 << 20
MAX_VIT_WORK_ELEMENTS = 32 << 20
MAX_TOKEN_BYTES = 256
RPC_TIMEOUT_S = 120.0
WORKER_IDLE_TIMEOUT_S = 300.0
MAX_WORKER_CONNS = 8

# Op "S": B, n, L, kS_c, f_bits, is_q2, sc, delta, K, maskG, centre, unit, fv[0..7]
_HDR_S_FMT = "<10idd8q"
_HDR_S_SZ = struct.calcsize(_HDR_S_FMT)

# Op "F": B, n, L, kS, K, par0, esh, flags, C0, C1, em, oadd_p, XR, xre, x17, maskG, maskL, centre, unit, fv[0..7]
# flags: bit 0 = free_ok, bit 1 = is_widened, bits 8..15 = len(fv)
_HDR_F_FMT = "<8i9Q2d8q"
_HDR_F_SZ = struct.calcsize(_HDR_F_FMT)


def _recv_exact(sock: socket.socket, n: int, deadline: float | None = None) -> bytearray:
    if n < 0 or n > MAX_PAYLOAD_BYTES:
        raise ValueError(f"invalid frame length: {n}")
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("remote encoder request timed out")
            sock.settimeout(rem)
        r = sock.recv_into(mv[got:], n - got)
        if r == 0:
            raise EOFError("remote encoder worker disconnected")
        got += r
    return buf


def _sendall_deadline(sock: socket.socket, data: bytes | memoryview, deadline: float) -> None:
    mv = memoryview(data).cast("B")
    sent = 0
    total = len(mv)
    while sent < total:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("remote encoder send timed out")
        sock.settimeout(rem)
        n = sock.send(mv[sent:])
        if n <= 0:
            raise EOFError("remote encoder socket closed during send")
        sent += n


def _is_power_of_two_mask(v: int) -> bool:
    return v > 0 and (v & (v + 1)) == 0


def _scale_f32_ok(centre: float, unit: float) -> bool:
    return (
        math.isfinite(centre)
        and abs(centre) < 1e30
        and math.isfinite(unit)
        and (1e-30 < unit < 1e30)
    )


def _validate_hdr_s(vals: tuple) -> tuple[int, int, int, int, int, int, int, int, int, int, float, float, list[int]]:
    B, n, L, kS_c, f_bits, is_q2, sc, delta, K, maskG = (int(v) for v in vals[:10])
    centre, unit = float(vals[10]), float(vals[11])
    fv_list = [int(v) for v in vals[12:20]]
    if not (1 <= B <= MAX_BATCH):
        raise ValueError(f"invalid S batch size B={B}")
    if not (2 <= n <= MAX_STEPS and (n & 1) == 0):
        raise ValueError(f"invalid S steps n={n}")
    if B * n * 16 > MAX_PAYLOAD_BYTES:
        raise ValueError(f"S payload {B * n * 16} exceeds limit {MAX_PAYLOAD_BYTES}")
    if (L, kS_c, is_q2) not in ((24, 6, 1), (32, 8, 0)):
        raise ValueError(f"invalid S geometry L={L} kS_c={kS_c} is_q2={is_q2}")
    if not (1 <= f_bits <= 6 and f_bits <= kS_c) or sc < 0 or delta < 0:
        raise ValueError(f"invalid S code params f_bits={f_bits} sc={sc} delta={delta}")
    if not (1 <= K <= MAX_K):
        raise ValueError(f"invalid S keep K={K}")
    if B * n * K > MAX_WORK_ELEMENTS:
        raise ValueError(f"S workspace B*n*K={B * n * K} exceeds limit {MAX_WORK_ELEMENTS}")
    if maskG != (1 << (L - kS_c)) - 1:
        raise ValueError(f"invalid S maskG={maskG:#x} for L={L} kS_c={kS_c}")
    if not _scale_f32_ok(centre, unit):
        raise ValueError(f"invalid S scale centre={centre} unit={unit}")
    return B, n, L, kS_c, f_bits, is_q2, sc, delta, K, maskG, centre, unit, fv_list


def _validate_hdr_f(vals: tuple):
    B, n, L, kS, K, par0, esh, flags = (int(v) for v in vals[:8])
    C0, C1, em, oadd_p, XR, xre, x17, maskG, maskL = (int(v) for v in vals[8:17])
    centre, unit = float(vals[17]), float(vals[18])
    if (flags & ~0xFF03) != 0:
        raise ValueError(f"invalid F flags={flags:#x}")
    fv_len = (flags >> 8) & 0xFF
    if fv_len > 8:
        raise ValueError(f"invalid F fv_len={fv_len}")
    fv_list = [int(v) for v in vals[19 : 19 + (fv_len or 6)]]
    free_ok = bool(flags & 1)
    is_widened = bool(flags & 2)
    if not (1 <= B <= MAX_BATCH):
        raise ValueError(f"invalid F batch size B={B}")
    if not (2 <= n <= MAX_STEPS and (n & 1) == 0):
        raise ValueError(f"invalid F steps n={n}")
    if B * n * 16 > MAX_PAYLOAD_BYTES:
        raise ValueError(f"F payload {B * n * 16} exceeds limit {MAX_PAYLOAD_BYTES}")
    if not (2 <= L <= 32 and 1 <= kS < L and kS <= 16):
        raise ValueError(f"invalid F geometry L={L} kS={kS}")
    if not (1 <= K <= MAX_K):
        raise ValueError(f"invalid F keep K={K}")
    if B * n * K > MAX_WORK_ELEMENTS:
        raise ValueError(f"F workspace B*n*K={B * n * K} exceeds limit {MAX_WORK_ELEMENTS}")
    if is_widened:
        LG = L - kS
        J = -(-LG // kS)
        if n <= 1 + J:
            raise ValueError(f"invalid F widened steps n={n} for J={J}")
    if par0 not in (0, 1) or not (0 <= esh <= 63):
        raise ValueError(f"invalid F params par0={par0} esh={esh}")
    if maskG != (1 << (L - kS)) - 1 or maskL != (1 << L) - 1:
        raise ValueError(f"invalid F masks maskG={maskG:#x} maskL={maskL:#x} for L={L} kS={kS}")
    if not _scale_f32_ok(centre, unit):
        raise ValueError(f"invalid F scale centre={centre} unit={unit}")
    return (
        B, n, L, kS, K, par0, esh, free_ok, is_widened,
        C0, C1, em, oadd_p, XR, xre, x17, maskG, maskL, centre, unit, fv_list,
    )


def _close_widen_ok(L: int, kS: int, K: int) -> bool:
    LG = L - kS
    LB = LG - kS
    if not (1 <= LB <= 12 and -(-LG // kS) == 2 and LG - 2 * kS <= 0):
        return False
    c1 = min(kS, LB)
    return min(K << kS, 1 << LG) >= (1 << (LB + kS - c1))


def _backtrack_worker(
    gl: torch.Tensor, gp: torch.Tensor, cs: torch.Tensor, n: int, kS: int, maskG: int, maskL: int
) -> torch.Tensor:
    B = gl.shape[0]
    j = torch.zeros(B, dtype=torch.long, device=gl.device)
    ar = torch.arange(B, device=gl.device)
    us = torch.empty(B, n, dtype=torch.long, device=gl.device)
    for t in range(n - 1, -1, -1):
        us[:, t] = gl[ar, t, j].long() & _M32
        j = gp[ar, t, j].long() & 0xFFFF
    g0 = (cs.long() & maskG) if cs.numel() else (us[:, 0] >> kS)
    prev = torch.cat([g0[:, None], us[:, :-1]], 1)
    return ((prev << kS) | (us & ((1 << kS) - 1))) & maskL


def _safe_backtrack_worker(
    gl: torch.Tensor,
    gp: torch.Tensor,
    cs: torch.Tensor,
    status: torch.Tensor,
    n: int,
    kS: int,
    maskG: int,
    maskL: int,
) -> torch.Tensor:
    """Backtrack only status==0 rows so unwritten pm_viterbi parent indices on failed rows are never indexed."""
    ok = status == 0
    if bool(ok.all()):
        return _backtrack_worker(gl, gp, cs, n, kS, maskG, maskL)
    st = torch.zeros((gl.shape[0], n), dtype=torch.int64, device=gl.device)
    if bool(ok.any()):
        ok_idx = ok.nonzero().flatten()
        cs_ok = cs[ok_idx].contiguous() if cs.numel() else cs
        st[ok_idx] = _backtrack_worker(
            gl[ok_idx].contiguous(), gp[ok_idx].contiguous(), cs_ok, n, kS, maskG, maskL
        )
    return st


def _get_auth_token() -> bytes:
    tok = os.environ.get("FITQ_REMOTE_TOKEN", "").encode("utf-8")
    if len(tok) > MAX_TOKEN_BYTES:
        raise ValueError(f"FITQ_REMOTE_TOKEN exceeds {MAX_TOKEN_BYTES} bytes")
    return tok


class _DaemonSingleWorker:
    """Single-worker daemon executor so hung remote sockets never block interpreter exit."""

    def __init__(self, name: str):
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            fut, fn, args = self._q.get()
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn(*args))
                except BaseException as exc:
                    fut.set_exception(exc)

    def submit(self, fn, *args) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._q.put((fut, fn, args))
        return fut


class _Client:
    def __init__(self, addr: str):
        host, port = addr.rsplit(":", 1)
        self.addr = addr
        self.host = host
        self.port = int(port)
        self.sock: socket.socket | None = None
        self.lock = threading.Lock()
        self.pool = _DaemonSingleWorker(f"fitq-remote-{addr}")
        self.backoff_until = 0.0
        self.pipe_chunk = 0

    def _close_sock(self) -> None:
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _connect(self, deadline: float) -> socket.socket:
        if self.sock is None:
            rem = max(0.1, deadline - time.monotonic())
            s = socket.create_connection((self.host, self.port), timeout=rem)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                try:
                    s.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
                except OSError:
                    pass
            tok = _get_auth_token()
            if tok:
                try:
                    _sendall_deadline(s, _OP_AUTH + struct.pack("<H", len(tok)) + tok, deadline)
                    ack = bytes(_recv_exact(s, 1, deadline))
                    if ack != _AUTH_OK:
                        raise PermissionError("remote encoder rejected FITQ_REMOTE_TOKEN")
                except Exception:
                    s.close()
                    raise
            self.sock = s
        return self.sock

    def _rpc(self, op: bytes, x_np: np.ndarray, hdr: bytes, B: int, n: int):
        t0 = time.perf_counter()
        with self.lock:
            for attempt in range(2):
                deadline = time.monotonic() + RPC_TIMEOUT_S
                try:
                    s = self._connect(deadline)
                    _sendall_deadline(s, op + hdr, deadline)
                    _sendall_deadline(s, memoryview(x_np).cast("B"), deadline)
                    st_bytes = _recv_exact(s, B * n * 8, deadline)
                    s1_bytes = _recv_exact(s, B * 4, deadline)
                    s2_bytes = _recv_exact(s, B * 4, deadline)
                    st = torch.from_numpy(np.frombuffer(st_bytes, dtype=np.int64).reshape(B, n).copy())
                    s1 = torch.from_numpy(np.frombuffer(s1_bytes, dtype=np.int32).copy())
                    s2 = torch.from_numpy(np.frombuffer(s2_bytes, dtype=np.int32).copy())
                    return st, s1, s2, time.perf_counter() - t0
                except Exception as e:
                    self._close_sock()
                    if attempt == 1:
                        self.backoff_until = time.monotonic() + 15.0
                        print(f"[remote_pmsplit] {self.addr} fallback to local ({e})", file=sys.stderr, flush=True)
                        return None

    def _rpc_pipe(self, op: bytes, x_np: np.ndarray, hdr_fn, B: int, n: int, chunk_b: int):
        t0 = time.perf_counter()
        with self.lock:
            for attempt in range(2):
                deadline = time.monotonic() + RPC_TIMEOUT_S
                sender_thread: threading.Thread | None = None
                try:
                    s = self._connect(deadline)
                    chunks = [(off, min(chunk_b, B - off)) for off in range(0, B, chunk_b)]
                    send_err: list[Exception] = []

                    def _sender(
                        _sock: socket.socket = s,
                        _err: list[Exception] = send_err,
                        _chunks: list[tuple[int, int]] = chunks,
                        _deadline: float = deadline,
                    ) -> None:
                        try:
                            for off, bi in _chunks:
                                _sendall_deadline(_sock, op + hdr_fn(bi), _deadline)
                                _sendall_deadline(_sock, memoryview(x_np[off : off + bi]).cast("B"), _deadline)
                        except Exception as exc:
                            _err.append(exc)
                            try:
                                _sock.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass

                    sender_thread = threading.Thread(target=_sender, daemon=True)
                    sender_thread.start()
                    st_out = np.empty((B, n), dtype=np.int64)
                    s1_out = np.empty((B,), dtype=np.int32)
                    s2_out = np.empty((B,), dtype=np.int32)
                    recv_exc: Exception | None = None
                    try:
                        for off, bi in chunks:
                            st_b = _recv_exact(s, bi * n * 8, deadline)
                            s1_b = _recv_exact(s, bi * 4, deadline)
                            s2_b = _recv_exact(s, bi * 4, deadline)
                            st_out[off : off + bi] = np.frombuffer(st_b, dtype=np.int64).reshape(bi, n)
                            s1_out[off : off + bi] = np.frombuffer(s1_b, dtype=np.int32)
                            s2_out[off : off + bi] = np.frombuffer(s2_b, dtype=np.int32)
                    except Exception as exc:
                        recv_exc = exc
                        try:
                            s.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        raise
                    finally:
                        if recv_exc is not None:
                            try:
                                s.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                        sender_thread.join(timeout=15.0)
                    if sender_thread.is_alive():
                        raise TimeoutError("pipelined sender thread did not terminate")
                    if send_err:
                        raise send_err[0]
                    return (
                        torch.from_numpy(st_out),
                        torch.from_numpy(s1_out),
                        torch.from_numpy(s2_out),
                        time.perf_counter() - t0,
                    )
                except Exception as e:
                    self._close_sock()
                    still_alive = sender_thread is not None and sender_thread.is_alive()
                    if still_alive or attempt == 1:
                        self.backoff_until = time.monotonic() + 15.0
                        print(f"[remote_pmsplit] {self.addr} fallback to local ({e})", file=sys.stderr, flush=True)
                        return None

    def _pipe_bs(self, B: int) -> int:
        pc = self.pipe_chunk
        if pc <= 0:
            return 0
        if pc == 1:
            cb = 2048 if B >= 12288 else 1024
        else:
            cb = pc
        return cb if B > cb else 0

    def submit_split(self, X_cpu: torch.Tensor, code, K: int):
        B, n = int(X_cpu.shape[0]), int(X_cpu.shape[1])
        x_np = X_cpu.numpy()
        if not (x_np.dtype == np.float32 and x_np.flags.c_contiguous):
            x_np = np.ascontiguousarray(x_np, dtype=np.float32)
        fv = getattr(code, "_fv_list_cache", None)
        if fv is None:
            fv = [int(v) for v in code.fv.tolist()]
            code._fv_list_cache = fv
        fv_pad = (fv + [0] * 8)[:8]

        def _mk_hdr_s(bi: int) -> bytes:
            return struct.pack(
                _HDR_S_FMT,
                bi, n, int(code.L), int(code.kS_c), int(code.f_bits),
                int(code.is_q2), int(code.sc), int(code.delta), int(K), int(code.maskG),
                float(code.centre), float(code.unit), *fv_pad,
            )

        cb = self._pipe_bs(B)
        if cb > 0:
            return self.pool.submit(self._rpc_pipe, _OP_SPLIT, x_np, _mk_hdr_s, B, n, cb)
        return self.pool.submit(self._rpc, _OP_SPLIT, x_np, _mk_hdr_s(B), B, n)

    def submit_fast32(self, X_cpu: torch.Tensor, code, K: int, par0: int = 0):
        B, n = int(X_cpu.shape[0]), int(X_cpu.shape[1])
        x_np = X_cpu.numpy()
        if not (x_np.dtype == np.float32 and x_np.flags.c_contiguous):
            x_np = np.ascontiguousarray(x_np, dtype=np.float32)
        fv_raw = getattr(code, "_fv_list_cache", None)
        if fv_raw is None:
            fv_raw = [int(v) for v in code.fv.tolist()]
            code._fv_list_cache = fv_raw
        fv_len = len(fv_raw)
        fv = (fv_raw + [0] * 8)[:8]
        flags = (1 if code.free_ok else 0) | (2 if code.end == "widened" else 0) | (fv_len << 8)
        oadd_p = (int(code.oadd) | ((int(code.oam) & _M32) << 8)) & 0xFFFFFFFFFFFFFFFF

        def _mk_hdr_f(bi: int) -> bytes:
            return struct.pack(
                _HDR_F_FMT,
                bi, n, int(code.L), int(code.kS), int(K), int(par0), int(code.esh), int(flags),
                int(code.C0) & 0xFFFFFFFFFFFFFFFF,
                int(code.C1) & 0xFFFFFFFFFFFFFFFF,
                int(code.em) & 0xFFFFFFFFFFFFFFFF,
                oadd_p,
                int(code.XR) & 0xFFFFFFFFFFFFFFFF,
                int(code.xre) & 0xFFFFFFFFFFFFFFFF,
                int(code.x17) & 0xFFFFFFFFFFFFFFFF,
                int(code.maskG) & 0xFFFFFFFFFFFFFFFF,
                int(code.maskL) & 0xFFFFFFFFFFFFFFFF,
                float(code.centre), float(code.unit),
                *fv,
            )

        cb = self._pipe_bs(B)
        if cb > 0:
            return self.pool.submit(self._rpc_pipe, _OP_FAST32, x_np, _mk_hdr_f, B, n, cb)
        return self.pool.submit(self._rpc, _OP_FAST32, x_np, _mk_hdr_f(B), B, n)


_CLIENTS: dict[str, _Client] = {}
_CLIENT_LOCK = threading.Lock()
_CONF_LOCK = threading.Lock()
_CONF_CACHE = {"t": 0.0, "mtime": -1.0, "path": "", "spec": ""}
_ADAPTIVE_MULTI: dict[tuple[str, int, tuple[str, ...]], list[float]] = {}
_ADAPTIVE_LOCK = threading.Lock()


def _read_spec_string() -> str:
    conf_path = os.environ.get("FITQ_REMOTE_CONF", "").strip()
    if conf_path:
        now = time.monotonic()
        with _CONF_LOCK:
            if conf_path != _CONF_CACHE["path"] or (now - _CONF_CACHE["t"]) >= 3.0:
                _CONF_CACHE["t"] = now
                _CONF_CACHE["path"] = conf_path
                try:
                    st = os.stat(conf_path)
                    if st.st_mtime != _CONF_CACHE["mtime"]:
                        _CONF_CACHE["mtime"] = st.st_mtime
                        lines = [
                            ln.strip()
                            for ln in Path(conf_path).read_text(encoding="utf-8").splitlines()
                            if ln.strip() and not ln.strip().startswith("#")
                        ]
                        _CONF_CACHE["spec"] = ",".join(lines)
                except OSError:
                    _CONF_CACHE["mtime"] = -1.0
                    _CONF_CACHE["spec"] = ""
            if _CONF_CACHE["spec"]:
                return _CONF_CACHE["spec"]
    return os.environ.get("FITQ_REMOTE_PMSPLIT", "").strip()


def _parse_entry(entry: str, default_frac: float, n_parts: int) -> tuple[str, float, dict[str, int]] | None:
    """Parse 'host:port=0.25:maxk=512:nowiden=1:maxlb=12' -> (addr, frac, caps)."""
    tokens = entry.split(":")
    if len(tokens) < 2:
        return None
    host = tokens[0].strip()
    port_and_frac = tokens[1].strip()
    caps: dict[str, int] = {}
    for tok in tokens[2:]:
        tok = tok.strip()
        if "=" in tok:
            k, v = tok.split("=", 1)
            caps[k.strip().lower()] = int(v.strip())
    if "=" in port_and_frac:
        port_s, f_s = port_and_frac.split("=", 1)
        fval = float(f_s.strip())
    else:
        port_s = port_and_frac
        fval = default_frac / max(1, n_parts)
    if fval <= 0.0:
        return None
    return f"{host}:{port_s.strip()}", fval, caps


def _get_client_for(addr: str) -> _Client:
    with _CLIENT_LOCK:
        c = _CLIENTS.get(addr)
        if c is None:
            c = _Client(addr)
            _CLIENTS[addr] = c
    return c


def get_eligible_specs(code, K: int) -> list[tuple[str, float]]:
    raw = _read_spec_string()
    if not raw:
        return []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return []
    default_frac = float(os.environ.get("FITQ_REMOTE_FRAC", "0.5"))
    now = time.monotonic()
    eligible: list[tuple[str, float]] = []
    for p in parts:
        parsed = _parse_entry(p, default_frac, len(parts))
        if parsed is None:
            continue
        addr, fval, caps = parsed
        cli = _get_client_for(addr)
        cli.pipe_chunk = int(caps.get("pipe", 0))
        if cli.backoff_until > now:
            continue
        if "maxk" in caps and K > caps["maxk"]:
            continue
        if not code.is_split:
            if caps.get("nowiden", 0) and code.end == "widened":
                continue
            if "maxlb" in caps and (code.L - 2 * code.kS) > caps["maxlb"]:
                continue
        eligible.append((addr, fval))
    if not eligible:
        return []
    tot = sum(f for _, f in eligible)
    if tot > 0.88:
        sc = 0.88 / tot
        eligible = [(a, f * sc) for a, f in eligible]
    if os.environ.get("FITQ_ADAPTIVE_FRAC", "").strip() == "1":
        mkey = (str(getattr(code, "name", "?")), int(K), tuple(a for a, _ in eligible))
        with _ADAPTIVE_LOCK:
            am = _ADAPTIVE_MULTI.get(mkey)
        if am is not None and len(am) == len(eligible):
            return [(a, f) for (a, _), f in zip(eligible, am)]
    return eligible


def update_adaptive_frac_multi(
    code_name: str, K: int, n_loc: int, t_loc: float, rem_stats: list[tuple[str, int, float]]
) -> None:
    if os.environ.get("FITQ_ADAPTIVE_FRAC", "").strip() != "1":
        return
    if n_loc <= 0 or t_loc <= 1e-4 or not rem_stats:
        return
    n_tot = n_loc + sum(nr for _, nr, _ in rem_stats)
    # Ignore small tail batches so fixed TCP/launch overhead never poisons steady-state splits.
    if n_tot < 256 or n_loc < 32 or any(nr < 32 for _, nr, _ in rem_stats):
        return
    r_loc = n_loc / t_loc
    rates: list[float] = []
    addrs: list[str] = []
    for addr, nr, tr in rem_stats:
        if nr <= 0 or tr <= 1e-4:
            return
        addrs.append(addr)
        rates.append(nr / tr)
    r_tot = r_loc + sum(rates)
    if r_tot <= 0.0:
        return
    opts = [max(0.04, min(0.70, rr / r_tot)) for rr in rates]
    s_opt = sum(opts)
    if s_opt > 0.88:
        sc = 0.88 / s_opt
        opts = [v * sc for v in opts]
    key = (str(code_name), int(K), tuple(addrs))
    with _ADAPTIVE_LOCK:
        old = _ADAPTIVE_MULTI.get(key)
        if old is None or len(old) != len(opts):
            _ADAPTIVE_MULTI[key] = opts
        else:
            _ADAPTIVE_MULTI[key] = [0.75 * o + 0.25 * n for o, n in zip(old, opts)]


def submit_remote_multi(X4_dev: torch.Tensor, code, K: int):
    """Split X4_dev [B, n, 4] across local GPU [0..mid0) and 1..N eligible remote workers in parallel."""
    specs = get_eligible_specs(code, K)
    B_tot = int(X4_dev.shape[0])
    if not specs or B_tot < 2:
        return B_tot, []
    rems: list[tuple[str, int]] = []
    used = 0
    for addr, frac in specs:
        r = max(1, int(round(B_tot * frac)))
        if used + r >= B_tot:
            r = max(0, B_tot - 1 - used)
        if r > 0:
            rems.append((addr, r))
            used += r
    if not rems:
        return B_tot, []
    mid0 = B_tot - used
    X_rem_all = X4_dev[mid0:].detach().cpu().contiguous()
    tasks = []
    pos = mid0
    rel = 0
    for addr, r in rems:
        c = _get_client_for(addr)
        x_sl = X_rem_all if len(rems) == 1 else X_rem_all[rel : rel + r]
        fut = c.submit_split(x_sl, code, K) if code.is_split else c.submit_fast32(x_sl, code, K)
        fut._rem_addr = addr
        tasks.append((pos, pos + r, fut))
        pos += r
        rel += r
    return mid0, tasks


def _load_worker_ext(name: str, dev: torch.device, *, optional: bool = False):
    try:
        if dev.type == "mps":
            from fitq.convert.enc import metal as _metal

            return _metal.load_metal(name)
        from fitq.convert.runtime.build import load

        return load(name)
    except Exception:
        if optional:
            return None
        raise


def _zero_failed_rows(st: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor) -> None:
    bad = (s1 != 0) | (s2 != 0)
    if bool(bad.any()):
        st[bad] = 0


def _exec_split(
    dev: torch.device,
    cuda_sm80_ok: bool,
    ext_s,
    ext_q2,
    ext_sm12,
    X: torch.Tensor,
    parsed_s: tuple,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, n, L, kS_c, f_bits, is_q2, sc, delta, K, maskG, centre, unit, fv_list = parsed_s
    fv = torch.tensor(fv_list, dtype=torch.int64)
    fused_dev_ok = (dev.type == "mps") or cuda_sm80_ok
    can_q2 = (
        fused_dev_ok
        and ext_q2 is not None
        and bool(is_q2)
        and L == 24
        and kS_c == 6
        and ((512 <= K <= 2048) if dev.type == "cuda" else (1 <= K <= 512))
        and 8 <= n <= 64
        and (n & 7) == 0
        and len(fv_list) >= 4
        and (fv_list[0] & _M32) == 0xA4B0A0D3
        and (fv_list[1] & _M32) == 0x56A38BFB
        and (fv_list[2] & _M32) == 0x67BC822D
        and (fv_list[3] & _M32) == 0xED744423
    )
    can_sm12 = (
        fused_dev_ok
        and ext_sm12 is not None
        and (not bool(is_q2))
        and L == 32
        and kS_c == 8
        and ((512 <= K <= 2048) if dev.type == "cuda" else (1 <= K <= 512))
        and 8 <= n <= 64
        and (n & 7) == 0
        and len(fv_list) >= 8
        and (fv_list[0] & _M32) == 0xA4B0A0D3
        and (fv_list[1] & _M32) == 0x56A38BFB
        and (fv_list[2] & _M32) == 0x67BC822D
        and (fv_list[3] & _M32) == 0xED744423
        and (fv_list[4] & _M32) == 0xCA260199
        and (fv_list[5] & _M32) == 0xE0A3BAE7
        and (fv_list[6] & _M32) == 0x30541CA5
        and (fv_list[7] & _M32) == 0x6764AA37
    )
    if can_q2 or can_sm12:
        if can_q2:
            st2, s1 = ext_q2.encode_tiles(X, f_bits, sc, delta, K, fv, centre, unit)
        else:
            st2, s1 = ext_sm12.encode_tiles(X, f_bits, sc, delta, K, fv, centre, unit)
        s2 = s1.clone()
        retry = s1 > 0
        if bool(retry.any()):
            idx = retry.nonzero().flatten()
            X_fb = X[idx].contiguous()
            h = n // 2
            z = torch.zeros(X_fb.shape[0], dtype=torch.int32, device=dev)
            e = torch.empty(0, dtype=torch.int32, device=dev)
            st1_fb, s1_fb = ext_s.encode_pass(
                torch.roll(X_fb, h, dims=1).contiguous(), z, e,
                L, kS_c, f_bits, is_q2, sc, delta, K, 0, fv, centre, unit,
            )
            ok1 = s1_fb == 0
            st2_fb = torch.zeros_like(st1_fb)
            s2_fb = torch.zeros_like(s1_fb)
            if bool(ok1.any()):
                ok_idx = ok1.nonzero().flatten()
                o_fb = (((st1_fb[ok_idx, h] & _M32) >> kS_c) & maskG).to(torch.int32).contiguous()
                st2_ok, s2_ok = ext_s.encode_pass(
                    X_fb[ok_idx].contiguous(), o_fb, o_fb, L, kS_c, f_bits, is_q2, sc, delta, K, 0, fv, centre, unit,
                )
                st2_fb[ok_idx] = st2_ok
                s2_fb[ok_idx] = s2_ok
            st2[idx] = st2_fb
            s1[idx] = s1_fb
            s2[idx] = s2_fb
        _zero_failed_rows(st2, s1, s2)
        return st2, s1, s2

    # Non-fused 2-pass split path: enforce host finite check when kernel doesn't report -999999 (MPS)
    finite_rows = torch.isfinite(X).all(dim=(1, 2))
    if not bool(finite_rows.all()):
        st2 = torch.zeros((B, n), dtype=torch.int64, device=dev)
        s1 = torch.where(finite_rows, torch.zeros(B, dtype=torch.int32, device=dev),
                         torch.full((B,), -999999, dtype=torch.int32, device=dev))
        return st2, s1, s1.clone()
    h = n // 2
    z = torch.zeros(B, dtype=torch.int32, device=dev)
    e = torch.empty(0, dtype=torch.int32, device=dev)
    st1, s1 = ext_s.encode_pass(
        torch.roll(X, h, dims=1).contiguous(), z, e,
        L, kS_c, f_bits, is_q2, sc, delta, K, 0, fv, centre, unit,
    )
    ok1 = s1 == 0
    if bool(ok1.all()):
        o = (((st1[:, h] & _M32) >> kS_c) & maskG).to(torch.int32).contiguous()
        st2, s2 = ext_s.encode_pass(
            X, o, o, L, kS_c, f_bits, is_q2, sc, delta, K, 0, fv, centre, unit,
        )
    else:
        st2 = torch.zeros((B, n), dtype=torch.int64, device=dev)
        s2 = torch.zeros(B, dtype=torch.int32, device=dev)
        if bool(ok1.any()):
            ok_idx = ok1.nonzero().flatten()
            o = (((st1[ok_idx, h] & _M32) >> kS_c) & maskG).to(torch.int32).contiguous()
            st2_ok, s2_ok = ext_s.encode_pass(
                X[ok_idx].contiguous(), o, o, L, kS_c, f_bits, is_q2, sc, delta, K, 0, fv, centre, unit,
            )
            st2[ok_idx] = st2_ok
            s2[ok_idx] = s2_ok
    _zero_failed_rows(st2, s1, s2)
    return st2, s1, s2


def _exec_fast32(
    dev: torch.device,
    cuda_sm80_ok: bool,
    cuda_optin_smem: int,
    ext_f,
    ext_v,
    ext_syav,
    X: torch.Tensor,
    parsed_f: tuple,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    (
        B, n, L, kS, K, par0, esh, free_ok, is_widened,
        C0, C1, em, oadd_p, XR, xre, x17, maskG, maskL, centre, unit, fv_list,
    ) = parsed_f
    fv = torch.tensor(fv_list, dtype=torch.int64)
    fused_dev_ok = (dev.type == "mps") or cuda_sm80_ok
    LB = L - 2 * kS
    syav_mode5 = (L == 32 and kS in (8, 10, 12) and (x17 & 0xFF) == 5)
    if dev.type == "mps":
        fast32_max_k = 512
    else:
        min_optin = 80000 if syav_mode5 else 115000
        fast32_max_k = 1024 if cuda_optin_smem < min_optin else 2048
    fast32_ok = (1 <= LB <= 12) and (K <= fast32_max_k) and (n <= 2048)

    can_syav = (
        fused_dev_ok
        and ext_syav is not None
        and free_ok
        and not is_widened
        and par0 == 0
        and syav_mode5
        and (1 <= K <= fast32_max_k)
        and 8 <= n <= 64
        and (n & 7) == 0
        and (C0 & _M32) == 0x229C08B7
        and (C1 & _M32) == 0x1721C301
        and len(fv_list) >= 6
        and (fv_list[0] & _M32) == 0x1CBE79B1
        and (fv_list[1] & _M32) == 0xEF93FDED
        and (fv_list[3] & _M32) == 0x87878787
    )
    if can_syav:
        if dev.type == "cuda":
            st2, s1 = ext_syav.encode_tiles(X, kS, K, C0, C1, fv, centre, unit, None)
        else:
            st2, s1 = ext_syav.encode_tiles(
                X, kS, K, C0, C1, fv, centre, unit, 0, 160 if kS == 10 else 0, 0.0,
            )
        s2 = s1.clone()
        retry = s1 > 0
        if bool(retry.any()):
            idx = retry.nonzero().flatten()
            X_fb = X[idx].contiguous()
            h = n // 2
            e = torch.empty(0, dtype=torch.int32, device=dev)
            Xr_fb = torch.roll(X_fb, h, dims=1).contiguous()
            if fast32_ok:
                st1_fb, s1_fb = ext_f.encode_pass(
                    Xr_fb, e, e, L, kS, K, par0, C0, C1, em, esh, oadd_p, XR, xre, x17, centre, unit, fv,
                )
            elif X_fb.shape[0] * n * K > MAX_VIT_WORK_ELEMENTS:
                st2[idx] = 0
                s1[idx] = -1
                s2[idx] = -1
                _zero_failed_rows(st2, s1, s2)
                return st2, s1, s2
            else:
                gl1, gp1, s1_fb, _ = ext_v.forward(
                    Xr_fb, e, e, L, kS, K, par0,
                    C0, C1, em, esh, oadd_p, XR, xre, x17, fv, centre, unit, 4.0,
                )
                st1_fb = _safe_backtrack_worker(gl1, gp1, e, s1_fb, n, kS, maskG, maskL)
            ok1 = s1_fb == 0
            st2_fb = torch.zeros_like(st1_fb)
            s2_fb = torch.zeros_like(s1_fb)
            if bool(ok1.any()):
                ok_idx = ok1.nonzero().flatten()
                o_fb = (((st1_fb[ok_idx, h] & _M32) >> kS) & maskG).to(torch.int32).contiguous()
                X_ok = X_fb[ok_idx].contiguous()
                if fast32_ok:
                    st2_ok, s2_ok = ext_f.encode_pass(
                        X_ok, o_fb, o_fb, L, kS, K, par0, C0, C1, em, esh, oadd_p, XR, xre, x17, centre, unit, fv,
                    )
                else:
                    gl2, gp2, s2_ok, _ = ext_v.forward(
                        X_ok, o_fb, o_fb, L, kS, K, par0,
                        C0, C1, em, esh, oadd_p, XR, xre, x17, fv, centre, unit, 4.0,
                    )
                    st2_ok = _safe_backtrack_worker(gl2, gp2, o_fb, s2_ok, n, kS, maskG, maskL)
                st2_fb[ok_idx] = st2_ok
                s2_fb[ok_idx] = s2_ok
            st2[idx] = st2_fb
            s1[idx] = s1_fb
            s2[idx] = s2_fb
        _zero_failed_rows(st2, s1, s2)
        return st2, s1, s2

    # Non-fused 2-pass SyAv / generic path: verify finite inputs, widened closure & workspace cap up front
    finite_rows = torch.isfinite(X).all(dim=(1, 2))
    if not bool(finite_rows.all()):
        st2 = torch.zeros((B, n), dtype=torch.int64, device=dev)
        s1 = torch.where(finite_rows, torch.zeros(B, dtype=torch.int32, device=dev),
                         torch.full((B,), -999999, dtype=torch.int32, device=dev))
        return st2, s1, s1.clone()
    if is_widened:
        LG = L - kS
        J = -(-LG // kS)
        if not _close_widen_ok(L, kS, K) or (n - 1 - J) < 1:
            st2 = torch.zeros((B, n), dtype=torch.int64, device=dev)
            s_err = torch.full((B,), -1, dtype=torch.int32, device=dev)
            return st2, s_err, s_err.clone()
    if (not fast32_ok or is_widened) and (B * n * K > MAX_VIT_WORK_ELEMENTS):
        st2 = torch.zeros((B, n), dtype=torch.int64, device=dev)
        s_err = torch.full((B,), -1, dtype=torch.int32, device=dev)
        return st2, s_err, s_err.clone()

    h = n // 2
    e = torch.empty(0, dtype=torch.int32, device=dev)
    cs1 = e if free_ok else torch.zeros(B, dtype=torch.int32, device=dev)
    Xr = torch.roll(X, h, dims=1).contiguous()
    if fast32_ok:
        st1, s1 = ext_f.encode_pass(
            Xr, cs1, e, L, kS, K, par0, C0, C1, em, esh, oadd_p, XR, xre, x17, centre, unit, fv,
        )
    else:
        gl1, gp1, s1, _ = ext_v.forward(
            Xr, cs1, e, L, kS, K, par0,
            C0, C1, em, esh, oadd_p, XR, xre, x17, fv, centre, unit, 4.0,
        )
        st1 = _safe_backtrack_worker(gl1, gp1, cs1, s1, n, kS, maskG, maskL)

    ok1 = s1 == 0
    if not bool(ok1.any()):
        st2 = torch.zeros((B, n), dtype=torch.int64, device=dev)
        return st2, s1, torch.zeros(B, dtype=torch.int32, device=dev)

    def _run_pass2(X_in: torch.Tensor, o_in: torch.Tensor):
        if is_widened:
            LG = L - kS
            J = -(-LG // kS)
            T = n - 1 - J
            Xt = X_in[:, :T].contiguous()
            if fast32_ok:
                gl, gp, s2_p, gc = ext_f.encode_raw(
                    Xt, o_in, e, L, kS, K, par0, C0, C1, em, esh, oadd_p, XR, xre, x17, centre, unit, fv,
                )
            else:
                gl, gp, s2_p, gc = ext_v.forward(
                    Xt, o_in, e, L, kS, K, par0,
                    C0, C1, em, esh, oadd_p, XR, xre, x17, fv, centre, unit, 4.0,
                )
            ok2 = s2_p == 0
            if not bool(ok2.any()):
                return torch.zeros((X_in.shape[0], n), dtype=torch.int64, device=dev), s2_p
            if bool(ok2.all()):
                st_out, s2_cw = ext_v.close_widen(
                    X_in, o_in, gl, gp, gc, L, kS, K, par0,
                    C0, C1, em, esh, oadd_p, XR, xre, x17, fv, centre, unit,
                )
                return st_out, torch.where(s2_p != 0, s2_p, s2_cw)
            st_out = torch.zeros((X_in.shape[0], n), dtype=torch.int64, device=dev)
            ok2_idx = ok2.nonzero().flatten()
            st_ok, s2_cw = ext_v.close_widen(
                X_in[ok2_idx].contiguous(), o_in[ok2_idx].contiguous(),
                gl[ok2_idx].contiguous(), gp[ok2_idx].contiguous(), gc[ok2_idx].contiguous(),
                L, kS, K, par0, C0, C1, em, esh, oadd_p, XR, xre, x17, fv, centre, unit,
            )
            st_out[ok2_idx] = st_ok
            s2_all = s2_p.clone()
            s2_all[ok2_idx] = s2_cw
            return st_out, s2_all
        if fast32_ok:
            return ext_f.encode_pass(
                X_in, o_in, o_in, L, kS, K, par0, C0, C1, em, esh, oadd_p, XR, xre, x17, centre, unit, fv,
            )
        gl2, gp2, s2_p, _ = ext_v.forward(
            X_in, o_in, o_in, L, kS, K, par0,
            C0, C1, em, esh, oadd_p, XR, xre, x17, fv, centre, unit, 4.0,
        )
        return _safe_backtrack_worker(gl2, gp2, o_in, s2_p, n, kS, maskG, maskL), s2_p

    if bool(ok1.all()):
        o = (((st1[:, h] & _M32) >> kS) & maskG).to(torch.int32).contiguous()
        st2, s2 = _run_pass2(X, o)
    else:
        st2 = torch.zeros((B, n), dtype=torch.int64, device=dev)
        s2 = torch.zeros(B, dtype=torch.int32, device=dev)
        ok_idx = ok1.nonzero().flatten()
        o = (((st1[ok_idx, h] & _M32) >> kS) & maskG).to(torch.int32).contiguous()
        st2_ok, s2_ok = _run_pass2(X[ok_idx].contiguous(), o)
        st2[ok_idx] = st2_ok
        s2[ok_idx] = s2_ok

    _zero_failed_rows(st2, s1, s2)
    return st2, s1, s2


def _create_worker_server(
    host: str,
    port: int,
    dispatch_fn,
    *,
    auth_token: bytes | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[socket.socket, threading.Thread]:
    """Bind TCP listener and run multi-client accept loop (GPU work serialized via lock)."""
    expected_tok = _get_auth_token() if auth_token is None else auth_token
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(MAX_WORKER_CONNS)
    srv.settimeout(1.0)

    gpu_lock = threading.Lock()
    stats_lock = threading.Lock()
    conn_sem = threading.Semaphore(MAX_WORKER_CONNS)
    stats = {"calls": 0, "seqs": 0, "weights": 0, "t0": time.monotonic()}

    def _serve_conn(conn: socket.socket, addr) -> None:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                try:
                    conn.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
                except OSError:
                    pass
            authed = not bool(expected_tok)
            while stop_event is None or not stop_event.is_set():
                conn.settimeout(WORKER_IDLE_TIMEOUT_S)
                try:
                    op = bytes(_recv_exact(conn, 1))
                except (EOFError, TimeoutError, socket.timeout):
                    break
                deadline = time.monotonic() + RPC_TIMEOUT_S
                if op == _OP_AUTH:
                    len_b = _recv_exact(conn, 2, deadline)
                    (tlen,) = struct.unpack("<H", len_b)
                    if tlen > MAX_TOKEN_BYTES:
                        _sendall_deadline(conn, _AUTH_ERR, deadline)
                        break
                    tok_b = bytes(_recv_exact(conn, tlen, deadline))
                    if expected_tok and not hmac.compare_digest(tok_b, expected_tok):
                        _sendall_deadline(conn, _AUTH_ERR, deadline)
                        break
                    authed = True
                    _sendall_deadline(conn, _AUTH_OK, deadline)
                    continue
                if not authed:
                    raise PermissionError("unauthenticated remote encoder request")
                if op == _OP_SPLIT:
                    hdr = _recv_exact(conn, _HDR_S_SZ, deadline)
                    parsed = _validate_hdr_s(struct.unpack(_HDR_S_FMT, hdr))
                    B, n = parsed[0], parsed[1]
                    x_bytes = _recv_exact(conn, B * n * 16, deadline)
                elif op == _OP_FAST32:
                    hdr = _recv_exact(conn, _HDR_F_SZ, deadline)
                    parsed = _validate_hdr_f(struct.unpack(_HDR_F_FMT, hdr))
                    B, n = parsed[0], parsed[1]
                    x_bytes = _recv_exact(conn, B * n * 16, deadline)
                else:
                    raise ValueError(f"unknown op byte: {op!r}")

                with gpu_lock:
                    st2, s1, s2 = dispatch_fn(op, parsed, x_bytes)
                    _zero_failed_rows(st2, s1, s2)
                    st_i64 = np.ascontiguousarray(st2.detach().cpu().numpy(), dtype=np.int64)
                    s1_i32 = np.ascontiguousarray(s1.detach().cpu().numpy(), dtype=np.int32)
                    s2_i32 = np.ascontiguousarray(s2.detach().cpu().numpy(), dtype=np.int32)

                _sendall_deadline(conn, memoryview(st_i64).cast("B"), deadline)
                _sendall_deadline(conn, memoryview(s1_i32).cast("B"), deadline)
                _sendall_deadline(conn, memoryview(s2_i32).cast("B"), deadline)
                with stats_lock:
                    stats["calls"] += 1
                    stats["seqs"] += B
                    stats["weights"] += B * n * 4
                    if stats["calls"] % 64 == 0:
                        dt = max(1e-3, time.monotonic() - stats["t0"])
                        print(
                            f"[fitq-remote-worker] served {stats['calls']} calls "
                            f"({stats['seqs']} seqs, {stats['weights'] / dt / 1e6:.2f}M w/s)",
                            flush=True,
                        )
        except Exception as exc:
            print(f"[fitq-remote-worker] client {addr} error: {exc}", flush=True)
        finally:
            try:
                conn.close()
            except OSError:
                pass
            conn_sem.release()

    def _accept_loop() -> None:
        try:
            while stop_event is None or not stop_event.is_set():
                try:
                    conn, addr = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not conn_sem.acquire(blocking=False):
                    conn.close()
                    continue
                t = threading.Thread(target=_serve_conn, args=(conn, addr), daemon=True)
                t.start()
        finally:
            try:
                srv.close()
            except OSError:
                pass

    th = threading.Thread(target=_accept_loop, name="fitq-remote-accept", daemon=True)
    th.start()
    return srv, th


def serve(host: str = "127.0.0.1", port: int = 19840) -> None:
    """Stateless TCP worker (CUDA or Apple Silicon MPS) speaking FITQ opcodes b'S' and b'F'.

    Binds ``127.0.0.1`` by default; pass ``host="0.0.0.0"`` or a specific LAN IP to listen externally.
    """
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        raise RuntimeError("remote_pmsplit worker requires CUDA or Apple Silicon MPS")

    is_hip = bool(getattr(torch.version, "hip", None))
    cuda_sm80_ok = (dev.type == "cuda") and (not is_hip) and (torch.cuda.get_device_capability(dev)[0] >= 8)
    cuda_optin_smem = 0
    if dev.type == "cuda":
        from fitq.convert.runtime.compat import max_smem_optin

        cuda_optin_smem = max_smem_optin()

    ext_s = _load_worker_ext("hx_pmsplit", dev)
    ext_f = _load_worker_ext("hx_pmfast32", dev)
    ext_v = _load_worker_ext("hx_pmvit", dev)
    ext_syav = _load_worker_ext("hx_syav_fused", dev, optional=True) if (dev.type == "mps" or cuda_sm80_ok) else None
    ext_q2 = _load_worker_ext("hx_pmsplit_q2_fused", dev, optional=True) if (dev.type == "mps" or cuda_sm80_ok) else None
    ext_sm12 = _load_worker_ext("hx_pmsplit_sm12x", dev, optional=True) if (dev.type == "mps" or cuda_sm80_ok) else None

    def _dispatch(op: bytes, parsed: tuple, x_bytes: bytearray):
        B, n = parsed[0], parsed[1]
        X = torch.from_numpy(np.frombuffer(x_bytes, dtype=np.float32).reshape(B, n, 4)).to(dev)
        if op == _OP_SPLIT:
            return _exec_split(dev, cuda_sm80_ok, ext_s, ext_q2, ext_sm12, X, parsed)
        return _exec_fast32(dev, cuda_sm80_ok, cuda_optin_smem, ext_f, ext_v, ext_syav, X, parsed)

    stop_ev = threading.Event()
    srv, th = _create_worker_server(host, port, _dispatch, stop_event=stop_ev)
    fused_ops = [k for k, v in (("syav_fused", ext_syav), ("q2_fused", ext_q2), ("sm12x_fused", ext_sm12)) if v is not None]
    ops_str = "+".join(["S", "F", *fused_ops])
    auth_str = "token" if _get_auth_token() else "none (trusted LAN)"
    print(
        f"[fitq-remote-worker] listening on {host}:{port} (device={dev.type}, ops={ops_str}, auth={auth_str})",
        flush=True,
    )
    try:
        while th.is_alive():
            th.join(timeout=1.0)
    except KeyboardInterrupt:
        stop_ev.set()
        try:
            srv.close()
        except OSError:
            pass
        th.join(timeout=2.0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Run stateless FITQ remote trellis encoder worker (trusted LAN / loopback only)"
    )
    ap.add_argument("port", nargs="?", type=int, default=19840, help="TCP port to listen on (default: 19840)")
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface address to bind (default: 127.0.0.1; pass 0.0.0.0 for LAN access)",
    )
    args = ap.parse_args(argv)
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
