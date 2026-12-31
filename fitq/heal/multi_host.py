# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Stdlib-only multi-host TCP data-parallel FITQ 2.0 FP32 ``s_row`` healing.

Rank 0 listens on ``(bind_addr, master_port)`` (default ``0.0.0.0``) while peer hosts connect to
``(master_addr, master_port)`` over plain TCP sockets (zero NCCL, zero GPU P2P, zero third-party
dependencies). Shards BF16 TeacherCache extraction and validation/guard passes across hosts,
verifies step-0 orig/quant digests and ``s_row`` parity before training, reduces FP32 ``s_row``
gradients on CPU in deterministic rank order ``0 + 1 + ... + W-1`` for bit-exact parameter & AdamW
parity against single-host runs, and verifies final parameter SHA-256 parity across all ranks
before patching.
"""
from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import struct
import time
from typing import Any
import uuid

import numpy as np

_MAGIC = b"FQH1"
_HDR_FMT = "!4sIIQ"
_HDR_SIZE = struct.calcsize(_HDR_FMT)
_OP_HELLO, _OP_ACK, _OP_BARRIER, _OP_JSON, _OP_BYTES, _OP_GRAD_F32, _OP_ERR = 1, 2, 3, 4, 5, 6, 7
_SOCK_BUF_BYTES = 16 << 20


def _host_tag() -> str:
    tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(platform.node() or "").strip()).strip("_")
    return tag or "host"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while (chunk := f.read(16 << 20)):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text_host_tagged(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{_host_tag()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _scales_dict_sha256(scales: dict[str, Any]) -> str:
    """Deterministic SHA-256 over exported FP32 ``s_row`` scale tensors in sorted key order."""
    h = hashlib.sha256()
    for k in sorted(scales.keys()):
        t = scales[k].detach().cpu().float().contiguous()
        h.update(k.encode("utf-8"))
        h.update(b"\0")
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(b"\0")
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _quant_checkpoint_digest(quant_p: Path) -> str:
    """Content-bound digest of manifest, config, and manifest-referenced shards only.

    Ignores unrelated ``*.safetensors`` sidecars (such as rank-0 rollback files written for
    ``--personalize --in-place``) so non-shared hosts do not hit false step-0 mismatches.
    """
    from fitq.heal.teacher import _path_content_fingerprint

    man_p = quant_p / "fitq_manifest.json"
    if not man_p.is_file():
        return _path_content_fingerprint(quant_p)
    h = hashlib.sha256()
    man_bytes = man_p.read_bytes()
    h.update(b"manifest:")
    h.update(man_bytes)
    for extra in ("config.json", "model.safetensors.index.json"):
        ep = quant_p / extra
        if ep.is_file():
            h.update(f"\0{extra}:".encode("utf-8"))
            h.update(ep.read_bytes())
    shard_names: list[str] = []
    try:
        man_doc = json.loads(man_bytes.decode("utf-8"))
        meta_obj = man_doc.get("meta") if isinstance(man_doc, dict) else None
        shards = meta_obj.get("shards") if isinstance(meta_obj, dict) else None
        if isinstance(shards, list):
            shard_names = sorted(
                str(s["file"]) for s in shards if isinstance(s, dict) and isinstance(s.get("file"), str)
            )
    except (UnicodeDecodeError, json.JSONDecodeError):
        shard_names = []
    if shard_names:
        for sname in shard_names:
            sf = quant_p / sname
            if not sf.is_file():
                h.update(f"\0missing:{sname}".encode("utf-8"))
                continue
            sz = int(sf.stat().st_size)
            h.update(f"\0st:{sname}:{sz}\0".encode("utf-8"))
            with open(sf, "rb") as f:
                h.update(f.read(65536))
                if sz > 65536:
                    f.seek(max(0, sz - 65536))
                    h.update(f.read(65536))
    else:
        h.update(b"\0fallback:")
        h.update(_path_content_fingerprint(quant_p).encode("utf-8"))
    return h.hexdigest()


def _configure_socket(sock: socket.socket, timeout_s: float) -> None:
    sock.settimeout(float(timeout_s))
    for lvl, opt, val in (
        (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.SOL_SOCKET, socket.SO_SNDBUF, _SOCK_BUF_BYTES),
        (socket.SOL_SOCKET, socket.SO_RCVBUF, _SOCK_BUF_BYTES),
    ):
        try:
            sock.setsockopt(lvl, opt, val)
        except OSError:
            pass


def _send_all(sock: socket.socket, view: memoryview | bytes | bytearray) -> None:
    mv = memoryview(view).cast("B")
    sent, total = 0, len(mv)
    while sent < total:
        n = sock.send(mv[sent:])
        if n <= 0:
            raise ConnectionError("TCP peer closed connection during send")
        sent += n


def _recv_into_exact(sock: socket.socket, buf: memoryview | bytearray) -> None:
    mv = memoryview(buf).cast("B")
    got, total = 0, len(mv)
    while got < total:
        n = sock.recv_into(mv[got:])
        if n <= 0:
            raise ConnectionError(f"TCP peer closed connection during recv ({got}/{total} bytes)")
        got += n


def _recv_exact_bytes(sock: socket.socket, nbytes: int) -> bytes:
    if nbytes == 0:
        return b""
    buf = bytearray(nbytes)
    _recv_into_exact(sock, buf)
    return bytes(buf)


def _send_frame(sock: socket.socket, op: int, tag: str = "", payload: memoryview | bytes | bytearray = b"") -> None:
    tag_b, mv = tag.encode("utf-8"), memoryview(payload).cast("B")
    _send_all(sock, struct.pack(_HDR_FMT, _MAGIC, int(op), len(tag_b), len(mv)))
    if tag_b:
        _send_all(sock, tag_b)
    if len(mv):
        _send_all(sock, mv)


def _recv_frame_header(
    sock: socket.socket,
    expected_op: int | None = None,
    expected_tag: str | None = None,
) -> tuple[int, str, int]:
    magic, op, tag_len, payload_len = struct.unpack(_HDR_FMT, _recv_exact_bytes(sock, _HDR_SIZE))
    if magic != _MAGIC:
        raise RuntimeError(f"TcpClusterLink protocol mismatch: bad magic {magic!r}")
    if expected_op is not None and op != int(expected_op):
        raise RuntimeError(f"TcpClusterLink unexpected op {op} (expected {expected_op})")
    rtag = _recv_exact_bytes(sock, tag_len).decode("utf-8") if tag_len else ""
    if expected_tag is not None and rtag != expected_tag:
        raise RuntimeError(f"TcpClusterLink tag mismatch: {rtag!r} != {expected_tag!r}")
    return op, rtag, int(payload_len)


class TcpClusterLink:
    """Deterministic star-topology TCP collective link for multi-host ``fitq heal``."""

    def __init__(
        self, *, rank: int, world_size: int, master_addr: str, master_port: int,
        bind_addr: str | None = None,
        run_tag: str = "fitq-heal", connect_timeout_s: float = 300.0, io_timeout_s: float = 3600.0,
    ) -> None:
        if world_size < 2 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid TcpClusterLink rank={rank}, world_size={world_size}")
        if not (math.isfinite(float(connect_timeout_s)) and float(connect_timeout_s) > 0.0):
            raise ValueError(f"Invalid connect_timeout_s={connect_timeout_s!r}; must be finite and > 0")
        if not (math.isfinite(float(io_timeout_s)) and float(io_timeout_s) > 0.0):
            raise ValueError(f"Invalid io_timeout_s={io_timeout_s!r}; must be finite and > 0")
        self.rank, self.world_size = int(rank), int(world_size)
        self.master_addr, self.master_port = str(master_addr), int(master_port)
        self.bind_addr = str(bind_addr).strip() if (bind_addr is not None and str(bind_addr).strip()) else "0.0.0.0"
        self.run_tag, self.io_timeout_s = str(run_tag), float(io_timeout_s)
        self._server_sock: socket.socket | None = None
        self._peer_socks: dict[int, socket.socket] = {}
        self._master_sock: socket.socket | None = None
        self._grad_recv_buf: np.ndarray | None = None
        self._closed = False
        (self._init_master if self.rank == 0 else self._init_worker)(connect_timeout_s)

    def _init_master(self, connect_timeout_s: float) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock = srv
        deadline = time.monotonic() + float(connect_timeout_s)
        try:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.bind_addr, self.master_port))
            srv.listen(self.world_size)
            while len(self._peer_socks) < self.world_size - 1:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for peers on {self.bind_addr}:{self.master_port} "
                        f"(connected: {sorted(self._peer_socks)})"
                    )
                srv.settimeout(min(5.0, rem))
                try:
                    conn, addr = srv.accept()
                except socket.timeout:
                    continue
                adopted = False
                try:
                    hs_rem = deadline - time.monotonic()
                    if hs_rem <= 0:
                        raise TimeoutError(
                            f"Timed out during peer handshake on {self.bind_addr}:{self.master_port} "
                            f"(connected: {sorted(self._peer_socks)})"
                        )
                    _configure_socket(conn, max(0.05, hs_rem))
                    try:
                        _, _, plen = _recv_frame_header(conn, expected_op=_OP_HELLO, expected_tag="hello")
                        if plen > 65536:
                            raise RuntimeError(f"Peer HELLO payload too large from {addr}: {plen} bytes")
                        hello = json.loads(_recv_exact_bytes(conn, plen).decode("utf-8"))
                    except socket.timeout as exc:
                        raise TimeoutError(
                            f"Timed out waiting for HELLO frame from {addr} on {self.bind_addr}:{self.master_port}"
                        ) from exc
                    p_rank, p_ws, p_tag = int(hello["rank"]), int(hello["world_size"]), str(hello.get("run_tag", ""))
                    if p_ws != self.world_size or p_tag != self.run_tag or not (1 <= p_rank < self.world_size):
                        err_msg = f"Peer handshake mismatch from {addr}: rank={p_rank}, ws={p_ws}, tag={p_tag!r}"
                        try:
                            _send_frame(conn, _OP_ERR, "handshake", err_msg.encode("utf-8"))
                        except OSError:
                            pass
                        raise RuntimeError(err_msg)
                    if p_rank in self._peer_socks:
                        err_msg = f"Duplicate connection for rank {p_rank} from {addr}"
                        try:
                            _send_frame(conn, _OP_ERR, "handshake", err_msg.encode("utf-8"))
                        except OSError:
                            pass
                        raise RuntimeError(err_msg)
                    _send_frame(conn, _OP_ACK, "hello")
                    conn.settimeout(self.io_timeout_s)
                    self._peer_socks[p_rank] = conn
                    adopted = True
                finally:
                    if not adopted:
                        try:
                            conn.close()
                        except OSError:
                            pass
        except BaseException:
            self.close()
            raise
        finally:
            try:
                srv.close()
            except OSError:
                pass
            self._server_sock = None

    def _init_worker(self, connect_timeout_s: float) -> None:
        deadline, last_err = time.monotonic() + float(connect_timeout_s), None
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Rank {self.rank} failed to connect to {self.master_addr}:{self.master_port}: {last_err}")
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            adopted = False
            try:
                _configure_socket(sock, min(10.0, max(0.05, rem)))
                sock.connect((self.master_addr, self.master_port))
                sock.settimeout(max(0.05, deadline - time.monotonic()))
                hello_b = json.dumps({"rank": self.rank, "world_size": self.world_size, "run_tag": self.run_tag}).encode("utf-8")
                _send_frame(sock, _OP_HELLO, "hello", hello_b)
                op, rtag, plen = _recv_frame_header(sock)
                if op == _OP_ERR:
                    msg = _recv_exact_bytes(sock, min(plen, 65536)).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Master rejected handshake for rank {self.rank}: {msg}")
                if op != _OP_ACK:
                    raise RuntimeError(f"TcpClusterLink unexpected handshake op {op} (expected {_OP_ACK})")
                if plen:
                    _recv_exact_bytes(sock, plen)
                if rtag != "hello":
                    raise RuntimeError(f"TcpClusterLink handshake ACK tag mismatch: {rtag!r} != 'hello'")
                sock.settimeout(self.io_timeout_s)
                self._master_sock = sock
                adopted = True
                return
            except OSError as exc:
                last_err = exc
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Rank {self.rank} failed to connect to {self.master_addr}:{self.master_port}: {last_err}") from exc
                time.sleep(min(0.25, max(0.02, deadline - time.monotonic())))
            finally:
                if not adopted:
                    try:
                        sock.close()
                    except OSError:
                        pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for s in (self._server_sock, self._master_sock, *list(self._peer_socks.values())):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._server_sock = self._master_sock = self._grad_recv_buf = None
        self._peer_socks.clear()

    def __enter__(self) -> TcpClusterLink:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def barrier(self, tag: str = "barrier") -> None:
        if self.rank == 0:
            for r in range(1, self.world_size):
                _, rtag, plen = _recv_frame_header(self._peer_socks[r], expected_op=_OP_BARRIER)
                if plen:
                    _recv_exact_bytes(self._peer_socks[r], plen)
                if rtag != tag:
                    raise RuntimeError(f"Barrier tag mismatch from rank {r}: {rtag!r} != {tag!r}")
            for r in range(1, self.world_size):
                _send_frame(self._peer_socks[r], _OP_ACK, tag)
        else:
            assert self._master_sock is not None
            _send_frame(self._master_sock, _OP_BARRIER, tag)
            _, rtag, plen = _recv_frame_header(self._master_sock, expected_op=_OP_ACK)
            if plen:
                _recv_exact_bytes(self._master_sock, plen)
            if rtag != tag:
                raise RuntimeError(f"Barrier ACK tag mismatch on rank {self.rank}: {rtag!r} != {tag!r}")

    def wait(self) -> None:
        self.barrier("layer_sync")

    def bcast_bytes(self, data: bytes | memoryview | None = None, tag: str = "bcast_bytes") -> bytes:
        if self.rank == 0:
            assert data is not None
            for r in range(1, self.world_size):
                _send_frame(self._peer_socks[r], _OP_BYTES, tag, data)
            return data if isinstance(data, bytes) else bytes(data)
        assert self._master_sock is not None
        _, _, plen = _recv_frame_header(self._master_sock, expected_op=_OP_BYTES, expected_tag=tag)
        return _recv_exact_bytes(self._master_sock, plen)

    def bcast_json(self, obj: Any | None = None, tag: str = "bcast_json") -> Any:
        raw = self.bcast_bytes(json.dumps(obj).encode("utf-8") if self.rank == 0 else None, tag=tag)
        return json.loads(raw.decode("utf-8"))

    def allgather_json(self, local_obj: Any, tag: str = "allgather_json") -> list[Any]:
        if self.rank == 0:
            items = [local_obj]
            for r in range(1, self.world_size):
                _, _, plen = _recv_frame_header(self._peer_socks[r], expected_op=_OP_JSON, expected_tag=tag)
                items.append(json.loads(_recv_exact_bytes(self._peer_socks[r], plen).decode("utf-8")))
            raw = json.dumps(items).encode("utf-8")
            for r in range(1, self.world_size):
                _send_frame(self._peer_socks[r], _OP_JSON, tag, raw)
            return items
        assert self._master_sock is not None
        _send_frame(self._master_sock, _OP_JSON, tag, json.dumps(local_obj).encode("utf-8"))
        _, _, plen = _recv_frame_header(self._master_sock, expected_op=_OP_JSON, expected_tag=tag)
        return json.loads(_recv_exact_bytes(self._master_sock, plen).decode("utf-8"))

    def send_file_to_rank(self, dst_rank: int, file_path: Path, tag: str = "file") -> None:
        assert self.rank == 0
        sock, sz, tag_b = self._peer_socks[dst_rank], int(file_path.stat().st_size), tag.encode("utf-8")
        _send_all(sock, struct.pack(_HDR_FMT, _MAGIC, _OP_BYTES, len(tag_b), sz))
        if tag_b:
            _send_all(sock, tag_b)
        with open(file_path, "rb") as f:
            while (chunk := f.read(16 << 20)):
                _send_all(sock, chunk)

    def recv_file_from_master(
        self,
        dst_path: Path,
        tag: str = "file",
        *,
        expected_sha256: str | None = None,
    ) -> bool:
        """Stream a file from rank 0 into ``dst_path`` via a host-tagged temp file.

        Returns ``True`` if ``dst_path`` was replaced, or ``False`` if an existing file at
        ``dst_path`` already matched ``expected_sha256`` (preventing shared-NFS overwrites).
        """
        assert self.rank != 0 and self._master_sock is not None
        _, _, plen = _recv_frame_header(self._master_sock, expected_op=_OP_BYTES, expected_tag=tag)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst_path.with_name(f".{dst_path.name}.{_host_tag()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        rem, buf = plen, bytearray(min(plen, 16 << 20))
        h = hashlib.sha256()
        try:
            with open(tmp, "wb") as f:
                while rem > 0:
                    mv = memoryview(buf)[: min(rem, len(buf))]
                    _recv_into_exact(self._master_sock, mv)
                    f.write(mv)
                    h.update(mv)
                    rem -= len(mv)
            if expected_sha256 is not None and h.hexdigest() != expected_sha256:
                raise RuntimeError(
                    f"Transferred file SHA-256 mismatch for {dst_path.name}: "
                    f"{h.hexdigest()[:12]} != {expected_sha256[:12]}"
                )
            if (
                expected_sha256 is not None
                and dst_path.is_file()
                and int(dst_path.stat().st_size) == plen
                and _sha256_file(dst_path) == expected_sha256
            ):
                tmp.unlink(missing_ok=True)
                return False
            os.replace(tmp, dst_path)
            return True
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def allreduce_sum_f32_inplace(self, arr: np.ndarray, tag: str = "grad") -> np.ndarray:
        """Deterministic rank-ordered CPU FP32 sum (``0 + 1 + ... + W-1``) broadcast to all ranks."""
        if arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
            raise ValueError("allreduce_sum_f32_inplace requires contiguous float32 array")
        nbytes = arr.nbytes
        if self.rank == 0:
            if self._grad_recv_buf is None or self._grad_recv_buf.shape != arr.shape:
                self._grad_recv_buf = np.empty_like(arr)
            for r in range(1, self.world_size):
                _, _, plen = _recv_frame_header(self._peer_socks[r], expected_op=_OP_GRAD_F32, expected_tag=tag)
                if plen != nbytes:
                    raise RuntimeError(f"Gradient byte-size mismatch from rank {r}: {plen} != {nbytes}")
                _recv_into_exact(self._peer_socks[r], memoryview(self._grad_recv_buf))
                arr += self._grad_recv_buf
            for r in range(1, self.world_size):
                _send_frame(self._peer_socks[r], _OP_GRAD_F32, tag, memoryview(arr))
            return arr
        assert self._master_sock is not None
        _send_frame(self._master_sock, _OP_GRAD_F32, tag, memoryview(arr))
        _, _, plen = _recv_frame_header(self._master_sock, expected_op=_OP_GRAD_F32, expected_tag=tag)
        if plen != nbytes:
            raise RuntimeError(f"Broadcast gradient byte-size mismatch: {plen} != {nbytes}")
        _recv_into_exact(self._master_sock, memoryview(arr))
        return arr


def _teacher_cache_matches_master(
    tcache_p: Path,
    meta_p: Path,
    *,
    expected_size: int,
    expected_sha256: str,
    expected_meta_doc: dict[str, Any] | None,
) -> tuple[bool, bool]:
    """Verify ``tcache_p`` by exact size, metadata fingerprint (when present), and SHA-256.

    Returns ``(cache_valid, meta_valid)``. Never trusts file size alone.
    """
    if not tcache_p.is_file():
        return False, False
    try:
        st = tcache_p.stat()
    except OSError:
        return False, False
    if int(st.st_size) != int(expected_size):
        return False, False
    meta_valid = expected_meta_doc is None
    if expected_meta_doc is not None and meta_p.is_file():
        try:
            local_doc = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            local_doc = None
        if isinstance(local_doc, dict):
            want_meta = expected_meta_doc.get("meta")
            got_meta = local_doc.get("meta")
            try:
                c_sz = int(local_doc.get("cache_size_bytes", -1))
                c_mt = int(local_doc.get("cache_mtime_ns", -1))
            except (TypeError, ValueError):
                c_sz, c_mt = -1, -1
            meta_valid = bool(
                got_meta == want_meta
                and bool(local_doc.get("has_guard_val", False)) == bool(expected_meta_doc.get("has_guard_val", False))
                and local_doc.get("train_seq_len") == expected_meta_doc.get("train_seq_len")
                and c_sz == int(st.st_size)
                and c_mt == int(st.st_mtime_ns)
            )
            want_fp = want_meta.get("fingerprint") if isinstance(want_meta, dict) else None
            got_fp = got_meta.get("fingerprint") if isinstance(got_meta, dict) else None
            if want_fp is not None and got_fp is not None and got_fp != want_fp:
                return False, False
    try:
        if _sha256_file(tcache_p) != expected_sha256:
            return False, False
    except OSError:
        return False, False
    return True, meta_valid


def _sync_teacher_cache_tcp(
    link: TcpClusterLink, *, orig_p: Path, tcache_p: Path, work_p: Path, text_path: Path | str | None,
    val_path: Path | str | None, guard_text_path: Path | str | None, explicit_teacher_cache: bool, cfg: Any, dev: Any,
) -> dict[str, Any]:
    import torch
    from fitq.heal.engine import assemble_teacher_cache, compute_teacher_ref_activations_shard
    from fitq.heal.multi_gpu import _row_ranges
    from fitq.heal.teacher import (
        _align_seq_width, _path_content_fingerprint, load_guard_val_tokens, load_teacher_cache,
        load_train_val_tokens, prepare_train_val_splits, save_teacher_cache,
        teacher_cache_fingerprint, teacher_cache_is_current, teacher_cache_meta_path,
    )

    rank, ws = link.rank, link.world_size
    need_build, inp = False, None
    if rank == 0:
        reuse = (
            explicit_teacher_cache
            and text_path is None
            and val_path is None
            and guard_text_path is None
            and tcache_p.is_file()
            and teacher_cache_is_current(
                tcache_p,
                expected_orig_dir=orig_p,
                expected_seq_len=cfg.seq_len,
                expected_train_rows=cfg.train_rows,
                expected_val_rows=cfg.val_rows,
            )
        )
        if not reuse:
            tr_src, va_src = prepare_train_val_splits(text_path, val_path, work_p, train_rows=cfg.train_rows, val_rows=cfg.val_rows, seed=42)
            want_fp = teacher_cache_fingerprint(
                orig_p, tr_src, va_src, train_rows=cfg.train_rows, val_rows=cfg.val_rows,
                seq_len=cfg.seq_len, seed=42, guard_src=guard_text_path, guard_rows=cfg.guard_rows,
            )
            if not teacher_cache_is_current(tcache_p, expected_fingerprint=want_fp, expected_orig_dir=orig_p):
                tcache_p.unlink(missing_ok=True)
                tr_ids, tr_sm, tr_cats, va_ids, va_sm, va_cats = load_train_val_tokens(
                    orig_p, tr_src, va_src, train_rows=cfg.train_rows, val_rows=cfg.val_rows,
                    seq_len=cfg.seq_len, trust_remote_code=cfg.trust_remote_code,
                )
                gu_ids = gu_sm = gu_cats = None
                if guard_text_path is not None:
                    gu_ids, gu_sm, gu_cats = load_guard_val_tokens(
                        orig_p, Path(guard_text_path), guard_rows=cfg.guard_rows, seq_len=cfg.seq_len, trust_remote_code=cfg.trust_remote_code,
                    )
                    max_s = max(int(tr_ids.shape[1]), int(va_ids.shape[1]), int(gu_ids.shape[1]))
                    tr_ids, tr_sm = _align_seq_width(tr_ids, tr_sm, max_s)
                    va_ids, va_sm = _align_seq_width(va_ids, va_sm, max_s)
                    gu_ids, gu_sm = _align_seq_width(gu_ids, gu_sm, max_s)
                    all_ids, all_sm = torch.cat([tr_ids, va_ids, gu_ids], 0).contiguous(), torch.cat([tr_sm, va_sm, gu_sm], 0).contiguous()
                else:
                    all_ids, all_sm = torch.cat([tr_ids, va_ids], 0).contiguous(), torch.cat([tr_sm, va_sm], 0).contiguous()
                need_build = True
                inp = dict(
                    fingerprint=want_fp, requested_train_rows=int(cfg.train_rows), requested_val_rows=int(cfg.val_rows),
                    requested_seq_len=int(cfg.seq_len), requested_guard_rows=int(cfg.guard_rows) if guard_text_path else 0,
                    guard_fp=_path_content_fingerprint(Path(guard_text_path)) if guard_text_path else None,
                    tr_ids=tr_ids, tr_sm=tr_sm, tr_cats=tr_cats, va_ids=va_ids, va_sm=va_sm, va_cats=va_cats,
                    gu_ids=gu_ids, gu_sm=gu_sm, gu_cats=gu_cats, all_ids=all_ids, all_sm=all_sm,
                )

    if link.bcast_json({"need_build": need_build}, tag="tcache_plan")["need_build"]:
        if rank == 0:
            assert inp is not None
            bio = io.BytesIO()
            torch.save({"all_ids": inp["all_ids"], "all_sm": inp["all_sm"]}, bio)
            link.bcast_bytes(bio.getvalue(), tag="tcache_tokens")
            all_ids, all_sm = inp["all_ids"], inp["all_sm"]
        else:
            tok_obj = torch.load(io.BytesIO(link.bcast_bytes(None, tag="tcache_tokens")), weights_only=True)
            all_ids, all_sm = tok_obj["all_ids"], tok_obj["all_sm"]
        r0, r1 = _row_ranges(int(all_ids.shape[0]), ws)[rank]
        t_bs = min(4, max(1, int(cfg.eval_bs))) if cfg.eval_bs is not None else 4
        ref_sh, _, st_sh = (
            compute_teacher_ref_activations_shard(orig_p, all_ids[r0:r1], all_sm[r0:r1], device=dev, eval_bs=t_bs, rank_label=f"host-r{rank}/{ws}")
            if r1 > r0 else (torch.empty((0, 0), dtype=torch.bfloat16), None, {"elapsed_s": 0.0, "peak_vram_gib": 0.0})
        )
        sh_meta = link.allgather_json({"r0": r0, "r1": r1, "shape": list(ref_sh.shape), "stats": st_sh}, tag="tc_sh")
        if rank == 0:
            assert inp is not None
            parts, meta_st = ([ref_sh] if r1 > r0 else []), (dict(st_sh) if r1 > r0 else {})
            for k in range(1, ws):
                mk = sh_meta[k]
                _, _, plen = _recv_frame_header(link._peer_socks[k], expected_op=_OP_BYTES, expected_tag=f"tc_ref_{k}")
                raw_k = _recv_exact_bytes(link._peer_socks[k], plen)
                if int(mk["r1"]) > int(mk["r0"]):
                    parts.append(torch.from_numpy(np.frombuffer(raw_k, dtype=np.uint16).reshape(tuple(mk["shape"])).copy()).view(torch.bfloat16))
                    meta_st = meta_st or dict(mk["stats"])
            meta_st.update({"n_gpus_teacher": ws, **{km: inp[km] for km in ("fingerprint", "requested_train_rows", "requested_val_rows", "requested_seq_len", "requested_guard_rows", "guard_fp") if inp.get(km) is not None}})
            save_teacher_cache(assemble_teacher_cache(
                orig_p, inp["tr_ids"], inp["tr_sm"], inp["tr_cats"], inp["va_ids"], inp["va_sm"], inp["va_cats"],
                torch.cat(parts, 0).contiguous(), None, meta_extra=meta_st,
                guard_ids=inp.get("gu_ids"), guard_sm=inp.get("gu_sm"), guard_cats=inp.get("gu_cats"),
            ), tcache_p)
        else:
            raw_local = memoryview(ref_sh.contiguous().view(torch.uint16).numpy()).cast("B") if ref_sh.numel() > 0 else b""
            assert link._master_sock is not None
            _send_frame(link._master_sock, _OP_BYTES, f"tc_ref_{rank}", raw_local)
        del ref_sh, all_ids, all_sm
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    meta_p = teacher_cache_meta_path(tcache_p)
    probe_p: Path | None = None
    try:
        if rank == 0:
            probe_name = f".tc_shared_probe.{_host_tag()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            probe_p = tcache_p.parent / probe_name
            try:
                probe_p.write_text("ok", encoding="utf-8")
            except OSError:
                probe_p = None
                probe_name = None
            meta_doc: dict[str, Any] | None = None
            if meta_p.is_file():
                try:
                    parsed = json.loads(meta_p.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        meta_doc = parsed
                except (OSError, json.JSONDecodeError):
                    meta_doc = None
            tc_payload = {
                "size": int(tcache_p.stat().st_size),
                "sha256": _sha256_file(tcache_p),
                "meta_doc": meta_doc,
                "probe_name": probe_name,
            }
        else:
            tc_payload = None
        tc_info = link.bcast_json(tc_payload, tag="tc_sync")

        has_tc, meta_ok, shared_dir = True, True, False
        if rank != 0:
            probe_name = tc_info.get("probe_name")
            if probe_name and tcache_p.parent.is_dir():
                try:
                    shared_dir = probe_name in os.listdir(tcache_p.parent)
                except OSError:
                    shared_dir = (tcache_p.parent / probe_name).is_file()
            has_tc, meta_ok = _teacher_cache_matches_master(
                tcache_p, meta_p,
                expected_size=int(tc_info["size"]),
                expected_sha256=str(tc_info["sha256"]),
                expected_meta_doc=tc_info.get("meta_doc"),
            )
            if shared_dir and not has_tc:
                # Shared NFS directory: revalidate directory/attributes briefly rather than overwriting rank 0's file.
                deadline = time.time() + 5.0
                while not has_tc and time.time() < deadline:
                    time.sleep(0.1)
                    try:
                        os.listdir(tcache_p.parent)
                    except OSError:
                        pass
                    has_tc, meta_ok = _teacher_cache_matches_master(
                        tcache_p, meta_p,
                        expected_size=int(tc_info["size"]),
                        expected_sha256=str(tc_info["sha256"]),
                        expected_meta_doc=tc_info.get("meta_doc"),
                    )

        needs = link.allgather_json({"need": (not has_tc) if rank != 0 else False}, tag="tc_need")
        if rank == 0:
            for k in range(1, ws):
                if needs[k]["need"]:
                    link.send_file_to_rank(k, tcache_p, tag=f"tc_file_{k}")
        elif not has_tc:
            replaced = link.recv_file_from_master(
                tcache_p, tag=f"tc_file_{rank}", expected_sha256=str(tc_info["sha256"]),
            )
            meta_doc = tc_info.get("meta_doc")
            if meta_doc is not None and (replaced or not meta_ok) and not shared_dir:
                local_meta = dict(meta_doc)
                st = tcache_p.stat()
                local_meta["cache_size_bytes"] = int(st.st_size)
                local_meta["cache_mtime_ns"] = int(st.st_mtime_ns)
                try:
                    _atomic_write_text_host_tagged(meta_p, json.dumps(local_meta, sort_keys=True, indent=2) + "\n")
                except OSError:
                    pass
        elif not meta_ok and not shared_dir and tc_info.get("meta_doc") is not None:
            local_meta = dict(tc_info["meta_doc"])
            st = tcache_p.stat()
            local_meta["cache_size_bytes"] = int(st.st_size)
            local_meta["cache_mtime_ns"] = int(st.st_mtime_ns)
            try:
                _atomic_write_text_host_tagged(meta_p, json.dumps(local_meta, sort_keys=True, indent=2) + "\n")
            except OSError:
                pass
        link.barrier("tc_ready")
    finally:
        if probe_p is not None:
            probe_p.unlink(missing_ok=True)
    return load_teacher_cache(tcache_p)


def heal_checkpoint_multi_host(
    orig_dir: Path | str, quant_dir: Path | str, *, rank: int, world_size: int, master_addr: str,
    master_port: int = 29500, bind_addr: str | None = None, out_dir: Path | str | None = None, in_place: bool = False,
    text_path: Path | str | None = None, val_path: Path | str | None = None,
    guard_text_path: Path | str | None = None, teacher_cache_path: Path | str | None = None,
    work_dir: Path | str | None = None, device: str = "auto", cfg: Any = None,
    connect_timeout_s: float = 300.0, io_timeout_s: float = 3600.0,
) -> Any:
    """Run deterministic stdlib-TCP multi-host data-parallel ``fitq heal`` on ``rank / world_size``."""
    import torch
    from fitq.convert.runtime.compat import disable_matmul_tf32
    from fitq.heal.engine import (
        Fitq2SRowHealer, HealConfig, HealResult, aggregate_val_shards,
        plan_vram_config, run_controls_abc, train_srow_healing,
    )
    from fitq.heal.multi_gpu import _compute_stream_layer_sync_flags, _row_ranges
    from fitq.heal.patcher import patch_fitq2_srow
    from fitq.heal.teacher import _path_content_fingerprint

    t_total0 = time.time()
    disable_matmul_tf32()
    eff_cfg = cfg if cfg is not None else HealConfig()
    if eff_cfg.trust_remote_code:
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"
    orig_p = Path(orig_dir)
    if not orig_p.is_dir():
        from fitq.plan import resolve_model_dir
        orig_p = resolve_model_dir(orig_dir)
    quant_p = Path(quant_dir)
    work_p = Path(work_dir) if work_dir is not None else (quant_p.parent / f".{quant_p.name}_heal_work")
    work_p.mkdir(parents=True, exist_ok=True)
    tcache_p = Path(teacher_cache_path) if teacher_cache_path is not None else (work_p / "teacher_cache.pt")
    dev = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    with TcpClusterLink(
        rank=rank, world_size=world_size, master_addr=master_addr, master_port=master_port,
        bind_addr=bind_addr, connect_timeout_s=connect_timeout_s, io_timeout_s=io_timeout_s,
    ) as link:
        tcache = _sync_teacher_cache_tcp(
            link, orig_p=orig_p, tcache_p=tcache_p, work_p=work_p, text_path=text_path, val_path=val_path,
            guard_text_path=guard_text_path, explicit_teacher_cache=(teacher_cache_path is not None), cfg=eff_cfg, dev=dev,
        )
        local_batch = max(1, (int(eff_cfg.batch_rows) + world_size - 1) // world_size)
        vplan = plan_vram_config(
            orig_p, quant_p, device=dev, local_batch_rows=local_batch,
            seq_len=int(tcache["train"]["ids"].shape[1]), cfg=eff_cfg, world_size=world_size,
        )
        healer: Any = Fitq2SRowHealer(
            orig_p, quant_p, device=dev, offload_q=vplan["offload_q"], stream_packed=vplan["stream_packed"],
            pin_offload_q=vplan["pin_offload_q"], ckpt_mask=vplan["ckpt_mask"], quiet=(rank != 0),
        )
        try:
            ps = healer.srow_parameters()
            n_params = sum(p.numel() for p in ps)
            init_scales = healer.export_all_scales_fp32()
            init_srow_sha = _scales_dict_sha256(init_scales)
            del init_scales
            step0_id = {
                "orig_fp": _path_content_fingerprint(orig_p),
                "quant_fp": _quant_checkpoint_digest(quant_p),
                "n_params": int(n_params),
                "srow_sha": init_srow_sha,
                "cfg": {
                    "steps": int(eff_cfg.steps),
                    "batch_rows": int(eff_cfg.batch_rows),
                    "eval_every": int(eff_cfg.eval_every),
                    "early_stop_patience": int(eff_cfg.early_stop_patience),
                    "seed": int(eff_cfg.seed),
                    "lr_max": float(eff_cfg.lr_max),
                    "lr_min": float(eff_cfg.lr_min),
                    "warmup_steps": int(eff_cfg.warmup_steps),
                    "weight_decay": float(eff_cfg.weight_decay),
                    "alpha_candidates": [float(a) for a in eff_cfg.alpha_candidates],
                    "guard_max_regress_pct": float(eff_cfg.guard_max_regress_pct),
                    "run_controls": bool(eff_cfg.run_controls),
                },
            }
            all_step0 = link.allgather_json(step0_id, tag="step0_parity")
            ref0 = all_step0[0]
            if any(d != ref0 for d in all_step0[1:]):
                mismatches = [
                    f"rank {r}: orig={d['orig_fp'][:12]} quant={d['quant_fp'][:12]} "
                    f"n_params={d['n_params']} srow={d['srow_sha'][:12]}"
                    for r, d in enumerate(all_step0)
                    if d != ref0
                ]
                raise RuntimeError(
                    "Step-0 multi-host checkpoint parity mismatch across ranks "
                    f"(rank 0: orig={ref0['orig_fp'][:12]} quant={ref0['quant_fp'][:12]} "
                    f"n_params={ref0['n_params']} srow={ref0['srow_sha'][:12]}; "
                    + "; ".join(mismatches) + ")"
                )
            my_val_rows = list(range(*_row_ranges(int(tcache["val"]["ids"].shape[0]), world_size)[rank]))
            guard_val_cache = tcache.get("guard_val")
            my_gval_rows = list(range(*_row_ranges(int(guard_val_cache["ids"].shape[0]), world_size)[rank])) if guard_val_cache is not None else []
            eb = max(1, int(vplan["eval_bs"]))
            local_layer_sync = os.environ.get("FITQ_HEAL_LAYER_SYNC", "1").strip().lower() not in ("0", "false", "no", "off")
            peer_plans = link.allgather_json({
                "stream": bool(vplan["stream_packed"]), "micro_bs": int(vplan["micro_bs"]),
                "ckpt": [bool(c) for c in vplan["ckpt_mask"]],
                "val_iters": (len(my_val_rows) + eb - 1) // eb if my_val_rows else 0,
                "gval_iters": (len(my_gval_rows) + eb - 1) // eb if my_gval_rows else 0,
                "layer_sync_enabled": bool(local_layer_sync),
            }, tag="vplan_sync")
            tr_sm = tcache["train"]["score_mask"]
            tr_sync, va_sync, gv_sync = _compute_stream_layer_sync_flags(
                peer_plans, batch_rows=eff_cfg.batch_rows, world_size=world_size,
                n_train_rows=int(tr_sm.shape[0]), all_train_rows_nonempty=bool((tr_sm.sum(dim=1) > 0).all().item()) if int(tr_sm.shape[0]) > 0 else False,
            )
            if not all(bool(p.get("layer_sync_enabled", True)) for p in peer_plans):
                tr_sync = va_sync = gv_sync = False
            if tr_sync or va_sync or gv_sync:
                healer.attach_layer_sync_barrier(link)

            def _tcp_grad_sync(params_list: list[Any]) -> None:
                if n_params <= 0:
                    return
                g_np = np.array(healer.flat_srow_grads_cpu(params_list).numpy(), dtype=np.float32, copy=True)
                link.allreduce_sum_f32_inplace(g_np, tag="grad_sync")
                healer.load_flat_srow_grads(params_list, torch.from_numpy(g_np))

            val_counter = [0]

            def _make_sharded_eval(cache_obj: dict[str, Any], rows: list[int], sync_flag: bool, pfx: str):
                def _fn() -> dict[str, Any]:
                    tag = f"{pfx}_{val_counter[0]}"
                    val_counter[0] += 1
                    prev = healer._layer_sync_active
                    healer._layer_sync_active = sync_flag
                    try:
                        ev = healer.eval_val(cache_obj, row_indices=rows, eval_bs=vplan["eval_bs"], logit_chunk=vplan["logit_chunk"])
                    finally:
                        healer._layer_sync_active = prev
                    shards = link.allgather_json(ev, tag=tag)
                    healer.drop_all_stream_read_cache()
                    return aggregate_val_shards(shards)
                return _fn

            val_eval_fn = _make_sharded_eval(tcache["val"], my_val_rows, va_sync, "val")
            guard_eval_fn = _make_sharded_eval(guard_val_cache, my_gval_rows, gv_sync, "gval") if guard_val_cache is not None else None
            b0_val = val_eval_fn()
            controls = None
            if eff_cfg.run_controls:
                if rank == 0:
                    controls = run_controls_abc(healer, tcache["train"], tcache["val"], b0_val, eval_bs=vplan["eval_bs"], logit_chunk=vplan["logit_chunk"])
                link.barrier("controls")

            healer._layer_sync_active = tr_sync
            try:
                summary, best_snap = train_srow_healing(
                    healer, tcache["train"], tcache["val"], b0_val, cfg=eff_cfg,
                    micro_bs=vplan["micro_bs"], eval_bs=vplan["eval_bs"], logit_chunk=vplan["logit_chunk"],
                    rank=rank, world_size=world_size, grad_sync_fn=_tcp_grad_sync, val_eval_fn=val_eval_fn,
                    guard_val_cache=guard_val_cache, guard_val_eval_fn=guard_eval_fn,
                    guard_max_regress_pct=eff_cfg.guard_max_regress_pct,
                    eval_ckpt_dir=(work_p / "eval_ckpts") if rank == 0 else None,
                )
            finally:
                healer._layer_sync_active = False

            healer.load_snapshot(best_snap, alpha=1.0)
            all_shas = link.allgather_json(healer.srow_param_checksum(ps), tag="param_sha")
            if len(set(all_shas)) != 1:
                raise RuntimeError(f"Multi-host parameter sync mismatch across ranks: {all_shas}")
            peak_vram = max(float(x) for x in link.allgather_json(float(summary["peak_vram_gib"]), tag="peak_vram"))
            healed_scales = healer.export_all_scales_fp32() if rank == 0 else None
            healer.close()
            healer = None
            link.barrier("scales_verified")
        finally:
            if healer is not None:
                healer.close()

    patch_rcpt = (
        patch_fitq2_srow(quant_p, Path(out_dir) if out_dir is not None else None, healed_scales, in_place=in_place, write_sha256=True)
        if (rank == 0 and healed_scales is not None and (out_dir is not None or in_place)) else None
    )
    return HealResult(
        ok=True, b0_val_kl=summary["b0_val_kl"], best_val_kl=summary["best_val_kl"],
        best_val_kl_delta_pct=summary["best_val_kl_delta_pct"], best_step=summary["best_step"],
        best_alpha=summary["best_alpha"], steps_run=summary["steps_run"], n_gpus=world_size,
        sec_per_step=summary["sec_per_step"], train_elapsed_s=summary["elapsed_s"],
        total_elapsed_s=round(time.time() - t_total0, 2), peak_vram_gib=peak_vram,
        vram_plan={k: v for k, v in vplan.items() if k != "ckpt_mask"}, alpha_sweep=summary["alpha_sweep"],
        trace=summary["trace"], patch_receipt=patch_rcpt, controls=controls,
        guard_b0_kl=summary.get("guard_b0_kl"), guard_best_kl=summary.get("guard_best_kl"),
        guard_rejected=summary.get("guard_rejected"),
    )
