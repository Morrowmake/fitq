# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for bounded 256 KiB chunked I/O, streaming loaders, ENOMEM recovery, and fadvise contracts."""
from __future__ import annotations

import builtins
import errno
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from fitq.budget import sens_chunk
from fitq.budget.sens_chunk import (
    DiskActSpill,
    DiskHistorySpill,
    _pread_full,
    _pwrite_full,
    _readinto_full,
    _write_all_chunked,
)
from fitq.convert import hout_pack
from fitq.convert.hout_plan import HoutError, _load_verified_torch, _verify_existing_merged_layer
from fitq.convert.runtime import subprocess_orch
from fitq.convert.runtime.subprocess_orch import (
    _ChunkedFileProxy,
    _ChunkedFileReader,
    _sha256_stream,
    atomic_hash_torch_save,
)
from fitq.format import header as fq_header
from fitq import stats_repo


CHUNK = 256 * 1024


def _pattern_bytes(size: int) -> bytes:
    seed = bytes(range(251))
    reps = (size // len(seed)) + 1
    return (seed * reps)[:size]


def test_header_chunked_read_write_and_sha256_bounded_and_enomem_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _pattern_bytes(2 * CHUNK + 137)
    expected_sha = hashlib.sha256(payload).hexdigest()
    dst = tmp_path / "blob.bin"

    sleeps: list[float] = []
    monkeypatch.setattr(fq_header.time, "sleep", lambda dt: sleeps.append(float(dt)))

    # 1. write_bytes_chunked bounds every os.write to <= 256 KiB (even when larger chunk_bytes requested)
    #    and recovers across transient ENOMEM failures.
    write_sizes: list[int] = []
    write_enomems = [2]
    write_calls = [0]
    orig_write = os.write

    def _spy_write(fd, data):
        write_calls[0] += 1
        write_sizes.append(len(data))
        if write_calls[0] in (2, 3) and write_enomems[0] > 0:
            write_enomems[0] -= 1
            raise OSError(errno.ENOMEM, "Cannot allocate memory")
        return orig_write(fd, data)

    monkeypatch.setattr(fq_header.os, "write", _spy_write)
    fq_header.write_bytes_chunked(dst, payload, chunk_bytes=16 << 20)
    monkeypatch.setattr(fq_header.os, "write", orig_write)

    assert dst.read_bytes() == payload
    assert max(write_sizes) <= CHUNK
    assert len(write_sizes) == 5  # 3 real chunks + 2 ENOMEM retries
    assert len(sleeps) == 2

    # 2. read_bytes_chunked pre-allocates from fstat().st_size, bounds os.read <= 256 KiB, and retries ENOMEM.
    sleeps.clear()
    read_sizes: list[int] = []
    read_calls = [0]
    orig_read = os.read
    fstat_seen: list[int] = []
    orig_fstat = os.fstat

    def _spy_fstat(fd):
        st = orig_fstat(fd)
        fstat_seen.append(int(st.st_size))
        return st

    def _spy_read(fd, n):
        read_calls[0] += 1
        read_sizes.append(int(n))
        if read_calls[0] in (2, 3):
            raise OSError(errno.ENOMEM, "Cannot allocate memory")
        return orig_read(fd, n)

    monkeypatch.setattr(fq_header.os, "fstat", _spy_fstat)
    monkeypatch.setattr(fq_header.os, "read", _spy_read)
    got = fq_header.read_bytes_chunked(dst, chunk_bytes=16 << 20)
    monkeypatch.setattr(fq_header.os, "read", orig_read)
    monkeypatch.setattr(fq_header.os, "fstat", orig_fstat)

    assert bytes(got) == payload
    assert fstat_seen == [len(payload)]
    assert max(read_sizes) <= CHUNK
    assert len(sleeps) == 2

    # 3. header.file_sha256 bounds every os.read to <= 256 KiB and recovers from transient ENOMEM.
    sleeps.clear()
    read_sizes.clear()
    read_calls[0] = 0
    monkeypatch.setattr(fq_header.os, "read", _spy_read)
    got_sha = fq_header.file_sha256(dst, chunk_bytes=16 << 20)
    monkeypatch.setattr(fq_header.os, "read", orig_read)

    assert got_sha == expected_sha
    assert max(read_sizes) <= CHUNK
    assert len(sleeps) == 2


def test_header_chunked_io_fail_closed_on_enomem_exhaustion_and_non_enomem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _pattern_bytes(CHUNK + 64)
    dst = tmp_path / "exhaust.bin"
    dst.write_bytes(payload)

    sleeps: list[float] = []
    monkeypatch.setattr(fq_header.time, "sleep", lambda dt: sleeps.append(float(dt)))
    monkeypatch.setattr(fq_header, "_ENOMEM_MAX_RETRIES", 4)

    # Exhausted ENOMEM on read fails closed after exactly _ENOMEM_MAX_RETRIES retries.
    monkeypatch.setattr(
        fq_header.os, "read", lambda _fd, _n: (_ for _ in ()).throw(OSError(errno.ENOMEM, "oom"))
    )
    with pytest.raises(OSError) as ei:
        fq_header.read_bytes_chunked(dst)
    assert ei.value.errno == errno.ENOMEM
    assert len(sleeps) == 4

    sleeps.clear()
    with pytest.raises(OSError) as ei_sha:
        fq_header.file_sha256(dst)
    assert ei_sha.value.errno == errno.ENOMEM
    assert len(sleeps) == 4

    # Non-ENOMEM fails immediately with zero retries.
    sleeps.clear()
    monkeypatch.setattr(
        fq_header.os, "read", lambda _fd, _n: (_ for _ in ()).throw(OSError(errno.EIO, "io err"))
    )
    with pytest.raises(OSError) as ei_io:
        fq_header.read_bytes_chunked(dst)
    assert ei_io.value.errno == errno.EIO
    assert sleeps == []

    # Exhausted ENOMEM on write fails closed after exactly _ENOMEM_MAX_RETRIES retries.
    sleeps.clear()
    monkeypatch.setattr(
        fq_header.os, "write", lambda _fd, _d: (_ for _ in ()).throw(OSError(errno.ENOMEM, "oom"))
    )
    with pytest.raises(OSError) as ei_w:
        fq_header.write_bytes_chunked(tmp_path / "out.bin", payload)
    assert ei_w.value.errno == errno.ENOMEM
    assert len(sleeps) == 4


def test_lseek_espipe_tolerated_on_non_seekable_fd_and_eio_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _pattern_bytes(CHUNK + 32)
    expected = hashlib.sha256(payload).hexdigest()
    fp = tmp_path / "pipe_sim.bin"
    fp.write_bytes(payload)

    for mod in (fq_header, stats_repo):
        monkeypatch.setattr(mod.time, "sleep", lambda _dt: None)
        orig_read = os.read
        calls = [0]

        def _flaky_read(fd, n, _orig=orig_read, _calls=calls):
            _calls[0] += 1
            if _calls[0] == 2:
                raise OSError(errno.ENOMEM, "transient")
            return _orig(fd, n)

        monkeypatch.setattr(mod.os, "read", _flaky_read)
        # ESPIPE on non-seekable fd must not crash ENOMEM recovery.
        monkeypatch.setattr(
            mod.os, "lseek", lambda _fd, _pos, _w: (_ for _ in ()).throw(OSError(errno.ESPIPE, "Illegal seek"))
        )
        assert mod.file_sha256(fp) == expected

        # Non-ESPIPE lseek failure (e.g. EIO) must propagate fail-closed.
        calls[0] = 0
        monkeypatch.setattr(
            mod.os, "lseek", lambda _fd, _pos, _w: (_ for _ in ()).throw(OSError(errno.EIO, "seek failed"))
        )
        with pytest.raises(OSError) as ei:
            mod.file_sha256(fp)
        assert ei.value.errno == errno.EIO


def test_stats_repo_file_sha256_bounded_retry_exhaustion_and_zero_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _pattern_bytes(2 * CHUNK + 19)
    expected = hashlib.sha256(payload).hexdigest()
    fp = tmp_path / "stats.bin"
    fp.write_bytes(payload)

    sleeps: list[float] = []
    monkeypatch.setattr(stats_repo.time, "sleep", lambda dt: sleeps.append(float(dt)))
    read_sizes: list[int] = []
    calls = [0]
    orig_read = os.read

    def _flaky_read(fd, n):
        calls[0] += 1
        read_sizes.append(int(n))
        if calls[0] in (1, 3):
            raise OSError(errno.ENOMEM, "transient oom")
        return orig_read(fd, n)

    monkeypatch.setattr(stats_repo.os, "read", _flaky_read)
    assert stats_repo.file_sha256(fp, chunk_bytes=16 << 20) == expected
    assert max(read_sizes) <= CHUNK
    assert len(sleeps) == 2

    # Exhaustion fails closed.
    sleeps.clear()
    monkeypatch.setattr(stats_repo, "_ENOMEM_MAX_RETRIES", 3)
    monkeypatch.setattr(
        stats_repo.os, "read", lambda _fd, _n: (_ for _ in ()).throw(OSError(errno.ENOMEM, "oom"))
    )
    with pytest.raises(OSError) as ei:
        stats_repo.file_sha256(fp)
    assert ei.value.errno == errno.ENOMEM
    assert len(sleeps) == 3
    monkeypatch.setattr(stats_repo.os, "read", orig_read)

    # stats_repo remains importable and hashes files with zero torch/numpy imports.
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import importlib.abc, sys\n"
        "class _Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name in ('torch', 'numpy') or name.startswith(('torch.', 'numpy.')):\n"
        "            raise ModuleNotFoundError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "from fitq.stats_repo import file_sha256\n"
        "print(file_sha256(sys.argv[1]))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    res = subprocess.run([sys.executable, "-c", code, str(fp)], capture_output=True, text=True, env=env, check=True)
    assert res.stdout.strip() == expected


def test_disk_act_spill_bounded_256k_enomem_retry_tell_hygiene_and_history_spill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 600 KiB BF16 tensor (16 rows x 19200 elems x 2 B = 614,400 B > 2 * 256 KiB).
    t = torch.randn((16, 19200), generator=torch.Generator().manual_seed(41), dtype=torch.bfloat16)
    spill = DiskActSpill(tmp_path / "spill", slice_bytes=4 << 20)

    sleeps: list[float] = []
    monkeypatch.setattr(sens_chunk.time, "sleep", lambda dt: sleeps.append(float(dt)))

    write_sizes: list[int] = []
    read_sizes: list[int] = []
    tell_counts = {"w": 0, "r": 0}
    orig_open = builtins.open

    class _FlakyFH:
        def __init__(self, fh, fail_write_at: set[int], fail_read_at: set[int], mode: str):
            self._fh = fh
            self._fw = set(fail_write_at)
            self._fr = set(fail_read_at)
            self._mode = mode
            self._wc = 0
            self._rc = 0

        def tell(self):
            tell_counts["w" if "w" in self._mode else "r"] += 1
            return self._fh.tell()

        def write(self, b):
            self._wc += 1
            write_sizes.append(len(b))
            if self._wc in self._fw:
                raise OSError(errno.ENOMEM, "transient write oom")
            return self._fh.write(b)

        def readinto(self, b):
            self._rc += 1
            read_sizes.append(len(b))
            if self._rc in self._fr:
                raise OSError(errno.ENOMEM, "transient read oom")
            return self._fh.readinto(b)

        def __getattr__(self, name):
            return getattr(self._fh, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._fh.__exit__(*exc)

    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, mode="r", *a, **kw: _FlakyFH(orig_open(path, mode, *a, **kw), {2}, {2}, mode)
        if Path(path).parent == spill.dir
        else orig_open(path, mode, *a, **kw),
    )

    spill.put(0, t)
    assert max(write_sizes) <= CHUNK
    assert len(write_sizes) == 4  # 3 chunks + 1 retry
    assert tell_counts["w"] == 1  # base_pos queried once, not per 256 KiB chunk
    assert len(sleeps) == 1

    got = spill.pop(0, torch.device("cpu"), torch.bfloat16)
    assert max(read_sizes) <= CHUNK
    assert tell_counts["r"] == 1  # base_pos queried once, not per 256 KiB chunk
    assert len(sleeps) == 2
    assert torch.equal(got.reshape(-1).view(torch.uint8), t.reshape(-1).view(torch.uint8))

    # Exhausted ENOMEM during put fails closed and removes partial spill file.
    sleeps.clear()
    monkeypatch.setattr(sens_chunk, "_ENOMEM_MAX_RETRIES", 3)

    class _AlwaysOomWrite(_FlakyFH):
        def write(self, b):
            raise OSError(errno.ENOMEM, "persistent write oom")

    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, mode="r", *a, **kw: _AlwaysOomWrite(orig_open(path, mode, *a, **kw), set(), set(), mode)
        if (Path(path).parent == spill.dir and "w" in mode)
        else orig_open(path, mode, *a, **kw),
    )
    with pytest.raises(OSError) as ei:
        spill.put(1, t)
    monkeypatch.setattr(builtins, "open", orig_open)
    assert ei.value.errno == errno.ENOMEM
    assert len(sleeps) == 3
    assert not (spill.dir / "app_0001.bin").exists()
    assert 1 not in spill._meta

    # Direct helper checks: _readinto_full fails closed on exhausted read ENOMEM; EIO fails immediately.
    sleeps.clear()

    class _AlwaysOomRead:
        def readinto(self, _b):
            raise OSError(errno.ENOMEM, "persistent read oom")

    buf = bytearray(64)
    with pytest.raises(OSError) as ei_r:
        _readinto_full(_AlwaysOomRead(), memoryview(buf))
    assert ei_r.value.errno == errno.ENOMEM
    assert len(sleeps) == 3

    sleeps.clear()

    class _EioWrite:
        def write(self, _b):
            raise OSError(errno.EIO, "hard io error")

    with pytest.raises(OSError) as ei_eio:
        _write_all_chunked(_EioWrite(), memoryview(b"abc"))
    assert ei_eio.value.errno == errno.EIO
    assert sleeps == []

    # DiskHistorySpill bounds pwrite/pread to <= 256 KiB and recovers across transient ENOMEM.
    sleeps.clear()
    monkeypatch.setattr(sens_chunk, "_ENOMEM_MAX_RETRIES", 5)

    class _HistArch:
        def history_refs(self, a: int):
            return {"carry": [a]}

    # 600 KiB entry: (4, 150, 512) BF16 = 614,400 B > 2 * CHUNK.
    hspill = DiskHistorySpill(tmp_path / "hspill", _HistArch(), 1, 512, slice_bytes=4 << 20)
    ht = torch.randn((4, 150, 512), generator=torch.Generator().manual_seed(17), dtype=torch.bfloat16)

    pw_sizes: list[int] = []
    pr_sizes: list[int] = []
    pw_calls = [0]
    pr_calls = [0]
    has_pwritev = hasattr(os, "pwritev")
    has_preadv = hasattr(os, "preadv")
    if has_pwritev:
        orig_pw = os.pwritev

        def _spy_pw(fd, bufs, offset):
            pw_calls[0] += 1
            pw_sizes.append(sum(len(b) for b in bufs))
            if pw_calls[0] == 2:
                raise OSError(errno.ENOMEM, "transient pwritev oom")
            return orig_pw(fd, bufs, offset)

        monkeypatch.setattr(sens_chunk.os, "pwritev", _spy_pw)
    else:
        orig_pw = os.pwrite

        def _spy_pw(fd, data, offset):
            pw_calls[0] += 1
            pw_sizes.append(len(data))
            if pw_calls[0] == 2:
                raise OSError(errno.ENOMEM, "transient pwrite oom")
            return orig_pw(fd, data, offset)

        monkeypatch.setattr(sens_chunk.os, "pwrite", _spy_pw)

    if has_preadv:
        orig_pr = os.preadv

        def _spy_pr(fd, bufs, offset):
            pr_calls[0] += 1
            pr_sizes.append(sum(len(b) for b in bufs))
            if pr_calls[0] == 2:
                raise OSError(errno.ENOMEM, "transient preadv oom")
            return orig_pr(fd, bufs, offset)

        monkeypatch.setattr(sens_chunk.os, "preadv", _spy_pr)
    else:
        orig_pr = os.pread

        def _spy_pr(fd, n, offset):
            pr_calls[0] += 1
            pr_sizes.append(int(n))
            if pr_calls[0] == 2:
                raise OSError(errno.ENOMEM, "transient pread oom")
            return orig_pr(fd, n, offset)

        monkeypatch.setattr(sens_chunk.os, "pread", _spy_pr)

    hspill.begin_entry(0, 4, 150, torch.bfloat16)
    hspill.write_rows(0, 0, 4, ht)
    hspill.finish_entry(0)
    got_h = hspill.read_rows(0, 0, 4, 150, torch.bfloat16)
    assert torch.equal(got_h.reshape(-1).view(torch.uint8), ht.reshape(-1).view(torch.uint8))
    assert max(pw_sizes) <= CHUNK and max(pr_sizes) <= CHUNK
    assert len(sleeps) == 2

    # Direct _pwrite_full / _pread_full exhaustion fails closed.
    sleeps.clear()
    monkeypatch.setattr(sens_chunk, "_ENOMEM_MAX_RETRIES", 2)
    if has_pwritev:
        monkeypatch.setattr(
            sens_chunk.os, "pwritev", lambda *_a: (_ for _ in ()).throw(OSError(errno.ENOMEM, "oom"))
        )
    else:
        monkeypatch.setattr(
            sens_chunk.os, "pwrite", lambda *_a: (_ for _ in ()).throw(OSError(errno.ENOMEM, "oom"))
        )
    with pytest.raises(OSError) as ei_pw:
        _pwrite_full(0, memoryview(bytearray(32)), 0)
    assert ei_pw.value.errno == errno.ENOMEM
    assert len(sleeps) == 2

    sleeps.clear()
    if has_preadv:
        monkeypatch.setattr(
            sens_chunk.os, "preadv", lambda *_a: (_ for _ in ()).throw(OSError(errno.ENOMEM, "oom"))
        )
    else:
        monkeypatch.setattr(
            sens_chunk.os, "pread", lambda *_a: (_ for _ in ()).throw(OSError(errno.ENOMEM, "oom"))
        )
    with pytest.raises(OSError) as ei_pr:
        _pread_full(0, memoryview(bytearray(32)), 0, tmp_path / "dummy.bin")
    assert ei_pr.value.errno == errno.ENOMEM
    assert len(sleeps) == 2


def test_atomic_hash_torch_save_and_streaming_load_enomem_retry_and_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # > 600 KiB tensor so torch.save / torch.load issue I/O larger than 256 KiB.
    payload = {"dense": {"w": torch.randn((400, 400), generator=torch.Generator().manual_seed(99), dtype=torch.float32)}}
    sleeps: list[float] = []
    monkeypatch.setattr(subprocess_orch.time, "sleep", lambda dt: sleeps.append(float(dt)))

    write_sizes: list[int] = []
    read_sizes: list[int] = []
    orig_open = builtins.open

    class _FlakyRW:
        def __init__(self, fh):
            self._fh = fh
            self._wc = 0
            self._rc = 0
            self._failed_w = False
            self._failed_r = False

        def write(self, b):
            self._wc += 1
            write_sizes.append(len(b))
            if len(b) == CHUNK and not self._failed_w:
                self._failed_w = True
                raise OSError(errno.ENOMEM, "transient save oom")
            return self._fh.write(b)

        def readinto(self, b):
            self._rc += 1
            read_sizes.append(len(b))
            if self._rc == 2 and not self._failed_r:
                self._failed_r = True
                raise OSError(errno.ENOMEM, "transient read oom")
            return self._fh.readinto(b)

        def __getattr__(self, name):
            return getattr(self._fh, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._fh.__exit__(*exc)

    dst = tmp_path / "layer000.pt"
    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, mode="r", *a, **kw: _FlakyRW(orig_open(path, mode, *a, **kw))
        if Path(path).parent == tmp_path
        else orig_open(path, mode, *a, **kw),
    )
    sha = atomic_hash_torch_save(payload, dst)
    monkeypatch.setattr(builtins, "open", orig_open)

    assert dst.is_file() and not list(tmp_path.glob("*.tmp"))
    assert sha == hashlib.sha256(dst.read_bytes()).hexdigest()
    assert max(write_sizes) <= CHUNK and CHUNK in write_sizes
    assert max(read_sizes) <= CHUNK
    assert len(sleeps) == 2

    # Happy-path tell() hygiene: base_pos is queried once per call, not per 256 KiB chunk.
    big_blob = _pattern_bytes(3 * CHUNK + 17)
    tell_n = [0]

    class _TellSpyFH:
        def __init__(self, fh):
            self._fh = fh

        def tell(self):
            tell_n[0] += 1
            return self._fh.tell()

        def __getattr__(self, name):
            return getattr(self._fh, name)

    tell_path = tmp_path / "tell_hygiene.bin"
    with open(tell_path, "wb") as raw_w:
        spy_w = _TellSpyFH(raw_w)
        px = _ChunkedFileProxy(spy_w)
        assert px.write(big_blob) == len(big_blob)
        px.flush()
    assert tell_n[0] == 1

    tell_n[0] = 0
    with open(tell_path, "rb") as raw_r:
        assert _sha256_stream(_TellSpyFH(raw_r)) == hashlib.sha256(big_blob).hexdigest()
    assert tell_n[0] == 1

    tell_n[0] = 0
    with open(tell_path, "rb") as raw_r:
        buf_big = bytearray(len(big_blob))
        assert _ChunkedFileReader(_TellSpyFH(raw_r)).readinto(buf_big) == len(big_blob)
        assert bytes(buf_big) == big_blob
    assert tell_n[0] == 1

    # Verified streaming loaders in hout_plan recover across transient ENOMEM in BOTH SHA-256 and torch.load
    # without ever calling read_bytes_chunked.
    monkeypatch.setattr(
        fq_header, "read_bytes_chunked", lambda *_a, **_kw: pytest.fail("streaming loader must not call read_bytes_chunked")
    )
    load_read_sizes: list[int] = []
    sleeps.clear()

    class _FlakyReadOnly:
        def __init__(self, fh):
            self._fh = fh
            self._rc = 0
            self._failed_big = False

        def readinto(self, b):
            self._rc += 1
            load_read_sizes.append(len(b))
            # Inject ENOMEM both during _sha256_stream (call 2) and during torch.load's large tensor readinto.
            if self._rc == 2:
                raise OSError(errno.ENOMEM, "transient sha oom")
            if self._rc > 5 and len(b) == CHUNK and not self._failed_big:
                self._failed_big = True
                raise OSError(errno.ENOMEM, "transient torch.load oom")
            return self._fh.readinto(b)

        def __getattr__(self, name):
            return getattr(self._fh, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._fh.__exit__(*exc)

    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, mode="r", *a, **kw: _FlakyReadOnly(orig_open(path, mode, *a, **kw))
        if Path(path) == dst
        else orig_open(path, mode, *a, **kw),
    )
    loaded = _load_verified_torch(dst, sha)
    assert torch.equal(loaded["dense"]["w"], payload["dense"]["w"])
    assert max(load_read_sizes) <= CHUNK and CHUNK in load_read_sizes
    assert len(sleeps) == 2  # 1 in _sha256_stream + 1 in _ChunkedFileReader.readinto

    sleeps.clear()
    assert _verify_existing_merged_layer(dst, sha) == sha
    assert len(sleeps) == 2
    monkeypatch.setattr(builtins, "open", orig_open)

    with pytest.raises(HoutError, match="sha256 differs"):
        _load_verified_torch(dst, "0" * 64)

    # Exhausted ENOMEM in _ChunkedFileProxy, _ChunkedFileReader, and _sha256_stream fails closed and cleans .tmp.
    sleeps.clear()
    monkeypatch.setattr(subprocess_orch, "_ENOMEM_MAX_RETRIES", 3)

    class _AlwaysOomProxyTarget:
        def write(self, _b):
            raise OSError(errno.ENOMEM, "oom")

        def readinto(self, _b):
            raise OSError(errno.ENOMEM, "oom")

    proxy = _ChunkedFileProxy(_AlwaysOomProxyTarget())
    with pytest.raises(OSError) as ei_p:
        proxy.write(b"x" * 1024)
    assert ei_p.value.errno == errno.ENOMEM
    assert len(sleeps) == 3

    sleeps.clear()
    reader = _ChunkedFileReader(_AlwaysOomProxyTarget())
    with pytest.raises(OSError) as ei_r:
        reader.readinto(bytearray(1024))
    assert ei_r.value.errno == errno.ENOMEM
    assert len(sleeps) == 3

    sleeps.clear()
    with pytest.raises(OSError) as ei_s:
        _sha256_stream(_AlwaysOomProxyTarget())
    assert ei_s.value.errno == errno.ENOMEM
    assert len(sleeps) == 3

    class _FailSaveFH:
        def __init__(self, fh):
            self._fh = fh

        def write(self, _b):
            raise OSError(errno.ENOMEM, "oom")

        def __getattr__(self, name):
            return getattr(self._fh, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._fh.__exit__(*exc)

    dst_fail = tmp_path / "fail.pt"
    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, mode="r", *a, **kw: _FailSaveFH(orig_open(path, mode, *a, **kw))
        if Path(path).parent == tmp_path
        else orig_open(path, mode, *a, **kw),
    )
    with pytest.raises(OSError) as ei_save:
        atomic_hash_torch_save(payload, dst_fail)
    monkeypatch.setattr(builtins, "open", orig_open)
    assert ei_save.value.errno == errno.ENOMEM
    assert not dst_fail.exists() and not list(tmp_path.glob("*.tmp"))


def test_planted_fault_partial_advance_enomem_recovery_and_unrecoverable_seek_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planted-fault proof: partial-advance ENOMEM restores exact byte-for-byte data via seek/lseek,
    and unrecoverable seek()/flush() errors fail closed instead of silently corrupting."""
    payload = _pattern_bytes(2 * CHUNK + 137)
    expected_sha = hashlib.sha256(payload).hexdigest()

    for mod in (fq_header, stats_repo, sens_chunk, subprocess_orch):
        monkeypatch.setattr(mod.time, "sleep", lambda _dt: None)

    # 1. header.write_bytes_chunked: write 4096 bytes advancing OS fd BEFORE raising ENOMEM.
    #    Without lseek(fd, file_pos), the retry would duplicate 4096 bytes and corrupt the file.
    dst_hdr = tmp_path / "partial_hdr.bin"
    orig_write = os.write
    w_calls = [0]

    def _partial_os_write(fd, data):
        w_calls[0] += 1
        if w_calls[0] == 2:
            orig_write(fd, bytes(data[:4096]))  # advance fd by 4096 bytes!
            raise OSError(errno.ENOMEM, "partial advance write oom")
        return orig_write(fd, data)

    monkeypatch.setattr(fq_header.os, "write", _partial_os_write)
    fq_header.write_bytes_chunked(dst_hdr, payload)
    monkeypatch.setattr(fq_header.os, "write", orig_write)
    assert dst_hdr.read_bytes() == payload

    # 2. header.read_bytes_chunked, header.file_sha256, stats_repo.file_sha256:
    #    read 4096 bytes advancing OS fd BEFORE raising ENOMEM.
    #    Without lseek(fd, pos), the retry would skip 4096 bytes and corrupt output/hash!
    orig_read = os.read
    for mod in (fq_header, stats_repo):
        r_calls = [0]

        def _partial_os_read(fd, n, _orig=orig_read, _calls=r_calls):
            _calls[0] += 1
            if _calls[0] == 2:
                _orig(fd, min(4096, int(n)))  # advance fd by 4096 bytes!
                raise OSError(errno.ENOMEM, "partial advance read oom")
            return _orig(fd, n)

        monkeypatch.setattr(mod.os, "read", _partial_os_read)
        assert mod.file_sha256(dst_hdr) == expected_sha
        if mod is fq_header:
            r_calls[0] = 0
            assert bytes(fq_header.read_bytes_chunked(dst_hdr)) == payload
        monkeypatch.setattr(mod.os, "read", orig_read)

    # 3. sens_chunk._write_all_chunked & _readinto_full + subprocess_orch._ChunkedFileProxy & _ChunkedFileReader & _sha256_stream:
    #    mock advances real file pointer by 4096 bytes BEFORE raising ENOMEM.
    class _PartialAdvanceFH:
        def __init__(self, fh, *, fail_seek: bool = False, fail_flush_eio: bool = False):
            self._fh = fh
            self._wc = 0
            self._rc = 0
            self._fail_seek = fail_seek
            self._fail_flush_eio = fail_flush_eio

        def write(self, b):
            self._wc += 1
            if self._wc == 2:
                self._fh.write(b[:4096])  # advance file pointer before failing!
                raise OSError(errno.ENOMEM, "partial advance write oom")
            return self._fh.write(b)

        def readinto(self, b):
            self._rc += 1
            if self._rc == 2:
                mv = memoryview(b).cast("B")
                self._fh.readinto(mv[:4096])  # advance file pointer before failing!
                raise OSError(errno.ENOMEM, "partial advance read oom")
            return self._fh.readinto(b)

        def seek(self, pos, whence=os.SEEK_SET):
            if self._fail_seek:
                raise OSError(errno.EIO, "unrecoverable seek error")
            return self._fh.seek(pos, whence)

        def flush(self):
            if self._fail_flush_eio:
                raise OSError(errno.EIO, "unrecoverable flush error")
            return self._fh.flush()

        def __getattr__(self, name):
            return getattr(self._fh, name)

    # sens_chunk recovery
    p_sc = tmp_path / "partial_sc.bin"
    with open(p_sc, "wb") as raw_w:
        _write_all_chunked(_PartialAdvanceFH(raw_w), memoryview(payload))
    assert p_sc.read_bytes() == payload

    out_buf = bytearray(len(payload))
    with open(p_sc, "rb") as raw_r:
        got_n = _readinto_full(_PartialAdvanceFH(raw_r), memoryview(out_buf))
    assert got_n == len(payload) and bytes(out_buf) == payload

    # subprocess_orch recovery (_ChunkedFileProxy, _ChunkedFileReader, _sha256_stream)
    p_so = tmp_path / "partial_so.bin"
    with open(p_so, "wb") as raw_w:
        proxy = _ChunkedFileProxy(_PartialAdvanceFH(raw_w))
        assert proxy.write(payload) == len(payload)
        proxy.flush()
    assert p_so.read_bytes() == payload

    out_buf2 = bytearray(len(payload))
    with open(p_so, "rb") as raw_r:
        reader = _ChunkedFileReader(_PartialAdvanceFH(raw_r))
        assert reader.readinto(out_buf2) == len(payload)
    assert bytes(out_buf2) == payload

    with open(p_so, "rb") as raw_r:
        assert _sha256_stream(_PartialAdvanceFH(raw_r)) == expected_sha

    # Unrecoverable seek() or flush() failure MUST fail closed (never swallowed into silent corruption).
    for fail_kw in ({"fail_seek": True}, {"fail_flush_eio": True}):
        with open(tmp_path / "fail_sc.bin", "wb") as raw_w:
            with pytest.raises(OSError) as ei_sc:
                _write_all_chunked(_PartialAdvanceFH(raw_w, **fail_kw), memoryview(payload))
            assert ei_sc.value.errno == errno.EIO

        with open(tmp_path / "fail_so.bin", "wb") as raw_w:
            with pytest.raises(OSError) as ei_so:
                _ChunkedFileProxy(_PartialAdvanceFH(raw_w, **fail_kw)).write(payload)
            assert ei_so.value.errno == errno.EIO

    # Read-side unrecoverable seek() failure also fails closed.
    with open(p_sc, "rb") as raw_r:
        with pytest.raises(OSError) as ei_rs:
            _readinto_full(_PartialAdvanceFH(raw_r, fail_seek=True), memoryview(bytearray(len(payload))))
        assert ei_rs.value.errno == errno.EIO

    with open(p_so, "rb") as raw_r:
        with pytest.raises(OSError) as ei_rr:
            _ChunkedFileReader(_PartialAdvanceFH(raw_r, fail_seek=True)).readinto(bytearray(len(payload)))
        assert ei_rr.value.errno == errno.EIO


def test_flush_time_enomem_retry_on_buffered_tail_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_write_all_chunked and _ChunkedFileProxy.flush()/close()/atomic_hash_torch_save retry ENOMEM on flush()."""
    sleeps: list[float] = []
    monkeypatch.setattr(sens_chunk.time, "sleep", lambda dt: sleeps.append(float(dt)))

    tail = b"buffered-tail-bytes-" * 100  # 2,000 B < 8 KiB BufferedWriter buffer

    class _FlakyFlushFH:
        def __init__(self, fh, fail_count: int):
            self._fh = fh
            self._remaining = int(fail_count)
            self.flush_calls = 0

        def flush(self):
            self.flush_calls += 1
            if self._remaining > 0:
                self._remaining -= 1
                raise OSError(errno.ENOMEM, "flush oom on buffered tail")
            return self._fh.flush()

        def __getattr__(self, name):
            return getattr(self._fh, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._fh.__exit__(*exc)

    # 1. sens_chunk._write_all_chunked retries flush() ENOMEM on small buffered tail.
    p1 = tmp_path / "tail_sc.bin"
    with open(p1, "wb") as raw_w:
        ff = _FlakyFlushFH(raw_w, fail_count=2)
        _write_all_chunked(ff, memoryview(tail))
        assert ff.flush_calls == 3
    assert p1.read_bytes() == tail
    assert len(sleeps) == 2

    # 2. _ChunkedFileProxy.flush() and .close() retry flush() ENOMEM cleanly.
    sleeps.clear()
    p2 = tmp_path / "tail_proxy.bin"
    raw_w2 = open(p2, "wb")
    ff2 = _FlakyFlushFH(raw_w2, fail_count=2)
    proxy = _ChunkedFileProxy(ff2)
    proxy.write(tail)
    proxy.flush()
    assert ff2.flush_calls == 3
    assert len(sleeps) == 2
    # close() also retries flush() ENOMEM before closing underlying handle.
    ff2._remaining = 1
    proxy.write(b"END")
    proxy.close()
    assert raw_w2.closed
    assert p2.read_bytes() == tail + b"END"
    assert len(sleeps) == 3

    # 3. atomic_hash_torch_save retries flush()-time ENOMEM on buffered tail bytes.
    sleeps.clear()
    orig_open = builtins.open
    dst_pt = tmp_path / "flush_save.pt"
    tiny_obj = {"dense": {"v": torch.arange(16, dtype=torch.float32)}}
    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, mode="r", *a, **kw: _FlakyFlushFH(orig_open(path, mode, *a, **kw), fail_count=2)
        if Path(path).parent == tmp_path
        else orig_open(path, mode, *a, **kw),
    )
    sha = atomic_hash_torch_save(tiny_obj, dst_pt)
    monkeypatch.setattr(builtins, "open", orig_open)
    assert sha == hashlib.sha256(dst_pt.read_bytes()).hexdigest()
    assert len(sleeps) == 2

    # 4. Exhausted flush() ENOMEM fails closed.
    sleeps.clear()
    monkeypatch.setattr(sens_chunk, "_ENOMEM_MAX_RETRIES", 2)
    monkeypatch.setattr(subprocess_orch, "_ENOMEM_MAX_RETRIES", 2)
    with open(tmp_path / "tail_fail1.bin", "wb") as raw_w:
        with pytest.raises(OSError) as ei1:
            _write_all_chunked(_FlakyFlushFH(raw_w, fail_count=10), memoryview(tail))
        assert ei1.value.errno == errno.ENOMEM
    assert len(sleeps) == 2

    sleeps.clear()
    with open(tmp_path / "tail_fail2.bin", "wb") as raw_w:
        px = _ChunkedFileProxy(_FlakyFlushFH(raw_w, fail_count=10))
        px.write(tail)
        with pytest.raises(OSError) as ei2:
            px.flush()
        assert ei2.value.errno == errno.ENOMEM
    assert len(sleeps) == 2


def test_fdatasync_before_dontneed_incremental_offsets_and_sha256_env_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fdatasync precedes POSIX_FADV_DONTNEED on dirty write pages, periodic eviction uses
    incremental non-overlapping ranges [last_evicted, pos - last_evicted], and file_sha256 does NOT
    call DONTNEED when FITQ_CONVERT_FADVISE_DONTNEED is unset or off."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        pytest.skip("posix_fadvise unavailable")

    events: list[tuple] = []
    orig_fdatasync = getattr(os, "fdatasync", None)

    def _spy_fdatasync(fd: int) -> None:
        events.append(("fdatasync", fd))
        if orig_fdatasync is not None:
            orig_fdatasync(fd)

    def _spy_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        events.append(("fadvise", fd, offset, length, advice))

    monkeypatch.setattr(os, "fdatasync", _spy_fdatasync, raising=False)
    monkeypatch.setattr(os, "posix_fadvise", _spy_fadvise)
    monkeypatch.delenv("FITQ_CONVERT_FADVISE_DONTNEED", raising=False)

    # 1. Small files (< _FADVISE_INTERVAL_BYTES) without ENOMEM emit zero DONTNEED calls.
    small = tmp_path / "small.bin"
    fq_header.write_bytes_chunked(small, b"hello" * 100)
    assert fq_header.file_sha256(small) == stats_repo.file_sha256(small)
    assert bytes(fq_header.read_bytes_chunked(small)) == b"hello" * 100
    assert events == []

    # 2. Large write stream (>= 2 * interval + tail): fdatasync ALWAYS precedes DONTNEED,
    #    and ranges are incremental non-overlapping: (0, CHUNK), (CHUNK, CHUNK), (2*CHUNK, 0).
    monkeypatch.setattr(fq_header, "_FADVISE_INTERVAL_BYTES", CHUNK)
    monkeypatch.setattr(stats_repo, "_FADVISE_INTERVAL_BYTES", CHUNK)
    big_payload = _pattern_bytes(2 * CHUNK + 33)
    expected_big_sha = hashlib.sha256(big_payload).hexdigest()
    big = tmp_path / "big.bin"

    fq_header.write_bytes_chunked(big, big_payload)
    assert len(events) == 6  # 3 pairs of (fdatasync, fadvise)
    for idx in range(0, 6, 2):
        assert events[idx][0] == "fdatasync"
        assert events[idx + 1][0] == "fadvise"
        assert events[idx][1] == events[idx + 1][1]
        assert events[idx + 1][4] == os.POSIX_FADV_DONTNEED
    write_ranges = [(e[2], e[3]) for e in events if e[0] == "fadvise"]
    assert write_ranges == [(0, CHUNK), (CHUNK, CHUNK), (2 * CHUNK, 0)]

    # 3. file_sha256 MUST NOT call DONTNEED when FITQ_CONVERT_FADVISE_DONTNEED is unset or off!
    events.clear()
    assert fq_header.file_sha256(big) == expected_big_sha
    assert stats_repo.file_sha256(big) == expected_big_sha
    assert events == []

    monkeypatch.setenv("FITQ_CONVERT_FADVISE_DONTNEED", "0")
    assert fq_header.file_sha256(big) == expected_big_sha
    assert stats_repo.file_sha256(big) == expected_big_sha
    assert bytes(fq_header.read_bytes_chunked(big)) == big_payload
    assert events == []

    # 4. When FITQ_CONVERT_FADVISE_DONTNEED=1 is explicitly set, file_sha256 and read_bytes_chunked
    #    evict incrementally with non-overlapping ranges (and no fdatasync on read-only FDs).
    monkeypatch.setenv("FITQ_CONVERT_FADVISE_DONTNEED", "1")
    for fn in (fq_header.file_sha256, stats_repo.file_sha256, fq_header.read_bytes_chunked):
        events.clear()
        fn(big)
        assert all(e[0] == "fadvise" for e in events)
        assert [(e[2], e[3]) for e in events] == [(0, CHUNK), (CHUNK, CHUNK), (2 * CHUNK, 0)]

    # 5. Write-side ENOMEM recovery in DiskActSpill.put and _ChunkedFileProxy calls fdatasync before DONTNEED.
    monkeypatch.delenv("FITQ_CONVERT_FADVISE_DONTNEED", raising=False)
    monkeypatch.setattr(sens_chunk.time, "sleep", lambda _dt: None)
    monkeypatch.setattr(subprocess_orch.time, "sleep", lambda _dt: None)

    events.clear()
    spill = DiskActSpill(tmp_path / "spill_sync")
    spill.put(0, torch.randn((8, 16), dtype=torch.bfloat16))
    assert [e[0] for e in events] == ["fdatasync", "fadvise"]
    assert events[0][1] == events[1][1]

    events.clear()
    p_px = tmp_path / "proxy_sync.bin"
    with open(p_px, "wb") as raw_w:
        failed_once = [False]

        class _OneWriteOom:
            def write(self, b):
                if not failed_once[0]:
                    failed_once[0] = True
                    raise OSError(errno.ENOMEM, "oom")
                return raw_w.write(b)

            def __getattr__(self, name):
                return getattr(raw_w, name)

        px = _ChunkedFileProxy(_OneWriteOom())
        px.write(b"abc" * 1024)
        px.flush()
    assert [e[0] for e in events] == ["fdatasync", "fadvise"]
    assert events[0][1] == events[1][1]

    # DiskHistorySpill deferred write eviction also calls fdatasync before DONTNEED.
    events.clear()

    class _HistEvictArch:
        def history_refs(self, a: int):
            return {"carry": [a]}

    hspill = DiskHistorySpill(tmp_path / "hspill_sync", _HistEvictArch(), 2, 16, evict_threshold_bytes=64)
    hspill.begin_entry(0, 2, 4, torch.bfloat16)
    hspill.write_rows(0, 0, 2, torch.zeros((2, 4, 16), dtype=torch.bfloat16))
    hspill.finish_entry(0)
    hspill.begin_entry(1, 2, 4, torch.bfloat16)
    hspill.write_rows(1, 0, 2, torch.zeros((2, 4, 16), dtype=torch.bfloat16))
    hspill.finish_entry(1)
    assert [e[0] for e in events] == ["fdatasync", "fadvise"]
    assert events[0][1] == events[1][1]


def test_atomic_hash_torch_save_byte_identical_to_stock_and_streaming_loaders_zero_full_buffer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """atomic_hash_torch_save produces byte-identical output to stock file-handle torch.save, and
    streaming loaders (_load_verified_torch, _verify_existing_merged_layer, load_hout_safetensors_layer,
    export_hout_to_safetensors) do NOT call read_bytes_chunked or st_save on the normal path."""
    payload = {
        "dense": {
            "q": torch.randn((320, 320), generator=torch.Generator().manual_seed(123), dtype=torch.float32),
            "k": torch.arange(1024, dtype=torch.float32),
        }
    }
    dst_stock = tmp_path / "stock.pt"
    dst_atomic = tmp_path / "atomic.pt"

    with open(dst_stock, "w+b") as fh:
        torch.save(payload, fh)
        fh.flush()
    sha = atomic_hash_torch_save(payload, dst_atomic)

    stock_bytes = dst_stock.read_bytes()
    atomic_bytes = dst_atomic.read_bytes()
    assert atomic_bytes == stock_bytes
    assert sha == hashlib.sha256(stock_bytes).hexdigest()

    # Guard: normal streaming paths must NEVER invoke read_bytes_chunked or write_bytes_chunked or st_save.
    import safetensors.torch as st_torch

    monkeypatch.setattr(
        fq_header, "read_bytes_chunked", lambda *_a, **_kw: pytest.fail("unexpected read_bytes_chunked on streaming path")
    )
    monkeypatch.setattr(
        fq_header, "write_bytes_chunked", lambda *_a, **_kw: pytest.fail("unexpected write_bytes_chunked on streaming path")
    )
    monkeypatch.setattr(
        st_torch, "save", lambda *_a, **_kw: pytest.fail("unexpected safetensors.torch.save in-RAM materialization")
    )

    loaded = _load_verified_torch(dst_atomic, sha)
    assert torch.equal(loaded["dense"]["q"], payload["dense"]["q"])
    assert torch.equal(loaded["dense"]["k"], payload["dense"]["k"])
    assert _verify_existing_merged_layer(dst_atomic, sha) == sha

    # Normal safetensors save + load + re-export stay strictly streaming via save_file / safe_open.
    t = torch.randn((128, 128), generator=torch.Generator().manual_seed(7), dtype=torch.float32)
    sym = (t @ t.T).contiguous()
    packed_t, pmeta = hout_pack.pack_hout_tensor(sym, name="dense.q")

    st_dst = tmp_path / "layer-000.safetensors"
    n_bytes, st_sha = hout_pack._atomic_save_safetensors(
        {"dense.q": packed_t}, st_dst, metadata={"format": "test"}
    )
    assert n_bytes == st_dst.stat().st_size
    assert st_sha == hashlib.sha256(st_dst.read_bytes()).hexdigest()

    file_meta = {
        "sha256": st_sha,
        "has_experts": False,
        "tensors": {"dense.q": {"kind": "dense", "name": "q", **pmeta}},
    }
    loaded_st = hout_pack.load_hout_safetensors_layer(
        st_dst, file_meta, unpack=True, verify=True, verify_file_sha=True
    )
    assert torch.equal(loaded_st["dense"]["q"], sym)


def test_hout_pack_scoped_fallbacks_and_export_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _atomic_save_safetensors, load_hout_safetensors_layer, and export_hout_to_safetensors
    fall back to bounded chunked streaming ONLY on ENOMEM/ENODEV/EINVAL (+ matching SafetensorError),
    preserve dense_subset bounds, and fail closed on other errors."""
    import safetensors
    import safetensors.torch as st_torch

    g = torch.Generator().manual_seed(7)
    t1 = torch.randn((256, 256), generator=g, dtype=torch.float32)
    sym1 = (t1 @ t1.T).contiguous()
    t2 = torch.randn((128, 128), generator=g, dtype=torch.float32)
    sym2 = (t2 @ t2.T).contiguous()

    # Build a legacy .pt H_out dir and export to safetensors via streaming _ChunkedFileReader + save_file.
    pt_dir = tmp_path / "pt_hout"
    pt_dir.mkdir()
    pt_sha = atomic_hash_torch_save({"dense": {"q": sym1, "k": sym2}}, pt_dir / "layer000.pt")
    (pt_dir / "manifest.json").write_text(
        json.dumps({"builder": "test", "version": 2, "files": {"layer000.pt": pt_sha}}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        fq_header, "read_bytes_chunked", lambda *_a, **_kw: pytest.fail("must not read whole shard into RAM")
    )
    monkeypatch.setattr(
        st_torch, "save", lambda *_a, **_kw: pytest.fail("must not materialize whole shard bytes in RAM")
    )

    # 1. Force save_file to fail with SafetensorError(Cannot allocate memory) -> falls back to streaming chunked write.
    st_dir = tmp_path / "st_hout"
    write_sizes: list[int] = []
    orig_write = os.write

    def _spy_write(fd, data):
        write_sizes.append(len(data))
        return orig_write(fd, data)

    monkeypatch.setattr(fq_header.os, "write", _spy_write)
    monkeypatch.setattr(
        st_torch,
        "save_file",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            safetensors.SafetensorError("Error while serializing: Cannot allocate memory (os error 12)")
        ),
    )
    exp = hout_pack.export_hout_to_safetensors(pt_dir, st_dir)
    monkeypatch.setattr(fq_header.os, "write", orig_write)
    assert write_sizes and max(write_sizes) <= CHUNK

    shard_p = st_dir / "layer-000.safetensors"
    file_meta = exp["manifest"]["files"]["layer-000.safetensors"]
    assert file_meta["bytes"] == shard_p.stat().st_size
    assert file_meta["sha256"] == hashlib.sha256(shard_p.read_bytes()).hexdigest()

    # Non-fallback errors on save_file (e.g., EACCES / ENOSPC / unrelated SafetensorError) propagate immediately.
    monkeypatch.setattr(
        st_torch, "save_file", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EACCES, "denied"))
    )
    with pytest.raises(OSError) as ei_acc:
        hout_pack._atomic_save_safetensors({"a": torch.zeros(4)}, tmp_path / "denied.safetensors")
    assert ei_acc.value.errno == errno.EACCES

    monkeypatch.setattr(
        st_torch,
        "save_file",
        lambda *_a, **_kw: (_ for _ in ()).throw(safetensors.SafetensorError("Error while serializing: disk full")),
    )
    with pytest.raises(safetensors.SafetensorError):
        hout_pack._atomic_save_safetensors({"a": torch.zeros(4)}, tmp_path / "full.safetensors")

    # 2. load_hout_safetensors_layer fallback on ENOMEM/ENODEV/EINVAL + mmap SafetensorError uses
    #    _ChunkedSafeOpen (bounded reads, honors dense_subset without reading unrequested tensors!).
    for exc in (
        OSError(errno.ENOMEM, "mmap oom"),
        OSError(errno.ENODEV, "mmap enodev"),
        OSError(errno.EINVAL, "mmap einval"),
        safetensors.SafetensorError("Error while deserializing: mmap failed: Cannot allocate memory"),
    ):
        monkeypatch.setattr(safetensors, "safe_open", lambda *_a, _e=exc, **_kw: (_ for _ in ()).throw(_e))
        loaded_sub = hout_pack.load_hout_safetensors_layer(
            shard_p, file_meta, unpack=True, dense_subset={"k"}, verify=True, verify_file_sha=True
        )
        assert set(loaded_sub["dense"].keys()) == {"k"}
        assert torch.equal(loaded_sub["dense"]["k"], sym2)

    # Non-fallback errors on safe_open (EACCES, corrupt-header SafetensorError) propagate immediately.
    monkeypatch.setattr(
        safetensors, "safe_open", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EACCES, "denied"))
    )
    with pytest.raises(OSError) as ei_open_acc:
        hout_pack.load_hout_safetensors_layer(shard_p, file_meta, unpack=True, verify=True, verify_file_sha=False)
    assert ei_open_acc.value.errno == errno.EACCES

    monkeypatch.setattr(
        safetensors,
        "safe_open",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            safetensors.SafetensorError("Error while deserializing header: header too large")
        ),
    )
    with pytest.raises(safetensors.SafetensorError):
        hout_pack.load_hout_safetensors_layer(shard_p, file_meta, unpack=True, verify=True, verify_file_sha=False)

    # 3. export_hout_to_safetensors(src_is_st=True) also falls back cleanly when safe_open raises ENOMEM.
    monkeypatch.setattr(
        safetensors, "safe_open", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOMEM, "mmap oom"))
    )
    monkeypatch.setattr(
        st_torch,
        "save_file",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOMEM, "write oom")),
    )
    reexp_dir = tmp_path / "reexp_hout"
    reexp = hout_pack.export_hout_to_safetensors(st_dir, reexp_dir)
    re_meta = reexp["manifest"]["files"]["layer-000.safetensors"]
    loaded_re = hout_pack.load_hout_safetensors_layer(
        reexp_dir / "layer-000.safetensors", re_meta, unpack=True, verify=True, verify_file_sha=True
    )
    assert torch.equal(loaded_re["dense"]["q"], sym1)
    assert torch.equal(loaded_re["dense"]["k"], sym2)
