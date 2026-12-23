# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for bounded-thread parallel & pipelined ExactStream assembly in DirectWriter and WritePool."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from fitq.format import exact_stream, writer
from fitq.format.header import HxFormatError, MANIFEST_NAME
from fitq.format.records import ExactTensor
from fitq.format.safetensors_v2 import ALIGN_V2, SHARD_ALIGN_V2, is_pad_tensor_name
from tests.test_fitq2_safetensors import NAMES_01, _meta_v2, _sample_v2_bundle, fitq_read


def _write_raw_bin(path: Path, nbytes: int, seed: int) -> Path:
    """Write deterministic pseudo-random bytes of length ``nbytes`` in bounded 4 MiB chunks."""
    rng = np.random.default_rng(seed)
    chunk = 4 << 20
    rem = int(nbytes)
    with open(path, "wb") as f:
        while rem > 0:
            take = min(chunk, rem)
            f.write(rng.integers(0, 256, size=take, dtype=np.uint8).tobytes())
            rem -= take
    return path


def _make_disk_streams(root: Path, specs: list[tuple[str, tuple[int, int], int, int]]) -> list[writer.ExactStream]:
    """Create ``ExactStream`` descriptors backed by deterministic binary files (including non-zero offsets)."""
    streams: list[writer.ExactStream] = []
    for idx, (name, shape, pre_pad, seed) in enumerate(specs):
        nbytes = int(shape[0]) * int(shape[1]) * 2  # BF16
        p = root / f"src_{idx}.bin"
        rng = np.random.default_rng(seed)
        with open(p, "wb") as f:
            if pre_pad:
                f.write(b"\x5a" * pre_pad)
            rem = nbytes
            while rem > 0:
                take = min(4 << 20, rem)
                f.write(rng.integers(0, 256, size=take, dtype=np.uint8).tobytes())
                rem -= take
            f.write(b"\xa5" * 17)  # trailing sentinel bytes outside DiskPartRef extent
        ref = writer.DiskPartRef(str(p), nbytes, pre_pad)
        streams.append(writer.ExactStream(name=name, role="table", shape=shape, source=ref, dtype="BF16"))
    return streams


def _dir_file_map(folder: Path) -> dict[str, bytes]:
    return {
        p.name: p.read_bytes()
        for p in sorted(folder.iterdir())
        if p.is_file()
    }


def _check_16k_alignment(folder: Path) -> None:
    man = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    for sm in man["meta"]["shards"]:
        sp = folder / sm["file"]
        raw = sp.read_bytes()
        assert len(raw) % SHARD_ALIGN_V2 == 0, f"{sm['file']}: shard size {len(raw)} not {SHARD_ALIGN_V2}-aligned"
        hdr_len = struct.unpack("<Q", raw[:8])[0]
        data_off = 8 + hdr_len
        assert data_off % ALIGN_V2 == 0, f"{sm['file']}: data_offset {data_off} not {ALIGN_V2}-aligned"
        hdr = json.loads(raw[8:data_off].decode("utf-8"))
        for k, meta in hdr.items():
            if k == "__metadata__" or is_pad_tensor_name(k):
                continue
            lo, hi = meta["data_offsets"]
            if hi - lo >= ALIGN_V2:
                assert (data_off + lo) % ALIGN_V2 == 0, f"{sm['file']}:{k}: abs offset {data_off + lo} not {ALIGN_V2}-aligned"


def test_parallel_multi_shard_byte_exact_vs_serial(tmp_path: Path, monkeypatch):
    """Multi-tensor & multi-chunk ExactStreams produce 100% byte-for-byte identical shards, index, and manifest."""
    # Use a 256 KiB stream chunk so each 1.5 MiB tensor exercises 6+ streaming chunks without slow test I/O.
    monkeypatch.setattr(writer, "_STREAM_CHUNK_BYTES", 256 << 10)
    monkeypatch.setattr(exact_stream, "_PIPELINE_MIN_BYTES", 512 << 10)

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    specs = [
        ("table.shard0.weight", (768, 1024), 0, 101),       # 1.5 MiB (6 chunks)
        ("table.shard1.weight", (1024, 1024), 123, 202),    # 2.0 MiB (8 chunks, unaligned source offset)
        ("table.shard2.weight", (640, 1024), 4096, 303),    # 1.25 MiB
        ("table.shard3.weight", (512, 1024), 7, 404),       # 1.0 MiB
        ("table.shard4.weight", (896, 1024), 512, 505),     # 1.75 MiB
    ]
    streams = _make_disk_streams(src_dir, specs)
    small_exact = [
        ExactTensor("model.norm.weight", torch.arange(256, dtype=torch.bfloat16), role="norm"),
        ExactTensor("model.embed_scale.weight", torch.ones(128, dtype=torch.float32), role="norm"),
    ]
    bundle_recs, _ = _sample_v2_bundle()
    # Interleave small exact tensors, packed records, and large ExactStreams.
    all_recs = [small_exact[0], streams[0], bundle_recs[0], streams[1], streams[2], small_exact[1], streams[3], streams[4]]

    out_serial = tmp_path / "out_serial"
    out_par2 = tmp_path / "out_par2"
    out_par4 = tmp_path / "out_par4"

    for out_dir, nw in ((out_serial, 1), (out_par2, 2), (out_par4, 4)):
        # shard_bytes=3 MiB forces multiple shards AND multiple ExactStreams sharing the same shard!
        dw = writer.DirectWriter(out_dir, NAMES_01, shard_bytes=3 << 20)
        planned = dw.plan_many(iter(all_recs), workers=nw)
        assert len(planned) == len(all_recs)
        dw.begin(_meta_v2())
        put_names = dw.put_many(iter(all_recs), workers=nw)
        assert put_names == planned
        dw.finish()
        _check_16k_alignment(out_dir)

    serial_files = _dir_file_map(out_serial)
    par2_files = _dir_file_map(out_par2)
    par4_files = _dir_file_map(out_par4)
    assert len([k for k in serial_files if k.endswith(".safetensors")]) >= 2
    assert par2_files == serial_files
    assert par4_files == serial_files

    with fitq_read(out_par4) as hx:
        for s in streams:
            got = hx.weight(s.name).view(torch.uint8).reshape(-1).numpy().tobytes()
            with open(s.source.path, "rb") as f:
                f.seek(s.source.offset)
                want = f.read(s.source.nbytes)
            assert got == want


def test_single_large_stream_pipelined_byte_exact(tmp_path: Path, monkeypatch):
    """Single multi-chunk ExactStream pipelined plan() + put() is byte-exact vs workers=1."""
    monkeypatch.setattr(writer, "_STREAM_CHUNK_BYTES", 256 << 10)
    monkeypatch.setattr(exact_stream, "_PIPELINE_MIN_BYTES", 512 << 10)

    src_dir = tmp_path / "single"
    src_dir.mkdir()
    streams = _make_disk_streams(src_dir, [("giant.table.weight", (1536, 1024), 77, 999)])  # 3 MiB = 12 chunks

    out_ser = tmp_path / "ser"
    out_pipe = tmp_path / "pipe"
    for out_dir, nw in ((out_ser, 1), (out_pipe, 4)):
        dw = writer.DirectWriter(out_dir, NAMES_01)
        dw.plan_many(streams, workers=nw)
        dw.begin(_meta_v2())
        dw.put_many(streams, workers=nw)
        dw.finish()
        _check_16k_alignment(out_dir)

    assert _dir_file_map(out_pipe) == _dir_file_map(out_ser)


def test_write_pool_parallel_exact_streams_byte_exact(tmp_path: Path, monkeypatch):
    """WritePool.plan() & WritePool.put() run ExactStream main_records in parallel and match single-thread output."""
    monkeypatch.setattr(writer, "_STREAM_CHUNK_BYTES", 256 << 10)
    monkeypatch.setattr(exact_stream, "_PIPELINE_MIN_BYTES", 512 << 10)

    records, _ = _sample_v2_bundle()
    src_pt = tmp_path / "L000.pt"
    writer.save_prepacked_source(src_pt, records, names=NAMES_01)

    tdir = tmp_path / "tables"
    tdir.mkdir()
    streams = _make_disk_streams(tdir, [
        ("ple.0.weight", (512, 1024), 0, 11),
        ("ple.1.weight", (640, 1024), 32, 22),
        ("ple.2.weight", (768, 1024), 64, 33),
        ("ple.3.weight", (512, 1024), 96, 44),
    ])

    def main_recs(file_names_fn):
        _ = file_names_fn()
        yield from streams

    out_1 = tmp_path / "wp_1"
    out_4 = tmp_path / "wp_4"
    for out_dir, env_w in ((out_1, "1"), (out_4, "4")):
        monkeypatch.setenv("FITQ_EXACT_STREAM_WORKERS", env_w)
        dw = writer.DirectWriter(out_dir, NAMES_01, shard_bytes=2 << 20)
        with writer.WritePool(dw, [src_pt], procs=1, threads=1) as pool:
            pool.plan(main_recs)
            dw.begin(_meta_v2())
            pool.put(main_recs)
        dw.finish()
        _check_16k_alignment(out_dir)

    assert _dir_file_map(out_4) == _dir_file_map(out_1)


@pytest.mark.parametrize("n_tensors,workers", [(1, 4), (4, 4), (2, 4)])
def test_tamper_detection_red_control_disk_stream(tmp_path: Path, monkeypatch, n_tensors: int, workers: int):
    """RED control: flipping 1 byte of an ExactStream source between plan() and put() MUST raise HxFormatError."""
    monkeypatch.setattr(writer, "_STREAM_CHUNK_BYTES", 128 << 10)
    monkeypatch.setattr(exact_stream, "_PIPELINE_MIN_BYTES", 256 << 10)

    src_dir = tmp_path / "tamper_src"
    src_dir.mkdir()
    specs = [(f"engram.{i}.weight", (512, 512), 16 * i, 700 + i) for i in range(n_tensors)]
    streams = _make_disk_streams(src_dir, specs)

    dw = writer.DirectWriter(tmp_path / "out", NAMES_01, shard_bytes=768 << 10)
    dw.plan_many(streams, workers=workers)
    dw.begin(_meta_v2())

    # Mutate exactly 1 byte inside the last stream's DiskPartRef payload!
    victim = streams[-1]
    victim_path = Path(victim.source.path)
    flip_off = int(victim.source.offset) + int(victim.source.nbytes) // 2
    with open(victim_path, "r+b") as f:
        f.seek(flip_off)
        orig_b = f.read(1)
        f.seek(flip_off)
        f.write(bytes([orig_b[0] ^ 0x01]))

    try:
        with pytest.raises(HxFormatError, match="planned bytes"):
            dw.put_many(streams, workers=workers)
    finally:
        dw.abort()


def test_tamper_detection_red_control_decoded_blockfp_streams(tmp_path: Path):
    """RED control: parallel decoded-row ExactStreams match serial AND catch 1-byte mutation between plan & put."""
    arrays = [
        np.arange(64 * 32, dtype=np.float32).reshape(64, 32) * (i + 1) * 0.25
        for i in range(4)
    ]
    # Make stream 2 overflow BF16 so it exercises the F32 fallback decision alongside BF16 streams.
    arrays[2][0, 0] = np.finfo(np.float32).max

    def make_streams():
        out = []
        for i, arr in enumerate(arrays):
            def _gen(a=arr):
                for r0 in range(0, a.shape[0], 16):
                    yield torch.from_numpy(a[r0:r0 + 16].copy())
            out.append(writer.ExactStream(f"blk.{i}.weight", "table", tuple(arr.shape), _gen, dtype=None))
        return out

    out_ser = tmp_path / "blk_ser"
    out_par = tmp_path / "blk_par"
    for out_dir, nw in ((out_ser, 1), (out_par, 4)):
        dw = writer.DirectWriter(out_dir, NAMES_01)
        dw.plan_many(make_streams(), workers=nw)
        assert dw.entries["blk.0.weight"]["dtype"] == "BF16"
        assert dw.entries["blk.2.weight"]["dtype"] == "F32"
        dw.begin(_meta_v2())
        dw.put_many(make_streams(), workers=nw)
        dw.finish()

    assert _dir_file_map(out_par) == _dir_file_map(out_ser)

    # Now mutate 1 element (> 1 BF16 ULP) between plan_many and put_many -> must fail loudly.
    dw_bad = writer.DirectWriter(tmp_path / "blk_bad", NAMES_01)
    dw_bad.plan_many(make_streams(), workers=4)
    dw_bad.begin(_meta_v2())
    arrays[1][33, 7] += 16.0
    try:
        with pytest.raises(HxFormatError, match="planned bytes"):
            dw_bad.put_many(make_streams(), workers=4)
    finally:
        dw_bad.abort()


def test_duplicate_and_invalid_worker_refusals(tmp_path: Path, monkeypatch):
    """Duplicate names and invalid worker counts fail loudly with HxFormatError."""
    src_dir = tmp_path / "dup"
    src_dir.mkdir()
    s0 = _make_disk_streams(src_dir, [("dup.weight", (64, 64), 0, 1)])[0]
    dw = writer.DirectWriter(tmp_path / "o1", NAMES_01)
    with pytest.raises(HxFormatError, match="added twice"):
        dw.plan_many([s0, s0], workers=2)
    dw.abort()

    dw2 = writer.DirectWriter(tmp_path / "o2", NAMES_01)
    with pytest.raises(HxFormatError, match="added twice"):
        dw2.plan_many([s0, ExactTensor("dup.weight", torch.zeros(64, 64, dtype=torch.bfloat16), role="table")], workers=2)
    dw2.abort()

    monkeypatch.setenv("FITQ_EXACT_STREAM_WORKERS", "0")
    with pytest.raises(HxFormatError, match=">= 1"):
        exact_stream.resolve_exact_workers()

    monkeypatch.setenv("FITQ_EXACT_STREAM_WORKERS", "notanint")
    with pytest.raises(HxFormatError, match="FITQ_EXACT_STREAM_WORKERS"):
        exact_stream.resolve_exact_workers()


def _read_vmrss_bytes() -> int | None:
    status = Path("/proc/self/status")
    if not status.is_file():
        return None
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


def test_bounded_host_rss_multi_hundred_mb_streaming(tmp_path: Path):
    """Streaming 4 x 96 MiB = 384 MiB across 4 threads stays tightly memory-bounded (never materializes tables)."""
    src_dir = tmp_path / "rss_src"
    src_dir.mkdir()
    # 4 x 96 MiB = 384 MiB of exact BF16 tables ([12288, 4096] * 2B = 96 MiB each)
    n_tensors = 4
    rows, cols = 12288, 4096
    nbytes = rows * cols * 2
    assert nbytes == (96 << 20)

    # Reuse one deterministic 4 MiB block to build the 4 source files quickly with tiny RAM.
    block = os.urandom(4 << 20)
    streams: list[writer.ExactStream] = []
    for i in range(n_tensors):
        p = src_dir / f"big_{i}.bin"
        with open(p, "wb") as f:
            for c in range(nbytes // len(block)):
                # Vary first byte per file so hashes are distinct
                f.write(bytes([(i * 37 + c) & 0xFF]) + block[1:])
        streams.append(
            writer.ExactStream(f"ple.shard{i}.weight", "table", (rows, cols), writer.DiskPartRef(str(p), nbytes, 0), "BF16")
        )
    del block

    rss_before = _read_vmrss_bytes()
    out_dir = tmp_path / "rss_out"
    dw = writer.DirectWriter(out_dir, NAMES_01, shard_bytes=200 << 20)
    dw.plan_many(streams, workers=4)
    rss_after_plan = _read_vmrss_bytes()
    dw.begin(_meta_v2())
    dw.put_many(streams, workers=4)
    rss_after_put = _read_vmrss_bytes()
    dw.finish()

    if rss_before is not None and rss_after_plan is not None and rss_after_put is not None:
        peak_delta = max(rss_after_plan - rss_before, rss_after_put - rss_before)
        # 4 worker threads x 8 MiB chunk buffers = 32 MiB theoretical bound; allow generous 128 MiB headroom
        # which is still strictly < 1/3 of the 384 MiB total tensor payload!
        assert peak_delta < (128 << 20), f"RSS grew by {peak_delta / (1 << 20):.1f} MiB while streaming 384 MiB"

    # Verify exact SHA-256 of first tensor in manifest against independent streaming hash.
    man = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    h = hashlib.sha256()
    with open(src_dir / "big_0.bin", "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    assert man["meta"]["tensor_sha256"]["ple.shard0.weight"] == h.hexdigest()
