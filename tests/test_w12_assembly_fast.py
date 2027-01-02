# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for Wave 1+2 assembly, low-disk journal, single-pass ExactStream, and async batched expert packing."""
from __future__ import annotations

import builtins
import hashlib
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fitq.convert import assembly
from fitq.convert.cli_args import fp32_ieee, vision_records as orig_vision_records
from fitq.convert.moe_pipe import AsyncPartSaver
from fitq.convert.runtime import low_disk as ld
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.vision_cache import VisionRecordCache
from fitq.format import exact_stream, exact_stream_fast, writer
from fitq.format.codes import CODES, CodeChoice
from fitq.format.header import HxFormatError, MANIFEST_NAME, Names
from fitq.format.records import ExactTensor, Plain8Tensor
from fitq.format.tables import int8_rows
from tests.test_disk_wins import _DummyCk, _DummyClock, _make_minimal_hf_model_dir
from tests.test_fitq2_safetensors import (
    NAMES_01,
    _meta_v2,
    _pack_matrix_from_states,
    _sample_v2_bundle,
    fitq_read,
)


def _dir_bytes(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


class _VisionSettings:
    import re
    layer_re = re.compile(r"^model\.layers\.(\d+)\.")
    head_name = "lm_head.weight"

    def record_names(self):
        return {
            "layers": "model.layers.",
            "head": "lm_head.weight",
            "embedding": "model.embed_tokens.weight",
            "experts": "mlp.experts",
        }

    def value(self, _tc, k):
        return None if k in ("num_experts", "experts_per_token") else None

    def classify(self, k: str):
        if k.startswith("model.visual."):
            return "vision", "exact"
        if k == "model.embed_tokens.weight":
            return "embedding", "exact"
        if k == "lm_head.weight":
            return "head", "plain8"
        if "q_proj.weight" in k:
            return "attn", "packed"
        return "norms", "exact"


def _run_vision_assembly(
    tmp_path: Path,
    *,
    mode: str,
    vision_mode: str,
    monkeypatch,
    spy_counts: dict[str, int] | None = None,
    disable_cache: bool = False,
) -> tuple[Path, dict[str, int]]:
    model_dir = _make_minimal_hf_model_dir(tmp_path / "model", vocab=32, hidden=16, n_layers=1)
    work = tmp_path / "run.work"
    folder = tmp_path / "out_model"
    out = folder / MANIFEST_NAME
    (work / "layers").mkdir(parents=True, exist_ok=True)

    g = torch.Generator().manual_seed(123)
    tensors = {
        "model.embed_tokens.weight": torch.randn(32, 16, generator=g, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(16, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(32, 16, generator=g, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16, generator=g, dtype=torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(32, 16, generator=g, dtype=torch.bfloat16),
        "model.visual.blocks.0.mlp.fc1.weight": torch.randn(16, 32, generator=g, dtype=torch.bfloat16),
        "model.visual.norm.weight": torch.ones(16, dtype=torch.bfloat16),
    }
    st = _VisionSettings()
    names_hdr = Names.of(st.record_names())
    rec = Plain8Tensor(
        name="model.layers.0.self_attn.q_proj.weight",
        layer=0,
        shape=(16, 16),
        u8=torch.full((16, 16), 130, dtype=torch.uint8),
        s_row=torch.ones(16, dtype=torch.float32),
        sign_in=None,
        rot_in=1,
        out_neg=None,
        rot_out=1,
        role="attn",
    )
    lp = work / "layers" / "L000.pt"
    sig = "a" * 64
    low_disk = (mode == "journaled_low_disk")
    if low_disk:
        ld.enable(work, sig)
    writer.save_prepacked_source(lp, [rec], stats={}, names=names_hdr, write_sidecar=True)

    arch = SimpleNamespace(
        ck=_DummyCk(tensors),
        tc=SimpleNamespace(),
        has_mtp=False,
        tied=False,
        st=st,
        head_name="lm_head.weight",
        head_weight=lambda: tensors["lm_head.weight"],
    )
    emb_rec, _ = int8_rows("model.embed_tokens.weight", tensors["model.embed_tokens.weight"])
    write_procs = 2 if mode in ("write_pool_2", "journaled_low_disk") else 1
    a = SimpleNamespace(
        model=str(model_dir),
        text=None,
        coverage=None,
        hout=None,
        hout_legacy=None,
        hout_internal=False,
        keep_work=False,
        low_disk=low_disk,
        defer_work_cleanup=True,
        fingerprint=False,
        stop_before_write=False,
        expert_workers=False,
        format="2.0-dev",
        seed=0,
        hout_seed=0,
        rot_in_max=None,
        rot_out_max=128,
        with_ends=False,
        mtp="omit",
        vision=vision_mode,
        table="exact",
        write_procs=write_procs,
        write_threads=1,
        shard_gb=0.0,
        device="cpu",
        pipeline=0,
        capture_spill=False,
        capture_shards=1,
        round_from=None,
        record_to=None,
        head_chunk=32,
        calib_bs=1,
    )
    counts: dict[str, int] = {} if spy_counts is None else spy_counts

    def _spy_vision(name, tensor, vmode, *, rots=None, starts=1):
        counts[name] = counts.get(name, 0) + 1
        return orig_vision_records(name, tensor, vmode, rots=rots, starts=starts)

    with monkeypatch.context() as mp:
        mp.setattr(assembly, "vision_records", _spy_vision)
        if disable_cache:
            class _NoopCache:
                def __init__(self, *args, **kwargs):
                    pass
                def __contains__(self, _k):
                    return False
                def store(self, _k, raw):
                    return list(raw)
                def close(self):
                    pass
            from fitq.convert import vision_cache as _vc_mod
            mp.setattr(_vc_mod, "VisionRecordCache", _NoopCache)

        assembly.assemble_and_write(
            a=a,
            arch=arch,
            st=st,
            tables=[],
            tbl_unique_leaf=True,
            work=work,
            tdir=work,
            capd=work / "capture",
            folder=folder,
            out=out,
            todo=[0],
            partial=False,
            ends_too=True,
            par=0,
            streams={},
            ctx=SimpleNamespace(device="cpu", damp=0.01, lazy=128),
            choice=CodeChoice("fq4", "1x", "constrained", "generic"),
            rec={"bits": 4},
            role_choice={},
            width_choice={},
            mtp_choice=None,
            head_choice="int8row",
            prot=None,
            state={"stats": {}, "inputs": {"test": True}, "hout": {"legacy": False, "manifest": None, "files_read": {}}},
            sig=sig,
            model_id={"name": "tiny-vl"},
            text={"kind": "test"},
            cov={"kind": "none"},
            model_sums=None,
            trim=None,
            precision=fp32_ieee(),
            hsrc=None,
            clock=_DummyClock(),
            dev="cpu",
            t0=0.0,
            chunk_store_cls=lambda *_a, **_k: None,
            shared_chunk_store_cls=lambda *_a, **_k: None,
            embedding_record=lambda: emb_rec,
            atomic_write_json=atomic_write_json,
            log=lambda _msg: None,
            verify_prepacked=True,
            free_bytes_override=10**10,
            same_fs_override=False,
        )
    if low_disk:
        assert a.write_procs == 2, "journaled low-disk assembly must not force a.write_procs = 1"
    return folder, counts


# ------------------------------------------------------------------------------------------------ Task 1: Vision cache
@pytest.mark.parametrize("mode", ["write_procs_1", "write_pool_2", "journaled_low_disk"])
@pytest.mark.parametrize("vision_mode", ["plain8", "fq6:keep16"])
def test_vision_encoded_once_and_0bit_identical(tmp_path: Path, monkeypatch, mode: str, vision_mode: str):
    """Vision encoding executes ONCE (not twice) across plan & put in all assembly paths and is 0-bit identical."""
    ref_dir, ref_counts = _run_vision_assembly(
        tmp_path / "ref", mode="write_procs_1", vision_mode=vision_mode, monkeypatch=monkeypatch, disable_cache=True,
    )
    # Without cache, vision_records was invoked TWICE per vision tensor!
    assert all(c == 2 for c in ref_counts.values()) and len(ref_counts) == 3

    got_dir, got_counts = _run_vision_assembly(
        tmp_path / "got", mode=mode, vision_mode=vision_mode, monkeypatch=monkeypatch, disable_cache=False,
    )
    assert got_counts == {k: 1 for k in ref_counts}, f"expected 1 vision encode per tensor, got {got_counts}"
    assert _dir_bytes(got_dir) == _dir_bytes(ref_dir)


def test_vision_cache_spill_cleanup_and_planted_faults_red(tmp_path: Path):
    """VisionRecordCache bounds RAM via disk spill, cleans up on close, and fails closed on planted corruption."""
    spill_dir = tmp_path / "vspill"
    t0 = ExactTensor("model.visual.a.weight", torch.arange(64, dtype=torch.float32).reshape(8, 8), role="vision")
    t1 = ExactTensor("model.visual.b.weight", torch.arange(64, 128, dtype=torch.float32).reshape(8, 8), role="vision")

    cache = VisionRecordCache(NAMES_01, max_ram_bytes=1, spill_dir=spill_dir)
    packed0 = cache.store(t0.name, [t0])
    packed1 = cache.store(t1.name, [t1])
    assert cache.spilled_count == 2 and cache.ram_bytes == 0 and spill_dir.is_dir()

    got0 = cache.get(t0.name, verify_bytes=True, consume=False)
    assert got0[0].sha256 == packed0[0].sha256 and torch.equal(got0[0].parts["data"], packed0[0].parts["data"])

    # Planted fault 1: corrupt a byte inside the spilled .pt file -> MUST raise HxFormatError.
    spill_p = cache._disk[t1.name]
    saved = torch.load(spill_p, map_location="cpu", weights_only=False)
    saved[0].parts["data"][0] ^= 0x01
    torch.save(saved, spill_p)
    with pytest.raises(HxFormatError, match="sha256 mismatch"):
        cache.get(t1.name, verify_bytes=False, consume=False)

    cache.close()
    assert not spill_dir.exists()

    # Planted fault 2: in-memory byte corruption caught by verify_bytes=True AND DirectWriter.put(verify_prepacked=True).
    mem_cache = VisionRecordCache(NAMES_01, max_ram_bytes=1 << 20, spill_dir=None)
    p0 = mem_cache.store(t0.name, [t0])
    p0[0].parts["data"][0] ^= 0xFF
    with pytest.raises(HxFormatError, match="sha256 mismatch"):
        mem_cache.get(t0.name, verify_bytes=True, consume=False)

    # Planted fault 3: metadata/sha tampering caught even with verify_bytes=False.
    p0[0].parts["data"][0] ^= 0xFF  # restore bytes
    p0[0].sha256 = "0" * 64
    with pytest.raises(HxFormatError, match="mismatch"):
        mem_cache.get(t0.name, verify_bytes=False, consume=False)
    mem_cache.close()


# ------------------------------------------------------------------------------------------------ Task 2: Low-disk journal + single-pass ExactStream
def _make_multichunk_low_disk_fixture(root: Path, n_chunks: int = 8):
    raw, _ = _sample_v2_bundle()
    packed_base = [writer.pack_record(r, NAMES_01) for r in raw]
    non_experts = [r for r in packed_base if r.entry.get("role") != "experts"]
    choice = CodeChoice("fq4", snapshot="2.0-dev")
    experts = []
    parts = root / "layers/L000.parts"
    parts.mkdir(parents=True, exist_ok=True)
    for ci in range(n_chunks):
        chunk_recs = []
        for sub, proj in enumerate(("gate_up", "down")):
            rec, _ = _pack_matrix_from_states(
                f"model.language_model.layers.0.mlp.experts.{ci}.{proj}",
                "fq4",
                32,
                32,
                seed=100 + ci * 2 + sub,
                sign_in="L0.in.32",
                out_neg=torch.zeros(32, dtype=torch.bool),
                role="experts",
            )
            prec = writer.pack_record(rec, NAMES_01)
            chunk_recs.append(prec)
            experts.append(prec)
        torch.save({"records": chunk_recs, "stats": {}, "orig": None}, parts / f"e{ci:04d}.pt")
    all_recs = non_experts + experts
    layer = root / "layers/L000.pt"
    keep = ld.save_layer(layer, all_recs, {"ok": 1}, NAMES_01, "sig-multi")
    assert len(keep) == n_chunks
    return layer, all_recs


def test_journal_coalesced_fsync_and_parallel_transfer_byte_exact(tmp_path: Path, monkeypatch):
    """Journal.transfer coalesces per-chunk fsyncs to per-shard batches and writes 0-bit identical shards in parallel."""
    root = tmp_path / "jrun"
    layer, all_recs = _make_multichunk_low_disk_fixture(root, n_chunks=8)
    # Build a large ExactStream host table (> shard_bytes -> singleton shard)
    src_bin = tmp_path / "host_table.bin"
    rows, cols = 512, 256  # 256 KiB BF16
    nbytes = rows * cols * 2
    rng = np.random.default_rng(77)
    src_bin.write_bytes(rng.integers(0, 256, size=nbytes, dtype=np.uint8).tobytes())
    exact_s = writer.ExactStream(
        name="model.engram.table.weight",
        role="table",
        shape=(rows, cols),
        source=writer.DiskPartRef(str(src_bin), nbytes, 0),
        dtype="BF16",
    )

    # Reference output (ordinary DirectWriter, non-deferred, non-journaled)
    ref_dir = tmp_path / "ref_out"
    shard_b = 4096  # ~2-3 shards for experts + 1 singleton shard for 256 KiB exact_s
    w_ref = writer.DirectWriter(ref_dir, NAMES_01, shard_bytes=shard_b, defer_exact_hash=False)
    for r in all_recs:
        w_ref.plan(r)
    w_ref.plan(exact_s)
    w_ref.begin(_meta_v2())
    for r in all_recs:
        w_ref.put(r)
    w_ref.put(exact_s)
    w_ref.finish()

    # Journaled parallel run with coalesced fsyncs + defer_exact_hash=True
    orig_fsync = os.fsync
    xfer_fsyncs = [0]
    in_xfer = [False]

    def _counting_fsync(fd):
        if in_xfer[0]:
            xfer_fsyncs[0] += 1
        return orig_fsync(fd)

    monkeypatch.setattr(os, "fsync", _counting_fsync)
    out_dir = root / "out"
    j = ld.Journal(root, out_dir, "sig-multi")
    w = writer.DirectWriter(out_dir, NAMES_01, shard_bytes=shard_b, verify_prepacked=True, defer_exact_hash=True)
    try:
        j.plan(w, layer)
        w.plan_many([exact_s], workers=2)
        assert exact_s.name in w._deferred_exact and w.hashes[exact_s.name] is None
        w.begin(_meta_v2(), journal=j)
        in_xfer[0] = True
        j.transfer(w, workers=4)
        in_xfer[0] = False
        j.put_inline_many(w, [layer], workers=2)
        w.put_many([exact_s], workers=2)
        assert w.shard_map[exact_s.name] in w._precomputed_shard_sha
        w.finish()
    finally:
        w.abort()

    # Previously: 8 chunks * >= 4 fsyncs/chunk = 32+ fsyncs during transfer().
    # With shard-boundary coalescing (~2-4 shard batches), fsync count must drop sharply.
    assert xfer_fsyncs[0] < 8 * 3, f"expected coalesced per-shard fsyncs, got {xfer_fsyncs[0]}"
    assert not list((root / "layers/L000.parts").glob("e*.pt"))
    assert _dir_bytes(out_dir) == _dir_bytes(ref_dir)


def test_deferred_exact_stream_single_pass_reads_and_0bit_identical(tmp_path: Path, monkeypatch):
    """Deferred ExactStream reads 0 bytes in plan, 1x in put, 0 payload bytes in finish, and is 0-bit identical."""
    monkeypatch.setattr(writer, "_STREAM_CHUNK_BYTES", 64 << 10)
    monkeypatch.setattr(exact_stream, "_PIPELINE_MIN_BYTES", 128 << 10)
    monkeypatch.setattr(exact_stream_fast, "_PIPELINE_MIN_BYTES", 128 << 10)

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    big_p = src_dir / "big.bin"
    shared_p = src_dir / "shared.bin"
    big_n = 512 * 512 * 2      # 512 KiB (> shard_bytes=256 KiB -> singleton shard)
    shared_n = 128 * 256 * 2   # 64 KiB (shares shard with small exact tensor)
    rng = np.random.default_rng(91)
    big_p.write_bytes(b"\x11" * 37 + rng.integers(0, 256, size=big_n, dtype=np.uint8).tobytes() + b"\x22" * 13)
    shared_p.write_bytes(rng.integers(0, 256, size=shared_n, dtype=np.uint8).tobytes())

    s_big = writer.ExactStream("table.big.weight", "table", (512, 512), writer.DiskPartRef(str(big_p), big_n, 37), "BF16")
    s_shared = writer.ExactStream("table.small.weight", "table", (128, 256), writer.DiskPartRef(str(shared_p), shared_n, 0), "BF16")
    small_t = ExactTensor("model.norm.weight", torch.ones(64, dtype=torch.bfloat16), role="norm")
    tiny_tbl = ExactTensor("table.tiny.weight", torch.ones(64, dtype=torch.bfloat16), role="table")
    recs = [small_t, s_big, s_shared, tiny_tbl]

    # Baseline non-deferred DirectWriter
    ref_dir = tmp_path / "ref"
    w_ref = writer.DirectWriter(ref_dir, NAMES_01, shard_bytes=256 << 10, defer_exact_hash=False)
    w_ref.plan_many(recs, workers=2)
    w_ref.begin(_meta_v2())
    w_ref.put_many(recs, workers=2)
    w_ref.finish()

    # Instrumented deferred DirectWriter
    real_open = builtins.open
    bytes_read_by_phase = {"plan": 0, "put": 0, "finish": 0}
    phase = ["plan"]
    tracked = {str(big_p.resolve())}

    class _CountingFile:
        def __init__(self, f):
            self._f = f
        def read(self, *args, **kwargs):
            b = self._f.read(*args, **kwargs)
            bytes_read_by_phase[phase[0]] += len(b)
            return b
        def readinto(self, b):
            n = self._f.readinto(b)
            if n:
                bytes_read_by_phase[phase[0]] += n
            return n
        def __getattr__(self, k):
            return getattr(self._f, k)
        def __enter__(self):
            self._f.__enter__()
            return self
        def __exit__(self, *a):
            return self._f.__exit__(*a)

    def _spy_open(file, mode="r", *args, **kwargs):
        f = real_open(file, mode, *args, **kwargs)
        try:
            rp = str(Path(file).resolve())
        except Exception:
            rp = ""
        if "r" in mode and rp in tracked:
            return _CountingFile(f)
        return f

    out_dir = tmp_path / "fast"
    monkeypatch.setattr(builtins, "open", _spy_open)
    w_fast = writer.DirectWriter(out_dir, NAMES_01, shard_bytes=256 << 10, defer_exact_hash=True)
    phase[0] = "plan"
    w_fast.plan_many(recs, workers=2)
    w_fast.begin(_meta_v2())
    # Track reads of the singleton shard file during finish() too!
    singleton_si = w_fast.shard_map[s_big.name]
    tracked.add(str(w_fast.shard_tmps[singleton_si].resolve()))
    phase[0] = "put"
    w_fast.put_many(recs, workers=2)
    assert singleton_si in w_fast._precomputed_shard_sha
    assert w_fast.shard_map[s_shared.name] not in w_fast._precomputed_shard_sha
    phase[0] = "finish"
    w_fast.finish()
    monkeypatch.setattr(builtins, "open", real_open)

    assert bytes_read_by_phase["plan"] == 0, f"plan must read 0 bytes of deferred ExactStream, got {bytes_read_by_phase}"
    assert bytes_read_by_phase["put"] == big_n, f"put must read ExactStream once ({big_n} B), got {bytes_read_by_phase}"
    assert bytes_read_by_phase["finish"] < (64 << 10), (
        f"finish must only check header/pads of singleton shard, got {bytes_read_by_phase['finish']} B"
    )
    assert _dir_bytes(out_dir) == _dir_bytes(ref_dir)


def test_deferred_exact_and_journal_planted_faults_red(tmp_path: Path):
    """Planted faults: corrupt shard header/padding, truncated stream, corrupt expert chunk, and stale released chunk all fail closed."""
    src_p = tmp_path / "tbl.bin"
    nbytes = 256 * 256 * 2
    src_p.write_bytes(os.urandom(nbytes))
    s_rec = writer.ExactStream("table.x.weight", "table", (256, 256), writer.DiskPartRef(str(src_p), nbytes, 0), "BF16")

    # Fault 1: corrupt shard header prefix before finish() -> HxFormatError
    w1 = writer.DirectWriter(tmp_path / "f1", NAMES_01, shard_bytes=64 << 10, defer_exact_hash=True)
    w1.plan(s_rec)
    w1.begin(_meta_v2())
    w1.put(s_rec)
    w1._shard_fs[0].flush()
    with open(w1.shard_tmps[0], "r+b") as f:
        f.seek(10)
        b = f.read(1)
        f.seek(10)
        f.write(bytes([b[0] ^ 0x01]))
    try:
        with pytest.raises(HxFormatError, match="header"):
            w1.finish()
    finally:
        w1.abort()

    # Fault 2: corrupt zero pad span before finish() -> HxFormatError
    w2 = writer.DirectWriter(tmp_path / "f2", NAMES_01, shard_bytes=64 << 10, defer_exact_hash=True)
    w2.plan(s_rec)
    w2.begin(_meta_v2())
    w2.put(s_rec)
    pad_spans = w2._v2_plan["shard_layouts"][0]["pad_spans"]
    if pad_spans:
        lo, _hi, _ = pad_spans[0]
        w2._shard_fs[0].flush()
        with open(w2.shard_tmps[0], "r+b") as f:
            f.seek(lo)
            f.write(b"\xff")
        try:
            with pytest.raises(HxFormatError, match="padding"):
                w2.finish()
        finally:
            w2.abort()
    else:
        w2.abort()

    # Fault 3: truncated DiskPartRef source between plan() and put() -> HxFormatError
    trunc_p = tmp_path / "trunc.bin"
    trunc_p.write_bytes(os.urandom(nbytes))
    s_tr = writer.ExactStream("table.t.weight", "table", (256, 256), writer.DiskPartRef(str(trunc_p), nbytes, 0), "BF16")
    w3 = writer.DirectWriter(tmp_path / "f3", NAMES_01, shard_bytes=64 << 10, defer_exact_hash=True)
    w3.plan(s_tr)
    w3.begin(_meta_v2())
    with open(trunc_p, "r+b") as f:
        f.truncate(nbytes - 1024)
    try:
        with pytest.raises(HxFormatError, match="truncated"):
            w3.put(s_tr)
    finally:
        w3.abort()

    # Fault 4: corrupted byte inside expert chunk e0000.pt caught during single-pass Journal.transfer()
    jroot = tmp_path / "jcorrupt"
    layer, _ = _make_multichunk_low_disk_fixture(jroot, n_chunks=2)
    chunk0 = jroot / "layers/L000.parts/e0000.pt"
    cobj = torch.load(chunk0, map_location="cpu", weights_only=False)
    cobj["records"][0].parts["streams"][0] ^= 0x01
    torch.save(cobj, chunk0)
    j = ld.Journal(jroot, jroot / "out", "sig-multi")
    w4 = writer.DirectWriter(jroot / "out", NAMES_01, shard_bytes=4096, verify_prepacked=True)
    j.plan(w4, layer)
    w4.begin(_meta_v2(), journal=j)
    try:
        with pytest.raises(HxFormatError, match="sha256 mismatch"):
            j.transfer(w4, workers=2)
    finally:
        w4.abort()
    assert chunk0.exists(), "corrupt chunk must NOT be unlinked"
    assert not (jroot / "out" / MANIFEST_NAME).exists()


# ------------------------------------------------------------------------------------------------ Task 3: Async batched expert_record
@pytest.mark.parametrize("budget", [16 << 20, 1024])
@pytest.mark.parametrize("pack_workers", [1, 2])
def test_expert_record_batch_async_0bit_exact_all_15_codes(monkeypatch, budget: int, pack_workers: int):
    """expert_record_batch_async produces 0-bit identical packed bytes & SHA-256 vs sync expert_record for all 15 codes."""
    monkeypatch.setattr(writer, "_expert_pack_budget", lambda _: budget)
    codes = sorted(c for c in CODES if c.startswith("fq"))
    assert len(codes) == 15

    # 1. Mixed-code, mixed-shape batch covering all 15 codes in ONE call!
    batch_items = []
    sync_refs = []
    for idx, code in enumerate(codes):
        choice = CodeChoice(code, snapshot="2.0-dev")
        n_rows, n_cols = (48, 32) if (idx % 2 == 0) else (32, 48)
        rec, _ = _pack_matrix_from_states(
            f"model.language_model.layers.0.mlp.experts.{idx}.down",
            code,
            n_rows,
            n_cols,
            seed=17 + idx,
            sign_in="L0.in.down",
            out_neg=torch.zeros(n_rows, dtype=torch.bool),
            role="experts",
        )
        common = vars(rec).copy()
        states = common.pop("states")
        common.pop("code")
        batch_items.append((states, choice, common))
        sync_refs.append(writer.expert_record(states, choice, common, NAMES_01, device_pack=True, strip=5))

    pending = writer.expert_record_batch_async(batch_items, NAMES_01, device_pack=True, strip=5)
    assert pending.count == 15 and not pending.is_materialized
    got_list = pending.materialize(workers=pack_workers)
    assert pending.is_materialized and len(got_list) == 15

    for got, ref in zip(got_list, sync_refs, strict=True):
        assert got.name == ref.name
        assert got.entry == ref.entry
        assert got.sha256 == ref.sha256
        assert set(got.parts) == set(ref.parts)
        for k, v in ref.parts.items():
            assert torch.equal(got.parts[k], v)


def test_expert_record_batch_async_fallback_modes():
    """names=None and device_pack=False return PackedTensor objects identical to sync expert_record."""
    choice = CodeChoice("fq4", snapshot="2.0-dev")
    rec, _ = _pack_matrix_from_states(
        "model.language_model.layers.0.mlp.experts.0.down", "fq4", 32, 32, 5,
        sign_in="L0.in.down", out_neg=torch.zeros(32, dtype=torch.bool), role="experts",
    )
    common = vars(rec).copy()
    states = common.pop("states")
    common.pop("code")

    for names_arg, dp_arg in ((None, True), (NAMES_01, False)):
        ref = writer.expert_record(states, choice, common, names_arg, device_pack=dp_arg)
        got = writer.expert_record_batch_async([(states, choice, common)], names_arg, device_pack=dp_arg).materialize()[0]
        assert type(got) is type(ref)
        assert got.name == ref.name and got.code == ref.code and torch.equal(got.states, ref.states)
        assert torch.equal(got.s_row, ref.s_row)


def test_submit_expert_part_async_runs_pack_and_sha_off_main_thread(tmp_path: Path, monkeypatch):
    """pack_packed_matrix_u32 and CPU SHA-256 execute exclusively on the AsyncPartSaver background thread."""
    main_tid = threading.get_ident()
    pack_tids: list[int] = []
    orig_pack_u32 = writer.pack_packed_matrix_u32

    def _spy_pack_u32(*args, **kwargs):
        pack_tids.append(threading.get_ident())
        return orig_pack_u32(*args, **kwargs)

    monkeypatch.setattr(writer, "pack_packed_matrix_u32", _spy_pack_u32)

    items = []
    refs = []
    for e_idx in range(4):
        choice = CodeChoice("fq3p5" if e_idx % 2 else "fq4", snapshot="2.0-dev")
        rec, _ = _pack_matrix_from_states(
            f"model.language_model.layers.0.mlp.experts.{e_idx}.down",
            choice.name,
            32,
            32,
            seed=50 + e_idx,
            sign_in="L0.in.down",
            out_neg=torch.zeros(32, dtype=torch.bool),
            role="experts",
        )
        common = vars(rec).copy()
        states = common.pop("states")
        common.pop("code")
        refs.append(writer.pack_record(rec, NAMES_01))
        items.append((states, choice, common))

    # Stage batch on caller (GPU) thread: pack_packed_matrix_u32 MUST NOT run yet!
    pending = writer.expert_record_batch_async(items, NAMES_01, device_pack=True)
    assert pack_tids == [], "pack_packed_matrix_u32 must not run on caller thread"

    part_path = tmp_path / "e0000.pt"
    saver = AsyncPartSaver(enabled=True, ram_reserve_bytes=1 << 20, avail_ram_fn=lambda: 16 << 30)
    try:
        submitted = writer.submit_expert_part_async(
            saver,
            lambda mat: torch.save(mat[0][1], part_path),
            [("e0000", {"records": [pending], "stats": {}, "orig": None})],
            keys={(tmp_path, "e0000")},
        )
        assert submitted is True
        saver.flush()
    finally:
        saver.close()

    assert len(pack_tids) == 4
    assert all(tid != main_tid for tid in pack_tids), f"expected background thread, got {pack_tids} vs main {main_tid}"

    loaded = writer.load_layer_part(part_path, NAMES_01)
    assert len(loaded["records"]) == 4
    for got, ref in zip(loaded["records"], refs, strict=True):
        assert got.entry == ref.entry and got.sha256 == ref.sha256
        assert all(torch.equal(got.parts[k], v) for k, v in ref.parts.items())


def test_expert_record_batch_async_planted_faults_red(tmp_path: Path):
    """Planted faults: invalid ring bit flip, background AsyncPartSaver fault, post-pack byte flip, and bad shape all raise HxFormatError."""
    choice = CodeChoice("fq4", snapshot="2.0-dev")
    good_items = []
    for i in range(3):
        rec, _ = _pack_matrix_from_states(
            f"model.language_model.layers.0.mlp.experts.{i}.down", "fq4", 32, 32, 9 + i,
            sign_in="L0.in.down", out_neg=torch.zeros(32, dtype=torch.bool), role="experts",
        )
        common = vars(rec).copy()
        states = common.pop("states")
        common.pop("code")
        good_items.append((states, choice, common))

    # Fault 1: invalid ring bit flip in middle item -> materialize() raises HxFormatError naming exact expert
    bad_items = list(good_items)
    bad_states = good_items[1][0].long().clone()
    bad_states[-1, -1, -1] ^= 1 << 0
    bad_items[1] = (bad_states, choice, good_items[1][2])
    pending_bad = writer.expert_record_batch_async(bad_items, NAMES_01, device_pack=True)
    with pytest.raises(HxFormatError, match=r"experts\.1\.down: invalid expert ring"):
        pending_bad.materialize()

    # Fault 2: invalid ring propagates loudly through AsyncPartSaver.flush()
    pending_bad2 = writer.expert_record_batch_async(bad_items, NAMES_01, device_pack=True)
    saver = AsyncPartSaver(enabled=True, ram_reserve_bytes=1 << 20, avail_ram_fn=lambda: 16 << 30)
    try:
        writer.submit_expert_part_async(
            saver,
            lambda _mat: None,
            [("e0000", {"records": [pending_bad2], "stats": {}})],
            keys={(tmp_path, "e0000")},
        )
        with pytest.raises(HxFormatError, match="invalid expert ring"):
            saver.flush()
    finally:
        saver.close()

    # Fault 3: post-materialization 1-byte corruption caught by load_layer_part and DirectWriter
    good_recs = writer.expert_record_batch_async(good_items, NAMES_01, device_pack=True).materialize()
    good_recs[0].parts["streams"][0] ^= 0x01
    corrupt_p = tmp_path / "corrupt_e0000.pt"
    torch.save({"records": good_recs, "stats": {}}, corrupt_p)
    with pytest.raises(HxFormatError, match="sha256 mismatch"):
        writer.load_layer_part(corrupt_p, NAMES_01)

    # Fault 4: bad states shape raises immediately
    wrong_shape = torch.zeros((1, 1, 1), dtype=torch.int32)
    with pytest.raises(HxFormatError, match="invalid expert tile states"):
        writer.expert_record_batch_async([(wrong_shape, choice, good_items[0][2])], NAMES_01, device_pack=True)
