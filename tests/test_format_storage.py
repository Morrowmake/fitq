# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import hashlib

import numpy as np
import pytest
import torch

from fitq.format import reader, writer
from fitq.format.hash_scan import hash_ranges
from fitq.format.header import HxFormatError, check_and_pack_split_rings
from fitq.format.tables import _fq6_words, int8_rows
from tests.test_fitq2_safetensors import _det_states, _sample_v2_bundle, _meta_v2, NAMES_01, fitq_read


@pytest.mark.parametrize("workers", [1, 3])
def test_hash_windows(workers):
    data = bytes(range(251))
    parts = {"a": [(18, 73), (135, 30)], "b": [(165, 38), (5, 12)], "c": [(91, 44)]}
    whole, hashes = hash_ranges(data, parts, window=7, workers=workers)
    assert whole == hashlib.sha256(data).hexdigest()
    for key, ranges in parts.items():
        assert hashes[key] == hashlib.sha256(b"".join(data[a:a+n] for a, n in ranges)).hexdigest()
    with pytest.raises(ValueError):
        hash_ranges(data, {"a": [(250, 2)]})
    flipped = bytearray(data)
    flipped[0] ^= 1
    other, same = hash_ranges(flipped, parts)
    assert other != whole and hashes == same


@pytest.mark.parametrize("width", range(32, 257, 32))
def test_fq6_rings(width):
    st = torch.cat([_det_states("fq6", width, str(i)) for i in range(3)])
    ref = check_and_pack_split_rings("x", st, 32, 8, 4, str)
    assert np.array_equal(ref, _fq6_words("x", st).numpy().view(np.uint32))
    for fault in (1, 1 << 48):
        bad = st.clone()
        bad[0, 0] ^= fault
        with pytest.raises(HxFormatError):
            _fq6_words("x", bad)


def test_int8_record_only():
    x = torch.randn(9, 32)
    x[0].zero_()
    a, values = int8_rows("x", x)
    b, unused = int8_rows("x", x, need_recon=False)
    assert values is not None and unused is None
    assert torch.equal(a.scale, b.scale) and torch.equal(a.data, b.data)
    x[0, 0] = float("nan")
    with pytest.raises(ValueError):
        int8_rows("x", x, need_recon=False)


def test_mapped_sources_and_block_decode(tmp_path, monkeypatch):
    records, _ = _sample_v2_bundle()
    path = tmp_path / "layer.pt"
    dest = tmp_path / "out"
    writer.save_prepacked_source(path, records, names=NAMES_01)
    w = writer.DirectWriter(dest, NAMES_01)
    calls = []
    load = torch.load

    def spy(*args, **kwargs):
        calls.append(kwargs.get("mmap"))
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    names, _ = writer.plan_file(w, path)
    assert names and not calls
    w.begin(_meta_v2())
    writer.put_file(w, path, names)
    w.finish()
    assert calls == [True]
    with fitq_read(dest) as hx:
        want = {k: hx.weight(k) for k in names if hx.entry(k)["kind"] in ("packed", "plain8")}
        assert len(want) >= 2
        monkeypatch.setattr(reader, "ROW_CHUNK_ABOVE", 0)
        monkeypatch.setattr(reader, "ROW_CHUNK", 16)
        monkeypatch.setattr(hx, "rotated", lambda *a, **kw: pytest.fail("full decode"))
        for key, ref in want.items():
            assert torch.isfinite(ref).all()
            assert torch.equal(hx.weight(key).view(torch.int32), ref.view(torch.int32))
    legacy = tmp_path / "old.pt"
    torch.save({"records": records}, legacy, _use_new_zipfile_serialization=False)
    assert len(writer.load_source(legacy)) == len(records) and calls[-1] is False
    w = writer.DirectWriter(tmp_path / "bad", NAMES_01)
    names, _ = writer.plan_file(w, path)
    w.begin(_meta_v2())
    try:
        with pytest.raises(HxFormatError, match="planned source"):
            writer.put_file(w, path, names[:-1])
    finally:
        w.abort()


def test_resumed_expert_part(tmp_path):
    from fitq.convert.driver_workers import ChunkStore, _est_part_obj_bytes
    from fitq.format.records import stored_record_bytes

    raw, _ = _sample_v2_bundle()
    records = [r for r in raw if getattr(r, "role", "") == "experts"]
    assert records
    ref = [writer.pack_record(r, NAMES_01) for r in records]
    part = {"records": list(records), "stats": {}, "orig": None}
    initial = _est_part_obj_bytes(part)
    writer.pack_expert_part(part, NAMES_01)
    assert 0 < sum(map(stored_record_bytes, part["records"])) == _est_part_obj_bytes(part) < initial
    part["records"][0] = records[0]  # pending work from an older raw part
    (tmp_path / "layers").mkdir()
    store = ChunkStore("L000", work=tmp_path, expert_names=NAMES_01)
    store.save("expert", part)
    resumed = store.load("expert")
    for r, want in zip(resumed["records"], ref, strict=True):
        got = writer.pack_record(r, NAMES_01)
        assert got.entry == want.entry and got.sha256 == want.sha256
        assert all(torch.equal(got.parts[k], value) for k, value in want.parts.items())
    part["records"][-1].parts["streams"][0] ^= 1
    store.save("broken", part)
    with pytest.raises(HxFormatError, match="sha256 mismatch"):
        store.load("broken")
    with pytest.raises(HxFormatError, match="unexpected"):
        writer.load_layer_part(store.dir / "expert.pt", None)


def test_drafting_role_is_finalized_before_packing():
    from fitq.convert.cli_args import _mtp_ctx
    from fitq.convert.layer import LayerCtx

    trunk = LayerCtx(None, None, "cpu", expert_names=NAMES_01)
    draft = _mtp_ctx(trunk, None, object())
    assert trunk.expert_names is NAMES_01 and draft.expert_names is None
    raw, _ = _sample_v2_bundle()
    expert = next(r for r in raw if isinstance(r, writer.PackedTensor) and r.role == "experts")
    early = writer.pack_record(expert, trunk.expert_names)
    expert.role = "mtp"
    final = writer.pack_record(expert, NAMES_01)
    assert final.sha256 == early.sha256
    assert final.entry["role"] == "mtp" and early.entry["role"] != final.entry["role"]


def test_table_stripe_resume(tmp_path):
    from fitq.convert.runtime import stripes

    root = tmp_path / "layers" / "TABLE.parts" / "t.stripes"
    root.mkdir(parents=True)
    paths = (root / "s", root / "d")
    for path in paths:
        path.write_bytes(bytes(range(32)))
    ranges = [(0, 8), (8, 16)]
    args = (root, "t", (16, 2), "int8row", paths)
    key = stripes.plan(*args, ranges)
    digest = lambda: stripes.checked_digest(root, key, ranges, paths, (2, 2), 16)
    for i, bounds in enumerate(ranges):
        with pytest.raises(ValueError, match="missing"):
            digest()
        hashes = [hashlib.sha256(p.read_bytes()[i*16:i*16+16]).hexdigest() for p in paths]
        stripes.receipt(root, i, bounds, key, hashes)
    assert stripes.plan(*args, ranges) == key
    assert digest() == hashlib.sha256(bytes(range(32))*2).hexdigest()
    with pytest.raises(ValueError, match="plan"):
        stripes.plan(*args, [(0, 16)])
    with pytest.raises(ValueError, match="bounds"):
        stripes.receipt(root, 0, (0, 16), key)
    paths[1].write_bytes(bytes(32))
    with pytest.raises(ValueError, match="digest"):
        digest()
    paths[0].rename(root / "old")
    paths[0].write_bytes(bytes(32))
    with pytest.raises(ValueError, match="backing"):
        stripes.plan(*args, ranges)


def test_checked_digest_reader_failure_with_full_queue_does_not_hang(tmp_path, monkeypatch):
    import threading
    import time
    from types import SimpleNamespace
    from fitq.convert.runtime import stripes

    root = tmp_path / "layers" / "TABLE.parts" / "t.stripes"
    root.mkdir(parents=True)
    paths = (root / "s", root / "d")
    for path in paths:
        path.write_bytes(bytes(range(32)))
    ranges = [(0, 8), (8, 16)]
    key = stripes.plan(root, "t", (16, 2), "int8row", paths, ranges)
    for i, bounds in enumerate(ranges):
        stripes.receipt(root, i, bounds, key,
                        [hashlib.sha256(p.read_bytes()[i*16:i*16+16]).hexdigest() for p in paths])
    # Planted fault: the last stripe is one byte short, so the reader fails right after queueing its fifth item.
    paths[1].write_bytes(bytes(range(31)))

    errors = []

    def run():
        try:
            stripes.checked_digest(root, key, ranges, paths, (2, 2), 16)
        except ValueError as exc:
            errors.append(str(exc))

    caller = threading.Thread(target=run, daemon=True)

    def slow_verifier_sha256(*args):
        # Hold only the verifier thread, so the queue is full when the reader fails.
        if threading.current_thread() is not caller:
            time.sleep(0.2)
        return hashlib.sha256(*args)

    monkeypatch.setattr(stripes, "hashlib", SimpleNamespace(sha256=slow_verifier_sha256))
    caller.start()
    caller.join(timeout=10)
    assert not caller.is_alive(), "checked_digest hung after a reader failure"
    assert errors == ["truncated table stripe"]


def test_full_verification_receipt(tmp_path, monkeypatch):
    import os
    from fitq.format import hash_scan
    from fitq.verify import verify_target, VerifyError
    from tests.test_fitq2_safetensors import Writer

    cache = tmp_path / "cache"
    monkeypatch.setenv("HXFILE_VERIFIED", str(cache))
    root = tmp_path / "out"
    w = Writer(root, tmp_path / "sp", names=NAMES_01)
    records, _ = _sample_v2_bundle()
    for r in records:
        w.add(r)
    w.close(_meta_v2())
    for path in root.iterdir():
        os.utime(path, (1000, 1000))
    verify_target(root, check_payloads=False, require_folder_files=False)
    assert not cache.exists()
    verify_target(root, require_folder_files=False)
    saved, = cache.glob("*.json")
    calls = []
    fn = hash_scan.hash_ranges
    def spy(*a, **kw):
        calls.append(1)
        return fn(*a, **kw)
    monkeypatch.setattr(hash_scan, "hash_ranges", spy)
    with fitq_read(root):
        pass
    assert not calls
    saved.write_bytes(b"{}")
    with fitq_read(root):
        pass
    assert calls
    path = next(root.glob("*.safetensors"))
    b = bytearray(path.read_bytes())
    b[-1] ^= 1
    path.write_bytes(b)
    os.utime(path, (1000, 1000))
    with pytest.raises(HxFormatError):
        fitq_read(root)
    with pytest.raises(VerifyError):
        verify_target(root, require_folder_files=False)


@pytest.mark.parametrize("kind", ["BF16", "F32", "I32", "fp8_f32", "overflow", "mxfp4", "fp8_e8m0_2d"])
def test_exact_stream(tmp_path, kind):
    from safetensors.torch import save_file
    from fitq.convert.assembly import _exact_stream
    from fitq.convert.ckpt import Checkpoint, TORCH_DTYPE
    from fitq.format.blockfp import BlockSource
    from fitq.format.records import ExactTensor

    path = tmp_path / "source.safetensors"
    name = "table.weight"
    src = torch.arange(160).reshape(5, 32).to(TORCH_DTYPE.get(kind, torch.float32))
    save_file({"a": torch.zeros(11), name: src}, str(path))
    ck = Checkpoint(path)
    if kind not in TORCH_DTYPE:
        data = np.full((5, 16 if kind == "mxfp4" else 32), 56, dtype=np.uint8)
        if kind == "mxfp4":
            scale = np.full((5, 1), 127, dtype=np.uint8)
        elif kind == "fp8_e8m0_2d":
            scale = np.arange(6, dtype=np.uint8).reshape(3, 2) + 125
        else:
            scale = np.ones((3, 2), dtype=np.float32)
            if kind == "overflow":
                scale[-1, -1] = np.finfo(np.float32).max
        block = BlockSource(name, "fp8_f32" if kind == "overflow" else kind, "E4M3", (5, 32),
                            {"s": {"dtype": "F32", "shape": scale.shape}}, scale_name="s", block_size=(2, 16))
        block._mm = {name: data, "s": scale}.__getitem__
        ck.blocks[name] = block
        src = ck.get(name)
        if torch.isfinite(src.bfloat16()).all():
            src = src.bfloat16()
        assert (src.dtype == torch.float32) == (kind == "overflow")
    expected = writer.pack_record(ExactTensor(name=name, tensor=src, role="table"))
    rec = _exact_stream(ck, name, "table", budget=1)
    assert rec is not None
    for attempt in ("ok", "fault"):
        w = writer.DirectWriter(tmp_path / attempt, NAMES_01, verify_prepacked=False)
        w.plan(rec)
        assert w.entries[name] == expected.entry and w.hashes[name] == expected.sha256
        w.begin(_meta_v2())
        if attempt == "ok":
            w.put(rec)
            w.finish()
            with fitq_read(tmp_path / attempt) as hx:
                assert torch.equal(hx.weight(name).view(torch.uint8), src.view(torch.uint8))
        else:
            if kind in TORCH_DTYPE:
                with open(path, "r+b") as f:
                    f.seek(rec.source.offset)
                    f.write(b"\x01")
            else:
                data[-1, 0] ^= 1
            try:
                with pytest.raises(HxFormatError, match="planned bytes"):
                    w.put(rec)
            finally:
                w.abort()


def test_encode_table_stripe_async_pipeline_exact_parity(tmp_path):
    from fitq.convert.runtime import stripes
    from fitq.format.tables import encode_table_stripe_to_files, table_packed_row_bytes

    torch.manual_seed(42)
    R, d = 64, 32
    src = torch.randn((R, d), dtype=torch.bfloat16)
    _, row_b = table_packed_row_bytes(d, "int8row")

    def _sync_reader(r0: int, r1: int):
        return src[r0:r1].clone()

    class _PrefetchReader:
        def __init__(self, fail_at: int | None = None):
            self.fail_at = fail_at
            self.prefetch_calls = 0

        def prefetch_cpu(self, r0: int, r1: int):
            self.prefetch_calls += 1
            if self.fail_at is not None and r0 >= self.fail_at:
                raise RuntimeError("injected prefetch fault")
            return src[r0:r1].clone()

        def to_chunk(self, raw):
            return raw

        def __call__(self, r0: int, r1: int):
            return self.to_chunk(self.prefetch_cpu(r0, r1))

    # 1. Single-chunk sync baseline vs multi-chunk async prefetch+hash+write (0-bit exact).
    s_ref, d_ref = tmp_path / "ref.scale", tmp_path / "ref.data"
    s_ref.write_bytes(bytes(R * 2))
    d_ref.write_bytes(bytes(R * row_b))
    h_ref = [hashlib.sha256(), hashlib.sha256()]
    encode_table_stripe_to_files(
        "tbl.weight", (R, d), 0, R, _sync_reader, "int8row",
        scale_path=s_ref, data_path=d_ref, device="cpu", chunk_rows=R, stripe_hashes=h_ref,
    )

    s_async, d_async = tmp_path / "async.scale", tmp_path / "async.data"
    s_async.write_bytes(bytes(R * 2))
    d_async.write_bytes(bytes(R * row_b))
    h_async = [hashlib.sha256(), hashlib.sha256()]
    reader = _PrefetchReader()
    encode_table_stripe_to_files(
        "tbl.weight", (R, d), 0, R, reader, "int8row",
        scale_path=s_async, data_path=d_async, device="cpu", chunk_rows=16, stripe_hashes=h_async,
    )
    assert reader.prefetch_calls == 4
    assert s_async.read_bytes() == s_ref.read_bytes()
    assert d_async.read_bytes() == d_ref.read_bytes()
    assert [h.hexdigest() for h in h_async] == [h.hexdigest() for h in h_ref]

    # 2. Verify pipelined stripes.checked_digest matches canonical SHA-256 and catches truncation/corruption cleanly.
    sdir = tmp_path / "layers" / "TABLE.parts" / "tbl.stripes"
    sdir.mkdir(parents=True)
    ranges = [(0, 32), (32, 64)]
    ident = stripes.plan(sdir, "tbl.weight", (R, d), "int8row", (s_async, d_async), ranges)
    sb, db = s_async.read_bytes(), d_async.read_bytes()
    for si, (r0, r1) in enumerate(ranges):
        hs = hashlib.sha256(sb[r0 * 2 : r1 * 2]).hexdigest()
        hd = hashlib.sha256(db[r0 * row_b : r1 * row_b]).hexdigest()
        stripes.receipt(sdir, si, (r0, r1), ident, [hs, hd])
    want = hashlib.sha256(sb + db).hexdigest()
    assert stripes.checked_digest(sdir, ident, ranges, (s_async, d_async), (2, row_b), R) == want

    # Corrupt 1 byte in stripe 0 data -> fail-closed digest mismatch without deadlock.
    bad_d = bytearray(db)
    bad_d[7] ^= 0xFF
    d_async.write_bytes(bytes(bad_d))
    with pytest.raises(ValueError, match="digest mismatch"):
        stripes.checked_digest(sdir, ident, ranges, (s_async, d_async), (2, row_b), R)

    # Trailing extra byte -> fail-closed incomplete coverage.
    d_async.write_bytes(db + b"\x00")
    with pytest.raises(ValueError, match="incomplete"):
        stripes.checked_digest(sdir, ident, ranges, (s_async, d_async), (2, row_b), R)

    # Truncated file -> fail-closed truncated stripe.
    d_async.write_bytes(db[:-1])
    with pytest.raises(ValueError, match="truncated"):
        stripes.checked_digest(sdir, ident, ranges, (s_async, d_async), (2, row_b), R)

    # 3. Injected prefetch exception shuts down pools cleanly without leaking FDs.
    with pytest.raises(RuntimeError, match="injected prefetch fault"):
        encode_table_stripe_to_files(
            "tbl.weight", (R, d), 0, R, _PrefetchReader(fail_at=32), "int8row",
            scale_path=s_ref, data_path=d_ref, device="cpu", chunk_rows=16,
        )
