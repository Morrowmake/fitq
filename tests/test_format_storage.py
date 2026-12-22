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
