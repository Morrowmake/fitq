# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
from contextlib import nullcontext
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fitq.convert.assembly import encode_tables
from fitq.convert.driver_workers import ChunkStore
from fitq.convert.runtime import direct_tables as dt, low_disk as ld
from fitq.format import tables, writer as fmt
from fitq.format.codes import CodeChoice
from tests.test_fitq2_safetensors import _det_states, _meta_v2, NAMES_01
from tests.test_low_disk_journal import _contents, _isolated, _kill, _reference


NAME = "model.language_model.layers.0.engram.embed.weight"
TARGET = 300


def _case(root, rows, choice="int8row", *, worker=False):
    directory = root / "layers/TABLE.parts"
    directory.mkdir(parents=True, exist_ok=True)
    state = root / "state.json"
    state.write_text('{"sig":"abc","phase":"tables"}')
    ck = SimpleNamespace(shape=lambda _: rows.shape, blocks={}, memmap=lambda _: rows, dtype=lambda _: "F32")
    a = SimpleNamespace(low_disk=True, out=root / "out", shard_gb=TARGET / (1 << 30),
                        table_choice=choice, table="encoded", expert_workers=True, format="2.0-dev")
    encode_tables(SimpleNamespace(ck=ck), SimpleNamespace(record_names=NAMES_01.as_dict), [NAME],
                  a, "cpu", SimpleNamespace(phase=lambda _: nullcontext()),
                  lambda name: ChunkStore(name, work=root), lambda _: None, worker_state=state if worker else None)
    return directory / "embed.pt"


def _write(root, path, extra=()):
    journal = ld.Journal(root, root / "out", "abc")
    w = fmt.DirectWriter(root / "out", NAMES_01, shard_bytes=TARGET)
    try:
        journal.plan(w, path)
        for r in extra:
            w.plan(r)
        w.begin(_meta_v2(), journal=journal)
        if not journal.ready:
            journal.transfer(w)
            journal.put_inline(w, path)
            for r in extra:
                w.put(r)
            w.finish()
    finally:
        w.abort()


def _data():
    a = np.random.default_rng(32).normal(size=(17, 64)).astype(np.float32)
    a[-1] = 0
    return a


@pytest.mark.parametrize("packed", [False, True])
def test_singleton_matches_ordinary_with_other_records(tmp_path, monkeypatch, packed):
    rows = _data()
    monkeypatch.setattr(tables, "_default_table_chunk_rows", lambda *args: 4)
    choice = "int8row"
    if packed:
        choice = CodeChoice("fq4", snapshot="2.0")
        # Only search requires acceleration. Exercise scale calculation, full
        # wire packing and digesting with deterministic valid ring states.
        ring = _det_states("fq4", 64, tag="table")
        monkeypatch.setattr(type(choice.pm), "encode", lambda self, x, *args: ring.repeat(len(x), 1))
    ref = tables.encode_table_streamed(NAME, rows.shape, lambda a,b: torch.from_numpy(rows[a:b]),
                                       choice, device="cpu", prepack=True, names=NAMES_01)
    extra = [tables.int8_rows(NAME + ".small", torch.ones(2, 16), role="table")[0]]
    gold = _reference(tmp_path / "gold", [ref, *extra], target=TARGET)
    path = _case(tmp_path, rows, choice, worker=True)
    _case(tmp_path, rows, choice)
    rec = torch.load(path, weights_only=False)
    assert isinstance(rec, dt.DirectTable) and rec.sha == ref.sha256
    inode = rec.path(tmp_path / "out").stat().st_ino
    _write(tmp_path, path, extra)
    assert inode in {p.stat().st_ino for p in (tmp_path / "out").glob("*.safetensors")}
    assert _contents(tmp_path / "out") == gold


def test_boundaries_and_preexisting_part(tmp_path):
    rows = _data()
    a = SimpleNamespace(table_choice="int8row", low_disk=True, shard_gb=rows.shape[0]*66 / (1 << 30))
    arch = SimpleNamespace(ck=SimpleNamespace(shape=lambda _: rows.shape))
    assert not dt.eligible(a, arch, NAME, tmp_path, "embed")
    a.shard_gb = 0
    assert not dt.eligible(a, arch, NAME, tmp_path, "embed")
    a.shard_gb = 1e-7
    assert dt.eligible(a, arch, NAME, tmp_path, "embed")
    a.low_disk = False
    assert not dt.eligible(a, arch, NAME, tmp_path, "embed")
    directory = tmp_path / "layers/TABLE.parts"
    directory.mkdir(parents=True)
    path = directory / "embed.pt"
    fmt.save_prepacked_source(path, tables.int8_rows(NAME, torch.from_numpy(rows), role="table")[0], names=NAMES_01)
    original = path.read_bytes()
    _case(tmp_path, rows)
    assert path.read_bytes() == original and not (tmp_path / "out").exists()


@pytest.mark.parametrize("fault", ["short", "offset", "flip", "symlink"])
def test_fail_closed(tmp_path, monkeypatch, fault):
    if fault == "short":
        monkeypatch.setattr(os, "pwrite", lambda *a: 0)
        with pytest.raises(OSError):
            _case(tmp_path, _data())
        assert not (tmp_path / "layers/TABLE.parts/embed.pt").exists()
        return
    path = _case(tmp_path, _data())
    r = torch.load(path, weights_only=False)
    p = r.path(tmp_path / "out")
    if fault == "offset":
        r.offsets["scale"] += 1
        torch.save(r, path)
    if fault == "symlink":
        p.unlink()
        p.symlink_to(path)
    if fault == "flip":
        data = bytearray(p.read_bytes())
        data[r.offsets["u8"]] ^= 1
        p.write_bytes(data)
    with pytest.raises(fmt.HxFormatError):
        _write(tmp_path, path)
    assert not (tmp_path / "out" / fmt.MANIFEST_NAME).exists()


@pytest.mark.skipif(not hasattr(os, "fork") or not hasattr(os, "pwrite"), reason="POSIX process exit")
def test_direct_table_interrupted(tmp_path):
    _isolated(_exercise_direct, tmp_path)


def _exercise_direct(tmp_path):
    rows = _data()
    tables._default_table_chunk_rows = lambda *args: 8
    ref = tables.int8_rows(NAME, torch.from_numpy(rows), role="table")[0]
    gold = _reference(tmp_path / "gold", [ref], target=TARGET)
    for method in ("pwrite", "replace", "fsync"):
        for after in (False, True):
            for i in range(1, 70):
                root = tmp_path / f"{method}_{i}_{after}"
                def run():
                    _write(root, _case(root, rows))
                died = _kill(run, method, i, after)
                if died:
                    run()
                assert _contents(root / "out") == gold
                if not died:
                    break
            assert 2 < i < 69


@pytest.mark.parametrize("procs", [1, 2])
def test_full_assembly_with_direct_and_ordinary_tables(tmp_path, monkeypatch, procs):
    from fitq.convert import assembly
    from tests.test_disk_wins import _run_synthetic_assembly

    original = assembly.assemble_and_write
    def assemble(**kw):
        a, work, st = kw["a"], kw["work"], kw["st"]
        a.table, a.table_choice = "int8row", "int8row"
        a.shard_gb = TARGET / (1 << 30)
        a.out = str(kw["folder"])
        rows = {"model.layers.0.engram.embed.weight": _data(),
                "model.layers.0.engram.other.weight": _data()[:2]}
        kw["tables"] = list(rows)
        (work / "state.json").write_text('{"sig":"' + kw["sig"] + '","phase":"tables"}')
        ck = SimpleNamespace(shape=lambda k: rows[k].shape, blocks={}, memmap=rows.__getitem__, dtype=lambda _: "F32")
        encode_tables(SimpleNamespace(ck=ck), st, kw["tables"], a, "cpu", kw["clock"],
                      lambda name: ChunkStore(name, work=work), kw["log"])
        return original(**kw)
    monkeypatch.setattr(assembly, "assemble_and_write", assemble)
    def run(label, low):
        return _run_synthetic_assembly(tmp_path / label, write_procs=procs, free_bytes_override=10**10,
                                       low_disk=low)[0]
    from fitq.convert.cli_args import parser
    opts = parser().parse_args(["--model", "model", "--bits", "4", "--out", "out", "--low-disk-noresume"])
    assert opts.low_disk
    ref, got = run("ordinary", False), run("direct", opts.low_disk)
    expected = _contents(ref)
    assert fmt.MANIFEST_NAME in expected and any("stats" in k for k in expected)
    assert _contents(got) == expected
