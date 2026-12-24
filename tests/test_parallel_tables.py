# SPDX-License-Identifier: Apache-2.0
"""Coordinated packing must preserve the serial payload and survive lost workers."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fitq.convert.assembly import _table_jobs, encode_tables
from fitq.convert.driver_workers import ChunkStore
from fitq.format.codes import CodeChoice
from fitq.format.writer import plan_sidecar_path


@contextmanager
def _other_encoder(folder, index):
    """Use a real distinct PID without inheriting CUDA runtime state."""
    command = """
import fcntl, sys
with open(sys.argv[1], "a+b") as handle:
    fcntl.lockf(handle, fcntl.LOCK_EX, 1, int(sys.argv[2]))
    print("held", flush=True)
    sys.stdin.read()
"""
    with subprocess.Popen(
        [sys.executable, "-c", command, str(folder / ".table-locks"), str(index)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as worker:
        assert worker.stdout.readline() == b"held\n"
        try:
            yield
        finally:
            worker.stdin.close()
            assert worker.wait(timeout=15) == 0


def test_lead_finishes_unclaimed_shards_then_recovers_missing_work(tmp_path):
    names = ["first", "second", "third"]
    work = _table_jobs(names, tmp_path, shared=True)
    with _other_encoder(tmp_path, 0):
        assert next(work) == "second"
        assert next(work) == "third"
    assert list(work) == ["first"]
    assert list(_table_jobs(names, tmp_path, shared=False)) == names


def test_worker_skips_busy_shard_and_cannot_recreate_deleted_parts(tmp_path):
    state = tmp_path / "state.json"
    state.write_text('{"phase":"tables"}')
    names = ["first", "second", "third"]
    with _other_encoder(tmp_path, 0):
        jobs = _table_jobs(names, tmp_path, shared=True, worker_state=state)
        assert next(jobs) == "second"
        state.write_text('{"phase":"write"}')
        assert list(jobs) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FITQ table packing needs CUDA")
def test_split_packed_tables_and_crash_resume_match_serial(tmp_path):
    tables = [f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight" for i in range(4)]
    rng = np.random.default_rng(2)
    rows = {k: rng.normal(size=(193, 128)).astype(np.float32) for k in tables}
    ck = SimpleNamespace(blocks={}, memmap=rows.__getitem__, dtype=lambda _: "F32", shape=lambda k: rows[k].shape)
    st = SimpleNamespace(record_names=lambda: dict(layers="model.layers.", experts="mlp.experts",
                                                  embedding="model.embed_tokens.weight", head="lm_head.weight"))
    choice = CodeChoice("fq4", None, None, "auto", snapshot="2.0-dev", starts=1)
    state = tmp_path / "state.json"
    state.write_text('{"phase":"tables"}')
    serial, split = tmp_path / "serial", tmp_path / "split"
    for folder in (serial, split):
        (folder / "layers" / "TABLE.parts").mkdir(parents=True)

    def run(folder, worker=False):
        a = SimpleNamespace(expert_workers=folder == split, table_choice=choice, table="fq4")
        assert encode_tables(
            SimpleNamespace(ck=ck), st, tables, a, "cuda:0", SimpleNamespace(phase=lambda _: nullcontext()),
            lambda name: ChunkStore(name, work=folder), print, worker_state=state if worker else None,
        )

    run(serial)
    parts = split / "layers" / "TABLE.parts"
    with _other_encoder(parts, 0):
        run(split, worker=True)
        assert len(list(parts.glob("*.pt"))) == 3
    plan_sidecar_path(parts / "shard_1.pt").unlink()
    run(split)
    assert len(list(parts.glob("*.pt"))) == len(tables)
    for pt in parts.glob("*.pt"):
        ref = serial / "layers" / "TABLE.parts" / pt.name
        a, b = (torch.load(p, weights_only=False) for p in (pt, ref))
        assert a.sha256 == b.sha256 and a.entry == b.entry
        assert a.parts.keys() == b.parts.keys() == {"scale", "streams"}
        assert all(torch.equal(a.parts[k], b.parts[k]) for k in a.parts)
        assert json.loads(plan_sidecar_path(pt).read_bytes())["records"] == json.loads(
            plan_sidecar_path(ref).read_bytes())["records"]
