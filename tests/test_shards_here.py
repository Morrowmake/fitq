# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU tests of row shards on several machines (``--shard I/N --shards-here K``).

A "machine" is a process with its own copy of a tiny model and text in its own folder. The reference is one process
that computes the same shards.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import pytest
from safetensors.torch import load_file, save_file

from fitq.budget import fisher_sens, looped_hybrid_sens, shard_split
from fitq.budget.fisher_math import FisherSensitivityError
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_inkling2_loop_dir, _make_tiny_qwen35_moe_dir

ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_glm_loop_dir(d: Path) -> None:
    from tests.test_glm_loop import LAYOUTS, make_model

    make_model(d, LAYOUTS["full_first"])


# "loop" runs the direct probe as well; "glm_loop" only fisher_sens, and it needs a transformers with this model.
MAKE = {"moe": _make_tiny_qwen35_moe_dir, "loop": _make_tiny_inkling2_loop_dir, "glm_loop": _make_tiny_glm_loop_dir}


def _machine(tmp: Path, kind: str, k: int, rows: int = 32) -> Path:
    d = tmp / f"machine{k}"
    if not d.exists():
        MAKE[kind](d / "model")
        _make_calib_dir(d / "text", n_rows=rows, seq_len=16, vocab=100)
    return d


def _argv(machine: Path, out: Path, shard: str, here: int | None = 1) -> list[str]:
    a = ["--model", str(machine / "model"), "--text", str(machine / "text"), "--out", str(out), "--device", "cpu",
         "--max-tokens", "16", "--probes", "2", "--seed", "7", "--shard", shard]
    if (machine / "model" / "settings.json").is_file():
        a += ["--model-settings", str(machine / "model" / "settings.json")]
    return a + ([] if here is None else ["--shards-here", str(here)])


def _start(kind: str, d: Path, runs: list[list[str]], **job) -> subprocess.Popen:
    path = os.pathsep.join([str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])
    return subprocess.Popen(
        [sys.executable, "-m", "tests._shard_worker", json.dumps({"kind": kind, "dir": str(d), "runs": runs, **job})],
        cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": path},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )


def _finish(p: subprocess.Popen, rc: int = 0) -> str:
    out = p.communicate(timeout=600)[0]
    assert p.returncode == rc, out
    return out


def _merge(shards: list[Path], out: Path, *extra: str, rc: int = 0, module=fisher_sens) -> bytes:
    assert module.main(["--merge", *map(str, shards), "--out", str(out), *extra]) == rc
    assert (out / "sensitivity.json").is_file() == (rc == 0)
    return (out / "sensitivity.json").read_bytes() if rc == 0 else b""


@pytest.mark.parametrize("kind,n", [("moe", 8), ("loop", 2), ("glm_loop", 2)])
def test_several_machines_give_the_bytes_of_one_process(tmp_path, kind, n, capsys):
    module, merged = (looped_hybrid_sens if kind == "loop" else fisher_sens), {}
    for machines in (1, n):
        procs, shards = [], [tmp_path / f"split{machines}" / f"s{i}" for i in range(n)]
        for k in range(machines):
            m = _machine(tmp_path, kind, k)
            procs.append(_start(kind, m, [_argv(m, m / f"s{i}", f"{i}/{n}") for i in range(k, n, machines)]))
        for p in procs:
            _finish(p)
        shards[0].parent.mkdir()
        for i, s in enumerate(shards):  # collected in one place, away from the folders they were computed in
            shutil.move(tmp_path / f"machine{i % machines}" / f"s{i}", s)
        merged[machines] = _merge(shards, tmp_path / f"merged{machines}", module=module)
    assert json.loads(merged[1])["units"] and merged[1] == merged[n]

    if kind == "loop":  # planted fault: another batch size in the direct probe
        p = shards[1] / f"hybrid_shard_1_of_{n}.json"
        doc = json.loads(p.read_text())
        doc["qbg"]["stream_batch_by_rows"][7] += 1
        p.write_text(json.dumps(doc))
        _merge(shards, tmp_path / "no", module=module, rc=2)
        assert "shard 1 mismatch on 'stream_batch_by_rows'" in capsys.readouterr().err


def test_killed_process_resumes_on_another_machine(tmp_path, monkeypatch, capsys):
    a, b = _machine(tmp_path, "moe", 0), _machine(tmp_path, "moe", 1)

    def argv(m: Path, name: str, i: int) -> list[str]:
        return [*_argv(m, m / name, f"{i}/2"), "--emit-hout", str(m / name / "hout")]

    whole = _start("moe", a, [argv(a, "s0", 0), argv(a, "s1", 1)])
    # 16 rows in two chunks: die after the checkpoint of the first one.
    _finish(_start("moe", a, [argv(a, "x1", 1)], kill_at=1), rc=-signal.SIGKILL)
    _finish(whole)
    assert not list((a / "x1").glob("shard_*.json")) and list((a / "x1").glob("chunk_ckpt_*.pt"))
    shutil.move(a / "x1", b / "x1")
    with monkeypatch.context() as mp:  # planted fault: finishing with another batch size
        mp.setenv("FITQ_FISHER_BWD_BS", "1")
        assert fisher_sens.main(argv(b, "x1", 1)) == 2
    assert "batch_sizes" in capsys.readouterr().err
    assert "done_rows=8/16" in _finish(_start("moe", b, [argv(b, "x1", 1)]))

    files = {}
    for name, last in (("ref", a / "s1"), ("res", b / "x1")):
        hout = tmp_path / f"hout_{name}"
        files[name] = _merge([a / "s0", last], tmp_path / name, "--emit-hout", str(hout))
        files[name] += json.dumps(json.loads((hout / "manifest.json").read_text())["files"]).encode()
    assert files["ref"] == files["res"]


def test_memory_of_this_machine_and_refused_merges(tmp_path, monkeypatch, capsys):
    m = _machine(tmp_path, "moe", 0)

    def shard(name: str, i: int, here: int | None = 1) -> Path:
        assert fisher_sens.main(_argv(m, m / name / f"s{i}", f"{i}/4", here)) == 0
        return m / name / f"s{i}"

    def refused(bad: Path, why: str) -> None:
        capsys.readouterr()
        _merge([good[0], good[1], bad, good[3]], tmp_path / "no", rc=2)
        assert f"shard 2 mismatch on '{why}'" in capsys.readouterr().err

    good = [shard("good", i) for i in range(4)]
    _merge(good, tmp_path / "ok")
    _merge([good[0], good[1], good[3]], tmp_path / "no", rc=2)

    # Memory for a chunk of 8 rows, or of 2 rows if four shards share it.
    with monkeypatch.context() as mp:
        mp.setattr("fitq.convert.runner.available_host_ram_bytes", lambda *a, **k: 200_000)
        tight = {here: shard(f"here{here}", 2, here) for here in (1, 2, None)}
        shared = [shard("hereNone", i, None) for i in (0, 1, 3)]
    chunks = [
        json.loads((d / "shard_2_of_4.json").read_text())["batch_sizes"]["chunk_fwd_bwd_by_rows"]["8"][0]
        for d in tight.values()
    ]
    assert chunks == [8, 4, 2]
    refused(tight[2], "batch_sizes")
    # Shards that count as one machine's merge as before; a difference only warns and names the option.
    capsys.readouterr()
    _merge([*shared[:2], tight[None], shared[2]], tmp_path / "same")
    assert "warning" not in capsys.readouterr().err
    _merge([*shared[:2], shard("plain", 2, None), shared[2]], tmp_path / "warned")
    assert "--shards-here" in capsys.readouterr().err

    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_BWD_BS", "1")
        refused(shard("batch", 2), "batch_sizes")
    # One other weight of the same shape is another model.
    [wf] = (m / "model").glob("*.safetensors")
    tensors = load_file(wf)
    save_file({**tensors, "lm_head.weight": tensors["lm_head.weight"] + 1}, wf)
    refused(shard("tuned", 2), "model_sha256")
    save_file(tensors, wf)
    shutil.rmtree(m / "text")
    _make_calib_dir(m / "text", n_rows=32, seq_len=16, vocab=100, seed=5)
    refused(shard("text", 2), "text_sha256")


@pytest.mark.parametrize("rows", [18, 5])
def test_shards_of_unequal_length_merge(tmp_path, rows):
    m = _machine(tmp_path, "moe", 0, rows=rows)
    for i in range(8):
        assert fisher_sens.main(_argv(m, m / f"s{i}", f"{i}/8")) == 0
    assert json.loads(_merge([m / f"s{i}" for i in range(8)], tmp_path / "merged"))["rows"] == rows


def test_shards_here_is_checked():
    assert [shard_split.resolve_shards_here(k, 8) for k in (None, 1, 8)] == [8, 1, 8]
    for k in (0, 9):
        with pytest.raises(FisherSensitivityError, match="--shards-here"):
            shard_split.resolve_shards_here(k, 8)
