# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fitq repair-exact: inflated block-scaled exact tensors of a finished package get their shipped bytes back."""
from __future__ import annotations

import json
import os
import shutil

import pytest
import torch

from fitq.convert import assembly, repair_exact
from fitq.convert.ckpt import Checkpoint
from fitq.convert.enc.pmvit import PMCode
from fitq.format import block_float
from fitq.format.reader import HxFile
from fitq.verify import verify_target
from tests import test_multi_output_convert as M
from tests.test_all_adapters_fitq2 import _make_calib_dir
from tests.test_exact_block_float import _v41_with_drafter


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """(source, package as 2.0.4 wrote it, package with shipped exact tensors) of one synthetic model."""
    base = tmp_path_factory.mktemp("repair")
    model, calib = _v41_with_drafter(base), _make_calib_dir(base / "calib")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PMCode, "_encode", lambda self, X, keep=None, info=None, out_dec=None: M._cpu_fitq2_encode(
            self, X, keep=keep, info=info, out_dec=out_dec))
        for name in ("old", "new"):
            with mp.context() as m:
                if name == "old":
                    m.setattr(assembly, "_block_float_streams", lambda *_: [])
                argv = M._base_driver_argv(model, calib, base / name, base / f"work-{name}", extra=[
                    "--mtp", "exact", "--table", "exact", "--vision", "exact", "--shard-gb", "0.0002"])
                M._run_driver([x for x in argv if x != "--allow-split-groups"])
    return model, base / "old", base / "new"


def test_repaired_package_is_what_a_conversion_writes_now(packages, tmp_path):
    source, old, new = packages
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    dry = repair_exact.repair(old, source, tmp_path / "dry", dry_run=True)
    assert dry["tensors"] == 14 and not list(tmp_path.iterdir())
    res = repair_exact.repair(old, source, tmp_path / "out")
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before
    assert res["bytes_after"] < res["bytes_before"] / 2 and res["tensors"] == 14

    with HxFile(tmp_path / "out") as r, HxFile(new) as n, HxFile(old) as o:
        assert r.weights_sha256 == n.weights_sha256 == res["weights_sha256"] != o.weights_sha256
        assert r.required_features == ["exact_block_float"] and set(r.tensors) == set(n.tensors)
        ck, compared = Checkpoint(source), 0
        for name in o.tensors:
            if o.tensors[name]["kind"] != "exact":
                continue
            assert torch.equal(r.exact_tensor(name).to(o.exact_tensor(name).dtype), o.exact_tensor(name)), name
            if ck.blockfp(name) is not None:
                assert torch.equal(r.weight(name), ck.get(name))
                compared += 1
        assert compared == 14
        changed = {s["file"] for s in r.shards} & set(res["files"])
        assert 0 < len(changed) < len(r.shards)
        for s in r.shards:   # the other shards are the same files
            assert (s["file"] in changed) or os.path.samefile(old / s["file"], tmp_path / "out" / s["file"])
    assert verify_target(tmp_path / "out")["ok"]
    again = repair_exact.repair(tmp_path / "out", source, tmp_path / "again")
    assert again["tensors"] == 0 and not (tmp_path / "again").exists()


def test_subfolders_are_kept(packages, tmp_path):
    source, old, _ = packages
    pkg = tmp_path / "pkg"
    shutil.copytree(old, pkg)
    for name in ("assets/deep/a.txt", ".cache/huggingface/download/x.metadata"):
        (pkg / name).parent.mkdir(parents=True)
        (pkg / name).write_text(name)
    repair_exact.repair(pkg, source, tmp_path / "out")
    assert (tmp_path / "out/assets/deep/a.txt").read_text() == "assets/deep/a.txt"
    assert not (tmp_path / "out/.cache").exists()
    files = {str(p.relative_to(pkg)) for p in pkg.rglob("*") if p.is_file() and ".cache" not in p.parts}
    assert files == {str(p.relative_to(tmp_path / "out")) for p in (tmp_path / "out").rglob("*") if p.is_file()}


def test_a_shard_is_laid_out_as_the_writer_does(packages):
    """The untouched layout function reproduces every shard of a real package: header, padding and payload."""
    from fitq.format.header import part_sizes
    from fitq.format.safetensors_v2 import plan_safetensors_shards

    _, old, _ = packages
    with HxFile(old) as f:
        assert len(f.shards) > 2
        for i, s in enumerate(f.shards):
            mine = {n: e for n, e in f.tensors.items() if e["shard"] == i}
            plan = plan_safetensors_shards(mine, {n: part_sizes(e) for n, e in mine.items()})
            assert (old / s["file"]).read_bytes().startswith(plan["shard_layouts"][0]["header_prefix"])
            assert plan["shard_layouts"][0]["total_bytes"] == s["bytes"]


def test_planted_other_source_is_refused_before_anything_is_written(packages, tmp_path):
    source, old, _ = packages
    other = tmp_path / "other"
    other.mkdir()
    for p in source.iterdir():
        (other / p.name).write_bytes(p.read_bytes())
    src = Checkpoint(other).blockfp("mtp.0.ffn.experts.2.w1.weight")
    h = src.raw[src.name]
    with open(h["file"], "r+b") as f:   # one nibble of one FP4 element
        f.seek(h["base"] + h["data_offsets"][1] - 1)
        b = f.read(1)[0]
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([b ^ 0x10]))
    assert repair_exact.main([str(old), str(other), str(tmp_path / "out")]) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other"]


@pytest.mark.parametrize("is_input", [False, True])
def test_repair_preserves_existing_partial_directory(packages, tmp_path, is_input):
    source, old, new = packages
    partial = tmp_path / "out.partial"
    if is_input:
        old = shutil.copytree(old, partial)
    else:
        partial.mkdir()
        (partial / "keep.txt").write_text("unrelated data")
    before = {p.name: p.read_bytes() for p in partial.iterdir()}
    res = repair_exact.repair(old, source, tmp_path / "out")
    assert {p.name: p.read_bytes() for p in partial.iterdir()} == before
    with HxFile(new) as n:
        assert res["weights_sha256"] == n.weights_sha256
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "out.partial"]


def test_repair_rejects_output_inside_package_before_writing(packages, tmp_path, monkeypatch):
    source, old, _ = packages
    pkg = shutil.copytree(old, tmp_path / "pkg")
    alias = tmp_path / "alias"
    alias.symlink_to(pkg, target_is_directory=True)
    monkeypatch.setattr(repair_exact, "_write_shard", lambda *args: pytest.fail("started writing"))
    for parent in (pkg, alias):
        with pytest.raises(repair_exact.RepairError, match="outside"):
            repair_exact.repair(pkg, source, parent / "nested" / "out")
        assert not (pkg / "nested").exists()


def test_repair_rejects_link_to_staging_parent(packages, tmp_path, monkeypatch):
    source, old, _ = packages
    pkg = shutil.copytree(old, tmp_path / "pkg")
    dest = tmp_path / "dest"
    dest.mkdir()
    (pkg / "assets").symlink_to(dest, target_is_directory=True)
    place = repair_exact._place

    def guard(src, dst):
        if src.resolve().is_relative_to(dest.resolve()):
            pytest.fail("copying the staging directory into itself")
        place(src, dst)

    monkeypatch.setattr(repair_exact, "_place", guard)
    with pytest.raises(repair_exact.RepairError, match="link"):
        repair_exact.repair(pkg, source, dest / "out")
    assert not list(dest.iterdir())


def test_a_stopped_run_leaves_no_package_and_starts_again(packages, tmp_path, monkeypatch):
    source, old, new = packages
    real = repair_exact._write_shard

    def crash(path, *a):
        real(path, *a)
        raise RuntimeError("planted crash")
    monkeypatch.setattr(repair_exact, "_write_shard", crash)
    with pytest.raises(RuntimeError):
        repair_exact.repair(old, source, tmp_path / "out")
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(repair_exact, "_write_shard", real)
    res = repair_exact.repair(old, source, tmp_path / "out")
    with HxFile(new) as n:
        assert res["weights_sha256"] == n.weights_sha256
    assert not (tmp_path / "out.partial").exists()


def test_planted_byte_in_the_new_records_is_found(packages, tmp_path, monkeypatch, capsys):
    source, old, _ = packages
    real = block_float.records

    def wrong(*a, **k):
        r = real(*a, **k)
        r[0].tensor.view(torch.uint8).reshape(-1)[0] ^= 1
        return r
    monkeypatch.setattr(block_float, "records", wrong)
    assert repair_exact.main([str(old), str(source), str(tmp_path / "out")]) == 1
    assert "not the source's values" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_existing_folder_is_not_touched(packages, tmp_path):
    source, old, _ = packages
    (tmp_path / "out").mkdir()
    assert repair_exact.main([str(old), str(source), str(tmp_path / "out")]) == 1
    assert list((tmp_path / "out").iterdir()) == []


def test_cli_dry_run_reports_sizes(packages, tmp_path, capsys):
    source, old, _ = packages
    assert repair_exact.main([str(old), str(source), str(tmp_path / "out"), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["tensors"] == 14
