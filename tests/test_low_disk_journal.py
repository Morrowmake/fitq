# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from fitq.convert.runtime import low_disk as ld
from fitq.format import writer as fmt
from tests.test_fitq2_safetensors import _sample_v2_bundle, _meta_v2, NAMES_01


def _fixture(root):
    raw, _ = _sample_v2_bundle()
    records = [fmt.pack_record(r, NAMES_01) for r in raw]
    parts = root / "layers/L000.parts"
    parts.mkdir(parents=True)
    experts = [r for r in records if r.entry["role"] == "experts"]
    assert len(experts) == 4
    for i in range(2):
        torch.save(dict(records=experts[i::2][::-1], stats={}, orig=None), parts / f"e{i:04d}.pt")
    return records


def _run(root, records, *, target=900):
    layer = root / "layers/L000.pt"
    if not layer.exists():
        assert len(ld.save_layer(layer, records, {"ok": 7}, NAMES_01, "sig")) == 2
    assert torch.load(layer, weights_only=False)["stats"] == {"ok": 7}
    assert ld.active(root, "sig", True)
    j = ld.Journal(root, root / "out", "sig")
    w = fmt.DirectWriter(root / "out", NAMES_01, shard_bytes=target, verify_prepacked=True)
    try:
        j.plan(w, layer)
        w.begin(_meta_v2(), journal=j)
        if not j.ready:
            j.transfer(w)
            j.put_inline(w, layer)
            w.finish()
    finally:
        w.abort()


def _reference(root, records, target=900):
    w = fmt.DirectWriter(root, NAMES_01, shard_bytes=target)
    for r in records:
        w.plan(r)
    w.begin(_meta_v2())
    for r in records:
        w.put(r)
    w.finish()
    return _contents(root)


def _contents(root):
    return {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}


def _kill(fn, method, index, after):
    pid = os.fork()
    if not pid:
        original = getattr(os, method)
        def fault(*args, **kw):
            nonlocal index
            selected = method != "unlink" or Path(args[0]).name.startswith("e")
            if selected:
                index -= 1
                if index == 0 and not after:
                    os._exit(81)
            result = original(*args, **kw)
            if selected and index == 0:
                os._exit(81)
            return result
        setattr(os, method, fault)
        try:
            fn()
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(82)
        os._exit(0)
    status = os.waitpid(pid, 0)[1]
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) in (0, 81)
    return os.WEXITSTATUS(status) == 81


def _isolated(fn, root):
    # Fork only from a fresh interpreter without background pytest or runtime threads.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    code = ("from pathlib import Path; import sys; "
            f"from {fn.__module__} import {fn.__name__}; {fn.__name__}(Path(sys.argv[1]))")
    subprocess.run([sys.executable, "-c", code, str(root)], env=env, check=True)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires process exit")
def test_death_at_every_boundary(tmp_path):
    _isolated(_exercise_layer, tmp_path)


def _exercise_layer(tmp_path):
    records = _fixture(tmp_path / "base")
    expected = _reference(tmp_path / "gold", records)
    assert len(expected) > 4
    for method in ("replace", "unlink", "fsync"):
        for after in (False, True):
            for i in range(1, 150):
                root = tmp_path / f"{method}_{i}_{after}"
                shutil.copytree(tmp_path / "base", root)
                died = _kill(lambda: _run(root, records), method, i, after)
                if died:
                    _run(root, records)
                assert _contents(root / "out") == expected
                assert not list((root / "layers/L000.parts").glob("*.pt"))
                if not died:
                    break
            assert 2 < i < 149


@pytest.mark.parametrize("fault", ["missing", "truncated", "flip", "plan", "symlink", "traversal", "journal"])
def test_failed_recovery(tmp_path, fault):
    records = _fixture(tmp_path)
    layer = tmp_path / "layers/L000.pt"
    assert ld.save_layer(layer, records, {"ok": 7}, NAMES_01, "sig")
    w = fmt.DirectWriter(tmp_path / "out", NAMES_01, shard_bytes=900, verify_prepacked=True)
    j = ld.Journal(tmp_path, tmp_path / "out", "sig")
    j.plan(w, layer)
    w.begin(_meta_v2(), journal=j)
    name = next(iter(j.chunks.values()))[0]
    j.transfer(w)
    w.abort()
    p = w.shard_tmps[w.shard_map[name]]
    if fault == "missing":
        p.unlink()
    if fault == "truncated":
        p.write_bytes(b"")
    if fault == "flip":
        data = bytearray(p.read_bytes())
        data[next(iter(w.offs[name].values()))] ^= 1
        p.write_bytes(data)
    if fault == "symlink":
        next(iter(j.chunks)).symlink_to(layer)
    if fault == "traversal":
        obj = torch.load(layer, weights_only=False)
        next(r for r in obj["records"] if isinstance(r, ld.ChunkRecord)).file = "../e0000.pt"
        torch.save(obj, layer)
    if fault == "journal":
        j.path.write_bytes(b"corrupt\n{}")
    with pytest.raises((fmt.HxFormatError, FileNotFoundError)):
        _run(tmp_path, records, target=50000 if fault == "plan" else 900)
    assert not (tmp_path / "out" / fmt.MANIFEST_NAME).exists()


def test_disk_credits_payload_ram_and_exhaustion(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fitq.format import disk_credits as dc

    sizes = [10000, 10000, 4000, 5000]
    paths = [tmp_path / f"L{i}.pt" for i in range(4)]
    for path in paths:
        path.write_bytes(b"x")
    shard = tmp_path / "weights.partial"
    shard.touch()
    w = SimpleNamespace(shard_tmps=[shard], shards_meta=[{"bytes": sum(sizes)+123}],
                        sizes={i: {"scale": 2, "data": n-2} for i, n in enumerate(sizes)},
                        shard_map=dict.fromkeys(range(4), 0))
    args = (w, paths, [[i] for i in range(4)], set(range(4)), [1]*4)
    waves = list(dc.disk_waves(*args, 0, 4))
    assert [list(r) for r in waves] == [[0], [1], [2, 3]]
    assert len(list(dc.disk_waves(*args, 1, 4))) == 4
    monkeypatch.setattr(dc.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(fmt.HxFormatError, match="destination space"):
        next(dc.disk_waves(*args, 0, 4))
    assert all(p.exists() for p in paths)


def test_low_disk_source_sync_and_sidecar_faults(tmp_path, monkeypatch):
    from fitq.format.disk_credits import backing_files

    source = tmp_path / "L000.pt"
    rec = fmt.pack_record(_sample_v2_bundle()[0][0], NAMES_01)
    torch.save(dict(records=[rec]), source)
    dst = tmp_path / "out.partial"
    dst.touch()
    sizes = fmt._check_prepacked_meta(rec, NAMES_01)
    offset, offsets = 0, {}
    for key, length in sizes.items():
        offsets[key] = offset
        offset += length
    plan = {rec.name: (rec.entry, sizes, rec.sha256, offsets, 0)}

    def fail(*_):
        raise OSError("sync failure")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="sync failure"):
        fmt._put_source(source, [dst], 0, plan, {}, NAMES_01, delete_after=True)
    assert source.exists()
    rec.parts[key] = fmt.DiskPartRef(str(tmp_path / "L000.data.bin"), length)
    with pytest.raises(fmt.HxFormatError, match="sidecar"):
        backing_files(source, [rec])
    monkeypatch.setattr(os, "pwrite", lambda *_: 0)
    with pytest.raises(OSError, match="short shard write"):
        fmt._pwrite_all(0, memoryview(b"x"), 0)


def test_disk_credits_independent_mounts_and_late_exhaustion(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fitq.format import disk_credits as dc

    def shard(dev):
        return SimpleNamespace(parent=dev, stat=lambda: SimpleNamespace(st_dev=dev))

    w = SimpleNamespace(shard_tmps=[shard(11), shard(12)], shards_meta=[{"bytes": 20}, {"bytes": 10}],
                        sizes={i: {"data": 10} for i in range(3)}, shard_map={0: 0, 1: 1, 2: 0})
    free = {11: 1 << 30, 12: 1 << 30}
    monkeypatch.setattr(dc.shutil, "disk_usage", lambda p: SimpleNamespace(free=free[p]))
    args = (w, ["a", "b", "c"], [[0], [1], [2]], set(), [1]*3, 0, 3)
    waves = dc.disk_waves(*args)
    assert list(next(waves)) == [0, 1]
    free[11] = 0
    with pytest.raises(fmt.HxFormatError, match="after low-disk"):
        next(waves)
    with pytest.raises(fmt.HxFormatError, match="destination space"):
        next(dc.disk_waves(*args))


def test_low_disk_release_keeps_descriptor_on_backing_failure(tmp_path, monkeypatch):
    from fitq.format.disk_credits import release_source

    source, backing = tmp_path / "s.pt", tmp_path / "s.data.bin"
    source.touch()
    backing.touch()
    original = Path.unlink

    def fail(path, **kw):
        if path == backing:
            raise PermissionError("busy")
        return original(path, **kw)

    monkeypatch.setattr(Path, "unlink", fail)
    with pytest.raises(PermissionError, match="busy"):
        release_source(source, [backing])
    assert source.exists() and backing.exists()


def test_existing_journal_requires_explicit_low_disk_opt_in(tmp_path):
    ld.enable(tmp_path, "sig")
    with pytest.raises(ld.HxFormatError, match="requires --low-disk-resumeoff"):
        ld.active(tmp_path, "sig", False)
    assert ld.active(tmp_path, "sig", True)
