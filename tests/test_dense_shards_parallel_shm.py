"""Tests for Fix #21: parallel safetensors + /dev/shm staging for intra-layer dense shard blobs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from fitq.convert import dense_io as dio
from fitq.convert.driver_workers import _copy_task_meta, load_dense_shard_inputs
from fitq.convert.hout import HOUT_DENSE_TRIU_KEY, pack_sym_triu


class _FakeHoutSource:
    def __init__(self, root: Path, raw_layer: dict) -> None:
        self.root = root
        self.legacy = False
        self._raw = raw_layer
        self.subset_calls = 0

    def _load_raw_layer(self, l: int) -> dict:
        return self._raw

    def layer_dense_subset(self, l: int, names) -> dict[str, torch.Tensor]:
        from fitq.convert.hout import unpack_dense_hout

        self.subset_calls += 1
        raw_d = self._raw["dense"]
        sub = {k: raw_d[k] for k in names if k in raw_d}
        triu = self._raw.get(HOUT_DENSE_TRIU_KEY)
        triu_sub = {k: triu[k] for k in sub if triu and k in triu} if triu else None
        return unpack_dense_hout(sub, triu_sub)


def _make_sym(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=g, dtype=torch.float32)
    return (a + a.T) * 0.5


def test_shm_staging_stages_raw_leaders_and_packed_hout_zero_worker_hsrc_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dcap = tmp_path / "L002.dshards"
    dcap.mkdir()
    store_dir = tmp_path / "parts"
    store_dir.mkdir()
    hout_root = tmp_path / "hout"
    hout_root.mkdir()
    (hout_root / "layer002.pt").write_bytes(b"stub")

    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    monkeypatch.setattr(dio, "choose_dense_shard_blob_dir", lambda _dcap, _est: fake_shm)

    H0 = _make_sym(16, 1)
    H1 = _make_sym(12, 2)
    up0 = {"q": torch.randn(16, 16)}
    Ho_q = _make_sym(16, 3)
    Ho_o = _make_sym(12, 4)
    raw_layer = {
        "dense": {"self_attn.q_proj": pack_sym_triu(Ho_q), "self_attn.o_proj": pack_sym_triu(Ho_o)},
        HOUT_DENSE_TRIU_KEY: {"self_attn.q_proj": 16, "self_attn.o_proj": 12},
    }
    hsrc = _FakeHoutSource(hout_root, raw_layer)
    hres = {
        "leader": {"self_attn.q_proj": "self_attn.q_proj", "self_attn.o_proj": "self_attn.o_proj"},
        "n": {"self_attn.q_proj": 100, "self_attn.o_proj": 100},
        "n_tok": 100,
        "H": {"self_attn.q_proj": H0, "self_attn.o_proj": H1},
        "up": {"self_attn.q_proj": up0},
    }
    tasks = [
        {"tag": "d00_0000", "names": ["self_attn.q_proj"], "leaders": ["self_attn.q_proj"], "numel": 256, "two": True},
        {"tag": "d00_0001", "names": ["self_attn.o_proj"], "leaders": ["self_attn.o_proj"], "numel": 144, "two": True},
    ]

    blob_dir, need_direct, leader_files, man_tasks = dio.write_dense_shard_blobs(
        dcap=dcap, l=2, stage=0, hres=hres, hd={"self_attn.q_proj", "self_attn.o_proj"}, hsrc=hsrc,
        tasks=tasks, todo_tasks=tasks, store_dir=store_dir, copy_task_meta=_copy_task_meta,
    )
    assert blob_dir == fake_shm
    assert need_direct is True
    assert all(f.endswith(".safetensors") for f in leader_files.values())
    assert all(mt["hout_file"].endswith(".safetensors") for mt in man_tasks)

    man = {
        "hres_meta": {"leader": hres["leader"], "n": hres["n"], "n_tok": hres["n_tok"]},
        "leader_files": leader_files,
        "tasks": man_tasks,
        "blob_dir": str(blob_dir),
    }
    (dcap / "manifest_00.json").write_text(json.dumps(man), encoding="utf-8")

    # Workers load 0-bit exact H, up, and H_out from blob_dir with ZERO redundant hsrc.layer_dense_subset() calls!
    h_sub0, ho_sub0 = load_dense_shard_inputs(dcap, man, man_tasks[0], hsrc=hsrc)
    h_sub1, ho_sub1 = load_dense_shard_inputs(dcap, man, man_tasks[1], hsrc=hsrc)
    assert hsrc.subset_calls == 0
    assert torch.equal(h_sub0["H"]["self_attn.q_proj"], H0)
    assert torch.equal(h_sub0["up"]["self_attn.q_proj"]["q"], up0["q"])
    assert torch.equal(ho_sub0["self_attn.q_proj"], Ho_q)
    assert torch.equal(h_sub1["H"]["self_attn.o_proj"], H1)
    assert torch.equal(ho_sub1["self_attn.o_proj"], Ho_o)

    # cleanup_dense_shards removes both dcap and external shm blob_dir cleanly.
    dio.cleanup_dense_shards(dcap)
    assert not dcap.exists()
    assert not fake_shm.exists()


def test_disk_fallback_packs_triu_and_preserves_direct_hout_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FITQ_DSHARD_SHM", "0")
    dcap = tmp_path / "L003.dshards"
    dcap.mkdir()
    store_dir = tmp_path / "parts"
    store_dir.mkdir()
    hout_root = tmp_path / "hout"
    hout_root.mkdir()
    (hout_root / "layer003.pt").write_bytes(b"stub")

    H0 = _make_sym(10, 5)
    Ho_q = _make_sym(10, 6)
    raw_layer = {
        "dense": {"self_attn.q_proj": pack_sym_triu(Ho_q)},
        HOUT_DENSE_TRIU_KEY: {"self_attn.q_proj": 10},
    }
    hsrc = _FakeHoutSource(hout_root, raw_layer)
    hres = {"leader": {"self_attn.q_proj": "self_attn.q_proj"}, "n": {"self_attn.q_proj": 50}, "H": {"self_attn.q_proj": H0}}
    tasks = [{"tag": "d00_0000", "names": ["self_attn.q_proj"], "leaders": ["self_attn.q_proj"], "numel": 100, "two": True}]

    blob_dir, need_direct, leader_files, man_tasks = dio.write_dense_shard_blobs(
        dcap=dcap, l=3, stage=0, hres=hres, hd={"self_attn.q_proj"}, hsrc=hsrc,
        tasks=tasks, todo_tasks=tasks, store_dir=store_dir, copy_task_meta=_copy_task_meta,
    )
    assert blob_dir == dcap
    assert need_direct is True
    assert man_tasks[0]["hout_file"] is None
    # On disk fallback, symmetric H must be triu-packed (~50% smaller).
    raw_leader = torch.load(dcap / leader_files["self_attn.q_proj"], map_location="cpu", weights_only=False)
    assert "H_triu" in raw_leader and raw_leader["H_dim"] == 10

    man = {
        "hres_meta": {"leader": hres["leader"], "n": hres["n"], "n_tok": None},
        "leader_files": leader_files,
        "tasks": man_tasks,
        "hout_source": {"layer": 3, "file": "layer003.pt"},
    }
    h_sub, ho_sub = load_dense_shard_inputs(dcap, man, man_tasks[0], hsrc=hsrc)
    assert hsrc.subset_calls == 1
    assert torch.equal(h_sub["H"]["self_attn.q_proj"], H0)
    assert torch.equal(ho_sub["self_attn.q_proj"], Ho_q)


def test_missing_blob_raises_file_not_found_loudly(tmp_path: Path) -> None:
    dcap = tmp_path / "L004.dshards"
    dcap.mkdir()
    man = {
        "hres_meta": {"leader": {"q": "q"}, "n": {"q": 10}, "n_tok": 10},
        "leader_files": {"q": "missing_leader.safetensors"},
        "tasks": [{"tag": "d00_0000", "names": ["q"], "leaders": ["q"], "two": False, "hout_file": None}],
    }
    with pytest.raises(FileNotFoundError):
        load_dense_shard_inputs(dcap, man, man["tasks"][0])
