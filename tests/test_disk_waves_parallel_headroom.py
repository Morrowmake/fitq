"""Tests for Fix #25: parallel low-disk WritePool waves when destination disk has ample headroom."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from fitq.format import disk_credits as dc


def _make_writer_and_sources(tmp_path: Path, sizes: list[int]):
    paths = [tmp_path / f"L{i:03d}.pt" for i in range(len(sizes))]
    for p in paths:
        p.write_bytes(b"x")
    shard = tmp_path / "weights.partial"
    shard.touch()
    w = SimpleNamespace(
        shard_tmps=[shard],
        shards_meta=[{"bytes": sum(sizes) + 123}],
        sizes={i: {"scale": 2, "data": n - 2} for i, n in enumerate(sizes)},
        shard_map=dict.fromkeys(range(len(sizes)), 0),
    )
    return w, paths


def test_disk_waves_scales_to_full_worker_parallelism_when_disk_is_roomy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes = [300 << 20] * 16  # 16 equal 300 MiB layers
    w, paths = _make_writer_and_sources(tmp_path, sizes)
    names = [[i] for i in range(len(sizes))]
    deletable = set(range(len(sizes)))
    resident = [1] * len(sizes)

    # 140 GiB free -> scale_with_free=True packs full 8-worker parallel waves ([0..7], [8..15])!
    monkeypatch.setattr(dc.shutil, "disk_usage", lambda _: SimpleNamespace(free=140 << 30))
    waves = [list(r) for r in dc.disk_waves(w, paths, names, deletable, resident, 0, 8, scale_with_free=True)]
    assert waves == [list(range(0, 8)), list(range(8, 16))]

    # Tight disk (only ~700 MiB net headroom left as each 300 MiB layer is written) -> clamps safely to 1-layer waves!
    rem_free = [(5 << 30) + (512 << 20)]
    monkeypatch.setattr(dc.shutil, "disk_usage", lambda _: SimpleNamespace(free=rem_free[0]))
    tight_waves = []
    for wv in dc.disk_waves(w, paths, names, deletable, resident, 0, 8, scale_with_free=True):
        tight_waves.append(list(wv))
        rem_free[0] -= len(wv) * (300 << 20)
    assert all(len(wv) == 1 for wv in tight_waves)
    assert len(tight_waves) == 16

    # RAM cap still strictly respected even on roomy disk!
    monkeypatch.setattr(dc.shutil, "disk_usage", lambda _: SimpleNamespace(free=140 << 30))
    ram_waves = [list(r) for r in dc.disk_waves(w, paths, names, deletable, resident, 3, 8, scale_with_free=True)]
    assert all(len(wv) <= 3 for wv in ram_waves)
    assert sum(len(wv) for wv in ram_waves) == 16
