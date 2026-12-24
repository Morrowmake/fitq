"""Tests for RAM-bounded parallel commit writers in SharedHoutReducer."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
import torch

from fitq.convert import hout_reduce as hr_mod
from fitq.convert.hout_reduce import SharedHoutEmitter, SharedHoutReducer
from fitq.convert.sources import ids_sha256


def _rank_meta(ids: torch.Tensor, r: int, rows_per_rank: int, seed: int) -> dict:
    row0 = r * rows_per_rank
    sub = ids[row0 : row0 + rows_per_rank]
    return {
        "builder": hr_mod.BUILDER,
        "version": hr_mod.VERSION,
        "model": {"model_type": "dummy"},
        "signature": {
            "builder": hr_mod.BUILDER,
            "version": hr_mod.VERSION,
            "model": {"model_type": "dummy"},
            "seq_len": int(ids.shape[1]),
            "seed": seed,
        },
        "seq_len": int(ids.shape[1]),
        "seed": seed,
        "row0": row0,
        "rows": rows_per_rank,
        "rows_sha256": ids_sha256(sub),
        "labels": {"trunk": "t"},
        "arithmetic": "ieee",
        "code_sha256": "abc",
        "commit": "test",
        "seconds": 1.0,
        "files": {},
    }


def test_resolve_write_workers_scales_with_cpus_and_bounds_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: set(range(32)), raising=False)
    monkeypatch.setattr("fitq.convert.runner.available_host_ram_bytes", lambda **kw: 400 << 30)
    # 2.5 GiB dense layers on 32 cores + 400 GiB RAM -> 4 parallel writer threads
    assert SharedHoutReducer._resolve_write_workers(int(2.5 * (1 << 30))) == 4
    # Tight 8 GiB RAM with 2.5 GiB layers -> 0.15 * 8 GiB / 5 GiB -> clamped safely to 1
    monkeypatch.setattr("fitq.convert.runner.available_host_ram_bytes", lambda **kw: 8 << 30)
    assert SharedHoutReducer._resolve_write_workers(int(2.5 * (1 << 30))) == 1
    # 2-core host -> max(1, 2 // 2) = 1
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: {0, 1}, raising=False)
    monkeypatch.setattr("fitq.convert.runner.available_host_ram_bytes", lambda **kw: 400 << 30)
    assert SharedHoutReducer._resolve_write_workers(64 << 20) == 1


def test_parallel_writer_commits_all_layers_atomically_and_concurs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple writer threads run atomic_hash_torch_save concurrently while serializing reduce_state.json commits."""
    work_dir = tmp_path / "sr_work"
    stage_dir = tmp_path / "stage"
    out_dir = tmp_path / "out"
    work_dir.mkdir()
    stage_dir.mkdir()
    out_dir.mkdir()

    n_ranks, n_layers, seed = 2, 4, 7
    ids = torch.arange(16, dtype=torch.long).reshape(4, 4)
    text = {"text_id": "unit", "rows": 4}
    (work_dir / hr_mod.RANK0_INIT_FILE).write_text(
        json.dumps({"n_layers": n_layers, "has_mtp": False}), encoding="utf-8"
    )

    emit_err: list[BaseException] = []

    def _emit_workers() -> None:
        try:
            # Wait for reconcile_on_startup() to create reduce_state.json (and clear stale staging).
            deadline = time.monotonic() + 10.0
            while not (work_dir / hr_mod.REDUCE_STATE_FILE).is_file():
                if time.monotonic() > deadline:
                    raise TimeoutError("timed out waiting for reduce_state.json")
                time.sleep(0.005)
            for r in range(n_ranks):
                em = SharedHoutEmitter(
                    work_dir=work_dir, stage_dir=stage_dir, rank=r, world_size=n_ranks, n_chunks=1, max_inflight=8
                )
                for l in range(n_layers - 1, -1, -1):
                    em.emit(0, f"L{l:03d}", {"dense": {"q": torch.full((8,), float((r + 1) * (l + 1)))}})
                em.write_rank_meta(_rank_meta(ids, r, 2, seed))
        except BaseException as exc:
            emit_err.append(exc)
            reducer.stop()

    active = 0
    peak_active = 0
    lock = threading.Lock()
    orig_save = hr_mod.atomic_hash_torch_save

    def _spy_save(*args, **kwargs):
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
        time.sleep(0.08)
        try:
            return orig_save(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(hr_mod, "atomic_hash_torch_save", _spy_save)
    reducer = SharedHoutReducer(
        out_dir=out_dir, work_dir=work_dir, stage_dir=stage_dir,
        n_ranks=n_ranks, n_chunks=1, ids=ids, text=text, seed=seed,
        n_layers=n_layers, has_mtp=False, reduce_dtype="fp32",
        record_pid=False,
    )
    reducer._write_workers = 4
    th = threading.Thread(target=_emit_workers, daemon=True)
    th.start()
    try:
        man_p = reducer.run()
    finally:
        th.join(timeout=10.0)
    assert not emit_err, f"emitter failed: {emit_err[0]!r}"
    assert man_p.is_file()
    assert peak_active >= 2, f"expected concurrent writer threads, got peak_active={peak_active}"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert sorted(man["files"].keys()) == [f"layer{l:03d}.pt" for l in range(n_layers)]
    assert list(stage_dir.iterdir()) == []
    # Verify exact reduced values (sum of rank 0 + rank 1 = (1+2)*(l+1) = 3*(l+1)).
    for l in range(n_layers):
        rec = torch.load(str(out_dir / f"layer{l:03d}.pt"), map_location="cpu", weights_only=False)
        assert torch.equal(rec["dense"]["q"], torch.full((8,), float(3 * (l + 1))))


def test_parallel_writer_propagates_save_error_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planted fault: an I/O error in a background writer thread must fail reducer.run() loudly."""
    work_dir = tmp_path / "sr_work_err"
    stage_dir = tmp_path / "stage_err"
    out_dir = tmp_path / "out_err"
    work_dir.mkdir()
    stage_dir.mkdir()
    out_dir.mkdir()

    n_ranks, n_layers, seed = 1, 3, 11
    ids = torch.arange(8, dtype=torch.long).reshape(2, 4)
    text = {"text_id": "unit_err", "rows": 2}
    (work_dir / hr_mod.RANK0_INIT_FILE).write_text(
        json.dumps({"n_layers": n_layers, "has_mtp": False}), encoding="utf-8"
    )

    def _emit() -> None:
        try:
            while not (work_dir / hr_mod.REDUCE_STATE_FILE).is_file():
                time.sleep(0.005)
            em = SharedHoutEmitter(
                work_dir=work_dir, stage_dir=stage_dir, rank=0, world_size=n_ranks, n_chunks=1, max_inflight=8
            )
            for l in range(n_layers - 1, -1, -1):
                em.emit(0, f"L{l:03d}", {"dense": {"q": torch.ones(4)}})
            em.write_rank_meta(_rank_meta(ids, 0, 2, seed))
        except BaseException:
            reducer.stop()

    orig_save = hr_mod.atomic_hash_torch_save

    def _faulty_save(obj, dst, **kwargs):
        if Path(dst).name == "layer001.pt":
            raise OSError("planted disk error on layer001.pt")
        return orig_save(obj, dst, **kwargs)

    monkeypatch.setattr(hr_mod, "atomic_hash_torch_save", _faulty_save)
    reducer = SharedHoutReducer(
        out_dir=out_dir, work_dir=work_dir, stage_dir=stage_dir,
        n_ranks=n_ranks, n_chunks=1, ids=ids, text=text, seed=seed,
        n_layers=n_layers, has_mtp=False, reduce_dtype="fp32",
        record_pid=False,
    )
    reducer._write_workers = 3
    th = threading.Thread(target=_emit, daemon=True)
    th.start()
    try:
        with pytest.raises(OSError, match="planted disk error on layer001.pt"):
            reducer.run()
    finally:
        th.join(timeout=10.0)
