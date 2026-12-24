"""Tests for quantize-orchestrated /dev/shm fisher_hout shard staging and OpenMP-safe blend_hout_dirs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from fitq.budget import fisher_hout as fh_mod
from fitq.convert.runtime import subprocess_orch as orch
from fitq.convert.runtime.subprocess_orch import atomic_hash_torch_save


class _DummyProc:
    def __init__(self, rc: int = 0) -> None:
        self._rc = rc

    def poll(self) -> int:
        return self._rc

    def wait(self) -> int:
        return self._rc


def _make_sens_stage(tmp_path: Path, name: str = "sensitivity") -> dict:
    sens_dir = tmp_path / name
    hout_out = tmp_path / f"hout_{name}"
    shards = []
    for idx in range(2):
        sd = sens_dir / f"shard_{idx}"
        sd.mkdir(parents=True, exist_ok=True)
        shards.append({
            "gpu": str(idx),
            "shard": f"{idx}/2",
            "out": str(sd),
            "argv": ["--shard", f"{idx}/2", "--out", str(sd), "--emit-hout", str(sd / "hout"), "--hout-sums", "split"],
        })
    return {
        "name": name,
        "module": "fitq.budget.fisher_sens",
        "multi_gpu": {
            "gpus": ["0", "1"],
            "shards": shards,
            "merge_argv": ["--merge", str(sens_dir / "shard_0"), str(sens_dir / "shard_1"), "--out", str(sens_dir), "--emit-hout", str(hout_out)],
        },
    }


def test_run_parallel_shard_merge_stages_fisher_hout_in_shm_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    monkeypatch.setattr(fh_mod, "resolve_multigpu_hout_staging_root", lambda *_a, **_kw: fake_shm)

    for stage_name in ("sensitivity", "sensitivity_personal"):
        stage = _make_sens_stage(tmp_path / stage_name, name=stage_name)
        seen_shard_emit: list[str] = []
        seen_merge_argv: list[str] = []

        def _fake_spawn(_mod, argv, extra_env=None):
            val = orch._extract_flag_value(argv, "--emit-hout")
            assert val is not None
            seen_shard_emit.append(val)
            assert Path(val).parent.parent == fake_shm
            assert Path(val).parent.name.startswith("fitq-fhout-")
            return _DummyProc(0)

        def _fake_run(_mod, argv, extra_env=None):
            seen_merge_argv[:] = list(argv)
            return 0

        rc = orch.run_parallel_shard_merge(
            stage, keep_work=False, shm_root=fake_shm,
            spawn_stage_fn=_fake_spawn, run_stage_fn=_fake_run,
        )
        assert rc == 0
        assert len(seen_shard_emit) == 2
        assert "--prune-hout-shards" in seen_merge_argv
        # Staging dir in fake_shm must be fully cleaned up after stage exit (zero leaks).
        assert list(fake_shm.iterdir()) == []


def test_run_parallel_shard_merge_keeps_disk_on_keep_work_or_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    monkeypatch.setattr(fh_mod, "resolve_multigpu_hout_staging_root", lambda *_a, **_kw: fake_shm)

    # 1. keep_work=True must stay on disk (never stage to /dev/shm)
    stage_kw = _make_sens_stage(tmp_path / "kw")
    kw_emits: list[str] = []
    rc = orch.run_parallel_shard_merge(
        stage_kw, keep_work=True, shm_root=fake_shm,
        spawn_stage_fn=lambda _m, av, extra_env=None: (kw_emits.append(orch._extract_flag_value(av, "--emit-hout") or ""), _DummyProc(0))[1],
        run_stage_fn=lambda _m, _av, extra_env=None: 0,
    )
    assert rc == 0
    assert all(fake_shm not in Path(e).parents for e in kw_emits)

    # 2. Existing disk chunk_ckpt.json (resume) must stay on disk
    stage_res = _make_sens_stage(tmp_path / "res")
    (Path(stage_res["multi_gpu"]["shards"][0]["out"]) / "chunk_ckpt.json").write_text("{}", encoding="utf-8")
    res_emits: list[str] = []
    rc2 = orch.run_parallel_shard_merge(
        stage_res, keep_work=False, shm_root=fake_shm,
        spawn_stage_fn=lambda _m, av, extra_env=None: (res_emits.append(orch._extract_flag_value(av, "--emit-hout") or ""), _DummyProc(0))[1],
        run_stage_fn=lambda _m, _av, extra_env=None: 0,
    )
    assert rc2 == 0
    assert all(fake_shm not in Path(e).parents for e in res_emits)


def test_blend_hout_dirs_pins_single_omp_thread_and_restores_on_success_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_dirs: list[Path] = []
    for idx in range(2):
        d = tmp_path / f"in_{idx}"
        d.mkdir()
        files = {}
        for li in range(3):
            fn = f"layer{li:03d}.pt"
            files[fn] = atomic_hash_torch_save({"dense": {"q": torch.full((16,), float(idx + li + 1))}}, d / fn)
        man = {
            "builder": fh_mod.FISHER_HOUT_BUILDER,
            "version": fh_mod.FISHER_HOUT_VERSION,
            "estimator": fh_mod.FISHER_HOUT_ESTIMATOR,
            "probes": 2,
            "probe_scaled": True,
            "model": {"model_type": "dummy", "n_layers": 3},
            "text": {"text_id": f"t{idx}", "rows": 4},
            "rows": 4,
            "seq_len": 8,
            "seed": 11,
            "rows_sha256": f"r{idx}",
            "files": files,
            "arith": None,
            "width_map_sha256": None,
        }
        (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        in_dirs.append(d)

    orig_threads = torch.get_num_threads()
    target_threads = 2 if orig_threads == 1 else orig_threads
    torch.set_num_threads(target_threads)
    seen_inside: list[int] = []
    orig_blend_one = fh_mod._blend_one_layer_file

    def _spy_blend_one(*args, **kwargs):
        seen_inside.append(torch.get_num_threads())
        return orig_blend_one(*args, **kwargs)

    monkeypatch.setattr(fh_mod, "_blend_one_layer_file", _spy_blend_one)
    try:
        fh_mod.blend_hout_dirs(in_dirs, [0.75, 0.25], tmp_path / "out_ok", procs=3, prune_inputs=False)
        assert seen_inside and all(t == 1 for t in seen_inside)
        assert torch.get_num_threads() == target_threads

        def _boom(*_a, **_kw):
            assert torch.get_num_threads() == 1
            raise RuntimeError("injected blend fault")

        monkeypatch.setattr(fh_mod, "_blend_one_layer_file", _boom)
        with pytest.raises(RuntimeError, match="injected blend fault"):
            fh_mod.blend_hout_dirs(in_dirs, [0.75, 0.25], tmp_path / "out_err", procs=3, prune_inputs=False)
        assert torch.get_num_threads() == target_threads
    finally:
        torch.set_num_threads(orig_threads)
