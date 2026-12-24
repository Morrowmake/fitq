"""Tests for GIL-free native torch save/load SHA-256 verification and OpenMP-safe threaded H_out merge."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from fitq.budget import fisher_hout as fh_mod
from fitq.convert import hout_fast, hout_plan
from fitq.convert.hout_plan import HoutError, _load_verified_torch, _merge_files, _verify_existing_merged_layer
from fitq.convert.runtime.subprocess_orch import atomic_hash_torch_save


def test_atomic_hash_torch_save_and_verified_loaders_exact_and_fault_red(tmp_path: Path) -> None:
    payload = {
        "dense": {
            "a": torch.linspace(-2.0, 3.0, 64, dtype=torch.float32).reshape(8, 8),
            "b": torch.arange(16, dtype=torch.float32),
        }
    }
    shas: list[str] = []
    for fsync in (False, True):
        dst = tmp_path / f"layer_fsync_{int(fsync)}.pt"
        sha = atomic_hash_torch_save(payload, dst, fsync=fsync)
        shas.append(sha)
        assert sha == hashlib.sha256(dst.read_bytes()).hexdigest()
        assert not list(tmp_path.glob("*.tmp"))

        loaded_plan = _load_verified_torch(dst, sha)
        loaded_fast = hout_fast.load_verified_torch(dst, sha, "layer", error_cls=HoutError)
        assert _verify_existing_merged_layer(dst, sha) == sha
        for k, v in payload["dense"].items():
            assert torch.equal(loaded_plan["dense"][k], v)
            assert torch.equal(loaded_fast["dense"][k], v)
    # Temp filename differences must never perturb serialized zip bytes or SHA-256.
    assert shas[0] == shas[1]

    # Planted-fault RED controls: 1-byte corruption must fail loudly across all verified loaders.
    corrupt = tmp_path / "layer_fsync_0.pt"
    sha_orig = hashlib.sha256(corrupt.read_bytes()).hexdigest()
    raw = bytearray(corrupt.read_bytes())
    raw[-1] ^= 0x5A
    corrupt.write_bytes(bytes(raw))
    with pytest.raises(HoutError, match="sha256 differs"):
        _load_verified_torch(corrupt, sha_orig)
    with pytest.raises(HoutError, match="missing or altered"):
        hout_fast.load_verified_torch(corrupt, sha_orig, "layer", error_cls=HoutError)
    with pytest.raises(HoutError, match="sha256 differs"):
        _verify_existing_merged_layer(corrupt, sha_orig)


def _make_fake_fisher_shards(root: Path, *, n_shards: int = 3, n_layers: int = 4) -> list[Path]:
    sdirs: list[Path] = []
    for s in range(n_shards):
        sd = root / f"shard_{s}"
        sd.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}
        for li in range(n_layers):
            fn = f"layer{li:03d}.pt"
            rec = {
                "dense": {
                    "q_proj": torch.full((16,), float(s + 1) * (li + 1), dtype=torch.float32),
                    "o_proj": torch.full((16,), float(s + 2) * (li + 1), dtype=torch.float32),
                }
            }
            files[fn] = atomic_hash_torch_save(rec, sd / fn)
        man = {
            "builder": fh_mod.FISHER_HOUT_BUILDER,
            "version": fh_mod.FISHER_HOUT_VERSION,
            "estimator": fh_mod.FISHER_HOUT_ESTIMATOR,
            "probes": 2,
            "labels_k": 1,
            "probe_scaled": False,
            "shard": s,
            "num_shards": n_shards,
            "model": {"model_type": "dummy", "n_layers": n_layers},
            "text": {"text_id": "unit", "rows": n_shards * 2},
            "rows": 2,
            "total_rows": n_shards * 2,
            "seq_len": 8,
            "seed": 42,
            "rows_sha256": f"r{s}",
            "full_rows_sha256": "all_rows",
            "row_global_ids": [s * 2, s * 2 + 1],
            "n_layers": n_layers,
            "files": files,
            "commit": "test",
            "arithmetic": "test",
            "arith": None,
            "kl_mask_sha256": None,
            "valid_mask_sha256": None,
            "width_map_sha256": None,
        }
        (sd / fh_mod.SHARD_MANIFEST_NAME).write_text(json.dumps(man), encoding="utf-8")
        sdirs.append(sd)
    return sdirs


def test_threaded_fisher_merge_pins_single_omp_thread_restores_and_matches_serial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdirs = _make_fake_fisher_shards(tmp_path / "shards", n_shards=3, n_layers=4)
    out_serial = tmp_path / "merged_serial"
    out_par = tmp_path / "merged_par"

    fh_mod.merge_fisher_hout_shards(sdirs, out_serial, procs=1, prune_shards=False)

    orig_threads = torch.get_num_threads()
    target_threads = 2 if orig_threads == 1 else orig_threads
    torch.set_num_threads(target_threads)
    seen_inside: list[int] = []
    orig_merge_one = fh_mod._merge_one_layer_file

    def _spy_merge_one(*args, **kwargs):
        seen_inside.append(torch.get_num_threads())
        return orig_merge_one(*args, **kwargs)

    monkeypatch.setattr(fh_mod, "_merge_one_layer_file", _spy_merge_one)
    try:
        fh_mod.merge_fisher_hout_shards(sdirs, out_par, procs=4, prune_shards=False)
        assert seen_inside and all(t == 1 for t in seen_inside)
        assert torch.get_num_threads() == target_threads
    finally:
        torch.set_num_threads(orig_threads)

    man_s = json.loads((out_serial / "manifest.json").read_text(encoding="utf-8"))
    man_p = json.loads((out_par / "manifest.json").read_text(encoding="utf-8"))
    assert man_s["files"].keys() == man_p["files"].keys()
    for fn in man_s["files"]:
        ds = _load_verified_torch(out_serial / fn, man_s["files"][fn])
        dp = _load_verified_torch(out_par / fn, man_p["files"][fn])
        for k in ds["dense"]:
            assert torch.equal(ds["dense"][k], dp["dense"][k])


def test_merge_files_pins_single_omp_thread_and_restores_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parts = [tmp_path / "p0", tmp_path / "p1"]
    for p in parts:
        p.mkdir()
    jobs = []
    for li in range(3):
        fn = f"layer{li:03d}.pt"
        shas = []
        for idx, p in enumerate(parts):
            shas.append(atomic_hash_torch_save({"dense": {"x": torch.full((8,), float(idx + li + 1))}}, p / fn))
        jobs.append((fn, parts, shas))

    orig_threads = torch.get_num_threads()
    target_threads = 2 if orig_threads == 1 else orig_threads
    torch.set_num_threads(target_threads)
    seen_inside: list[int] = []
    orig_merge_one = hout_plan._merge_one

    def _spy_merge_one(job):
        seen_inside.append(torch.get_num_threads())
        return orig_merge_one(job)

    monkeypatch.setattr(hout_plan, "_merge_one", _spy_merge_one)
    out = tmp_path / "out_ok"
    out.mkdir()
    landed: dict[str, str] = {}
    try:
        _merge_files(out, jobs, 3, lambda fn, sha: landed.__setitem__(fn, sha), prune_shards=False)
        assert len(landed) == 3
        assert seen_inside and all(t == 1 for t in seen_inside)
        assert torch.get_num_threads() == target_threads

        # Error path must also restore original torch thread count.
        def _boom(_job):
            assert torch.get_num_threads() == 1
            raise RuntimeError("injected merge failure")

        monkeypatch.setattr(hout_plan, "_merge_one", _boom)
        with pytest.raises(RuntimeError, match="injected merge failure"):
            _merge_files(out, jobs, 3, lambda *_a: None, prune_shards=False)
        assert torch.get_num_threads() == target_threads
    finally:
        torch.set_num_threads(orig_threads)
