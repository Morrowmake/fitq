# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for Fix #4 (Shared-Accumulator Multi-GPU H_out Reduce) + parallel hout.merge() & fitq verify SHA-256."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch
from safetensors.torch import save_file

from fitq import quantize as fq_quantize
from fitq import verify as fq_verify
from fitq.budget import memory as mem
from fitq.convert import hout as fq_hout
from fitq.convert import hout_reduce as fq_reduce
from fitq.convert.arch import load_arch
from fitq.convert.runtime.compat import restore_fp32_state, save_fp32_state, set_ieee_fp32
from fitq.convert.runtime.subprocess_orch import compute_row_ranges, run_parallel_shard_merge
from fitq.convert.sources import file_sha256, ids_sha256
from fitq.format import container as hx
from fitq.format.records import ExactTensor, Plain8Tensor, SignVector


def _make_tiny_dense_model(
    root: Path,
    *,
    n_layers: int = 4,
    hidden: int = 32,
    inter: int = 64,
    vocab: int = 128,
    seed: int = 47,
) -> Path:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    mdir = root / f"tiny_qwen3_{n_layers}l_s{seed}"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
    )
    cfg.save_pretrained(mdir)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            if v.ndim == 1 and "norm" in k.lower():
                sd[k] = torch.ones(v.shape, dtype=torch.bfloat16).contiguous()
            elif "bias" in k.lower():
                sd[k] = torch.zeros(v.shape, dtype=torch.bfloat16).contiguous()
            else:
                sd[k] = (torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()
        else:
            sd[k] = torch.zeros(v.shape, dtype=v.dtype).contiguous()
    save_file(sd, str(mdir / "model.safetensors"))
    return mdir


def _make_packed_text_dir(root: Path, mdir: Path, ids: torch.Tensor, text_id: str = "test_shared_reduce") -> tuple[Path, dict]:
    tdir = root / f"text_{text_id}"
    tdir.mkdir(parents=True, exist_ok=True)
    tok_p = tdir / "tokens.pt"
    torch.save(ids, tok_p)
    sha = ids_sha256(ids)
    tid = f"st1-{text_id}-{sha[:12]}"
    man = {
        "format": "hx-sampletext/1",
        "text_id": tid,
        "role": "text",
        "rows": int(ids.shape[0]),
        "seq_len": int(ids.shape[1]),
        "model": {"config_sha256": file_sha256(mdir / "config.json")},
        "files": {"tokens.pt": {"ids_sha256": sha, "file_sha256": file_sha256(tok_p)}},
        "guards": [{"name": "sealed", "hits": 0}],
    }
    (tdir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return tdir, {"text_id": tid, "ids_sha256": sha, "rows": int(ids.shape[0]), "base_ids_sha256": sha}


def _assert_hout_bit_exact(out_a: Path, out_b: Path, n_layers: int) -> None:
    man_a = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    man_b = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
    assert man_a["files"].keys() == man_b["files"].keys()
    for l in range(n_layers):
        fn = f"layer{l:03d}.pt"
        da = torch.load(out_a / fn, map_location="cpu", weights_only=False)
        db = torch.load(out_b / fn, map_location="cpu", weights_only=False)
        assert set(da["dense"].keys()) == set(db["dense"].keys())
        for k in sorted(da["dense"]):
            assert torch.equal(da["dense"][k], db["dense"][k]), f"0-bit H_out mismatch on {fn}:{k}"


def _assert_hout_close(out_a: Path, out_b: Path, n_layers: int, *, rtol: float = 1e-4, atol: float = 1e-5) -> None:
    for l in range(n_layers):
        fn = f"layer{l:03d}.pt"
        da = torch.load(out_a / fn, map_location="cpu", weights_only=False)
        db = torch.load(out_b / fn, map_location="cpu", weights_only=False)
        assert set(da["dense"].keys()) == set(db["dense"].keys())
        for k in sorted(da["dense"]):
            torch.testing.assert_close(da["dense"][k], db["dense"][k], rtol=rtol, atol=atol)


def _available_devices() -> list[str]:
    if torch.cuda.is_available() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8"):
        n = torch.cuda.device_count()
        if n >= 2:
            return ["cuda:0", "cuda:1"]
        return ["cuda:0"]
    return ["cpu"]


def _run_inproc_shared_reduce(
    *,
    mdir: Path,
    ids: torch.Tensor,
    text_meta: dict,
    out_dir: Path,
    work_dir: Path,
    stage_dir: Path,
    n_ranks: int,
    n_chunks: int,
    devices: list[str],
    seed: int = 13,
    max_inflight: int = 2,
    reduce_dtype: str = "fp32",
    is_shm_stage: bool = False,
    on_commit=None,
    chunk_dirs: list[Path | None] | None = None,
) -> None:
    spans = compute_row_ranges(int(ids.shape[0]), n_ranks)
    reducer = fq_reduce.SharedHoutReducer(
        out_dir=out_dir,
        work_dir=work_dir,
        stage_dir=stage_dir,
        n_ranks=n_ranks,
        n_chunks=n_chunks,
        ids=ids,
        text=text_meta,
        seed=seed,
        reduce_dtype=reduce_dtype,
        log=lambda *_: None,
        is_shm_stage=is_shm_stage,
        record_pid=False,
        on_commit=on_commit,
    )
    reducer.reconcile_on_startup()
    red_err: list[BaseException] = []

    def _red_thread() -> None:
        try:
            reducer.run()
        except BaseException as exc:
            red_err.append(exc)
            fq_reduce._fsync_atomic_json(work_dir / fq_reduce.ABORT_FILE, {"reason": str(exc)})

    rt = threading.Thread(target=_red_thread, daemon=True)
    rt.start()

    w_errs: list[BaseException] = []

    def _worker(r: int) -> None:
        try:
            r0, r1 = spans[r]
            dev = devices[r % len(devices)]
            sub_ids = ids[r0:r1].contiguous()
            sub_text = dict(text_meta, rows=r1 - r0, base_ids_sha256=ids_sha256(sub_ids))
            emitter = fq_reduce.SharedHoutEmitter(
                work_dir=work_dir,
                stage_dir=stage_dir,
                rank=r,
                world_size=n_ranks,
                n_chunks=n_chunks,
                max_inflight=max_inflight,
                poll_sec=0.005,
            )
            cdir_r = chunk_dirs[r] if chunk_dirs is not None else None
            arch = load_arch(mdir, device=dev)
            fq_hout.build(
                arch, sub_ids, work_dir / f"rank_{r}", seed=seed, text=sub_text,
                work_dir=work_dir / f"rank_{r}" / "work", row0=r0, experts="off", sums="ieee",
                chunk_dir=cdir_r, log=lambda *_: None, shared_reduce=emitter,
            )
        except BaseException as exc:
            w_errs.append(exc)
            reducer.stop()

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(n_ranks)]
    saved_fp32 = save_fp32_state()
    saved_det = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    set_ieee_fp32(set_=True)
    torch.use_deterministic_algorithms(True)
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        rt.join(timeout=60.0)
    finally:
        restore_fp32_state(saved_fp32)
        torch.use_deterministic_algorithms(saved_det[0], warn_only=saved_det[1])
    if red_err and "shared hout reducer stopped" not in str(red_err[0]):
        raise red_err[0]
    if w_errs:
        raise w_errs[0]
    if red_err:
        raise red_err[0]


# ----------------------------------------------------------------------------------------------------
# 1. 0-Bit Parity Gate (N=2 + simulated N=4 vs sequential hout.merge() & 1-GPU unsharded baseline)
# ----------------------------------------------------------------------------------------------------
def test_shared_reduce_bit_exact_parity_n2_n4_and_parallel_merge(tmp_path: Path):
    """N=2 & simulated N=4 shared-reduce outputs torch.equal to sequential hout.merge(), matches 1-GPU baseline, and parallel merge matches 0-bit."""
    L, N, S = 4, 8, 16
    mdir = _make_tiny_dense_model(tmp_path, n_layers=L, seed=61)
    g = torch.Generator().manual_seed(101)
    ids = torch.randint(4, 120, (N, S), generator=g, dtype=torch.int64)
    _tdir, text_meta = _make_packed_text_dir(tmp_path, mdir, ids, "parity")
    devs = _available_devices()
    base_dev = devs[0]

    # 1-GPU unsharded baseline
    out_1g = tmp_path / "hout_1gpu"
    fq_hout.build(
        load_arch(mdir, device=base_dev), ids, out_1g, seed=13, text=text_meta,
        work_dir=tmp_path / "work_1gpu", experts="off", sums="ieee", log=lambda *_: None,
    )

    for n_ranks in (2, 4):
        spans = compute_row_ranges(N, n_ranks)
        # Sequential shards -> hout.merge(procs=1)
        shard_dirs = []
        for r, (r0, r1) in enumerate(spans):
            sdir = tmp_path / f"seq_n{n_ranks}_r{r}"
            sub_ids = ids[r0:r1].contiguous()
            sub_text = dict(text_meta, rows=r1 - r0, base_ids_sha256=ids_sha256(sub_ids))
            fq_hout.build(
                load_arch(mdir, device=devs[r % len(devs)]), sub_ids, sdir, seed=13, text=sub_text,
                work_dir=tmp_path / f"seq_work_n{n_ranks}_r{r}", row0=r0,
                experts="off", sums="ieee", log=lambda *_: None,
            )
            shard_dirs.append(sdir)
        out_seq_merge = tmp_path / f"merged_seq_n{n_ranks}"
        fq_hout.merge(shard_dirs, out_seq_merge, ids, text_meta, seed=13, log=lambda *_: None, procs=1, prune_shards=False)

        # Parallel multi-core hout.merge(procs=4, prune_shards=True) -> 0-bit identical + prunes all shards safely!
        par_shards = [tmp_path / f"par_n{n_ranks}_r{r}" for r in range(n_ranks)]
        for src, dst in zip(shard_dirs, par_shards):
            shutil.copytree(src, dst)
        out_par_merge = tmp_path / f"merged_par_n{n_ranks}"
        fq_hout.merge(par_shards, out_par_merge, ids, text_meta, seed=13, log=lambda *_: None, procs=4, prune_shards=True)
        _assert_hout_bit_exact(out_seq_merge, out_par_merge, L)
        for sd in par_shards:
            assert list(sd.glob("layer*.pt")) == []

        # Shared-accumulator reduce (K=1) -> 0-bit torch.equal to sequential hout.merge()!
        out_sr = tmp_path / f"shared_reduce_n{n_ranks}"
        work_sr = tmp_path / f"shared_work_n{n_ranks}"
        _run_inproc_shared_reduce(
            mdir=mdir, ids=ids, text_meta=text_meta, out_dir=out_sr, work_dir=work_sr,
            stage_dir=work_sr / "stage", n_ranks=n_ranks, n_chunks=1, devices=devs, seed=13,
        )
        _assert_hout_bit_exact(out_seq_merge, out_sr, L)
        _assert_hout_close(out_1g, out_sr, L)
        # Verify work dir cleaned up
        assert not (work_sr / "carry").exists()
        assert not (work_sr / "stage").exists()

    # FP64 reduction mode across K=2 chunks matches 1-GPU baseline tightly
    out_fp64 = tmp_path / "shared_reduce_fp64"
    work_fp64 = tmp_path / "shared_work_fp64"
    _run_inproc_shared_reduce(
        mdir=mdir, ids=ids, text_meta=text_meta, out_dir=out_fp64, work_dir=work_fp64,
        stage_dir=work_fp64 / "stage", n_ranks=2, n_chunks=2, devices=devs, seed=13, reduce_dtype="fp64",
    )
    _assert_hout_close(out_1g, out_fp64, L, rtol=1e-5, atol=1e-6)


# ----------------------------------------------------------------------------------------------------
# 2. Peak Disk Spy Gate (out + carry + stage <= L + 1 + 2*N — O(1) in N!)
# ----------------------------------------------------------------------------------------------------
def test_shared_reduce_peak_disk_spy_o1_in_n_gpus_and_memory_budget(tmp_path: Path, monkeypatch):
    """Peak simultaneous .pt files across out + carry + stage MUST stay <= L + 1 + 2*N (vs N*L + 1 before)."""
    L, N, S = 6, 12, 16
    mdir = _make_tiny_dense_model(tmp_path, n_layers=L, seed=71)
    g = torch.Generator().manual_seed(202)
    ids = torch.randint(4, 120, (N, S), generator=g, dtype=torch.int64)
    _tdir, text_meta = _make_packed_text_dir(tmp_path, mdir, ids, "peak_spy")
    devs = _available_devices()

    for n_ranks in (2, 4):
        out_dir = tmp_path / f"spy_out_n{n_ranks}"
        work_dir = tmp_path / f"spy_work_n{n_ranks}"
        stage_dir = work_dir / "stage"
        carry_dir = work_dir / "carry"
        peak_pt = [0]
        peak_carry_out = [0]
        peak_stage = [0]
        lock = threading.Lock()
        orig_save = fq_reduce.atomic_hash_torch_save

        def _measure() -> None:
            n_out = len(list(out_dir.glob("*.pt"))) if out_dir.is_dir() else 0
            n_carry = len(list(carry_dir.glob("*.pt"))) if carry_dir.is_dir() else 0
            n_stage = len(list(stage_dir.glob("*.pt"))) if stage_dir.is_dir() else 0
            with lock:
                peak_carry_out[0] = max(peak_carry_out[0], n_out + n_carry)
                peak_stage[0] = max(peak_stage[0], n_stage)
                peak_pt[0] = max(peak_pt[0], n_out + n_carry + n_stage)

        def _spy_save(obj, dst_path, *a, **kw):
            res = orig_save(obj, dst_path, *a, **kw)
            _measure()
            return res

        monkeypatch.setattr(fq_reduce, "atomic_hash_torch_save", _spy_save)
        try:
            _run_inproc_shared_reduce(
                mdir=mdir, ids=ids, text_meta=text_meta, out_dir=out_dir, work_dir=work_dir,
                stage_dir=stage_dir, n_ranks=n_ranks, n_chunks=3, devices=devs, seed=19, max_inflight=2,
                on_commit=lambda *_a: _measure(),
            )
        finally:
            monkeypatch.setattr(fq_reduce, "atomic_hash_torch_save", orig_save)

        bound = L + 1 + 2 * n_ranks
        assert peak_carry_out[0] <= L + 1, f"N={n_ranks}: out+carry peaked at {peak_carry_out[0]} > L+1 ({L + 1})"
        assert peak_stage[0] <= 2 * n_ranks, f"N={n_ranks}: stage peaked at {peak_stage[0]} > 2*N ({2 * n_ranks})"
        assert peak_pt[0] <= bound, f"N={n_ranks}: total .pt peaked at {peak_pt[0]} > L+1+2*N ({bound})"
        if n_ranks == 4:
            # Strictly smaller than legacy N * L + 1 = 25!
            assert peak_pt[0] < n_ranks * L + 1
        assert len(list(out_dir.glob("layer*.pt"))) == L
        assert not carry_dir.exists()
        assert not stage_dir.exists()

    # memory.py reflects O(1) shared reduce for N=2,4,8 GPUs on wide 27B Dense vs N*x when disabled or looped
    est_1g = mem.estimate_conversion_resources(
        n_layers=64, hidden_size=5120, max_layer_params=400_000_000, max_linear_dim=17408,
        is_moe=False, quality="standard", calib_rows=128, seq_len=2048,
        total_params=27_000_000_000, hout_dense_matrix_bytes=98_000_000_000, orig_model_bytes=54_000_000_000,
        n_gpus=1,
    )
    est_4g_sr = mem.estimate_conversion_resources(
        n_layers=64, hidden_size=5120, max_layer_params=400_000_000, max_linear_dim=17408,
        is_moe=False, quality="standard", calib_rows=128, seq_len=2048,
        total_params=27_000_000_000, hout_dense_matrix_bytes=98_000_000_000, orig_model_bytes=54_000_000_000,
        n_gpus=4, shared_hout_reduce=True,
    )
    est_4g_legacy = mem.estimate_conversion_resources(
        n_layers=64, hidden_size=5120, max_layer_params=400_000_000, max_linear_dim=17408,
        is_moe=False, quality="standard", calib_rows=128, seq_len=2048,
        total_params=27_000_000_000, hout_dense_matrix_bytes=98_000_000_000, orig_model_bytes=54_000_000_000,
        n_gpus=4, shared_hout_reduce=False,
    )
    assert est_4g_sr["shared_hout_reduce"] is True
    assert est_4g_legacy["shared_hout_reduce"] is False
    assert est_4g_sr["estimated_hout_disk_gb"] < est_1g["estimated_hout_disk_gb"] + 20.0
    assert est_4g_legacy["estimated_hout_disk_gb"] - est_4g_sr["estimated_hout_disk_gb"] > 250.0


# ----------------------------------------------------------------------------------------------------
# 3. Mid-Chunk Crash-Resume Fault Gate (kill worker 1 + reducer at chunk=1, L//2 + wipe /dev/shm!)
# ----------------------------------------------------------------------------------------------------
def test_shared_reduce_mid_chunk_crash_resume_with_shm_wipe_and_planted_corruption(tmp_path: Path):
    """Kill worker 1 + reducer at chunk=1, layer=L//2 AND wipe /dev/shm staging -> resume finishes 0-bit exact with 0 leaks."""
    L, N, S = 4, 12, 16
    K = 3
    mdir = _make_tiny_dense_model(tmp_path, n_layers=L, seed=83)
    g = torch.Generator().manual_seed(303)
    ids = torch.randint(4, 120, (N, S), generator=g, dtype=torch.int64)
    _tdir, text_meta = _make_packed_text_dir(tmp_path, mdir, ids, "crash_resume")
    devs = _available_devices()

    # Clean reference (N=2, K=3)
    out_ref = tmp_path / "ref_k3"
    work_ref = tmp_path / "ref_work_k3"
    _run_inproc_shared_reduce(
        mdir=mdir, ids=ids, text_meta=text_meta, out_dir=out_ref, work_dir=work_ref,
        stage_dir=work_ref / "stage", n_ranks=2, n_chunks=K, devices=devs, seed=29,
    )

    # Crash run using fake_shm for BOTH stage_dir AND worker ephemeral chunk_dirs!
    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    out_crash = tmp_path / "crash_out"
    work_crash = tmp_path / "crash_work"
    stage_shm_1, is_shm_1 = fq_reduce.select_shared_reduce_stage_dir(
        work_crash, 1 << 20, 2, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 32 << 30, avail_ram_fn=lambda: 64 << 30,
    )
    assert is_shm_1 and stage_shm_1.parent == fake_shm

    class _InjectedCrash(RuntimeError):
        pass

    crashed = [False]

    def _kill_at_chunk1_half(chunk: int, item: str, _dst: Path, _sha: str) -> None:
        if not crashed[0] and chunk == 1 and item == f"L{L // 2:03d}":
            crashed[0] = True
            raise _InjectedCrash(f"injected crash at chunk={chunk}, item={item}")

    cdir_r0 = fake_shm / "fitq-hout-r0"
    cdir_r1 = fake_shm / "fitq-hout-r1"
    with pytest.raises(_InjectedCrash):
        _run_inproc_shared_reduce(
            mdir=mdir, ids=ids, text_meta=text_meta, out_dir=out_crash, work_dir=work_crash,
            stage_dir=stage_shm_1, n_ranks=2, n_chunks=K, devices=devs, seed=29,
            is_shm_stage=True, on_commit=_kill_at_chunk1_half, chunk_dirs=[cdir_r0, cdir_r1],
        )
    assert crashed[0] is True

    # Verify exact mid-crash carry state: c1_L003, c1_L002 committed & c0_L003, c0_L002 unlinked; c0_L001, c0_L000 intact!
    carry_files = sorted(p.name for p in (work_crash / "carry").glob("*.pt"))
    assert carry_files == ["c0_L000.pt", "c0_L001.pt", "c1_L002.pt", "c1_L003.pt"]
    # Simulate total /dev/shm wipe (e.g. reboot / tmpfs loss) AND inject a stale c0_L002.pt to test Crash Case 2 cleanup!
    shutil.rmtree(fake_shm, ignore_errors=True)
    fake_shm.mkdir()
    (work_crash / "carry" / "c0_L002.pt").write_bytes(b"stale-superseded-carry")

    # Resume with fresh /dev/shm staging dir -> completes with 0 missing carries, 0 leaked shm dirs, 0-bit exact!
    stage_shm_2, is_shm_2 = fq_reduce.select_shared_reduce_stage_dir(
        work_crash, 1 << 20, 2, shm_root=fake_shm,
        free_bytes_fn=lambda _p: 32 << 30, avail_ram_fn=lambda: 64 << 30,
    )
    assert is_shm_2 and stage_shm_2.parent == fake_shm
    _run_inproc_shared_reduce(
        mdir=mdir, ids=ids, text_meta=text_meta, out_dir=out_crash, work_dir=work_crash,
        stage_dir=stage_shm_2, n_ranks=2, n_chunks=K, devices=devs, seed=29,
        is_shm_stage=True,
    )
    assert list(fake_shm.iterdir()) == [], f"leaked /dev/shm entries: {list(fake_shm.iterdir())}"
    assert not (work_crash / "carry").exists()
    _assert_hout_bit_exact(out_ref, out_crash, L)

    # Planted-fault control (RED): corrupted staging payload SHA MUST fail loudly!
    bad_work = tmp_path / "bad_work"
    bad_out = tmp_path / "bad_out"
    bad_stage = bad_work / "stage"
    red_bad = fq_reduce.SharedHoutReducer(
        out_dir=bad_out, work_dir=bad_work, stage_dir=bad_stage, n_ranks=2, n_chunks=1,
        ids=ids, text=text_meta, seed=29, n_layers=L, has_mtp=False, log=lambda *_: None, record_pid=False,
    )
    red_bad.reconcile_on_startup()
    for r in range(2):
        pt_p = bad_stage / f"c0_L003_r{r}.pt"
        pt_p.write_bytes(b"corrupt-payload-bytes")
        (bad_stage / f"c0_L003_r{r}.ready").write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(fq_hout.HoutError, match="sha256"):
        red_bad.reduce_item(0, "L003", "layer003.pt")


# ----------------------------------------------------------------------------------------------------
# 4. Real Multi-GPU Subprocess Orchestration Gate (quantize -> run_parallel_shard_merge -> shared reduce)
# ----------------------------------------------------------------------------------------------------
def test_shared_reduce_real_subprocess_orchestration_e2e(tmp_path: Path):
    """End-to-end subprocess orchestration on real GPUs (cuda:0, cuda:1 when >=2 GPUs available) matches sequential merge 0-bit."""
    L, N, S = 3, 6, 16
    mdir = _make_tiny_dense_model(tmp_path, n_layers=L, seed=97)
    g = torch.Generator().manual_seed(404)
    ids = torch.randint(4, 120, (N, S), generator=g, dtype=torch.int64)
    tdir, text_meta = _make_packed_text_dir(tmp_path, mdir, ids, "subproc_e2e")
    devs = _available_devices()
    has_2_cuda = len(devs) >= 2 and all(d.startswith("cuda:") for d in devs)
    gpus = ["0", "1"] if has_2_cuda else []

    # Sequential 2-shard reference
    spans = compute_row_ranges(N, 2)
    ref_shards = []
    for r, (r0, r1) in enumerate(spans):
        sdir = tmp_path / f"e2e_ref_r{r}"
        sub_ids = ids[r0:r1].contiguous()
        sub_text = dict(text_meta, rows=r1 - r0, base_ids_sha256=ids_sha256(sub_ids))
        dev_r = f"cuda:{gpus[r]}" if has_2_cuda else "cpu"
        fq_hout.build(
            load_arch(mdir, device=dev_r), sub_ids, sdir, seed=0, text=sub_text,
            work_dir=tmp_path / f"e2e_ref_work_{r}", row0=r0, experts="off", sums="split",
            log=lambda *_: None,
        )
        ref_shards.append(sdir)
    out_ref = tmp_path / "e2e_ref_merged"
    fq_hout.merge(ref_shards, out_ref, ids, text_meta, seed=0, log=lambda *_: None, procs=2, prune_shards=False)

    # Full orchestrator path via _build_hout_waves_plan -> run_parallel_shard_merge (MergeMode.SHARED_REDUCE)
    work_dir = tmp_path / "e2e_work"
    hout_dir = tmp_path / "e2e_hout"
    fake_shm = tmp_path / "e2e_shm"
    fake_shm.mkdir()
    mg = fq_quantize._build_hout_waves_plan(
        work_dir=work_dir, hout_dir=hout_dir, model_dir=mdir, effective_text_dir=tdir,
        gpus=(gpus if has_2_cuda else ["0", "1"]),
        stage_device=("cuda:0" if has_2_cuda else "cpu"),
        threads=2, hout_row_chunk="off", hout_rows=N, n_est_rows=N,
        n_apps=L, seq_len=S, hidden_size=32, hc_mult=1, is_looped=False,
        model_settings=None, keep_work=False, per_layer_hout_bytes=1 << 20,
    )
    assert mg is not None and mg.get("shared_reduce", {}).get("enabled") is True
    if not has_2_cuda:
        # CPU fallback when running on a <2 GPU host
        for sh in mg["shards"]:
            sh["gpu"] = None
            av = sh["argv"]
            av[av.index("--device") + 1] = "cpu"
    stage = {"name": "hout", "module": "fitq.convert.hout", "multi_gpu": mg}
    rc = run_parallel_shard_merge(
        stage, extra_env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, keep_work=False, shm_root=fake_shm,
    )
    assert rc == 0
    assert (hout_dir / "manifest.json").is_file()
    assert list(fake_shm.iterdir()) == [], f"leaked shm dirs: {list(fake_shm.iterdir())}"
    assert not (work_dir / "hout_reduce" / "carry").exists()
    _assert_hout_bit_exact(out_ref, hout_dir, L)


# ----------------------------------------------------------------------------------------------------
# 5. Parallel fitq verify SHA-256 Gate (single-file & multi-shard parity + planted 1-byte corruption RED)
# ----------------------------------------------------------------------------------------------------
def _write_test_fitq(out_path: Path, *, sharded: bool) -> Path:
    recs = []
    for l in range(6):
        sv = SignVector(key=f"L{l}.in.self_attn.o_proj", neg=torch.zeros(64, dtype=torch.bool), block=32)
        p8 = Plain8Tensor(
            name=f"model.language_model.layers.{l}.self_attn.o_proj.weight",
            layer=l,
            shape=(32, 64),
            u8=torch.full((32, 64), 128 + (l % 17), dtype=torch.uint8),
            s_row=torch.full((32,), 0.05, dtype=torch.float32 if sharded else torch.float16),
            sign_in=sv.key,
            rot_in=32,
            out_neg=None,
            rot_out=1,
            role="attn",
        )
        recs.extend([sv, p8])
    recs.append(ExactTensor(name="model.language_model.norm.weight", tensor=torch.ones(64, dtype=torch.bfloat16), role="norms"))
    if sharded:
        meta = {
            "snapshot": "2.0-dev",
            "partial": None,
            "names": hx.NAMES_01.as_dict(),
            "a8_block_size": 128,
            "model": {"model_type": "qwen3", "config_sha256": "a" * 64},
        }
        dw = hx.DirectWriter(out_path.parent if out_path.suffix == ".fitq" else out_path, hx.NAMES_01, shard_bytes=4096)
    else:
        meta = {"snapshot": "1.0", "partial": None, "names": hx.NAMES_01.as_dict()}
        dw = hx.DirectWriter(out_path, hx.NAMES_01)
    for r in recs:
        dw.plan(r)
    dw.begin(meta)
    for r in recs:
        dw.put(r)
    res = dw.finish()
    return Path(res["path"])


def test_parallel_fitq_verify_exact_receipt_parity_and_planted_corruption_red(tmp_path: Path):
    """Parallel fitq verify (workers=4) matches workers=1 JSON receipt 100% and catches 1-byte corruption RED."""
    for label, sharded in (("single", False), ("sharded", True)):
        sub = tmp_path / label
        sub.mkdir()
        fp = _write_test_fitq(sub / "model.fitq", sharded=sharded)
        rec_1 = fq_verify.verify_target(fp, require_folder_files=False, workers=1)
        rec_4 = fq_verify.verify_target(fp, require_folder_files=False, workers=4)
        assert rec_1["ok"] is True
        assert json.dumps(rec_1, sort_keys=True) == json.dumps(rec_4, sort_keys=True)
        if sharded:
            assert rec_4["shards"] >= 2

        # Plant 1-byte payload corruption -> BOTH workers=1 and workers=4 MUST fail RED with identical error output!
        if sharded:
            corrupt_target = sorted(sub.glob("*.safetensors"))[-1]
            with open(corrupt_target, "rb") as sf:
                doff, _, _ = hx.read_safetensors_header(sf, corrupt_target.stat().st_size, corrupt_target.name)
            raw = bytearray(corrupt_target.read_bytes())
            raw[doff] ^= 0x01
            corrupt_target.write_bytes(bytes(raw))
        else:
            raw = bytearray(fp.read_bytes())
            raw[-17] ^= 0x01
            fp.write_bytes(bytes(raw))

        with pytest.raises(fq_verify.VerifyError) as exc1:
            fq_verify.verify_target(fp, require_folder_files=False, workers=1)
        with pytest.raises(fq_verify.VerifyError) as exc4:
            fq_verify.verify_target(fp, require_folder_files=False, workers=4)
        assert "payload SHA-256 mismatch" in str(exc4.value)
        assert str(exc1.value) == str(exc4.value)


def test_raw_v1_staging_exact_parity_and_planted_truncation_red(tmp_path: Path):
    """Zero-copy raw_v1 staging preserves exact bits across fp32/fp64/bf16/experts and catches truncation RED."""
    stage = tmp_path / "stage"
    stage.mkdir()
    payload = {
        "dense": {
            "mlp.gate_proj": torch.randn(37, dtype=torch.float32),
            "mlp.up_proj": torch.randn(19, dtype=torch.float64),
            "self_attn.q_proj": torch.randn(16, 16, dtype=torch.bfloat16),
        },
        "dense_triu": {"mlp.gate_proj": 8},
        "experts": {
            "Rg": torch.randn(4, 8, dtype=torch.float32),
            "Ru": torch.randn(4, 8, dtype=torch.float32),
            "Rd": torch.randn(4, 8, dtype=torch.float32),
            "Ad": torch.randn(4, 8, dtype=torch.float32),
            "gsum": torch.randn(4, dtype=torch.float32),
            "n": torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            "ntok": 42,
        },
    }
    pt_p = stage / "c0_L000_r0.pt"
    doc = fq_reduce._write_raw_stage_payload(payload, pt_p)
    assert doc is not None and doc["format"] == fq_reduce.RAW_STAGE_FORMAT
    rec, buf = fq_reduce._open_raw_stage_mmap(pt_p, doc)
    try:
        for k, v in payload["dense"].items():
            assert torch.equal(rec["dense"][k], v)
        for k, v in payload["experts"].items():
            if torch.is_tensor(v):
                assert torch.equal(rec["experts"][k], v)
            else:
                assert rec["experts"][k] == v
        assert rec["dense_triu"] == {"mlp.gate_proj": 8}
    finally:
        del rec, buf

    # Planted-fault control (RED): 1-byte truncation MUST fail loudly with HoutError!
    raw = pt_p.read_bytes()
    pt_p.write_bytes(raw[:-1])
    with pytest.raises(fq_hout.HoutError, match="size mismatch"):
        fq_reduce._open_raw_stage_mmap(pt_p, doc)
