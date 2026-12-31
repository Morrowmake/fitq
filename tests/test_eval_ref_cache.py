# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for bounded, SHA-verified BF16 teacher reference caching in ``fitq eval``."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch

from fitq import eval as fq_eval
from fitq import eval_ref_cache as fq_rc
from fitq import eval_shards as fq_shards
from fitq.eval_compare import compare_eval_reports
from fitq.eval_text import EvalError
from tests.test_eval import _ByteChatTok, _write_fitq_from_sd
from tests.test_eval_multisuite import (
    _assert_zero_bit_parity,
    _make_three_diverse_suites,
    _make_tiny_qwen3_pair,
)


def _install_teacher_student_spy(monkeypatch):
    """Track per-layer teacher vs student ``run_layer`` calls using ``_apply_hx_layer`` as the boundary."""
    from fitq.convert.families.decoder import DecoderArch

    real_run = DecoderArch.run_layer
    real_apply = fq_eval._apply_hx_layer
    stats = {
        "teacher_layer_steps": [],
        "student_layer_steps": [],
        "teacher_calls": 0,
        "student_calls": 0,
    }

    def _spy_apply(arch, layer, layer_idx, *args, **kwargs):
        setattr(layer, "_fitq_spy_applied", True)
        return real_apply(arch, layer, layer_idx, *args, **kwargs)

    def _spy_run(self, layer, layer_idx, x, ids, *args, **kwargs):
        if getattr(layer, "_fitq_spy_applied", False):
            stats["student_calls"] += 1
            if not stats["student_layer_steps"] or stats["student_layer_steps"][-1] != int(layer_idx):
                stats["student_layer_steps"].append(int(layer_idx))
        else:
            stats["teacher_calls"] += 1
            if not stats["teacher_layer_steps"] or stats["teacher_layer_steps"][-1] != int(layer_idx):
                stats["teacher_layer_steps"].append(int(layer_idx))
        return real_run(self, layer, layer_idx, x, ids, *args, **kwargs)

    monkeypatch.setattr(fq_eval, "_apply_hx_layer", _spy_apply)
    monkeypatch.setattr(DecoderArch, "run_layer", _spy_run)

    def _reset():
        stats["teacher_layer_steps"].clear()
        stats["student_layer_steps"].clear()
        stats["teacher_calls"] = 0
        stats["student_calls"] = 0

    return stats, _reset


def test_ref_cache_single_suite_zero_bit_exact_and_skips_teacher_trunk(tmp_path: Path, monkeypatch):
    """Cold eval populates cache; warm eval executes 0 teacher trunk layers and matches 0-bit exact."""
    orig_dir, quant_dir = _make_tiny_qwen3_pair(tmp_path, seed=101)
    suites = _make_three_diverse_suites(tmp_path)
    tok = _ByteChatTok()
    cache_dir = tmp_path / "ref_cache_single"
    stats, reset_spy = _install_teacher_student_spy(monkeypatch)

    # 1. Cold run: populates cache, executes both teacher & student across all 3 layers
    rep_cold = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(suites["personal"])],
        rows=8, seq_len=80, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        ref_cache=cache_dir,
    )
    assert stats["teacher_layer_steps"] == [0, 1, 2]
    assert stats["student_layer_steps"] == [0, 1, 2]
    assert stats["teacher_calls"] == stats["student_calls"] and stats["teacher_calls"] > 0
    cold_student_calls = stats["student_calls"]
    pt_files = list(cache_dir.glob("*.pt"))
    meta_files = list(cache_dir.glob("*.meta.json"))
    assert len(pt_files) == 1 and len(meta_files) == 1

    # 2. Warm run: hits cache, executes 0 teacher trunk layers, 0.0 exact diff on every metric
    reset_spy()
    rep_warm = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(suites["personal"])],
        rows=8, seq_len=80, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        ref_cache=cache_dir,
    )
    assert stats["teacher_calls"] == 0, f"Expected 0 teacher trunk calls on cache hit, got {stats['teacher_calls']}"
    assert stats["teacher_layer_steps"] == []
    assert stats["student_layer_steps"] == [0, 1, 2]
    assert stats["student_calls"] == cold_student_calls
    _assert_zero_bit_parity(rep_cold, rep_warm)

    # Explicit metric checks requested (kl_mean, kl_macro, rev_kl, top1_match, hc_flips, orig_ppl, ppl, per_row)
    for k in (
        "kl_mean", "kl_macro_mean", "rev_kl_mean", "rev_kl_macro_mean",
        "top1_match", "top5_match", "hc_flips", "hc_flip_rate",
        "ppl_orig", "ppl_quant", "delta_ppl",
    ):
        assert rep_warm["metrics"][k] == rep_cold["metrics"][k], f"Mismatch on metrics[{k!r}]"
    assert rep_warm["per_row"] == rep_cold["per_row"]

    # 3. Cross-route reuse: evaluating --activation a16 hits the EXACT same teacher cache entry!
    reset_spy()
    rep_a16_warm = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(suites["personal"])],
        rows=8, seq_len=80, batch_size=1, activation="a16",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        ref_cache=cache_dir,
    )
    assert stats["teacher_calls"] == 0, "Teacher cache must be reused across activation routes (a8 -> a16)"
    rep_a16_off = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(suites["personal"])],
        rows=8, seq_len=80, batch_size=1, activation="a16",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        ref_cache="off",
    )
    _assert_zero_bit_parity(rep_a16_off, rep_a16_warm)


def test_ref_cache_multisuite_and_sharded_2gpu_zero_bit_exact(tmp_path: Path, monkeypatch):
    """Multi-suite single-pass and 2-shard multi-GPU evals hit cache with 0 teacher calls and 0-bit parity."""
    orig_dir, quant_dir = _make_tiny_qwen3_pair(tmp_path, seed=202)
    suites = _make_three_diverse_suites(tmp_path)
    tok = _ByteChatTok()
    cache_dir = tmp_path / "ref_cache_ms"
    stats, reset_spy = _install_teacher_student_spy(monkeypatch)

    # 1. Cold multi-suite populates 3 entries (1 per suite)
    ms_cold = fq_eval.evaluate_suites(
        orig_dir, quant_dir,
        [f"{k}={v}" for k, v in suites.items()],
        rows=8, seq_len=80, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        ref_cache=cache_dir,
    )
    assert stats["teacher_layer_steps"] == [0, 1, 2]
    assert stats["teacher_calls"] == stats["student_calls"] and stats["teacher_calls"] > 0
    assert len(list(cache_dir.glob("*.meta.json"))) == 3

    # 2. Warm multi-suite hits all 3 entries -> 0 teacher trunk calls, 0-bit identical
    reset_spy()
    ms_warm = fq_eval.evaluate_suites(
        orig_dir, quant_dir,
        [f"{k}={v}" for k, v in suites.items()],
        rows=8, seq_len=80, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        ref_cache=cache_dir,
    )
    assert stats["teacher_calls"] == 0, f"Expected 0 teacher calls on warm multi-suite, got {stats['teacher_calls']}"
    for name in suites:
        _assert_zero_bit_parity(ms_cold["suites"][name], ms_warm["suites"][name])

    # 3. Single-suite run on 'wiki' immediately reuses the cache populated by multi-suite!
    reset_spy()
    wiki_single = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(suites["wiki"])],
        rows=8, seq_len=80, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        ref_cache=cache_dir,
    )
    assert stats["teacher_calls"] == 0, "Single-suite eval should reuse multi-suite cache entry"
    _assert_zero_bit_parity(ms_cold["suites"]["wiki"], wiki_single)

    # 4. Multi-GPU 2-shard cold -> warm parity (race-free per-shard keys, 0-bit exact)
    shard_cache = tmp_path / "ref_cache_sharded"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        fq_shards,
        "_default_worker_device_and_env",
        lambda gid: ("cpu", {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}),
    )
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        sh_cold = fq_eval.evaluate_checkpoint(
            orig_dir, quant_dir, [str(suites["canary"])],
            rows=4, seq_len=36, batch_size=1, activation="a8",
            device="auto", gpus="0,1", dtype="bf16", tokenizer=tok, quiet=True,
            ref_cache=shard_cache,
        )
        # 2 disjoint shards -> 2 distinct cache entries
        assert len(list(shard_cache.glob("*.meta.json"))) == 2
        assert len(list(shard_cache.glob("*.pt"))) == 2

        sh_warm = fq_eval.evaluate_checkpoint(
            orig_dir, quant_dir, [str(suites["canary"])],
            rows=4, seq_len=36, batch_size=1, activation="a8",
            device="auto", gpus="0,1", dtype="bf16", tokenizer=tok, quiet=True,
            ref_cache=shard_cache,
        )

        # 5. Multi-GPU 2-shard multi-suite cold -> warm parity
        ms_shard_cache = tmp_path / "ref_cache_ms_sharded"
        ms_sh_cold = fq_eval.evaluate_suites(
            orig_dir, quant_dir,
            {"wiki": str(suites["wiki"]), "canary": str(suites["canary"])},
            rows=4, seq_len=36, batch_size=1, activation="a8",
            device="auto", gpus="0,1", dtype="bf16", tokenizer=tok, quiet=True,
            ref_cache=ms_shard_cache,
        )
        # 2 suites x 2 shards = 4 distinct shard cache entries
        assert len(list(ms_shard_cache.glob("*.meta.json"))) == 4
        ms_sh_warm = fq_eval.evaluate_suites(
            orig_dir, quant_dir,
            {"wiki": str(suites["wiki"]), "canary": str(suites["canary"])},
            rows=4, seq_len=36, batch_size=1, activation="a8",
            device="auto", gpus="0,1", dtype="bf16", tokenizer=tok, quiet=True,
            ref_cache=ms_shard_cache,
        )
    finally:
        torch.set_num_threads(prev_threads)

    _assert_zero_bit_parity(sh_cold, sh_warm, expect_gpus=["0", "1"])
    assert len(list(shard_cache.glob("*.meta.json"))) == 2
    for sname in ("wiki", "canary"):
        _assert_zero_bit_parity(ms_sh_cold["suites"][sname], ms_sh_warm["suites"][sname], expect_gpus=["0", "1"])
    assert len(list(ms_shard_cache.glob("*.meta.json"))) == 4


def test_ref_cache_planted_faults_invalidate_and_detect_corruption(tmp_path: Path, monkeypatch, capsys):
    """RED controls: 1-token mutation, 1-weight mutation, config mutation, and 1-byte .pt corruption."""
    from safetensors.torch import load_file, save_file

    orig_dir, quant_dir = _make_tiny_qwen3_pair(tmp_path, seed=303)
    cache_dir = tmp_path / "ref_cache_faults"
    stats, reset_spy = _install_teacher_student_spy(monkeypatch)

    # Create deterministic .pt token tensor
    pt_eval = tmp_path / "tokens_eval.pt"
    ids = torch.randint(10, 200, (4, 32), generator=torch.Generator().manual_seed(11), dtype=torch.int64)
    torch.save(ids, pt_eval)

    # Cold populate
    rep_base = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=32, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    assert stats["teacher_calls"] > 0
    assert len(list(cache_dir.glob("*.pt"))) == 1

    # RED Control 1: Mutate 1 single token ID -> MUST cache MISS and recompute!
    pt_mut = tmp_path / "tokens_eval_mut.pt"
    ids_mut = ids.clone()
    ids_mut[0, 5] = (ids_mut[0, 5] + 17) % 200
    torch.save(ids_mut, pt_mut)

    reset_spy()
    rep_tok_mut = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_mut)],
        rows=4, seq_len=32, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    assert stats["teacher_calls"] > 0, "1-token mutation MUST trigger cache MISS"
    assert rep_tok_mut["metrics"]["kl_mean"] != rep_base["metrics"]["kl_mean"]

    # RED Control 2: Corrupt 1 single byte of the cached .pt payload -> caught by SHA-256, recomputes exact!
    orig_pt_path = sorted(cache_dir.glob("*.pt"))[0]
    # Find the exact entry corresponding to pt_eval by checking meta files
    base_pt_path = None
    for mp in cache_dir.glob("*.meta.json"):
        m = json.loads(mp.read_text(encoding="utf-8"))
        # Pick the first entry written (created earliest) or match by running again after corrupting both
        if base_pt_path is None:
            base_pt_path = cache_dir / m["payload_file"]
    assert base_pt_path is not None
    # Corrupt 1 byte in the middle of EVERY cached .pt payload (guaranteed to hit pt_eval's entry)
    for pf in cache_dir.glob("*.pt"):
        raw = bytearray(pf.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        pf.write_bytes(bytes(raw))

    capsys.readouterr()
    reset_spy()
    rep_after_corrupt = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=32, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    err_out = capsys.readouterr().err
    assert stats["teacher_calls"] > 0, "1-byte .pt corruption MUST be caught and recomputed"
    assert "ignoring invalid/corrupt entry" in err_out
    _assert_zero_bit_parity(rep_base, rep_after_corrupt)

    # Verify corrupt entry was self-healed (next run hits cleanly!)
    reset_spy()
    rep_healed_hit = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=32, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    assert stats["teacher_calls"] == 0
    _assert_zero_bit_parity(rep_base, rep_healed_hit)

    # RED Control 3: Mutate 1 weight in orig_dir/model.safetensors (preserving file size & mtime!) -> MUST MISS!
    st_path = orig_dir / "model.safetensors"
    old_st = st_path.stat()
    sd = load_file(str(st_path))
    sd["model.layers.0.mlp.down_proj.weight"] = sd["model.layers.0.mlp.down_proj.weight"] + 0.25
    save_file(sd, str(st_path))
    os.utime(st_path, ns=(old_st.st_atime_ns, old_st.st_mtime_ns))

    reset_spy()
    rep_weight_mut = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=32, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    assert stats["teacher_calls"] > 0, "Weight mutation (even with same size+mtime) MUST trigger cache MISS"
    assert rep_weight_mut["metrics"]["ppl_orig"] != rep_base["metrics"]["ppl_orig"]

    # RED Control 4: Mutate config.json -> MUST MISS!
    cfg_path = orig_dir / "config.json"
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_obj["rms_norm_eps"] = float(cfg_obj.get("rms_norm_eps", 1e-6)) * 100.0
    cfg_path.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

    reset_spy()
    fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=32, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    assert stats["teacher_calls"] > 0, "config.json mutation MUST trigger cache MISS"


def test_ref_cache_bounded_save_preserves_unrelated_files(tmp_path: Path, monkeypatch):
    """An auto cache in a shared directory must only evict identifiable FITQ entries."""
    monkeypatch.setenv(fq_rc.ENV_REF_CACHE_DIR, str(tmp_path))
    tensor = torch.ones(64, 32, dtype=torch.bfloat16)
    key = "a" * 64
    store = fq_rc.EvalRefCache(tmp_path, min_free_bytes=0)
    assert store.save(key, {}, tensor)
    entry_size = sum(p.stat().st_size for p in tmp_path.iterdir())
    # Simulate interruption between payload and sidecar commits.
    (tmp_path / f"{key}.meta.json").unlink()
    foreign = {"tokens.pt": b"tokens", "scratch.tmp": b"working", f"{key}.pt.1.tmp": b"other"}
    for stem, override in [
        ("model", {}), ("b" * 64, {"schema_version": "other"}),
        ("c" * 64, {"key": key}), ("d" * 64, {"payload_file": "other.pt"}),
        ("e" * 64, None),
    ]:
        meta = dict(schema_version=fq_rc.REF_CACHE_SCHEMA_VERSION, key=stem, payload_file=f"{stem}.pt")
        foreign[f"{stem}.meta.json"] = json.dumps(meta | override).encode() if override is not None else b"{"
        foreign[f"{stem}.pt"] = bytes(entry_size * 2)
    for name, data in foreign.items():
        (tmp_path / name).write_bytes(data)
    foreign[f"{key}.pt"] = (tmp_path / f"{key}.pt").read_bytes()
    stale = [tmp_path / f"{key}.{suffix}.1.2.3.tmp" for suffix in ("pt", "meta.json")]
    for p in stale:
        p.touch()
    for p in tmp_path.iterdir():
        os.utime(p, (1, 1))
    fresh = tmp_path / f"{key}.pt.1.2.4.tmp"
    fresh.touch()

    cache = fq_rc.resolve_ref_cache("auto", max_bytes=entry_size * 3 // 2, min_free_bytes=0)
    assert cache.load(key, {}, expected_scored_tokens=64) is None
    assert cache.save("f" * 64, {}, tensor)
    assert all((tmp_path / name).is_file() for name in foreign)
    assert all((tmp_path / name).read_bytes() == data for name, data in foreign.items())
    assert cache.evictions == 0
    assert fresh.is_file() and not any(p.exists() for p in stale)
    assert cache.save(key, {}, tensor)
    assert cache.evictions == 1
    assert torch.equal(cache.load(key, {}, expected_scored_tokens=64), tensor)


@pytest.mark.parametrize("case", ["noncanonical_key", "oversized_sidecar"])
def test_ref_cache_bounded_save_skips_untrackable_entries(tmp_path: Path, case: str):
    tensor = torch.ones(128, 128)
    fp = {"tag": "x" * (64 << 10)} if case == "oversized_sidecar" else {}
    keys = ["b" * 64, "c" * 64] if case == "oversized_sidecar" else ["one", "two"]
    cap = (160 if case == "oversized_sidecar" else 96) << 10
    store = fq_rc.EvalRefCache(tmp_path, max_bytes=cap, min_free_bytes=0)
    assert store.save("a" * 64, {}, tensor)
    # Each write fits alone, but two untracked writes would exceed the cap.
    results = [store.save(key, fp, tensor) for key in keys]
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) <= cap
    assert results == [False, False]
    assert store.evictions == 0 and store.skips == 2
    assert torch.equal(store.load("a" * 64, {}, expected_scored_tokens=128), tensor)
    unbounded = fq_rc.EvalRefCache(tmp_path, min_free_bytes=0)
    assert unbounded.save(keys[0], fp, tensor)
    assert torch.equal(unbounded.load(keys[0], fp, expected_scored_tokens=128), tensor)


def test_ref_cache_bounded_lru_eviction(tmp_path: Path):
    """Writing 4 entries under max_bytes = 2.5 * entry_size evicts oldest entries and preserves newest/touched."""
    cache_dir = tmp_path / "lru_cache"
    probe_dir = tmp_path / "lru_probe"

    # Measure exact serialized size of one [64, 32] bf16 entry
    t_sample = torch.randn(64, 32, dtype=torch.bfloat16)
    fp_sample = {"schema_version": fq_rc.REF_CACHE_SCHEMA_VERSION, "tag": "probe"}
    probe_store = fq_rc.EvalRefCache(probe_dir, mode="auto", max_bytes=None, min_free_bytes=0)
    assert probe_store.save("a" * 64, fp_sample, t_sample)
    entry_size = sum(p.stat().st_size for p in probe_dir.iterdir())
    assert entry_size > 0

    cap_bytes = int(entry_size * 2.5)
    store = fq_rc.EvalRefCache(cache_dir, mode="auto", max_bytes=cap_bytes, min_free_bytes=0)

    keys = [f"{i:064x}" for i in range(5)]
    fps = [{"schema_version": fq_rc.REF_CACHE_SCHEMA_VERSION, "idx": i} for i in range(5)]
    tensors = [torch.full((64, 32), float(i + 1), dtype=torch.bfloat16) for i in range(5)]

    # Write entries 0, 1, 2, 3 -> cap holds at most 2 entries, so 0 and 1 must be evicted, 2 and 3 remain!
    for i in range(4):
        assert store.save(keys[i], fps[i], tensors[i])

    remaining_metas = {p.name[: -len(".meta.json")] for p in cache_dir.glob("*.meta.json")}
    remaining_pts = {p.name[: -len(".pt")] for p in cache_dir.glob("*.pt")}
    assert remaining_metas == {keys[2], keys[3]}, f"Expected newest 2 entries kept, got {remaining_metas}"
    assert remaining_pts == {keys[2], keys[3]}
    assert store.evictions >= 2
    assert sum(p.stat().st_size for p in cache_dir.iterdir()) <= cap_bytes

    # Access entry 2 (LRU touch!) so entry 3 becomes the oldest; then write entry 4 -> entry 3 evicted, 2 & 4 kept!
    got_2 = store.load(keys[2], fps[2], expected_scored_tokens=64)
    assert got_2 is not None and torch.equal(got_2, tensors[2])
    assert store.save(keys[4], fps[4], tensors[4])

    remaining_after = {p.name[: -len(".meta.json")] for p in cache_dir.glob("*.meta.json")}
    assert remaining_after == {keys[2], keys[4]}, f"LRU touch failed: expected 2 & 4 kept, got {remaining_after}"
    got_4 = store.load(keys[4], fps[4], expected_scored_tokens=64)
    assert got_4 is not None and torch.equal(got_4, tensors[4])
    assert store.load(keys[3], fps[3], expected_scored_tokens=64) is None


def test_ref_cache_off_and_tight_disk_graceful_skip_and_cli(tmp_path: Path, monkeypatch, capsys):
    """--ref-cache off writes/reads zero files; tight disk & unwritable dir skip cleanly without failing eval."""
    orig_dir, quant_dir = _make_tiny_qwen3_pair(tmp_path, seed=404)
    pt_eval = tmp_path / "cli_eval.pt"
    torch.save(torch.randint(10, 200, (4, 28), generator=torch.Generator().manual_seed(29), dtype=torch.int64), pt_eval)

    auto_dir = tmp_path / "auto_env_cache"
    monkeypatch.setenv(fq_rc.ENV_REF_CACHE_DIR, str(auto_dir))
    stats, reset_spy = _install_teacher_student_spy(monkeypatch)

    # 1. --ref-cache off: zero files read/written, auto_dir not created, teacher runs both times
    rep_off_1 = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=28, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache="off",
    )
    assert stats["teacher_calls"] > 0
    assert not auto_dir.exists()

    reset_spy()
    rep_off_2 = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=28, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache="off",
    )
    assert stats["teacher_calls"] > 0
    assert not auto_dir.exists()
    _assert_zero_bit_parity(rep_off_1, rep_off_2)

    # 2. Tight-disk graceful skip: free disk < 2 GiB -> eval succeeds 0-bit exact, logs skip, writes 0 files
    low_disk_dir = tmp_path / "low_disk_cache"
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=10 << 30, used=9 << 30, free=256 << 20),
    )
    capsys.readouterr()
    rep_low_disk = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=28, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=low_disk_dir,
    )
    err_low = capsys.readouterr().err
    assert "low disk space" in err_low
    assert not low_disk_dir.exists() or list(low_disk_dir.iterdir()) == []
    _assert_zero_bit_parity(rep_off_1, rep_low_disk)

    # 3. Unwritable cache target (regular file at cache_dir path) -> eval succeeds 0-bit exact, logs skip
    monkeypatch.undo()
    monkeypatch.setenv(fq_rc.ENV_REF_CACHE_DIR, str(auto_dir))
    stats, reset_spy = _install_teacher_student_spy(monkeypatch)
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("occupied", encoding="utf-8")
    capsys.readouterr()
    rep_unwritable = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=28, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=blocking_file,
    )
    assert "unwritable cache dir" in capsys.readouterr().err
    _assert_zero_bit_parity(rep_off_1, rep_unwritable)

    # 4. CLI end-to-end: default "auto" honors FITQ_EVAL_REF_CACHE_DIR, --json stays clean JSON, warm run hits
    capsys.readouterr()
    reset_spy()
    rc1 = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--eval-set", str(pt_eval),
        "--rows", "4", "--seq-len", "28",
        "--device", "cpu", "--dtype", "bf16", "--json",
    ])
    assert rc1 == 0
    cli_rep_1 = json.loads(capsys.readouterr().out)
    assert stats["teacher_calls"] > 0
    assert len(list(auto_dir.glob("*.meta.json"))) == 1

    reset_spy()
    rc2 = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--eval-set", str(pt_eval),
        "--rows", "4", "--seq-len", "28",
        "--device", "cpu", "--dtype", "bf16", "--json",
    ])
    assert rc2 == 0
    cli_rep_2 = json.loads(capsys.readouterr().out)
    assert stats["teacher_calls"] == 0
    _assert_zero_bit_parity(cli_rep_1, cli_rep_2)
    cmp = compare_eval_reports(cli_rep_1, cli_rep_2, n_boot=50, seed=0)
    assert cmp["pooled"]["delta"] == 0.0 and cmp["macro"]["delta"] == 0.0

    # 5. CLI refusal on empty --ref-cache ""
    rc_bad = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--eval-set", str(pt_eval),
        "--device", "cpu", "--ref-cache", "",
    ])
    assert rc_bad == 2
    assert "--ref-cache" in capsys.readouterr().err

    # 6. resolve_ref_cache validates FITQ_EVAL_REF_CACHE_MAX_GIB env var
    monkeypatch.setenv(fq_rc.ENV_REF_CACHE_MAX_GIB, "0.25")
    cfg_auto = fq_rc.resolve_ref_cache("auto")
    assert cfg_auto is not None and cfg_auto.cache_dir == auto_dir and cfg_auto.max_bytes == (256 << 20)
    assert fq_rc.resolve_ref_cache("off") is None
    monkeypatch.setenv(fq_rc.ENV_REF_CACHE_MAX_GIB, "-1")
    with pytest.raises(EvalError, match="FITQ_EVAL_REF_CACHE_MAX_GIB"):
        fq_rc.resolve_ref_cache("auto")


def _install_ckpt_read_spy(monkeypatch):
    """Record every checkpoint tensor key read via ``Checkpoint.get``, ``get_many``, or ``mmap_tensor``."""
    from fitq.convert.ckpt import Checkpoint

    real_get = Checkpoint.get
    real_get_many = Checkpoint.get_many
    real_mmap = Checkpoint.mmap_tensor
    reads: list[tuple[str, str]] = []

    def _spy_get(self, name: str):
        reads.append(("get", name))
        return real_get(self, name)

    def _spy_get_many(self, names, pool=None):
        for n in names:
            reads.append(("get_many", n))
        return real_get_many(self, names, pool)

    def _spy_mmap(self, name: str):
        reads.append(("mmap", name))
        return real_mmap(self, name)

    monkeypatch.setattr(Checkpoint, "get", _spy_get)
    monkeypatch.setattr(Checkpoint, "get_many", _spy_get_many)
    monkeypatch.setattr(Checkpoint, "mmap_tensor", _spy_mmap)
    return reads


def _make_rotated_plain8(name: str, w: torch.Tensor, layer: int, sign_key: str, u_rht) -> Any:
    from fitq.format.records import Plain8Tensor

    wf = w.detach().to(torch.float32)
    wr = u_rht.fwd(wf)  # W U^T
    s_row = (wr.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float32)
    q = torch.round(wr / s_row.unsqueeze(-1)).clamp(-128, 127)
    u8 = (q.to(torch.int32) + 128).to(torch.uint8)
    return Plain8Tensor(
        name=name,
        layer=layer,
        shape=tuple(wf.shape),
        u8=u8,
        s_row=s_row,
        sign_in=sign_key,
        rot_in=int(u_rht.b),
        out_neg=None,
        rot_out=1,
    )


def _make_tiny_qwen35_moe_pair(tmp_path: Path, *, seed: int = 515) -> tuple[Path, Path]:
    """Build a tiny hybrid Qwen3_5Moe (linear_attention + full_attention, E=4 fused experts) + rotated FITQ."""
    import numpy as np
    from safetensors.torch import save_file
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer

    from fitq.format.container import copy_source_files, source_files_meta, write as write_fitq
    from fitq.format.hadamard import RHT
    from fitq.format.records import SignVector

    orig_dir = tmp_path / "tiny_qwen35_moe"
    orig_dir.mkdir(parents=True, exist_ok=True)
    D, I_e, E, V, n_layers = 64, 64, 4, 256, 2
    tc_d = {
        "model_type": "qwen3_5_moe_text",
        "vocab_size": V,
        "hidden_size": D,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": D // 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": D // 4,
        "linear_value_head_dim": D // 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "moe_intermediate_size": I_e,
        "shared_expert_intermediate_size": I_e,
        "num_experts": E,
        "num_experts_per_tok": 2,
        "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "tie_word_embeddings": False,
        "max_position_embeddings": 256,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 2, 2]},
    }
    cfg = Qwen3_5MoeConfig(text_config=tc_d, tie_word_embeddings=False)
    cfg.save_pretrained(orig_dir)
    (orig_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (orig_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    (orig_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

    tc = cfg.text_config
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sd: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": (torch.randn((V, D), generator=gen) * 0.05).to(torch.bfloat16),
        "model.language_model.norm.weight": torch.ones((D,), dtype=torch.bfloat16),
        "lm_head.weight": (torch.randn((V, D), generator=gen) * 0.05).to(torch.bfloat16),
    }
    for l in range(n_layers):
        lay = Qwen3_5MoeDecoderLayer(tc, l)
        g_l = torch.Generator(device="cpu").manual_seed(seed + 100 + l)
        for k, v in lay.state_dict().items():
            full_k = f"model.language_model.layers.{l}.{k}"
            if not v.is_floating_point():
                sd[full_k] = v.detach().clone()
            elif v.ndim >= 2:
                sd[full_k] = (torch.randn(v.shape, generator=g_l) * (1.0 / np.sqrt(max(1, v.shape[-1])))).to(torch.bfloat16)
            elif k.endswith(("A_log", "dt_bias")):
                sd[full_k] = (torch.randn(v.shape, generator=g_l) * 0.1).to(torch.float32)
            else:
                sd[full_k] = torch.ones(v.shape, dtype=torch.bfloat16)
    save_file(sd, str(orig_dir / "model.safetensors"))

    # Quantize all attention/linear_attn/shared_expert 2D linears (except small gates/in_proj_a/in_proj_b) + all routed experts
    quant_suffixes = (
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight",
        "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight",
    )
    u_d = RHT(D, seed=17, max_block=16)
    u_i = RHT(I_e, seed=19, max_block=16)
    records: list[Any] = [
        SignVector(key="s_d", neg=(u_d.signs < 0), block=int(u_d.b)),
        SignVector(key="s_i", neg=(u_i.signs < 0), block=int(u_i.b)),
    ]
    for name, w in sd.items():
        if name.endswith(".mlp.experts.gate_up_proj"):
            l_idx = int(name.split(".")[3])
            for e in range(E):
                records.append(_make_rotated_plain8(
                    f"model.language_model.layers.{l_idx}.mlp.experts.{e}.gate_up",
                    w[e], l_idx, "s_d", u_d,
                ))
        elif name.endswith(".mlp.experts.down_proj"):
            l_idx = int(name.split(".")[3])
            for e in range(E):
                records.append(_make_rotated_plain8(
                    f"model.language_model.layers.{l_idx}.mlp.experts.{e}.down",
                    w[e], l_idx, "s_i", u_i,
                ))
        elif name.endswith(quant_suffixes):
            l_idx = int(name.split(".")[3])
            k_in = int(w.shape[1])
            u_use, sk = (u_d, "s_d") if k_in == D else (u_i, "s_i")
            records.append(_make_rotated_plain8(name, w, l_idx, sk, u_use))
        else:
            # Leave norms/routers/conv1d/A_log/dt_bias/in_proj_a/in_proj_b unstored in FITQ to prove
            # fast-load STILL loads every unquantized parameter bit-for-bit from original safetensors!
            pass

    quant_dir = tmp_path / "fitq_qwen35_moe_a8"
    quant_dir.mkdir(parents=True, exist_ok=True)
    sf = source_files_meta(orig_dir)
    copy_source_files(orig_dir, quant_dir, sf)
    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "source_files": sf,
        "names": {
            "layers": "model.language_model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.language_model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
        "source": {"model_type": "qwen3_5_moe"},
    }
    write_fitq(quant_dir, records, meta)
    return orig_dir, quant_dir


@pytest.mark.parametrize("tied", [False, True])
def test_ref_cache_warm_fastload_skips_quantized_dense_and_partial_bf16_bit_exact(tmp_path: Path, monkeypatch, tied: bool):
    """Warm ref-cache hit skips reading quantized BF16 linears, keeps unquantized/partial linears, and is 0-bit exact."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from fitq.format.container import copy_source_files, source_files_meta, write as write_fitq
    from fitq.format.hadamard import RHT
    from fitq.format.records import SignVector

    orig_dir = tmp_path / f"tiny_qwen3_tied_{tied}"
    torch.manual_seed(601 if tied else 602)
    D, I_m = 32, 64
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=D,
        intermediate_size=I_m,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        tie_word_embeddings=tied,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    orig_dir.mkdir()
    cfg.save_pretrained(orig_dir)
    (orig_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (orig_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    sd = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    if tied:
        sd.pop("lm_head.weight", None)
    save_file(sd, str(orig_dir / "model.safetensors"))

    # Partial quantization: leave self_attn.q_proj.weight unquantized (stays original BF16), quantize all other linears with A8 RHT.
    u_d = RHT(D, seed=7, max_block=16)
    u_i = RHT(I_m, seed=9, max_block=16)
    records: list[Any] = [
        SignVector(key="s_d", neg=(u_d.signs < 0), block=int(u_d.b)),
        SignVector(key="s_i", neg=(u_i.signs < 0), block=int(u_i.b)),
    ]
    quant_lin_keys: set[str] = set()
    kept_bf16_keys: set[str] = set()
    for name, w in sd.items():
        if not name.startswith("model.layers."):
            continue
        if name.endswith(".self_attn.q_proj.weight"):
            kept_bf16_keys.add(name)
            continue
        if name.endswith("_proj.weight") and w.ndim == 2:
            l_idx = int(name.split(".")[2])
            u_use, sk = (u_d, "s_d") if int(w.shape[1]) == D else (u_i, "s_i")
            records.append(_make_rotated_plain8(name, w, l_idx, sk, u_use))
            quant_lin_keys.add(name)
        else:
            kept_bf16_keys.add(name)

    quant_dir = tmp_path / f"fitq_partial_tied_{tied}"
    quant_dir.mkdir()
    sf = source_files_meta(orig_dir)
    copy_source_files(orig_dir, quant_dir, sf)
    write_fitq(quant_dir, records, {
        "snapshot": "2.0-dev",
        "partial": None,
        "source_files": sf,
        "names": {
            "layers": "model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.embed_tokens.weight",
            "head": "model.embed_tokens.weight" if tied else "lm_head.weight",
        },
        "source": {"model_type": "qwen3"},
    })

    pt_eval = tmp_path / "eval_ids.pt"
    torch.save(torch.randint(5, 200, (4, 24), generator=torch.Generator().manual_seed(33), dtype=torch.int64), pt_eval)
    cache_dir = tmp_path / f"cache_tied_{tied}"
    reads = _install_ckpt_read_spy(monkeypatch)

    # Baseline (--ref-cache off) reads every original layer tensor
    rep_off = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=24, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache="off",
    )
    off_keys = {k for _, k in reads}
    assert quant_lin_keys <= off_keys and kept_bf16_keys <= off_keys

    # Cold run populates cache
    reads.clear()
    rep_cold = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=24, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    _assert_zero_bit_parity(rep_off, rep_cold)

    # Warm run: MUST NOT read any quantized linear tensor from original safetensors, MUST read all kept BF16 tensors!
    reads.clear()
    rep_warm_a8 = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=24, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    warm_keys = {k for _, k in reads}
    assert (warm_keys & quant_lin_keys) == set(), (
        f"Warm fast-load must NOT read quantized BF16 linears from original checkpoint, read: {sorted(warm_keys & quant_lin_keys)}"
    )
    assert kept_bf16_keys <= warm_keys, f"Missing unquantized/partial tensors on warm load: {sorted(kept_bf16_keys - warm_keys)}"
    if tied:
        emb_reads = [k for _, k in reads if k == "model.embed_tokens.weight"]
        assert len(emb_reads) == 1, f"Tied model must reuse embed_w for orig_head instead of re-reading (got {len(emb_reads)})"
    _assert_zero_bit_parity(rep_off, rep_warm_a8)

    # Cross-route a16 warm hit also skips quantized linears and matches --ref-cache off 0-bit exact
    reads.clear()
    rep_warm_a16 = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=24, batch_size=1, activation="a16",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    assert ({k for _, k in reads} & quant_lin_keys) == set()
    rep_off_a16 = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=4, seq_len=24, batch_size=1, activation="a16",
        device="cpu", dtype="bf16", quiet=True, ref_cache="off",
    )
    _assert_zero_bit_parity(rep_off_a16, rep_warm_a16)


@pytest.mark.parametrize("offload_mode", ["never", "always"])
def test_ref_cache_warm_fastload_moe_skips_routed_experts_and_dense_a8_bit_exact(
    tmp_path: Path, monkeypatch, offload_mode: str,
):
    """Hybrid MoE (GDN + full_attn + fused experts) warm hit skips reading/mmapping experts & quantized linears (0-bit exact)."""
    from fitq.convert import families as fam_pkg

    orig_dir, quant_dir = _make_tiny_qwen35_moe_pair(tmp_path, seed=707)
    pt_eval = tmp_path / "moe_eval.pt"
    torch.save(torch.randint(5, 200, (3, 20), generator=torch.Generator().manual_seed(41), dtype=torch.int64), pt_eval)
    cache_dir = tmp_path / f"moe_cache_{offload_mode}"

    real_load_arch = fam_pkg.load_arch

    def _load_with_offload(*args, **kwargs):
        kwargs["offload_experts"] = offload_mode
        kwargs["expert_source"] = "mmap"
        return real_load_arch(*args, **kwargs)

    monkeypatch.setattr(fam_pkg, "load_arch", _load_with_offload)
    reads = _install_ckpt_read_spy(monkeypatch)

    rep_off = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=3, seq_len=20, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache="off",
    )
    expert_keys = {
        f"model.language_model.layers.{l}.mlp.experts.{p}"
        for l in range(2)
        for p in ("gate_up_proj", "down_proj")
    }
    assert expert_keys <= {k for _, k in reads}

    # Cold populate
    reads.clear()
    rep_cold = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=3, seq_len=20, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    _assert_zero_bit_parity(rep_off, rep_cold)

    # Warm hit: ZERO routed experts and ZERO quantized dense linears read or mmapped; GDN/router/norms still loaded!
    reads.clear()
    rep_warm = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(pt_eval)],
        rows=3, seq_len=20, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", quiet=True, ref_cache=cache_dir,
    )
    warm_keys = {k for _, k in reads}
    assert (warm_keys & expert_keys) == set(), f"Warm hit must NOT read/mmap routed experts: {sorted(warm_keys & expert_keys)}"
    quant_dense_keys = {
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.1.self_attn.q_proj.weight",
        "model.language_model.layers.1.self_attn.k_proj.weight",
        "model.language_model.layers.1.self_attn.v_proj.weight",
        "model.language_model.layers.1.self_attn.o_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.1.mlp.shared_expert.down_proj.weight",
    }
    assert (warm_keys & quant_dense_keys) == set(), f"Warm hit must NOT read quantized dense linears: {sorted(warm_keys & quant_dense_keys)}"
    # Verify unquantized GDN/norm/router parameters WERE loaded from original safetensors
    must_keep = {
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.dt_bias",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.1.input_layernorm.weight",
        "model.language_model.layers.1.mlp.gate.weight",
    }
    assert must_keep <= warm_keys, f"Unquantized parameters missing from warm load: {sorted(must_keep - warm_keys)}"
    _assert_zero_bit_parity(rep_off, rep_warm)


def test_apply_hx_layer_refuses_unoverwritten_fastload_placeholder():
    """RED control: _apply_hx_layer must raise EvalError if a fast-load skipped parameter is never overwritten."""
    import torch.nn as nn
    from fitq.eval_weights import _apply_hx_layer

    class _MinLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.keep_proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

    layer = _MinLayer()
    layer._fitq_uninit_params = {"keep_proj.weight"}
    stub_arch = SimpleNamespace(dev=torch.device("cpu"))
    stub_hx = SimpleNamespace(tensors={}, skipped=(), _experts={}, snapshot="2.0", meta={})
    with pytest.raises(EvalError, match="fast-load skipped original parameter"):
        _apply_hx_layer(stub_arch, layer, 0, stub_hx, {}, activation="a16")


def test_eval_json_stdout_clean_under_expert_mmap_and_offload(tmp_path: Path, monkeypatch, capsys):
    """--json emits pure valid JSON on stdout even with --expert-source mmap and --offload-experts active."""
    from fitq.convert import families as fam_pkg
    from fitq.convert.families import base as fam_base

    orig_dir, quant_dir = _make_tiny_qwen35_moe_pair(tmp_path, seed=808)
    pt_eval = tmp_path / "json_eval.pt"
    torch.save(torch.randint(5, 200, (3, 20), generator=torch.Generator().manual_seed(55), dtype=torch.int64), pt_eval)

    # 1. Default base.py logger (offload_log=None) must write mmap & offload diagnostics to stderr, NEVER stdout!
    fam_base._EXPERT_MMAP_LOGGED_KEYS.clear()
    arch_direct = fam_pkg.load_arch(
        orig_dir, device=torch.device("cpu"), dtype=torch.bfloat16,
        offload_experts="always", expert_source="mmap",
    )
    capsys.readouterr()
    _ = arch_direct.build_layer(0)
    captured = capsys.readouterr()
    assert captured.out == "", f"Diagnostic logs leaked to stdout: {captured.out!r}"
    assert "expert-source mmap: active" in captured.err
    assert "[offload-experts]" in captured.err

    # 2. CLI `fitq eval ... --json` stays 100% pure JSON on stdout (both --ref-cache off and warm cache hit)
    real_load_arch = fam_pkg.load_arch

    def _load_mmap_offload(*args, **kwargs):
        kwargs["offload_experts"] = "always"
        kwargs["expert_source"] = "mmap"
        return real_load_arch(*args, **kwargs)

    monkeypatch.setattr(fam_pkg, "load_arch", _load_mmap_offload)
    cache_dir = tmp_path / "json_cache"

    for rc_arg in ("off", str(cache_dir), str(cache_dir)):
        fam_base._EXPERT_MMAP_LOGGED_KEYS.clear()
        capsys.readouterr()
        rc = fq_eval.main([
            str(orig_dir), str(quant_dir),
            "--eval-set", str(pt_eval),
            "--rows", "3", "--seq-len", "20",
            "--device", "cpu", "--dtype", "bf16",
            "--ref-cache", rc_arg,
            "--json",
        ])
        cap = capsys.readouterr()
        assert rc == 0, f"fitq eval --json failed (rc={rc}): {cap.err}"
        assert "expert-source mmap" not in cap.out
        assert "[offload-experts]" not in cap.out
        parsed = json.loads(cap.out)
        assert parsed["format"] == "fitq-eval/1"
        assert parsed["tokens_evaluated"] == 3 * 19
