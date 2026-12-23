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
