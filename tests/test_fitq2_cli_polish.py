# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for FITQ 2.0 CLI & sizing polish (MTP exact bytes, honest plan preview,
eval mixed-length auto-bucketing, and `fitq collect -o` alias)."""
from __future__ import annotations

import json
from pathlib import Path
import struct

import torch

from fitq.budget.inspect_model import inspect_model
from fitq.eval_text import split_mixed_length_eval_tensors
from fitq.plan import format_plan_table
from fitq.text.collect_cli import parser as collect_parser


def _write_fake_safetensors(path: Path, header_tensors: dict[str, dict]) -> None:
    hdr = {}
    off = 0
    dtype_bytes = {"BF16": 2, "F32": 4, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E8M0": 1}
    for name, spec in header_tensors.items():
        n = 1
        for d in spec["shape"]:
            n *= int(d)
        sz = n * dtype_bytes[spec["dtype"]]
        hdr[name] = {"dtype": spec["dtype"], "shape": list(spec["shape"]), "data_offsets": [off, off + sz]}
        off += sz
    raw = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)


def test_inspect_model_exact_mxfp4_mtp_bytes(tmp_path: Path) -> None:
    """I8-packed MXFP4 exact MTP weights + E8M0 scale sidecars must be sized by raw_shape, not 2x unpacked shape."""
    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "num_hidden_layers": 1,
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 128,
            "num_nextn_predict_layers": 1,
            "vocab_size": 256,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "embed.weight": {"dtype": "BF16", "shape": [256, 256]},
        "head.weight": {"dtype": "BF16", "shape": [256, 256]},
        "norm.weight": {"dtype": "BF16", "shape": [256]},
        "layers.0.attn.wq_a.weight": {"dtype": "BF16", "shape": [256, 256]},
        # Packed FP4 expert in MTP: raw_shape [128, 128] I8 (16,384 B) + E8M0 scale [128, 8] (1,024 B) = 17,408 B exact
        "mtp.0.ffn.experts.0.w1.weight": {"dtype": "I8", "shape": [128, 128]},
        "mtp.0.ffn.experts.0.w1.scale": {"dtype": "F8_E8M0", "shape": [128, 8]},
        "mtp.0.attn.wq_a.weight": {"dtype": "F8_E4M3", "shape": [64, 64]},  # 4,096 B
        "mtp.0.attn_norm.weight": {"dtype": "BF16", "shape": [256]},       # 512 B
    }
    _write_fake_safetensors(tmp_path / "model.safetensors", tensors)
    info = inspect_model(tmp_path, fmt="2.0-dev")
    expected_mtp_bytes = 128 * 128 * 1 + 128 * 8 * 1 + 64 * 64 * 1 + 256 * 2
    assert int(info["mtp_bytes_by_mode"]["keep"]) == expected_mtp_bytes
    assert int(info["mtp_bytes_by_mode"]["omit"]) == 0


def test_format_plan_hides_heuristic_width_breakdown() -> None:
    """No-sensitivity heuristic plan should not print misleading fake code percentages."""
    base_plan = {
        "uniform_bits": None,
        "quality": "standard",
        "summary": {
            "fitq_format": "2.0-dev",
            "is_moe": True,
            "n_layers": 40,
            "total_params": 763_200_000_000,
            "disk_gb": 408.5,
            "gpu_weights_gb": 210.3,
            "host_table_gb": 198.2,
            "table_mode": "int8row",
            "has_vision": True,
            "vision_mode": "int8",
            "vision_disk_gb": 0.49,
            "has_mtp": True,
            "mtp_mode": "keep",
            "mtp_disk_gb": 7.93,
            "predicted_bpw": 2.90,
            "predicted_total_bpw": 4.28,
            "code_shares": {"fq2p5": 0.45, "fq3": 0.45, "plain8": 0.10},
            "allocation_source": "heuristic_no_sensitivity",
            "alloc": "fast",
            "alloc_mode": "lowest-error",
            "prefer_speed": False,
            "native_tp": [1, 2, 4],
            "text_gpu_vram_gib": 188.1,
            "active_read_gb_1u": 10.5,
            "active_read_gb_8u": 3.8,
            "serving_vram": {
                "cards": 1, "prompt_rows": 2048, "kv_replicated": True,
                "weights_per_card_gib": 188.1, "weights_total_gib": 188.1,
                "kv_dtype": "bf16", "kv_gib_per_card": 0.01,
                "state_gib_per_card": 0.0, "drafter_gib_per_card": 0.0,
                "runtime_scratch_gib": 3.4, "reserve_gib": 2.0,
                "total_per_card_gib": 193.5, "used_per_card_gib": 191.5,
            },
            "conversion_resources": {
                "estimated_host_ram_gib": 72.9, "estimated_gpu_vram_gib": 58.0,
                "recommended_row_chunk": "auto", "recommended_segment": 1,
                "estimated_scratch_disk_gb": 200.0, "estimated_scratch_ratio_orig": 0.5,
            },
        },
    }
    txt = format_plan_table(base_plan)
    assert "7.93 GB drafter" in txt
    assert "solved per-layer during fitq convert" in txt
    assert "plain8 10.0%" not in txt

    # When sensitivity IS supplied, exact code breakdown must be shown.
    sens_plan = json.loads(json.dumps(base_plan))
    sens_plan["summary"]["allocation_source"] = "sensitivity_dir"
    txt_sens = format_plan_table(sens_plan)
    assert "fq2p5 45.0%" in txt_sens


def test_split_mixed_length_eval_tensors() -> None:
    """Mixed <=4K and >4K single-doc eval tensors auto-split into 2 bit-identical passes."""
    ids = torch.arange(5 * 6000, dtype=torch.long).reshape(5, 6000)
    sm = torch.zeros((5, 5999), dtype=torch.bool)
    lens = [1000, 5500, 2048, 4096, 6000]
    for i, l in enumerate(lens):
        sm[i, l - 50 : l - 1] = True
    ti = {
        "source": "eval_v5.jsonl.gz",
        "rows": 5,
        "seq_len": 6000,
        "unpacked_single_doc": True,
        "scored_tokens": int(sm.sum().item()),
        "total_valid_tokens": sum(l - 1 for l in lens),
        "row_lengths": lens,
        "row_categories": ["chat", "agentic", "code", "stem", "agentic"],
        "row_sub_domains": ["a", "b", "c", "d", "e"],
        "row_sub_langs": ["en", "en", "en", "en", "en"],
        "row_doc_hashes": ["h0", "h1", "h2", "h3", "h4"],
        "sha256": "deadbeef",
        "score_tokens_mode": "assistant",
        "kl_mask_mode": "auto",
    }
    ids1, sm1, ti1, ids2, sm2, ti2 = split_mixed_length_eval_tensors(ids, sm, ti, short_cap=4096)
    assert ids2 is not None and sm2 is not None and ti2 is not None
    assert tuple(ids1.shape) == (3, 4096)
    assert tuple(ids2.shape) == (2, 6000)
    assert ti1["rows"] == 3 and ti2["rows"] == 2
    assert ti1["scored_tokens"] + ti2["scored_tokens"] == ti["scored_tokens"]
    assert ti1["row_categories"] == ["chat", "code", "stem"]
    assert ti2["row_categories"] == ["agentic", "agentic"]
    assert torch.equal(ids1[0, :1000], ids[0, :1000])
    assert torch.equal(ids2[1, :6000], ids[4, :6000])

    # Homogeneous short tensor stays single-pass
    ids_s, sm_s, ti_s, ids_s2, _, _ = split_mixed_length_eval_tensors(ids1, sm1, ti1, short_cap=4096)
    assert ids_s2 is None and ids_s.shape == ids1.shape


def test_collect_cli_short_o_alias() -> None:
    args = collect_parser().parse_args(["-o", "my_sessions.jsonl", "--dry-run"])
    assert args.out == "my_sessions.jsonl"
    assert args.dry_run is True


def test_looped_hybrid_standin_cache_budget_and_eviction(monkeypatch) -> None:
    from fitq.budget.looped_hybrid_sens import (
        _build_or_get_qbg_layer_standins,
        _standin_cache_budget_bytes,
    )
    from fitq.budget.inspect_model import AllocUnit

    monkeypatch.setenv("FITQ_QBG_CACHE_GIB", "0")
    assert _standin_cache_budget_bytes(4) == 0
    monkeypatch.setenv("FITQ_QBG_CACHE_GIB", "2.5")
    assert _standin_cache_budget_bytes(4) == int(2.5 * (1 << 30))

    # Build tiny synthetic layer and verify 0-bit parity between cached and uncached paths + final-visit eviction.
    torch.manual_seed(0)
    mod = torch.nn.Module()
    mod.proj = torch.nn.Linear(64, 64, bias=False)
    unit = AllocUnit(
        uid="L0:proj", layer=0, role="attn",
        keys=("model.layers.0.proj.weight",), numel=64 * 64,
        out_rows=64, importance=1.0, is_expert=False, in_dim=64,
    )
    cache_on: dict = {}
    w_cached_1, _, _, _ = _build_or_get_qbg_layer_standins(
        mod, 0, "model.layers.0.", [unit], None, cache_on, torch.device("cpu"),
        base_seed=42, remaining_visits_after=1, max_cache_bytes=1 << 24,
    )
    assert 0 in cache_on, "Expected layer 0 cached while remaining_visits_after=1"
    w_cached_2, _, _, _ = _build_or_get_qbg_layer_standins(
        mod, 0, "model.layers.0.", [unit], None, cache_on, torch.device("cpu"),
        base_seed=42, remaining_visits_after=0, max_cache_bytes=1 << 24,
    )
    assert 0 not in cache_on, "Expected layer 0 evicted on final visit (remaining_visits_after=0)"

    cache_off: dict = {}
    w_uncached, _, _, _ = _build_or_get_qbg_layer_standins(
        mod, 0, "model.layers.0.", [unit], None, cache_off, torch.device("cpu"),
        base_seed=42, remaining_visits_after=2, max_cache_bytes=0,
    )
    assert len(cache_off) == 0, "Expected zero CPU cache entries when max_cache_bytes=0"
    for spec in w_cached_1:
        assert torch.equal(w_cached_1[spec][0], w_cached_2[spec][0])
        assert torch.equal(w_cached_1[spec][0], w_uncached[spec][0])


def test_deepseek_v41_indexer_wk_tp_and_grouped_linear_delta() -> None:
    from types import SimpleNamespace
    from fitq.format.hadamard import is_tp_row_sharded
    from fitq.budget.fisher_sens import _apply_linear_delta
    from fitq.convert.families.deepseek_v41 import DeepSeekV41GroupedLinear

    # Indexer wk is single-head replicated, not TP row-sharded; standard attention wk remains row-sharded.
    assert not is_tp_row_sharded("L0.out.attn.indexer.wk")
    tp_spec = SimpleNamespace(row_sharded=(".wk",), replicated=("indexer.wk",))
    assert not is_tp_row_sharded("L0.out.attn.indexer.wk", tp_spec=tp_spec)
    assert is_tp_row_sharded("L0.out.attn.wk", tp_spec=tp_spec)

    # DeepSeekV41GroupedLinear (wo_a) takes 4D [B, S, n_groups, group_in] -> [B, S, n_groups * o_lora_rank].
    torch.manual_seed(0)
    mod = DeepSeekV41GroupedLinear(n_groups=4, group_in=16, o_lora_rank=8)
    x4 = torch.randn(2, 5, 4, 16)
    dW = torch.randn_like(mod.weight)
    dy = _apply_linear_delta(mod, x4, dW)
    with torch.no_grad():
        mod.weight.copy_(dW)
        ref = mod(x4)
    assert dy.shape == (2, 5, 32)
    assert torch.allclose(dy, ref, atol=1e-6)


def test_worker_cache_slots_and_shm_streams_respect_cgroup_ram(tmp_path: Path, monkeypatch) -> None:
    from fitq.convert.assembly import resolve_auto_stream_roots
    from fitq.convert.driver_workers import WorkerCoordinator

    # 32 GiB 2-parity streams inside a 100 GiB container exceeds 25% host RAM cap -> fall back to disk.
    fake_shm = tmp_path / "shm"
    tdir = tmp_path / "tdir"
    work = tmp_path / "work"
    for d in (fake_shm, tdir, work):
        d.mkdir()
    roots, shm_dir = resolve_auto_stream_roots(
        stream_dirs=None, tdir=tdir, work=work, sig="ds", est_stream_bytes=16 << 30,
        shm_root=fake_shm, shm_free_override=200 << 30, avail_ram_override=96 << 30,
    )
    assert shm_dir is None and roots == {0: tdir / "streams", 1: tdir / "streams"}

    # WorkerCoordinator divides available host RAM by active worker count when sizing layer LRU cache.
    wc = object.__new__(WorkerCoordinator)
    wc.dev = "cpu"
    wc._layer_est_cache = {0: 10 << 30}
    wc._active_n_workers_hint = lambda: 4
    monkeypatch.delenv("FITQ_WORKER_LAYER_CACHE_SLOTS", raising=False)
    monkeypatch.setattr(
        "fitq.convert.driver_workers.available_host_ram_bytes",
        lambda **_kw: 60 << 30,  # 15 GiB/worker < 2*10+4 GiB -> must cap to 1 slot!
    )
    assert wc._max_cache_slots(0) == 1
    monkeypatch.setattr(
        "fitq.convert.driver_workers.available_host_ram_bytes",
        lambda **_kw: 200 << 30,  # 50 GiB/worker >= 3*10+8 GiB -> allows 3 slots
    )
    assert wc._max_cache_slots(0) == 3


def test_ckpt_files_sha256_lock_reuses_cache(tmp_path: Path) -> None:
    import threading
    from fitq.convert.ckpt import Checkpoint

    # Build a minimal safetensors shard on disk and hash concurrently from 2 threads into one cache file.
    from safetensors.torch import save_file
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    save_file({"w": torch.zeros(4, 4)}, str(model_dir / "model.safetensors"))
    ckpt = Checkpoint(model_dir)
    cache = tmp_path / "model_files.json"
    out = []
    errs = []

    def _run():
        try:
            out.append(ckpt.files_sha256(cache, threads=1))
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_run) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs, f"Concurrent files_sha256 failed: {errs}"
    assert len(out) == 3 and out[0] == out[1] == out[2]
    assert cache.is_file() and (cache.with_name(f"{cache.name}.lock")).exists()


def test_eval_mixed_length_split_flips_dual_pass_true(tmp_path: Path, monkeypatch) -> None:
    """When split_mixed_length_eval_tensors produces ids_2 on custom mixed-length text,
    evaluate_model MUST flip dual_pass=True so Pass 2 (>4K docs) actually executes."""
    import contextlib
    from types import SimpleNamespace
    import fitq.eval as fq_eval

    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    (orig_dir / "config.json").write_text(json.dumps({"max_position_embeddings": 16384}), encoding="utf-8")
    quant_p = tmp_path / "quant_v2"
    quant_p.mkdir()
    (quant_p / "fitq_manifest.json").write_text("{}", encoding="utf-8")
    custom_txt = tmp_path / "mixed.jsonl"
    custom_txt.write_text('{"text": "a"}\n', encoding="utf-8")

    ids = torch.zeros((4, 6000), dtype=torch.long)
    vm = torch.ones((4, 6000), dtype=torch.bool)
    sm = torch.zeros((4, 5999), dtype=torch.bool)
    lens = [1000, 5500, 2000, 6000]
    for i, l in enumerate(lens):
        sm[i, : l - 1] = True
    ti = {
        "source": str(custom_txt), "rows": 4, "seq_len": 6000, "unpacked_single_doc": True,
        "scored_tokens": int(sm.sum().item()), "total_valid_tokens": sum(l - 1 for l in lens),
        "row_lengths": lens, "row_categories": ["a", "b", "c", "d"],
        "row_sub_domains": ["a", "b", "c", "d"], "row_sub_langs": ["en"] * 4,
        "row_doc_hashes": ["h0", "h1", "h2", "h3"], "sha256": "deadbeef",
        "score_tokens_mode": "all", "kl_mask_mode": "off",
    }
    monkeypatch.setattr(fq_eval, "_load_eval_tokens", lambda *a, **k: (ids, vm, sm, ti))
    monkeypatch.setattr("fitq.eval_multisuite._load_eval_tokens", lambda *a, **k: (ids, vm, sm, ti))
    monkeypatch.setattr("fitq.eval_multisuite._load_tokenizer", lambda *a, **k: SimpleNamespace())

    class _FakeHx:
        header = {"meta": {}}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def linear_names(self): return []

    monkeypatch.setattr(fq_eval, "HxFile", lambda *a, **k: _FakeHx())
    monkeypatch.setattr("fitq.convert.families.load_arch", lambda *a, **k: SimpleNamespace(n_layers=1, run_layer=lambda x: x))

    seen_passes: list[tuple[str | None, tuple[int, ...]]] = []

    def _fake_run_eval_pass(*_a, ids, pass_name=None, **_k):
        seen_passes.append((pass_name, tuple(ids.shape)))
        return {
            "kl_sum": 0.0, "rev_kl_sum": 0.0, "top1_match": 10, "top5_match": 10,
            "hc_count": 0, "hc_flips": 0, "nll_orig": 0.0, "nll_quant": 0.0,
            "tokens": 10, "per_row": [], "teacher_noise": None,
        }

    monkeypatch.setattr(fq_eval, "_run_eval_pass", _fake_run_eval_pass)
    monkeypatch.setattr(fq_eval, "_build_eval_report", lambda **kw: {"r1": kw["r1"], "r2": kw["r2"], "ids_2": kw["ids_2"]})
    rep = fq_eval.evaluate_checkpoint(
        orig_dir, quant_p, [str(custom_txt)], device="cpu", quiet=True,
    )
    assert len(seen_passes) == 2, f"Expected both short and >4K passes to execute, got {seen_passes}"
    assert seen_passes[0] == ("standard_4k", (2, 2000))
    assert seen_passes[1] == ("long_16k", (2, 6000))
    assert rep["r2"] is not None


def test_mode_preset_and_personal_data_removed_and_rejected() -> None:
    """--mode, --preset, and --personal-data are completely removed from fitq plan, fitq convert, and fitq quantize."""
    import re
    import subprocess
    import sys
    from fitq import plan as fq_plan, quantize as fq_quantize

    for help_txt in (
        fq_plan.parser().format_help(),
        fq_quantize.parser(show_all=False).format_help(),
        fq_quantize.parser(show_all=True).format_help(),
    ):
        assert not re.search(r"--preset\b", help_txt)
        assert not re.search(r"--mode\b", help_txt)
        assert not re.search(r"--personal-data\b", help_txt)
        assert "--personalize" in help_txt
        assert "--fast-conversion" in help_txt

    # --calib is primary in fitq convert --help / --help-all; --text is a hidden backward-compat alias
    for q_help in (
        fq_quantize.parser(show_all=False).format_help(),
        fq_quantize.parser(show_all=True).format_help(),
    ):
        assert "--calib" in q_help
        assert not re.search(r"--text\b", q_help)
    assert "--max-expert-codes" in fq_quantize.parser(show_all=True).format_help()
    assert "--max-expert-codes" in fq_plan.parser(show_all=True).format_help()

    for cmd, bad_flag in (
        ([sys.executable, "-m", "fitq", "plan", "m", "--preset", "balanced"], "--preset"),
        ([sys.executable, "-m", "fitq", "convert", "m", "o", "--bpw", "3.5", "--preset", "balanced"], "--preset"),
        ([sys.executable, "-m", "fitq", "quantize", "m", "o", "--bpw", "3.5", "--preset", "fast"], "--preset"),
        ([sys.executable, "-m", "fitq", "plan", "m", "--mode", "fastest-serve"], "--mode"),
        ([sys.executable, "-m", "fitq", "convert", "m", "o", "--bpw", "3.5", "--mode", "lowest-error"], "--mode"),
        ([sys.executable, "-m", "fitq", "quantize", "m", "o", "--bpw", "3.5", "--mode", "fastest-serve"], "--mode"),
        ([sys.executable, "-m", "fitq", "convert", "m", "o", "--bpw", "3.5", "--personal-data", "s.jsonl"], "--personal-data"),
    ):
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 2, f"expected argparse refusal for {cmd}, got rc={r.returncode}"
        assert f"unrecognized arguments: {bad_flag}" in r.stderr


def test_fast_conversion_keeps_fisher_hout_and_knee_safe_starts1(tmp_path: Path) -> None:
    """MoE --fast-conversion skips H_out (onesided), runs 128x2 1-Bwd Fisher, keeps full 1x beams,
    keeps starts=1 everywhere, and changes plan_signature."""
    from fitq import quantize as fq_quantize
    from tests.test_fitq2_modes_and_hybrid import _make_prebuilt_calib, _make_stub_moe

    m = _make_stub_moe(tmp_path / "m", n_layers=4, n_experts=8)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    out = tmp_path / "out"

    p_def = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    p_fc = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--fast-conversion", "--calib", str(cdir), "--device", "cpu", "--dry-run",
    ]))
    assert p_def["fast_conversion"] is False and p_fc["fast_conversion"] is True
    assert p_def["starts"] == 1 and p_fc["starts"] == 1
    assert fq_quantize.plan_signature(p_def) != fq_quantize.plan_signature(p_fc)

    st_fc = {s["name"]: s for s in p_fc["stages"]}
    assert st_fc["sensitivity"]["module"] == "fitq.budget.fisher_sens"
    sav = st_fc["sensitivity"]["argv"]
    assert sav[sav.index("--max-rows") + 1] == "128"
    assert sav[sav.index("--probes") + 1] == "2"
    assert "hout" not in st_fc
    assert "--emit-hout" in sav
    cav = st_fc["convert"]["argv"]
    assert cav[cav.index("--rounding") + 1] == "twosided"
    assert "--hout" in cav
    assert "--effort" not in cav
    assert p_fc["effort"] is None
    assert cav[cav.index("--starts") + 1] == "1"



def test_personalize_standalone_and_all_combinations_with_calib_and_text(tmp_path: Path) -> None:
    """--personalize works standalone, with --max-expert-codes {1,2,3}, with --calib/--text, --fast-conversion, and --heal."""
    from fitq import quantize as fq_quantize
    from fitq.budget import automap
    from tests.test_fitq2_modes_and_hybrid import _make_fisher_sens_dir, _make_prebuilt_calib, _make_stub_moe

    m = _make_stub_moe(tmp_path / "m", n_layers=4, n_experts=8)
    cdir = _make_prebuilt_calib(tmp_path / "calib")
    out = tmp_path / "out"

    raw_jsonl = tmp_path / "custom_calib.jsonl"
    raw_jsonl.write_text('{"text": "custom calibration document one"}\n', encoding="utf-8")
    raw_txt = tmp_path / "custom_calib.txt"
    raw_txt.write_text("custom calibration plain text document\n", encoding="utf-8")
    pdata = tmp_path / "personal.jsonl"
    pdata.write_text('{"text": "user coding session logs"}\n', encoding="utf-8")

    # 1. --personalize standalone uses Unified Convex blend + neighbouring-width safe floor (max_expert_codes=3)
    p_auto = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--personalize", str(pdata),
        "--calib", str(raw_jsonl), "--device", "cpu", "--dry-run",
    ]))
    assert p_auto["max_expert_codes_per_layer"] == 3
    assert p_auto.get("expert_safe_floor") is True
    assert p_auto["personalize_sha256"] and len(p_auto["personalize_sha256"]) == 64
    assert any(s["name"] == "sensitivity_personal" for s in p_auto["stages"])

    # 2. --personalize + --max-expert-codes 1 enforces <= 1 expert code/layer cleanly (and blends cross-layer sensitivity)
    p_mec1 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--personalize", str(pdata), "--max-expert-codes", "1",
        "--text", str(raw_txt), "--device", "cpu", "--dry-run",
    ]))
    assert p_mec1["max_expert_codes_per_layer"] == 1
    assert not p_mec1.get("expert_safe_floor")
    assert any(s["name"] == "sensitivity_personal" for s in p_mec1["stages"])

    # 3. --personalize + --max-expert-codes 3 keeps Unified Convex + neighbouring-width cap with --fast-conversion and --heal
    p_mec3 = fq_quantize.build_plan(fq_quantize.parser().parse_args([
        str(m), str(out), "--bpw", "3.2", "--personalize", str(pdata), "--max-expert-codes", "3",
        "--calib", str(cdir), "--fast-conversion", "--heal", "--device", "cpu", "--dry-run",
    ]))
    assert p_mec3["max_expert_codes_per_layer"] == 3
    assert p_mec3.get("expert_safe_floor") is True
    assert p_mec3["fast_conversion"] is True
    snames_3 = [s["name"] for s in p_mec3["stages"]]
    assert "sensitivity_personal" in snames_3 and "heal" in snames_3

    # Verify automap with personal_sensitivity_dir + max_expert_codes_per_layer=1 keeps strictly <= 1 code/layer
    s_gen = _make_fisher_sens_dir(tmp_path / "s_gen", m)
    s_pers = _make_fisher_sens_dir(tmp_path / "s_pers", m)
    g_m1_p = automap.generate(
        m, bpw=3.2, fmt="2.0-dev", alloc="sensitivity", sensitivity_dir=s_gen,
        personal_sensitivity_dir=s_pers, max_expert_codes_per_layer=1,
    )
    assert g_m1_p["summary"]["max_expert_codes_per_layer"] == 1
    assert g_m1_p["summary"]["expert_codes_per_layer_max"] <= 1
    assert not g_m1_p["summary"].get("expert_safe_floor")

    # 4. Both --calib and legacy --text alias work across default, --max-expert-codes 1, --personalize, and --fast-conversion
    for extra_argv in (
        [],
        ["--max-expert-codes", "1"],
        ["--personalize", str(pdata)],
        ["--personalize", str(pdata), "--max-expert-codes", "3"],
    ):
        for flag, txt_src in (("--calib", raw_jsonl), ("--text", raw_txt), ("--calib", cdir)):
            for fc_argv in ([], ["--fast-conversion"]):
                pl = fq_quantize.build_plan(fq_quantize.parser().parse_args([
                    str(m), str(out), "--bpw", "3.2", *extra_argv, *fc_argv,
                    flag, str(txt_src), "--device", "cpu", "--dry-run",
                ]))
                assert pl["starts"] == 1
                st = {s["name"]: s for s in pl["stages"]}
                assert "hout" not in st and "sensitivity" in st and "--emit-hout" in st["sensitivity"]["argv"]
                if txt_src != cdir:
                    assert "ingest" in st and str(txt_src) in st["ingest"]["config"]["specs"]


def test_default_calib_domain_weights_for_v5_v4_v3() -> None:
    """v5 7-domain (and legacy 6-domain) schema resolves equal 1/D weights while leaving v3/v4/custom untouched."""
    import math
    from fitq.text.schema import (
        DEFAULT_V3_CALIB_DOMAIN_WEIGHTS,
        DEFAULT_V4_CALIB_DOMAIN_WEIGHTS,
        DEFAULT_V5_CALIB_DOMAIN_WEIGHTS,
        DEFAULT_V5_CORE_CALIB_DOMAIN_WEIGHTS,
        default_calib_domain_weights_for,
    )

    v5_cats = {"agentic", "code", "stem", "structured", "chat", "raw_anchor", "multilingual"}
    expected_v5 = {k: 1.0 / 7.0 for k in v5_cats}
    assert DEFAULT_V5_CALIB_DOMAIN_WEIGHTS == expected_v5
    assert math.isclose(sum(expected_v5.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert default_calib_domain_weights_for(v5_cats, exact=True) == expected_v5
    assert default_calib_domain_weights_for(v5_cats, exact=False) == expected_v5
    v5_core_cats = v5_cats - {"multilingual"}
    assert default_calib_domain_weights_for(v5_core_cats, exact=True) == DEFAULT_V5_CORE_CALIB_DOMAIN_WEIGHTS
    # Extra custom domain returns None with exact=True and matches v5 with exact=False
    assert default_calib_domain_weights_for(v5_cats | {"custom"}, exact=True) is None
    assert default_calib_domain_weights_for(v5_cats | {"custom"}, exact=False) == expected_v5
    # v4 and v3 schemas remain completely untouched
    v4_cats = set(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
    v3_cats = set(DEFAULT_V3_CALIB_DOMAIN_WEIGHTS)
    assert default_calib_domain_weights_for(v4_cats, exact=True) == DEFAULT_V4_CALIB_DOMAIN_WEIGHTS
    assert default_calib_domain_weights_for(v4_cats, exact=False) == DEFAULT_V4_CALIB_DOMAIN_WEIGHTS
    assert default_calib_domain_weights_for(v3_cats, exact=True) == DEFAULT_V3_CALIB_DOMAIN_WEIGHTS
    assert default_calib_domain_weights_for(v3_cats, exact=False) == DEFAULT_V3_CALIB_DOMAIN_WEIGHTS
    assert default_calib_domain_weights_for({"code", "chat"}, exact=True) is None
    assert default_calib_domain_weights_for({"code", "chat"}, exact=False) is None
