# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests & planted-fault controls for ``fitq eval`` (fitq/eval.py)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch


from tests.test_eval import _ByteChatTok, _write_fitq_from_sd, _write_tiny_qwen3_ckpt


def test_sharded_eval_honors_host_ram_limit(tmp_path: Path, monkeypatch):
    """Split the host limit across workers and spill only the larger slice."""
    from functools import wraps
    from types import SimpleNamespace
    from fitq import eval as fq_eval, eval_multisuite, eval_shards

    orig, quant = tmp_path / "orig", tmp_path / "quant"
    sd, _ = _write_tiny_qwen3_ckpt(orig)
    _write_fitq_from_sd(quant, orig, sd, quantize_linears=True)
    tokens = tmp_path / "tokens.pt"
    torch.save(torch.arange(80).reshape(5, 16), tokens)
    opts = dict(dtype="fp32", score_tokens="all", quiet=True, ref_cache="off")
    ref = fq_eval.evaluate_checkpoint(orig, quant, [str(tokens)], device="cpu", **opts)

    # Run the worker CLI inline to observe real spill I/O through spill_stats_out.
    stats = []
    run_passes = fq_eval._run_eval_passes

    @wraps(run_passes)
    def record_stats(*args, **kwargs):
        stats.append({})
        return run_passes(*args, **kwargs, spill_stats_out=stats[-1])

    def spawn_cpu(module, argv, *, extra_env):
        assert fq_eval.main(argv) == 0
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("FITQ_EVAL_HIDDEN_RAM_BYTES", raising=False)
    # Isolate the test from fluctuating cgroup headroom.
    monkeypatch.setattr(eval_multisuite, "available_host_ram_bytes", lambda **kw: kw["max_host_ram_bytes"] or 1 << 30)
    monkeypatch.setattr(fq_eval, "_run_eval_passes", record_stats)
    monkeypatch.setattr(eval_shards, "_default_worker_device_and_env", lambda gid: ("cpu", {}))
    monkeypatch.setattr(eval_shards, "spawn_stage", spawn_cpu)

    def sharded(limit):
        return fq_eval.evaluate_checkpoint(
            orig, quant, [str(tokens)], gpus="0,1", max_host_ram_bytes=limit, shard_tmp_dir=tmp_path, **opts,
        )

    # Original + quantized hidden states occupy 16,384 and 24,576 bytes.
    result = sharded(100_000)
    assert [s["hidden_ram_budget"] for s in stats] == [17_500, 17_500]
    assert [s["spilled_passes"] for s in stats] == [0, 1]
    assert stats[1]["spill_writes"] > 0 and stats[1]["spill_reads"] > 0
    assert result["metrics"] == ref["metrics"]
    assert result["per_row"] == ref["per_row"]
    assert not list(tmp_path.glob("fitq_eval_*"))

    save = eval_multisuite.HiddenStateSpillStore.save

    def interrupted_save(store, key, *args, **kwargs):
        save(store, key, *args, **kwargs)
        assert tmp_path in store._meta[key][0].parents
        raise OSError("interrupted spill")

    monkeypatch.setattr(eval_multisuite.HiddenStateSpillStore, "save", interrupted_save)
    with pytest.raises(OSError, match="interrupted spill"):
        sharded(1)
    assert not list(tmp_path.glob("fitq_eval_*"))


def test_eval_multi_gpu_sharding_bit_exact_parity_single_and_dual_pass(tmp_path: Path, monkeypatch):
    """Bit-exact 2-shard == 1-shard parity across BOTH single-pass AND 2-pass (4K + 16K) evals,
    including overall metrics, quantiles, by_domain, domain_macro, by_sub_domain, by_position,
    per_row, trimmed_ids_sha256, teacher_noise_floor, eval-compare (0.0 delta), and zero temp-dir leaks."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import fitq.eval as fq_eval
    import fitq.eval_shards as fq_shards
    from fitq.eval import LONG_EVAL_SUB_DOMAINS, evaluate_checkpoint
    from fitq.eval_compare import compare_eval_reports
    from fitq.text.schema import CANONICAL_V4_SUB_DOMAINS

    orig_dir = tmp_path / "tiny_qwen3_shard"
    torch.manual_seed(321)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    orig_dir.mkdir()
    cfg.save_pretrained(orig_dir)
    (orig_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (orig_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
    sd = {k: v.detach().to(torch.float32).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(orig_dir / "model.safetensors"))

    q_p8 = tmp_path / "fitq_shard_p8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)

    # Run real worker subprocesses strictly on CPU (CUDA_VISIBLE_DEVICES="") so GPU hosts are never touched
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(fq_shards, "_default_worker_device_and_env", lambda gid: ("cpu", {"CUDA_VISIBLE_DEVICES": ""}))

    shard_tmp = tmp_path / "shard_scratch"
    shard_tmp.mkdir()
    tok = _ByteChatTok()

    def _assert_bit_exact_reports(r1: dict, r2: dict, *, check_pos: bool = False) -> None:
        assert r2["gpus"] == ["0", "1"]
        assert r1["tokens_evaluated"] == r2["tokens_evaluated"]
        assert r1["tensors_applied"] == r2["tensors_applied"]
        assert r1["a8_matrices"] == r2["a8_matrices"]
        assert r1["layers_evaluated"] == r2["layers_evaluated"]
        assert r1["in_sample_warning"] == r2["in_sample_warning"]
        assert r1["batch_size"] == r2["batch_size"]
        assert r1["text"]["trimmed_ids_sha256"] == r2["text"]["trimmed_ids_sha256"]
        assert r1["text"]["ids_sha256"] == r2["text"]["ids_sha256"]
        assert r1["text"]["rows"] == r2["text"]["rows"]
        assert r1["text"].get("passes") == r2["text"].get("passes")

        # Overall metrics: exact bit-for-bit equality (0.0 diff across mean, quantiles, max, top1/5, HC, PPL)
        assert r1["metrics"] == r2["metrics"]
        assert r1.get("by_domain") == r2.get("by_domain")
        assert r1.get("domain_macro") == r2.get("domain_macro")
        assert r1.get("by_sub_domain") == r2.get("by_sub_domain")
        assert r1.get("per_row") == r2.get("per_row")
        assert r1.get("teacher_noise_floor") == r2.get("teacher_noise_floor")
        if check_pos:
            assert "by_position" in r1 and r1["by_position"] == r2["by_position"]

        # fitq eval-compare accepts (1-shard, 2-shard) with exact 0.0 delta everywhere
        cmp = compare_eval_reports(r1, r2, base_label="1gpu", cand_label="2gpu", n_boot=100, seed=0)
        assert cmp["pooled"]["delta"] == 0.0
        assert cmp["pooled"]["delta_pct"] == 0.0
        assert cmp["macro"]["delta"] == 0.0
        assert cmp["macro"]["delta_pct"] == 0.0
        assert cmp["docs"]["improved"] == 0 and cmp["docs"]["regressed"] == 0 and cmp["docs"]["tied"] == cmp["doc_count"]
        if cmp.get("by_domain"):
            for dm in cmp["by_domain"].values():
                assert dm["pooled"]["delta"] == 0.0
        if cmp.get("by_sub_domain"):
            for sdm in cmp["by_sub_domain"].values():
                assert sdm["pooled"]["delta"] == 0.0

    # --- A. Single-pass multi-domain JSONL (bf16 + teacher_noise) ---
    single_jsonl = tmp_path / "single_eval.jsonl"
    s_recs = [
        {"category": "code", "sub_domain": "code_gen", "text": f"def f{i}(x): return x * {i + 2}  # " + ("py " * 14)}
        for i in range(4)
    ] + [
        {"category": "stem", "sub_domain": "stem_math", "text": f"Solve eq {i}: " + ("2x+3=7; " * 12)}
        for i in range(4)
    ]
    single_jsonl.write_text("\n".join(json.dumps(r) for r in s_recs) + "\n", encoding="utf-8")

    rep_1p_1s = evaluate_checkpoint(
        orig_dir, q_p8, [str(single_jsonl)], rows=8, seq_len=64, batch_size=2,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    rep_1p_2s = evaluate_checkpoint(
        orig_dir, q_p8, [str(single_jsonl)], rows=8, seq_len=64, batch_size=2,
        device="auto", gpus="0,1", dtype="bf16", tokenizer=tok,
        quiet=True, shard_tmp_dir=shard_tmp,
    )
    _assert_bit_exact_reports(rep_1p_1s, rep_1p_2s)
    assert list(shard_tmp.glob("fitq_eval_shards_*")) == []

    # --- B. Dual-pass 4K + 16K (all 7 domains, 21 sub-domains, long_agentic_swe under long_context) ---
    synth_v4 = tmp_path / "default_eval_shard_v4.jsonl"
    recs: list[dict] = []
    for dom, sds in CANONICAL_V4_SUB_DOMAINS.items():
        for sd_i, sd_name in enumerate(sds):
            for k in range(2):
                if sd_name == "long_agentic_swe":
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "sub_lang": ("python", "rust")[k],
                        "messages": [
                            {"role": "user", "content": f"SWE trace {k}: " + ("ctx_line_ab " * 150)},
                            {"role": "assistant", "content": f"Fix {k}: " + ("return ok\n" * 16)},
                        ],
                    })
                elif sd_name in LONG_EVAL_SUB_DOMAINS:
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "text": f"Long {sd_name} #{k}: " + (f"LONG{sd_i}{k}_" * 300),
                    })
                else:
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "text": f"Std {dom}/{sd_name} #{k}: " + (chr(65 + ((sd_i + k) % 20)) * 36),
                    })
    synth_v4.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    monkeypatch.setattr(fq_eval, "default_eval_source", lambda: str(synth_v4))
    monkeypatch.setattr(fq_eval, "DEFAULT_EVAL_ROWS", 12)
    monkeypatch.setattr(fq_eval, "DEFAULT_LONG_EVAL_ROWS", 4)

    rep_2p_1s = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], batch_size=2,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    rep_2p_2s = evaluate_checkpoint(
        orig_dir, q_p8, [str(synth_v4)], batch_size=2,
        device="auto", gpus="0,1", dtype="bf16", tokenizer=tok,
        quiet=True, shard_tmp_dir=shard_tmp,
    )
    assert rep_2p_2s["text"]["rows"] == 16
    assert rep_2p_2s["by_domain"]["long_context"]["doc_count"] == 4
    assert rep_2p_2s["by_domain"]["agentic"]["doc_count"] == 2
    assert rep_2p_2s["by_sub_domain"]["long_agentic_swe"]["domain"] == "long_context"
    _assert_bit_exact_reports(rep_2p_1s, rep_2p_2s, check_pos=True)
    assert list(shard_tmp.glob("fitq_eval_shards_*")) == []


def test_eval_multi_gpu_sharding_planted_faults_oom_and_zero_leak(tmp_path: Path, monkeypatch):
    """Planted-fault RED controls for --gpus validation, shard merge mismatches, Pass-2 OOM resilience,
    batch-aligned partitioning, stagger parsing, and zero temp-dir leaks on worker crash."""
    import numpy as np
    from fitq.eval import EvalError, build_parser
    from fitq.eval_shards import (
        EVAL_SHARD_FORMAT,
        OOM_PASS2_WARNING,
        compute_batch_aligned_ranges,
        load_shard_payload,
        merge_shard_payloads,
        parse_eval_gpus,
        parse_shard_spec,
        parse_stagger_seconds,
        resolve_single_gpu_device,
        run_sharded_eval,
        save_shard_payload,
    )

    # 1. CLI --gpus parsing + validation RED controls
    p = build_parser()
    assert p.parse_args(["--orig", "m", "--quant", "q", "--gpus", "0,1"]).gpus == "0,1"
    assert p.parse_args(["--orig", "m", "--quant", "q", "--gpus", "auto"]).gpus == "auto"

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert parse_eval_gpus(None) == []
    assert parse_eval_gpus("0,1") == ["0", "1"]
    assert parse_eval_gpus("2", device="cuda:2") == ["2"]
    assert resolve_single_gpu_device("2") == "cuda:2"

    for bad_spec, dev_arg, pat in (
        ("", "auto", "cannot be empty"),
        ("foo", "auto", "invalid GPU ID"),
        ("-1", "auto", "invalid GPU ID"),
        ("0,0", "auto", "duplicate GPU ID"),
        ("0,1", "cpu", "Cannot combine --gpus"),
        ("0", "cpu", "Cannot combine --gpus"),
        ("0,1", "cuda:0", "Cannot combine multi-GPU"),
        ("1", "cuda:0", "Conflicting --gpus"),
    ):
        with pytest.raises(EvalError, match=pat):
            parse_eval_gpus(bad_spec, device=dev_arg)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(EvalError, match="CUDA_VISIBLE_DEVICES is empty"):
        parse_eval_gpus("auto")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert parse_eval_gpus("auto") == ["2", "3"]
    assert parse_eval_gpus("0") == ["2"]
    assert resolve_single_gpu_device("2") == "cuda:0"
    assert resolve_single_gpu_device("3") == "cuda:1"
    with pytest.raises(EvalError, match="out of range"):
        parse_eval_gpus("2")

    # 2. Shard spec & stagger validation
    assert parse_shard_spec("0/2") == (0, 2)
    assert parse_shard_spec("1/2") == (1, 2)
    for bad_s in ("0", "2/2", "-1/2", "a/2", "0/0"):
        with pytest.raises(EvalError, match="Invalid --_shard"):
            parse_shard_spec(bad_s)

    monkeypatch.delenv("FITQ_SHARD_STAGGER_S", raising=False)
    assert parse_stagger_seconds() == 0.0
    monkeypatch.setenv("FITQ_SHARD_STAGGER_S", "0.25")
    assert parse_stagger_seconds() == pytest.approx(0.25)
    for bad_st in ("abc", "-0.5", "nan", "inf"):
        monkeypatch.setenv("FITQ_SHARD_STAGGER_S", bad_st)
        with pytest.raises(EvalError, match="FITQ_SHARD_STAGGER_S"):
            parse_stagger_seconds()
    monkeypatch.delenv("FITQ_SHARD_STAGGER_S", raising=False)

    # 3. Batch-aligned row partitioning invariants
    for n, m, bs in ((12, 2, 2), (7, 2, 2), (4, 4, 2), (4, 2, 4), (72, 4, 8), (340, 8, 8)):
        rngs = compute_batch_aligned_ranges(n, m, bs)
        assert len(rngs) == m
        covered: list[int] = []
        for a, b in rngs:
            assert 0 <= a <= b <= n
            if b < n and b > a:
                assert a % bs == 0 and b % bs == 0
            covered.extend(range(a, b))
        assert covered == list(range(n))

    # 4. Synthetic 2-shard payloads + planted merge faults + Pass-2 OOM resilience
    def _mk_shard(
        s_idx: int,
        *,
        r0: int,
        r1: int,
        p1_sha: str = "a" * 64,
        act: str = "a8",
        orig: str = "/m/orig",
        sig: str = "s" * 64,
        p2_status: str | None = None,
        bad_kl: float | None = None,
    ) -> tuple[dict, dict[str, np.ndarray]]:
        rows_l = list(range(r0, r1))
        n_tok = len(rows_l) * 3
        r_vec = np.repeat(np.asarray(rows_l, dtype=np.int32), 3)
        p_vec = np.tile(np.asarray([0, 1, 2], dtype=np.int32), len(rows_l))
        kl_v = np.full(n_tok, 0.05, dtype=np.float64)
        if bad_kl is not None:
            kl_v[0] = bad_kl
        arrs: dict[str, np.ndarray] = {
            "p1_row_idx": r_vec, "p1_pos_idx": p_vec,
            "p1_kl": kl_v, "p1_rev_kl": np.full(n_tok, 0.04, dtype=np.float64),
            "p1_top1": np.ones(n_tok, dtype=np.bool_), "p1_top5": np.ones(n_tok, dtype=np.bool_),
            "p1_hc_mask": np.ones(n_tok, dtype=np.bool_), "p1_hc_flip": np.zeros(n_tok, dtype=np.bool_),
            "p1_nll_o": np.full(n_tok, 1.5, dtype=np.float64), "p1_nll_q": np.full(n_tok, 1.55, dtype=np.float64),
            "p1_top1_prob": np.full(n_tok, 0.95, dtype=np.float32),
        }
        passes: dict = {
            "pass1": {
                "pass_name": "standard_4k" if p2_status is not None else None,
                "status": "ok", "total_rows": 4, "seq_len": 4, "eff_bs": 2,
                "trimmed_ids_sha256": p1_sha, "row_range": [r0, r1], "orig_row_indices": rows_l,
                "row_token_sha256": f"rsha_{s_idx}", "row_lengths": [4] * len(rows_l),
                "row_categories": None, "row_sub_domains": None, "row_sub_langs": None,
                "scored_tokens": n_tok, "noise_orig_indices": [], "noise_scored_tokens": 0,
            }
        }
        if p2_status is not None:
            passes["pass2"] = {
                "pass_name": "long_16k", "status": p2_status, "total_rows": 4, "seq_len": 4, "eff_bs": 2,
                "trimmed_ids_sha256": "b" * 64, "row_range": [r0, r1], "orig_row_indices": rows_l,
                "row_token_sha256": f"r2sha_{s_idx}", "row_lengths": [4] * len(rows_l),
                "row_categories": None, "row_sub_domains": None, "row_sub_langs": None,
                "scored_tokens": n_tok if p2_status == "ok" else 0, "noise_orig_indices": [], "noise_scored_tokens": 0,
            }
            if p2_status == "ok":
                for k_a, v_a in list(arrs.items()):
                    arrs["p2_" + k_a[3:]] = v_a.copy()
        meta = {
            "format": EVAL_SHARD_FORMAT, "shard_idx": s_idx, "num_shards": 2,
            "plan_signature": sig, "orig_model": orig, "quant_model": "/m/quant.fitq",
            "activation": act, "dtype": "bf16", "score_tokens_mode": "auto",
            "layers_evaluated": 2, "tensors_applied": 14, "a8_matrices": 10,
            "skipped_tables": [], "in_sample_warning": False, "warnings": [], "passes": passes,
        }
        return meta, arrs

    s0_p, s1_p = tmp_path / "s0.npz", tmp_path / "s1.npz"
    save_shard_payload(s0_p, *_mk_shard(0, r0=0, r1=2))
    save_shard_payload(s1_p, *_mk_shard(1, r0=2, r1=4))
    r1_ok, r2_ok, warns_ok, _, _ = merge_shard_payloads([s0_p, s1_p])
    assert r2_ok is None and warns_ok == [] and int(r1_ok["score_mask_np"].sum()) == 12

    # Missing shard
    with pytest.raises(EvalError, match="Missing eval shard"):
        merge_shard_payloads([s0_p, tmp_path / "nonexistent.npz"])
    # Wrong shard count
    with pytest.raises(EvalError, match="shard count mismatch"):
        merge_shard_payloads([s0_p])
    # Corrupt shard
    bad_f = tmp_path / "corrupt.npz"
    bad_f.write_bytes(b"not a zip file")
    with pytest.raises(EvalError, match="Failed to read eval shard"):
        load_shard_payload(bad_f)
    # Mismatched trimmed_ids_sha256
    s1_bad = tmp_path / "s1_bad.npz"
    save_shard_payload(s1_bad, *_mk_shard(1, r0=2, r1=4, p1_sha="f" * 64))
    with pytest.raises(EvalError, match="trimmed_ids_sha256 mismatch"):
        merge_shard_payloads([s0_p, s1_bad])
    # Mismatched activation
    save_shard_payload(s1_bad, *_mk_shard(1, r0=2, r1=4, act="a16"))
    with pytest.raises(EvalError, match="metadata mismatch on 'activation'"):
        merge_shard_payloads([s0_p, s1_bad])
    # Mismatched orig_model
    save_shard_payload(s1_bad, *_mk_shard(1, r0=2, r1=4, orig="/other/orig"))
    with pytest.raises(EvalError, match="metadata mismatch on 'orig_model'"):
        merge_shard_payloads([s0_p, s1_bad])
    # Non-finite KL in shard
    save_shard_payload(s1_bad, *_mk_shard(1, r0=2, r1=4, bad_kl=float("nan")))
    with pytest.raises(EvalError, match="non-finite values"):
        merge_shard_payloads([s0_p, s1_bad])
    # Overlapping row indices
    save_shard_payload(s1_bad, *_mk_shard(1, r0=1, r1=4))
    with pytest.raises(EvalError, match="Duplicate row index"):
        merge_shard_payloads([s0_p, s1_bad])

    # Pass 2 OOM in shard 1 -> clean Pass 1 intact + loud OOM warning
    s0_oom, s1_oom = tmp_path / "s0_oom.npz", tmp_path / "s1_oom.npz"
    save_shard_payload(s0_oom, *_mk_shard(0, r0=0, r1=2, p2_status="ok"))
    save_shard_payload(s1_oom, *_mk_shard(1, r0=2, r1=4, p2_status="oom"))
    r1_m, r2_m, warns_m, _, _ = merge_shard_payloads([s0_oom, s1_oom])
    assert r2_m is None
    assert int(r1_m["score_mask_np"].sum()) == 12
    assert OOM_PASS2_WARNING in warns_m

    # 5. Planted worker failure raises EvalError loudly AND leaves ZERO temp-dir leaks!
    fail_tmp = tmp_path / "fail_scratch"
    fail_tmp.mkdir()
    ids_dummy = torch.ones((4, 8), dtype=torch.int64)
    mask_dummy = torch.ones((4, 7), dtype=torch.bool)
    ti_dummy = {
        "rows": 4, "seq_len": 8, "sha256": "a" * 64, "ids_sha256": "b" * 64,
        "trimmed_ids_sha256": "b" * 64, "score_tokens_mode": "auto", "unpacked_single_doc": True,
        "row_lengths": [8, 8, 8, 8],
    }
    with pytest.raises(EvalError, match="failed with exit code"):
        run_sharded_eval(
            gpu_ids=["0", "1"],
            orig_dir=tmp_path / "missing_orig_dir",
            quant_path=tmp_path / "missing_quant.fitq",
            ids_1=ids_dummy, score_mask_1=mask_dummy, text_info_1=ti_dummy,
            ids_2=None, score_mask_2=None, text_info_2=None,
            dual_pass=False, batch_size=2, logit_chunk=64, activation="a8", dtype="fp32",
            model_settings=None, trust_remote_code=False,
            extract_row_lens_fn=lambda x, ti: [8] * int(x.shape[0]),
            quiet=True, shard_tmp_dir=fail_tmp,
            worker_device_env_fn=lambda gid: ("cpu", {"CUDA_VISIBLE_DEVICES": ""}),
        )
    assert list(fail_tmp.glob("fitq_eval_shards_*")) == []


@pytest.mark.parametrize("fault", ["padding", "length", "oversize", "negative", "fractional"])
def test_merge_rejects_invalid_row_lengths_and_padding_scores(fault):
    import numpy as np
    from fitq.eval_shards import EvalError, SCORED_ARRAY_SPECS, _reconstruct_pass_from_shards

    # Reordered rows, each scored at its last valid next-token prediction.
    plan = dict(total_rows=2, seq_len=5, eff_bs=1, trimmed_ids_sha256="abc", row_lengths=[3, 5])
    pm = dict(plan, status="ok", orig_row_indices=[1, 0], row_lengths=[5, 3], scored_tokens=2)
    meta = dict(passes={"pass1": pm}, tensors_applied=1, a8_matrices=0)
    arrays = {f"p1_{key}": np.ones(2, dtype=dt) for key, dt in SCORED_ARRAY_SPECS}
    arrays["p1_row_idx"] = np.array([1, 0])
    arrays["p1_pos_idx"] = np.array([3, 1])

    def merge(expected):
        return _reconstruct_pass_from_shards([(meta, arrays)], pass_key="pass1", prefix="p1", expected_pass=expected)

    for expected in (plan, None):
        result, oom = merge(expected)
        assert not oom and result["row_lens"] == [3, 5] and result["score_mask_np"].sum() == 2

    if fault == "padding":
        arrays["p1_pos_idx"][1] = 2  # within the padded width but predicts a pad token
        with pytest.raises(EvalError, match="token positions"):
            merge(None)
    else:
        pm["row_lengths"][1] = {"length": 4, "oversize": 6, "negative": -1, "fractional": 3.5}[fault]
        with pytest.raises(EvalError, match="row_lengths"):
            merge(plan if fault == "length" else None)


def test_eval_kl_mask_auto_vs_off_think_window_fallback_and_sharding(tmp_path: Path, monkeypatch):
    """Fix #3 contract: --kl-mask {auto,off} (default auto), </think>-aware windowing, zero-mask safe fallback,
    kl_mask_mode/kl_mask_summary reporting, planted prompt/assistant logit perturbation controls, and exact shard parity."""
    import numpy as np
    import fitq.eval_shards as fq_shards
    from fitq.eval import (
        EvalError,
        _compute_logit_tensors,
        _load_eval_tokens,
        _summarize_token_slice,
        build_parser,
        evaluate_checkpoint,
        format_eval_report,
    )
    from fitq.eval_compare import EvalCompareError, compare_eval_reports
    from fitq.eval_shards import merge_shard_payloads, save_shard_payload

    # 1. CLI parser exposes --score-tokens {auto,assistant,all} defaulting to auto and rejects removed --kl-mask
    p = build_parser()
    assert p.parse_args(["--orig", "m", "--quant", "q"]).score_tokens == "auto"
    assert p.parse_args(["--orig", "m", "--quant", "q", "--score-tokens", "all"]).score_tokens == "all"
    with pytest.raises(SystemExit):
        p.parse_args(["--orig", "m", "--quant", "q", "--kl-mask", "off"])

    orig_dir = tmp_path / "tiny_qwen3_km"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=107)
    q_p8 = tmp_path / "fitq_km_p8"
    _write_fitq_from_sd(q_p8, orig_dir, sd, quantize_linears=True)

    tok = _ByteChatTok()
    jsonl_p = tmp_path / "chat_raw.jsonl"
    recs = [
        {
            "category": "chat",
            "messages": [
                {"role": "system", "content": "SYS_PROMPT_" * 4},
                {"role": "user", "content": "USER_QUESTION_" * 4},
                {"role": "assistant", "content": "ASST_ANSWER_XYZ"},
            ],
        },
        {
            "category": "code",
            "text": "def compute(x): return x * 2 + 1\n" * 4,
        },
    ]
    jsonl_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    with pytest.raises(EvalError, match="Cannot combine --kl-mask off with --score-tokens assistant"):
        evaluate_checkpoint(
            orig_dir, q_p8, [str(jsonl_p)], rows=2, seq_len=128,
            score_tokens="assistant", kl_mask="off", device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
        )

    # 2. Planted perturbation control on synthetic chat doc:
    #    prompt-only perturbation -> 0.0 delta KL under --kl-mask auto, > 0.0 under --kl-mask off;
    #    assistant perturbation   -> > 0.0 under BOTH auto and off!
    ids_a, vm_a, sm_a, info_a = _load_eval_tokens(
        [str(jsonl_p)], orig_dir, max_rows=2, seq_len=256, kl_mask="auto", tokenizer=tok
    )
    ids_o, vm_o, sm_o, info_o = _load_eval_tokens(
        [str(jsonl_p)], orig_dir, max_rows=2, seq_len=256, kl_mask="off", tokenizer=tok
    )
    assert info_a["kl_mask_mode"] == "auto"
    assert info_o["kl_mask_mode"] == "off"
    assert torch.equal(ids_a, ids_o)
    assert torch.equal(sm_o, vm_o)
    assert int(sm_a.sum().item()) < int(sm_o.sum().item())
    assert info_a["kl_mask_summary"]["fallback_unmasked_rows"] == 0
    assert info_o["kl_mask_summary"]["scored_fraction"] == pytest.approx(1.0)

    n_r, s_l = ids_a.shape
    V = 256
    base_logits = torch.full((n_r, s_l - 1, V), -8.0, dtype=torch.float32)
    base_logits[:, :, 5] = 8.0
    tgts = ids_a[:, 1:]

    def _kl(q_logits: torch.Tensor, mask_2d: torch.Tensor) -> float:
        m_f = mask_2d.reshape(-1)
        kt, rkt, t1, t5, hm, hf, no, nq, ok = _compute_logit_tensors(
            base_logits.reshape(-1, V), q_logits.reshape(-1, V), tgts.reshape(-1), mask=m_f
        )
        assert bool(ok.item())
        return float(
            _summarize_token_slice(
                kt.numpy(), t1.numpy(), t5.numpy(), hm.numpy(), hf.numpy(), no.numpy(), nq.numpy(),
                rev_kl=rkt.numpy(), mask=m_f.numpy().astype(np.bool_),
            )["kl_mean"]
        )

    prompt_only = vm_a & (~sm_a)
    assert bool(prompt_only.any())
    q_prompt = base_logits.clone()
    q_prompt[prompt_only, 5] = -8.0
    q_prompt[prompt_only, 11] = 8.0
    assert _kl(q_prompt, sm_a) == pytest.approx(0.0, abs=1e-7)
    assert _kl(q_prompt, sm_o) > 0.5

    chat_r = info_a["row_categories"].index("chat")
    asst_pos = torch.nonzero(sm_a[chat_r], as_tuple=False).squeeze(-1)
    assert asst_pos.numel() > 0
    q_asst = base_logits.clone()
    q_asst[chat_r, int(asst_pos[0].item()), 5] = -8.0
    q_asst[chat_r, int(asst_pos[0].item()), 11] = 8.0
    assert _kl(q_asst, sm_a) > 0.05
    assert _kl(q_asst, sm_o) > 0.02

    # 3. Long-system-prompt windowing in eval_text under --kl-mask auto (shifts to cover assistant turn)
    #    while normal-prompt thinking docs stay anchored at token 0 (NEVER jumping mid-<think> past user prompt!)
    long_sys_jsonl = tmp_path / "long_sys_eval.jsonl"
    long_sys_rec = {
        "category": "chat",
        "messages": [
            {"role": "system", "content": "S" * 160},
            {"role": "user", "content": "Ask."},
            {"role": "assistant", "content": "LONG_SYS_ASSISTANT_ANSWER_1234567890"},
        ],
    }
    long_sys_jsonl.write_text(json.dumps(long_sys_rec) + "\n", encoding="utf-8")
    ids_ta, _, sm_ta, info_ta = _load_eval_tokens(
        [str(long_sys_jsonl)], orig_dir, max_rows=1, seq_len=128, kl_mask="auto", tokenizer=tok
    )
    ids_to, _, sm_to, info_to = _load_eval_tokens(
        [str(long_sys_jsonl)], orig_dir, max_rows=1, seq_len=128, kl_mask="off", tokenizer=tok
    )
    txt_ta = "".join(chr(int(x)) for x in ids_ta[0].tolist())
    txt_to = "".join(chr(int(x)) for x in ids_to[0].tolist())
    assert "LONG_SYS_ASSISTANT_ANSWER" in txt_ta
    assert "LONG_SYS_ASSISTANT_ANSWER" not in txt_to  # off keeps naive prefix slice
    assert info_ta["kl_mask_mode"] == "auto" and info_to["kl_mask_mode"] == "off"

    # Normal-prompt thinking doc MUST stay anchored at token 0 (keep user question intact!)
    think_jsonl = tmp_path / "normal_think_eval.jsonl"
    think_rec = {
        "category": "code",
        "messages": [
            {"role": "user", "content": "KEEP_THIS_QUESTION"},
            {"role": "assistant", "reasoning_content": "T" * 180, "content": "FINAL_CODE_OK_1234567890_DONE"},
        ],
    }
    think_jsonl.write_text(json.dumps(think_rec) + "\n", encoding="utf-8")
    ids_nt, _, _, _ = _load_eval_tokens(
        [str(think_jsonl)], orig_dir, max_rows=1, seq_len=128, kl_mask="auto", tokenizer=tok
    )
    txt_nt = "".join(chr(int(x)) for x in ids_nt[0].tolist())
    assert "KEEP_THIS_QUESTION" in txt_nt, "eval must never drop the user question to jump mid-<think>"

    # 4. Empty/unmatched chat row MUST stay all-False (0 scored tokens, never silently scoring prompt!)
    no_asst_jsonl = tmp_path / "zero_asst_win.jsonl"
    no_asst_rec = {
        "category": "chat",
        "messages": [
            {"role": "user", "content": "U" * 120},
            {"role": "assistant", "content": "A"},
        ],
    }
    no_asst_jsonl.write_text(json.dumps(no_asst_rec) + "\n", encoding="utf-8")
    monkeypatch.setattr("fitq.eval_text._find_assistant_token_spans", lambda *a, **kw: [])
    with pytest.warns(UserWarning, match="0 assistant tokens"), pytest.raises(EvalError, match="Zero scored tokens"):
        evaluate_checkpoint(
            orig_dir, q_p8, [str(no_asst_jsonl)], rows=1, seq_len=64, kl_mask="auto",
            device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
        )
    monkeypatch.undo()
    # Mixed batch (1 prompt-only chat row + 1 valid chat row): empty row contributes 0 scored tokens, no NaN!
    mixed_jsonl = tmp_path / "mixed_empty_chat.jsonl"
    prompt_only_rec = {"category": "chat", "messages": [{"role": "user", "content": "U" * 80}]}
    valid_chat_rec = {
        "category": "chat",
        "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "VALID_REPLY_12345678"}],
    }
    mixed_jsonl.write_text(
        json.dumps(prompt_only_rec) + "\n" + json.dumps(valid_chat_rec) + "\n", encoding="utf-8"
    )
    with pytest.warns(UserWarning, match="0 assistant tokens"):
        rep_mix = evaluate_checkpoint(
            orig_dir, q_p8, [str(mixed_jsonl)], rows=2, seq_len=64, kl_mask="auto",
            device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
        )
    assert rep_mix["kl_mask_mode"] == "auto"
    assert rep_mix["kl_mask_summary"]["empty_masked_rows"] == 1
    assert rep_mix["kl_mask_summary"]["fallback_unmasked_rows"] == 0
    assert rep_mix["metrics"]["doc_count"] == 1
    assert math.isfinite(rep_mix["metrics"]["kl_mean"])
    assert math.isfinite(rep_mix["metrics"]["rev_kl_mean"])

    # 5. End-to-end 1-GPU vs 2-GPU shard parity preserves kl_mask_mode & kl_mask_summary identically (0.0 delta)
    # Pin both parent and CPU worker subprocesses to 1 OpenMP/MKL thread so FP32 CPU GEMM reduction order is
    # bit-exact regardless of whether earlier tests in the pytest session called torch.set_num_threads().
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        fq_shards,
        "_default_worker_device_and_env",
        lambda gid: ("cpu", {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}),
    )
    shard_tmp = tmp_path / "km_shards"
    shard_tmp.mkdir()

    multi_jsonl = tmp_path / "multi_chat_raw.jsonl"
    m_recs = [
        {"category": "chat", "messages": [{"role": "user", "content": f"Prompt {i} " * 4}, {"role": "assistant", "content": f"Answer {i} " * 4}]}
        for i in range(4)
    ] + [
        {"category": "code", "text": f"def fn_{i}(x): return x + {i}\n" * 3}
        for i in range(4)
    ]
    multi_jsonl.write_text("\n".join(json.dumps(r) for r in m_recs) + "\n", encoding="utf-8")

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for km_mode in ("auto", "off"):
            r_1 = evaluate_checkpoint(
                orig_dir, q_p8, [str(multi_jsonl)], rows=8, seq_len=128, batch_size=2,
                kl_mask=km_mode, device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
            )
            r_2 = evaluate_checkpoint(
                orig_dir, q_p8, [str(multi_jsonl)], rows=8, seq_len=128, batch_size=2,
                kl_mask=km_mode, device="auto", gpus="0,1", dtype="fp32", tokenizer=tok,
                quiet=True, shard_tmp_dir=shard_tmp,
            )
            assert r_1["kl_mask_mode"] == r_2["kl_mask_mode"] == km_mode
            assert r_1["kl_mask_summary"] == r_2["kl_mask_summary"]
            assert r_1["metrics"] == r_2["metrics"]
            assert f"kl_mask={km_mode}" in format_eval_report(r_1)
            cmp = compare_eval_reports(r_1, r_2, n_boot=100, seed=0)
            assert cmp["pooled"]["delta"] == 0.0
            assert cmp["macro"]["delta"] == 0.0
    finally:
        torch.set_num_threads(prev_threads)

    # Planted control: eval-compare refuses auto vs off mismatch
    r_auto_cmp = evaluate_checkpoint(
        orig_dir, q_p8, [str(multi_jsonl)], rows=8, seq_len=128, batch_size=2,
        kl_mask="auto", device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    r_off_cmp = evaluate_checkpoint(
        orig_dir, q_p8, [str(multi_jsonl)], rows=8, seq_len=128, batch_size=2,
        kl_mask="off", device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    with pytest.raises(EvalCompareError):
        compare_eval_reports(r_auto_cmp, r_off_cmp)
    assert list(shard_tmp.glob("fitq_eval_shards_*")) == []


def test_eval_persists_oom_halved_batch_size_across_layers(tmp_path: Path, monkeypatch):
    """Once a pass halves batch_size on CUDA OOM, subsequent layers and quant reuse the halved batch_size."""
    from fitq.eval import evaluate_checkpoint

    orig_dir = tmp_path / "orig"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=19)
    q_dir = tmp_path / "quant_p8"
    _write_fitq_from_sd(q_dir, orig_dir, sd, quantize_linears=True)

    text_file = tmp_path / "sample.jsonl"
    recs = [{"category": "code", "text": f"def f{i}(x): return x + {i}\n" * 6} for i in range(6)]
    text_file.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    tok = _ByteChatTok()

    oom_count = {"n": 0}
    seen_bs: list[int] = []
    from fitq.convert.families.decoder import DecoderArch
    orig_run_layer = DecoderArch.run_layer

    def _oom_on_bs_gt_1(self, layer, layer_idx, x, ids, *args, **kwargs):
        seen_bs.append(int(x.shape[0]))
        if int(x.shape[0]) > 1:
            oom_count["n"] += 1
            raise torch.cuda.OutOfMemoryError("simulated OOM for batch_size > 1")
        return orig_run_layer(self, layer, layer_idx, x, ids, *args, **kwargs)

    monkeypatch.setattr(DecoderArch, "run_layer", _oom_on_bs_gt_1)

    rep_oom = evaluate_checkpoint(
        orig_dir, q_dir, [str(text_file)], rows=4, seq_len=64, batch_size=2,
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    # Without persistence, every layer x 2 (orig + quant) OOMs; with persistence, strictly 1 OOM on layer 0!
    assert oom_count["n"] == 1, f"expected exactly 1 OOM across all layers, got {oom_count['n']} (bs={seen_bs})"
    assert seen_bs[0] == 2
    assert len(seen_bs) > 4
    assert all(b == 1 for b in seen_bs[1:])

    # Bit-exact parity against clean batch_size=1 run with no OOM
    monkeypatch.setattr(DecoderArch, "run_layer", orig_run_layer)
    rep_ref = evaluate_checkpoint(
        orig_dir, q_dir, [str(text_file)], rows=4, seq_len=64, batch_size=1,
        device="cpu", dtype="fp32", tokenizer=tok, quiet=True,
    )
    assert rep_oom["metrics"] == rep_ref["metrics"]


def test_eval_default_batch_size_1_deterministic_zero_padding_noise(tmp_path: Path, monkeypatch):
    """Default batch_size=None resolves to 1 regardless of free VRAM, yielding bit-identical single-doc vs multi-doc results."""
    from fitq import eval as fq_eval
    from fitq.eval import _effective_batch_size, evaluate_checkpoint

    # 0. CLI has no --batch-size flag and rejects it loudly (prevents non-repeatable cross-GPU KL drift)
    p_eval = fq_eval.build_parser()
    assert "--batch-size" not in p_eval.format_help()
    with pytest.raises(SystemExit) as exc_bs:
        p_eval.parse_args(["orig", "quant", "--batch-size", "2"])
    assert exc_bs.value.code != 0

    # 1. _effective_batch_size(None, ...) ALWAYS resolves to 1 regardless of free VRAM or sequence length
    for free_b in (0, 1 << 30, 24 << 30, 64 << 30, 128 << 30):
        monkeypatch.setattr(fq_eval, "_free_vram_bytes", lambda _dev, fb=free_b: fb)
        for sl in (128, 512, 2048, 4096, 8192, 16384, 65536):
            assert _effective_batch_size(None, sl, device=torch.device("cpu")) == 1
    assert _effective_batch_size(4, 2048, device=torch.device("cpu")) == 4

    # 2. Single-document eval (batch_size=None) produces BIT-IDENTICAL metrics for doc A whether alone or with
    #    variable-length sibling documents (zero variable padding / batching rounding noise)
    orig_dir = tmp_path / "tiny_qwen3_det"
    sd, _ = _write_tiny_qwen3_ckpt(orig_dir, seed=71)
    q_dir = tmp_path / "fitq_det"
    _write_fitq_from_sd(q_dir, orig_dir, sd, quantize_linears=True)

    tok = _ByteChatTok()
    doc_a = {"category": "code", "text": "def alpha(x): return x * 2 + 1\n" * 2}
    doc_b = {"category": "chat", "text": "Longer sibling document with many extra characters. " * 4}
    doc_c = {"category": "stem", "text": "Short doc."}

    f_solo = tmp_path / "solo.jsonl"
    f_solo.write_text(json.dumps(doc_a) + "\n", encoding="utf-8")
    f_multi = tmp_path / "multi.jsonl"
    f_multi.write_text("\n".join(json.dumps(r) for r in (doc_a, doc_b, doc_c)) + "\n", encoding="utf-8")

    rep_solo = evaluate_checkpoint(
        orig_dir, q_dir, [str(f_solo)], rows=1, seq_len=128, batch_size=None,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    rep_multi = evaluate_checkpoint(
        orig_dir, q_dir, [str(f_multi)], rows=3, seq_len=128, batch_size=None,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    assert rep_solo["batch_size"] == 1
    assert rep_multi["batch_size"] == 1
    row_solo = rep_solo["per_row"][0]
    row_multi = next(r for r in rep_multi["per_row"] if r["domain"] == "code")
    for k in ("tokens", "seq_len", "kl_mean", "rev_kl"):
        assert row_solo[k] == row_multi[k], f"doc A mismatch on per_row[{k!r}]: solo={row_solo[k]} vs multi={row_multi[k]}"
    dom_code = rep_multi["by_domain"]["code"]
    assert rep_solo["tokens_evaluated"] == dom_code["tokens_evaluated"]
    for k in ("kl_mean", "rev_kl_mean", "ppl_orig", "ppl_quant", "top1_match", "top5_match"):
        assert rep_solo["metrics"][k] == dom_code[k], f"doc A mismatch on {k}: solo={rep_solo['metrics'][k]} vs multi={dom_code[k]}"


def test_eval_unfused_experts_parity_a8_a16_and_planted_controls(tmp_path: Path, monkeypatch):
    """Unfused FITQ 2.0 routed experts (gate_proj.weight / up_proj.weight / down_proj.weight) decode and
    evaluate bit-identically to fused (gate_up / down) under both A8 and A16, with planted RED controls."""
    from fitq.eval_weights import EvalError, _apply_hx_layer
    from fitq.format.container import write as write_fitq
    from fitq.format.header import HxFormatError
    from fitq.format.reader import read as open_fitq
    from fitq.format.records import Plain8Tensor, SignVector

    E, H, I = 2, 32, 16
    rot = 16
    g = torch.Generator().manual_seed(2026)

    in_neg_gu = torch.randint(0, 2, (H,), generator=g, dtype=torch.bool)
    in_neg_gu_alt = ~in_neg_gu
    in_neg_dn = torch.randint(0, 2, (I,), generator=g, dtype=torch.bool)

    def _mk_plain8(name: str, w: torch.Tensor, sign_in: str, rot_in: int) -> Plain8Tensor:
        s_row = (w.abs().amax(dim=-1) / 127.0).clamp_min(1e-6).to(torch.float32)
        q = torch.round(w / s_row.unsqueeze(-1)).clamp(-128, 127)
        u8 = (q.to(torch.int32) + 128).to(torch.uint8)
        return Plain8Tensor(
            name=name, layer=0, shape=tuple(w.shape), u8=u8, s_row=s_row,
            sign_in=sign_in, rot_in=rot_in, out_neg=None, rot_out=1, role="expert",
        )

    w_gates = [torch.randn((I, H), generator=g) for _ in range(E)]
    w_ups = [torch.randn((I, H), generator=g) for _ in range(E)]
    w_dns = [torch.randn((H, I), generator=g) for _ in range(E)]

    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "a8_block_size": 16,
        "names": {
            "layers": "model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
        "model": {"model_type": "qwen4_moe", "config_sha256": "0" * 64},
    }

    sv_gu = SignVector(key="L0.in.experts.gu", neg=in_neg_gu, block=rot)
    sv_gu_alt = SignVector(key="L0.in.experts.gu_alt", neg=in_neg_gu_alt, block=rot)
    sv_dn = SignVector(key="L0.in.experts.dn", neg=in_neg_dn, block=rot)

    fused_recs: list = [sv_gu, sv_dn]
    unfused_recs: list = [sv_gu, sv_dn]
    mismatch_recs: list = [sv_gu, sv_gu_alt, sv_dn]
    for e in range(E):
        w_gu = torch.cat([w_gates[e], w_ups[e]], dim=0)
        fused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.gate_up", w_gu, sv_gu.key, rot))
        fused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.down", w_dns[e], sv_dn.key, rot))

        unfused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.gate_proj.weight", w_gates[e], sv_gu.key, rot))
        unfused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.up_proj.weight", w_ups[e], sv_gu.key, rot))
        unfused_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.down_proj.weight", w_dns[e], sv_dn.key, rot))

        mismatch_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.gate_proj.weight", w_gates[e], sv_gu.key, rot))
        mismatch_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.up_proj.weight", w_ups[e], sv_gu_alt.key, rot))
        mismatch_recs.append(_mk_plain8(f"model.layers.0.mlp.experts.{e}.down_proj.weight", w_dns[e], sv_dn.key, rot))

    d_fused = tmp_path / "fused"
    d_unfused = tmp_path / "unfused"
    d_mismatch = tmp_path / "mismatch"
    write_fitq(d_fused, fused_recs, meta)
    write_fitq(d_unfused, unfused_recs, meta)
    write_fitq(d_mismatch, mismatch_recs, meta)

    class _FakeExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = E
            self.act_fn = torch.nn.SiLU()
            self.gate_up_proj = torch.nn.Parameter(torch.zeros(E, 2 * I, H, dtype=torch.bfloat16))
            self.down_proj = torch.nn.Parameter(torch.zeros(E, H, I, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for e in range(E):
                gu = torch.nn.functional.linear(x, self.gate_up_proj[e])
                g_p, u_p = gu.chunk(2, dim=-1)
                h = torch.nn.functional.silu(g_p) * u_p
                out = out + top_k_weights[:, e : e + 1] * torch.nn.functional.linear(h, self.down_proj[e])
            return out

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _FakeExperts()

    class _FakeArch:
        dev = torch.device("cpu")
        def experts(self, layer): return layer.experts
        def transpose_names(self, layer_idx): return set()
        def local_renames(self, layer_idx): return {}

    x_in = torch.randn((4, H), generator=g, dtype=torch.bfloat16)
    tk_idx = torch.tensor([[0, 1]] * 4, dtype=torch.long)
    tk_w = torch.full((4, 2), 0.5, dtype=torch.bfloat16)

    with open_fitq(d_fused) as hxf, open_fitq(d_unfused) as hxu:
        # 1. HxFile.experts() and input_rotation() bit-exact parity
        ef, eu = hxf.experts(0), hxu.experts(0)
        assert ef is not None and eu is not None
        assert torch.equal(ef["gate_up_proj"], eu["gate_up_proj"])
        assert torch.equal(ef["down_proj"], eu["down_proj"])
        rf_s, rf_b = hxf.input_rotation(0, "mlp.experts.0.gate_up")
        ru_s, ru_b = hxu.input_rotation(0, "mlp.experts.0.gate_up")
        assert rf_b == ru_b and torch.equal(rf_s, ru_s)

        # 2. _apply_hx_layer bit-exact parity under BOTH A16 and A8
        for act_mode in ("a16", "a8"):
            lf, lu = _FakeLayer(), _FakeLayer()
            af = _FakeArch()
            nf, bf = _apply_hx_layer(af, lf, 0, hxf, {}, activation=act_mode)
            nu, bu = _apply_hx_layer(af, lu, 0, hxu, {}, activation=act_mode)
            assert nf == 2 * E and nu == 3 * E
            assert bf == bu
            assert torch.equal(lf.experts.gate_up_proj, lu.experts.gate_up_proj)
            assert torch.equal(lf.experts.down_proj, lu.experts.down_proj)
            yf = lf.experts(x_in, tk_idx, tk_w)
            yu = lu.experts(x_in, tk_idx, tk_w)
            assert torch.equal(yf, yu), f"unfused vs fused output mismatch under {act_mode}"

    # 3. Planted-fault control A: mismatched gate/up sign_in MUST refuse under A8, and pass under A16
    with open_fitq(d_mismatch) as hxm:
        with pytest.raises(EvalError, match="mismatched input rotation"):
            _apply_hx_layer(_FakeArch(), _FakeLayer(), 0, hxm, {}, activation="a8")
        lm_a16 = _FakeLayer()
        nm, bm = _apply_hx_layer(_FakeArch(), lm_a16, 0, hxm, {}, activation="a16")
        assert nm == 3 * E and bm == 0

    # 4. Planted-fault control B: duplicate projection mapping on same expert MUST refuse on write and on open
    dup_recs = list(unfused_recs) + [_mk_plain8("model.layers.0.mlp.experts.0.gate", w_gates[0], sv_gu.key, rot)]
    d_dup = tmp_path / "dup"
    with pytest.raises(HxFormatError, match="both map to expert 0.gate"):
        write_fitq(d_dup, dup_recs, meta)
    # Bypass writer checks so a malformed on-disk checkpoint is also verified to refuse on open
    monkeypatch.setattr("fitq.format.header._check_expert_record_sets", lambda *a, **k: None)
    monkeypatch.setattr("fitq.format.header.check_ragged_experts", lambda *a, **k: {})
    write_fitq(d_dup, dup_recs, meta)
    monkeypatch.undo()
    with pytest.raises(HxFormatError, match="both map to expert 0.gate"):
        open_fitq(d_dup)
