# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests, bit-exact parity proofs, and planted-fault RED controls for multi-suite single-pass ``fitq eval``."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from fitq import eval as fq_eval
from fitq import eval_multisuite as fq_ms
from fitq import eval_shards as fq_shards
from fitq.eval_compare import compare_eval_reports
from fitq.eval_text import EvalError
from tests.test_eval import _ByteChatTok, _write_fitq_from_sd


def _make_tiny_qwen3_pair(tmp_path: Path, *, seed: int = 404) -> tuple[Path, Path]:
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    orig_dir = tmp_path / "tiny_qwen3_ms"
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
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

    quant_dir = tmp_path / "fitq_ms_p8"
    _write_fitq_from_sd(quant_dir, orig_dir, sd, quantize_linears=True)
    return orig_dir, quant_dir


def _make_three_diverse_suites(tmp_path: Path) -> dict[str, Path]:
    # Suite 1: multi-domain chat + code (triggers assistant KL masking + domain breakdown + varying lengths)
    s_chat = tmp_path / "suite_chat_code.jsonl"
    chat_recs = [
        {
            "category": "chat",
            "sub_domain": "chat_multi",
            "messages": [
                {"role": "user", "content": f"User prompt {i}: explain step {i} concisely."},
                {"role": "assistant", "content": f"Assistant reply {i}: " + (f"step_{i}_ok " * (4 + i))},
            ],
        }
        for i in range(4)
    ] + [
        {
            "category": "code",
            "sub_domain": "code_gen",
            "text": f"def helper_{i}(x):\n    return (x + {i}) * 3  # " + ("py " * (6 + i)),
        }
        for i in range(4)
    ]
    s_chat.write_text("\n".join(json.dumps(r) for r in chat_recs) + "\n", encoding="utf-8")

    # Suite 2: shorter raw prose / wiki style with different sequence lengths and sub-domains
    s_wiki = tmp_path / "suite_wiki.jsonl"
    wiki_recs = [
        {
            "category": "raw_anchor",
            "sub_domain": "raw_wiki",
            "text": f"Encyclopedia entry {i}: " + (f"fact{i}_value " * (5 + 2 * i)),
        }
        for i in range(6)
    ]
    s_wiki.write_text("\n".join(json.dumps(r) for r in wiki_recs) + "\n", encoding="utf-8")

    # Suite 3: pre-packed .pt token tensor (tests different input modality, kl_mask fallback, and warning isolation)
    s_pt = tmp_path / "suite_canary.pt"
    gen = torch.Generator().manual_seed(77)
    torch.save(torch.randint(32, 120, (4, 36), generator=gen, dtype=torch.int64), s_pt)

    return {"personal": s_chat, "wiki": s_wiki, "canary": s_pt}


def _assert_zero_bit_parity(rep_single: dict, rep_multi: dict, *, expect_gpus: list[str] | None = None) -> None:
    if expect_gpus is not None:
        assert rep_multi.get("gpus") == expect_gpus
    for key in (
        "format",
        "orig_model",
        "quant_model",
        "dtype",
        "activation_route",
        "a8_matrices",
        "a8_block_size",
        "batch_size",
        "score_tokens_mode",
        "kl_mask_mode",
        "kl_mask_summary",
        "unpacked_single_doc",
        "scored_tokens",
        "total_valid_tokens",
        "in_sample_warning",
        "layers_evaluated",
        "tensors_applied",
        "tokens_evaluated",
        "warnings",
        "text",
        "metrics",
        "by_domain",
        "domain_macro",
        "by_sub_domain",
        "by_position",
        "diagnostics",
        "per_row",
    ):
        assert rep_multi.get(key) == rep_single.get(key), f"Bit-exact mismatch on report[{key!r}]"

    cmp = compare_eval_reports(rep_single, rep_multi, base_label="single", cand_label="multi", n_boot=100, seed=0)
    assert cmp["pooled"]["delta"] == 0.0
    assert cmp["pooled"]["delta_pct"] == 0.0
    assert cmp["macro"]["delta"] == 0.0
    assert cmp["macro"]["delta_pct"] == 0.0
    assert cmp["docs"]["improved"] == 0 and cmp["docs"]["regressed"] == 0 and cmp["docs"]["tied"] == cmp["doc_count"]


def test_multisuite_bit_exact_parity_single_layer_walk_and_planted_fault(tmp_path: Path, monkeypatch):
    """3 diverse suites evaluated in ONE shared pass match separate runs bit-for-bit, load each layer 1x,
    and planted corruption in 1 suite alters ONLY that suite while failing parity."""
    orig_dir, quant_dir = _make_tiny_qwen3_pair(tmp_path)
    suites = _make_three_diverse_suites(tmp_path)
    tok = _ByteChatTok()

    # Spy on layer builds (BF16 loads) and _apply_hx_layer (FITQ decodes)
    from fitq.convert.families.base import FamilyAdapter

    build_calls: list[int] = []
    apply_calls: list[int] = []
    table_ctx_calls: list[int] = []
    real_build = FamilyAdapter.build_layer
    real_apply = fq_eval._apply_hx_layer
    real_orig_tables = fq_eval._original_tables

    def _spy_build(self, l, raw=None, **kw):
        build_calls.append(int(l))
        return real_build(self, l, raw=raw, **kw)

    def _spy_apply(*args, **kwargs):
        apply_calls.append(int(args[2]))
        return real_apply(*args, **kwargs)

    def _spy_orig_tables(arch, layer, ids, default):
        table_ctx_calls.append(int(layer))
        return real_orig_tables(arch, layer, ids, default)

    monkeypatch.setattr(FamilyAdapter, "build_layer", _spy_build)
    monkeypatch.setattr(fq_eval, "_apply_hx_layer", _spy_apply)
    monkeypatch.setattr(fq_eval, "_original_tables", _spy_orig_tables)

    # 1. Baseline: 3 separate single-suite runs (loads 3 layers x 3 suites = 9 layer builds & 9 FITQ applies)
    single_reports: dict[str, dict] = {}
    for name, src in suites.items():
        single_reports[name] = fq_eval.evaluate_checkpoint(
            orig_dir, quant_dir, [str(src)],
            rows=8, seq_len=80, batch_size=1, activation="a8",
            device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        )
    assert build_calls == [0, 1, 2, 0, 1, 2, 0, 1, 2], f"Expected 3x layer loads for 3 separate runs, got {build_calls}"
    assert apply_calls == [0, 1, 2, 0, 1, 2, 0, 1, 2], f"Expected 3x FITQ applies for 3 separate runs, got {apply_calls}"
    assert table_ctx_calls == [0, 1, 2, 0, 1, 2, 0, 1, 2]

    # 2. Multi-suite single-pass run (MUST load each layer strictly 1x across all 3 suites!)
    build_calls.clear()
    apply_calls.clear()
    table_ctx_calls.clear()
    ms_rep = fq_eval.evaluate_suites(
        orig_dir, quant_dir,
        [f"{k}={v}" for k, v in suites.items()],
        rows=8, seq_len=80, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    assert ms_rep["format"] == fq_ms.MULTISUITE_REPORT_FORMAT
    assert ms_rep["suite_names"] == ["personal", "wiki", "canary"]
    assert ms_rep["suite_count"] == 3
    assert build_calls == [0, 1, 2], f"Expected 1x layer load per layer in multi-suite pass, got {build_calls}"
    assert apply_calls == [0, 1, 2], f"Expected 1x FITQ apply per layer in multi-suite pass, got {apply_calls}"
    assert table_ctx_calls == [0, 1, 2], f"Expected 1x host-table ctx per layer in multi-suite pass, got {table_ctx_calls}"

    for name in suites:
        _assert_zero_bit_parity(single_reports[name], ms_rep["suites"][name])

    # Confirm warning isolation: only 'canary' (.pt) carries pre-packed warning; chat/wiki do not
    assert any("pre-packed token tensor" in w for w in ms_rep["suites"]["canary"].get("warnings") or ())
    assert not any("pre-packed token tensor" in w for w in ms_rep["suites"]["personal"].get("warnings") or ())
    assert not any("pre-packed token tensor" in w for w in ms_rep["suites"]["wiki"].get("warnings") or ())

    # 3. Planted-fault RED control: corrupt ONLY 'wiki' suite -> 'wiki' fails parity, 'personal' & 'canary' stay 0-bit exact
    corrupt_wiki = tmp_path / "suite_wiki_corrupt.jsonl"
    bad_recs = [
        {"category": "raw_anchor", "sub_domain": "raw_wiki", "text": f"CORRUPTED_TEXT_{i}: " + ("zzz999 " * (8 + i))}
        for i in range(6)
    ]
    corrupt_wiki.write_text("\n".join(json.dumps(r) for r in bad_recs) + "\n", encoding="utf-8")

    ms_bad = fq_eval.evaluate_suites(
        orig_dir, quant_dir,
        {"personal": str(suites["personal"]), "wiki": str(corrupt_wiki), "canary": str(suites["canary"])},
        rows=8, seq_len=80, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    _assert_zero_bit_parity(single_reports["personal"], ms_bad["suites"]["personal"])
    _assert_zero_bit_parity(single_reports["canary"], ms_bad["suites"]["canary"])
    with pytest.raises(AssertionError, match="Bit-exact mismatch"):
        _assert_zero_bit_parity(single_reports["wiki"], ms_bad["suites"]["wiki"])
    assert ms_bad["suites"]["wiki"]["metrics"]["kl_mean"] != single_reports["wiki"]["metrics"]["kl_mean"]


def test_multisuite_dual_pass_and_hidden_spill_ram_budget_bit_exact(tmp_path: Path, monkeypatch):
    """Dual-pass bundled suite + custom suite under tight max_host_ram_bytes forces disk spill,
    achieves 0-bit exact parity vs unspilled separate runs, and leaks 0 spill files."""
    from fitq.text.schema import CANONICAL_V4_SUB_DOMAINS

    orig_dir, quant_dir = _make_tiny_qwen3_pair(tmp_path, seed=515)
    tok = _ByteChatTok()

    # Build a synthetic bundled v4 eval set with both short and long sub-domains
    synth_v4 = tmp_path / "default_eval_ms_v4.jsonl"
    recs: list[dict] = []
    for dom, sds in CANONICAL_V4_SUB_DOMAINS.items():
        for sd_i, sd_name in enumerate(sds):
            for k in range(2):
                if sd_name in fq_eval.LONG_EVAL_SUB_DOMAINS:
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "text": f"Long {sd_name} #{k}: " + (f"L{sd_i}{k}_" * 160),
                    })
                else:
                    recs.append({
                        "category": dom,
                        "sub_domain": sd_name,
                        "text": f"Std {dom}/{sd_name} #{k}: " + (chr(65 + ((sd_i + k) % 20)) * 28),
                    })
    synth_v4.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    extra_jsonl = tmp_path / "extra_suite.jsonl"
    extra_recs = [
        {
            "category": "code",
            "sub_domain": "code_debug",
            "messages": [
                {"role": "user", "content": f"Fix bug {i} in loop."},
                {"role": "assistant", "content": f"Fixed bug {i}: use index {i + 1} cleanly."},
            ],
        }
        for i in range(4)
    ]
    extra_jsonl.write_text("\n".join(json.dumps(r) for r in extra_recs) + "\n", encoding="utf-8")

    monkeypatch.setattr(fq_eval, "default_eval_source", lambda: str(synth_v4))
    monkeypatch.setattr(fq_eval, "DEFAULT_EVAL_ROWS", 12)
    monkeypatch.setattr(fq_eval, "DEFAULT_LONG_EVAL_ROWS", 4)

    ref_default = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(synth_v4)], batch_size=1,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    ref_extra = fq_eval.evaluate_checkpoint(
        orig_dir, quant_dir, [str(extra_jsonl)], batch_size=1,
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
    )
    assert len(ref_default["text"].get("passes") or ()) == 2

    spill_scratch = tmp_path / "spill_scratch"
    spill_scratch.mkdir()
    spill_stats: dict[str, int] = {}

    # Tight max_host_ram_bytes=1 forces all 3 passes (default:4K, default:16K, extra) to spill cleanly!
    ms_spilled = fq_eval.evaluate_suites(
        orig_dir, quant_dir,
        ["default_eval=default", f"extra={extra_jsonl}"],
        batch_size=1, device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        max_host_ram_bytes=1,
        shard_tmp_dir=spill_scratch,
        spill_stats_out=spill_stats,
    )
    assert spill_stats["spilled_passes"] == 3
    assert spill_stats["spill_writes"] > 0 and spill_stats["spill_reads"] > 0
    assert spill_stats["bytes_written"] > 0
    assert list(spill_scratch.glob("fitq_eval_spill_*")) == [], "Spill temp directory leaked!"

    _assert_zero_bit_parity(ref_default, ms_spilled["suites"]["default_eval"])
    _assert_zero_bit_parity(ref_extra, ms_spilled["suites"]["extra"])


def test_multisuite_sharded_2gpu_bit_exact_parity_and_zero_leak(tmp_path: Path, monkeypatch):
    """2-shard multi-suite eval matches both 1-device multi-suite AND separate single-suite runs bit-for-bit."""
    orig_dir, quant_dir = _make_tiny_qwen3_pair(tmp_path, seed=616)
    suites = _make_three_diverse_suites(tmp_path)
    tok = _ByteChatTok()

    # Run CPU shard workers with pinned 1-thread BLAS/OMP so CPU FP32/BF16 GEMM reduction order is bit-exact
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        fq_shards,
        "_default_worker_device_and_env",
        lambda gid: ("cpu", {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}),
    )

    shard_tmp = tmp_path / "ms_shard_scratch"
    shard_tmp.mkdir()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ms_1dev = fq_eval.evaluate_suites(
            orig_dir, quant_dir,
            [f"{k}={v}" for k, v in suites.items()],
            rows=8, seq_len=80, batch_size=1, activation="a8",
            device="cpu", dtype="bf16", tokenizer=tok, quiet=True,
        )
        ms_2sh = fq_eval.evaluate_suites(
            orig_dir, quant_dir,
            [f"{k}={v}" for k, v in suites.items()],
            rows=8, seq_len=80, batch_size=1, activation="a8",
            device="auto", gpus="0,1", dtype="bf16", tokenizer=tok,
            quiet=True, shard_tmp_dir=shard_tmp,
        )
    finally:
        torch.set_num_threads(prev_threads)

    assert ms_2sh["gpus"] == ["0", "1"]
    assert list(shard_tmp.glob("fitq_eval_ms_shards_*")) == [], "Sharded multi-suite temp dir leaked!"
    for name in suites:
        _assert_zero_bit_parity(ms_1dev["suites"][name], ms_2sh["suites"][name], expect_gpus=["0", "1"])


def test_multisuite_cli_and_refusal_guards(tmp_path: Path, capsys):
    """CLI --suite + --out-dir + --out + --json work end-to-end; duplicate names, missing paths,
    and conflicting flags are refused cleanly with exit code 2 / EvalError."""
    orig_dir, quant_dir = _make_tiny_qwen3_pair(tmp_path, seed=717)
    gen = torch.Generator().manual_seed(99)
    pt_a = tmp_path / "suite_a.pt"
    pt_b = tmp_path / "suite_b.pt"
    torch.save(torch.randint(10, 200, (4, 24), generator=gen, dtype=torch.int64), pt_a)
    torch.save(torch.randint(10, 200, (4, 32), generator=gen, dtype=torch.int64), pt_b)

    # 1. parse_suite_specs refusal guards
    with pytest.raises(EvalError, match="At least one suite"):
        fq_ms.parse_suite_specs([])
    with pytest.raises(EvalError, match="expected 'NAME=SRC'"):
        fq_ms.parse_suite_specs([str(pt_a)])
    with pytest.raises(EvalError, match="Duplicate suite name"):
        fq_ms.parse_suite_specs([f"dup={pt_a}", f"dup={pt_b}"])
    with pytest.raises(EvalError, match="source path not found"):
        fq_ms.parse_suite_specs([f"missing={tmp_path / 'does_not_exist.jsonl'}"])
    for bad_name in ("", "../escape", "a/b", "bad name"):
        with pytest.raises(EvalError, match="Invalid suite name"):
            fq_ms.parse_suite_specs([f"{bad_name}={pt_a}"])

    # 2. CLI refusal guards (exit code 2)
    rc_dup = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--suite", f"s1={pt_a}", "--suite", f"s1={pt_b}",
        "--device", "cpu", "--dtype", "fp32",
    ])
    assert rc_dup == 2
    assert "Duplicate suite name" in capsys.readouterr().err

    rc_miss = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--suite", f"s1={tmp_path / 'nope.pt'}",
        "--device", "cpu", "--dtype", "fp32",
    ])
    assert rc_miss == 2
    assert "source path not found" in capsys.readouterr().err

    rc_mix = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--eval-set", str(pt_a), "--suite", f"s2={pt_b}",
        "--device", "cpu", "--dtype", "fp32",
    ])
    assert rc_mix == 2
    assert "Cannot combine --suite with --eval-set" in capsys.readouterr().err

    rc_od = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--eval-set", str(pt_a), "--out-dir", str(tmp_path / "bad_out"),
        "--device", "cpu", "--dtype", "fp32",
    ])
    assert rc_od == 2
    assert "--out-dir can only be used together with --suite" in capsys.readouterr().err

    rc_ram = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--suite", f"s1={pt_a}", "--max-host-ram", "not_a_size",
        "--device", "cpu", "--dtype", "fp32",
    ])
    assert rc_ram == 2
    assert "--max-host-ram" in capsys.readouterr().err

    # 3. End-to-end CLI multi-suite run writing per-suite JSONs (--out-dir) + combined JSON (-o) + formatted summary
    out_dir = tmp_path / "suite_reports"
    summary_json = tmp_path / "summary.json"
    rc_ok = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--suite", f"alpha={pt_a}",
        "--suite", f"beta={pt_b}",
        "--out-dir", str(out_dir),
        "--out", str(summary_json),
        "--max-host-ram", "1G",
        "--device", "cpu", "--dtype", "fp32",
    ])
    assert rc_ok == 0
    stdout_txt = capsys.readouterr().out
    assert "FITQ Multi-Suite Single-Pass Summary" in stdout_txt
    assert ">>> Suite: alpha" in stdout_txt and ">>> Suite: beta" in stdout_txt

    alpha_file = out_dir / "alpha.json"
    beta_file = out_dir / "beta.json"
    assert alpha_file.is_file() and beta_file.is_file() and summary_json.is_file()
    alpha_rep = json.loads(alpha_file.read_text(encoding="utf-8"))
    beta_rep = json.loads(beta_file.read_text(encoding="utf-8"))
    sum_rep = json.loads(summary_json.read_text(encoding="utf-8"))
    assert alpha_rep["format"] == "fitq-eval/1" and beta_rep["format"] == "fitq-eval/1"
    assert sum_rep["format"] == fq_ms.MULTISUITE_REPORT_FORMAT
    assert sum_rep["suites"]["alpha"] == alpha_rep
    assert sum_rep["suites"]["beta"] == beta_rep

    # Compare CLI per-suite JSON against separate single-suite CLI run (0-bit exact!)
    single_a_json = tmp_path / "single_a.json"
    rc_single = fq_eval.main([
        str(orig_dir), str(quant_dir),
        "--eval-set", str(pt_a),
        "--out", str(single_a_json),
        "--json",
        "--device", "cpu", "--dtype", "fp32",
    ])
    assert rc_single == 0
    capsys.readouterr()
    single_a_rep = json.loads(single_a_json.read_text(encoding="utf-8"))
    _assert_zero_bit_parity(single_a_rep, alpha_rep)


def test_hidden_state_spill_store_bit_exact_bf16_and_ragged(tmp_path: Path):
    """HiddenStateSpillStore round-trips bf16 and fp32 ragged tensors bit-exactly and cleans up."""
    torch.manual_seed(1234)
    row_lens = [5, 11, 3, 16]
    store = fq_ms.HiddenStateSpillStore(base_dir=tmp_path)
    try:
        for dt in (torch.bfloat16, torch.float32):
            for bs in (1, 2):
                x = torch.zeros((4, 16, 24), dtype=dt)
                for r, ln in enumerate(row_lens):
                    x[r, :ln] = torch.randn((ln, 24), dtype=dt)
                key = f"k_{dt}_{bs}"
                store.save(key, x, row_lens=row_lens, eff_bs=bs)
                got = store.load(key, row_lens=row_lens)
                assert got.dtype == dt and tuple(got.shape) == (4, 16, 24)
                for r, ln in enumerate(row_lens):
                    assert torch.equal(
                        got[r, :ln].reshape(-1).view(torch.uint8),
                        x[r, :ln].reshape(-1).view(torch.uint8),
                    )
                store.drop(key)
        assert store.stats()["spill_writes"] == 4
        assert store.stats()["spill_reads"] == 4
    finally:
        store.close()
    assert list(tmp_path.glob("fitq_eval_spill_*")) == []

