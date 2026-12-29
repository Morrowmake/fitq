# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for Issue #147 PR 1: multi-host sharded fitq eval (--shard K/M --shard-dir DIR)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

import pytest

from fitq import eval as fq_eval
from fitq.eval_multisuite import (
    MULTISUITE_REPORT_FORMAT,
    evaluate_suites,
    evaluate_suites_multihost,
)
from fitq.eval_text import EvalError
from tests.test_eval import _ByteChatTok
from tests.test_eval_multisuite import _make_three_diverse_suites, _make_tiny_qwen3_pair


def _metrics_sha256(report: dict) -> str:
    payload = {name: rep["metrics"] for name, rep in sorted(report["suites"].items())}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def test_multihost_eval_bit_exact_sha256_parity_with_different_orig_symlink(tmp_path: Path):
    """2-host eval (with different host symlink paths for orig_model) matches 1-host bit-for-bit by SHA-256."""
    orig, quant = _make_tiny_qwen3_pair(tmp_path)
    suites_map = _make_three_diverse_suites(tmp_path)
    tok = _ByteChatTok()

    orig_alias = tmp_path / "orig_host1_symlink"
    orig_alias.mkdir()
    for p in orig.iterdir():
        (orig_alias / p.name).symlink_to(p)

    suites = {k: str(v) for k, v in suites_map.items()}
    ref = evaluate_suites(
        orig, quant, suites,
        seq_len=64, no_long=True, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True, ref_cache="off",
    )

    shard_dir = tmp_path / "shared_eval_shards"
    errors: list[BaseException] = []
    worker_out: list[object] = []

    def _run_worker():
        try:
            res = evaluate_suites_multihost(
                orig_alias, quant, None,
                shard_spec="1/2", shard_dir=shard_dir,
                activation="a8", device="cpu", dtype="bf16",
                tokenizer=tok, quiet=True, ref_cache="off", poll_interval_s=0.05,
            )
            worker_out.append(res)
        except BaseException as exc:
            errors.append(exc)

    th = threading.Thread(target=_run_worker, daemon=True)
    th.start()

    lead = evaluate_suites_multihost(
        orig, quant, suites,
        shard_spec="0/2", shard_dir=shard_dir,
        seq_len=64, no_long=True, batch_size=1, activation="a8",
        device="cpu", dtype="bf16", tokenizer=tok, quiet=True, ref_cache="off", poll_interval_s=0.05,
    )
    th.join(timeout=60)
    assert not errors, f"Worker failed: {errors[0]!r}"
    assert worker_out == [None]
    assert lead is not None
    assert lead["format"] == MULTISUITE_REPORT_FORMAT
    assert lead["multi_host"] is True
    assert lead["num_shards"] == 2
    assert (shard_dir / "shard_0_of_2.npz").is_file()
    assert (shard_dir / "shard_1_of_2.npz").is_file()

    assert _metrics_sha256(lead) == _metrics_sha256(ref)
    for sname in suites:
        assert lead["suites"][sname]["metrics"] == ref["suites"][sname]["metrics"]


def test_multihost_eval_rejects_mismatched_orig_config(tmp_path: Path):
    """Peer shard refuses to join if its orig config.json SHA-256 differs from lead's plan."""
    orig, quant = _make_tiny_qwen3_pair(tmp_path)
    suites_map = _make_three_diverse_suites(tmp_path)
    tok = _ByteChatTok()

    bad_orig = tmp_path / "bad_orig"
    bad_orig.mkdir()
    for p in orig.iterdir():
        if p.name == "config.json":
            cfg = json.loads(p.read_text(encoding="utf-8"))
            cfg["rms_norm_eps"] = 1e-5
            (bad_orig / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        else:
            (bad_orig / p.name).symlink_to(p)

    shard_dir = tmp_path / "bad_shards"
    worker_err: list[BaseException] = []
    lead_err: list[BaseException] = []

    def _run_bad_worker():
        try:
            evaluate_suites_multihost(
                bad_orig, quant, None,
                shard_spec="1/2", shard_dir=shard_dir,
                activation="a8", device="cpu", dtype="bf16",
                tokenizer=tok, quiet=True, ref_cache="off", poll_interval_s=0.05, timeout_s=10.0,
            )
        except BaseException as exc:
            worker_err.append(exc)

    def _run_lead():
        try:
            evaluate_suites_multihost(
                orig, quant, {"s0": str(next(iter(suites_map.values())))},
                shard_spec="0/2", shard_dir=shard_dir,
                seq_len=64, no_long=True, batch_size=1, activation="a8",
                device="cpu", dtype="bf16", tokenizer=tok, quiet=True, ref_cache="off",
                poll_interval_s=0.05, timeout_s=10.0,
            )
        except BaseException as exc:
            lead_err.append(exc)

    th_w = threading.Thread(target=_run_bad_worker, daemon=True)
    th_l = threading.Thread(target=_run_lead, daemon=True)
    th_w.start()
    th_l.start()
    th_w.join(timeout=30)
    assert worker_err and isinstance(worker_err[0], EvalError)
    assert "config.json SHA-256 mismatch" in str(worker_err[0])
    # Plant corrupt peer shard so lead fails loudly on merge rather than hanging.
    (shard_dir / "shard_1_of_2.npz").write_bytes(b"corrupt")
    th_l.join(timeout=15)
    assert lead_err and isinstance(lead_err[0], EvalError)


def test_multihost_eval_timeouts_and_cli_validation(tmp_path: Path, capsys):
    """Both peer waiting for missing plan and lead waiting for missing peer time out cleanly with EvalError."""
    orig, quant = _make_tiny_qwen3_pair(tmp_path)
    suites_map = _make_three_diverse_suites(tmp_path)
    tok = _ByteChatTok()

    # 1. Peer times out waiting for plan_meta.json
    empty_dir = tmp_path / "empty_shards"
    with pytest.raises(EvalError, match="timed out waiting for"):
        evaluate_suites_multihost(
            orig, quant, None,
            shard_spec="1/2", shard_dir=empty_dir,
            activation="a8", device="cpu", dtype="bf16",
            tokenizer=tok, quiet=True, ref_cache="off", poll_interval_s=0.02, timeout_s=0.1,
        )

    # 2. Lead times out waiting for missing peer shard_1_of_2.npz
    lead_timeout_dir = tmp_path / "lead_timeout_shards"
    with pytest.raises(EvalError, match="timed out waiting for peer shard"):
        evaluate_suites_multihost(
            orig, quant, {"s0": str(next(iter(suites_map.values())))},
            shard_spec="0/2", shard_dir=lead_timeout_dir,
            seq_len=64, no_long=True, batch_size=1, activation="a8",
            device="cpu", dtype="bf16", tokenizer=tok, quiet=True, ref_cache="off",
            poll_interval_s=0.02, timeout_s=0.1,
        )

    # 3. CLI rejects --shard without --shard-dir (and vice versa)
    rc = fq_eval.main(["--orig", str(orig), "--quant", str(quant), "--shard", "0/2"])
    assert rc == 2
    assert "--shard and --shard-dir must be provided together" in capsys.readouterr().err
