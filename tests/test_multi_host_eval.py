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


def test_model_identity_digests_params_json_fallback_and_fail_closed(tmp_path: Path):
    """model_identity_digests falls back to params.json when config.json is absent and fails closed on missing files."""
    import hashlib
    from fitq.eval_shards import model_identity_digests

    quant_f = tmp_path / "fitq_manifest.json"
    quant_f.write_text(json.dumps({"meta": {"weights_sha256": "abc123"}}), encoding="utf-8")

    # 1. params.json fallback (e.g. Mistral/NemoChonk checkpoints without config.json)
    params_dir = tmp_path / "params_only"
    params_dir.mkdir()
    params_bytes = b'{"dim": 128, "n_layers": 2}\n'
    (params_dir / "params.json").write_bytes(params_bytes)
    cfg_sha, q_sha = model_identity_digests(params_dir, quant_f)
    assert cfg_sha == hashlib.sha256(params_bytes).hexdigest()
    assert q_sha == "abc123"

    # 2. Missing both config.json and params.json must fail closed (never return None)
    empty_orig = tmp_path / "empty_orig"
    empty_orig.mkdir()
    with pytest.raises(EvalError, match="config digest"):
        model_identity_digests(empty_orig, quant_f)

    # 3. Missing quant weights file must fail closed (never return None)
    with pytest.raises(EvalError, match="quantized weights digest"):
        model_identity_digests(params_dir, tmp_path / "missing_manifest.json")


@pytest.mark.parametrize("stale_name", ["plan_meta.json", "plan_tensors.pt", "shard_0_of_2.npz"])
def test_multihost_eval_lead_refuses_stale_shard_dir(tmp_path: Path, stale_name: str):
    """Shard 0 refuses a --shard-dir containing prior plan or shard files so peers cannot grab stale plans."""
    orig, quant = _make_tiny_qwen3_pair(tmp_path)
    suites_map = _make_three_diverse_suites(tmp_path)
    tok = _ByteChatTok()
    stale_dir = tmp_path / f"stale_{stale_name}"
    stale_dir.mkdir()
    (stale_dir / stale_name).write_bytes(b"stale")
    with pytest.raises(EvalError, match="stale shard/plan"):
        evaluate_suites_multihost(
            orig, quant, {"s0": str(next(iter(suites_map.values())))},
            shard_spec="0/2", shard_dir=stale_dir,
            seq_len=64, no_long=True, batch_size=1, activation="a8",
            device="cpu", dtype="bf16", tokenizer=tok, quiet=True, ref_cache="off",
        )


@pytest.mark.parametrize("fault", ["swap", "omit"])
def test_multihost_rejects_changed_scored_positions(tmp_path: Path, monkeypatch, fault: str):
    """A worker can score the right token rows but different positions within a row."""
    import fitq.eval_multisuite as ms

    orig, quant = _make_tiny_qwen3_pair(tmp_path)
    suites = {"personal": str(_make_three_diverse_suites(tmp_path)["personal"])}
    save = ms._save_multisuite_shard_plan

    def save_changed_mask(path, *, plan_meta, tensor_dict):
        mask = tensor_dict["s0_p1_mask"].clone()
        length = plan_meta["suites"][0]["pass1"]["row_lengths"][0]
        valid = mask[0, :length - 1]
        scored = valid.nonzero()[0].item()
        if fault == "swap":
            valid[(~valid).nonzero()[0].item()] = True
        valid[scored] = False
        save(path, plan_meta=plan_meta, tensor_dict={**tensor_dict, "s0_p1_mask": mask})

    monkeypatch.setattr(ms, "_save_multisuite_shard_plan", save_changed_mask)
    with pytest.raises(EvalError, match="score mask"):
        evaluate_suites_multihost(
            orig, quant, suites, shard_spec="0/1", shard_dir=tmp_path / "shards",
            seq_len=64, no_long=True, batch_size=1, activation="a8",
            device="cpu", dtype="bf16", tokenizer=_ByteChatTok(), quiet=True, ref_cache="off",
        )


def test_merged_score_masks_check_completed_secondary_pass():
    import torch

    from fitq.eval_shards import _check_merged_score_masks

    primary = torch.tensor([[True, False]])
    secondary = torch.tensor([[False, True, True]])
    r1 = {"score_mask_np": primary.numpy().copy()}
    r2 = {"score_mask_np": secondary.numpy().copy()}
    _check_merged_score_masks(r1, r2, primary, secondary)
    _check_merged_score_masks(r1, None, primary, secondary)  # Secondary OOM.
    r2["score_mask_np"][0, 1] = False
    with pytest.raises(EvalError, match="pass2 score mask"):
        _check_merged_score_masks(r1, r2, primary, secondary)
