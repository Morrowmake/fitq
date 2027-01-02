# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for Issue #147 PR 1: multi-host sharded fitq eval (--shard K/M --shard-dir DIR)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

import pytest
import torch

from fitq import eval as fq_eval
from fitq import eval_multisuite, eval_shards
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


def test_multihost_eval_allows_fully_masked_shard_but_not_empty_suite(tmp_path: Path):
    """One shard owns a prompt-only row. Only the other shard contributes predictions."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    orig, quant = _make_tiny_qwen3_pair(tmp_path)
    packed = tmp_path / "packed"
    packed.mkdir()
    torch.save(torch.arange(16).reshape(2, 8), packed / "tokens.pt")
    mask = torch.zeros((2, 8), dtype=torch.bool)
    suites = {"chat": str(packed)}
    opts = dict(device="cpu", dtype="fp32", quiet=True, ref_cache="off")

    def run_sharded(shard_dir: Path) -> dict:
        kwargs = dict(**opts, shard_dir=shard_dir, poll_interval_s=0.02, timeout_s=30)
        with ThreadPoolExecutor(max_workers=1) as pool:
            peer = pool.submit(evaluate_suites_multihost, orig, quant, None, shard_spec="1/2", **kwargs)
            lead = evaluate_suites_multihost(orig, quant, suites, shard_spec="0/2", **kwargs)
            assert peer.result() is None
        return lead["suites"]["chat"]

    torch.save(mask, packed / "kl_mask.pt")
    with pytest.warns(UserWarning, match="0 masked assistant tokens"), pytest.raises(EvalError, match="Zero scored tokens"):
        run_sharded(tmp_path / "empty")

    mask[1, -3:] = True
    torch.save(mask, packed / "kl_mask.pt")
    with pytest.warns(UserWarning, match="0 masked assistant tokens"):
        ref = evaluate_suites(orig, quant, suites, **opts)["suites"]["chat"]
        merged = run_sharded(tmp_path / "mixed")
    assert merged["tokens_evaluated"] == 3
    assert merged["kl_mask_summary"]["empty_masked_rows"] == 1
    assert [r["row"] for r in merged["per_row"]] == [1]
    assert merged["per_row"] == ref["per_row"]
    assert merged["metrics"] == ref["metrics"]

@pytest.mark.parametrize("multi", [False, True])
def test_shard_worker_checks_loaded_tokens_before_evaluation(tmp_path: Path, monkeypatch, multi: bool):
    orig, quant = _make_tiny_qwen3_pair(tmp_path)
    ids = torch.tensor([[5, 6, 7, 0], [8, 9, 10, 0]])
    mask = torch.tensor([[True, True, False]] * 2)
    lengths = [3, 3]
    ranges = [[1, 2], [0, 1], [2, 2]]
    digests = [eval_shards.row_slice_sha256(ids, lengths, *r) for r in ranges]
    p = dict(total_rows=2, seq_len=4, eff_bs=1, ranges=ranges, row_lengths=lengths,
             sha256="a" * 64, trimmed_ids_sha256="b" * 64, row_token_sha256s=digests,
             score_tokens_mode="all", unpacked_single_doc=False)
    plan = dict(orig_model=str(orig.resolve()), quant_model=str(quant.resolve()), activation="a8",
                dtype="bf16", num_shards=3, plan_signature="c" * 64, score_tokens_mode="all")
    passes = dict(dual_pass=True, pass1=p, pass2=dict(p))
    ids2 = ids.clone()
    if multi:
        worker = eval_multisuite.run_multisuite_shard_worker
        plan.update(format=eval_multisuite.MULTISUITE_SHARD_PLAN_FORMAT,
                    suites=[dict(passes, pass1_key="s0_p1", pass2_key="s0_p2")])
        tensors = {"s0_p1_ids": ids, "s0_p1_mask": mask, "s0_p2_ids": ids2, "s0_p2_mask": mask}
        meta = eval_multisuite._save_multisuite_shard_plan(tmp_path, plan_meta=plan, tensor_dict=tensors)
    else:
        worker = eval_shards.run_eval_shard_worker
        plan.update(passes, format=eval_shards.EVAL_SHARD_PLAN_FORMAT)
        meta = eval_shards.save_shard_plan(tmp_path, plan_meta=plan, ids_1=ids, score_mask_1=mask,
                                          ids_2=ids2, score_mask_2=mask)
    out = tmp_path / "shard.npz"

    def run(k):
        worker(shard_spec=f"{k}/3", shard_out=out, shard_plan=meta, orig_dir=orig, quant_path=quant,
               activation="a8", dtype="bf16", dev=torch.device("cpu"), dt=torch.bfloat16,
               dev_str="cpu", logit_chunk=32, model_settings=None, quiet=True, ref_cache="off",
               run_passes_fn=fq_eval._run_eval_passes, check_overlap_fn=fq_eval._check_calib_overlap)

    run(0)
    previous = out.read_bytes()
    path = tmp_path / "plan_tensors.pt"
    loaded = torch.load(path, weights_only=True)
    target = loaded["s0_p2_ids" if multi else "ids_2"]
    target[1, 0] += 1
    torch.save(loaded, path)
    with monkeypatch.context() as mp:
        mp.setattr("fitq.convert.families.load_arch", lambda *a, **kw: pytest.fail("loaded model before validation"))
        with pytest.raises(EvalError, match="row_token_sha256 mismatch"):
            run(0)
        saved_meta = meta.read_bytes()
        broken = json.loads(saved_meta)
        first = broken["suites"][0] if multi else broken
        del first["pass1"]["row_token_sha256s"]
        meta.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(EvalError, match="missing or invalid row_token_sha256"):
            run(0)
        meta.write_bytes(saved_meta)
    assert out.read_bytes() == previous
    target[1, 0] -= 1
    target[1, 3] += 1  # padding
    target[0, 0] += 1  # another worker's row
    torch.save(loaded, path)
    for k in (0, 2):  # retry the repaired slice and an empty slice
        run(k)
        result, _ = eval_shards.load_shard_payload(out)
        assert [v["row_token_sha256"] for v in result["passes"].values()] == [digests[k]] * 2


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


def test_multihost_rejects_stale_index_after_single_file_update(tmp_path: Path):
    import shutil
    from safetensors.torch import load_file, save_file

    orig, quant = _make_tiny_qwen3_pair(tmp_path)
    peer = tmp_path / "peer"
    peer.mkdir()
    weights = list(load_file(orig / "model.safetensors").items())
    old_map = {}
    for i in range(2):
        filename = f"old-{i}.safetensors"
        part = {k: v + 1 for k, v in weights[i::2]}
        save_file(part, peer / filename)
        old_map.update(dict.fromkeys(part, filename))
    (peer / "model.safetensors.index.json").write_text(json.dumps({"weight_map": old_map}))
    shutil.copytree(orig, peer, dirs_exist_ok=True)

    shared = tmp_path / "shared"
    opts = dict(shard_dir=shared, device="cpu", dtype="bf16", activation="a8", tokenizer=_ByteChatTok(),
                quiet=True, ref_cache="off", poll_interval_s=0.02, timeout_s=0.1)
    suites = {"s0": str(next(iter(_make_three_diverse_suites(tmp_path).values())))}
    with pytest.raises(EvalError, match="timed out waiting for peer"):
        evaluate_suites_multihost(orig, quant, suites, shard_spec="0/2", seq_len=64, no_long=True, **opts)
    lead = shared / "shard_0_of_2.npz"
    saved = lead.read_bytes()
    with pytest.warns(UserWarning, match="stale index"), pytest.raises(EvalError, match="original weight files mismatch.*old-0"):
        evaluate_suites_multihost(peer, quant, None, shard_spec="1/2", **opts)
    out = shared / "shard_1_of_2.npz"
    assert not out.exists()
    clean = shutil.copytree(orig, tmp_path / "clean")
    evaluate_suites_multihost(clean, quant, None, shard_spec="1/2", **opts)
    assert lead.read_bytes() == saved
    plan = json.loads((shared / "plan_meta.json").read_text())
    eval_multisuite.merge_multisuite_shard_payloads([lead, out], plan_meta=plan)
    meta, arrays = eval_shards.load_shard_payload(out)
    del meta["orig_weight_files"]  # Simulate a peer running an older version.
    eval_shards.save_shard_payload(out, meta, arrays)
    with pytest.raises(EvalError, match="orig_weight_files"):
        eval_multisuite.merge_multisuite_shard_payloads([lead, out], plan_meta=plan)


def test_original_weight_files_include_indexed_companions(tmp_path: Path):
    from fitq.convert.ckpt import Checkpoint
    from safetensors.torch import save_file

    files = {"p.weight": "./model.safetensors", "p.qscale_weight": "scales.safetensors"}
    save_file({"p.weight": torch.ones(2, 2)}, tmp_path / files["p.weight"])
    save_file({"p.qscale_weight": torch.ones(1)}, tmp_path / files["p.qscale_weight"])
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": files}))
    with Checkpoint(tmp_path) as ckpt:
        assert "p.qscale_weight" in ckpt.companions
        assert list(eval_shards.original_weight_files(tmp_path)) == ckpt.files()
    index.write_text('{"weight_map": {}}')
    with pytest.raises(EvalError, match="no safetensors"):
        eval_shards.original_weight_files(tmp_path)


def test_original_weight_files_track_size_and_header(tmp_path: Path):
    from safetensors.torch import save_file

    path = tmp_path / "model.safetensors"
    save_file({"a": torch.ones(1)}, path)
    first = eval_shards.original_weight_files(tmp_path)
    save_file({"b": torch.ones(1)}, path)
    assert path.stat().st_size == first[path.name][0]
    second = eval_shards.original_weight_files(tmp_path)
    assert second != first
    with path.open("ab") as f:
        f.write(b"x")
    assert eval_shards.original_weight_files(tmp_path) != second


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
