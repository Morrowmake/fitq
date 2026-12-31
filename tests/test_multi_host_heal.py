# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for Issue #147 PR 2: stdlib-only multi-host TCP DP fitq heal."""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
import socket
import threading
from typing import Any

import numpy as np
import pytest
import torch

from fitq.heal import cli as heal_cli
from fitq.heal.engine import HealConfig, heal_checkpoint
from fitq.heal.multi_host import TcpClusterLink, heal_checkpoint_multi_host
from fitq.verify import verify_target
from tests.test_heal_low_ram import _build_tiny_moe_mixed_pair


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_packed_calib_dir(path: Path, ids: torch.Tensor) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    S = int(ids.shape[1])
    km = torch.ones((ids.shape[0], S), dtype=torch.bool)
    torch.save(ids, path / "tokens.pt")
    torch.save(km, path / "kl_mask.pt")
    torch.save(km, path / "valid_mask.pt")
    (path / "manifest.json").write_text(
        json.dumps({"format": "fitq-calib-ingest/1", "rows": int(ids.shape[0]), "seq_len": S}),
        encoding="utf-8",
    )
    return path


def _run_host_rank(
    rank: int,
    world_size: int,
    port: int,
    orig_dir: str,
    quant_dir: str,
    out_dir: str,
    work_dir: str,
    train_jsonl: str,
    val_jsonl: str,
    guard_jsonl: str,
    cfg_dict: dict[str, Any],
    out_q: Any,
) -> None:
    try:
        res = heal_checkpoint_multi_host(
            orig_dir,
            quant_dir,
            rank=rank,
            world_size=world_size,
            master_addr="127.0.0.1",
            master_port=port,
            out_dir=(out_dir if rank == 0 else None),
            in_place=False,
            text_path=train_jsonl,
            val_path=val_jsonl,
            guard_text_path=guard_jsonl,
            work_dir=work_dir,
            device="cpu",
            cfg=HealConfig(**cfg_dict),
            connect_timeout_s=30.0,
        )
        out_q.put({"ok": True, "rank": rank, "res": res.as_dict()})
    except BaseException as exc:
        import traceback
        out_q.put({"ok": False, "rank": rank, "error": str(exc), "tb": traceback.format_exc()})


def test_tcp_cluster_link_deterministic_rank_ordered_allreduce():
    """3-rank TCP allreduce matches sequential rank-ordered (0 + 1 + 2) float32 addition bit-for-bit."""
    port = _free_tcp_port()
    rng = np.random.default_rng(7)
    inputs = [rng.standard_normal(4096).astype(np.float32) * (r + 1.0) for r in range(3)]
    expected = inputs[0].copy()
    expected += inputs[1]
    expected += inputs[2]

    outputs: dict[int, np.ndarray] = {}
    errors: list[BaseException] = []

    def _worker(r: int):
        try:
            with TcpClusterLink(rank=r, world_size=3, master_addr="127.0.0.1", master_port=port, connect_timeout_s=10.0) as link:
                arr = inputs[r].copy()
                link.allreduce_sum_f32_inplace(arr, tag="det")
                outputs[r] = arr
                link.barrier("done")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert not errors, f"unexpected error: {errors!r}"
    for r in range(3):
        assert np.array_equal(outputs[r], expected)


def test_tcp_cluster_link_timeouts_handshake_mismatch_and_peer_disconnect():
    """TcpClusterLink fails loudly on connect timeout, handshake mismatch, and abrupt peer disconnect."""
    # 1. Master times out waiting for missing peer
    port1 = _free_tcp_port()
    with pytest.raises(TimeoutError, match="Timed out waiting for peers"):
        TcpClusterLink(rank=0, world_size=2, master_addr="127.0.0.1", master_port=port1, connect_timeout_s=0.15)

    # 2. Worker times out when master is not listening
    port2 = _free_tcp_port()
    with pytest.raises(TimeoutError, match="failed to connect"):
        TcpClusterLink(rank=1, world_size=2, master_addr="127.0.0.1", master_port=port2, connect_timeout_s=0.15)

    # 3. Handshake mismatch (wrong run_tag) fails loudly on master
    port3 = _free_tcp_port()
    m_err: list[BaseException] = []

    def _m():
        try:
            TcpClusterLink(rank=0, world_size=2, master_addr="127.0.0.1", master_port=port3, run_tag="run-A", connect_timeout_s=5.0)
        except BaseException as exc:
            m_err.append(exc)

    tm = threading.Thread(target=_m, daemon=True)
    tm.start()
    with pytest.raises((ConnectionError, RuntimeError, TimeoutError, OSError)):
        TcpClusterLink(rank=1, world_size=2, master_addr="127.0.0.1", master_port=port3, run_tag="run-B", connect_timeout_s=2.0)
    tm.join(timeout=5.0)
    assert m_err and isinstance(m_err[0], RuntimeError) and "handshake mismatch" in str(m_err[0])

    # 4. Abrupt peer disconnect during collective raises ConnectionError cleanly
    port4 = _free_tcp_port()
    c_err: list[BaseException] = []

    def _peer_drop():
        with TcpClusterLink(rank=1, world_size=2, master_addr="127.0.0.1", master_port=port4, connect_timeout_s=5.0):
            pass  # immediately close socket before master's barrier

    def _master_barrier():
        try:
            with TcpClusterLink(rank=0, world_size=2, master_addr="127.0.0.1", master_port=port4, connect_timeout_s=5.0, io_timeout_s=5.0) as link:
                link.barrier("after_drop")
        except BaseException as exc:
            c_err.append(exc)

    t0 = threading.Thread(target=_master_barrier, daemon=True)
    t1 = threading.Thread(target=_peer_drop, daemon=True)
    t0.start()
    t1.start()
    t0.join(timeout=10.0)
    t1.join(timeout=10.0)
    assert c_err and isinstance(c_err[0], ConnectionError)


def test_multihost_tcp_dp_heal_sha256_parity_with_single_host(tmp_path: Path):
    """2-host TCP DP fitq heal produces bit-exact KL metrics and identical output checkpoint weights_sha256 vs 1-host."""
    orig_dir, quant_dir, _tcache = _build_tiny_moe_mixed_pair(tmp_path)
    cfg_json = json.loads((orig_dir / "config.json").read_text(encoding="utf-8"))
    vocab = int(cfg_json["vocab_size"])

    g = torch.Generator().manual_seed(101)
    tr_dir = _write_packed_calib_dir(tmp_path / "train_calib", torch.randint(0, vocab, (4, 16), generator=g))
    va_dir = _write_packed_calib_dir(tmp_path / "val_calib", torch.randint(0, vocab, (4, 16), generator=g))
    gu_dir = _write_packed_calib_dir(tmp_path / "guard_calib", torch.randint(0, vocab, (2, 16), generator=g))

    cfg_dict = dict(
        steps=3,
        batch_rows=4,
        lr_max=2e-3,
        lr_min=2e-4,
        warmup_steps=1,
        seq_len=16,
        train_rows=4,
        val_rows=4,
        guard_rows=2,
        eval_every=3,
        seed=77,
        weight_mode="stream",
        micro_bs=2,
        ckpt_every=2,
        logit_chunk=64,
        eval_bs=2,
    )

    out_1h = tmp_path / "out_1host"
    res_1h = heal_checkpoint(
        orig_dir,
        quant_dir,
        out_dir=out_1h,
        in_place=False,
        text_path=tr_dir,
        val_path=va_dir,
        guard_text_path=gu_dir,
        work_dir=tmp_path / "work_1host",
        device="cpu",
        cfg=HealConfig(**cfg_dict),
    )
    sha_1h = json.loads((out_1h / "fitq_manifest.json").read_text(encoding="utf-8"))["meta"]["weights_sha256"]

    out_2h = tmp_path / "out_2host"
    port = _free_tcp_port()
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_run_host_rank,
            args=(
                r, 2, port, str(orig_dir), str(quant_dir), str(out_2h),
                str(tmp_path / f"work_2host_r{r}"), str(tr_dir), str(va_dir), str(gu_dir), cfg_dict, out_q,
            ),
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()
    results: dict[int, dict[str, Any]] = {}
    for _ in range(2):
        msg = out_q.get(timeout=120.0)
        assert msg["ok"], f"rank {msg['rank']} failed: {msg.get('error')}\n{msg.get('tb')}"
        results[msg["rank"]] = msg["res"]
    for p in procs:
        p.join(timeout=30.0)
        assert p.exitcode == 0

    r0 = results[0]
    assert r0["best_step"] == res_1h.best_step
    assert r0["best_alpha"] == res_1h.best_alpha
    assert r0["b0_val_kl"] == pytest.approx(res_1h.b0_val_kl, abs=1e-6)
    assert r0["best_val_kl"] == pytest.approx(res_1h.best_val_kl, abs=1e-6)
    assert r0["guard_b0_kl"] == pytest.approx(res_1h.guard_b0_kl, abs=1e-6)
    assert r0["guard_best_kl"] == pytest.approx(res_1h.guard_best_kl, abs=1e-6)
    assert r0["patch_receipt"]["disk_delta_bytes"] == 0
    assert results[1]["patch_receipt"] is None

    sha_2h = json.loads((out_2h / "fitq_manifest.json").read_text(encoding="utf-8"))["meta"]["weights_sha256"]
    assert sha_2h == sha_1h
    verify_target(out_2h, write_sha256=False, check_payloads=True, require_folder_files=True)


def test_heal_cli_multihost_flags_validation_and_dry_run(tmp_path: Path, capsys):
    """CLI validates --rank/--world-size/--master-addr and emits cluster fields on --dry-run."""
    orig, quant = tmp_path / "orig", tmp_path / "quant"
    orig.mkdir()
    quant.mkdir()

    assert heal_cli.main([str(orig), str(quant), "--world-size", "2", "--rank", "0", "--dry-run"]) == 2
    assert "--master-addr is required" in capsys.readouterr().err

    assert heal_cli.main([str(orig), str(quant), "--world-size", "2", "--rank", "2", "--master-addr", "127.0.0.1", "--dry-run"]) == 2
    assert "out of range" in capsys.readouterr().err

    rc = heal_cli.main([
        str(orig), str(quant), "--device", "cpu", "--world-size", "2", "--rank", "0",
        "--master-addr", "127.0.0.1", "--master-port", "29512", "--dry-run",
    ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["rank"] == 0 and doc["world_size"] == 2
    assert doc["master_addr"] == "127.0.0.1" and doc["bind_addr"] == "0.0.0.0" and doc["master_port"] == 29512

    # Help-all documents FITQ_HEAL_LAYER_SYNC for NFS vs local NVMe
    help_text = heal_cli.parser(show_all=True).format_help()
    assert "FITQ_HEAL_LAYER_SYNC=0" in help_text and "--bind-addr" in help_text


def test_tcp_cluster_link_bind_addr_defaults_to_all_interfaces():
    """Rank 0 defaults bind_addr to 0.0.0.0 even when master_addr is a hostname/IP, avoiding 127.0.1.1 lockouts."""
    port = _free_tcp_port()
    bound: dict[int, str] = {}
    errors: list[BaseException] = []

    def _run(r: int):
        try:
            with TcpClusterLink(rank=r, world_size=2, master_addr="127.0.0.1", master_port=port, connect_timeout_s=10.0) as link:
                bound[r] = link.bind_addr
                link.barrier("bind_ok")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_run, args=(r,), daemon=True) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors, f"unexpected error: {errors!r}"
    assert bound[0] == "0.0.0.0"


def test_teacher_cache_validation_rejects_same_size_stale_cache_and_guards_shared_overwrite(tmp_path: Path):
    """Size-only matches with different content/fingerprint are rejected; recv_file_from_master skips overwriting valid cache."""
    from fitq.heal.multi_host import _sha256_file, _teacher_cache_matches_master

    good = tmp_path / "good.pt"
    stale = tmp_path / "stale.pt"
    good.write_bytes(b"A" * 4096)
    stale.write_bytes(b"B" * 4096)  # identical byte size, different content!
    good_sha = _sha256_file(good)
    good_meta = {
        "meta": {"fingerprint": "fp_good_123", "orig_fp": "orig_1"},
        "has_guard_val": False,
        "train_seq_len": 16,
        "cache_size_bytes": 4096,
        "cache_mtime_ns": int(good.stat().st_mtime_ns),
    }
    stale_meta_p = tmp_path / "stale.pt.meta.json"
    stale_meta_p.write_text(json.dumps({**good_meta, "meta": {"fingerprint": "fp_stale_999", "orig_fp": "orig_1"}}))

    ok, _ = _teacher_cache_matches_master(
        stale, stale_meta_p, expected_size=4096, expected_sha256=good_sha, expected_meta_doc=good_meta,
    )
    assert ok is False

    # Even if sidecar metadata is copied/matching, SHA-256 mismatch still rejects the stale file
    stale_meta_p.write_text(json.dumps({**good_meta, "cache_mtime_ns": int(stale.stat().st_mtime_ns)}))
    ok2, _ = _teacher_cache_matches_master(
        stale, stale_meta_p, expected_size=4096, expected_sha256=good_sha, expected_meta_doc=good_meta,
    )
    assert ok2 is False

    # recv_file_from_master preserves an existing valid shared file (same inode, not overwritten)
    port = _free_tcp_port()
    dst = tmp_path / "shared_dst.pt"
    dst.write_bytes(b"A" * 4096)
    orig_ino = dst.stat().st_ino
    replaced_flag: list[bool] = []
    errors: list[BaseException] = []

    def _sender():
        try:
            with TcpClusterLink(rank=0, world_size=2, master_addr="127.0.0.1", master_port=port, connect_timeout_s=10.0) as link:
                link.send_file_to_rank(1, good, tag="tc")
        except BaseException as exc:
            errors.append(exc)

    def _receiver():
        try:
            with TcpClusterLink(rank=1, world_size=2, master_addr="127.0.0.1", master_port=port, connect_timeout_s=10.0) as link:
                replaced_flag.append(link.recv_file_from_master(dst, tag="tc", expected_sha256=good_sha))
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=_sender, daemon=True)
    t1 = threading.Thread(target=_receiver, daemon=True)
    t0.start()
    t1.start()
    t0.join(timeout=10.0)
    t1.join(timeout=10.0)
    assert not errors, f"unexpected error: {errors!r}"
    assert replaced_flag == [False]
    assert dst.stat().st_ino == orig_ino


def test_multihost_step0_parity_fails_fast_on_mismatched_quant_checkpoint(tmp_path: Path):
    """Mismatched quant checkpoints across ranks fail loudly at step 0 before training starts."""
    from fitq.heal.engine import Fitq2SRowHealer
    from fitq.heal.patcher import patch_fitq2_srow

    orig_dir, quant_dir, _tcache = _build_tiny_moe_mixed_pair(tmp_path)
    quant_bad = tmp_path / "quant_bad"
    # Build a valid +0 B patched copy with one perturbed s_row tensor so step-0 quant digest & srow checksum diverge
    with Fitq2SRowHealer(orig_dir, quant_dir, device=torch.device("cpu"), quiet=True) as h_tmp:
        scales = h_tmp.export_all_scales_fp32()
    first_key = sorted(scales)[0]
    scales[first_key] = scales[first_key] * 1.05
    patch_fitq2_srow(quant_dir, quant_bad, scales, in_place=False, write_sha256=False)

    cfg_json = json.loads((orig_dir / "config.json").read_text(encoding="utf-8"))
    vocab = int(cfg_json["vocab_size"])
    g = torch.Generator().manual_seed(202)
    tr_dir = _write_packed_calib_dir(tmp_path / "tr_step0", torch.randint(0, vocab, (4, 16), generator=g))
    va_dir = _write_packed_calib_dir(tmp_path / "va_step0", torch.randint(0, vocab, (4, 16), generator=g))
    cfg_dict = dict(
        steps=2, batch_rows=4, lr_max=1e-3, lr_min=1e-4, warmup_steps=1,
        seq_len=16, train_rows=4, val_rows=4, eval_every=2, seed=77,
        weight_mode="stream", micro_bs=2, ckpt_every=2, logit_chunk=64, eval_bs=2,
    )

    port = _free_tcp_port()
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_run_host_rank,
            args=(
                0, 2, port, str(orig_dir), str(quant_dir), str(tmp_path / "out_bad"),
                str(tmp_path / "work_shared"), str(tr_dir), str(va_dir), str(va_dir), cfg_dict, out_q,
            ),
        ),
        ctx.Process(
            target=_run_host_rank,
            args=(
                1, 2, port, str(orig_dir), str(quant_bad), str(tmp_path / "out_bad"),
                str(tmp_path / "work_shared"), str(tr_dir), str(va_dir), str(va_dir), cfg_dict, out_q,
            ),
        ),
    ]
    for p in procs:
        p.start()
    msgs = [out_q.get(timeout=120.0) for _ in range(2)]
    for p in procs:
        p.join(timeout=30.0)
    assert all(not m["ok"] for m in msgs)
    assert all("Step-0 multi-host checkpoint parity mismatch" in m["error"] for m in msgs)
