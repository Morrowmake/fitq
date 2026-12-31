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


def test_tcp_cluster_link_handshake_timeout_and_fast_fail_rejection():
    """Stray idle TCP client times out in connect_timeout_s (not io_timeout_s); rejected worker fails fast via _OP_ERR."""
    import time

    # 1. Idle client connects and sends nothing -> master must time out in ~connect_timeout_s (not 3600s) and close conn
    port1 = _free_tcp_port()
    master_err: list[BaseException] = []
    t_start = time.monotonic()
    opened_client = threading.Event()
    stop_client = threading.Event()

    def _idle_stray_client():
        for _ in range(50):
            try:
                s = socket.create_connection(("127.0.0.1", port1), timeout=1.0)
                opened_client.set()
                stop_client.wait(timeout=5.0)
                s.close()
                return
            except OSError:
                time.sleep(0.02)

    tc = threading.Thread(target=_idle_stray_client, daemon=True)
    tc.start()
    try:
        with pytest.raises(TimeoutError, match="Timed out"):
            TcpClusterLink(
                rank=0, world_size=2, master_addr="127.0.0.1", master_port=port1,
                connect_timeout_s=0.3, io_timeout_s=3600.0,
            )
    finally:
        stop_client.set()
        tc.join(timeout=5.0)
    elapsed = time.monotonic() - t_start
    assert opened_client.is_set(), "stray client never connected"
    assert elapsed < 2.0, f"handshake hung for {elapsed:.2f}s instead of connect_timeout_s=0.3s"

    # 2. Mismatched run_tag -> master sends _OP_ERR so worker fails fast (< 1.5s) despite connect_timeout_s=10s
    port2 = _free_tcp_port()
    def _master_reject():
        try:
            TcpClusterLink(
                rank=0, world_size=2, master_addr="127.0.0.1", master_port=port2,
                run_tag="expected-tag", connect_timeout_s=5.0,
            )
        except BaseException as exc:
            master_err.append(exc)

    tm = threading.Thread(target=_master_reject, daemon=True)
    tm.start()
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="Master rejected handshake"):
        TcpClusterLink(
            rank=1, world_size=2, master_addr="127.0.0.1", master_port=port2,
            run_tag="wrong-tag", connect_timeout_s=10.0,
        )
    w_elapsed = time.monotonic() - t0
    tm.join(timeout=5.0)
    assert w_elapsed < 2.0, f"worker retried for {w_elapsed:.2f}s instead of failing fast on _OP_ERR"
    assert master_err and isinstance(master_err[0], RuntimeError)


def test_tcp_cluster_link_collective_tag_mismatch():
    """Tag mismatches on bcast_bytes, allgather_json, and allreduce_sum_f32_inplace raise RuntimeError."""
    for mode in ("bcast", "allgather", "allreduce"):
        port = _free_tcp_port()
        errs: list[BaseException] = []

        def _r0(m=mode, p=port):
            try:
                with TcpClusterLink(rank=0, world_size=2, master_addr="127.0.0.1", master_port=p, connect_timeout_s=5.0, io_timeout_s=5.0) as link:
                    if m == "bcast":
                        link.bcast_bytes(b"hello", tag="tag_a")
                    elif m == "allgather":
                        link.allgather_json({"x": 0}, tag="tag_a")
                    else:
                        link.allreduce_sum_f32_inplace(np.ones(4, dtype=np.float32), tag="tag_a")
            except BaseException as exc:
                errs.append(exc)

        def _r1(m=mode, p=port):
            try:
                with TcpClusterLink(rank=1, world_size=2, master_addr="127.0.0.1", master_port=p, connect_timeout_s=5.0, io_timeout_s=5.0) as link:
                    if m == "bcast":
                        link.bcast_bytes(None, tag="tag_b")
                    elif m == "allgather":
                        link.allgather_json({"x": 1}, tag="tag_b")
                    else:
                        link.allreduce_sum_f32_inplace(np.ones(4, dtype=np.float32), tag="tag_b")
            except BaseException as exc:
                errs.append(exc)

        t0 = threading.Thread(target=_r0, daemon=True)
        t1 = threading.Thread(target=_r1, daemon=True)
        t0.start()
        t1.start()
        t0.join(timeout=10.0)
        t1.join(timeout=10.0)
        assert any(isinstance(e, RuntimeError) and "tag mismatch" in str(e) for e in errs), f"{mode}: {errs!r}"


def _run_host_rank_env(
    rank: int,
    world_size: int,
    port: int,
    orig_dir: str,
    quant_dir: str,
    out_dir: str | None,
    work_dir: str,
    train_path: str | None,
    val_path: str | None,
    guard_path: str | None,
    tcache_path: str | None,
    cfg_dict: dict[str, Any],
    env_overrides: dict[str, str],
    out_q: Any,
) -> None:
    import os
    for k, v in env_overrides.items():
        os.environ[k] = v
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
            text_path=train_path,
            val_path=val_path,
            guard_text_path=guard_path,
            teacher_cache_path=tcache_path,
            work_dir=work_dir,
            device="cpu",
            cfg=HealConfig(**cfg_dict),
            connect_timeout_s=30.0,
        )
        out_q.put({"ok": True, "rank": rank, "res": res.as_dict()})
    except BaseException as exc:
        import traceback
        out_q.put({"ok": False, "rank": rank, "error": str(exc), "tb": traceback.format_exc()})


def test_multihost_unequal_batch_rows_parity_and_asymmetric_layer_sync(tmp_path: Path):
    """batch_rows % world_size != 0 matches 1-host SHA-256 parity and asymmetric FITQ_HEAL_LAYER_SYNC does not deadlock."""
    orig_dir, quant_dir, _tcache = _build_tiny_moe_mixed_pair(tmp_path)
    vocab = int(json.loads((orig_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"])
    g = torch.Generator().manual_seed(303)
    tr_dir = _write_packed_calib_dir(tmp_path / "tr_uneq", torch.randint(0, vocab, (5, 16), generator=g))
    va_dir = _write_packed_calib_dir(tmp_path / "va_uneq", torch.randint(0, vocab, (3, 16), generator=g))

    cfg_dict = dict(
        steps=2, batch_rows=3, lr_max=2e-3, lr_min=2e-4, warmup_steps=1,
        seq_len=16, train_rows=5, val_rows=3, eval_every=2, seed=77,
        weight_mode="stream", micro_bs=1, ckpt_every=2, logit_chunk=64, eval_bs=1,
    )
    out_1h = tmp_path / "out_1h_uneq"
    res_1h = heal_checkpoint(
        orig_dir, quant_dir, out_dir=out_1h, in_place=False, text_path=tr_dir, val_path=va_dir,
        work_dir=tmp_path / "work_1h_uneq", device="cpu", cfg=HealConfig(**cfg_dict),
    )
    sha_1h = json.loads((out_1h / "fitq_manifest.json").read_text(encoding="utf-8"))["meta"]["weights_sha256"]

    out_2h = tmp_path / "out_2h_uneq"
    port = _free_tcp_port()
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_run_host_rank_env,
            args=(
                r, 2, port, str(orig_dir), str(quant_dir), str(out_2h),
                str(tmp_path / f"work_2h_uneq_r{r}"), str(tr_dir), str(va_dir), None, None,
                cfg_dict, {"FITQ_HEAL_LAYER_SYNC": "0" if r == 0 else "1"}, out_q,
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

    sha_2h = json.loads((out_2h / "fitq_manifest.json").read_text(encoding="utf-8"))["meta"]["weights_sha256"]
    assert sha_2h == sha_1h
    assert results[0]["best_val_kl"] == pytest.approx(res_1h.best_val_kl, abs=1e-6)

    # Also test asymmetric FITQ_HEAL_LAYER_SYNC with EVEN batch_rows=4, val_rows=4 (where tr_sync/va_sync
    # WOULD be enabled on rank 1 without peer_plans["layer_sync_enabled"] synchronization).
    cfg_even = {**cfg_dict, "batch_rows": 4, "val_rows": 4, "steps": 1, "eval_every": 1}
    va_even = _write_packed_calib_dir(tmp_path / "va_even", torch.randint(0, vocab, (4, 16), generator=g))
    port_ev = _free_tcp_port()
    out_q_ev = ctx.Queue()
    procs_ev = [
        ctx.Process(
            target=_run_host_rank_env,
            args=(
                r, 2, port_ev, str(orig_dir), str(quant_dir), None,
                str(tmp_path / f"work_2h_even_r{r}"), str(tr_dir), str(va_even), None, None,
                cfg_even, {"FITQ_HEAL_LAYER_SYNC": "0" if r == 0 else "1"}, out_q_ev,
            ),
        )
        for r in range(2)
    ]
    for p in procs_ev:
        p.start()
    for _ in range(2):
        m = out_q_ev.get(timeout=120.0)
        assert m["ok"], f"even asymmetric layer_sync failed on rank {m['rank']}: {m.get('error')}\n{m.get('tb')}"
    for p in procs_ev:
        p.join(timeout=30.0)
        assert p.exitcode == 0


def test_multihost_teacher_cache_invalidates_on_changed_calib_and_seq_len(tmp_path: Path):
    """Explicit --teacher-cache is NOT silently reused when --calib/--guard-calib or --seq-len changes."""
    from fitq.heal.teacher import load_teacher_cache

    orig_dir, quant_dir, _tcache = _build_tiny_moe_mixed_pair(tmp_path)
    vocab = int(json.loads((orig_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"])
    g = torch.Generator().manual_seed(404)
    tr_a = _write_packed_calib_dir(tmp_path / "tr_a", torch.randint(0, vocab, (4, 16), generator=g))
    va_a = _write_packed_calib_dir(tmp_path / "va_a", torch.randint(0, vocab, (2, 16), generator=g))
    tr_b = _write_packed_calib_dir(tmp_path / "tr_b", torch.randint(0, vocab, (4, 16), generator=g))
    gu_b = _write_packed_calib_dir(tmp_path / "gu_b", torch.randint(0, vocab, (2, 16), generator=g))
    tr_s12 = _write_packed_calib_dir(tmp_path / "tr_s12", torch.randint(0, vocab, (4, 12), generator=g))
    va_s12 = _write_packed_calib_dir(tmp_path / "va_s12", torch.randint(0, vocab, (2, 12), generator=g))

    tc_path = tmp_path / "shared_tc.pt"
    cfg_16 = dict(
        steps=1, batch_rows=2, lr_max=1e-3, lr_min=1e-4, warmup_steps=1,
        seq_len=16, train_rows=4, val_rows=2, guard_rows=2, eval_every=1, seed=77,
        weight_mode="stream", micro_bs=1, ckpt_every=2, logit_chunk=64, eval_bs=1,
    )

    def _run_2host(tr_p, va_p, gu_p, cfg_d):
        port = _free_tcp_port()
        ctx = mp.get_context("spawn")
        out_q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_run_host_rank_env,
                args=(
                    r, 2, port, str(orig_dir), str(quant_dir), None,
                    str(tmp_path / f"work_tc_r{r}"),
                    str(tr_p) if tr_p else None, str(va_p) if va_p else None,
                    str(gu_p) if gu_p else None, str(tc_path), cfg_d, {}, out_q,
                ),
            )
            for r in range(2)
        ]
        for p in procs:
            p.start()
        res_map = {}
        for _ in range(2):
            m = out_q.get(timeout=120.0)
            assert m["ok"], f"rank {m['rank']} failed: {m.get('error')}\n{m.get('tb')}"
            res_map[m["rank"]] = m["res"]
        for p in procs:
            p.join(timeout=30.0)
            assert p.exitcode == 0
        return res_map

    # Run 1: build teacher_cache with calib A (no guard)
    _run_2host(tr_a, va_a, None, cfg_16)
    tc1 = load_teacher_cache(tc_path)
    fp1 = tc1["meta"]["fingerprint"]
    assert tc1.get("guard_val") is None

    # Run 2: same --teacher-cache path, but new --calib B and --guard-calib -> must invalidate & rebuild with guard_val
    res2 = _run_2host(tr_b, va_a, gu_b, cfg_16)
    tc2 = load_teacher_cache(tc_path)
    assert tc2["meta"]["fingerprint"] != fp1
    assert tc2.get("guard_val") is not None
    assert res2[0]["guard_b0_kl"] is not None

    # Run 3: same --teacher-cache path, changed --seq-len 12 -> must invalidate & rebuild at seq_len=12
    cfg_12 = {**cfg_16, "seq_len": 12}
    _run_2host(tr_s12, va_s12, None, cfg_12)
    tc3 = load_teacher_cache(tc_path)
    assert int(tc3["train"]["ids"].shape[1]) == 12


def test_multihost_step0_srow_sha_catches_mid_shard_scale_mismatch(tmp_path: Path, monkeypatch):
    """Step-0 srow_sha hashes actual initial scales and catches mid-shard scale divergence even when quant_fp matches."""
    from fitq.heal import multi_host as mh
    from fitq.heal.engine import Fitq2SRowHealer
    from fitq.heal.patcher import patch_fitq2_srow

    orig_dir, quant_dir, _tcache = _build_tiny_moe_mixed_pair(tmp_path)
    quant_mid = tmp_path / "quant_mid_mutated"

    # Build a valid FITQ 2.0 checkpoint with one perturbed s_row scale tensor
    with Fitq2SRowHealer(orig_dir, quant_dir, device=torch.device("cpu"), quiet=True) as h_tmp:
        scales = h_tmp.export_all_scales_fp32()
    first_key = sorted(scales)[0]
    scales[first_key] = scales[first_key] * 1.25 + 0.01
    patch_fitq2_srow(quant_dir, quant_mid, scales, in_place=False, write_sha256=False)

    # Confirm srow_param_checksum (all-zero delta) is identical, while _scales_dict_sha256 detects the mutation!
    with Fitq2SRowHealer(orig_dir, quant_dir, device=torch.device("cpu"), quiet=True) as h0, \
         Fitq2SRowHealer(orig_dir, quant_mid, device=torch.device("cpu"), quiet=True) as h1:
        assert h0.srow_param_checksum(h0.srow_parameters()) == h1.srow_param_checksum(h1.srow_parameters())
        sha0 = mh._scales_dict_sha256(h0.export_all_scales_fp32())
        sha1 = mh._scales_dict_sha256(h1.export_all_scales_fp32())
        assert sha0 != sha1

    # Simulate a multi-GB shard where the mutated s_row sits outside the 64 KiB head/tail fingerprint window
    monkeypatch.setattr(mh, "_quant_checkpoint_digest", lambda _p: "identical_head_tail_digest")

    vocab = int(json.loads((orig_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"])
    g = torch.Generator().manual_seed(505)
    tr_dir = _write_packed_calib_dir(tmp_path / "tr_mid", torch.randint(0, vocab, (4, 16), generator=g))
    va_dir = _write_packed_calib_dir(tmp_path / "va_mid", torch.randint(0, vocab, (2, 16), generator=g))
    cfg = HealConfig(
        steps=1, batch_rows=2, lr_max=1e-3, lr_min=1e-4, warmup_steps=1,
        seq_len=16, train_rows=4, val_rows=2, eval_every=1, seed=77,
        weight_mode="stream", micro_bs=1, ckpt_every=2, logit_chunk=64, eval_bs=1,
    )

    port = _free_tcp_port()
    errs: list[BaseException] = []

    def _run_thr(r: int, qd: Path):
        try:
            mh.heal_checkpoint_multi_host(
                orig_dir, qd, rank=r, world_size=2, master_addr="127.0.0.1", master_port=port,
                text_path=tr_dir, val_path=va_dir, work_dir=tmp_path / f"work_mid_r{r}",
                device="cpu", cfg=cfg, connect_timeout_s=15.0,
            )
        except BaseException as exc:
            errs.append(exc)

    t0 = threading.Thread(target=_run_thr, args=(0, quant_dir), daemon=True)
    t1 = threading.Thread(target=_run_thr, args=(1, quant_mid), daemon=True)
    t0.start()
    t1.start()
    t0.join(timeout=60.0)
    t1.join(timeout=60.0)
    assert len(errs) == 2
    assert all("Step-0 multi-host checkpoint parity mismatch" in str(e) for e in errs)
    assert all(sha0[:12] in str(e) and sha1[:12] in str(e) for e in errs)


def _run_cli_rank(argv: list[str], out_q: Any, rank: int) -> None:
    try:
        rc = heal_cli.main(argv)
        out_q.put({"rank": rank, "rc": rc})
    except BaseException as exc:
        import traceback
        out_q.put({"rank": rank, "rc": -1, "err": str(exc), "tb": traceback.format_exc()})


def test_multihost_personalize_in_place_non_shared_hosts(tmp_path: Path):
    """--personalize --in-place across non-shared hosts succeeds without false step-0 rollback sidecar mismatch."""
    import shutil

    orig_dir, quant_dir, _tcache = _build_tiny_moe_mixed_pair(tmp_path)
    quant_r0 = tmp_path / "host0_quant"
    quant_r1 = tmp_path / "host1_quant"
    shutil.copytree(quant_dir, quant_r0)
    shutil.copytree(quant_dir, quant_r1)

    vocab = int(json.loads((orig_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"])
    g = torch.Generator().manual_seed(606)
    pers_dir = _write_packed_calib_dir(tmp_path / "pers_calib", torch.randint(0, vocab, (4, 16), generator=g))
    guard_dir = _write_packed_calib_dir(tmp_path / "guard_calib_p", torch.randint(0, vocab, (2, 16), generator=g))

    port = _free_tcp_port()
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    common = [
        "--personalize", str(pers_dir), "--guard-calib", str(guard_dir), "--in-place",
        "--device", "cpu", "--weight-mode", "stream",
        "--steps", "1", "--batch-rows", "2", "--train-rows", "2", "--val-rows", "2", "--guard-rows", "2",
        "--seq-len", "16", "--eval-every", "1", "--micro-bs", "1", "--eval-bs", "1", "--logit-chunk", "64",
        "--world-size", "2", "--master-addr", "127.0.0.1", "--master-port", str(port),
    ]
    p0 = ctx.Process(target=_run_cli_rank, args=([str(orig_dir), str(quant_r0), "--rank", "0", "--work", str(tmp_path / "w0"), *common], out_q, 0))
    p1 = ctx.Process(target=_run_cli_rank, args=([str(orig_dir), str(quant_r1), "--rank", "1", "--work", str(tmp_path / "w1"), *common], out_q, 1))
    p0.start()
    p1.start()
    res = [out_q.get(timeout=120.0) for _ in range(2)]
    p0.join(timeout=30.0)
    p1.join(timeout=30.0)
    assert all(m["rc"] == 0 for m in res), f"CLI failed: {res!r}"
    assert (quant_r0 / "pre_personal_heal_rollback.safetensors").is_file()
    assert not (quant_r1 / "pre_personal_heal_rollback.safetensors").exists()
    verify_target(quant_r0, write_sha256=False, check_payloads=True, require_folder_files=True)


def test_multihost_resolves_hf_repo_id_and_handles_readonly_teacher_cache_dir(tmp_path: Path, monkeypatch):
    """heal_checkpoint_multi_host resolves HF repo IDs via resolve_model_dir and tolerates read-only teacher cache dirs."""
    from fitq import plan as plan_mod
    from fitq.heal.teacher import save_teacher_cache

    orig_dir, quant_dir, tc_obj = _build_tiny_moe_mixed_pair(tmp_path)
    resolved_calls: list[str] = []

    def _fake_resolve(spec):
        resolved_calls.append(str(spec))
        assert str(spec) == "fake-org/tiny-moe"
        return orig_dir

    monkeypatch.setattr(plan_mod, "resolve_model_dir", _fake_resolve)

    # Rank 0 has a valid teacher_cache + meta; Rank 1 has an identical copy in a read-only dir WITHOUT .meta.json
    # so rank 1 exercises the non-shared sidecar write path under OSError (PermissionError).
    tc_r0_dir = tmp_path / "tc_r0"
    tc_r0_dir.mkdir()
    tc_r0 = tc_r0_dir / "teacher_cache.pt"
    save_teacher_cache(tc_obj, tc_r0)

    ro_dir = tmp_path / "ro_tc_r1"
    ro_dir.mkdir()
    ro_tc = ro_dir / "teacher_cache.pt"
    ro_tc.write_bytes(tc_r0.read_bytes())
    seq_len = int(tc_obj["train"]["ids"].shape[1])
    tr_rows = int(tc_obj["train"]["ids"].shape[0])
    va_rows = int(tc_obj["val"]["ids"].shape[0])
    ro_dir.chmod(0o555)
    try:
        cfg = HealConfig(
            steps=1, batch_rows=2, lr_max=1e-3, lr_min=1e-4, warmup_steps=1,
            seq_len=seq_len, train_rows=tr_rows, val_rows=va_rows, eval_every=1, seed=77,
            weight_mode="stream", micro_bs=1, ckpt_every=2, logit_chunk=64, eval_bs=1,
        )
        port = _free_tcp_port()
        errs: list[BaseException] = []
        outs: dict[int, Any] = {}

        def _run(r: int):
            try:
                outs[r] = heal_checkpoint_multi_host(
                    "fake-org/tiny-moe",
                    quant_dir,
                    rank=r,
                    world_size=2,
                    master_addr="127.0.0.1",
                    master_port=port,
                    teacher_cache_path=(tc_r0 if r == 0 else ro_tc),
                    work_dir=tmp_path / f"work_ro_r{r}",
                    device="cpu",
                    cfg=cfg,
                    connect_timeout_s=15.0,
                )
            except BaseException as exc:
                errs.append(exc)

        t0 = threading.Thread(target=_run, args=(0,), daemon=True)
        t1 = threading.Thread(target=_run, args=(1,), daemon=True)
        t0.start()
        t1.start()
        t0.join(timeout=60.0)
        t1.join(timeout=60.0)
        assert not errs, f"unexpected error: {errs!r}"
        assert len(outs) == 2 and outs[0].ok and outs[1].ok
        assert resolved_calls == ["fake-org/tiny-moe", "fake-org/tiny-moe"]
    finally:
        ro_dir.chmod(0o755)
