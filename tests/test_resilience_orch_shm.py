# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Resilience tests for fail-fast shard orchestration and SharedExpertStore quota recovery."""
from __future__ import annotations

import errno
from pathlib import Path
import subprocess
import sys
import time

import pytest
import torch

from fitq.convert import shared_experts as se
from fitq.convert.runtime.subprocess_orch import run_parallel_shard_merge
from fitq.convert.shared_experts import SharedExpertStore, SharedTensorSpec


def test_subprocess_orch_fail_fast_kills_lagging_siblings(tmp_path: Path):
    """When any worker shard exits non-zero, live siblings are terminated within < 2s."""
    t0 = time.monotonic()
    spawned: list[subprocess.Popen] = []

    def _fake_spawn(_mod, argv, extra_env=None):
        code = "import time; time.sleep(30)" if argv == ["slow"] else "import sys; sys.exit(2)"
        p = subprocess.Popen([sys.executable, "-c", code])
        spawned.append(p)
        return p

    stage = {
        "name": "sensitivity",
        "module": "fitq.budget.fisher_sens",
        "multi_gpu": {
            "gpus": ["0", "1"],
            "shards": [
                {"gpu": "0", "argv": ["slow"], "out": str(tmp_path / "s0")},
                {"gpu": "1", "argv": ["fail"], "out": str(tmp_path / "s1")},
            ],
            "merge_argv": ["--merge", str(tmp_path / "s0"), str(tmp_path / "s1"), "--out", str(tmp_path / "out")],
        },
    }
    rc = run_parallel_shard_merge(
        stage,
        spawn_stage_fn=_fake_spawn,
        run_stage_fn=lambda *a, **kw: 0,
        shm_root=tmp_path,
        error_cls=RuntimeError,
    )
    dt = time.monotonic() - t0
    assert rc == 2
    assert dt < 2.0, f"fail-fast took {dt:.2f}s instead of killing slow sibling immediately"
    assert all(p.poll() is not None for p in spawned)


def test_shared_experts_edquot_enospc_evict_retry_and_standin_eviction(tmp_path: Path, monkeypatch):
    """SharedExpertStore evicts *_std_* at chunk boundaries, recovers transient EDQUOT/ENOSPC, and falls back on tiny shm."""
    st = SharedExpertStore(tmp_path / "shx_eq", sig="eq23", is_shm=False, is_lead=True, max_blobs=2)
    spec = [SharedTensorSpec("w", (4, 8), torch.float32)]
    w0 = torch.randn(4, 8)
    w1 = torch.randn(4, 8)
    st.get_or_create("L000", spec, lambda d: d["w"].copy_(w0))
    st.get_or_create("L000_std_fq3_eq", spec, lambda d: d["w"].copy_(w1))
    assert (tmp_path / "shx_eq" / "L000.bin").is_file()
    assert (tmp_path / "shx_eq" / "L000_std_fq3_eq.bin").is_file()

    # 1. evict_standin_blobs removes *_std_*.bin while keeping L000.bin intact
    freed = st.evict_standin_blobs()
    assert freed > 0
    assert not (tmp_path / "shx_eq" / "L000_std_fq3_eq.bin").exists()
    assert (tmp_path / "shx_eq" / "L000.bin").is_file()

    # 2. Transient EDQUOT (122) on first preallocate evicts L000.bin and succeeds on retry
    orig_prealloc = se._preallocate_fd
    fail_edquot = [True]

    def _flaky_edquot(fd, nbytes):
        if fail_edquot[0]:
            fail_edquot[0] = False
            raise OSError(errno.EDQUOT, "Disk quota exceeded")
        return orig_prealloc(fd, nbytes)

    monkeypatch.setattr(se, "_preallocate_fd", _flaky_edquot)
    monkeypatch.setattr(se.time, "sleep", lambda _s: None)
    ro, created = st.get_or_create("L001", spec, lambda d: d["w"].copy_(w1))
    assert created is True
    assert torch.equal(ro["w"], w1)
    assert not (tmp_path / "shx_eq" / "L000.bin").exists()

    # 3. Transient ENOSPC (28) also evicts oldest blob (L001.bin) and succeeds on retry
    fail_enospc = [True]

    def _flaky_enospc(fd, nbytes):
        if fail_enospc[0]:
            fail_enospc[0] = False
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_prealloc(fd, nbytes)

    monkeypatch.setattr(se, "_preallocate_fd", _flaky_enospc)
    ro2, created2 = st.get_or_create("L002", spec, lambda d: d["w"].copy_(w0))
    assert created2 is True
    assert torch.equal(ro2["w"], w0)
    assert not (tmp_path / "shx_eq" / "L001.bin").exists()

    # 4. Persistent EDQUOT on non-shm disk store re-raises cleanly with zero leftover temp blobs
    monkeypatch.setattr(
        se,
        "_preallocate_fd",
        lambda fd, n: (_ for _ in ()).throw(OSError(errno.EDQUOT, "Disk quota exceeded")),
    )
    with pytest.raises(OSError) as ei:
        st.get_or_create("L003", spec, lambda d: d["w"].copy_(w0))
    assert ei.value.errno == errno.EDQUOT
    assert list((tmp_path / "shx_eq").glob("L003.bin.*.tmp")) == []

    # 5. Persistent EDQUOT on is_shm=True falls back cleanly to a private CPU buffer (zero crash, zero .tmp)
    st_shm = SharedExpertStore(tmp_path / "shx_tiny_shm", sig="eq23_shm", is_shm=True, is_lead=True, max_blobs=2)
    with pytest.warns(RuntimeWarning, match="private CPU buffer"):
        priv, created_priv = st_shm.get_or_create("L004", spec, lambda d: d["w"].copy_(w1))
    assert created_priv is False
    assert torch.equal(priv["w"], w1)
    assert list((tmp_path / "shx_tiny_shm").glob("L004.bin.*.tmp")) == []
    with pytest.warns(RuntimeWarning, match="private CPU buffer"):
        priv_s, created_s = st_shm.get_or_create_striped(
            "L005",
            spec,
            lambda d, k, n: d["w"][k::n].copy_(w0[k::n]),
            sh_idx=0,
            sh_num=2,
        )
    assert created_s is False
    assert torch.equal(priv_s["w"], w0)
    assert not (tmp_path / "shx_tiny_shm" / "L005.striped.tmp").exists()


def test_shared_experts_explicit_lifecycle_preserves_active_blobs_on_edquot(tmp_path: Path, monkeypatch):
    """When max_blobs=None (driver explicit commit-unlink mode), EDQUOT never unlinks active peer blobs."""
    st = SharedExpertStore(tmp_path / "shx_driver", sig="drv26", is_shm=True, is_lead=True, max_blobs=None)
    spec = [SharedTensorSpec("w", (4, 8), torch.float32)]
    w0 = torch.randn(4, 8)
    w1 = torch.randn(4, 8)
    st.get_or_create("L002", spec, lambda d: d["w"].copy_(w0))
    assert (tmp_path / "shx_driver" / "L002.bin").is_file()

    monkeypatch.setattr(
        se,
        "_preallocate_fd",
        lambda fd, n: (_ for _ in ()).throw(OSError(errno.EDQUOT, "Disk quota exceeded")),
    )
    monkeypatch.setattr(se.time, "sleep", lambda _s: None)
    with pytest.warns(RuntimeWarning, match="private CPU buffer"):
        priv, created = st.get_or_create("L005", spec, lambda d: d["w"].copy_(w1))
    assert created is False
    assert torch.equal(priv["w"], w1)
    assert (tmp_path / "shx_driver" / "L002.bin").is_file()


def test_shared_experts_prepop_and_moe_window_respect_shm_quota_and_stream_reservation(tmp_path: Path):
    """MoE window clamping, prepop headroom, and auto-shm streams never overbook /dev/shm."""
    from fitq.convert.assembly import resolve_auto_stream_roots
    from fitq.convert.pipe_accel import effective_moe_window, resolve_moe_window_plan
    from fitq.convert.shared_experts import SharedExpertPrepopulator

    gib = 1 << 30
    layer_b = int(25.3 * gib)

    # 1. On 124 GiB /dev/shm (e.g. 100 GiB usrquota) with 25.3 GiB/layer shared experts, clamp window 3 -> 2
    #    so peak /dev/shm stays <= 3 blobs (2 open + 1 prepop = 75.9 GiB <= 93 GiB).
    plan_124 = resolve_moe_window_plan(
        is_moe=True,
        expert_workers=True,
        mode="streamed",
        up_on=False,
        layer_diag_on=False,
        looped=False,
        record_to=None,
        dense_only=False,
        n_todo=40,
        explicit_pipeline=0,
        est_calls_bytes=20 * gib,
        est_layer_raw_bytes=layer_b,
        capd=tmp_path,
        n_gpus=4,
        auto_shm_active=False,
        shared_expert_shm_bytes=layer_b,
        avail_ram_fn=lambda: 220 * gib,
        free_disk_fn=lambda _p: 1300 * gib,
        free_shm_fn=lambda: 124 * gib,
        total_shm_fn=lambda: 124 * gib,
        env_enabled=True,
    )
    assert plan_124.enabled is True
    assert plan_124.window == 2

    # 2. On 250 GiB /dev/shm, 25.3 GiB/layer easily fits window=3 + prepop (101 GiB <= 187.5 GiB).
    plan_250 = resolve_moe_window_plan(
        is_moe=True,
        expert_workers=True,
        mode="streamed",
        up_on=False,
        layer_diag_on=False,
        looped=False,
        record_to=None,
        dense_only=False,
        n_todo=40,
        explicit_pipeline=0,
        est_calls_bytes=20 * gib,
        est_layer_raw_bytes=layer_b,
        capd=tmp_path,
        n_gpus=4,
        auto_shm_active=False,
        shared_expert_shm_bytes=layer_b,
        avail_ram_fn=lambda: 400 * gib,
        free_disk_fn=lambda _p: 1300 * gib,
        free_shm_fn=lambda: 250 * gib,
        total_shm_fn=lambda: 250 * gib,
        env_enabled=True,
    )
    assert plan_250.window == 3
    win_clamped, why_clamped = effective_moe_window(
        plan_250,
        measured_calls_bytes=20 * gib,
        est_layer_raw_bytes=layer_b,
        capd=tmp_path,
        shared_expert_shm_bytes=layer_b,
        avail_ram_fn=lambda: 400 * gib,
        free_disk_fn=lambda _p: 1300 * gib,
        free_shm_fn=lambda: 124 * gib,
        total_shm_fn=lambda: 124 * gib,
    )
    assert win_clamped == 2 and why_clamped == "shm_clamped"

    # 3. SharedExpertPrepopulator caps live + prepop <= 75% of tmpfs total on is_shm=True.
    class _DummyArch:
        def prepopulate_shared_experts(self, l, store, *, compute_device="cpu"):
            return True

    st_dir2 = tmp_path / "shx_prepop_gib"
    st_dir2.mkdir()
    for nm in ("L002.bin", "L003.bin"):
        with open(st_dir2 / nm, "wb") as fh:
            fh.truncate(layer_b)
    st_pre2 = SharedExpertStore(st_dir2, sig="pre26g", is_shm=True, is_lead=True, max_blobs=None)
    pre2 = SharedExpertPrepopulator(
        _DummyArch(),
        st_pre2,
        est_layer_bytes=layer_b,
        shm_free_override=70 * gib,
        avail_ram_override=200 * gib,
    )
    pre2._shm_total_override = 124 * gib
    assert pre2._has_headroom() is True  # 50.6 + 25.3 = 75.9 <= 93.0 GiB
    with open(st_dir2 / "L004.bin", "wb") as fh:
        fh.truncate(layer_b)
    assert pre2._has_headroom() is False  # 75.9 + 25.3 = 101.2 > 93.0 GiB -> skips cleanly!
    pre2.close()

    # 4. resolve_auto_stream_roots subtracts shared_experts reservation so /dev/shm is never double-booked.
    work_d = tmp_path / "work_res"
    work_d.mkdir()
    shm_fake = tmp_path / "fake_shm"
    shm_fake.mkdir()
    _, shm_picked = resolve_auto_stream_roots(
        stream_dirs=None,
        tdir=work_d,
        work=work_d,
        sig="s26",
        est_stream_bytes=20 * gib,  # two_par = 40 GiB
        shm_root=shm_fake,
        shm_free_override=90 * gib,
        shm_reserved_bytes=50 * gib,  # leaves 40 GiB < 40 + 8 GiB headroom -> falls back to disk!
        avail_ram_override=220 * gib,
        log=lambda _m: None,
    )
    assert shm_picked is None
    _, shm_picked_ok = resolve_auto_stream_roots(
        stream_dirs=None,
        tdir=work_d,
        work=work_d,
        sig="s26",
        est_stream_bytes=20 * gib,  # two_par = 40 GiB
        shm_root=shm_fake,
        shm_free_override=120 * gib,
        shm_reserved_bytes=50 * gib,  # leaves 70 GiB >= 48 GiB -> fits cleanly!
        avail_ram_override=220 * gib,
        log=lambda _m: None,
    )
    assert shm_picked_ok is not None


def test_worker_layer_cache_uses_decoded_expert_bytes_and_prepares_before_build(tmp_path: Path, monkeypatch):
    """_est_layer_bytes uses decoded BF16 expert size (not 4-bit MXFP4 raw size) and evicts before build."""
    import types

    from fitq.convert import driver_workers as dw
    from fitq.convert.shared_experts import SharedExpertPrepopulator

    gib = 1 << 30
    # Simulate an MXFP4 40L x 384E model: raw checkpoint layer ~6.5 GiB, decoded BF16 experts ~25.3 GiB.
    class _FakeSt:
        class caps:
            experts_gated = True

        def value(self, _tc, k):
            return {"num_experts": 384, "expert_width": 1536, "hidden_size": 7168}.get(k)

    class _FakeArch:
        moe = True
        dtype = torch.bfloat16
        st = _FakeSt()
        tc = {}
        offload_experts = "auto"

        def prepopulate_shared_experts(self, l, store, *, compute_device="cpu"):
            return True

    arch = _FakeArch()
    monkeypatch.setattr(dw, "estimate_layer_raw_bytes", lambda _a, _l: int(6.5 * gib))
    monkeypatch.setattr(dw, "available_host_ram_bytes", lambda **_kw: 220 * gib)
    monkeypatch.setattr(dw.torch.cuda, "is_available", lambda: True)
    # 64 GiB GPU with 62 GiB free: 25.3 GiB decoded -> 3 * 25.3 = 75.9 > 62 -> MUST return 1 slot (not 3!).
    monkeypatch.setattr(dw, "_cap_mem_get_info", lambda _dev: (62 * gib, 64 * gib))

    ns = types.SimpleNamespace(worker=False, expert_workers=True, capture_shards=4, mode="streamed", lead_claim_idle_min=5.0)
    wc = dw.WorkerCoordinator(
        a=ns, arch=arch, st=arch.st, ctx=None, hsrc=None, dev="cuda:0",
        work=tmp_path, tdir=tmp_path, capd=tmp_path, sig="s27",
        todo=list(range(40)), last_app=39, ends_too=True, mtp_choice=None,
        head_choice=None, clock=None, t0=0.0, log=lambda _m: None,
        worker_active=lambda: None, shared_store_cls=None, dense_part_fn=None,
        cap_coord=None, lead_gate_fn=lambda: True,
    )
    assert wc._est_layer_bytes(0) > 23 * gib
    assert wc._max_cache_slots(1) == 1

    # On a 141 GiB GPU (130 GiB free) with ample host RAM, 3 * 25.3 = 75.9 <= 130 -> allows 2+ slots cleanly.
    monkeypatch.setattr(dw, "available_host_ram_bytes", lambda **_kw: 512 * gib)
    monkeypatch.setattr(dw, "_cap_mem_get_info", lambda _dev: (130 * gib, 141 * gib))
    assert wc._max_cache_slots(1) >= 2

    # Back to 64 GiB GPU: prepare_for_layer(1) MUST evict L000 and call gc.collect() BEFORE empty_cache().
    monkeypatch.setattr(dw, "_cap_mem_get_info", lambda _dev: (36 * gib, 64 * gib))
    events: list[str] = []
    orig_gc = dw.gc.collect
    monkeypatch.setattr(dw.gc, "collect", lambda: (events.append("gc"), orig_gc())[1])
    monkeypatch.setattr(dw.torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    wc._cache_lru[0] = object()
    assert wc.prepare_for_layer(1) is True
    assert 0 not in wc._cache_lru
    assert events[:2] == ["gc", "empty_cache"]
    wc.close()

    # SharedExpertPrepopulator skips unused CPU unpack once L000 built on GPU without offloading under auto.
    st_pre = SharedExpertStore(tmp_path / "shx_auto", sig="s27p", is_shm=False, is_lead=True)
    arch._ever_offloaded_experts = False
    pre = SharedExpertPrepopulator(arch, st_pre, est_layer_bytes=1024, avail_ram_override=200 * gib)
    assert pre.submit(1) is False
    arch._ever_offloaded_experts = True
    assert pre.submit(1) is True
    pre.close()


def test_wide_hout_dense_only_flips_cpu_cholesky_to_gpu_across_vram_tiers(tmp_path: Path, monkeypatch):
    """MoE dense rounding skips routed experts ONLY when doing so flips wide 2D H_out from CPU to GPU."""
    import types

    from fitq.convert import driver_workers as dw

    gib = 1 << 30

    class _FakeSt:
        class caps:
            experts_gated = True

        def value(self, _tc, k):
            return {"num_experts": 384, "expert_width": 1536, "hidden_size": 7168}.get(k)

    class _FakeArch:
        moe = True
        dtype = torch.bfloat16
        st = _FakeSt()
        tc = {}

    arch = _FakeArch()
    monkeypatch.setattr(dw, "estimate_layer_raw_bytes", lambda _a, _l: int(6.5 * gib))
    monkeypatch.setattr(dw.torch.cuda, "is_available", lambda: True)
    ns = types.SimpleNamespace(worker=True, expert_workers=True, capture_shards=4, mode="streamed", lead_claim_idle_min=5.0)
    wc = dw.WorkerCoordinator(
        a=ns, arch=arch, st=arch.st, ctx=None, hsrc=None, dev="cuda:0",
        work=tmp_path, tdir=tmp_path, capd=tmp_path, sig="s28",
        todo=list(range(40)), last_app=39, ends_too=True, mtp_choice=None,
        head_choice=None, clock=None, t0=0.0, log=lambda _m: None,
        worker_active=lambda: None, shared_store_cls=None, dense_part_fn=None,
        cap_coord=None, lead_gate_fn=lambda: True,
    )
    wide_hd = {"attn.wq_b": torch.empty((32768, 32768), device="meta")}
    narrow_hd = {"attn.wo": torch.empty((7168, 7168), device="meta")}

    # 64 GiB GPU: 32768x32768 needs ~40 GiB total -> fits WITHOUT 23.6 GiB experts, spills WITH them -> True!
    monkeypatch.setattr(dw, "_cap_mem_get_info", lambda _d: (60 * gib, 64 * gib))
    assert wc._should_use_dense_only_for_wide_hout(0, wide_hd) is True
    assert wc._should_use_dense_only_for_wide_hout(0, narrow_hd) is False

    # 24 GiB GPU: 32768x32768 spills to host RAM either way -> False (no wasted reload).
    monkeypatch.setattr(dw, "_cap_mem_get_info", lambda _d: (22 * gib, 24 * gib))
    assert wc._should_use_dense_only_for_wide_hout(0, wide_hd) is False

    # 96 GiB GPU: 32768x32768 fits WITH experts loaded (96 - 4 - 23.6 = 68.4 >= 40) -> False (keeps cache).
    monkeypatch.setattr(dw, "_cap_mem_get_info", lambda _d: (90 * gib, 96 * gib))
    assert wc._should_use_dense_only_for_wide_hout(0, wide_hd) is False
    wc.close()


def test_device_call_cache_skips_oversized_spilled_calls_upfront_and_expandable_segments(monkeypatch):
    """DeviceCallCache refuses uncacheable streams upfront (0 VRAM allocated) and subprocess_env sets expandable_segments."""
    import sys

    from fitq.convert.runtime import streamio, subprocess_orch

    gib = 1 << 30

    class _FakeSpilled:
        def __init__(self, shard_bytes):
            self.shards = [{"bytes": b} for b in shard_bytes]

        def __iter__(self):
            yield (torch.zeros(4, 4),)
            yield (torch.ones(4, 4),)

    monkeypatch.setattr(streamio, "_cuda", lambda _dev: True)
    monkeypatch.setattr(streamio, "_cuda_mem_budget", lambda _dev: (32 * gib, 64 * gib))
    monkeypatch.setattr(streamio, "calls_on", lambda calls, _dev: iter(calls))

    # 36 GiB SpilledCalls > 16 GiB max_cap -> MUST abort upfront without caching any tensors!
    dcc = streamio.DeviceCallCache("cuda:0", enabled=True)
    got = list(dcc.iter_calls(_FakeSpilled([9 * gib] * 4)))
    assert len(got) == 2
    assert dcc.aborted is True
    assert dcc.ready is False
    assert dcc.cached_bytes == 0

    # Small 2 GiB SpilledCalls <= 16 GiB budget -> caches cleanly!
    dcc_ok = streamio.DeviceCallCache("cuda:0", enabled=True)
    got_ok = list(dcc_ok.iter_calls(_FakeSpilled([512 << 20] * 4)))
    assert len(got_ok) == 2
    assert dcc_ok.ready is True
    assert dcc_ok.aborted is False

    # FITQ_CALL_CACHE=0 MUST disable caching even when caller passes enabled=True.
    monkeypatch.setenv("FITQ_CALL_CACHE", "0")
    assert streamio.DeviceCallCache("cuda:0", enabled=True).enabled is False
    monkeypatch.delenv("FITQ_CALL_CACHE", raising=False)

    # subprocess_env defaults PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True on Linux non-ROCm (preserves user override).
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(subprocess_orch, "_on_rocm", lambda: False)
    env = subprocess_orch.subprocess_env()
    if sys.platform.startswith("linux"):
        assert env.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    assert subprocess_orch.subprocess_env().get("PYTORCH_CUDA_ALLOC_CONF") == "max_split_size_mb:128"


def test_driver_resume_stream_verify_runs_on_lead_only():
    """Workers must not re-run verify_active_streams_for_resume while lead is already capturing/punching."""
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "fitq" / "convert" / "driver.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            has_call = any(
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id == "verify_active_streams_for_resume"
                for stmt in node.body
            )
            if has_call:
                test_src = ast.unparse(node.test)
                assert "not a.worker" in test_src, f"expected 'not a.worker' guard on resume stream verify, got: {test_src}"
                found = True
    assert found is True
