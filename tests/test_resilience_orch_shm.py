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
