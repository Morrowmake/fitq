# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU tests for cgroup-aware /dev/shm stream routing, per-layer/per-slice stream reclaim, and fail-closed resume."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import types

import pytest
import torch

from fitq.convert import driver
from fitq.convert.runtime import capshard
from fitq.convert.runtime.stream_budget import (
    SHM_STREAMS_PREFIX,
    compute_effective_shm_budget,
    file_allocated_bytes,
    probe_cgroup_headroom_bytes,
    reclaim_dead_parity_streams,
    resolve_cgroup_aware_stream_roots,
    stream_allocated_bytes,
    supports_hole_punch,
    verify_active_streams_for_resume,
)
from fitq.convert.runtime.streamio import RowReader, RowWriter, punch
from fitq.convert.runtime.workers import Stream, check_placement
from fitq.format.container import MANIFEST_NAME
from fitq.verify import verify_target


def _mk_cgroup_v2(root: Path, name: str, *, lim: int, cur: int, stat: str | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "memory.max").write_text(str(int(lim)), encoding="ascii")
    (d / "memory.current").write_text(str(int(cur)), encoding="ascii")
    if stat is not None:
        (d / "memory.stat").write_text(stat, encoding="ascii")
    return d


def _mk_meminfo(path: Path, avail_bytes: int, total_bytes: int | None = None) -> Path:
    tot = max(int(avail_bytes), int(total_bytes or avail_bytes))
    path.write_text(
        f"MemTotal:       {tot // 1024} kB\nMemAvailable:   {int(avail_bytes) // 1024} kB\n",
        encoding="ascii",
    )
    return path


def _make_tiny_llama_hf_model(model_dir: Path, *, n_layers: int = 3, hidden: int = 128, vocab: int = 64) -> Path:
    """Create a tiny valid BF16 Llama HF safetensors model for fast CPU end-to-end driver tests."""
    from safetensors.torch import save_file

    model_dir.mkdir(parents=True, exist_ok=True)
    inter = hidden * 2
    g = torch.Generator().manual_seed(17)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 256}), encoding="utf-8")
    (model_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"vocab": {}}}), encoding="utf-8")
    (model_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

    def _w(shape):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _w((vocab, hidden)),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": _w((vocab, hidden)),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[p + "self_attn.q_proj.weight"] = _w((hidden, hidden))
        tensors[p + "self_attn.k_proj.weight"] = _w((hidden, hidden))
        tensors[p + "self_attn.v_proj.weight"] = _w((hidden, hidden))
        tensors[p + "self_attn.o_proj.weight"] = _w((hidden, hidden))
        tensors[p + "mlp.gate_proj.weight"] = _w((inter, hidden))
        tensors[p + "mlp.up_proj.weight"] = _w((inter, hidden))
        tensors[p + "mlp.down_proj.weight"] = _w((hidden, inter))
    save_file(tensors, str(model_dir / "model.safetensors"))
    return model_dir


def _make_calib_dir(calib_dir: Path, *, rows: int = 16, seq_len: int = 32, vocab: int = 64) -> Path:
    calib_dir.mkdir(parents=True, exist_ok=True)
    ids = torch.randint(0, vocab, (rows, seq_len), generator=torch.Generator().manual_seed(23), dtype=torch.int64)
    torch.save(ids, calib_dir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (calib_dir / "manifest.json").write_text(
        json.dumps({
            "format": "fitq-calib-ingest/1",
            "text_id": f"sc_{sha[:12]}",
            "rows": rows,
            "base_rows": rows,
            "seq_len": seq_len,
            "files": {"tokens.pt": {"rows": rows, "seq_len": seq_len, "ids_sha256": sha}},
        }),
        encoding="utf-8",
    )
    return calib_dir


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cgroup_v2_memory_max_bounds_shm_stream_budget(tmp_path: Path, monkeypatch):
    """Cgroup v2 memory.max prevents /dev/shm near-OOM while allowing safe routing when cgroup fits."""
    monkeypatch.delenv("FITQ_SHM_STREAMS", raising=False)
    monkeypatch.delenv("FITQ_MAX_HOST_RAM_BYTES", raising=False)

    fake_shm = tmp_path / "shm"
    fake_shm.mkdir()
    mi = _mk_meminfo(tmp_path / "meminfo", avail_bytes=380 << 30, total_bytes=500 << 30)
    cg_root = tmp_path / "cgroup"
    # Direct root limits are checked in addition to the synthetic scopes below.
    monkeypatch.setattr("fitq.convert.runner._CGROUP_V2_MAX_PATH", cg_root / "memory.max")
    monkeypatch.setattr("fitq.convert.runner._CGROUP_V2_CUR_PATH", cg_root / "memory.current")
    monkeypatch.setattr("fitq.convert.runner._CGROUP_V1_LIM_PATH", tmp_path / "missing")

    # Case 1: 154 GiB cgroup (145 GiB headroom after discounting clean inactive_file), 207 GiB /dev/shm free,
    # 109 GiB 2-parity streams -> MUST refuse /dev/shm and fall back to disk (preventing 134/154 GiB near-OOM!).
    _mk_cgroup_v2(
        cg_root,
        "tight.scope",
        lim=154 << 30,
        cur=29 << 30,
        stat=f"anon {9 << 30}\nfile {20 << 30}\ninactive_file {20 << 30}\nshmem 0\n",
    )
    pcg_tight = tmp_path / "proc_tight.cgroup"
    pcg_tight.write_text("0::/tight.scope\n", encoding="ascii")

    tdir_tight = tmp_path / "tdir_tight"
    work_tight = tmp_path / "work_tight"
    tdir_tight.mkdir()
    work_tight.mkdir()
    logs_tight: list[str] = []
    roots_tight, shm_tight = resolve_cgroup_aware_stream_roots(
        stream_dirs=None,
        tdir=tdir_tight,
        work=work_tight,
        sig="sig_tight",
        est_stream_bytes=int(54.5 * (1 << 30)),  # 109 GiB 2-parity
        low_disk=False,
        log=logs_tight.append,
        shm_root=fake_shm,
        shm_free_override=207 << 30,
        unified_override=False,
        proc_cgroup_path=pcg_tight,
        cgroup_v2_root=cg_root,
        cgroup_v1_mem_root=tmp_path / "nov1",
        meminfo_path=mi,
    )
    assert shm_tight is None
    assert roots_tight == {0: tdir_tight / "streams", 1: tdir_tight / "streams"}
    assert any("exceeds_cgroup_budget" in m for m in logs_tight)

    # Case 2: 198 GiB cgroup with 40 GiB warm clean inactive_file cache (cur=50 GiB -> effective used=10 GiB ->
    # headroom=188 GiB, 55% budget = 103.4 GiB >= 95 GiB), 207 GiB /dev/shm free -> MUST auto-route to /dev/shm!
    _mk_cgroup_v2(
        cg_root,
        "ample.scope",
        lim=198 << 30,
        cur=50 << 30,
        stat=f"anon {10 << 30}\nfile {40 << 30}\ninactive_file {40 << 30}\nshmem 0\n",
    )
    pcg_ample = tmp_path / "proc_ample.cgroup"
    pcg_ample.write_text("0::/ample.scope\n", encoding="ascii")

    tdir_ample = tmp_path / "tdir_ample"
    work_ample = tmp_path / "work_ample"
    tdir_ample.mkdir()
    work_ample.mkdir()
    logs_ample: list[str] = []
    roots_ample, shm_ample = resolve_cgroup_aware_stream_roots(
        stream_dirs=None,
        tdir=tdir_ample,
        work=work_ample,
        sig="sig_ample",
        est_stream_bytes=int(47.5 * (1 << 30)),  # 95 GiB 2-parity
        low_disk=False,
        log=logs_ample.append,
        shm_root=fake_shm,
        shm_free_override=207 << 30,
        unified_override=False,
        proc_cgroup_path=pcg_ample,
        cgroup_v2_root=cg_root,
        cgroup_v1_mem_root=tmp_path / "nov1",
        meminfo_path=mi,
    )
    assert shm_ample is not None and shm_ample.parent == fake_shm
    assert shm_ample.name.startswith(SHM_STREAMS_PREFIX)
    assert roots_ample == {0: shm_ample, 1: shm_ample}
    assert any("auto-routing hidden states" in m for m in logs_ample)

    # Case 3: cgroup v2 memory.stat with heavy shmem (NOT reclaimable!) must NOT inflate cgroup headroom.
    d_sh = _mk_cgroup_v2(
        cg_root,
        "shmem_heavy.scope",
        lim=150 << 30,
        cur=110 << 30,
        stat=f"anon {10 << 30}\nfile {100 << 30}\nfile_dirty 0\nfile_writeback 0\nshmem {90 << 30}\n",
    )
    hr_sh = probe_cgroup_headroom_bytes(
        cgroup_v2_max=d_sh / "memory.max",
        cgroup_v2_cur=d_sh / "memory.current",
        cgroup_v2_stat=d_sh / "memory.stat",
        cgroup_v1_lim=tmp_path / "missing",
        cgroup_v1_use=tmp_path / "missing",
    )
    # Only 10 GiB of file is clean non-shmem cache -> effective cur = 100 GiB -> headroom = 50 GiB (NOT 140 GiB!).
    assert hr_sh == (50 << 30)

    # Case 4: --low-disk-noresume with hole-punching reduces required shm peak (~1.25x vs 2x) safely.
    tdir_ld = tmp_path / "tdir_ld"
    work_ld = tmp_path / "work_ld"
    tdir_ld.mkdir()
    work_ld.mkdir()
    roots_ld, shm_ld = resolve_cgroup_aware_stream_roots(
        stream_dirs=None,
        tdir=tdir_ld,
        work=work_ld,
        sig="sig_ld",
        est_stream_bytes=int(54.5 * (1 << 30)),  # 1.25x = 68.1 GiB <= 79.75 GiB budget under 154 GiB cgroup
        low_disk=True,
        log=lambda _m: None,
        shm_root=fake_shm,
        shm_free_override=207 << 30,
        unified_override=False,
        hole_punch_override=True,
        proc_cgroup_path=pcg_tight,
        cgroup_v2_root=cg_root,
        cgroup_v1_mem_root=tmp_path / "nov1",
        meminfo_path=mi,
    )
    assert shm_ld is not None and roots_ld == {0: shm_ld, 1: shm_ld}

    # A tighter synthetic parent must still cap the ample scope, just as a container would.
    _mk_cgroup_v2(cg_root, "", lim=16 << 30, cur=1 << 30)
    assert probe_cgroup_headroom_bytes(
        proc_cgroup_path=pcg_ample, cgroup_v2_root=cg_root, cgroup_v1_mem_root=tmp_path / "nov1",
    ) == 15 << 30


def test_unified_memory_gb10_guard_and_capshard_shm_routing(tmp_path: Path, monkeypatch):
    """Unified-memory SoCs (e.g. 128 GiB GB10) guard /dev/shm strictly and capshard respects cgroup caps."""
    monkeypatch.delenv("FITQ_SHM_STREAMS", raising=False)
    fake_shm = tmp_path / "shm"
    fake_shm.mkdir()

    # 128 GiB unified host with 115 GiB available RAM, 64 GiB /dev/shm free:
    # 32 GiB 2-parity streams would fit on discrete GPU (64 * 0.55 = 35.2 GiB), but MUST be rejected
    # on unified memory (unified cap = 20% -> min(64, 115) * 0.20 = 12.8 GiB) and fall back to disk!
    dec_big = compute_effective_shm_budget(
        32 << 30,
        shm_root=fake_shm,
        shm_free_override=64 << 30,
        cgroup_headroom_override=115 << 30,
        host_avail_override=115 << 30,
        unified_override=True,
    )
    assert not dec_big.allowed
    assert dec_big.reason == "unified_guard"
    assert dec_big.budget_bytes == int((64 << 30) * 0.20)

    # Small 8 GiB 2-parity streams on 128 GiB unified host fit safely with >100 GiB left for GPU+CPU.
    dec_small = compute_effective_shm_budget(
        8 << 30,
        shm_root=fake_shm,
        shm_free_override=64 << 30,
        cgroup_headroom_override=115 << 30,
        host_avail_override=115 << 30,
        unified_override=True,
    )
    assert dec_small.allowed and dec_small.reason == "ok"

    # Tight 48 GiB unified host (<= 48 GiB unified reserve) -> budget 0, always routes to disk!
    dec_tight_uni = compute_effective_shm_budget(
        1 << 30,
        shm_root=fake_shm,
        shm_free_override=32 << 30,
        cgroup_headroom_override=48 << 30,
        host_avail_override=48 << 30,
        unified_override=True,
    )
    assert not dec_tight_uni.allowed and dec_tight_uni.budget_bytes == 0

    # capshard._shm_accum_dir must also fall back to disk (d / 'accum_<plan_id[:8]>') when cgroup/shm budget rejects it.
    cs_dir = tmp_path / "cs"
    plan = {"sig": "0123456789abcdef", "layer": 2}
    p_disk = capshard._shm_accum_dir(cs_dir, plan, 1 << 50, shm_root=fake_shm)
    assert p_disk == cs_dir / f"accum_{capshard.plan_id(plan)[:8]}"


def test_row_reader_inflight_reclaim_reduces_peak_and_preserves_neighbor_slices(tmp_path: Path):
    """In-flight RowReader reclaim cuts allocated blocks cleanly without ever touching neighbor slices."""
    # 1. Block-aligned rows: 16 rows x 64 KiB = 1 MiB (multiple of 4 KiB block size).
    shape = (16, 128, 256)  # 128 * 256 * 2B = 64 KiB per row
    nbytes = 16 * 128 * 256 * 2
    p_in = tmp_path / "in.h0.bin"
    p_out = tmp_path / "out.h1.bin"
    p_in.write_bytes(bytes(nbytes))
    p_out.write_bytes(bytes(nbytes))

    src_t = torch.arange(16 * 128 * 256, dtype=torch.int32).fmod(97).add(1).to(torch.bfloat16).view(shape)
    with RowWriter(p_in, shape, torch.bfloat16, bs=4, dev="cpu", compute_digest=True) as w0:
        for i in range(0, 16, 4):
            w0.put(i, src_t[i : i + 4])
    assert w0.digest is not None and w0.end_row == 16
    alloc_before = file_allocated_bytes(p_in)
    assert alloc_before >= nbytes

    peak_total = 0
    seen_chunks = []
    with (
        RowReader(p_in, shape, torch.bfloat16, bs=4, dev="cpu", drop=True, reclaim_consumed=True) as rdr,
        RowWriter(p_out, shape, torch.bfloat16, bs=4, dev="cpu", compute_digest=True) as w1,
    ):
        for i0, i1, x, _h in rdr:
            seen_chunks.append((i0, i1, x.clone()))
            w1.put(i0, x)
            peak_total = max(peak_total, file_allocated_bytes(p_in) + file_allocated_bytes(p_out))
    got = torch.cat([c[2] for c in seen_chunks], dim=0)
    assert torch.equal(got, src_t)
    if supports_hole_punch(tmp_path):
        assert rdr.reclaimed_bytes == nbytes
        assert file_allocated_bytes(p_in) == 0
        assert p_in.stat().st_size == nbytes  # KEEP_SIZE preserved!
        # Peak allocated across both files stayed well below 2x (<= ~1.5x even with 4 batches).
        assert peak_total < int(nbytes * 1.75)

    # 2. Unaligned slice boundary test: rowb = 1024 B (< 4096 B block).
    # Slice 0 owns rows [0, 3) (bytes [0, 3072)); Slice 1 owns rows [3, 6) (bytes [3072, 6144)).
    # Slice 0 reclaiming MUST NOT clobber byte 3072..4095 belonging to Slice 1!
    u_shape = (8, 16, 32)  # 16 * 32 * 2B = 1024 B/row
    u_nbytes = 8 * 1024
    p_u = tmp_path / "unaligned.h0.bin"
    p_u.write_bytes(bytes(u_nbytes))
    u_t = torch.arange(8 * 16 * 32, dtype=torch.int32).fmod(113).add(3).to(torch.bfloat16).view(u_shape)
    with RowWriter(p_u, u_shape, torch.bfloat16, bs=2, dev="cpu") as wu:
        for i in range(0, 8, 2):
            wu.put(i, u_t[i : i + 2])

    with RowReader(p_u, u_shape, torch.bfloat16, bs=2, dev="cpu", rows=(0, 3), reclaim_consumed=True) as r0:
        s0 = torch.cat([x.clone() for _, _, x, _ in r0], dim=0)
    assert torch.equal(s0, u_t[:3])
    # Slice 1 MUST still read 0-bit identical rows [3, 8)!
    with RowReader(p_u, u_shape, torch.bfloat16, bs=2, dev="cpu", rows=(3, 8), reclaim_consumed=True) as r1:
        s1 = torch.cat([x.clone() for _, _, x, _ in r1], dim=0)
    assert torch.equal(s1, u_t[3:8])


def test_reclaim_dead_parity_streams_and_pool_drop(tmp_path: Path):
    """reclaim_dead_parity_streams punches only the dead parity (plus both pool parities when requested)."""
    ids = torch.zeros((8, 64), dtype=torch.int64)
    st_base = Stream(tmp_path, "base", ids, 256, torch.bfloat16)  # 8 * 64 * 256 * 2 = 256 KiB/parity
    st_pool = Stream(tmp_path, "pool", ids, 256, torch.bfloat16)
    streams = {"base": st_base, "pool": st_pool}
    for st_obj in streams.values():
        for par in (0, 1):
            st_obj.h[par].fill_(1.0)
            st_obj.path(par).write_bytes(b"\x3f" * st_obj.nbytes)

    before_all = stream_allocated_bytes(streams)
    # keep_work=True must reclaim 0 bytes
    assert reclaim_dead_parity_streams(streams, dead_parity=0, keep_work=True) == 0
    assert stream_allocated_bytes(streams) == before_all

    # Default reclaim of dead_parity=0: frees parity 0 of both base and pool; parity 1 untouched!
    freed = reclaim_dead_parity_streams(streams, dead_parity=0, keep_work=False, drop_pool_both=False)
    if supports_hole_punch(tmp_path):
        assert freed > 0
        assert file_allocated_bytes(st_base.path(0)) == 0
        assert file_allocated_bytes(st_pool.path(0)) == 0
        assert file_allocated_bytes(st_base.path(1)) >= st_base.nbytes
        assert file_allocated_bytes(st_pool.path(1)) >= st_pool.nbytes
        assert st_base.path(0).stat().st_size == st_base.nbytes

        # drop_pool_both=True punches BOTH parities of pool while preserving live base parity 1!
        freed_pool = reclaim_dead_parity_streams(streams, dead_parity=0, keep_work=False, drop_pool_both=True)
        assert freed_pool > 0
        assert file_allocated_bytes(st_pool.path(1)) == 0
        assert file_allocated_bytes(st_base.path(1)) >= st_base.nbytes


def test_driver_e2e_stream_reclaim_crash_resume_and_planted_faults(tmp_path: Path, monkeypatch):
    """End-to-end CPU driver.main() test proving:
      1. Default mode reclaims dead parity strictly AFTER state.json commits next=ai+1, parity=1-par (zero premature delete).
      2. Default mode survives mid-trunk crash after post-commit reclaim and resumes to 0-bit identical output.
      3. Planted-fault RED controls: 1-bit corrupt, truncated, punched-zero active stream, and mid-layer
         --low-disk-noresume crash ALL refuse resume loudly.
      4. --low-disk-noresume completes to 0-bit identical output with reduced peak stream disk allocation.
    """
    monkeypatch.setenv("FITQ_SHM_STREAMS", "0")
    model_dir = _make_tiny_llama_hf_model(tmp_path / "model", n_layers=3, hidden=128, vocab=64)
    # 32 rows x 64 tokens x 128 dim x 2B = 512 KiB/parity (>= 128 filesystem blocks so block deltas are exact)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=32, seq_len=64, vocab=64)

    def _argv(out_dir: Path, work_dir: Path, extra: list[str] | None = None) -> list[str]:
        return [
            "--model", str(model_dir),
            "--text", str(calib_dir),
            "--bits", "4",
            "--code", "fq4",
            "--effort", "1x",
            "--rounding", "onesided",
            "--kernel", "generic",
            "--head", "int8row",
            "--role-code", "attn=plain8",
            "--role-code", "mlp=plain8",
            "--calib-bs", "8",
            "--write-procs", "1",
            "--device", "cpu",
            "--out", str(out_dir),
            "--work", str(work_dir),
            *(extra or ()),
        ]

    # 1. Baseline uninterrupted run in default mode, spying on reclaim ordering vs state.json on disk.
    out_base = tmp_path / "out_base"
    work_base = tmp_path / "work_base"
    reclaim_log: list[tuple[int, int, int, int]] = []
    real_reclaim = driver.reclaim_dead_parity_streams

    def _spy_reclaim(streams, dead_parity, **kw):
        # CRITICAL INVARIANT: state.json on disk MUST ALREADY have committed parity == 1 - dead_parity!
        disk_state = json.loads((work_base / "state.json").read_text(encoding="utf-8"))
        assert int(disk_state["parity"]) == 1 - int(dead_parity), (
            f"premature stream reclaim! state.json parity={disk_state['parity']} != {1 - int(dead_parity)}"
        )
        assert int(disk_state["next"]) >= 1
        assert "stream_receipts" in disk_state
        before_b = stream_allocated_bytes(streams)
        freed_b = real_reclaim(streams, dead_parity, **kw)
        after_b = stream_allocated_bytes(streams)
        reclaim_log.append((int(disk_state["next"]), int(dead_parity), before_b, after_b))
        return freed_b

    with monkeypatch.context() as mp:
        mp.setattr(driver, "reclaim_dead_parity_streams", _spy_reclaim)
        driver.main(_argv(out_base, work_base, ["--defer-work-cleanup"]))

    assert verify_target(out_base)["ok"] is True
    base_man_sha = _file_sha256(out_base / MANIFEST_NAME)
    base_st_sha = _file_sha256(out_base / "model.safetensors")
    assert len(reclaim_log) == 3
    if supports_hole_punch(tmp_path):
        # Step 2 (after Layer 1) had 2 parities allocated before reclaim and drops to 1 parity right after!
        _step2, _dp2, b2_before, b2_after = reclaim_log[1]
        assert b2_after < b2_before
        assert b2_after <= (b2_before // 2) + 8192

    # 2. Simulated crash right after Layer 1 commits and reclaims dead parity 1 -> default-mode resume!
    class _CrashAfterL1(RuntimeError):
        pass

    out_res = tmp_path / "out_res"
    work_res = tmp_path / "work_res"

    def _crash_after_l1(streams, dead_parity, **kw):
        freed_b = real_reclaim(streams, dead_parity, **kw)
        disk_state = json.loads((work_res / "state.json").read_text(encoding="utf-8"))
        if int(disk_state["next"]) == 2:
            raise _CrashAfterL1("simulated crash after L1 commit + dead-parity reclaim")
        return freed_b

    with monkeypatch.context() as mp:
        mp.setattr(driver, "reclaim_dead_parity_streams", _crash_after_l1)
        with pytest.raises(_CrashAfterL1):
            driver.main(_argv(out_res, work_res, ["--defer-work-cleanup"]))

    st_crashed = json.loads((work_res / "state.json").read_text(encoding="utf-8"))
    assert st_crashed["next"] == 2 and st_crashed["parity"] == 0
    active_p = work_res / "streams" / "base.h0.bin"
    dead_p = work_res / "streams" / "base.h1.bin"
    assert active_p.is_file() and dead_p.is_file()
    if supports_hole_punch(tmp_path):
        assert file_allocated_bytes(dead_p) == 0
        assert file_allocated_bytes(active_p) > 0

    def _clone_work(src: Path, dst: Path) -> Path:
        shutil.copytree(src, dst)
        pl = dst / "streams" / "placement.json"
        if pl.is_file():
            sdir = str((dst / "streams").resolve())
            pl.write_text(json.dumps({"h0": sdir, "h1": sdir}), encoding="utf-8")
        return dst

    # 3. Planted-fault RED controls on isolated clones of crashed work dir!
    # Fault A: 1-bit flip in active stream -> MUST refuse resume loudly!
    w_corrupt = _clone_work(work_res, tmp_path / "work_fault_corrupt")
    p_cor = w_corrupt / "streams" / "base.h0.bin"
    raw_cor = bytearray(p_cor.read_bytes())
    raw_cor[len(raw_cor) // 2] ^= 0x01
    p_cor.write_bytes(raw_cor)
    with pytest.raises(SystemExit, match="failed integrity check"):
        driver.main(_argv(tmp_path / "out_fault_corrupt", w_corrupt, ["--defer-work-cleanup"]))

    # Fault B: truncated active stream -> MUST refuse resume loudly!
    w_trunc = _clone_work(work_res, tmp_path / "work_fault_trunc")
    p_tr = w_trunc / "streams" / "base.h0.bin"
    p_tr.write_bytes(p_tr.read_bytes()[:-16])
    with pytest.raises(SystemExit, match="did not exist|another size"):
        driver.main(_argv(tmp_path / "out_fault_trunc", w_trunc, ["--defer-work-cleanup"]))

    # Fault C: punched-zero active stream (same st_size, 0 blocks) -> MUST refuse resume loudly!
    if supports_hole_punch(tmp_path):
        w_punch = _clone_work(work_res, tmp_path / "work_fault_punch")
        assert punch(w_punch / "streams" / "base.h0.bin")
        with pytest.raises(SystemExit, match="failed integrity check|0 allocated blocks"):
            driver.main(_argv(tmp_path / "out_fault_punch", w_punch, ["--defer-work-cleanup"]))

    # Fault D: mid-layer crash guard from --low-disk-noresume -> MUST refuse resume loudly!
    w_ld_crash = _clone_work(work_res, tmp_path / "work_fault_ld_crash")
    st_ld = json.loads((w_ld_crash / "state.json").read_text(encoding="utf-8"))
    st_ld["stream_input_reclaimed"] = {"step": 2, "parity": 0}
    (w_ld_crash / "state.json").write_text(json.dumps(st_ld), encoding="utf-8")
    with pytest.raises(SystemExit, match="already reclaimed input stream slices"):
        driver.main(_argv(tmp_path / "out_fault_ld_crash", w_ld_crash, ["--low-disk-noresume", "--defer-work-cleanup"]))

    # 4. Clean resume of unmodified crashed work_res -> 0-bit identical output to uninterrupted baseline!
    driver.main(_argv(out_res, work_res, ["--defer-work-cleanup"]))
    assert verify_target(out_res)["ok"] is True
    assert _file_sha256(out_res / MANIFEST_NAME) == base_man_sha
    assert _file_sha256(out_res / "model.safetensors") == base_st_sha

    # 5. --low-disk-noresume uninterrupted run -> 0-bit identical output + lower pre-commit peak stream allocation!
    out_ld = tmp_path / "out_ld"
    work_ld = tmp_path / "work_ld"
    ld_reclaim_log: list[tuple[int, int, int]] = []

    def _spy_ld_reclaim(streams, dead_parity, **kw):
        before_b = stream_allocated_bytes(streams)
        freed_b = real_reclaim(streams, dead_parity, **kw)
        after_b = stream_allocated_bytes(streams)
        ld_reclaim_log.append((int(dead_parity), before_b, after_b))
        return freed_b

    with monkeypatch.context() as mp:
        mp.setattr(driver, "reclaim_dead_parity_streams", _spy_ld_reclaim)
        driver.main(_argv(out_ld, work_ld, ["--low-disk-noresume", "--defer-work-cleanup"]))
    assert verify_target(out_ld)["ok"] is True
    assert _file_sha256(out_ld / MANIFEST_NAME) == base_man_sha
    assert _file_sha256(out_ld / "model.safetensors") == base_st_sha
    if supports_hole_punch(tmp_path):
        # Before post-commit reclaim on Layer 1, --low-disk-noresume ALREADY punched consumed input batches in-flight!
        assert ld_reclaim_log[1][1] < reclaim_log[1][2]
