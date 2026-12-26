# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Focused unit, end-to-end CPU, and planted-fault tests for v2.0.1 issues #58-#63."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn

from fitq.budget import fisher_sens as fs
from fitq.budget.fisher_hout import (
    FisherHoutAccumulator,
    merge_fisher_hout_shards,
)
from fitq.budget.fisher_math import FisherSensitivityError
from fitq.budget.sens_chunk import (
    choose_spill_chunk_rows,
    chunk_progress_counts,
    detect_fuse_mounts,
    fisher_standin_cache_budget_bytes,
    resolve_fisher_scratch_dirs,
    warn_if_huge_layer_on_fuse,
)
from fitq.budget.sens_fast import (
    choose_fisher_bwd_bs,
    choose_fisher_ple_hoist,
    choose_offload_expert_chunk,
    should_drop_fisher_read_cache,
)
from fitq.convert.sources import HoutSource
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir


# ---------------------------------------------------------------------------------------------------- #63
def test_issue63_gb10_unified_huge_layer_profile_and_overrides(tmp_path: Path, monkeypatch):
    """128 GiB unified-memory GPU (GB10) with 25 GiB/layer + PLE auto-sizes OOM-safe while honoring overrides."""
    for env in (
        "FITQ_FISHER_BWD_BS",
        "FITQ_FISHER_PLE_HOIST",
        "FITQ_FISHER_DROP_READ_CACHE",
        "FITQ_FISHER_STANDIN_CACHE_GIB",
        "FITQ_FISHER_ACT_SPILL",
        "FITQ_FISHER_GCUR_CPU",
    ):
        monkeypatch.delenv(env, raising=False)

    gib = 1 << 30
    dev_cuda = torch.device("cuda", 0)
    layer_25g = int(25.31 * gib)
    gb10_total = int(121.6 * gib)
    gb10_avail = 115 * gib

    # 1. bwd_bs: GB10 huge-layer -> 2; roomy 256 GiB unified -> 8; tight 64 GiB -> 1; env override wins
    assert choose_fisher_bwd_bs(
        dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, max_layer_bytes=layer_25g,
        vram_total_bytes=gb10_total, avail_host_ram_bytes=gb10_avail, unified_override=True,
    ) == 2
    assert choose_fisher_bwd_bs(
        dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, max_layer_bytes=layer_25g,
        vram_total_bytes=256 * gib, avail_host_ram_bytes=240 * gib, unified_override=True,
    ) == 8
    assert choose_fisher_bwd_bs(
        dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, max_layer_bytes=layer_25g,
        vram_total_bytes=64 * gib, avail_host_ram_bytes=50 * gib, unified_override=True,
    ) == 1
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_BWD_BS", "4")
        assert choose_fisher_bwd_bs(
            dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, max_layer_bytes=layer_25g,
            vram_total_bytes=gb10_total, avail_host_ram_bytes=gb10_avail, unified_override=True,
        ) == 4

    # 2. offload_expert_chunk: GB10 huge-layer (384 experts, 25.31 GiB) -> 24; explicit wins; discrete/256G -> None
    assert choose_offload_expert_chunk(
        dev=dev_cuda, huge_layer_vram=True, n_experts=384, max_layer_bytes=layer_25g,
        vram_total_bytes=gb10_total, avail_host_ram_bytes=gb10_avail, unified_override=True,
    ) == 24
    assert choose_offload_expert_chunk(
        explicit_chunk=16, dev=dev_cuda, huge_layer_vram=True, n_experts=384, max_layer_bytes=layer_25g,
        vram_total_bytes=gb10_total, avail_host_ram_bytes=gb10_avail, unified_override=True,
    ) == 16
    assert choose_offload_expert_chunk(
        dev=dev_cuda, huge_layer_vram=True, n_experts=384, max_layer_bytes=layer_25g,
        vram_total_bytes=64 * gib, avail_host_ram_bytes=256 * gib, unified_override=False,
    ) is None
    assert choose_offload_expert_chunk(
        dev=dev_cuda, huge_layer_vram=True, n_experts=384, max_layer_bytes=layer_25g,
        vram_total_bytes=256 * gib, avail_host_ram_bytes=240 * gib, unified_override=True,
    ) is None

    # 3. chunk_rows: GB10 huge-layer -> 16 (not 48/64); tight --max-host-ram 32G shrinks further; 256G unlocks >=32
    use_sp, cr = choose_spill_chunk_rows(
        B=256, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=4, bwd_bs=2,
        spill_parent=tmp_path, vram_total_bytes=gb10_total, disk_free_override=1500 * gib,
        avail_host_ram_bytes=gb10_avail, unified_override=True, max_layer_bytes=layer_25g,
    )
    assert (use_sp, cr) == (True, 16)
    use_sp48, cr48 = choose_spill_chunk_rows(
        B=256, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=4, bwd_bs=2,
        spill_parent=tmp_path, vram_total_bytes=gb10_total, disk_free_override=1500 * gib,
        max_host_ram_bytes=48 * gib, avail_host_ram_bytes=gb10_avail, unified_override=True,
        max_layer_bytes=layer_25g,
    )
    assert (use_sp48, cr48) == (True, 16)
    use_sp32, cr32 = choose_spill_chunk_rows(
        B=256, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=2, bwd_bs=2,
        spill_parent=tmp_path, vram_total_bytes=gb10_total, disk_free_override=1500 * gib,
        max_host_ram_bytes=32 * gib, avail_host_ram_bytes=gb10_avail, unified_override=True,
        max_layer_bytes=layer_25g,
    )
    assert use_sp32 is True and cr32 <= 6
    use_sp256, cr256 = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=4, bwd_bs=8,
        spill_parent=tmp_path, vram_total_bytes=256 * gib, disk_free_override=1500 * gib,
        avail_host_ram_bytes=240 * gib, unified_override=True, max_layer_bytes=layer_25g,
    )
    assert use_sp256 is True and cr256 >= 32

    # 4. PLE hoist: GB10 (<=140 GiB) + huge_layer_vram -> 'off'; >140 GiB unified or env override -> hoisted
    fake_engram = SimpleNamespace(
        engram_layout=SimpleNamespace(layer_ids=(1, 14), n_cols=16, head_dim=128),
        ple_cache=lambda *a, **kw: None,
        ck=SimpleNamespace(total_weight_bytes=lambda: 400 * gib),
        expert_source="copy",
        ple_layers=None,
    )
    ple_mode, _ = choose_fisher_ple_hoist(
        fake_engram, list(range(40)), n_rem_rows=256, seq_len=2048, elem_b=2,
        dev=dev_cuda, sh_num=1, avail_host_ram_bytes=gb10_avail, unified_override=True,
        huge_layer_vram=True, vram_total_bytes=gb10_total,
    )
    assert ple_mode == "off"
    ple_256, _ = choose_fisher_ple_hoist(
        fake_engram, list(range(40)), n_rem_rows=256, seq_len=2048, elem_b=2,
        dev=dev_cuda, sh_num=1, avail_host_ram_bytes=240 * gib, unified_override=True,
        huge_layer_vram=True, vram_total_bytes=256 * gib,
    )
    assert ple_256 in ("shard", "chunk")
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_PLE_HOIST", "chunk")
        ple_ovr, _ = choose_fisher_ple_hoist(
            fake_engram, list(range(40)), n_rem_rows=256, seq_len=2048, elem_b=2,
            dev=dev_cuda, sh_num=1, avail_host_ram_bytes=gb10_avail, unified_override=True,
            huge_layer_vram=True, vram_total_bytes=gb10_total,
        )
        assert ple_ovr == "chunk"

    # 5. drop_read_cache: True on <=140 GiB unified + huge_layer even with Engram/PLE; False on env=0, mmap, or discrete
    assert should_drop_fisher_read_cache(
        fake_engram, avail_host_ram_bytes=gb10_avail, dev=dev_cuda,
        huge_layer_vram=True, vram_total_bytes=gb10_total, unified_override=True,
    ) is True
    assert should_drop_fisher_read_cache(
        fake_engram, avail_host_ram_bytes=240 * gib, dev=dev_cuda,
        huge_layer_vram=True, vram_total_bytes=256 * gib, unified_override=True,
    ) is False
    assert should_drop_fisher_read_cache(
        fake_engram, avail_host_ram_bytes=gb10_avail, dev=dev_cuda,
        huge_layer_vram=True, vram_total_bytes=64 * gib, unified_override=False,
    ) is False
    fake_mmap = SimpleNamespace(**{**fake_engram.__dict__, "expert_source": "mmap"})
    assert should_drop_fisher_read_cache(
        fake_mmap, avail_host_ram_bytes=gb10_avail, dev=dev_cuda,
        huge_layer_vram=True, vram_total_bytes=gb10_total, unified_override=True,
    ) is False
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_DROP_READ_CACHE", "0")
        assert should_drop_fisher_read_cache(
            fake_engram, avail_host_ram_bytes=gb10_avail, dev=dev_cuda,
            huge_layer_vram=True, vram_total_bytes=gb10_total, unified_override=True,
        ) is False

    # 6. standin_cache_budget: 0 on <=140 GiB unified + huge_layer even with 16 chunks; env override & >140 GiB keep cache
    assert fisher_standin_cache_budget_bytes(
        1, avail_host_ram_bytes=gb10_avail, n_chunks=16, is_looped=False, huge_layer_vram=True,
        dev=dev_cuda, vram_total_bytes=gb10_total, unified_override=True,
    ) == 0
    assert fisher_standin_cache_budget_bytes(
        1, avail_host_ram_bytes=240 * gib, n_chunks=16, is_looped=False, huge_layer_vram=True,
        dev=dev_cuda, vram_total_bytes=256 * gib, unified_override=True,
    ) > 0
    assert fisher_standin_cache_budget_bytes(
        1, avail_host_ram_bytes=gb10_avail, n_chunks=16, is_looped=False, huge_layer_vram=True,
        dev=dev_cuda, vram_total_bytes=64 * gib, unified_override=False,
    ) > 0
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_STANDIN_CACHE_GIB", "2.5")
        assert fisher_standin_cache_budget_bytes(
            1, avail_host_ram_bytes=gb10_avail, n_chunks=16, is_looped=False, huge_layer_vram=True,
            dev=dev_cuda, vram_total_bytes=gb10_total, unified_override=True,
        ) == int(2.5 * gib)


# ---------------------------------------------------------------------------------------------------- #58
def test_issue58_chunk_progress_counts_and_resumed_banner_logs(tmp_path: Path, monkeypatch, capsys):
    """Resumed single-shard runs log total chunks and global 1-based chunk indices (e.g. 5/16, not 1/12)."""
    assert chunk_progress_counts(256, 0, 16, 16) == (0, 16)
    assert chunk_progress_counts(256, 64, 16, 12) == (4, 16)
    assert chunk_progress_counts(10, 2, 4, 2) == (1, 3)
    assert chunk_progress_counts(256, 256, 16, 0) == (16, 16)

    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m58", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "t58", n_rows=8, seq_len=12, vocab=64, seed=58)
    out_dir = tmp_path / "out58"

    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 2)
    monkeypatch.setenv("FITQ_FISHER_CHUNK_CKPT", "1")

    orig_save = fs._save_chunk_ckpt
    saves = [0]

    def _crash_after_chunk2(*args, **kwargs):
        p = orig_save(*args, **kwargs)
        saves[0] += 1
        if saves[0] == 2:
            raise RuntimeError("stop after chunk 2")
        return p

    monkeypatch.setattr(fs, "_save_chunk_ckpt", _crash_after_chunk2)
    capsys.readouterr()
    with pytest.raises(RuntimeError, match="stop after chunk 2"):
        fs.run_fisher_sensitivity(model_dir, text_dir, out_dir, device="cpu", max_rows=8, max_tokens=12, n_probes=2)
    out_first = capsys.readouterr().out
    assert "single start: 8 rows x 12 tok, 4 chunks (chunk_rows=2," in out_first
    assert "single chunk 1/4 (rows 0..2/8," in out_first

    monkeypatch.setattr(fs, "_save_chunk_ckpt", orig_save)
    fs.run_fisher_sensitivity(model_dir, text_dir, out_dir, device="cpu", max_rows=8, max_tokens=12, n_probes=2)
    out_resume = capsys.readouterr().out
    assert "resumed mid-shard checkpoint: done_rows=4/8" in out_resume
    assert "single start: 8 rows x 12 tok, 4 chunks (resuming 2 remaining from row 4, chunk_rows=2," in out_resume
    assert "single chunk 3/4 (rows 4..6/8," in out_resume
    assert "single chunk 4/4 (rows 6..8/8," in out_resume
    assert "chunk 1/2" not in out_resume
    assert "chunk 2/2" not in out_resume


# ---------------------------------------------------------------------------------------------------- #59
def test_issue59_spike_clamp_warning_lists_sorted_linears_and_truncates_over_6(tmp_path: Path, capsys):
    """Spike-clamp warnings print sorted triggering linear names (truncating at >6) and persist per-linear counts."""
    class _DummyArch:
        n_layers = 1
        no_grad_linears = ()
        st = None
        def identity(self):
            return {"model_type": "dummy", "layers": 1}

    class _MultiLinear(nn.Module):
        def __init__(self, names: list[str], d: int):
            super().__init__()
            self.projs = nn.ModuleDict({nm: nn.Linear(d, d, bias=False) for nm in names})
            for p in self.parameters():
                nn.init.eye_(p)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return sum(m(x) for m in self.projs.values())

    def _run_spike_case(case_dir: Path, lin_names: list[str], spike_names: set[str]):
        D = 8
        mod = _MultiLinear(lin_names, D)
        cal = case_dir / "cal"
        cal.mkdir(parents=True)
        ids = torch.zeros((2, 4), dtype=torch.int64)
        out_d = case_dir / "hout"
        acc = FisherHoutAccumulator(
            out_d, arch=_DummyArch(), ids_all=ids, text_dir=cal,
            n_probes=1, seed=0, sh_idx=0, sh_num=1, my_pos=[0, 1], sums="ieee", spike_cap=25.0,
        )
        acc.begin_chunk(0, 2, 2, [(0, 0)])
        acc.begin_layer(0, mod)
        # 6 normal microbatches to establish median ~1.0, then 1 huge spike on selected linears via per-module outputs
        for step in range(7):
            x = torch.randn(2, 4, D, requires_grad=True)
            hs = acc.attach_microbatch_hooks([0], None, has_pad=False, layer_input=x)
            try:
                outs = {nm: m(x) for nm, m in mod.projs.items()}
                loss = sum(
                    (outs[nm] * (30.0 if (step == 6 and nm in spike_names) else 1.0)).sum()
                    for nm in lin_names
                )
                torch.autograd.grad(loss, (x,))
            finally:
                for h in hs:
                    h.remove()
        capsys.readouterr()
        acc.end_layer(0)
        warn_out = capsys.readouterr().out
        acc.commit_chunk_after_ckpt()
        man_p = acc.finalize()
        return warn_out, json.loads(man_p.read_text(encoding="utf-8"))

    # Case A: 3 spiking linears out of 4 -> sorted names printed in full, non-spiking omitted
    warn_3, man_3 = _run_spike_case(
        tmp_path / "case3",
        ["z_proj", "a_proj", "m_proj", "quiet_proj"],
        {"z_proj", "a_proj", "m_proj"},
    )
    assert "across 3 linear(s): projs.a_proj, projs.m_proj, projs.z_proj)" in warn_3
    assert "quiet_proj" not in warn_3
    assert man_3["spike_guard"]["clamped_linears"] == {
        "L00": {"projs.a_proj": 1, "projs.m_proj": 1, "projs.z_proj": 1},
    }

    # Case B: 8 spiking linears -> first 6 sorted shown + ', ... (+2 more)', manifest records all 8
    names_8 = [f"p{i}" for i in range(8)]
    warn_8, man_8 = _run_spike_case(tmp_path / "case8", names_8, set(names_8))
    assert "across 8 linear(s): projs.p0, projs.p1, projs.p2, projs.p3, projs.p4, projs.p5, ... (+2 more))" in warn_8
    assert len(man_8["spike_guard"]["clamped_linears"]["L00"]) == 8

    # Case C: merge_fisher_hout_shards merges clamped_linears across shards
    d0, d1 = tmp_path / "m_sh0", tmp_path / "m_sh1"
    for idx, d in enumerate((d0, d1)):
        d.mkdir()
        torch.save({"dense": {"a": torch.ones(1, dtype=torch.float32)}, "dense_triu": {"a": 1}}, d / "layer000.pt")
        from fitq.convert.sources import file_sha256

        sha = file_sha256(d / "layer000.pt")
        (d / "hout_shard_manifest.json").write_text(json.dumps({
            "builder": "fitq.budget.fisher_hout", "version": 2, "estimator": "fisher_hutchinson",
            "probes": 2, "labels_k": 1, "probe_scaled": False, "shard": idx, "num_shards": 2,
            "model": {"model_type": "dummy"}, "text": {"text_id": "t", "ids_sha256": "aa", "rows": 2},
            "rows": 1, "total_rows": 2, "seq_len": 4, "seed": 0, "rows_sha256": f"r{idx}",
            "full_rows_sha256": "full", "row_global_ids": [idx], "n_layers": 1,
            "files": {"layer000.pt": sha}, "commit": "0" * 12, "arith": None,
            "kl_mask_sha256": None, "valid_mask_sha256": None, "width_map_sha256": None,
            "spike_guard": {
                "cap_mult": 25.0, "clamped_microbatches": idx + 1, "total_microbatches": 10, "max_ratio": 50.0 + idx,
                "clamped_linears": {"L00": {"self_attn.o_proj": idx + 1}},
            },
        }), encoding="utf-8")
    merged = merge_fisher_hout_shards([d0, d1], tmp_path / "m_out")
    assert merged["manifest"]["spike_guard"]["clamped_linears"] == {"L00": {"self_attn.o_proj": 3}}


# ---------------------------------------------------------------------------------------------------- #62
def test_issue62_fuse_mount_detection_and_huge_layer_warning(tmp_path: Path, capsys):
    """Mount-table parser picks longest prefix, handles escaped spaces, flags fuse.*, and emits one-line warning."""
    sample_mounts = (
        "dev/nvme0n1p1 / ext4 rw,relatime 0 0\n"
        "host:/models /remote fuse.sshfs rw,nosuid,nodev 0 0\n"
        "/dev/nvme1n1 /remote/local_nvme xfs rw,relatime 0 0\n"
        "s3bucket /shared/space\\040dir fuse.s3fs rw 0 0\n"
        "nas:/export /fast_nfs nfs4 rw,nconnect=8 0 0\n"
    )
    hits = detect_fuse_mounts(
        {
            "model": "/remote/deepseek_v41",
            "scratch_local": "/remote/local_nvme/work",
            "out_s3": "/shared/space dir/run1",
            "nfs_ok": "/fast_nfs/out",
            "root_ok": "/var/tmp/local",
            "none_skip": None,
        },
        mounts_text=sample_mounts,
    )
    hit_map = {lbl: (mp, fs_t) for lbl, _p, mp, fs_t in hits}
    assert hit_map == {
        "model": ("/remote", "fuse.sshfs"),
        "out_s3": ("/shared/space dir", "fuse.s3fs"),
    }

    # Warning emitted on FUSE hit with per-chunk GiB estimate and actionable recommendations
    capsys.readouterr()
    msg = warn_if_huge_layer_on_fuse(
        {"model": "/remote/deepseek_v41", "out": "/remote/out"},
        max_layer_bytes=25 << 30, n_layers=40, ckpt_bytes=286 << 30,
        chunk_rows=16, S=2048, saved_w=22148, elem_b=2,
        mounts_text=sample_mounts,
    )
    out_txt = capsys.readouterr().out
    assert msg is not None and msg in out_txt
    assert len(msg.splitlines()) == 1
    assert "fuse.sshfs" in msg
    assert "GiB/chunk" in msg
    assert "--scratch-dir" in msg
    assert "NFSv4 (nconnect=8)" in msg

    # Clean local / NFSv4 paths emit no warning
    capsys.readouterr()
    assert warn_if_huge_layer_on_fuse(
        {"model": "/fast_nfs/model", "out": "/remote/local_nvme/out"},
        max_layer_bytes=25 << 30, n_layers=40, mounts_text=sample_mounts,
    ) is None
    assert capsys.readouterr().out == ""

    # Injectable mounts_path file works and missing mounts_path safely returns []
    mp_file = tmp_path / "fake_mounts"
    mp_file.write_text(sample_mounts, encoding="utf-8")
    assert len(detect_fuse_mounts({"model": "/remote/m"}, mounts_path=mp_file)) == 1
    assert detect_fuse_mounts({"model": "/remote/m"}, mounts_path=tmp_path / "does_not_exist") == []


# ---------------------------------------------------------------------------------------------------- #60
def test_issue60_scratch_dir_precedence_and_e2e_isolation(tmp_path: Path, monkeypatch):
    """Scratch overrides follow flag > env > --scratch-dir > default, isolate spill/carry, and spare sibling files."""
    monkeypatch.delenv("FITQ_ACT_SPILL_DIR", raising=False)
    monkeypatch.delenv("FITQ_HOUT_CARRY_DIR", raising=False)

    out_p = tmp_path / "shared_out"
    hout_p = tmp_path / "shared_hout"
    s_uni = tmp_path / "nvme_scratch"
    s_env_sp = tmp_path / "env_spill"
    s_env_hc = tmp_path / "env_carry"
    s_cli_sp = tmp_path / "cli_spill"
    s_cli_hc = tmp_path / "cli_carry"

    # 1. Precedence matrix
    assert resolve_fisher_scratch_dirs(out_p, hout_p) == (out_p, None)
    assert resolve_fisher_scratch_dirs(out_p, None, scratch_dir=s_uni) == (s_uni, None)
    assert resolve_fisher_scratch_dirs(out_p, hout_p, scratch_dir=s_uni) == (s_uni, s_uni / ".fisher_hout_carry")
    assert resolve_fisher_scratch_dirs(out_p, hout_p, scratch_dir=s_uni, sh_idx=2, sh_num=4) == (
        s_uni, s_uni / ".fisher_hout_carry_s2_of_4",
    )
    monkeypatch.setenv("FITQ_ACT_SPILL_DIR", str(s_env_sp))
    monkeypatch.setenv("FITQ_HOUT_CARRY_DIR", str(s_env_hc))
    assert resolve_fisher_scratch_dirs(out_p, hout_p, scratch_dir=s_uni) == (s_env_sp, s_env_hc / ".fisher_hout_carry")
    assert resolve_fisher_scratch_dirs(
        out_p, hout_p, scratch_dir=s_uni, act_spill_dir=s_cli_sp, hout_carry_dir=s_cli_hc,
    ) == (s_cli_sp, s_cli_hc / ".fisher_hout_carry")
    monkeypatch.delenv("FITQ_ACT_SPILL_DIR", raising=False)
    monkeypatch.delenv("FITQ_HOUT_CARRY_DIR", raising=False)

    # 2. CLI parser exposes all 3 flags and fitq.quantize forwards --scratch-dir
    parsed = fs.parser().parse_args([
        "--out", str(out_p), "--scratch-dir", str(s_uni),
        "--act-spill-dir", str(s_cli_sp), "--hout-carry-dir", str(s_cli_hc),
    ])
    assert (parsed.scratch_dir, parsed.act_spill_dir, parsed.hout_carry_dir) == (str(s_uni), str(s_cli_sp), str(s_cli_hc))

    from fitq import quantize as fq_quant
    q_parsed = fq_quant.parser().parse_args(["model", "out", "--bpw", "4.0", "--scratch-dir", str(s_uni)])
    assert q_parsed.scratch_dir == str(s_uni)

    from fitq.budget.fisher_stage import build_fisher_sensitivity_stages
    stages, _ = build_fisher_sensitivity_stages(
        model_dir=tmp_path / "m", effective_text_dir=tmp_path / "t", work_dir=tmp_path / "w",
        effective_width_map=None, stage_device="cpu", gpus=[],
        opts={
            "bpw": 4.0, "target_gb": None, "tp_safe": True, "sensitivity": None,
            "model_settings": None, "scratch_dir": str(s_uni),
        },
        offload_argv=[], eff_seq_len=16, seed_explicit=False, seed_val=0, max_host_ram_bytes=None,
        per_expert_opt=None, eff_allow_lowbit=True, fitq_fmt="2.0",
    )
    assert "--scratch-dir" in stages[0]["argv"] and str(s_uni) in stages[0]["argv"]

    # 3. End-to-end crash + resume with separate scratch_dir: spill & carry land in scratch_dir, sibling file survives!
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m60", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "t60", n_rows=8, seq_len=12, vocab=64, seed=60)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr(fs, "_should_spill_fisher_acts", lambda **kw: (True, 2))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 2)
    monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "1")
    monkeypatch.setenv("FITQ_FISHER_CHUNK_CKPT", "1")

    ref_sens, ref_hout = tmp_path / "ref_s60", tmp_path / "ref_h60"
    res_ref = fs.run_fisher_sensitivity(
        model_dir, text_dir, ref_sens, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=6,
        emit_hout=ref_hout, hout_sums="ieee",
    )

    scratch = tmp_path / "local_nvme_60"
    scratch.mkdir()
    sentinel = scratch / "keep_me.txt"
    sentinel.write_text("do not delete", encoding="utf-8")
    out_60, hout_60 = tmp_path / "out_60", tmp_path / "hout_60"

    spill_dirs_seen: list[Path] = []
    orig_spill_cls = fs._DiskActSpill

    class _SpySpill(orig_spill_cls):
        def __init__(self, spill_dir: Path, **kw):
            spill_dirs_seen.append(Path(spill_dir))
            super().__init__(spill_dir, **kw)

    orig_save = fs._save_chunk_ckpt
    crash_once = [True]

    def _crash1(*a, **kw):
        p = orig_save(*a, **kw)
        if crash_once[0]:
            crash_once[0] = False
            raise RuntimeError("crash after chunk 1")
        return p

    monkeypatch.setattr(fs, "_DiskActSpill", _SpySpill)
    monkeypatch.setattr(fs, "_save_chunk_ckpt", _crash1)
    with pytest.raises(RuntimeError, match="crash after chunk 1"):
        fs.run_fisher_sensitivity(
            model_dir, text_dir, out_60, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=6,
            emit_hout=hout_60, hout_sums="ieee", scratch_dir=scratch,
        )
    # Spill ran inside scratch (not out_60), and carry files landed inside scratch/.fisher_hout_carry (not hout_60)!
    assert spill_dirs_seen and spill_dirs_seen[0].parent == scratch
    assert list(out_60.glob(".act_spill_*")) == []
    assert not (hout_60 / ".fisher_hout_carry").exists()
    assert (scratch / ".fisher_hout_carry" / "r2_layer000.pt").is_file()

    # Resume and finish cleanly -> 0-bit identical, carry removed, sentinel untouched!
    monkeypatch.setattr(fs, "_save_chunk_ckpt", orig_save)
    res_60 = fs.run_fisher_sensitivity(
        model_dir, text_dir, out_60, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=6,
        emit_hout=hout_60, hout_sums="ieee", scratch_dir=scratch,
    )
    assert res_60["document"]["units"] == res_ref["document"]["units"]
    assert not (scratch / ".fisher_hout_carry").exists()
    assert list(scratch.glob(".act_spill_*")) == []
    assert sentinel.is_file() and sentinel.read_text(encoding="utf-8") == "do not delete"
    s_ref, s_60 = HoutSource(ref_hout, legacy=False), HoutSource(hout_60, legacy=False)
    for l in range(2):
        for k, v in s_ref.layer(l)["dense"].items():
            assert torch.equal(v, s_60.layer(l)["dense"][k])


# ---------------------------------------------------------------------------------------------------- #61
def test_issue61_single_node_relocated_path_resume_and_tamper_refusals(tmp_path: Path, monkeypatch):
    """Single-node checkpoint resumes across relocated model/text/out/hout paths while strictly refusing content changes."""
    tier_a = tmp_path / "sshfs_tier"
    tier_b = tmp_path / "nvme_tier"
    model_a = _make_tiny_qwen35_moe_dir(tier_a / "model", D=32, V=64, E=4)
    text_a = _make_calib_dir(tier_a / "calib", n_rows=8, seq_len=12, vocab=64, seed=61)
    out_a = tier_a / "sens"
    hout_a = tier_a / "hout"

    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 2)
    monkeypatch.setenv("FITQ_FISHER_CHUNK_CKPT", "1")

    # 1. Uninterrupted reference
    ref_sens, ref_hout = tmp_path / "ref_s61", tmp_path / "ref_h61"
    res_ref = fs.run_fisher_sensitivity(
        model_a, text_a, ref_sens, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=17,
        emit_hout=ref_hout, hout_sums="ieee",
    )

    # 2. Crash after chunk 1 on tier_a
    orig_save = fs._save_chunk_ckpt
    crash_once = [True]

    def _crash1(*a, **kw):
        p = orig_save(*a, **kw)
        if crash_once[0]:
            crash_once[0] = False
            raise RuntimeError("tier_a migration stop")
        return p

    monkeypatch.setattr(fs, "_save_chunk_ckpt", _crash1)
    with pytest.raises(RuntimeError, match="tier_a migration stop"):
        fs.run_fisher_sensitivity(
            model_a, text_a, out_a, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=17,
            emit_hout=hout_a, hout_sums="ieee",
        )
    monkeypatch.setattr(fs, "_save_chunk_ckpt", orig_save)

    # 3. Relocate ALL directories to completely different paths on tier_b and delete tier_a!
    model_b, text_b, out_b, hout_b = tier_b / "m_new", tier_b / "t_new", tier_b / "o_new", tier_b / "h_new"
    shutil.copytree(model_a, model_b)
    shutil.copytree(text_a, text_b)
    shutil.copytree(out_a, out_b)
    shutil.copytree(hout_a, hout_b)
    shutil.rmtree(tier_a)

    # Planted fault 1: modified model weight MUST refuse resume (model_sha256 mismatch)
    [wf] = list(model_b.glob("*.safetensors"))
    orig_tensors = load_file(wf)
    save_file({**orig_tensors, "lm_head.weight": orig_tensors["lm_head.weight"] + 1.0}, wf)
    with pytest.raises(FisherSensitivityError, match="model_sha256"):
        fs.run_fisher_sensitivity(
            model_b, text_b, out_b, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=17,
            emit_hout=hout_b, hout_sums="ieee",
        )
    save_file(orig_tensors, wf)

    # Planted fault 2: different valid calibration corpus MUST refuse resume (text_sha256 mismatch)
    text_other = _make_calib_dir(tier_b / "t_other", n_rows=8, seq_len=12, vocab=64, seed=99)
    with pytest.raises(FisherSensitivityError, match="text_sha256"):
        fs.run_fisher_sensitivity(
            model_b, text_other, out_b, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=17,
            emit_hout=hout_b, hout_sums="ieee",
        )

    # Planted fault 3: changed hout_sums option MUST refuse resume
    with pytest.raises(FisherSensitivityError, match="emit_hout"):
        fs.run_fisher_sensitivity(
            model_b, text_b, out_b, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=17,
            emit_hout=hout_b, hout_sums="split",
        )

    # 4. Clean resume at relocated paths -> 0-bit identical to uninterrupted run!
    res_b = fs.run_fisher_sensitivity(
        model_b, text_b, out_b, device="cpu", max_rows=8, max_tokens=12, n_probes=2, seed=17,
        emit_hout=hout_b, hout_sums="ieee",
    )
    assert res_b["document"]["units"] == res_ref["document"]["units"]
    s_ref, s_b = HoutSource(ref_hout, legacy=False), HoutSource(hout_b, legacy=False)
    for l in range(2):
        for k, v in s_ref.layer(l)["dense"].items():
            assert torch.equal(v, s_b.layer(l)["dense"][k])
