# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for I/O-amplification auto act-spill and multi-chunk fused H_out crash-resume heuristics."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fitq.budget import fisher_hout as fh_mod
from fitq.budget import fisher_sens as fs
from fitq.budget.fisher_hout import FisherHoutAccumulator, resolve_hout_persist_carry
from fitq.budget.fisher_math import FisherSensitivityError
from fitq.budget.sens_chunk import choose_spill_chunk_rows, chunk_ckpt_paths, should_stage_g_cur_on_cpu
from fitq.convert.ckpt import Checkpoint
from fitq.convert.sources import HoutSource
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

_GIB = 1 << 30


def test_auto_spill_large_non_huge_moe_io_amplification_and_gcur_gpu_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large non-huge MoEs exceeding host RAM auto-enable act_spill while keeping G_cur GPU-resident on >=80 GiB."""
    monkeypatch.delenv("FITQ_FISHER_ACT_SPILL", raising=False)
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    dev_cuda = torch.device("cuda", 0)

    # 1. 410 GiB 42-layer BF16 MoE (saved_w=carry_w=12288, huge_layer_vram=False) on 96 GiB GPU / 90 GiB RAM:
    # without spill ram_chunk_rows=12 -> 22 chunks (~18 TiB reads); auto-spill lifts to 64 (4 chunks) with G_cur=12 GiB on GPU.
    use_sp, cr = choose_spill_chunk_rows(
        B=256, S=2048, A=42, n_probes=4, carry_w=12288, saved_w=12288,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=12, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * _GIB, disk_free_override=1400 * _GIB,
        avail_host_ram_bytes=90 * _GIB, unified_override=False,
        max_layer_bytes=int(9.8 * _GIB), ckpt_bytes=410 * _GIB,
    )
    assert (use_sp, cr) == (True, 64)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr, S=2048, n_probes=4, carry_w=12288, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=96 * _GIB,
        avail_host_ram_bytes=90 * _GIB, unified_override=False,
    ) is False

    # 2. Wider carry_w=14336 on 96 GiB GPU / 90 GiB RAM: caps target to 52 (5 balanced chunks, G_cur=11.375 GiB on GPU).
    use_wc, cr_wc = choose_spill_chunk_rows(
        B=256, S=2048, A=42, n_probes=4, carry_w=14336, saved_w=12288,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=12, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * _GIB, disk_free_override=1400 * _GIB,
        avail_host_ram_bytes=90 * _GIB, unified_override=False,
        max_layer_bytes=int(9.8 * _GIB), ckpt_bytes=410 * _GIB,
    )
    assert (use_wc, cr_wc) == (True, 52)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_wc, S=2048, n_probes=4, carry_w=14336, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=96 * _GIB,
        avail_host_ram_bytes=90 * _GIB, unified_override=False,
    ) is False

    # 3. 80 GB ECC discrete GPU (79.3 GiB reported) / 90 GiB RAM: caps target to 52 (5 chunks, G_cur=9.75 GiB on GPU).
    ecc_80g = int(79.3 * _GIB)
    use_80, cr_80 = choose_spill_chunk_rows(
        B=256, S=2048, A=42, n_probes=4, carry_w=12288, saved_w=12288,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=12, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=ecc_80g, disk_free_override=1400 * _GIB,
        avail_host_ram_bytes=90 * _GIB, unified_override=False,
        max_layer_bytes=int(9.8 * _GIB), ckpt_bytes=410 * _GIB,
    )
    assert (use_80, cr_80) == (True, 52)
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=cr_80, S=2048, n_probes=4, carry_w=12288, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=ecc_80g,
        avail_host_ram_bytes=90 * _GIB, unified_override=False,
    ) is False

    # 4. 4x 64 GiB discrete host / 240 GiB RAM (B=64/shard, ram_chunk_rows=8 -> 8 chunks -> 1 single chunk of 64).
    use_4x, cr_4x = choose_spill_chunk_rows(
        B=64, S=2048, A=42, n_probes=4, carry_w=12288, saved_w=12288,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=4,
        ram_chunk_rows=8, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=64 * _GIB, disk_free_override=1400 * _GIB,
        avail_host_ram_bytes=240 * _GIB, unified_override=False,
        max_layer_bytes=int(9.8 * _GIB), ckpt_bytes=410 * _GIB,
    )
    assert (use_4x, cr_4x) == (True, 64)

    # 5. 128 GiB unified-memory workstation (121.6 GiB total, 115 GiB avail) on 410 GiB non-huge MoE:
    # lifts 16 -> 64 (4 chunks vs 16 chunks) while freeing 31.5 GiB of app_in_cpu from the shared pool.
    use_uni, cr_uni = choose_spill_chunk_rows(
        B=256, S=2048, A=42, n_probes=4, carry_w=12288, saved_w=12288,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=16, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=int(121.6 * _GIB), disk_free_override=1400 * _GIB,
        avail_host_ram_bytes=115 * _GIB, unified_override=True,
        max_layer_bytes=int(9.8 * _GIB), ckpt_bytes=410 * _GIB,
    )
    assert (use_uni, cr_uni) == (True, 64)


def test_auto_spill_negative_controls_small_models_tight_disk_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Small RAM-resident models, few-chunk runs, low I/O gain, tight disks, and explicit flags stay safe."""
    monkeypatch.delenv("FITQ_FISHER_ACT_SPILL", raising=False)
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    dev_cuda = torch.device("cuda", 0)

    base = dict(
        B=256, S=2048, A=42, n_probes=4, carry_w=12288, saved_w=12288,
        compact_history=False, huge_layer_vram=False, elem_b=2, dev=dev_cuda, sh_num=1,
        ram_chunk_rows=12, bwd_bs=4, spill_parent=tmp_path,
        vram_total_bytes=96 * _GIB, disk_free_override=1400 * _GIB,
        avail_host_ram_bytes=90 * _GIB, unified_override=False,
        max_layer_bytes=int(9.8 * _GIB), ckpt_bytes=410 * _GIB,
    )

    # 1. Small/medium models that fit in host RAM stay act_spill=off.
    assert choose_spill_chunk_rows(
        **{**base, "A": 32, "carry_w": 4096, "saved_w": 4096, "ram_chunk_rows": 16,
           "vram_total_bytes": 24 * _GIB, "avail_host_ram_bytes": 64 * _GIB, "ckpt_bytes": 16 * _GIB}
    ) == (False, 16)
    assert choose_spill_chunk_rows(
        **{**base, "A": 64, "carry_w": 5120, "saved_w": 5120, "ram_chunk_rows": 16,
           "vram_total_bytes": 48 * _GIB, "avail_host_ram_bytes": 96 * _GIB, "ckpt_bytes": 64 * _GIB}
    ) == (False, 16)
    # Even a 410 GiB model stays off when host RAM holds the full checkpoint (512 GiB avail).
    assert choose_spill_chunk_rows(**{**base, "avail_host_ram_bytes": 512 * _GIB}) == (False, 12)

    # 2. Few-chunk run (B=32, ram_chunk_rows=12 -> 3 chunks, saved_chunks=2 < 4) stays off.
    assert choose_spill_chunk_rows(**{**base, "B": 32}) == (False, 12)

    # 3. Marginal I/O savings ratio (< 4x saved weight reads vs spill write+read) stays off.
    # A=60, saved_w=16384 -> 3.75 GiB/row spill -> total spill I/O = 1920 GiB;
    # ckpt=100 GiB, 32 -> 6 chunks saves 2*26*100 = 5200 GiB (2.71x < 4x).
    assert choose_spill_chunk_rows(
        **{**base, "A": 60, "carry_w": 16384, "saved_w": 16384, "ram_chunk_rows": 8, "ckpt_bytes": 100 * _GIB}
    ) == (False, 8)

    # 4. Tight disk (<= 64 GiB free, or insufficient headroom above ram_chunk_rows) stays off.
    assert choose_spill_chunk_rows(**{**base, "disk_free_override": 64 * _GIB}) == (False, 12)
    assert choose_spill_chunk_rows(**{**base, "disk_free_override": 80 * _GIB}) == (False, 12)

    # 5. Compact-history non-huge, CPU device, legacy ckpt_bytes=0, and exhausted-cgroup avail_ram=0 stay off.
    assert choose_spill_chunk_rows(**{**base, "compact_history": True}) == (False, 12)
    assert choose_spill_chunk_rows(**{**base, "dev": torch.device("cpu")}) == (False, 12)
    assert choose_spill_chunk_rows(**{**base, "ckpt_bytes": 0}) == (False, 12)
    assert choose_spill_chunk_rows(**{**base, "avail_host_ram_bytes": 0}) == (False, 12)
    assert choose_spill_chunk_rows(
        **{**base, "vram_total_bytes": 64 * _GIB, "avail_host_ram_bytes": 0}
    ) == (False, 12)
    assert choose_spill_chunk_rows(
        **{**base, "avail_host_ram_bytes": 0, "unified_override": True}
    ) == (False, 12)

    # 6. Explicit CLI / env overrides always win.
    assert choose_spill_chunk_rows(**base, explicit_act_spill=False) == (False, 12)
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_ACT_SPILL", "0")
        assert choose_spill_chunk_rows(**base) == (False, 12)

    small_kw = {
        **base, "A": 32, "carry_w": 4096, "saved_w": 4096, "ram_chunk_rows": 16,
        "vram_total_bytes": 24 * _GIB, "avail_host_ram_bytes": 64 * _GIB, "ckpt_bytes": 16 * _GIB,
    }
    use_cli_on, cr_cli_on = choose_spill_chunk_rows(**small_kw, explicit_act_spill=True)
    assert use_cli_on is True and cr_cli_on >= 16
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_ACT_SPILL", "1")
        use_env_on, cr_env_on = choose_spill_chunk_rows(**small_kw)
        assert use_env_on is True and cr_env_on >= 16


def test_resolve_hout_persist_carry_matrix_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_hout_persist_carry enables carry on large/spilled multi-chunk runs while keeping fast/single-chunk RAM-only."""
    monkeypatch.delenv("FITQ_FISHER_CHUNK_CKPT", raising=False)
    monkeypatch.delenv("FITQ_FISHER_HOUT_DISK_CARRY", raising=False)

    # 1. Large non-huge multi-chunk checkpoints enable persist_carry automatically.
    assert resolve_hout_persist_carry(
        ckpt_on=True, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
        ckpt_bytes=410 * _GIB, avail_host_ram_bytes=90 * _GIB, n_chunks=5,
    ) is True
    assert resolve_hout_persist_carry(
        ckpt_on=True, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
        ckpt_bytes=410 * _GIB, avail_host_ram_bytes=512 * _GIB, n_chunks=4,
    ) is True
    # Checkpoint > 50% avail RAM (disk-streaming run) enables persist_carry.
    assert resolve_hout_persist_carry(
        ckpt_on=True, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
        ckpt_bytes=95 * _GIB, avail_host_ram_bytes=128 * _GIB, n_chunks=8,
    ) is True
    # Activation-spilled multi-chunk run enables persist_carry.
    assert resolve_hout_persist_carry(
        ckpt_on=True, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
        ckpt_bytes=16 * _GIB, avail_host_ram_bytes=64 * _GIB, n_chunks=4, use_act_spill=True,
    ) is True

    # 2. Small RAM-resident non-huge models stay RAM-only (zero carry disk writes).
    assert resolve_hout_persist_carry(
        ckpt_on=True, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
        ckpt_bytes=16 * _GIB, avail_host_ram_bytes=64 * _GIB, n_chunks=4, use_act_spill=False,
    ) is False
    assert resolve_hout_persist_carry(
        ckpt_on=True, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
        ckpt_bytes=64 * _GIB, avail_host_ram_bytes=128 * _GIB, n_chunks=4, use_act_spill=False,
    ) is False

    # 3. Single-chunk runs (n_chunks <= 1) keep persist_carry=False even for huge models,
    #    unless an existing checkpoint must be resumed/verified.
    assert resolve_hout_persist_carry(
        ckpt_on=True, huge_layer_vram=True, mem_carry_budget=16 * _GIB,
        ckpt_bytes=410 * _GIB, avail_host_ram_bytes=90 * _GIB, n_chunks=1, use_act_spill=True,
    ) is False
    assert resolve_hout_persist_carry(
        ckpt_on=True, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
        ckpt_bytes=16 * _GIB, avail_host_ram_bytes=64 * _GIB, n_chunks=1, has_existing_ckpt=True,
    ) is True

    # 4. Explicit env overrides always win.
    assert resolve_hout_persist_carry(
        ckpt_on=False, huge_layer_vram=True, mem_carry_budget=0,
        ckpt_bytes=410 * _GIB, avail_host_ram_bytes=90 * _GIB, n_chunks=5, has_existing_ckpt=True,
    ) is False
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_CHUNK_CKPT", "1")
        assert resolve_hout_persist_carry(
            ckpt_on=True, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
            ckpt_bytes=16 * _GIB, avail_host_ram_bytes=64 * _GIB, n_chunks=4,
        ) is True
        mp.setenv("FITQ_FISHER_HOUT_DISK_CARRY", "0")
        assert resolve_hout_persist_carry(
            ckpt_on=True, huge_layer_vram=True, mem_carry_budget=0,
            ckpt_bytes=410 * _GIB, avail_host_ram_bytes=90 * _GIB, n_chunks=5,
        ) is False
    with monkeypatch.context() as mp:
        for falsy in ("0", "off", "false", "no", " OFF ", "False"):
            mp.setenv("FITQ_FISHER_CHUNK_CKPT", falsy)
            assert resolve_hout_persist_carry(
                ckpt_on=True, huge_layer_vram=True, mem_carry_budget=0,
                ckpt_bytes=410 * _GIB, avail_host_ram_bytes=90 * _GIB, n_chunks=5,
                use_act_spill=True, has_existing_ckpt=True,
            ) is False
        mp.setenv("FITQ_FISHER_CHUNK_CKPT", "0")
        mp.setenv("FITQ_FISHER_HOUT_DISK_CARRY", "1")
        assert resolve_hout_persist_carry(
            ckpt_on=True, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
            ckpt_bytes=16 * _GIB, avail_host_ram_bytes=64 * _GIB, n_chunks=4,
        ) is True
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_HOUT_DISK_CARRY", "1")
        assert resolve_hout_persist_carry(
            ckpt_on=False, huge_layer_vram=False, mem_carry_budget=16 * _GIB,
            ckpt_bytes=16 * _GIB, avail_host_ram_bytes=64 * _GIB, n_chunks=1,
        ) is True


def test_e2e_large_ckpt_default_env_enables_hout_chunk_ckpt_crash_resume_and_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default unset env enables mid-shard H_out crash-resume for large non-huge checkpoints, honors =0 and 1-chunk."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_hc", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "cal_hc", n_rows=8, seq_len=12, vocab=64, seed=71)

    for env in ("FITQ_FISHER_CHUNK_CKPT", "FITQ_FISHER_HOUT_DISK_CARRY", "FITQ_FISHER_HOUT_CARRY_RAM"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr("fitq.budget.sens_fast.choose_fisher_bwd_bs", lambda **kw: 2)

    # Simulate a 410 GiB non-huge-layer checkpoint (huge_layer_vram remains False).
    monkeypatch.setattr(Checkpoint, "total_weight_bytes", lambda self: 410 * _GIB)

    # 1. Uninterrupted 4-chunk reference with unset env: carries persist during run and clean up on finalize.
    saved_paths: list[Path] = []
    orig_torch_save = fh_mod.atomic_hash_torch_save

    def _spy_torch_save(obj, dst_path, **kw):
        saved_paths.append(Path(dst_path))
        return orig_torch_save(obj, dst_path, **kw)

    monkeypatch.setattr(fh_mod, "atomic_hash_torch_save", _spy_torch_save)
    hout_ref = tmp_path / "hout_ref"
    sens_ref = tmp_path / "sens_ref"
    res_ref = fs.run_fisher_sensitivity(
        model_dir, text_dir, sens_ref, device="cpu", max_rows=8, max_tokens=12,
        n_probes=2, seed=19, emit_hout=hout_ref, hout_sums="ieee",
    )
    carry_saves = [p for p in saved_paths if p.parent.name == ".fisher_hout_carry"]
    assert len(carry_saves) == 6  # 2 layers x 3 non-final chunks
    assert not (hout_ref / ".fisher_hout_carry").exists()
    monkeypatch.setattr(fh_mod, "atomic_hash_torch_save", orig_torch_save)

    # 2. Mid-run crash after chunk 1 (with FITQ_FISHER_CHUNK_CKPT still unset!):
    #    chunk_ckpt + carry exist, corrupt carry fails closed, and resume matches uninterrupted 0-bit exact.
    orig_ckpt_save = fs._save_chunk_ckpt
    crash_once = [True]

    def _crash_chunk1(*args, **kwargs):
        p = orig_ckpt_save(*args, **kwargs)
        if crash_once[0]:
            crash_once[0] = False
            raise RuntimeError("simulated mid-run crash")
        return p

    sens_res = tmp_path / "sens_res"
    hout_res = tmp_path / "hout_res"
    monkeypatch.setattr(fs, "_save_chunk_ckpt", _crash_chunk1)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        fs.run_fisher_sensitivity(
            model_dir, text_dir, sens_res, device="cpu", max_rows=8, max_tokens=12,
            n_probes=2, seed=19, emit_hout=hout_res, hout_sums="ieee",
        )
    monkeypatch.setattr(fs, "_save_chunk_ckpt", orig_ckpt_save)

    ckpt_p, sha_p = chunk_ckpt_paths(sens_res, 0, 1)
    carry_l0 = hout_res / ".fisher_hout_carry" / "r2_layer000.pt"
    assert ckpt_p.is_file() and sha_p.is_file() and carry_l0.is_file()

    # Planted-fault RED control: 1-byte corruption in committed carry MUST fail closed on default-env resume.
    orig_bytes = carry_l0.read_bytes()
    bad = bytearray(orig_bytes)
    bad[len(bad) // 2] ^= 0xFF
    carry_l0.write_bytes(bytes(bad))
    with pytest.raises(FisherSensitivityError, match="SHA-256 mismatch"):
        fs.run_fisher_sensitivity(
            model_dir, text_dir, sens_res, device="cpu", max_rows=8, max_tokens=12,
            n_probes=2, seed=19, emit_hout=hout_res, hout_sums="ieee",
        )
    carry_l0.write_bytes(orig_bytes)

    # Clean resume finishes chunks 2..4 -> 0-bit exact parity with uninterrupted run!
    res_res = fs.run_fisher_sensitivity(
        model_dir, text_dir, sens_res, device="cpu", max_rows=8, max_tokens=12,
        n_probes=2, seed=19, emit_hout=hout_res, hout_sums="ieee",
    )
    assert res_res["document"] == res_ref["document"]
    assert not ckpt_p.exists() and not (hout_res / ".fisher_hout_carry").exists()
    s_ref, s_res = HoutSource(hout_ref, legacy=False), HoutSource(hout_res, legacy=False)
    for l in range(2):
        for k, v in s_ref.layer(l)["dense"].items():
            assert torch.equal(v, s_res.layer(l)["dense"][k])
    s_ref.close()
    s_res.close()

    # 3. Explicit FITQ_FISHER_CHUNK_CKPT=0 keeps RAM-only fast path (0 carry writes, 0 chunk_ckpt saves).
    saved_paths.clear()
    ckpt_calls: list[int] = []
    monkeypatch.setattr(fh_mod, "atomic_hash_torch_save", _spy_torch_save)
    monkeypatch.setattr(fs, "_save_chunk_ckpt", lambda *a, **kw: ckpt_calls.append(1))
    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_CHUNK_CKPT", "0")
        hout_off = tmp_path / "hout_off"
        fs.run_fisher_sensitivity(
            model_dir, text_dir, tmp_path / "sens_off", device="cpu", max_rows=8, max_tokens=12,
            n_probes=2, seed=19, emit_hout=hout_off, hout_sums="ieee",
        )
    assert [p for p in saved_paths if p.parent.name == ".fisher_hout_carry"] == []
    assert ckpt_calls == []

    # 4. Single-chunk run (chunk_rows=8 == B) on the same 410 GiB model skips carry & chunk_ckpt by default.
    saved_paths.clear()
    ckpt_calls.clear()
    hout_1c = tmp_path / "hout_1c"
    fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "sens_1c", device="cpu", max_rows=8, max_tokens=12,
        n_probes=2, seed=19, emit_hout=hout_1c, hout_sums="ieee", chunk_rows=8,
    )
    assert [p for p in saved_paths if p.parent.name == ".fisher_hout_carry"] == []
    assert ckpt_calls == []
    monkeypatch.setattr(fs, "_save_chunk_ckpt", orig_ckpt_save)
    monkeypatch.setattr(fh_mod, "atomic_hash_torch_save", orig_torch_save)

    # 5. Planted-fault control: orphan/corrupt chunk_ckpt on disk fails closed even on a 1-chunk restart with unset env.
    sens_bad_ckpt = tmp_path / "sens_bad_ckpt"
    sens_bad_ckpt.mkdir()
    bad_cp, _ = chunk_ckpt_paths(sens_bad_ckpt, 0, 1)
    bad_cp.write_bytes(b"corrupt partial checkpoint without sha256")
    with pytest.raises(FisherSensitivityError, match="missing companion"):
        fs.run_fisher_sensitivity(
            model_dir, text_dir, sens_bad_ckpt, device="cpu", max_rows=8, max_tokens=12,
            n_probes=2, seed=19, emit_hout=tmp_path / "hout_bad_ckpt", hout_sums="ieee", chunk_rows=8,
        )


def test_fisher_hout_accumulator_direct_init_forwards_ckpt_and_chunk_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct FisherHoutAccumulator construction resolves persist_carry from ckpt_bytes, avail_ram, and n_chunks."""
    monkeypatch.delenv("FITQ_FISHER_CHUNK_CKPT", raising=False)
    monkeypatch.delenv("FITQ_FISHER_HOUT_DISK_CARRY", raising=False)
    monkeypatch.delenv("FITQ_FISHER_HOUT_CARRY_RAM", raising=False)

    class _DummyArch:
        n_layers = 2
        no_grad_linears = ()
        st = None

        def identity(self):
            return {"model_type": "dummy", "layers": 2}

    cal = tmp_path / "cal_dir"
    cal.mkdir()
    ids = torch.zeros((4, 8), dtype=torch.int64)
    common = dict(
        arch=_DummyArch(), ids_all=ids, text_dir=cal, n_probes=2, seed=0,
        sh_idx=0, sh_num=1, my_pos=[0, 1, 2, 3], sums="ieee",
        avail_host_ram_bytes=90 * _GIB, huge_layer_vram=False,
    )
    acc_large = FisherHoutAccumulator(
        tmp_path / "h_large", **common, ckpt_bytes=410 * _GIB, n_chunks=5,
    )
    assert acc_large.persist_carry is True

    acc_single = FisherHoutAccumulator(
        tmp_path / "h_single", **common, ckpt_bytes=410 * _GIB, n_chunks=1,
    )
    assert acc_single.persist_carry is False

    acc_small = FisherHoutAccumulator(
        tmp_path / "h_small", **common, ckpt_bytes=16 * _GIB, n_chunks=5,
    )
    assert acc_small.persist_carry is False

    # Explicit falsy FITQ_FISHER_CHUNK_CKPT disables persist_carry even for direct persist_carry=None init.
    for idx, falsy in enumerate(("0", "off", "false", "no")):
        with monkeypatch.context() as mp:
            mp.setenv("FITQ_FISHER_CHUNK_CKPT", falsy)
            acc_off = FisherHoutAccumulator(
                tmp_path / f"h_off_{idx}", **common, persist_carry=None, ckpt_bytes=410 * _GIB, n_chunks=5,
            )
            assert acc_off.persist_carry is False

    with monkeypatch.context() as mp:
        mp.setenv("FITQ_FISHER_CHUNK_CKPT", "1")
        acc_on = FisherHoutAccumulator(
            tmp_path / "h_on", **common, persist_carry=None, ckpt_bytes=16 * _GIB, n_chunks=5,
        )
        assert acc_on.persist_carry is True
