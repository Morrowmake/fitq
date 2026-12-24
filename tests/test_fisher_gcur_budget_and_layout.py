"""Tests for Fisher G_cur 48/64 GiB GPU residency budget and contiguous CPU microbatch layout."""
from __future__ import annotations

import pytest
import torch

from fitq.budget.sens_chunk import should_stage_g_cur_on_cpu


def test_gcur_wide_carry_stays_on_48_and_64gib_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    dev_cuda = torch.device("cuda", 0)
    gib = 1 << 30

    # Wide looped carry (W=20736, P=4, chunk_rows=16, S=2048, bf16 = 5.06 GiB) fits comfortably on 48 & 64 GiB GPUs.
    for vram_g in (48, 64, 80, 96):
        assert should_stage_g_cur_on_cpu(
            dev=dev_cuda, chunk_rows=16, S=2048, n_probes=4, carry_w=20736, elem_b=2,
            huge_layer_vram=False, vram_total_bytes=vram_g * gib, unified_override=False,
        ) is False

    # Same 5.06 GiB G_cur still stages on CPU on 16/24/32 GiB GPUs (10% cap <= 3.2 GiB).
    for vram_g in (16, 24, 32):
        assert should_stage_g_cur_on_cpu(
            dev=dev_cuda, chunk_rows=16, S=2048, n_probes=4, carry_w=20736, elem_b=2,
            huge_layer_vram=False, vram_total_bytes=vram_g * gib, unified_override=False,
        ) is True

    # huge_layer_vram=True on 48/64 GiB still stages on CPU.
    for vram_g in (48, 64):
        assert should_stage_g_cur_on_cpu(
            dev=dev_cuda, chunk_rows=16, S=2048, n_probes=4, carry_w=20736, elem_b=2,
            huge_layer_vram=True, vram_total_bytes=vram_g * gib, unified_override=False,
        ) is True


def test_gcur_cpu_microbatch_layout_is_contiguous_and_bit_exact() -> None:
    torch.manual_seed(0)
    Bc, n_probes, Sc, W = 8, 4, 16, 32
    bwd_bs = 4
    G_gpu = torch.zeros((n_probes, Bc, Sc, W), dtype=torch.bfloat16)
    G_cpu = torch.zeros((Bc, n_probes, Sc, W), dtype=torch.bfloat16)

    # Head fill across variable-length microbatches (including Si < Sc tail zeroing).
    row_lens = [16, 12, 16, 14, 10, 8, 10, 9]
    for i in range(0, Bc, bwd_bs):
        j = min(Bc, i + bwd_bs)
        Si = max(row_lens[i:j])
        for p in range(n_probes):
            dx = torch.randn(j - i, Si, W, dtype=torch.bfloat16)
            G_gpu[p, i:j, :Si].copy_(dx)
            G_cpu[i:j, p, :Si].copy_(dx)

    # Verify microbatch slice is contiguous when Si == Sc and bit-exact after round-trip update.
    for i in range(0, Bc, bwd_bs):
        j = min(Bc, i + bwd_bs)
        Si = max(row_lens[i:j])
        if Si == Sc:
            assert G_cpu[i:j, :, :Si].is_contiguous()
        mb_gpu = G_gpu[:, i:j, :Si]
        mb_cpu = G_cpu[i:j, :, :Si].transpose(0, 1).contiguous()
        assert torch.equal(mb_gpu, mb_cpu)

        upd = torch.randn_like(mb_gpu)
        for p in range(n_probes):
            mb_gpu[p].copy_(upd[p])
            mb_cpu[p].copy_(upd[p])
        G_cpu[i:j, :, :Si].copy_(mb_cpu.transpose(0, 1).contiguous())
        if Si < Sc:
            G_gpu[:, i:j, Si:].zero_()
            G_cpu[i:j, :, Si:].zero_()

    assert torch.equal(G_gpu, G_cpu.transpose(0, 1))
