# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for non-huge high-RAM Fisher chunk_rows and fwd_bs sizing."""
from __future__ import annotations

import torch

from fitq.budget.fisher_sens import _choose_fisher_chunk_and_batch, _choose_fisher_fwd_bs
from fitq.budget.sens_fast import align_chunk_and_fwd_bs, choose_fisher_shard_block


def test_non_huge_wide_carry_high_ram_picks_chunk_rows_8_and_fwd_bs_8() -> None:
    """4-stream wide-carry non-huge MoE (carry_w=8192, A=40) on 8x 64GiB + 240GiB cap gets chunk_rows=8, fwd_bs=8."""
    dev_cuda = torch.device("cuda", 0)
    cr, bwd_bs = _choose_fisher_chunk_and_batch(
        B=16,
        S=2048,
        A=40,
        n_probes=2,
        carry_w=8192,
        saved_w=8192,
        compact_history=False,
        huge_layer_vram=False,
        elem_b=2,
        dev=dev_cuda,
        sh_num=8,
        max_host_ram_bytes=240 << 30,
        vram_total_bytes=64 << 30,
        target_bwd_bs=4,
    )
    assert cr == 8
    assert bwd_bs == 4

    sb = choose_fisher_shard_block(
        B_all=128,
        hw_bwd_bs=4,
        huge_layer_vram=False,
        is_moe=True,
        sh_num=8,
        offload_experts="auto",
        dev=dev_cuda,
        fwd_bs_fn=_choose_fisher_fwd_bs,
        vram_total_bytes=64 << 30,
    )
    fwd_bs = _choose_fisher_fwd_bs(
        chunk_rows=cr,
        bwd_bs=bwd_bs,
        huge_layer_vram=False,
        is_offloaded=True,
        dev=dev_cuda,
        vram_total_bytes=64 << 30,
    )
    cr_al, fwd_al = align_chunk_and_fwd_bs(cr, bwd_bs, fwd_bs, sb)
    assert (cr_al, fwd_al, sb) == (8, 8, 8)


def test_huge_layer_and_tight_ram_preserve_conservative_025_cap() -> None:
    """Huge-layer MoEs and <128 GiB host caps preserve the conservative 25% activation budget."""
    dev_cuda = torch.device("cuda", 0)
    cr_tight, bs_tight = _choose_fisher_chunk_and_batch(
        B=16,
        S=2048,
        A=40,
        n_probes=2,
        carry_w=8192,
        saved_w=8192,
        compact_history=False,
        huge_layer_vram=False,
        elem_b=2,
        dev=dev_cuda,
        sh_num=4,
        max_host_ram_bytes=96 << 30,
        vram_total_bytes=64 << 30,
        target_bwd_bs=4,
    )
    # 96/4 = 24 GiB/shard * 0.25 = 6 GiB // 1.25 GiB = 4 rows (not 6 -> 4; stays strictly conservative)
    assert cr_tight == 4 and bs_tight == 4

    cr_huge, bs_huge = _choose_fisher_chunk_and_batch(
        B=64,
        S=2048,
        A=40,
        n_probes=4,
        carry_w=22148,
        saved_w=22148,
        compact_history=False,
        huge_layer_vram=True,
        elem_b=2,
        dev=dev_cuda,
        sh_num=4,
        max_host_ram_bytes=160 << 30,
        vram_total_bytes=64 << 30,
    )
    assert cr_huge == 2 and bs_huge == 2
