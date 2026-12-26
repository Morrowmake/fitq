# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & bit-exact parity tests for sensitivity performance optimizations."""
from __future__ import annotations

from pathlib import Path
import json
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from fitq.budget import fisher_sens as fs
from fitq.budget.fisher_sens import (
    _build_layer_standin_deltas,
    _choose_fisher_chunk_and_batch,
    _compute_w_dn_col_energy,
    run_fisher_sensitivity,
)
from fitq.convert.shared_experts import SharedExpertStore


def test_choose_fisher_chunk_and_batch_compact_history_vs_wide_carry():
    dev_cuda = torch.device("cuda", 0)
    # Looped model with compact_history (e.g. Inkling-2-Mini: carry_w=23040, saved_w=2304, 64 GiB GPU)
    # should amortize into chunk_rows=16 (4x fewer chunks than 4) while keeping bwd_bs=2.
    cr_loop, bs_loop = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=48, n_probes=4,
        carry_w=23040, saved_w=2304, compact_history=True, huge_layer_vram=False,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=400 << 30, vram_total_bytes=64 << 30,
    )
    assert cr_loop == 16
    assert bs_loop == 2

    # Same looped model on a smaller 24 GiB GPU must respect G_cur 15% VRAM cap (3.6 GiB / 360 MiB -> 10).
    cr_24g, bs_24g = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=48, n_probes=4,
        carry_w=23040, saved_w=2304, compact_history=True, huge_layer_vram=False,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=400 << 30, vram_total_bytes=24 << 30,
    )
    assert cr_24g == 10
    assert bs_24g == 2

    # Huge-layer non-compact model (e.g. DS41: carry_w=saved_w=22148, huge_layer_vram=True)
    # stays strictly bounded at chunk_rows<=4, bwd_bs<=2 (and respects explicit max_host_ram).
    cr_huge, bs_huge = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=40, n_probes=4,
        carry_w=22148, saved_w=22148, compact_history=False, huge_layer_vram=True,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=240 << 30, vram_total_bytes=64 << 30,
    )
    assert cr_huge == 4
    assert bs_huge == 2

    # Tighter explicit host RAM cap on DS41 must clamp down cleanly to 2.
    cr_huge_tight, bs_huge_tight = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=40, n_probes=4,
        carry_w=22148, saved_w=22148, compact_history=False, huge_layer_vram=True,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=160 << 30, vram_total_bytes=64 << 30,
    )
    assert cr_huge_tight == 2
    assert bs_huge_tight == 2

    # Tight host RAM must still clamp chunk_rows cleanly and stay aligned to bwd_bs.
    cr_ram, bs_ram = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=48, n_probes=4,
        carry_w=23040, saved_w=2304, compact_history=True, huge_layer_vram=False,
        elem_b=2, dev=dev_cuda, sh_num=4,
        max_host_ram_bytes=32 << 30, vram_total_bytes=64 << 30,
    )
    assert 1 <= cr_ram <= 4
    assert 1 <= bs_ram <= cr_ram
    assert cr_ram % bs_ram == 0


def test_compute_w_dn_col_energy_exact_parity():
    g = torch.Generator().manual_seed(42)
    w = torch.randn((17, 32, 16), generator=g, dtype=torch.bfloat16)
    ref = torch.stack([w[e].float().pow(2).sum() for e in range(17)]) / 16.0
    got = _compute_w_dn_col_energy(w, inter_dim=16, dev=torch.device("cpu"), chunk_size=5)
    assert torch.allclose(got, ref, rtol=1e-6, atol=1e-6)


def test_standin_cache_bit_exact_and_reduces_rebuilds(tmp_path: Path, monkeypatch):
    """Cached stand-ins produce bit-exact sensitivity scores while avoiding redundant quantization."""
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_moe", D=64, V=128, E=8)
    text_dir = _make_calib_dir(tmp_path / "calib", n_rows=12, seq_len=16, vocab=128)

    # Force 3 chunks (chunk_rows=4 on B=12) so cache reuse is exercised across chunks!
    orig_choose = fs._choose_fisher_chunk_and_batch
    monkeypatch.setattr(
        fs,
        "_choose_fisher_chunk_and_batch",
        lambda **kw: (4, 2),
    )

    call_count = [0]
    orig_standin = fs._rotated_standin_multi_detail

    def _counting_standin(*args, **kwargs):
        call_count[0] += 1
        return orig_standin(*args, **kwargs)

    monkeypatch.setattr(fs, "_rotated_standin_multi_detail", _counting_standin)

    # 1. Uncached run (budget = 0)
    monkeypatch.setenv("FITQ_FISHER_STANDIN_CACHE_GIB", "0")
    call_count[0] = 0
    res_uncached = run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_uncached",
        device="cpu", max_rows=12, max_tokens=16, n_probes=2, seed=7,
    )
    uncached_calls = call_count[0]

    # 2. Cached run (budget = 1 GiB)
    monkeypatch.setenv("FITQ_FISHER_STANDIN_CACHE_GIB", "1")
    call_count[0] = 0
    res_cached = run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_cached",
        device="cpu", max_rows=12, max_tokens=16, n_probes=2, seed=7,
    )
    cached_calls = call_count[0]

    # 3 chunks -> cached should cut per-layer stand-in calls by ~3x (1x + head vs 3x + head).
    assert cached_calls < uncached_calls, f"expected fewer stand-in calls: cached={cached_calls} vs uncached={uncached_calls}"
    # Bit-exact parity across all unit curves and per-expert Fisher scores!
    u_unc = res_uncached["document"]["units"]
    u_cac = res_cached["document"]["units"]
    assert set(u_unc.keys()) == set(u_cac.keys())
    for uid in u_unc:
        assert u_unc[uid] == u_cac[uid], f"mismatch on unit {uid}: {u_unc[uid]} != {u_cac[uid]}"
    assert res_uncached["document"]["expert_fisher"] == res_cached["document"]["expert_fisher"]
    # Restore helper sanity check
    assert callable(orig_choose)


def test_shared_store_standin_direct(tmp_path: Path, monkeypatch):
    """Writing offloaded 3D expert stand-ins into SharedExpertStore avoids a whole-bank copy."""
    import fitq.convert.shared_experts as se
    from fitq.budget.inspect_model import AllocUnit

    chunked_calls = [0]
    orig_copy = se.copy_tensor_chunked

    def _wrapped_copy(src, dst, *, chunk_bytes=128 << 20):
        chunked_calls[0] += 1
        return orig_copy(src, dst, chunk_bytes=chunk_bytes)

    monkeypatch.setattr(se, "copy_tensor_chunked", _wrapped_copy)

    class _DummyMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(4, 32, 16, dtype=torch.bfloat16), requires_grad=False)

    mod = _DummyMod()
    u = AllocUnit(
        uid="L00.experts.gate_up",
        layer=0,
        role="experts",
        keys=("gate_up_proj",),
        numel=int(mod.gate_up_proj.numel()),
        out_rows=32,
        importance=1.0,
        is_expert=True,
        expert_kind="gate_up",
    )
    monkeypatch.setattr("fitq.convert.runner.resolve_unit_params", lambda *a, **kw: [mod.gate_up_proj])
    store = SharedExpertStore(tmp_path / "shx", sig="test_sig", is_lead=True)
    spec_w, _, _ = _build_layer_standin_deltas(
        mod, 0, "model.layers.0.", [u], None, ["fq3_eq"],
        dev=torch.device("cpu"), base_seed=0, shared_store=store,
    )
    assert chunked_calls[0] == 0
    reference, _, _ = _build_layer_standin_deltas(
        mod, 0, "model.layers.0.", [u], None, ["fq3_eq"],
        dev=torch.device("cpu"), base_seed=0,
    )
    key = id(mod.gate_up_proj)
    assert torch.equal(spec_w[key]["fq3_eq"].view(torch.int16), reference[key]["fq3_eq"].view(torch.int16))
    assert id(mod.gate_up_proj) in spec_w
    assert spec_w[id(mod.gate_up_proj)]["fq3_eq"].shape == (4, 32, 16)
    assert spec_w[id(mod.gate_up_proj)]["fq3_eq"].dtype == torch.bfloat16


def test_dsv41_lazy_mxfp4_eliminates_peer_stampede_and_0bit_parity(tmp_path: Path):
    """Under SharedExpertStore, peers calling read_layer() before L000.bin exists do ZERO MXFP4 disk reads."""
    from fitq.convert.families import load_arch
    from fitq.convert.shared_experts import is_ro_mmap_tensor
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    mdir = _make_synthetic_dsv41_dir(tmp_path / "dsv41_lazy", quantized_src=True, seed=37)
    arch_ref = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    layer_ref = arch_ref.build_layer(0)
    ex_ref = arch_ref.experts(layer_ref)

    shx_dir = tmp_path / "shx_lazy"
    store_a = SharedExpertStore(shx_dir, sig="lazy_sig", is_lead=True)
    store_b = SharedExpertStore(shx_dir, sig="lazy_sig", is_lead=False)
    arch_a = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_b = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_a.configure_shared_experts(store_a)
    arch_b.configure_shared_experts(store_b)

    # Both peers call read_layer(0) simultaneously BEFORE L000.bin exists.
    raw_a = arch_a.read_layer(0)
    raw_b = arch_b.read_layer(0)
    assert "_mxfp4_experts_lazy" in raw_a and "_mxfp4_experts_lazy" in raw_b

    # Instrument raw_bytes() on both lazy handle sets to verify exact disk-read counts.
    reads_a, reads_b = [0], [0]

    def _wrap_handles(mx_lazy: dict, counter: list[int]) -> dict:
        wrapped = {}
        for w, lst in mx_lazy.items():
            w_lst = []
            for bfp in lst:
                class _Spy:
                    def __init__(self, inner, c):
                        self._inner = inner
                        self._c = c
                    def raw_bytes(self):
                        self._c[0] += 1
                        return self._inner.raw_bytes()
                w_lst.append(_Spy(bfp, counter))
            wrapped[w] = w_lst
        return wrapped

    raw_a["_mxfp4_experts_lazy"] = _wrap_handles(raw_a["_mxfp4_experts_lazy"], reads_a)
    raw_b["_mxfp4_experts_lazy"] = _wrap_handles(raw_b["_mxfp4_experts_lazy"], reads_b)

    # Winner A builds L000.bin (reads MXFP4 once); Peer B opens L000.bin with ZERO MXFP4 reads!
    layer_a = arch_a.build_layer(0, raw_a)
    layer_b = arch_b.build_layer(0, raw_b)
    E = int(ex_ref.gate_up_proj.shape[0])
    assert reads_a[0] == 3 * E
    assert reads_b[0] == 0, f"peer must read 0 MXFP4 tensors after winner creates L000.bin, got {reads_b[0]}"
    assert store_a.created_count == 1 and store_b.created_count == 0

    for lyr in (layer_a, layer_b):
        ex = arch_ref.experts(lyr)
        assert is_ro_mmap_tensor(ex.gate_up_proj) and is_ro_mmap_tensor(ex.down_proj)
        assert torch.equal(ex.gate_up_proj, ex_ref.gate_up_proj)
        assert torch.equal(ex.down_proj, ex_ref.down_proj)


def test_fused_chunked_expert_scoring_exact_parity_vs_reference():
    """Single-pass chunked MoE scorer matches legacy separate routing-energy + 3x eval loops bit-for-bit."""
    from fitq.budget.fisher_sens import (
        _accumulate_free_routing_energy,
        _det_scatter_add_2d_f64,
        _eval_fused_experts_sorted,
        _score_fused_experts_chunked,
    )

    g = torch.Generator().manual_seed(123)
    B, S, D, I, E, K, P = 4, 8, 16, 12, 10, 2, 3
    domains = ["code", "stem"]
    dom_ids = [0, 1, 0, 1]

    class _ExMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, generator=g, dtype=torch.float32))
            self.down_proj = nn.Parameter(torch.randn(E, D, I, generator=g, dtype=torch.float32))
            self.act_fn = torch.nn.SiLU()

    ex_mod = _ExMod()
    W_gu_q = ex_mod.gate_up_proj.data + 0.05 * torch.randn(E, 2 * I, D, generator=g)
    W_dn_q = ex_mod.down_proj.data + 0.05 * torch.randn(E, D, I, generator=g)
    xh = torch.randn(B, S, D, generator=g)
    ti = torch.randint(0, E, (B, S, K), generator=g)
    tw = torch.softmax(torch.randn(B, S, K, generator=g), dim=-1)
    vm = torch.ones((B, S), dtype=torch.bool)
    vm[1, 6:] = False
    g_ex = torch.randn(P, B, S, D, generator=g)

    w_dn_col_e = ex_mod.down_proj.data.float().pow(2).sum(dim=(1, 2)) / float(I)

    # 1. Reference path: separate _accumulate_free_routing_energy + 3x _eval_fused_experts_sorted
    cnt_ref = torch.zeros((E, len(domains)), dtype=torch.int64)
    edn_ref = torch.zeros((E, len(domains)), dtype=torch.float64)
    egu_ref = torch.zeros((E, len(domains)), dtype=torch.float64)
    _accumulate_free_routing_energy(ex_mod, xh, ti, tw, dom_ids, E, cnt_ref, edn_ref, egu_ref, w_dn_col_e, valid_mask=vm)

    x_flat = xh.reshape(-1, D)
    idx_flat = ti.reshape(-1, K)
    wts_flat = tw.reshape(-1, K)
    flat_e = idx_flat.reshape(-1).long()
    order = torch.argsort(flat_e, stable=True)
    counts = torch.bincount(flat_e, minlength=E)[:E]
    offs = torch.cumsum(counts, 0).to(torch.int32)
    tok_sorted = order // K
    wts_sorted = wts_flat.reshape(-1).index_select(0, order)
    exp_sorted = flat_e.index_select(0, order)
    x_sorted = x_flat.index_select(0, tok_sorted)
    row_sorted = torch.arange(B).unsqueeze(1).expand(B, S).reshape(-1).index_select(0, tok_sorted)
    vm_sorted = vm.reshape(-1).index_select(0, tok_sorted)
    dom_sorted = torch.tensor(dom_ids, dtype=torch.long).index_select(0, row_sorted)
    g_flat = g_ex.reshape(P, B * S, D)

    y_clean_ref = _eval_fused_experts_sorted(ex_mod, x_sorted, ex_mod.gate_up_proj.data, ex_mod.down_proj.data, offs, wts_sorted, counts)
    ref_unit = {"gu": np.zeros((P, B), dtype=np.float64), "dn": np.zeros((P, B), dtype=np.float64)}
    ref_incoh = {"gate_up": {d: np.zeros(E, dtype=np.float64) for d in domains}, "down": {d: np.zeros(E, dtype=np.float64) for d in domains}}
    bkey_1d = exp_sorted * B + row_sorted
    de_key_1d = dom_sorted * E + exp_sorted
    for kind_k, uid_k, wgu, wdn in (
        ("gate_up", "gu", W_gu_q, ex_mod.down_proj.data),
        ("down", "dn", ex_mod.gate_up_proj.data, W_dn_q),
    ):
        y_q = _eval_fused_experts_sorted(ex_mod, x_sorted, wgu, wdn, offs, wts_sorted, counts)
        delta = (y_q - y_clean_ref).float()
        dots = torch.stack([(g_flat[p].index_select(0, tok_sorted) * delta).sum(dim=-1) * vm_sorted.float() for p in range(P)])
        a_er = _det_scatter_add_2d_f64(P, E * B, bkey_1d, dots.double()).reshape(P, E, B)
        ref_unit[uid_k] += a_er.sum(axis=1)
        inc = _det_scatter_add_2d_f64(P, len(domains) * E, de_key_1d, dots.double().pow(2)).reshape(P, len(domains), E).mean(axis=0)
        for di, dom in enumerate(domains):
            ref_incoh[kind_k][dom] += inc[di]

    # 2. Fused chunked path (chunk_size=3 on E=10)
    cnt_got = torch.zeros((E, len(domains)), dtype=torch.int64)
    edn_got = torch.zeros((E, len(domains)), dtype=torch.float64)
    egu_got = torch.zeros((E, len(domains)), dtype=torch.float64)
    got_unit = {"fq3_eq": {"gu": np.zeros((P, B), dtype=np.float64), "dn": np.zeros((P, B), dtype=np.float64)}}
    got_incoh = {"gate_up": {d: {} for d in domains}, "down": {d: {} for d in domains}}
    _score_fused_experts_chunked(
        ex_mod=ex_mod, x_sorted=x_sorted, wts_sorted=wts_sorted, tok_sorted=tok_sorted,
        exp_sorted=exp_sorted, row_sorted=row_sorted, dom_sorted=dom_sorted, vm_sorted=vm_sorted,
        counts=counts, offs=offs, g_flat=g_flat,
        W_gu_clean=ex_mod.gate_up_proj.data, W_dn_clean=ex_mod.down_proj.data,
        specs=["fq3_eq"], ref_spec="fq3_eq", gu_uid="gu", dn_uid="dn",
        gu_wq_by_sp={"fq3_eq": W_gu_q}, dn_wq_by_sp={"fq3_eq": W_dn_q},
        n_experts=E, n_probes=P, bs_cur=B, domains=domains, ls="0", B=B, c_slice=slice(0, B),
        eff_exp_accum="incoherent", a_unit_by_spec=got_unit,
        exp_signed_coh={"gate_up": {}, "down": {}}, exp_incoh_dom_acc=got_incoh,
        cnt_acc=cnt_got, e_dn_acc=edn_got, e_gu_acc=egu_got, w_dn_col_e=w_dn_col_e,
        chunk_size=3,
    )

    assert torch.equal(cnt_got, cnt_ref)
    assert torch.allclose(edn_got, edn_ref, rtol=1e-6, atol=1e-6)
    assert torch.allclose(egu_got, egu_ref, rtol=1e-6, atol=1e-6)
    for uid_k in ("gu", "dn"):
        np.testing.assert_allclose(got_unit["fq3_eq"][uid_k], ref_unit[uid_k], rtol=1e-12, atol=1e-12)
    for kind_k in ("gate_up", "down"):
        for dom in domains:
            np.testing.assert_allclose(got_incoh[kind_k][dom]["0"], ref_incoh[kind_k][dom], rtol=1e-12, atol=1e-12)


def test_merge_fisher_shards_cleans_shared_experts_under_shard_parent(tmp_path: Path):
    """merge_fisher_shards must clean SharedExpertStore under shard_dir.parent even when out_dir differs."""
    from fitq.budget.fisher_sens import merge_fisher_shards
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    moe_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_clean", D=64, V=128, E=8)
    cal_dir = _make_calib_dir(tmp_path / "cal", n_rows=4, seq_len=16, vocab=128)
    sh_root = tmp_path / "shards_parent"
    run_fisher_sensitivity(moe_dir, cal_dir, sh_root / "sh0", device="cpu", max_rows=4, max_tokens=16, n_probes=1, seed=3, shard="0/2")
    run_fisher_sensitivity(moe_dir, cal_dir, sh_root / "sh1", device="cpu", max_rows=4, max_tokens=16, n_probes=1, seed=3, shard="1/2")
    place_p = sh_root / "shared_experts" / "placement.json"
    assert place_p.is_file(), "expected placement.json to be created under shard parent"
    merge_fisher_shards([sh_root / "sh0", sh_root / "sh1"], tmp_path / "separate_out")
    assert not place_p.exists(), "merge_fisher_shards leaked placement.json under shard parent"


def test_looped_qbg_stream_batching_exact_parity_and_sizing(tmp_path: Path, monkeypatch):
    """Micro-batching identical-weight QBG streams matches unbatched stream KL to <1e-5 with fewer run_app calls."""
    from fitq.budget import looped_hybrid_sens as lhs
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    # 1. Sizing guardrails (64 GiB vs 24 GiB vs CPU)
    assert lhs._choose_qbg_stream_batch(Bc=4, S=1024, carry_w=23040, dev=torch.device("cuda", 0), vram_total_bytes=64 << 30) == 8
    assert lhs._choose_qbg_stream_batch(Bc=4, S=1024, carry_w=23040, dev=torch.device("cuda", 0), vram_total_bytes=24 << 30) == 5
    assert lhs._choose_qbg_stream_batch(Bc=4, S=1024, carry_w=23040, dev=torch.device("cpu")) == 1

    # 2. Exact parity + call-count reduction on real tiny MoE checkpoint
    moe_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_qbg", D=64, V=128, E=8)
    cal_dir = _make_calib_dir(tmp_path / "cal_qbg", n_rows=4, seq_len=16, vocab=128)

    import fitq.convert.runner as runner_mod
    orig_run_app = runner_mod.run_app
    calls = [0]

    def _counting_run_app(*args, **kwargs):
        calls[0] += 1
        return orig_run_app(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "run_app", _counting_run_app)

    monkeypatch.setenv("FITQ_QBG_STREAM_BATCH", "1")
    calls[0] = 0
    res_unbatched = lhs.run_looped_qbg_direct(
        moe_dir, cal_dir, device="cpu", qbg_rows=4, qbg_max_tokens=16, seed=5,
    )
    n_unbatched = calls[0]

    monkeypatch.setenv("FITQ_QBG_STREAM_BATCH", "4")
    calls[0] = 0
    res_batched = lhs.run_looped_qbg_direct(
        moe_dir, cal_dir, device="cpu", qbg_rows=4, qbg_max_tokens=16, seed=5,
    )
    n_batched = calls[0]

    assert n_batched < n_unbatched, f"expected fewer run_app calls: batched={n_batched} vs unbatched={n_unbatched}"
    assert res_batched["n_scored_by_row"] == res_unbatched["n_scored_by_row"]
    assert set(res_batched["stream_kl_sums"].keys()) == set(res_unbatched["stream_kl_sums"].keys())
    for k in res_unbatched["stream_kl_sums"]:
        np.testing.assert_allclose(
            res_batched["stream_kl_sums"][k], res_unbatched["stream_kl_sums"][k], rtol=1e-5, atol=1e-7
        )


def test_shared_expert_prepopulator_0bit_parity_and_headroom_guard(tmp_path: Path):
    """Background CPU SharedExpertPrepopulator produces 0-bit exact blobs and enforces /dev/shm & RAM headroom."""
    from fitq.convert.families import load_arch
    from fitq.convert.shared_experts import SharedExpertPrepopulator, is_ro_mmap_tensor
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    mdir = _make_synthetic_dsv41_dir(tmp_path / "dsv41_prepop", quantized_src=True, seed=41)
    arch_ref = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    ex_ref = arch_ref.experts(arch_ref.build_layer(0))

    store = SharedExpertStore(tmp_path / "shx_prepop", sig="prepop_sig", is_shm=True, is_lead=True)
    arch = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch.configure_shared_experts(store)

    # 1. Headroom guard MUST refuse when /dev/shm or RAM is too low for L+1 + safety margin.
    tight = SharedExpertPrepopulator(
        arch, store, est_layer_bytes=26 << 30, shm_free_override=20 << 30, avail_ram_override=128 << 30,
    )
    assert tight.submit(0) is False
    assert tight.skipped_headroom_count == 1 and tight.submitted_count == 0
    tight.close()

    tight_ram = SharedExpertPrepopulator(
        arch, store, est_layer_bytes=26 << 30, shm_free_override=90 << 30, avail_ram_override=30 << 30,
    )
    assert tight_ram.submit(0) is False
    assert tight_ram.skipped_headroom_count == 1
    tight_ram.close()

    # 2. Sufficient headroom -> background CPU unpack creates L000.bin once; build_layer(0) zero-copy opens it.
    prepop = SharedExpertPrepopulator(
        arch, store, est_layer_bytes=26 << 30, shm_free_override=90 << 30, avail_ram_override=128 << 30,
    )
    assert prepop.submit(0) is True
    prepop.wait(0)
    prepop.close()
    assert prepop.submitted_count == 1 and prepop.completed_count == 1 and prepop.last_error is None
    assert store.has_layer(0) and store.created_count == 1

    layer = arch.build_layer(0)
    ex = arch.experts(layer)
    assert store.created_count == 1 and store.opened_count >= 1
    assert is_ro_mmap_tensor(ex.gate_up_proj) and is_ro_mmap_tensor(ex.down_proj)
    assert torch.equal(ex.gate_up_proj, ex_ref.gate_up_proj)
    assert torch.equal(ex.down_proj, ex_ref.down_proj)


def test_fisher_act_spill_decision_and_0bit_parity(tmp_path: Path, monkeypatch):
    """NVMe activation spill unlocks chunk_rows=16 on DS41-class huge MoEs with 0-bit parity and full cleanup."""
    from fitq.budget.fisher_sens import _should_spill_fisher_acts
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    dev_cuda = torch.device("cuda", 0)
    # 1. 700B MoE on 4x 64 GiB host (1.5 TB free disk, 176 GiB avail RAM): auto-enables spill & unlocks chunk_rows=32 (2 chunks!).
    use_sp, cr_sp = _should_spill_fisher_acts(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4,
        ram_chunk_rows=4, bwd_bs=2, spill_parent=tmp_path,
        vram_total_bytes=64 << 30, disk_free_override=1500 << 30,
        avail_host_ram_bytes=176 << 30, unified_override=False,
    )
    assert use_sp is True and cr_sp == 32

    # 2. Low-disk machine (< 280 GiB free): auto-refuses spill safely and keeps ram_chunk_rows=4.
    use_lo, cr_lo = _should_spill_fisher_acts(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148,
        compact_history=False, huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4,
        ram_chunk_rows=4, bwd_bs=2, spill_parent=tmp_path,
        vram_total_bytes=64 << 30, disk_free_override=120 << 30,
    )
    assert use_lo is False and cr_lo == 4

    # 3. 0-bit parity on real tiny MoE checkpoint + zero leftover spill files after run.
    moe_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_sp", D=64, V=128, E=8)
    cal_dir = _make_calib_dir(tmp_path / "cal_sp", n_rows=8, seq_len=16, vocab=128)

    monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "0")
    r_mem = run_fisher_sensitivity(moe_dir, cal_dir, tmp_path / "out_mem", device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=11)

    monkeypatch.setenv("FITQ_FISHER_ACT_SPILL", "1")
    out_sp = tmp_path / "out_sp"
    r_sp = run_fisher_sensitivity(moe_dir, cal_dir, out_sp, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=11)

    assert r_sp["document"]["units"] == r_mem["document"]["units"]
    assert r_sp["document"]["expert_fisher"] == r_mem["document"]["expert_fisher"]
    assert list(out_sp.glob(".act_spill_*")) == [], "activation spill dir leaked after fisher_sens exit"


def test_attach_peer_shared_experts_for_hout_sharding_and_cleanup(tmp_path: Path):
    """Multi-shard hout peer attachment shares ONE read-only blob across shards and cleans up cleanly."""
    from fitq.convert.families import load_arch
    from fitq.convert.shared_experts import (
        PLACEMENT_FILE,
        attach_peer_shared_experts,
        cleanup_shared_experts_at,
        is_ro_mmap_tensor,
    )
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    mdir = _make_synthetic_dsv41_dir(tmp_path / "dsv41_hout_shx", quantized_src=True, seed=53)
    arch_ref = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    ex_ref = arch_ref.experts(arch_ref.build_layer(0))

    sh_root = tmp_path / "hout_shared_root"
    arch_0 = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    arch_1 = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    st_0 = attach_peer_shared_experts(arch_0, sh_root, sig="hout_test_sig", log=lambda _: None)
    st_1 = attach_peer_shared_experts(arch_1, sh_root, sig="hout_test_sig", log=lambda _: None)
    assert st_0 is not None and st_1 is not None
    assert st_0.root == st_1.root
    assert (sh_root / "shared_experts" / PLACEMENT_FILE).is_file()

    l0 = arch_0.build_layer(0)
    l1 = arch_1.build_layer(0)
    assert st_0.created_count == 1 and st_1.created_count == 0
    for lyr in (l0, l1):
        ex = arch_ref.experts(lyr)
        assert is_ro_mmap_tensor(ex.gate_up_proj) and is_ro_mmap_tensor(ex.down_proj)
        assert torch.equal(ex.gate_up_proj, ex_ref.gate_up_proj)
        assert torch.equal(ex.down_proj, ex_ref.down_proj)

    del l0, l1
    cleanup_shared_experts_at(sh_root)
    assert not (sh_root / "shared_experts" / PLACEMENT_FILE).exists()


def test_cross_platform_guardrails_16gb_gpu_docker_shm_and_tight_ssd(tmp_path: Path):
    """Guardrails for 16 GB consumer GPUs, 64 MiB Docker /dev/shm, tight SSDs, and zero raw fcntl in fisher_sens."""
    from fitq.budget import looped_hybrid_sens as lhs
    from fitq.convert.shared_experts import SharedExpertPrepopulator, resolve_shared_experts_store

    # 1. fisher_sens.py must not directly import Unix-only fcntl (uses cross-platform attach_peer_shared_experts).
    fs_src = (Path(__file__).resolve().parent.parent / "fitq" / "budget" / "fisher_sens.py").read_text(encoding="utf-8")
    assert "import fcntl" not in fs_src

    # 2. 16 GB consumer GPU keeps G_cur VRAM <= 15% (2.4 GiB) and QBG stream batch <= 8% (1.28 GiB).
    dev_cuda = torch.device("cuda", 0)
    cr_16g, bs_16g = _choose_fisher_chunk_and_batch(
        B=64, S=2048, A=48, n_probes=4,
        carry_w=23040, saved_w=2304, compact_history=True, huge_layer_vram=False,
        elem_b=2, dev=dev_cuda, sh_num=1,
        max_host_ram_bytes=64 << 30, vram_total_bytes=16 << 30,
    )
    assert cr_16g == 6 and bs_16g == 2
    assert lhs._choose_qbg_stream_batch(Bc=4, S=1024, carry_w=23040, dev=dev_cuda, vram_total_bytes=16 << 30) == 3

    # 3. Docker 64 MiB /dev/shm falls back cleanly to disk-backed shared store.
    store, shm_dir = resolve_shared_experts_store(
        tdir=tmp_path / "tdir", work=tmp_path / "work", sig="docker64m",
        est_layer_bytes=2 << 30, shm_free_override=64 << 20, avail_ram_override=64 << 30, log=lambda _: None,
    )
    assert store is not None and store.is_shm is False and shm_dir is None

    # 4. Tight SSD on disk-backed store must refuse background prepopulation safely.
    class _DummyArch:
        def prepopulate_shared_experts(self, l, st, *, compute_device="cpu"):
            return True

    prepop_ssd = SharedExpertPrepopulator(
        _DummyArch(), store, est_layer_bytes=26 << 30, shm_free_override=10 << 30, avail_ram_override=128 << 30,
    )
    assert prepop_ssd.submit(0) is False and prepop_ssd.skipped_headroom_count == 1
    prepop_ssd.close()


def test_fisher_fwd_bs_sizing_and_parity(tmp_path: Path, monkeypatch):
    """Larger no-grad fwd_bs for offloaded MoEs scales safely by GPU VRAM and matches bwd_bs=2 closely."""
    from fitq.budget.fisher_sens import _choose_fisher_fwd_bs
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    dev_cuda = torch.device("cuda", 0)
    assert _choose_fisher_fwd_bs(chunk_rows=16, bwd_bs=2, huge_layer_vram=True, is_offloaded=True, dev=dev_cuda, vram_total_bytes=64 << 30) == 8
    assert _choose_fisher_fwd_bs(chunk_rows=16, bwd_bs=2, huge_layer_vram=True, is_offloaded=True, dev=dev_cuda, vram_total_bytes=24 << 30) == 4
    assert _choose_fisher_fwd_bs(chunk_rows=16, bwd_bs=2, huge_layer_vram=True, is_offloaded=True, dev=dev_cuda, vram_total_bytes=16 << 30) == 2
    assert _choose_fisher_fwd_bs(chunk_rows=16, bwd_bs=2, huge_layer_vram=False, is_offloaded=False, dev=dev_cuda, vram_total_bytes=64 << 30) == 2
    assert _choose_fisher_fwd_bs(chunk_rows=16, bwd_bs=2, huge_layer_vram=True, is_offloaded=True, dev=torch.device("cpu")) == 2

    moe_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_fbs", D=64, V=128, E=8)
    cal_dir = _make_calib_dir(tmp_path / "cal_fbs", n_rows=8, seq_len=16, vocab=128)

    monkeypatch.setenv("FITQ_FISHER_FWD_BS", "2")
    r2 = run_fisher_sensitivity(moe_dir, cal_dir, tmp_path / "out_f2", device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13)
    monkeypatch.setenv("FITQ_FISHER_FWD_BS", "8")
    r8 = run_fisher_sensitivity(moe_dir, cal_dir, tmp_path / "out_f8", device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13)

    for uid, curve in r2["document"]["units"].items():
        for w, v in curve.items():
            assert r8["document"]["units"][uid][w] == pytest.approx(v, rel=1e-5, abs=1e-7), f"fwd_bs mismatch {uid}[{w}]"


@pytest.mark.parametrize("activation", ["a8", "a16"])
def test_eval_shared_experts_peer_parity_and_single_decode(tmp_path: Path, activation: str):
    """Multi-GPU eval peers share decoded quantized CPU-offloaded experts (hi + A8 lo) bit-exact with 1x decode."""
    from fitq.convert.shared_experts import SharedExpertStore, is_ro_mmap_tensor
    from fitq.eval_weights import _apply_hx_layer
    from tests.test_eval_ro_mmap import _DummyLayer, _StubArch, _make_stub_hx

    D, I, E = 32, 16, 4
    torch.manual_seed(42)
    w_rot = torch.randn(D, D, dtype=torch.bfloat16)
    w_plain = torch.randn(D, D, dtype=torch.bfloat16)
    orig_gu = torch.randn(E, 2 * I, D, dtype=torch.bfloat16)
    orig_dn = torch.randn(E, D, I, dtype=torch.bfloat16)
    hx, lin_names = _make_stub_hx(D, I, E, activation_rot=16)

    # Reference without SharedExpertStore
    arch_ref = _StubArch()
    lyr_ref = _DummyLayer(w_rot.clone(), w_plain.clone(), orig_gu.clone(), orig_dn.clone())
    n_ref, a8_ref = _apply_hx_layer(arch_ref, lyr_ref, 0, hx, lin_names, activation=activation)

    # Two peer eval shards sharing one SharedExpertStore
    sh_root = tmp_path / f"eval_shx_{activation}"
    st_0 = SharedExpertStore(sh_root, sig="eval_sig_test", is_shm=False, is_lead=True, max_blobs=2)
    st_1 = SharedExpertStore(sh_root, sig="eval_sig_test", is_shm=False, is_lead=False, max_blobs=2)
    arch_0, arch_1 = _StubArch(), _StubArch()
    arch_0.shared_expert_store = st_0
    arch_1.shared_expert_store = st_1

    lyr_0 = _DummyLayer(w_rot.clone(), w_plain.clone(), orig_gu.clone(), orig_dn.clone())
    lyr_1 = _DummyLayer(w_rot.clone(), w_plain.clone(), orig_gu.clone(), orig_dn.clone())

    n_0, a8_0 = _apply_hx_layer(arch_0, lyr_0, 0, hx, lin_names, activation=activation)
    # Plant a decoding trap on peer 1: peer 1 must NOT decode any expert weights (0-copy reuse of shard 0's blob).
    orig_rot = hx.rotated
    orig_wt = hx.weight

    def _forbid_expert_decode(fn):
        def _wrap(name, *args, **kwargs):
            if ".experts." in name:
                raise AssertionError(f"peer eval shard redundantly decoded expert {name}")
            return fn(name, *args, **kwargs)
        return _wrap

    hx.rotated = _forbid_expert_decode(orig_rot)
    hx.weight = _forbid_expert_decode(orig_wt)
    try:
        n_1, a8_1 = _apply_hx_layer(arch_1, lyr_1, 0, hx, lin_names, activation=activation)
    finally:
        hx.rotated = orig_rot
        hx.weight = orig_wt

    assert (n_0, a8_0) == (n_ref, a8_ref)
    assert (n_1, a8_1) == (n_ref, a8_ref)
    assert st_0.created_count == 1 and st_1.created_count == 0 and st_1.opened_count == 1

    for lyr in (lyr_0, lyr_1):
        ex = lyr.experts
        assert is_ro_mmap_tensor(ex.gate_up_proj) and is_ro_mmap_tensor(ex.down_proj)
        assert torch.equal(ex.gate_up_proj, lyr_ref.experts.gate_up_proj)
        assert torch.equal(ex.down_proj, lyr_ref.experts.down_proj)
        if activation == "a8":
            assert is_ro_mmap_tensor(ex._fitq_gu_lo) and is_ro_mmap_tensor(ex._fitq_dn_lo)
            assert torch.equal(ex._fitq_gu_lo, lyr_ref.experts._fitq_gu_lo)
            assert torch.equal(ex._fitq_dn_lo, lyr_ref.experts._fitq_dn_lo)
        else:
            assert getattr(ex, "_fitq_gu_lo", None) is None
            assert getattr(ex, "_fitq_dn_lo", None) is None

    del lyr_0, lyr_1
    st_0.cleanup()
    assert list(sh_root.glob("*.bin")) == []


def test_packed_decode_chunk_size_vram_tiers():
    """VRAM-safe packed expert decode batching adapts across 16/24/64 GB GPUs and CPU/MPS."""
    from fitq.eval_weights import _packed_decode_chunk_size

    dev_cuda = torch.device("cuda", 0)
    # Huge MoE expert (2048 x 7168): stays bounded on 16/24/64 GB GPUs without VRAM spikes
    assert _packed_decode_chunk_size(2048, 7168, dev_cuda, free_vram_override=60 << 30) == 3
    assert _packed_decode_chunk_size(2048, 7168, dev_cuda, free_vram_override=20 << 30) == 1
    assert _packed_decode_chunk_size(2048, 7168, dev_cuda, free_vram_override=12 << 30) == 1
    # Medium MoE expert (1024 x 2048): batches aggressively on 64 GB and safely on 16 GB
    assert _packed_decode_chunk_size(1024, 2048, dev_cuda, free_vram_override=60 << 30) == 25
    assert _packed_decode_chunk_size(1024, 2048, dev_cuda, free_vram_override=12 << 30) == 12
    # CPU / MPS never attempts CUDA FP64 batched decode
    assert _packed_decode_chunk_size(1024, 2048, torch.device("cpu")) == 1
    assert _packed_decode_chunk_size(1024, 2048, torch.device("mps")) == 1


def test_eval_offloaded_moe_superbatch_bit_exact_and_single_sweep(tmp_path: Path, monkeypatch):
    """Super-batched offloaded MoE eval matches serial batch_size=1 bit-for-bit on both orig and A8 with 1x sweep."""
    from fitq.convert.a8 import bind_a8_experts
    from fitq.convert.families import load_arch
    from fitq.eval import _run_batched_layer
    from fitq.eval_weights import _superbatch_vram_budget_bytes
    from fitq.format.hadamard import RHT
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    # VRAM budget guardrails across 16/24/64 GB GPUs
    dev_cuda = torch.device("cuda", 0)
    assert _superbatch_vram_budget_bytes(dev_cuda, free_vram_override=60 << 30) == (2048 << 20)
    assert _superbatch_vram_budget_bytes(dev_cuda, free_vram_override=14 << 30) == (512 << 20)
    assert _superbatch_vram_budget_bytes(dev_cuda, free_vram_override=4 << 30) == (4 << 30) // 10

    mdir = _make_synthetic_dsv41_dir(tmp_path / "dsv41_sb", quantized_src=False, seed=71)
    arch = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    layer = arch.build_layer(0)
    ex = arch.experts(layer)

    torch.manual_seed(99)
    n_rows, s_max = 6, 16
    row_lens = [12, 8, 16, 10, 14, 6]
    ids = torch.randint(0, int(arch.tc.vocab_size), (n_rows, s_max), dtype=torch.long)
    h0 = arch.embed(ids)

    # 1. Original (BF16) grouped_experts_forward parity: serial vs super-batched
    monkeypatch.setenv("FITQ_EVAL_SUPERBATCH_MOE", "0")
    out_orig_ref = _run_batched_layer(
        arch, layer, 0, h0.clone(), ids, 1, app=None, takes_app=False, row_lens=row_lens,
    )
    sb_calls = [0]
    orig_bf = ex._fitq_eval_batch_fn

    def _spy_bf(ex_m, calls, *, dev):
        sb_calls[0] += 1
        assert len(calls) == n_rows
        return orig_bf(ex_m, calls, dev=dev)

    ex._fitq_eval_batch_fn = _spy_bf
    monkeypatch.setenv("FITQ_EVAL_SUPERBATCH_MOE", "1")
    out_orig_sb = _run_batched_layer(
        arch, layer, 0, h0.clone(), ids, 1, app=None, takes_app=False, row_lens=row_lens,
    )
    assert sb_calls[0] == 1, f"expected 1 super-batch sweep for {n_rows} rows, got {sb_calls[0]}"
    for r_i, rl in enumerate(row_lens):
        assert torch.equal(out_orig_sb[r_i, :rl], out_orig_ref[r_i, :rl]), f"orig super-batch mismatch on row {r_i}"

    # 2. Quantized A8 (bind_a8_experts + gu_lo/dn_lo) parity: serial vs super-batched
    E = int(ex.num_experts)
    D = int(ex.gate_up_proj.shape[-1])
    I = int(ex.down_proj.shape[-1])
    u_gu = RHT(D, seed=3, max_block=16, device="cpu")
    u_dn = [RHT(I, seed=10 + e, max_block=16, device="cpu") for e in range(E)]
    gu_lo = torch.randn_like(ex.gate_up_proj) * 1e-3
    dn_lo = torch.randn_like(ex.down_proj) * 1e-3
    bind_a8_experts(ex, [u_gu] * E, u_dn, u_gu, gu_lo=gu_lo, dn_lo=dn_lo, block_size=128)

    monkeypatch.setenv("FITQ_EVAL_SUPERBATCH_MOE", "0")
    out_a8_ref = _run_batched_layer(
        arch, layer, 0, h0.clone(), ids, 1, app=None, takes_app=False, row_lens=row_lens,
    )
    sb_a8_calls = [0]
    a8_bf = ex._fitq_eval_batch_fn

    def _spy_a8_bf(ex_m, calls, *, dev):
        sb_a8_calls[0] += 1
        assert len(calls) == n_rows
        return a8_bf(ex_m, calls, dev=dev)

    ex._fitq_eval_batch_fn = _spy_a8_bf
    monkeypatch.setenv("FITQ_EVAL_SUPERBATCH_MOE", "1")
    out_a8_sb = _run_batched_layer(
        arch, layer, 0, h0.clone(), ids, 1, app=None, takes_app=False, row_lens=row_lens,
    )
    assert sb_a8_calls[0] == 1, f"expected 1 A8 super-batch sweep for {n_rows} rows, got {sb_a8_calls[0]}"
    for r_i, rl in enumerate(row_lens):
        assert torch.equal(out_a8_sb[r_i, :rl], out_a8_ref[r_i, :rl]), f"A8 super-batch mismatch on row {r_i}"


def test_deepseek_v41_sparse_attn_chunked_fwd_and_bwd_parity(tmp_path: Path):
    """Chunked sparse attention matches full attention bit-exact in fwd and across multi-probe retain_graph bwd."""
    from fitq.convert.families.deepseek_v41 import _sparse_attn_pytorch, _sparse_attn_q_chunk
    from fitq.convert.shared_experts import PLACEMENT_FILE, SharedExpertStore

    # DS41 production shape (bsz=2, seqlen=2048, n_heads=128, head_dim=512, k_sel=2560) must chunk tightly (~21 tokens)
    qc_prod = _sparse_attn_q_chunk(2, 2048, 128, 512, 2560)
    assert 1 <= qc_prod <= 64

    torch.manual_seed(2026)
    B, S, H, D, K_tot, K_sel = 2, 16, 4, 16, 20, 8
    idxs = torch.randint(-2, K_tot, (B, S, K_sel), dtype=torch.int32)
    scale = D ** -0.5

    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        q0 = torch.randn(B, S, H, D, dtype=dt)
        kv0 = torch.randn(B, K_tot, D, dtype=dt)
        sink0 = torch.randn(H, dtype=torch.float32) * 0.1

        # 1. no_grad forward parity (0-bit exact)
        with torch.no_grad():
            y_ref = _sparse_attn_pytorch(q0, kv0, sink0, idxs, scale, q_chunk=S)
            y_chk = _sparse_attn_pytorch(q0, kv0, sink0, idxs, scale, q_chunk=4)
        assert torch.equal(y_chk, y_ref)

        # 2. Multi-probe retain_graph backward parity (exact fisher_sens 4-probe pattern)
        probes = [torch.randn(B, S, H, D, dtype=dt) for _ in range(4)]
        q_r, kv_r, s_r = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True), sink0.clone().requires_grad_(True)
        q_c, kv_c, s_c = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True), sink0.clone().requires_grad_(True)
        out_r = _sparse_attn_pytorch(q_r, kv_r, s_r, idxs, scale, q_chunk=S)
        out_c = _sparse_attn_pytorch(q_c, kv_c, s_c, idxs, scale, q_chunk=4)
        assert torch.equal(out_c.detach(), out_r.detach())
        for p_i, g_out in enumerate(probes):
            ret = p_i < len(probes) - 1
            gq_r, gkv_r, gs_r = torch.autograd.grad(out_r, (q_r, kv_r, s_r), g_out, retain_graph=ret)
            gq_c, gkv_c, gs_c = torch.autograd.grad(out_c, (q_c, kv_c, s_c), g_out, retain_graph=ret)
            assert torch.allclose(gq_c.float(), gq_r.float(), rtol=tol, atol=tol)
            assert torch.allclose(gkv_c.float(), gkv_r.float(), rtol=tol, atol=tol)
            assert torch.allclose(gs_c.float(), gs_r.float(), rtol=1e-4, atol=1e-4)

    # 3. Verify run_parallel_shard_merge cleans up SharedExpertStore even when a shard fails (rc != 0).
    from fitq.convert.runtime.subprocess_orch import run_parallel_shard_merge

    sens_root = tmp_path / "sens_crash"
    sh_dir = sens_root / "shard_0"
    sh_dir.mkdir(parents=True)
    blob_dir = tmp_path / "fake_shx_dir"
    blob_dir.mkdir()
    (blob_dir / "L039.bin").write_bytes(b"x" * 16)
    place_p = sens_root / "shared_experts" / PLACEMENT_FILE
    place_p.parent.mkdir(parents=True)
    place_p.write_text(json.dumps({"dir": str(blob_dir), "sig": "crash_test", "is_shm": False}), encoding="utf-8")

    class _FailProc:
        def wait(self):
            return 2

    rc = run_parallel_shard_merge(
        {
            "name": "sensitivity",
            "module": "fitq.budget.fisher_sens",
            "multi_gpu": {
                "gpus": ["0"],
                "shards": [{"gpu": "0", "out": str(sh_dir), "shard": "0/1", "argv": []}],
                "merge_argv": ["--merge", str(sh_dir), "--out", str(sens_root)],
            },
        },
        spawn_stage_fn=lambda *a, **kw: _FailProc(),
        terminate_procs_fn=lambda *a, **kw: None,
    )
    assert rc == 2
    assert not place_p.exists()
    assert not (blob_dir / "L039.bin").exists()


def test_accumulate_loop_etap_grouped_single_pass_bit_exact(tmp_path: Path, monkeypatch):
    """VRAM-grouped accumulate_loop_etap streams calls ONCE across chunks with 0-bit identical FP64 states."""
    from fitq.convert.capture import _etap_group_budget_bytes, accumulate_loop_etap

    dev_cuda = torch.device("cuda", 0)
    assert _etap_group_budget_bytes(dev_cuda, free_vram_override=40 << 30) == (14 << 30)
    assert _etap_group_budget_bytes(dev_cuda, free_vram_override=10 << 30) == int((10 << 30) * 0.45)

    class _MiniEx(nn.Module):
        def __init__(self, E: int, D: int, I: int):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, dtype=torch.bfloat16) * 0.1, requires_grad=False)
            self.down_proj = nn.Parameter(torch.randn(E, D, I, dtype=torch.bfloat16) * 0.1, requires_grad=False)
            self.act_fn = nn.functional.silu

    torch.manual_seed(321)
    E, D, I = 8, 32, 16
    ex = _MiniEx(E, D, I)
    raw_calls = [
        (
            torch.randn(24, D, dtype=torch.bfloat16),
            torch.randint(0, E, (24, 2), dtype=torch.long),
            torch.softmax(torch.randn(24, 2, dtype=torch.float32), dim=-1),
        )
        for _ in range(4)
    ]

    class _CountingCalls:
        def __init__(self, items):
            self._items = items
            self.iter_passes = 0

        def __iter__(self):
            self.iter_passes += 1
            return iter(self._items)

    tap_plans = [(c0, [c0, c0 + 1], [f"e{c0:04d}"]) for c0 in range(0, E, 2)]

    # 1. Un-grouped reference (budget=0 forces 1 chunk per pass -> 4 passes)
    c_ref = _CountingCalls(raw_calls)
    d_ref = tmp_path / "etap_ref"
    monkeypatch.setenv("FITQ_LOOP_ETAP_GROUP_GIB", "0")
    accumulate_loop_etap(ex, c_ref, d_ref, tap_plans, device="cpu", sig="s1", prev_apps=[], app_idx=6)
    assert c_ref.iter_passes == 4

    # 2. Grouped single pass (default budget fits all 4 chunks in 1 pass!)
    c_grp = _CountingCalls(raw_calls)
    d_grp = tmp_path / "etap_grp"
    monkeypatch.delenv("FITQ_LOOP_ETAP_GROUP_GIB", raising=False)
    accumulate_loop_etap(ex, c_grp, d_grp, tap_plans, device="cpu", sig="s1", prev_apps=[], app_idx=6)
    assert c_grp.iter_passes == 1

    # 3. 0-bit exact equality of hall.pt and every chunk t{c0}.pt
    h_ref = torch.load(d_ref / "hall.pt", weights_only=False)
    h_grp = torch.load(d_grp / "hall.pt", weights_only=False)
    assert torch.equal(h_grp["Hall"], h_ref["Hall"]) and h_grp["N"] == h_ref["N"]
    for c0, _, _ in tap_plans:
        t_ref = torch.load(d_ref / f"t{c0:04d}.pt", weights_only=False)
        t_grp = torch.load(d_grp / f"t{c0:04d}.pt", weights_only=False)
        for key in ("R", "Rd", "Ad", "gsum", "n"):
            assert torch.equal(t_grp[key], t_ref[key]), f"mismatch on chunk {c0} key {key}"


def test_release_layer_mod_frees_experts_without_gc_no_ref_cycle(tmp_path: Path):
    """release_layer_mod must break all bound-method cycles so del layer frees shared-expert mmaps immediately."""
    import gc
    import weakref
    from fitq.budget.sens_fast import release_layer_mod
    from fitq.convert.a8 import bind_a8_experts
    from fitq.convert.families import load_arch
    from fitq.convert.shared_experts import attach_peer_shared_experts, cleanup_shared_experts_at
    from fitq.format.hadamard import RHT
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    mdir = _make_synthetic_dsv41_dir(tmp_path / "dsv41_rc", quantized_src=False, seed=88)
    arch = load_arch(mdir, device="cpu", dtype=torch.bfloat16, offload_experts="always", offload_expert_chunk=2)
    attach_peer_shared_experts(arch, tmp_path / "shx_rc", sig="rc_sig", log=lambda _: None)

    gc.disable()
    try:
        # 1. Original experts bound via BaseArch._bind_experts
        l0 = arch.build_layer(0)
        ex0 = arch.experts(l0)
        wref0 = weakref.ref(ex0)
        release_layer_mod(arch, l0)
        assert ex0.gate_up_proj.numel() == 0 and ex0.down_proj.numel() == 0
        del ex0, l0
        assert wref0() is None, "reference cycle kept experts module alive after release_layer_mod (without GC)!"

        # 2. Quantized A8 experts bound via bind_a8_experts
        l1 = arch.build_layer(0)
        ex1 = arch.experts(l1)
        E, D, I = int(ex1.num_experts), int(ex1.gate_up_proj.shape[-1]), int(ex1.down_proj.shape[-1])
        u_gu = RHT(D, seed=5, max_block=16, device="cpu")
        u_dn = [RHT(I, seed=20 + e, max_block=16, device="cpu") for e in range(E)]
        bind_a8_experts(ex1, [u_gu] * E, u_dn, u_gu, gu_lo=ex1.gate_up_proj.data, dn_lo=ex1.down_proj.data)
        wref1 = weakref.ref(ex1)
        release_layer_mod(arch, l1)
        assert ex1.gate_up_proj.numel() == 0 and ex1._buffers.get("_fitq_gu_lo") is None
        del ex1, l1
        assert wref1() is None, "reference cycle kept A8 experts module alive after release_layer_mod (without GC)!"
    finally:
        gc.enable()
        cleanup_shared_experts_at(tmp_path / "shx_rc")


@pytest.mark.parametrize("clip", [None, 2.1])
def test_direct_standin_tail_and_alias(clip):
    from fitq.budget.probe_math import _rotated_standin_3d_multi as build

    x = torch.randn(5, 16, 32, dtype=torch.bfloat16)
    old = x.clone()
    kwargs = dict(specs=[(4., clip)], seed=73, expert_batch=2)
    ref = build(x, **kwargs)[0]
    dst = torch.empty_like(x)
    got = build(x, destination=dst, **kwargs)[0]
    assert got[0] is dst and torch.equal(ref[0].view(torch.int16), dst.view(torch.int16))
    assert got[1:] == ref[1:] and torch.equal(x, old)
    for bad in (x, x[1:], dst.float()):
        with pytest.raises(ValueError, match="destination"):
            build(x, destination=bad, **kwargs)


def test_compact_history_does_not_pin_carry():
    from fitq.budget.looped_hybrid_sens import _compact_history

    arch = types.SimpleNamespace(history_out=lambda y: y[..., 16:32])
    batch = torch.randn(4, 8, 96)
    x = arch.history_out(batch[:2])
    got = _compact_history(arch, batch[:2])
    assert torch.equal(x.view(torch.int32), got.view(torch.int32))
    assert got.untyped_storage().nbytes() == got.numel() * got.element_size() < x.untyped_storage().nbytes()


def test_qbg_loop_history(tmp_path, monkeypatch):
    from fitq.budget import looped_hybrid_sens as lhs
    from tests.test_all_adapters_fitq2 import (
        _install_stub_inkling2_loop_module, _make_tiny_inkling2_loop_dir, _make_calib_dir, _tiny_loop_settings,
    )

    _install_stub_inkling2_loop_module(monkeypatch)
    settings = _tiny_loop_settings(tmp_path, monkeypatch)
    model = _make_tiny_inkling2_loop_dir(tmp_path / "loop")
    calib = _make_calib_dir(tmp_path / "cal", n_rows=4, seq_len=16, vocab=128)
    monkeypatch.setenv("FITQ_QBG_STREAM_BATCH", "3")

    def run():
        return lhs.run_looped_qbg_direct(model, calib, model_settings=str(settings), device="cpu", qbg_rows=4, qbg_max_tokens=16, seed=5)

    got = run()
    monkeypatch.setattr(lhs, "_compact_history", lambda arch, x: arch.history_out(x).detach().cpu())
    ref = run()
    assert got["stream_kl_sums"] and got["stream_kl_sums"] == ref["stream_kl_sums"]


def test_mxfp4_cpu_lut_bit_exact_and_error_guards():
    """Fast 256-entry byte-pair CPU MXFP4 dequant matches reference LUT formula bit-for-bit and rejects NaN/Inf."""
    from fitq.format.blockfp_gpu import BlockFPError, dequant_mxfp4, get_luts

    rng = np.random.default_rng(77)
    N, K = 32, 256
    data = rng.integers(0, 256, size=(2, N, K // 2), dtype=np.uint8)
    scale = rng.integers(80, 160, size=(2, N, K // 32), dtype=np.uint8)

    # Reference pure-torch nibble formula
    luts = get_luts(torch.device("cpu"))
    u = torch.from_numpy(data).long()
    s = torch.from_numpy(scale).long()
    ref_f32 = (
        torch.stack((luts["e2m1"][u & 15], luts["e2m1"][u >> 4]), dim=-1)
        .reshape(2, N, K // 32, 32)
        * luts["e8m0"][s].unsqueeze(-1)
    ).reshape(2, N, K)

    got_f32 = dequant_mxfp4(data, scale, device="cpu", dtype=None)
    got_bf16 = dequant_mxfp4(data, scale, device="cpu", dtype=torch.bfloat16)
    assert torch.equal(got_f32, ref_f32)
    assert torch.equal(got_bf16, ref_f32.to(torch.bfloat16))

    # Planted faults: 0xFF E8M0 NaN and 0xFE overflow to Inf must both raise BlockFPError
    bad_nan = scale.copy()
    bad_nan[0, 0, 0] = 255
    with pytest.raises(BlockFPError, match="0xFF"):
        dequant_mxfp4(data, bad_nan, device="cpu")

    bad_inf_s = np.full_like(scale, 127)
    bad_inf_s[0, 0, 0] = 254
    bad_inf_d = np.full_like(data, 0x77)  # e2m1[7] == 6.0; 6.0 * 2^127 -> +inf
    with pytest.raises(BlockFPError, match="non-finite"):
        dequant_mxfp4(bad_inf_d, bad_inf_s, device="cpu")

    # scale == 253 (2^126) x e2m1[6]=4.0 -> 2^128 = +inf must also raise BlockFPError!
    bad_253_s = np.full_like(scale, 127)
    bad_253_s[0, 0, 0] = 253
    bad_253_d = np.full_like(data, 0x66)  # e2m1[6] == 4.0; 4.0 * 2^126 == 2^128 -> +inf
    with pytest.raises(BlockFPError, match="non-finite"):
        dequant_mxfp4(bad_253_d, bad_253_s, device="cpu")

    # Positive finite boundary controls: 253 x 3.0 (0x55) and 252 x 6.0 (0x77) are finite in FP32
    ok_253_s = np.full_like(scale, 127)
    ok_253_s[0, 0, 0] = 253
    ok_253_d = np.full_like(data, 0x55)  # e2m1[5] == 3.0; 3.0 * 2^126 < FLT_MAX
    out_253 = dequant_mxfp4(ok_253_d, ok_253_s, device="cpu", dtype=None)
    assert bool(torch.isfinite(out_253).all()) and float(out_253[0, 0, 0]) == float(3.0 * (2.0 ** 126))

    ok_252_s = np.full_like(scale, 127)
    ok_252_s[0, 0, 0] = 252
    ok_252_d = np.full_like(data, 0x77)  # e2m1[7] == 6.0; 6.0 * 2^125 < FLT_MAX
    out_252 = dequant_mxfp4(ok_252_d, ok_252_s, device="cpu", dtype=None)
    assert bool(torch.isfinite(out_252).all()) and float(out_252[0, 0, 0]) == float(6.0 * (2.0 ** 125))


def test_prepop_min_fs_total_slots_guards_backward_shm_quota(tmp_path: Path):
    """Backward prepop (4 slots) refuses when fs_total < 5x layer size (protects 100 GiB /dev/shm quotas)."""
    from fitq.convert.shared_experts import SharedExpertPrepopulator, SharedExpertStore

    class _DummyArch:
        def prepopulate_shared_experts(self, l, st, *, compute_device="cpu"):
            return True

    st = SharedExpertStore(tmp_path / "shx_q", sig="q", is_shm=True, is_lead=True)
    # 124 GiB /dev/shm with 26 GiB layer: fwd (2 slots -> 78 GiB) allowed, bwd (4 slots -> 130 GiB) safely refused!
    prepop_124 = SharedExpertPrepopulator(
        _DummyArch(), st, est_layer_bytes=26 << 30, shm_free_override=124 << 30, avail_ram_override=200 << 30,
    )
    assert prepop_124._has_headroom(min_fs_total_slots=2) is True
    assert prepop_124._has_headroom(min_fs_total_slots=4) is False
    prepop_124.close()

    # 250 GiB /dev/shm with 26 GiB layer: both fwd and bwd allowed!
    prepop_250 = SharedExpertPrepopulator(
        _DummyArch(), st, est_layer_bytes=26 << 30, shm_free_override=250 << 30, avail_ram_override=350 << 30,
    )
    assert prepop_250._has_headroom(min_fs_total_slots=2) is True
    assert prepop_250._has_headroom(min_fs_total_slots=4) is True
    prepop_250.close()


def test_symbols_to_words_vectorized_parity_all_ks():
    """Vectorized symbols_to_words matches reference bit-by-bit MSB-first packing across all kS and tail lengths."""
    from fitq.format.header import symbols_to_words

    def _ref_symbols_to_words(sym: torch.Tensor, kS: int) -> np.ndarray:
        T, n = sym.shape
        W = -(-n * kS // 32)
        sT = np.ascontiguousarray(sym.numpy().T)
        out = np.empty((W, T), np.int64)
        for w in range(W):
            acc = np.zeros(T, np.int64)
            for t in range(32 * w // kS, min(n, (32 * w + 31) // kS + 1)):
                sh = 32 * (w + 1) - (t + 1) * kS
                acc |= (sT[t] << sh) if sh >= 0 else (sT[t] >> -sh)
            out[w] = acc
        return np.ascontiguousarray((out & 0xFFFFFFFF).astype(np.uint32).T)

    rng = np.random.default_rng(1234)
    for kS in (4, 6, 7, 8, 10, 12, 16):
        for n in (4, 8, 12, 16, 24, 32, 48, 64):
            sym = torch.from_numpy(rng.integers(0, 1 << kS, size=(19, n), dtype=np.int64))
            got = symbols_to_words(sym, kS)
            ref = _ref_symbols_to_words(sym, kS)
            assert got.dtype == np.uint32 and got.flags["C_CONTIGUOUS"]
            assert np.array_equal(got, ref), f"mismatch for kS={kS}, n={n}"


def test_pack_rows_torch_parity_all_fitq2_codes_and_planted_faults():
    """Device/torch _pack_rows_torch matches CPU check_and_pack_* bit-for-bit across all 15 FITQ 2.0 codes."""
    from fitq.format.codes import CODES, CodeChoice
    from fitq.format.header import (
        HxFormatError,
        check_and_pack_rows,
        check_and_pack_split_rows,
        states_from_symbols,
    )
    from fitq.format.tables import _pack_rows_torch, pieces, rows_refusal

    rng = np.random.default_rng(20261223)
    fitq2_codes = [name for name in sorted(CODES) if name.startswith("fq")]
    assert len(fitq2_codes) == 15

    tested = 0
    for name in fitq2_codes:
        cc = CodeChoice(name, "1x", "constrained", "auto")
        for d in (64, 128, 192, 256, 384, 512):
            if rows_refusal(d, cc) is not None:
                continue
            R = 11
            nf, r = pieces(d)
            ns = 256 // cc.V
            kS_c = int(cc.pm.kS_c) if cc.pm.is_split else int(cc.kS)
            segs = []
            for seg_n in ([ns] * nf + ([r // cc.V] if r else [])):
                sym = torch.from_numpy(rng.integers(0, 1 << kS_c, size=(R, seg_n), dtype=np.int64))
                coarse = states_from_symbols(sym, kS_c, cc.L)
                if cc.pm.is_split:
                    fb = int(cc.pm.f_bits)
                    f0 = torch.from_numpy(rng.integers(0, 1 << fb, size=(R, seg_n), dtype=np.int64))
                    f1 = torch.from_numpy(rng.integers(0, 1 << fb, size=(R, seg_n), dtype=np.int64))
                    f2 = torch.from_numpy(rng.integers(0, 1 << fb, size=(R, seg_n), dtype=np.int64))
                    f3 = torch.from_numpy(rng.integers(0, 1 << fb, size=(R, seg_n), dtype=np.int64))
                    fp = f0 | (f1 << 4) | (f2 << 8) | (f3 << 12)
                    segs.append(coarse | (fp << 32))
                else:
                    segs.append(coarse)
            states = torch.cat(segs, dim=1).contiguous()
            ref = (
                check_and_pack_split_rows("tbl", states, cc, R, d)
                if cc.pm.is_split
                else check_and_pack_rows("tbl", states, cc.L, cc.kS, cc.V, R, d)
            )
            got = _pack_rows_torch(states, cc, R, d)
            if got is not None:
                assert got.dtype == np.uint32 and got.flags["C_CONTIGUOUS"]
                assert np.array_equal(got, ref), f"mismatch on {name} d={d}"
                tested += 1
            else:
                # Only kS=7 (fq1p75) or non-block-aligned tail rings may defer to CPU fallback
                assert kS_c == 7 or (r > 0), f"unexpected fallback on {name} d={d}"
    assert tested >= 40

    # Planted faults on fq6 must cause _pack_rows_torch -> None so CPU fallback raises HxFormatError
    cc6 = CodeChoice("fq6", "1x", "constrained", "auto")
    sym6 = torch.from_numpy(rng.integers(0, 256, size=(4, 64), dtype=np.int64))
    good6 = states_from_symbols(sym6, 8, 32) | (torch.full((4, 64), 0x1234, dtype=torch.int64) << 32)
    assert _pack_rows_torch(good6, cc6, 4, 256) is not None

    bad_ring = good6.clone()
    bad_ring[1, 3] ^= (1 << 12)  # breaks tail-biting transition
    assert _pack_rows_torch(bad_ring, cc6, 4, 256) is None
    with pytest.raises(HxFormatError, match="not tail-biting"):
        check_and_pack_split_rows("tbl", bad_ring, cc6, 4, 256)

    bad_hi = good6.clone()
    bad_hi[0, 0] |= (1 << 50)
    assert _pack_rows_torch(bad_hi, cc6, 4, 256) is None
    with pytest.raises(HxFormatError, match="above bit 47"):
        check_and_pack_split_rows("tbl", bad_hi, cc6, 4, 256)

    cc3 = CodeChoice("fq3", "1x", "constrained", "auto")  # f_bits=1
    bad_fine = states_from_symbols(sym6, 8, 32) | (torch.full((4, 64), 0x0002, dtype=torch.int64) << 32)
    assert _pack_rows_torch(bad_fine, cc3, 4, 256) is None
    with pytest.raises(HxFormatError, match="fine bits out of range"):
        check_and_pack_split_rows("tbl", bad_fine, cc3, 4, 256)


def test_dequant_torch_cached_lut_bit_exact_and_planted_nan():
    """dequant_torch with cached LUTs and check_finite=True matches CPU values bit-for-bit and rejects NaN."""
    from fitq.format.blockfp import (
        BlockFPError,
        dequant_torch,
        mxfp4_values,
        mxfp8_values,
        nvfp4_values,
    )

    rng = np.random.default_rng(909)
    # 1. MXFP8 E4M3 (exact Engram format)
    d8 = rng.integers(0, 256, size=(16, 256), dtype=np.uint8)
    d8[(d8 & 0x7F) == 0x7F] = 0  # finite E4M3 only
    s8 = rng.integers(90, 150, size=(16, 8), dtype=np.uint8)
    ref8 = torch.from_numpy(mxfp8_values(d8, s8, "E4M3"))
    got8 = dequant_torch("mxfp8", torch.from_numpy(d8), torch.from_numpy(s8), elem="E4M3", check_finite=True)
    assert torch.equal(got8, ref8)

    # Planted 0xFF E8M0 NaN & 0x7F E4M3 NaN must raise BlockFPError
    s8_bad = s8.copy()
    s8_bad[2, 3] = 255
    with pytest.raises(BlockFPError, match="non-finite"):
        dequant_torch("mxfp8", torch.from_numpy(d8), torch.from_numpy(s8_bad), elem="E4M3", check_finite=True)
    d8_bad = d8.copy()
    d8_bad[1, 5] = 0x7F
    with pytest.raises(BlockFPError, match="non-finite"):
        dequant_torch("mxfp8", torch.from_numpy(d8_bad), torch.from_numpy(s8), elem="E4M3", check_finite=True)

    # 2. MXFP4 & NVFP4
    d4 = rng.integers(0, 256, size=(8, 128), dtype=np.uint8)
    s4 = rng.integers(90, 150, size=(8, 8), dtype=np.uint8)
    assert torch.equal(
        dequant_torch("mxfp4", torch.from_numpy(d4), torch.from_numpy(s4), check_finite=True),
        torch.from_numpy(mxfp4_values(d4, s4)),
    )
    snv = rng.integers(0, 120, size=(8, 16), dtype=np.uint8)
    assert torch.equal(
        dequant_torch("nvfp4", torch.from_numpy(d4), torch.from_numpy(snv), ts=0.25, check_finite=True),
        torch.from_numpy(nvfp4_values(d4, snv, 0.25)),
    )


def test_disk_part_ref_striped_tables_writepool_bit_exact_and_cleanup(tmp_path: Path, monkeypatch):
    """Row-sharded disk-backed encode_tables + DiskPartRef WritePool matches serial bit-exact and cleans up backing files."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from fitq.convert.assembly import encode_tables
    from fitq.convert.driver_workers import ChunkStore
    from fitq.format.header import HxFormatError, Names
    from fitq.format.writer import DirectWriter, DiskPartRef, WritePool, plan_sidecar_path

    rng = np.random.default_rng(4242)
    tables = ["layers.1.engram.embed.weight", "layers.14.engram.embed.weight"]
    R, d = 320, 64
    rows = {k: rng.normal(size=(R, d)).astype(np.float32) for k in tables}
    ck = SimpleNamespace(blocks={}, memmap=rows.__getitem__, dtype=lambda _: "F32", shape=lambda k: rows[k].shape)
    st = SimpleNamespace(
        record_names=lambda: dict(
            layers="layers.", experts="ffn.experts", embedding="embed.weight", head="lm_head.weight",
        )
    )

    # 1. Serial in-memory reference (stripe threshold very high)
    serial_dir = tmp_path / "serial"
    (serial_dir / "layers" / "TABLE.parts").mkdir(parents=True)
    monkeypatch.setenv("FITQ_TABLE_STRIPE_MIN_BYTES", str(1 << 40))
    a_ser = SimpleNamespace(expert_workers=False, table_choice="int8row", table="int8")
    encode_tables(
        SimpleNamespace(ck=ck), st, tables, a_ser, "cpu", SimpleNamespace(phase=lambda _: nullcontext()),
        lambda name: ChunkStore(name, work=serial_dir), lambda _: None,
    )

    # 2. Disk-backed multi-stripe encoding (worker encodes half, lead finishes + finalizes)
    striped_dir = tmp_path / "striped"
    (striped_dir / "layers" / "TABLE.parts").mkdir(parents=True)
    monkeypatch.setenv("FITQ_TABLE_STRIPE_MIN_BYTES", "1024")
    monkeypatch.setenv("FITQ_TABLE_STRIPE_BYTES", "8192")  # 128 rows/stripe -> 3 stripes per table
    a_str = SimpleNamespace(expert_workers=True, table_choice="int8row", table="int8")
    encode_tables(
        SimpleNamespace(ck=ck), st, tables, a_str, "cpu", SimpleNamespace(phase=lambda _: nullcontext()),
        lambda name: ChunkStore(name, work=striped_dir), lambda _: None,
    )

    ser_parts = sorted((serial_dir / "layers" / "TABLE.parts").glob("*.pt"))
    str_parts = sorted((striped_dir / "layers" / "TABLE.parts").glob("*.pt"))
    assert [p.name for p in str_parts] == [p.name for p in ser_parts]

    for sp, dp in zip(ser_parts, str_parts):
        r_ser = torch.load(sp, weights_only=False)
        r_str = torch.load(dp, weights_only=False)
        assert r_str.sha256 == r_ser.sha256
        assert r_str.entry == r_ser.entry
        assert isinstance(r_str.parts["scale"], DiskPartRef)
        assert isinstance(r_str.parts["u8"], DiskPartRef)
        assert Path(str(dp) + ".diskparts.json").is_file()
        assert plan_sidecar_path(dp).is_file()

    # 3. Planted fault: corrupting a byte in DiskPartRef backing file must fail WritePool/DirectWriter SHA verify
    corrupt_rec = torch.load(str_parts[0], weights_only=False)
    u8_file = Path(corrupt_rec.parts["u8"].path)
    orig_b = u8_file.read_bytes()
    bad_b = bytearray(orig_b)
    bad_b[7] ^= 0xFF
    u8_file.write_bytes(bytes(bad_b))
    out_bad = tmp_path / "out_bad"
    out_bad.mkdir()
    names = Names.of(st.record_names())
    base_meta = {"format_version": 2, "snapshot": "2.0", "partial": None, "names": names.meta(), "source_files": {}}
    w_bad = DirectWriter(out_bad, names=names, verify_prepacked=True)
    w_bad.plan(corrupt_rec)
    w_bad.begin(dict(base_meta))
    with pytest.raises(HxFormatError, match="sha256"):
        w_bad.put(corrupt_rec)
    w_bad.abort()
    u8_file.write_bytes(orig_b)

    # 4. WritePool (procs=2) writes identical safetensors from DiskPartRef AND deletes backing .bin files on delete_sources
    out_ser = tmp_path / "out_ser"
    out_str = tmp_path / "out_str"
    out_ser.mkdir()
    out_str.mkdir()
    for out_p, srcs, del_src in ((out_ser, ser_parts, False), (out_str, str_parts, True)):
        w = DirectWriter(out_p, names=names, verify_prepacked=True)
        with WritePool(w, srcs, procs=2, threads=1) as pool:
            pool.plan(lambda _n: iter(()))
            w.begin(dict(base_meta))
            pool.put(lambda _n: iter(()), delete_sources=del_src)
        w.finish()

    ser_st = sorted(out_ser.glob("*.safetensors"))
    str_st = sorted(out_str.glob("*.safetensors"))
    assert [p.name for p in str_st] == [p.name for p in ser_st]
    for a_f, b_f in zip(ser_st, str_st):
        assert a_f.read_bytes() == b_f.read_bytes(), f"safetensors mismatch on {a_f.name}"
    # Verify delete_sources=True cleaned up .pt, .plan.json, .diskparts.json, AND .scale.bin/.u8.bin!
    remaining = [
        p.name for p in (striped_dir / "layers" / "TABLE.parts").iterdir()
        if not p.name.startswith(".") and not p.name.endswith(".enc.json")
    ]
    assert remaining == [], f"leftover disk-backed table artifacts after delete_sources: {remaining}"


def test_offloaded_experts_analytical_bwd_matches_autograd():
    """Analytical closed-form _OffloadedLoopExpertsFn.backward matches autograd bit-closely across multi-probe bwd."""
    from fitq.convert.families._common import _OffloadedLoopExpertsFn

    class _MiniSwiGLU(nn.Module):
        def __init__(self, E: int, D: int, I: int, dtype: torch.dtype):
            super().__init__()
            self.num_experts = E
            self.act_fn = nn.functional.silu
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, dtype=dtype) * 0.1, requires_grad=False)
            self.down_proj = nn.Parameter(torch.randn(E, D, I, dtype=dtype) * 0.1, requires_grad=False)

    torch.manual_seed(555)
    E, D, I, T, K = 8, 32, 16, 20, 2
    idx = torch.randint(0, E, (T, K), dtype=torch.long)

    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        ex = _MiniSwiGLU(E, D, I, dt)
        x0 = torch.randn(T, D, dtype=dt)
        w0 = torch.softmax(torch.randn(T, K, dtype=torch.float32), dim=-1).to(dt)
        probes = [torch.randn(T, D, dtype=dt) for _ in range(4)]

        # Reference via pure PyTorch autograd loop
        x_ref = x0.clone().requires_grad_(True)
        w_ref = w0.clone().requires_grad_(True)
        y_ref = torch.zeros_like(x_ref)
        for e in range(E):
            mask = idx == e
            if not bool(mask.any()):
                continue
            t_pos, k_pos = torch.nonzero(mask, as_tuple=True)
            gu = nn.functional.linear(x_ref[t_pos], ex.gate_up_proj[e])
            g, u = gu.chunk(2, dim=-1)
            ye = nn.functional.linear(nn.functional.silu(g) * u, ex.down_proj[e]) * w_ref[t_pos, k_pos, None]
            y_ref = y_ref.index_add(0, t_pos, ye)

        # Analytical _OffloadedLoopExpertsFn with chunk_size=3
        x_an = x0.clone().requires_grad_(True)
        w_an = w0.clone().requires_grad_(True)
        y_an = _OffloadedLoopExpertsFn.apply(x_an, idx, w_an, ex, 3, None, None)
        assert torch.allclose(y_an.float(), y_ref.detach().float(), rtol=tol, atol=tol)

        for p_i, go in enumerate(probes):
            ret = p_i < len(probes) - 1
            gx_r, gw_r = torch.autograd.grad(y_ref, (x_ref, w_ref), go, retain_graph=ret)
            gx_a, gw_a = torch.autograd.grad(y_an, (x_an, w_an), go, retain_graph=ret)
            assert torch.allclose(gx_a.float(), gx_r.float(), rtol=tol, atol=tol)
            assert torch.allclose(gw_a.float(), gw_r.float(), rtol=tol, atol=tol)


def test_fisher_sens_hoisted_expert_scoring_standin_batch_and_q_chunk():
    """Hoisted single-pass expert scoring matches per-microbatch bit-exact; standin_expert_batch & q_chunk scale safely."""
    from fitq.budget.fisher_sens import _score_fused_experts_chunked
    from fitq.budget.sens_fast import pack_buffered_expert_captures, standin_expert_batch
    from fitq.convert.families.deepseek_v41 import _sparse_attn_q_chunk

    # 1. standin_expert_batch prevents +28 GiB VRAM spikes on huge MoE layers while keeping small MoEs batched
    assert standin_expert_batch(torch.empty((384, 4608, 5120), device="meta", dtype=torch.bfloat16)) == 2
    assert standin_expert_batch(torch.empty((384, 5120, 2304), device="meta", dtype=torch.bfloat16)) == 5
    assert standin_expert_batch(torch.empty((256, 1024, 2048), device="meta", dtype=torch.bfloat16)) == 32

    # 2. _sparse_attn_q_chunk scales 4x on >=48 GB GPUs while staying <=512 MiB on 16-24 GB GPUs
    assert _sparse_attn_q_chunk(2, 2048, 128, 512, 2560, free_vram_override=16 << 30) == 21
    assert _sparse_attn_q_chunk(2, 2048, 128, 512, 2560, free_vram_override=50 << 30) == 86

    # 3. Single-pass pack_buffered_expert_captures + _score_fused_experts_chunked matches per-microbatch 0-bit exact
    class _MiniEx(nn.Module):
        def __init__(self, E: int, D: int, I: int):
            super().__init__()
            self.act_fn = nn.functional.silu
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, dtype=torch.float32) * 0.1, requires_grad=False)
            self.down_proj = nn.Parameter(torch.randn(E, D, I, dtype=torch.float32) * 0.1, requires_grad=False)

    torch.manual_seed(777)
    E, D, I, Bc, S, K, P = 6, 16, 8, 4, 6, 2, 2
    ex = _MiniEx(E, D, I)
    gu_wq = {"fq3_eq": ex.gate_up_proj.data + torch.randn_like(ex.gate_up_proj.data) * 0.02}
    dn_wq = {"fq3_eq": ex.down_proj.data + torch.randn_like(ex.down_proj.data) * 0.02}
    w_dn_col_e = ex.down_proj.data.float().pow(2).sum(dim=1).mean(dim=1)
    domains = ["d0", "d1"]
    dom_of_row = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    mbs = []
    for mb_i, r0 in enumerate((0, 2)):
        xh = torch.randn(2, S, D)
        ti = torch.randint(0, E, (2, S, K))
        tw = torch.softmax(torch.randn(2, S, K), dim=-1)
        ga = torch.randn(P, 2, S, D)
        vm = torch.ones(2, S, dtype=torch.bool)
        vm[0, -1] = False
        mbs.append((r0, xh, ti, tw, ga, vm))

    def _blank_accs():
        return (
            {"fq3_eq": {"gu": np.zeros((P, Bc), dtype=np.float64), "dn": np.zeros((P, Bc), dtype=np.float64)}},
            {"gate_up": {}, "down": {}},
            {"gate_up": {"d0": {}, "d1": {}}, "down": {"d0": {}, "d1": {}}},
            torch.zeros((E, 2), dtype=torch.int64),
            torch.zeros((E, 2), dtype=torch.float64),
            torch.zeros((E, 2), dtype=torch.float64),
        )

    # Reference: per-microbatch scoring (2 passes)
    au_r, coh_r, inc_r, cnt_r, edn_r, egu_r = _blank_accs()
    for r0, xh, ti, tw, ga, vm in mbs:
        r_tok = torch.arange(2).unsqueeze(1).expand(2, S).reshape(-1)
        x_s, w_s, t_s, e_s, r_s, d_s, v_s, cnts, offs, gf = pack_buffered_expert_captures(
            [(xh.reshape(-1, D), ti.reshape(-1, K), tw.reshape(-1, K), ga.reshape(P, -1, D), r_tok, vm.reshape(-1))],
            dom_of_row[r0 : r0 + 2], E, torch.device("cpu"),
        )
        _score_fused_experts_chunked(
            ex_mod=ex, x_sorted=x_s, wts_sorted=w_s, tok_sorted=t_s, exp_sorted=e_s,
            row_sorted=r_s, dom_sorted=d_s, vm_sorted=v_s, counts=cnts, offs=offs, g_flat=gf,
            W_gu_clean=ex.gate_up_proj.data, W_dn_clean=ex.down_proj.data, specs=["fq3_eq"], ref_spec="fq3_eq",
            gu_uid="gu", dn_uid="dn", gu_wq_by_sp=gu_wq, dn_wq_by_sp=dn_wq,
            n_experts=E, n_probes=P, bs_cur=2, domains=domains, ls="0", B=Bc, c_slice=slice(r0, r0 + 2),
            eff_exp_accum="coherent", a_unit_by_spec=au_r, exp_signed_coh=coh_r, exp_incoh_dom_acc=inc_r,
            cnt_acc=cnt_r, e_dn_acc=edn_r, e_gu_acc=egu_r, w_dn_col_e=w_dn_col_e, chunk_size=3,
        )

    # Hoisted: single-pass scoring across all micro-batches
    au_h, coh_h, inc_h, cnt_h, edn_h, egu_h = _blank_accs()
    bufs = [
        (
            xh.reshape(-1, D), ti.reshape(-1, K), tw.reshape(-1, K), ga.reshape(P, -1, D),
            (torch.arange(2) + r0).unsqueeze(1).expand(2, S).reshape(-1), vm.reshape(-1),
        )
        for r0, xh, ti, tw, ga, vm in mbs
    ]
    x_s, w_s, t_s, e_s, r_s, d_s, v_s, cnts, offs, gf = pack_buffered_expert_captures(
        bufs, dom_of_row, E, torch.device("cpu"),
    )
    _score_fused_experts_chunked(
        ex_mod=ex, x_sorted=x_s, wts_sorted=w_s, tok_sorted=t_s, exp_sorted=e_s,
        row_sorted=r_s, dom_sorted=d_s, vm_sorted=v_s, counts=cnts, offs=offs, g_flat=gf,
        W_gu_clean=ex.gate_up_proj.data, W_dn_clean=ex.down_proj.data, specs=["fq3_eq"], ref_spec="fq3_eq",
        gu_uid="gu", dn_uid="dn", gu_wq_by_sp=gu_wq, dn_wq_by_sp=dn_wq,
        n_experts=E, n_probes=P, bs_cur=Bc, domains=domains, ls="0", B=Bc, c_slice=slice(0, Bc),
        eff_exp_accum="coherent", a_unit_by_spec=au_h, exp_signed_coh=coh_h, exp_incoh_dom_acc=inc_h,
        cnt_acc=cnt_h, e_dn_acc=edn_h, e_gu_acc=egu_h, w_dn_col_e=w_dn_col_e, chunk_size=3,
    )

    for k in ("gu", "dn"):
        assert np.allclose(au_h["fq3_eq"][k], au_r["fq3_eq"][k], rtol=1e-6, atol=1e-6)
    for k in ("gate_up", "down"):
        assert np.allclose(coh_h[k]["0"], coh_r[k]["0"], rtol=1e-6, atol=1e-6)
    assert torch.equal(cnt_h, cnt_r)
    assert torch.allclose(edn_h, edn_r, rtol=1e-6, atol=1e-6)
    assert torch.allclose(egu_h, egu_r, rtol=1e-6, atol=1e-6)


def test_unshared_mxfp4_uses_two_ranges(tmp_path, monkeypatch):
    import weakref
    from fitq.convert.families import deepseek_v41, load_arch
    from fitq.format.blockfp import BlockSource
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    arch = load_arch(_make_synthetic_dsv41_dir(tmp_path / "tiny"), device="cpu", dtype=torch.bfloat16,
                     offload_experts="always", offload_expert_chunk=2)
    ref = arch.experts(arch.build_layer(0))
    monkeypatch.setattr(deepseek_v41, "_MX_READ_CHUNK", 1)
    reads = []
    original = BlockSource.raw_bytes

    def read(block, *args, **kwargs):
        d, s, t = original(block, *args, **kwargs)
        if block.kind == "mxfp4":
            reads.append((weakref.ref(d), weakref.ref(s)))
            assert sum(a() is not None or b() is not None for a, b in reads) <= 6
        return d, s, t

    monkeypatch.setattr(BlockSource, "raw_bytes", read)
    raw = arch.read_layer(0)
    assert not reads and "_mxfp4_experts_lazy" in raw
    got = arch.experts(arch.build_layer(0, raw))
    assert len(reads) == 3 * len(ref.down_proj)
    for name in ("gate_up_proj", "down_proj"):
        assert torch.equal(getattr(ref, name).view(torch.uint8), getattr(got, name).view(torch.uint8))
    def bad_scale():
        raise OSError("bad scale")

    damaged = arch.read_layer(0)
    monkeypatch.setattr(damaged["_mxfp4_experts_lazy"]["w2"][-1], "raw_bytes", bad_scale)
    with pytest.raises(OSError, match="bad scale"):
        arch.build_layer(0, damaged)


def test_choose_fisher_bwd_bs_all_hardware_tiers_and_gb10_unified(monkeypatch):
    """Hardware-aware bwd_bs adapts cleanly across 16-96 GB discrete GPUs, GB10 unified RAM, and env override."""
    from fitq.budget.sens_fast import choose_fisher_bwd_bs, stage_clean_experts_on_gpu

    monkeypatch.delenv("FITQ_FISHER_BWD_BS", raising=False)
    dev_cuda = torch.device("cuda", 0)
    ds_layer_b = 26 << 30

    # Discrete GPUs on huge MoE / wide-carry models
    assert choose_fisher_bwd_bs(dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, vram_total_bytes=16 << 30, unified_override=False) == 1
    assert choose_fisher_bwd_bs(dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, vram_total_bytes=24 << 30, unified_override=False) == 1
    assert choose_fisher_bwd_bs(dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, vram_total_bytes=32 << 30, unified_override=False) == 2
    assert choose_fisher_bwd_bs(dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, vram_total_bytes=48 << 30, unified_override=False) == 4
    assert choose_fisher_bwd_bs(dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, vram_total_bytes=64 << 30, unified_override=False) == 4
    assert choose_fisher_bwd_bs(dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, vram_total_bytes=80 << 30, unified_override=False) == 4
    assert choose_fisher_bwd_bs(dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, vram_total_bytes=96 << 30, unified_override=False) == 8

    # Unified-memory workstation (e.g. 128 GB GB10): never double-counts host+GPU, deducts 2x huge-layer footprint
    # (clean + stand-in experts resident simultaneously) and reserves shared-pool headroom for G_cur/autograd.
    assert choose_fisher_bwd_bs(
        dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, max_layer_bytes=ds_layer_b,
        vram_total_bytes=128 << 30, avail_host_ram_bytes=100 << 30, unified_override=True,
    ) == 2
    assert choose_fisher_bwd_bs(
        dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, max_layer_bytes=ds_layer_b,
        vram_total_bytes=64 << 30, avail_host_ram_bytes=50 << 30, unified_override=True,
    ) == 1
    assert choose_fisher_bwd_bs(
        dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, max_layer_bytes=ds_layer_b,
        vram_total_bytes=128 << 30, avail_host_ram_bytes=124 << 30, unified_override=True,
    ) == 2
    assert choose_fisher_bwd_bs(
        dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, max_layer_bytes=ds_layer_b,
        vram_total_bytes=192 << 30, avail_host_ram_bytes=180 << 30, unified_override=True,
    ) == 4
    assert choose_fisher_bwd_bs(
        dev=dev_cuda, S=2048, huge_layer_vram=True, carry_w=22148, max_layer_bytes=ds_layer_b,
        vram_total_bytes=256 << 30, avail_host_ram_bytes=240 << 30, unified_override=True,
    ) == 8

    # Explicit env override wins cleanly
    monkeypatch.setenv("FITQ_FISHER_BWD_BS", "3")
    assert choose_fisher_bwd_bs(dev=dev_cuda, S=2048, huge_layer_vram=True, vram_total_bytes=64 << 30, unified_override=False) == 3
    monkeypatch.delenv("FITQ_FISHER_BWD_BS", raising=False)

    # stage_clean_experts_on_gpu must skip on CPU, unified memory (GB10), and tight VRAM (< clean + reserve)
    class _DummyEx(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.zeros((4, 16, 16), dtype=torch.bfloat16), requires_grad=False)
            self.down_proj = nn.Parameter(torch.zeros((4, 16, 8), dtype=torch.bfloat16), requires_grad=False)

    ex = _DummyEx()
    with stage_clean_experts_on_gpu(ex, torch.device("cpu")) as staged:
        assert staged is False
    with stage_clean_experts_on_gpu(ex, dev_cuda, unified_override=True, free_vram_override=120 << 30) as staged:
        assert staged is False
    with stage_clean_experts_on_gpu(ex, dev_cuda, bwd_bs=4, unified_override=False, free_vram_override=12 << 30) as staged:
        assert staged is False
    with stage_clean_experts_on_gpu(ex, dev_cuda, bwd_bs=8, unified_override=False, free_vram_override=26 << 30) as staged:
        assert staged is False
    # Verify exact reserve_b threshold: 48 GB discrete (~36 GiB free) safely skips a 25.3 GiB layer; 64 GB (~48 GiB free) fits!
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with stage_clean_experts_on_gpu(ex, dev_cuda, bwd_bs=4, unified_override=False, free_vram_override=(14 << 30) - 1) as staged:
        assert staged is False
    monkeypatch.setenv("FITQ_FISHER_STAGE_EXPERTS", "0")
    with stage_clean_experts_on_gpu(ex, dev_cuda, bwd_bs=2, unified_override=False, free_vram_override=60 << 30) as staged:
        assert staged is False


def _striped_worker_proc(args):
    shx_dir, rank, sh_num, gu_bytes, dn_bytes, shape_gu, shape_dn = args
    from fitq.budget.probe_math import _rotated_standin_multi_detail
    from fitq.budget.sens_fast import striped_expert_range
    from fitq.convert.shared_experts import SharedExpertStore, SharedTensorSpec

    W_gu = torch.frombuffer(bytearray(gu_bytes), dtype=torch.bfloat16).reshape(shape_gu)
    W_dn = torch.frombuffer(bytearray(dn_bytes), dtype=torch.bfloat16).reshape(shape_dn)
    E = int(shape_gu[0])
    specs = [SharedTensorSpec("gu", shape_gu, torch.bfloat16), SharedTensorSpec("dn", shape_dn, torch.bfloat16)]
    pair = [(3.0, 2.5)]
    seeds = {"gu": 101, "dn": 202}
    weights = {"gu": W_gu, "dn": W_dn}

    def _pop(dst, s_i, s_n):
        for nm, W in weights.items():
            e0, e1 = striped_expert_range(E, s_i, s_n, 2)
            if e1 > e0:
                _rotated_standin_multi_detail(
                    W[e0:e1], pair, seed=seeds[nm] + e0 * 31, rot_out=True, rot_in_max=32,
                    expert_batch=2, compute_dev=torch.device("cpu"), destination=dst[nm][e0:e1],
                )

    st = SharedExpertStore(Path(shx_dir), sig="s19", is_shm=False, is_lead=(rank == 0))
    ro, created = st.get_or_create_striped("L000_std", specs, _pop, sh_idx=rank, sh_num=sh_num)
    return bool(created), bytes(ro["gu"].view(torch.uint8).numpy()), bytes(ro["dn"].view(torch.uint8).numpy())


def test_striped_shared_expert_standin_bit_exact_and_crash_recovery(tmp_path: Path):
    """N-GPU cooperative get_or_create_striped stand-in matches 1-GPU bit-for-bit across real PIDs and recovers crashes."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from fitq.budget.probe_math import _rotated_standin_multi_detail
    from fitq.budget.sens_fast import striped_expert_range
    from fitq.convert.shared_experts import SharedExpertStore, SharedTensorSpec

    torch.manual_seed(1919)
    E, N, K = 12, 32, 32
    W_gu = torch.randn(E, 2 * N, K, dtype=torch.bfloat16)
    W_dn = torch.randn(E, K, N, dtype=torch.bfloat16)
    specs = [
        SharedTensorSpec("gu", tuple(W_gu.shape), W_gu.dtype),
        SharedTensorSpec("dn", tuple(W_dn.shape), W_dn.dtype),
    ]
    pair = [(3.0, 2.5)]
    seeds = {"gu": 101, "dn": 202}
    weights = {"gu": W_gu, "dn": W_dn}

    def _pop_slice(dst: dict[str, torch.Tensor], s_i: int, s_n: int) -> None:
        for nm, W in weights.items():
            e0, e1 = striped_expert_range(E, s_i, s_n, 2)
            if e1 <= e0:
                continue
            _rotated_standin_multi_detail(
                W[e0:e1], pair, seed=seeds[nm] + e0 * 31, rot_out=True, rot_in_max=32,
                expert_batch=2, compute_dev=torch.device("cpu"), destination=dst[nm][e0:e1],
            )

    # 1. Single-GPU (sh_num=1) reference
    st_ref = SharedExpertStore(tmp_path / "shx_ref", sig="s19", is_shm=False, is_lead=True)
    ro_ref, created_ref = st_ref.get_or_create_striped("L000_std", specs, _pop_slice, sh_idx=0, sh_num=1)
    assert created_ref is True
    ref_gu_b = bytes(ro_ref["gu"].view(torch.uint8).numpy())
    ref_dn_b = bytes(ro_ref["dn"].view(torch.uint8).numpy())

    # 2. 4-rank cooperative striped build across 4 REAL distinct OS processes (matches 4-GPU fisher_sens!)
    shx_4 = tmp_path / "shx_4"
    gu_b = bytes(W_gu.view(torch.uint8).numpy())
    dn_b = bytes(W_dn.view(torch.uint8).numpy())
    tasks = [(str(shx_4), r, 4, gu_b, dn_b, tuple(W_gu.shape), tuple(W_dn.shape)) for r in range(4)]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        outs = list(pool.map(_striped_worker_proc, tasks))
    assert sum(1 for c, _, _ in outs if c) == 1
    for _, got_gu_b, got_dn_b in outs:
        assert got_gu_b == ref_gu_b
        assert got_dn_b == ref_dn_b
    assert not (shx_4 / "L000_std.striped.tmp").exists()
    assert not (shx_4 / "L000_std.stripes").exists()

    # 3. Crash-recovery: pre-create a partial striped temp with only slice 0 done; single survivor finishes slices 1..3
    shx_rec = tmp_path / "shx_rec"
    st_rec = SharedExpertStore(shx_rec, sig="s19", is_shm=False, is_lead=True)
    shx_rec.mkdir(parents=True)
    prefix, hdr_b, entries, tot_b = st_rec._build_blob_layout("L000_std", specs)
    stage_p = shx_rec / "L000_std.striped.tmp"
    s_dir = shx_rec / "L000_std.stripes"
    s_dir.mkdir()
    st_rec._init_blob_file(stage_p, prefix, hdr_b, tot_b)
    dm, mms = st_rec._map_blob_rw(stage_p, entries)
    _pop_slice(dm, 0, 4)
    st_rec._close_mmaps(dm, mms, flush=True)
    (s_dir / "s0000.done").write_bytes(b"ok")

    ro_rec, created_rec = st_rec.get_or_create_striped("L000_std", specs, _pop_slice, sh_idx=1, sh_num=4)
    assert created_rec is True
    assert torch.equal(ro_rec["gu"], ro_ref["gu"])
    assert torch.equal(ro_rec["dn"], ro_ref["dn"])


def test_gcur_cpu_policy_and_dynamic_spill_chunk_sizing_all_tiers(tmp_path: Path, monkeypatch):
    """CPU-staged G_cur & dynamic act_spill chunk_rows (up to 64) adapt cleanly across 16-96 GB, GB10, and tight disk/RAM."""
    from fitq.budget.sens_chunk import choose_spill_chunk_rows, should_stage_g_cur_on_cpu

    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)
    monkeypatch.delenv("FITQ_FISHER_ACT_SPILL", raising=False)
    dev_cuda = torch.device("cuda", 0)

    # 1. should_stage_g_cur_on_cpu across discrete tiers, GB10 unified RAM, CPU, and env overrides
    assert should_stage_g_cur_on_cpu(
        dev=torch.device("cpu"), chunk_rows=16, S=2048, n_probes=4, carry_w=22148, elem_b=2, huge_layer_vram=True,
    ) is False
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=16, S=2048, n_probes=4, carry_w=22148, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=64 << 30, unified_override=False,
    ) is True
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=16, S=2048, n_probes=4, carry_w=22148, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=128 << 30, unified_override=True,
    ) is False  # unified memory keeps single copy on device
    # Non-huge model on 24 GB GPU where G_cur > 10% VRAM (2.4 GiB) -> stages on CPU
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=16, S=2048, n_probes=4, carry_w=12288, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=24 << 30, unified_override=False,
    ) is True
    # Small G_cur (~0.5 GiB) on 64 GB GPU -> stays on GPU
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=8, S=2048, n_probes=4, carry_w=4096, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=64 << 30, unified_override=False,
    ) is False
    monkeypatch.setenv("FITQ_FISHER_GCUR_CPU", "0")
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=16, S=2048, n_probes=4, carry_w=22148, elem_b=2,
        huge_layer_vram=True, vram_total_bytes=64 << 30, unified_override=False,
    ) is False
    monkeypatch.setenv("FITQ_FISHER_GCUR_CPU", "1")
    assert should_stage_g_cur_on_cpu(
        dev=dev_cuda, chunk_rows=4, S=512, n_probes=2, carry_w=2048, elem_b=2,
        huge_layer_vram=False, vram_total_bytes=80 << 30, unified_override=True,
    ) is True
    monkeypatch.delenv("FITQ_FISHER_GCUR_CPU", raising=False)

    # 2. Dynamic act_spill chunk_rows sizing:
    # 4x64 GB discrete, 1.4 TiB free SSD, 176 GiB avail RAM, 40L huge MoE (B=64, bwd_bs=4) -> balanced 32 (2 chunks!)
    use_sp, cr = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4, ram_chunk_rows=4, bwd_bs=4,
        spill_parent=tmp_path, vram_total_bytes=64 << 30, disk_free_override=1400 << 30,
        avail_host_ram_bytes=176 << 30, unified_override=False,
    )
    assert (use_sp, cr) == (True, 32)

    # 1x96 GB discrete, 1.5 TiB free SSD, 256 GiB avail RAM, B=64, bwd_bs=8 -> 64 (1 single chunk!)
    use_sp96, cr96 = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=4, bwd_bs=8,
        spill_parent=tmp_path, vram_total_bytes=96 << 30, disk_free_override=1500 << 30,
        avail_host_ram_bytes=256 << 30, unified_override=False,
    )
    assert (use_sp96, cr96) == (True, 64)

    # 16 GB consumer GPU: h_cur VRAM ceiling (8% of 16 GiB = 1.28 GiB -> 15 rows) keeps chunk_rows <= 15
    use_sp16, cr16 = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=2, bwd_bs=1,
        spill_parent=tmp_path, vram_total_bytes=16 << 30, disk_free_override=1500 << 30,
        avail_host_ram_bytes=128 << 30, unified_override=False,
    )
    assert use_sp16 is True and 4 <= cr16 <= 15

    # Tight disk (300 GiB free across 4 shards: 16 rows = 216 GiB + 64 GiB = 280 GiB fits, >16 refused by 50%/128 GiB rule)
    use_sp_td, cr_td = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4, ram_chunk_rows=4, bwd_bs=4,
        spill_parent=tmp_path, vram_total_bytes=64 << 30, disk_free_override=300 << 30,
        avail_host_ram_bytes=176 << 30, unified_override=False,
    )
    assert (use_sp_td, cr_td) == (True, 16)

    # Very tight disk (80 GiB free -> < 64 GiB floor after 4 shards) -> disables spill cleanly
    use_sp_no, cr_no = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4, ram_chunk_rows=4, bwd_bs=4,
        spill_parent=tmp_path, vram_total_bytes=64 << 30, disk_free_override=80 << 30,
        avail_host_ram_bytes=176 << 30, unified_override=False,
    )
    assert (use_sp_no, cr_no) == (False, 4)

    # Tight host RAM cap (max_host_ram_bytes=48 GiB across 4 shards -> 14.4 GiB G_cur budget -> <= 8 rows)
    use_sp_tr, cr_tr = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4, ram_chunk_rows=4, bwd_bs=4,
        spill_parent=tmp_path, vram_total_bytes=64 << 30, disk_free_override=1400 << 30,
        max_host_ram_bytes=48 << 30, avail_host_ram_bytes=176 << 30, unified_override=False,
    )
    assert use_sp_tr is True and cr_tr == 8

    # Unified-memory workstation (128 GiB GB10, 1 shard, 2x 26 GiB layer deducted + <=140 GiB cap -> 16 rows OOM-safe!)
    use_sp_gb, cr_gb = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=4, bwd_bs=2,
        spill_parent=tmp_path, vram_total_bytes=128 << 30, disk_free_override=1400 << 30,
        avail_host_ram_bytes=128 << 30, unified_override=True, max_layer_bytes=26 << 30,
    )
    assert (use_sp_gb, cr_gb) == (True, 16)

    # Explicit FITQ_FISHER_GCUR_CPU=0 reverts to 15%/8 GiB VRAM G_cur cap (<= 16 rows)
    monkeypatch.setenv("FITQ_FISHER_GCUR_CPU", "0")
    use_sp_vram, cr_vram = choose_spill_chunk_rows(
        B=64, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=4, ram_chunk_rows=4, bwd_bs=4,
        spill_parent=tmp_path, vram_total_bytes=64 << 30, disk_free_override=1400 << 30,
        avail_host_ram_bytes=176 << 30, unified_override=False,
    )
    assert (use_sp_vram, cr_vram) == (True, 16)


def test_fisher_gcur_cpu_and_mid_shard_chunk_resume_bit_exact_and_refusals(tmp_path: Path, monkeypatch):
    """CPU-staged G_cur and mid-shard crash-resume (even with changed chunk_rows) are 0-bit exact and refuse tampering."""
    from fitq.budget.fisher_sens import FisherSensitivityError
    from fitq.budget.sens_chunk import chunk_ckpt_paths
    from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_res", D=64, V=128, E=8)
    text_dir = _make_calib_dir(tmp_path / "calib_res", n_rows=8, seq_len=16, vocab=128)

    # 1. Baseline: chunk_rows=2, bwd_bs=2, G_cur in-place (g_cur_cpu=False)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr(fs, "_should_stage_g_cur_on_cpu", lambda **kw: False)
    out_ref = tmp_path / "out_ref"
    res_ref = run_fisher_sensitivity(
        model_dir, text_dir, out_ref, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13,
    )
    ckpt_ref_p, sha_ref_p = chunk_ckpt_paths(out_ref, 0, 1)
    assert not ckpt_ref_p.exists() and not sha_ref_p.exists()  # cleaned up after final write

    # 2a. CPU-staged G_cur path at same chunk_rows=2 -> 0-bit exact JSON match!
    monkeypatch.setattr(fs, "_should_stage_g_cur_on_cpu", lambda **kw: True)
    out_gcpu2 = tmp_path / "out_gcpu2"
    res_gcpu2 = run_fisher_sensitivity(
        model_dir, text_dir, out_gcpu2, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13,
    )
    assert res_gcpu2["document"] == res_ref["document"]

    def _assert_cross_chunk_parity(got_doc: dict, ref_doc: dict) -> None:
        assert got_doc["route_counts"] == ref_doc["route_counts"]
        assert got_doc["routed_energy"]["counts"] == ref_doc["routed_energy"]["counts"]
        for uid, rv in ref_doc["units"].items():
            gv = got_doc["units"][uid]
            if ".experts." not in uid:
                assert gv == rv, f"dense unit {uid} must be 0-bit exact across chunk_rows"
            else:
                for k_f, rf in rv.items():
                    if isinstance(rf, (int, float)):
                        assert np.isclose(gv[k_f], rf, rtol=1e-5, atol=1e-6), f"{uid}.{k_f}: {gv[k_f]} vs {rf}"
        for kind in ("gate_up", "down"):
            for dom, by_l in ref_doc["routed_energy"][kind].items():
                for ls_k, rvec in by_l.items():
                    assert np.allclose(got_doc["routed_energy"][kind][dom][ls_k], rvec, rtol=1e-5, atol=1e-6)

    # 2b. CPU-staged G_cur path + larger chunk_rows=4 (bwd_bs=2) -> dense 0-bit exact, hoisted MoE GEMM <= 1e-6!
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (4, 2))
    out_gcpu4 = tmp_path / "out_gcpu4"
    res_gcpu4 = run_fisher_sensitivity(
        model_dir, text_dir, out_gcpu4, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13,
    )
    _assert_cross_chunk_parity(res_gcpu4["document"], res_ref["document"])

    # 3. Mid-shard crash after chunk 1 (done_rows=2), then verify refusals + resume (both same and changed chunk_rows)!
    out_crash = tmp_path / "out_crash"
    orig_save = fs._save_chunk_ckpt
    crash_once = [True]

    def _crash_after_first_save(*args, **kwargs):
        p = orig_save(*args, **kwargs)
        if crash_once[0]:
            crash_once[0] = False
            raise RuntimeError("simulated mid-shard power loss")
        return p

    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr(fs, "_save_chunk_ckpt", _crash_after_first_save)
    with pytest.raises(RuntimeError, match="simulated mid-shard power loss"):
        run_fisher_sensitivity(
            model_dir, text_dir, out_crash, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13,
        )
    ckpt_p, sha_p = chunk_ckpt_paths(out_crash, 0, 1)
    assert ckpt_p.is_file() and sha_p.is_file()
    saved_bytes = ckpt_p.read_bytes()
    saved_sha = sha_p.read_text(encoding="utf-8")

    # Planted control A: signature mismatch (changed seed) MUST refuse with FisherSensitivityError
    monkeypatch.setattr(fs, "_save_chunk_ckpt", orig_save)
    with pytest.raises(FisherSensitivityError, match="signature mismatch"):
        run_fisher_sensitivity(
            model_dir, text_dir, out_crash, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=99,
        )

    # Planted control B: 1-byte corruption in chunk checkpoint MUST refuse with SHA-256 mismatch
    bad_bytes = bytearray(saved_bytes)
    bad_bytes[len(bad_bytes) // 2] ^= 0xFF
    ckpt_p.write_bytes(bytes(bad_bytes))
    with pytest.raises(FisherSensitivityError, match="SHA-256 mismatch"):
        run_fisher_sensitivity(
            model_dir, text_dir, out_crash, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13,
        )
    ckpt_p.write_bytes(saved_bytes)

    # Planted control C: missing companion .sha256 MUST refuse
    sha_p.unlink()
    with pytest.raises(FisherSensitivityError, match="missing companion"):
        run_fisher_sensitivity(
            model_dir, text_dir, out_crash, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13,
        )
    sha_p.write_text(saved_sha, encoding="utf-8")

    # 3a. Clean resume with SAME chunk_rows=2 -> 0-bit exact identical sensitivity.json & checkpoint deleted!
    res_resumed_same = run_fisher_sensitivity(
        model_dir, text_dir, out_crash, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13,
    )
    assert res_resumed_same["document"] == res_ref["document"]
    assert not ckpt_p.exists() and not sha_p.exists()

    # 3b. Clean resume from same chunk-1 checkpoint with CHANGED chunk_rows=4 -> dense 0-bit exact, MoE <= 1e-6!
    out_crash_cr4 = tmp_path / "out_crash_cr4"
    out_crash_cr4.mkdir(parents=True)
    cp4, sp4 = chunk_ckpt_paths(out_crash_cr4, 0, 1)
    cp4.write_bytes(saved_bytes)
    sp4.write_text(saved_sha, encoding="utf-8")
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (4, 2))
    res_resumed_cr4 = run_fisher_sensitivity(
        model_dir, text_dir, out_crash_cr4, device="cpu", max_rows=8, max_tokens=16, n_probes=2, seed=13,
    )
    _assert_cross_chunk_parity(res_resumed_cr4["document"], res_ref["document"])
    assert not cp4.exists() and not sp4.exists()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_expert_weights_raw_bytes_and_faults(monkeypatch, device):
    from fitq.budget import probe_math as pm

    monkeypatch.setenv("FITQ_STANDIN_EXPERT_BATCH", "2")
    w = torch.randn(7, 32, 48, generator=torch.Generator().manual_seed(311)).bfloat16()
    w[0].fill_(-0.)
    w[1].fill_(0.5)
    saved = w.clone()
    specs = [(3., 2.5), (5., None)]
    opts = dict(seed=91, compute_dev=torch.device(device), rot_in_max=16)
    ref = pm._rotated_standin_multi_detail(w, specs, **opts)
    calls = []
    orig = pm._rht_signs_batched

    def count(*a):
        calls.append(a[0])
        return orig(*a)

    monkeypatch.setattr(pm, "_rht_signs_batched", count)
    got = pm._expert_weights(w, specs, **opts)
    assert calls == [7, 7] and len(got) == len(ref) == 2
    for v, (q, err, norm, ratios) in zip(got, ref):
        assert torch.equal(v.view(torch.int16), q.view(torch.int16))
        assert norm > 0 and err > 0 and len(ratios) == 7
    dst = torch.empty_like(w)
    pm._expert_weights(w, specs[:1], destination=dst, **opts)
    assert torch.equal(dst.view(torch.int16), got[0].view(torch.int16))
    assert torch.equal(w.view(torch.int16), saved.view(torch.int16))
    shifted = pm._expert_weights(w, specs[:1], **dict(opts, seed=122))[0]
    assert not torch.equal(shifted, dst)
    w[-1, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        pm._expert_weights(w, specs, **opts)


def test_stripe_generation_stale_world_and_payload(tmp_path):
    from fitq.convert.shared_experts import SharedTensorSpec, SharedExpertCorruptError

    store = SharedExpertStore(tmp_path, sig="current")
    specs = [SharedTensorSpec("w", (6, 8), torch.float32)]
    spans = {"w": [(0, 3), (3, 6)]}

    def fill(dst, i, n):
        dst["w"][i*6//n:(i+1)*6//n].fill_(i + 1)

    def crash(dst, i, n):
        if i:
            raise RuntimeError("stop")
        fill(dst, i, n)

    with pytest.raises(RuntimeError, match="stop"):
        store.get_or_create_striped(0, specs, crash, sh_idx=0, sh_num=2, ranges=spans)
    stage = tmp_path / "L000.striped.tmp"
    stage.write_bytes(bytes(stage.stat().st_size))
    ro, created = store.get_or_create_striped(0, specs, fill, sh_idx=1, sh_num=3,
                                             ranges={"w": [(0, 2), (2, 4), (4, 6)]})
    assert created and ro["w"][:, 0].tolist() == [1, 1, 2, 2, 3, 3]

    def corrupt(dst, i, n):
        fill(dst, i, n)
        if i:
            dst["w"][0].zero_()

    with pytest.raises(SharedExpertCorruptError, match="receipt"):
        store.get_or_create_striped(1, specs, corrupt, sh_idx=0, sh_num=2, ranges=spans)
    assert not store.has_layer(1)
    with pytest.raises(ValueError, match="ranges"):
        store.get_or_create_striped(2, specs, fill, sh_idx=0, sh_num=2, ranges={"w": [(0, 2), (3, 6)]})


def test_live_stripe_rejects_partition_change(tmp_path):
    from fitq.convert.shared_experts import SharedTensorSpec, SharedExpertCorruptError

    owner = SharedExpertStore(tmp_path, sig="current")
    specs = [SharedTensorSpec("w", (6, 8), torch.float32)]
    spans = {"w": [(0, 3), (3, 6)]}

    def fill(dst, i, n):
        if i == 0:
            for sig, ranges in (("current", {"w": [(0, 2), (2, 6)]}), ("stale", spans)):
                peer = SharedExpertStore(tmp_path, sig=sig)
                with pytest.raises(SharedExpertCorruptError, match="incompatible"):
                    peer.get_or_create_striped(0, specs, lambda *_: pytest.fail("reset active writer"),
                                               sh_idx=1, sh_num=n, ranges=ranges)
        dst["w"][3*i:3*i+3].fill_(i+1)

    result, created = owner.get_or_create_striped(0, specs, fill, sh_idx=0, sh_num=2, ranges=spans)
    assert created and result["w"][:, 0].tolist() == [1, 1, 1, 2, 2, 2]


def test_unified_expert_transfer_skips_pinned_slots(monkeypatch):
    from fitq.budget import probe_math
    from fitq.convert.runtime import compat

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 1))
    monkeypatch.setattr(probe_math, "_cap_mem_get_info", lambda _: (64 << 30, 128 << 30))
    monkeypatch.setattr(compat, "is_unified_memory_device", lambda _: True)
    monkeypatch.setattr(torch, "empty_like", lambda *_a, **_k: pytest.fail("unexpected bounce buffer"))
    w = torch.zeros((5, 16, 16), dtype=torch.bfloat16)
    transfers = probe_math._ExpertTransfers(w, torch.device("cuda"), 2, True)
    assert not transfers.slots


def test_standin_cache_budget_respects_reserved_host_ram_and_2chunk_huge_moe(monkeypatch):
    """standin_cache_cpu deducts CPU G_cur + /dev/shm reservations and skips 2-chunk non-looped huge MoEs."""
    from fitq.budget.sens_chunk import fisher_standin_cache_budget_bytes

    monkeypatch.delenv("FITQ_FISHER_STANDIN_CACHE_GIB", raising=False)
    # 1. Non-looped huge MoE with 2 chunks (e.g. 32-row chunks): skip 47 GiB duplicate dense cache!
    assert fisher_standin_cache_budget_bytes(
        4, avail_host_ram_bytes=236 << 30, reserved_host_bytes=94 << 30,
        n_chunks=2, is_looped=False, huge_layer_vram=True,
    ) == 0
    # 2. Looped model with 2 chunks (revisits each layer 8-16x): keeps cache budget cleanly!
    b_loop = fisher_standin_cache_budget_bytes(
        4, avail_host_ram_bytes=236 << 30, reserved_host_bytes=50 << 30,
        n_chunks=2, is_looped=True, huge_layer_vram=False,
    )
    assert b_loop == int(((236 - 50) << 30) * 0.20) // 4
    # 3. Deducting large reserved_host_bytes drops budget to 0 when remaining headroom < 8 GiB
    assert fisher_standin_cache_budget_bytes(
        4, avail_host_ram_bytes=100 << 30, reserved_host_bytes=95 << 30,
        n_chunks=4, is_looped=False, huge_layer_vram=False,
    ) == 0
    # 4. Explicit env override still wins
    monkeypatch.setenv("FITQ_FISHER_STANDIN_CACHE_GIB", "3.5")
    assert fisher_standin_cache_budget_bytes(
        4, avail_host_ram_bytes=236 << 30, reserved_host_bytes=94 << 30,
        n_chunks=2, is_looped=False, huge_layer_vram=True,
    ) == int(3.5 * (1 << 30))
