# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit and CPU 0-bit exact parity tests for forward expert staging, lazy x_flat indexing, and streaming expert stand-ins."""
from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import fisher_sens as fs
from fitq.budget import sens_fast as sf
from fitq.budget.probe_math import PROBE_SPECS_20, _expert_weights
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir


def test_lazy_x_flat_and_streaming_standins_0bit_exact_on_cpu():
    """materialize_x_sorted=False + x_flat_unindexed=True + streaming stand-ins match materialized precomputed path bit-for-bit on CPU."""
    E, D, I, B, S, P, K = 6, 32, 32, 3, 8, 2, 2
    g = torch.Generator().manual_seed(42)
    ex_mod = nn.Module()
    ex_mod.gate_up_proj = nn.Parameter(torch.randn((E, 2 * I, D), generator=g) * 0.1)
    ex_mod.down_proj = nn.Parameter(torch.randn((E, D, I), generator=g) * 0.1)
    ex_mod.act_fn = F.silu

    x_mb = torch.randn((B * S, D), generator=g)
    idx_mb = torch.randint(0, E, (B * S, K), generator=g)
    wts_mb = torch.rand((B * S, K), generator=g)
    wts_mb = wts_mb / wts_mb.sum(dim=-1, keepdim=True)
    g_mb = torch.randn((P, B * S, D), generator=g)
    r_tok = torch.arange(B).unsqueeze(1).expand(B, S).reshape(-1)
    vm_tok = torch.ones(B * S, dtype=torch.bool)
    vm_tok[-3:] = False
    bufs = [(x_mb, idx_mb, wts_mb, g_mb, r_tok, vm_tok)]
    dom_of_row = torch.tensor([0, 1, 0], dtype=torch.long)
    dev = torch.device("cpu")
    specs = ["fq3_eq"]
    gu_seed, dn_seed = 101, 202
    gu_wq = {"fq3_eq": _expert_weights(ex_mod.gate_up_proj.data, [PROBE_SPECS_20["fq3_eq"]], seed=gu_seed, rot_out=True, rot_in_max=128, expert_batch=32, compute_dev=dev)[0]}
    dn_wq = {"fq3_eq": _expert_weights(ex_mod.down_proj.data, [PROBE_SPECS_20["fq3_eq"]], seed=dn_seed, rot_out=True, rot_in_max=128, expert_batch=32, compute_dev=dev)[0]}
    w_dn_col_e = fs._compute_w_dn_col_energy(ex_mod.down_proj.data, I, dev, chunk_size=2)

    def _run(lazy: bool, stream: bool, seed_delta: int = 0):
        packed = sf.pack_buffered_expert_captures(bufs, dom_of_row, E, dev, materialize_x_sorted=(not lazy))
        x_s, w_s, tok_s, exp_s, row_s, dom_s, vm_s, cnts, offs, gf = packed
        if lazy:
            assert x_s.shape == (B * S, D)
        else:
            assert x_s.shape == (B * S * K, D)
        a_u = {"fq3_eq": {"gu": np.zeros((P, B), dtype=np.float64), "dn": np.zeros((P, B), dtype=np.float64)}}
        coh = {"gate_up": {}, "down": {}}
        inc = {"gate_up": {"d0": {}, "d1": {}}, "down": {"d0": {}, "d1": {}}}
        a_sh: dict[str, np.ndarray] = {}
        cnt_acc = torch.zeros((E, 2), dtype=torch.int64)
        edn_acc = torch.zeros((E, 2), dtype=torch.float64)
        egu_acc = torch.zeros((E, 2), dtype=torch.float64)
        fs._score_fused_experts_chunked(
            ex_mod=ex_mod, x_sorted=x_s, wts_sorted=w_s, tok_sorted=tok_s, exp_sorted=exp_s,
            row_sorted=row_s, dom_sorted=dom_s, vm_sorted=vm_s, counts=cnts, offs=offs, g_flat=gf,
            W_gu_clean=ex_mod.gate_up_proj.data, W_dn_clean=ex_mod.down_proj.data,
            specs=specs, ref_spec="fq3_eq", gu_uid="gu", dn_uid="dn",
            gu_wq_by_sp=(None if stream else gu_wq), dn_wq_by_sp=(None if stream else dn_wq),
            n_experts=E, n_probes=P, bs_cur=B, domains=["d0", "d1"], ls="0", B=B, c_slice=slice(0, B),
            eff_exp_accum="incoherent", a_unit_by_spec=a_u, exp_signed_coh=coh, exp_incoh_dom_acc=inc,
            cnt_acc=cnt_acc, e_dn_acc=edn_acc, e_gu_acc=egu_acc, w_dn_col_e=w_dn_col_e,
            a_shrink_by_uid=a_sh, chunk_size=2, x_flat_unindexed=lazy,
            gu_seed=(gu_seed + seed_delta if stream else None),
            dn_seed=(dn_seed + seed_delta if stream else None),
            rot_in_max=128,
        )
        return a_u, inc, a_sh, cnt_acc, edn_acc, egu_acc

    ref = _run(lazy=False, stream=False)
    lazy_stream = _run(lazy=True, stream=True)
    for k in ("gu", "dn"):
        assert np.array_equal(lazy_stream[0]["fq3_eq"][k], ref[0]["fq3_eq"][k])
        assert np.array_equal(lazy_stream[2][k], ref[2][k])
    for kind in ("gate_up", "down"):
        for dom in ("d0", "d1"):
            assert np.array_equal(lazy_stream[1][kind][dom]["0"], ref[1][kind][dom]["0"])
    assert torch.equal(lazy_stream[3], ref[3])
    assert torch.equal(lazy_stream[4], ref[4])
    assert torch.equal(lazy_stream[5], ref[5])

    # Planted-fault control: shifted streaming seed MUST diverge!
    bad = _run(lazy=True, stream=True, seed_delta=7)
    assert not np.array_equal(bad[0]["fq3_eq"]["gu"], ref[0]["fq3_eq"]["gu"])


def test_forward_staging_w_dn_col_inside_stage_and_stream_e2e_cpu_parity(tmp_path: Path, monkeypatch):
    """Forward wraps MoE in stage_clean_experts_on_gpu, backward computes w_dn_col_e inside stage guard, and streaming stand-ins match 0-bit exact on CPU."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_b", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "t_b", n_rows=4, seq_len=12, vocab=64, seed=42)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr(sf, "choose_fisher_bwd_bs", lambda **kw: 2)

    inside_stage = [False]
    stage_enters = [0]
    w_dn_inside_flags: list[bool] = []
    orig_stage = sf.stage_clean_experts_on_gpu
    orig_wdn = fs._compute_w_dn_col_energy

    @contextlib.contextmanager
    def _spy_stage(*a, **kw):
        stage_enters[0] += 1
        inside_stage[0] = True
        try:
            with orig_stage(*a, **kw) as v:
                yield v
        finally:
            inside_stage[0] = False

    def _spy_wdn(*a, **kw):
        w_dn_inside_flags.append(inside_stage[0])
        return orig_wdn(*a, **kw)

    monkeypatch.setattr(sf, "stage_clean_experts_on_gpu", _spy_stage)
    monkeypatch.setattr(fs, "_compute_w_dn_col_energy", _spy_wdn)

    monkeypatch.setenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", "0")
    res_pre = fs.run_fisher_sensitivity(model_dir, text_dir, tmp_path / "out_pre", device="cpu", max_rows=4, max_tokens=12, n_probes=2, seed=7)
    # 2 chunks x 2 layers x (1 fwd + 1 bwd) = 8 stage_clean_experts_on_gpu entries, and every w_dn_col_e computed inside stage!
    assert stage_enters[0] == 8
    assert w_dn_inside_flags and all(w_dn_inside_flags)

    monkeypatch.setenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", "1")
    res_str = fs.run_fisher_sensitivity(model_dir, text_dir, tmp_path / "out_str", device="cpu", max_rows=4, max_tokens=12, n_probes=2, seed=7)
    assert res_str["document"]["units"] == res_pre["document"]["units"]
    assert res_str["document"]["expert_fisher"] == res_pre["document"]["expert_fisher"]
    assert res_str["document"]["routed_energy"] == res_pre["document"]["routed_energy"]


def test_compute_w_dn_col_energy_always_chunks_on_device():
    """_compute_w_dn_col_energy must slice in chunk_size batches even when w_dn_d is already on dev (prevents full-tensor FP32 VRAM spike)."""
    E, D, I = 6, 16, 12
    base = torch.randn((E, D, I), generator=torch.Generator().manual_seed(7), dtype=torch.bfloat16)
    slices_seen: list[tuple[int, int]] = []
    max_float_rows = [0]

    class _SpyTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def __getitem__(self, idx):
            if isinstance(idx, slice):
                slices_seen.append((idx.start, idx.stop))
            return _SpyTensor(super().__getitem__(idx))

        def float(self):
            max_float_rows[0] = max(max_float_rows[0], int(self.shape[0]))
            return super().float()

    got = fs._compute_w_dn_col_energy(_SpyTensor(base), I, base.device, chunk_size=2)
    ref = base.float().pow(2).sum(dim=(1, 2)) / float(I)
    assert slices_seen == [(0, 2), (2, 4), (4, 6)]
    assert max_float_rows[0] == 2, "must never cast full [E, D, I] tensor to FP32 at once on device"
    assert torch.equal(got, ref)


def test_looped_forward_enters_stage_clean_experts_on_gpu(tmp_path: Path, monkeypatch):
    """Compact-history looped forward (HistoryStore.run_app_forward) must execute inside stage_clean_experts_on_gpu."""
    from fitq.budget.sens_chunk import HistoryStore
    from tests.test_loop_history_spill import test_compact_history_e2e_0bit_parity_stale_cleanup_and_4d_mask

    inside_stage = [False]
    loop_fwd_staged: list[bool] = []
    orig_stage = sf.stage_clean_experts_on_gpu
    orig_run_fwd = HistoryStore.run_app_forward

    @contextlib.contextmanager
    def _spy_stage(*a, **kw):
        inside_stage[0] = True
        try:
            with orig_stage(*a, **kw) as v:
                yield v
        finally:
            inside_stage[0] = False

    def _spy_run_fwd(self, *a, **kw):
        loop_fwd_staged.append(inside_stage[0])
        return orig_run_fwd(self, *a, **kw)

    monkeypatch.setattr(sf, "stage_clean_experts_on_gpu", _spy_stage)
    monkeypatch.setattr(HistoryStore, "run_app_forward", _spy_run_fwd)
    test_compact_history_e2e_0bit_parity_stale_cleanup_and_4d_mask(tmp_path, monkeypatch)
    assert loop_fwd_staged and all(loop_fwd_staged), "every looped MoE forward app must run inside stage_clean_experts_on_gpu"


def test_deferred_default_and_opt_in_streaming_coexist(tmp_path: Path, monkeypatch):
    """Default path keeps #73 deferred expert stand-ins; FITQ_FISHER_STREAM_EXPERT_STANDINS=1 bypasses deferral and matches 0-bit."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_defer_vs_stream", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "t_defer_vs_stream", n_rows=4, seq_len=12, vocab=64, seed=42)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr(sf, "choose_fisher_bwd_bs", lambda **kw: 2)
    orig_pop = sf.populate_deferred_expert_standins
    pop_calls = [0]

    def _spy_pop(*a, **kw):
        pop_calls[0] += 1
        return orig_pop(*a, **kw)

    monkeypatch.setattr(sf, "populate_deferred_expert_standins", _spy_pop)
    orig_build = fs._build_layer_standin_deltas
    seen_flags: list[tuple[bool, bool]] = []

    def _spy_build(*a, **kw):
        seen_flags.append((bool(kw.get("defer_unshared_experts")), bool(kw.get("stream_expert_standins"))))
        return orig_build(*a, **kw)

    monkeypatch.setattr(fs, "_build_layer_standin_deltas", _spy_build)
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"

    monkeypatch.setenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", "1")
    res_stream = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_stream", device=dev_str, max_rows=4, max_tokens=12, n_probes=2, seed=7
    )
    assert pop_calls[0] == 0
    assert seen_flags and all((not d) and s for d, s in seen_flags)

    seen_flags.clear()
    monkeypatch.setenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", "0")
    res_def = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_def", device=dev_str, max_rows=4, max_tokens=12, n_probes=2, seed=7
    )
    assert seen_flags and all(not s for _d, s in seen_flags)
    assert res_stream["document"]["units"] == res_def["document"]["units"]
    assert res_stream["document"]["expert_fisher"] == res_def["document"]["expert_fisher"]
