# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit and CPU end-to-end tests for unified-memory CUDA allocator hygiene and default chunked expert stand-ins."""
from __future__ import annotations

import json
import types
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.budget import fisher_sens as fs
from fitq.budget import probe_math as pm
from fitq.budget import sens_chunk as sc
from fitq.budget import sens_fast as sf
from fitq.convert import cli_args, driver, runner
from fitq.convert.runtime import compat
from tests.test_all_adapters_fitq2 import _make_calib_dir, _make_tiny_qwen35_moe_dir

_GIB = 1 << 30


def _install_fake_cuda(
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str,
    integrated: bool,
    total_bytes: int,
    initial_fraction: float = 1.0,
) -> dict:
    """Install a deterministic fake CUDA runtime on ``compat.torch`` and track allocator calls."""
    compat.clear_unified_memory_cache()
    state = {
        "fraction": float(initial_fraction),
        "set_calls": [],
        "empty_cache_calls": 0,
    }

    def _set_frac(f: float, d=None) -> None:
        state["fraction"] = float(f)
        state["set_calls"].append((float(f), d))

    def _empty_cache() -> None:
        state["empty_cache_calls"] += 1

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=lambda d: types.SimpleNamespace(
            name=name, total_memory=int(total_bytes), is_integrated=bool(integrated),
        ),
        mem_get_info=lambda d=None: (int(total_bytes), int(total_bytes)),
        get_per_process_memory_fraction=lambda d=None: state["fraction"],
        set_per_process_memory_fraction=_set_frac,
        memory_reserved=lambda d=None: 0,
        empty_cache=_empty_cache,
    )

    def _fake_device(*args):
        if len(args) == 1 and isinstance(args[0], types.SimpleNamespace):
            return args[0]
        if len(args) == 2:
            return types.SimpleNamespace(type=str(args[0]), index=int(args[1]))
        raw = str(args[0])
        if raw.startswith("cuda:"):
            return types.SimpleNamespace(type="cuda", index=int(raw.split(":", 1)[1]))
        if raw == "cuda":
            return types.SimpleNamespace(type="cuda", index=None)
        return types.SimpleNamespace(type=raw, index=None)

    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        version=types.SimpleNamespace(hip=None, cuda="13.0"),
        device=_fake_device,
    )
    monkeypatch.setattr(compat, "torch", fake_torch)
    return state


# ---------------------------------------------------------------------------------------------------- 1. Stand-in policy
def test_resolve_stream_expert_standins_defaults_and_precedence(monkeypatch: pytest.MonkeyPatch):
    """Chunked stand-in streaming defaults ON in deferred/offloaded paths, OFF in cached/shared paths, and honors env."""
    monkeypatch.delenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", raising=False)

    # Defaults when env is unset or 'auto'
    assert sf.resolve_stream_expert_standins(huge_layer_vram=True) == (True, "default_deferred_or_offloaded")
    assert sf.resolve_stream_expert_standins(offload_experts_mode="always") == (True, "default_deferred_or_offloaded")
    assert sf.resolve_stream_expert_standins(layer_offloaded=True) == (True, "default_deferred_or_offloaded")
    assert sf.resolve_stream_expert_standins() == (False, "default_cached")
    assert sf.resolve_stream_expert_standins(env_val="auto", huge_layer_vram=True) == (
        True, "default_deferred_or_offloaded",
    )

    # Multi-GPU SharedExpertStore always owns stand-ins (never streams)
    assert sf.resolve_stream_expert_standins(shared_expert_store_active=True, huge_layer_vram=True) == (
        False, "shared_store",
    )
    monkeypatch.setenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", "1")
    assert sf.resolve_stream_expert_standins(shared_expert_store_active=True) == (False, "shared_store")

    # Explicit env=1 forces ON in small cached path; explicit env=0 forces OFF in deferred/offloaded path
    assert sf.resolve_stream_expert_standins() == (True, "env")
    monkeypatch.setenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", "0")
    assert sf.resolve_stream_expert_standins(huge_layer_vram=True, offload_experts_mode="always", layer_offloaded=True) == (
        False, "env",
    )

    # Planted-fault control: invalid env value must fail loudly
    monkeypatch.setenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", "maybe")
    with pytest.raises(ValueError, match="FITQ_FISHER_STREAM_EXPERT_STANDINS"):
        sf.resolve_stream_expert_standins()

    # Concise single-line log messages distinguish default vs explicit env vs shared store
    for args, want_sub in (
        ((True, "default_deferred_or_offloaded"), "default; set FITQ_FISHER_STREAM_EXPERT_STANDINS=0"),
        ((False, "default_cached"), "cached/precomputed (default;"),
        ((True, "env"), "FITQ_FISHER_STREAM_EXPERT_STANDINS=1"),
        ((False, "env"), "FITQ_FISHER_STREAM_EXPERT_STANDINS=0"),
        ((False, "shared_store"), "shared multi-GPU store"),
    ):
        line = sf.format_stream_expert_standins_log(*args)
        assert "\n" not in line and want_sub in line
    dyn_line = sf.format_stream_expert_standins_log(True, "default_deferred_or_offloaded", layer_idx=3)
    assert "\n" not in dyn_line and "offloaded layer 3" in dyn_line


def test_e2e_stream_expert_standins_default_on_offloaded_off_cached_and_bit_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
):
    """End-to-end CPU MoE sensitivity: default streams on offloaded path, caches on small path, honors env, 0-bit exact."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_moe", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "t_moe", n_rows=4, seq_len=12, vocab=64, seed=42)
    monkeypatch.delenv("FITQ_STANDIN_EXPERT_BATCH", raising=False)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr(sf, "choose_fisher_bwd_bs", lambda **kw: 2)

    orig_build = fs._build_layer_standin_deltas
    orig_pop = sf.populate_deferred_expert_standins
    orig_iter = sf.iter_expert_chunk_standins
    seen_flags: list[tuple[bool, bool]] = []
    seen_chunks: list[tuple[int, int]] = []
    pop_calls = [0]

    def _spy_build(*a, **kw):
        seen_flags.append((bool(kw.get("defer_unshared_experts")), bool(kw.get("stream_expert_standins"))))
        return orig_build(*a, **kw)

    def _spy_pop(*a, **kw):
        pop_calls[0] += 1
        return orig_pop(*a, **kw)

    def _spy_iter(w_clean_c, wq_by_sp, specs, e0, e1, *a, **kw):
        seen_chunks.append((int(e0), int(e1)))
        return orig_iter(w_clean_c, wq_by_sp, specs, e0, e1, *a, **kw)

    monkeypatch.setattr(fs, "_build_layer_standin_deltas", _spy_build)
    monkeypatch.setattr(sf, "populate_deferred_expert_standins", _spy_pop)
    monkeypatch.setattr(sf, "iter_expert_chunk_standins", _spy_iter)

    # Use offload_expert_chunk=3 with E=4 experts so both arms exercise chunks (0, 3) and uneven tail (3, 4)
    # with nonzero chunk seed offset (e0=3 -> +3*31).
    common_kw = dict(device="cpu", max_rows=4, max_tokens=12, n_probes=2, seed=7, offload_expert_chunk=3)

    # 1. Small cached path (default, env unset, offload_experts='auto'): streaming OFF
    monkeypatch.delenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", raising=False)
    capsys.readouterr()
    res_cached = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_cached", offload_experts="auto", **common_kw,
    )
    out_cached = capsys.readouterr().out
    assert seen_flags and all((not d) and (not s) for d, s in seen_flags)
    assert "expert stand-ins: cached/precomputed (default;" in out_cached

    # 2. Offloaded path (default, env unset, offload_experts='always'): streaming ON by default
    seen_flags.clear()
    seen_chunks.clear()
    pop_calls[0] = 0
    res_off_def = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_off_def", offload_experts="always", **common_kw,
    )
    out_off_def = capsys.readouterr().out
    assert pop_calls[0] == 0
    assert seen_flags and all((not d) and s for d, s in seen_flags)
    assert (0, 3) in seen_chunks and (3, 4) in seen_chunks
    assert "expert stand-ins: chunked streaming on (deferred/offloaded path) (default;" in out_off_def

    # 3. Explicit FITQ_FISHER_STREAM_EXPERT_STANDINS=0 disables streaming even on offloaded path
    seen_flags.clear()
    monkeypatch.setenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", "0")
    res_off_env0 = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_off_env0", offload_experts="always", **common_kw,
    )
    out_off_env0 = capsys.readouterr().out
    assert seen_flags and all(not s for _d, s in seen_flags)
    assert "FITQ_FISHER_STREAM_EXPERT_STANDINS=0" in out_off_env0

    # 4. Explicit FITQ_FISHER_STREAM_EXPERT_STANDINS=1 forces streaming even on small cached path
    seen_flags.clear()
    seen_chunks.clear()
    monkeypatch.setenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", "1")
    res_cached_env1 = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_cached_env1", offload_experts="auto", **common_kw,
    )
    out_cached_env1 = capsys.readouterr().out
    assert seen_flags and all((not d) and s for d, s in seen_flags)
    assert (0, 3) in seen_chunks and (3, 4) in seen_chunks
    assert "FITQ_FISHER_STREAM_EXPERT_STANDINS=1" in out_cached_env1

    # 5. Dynamic per-layer auto-offload (offload_experts='auto', ex._offload_experts=True): streams & logs once
    seen_flags.clear()
    monkeypatch.delenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", raising=False)
    orig_fused = sf.fused_experts_module

    def _spy_fused(arch, lmod, is_moe_flag):
        ex_m, has_f = orig_fused(arch, lmod, is_moe_flag)
        if has_f and ex_m is not None:
            ex_m._offload_experts = True
        return ex_m, has_f

    monkeypatch.setattr(sf, "fused_experts_module", _spy_fused)
    capsys.readouterr()
    res_dyn_off = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_dyn_off", offload_experts="auto", **common_kw,
    )
    out_dyn_off = capsys.readouterr().out
    monkeypatch.setattr(sf, "fused_experts_module", orig_fused)
    assert seen_flags and all((not d) and s for d, s in seen_flags)
    assert out_dyn_off.count("chunked streaming on for offloaded layer") == 1

    # 0-bit identical outputs comparing streaming ON vs OFF within each offload mode:
    # (a) cached/non-offloaded mode: default OFF vs explicit env=1 ON
    assert res_cached_env1["document"]["units"] == res_cached["document"]["units"]
    assert res_cached_env1["document"]["expert_fisher"] == res_cached["document"]["expert_fisher"]
    assert res_cached_env1["document"]["routed_energy"] == res_cached["document"]["routed_energy"]
    # (b) offloaded mode: default streaming ON vs explicit env=0 OFF vs dynamic per-layer offload
    for other in (res_off_env0, res_dyn_off):
        assert other["document"]["units"] == res_off_def["document"]["units"]
        assert other["document"]["expert_fisher"] == res_off_def["document"]["expert_fisher"]
        assert other["document"]["routed_energy"] == res_off_def["document"]["routed_energy"]

    # Planted-fault control: different seed must diverge
    res_diff_seed = fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_seed8",
        offload_experts="always", **{**common_kw, "seed": 8},
    )
    assert res_diff_seed["document"]["units"] != res_off_def["document"]["units"]


def test_fisher_sens_releases_private_expert_storage_between_layers_and_before_backward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Private offloaded expert weights from layer i are freed BEFORE layer i+1 builds and BEFORE backward starts."""
    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "m_wr", D=32, V=64, E=4)
    text_dir = _make_calib_dir(tmp_path / "t_wr", n_rows=4, seq_len=12, vocab=64, seed=19)
    monkeypatch.delenv("FITQ_FISHER_STREAM_EXPERT_STANDINS", raising=False)
    monkeypatch.setattr(fs, "_choose_fisher_chunk_and_batch", lambda **kw: (2, 2))
    monkeypatch.setattr(sf, "choose_fisher_bwd_bs", lambda **kw: 2)

    orig_build = runner.LayerPrefetcher.build
    orig_head = fs.compute_head_fisher_probes
    active_refs: list[tuple[int, weakref.ref, weakref.ref, weakref.ref]] = []
    alive_at_next_build: list[tuple[int, int, tuple[bool, bool, bool]]] = []
    alive_at_head_before_bwd: list[tuple[int, tuple[bool, bool, bool]]] = []
    builds_seen = [0]

    def _spy_build(self, l: int, nxt=None):
        for prev_l, r_mod, r_gu, r_dn in active_refs:
            alive_at_next_build.append((prev_l, int(l), (r_mod() is not None, r_gu() is not None, r_dn() is not None)))
        active_refs.clear()
        lmod = orig_build(self, l, nxt)
        builds_seen[0] += 1
        ex_m = self.arch.experts(lmod)
        assert ex_m is not None
        assert not getattr(ex_m.gate_up_proj, "_fitq_ro_mmap", False)
        assert not getattr(ex_m.gate_up_proj, "_fitq_shared_expert", False)
        active_refs.append((
            int(l),
            weakref.ref(ex_m),
            weakref.ref(ex_m.gate_up_proj),
            weakref.ref(ex_m.down_proj),
        ))
        del ex_m
        return lmod

    def _spy_head(*a, **kw):
        for prev_l, r_mod, r_gu, r_dn in active_refs:
            alive_at_head_before_bwd.append((prev_l, (r_mod() is not None, r_gu() is not None, r_dn() is not None)))
        return orig_head(*a, **kw)

    monkeypatch.setattr(runner.LayerPrefetcher, "build", _spy_build)
    monkeypatch.setattr(fs, "compute_head_fisher_probes", _spy_head)

    fs.run_fisher_sensitivity(
        model_dir, text_dir, tmp_path / "out_wr", device="cpu",
        max_rows=4, max_tokens=12, n_probes=2, seed=7,
        offload_experts="always", expert_source="copy", offload_expert_chunk=3,
    )
    # 2 chunks x (2 fwd + 2 bwd) = 8 layer builds; 2 chunks x 1 head step = 2 head checks.
    assert builds_seen[0] == 8
    assert len(alive_at_next_build) == 7
    assert all(flags == (False, False, False) for _pl, _nl, flags in alive_at_next_build), (
        f"private expert module/weights leaked across layer builds: {alive_at_next_build}"
    )
    assert len(alive_at_head_before_bwd) == 2
    assert all(flags == (False, False, False) for _pl, flags in alive_at_head_before_bwd), (
        f"final forward expert module/weights leaked into head/backward: {alive_at_head_before_bwd}"
    )
    # Final backward layer is also released before run_fisher_sensitivity returns.
    assert all(r_mod() is None and r_gu() is None and r_dn() is None for _pl, r_mod, r_gu, r_dn in active_refs)


# ---------------------------------------------------------------------------------------------------- 2. Memory estimator
def test_sens_chunk_and_offload_chunk_reflect_streaming_standin_footprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Streaming stand-ins deduct 1x layer instead of 2x on unified memory while preserving GB10 16/24 caps."""
    for env in ("FITQ_FISHER_ACT_SPILL", "FITQ_FISHER_GCUR_CPU"):
        monkeypatch.delenv(env, raising=False)
    dev_cuda = torch.device("cuda", 0)
    gb10_total = int(121.6 * _GIB)
    gb10_avail = 115 * _GIB
    layer_25g = int(25.31 * _GIB)

    # Existing GB10 sizing (chunk_rows=16, offload_expert_chunk=24) stays intact with streaming ON
    assert sc.choose_spill_chunk_rows(
        B=256, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=4, bwd_bs=2,
        spill_parent=tmp_path, vram_total_bytes=gb10_total, disk_free_override=1500 * _GIB,
        avail_host_ram_bytes=gb10_avail, unified_override=True, max_layer_bytes=layer_25g,
        stream_expert_standins=True,
    ) == (True, 16)
    assert sf.choose_offload_expert_chunk(
        dev=dev_cuda, huge_layer_vram=True, n_experts=384, max_layer_bytes=layer_25g,
        vram_total_bytes=gb10_total, avail_host_ram_bytes=gb10_avail, unified_override=True,
        stream_expert_standins=True,
    ) == 24

    # Tight unified pool where 2x layer starves usable_uni (50 GiB/layer on 115 GiB avail):
    # streaming ON deducts 1x layer (65 GiB usable -> 1.95 GiB = 19-expert budget -> floor-8 = 16, NEVER rounded up to 32)
    # vs 2x layer (15 GiB usable -> cr<=4, chunk=4).
    layer_50g = 50 * _GIB
    _sp_off, cr_off = sc.choose_spill_chunk_rows(
        B=256, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=2, bwd_bs=2,
        spill_parent=tmp_path, vram_total_bytes=gb10_total, disk_free_override=1500 * _GIB,
        avail_host_ram_bytes=gb10_avail, unified_override=True, max_layer_bytes=layer_50g,
        stream_expert_standins=False,
    )
    _sp_on, cr_on = sc.choose_spill_chunk_rows(
        B=256, S=2048, A=40, n_probes=4, carry_w=22148, saved_w=22148, compact_history=False,
        huge_layer_vram=True, elem_b=2, dev=dev_cuda, sh_num=1, ram_chunk_rows=2, bwd_bs=2,
        spill_parent=tmp_path, vram_total_bytes=gb10_total, disk_free_override=1500 * _GIB,
        avail_host_ram_bytes=gb10_avail, unified_override=True, max_layer_bytes=layer_50g,
        stream_expert_standins=True,
    )
    assert cr_on > cr_off and cr_on == 16

    chk_off = sf.choose_offload_expert_chunk(
        dev=dev_cuda, huge_layer_vram=True, n_experts=512, max_layer_bytes=layer_50g,
        vram_total_bytes=gb10_total, avail_host_ram_bytes=gb10_avail, unified_override=True,
        stream_expert_standins=False,
    )
    chk_on = sf.choose_offload_expert_chunk(
        dev=dev_cuda, huge_layer_vram=True, n_experts=512, max_layer_bytes=layer_50g,
        vram_total_bytes=gb10_total, avail_host_ram_bytes=gb10_avail, unified_override=True,
        stream_expert_standins=True,
    )
    assert chk_off == 4 and chk_on == 16 and chk_on <= 19


def test_aligned_standin_cursor_per_side_batches_parity_and_memory_lifecycle(monkeypatch: pytest.MonkeyPatch):
    """Per-side aligned stand-in cursors keep scoring chunks strictly bounded while matching non-streaming batches 0-bit."""
    monkeypatch.delenv("FITQ_STANDIN_EXPERT_BATCH", raising=False)
    dev = torch.device("cpu")
    D, I, P = 16, 16, 1
    N_GU, N_DN = 2 * I, D

    orig_scale = pm._standin_scale_from_stats
    orig_ex_w = pm._expert_weights
    orig_iter = sf.iter_expert_chunk_standins

    scale_be: dict[int, list[int]] = {N_GU: [], N_DN: []}
    seeds_seen: dict[int, list[int]] = {N_GU: [], N_DN: []}
    chunk_spans: list[tuple[int, int]] = []
    prev_block_refs: dict[int, list[weakref.ref]] = {N_GU: [], N_DN: []}
    overlap_alive: list[tuple[int, int]] = []
    track_lifecycle = [False]

    def _spy_scale(row_amax, row_std, eff_qmax, clip_sigma):
        n_rows = int(row_amax.shape[1])
        if n_rows in scale_be:
            scale_be[n_rows].append(int(row_amax.shape[0]))
        return orig_scale(row_amax, row_std, eff_qmax, clip_sigma)

    def _spy_ex_w(W, pair_specs, **kw):
        n_rows = int(W.shape[1])
        if track_lifecycle[0] and n_rows in prev_block_refs:
            alive = sum(1 for r in prev_block_refs[n_rows] if r() is not None)
            if alive:
                overlap_alive.append((n_rows, alive))
            prev_block_refs[n_rows].clear()
        if n_rows in seeds_seen:
            seeds_seen[n_rows].append(int(kw.get("seed", 0)))
        out = orig_ex_w(W, pair_specs, **kw)
        if track_lifecycle[0] and n_rows in prev_block_refs:
            prev_block_refs[n_rows].extend(weakref.ref(t) for t in out)
        return out

    def _spy_iter(w_clean_c, wq_by_sp, specs, e0, e1, *a, **kw):
        chunk_spans.append((int(e0), int(e1)))
        return orig_iter(w_clean_c, wq_by_sp, specs, e0, e1, *a, **kw)

    monkeypatch.setattr(pm, "_standin_scale_from_stats", _spy_scale)
    monkeypatch.setattr(pm, "_expert_weights", _spy_ex_w)
    monkeypatch.setattr(sf, "iter_expert_chunk_standins", _spy_iter)

    def _reset_spies(*, lifecycle: bool = False):
        scale_be[N_GU].clear()
        scale_be[N_DN].clear()
        seeds_seen[N_GU].clear()
        seeds_seen[N_DN].clear()
        chunk_spans.clear()
        prev_block_refs[N_GU].clear()
        prev_block_refs[N_DN].clear()
        overlap_alive.clear()
        track_lifecycle[0] = lifecycle

    def _build_case(E: int, *, active_experts: list[int] | None = None):
        g = torch.Generator().manual_seed(1000 + E)
        ex_mod = nn.Module()
        ex_mod.gate_up_proj = nn.Parameter(torch.randn((E, N_GU, D), generator=g) * 0.1)
        ex_mod.down_proj = nn.Parameter(torch.randn((E, N_DN, I), generator=g) * 0.1)
        ex_mod.act_fn = F.silu
        e_ids = list(range(E)) if active_experts is None else list(active_experts)
        T = len(e_ids)
        x_mb = torch.randn((T, D), generator=g)
        idx_mb = torch.tensor(e_ids, dtype=torch.long).reshape(T, 1)
        wts_mb = torch.ones((T, 1), dtype=torch.float32)
        g_mb = torch.randn((P, T, D), generator=g)
        r_tok = torch.zeros(T, dtype=torch.long)
        vm_tok = torch.ones(T, dtype=torch.bool)
        packed = sf.pack_buffered_expert_captures(
            [(x_mb, idx_mb, wts_mb, g_mb, r_tok, vm_tok)],
            torch.zeros(1, dtype=torch.long), E, dev, materialize_x_sorted=False,
        )
        return ex_mod, packed

    def _precompute_ref(ex_mod, specs: list[str], gu_seed: int, dn_seed: int):
        pair_specs = [pm.PROBE_SPECS_20[sp] for sp in specs]
        gu_l = pm._expert_weights(
            ex_mod.gate_up_proj.data, pair_specs, seed=gu_seed, rot_out=True, rot_in_max=16, expert_batch=32, compute_dev=dev,
        )
        dn_l = pm._expert_weights(
            ex_mod.down_proj.data, pair_specs, seed=dn_seed, rot_out=True, rot_in_max=16, expert_batch=32, compute_dev=dev,
        )
        return dict(zip(specs, gu_l)), dict(zip(specs, dn_l))

    def _run_score(ex_mod, packed, E: int, chunk_size: int, specs: list[str], gu_seed: int, dn_seed: int, *, gu_wq=None, dn_wq=None):
        x_s, w_s, tok_s, exp_s, row_s, dom_s, vm_s, cnts, offs, gf = packed
        a_u = {sp: {"gu": np.zeros((P, 1), dtype=np.float64), "dn": np.zeros((P, 1), dtype=np.float64)} for sp in specs}
        inc = {"gate_up": {"d0": {}}, "down": {"d0": {}}}
        a_sh: dict[str, np.ndarray] = {}
        sf._score_fused_experts_chunked(
            ex_mod=ex_mod, x_sorted=x_s, wts_sorted=w_s, tok_sorted=tok_s, exp_sorted=exp_s,
            row_sorted=row_s, dom_sorted=dom_s, vm_sorted=vm_s, counts=cnts, offs=offs, g_flat=gf,
            W_gu_clean=ex_mod.gate_up_proj.data, W_dn_clean=ex_mod.down_proj.data,
            specs=specs, ref_spec=specs[-1], gu_uid="gu", dn_uid="dn",
            gu_wq_by_sp=gu_wq, dn_wq_by_sp=dn_wq,
            n_experts=E, n_probes=P, bs_cur=1, domains=["d0"], ls="0", B=1, c_slice=slice(0, 1),
            eff_exp_accum="incoherent", a_unit_by_spec=a_u, exp_signed_coh={"gate_up": {}, "down": {}},
            exp_incoh_dom_acc=inc, cnt_acc=None, e_dn_acc=None, e_gu_acc=None, w_dn_col_e=None,
            a_shrink_by_uid=a_sh, chunk_size=chunk_size, x_flat_unindexed=True,
            gu_seed=(None if gu_wq is not None else gu_seed),
            dn_seed=(None if dn_wq is not None else dn_seed),
            rot_in_max=16,
        )
        return a_u, inc, a_sh

    def _assert_bit_exact(got, ref, specs: list[str]):
        for sp in specs:
            for k in ("gu", "dn"):
                assert np.array_equal(got[0][sp][k], ref[0][sp][k])
        for k in ("gu", "dn"):
            assert np.array_equal(got[2][k], ref[2][k])
        for kind in ("gate_up", "down"):
            assert np.array_equal(got[1][kind]["d0"]["0"], ref[1][kind]["d0"]["0"])

    # (a) Small E < b: E=28, chunk=24, b=32 (multi-spec) -> stand-in batch is [28] (not [24, 4]), scoring runs [0:24] + [24:28]
    specs_multi = ["fq2_eq", "fq3_eq"]
    ex_28, pk_28 = _build_case(28)
    _reset_spies()
    gu_wq_28, dn_wq_28 = _precompute_ref(ex_28, specs_multi, 101, 202)
    assert scale_be[N_GU] == [28, 28] and scale_be[N_DN] == [28, 28]  # 2 specs share 1 block of 28
    ref_28 = _run_score(ex_28, pk_28, 28, 24, specs_multi, 101, 202, gu_wq=gu_wq_28, dn_wq=dn_wq_28)
    _reset_spies(lifecycle=True)
    got_28 = _run_score(ex_28, pk_28, 28, 24, specs_multi, 101, 202)
    assert chunk_spans == [(0, 24), (0, 24), (24, 28), (24, 28)]
    assert scale_be[N_GU] == [28, 28] and scale_be[N_DN] == [28, 28]
    assert seeds_seen[N_GU] == [101] and seeds_seen[N_DN] == [202]
    assert overlap_alive == []
    assert all(r() is None for refs in prev_block_refs.values() for r in refs)
    _assert_bit_exact(got_28, ref_28, specs_multi)

    # (b) Very small E=4, chunk=3: b=32 -> [4] with scoring [0:3]+[3:4]; FITQ_STANDIN_EXPERT_BATCH=3 -> [3, 1] (+3*31 seed)
    specs_1 = ["fq3_eq"]
    ex_4, pk_4 = _build_case(4)
    _reset_spies()
    gu_wq_4, dn_wq_4 = _precompute_ref(ex_4, specs_1, 301, 401)
    ref_4 = _run_score(ex_4, pk_4, 4, 3, specs_1, 301, 401, gu_wq=gu_wq_4, dn_wq=dn_wq_4)
    _reset_spies(lifecycle=True)
    got_4 = _run_score(ex_4, pk_4, 4, 3, specs_1, 301, 401)
    assert chunk_spans == [(0, 3), (0, 3), (3, 4), (3, 4)]
    assert scale_be[N_GU] == [4] and scale_be[N_DN] == [4]
    assert overlap_alive == []
    _assert_bit_exact(got_4, ref_4, specs_1)

    with monkeypatch.context() as mp:
        mp.setenv("FITQ_STANDIN_EXPERT_BATCH", "3")
        _reset_spies()
        gu_wq_4b, dn_wq_4b = _precompute_ref(ex_4, specs_1, 301, 401)
        assert scale_be[N_GU] == [3, 1] and scale_be[N_DN] == [3, 1]
        ref_4b = _run_score(ex_4, pk_4, 4, 3, specs_1, 301, 401, gu_wq=gu_wq_4b, dn_wq=dn_wq_4b)
        _reset_spies(lifecycle=True)
        got_4b = _run_score(ex_4, pk_4, 4, 3, specs_1, 301, 401)
        assert chunk_spans == [(0, 3), (0, 3), (3, 4), (3, 4)]
        assert scale_be[N_GU] == [3, 1] and scale_be[N_DN] == [3, 1]
        assert seeds_seen[N_GU] == [301, 301 + 3 * 31] and seeds_seen[N_DN] == [401, 401 + 3 * 31]
        assert overlap_alive == []
        _assert_bit_exact(got_4b, ref_4b, specs_1)

    # (c) Standard unaligned E=70 with chunk=19, 24, 32, 48 -> exact [32, 32, 6] while scoring stays bounded
    ex_70, pk_70 = _build_case(70)
    _reset_spies()
    gu_wq_70, dn_wq_70 = _precompute_ref(ex_70, specs_1, 101, 202)
    assert scale_be[N_GU] == [32, 32, 6] and scale_be[N_DN] == [32, 32, 6]
    ref_70 = _run_score(ex_70, pk_70, 70, 48, specs_1, 101, 202, gu_wq=gu_wq_70, dn_wq=dn_wq_70)
    for chk in (19, 24, 32, 48):
        _reset_spies(lifecycle=True)
        got_70 = _run_score(ex_70, pk_70, 70, chk, specs_1, 101, 202)
        want_spans = [(c0, min(70, c0 + chk)) for c0 in range(0, 70, chk) for _ in range(2)]
        assert chunk_spans == want_spans
        assert scale_be[N_GU] == [32, 32, 6] and scale_be[N_DN] == [32, 32, 6]
        assert seeds_seen[N_GU] == [101, 101 + 32 * 31, 101 + 64 * 31]
        assert seeds_seen[N_DN] == [202, 202 + 32 * 31, 202 + 64 * 31]
        assert overlap_alive == [], f"held >1 stand-in block simultaneously for chunk={chk}: {overlap_alive}"
        assert all(r() is None for refs in prev_block_refs.values() for r in refs)
        _assert_bit_exact(got_70, ref_70, specs_1)

    ex_256, pk_256 = _build_case(256)
    _reset_spies()
    gu_wq_256, dn_wq_256 = _precompute_ref(ex_256, specs_1, 101, 202)
    ref_256 = _run_score(ex_256, pk_256, 256, 24, specs_1, 101, 202, gu_wq=gu_wq_256, dn_wq=dn_wq_256)
    _reset_spies(lifecycle=True)
    got_256 = _run_score(ex_256, pk_256, 256, 24, specs_1, 101, 202)
    assert chunk_spans == [(c0, min(256, c0 + 24)) for c0 in range(0, 256, 24) for _ in range(2)]
    assert scale_be[N_GU] == [32] * 8 and scale_be[N_DN] == [32] * 8
    assert overlap_alive == [] and all(r() is None for refs in prev_block_refs.values() for r in refs)
    _assert_bit_exact(got_256, ref_256, specs_1)

    # (d) Unequal GU vs DN batch clamps: b_gu=13, b_dn=27 on E=40 with chunk=19 and chunk=48
    with monkeypatch.context() as mp:
        mp.setattr(pm, "_resolve_standin_expert_batch", lambda N, K, eb, d: min(int(eb), 13 if int(N) == N_GU else 27))
        ex_40, pk_40 = _build_case(40)
        _reset_spies()
        gu_wq_40, dn_wq_40 = _precompute_ref(ex_40, specs_1, 501, 601)
        assert scale_be[N_GU] == [13, 13, 13, 1] and scale_be[N_DN] == [27, 13]
        ref_40 = _run_score(ex_40, pk_40, 40, 19, specs_1, 501, 601, gu_wq=gu_wq_40, dn_wq=dn_wq_40)
        for chk in (19, 48):
            _reset_spies(lifecycle=True)
            got_40 = _run_score(ex_40, pk_40, 40, chk, specs_1, 501, 601)
            want_spans = [(c0, min(40, c0 + chk)) for c0 in range(0, 40, chk) for _ in range(2)]
            assert chunk_spans == want_spans
            assert scale_be[N_GU] == [13, 13, 13, 1] and scale_be[N_DN] == [27, 13]
            assert seeds_seen[N_GU] == [501 + k * 13 * 31 for k in range(4)]
            assert seeds_seen[N_DN] == [601, 601 + 27 * 31]
            assert overlap_alive == [], f"unequal-batch block overlap for chunk={chk}: {overlap_alive}"
            assert all(r() is None for refs in prev_block_refs.values() for r in refs)
            _assert_bit_exact(got_40, ref_40, specs_1)

    # (e) Skipped empty scoring chunks & inactive overlapped blocks never materialize unused blocks; trailing cache released
    ex_gap, pk_gap = _build_case(70, active_experts=list(range(0, 24)) + list(range(64, 70)))
    _reset_spies()
    gu_wq_gap, dn_wq_gap = _precompute_ref(ex_gap, specs_1, 101, 202)
    ref_gap = _run_score(ex_gap, pk_gap, 70, 24, specs_1, 101, 202, gu_wq=gu_wq_gap, dn_wq=dn_wq_gap)
    for chk in (24, 48):
        _reset_spies(lifecycle=True)
        got_gap = _run_score(ex_gap, pk_gap, 70, chk, specs_1, 101, 202)
        assert scale_be[N_GU] == [32, 6] and scale_be[N_DN] == [32, 6]  # middle block [32:64] never materialized!
        assert seeds_seen[N_GU] == [101, 101 + 64 * 31] and seeds_seen[N_DN] == [202, 202 + 64 * 31]
        assert overlap_alive == []
        assert all(r() is None for refs in prev_block_refs.values() for r in refs)
        _assert_bit_exact(got_gap, ref_gap, specs_1)

    # Partial-block trailing skip: active [0:16] on E=70 leaves block 0 cached during loop, released on function exit
    ex_head, pk_head = _build_case(70, active_experts=list(range(0, 16)))
    _reset_spies(lifecycle=True)
    _run_score(ex_head, pk_head, 70, 16, specs_1, 101, 202)
    assert scale_be[N_GU] == [32] and scale_be[N_DN] == [32]
    assert all(r() is None for refs in prev_block_refs.values() for r in refs)

    # (f) Planted-fault control: raw unaligned chunk quantization (19/24/48 on E=70) diverges from [32, 32, 6]
    pair_1 = [pm.PROBE_SPECS_20["fq3_eq"]]
    for bad_chk, bad_want in ((19, [19, 19, 19, 13]), (24, [24, 24, 22]), (48, [32, 16, 22])):
        _reset_spies()
        for c0 in range(0, 70, bad_chk):
            pm._expert_weights(
                ex_70.gate_up_proj.data[c0 : min(70, c0 + bad_chk)], pair_1,
                seed=101 + c0 * 31, rot_out=True, rot_in_max=16, expert_batch=32, compute_dev=dev,
            )
        assert scale_be[N_GU] == bad_want and scale_be[N_GU] != [32, 32, 6]

    # (g) Changing-availability regressions: preserve resolved per-side block step when safe, fail explicitly
    # instead of silently splitting 13 -> 12+1 when free memory drops below the resolved block size.
    ex_dyn, pk_dyn = _build_case(40)
    with monkeypatch.context() as mp:
        mp.setattr(pm, "_resolve_standin_expert_batch", lambda N, K, eb, d: min(int(eb), 13 if int(N) == N_GU else 27))
        _reset_spies()
        gu_wq_dyn, dn_wq_dyn = _precompute_ref(ex_dyn, specs_1, 701, 801)
        ref_dyn = _run_score(ex_dyn, pk_dyn, 40, 19, specs_1, 701, 801, gu_wq=gu_wq_dyn, dn_wq=dn_wq_dyn)

        # g1: Fatal drop 13 -> 12 after block 0 (before block 1) refuses silent [12, 1] split with RuntimeError
        gu_calls = [0]

        def _drop_after_b0(N, K, eb, d):
            if int(N) == N_GU:
                gu_calls[0] += 1
                cap = 13 if gu_calls[0] <= 2 else 12  # call 1: __init__, call 2: block 0, call 3: block 1
                return min(int(eb), cap)
            return min(int(eb), 27)

        mp.setattr(pm, "_resolve_standin_expert_batch", _drop_after_b0)
        _reset_spies(lifecycle=True)
        with pytest.raises(RuntimeError, match="stand-in batch shrank from 13 to 12"):
            _run_score(ex_dyn, pk_dyn, 40, 19, specs_1, 701, 801)
        assert scale_be[N_GU] == [13]  # block 1 never silently ran [12, 1]

        # g2: Fatal drop 13 -> 12 right after __init__ (before block 0, e.g. after outs/chunk alloc) refuses immediately
        gu_calls[0] = 0

        def _drop_before_b0(N, K, eb, d):
            if int(N) == N_GU:
                gu_calls[0] += 1
                return min(int(eb), 13 if gu_calls[0] == 1 else 12)
            return min(int(eb), 27)

        mp.setattr(pm, "_resolve_standin_expert_batch", _drop_before_b0)
        _reset_spies(lifecycle=True)
        with pytest.raises(RuntimeError, match="stand-in batch shrank from 13 to 12"):
            _run_score(ex_dyn, pk_dyn, 40, 19, specs_1, 701, 801)
        assert scale_be[N_GU] == []

        # g3: Non-fatal dip 13 -> 12 before trailing tail block [39:40] (len=1 <= 12) preserves exact [13,13,13,1]
        gu_calls[0] = 0

        def _drop_on_tail(N, K, eb, d):
            if int(N) == N_GU:
                gu_calls[0] += 1
                return min(int(eb), 13 if gu_calls[0] <= 4 else 12)  # init + blocks 0,1,2 -> 13; tail block 3 -> 12
            return min(int(eb), 27)

        mp.setattr(pm, "_resolve_standin_expert_batch", _drop_on_tail)
        _reset_spies(lifecycle=True)
        got_tail = _run_score(ex_dyn, pk_dyn, 40, 19, specs_1, 701, 801)
        assert scale_be[N_GU] == [13, 13, 13, 1] and scale_be[N_DN] == [27, 13]
        assert overlap_alive == [] and all(r() is None for refs in prev_block_refs.values() for r in refs)
        _assert_bit_exact(got_tail, ref_dyn, specs_1)

        # g4: Non-fatal headroom dip 20 -> 14 when FITQ_STANDIN_EXPERT_BATCH=13 preserves exact [13,13,13,1] 0-bit
        mp.setenv("FITQ_STANDIN_EXPERT_BATCH", "13")
        _reset_spies()
        mp.setattr(pm, "_resolve_standin_expert_batch", lambda N, K, eb, d: min(int(eb), 13))
        gu_wq_13, dn_wq_13 = _precompute_ref(ex_dyn, specs_1, 701, 801)
        ref_13 = _run_score(ex_dyn, pk_dyn, 40, 19, specs_1, 701, 801, gu_wq=gu_wq_13, dn_wq=dn_wq_13)
        headroom_calls = [0]

        def _dip_above_env(N, K, eb, d):
            headroom_calls[0] += 1
            env_cap = pm._parse_standin_expert_batch_env() or int(eb)
            avail_cap = 20 if headroom_calls[0] <= 3 else 14
            return min(int(eb), env_cap, avail_cap)

        mp.setattr(pm, "_resolve_standin_expert_batch", _dip_above_env)
        _reset_spies(lifecycle=True)
        got_13 = _run_score(ex_dyn, pk_dyn, 40, 19, specs_1, 701, 801)
        assert scale_be[N_GU] == [13, 13, 13, 1] and scale_be[N_DN] == [13, 13, 13, 1]
        assert overlap_alive == [] and all(r() is None for refs in prev_block_refs.values() for r in refs)
        _assert_bit_exact(got_13, ref_13, specs_1)
        mp.delenv("FITQ_STANDIN_EXPERT_BATCH", raising=False)

        # g5: Backward-compat control: default strict_batch=False still auto-clamps [12, 1] for non-cursor callers
        mp.setattr(pm, "_resolve_standin_expert_batch", lambda N, K, eb, d: min(int(eb), 12))
        _reset_spies()
        pm._expert_weights(
            ex_dyn.gate_up_proj.data[:13], pair_1, seed=701, rot_out=True, rot_in_max=16, expert_batch=13, compute_dev=dev,
        )
        assert scale_be[N_GU] == [12, 1]
        _reset_spies()
        with pytest.raises(RuntimeError, match="stand-in batch shrank from 13 to 12"):
            pm._expert_weights(
                ex_dyn.gate_up_proj.data[:13], pair_1, seed=701, rot_out=True, rot_in_max=16,
                expert_batch=13, compute_dev=dev, strict_batch=True,
            )
        assert scale_be[N_GU] == []


# ---------------------------------------------------------------------------------------------------- 3. Allocator hygiene
def test_alloc_conf_key_parser():
    assert compat._alloc_conf_has_key("per_process_memory_fraction", {}) is False
    assert compat._alloc_conf_has_key(
        "per_process_memory_fraction", {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    ) is False
    assert compat._alloc_conf_has_key(
        "per_process_memory_fraction", {"PYTORCH_ALLOC_CONF": "garbage_collection_threshold:0.7"},
    ) is False
    assert compat._alloc_conf_has_key(
        "per_process_memory_fraction", {"PYTORCH_ALLOC_CONF": "per_process_memory_fraction:0.8"},
    ) is True
    assert compat._alloc_conf_has_key(
        "per_process_memory_fraction",
        {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,per_process_memory_fraction:0.5"},
    ) is True
    assert compat._alloc_conf_has_key(
        "per_process_memory_fraction", {"PYTORCH_ALLOC_CONF": "cuda:per_process_memory_fraction:0.6"},
    ) is True
    assert compat._alloc_conf_has_key(
        "per_process_memory_fraction", {"PYTORCH_ALLOC_CONF": "per_process_memory_fraction=0.6"},
    ) is True
    assert compat._alloc_conf_has_key(
        "per_process_memory_fraction", {"PYTORCH_ALLOC_CONF": "per_process_memory_fraction"},
    ) is False


def test_configure_unified_cuda_allocator_precedence_and_tap_chunk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Unified-memory allocator helper applies safe stage defaults, respects user overrides, skips discrete, and keeps tap_chunk healthy."""
    for env in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "FITQ_UNIFIED_CUDA_MEM_FRACTION"):
        monkeypatch.delenv(env, raising=False)
    gb10_total = int(121.7 * _GIB)

    # 1. Unified memory (GB10), fisher_sens default -> 0.55 + one crisp log line; second call is an idempotent no-op
    st = _install_fake_cuda(monkeypatch, name="NVIDIA GB10", integrated=True, total_bytes=gb10_total)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logs: list[str] = []
    got = compat.configure_unified_cuda_allocator("cuda:0", stage="fisher_sens", log_fn=logs.append)
    assert got == pytest.approx(0.55)
    assert len(st["set_calls"]) == 1 and st["set_calls"][0][0] == pytest.approx(0.55)
    assert len(logs) == 1 and "\n" not in logs[0]
    assert "cap=0.55" in logs[0] and "default:fisher_sens" in logs[0]
    assert "PYTORCH_ALLOC_CONF=per_process_memory_fraction" in logs[0]
    assert "FITQ_UNIFIED_CUDA_MEM_FRACTION" in logs[0]
    # Idempotent: already-capped runtime fraction is never overridden or double-logged
    assert compat.configure_unified_cuda_allocator("cuda:0", stage="convert", log_fn=logs.append) is None
    assert len(st["set_calls"]) == 1 and len(logs) == 1

    # 2. Explicit PYTORCH_ALLOC_CONF or PYTORCH_CUDA_ALLOC_CONF per_process_memory_fraction is NEVER overridden
    for var, val in (
        ("PYTORCH_ALLOC_CONF", "per_process_memory_fraction:0.8"),
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,per_process_memory_fraction:0.5"),
    ):
        monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
        monkeypatch.setenv(var, val)
        st_u = _install_fake_cuda(monkeypatch, name="NVIDIA GB10", integrated=True, total_bytes=gb10_total)
        u_logs: list[str] = []
        assert compat.configure_unified_cuda_allocator("cuda:0", stage="fisher_sens", log_fn=u_logs.append) is None
        assert st_u["set_calls"] == [] and u_logs == []

    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)

    # 3. FITQ_UNIFIED_CUDA_MEM_FRACTION=off disables; explicit float overrides; invalid value raises ValueError
    st_off = _install_fake_cuda(monkeypatch, name="NVIDIA GB10", integrated=True, total_bytes=gb10_total)
    monkeypatch.setenv("FITQ_UNIFIED_CUDA_MEM_FRACTION", "off")
    assert compat.configure_unified_cuda_allocator("cuda:0", stage="fisher_sens") is None
    assert st_off["set_calls"] == []

    monkeypatch.setenv("FITQ_UNIFIED_CUDA_MEM_FRACTION", "0.62")
    ov_logs: list[str] = []
    assert compat.configure_unified_cuda_allocator("cuda:0", stage="fisher_sens", log_fn=ov_logs.append) == pytest.approx(0.62)
    assert len(ov_logs) == 1 and "FITQ_UNIFIED_CUDA_MEM_FRACTION" in ov_logs[0]

    for bad in ("1.5", "-0.1", "0.0", "bogus", "nan", "inf"):
        monkeypatch.setenv("FITQ_UNIFIED_CUDA_MEM_FRACTION", bad)
        _install_fake_cuda(monkeypatch, name="NVIDIA GB10", integrated=True, total_bytes=gb10_total)
        with pytest.raises(ValueError, match="FITQ_UNIFIED_CUDA_MEM_FRACTION"):
            compat.configure_unified_cuda_allocator("cuda:0", stage="fisher_sens")
    monkeypatch.delenv("FITQ_UNIFIED_CUDA_MEM_FRACTION", raising=False)

    # 4. Unknown runtime fraction (missing getter or throwing getter + working setter):
    # automatic mode MUST skip setting (never overwrite an unknown caller cap), while explicit env override applies!
    for mode in ("missing_getter", "throwing_getter"):
        st_unk = _install_fake_cuda(monkeypatch, name="NVIDIA GB10", integrated=True, total_bytes=gb10_total)
        if mode == "missing_getter":
            delattr(compat.torch.cuda, "get_per_process_memory_fraction")
        else:
            def _boom(_d=None):
                raise RuntimeError("getter unavailable")
            compat.torch.cuda.get_per_process_memory_fraction = _boom

        monkeypatch.delenv("FITQ_UNIFIED_CUDA_MEM_FRACTION", raising=False)
        unk_logs: list[str] = []
        assert compat.configure_unified_cuda_allocator("cuda:0", stage="fisher_sens", log_fn=unk_logs.append) is None
        assert st_unk["set_calls"] == [], f"{mode} must not call setter in automatic mode"
        assert len(unk_logs) == 1 and "\n" not in unk_logs[0]
        assert "skipping automatic CUDA allocator cap" in unk_logs[0]

        # Explicit FITQ_UNIFIED_CUDA_MEM_FRACTION still applies cleanly even when getter is unavailable/throwing
        monkeypatch.setenv("FITQ_UNIFIED_CUDA_MEM_FRACTION", "0.60")
        exp_logs: list[str] = []
        assert compat.configure_unified_cuda_allocator("cuda:0", stage="fisher_sens", log_fn=exp_logs.append) == pytest.approx(0.60)
        assert len(st_unk["set_calls"]) == 1 and st_unk["set_calls"][0][0] == pytest.approx(0.60)
        assert len(exp_logs) == 1 and "FITQ_UNIFIED_CUDA_MEM_FRACTION" in exp_logs[0]
        monkeypatch.delenv("FITQ_UNIFIED_CUDA_MEM_FRACTION", raising=False)

    # 5. Discrete GPU and CPU are complete no-ops
    st_disc = _install_fake_cuda(monkeypatch, name="NVIDIA GeForce RTX 5090", integrated=False, total_bytes=32 * _GIB)
    disc_logs: list[str] = []
    assert compat.configure_unified_cuda_allocator("cuda:0", stage="fisher_sens", log_fn=disc_logs.append) is None
    assert compat.configure_unified_cuda_allocator("cpu", stage="fisher_sens", log_fn=disc_logs.append) is None
    assert st_disc["set_calls"] == [] and disc_logs == []

    # 5. Convert default (0.70 on 121.7 GiB GB10 -> 85.2 GiB) does NOT over-cap --tap-chunk (regression guard vs 0.50 -> 8)
    _install_fake_cuda(monkeypatch, name="NVIDIA GB10", integrated=True, total_bytes=gb10_total)
    conv_logs: list[str] = []
    assert compat.configure_unified_cuda_allocator("cuda:0", stage="convert", log_fn=conv_logs.append) == pytest.approx(0.70)
    _, capped_total = compat.mem_get_info("cuda:0")
    assert capped_total == int(gb10_total * 0.70)

    for tag, d_moe, i_moe, want_tc in (
        ("compact", 2048, 512, 64),
        ("dsv41", 5120, 2048, 32),
        ("huge422b", 6144, 3584, 16),
    ):
        mdir = tmp_path / f"cfg_{tag}"
        mdir.mkdir()
        (mdir / "config.json").write_text(
            json.dumps({"text_config": {"hidden_size": d_moe, "moe_intermediate_size": i_moe}}),
            encoding="utf-8",
        )
        st_m = types.SimpleNamespace(moe=True, arch={"text_config": "text_config"})
        argv_def = ["--model", str(mdir), "--bits", "4", "--out", str(tmp_path / f"out_{tag}")]
        a_cap = cli_args.parser().parse_args(argv_def)
        a_cap.expert_chunk = 16
        driver._resolve_default_tap_chunk(a_cap, st_m, argv_def, total_vram_bytes=capped_total)
        assert a_cap.tap_chunk == want_tc, (tag, capped_total / _GIB, a_cap.tap_chunk)

    # Planted-fault comparison: an overly aggressive 0.50 fraction (60.8 GiB) WOULD collapse huge422b tap_chunk to 8
    a_half = cli_args.parser().parse_args(["--model", str(tmp_path / "cfg_huge422b"), "--bits", "4", "--out", str(tmp_path / "o_half")])
    a_half.expert_chunk = 16
    driver._resolve_default_tap_chunk(
        a_half, types.SimpleNamespace(moe=True, arch={"text_config": "text_config"}),
        ["--model", str(tmp_path / "cfg_huge422b"), "--bits", "4", "--out", str(tmp_path / "o_half")],
        total_vram_bytes=int(gb10_total * 0.50),
    )
    assert a_half.tap_chunk == 8
    compat.clear_unified_memory_cache()


def test_release_unified_cuda_cache_and_free_cuda_mem_on_unified_vs_discrete(monkeypatch: pytest.MonkeyPatch):
    """Unified-memory devices always flush cached CUDA blocks before host allocations; discrete keeps min_free_gib skip."""
    gb10_total = int(121.7 * _GIB)

    # Unified memory: release_unified_cuda_cache calls empty_cache; free_cuda_mem ignores min_free_gib skip
    st_uni = _install_fake_cuda(monkeypatch, name="NVIDIA GB10", integrated=True, total_bytes=gb10_total)
    assert compat.release_unified_cuda_cache("cuda:0") is True
    assert st_uni["empty_cache_calls"] == 1
    assert compat.release_unified_cuda_cache("cpu") is False
    assert st_uni["empty_cache_calls"] == 1

    runner_empty = [0]
    monkeypatch.setattr(runner, "free_vram_bytes", lambda _d: 64 * _GIB)
    monkeypatch.setattr(runner, "release_pinned_host_cache", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: runner_empty.__setitem__(0, runner_empty[0] + 1))
    runner.free_cuda_mem(torch.device("cuda:0"), min_free_gib=16.0, collect_gc=False)
    assert runner_empty[0] == 1

    # Discrete GPU: release_unified_cuda_cache is a no-op; free_cuda_mem preserves min_free_gib skip
    st_disc = _install_fake_cuda(monkeypatch, name="NVIDIA GeForce RTX 5090", integrated=False, total_bytes=32 * _GIB)
    assert compat.release_unified_cuda_cache("cuda:0") is False
    assert st_disc["empty_cache_calls"] == 0
    runner_empty[0] = 0
    runner.free_cuda_mem(torch.device("cuda:0"), min_free_gib=16.0, collect_gc=False)
    assert runner_empty[0] == 0
    compat.clear_unified_memory_cache()
