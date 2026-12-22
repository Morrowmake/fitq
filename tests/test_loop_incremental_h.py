# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for:
  1. Online per-pass looped ExpertTap FP64 Hessian accumulation (< 1e-7 FP64 & 0-bit exact .fitq output,
     crash-resume idempotency, immediate spill drop, and planted-fault RED controls).
  2. Auto-/dev/shm routing for 2-parity hidden-state streams (headroom gating, placement resume,
     fallbacks, and pre-assembly + atexit cleanup).
  3. Upfront --low-disk-resumeoff pre-flight disk advisory before Layer 0.
"""
from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from fitq.convert.assembly import (
    SHM_STREAMS_PREFIX,
    _reclaim_pre_assembly_scratch,
    cleanup_auto_shm_streams,
    preflight_disk_advisory,
    resolve_auto_stream_roots,
)
from fitq.convert.capture import (
    ExpertTap,
    SpilledCalls,
    accumulate_loop_etap,
    drop_spill,
    load_loop_etap_chunk,
    pack_sym_f64,
    spill_dir,
    unpack_sym_f64,
)
from fitq.convert.layer import LayerCtx, plan_expert_tap_chunks, round_experts
from fitq.convert.runtime.workers import PLACEMENT, Stream, check_placement
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import Rotations
from fitq.format.writer import write as fitq_write
from tests._enc_guard import needs_trellis_encoder


def _make_synth_experts(E: int = 8, D: int = 64, I: int = 32, device: str = "cpu", seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    gu = (torch.randn(E, 2 * I, D, generator=g) * 0.05).to(device=device, dtype=torch.bfloat16)
    dn = (torch.randn(E, D, I, generator=g) * 0.05).to(device=device, dtype=torch.bfloat16)
    return types.SimpleNamespace(
        num_experts=E,
        gate_up_proj=gu,
        down_proj=dn,
        act_fn=nn.SiLU(),
        _experts_gated=True,
    )


def _make_pass_calls(n_passes: int, calls_per_pass: int, T: int, D: int, E: int, K: int, *, weighted: bool = False):
    g = torch.Generator().manual_seed(19)
    passes = []
    for _p in range(n_passes):
        p_calls = []
        for _c in range(calls_per_pass):
            x = torch.randn(T, D, generator=g, dtype=torch.bfloat16)
            logits = torch.randn(T, E, generator=g, dtype=torch.float32)
            vals, idx = torch.topk(logits, K, dim=-1)
            wts = torch.softmax(vals, dim=-1).to(torch.bfloat16)
            if weighted:
                pw = (torch.rand(T, generator=g, dtype=torch.float32) + 0.1)
                p_calls.append((x, idx.to(torch.int32), wts, pw))
            else:
                p_calls.append((x, idx.to(torch.int32), wts))
        passes.append(p_calls)
    return passes


def test_pack_unpack_sym_f64_roundtrip():
    g = torch.Generator().manual_seed(3)
    a = torch.randn(4, 16, 16, generator=g, dtype=torch.float64)
    raw = a @ a.transpose(-2, -1)
    sym = 0.5 * (raw + raw.transpose(-2, -1))
    packed = pack_sym_f64(sym)
    assert packed.shape == (4, 16 * 17 // 2)
    unpacked = unpack_sym_f64(packed, 16)
    assert torch.equal(unpacked, sym)
    # 2D matrix (Hall)
    sym2 = sym[0]
    assert torch.equal(unpack_sym_f64(pack_sym_f64(sym2), 16), sym2)


@pytest.mark.parametrize("weighted", [False, True])
def test_online_loop_etap_matches_raw_calls_and_idempotent_with_planted_faults(tmp_path: Path, weighted: bool):
    """Online per-pass FP64 ExpertTap accumulation matches raw concatenated calls (< 1e-7 FP64),
    is crash-resume idempotent, drops raw spills immediately, and refuses corrupted sig/apps/experts."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E, D, I, K = 8, 64, 32, 2
    ex = _make_synth_experts(E=E, D=D, I=I, device=dev)
    passes = _make_pass_calls(n_passes=3, calls_per_pass=3, T=24, D=D, E=E, K=K, weighted=weighted)
    all_calls = [c for p in passes for c in p]

    # Reference: single ExpertTap over all 3 passes concatenated
    ref_tap = ExpertTap(ex, list(range(E)), device=dev)
    for ci, call in enumerate(all_calls):
        x, idx, w = call[0].to(dev), call[1].to(dev).long(), call[2].to(dev)
        pw = call[3].to(dev) if len(call) > 3 else None
        ref_tap.feed(x, idx, w, pw, call_idx=ci)
    ref = ref_tap.result()

    # Online incremental passes 0 and 1 (with SpilledCalls dropped immediately after each pass)
    capd = tmp_path / "capture"
    capd.mkdir()
    etap_dir = tmp_path / "loop" / "L002.etap"
    tap_plans = [(0, [0, 1, 2, 3], ["e0000"]), (4, [4, 5, 6, 7], ["e0004"])]
    sig = "sig_test_loop_etap"

    for p_idx, app_idx, prev_apps in ((0, 2, []), (1, 6, [2])):
        sdir = spill_dir(capd, "L002")
        sp = SpilledCalls(sdir)
        for c in passes[p_idx]:
            sp.append(c)
        sp.flush()
        assert list(capd.glob("L002.spill.*")), "expected spill dir before online accumulation"
        nbytes = accumulate_loop_etap(
            ex, sp, etap_dir, tap_plans, device=dev, sig=sig, prev_apps=prev_apps, app_idx=app_idx,
        )
        assert nbytes > 0
        # Immediately drop raw activations after pass accumulation
        drop_spill(capd, "L002")
        assert not list(capd.glob("L002.spill.*")), "raw spill dir must be dropped immediately after online ExpertTap"

    # Crash-resume idempotency: re-running Pass 1 (app 6) skips cleanly without double-counting
    accumulate_loop_etap(ex, passes[1], etap_dir, tap_plans, device=dev, sig=sig, prev_apps=[2], app_idx=6)

    # Final pass (Pass 2, app 10): load prior chunks and feed ONLY Pass 2's calls
    cached_hall = None
    got_R, got_Rd, got_Ad, got_gbar, got_n = [], [], [], [], []
    for c0, es_tap, _ in tap_plans:
        chunk_st, hall_st = load_loop_etap_chunk(
            etap_dir, c0, es_tap, need_hall=(cached_hall is None), sig=sig, expect_apps=[2, 6],
        )
        tap = ExpertTap(ex, es_tap, cached_hall=cached_hall, device=dev)
        tap.load_state(chunk_st, hall_state=hall_st)
        for ci, call in enumerate(passes[2]):
            x, idx, w = call[0].to(dev), call[1].to(dev).long(), call[2].to(dev)
            pw = call[3].to(dev) if len(call) > 3 else None
            tap.feed(x, idx, w, pw, call_idx=ci)
        res = tap.result()
        if cached_hall is None:
            cached_hall = res["Hall"]
        got_R.append(res["R"])
        got_Rd.append(res["Rd"])
        got_Ad.append(res["Ad"])
        got_gbar.append(res["gbar"])
        got_n.append(res["n"])

    assert (cached_hall - ref["Hall"]).abs().max().item() < 1e-7
    assert (torch.cat(got_R, 0) - ref["R"]).abs().max().item() < 1e-7
    assert (torch.cat(got_Rd, 0) - ref["Rd"]).abs().max().item() < 1e-7
    assert (torch.cat(got_Ad, 0) - ref["Ad"]).abs().max().item() < 1e-7
    assert (torch.cat(got_gbar, 0) - ref["gbar"]).abs().max().item() < 1e-7
    assert torch.equal(torch.cat(got_n, 0), ref["n"])

    # Planted-fault RED controls: mismatched sig, mismatched apps, and corrupted experts MUST fail loudly
    with pytest.raises(RuntimeError, match="signature mismatch"):
        load_loop_etap_chunk(etap_dir, 0, [0, 1, 2, 3], need_hall=True, sig="wrong_sig", expect_apps=[2, 6])
    with pytest.raises(RuntimeError, match="apps"):
        load_loop_etap_chunk(etap_dir, 0, [0, 1, 2, 3], need_hall=True, sig=sig, expect_apps=[2])
    with pytest.raises(RuntimeError, match="experts mismatch"):
        load_loop_etap_chunk(etap_dir, 0, [3, 2, 1, 0], need_hall=True, sig=sig, expect_apps=[2, 6])
    # Planted-fault: perturbing a single element in t0000.pt must change Hall/R output
    bad_p = etap_dir / "t0000.pt"
    bad_obj = torch.load(bad_p, weights_only=False)
    bad_obj["R"] = bad_obj["R"] + 10.0
    torch.save(bad_obj, bad_p)
    c_bad, h_bad = load_loop_etap_chunk(etap_dir, 0, [0, 1, 2, 3], need_hall=True, sig=sig, expect_apps=[2, 6])
    t_bad = ExpertTap(ex, [0, 1, 2, 3], device=dev)
    t_bad.load_state(c_bad, hall_state=h_bad)
    for ci, call in enumerate(passes[2]):
        x, idx, w = call[0].to(dev), call[1].to(dev).long(), call[2].to(dev)
        pw = call[3].to(dev) if len(call) > 3 else None
        t_bad.feed(x, idx, w, pw, call_idx=ci)
    assert (t_bad.result()["R"] - ref["R"][:4]).abs().max().item() > 1e-2


@needs_trellis_encoder
def test_loop_incremental_round_experts_zero_bit_exact_fitq(tmp_path: Path):
    """End-to-end round_experts + .fitq write produces 0-bit identical model.fitq SHA-256 vs raw-calls merge."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E, D, I, K = 8, 64, 32, 2
    ex = _make_synth_experts(E=E, D=D, I=I, device=dev, seed=11)
    passes = _make_pass_calls(n_passes=3, calls_per_pass=3, T=32, D=D, E=E, K=K, weighted=False)
    all_calls = [c for p in passes for c in p]

    choice = CodeChoice("fq4", None, None, "auto")
    ctx_ref = LayerCtx(
        choice=choice, rots=Rotations(0, dev, 64, 64), device=dev,
        twosided=False, dense_twosided=False, experts_twosided=False,
        expert_chunk=2, cover_N=32,
    )
    ctx_inc = LayerCtx(
        choice=choice, rots=Rotations(0, dev, 64, 64), device=dev,
        twosided=False, dense_twosided=False, experts_twosided=False,
        expert_chunk=2, cover_N=32,
    )

    recs_ref, stats_ref, _ = round_experts(
        ex, 2, "model.layers.2.", "L2", "", all_calls, None, ctx_ref, lambda _m: None, tap_chunk=4,
    )

    etap_dir = tmp_path / "loop" / "L002.etap"
    tap_plans = plan_expert_tap_chunks(E, 4, 2, ctx_inc, "model.layers.2.", "mlp.experts")
    sig = "sig_fitq_exact"
    accumulate_loop_etap(ex, passes[0], etap_dir, tap_plans, device=dev, sig=sig, prev_apps=[], app_idx=2)
    accumulate_loop_etap(ex, passes[1], etap_dir, tap_plans, device=dev, sig=sig, prev_apps=[2], app_idx=6)

    recs_inc, stats_inc, _ = round_experts(
        ex, 2, "model.layers.2.", "L2", "", passes[2], None, ctx_inc, lambda _m: None, tap_chunk=4,
        prior_etap=etap_dir, prior_etap_sig=sig, prior_etap_apps=[2, 6],
    )

    meta = {
        "snapshot": "2.0-dev",
        "partial": None,
        "names": {
            "layers": "model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
        "model": {"model_type": "synth_loop_moe"},
    }
    p_ref = tmp_path / "ref_ckpt"
    p_inc = tmp_path / "inc_ckpt"
    p_ref.mkdir()
    p_inc.mkdir()
    fitq_write(p_ref, recs_ref, meta=meta)
    fitq_write(p_inc, recs_inc, meta=meta)

    sha_ref = hashlib.sha256((p_ref / "model.safetensors").read_bytes()).hexdigest()
    sha_inc = hashlib.sha256((p_inc / "model.safetensors").read_bytes()).hexdigest()
    assert sha_inc == sha_ref, f"0-bit FITQ 2.0 parity broken: {sha_inc} != {sha_ref}"
    assert (p_inc / "fitq_manifest.json").read_bytes() == (p_ref / "fitq_manifest.json").read_bytes()
    assert set(stats_inc) == set(stats_ref)
    for k in stats_ref:
        assert stats_inc[k]["proxy"] == pytest.approx(stats_ref[k]["proxy"], abs=1e-7)
        assert stats_inc[k]["n"] == stats_ref[k]["n"]


def test_auto_shm_streams_selection_resume_fallback_and_cleanup(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("FITQ_SHM_STREAMS", raising=False)
    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    work = tmp_path / "work"
    tdir = tmp_path / "tdir"
    folder = tmp_path / "out"
    model_dir = tmp_path / "model"
    for d in (work, tdir, folder, model_dir):
        d.mkdir()
    est = 4 << 30  # 4 GiB per parity -> 8 GiB total

    # 1. Generous /dev/shm + RAM -> auto-routed to fake_shm/fitq-streams-<hash>
    logs: list[str] = []
    roots, shm_dir = resolve_auto_stream_roots(
        stream_dirs=None, tdir=tdir, work=work, sig="sig1", est_stream_bytes=est,
        keep_work=False, is_worker=False, resumed=False, log=logs.append,
        shm_root=fake_shm, shm_free_override=32 << 30, avail_ram_override=64 << 30,
    )
    assert shm_dir is not None and shm_dir.parent == fake_shm
    assert shm_dir.name.startswith(SHM_STREAMS_PREFIX)
    assert roots == {0: shm_dir, 1: shm_dir}
    assert any("auto-routing" in m for m in logs)

    # Write placement.json + dummy stream file, then verify worker & resumed lead reuse the exact shm dir
    check_placement(tdir, roots)
    (shm_dir / "base.h0.bin").write_bytes(b"\x00" * 1024)
    w_roots, w_shm = resolve_auto_stream_roots(
        stream_dirs=None, tdir=tdir, work=work, sig="sig1", est_stream_bytes=est,
        is_worker=True, shm_root=fake_shm, shm_free_override=1 << 30, avail_ram_override=1 << 30,
    )
    assert w_roots == roots and w_shm == shm_dir

    # Pre-assembly cleanup deletes both tdir/streams and the auto-shm dir via placement.json
    reclaimed = _reclaim_pre_assembly_scratch(
        work=work, tdir=tdir, capd=tdir / "capture", folder=folder, model_dir=model_dir,
        streams={}, keep_work=False, log=lambda _m: None,
    )
    assert reclaimed >= 1024
    assert not shm_dir.exists()

    # 2. Fallbacks: tight /dev/shm, tight RAM, keep_work=True, explicit --stream-dirs, existing disk stream
    tdir2 = tmp_path / "tdir2"
    tdir2.mkdir()
    # Tight /dev/shm (< 2*est + 8 GiB)
    r_small_shm, d_small_shm = resolve_auto_stream_roots(
        stream_dirs=None, tdir=tdir2, work=work, sig="sig2", est_stream_bytes=est,
        shm_root=fake_shm, shm_free_override=10 << 30, avail_ram_override=64 << 30,
    )
    assert d_small_shm is None and r_small_shm == {0: tdir2 / "streams", 1: tdir2 / "streams"}

    # Tight host RAM (< 2*est + 16 GiB)
    r_small_ram, d_small_ram = resolve_auto_stream_roots(
        stream_dirs=None, tdir=tdir2, work=work, sig="sig2", est_stream_bytes=est,
        shm_root=fake_shm, shm_free_override=64 << 30, avail_ram_override=20 << 30,
    )
    assert d_small_ram is None and r_small_ram == {0: tdir2 / "streams", 1: tdir2 / "streams"}

    # keep_work=True -> disk
    r_keep, d_keep = resolve_auto_stream_roots(
        stream_dirs=None, tdir=tdir2, work=work, sig="sig2", est_stream_bytes=est,
        keep_work=True, shm_root=fake_shm, shm_free_override=64 << 30, avail_ram_override=64 << 30,
    )
    assert d_keep is None and r_keep == {0: tdir2 / "streams", 1: tdir2 / "streams"}

    # Existing disk stream files (prior run without placement.json) -> resume from disk
    (tdir2 / "streams").mkdir(parents=True)
    (tdir2 / "streams" / "base.h0.bin").write_bytes(b"\x00" * 64)
    r_disk, d_disk = resolve_auto_stream_roots(
        stream_dirs=None, tdir=tdir2, work=work, sig="sig2", est_stream_bytes=est,
        shm_root=fake_shm, shm_free_override=64 << 30, avail_ram_override=64 << 30,
    )
    assert d_disk is None and r_disk == {0: tdir2 / "streams", 1: tdir2 / "streams"}

    # atexit cleanup helper respects keep=True (budget pause) and deletes on keep=False
    shm_live = fake_shm / f"{SHM_STREAMS_PREFIX}atexitcheck"
    shm_live.mkdir()
    (shm_live / "base.h0.bin").write_bytes(b"\x00" * 32)
    cleanup_auto_shm_streams(shm_live, keep=True)
    assert shm_live.exists()
    cleanup_auto_shm_streams(shm_live, keep=False)
    assert not shm_live.exists()


def test_preflight_low_disk_advisory(tmp_path: Path):
    work = tmp_path / "work"
    folder = tmp_path / "out"
    work.mkdir()
    folder.mkdir()
    planned = 40 * 10**9  # 40 GB

    # Tight free space (< 2.1 * 40 GB = 84 GB) -> loud WARNING advising --low-disk-resumeoff
    w1 = preflight_disk_advisory(
        work=work, folder=folder, planned_bytes=planned, low_disk=False,
        free_bytes_override=60 * 10**9, same_fs_override=True, existing_layers_override=0,
    )
    assert w1 is not None and "WARNING:" in w1 and "--low-disk-resumeoff" in w1

    # Free >= 2.1 * planned (86 GB) but < 1.25 * planned + 40 GB scratch (90 GB) -> warns!
    w2 = preflight_disk_advisory(
        work=work, folder=folder, planned_bytes=planned, low_disk=False,
        scratch_bytes=40 * 10**9, free_bytes_override=86 * 10**9, same_fs_override=True, existing_layers_override=0,
    )
    assert w2 is not None and "WARNING:" in w2 and "scratch" in w2

    # Ample free space -> None
    assert preflight_disk_advisory(
        work=work, folder=folder, planned_bytes=planned, low_disk=False,
        scratch_bytes=10 * 10**9, free_bytes_override=100 * 10**9, same_fs_override=True, existing_layers_override=0,
    ) is None

    # --low-disk-resumeoff already set -> None
    assert preflight_disk_advisory(
        work=work, folder=folder, planned_bytes=planned, low_disk=True,
        free_bytes_override=50 * 10**9, same_fs_override=True, existing_layers_override=0,
    ) is None

    # --keep-work + tight space -> warns WITHOUT advising mutually-exclusive --low-disk-resumeoff
    w_keep = preflight_disk_advisory(
        work=work, folder=folder, planned_bytes=planned, low_disk=False, keep_work=True,
        free_bytes_override=60 * 10**9, same_fs_override=True, existing_layers_override=0,
    )
    assert w_keep is not None and "WARNING:" in w_keep and "Pass --low-disk-resumeoff" not in w_keep

    # Resumed run crediting already-written layers -> no false alarm
    assert preflight_disk_advisory(
        work=work, folder=folder, planned_bytes=planned, low_disk=False,
        free_bytes_override=60 * 10**9, same_fs_override=True, existing_layers_override=30 * 10**9,
    ) is None
