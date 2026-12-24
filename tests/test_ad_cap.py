# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for routed-expert Ad cap-once-warm (`--ad-cap N`).

Verifies:
1. ``ad_cap=0`` is 0-bit exact against baseline across OnlineExpertTap (dispatch & fallback) and ExpertTap.
2. ``ad_cap > 0`` skips ``Ad`` updates once ``n_prev[e] >= ad_cap``, never skips cold experts, keeps
   ``Hall``, ``R``, ``Rd``, ``gbar``, ``n``, ``ntok`` 100% exact, and normalizes ``Ad[e]`` unbiasedly
   by exact ``ad_tok[e]`` (and ``ad_wsum[e]`` under position weights).
3. Multi-shard capture merge (``capture_shards > 1``) preserves exact ``sum(Ad_j) / sum(ad_tok_j)``
   unbiasedness in both finalized FP32 (no tail) and FP64 + boundary ``tail_calls`` paths.
4. Planted-fault controls: normalizing ``Ad[e]`` by total ``N`` or routed ``n[e]`` instead of
   ``ad_tok[e]`` fails loudly.
5. CLI & ``quantize.py`` wiring and recipe/signature invariance when ``ad_cap=0``.
"""
from __future__ import annotations

from pathlib import Path
import json
import struct
import hashlib

import pytest
import torch

from fitq.convert.capture import ExpertRecorder, ExpertTap, SpilledCalls, down_input
from fitq.convert.cli_args import DEFAULTS, FIXED, parser as driver_parser, recipe_of, role_checks
from fitq.convert.expert_tap_fast import (
    ONLINE_GRAM_FORMAT,
    OnlineExpertTap,
    PrecomputedExpertGrams,
)
from fitq.convert.runtime import capshard
from fitq.format.codes import CodeChoice


class _SyntheticExperts(torch.nn.Module):
    def __init__(self, E: int = 6, D: int = 32, I: int = 16, seed: int = 123):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.gate_up_proj = torch.nn.Parameter(
            torch.randn((E, 2 * I, D), generator=g) * 0.15, requires_grad=False
        )
        self.down_proj = torch.nn.Parameter(
            torch.randn((E, D, I), generator=g) * 0.15, requires_grad=False
        )
        self.act_fn = torch.nn.SiLU()


def _make_dispatch_batch(
    ex: _SyntheticExperts,
    hs: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
):
    """Build exact ``feed_from_dispatch`` tensors matching ``dispatch_grouped_experts``."""
    E = int(ex.gate_up_proj.shape[0])
    K = int(top_k_index.shape[1])
    flat = top_k_index.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    counts_t = torch.bincount(flat, minlength=E)[:E]
    offs = torch.cumsum(counts_t, 0)
    tok = torch.div(order, K, rounding_mode="floor")
    wts = top_k_weights.reshape(-1)[order]
    x_routed = hs[tok]
    h_parts = []
    s0 = 0
    for e, c in enumerate(counts_t.tolist()):
        if c > 0:
            h_parts.append(down_input(ex, x_routed[s0 : s0 + c], e))
            s0 += c
    h_routed = torch.cat(h_parts, dim=0) if h_parts else torch.empty((0, ex.down_proj.shape[2]), dtype=hs.dtype)
    return hs, x_routed, h_routed, tok, wts, counts_t, offs


def _make_skewed_batches(
    E: int = 6,
    D: int = 32,
    n_batches: int = 8,
    tokens_per_batch: int = 64,
    seed: int = 77,
):
    """Generate skewed routing so experts 0,1 are hot, 2,3 medium, and 4,5 cold.

    Per batch of 64 tokens (K=2 -> 128 routed slots):
    - e=0,1: ~40 routed tokens/batch (exceed cap=100 after batch 2)
    - e=2,3: ~20 routed tokens/batch (exceed cap=100 after batch 5)
    - e=4,5: ~4 routed tokens/batch  (total ~32 < cap=100 -> stay cold across all 8 batches)
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    probs = torch.tensor([0.32, 0.30, 0.16, 0.14, 0.04, 0.04], dtype=torch.float32)
    batches = []
    for _ in range(n_batches):
        hs = torch.randn((tokens_per_batch, D), generator=g, dtype=torch.float32)
        idx = torch.multinomial(probs, num_samples=tokens_per_batch * 2, replacement=True, generator=g).view(
            tokens_per_batch, 2
        )
        # Ensure distinct top-2 per token for realistic routing
        dup = idx[:, 1] == idx[:, 0]
        idx[dup, 1] = (idx[dup, 0] + 1) % E
        wts = torch.rand((tokens_per_batch, 2), generator=g, dtype=torch.float32) + 0.1
        wts = wts / wts.sum(dim=-1, keepdim=True)
        batches.append((hs, idx, wts))
    return batches


def test_ad_cap_zero_is_bitwise_exact():
    """ad_cap=0 must match default construction bitwise on OnlineExpertTap (dispatch & fallback) and ExpertTap."""
    ex = _SyntheticExperts()
    batches = _make_skewed_batches(n_batches=4, tokens_per_batch=32, seed=11)

    tap_default = OnlineExpertTap(ex, device="cpu")
    tap_zero = OnlineExpertTap(ex, device="cpu", ad_cap=0)
    et_default = ExpertTap(ex, list(range(6)), device="cpu")
    et_zero = ExpertTap(ex, list(range(6)), device="cpu", ad_cap=0)

    for hs, idx, wts in batches:
        d_args = _make_dispatch_batch(ex, hs, idx, wts)
        tap_default.feed_from_dispatch(*d_args)
        tap_zero.feed_from_dispatch(*d_args)
        et_default.feed(hs, idx, wts)
        et_zero.feed(hs, idx, wts)

    res_def = tap_default.to_precomputed(n_calls=len(batches)).extract_subset(list(range(6)), "cpu")
    res_z = tap_zero.to_precomputed(n_calls=len(batches)).extract_subset(list(range(6)), "cpu")
    for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(res_def[k], res_z[k]), f"OnlineExpertTap(ad_cap=0) drifted on {k}"

    er_def = et_default.result()
    er_z = et_zero.result()
    for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(er_def[k], er_z[k]), f"ExpertTap(ad_cap=0) drifted on {k}"

    # Fallback path bitwise check
    fb_def = OnlineExpertTap(ex, device="cpu")
    fb_z = OnlineExpertTap(ex, device="cpu", ad_cap=0)
    for hs, idx, wts in batches:
        fb_def.feed_fallback(hs, idx, wts)
        fb_z.feed_fallback(hs, idx, wts)
    r_fb_def = fb_def.to_precomputed(n_calls=len(batches)).extract_subset(list(range(6)), "cpu")
    r_fb_z = fb_z.to_precomputed(n_calls=len(batches)).extract_subset(list(range(6)), "cpu")
    for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(r_fb_def[k], r_fb_z[k]), f"OnlineExpertTap.feed_fallback(ad_cap=0) drifted on {k}"


def test_ad_cap_skips_warm_preserves_cold_and_is_unbiased(tmp_path: Path):
    """ad_cap > 0 skips Ad once warm, keeps cold experts 100% exact, keeps Hall/R/Rd/gbar/n exact, and is unbiased."""
    E, D, I = 6, 32, 16
    cap = 100
    ex = _SyntheticExperts(E=E, D=D, I=I, seed=99)
    batches = _make_skewed_batches(E=E, D=D, n_batches=10, tokens_per_batch=64, seed=2026)

    # Track exact ground truth of active batches per expert (n_prev[e] < cap)
    n_running = [0] * E
    expected_ad_tok = [0] * E
    expected_ad_sum = torch.zeros((E, I, I), dtype=torch.float64)

    tap_full = OnlineExpertTap(ex, device="cpu", ad_cap=0)
    tap_cap = OnlineExpertTap(ex, device="cpu", ad_cap=cap)
    tap_fb = OnlineExpertTap(ex, device="cpu", ad_cap=cap)
    et_cap = ExpertTap(ex, list(range(E)), device="cpu", ad_cap=cap)

    for hs, idx, wts in batches:
        d_args = _make_dispatch_batch(ex, hs, idx, wts)
        counts_b = d_args[5].tolist()
        for e in range(E):
            if n_running[e] < cap:
                a_e = down_input(ex, hs, e).double()
                expected_ad_sum[e].add_(a_e.T @ a_e)
                expected_ad_tok[e] += int(hs.shape[0])
            n_running[e] += int(counts_b[e])
        tap_full.feed_from_dispatch(*d_args)
        tap_cap.feed_from_dispatch(*d_args)
        tap_fb.feed_fallback(hs, idx, wts)
        et_cap.feed(hs, idx, wts)

    # Add a top-up call targeting cold experts (e=4,5): MUST NOT touch Ad or ad_tok
    topup_batch = _make_skewed_batches(E=E, D=D, n_batches=1, tokens_per_batch=32, seed=999)[0]
    topup_mask = torch.tensor([False, False, False, False, True, True], dtype=torch.bool)
    td_args = _make_dispatch_batch(ex, *topup_batch)
    tap_full.feed_from_dispatch(*td_args, topup_mask=topup_mask, topup_only=True)
    tap_cap.feed_from_dispatch(*td_args, topup_mask=topup_mask, topup_only=True)
    tap_fb.feed_fallback(*topup_batch, topup_mask=topup_mask, topup_only=True)

    N_base = 10 * 64
    assert tap_cap.ad_tok.tolist() == expected_ad_tok
    assert tap_fb.ad_tok.tolist() == expected_ad_tok
    assert et_cap.ad_tok.tolist() == expected_ad_tok

    # Verify we actually tested both capped (warm) and uncapped (cold) regimes
    assert expected_ad_tok[0] < N_base and expected_ad_tok[1] < N_base, "hot experts must cap early"
    assert expected_ad_tok[4] == N_base and expected_ad_tok[5] == N_base, "cold experts must never be skipped"
    assert all(t > 0 for t in expected_ad_tok), "every expert must have ad_tok > 0"

    # Persist through write_index -> from_index round-trip as well
    pre_cap = tap_cap.to_precomputed(n_calls=11, spill_dir=tmp_path)
    idx_p = tmp_path / "L000.calls.pt"
    pre_cap.write_index(idx_p)
    pre_loaded = PrecomputedExpertGrams.from_index(torch.load(idx_p, weights_only=False), tmp_path)
    assert pre_loaded.ad_tok is not None
    assert pre_loaded.ad_tok.tolist() == expected_ad_tok

    res_full = tap_full.to_precomputed(n_calls=11).extract_subset(list(range(E)), "cpu")
    res_cap = pre_loaded.extract_subset(list(range(E)), "cpu")
    res_fb = tap_fb.to_precomputed(n_calls=11).extract_subset(list(range(E)), "cpu")
    res_et = et_cap.result()

    # Hall, R, Rd, gbar, n, ntok MUST be 100% exact vs ad_cap=0
    for k in ("Hall", "R", "Rd", "gbar", "n"):
        assert torch.equal(res_full[k], res_cap[k]), f"OnlineExpertTap(ad_cap={cap}) changed {k}"
        assert torch.allclose(res_full[k], res_fb[k], atol=1e-6, rtol=1e-5), f"feed_fallback(ad_cap={cap}) drifted on {k}"
    assert res_full["ntok"] == res_cap["ntok"] == N_base

    # Cold experts' Ad MUST be 0-bit exact vs ad_cap=0
    for e_cold in (4, 5):
        assert torch.equal(res_full["Ad"][e_cold], res_cap["Ad"][e_cold]), f"cold expert {e_cold} Ad changed"

    # All experts' Ad MUST match exact manual unbiased expectation sum_{active} / ad_tok[e]
    expected_ad = (expected_ad_sum / torch.tensor(expected_ad_tok, dtype=torch.float64).view(-1, 1, 1)).float()
    for name, got_ad in (("online_dispatch", res_cap["Ad"]), ("online_fallback", res_fb["Ad"]), ("offline_tap", res_et["Ad"])):
        max_rel = float((got_ad - expected_ad).norm() / expected_ad.norm().clamp_min(1e-12))
        assert max_rel < 1e-5, f"{name}: normalized Ad mismatch vs exact manual ref: rel={max_rel:.3e}"

    # Verify unbiased covariance estimation on stationary Gaussian stream (no systematic scale shrinkage)
    for e_hot in (0, 1):
        tr_full = float(torch.trace(res_full["Ad"][e_hot]))
        tr_cap = float(torch.trace(res_cap["Ad"][e_hot]))
        ratio = tr_cap / max(tr_full, 1e-12)
        assert 0.80 <= ratio <= 1.25, f"hot expert {e_hot} trace ratio {ratio:.3f} indicates biased normalization"


def test_ad_cap_planted_fault_wrong_denominator_goes_red():
    """Planted-fault control: normalizing capped Ad[e] by total N or routed n[e] instead of ad_tok[e] MUST FAIL."""
    E, D, I = 6, 32, 16
    cap = 100
    ex = _SyntheticExperts(E=E, D=D, I=I, seed=55)
    batches = _make_skewed_batches(E=E, D=D, n_batches=12, tokens_per_batch=64, seed=56)

    tap_full = OnlineExpertTap(ex, device="cpu", ad_cap=0)
    tap_cap = OnlineExpertTap(ex, device="cpu", ad_cap=cap)
    for hs, idx, wts in batches:
        d_args = _make_dispatch_batch(ex, hs, idx, wts)
        tap_full.feed_from_dispatch(*d_args)
        tap_cap.feed_from_dispatch(*d_args)

    # Capture raw FP64 Ad sum before finalizing
    raw_ad = tap_cap.Ad.clone()
    ad_tok = tap_cap.ad_tok.clone()
    n_routed = tap_cap.n.clone()
    N_tot = int(tap_cap.N)
    assert int(ad_tok[0]) < N_tot // 2, "hot expert 0 must be strongly capped so planted fault is unmistakable"

    res_full = tap_full.to_precomputed(n_calls=len(batches)).extract_subset(list(range(E)), "cpu")
    res_cap = tap_cap.to_precomputed(n_calls=len(batches)).extract_subset(list(range(E)), "cpu")

    def _check_unbiased(ad_mat: torch.Tensor, ref_mat: torch.Tensor) -> None:
        tr_ratio = float(torch.trace(ad_mat)) / max(float(torch.trace(ref_mat)), 1e-12)
        assert 0.80 <= tr_ratio <= 1.25, f"biased Ad trace ratio={tr_ratio:.4f}"

    # Unbiased implementation PASSES
    _check_unbiased(res_cap["Ad"][0], res_full["Ad"][0])

    # Planted fault #1: divide by total layer tokens N instead of ad_tok[0] -> MUST FAIL LOUDLY
    faulty_by_N = (raw_ad[0] / float(N_tot)).float()
    with pytest.raises(AssertionError, match="biased Ad trace ratio"):
        _check_unbiased(faulty_by_N, res_full["Ad"][0])

    # Planted fault #2: divide by routed token count n[0] instead of ad_tok[0] -> MUST FAIL LOUDLY
    faulty_by_n = (raw_ad[0] / float(max(int(n_routed[0]), 1))).float()
    with pytest.raises(AssertionError, match="biased Ad trace ratio"):
        _check_unbiased(faulty_by_n, res_full["Ad"][0])


def test_ad_cap_with_position_weights_and_valid_mask():
    """Position weights (pw) + valid_mask must accumulate and normalize Ad unbiasedly by ad_wsum[e]."""
    E, D, I = 4, 24, 12
    cap = 30
    ex = _SyntheticExperts(E=E, D=D, I=I, seed=17)
    g = torch.Generator(device="cpu").manual_seed(19)
    probs = torch.tensor([0.55, 0.35, 0.06, 0.04], dtype=torch.float32)

    tap = OnlineExpertTap(ex, device="cpu", ad_cap=cap)
    et = ExpertTap(ex, list(range(E)), device="cpu", ad_cap=cap)
    n_run = [0] * E
    exp_ad_sum = torch.zeros((E, I, I), dtype=torch.float64)
    exp_ad_wsum = torch.zeros(E, dtype=torch.float64)

    for _ in range(6):
        T = 40
        hs = torch.randn((T, D), generator=g)
        idx = torch.multinomial(probs, num_samples=T * 2, replacement=True, generator=g).view(T, 2)
        wts = torch.rand((T, 2), generator=g) + 0.1
        pw = torch.rand((T,), generator=g) + 0.5
        vm = torch.rand((T,), generator=g) > 0.25

        d_args = _make_dispatch_batch(ex, hs, idx, wts)
        hs_v = hs[vm]
        pw_v = pw[vm]
        sp_v = pw_v.sqrt()[:, None]
        idx_v = idx[vm]
        cnt_v = torch.bincount(idx_v.reshape(-1).long(), minlength=E)[:E].tolist()
        for e in range(E):
            if n_run[e] < cap:
                a_e = down_input(ex, hs_v, e).float() * sp_v
                exp_ad_sum[e].add_(a_e.double().T @ a_e.double())
                exp_ad_wsum[e] += float(pw_v.double().sum().item())
            n_run[e] += int(cnt_v[e])

        tap.feed_from_dispatch(*d_args, pw=pw, valid_mask=vm)
        et.feed(hs, idx, wts, pw=pw, valid_mask=vm)

    assert tap.ad_wsum is not None
    assert torch.allclose(tap.ad_wsum, exp_ad_wsum, atol=1e-9, rtol=1e-9)
    assert float(tap.ad_wsum[0]) < float(tap.Wsum), "hot expert 0 must cap under pw"
    assert abs(float(tap.ad_wsum[3]) - float(tap.Wsum)) < 1e-9, "cold expert 3 must remain uncapped"

    exp_ad = (exp_ad_sum / exp_ad_wsum.view(-1, 1, 1)).float()
    res_on = tap.to_precomputed(n_calls=6).extract_subset(list(range(E)), "cpu")
    res_et = et.result()
    assert torch.allclose(res_on["Ad"], exp_ad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(res_et["Ad"], exp_ad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("with_boundary_tail", [False, True])
def test_ad_cap_multishard_merge_unbiased(tmp_path: Path, with_boundary_tail: bool):
    """Multi-shard capture merge (capture_shards > 1) preserves exact sum(Ad_j) / sum(ad_tok_j)."""
    E, D, I = 6, 32, 16
    K = 2
    global_cap = 120
    slice_cap = (global_cap + K - 1) // K  # ceil(120 / 2) = 60
    ex = _SyntheticExperts(E=E, D=D, I=I, seed=31)
    all_base = _make_skewed_batches(E=E, D=D, n_batches=10, tokens_per_batch=64, seed=41)
    shard_batches = [all_base[:5], all_base[5:]]

    capd = tmp_path / "cap"
    capd.mkdir()

    # Build K independent shard online taps (both capped and full control)
    parts_cap = []
    parts_full = []
    manual_ad_sum = torch.zeros((E, I, I), dtype=torch.float64)
    manual_ad_tok = torch.zeros(E, dtype=torch.long)

    for j in range(K):
        sdir_c = capd / f"L000.spill.cap.{j}"
        sdir_f = capd / f"L000.spill.full.{j}"
        sdir_c.mkdir()
        sdir_f.mkdir()
        t_c = OnlineExpertTap(ex, device="cpu", ad_cap=slice_cap)
        t_f = OnlineExpertTap(ex, device="cpu", ad_cap=0)
        base_pc = []
        for hs, idx, wts in shard_batches[j]:
            d_args = _make_dispatch_batch(ex, hs, idx, wts)
            cnt = t_c.feed_from_dispatch(*d_args)
            t_f.feed_from_dispatch(*d_args)
            base_pc.append(cnt)
        manual_ad_sum.add_(t_c.Ad)
        manual_ad_tok.add_(t_c.ad_tok)

        meta_c = t_c.write_packed_bin(sdir_c / "base_gram.bin", dtype=torch.float32)
        meta_f = t_f.write_packed_bin(sdir_f / "base_gram.bin", dtype=torch.float32)

        pool_pc = []
        pool_shards_c = []
        pool_shards_f = []
        pool_meta_c = None
        pool_meta_f = None
        if with_boundary_tail and j == 0:
            # Two pool calls where an expert crosses stop_at mid-slice -> forces tail_calls FP64 path!
            t_c.reset_accum()
            t_f.reset_accum()
            sp_c = SpilledCalls(sdir_c)
            sp_f = SpilledCalls(sdir_f)
            for p_seed in (501, 502):
                p_hs, p_idx, p_wts = _make_skewed_batches(E=E, D=D, n_batches=1, tokens_per_batch=32, seed=p_seed)[0]
                pd_args = _make_dispatch_batch(ex, p_hs, p_idx, p_wts)
                t_c.feed_from_dispatch(*pd_args, topup_only=True)
                t_f.feed_from_dispatch(*pd_args, topup_only=True)
                sp_c.append((p_hs, p_idx.to(torch.int32), p_wts))
                sp_f.append((p_hs, p_idx.to(torch.int32), p_wts))
                pool_pc.append(torch.bincount(p_idx.reshape(-1).long(), minlength=E)[:E])
            sp_c.flush()
            sp_f.flush()
            pool_shards_c = list(sp_c.shards)
            pool_shards_f = list(sp_f.shards)
            pool_meta_c = t_c.write_packed_bin(sdir_c / "pool_gram.bin", dtype=torch.float32)
            pool_meta_f = t_f.write_packed_bin(sdir_f / "pool_gram.bin", dtype=torch.float32)

        parts_cap.append({
            "slice": j,
            "plan": "testplan",
            "base_per_call": base_pc,
            "pool_per_call": pool_pc,
            "calls": {
                "format": ONLINE_GRAM_FORMAT,
                "dir": sdir_c.name,
                "base_gram": meta_c,
                "pool_gram": pool_meta_c,
                "replay": None,
                "base_includes_pool": False,
                "pool_shards": pool_shards_c,
            },
        })
        parts_full.append({
            "slice": j,
            "plan": "testplan",
            "base_per_call": base_pc,
            "pool_per_call": pool_pc,
            "calls": {
                "format": ONLINE_GRAM_FORMAT,
                "dir": sdir_f.name,
                "base_gram": meta_f,
                "pool_gram": pool_meta_f,
                "replay": None,
                "base_includes_pool": False,
                "pool_shards": pool_shards_f,
            },
        })

    # Choose stop_at so expert 5 (which has base n=38) crosses stop_at on pool call 0, forcing tail_calls
    n_base_tot = sum(sum(p["base_per_call"]) for p in parts_cap)
    stop_at = int(n_base_tot[5].item()) + 1 if with_boundary_tail else None
    keep = [len(p["pool_per_call"]) for p in parts_cap]

    merged_cap = capshard._merge_online_gram_calls(parts_cap, keep, capd, stop_at=stop_at)
    merged_full = capshard._merge_online_gram_calls(parts_full, keep, capd, stop_at=stop_at)

    assert merged_cap.ad_tok is not None
    assert torch.equal(merged_cap.ad_tok, manual_ad_tok)
    assert int(merged_cap.ad_tok[0]) < int(merged_cap.N), "hot expert 0 must be capped across shards"
    assert int(merged_cap.ad_tok[5]) == int(merged_cap.N), "cold expert 5 must stay 100% uncapped"

    # Test write_index -> from_index round-trip
    idx_path = capd / "merged_cap.calls.pt"
    merged_cap.write_index(idx_path)
    loaded_cap = PrecomputedExpertGrams.from_index(torch.load(idx_path, weights_only=False), capd)

    if not with_boundary_tail:
        assert loaded_cap.finalized_f32 is True
        res_c = loaded_cap.extract_subset(list(range(E)), "cpu")
        res_f = merged_full.extract_subset(list(range(E)), "cpu")
    else:
        assert loaded_cap.finalized_f32 is False and loaded_cap.has_tail_calls
        tap_c = ExpertTap(ex, list(range(E)), device="cpu", ad_cap=global_cap)
        loaded_cap.load_into_tap(tap_c)
        for ci, (x, idx_t, w, *_) in enumerate(loaded_cap.tail_calls):
            tap_c.feed(x, idx_t.long(), w, call_idx=ci, topup_quota=stop_at)
        res_c = tap_c.result()

        tap_f = ExpertTap(ex, list(range(E)), device="cpu", ad_cap=0)
        merged_full.load_into_tap(tap_f)
        for ci, (x, idx_t, w, *_) in enumerate(merged_full.tail_calls):
            tap_f.feed(x, idx_t.long(), w, call_idx=ci, topup_quota=stop_at)
        res_f = tap_f.result()

    # Exact parity on Hall, R, Rd, gbar, n
    for k in ("Hall", "R", "Rd", "gbar", "n"):
        assert torch.allclose(res_c[k], res_f[k], atol=1e-5, rtol=1e-5), f"multi-shard merge drifted on {k}"

    # Exact unbiased Ad == sum(Ad_j) / sum(ad_tok_j)
    expected_ad = (manual_ad_sum / manual_ad_tok.double().view(-1, 1, 1)).float()
    rel_err = float((res_c["Ad"] - expected_ad).norm() / expected_ad.norm().clamp_min(1e-12))
    assert rel_err < 1e-5, f"multi-shard merged Ad rel_err={rel_err:.3e} (with_boundary_tail={with_boundary_tail})"


def test_cli_recipe_plan_and_quantize_wiring(tmp_path: Path):
    """CLI --ad-cap defaults to 0 (recipe/plan unchanged), records when > 0, rejects < 0, forwards via quantize.py."""
    dp = driver_parser()
    a0 = dp.parse_args(["--model", "m", "--bits", "3.5", "--out", "o"])
    for k in FIXED:
        setattr(a0, k, DEFAULTS[k])
    assert a0.ad_cap == 0
    role_checks(a0, moe=True)
    choice = CodeChoice("fq3p5", "1x", None, "auto", snapshot="2.0-dev")
    r0 = recipe_of(a0, choice)
    assert "ad_cap" not in r0 and "ad_cap" not in r0["deviations"]

    a4 = dp.parse_args(["--model", "m", "--bits", "3.5", "--out", "o", "--ad-cap", "4096"])
    for k in FIXED:
        setattr(a4, k, DEFAULTS[k])
    assert a4.ad_cap == 4096
    role_checks(a4, moe=True)
    r4 = recipe_of(a4, choice)
    assert r4["ad_cap"] == 4096 and r4["deviations"]["ad_cap"] == 4096

    with pytest.raises(SystemExit):
        dp.parse_args(["--model", "m", "--bits", "3.5", "--out", "o", "--ad-cap", "-1"])

    # capshard.make_plan omits ad_cap when 0 (preserving plan_id) and includes it when > 0
    p0 = capshard.make_plan(0, 0, 2, 8, 16, 0, True, True, True, None, "sig0")
    p0_exp = capshard.make_plan(0, 0, 2, 8, 16, 0, True, True, True, None, "sig0", ad_cap=0)
    assert "ad_cap" not in p0 and capshard.plan_id(p0) == capshard.plan_id(p0_exp)
    p4 = capshard.make_plan(0, 0, 2, 8, 16, 0, True, True, True, None, "sig0", ad_cap=4096)
    assert p4["ad_cap"] == 4096 and capshard.plan_id(p4) != capshard.plan_id(p0)

    # ExpertRecorder accepts ad_cap and rejects negative values
    ex = _SyntheticExperts(E=4, D=16, I=8)
    rec = ExpertRecorder(ex, ad_cap=4096)
    assert rec.ad_cap == 4096
    rec.remove()
    with pytest.raises(ValueError, match="ad_cap"):
        ExpertRecorder(ex, ad_cap=-1)

    # quantize.py forwarding check on a tiny synthetic MoE model
    from fitq import quantize as quant_mod

    mdir = tmp_path / "moe_model"
    mdir.mkdir()
    D, V, I_e, n_exp = 512, 4096, 256, 8
    tensors = {
        "model.embed_tokens.weight": ([V, D], "BF16"),
        "model.norm.weight": ([D], "BF16"),
        "lm_head.weight": ([V, D], "BF16"),
        "model.layers.0.self_attn.q_proj.weight": ([D, D], "BF16"),
        "model.layers.0.self_attn.k_proj.weight": ([D // 2, D], "BF16"),
        "model.layers.0.self_attn.v_proj.weight": ([D // 2, D], "BF16"),
        "model.layers.0.self_attn.o_proj.weight": ([D, D], "BF16"),
        "model.layers.0.block_sparse_moe.gate.weight": ([n_exp, D], "BF16"),
        "model.layers.0.input_layernorm.weight": ([D], "BF16"),
        "model.layers.0.post_attention_layernorm.weight": ([D], "BF16"),
    }
    for e in range(n_exp):
        tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight"] = ([I_e, D], "BF16")
        tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w3.weight"] = ([I_e, D], "BF16")
        tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"] = ([D, I_e], "BF16")
    (mdir / "config.json").write_text(json.dumps({
        "architectures": ["MixtralForCausalLM"], "model_type": "mixtral",
        "num_hidden_layers": 1, "hidden_size": D, "intermediate_size": I_e,
        "num_local_experts": n_exp, "num_experts_per_tok": 2,
        "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 64, "vocab_size": V,
    }), encoding="utf-8")
    hdr = {n: {"dtype": dt, "shape": list(sh), "data_offsets": [0, 0]} for n, (sh, dt) in tensors.items()}
    raw = json.dumps(hdr).encode("utf-8")
    (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)

    cdir = tmp_path / "calib"
    cdir.mkdir()
    ids = torch.randint(0, 64, (4, 32), generator=torch.Generator().manual_seed(3), dtype=torch.int64)
    torch.save(ids, cdir / "tokens.pt")
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    (cdir / "manifest.json").write_text(json.dumps({
        "format": "fitq-calib-ingest/1", "text_id": f"t_{sha[:12]}",
        "rows": 4, "base_rows": 4, "seq_len": 32,
        "files": {"tokens.pt": {"rows": 4, "seq_len": 32, "ids_sha256": sha}},
    }), encoding="utf-8")

    qp = quant_mod.parser()
    q0 = qp.parse_args(["--model", str(mdir), "--bpw", "4.0", "--out", str(tmp_path / "o0"), "--calib", str(cdir), "--dry-run"])
    plan0, _ = quant_mod._build_plan_with_automap(q0)
    conv0 = next(s for s in plan0["stages"] if s["name"] == "convert")
    assert "--ad-cap" not in conv0["argv"]

    q4 = qp.parse_args(["--model", str(mdir), "--bpw", "4.0", "--out", str(tmp_path / "o4"), "--calib", str(cdir), "--ad-cap", "4096", "--dry-run"])
    plan4, _ = quant_mod._build_plan_with_automap(q4)
    conv4 = next(s for s in plan4["stages"] if s["name"] == "convert")
    idx_flag = conv4["argv"].index("--ad-cap")
    assert conv4["argv"][idx_flag + 1] == "4096"

    q_bad = qp.parse_args(["--model", str(mdir), "--bpw", "4.0", "--out", str(tmp_path / "ob"), "--calib", str(cdir), "--ad-cap", "-5", "--dry-run"])
    with pytest.raises(quant_mod.QuantizeError, match="--ad-cap"):
        quant_mod._build_plan_with_automap(q_bad)
