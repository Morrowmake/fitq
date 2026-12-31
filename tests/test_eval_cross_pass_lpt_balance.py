"""Tests for cross-pass LPT shard balancing in multi-GPU multi-suite & dual-pass fitq eval."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.eval_multisuite import (
    _compute_multisuite_plan_signature,
    merge_multisuite_shard_payloads,
)
from fitq.eval_ref_cache import compute_ref_cache_key
from fitq.eval_shards import (
    EVAL_SHARD_FORMAT,
    EvalError,
    SCORED_ARRAY_SPECS,
    balance_cross_pass_ranges,
    compute_batch_aligned_ranges,
    pack_pass_result,
    row_slice_sha256,
    save_shard_payload,
    slice_compute_cost,
)


def test_balance_cross_pass_ranges_cuts_correlated_skew_and_preserves_slices() -> None:
    """Skewed multi-pass workloads are re-paired across GPUs to cut makespan without altering any slice."""
    m = 8
    # Synthetic 4-pass 8-GPU workload modeled on 4k + 16k + canary + uniform wiki passes
    # where independent partitioning stacks heavy slices onto shard 4 and light slices onto shard 0.
    r_4k = [(i * 9, (i + 1) * 9) for i in range(m)]
    c_4k = [18000.0, 21000.0, 22000.0, 23000.0, 25000.0, 21500.0, 20500.0, 19500.0]

    r_16k = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 8), (8, 9), (9, 10), (10, 12)]
    c_16k = [24000.0, 31000.0, 52000.0, 41000.0, 62000.0, 30000.0, 26000.0, 55000.0]

    r_can = [(0, 4), (4, 10), (10, 14), (14, 19), (19, 26), (26, 31), (31, 38), (38, 43)]
    c_can = [15000.0, 20000.0, 18000.0, 21000.0, 23000.0, 17500.0, 23500.0, 20500.0]

    r_wiki = [(i * 9, (i + 1) * 9) for i in range(m)]
    c_wiki = [55000.0] * m

    orig_ranges = [r_4k, r_16k, r_can, r_wiki]
    orig_costs = [c_4k, c_16k, c_can, c_wiki]
    orig_loads = [sum(orig_costs[p][g] for p in range(4)) for g in range(m)]

    bal_ranges = balance_cross_pass_ranges(orig_ranges, orig_costs)
    assert len(bal_ranges) == 4
    # Every pass keeps the exact same multiset of contiguous (r0, r1) slices.
    for p in range(4):
        assert sorted(bal_ranges[p]) == sorted(orig_ranges[p])

    cost_lookup = [{r: c for r, c in zip(orig_ranges[p], orig_costs[p])} for p in range(4)]
    bal_loads = [sum(cost_lookup[p][bal_ranges[p][g]] for p in range(4)) for g in range(m)]
    assert max(bal_loads) < max(orig_loads)
    assert (max(bal_loads) - min(bal_loads)) < (max(orig_loads) - min(orig_loads)) * 0.65


def test_balance_cross_pass_ranges_identity_on_single_or_uniform_passes() -> None:
    """Single-pass and uniform-pass plans stay in exact original order (zero churn / zero regression)."""
    r1 = [(0, 4), (4, 8), (8, 12), (12, 16)]
    c1 = [10.0, 10.0, 10.0, 10.0]
    assert balance_cross_pass_ranges([r1], [c1]) == [r1]
    assert balance_cross_pass_ranges([r1, r1], [c1, c1]) == [r1, r1]

    # Already optimally anti-correlated passes stay untouched (orig_max cannot be beaten).
    r2 = [(0, 2), (2, 4), (4, 6), (6, 8)]
    c_a = [10.0, 20.0, 30.0, 40.0]
    c_b = [40.0, 30.0, 20.0, 10.0]
    assert balance_cross_pass_ranges([r1, r2], [c_a, c_b]) == [r1, r2]


def test_cross_pass_balance_preserves_ref_cache_keys_bit_identically() -> None:
    """Permuting slice-to-GPU assignment produces the exact same multiset of ref-cache SHA-256 keys."""
    g = torch.Generator().manual_seed(123)
    m = 4
    ids_a = torch.randint(10, 500, (12, 64), generator=g, dtype=torch.long)
    mask_a = torch.ones((12, 63), dtype=torch.bool)
    rl_a = [20, 22, 24, 30, 32, 34, 48, 50, 52, 60, 62, 64]

    ids_b = torch.randint(10, 500, (6, 128), generator=g, dtype=torch.long)
    mask_b = torch.ones((6, 127), dtype=torch.bool)
    rl_b = [40, 50, 100, 110, 120, 128]

    rng_a = compute_batch_aligned_ranges(12, m, 1, row_lens=rl_a)
    rng_b = compute_batch_aligned_ranges(6, m, 1, row_lens=rl_b)
    cost_a = [slice_compute_cost(a, b, 1, rl_a, 64) for a, b in rng_a]
    cost_b = [slice_compute_cost(a, b, 1, rl_b, 128) for a, b in rng_b]
    bal_a, bal_b = balance_cross_pass_ranges([rng_a, rng_b], [cost_a, cost_b])

    def _keys(ids, mask, rl, rngs):
        out = []
        for a, b in rngs:
            if b <= a:
                continue
            k, _ = compute_ref_cache_key(
                model_fp="fp_model",
                dtype="bf16",
                device_tag="cuda",
                trust_remote_code=False,
                ids=ids[a:b].contiguous(),
                score_mask=mask[a:b].contiguous(),
                row_lens=rl[a:b],
                eff_bs=1,
                score_tokens_mode="all",
                scored_tokens=int(mask[a:b].sum().item()),
            )
            out.append(k)
        return out

    assert sorted(_keys(ids_a, mask_a, rl_a, bal_a)) == sorted(_keys(ids_a, mask_a, rl_a, rng_a))
    assert sorted(_keys(ids_b, mask_b, rl_b, bal_b)) == sorted(_keys(ids_b, mask_b, rl_b, rng_b))


def test_merge_multisuite_reconstructs_permuted_shards_bit_exact_and_catches_tamper(tmp_path: Path) -> None:
    """Balanced non-monotonic shard ranges merge bit-identically and still reject mismatched row hashes."""
    g = torch.Generator().manual_seed(77)
    m = 4
    n1, s1 = 8, 16
    n2, s2 = 6, 32
    ids1 = torch.randint(5, 200, (n1, s1), generator=g, dtype=torch.long)
    ids2 = torch.randint(5, 200, (n2, s2), generator=g, dtype=torch.long)
    rl1 = [6, 7, 8, 9, 12, 13, 15, 16]
    rl2 = [12, 14, 24, 26, 30, 32]

    raw1 = compute_batch_aligned_ranges(n1, m, 1, row_lens=rl1)
    raw2 = compute_batch_aligned_ranges(n2, m, 1, row_lens=rl2)
    bal1, bal2 = balance_cross_pass_ranges(
        [raw1, raw2],
        [
            [slice_compute_cost(a, b, 1, rl1, s1) for a, b in raw1],
            [slice_compute_cost(a, b, 1, rl2, s2) for a, b in raw2],
        ],
    )
    assert bal1 != raw1 or bal2 != raw2

    def _make_full_arrays(lengths: list[int], seq_len: int, seed: int):
        rng = np.random.default_rng(seed)
        pred_len = seq_len - 1
        n = len(lengths)
        sm = np.arange(pred_len) < np.asarray(lengths)[:, None] - 1
        scored = {}
        for k, dt in SCORED_ARRAY_SPECS:
            if dt == np.bool_:
                scored[k] = rng.random((n, pred_len)) > 0.3
            else:
                scored[k] = rng.random((n, pred_len)).astype(dt)
            scored[k][~sm] = 0
        return sm, scored

    sm1, sc1 = _make_full_arrays(rl1, s1, 1)
    sm2, sc2 = _make_full_arrays(rl2, s2, 2)

    p1_plan = {
        "pass_name": "suiteA:standard_4k",
        "total_rows": n1,
        "seq_len": s1,
        "eff_bs": 1,
        "trimmed_ids_sha256": "trim1",
        "ids_sha256": "ids1",
        "sha256": "sha1",
        "ranges": [[a, b] for a, b in bal1],
        "row_token_sha256s": [row_slice_sha256(ids1, rl1, a, b) for a, b in bal1],
        "row_lengths": rl1,
        "score_tokens_mode": "all",
        "unpacked_single_doc": True,
    }
    p2_plan = {
        "pass_name": "suiteA:long_16k",
        "total_rows": n2,
        "seq_len": s2,
        "eff_bs": 1,
        "trimmed_ids_sha256": "trim2",
        "ids_sha256": "ids2",
        "sha256": "sha2",
        "ranges": [[a, b] for a, b in bal2],
        "row_token_sha256s": [row_slice_sha256(ids2, rl2, a, b) for a, b in bal2],
        "row_lengths": rl2,
        "score_tokens_mode": "all",
        "unpacked_single_doc": True,
    }
    suite_plans = [{
        "name": "suiteA",
        "score_tokens_mode": "all",
        "kl_mask_mode": "off",
        "dual_pass": True,
        "pass1_key": "s0_p1",
        "pass2_key": "s0_p2",
        "pass1": p1_plan,
        "pass2": p2_plan,
    }]
    plan_sig = _compute_multisuite_plan_signature(
        orig_model=tmp_path / "orig",
        quant_model=tmp_path / "quant",
        activation="a8",
        sim_tp=1,
        dtype="bf16",
        suite_plans=suite_plans,
    )
    plan_meta = {
        "plan_signature": plan_sig,
        "orig_model": str((tmp_path / "orig").resolve()),
        "quant_model": str((tmp_path / "quant").resolve()),
        "activation": "a8",
        "sim_tp": 1,
        "dtype": "bf16",
        "num_shards": m,
        "suites": suite_plans,
    }

    shard_paths: list[Path] = []
    for k in range(m):
        a1, b1 = bal1[k]
        a2, b2 = bal2[k]
        res1 = {
            "score_mask_np": sm1[a1:b1],
            "scored": {key: arr[a1:b1] for key, arr in sc1.items()},
            "flips": [{"row": r - a1, "pos": 1, "val": r} for r in range(a1, b1)],
        }
        res2 = {
            "score_mask_np": sm2[a2:b2],
            "scored": {key: arr[a2:b2] for key, arr in sc2.items()},
        }
        pm1, arr1 = pack_pass_result(
            "s0_p1", res1, pass_name=p1_plan["pass_name"], status="ok",
            total_rows=n1, seq_len=s1, eff_bs=1, trimmed_ids_sha256="trim1",
            r0=a1, r1=b1, row_token_sha256=p1_plan["row_token_sha256s"][k], row_lengths=rl1[a1:b1],
            row_categories=None, row_sub_domains=None, row_sub_langs=None,
        )
        pm2, arr2 = pack_pass_result(
            "s0_p2", res2, pass_name=p2_plan["pass_name"], status="ok",
            total_rows=n2, seq_len=s2, eff_bs=1, trimmed_ids_sha256="trim2",
            r0=a2, r1=b2, row_token_sha256=p2_plan["row_token_sha256s"][k], row_lengths=rl2[a2:b2],
            row_categories=None, row_sub_domains=None, row_sub_langs=None,
        )
        smeta = {
            "format": EVAL_SHARD_FORMAT,
            "multisuite": True,
            "shard_idx": k,
            "num_shards": m,
            "plan_signature": plan_sig,
            "orig_model": plan_meta["orig_model"],
            "quant_model": plan_meta["quant_model"],
            "activation": "a8",
            "sim_tp": 1,
            "dtype": "bf16",
            "layers_evaluated": 2,
            "tensors_applied": 10,
            "a8_matrices": 8,
            "a8_block_size": 128,
            "skipped_tables": [],
            "suite_in_sample_warnings": [False],
            "passes": {"s0_p1": pm1, "s0_p2": pm2},
        }
        sp = tmp_path / f"shard_{k}.npz"
        save_shard_payload(sp, smeta, {**arr1, **arr2})
        shard_paths.append(sp)

    merged, n_layers = merge_multisuite_shard_payloads(shard_paths, plan_meta=plan_meta)
    assert n_layers == 2
    r1_out, r2_out, warns, in_samp = merged[0]
    assert warns == [] and in_samp is False
    assert r2_out is not None
    assert r1_out["row_lens"] == rl1
    assert r2_out["row_lens"] == rl2
    np.testing.assert_array_equal(r1_out["score_mask_np"], sm1)
    np.testing.assert_array_equal(r2_out["score_mask_np"], sm2)
    assert [f["row"] for f in r1_out["flips"]] == list(range(n1))
    for key, _dt in SCORED_ARRAY_SPECS:
        np.testing.assert_array_equal(r1_out["scored"][key], sc1[key])
        np.testing.assert_array_equal(r2_out["scored"][key], sc2[key])

    # Planted-fault RED control: swapping expected row_token_sha256 between two shards must fail loudly.
    bad_plan = {**plan_meta, "suites": [{**suite_plans[0], "pass1": {**p1_plan, "row_token_sha256s": list(reversed(p1_plan["row_token_sha256s"]))}}]}
    with pytest.raises(EvalError, match="row_token_sha256 mismatch"):
        merge_multisuite_shard_payloads(shard_paths, plan_meta=bad_plan)


def test_slice_compute_cost_accounts_for_per_batch_launch_overhead() -> None:
    """At equal token counts, many short bs=1 rows cost more than fewer longer rows so LPT avoids row-count stragglers."""
    # 12 short rows x 1000 tok (12,000 tok) vs 3 rows x 4000 tok (12,000 tok)
    rl_many = [1000] * 12
    rl_few = [4000] * 3
    c_many = slice_compute_cost(0, 12, 1, rl_many, 4096)
    c_few = slice_compute_cost(0, 3, 1, rl_few, 4096)
    assert c_many > c_few

    # Cross-pass LPT must anti-correlate high-row-count pass-1 slices against high-row-count pass-2 slices
    r_p1 = [(0, 3), (3, 15)]   # 3 rows (4k each) vs 12 rows (1k each)
    c_p1 = [slice_compute_cost(0, 3, 1, rl_few + rl_many, 4096), slice_compute_cost(3, 15, 1, rl_few + rl_many, 4096)]
    r_p2 = [(0, 2), (2, 10)]   # 2 rows vs 8 rows
    rl_p2 = [2000] * 10
    c_p2 = [slice_compute_cost(0, 2, 1, rl_p2, 4096), slice_compute_cost(2, 10, 1, rl_p2, 4096)]
    bal1, bal2 = balance_cross_pass_ranges([r_p1, r_p2], [c_p1, c_p2])
    # The GPU with 12 rows from pass 1 must get the 2-row slice from pass 2 (total 14 rows vs 11, not 20 vs 5!)
    row_totals = sorted((a1[1] - a1[0]) + (a2[1] - a2[0]) for a1, a2 in zip(bal1, bal2))
    assert row_totals == [11, 14]
