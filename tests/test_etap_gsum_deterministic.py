# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""gsum determinism regression tests for the online expert tap.

The fast path used to update ``gsum`` with ``index_add_`` over duplicate expert
ids -- a nondeterministic fp64 atomic on CUDA whose summation order is re-rolled
by expert-claim ownership. ``gbar = gsum / n`` rescales the expert Hessians, so a
last-ULP gsum difference can flip knife-edge rounding decisions downstream. The
replacement sums each expert's contiguous row slice (the routed rows arrive
expert-grouped by construction), so ``gsum[e]`` depends only on expert e's own
rows in fixed stream order: no cross-expert atomics remain.

Pinned here on CPU, where the old ``index_add_`` was already serial -- these are
invariant pins, not nondeterminism reproducers:
- bitwise-equal ``gsum`` across claim partitions and call splits that keep each
  expert's rows contiguous (the GPU proof is the byte-identical re-run sheet);
- equality with the historical row-order accumulation up to fp64 reassociation
  (tree-reduced slice sum vs serial accumulation);
- unchanged integer bookkeeping (``n`` and the returned per-expert counts);
- top-up calls (MoE coverage machinery): the guarded slice sums reproduce exactly
  the row set the old top-up scatter summed -- kept experts get their full row
  slices, masked experts are untouched -- with the shared priors and the
  tm-scaled ``n`` bookkeeping unchanged, bitwise-stable across partitions.
"""
import torch

from fitq.convert.expert_tap_fast import OnlineExpertTap

E, I, D, T, K = 8, 32, 64, 96, 2
COUNTS = [5, 0, 3, 9, 1, 0, 7, 2]


class _TinyExperts(torch.nn.Module):
    def __init__(self, seed: int = 42):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.gate_up_proj = torch.nn.Parameter(
            torch.randn((E, 2 * I, D), generator=g) * 0.05, requires_grad=False
        )
        self.down_proj = torch.nn.Parameter(
            torch.randn((E, D, I), generator=g) * 0.05, requires_grad=False
        )
        self.act_fn = torch.nn.SiLU()


def _start(counts, e: int) -> int:
    return int(sum(counts[:e]))


def _routed_rows(counts, seed: int = 7):
    """Expert-grouped routed rows: row block of expert e has length counts[e], token order within."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_r = int(sum(counts))
    x = torch.randn((n_r, D), generator=g)
    h = torch.randn((n_r, I), generator=g)
    tok = torch.randint(0, T, (n_r,), generator=g, dtype=torch.long)
    w = torch.rand((n_r,), generator=g) + 0.1
    counts_t = torch.tensor(counts, dtype=torch.long)
    offs = torch.cumsum(counts_t, 0)
    return x, h, tok, w, counts_t, offs


def _batch(hs, counts, seed: int = 7):
    return (hs,) + _routed_rows(counts, seed=seed)


def _expert_slice(full, counts, e: int):
    s0 = _start(counts, e)
    return [t[s0 : s0 + counts[e]] for t in full[1:]]


def _feed(tap, batches, *, pw=None, valid_mask=None):
    rets = []
    for (hs, x, h, tok, w, counts_t, offs) in batches:
        rets.append(
            tap.feed_from_dispatch(
                hs, x, h, tok, w, counts_t, offs,
                pw=pw, valid_mask=valid_mask,
            )
        )
    return rets


def _serial_ref(w_rows, idx_rows):
    """The historical serial semantics: per-expert f64 accumulation in row order."""
    ref = [0.0] * E
    for r in range(len(idx_rows)):
        ref[int(idx_rows[r])] += float(w_rows[r])
    return ref


def _expert_of_row(r: int) -> int:
    s = 0
    for e, c in enumerate(COUNTS):
        s += c
        if r < s:
            return e
    raise IndexError(r)


def test_route_ids_expand_only_for_masked_dispatch_with_a_known_size(monkeypatch):
    ex = _TinyExperts()
    full = _batch(torch.ones((T, D)), COUNTS)
    valid = torch.arange(T) % 3 != 0
    num_slots = full[3].numel()
    expected = torch.bincount(
        torch.repeat_interleave(torch.arange(E), full[5])[valid[full[3]]], minlength=E,
    )
    repeat = torch.repeat_interleave
    sizes = []

    def track_repeat(x, counts, **kw):
        sizes.append(kw["output_size"])
        return repeat(x, counts, **kw)

    monkeypatch.setattr(torch, "repeat_interleave", track_repeat)
    tap = OnlineExpertTap(ex, device="cpu")
    assert torch.equal(tap.feed_from_dispatch(*full), full[5])
    assert sizes == []
    assert torch.equal(tap.feed_from_dispatch(*full, valid_mask=valid), expected)
    assert sizes == [num_slots]


def test_gsum_bitwise_invariant_across_claim_partitions_and_call_splits():
    """gsum must be bitwise-equal between one call and any claim partition / call split
    that keeps each expert's rows contiguous (the flock claim re-roll class)."""
    ex = _TinyExperts()
    hs = torch.randn((T, D), generator=torch.Generator(device="cpu").manual_seed(3))
    tap = OnlineExpertTap(ex, device="cpu")
    full = _batch(hs, COUNTS)
    _feed(tap, [full])

    def run_partition(groups, feed_orders):
        """Each group = one rank; it feeds its experts one call per expert, in the given order."""
        gsum = torch.zeros(E, dtype=torch.float64)
        n = torch.zeros(E, dtype=torch.long)
        for members, order in zip(groups, feed_orders):
            t = OnlineExpertTap(ex, device="cpu")
            for e in order:
                if COUNTS[e] == 0:
                    continue
                ct = torch.zeros(E, dtype=torch.long)
                ct[e] = COUNTS[e]
                rows = _expert_slice(full, COUNTS, e)
                _feed(t, [(hs, rows[0], rows[1], rows[2], rows[3], ct, torch.cumsum(ct, 0))])
            gsum += t.gsum
            n += t.n
        return gsum, n

    g1, n1 = run_partition([{0, 3, 6}, {1, 4, 7}, {2, 5}],
                           [[0, 6, 3], [7, 1, 4], [2, 5]])
    g2, n2 = run_partition([{2, 5, 7}, {0}, {1, 3, 4, 6}],
                           [[7, 5, 2], [0], [6, 1, 3, 4]])
    assert torch.equal(tap.gsum, g1), "claim partition 1 changed gsum bitwise"
    assert torch.equal(tap.gsum, g2), "claim partition 2 changed gsum bitwise"
    assert torch.equal(tap.n, n1) and torch.equal(tap.n, n2)
    for e, c in enumerate(COUNTS):
        if c == 0:
            assert float(tap.gsum[e]) == 0.0


def test_gsum_matches_row_order_accumulation_up_to_reassociation():
    """New slice sums must equal the historical serial row-order accumulation
    up to fp64 reassociation (and be exact for the integer bookkeeping)."""
    ex = _TinyExperts()
    hs = torch.randn((T, D), generator=torch.Generator(device="cpu").manual_seed(3))
    tap = OnlineExpertTap(ex, device="cpu")
    full = _batch(hs, COUNTS)
    rets = _feed(tap, [full])
    x, h, tok, w, counts_t, offs = full[1:]
    ref = _serial_ref(w, torch.repeat_interleave(torch.arange(E), counts_t))
    for e, c in enumerate(COUNTS):
        if c == 0:
            assert float(tap.gsum[e]) == 0.0
            continue
        rel = abs(float(tap.gsum[e]) - ref[e]) / max(abs(ref[e]), 1e-300)
        assert rel < 1e-12, f"expert {e}: gsum {float(tap.gsum[e])!r} vs serial {ref[e]!r}"
    assert torch.equal(tap.n, counts_t)
    assert torch.equal(rets[0], counts_t)


def test_gsum_bitwise_invariant_with_valid_mask_and_pw():
    """valid_mask compaction + position weights: same bitwise invariance, and the
    weighted values must match a manual serial reference."""
    g = torch.Generator(device="cpu").manual_seed(11)
    vm = torch.rand((T,), generator=g) > 0.4
    pw = torch.rand((T,), generator=g) + 0.25
    hs = torch.randn((T, D), generator=torch.Generator(device="cpu").manual_seed(3))
    full = _batch(hs, COUNTS)
    x, h, tok, w, counts_t, offs = full[1:]

    tap_a = OnlineExpertTap(ex := _TinyExperts(), device="cpu")
    _feed(tap_a, [full], pw=pw, valid_mask=vm)

    keep = vm[tok]
    surv_counts = torch.bincount(torch.repeat_interleave(torch.arange(E), counts_t)[keep],
                                 minlength=E)[:E].tolist()

    def partition(groups):
        gsum = torch.zeros(E, dtype=torch.float64)
        n = torch.zeros(E, dtype=torch.long)
        for members in groups:
            t = OnlineExpertTap(ex, device="cpu")
            for e in members:
                if surv_counts[e] == 0:
                    continue
                ct = torch.zeros(E, dtype=torch.long)
                ct[e] = surv_counts[e]
                rows = _expert_slice(full, COUNTS, e)
                surv = keep[_start(COUNTS, e):_start(COUNTS, e) + COUNTS[e]]
                _feed(t, [(hs, rows[0][surv], rows[1][surv], rows[2][surv],
                           rows[3][surv], ct, torch.cumsum(ct, 0))],
                      pw=pw, valid_mask=vm)
            gsum += t.gsum
            n += t.n
        return gsum, n

    g1, n1 = partition([{0, 2, 5, 7}, {1, 3, 4, 6}])
    g2, n2 = partition([{3}, {0, 1, 6}, {2, 4, 5, 7}])
    assert torch.equal(tap_a.gsum, g1) and torch.equal(tap_a.gsum, g2)
    assert torch.equal(tap_a.n, n1) and torch.equal(tap_a.n, n2)
    assert tap_a.n.tolist() == surv_counts

    # manual reference: surviving rows, w * pw[tok] in fp32, serial f64 accumulation
    w_w = (w * pw[tok])
    ref = [0.0] * E
    for r in range(int(counts_t.sum())):
        if bool(keep[r]):
            ref[_expert_of_row(r)] += float(w_w[r])
    for e, c in enumerate(surv_counts):
        if c == 0:
            assert float(tap_a.gsum[e]) == 0.0
            continue
        rel = abs(float(tap_a.gsum[e]) - ref[e]) / max(abs(ref[e]), 1e-300)
        assert rel < 1e-12, f"expert {e}: {float(tap_a.gsum[e])!r} vs serial {ref[e]!r}"


def test_gsum_topup_mask_bitwise_invariant_and_scatter_equivalence():
    """Top-up calls (MoE coverage machinery, topup_mask): the guarded per-expert slice
    sums must reproduce exactly the row set the old top-up scatter summed -- kept
    experts get their full row slice, masked experts are untouched -- and stay
    bitwise-stable across claim partitions. Shared priors (Hall/Ad/N/Wsum) stay
    untouched and the ``n`` bookkeeping keeps the tm-scaled counts."""
    ex = _TinyExperts()
    hs = torch.randn((T, D), generator=torch.Generator(device="cpu").manual_seed(5))
    tm = torch.tensor([1, 0, 1, 1, 0, 1, 0, 1], dtype=torch.bool)
    full = _batch(hs, COUNTS)
    x, h, tok, w, counts_t, offs = full[1:]

    tap = OnlineExpertTap(ex, device="cpu")
    ret = tap.feed_from_dispatch(*full, topup_mask=tm)

    # tm-scaled return + n bookkeeping; shared priors untouched
    assert torch.equal(ret, counts_t * tm.to(dtype=torch.long))
    assert torch.equal(tap.n, counts_t * tm.to(dtype=torch.long))
    fresh = OnlineExpertTap(ex, device="cpu")
    assert torch.equal(tap.Hall, fresh.Hall)
    assert torch.equal(tap.Ad, fresh.Ad)
    assert tap.N == 0 and tap.Wsum is None

    # kept experts: serial row-order reference up to fp64 reassociation; masked: zero
    idx = torch.repeat_interleave(torch.arange(E), counts_t)
    ref = _serial_ref(w, idx)
    for e in range(E):
        if not bool(tm[e]):
            assert float(tap.gsum[e]) == 0.0, f"masked expert {e} got a gsum update"
            continue
        rel = abs(float(tap.gsum[e]) - ref[e]) / max(abs(ref[e]), 1e-300)
        assert rel < 1e-12, f"expert {e}: gsum {float(tap.gsum[e])!r} vs serial {ref[e]!r}"

    def run_partition(groups, orders):
        gsum = torch.zeros(E, dtype=torch.float64)
        n = torch.zeros(E, dtype=torch.long)
        for members, order in zip(groups, orders):
            t = OnlineExpertTap(ex, device="cpu")
            for e in order:
                if COUNTS[e] == 0 or not bool(tm[e]):
                    continue
                ct = torch.zeros(E, dtype=torch.long)
                ct[e] = COUNTS[e]
                rows = _expert_slice(full, COUNTS, e)
                t.feed_from_dispatch(hs, rows[0], rows[1], rows[2], rows[3], ct,
                                     torch.cumsum(ct, 0), topup_mask=tm)
            gsum += t.gsum
            n += t.n
        return gsum, n

    g1, n1 = run_partition([{0, 3, 6}, {1, 4, 7}, {2, 5}], [[0, 6, 3], [7, 1, 4], [2, 5]])
    g2, n2 = run_partition([{2, 5, 7}, {0}, {1, 3, 4, 6}], [[7, 5, 2], [0], [6, 1, 3, 4]])
    assert torch.equal(tap.gsum, g1), "top-up claim partition 1 changed gsum bitwise"
    assert torch.equal(tap.gsum, g2), "top-up claim partition 2 changed gsum bitwise"
    assert torch.equal(tap.n, n1) and torch.equal(tap.n, n2)


def test_gsum_topup_only_without_mask_partition_invariant():
    """topup_only=True without a mask = all experts unresolved (module docstring):
    the full gsum/n update flows through the same guarded slice path, shared
    priors stay untouched, and the result is bitwise-stable across claim
    partitions."""
    ex = _TinyExperts()
    hs = torch.randn((T, D), generator=torch.Generator(device="cpu").manual_seed(9))
    full = _batch(hs, COUNTS)
    x, h, tok, w, counts_t, offs = full[1:]

    tap = OnlineExpertTap(ex, device="cpu")
    ret = tap.feed_from_dispatch(*full, topup_only=True)

    fresh = OnlineExpertTap(ex, device="cpu")
    assert torch.equal(tap.Hall, fresh.Hall)
    assert tap.N == 0 and tap.Wsum is None
    assert torch.equal(tap.n, counts_t)
    assert torch.equal(ret, counts_t)

    def run_partition(groups, orders):
        gsum = torch.zeros(E, dtype=torch.float64)
        n = torch.zeros(E, dtype=torch.long)
        for members, order in zip(groups, orders):
            t = OnlineExpertTap(ex, device="cpu")
            for e in order:
                if COUNTS[e] == 0:
                    continue
                ct = torch.zeros(E, dtype=torch.long)
                ct[e] = COUNTS[e]
                rows = _expert_slice(full, COUNTS, e)
                t.feed_from_dispatch(hs, rows[0], rows[1], rows[2], rows[3], ct,
                                     torch.cumsum(ct, 0), topup_only=True)
            gsum += t.gsum
            n += t.n
        return gsum, n

    g1, n1 = run_partition([{0, 3, 6}, {1, 4, 7}, {2, 5}], [[0, 6, 3], [7, 1, 4], [2, 5]])
    g2, n2 = run_partition([{2, 5, 7}, {0}, {1, 3, 4, 6}], [[7, 5, 2], [0], [6, 1, 3, 4]])
    assert torch.equal(tap.gsum, g1) and torch.equal(tap.gsum, g2)
    assert torch.equal(tap.n, n1) and torch.equal(tap.n, n2)
