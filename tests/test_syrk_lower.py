# SPDX-License-Identifier: Apache-2.0
"""Lower-triangle Gram accumulation (fitq.convert.syrk.gram_lower_add_ / mirror_lower_) and its use for the
activation sums of ExpertTap: the sums of adding both halves on every call, also across a saved and a restored state."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert import capture, syrk
from fitq.convert.capture import ExpertTap

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _rows(n, d, seed, dtype, device):
    return torch.randn(n, d, generator=torch.Generator().manual_seed(seed)).to(device=device, dtype=dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("d", [7, 512, 1100, 4160])
def test_lower_updates_then_mirror_equal_full_updates(device, dtype, d, monkeypatch):
    monkeypatch.setattr(syrk, "_LOWER_ROWS", 192)
    monkeypatch.setattr(syrk, "_LOWER_MIN_D", 0)
    full = torch.zeros(d, d, dtype=torch.float64, device=device)
    low = torch.full_like(full, 3.0).triu_(1)   # stale values above the diagonal must not matter
    sizes = (3, 70, 600, 2100) if (device == "cuda" and d > 512) else (3, 70)   # 2100 rows: the Triton kernel for wide inputs
    symmetric = True
    for i, n in enumerate(sizes):
        X = _rows(n, d, 10 * d + i, dtype, device)
        G = syrk.syrk_gram(X, psd_tol=None)
        symmetric = symmetric and torch.equal(G, G.T)
        full.add_(G)
        syrk.gram_lower_add_(low, X)
    assert torch.equal(torch.tril(low), torch.tril(full))
    want = torch.tril(full) + torch.tril(full, -1).T
    assert torch.equal(syrk.mirror_lower_(low), want)
    assert torch.equal(syrk.mirror_lower_(low), want)   # a second mirror changes nothing
    if symmetric:   # equal halves in every Gram: nothing changes against full updates
        assert torch.equal(low, full)


def test_mirror_copies_without_arithmetic():
    H = torch.zeros(5, 5, dtype=torch.float64)
    H[3, 1], H[4, 0], H[2, 2] = -0.0, float("nan"), 7.0
    syrk.mirror_lower_(H)
    assert torch.signbit(H[1, 3]) and H[1, 3] == 0 and torch.isnan(H[0, 4]) and H[2, 2] == 7.0


class _Experts(nn.Module):
    def __init__(self, E=3, I=40, D=12):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(E, I, D, generator=g))
        self.down_proj = nn.Parameter(torch.randn(E, D, I, generator=g))

    def _apply_gate(self, h):
        return F.relu(h).square()


def _feed(tap, calls):
    for ci, (x, ids, w) in enumerate(calls):
        tap.feed(x, ids, w, call_idx=ci)


def _calls(n_calls=5, E=3, D=12):
    g = torch.Generator().manual_seed(3)
    out = []
    for _ in range(n_calls):
        x = torch.randn(24, D, generator=g)
        ids = torch.stack([torch.randperm(E, generator=g)[:2] for _ in range(24)])
        out.append((x, ids, torch.rand(24, 2, generator=g) + 0.1))
    return out


def _same(a: dict, b: dict):
    assert a.keys() == b.keys()
    for k in a:
        if torch.is_tensor(a[k]):
            assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
        elif isinstance(a[k], dict):   # the firing flags
            _same(a[k], b[k])
        else:
            assert a[k] == b[k], k


@pytest.mark.parametrize("symmetric", [True, False])
def test_expert_tap_sums_are_those_of_full_updates(symmetric, monkeypatch):
    """Grams with equal halves (the kernel's): the bits of full updates. Small CPU products can differ between
    the halves in the last bit; then the lower triangle has the bits of full updates and the upper one mirrors it."""
    monkeypatch.setattr(syrk, "_LOWER_ROWS", 16)
    monkeypatch.setattr(syrk, "_LOWER_MIN_D", 0)
    real = syrk.syrk_gram
    if symmetric:
        monkeypatch.setattr(syrk, "syrk_gram", lambda X, **k: (lambda G: torch.tril(G) + torch.tril(G, -1).T)(real(X, **k)))

    def run(lower: bool, upto=None, state=None):
        with monkeypatch.context() as m:
            if not lower:   # both halves on every call, as before; reading then mirrors sums that are already complete
                m.setattr(capture, "_gram_add_lower", lambda H, X: H.add_(capture._gram(X)))
            tap = ExpertTap(_Experts(), [0, 1, 2], route_cache={}, device="cpu")
            if state is not None:
                tap.load_state(state)
            calls = _calls()
            _feed(tap, calls[:upto] if state is None else calls[2:])
        return tap

    got, want = run(True), run(False)
    assert got._ad_stale and not torch.equal(got._ad, want._ad)   # above the diagonal nothing was added yet
    assert torch.equal(got.Ad, want.Ad) and torch.equal(got.Ad, got.Ad.transpose(1, 2)) and not got._ad_stale
    for packed in (True, False):
        _same(run(True).save_state(packed_triu=packed), run(False).save_state(packed_triu=packed))
    part = run(True, upto=2).save_state(packed_triu=False)
    _same(run(True, state=part).result(), want.result())
    _same(got.result(), run(False).result())
    assert got.Ad is None


def test_feed_builds_no_graph_over_parameters_that_require_grad():
    ex, seen = _Experts(), []
    assert ex.gate_up_proj.requires_grad
    gate = ex._apply_gate
    ex._apply_gate = lambda h: (seen.append(h.requires_grad), gate(h))[1]
    tap = ExpertTap(ex, [0, 1, 2], route_cache={}, device="cpu")
    _feed(tap, _calls(2))
    assert seen and not any(seen)   # activations without grad: a table-backed gate takes its fast path
    for acc in (tap.Ad, tap.R, tap.Rd, tap.Hall):
        assert acc.grad_fn is None and not acc.requires_grad
    assert all(t.grad_fn is None for t in tap.result().values() if torch.is_tensor(t))


@pytest.mark.parametrize("device", DEVICES)
def test_gram_lower_add_width_threshold(device, monkeypatch):
    """D <= 2048 uses full H.add_(syrk_gram(...)) with zero lower-triangle overhead; D >= 4096 uses lower-only parity."""
    assert syrk._LOWER_MIN_D == 4096

    triton_layouts = []
    real_triton_syrk = syrk.triton_syrk

    def spy_triton_syrk(X, *, out=None, layout="sym"):
        triton_layouts.append((int(X.shape[-1]), layout))
        return real_triton_syrk(X, out=out, layout=layout)

    monkeypatch.setattr(syrk, "triton_syrk", spy_triton_syrk)

    # Small / medium expert widths (D <= 2048): full update, returns False, never calls layout="lower"
    for d in (768, 2048):
        X = _rows(64, d, 100 + d, torch.bfloat16, device)
        want = torch.zeros(d, d, dtype=torch.float64, device=device)
        got = torch.zeros(d, d, dtype=torch.float64, device=device)
        want.add_(syrk.syrk_gram(X, psd_tol=None))
        stale = syrk.gram_lower_add_(got, X)
        assert stale is False
        assert torch.equal(got, want)
    assert all(layout != "lower" for d_val, layout in triton_layouts if d_val <= 2048)

    # Wide matrices (D >= 4096): lower-triangle path, returns True, upper sentinel untouched until mirror_lower_
    d = 4096
    X = _rows(64, d, 500, torch.bfloat16, device)
    full = torch.zeros(d, d, dtype=torch.float64, device=device)
    low = torch.full_like(full, 3.0).triu_(1)
    full.add_(syrk.syrk_gram(X, psd_tol=None))
    stale = syrk.gram_lower_add_(low, X)
    assert stale is True
    assert float(low[0, d - 1].item()) == 3.0  # upper triangle untouched before mirror
    assert torch.equal(torch.tril(low), torch.tril(full))
    want_sym = torch.tril(full) + torch.tril(full, -1).T
    assert torch.equal(syrk.mirror_lower_(low), want_sym)
