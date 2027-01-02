# SPDX-License-Identifier: Apache-2.0
"""--clean-dead empirical: per-neuron output shares, from the accumulator to the written package."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from fitq.convert import capture
from fitq.convert import clean_dead as cd
from fitq.convert import clean_dead_shares as cds
from fitq.convert import expert_fired as ef
from fitq.convert.expert_tap_fast import OnlineExpertTap, PrecomputedExpertGrams
from fitq.format.container import MANIFEST_NAME, read as fitq_read
from fitq.verify import verify_target
from tests.test_clean_dead_convert import _convert, _swiglu
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _make_calib_dir,
    _make_tiny_moe_ling3,
    _stub_transformers_version_if_missing,
    cpu_trellis,
)

I = 384   # three 128-neuron blocks per expert
P = "model.layers.1.mlp.experts."


@pytest.fixture(autouse=True)
def _share_rule_alone(monkeypatch):
    """These tests pin what the shares decide; the weight limit has its own tests. No command can switch the limit
    off, so it is set so high here that every neuron with a non-zero down column counts as small (the models of
    these tests have experts whose 90th-percentile column norm is above zero; a neuron with an all-zero column is
    dead by its weights whatever the rule says)."""
    monkeypatch.setattr(cd, "DEFAULT_WEIGHT_LIMIT", 1e30)


# ----------------------------------------------------------------------------------------------------------------------
# The accumulator, the two measurements, the floor
# ----------------------------------------------------------------------------------------------------------------------
def test_the_larger_share_of_two_phases_counts():
    a = torch.tensor([0.5, 0.0, 0.0, float("inf")])
    b = torch.tensor([0.25, 0.0, 0.125, 1.0])
    assert cds.merge_phases(a, b).tolist() == [0.5, 0.0, 0.125, float("inf")]
    assert cds.merge_phases(a, None) is a and cds.merge_phases(None, b) is b
    assert torch.isnan(cds.merge_phases(torch.tensor([float("nan")]), torch.tensor([1.0]))).all()
    with pytest.raises(cds.CleanDeadSharesError):
        cds.merge_phases(a, b[:3])


def test_floor_counts_only_really_routed_tokens():
    out = {"L3.mlp.experts.1": cd.Measured(torch.ones(4), 9, 6)}      # left by an earlier pass over the same expert
    acc = cds.ShareAccum(3, 4, down=lambda j: torch.eye(4))    # y = h: a lone firing neuron has share 1
    acc.note(0, torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 6))
    acc.note(1, torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 2))       # (a statistics pass never notes its top-up rows)
    acc.note(2, torch.zeros((0, 4)))                            # a call that routes nothing to the expert
    assert acc.share.tolist() == [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0.0] * 4] and acc.routed.tolist() == [6, 2, 0]
    phase1 = torch.zeros((8, 4))
    phase1[5, 3], phase1[5, 0] = 0.25, 0.5
    sink = cds.ShareSink(out, "L3.mlp.experts", min_routed=6, phase1=phase1)
    sink.deposit([5, 1, 2], acc.state())
    # every expert has its entry with its really routed tokens and the floor; the rule marks nothing under the floor
    assert {k[-1]: (m.tokens, m.min_tokens) for k, m in out.items()} == {"5": (6, 6), "1": (2, 6), "2": (0, 6)}
    assert out["L3.mlp.experts.5"].share.tolist() == [1.0, 0.0, 0.0, 0.25]     # the larger of the two phases
    live = torch.ones(4, dtype=torch.bool)
    marks = {k[-1]: cd.marked(m.share, live, epsilon=0.0, tokens=m.tokens, min_tokens=m.min_tokens).tolist() for k, m in out.items()}
    assert marks == {"5": [1, 2], "1": [], "2": []}     # expert 1: 2 routed tokens < 6; expert 2: no token
    assert sink.seen == {5: True, 1: False, 2: False}
    sink.release()
    assert out == {}
    # statistics measured without shares cannot decide anything
    for state in (None, {"routed": acc.routed}):
        with pytest.raises(cds.CleanDeadSharesError, match="carry no output shares"):
            cds.check_state(state, (3, 4), what="saved sums")
    with pytest.raises(cds.CleanDeadSharesError, match="carry no output shares"):
        sink.no_shares("precomputed expert sums")
    assert cds.phase1_layer_key("L12") == "12" and cds.phase1_layer_key("MTP", "layers.0.") == "mtp.0"


# ----------------------------------------------------------------------------------------------------------------------
# The statistics passes
# ----------------------------------------------------------------------------------------------------------------------
def _stub_experts(E: int = 4, D: int = 16, W: int = 12, *, gated: bool = True, seed: int = 3):
    g = torch.Generator().manual_seed(seed)
    gu = torch.randn((E, (2 if gated else 1) * W, D), generator=g) * 0.3
    ex = types.SimpleNamespace(num_experts=E, gate_up_proj=gu, down_proj=torch.randn((E, D, W), generator=g) * 0.3,
                               act_fn=F.silu, _experts_gated=gated)
    if not gated:
        ex._apply_gate = lambda z: F.relu(z) ** 2
    return ex


def _attach(ex, key: str = "L0.mlp.experts", min_routed: int = 1, phase1=None):
    out: dict = {}
    sink = cds.ShareSink(out, key, min_routed=min_routed, phase1=phase1)
    setattr(ex, cds.SINK_ATTR, sink)
    return out, sink


def _calls(E: int, D: int, n_calls: int = 3, T: int = 20, K: int = 2, seed: int = 9):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_calls):
        idx = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
        out.append((torch.randn((T, D), generator=g), idx, torch.rand((T, K), generator=g) + 0.1))
    return out


def _reference(ex, calls, gated: bool = True):
    """Which neurons are non-zero on a token routed to their expert, and the routed tokens per expert."""
    E, W = ex.gate_up_proj.shape[0], ex.down_proj.shape[2]
    fired, n = torch.zeros((E, W), dtype=torch.bool), torch.zeros(E, dtype=torch.long)
    for x, idx, _w in calls:
        for e in range(E):
            rows = (idx == e).any(dim=1)
            z = F.linear(x[rows], ex.gate_up_proj[e])
            h = F.silu(z[:, :W]) * z[:, W:] if gated else F.relu(z) ** 2
            fired[e] |= (h != 0).any(dim=0)
            n[e] += int(rows.sum())
    return fired, n


@pytest.mark.parametrize("gated", [True, False])
def test_expert_tap_shares_equal_those_of_a_plain_forward_over_routed_tokens(gated: bool):
    E, D, W = 4, 16, 12
    ex = _stub_experts(E, D, W, gated=gated)
    if gated:
        ex.gate_up_proj[1, W + 3] = 0.0          # zero up row: h is exactly zero
        ex.gate_up_proj[2, W + 5] = 1e-30        # fires with a magnitude whose square underflows
    calls = _calls(E, D) if gated else _calls(E, D, n_calls=1, T=3)
    out, sink = _attach(ex)
    tap = capture.ExpertTap(ex, [0, 1, 2, 3], device="cpu")
    for ci, (x, idx, w) in enumerate(calls):
        tap.feed(x, idx, w, call_idx=ci)
    rd_diag = torch.diagonal(tap.Rd, dim1=1, dim2=2).clone()
    eres = tap.result()
    assert sorted(eres) == ["Ad", "Hall", "R", "Rd", "experts", "gbar", "n", "ntok"]     # the result is as before
    ref, n = _reference(ex, calls, gated)
    got = torch.stack([out[f"L0.mlp.experts.{e}"].share for e in range(E)])
    assert torch.equal(got != 0, ref)        # a neuron has a share where it fired (no underflow at these sizes)
    for e in range(E):                       # and the share is the one of a plain forward over the expert's tokens
        want = torch.zeros(W)
        for x, idx, _w in calls:
            rows = (idx == e).any(dim=1)
            z = F.linear(x[rows], ex.gate_up_proj[e])
            h = F.silu(z[:, :W]) * z[:, W:] if gated else F.relu(z) ** 2
            y = F.linear(h, ex.down_proj[e])
            sh = h.abs() * ex.down_proj[e].norm(dim=0) / y.norm(dim=1, keepdim=True)
            want = torch.maximum(want, torch.where(h == 0, torch.zeros(()), sh).amax(dim=0))
        assert torch.allclose(got[e], want, rtol=1e-5, atol=0), f"expert {e}"
    assert [out[f"L0.mlp.experts.{e}"].tokens for e in range(E)] == n.tolist() and all(sink.seen.values())
    if gated:
        assert not bool(ref[1, 3]) and bool(ref[2, 5])
        assert float(rd_diag[2, 5]) == 0.0       # the sum of squares calls the firing neuron dead
    else:
        assert int((~ref).sum()) > 0             # relu: some neuron stays silent on its expert's tokens


def _feed(tap, x, idx, w, ci, *, topup: bool) -> None:
    if isinstance(tap, OnlineExpertTap):
        tap.feed_fallback(x, idx, w, topup_only=topup)
    else:
        tap.feed(x, idx, w, call_idx=ci, **({"topup_quota": 100} if topup else {}))


@pytest.mark.parametrize("online", [False, True])
def test_top_up_rows_never_enter_a_share_or_the_token_count(online: bool, tmp_path: Path):
    """Coverage top-up on: a neuron that only matters on a top-up token is judged by its normal tokens alone, and
    the shares with top-up rows present are the shares without them."""
    E, D, W = 3, 8, 4
    ex = _stub_experts(E, D, W, gated=False, seed=5)
    ex.gate_up_proj.zero_()
    ex.gate_up_proj[0, 0, 0] = 1.0      # neuron 0 of expert 0 fires when x[0] > 0
    ex.gate_up_proj[0, 1, 1] = 1.0      # neuron 1 of expert 0 fires when x[1] > 0
    ex.gate_up_proj[0, 2, 0] = 0.5      # neuron 2 of expert 0: small on normal tokens,
    ex.gate_up_proj[0, 2, 1] = 9.0      # large on the top-up rows
    base = torch.zeros((4, D))
    base[:, 0] = 1.0
    top = torch.zeros((5, D))
    top[:, 0], top[:, 1] = 0.1, 1.0
    idx0 = torch.tensor([[0, 1]] * 4)
    idx1 = torch.tensor([[0, 2]] * 5)

    def run(with_top_up: bool):
        out, sink = _attach(ex, min_routed=4)
        tap = OnlineExpertTap(ex, device="cpu", shares=True) if online else capture.ExpertTap(ex, [0, 1, 2], device="cpu")
        _feed(tap, base, idx0, torch.ones((4, 2)), 0, topup=False)
        if with_top_up:
            _feed(tap, top, idx1, torch.ones((5, 2)), 1, topup=True)
        if online:
            grams = tap.to_precomputed(n_calls=2, spill_dir=tmp_path / f"spill{int(with_top_up)}")
            grams.share_sink = sink
            grams.extract_subset([0, 1, 2], "cpu")
            fired = grams.fired["fired"]
        else:
            fired = tap.save_state()["fired"]["fired"]
            tap.result()
        return out, sink, fired

    out, sink, fired = run(True)
    assert sink.seen == {0: True, 1: True, 2: False}
    assert [out[f"L0.mlp.experts.{e}"].tokens for e in range(3)] == [4, 4, 0]
    from fitq.convert import expert_fired as _ef
    assert _ef.unpack(fired, W)[0].tolist() == [True, True, True, False]  # the report's flags see the top-up rows
    share = out["L0.mlp.experts.0"].share
    assert (share != 0).tolist() == [True, False, True, False]       # neuron 1 matters on top-up rows only: share 0
    low = out["L0.mlp.experts.2"]                 # top-up rows alone do not reach the floor and give no share
    assert (low.tokens, low.min_tokens) == (0, 4) and not bool(low.share.any())
    plain, _, _ = run(False)
    assert all(torch.equal(out[k].share, plain[k].share) for k in out) and sorted(out) == sorted(plain)
    # the rule therefore marks neuron 1 at epsilon 0, and neuron 2 by its small normal share once epsilon allows it
    live = torch.ones(W, dtype=torch.bool)
    assert cd.marked(share, live, epsilon=0.0, tokens=4, min_tokens=4).tolist() == [1, 3]
    assert float(share[2]) < float(share[0])
    assert cd.marked(share, live, epsilon=float(share[2]), tokens=4, min_tokens=4).tolist() == [1, 3, 2]


def test_shares_survive_a_saved_tap_state_and_a_state_without_shares_is_refused():
    E, D, W = 4, 16, 12
    ex = _stub_experts(E, D, W)
    calls = _calls(E, D, n_calls=4)
    out, sink = _attach(ex)
    first = capture.ExpertTap(ex, [1, 2], device="cpu")
    for ci, (x, idx, w) in enumerate(calls[:2]):
        first.feed(x, idx, w, call_idx=ci)
    state = first.save_state()
    assert set(state["shares"]) == {"share", "routed"} and out == {}
    second = capture.ExpertTap(ex, [1, 2], device="cpu")
    second.load_state(torch.load(_roundtrip(state), weights_only=False))
    for ci, (x, idx, w) in enumerate(calls[2:]):
        second.feed(x, idx, w, call_idx=ci)
    second.result()
    ref, n = _reference(ex, calls)
    assert torch.equal(out["L0.mlp.experts.1"].share != 0, ref[1]) and torch.equal(out["L0.mlp.experts.2"].share != 0, ref[2])
    assert out["L0.mlp.experts.1"].tokens == int(n[1]) and out["L0.mlp.experts.2"].tokens == int(n[2])
    whole = capture.ExpertTap(ex, [1, 2], device="cpu")         # the shares of an uninterrupted pass
    for ci, (x, idx, w) in enumerate(calls):
        whole.feed(x, idx, w, call_idx=ci)
    one = {k: v.share.clone() for k, v in out.items()}
    whole.result()
    assert all(torch.equal(out[k].share, one[k]) for k in one)
    # a state saved without the mode carries no shares: resuming from it would silently lose the earlier tokens
    setattr(ex, cds.SINK_ATTR, None)
    plain = capture.ExpertTap(ex, [1, 2], device="cpu")
    plain.feed(*calls[0], call_idx=0)
    old = plain.save_state()
    assert "shares" not in old and old["fired"] is not None      # the report's flags are there in every mode
    setattr(ex, cds.SINK_ATTR, sink)
    with pytest.raises(cds.CleanDeadSharesError, match="carry no output shares"):
        capture.ExpertTap(ex, [1, 2], device="cpu").load_state(old)


def _roundtrip(obj):
    import io

    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return buf


def test_online_sums_measure_keep_and_hand_over_the_shares(tmp_path: Path):
    """The capture-fused accumulator (used on CUDA) driven on the CPU: its fallback feed and its dispatch feed, the
    shares through an index file, and a subset handed to the sink."""
    E, D, W = 4, 16, 12
    ex = _stub_experts(E, D, W)
    ex.gate_up_proj[3, W + 2] = 0.0
    calls = _calls(E, D, n_calls=3)
    out, sink = _attach(ex)
    on = OnlineExpertTap(ex, device="cpu", shares=True)
    x, idx, w = calls[0]
    on.feed_fallback(x, idx, w)
    for x, idx, w in calls[1:]:          # as the grouped dispatch hands them over: rows sorted by expert
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        tok = order // idx.shape[1]
        counts = torch.bincount(flat, minlength=E)
        h = torch.cat([F.silu(z[:, :W]) * z[:, W:] for z in
                       (F.linear(x[tok[flat[order] == e]], ex.gate_up_proj[e]) for e in range(E))])
        on.feed_from_dispatch(x, x[tok], h, tok, w.reshape(-1)[order], counts, torch.cumsum(counts, 0))
    grams = on.to_precomputed(n_calls=len(calls), spill_dir=tmp_path / "spill")
    ref, n = _reference(ex, calls)
    assert torch.equal(grams.shares["share"] != 0, ref) and grams.shares["routed"].tolist() == n.tolist()
    cp = tmp_path / "L000.calls.pt"
    grams.write_index(cp)
    loaded = capture.load_calls(cp)
    assert isinstance(loaded, PrecomputedExpertGrams) and loaded.share_sink is None
    loaded.share_sink = sink
    loaded.extract_subset([3, 1], "cpu")
    assert sorted(out) == ["L0.mlp.experts.1", "L0.mlp.experts.3"]
    assert torch.equal(out["L0.mlp.experts.3"].share != 0, ref[3]) and not bool(ref[3, 2])
    assert torch.equal(out["L0.mlp.experts.3"].share, grams.shares["share"][3])
    # sums written without shares (another mode, or merged from capture slices) are refused, never read as "share 0"
    plain = OnlineExpertTap(ex, device="cpu")
    plain.feed_fallback(*calls[0])
    bare = plain.to_precomputed(n_calls=1)
    assert bare.shares is None
    bare.extract_subset([0], "cpu")
    bare.share_sink = sink
    with pytest.raises(cds.CleanDeadSharesError, match="carry no output shares"):
        bare.extract_subset([0], "cpu")


def test_without_a_sink_no_accumulator_is_built(monkeypatch: pytest.MonkeyPatch):
    def boom(*a, **k):
        raise AssertionError("output shares computed outside --clean-dead empirical")

    monkeypatch.setattr(cds, "ShareAccum", boom)
    ex = _stub_experts()
    tap = capture.ExpertTap(ex, [0, 1, 2, 3], device="cpu")
    for ci, (x, idx, w) in enumerate(_calls(4, 16)):
        tap.feed(x, idx, w, call_idx=ci)
    assert "shares" not in tap.save_state()
    tap.result()
    on = OnlineExpertTap(ex, device="cpu")
    on.feed_fallback(*_calls(4, 16)[0])
    assert on.to_precomputed(n_calls=1).shares is None
    ctx = types.SimpleNamespace(clean_dead="zero", clean_dead_shares={}, settings=None)
    assert cds.attach(ex, ctx, "L0") is None and cds.sink_of(ex) is None
    off = cds.Converter(ctx, types.SimpleNamespace())
    assert off.on is False and off.attach(ex, "L0") is None and off.measured(len) is len


# ----------------------------------------------------------------------------------------------------------------------
# Through the converter
# ----------------------------------------------------------------------------------------------------------------------
class _Spy:
    """Records what the converter's statistics pass is fed, the firing flags it keeps for the report (``flags``:
    expert -> ``(fired [I], routed tokens)``) and the shares it hands to rounding."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.reset()
        feed, deposit, keep = capture.ExpertTap.feed, cds.ShareSink.deposit, ef.keep
        spy = self

        def spy_feed(tap, x, top_k_index, top_k_weights, pw=None, *, call_idx=None, **kw):
            spy.calls.setdefault(call_idx, (x.detach().cpu().clone(), top_k_index.detach().cpu().clone(), kw.get("topup_quota")))
            spy.gate_up = tap.ex.gate_up_proj.detach().cpu().clone()
            return feed(tap, x, top_k_index, top_k_weights, pw, call_idx=call_idx, **kw)

        def spy_deposit(sink, ids, state):
            for i, e in enumerate(ids):
                spy.shares[int(e)] = state["share"][i].clone()
                spy.routed[int(e)] = int(state["routed"][i])
            spy.keys.add(sink.key)
            return deposit(sink, ids, state)

        def spy_keep(work, rk, ex, ids, state):
            unpacked = ef.unpack(state["fired"].cpu(), state["width"])
            for i, e in enumerate(ids):
                spy.flags[int(e)] = (unpacked[i].clone(), int(state["routed"][i]))
            return keep(work, rk, ex, ids, state)

        monkeypatch.setattr(capture.ExpertTap, "feed", spy_feed)
        monkeypatch.setattr(cds.ShareSink, "deposit", spy_deposit)
        monkeypatch.setattr(ef, "keep", spy_keep)

    def reset(self) -> None:
        self.calls, self.flags, self.keys, self.gate_up, self.shares, self.routed = {}, {}, set(), None, {}, {}

    def routed_inputs(self, e: int) -> torch.Tensor:
        return torch.cat([x[(idx == e).any(dim=1)] for x, idx, _q in self.calls.values()]).float()

    def reference(self, e: int, limit: float = 0.25) -> torch.Tensor:
        """Activations ``[routed tokens, I]`` of expert ``e`` on its routed tokens, computed apart from the converter."""
        hs = []
        for x, idx, quota in self.calls.values():
            assert quota is None
            rows = (idx == e).any(dim=1)
            hs.append(_swiglu(F.linear(x[rows], self.gate_up[e].to(x.dtype)), limit))
        return torch.cat(hs)


def _plant_gate(t: dict, e: int, neurons: torch.Tensor, X: torch.Tensor, targets: torch.Tensor) -> None:
    """Give the gate rows of ``neurons`` of expert ``e`` the pre-activations ``targets [len(neurons), tokens]`` on the
    expert's routed inputs ``X`` (fewer tokens than input dimensions: an exact solution exists)."""
    Xd = X.double()
    w = torch.linalg.lstsq(Xd, targets.double().T).solution.T       # minimum-norm rows [len(neurons), D]
    assert float((w @ Xd.T - targets.double()).abs().max()) < 1e-3
    stored = w.to(t[P + f"{e}.gate_proj.weight"].dtype)
    # ... and the rows as they are stored (BF16) still give them: a target of -200 must stay far below the point
    # where the gate is exactly zero in FP32, and a target of 50 must stay a firing one
    got = (stored.double() @ Xd.T - targets.double()).abs().max()
    assert float(got) < 20.0, f"expert {e}: the stored gate rows miss their pre-activations by {float(got):.1f}"
    t[P + f"{e}.gate_proj.weight"][neurons] = stored


def _shares_file(path: Path, share: torch.Tensor, tokens, key: str = "1") -> Path:
    """A sensitivity stage's share file with ``share`` ``[E, I]`` as the largest shares of layer ``key``."""
    from fitq.budget import expert_contrib

    share = share.to(torch.float32)
    tokens = torch.as_tensor(tokens, dtype=torch.long).expand(share.shape[0]).clone()
    acc = expert_contrib.of_state({"max": share, "sumsq": share.double().square() * tokens[:, None], "tokens": tokens})
    return expert_contrib.save_file(path if path.suffix else path / cds.SHARES_FILE, {key: acc})


def _silent_phase1(tmp_path: Path, floor: int | None = None) -> list[str]:
    """The converter's options for a sensitivity stage that routed many tokens to every expert of layer 1 and saw
    every share at 0, and for epsilon 0: what the package keeps is decided by the converter's own pass, and a neuron
    goes exactly when it contributed nothing there. ``floor``: the token floor (default: the option's default)."""
    f = _shares_file(tmp_path / "silent", torch.zeros((4, I)), 1000)
    return ["--clean-dead-shares", str(f), "--clean-dead-epsilon", "0",
            *(["--clean-dead-min-tokens", str(floor)] if floor is not None else [])]


def _largest_columns(down: torch.Tensor, among: torch.Tensor, n: int) -> torch.Tensor:
    """The ``n`` neurons of the bool mask ``among`` with the largest columns of ``down`` ``[D, I]`` (equal norms:
    lowest index first): the ones a last block takes back from marked neurons whose shares are all equal."""
    idx = among.nonzero().flatten()
    return idx[torch.argsort(down.float().norm(dim=0)[idx].double(), descending=True, stable=True)][:n]


def _expected_blocks(live: torch.Tensor, fired: torch.Tensor | None, down: torch.Tensor) -> tuple[int, torch.Tensor]:
    keep = live if fired is None else live & fired
    n = cd.kept_blocks(int(keep.sum()), I)
    if fired is None:
        return n, cd.kept_order(keep, n * cd.BLOCK)
    return n, cd.kept_order(keep, n * cd.BLOCK, _largest_columns(down, live & ~fired, I))


@pytest.fixture
def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_trellis):
    """A tiny gated MoE model whose calibration inputs are known, with gate rows planted so that chosen neurons of
    two experts are silent on every token their expert gets, and three fire on exactly one token."""
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True, moe_intermediate_size=I)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=4, seq_len=16)
    spy = _Spy(monkeypatch)
    _convert(tmp_path, model_dir, calib_dir, "probe", [])      # the experts' inputs do not depend on their weights
    counts = [int(spy.routed_inputs(e).shape[0]) for e in range(4)]
    big = [e for e in range(4) if counts[e] == max(counts)]
    small = [e for e in range(4) if counts[e] < max(counts)]
    # exactly two experts at the floor: the tests count on a and b being the only ones judged
    assert len(big) == 2 and small and 0 < min(counts) and max(counts) < 64, counts
    a, b, c = big[0], big[1], small[0]
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    g = torch.Generator().manual_seed(11)
    plan: dict = {"floor": max(counts), "counts": counts, "a": a, "b": b, "c": c}
    # expert a: 140 silent neurons, 3 that fire on one token each, 10 with a zero down column
    perm = torch.randperm(I, generator=g)
    silent, once, dead = perm[:140], perm[140:143], perm[143:153]
    Xa = spy.routed_inputs(a)
    na = Xa.shape[0]
    _plant_gate(t, a, silent, Xa, -200.0 * (1.0 + torch.rand((140, na), generator=g)))
    tg = -200.0 * (1.0 + torch.rand((3, na), generator=g))
    tok = torch.randperm(na, generator=g)[:3]
    tg[torch.arange(3), tok] = 50.0
    _plant_gate(t, a, once, Xa, tg)
    t[P + f"{a}.down_proj.weight"][:, dead] = 0.0
    plan.update(silent=silent, once=once, dead=dead)
    # expert b: every neuron silent
    Xb = spy.routed_inputs(b)
    _plant_gate(t, b, torch.arange(I), Xb, -200.0 * (1.0 + torch.rand((I, Xb.shape[0]), generator=g)))
    # expert c (below the floor): 200 silent neurons that must stay
    Xc = spy.routed_inputs(c)
    plan["silent_c"] = torch.randperm(I, generator=g)[:200]
    _plant_gate(t, c, plan["silent_c"], Xc, -200.0 * (1.0 + torch.rand((200, Xc.shape[0]), generator=g)))
    save_file(t, str(f))
    monkeypatch.setattr(ef, "min_tokens", lambda d_in: plan["floor"])     # the floor of the report; the rule's is given
    plan["floor_argv"] = ["--clean-dead-min-tokens", str(plan["floor"])]
    spy.reset()
    return model_dir, calib_dir, spy, plan


def test_empirical_drops_exactly_the_never_fired_neurons_of_experts_above_the_floor(tmp_path: Path, planted):
    model_dir, calib_dir, spy, plan = planted
    a, b, c = plan["a"], plan["b"], plan["c"]
    out_z = _convert(tmp_path, model_dir, calib_dir, "zero", ["--clean-dead", "zero"])
    assert spy.shares == {} and spy.keys == set() and sorted(spy.flags) == [0, 1, 2, 3]     # flags: in every mode
    spy.reset()
    out_e = _convert(tmp_path, model_dir, calib_dir, "emp",
                     ["--clean-dead", "empirical", *_silent_phase1(tmp_path, plan["floor"])])

    # 1. the flags the converter recorded are the record of an independent forward, neuron for neuron, and a neuron
    #    has a share in rounding exactly where it fired and has a down column
    assert spy.keys == {"L1.mlp.experts"} and sorted(spy.flags) == sorted(spy.shares) == [0, 1, 2, 3]
    fired = {}
    for e in range(4):
        h = spy.reference(e)
        fired[e] = (h != 0).any(dim=0)
        got, routed = spy.flags[e]
        assert torch.equal(got, fired[e]), f"expert {e}"
        assert routed == spy.routed[e] == h.shape[0] == plan["counts"][e]
        has_column = torch.ones(I, dtype=torch.bool)
        if e == a:
            has_column[plan["dead"]] = False
        assert torch.equal(spy.shares[e] != 0, fired[e] & has_column), f"expert {e}"
        if e == a:      # the planted neurons behave as planted
            assert not bool(fired[e][plan["silent"]].any())
            assert ((h[:, plan["once"]] != 0).sum(dim=0) == 1).all()
            assert bool(fired[e][plan["dead"]].all())       # silent only through their zero down column
    assert int(fired[a].sum()) == I - 140 and int(fired[b].sum()) == 0
    assert not bool(fired[c][plan["silent_c"]].any()) and int(fired[c].sum()) == I - 200

    # 2. what the package keeps
    live = {e: torch.ones(I, dtype=torch.bool) for e in range(4)}
    live[a][plan["dead"]] = False
    above = [e for e in range(4) if plan["counts"][e] >= plan["floor"]]
    assert a in above and b in above and c not in above
    src = load_file(str(model_dir / "model.safetensors"))
    want = {e: _expected_blocks(live[e], fired[e] if e in above else None, src[P + f"{e}.down_proj.weight"]) for e in range(4)}
    assert want[a][0] == 2 and want[b][0] == 1 and want[c][0] == 3      # 234 live fired; none fired; below the floor
    assert int(want[a][1].numel()) == 256 and int(want[b][1].numel()) == 128
    man = json.loads((out_e / MANIFEST_NAME).read_text())
    meta = man["meta"]
    assert meta["required_features"] == [cd.FEATURE]
    assert meta[cd.FEATURE] == {"align_blocks": 1, "block": 128,
                                "layers": {"1": {"blocks": [want[e][0] for e in range(4)], "full_blocks": 3}}}
    tens = man["tensors"]
    src = load_file(str(model_dir / "model.safetensors"))
    with fitq_read(out_e) as re_, fitq_read(out_z) as rz:
        for e in range(4):
            n, order = want[e]
            w = 128 * n
            assert tens[f"{P}{e}.gate_up"]["shape"] == [2 * w, 64] and tens[f"{P}{e}.down"]["shape"] == [64, w]
            assert tens[tens[f"{P}{e}.down"]["sign_in"]]["n"] == w
            if e not in above or w == I and int(order.numel()) == I:
                # below the floor (or nothing to drop): exactly what the weight-only rule writes
                for k in ("gate_up", "down"):
                    assert torch.equal(re_.weight(f"{P}{e}.{k}"), rz.weight(f"{P}{e}.{k}")), f"expert {e} {k}"
                continue
            # kept neurons sit in their original order: every decoded down column is nearest to its own source column
            dn_s = src[P + f"{e}.down_proj.weight"].float()
            dn_q = re_.weight(f"{P}{e}.down")
            k = int(order.numel())
            ref = dn_s[:, order]
            assert float((dn_q[:, :k] - ref).norm() / ref.norm()) < 0.2
            cos = F.normalize(dn_q[:, :k], dim=0).T @ F.normalize(dn_s, dim=0)
            assert torch.equal(cos.argmax(dim=1), order), f"expert {e}: kept neurons are not {order.tolist()[:8]}..."
        # the never-fired neurons that fill expert a's last block are the ones with the largest down columns
        fill = _largest_columns(src[P + f"{a}.down_proj.weight"], live[a] & ~fired[a], 256 - int((live[a] & fired[a]).sum()))
        assert fill.tolist() != (live[a] & ~fired[a]).nonzero().flatten()[:22].tolist()      # not simply the first ones
        assert set(fill.tolist()) <= set(want[a][1].tolist()) and int(fill.numel()) == 22
        assert set(plan["once"].tolist()) <= set(want[a][1].tolist())       # one firing token is enough to stay
        assert not set(plan["dead"].tolist()) & set(want[a][1].tolist())
    verify_target(out_e, check_payloads=True)
    verify_target(out_z, check_payloads=True)
    # the weight-only run kept every neuron of a and b except a's ten zero columns: nothing got narrower there
    assert json.loads((out_z / MANIFEST_NAME).read_text())["meta"].get(cd.FEATURE) is None


def test_shares_of_the_sensitivity_stage_are_taken_in(tmp_path: Path, planted):
    model_dir, calib_dir, spy, plan = planted
    a, b = plan["a"], plan["b"]
    # the sensitivity stage saw 100 of expert a's silent neurons fire, and neuron 300 of expert b
    p1 = torch.zeros((4, I), dtype=torch.bool)
    p1[a, plan["silent"][:100]] = True
    p1[b, 300] = True
    sens = tmp_path / "sensitivity"
    _shares_file(sens, p1.float() * 0.5, 1000)          # a neuron that fired there had half its expert's output once
    out = _convert(tmp_path, model_dir, calib_dir, "emp_p1",
                   ["--clean-dead", "empirical", "--clean-dead-shares", str(sens), "--clean-dead-epsilon", "0",
                    *plan["floor_argv"]])
    kept_a = spy.flags[a][0] | p1[a]
    assert int(kept_a.sum()) == I - 140 + 100       # either phase
    tens = json.loads((out / MANIFEST_NAME).read_text())["tensors"]
    assert tens[f"{P}{a}.down"]["shape"] == [64, 384]           # 334 live fired neurons need three blocks (two before)
    assert tens[f"{P}{b}.down"]["shape"] == [64, 128]
    dn_s = load_file(str(model_dir / "model.safetensors"))[P + f"{b}.down_proj.weight"].float()
    with fitq_read(out) as r:
        # expert b keeps neuron 300 (fired in phase 1 only) and fills the block with the 127 largest other columns
        others = torch.ones(I, dtype=torch.bool)
        others[300] = False
        order = torch.sort(torch.cat((_largest_columns(dn_s, others, 127), torch.tensor([300])))).values
        cos = F.normalize(r.weight(f"{P}{b}.down"), dim=0).T @ F.normalize(dn_s, dim=0)
        assert torch.equal(cos.argmax(dim=1), order)
    verify_target(out, check_payloads=True)


def test_none_and_zero_build_no_shares_through_the_converter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_trellis):
    def boom(*a, **k):
        raise AssertionError("output shares computed outside --clean-dead empirical")

    monkeypatch.setattr(cds, "ShareAccum", boom)
    monkeypatch.setattr(cds, "ShareSink", boom)
    monkeypatch.setattr(cds, "load_phase1", boom)
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True, moe_intermediate_size=I)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=4, seq_len=16)
    for tag, extra in (("none", []), ("zero", ["--clean-dead", "zero"])):
        out = _convert(tmp_path, model_dir, calib_dir, tag, extra)
        assert (out / MANIFEST_NAME).is_file()
    with pytest.raises(AssertionError, match="output shares computed"):
        _convert(tmp_path, model_dir, calib_dir, "emp", ["--clean-dead", "empirical", *_silent_phase1(tmp_path)])


def test_the_sensitivity_stages_take_the_recording_option():
    from fitq.budget import fisher_sens, looped_hybrid_sens

    for mod in (fisher_sens, looped_hybrid_sens):
        assert mod.parser().parse_args(["--out", "x", "--record-shares"]).record_shares is True
        assert mod.parser().parse_args(["--out", "x"]).record_shares is False


def test_a_share_file_that_is_no_safetensors_file_is_named_as_such(tmp_path: Path):
    from safetensors.torch import save_file

    assert cds.SHARES_FORMAT == "fitq.clean_dead_contrib/1"
    for name, content in (("text", b"not a share file\n"), ("empty", b""), ("short", b"\x08\x00\x00")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / cds.SHARES_FILE).write_bytes(content)
        for given in (folder, folder / cds.SHARES_FILE):        # the directory or the file itself
            with pytest.raises(cds.CleanDeadSharesError, match="not a fitq.clean_dead_contrib/1 file"):
                cds.load_shares(given)
    # a safetensors file of another kind is refused as well
    other = tmp_path / "other"
    other.mkdir()
    save_file({"x": torch.zeros(2)}, str(other / cds.SHARES_FILE), metadata={"format": "something-else/1"})
    with pytest.raises(cds.CleanDeadSharesError, match="not a fitq.clean_dead_contrib/1 file"):
        cds.load_shares(other)
    # the check a run makes before it loads a model reads the header alone and says the same
    for bad in (tmp_path / "text", other, tmp_path / "nowhere"):
        with pytest.raises(cds.CleanDeadSharesError):
            cds.check_file(bad)
    good = _shares_file(tmp_path / "good.safetensors", torch.ones((2, 128)), 5)
    assert cds.check_file(good) is None


def test_a_replaced_share_file_is_read_again(tmp_path: Path):
    """The digest and the shares are cached per file; a file put in its place with the same size and the same
    modification time is another file."""
    import os

    path = _shares_file(tmp_path / cds.SHARES_FILE, torch.zeros((2, 128)), 5)
    first, st = cds.file_digest(path), path.stat()
    assert float(cds.load_phase1(path)["1"][0].max()) == 0.0
    new = _shares_file(tmp_path / "new.safetensors", torch.ones((2, 128)), 5)
    assert new.stat().st_size == st.st_size
    os.utime(new, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(new, path)
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (st.st_size, st.st_mtime_ns)
    assert cds.file_digest(path) != first and float(cds.load_phase1(path)["1"][0].max()) == 1.0
