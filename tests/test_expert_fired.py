# SPDX-License-Identifier: Apache-2.0
"""Which routed-expert neurons fired on the calibration tokens: recorded always, reported, and nothing else changes."""
from __future__ import annotations

import io
import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from fitq.convert import capture
from fitq.convert import dead_neurons as dn
from fitq.convert import expert_fired as ef
from fitq.convert.expert_tap_fast import OnlineExpertTap, PrecomputedExpertGrams
from fitq.format.header import STATS_NAME
from tests.test_dead_neurons import _convert, _hashes
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _base_driver_argv,
    _make_calib_dir,
    _make_tiny_moe_ling3,
    _run_driver,
    _stub_transformers_version_if_missing,
    cpu_trellis,
)

P = "model.layers.1.mlp.experts."
E, W = 4, 64                  # routed experts and their width in the tiny model (layer 1 is its only MoE layer)
SILENT, NO_OUT, NO_IN = (5, 6, 7), 9, 11


# ----------------------------------------------------------------------------------------------------------------------
# The accumulator and the statistics passes
# ----------------------------------------------------------------------------------------------------------------------
def _stub_experts(n: int = 4, D: int = 16, I: int = 12, *, gated: bool = True, seed: int = 3):
    g = torch.Generator().manual_seed(seed)
    gu = torch.randn((n, (2 if gated else 1) * I, D), generator=g) * 0.3
    ex = types.SimpleNamespace(num_experts=n, gate_up_proj=gu, down_proj=torch.randn((n, D, I), generator=g) * 0.3,
                               act_fn=F.silu, _experts_gated=gated)
    if not gated:
        ex._apply_gate = lambda z: F.relu(z) ** 2
    return ex


def _calls(n: int, D: int, n_calls: int = 3, T: int = 20, K: int = 2, seed: int = 9):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_calls):
        idx = torch.stack([torch.randperm(n, generator=g)[:K] for _ in range(T)])
        out.append((torch.randn((T, D), generator=g), idx, torch.rand((T, K), generator=g) + 0.1))
    return out


def _reference(ex, calls, gated: bool = True):
    """Which neurons are non-zero on a token routed to their expert, and the routed tokens per expert."""
    n, I = ex.gate_up_proj.shape[0], ex.down_proj.shape[2]
    fired, routed = torch.zeros((n, I), dtype=torch.bool), torch.zeros(n, dtype=torch.long)
    for x, idx, _w in calls:
        for e in range(n):
            rows = (idx == e).any(dim=1)
            z = F.linear(x[rows], ex.gate_up_proj[e])
            h = F.silu(z[:, :I]) * z[:, I:] if gated else F.relu(z) ** 2
            fired[e] |= (h != 0).any(dim=0)
            routed[e] += int(rows.sum())
    return fired, routed


def test_note_sorted_skips_rows_that_are_not_tokens_and_the_floor_judges_by_routed_tokens():
    acc = ef.FiredAccum(3, 2, d_in=2)
    assert acc.floor == 4
    h = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 5.0], [0.0, 0.0], [0.0, 2.0]])
    acc.note_sorted(h, [2, 0, 3], valid=torch.tensor([True, True, False, True, True]))
    acc.note(1, torch.ones((9, 2)), routed=False)            # top-up rows set flags and are not routed tokens
    assert acc.fired.tolist() == [[True, False], [True, True], [False, True]] and acc.routed.tolist() == [2, 0, 2]
    dead = torch.tensor([[False, True], [False, False], [False, False]])
    st = acc.state()
    assert ef.never_fired({**st, "floor": 2}, dead) == [0, None, 1] and ef.never_fired({**st, "floor": 2}) == [1, None, 1]
    assert ef.counts([0, None, 1], 2) == {"never_fired": 1, "experts_below_floor": 1, "min_tokens": 2}
    assert ef.counts(ef.never_fired({**st, "floor": 3}, dead), 3) == {"never_fired": 0, "experts_below_floor": 3, "min_tokens": 3}
    assert ef.FiredAccum(3, 2, 2, dead=dead).fired.tolist() == dead.tolist()
    assert ef.FiredAccum(3, 2, 2).load(None).state() is None  # statistics without flags: nothing is recorded


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("deterministic", [False, True])
def test_note_sorted_and_note_parity_no_bool_mask_index_and_minimal_ops(dtype: torch.dtype, deterministic: bool):
    """note_sorted avoids bool-mask indexing / nonzero / scalar syncs and matches naive reference across dtypes;
    note uses minimal ops (any + logical_or_) without amax/amin."""
    from torch.utils._python_dispatch import TorchDispatchMode

    tiny = torch.nextafter(torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)).item()
    # 5 experts (written at first=1 into an 8-expert accum): empty at start/middle/end, mixed valid/invalid,
    # -0.0, smallest subnormals, negative-only, positive-only, inf, and NaN on both valid and invalid rows.
    rows = torch.tensor([
        [0.0, -0.0, tiny, -tiny, float("inf"), float("-inf"), float("nan"), 0.0],   # exp 1 valid
        [1.0,  1.0,  0.0,   0.0,          0.0,           0.0, float("nan"), 5.0],   # exp 1 invalid
        [3.0, -3.0,  3.0,   3.0, float("inf"), float("-inf"), float("nan"), 2.0],   # exp 3 invalid
        [0.0, -0.0,  0.0,   0.0,          0.0,           0.0,          0.0, 0.0],   # exp 3 valid (all zeros)
        [0.0,  0.0, -tiny,  0.0,          0.0,           0.0,          0.0, 0.0],   # exp 4 valid (neg subnormal only)
        [0.0, -0.0, -1.0,  tiny,          0.0,           0.0, float("nan"), 0.0],   # exp 4 valid
    ], dtype=dtype)
    counts_t = torch.tensor([0, 2, 0, 2, 2, 0], dtype=torch.int32)
    valid = torch.tensor([True, False, False, True, True, True])
    exp_mask = torch.tensor([True, True, True, False, True, True])

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(deterministic)

        class _OpSpy(TorchDispatchMode):
            def __init__(self):
                self.ops: list[str] = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.ops.append(str(func))
                return func(*args, **(kwargs or {}))

        # 1. note_sorted without expert_mask (tensor counts + valid mask)
        acc = ef.FiredAccum(8, 8, d_in=2)
        spy = _OpSpy()
        with spy:
            acc.note_sorted(rows, counts_t, first=1, valid=valid)
        forbidden = [op for op in spy.ops if any(bad in op for bad in ("nonzero", "_local_scalar_dense", "aten.index.Tensor"))]
        assert not forbidden, f"forbidden sync/bool-index ops in note_sorted: {forbidden} (all={spy.ops})"

        ref_f = torch.zeros((8, 8), dtype=torch.bool)
        ref_r = torch.zeros(8, dtype=torch.long)
        s = 0
        for k, c in enumerate(counts_t.tolist()):
            sub = rows[s:s + c][valid[s:s + c]]
            if sub.shape[0]:
                ref_f[1 + k] |= (sub != 0).any(dim=0)
                ref_r[1 + k] += sub.shape[0]
            s += c
        assert torch.equal(acc.fired, ref_f) and torch.equal(acc.routed, ref_r)

        # 2. note_sorted with expert_mask and routed=False (coverage top-up)
        acc_m = ef.FiredAccum(8, 8, d_in=2)
        acc_m.note_sorted(rows, counts_t, first=1, valid=valid, routed=False, expert_mask=exp_mask)
        want_m = ref_f.clone()
        for k, keep_e in enumerate(exp_mask.tolist()):
            if not keep_e:
                want_m[1 + k] = False
        assert torch.equal(acc_m.fired, want_m) and torch.equal(acc_m.routed, torch.zeros(8, dtype=torch.long))

        # 3. FiredAccum.note uses minimal ops (no amax/amin) and matches reference
        acc_s = ef.FiredAccum(2, 8, d_in=2)
        spy_s = _OpSpy()
        with spy_s:
            acc_s.note(1, rows[4:6], routed=False)
        assert not any("amax" in op or "amin" in op for op in spy_s.ops), spy_s.ops
        assert any("aten.any" in op for op in spy_s.ops), spy_s.ops
        assert torch.equal(acc_s.fired[1], (rows[4:6] != 0).any(dim=0))
        assert acc_s.routed.tolist() == [0, 0]
    finally:
        torch.use_deterministic_algorithms(prev_det)


def test_online_dispatch_uses_vectorized_note_sorted_and_respects_topup_mask(monkeypatch):
    """OnlineExpertTap.feed_from_dispatch routes firing updates through note_sorted (never per-expert note)."""
    n, D, I = 6, 8, 10
    ex = _stub_experts(n, D, I, seed=13)
    ex.gate_up_proj[2, I + 4] = 0.0
    calls = _calls(n, D, n_calls=2, T=18, K=2, seed=17)
    on = OnlineExpertTap(ex, device="cpu")

    note_calls = []
    monkeypatch.setattr(ef.FiredAccum, "note", lambda *a, **k: note_calls.append((a, k)))

    def _dispatch(x, idx, w, **kw):
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        tok = order // idx.shape[1]
        counts = torch.bincount(flat, minlength=n)
        h = torch.cat([F.silu(z[:, :I]) * z[:, I:] for z in
                       (F.linear(x[tok[flat[order] == e]], ex.gate_up_proj[e]) for e in range(n))])
        on.feed_from_dispatch(x, x[tok], h, tok, w.reshape(-1)[order], counts, torch.cumsum(counts, 0), **kw)

    _dispatch(*calls[0])
    # Sparse top-up mask: only expert 5 gets updated (and routed counts must not increase)
    tm = torch.tensor([False, False, False, False, False, True])
    _dispatch(*calls[1], topup_mask=tm)
    assert note_calls == [], f"feed_from_dispatch must not call per-expert FiredAccum.note: {note_calls}"

    ref0, routed0 = _reference(ex, [calls[0]])
    ref1, _ = _reference(ex, [calls[1]])
    want_fired = ref0.clone()
    want_fired[5] |= ref1[5]
    assert torch.equal(on.fired.fired, want_fired)
    assert on.fired.routed.tolist() == routed0.tolist()


def test_keep_passes_ids_to_masks_without_materializing_all_experts(tmp_path: Path):
    """expert_fired.keep must slice at most chunk=16 experts at a time rather than copying gu[list(ids)]."""
    E, D, I = 36, 4, 8
    ex = _stub_experts(E, D, I, seed=21)
    ex.down_proj[0, :, 1] = 0.0
    ex.down_proj[35, :, 2] = 0.0
    logged: list = []

    class _SpyTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def __getitem__(self, item):
            logged.append(item)
            return super().__getitem__(item)

    spy_ex = types.SimpleNamespace(gate_up_proj=_SpyTensor(ex.gate_up_proj), down_proj=_SpyTensor(ex.down_proj))
    fired = torch.ones((E, I), dtype=torch.bool)
    fired[0, 1] = fired[0, 3] = fired[35, 2] = fired[35, 4] = False
    ef.keep(tmp_path, "layer 2", spy_ex, list(range(E)), _state(fired, [40] * E))
    assert logged and all(isinstance(k, slice) and (k.stop - k.start) <= 16 for k in logged), logged
    rep = dn.Report(lambda m: None, tmp_path, quiet=True)
    ef.collect(tmp_path, rep)
    assert rep.seen["layer 2"]["fired"] == {"never_fired": 2, "experts_below_floor": 0, "min_tokens": 32}


def test_firing_counts_survive_when_lead_layer_weight_scan_is_skipped_or_none(tmp_path: Path):
    """When _need_lead_layer is False (weight scan skipped) or dead.layer(label, None) was stored,
    expert_fired.collect -> dead.fired in assembly.py still records and emits the layer's firing counts."""
    ex = _stub_experts(4, 16, 12, seed=23)
    fired = torch.ones((4, 12), dtype=torch.bool)
    fired[1, :3] = False
    st = _state(fired, [40, 40, 40, 10])

    # Case 1: weight scan skipped completely (as when _need_lead_layer == False in driver.py)
    w1 = tmp_path / "skipped"
    w1.mkdir()
    ef.keep(w1, "layer 5", ex, [0, 1, 2, 3], st)
    rep1 = dn.Report(lambda m: None, w1, quiet=True)
    assert "layer 5" not in rep1.seen
    ef.collect(w1, rep1)
    assert rep1.seen["layer 5"]["fired"] == {"never_fired": 3, "experts_below_floor": 1, "min_tokens": 32}
    assert rep1.totals()["total"]["layers_fired"] == 1
    assert rep1.lines() == [
        "layer 5: 3 of 48 expert neurons (6.2%) never fired on the calibration tokens",
        "routed experts of 1 scanned layers: 3 of 48 expert neurons (6.2%) never fired on the calibration tokens "
        "(1 experts with too few routed tokens were not judged)",
    ]

    # Case 2: dead.layer(label, None) was stored in dead.seen beforehand — firing counts must NOT be dropped
    w2 = tmp_path / "none_seen"
    w2.mkdir()
    rep2 = dn.Report(lambda m: None, w2, quiet=True)
    rep2.layer("layer 5", None)
    assert rep2.seen["layer 5"] is None
    ef.keep(w2, "layer 5", ex, [0, 1, 2, 3], st)
    ef.collect(w2, rep2)
    assert rep2.seen["layer 5"]["fired"] == {"never_fired": 3, "experts_below_floor": 1, "min_tokens": 32}
    assert rep2.totals() == rep1.totals() and rep2.lines() == rep1.lines()

    # Case 3: deferred dead.layer(label, ex) after an earlier None replaces None with real weight counts
    w3 = tmp_path / "deferred"
    w3.mkdir()
    ex_dead = _stub_experts(4, 16, 12, seed=24)
    ex_dead.down_proj[0, :, :2] = 0.0
    rep3 = dn.Report(lambda m: None, w3, quiet=True)
    rep3.layer("layer 5", None)
    assert rep3.layer("layer 5", ex_dead) is not None
    assert rep3.seen["layer 5"]["zero_down"] == 2


def test_driver_skips_dead_layer_when_need_lead_layer_false_and_assembly_emits_firing(
    tmp_path: Path, cpu_trellis, monkeypatch, capsys
):
    """End-to-end: if lead skips dead.layer (simulating _need_lead_layer == False), assembly.py still emits
    the never-fired report into fitq_stats.json and the log."""
    import inspect
    from fitq.convert import driver

    src = inspect.getsource(driver._main)
    assert "if _need_lead_layer:" in src and "dead.layer(f\"layer {l}\", ex if l in todo else None)" in src

    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    t[P + "1.gate_proj.weight"][2] = 1e-30
    t[P + "1.up_proj.weight"][2] = 1e-30
    save_file(t, str(f))
    monkeypatch.setattr(ef, "min_tokens", lambda d_in: 1)
    monkeypatch.setattr(dn.Report, "layer", lambda *a, **k: None)   # lead weight scan skipped

    out = _convert(tmp_path, model_dir, calib_dir, "skip_lead")
    log = capsys.readouterr().out
    got = json.loads((out / STATS_NAME).read_text())["dead_neurons"]
    assert got["layers"]["layer 1"]["fired"] == {"never_fired": 1, "experts_below_floor": 0, "min_tokens": 1}
    assert got["total"]["layers_fired"] == 1 and got["total"]["fired"]["never_fired"] == 1
    assert f"layer 1: 1 of {E * W} expert neurons (0.4%) never fired on the calibration tokens" in log


@pytest.mark.parametrize("width", [1, 7, 8, 9, 64, 1027])
def test_packed_flags_are_exact_for_every_width(width: int):
    mask = torch.rand((5, width), generator=torch.Generator().manual_seed(width)) < 0.5
    mask[0], mask[1] = True, False
    bits = ef.pack(mask)
    assert bits.dtype == torch.uint8 and tuple(bits.shape) == (5, (width + 7) // 8)
    assert torch.equal(ef.unpack(bits, width), mask)
    acc = ef.FiredAccum(5, width, 1, dead=mask)
    acc.routed += 2
    state = acc.state()
    assert torch.equal(state["fired"], bits) and state["width"] == width
    assert torch.equal(ef.FiredAccum(0, 0, 0).load(state).fired, mask)
    assert torch.equal(ef.unpack(ef.rows(state, [3, 1])["fired"], width), mask[[3, 1]])
    assert ef.never_fired(state) == (~mask).sum(dim=1).tolist()       # the padding bits of the last byte count for nothing


@pytest.mark.parametrize("gated", [True, False])
def test_expert_tap_flags_equal_the_activations_of_routed_tokens(gated: bool):
    n, D, I = 4, 16, 12
    ex = _stub_experts(n, D, I, gated=gated)
    if gated:
        ex.gate_up_proj[1, I + 3] = 0.0          # zero up row: h is exactly zero
        ex.gate_up_proj[2, I + 5] = 1e-30        # fires with a magnitude whose square underflows
    calls = _calls(n, D) if gated else _calls(n, D, n_calls=1, T=3)
    tap = capture.ExpertTap(ex, [0, 1, 2, 3], device="cpu")
    for ci, (x, idx, w) in enumerate(calls):
        tap.feed(x, idx, w, call_idx=ci)
    rd_diag = torch.diagonal(tap.Rd, dim1=1, dim2=2).clone()
    assert sorted(tap.result()) == ["Ad", "Hall", "R", "Rd", "experts", "gbar", "n", "ntok"]     # as before
    ref, routed = _reference(ex, calls, gated)
    assert torch.equal(tap.fired.fired, ref) and tap.fired.routed.tolist() == routed.tolist()
    if gated:
        assert not bool(ref[1, 3]) and bool(ref[2, 5])
        assert float(rd_diag[2, 5]) == 0.0       # the sum of squares would call the firing neuron dead
    else:
        assert int((~ref).sum()) > 0             # relu: some neuron stays silent on its expert's tokens


def test_top_up_rows_set_flags_and_a_saved_state_carries_them():
    n, D, I = 3, 8, 4
    ex = _stub_experts(n, D, I, gated=False, seed=5)
    ex.gate_up_proj.zero_()
    ex.gate_up_proj[0, 0, 0] = 1.0      # neuron 0 of expert 0 fires when x[0] > 0
    ex.gate_up_proj[0, 1, 1] = 1.0      # neuron 1 of expert 0 fires when x[1] > 0
    base, top = torch.zeros((4, D)), torch.zeros((5, D))
    base[:, 0], top[:, 1] = 1.0, 1.0
    first = capture.ExpertTap(ex, [0, 1, 2], device="cpu")
    first.feed(base, torch.tensor([[0, 1]] * 4), torch.ones((4, 2)), call_idx=0)
    buf = io.BytesIO()
    torch.save(first.save_state(), buf)
    buf.seek(0)
    state = torch.load(buf, weights_only=False)
    tap = capture.ExpertTap(ex, [0, 1, 2], device="cpu")
    tap.load_state(state)
    tap.feed(top, torch.tensor([[0, 2]] * 5), torch.ones((5, 2)), call_idx=1, topup_quota=100)
    assert tap.fired.routed.tolist() == [4, 4, 0]
    assert tap.fired.fired[0].tolist() == [True, True, False, False]     # neuron 1 fired on top-up rows only
    del state["fired"]                                                   # a state saved before the flags existed
    old = capture.ExpertTap(ex, [0, 1, 2], device="cpu")
    old.load_state(state)
    old.feed(top, torch.tensor([[0, 2]] * 5), torch.ones((5, 2)), call_idx=1)
    assert old.fired.state() is None and sorted(old.result()) == sorted(tap.result())


def test_online_sums_measure_keep_and_hand_over_the_flags(tmp_path: Path):
    """The capture-fused accumulator (used on CUDA) driven on the CPU: its fallback feed and its dispatch feed, the
    flags through an index file, and the rows of a subset."""
    n, D, I = 4, 16, 12
    ex = _stub_experts(n, D, I)
    ex.gate_up_proj[3, I + 2] = 0.0
    calls = _calls(n, D, n_calls=3)
    on = OnlineExpertTap(ex, device="cpu")
    x, idx, w = calls[0]
    on.feed_fallback(x, idx, w)
    for x, idx, w in calls[1:]:          # as the grouped dispatch hands them over: rows sorted by expert
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        tok = order // idx.shape[1]
        counts = torch.bincount(flat, minlength=n)
        h = torch.cat([F.silu(z[:, :I]) * z[:, I:] for z in
                       (F.linear(x[tok[flat[order] == e]], ex.gate_up_proj[e]) for e in range(n))])
        on.feed_from_dispatch(x, x[tok], h, tok, w.reshape(-1)[order], counts, torch.cumsum(counts, 0))
    grams = on.to_precomputed(n_calls=len(calls), spill_dir=tmp_path / "spill")
    ref, routed = _reference(ex, calls)
    assert torch.equal(ef.unpack(grams.fired["fired"], I), ref) and grams.fired["routed"].tolist() == routed.tolist()
    cp = tmp_path / "L000.calls.pt"
    grams.write_index(cp)
    loaded = capture.load_calls(cp)
    assert isinstance(loaded, PrecomputedExpertGrams)
    sub = ef.rows(loaded.fired, [3, 1])
    assert torch.equal(ef.unpack(sub["fired"], I), ref[[3, 1]]) and not bool(ref[3, 2]) and sub["floor"] == 2 * D
    loaded.fired = None                  # sums written without flags, or merged from capture slices
    assert ef.rows(loaded.fired, [0]) is None


def _state(fired: torch.Tensor, routed: list[int], floor: int = 32) -> dict:
    return {"fired": ef.pack(fired), "width": fired.shape[1], "routed": torch.tensor(routed), "floor": floor}


def _seen(work: Path, *blocks) -> dn.Report:
    """The report of a run that scanned ``blocks`` (label, experts), as a job of that run opens it."""
    work.mkdir(parents=True, exist_ok=True)
    rep = dn.Report(lambda m: None, work, quiet=True)
    for label, ex in blocks:
        rep.layer(label, ex)
    return rep


def test_collected_counts_need_every_expert_and_leave_no_files(tmp_path: Path):
    ex = _stub_experts(4, 16, 12)
    ex.down_proj[0, :, 2] = 0.0
    fired = torch.ones((4, 12), dtype=torch.bool)
    fired[0, 2] = fired[0, 4] = fired[3, 7] = False
    state = _state(fired, [40, 40, 40, 3])
    want = {"never_fired": 1, "experts_below_floor": 1, "min_tokens": 32}

    def collected(work: Path) -> dict:
        rep = _seen(work, ("layer 7", ex))
        ef.collect(work, rep)
        assert not (work / ef.WORK_DIR).exists()
        return rep.seen["layer 7"].get("fired")

    a = tmp_path / "a"
    ef.keep(a, "layer 7", ex, [0, 1], ef.rows(state, [0, 1]))
    ef.keep(None, "layer 7", ex, [2, 3], ef.rows(state, [2, 3]))     # no work directory, or statistics without flags
    ef.keep(a, "layer 7", ex, [2, 3], None)
    assert collected(a) is None                                      # two experts were never seen: not recorded
    b = tmp_path / "b"
    for ids in ([0, 1], [2, 3], [1, 2]):                             # a pass over other chunks: every expert counts once
        ef.keep(b, "layer 7", ex, ids, ef.rows(state, ids))
    assert collected(b) == want
    assert collected(b) == want                                      # another output, or a job after this one: from the state
    # A resumed job measures only the first experts of a pass again: what the first pass saw of the others stays, and
    # the later pass counts for the experts it covers.
    c = tmp_path / "c"
    ef.keep(c, "layer 7", ex, [0, 1, 2, 3], state)
    ef.keep(c, "layer 7", ex, [0, 1], ef.rows(_state(torch.zeros((4, 12), dtype=torch.bool), [40] * 4), [0, 1]))
    assert len(list((c / ef.WORK_DIR).iterdir())) == 1
    assert collected(c) == {**want, "never_fired": 11 + 12}          # expert 0 has a neuron dead by its weights
    ef.keep(c, "layer 7", ex, [0], ef.rows(state, [0]))
    assert ef.start(print, c, [7], {}, resumed=False, quiet=True).seen == {} and not (c / ef.WORK_DIR).exists()


def test_a_stop_between_saving_the_counts_and_deleting_their_files_changes_nothing(tmp_path: Path, monkeypatch):
    ex = _stub_experts(2, 16, 12)
    fired = torch.ones((2, 12), dtype=torch.bool)
    fired[1, 3:6] = False
    _seen(tmp_path, ("layer 0", ex))
    ef.keep(tmp_path, "layer 0", ex, [0, 1], _state(fired, [40, 40]))
    with monkeypatch.context() as m:
        def stop(*a, **k):
            raise KeyboardInterrupt
        m.setattr(ef.shutil, "rmtree", stop)
        with pytest.raises(KeyboardInterrupt):
            ef.collect(tmp_path, _seen(tmp_path))
    assert len(list((tmp_path / ef.WORK_DIR).iterdir())) == 1
    first = dn.Report(print, tmp_path).totals()
    again = _seen(tmp_path)
    ef.collect(tmp_path, again)
    assert again.totals() == first and first["layers"]["layer 0"]["fired"]["never_fired"] == 3
    assert not (tmp_path / ef.WORK_DIR).exists() and dn.Report(print, tmp_path).totals() == first


def test_draft_blocks_keep_apart(tmp_path: Path):
    """One label per draft block: in the names of the files, in the state and in the report."""
    assert [dn.label(7), dn.label(78, ""), dn.label(-1, "layers.0."), dn.label(-1, "layers.1."), dn.label(-1, "")] == [
        "layer 7", "layer 78", "mtp.0", "mtp.1", "mtp.0"]
    blocks = [(dn.label(-1, f"layers.{i}."), _stub_experts(2, 16, 12, seed=i)) for i in range(2)]
    for n in (1, 2):
        work = tmp_path / str(n)
        rep = _seen(work, ("layer 3", _stub_experts(2, 16, 12)), *reversed(blocks[:n]))
        for i, (label, ex) in enumerate(blocks[:n]):
            fired = torch.ones((2, 12), dtype=torch.bool)
            fired[0, : i + 1] = False
            ef.keep(work, label, ex, [0, 1], _state(fired, [40, 40]))
        assert sorted(p.name for p in (work / ef.WORK_DIR).iterdir()) == [f"mtp.{i}.from0000.json" for i in range(n)]
        ef.collect(work, rep)
        assert {k: d["fired"]["never_fired"] for k, d in rep.totals()["layers"].items()} == {f"mtp.{i}": i + 1 for i in range(n)}
        assert rep.totals()["total"]["layers_scanned"] == 1 + n
        assert [x.split(":")[0] for x in rep.lines()] == [*(f"mtp.{i}" for i in range(n)), f"routed experts of {1 + n} scanned layers"]


def test_report_lines_and_totals_with_and_without_flags():
    clean, dead = _stub_experts(seed=1), _stub_experts(seed=2)
    dead.down_proj[0, :, :4] = 0.0
    lines: list[str] = []
    rep = dn.Report(lines.append, quiet=True)
    for label, ex in (("layer 10", dead), ("layer 2", clean), ("mtp.0", clean), ("layer 0", None)):
        rep.layer(label, ex)
    assert lines == [] and len(rep.lines()) == 2                # weights only: as before, and said so
    assert rep.lines()[0] == ("layer 10: dead by weights: 4 of 48 expert neurons (8.3%) have an all-zero down column "
                              "(1 of 4 experts)")
    assert rep.lines()[1].endswith("(1 of 12 experts); firing was not recorded in this run")
    assert rep.totals()["total"]["layers_fired"] == 0 and "fired" not in rep.totals()["total"]
    rep.fired("layer 2", {"never_fired": 12, "experts_below_floor": 2, "min_tokens": 32})
    rep.fired("layer 10", {"never_fired": 0, "experts_below_floor": 1, "min_tokens": 32})
    rep.fired("layer 0", {"never_fired": 1, "experts_below_floor": 0, "min_tokens": 32})     # not a scanned layer: ignored
    got = rep.lines()
    assert got == [
        "layer 2: 12 of 48 expert neurons (25.0%) never fired on the calibration tokens",
        "layer 10: dead by weights: 4 of 48 expert neurons (8.3%) have an all-zero down column (1 of 4 experts)",
        "routed experts of 3 scanned layers: dead by weights: 4 of 144 expert neurons (2.8%) have an all-zero down "
        "column (1 of 12 experts); another 12 never fired on the calibration tokens (3 experts with too few routed "
        "tokens were not judged); firing was recorded for 2 of these layers"]
    t = rep.totals()
    assert t["layers"]["layer 2"]["fired"]["experts_below_floor"] == 2 and t["total"]["layers_fired"] == 2
    assert t["total"]["fired"] == {"never_fired": 12, "experts_below_floor": 3}
    rep.fired("layer 2", {"never_fired": 0, "experts_below_floor": 2, "min_tokens": 32})
    assert rep.lines() == [                                     # recorded, none found: said once, in the totals
        "layer 10: dead by weights: 4 of 48 expert neurons (8.3%) have an all-zero down column (1 of 4 experts)",
        "routed experts of 3 scanned layers: dead by weights: 4 of 144 expert neurons (2.8%) have an all-zero down "
        "column (1 of 12 experts); all other judged neurons fired on the calibration tokens (3 experts with too few "
        "routed tokens were not judged); firing was recorded for 2 of these layers"]
    rep.fired("layer 2", {"never_fired": 7, "experts_below_floor": 0, "min_tokens": 32})
    del rep.seen["layer 10"]
    assert rep.lines() == [                                     # no neuron dead by weights: those words do not appear
        "layer 2: 7 of 48 expert neurons (14.6%) never fired on the calibration tokens",
        "routed experts of 2 scanned layers: 7 of 96 expert neurons (7.3%) never fired on the calibration tokens; "
        "firing was recorded for 1 of these layers"]
    rep.fired("layer 2", {"never_fired": 0, "experts_below_floor": 4, "min_tokens": 32})
    assert rep.lines() == [] and rep.totals() is None           # experts below the floor alone: nothing to report


# ----------------------------------------------------------------------------------------------------------------------
# A model with planted neurons
# ----------------------------------------------------------------------------------------------------------------------
def _plant(model_dir: Path) -> None:
    """In every routed expert: three neurons whose gate and up rows are so small that the activation, a product of
    two numbers below 1e-28, is zero in every float type the forward uses (weights on both sides, never fires); one
    more of those with an all-zero down column; one with an all-zero up row and a down column."""
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    for e in range(E):
        for j in (*SILENT, NO_OUT):
            t[P + f"{e}.gate_proj.weight"][j] = 1e-30
            t[P + f"{e}.up_proj.weight"][j] = 1e-30
        t[P + f"{e}.down_proj.weight"][:, NO_OUT] = 0.0
        t[P + f"{e}.up_proj.weight"][NO_IN] = 0.0
    save_file(t, str(f))


def _weights_part(d: dict) -> dict:
    return {k: d[k] for k in ("experts", "width", "zero_down", "zero_in", "experts_affected")}


def _recording_off(monkeypatch) -> None:
    monkeypatch.setattr(ef.FiredAccum, "note", lambda *a, **k: None)
    monkeypatch.setattr(ef.FiredAccum, "note_sorted", lambda *a, **k: None)
    monkeypatch.setattr(ef, "keep", lambda *a, **k: None)
    monkeypatch.setattr(ef, "finish", lambda *a, **k: None)
    monkeypatch.setattr(ef, "merge", lambda *a, **k: None)


def test_converter_counts_never_fired_neurons_and_changes_no_weight(tmp_path: Path, cpu_trellis, monkeypatch, capsys):
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)
    passes: list = []
    with monkeypatch.context() as m:
        keep = ef.keep
        m.setattr(ef, "keep", lambda work, label, ex, ids, st: (passes.append((label, list(ids), st)), keep(work, label, ex, ids, st)))
        clean = _convert(tmp_path, model_dir, calib_dir, "clean")   # every neuron fires: no line, no entry
    log = capsys.readouterr().out
    assert "dead by weights" not in log and "never fired" not in log
    assert "dead_neurons" not in json.loads((clean / STATS_NAME).read_text())
    [(label, ids, kept)] = passes
    assert (label, ids) == ("layer 1", [0, 1, 2, 3]) and bool(ef.unpack(kept["fired"], W).all()) and kept["floor"] == 2 * 64
    assert not (tmp_path / "work_clean" / ef.WORK_DIR).exists()     # collected; the work directory itself was kept
    routed = kept["routed"].tolist()
    below = sum(1 for r in routed if r < 128)
    assert sum(routed) == 8 * 32 * 2 and 0 < below < E, routed      # the default floor judges some experts only
    with monkeypatch.context() as m:                                # neither report: the package of the base
        m.setattr(dn.Report, "layer", lambda *a, **k: None)
        _recording_off(m)
        assert _hashes(_convert(tmp_path, model_dir, calib_dir, "base")) == _hashes(clean)

    _plant(model_dir)
    out = _convert(tmp_path, model_dir, calib_dir, "planted")
    log = capsys.readouterr().out
    got = json.loads((out / STATS_NAME).read_text())["dead_neurons"]
    never = len(SILENT) * (E - below)
    want = {"experts": E, "width": W, "zero_down": E, "zero_in": E, "experts_affected": E,
            "fired": {"never_fired": never, "experts_below_floor": below, "min_tokens": 128}}
    assert got["layers"] == {"layer 1": want}
    assert got["total"]["layers_fired"] == 1 and got["total"]["fired"] == {"never_fired": never, "experts_below_floor": below}
    line = (f"dead by weights: {E} of {E * W} expert neurons (1.6%) have an all-zero down column, {E} more an all-zero "
            f"up or gate row ({E} of {E} experts); another {never} never fired on the calibration tokens")
    assert log.count(f"layer 1: {line}\n") == 1 and log.count("dead by weights") == 2
    assert log.count(f"routed experts of 1 scanned layers: {line} ({below} experts with too few routed tokens were "
                     f"not judged)\n") == 1

    with monkeypatch.context() as m:
        m.setattr(ef, "min_tokens", lambda d_in: 1)                 # every expert judged
        low = _convert(tmp_path, model_dir, calib_dir, "low")
    got = json.loads((low / STATS_NAME).read_text())["dead_neurons"]
    assert got["layers"]["layer 1"]["fired"] == {"never_fired": len(SILENT) * E, "experts_below_floor": 0, "min_tokens": 1}
    assert "not judged" not in capsys.readouterr().out
    with monkeypatch.context() as m:
        m.setattr(ef, "min_tokens", lambda d_in: 10 ** 6)           # none judged: counted in the totals only
        high = _convert(tmp_path, model_dir, calib_dir, "high")
    got = json.loads((high / STATS_NAME).read_text())["dead_neurons"]
    assert got["layers"]["layer 1"]["fired"]["never_fired"] == 0 and got["total"]["fired"]["experts_below_floor"] == E
    log = capsys.readouterr().out
    assert "never fired" not in log and log.count("not judged") == 1
    assert log.count(f"({E} of {E} experts); all other judged neurons fired on the calibration tokens ({E} experts "
                     f"with too few routed tokens were not judged)\n") == 1

    _recording_off(monkeypatch)                                     # the same conversion without the recording
    ref = _convert(tmp_path, model_dir, calib_dir, "ref")
    log = capsys.readouterr().out
    assert "never fired" not in log and log.count("; firing was not recorded in this run\n") == 1
    weights = json.loads((ref / STATS_NAME).read_text())["dead_neurons"]
    assert weights["layers"] == {"layer 1": _weights_part(want)} and weights["total"]["layers_fired"] == 0
    for other in (out, low, high):
        a, b = _hashes(other), _hashes(ref)
        differ = sorted(k for k in a if a[k] != b[k])
        assert a.keys() == b.keys() and differ == sorted([STATS_NAME, "fitq_manifest.json"]), differ


def test_only_never_fired_neurons_still_give_a_line(tmp_path: Path, cpu_trellis, monkeypatch, capsys):
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    t[P + "2.gate_proj.weight"][3] = 1e-30
    t[P + "2.up_proj.weight"][3] = 1e-30
    save_file(t, str(f))
    monkeypatch.setattr(ef, "min_tokens", lambda d_in: 1)
    out = _convert(tmp_path, model_dir, calib_dir, "one")
    line = f"1 of {E * W} expert neurons (0.4%) never fired on the calibration tokens\n"
    log = capsys.readouterr().out
    assert log.count(f"layer 1: {line}") == 1 and log.count(f"routed experts of 1 scanned layers: {line}") == 1
    assert "dead by weights" not in log
    assert json.loads((out / STATS_NAME).read_text())["dead_neurons"]["total"]["fired"]["never_fired"] == 1


def test_capture_slices_and_several_outputs_convert_as_before(tmp_path: Path, cpu_trellis, monkeypatch, capsys):
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)
    _plant(model_dir)
    monkeypatch.setattr(ef, "min_tokens", lambda d_in: 1)

    def run(tag: str, extra: list[str]) -> Path:
        argv = _base_driver_argv(model_dir, calib_dir, tmp_path / f"out_{tag}", tmp_path / f"work_{tag}", extra=extra)
        _run_driver([x for x in argv if x != "--allow-split-groups"])
        return tmp_path / f"out_{tag}"

    one = json.loads((run("one", []) / STATS_NAME).read_text())["dead_neurons"]
    assert one["layers"]["layer 1"]["fired"]["never_fired"] == len(SILENT) * E
    # two capture slices that record their calls: the merged calls are measured when the layer is rounded
    sliced = run("sliced", ["--capture-shards", "2", "--capture-spill"])
    assert json.loads((sliced / STATS_NAME).read_text())["dead_neurons"] == one
    two = run("two", ["--also-out", f"{tmp_path / 'out_second'}=fq3"])
    for out in (two, tmp_path / "out_second"):
        assert json.loads((out / STATS_NAME).read_text())["dead_neurons"] == one
    capsys.readouterr()
    # statistics that reach the rounding without flags (sums merged from capture slices): no refusal, the weights
    # part only, and the summary says so
    monkeypatch.setattr(ef.FiredAccum, "state", lambda self: None)
    bare = run("bare", ["--capture-shards", "2", "--capture-spill"])
    log = capsys.readouterr().out
    got = json.loads((bare / STATS_NAME).read_text())["dead_neurons"]
    assert got["layers"] == {"layer 1": _weights_part(one["layers"]["layer 1"])} and got["total"]["layers_fired"] == 0
    assert "never fired" not in log and log.count("(4 of 4 experts); firing was not recorded in this run\n") == 1
    a, b = _hashes(sliced), _hashes(bare)
    assert a.keys() == b.keys() and sorted(k for k in a if a[k] != b[k]) == sorted([STATS_NAME, "fitq_manifest.json"])


@pytest.mark.parametrize("stop", ["rounding", "writing"])
def test_an_interrupted_conversion_ends_with_the_same_report(tmp_path: Path, cpu_trellis, monkeypatch, capsys, stop: str):
    """Stopped after the first of two expert groups, or while the weights are written (the counts are collected and
    their files are gone by then): the resumed job gives the package of an uninterrupted run."""
    from fitq.convert import assembly, cli_args

    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)
    _plant(model_dir)
    monkeypatch.setattr(ef, "min_tokens", lambda d_in: 1)
    monkeypatch.setitem(cli_args.DEFAULTS, "expert_chunk", 2)

    def run(tag: str) -> Path:
        argv = _base_driver_argv(model_dir, calib_dir, tmp_path / f"out_{tag}", tmp_path / f"work_{tag}",
                                 extra=["--tap-chunk", "2"])
        _run_driver([x for x in argv if x != "--allow-split-groups"])
        return tmp_path / f"out_{tag}"

    whole = run("whole")
    never = json.loads((whole / STATS_NAME).read_text())["dead_neurons"]["layers"]["layer 1"]["fired"]["never_fired"]
    assert never == len(SILENT) * E
    keep, seen = ef.keep, []

    def keep_then_stop(work, label, ex, ids, state):
        if seen:
            raise KeyboardInterrupt
        keep(work, label, ex, ids, state)
        seen.append(list(ids))

    def stop_writing(*a, **k):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        if stop == "rounding":
            m.setattr(ef, "keep", keep_then_stop)
        else:
            m.setattr(assembly.DirectWriter, "begin", stop_writing)
        with pytest.raises(KeyboardInterrupt):
            run("cut")
    parts = tmp_path / "work_cut" / ef.WORK_DIR
    assert parts.exists() == (stop == "rounding") and seen == ([[0, 1]] if stop == "rounding" else [])
    capsys.readouterr()
    cut = run("cut")
    assert "resuming at layer" in capsys.readouterr().out
    assert _hashes(cut) == _hashes(whole) and not parts.exists()


@pytest.mark.parametrize("n_blocks", [1, 2])
def test_a_draft_model_is_reported_per_block(tmp_path: Path, cpu_trellis, monkeypatch, capsys, n_blocks: int):
    """A real conversion with one draft block. The converter has no path for two yet (``check_mtp`` refuses them), so
    the second block is stood in for where the converter hands over the first."""
    pytest.importorskip("transformers.models.qwen3_5_moe")
    from tests.test_all_adapters_fitq2 import _make_calib_dir as _calib, _make_tiny_qwen35_moe_dir

    model_dir = _make_tiny_qwen35_moe_dir(tmp_path / "model")
    calib_dir = _calib(tmp_path / "calib")
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    downs = [k for k in t if k.startswith("mtp.layers.0.") and ".experts" in k and "down_proj" in k]
    assert downs
    for k in downs:
        t[k][..., :2] = 0.0
    save_file(t, str(f))
    monkeypatch.setattr(ef, "min_tokens", lambda d_in: 1)
    layer, keep, names = dn.Report.layer, ef.keep, set()

    def both_layer(self, label, ex):
        if label == "mtp.0" and n_blocks == 2:
            other = types.SimpleNamespace(gate_up_proj=ex.gate_up_proj, down_proj=ex.down_proj.clone())
            other.down_proj[..., :5] = 0.0
            layer(self, dn.label(-1, "layers.1."), other)
        return layer(self, label, ex)

    def both_keep(work, label, ex, ids, state):
        if label == "mtp.0" and n_blocks == 2:
            keep(work, dn.label(-1, "layers.1."), ex, ids, {**state, "fired": torch.zeros_like(state["fired"])})
        keep(work, label, ex, ids, state)
        names.update(p.name for p in (Path(work) / ef.WORK_DIR).iterdir())

    monkeypatch.setattr(dn.Report, "layer", both_layer)
    monkeypatch.setattr(ef, "keep", both_keep)
    argv = _base_driver_argv(model_dir, calib_dir, tmp_path / "out", tmp_path / "work", extra=["--mtp", "packed4", "--vision", "int8row"])
    _run_driver([x for x in argv if x != "--allow-split-groups"])
    got = json.loads((tmp_path / "out" / STATS_NAME).read_text())["dead_neurons"]
    log = capsys.readouterr().out
    want = [f"mtp.{i}" for i in range(n_blocks)]
    assert {n for n in names if n.startswith("mtp")} == {f"{b}.from0000.json" for b in want}
    assert sorted(k for k in got["layers"] if not k.startswith("layer ")) == want
    assert [got["layers"][b]["zero_down"] for b in want] == [2 * 4, 5 * 4][:n_blocks]
    assert got["total"]["layers_scanned"] == got["total"]["layers_fired"] == 2 + n_blocks
    if n_blocks == 2:
        assert got["layers"]["mtp.1"]["fired"]["never_fired"] > got["layers"]["mtp.0"]["fired"]["never_fired"]
    assert [log.count(f"{b}: dead by weights: ") for b in ("mtp.0", "mtp.1", "MTP")] == [1, n_blocks - 1, 0]


# ----------------------------------------------------------------------------------------------------------------------
# The sensitivity stage
# ----------------------------------------------------------------------------------------------------------------------
def _files(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file() and not p.name.endswith("expert_fired.safetensors")}


def test_sensitivity_stage_records_reports_and_writes_the_same_files(tmp_path: Path, monkeypatch, capsys):
    from fitq.budget import fisher_sens

    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    _plant(model_dir)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=4, seq_len=16)
    kw = dict(device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=7)
    monkeypatch.setattr(ef, "min_tokens", lambda d_in: 1)
    line = (f"dead by weights: {E} of {E * W} expert neurons (1.6%) have an all-zero down column, {E} more an all-zero "
            f"up or gate row ({E} of {E} experts); another {len(SILENT) * E} never fired on the calibration tokens\n")

    single = fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "single", **kw)
    log = capsys.readouterr().out
    assert log.count(f"[fitq fisher_sens] layer 1: {line}") == 1 and log.count("dead by weights") == 2
    assert log.count(f"[fitq fisher_sens] routed experts of 1 scanned layers: {line}") == 1
    counts = single["document"]["route_counts"]
    silent = torch.zeros((E, W), dtype=torch.bool)
    silent[:, list(SILENT)] = True                                  # the neurons dead by their weights are flagged

    flags = torch.zeros((E, W), dtype=torch.bool)
    routed = torch.zeros(E, dtype=torch.long)
    for i in range(2):                                              # shards report their weights; the merge the rest
        fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / f"sh{i}", shard=f"{i}/2", **kw)
        log = capsys.readouterr().out
        assert log.count("dead by weights") == 1 and "never fired" not in log and "not recorded" not in log
        got = load_file(str(tmp_path / f"sh{i}" / f"shard_{i}_of_2.expert_fired.safetensors"))
        assert {k: (v.dtype, tuple(v.shape)) for k, v in got.items()} == {
            "fired.1": (torch.uint8, (E, W // 8)), "routed.1": (torch.int64, (E,))}
        flags |= ef.unpack(got["fired.1"], W)
        routed += got["routed.1"]
    assert torch.equal(flags, ~silent) and routed.tolist() == [sum(counts[d]["1"][e] for d in counts) for e in range(E)]
    for _ in range(2):                                              # a repeated merge reports the same
        assert fisher_sens.main(["--merge", str(tmp_path / "sh0"), str(tmp_path / "sh1"), "--out", str(tmp_path / "merged")]) == 0
        log = capsys.readouterr().out
        assert log.count(f"[fitq fisher_sens] layer 1: {line}") == 1 and log.count("dead by weights") == 2

    with monkeypatch.context() as m:                                # the same runs without the recording
        _recording_off(m)
        fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "ref", **kw)
        for i in range(2):
            fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / f"r{i}", shard=f"{i}/2", **kw)
        assert fisher_sens.main(["--merge", str(tmp_path / "r0"), str(tmp_path / "r1"), "--out", str(tmp_path / "rm")]) == 0
    for with_flags, without in (("single", "ref"), ("sh0", "r0"), ("sh1", "r1"), ("merged", "rm")):
        assert not ef.side_file(tmp_path / without).exists()
        assert _files(tmp_path / with_flags) == _files(tmp_path / without), with_flags
    for tag in ("single", "merged"):                                # only shards leave flags
        assert "sensitivity.json" in _files(tmp_path / tag) and not list((tmp_path / tag).glob("*expert_fired*"))
    # both shards written to one directory keep their own flags
    for i in range(2):
        fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "both", shard=f"{i}/2", **kw)
    jsons = [str(tmp_path / "both" / f"shard_{i}_of_2.json") for i in range(2)]
    capsys.readouterr()
    assert fisher_sens.main(["--merge", *jsons, "--out", str(tmp_path / "both")]) == 0
    assert capsys.readouterr().out.count(f"[fitq fisher_sens] layer 1: {line}") == 1
    assert (tmp_path / "both" / "sensitivity.json").read_bytes() == (tmp_path / "merged" / "sensitivity.json").read_bytes()
    # a shard of an older run has no flags: the merge works as before and reports nothing
    assert fisher_sens.main(["--merge", str(tmp_path / "sh0"), str(tmp_path / "r1"), "--out", str(tmp_path / "merged")]) == 0
    assert "dead by weights" not in capsys.readouterr().out
    assert _files(tmp_path / "merged") == _files(tmp_path / "rm")


@pytest.mark.parametrize("stop_after,old_checkpoint", [(1, False), (1, True), (2, False)])
def test_sensitivity_stage_resumes_with_and_without_flags_in_the_checkpoint(tmp_path: Path, monkeypatch, capsys,
                                                                            stop_after, old_checkpoint):
    """Interrupted after the first of two chunks, or after the last one (nothing is left to run and no layer is
    scanned again): the same report as an uninterrupted run. A checkpoint without flags gives the weights part only."""
    from fitq.budget import fisher_sens

    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    _plant(model_dir)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=4, seq_len=16)
    kw = dict(device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=7, chunk_rows=2)
    monkeypatch.setattr(ef, "min_tokens", lambda d_in: 1)
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "whole", **kw)
    report = [x for x in capsys.readouterr().out.splitlines() if "expert neurons" in x]
    assert len(report) == 2 and all(f"another {len(SILENT) * E} never fired" in x for x in report)
    save, calls = fisher_sens._save_chunk_ckpt, []

    def save_and_stop(*a, extra=None, **k):
        if old_checkpoint:                                          # as a version before the flags wrote it
            extra = {x: v for x, v in (extra or {}).items() if x != "fired"} or None
        save(*a, extra=extra, **k)
        calls.append(k["done_rows"])
        if len(calls) == stop_after:
            raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(fisher_sens, "_save_chunk_ckpt", save_and_stop)
        with pytest.raises(KeyboardInterrupt):
            fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "cut", **kw)
    capsys.readouterr()
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "cut", **kw)
    log = capsys.readouterr().out
    assert f"resumed mid-shard checkpoint: done_rows={2 * stop_after}/4" in log
    assert _files(tmp_path / "cut") == _files(tmp_path / "whole")
    if old_checkpoint:                                              # the first rows have no flags: the weights part only
        assert "never fired" not in log and log.count("(4 of 4 experts); firing was not recorded in this run\n") == 1
    else:
        assert [x for x in log.splitlines() if "expert neurons" in x] == report
