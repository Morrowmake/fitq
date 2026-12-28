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
    assert ef.counts(acc.fired, acc.routed, dead, 2) == {"never_fired": 1, "experts_below_floor": 1, "min_tokens": 2}
    assert ef.counts(acc.fired, acc.routed, dead, 3) == {"never_fired": 0, "experts_below_floor": 3, "min_tokens": 3}
    assert ef.FiredAccum(3, 2, 2).load(None).state() is None  # statistics without flags: nothing is recorded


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
    assert torch.equal(grams.fired["fired"], ref) and grams.fired["routed"].tolist() == routed.tolist()
    cp = tmp_path / "L000.calls.pt"
    grams.write_index(cp)
    loaded = capture.load_calls(cp)
    assert isinstance(loaded, PrecomputedExpertGrams)
    sub = ef.rows(loaded.fired, [3, 1])
    assert torch.equal(sub["fired"], ref[[3, 1]]) and not bool(ref[3, 2]) and sub["floor"] == 2 * D
    loaded.fired = None                  # sums written without flags, or merged from capture slices
    assert ef.rows(loaded.fired, [0]) is None


def test_kept_passes_report_a_block_only_when_every_expert_was_seen(tmp_path: Path):
    ex = _stub_experts(4, 16, 12)
    ex.down_proj[0, :, 2] = 0.0
    fired = torch.ones((4, 12), dtype=torch.bool)
    fired[0, 2] = fired[0, 4] = fired[3, 7] = False
    state = {"fired": fired, "routed": torch.tensor([40, 40, 40, 3]), "floor": 32}
    ef.keep(tmp_path, "L7", ex, [0, 1], ef.rows(state, [0, 1]))
    ef.keep(None, "L7", ex, [2, 3], ef.rows(state, [2, 3]))     # no work directory, or statistics without flags
    ef.keep(tmp_path, "L7", ex, [2, 3], None)
    assert ef.kept(tmp_path) == {} and ef.kept(None) == {}
    ef.keep(tmp_path, "MTP", ex, [0, 1, 2, 3], state)
    ef.keep(tmp_path, "L7", ex, [2, 3], ef.rows(state, [2, 3]))
    ef.keep(tmp_path, "L7", ex, [1, 2], ef.rows(state, [1, 2]))  # a pass over other chunks: every expert counts once
    want = {"never_fired": 1, "experts_below_floor": 1, "min_tokens": 32}
    assert ef.kept(tmp_path) == {"layer 7": want, "MTP": want}
    ef.forget(tmp_path)
    assert ef.kept(tmp_path) == {}


def test_report_lines_and_totals_with_and_without_flags():
    clean, dead = _stub_experts(seed=1), _stub_experts(seed=2)
    dead.down_proj[0, :, :4] = 0.0
    lines: list[str] = []
    rep = dn.Report(lines.append, quiet=True)
    for label, ex in (("layer 10", dead), ("layer 2", clean), ("MTP", clean), ("layer 0", None)):
        rep.layer(label, ex)
    assert lines == [] and len(rep.lines()) == 2                # weights only: as before, and said so
    assert rep.lines()[0] == ("layer 10: dead by weights: 4 of 48 expert neurons (8.3%) have an all-zero down column "
                              "(1 of 4 experts)")
    assert rep.lines()[1].endswith("(1 of 12 experts); firing was not recorded in this run")
    assert rep.totals()["total"]["layers_fired"] == 0 and "fired" not in rep.totals()["total"]
    rep.fired = {"layer 2": {"never_fired": 12, "experts_below_floor": 2, "min_tokens": 32},
                 "layer 10": {"never_fired": 0, "experts_below_floor": 1, "min_tokens": 32}}
    got = rep.lines()
    assert got == [
        "layer 2: 12 of 48 expert neurons (25.0%) never fired on the calibration tokens",
        "layer 10: dead by weights: 4 of 48 expert neurons (8.3%) have an all-zero down column (1 of 4 experts)",
        "routed experts of 3 scanned layers: dead by weights: 4 of 144 expert neurons (2.8%) have an all-zero down "
        "column (1 of 12 experts); another 12 never fired on the calibration tokens (3 experts with too few routed "
        "tokens were not judged); firing was recorded for 2 of these layers"]
    t = rep.totals()
    assert t["layers"]["layer 2"]["fired"] == rep.fired["layer 2"] and t["total"]["layers_fired"] == 2
    assert t["total"]["fired"] == {"never_fired": 12, "experts_below_floor": 3}
    rep.fired["layer 2"] = {"never_fired": 0, "experts_below_floor": 2, "min_tokens": 32}
    assert rep.lines() == [                                     # recorded, none found: said once, in the totals
        "layer 10: dead by weights: 4 of 48 expert neurons (8.3%) have an all-zero down column (1 of 4 experts)",
        "routed experts of 3 scanned layers: dead by weights: 4 of 144 expert neurons (2.8%) have an all-zero down "
        "column (1 of 12 experts); all other judged neurons fired on the calibration tokens (3 experts with too few "
        "routed tokens were not judged); firing was recorded for 2 of these layers"]
    rep.fired = {"layer 2": {"never_fired": 7, "experts_below_floor": 0, "min_tokens": 32}}
    del rep.seen["layer 10"]
    assert rep.lines() == [                                     # no neuron dead by weights: those words do not appear
        "layer 2: 7 of 48 expert neurons (14.6%) never fired on the calibration tokens",
        "routed experts of 2 scanned layers: 7 of 96 expert neurons (7.3%) never fired on the calibration tokens; "
        "firing was recorded for 1 of these layers"]
    rep.fired = {"layer 2": {"never_fired": 0, "experts_below_floor": 4, "min_tokens": 32}}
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
    monkeypatch.setattr(ef, "keep", lambda *a, **k: None)
    monkeypatch.setattr(ef, "finish", lambda *a, **k: None)
    monkeypatch.setattr(ef, "merge", lambda *a, **k: None)


def test_converter_counts_never_fired_neurons_and_changes_no_weight(tmp_path: Path, cpu_trellis, monkeypatch, capsys):
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)
    clean = _convert(tmp_path, model_dir, calib_dir, "clean")       # every neuron fires: no line, no entry
    log = capsys.readouterr().out
    assert "dead by weights" not in log and "never fired" not in log
    assert "dead_neurons" not in json.loads((clean / STATS_NAME).read_text())
    assert sorted(p.name for p in (tmp_path / "work_clean" / ef.WORK_DIR).iterdir()) == ["L1.0000.safetensors"]
    kept = load_file(str(tmp_path / "work_clean" / ef.WORK_DIR / "L1.0000.safetensors"))
    assert bool(kept["fired"].all()) and int(kept["min_tokens"]) == 2 * 64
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
    assert not (tmp_path / "work_ref" / ef.WORK_DIR).exists()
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


# ----------------------------------------------------------------------------------------------------------------------
# The sensitivity stage
# ----------------------------------------------------------------------------------------------------------------------
def _files(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file() and not p.name.endswith(ef.FILE_NAME)}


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
    got = load_file(str(tmp_path / "single" / ef.FILE_NAME))
    assert sorted(got) == ["dead.1", "fired.1", "min_tokens.1", "routed.1"]
    counts = single["document"]["route_counts"]
    assert got["routed.1"].tolist() == [sum(counts[d]["1"][e] for d in counts) for e in range(E)]
    silent = torch.zeros((E, W), dtype=torch.bool)
    silent[:, [*SILENT, NO_OUT, NO_IN]] = True
    dead = torch.zeros((E, W), dtype=torch.bool)
    dead[:, [NO_OUT, NO_IN]] = True
    assert min(got["routed.1"].tolist()) > 0 and torch.equal(got["fired.1"], ~silent) and torch.equal(got["dead.1"], dead)

    for i in range(2):                                              # shards report their weights; the merge the rest
        fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / f"sh{i}", shard=f"{i}/2", **kw)
        log = capsys.readouterr().out
        assert log.count("dead by weights") == 1 and "never fired" not in log and "not recorded" not in log
    assert fisher_sens.main(["--merge", str(tmp_path / "sh0"), str(tmp_path / "sh1"), "--out", str(tmp_path / "merged")]) == 0
    log = capsys.readouterr().out
    assert log.count(f"[fitq fisher_sens] layer 1: {line}") == 1 and log.count("dead by weights") == 2
    merged = load_file(str(tmp_path / "merged" / ef.FILE_NAME))
    assert merged.keys() == got.keys() and all(torch.equal(merged[k], got[k]) for k in got)

    with monkeypatch.context() as m:                                # the same runs without the recording
        _recording_off(m)
        fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "ref", **kw)
        for i in range(2):
            fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / f"r{i}", shard=f"{i}/2", **kw)
        assert fisher_sens.main(["--merge", str(tmp_path / "r0"), str(tmp_path / "r1"), "--out", str(tmp_path / "rm")]) == 0
    for with_flags, without in (("single", "ref"), ("sh0", "r0"), ("sh1", "r1"), ("merged", "rm")):
        assert ef.side_file(tmp_path / with_flags).is_file() and not ef.side_file(tmp_path / without).exists()
        assert _files(tmp_path / with_flags) == _files(tmp_path / without), with_flags
    assert "sensitivity.json" in _files(tmp_path / "merged") and "sensitivity.json" in _files(tmp_path / "single")
    assert ef.side_file(tmp_path / "sh1").name == "shard_1_of_2.expert_fired.safetensors"
    # both shards written to one directory keep their own flags
    for i in range(2):
        fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "both", shard=f"{i}/2", **kw)
    jsons = [str(tmp_path / "both" / f"shard_{i}_of_2.json") for i in range(2)]
    assert fisher_sens.main(["--merge", *jsons, "--out", str(tmp_path / "both")]) == 0
    assert (tmp_path / "both" / ef.FILE_NAME).read_bytes() == (tmp_path / "single" / ef.FILE_NAME).read_bytes()
    assert (tmp_path / "both" / "sensitivity.json").read_bytes() == (tmp_path / "merged" / "sensitivity.json").read_bytes()
    capsys.readouterr()
    # a shard of an older run has no flags: the merge works as before, reports nothing, and the flags an earlier
    # merge left in the same folder are removed
    assert fisher_sens.main(["--merge", str(tmp_path / "sh0"), str(tmp_path / "r1"), "--out", str(tmp_path / "merged")]) == 0
    assert "dead by weights" not in capsys.readouterr().out
    assert _files(tmp_path / "merged") == _files(tmp_path / "rm") and not (tmp_path / "merged" / ef.FILE_NAME).exists()


@pytest.mark.parametrize("stop_after,old_checkpoint", [(1, False), (1, True), (2, False)])
def test_sensitivity_stage_resumes_with_and_without_flags_in_the_checkpoint(tmp_path: Path, monkeypatch, capsys,
                                                                            stop_after, old_checkpoint):
    """Interrupted after the first of two chunks, or after the last one (nothing is left to run and no layer is
    scanned again): the same flags and the same report as an uninterrupted run. A checkpoint without flags gives
    the weights part only, and the flags file an earlier run left in the folder goes."""
    from fitq.budget import fisher_sens

    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    _plant(model_dir)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=4, seq_len=16)
    kw = dict(device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=7, chunk_rows=2)
    monkeypatch.setattr(ef, "min_tokens", lambda d_in: 1)
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "whole", **kw)
    report = [x for x in capsys.readouterr().out.splitlines() if "expert neurons" in x]
    assert len(report) == 2 and all(f"another {len(SILENT) * E} never fired" in x for x in report)
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut" / ef.FILE_NAME).write_bytes((tmp_path / "whole" / ef.FILE_NAME).read_bytes()[:-1])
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
        assert not (tmp_path / "cut" / ef.FILE_NAME).exists()
        assert "never fired" not in log and log.count("(4 of 4 experts); firing was not recorded in this run\n") == 1
    else:
        assert (tmp_path / "cut" / ef.FILE_NAME).read_bytes() == (tmp_path / "whole" / ef.FILE_NAME).read_bytes()
        assert [x for x in log.splitlines() if "expert neurons" in x] == report
