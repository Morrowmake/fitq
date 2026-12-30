# SPDX-License-Identifier: Apache-2.0
"""Routed-expert neurons that are dead by their weights are counted and reported; nothing else changes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from fitq.convert import dead_neurons as dn
from fitq.format.header import STATS_NAME
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _base_driver_argv,
    _make_calib_dir,
    _make_tiny_moe_ling3,
    _run_driver,
    _stub_transformers_version_if_missing,
    cpu_trellis,
)


def _experts(E=3, I=8, D=4, gated=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    return SimpleNamespace(gate_up_proj=torch.randn((E, (2 if gated else 1) * I, D), generator=g),
                           down_proj=torch.randn((E, D, I), generator=g))


@pytest.mark.parametrize("gated", [True, False])
def test_scan_counts_zero_columns_and_zero_rows(gated: bool):
    ex = _experts(gated=gated)
    assert dn.scan(ex) == {"experts": 3, "width": 8, "zero_down": 0, "zero_in": 0, "experts_affected": 0}
    assert dn.format_line("layer 0", dn.scan(ex)) is None
    ex.down_proj[0, :, 1] = 0.0
    ex.down_proj[0, ::2, 1] = -0.0          # negative zero is zero
    ex.down_proj[2, :, 5] = 0.0
    ex.down_proj[2, :3, 6] = 0.0            # one weight left: alive
    ex.gate_up_proj[2, 5] = 0.0             # same neuron as a zero column: counted once
    ex.gate_up_proj[1, 3] = 0.0             # gate row (gated) or up row (ungated) of a neuron with output
    if gated:
        ex.gate_up_proj[1, 8 + 7] = -0.0    # up row
    d = dn.scan(ex, chunk=2)
    assert d == {"experts": 3, "width": 8, "zero_down": 2, "zero_in": 2 if gated else 1, "experts_affected": 3}
    line = dn.format_line("layer 0", d)
    assert "2 of 24 expert neurons (8.3%) have an all-zero down column" in line and "3 of 3 experts" in line


def test_scan_skips_what_it_cannot_read():
    assert dn.scan(None) is None
    assert dn.scan(SimpleNamespace(gate_up_proj=[torch.zeros(4, 2)], down_proj=[torch.zeros(2, 4)])) is None
    assert dn.scan(SimpleNamespace(gate_up_proj=torch.zeros(2, 5, 3), down_proj=torch.zeros(2, 3, 4))) is None
    assert dn.masks(torch.zeros(2, 4, 3), torch.zeros(2, 3, 2), ids=[]) is None


@pytest.mark.parametrize("gated", [True, False])
def test_masks_with_ids_chunks_without_full_copy(gated: bool):
    """Passing ``ids`` into ``masks`` must never materialize all ``len(ids)`` experts at once."""
    E, I, D, chunk = 36, 8, 4, 7
    ex = _experts(E=E, I=I, D=D, gated=gated, seed=11)
    for e in range(0, E, 3):
        ex.down_proj[e, :, e % I] = 0.0
    for e in range(1, E, 4):
        ex.gate_up_proj[e, e % I] = 0.0
        if gated:
            ex.gate_up_proj[e, I + ((e + 1) % I)] = -0.0

    class _SpyTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data, log_list):
            t = torch.Tensor._make_subclass(cls, data, require_grad=False)
            t._log = log_list
            return t

        def __getitem__(self, item):
            self._log.append(item)
            return super().__getitem__(item)

    # Contiguous ids: every __getitem__ is a zero-copy slice of length <= chunk
    contig_ids = list(range(3, 33))
    log_c: list = []
    got_c = dn.masks(_SpyTensor(ex.gate_up_proj, log_c), _SpyTensor(ex.down_proj, log_c), chunk=chunk, ids=contig_ids)
    ref_c = dn.masks(ex.gate_up_proj[contig_ids], ex.down_proj[contig_ids], chunk=chunk)
    assert got_c is not None and ref_c is not None
    assert torch.equal(got_c[0], ref_c[0]) and torch.equal(got_c[1], ref_c[1])
    assert log_c and all(isinstance(k, slice) and (k.stop - k.start) <= chunk for k in log_c), log_c

    # Non-contiguous + duplicate ids: every __getitem__ indexes at most chunk experts
    mixed_ids = [35, 0, 12, 13, 14, 7, 7, 29, 2, 18, 4, 22, 1, 30, 19, 8]
    log_m: list = []
    got_m = dn.masks(_SpyTensor(ex.gate_up_proj, log_m), _SpyTensor(ex.down_proj, log_m), chunk=chunk, ids=mixed_ids)
    ref_m = dn.masks(ex.gate_up_proj[mixed_ids], ex.down_proj[mixed_ids], chunk=chunk)
    assert got_m is not None and ref_m is not None
    assert torch.equal(got_m[0], ref_m[0]) and torch.equal(got_m[1], ref_m[1])
    assert log_m
    for k in log_m:
        size = (k.stop - k.start) if isinstance(k, slice) else len(k)
        assert size <= chunk, f"indexed {size} experts at once (> chunk={chunk}): {k!r}"


def test_report_state_uses_pid_safe_atomic_write_json(tmp_path: Path, monkeypatch):
    """Report._keep writes via atomic_write_json with a PID-suffixed temp path (never fixed dead_neurons.tmp)."""
    import os

    replaced: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaced.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    rep = dn.Report(lambda m: None, tmp_path, resumed=False)
    rep.layer("layer 0", _experts(seed=4))
    assert len(replaced) == 1
    src, dst = replaced[0]
    assert dst == tmp_path / dn.STATE_NAME
    assert src.name == f"{dn.STATE_NAME}.{os.getpid()}.tmp"
    assert src.name != "dead_neurons.tmp"
    assert not src.exists() and dst.is_file()
    assert json.loads(dst.read_text(encoding="utf-8")) == rep.seen


def _hashes(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def _convert(tmp_path: Path, model_dir: Path, calib_dir: Path, tag: str) -> Path:
    out = tmp_path / f"out_{tag}"
    argv = _base_driver_argv(model_dir, calib_dir, out, tmp_path / f"work_{tag}")
    _run_driver([x for x in argv if x != "--allow-split-groups"])
    return out


def test_converter_reports_dead_neurons_and_changes_nothing_else(tmp_path: Path, cpu_trellis, monkeypatch, capsys):
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)

    clean = _convert(tmp_path, model_dir, calib_dir, "clean")       # no dead neuron: no line, no summary entry
    assert "dead by weights" not in capsys.readouterr().out
    assert "dead_neurons" not in json.loads((clean / STATS_NAME).read_text())

    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    downs = sorted(k for k in t if k.endswith("down_proj.weight") and ".experts." in k)
    width, per_layer = int(t[downs[0]].shape[1]), {}
    all_layers = sorted({k.split(".layers.")[1].split(".")[0] for k in downs})
    for k in downs:                                                  # expert e of every MoE layer loses e + 1 neurons
        e = int(k.split(".experts.")[1].split(".")[0])
        layer = k.split(".layers.")[1].split(".")[0]
        t[k][:, : e + 1] = 0.0
        per_layer[layer] = per_layer.get(layer, 0) + e + 1
    save_file(t, str(f))

    out = _convert(tmp_path, model_dir, calib_dir, "dead")
    log = capsys.readouterr().out
    got = json.loads((out / STATS_NAME).read_text())["dead_neurons"]
    assert {k.removeprefix("layer "): d["zero_down"] for k, d in got["layers"].items()} == per_layer
    assert all(d["width"] == width and d["zero_in"] == 0 for d in got["layers"].values())
    n_exp = len(downs) // len(all_layers)
    fired = [d["fired"] for d in got["layers"].values()]            # this conversion recorded firing (test_expert_fired)
    assert all(f["never_fired"] == 0 for f in fired) and got["total"].pop("layers_fired") == len(fired)
    assert got["total"].pop("fired") == {"never_fired": 0, "experts_below_floor": sum(f["experts_below_floor"] for f in fired)}
    assert got["total"] == {
        "experts": n_exp * len(all_layers), "neurons": n_exp * width * len(all_layers), "experts_affected": n_exp * len(per_layer),
        "zero_down": sum(per_layer.values()), "zero_in": 0, "layers_scanned": len(all_layers), "layers_affected": len(per_layer),
        "layers_not_scanned": 0}
    for layer in per_layer:
        assert log.count(f"layer {layer}: dead by weights: ") == 1
    pct = 100.0 * sum(per_layer.values()) / (n_exp * width * len(all_layers))
    assert log.count(f"routed experts of {len(all_layers)} scanned layers: dead by weights: ") == 1
    assert f"of {n_exp * width * len(all_layers):,} expert neurons ({pct:.1f}%)" in log

    monkeypatch.setattr(dn.Report, "layer", lambda *a, **k: None)   # the same conversion without the report
    ref = _convert(tmp_path, model_dir, calib_dir, "ref")
    a, b = _hashes(out), _hashes(ref)
    differ = sorted(k for k in a if a[k] != b[k])
    assert a.keys() == b.keys() and differ == sorted([STATS_NAME, "fitq_manifest.json"]), differ


def test_sensitivity_stage_reports_dead_neurons_and_writes_the_same_files(tmp_path: Path, monkeypatch, capsys):
    from fitq.budget import fisher_sens

    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    downs = sorted(k for k in t if k.endswith("down_proj.weight") and ".experts." in k)
    for k in downs:
        t[k][:, :3] = 0.0
    save_file(t, str(f))
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=4, seq_len=16)
    kw = dict(device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=7)

    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "with", **kw)
    log = capsys.readouterr().out
    layers = sorted({k.split(".layers.")[1].split(".")[0] for k in downs})
    for layer in layers:
        assert log.count(f"[fitq fisher_sens] layer {layer}: dead by weights: ") == 1, log
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "again", **kw)   # a second run reports again
    log = capsys.readouterr().out
    for layer in layers:
        assert log.count(f"[fitq fisher_sens] layer {layer}: dead by weights: ") == 1
    monkeypatch.setattr(dn.Report, "layer", lambda *a, **k: None)
    fisher_sens.run_fisher_sensitivity(model_dir, calib_dir, tmp_path / "without", **kw)
    assert _hashes(tmp_path / "with") == _hashes(tmp_path / "without")


def test_totals_cover_every_scanned_layer_and_only_those(tmp_path: Path):
    """A resumed job adds to the counts of the earlier one and ends with the totals of an uninterrupted run; a
    layer that was never scanned is in no number; a new conversion starts from nothing."""
    clean, dead = _experts(seed=1), _experts(seed=2)
    dead.down_proj[0, :, :4] = 0.0
    lines: list[str] = []
    (tmp_path / "a").mkdir()
    one = dn.Report(lines.append, tmp_path / "a")
    one.layer("layer 0", clean)
    one.layer("layer 0", clean)
    one.layer("layer 2", None)                                       # a layer without routed experts
    assert lines == [] and one.totals() is None                      # nothing dead so far: no line, no entry
    two = dn.Report(lines.append, tmp_path / "a")                    # a later job of the same conversion
    two.layer("layer 0", clean)
    two.layer("layer 3", dead)
    two.layer("layer 3", dead)
    whole = dn.Report(lambda m: None, None)                          # the same layers in one job
    for label, ex in (("layer 0", clean), ("layer 2", None), ("layer 3", dead)):
        whole.layer(label, ex)
    t = dn.Report(lines.append, tmp_path / "a").totals()
    assert t == two.totals() == whole.totals() and len(lines) == 1 and list(t["layers"]) == ["layer 3"]
    assert t["total"] == {"experts": 6, "neurons": 48, "experts_affected": 1, "zero_down": 4, "zero_in": 0,
                          "layers_scanned": 2, "layers_affected": 1, "layers_not_scanned": 0, "layers_fired": 0}
    assert "of 2 scanned layers: dead by weights: 4 of 48 expert neurons (8.3%)" in two.total_line()
    assert dn.Report(lines.append, tmp_path / "a", resumed=False).totals() is None

    # A scan that fails leaves the layer unmarked, and another report in the same process starts fresh.
    class Broken:
        @property
        def gate_up_proj(self):
            raise RuntimeError("no weights")
    with pytest.raises(RuntimeError):
        whole.layer("layer 9", Broken())
    assert "layer 9" not in whole.seen
    again: list[str] = []
    dn.Report(again.append).layer("layer 3", dead)
    assert len(again) == 1


def test_counts_travel_with_a_recording(tmp_path: Path):
    """Layers recorded in one folder and rounded in another keep their counts; an entry recorded before the counts
    existed is said to be missing instead of passing for a complete total."""
    dead = _experts(seed=2)
    dead.down_proj[1, :, 0] = 0.0
    rec = dn.Report(lambda m: None, None)
    rec.layer("layer 1", dead)
    rec.layer("layer 4", _experts(seed=3))
    recording = {"L001": {"coverage": None, "dead_neurons": rec.seen["layer 1"]},
                 "L004": {"dead_neurons": rec.seen["layer 4"]}, "L006": {"coverage": None}}
    (tmp_path / "round").mkdir()
    rnd = dn.Report(lambda m: None, tmp_path / "round", resumed=False)
    for l in (1, 4, 6):                                              # --layers 1 4 6: gaps, and layer 6 is old
        rnd.restore(f"layer {l}", recording[f"L{l:03d}"])
    rnd.fired("layer 1", {"never_fired": 2, "experts_below_floor": 0, "min_tokens": 8})
    rnd.restore("layer 1", recording["L001"])                        # a resumed job: what the run added stays
    assert rnd.seen["layer 1"]["fired"]["never_fired"] == 2
    t = dn.Report(lambda m: None, tmp_path / "round").totals()
    assert list(t["layers"]) == ["layer 1"]
    assert (t["total"]["layers_scanned"], t["total"]["layers_not_scanned"], t["total"]["neurons"]) == (2, 1, 48)
    assert rnd.total_line().endswith("; 1 more layers were recorded without counts")


def test_recorded_layers_keep_their_counts_when_rounded_from_another_folder(tmp_path: Path, cpu_trellis, capsys):
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    calib_dir = _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    downs = sorted(k for k in t if k.endswith("down_proj.weight") and ".experts." in k)
    for k in downs:
        t[k][:, :2] = 0.0
    save_file(t, str(f))
    rec = tmp_path / "rec"

    def run(tag: str, extra: list[str]) -> Path:
        argv = _base_driver_argv(model_dir, calib_dir, tmp_path / f"out_{tag}", tmp_path / f"work_{tag}",
                                 extra=["--layers", "1", *extra])
        _run_driver([x for x in argv if x != "--allow-split-groups"])
        return tmp_path / f"out_{tag}"

    run("rec", ["--capture-spill", "--record-to", str(rec)])
    assert capsys.readouterr().out.count("layer 1: dead by weights: ") == 1
    recording = json.loads((rec / "recording.json").read_text())
    want = recording["layers"]["L001"]["dead_neurons"]
    assert want["zero_down"] == 2 * len(downs)

    out = run("round", ["--round-from", str(rec)])
    got = json.loads((out / STATS_NAME).read_text())["dead_neurons"]
    fired = got["layers"]["layer 1"].pop("fired")                    # recorded where the layer is rounded
    assert fired["never_fired"] == 0 and got["total"]["layers_fired"] == 1
    assert got["layers"] == {"layer 1": want} and got["total"]["layers_scanned"] == 1
    assert capsys.readouterr().out.count("routed experts of 1 scanned layers: dead by weights: ") == 1

    del recording["layers"]["L001"]["dead_neurons"]                  # a recording made before the counts existed
    (rec / "recording.json").write_text(json.dumps(recording))
    old = run("old", ["--round-from", str(rec)])
    assert "dead_neurons" not in json.loads((old / STATS_NAME).read_text())
    assert "dead by weights" not in capsys.readouterr().out
