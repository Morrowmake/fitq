# SPDX-License-Identifier: Apache-2.0
"""Routed experts of different widths (FORMAT.md 1.4, ``meta.ragged_expert_intermediate``) in the package's reader,
``fitq verify`` and reader2: they read ``vectors_v2/ragged`` alike and refuse a manifest that disagrees with its
records. Ordinary checkpoints read as before."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import check_spec_20
from fitq import verify as verify_mod
from fitq.eval_weights import _apply_hx_layer
from fitq.format import header as hdr_mod
from fitq.format.container import NAMES_01, HxFormatError, Plain8Tensor, SignVector, Writer
from fitq.format.container import read as fitq_read
from fitq.format.hadamard import native_tp_compatibility
from fitq.heal.modules import GroupedFitq2PackedExperts
from fitq.verify import VerifyError, verify_target
from tests.test_v2_spec_and_reader2 import _rewrite_v2_manifest, r2_golden, r2_read

F = hdr_mod.RAGGED_FEATURE
VECTORS = Path(__file__).resolve().parent.parent / "vectors_v2"
RAGGED = VECTORS / "ragged"
D, I, BLOCKS = 16, 384, [3, 1, 2]
EX = "model.language_model.layers.0.mlp.experts."


def _summary(blocks, full, key="0"):
    return {F: {"align_blocks": 1, "block": 128, "layers": {key: {"blocks": blocks, "full_blocks": full}}},
            "required_features": [F]}


def _write(out: Path, layers: dict[int, list[int]], extra: dict, *, projs=("gate_up",), rows=None, draft="") -> Path:
    """A plain8 checkpoint with experts of ``layers[l][e]`` neurons in layer ``l``. ``projs``: the records beside
    ``down``; a ``gate_up`` has two rows per neuron. ``rows``: {(layer, expert): rows} to write something else.
    ``draft``: name prefix of drafting layer 0, which then takes the place of decoder layer 0."""
    gen = torch.Generator().manual_seed(3)
    w = Writer(out, out.parent / f"spool_{out.name}", names=NAMES_01)

    def add(name, layer, n, k, sign, rot_in, rot_out):
        w.add(Plain8Tensor(
            name=name, layer=layer, shape=(n, k), u8=torch.randint(1, 255, (n, k), dtype=torch.uint8, generator=gen),
            s_row=torch.linspace(0.02, 0.2, n), sign_in=sign, rot_in=rot_in, rot_out=rot_out, role="experts",
            out_neg=torch.rand(n, generator=gen) < 0.5 if rot_out > 1 else None))

    for layer, widths in layers.items():
        drafting = draft and layer == 0
        key, at, field = ("MTP", f"{draft}0", -1) if drafting else (f"L{layer}", f"{NAMES_01.layers}{layer}", layer)
        w.add(SignVector(key=f"{key}.in.mlp.experts.gate_up", neg=torch.rand(D, generator=gen) < 0.5, block=D))
        for e, width in enumerate(widths):
            down = f"{key}.in.mlp.experts.{e}.down"
            rot = 128 if width % 128 == 0 else 16
            w.add(SignVector(key=down, neg=torch.rand(width, generator=gen) < 0.5, block=rot))
            for p in projs:
                n = (rows or {}).get((layer, e), width * (1 + (p == "gate_up")))
                add(f"{at}.mlp.experts.{e}.{p}", field, n, D, f"{key}.in.mlp.experts.gate_up", D, rot)
            add(f"{at}.mlp.experts.{e}.down", field, D, width, down, rot, 1)
    w.close({"snapshot": "2.0-dev", "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128, **extra})
    return out


def _with_config(src: Path, dst: Path, width: int) -> Path:
    shutil.copytree(src, dst)
    (dst / "config.json").write_text(json.dumps({"model_type": "mixtral", "intermediate_size": width}), encoding="utf-8")
    return dst


def _verify(folder: Path) -> dict:
    return verify_target(folder, require_folder_files=False)


def _refused(folder: Path, text: str, text2: str | None = None) -> None:
    """``fitq verify``, the package's reader and reader2 all refuse ``folder``, naming what is wrong."""
    for call, error, want in ((_verify, VerifyError, text), (fitq_read, HxFormatError, text),
                              (lambda p: r2_read.FitqFile(str(p)), r2_read.Refused, text2 or text)):
        with pytest.raises(error) as e:
            call(folder)
        assert want in str(e.value), str(e.value)


def _same_experts(folder: Path, layer, stored: dict) -> dict:
    """Both readers give the same experts: the ``stored`` matrices {(e, proj): records} padded with zeros."""
    r2 = r2_read.FitqFile(str(folder))
    with fitq_read(folder) as f:
        ex = f.experts(layer)
        E, two_i, _ = ex["gate_up_proj"].shape
        width = ex["down_proj"].shape[2]
        for e in range(E):
            down = f.weight(stored[e, "down"])
            n = down.shape[1]
            assert torch.equal(ex["down_proj"][e, :, :n], down) and not ex["down_proj"][e, :, n:].any()
            rows = torch.cat([f.weight(name) for name in stored[e, "rows"]])
            for h in range(two_i // width):
                half = ex["gate_up_proj"][e, h * width : (h + 1) * width]
                assert torch.equal(half[:n], rows[h * n : (h + 1) * n]) and not half[n:].any()
            for got, want in zip(r2.expert(layer, e), (ex["gate_up_proj"][e], ex["down_proj"][e])):
                np.testing.assert_allclose(got, want.numpy(), rtol=0, atol=1e-6)
    return ex


# ---------------------------------------------------------------------------------------------------- vectors
def test_golden_vector_reads_verifies_and_pads():
    assert r2_golden.check_golden(str(VECTORS / "EXPECTED.json")) == 0
    receipt = _verify(RAGGED)
    assert receipt["ok"] is True and "FULL WIDTH NOT CHECKED" in receipt["warnings"][0]
    ex = _same_experts(RAGGED, 0, {k: v for e in range(3) for k, v in (
        ((e, "down"), f"{EX}{e}.down"), ((e, "rows"), [f"{EX}{e}.gate_up"]))})
    assert ex["gate_up_proj"].shape == (3, 2 * I, D) and ex["down_proj"].shape == (3, D, I)


def test_vectors_are_reproducible(tmp_path):
    shutil.copy(VECTORS / "EXPECTED.json", tmp_path)
    r2_golden.generate_ragged(str(tmp_path))
    made = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())
    assert len(made) == 1 + 4 * 3
    for p in made:
        assert (tmp_path / p).read_bytes() == (VECTORS / p).read_bytes(), p


@pytest.mark.parametrize("case, text, text2", [
    ("no_feature", "between 128 and 384 intermediate neurons, which needs the", "128 to 384 intermediate neurons"),
    ("summary_mismatch", f"{EX}2.down has 256 columns, meta.{F} says 128", f"{EX}2.down: 256 columns"),
    ("align_blocks_2", "align_blocks must be 1, got 2", ".align_blocks: 2 != 1"),
])
def test_refusal_vectors(case, text, text2):
    _refused(VECTORS / "ragged_refused" / case, text, text2)


def test_reader_without_the_feature_refuses_by_name(monkeypatch):
    monkeypatch.setattr(hdr_mod, "KNOWN_REQUIRED_FEATURES_V2", frozenset())
    monkeypatch.setattr(r2_read, "KNOWN_REQUIRED_FEATURES_V2", frozenset())
    _refused(RAGGED, f"unsupported required_features ['{F}']", f"['{F}']")


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_check_spec_goes_red_on_a_planted_fault(tmp_path, capsys):
    def edit_expected(d):
        exp = json.loads((d / "EXPECTED.json").read_text(encoding="utf-8"))
        ent = exp["files"]["ragged"]["tensors"][f"{EX}2.down"]
        ent["orig_f32_b64"] = "AAAA" + ent["orig_f32_b64"][4:]
        (d / "EXPECTED.json").write_text(json.dumps(exp), encoding="utf-8")

    def accept_all(d):
        shutil.rmtree(d / "ragged_refused" / "no_feature")
        shutil.copytree(d / "ragged", d / "ragged_refused" / "no_feature")

    for name, plant, text in (("good", lambda d: None, ""), ("value", edit_expected, "differ from EXPECTED.json"),
                              ("refusal", accept_all, "no_feature was not refused")):
        shutil.copytree(VECTORS, tmp_path / name)
        plant(tmp_path / name)
        assert check_spec_20.check(vectors_dir=tmp_path / name) == (1 if text else 0)
        assert text in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------- the summary
def _blocks(blocks):
    return lambda m: m[F]["layers"]["0"].__setitem__("blocks", blocks)


TAMPER = {
    "flag_without_summary": (lambda m: m.pop(F), "is missing"),
    "summary_without_flag": (lambda m: m.pop("required_features"), "does not list"),
    "too_few_entries": (_blocks([3, 1]), "2 entries"),
    "too_many_entries": (_blocks([3, 1, 2, 1]), "4 entries"),
    "zero_blocks": (_blocks([3, 0, 2]), "in 1.."),
    "more_than_full": (_blocks([4, 1, 2]), "in 1.."),
    "not_an_integer": (_blocks([3, 1.0, 2]), "in 1.."),
    "none_narrower": (_blocks([3, 3, 3]), "no expert is narrower than full_blocks 3"),
    "align_true": (lambda m: m[F].__setitem__("align_blocks", True), "align_blocks must be 1", ".align_blocks: True != 1"),
    "block_64": (lambda m: m[F].__setitem__("block", 64), ".block must be 128", ".block: 64 != 128"),
    "unknown_key": (lambda m: m[F].__setitem__("note", "x"), "exactly align_blocks, block and layers"),
    "no_layers": (lambda m: m[F].__setitem__("layers", {}), "must be a non-empty object"),
    "layer_without_records": (lambda m: m[F]["layers"].__setitem__("1", {"blocks": [1, 2], "full_blocks": 2}),
                              "layers['1']: blocks has 2 entries", "no routed-expert records of layers ['1']"),
    "padded_key": (lambda m: m[F]["layers"].__setitem__("00", m[F]["layers"].pop("0")), "without padding"),
    "newline_key": (lambda m: m[F]["layers"].__setitem__("0\n", m[F]["layers"].pop("0")), "without padding"),
    "a8_block_256": (lambda m: m.__setitem__("a8_block_size", 256), "a8_block_size"),
}


@pytest.mark.parametrize("case", sorted(TAMPER))
def test_tampered_summary_is_refused(tmp_path, case):
    edit, *texts = TAMPER[case]
    _refused(_rewrite_v2_manifest(RAGGED, tmp_path / case, lambda h: edit(h["meta"])), *texts)


def test_whole_token_a8_is_accepted(tmp_path):
    for case, edit in (("null", lambda h: h["meta"].__setitem__("a8_block_size", None)),
                       ("absent", lambda h: h["meta"].pop("a8_block_size"))):
        ok = _rewrite_v2_manifest(RAGGED, tmp_path / case, edit)
        assert _verify(ok)["ok"] is True
        fitq_read(ok).close()
        r2_read.FitqFile(str(ok))


def test_rotations_and_record_sets_of_a_listed_layer():
    man = json.loads((RAGGED / "fitq_manifest.json").read_text(encoding="utf-8"))

    def check(edit):
        tensors = json.loads(json.dumps(man["tensors"]))
        edit(tensors)
        return hdr_mod.check_ragged_experts(man["meta"], tensors, "x")

    assert check(lambda t: None) == man["meta"][F]["layers"]
    for edit, text in (
        (lambda t: t[f"{EX}1.down"].__setitem__("rot_in", 64), "1.down needs rot_in 128, has 64"),
        (lambda t: t[f"{EX}1.gate_up"].__setitem__("rot_out", 64), "1.gate_up needs rot_out 128, has 64"),
        (lambda t: t[f"{EX}1.down"].__setitem__("shape", [D, 0]), "is not [N, K] with N, K positive"),
        (lambda t: t.pop(f"{EX}1.down"), "layer 0 expert 1: needs a down record"),
        (lambda t: t.pop(f"{EX}1.gate_up"), "layer 0 expert 1: needs a down record"),
    ):
        with pytest.raises(HxFormatError) as e:
            check(edit)
        assert text in str(e.value), str(e.value)


# ---------------------------------------------------------------------------------------------------- other layers
@pytest.mark.parametrize("draft", ["mtp.layers.", "mtp_layers."])
def test_drafting_layer_is_listed_as_mtp_under_both_spellings(tmp_path, draft):
    out = _write(tmp_path / "draft", {0: [256, 128]}, _summary([2, 1], 2, "mtp.0"), draft=draft)
    assert _verify(out)["ok"] is True
    at = f"{draft}0.mlp.experts."
    _same_experts(out, "mtp.0", {(e, k): v for e in range(2) for k, v in (
        ("down", f"{at}{e}.down"), ("rows", [f"{at}{e}.gate_up"]))})
    bad = _rewrite_v2_manifest(out, tmp_path / "bad", lambda h: h["meta"].update(_summary([2, 2], 3, "mtp.0")))
    _refused(bad, f"{at}1.down")


@pytest.mark.parametrize("projs", [("gate", "up"), ("up",)])
def test_separate_and_ungated_records(tmp_path, projs):
    out = _write(tmp_path / "out", {0: [128, 256]}, _summary([1, 2], 3), projs=projs)
    ex = _same_experts(out, 0, {(e, k): v for e in range(2) for k, v in (
        ("down", f"{EX}{e}.down"), ("rows", [f"{EX}{e}.{p}" for p in projs]))})
    assert ex["gate_up_proj"].shape == (2, len(projs) * I, D)


def test_unlisted_layer_in_a_ragged_file(tmp_path, monkeypatch):
    """It has one width, and as many gate / up rows as its down has columns (or twice that, in every expert)."""
    good = _write(tmp_path / "good", {0: [256, 128], 1: [256, 256]}, _summary([2, 1], 2))
    assert _verify(good)["ok"] is True
    monkeypatch.setattr("fitq.format.header.check_ragged_experts", lambda *a, **k: {})   # let the writer write faults
    files = {
        "widths": ({0: [256, 128], 1: [256, 128]}, None, "layer 1"),
        "rows": ({0: [256, 128], 1: [128, 128]}, {(1, 0): 384, (1, 1): 384}, "layer 1"),
        "one_half": ({0: [256, 128], 1: [128, 128]}, {(1, 1): 128}, "layer 1"),
        "listed_rows": ({0: [256, 128]}, {(0, 1): 384}, "layer 0"),
    }
    for name, (layers, rows, _) in files.items():
        _write(tmp_path / name, layers, _summary([2, 1], 2), rows=rows)
    monkeypatch.undo()
    for name, (_, _, text) in files.items():
        _refused(tmp_path / name, text)


def test_config_width_is_checked_by_verify(tmp_path):
    """The manifest alone does not hold the model's expert width; ``fitq verify`` takes it from config.json."""
    receipt = _verify(_with_config(RAGGED, tmp_path / "ok", I))
    assert receipt["ok"] is True and not receipt["warnings"]
    with pytest.raises(VerifyError, match="full_blocks 3 is 384 neurons, the model config has 512"):
        _verify(_with_config(RAGGED, tmp_path / "wide", 512))
    stock = _write(tmp_path / "stock", {0: [256, 256]}, {})
    assert _verify(_with_config(stock, tmp_path / "stock_ok", 256))["ok"] is True
    with pytest.raises(VerifyError, match="have 256 intermediate neurons, the model config has 384"):
        _verify(_with_config(stock, tmp_path / "stock_narrow", I))


# ---------------------------------------------------------------------------------------------------- without the feature
def test_ordinary_checkpoints_read_as_before(tmp_path):
    out = _write(tmp_path / "stock", {0: [256, 256]}, {})
    assert "required_features" not in json.loads((out / "fitq_manifest.json").read_text(encoding="utf-8"))["meta"]
    receipt = _verify(out)
    assert receipt["ok"] is True and not receipt["warnings"]
    with fitq_read(out) as f:
        assert f.ragged_experts == {}
        assert torch.equal(f.experts(0)["down_proj"], torch.stack([f.weight(f"{EX}{e}.down") for e in range(2)]))
    # Different widths that are not whole blocks (small test files) stay readable.
    odd = _write(tmp_path / "odd", {0: [48, 32]}, {})
    assert _verify(odd)["ok"] is True
    with fitq_read(odd) as f:
        assert f.weight(f"{EX}0.down").shape == (D, 48)
    r2_read.FitqFile(str(odd))


# ---------------------------------------------------------------------------------------------------- consumers
def test_verify_reports_tensor_parallel_degrees_of_the_full_width(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(verify_mod, "native_tp_compatibility", lambda col, **kw: seen.append(
        (sorted(col), sorted(kw["fused_gate_up"]))) or native_tp_compatibility(col, **kw))
    stock = _write(tmp_path / "stock", {0: [I, I, I]}, {})
    assert _verify(RAGGED)["native_tp"] == _verify(stock)["native_tp"]
    assert seen[0] == seen[1] == ([(I, 128)] * 3, [(2 * I, 128)] * 3)


def test_eval_and_heal_refuse_a_ragged_layer():
    with fitq_read(RAGGED) as f:
        with pytest.raises(HxFormatError, match="layer 0 has routed experts of different widths"):
            GroupedFitq2PackedExperts(f, 0, None, a8_block_size=128, device=torch.device("cpu"))
        with pytest.raises(HxFormatError, match="layer 0 has routed experts of different widths"):
            _apply_hx_layer(SimpleNamespace(st=None), torch.nn.Module(), 0, f, {})
