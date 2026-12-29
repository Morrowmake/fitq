# SPDX-License-Identifier: Apache-2.0
"""Readers of ragged routed experts (``meta.ragged_expert_intermediate``): the main reader, ``fitq verify`` and
the independent ``reader2`` accept a ragged file, pad it to full width the same way, and refuse a manifest
whose summary and records disagree.

No encoder option is used here: the ragged files are put together from ordinary conversions of the same tiny model
at three expert widths (:func:`_ragged_from`), so these tests need the readers alone."""
from __future__ import annotations

import copy
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import tests.test_multi_output_convert as moc
import tests.test_v2_spec_and_reader2 as v2t
from fitq.format import header as hdr_mod
from fitq.format.codes import CodeChoice
from fitq.format.container import (
    FORMAT_VERSION_20,
    MANIFEST_NAME,
    NAMES_01,
    HxFormatError,
    PackedTensor,
    Plain8Tensor,
    SignVector,
    Writer,
    header10_text,
    read as fitq_read,
    read_safetensors_header,
)
from fitq.format.hadamard import native_tp_compatibility
from fitq.format.header import Names
from fitq.format.writer import PrepackedRecord
from fitq.format.reader import refuse_ragged_experts
from fitq.verify import VerifyError, format_receipt, verify_target

READER2_DIR = Path(__file__).resolve().parent.parent / "reader2"
if str(READER2_DIR) not in sys.path:
    sys.path.insert(0, str(READER2_DIR))
import fitq_read as r2_read  # noqa: E402

F = hdr_mod.RAGGED_FEATURE
I = 384   # three 128-neuron blocks per expert
D = 64
P = "model.layers.1.mlp.experts."
BLOCKS = [3, 2, 2, 1]


def _convert(root: Path, width: int) -> Path:
    """An ordinary conversion of the tiny gated MoE model with ``width`` intermediate neurons per routed expert."""
    model_dir = moc._make_tiny_moe_ling3(root / f"model_{width}", balanced_router=True, moe_intermediate_size=width)
    calib_dir = moc._make_calib_dir(root / f"calib_{width}", rows=8, seq_len=32)
    out = root / f"out_{width}"
    argv = moc._base_driver_argv(model_dir, calib_dir, out, root / f"work_{width}")
    moc._run_driver([x for x in argv if x != "--allow-split-groups"])
    return out


def _records(folder: Path, only=None) -> dict[str, PrepackedRecord]:
    """The stored records of a one-shard package, as the writer takes them back (``only``: these names)."""
    hdr = _manifest(folder)
    meta = hdr["meta"]
    assert len(meta["shards"]) == 1
    shard_p = folder / meta["shards"][0]["file"]
    with open(shard_p, "rb") as sf:
        doff, st_hdr, _ = read_safetensors_header(sf, shard_p.stat().st_size, str(shard_p))
    raw = np.frombuffer(shard_p.read_bytes(), dtype=np.uint8)

    def part(key: str) -> torch.Tensor:
        p0, p1 = st_hdr[key]["data_offsets"]
        return torch.from_numpy(raw[doff + p0 : doff + p1].copy())

    names = Names.of(meta["names"]).meta()
    out = {}
    for name, entry in hdr["tensors"].items():
        if only is not None and name not in only:
            continue
        e = {k: v for k, v in entry.items() if k not in ("parts", "shard")}
        if e["kind"] in ("packed", "plain8"):
            e["s_row_dtype"] = "fp32"
        parts = {p: part(key) for p, key in entry["parts"].items()}
        out[name] = PrepackedRecord(name=name, entry=e, parts=parts, sha256=meta["tensor_sha256"][name], names_meta=names)
    return out


def _ragged_from(base: Path, dst: Path, donors: dict[int, Path]) -> Path:
    """The package ``base`` written again with expert ``e`` of layer 1 taken from the same expert of the narrower
    package ``donors[e]`` (its fused gate / up matrix, its down matrix and that matrix's input signs), and with the
    feature and its summary declared. The package's own writer lays out the weight file and computes the hashes
    and the signature; the model files beside the manifest are those of ``base``."""
    hdr = _manifest(base)
    recs = _records(base)
    for e, donor in donors.items():
        recs.update(_records(donor, only=(f"{P}{e}.gate_up", f"{P}{e}.down", f"L1.in.mlp.experts.{e}.down")))
    widths = [int(recs[f"{P}{e}.down"].entry["shape"][1]) for e in range(4)]
    meta = {k: v for k, v in hdr["meta"].items()
            if k not in ("signature", "weights_sha256", "tensor_sha256", "shards", "file_bytes", "total_bytes")}
    meta["required_features"] = [F]
    meta[F] = {"align_blocks": 1, "block": 128,
               "layers": {"1": {"blocks": [w // 128 for w in widths], "full_blocks": I // 128}}}
    w = Writer(dst, dst.parent / f"spool_{dst.name}", names=Names.of(hdr["meta"]["names"]))
    for name in hdr["tensors"]:
        w.add(recs[name])
    w.close(meta)
    for ch in base.iterdir():
        if ch.is_file() and ch.name != MANIFEST_NAME and ".safetensors" not in ch.name:
            (dst / ch.name).write_bytes(ch.read_bytes())
    return dst


def _expand(gu: torch.Tensor, dn: torch.Tensor, width: int, *, gated: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """What a reader must return for a stored expert: zero columns after ``down``'s, and zero rows after the gate
    rows and after the up rows (each half of a fused matrix on its own)."""
    k, halves = int(dn.shape[1]), 2 if gated else 1
    gu_x, dn_x = gu.new_zeros((halves * width, gu.shape[1])), dn.new_zeros((dn.shape[0], width))
    dn_x[:, :k] = dn
    for h in range(halves):
        gu_x[h * width : h * width + k] = gu[h * k : (h + 1) * k]
    return gu_x, dn_x


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """Packages of one tiny gated MoE model (layer 1: 4 routed experts of 3 blocks): ``stock`` is an ordinary
    conversion, ``ragged`` keeps 3 / 2 / 2 / 1 blocks and ``narrow`` 2 blocks in every expert."""
    import importlib.util
    import types

    root = tmp_path_factory.mktemp("ragged")
    with pytest.MonkeyPatch.context() as mp:
        if importlib.util.find_spec("transformers") is None and "transformers" not in sys.modules:
            mp.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="0.0-stub"))
        orig = moc.PMCode._encode

        def _encode(self, X, keep=None, info=None, out_dec=None):
            if not X.is_cuda and not X.is_mps:
                return moc._cpu_fitq2_encode(self, X, keep=keep, info=info, out_dec=out_dec)
            return orig(self, X, keep, info, out_dec=out_dec)

        mp.setattr(moc.PMCode, "_encode", _encode)
        stock, two, one = (_convert(root, w) for w in (I, 256, 128))
    return {
        "stock": stock,
        "ragged": _ragged_from(stock, root / "ragged", {1: two, 2: two, 3: one}),
        "narrow": _ragged_from(stock, root / "narrow", {e: two for e in range(4)}),
    }


def _manifest(folder: Path) -> dict:
    return json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))


def _refused_everywhere(folder: Path, verify_text: str, reader_text: str, reader2_text: str) -> None:
    """``folder`` is refused by ``fitq verify``, the main reader and reader2, each naming what is wrong."""
    with pytest.raises(VerifyError) as ev:
        verify_target(folder)
    assert verify_text in str(ev.value), str(ev.value)
    with pytest.raises(HxFormatError) as eh:
        fitq_read(folder).close()
    assert reader_text in str(eh.value), str(eh.value)
    with pytest.raises(r2_read.Refused) as e2:
        r2_read.FitqFile(str(folder))
    assert reader2_text in str(e2.value), str(e2.value)


# ----------------------------------------------------------------------------------------------------------------------
# a real ragged file
# ----------------------------------------------------------------------------------------------------------------------
def test_ragged_file_reads_verifies_and_pads_to_full_width(packages):
    out = packages["ragged"]
    meta = _manifest(out)["meta"]
    assert meta["required_features"] == [F]
    assert meta[F]["layers"] == {"1": {"blocks": BLOCKS, "full_blocks": 3}}

    assert verify_target(out)["ok"] is True
    f = fitq_read(out)
    try:
        assert f.required_features == [F]
        assert f.ragged_experts == meta[F]["layers"]
        assert f.expert_width(1) == I and f.expert_width(0) is None
        ex = f.experts(1)
        assert tuple(ex["gate_up_proj"].shape) == (4, 2 * I, D)
        assert tuple(ex["down_proj"].shape) == (4, D, I)
        for e, n in enumerate(BLOCKS):
            w = 128 * n
            gu, dn = f.weight(f"{P}{e}.gate_up"), f.weight(f"{P}{e}.down")
            assert tuple(gu.shape) == (2 * w, D) and tuple(dn.shape) == (D, w)
            want_gu, want_dn = _expand(gu, dn, I, gated=True)
            assert torch.equal(ex["gate_up_proj"][e], want_gu)
            assert torch.equal(ex["down_proj"][e], want_dn)
            # Each fused half is padded on its own: gate rows stay at 0, up rows start at the full width.
            assert torch.equal(ex["gate_up_proj"][e, :w], gu[:w])
            assert torch.equal(ex["gate_up_proj"][e, I : I + w], gu[w:])
            assert not ex["gate_up_proj"][e, w:I].any() and not ex["gate_up_proj"][e, I + w :].any()
            assert not ex["down_proj"][e, :, w:].any()
        with pytest.raises(HxFormatError, match="different widths"):
            refuse_ragged_experts(f, 1, "this test")
        refuse_ragged_experts(f, 0, "this test")
    finally:
        f.close()


def test_stock_file_is_unchanged_for_readers(packages):
    out = packages["stock"]
    meta = _manifest(out)["meta"]
    assert "required_features" not in meta and F not in meta
    assert verify_target(out)["ok"] is True
    f = fitq_read(out)
    try:
        assert f.ragged_experts == {} and f.expert_width(1) == I
        ex = f.experts(1)
        assert torch.equal(ex["gate_up_proj"], torch.stack([f.weight(f"{P}{e}.gate_up") for e in range(4)]))
        assert torch.equal(ex["down_proj"], torch.stack([f.weight(f"{P}{e}.down") for e in range(4)]))
        refuse_ragged_experts(f, 1, "this test")
    finally:
        f.close()
    r2 = r2_read.FitqFile(str(out))
    assert r2.ragged_layers == {} and r2.expert_width(1) == I


def test_reader2_agrees_on_weights_and_expansion(packages):
    out = packages["ragged"]
    r2 = r2_read.FitqFile(str(out))
    assert r2.required_features == [F]
    assert r2.ragged_layers == {"1": {"blocks": BLOCKS, "full_blocks": 3}}
    assert r2.expert_width("1") == I and r2.expert_width(1) == I
    f = fitq_read(out)
    try:
        ex = f.experts(1)
        for e, n in enumerate(BLOCKS):
            w = 128 * n
            for proj in ("gate_up", "down"):
                a = f.weight(f"{P}{e}.{proj}").numpy()
                b = r2.decode(f"{P}{e}.{proj}")[2]
                assert a.shape == b.shape
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-6)
            gu, dn = r2.expert(1, e)
            assert gu.shape == (2 * I, D) and dn.shape == (D, I)
            np.testing.assert_allclose(gu, ex["gate_up_proj"][e].numpy(), rtol=0, atol=1e-6)
            np.testing.assert_allclose(dn, ex["down_proj"][e].numpy(), rtol=0, atol=1e-6)
            assert not gu[w:I].any() and not gu[I + w :].any() and not dn[:, w:].any()
            gu_s, dn_s = r2.expert(1, e, expand=False)
            assert gu_s.shape == (2 * w, D) and dn_s.shape == (D, w)
            assert np.array_equal(gu_s[:w], gu[:w]) and np.array_equal(gu_s[w:], gu[I : I + w])
    finally:
        f.close()


# ----------------------------------------------------------------------------------------------------------------------
# manifests whose summary and records disagree
# ----------------------------------------------------------------------------------------------------------------------
def _set(path: list, value):
    def mutate(h):
        node = h["meta"]
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
    return mutate


def _drop_summary(h):
    del h["meta"][F]


def _drop_flag(h):
    del h["meta"]["required_features"]


def _drop_both(h):
    del h["meta"][F]
    del h["meta"]["required_features"]


TAMPER = {
    "flag_without_summary": (_drop_summary, "is missing", "summary is missing"),
    "summary_without_flag": (_drop_flag, "does not list", "does not list"),
    "blocks_too_short": (_set([F, "layers", "1", "blocks"], [3, 2, 2]), "blocks has 3 entries", "3 entries"),
    "blocks_too_long": (_set([F, "layers", "1", "blocks"], [3, 2, 2, 1, 1]), "blocks has 5 entries", "5 entries"),
    "zero_blocks": (_set([F, "layers", "1", "blocks"], [3, 2, 2, 0]), "layer 1 expert 3", "blocks[3]"),
    "more_than_full": (_set([F, "layers", "1", "blocks"], [4, 2, 2, 1]), "layer 1 expert 0", "blocks[0]"),
    "not_integer": (_set([F, "layers", "1", "blocks"], [3, 2.0, 2, 1]), "layer 1 expert 1", "blocks[1]"),
    "align_two": (_set([F, "align_blocks"], 2), "align_blocks must be 1, got 2", ".align_blocks: 2 != 1"),
    "align_zero": (_set([F, "align_blocks"], 0), "align_blocks must be 1, got 0", ".align_blocks: 0 != 1"),
    "align_true": (_set([F, "align_blocks"], True), "align_blocks must be 1, got True", ".align_blocks: True != 1"),
    "block_not_128": (_set([F, "block"], 64), "block must be 128", ".block"),
    "summary_disagrees_with_shape": (
        _set([F, "layers", "1", "blocks"], [3, 2, 1, 1]), "layer 1 expert 2", "blocks[2]"),
    "layer_without_records": (
        _set([F, "layers", "0"], {"blocks": [1, 2], "full_blocks": 2}), "layers['0']", "layers['0']"),
    "padded_layer_key": (
        lambda h: h["meta"][F]["layers"].__setitem__("01", h["meta"][F]["layers"].pop("1")),
        "layers['01']", "layers['01']"),
    "unknown_summary_key": (_set([F, "note"], "x"), "exactly align_blocks, block and layers", "exactly"),
    "a8_block_256": (_set(["a8_block_size"], 256), "a8_block_size", "a8_block_size"),
}


@pytest.mark.parametrize("case", sorted(TAMPER))
def test_tampered_summary_is_refused_by_every_reader(packages, tmp_path, case):
    mutate, text, text2 = TAMPER[case]
    bad = v2t._rewrite_v2_manifest(packages["ragged"], tmp_path / case, mutate)
    _refused_everywhere(bad, text, text, text2)


def test_whole_token_a8_is_accepted_with_ragged_experts(packages, tmp_path):
    """``meta.a8_block_size`` may be 128, null (whole-token A8) or absent; only another block size is refused."""
    for case, mutate in (("null", _set(["a8_block_size"], None)), ("absent", lambda h: h["meta"].pop("a8_block_size", None))):
        ok = v2t._rewrite_v2_manifest(packages["ragged"], tmp_path / case, mutate)
        man = _manifest(ok)
        assert man["meta"].get("a8_block_size", "absent") in (None, "absent")
        assert hdr_mod.check_ragged_experts(man["meta"], man["tensors"], "x", config_width=I) == man["meta"][F]["layers"]
        with fitq_read(ok) as f:
            assert f.ragged_experts == man["meta"][F]["layers"]
        assert r2_read.FitqFile(str(ok)).ragged_layers == man["meta"][F]["layers"]


def test_expert_record_sets_are_checked_on_open(packages, tmp_path):
    """A width of zero, a missing projection, an expert missing from 0..E-1 and two records for one projection are
    refused when the file is opened, by name, in listed and unlisted layers; none ends in a Python error later."""
    man = _manifest(packages["stock"])
    meta, tensors = man["meta"], copy.deepcopy(man["tensors"])
    tensors[f"{P}3.down"]["shape"] = [D, 0]
    tensors[f"{P}3.gate_up"]["shape"] = [0, D]
    with pytest.raises(HxFormatError, match="layer 1 expert 3: .* has no \\[N, K\\] shape of positive integers"):
        hdr_mod.check_ragged_experts(meta, tensors, "x", config_width=I)
    with pytest.raises(HxFormatError, match="the key must be '<l>' or 'mtp.<i>'"):      # a trailing newline
        rag = _manifest(packages["ragged"])
        rag["meta"][F]["layers"]["1\n"] = rag["meta"][F]["layers"].pop("1")
        hdr_mod.check_ragged_experts(rag["meta"], rag["tensors"], "x")

    def zero_width(h):
        h["tensors"][f"{P}3.down"]["shape"] = [D, 0]

    def no_gate_up(h):
        del h["tensors"][f"{P}2.gate_up"]

    def no_last_but_one(h):
        for p in ("gate_up", "down"):
            del h["tensors"][f"{P}2.{p}"]

    for kind in ("stock", "ragged"):
        for case, mutate, text in (
            ("zero_width", zero_width, "is not [N, K] with N, K positive"),
            ("no_gate_up", no_gate_up, "layer 1: its routed experts must be 0..E-1, each with"),
            ("hole", no_last_but_one, "layer 1: its routed experts must be 0..E-1, each with"),
        ):
            bad = v2t._rewrite_v2_manifest(packages[kind], tmp_path / f"{kind}_{case}", mutate)
            with pytest.raises(r2_read.Refused) as e2:
                r2_read.FitqFile(str(bad))
            assert text in str(e2.value), (kind, case, str(e2.value))
    # Two names for one projection (the payload names of a real file allow no such manifest, so on the records):
    from types import SimpleNamespace

    rec = man["tensors"][f"{P}1.gate_up"]
    two = SimpleNamespace(meta=man["meta"], skipped=set(),
                          tensors={**man["tensors"], f"{P}1.gate": rec, f"{P}1.gate_proj": rec})
    with pytest.raises(r2_read.Refused, match="are both the gate record of expert 1 of layer 1"):
        r2_read.FitqFile._expert_records(two)


def test_file_without_the_feature_keeps_stock_behaviour(packages, tmp_path):
    """Flag and summary both removed from a ragged file: unequal widths in whole 128-neuron blocks cannot come
    from a writer without the feature, so every reader refuses on open. Anything else without the feature reads
    as it always did."""
    bad = v2t._rewrite_v2_manifest(packages["ragged"], tmp_path / "neither", _drop_both)
    text = "between 128 and 384 intermediate neurons in whole 128-neuron blocks"
    _refused_everywhere(bad, text, text, text)

    man = _manifest(packages["stock"])
    meta, tensors = copy.deepcopy(man["meta"]), copy.deepcopy(man["tensors"])
    assert hdr_mod.check_ragged_experts(meta, tensors, "x", config_width=I) == {}
    # Unequal widths that are not whole blocks (as in older test files) stay readable where the config is unknown.
    odd = copy.deepcopy(tensors)
    odd[f"{P}1.down"]["shape"] = [D, 48]
    assert hdr_mod.check_ragged_experts(meta, odd, "x") == {}
    # With a known config width and no feature: an expert's gate / up rows must still match its down columns.
    short = copy.deepcopy(tensors)
    rows = short[f"{P}0.gate_up"]["shape"][0]
    short[f"{P}0.gate_up"]["shape"][0] = rows - 128
    assert hdr_mod.check_ragged_experts(meta, short, "x") == {}          # config unknown: as in v2.0.3
    with pytest.raises(HxFormatError, match=f"layer 1 expert 0: .* has {rows - 128} rows"):
        hdr_mod.check_ragged_experts(meta, short, "x", config_width=I)
    # ... and a layer narrowed uniformly is refused against the config.
    narrow = copy.deepcopy(tensors)
    for e in range(4):
        narrow[f"{P}{e}.down"]["shape"][1] = 256
        narrow[f"{P}{e}.gate_up"]["shape"][0] = 512
    assert hdr_mod.check_ragged_experts(meta, narrow, "x") == {}
    with pytest.raises(HxFormatError, match="has 256 intermediate neurons, the model config has 384"):
        hdr_mod.check_ragged_experts(meta, narrow, "x", config_width=I)

    # With the feature, a layer that is not listed needs one width for all its experts.
    man = _manifest(packages["ragged"])
    meta, tensors = copy.deepcopy(man["meta"]), copy.deepcopy(man["tensors"])
    for name in [n for n in tensors if n.startswith("model.layers.1.") or n.startswith("L1.")]:
        tensors[name.replace("model.layers.1.", "model.layers.3.").replace("L1.", "L3.")] = dict(
            tensors[name],
            **({"sign_in": tensors[name]["sign_in"].replace("L1.", "L3.")} if tensors[name].get("sign_in") else {}),
        )
    with pytest.raises(HxFormatError, match="layer 3 expert 1 has 256 intermediate neurons, others have 384"):
        hdr_mod.check_ragged_experts(meta, tensors, "x")
    meta[F]["layers"]["3"] = meta[F]["layers"]["1"]
    assert sorted(hdr_mod.check_ragged_experts(meta, tensors, "x")) == ["1", "3"]


def test_full_blocks_must_match_the_config_width(packages, tmp_path):
    """Only ``fitq verify`` knows the config's width (model settings + config.json beside the manifest)."""
    def mutate(h):
        h["meta"][F]["layers"]["1"]["full_blocks"] = 4

    bad = v2t._rewrite_v2_manifest(packages["ragged"], tmp_path / "full4", mutate)
    with pytest.raises(VerifyError, match="full_blocks 4 is 512 neurons, the model config has 384"):
        verify_target(bad)
    # Without the config the summary is self-consistent, so the readers that see the manifest alone accept it.
    fitq_read(bad).close()
    assert r2_read.FitqFile(str(bad)).expert_width(1) == 512

    # full_blocks below an expert's width: verify sees the config first, the other readers the expert.
    low = v2t._rewrite_v2_manifest(
        packages["ragged"], tmp_path / "full2", _set([F, "layers", "1", "full_blocks"], 2)
    )
    _refused_everywhere(low, "the model config has 384", "layer 1 expert 0", "blocks[0]")


def test_unlisted_layer_narrower_than_the_config_is_refused(packages, tmp_path):
    out = packages["narrow"]
    meta = _manifest(out)["meta"]
    assert meta[F]["layers"] == {"1": {"blocks": [2, 2, 2, 2], "full_blocks": 3}}
    assert verify_target(out)["ok"] is True
    f = fitq_read(out)
    try:
        assert tuple(f.experts(1)["down_proj"].shape) == (4, D, I)
    finally:
        f.close()

    # All experts equally narrow and the layer taken out of the summary: only the config's width shows it.
    bad = v2t._rewrite_v2_manifest(out, tmp_path / "unlisted", _drop_both)
    with pytest.raises(VerifyError, match="layer 1 expert 0 has 256 intermediate neurons, the model config has 384"):
        verify_target(bad)
    tensors, m = _manifest(bad)["tensors"], _manifest(bad)["meta"]
    with pytest.raises(HxFormatError, match="does not list the layer"):
        hdr_mod.check_ragged_experts(m, tensors, "x", config_width=I)
    assert hdr_mod.check_ragged_experts(m, tensors, "x") == {}
    # The manifest alone cannot show it: these two readers take the file for a model of width 256.
    f = fitq_read(bad)
    try:
        assert f.expert_width(1) == 256
    finally:
        f.close()
    assert r2_read.FitqFile(str(bad)).expert_width(1) == 256

    # Listed, but no expert narrower than full_blocks.
    same = v2t._rewrite_v2_manifest(out, tmp_path / "same", _set([F, "layers", "1", "full_blocks"], 2))
    _refused_everywhere(same, "the model config has 384", "no expert is narrower than full_blocks 2",
                        "no expert is narrower than full_blocks 2")
    with pytest.raises(HxFormatError, match="no expert is narrower than full_blocks 2"):
        hdr_mod.check_ragged_experts(_manifest(same)["meta"], _manifest(same)["tensors"], "x", config_width=256)


def _with_config_width(src: Path, dst: Path, width: int) -> Path:
    """Copy ``src`` with ``moe_intermediate_size`` of its config.json changed and the manifest's hash of that
    file, weights digest and signature recomputed."""
    def mutate(h):
        cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
        cfg["text_config"]["moe_intermediate_size"] = width
        raw = json.dumps(cfg, indent=2).encode("utf-8")
        (dst / "config.json").write_bytes(raw)
        h["meta"]["source_files"]["config.json"] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    return v2t._rewrite_v2_manifest(src, dst, mutate)


def test_unlisted_layer_must_be_at_exactly_the_config_width(packages, tmp_path):
    """Wider than the config is refused like narrower, with and without the feature in the file."""
    same = _with_config_width(packages["stock"], tmp_path / "same", I)
    assert verify_target(same)["ok"] is True
    wide = _with_config_width(packages["stock"], tmp_path / "wide", 256)
    with pytest.raises(VerifyError, match="layer 1 expert 0 has 384 intermediate neurons, the model config has 256"):
        verify_target(wide)
    narrow = _with_config_width(packages["stock"], tmp_path / "narrow", 512)
    with pytest.raises(VerifyError, match="layer 1 expert 0 has 384 intermediate neurons, the model config has 512"):
        verify_target(narrow)
    # The manifest alone does not hold the config's width.
    fitq_read(wide).close()
    r2_read.FitqFile(str(wide))

    man = _manifest(packages["ragged"])
    meta, tensors = copy.deepcopy(man["meta"]), copy.deepcopy(man["tensors"])
    for name in [n for n in tensors if n.startswith("model.layers.1.") or n.startswith("L1.")]:
        rec = dict(tensors[name])
        if rec.get("sign_in"):
            rec["sign_in"] = rec["sign_in"].replace("L1.", "L3.")
        if "mlp.experts." in name:   # layer 3: every expert at 512, wider than the config's 384
            if rec["kind"] == "signs":
                rec["n"] = 512
            elif name.endswith(".down"):
                rec["shape"] = [D, 512]
            else:
                rec["shape"] = [1024, D]
        tensors[name.replace("model.layers.1.", "model.layers.3.").replace("L1.", "L3.")] = rec
    assert hdr_mod.check_ragged_experts(meta, tensors, "x") == meta[F]["layers"]
    with pytest.raises(HxFormatError, match="layer 3 expert 0 has 512 intermediate neurons, the model config has 384"):
        hdr_mod.check_ragged_experts(meta, tensors, "x", config_width=I)
    # A listed layer's full_blocks check stays.
    with pytest.raises(HxFormatError, match="full_blocks 3 is 384 neurons, the model config has 512"):
        hdr_mod.check_ragged_experts(meta, tensors, "x", config_width=512)


def _write_two_layer_file(out_dir: Path, tmp_path: Path, monkeypatch, *, unlisted_rows: int, check: bool = True,
                          last_rows: int | None = None, draft: str | None = None) -> Path:
    """A file with the feature: layer 0 is listed (2 experts of 2 and 1 blocks), layer 1 is not (2 experts of
    128 neurons whose gate_up records have ``unlisted_rows`` rows; ``last_rows`` for its last expert).
    ``check=False`` writes what the writer would refuse. ``draft`` (a name prefix such as ``"mtp.layers."``): the
    listed experts belong to drafting layer 0 under that prefix instead of decoder layer 0."""
    g = torch.Generator().manual_seed(3)
    d = 16
    pre = "model.language_model.layers."

    def plain(name, layer, n, k, sign, rot_in, rot_out):
        return Plain8Tensor(
            name=name, layer=layer, shape=(n, k), u8=torch.randint(1, 255, (n, k), dtype=torch.uint8, generator=g),
            s_row=torch.linspace(0.02, 0.2, n, dtype=torch.float32), sign_in=sign, rot_in=rot_in,
            out_neg=(torch.rand(n, generator=g) < 0.5) if rot_out > 1 else None, rot_out=rot_out, role="experts",
        )

    recs = []
    for layer, widths, rows, rot_out in ((0, [256, 128], None, 128), (1, [128, 128], unlisted_rows, 64)):
        sk, field, at = (f"L{layer}", layer, f"{pre}{layer}") if layer or draft is None else ("MTP", -1, f"{draft}0")
        recs.append(SignVector(key=f"{sk}.in.mlp.experts.gate_up", neg=torch.rand(d, generator=g) < 0.5, block=16))
        for e, w in enumerate(widths):
            recs.append(SignVector(key=f"{sk}.in.mlp.experts.{e}.down", neg=torch.rand(w, generator=g) < 0.5, block=128))
            recs.append(plain(f"{at}.mlp.experts.{e}.gate_up", field,
                              (last_rows if (rows and last_rows and e == len(widths) - 1) else rows) or 2 * w, d,
                              f"{sk}.in.mlp.experts.gate_up", 16, rot_out))
            recs.append(plain(f"{at}.mlp.experts.{e}.down", field, d, w,
                              f"{sk}.in.mlp.experts.{e}.down", 128, 1))
    meta = {
        "snapshot": "2.0-dev", "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128,
        "required_features": [F],
        F: {"align_blocks": 1, "block": 128, "layers": {"0" if draft is None else "mtp.0": {"blocks": [2, 1], "full_blocks": 2}}},
    }
    with monkeypatch.context() as mp:
        if not check:
            mp.setattr(hdr_mod, "check_ragged_experts", lambda *a, **k: {})
        w = Writer(out_dir, tmp_path / f"sp_{out_dir.name}", names=NAMES_01)
        for r in recs:
            w.add(r)
        w.close(meta)
    return out_dir


@pytest.mark.parametrize("draft", ["mtp.layers.", "mtp_layers."])
def test_ragged_drafting_layer_reads_under_both_name_spellings(tmp_path, monkeypatch, draft):
    """A drafting layer with a narrower expert is listed as ``mtp.<i>``, however the checkpoint spells its prefix."""
    out = _write_two_layer_file(tmp_path / "draft", tmp_path, monkeypatch, unlisted_rows=256, draft=draft)
    assert f"{draft}0.mlp.experts.1.down" in _manifest(out)["tensors"]
    receipt = verify_target(out, require_folder_files=False)
    assert receipt["ok"] is True
    f, r2 = fitq_read(out), r2_read.FitqFile(str(out))
    try:
        assert f.expert_width("mtp") == f.expert_width("mtp.0") == r2.expert_width("mtp.0") == 256
        ex = f.experts("mtp")
        assert tuple(ex["gate_up_proj"].shape) == (2, 512, 16) and tuple(ex["down_proj"].shape) == (2, 16, 256)
        gu, dn = (f.weight(f"{draft}0.mlp.experts.1.{p}") for p in ("gate_up", "down"))
        want_gu, want_dn = _expand(gu, dn, 256, gated=True)
        assert torch.equal(ex["gate_up_proj"][1], want_gu) and torch.equal(ex["down_proj"][1], want_dn)
        for e in range(2):
            gu2, dn2 = r2.expert("mtp.0", e)
            np.testing.assert_allclose(gu2, ex["gate_up_proj"][e].numpy(), rtol=0, atol=1e-6)
            np.testing.assert_allclose(dn2, ex["down_proj"][e].numpy(), rtol=0, atol=1e-6)
        with pytest.raises(HxFormatError, match="layer mtp.0 has routed experts of different widths"):
            refuse_ragged_experts(f, "mtp", "this test")
    finally:
        f.close()

    # The summary is held against the drafting layer's records too: a wrong width is refused by every reader.
    bad = v2t._rewrite_v2_manifest(out, tmp_path / "bad", _set([F, "layers", "mtp.0", "blocks"], [2, 2]))
    text = "layer mtp.0"
    with pytest.raises(VerifyError) as ev:
        verify_target(bad, require_folder_files=False)
    assert text in str(ev.value), str(ev.value)
    with pytest.raises(HxFormatError, match=text):
        fitq_read(bad).close()
    with pytest.raises(r2_read.Refused, match="mtp.0"):
        r2_read.FitqFile(str(bad))


def test_unlisted_layer_projections_must_match_and_unknown_config_is_said_plainly(tmp_path, monkeypatch):
    good = _write_two_layer_file(tmp_path / "good", tmp_path, monkeypatch, unlisted_rows=256)
    f = fitq_read(good)
    try:
        assert tuple(f.experts(0)["down_proj"].shape) == (2, 16, 256)
        assert tuple(f.experts(1)["gate_up_proj"].shape) == (2, 256, 16)
    finally:
        f.close()
    assert r2_read.FitqFile(str(good)).expert(1, 0)[0].shape == (256, 16)
    # No config beside the manifest: the pass carries a warning that says the full width was not checked.
    receipt = verify_target(good, require_folder_files=False)
    assert receipt["ok"] is True and len(receipt["warnings"]) == 1
    assert "FULL WIDTH NOT CHECKED" in receipt["warnings"][0]
    assert "does not confirm" in receipt["warnings"][0]
    assert "WARNING:" in format_receipt(receipt) and "FULL WIDTH NOT CHECKED" in format_receipt(receipt)

    # An ungated expert's fused record (rows equal to down's columns) is fine too.
    ok1 = _write_two_layer_file(tmp_path / "single", tmp_path, monkeypatch, unlisted_rows=128)
    fitq_read(ok1).close()
    r2_read.FitqFile(str(ok1))

    # 192 rows are neither 128 nor 2 * 128: the writer refuses, and so does every reader of such a file.
    with pytest.raises(HxFormatError, match="has 192 rows"):
        _write_two_layer_file(tmp_path / "refused", tmp_path, monkeypatch, unlisted_rows=192)
    bad = _write_two_layer_file(tmp_path / "bad", tmp_path, monkeypatch, unlisted_rows=192, check=False)
    text = "layer 1 expert 0"
    with pytest.raises(HxFormatError) as eh:
        fitq_read(bad).close()
    assert text in str(eh.value) and "has 192 rows" in str(eh.value), str(eh.value)
    with pytest.raises(VerifyError) as ev:
        verify_target(bad, require_folder_files=False)
    assert text in str(ev.value) and "has 192 rows" in str(ev.value), str(ev.value)
    with pytest.raises(r2_read.Refused) as e2:
        r2_read.FitqFile(str(bad))
    assert text in str(e2.value) and "has 192 rows" in str(e2.value), str(e2.value)


def test_record_fields_of_a_ragged_layer_are_checked(packages):
    """Checks a re-signed manifest cannot reach without new payloads, on the records of a real file."""
    man = _manifest(packages["ragged"])
    meta, tensors = man["meta"], man["tensors"]
    assert hdr_mod.check_ragged_experts(meta, tensors, "x", config_width=I) == meta[F]["layers"]

    def bad(edit, text):
        t = copy.deepcopy(tensors)
        edit(t)
        with pytest.raises(HxFormatError) as e:
            hdr_mod.check_ragged_experts(meta, t, "x")
        assert text in str(e.value), str(e.value)

    down = f"{P}1.down"
    sign = tensors[down]["sign_in"]
    bad(lambda t: t[down].__setitem__("rot_in", 64), "rot_in 64")
    bad(lambda t: t[f"{P}1.gate_up"].__setitem__("rot_out", 64), "rot_out 64")
    bad(lambda t: t[sign].__setitem__("n", 384), "sign_in")
    bad(lambda t: t[sign].__setitem__("block", 64), "sign_in")
    bad(lambda t: t[down].__setitem__("sign_in", tensors[f"{P}2.down"]["sign_in"] + ".missing"), "sign_in")
    bad(lambda t: t[f"{P}1.gate_up"].__setitem__("shape", [384, D]), "layer 1 expert 1")
    bad(lambda t: t[f"{P}1.gate_up"].__setitem__("shape", [256, D]), "layer 1 expert 1")   # fused in 0, single in 1
    bad(lambda t: t.pop(f"{P}3.down"), "layer 1 expert 3: no down record")
    bad(lambda t: [t.pop(f"{P}3.{p}") for p in ("down", "gate_up")], "blocks has 4 entries")
    bad(lambda t: t.pop(f"{P}3.gate_up"), "no gate_up / gate / up record")

    # Separate gate and up records each carry 128 * n rows; an ungated expert has up rows only.
    for projs in (("gate", "up"), ("up",)):
        t = copy.deepcopy(tensors)
        for e, n in enumerate(BLOCKS):
            rec = t.pop(f"{P}{e}.gate_up")
            for p in projs:
                t[f"{P}{e}.{p}"] = dict(rec, shape=[128 * n, D])
        assert hdr_mod.check_ragged_experts(meta, t, "x") == meta[F]["layers"]
        t[f"{P}2.up"]["shape"] = [384, D]
        with pytest.raises(HxFormatError, match="layer 1 expert 2"):
            hdr_mod.check_ragged_experts(meta, t, "x")


def test_unknown_required_feature_is_still_refused_by_name(packages, tmp_path):
    bad = v2t._rewrite_v2_manifest(
        packages["ragged"], tmp_path / "extra", _set(["required_features"], [F, "zz_unknown_feature"])
    )
    with pytest.raises(HxFormatError, match=r"unsupported required_features \['zz_unknown_feature'\]"):
        fitq_read(bad).close()
    with pytest.raises(VerifyError, match=r"unsupported required_features \['zz_unknown_feature'\]"):
        verify_target(bad)
    with pytest.raises(r2_read.Refused, match=r"unsupported required feature\(s\) \['zz_unknown_feature'\]"):
        r2_read.FitqFile(str(bad))


def test_reader_without_the_feature_refuses_a_ragged_file_by_name(packages, monkeypatch):
    out = packages["ragged"]
    monkeypatch.setattr(hdr_mod, "KNOWN_REQUIRED_FEATURES_V2", frozenset())
    monkeypatch.setattr(r2_read, "KNOWN_REQUIRED_FEATURES_V2", frozenset())
    with pytest.raises(HxFormatError, match=r"unsupported required_features \['ragged_expert_intermediate'\]"):
        fitq_read(out).close()
    with pytest.raises(VerifyError, match=r"unsupported required_features \['ragged_expert_intermediate'\]"):
        verify_target(out)
    with pytest.raises(r2_read.Refused, match=r"\['ragged_expert_intermediate'\]"):
        r2_read.FitqFile(str(out))


# ----------------------------------------------------------------------------------------------------------------------
# tensor-parallel compatibility
# ----------------------------------------------------------------------------------------------------------------------
def test_verify_reports_tp_compatibility_from_the_full_width(packages, monkeypatch):
    """Ranks split a ragged expert in whole 128-blocks, so the TP degrees are those of the uncleaned model."""
    import fitq.verify as fv

    seen = []

    def spy(col, *args, **kw):
        seen.append((sorted(col), sorted(kw["row_sharded"]), sorted(kw["fused_gate_up"])))
        return native_tp_compatibility(col, *args, **kw)

    monkeypatch.setattr(fv, "native_tp_compatibility", spy)
    ragged, stock = verify_target(packages["ragged"]), verify_target(packages["stock"])
    assert ragged["native_tp"] == stock["native_tp"]
    assert not ragged["warnings"]
    # The widths the TP degrees are computed from are those of the uncleaned file, not 128 / 256 / 384.
    assert seen[0] == seen[1]
    assert (256, 128) not in seen[0][0] and seen[0][0].count((I, 128)) == 4
    assert seen[0][2] == [(2 * I, 128)] * 4
    # What the stored widths alone would give: 1 and 2 blocks cannot be split 3 ways in equal shares.
    assert 3 in native_tp_compatibility([(384, 128)], fused_gate_up=[(768, 128)])
    assert 3 not in native_tp_compatibility([(384, 128), (256, 128)], fused_gate_up=[(768, 128), (512, 128)])


# ----------------------------------------------------------------------------------------------------------------------
# row scales of an all-zero row
# ----------------------------------------------------------------------------------------------------------------------
TNAME = "model.language_model.layers.0.self_attn.q_proj.weight"


def _write_packed_with_scale(out_dir: Path, tmp_path: Path, scale: float) -> Path:
    cc = CodeChoice("fq4", snapshot="2.0-dev")
    st = v2t._det_states("fq4", 256, tag="min").reshape(1, 1, 256 // cc.V)
    w = Writer(out_dir, tmp_path / f"sp_{out_dir.name}", names=NAMES_01)
    w.add(PackedTensor(
        name=TNAME, layer=0, shape=(16, 16), states=st, s_row=torch.full((16,), scale, dtype=torch.float32),
        code=cc.describe(), sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="attn",
    ))
    w.close({"snapshot": "2.0-dev", "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128})
    return out_dir


def _patch_first_scale(src: Path, dst: Path, bits: int) -> Path:
    """Copy ``src`` with the first row scale of ``TNAME`` replaced, all hashes and the signature recomputed."""
    dst.mkdir()
    for ch in src.iterdir():
        (dst / ch.name).write_bytes(ch.read_bytes())
    hdr = _manifest(dst)
    shard_p = dst / hdr["meta"]["shards"][0]["file"]
    with open(shard_p, "rb") as sf:
        doff, st_hdr, _ = read_safetensors_header(sf, shard_p.stat().st_size, str(shard_p))
    raw = bytearray(shard_p.read_bytes())
    parts = hdr["tensors"][TNAME]["parts"]
    s0 = st_hdr[parts["s_row"]]["data_offsets"][0]
    raw[doff + s0 : doff + s0 + 4] = struct.pack("<I", bits)
    shard_p.write_bytes(bytes(raw))
    hdr["meta"]["shards"][0]["sha256"] = hashlib.sha256(bytes(raw)).hexdigest()
    th = hashlib.sha256()
    for pn in sorted(parts):
        p0, p1 = st_hdr[parts[pn]]["data_offsets"]
        th.update(raw[doff + p0 : doff + p1])
    hdr["meta"]["tensor_sha256"][TNAME] = th.hexdigest()
    meta = {k: v for k, v in hdr["meta"].items() if k not in ("signature", "weights_sha256")}
    (dst / MANIFEST_NAME).write_bytes(header10_text(meta, hdr["tensors"], version=FORMAT_VERSION_20))
    return dst


def test_smallest_normal_row_scale_is_accepted_and_smaller_is_refused(tmp_path):
    tiny = struct.unpack("<f", struct.pack("<I", 0x00800000))[0]
    assert tiny == 2.0 ** -126
    good = _write_packed_with_scale(tmp_path / "tiny", tmp_path, tiny)
    assert verify_target(good, require_folder_files=False)["ok"] is True
    f = fitq_read(good)
    try:
        w = f.weight(TNAME)
        assert torch.isfinite(w).all() and float(w.abs().max()) < 1e-35
    finally:
        f.close()
    assert np.isfinite(r2_read.FitqFile(str(good)).decode(TNAME)[2]).all()

    for label, bits in (("largest_subnormal", 0x007FFFFF), ("zero", 0x00000000), ("negative_zero", 0x80000000)):
        bad = _patch_first_scale(good, tmp_path / label, bits)
        with pytest.raises(VerifyError, match="zero or subnormal row scales"):
            verify_target(bad, require_folder_files=False)
        with pytest.raises(HxFormatError, match="finite, non-zero normal"):
            fitq_read(bad).close()
        with pytest.raises(r2_read.Refused, match="fp32 row scale"):
            r2_read.FitqFile(str(bad))
    # The same patch with the smallest normal value changes nothing a reader objects to.
    same = _patch_first_scale(good, tmp_path / "smallest_normal", 0x00800000)
    assert verify_target(same, require_folder_files=False)["ok"] is True


def test_gate_up_records_of_a_layer_are_all_fused_or_all_single(packages, tmp_path, monkeypatch):
    """One expert whose gate_up was cut in half (or doubled) is refused without knowing the family; verify, which
    reads the family's settings, also refuses a layer that is uniformly the wrong one of the two."""
    with pytest.raises(HxFormatError, match="has 128 rows for 128 neurons, other experts of the layer have 2 rows"):
        _write_two_layer_file(tmp_path / "refused", tmp_path, monkeypatch, unlisted_rows=256, last_rows=128)
    bad = _write_two_layer_file(tmp_path / "bad", tmp_path, monkeypatch, unlisted_rows=256, last_rows=128, check=False)
    text = "has 128 rows for 128 neurons, other experts of the layer have 2 rows per neuron"
    with pytest.raises(HxFormatError) as eh:
        fitq_read(bad).close()
    assert "layer 1 expert 1" in str(eh.value) and text in str(eh.value), str(eh.value)
    with pytest.raises(r2_read.Refused) as e2:
        r2_read.FitqFile(str(bad))
    assert "layer 1 expert 1" in str(e2.value) and text in str(e2.value), str(e2.value)

    # The family of the converted test model is gated: its fused records hold two halves.
    from fitq import verify as verify_mod

    for tag in ("stock", "ragged"):
        assert verify_mod._config_expert_width(packages[tag], halves=True) == 2
        man = _manifest(packages[tag])
        assert hdr_mod.check_ragged_experts(man["meta"], man["tensors"], "x", config_width=I, fused_halves=2) is not None
        with pytest.raises(HxFormatError, match="the model's experts need"):
            hdr_mod.check_ragged_experts(man["meta"], man["tensors"], "x", config_width=I, fused_halves=1)
