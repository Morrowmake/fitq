# SPDX-License-Identifier: Apache-2.0
"""Ragged routed experts as the converter writes them (``--clean-dead zero``), read back by the main reader,
``fitq verify`` and the independent ``reader2``. The readers' own tests (``test_ragged_reader.py``) use files put
together without the converter option; this file checks that what the option writes is such a file."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

import tests.test_multi_output_convert as moc
from fitq.convert import clean_dead as cd
from fitq.format.container import MANIFEST_NAME, HxFormatError, read as fitq_read
from fitq.format.hadamard import native_tp_compatibility
from fitq.format.reader import refuse_ragged_experts
from fitq.verify import verify_target

READER2_DIR = Path(__file__).resolve().parent.parent / "reader2"
if str(READER2_DIR) not in sys.path:
    sys.path.insert(0, str(READER2_DIR))
import fitq_read as r2_read  # noqa: E402

F = cd.FEATURE
I = 384   # three 128-neuron blocks per expert
D = 64
P = "model.layers.1.mlp.experts."
BLOCKS = [3, 2, 2, 1]


def _convert(root: Path, tag: str, dead: dict[int, int], extra: list[str]) -> Path:
    """Convert the tiny gated MoE model with ``dead[e]`` randomly chosen down columns of expert ``e`` set to zero."""
    model_dir = moc._make_tiny_moe_ling3(root / f"model_{tag}", balanced_router=True, moe_intermediate_size=I)
    f = model_dir / "model.safetensors"
    t = load_file(str(f))
    g = torch.Generator().manual_seed(5)
    for e, n in dead.items():
        t[f"{P}{e}.down_proj.weight"][:, torch.randperm(I, generator=g)[:n]] = 0.0
    save_file(t, str(f))
    calib_dir = moc._make_calib_dir(root / f"calib_{tag}", rows=8, seq_len=32)
    out = root / f"out_{tag}"
    argv = moc._base_driver_argv(model_dir, calib_dir, out, root / f"work_{tag}", extra=extra)
    moc._run_driver([x for x in argv if x != "--allow-split-groups"])
    return out


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """Three conversions of one tiny gated MoE model (layer 1: 4 routed experts of 3 blocks):
    ``ragged`` keeps 3 / 2 / 2 / 1 blocks, ``narrow`` keeps 2 blocks in every expert, ``stock`` is not cleaned."""
    import importlib.util
    import types

    root = tmp_path_factory.mktemp("ragged_converted")
    with pytest.MonkeyPatch.context() as mp:
        if importlib.util.find_spec("transformers") is None and "transformers" not in sys.modules:
            mp.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="0.0-stub"))
        orig = moc.PMCode._encode

        def _encode(self, X, keep=None, info=None, out_dec=None):
            if not X.is_cuda and not X.is_mps:
                return moc._cpu_fitq2_encode(self, X, keep=keep, info=info, out_dec=out_dec)
            return orig(self, X, keep, info, out_dec=out_dec)

        mp.setattr(moc.PMCode, "_encode", _encode)
        return {
            "ragged": _convert(root, "ragged", {1: 200, 2: 130, 3: I}, ["--clean-dead", "zero"]),
            "narrow": _convert(root, "narrow", {e: 130 for e in range(4)}, ["--clean-dead", "zero"]),
            "stock": _convert(root, "stock", {1: 200, 2: 130, 3: I}, []),
        }


def _meta(folder: Path) -> dict:
    return json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))["meta"]


def test_converted_ragged_file_reads_verifies_and_pads_to_full_width(packages):
    out = packages["ragged"]
    meta = _meta(out)
    assert meta["required_features"] == [F]
    assert meta[F] == {"align_blocks": 1, "block": 128, "layers": {"1": {"blocks": BLOCKS, "full_blocks": 3}}}
    assert verify_target(out)["ok"] is True
    f = fitq_read(out)
    try:
        assert f.required_features == [F]
        assert f.ragged_experts == meta[F]["layers"]
        assert f.ragged_experts["1"]["full_blocks"] * 128 == I and "0" not in f.ragged_experts
        ex = f.experts(1)
        assert tuple(ex["gate_up_proj"].shape) == (4, 2 * I, D) and tuple(ex["down_proj"].shape) == (4, D, I)
        for e, n in enumerate(BLOCKS):
            w = 128 * n
            gu, dn = f.weight(f"{P}{e}.gate_up"), f.weight(f"{P}{e}.down")
            assert tuple(gu.shape) == (2 * w, D) and tuple(dn.shape) == (D, w)
            want_gu, want_dn = cd.expand(gu, dn, I, gated=True)     # the converter's own padding
            assert torch.equal(ex["gate_up_proj"][e], want_gu) and torch.equal(ex["down_proj"][e], want_dn)
        with pytest.raises(HxFormatError, match="different widths"):
            refuse_ragged_experts(f, 1, "this test")
        refuse_ragged_experts(f, 0, "this test")
    finally:
        f.close()


def test_reader2_agrees_on_a_converted_ragged_file(packages):
    out = packages["ragged"]
    r2 = r2_read.FitqFile(str(out))
    assert r2.required_features == [F]
    assert r2.ragged_layers == {"1": {"blocks": BLOCKS, "full_blocks": 3}}
    assert r2.ragged_layers["1"]["full_blocks"] * 128 == I
    f = fitq_read(out)
    try:
        ex = f.experts(1)
        for e, n in enumerate(BLOCKS):
            w = 128 * n
            for proj in ("gate_up", "down"):
                a, b = f.weight(f"{P}{e}.{proj}").numpy(), r2.decode(f"{P}{e}.{proj}")[2]
                assert a.shape == b.shape
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-6)
            gu, dn = r2.expert(1, e)
            np.testing.assert_allclose(gu, ex["gate_up_proj"][e].numpy(), rtol=0, atol=1e-6)
            np.testing.assert_allclose(dn, ex["down_proj"][e].numpy(), rtol=0, atol=1e-6)
            assert not gu[w:I].any() and not gu[I + w :].any() and not dn[:, w:].any()
    finally:
        f.close()


def test_a_uniformly_narrowed_layer_is_listed_and_a_stock_file_carries_no_feature(packages):
    meta = _meta(packages["narrow"])
    assert meta[F]["layers"] == {"1": {"blocks": [2, 2, 2, 2], "full_blocks": 3}}
    assert verify_target(packages["narrow"])["ok"] is True
    f = fitq_read(packages["narrow"])
    try:
        assert tuple(f.experts(1)["down_proj"].shape) == (4, D, I)
    finally:
        f.close()
    stock = _meta(packages["stock"])
    assert "required_features" not in stock and F not in stock
    assert verify_target(packages["stock"])["ok"] is True
    assert r2_read.FitqFile(str(packages["stock"])).ragged_layers == {}


def test_verify_reports_the_tp_compatibility_of_the_uncleaned_file(packages, monkeypatch):
    """Ranks split a ragged expert in whole 128-blocks (``clean_dead.tp_split``), so ``fitq verify`` computes the
    TP degrees from the layer's full width: a cleaned file reports what the same model reports uncleaned."""
    import fitq.verify as fv

    seen = []

    def spy(col, *args, **kw):
        seen.append((sorted(col), sorted(kw["row_sharded"]), sorted(kw["fused_gate_up"])))
        return native_tp_compatibility(col, *args, **kw)

    monkeypatch.setattr(fv, "native_tp_compatibility", spy)
    ragged, stock = verify_target(packages["ragged"]), verify_target(packages["stock"])
    assert ragged["native_tp"] == stock["native_tp"] and not ragged["warnings"]
    assert seen[0] == seen[1]
    assert (256, 128) not in seen[0][0] and seen[0][0].count((I, 128)) == 4
    for n in (1, 2, 3):
        for tp in (1, 2, 3, 4, 8):
            for e in range(4):
                parts = cd.tp_split(n, e, tp)
                assert sum(c for _, c in parts) == n and all(c >= 0 for _, c in parts)
