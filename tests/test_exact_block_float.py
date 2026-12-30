# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Block-scaled FP8 / FP4 weights kept ``exact`` (FORMAT.md 1.3.1): shipped bytes and scale, in every reader."""
from __future__ import annotations

import copy
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from fitq.format import block_float
from fitq.format.container import ExactTensor, HxFormatError, Names, Writer, header10_text, read as fitq_read
from fitq.verify import VerifyError, verify_target
from tests.test_v2_spec_and_reader2 import _rewrite_v2_manifest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reader2"))
import fitq_read as r2  # noqa: E402

VECTOR = ROOT / "vectors_v2" / "block_float"
NAMES = Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
F_PROJ, F_SCALE = "model.layers.0.attention.f_proj.weight", "model.layers.0.attention.f_proj.weight_scale_inv"


def _bytes(n: int, seed: int, top: int = 256) -> np.ndarray:
    """n deterministic bytes, none of them an FP8 NaN or infinity."""
    v = np.array([(i * i * 31 + i * 17 + seed) % top for i in range(n)], dtype=np.uint8)
    return np.where((v & 0x7F) >= 0x7C, v & 0x83, v).astype(np.uint8)


# weight, role, record dtype, stored shape, format, block, scale name, scale dtype, scale shape
CASES = [
    (F_PROJ, "linear_gate", "F8_E4M3", [40, 72], "fp8", [16, 32], F_SCALE, "F32", [3, 3]),
    ("model.layers.0.a.weight", "attn", "F8_E4M3", [6, 8], "fp8", [1, 8], "model.layers.0.a.weight_scale", "BF16", [6]),
    ("model.layers.0.b.weight", "attn", "F8_E4M3", [6, 8], "fp8", [6, 8], "model.layers.0.b.weight_scale", "F16", []),
    ("mtp.0.attn.wq.weight", "mtp", "F8_E5M2", [48, 64], "fp8", [32, 32], "mtp.0.attn.wq.scale", "F8_E8M0", [2, 2]),
    ("mtp.0.ffn.w1.weight", "mtp", "I8", [16, 32], "fp4", [1, 32], "mtp.0.ffn.w1.scale", "F8_E8M0", [16, 2]),
    ("mtp.0.ffn.w2.weight", "mtp", "U8", [5, 24], "fp4", [2, 32], "mtp.0.ffn.w2.weight_scale", "U8", [3, 2]),
]


def _scale(dtype: str, shape: list[int], seed: int) -> torch.Tensor:
    n = math.prod(shape)
    if dtype in ("F8_E8M0", "U8"):
        return torch.tensor([118 + (i * 7 + seed) % 20 for i in range(n)], dtype=torch.uint8).reshape(shape)
    t = torch.tensor([(1 + (i * 37 + seed) % 101) / 128 for i in range(n)], dtype=torch.float32).reshape(shape)
    return {"F32": t, "F16": t.half(), "BF16": t.bfloat16()}[dtype]


def write_vector(out: Path) -> Path:
    w = Writer(out, out.parent / (out.name + ".spool"), names=NAMES)
    for i, (name, role, dtype, shape, fmt, block, s_name, s_dtype, s_shape) in enumerate(CASES):
        raw = torch.from_numpy(_bytes(math.prod(shape), i)).reshape(shape)
        w.add(ExactTensor(name, raw, role, dtype, {"format": fmt, "block": block, "scale": s_name}))
        w.add(ExactTensor(s_name, _scale(s_dtype, s_shape, i), role, s_dtype))
    w.add(ExactTensor("model.layers.0.norm.weight", torch.ones(8, dtype=torch.bfloat16), "norms"))
    w.close({"snapshot": "2.0", "names": NAMES.as_dict(), "partial": None, "a8_block_size": 128,
             "model": {"model_type": "fitq_synthetic_v2", "config_sha256": "a" * 64}})
    return out


def _value(dtype: str, byte: int) -> float:
    """One element from its bits, independent of every table."""
    s = -1.0 if byte & 0x80 else 1.0
    e, m, bias, q = ((byte >> 3) & 15, byte & 7, 7, 8) if dtype == "F8_E4M3" else ((byte >> 2) & 31, byte & 3, 15, 4)
    return s * (m / q * 2.0 ** (1 - bias) if e == 0 else (1 + m / q) * 2.0 ** (e - bias))


def test_vector_is_frozen_and_both_readers_agree_with_the_formula(tmp_path):
    made = write_vector(tmp_path / "block_float")
    files = sorted(p.name for p in VECTOR.iterdir())
    assert files == sorted(p.name for p in made.iterdir())
    assert all((VECTOR / f).read_bytes() == (made / f).read_bytes() for f in files)
    assert verify_target(VECTOR)["ok"]
    ref, compared = r2.FitqFile(str(VECTOR)), 0
    with fitq_read(VECTOR) as f:
        assert f.required_features == ["exact_block_float"]
        assert set(f.exact()) == {c[0] for c in CASES} | {"model.layers.0.norm.weight"}   # the scales are applied
        for i, (name, _, dtype, (n, stored), fmt, (br, bc), s_name, s_dtype, s_shape) in enumerate(CASES):
            raw = _bytes(n * stored, i).reshape(n, stored)
            scale = _scale(s_dtype, s_shape, i)
            scale = [2.0 ** (int(b) - 127) for b in scale.reshape(-1)] if scale.dtype == torch.uint8 else \
                scale.float().reshape(-1).tolist()
            k = stored * (2 if fmt == "fp4" else 1)
            want = np.empty((n, k), dtype=np.float32)
            for r in range(n):
                for c in range(k):
                    if fmt == "fp4":
                        b = int(raw[r, c // 2]) >> (4 * (c % 2)) & 15   # the low nibble is the left column
                        v = (0, .5, 1, 1.5, 2, 3, 4, 6)[b & 7] * (-1.0 if b & 8 else 1.0)
                    else:
                        v = _value(dtype, int(raw[r, c]))
                    want[r, c] = np.float32(v) * np.float32(scale[(r // br) * -(-k // bc) + c // bc])
            got = f.weight(name)
            assert got.dtype == torch.float32 and np.array_equal(got.numpy().view("<u4"), want.view("<u4")), name
            assert np.array_equal(ref.decode(name)[2].view("<u4"), want.view("<u4")), name
            compared += want.size
    assert compared == sum(math.prod(c[3]) * (2 if c[4] == "fp4" else 1) for c in CASES)


def _set(name, *path):
    *path, value = path

    def edit(h):
        d = h["tensors"][name]
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = value
    return edit


FAULTS = {
    "no feature": lambda h: h["meta"].pop("required_features"),
    "feature without a record": lambda h: [e.pop("block_float", None) for e in h["tensors"].values()],
    "unknown key": _set(F_PROJ, "block_float", "bias", 0),
    "missing key": lambda h: h["tensors"][F_PROJ]["block_float"].pop("block"),
    "unknown format": _set(F_PROJ, "block_float", "format", "fp6"),
    "format of another dtype": _set(F_PROJ, "block_float", "format", "fp4"),
    "block of zero": _set(F_PROJ, "block_float", "block", [0, 32]),
    "block of one number": _set(F_PROJ, "block_float", "block", [16]),
    "block that needs more scales": _set(F_PROJ, "block_float", "block", [8, 32]),
    "fp4 block in stored columns": _set("mtp.0.ffn.w1.weight", "block_float", "block", [1, 16]),
    "scale missing": _set(F_PROJ, "block_float", "scale", "nowhere"),
    "scale is a weight": _set(F_PROJ, "block_float", "scale", "mtp.0.attn.wq.weight"),
    "scale used twice": lambda h: h["tensors"]["model.layers.0.a.weight"]["block_float"].update(
        scale="model.layers.0.b.weight_scale", block=[6, 8]),
    "scale of another role": _set(F_SCALE, "role", "attn"),
    "not an object": _set(F_PROJ, "block_float", F_SCALE),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_planted_manifest_fault_is_refused_by_every_reader(tmp_path, fault):
    bad = _rewrite_v2_manifest(VECTOR, tmp_path / "bad", FAULTS[fault])
    with pytest.raises(HxFormatError):
        fitq_read(bad)
    with pytest.raises(VerifyError):
        verify_target(bad)
    with pytest.raises(r2.Refused):
        r2.FitqFile(str(bad))


@pytest.mark.parametrize("name,value", [(F_PROJ, b"\x7f"), ("mtp.0.attn.wq.weight", b"\x7c"), ("mtp.0.ffn.w1.scale", b"\xff"),
                                        (F_SCALE, struct.pack("<f", math.inf)), (F_SCALE, struct.pack("<f", 3e38))])
def test_planted_non_finite_value_is_refused(tmp_path, name, value):
    """Also a finite element and a finite scale whose product is not (the last case)."""
    out = tmp_path / "bad"
    w = Writer(out, tmp_path / "spool", names=NAMES)
    with fitq_read(VECTOR) as f:
        meta = {k: v for k, v in f.header["meta"].items() if k in ("snapshot", "names", "partial", "a8_block_size", "model")}
        for n, e in f.tensors.items():
            raw = f._raw(n, "data")
            if n == name:
                raw[:len(value)] = np.frombuffer(value, np.uint8)
            if n == F_PROJ and name == F_SCALE:
                raw[0] = 0x41   # 2.25
            t = torch.from_numpy(raw.copy()).view(
                {4: torch.float32, 2: torch.bfloat16, 1: torch.uint8}[raw.size // max(1, math.prod(e["shape"]))])
            w.add(ExactTensor(n, t.reshape(e["shape"]), e["role"], e["dtype"], e.get("block_float")))
    w.close(meta)
    with pytest.raises(VerifyError, match="finite"):
        verify_target(out)
    with pytest.raises(r2.Refused, match="finite"):
        r2.FitqFile(str(out))
    with fitq_read(out) as f, pytest.raises(HxFormatError, match="finite"):
        f.exact()


def test_a_manifest_without_the_key_is_unchanged():
    single = ROOT / "vectors_v2" / "single"
    with fitq_read(single) as f:
        meta = {k: v for k, v in f.header["meta"].items() if k not in ("signature", "weights_sha256")}
        assert block_float.with_feature(meta, f.tensors) is meta
        assert header10_text(copy.deepcopy(meta), f.tensors, version=2) == (single / "fitq_manifest.json").read_bytes()


# ------------------------------------------------------------------------------------------------------------ sources
def _retag(path: Path, dtypes: dict[str, str]) -> None:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    h = json.loads(raw[8:8 + n])
    for k, d in dtypes.items():
        h[k]["dtype"] = d
    b = json.dumps(h).encode()
    path.write_bytes(struct.pack("<Q", len(b)) + b + raw[8 + n:])


def _source(tmp_path, w_dtype, w_shape, s_name, s_dtype, s_shape, block=None, name="x.weight", fill=None, tp_size=None):
    from fitq.convert.ckpt import Checkpoint

    d = tmp_path / "src"
    d.mkdir()
    w = torch.from_numpy(_bytes(math.prod(w_shape), 5)).reshape(w_shape)
    s = _scale(s_dtype, s_shape, 3)
    if fill is not None:
        s.reshape(-1)[0] = fill
    save_file({name: w, s_name: s}, str(d / "model.safetensors"))
    _retag(d / "model.safetensors", {name: w_dtype, s_name: s_dtype})
    if tp_size:
        (d / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"tp_size": tp_size}, "weight_map": {k: "model.safetensors" for k in (name, s_name)}}))
    cfg = {"model_type": "x"} | ({"quantization_config": {"quant_method": "fp8", "weight_block_size": block}} if block else {})
    (d / "config.json").write_text(json.dumps(cfg))
    return Checkpoint(d), w, s


@pytest.mark.parametrize("args,want", [
    (("F8_E4M3", [48, 64], "x.weight_scale_inv", "F32", [2, 2], [32, 32]), ("fp8", [32, 32])),
    (("F8_E4M3", [48, 64], "x.weight_scale", "BF16", [48, 1]), ("fp8", [1, 64])),
    (("F8_E4M3", [48, 64], "x.weight_scale", "F16", [48]), ("fp8", [1, 64])),
    (("F8_E4M3", [48, 64], "x.weight_scale", "F32", [1]), ("fp8", [48, 64])),
    (("F8_E4M3", [48, 64], "x.scale", "F8_E8M0", [3, 2]), ("fp8", [16, 32])),
    (("F8_E5M2", [48, 64], "x.weight_scale", "U8", [48, 2]), ("fp8", [1, 32])),
    (("I8", [48, 32], "x.scale", "F8_E8M0", [48, 2]), ("fp4", [1, 32])),
    (("U8", [48, 32], "x.weight_scale", "U8", [48, 2]), ("fp4", [1, 32])),
    (("F8_E4M3", [2, 48, 64], "x.weight_scale", "F32", [2]), None),          # a stack of matrices: as before
])
def test_every_source_layout_keeps_its_bytes_and_values(tmp_path, args, want):
    from fitq.convert.assembly import _block_float_streams
    from fitq.format.writer import DirectWriter

    ck, w, s = _source(tmp_path, *args)
    d = block_float.describe(ck.blockfp("x.weight"))
    assert (d and (d["format"], d["block"])) == want
    recs = _block_float_streams(ck, "x.weight", "attn")
    if want is None:
        assert recs == []
        return
    for how, records in (("stream", recs), ("tensor", block_float.records(ck.blockfp("x.weight"), "attn", d, stream=False))):
        out = DirectWriter(tmp_path / how, NAMES)
        for r in records:
            out.plan(r)
        out.begin({"snapshot": "2.0", "names": NAMES.as_dict(), "partial": None})
        for r in records:
            out.put(r)
        out.finish()
        with fitq_read(tmp_path / how) as f:
            assert torch.equal(f.weight("x.weight"), ck.get("x.weight"))
            stored = {n: f._raw(n, "data").tobytes() for n in f.tensors}
        assert stored == {"x.weight": w.numpy().tobytes(), args[2]: s.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()}
        r2.FitqFile(str(tmp_path / how))


def test_scale_blocks_that_start_again_in_the_matrix(tmp_path):
    """Four tensor-parallel parts of 24 rows with blocks of 16: the scale goes to blocks of 8 rows, values unchanged."""
    from fitq.convert.assembly import _block_float_streams

    name = "x.qkv_proj.weight"
    ck, w, s = _source(tmp_path, "F8_E4M3", [96, 32], name + "_scale_inv", "F32", [8, 2], [16, 16], name=name, tp_size=4)
    assert ck.blockfp(name).scale_rows
    recs = _block_float_streams(ck, name, "mtp")
    out = Writer(tmp_path / "out", tmp_path / "spool", names=NAMES)
    for r in block_float.records(ck.blockfp(name), "mtp", recs[0].block_float, stream=False):
        out.add(r)
    out.close({"snapshot": "2.0", "names": NAMES.as_dict(), "partial": None})
    with fitq_read(tmp_path / "out") as f:
        assert f.tensors[name]["block_float"]["block"] == [8, 16] and f.tensors[name + "_scale_inv"]["shape"] == [12, 2]
        assert f._raw(name, "data").tobytes() == w.numpy().tobytes()
        assert torch.equal(f.weight(name), ck.get(name))


def test_a_source_that_is_not_finite_is_not_kept_as_shipped(tmp_path):
    ck, *_ = _source(tmp_path, "F8_E4M3", [48, 64], "x.weight_scale", "F32", [48], fill=math.inf)
    assert block_float.describe(ck.blockfp("x.weight")) and block_float.shipped(ck.blockfp("x.weight")) is None


# --------------------------------------------------------------------------------------------------------- conversion
def _v41_with_drafter(base: Path) -> Path:
    """The synthetic DeepSeek-V4.1 with an MTP block stored like the official one: FP4 in I8, FP8, F8_E8M0 scales."""
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir, _pack_fp8_e8m0_2d, _pack_mxfp4_i8

    d = _make_synthetic_dsv41_dir(base / "model")
    g = torch.Generator().manual_seed(3)
    t = {"mtp.0.attn_norm.weight": torch.ones(64, dtype=torch.bfloat16)}
    for e in range(4):
        for w in ("w1", "w2", "w3"):
            k = f"mtp.0.ffn.experts.{e}.{w}"
            t[k + ".weight"], t[k + ".scale"] = _pack_mxfp4_i8(torch.randn(64, 64, generator=g) * 0.05)
    t["mtp.0.attn.wq_a.weight"], t["mtp.0.attn.wq_a.scale"] = _pack_fp8_e8m0_2d(torch.randn(32, 64, generator=g) * 0.05)
    save_file(t, str(d / "drafter.safetensors"))
    _retag(d / "drafter.safetensors", {k: "F8_E8M0" for k in t if k.endswith(".scale")})
    raw = (d / "model.safetensors").read_bytes()
    main = [k for k in json.loads(raw[8:8 + struct.unpack("<Q", raw[:8])[0]]) if k != "__metadata__"]
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "model.safetensors" for k in main} | {k: "drafter.safetensors" for k in t}}))
    return d


def test_exact_drafter_and_table_are_converted_as_shipped_also_after_a_crash(tmp_path, monkeypatch):
    from fitq.budget.inspect_model import inspect_model
    from fitq.convert.ckpt import Checkpoint
    from fitq.convert.enc.pmvit import PMCode
    from fitq.convert.families import load_arch
    from fitq.eval_weights import _apply_hx_layer
    from fitq.format.writer import DirectWriter
    from tests import test_multi_output_convert as M
    from tests.test_all_adapters_fitq2 import _make_calib_dir

    monkeypatch.setattr(PMCode, "_encode", lambda self, X, keep=None, info=None, out_dec=None: M._cpu_fitq2_encode(
        self, X, keep=keep, info=info, out_dec=out_dec))
    model, calib = _v41_with_drafter(tmp_path), _make_calib_dir(tmp_path / "calib")
    argv = [x for x in M._base_driver_argv(model, calib, tmp_path / "out", tmp_path / "work", extra=[
        "--mtp", "exact", "--table", "exact", "--vision", "exact", "--role-code", "attn=exact"]) if x != "--allow-split-groups"]
    finish = DirectWriter.finish

    def crash(self):
        raise RuntimeError("planted crash before the manifest")
    monkeypatch.setattr(DirectWriter, "finish", crash)
    with pytest.raises(RuntimeError, match="planted crash"):
        M._run_driver(argv)
    monkeypatch.setattr(DirectWriter, "finish", finish)
    M._run_driver(argv)

    assert verify_target(tmp_path / "out")["ok"]
    ref = r2.FitqFile(str(tmp_path / "out"))
    ck, kept, in_layers, size = Checkpoint(model), 0, 0, {"mtp": 0, "table": 0}
    with fitq_read(tmp_path / "out") as f:
        for n, e in f.tensors.items():
            if e["role"] in size and e["kind"] == "exact":
                size[e["role"]] += len(f._raw(n, "data"))
            if e["kind"] != "exact" or ck.blockfp(n) is None:
                continue
            assert "block_float" in e, n
            src = ck.blockfp(n)
            for r in (n, e["block_float"]["scale"]):
                h = src.raw[r]
                with open(h["file"], "rb") as fh:
                    fh.seek(h["base"] + h["data_offsets"][0])
                    assert fh.read(h["data_offsets"][1] - h["data_offsets"][0]) == f._raw(r, "data").tobytes(), r
            values = ck.get(n)
            assert torch.equal(f.weight(n), values) and np.array_equal(ref.decode(n)[2], values.numpy()), n
            if e["role"] == "table":
                rows = [e["shape"][0] - 1, 0, 3]
                assert torch.equal(f.table_rows(n, rows), values[rows])
            kept += 1
        arch = load_arch(model, device="cpu", dtype=torch.float32)   # what fitq eval runs: scaled values in the layer
        for i in range(4):
            layer = arch.build_layer(i)
            for p in layer.parameters():
                p.data.zero_()
            _apply_hx_layer(arch, layer, i, f, f.linear_names(), activation="a16")
            for n, p in layer.named_parameters():
                src = f"{arch.layer_prefix(i)}{n}"
                if "block_float" in f.tensors.get(src, ()) and f.tensors[src]["role"] == "attn":
                    assert torch.equal(p.data, ck.get(src).to(p.dtype)), src
                    in_layers += 1
    assert in_layers == sum(e["role"] == "attn" and "block_float" in e for e in f.tensors.values()) > 4
    assert kept == 14 + in_layers   # 12 expert matrices and one attention matrix of the drafter, one table
    info = inspect_model(model)
    assert size == {"mtp": info["mtp_bytes_by_mode"]["exact"], "table": info["table_bytes_by_mode"]["exact"]}


def test_recipe_says_exact_for_a_drafter_without_a_drafting_pass(tmp_path, monkeypatch):
    from fitq.convert import cli_args, settings
    from fitq.convert.enc.pmvit import PMCode
    from tests import test_multi_output_convert as M
    from tests.test_all_adapters_fitq2 import _make_calib_dir
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    monkeypatch.setattr(PMCode, "_encode", lambda self, X, keep=None, info=None, out_dec=None: M._cpu_fitq2_encode(
        self, X, keep=keep, info=info, out_dec=out_dec))
    with_drafter, without = _v41_with_drafter(tmp_path), _make_synthetic_dsv41_dir(tmp_path / "plain")
    calib, meta = _make_calib_dir(tmp_path / "calib"), {}
    runs = {"default": (with_drafter, []), "exact": (with_drafter, ["--mtp", "exact"]), "none": (without, [])}
    for name, (model, opts) in runs.items():
        argv = M._base_driver_argv(model, calib, tmp_path / name, tmp_path / f"work-{name}",
                                   extra=["--vision", "exact", *opts])
        M._run_driver([x for x in argv if x != "--allow-split-groups"])
        meta[name] = json.loads((tmp_path / name / "fitq_manifest.json").read_text())["meta"]
    assert meta["default"]["recipe"]["mtp"] == "exact" and meta["default"]["signature_inputs"]["mtp_code"] is None
    assert meta["default"]["signature"] == meta["exact"]["signature"]   # one result, one record
    assert meta["none"]["recipe"]["mtp"] == cli_args.DEFAULTS["mtp"] and "mtp" not in meta["none"]["recipe"]["deviations"]

    a = SimpleNamespace(model=str(with_drafter), mtp=cli_args.DEFAULTS["mtp"], mtp_code=None, mtp_experts=None)
    calibrated = settings.load(settings.DIR / "qwen3_5_moe.json")
    assert calibrated.drafting is not None
    cli_args.resolve_mtp(a, calibrated, [])
    assert a.mtp == cli_args.DEFAULTS["mtp"]   # calibrated drafters keep their code


def test_drafter_expert_code_leaves_no_inflated_exact_tensor(tmp_path, monkeypatch):
    """A code for the drafter's experts next to a drafter matrix that the reconstruction guard keeps exact, and the whole
    drafter exact: what stays exact is stored as shipped, and an encoded expert leaves no scale behind."""
    from safetensors.torch import load_file

    from fitq.convert import driver
    from fitq.convert.ckpt import Checkpoint
    from fitq.convert.enc.pmvit import PMCode
    from tests import test_multi_output_convert as M
    from tests.test_drafter_experts import _make_calib_dir
    from tests.test_nemochonk_family import _checkpoint, _params

    monkeypatch.setattr(PMCode, "_encode", lambda self, X, keep=None, info=None, out_dec=None: M._cpu_fitq2_encode(
        self, X, keep=keep, info=info, out_dec=out_dec))
    model = tmp_path / "model"
    _checkpoint(model, _params())
    (model / "tokenizer.json").write_text("{}")
    file = next(model.glob("*.safetensors"))
    t, joint = load_file(str(file)), "mtp_linear.weight"
    n, k = t[joint].shape
    t[joint] = (0.85 * torch.eye(n, k) * 128).to(torch.float8_e4m3fn)   # near identity: no code can hold it
    t[joint + "_scale_inv"] = torch.full(((n + 127) // 128, (k + 127) // 128), 1 / 128)
    save_file({name: v.contiguous() for name, v in t.items()}, str(file))
    index = next(iter(model.glob("*.index.json")), None)
    if index is not None:
        doc = json.loads(index.read_text())
        doc["weight_map"][joint + "_scale_inv"] = file.name
        index.write_text(json.dumps(doc))
    calib = _make_calib_dir(tmp_path / "calib", rows=2, seq_len=16, vocab=128)
    experts = {name for name in t if name.startswith("mtp_layers.0.experts.") and name.endswith(".weight")}
    assert experts
    for name, opts, want in (("mixed", ["--mtp", "fq6", "--mtp-experts", "fq3"], {joint}),
                             ("exact", ["--mtp", "exact"], experts | {joint})):
        out = tmp_path / name
        driver.main(["--model", str(model), "--text", str(calib), "--bits", "4", "--code", "fq4", "--effort", "1x",
                     "--rounding", "onesided", "--coverage", "none", "--head", "int8row", "--vision", "omit",
                     "--calib-bs", "2", "--write-procs", "1", "--threads", "2", "--device", "cpu", *opts,
                     "--out", str(out), "--work", str(tmp_path / f"work-{name}")])
        with fitq_read(out) as f, Checkpoint(model) as ck:
            kept = {x for x, e in f.tensors.items() if "block_float" in e}
            assert kept == want
            scales = {f.tensors[x]["block_float"]["scale"] for x in kept}
            assert {x for x, e in f.tensors.items() if x.endswith(("_scale", "_scale_inv"))} == scales
            for x in kept:
                assert f._raw(x, "data").tobytes() == t[x].contiguous().view(torch.uint8).numpy().tobytes()
                assert torch.equal(f.weight(x), ck.get(x))
            codes = {e["code"] for x, e in f.tensors.items() if ".experts." in x and x.startswith("mtp")
                     and e["kind"] == "packed"}
            assert codes == ({"fq3"} if name == "mixed" else set())
        assert verify_target(out)["ok"]


def test_standalone_drafter_keeps_shipped_bytes(tmp_path):
    from fitq.convert import drafter

    model = _v41_with_drafter(tmp_path)
    target = tmp_path / "target"
    w = Writer(target, tmp_path / "spool", names=NAMES)
    w.add(ExactTensor("model.layers.0.norm.weight", torch.ones(8), "norms"))
    w.close({"snapshot": "2.0", "names": NAMES.as_dict(), "partial": None,
             "model": {"model_type": "deepseek_v41", "config_sha256": "b" * 64}})
    drafter.convert(model, target, tmp_path / "drafter", linear="exact", prefix="mtp.")
    with fitq_read(tmp_path / "drafter") as f:
        assert {e["dtype"] for n, e in f.tensors.items() if n.endswith(".weight") and e["shape"][-1] < 64} <= {"I8", "F8_E4M3"}
        assert sum("block_float" in e for e in f.tensors.values()) == 13


# ------------------------------------------------------------------------------------- the drafter's record, plan sizes
@pytest.mark.parametrize("role", ["mtp", "mtp_experts", "mtp_fc"])
def test_every_drafter_role_without_a_drafting_pass_is_recorded_exact_or_refused(tmp_path, role):
    from fitq.convert import cli_args, settings
    from tests.test_drafter_option import _model

    model, profile = _model(tmp_path)
    doc = json.loads(profile.read_text())
    doc["roles"][0]["role"] = role
    profile.write_text(json.dumps(doc))
    st = settings.for_model(model, str(profile))

    def resolved(*argv, **opts):
        a = SimpleNamespace(**{"model": str(model), "mtp": cli_args.DEFAULTS["mtp"], "mtp_code": None, "mtp_experts": None, **opts})
        cli_args.resolve_mtp(a, st, list(argv))
        return a.mtp

    assert resolved() == resolved("--mtp", "keep", mtp="keep") == "exact"
    assert [resolved("--mtp", v, mtp=v) for v in ("exact", "asshipped", "omit")] == ["exact", "asshipped", "omit"]
    for argv, opts, named in ((["--mtp", "fq6"], {"mtp": "fq6"}, "--drafter fq6"),
                              (["--mtp-code", "fq5"], {"mtp_code": "fq5"}, "--mtp-code fq5"),
                              (["--mtp-experts", "fq3"], {"mtp_experts": "fq3"}, "--mtp-experts fq3")):
        with pytest.raises(SystemExit, match=f"{named}: .*no drafting pass"):
            resolved(*argv, **opts)


@pytest.mark.parametrize("weight,scale,stored,growth", [
    (("F8_E4M3", [64, 96]), ("weight_scale_inv", "F32", [2, 3]), 64 * 96 + 24, 0),
    (("F8_E4M3", [64, 96]), ("weight_scale", "BF16", [64, 1]), 64 * 96 + 128, 0),
    (("F8_E4M3", [64, 96]), ("weight_scale", "F16", []), 64 * 96 + 2, 0),       # one scale for the tensor, no dimension
    (("F8_E5M2", [64, 96]), ("scale", "F8_E8M0", [2, 3]), 64 * 96 + 6, 0),
    (("I8", [64, 48]), ("scale", "F8_E8M0", [64, 3]), 64 * 48 + 192, 0),
    (("F8_E4M3", [2, 64, 96]), ("weight_scale", "F32", [2]), 2 * 2 * 64 * 96, 2 * 64 * 96 - 8),   # a stack: BF16
    (("U8", [64, 48]), ("weight_scale", "F8_E4M3", [64, 6]), 2 * 64 * 96, 2 * 64 * 96 - 64 * 48 - 384),   # NVFP4: BF16
])
def test_plan_prices_exact_weights_as_they_are_written(weight, scale, stored, growth):
    from fitq.budget.inspect_model import _exact_growth_bytes, exact_stored_bytes

    name, suffix = "x.weight", scale[0]
    headers = {name: dict(zip(("dtype", "shape"), weight)), "x." + suffix: dict(zip(("dtype", "shape"), scale[1:]))}
    assert exact_stored_bytes(name, headers) == stored
    assert _exact_growth_bytes(name, headers) == growth


@pytest.mark.parametrize("mode,procs,cache_ram", [("int8", "1", None), ("fq4", "1", "0"), ("int8row", "1", None), ("int8", "2", None)])
def test_exact_vision_weights_are_converted_as_shipped(tmp_path, monkeypatch, mode, procs, cache_ram):
    """Vision weights that --vision can't encode (sides not multiples of 16) keep their bytes, also from the cache on disk."""
    from safetensors.torch import load_file

    from fitq.budget.inspect_model import inspect_model
    from fitq.convert.ckpt import Checkpoint
    from fitq.convert.enc.pmvit import PMCode
    from tests import test_multi_output_convert as M
    from tests.test_all_adapters_fitq2 import _make_calib_dir
    from tests.test_deepseek_v41_family import _pack_mxfp4_i8
    from tests.test_drafter_option import _driver_argv, _model

    monkeypatch.setattr(PMCode, "_encode", lambda self, X, keep=None, info=None, out_dec=None: M._cpu_fitq2_encode(
        self, X, keep=keep, info=info, out_dec=out_dec))
    if cache_ram is not None:
        monkeypatch.setenv("FITQ_VISION_CACHE_MAX_RAM_BYTES", cache_ram)
    model, profile = _model(tmp_path, drafter=False)
    doc = json.loads(profile.read_text())
    doc["roles"].insert(0, {"role": "vision", "match": r"^model\.visual\.", "kind": "exact"})
    profile.write_text(json.dumps(doc))
    t, g = load_file(str(model / "model.safetensors")), torch.Generator().manual_seed(5)
    t["model.visual.fp8.weight"] = (torch.randn(40, 72, generator=g) * 20).to(torch.float8_e4m3fn)
    t["model.visual.fp8.weight_scale"] = torch.full((40, 1), 1 / 128, dtype=torch.bfloat16)
    t["model.visual.fp4.weight"], t["model.visual.fp4.scale"] = _pack_mxfp4_i8(torch.randn(24, 32, generator=g) * 0.05)
    t["model.visual.even.weight"], t["model.visual.even.scale"] = _pack_mxfp4_i8(torch.randn(32, 64, generator=g) * 0.05)
    save_file({k: v.contiguous() for k, v in t.items()}, str(model / "model.safetensors"))
    out = tmp_path / "out"
    M._run_driver(_driver_argv(model, _make_calib_dir(tmp_path / "calib"), out, profile, "--vision", mode, "--write-procs", procs))

    unaligned = {"model.visual.fp8.weight": "model.visual.fp8.weight_scale", "model.visual.fp4.weight": "model.visual.fp4.scale"}
    if mode == "int8row":   # it takes every row length
        unaligned = {}
    with fitq_read(out) as f, Checkpoint(model) as ck:
        vision = {n: e for n, e in f.tensors.items() if e["role"] == "vision" and e["kind"] != "signs"}
        assert {n: e["block_float"]["scale"] for n, e in vision.items() if "block_float" in e} == unaligned
        assert set(vision) == {"model.visual.fp8.weight", "model.visual.fp4.weight", "model.visual.even.weight", *unaligned.values()}
        assert vision["model.visual.even.weight"]["kind"] == {"int8": "plain8", "fq4": "packed", "int8row": "int8row"}[mode]
        for w, s in unaligned.items():
            for r in (w, s):
                assert f._raw(r, "data").tobytes() == t[r].contiguous().reshape(-1).view(torch.uint8).numpy().tobytes(), r
            assert torch.equal(f.weight(w), ck.get(w).float())
        size = sum(sum(f._part_loc(n, p)[1] for p in e["parts"]) for n, e in vision.items())
    assert size == inspect_model(model, str(profile))["vision_bytes_by_mode"][mode]
    assert verify_target(out)["ok"]
    r2.FitqFile(str(out))


# --------------------------------------------------------------------------------------------------------- evaluation
def _table(tmp_path, fmt, rows=10, k=64) -> tuple[Path, str]:
    """A folder with one block-scaled table [rows, k] in layer 0, and the table's name."""
    name, scale = "model.layers.0.engram.embed.weight", "model.layers.0.engram.embed.scale"
    raw = torch.from_numpy(_bytes(rows * (k // 2 if fmt == "fp4" else k), 7)).reshape(rows, -1)
    w = Writer(tmp_path / "out", tmp_path / "spool", names=NAMES)
    w.add(ExactTensor(name, raw, "table", "U8" if fmt == "fp4" else "F8_E4M3", {"format": fmt, "block": [1, 32], "scale": scale}))
    w.add(ExactTensor(scale, _scale("F8_E8M0", [rows, 2], 1), "table", "F8_E8M0"))
    w.close({"snapshot": "2.0", "names": NAMES.as_dict(), "partial": None})
    return tmp_path / "out", name


@pytest.mark.parametrize("fmt", ["fp4", "fp8"])
def test_eval_does_not_take_a_table_scale_for_a_table(tmp_path, fmt):
    from fitq.eval_weights import _apply_hx_layer, _layer_quant_table_names

    out, name = _table(tmp_path, fmt)
    arch = SimpleNamespace(layer_prefix=lambda i: f"model.layers.{i}.")
    with fitq_read(out) as f:
        skipped: list[str] = []
        _apply_hx_layer(arch, torch.nn.Module(), 0, f, {}, skipped_tables=skipped)
        assert skipped == [name] == _layer_quant_table_names(arch, f, 0)


@pytest.mark.parametrize("fmt", ["fp4", "fp8"])
def test_row_cache_of_a_block_scaled_table_uses_its_logical_width(tmp_path, fmt):
    from fitq.eval_weights import HxTableRowCache

    out, name = _table(tmp_path, fmt)
    with fitq_read(out) as f:
        want = f.weight(name)
        rows, k = want.shape
        cache = HxTableRowCache(f, dtype=torch.float32, decode_chunk_rows=2, max_bytes=6 * k * 4)
        for ids in ([1, 3], [7, 1, 9, 0, 3, 3], [2, 4, 5, 6, 8, 1]):   # chunks, then hits and misses together
            assert torch.equal(cache.fetch(name, np.array(ids)), want[ids])
        assert cache.cache_hits and cache.cache_misses and cache.peak_bytes <= 6 * k * 4
        cache.clear()
        assert cache.preload(name, np.arange(rows)) == 6            # as many decoded rows as fit
        assert tuple(cache.fetch(name, np.array([], dtype=np.int64)).shape) == tuple(f.table_rows(name, []).shape) == (0, k)


# ------------------------------------------------------------------------------------------------- readers and verify
def test_a_scale_that_was_read_can_be_written_again(tmp_path, monkeypatch):
    from fitq.format import header

    names = [c[6] for c in CASES if c[7] == "F8_E8M0"]
    w = Writer(tmp_path / "out", tmp_path / "spool", names=NAMES)
    with fitq_read(VECTOR) as f:
        for n in names:
            rec = ExactTensor(n, f.exact_tensor(n), "mtp")
            native = rec.tensor.dtype is not torch.uint8     # torch < 2.7 has no dtype for it
            assert header.record_fields(rec)[1]["dtype"] == ("F8_E8M0" if native else "U8")
            w.add(rec)
        w.close({"snapshot": "2.0", "names": NAMES.as_dict(), "partial": None})
        with fitq_read(tmp_path / "out") as g:
            assert names and all(g._raw(n, "data").tobytes() == f._raw(n, "data").tobytes() for n in names)

    monkeypatch.delattr(torch, "float8_e8m0fnu", raising=False)
    monkeypatch.setattr(header, "_DTYPES_CACHE", None)
    monkeypatch.setattr(header, "_DTYPE_NAMES_CACHE", None)
    assert header._dtypes()["F8_E8M0"] is torch.uint8 and header._dtype_names()[torch.uint8] == "U8"


def _open_both(path, not_needed: set):
    """(names skipped by fitq's reader, by reader2) when ``not_needed`` may be skipped."""
    with fitq_read(path, need=lambda n, e: n not in not_needed) as f:
        got = set(f.skipped)
        assert not got & set(f.exact())
    return got, set(r2.FitqFile(str(path), need=lambda n, e: n not in not_needed).skipped)


def test_a_needed_weight_with_a_skipped_scale_is_refused_on_open(tmp_path):
    bad = _rewrite_v2_manifest(VECTOR, tmp_path / "bad", _set(F_SCALE, "bias", 0))   # a key of a later format
    with pytest.raises(HxFormatError, match="scale .*unknown to this reader"):
        fitq_read(bad, need=lambda n, e: n != F_SCALE)
    with pytest.raises(r2.Refused, match="unknown to this reader"):
        r2.FitqFile(str(bad), need=lambda n, e: n != F_SCALE)


def test_a_weight_that_is_not_needed_may_have_an_unknown_form(tmp_path):
    def later(name):
        def edit(h):
            h["tensors"][name]["bias"] = 0
            h["tensors"][name]["block_float"] = "a later form"
        return edit

    one = _rewrite_v2_manifest(VECTOR, tmp_path / "one", later(F_PROJ))
    assert _open_both(one, {F_PROJ}) == ({F_PROJ}, {F_PROJ})
    weights = {c[0] for c in CASES}
    every = _rewrite_v2_manifest(VECTOR, tmp_path / "all", lambda h: [later(n)(h) for n in weights])
    assert _open_both(every, weights) == (weights, weights)     # the feature is still right: such records exist
    for path in (one, every):
        with pytest.raises(HxFormatError):
            fitq_read(path)
        with pytest.raises(r2.Refused):
            r2.FitqFile(str(path))


def test_verify_reports_a_scale_with_a_wrong_byte_count(tmp_path):
    """A shard header that gives the last byte of a scale to the next tensor: errors in the report, no crash."""
    for i, (name, following) in enumerate(((F_SCALE, "model.layers.0.b.weight"), ("model.layers.0.a.weight_scale", F_SCALE),
                                           ("model.layers.0.b.weight_scale", "model.layers.0.norm.weight"))):
        out = tmp_path / str(i)
        out.mkdir()
        for p in VECTOR.iterdir():
            (out / p.name).write_bytes(p.read_bytes())
        shard = out / "model.safetensors"
        raw = shard.read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        h = json.loads(raw[8:8 + n])
        cut = h[name]["data_offsets"][1] - 1
        assert h[following]["data_offsets"][0] == cut + 1
        for k, (a, b) in ((name, (h[name]["data_offsets"][0], cut)), (following, (cut, h[following]["data_offsets"][1]))):
            h[k] = {"data_offsets": [a, b], "dtype": "U8", "shape": [b - a]}
        text = json.dumps(h, sort_keys=True, separators=(",", ":")).encode()
        assert len(text) <= n
        shard.write_bytes(raw[:8] + text.ljust(n) + raw[8 + n:])
        with pytest.raises(VerifyError, match=f"tensor '{name}': block-scaled data"):
            verify_target(out)


# ------------------------------------------------------------------------------------------------------------ details
def test_required_features_null_is_replaced():
    entries = {"w": {"kind": "exact", "block_float": {}}}
    assert block_float.with_feature({"required_features": None}, entries) == {"required_features": ["exact_block_float"]}


def test_model_card_counts_logical_weights_without_their_scales():
    from fitq.convert.model_card import summarize_manifest_for_model_card

    got = summarize_manifest_for_model_card(VECTOR)
    assert got["gpu_weight_params"] == 8 + sum(math.prod(c[3]) * (2 if c[4] == "fp4" else 1) for c in CASES)


def test_standalone_drafter_does_not_decode_what_it_keeps_as_shipped(tmp_path, monkeypatch):
    from fitq.convert import drafter
    from fitq.convert.ckpt import Checkpoint

    model, target = _v41_with_drafter(tmp_path), tmp_path / "target"
    w = Writer(target, tmp_path / "spool", names=NAMES)
    w.add(ExactTensor("model.layers.0.norm.weight", torch.ones(8), "norms"))
    w.close({"snapshot": "2.0", "names": NAMES.as_dict(), "partial": None,
             "model": {"model_type": "deepseek_v41", "config_sha256": "b" * 64}})
    read, get = [], Checkpoint.get
    monkeypatch.setattr(Checkpoint, "get", lambda self, k, *a, **kw: (read.append(k), get(self, k, *a, **kw))[1])
    drafter.convert(model, target, tmp_path / "drafter", linear="exact", prefix="mtp.")
    assert [k for k in read if k.startswith("mtp.")] == ["mtp.0.attn_norm.weight"]
