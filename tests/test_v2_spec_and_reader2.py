# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive tests for FITQ 2.0-dev Issue #2:
  - #2.1: Unambiguous float-free v2 weights_sha256 (IEEE-754 big-endian hex unit + canonical ASCII JSON)
  - #2.2 & #2.4: Reader/verify/reader2 t2..t6 refusal in container v2, meta.trim/partial/a8_block_size checks
  - #2.3: Independent reader2 container v2 support + 0-diff parity on vectors_v2/ + planted-fault RED controls
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fitq.convert import drafter as fq_drafter
from fitq.format import container as hx
from fitq.format.codes import CODES_20, CodeChoice
from fitq.format.container import (
    ALIGN,
    FORMAT_VERSION_20,
    NAMES_01,
    ExactTensor,
    HxFormatError,
    PackedTensor,
    Plain8Tensor,
    SignVector,
    Writer,
    header,
    header10_text,
    logical_weights_sha256,
    read as fitq_read,
    load as fitq_load,
    rings_to_states,
    split_ring_words,
    split_rings_to_states,
    weights_sha256_of,
)
from fitq.format.tables import int8_rows, packed_rows
from fitq.verify import VerifyError, verify_target

REPO_ROOT = Path(__file__).resolve().parent.parent
READER2_DIR = REPO_ROOT / "reader2"
if str(READER2_DIR) not in sys.path:
    sys.path.insert(0, str(READER2_DIR))

import fitq_codec as r2_codec  # noqa: E402
import fitq_golden as r2_golden  # noqa: E402
import fitq_read as r2_read  # noqa: E402


def _det_words(code_name: str, ring_vals: int, tag: str = "t") -> np.ndarray:
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    ns = ring_vals // cc.V
    if cc.pm.is_split:
        wc, wf = split_ring_words(ns, cc.pm.kS_c, cc.pm.f_bits)
    else:
        wc, wf = (ns * cc.kS + 31) // 32, 0
    words = []
    for i in range(wc + wf):
        h = hashlib.sha256(f"fitq2-issue2:{tag}:{code_name}:{ring_vals}:{i}".encode()).digest()
        words.append(int.from_bytes(h[:4], "little"))
    cpad = 32 * wc - ns * cc.pm.kS_c
    if cpad > 0:
        words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
    if cc.pm.f_bits == 1 and (ns % 8) == 4:
        words[wc + wf - 1] &= 0x0F0F0F0F
    elif cc.pm.f_bits == 3 and (ns % 8) == 4:
        words[wc + wf - 2] &= 0x3F3F3F3F
        words[wc + wf - 1] &= 0x3F3F3F3F
    return np.asarray(words, dtype=np.uint32)


def _det_states(code_name: str, ring_vals: int, tag: str = "t") -> torch.Tensor:
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    ns = ring_vals // cc.V
    arr = _det_words(code_name, ring_vals, tag=tag).reshape(1, -1)
    if cc.pm.is_split:
        return split_rings_to_states(arr, cc.L, cc.pm.kS_c, cc.pm.f_bits, ns, f"{code_name}/{ring_vals}")
    return rings_to_states(torch.from_numpy(arr.astype(np.int64)), cc.L, cc.kS, ns)


def _rewrite_v2_manifest(
    src_dir: Path,
    dst_dir: Path,
    mutate_hdr,
    *,
    recompute_wsha: bool = True,
    recompute_sig: bool = True,
) -> Path:
    """Clone a FITQ 2.0 safetensors directory while mutating fitq_manifest.json and optionally recomputing v2 weights_sha256 / signature."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in src_dir.iterdir():
        if child.is_file():
            (dst_dir / child.name).write_bytes(child.read_bytes())
    hdr = json.loads((dst_dir / "fitq_manifest.json").read_text(encoding="utf-8"))
    mutate_hdr(hdr)
    meta = dict(hdr["meta"])
    tensors = hdr["tensors"]
    if recompute_wsha and recompute_sig:
        meta.pop("signature", None)
        meta.pop("weights_sha256", None)
        text = header10_text(meta, tensors, version=FORMAT_VERSION_20)
    else:
        if recompute_sig:
            meta["signature"] = "0" * 64
        text = hx.canonical_json({
            "format": "FITQ",
            "version": FORMAT_VERSION_20,
            "tile_order": hdr.get("tile_order", "input_major"),
            "meta": meta,
            "tensors": tensors,
        }).encode("ascii")
        if recompute_sig:
            sig_pat = b'"signature":"'
            idx = text.index(sig_pat) + len(sig_pat)
            sig = hashlib.sha256(text).hexdigest().encode("ascii")
            text = text[:idx] + sig + text[idx + 64 :]
    (dst_dir / "fitq_manifest.json").write_bytes(text)
    return dst_dir


def _write_minimal_v2_packed(out_dir: Path, tmp_path: Path, code_name: str = "fq4", *, extra_meta: dict | None = None) -> Path:
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    st = _det_states(code_name, 256, tag="min").reshape(1, 1, 256 // cc.V)
    rec_sig = SignVector(key="L0.in.self_attn.q_proj", neg=torch.tensor([i % 3 == 0 for i in range(16)], dtype=torch.bool), block=16)
    rec_pk = PackedTensor(
        name="model.language_model.layers.0.self_attn.q_proj.weight",
        layer=0,
        shape=(16, 16),
        states=st,
        s_row=torch.linspace(0.05, 0.2, 16, dtype=torch.float32),
        code=cc.describe(),
        sign_in="L0.in.self_attn.q_proj",
        rot_in=16,
        out_neg=None,
        rot_out=1,
        role="attn",
    )
    meta = {"snapshot": "2.0-dev", "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128}
    if extra_meta:
        meta.update(extra_meta)
    w = Writer(out_dir, tmp_path / f"sp_{out_dir.name}", names=NAMES_01)
    w.add(rec_sig)
    w.add(rec_pk)
    w.close(meta)
    return out_dir


# ---------------------------------------------------------------------------------------------------- #2.1
def test_v2_weights_sha256_float_free_normative_vector_and_invariance(tmp_path: Path):
    """v2 weights_sha256 normalizes unit to 8-char lowercase IEEE-754 big-endian hex, matches FORMAT.md,
    agrees bit-for-bit between fitq and independent reader2, and stays identical across single vs sharded layouts."""
    spec_text = (REPO_ROOT / "FORMAT.md").read_text(encoding="utf-8")
    vec = r2_codec.parse_v2_weights_vector(spec_text)
    assert re.fullmatch(r"[0-9a-f]{64}", vec["weights_sha256"])
    assert '"unit":"3f40bff2"' in vec["preimage"]
    # Zero float literals in the canonical preimage
    assert "0.7529" not in vec["preimage"]
    assert hashlib.sha256(vec["preimage"].encode("ascii")).hexdigest() == vec["weights_sha256"]

    u_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
    tsha = {
        "L0.in.q": "11" * 32,
        "model.layers.0.self_attn.q_proj.weight": "22" * 32,
    }
    tens_single = {
        "L0.in.q": {
            "block": 16, "kind": "signs", "layer": 0, "n": 16, "parts": {"bits": "L0.in.q.signs"},
            "role": "signs", "shape": [16], "shard": 0,
        },
        "model.layers.0.self_attn.q_proj.weight": {
            "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
            "parts": {
                "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                "streams": "model.layers.0.self_attn.q_proj.weight.streams",
            },
            "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16], "sign_in": "L0.in.q",
            "tile_order": "input_major", "unit": u_f32, "shard": 0,
        },
    }
    tens_sharded = {
        k: dict(v, shard=idx)
        for idx, (k, v) in enumerate(sorted(tens_single.items()))
    }
    assert logical_weights_sha256(tsha, tens_single) == vec["weights_sha256"]
    assert logical_weights_sha256(tsha, tens_sharded) == vec["weights_sha256"]
    assert r2_codec.logical_weights_sha256_v2(tsha, tens_single) == vec["weights_sha256"]
    assert r2_codec.logical_weights_sha256_v2(tsha, tens_sharded) == vec["weights_sha256"]

    # Planted-fault RED: 1-ULP shift on unit changes weights_sha256
    u_ulp = struct.unpack(">f", bytes.fromhex("3f40bff3"))[0]
    tens_ulp = json.loads(json.dumps(tens_single))
    tens_ulp["model.layers.0.self_attn.q_proj.weight"]["unit"] = u_ulp
    assert logical_weights_sha256(tsha, tens_ulp) != vec["weights_sha256"]

    # Real written single-file vs sharded v2 files with packed fq0p5 + packedrow fq3 + exact
    cc0 = CodeChoice("fq0p5", snapshot="2.0-dev")
    st0 = _det_states("fq0p5", 256, tag="inv").reshape(1, 1, 16)
    rec_s = SignVector(key="L0.in.self_attn.q_proj", neg=torch.zeros(16, dtype=torch.bool), block=16)
    rec_p = PackedTensor(
        name="model.language_model.layers.0.self_attn.q_proj.weight",
        layer=0, shape=(16, 16), states=st0, s_row=torch.ones(16, dtype=torch.float32) * 0.25,
        code=cc0.describe(), sign_in="L0.in.self_attn.q_proj", rot_in=16, out_neg=None, rot_out=1, role="attn",
    )
    rec_e = ExactTensor(
        name="model.language_model.layers.0.input_layernorm.weight",
        tensor=torch.ones(16, dtype=torch.bfloat16), role="norm",
    )
    meta = {"snapshot": "2.0-dev", "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128}
    d_one, d_sh = tmp_path / "one", tmp_path / "sh"
    d_one.mkdir(); d_sh.mkdir()
    w1 = Writer(d_one, tmp_path / "sp1", names=NAMES_01)
    for r in (rec_s, rec_p, rec_e):
        w1.add(r)
    w1.close(meta)
    w2 = Writer(d_sh, tmp_path / "sp2", names=NAMES_01, shard_bytes=256)
    for r in (rec_s, rec_p, rec_e):
        w2.add(r)
    w2.close(meta)

    wsha_1 = weights_sha256_of(d_one)
    wsha_2 = weights_sha256_of(d_sh)
    assert wsha_1 == wsha_2
    assert r2_read.FitqFile(str(d_one)).weights_sha256 == wsha_1
    assert r2_read.FitqFile(str(d_sh)).weights_sha256 == wsha_1

    # Planted-fault RED: bad meta.weights_sha256 in manifest refused by reader, verify, and reader2
    p_bad_wsha = _rewrite_v2_manifest(
        d_one,
        tmp_path / "bad_wsha",
        lambda h: h["meta"].__setitem__("weights_sha256", "0" * 64),
        recompute_wsha=False,
        recompute_sig=True,
    )
    with pytest.raises(HxFormatError, match="weights_sha256"):
        fitq_read(p_bad_wsha)
    with pytest.raises(VerifyError, match="weights_sha256"):
        verify_target(p_bad_wsha, require_folder_files=False)
    with pytest.raises(r2_read.Refused, match="weights_sha256"):
        r2_read.FitqFile(str(p_bad_wsha))


# ---------------------------------------------------------------------------------------------------- #2.2 & #2.4
def test_v2_refuses_fitq10_t_codes_unconditionally_in_reader_verify_and_reader2(tmp_path: Path):
    """Planted-fault RED: a container v2 manifest declaring FITQ 1.0 code 't4' MUST be rejected loudly by
    fitq.format.reader (even with need=set()!), fitq.verify, and independent reader2."""
    p_good = _write_minimal_v2_packed(tmp_path / "good_fq4", tmp_path, code_name="fq4")

    p_t4 = _rewrite_v2_manifest(
        p_good,
        tmp_path / "planted_t4_in_v2",
        lambda h: h["tensors"]["model.language_model.layers.0.self_attn.q_proj.weight"].__setitem__("code", "t4"),
    )

    # 1. fitq.format.reader.read() & load() refuse loudly — and CANNOT skip even when need=set()!
    with pytest.raises(HxFormatError, match="t4"):
        fitq_read(p_t4)
    with pytest.raises(HxFormatError, match="t4"):
        fitq_read(p_t4, need=set())
    with pytest.raises(HxFormatError, match="t4"):
        fitq_load(p_t4)

    # 2. fitq.verify refuses loudly
    with pytest.raises(VerifyError, match="t4"):
        verify_target(p_t4, require_folder_files=False)

    # 3. Independent reader2 refuses loudly — and CANNOT skip even when need=False!
    with pytest.raises(r2_read.Refused, match="t4"):
        r2_read.FitqFile(str(p_t4))
    with pytest.raises(r2_read.Refused, match="t4"):
        r2_read.FitqFile(str(p_t4), need=lambda _n, _r: False)


def test_v2_meta_trim_partial_and_a8_block_size_rules(tmp_path: Path):
    """Normative v2 meta rules: meta.trim refused by load/drafter/verify/reader2; missing meta.partial
    and invalid meta.a8_block_size refused across reader, verify, and reader2."""
    p_trim = _write_minimal_v2_packed(
        tmp_path / "trimmed_v2",
        tmp_path,
        code_name="fq4",
        extra_meta={
            "trim": {"layers": 1, "of": 4},
            "model": {"model_type": "qwen4_moe", "config_sha256": "b" * 64},
        },
    )

    with pytest.raises(HxFormatError, match="trimmed"):
        fitq_load(p_trim)
    with pytest.raises(SystemExit, match="trimmed"):
        fq_drafter.target_identity(p_trim)
    with pytest.raises(VerifyError, match="meta.trim"):
        verify_target(p_trim, require_folder_files=False)
    with pytest.raises(r2_read.Refused, match="meta.trim"):
        r2_read.FitqFile(str(p_trim))

    # Explicit opt-in still succeeds for engine-check inspection
    assert verify_target(p_trim, require_folder_files=False, allow_trim=True)["ok"] is True
    assert r2_read.FitqFile(str(p_trim), allow_trim=True).version == 2

    # Missing meta.partial in v2 refused everywhere
    p_base = _write_minimal_v2_packed(tmp_path / "base_v2", tmp_path, code_name="fq4")
    p_no_partial = _rewrite_v2_manifest(p_base, tmp_path / "no_partial_v2", lambda h: h["meta"].pop("partial", None))
    with pytest.raises(HxFormatError, match="partial"):
        fitq_read(p_no_partial)
    with pytest.raises(VerifyError, match="partial"):
        verify_target(p_no_partial, require_folder_files=False)
    with pytest.raises(r2_read.Refused, match="meta.partial"):
        r2_read.FitqFile(str(p_no_partial))

    # Malformed meta.a8_block_size in v2 refused everywhere
    p_bad_a8 = _rewrite_v2_manifest(p_base, tmp_path / "bad_a8_v2", lambda h: h["meta"].__setitem__("a8_block_size", 96))
    with pytest.raises(HxFormatError, match="a8_block_size"):
        fitq_read(p_bad_a8)
    with pytest.raises(VerifyError, match="a8_block_size"):
        verify_target(p_bad_a8, require_folder_files=False)
    with pytest.raises(r2_read.Refused, match="a8_block_size"):
        r2_read.FitqFile(str(p_bad_a8))


@pytest.mark.parametrize("snapshot", ["2.0", "2.0-dev", None])
def test_v2_readers_accept_known_or_omitted_snapshot(tmp_path: Path, snapshot):
    meta = {"snapshot": snapshot or "2.0", "optional_extensions": {"label": "café", "ratio": 1e-5}}
    path = _write_minimal_v2_packed(tmp_path / "good", tmp_path, extra_meta=meta)
    if snapshot is None:
        path = _rewrite_v2_manifest(path, tmp_path / "omitted", lambda h: h["meta"].pop("snapshot"))
    with fitq_read(path) as prod:
        assert prod.snapshot == r2_read.FitqFile(str(path)).snapshot == (snapshot or "2.0")


@pytest.mark.parametrize("snapshot", ["2.1", None, []])
def test_v2_readers_refuse_invalid_explicit_snapshot(tmp_path: Path, snapshot):
    good = _write_minimal_v2_packed(tmp_path / "good", tmp_path)
    path = _rewrite_v2_manifest(good, tmp_path / "bad", lambda h: h["meta"].update(snapshot=snapshot))
    with pytest.raises(HxFormatError, match="snapshot"):
        fitq_read(path)
    with pytest.raises(r2_read.Refused, match="snapshot"):
        r2_read.FitqFile(str(path))


@pytest.mark.parametrize("probe", [b" 1.0", b"1.00", b"1e999"])
def test_v2_readers_refuse_noncanonical_manifest_with_valid_signature(tmp_path: Path, probe):
    path = _write_minimal_v2_packed(tmp_path / "model", tmp_path, extra_meta={"optional_extensions": {"probe": 1.0}})
    manifest = path / "fitq_manifest.json"
    raw = manifest.read_bytes()
    signature = json.loads(raw)["meta"]["signature"].encode("ascii")
    # Re-sign the exact modified bytes so the only fault is the JSON encoding.
    raw = raw.replace(b'"probe":1.0', b'"probe":' + probe).replace(signature, b"0" * 64)
    manifest.write_bytes(raw.replace(b"0" * 64, hashlib.sha256(raw).hexdigest().encode("ascii")))
    with pytest.raises(HxFormatError, match="canonical"):
        fitq_read(path)
    with pytest.raises(r2_read.Refused, match="manifest JSON"):
        r2_read.FitqFile(str(path))


@pytest.mark.parametrize("missing", [True, False])
def test_v2_readers_require_index_metadata_object(tmp_path: Path, missing):
    path = _write_minimal_v2_packed(tmp_path / "model", tmp_path)
    index = path / "model.safetensors.index.json"
    doc = json.loads(index.read_bytes())
    if missing:
        del doc["metadata"]
    else:
        doc["metadata"] = []
    index.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(HxFormatError, match="metadata"):
        fitq_read(path)
    with pytest.raises(r2_read.Refused, match="metadata"):
        r2_read.FitqFile(str(path))


# ---------------------------------------------------------------------------------------------------- #2.3
def test_vectors_v2_zero_diff_parity_between_fitq_and_independent_reader2():
    """Verify frozen vectors_v2/ (single/ & sharded/) pass reader2 --vectors-v2, fitq verify,
    and decode with 0 differences between fitq.format.reader and independent reader2."""
    v2_dir = REPO_ROOT / "vectors_v2"
    p_single = v2_dir / "single"
    p_sharded = v2_dir / "sharded"
    p_expected = v2_dir / "EXPECTED.json"
    assert p_single.is_dir() and p_sharded.is_dir() and p_expected.is_file()

    # 1. Independent reader2 CLI vector verifier (FITQ 2.0)
    assert r2_read.main(["--vectors-v2"]) == 0
    assert r2_golden.check_golden(str(p_expected)) == 0

    # 2. fitq verify passes on both single and sharded with identical layout-invariant weights_sha256
    rep_s = verify_target(p_single, check_payloads=True, require_folder_files=False)
    rep_sh = verify_target(p_sharded, check_payloads=True, require_folder_files=True)
    assert rep_s["ok"] and rep_sh["ok"]
    assert rep_s["version"] == 2 and rep_sh["version"] == 2
    assert rep_sh["shards"] >= 3
    assert rep_s["weights_sha256"] == rep_sh["weights_sha256"]
    assert set(rep_s["codes"]) == set(CODES_20)

    # 3. 0-difference tensor-by-tensor cross-reader parity (fitq.format.reader vs independent reader2)
    for target in (p_single, p_sharded):
        r2 = r2_read.FitqFile(str(target))
        with fitq_read(target) as f1:
            assert r2.version == f1.version == 2
            assert r2.weights_sha256 == f1.weights_sha256
            assert set(r2.tensors) == set(f1.tensors)
            for name in sorted(f1.tensors):
                kind = f1.tensors[name]["kind"]
                stored_r2, rot_r2, orig_r2 = r2.decode(name)
                if kind == "packed":
                    q_f1 = f1.qvalues(name).numpy().astype(np.uint8)
                    assert np.array_equal(q_f1, stored_r2), f"{name}: qvalues diff"
                    rot_f1 = f1.rotated(name).numpy()
                    assert np.array_equal(rot_f1.view("<u4"), rot_r2.view("<u4")), f"{name}: rotated fp32 bit diff"
                    orig_f1 = f1.weight(name).numpy()
                    ok, mg = r2_golden.rowwise_ok(orig_r2, orig_f1)
                    assert ok, f"{name}: orig fp32 rowwise margin {mg}"
                elif kind == "plain8":
                    assert np.array_equal(f1.u8(name).numpy(), stored_r2)
                    assert np.array_equal(f1.rotated(name).numpy().view("<u4"), rot_r2.view("<u4"))
                    ok, mg = r2_golden.rowwise_ok(orig_r2, f1.weight(name).numpy())
                    assert ok, f"{name}: plain8 orig margin {mg}"
                elif kind in ("int8row", "packedrow"):
                    tv_f1 = f1.table_values(name).numpy()
                    assert np.array_equal(tv_f1.view("<u4"), rot_r2.view("<u4")), f"{name}: table fp32 bit diff"
                elif kind == "exact":
                    ex_f1 = f1.exact_tensor(name)
                    if f1.tensors[name]["dtype"] == "BOOL":
                        assert np.array_equal(ex_f1.numpy().astype(np.uint8), stored_r2)
                    elif f1.tensors[name]["dtype"] == "BF16":
                        assert np.array_equal(ex_f1.view(torch.uint16).numpy(), stored_r2)
                    else:
                        assert np.array_equal(ex_f1.numpy(), stored_r2)
                elif kind == "signs":
                    assert np.array_equal(f1.signs(name).numpy().astype(np.uint8), stored_r2)


def test_reader2_v2_planted_faults_all_red(tmp_path: Path):
    """Independent reader2 MUST refuse unknown required_features, non-zero coarse/fine pad bits,
    subnormal/zero/NaN FP32 s_row, and corrupted sharded layouts."""
    # 1. Half-group fine & coarse pad-bit checks in reader2/fitq_codec
    ct_fq3 = r2_codec.CODE_TYPES_V2["fq3"]
    w_fq3 = np.zeros((1, 1 + 1), dtype=np.uint32)  # 4 steps (not valid for packedrow d%32, check 16 vals -> False)
    assert r2_codec.check_ring_pad_bits(w_fq3, 16, ct_fq3) is False
    # Coarse pad fault on fq2p5 ring of 96 values (24 steps * 10 bits = 240 bits -> 8 words, 16 pad bits)
    ct_2p5 = r2_codec.CODE_TYPES_V2["fq2p5"]
    w_2p5 = np.zeros((1, 8), dtype=np.uint32)
    assert r2_codec.check_ring_pad_bits(w_2p5, 96, ct_2p5) is True
    w_2p5[0, 7] = 1
    assert r2_codec.check_ring_pad_bits(w_2p5, 96, ct_2p5) is False
    # V=16 width rule: fq0p5 refuses d=32 and d=96, accepts d=64
    ct_0p5 = r2_codec.CODE_TYPES_V2["fq0p5"]
    assert r2_codec.check_ring_pad_bits(np.zeros((1, 1), dtype=np.uint32), 64, ct_0p5) is True
    assert r2_codec.check_ring_pad_bits(np.zeros((1, 1), dtype=np.uint32), 32, ct_0p5) is False

    # 2. Unknown required_features (including obsolete 'fp32_scales') refused by reader2
    p_base = _write_minimal_v2_packed(tmp_path / "base", tmp_path, code_name="fq4")
    for feat in ("fp32_scales", "experimental_xyz"):
        p_rf = _rewrite_v2_manifest(p_base, tmp_path / f"rf_{feat}", lambda h, f=feat: h["meta"].__setitem__("required_features", [f]))
        with pytest.raises(r2_read.Refused, match="required_features"):
            r2_read.FitqFile(str(p_rf))

    # 3. Subnormal & NaN FP32 s_row refused by reader2
    for label, bad_u32 in (("subnormal", 0x00000001), ("zero", 0x00000000), ("nan", 0x7FC00000)):
        p_s = tmp_path / f"srow_{label}"
        p_s.mkdir()
        for ch in p_base.iterdir():
            (p_s / ch.name).write_bytes(ch.read_bytes())
        hdr = json.loads((p_s / "fitq_manifest.json").read_text(encoding="utf-8"))
        tname = "model.language_model.layers.0.self_attn.q_proj.weight"
        shard_p = p_s / hdr["meta"]["shards"][0]["file"]
        with open(shard_p, "rb") as sf:
            doff, st_hdr, _ = hx.read_safetensors_header(sf, shard_p.stat().st_size, str(shard_p))
        raw = bytearray(shard_p.read_bytes())
        s0, _ = st_hdr[hdr["tensors"][tname]["parts"]["s_row"]]["data_offsets"]
        raw[doff + s0 : doff + s0 + 4] = struct.pack("<I", bad_u32)
        shard_p.write_bytes(bytes(raw))
        # Recompute shard sha256, tensor_sha256, weights_sha256, signature so ONLY the scale value check trips!
        hdr["meta"]["shards"][0]["sha256"] = hashlib.sha256(bytes(raw)).hexdigest()
        th = hashlib.sha256()
        for pn in sorted(hdr["tensors"][tname]["parts"]):
            st_nm = hdr["tensors"][tname]["parts"][pn]
            p0, p1 = st_hdr[st_nm]["data_offsets"]
            th.update(raw[doff + p0 : doff + p1])
        hdr["meta"]["tensor_sha256"][tname] = th.hexdigest()
        meta = {k: v for k, v in hdr["meta"].items() if k not in ("signature", "weights_sha256")}
        (p_s / "fitq_manifest.json").write_bytes(header10_text(meta, hdr["tensors"], version=FORMAT_VERSION_20))
        with pytest.raises(r2_read.Refused, match="fp32 row scale"):
            r2_read.FitqFile(str(p_s))

    # 4. Non-zero coarse pad bit inside a real v2 packedrow file refused by reader2
    cc_1p75 = CodeChoice("fq1p75", snapshot="2.0-dev")
    st_pr = _det_states("fq1p75", 96, tag="pr").repeat(2, 1)  # R=2, d=96 -> 24 steps * 7 = 168 bits -> 6 words, 24 pad bits
    rec_pr = hx.TableRowsTensor(
        name="model.language_model.ple_embedding.ngram.shard_0.weight",
        kind="packedrow",
        shape=(2, 96),
        scale=torch.ones(2, dtype=torch.float16) * 0.1,
        data=st_pr,
        code=cc_1p75.describe(),
        role="table",
    )
    p_pr = tmp_path / "pr_good"
    w = Writer(p_pr, tmp_path / "sp_pr", names=NAMES_01)
    w.add(rec_pr)
    w.close({"snapshot": "2.0-dev", "names": NAMES_01.as_dict(), "partial": None})
    assert r2_read.FitqFile(str(p_pr)).version == 2

    p_pr_bad = tmp_path / "pr_bad_pad"
    p_pr_bad.mkdir()
    for ch in p_pr.iterdir():
        (p_pr_bad / ch.name).write_bytes(ch.read_bytes())
    hdr_pr = json.loads((p_pr_bad / "fitq_manifest.json").read_text(encoding="utf-8"))
    shard_pr = p_pr_bad / hdr_pr["meta"]["shards"][0]["file"]
    with open(shard_pr, "rb") as sf:
        doff_pr, st_hdr_pr, _ = hx.read_safetensors_header(sf, shard_pr.stat().st_size, str(shard_pr))
    raw_pr = bytearray(shard_pr.read_bytes())
    s0_st, _ = st_hdr_pr[hdr_pr["tensors"][rec_pr.name]["parts"]["streams"]]["data_offsets"]
    word5_pos = doff_pr + s0_st + 5 * 4
    w5 = struct.unpack("<I", raw_pr[word5_pos : word5_pos + 4])[0] ^ 1
    raw_pr[word5_pos : word5_pos + 4] = struct.pack("<I", w5)
    shard_pr.write_bytes(bytes(raw_pr))
    hdr_pr["meta"]["shards"][0]["sha256"] = hashlib.sha256(bytes(raw_pr)).hexdigest()
    th = hashlib.sha256()
    for pn in sorted(hdr_pr["tensors"][rec_pr.name]["parts"]):
        st_nm = hdr_pr["tensors"][rec_pr.name]["parts"][pn]
        p0, p1 = st_hdr_pr[st_nm]["data_offsets"]
        th.update(raw_pr[doff_pr + p0 : doff_pr + p1])
    hdr_pr["meta"]["tensor_sha256"][rec_pr.name] = th.hexdigest()
    meta_pr = {k: v for k, v in hdr_pr["meta"].items() if k not in ("signature", "weights_sha256")}
    (p_pr_bad / "fitq_manifest.json").write_bytes(header10_text(meta_pr, hdr_pr["tensors"], version=FORMAT_VERSION_20))
    with pytest.raises(r2_read.Refused, match="pad bits"):
        r2_read.FitqFile(str(p_pr_bad))
    with pytest.raises(HxFormatError, match="pad bits"):
        fitq_read(p_pr_bad)

    # 5. Sharded faults in reader2: missing shard, truncated shard, 1-bit flip in shard
    v2_sh = REPO_ROOT / "vectors_v2" / "sharded"
    shard_files = sorted(p.name for p in v2_sh.iterdir() if p.name.endswith(".safetensors"))
    assert shard_files

    def _clone_sh(tag: str) -> Path:
        dst = tmp_path / tag
        dst.mkdir()
        for child in v2_sh.iterdir():
            (dst / child.name).write_bytes(child.read_bytes())
        return dst

    d_miss = _clone_sh("r2_miss")
    (d_miss / shard_files[0]).unlink()
    with pytest.raises(r2_read.Refused, match="missing shard"):
        r2_read.FitqFile(str(d_miss))

    d_trunc = _clone_sh("r2_trunc")
    (d_trunc / shard_files[0]).write_bytes((d_trunc / shard_files[0]).read_bytes()[:-1])
    with pytest.raises(r2_read.Refused, match="manifest declares"):
        r2_read.FitqFile(str(d_trunc))

    d_flip = _clone_sh("r2_flip")
    hdr_sh = json.loads((d_flip / "fitq_manifest.json").read_text(encoding="utf-8"))
    doff0 = hdr_sh["meta"]["shards"][0]["data_offset"]
    ba = bytearray((d_flip / shard_files[0]).read_bytes())
    ba[doff0] ^= 0x01
    (d_flip / shard_files[0]).write_bytes(bytes(ba))
    with pytest.raises(r2_read.Refused, match="sha256"):
        r2_read.FitqFile(str(d_flip))
