# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Comprehensive tests for FITQ 2.0 standard sharded safetensors container + input-major tile order."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open

from fitq.format import header as fq_header
from fitq.format import reader as fq_reader
from fitq.format.codes import CODES_20, CodeChoice
from fitq.format.container import (
    ALIGN_V2,
    FORMAT_VERSION,
    FORMAT_VERSION_20,
    MANIFEST_NAME,
    NAMES_01,
    PAD_TENSOR_PREFIX,
    SAFETENSORS_INDEX_NAME,
    SAFETENSORS_SINGLE_NAME,
    SHARD_ALIGN_V2,
    SHARD_PAD_TENSOR,
    TILE_ORDER_V2,
    DirectWriter,
    ExactTensor,
    HxFormatError,
    PackedTensor,
    Plain8Tensor,
    SignVector,
    TableRowsTensor,
    Writer,
    read as fitq_read,
    rings_to_states,
    split_ring_words,
    split_rings_to_states,
)
from fitq.format.header import dequant_packed, words_per_stream
from fitq.format.safetensors_v2 import read_safetensors_header
from fitq.format.tables import int8_rows
from fitq.format.writer import encode_record
from fitq.heal.patcher import patch_fitq2_srow
from fitq.verify import VerifyError, verify_target

_REPO = Path(__file__).resolve().parents[1]


def _det_words(code_name: str, ring_vals: int, tag: str) -> np.ndarray:
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    ns = ring_vals // cc.V
    if cc.pm.is_split:
        wc, wf = split_ring_words(ns, cc.pm.kS_c, cc.pm.f_bits)
    else:
        wc, wf = (ns * cc.kS + 31) // 32, 0
    words = []
    for i in range(wc + wf):
        h = hashlib.sha256(f"fitq2-st:{tag}:{code_name}:{ring_vals}:{i}".encode()).digest()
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


def _det_states(code_name: str, ring_vals: int, tag: str) -> torch.Tensor:
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    ns = ring_vals // cc.V
    arr = _det_words(code_name, ring_vals, tag=tag).reshape(1, -1)
    if cc.pm.is_split:
        return split_rings_to_states(arr, cc.L, cc.pm.kS_c, cc.pm.f_bits, ns, f"{code_name}/{ring_vals}")
    return rings_to_states(torch.from_numpy(arr.astype(np.int64)), cc.L, cc.kS, ns)


def _pack_matrix_from_states(
    name: str,
    code_name: str,
    N: int,
    K: int,
    seed: int,
    *,
    sign_in: str,
    out_neg: torch.Tensor | None = None,
    layer: int = 0,
    role: str = "attn",
) -> tuple[PackedTensor, np.ndarray]:
    """Build a deterministic FITQ 2.0 PackedTensor and return (record, row_major_words [N/16, K/16, W])."""
    cc = CodeChoice(code_name, snapshot="2.0-dev")
    nt_r, nt_c = N // 16, K // 16
    ns = 256 // cc.V
    w_per_tile = (ns * cc.kS) // 32
    st = torch.empty((nt_r, nt_c, ns), dtype=torch.int64)
    row_words = np.empty((nt_r, nt_c, w_per_tile), dtype=np.uint32)
    for ti in range(nt_r):
        for tj in range(nt_c):
            tag = f"{seed}:{ti}:{tj}"
            row_words[ti, tj] = _det_words(code_name, 256, tag=tag)
            st[ti, tj] = _det_states(code_name, 256, tag=tag)[0]
    s_row = torch.linspace(0.05, 0.25, N, dtype=torch.float32) + 1e-4 * seed
    rec = PackedTensor(
        name=name,
        layer=layer,
        shape=(N, K),
        code=cc.describe(),
        states=st,
        s_row=s_row,
        sign_in=sign_in,
        rot_in=16,
        out_neg=out_neg,
        rot_out=16 if out_neg is not None else 1,
        role=role,
    )
    return rec, row_words


def _sample_v2_bundle(seed: int = 19) -> tuple[list, dict[str, np.ndarray]]:
    """Build a diverse FITQ 2.0 record set covering all kinds, non-square matrices, and tiny odd exact tensors."""
    torch.manual_seed(seed)
    neg_16 = torch.tensor([(i % 3 == 0) for i in range(16)], dtype=torch.bool)
    neg_32 = torch.tensor([(i % 5 == 0) for i in range(32)], dtype=torch.bool)
    neg_48 = torch.tensor([(i % 7 == 0) for i in range(48)], dtype=torch.bool)
    out_neg_32 = torch.tensor([(i % 2 == 0) for i in range(32)], dtype=torch.bool)

    s16 = SignVector(key="L0.in.16", neg=neg_16, block=16)
    s32 = SignVector(key="L0.in.32", neg=neg_32, block=16)
    s48 = SignVector(key="L0.in.48", neg=neg_48, block=16)

    m_fq0p5, w_fq0p5 = _pack_matrix_from_states(
        "model.language_model.layers.0.self_attn.q_proj.weight", "fq0p5", 32, 16, seed + 1,
        sign_in="L0.in.16", out_neg=out_neg_32, role="attn",
    )
    m_fq2p5, w_fq2p5 = _pack_matrix_from_states(
        "model.language_model.layers.0.self_attn.k_proj.weight", "fq2p5", 48, 32, seed + 2,
        sign_in="L0.in.32", role="attn",
    )
    m_fq4_gu, w_fq4_gu = _pack_matrix_from_states(
        "model.language_model.layers.0.mlp.experts.0.gate_up", "fq4", 32, 32, seed + 30,
        sign_in="L0.in.32", role="experts",
    )
    m_fq4, w_fq4 = _pack_matrix_from_states(
        "model.language_model.layers.0.mlp.experts.0.down", "fq4", 32, 48, seed + 3,
        sign_in="L0.in.48", role="experts",
    )
    m_fq6_gu, w_fq6_gu = _pack_matrix_from_states(
        "model.language_model.layers.0.mlp.experts.1.gate_up", "fq6", 32, 32, seed + 40,
        sign_in="L0.in.32", role="experts",
    )
    m_fq6, w_fq6 = _pack_matrix_from_states(
        "model.language_model.layers.0.mlp.experts.1.down", "fq6", 16, 32, seed + 4,
        sign_in="L0.in.32", role="experts",
    )
    p8 = Plain8Tensor(
        name="model.language_model.layers.0.mlp.gate_proj.weight",
        layer=0,
        shape=(32, 16),
        u8=torch.randint(1, 255, (32, 16), dtype=torch.uint8),
        s_row=torch.linspace(0.02, 0.14, 32, dtype=torch.float32),
        sign_in="L0.in.16",
        rot_in=16,
        out_neg=None,
        rot_out=1,
        role="mlp",
    )
    i8, _ = int8_rows("model.language_model.embed_tokens.weight", torch.randn(32, 32), role="embed")
    cc_pr = CodeChoice("fq3", snapshot="2.0-dev")
    st_pr = torch.cat([_det_states("fq3", 64, tag=f"pr{r}") for r in range(4)], dim=0)
    pr = TableRowsTensor(
        name="lm_head.weight",
        kind="packedrow",
        shape=(4, 64),
        scale=torch.linspace(0.05, 0.2, 4, dtype=torch.float16),
        data=st_pr,
        code=cc_pr.describe(),
        role="head",
    )
    ex_large = ExactTensor(
        name="model.norm.weight",
        tensor=torch.linspace(0.5, 1.5, 256, dtype=torch.bfloat16),
        role="norm",
    )
    ex_tiny_odd = ExactTensor(
        name="model.language_model.layers.0.flag.bool",
        tensor=torch.tensor([True, False, True], dtype=torch.bool),
        role="norm",
    )
    ex_tiny_bf16 = ExactTensor(
        name="model.language_model.layers.0.tiny_norm.weight",
        tensor=torch.ones(17, dtype=torch.bfloat16),
        role="norm",
    )
    records = [
        s16, s32, s48, m_fq0p5, m_fq2p5, m_fq4_gu, m_fq4, m_fq6_gu, m_fq6,
        p8, i8, pr, ex_large, ex_tiny_odd, ex_tiny_bf16,
    ]
    row_words = {
        m_fq0p5.name: w_fq0p5,
        m_fq2p5.name: w_fq2p5,
        m_fq4_gu.name: w_fq4_gu,
        m_fq4.name: w_fq4,
        m_fq6_gu.name: w_fq6_gu,
        m_fq6.name: w_fq6,
    }
    return records, row_words


def _meta_v2() -> dict:
    return {
        "snapshot": "2.0-dev",
        "names": NAMES_01.as_dict(),
        "partial": None,
        "a8_block_size": 128,
        "model": {"model_type": "qwen3_moe", "config_sha256": "b" * 64},
    }


def _check_shard_alignment_and_safe_open(folder: Path, shard_files: list[str]) -> None:
    """Assert stock safetensors.safe_open works, 256 B header/tensor alignment, 16 KiB shard size, and zero pad bytes."""
    for sf in shard_files:
        sp = folder / sf
        assert sp.is_file(), f"missing shard {sf}"
        fsize = sp.stat().st_size
        assert fsize % SHARD_ALIGN_V2 == 0, f"{sf}: size {fsize} not a multiple of {SHARD_ALIGN_V2}"

        with open(sp, "rb") as fp:
            data_offset, st_hdr, _pad_spans = read_safetensors_header(fp, fsize, sf)
        assert data_offset % ALIGN_V2 == 0, f"{sf}: data_offset {data_offset} not {ALIGN_V2}-aligned"

        # Verify stock safetensors.safe_open reads cleanly with both numpy (non-BF16) and torch (all dtypes)
        with safe_open(str(sp), framework="numpy") as f_np:
            np_keys = set(f_np.keys())
            assert np_keys == {k for k in st_hdr if k != "__metadata__"}
            for k in sorted(np_keys):
                if st_hdr[k]["dtype"] == "BF16":
                    continue
                arr = f_np.get_tensor(k)
                if k.startswith(PAD_TENSOR_PREFIX) or k == SHARD_PAD_TENSOR:
                    assert arr.dtype == np.uint8
                    assert not np.any(arr), f"{sf}: non-zero pad byte in {k}"
        with safe_open(str(sp), framework="pt") as f_pt:
            assert set(f_pt.keys()) == {k for k in st_hdr if k != "__metadata__"}
            for k in f_pt.keys():
                t = f_pt.get_tensor(k)
                assert t.numel() >= 0

        # Check 256-byte alignment of all quantized weight/scale parts and all tensors >= 256 B
        non_pad = [
            (k, v["data_offsets"][0], v["data_offsets"][1])
            for k, v in st_hdr.items()
            if k != "__metadata__" and not k.startswith(PAD_TENSOR_PREFIX) and k != SHARD_PAD_TENSOR
        ]
        non_pad.sort(key=lambda x: x[1])
        seen_tiny = False
        for k, s, e in non_pad:
            nbytes = e - s
            abs_off = data_offset + s
            is_quant_part = k.endswith((".streams", ".q", ".s_row", ".scales"))
            if is_quant_part or nbytes >= ALIGN_V2:
                assert abs_off % ALIGN_V2 == 0, f"{sf}: tensor {k} at {abs_off} not {ALIGN_V2}-aligned"
                assert not seen_tiny, f"{sf}: large/quant tensor {k} placed after tiny odd tensor"
            else:
                seen_tiny = True


@pytest.mark.parametrize("code,width", [("fq1", 512), ("fq5p5", 288)])
def test_full_packed_table_decodes_in_bounded_chunks(tmp_path, monkeypatch, code, width):
    rows = 7
    cc = CodeChoice(code, snapshot="2.0-dev")
    tail = width - 256
    states = torch.cat([
        torch.cat([_det_states(code, 256, tag=f"full-{i}"), _det_states(code, tail, tag=f"tail-{i}")], dim=1)
        for i in range(rows)
    ])
    scale = torch.linspace(0.05, 0.2, rows, dtype=torch.float16)
    name = "model.language_model.embed_tokens.weight"
    rec = TableRowsTensor(name, "packedrow", (rows, width), scale, states, cc.describe(), role="embed")
    out = tmp_path / "model"
    out.mkdir()
    (out / "config.json").write_text("{}\n", encoding="utf-8")
    writer = Writer(out, tmp_path / "spool", names=NAMES_01)
    writer.add(rec)
    writer.close(_meta_v2())

    q = torch.cat([
        cc.qbytes_cpu(states[:, :cc.nsteps]).reshape(rows, 256),
        cc.qbytes_cpu(states[:, cc.nsteps:]).reshape(rows, tail),
    ], dim=1)
    expected = dequant_packed(q, cc.centre, cc.unit, scale).view(torch.int32)
    with fitq_read(out) as f:
        assert torch.equal(f.table_values(name).view(torch.int32), expected)
        chunk_sizes = []
        decode = fq_reader._decode_packed_table_rows

        def tracked_decode(name, e, code_params, raw, scale):
            chunk_sizes.append(len(scale))
            return decode(name, e, code_params, raw, scale)

        monkeypatch.setattr(fq_reader, "_decode_packed_table_rows", tracked_decode)
        monkeypatch.setattr(fq_reader, "_PACKED_TABLE_CHUNK_VALUES", 3 * width)
        assert torch.equal(f.weight(name).view(torch.int32), expected)
        assert chunk_sizes == [3, 3, 1]
        idx = [6, 0, 3, 6]
        assert torch.equal(f.table_rows(name, idx).view(torch.int32), expected[idx])
        assert torch.equal(f.table(name)["data"], states)
        if code == "fq5p5":
            raw = f._raw(name, "streams")
            coarse, _ = split_ring_words(tail // cc.V, cc.pm.kS_c, cc.pm.f_bits)
            full_words = words_per_stream(cc.V, cc.kS)
            raw.view("<u4").reshape(rows, -1)[0, full_words + coarse - 1] |= 1
            entry = f.entry(name)
            with pytest.raises(HxFormatError, match="pad bits"):
                decode(name, entry, f.code_params(entry), raw, scale)


def test_safetensors_safe_open_alignment_and_config_single_and_sharded(tmp_path: Path):
    """Stock safetensors.safe_open opens single & multi-shard FITQ 2.0 checkpoints with strict alignment + tiny config."""
    records, _ = _sample_v2_bundle(seed=19)

    for mode, shard_bytes in (("single", 0), ("sharded", 2048)):
        out_dir = tmp_path / mode
        out_dir.mkdir(parents=True)
        (out_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen3_moe", "hidden_size": 32}), encoding="utf-8"
        )

        w = Writer(out_dir, tmp_path / f"sp_{mode}", names=NAMES_01, shard_bytes=shard_bytes)
        for r in records:
            w.add(r)
        res = w.close(_meta_v2())

        assert (out_dir / MANIFEST_NAME).is_file()
        assert (out_dir / SAFETENSORS_INDEX_NAME).is_file()
        assert not (out_dir / "model.fitq").exists()

        shards = res["shards"]
        if mode == "single":
            assert len(shards) == 1
            assert shards[0]["file"] == SAFETENSORS_SINGLE_NAME
        else:
            assert len(shards) >= 3
            for i, sm in enumerate(shards, 1):
                assert sm["file"] == f"model-{i:05d}-of-{len(shards):05d}.safetensors"

        manifest = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert manifest["version"] == FORMAT_VERSION_20
        assert manifest["tile_order"] == TILE_ORDER_V2

        # Verify expected standard part names in index.json
        idx = json.loads((out_dir / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8"))
        wmap = idx["weight_map"]
        assert "model.language_model.layers.0.self_attn.q_proj.weight.streams" in wmap
        assert "model.language_model.layers.0.self_attn.q_proj.weight.s_row" in wmap
        assert "model.language_model.layers.0.self_attn.q_proj.weight.out_signs" in wmap
        assert "model.language_model.layers.0.mlp.gate_proj.weight.q" in wmap
        assert "model.language_model.layers.0.mlp.gate_proj.weight.s_row" in wmap
        assert "model.language_model.embed_tokens.weight.q" in wmap
        assert "model.language_model.embed_tokens.weight.scales" in wmap
        assert "lm_head.weight.streams" in wmap
        assert "lm_head.weight.scales" in wmap
        assert "L0.in.16.signs" in wmap
        assert "model.norm.weight" in wmap
        assert "model.language_model.layers.0.flag.bool" in wmap

        _check_shard_alignment_and_safe_open(out_dir, [s["file"] for s in shards])

        # Tiny quantization_config in config.json (no per-tensor dump)
        cfg_raw = (out_dir / "config.json").read_text(encoding="utf-8")
        assert len(cfg_raw) < 512
        cfg = json.loads(cfg_raw)
        assert cfg["quantization_config"] == {
            "quant_method": "fitq",
            "version": "2.0-dev",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        }
        verify_target(out_dir, require_folder_files=False)


@pytest.mark.parametrize("code", ["fq1", "fq4", "fq5p5"])
def test_writer_packs_multiple_strips_in_file_order(code, monkeypatch):
    name = "model.language_model.layers.0.self_attn.q_proj.weight"
    rec, row_words = _pack_matrix_from_states(name, code, 80, 48, 43, sign_in="L0.in.48")
    cc = CodeChoice(code, snapshot="2.0-dev")
    states = rec.states if cc.pm.is_split else rec.states.to(torch.int32)
    rec.states = states.transpose(0, 1).contiguous().transpose(0, 1)
    monkeypatch.setattr(fq_header, "_CHUNK_TILES", 6)
    _, _, parts = encode_record(rec)
    expected = np.ascontiguousarray(row_words.transpose(1, 0, 2)).astype("<u4").tobytes()
    assert parts["streams"].tobytes() == expected


def test_writer_preserves_split_error_precedence_between_strips(monkeypatch):
    name = "model.language_model.layers.0.self_attn.q_proj.weight"
    rec, _ = _pack_matrix_from_states(name, "fq4", 80, 48, 43, sign_in="L0.in.48")
    rec.states[0, 0, 0] |= 8 << 32  # fine bits outside the code's range in the first strip
    rec.states[-1, -1, -1] |= 1 << 48
    monkeypatch.setattr(fq_header, "_CHUNK_TILES", 6)
    with pytest.raises(HxFormatError, match="non-zero bits above bit 47"):
        encode_record(rec)


def test_input_major_tile_order_exact_bitstream_and_roundtrip(tmp_path: Path):
    """Non-square packed matrices store [K/16, N/16, W] input-major on disk with 0-bit-identical per-tile bitstreams,
    and round-trip 0-bit exact through Writer, DirectWriter, WritePool, HxFile, and reader2."""
    records, row_words = _sample_v2_bundle(seed=41)
    expected_states = {r.name: r.states.numpy().astype(np.int64) for r in records if isinstance(r, PackedTensor)}

    dirs: dict[str, Path] = {}
    d_writer = tmp_path / "writer"
    w = Writer(d_writer, tmp_path / "sp_w", names=NAMES_01)
    for r in records:
        w.add(r)
    w.close(_meta_v2())
    dirs["writer"] = d_writer

    d_direct = tmp_path / "direct"
    dw = DirectWriter(d_direct, NAMES_01)
    for r in records:
        dw.plan(r)
    dw.begin(_meta_v2())
    for r in records:
        dw.put(r)
    dw.finish()
    dirs["direct"] = d_direct

    d_direct_sh = tmp_path / "direct_sharded"
    dw_sh = DirectWriter(d_direct_sh, NAMES_01, shard_bytes=2048)
    for r in records:
        dw_sh.plan(r)
    dw_sh.begin(_meta_v2())
    for r in records:
        dw_sh.put(r)
    dw_sh.finish()
    dirs["direct_sharded"] = d_direct_sh

    sys.path.insert(0, str(_REPO / "reader2"))
    try:
        from fitq_read import FitqFile  # noqa: PLC0415

        for label, d in dirs.items():
            # 1. Inspect raw on-disk safetensors directly via stock safe_open
            idx = json.loads((d / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8"))
            wmap = idx["weight_map"]
            for name, rm_words in row_words.items():
                nt_r, nt_c, W = rm_words.shape
                st_key = f"{name}.streams"
                with safe_open(str(d / wmap[st_key]), framework="numpy") as f:
                    arr = f.get_tensor(st_key)
                assert arr.dtype == np.uint32
                assert arr.shape == (nt_c, nt_r, W), (
                    f"{label} {name}: expected input-major shape {(nt_c, nt_r, W)}, got {arr.shape}"
                )
                expected_im = np.transpose(rm_words, (1, 0, 2))
                assert np.array_equal(arr, expected_im), f"{label} {name}: on-disk input-major words mismatch"

            # 2. Round-trip through HxFile
            with fitq_read(d) as hx:
                assert hx.version == FORMAT_VERSION_20
                assert hx.tile_order == TILE_ORDER_V2
                for name, want_st in expected_states.items():
                    got_st = hx.states(name).numpy().astype(np.int64)
                    assert np.array_equal(got_st, want_st), f"{label} HxFile states mismatch for {name}"
                    assert np.array_equal(hx._streams_u32_rowmajor(name), row_words[name].reshape(-1))

            # 3. Round-trip through independent reader2
            fq = FitqFile(str(d))
            assert fq.version == FORMAT_VERSION_20
            assert fq.tile_order == TILE_ORDER_V2
            for name in expected_states:
                got_q, got_rot, got_orig = fq.decode(name)
                with fitq_read(d) as hx:
                    hx_q = hx.qvalues(name).numpy().astype(np.uint8)
                    hx_rot = hx.rotated(name).numpy()
                    hx_orig = hx.weight(name).numpy()
                assert np.array_equal(got_q, hx_q), f"{label} reader2 qvalues mismatch for {name}"
                assert np.array_equal(got_rot.view("<u4"), hx_rot.view("<u4"))
                assert np.allclose(got_orig, hx_orig, rtol=0, atol=1e-5)
    finally:
        if str(_REPO / "reader2") in sys.path:
            sys.path.remove(str(_REPO / "reader2"))


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"),
    reason="requires MPS with runtime shader compilation",
)
def test_packed_metal_decode_matches_reference(tmp_path: Path, monkeypatch):
    from fitq.convert.enc import metal

    assert metal.packed_decode_kernel() is not None
    out = tmp_path / "metal"
    out.mkdir()
    (out / "config.json").write_text("{}\n", encoding="utf-8")
    writer = Writer(out, tmp_path / "sp_metal", names=NAMES_01)
    writer.add(SignVector(key="L0.in.48", neg=torch.zeros(48, dtype=torch.bool), block=16))
    names = []
    for i, code in enumerate(CODES_20):
        name = f"model.language_model.layers.{i}.self_attn.q_proj.weight"
        rec, _ = _pack_matrix_from_states(name, code, 32, 48, 19, sign_in="L0.in.48", layer=i)
        writer.add(rec)
        names.append(name)
    writer.close(_meta_v2())

    with fitq_read(out) as f:
        for name in names:
            expected_q = f.qvalues(name)
            expected_w = f.rotated(name).view(torch.int32)
            with monkeypatch.context() as mp:
                def unexpected_states(*args, **kwargs):
                    pytest.fail("Metal packed decode should read the stored words directly")

                mp.setattr(f, "states", unexpected_states)
                got_q = f.qvalues(name, device="mps")
                assert got_q.device.type == "mps" and got_q.dtype == torch.int64
                assert torch.equal(got_q.cpu(), expected_q)
                assert torch.equal(f.rotated(name, device="mps").cpu().view(torch.int32), expected_w)
        monkeypatch.setattr(metal, "packed_decode_kernel", lambda: None)
        assert torch.equal(f.qvalues(names[-1], device="mps").cpu(), f.qvalues(names[-1]))


def test_verify_pass_and_planted_corruptions_red(tmp_path: Path):
    """fitq verify passes clean v2 checkpoints and fails RED on 1-byte corruption in shard, pad, index, or manifest."""
    records, _ = _sample_v2_bundle(seed=73)
    base = tmp_path / "clean"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}), encoding="utf-8")

    w = Writer(base, tmp_path / "sp", names=NAMES_01, shard_bytes=2048)
    for r in records:
        w.add(r)
    res = w.close(_meta_v2())
    verify_target(base, require_folder_files=False)

    # Planted fault 1: 1-byte flip in quantized tensor payload inside a shard
    c1 = tmp_path / "corrupt_payload"
    shutil.copytree(base, c1)
    sf0 = c1 / res["shards"][0]["file"]
    with open(sf0, "rb") as fp:
        data_off, _, _ = read_safetensors_header(fp, sf0.stat().st_size, sf0.name)
    b = bytearray(sf0.read_bytes())
    b[data_off] ^= 0x01
    sf0.write_bytes(bytes(b))
    with pytest.raises((VerifyError, HxFormatError)):
        verify_target(c1, require_folder_files=False)

    # Planted fault 2: 1-byte non-zero flip in trailing shard pad byte
    c2 = tmp_path / "corrupt_pad"
    shutil.copytree(base, c2)
    sf0 = c2 / res["shards"][0]["file"]
    b = bytearray(sf0.read_bytes())
    b[-1] ^= 0x01
    sf0.write_bytes(bytes(b))
    with pytest.raises((VerifyError, HxFormatError)):
        verify_target(c2, require_folder_files=False)

    # Planted fault 3: corrupted model.safetensors.index.json weight_map
    c3 = tmp_path / "corrupt_index"
    shutil.copytree(base, c3)
    idx_p = c3 / SAFETENSORS_INDEX_NAME
    idx = json.loads(idx_p.read_text(encoding="utf-8"))
    first_k = next(iter(idx["weight_map"]))
    idx["weight_map"][first_k] = "model-99999-of-99999.safetensors"
    idx_p.write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises((VerifyError, HxFormatError)):
        verify_target(c3, require_folder_files=False)

    # Planted fault 4: corrupted manifest tile_order
    c4 = tmp_path / "corrupt_manifest"
    shutil.copytree(base, c4)
    mp = c4 / MANIFEST_NAME
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["tile_order"] = "output_major"
    mp.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises((VerifyError, HxFormatError)):
        verify_target(c4, require_folder_files=False)

    # Planted fault 5: corrupted config.json quantization_config
    c5 = tmp_path / "corrupt_config"
    shutil.copytree(base, c5)
    cp = c5 / "config.json"
    cfg = json.loads(cp.read_text(encoding="utf-8"))
    cfg["quantization_config"]["tile_order"] = "output_major"
    cp.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises((VerifyError, HxFormatError)):
        verify_target(c5, require_folder_files=False)


def test_heal_srow_patch_on_safetensors_shards(tmp_path: Path):
    """fitq heal s_row patching updates FP32 s_row directly in safetensors shards (+0 B), preserves streams & alignment."""
    records, _ = _sample_v2_bundle(seed=91)
    src = tmp_path / "src_ckpt"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}), encoding="utf-8")
    (src / "tokenizer.json").write_text("{}\n", encoding="utf-8")

    w = Writer(src, tmp_path / "sp", names=NAMES_01, shard_bytes=2048)
    for r in records:
        w.add(r)
    w.close(_meta_v2())
    verify_target(src, require_folder_files=False)

    t_packed = "model.language_model.layers.0.self_attn.q_proj.weight"
    t_packed2 = "model.language_model.layers.0.self_attn.k_proj.weight"
    t_plain8 = "model.language_model.layers.0.mlp.gate_proj.weight"

    with fitq_read(src) as hx:
        old_s_packed = hx._s_row(t_packed).clone()
        old_s_packed2 = hx._s_row(t_packed2).clone()
        old_streams = hx._raw(t_packed, "streams").tobytes()
        old_p8_q = hx._raw(t_plain8, "u8").tobytes()

    new_s_packed = (old_s_packed * 1.125).to(torch.float32)
    new_s_packed2 = (old_s_packed2 * 0.875).to(torch.float32)

    # 1. Copy mode
    dst = tmp_path / "healed_copy"
    rep = patch_fitq2_srow(
        src,
        dst,
        {t_packed: new_s_packed, t_packed2: new_s_packed2},
    )
    assert rep["disk_delta_bytes"] == 0
    assert rep["patched_packed_scales"] == 2
    verify_target(dst, require_folder_files=False)

    manifest_dst = json.loads((dst / MANIFEST_NAME).read_text(encoding="utf-8"))
    _check_shard_alignment_and_safe_open(dst, [s["file"] for s in manifest_dst["meta"]["shards"]])

    with fitq_read(dst) as hx:
        assert torch.equal(hx._s_row(t_packed), new_s_packed)
        assert torch.equal(hx._s_row(t_packed2), new_s_packed2)
        assert hx._raw(t_packed, "streams").tobytes() == old_streams
        assert hx._raw(t_plain8, "u8").tobytes() == old_p8_q

    # Verify stock safetensors.safe_open sees the exact updated FP32 s_row
    idx = json.loads((dst / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8"))
    with safe_open(str(dst / idx["weight_map"][f"{t_packed}.s_row"]), framework="pt") as f:
        assert torch.equal(f.get_tensor(f"{t_packed}.s_row"), new_s_packed)

    # 2. In-place mode
    inp = tmp_path / "healed_inplace"
    shutil.copytree(src, inp)
    rep_ip = patch_fitq2_srow(
        inp,
        None,
        {t_packed: new_s_packed},
        in_place=True,
    )
    assert rep_ip["disk_delta_bytes"] == 0
    assert rep_ip["patched_packed_scales"] == 1
    verify_target(inp, require_folder_files=False)
    with fitq_read(inp) as hx:
        assert torch.equal(hx._s_row(t_packed), new_s_packed)
        assert torch.equal(hx._s_row(t_packed2), old_s_packed2)


def test_v2_refuses_legacy_v1_snapshot_and_fitq_suffix(tmp_path: Path):
    """FITQ 2.0 rejects legacy snapshot='1.0' and .fitq output paths cleanly."""
    # 1. Legacy snapshot="1.0" refused by Writer on close()
    v1_dir = tmp_path / "v1"
    w1 = Writer(v1_dir, tmp_path / "sp1", names=NAMES_01)
    w1.add(ExactTensor("model.norm.weight", torch.ones(16, dtype=torch.bfloat16), role="norm"))
    with pytest.raises(HxFormatError):
        w1.close({"snapshot": "1.0", "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128})
    w1.abort()

    # 2. Valid FITQ 2.0 checkpoint writes and reads cleanly
    v2_dir = tmp_path / "v2"
    w2 = Writer(v2_dir, tmp_path / "sp2", names=NAMES_01)
    w2.add(ExactTensor("model.norm.weight", torch.ones(16, dtype=torch.bfloat16), role="norm"))
    w2.close(_meta_v2())
    with fitq_read(v2_dir) as hx:
        assert hx.version == FORMAT_VERSION_20

    # 3. FITQ 2.0 writer refuses legacy .fitq suffix upfront
    with pytest.raises(HxFormatError, match="safetensors"):
        Writer(tmp_path / "bad_v2.fitq", tmp_path / "sp3", names=NAMES_01)
