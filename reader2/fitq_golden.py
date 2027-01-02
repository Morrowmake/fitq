#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""The fitq-golden/1 expectations format (vectors_v2/README.md): per-kind keys, value spelling, --check, --vectors-v2."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import shutil
import struct
import sys

import numpy as np

GOLDEN_FORMAT = "fitq-golden/1"
GOLDEN_KEYS = {
    "packed": {"kind", "shape", "rotated_f32_sha256", "first16_rotated", "orig_f32_sha256", "first16_orig",
               "orig_f32_b64"},
    "table": {"kind", "code", "shape", "values_f32_sha256", "first16"},
    "exact": {"kind", "dtype", "shape", "raw_sha256"},
    "signs": {"kind", "n", "block", "neg_sha256", "first16_neg"},
}
ORIG_KEYS = ("orig_f32_sha256", "first16_orig", "orig_f32_b64")


def golden_class(kind: str) -> str:
    return {"plain8": "packed", "int8row": "table", "packedrow": "table"}.get(kind, kind)


def jnum(x):
    x = float(x)
    if math.isnan(x):
        return "nan"
    return ("inf" if x > 0 else "-inf") if math.isinf(x) else x


def _f32(vals) -> np.ndarray:
    v = [{"nan": math.nan, "inf": math.inf, "-inf": -math.inf}[x] if isinstance(x, str) else x for x in vals]
    return np.array(v, dtype=np.float32)


def _same_bits(a, b) -> bool:
    a, b = _f32(a), _f32(b)
    return a.shape == b.shape and bool(np.all((a.view("<u4") == b.view("<u4")) | (np.isnan(a) & np.isnan(b))))


def rowwise_ok(a, ref) -> tuple:
    """FORMAT.md §7.4 original-basis rule: for every row r (last axis), max_j |a - ref| <= 2^-22 * max_j |ref[r, j]|;
    an all-zero reference row must match exactly. Returns (ok, margin), margin = max over rows of
    max|a - ref| / (2^-22 * max|ref row|) (ok iff margin <= 1; inf on shape mismatch, NaN or a zero-row miss)."""
    a = np.asarray(a, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if a.shape != r.shape or a.ndim == 0:
        return False, math.inf
    a, r = a.reshape(-1, a.shape[-1]), r.reshape(-1, r.shape[-1])
    if not (np.isfinite(a).all() and np.isfinite(r).all()):
        return False, math.inf
    d, m = np.abs(a - r).max(axis=1, initial=0.0), np.abs(r).max(axis=1, initial=0.0)
    if (d[m == 0] > 0).any():
        return False, math.inf
    nz = m > 0
    margin = float((d[nz] / (2.0 ** -22 * m[nz])).max()) if nz.any() else 0.0
    return margin <= 1.0, margin


def check_tensor(fq, n: str, e: dict) -> tuple:
    """Returns (list of failing keys, note) for one tensor expectation."""
    kind = fq.tensors[n]["kind"]
    want = GOLDEN_KEYS[golden_class(kind)]
    if "block_float" in fq.tensors[n]:   # also the values with the scale applied
        want = want | {"values_f32_sha256", "first16"}
    if set(e) != want:
        return [f"keys missing {sorted(want - set(e))} / extra {sorted(set(e) - want)}"], ""
    got = fq.summary(n, diag=False)
    bad, note = [], ""
    for k in sorted(want):
        if k in ORIG_KEYS:
            continue
        if k in ("first16", "first16_rotated"):
            ok = _same_bits(e[k], got[k])
        else:
            ok = e[k] == got[k]
        if not ok:
            bad.append(k)
    if "orig_f32_sha256" in want and e["orig_f32_sha256"] != got["orig_f32_sha256"]:
        exp = np.frombuffer(base64.b64decode(e["orig_f32_b64"]), dtype="<f4")
        ours = fq.decode(n)[2].reshape(-1)
        ok, mg = rowwise_ok(ours.reshape(e["shape"]) if ours.size == math.prod(e["shape"]) else ours,
                            exp.reshape(e["shape"]) if exp.size == math.prod(e["shape"]) else exp)
        if not ok:
            bad.append(f"orig (rowwise margin {mg:.3g})")
        else:
            note = f"orig: sha differs, rowwise margin {mg:.3g} (allowed, FORMAT.md §7.4)"
    elif "first16_orig" in want and not _same_bits(e["first16_orig"], got["first16_orig"]):
        bad.append("first16_orig")
    return bad, note


def check_entry(key: str, ent: dict, path: str, magic: str) -> int:
    """Compare one `files` entry of a fitq-golden/1 file with the file / folder at path; returns failures."""
    from fitq_read import FitqFile, Refused, sha256_file
    try:
        fq = FitqFile(path, magic=magic)
    except (Refused, OSError) as e:
        print(f"FAIL {key}: refused ({e})")
        return 1
    bad = 0
    extra = set(ent) - {"file_sha256", "bytes", "source_files", "tensors", "weights_sha256", "shards"}
    if extra:
        print(f"FAIL {key}: unknown entry keys {sorted(extra)}")
        bad += 1
    if "file_sha256" in ent and ent["file_sha256"] != sha256_file(fq.path):
        print(f"FAIL {key}: file_sha256")
        bad += 1
    if "bytes" in ent and ent["bytes"] != fq.size:
        print(f"FAIL {key}: bytes {ent['bytes']} != {fq.size}")
        bad += 1
    if "weights_sha256" in ent and ent["weights_sha256"] != fq.weights_sha256:
        print(f"FAIL {key}: weights_sha256 {ent['weights_sha256']} != {fq.weights_sha256}")
        bad += 1
    if "shards" in ent:
        got_shards = [
            {"file": sm["file"], "bytes": sm["bytes"], "sha256": sha256_file(os.path.join(fq.folder, sm["file"]))}
            for sm in fq.shards
        ]
        if ent["shards"] != got_shards:
            print(f"FAIL {key}: shards mismatch")
            bad += 1
    if "source_files" in ent and ent["source_files"] != fq.source_files:
        print(f"FAIL {key}: source_files != meta.source_files")
        bad += 1
    if fq.is_folder and "source_files" not in ent:
        print(f"FAIL {key}: folder entry without source_files")
        bad += 1
    tens = ent.get("tensors", {})
    if not tens:
        print(f"FAIL {key}: no tensor expectations (an entry that checks no tensor proves nothing)")
        bad += 1
    for n in sorted(tens):
        if n not in fq.tensors:
            print(f"FAIL {key} {n}: not in the file")
            bad += 1
            continue
        fails, note = check_tensor(fq, n, tens[n])
        if fails:
            bad += 1
            print(f"FAIL {key} {n}: {', '.join(fails)}")
        elif note:
            print(f"ok   {key} {n}: {note}")
    print(f"{'OK  ' if not bad else 'FAIL'} {key}: {len(tens)} tensors checked of {len(fq.tensors)}, {bad} failing")
    return bad


def check_refused(key: str, why: str, path: str, magic: str) -> int:
    """One `refused` entry of a fitq-golden/1 file: the folder at path must be refused; returns failures."""
    from fitq_read import FitqFile, Refused
    try:
        FitqFile(path, magic=magic)
    except Refused as e:
        print(f"OK   {key}: refused ({e})")
        return 0
    print(f"FAIL {key}: opened, but must be refused: {why}")
    return 1


def check_golden(exp_path: str, file_arg=None, magic: str = "FITQ") -> int:
    with open(exp_path, encoding="utf-8") as f:
        g = json.load(f)
    if type(g) is not dict or g.get("format") != GOLDEN_FORMAT or type(g.get("files")) is not dict:
        print(f"FAIL {exp_path}: not a {GOLDEN_FORMAT} file")
        return 1
    files = g["files"]
    if file_arg:
        key = os.path.basename(os.path.normpath(file_arg))
        if key not in files:
            print(f"FAIL {exp_path}: no entry {key!r} (entries: {sorted(files)})")
            return 1
        todo = {key: file_arg}
    else:
        base = os.path.dirname(os.path.abspath(exp_path))
        todo = {k: os.path.join(base, k) for k in files}
    bad = sum(check_entry(k, files[k], p, magic) for k, p in sorted(todo.items()))
    for k, why in sorted(g.get("refused", {}).items()) if not file_arg else ():
        bad += check_refused(k, why, os.path.join(base, k), magic)
    print(f"check: {len(todo)} files, {bad} failures")
    if not todo:
        print(f"FAIL {exp_path}: no files to check")
        return 1
    return 1 if bad else 0


E2E_GOLDEN_FORMAT = "fitq-e2e-golden/1"
E2E_CODES_20 = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5",
    "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)


def a8_quantize_block128(x_rot: np.ndarray, block_size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FORMAT.md §4 normative FP32 ties-to-even block-128 dynamic INT8 activation quantization.

    Returns ``(x_q [M, K] int8, x_scale [M, K//B] float32, x_block_sum [M, K//B] int32)``.
    """
    xr = np.asarray(x_rot, dtype=np.float32)
    m, k = xr.shape
    if k % block_size != 0:
        raise ValueError(f"K={k} not divisible by a8 block_size={block_size}")
    nb = k // block_size
    xb = xr.reshape(m, nb, block_size)
    amax = np.maximum(np.abs(xb).max(axis=-1), np.float32(1e-8)).astype(np.float32)
    s_inv = (np.float32(127.0) / amax).astype(np.float32)
    scaled = (xb * s_inv[:, :, None]).astype(np.float32)
    q = np.clip(np.rint(scaled), np.float32(-127.0), np.float32(127.0)).astype(np.int8)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    bsum = q.astype(np.int32).sum(axis=-1, dtype=np.int32)
    return q.reshape(m, k), scale, bsum


def _det_bytes(tag: str, nbytes: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < nbytes:
        out.extend(hashlib.sha256(f"{tag}:{ctr}".encode("ascii")).digest())
        ctr += 1
    return bytes(out[:nbytes])


def _signed_manifest(doc: dict) -> bytes:
    """Canonical manifest bytes of ``doc`` with ``meta.signature`` computed (FORMAT.md section 1.2)."""
    from fitq_codec import canon

    doc["meta"]["signature"] = "0" * 64
    doc["meta"]["signature"] = hashlib.sha256(canon(doc).encode("ascii")).hexdigest()
    return canon(doc).encode("ascii")


def _write_v2_single_shard(out_dir: str, raw_tensors: list[tuple[str, dict, dict[str, tuple[str, list[int], bytes]]]], meta_extra: dict) -> dict:
    """Write a normative FITQ 2.0 single-shard safetensors folder using pure stdlib + NumPy."""
    from fitq_codec import logical_weights_sha256_v2

    os.makedirs(out_dir, exist_ok=True)
    align, shard_align = 256, 16384
    aligned_suffixes = (".streams", ".q", ".s_row", ".scales")
    shard_file = "model.safetensors"

    # Place >=256B and aligned parts first, tiny parts last (matches FORMAT.md §1.1)
    st_items: list[tuple[str, str, list[int], bytes]] = []
    tensor_entries: dict[str, dict] = {}
    tensor_sha256: dict[str, str] = {}
    weight_map: dict[str, str] = {}

    for tname, rec_base, parts_spec in sorted(raw_tensors, key=lambda x: x[0]):
        th = hashlib.sha256()
        parts_map: dict[str, str] = {}
        for pname in sorted(parts_spec):
            st_name, dtype, shape, data = parts_spec[pname]
            th.update(data)
            parts_map[pname] = st_name
            st_items.append((st_name, dtype, list(shape), data))
            weight_map[st_name] = shard_file
        tensor_sha256[tname] = th.hexdigest()
        rec = dict(rec_base)
        rec["parts"] = parts_map
        rec["shard"] = 0
        tensor_entries[tname] = rec

    big = [x for x in st_items if len(x[3]) >= align or x[0].endswith(aligned_suffixes)]
    small = [x for x in st_items if not (len(x[3]) >= align or x[0].endswith(aligned_suffixes))]
    ordered = sorted(big, key=lambda x: x[0]) + sorted(small, key=lambda x: x[0])

    st_hdr: dict[str, object] = {
        "__metadata__": {"format": "fitq", "snapshot": "2.0-dev", "tile_order": "input_major"},
    }
    blobs: list[bytes] = []
    pos = 0
    pad_idx = 0
    for st_name, dtype, shape, data in ordered:
        need_align = (len(data) >= align) or st_name.endswith(aligned_suffixes)
        if need_align and (pos % align) != 0:
            gap = align - (pos % align)
            st_hdr[f"__fitq_pad_{pad_idx}"] = {"dtype": "U8", "shape": [gap], "data_offsets": [pos, pos + gap]}
            blobs.append(b"\x00" * gap)
            pos += gap
            pad_idx += 1
        st_hdr[st_name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + len(data)]}
        blobs.append(data)
        pos += len(data)

    # First compute minimal 256-byte aligned safetensors header length, then add 16 KiB shard tail pad if needed
    def _encode_st_header(hdr_obj: dict) -> bytes:
        raw_h = json.dumps(hdr_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        rem = (8 + len(raw_h)) % align
        if rem:
            raw_h += b" " * (align - rem)
        return raw_h

    raw_hdr = _encode_st_header(st_hdr)
    doff = 8 + len(raw_hdr)
    total_sz = doff + pos
    tail_rem = total_sz % shard_align
    if tail_rem:
        tail_pad = shard_align - tail_rem
        st_hdr["__fitq_shard_pad"] = {"dtype": "U8", "shape": [tail_pad], "data_offsets": [pos, pos + tail_pad]}
        raw_hdr = _encode_st_header(st_hdr)
        # Re-check if adding __fitq_shard_pad bumped header to the next 256-byte boundary
        new_doff = 8 + len(raw_hdr)
        if new_doff != doff:
            doff = new_doff
            tail_pad = (shard_align - ((doff + pos) % shard_align)) % shard_align
            if tail_pad == 0:
                st_hdr.pop("__fitq_shard_pad", None)
                raw_hdr = _encode_st_header(st_hdr)
                doff = 8 + len(raw_hdr)
            else:
                st_hdr["__fitq_shard_pad"] = {"dtype": "U8", "shape": [tail_pad], "data_offsets": [pos, pos + tail_pad]}
                raw_hdr = _encode_st_header(st_hdr)
                doff = 8 + len(raw_hdr)
        if "__fitq_shard_pad" in st_hdr:
            blobs.append(b"\x00" * tail_pad)
            pos += tail_pad

    shard_bytes = struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"".join(blobs)
    assert len(shard_bytes) % shard_align == 0
    assert (8 + len(raw_hdr)) % align == 0
    shard_sha = hashlib.sha256(shard_bytes).hexdigest()
    with open(os.path.join(out_dir, shard_file), "wb") as f:
        f.write(shard_bytes)

    idx_doc = {"metadata": {"total_size": pos}, "weight_map": dict(sorted(weight_map.items()))}
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(idx_doc, f, indent=2, sort_keys=True)
        f.write("\n")

    wsha = logical_weights_sha256_v2(tensor_sha256, tensor_entries)
    meta = dict(meta_extra)
    meta.update({
        "a8_block_size": 128,
        "partial": None,
        "shards": [{"bytes": len(shard_bytes), "data_offset": doff, "file": shard_file, "sha256": shard_sha}],
        "signature": "0" * 64,
        "snapshot": "2.0-dev",
        "tensor_sha256": tensor_sha256,
        "weights_sha256": wsha,
    })
    doc = {
        "format": "FITQ",
        "meta": meta,
        "tensors": tensor_entries,
        "tile_order": "input_major",
        "version": 2,
    }
    final_man = _signed_manifest(doc)
    with open(os.path.join(out_dir, "fitq_manifest.json"), "wb") as f:
        f.write(final_man)
    return {"weights_sha256": wsha, "shard_bytes": len(shard_bytes), "manifest_bytes": len(final_man)}


def generate_e2e_256x512(out_dir: str) -> dict:
    """Deterministically generate ``vectors_v2/e2e_256x512/`` covering all 15 FITQ 2.0 codes (pure NumPy)."""
    from fitq_codec import CODE_TYPES_V2, _fwht
    from fitq_read import FitqFile, sha256_file

    N, K, B_ROT, M = 256, 512, 128, 4
    sign_in_name = "L0.in.x"
    in_sign_u32 = np.frombuffer(_det_bytes("fitq2-e2e:sign_in", 4 * (K // 32)), dtype="<u4")

    raw_tensors: list[tuple[str, dict, dict[str, tuple[str, list[int], bytes]]]] = [
        (
            sign_in_name,
            {"kind": "signs", "layer": 0, "role": "signs", "shape": [K], "n": K, "block": B_ROT},
            {"bits": (f"{sign_in_name}.signs", "U32", [K // 32], in_sign_u32.tobytes())},
        )
    ]

    for c_idx, code in enumerate(E2E_CODES_20):
        ct = CODE_TYPES_V2[code]
        tname = f"model.language_model.layers.0.proj_{code}.weight"
        unit_f32 = float(struct.unpack(">f", struct.pack(">I", ct.unit_hex))[0])
        n_tiles = (K // 16) * (N // 16)
        streams_u32 = np.frombuffer(
            _det_bytes(f"fitq2-e2e:streams:{code}", n_tiles * ct.W * 4),
            dtype="<u4",
        ).reshape(K // 16, N // 16, ct.W)
        # Positive normal FP32 linear scales in [0.04, 0.16]
        s_raw = np.frombuffer(_det_bytes(f"fitq2-e2e:srow:{code}", N * 4), dtype="<u4")
        s_row = (np.float32(0.04) + np.float32(0.12) * ((s_raw & np.uint32(0xFFFF)).astype(np.float32) / np.float32(65535.0))).astype("<f4")
        out_sign_u32 = np.frombuffer(_det_bytes(f"fitq2-e2e:out_signs:{code}", 4 * (N // 32)), dtype="<u4")
        raw_tensors.append((
            tname,
            {
                "kind": "packed",
                "layer": 0,
                "role": "attn",
                "shape": [N, K],
                "code": code,
                "effort": "1x",
                "unit": unit_f32,
                "rot_in": B_ROT,
                "rot_out": B_ROT,
                "sign_in": sign_in_name,
                "tile_order": "input_major",
            },
            {
                "streams": (f"{tname}.streams", "U32", [K // 16, N // 16, ct.W], streams_u32.tobytes()),
                "s_row": (f"{tname}.s_row", "F32", [N], s_row.tobytes()),
                "out_signs": (f"{tname}.out_signs", "U32", [N // 32], out_sign_u32.tobytes()),
            },
        ))

    meta_extra = {
        "model": {
            "model_type": "fitq_synthetic_v2",
            "config_sha256": hashlib.sha256(b"fitq-e2e-256x512-v2").hexdigest(),
        },
        "names": {
            "embedding": "model.language_model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.language_model.layers.",
        },
    }
    w_info = _write_v2_single_shard(out_dir, raw_tensors, meta_extra)

    # Open via reference reader2 to guarantee 100% conformance and generate exact forward references
    fq = FitqFile(out_dir)
    sig_in = fq._signs(sign_in_name)
    s_in_f64 = np.where(sig_in, -1.0, 1.0)

    # Deterministic [4, 512] FP32 input X chosen with margin away from .5 A8 rounding ties
    rng = np.random.default_rng(20261223)
    X = rng.standard_normal((M, K)).astype(np.float32)
    X_rot = _fwht(X.astype(np.float64) * s_in_f64[None, :], B_ROT).astype(np.float32)
    # Nudge any element within 0.02 of a half-integer in X_rot * s_inv so FP32 & FP64 engines get bit-exact X_q
    for _ in range(8):
        xb = X_rot.reshape(M, K // B_ROT, B_ROT)
        amax = np.maximum(np.abs(xb).max(axis=-1, keepdims=True), np.float32(1e-8))
        sc = (xb * (np.float32(127.0) / amax)).astype(np.float32)
        near_half = np.abs(np.abs(sc - np.rint(sc)) - np.float32(0.5)) < np.float32(0.02)
        if not np.any(near_half):
            break
        xb_adj = xb + np.where(near_half, np.float32(0.05) * (amax / np.float32(127.0)), np.float32(0.0))
        X_rot = xb_adj.reshape(M, K).astype(np.float32)
        X = (_fwht(X_rot.astype(np.float64), B_ROT) * s_in_f64[None, :]).astype(np.float32)
        X_rot = _fwht(X.astype(np.float64) * s_in_f64[None, :], B_ROT).astype(np.float32)

    X_q, X_scale, X_block_sum = a8_quantize_block128(X_rot, B_ROT)

    arrays: dict[str, np.ndarray] = {
        "X": X,
        "X_rot": X_rot,
        "X_q": X_q,
        "X_scale": X_scale,
        "X_block_sum": X_block_sum,
    }
    code_meta: dict[str, dict] = {}
    x_q_blk = X_q.reshape(M, K // B_ROT, B_ROT).astype(np.int32)

    for code in E2E_CODES_20:
        tname = f"model.language_model.layers.0.proj_{code}.weight"
        ct = CODE_TYPES_V2[code]
        rec = fq.tensors[tname]
        q_u8, _w_rot, w_orig = fq.decode(tname)
        s_row = fq.part(tname, "s_row").view("<f4").astype(np.float32)
        sig_out = fq.part(tname, "out_signs")
        from fitq_codec import sign_bits
        s_out_f64 = np.where(sign_bits(sig_out, N), -1.0, 1.0)

        q_blk = q_u8.reshape(N, K // B_ROT, B_ROT).astype(np.int32)
        dot_u8 = np.einsum("mbk,nbk->mnb", x_q_blk, q_blk, optimize=True).astype(np.int32)
        arrays[f"dot_u8__{code}"] = dot_u8

        if ct.centre >= 64.0:
            q_s8_blk = (q_u8 ^ np.uint8(0x80)).view(np.int8).reshape(N, K // B_ROT, B_ROT).astype(np.int32)
            dot_s8 = np.einsum("mbk,nbk->mnb", x_q_blk, q_s8_blk, optimize=True).astype(np.int32)
            assert np.array_equal(dot_s8, dot_u8 - np.int32(128) * X_block_sum[:, None, :])
            arrays[f"dot_s8__{code}"] = dot_s8

        # FORMAT.md §2.2 factored-centre epilogue
        weighted_acc = (dot_u8.astype(np.float64) * X_scale[:, None, :].astype(np.float64)).sum(axis=-1)
        weighted_sum_a = (X_block_sum.astype(np.float64) * X_scale.astype(np.float64)).sum(axis=-1)
        y_rot_a8 = (
            s_row[None, :].astype(np.float64)
            * float(rec["unit"])
            * (weighted_acc - float(ct.centre) * weighted_sum_a[:, None])
        ).astype(np.float32)
        y_a8 = (_fwht(y_rot_a8.astype(np.float64), B_ROT) * s_out_f64[None, :]).astype(np.float32)
        y_fp32 = np.einsum("mk,nk->mn", X.astype(np.float64), w_orig.astype(np.float64), optimize=False).astype(np.float32)

        arrays[f"y_rot_a8__{code}"] = y_rot_a8
        arrays[f"y_a8__{code}"] = y_a8
        arrays[f"y_fp32__{code}"] = y_fp32

        code_meta[code] = {
            "tensor": tname,
            "bits_per_weight": ct.bits,
            "centre": ct.centre,
            "signed_i8_xor": bool(ct.centre >= 64.0),
            "dot_u8_sha256": hashlib.sha256(np.ascontiguousarray(dot_u8, dtype="<i4").tobytes()).hexdigest(),
            "y_a8_sha256": hashlib.sha256(np.ascontiguousarray(y_a8, dtype="<f4").tobytes()).hexdigest(),
            "y_fp32_sha256": hashlib.sha256(np.ascontiguousarray(y_fp32, dtype="<f4").tobytes()).hexdigest(),
        }

    npz_path = os.path.join(out_dir, "e2e_reference.npz")
    np.savez_compressed(npz_path, **arrays)
    expected = {
        "format": E2E_GOLDEN_FORMAT,
        "shape": [N, K],
        "batch": M,
        "rot_in": B_ROT,
        "rot_out": B_ROT,
        "a8_block_size": B_ROT,
        "sign_in": sign_in_name,
        "weights_sha256": w_info["weights_sha256"],
        "reference_npz": "e2e_reference.npz",
        "reference_npz_sha256": sha256_file(npz_path),
        "codes": code_meta,
    }
    with open(os.path.join(out_dir, "e2e_expected.json"), "w", encoding="utf-8") as f:
        json.dump(expected, f, indent=2, sort_keys=True)
        f.write("\n")
    return expected


def generate_ragged(vec_dir: str) -> None:
    """Deterministically generate ``ragged/`` and ``ragged_refused/`` in ``vec_dir`` and their part of its
    ``EXPECTED.json``: FORMAT.md section 1.4, one gated MoE layer of width 384 whose experts keep 3, 1 and 2 blocks."""
    from fitq_codec import CODE_TYPES_V2
    from fitq_read import FitqFile

    D, B, full, blocks = 16, 128, 3, [3, 1, 2]
    pre, feature = "model.language_model.layers.0.mlp.experts.", "ragged_expert_intermediate"
    raw_tensors: list[tuple[str, dict, dict[str, tuple[str, list[int], bytes]]]] = []

    def words(tag: str, shape: list[int]) -> np.ndarray:
        return np.frombuffer(_det_bytes(f"fitq2-ragged:{tag}", 4 * math.prod(shape)), dtype="<u4").reshape(shape)

    def signs(key: str, n: int, block: int) -> str:
        rec = {"kind": "signs", "layer": 0, "role": "signs", "shape": [n], "n": n, "block": block}
        w = words(key, [(n + 31) // 32]) & np.uint32(0xFFFFFFFF if n % 32 == 0 else (1 << n % 32) - 1)
        raw_tensors.append((key, rec, {"bits": (f"{key}.signs", "U32", list(w.shape), w.tobytes())}))
        return key

    def packed(name: str, N: int, K: int, code: str, sign_in: str, rot_in: int, rot_out: int) -> None:
        ct = CODE_TYPES_V2[code]
        rec = {"kind": "packed", "layer": 0, "role": "experts", "shape": [N, K], "code": code, "effort": "1x",
               "unit": float(np.array(ct.unit_hex, dtype="<u4").view("<f4")), "rot_in": rot_in, "rot_out": rot_out,
               "sign_in": sign_in, "tile_order": "input_major"}
        s_row = np.float32(0.04) + np.float32(2.0 ** -20) * (words(f"{name}:s_row", [N]) & 0xFFFF).astype("<f4")
        parts = {"streams": words(f"{name}:streams", [K // 16, N // 16, ct.W]), "s_row": s_row}
        if rot_out > 1:
            parts["out_signs"] = words(f"{name}:out_signs", [N // 32])
        raw_tensors.append((name, rec, {
            p: (f"{name}.{p}", "F32" if p == "s_row" else "U32", list(a.shape), a.tobytes()) for p, a in parts.items()
        }))

    sign_gu = signs("L0.in.mlp.experts.gate_up", D, D)
    for e, n in enumerate(blocks):
        packed(f"{pre}{e}.gate_up", 2 * B * n, D, "fq2", sign_gu, D, B)
        packed(f"{pre}{e}.down", D, B * n, "fq4", signs(f"L0.in.mlp.experts.{e}.down", B * n, B), B, 1)
    good = os.path.join(vec_dir, "ragged")
    _write_v2_single_shard(good, raw_tensors, {
        "model": {"model_type": "fitq_synthetic_v2", "config_sha256": hashlib.sha256(b"fitq-ragged-v2").hexdigest()},
        "names": {"embedding": "model.language_model.embed_tokens.weight", "experts": "mlp.experts",
                  "head": "lm_head.weight", "layers": "model.language_model.layers."},
        "required_features": [feature],
        feature: {"block": B, "align_blocks": 1, "layers": {"0": {"full_blocks": full, "blocks": blocks}}},
    })

    def no_feature(meta: dict) -> None:
        del meta[feature], meta["required_features"]

    def summary_mismatch(meta: dict) -> None:
        meta[feature]["layers"]["0"]["blocks"] = [3, 1, 1]

    def align_blocks_2(meta: dict) -> None:
        meta[feature]["align_blocks"] = 2

    refused = {}
    for edit, why in (
        (no_feature, "experts of 384, 128 and 256 neurons without the required feature and its summary"),
        (summary_mismatch, "the summary gives expert 2 one block, its records have two"),
        (align_blocks_2, "align_blocks is 2, only 1 is defined"),
    ):
        out = os.path.join(vec_dir, "ragged_refused", edit.__name__)
        shutil.copytree(good, out, dirs_exist_ok=True)
        with open(os.path.join(out, "fitq_manifest.json"), "r+b") as f:
            doc = json.load(f)
            edit(doc["meta"])
            f.seek(0)
            f.write(_signed_manifest(doc))
            f.truncate()
        refused[f"ragged_refused/{edit.__name__}"] = why

    exp_path = os.path.join(vec_dir, "EXPECTED.json")
    with open(exp_path, encoding="utf-8") as f:
        exp = json.load(f)
    exp["files"]["ragged"] = FitqFile(good).golden_entry()
    exp["refused"] = refused
    with open(exp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(exp, f, indent=2, sort_keys=True)
        f.write("\n")


def check_e2e_256x512(e2e_dir: str) -> int:
    """Verify the full-size 256x512 128x128-rotated + block-128 A8 end-to-end test suite (pure NumPy)."""
    from fitq_codec import CODE_TYPES_V2, _fwht, sign_bits
    from fitq_read import FitqFile, Refused, sha256_file

    exp_path = os.path.join(e2e_dir, "e2e_expected.json")
    if not os.path.isfile(exp_path):
        print(f"FAIL e2e_256x512: missing {exp_path}")
        return 1
    with open(exp_path, encoding="utf-8") as f:
        exp = json.load(f)
    if type(exp) is not dict or exp.get("format") != E2E_GOLDEN_FORMAT:
        print(f"FAIL e2e_256x512: bad format {exp.get('format')!r}")
        return 1
    try:
        fq = FitqFile(e2e_dir)
    except (Refused, OSError) as e:
        print(f"FAIL e2e_256x512: container refused ({e})")
        return 1
    fails = 0
    if fq.weights_sha256 != exp.get("weights_sha256"):
        print(f"FAIL e2e_256x512: weights_sha256 mismatch")
        fails += 1
    npz_path = os.path.join(e2e_dir, exp["reference_npz"])
    if not os.path.isfile(npz_path):
        print(f"FAIL e2e_256x512: missing {npz_path}")
        return 1
    if sha256_file(npz_path) != exp.get("reference_npz_sha256"):
        print(f"FAIL e2e_256x512: reference_npz_sha256 mismatch")
        fails += 1

    N, K = int(exp["shape"][0]), int(exp["shape"][1])
    M = int(exp["batch"])
    B_ROT = int(exp["rot_in"])
    B_OUT = int(exp["rot_out"])
    # The weights digest excludes the activation profile. Resolve the manifest width per FORMAT.md §4.
    block = fq.meta.get("a8_block_size", 128)
    A8_B = K if block is None else min(block, K & -K)
    expected_block = exp.get("a8_block_size")
    if type(expected_block) is not int or expected_block <= 0 or expected_block != A8_B:
        print(f"FAIL e2e_256x512: a8_block_size mismatch: manifest resolves to {A8_B}, expected {expected_block!r}")
        return 1
    sig_in = fq._signs(exp["sign_in"])
    s_in_f64 = np.where(sig_in, -1.0, 1.0)

    with np.load(npz_path) as ref:
        X = ref["X"]
        if X.shape != (M, K) or X.dtype != np.float32:
            print(f"FAIL e2e_256x512: bad X shape/dtype {X.shape}/{X.dtype}")
            return 1
        X_rot = _fwht(X.astype(np.float64) * s_in_f64[None, :], B_ROT).astype(np.float32)
        ok_xr, mg_xr = rowwise_ok(X_rot, ref["X_rot"])
        if not ok_xr:
            print(f"FAIL e2e_256x512: X_rot mismatch (margin {mg_xr:.3g})")
            fails += 1
        X_q, X_scale, X_block_sum = a8_quantize_block128(X_rot, A8_B)
        if not np.array_equal(X_q, ref["X_q"]):
            print("FAIL e2e_256x512: X_q mismatch")
            fails += 1
        if not np.array_equal(X_scale.view("<u4"), ref["X_scale"].view("<u4")):
            print("FAIL e2e_256x512: X_scale mismatch")
            fails += 1
        if not np.array_equal(X_block_sum, ref["X_block_sum"]):
            print("FAIL e2e_256x512: X_block_sum mismatch")
            fails += 1

        x_q_blk = X_q.reshape(M, K // A8_B, A8_B).astype(np.int32)
        codes_checked = 0
        for code in E2E_CODES_20:
            if code not in exp.get("codes", {}):
                print(f"FAIL e2e_256x512: missing code {code}")
                fails += 1
                continue
            cm = exp["codes"][code]
            tname = cm["tensor"]
            ct = CODE_TYPES_V2[code]
            rec = fq.tensors[tname]
            if rec["shape"] != [N, K] or rec["rot_in"] != B_ROT or rec["rot_out"] != B_OUT:
                print(f"FAIL e2e_256x512 {code}: unexpected shape/rotation {rec['shape']}/{rec['rot_in']}/{rec['rot_out']}")
                fails += 1
                continue
            q_u8, _w_rot, w_orig = fq.decode(tname)
            s_row = fq.part(tname, "s_row").view("<f4").astype(np.float32)
            s_out_f64 = np.where(sign_bits(fq.part(tname, "out_signs"), N), -1.0, 1.0)

            q_blk = q_u8.reshape(N, K // A8_B, A8_B).astype(np.int32)
            dot_u8 = np.einsum("mbk,nbk->mnb", x_q_blk, q_blk, optimize=True).astype(np.int32)
            if not np.array_equal(dot_u8, ref[f"dot_u8__{code}"]):
                print(f"FAIL e2e_256x512 {code}: dot_u8 integer sum mismatch")
                fails += 1
            if hashlib.sha256(np.ascontiguousarray(dot_u8, dtype="<i4").tobytes()).hexdigest() != cm["dot_u8_sha256"]:
                print(f"FAIL e2e_256x512 {code}: dot_u8_sha256 mismatch")
                fails += 1
            if ct.centre >= 64.0:
                q_s8_blk = (q_u8 ^ np.uint8(0x80)).view(np.int8).reshape(N, K // A8_B, A8_B).astype(np.int32)
                dot_s8 = np.einsum("mbk,nbk->mnb", x_q_blk, q_s8_blk, optimize=True).astype(np.int32)
                if not np.array_equal(dot_s8, ref[f"dot_s8__{code}"]):
                    print(f"FAIL e2e_256x512 {code}: dot_s8 integer sum mismatch")
                    fails += 1
                if not np.array_equal(dot_s8, dot_u8 - np.int32(128) * X_block_sum[:, None, :]):
                    print(f"FAIL e2e_256x512 {code}: signed-i8 XOR identity failed")
                    fails += 1

            weighted_acc = (dot_u8.astype(np.float64) * X_scale[:, None, :].astype(np.float64)).sum(axis=-1)
            weighted_sum_a = (X_block_sum.astype(np.float64) * X_scale.astype(np.float64)).sum(axis=-1)
            y_rot_a8 = (
                s_row[None, :].astype(np.float64)
                * float(rec["unit"])
                * (weighted_acc - float(ct.centre) * weighted_sum_a[:, None])
            ).astype(np.float32)
            y_a8 = (_fwht(y_rot_a8.astype(np.float64), B_OUT) * s_out_f64[None, :]).astype(np.float32)
            y_fp32 = np.einsum("mk,nk->mn", X.astype(np.float64), w_orig.astype(np.float64), optimize=False).astype(np.float32)

            for lbl, got_a, exp_a in (
                ("y_rot_a8", y_rot_a8, ref[f"y_rot_a8__{code}"]),
                ("y_a8", y_a8, ref[f"y_a8__{code}"]),
                ("y_fp32", y_fp32, ref[f"y_fp32__{code}"]),
            ):
                ok_y, mg_y = rowwise_ok(got_a, exp_a)
                if not ok_y:
                    print(f"FAIL e2e_256x512 {code}: {lbl} mismatch (margin {mg_y:.3g})")
                    fails += 1
            rel_err = float(np.linalg.norm(y_a8 - y_fp32) / max(1e-12, float(np.linalg.norm(y_fp32))))
            if not (math.isfinite(rel_err) and rel_err < 0.05):
                print(f"FAIL e2e_256x512 {code}: A8 vs FP32 relative L2 error too large ({rel_err:.4g})")
                fails += 1
            codes_checked += 1

    print(
        f"{'OK  ' if not fails else 'FAIL'} e2e_256x512: {codes_checked}/{len(E2E_CODES_20)} codes checked "
        f"({N}x{K}, rot_in={B_ROT}, rot_out={B_OUT}, A8 block={A8_B}), {fails} failures"
    )
    return 1 if fails else 0


def main(argv=None) -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="FITQ golden vector & specification verifier (reader2)")
    ap.add_argument("file", nargs="?", help="optional single .fitq file or folder to check against --check")
    ap.add_argument("--vectors", nargs="?", const=os.path.join(repo_root, "FORMAT.md"), metavar="FORMAT.md",
                    help="verify the §6.8 test vectors in FORMAT.md")
    ap.add_argument("--vectors-v2", nargs="?", const=os.path.join(repo_root, "FORMAT.md"),
                    metavar="FORMAT.md",
                    help="verify the FITQ 2.0-dev weights_sha256 vector, vectors_v2/EXPECTED.json, and e2e_256x512")
    ap.add_argument("--e2e-256x512", nargs="?", const=os.path.join(repo_root, "vectors_v2", "e2e_256x512"),
                    metavar="DIR",
                    help="verify the 256x512 128x128-rotated + INT8 A8 end-to-end test vectors")
    ap.add_argument("--check", metavar="EXPECTED.json", help="verify binary golden files against fitq-golden/1 manifest")
    ap.add_argument("--magic", default="FITQ", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.vectors:
        from fitq_codec import run_vectors
        return run_vectors(a.vectors)
    if a.vectors_v2:
        from fitq_codec import run_vectors_v2
        return run_vectors_v2(a.vectors_v2, a.check or os.path.join(repo_root, "vectors_v2", "EXPECTED.json"))
    if a.e2e_256x512:
        return check_e2e_256x512(a.e2e_256x512)
    if a.check:
        return check_golden(a.check, a.file, a.magic)
    ap.error("pass --vectors-v2 [FORMAT.md], --e2e-256x512 [DIR], or --check vectors_v2/EXPECTED.json")
    return 2


if __name__ == "__main__":
    sys.exit(main())
