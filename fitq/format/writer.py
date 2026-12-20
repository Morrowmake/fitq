# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ container encoders and writers (``Writer``, ``DirectWriter``, ``WritePool``, ``write``)."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from fitq.format import blockfp
from fitq.format.header import (
    ALIGN,
    ALIGN_V2,
    BLOCK_KINDS,
    COMMON_KEYS,
    FILE_EXT,
    FORMAT_MAGIC,
    FORMAT_NAME,
    FORMAT_VERSION,
    FORMAT_VERSION_20,
    MANIFEST_NAME,
    SAFETENSORS_EXT,
    SHARD_ALIGN_V2,
    TILE_ORDER_V2,
    container_version_for_snapshot,
    KIND_KEYS,
    KINDS_02,
    MATRIX_KINDS,
    NAMES_01,
    PLAN_SIDECAR_FORMAT,
    PREFIX_BYTES,
    RETIRED_10,
    STATS_NAME,
    TILE,
    WEIGHTS_NAME,
    WRITE_SNAPSHOTS,
    WRITER_META_KEYS,
    WRITER_META_KEYS_10,
    HxFormatError,
    Names,
    _HEX64_RE,
    _align,
    _as_bytes,
    _check_little_endian,
    _check_matrix_rot,
    _check_refs,
    _check_scale,
    _check_shape16,
    _check_snapshot,
    _close_checks,
    _code_fields,
    _dtype_names,
    _dtypes,
    _int,
    _layer_of_key,
    _layout,
    _layout_sharded,
    _padded_header_len,
    _payload_end,
    _pow2,
    _sign_bytes,
    _states_int64,
    _strip_v2_entry,
    _u32_bytes,
    canonical_json,
    check_and_pack_rings,
    check_and_pack_rows,
    check_and_pack_split_rings,
    check_and_pack_split_rows,
    check_and_pack_split_streams,
    check_and_pack_streams,
    check_partial,
    code_choice,
    header10_text,
    inject_quantization_config,
    pack_signs,
    part_sizes,
    plan_safetensors_shards,
    quantization_config_dict,
    record_choice,
    record_fields,
    safetensors_part_map_for_entry,
    split_ring_words,
    stored_signature10,
    stored_unit,
    stored_weights_sha256,
    torch,
    transpose_tile_words_to_input_major,
    words_per_stream,
)
from fitq.format.records import (
    ExactTensor,
    MXFP8Tensor,
    NVFP4Tensor,
    PackedTensor,
    Plain6Tensor,
    Plain8Tensor,
    SignVector,
)
from fitq.format.tables import (
    PACKED_ROW_KINDS,
    TABLE_KINDS,
    TableRowsTensor,
    pack_u6,
    packed_row_kind,
    pieces,
    row_words,
)


@dataclass
class PrepackedRecord:
    """A container record already validated, bit-packed into little-endian wire bytes, and SHA-256 hashed (T1.3a).

    Eliminates double bit-packing and double SHA-256 across ``WritePool.plan()`` / ``WritePool.put()`` and
    ``DirectWriter.plan()`` / ``DirectWriter.put()`` while producing a 100% byte-identical ``.fitq`` file.
    """
    name: str
    entry: dict
    parts: dict
    sha256: str
    record_name: str | None = None
    names_meta: dict | None = None
    stats: dict = field(default_factory=dict)

    @property
    def tensor_sha256(self) -> str:
        return self.sha256


PackedRecord = PrepackedRecord


def _encode_table(rec: TableRowsTensor, names: Names) -> tuple[str, dict, dict]:
    name, kind = rec.name, rec.kind
    if kind not in TABLE_KINDS:
        raise HxFormatError(f"{name}: table kind {kind!r}; one of {TABLE_KINDS}")
    if len(rec.shape) != 2 or any(not _int(x) or x <= 0 for x in rec.shape):
        raise HxFormatError(f"{name}: table shape {tuple(rec.shape)} must be [R, d] of positive ints")
    R, d = rec.shape
    if kind != "int8row" and d % 16:
        raise HxFormatError(f"{name}: {kind} row length d = {d} must be a multiple of 16")
    _check_scale(name, "scale", rec.scale, R)
    e = dict(kind=kind, shape=[R, d], layer=names.layer_of(name), role=rec.role)
    if kind in PACKED_ROW_KINDS:
        if rec.code is None:
            raise HxFormatError(f"{name}: {kind} needs a code")
        cc, ce = _code_fields(name, rec.code)
        if kind == "packed4row" and cc.bits_per_weight != 4:
            raise HxFormatError(f"{name}: {kind} with {cc.name} ({cc.bits_per_weight} bits): packed4row is legacy 4-bit only")
        e.update(ce)
        packed_w = (check_and_pack_split_rows(name, rec.data, cc, R, d) if cc.pm.is_split
                    else check_and_pack_rows(name, rec.data, cc.L, cc.kS, cc.V, R, d))
        data = ("streams", _u32_bytes(packed_w))
    else:
        if rec.code is not None:
            raise HxFormatError(f"{name}: {kind} has no code")
        if rec.data.dtype != torch.uint8 or tuple(rec.data.shape) != (R, d):
            raise HxFormatError(f"{name}: {kind} data must be uint8 [{R}, {d}], got {rec.data.dtype} "
                                f"{tuple(rec.data.shape)}")
        if kind == "int8row":
            data = ("u8", _as_bytes(rec.data))
        else:
            if bool((rec.data > 63).any()):
                raise HxFormatError(f"{name}: int6-row value above 63")
            data = ("u6", _as_bytes(pack_u6(rec.data.cpu())))
    return name, e, {"scale": _as_bytes(rec.scale), data[0]: data[1]}


def _encode_block(rec, names: Names) -> tuple[str, dict, dict]:
    """nvfp4 / mxfp8 (SPEC §5.10 / §5.11): the shipped bytes, checked (shape, byte counts, the refusals of
    fitq.format.blockfp.check_bytes)"""
    name, nv = rec.name, isinstance(rec, NVFP4Tensor)
    kind = "nvfp4" if nv else "mxfp8"
    if len(rec.shape) != 2:
        raise HxFormatError(f"{name}: {kind} shape {tuple(rec.shape)} must be [N, K]")
    N, K = int(rec.shape[0]), int(rec.shape[1])
    try:
        blockfp.check_shape(kind, N, K, name)
    except blockfp.BlockFPError as e:
        raise HxFormatError(str(e)) from None
    dcols, blk = (K // 2, 16) if nv else (K, 32)
    for what, t, cols in (("data", rec.data, dcols), ("scale", rec.scale, K // blk)):
        if t.dtype != torch.uint8 or tuple(t.shape) != (N, cols):
            raise HxFormatError(f"{name}: {kind} {what} must be uint8 [{N}, {cols}], got {t.dtype} {tuple(t.shape)}")
    d, s = _as_bytes(rec.data), _as_bytes(rec.scale)
    ts = float(rec.tensor_scale) if nv else None
    try:
        blockfp.check_bytes(kind, d.reshape(N, dcols), s.reshape(N, K // blk), ts, None if nv else rec.elem, name)
    except blockfp.BlockFPError as e:
        raise HxFormatError(str(e)) from None
    if not _int(rec.layer) or rec.layer != names.layer_of(name):
        raise HxFormatError(f"{name}: layer {rec.layer!r}, the name gives {names.layer_of(name)}")
    e = dict(kind=kind, shape=[N, K], layer=rec.layer, role=rec.role)
    if nv:
        e["tensor_scale"] = ts
        return name, e, {"fp4": d, "scale": s}
    e["elem"] = rec.elem
    return name, e, {"fp8": d, "scale": s}


def _part_view(buf) -> memoryview:
    """Contiguous byte ``memoryview`` of a prepacked part (bytes, bytearray, memoryview, numpy array, or torch Tensor)."""
    if isinstance(buf, memoryview):
        return buf.cast("B") if buf.c_contiguous else memoryview(buf.tobytes())
    if isinstance(buf, (bytes, bytearray)):
        return memoryview(buf).cast("B")
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf).view(np.uint8).reshape(-1)
        return memoryview(arr).cast("B")
    if hasattr(buf, "detach") and hasattr(buf, "cpu"):
        t = buf.detach().cpu().contiguous()
        arr = t.view(torch.uint8).reshape(-1).numpy()
        return memoryview(arr).cast("B")
    raise HxFormatError(f"unsupported prepacked part buffer type: {type(buf).__name__}")


def _part_nbytes(buf) -> int:
    if isinstance(buf, (bytes, bytearray)):
        return len(buf)
    if isinstance(buf, memoryview):
        return buf.nbytes
    if isinstance(buf, np.ndarray):
        return int(buf.nbytes)
    if hasattr(buf, "numel") and hasattr(buf, "element_size"):
        return int(buf.numel()) * int(buf.element_size())
    raise HxFormatError(f"unsupported prepacked part buffer type: {type(buf).__name__}")


def _part_u8(buf) -> np.ndarray:
    if isinstance(buf, np.ndarray):
        return np.ascontiguousarray(buf).view(np.uint8).reshape(-1)
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return np.frombuffer(_part_view(buf), dtype=np.uint8)
    if hasattr(buf, "detach") and hasattr(buf, "cpu"):
        t = buf.detach().cpu().contiguous()
        return t.view(torch.uint8).reshape(-1).numpy()
    raise HxFormatError(f"unsupported prepacked part buffer type: {type(buf).__name__}")


def _check_prepacked_meta(rec: PrepackedRecord, names: Names) -> dict[str, int]:
    """Validate a ``PrepackedRecord``'s metadata, names namespace, SHA-256 spelling, and part byte counts."""
    if not isinstance(rec.name, str) or not rec.name:
        raise HxFormatError(f"PrepackedRecord: invalid tensor name {rec.name!r}")
    if not isinstance(rec.entry, dict):
        raise HxFormatError(f"{rec.name}: PrepackedRecord.entry must be a dict")
    if not isinstance(rec.parts, dict):
        raise HxFormatError(f"{rec.name}: PrepackedRecord.parts must be a dict")
    if rec.names_meta != names.meta():
        raise HxFormatError(
            f"{rec.name}: PrepackedRecord names {rec.names_meta!r} differ from writer names {names.meta()!r}"
        )
    if not isinstance(rec.sha256, str) or not _HEX64_RE.match(rec.sha256):
        raise HxFormatError(f"{rec.name}: PrepackedRecord.sha256 must be 64 lowercase hex chars, got {rec.sha256!r}")
    if "s_row_dtype" in rec.entry:
        sdt = rec.entry["s_row_dtype"]
        if rec.entry.get("kind") not in ("packed", "plain8") or sdt != "fp32":
            raise HxFormatError(
                f"{rec.name}: PrepackedRecord invalid s_row_dtype {sdt!r} for kind {rec.entry.get('kind')!r}"
            )
    want_sizes = part_sizes(rec.entry)
    have_sizes = {p: _part_nbytes(v) for p, v in rec.parts.items()}
    if have_sizes != want_sizes:
        raise HxFormatError(f"{rec.name}: PrepackedRecord part sizes {have_sizes} != format-rule sizes {want_sizes}")
    return have_sizes


def encode_record(rec, names: Names = NAMES_01) -> tuple[str, dict, dict]:
    """(name, header entry without parts, {part name: uint8 bytes}) of a record, after every writer check. names: the
    file's record names (the `layer` field follows them)."""
    if isinstance(rec, PrepackedRecord):
        _check_prepacked_meta(rec, names)
        return rec.name, dict(rec.entry), {p: _part_u8(v) for p, v in rec.parts.items()}
    elif isinstance(rec, PackedTensor):
        from fitq.format.codes import is_code_20
        name = rec.name
        N, K = _check_shape16(name, rec.shape)
        cc, ce = _code_fields(name, rec.code)
        _check_matrix_rot(name, rec, N, K)
        _check_scale(name, "s_row", rec.s_row, N, allow_fp32=True)
        e = dict(kind="packed", shape=[N, K], **ce)
        if rec.s_row.dtype == torch.float32:
            e["s_row_dtype"] = "fp32"
        packed_w = (check_and_pack_split_streams(name, rec.states, cc, N, K) if cc.pm.is_split
                    else check_and_pack_streams(name, rec.states, cc.L, cc.kS, cc.V, N, K))
        if is_code_20(cc.name):
            packed_w = transpose_tile_words_to_input_major(packed_w, N, K, words_per_stream(cc.V, cc.kS))
            e["tile_order"] = TILE_ORDER_V2
        parts = {"streams": _u32_bytes(packed_w)}
    elif isinstance(rec, Plain8Tensor):
        name = rec.name
        N, K = _check_shape16(name, rec.shape)
        _check_matrix_rot(name, rec, N, K)
        _check_scale(name, "s_row", rec.s_row, N, allow_fp32=True)
        if rec.u8.dtype != torch.uint8 or tuple(rec.u8.shape) != (N, K):
            raise HxFormatError(f"{name}: u8 must be uint8 [{N}, {K}], got {rec.u8.dtype} {tuple(rec.u8.shape)}")
        e = dict(kind="plain8", shape=[N, K])
        if rec.s_row.dtype == torch.float32:
            e["s_row_dtype"] = "fp32"
        parts = {"u8": _as_bytes(rec.u8)}
    elif isinstance(rec, Plain6Tensor):
        name = rec.name
        N, K = _check_shape16(name, rec.shape)
        _check_matrix_rot(name, rec, N, K)
        _check_scale(name, "s_row", rec.s_row, N)
        if rec.u6.dtype != torch.uint8 or tuple(rec.u6.shape) != (N, K):
            raise HxFormatError(f"{name}: u6 must be uint8 [{N}, {K}], got {rec.u6.dtype} {tuple(rec.u6.shape)}")
        if bool((rec.u6 > 63).any()):
            raise HxFormatError(f"{name}: plain 6-bit value above 63")
        e = dict(kind="plain6", shape=[N, K])
        parts = {"u6": _as_bytes(pack_u6(rec.u6.cpu()))}
    elif isinstance(rec, TableRowsTensor):
        return _encode_table(rec, names)
    elif isinstance(rec, ExactTensor):
        name = rec.name
        dnames = _dtype_names()
        if rec.tensor.dtype not in dnames:
            raise HxFormatError(f"{name}: dtype {rec.tensor.dtype} has no safetensors name")
        if rec.tensor.numel() == 0:
            raise HxFormatError(f"{name}: a tensor with zero elements cannot be stored (shape "
                                f"{list(rec.tensor.shape)})")
        return name, dict(kind="exact", shape=list(rec.tensor.shape), dtype=dnames[rec.tensor.dtype],
                          layer=names.layer_of(name), role=rec.role), {"data": _as_bytes(rec.tensor)}
    elif isinstance(rec, SignVector):
        name = rec.key
        n = rec.neg.numel()
        if rec.neg.dtype != torch.bool or rec.neg.dim() != 1 or n == 0:
            raise HxFormatError(f"{name}: sign vector must be bool [n > 0], got {rec.neg.dtype} {tuple(rec.neg.shape)}")
        if not (_pow2(rec.block) and n % rec.block == 0):
            raise HxFormatError(f"{name}: block {rec.block} is not a power of two dividing n = {n}")
        return name, dict(kind="signs", shape=[n], n=n, block=int(rec.block), layer=_layer_of_key(name),
                          role="signs"), {"bits": pack_signs(rec.neg)}
    elif isinstance(rec, (NVFP4Tensor, MXFP8Tensor)):
        return _encode_block(rec, names)
    else:
        raise HxFormatError(f"not a record of fitq.format.records: {type(rec).__name__}")
    # packed / plain8 / plain6 common tail
    if not _int(rec.layer) or rec.layer != names.layer_of(name):
        raise HxFormatError(f"{name}: layer {rec.layer!r}, the name gives {names.layer_of(name)} (layer l only for "
                            f"'{names.layers}<l>.' names, else -1)")
    e.update(layer=rec.layer, role=rec.role, rot_in=int(rec.rot_in), rot_out=int(rec.rot_out), sign_in=rec.sign_in)
    parts["s_row"] = _as_bytes(rec.s_row)
    if rec.rot_out > 1:
        parts["out_signs"] = pack_signs(rec.out_neg)
    return name, e, parts


_OWNED_ENCODED_PARTS = frozenset(("streams", "out_signs", "bits", "u6"))


def _part_to_tensor(v, *, owned: bool = False):
    """Wrap a freshly-allocated contiguous writable uint8 array with zero copy; copy aliased buffers for isolation."""
    if owned and isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.flags.c_contiguous and v.flags.writeable:
        return torch.from_numpy(v)
    return torch.from_numpy(np.array(v, dtype=np.uint8, copy=True))


def pack_record(rec, names: Names = NAMES_01) -> PrepackedRecord:
    """Validate, bit-pack, and SHA-256 hash a record ONCE into a ``PrepackedRecord`` (T1.3a).

    Idempotent on an existing ``PrepackedRecord`` (re-checks metadata without re-packing or re-hashing).
    """
    if isinstance(rec, PrepackedRecord):
        _check_prepacked_meta(rec, names)
        return rec
    name, e, parts = encode_record(rec, names)
    sha = _parts_sha256(parts)
    t_parts = {p: _part_to_tensor(v, owned=(p in _OWNED_ENCODED_PARTS)) for p, v in parts.items()}
    return PrepackedRecord(
        name=name,
        entry=e,
        parts=t_parts,
        sha256=sha,
        record_name=getattr(rec, "name", None),
        names_meta=names.meta(),
        stats=dict(getattr(rec, "stats", None) or {}),
    )


def pack_packed_matrix_u32(
    name: str,
    layer: int,
    shape: tuple[int, int],
    code: dict,
    streams_u32,
    s_row,
    sign_in: str | None,
    rot_in: int,
    out_neg,
    rot_out: int,
    role: str = "",
    stats: dict | None = None,
    names: Names = NAMES_01,
    *,
    tensor_sha256: str | None = None,
    tile_order: str | None = None,
) -> PrepackedRecord:
    """Build a ``PrepackedRecord`` directly from already bit-packed little-endian ``uint32`` ``streams_u32``,
    bypassing intermediate ``int64`` states and CPU ring bit-packing completely (T1.3a)."""
    from fitq.format.codes import is_code_20
    _check_little_endian()
    N, K = _check_shape16(name, shape)
    cc, ce = _code_fields(name, code)
    if not (_pow2(rot_in) and K % rot_in == 0):
        raise HxFormatError(f"{name}: rot_in {rot_in} is not a power of two dividing K = {K}")
    if not (_pow2(rot_out) and N % rot_out == 0):
        raise HxFormatError(f"{name}: rot_out {rot_out} is not a power of two dividing N = {N}")
    if (sign_in is None) != (rot_in == 1):
        raise HxFormatError(f"{name}: sign_in {sign_in!r} with rot_in {rot_in} (signs iff rot_in > 1)")
    if (out_neg is None) != (rot_out == 1):
        raise HxFormatError(f"{name}: out_neg {'missing' if out_neg is None else 'given'} with rot_out {rot_out}")
    if out_neg is not None and (out_neg.dtype != torch.bool or tuple(out_neg.shape) != (N,)):
        raise HxFormatError(f"{name}: out_neg must be bool [{N}], got {out_neg.dtype} {tuple(out_neg.shape)}")
    _check_scale(name, "s_row", s_row, N, allow_fp32=True)
    if not _int(layer) or layer != names.layer_of(name):
        raise HxFormatError(f"{name}: layer {layer!r}, the name gives {names.layer_of(name)}")
    e = dict(kind="packed", shape=[N, K], **ce)
    if s_row.dtype == torch.float32:
        e["s_row_dtype"] = "fp32"
    e.update(layer=layer, role=role, rot_in=int(rot_in), rot_out=int(rot_out), sign_in=sign_in)
    W_tile = words_per_stream(cc.V, cc.kS)
    want_stream_bytes = (N // TILE) * (K // TILE) * 4 * W_tile
    streams_owned = False
    if isinstance(streams_u32, np.ndarray):
        if streams_u32.dtype == np.uint32:
            s_bytes = _u32_bytes(streams_u32)
            streams_owned = True
        else:
            s_bytes = _part_u8(streams_u32)
    else:
        s_bytes = _part_u8(streams_u32)
    if s_bytes.nbytes != want_stream_bytes:
        raise HxFormatError(f"{name}: prepacked streams has {s_bytes.nbytes} bytes, expected {want_stream_bytes}")
    if is_code_20(cc.name):
        if tile_order is None:
            s_bytes = _u32_bytes(transpose_tile_words_to_input_major(s_bytes.view("<u4"), N, K, W_tile))
            streams_owned = True
        elif tile_order != TILE_ORDER_V2:
            raise HxFormatError(f"{name}: unsupported FITQ 2.0 tile_order {tile_order!r} (expected {TILE_ORDER_V2!r})")
        e["tile_order"] = TILE_ORDER_V2
    parts: dict[str, np.ndarray] = {"streams": s_bytes, "s_row": _as_bytes(s_row)}
    if rot_out > 1:
        parts["out_signs"] = pack_signs(out_neg)
    if tensor_sha256 is not None:
        if not isinstance(tensor_sha256, str) or not _HEX64_RE.match(tensor_sha256):
            raise HxFormatError(f"{name}: tensor_sha256 must be 64 lowercase hex chars, got {tensor_sha256!r}")
        sha = tensor_sha256
    else:
        sha = _parts_sha256(parts)
    t_parts = {
        p: _part_to_tensor(v, owned=(p == "out_signs" or (p == "streams" and streams_owned)))
        for p, v in parts.items()
    }
    rec = PrepackedRecord(
        name=name,
        entry=e,
        parts=t_parts,
        sha256=sha,
        record_name=name,
        names_meta=names.meta(),
        stats=dict(stats or {}),
    )
    _check_prepacked_meta(rec, names)
    return rec


def plan_sidecar_path(path) -> Path:
    """Path of the lightweight metadata-only plan sidecar beside a work-directory source file."""
    return Path(str(path) + ".plan.json")


def write_plan_sidecar(path, recs: list[PrepackedRecord], names: Names = NAMES_01) -> Path:
    """Atomically write ``<path>.plan.json`` containing entry metadata, part sizes, and SHA-256s so
    ``WritePool.plan()`` never reads payload bytes from ``<path>``."""
    src = Path(path)
    st = src.stat()
    meta_recs = []
    for rec in recs:
        if not isinstance(rec, PrepackedRecord):
            raise HxFormatError(f"write_plan_sidecar: expected PrepackedRecord, got {type(rec).__name__}")
        sizes = _check_prepacked_meta(rec, names)
        meta_recs.append({
            "name": rec.name,
            "entry": rec.entry,
            "sizes": sizes,
            "sha256": rec.sha256,
            "record_name": rec.record_name,
        })
    sc_path = plan_sidecar_path(src)
    tmp = sc_path.with_name(f".{sc_path.name}.tmp.{os.getpid()}")
    payload = {
        "format": PLAN_SIDECAR_FORMAT,
        "source_size": int(st.st_size),
        "source_mtime_ns": int(st.st_mtime_ns),
        "names": names.meta(),
        "records": meta_recs,
    }
    tmp.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    os.replace(tmp, sc_path)
    return sc_path


def save_prepacked_source(
    path,
    records,
    *,
    stats: dict | None = None,
    names: Names = NAMES_01,
    write_sidecar: bool = True,
    as_dict: bool | None = None,
) -> Path:
    """Pack records ONCE into ``PrepackedRecord`` objects, atomically save ``path``, and optionally write its
    lightweight ``<path>.plan.json`` sidecar for metadata-only ``WritePool.plan()`` (T1.3a)."""
    src = Path(path)
    src.parent.mkdir(parents=True, exist_ok=True)
    is_single = not isinstance(records, (list, tuple))
    rec_list = [records] if is_single else list(records)
    n_unpack = sum(1 for r in rec_list if not isinstance(r, PrepackedRecord))
    if n_unpack > 1:
        from concurrent.futures import ThreadPoolExecutor

        workers = min(8, os.cpu_count() or 1, len(rec_list))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                packed = list(ex.map(lambda r: pack_record(r, names), rec_list))
        else:
            packed = [pack_record(r, names) for r in rec_list]
    else:
        packed = [pack_record(r, names) for r in rec_list]
    save_as_dict = (not is_single or stats is not None) if as_dict is None else bool(as_dict)
    obj = {"records": packed, "stats": dict(stats or {})} if save_as_dict else packed[0]
    tmp = src.with_name(f".{src.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, src)
    if write_sidecar:
        write_plan_sidecar(src, packed, names)
    return src


class _WriterPhase(str, Enum):
    ADDING = "adding"
    CLOSED = "closed"
    ABORTED = "aborted"


def _validate_writer_path(path: Path) -> Path:
    """Accept a ``.fitq`` file (FITQ 1.0) or a model folder / ``fitq_manifest.json`` (FITQ 2.0)."""
    p = Path(path)
    if p.suffix == FILE_EXT or p.name == MANIFEST_NAME or p.suffix == "" or p.is_dir():
        return p
    raise HxFormatError(
        f"output {p}: expected a {FILE_EXT} file (FITQ 1.0) or a model directory / {MANIFEST_NAME} (FITQ 2.0)"
    )


def _v2_target_paths(path: Path) -> tuple[Path, Path, str]:
    """Resolve ``(folder, manifest_path, shard_stem)`` for a FITQ 2.0 safetensors output."""
    if path.suffix == FILE_EXT:
        raise HxFormatError(
            f"output {path}: FITQ 2.0 writes standard safetensors folders "
            f"(pass a directory or {MANIFEST_NAME}, not {FILE_EXT})"
        )
    if path.name == MANIFEST_NAME:
        return path.parent, path, "model"
    return path, path / MANIFEST_NAME, "model"


def _maybe_inject_v2_config(folder: Path, meta: dict, snap: str) -> None:
    """Inject or replace compact FITQ 2.0 ``quantization_config`` in ``folder/config.json`` when present and not hash-locked by caller."""
    cfg_p = folder / "config.json"
    if not cfg_p.is_file():
        return
    sf = meta.get("source_files")
    if isinstance(sf, dict) and "config.json" in sf:
        return
    try:
        doc = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if isinstance(doc, dict):
        want_qc = quantization_config_dict(snapshot=snap, manifest=MANIFEST_NAME)
        if doc.get("quantization_config") != want_qc:
            inject_quantization_config(cfg_p, snapshot=snap, manifest=MANIFEST_NAME)


def _file_sha256_streaming(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class Writer:
    """Incremental writer: add() packs one record and appends its parts to a spool file in `spool_dir` (host memory
    O(one record)); close(meta) writes the final FITQ 1.0 ``.fitq`` file or FITQ 2.0 safetensors folder
    (``model*.safetensors`` + ``model.safetensors.index.json`` + ``fitq_manifest.json``) and removes the spool."""

    def __init__(self, path, spool_dir, names: Names = NAMES_01, *, shard_bytes: int = 0, split_shard_groups: bool = True):
        _check_little_endian()
        self.path = _validate_writer_path(Path(path))
        sd = Path(spool_dir)
        sd.mkdir(parents=True, exist_ok=True)
        spool_tag = self.path.name if self.path.name else "fitq"
        self.spool_path = sd / f"{spool_tag}.{os.getpid()}.spool"
        self._spool = open(self.spool_path, "w+b")
        self._pos = 0
        self._phase = _WriterPhase.ADDING
        self.names = names
        self.shard_bytes = int(shard_bytes)
        self.split_shard_groups = bool(split_shard_groups)
        self.entries: dict = {}    # name -> header entry without parts
        self.spool: dict = {}      # name -> {part: (spool offset, nbytes)}
        self.hashes: dict = {}

    def _require(self, expected: _WriterPhase, op: str) -> None:
        if self._phase != expected:
            raise HxFormatError(f"Writer.{op}() in phase {self._phase.value!r} (expected {expected.value!r})")

    def add(self, rec):
        self._require(_WriterPhase.ADDING, "add")
        pre_sha = rec.sha256 if isinstance(rec, PrepackedRecord) else None
        name, e, parts = encode_record(rec, self.names)
        if name in self.entries:
            raise HxFormatError(f"tensor {name!r} added twice")
        h = hashlib.sha256()
        loc = {}
        for p in sorted(parts):
            b = parts[p]
            pad = _align(self._pos) - self._pos
            if pad:
                self._spool.write(b"\0" * pad)
                self._pos += pad
            self._spool.write(memoryview(b))
            h.update(memoryview(b))
            loc[p] = (self._pos, b.nbytes)
            self._pos += b.nbytes
        digest = h.hexdigest()
        if pre_sha is not None and digest != pre_sha:
            raise HxFormatError(f"{name}: PrepackedRecord bytes differ from its recorded sha256")
        self.entries[name] = e
        self.spool[name] = loc
        self.hashes[name] = digest

    def _check_refs(self):
        _check_refs(self.entries)

    def close(self, meta: dict) -> dict:
        """Writes the FITQ 1.0 ``.fitq`` file or FITQ 2.0 safetensors folder; returns output summary dict."""
        self._require(_WriterPhase.ADDING, "close")
        _close_checks(self.entries, meta, str(self.path), self.names)
        sizes = {n: {p: nb for p, (_, nb) in loc.items()} for n, loc in self.spool.items()}
        self._spool.flush()
        ver = container_version_for_snapshot(meta.get("snapshot"))
        if ver >= FORMAT_VERSION_20:
            folder, manifest_path, stem = _v2_target_paths(self.path)
            snap = str(meta.get("snapshot", "2.0-dev"))
            plan = plan_safetensors_shards(
                self.entries,
                sizes,
                shard_bytes=self.shard_bytes,
                stem=stem,
                split_groups=self.split_shard_groups,
                snapshot=snap,
                manifest_name=MANIFEST_NAME,
            )
            shards_meta = plan["shards_meta"]
            shard_layouts = plan["shard_layouts"]
            shard_map = plan["shard_map"]
            offs = plan["offs"]
            check_no_checkpoint_overwrite(folder, shards_meta)
            folder.mkdir(parents=True, exist_ok=True)
            per_shard: list[list[tuple[int, int, int]]] = [[] for _ in range(len(shards_meta))]
            for n, loc in self.spool.items():
                si = shard_map[n]
                for p, (so, nb) in loc.items():
                    per_shard[si].append((offs[n][p], so, nb))
            shard_tmps: list[tuple[Path, Path]] = []
            idx_path = folder / plan["index_name"]
            idx_tmp = folder / (plan["index_name"] + ".partial")
            man_tmp = folder / (MANIFEST_NAME + ".partial")
            try:
                for si, (sm, lay) in enumerate(zip(shards_meta, shard_layouts)):
                    sp = folder / sm["file"]
                    stmp = folder / (sm["file"] + ".partial")
                    shard_tmps.append((stmp, sp))
                    sh = hashlib.sha256()
                    with open(stmp, "wb") as sf:
                        hdr_pre = lay["header_prefix"]
                        sf.write(hdr_pre)
                        sh.update(hdr_pre)
                        pos = len(hdr_pre)
                        for abs_off, so, nb in sorted(per_shard[si]):
                            if abs_off < pos:
                                raise HxFormatError(f"internal: overlapping part offset {abs_off} < {pos} in {sm['file']}")
                            if abs_off > pos:
                                z = b"\0" * (abs_off - pos)
                                sf.write(z)
                                sh.update(z)
                                pos = abs_off
                            self._spool.seek(so)
                            left = nb
                            while left:
                                chunk = self._spool.read(min(left, 1 << 26))
                                if not chunk:
                                    raise HxFormatError(f"spool {self.spool_path} ended early")
                                sf.write(chunk)
                                sh.update(chunk)
                                left -= len(chunk)
                            pos += nb
                        if pos < sm["bytes"]:
                            z = b"\0" * (sm["bytes"] - pos)
                            sf.write(z)
                            sh.update(z)
                            pos = sm["bytes"]
                        sf.flush()
                        os.fsync(sf.fileno())
                    if stmp.stat().st_size != sm["bytes"]:
                        raise HxFormatError(f"{stmp}: wrote {stmp.stat().st_size} bytes, expected {sm['bytes']}")
                    sm["sha256"] = sh.hexdigest()

                tensors_v2: dict[str, dict] = {}
                for n in sorted(self.entries):
                    e = _strip_v2_entry(self.entries[n])
                    e["shard"] = shard_map[n]
                    e["parts"] = safetensors_part_map_for_entry(n, e, snapshot=snap)
                    tensors_v2[n] = e
                m = dict(meta)
                m["shards"] = shards_meta
                m["tensor_sha256"] = {n: self.hashes[n] for n in sorted(self.hashes)}
                man_bytes = header10_text(m, tensors_v2, version=FORMAT_VERSION_20)
                sig = json.loads(man_bytes)["meta"]["signature"]

                with open(idx_tmp, "wb") as f_idx:
                    f_idx.write(plan["index_bytes"])
                    f_idx.flush()
                    os.fsync(f_idx.fileno())
                with open(man_tmp, "wb") as f_man:
                    f_man.write(man_bytes)
                    f_man.flush()
                    os.fsync(f_man.fileno())
            except BaseException:
                man_tmp.unlink(missing_ok=True)
                idx_tmp.unlink(missing_ok=True)
                for stmp, _ in shard_tmps:
                    stmp.unlink(missing_ok=True)
                raise

            check_no_checkpoint_overwrite(folder, shards_meta)
            for stmp, sp in shard_tmps:
                os.replace(stmp, sp)
            os.replace(idx_tmp, idx_path)
            _fsync_dir(folder)
            os.replace(man_tmp, manifest_path)
            _fsync_dir(folder)
            _maybe_inject_v2_config(folder, meta, snap)
            if not self._spool.closed:
                self._spool.close()
            if self.spool_path.exists():
                self.spool_path.unlink()
            self._phase = _WriterPhase.CLOSED
            man_len = len(man_bytes)
            total_all = man_len + sum(int(s["bytes"]) for s in shards_meta)
            return dict(
                path=str(manifest_path),
                file_bytes=man_len,
                total_bytes=total_all,
                shards=shards_meta,
                signature=sig,
                index_path=str(idx_path),
            )

        # Frozen FITQ 1.0 / legacy single-file .fitq path (100% byte-identical)
        if self.path.suffix != FILE_EXT:
            raise HxFormatError(f"output {self.path}: FITQ 1.0 file extension must be {FILE_EXT}")
        if self.shard_bytes > 0:
            raise HxFormatError(
                f"sharded output requires FITQ 2.x (container version 2; got snapshot {meta.get('snapshot', '0.1')!r})"
            )
        tmp = self.path.with_name(self.path.name + ".partial")
        text, H, total, offs, sig = _layout(self.entries, sizes, self.hashes, meta)
        check_no_checkpoint_overwrite(self.path)
        order = sorted((offs[n][p], so, nb) for n, loc in self.spool.items() for p, (so, nb) in loc.items())
        try:
            with open(tmp, "wb") as f:
                f.write(FORMAT_MAGIC + ver.to_bytes(4, "little") + H.to_bytes(8, "little"))
                f.write(text + b" " * (H - len(text)))
                pos = 0
                for off, so, nb in order:
                    if off > pos:
                        f.write(b"\0" * (off - pos))
                    self._spool.seek(so)
                    left = nb
                    while left:
                        chunk = self._spool.read(min(left, 1 << 26))
                        if not chunk:
                            raise HxFormatError(f"spool {self.spool_path} ended early")
                        f.write(chunk)
                        left -= len(chunk)
                    pos = off + nb
                f.flush()
                os.fsync(f.fileno())
            if tmp.stat().st_size != total:
                raise HxFormatError(f"{tmp}: wrote {tmp.stat().st_size} bytes, expected {total}")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        check_no_checkpoint_overwrite(self.path)
        os.replace(tmp, self.path)
        _fsync_dir(self.path.parent)
        if not self._spool.closed:
            self._spool.close()
        if self.spool_path.exists():
            self.spool_path.unlink()
        self._phase = _WriterPhase.CLOSED
        return dict(path=str(self.path), file_bytes=total, signature=sig)

    def abort(self):
        """Closes and removes the spool (idempotent; also after a failed close)."""
        if not self._spool.closed:
            self._spool.close()
        if self.spool_path.exists():
            self.spool_path.unlink()
        if self._phase == _WriterPhase.ADDING:
            self._phase = _WriterPhase.ABORTED


def _fsync_dir(d: Path) -> None:
    """Best-effort directory fsync on POSIX so atomic renames survive power loss."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        fd = os.open(str(d), os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def find_existing_checkpoint_files(out_path: Path | str) -> list[Path]:
    """Return any existing finished FITQ 1.0 or 2.0 checkpoint files under ``out_path``.

    Detects FITQ 1.0 (``.fitq``, ``*.fitq.shard``) and FITQ 2.0 (``fitq_manifest.json``, ``*.safetensors``,
    ``*.safetensors.index.json``), while ignoring unfinished ``.partial`` artifacts for legitimate crash-resume.
    """
    p = Path(out_path)
    clashes: list[Path] = []
    seen: set[Path] = set()

    def _add(cand: Path) -> None:
        if cand not in seen:
            seen.add(cand)
            clashes.append(cand)

    def _scan_dir(d: Path) -> None:
        if not d.is_dir():
            return
        for fixed in (d / WEIGHTS_NAME, d / MANIFEST_NAME):
            if fixed.exists():
                _add(fixed)
        for pat in ("*.fitq.shard", "*.safetensors", "*.safetensors.index.json"):
            for sp in sorted(d.glob(pat)):
                _add(sp)

    if p.suffix == FILE_EXT:
        if p.exists():
            _add(p)
        if p.parent.is_dir():
            pat = "*.fitq.shard" if p.name == WEIGHTS_NAME else f"{p.stem}.*.fitq.shard"
            for sp in sorted(p.parent.glob(pat)):
                _add(sp)
            if p.name == WEIGHTS_NAME:
                if (p.parent / MANIFEST_NAME).exists():
                    _add(p.parent / MANIFEST_NAME)
                for sp in sorted(p.parent.glob("*.safetensors")):
                    _add(sp)
        return clashes
    if p.name == MANIFEST_NAME:
        _scan_dir(p.parent)
        return clashes
    if p.exists() and not p.is_dir():
        _add(p)
        return clashes
    _scan_dir(p)
    return clashes


def format_checkpoint_overwrite_error(target: Path, clashes: list[Path]) -> str:
    """Actionable error message naming clashing checkpoint files and remedies."""
    names = [c.name for c in clashes]
    shown = ", ".join(names[:6]) + (f", ... (+{len(names) - 6} more)" if len(names) > 6 else "")
    where = target.parent if target.suffix in (FILE_EXT, ".json") else target
    return (
        f"{where}: refusing to overwrite existing checkpoint file(s): {shown}. "
        f"Pick a new --out path, or remove/move the existing file(s) before running."
    )


def check_no_checkpoint_overwrite(entry_path: Path, shards_meta: list[dict] | None = None) -> None:
    """Refuse overwriting any existing checkpoint entry, manifest, or shard file."""
    clashes = find_existing_checkpoint_files(entry_path)
    if shards_meta:
        seen = set(clashes)
        base_dir = entry_path.parent if entry_path.suffix in (FILE_EXT, ".json") else entry_path
        for sm in shards_meta:
            cand = base_dir / sm["file"]
            if cand.exists() and cand not in seen:
                seen.add(cand)
                clashes.append(cand)
    if clashes:
        raise HxFormatError(format_checkpoint_overwrite_error(entry_path, clashes))


def _check_no_shard_overwrite(entry_path: Path, shards_meta: list[dict]) -> None:
    """Backwards-compatible alias for :func:`check_no_checkpoint_overwrite`."""
    check_no_checkpoint_overwrite(entry_path, shards_meta)


def _parts_sha256(parts: dict) -> str:
    h = hashlib.sha256()
    for p in sorted(parts):
        h.update(memoryview(parts[p]))
    return h.hexdigest()


def _reuse_hit(reuse, rec, names: Names = NAMES_01):
    """(name, (entry, part sizes, sha256, REF offsets)) when --write-reuse's index holds this very record (and the
    reference file has this file's record names), else None."""
    if reuse is None or reuse.names != names:
        return None
    from fitq.convert.reuse import record_key
    name = rec.key if isinstance(rec, SignVector) else getattr(rec, "name", None)
    hit = reuse.hit(name, record_key(rec, reuse.wv)) if name is not None else None
    return None if hit is None else (name, hit)


class _DirectPhase(str, Enum):
    PLANNING = "planning"
    WRITING = "writing"
    FINISHED = "finished"
    ABORTED = "aborted"


class DirectWriter:
    """Writer for files too large to write twice (Flash-Next: ~200 GB on one hard disk): no spool. The caller passes
    the SAME records twice: plan(rec) for every record (encoded for sizes and sha256 only, nothing written), then
    begin(meta) lays out and writes the header into <path>.partial, then put(rec) for every record in any order (each
    part written once at its final offset; its bytes must hash as planned), then finish() checks that every planned
    record was put, sizes the file, re-reads its header and renames it to <path>. Same bytes as Writer for the same
    records and meta (one layout rule, _layout). A killed process leaves only <path>.partial (never <path>); a rerun
    starts it again. names: as Writer."""

    def __init__(self, path, names: Names = NAMES_01, *, reuse=None, verify_prepacked: bool = True,
                 shard_bytes: int = 0, split_shard_groups: bool = True):
        _check_little_endian()
        self.path = _validate_writer_path(Path(path))
        self.tmp = self.path.with_name(self.path.name + ".partial") if self.path.suffix in (FILE_EXT, ".json") else (self.path / (MANIFEST_NAME + ".partial"))
        self.entries: dict = {}
        self.sizes: dict = {}
        self.hashes: dict = {}
        self._f = None
        self.shard_bytes = int(shard_bytes)
        self.split_shard_groups = bool(split_shard_groups)
        self.shards_meta: list[dict] = []
        self.shard_map: dict[str, int] = {}
        self.shard_tmps: list[Path] = []
        self._shard_fs: list = []
        self._v2_mode: bool = False
        self._v2_folder: Path | None = None
        self._v2_manifest_path: Path | None = None
        self._v2_plan: dict | None = None
        self._v2_meta: dict | None = None
        self._v2_snap: str = "2.0-dev"
        self._phase = _DirectPhase.PLANNING
        self._put: set = set()
        self.names = names
        self.verify_prepacked = bool(verify_prepacked)
        from fitq.convert.reuse import load as reuse_load   # --write-reuse INDEX (fitq.convert.reuse): None = encode every record
        self.reuse_path = None if reuse is None else str(reuse)
        self.reuse = reuse_load(reuse)

    def _require(self, expected: _DirectPhase, op: str) -> None:
        if self._phase != expected:
            raise HxFormatError(f"DirectWriter.{op}() in phase {self._phase.value!r} (expected {expected.value!r})")

    def plan(self, rec) -> str:
        self._require(_DirectPhase.PLANNING, "plan")
        if isinstance(rec, PrepackedRecord):
            sizes = _check_prepacked_meta(rec, self.names)
            return self.plan_planned(rec.name, dict(rec.entry), sizes, rec.sha256)
        hit = _reuse_hit(self.reuse, rec, self.names)
        if hit is not None:
            return self.plan_planned(hit[0], *hit[1][:3])
        name, e, parts = encode_record(rec, self.names)
        return self.plan_planned(name, e, {p: parts[p].nbytes for p in parts}, _parts_sha256(parts))

    def plan_planned(self, name: str, e: dict, sizes: dict, sha: str) -> str:
        """plan() of a record encoded elsewhere (WritePool): its entry, part sizes and sha256; plan()'s checks."""
        if self._phase != _DirectPhase.PLANNING:
            raise HxFormatError(f"{name}: plan() in phase {self._phase.value!r} (expected 'planning')")
        if name in self.entries:
            raise HxFormatError(f"tensor {name!r} added twice")
        self.entries[name] = e
        self.sizes[name] = dict(sizes)
        self.hashes[name] = sha
        return name

    def _check_put(self, name: str):
        self._require(_DirectPhase.WRITING, "put")
        if name not in self.entries or name in self._put:
            raise HxFormatError(f"tensor {name!r} {'not planned' if name not in self.entries else 'put twice'}")

    def begin(self, meta: dict) -> dict:
        """Lays out the FITQ 1.0 ``.fitq`` file or FITQ 2.0 safetensors shards and writes header prefixes."""
        self._require(_DirectPhase.PLANNING, "begin")
        _close_checks(self.entries, meta, str(self.path), self.names)
        ver = container_version_for_snapshot(meta.get("snapshot"))
        if ver >= FORMAT_VERSION_20:
            folder, manifest_path, stem = _v2_target_paths(self.path)
            snap = str(meta.get("snapshot", "2.0-dev"))
            plan = plan_safetensors_shards(
                self.entries,
                self.sizes,
                shard_bytes=self.shard_bytes,
                stem=stem,
                split_groups=self.split_shard_groups,
                snapshot=snap,
                manifest_name=MANIFEST_NAME,
            )
            check_no_checkpoint_overwrite(folder, plan["shards_meta"])
            folder.mkdir(parents=True, exist_ok=True)
            self._v2_mode = True
            self._v2_folder = folder
            self._v2_manifest_path = manifest_path
            self._v2_plan = plan
            self._v2_meta = dict(meta)
            self._v2_snap = snap
            self.tmp = folder / (MANIFEST_NAME + ".partial")
            self.shards_meta = plan["shards_meta"]
            self.shard_map = plan["shard_map"]
            self.offs = plan["offs"]
            self.base = 0
            self.total = 0
            self.signature = ""
            self.shard_tmps = [folder / (s["file"] + ".partial") for s in self.shards_meta]
            try:
                self._shard_fs = []
                for tp, sm, lay in zip(self.shard_tmps, self.shards_meta, plan["shard_layouts"]):
                    sf = open(tp, "wb")
                    self._shard_fs.append(sf)
                    sf.write(lay["header_prefix"])
                    sf.truncate(sm["bytes"])
                    sf.flush()
            except BaseException:
                for sf in self._shard_fs:
                    if not sf.closed:
                        sf.close()
                self._shard_fs = []
                raise
            self._phase = _DirectPhase.WRITING
            tot_b = sum(int(s["bytes"]) for s in self.shards_meta)
            return dict(file_bytes=0, total_bytes=tot_b, shards=self.shards_meta, signature=None)

        # Frozen FITQ 1.0 / legacy single-file .fitq path
        if self.path.suffix != FILE_EXT:
            raise HxFormatError(f"output {self.path}: FITQ 1.0 file extension must be {FILE_EXT}")
        if self.shard_bytes > 0:
            raise HxFormatError(
                f"sharded output requires FITQ 2.x (container version 2; got snapshot {meta.get('snapshot', '0.1')!r})"
            )
        text, H, self.total, self.offs, self.signature = _layout(self.entries, self.sizes, self.hashes, meta)
        self.base = PREFIX_BYTES + H
        self.shards_meta, self.shard_map, self.shard_tmps = [], {}, []
        check_no_checkpoint_overwrite(self.path, self.shards_meta)
        self.header = FORMAT_MAGIC + ver.to_bytes(4, "little") + H.to_bytes(8, "little") + text \
            + b" " * (H - len(text))
        self._f = open(self.tmp, "wb")   # truncates a killed run's .partial
        try:
            self._f.write(self.header)
        except BaseException:
            self._f.close()
            self._f = None
            raise
        self._phase = _DirectPhase.WRITING
        return dict(file_bytes=self.total, signature=self.signature)

    def _dst_for(self, name: str):
        if self.shards_meta:
            return self._shard_fs[self.shard_map[name]], 0
        return self._f, self.base

    def put(self, rec) -> str:
        self._require(_DirectPhase.WRITING, "put")
        if isinstance(rec, PrepackedRecord):
            sizes = _check_prepacked_meta(rec, self.names)
            name = rec.name
            self._check_put(name)
            if rec.entry != self.entries[name] or sizes != self.sizes[name] or rec.sha256 != self.hashes[name]:
                raise HxFormatError(f"{name}: prepacked record differs from its planned entry / part sizes / sha256")
            f_dst, base_dst = self._dst_for(name)
            h = hashlib.sha256() if self.verify_prepacked else None
            for p in sorted(rec.parts):
                b = _part_view(rec.parts[p])
                if h is not None:
                    h.update(b)
                f_dst.seek(base_dst + self.offs[name][p])
                f_dst.write(b)
            if h is not None and h.hexdigest() != self.hashes[name]:
                raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
            self._put.add(name)
            return name
        hit = _reuse_hit(self.reuse, rec, self.names)
        if hit is not None:
            name, (e, sizes, sha, _) = hit
            self._check_put(name)
            if e != self.entries[name] or sizes != self.sizes[name] or sha != self.hashes[name]:
                raise HxFormatError(f"{name}: reused record differs from its planned entry / part sizes / sha256")
            f_dst, base_dst = self._dst_for(name)
            f_dst.flush()
            self.reuse.copy(name, f_dst.fileno(), base_dst, self.offs[name], sha)
            self._put.add(name)
            return name
        name, e, parts = encode_record(rec, self.names)
        self._check_put(name)
        if e != self.entries[name] or {p: parts[p].nbytes for p in parts} != self.sizes[name]:
            raise HxFormatError(f"{name}: record differs from its planned entry / part sizes")
        f_dst, base_dst = self._dst_for(name)
        h = hashlib.sha256()
        for p in sorted(parts):
            b = memoryview(parts[p])
            h.update(b)
            f_dst.seek(base_dst + self.offs[name][p])
            f_dst.write(b)
        if h.hexdigest() != self.hashes[name]:
            raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
        self._put.add(name)
        return name

    def put_done(self, name: str) -> str:
        """put() of a record written elsewhere (WritePool: its parts checked and written by a pool process)."""
        self._check_put(name)
        self._put.add(name)
        return name

    def finish(self) -> dict:
        """Every planned record put -> files sized, synced, verified, renamed atomically."""
        self._require(_DirectPhase.WRITING, "finish")
        missing = sorted(set(self.entries) - self._put)
        if missing:
            raise HxFormatError(f"{len(missing)} planned tensor(s) never put, e.g. {missing[:3]}")
        if self._v2_mode:
            assert self._v2_folder is not None and self._v2_manifest_path is not None
            assert self._v2_plan is not None and self._v2_meta is not None
            folder = self._v2_folder
            manifest_path = self._v2_manifest_path
            plan = self._v2_plan
            snap = self._v2_snap
            for sf, sm, stmp in zip(self._shard_fs, self.shards_meta, self.shard_tmps):
                sf.truncate(sm["bytes"])
                sf.flush()
                os.fsync(sf.fileno())
                sf.close()
                if stmp.stat().st_size != sm["bytes"]:
                    self._phase = _DirectPhase.ABORTED
                    raise HxFormatError(f"{stmp}: {stmp.stat().st_size} bytes, expected {sm['bytes']}")
            self._shard_fs = []
            # Compute whole-shard SHA-256s in parallel across shards
            if len(self.shard_tmps) > 1:
                from concurrent.futures import ThreadPoolExecutor
                nw = min(8, os.cpu_count() or 1, len(self.shard_tmps))
                with ThreadPoolExecutor(max_workers=nw) as ex:
                    shard_shas = list(ex.map(_file_sha256_streaming, self.shard_tmps))
            else:
                shard_shas = [_file_sha256_streaming(p) for p in self.shard_tmps]
            for sm, digest in zip(self.shards_meta, shard_shas):
                sm["sha256"] = digest

            tensors_v2: dict[str, dict] = {}
            for n in sorted(self.entries):
                e = _strip_v2_entry(self.entries[n])
                e["shard"] = self.shard_map[n]
                e["parts"] = safetensors_part_map_for_entry(n, e, snapshot=snap)
                tensors_v2[n] = e
            m = dict(self._v2_meta)
            m["shards"] = self.shards_meta
            m["tensor_sha256"] = {n: self.hashes[n] for n in sorted(self.hashes)}
            man_bytes = header10_text(m, tensors_v2, version=FORMAT_VERSION_20)
            self.signature = json.loads(man_bytes)["meta"]["signature"]
            self.total = len(man_bytes)

            idx_path = folder / plan["index_name"]
            idx_tmp = folder / (plan["index_name"] + ".partial")
            man_tmp = self.tmp
            try:
                with open(idx_tmp, "wb") as f_idx:
                    f_idx.write(plan["index_bytes"])
                    f_idx.flush()
                    os.fsync(f_idx.fileno())
                with open(man_tmp, "wb") as f_man:
                    f_man.write(man_bytes)
                    f_man.flush()
                    os.fsync(f_man.fileno())
            except BaseException:
                idx_tmp.unlink(missing_ok=True)
                man_tmp.unlink(missing_ok=True)
                raise

            check_no_checkpoint_overwrite(folder, self.shards_meta)
            for stmp, sm in zip(self.shard_tmps, self.shards_meta):
                os.replace(stmp, folder / sm["file"])
            os.replace(idx_tmp, idx_path)
            _fsync_dir(folder)
            os.replace(man_tmp, manifest_path)
            _fsync_dir(folder)
            _maybe_inject_v2_config(folder, self._v2_meta, snap)
            self._phase = _DirectPhase.FINISHED
            tot_all = self.total + sum(int(s["bytes"]) for s in self.shards_meta)
            return dict(
                path=str(manifest_path),
                file_bytes=self.total,
                total_bytes=tot_all,
                shards=self.shards_meta,
                signature=self.signature,
                index_path=str(idx_path),
            )

        # Frozen FITQ 1.0 finish
        self._f.truncate(self.total)   # the alignment gaps and the tail read as zero bytes
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        self._f = None
        if self.tmp.stat().st_size != self.total:
            self._phase = _DirectPhase.ABORTED
            raise HxFormatError(f"{self.tmp}: {self.tmp.stat().st_size} bytes, expected {self.total}")
        with open(self.tmp, "rb") as f:
            if f.read(len(self.header)) != self.header:
                self._phase = _DirectPhase.ABORTED
                raise HxFormatError(f"{self.tmp}: header bytes differ from the laid-out header")
        check_no_checkpoint_overwrite(self.path, self.shards_meta)
        os.replace(self.tmp, self.path)
        _fsync_dir(self.path.parent)
        self._phase = _DirectPhase.FINISHED
        return dict(path=str(self.path), file_bytes=self.total, signature=self.signature)

    def abort(self):
        """Closes all open handles (idempotent); .partial files stay (never mistaken for the model)."""
        if self._f is not None and not self._f.closed:
            self._f.close()
        self._f = None
        for sf in self._shard_fs:
            if not sf.closed:
                sf.close()
        self._shard_fs = []
        if self._phase in (_DirectPhase.PLANNING, _DirectPhase.WRITING):
            self._phase = _DirectPhase.ABORTED


# ------------------------------------------------------------------------------------------------ pooled write
def load_source(path) -> list:
    """The records of a work-directory file: a layer / MTP file ({'records': [...], ...}) or a table part (one
    record)."""
    d = torch.load(path, weights_only=False)
    return d["records"] if isinstance(d, dict) else [d]


def _try_plan_sidecar(path, names: Names) -> tuple[list, list] | None:
    """Read metadata-only ``<path>.plan.json`` when present and fresh (exact ``st_size`` + ``st_mtime_ns`` + ``names``).
    Returns ``([(name, entry, sizes, sha256)], [record_name])`` without touching payload bytes, or ``None`` if absent/stale."""
    sc_p = plan_sidecar_path(path)
    if not sc_p.is_file():
        return None
    try:
        sc = json.loads(sc_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise HxFormatError(f"{sc_p}: unreadable plan sidecar: {e}") from None
    if not isinstance(sc, dict) or sc.get("format") != PLAN_SIDECAR_FORMAT:
        raise HxFormatError(f"{sc_p}: unexpected plan sidecar format {sc.get('format') if isinstance(sc, dict) else None!r}")
    if sc.get("names") != names.meta():
        return None
    src = Path(path)
    if not src.is_file():
        return None
    st = src.stat()
    if int(st.st_size) != sc.get("source_size") or int(st.st_mtime_ns) != sc.get("source_mtime_ns"):
        return None
    recs = sc.get("records")
    if not isinstance(recs, list):
        raise HxFormatError(f"{sc_p}: plan sidecar missing records list")
    out, attr = [], []
    for r in recs:
        if not isinstance(r, dict):
            raise HxFormatError(f"{sc_p}: malformed record entry in plan sidecar")
        name, e, sizes, sha = r.get("name"), r.get("entry"), r.get("sizes"), r.get("sha256")
        if not isinstance(name, str) or not isinstance(e, dict) or not isinstance(sizes, dict):
            raise HxFormatError(f"{sc_p}: malformed record metadata for {name!r}")
        if not isinstance(sha, str) or not _HEX64_RE.match(sha):
            raise HxFormatError(f"{sc_p}: invalid sha256 for {name!r}: {sha!r}")
        if part_sizes(e) != sizes:
            raise HxFormatError(f"{sc_p}: {name}: part sizes {sizes} != format-rule sizes {part_sizes(e)}")
        out.append((name, e, sizes, sha))
        attr.append(r.get("record_name"))
    return out, attr


def _plan_source(path, tm: dict, names: Names, reuse=None) -> tuple[list, list]:
    """([(name, entry, part sizes, sha256)] of a file source's records in file order, [record .name attributes]).
    tm['load'] = seconds of the load. Uses metadata-only ``<path>.plan.json`` when present and fresh (0 payload
    reads, 0 bit-packing, 0 SHA-256), or ``PrepackedRecord`` metadata directly (0 bit-packing, 0 SHA-256)."""
    if reuse is None:
        t0 = time.time()
        sc = _try_plan_sidecar(path, names)
        if sc is not None:
            tm["load"] = time.time() - t0
            tm["plan_meta_only"] = True
            return sc
    from fitq.convert.reuse import load as reuse_load
    ri = reuse_load(reuse)
    t0 = time.time()
    recs = load_source(path)
    tm["load"] = time.time() - t0
    out, attr = [], []
    for rec in recs:
        if isinstance(rec, PrepackedRecord):
            sizes = _check_prepacked_meta(rec, names)
            out.append((rec.name, dict(rec.entry), sizes, rec.sha256))
            attr.append(rec.record_name)
            tm["prepacked"] = tm.get("prepacked", 0) + 1
            continue
        hit = _reuse_hit(ri, rec, names)
        if hit is not None:
            out.append((hit[0], *hit[1][:3]))
            tm["reused"] = tm.get("reused", 0) + 1
        else:
            name, e, parts = encode_record(rec, names)
            out.append((name, e, {p: parts[p].nbytes for p in parts}, _parts_sha256(parts)))
        attr.append(getattr(rec, "name", None))
    return out, attr


def _pwrite_all(fd: int, b: memoryview, off: int):
    while len(b):
        n = os.pwrite(fd, b, off)
        b, off = b[n:], off + n


def _unlink_source_with_sidecars(path) -> None:
    """Remove a finished work-directory source file and its metadata sidecars if present."""
    src = Path(path)
    for p in (src, plan_sidecar_path(src), Path(str(src) + ".meta.json")):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _put_source(path, tmp: str | list[str], base: int, planned: dict, tm: dict, names: Names, reuse=None,
                verify_prepacked: bool = True, delete_after: bool = False) -> list:
    """DirectWriter.put() of a file source's records on this process's own handle(s) of <path>.partial (or shard
    .partial files when ``tmp`` is a list of shard paths and each planned tuple ends with shard index)."""
    from fitq.convert.reuse import load as reuse_load
    ri = reuse_load(reuse)
    done = set()
    t0 = time.time()
    recs = load_source(path)
    tm["load"] = time.time() - t0
    sharded = isinstance(tmp, list)
    open_fs: dict[str, Any] = {}

    def _fd_for(shard_idx: int | None) -> int:
        p_key = tmp[int(shard_idx)] if sharded else tmp
        f_obj = open_fs.get(p_key)
        if f_obj is None:
            f_obj = open(p_key, "r+b")
            open_fs[p_key] = f_obj
        return f_obj.fileno()

    try:
        for rec in recs:
            if isinstance(rec, PrepackedRecord):
                sizes = _check_prepacked_meta(rec, names)
                name = rec.name
                if name not in planned or name in done:
                    raise HxFormatError(
                        f"tensor {name!r} {'not planned in this source' if name not in planned else 'put twice'}"
                    )
                p_ent = planned[name]
                pe, ps, sha, offs = p_ent[:4]
                s_idx = p_ent[4] if len(p_ent) > 4 else None
                if rec.entry != pe or sizes != ps or rec.sha256 != sha:
                    raise HxFormatError(f"{name}: prepacked record differs from its planned entry / part sizes / sha256")
                fd = _fd_for(s_idx)
                h = hashlib.sha256() if verify_prepacked else None
                for p in sorted(rec.parts):
                    b = _part_view(rec.parts[p])
                    if h is not None:
                        h.update(b)
                    _pwrite_all(fd, b, base + offs[p])
                if h is not None and h.hexdigest() != sha:
                    raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
                tm["prepacked"] = tm.get("prepacked", 0) + 1
                done.add(name)
                continue
            hit = _reuse_hit(ri, rec, names)
            name = hit[0] if hit is not None else None
            if hit is None:
                name, e, parts = encode_record(rec, names)
            if name not in planned or name in done:
                raise HxFormatError(f"tensor {name!r} {'not planned in this source' if name not in planned else 'put twice'}")
            p_ent = planned[name]
            pe, ps, sha, offs = p_ent[:4]
            s_idx = p_ent[4] if len(p_ent) > 4 else None
            fd = _fd_for(s_idx)
            if hit is not None:
                if hit[1][:3] != (pe, ps, sha):
                    raise HxFormatError(f"{name}: reused record differs from its planned entry / part sizes / sha256")
                ri.copy(name, fd, base, offs, sha)
                tm["reused"] = tm.get("reused", 0) + 1
                done.add(name)
                continue
            if e != pe or {p: parts[p].nbytes for p in parts} != ps:
                raise HxFormatError(f"{name}: record differs from its planned entry / part sizes")
            h = hashlib.sha256()
            for p in sorted(parts):
                b = memoryview(parts[p]).cast("B")
                h.update(b)
                _pwrite_all(fd, b, base + offs[p])
            if h.hexdigest() != sha:
                raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
            done.add(name)
    finally:
        for f_obj in open_fs.values():
            f_obj.close()
    missing = sorted(set(planned) - done)
    if missing:
        raise HxFormatError(f"{len(missing)} planned tensor(s) not in the source at put, e.g. {missing[:3]}")
    if delete_after:
        _unlink_source_with_sidecars(path)
    return sorted(done)


# what encode_record runs threaded: the torch elementwise / reduction ops of check_and_pack_rings (states_from_symbols:
# roll, or, compare, any; symbols_to_words: shift, and, sum; the int32 -> int64 widening) and _as_bytes' copies, i.e.
# ATen's intra-op pool (OpenMP). numpy (astype, packbits), hashlib and torch.load run on one thread. The OpenMP
# runtime reads its thread count when it starts (at the torch import of a spawned process, before any initializer),
# so a pool process gets these variables set to its thread count in its environment at spawn time.
_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")


@contextlib.contextmanager
def _thread_env(threads: int):
    """os.environ's thread-count variables = threads while processes are spawned; the parent's restored after."""
    old = {k: os.environ.get(k) for k in _THREAD_ENV}
    os.environ.update({k: str(threads) for k in _THREAD_ENV})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _os_threads() -> int | None:
    """OS threads of this process (Linux /proc; None elsewhere)."""
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return None


def _codes_snapshot() -> str:
    from fitq.format.codes import SNAPSHOT
    return SNAPSHOT


_POOL: dict = {}   # a pool process's shared claim/throttle state (set by _pool_init)


def _default_write_pool_max_resident_bytes() -> int:
    """Resolve the default resident-byte cap for WritePool from env override or 45% of available host RAM."""
    raw = os.environ.get("FITQ_WRITE_POOL_MAX_RESIDENT_BYTES")
    if raw is not None and raw.strip() != "":
        try:
            val = int(raw.strip())
        except ValueError as e:
            raise HxFormatError(f"WritePool: invalid FITQ_WRITE_POOL_MAX_RESIDENT_BYTES={raw!r}") from e
        if val < 0:
            raise HxFormatError(f"WritePool: FITQ_WRITE_POOL_MAX_RESIDENT_BYTES must be >= 0, got {val}")
        return val
    try:
        from fitq.convert.runner import available_host_ram_bytes
        avail = int(available_host_ram_bytes())
    except Exception:
        return 0
    return max(256 << 20, int(avail * 0.45)) if avail > 0 else 0


def _source_resident_bytes(sources: list[str], job: str) -> list[int]:
    """Estimate in-memory resident bytes per source file for ``plan`` (sidecar-aware) or ``put``."""
    out: list[int] = []
    for s in sources:
        p = Path(s)
        if job == "plan":
            sc = plan_sidecar_path(p)
            if sc.is_file():
                try:
                    out.append(max(1, int(sc.stat().st_size)))
                    continue
                except OSError:
                    pass
        try:
            out.append(max(0, int(p.stat().st_size)))
        except OSError:
            out.append(0)
    return out


def _pool_init(
    counter,
    stop,
    threads: int,
    snapshot: str = "2.0-dev",
    res_cond=None,
    res_bytes=None,
    res_active=None,
    peak_res_bytes=None,
    max_resident_bytes: int = 0,
):
    from fitq.format.codes import set_snapshot
    set_snapshot(snapshot)   # the parent's FITQ snapshot (spawned worker inherits it explicitly): its records' codes
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:   # already set / inter-op work started (encode_record does not use the inter-op pool)
        pass
    _POOL.update(
        counter=counter,
        stop=stop,
        res_cond=res_cond,
        res_bytes=res_bytes,
        res_active=res_active,
        peak_res_bytes=peak_res_bytes,
        max_resident_bytes=int(max_resident_bytes),
    )


def _drain(
    job: str,
    sources: list,
    arg,
    counter=None,
    stop=None,
    source_bytes: list[int] | None = None,
    res_state: tuple | None = None,
) -> dict:
    """Claims file sources (shared counter + resident-byte throttle) until none is left or another process failed;
    {'res': {source index: result}, 'stats': [per source: pid, wall / cpu / load seconds, torch and OS threads]}.
    Runs in every pool process and in the main process."""
    counter = counter if counter is not None else _POOL["counter"]
    stop = stop if stop is not None else _POOL["stop"]
    if res_state is not None:
        res_cond, res_bytes, res_active, peak_res_bytes, max_res = res_state
    else:
        res_cond = _POOL.get("res_cond")
        res_bytes = _POOL.get("res_bytes")
        res_active = _POOL.get("res_active")
        peak_res_bytes = _POOL.get("peak_res_bytes")
        max_res = int(_POOL.get("max_resident_bytes", 0))
    out, stats = {}, []
    while True:
        need = 0
        if res_cond is not None:
            with res_cond:
                while True:
                    if stop.value or counter.value >= len(sources):
                        return {"res": out, "stats": stats}
                    i = int(counter.value)
                    need = int(source_bytes[i]) if (source_bytes is not None and i < len(source_bytes)) else 0
                    # Deadlock-free invariant: always allow at least 1 active worker even if a single file > cap
                    if max_res <= 0 or res_active.value == 0 or (res_bytes.value + need) <= max_res:
                        counter.value = i + 1
                        res_active.value += 1
                        res_bytes.value += need
                        if res_bytes.value > peak_res_bytes.value:
                            peak_res_bytes.value = res_bytes.value
                        break
                    res_cond.wait(timeout=0.5)
        else:
            with counter.get_lock():
                if stop.value or counter.value >= len(sources):
                    return {"res": out, "stats": stats}
                i = int(counter.value)
                counter.value = i + 1
        tm: dict = {}
        t0, c0 = time.time(), time.process_time()
        try:
            out[i] = (
                _plan_source(sources[i], tm, arg[0], arg[1])
                if job == "plan"
                else _put_source(
                    sources[i], *arg[:2], arg[2][i], tm, arg[3], arg[4],
                    verify_prepacked=(arg[5] if len(arg) > 5 else True),
                    delete_after=(i in arg[6] if len(arg) > 6 else False),
                )
            )
        except BaseException as e:
            if res_cond is not None:
                with res_cond:
                    stop.value = 1
                    res_cond.notify_all()
            else:
                stop.value = 1
            raise HxFormatError(f"write pool ({job}, pid {os.getpid()}): {sources[i]}: {type(e).__name__}: {e}") \
                from None
        finally:
            if res_cond is not None:
                with res_cond:
                    res_active.value = max(0, int(res_active.value) - 1)
                    res_bytes.value = max(0, int(res_bytes.value) - need)
                    res_cond.notify_all()
        stats.append(dict(source=i, pid=os.getpid(), wall=time.time() - t0, cpu=time.process_time() - c0,
                          load=tm.get("load"), reused=tm.get("reused", 0), prepacked=tm.get("prepacked", 0),
                          meta_only=bool(tm.get("plan_meta_only", False)), torch_threads=torch.get_num_threads(),
                          os_threads=_os_threads(), omp=os.environ.get("OMP_NUM_THREADS")))


class _PoolPhase(str, Enum):
    INIT = "init"
    PLANNED = "planned"
    PUT_DONE = "put_done"
    CLOSED = "closed"


class WritePool:
    """DirectWriter's two passes over N processes (convert --write-procs N > 1) with T threads each (--write-threads);
    the same file as the serial passes. procs 1: no pool process (this process takes every file source; tests).
    Records come from FILE SOURCES (work-directory files: layer / MTP files, table parts), each loaded, encoded and
    put by one process (procs - 1 pool processes and this one claim them in turn, throttled by both ``procs`` and
    ``max_resident_bytes`` so giant models never spike host RAM), and the MAIN SOURCE: main(names), records of this
    process (planned and put through the DirectWriter); names() -> the set of the file sources' record .name attributes
    (this process first works off the remaining file sources), so main records may depend on them. main must give the
    same records on both passes. Pool processes are spawned with OMP / MKL / OPENBLAS_NUM_THREADS = threads in their
    environment (the parent's restored), then torch.set_num_threads(threads), torch.set_num_interop_threads(1); this
    process runs torch.set_num_threads(threads) during plan() / put(): procs x threads threads in all. stats[job]: per
    source, which process, wall / cpu / load seconds, threads. Every planned tuple goes through
    DirectWriter.plan_planned (plan()'s duplicate checks), every put name through put_done; begin() and finish() are
    the caller's, unchanged. A failed process stops the others and raises HxFormatError with its message (the .partial
    stays, never <path>)."""

    def __init__(self, w: DirectWriter, sources: list, procs: int, threads: int = 1, *, max_resident_bytes: int | None = None):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        if procs < 1 or threads < 1:
            raise HxFormatError(f"WritePool: procs {procs}, threads {threads}: each at least 1")
        if max_resident_bytes is None:
            cap_b = _default_write_pool_max_resident_bytes()
        else:
            cap_b = int(max_resident_bytes)
            if cap_b < 0:
                raise HxFormatError(f"WritePool: max_resident_bytes must be >= 0, got {cap_b}")
        self.w, self.sources, self.threads = w, [str(s) for s in sources], threads
        self.max_resident_bytes = cap_b
        ctx = mp.get_context("spawn")
        self.counter, self.stop = ctx.Value("q", 0), ctx.Value("b", 0)
        self.res_cond = ctx.Condition(ctx.Lock())
        self.res_bytes = ctx.Value("q", 0, lock=False)
        self.res_active = ctx.Value("q", 0, lock=False)
        self.peak_res_bytes = ctx.Value("q", 0, lock=False)
        self.nw = min(procs - 1, len(self.sources))
        with _thread_env(threads):
            self.ex = (ProcessPoolExecutor(
                self.nw,
                mp_context=ctx,
                initializer=_pool_init,
                initargs=(
                    self.counter, self.stop, threads, _codes_snapshot(),
                    self.res_cond, self.res_bytes, self.res_active, self.peak_res_bytes, self.max_resident_bytes,
                ),
            ) if self.nw else None)
        self.names: set | None = None    # the file sources' record .name attributes (after plan)
        self.src: dict = {}              # source index -> its record names (after plan)
        self.futs: list = []             # the pool processes' _drain futures of the running pass
        self.stats: dict = {}            # 'plan' / 'put' -> [per-source stats of _drain]
        self.peak_resident: dict[str, int] = {}
        self._phase = _PoolPhase.INIT

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        self.close(abort=et is not None)

    def close(self, abort: bool = False):
        self._phase = _PoolPhase.CLOSED
        if self.ex is None:
            return
        if abort:
            with self.res_cond:
                self.stop.value = 1
                self.res_cond.notify_all()
            for p in list((getattr(self.ex, "_processes", None) or {}).values()):
                p.terminate()
        self.ex.shutdown(wait=True, cancel_futures=True)
        self.ex = None

    def _run(self, job: str, main, arg):
        """Starts the pool on the file sources, runs main(names) here, joins; {source index: result}."""
        from concurrent.futures import FIRST_EXCEPTION, wait
        from concurrent.futures.process import BrokenProcessPool
        with self.res_cond:
            self.counter.value = 0
            self.stop.value = 0
            self.res_bytes.value = 0
            self.res_active.value = 0
            self.peak_res_bytes.value = 0
        src_bytes = _source_resident_bytes(self.sources, job)
        main_res_state = (self.res_cond, self.res_bytes, self.res_active, self.peak_res_bytes, self.max_resident_bytes)
        with _thread_env(self.threads):   # the executor spawns its processes on submit
            futs = self.futs = ([self.ex.submit(_drain, job, self.sources, arg, None, None, src_bytes) for _ in range(self.nw)]
                                if self.ex else [])
        res: dict = {}

        def names():
            if "joined" not in res:
                mine = _drain(job, self.sources, arg, self.counter, self.stop, src_bytes, main_res_state)
                wait(futs, return_when=FIRST_EXCEPTION)
                for f in futs:
                    if f.done() and f.exception() is not None:
                        with self.res_cond:
                            self.stop.value = 1
                            self.res_cond.notify_all()
                        e = f.exception()
                        if isinstance(e, BrokenProcessPool):
                            raise HxFormatError(f"write pool ({job}): a pool process died (killed / out of memory?): "
                                                f"{e}") from None
                        raise e
                for f in futs:
                    got = f.result()
                    mine["res"].update(got["res"])
                    mine["stats"] += got["stats"]
                if sorted(mine["res"]) != list(range(len(self.sources))):
                    raise HxFormatError(f"write pool ({job}): sources "
                                        f"{sorted(set(range(len(self.sources))) - set(mine['res']))} not done")
                res["joined"] = mine["res"]
                self.stats[job] = sorted(mine["stats"], key=lambda s: s["source"])
                self.peak_resident[job] = int(self.peak_res_bytes.value)
            return self.names if job == "put" else {n for i in res["joined"] for n in res["joined"][i][1]}

        old = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            for r in main(names):
                (self.w.plan if job == "plan" else self.w.put)(r)
            names()
        except BaseException:
            with self.res_cond:
                self.stop.value = 1
                self.res_cond.notify_all()
            raise
        finally:
            torch.set_num_threads(old)
        return res["joined"]

    def plan(self, main) -> int:
        """Pass 1: every record planned into the DirectWriter (before its begin()); returns the record count."""
        if self._phase != _PoolPhase.INIT:
            raise HxFormatError(f"WritePool.plan() in phase {self._phase.value!r} (expected 'init')")
        got = self._run("plan", main, (self.w.names, self.w.reuse_path))
        for i in range(len(self.sources)):
            self.src[i] = [self.w.plan_planned(*t) for t in got[i][0]]
        self.names = {n for i in got for n in got[i][1]}
        self._phase = _PoolPhase.PLANNED
        return len(self.w.entries)

    def put(self, main, *, delete_sources=False):
        """Pass 2 (after the DirectWriter's begin(), before its finish()): every record written at its offset.
        When ``delete_sources`` is True or a collection of source paths, each matching source file (and its
        metadata sidecars) is removed immediately after its payload bytes have been written and verified."""
        if self._phase != _PoolPhase.PLANNED:
            raise HxFormatError(f"WritePool.put() in phase {self._phase.value!r} (expected 'planned')")
        w = self.w
        if self.names is None or w._phase != _DirectPhase.WRITING:
            raise HxFormatError("WritePool.put() before plan() and the DirectWriter's begin()")
        if w._f is not None:
            w._f.flush()
        for sf in w._shard_fs:
            sf.flush()
        if w.shards_meta:
            plans = {
                i: {n: (w.entries[n], w.sizes[n], w.hashes[n], w.offs[n], w.shard_map[n]) for n in self.src[i]}
                for i in self.src
            }
            dst_arg: str | list[str] = [str(p) for p in w.shard_tmps]
        else:
            plans = {i: {n: (w.entries[n], w.sizes[n], w.hashes[n], w.offs[n]) for n in self.src[i]} for i in self.src}
            dst_arg = str(w.tmp)
        if delete_sources is True:
            del_indices: frozenset[int] = frozenset(range(len(self.sources)))
        elif delete_sources:
            del_paths = {str(Path(p).resolve()) for p in delete_sources}
            del_indices = frozenset(
                i for i, s in enumerate(self.sources) if str(Path(s).resolve()) in del_paths
            )
        else:
            del_indices = frozenset()
        got = self._run(
            "put", main, (dst_arg, w.base, plans, w.names, w.reuse_path, w.verify_prepacked, del_indices)
        )
        for i in range(len(self.sources)):
            if sorted(got[i]) != sorted(self.src[i]):
                raise HxFormatError(f"write pool: {self.sources[i]}: put {len(got[i])} records, planned "
                                    f"{len(self.src[i])}")
            for n in got[i]:
                w.put_done(n)
        self._phase = _PoolPhase.PUT_DONE

    def summary(self, job: str) -> str:
        """One line of a pass's stats per process: sources, wall, cpu / wall (threads actually busy), load seconds,
        torch and OS threads."""
        per: dict = {}
        for s in self.stats.get(job, []):
            p = per.setdefault(s["pid"], dict(n=0, wall=0.0, cpu=0.0, load=0.0, tt=s["torch_threads"],
                                              ot=s["os_threads"], omp=s["omp"]))
            p["n"] += 1
            p["wall"] += s["wall"]
            p["cpu"] += s["cpu"]
            p["load"] += s["load"] or 0.0
        return f"{job}: " + "; ".join(
            f"pid {pid}{' (main)' if pid == os.getpid() else ''}: {p['n']} sources {p['wall']:.0f}s cpu/wall "
            f"{p['cpu'] / max(p['wall'], 1e-9):.2f} load {p['load']:.0f}s torch_threads {p['tt']} os_threads {p['ot']} "
            f"OMP_NUM_THREADS {p['omp']}"
            for pid, p in sorted(per.items()))


def write(path, records: list, meta: dict, spool_dir=None, *, shard_bytes: int = 0, split_shard_groups: bool = True) -> dict:
    """Convenience wrapper: Writer(path, spool_dir or the output directory, the names of meta), add every record,
    close(meta)."""
    w = Writer(
        path,
        spool_dir if spool_dir is not None else Path(path).resolve().parent,
        Names.of_meta(meta),
        shard_bytes=shard_bytes,
        split_shard_groups=split_shard_groups,
    )
    try:
        for r in records:
            w.add(r)
        return w.close(meta)
    finally:
        w.abort()


FitqWriter = DirectWriter
