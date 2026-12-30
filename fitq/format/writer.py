# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 safetensors container encoders and writers (``Writer``, ``DirectWriter``, ``WritePool``, ``write``)."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from fitq.format.block_float import with_feature
from fitq.format.header import (
    FILE_EXT,
    FORMAT_VERSION_20,
    MANIFEST_NAME,
    NAMES_01,
    PLAN_SIDECAR_FORMAT,
    TILE,
    TILE_ORDER_V2,
    WEIGHTS_NAME,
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
    _close_checks,
    _code_fields,
    _dtype_names,
    _int,
    _layer_of_key,
    _pow2,
    _strip_v2_entry,
    _u32_bytes,
    check_and_pack_input_major_streams,
    check_and_pack_rows,
    check_and_pack_split_rows,
    container_version_for_snapshot,
    header10_text,
    inject_quantization_config,
    pack_signs,
    part_sizes,
    plan_safetensors_shards,
    quantization_config_dict,
    safetensors_part_map_for_entry,
    torch,
    transpose_tile_words_to_input_major,
    words_per_stream,
)
from fitq.format.records import (
    ExactTensor,
    PackedTensor,
    Plain8Tensor,
    SignVector,
)
from fitq.format.tables import (
    PACKED_ROW_KINDS,
    TABLE_KINDS,
    TableRowsTensor,
)


@dataclass
class DiskPartRef:
    """Reference to prepacked wire bytes stored directly on disk (streamed in bounded chunks, 0 giant RAM alloc)."""
    path: str
    nbytes: int
    offset: int = 0


_STREAM_CHUNK_BYTES = 8 << 20  # One reusable buffer per active stream


def _iter_disk_part_chunks(ref: DiskPartRef, chunk_bytes: int = _STREAM_CHUNK_BYTES):
    """Yield borrowed views, valid until the next iteration. Verify exact byte count."""
    p = Path(ref.path)
    if not p.is_file():
        raise HxFormatError(f"DiskPartRef missing file: {p}")
    rem = int(ref.nbytes)
    if rem < 0:
        raise HxFormatError(f"DiskPartRef invalid nbytes {rem} for {p}")
    with open(p, "rb") as f:
        if ref.offset:
            f.seek(int(ref.offset))
        if chunk_bytes <= 0:
            raise ValueError("invalid stream chunk size")
        buf = memoryview(bytearray(min(chunk_bytes, rem)))
        while rem > 0:
            n = f.readinto(buf[:rem])
            if not n:
                raise HxFormatError(
                    f"DiskPartRef truncated file {p}: expected {ref.nbytes} bytes at offset {ref.offset}, "
                    f"short by {rem} bytes"
                )
            yield buf[:n]
            rem -= n


def _write_part_to_file(f_dst, dst_off: int, buf, hasher=None) -> None:
    """Write a prepacked part buffer (in-memory or DiskPartRef) to ``f_dst`` at ``dst_off``."""
    f_dst.seek(dst_off)
    if isinstance(buf, DiskPartRef):
        for chunk in _iter_disk_part_chunks(buf):
            if hasher is not None:
                hasher.update(chunk)
            f_dst.write(chunk)
        return
    b = _part_view(buf)
    if hasher is not None:
        hasher.update(b)
    f_dst.write(b)


def _write_part_to_fd(fd: int, dst_off: int, buf, hasher=None) -> None:
    """Write a prepacked part buffer (in-memory or DiskPartRef) to ``fd`` at ``dst_off`` via pwrite."""
    if isinstance(buf, DiskPartRef):
        off = dst_off
        for chunk in _iter_disk_part_chunks(buf):
            if hasher is not None:
                hasher.update(chunk)
            _pwrite_all(fd, memoryview(chunk), off)
            off += len(chunk)
        return
    b = _part_view(buf)
    if hasher is not None:
        hasher.update(b)
    _pwrite_all(fd, b, dst_off)


@dataclass
class PrepackedRecord:
    """A container record already validated, bit-packed into little-endian wire bytes, and SHA-256 hashed."""
    name: str
    entry: dict
    parts: dict
    sha256: str
    record_name: str | None = None
    names_meta: dict | None = None
    stats: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.entry["shape"]

    @property
    def tensor_sha256(self) -> str:
        return self.sha256


PackedRecord = PrepackedRecord


def _encode_table(rec: TableRowsTensor, names: Names) -> tuple[str, dict, dict]:
    name, kind = rec.name, rec.kind
    if kind not in TABLE_KINDS:
        raise HxFormatError(f"{name}: table kind {kind!r}; FITQ 2.0 supports {TABLE_KINDS}")
    if len(rec.shape) != 2 or any(not _int(x) or x <= 0 for x in rec.shape):
        raise HxFormatError(f"{name}: table shape {tuple(rec.shape)} must be [R, d] of positive ints")
    R, d = rec.shape
    _check_scale(name, "scale", rec.scale, R)
    e = dict(kind=kind, shape=[R, d], layer=names.layer_of(name), role=rec.role)
    if kind in PACKED_ROW_KINDS:
        if d % 32:
            raise HxFormatError(f"{name}: packedrow row length d = {d} must be a multiple of 32")
        if rec.code is None:
            raise HxFormatError(f"{name}: {kind} needs a code")
        cc, ce = _code_fields(name, rec.code)
        if cc.V == 16 and d % 64:
            raise HxFormatError(f"{name}: V=16 packedrow row length d = {d} must be a multiple of 64")
        e.update(ce)
        packed_w = (
            check_and_pack_split_rows(name, rec.data, cc, R, d)
            if cc.pm.is_split
            else check_and_pack_rows(name, rec.data, cc.L, cc.kS, cc.V, R, d)
        )
        data = ("streams", _u32_bytes(packed_w))
    else:
        if rec.code is not None:
            raise HxFormatError(f"{name}: {kind} has no code")
        if rec.data.dtype != torch.uint8 or tuple(rec.data.shape) != (R, d):
            raise HxFormatError(
                f"{name}: {kind} data must be uint8 [{R}, {d}], got {rec.data.dtype} {tuple(rec.data.shape)}"
            )
        data = ("u8", _as_bytes(rec.data))
    return name, e, {"scale": _as_bytes(rec.scale), data[0]: data[1]}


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
    if isinstance(buf, DiskPartRef):
        return int(buf.nbytes)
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
    if isinstance(buf, DiskPartRef):
        p = Path(buf.path)
        if not p.is_file():
            raise HxFormatError(f"DiskPartRef missing file: {p}")
        if buf.nbytes == 0:
            return np.empty(0, dtype=np.uint8)
        return np.memmap(p, dtype=np.uint8, mode="r", offset=int(buf.offset), shape=(int(buf.nbytes),))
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
    want_sizes = part_sizes(rec.entry, version=FORMAT_VERSION_20)
    have_sizes = {p: _part_nbytes(v) for p, v in rec.parts.items()}
    if have_sizes != want_sizes:
        raise HxFormatError(f"{rec.name}: PrepackedRecord part sizes {have_sizes} != format-rule sizes {want_sizes}")
    return have_sizes


def encode_record(rec, names: Names = NAMES_01) -> tuple[str, dict, dict]:
    """(name, header entry without parts, {part name: uint8 bytes}) of a FITQ 2.0 record, after every writer check."""
    if isinstance(rec, PrepackedRecord):
        _check_prepacked_meta(rec, names)
        return rec.name, dict(rec.entry), {p: _part_u8(v) for p, v in rec.parts.items()}
    elif isinstance(rec, PackedTensor):
        from fitq.format.codes import is_code_20
        name = rec.name
        N, K = _check_shape16(name, rec.shape)
        cc, ce = _code_fields(name, rec.code)
        if not is_code_20(cc.name):
            raise HxFormatError(f"{name}: code {cc.name!r} is not a FITQ 2.0 code (use fq0p5..fq6)")
        _check_matrix_rot(name, rec, N, K)
        _check_scale(name, "s_row", rec.s_row, N, require_fp32=True)
        e = dict(kind="packed", shape=[N, K], s_row_dtype="fp32", tile_order=TILE_ORDER_V2, **ce)
        packed_w = check_and_pack_input_major_streams(name, rec.states, cc, N, K)
        parts = {"streams": packed_w.reshape(-1).view(np.uint8)}
    elif isinstance(rec, Plain8Tensor):
        name = rec.name
        N, K = _check_shape16(name, rec.shape)
        _check_matrix_rot(name, rec, N, K)
        _check_scale(name, "s_row", rec.s_row, N, require_fp32=True)
        if rec.u8.dtype != torch.uint8 or tuple(rec.u8.shape) != (N, K):
            raise HxFormatError(f"{name}: u8 must be uint8 [{N}, {K}], got {rec.u8.dtype} {tuple(rec.u8.shape)}")
        e = dict(kind="plain8", shape=[N, K], s_row_dtype="fp32")
        parts = {"u8": _as_bytes(rec.u8)}
    elif isinstance(rec, TableRowsTensor):
        return _encode_table(rec, names)
    elif isinstance(rec, ExactTensor):
        name = rec.name
        dnames = _dtype_names()
        if rec.tensor.dtype not in dnames:
            raise HxFormatError(f"{name}: dtype {rec.tensor.dtype} has no safetensors name")
        if rec.tensor.numel() == 0:
            raise HxFormatError(
                f"{name}: a tensor with zero elements cannot be stored (shape {list(rec.tensor.shape)})"
            )
        e = dict(kind="exact", shape=list(rec.tensor.shape), dtype=rec.dtype or dnames[rec.tensor.dtype],
                 layer=names.layer_of(name), role=rec.role, **({"block_float": rec.block_float} if rec.block_float else {}))
        data = _as_bytes(rec.tensor)
        if data.nbytes != part_sizes(e)["data"]:
            raise HxFormatError(f"{name}: {data.nbytes} bytes are not {e['dtype']} {e['shape']}")
        return name, e, {"data": data}
    elif isinstance(rec, SignVector):
        name = rec.key
        n = rec.neg.numel()
        if rec.neg.dtype != torch.bool or rec.neg.dim() != 1 or n == 0:
            raise HxFormatError(f"{name}: sign vector must be bool [n > 0], got {rec.neg.dtype} {tuple(rec.neg.shape)}")
        if not (_pow2(rec.block) and n % rec.block == 0):
            raise HxFormatError(f"{name}: block {rec.block} is not a power of two dividing n = {n}")
        return (
            name,
            dict(kind="signs", shape=[n], n=n, block=int(rec.block), layer=_layer_of_key(name), role="signs"),
            {"bits": pack_signs(rec.neg)},
        )
    else:
        raise HxFormatError(f"not a FITQ 2.0 record of fitq.format.records: {type(rec).__name__}")
    # packed / plain8 common tail
    if not _int(rec.layer) or rec.layer != names.layer_of(name):
        raise HxFormatError(
            f"{name}: layer {rec.layer!r}, the name gives {names.layer_of(name)} (layer l only for "
            f"'{names.layers}<l>.' names, else -1)"
        )
    e.update(layer=rec.layer, role=rec.role, rot_in=int(rec.rot_in), rot_out=int(rec.rot_out), sign_in=rec.sign_in)
    parts["s_row"] = _as_bytes(rec.s_row)
    if rec.rot_out > 1:
        parts["out_signs"] = pack_signs(rec.out_neg)
    return name, e, parts


_OWNED_ENCODED_PARTS = frozenset(("streams", "out_signs", "bits"))


def _part_to_tensor(v, *, owned: bool = False):
    """Wrap a freshly-allocated contiguous writable uint8 array with zero copy; copy aliased buffers for isolation."""
    if owned and isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.flags.c_contiguous and v.flags.writeable:
        return torch.from_numpy(v)
    return torch.from_numpy(np.array(v, dtype=np.uint8, copy=True))


def pack_record(rec, names: Names = NAMES_01) -> PrepackedRecord:
    """Validate, bit-pack, and SHA-256 hash a record ONCE into a ``PrepackedRecord``."""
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


def _expert_pack_budget(device):
    budget = 16 << 20
    if device.type == "cuda":
        from fitq.convert.runtime.compat import is_unified_memory_device, mem_get_info
        free, _ = mem_get_info(device)
        budget = min(budget, max(0, free - (512 << 20)) // 16)
        if is_unified_memory_device(device):
            budget = min(budget, 1 << 20)
    return budget


def expert_record(states, choice, common, names, *, device_pack=None, strip=4096):
    """Pack independent complete tile rings in bounded strips before transfer."""
    from fitq.format.tables import _pack_rows_torch

    if device_pack is None:
        device_pack = states.is_cuda
    if names is not None and device_pack:
        n, k = common["shape"]
        nr, nc, ns = n // TILE, k // TILE, 256 // choice.V
        if states.shape != (nr, nc, ns) or states.dtype not in (torch.int32, torch.int64):
            raise HxFormatError("invalid expert tile states")
        nw = words_per_stream(choice.V, choice.kS)
        step = max(1, strip // nc)
        budget = _expert_pack_budget(states.device)
        step = min(step, max(1, (budget - 4) // (nc * nw * 4)))
        group = max(1, (budget - 4) // (step * nc * nw * 4)) * step
        words = np.empty((nc, nr, nw), dtype=np.uint32) if group < nr else None
        for first in range(0, nr, group):
            end = min(first + group, nr)
            buf = torch.empty(nc * (end - first) * nw + 1, dtype=torch.int32, device=states.device)
            status = buf[-1].zero_()
            payload = buf[:-1].view(nc, end - first, nw)
            for start in range(first, end, step):
                block = states[start:start+step]
                flat = block.reshape(-1, ns).long()
                packed = _pack_rows_torch(flat, choice, len(flat), 256, status=status)
                if packed is None:
                    raise HxFormatError(f"{common['name']}: invalid expert ring")
                offset = start - first
                payload[:, offset:offset+len(block)].copy_(packed.view(len(block), nc, nw).transpose(0, 1))
                del flat, packed
            host = buf.cpu().numpy()
            del payload, status, buf
            if host[-1]:
                raise HxFormatError(f"{common['name']}: invalid expert ring")
            checked = host[:-1].view(np.uint32).reshape(nc, end - first, nw)
            if words is None:
                words = checked
            else:
                words[:, first:end] = checked
        return pack_packed_matrix_u32(**common, code=choice.describe(), streams_u32=words,
                                      names=names, tile_order=TILE_ORDER_V2)
    dtype = torch.int64 if choice.pm.is_split else torch.int32
    return PackedTensor(code=choice.describe(), states=states.to(dtype).cpu(), **common)


from fitq.format.expert_pack_async import (  # noqa: E402
    PendingExpertBatch,
    expert_record_batch_async,
    materialize_part_records,
    submit_expert_part_async,
)


def pack_expert_part(part, names):
    """Compact complete routed matrices only, preserving signs and canonical order."""
    part["records"] = [
        pack_record(r, names) if isinstance(r, PackedTensor) and r.role == "experts" else r
        for r in part["records"]
    ]


def load_layer_part(path, names, *, mapped=False):
    """Check previously packed expert bytes before admitting a resumed part."""
    part = torch.load(path, map_location="cpu", weights_only=False, mmap=mapped)
    for rec in part.get("records", ()) if isinstance(part, dict) else ():
        if not isinstance(rec, PrepackedRecord):
            continue
        if names is None or rec.record_name != rec.name:
            raise HxFormatError(f"{path}: unexpected packed expert record")
        _check_prepacked_meta(rec, names)
        if rec.entry.get("kind") != "packed" or rec.entry.get("role") != "experts":
            raise HxFormatError(f"{path}: invalid packed expert metadata")
        h = hashlib.sha256()
        for key in sorted(rec.parts):
            h.update(_part_view(rec.parts[key]))
        if h.hexdigest() != rec.sha256:
            raise HxFormatError(f"{path}: {rec.name}: expert payload sha256 mismatch")
    if not mapped:
        from fitq.convert.runtime.atomic import evict_page_cache
        evict_page_cache(path)
    return part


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
    """Build a FITQ 2.0 ``PrepackedRecord`` directly from already bit-packed little-endian ``uint32`` ``streams_u32``."""
    from fitq.format.codes import is_code_20
    _check_little_endian()
    N, K = _check_shape16(name, shape)
    cc, ce = _code_fields(name, code)
    if not is_code_20(cc.name):
        raise HxFormatError(f"{name}: code {cc.name!r} is not a FITQ 2.0 code (use fq0p5..fq6)")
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
    _check_scale(name, "s_row", s_row, N, require_fp32=True)
    if not _int(layer) or layer != names.layer_of(name):
        raise HxFormatError(f"{name}: layer {layer!r}, the name gives {names.layer_of(name)}")
    e = dict(kind="packed", shape=[N, K], s_row_dtype="fp32", tile_order=TILE_ORDER_V2, **ce)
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
    if tile_order is None:
        s_bytes = _u32_bytes(transpose_tile_words_to_input_major(s_bytes.view("<u4"), N, K, W_tile))
        streams_owned = True
    elif tile_order != TILE_ORDER_V2:
        raise HxFormatError(f"{name}: unsupported FITQ 2.0 tile_order {tile_order!r} (expected {TILE_ORDER_V2!r})")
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
    """Atomically write ``<path>.plan.json`` containing entry metadata, part sizes, and SHA-256s."""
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
    """Pack records ONCE into ``PrepackedRecord`` objects, atomically save ``path``, and optionally write its plan sidecar."""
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
    try:
        torch.save(obj, tmp)
        os.replace(tmp, src)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if write_sidecar:
        write_plan_sidecar(src, packed, names)
    from fitq.convert.runtime.atomic import evict_page_cache
    evict_page_cache(src, sync=True)
    return src


class _WriterPhase(str, Enum):
    ADDING = "adding"
    CLOSED = "closed"
    ABORTED = "aborted"


def _validate_writer_path(path: Path) -> Path:
    """Accept a FITQ 2.0 model directory or ``fitq_manifest.json``; refuse legacy ``.fitq`` binaries."""
    p = Path(path)
    if p.suffix == FILE_EXT:
        raise HxFormatError(
            f"output {p}: FITQ 2.0 writes standard safetensors folders (pass a directory or {MANIFEST_NAME}, "
            f"not legacy {FILE_EXT}; FITQ 1.0 is archived separately)"
        )
    if p.name == MANIFEST_NAME or p.suffix == "" or p.is_dir():
        return p
    raise HxFormatError(f"output {p}: expected a model directory or {MANIFEST_NAME} (FITQ 2.0)")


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
    """Inject or replace compact FITQ 2.0 ``quantization_config`` in ``folder/config.json`` when present and not hash-locked."""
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
    """Incremental FITQ 2.0 writer: add() packs one record to a spool file; close(meta) emits standard sharded
    safetensors (``model*.safetensors`` + ``model.safetensors.index.json`` + ``fitq_manifest.json``)."""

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
        self.entries: dict = {}
        self.spool: dict = {}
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
        """Write the FITQ 2.0 safetensors folder; return output summary dict."""
        self._require(_WriterPhase.ADDING, "close")
        meta = with_feature(meta, self.entries)
        _close_checks(self.entries, meta, str(self.path), self.names)
        container_version_for_snapshot(meta.get("snapshot"))
        sizes = {n: {p: nb for p, (_, nb) in loc.items()} for n, loc in self.spool.items()}
        self._spool.flush()
        folder, manifest_path, stem = _v2_target_paths(self.path)
        snap = str(meta.get("snapshot", "2.0"))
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
            from fitq.budget.memory import compute_manifest_decoder_bpw

            raw_bpw, bpw_params = compute_manifest_decoder_bpw(tensors_v2)
            if raw_bpw is not None and bpw_params > 0:
                m["final_bpw"] = round(raw_bpw, 2)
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
    """Return any existing finished FITQ checkpoint files under ``out_path`` (ignoring ``.partial``)."""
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
        for fixed in (d / MANIFEST_NAME, d / WEIGHTS_NAME):
            if fixed.exists():
                _add(fixed)
        for pat in ("*.safetensors", "*.safetensors.index.json", "*.fitq", "*.fitq.shard"):
            for sp in sorted(d.glob(pat)):
                _add(sp)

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
    """Refuse overwriting any existing checkpoint manifest or shard file."""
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
        v = parts[p]
        if isinstance(v, DiskPartRef):
            for chunk in _iter_disk_part_chunks(v):
                h.update(chunk)
        else:
            h.update(memoryview(v))
    return h.hexdigest()


@dataclass
class ExactStream:
    """Main-process exact source. Decoded FP32 rows have one global BF16 eligibility decision."""
    name: str
    role: str
    shape: tuple
    source: object
    dtype: str | None = None
    block_float: dict | None = None   # with a dtype only: fitq.format.block_float

    def scan(self, names, dst=None, planned=None):
        from fitq.format.exact_stream import resolve_exact_workers, scan_exact_stream
        return scan_exact_stream(
            self,
            names,
            dst=dst,
            planned=planned,
            chunk_bytes=_STREAM_CHUNK_BYTES,
            pipeline=(dst is None and resolve_exact_workers() >= 2),
        )


class _DirectPhase(str, Enum):
    PLANNING = "planning"
    WRITING = "writing"
    FINISHED = "finished"
    ABORTED = "aborted"


class DirectWriter:
    """Two-pass zero-spool FITQ 2.0 safetensors writer: plan(rec) -> begin(meta) -> put(rec) -> finish()."""

    def __init__(
        self,
        path,
        names: Names = NAMES_01,
        *,
        verify_prepacked: bool = True,
        shard_bytes: int = 0,
        split_shard_groups: bool = True,
        defer_exact_hash: bool = False,
    ):
        _check_little_endian()
        self.path = _validate_writer_path(Path(path))
        folder, manifest_path, _ = _v2_target_paths(self.path)
        self.tmp = folder / (manifest_path.name + ".partial")
        self.entries: dict = {}
        self.sizes: dict = {}
        self.hashes: dict = {}
        self.shard_bytes = int(shard_bytes)
        self.split_shard_groups = bool(split_shard_groups)
        self.shards_meta: list[dict] = []
        self.shard_map: dict[str, int] = {}
        self.shard_tmps: list[Path] = []
        self._shard_fs: list = []
        self._v2_folder: Path | None = None
        self._v2_manifest_path: Path | None = None
        self._v2_plan: dict | None = None
        self._v2_meta: dict | None = None
        self._v2_snap: str = "2.0"
        self._phase = _DirectPhase.PLANNING
        self._put: set = set()
        self.names = names
        self.verify_prepacked = bool(verify_prepacked)
        self.defer_exact_hash = bool(defer_exact_hash)
        self._deferred_exact: set[str] = set()
        self._precomputed_shard_sha: dict[int, str] = {}

    def _require(self, expected: _DirectPhase, op: str) -> None:
        if self._phase != expected:
            raise HxFormatError(f"DirectWriter.{op}() in phase {self._phase.value!r} (expected {expected.value!r})")

    def plan(self, rec) -> str:
        self._require(_DirectPhase.PLANNING, "plan")
        if isinstance(rec, ExactStream):
            if self.defer_exact_hash:
                from fitq.format.exact_stream_fast import can_defer_exact_stream, plan_deferred_exact_stream
                if can_defer_exact_stream(rec):
                    name, e, sizes = plan_deferred_exact_stream(rec, self.names)
                    out_name = self.plan_planned(name, e, sizes, None)
                    self._deferred_exact.add(out_name)
                    return out_name
            return self.plan_planned(*rec.scan(self.names))
        if isinstance(rec, PrepackedRecord):
            sizes = _check_prepacked_meta(rec, self.names)
            return self.plan_planned(rec.name, dict(rec.entry), sizes, rec.sha256)
        name, e, parts = encode_record(rec, self.names)
        return self.plan_planned(name, e, {p: parts[p].nbytes for p in parts}, _parts_sha256(parts))

    def plan_many(self, records, *, workers: int | None = None) -> list[str]:
        """Plan an iterable of records, hashing ``ExactStream``s in parallel across bounded worker threads."""
        from fitq.format.exact_stream import plan_exact_streams

        self._require(_DirectPhase.PLANNING, "plan")
        ordered: list[str] = []
        pending: list[ExactStream] = []
        pending_names: set[str] = set()
        if self.defer_exact_hash:
            from fitq.format.exact_stream_fast import can_defer_exact_stream, plan_deferred_exact_stream
        for rec in records:
            if isinstance(rec, ExactStream):
                if rec.name in self.entries or rec.name in pending_names:
                    raise HxFormatError(f"tensor {rec.name!r} added twice")
                if self.defer_exact_hash and can_defer_exact_stream(rec):
                    name, e, sizes = plan_deferred_exact_stream(rec, self.names)
                    self.plan_planned(name, e, sizes, None)
                    self._deferred_exact.add(name)
                    ordered.append(name)
                    continue
                pending_names.add(rec.name)
                pending.append(rec)
                ordered.append(rec.name)
            else:
                rec_name = rec.key if isinstance(rec, SignVector) else getattr(rec, "name", None)
                if rec_name in pending_names:
                    raise HxFormatError(f"tensor {rec_name!r} added twice")
                name = self.plan(rec)
                if name in pending_names:
                    raise HxFormatError(f"tensor {name!r} added twice")
                ordered.append(name)
        if pending:
            for item in plan_exact_streams(pending, self.names, workers=workers, chunk_bytes=_STREAM_CHUNK_BYTES):
                self.plan_planned(*item)
        return ordered

    def plan_planned(self, name: str, e: dict, sizes: dict, sha: str) -> str:
        """plan() of a record encoded elsewhere (WritePool): its entry, part sizes and sha256."""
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

    def begin(self, meta: dict, *, journal=None) -> dict:
        """Plan FITQ 2.0 safetensors shards, preallocate shard ``.partial`` files, and write header prefixes."""
        self._require(_DirectPhase.PLANNING, "begin")
        meta = with_feature(meta, self.entries)
        _close_checks(self.entries, meta, str(self.path), self.names)
        container_version_for_snapshot(meta.get("snapshot"))
        folder, manifest_path, stem = _v2_target_paths(self.path)
        snap = str(meta.get("snapshot", "2.0"))
        plan = plan_safetensors_shards(
            self.entries,
            self.sizes,
            shard_bytes=self.shard_bytes,
            stem=stem,
            split_groups=self.split_shard_groups,
            snapshot=snap,
            manifest_name=MANIFEST_NAME,
        )
        self._journal = journal
        if journal is None:
            check_no_checkpoint_overwrite(folder, plan["shards_meta"])
        folder.mkdir(parents=True, exist_ok=True)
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
            if journal is not None:
                journal.start(self)
                if journal.ready:
                    self._phase = _DirectPhase.FINISHED
                    return dict(shards=self.shards_meta, resumed=True)
            for tp, sm, lay in zip(self.shard_tmps if journal is None else (), self.shards_meta, plan["shard_layouts"]):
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

    def _dst_for(self, name: str):
        return self._shard_fs[self.shard_map[name]], 0

    def put(self, rec) -> str:
        self._require(_DirectPhase.WRITING, "put")
        if isinstance(rec, ExactStream):
            name = rec.name
            self._check_put(name)
            if name in self._deferred_exact:
                from fitq.format.exact_stream_fast import put_deferred_exact_streams
                put_deferred_exact_streams(self, [rec], workers=None, chunk_bytes=_STREAM_CHUNK_BYTES)
                return name
            from fitq.format.exact_stream import resolve_exact_workers, scan_exact_stream, try_fileno

            dst, base = self._dst_for(name)
            abs_off = base + self.offs[name]["data"]
            fd = try_fileno(dst)
            if fd is not None:
                dst.flush()
                _, entry, sizes, sha = scan_exact_stream(
                    rec,
                    self.names,
                    dst_fd=fd,
                    dst_off=abs_off,
                    planned=self.entries[name],
                    chunk_bytes=_STREAM_CHUNK_BYTES,
                    pipeline=(resolve_exact_workers() >= 2),
                )
            else:
                dst.seek(abs_off)
                _, entry, sizes, sha = rec.scan(self.names, dst, self.entries[name])
            if (entry, sizes, sha) != (self.entries[name], self.sizes[name], self.hashes[name]):
                raise HxFormatError(f"{name}: exact stream differs from planned bytes")
            self._put.add(name)
            return name
        if isinstance(rec, PrepackedRecord):
            sizes = _check_prepacked_meta(rec, self.names)
            name = rec.name
            self._check_put(name)
            if rec.entry != self.entries[name] or sizes != self.sizes[name] or rec.sha256 != self.hashes[name]:
                raise HxFormatError(f"{name}: prepacked record differs from its planned entry / part sizes / sha256")
            f_dst, base_dst = self._dst_for(name)
            h = hashlib.sha256() if self.verify_prepacked else None
            for p in sorted(rec.parts):
                _write_part_to_file(f_dst, base_dst + self.offs[name][p], rec.parts[p], h)
            if h is not None and h.hexdigest() != self.hashes[name]:
                raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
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
        """put() of a record written elsewhere (WritePool)."""
        self._check_put(name)
        self._put.add(name)
        return name

    def put_many(self, records, *, workers: int | None = None) -> list[str]:
        """Put an iterable of records, streaming ``ExactStream``s in parallel via ``os.pwrite`` across bounded threads."""
        from fitq.format.exact_stream import put_exact_streams

        self._require(_DirectPhase.WRITING, "put")
        ordered: list[str] = []
        pending: list[ExactStream] = []
        pending_deferred: list[ExactStream] = []
        pending_names: set[str] = set()
        for rec in records:
            if isinstance(rec, ExactStream):
                self._check_put(rec.name)
                if rec.name in pending_names:
                    raise HxFormatError(f"tensor {rec.name!r} put twice")
                pending_names.add(rec.name)
                if rec.name in self._deferred_exact:
                    pending_deferred.append(rec)
                else:
                    pending.append(rec)
                ordered.append(rec.name)
            else:
                rec_name = rec.key if isinstance(rec, SignVector) else getattr(rec, "name", None)
                if rec_name in pending_names:
                    raise HxFormatError(f"tensor {rec_name!r} put twice")
                ordered.append(self.put(rec))
        if pending_deferred:
            from fitq.format.exact_stream_fast import put_deferred_exact_streams
            put_deferred_exact_streams(self, pending_deferred, workers=workers, chunk_bytes=_STREAM_CHUNK_BYTES)
        if pending:
            put_exact_streams(self, pending, workers=workers, chunk_bytes=_STREAM_CHUNK_BYTES)
        return ordered

    def finish(self) -> dict:
        """Finalize shards, compute whole-shard SHA-256s, write index + manifest, and publish atomically."""
        self._require(_DirectPhase.WRITING, "finish")
        missing = sorted(set(self.entries) - self._put)
        if missing:
            raise HxFormatError(f"{len(missing)} planned tensor(s) never put, e.g. {missing[:3]}")
        for n in self.entries:
            sha = self.hashes.get(n)
            if not isinstance(sha, str) or not _HEX64_RE.match(sha):
                raise HxFormatError(f"{n}: missing or invalid tensor sha256 at finish: {sha!r}")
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
        def _finish_shard_sha(i: int) -> str:
            if i in self._precomputed_shard_sha:
                from fitq.format.exact_stream_fast import verify_shard_layout_file
                verify_shard_layout_file(self.shard_tmps[i], plan["shard_layouts"][i])
                return self._precomputed_shard_sha[i]
            return _file_sha256_streaming(self.shard_tmps[i])

        if self._journal is not None:
            from concurrent.futures import ThreadPoolExecutor
            n_cpu = os.cpu_count() or 1
            n_scan = max(1, sum(1 for i in range(len(self.shard_tmps)) if i not in self._precomputed_shard_sha))
            per_w = max(1, min(2, n_cpu // n_scan))
            with ThreadPoolExecutor(max_workers=min(8, n_cpu)) as pool:
                shard_shas = list(pool.map(lambda i: self._journal.hash_shard(self, i, workers=per_w),
                                           range(len(self.shard_tmps))))
        elif len(self.shard_tmps) > 1:
            from concurrent.futures import ThreadPoolExecutor
            nw = min(8, os.cpu_count() or 1, len(self.shard_tmps))
            with ThreadPoolExecutor(max_workers=nw) as ex:
                shard_shas = list(ex.map(_finish_shard_sha, range(len(self.shard_tmps))))
        else:
            shard_shas = [_finish_shard_sha(i) for i in range(len(self.shard_tmps))]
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
        from fitq.budget.memory import compute_manifest_decoder_bpw

        raw_bpw, bpw_params = compute_manifest_decoder_bpw(tensors_v2)
        if raw_bpw is not None and bpw_params > 0:
            m["final_bpw"] = round(raw_bpw, 2)
        man_bytes = header10_text(m, tensors_v2, version=FORMAT_VERSION_20)
        self.signature = json.loads(man_bytes)["meta"]["signature"]
        self.total = len(man_bytes)

        idx_path = folder / plan["index_name"]
        idx_tmp = folder / (plan["index_name"] + ".partial")
        if self._journal is not None:
            idx_tmp = self._journal.temp(plan["index_name"])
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
        if self._journal is not None:
            self._journal.publish(self)
        else:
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

    def abort(self):
        """Closes all open handles (idempotent); .partial files stay (never mistaken for the model)."""
        for sf in self._shard_fs:
            if not sf.closed:
                sf.close()
        self._shard_fs = []
        if self._phase in (_DirectPhase.PLANNING, _DirectPhase.WRITING):
            self._phase = _DirectPhase.ABORTED


# ------------------------------------------------------------------------------------------------ pooled write
def load_source(path) -> list:
    """The records of a work-directory file: a layer / MTP file ({'records': [...], ...}) or a table part."""
    with open(path, "rb") as f:
        zipped = f.read(4) == b"PK\x03\x04"
    d = torch.load(path, weights_only=False, mmap=zipped)
    return d["records"] if isinstance(d, dict) else [d]


def _try_plan_sidecar(path, names: Names) -> tuple[list, list] | None:
    """Read metadata-only ``<path>.plan.json`` when present and fresh."""
    sc_p = plan_sidecar_path(path)
    if not sc_p.is_file():
        return None
    try:
        sc = json.loads(sc_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise HxFormatError(f"{sc_p}: unreadable plan sidecar: {e}") from None
    if not isinstance(sc, dict) or sc.get("format") != PLAN_SIDECAR_FORMAT:
        raise HxFormatError(
            f"{sc_p}: unexpected plan sidecar format {sc.get('format') if isinstance(sc, dict) else None!r}"
        )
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
        want_sz = part_sizes(e, version=FORMAT_VERSION_20)
        if want_sz != sizes:
            raise HxFormatError(f"{sc_p}: {name}: part sizes {sizes} != format-rule sizes {want_sz}")
        out.append((name, e, sizes, sha))
        attr.append(r.get("record_name"))
    return out, attr


def _plan_source(path, tm: dict, names: Names) -> tuple[list, list]:
    """([(name, entry, part sizes, sha256)] of a file source's records in file order, [record .name attributes])."""
    t0 = time.time()
    sc = _try_plan_sidecar(path, names)
    if sc is not None:
        tm["load"] = time.time() - t0
        tm["plan_meta_only"] = True
        return sc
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
        name, e, parts = encode_record(rec, names)
        out.append((name, e, {p: parts[p].nbytes for p in parts}, _parts_sha256(parts)))
        attr.append(getattr(rec, "name", None))
    return out, attr


def plan_file(writer, path):
    """Read a fresh sidecar when possible, preserving source and record order."""
    records, attrs = _plan_source(path, {}, writer.names)
    return [writer.plan_planned(*record) for record in records], attrs


def put_file(writer, path, expected):
    # Scope the final record and all mapped storage before any source deletion.
    names = [writer.put(record) for record in load_source(path)]
    if names != expected:
        raise HxFormatError(f"{path}: records differ from planned source")


def _pwrite_all(fd: int, b: memoryview, off: int):
    while len(b):
        n = os.pwrite(fd, b, off)
        if n <= 0:
            raise OSError("short shard write")
        b, off = b[n:], off + n


def _unlink_source_with_sidecars(path) -> None:
    """Remove a finished work-directory source file, its disk-backed part files, and metadata sidecars if present."""
    src = Path(path)
    dp_p = Path(str(src) + ".diskparts.json")
    if dp_p.is_file():
        try:
            rels = json.loads(dp_p.read_text(encoding="utf-8"))
            if isinstance(rels, list):
                for rel in rels:
                    if isinstance(rel, str) and rel:
                        try:
                            (src.parent / rel).unlink(missing_ok=True)
                        except OSError:
                            pass
        except Exception:
            pass
    for p in (src, plan_sidecar_path(src), Path(str(src) + ".meta.json"), dp_p):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _put_source(
    path,
    tmp: list[str],
    base: int,
    planned: dict,
    tm: dict,
    names: Names,
    verify_prepacked: bool = True,
    delete_after: bool = False,
) -> list:
    """Write a file source and release its mapping before any unlink."""
    backing = [] if delete_after else None
    result = _write_source_records(path, tmp, base, planned, tm, names, verify_prepacked or delete_after, backing)
    if delete_after:
        from fitq.format.disk_credits import release_source
        release_source(path, backing)
    return result


def _write_source_records(path, tmp, base, planned, tm, names, verify_prepacked, backing=None):
    done = set()
    t0 = time.time()
    recs = load_source(path)
    tm["load"] = time.time() - t0
    if backing is not None:
        from fitq.format.disk_credits import backing_files
        backing.extend(backing_files(path, recs))
    open_fs: dict[str, Any] = {}

    def _fd_for(shard_idx: int) -> int:
        p_key = tmp[int(shard_idx)]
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
                pe, ps, sha, offs, s_idx = planned[name]
                if rec.entry != pe or sizes != ps or rec.sha256 != sha:
                    raise HxFormatError(f"{name}: prepacked record differs from its planned entry / part sizes / sha256")
                fd = _fd_for(s_idx)
                h = hashlib.sha256() if verify_prepacked else None
                for p in sorted(rec.parts):
                    _write_part_to_fd(fd, base + offs[p], rec.parts[p], h)
                if h is not None and h.hexdigest() != sha:
                    raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
                tm["prepacked"] = tm.get("prepacked", 0) + 1
                done.add(name)
                continue
            name, e, parts = encode_record(rec, names)
            if name not in planned or name in done:
                raise HxFormatError(
                    f"tensor {name!r} {'not planned in this source' if name not in planned else 'put twice'}"
                )
            pe, ps, sha, offs, s_idx = planned[name]
            fd = _fd_for(s_idx)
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
        if backing is not None:
            for f_obj in open_fs.values():
                os.fsync(f_obj.fileno())
    finally:
        for f_obj in open_fs.values():
            f_obj.close()
    missing = sorted(set(planned) - done)
    if missing:
        raise HxFormatError(f"{len(missing)} planned tensor(s) not in the source at put, e.g. {missing[:3]}")
    return sorted(done)


_THREAD_ENV = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"
)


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


_POOL: dict = {}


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
            scratch = _STREAM_CHUNK_BYTES if job == "put" and p.parent.name == "TABLE.parts" else 0
            out.append(max(0, int(p.stat().st_size)) + scratch)
        except OSError:
            out.append(0)
    return out


def _pool_init(
    counter,
    stop,
    threads: int,
    snapshot: str = "2.0",
    res_cond=None,
    res_bytes=None,
    res_active=None,
    peak_res_bytes=None,
    max_resident_bytes: int = 0,
):
    from fitq.format.codes import set_snapshot
    set_snapshot(snapshot)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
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
    """Claim file sources (shared counter + resident-byte throttle) until none remain or another process fails."""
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
                _plan_source(sources[i], tm, arg[0])
                if job == "plan"
                else _put_source(
                    sources[i],
                    arg[0],
                    arg[1],
                    arg[2][i],
                    tm,
                    arg[3],
                    verify_prepacked=arg[4],
                    delete_after=(i in arg[5]),
                )
            )
        except BaseException as e:
            if res_cond is not None:
                with res_cond:
                    stop.value = 1
                    res_cond.notify_all()
            else:
                stop.value = 1
            raise HxFormatError(f"write pool ({job}, pid {os.getpid()}): {sources[i]}: {type(e).__name__}: {e}") from None
        finally:
            if res_cond is not None:
                with res_cond:
                    res_active.value = max(0, int(res_active.value) - 1)
                    res_bytes.value = max(0, int(res_bytes.value) - need)
                    res_cond.notify_all()
        stats.append(dict(
            source=i, pid=os.getpid(), wall=time.time() - t0, cpu=time.process_time() - c0,
            load=tm.get("load"), prepacked=tm.get("prepacked", 0),
            meta_only=bool(tm.get("plan_meta_only", False)), torch_threads=torch.get_num_threads(),
            os_threads=_os_threads(), omp=os.environ.get("OMP_NUM_THREADS"),
        ))


def _limited_put(index, path, tmp, base, planned, names, delete):
    tm = {}
    start, cpu = time.time(), time.process_time()
    done = _put_source(path, tmp, base, planned, tm, names, True, delete)
    tm.update(source=index, pid=os.getpid(), wall=time.time()-start, cpu=time.process_time()-cpu,
              torch_threads=torch.get_num_threads(), os_threads=_os_threads(), omp=os.environ.get("OMP_NUM_THREADS"))
    return done, tm


class _PoolPhase(str, Enum):
    INIT = "init"
    PLANNED = "planned"
    PUT_DONE = "put_done"
    CLOSED = "closed"


class WritePool:
    """Multi-process pool driving DirectWriter's two passes over work-directory source files."""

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
        self.names: set | None = None
        self.src: dict = {}
        self.futs: list = []
        self.stats: dict = {}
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
        with _thread_env(self.threads):
            futs = self.futs = (
                [self.ex.submit(_drain, job, self.sources, arg, None, None, src_bytes) for _ in range(self.nw)]
                if self.ex else []
            )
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
                            raise HxFormatError(
                                f"write pool ({job}): a pool process died (killed / out of memory?): {e}"
                            ) from None
                        raise e
                for f in futs:
                    got = f.result()
                    mine["res"].update(got["res"])
                    mine["stats"] += got["stats"]
                if sorted(mine["res"]) != list(range(len(self.sources))):
                    raise HxFormatError(
                        f"write pool ({job}): sources {sorted(set(range(len(self.sources))) - set(mine['res']))} not done"
                    )
                res["joined"] = mine["res"]
                self.stats[job] = sorted(mine["stats"], key=lambda s: s["source"])
                self.peak_resident[job] = int(self.peak_res_bytes.value)
            return self.names if job == "put" else {n for i in res["joined"] for n in res["joined"][i][1]}

        old = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            if job == "plan":
                self.w.plan_many(main(names))
            else:
                self.w.put_many(main(names))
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
        """Pass 1: plan every record into DirectWriter (before begin()); return record count."""
        if self._phase != _PoolPhase.INIT:
            raise HxFormatError(f"WritePool.plan() in phase {self._phase.value!r} (expected 'init')")
        got = self._run("plan", main, (self.w.names,))
        for i in range(len(self.sources)):
            self.src[i] = [self.w.plan_planned(*t) for t in got[i][0]]
        self.names = {n for i in got for n in got[i][1]}
        self._phase = _PoolPhase.PLANNED
        return len(self.w.entries)

    def _put_low_disk(self, main, tmp, plans, deletable):
        from fitq.format.disk_credits import disk_waves

        # Parent owns both budgets. A dead worker fails its future and cannot
        # strand another worker waiting for a credit it will never release.
        resident = _source_resident_bytes(self.sources, "put")
        waves = disk_waves(self.w, self.sources, self.src, deletable, resident,
                           self.max_resident_bytes, self.nw + 1, scale_with_free=True)
        got, stats, peak = {}, [], 0
        old = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            for wave in waves:
                peak = max(peak, sum(resident[i] for i in wave))
                args = [(i, self.sources[i], tmp, self.w.base, plans[i], self.w.names, i in deletable)
                        for i in wave]
                futures = [self.ex.submit(_limited_put, *a) for a in args[1:]]
                got[wave[0]], tm = _limited_put(*args[0])
                stats.append(tm)
                for i, future in zip(wave[1:], futures):
                    got[i], tm = future.result()
                    stats.append(tm)
            # Main records have reserved space and never overlap a source copy.
            self.w.put_many(main(lambda: self.names))
        finally:
            torch.set_num_threads(old)
        self.stats["put"] = stats
        self.peak_resident["put"] = peak
        return got

    def put(self, main, *, delete_sources=False):
        """Pass 2 (after begin(), before finish()): write every record into its shard at its final offset."""
        if self._phase != _PoolPhase.PLANNED:
            raise HxFormatError(f"WritePool.put() in phase {self._phase.value!r} (expected 'planned')")
        w = self.w
        if self.names is None or w._phase != _DirectPhase.WRITING:
            raise HxFormatError("WritePool.put() before plan() and DirectWriter.begin()")
        for sf in w._shard_fs:
            sf.flush()
        plans = {
            i: {n: (w.entries[n], w.sizes[n], w.hashes[n], w.offs[n], w.shard_map[n]) for n in self.src[i]}
            for i in self.src
        }
        dst_arg = [str(p) for p in w.shard_tmps]
        if delete_sources is True:
            del_indices: frozenset[int] = frozenset(range(len(self.sources)))
        elif delete_sources:
            del_paths = {str(Path(p).resolve()) for p in delete_sources}
            del_indices = frozenset(
                i for i, s in enumerate(self.sources) if str(Path(s).resolve()) in del_paths
            )
        else:
            del_indices = frozenset()
        if del_indices:
            got = self._put_low_disk(main, dst_arg, plans, del_indices)
        else:
            got = self._run("put", main, (dst_arg, w.base, plans, w.names, w.verify_prepacked, del_indices))
        for i in range(len(self.sources)):
            if sorted(got[i]) != sorted(self.src[i]):
                raise HxFormatError(
                    f"write pool: {self.sources[i]}: put {len(got[i])} records, planned {len(self.src[i])}"
                )
            for n in got[i]:
                w.put_done(n)
        self._phase = _PoolPhase.PUT_DONE

    def summary(self, job: str) -> str:
        """One line of a pass's stats per process."""
        per: dict = {}
        for s in self.stats.get(job, []):
            p = per.setdefault(
                s["pid"],
                dict(n=0, wall=0.0, cpu=0.0, load=0.0, tt=s["torch_threads"], ot=s["os_threads"], omp=s["omp"]),
            )
            p["n"] += 1
            p["wall"] += s["wall"]
            p["cpu"] += s["cpu"]
            p["load"] += s["load"] or 0.0
        return f"{job}: " + "; ".join(
            f"pid {pid}{' (main)' if pid == os.getpid() else ''}: {p['n']} sources {p['wall']:.0f}s cpu/wall "
            f"{p['cpu'] / max(p['wall'], 1e-9):.2f} load {p['load']:.0f}s torch_threads {p['tt']} os_threads {p['ot']} "
            f"OMP_NUM_THREADS {p['omp']}"
            for pid, p in sorted(per.items())
        )


def write(path, records: list, meta: dict, spool_dir=None, *, shard_bytes: int = 0, split_shard_groups: bool = True) -> dict:
    """Convenience wrapper: Writer(path, spool_dir or output parent, Names.of_meta(meta)), add every record, close(meta)."""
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
