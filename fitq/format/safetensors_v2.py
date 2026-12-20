# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 standard sharded safetensors container layout, header codec, and manifest helpers.

On-disk layout for FITQ 2.0 (``version = 2``, ``tile_order = "input_major"``):
  - ``model.safetensors`` (single-shard) or ``model-0000k-of-0000n.safetensors`` (multi-shard)
  - ``model.safetensors.index.json`` (standard Hugging Face ``metadata`` + ``weight_map``)
  - ``fitq_manifest.json`` (compact FITQ 2.0 canonical JSON manifest with format/model metadata,
    per-tensor records, ``tile_order: "input_major"``, part names, shard descriptors, and SHA-256s)
  - Tiny ``quantization_config`` block in ``config.json`` pointing to ``fitq_manifest.json``

Cross-platform zero-copy alignment invariants (Apple Silicon Metal ``newBufferWithBytesNoCopy``,
unified-memory GPUs, CPU SIMD, and discrete GPUs):
  1. Each safetensors JSON header is minimally space-padded so the binary data buffer starts on a
     256-byte boundary (``(8 + header_len) % 256 == 0``).
  2. Every quantized payload/scale tensor (``streams``, ``q``, ``s_row``, ``scales``) and every tensor
     of ``>= 256`` bytes starts on a 256-byte boundary. Tensors whose byte size is a multiple of 256
     are placed first (zero pad tensors needed); non-multiple large/quantized tensors receive tiny
     zero-filled ``__fitq_pad_<i>`` ``U8`` tensors; tiny odd tensors (``< 256`` B) are grouped at
     shard end.
  3. Each shard's total file size is padded to a 16 KiB (``16,384``-byte) multiple via a final
     zero-filled ``__fitq_shard_pad`` ``U8`` tensor when needed.
"""
from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any

MANIFEST_NAME = "fitq_manifest.json"
SAFETENSORS_EXT = ".safetensors"
SAFETENSORS_SINGLE_NAME = "model.safetensors"
SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"
TILE_ORDER_V2 = "input_major"
ALIGN_V2 = 256
SHARD_ALIGN_V2 = 16384
PAD_TENSOR_PREFIX = "__fitq_pad_"
SHARD_PAD_TENSOR = "__fitq_shard_pad"
QUANT_METHOD = "fitq"

_ALIGNED_PART_SUFFIXES = (".streams", ".q", ".s_row", ".scales")
_SAFETENSORS_SHARD_RE = re.compile(r"^[A-Za-z0-9_.\-]+\.safetensors$")


def _needs_align_256(st_name: str, nbytes: int, force_align_256: bool = False) -> bool:
    """True when a safetensors entry must start on a 256-byte boundary (shared writer/reader rule)."""
    return bool(force_align_256) or nbytes >= ALIGN_V2 or st_name.endswith(_ALIGNED_PART_SUFFIXES)


def is_pad_tensor_name(st_name: str) -> bool:
    """True for internal zero-filled alignment padding tensors inside FITQ 2.0 safetensors shards."""
    return st_name == SHARD_PAD_TENSOR or st_name.startswith(PAD_TENSOR_PREFIX)


def quantization_config_dict(snapshot: str = "2.0-dev", manifest: str = MANIFEST_NAME) -> dict[str, str]:
    """Tiny ``quantization_config`` object embedded in ``config.json`` (never dumps per-tensor lists)."""
    return {
        "quant_method": QUANT_METHOD,
        "version": str(snapshot),
        "tile_order": TILE_ORDER_V2,
        "manifest": str(manifest),
    }


def render_config_with_quantization_config(
    raw_config_bytes: bytes,
    *,
    snapshot: str = "2.0-dev",
    manifest: str = MANIFEST_NAME,
) -> bytes:
    """Return ``config.json`` UTF-8 bytes with the compact ``quantization_config`` block injected."""
    doc = json.loads(raw_config_bytes.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("config.json root must be a JSON object")
    doc["quantization_config"] = quantization_config_dict(snapshot=snapshot, manifest=manifest)
    return (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def inject_quantization_config(
    config_path: Path | str,
    *,
    snapshot: str = "2.0-dev",
    manifest: str = MANIFEST_NAME,
) -> dict[str, Any]:
    """Atomically inject compact ``quantization_config`` into ``config.json`` and return its ``source_files`` entry."""
    import hashlib
    import os

    p = Path(config_path)
    out_b = render_config_with_quantization_config(p.read_bytes(), snapshot=snapshot, manifest=manifest)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_bytes(out_b)
    os.replace(tmp, p)
    return {"bytes": len(out_b), "sha256": hashlib.sha256(out_b).hexdigest()}


def safetensors_part_spec(
    name: str,
    entry: dict[str, Any],
    part_name: str,
    *,
    snapshot: str = "2.0-dev",
) -> tuple[str, str, list[int], int, bool]:
    """Map a logical FITQ 2.0 ``(tensor_name, entry, part_name)`` to its standard safetensors descriptor.

    Returns ``(st_name, st_dtype, st_shape, nbytes, force_align_256)``.
    """
    from fitq.format.header import (
        DTYPE_ITEMSIZE,
        FORMAT_VERSION_20,
        TILE,
        HxFormatError,
        entry_code_params,
        words_per_stream,
    )
    from fitq.format.tables import row_words

    kind = entry["kind"]
    shape = entry["shape"]

    if kind == "exact":
        if part_name != "data":
            raise HxFormatError(f"{name}: unexpected exact part {part_name!r}")
        dt = entry["dtype"]
        if dt not in DTYPE_ITEMSIZE:
            raise HxFormatError(f"{name}: unknown exact dtype {dt!r}")
        sh = [int(x) for x in shape]
        nb = math.prod(sh) * DTYPE_ITEMSIZE[dt]
        return name, dt, sh, nb, _needs_align_256(name, nb)

    if kind == "signs":
        if part_name != "bits":
            raise HxFormatError(f"{name}: unexpected signs part {part_name!r}")
        nw = (int(entry["n"]) + 31) // 32
        nb = 4 * nw
        return f"{name}.signs", "U32", [nw], nb, nb >= ALIGN_V2

    if kind == "packed":
        N, K = int(shape[0]), int(shape[1])
        if part_name == "streams":
            _, _, kS, V, _ = entry_code_params(entry, snapshot=snapshot, version=FORMAT_VERSION_20)
            W = words_per_stream(V, kS)
            sh = [K // TILE, N // TILE, W]
            return f"{name}.streams", "U32", sh, sh[0] * sh[1] * W * 4, True
        if part_name == "s_row":
            return f"{name}.s_row", "F32", [N], 4 * N, True
        if part_name == "out_signs":
            nw = (N + 31) // 32
            nb = 4 * nw
            return f"{name}.out_signs", "U32", [nw], nb, nb >= ALIGN_V2
        raise HxFormatError(f"{name}: unexpected packed part {part_name!r}")

    if kind == "plain8":
        N, K = int(shape[0]), int(shape[1])
        if part_name == "u8":
            return f"{name}.q", "U8", [N, K], N * K, True
        if part_name == "s_row":
            return f"{name}.s_row", "F32", [N], 4 * N, True
        if part_name == "out_signs":
            nw = (N + 31) // 32
            nb = 4 * nw
            return f"{name}.out_signs", "U32", [nw], nb, nb >= ALIGN_V2
        raise HxFormatError(f"{name}: unexpected plain8 part {part_name!r}")

    if kind == "int8row":
        R, d = int(shape[0]), int(shape[1])
        if part_name == "u8":
            return f"{name}.q", "U8", [R, d], R * d, True
        if part_name == "scale":
            return f"{name}.scales", "F16", [R], 2 * R, True
        raise HxFormatError(f"{name}: unexpected int8row part {part_name!r}")

    if kind == "packedrow":
        R, d = int(shape[0]), int(shape[1])
        if part_name == "streams":
            _, _, kS, V, _ = entry_code_params(entry, snapshot=snapshot, version=FORMAT_VERSION_20)
            rw = row_words(d, V, kS)
            return f"{name}.streams", "U32", [R, rw], 4 * R * rw, True
        if part_name == "scale":
            return f"{name}.scales", "F16", [R], 2 * R, True
        raise HxFormatError(f"{name}: unexpected packedrow part {part_name!r}")

    raise HxFormatError(f"{name}: unsupported FITQ 2.0 tensor kind {kind!r}")


def safetensors_part_map_for_entry(name: str, entry: dict[str, Any], *, snapshot: str = "2.0-dev") -> dict[str, str]:
    """Return canonical ``{logical_part_name: st_tensor_name}`` for a FITQ 2.0 tensor entry."""
    from fitq.format.header import FORMAT_VERSION_20, part_sizes

    ps = part_sizes(entry, version=FORMAT_VERSION_20, snapshot=snapshot)
    out: dict[str, str] = {}
    for pname in sorted(ps):
        st_name, _, _, _, _ = safetensors_part_spec(name, entry, pname, snapshot=snapshot)
        out[pname] = st_name
    return out


def _encode_padded_st_header(hdr_dict: dict[str, Any]) -> bytes:
    """Serialize safetensors header JSON padded minimally with spaces so ``(8 + len) % 256 == 0``."""
    from fitq.format.header import canonical_json

    raw = canonical_json(hdr_dict).encode("utf-8")
    pad = (ALIGN_V2 - ((8 + len(raw)) % ALIGN_V2)) % ALIGN_V2
    return raw + b" " * pad


def build_safetensors_shard_layout(
    items: list[tuple[str, str, str, str, list[int], int, bool]],
    *,
    snapshot: str = "2.0-dev",
    manifest_name: str = MANIFEST_NAME,
) -> dict[str, Any]:
    """Deterministically lay out one FITQ 2.0 safetensors shard with 256 B tensor alignment and 16 KiB shard size.

    Args:
        items: ``[(logical_name, part_name, st_name, st_dtype, st_shape, nbytes, force_align_256), ...]``

    Returns dict with keys:
        - ``header_prefix``: ``u64_le(header_len) + padded_header_bytes`` (length = ``data_offset``, ``% 256 == 0``)
        - ``data_offset``: byte offset of binary data buffer (``% 256 == 0``)
        - ``total_bytes``: exact shard file size (``% 16384 == 0``)
        - ``part_abs_offsets``: ``{(logical_name, part_name): abs_file_offset}``
        - ``st_header``: dict written into the safetensors JSON header
        - ``weight_names``: sorted list of real (non-padding) safetensors tensor names in this shard
        - ``payload_bytes``: sum of real (non-padding) tensor byte counts in this shard
        - ``pad_spans``: ``[(abs_start, abs_end, pad_name), ...]``
    """
    from fitq.format.header import HxFormatError

    seen_st: set[str] = set()
    for _ln, _pn, st_name, _dt, _sh, nb, _fa in items:
        if not st_name or st_name == "__metadata__" or is_pad_tensor_name(st_name):
            raise HxFormatError(f"illegal FITQ 2.0 safetensors tensor name {st_name!r}")
        if st_name in seen_st:
            raise HxFormatError(f"duplicate safetensors tensor name {st_name!r} in shard")
        if nb < 0:
            raise HxFormatError(f"negative tensor byte count {nb} for {st_name!r}")
        seen_st.add(st_name)

    # 3-bucket deterministic layout:
    #   Bucket 1: exact 256-byte multiples (0 pad tensors needed!)
    #   Bucket 2: non-multiples that require 256-byte alignment (quantized weights/scales, aligned suffixes, or >= 256 B)
    #   Bucket 3: tiny odd tensors (< 256 B, grouped contiguously at shard end)
    b1 = sorted((it for it in items if it[5] % ALIGN_V2 == 0), key=lambda it: it[2])
    b2 = sorted((it for it in items if it[5] % ALIGN_V2 != 0 and _needs_align_256(it[2], it[5], it[6])), key=lambda it: it[2])
    b3 = sorted((it for it in items if it[5] % ALIGN_V2 != 0 and not _needs_align_256(it[2], it[5], it[6])), key=lambda it: it[2])

    st_hdr_base: dict[str, Any] = {
        "__metadata__": {
            "format": QUANT_METHOD,
            "manifest": str(manifest_name),
            "tile_order": TILE_ORDER_V2,
            "version": str(snapshot),
        }
    }
    rel_offsets: dict[tuple[str, str], int] = {}
    rel_pad_spans: list[tuple[int, int, str]] = []
    pos = 0
    pad_idx = 0
    payload_bytes = 0

    for bucket, require_align in ((b1, True), (b2, True), (b3, False)):
        for ln, pn, st_name, st_dtype, st_shape, nb, _fa in bucket:
            if require_align and (pos % ALIGN_V2) != 0:
                pad_n = ALIGN_V2 - (pos % ALIGN_V2)
                pname = f"{PAD_TENSOR_PREFIX}{pad_idx}"
                pad_idx += 1
                st_hdr_base[pname] = {
                    "dtype": "U8",
                    "shape": [pad_n],
                    "data_offsets": [pos, pos + pad_n],
                }
                rel_pad_spans.append((pos, pos + pad_n, pname))
                pos += pad_n
            st_hdr_base[st_name] = {
                "dtype": st_dtype,
                "shape": list(st_shape),
                "data_offsets": [pos, pos + nb],
            }
            rel_offsets[(ln, pn)] = pos
            pos += nb
            payload_bytes += nb

    data_end = pos

    # Solve fixed-point shard tail padding so total shard file size is a strict multiple of 16 KiB.
    hdr0 = _encode_padded_st_header(st_hdr_base)
    tot0 = 8 + len(hdr0) + data_end
    final_hdr_dict: dict[str, Any] | None = None
    final_hdr_bytes: bytes | None = None
    spad_final = 0

    if tot0 % SHARD_ALIGN_V2 == 0:
        final_hdr_dict = st_hdr_base
        final_hdr_bytes = hdr0
        spad_final = 0
    else:
        for extra_pages in (0, 1, 2):
            spad = ((SHARD_ALIGN_V2 - (tot0 % SHARD_ALIGN_V2)) % SHARD_ALIGN_V2) + extra_pages * SHARD_ALIGN_V2
            if spad == 0:
                spad = SHARD_ALIGN_V2
            for _ in range(8):
                cand = dict(st_hdr_base)
                cand[SHARD_PAD_TENSOR] = {
                    "dtype": "U8",
                    "shape": [spad],
                    "data_offsets": [data_end, data_end + spad],
                }
                hb = _encode_padded_st_header(cand)
                tot = 8 + len(hb) + data_end + spad
                if tot % SHARD_ALIGN_V2 == 0:
                    final_hdr_dict = cand
                    final_hdr_bytes = hb
                    spad_final = spad
                    break
                base_rem = (8 + len(hb) + data_end) % SHARD_ALIGN_V2
                need = (SHARD_ALIGN_V2 - base_rem) % SHARD_ALIGN_V2
                spad_next = need + extra_pages * SHARD_ALIGN_V2
                if spad_next == 0:
                    spad_next = SHARD_ALIGN_V2
                if spad_next == spad:
                    break
                spad = spad_next
            if final_hdr_bytes is not None:
                break

    if final_hdr_bytes is None or final_hdr_dict is None:
        raise HxFormatError(f"internal: failed to converge 16 KiB shard alignment for data_end={data_end}")

    data_offset = 8 + len(final_hdr_bytes)
    total_bytes = data_offset + data_end + spad_final
    if (data_offset % ALIGN_V2) != 0 or (total_bytes % SHARD_ALIGN_V2) != 0:
        raise HxFormatError(
            f"internal: alignment invariant violated (data_offset={data_offset}, total_bytes={total_bytes})"
        )

    pad_spans = [(data_offset + s, data_offset + e, pn) for s, e, pn in rel_pad_spans]
    if spad_final > 0:
        pad_spans.append((data_offset + data_end, data_offset + data_end + spad_final, SHARD_PAD_TENSOR))

    return {
        "header_prefix": struct.pack("<Q", len(final_hdr_bytes)) + final_hdr_bytes,
        "data_offset": data_offset,
        "total_bytes": total_bytes,
        "part_abs_offsets": {k: data_offset + v for k, v in rel_offsets.items()},
        "st_header": final_hdr_dict,
        "weight_names": sorted(seen_st),
        "payload_bytes": payload_bytes,
        "pad_spans": pad_spans,
    }


def plan_safetensors_shards(
    entries: dict[str, dict[str, Any]],
    sizes: dict[str, dict[str, int]],
    *,
    shard_bytes: int = 0,
    stem: str = "model",
    split_groups: bool = True,
    snapshot: str = "2.0-dev",
    manifest_name: str = MANIFEST_NAME,
) -> dict[str, Any]:
    """Deterministically plan FITQ 2.0 safetensors shards (single or multi-shard) with full alignment.

    Returns dict with:
      - ``shards_meta``: list of ``{"file": ..., "bytes": ..., "data_offset": ..., ["group": ...]}``
        (``"sha256"`` is populated once shard bytes are written)
      - ``shard_layouts``: list of per-shard layout dicts from :func:`build_safetensors_shard_layout`
      - ``shard_map``: ``{logical_tensor_name: shard_idx}``
      - ``offs``: ``{logical_tensor_name: {logical_part_name: abs_file_offset_in_shard}}``
      - ``weight_map``: ``{st_tensor_name: shard_filename}``
      - ``total_payload_bytes``: int
      - ``index_bytes``: canonical ``model.safetensors.index.json`` UTF-8 bytes
      - ``index_name``: ``f"{clean_stem}.safetensors.index.json"``
    """
    from fitq.format.header import SHARD_GROUP_ORDER, HxFormatError, _int, classify_shard_group

    clean_stem = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(stem or "model"))
    if not clean_stem or clean_stem in (".", ".."):
        clean_stem = "model"

    if shard_bytes < 0 or not _int(shard_bytes):
        raise HxFormatError(f"shard_bytes must be a non-negative int, got {shard_bytes!r}")

    bins: list[tuple[str | None, list[str]]] = []
    if shard_bytes == 0:
        bins.append((None, sorted(entries)))
    else:
        if split_groups:
            buckets: dict[str, list[str]] = {g: [] for g in SHARD_GROUP_ORDER}
            for name in sorted(entries):
                g = classify_shard_group(name, entries[name])
                buckets.setdefault(g, []).append(name)
            active_groups = [g for g in SHARD_GROUP_ORDER if buckets.get(g)]
            for g in sorted(buckets):
                if g not in active_groups and buckets[g]:
                    active_groups.append(g)
        else:
            buckets = {"shard": sorted(entries)}
            active_groups = ["shard"]

        for grp in active_groups:
            ordered = sorted(buckets[grp], key=lambda n: (int(entries[n].get("layer", -1)), n))
            cur_bin: list[str] = []
            cur_bytes = 0
            for name in ordered:
                t_bytes = sum(int(nb) for nb in sizes[name].values())
                next_bytes = cur_bytes + t_bytes if cur_bin else t_bytes
                if cur_bin and next_bytes > shard_bytes:
                    bins.append((grp if split_groups else None, cur_bin))
                    cur_bin = [name]
                    cur_bytes = t_bytes
                else:
                    cur_bin.append(name)
                    cur_bytes = next_bytes
            if cur_bin:
                bins.append((grp if split_groups else None, cur_bin))

    n_shards = len(bins)
    shards_meta: list[dict[str, Any]] = []
    shard_layouts: list[dict[str, Any]] = []
    shard_map: dict[str, int] = {}
    offs: dict[str, dict[str, int]] = {}
    weight_map: dict[str, str] = {}
    total_payload_bytes = 0

    for si, (grp, tnames) in enumerate(bins):
        fname = (
            f"{clean_stem}{SAFETENSORS_EXT}"
            if n_shards == 1
            else f"{clean_stem}-{si + 1:05d}-of-{n_shards:05d}{SAFETENSORS_EXT}"
        )
        items: list[tuple[str, str, str, str, list[int], int, bool]] = []
        for tn in sorted(tnames):
            shard_map[tn] = si
            ent = entries[tn]
            for pn in sorted(sizes[tn]):
                st_name, st_dt, st_sh, st_nb, force_a = safetensors_part_spec(tn, ent, pn, snapshot=snapshot)
                if st_nb != int(sizes[tn][pn]):
                    raise HxFormatError(
                        f"{tn}.{pn}: size {sizes[tn][pn]} B != safetensors spec size {st_nb} B"
                    )
                items.append((tn, pn, st_name, st_dt, st_sh, st_nb, force_a))
        lay = build_safetensors_shard_layout(items, snapshot=snapshot, manifest_name=manifest_name)
        shard_layouts.append(lay)
        for (tn, pn), abs_off in lay["part_abs_offsets"].items():
            offs.setdefault(tn, {})[pn] = abs_off
        for st_name in lay["weight_names"]:
            if st_name in weight_map:
                raise HxFormatError(f"duplicate safetensors weight_map key {st_name!r}")
            weight_map[st_name] = fname
        total_payload_bytes += int(lay["payload_bytes"])
        sm: dict[str, Any] = {
            "file": fname,
            "bytes": int(lay["total_bytes"]),
            "data_offset": int(lay["data_offset"]),
        }
        if grp is not None:
            sm["group"] = grp
        shards_meta.append(sm)

    index_name = f"{clean_stem}{SAFETENSORS_EXT}.index.json"
    index_bytes = build_safetensors_index(weight_map, total_payload_bytes, snapshot=snapshot)
    return {
        "shards_meta": shards_meta,
        "shard_layouts": shard_layouts,
        "shard_map": shard_map,
        "offs": offs,
        "weight_map": weight_map,
        "total_payload_bytes": total_payload_bytes,
        "index_bytes": index_bytes,
        "index_name": index_name,
    }


def build_safetensors_index(
    weight_map: dict[str, str],
    total_size: int,
    *,
    snapshot: str = "2.0-dev",
) -> bytes:
    """Build standard Hugging Face ``model.safetensors.index.json`` UTF-8 bytes."""
    doc = {
        "metadata": {
            "format": QUANT_METHOD,
            "tile_order": TILE_ORDER_V2,
            "total_size": int(total_size),
            "version": str(snapshot),
        },
        "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
    }
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def check_safetensors_index(
    index_path: Path,
    expected_weight_map: dict[str, str],
    what: str,
) -> None:
    """Validate ``model.safetensors.index.json`` against the manifest's expected tensor -> shard mapping."""
    from fitq.format.header import HxFormatError

    if not index_path.is_file():
        raise HxFormatError(f"{what}: missing safetensors index file {index_path.name!r}")
    try:
        doc = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise HxFormatError(f"{what}: unreadable {index_path.name}: {e}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("weight_map"), dict) or not isinstance(doc.get("metadata"), dict):
        raise HxFormatError(f"{what}: {index_path.name} must contain 'metadata' and 'weight_map' objects")
    wm = doc["weight_map"]
    if wm != expected_weight_map:
        missing = sorted(set(expected_weight_map) - set(wm))
        extra = sorted(set(wm) - set(expected_weight_map))
        diff = sorted(k for k in (set(expected_weight_map) & set(wm)) if wm[k] != expected_weight_map[k])
        raise HxFormatError(
            f"{what}: {index_path.name} weight_map mismatch "
            f"(missing={missing[:3]}, extra={extra[:3]}, wrong_shard={diff[:3]})"
        )


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def read_safetensors_header(
    f,
    file_size: int,
    what: str,
    *,
    require_fitq_alignment: bool = True,
) -> tuple[int, dict[str, Any], list[tuple[int, int, str]]]:
    """Parse and strictly validate a FITQ 2.0 safetensors shard header.

    Returns ``(data_offset, st_header_dict, pad_spans)`` where ``pad_spans`` are ``(abs_start, abs_end, name)``.
    """
    from fitq.format.header import DTYPE_ITEMSIZE, HxFormatError, _int, _refuse_constant

    if file_size < 8:
        raise HxFormatError(f"{what}: safetensors shard shorter than 8 bytes ({file_size} B)")
    if require_fitq_alignment and (file_size % SHARD_ALIGN_V2) != 0:
        raise HxFormatError(
            f"{what}: safetensors shard size {file_size} B is not a multiple of {SHARD_ALIGN_V2} B (16 KiB)"
        )
    f.seek(0)
    hlen = struct.unpack("<Q", f.read(8))[0]
    if hlen == 0 or 8 + hlen > file_size:
        raise HxFormatError(f"{what}: invalid safetensors header length {hlen} for file size {file_size}")
    data_offset = 8 + hlen
    if require_fitq_alignment and (data_offset % ALIGN_V2) != 0:
        raise HxFormatError(
            f"{what}: safetensors data buffer offset {data_offset} is not {ALIGN_V2}-byte aligned"
        )
    raw = f.read(hlen)
    try:
        hdr = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup_pairs, parse_constant=_refuse_constant)
    except (UnicodeDecodeError, ValueError) as e:
        raise HxFormatError(f"{what}: invalid safetensors header JSON: {e}") from None
    if not isinstance(hdr, dict):
        raise HxFormatError(f"{what}: safetensors header must be a JSON object")

    if require_fitq_alignment:
        meta = hdr.get("__metadata__")
        if not isinstance(meta, dict) or meta.get("format") != QUANT_METHOD:
            raise HxFormatError(f"{what}: safetensors __metadata__ missing format='{QUANT_METHOD}'")
        if meta.get("tile_order") != TILE_ORDER_V2:
            raise HxFormatError(
                f"{what}: safetensors __metadata__.tile_order {meta.get('tile_order')!r} != {TILE_ORDER_V2!r}"
            )

    data_len = file_size - data_offset
    spans: list[tuple[int, int, str, bool]] = []
    pad_spans: list[tuple[int, int, str]] = []

    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(v, dict):
            raise HxFormatError(f"{what}: safetensors entry {k!r} is not an object")
        dt = v.get("dtype")
        sh = v.get("shape")
        offs = v.get("data_offsets")
        if not isinstance(dt, str) or dt not in DTYPE_ITEMSIZE:
            raise HxFormatError(f"{what}: safetensors entry {k!r} has invalid dtype {dt!r}")
        if not isinstance(sh, list) or not all(_int(x) and x >= 0 for x in sh):
            raise HxFormatError(f"{what}: safetensors entry {k!r} has invalid shape {sh!r}")
        if not (isinstance(offs, list) and len(offs) == 2 and _int(offs[0]) and _int(offs[1]) and 0 <= offs[0] <= offs[1] <= data_len):
            raise HxFormatError(f"{what}: safetensors entry {k!r} has invalid data_offsets {offs!r} (data_len={data_len})")
        want_nb = math.prod(sh) * DTYPE_ITEMSIZE[dt]
        got_nb = int(offs[1]) - int(offs[0])
        if got_nb != want_nb:
            raise HxFormatError(f"{what}: safetensors entry {k!r} byte span {got_nb} != shape*itemsize {want_nb}")
        is_pad = is_pad_tensor_name(k)
        if is_pad:
            if dt != "U8" or len(sh) != 1:
                raise HxFormatError(f"{what}: padding tensor {k!r} must be 1D U8, got {dt} {sh}")
            pad_spans.append((data_offset + int(offs[0]), data_offset + int(offs[1]), k))
        elif require_fitq_alignment:
            must_align = got_nb >= ALIGN_V2 or k.endswith(_ALIGNED_PART_SUFFIXES)
            if must_align and (int(offs[0]) % ALIGN_V2) != 0:
                raise HxFormatError(
                    f"{what}: safetensors tensor {k!r} at offset {offs[0]} is not {ALIGN_V2}-byte aligned"
                )
        spans.append((int(offs[0]), int(offs[1]), k, is_pad))

    spans.sort(key=lambda x: (x[0], x[1]))
    pos = 0
    for s, e, k, _ in spans:
        if s != pos:
            raise HxFormatError(
                f"{what}: safetensors tensor {k!r} starts at {s}, expected contiguous offset {pos}"
            )
        pos = e
    if pos != data_len:
        raise HxFormatError(
            f"{what}: safetensors tensors end at {pos}, expected data buffer size {data_len}"
        )

    return data_offset, hdr, pad_spans


def read_manifest_text(path: Path | str) -> tuple[int, dict[str, Any], bytes]:
    """Read and validate a FITQ 2.0 canonical ``fitq_manifest.json`` file.

    Returns ``(len(text), manifest_dict, raw_ascii_bytes)``.
    """
    from fitq.format.header import (
        FORMAT_NAME,
        FORMAT_VERSION_20,
        HxFormatError,
        _int,
        _refuse_constant,
        canonical_json,
    )

    p = Path(path)
    what = str(p)
    try:
        text = p.read_bytes()
    except OSError as e:
        raise HxFormatError(f"{what}: cannot read manifest: {e}") from None
    try:
        hdr = json.loads(text.decode("utf-8"), object_pairs_hook=_no_dup_pairs, parse_constant=_refuse_constant)
    except (UnicodeDecodeError, ValueError) as e:
        raise HxFormatError(f"{what}: manifest is not valid UTF-8 JSON: {e}") from None
    if not isinstance(hdr, dict) or canonical_json(hdr).encode("ascii") != text:
        raise HxFormatError(f"{what}: manifest JSON is not in canonical form")
    want_top = {"format", "meta", "tensors", "tile_order", "version"}
    if set(hdr) != want_top:
        raise HxFormatError(f"{what}: manifest top-level keys {sorted(hdr)}, expected {sorted(want_top)}")
    if hdr["format"] != FORMAT_NAME or not _int(hdr["version"]) or hdr["version"] != FORMAT_VERSION_20:
        raise HxFormatError(
            f"{what}: manifest format {hdr['format']!r} version {hdr['version']!r}, expected {FORMAT_NAME!r} v{FORMAT_VERSION_20}"
        )
    if hdr["tile_order"] != TILE_ORDER_V2:
        raise HxFormatError(f"{what}: manifest tile_order {hdr['tile_order']!r}, expected {TILE_ORDER_V2!r}")
    if not isinstance(hdr["meta"], dict) or not isinstance(hdr["tensors"], dict) or not hdr["tensors"]:
        raise HxFormatError(f"{what}: manifest meta / tensors must be objects, tensors non-empty")
    return len(text), hdr, text


def index_name_for_shards(shards_meta: list[dict[str, Any]]) -> str:
    """Derive ``<stem>.safetensors.index.json`` from ``meta.shards[0]['file']``."""
    fn = str(shards_meta[0]["file"])
    m = re.match(r"^(.+?)-\d{5}-of-\d{5}\.safetensors$", fn)
    if m:
        return f"{m.group(1)}{SAFETENSORS_EXT}.index.json"
    if fn.endswith(SAFETENSORS_EXT):
        return f"{fn[:-len(SAFETENSORS_EXT)]}{SAFETENSORS_EXT}.index.json"
    return SAFETENSORS_INDEX_NAME
