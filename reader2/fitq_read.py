#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Independent reference reader for the FITQ weight file format (written from FORMAT.md alone)."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import resource
import struct
import sys
import time

import numpy as np

from fitq_codec import (CODE_TYPES, CODE_TYPES_V2, DTYPES, F32, F64, check_ring_pad_bits, code_type_for_record,
                        decode_rings, exact_to_f32, f16_bits_to_f32, logical_weights_sha256_v2, packed_rows_q,
                        q_to_weight, row_words, run_vectors, run_vectors_v2, sign_bits, tiles_to_matrix, unrotate)
from fitq_golden import GOLDEN_FORMAT, check_golden, golden_class, jnum

# §3.1: the only places the format's name appears.
FORMAT_MAGIC = "FITQ"
FORMAT_NAME = "FITQ"
FILE_EXTENSION = ".fitq"
MANIFEST_NAME = "fitq_manifest.json"
SAFETENSORS_EXT = ".safetensors"
TILE_ORDER_V2 = "input_major"
ALIGN_V2 = 256
SHARD_ALIGN_V2 = 16384
PAD_TENSOR_PREFIX = "__fitq_pad_"
SHARD_PAD_TENSOR = "__fitq_shard_pad"
_ALIGNED_PART_SUFFIXES = (".streams", ".q", ".s_row", ".scales")
KNOWN_REQUIRED_FEATURES_V2 = frozenset()
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _is_pad_st_name(name: str) -> bool:
    return name == SHARD_PAD_TENSOR or name.startswith(PAD_TENSOR_PREFIX)


def _index_name_for_shards(shards: list) -> str:
    fn = str(shards[0]["file"])
    m = re.match(r"^(.+?)-\d{5}-of-\d{5}\.safetensors$", fn)
    if m:
        return f"{m.group(1)}{SAFETENSORS_EXT}.index.json"
    if fn.endswith(SAFETENSORS_EXT):
        return f"{fn[:-len(SAFETENSORS_EXT)]}{SAFETENSORS_EXT}.index.json"
    return "model.safetensors.index.json"


class Refused(Exception):
    """The file breaks a rule of §11.1 (or of meta.source_files); the message names the field."""


def refuse(field: str, why: str):
    raise Refused(f"{field}: {why}")


class Unknown(Exception):
    """A record this reader does not know (§11.1 per-record rule): skipped unless needed."""

    def __init__(self, field: str, why: str):
        super().__init__(f"{field}: {why}")
        self.field, self.why = field, why


# Stored-byte spans of the header (§4.2.1): no re-encode. Decoded as latin-1 so string indices equal byte offsets.
_DEC = json.JSONDecoder()


def _ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    return i


def object_spans(s: str, i: int) -> dict:
    """{key: (start, end)} byte spans of the member values of the JSON object at s[i] (s: latin-1 text)."""
    if s[i] != "{":
        raise ValueError("object expected")
    out, i = {}, _ws(s, i + 1)
    if s[i] == "}":
        return out
    while True:
        key, i = _DEC.raw_decode(s, i)
        i = _ws(s, i)
        if s[i] != ":":
            raise ValueError("':' expected")
        a = _ws(s, i + 1)
        _, b = _DEC.raw_decode(s, a)
        out[key] = (a, b)
        i = _ws(s, b)
        if s[i] == "}":
            return out
        if s[i] != ",":
            raise ValueError("',' or '}' expected")
        i = _ws(s, i + 1)


def _pairs_no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def _bad_constant(name):
    raise ValueError(f"non-JSON constant {name}")


def _is_int(x):
    return type(x) is int


def _is_pow2(x):
    return _is_int(x) and x >= 1 and (x & (x - 1)) == 0


def _align64(x):
    return (x + 63) // 64 * 64


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


COMMON = {"kind", "layer", "role", "shape", "parts"}
KIND_KEYS = {
    "packed": {"code", "effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in"},
    "plain8": {"rot_in", "rot_out", "sign_in"},
    "int8row": set(),
    "packedrow": {"code", "effort", "unit", "centre", "L", "kS", "V"},
    "exact": {"dtype"},
    "signs": {"n", "block"},
}
KIND_KEYS_V2 = {
    "packed": {"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"},
    "plain8": {"rot_in", "rot_out", "sign_in"},
    "int8row": set(),
    "packedrow": {"code", "effort", "unit"},
    "exact": {"dtype"},
    "signs": {"n", "block"},
}
TABLE_KINDS = ("int8row", "packedrow")
MATRIX_KINDS = ("packed", "plain8")


class FitqFile:
    """Open a FITQ 1.0 .fitq file/folder or a FITQ 2.0 safetensors folder/fitq_manifest.json; every check runs on open."""

    def __init__(self, path: str, magic: str = FORMAT_MAGIC, verify_hashes: bool = True, need=None,
                 allow_trim: bool = False):
        """need: None = every record is needed (reference reader); else callable(name, record) -> bool naming the
        records the caller needs. Unknown records not needed are skipped and listed in self.skipped."""
        self.is_folder = os.path.isdir(path)
        if self.is_folder:
            self.folder = path
            man = os.path.join(path, MANIFEST_NAME)
            fitqs = sorted(
                fn for fn in os.listdir(path)
                if fn.endswith(FILE_EXTENSION) and os.path.isfile(os.path.join(path, fn))
            )
            if os.path.isfile(man) and fitqs:
                refuse("folder", f"ambiguous FITQ folder: contains both {MANIFEST_NAME} and {fitqs}")
            elif os.path.isfile(man):
                self.path = man
            elif len(fitqs) == 1:
                self.path = os.path.join(path, fitqs[0])
            elif len(fitqs) >= 2:
                refuse("folder", f"ambiguous FITQ folder: multiple .fitq files ({fitqs})")
            else:
                refuse("folder", f"no {MANIFEST_NAME} or .fitq file in {path}")
        else:
            self.folder, self.path = os.path.dirname(os.path.abspath(path)), path
            if self.path.endswith(SAFETENSORS_EXT) and os.path.isfile(os.path.join(self.folder, MANIFEST_NAME)):
                self.path = os.path.join(self.folder, MANIFEST_NAME)
        self.magic = magic
        self.size = os.path.getsize(self.path)
        self.required_features = []
        self.shards = []
        self._shard_mmaps = []
        self._shard_st_headers = []
        self._shard_data_offsets = []
        self._v2_part_locs = {}
        self.tile_order = "row_major"

        if os.path.basename(self.path) == MANIFEST_NAME or self.path.endswith(".json"):
            self._init_v2_safetensors(verify_hashes=verify_hashes, need=need, allow_trim=allow_trim)
            return

        with open(self.path, "rb") as f:
            pre = f.read(16)
            if len(pre) < 16:
                refuse("prefix", "file shorter than 16 bytes")
            if pre[:4] != magic.encode("ascii"):
                refuse("magic", f"{pre[:4]!r} != {magic!r}")
            (cver,) = struct.unpack("<I", pre[4:8])
            if cver != 1:
                refuse("container version", f"{cver} != 1 (FITQ 2.0 uses {MANIFEST_NAME} + safetensors)")
            (H,) = struct.unpack("<Q", pre[8:16])
            if (16 + H) % 64 != 0:
                refuse("header length", f"16 + {H} is not a multiple of 64")
            if 16 + H > self.size:
                refuse("header length", f"16 + {H} runs past the end of the file ({self.size})")
            raw = f.read(H)
        self.version = cver
        self.is_v2 = False
        self.H = H
        text = raw.rstrip(b" ")
        if _align64(16 + len(text)) - 16 != H:
            refuse("header padding", f"H = {H} is not minimal for a {len(text)}-byte JSON text")
        try:
            stext = text.decode("utf-8")
            hdr = json.loads(stext, object_pairs_hook=_pairs_no_dup, parse_constant=_bad_constant)
        except (UnicodeDecodeError, ValueError) as e:
            refuse("header JSON", str(e))
        if type(hdr) is not dict:
            refuse("header", "not a JSON object")
        self.text = text
        if set(hdr) != {"format", "meta", "tensors", "version"}:
            refuse("header keys", f"{sorted(hdr)} != ['format', 'meta', 'tensors', 'version']")
        if hdr["format"] != magic:
            refuse("format", f"{hdr['format']!r} != {magic!r}")
        if not _is_int(hdr["version"]) or hdr["version"] != cver:
            refuse("version", f"{hdr['version']!r} != {cver}")
        if type(hdr["tensors"]) is not dict or not hdr["tensors"]:
            refuse("tensors", "missing, not an object, or empty")
        if type(hdr["meta"]) is not dict:
            refuse("meta", "not an object")
        self.meta, self.tensors = hdr["meta"], hdr["tensors"]
        self.snapshot = self.meta.get("snapshot", "1.0")
        mn = self.meta.get("names")
        if (type(mn) is not dict or set(mn) != {"embedding", "experts", "head", "layers"}
                or not all(type(mn[k]) is str and mn[k] for k in mn)):
            refuse("meta.names", "missing or malformed (explicit non-empty strings required for "
                                 "embedding, experts, head, layers; §4.2.3)")
        self.payload0 = 16 + H
        self.payload = (np.memmap(self.path, dtype=np.uint8, mode="r")[self.payload0:]
                        if self.size > self.payload0 else np.empty(0, dtype=np.uint8))
        self.skipped = {}
        for name in sorted(self.tensors):
            try:
                self._check_record(name, self.tensors[name])
            except Unknown as u:
                if need is None or need(name, self.tensors[name]):
                    refuse(f"tensors[{name!r}].{u.field}", f"{u.why} (needed)")
                self.skipped[name] = str(u)
        for name, why in sorted(self.skipped.items()):
            print(f"skipped record {name!r} (not needed; unknown to this reader: {why})", file=sys.stderr)
        self._check_layout()
        self._check_integrity(verify_hashes)
        self._check_source_files()
        for name in sorted(self.tensors):
            if name not in self.skipped:
                self._check_values(name, self.tensors[name])

    def _init_v2_safetensors(self, *, verify_hashes: bool, need, allow_trim: bool) -> None:
        with open(self.path, "rb") as f:
            text = f.read()
        try:
            stext = text.decode("utf-8")
            hdr = json.loads(stext, object_pairs_hook=_pairs_no_dup, parse_constant=_bad_constant)
        except (UnicodeDecodeError, ValueError) as e:
            refuse("manifest JSON", str(e))
        if type(hdr) is not dict:
            refuse("manifest", "not a JSON object")
        self.text = text
        self.H = len(text)
        want_top = {"format", "meta", "tensors", "tile_order", "version"}
        if set(hdr) != want_top:
            refuse("manifest keys", f"{sorted(hdr)} != {sorted(want_top)}")
        if hdr["format"] != self.magic:
            refuse("format", f"{hdr['format']!r} != {self.magic!r}")
        if not _is_int(hdr["version"]) or hdr["version"] != 2:
            refuse("version", f"{hdr['version']!r} != 2")
        if hdr["tile_order"] != TILE_ORDER_V2:
            refuse("tile_order", f"{hdr['tile_order']!r} != {TILE_ORDER_V2!r}")
        if type(hdr["tensors"]) is not dict or not hdr["tensors"]:
            refuse("tensors", "missing, not an object, or empty")
        if type(hdr["meta"]) is not dict:
            refuse("meta", "not an object")
        self.version = 2
        self.is_v2 = True
        self.tile_order = TILE_ORDER_V2
        self.meta, self.tensors = hdr["meta"], hdr["tensors"]
        self.snapshot = self.meta.get("snapshot", "2.0-dev")
        mn = self.meta.get("names")
        if (type(mn) is not dict or set(mn) != {"embedding", "experts", "head", "layers"}
                or not all(type(mn[k]) is str and mn[k] for k in mn)):
            refuse("meta.names", "missing or malformed (explicit non-empty strings required for "
                                 "embedding, experts, head, layers; §4.2.3)")
        self._check_v2_meta(allow_trim=allow_trim)
        self.payload0 = 0
        self.payload = np.empty(0, dtype=np.uint8)
        for sm in self.shards:
            sp = os.path.join(self.folder, sm["file"])
            if not os.path.isfile(sp):
                refuse("meta.shards", f"missing shard file {sm['file']!r}")
            sz = os.path.getsize(sp)
            if sz != sm["bytes"]:
                refuse("meta.shards", f"shard {sm['file']!r} is {sz} bytes, manifest declares {sm['bytes']}")
            doff, st_hdr, pad_spans = self._read_safetensors_shard_header(sp, sz, sm["file"])
            if doff != sm["data_offset"]:
                refuse("meta.shards", f"shard {sm['file']!r} data_offset {doff} != manifest {sm['data_offset']}")
            mm = np.memmap(sp, dtype=np.uint8, mode="r")
            for ps, pe, pn in pad_spans:
                if np.any(mm[ps:pe]):
                    refuse("meta.shards", f"non-zero padding bytes in {sm['file']!r} ({pn})")
            self._shard_mmaps.append(mm)
            self._shard_st_headers.append(st_hdr)
            self._shard_data_offsets.append(doff)
        self.skipped = {}
        for name in sorted(self.tensors):
            try:
                self._check_record(name, self.tensors[name])
            except Unknown as u:
                if need is None or need(name, self.tensors[name]):
                    refuse(f"tensors[{name!r}].{u.field}", f"{u.why} (needed)")
                self.skipped[name] = str(u)
        for name, why in sorted(self.skipped.items()):
            print(f"skipped record {name!r} (not needed; unknown to this reader: {why})", file=sys.stderr)
        self._check_v2_safetensors_layout()
        self._check_integrity(verify_hashes)
        self._check_source_files()
        for name in sorted(self.tensors):
            if name not in self.skipped:
                self._check_values(name, self.tensors[name])

    def _read_safetensors_shard_header(self, sp: str, sz: int, label: str):
        if sz < 8:
            refuse("meta.shards", f"shard {label!r} shorter than 8 bytes")
        if sz % SHARD_ALIGN_V2 != 0:
            refuse("meta.shards", f"shard {label!r} size {sz} is not a multiple of {SHARD_ALIGN_V2}")
        with open(sp, "rb") as sf:
            (hlen,) = struct.unpack("<Q", sf.read(8))
            if hlen == 0 or 8 + hlen > sz:
                refuse("meta.shards", f"shard {label!r} invalid safetensors header length {hlen}")
            doff = 8 + hlen
            if doff % ALIGN_V2 != 0:
                refuse("meta.shards", f"shard {label!r} data_offset {doff} is not {ALIGN_V2}-byte aligned")
            raw = sf.read(hlen)
        try:
            st_hdr = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs_no_dup, parse_constant=_bad_constant)
        except (UnicodeDecodeError, ValueError) as e:
            refuse("meta.shards", f"shard {label!r} invalid safetensors header JSON: {e}")
        if type(st_hdr) is not dict:
            refuse("meta.shards", f"shard {label!r} safetensors header not an object")
        smeta = st_hdr.get("__metadata__")
        if type(smeta) is not dict or smeta.get("format") != "fitq" or smeta.get("tile_order") != TILE_ORDER_V2:
            refuse("meta.shards", f"shard {label!r} missing FITQ 2.0 __metadata__")
        data_len = sz - doff
        spans, pad_spans = [], []
        for k, v in st_hdr.items():
            if k == "__metadata__":
                continue
            if type(v) is not dict:
                refuse("meta.shards", f"shard {label!r} entry {k!r} not an object")
            dt, sh, offs = v.get("dtype"), v.get("shape"), v.get("data_offsets")
            if dt not in DTYPES:
                refuse("meta.shards", f"shard {label!r} entry {k!r} invalid dtype {dt!r}")
            if type(sh) is not list or not all(_is_int(x) and x >= 0 for x in sh):
                refuse("meta.shards", f"shard {label!r} entry {k!r} invalid shape {sh!r}")
            if (type(offs) is not list or len(offs) != 2 or not (_is_int(offs[0]) and _is_int(offs[1]))
                    or not (0 <= offs[0] <= offs[1] <= data_len)):
                refuse("meta.shards", f"shard {label!r} entry {k!r} invalid data_offsets {offs!r}")
            nb = offs[1] - offs[0]
            if nb != math.prod(sh) * DTYPES[dt][0]:
                refuse("meta.shards", f"shard {label!r} entry {k!r} byte span {nb} != shape*itemsize")
            if _is_pad_st_name(k):
                if dt != "U8" or len(sh) != 1:
                    refuse("meta.shards", f"shard {label!r} pad tensor {k!r} must be 1D U8")
                pad_spans.append((doff + offs[0], doff + offs[1], k))
            else:
                if (nb >= ALIGN_V2 or k.endswith(_ALIGNED_PART_SUFFIXES)) and (offs[0] % ALIGN_V2 != 0):
                    refuse("meta.shards", f"shard {label!r} tensor {k!r} offset {offs[0]} not {ALIGN_V2}-byte aligned")
            spans.append((offs[0], offs[1], k))
        spans.sort()
        pos = 0
        for s0, s1, k in spans:
            if s0 != pos:
                refuse("meta.shards", f"shard {label!r} tensor {k!r} offset {s0} != contiguous {pos}")
            pos = s1
        if pos != data_len:
            refuse("meta.shards", f"shard {label!r} tensors end at {pos} != data_len {data_len}")
        return doff, st_hdr, pad_spans

    @staticmethod
    def _v2_st_part_spec(name: str, rec: dict, pn: str):
        kind, shape = rec["kind"], rec["shape"]
        if kind == "exact" and pn == "data":
            return name, rec["dtype"], list(shape), math.prod(shape) * DTYPES[rec["dtype"]][0]
        if kind == "signs" and pn == "bits":
            nw = (rec["n"] + 31) // 32
            return f"{name}.signs", "U32", [nw], 4 * nw
        if kind == "packed":
            N, K = shape
            if pn == "streams":
                ct = code_type_for_record(rec, version=2)
                return f"{name}.streams", "U32", [K // 16, N // 16, ct.W], (K // 16) * (N // 16) * ct.W * 4
            if pn == "s_row":
                return f"{name}.s_row", "F32", [N], 4 * N
            if pn == "out_signs":
                nw = (N + 31) // 32
                return f"{name}.out_signs", "U32", [nw], 4 * nw
        if kind == "plain8":
            N, K = shape
            if pn == "u8":
                return f"{name}.q", "U8", [N, K], N * K
            if pn == "s_row":
                return f"{name}.s_row", "F32", [N], 4 * N
            if pn == "out_signs":
                nw = (N + 31) // 32
                return f"{name}.out_signs", "U32", [nw], 4 * nw
        if kind == "int8row":
            R, d = shape
            if pn == "u8":
                return f"{name}.q", "U8", [R, d], R * d
            if pn == "scale":
                return f"{name}.scales", "F16", [R], 2 * R
        if kind == "packedrow":
            R, d = shape
            if pn == "streams":
                ct = code_type_for_record(rec, version=2)
                rw = row_words(d, ct)
                return f"{name}.streams", "U32", [R, rw], 4 * R * rw
            if pn == "scale":
                return f"{name}.scales", "F16", [R], 2 * R
        refuse(f"tensors[{name!r}].parts[{pn!r}]", f"unknown v2 part for kind {kind!r}")

    def _check_v2_safetensors_layout(self):
        per_shard_keys = [set() for _ in range(len(self.shards))]
        expected_wm = {}
        st_name_owner = {}
        for name in sorted(self.tensors):
            rec = self.tensors[name]
            si = rec["shard"]
            st_hdr = self._shard_st_headers[si]
            doff = self._shard_data_offsets[si]
            fname = self.shards[si]["file"]
            locs = {}
            for pn, st_name in sorted(rec["parts"].items()):
                if st_name not in st_hdr or _is_pad_st_name(st_name):
                    refuse(f"tensors[{name!r}].parts[{pn!r}]", f"missing safetensors tensor {st_name!r} in {fname!r}")
                ent = st_hdr[st_name]
                s0, s1 = ent["data_offsets"]
                nb = s1 - s0
                if name not in self.skipped:
                    wnm, wdt, wsh, wnb = self._v2_st_part_spec(name, rec, pn)
                    if st_name != wnm or ent["dtype"] != wdt or ent["shape"] != wsh or nb != wnb:
                        refuse(f"tensors[{name!r}].parts[{pn!r}]",
                               f"shard has ({ent['dtype']}, {ent['shape']}, {nb}B) != ({wdt}, {wsh}, {wnb}B)")
                if st_name in expected_wm:
                    refuse(
                        f"tensors[{name!r}].parts[{pn!r}]",
                        f"duplicate safetensors tensor name {st_name!r} (already claimed by {st_name_owner[st_name]})",
                    )
                locs[pn] = (doff + s0, nb)
                per_shard_keys[si].add(st_name)
                expected_wm[st_name] = fname
                st_name_owner[st_name] = f"{name}.{pn}"
            self._v2_part_locs[name] = locs
        for si, (sm, st_hdr) in enumerate(zip(self.shards, self._shard_st_headers)):
            actual = {k for k in st_hdr if k != "__metadata__" and not _is_pad_st_name(k)}
            if actual != per_shard_keys[si]:
                refuse("meta.shards", f"shard {sm['file']!r} has unlisted safetensors keys {sorted(actual - per_shard_keys[si])[:3]}")
        idx_p = os.path.join(self.folder, _index_name_for_shards(self.shards))
        if not os.path.isfile(idx_p):
            refuse("index", f"missing {_index_name_for_shards(self.shards)!r}")
        try:
            with open(idx_p, encoding="utf-8") as fi:
                idx_doc = json.load(fi)
        except (OSError, ValueError) as e:
            refuse("index", f"unreadable index JSON: {e}")
        if type(idx_doc) is not dict or idx_doc.get("weight_map") != expected_wm:
            refuse("index", "safetensors index weight_map does not match manifest")

    def _check_v2_meta(self, *, allow_trim: bool = False):
        meta = self.meta
        if "optional_extensions" in meta and type(meta["optional_extensions"]) is not dict:
            refuse("meta.optional_extensions", "must be a JSON object when present")
        if "required_features" in meta:
            rf = meta["required_features"]
            if not (type(rf) is list and all(type(x) is str and x for x in rf) and rf == sorted(set(rf))):
                refuse("meta.required_features", f"must be a sorted list of distinct non-empty strings: {rf!r}")
            unknown = [x for x in rf if x not in KNOWN_REQUIRED_FEATURES_V2]
            if unknown:
                refuse("meta.required_features", f"unsupported required feature(s) {unknown} for container version 2")
            self.required_features = list(rf)
        if "partial" not in meta:
            refuse("meta.partial", "missing (required in container version 2: null or {'layers': [...]})")
        p = meta["partial"]
        if p is not None:
            if not (type(p) is dict and set(p) in ({"layers"}, {"layers", "ends"})
                    and type(p["layers"]) is list and p["layers"]
                    and all(_is_int(l) and l >= 0 for l in p["layers"])
                    and p["layers"] == sorted(set(p["layers"]))
                    and p.get("ends", True) is True):
                refuse("meta.partial", f"malformed meta.partial {p!r}")
            keep = set(p["layers"])
            ends = p.get("ends", False)
            for tn, te in sorted(self.tensors.items()):
                if type(te) is not dict or not _is_int(te.get("layer")):
                    continue
                if te["layer"] not in keep and not (ends and (te["layer"] == -1 or te.get("role") in ("table", "table_const"))):
                    refuse("meta.partial", f"tensor {tn!r} (layer {te['layer']}) is outside partial layers {p['layers']}")
        if meta.get("trim") is not None and not allow_trim:
            refuse("meta.trim", f"trimmed engine-check checkpoint ({meta['trim']!r}) is not a complete model")
        if "a8_block_size" in meta:
            a8 = meta["a8_block_size"]
            if a8 is not None and not (_is_pow2(a8) and a8 >= 16):
                refuse("meta.a8_block_size", f"must be null or a power of 2 >= 16, got {a8!r}")
        if "shards" not in meta:
            refuse("meta.shards", "missing (required in FITQ 2.0 manifest)")
        shards = meta["shards"]
        if type(shards) is not list or not shards:
            refuse("meta.shards", "must be a non-empty list")
        seen = set()
        for idx, sm in enumerate(shards):
            f = f"meta.shards[{idx}]"
            if type(sm) is not dict:
                refuse(f, "must be an object")
            extra = set(sm) - {"file", "bytes", "data_offset", "sha256", "group"}
            if extra:
                refuse(f, f"unknown key(s) {sorted(extra)}")
            fn, nb, doff, sha, grp = sm.get("file"), sm.get("bytes"), sm.get("data_offset"), sm.get("sha256"), sm.get("group")
            if (type(fn) is not str or not re.fullmatch(r"[A-Za-z0-9_.-]+", fn)
                    or fn in (".", "..") or not fn.endswith(SAFETENSORS_EXT)):
                refuse(f + ".file", f"{fn!r} must be a plain filename ending in {SAFETENSORS_EXT!r}")
            if fn in seen:
                refuse(f + ".file", f"duplicate shard filename {fn!r}")
            seen.add(fn)
            if not _is_int(nb) or nb <= 0 or (nb % SHARD_ALIGN_V2) != 0:
                refuse(f + ".bytes", f"must be an integer > 0 and multiple of {SHARD_ALIGN_V2}, got {nb!r}")
            if not _is_int(doff) or doff <= 0 or (doff % ALIGN_V2) != 0 or doff >= nb:
                refuse(f + ".data_offset", f"must be {ALIGN_V2}-aligned int in (0, bytes), got {doff!r}")
            if type(sha) is not str or not re.fullmatch(r"[0-9a-f]{64}", sha):
                refuse(f + ".sha256", f"must be 64 lowercase hex digits, got {sha!r}")
            if grp is not None and not (type(grp) is str and grp):
                refuse(f + ".group", "must be a non-empty string when present")
        counts = [0] * len(shards)
        for tn, te in sorted(self.tensors.items()):
            if type(te) is not dict:
                continue
            si = te.get("shard")
            if not _is_int(si) or si < 0 or si >= len(shards):
                refuse(f"tensors[{tn!r}].shard", f"must be int in 0..{len(shards) - 1}, got {si!r}")
            counts[si] += 1
        empty = [i for i, c in enumerate(counts) if c == 0]
        if empty:
            refuse("meta.shards", f"empty shard(s) with zero assigned tensors: {empty}")
        self.shards = list(shards)

    # ---- §11.1 / §4.3 / §5 record checks ----
    def _check_record(self, name, rec):
        f = f"tensors[{name!r}]"
        if type(rec) is not dict:
            refuse(f, "record is not an object")
        kind = rec.get("kind")
        if type(kind) is not str:
            refuse(f + ".kind", f"not a string: {kind!r}")
        for k in COMMON:
            if k not in rec:
                refuse(f, f"common key {k!r} missing")
        if not _is_int(rec["layer"]):
            refuse(f + ".layer", "not an integer")
        if type(rec["role"]) is not str:
            refuse(f + ".role", "not a string")
        shape = rec["shape"]
        if type(shape) is not list or not all(_is_int(s) and s >= 0 for s in shape):
            refuse(f + ".shape", f"not a list of integers >= 0: {shape!r}")
        if type(rec["parts"]) is not dict:
            refuse(f + ".parts", "not an object")
        if self.is_v2:
            for pn, pv in rec["parts"].items():
                if type(pv) is not str or not pv:
                    refuse(f"{f}.parts[{pn!r}]", f"not a non-empty safetensors name: {pv!r}")
        else:
            for pn, pv in rec["parts"].items():
                if type(pv) is not list or len(pv) != 2 or not all(_is_int(x) and x >= 0 for x in pv):
                    refuse(f"{f}.parts[{pn!r}]", f"not [integer, integer]: {pv!r}")
        kind_keys = KIND_KEYS_V2 if self.is_v2 else KIND_KEYS
        if kind not in kind_keys:
            raise Unknown("kind", f"unknown kind {kind!r}")
        want = COMMON | ({"shard"} if self.shards else set()) | kind_keys[kind]
        if not want <= set(rec):
            refuse(f, f"keys missing {sorted(want - set(rec))}")
        if set(rec) != want:
            raise Unknown(sorted(set(rec) - want)[0], f"key not defined for kind {kind}")
        if self.is_v2 and kind == "packed" and rec.get("tile_order") != TILE_ORDER_V2:
            refuse(f + ".tile_order", f"{rec.get('tile_order')!r} != {TILE_ORDER_V2!r}")
        if "code" in rec:
            if type(rec["code"]) is not str:
                refuse(f + ".code", f"not a string: {rec['code']!r}")
            if self.is_v2:
                if rec["code"] in CODE_TYPES:
                    refuse(f + ".code", f"FITQ 1.0 code {rec['code']!r} is illegal in container version 2 (use fq0p5..fq6)")
                if rec["code"] not in CODE_TYPES_V2:
                    raise Unknown("code", f"unknown code type {rec['code']!r} (known v2: {', '.join(sorted(CODE_TYPES_V2))})")
            elif rec["code"] not in CODE_TYPES:
                raise Unknown("code", f"unknown code type {rec['code']!r} (known: {', '.join(sorted(CODE_TYPES))})")
        if kind == "exact":
            if type(rec["dtype"]) is not str:
                refuse(f + ".dtype", f"not a string: {rec['dtype']!r}")
            if rec["dtype"] not in DTYPES:
                raise Unknown("dtype", f"unknown dtype {rec['dtype']!r}")
        if kind in MATRIX_KINDS:
            if len(shape) != 2 or min(shape) < 16 or shape[0] % 16 or shape[1] % 16:
                refuse(f + ".shape", f"{shape} is not [N, K] with N, K positive multiples of 16")
            N, K = shape
            for side, dim in (("rot_in", K), ("rot_out", N)):
                b = rec[side]
                if not _is_int(b):
                    refuse(f"{f}.{side}", "not an integer")
                if not _is_pow2(b) or dim % b:
                    refuse(f"{f}.{side}", f"{b} is not a power of two dividing {dim}")
            si = rec["sign_in"]
            if si is not None and type(si) is not str:
                refuse(f + ".sign_in", "not a string or null")
            if (si is None) != (rec["rot_in"] == 1):
                refuse(f + ".sign_in", f"{si!r} with rot_in = {rec['rot_in']}")
            if si is not None:
                s = self.tensors.get(si)
                if type(s) is not dict or s.get("kind") != "signs":
                    refuse(f + ".sign_in", f"{si!r} names no signs record")
                if s.get("n") != K or s.get("block") != rec["rot_in"]:
                    refuse(f + ".sign_in", f"{si!r} has n = {s.get('n')}, block = {s.get('block')}; "
                                           f"need n = {K}, block = {rec['rot_in']}")
        if kind in ("packed", "packedrow"):
            self._check_code(f, rec)
        if kind in TABLE_KINDS:
            if len(shape) != 2 or min(shape) < 1:
                refuse(f + ".shape", f"{shape} is not [R, d] with R, d >= 1")
            if kind == "packedrow":
                if shape[1] % 32:
                    refuse(f + ".shape", f"d = {shape[1]} is not a multiple of 32 (§5.6)")
                ct = code_type_for_record(rec, version=self.version)
                if ct.V == 16 and shape[1] % 64:
                    refuse(f + ".shape", f"d = {shape[1]}: V=16 code {ct.name} requires d divisible by 64")
                r = shape[1] % 256
                if r:
                    ns = r // ct.V
                    if ns * ct.kS_c < ct.L:
                        refuse(f + ".shape", f"tail of {r} values has {ns * ct.kS_c} coarse bits < L={ct.L}")
                    if ns % 4:
                        refuse(f + ".shape", f"tail of {r} values ({ns} steps) is not a multiple of 4")
        if kind == "exact":
            if math.prod(shape) < 1:
                refuse(f + ".shape", f"{shape} has no element")
        if kind == "signs":
            n, b = rec["n"], rec["block"]
            if not _is_int(n) or n < 0 or not _is_int(b) or b < 0:
                refuse(f + ".n/.block", "not integers >= 0")
            if len(shape) != 1 or n != shape[0] or n < 1:
                refuse(f + ".n", f"n = {n} does not equal shape {shape} or is < 1")
            if not _is_pow2(b) or n % b:
                refuse(f + ".block", f"{b} is not a power of two dividing {n}")
        want_parts = self.part_sizes(rec, version=self.version)
        have = set(rec["parts"])
        if not set(want_parts) <= have:
            refuse(f + ".parts", f"missing {sorted(set(want_parts) - have)}")
        if have != set(want_parts):
            raise Unknown(f"parts[{sorted(have - set(want_parts))[0]!r}]", f"part not defined for kind {kind}")
        if self.is_v2:
            for pn in sorted(want_parts):
                wnm, _, _, _ = self._v2_st_part_spec(name, rec, pn)
                if rec["parts"][pn] != wnm:
                    refuse(f"{f}.parts[{pn!r}]", f"safetensors name {rec['parts'][pn]!r} != {wnm!r}")
        else:
            for pn, nb in want_parts.items():
                if rec["parts"][pn][1] != nb:
                    refuse(f"{f}.parts[{pn!r}]", f"nbytes {rec['parts'][pn][1]} != {nb}")

    def _check_code(self, f, rec):
        code = rec["code"]
        ct = code_type_for_record(rec, version=self.version)
        if type(rec["effort"]) is not str:
            refuse(f + ".effort", "not a string")
        if not self.is_v2:
            for key, val in (("L", ct.L), ("kS", ct.kS), ("V", ct.V)):
                if not _is_int(rec[key]) or rec[key] < 0:
                    refuse(f"{f}.{key}", "not an integer >= 0")
                if rec[key] != val:
                    refuse(f"{f}.{key}", f"{rec[key]} != {code} constant {val}")
            if type(rec["centre"]) is not float:
                refuse(f + ".centre", "not a real")
            if rec["centre"] != ct.centre:
                refuse(f + ".centre", f"{rec['centre']} != {code} constant {ct.centre}")
        u = rec["unit"]
        if type(u) is not float:
            refuse(f + ".unit", "not a real")
        if not (math.isfinite(u) and u > 0):
            refuse(f + ".unit", f"{u} is not finite and positive")
        if float(F32(u)) != u:
            refuse(f + ".unit", f"{u!r} is not exactly an fp32 value (§6.7)")

    @staticmethod
    def part_sizes(rec, version: int = 1) -> dict:
        kind, shape = rec["kind"], rec["shape"]
        if kind in MATRIX_KINDS:
            N, K = shape
            p = {"s_row": (4 if version >= 2 else 2) * N}
            if kind == "packed":
                p["streams"] = (N // 16) * (K // 16) * code_type_for_record(rec, version=version).W * 4
            else:
                p["u8"] = N * K
            if rec["rot_out"] > 1:
                p["out_signs"] = 4 * ((N + 31) // 32)
            return p
        if kind == "int8row":
            return {"scale": 2 * shape[0], "u8": shape[0] * shape[1]}
        if kind == "packedrow":
            return {"scale": 2 * shape[0], "streams": 4 * shape[0] * row_words(shape[1], code_type_for_record(rec, version=version))}
        if kind == "exact":
            return {"data": math.prod(shape) * DTYPES[rec["dtype"]][0]}
        return {"bits": 4 * ((rec["n"] + 31) // 32)}

    # ---- §3.3 / FORMAT_2_DEV §7 layout ----
    def _check_layout(self):
        if self.shards:
            if self.size != self.payload0:
                refuse("file size", f"sharded entry file is {self.size} bytes, expected {self.payload0} (header only)")
            per_shard = [[] for _ in range(len(self.shards))]
            for name in sorted(self.tensors):
                per_shard[self.tensors[name]["shard"]].append(name)
            for si, sm in enumerate(self.shards):
                buf, plen = self._shard_mmaps[si], sm["bytes"]
                end, first = 0, True
                for name in per_shard[si]:
                    parts = self.tensors[name]["parts"]
                    for pn in sorted(parts):
                        off, nb = parts[pn]
                        want = 0 if first else _align64(end)
                        first = False
                        f = f"tensors[{name!r}].parts[{pn!r}]"
                        if off != want:
                            refuse(f, f"offset {off} != expected {want} in shard {sm['file']!r}")
                        if off + nb > plen:
                            refuse(f, f"[{off}, {nb}] runs past shard {sm['file']!r}")
                        if off > end and np.any(buf[end:off]):
                            refuse(f, f"non-zero gap bytes before the part in shard {sm['file']!r}")
                        end = off + nb
                if plen != end:
                    refuse("meta.shards", f"shard {sm['file']!r}: {plen - end} trailing bytes after the last part")
            return
        plen = self.size - self.payload0
        end, first = 0, True
        for name in sorted(self.tensors):
            parts = self.tensors[name]["parts"]
            for pn in sorted(parts):
                off, nb = parts[pn]
                want = 0 if first else _align64(end)
                first = False
                f = f"tensors[{name!r}].parts[{pn!r}]"
                if off != want:
                    refuse(f, f"offset {off} != expected {want} (misaligned, overlapping or out of order)")
                if off + nb > plen:
                    refuse(f, f"[{off}, {nb}] runs out of the file")
                if off > end and np.any(self.payload[end:off]):
                    refuse(f, "non-zero gap bytes before the part")
                end = off + nb
        if plen != end:
            refuse("file size", f"{plen - end} trailing bytes after the last part")

    def part(self, name, pn) -> np.ndarray:
        rec = self.tensors[name]
        if self.is_v2:
            off, nb = self._v2_part_locs[name][pn]
            return self._shard_mmaps[rec["shard"]][off:off + nb]
        off, nb = rec["parts"][pn]
        if self.shards:
            return self._shard_mmaps[rec["shard"]][off:off + nb]
        return self.payload[off:off + nb]

    # ---- §4.2.1 / FORMAT_2_DEV §1.2 integrity ----
    def _check_integrity(self, verify_hashes):
        meta = self.meta
        for forbidden in ("sizes", "stats"):
            if forbidden in meta:
                refuse(f"meta.{forbidden}", "not allowed in a FITQ header (§4.2.1)")
        for k in ("tensor_sha256", "weights_sha256", "signature"):
            if k not in meta:
                refuse(f"meta.{k}", "missing integrity key")
        ts = meta["tensor_sha256"]
        if type(ts) is not dict or set(ts) != set(self.tensors):
            refuse("meta.tensor_sha256", "not an object with exactly the names of tensors")
        s = self.text.decode("latin-1")
        top = object_spans(s, _ws(s, 0))
        msp = object_spans(s, top["meta"][0])
        if self.is_v2:
            try:
                self.weights_sha256 = logical_weights_sha256_v2(ts, self.tensors)
            except ValueError as e:
                refuse("meta.weights_sha256", str(e))
        else:
            (t0, t1), (r0, r1) = msp["tensor_sha256"], top["tensors"]
            self.weights_sha256 = hashlib.sha256(
                b'{"tensor_sha256":' + self.text[t0:t1] + b',"tensors":' + self.text[r0:r1] + b"}"
            ).hexdigest()
        a, b = msp["signature"]
        if not re.fullmatch(r'"[0-9a-f]{64}"', s[a:b]):
            refuse("meta.signature", "not a string of 64 lowercase hex digits")
        got = hashlib.sha256(self.text[:a + 1] + b"0" * 64 + self.text[b - 1:]).hexdigest()
        if meta["signature"] != got:
            refuse("meta.signature", f"{meta['signature']!r} != {got}")
        if meta["weights_sha256"] != self.weights_sha256:
            refuse("meta.weights_sha256", f"does not match the records ({meta['weights_sha256']!r} != "
                                          f"{self.weights_sha256})")
        if not verify_hashes:
            return
        if self.is_v2:
            for sm in self.shards:
                got_s = sha256_file(os.path.join(self.folder, sm["file"]))
                if got_s != sm["sha256"]:
                    refuse(f"meta.shards[{sm['file']!r}].sha256", f"{sm['sha256']!r} != {got_s!r}")
        for name in sorted(self.tensors):
            h = hashlib.sha256()
            for pn in sorted(self.tensors[name]["parts"]):
                arr = self.part(name, pn)
                for i in range(0, arr.size, 1 << 26):
                    h.update(arr[i:i + (1 << 26)].data)
            if ts[name] != h.hexdigest():
                refuse(f"meta.tensor_sha256[{name!r}]", f"{ts[name]!r} != {h.hexdigest()}")

    # ---- meta.source_files (§2, §4.2.1, §11.1): every listed file verified, unlisted files ignored ----
    def _check_source_files(self):
        sf = self.meta.get("source_files")
        if sf is None:
            self.source_files = {}
            return
        if type(sf) is not dict:
            refuse("meta.source_files", "not an object")
        for fn, ent in sorted(sf.items()):
            f = f"meta.source_files[{fn!r}]"
            if (not re.fullmatch(r"[A-Za-z0-9_.-]+", fn) or fn in (".", "..", MANIFEST_NAME)
                    or fn.endswith(FILE_EXTENSION) or fn.endswith(SAFETENSORS_EXT)
                    or fn.endswith(SAFETENSORS_EXT + ".index.json")):
                refuse(f, "not a plain non-weights file name")
            if type(ent) is not dict or set(ent) != {"bytes", "sha256"} or not _is_int(ent["bytes"]) \
                    or ent["bytes"] < 0 or type(ent["sha256"]) is not str \
                    or not re.fullmatch(r"[0-9a-f]{64}", ent["sha256"]):
                refuse(f, f"not {{'bytes': integer, 'sha256': 64 lowercase hex}}: {ent!r}")
            p = os.path.join(self.folder, fn)
            if not os.path.isfile(p):
                refuse(f, f"file missing in {self.folder}")
            if os.path.getsize(p) != ent["bytes"]:
                refuse(f, f"{os.path.getsize(p)} bytes != {ent['bytes']}")
            if sha256_file(p) != ent["sha256"]:
                refuse(f, "sha256 does not match")
        self.source_files = sf

    # ---- value rules of §11.1 / FORMAT_2_DEV §1.2 ----
    def _check_values(self, name, rec):
        f = f"tensors[{name!r}]"
        for pn in ("s_row", "scale"):
            if pn in rec["parts"]:
                if pn == "s_row" and self.is_v2:
                    u = self.part(name, pn).view("<u4")
                    exp = (u >> np.uint32(23)) & np.uint32(0xFF)
                    if np.any(exp == 0xFF):
                        refuse(f"{f}.parts[{pn!r}]", "fp32 row scale not finite")
                    if np.any(exp == 0):
                        refuse(f"{f}.parts[{pn!r}]", "fp32 row scale zero or subnormal")
                else:
                    b = self.part(name, pn).view("<u2")
                    if np.any((b & 0x7C00) == 0x7C00):
                        refuse(f"{f}.parts[{pn!r}]", "row scale not finite")
                    if np.any((b & 0x7FFF) == 0):
                        refuse(f"{f}.parts[{pn!r}]", "row scale zero")
        for pn in ("out_signs", "bits"):
            n = rec["shape"][0] if pn in rec["parts"] else 0
            if n % 32 and int(self.part(name, pn)[-4:].view("<u4")[0]) >> (n % 32):
                refuse(f"{f}.parts[{pn!r}]", "non-zero unused sign bits")
        if rec["kind"] == "packedrow":
            ct, (R, d) = code_type_for_record(rec, version=self.version), rec["shape"]
            nfull, r = divmod(d, 256)
            if r:
                tail = self.part(name, "streams").view("<u4").reshape(R, row_words(d, ct))[:, ct.W * nfull:]
                if not check_ring_pad_bits(tail, r, ct):
                    refuse(f"{f}.parts['streams']", f"non-zero pad bits in tail piece (r={r}, code={ct.name})")
        if rec["kind"] == "exact" and rec["dtype"] == "BOOL" and np.any(self.part(name, "data") > 1):
            refuse(f"{f}.parts['data']", "BOOL byte other than 0 or 1")

    # ---- decoding ----
    def _signs(self, sname):
        return sign_bits(self.part(sname, "bits"), self.tensors[sname]["n"])

    def row_chunk(self, name) -> int:
        rec = self.tensors[name]
        m = max(16, rec["rot_out"]) if rec["kind"] in MATRIX_KINDS else 1
        rows = max(1, (1 << 22) // max(1, rec["shape"][1]))
        return max(m, rows // m * m)

    def chunks(self, name):
        """Yield (stored, rotated fp32, original fp32) per row range in row-major order; exact / signs: one chunk."""
        rec = self.tensors[name]
        kind, shape = rec["kind"], rec["shape"]
        if kind == "exact":
            a = self.part(name, "data").view(DTYPES[rec["dtype"]][1]).reshape(shape)
            v = exact_to_f32(rec["dtype"], a).reshape(-1)
            yield a, v, v
            return
        if kind == "signs":
            s = self._signs(name)
            v = np.where(s, F32(-1.0), F32(1.0))
            yield s, v, v
            return
        R, d = shape
        step = self.row_chunk(name)
        if kind in MATRIX_KINDS:
            srow = (self.part(name, "s_row").view("<f4").astype(F32)
                    if self.is_v2 else f16_bits_to_f32(self.part(name, "s_row").view("<u2")))
            sig_in = self._signs(rec["sign_in"]) if rec["sign_in"] is not None else None
            sig_out = sign_bits(self.part(name, "out_signs"), R) if rec["rot_out"] > 1 else None
            for lo in range(0, R, step):
                hi = min(R, lo + step)
                if kind == "packed":
                    ct = code_type_for_record(rec, version=self.version)
                    if self.is_v2:
                        w = self.part(name, "streams").view("<u4").reshape(d // 16, R // 16, ct.W).transpose(1, 0, 2)
                        w_sl = np.ascontiguousarray(w[lo // 16:hi // 16]).reshape(-1, ct.W)
                    else:
                        w = self.part(name, "streams").view("<u4").reshape(R // 16, d // 16, ct.W)
                        w_sl = w[lo // 16:hi // 16].reshape(-1, ct.W)
                    q = tiles_to_matrix(decode_rings(w_sl, 256, ct), hi - lo, d)
                    rot = q_to_weight(q, ct, rec["unit"], srow[lo:hi])
                else:
                    q = self.part(name, "u8").reshape(R, d)[lo:hi]
                    rot = srow[lo:hi, None] * (q.astype(F32) - F32(128.0))
                so = sig_out[lo:hi] if sig_out is not None else None
                yield q, rot, unrotate(rot, sig_in, rec["rot_in"], so, rec["rot_out"])
            return
        scale = f16_bits_to_f32(self.part(name, "scale").view("<u2"))
        for lo in range(0, R, step):
            hi = min(R, lo + step)
            if kind == "int8row":
                q = self.part(name, "u8").reshape(R, d)[lo:hi]
                v = scale[lo:hi, None] * (q.astype(F32) - F32(128.0))
            else:
                ct = code_type_for_record(rec, version=self.version)
                q = packed_rows_q(self.part(name, "streams").view("<u4").reshape(R, row_words(d, ct))[lo:hi], d, ct)
                v = q_to_weight(q, ct, rec["unit"], scale[lo:hi])
            yield q, v, v

    def decode(self, name):
        """Whole tensor: (stored integers / codes, rotated-basis fp32, original-basis fp32) in the tensor's shape."""
        shape = self.tensors[name]["shape"]
        parts = list(self.chunks(name))
        if self.tensors[name]["kind"] in ("exact", "signs"):
            s, r, o = parts[0]
            return s, r.reshape(shape), o.reshape(shape)
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))

    def summary(self, name, diag=True, orig_b64=False) -> dict:
        """The fitq-golden/1 values of the record plus, with diag, finiteness, sums and row RMS."""
        rec = self.tensors[name]
        kind = rec["kind"]
        hr, ho = hashlib.sha256(), hashlib.sha256()
        f16s, f16r, f16o, ob = [], [], [], []
        finite, total, row_rms = True, 0.0, []
        for s, r, o in self.chunks(name):
            hr.update(np.ascontiguousarray(r, dtype="<f4").tobytes())
            ho.update(np.ascontiguousarray(o, dtype="<f4").tobytes())
            if orig_b64 and kind in MATRIX_KINDS:
                ob.append(np.ascontiguousarray(o, dtype="<f4").tobytes())
            if len(f16r) < 16:
                f16s += np.asarray(s).reshape(-1)[:16 - len(f16s)].tolist()
                f16r += r.reshape(-1)[:16 - len(f16r)].tolist()
                f16o += o.reshape(-1)[:16 - len(f16o)].tolist()
            if diag:
                finite &= bool(np.isfinite(r).all() and np.isfinite(o).all())
                total += float(o.astype(F64).sum())
                if o.ndim == 2:
                    row_rms.append(np.sqrt((o.astype(F64) ** 2).mean(axis=1)))
        g = golden_class(kind)
        out = {"kind": kind} if kind == "signs" else {"kind": kind, "shape": rec["shape"]}
        if g == "packed":
            out.update(rotated_f32_sha256=hr.hexdigest(), first16_rotated=[jnum(x) for x in f16r],
                       orig_f32_sha256=ho.hexdigest(), first16_orig=[jnum(x) for x in f16o])
            if orig_b64:
                out["orig_f32_b64"] = base64.b64encode(b"".join(ob)).decode("ascii")
        elif g == "table":
            out.update(code=rec.get("code"), values_f32_sha256=hr.hexdigest(), first16=[jnum(x) for x in f16r])
        elif g == "exact":
            out.update(raw_sha256=hashlib.sha256(self.part(name, "data").data).hexdigest(), dtype=rec["dtype"])
        else:
            s = self._signs(name)
            out.update(n=rec["n"], block=rec["block"], neg_sha256=hashlib.sha256(s.tobytes()).hexdigest(),
                       first16_neg=s[:16].tolist())
        if diag:
            out.update(first16_stored=f16s, finite=finite, orig_sum=total)
            if g in ("exact", "signs"):
                out["first16_f32"] = [jnum(x) for x in f16r]
            if row_rms:
                rr = np.concatenate(row_rms)
                out["row_rms"] = {"min": float(rr.min()), "median": float(np.median(rr)), "max": float(rr.max()),
                                  "zero_rows": int((rr == 0).sum())}
        return out

    def golden_entry(self) -> dict:
        ent = {"file_sha256": sha256_file(self.path), "bytes": self.size,
               "tensors": {n: self.summary(n, diag=False, orig_b64=True) for n in sorted(self.tensors)}}
        if self.is_v2:
            ent["weights_sha256"] = self.weights_sha256
        if self.shards:
            ent["shards"] = [
                {"file": sm["file"], "bytes": sm["bytes"], "sha256": sha256_file(os.path.join(self.folder, sm["file"]))}
                for sm in self.shards
            ]
        if self.is_folder or self.source_files:
            ent["source_files"] = self.source_files
        return ent


def _maxrss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 20) if sys.platform == "darwin" else r / 1024


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Independent FITQ reference reader (written from FORMAT.md)")
    ap.add_argument("file", nargs="?", help="a .fitq file or a model folder holding a single *.fitq file")
    ap.add_argument("--magic", default=FORMAT_MAGIC, help=argparse.SUPPRESS)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dump", action="append", default=[], metavar="NAME")
    ap.add_argument("--npy", metavar="DIR", help="with --dump: save NAME.stored/.rotated/.orig .npy files")
    ap.add_argument("--check", metavar="EXPECTED.json", help="fitq-golden/1 file; without FILE: check all entries")
    ap.add_argument("--emit", metavar="OUT.json", help="write a fitq-golden/1 file for FILE")
    ap.add_argument("--sample", type=int, metavar="N", help="decode the first N records of every kind / code type")
    ap.add_argument("--vectors", nargs="?", const=os.path.join(_REPO_ROOT, "FORMAT.md"), metavar="FORMAT.md",
                    help="check the FITQ 1.0 §6.8 test vectors (default: FORMAT.md)")
    ap.add_argument("--vectors-v2", nargs="?", const=os.path.join(_REPO_ROOT, "docs", "FORMAT_2_DEV.md"),
                    metavar="FORMAT_2_DEV.md",
                    help="check the FITQ 2.0-dev weights_sha256 vector and vectors_v2/EXPECTED.json")
    ap.add_argument("--need", metavar="REGEX", help="only records matching REGEX are needed; other unknown records are skipped")
    a = ap.parse_args(argv)
    if a.vectors:
        return run_vectors(a.vectors)
    if a.vectors_v2:
        default_golden = os.path.join(_REPO_ROOT, "vectors_v2", "EXPECTED.json")
        return run_vectors_v2(a.vectors_v2, a.check or default_golden)
    if a.check and (not a.file or not (a.list or a.dump or a.sample or a.emit)):
        return check_golden(a.check, a.file, a.magic)
    if not a.file:
        ap.error("FILE required")
    t0 = time.time()
    try:
        need = (lambda n, r, rx=re.compile(a.need): rx.search(n) is not None) if a.need else None
        fq = FitqFile(a.file, magic=a.magic, need=need)
    except Refused as e:
        print(f"REFUSED {a.file}: {e}")
        return 2
    kinds = {}
    for r in fq.tensors.values():
        k = r["kind"] + (f"/{r['code']}" if "code" in r else "") + (f"/{r['dtype']}" if "dtype" in r else "")
        kinds[k] = kinds.get(k, 0) + 1
    if fq.skipped:
        print(f"skipped {len(fq.skipped)} record(s) not needed and unknown to this reader: "
              + "; ".join(f"{n} ({w})" for n, w in sorted(fq.skipped.items())))
    print(f"meta.snapshot {fq.snapshot!r}, weights_sha256 {fq.weights_sha256}")
    print(f"open OK {a.file}: {fq.size} bytes, H = {fq.H}, {len(fq.tensors)} tensors, {len(fq.source_files)} "
          f"source files, all checks passed in {time.time() - t0:.1f} s, max RSS {_maxrss_mb():.0f} MB")
    print("kinds: " + ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items())))
    rc = 0
    if a.list:
        for n in sorted(fq.tensors):
            r = fq.tensors[n]
            print(f"{n}\t{r['kind']}\t{r['shape']}\t{r.get('code', r.get('dtype', ''))}")
    names = list(a.dump)
    if a.sample:
        seen = {}
        for n in sorted(fq.tensors):
            r = fq.tensors[n]
            k = r["kind"] + (f"/{r['code']}" if "code" in r else "")
            if seen.get(k, 0) < a.sample:
                seen[k] = seen.get(k, 0) + 1
                names.append(n)
    for n in names:
        if n not in fq.tensors:
            print(f"no tensor {n!r}")
            rc = 1
            continue
        t1 = time.time()
        sm = fq.summary(n)
        print(f"== {n}  {json.dumps({k: v for k, v in fq.tensors[n].items() if k != 'parts'}, sort_keys=True)}")
        for k, v in sm.items():
            print(f"   {k}: {v}")
        print(f"   decode time {time.time() - t1:.2f} s, max RSS {_maxrss_mb():.0f} MB")
        if a.npy:
            os.makedirs(a.npy, exist_ok=True)
            for tag, arr in zip(("stored", "rotated", "orig"), fq.decode(n)):
                np.save(os.path.join(a.npy, f"{n}.{tag}.npy"), arr)
    if a.emit:
        key = os.path.basename(os.path.normpath(a.file))
        with open(a.emit, "w", encoding="utf-8") as f:
            json.dump({"format": GOLDEN_FORMAT, "files": {key: fq.golden_entry()}}, f, indent=1, sort_keys=True)
        print(f"wrote {a.emit}: entry {key!r}, {len(fq.tensors)} tensors")
    if a.check:
        rc = rc or check_golden(a.check, a.file, a.magic)
    print(f"total {time.time() - t0:.1f} s, max RSS {_maxrss_mb():.0f} MB")
    return rc


if __name__ == "__main__":
    sys.exit(main())
