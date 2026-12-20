# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ container reader and validator (``HxFile``, ``FitqFile``, ``read``, ``load``)."""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from fitq.format import blockfp
from fitq.format.hadamard import RHT, unrotate_weight
from fitq.format.header import (
    ALIGN,
    ALIGN_V2,
    BLOCK_KINDS,
    COMMON_KEYS,
    DTYPE_ITEMSIZE,
    FILE_EXT,
    FORMAT_MAGIC,
    FORMAT_NAME,
    FORMAT_VERSION,
    FORMAT_VERSION_20,
    KIND_KEYS,
    KIND_KEYS_V2,
    KINDS_02,
    MANIFEST_NAME,
    MATRIX_KINDS,
    NAMES_01,
    OPTIONAL_COMMON_KEYS,
    OPTIONAL_MATRIX_KEYS,
    PREFIX_BYTES,
    READER_META_KEYS,
    RETIRED_10,
    ROW_CHUNK,
    ROW_CHUNK_ABOVE,
    SHARD_ALIGN_V2,
    STATS_NAME,
    TILE,
    TILE_ORDER_V2,
    WEIGHTS_NAME,
    WRITER_META_KEYS,
    WRITER_META_KEYS_10,
    HxFormatError,
    Names,
    _HEX64_RE,
    _align,
    _check_little_endian,
    _check_refs,
    _check_scale,
    _check_shape16,
    _dtype_names,
    _dtypes,
    _int,
    _padded_header_len,
    _payload_end,
    _pow2,
    _read_prefix_header,
    _read_prefix_header_text,
    _sign_bytes,
    calc_size,
    canonical_json,
    check_partial,
    check_required_features,
    check_safetensors_index,
    check_shards_meta,
    check_source_files,
    check_stored_unit,
    code_choice,
    dequant_packed,
    dequant_u8,
    entry_code_params,
    expected_shard_sizes,
    expected_size,
    header_weights_sha256,
    index_name_for_shards,
    is_pad_tensor_name,
    is_v2_manifest_path,
    part_sizes,
    read_manifest_text,
    read_safetensors_header,
    record_choice,
    resolve_weights_path,
    rht_from_signs,
    rows_to_states,
    safetensors_part_map_for_entry,
    safetensors_part_spec,
    split_ring_words,
    split_rows_to_states,
    split_streams_to_states,
    stats_of,
    stored_signature10,
    stored_weights_sha256,
    streams_to_states,
    torch,
    transpose_tile_words_from_input_major,
    unpack_signs,
    untile,
    words_per_stream,
)
from fitq.format.tables import (
    PACKED_ROW_KINDS,
    TABLE_KINDS,
    packed_row_qvalues,
    pieces,
    row_words,
    unpack_u6,
)


class HxUnknownRecord(HxFormatError):
    """A record this reader does not know (SPEC 1.0 §B: unknown kind, code type or dtype, or a key / part its kind does
    not define): skipped unless needed. field: the record field named in the refusal."""

    def __init__(self, name: str, field: str, reason: str):
        super().__init__(f"tensors[{name!r}].{field}: {reason}")
        self.name, self.field, self.reason = name, field, reason


def _check_common(name: str, e, *, version: int = FORMAT_VERSION) -> None:
    """The common keys' types every record must have, known or not (SPEC 1.0 §B): kind string, parts object,
    shape a list of ints >= 0, layer int, role string."""
    if not isinstance(e, dict) or not isinstance(e.get("kind"), str):
        raise HxFormatError(f"{name}: entry without a kind string")
    if not (isinstance(e.get("shape"), list) and all(_int(x) and x >= 0 for x in e["shape"])):
        raise HxFormatError(f"{name}: bad shape {e.get('shape')!r}")
    if not _int(e.get("layer")) or not isinstance(e.get("role"), str):
        raise HxFormatError(f"{name}: layer must be an int and role a string")
    if not isinstance(e.get("parts"), dict):
        raise HxFormatError(f"{name}: parts must be an object")
    if int(version) >= FORMAT_VERSION_20:
        for p, v in e["parts"].items():
            if not (isinstance(v, str) and v):
                raise HxFormatError(f"{name}.{p}: v2 part must be a non-empty safetensors tensor name, got {v!r}")
    else:
        for p, v in e["parts"].items():
            if not (isinstance(v, list) and len(v) == 2 and _int(v[0]) and _int(v[1]) and v[0] >= 0 and v[1] >= 0):
                raise HxFormatError(f"{name}.{p}: part must be [offset, nbytes], got {v!r}")


def _check_entry(
    name: str,
    e: dict,
    tensors: dict,
    snapshot: str = "0.1",
    *,
    legacy: bool = False,
    version: int = FORMAT_VERSION,
):
    """Every rule of a record. Raises HxUnknownRecord for a record this reader does not know (after _check_common),
    HxFormatError for a broken known one. snapshot: the file's code set (codes.snapshot_of); a code or kind of the
    other set is read in its own (meta.snapshot never refuses, SPEC 1.0 §B)."""
    from fitq.format.codes import (
        PUBLIC_NAME,
        REMOVED_CODES,
        TEST_CODES,
        TEST_CODES_ENV,
        is_code_02,
        is_code_20,
        known_code,
        read_code_set,
        removed_message,
        test_codes_on,
    )
    _check_common(name, e, version=version)
    kind = e["kind"]
    is_v2 = int(version) >= FORMAT_VERSION_20
    if kind not in KIND_KEYS or (not legacy and kind in RETIRED_10):
        raise HxUnknownRecord(name, "kind", f"unknown or retired kind {kind!r}")
    if is_v2:
        want = set(COMMON_KEYS) | set(KIND_KEYS_V2[kind]) | {"shard"}
        opt: set[str] = set()
    else:
        want = set(COMMON_KEYS) | set(KIND_KEYS[kind])
        opt = set(OPTIONAL_MATRIX_KEYS) if (kind in MATRIX_KINDS and snapshot in ("2.0-dev", "2.0")) else set()
        if snapshot in ("2.0-dev", "2.0"):
            opt |= set(OPTIONAL_COMMON_KEYS)
    if not want <= set(e):
        raise HxFormatError(f"{name}: keys {sorted(e)}, kind {kind} has exactly {sorted(want)}")
    extra = set(e) - want
    if extra - opt:
        raise HxUnknownRecord(name, sorted(extra - opt)[0], f"key not defined for kind {kind}")
    if "shard" in e and not (_int(e["shard"]) and e["shard"] >= 0):
        raise HxFormatError(f"{name}: shard must be a non-negative int, got {e['shard']!r}")
    if is_v2 and kind == "packed" and e.get("tile_order") != TILE_ORDER_V2:
        raise HxFormatError(f"{name}: tile_order {e.get('tile_order')!r}, expected {TILE_ORDER_V2!r}")
    if "s_row_dtype" in e and e["s_row_dtype"] != "fp32":
        raise HxFormatError(f"{name}: s_row_dtype {e['s_row_dtype']!r} must be 'fp32' when present")
    if "code" in e:
        if not isinstance(e["code"], str):
            raise HxFormatError(f"{name}: code must be a string")
        if is_v2:
            if is_code_02(e["code"]):
                raise HxFormatError(
                    f"{name}: FITQ 1.0 code {e['code']!r} is forbidden in container version {version} (use fq0p5..fq6)"
                )
            if not is_code_20(e["code"]):
                raise HxUnknownRecord(
                    name,
                    "code",
                    removed_message(e["code"]) if e["code"] in REMOVED_CODES else f"unknown code type {e['code']!r}",
                )
        elif not known_code(e["code"]):
            raise HxUnknownRecord(name, "code", removed_message(e["code"]) if e["code"] in REMOVED_CODES
                                  else f"unknown code type {e['code']!r}")
    if "code" in e and snapshot == "0.1" and e["code"] in TEST_CODES and e["code"] in PUBLIC_NAME \
            and e["code"] not in test_codes_on():   # 0.1 files: the name of a pre-0.1 test-only code (a twin)
        raise HxUnknownRecord(name, "code", f"code type {e['code']} is a FITQ 0.2 code only in 0.2 / 1.0 files; in "
                                            f"this 0.1 file it names the pre-0.1 test-only code ({TEST_CODES_ENV}="
                                            f"{e['code']} to read it); the 0.2 code is {PUBLIC_NAME[e['code']]}")
    if kind == "exact" and not isinstance(e["dtype"], str):
        raise HxFormatError(f"{name}: dtype must be a string")
    if kind == "exact" and e["dtype"] not in DTYPE_ITEMSIZE:
        raise HxUnknownRecord(name, "dtype", f"unknown dtype {e['dtype']!r}")
    if "code" in e:
        snapshot = read_code_set(e["code"], snapshot, V=e.get("V"), centre=e.get("centre"))
    if not (isinstance(e["shape"], list) and all(_int(x) and x >= 0 for x in e["shape"])):
        raise HxFormatError(f"{name}: bad shape {e['shape']!r}")
    if not _int(e["layer"]) or not isinstance(e["role"], str):
        raise HxFormatError(f"{name}: layer must be an int and role a string")
    if kind in MATRIX_KINDS:
        N, K = _check_shape16(name, e["shape"])
        if not (_pow2(e["rot_in"]) and K % e["rot_in"] == 0 and _pow2(e["rot_out"]) and N % e["rot_out"] == 0):
            raise HxFormatError(f"{name}: rot_in {e['rot_in']} / rot_out {e['rot_out']} not powers of two dividing "
                                f"K {K} / N {N}")
        if (e["sign_in"] is None) != (e["rot_in"] == 1):
            raise HxFormatError(f"{name}: sign_in {e['sign_in']!r} with rot_in {e['rot_in']}")
        if e["sign_in"] is not None:
            s = tensors.get(e["sign_in"])
            if not isinstance(s, dict) or s.get("kind") != "signs" or s.get("n") != K or s.get("block") != e["rot_in"]:
                raise HxFormatError(f"{name}: sign_in {e['sign_in']!r} is not a stored sign vector of n = {K}, "
                                    f"block = {e['rot_in']}")
    cc = None
    L_e = kS_e = V_e = 0
    if kind == "packed" or kind in PACKED_ROW_KINDS:
        if not (isinstance(e["code"], str) and isinstance(e["effort"], str)):
            raise HxFormatError(f"{name}: code / effort must be strings")
        cc = code_choice(e["code"], snapshot=snapshot)   # refuses unknown, removed and other snapshots' code types first
        if legacy and kind in PACKED_ROW_KINDS:
            want_k = "packed4row" if cc.bits_per_weight == 4 else "packedrow"
            if want_k != kind:
                raise HxFormatError(f"{name}: {kind} code {e['code']!r} ({cc.bits_per_weight} bits): a 4-bit code type's "
                                    f"table is a packed4row, any other code type's a packedrow (legacy 0.2)")
        if not is_v2:
            mine = dict(centre=float(cc.centre), L=int(cc.L), kS=int(cc.kS), V=int(cc.V))
            for k, v in mine.items():
                if e[k] != v or type(e[k]) is not type(v):
                    raise HxFormatError(f"{name}: {k} = {e[k]!r}, code type {cc.name} has {v!r}")
        L_e, kS_e, V_e = int(cc.L), int(cc.kS), int(cc.V)
        check_stored_unit(name, e["unit"])
    if kind in TABLE_KINDS:
        if len(e["shape"]) != 2 or min(e["shape"]) <= 0:
            raise HxFormatError(f"{name}: {kind} shape {e['shape']} must be [R, d] of positive ints")
        if not legacy and kind == "packedrow":
            if e["shape"][1] % 32:
                raise HxFormatError(f"{name}: packedrow shape {e['shape']}: row width d must be a multiple of 32 (SPEC §5.6)")
            if V_e == 16 and e["shape"][1] % 64:
                raise HxFormatError(f"{name}: packedrow shape {e['shape']}: V=16 codes require row width d divisible by 64")
            _, tail_r = pieces(e["shape"][1])
            if tail_r and (tail_r // V_e) * cc.pm.kS_c < L_e:
                raise HxFormatError(
                    f"{name}: packedrow tail of {tail_r} values has {(tail_r // V_e) * cc.pm.kS_c} coarse bits < L={L_e}"
                )
            if tail_r and (tail_r // V_e) % cc.phases:
                raise HxFormatError(
                    f"{name}: packedrow tail of {tail_r} values ({tail_r // V_e} steps) is not a multiple of phase period {cc.phases}"
                )
        elif kind != "int8row" and e["shape"][1] % 16:
            raise HxFormatError(f"{name}: {kind} shape {e['shape']} must be [R, d] (d a multiple of 16)")
    if kind == "signs":
        if not _int(e["n"]) or e["shape"] != [e["n"]] or not (e["n"] > 0 and _pow2(e["block"]) and e["n"] % e["block"] == 0):
            raise HxFormatError(f"{name}: signs n {e['n']} block {e['block']} shape {e['shape']}")
    if kind in BLOCK_KINDS:
        if len(e["shape"]) != 2:
            raise HxFormatError(f"{name}: {kind} shape {e['shape']} must be [N, K]")
        try:
            blockfp.check_shape(kind, e["shape"][0], e["shape"][1], name)
        except blockfp.BlockFPError as x:
            raise HxFormatError(str(x)) from None
        if kind == "nvfp4" and not (blockfp.is_fp32(e["tensor_scale"]) and e["tensor_scale"] >= 0):
            raise HxFormatError(f"{name}: tensor_scale {e['tensor_scale']!r} must be a real that is exactly a finite "
                                f"fp32 value >= 0")
        if kind == "mxfp8" and e["elem"] not in blockfp.ELEM:
            raise HxFormatError(f"{name}: elem {e['elem']!r}; one of {sorted(blockfp.ELEM)}")
    if is_v2:
        want_pmap = safetensors_part_map_for_entry(name, e, snapshot=snapshot)
        if not set(want_pmap) <= set(e["parts"]):
            raise HxFormatError(f"{name}: parts {sorted(e['parts'])}, kind {kind} needs {sorted(want_pmap)}")
        if set(e["parts"]) != set(want_pmap):
            raise HxUnknownRecord(name, f"parts[{sorted(set(e['parts']) - set(want_pmap))[0]!r}]",
                                  f"part not defined for kind {kind}")
        for p, want_st in want_pmap.items():
            if e["parts"][p] != want_st:
                raise HxFormatError(f"{name}.{p}: safetensors name {e['parts'][p]!r}, expected {want_st!r}")
    else:
        want_p = part_sizes(e, version=version, snapshot=snapshot)
        if not set(want_p) <= set(e["parts"]):
            raise HxFormatError(f"{name}: parts {sorted(e['parts'])}, kind {kind} needs {sorted(want_p)}")
        if set(e["parts"]) != set(want_p):
            raise HxUnknownRecord(name, f"parts[{sorted(set(e['parts']) - set(want_p))[0]!r}]",
                                  f"part not defined for kind {kind}")
        for p, v in e["parts"].items():
            if v[1] != want_p[p]:
                raise HxFormatError(f"{name}.{p}: {v[1]} bytes, the format rules give {want_p[p]}")


FRESH_S = 2.0   # verified-once: a file modified less than this many seconds ago is hashed but not recorded


def verified_dir() -> str:
    """The default verified-once record folder (HxFile, when HXFILE_VERIFIED is unset): $XDG_CACHE_HOME (else
    $HOME/.cache)/fitq/verified. Records are tiny JSON files, one per verified (path, size, mtime, inode, signature)."""
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache"), "fitq", "verified")


def hash_threads() -> int:
    """Threads for the payload hash: HXFILE_HASH_THREADS, else min(8, the cores this process may run on)."""
    if os.environ.get("HXFILE_HASH_THREADS"):
        return max(1, int(os.environ["HXFILE_HASH_THREADS"]))
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(8, cores))


class HxFile:
    """A validated FITQ file (read(path) / load(path, device)); path = the model folder or its weights file. Decodes
    on demand; weights are returned on `device` (decoding on the CPU in pure torch, the rotation back to the original
    basis on `device`, fp64 then fp32). The source files the header lists are verified beside the weights file.
    Both header forms (SPEC §4.2.1): legacy (meta.snapshot absent / 0.1 / 0.2) and 1.0 (any other snapshot string).
    Records this reader does not know (SPEC 1.0 §B) are checked for layout and sha256, skipped and listed in
    self.skipped {name: reason} (also printed to stderr); the file is refused when a needed one is unknown.
    need: None = every record is needed (this reader as a full reference reader); else a collection of record names
    or a callable(name, entry) -> bool naming the records the caller needs."""

    def __init__(self, path, device="cpu", need=None):
        _check_little_endian()
        self.path = resolve_weights_path(path)
        self.folder = self.path.parent
        self.device = torch.device(device)
        what = str(self.path)
        self._mm = None
        self._shard_fs: list = []
        self._shard_mms: list = []
        self._shard_st_headers: list[dict] = []
        self._shard_data_offsets: list[int] = []
        self._v2_part_offsets: dict[str, dict[str, tuple[int, int]]] = {}
        self.shards: list[dict] = []
        self.tile_order: str = "row_major"
        self._f = open(self.path, "rb")
        try:
            if is_v2_manifest_path(self.path):
                self._init_opened_v2_safetensors(what, need)
            else:
                self._init_opened(what, need)
        except BaseException:
            self.close()
            raise

    def _init_opened_v2_safetensors(self, what: str, need) -> None:
        size = os.fstat(self._f.fileno()).st_size
        H, hdr, text = read_manifest_text(self.path)
        self.header_len, self.header = H, hdr
        self.version = FORMAT_VERSION_20
        self.tile_order = str(hdr["tile_order"])
        self.base = 0
        self.tensors = tensors = hdr["tensors"]
        meta = hdr["meta"]
        from fitq.format.codes import snapshot_of
        self.legacy = False
        self.snapshot = snapshot_of(meta)
        self.required_features = check_required_features(meta, what, version=self.version)
        self.shards = check_shards_meta(
            meta, tensors, what, required_features=self.required_features, version=self.version
        )
        needed = (lambda n, e: True) if need is None else need if callable(need) else (lambda n, e, s=set(need): n in s)
        self.skipped = {}
        for name in tensors:
            try:
                _check_entry(name, tensors[name], tensors, self.snapshot, legacy=False, version=self.version)
            except HxUnknownRecord as u:
                if needed(name, tensors[name]):
                    raise HxFormatError(f"{what}: {u} (needed)") from None
                self.skipped[name] = f"{u.field}: {u.reason}"
        for name, why in sorted(self.skipped.items()):
            print(f"{what}: skipped record {name!r} (not needed; unknown to this reader: {why})", file=sys.stderr)

        exp_shard_sizes = expected_shard_sizes(hdr) if not self.skipped else []
        shard_stats: list[tuple[str, int, int, int]] = []
        per_shard_expected_keys: list[set[str]] = [set() for _ in range(len(self.shards))]
        expected_weight_map: dict[str, str] = {}
        st_name_owner: dict[str, str] = {}

        for si, sm in enumerate(self.shards):
            sp = self.folder / sm["file"]
            if not sp.is_file():
                raise HxFormatError(f"{what}: missing shard file {sm['file']!r}")
            sf = open(sp, "rb")
            self._shard_fs.append(sf)
            sst = os.fstat(sf.fileno())
            if sst.st_size != sm["bytes"]:
                raise HxFormatError(
                    f"{what}: shard {sm['file']!r} is {sst.st_size} bytes, manifest declares {sm['bytes']}"
                )
            if exp_shard_sizes and sst.st_size < exp_shard_sizes[si]:
                raise HxFormatError(
                    f"{what}: shard {sm['file']!r} is {sst.st_size} bytes, format rules require at least {exp_shard_sizes[si]}"
                )
            data_offset, st_hdr, pad_spans = read_safetensors_header(sf, sst.st_size, f"{what}:{sm['file']}")
            if data_offset != sm["data_offset"]:
                raise HxFormatError(
                    f"{what}: shard {sm['file']!r} data_offset {data_offset} != manifest {sm['data_offset']}"
                )
            smm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
            self._shard_mms.append(smm)
            self._shard_st_headers.append(st_hdr)
            self._shard_data_offsets.append(data_offset)
            shard_stats.append((os.path.realpath(sp), sst.st_size, sst.st_mtime_ns, sst.st_ino))
            for ps, pe, pname in pad_spans:
                if any(smm[ps:pe]):
                    raise HxFormatError(f"{what}: non-zero padding bytes in {sm['file']!r} ({pname})")

        for name in sorted(tensors):
            e = tensors[name]
            si = int(e["shard"])
            st_hdr = self._shard_st_headers[si]
            data_offset = self._shard_data_offsets[si]
            fname = self.shards[si]["file"]
            part_locs: dict[str, tuple[int, int]] = {}
            for p, st_name in sorted(e["parts"].items()):
                if st_name not in st_hdr or is_pad_tensor_name(st_name):
                    raise HxFormatError(f"{what}: {name}.{p}: missing safetensors tensor {st_name!r} in {fname!r}")
                st_ent = st_hdr[st_name]
                s0, s1 = int(st_ent["data_offsets"][0]), int(st_ent["data_offsets"][1])
                nb = s1 - s0
                if name not in self.skipped:
                    want_name, want_dt, want_sh, want_nb, _ = safetensors_part_spec(name, e, p, snapshot=self.snapshot)
                    if st_name != want_name or st_ent["dtype"] != want_dt or st_ent["shape"] != want_sh or nb != want_nb:
                        raise HxFormatError(
                            f"{what}: {name}.{p} ({st_name!r}): shard has dtype={st_ent['dtype']} shape={st_ent['shape']} "
                            f"bytes={nb}, expected dtype={want_dt} shape={want_sh} bytes={want_nb}"
                        )
                if st_name in expected_weight_map:
                    raise HxFormatError(
                        f"{what}: {name}.{p}: duplicate safetensors tensor name {st_name!r} "
                        f"(already claimed by {st_name_owner[st_name]})"
                    )
                part_locs[p] = (data_offset + s0, nb)
                per_shard_expected_keys[si].add(st_name)
                expected_weight_map[st_name] = fname
                st_name_owner[st_name] = f"{name}.{p}"
            self._v2_part_offsets[name] = part_locs

        for si, (sm, st_hdr) in enumerate(zip(self.shards, self._shard_st_headers)):
            actual_keys = {k for k in st_hdr if k != "__metadata__" and not is_pad_tensor_name(k)}
            if actual_keys != per_shard_expected_keys[si]:
                extra_st = sorted(actual_keys - per_shard_expected_keys[si])
                raise HxFormatError(
                    f"{what}: shard {sm['file']!r} contains unlisted safetensors tensor(s): {extra_st[:5]}"
                )

        idx_path = self.folder / index_name_for_shards(self.shards)
        check_safetensors_index(idx_path, expected_weight_map, what)

        if "sizes" in meta:
            raise HxFormatError(f"{what}: meta.sizes: not in a FITQ 2.0 manifest")
        if "stats" in meta:
            raise HxFormatError(f"{what}: meta.stats: not in a FITQ 2.0 manifest (store in fitq_stats.json sidecar)")
        for k in WRITER_META_KEYS_10:
            if k not in meta:
                raise HxFormatError(f"{what}: meta has no {k!r}")
        if set(meta["tensor_sha256"]) != set(tensors):
            raise HxFormatError(f"{what}: meta.tensor_sha256 does not list exactly the stored tensors")

        _, sig = stored_signature10(text)
        if sig != meta["signature"]:
            raise HxFormatError(
                f"{what}: signature mismatch (stored {str(meta['signature'])[:16]}..., computed {sig[:16]}...)"
            )
        self.weights_sha256 = header_weights_sha256(hdr, text)
        if meta["weights_sha256"] != self.weights_sha256:
            raise HxFormatError(f"{what}: meta.weights_sha256: does not match the records")

        vdir = os.environ.get("HXFILE_VERIFIED")
        vdir = verified_dir() if vdir is None else vdir
        vrec = None
        st = os.fstat(self._f.fileno())
        if vdir:
            vkey_payload: list[Any] = [os.path.realpath(self.path), st.st_size, st.st_mtime_ns, st.st_ino, meta["signature"], shard_stats]
            vkey = hashlib.sha256(json.dumps(vkey_payload).encode()).hexdigest()
            vrec = Path(vdir) / f"{vkey}.json"
        if vrec is None or not vrec.exists():
            names = sorted(tensors)
            mvs = [memoryview(m) for m in self._shard_mms]
            try:
                def shard_sha(si_idx: int) -> str:
                    mv_s = mvs[si_idx]
                    h = hashlib.sha256()
                    n_s = len(mv_s)
                    for c in range(0, n_s, 1 << 26):
                        with mv_s[c:min(c + (1 << 26), n_s)] as piece:
                            h.update(piece)
                    return h.hexdigest()

                def tensor_sha(name: str) -> str:
                    e = tensors[name]
                    mv_s = mvs[int(e["shard"])]
                    locs = self._v2_part_offsets[name]
                    h = hashlib.sha256()
                    for p in sorted(locs):
                        off, nb = locs[p]
                        for c in range(off, off + nb, 1 << 26):
                            with mv_s[c:min(c + (1 << 26), off + nb)] as piece:
                                h.update(piece)
                    return h.hexdigest()

                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=hash_threads()) as pool:
                    got_shards = list(pool.map(shard_sha, range(len(self.shards))))
                    got_tensors = list(pool.map(tensor_sha, names))
            finally:
                for mv_s in mvs:
                    mv_s.release()
            for sm, gs in zip(self.shards, got_shards):
                if gs != sm["sha256"]:
                    raise HxFormatError(
                        f"{what}: shard {sm['file']!r}: sha256 mismatch "
                        f"(stored {sm['sha256'][:16]}..., data {gs[:16]}...)"
                    )
            for name, g in zip(names, got_tensors):
                if g != meta["tensor_sha256"][name]:
                    raise HxFormatError(
                        f"{what}: {name}: payload sha256 mismatch "
                        f"(stored {meta['tensor_sha256'][name][:16]}..., data {g[:16]}...)"
                    )

        all_aged = time.time() - st.st_mtime > FRESH_S if vrec is not None else False
        if all_aged and self._shard_fs:
            all_aged = all(time.time() - os.fstat(sf.fileno()).st_mtime > FRESH_S for sf in self._shard_fs)
        if vrec is not None and not vrec.exists() and all_aged:
            vrec.parent.mkdir(parents=True, exist_ok=True)
            tmp = vrec.with_name(f"{vrec.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"path": os.path.realpath(self.path), "signature": meta["signature"],
                                       "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
            os.replace(tmp, vrec)

        for name, e in tensors.items():
            if name in self.skipped:
                continue
            if e["kind"] in MATRIX_KINDS:
                _check_scale(name, "s_row", self._s_row(name), e["shape"][0], allow_fp32=True, require_fp32=True)
                if e["rot_out"] > 1:
                    unpack_signs(self._raw(name, "out_signs"), e["shape"][0], f"{name}.out_signs")
            elif e["kind"] in TABLE_KINDS:
                _check_scale(name, "scale", self._fp16(name, "scale"), e["shape"][0])
                if e["kind"] == "packedrow":
                    R, d = e["shape"]
                    nf, r = pieces(d)
                    if r:
                        cc, _, kS_e, V_e, _ = entry_code_params(e, snapshot=self.snapshot, version=self.version)
                        off, _ = self._part_loc(name, "streams")
                        rw = row_words(d, V_e, kS_e)
                        buf_mm, buf_base = self._part_buf(name)
                        arr = np.frombuffer(buf_mm, "<u4", R * rw, buf_base + off).reshape(R, rw)
                        if cc.pm.is_split:
                            n_st = r // V_e
                            W_c, W_f = split_ring_words(n_st, cc.pm.kS_c, cc.pm.f_bits)
                            W_full = words_per_stream(V_e, kS_e)
                            cpad = 32 * W_c - n_st * cc.pm.kS_c
                            bad = int(np.count_nonzero(arr[:, nf * W_full + W_c - 1] & np.uint32((1 << cpad) - 1))) if cpad else 0
                            fbad = 0
                            if cc.pm.f_bits == 3 and (n_st % 8 == 4):
                                u0, u1 = arr[:, rw - 2], arr[:, rw - 1]
                                fbad = int(np.count_nonzero((u0 | u1) & np.uint32(0xC0C0C0C0)))
                            elif cc.pm.f_bits == 1 and (n_st % 8 == 4):
                                fbad = int(np.count_nonzero(arr[:, rw - 1] & np.uint32(0xF0F0F0F0)))
                            del arr
                            if bad or fbad:
                                raise HxFormatError(
                                    f"{what}: {name}: {bad + fbad} row(s) with non-zero pad bits after the tail piece (SPEC §5.9)"
                                )
                        else:
                            pad = -(r // V_e * kS_e) % 32
                            bad = int(np.count_nonzero(arr[:, -1] & np.uint32((1 << pad) - 1))) if pad else 0
                            del arr
                            if bad:
                                raise HxFormatError(
                                    f"{what}: {name}: {bad} row(s) with non-zero pad bits after the tail piece (SPEC §5.9)"
                                )
            elif e["kind"] == "signs":
                unpack_signs(self._raw(name, "bits"), e["n"], name)
            elif e["kind"] == "exact" and e["dtype"] == "BOOL" and bool((self._raw(name, "data") > 1).any()):
                raise HxFormatError(f"{what}: {name}: BOOL tensor with a byte other than 0 / 1")

        check_partial(meta, tensors, what)
        if "a8_block_size" in meta:
            a8_v = meta["a8_block_size"]
            if a8_v is not None and not (_pow2(a8_v) and a8_v >= 16):
                raise HxFormatError(
                    f"{what}: meta.a8_block_size must be null or a power of 2 >= 16, got {a8_v!r}"
                )
        check_source_files(meta, what, self.folder)
        self.partial = meta.get("partial")
        self.trim = meta.get("trim")
        self.meta = dict(meta, file_bytes=size, total_bytes=size + sum(int(s["bytes"]) for s in self.shards))
        self.names = Names.of_meta(meta)
        self._index()

    def _init_opened(self, what: str, need) -> None:
        size = os.fstat(self._f.fileno()).st_size
        H, hdr, text = _read_prefix_header_text(self._f, size, what)
        self.header_len, self.header = H, hdr
        self.version = int(hdr["version"])
        is_v2 = self.version >= FORMAT_VERSION_20
        self.base = PREFIX_BYTES + H
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.tensors = tensors = hdr["tensors"]
        from fitq.format.codes import is_legacy, snapshot_of
        self.legacy = is_legacy(hdr["meta"]) and not is_v2   # v2+ is never legacy
        self.snapshot = snapshot_of(hdr["meta"])   # the code set: 0.1/0.2, 1.0, or 2.0-dev
        # Enforce feature-signaling strictly for container version >= 2 (and legacy v1 2.0-dev drafts).
        self.required_features: list[str] = (
            check_required_features(hdr["meta"], what, version=self.version)
            if (is_v2 or self.snapshot in ("2.0-dev", "2.0"))
            else []
        )
        if not is_v2 and self.snapshot in ("2.0-dev", "2.0"):
            fp32_recs = [n for n, e in tensors.items() if isinstance(e, dict) and e.get("s_row_dtype") == "fp32"]
            if fp32_recs and "fp32_scales" not in self.required_features:
                raise HxFormatError(
                    f"{what}: s_row_dtype='fp32' on {fp32_recs[:3]} requires 'fp32_scales' in meta.required_features"
                )
        self.shards = check_shards_meta(
            hdr["meta"], tensors, what, required_features=self.required_features, version=self.version
        )
        needed = (lambda n, e: True) if need is None else need if callable(need) else (lambda n, e, s=set(need): n in s)
        self.skipped: dict = {}
        for name in tensors:
            try:
                _check_entry(name, tensors[name], tensors, self.snapshot, legacy=self.legacy, version=self.version)
            except HxUnknownRecord as u:
                if needed(name, tensors[name]):
                    raise HxFormatError(f"{what}: {u} (needed)") from None
                self.skipped[name] = f"{u.field}: {u.reason}"
        for name, why in sorted(self.skipped.items()):
            print(f"{what}: skipped record {name!r} (not needed; unknown to this reader: {why})", file=sys.stderr)
        # layout: order, alignment, overlap, gaps, total size (single-file or per-shard)
        shard_stats: list[tuple[str, int, int, int]] = []
        if self.shards:
            if size != PREFIX_BYTES + H:
                raise HxFormatError(f"{what}: sharded entry file is {size} bytes, expected {PREFIX_BYTES + H} (header only)")
            per_shard_names: list[list[str]] = [[] for _ in range(len(self.shards))]
            for name in sorted(tensors):
                per_shard_names[int(tensors[name]["shard"])].append(name)
            for si, sm in enumerate(self.shards):
                sp = self.folder / sm["file"]
                if not sp.is_file():
                    raise HxFormatError(f"{what}: missing shard file {sm['file']!r}")
                sf = open(sp, "rb")
                self._shard_fs.append(sf)
                sst = os.fstat(sf.fileno())
                if sst.st_size != sm["bytes"]:
                    raise HxFormatError(
                        f"{what}: shard {sm['file']!r} is {sst.st_size} bytes, header declares {sm['bytes']}"
                    )
                smm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ) if sst.st_size > 0 else b""
                self._shard_mms.append(smm)
                shard_stats.append((os.path.realpath(sp), sst.st_size, sst.st_mtime_ns, sst.st_ino))
                pos = 0
                for name in per_shard_names[si]:
                    for p in sorted(tensors[name]["parts"]):
                        off, nb = tensors[name]["parts"][p]
                        if off % ALIGN:
                            raise HxFormatError(f"{what}: {name}.{p} offset {off} is not a multiple of {ALIGN}")
                        if off < pos:
                            raise HxFormatError(f"{what}: {name}.{p} at {off} overlaps the previous part (ends at {pos})")
                        if off != _align(pos):
                            raise HxFormatError(
                                f"{what}: {name}.{p} at {off}: gap after the previous part (expected {_align(pos)})"
                            )
                        if off + nb > sst.st_size:
                            raise HxFormatError(f"{what}: {name}.{p} [{off}, +{nb}] runs past shard {sm['file']!r}")
                        if off > pos and any(smm[pos:off]):
                            raise HxFormatError(f"{what}: gap before {name}.{p} in {sm['file']!r} is not zero bytes")
                        pos = off + nb
                if pos != sst.st_size:
                    raise HxFormatError(f"{what}: shard {sm['file']!r} is {sst.st_size} bytes, parts end at {pos}")
                want_sb = _payload_end({
                    n: ({p: v[1] for p, v in tensors[n]["parts"].items()} if n in self.skipped
                        else part_sizes(tensors[n], version=self.version, snapshot=self.snapshot))
                    for n in per_shard_names[si]
                })
                if sst.st_size != want_sb:
                    raise HxFormatError(f"{what}: shard {sm['file']!r} is {sst.st_size} bytes, format rules give {want_sb}")
        else:
            pos = 0
            for name in sorted(tensors):
                for p in sorted(tensors[name]["parts"]):
                    off, nb = tensors[name]["parts"][p]
                    if off % ALIGN:
                        raise HxFormatError(f"{what}: {name}.{p} offset {off} is not a multiple of {ALIGN}")
                    if off < pos:
                        raise HxFormatError(f"{what}: {name}.{p} at {off} overlaps the previous part (ends at {pos})")
                    if off != _align(pos):
                        raise HxFormatError(f"{what}: {name}.{p} at {off}: gap after the previous part (expected "
                                            f"{_align(pos)})")
                    if self.base + off + nb > size:
                        raise HxFormatError(f"{what}: {name}.{p} [{off}, +{nb}] runs past the end of the file")
                    if any(self._mm[self.base + pos:self.base + off]):
                        raise HxFormatError(f"{what}: gap before {name}.{p} is not zero bytes")
                    pos = off + nb
            if self.base + pos != size:
                raise HxFormatError(f"{what}: file is {size} bytes, the parts end at {self.base + pos}")
            want_size = PREFIX_BYTES + H + _payload_end({n: {p: v[1] for p, v in e["parts"].items()} if n in self.skipped
                                                         else part_sizes(e, version=self.version, snapshot=self.snapshot)
                                                         for n, e in tensors.items()})
            if size != want_size:
                raise HxFormatError(f"{what}: file is {size} bytes, the format rules give {want_size}")
        # hashes, sizes, signature
        meta = hdr["meta"]
        if not self.legacy and "sizes" in meta:
            raise HxFormatError(f"{what}: meta.sizes: not in a 1.0 header")
        if not self.legacy and "stats" in meta:
            raise HxFormatError(f"{what}: meta.stats: not in a 1.0 header (store in fitq_stats.json sidecar)")
        for k in WRITER_META_KEYS if self.legacy else WRITER_META_KEYS_10:
            if k not in meta:
                raise HxFormatError(f"{what}: meta has no {k!r}")
        if set(meta["tensor_sha256"]) != set(tensors) or (self.legacy and set(meta["sizes"]) != set(tensors)):
            raise HxFormatError(f"{what}: meta tensor_sha256 / sizes do not list exactly the stored tensors")
        vdir = os.environ.get("HXFILE_VERIFIED")
        vdir = verified_dir() if vdir is None else vdir
        vrec = None
        if vdir:
            st = os.fstat(self._f.fileno())
            vkey_payload: list[Any] = [os.path.realpath(self.path), st.st_size, st.st_mtime_ns, st.st_ino, meta["signature"]]
            if shard_stats:
                vkey_payload.append(shard_stats)
            vkey = hashlib.sha256(json.dumps(vkey_payload).encode()).hexdigest()
            vrec = Path(vdir) / f"{vkey}.json"
        if vrec is None or not vrec.exists():
            names = sorted(tensors)
            if self.shards:
                mvs = [memoryview(m) for m in self._shard_mms]
                try:
                    def tensor_sha(name):
                        e = tensors[name]
                        mv_s = mvs[int(e["shard"])]
                        h = hashlib.sha256()
                        for p in sorted(e["parts"]):
                            off, nb = e["parts"][p]
                            for c in range(off, off + nb, 1 << 26):
                                with mv_s[c:min(c + (1 << 26), off + nb)] as piece:
                                    h.update(piece)
                        return h.hexdigest()
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=hash_threads()) as pool:
                        got = list(pool.map(tensor_sha, names))
                finally:
                    for mv_s in mvs:
                        mv_s.release()
            else:
                with memoryview(self._mm) as mv:
                    def tensor_sha(name):   # memoryview slices: no copy; hashlib drops the GIL on large updates
                        h = hashlib.sha256()
                        for p in sorted(tensors[name]["parts"]):
                            off, nb = tensors[name]["parts"][p]
                            a = self.base + off
                            for c in range(a, a + nb, 1 << 26):
                                with mv[c:min(c + (1 << 26), a + nb)] as piece:
                                    h.update(piece)
                        return h.hexdigest()
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=hash_threads()) as pool:
                        got = list(pool.map(tensor_sha, names))
            for name, g in zip(names, got):   # the first mismatch in name order, as the one-thread loop reported
                if g != meta["tensor_sha256"][name]:
                    raise HxFormatError(f"{what}: {name}: payload sha256 mismatch (stored "
                                        f"{meta['tensor_sha256'][name][:16]}..., data {g[:16]}...)")
        if self.legacy:
            for name in sorted(tensors):
                want = {"bytes": sum(v[1] for v in tensors[name]["parts"].values()), "role": tensors[name]["role"]}
                if meta["sizes"][name] != want:
                    raise HxFormatError(f"{what}: meta sizes[{name!r}] = {meta['sizes'][name]}, expected {want}")
            m = {k: v for k, v in meta.items() if k != "signature"}
            sig = hashlib.sha256(canonical_json({"meta": m, "tensors": tensors}).encode()).hexdigest()
        else:   # 1.0: from the stored bytes (SPEC §4.2.1), no canonical re-encode
            _, sig = stored_signature10(text)
        if sig != meta["signature"]:
            raise HxFormatError(f"{what}: signature mismatch (stored {str(meta['signature'])[:16]}..., computed "
                                f"{sig[:16]}...)")
        self.weights_sha256 = header_weights_sha256(hdr, text)   # every file (drafter pairing; v2+ layout-invariant)
        if not self.legacy and meta["weights_sha256"] != self.weights_sha256:
            raise HxFormatError(f"{what}: meta.weights_sha256: does not match the records")
        # hashes and signature passed: record it (atomic). Not for a file changed in the last FRESH_S seconds: the
        # kernel's coarse mtime clock (~4 ms ticks) could give an in-place change right after this read the same key.
        all_aged = time.time() - st.st_mtime > FRESH_S if vrec is not None else False
        if all_aged and self._shard_fs:
            all_aged = all(time.time() - os.fstat(sf.fileno()).st_mtime > FRESH_S for sf in self._shard_fs)
        if vrec is not None and not vrec.exists() and all_aged:
            vrec.parent.mkdir(parents=True, exist_ok=True)
            tmp = vrec.with_name(f"{vrec.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"path": os.path.realpath(self.path), "signature": meta["signature"],
                                       "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
            os.replace(tmp, vrec)
        # value checks that need the payload
        for name, e in tensors.items():
            if name in self.skipped:
                continue
            if e["kind"] in MATRIX_KINDS:
                is_f32 = is_v2 or (e.get("s_row_dtype") == "fp32")
                _check_scale(name, "s_row", self._s_row(name), e["shape"][0], allow_fp32=is_f32, require_fp32=is_v2)
                if e["rot_out"] > 1:
                    unpack_signs(self._raw(name, "out_signs"), e["shape"][0], f"{name}.out_signs")
            elif e["kind"] in TABLE_KINDS:
                _check_scale(name, "scale", self._fp16(name, "scale"), e["shape"][0])
                if self.legacy and e["kind"] == "int8row" and not np.all(self._raw(name, "u8")):
                    raise HxFormatError(f"{what}: {name}: int8-row byte 0 (q = -128) is illegal")
                if e["kind"] == "packedrow":   # SPEC §5.9: the tail piece's pad bits (monolithic or split-trellis)
                    R, d = e["shape"]
                    nf, r = pieces(d)
                    if r:
                        cc, _, kS_e, V_e, _ = entry_code_params(e, snapshot=self.snapshot, version=self.version)
                        off, _ = e["parts"]["streams"]
                        rw = row_words(d, V_e, kS_e)
                        buf_mm, buf_base = self._part_buf(name)
                        arr = np.frombuffer(buf_mm, "<u4", R * rw, buf_base + off).reshape(R, rw)
                        if cc.pm.is_split:
                            n_st = r // V_e
                            W_c, W_f = split_ring_words(n_st, cc.pm.kS_c, cc.pm.f_bits)
                            W_full = words_per_stream(V_e, kS_e)
                            cpad = 32 * W_c - n_st * cc.pm.kS_c
                            bad = int(np.count_nonzero(arr[:, nf * W_full + W_c - 1] & np.uint32((1 << cpad) - 1))) if cpad else 0
                            fbad = 0
                            if cc.pm.f_bits == 3 and (n_st % 8 == 4):
                                u0, u1 = arr[:, rw - 2], arr[:, rw - 1]
                                fbad = int(np.count_nonzero((u0 | u1) & np.uint32(0xC0C0C0C0)))
                            elif cc.pm.f_bits == 1 and (n_st % 8 == 4):
                                fbad = int(np.count_nonzero(arr[:, rw - 1] & np.uint32(0xF0F0F0F0)))
                            del arr
                            if bad or fbad:
                                raise HxFormatError(f"{what}: {name}: {bad + fbad} row(s) with non-zero pad bits after the "
                                                    f"tail piece (SPEC §5.9)")
                        else:
                            pad = -(r // V_e * kS_e) % 32
                            bad = int(np.count_nonzero(arr[:, -1] & np.uint32((1 << pad) - 1))) if pad else 0
                            del arr   # a view of the map: release it, or close() cannot unmap
                            if bad:
                                raise HxFormatError(f"{what}: {name}: {bad} row(s) with non-zero pad bits after the "
                                                    f"tail piece (SPEC §5.9)")
            elif e["kind"] == "signs":
                unpack_signs(self._raw(name, "bits"), e["n"], name)
            elif e["kind"] == "exact" and e["dtype"] == "BOOL" and bool((self._raw(name, "data") > 1).any()):
                raise HxFormatError(f"{what}: {name}: BOOL tensor with a byte other than 0 / 1")
            elif e["kind"] in BLOCK_KINDS:   # SPEC §5.10 / §5.11: NaN scale / element bytes, overflowing values
                try:
                    blockfp.check_bytes(e["kind"], *self._block_raw(name), name)
                except blockfp.BlockFPError as x:
                    raise HxFormatError(f"{what}: {x}") from None
        if is_v2:
            check_partial(meta, tensors, what)
            if "a8_block_size" in meta:
                a8_v = meta["a8_block_size"]
                if a8_v is not None and not (_pow2(a8_v) and a8_v >= 16):
                    raise HxFormatError(
                        f"{what}: meta.a8_block_size must be null or a power of 2 >= 16, got {a8_v!r}"
                    )
        check_source_files(meta, what, self.folder)
        self.partial = meta.get("partial")    # information (SPEC): only load() acts on it
        self.trim = meta.get("trim")          # cut/trimmed engine-check marker (not a complete model)
        self.meta = dict(meta, file_bytes=size)
        if self.shards:
            self.meta["total_bytes"] = size + sum(int(s["bytes"]) for s in self.shards)
        self.names = Names.of_meta(meta)    # the record names (SPEC §4.2.3): meta.names, else the 0.1 names
        self._index()

    # ---------------------------------------------------------------------------------------------- raw access
    def close(self):
        for smm in getattr(self, "_shard_mms", ()):
            if isinstance(smm, mmap.mmap) and not smm.closed:
                smm.close()
        self._shard_mms = []
        for sf in getattr(self, "_shard_fs", ()):
            if sf is not None and not sf.closed:
                sf.close()
        self._shard_fs = []
        mm = getattr(self, "_mm", None)
        if mm is not None and not mm.closed:
            mm.close()
        f = getattr(self, "_f", None)
        if f is not None and not f.closed:
            f.close()

    def _part_buf(self, name: str):
        e = self.entry(name)
        if self.shards:
            si = int(e["shard"])
            if si >= len(self._shard_mms):
                raise HxFormatError(f"{self.path}: HxFile is closed")
            mm = self._shard_mms[si]
            if isinstance(mm, mmap.mmap) and mm.closed:
                raise HxFormatError(f"{self.path}: HxFile is closed")
            return mm, 0
        if self._mm is None or self._mm.closed:
            raise HxFormatError(f"{self.path}: HxFile is closed")
        return self._mm, self.base

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    @property
    def is_complete_model(self) -> bool:
        """True when neither ``meta.partial`` nor ``meta.trim`` marks this file as an incomplete/trimmed checkpoint."""
        return self.partial is None and self.trim is None

    def entry(self, name: str) -> dict:
        if name not in self.tensors:
            raise KeyError(f"{self.path}: no tensor {name!r}")
        if name in self.skipped:
            raise KeyError(f"{self.path}: tensor {name!r} was skipped (unknown to this reader: {self.skipped[name]})")
        return self.tensors[name]

    def _cc(self, code: str, V: int | None = None, centre: float | None = None):
        """the code choice a stored code decodes with (its own code set: SPEC 1.0 §B, no snapshot refusal)"""
        from fitq.format.codes import read_code_set
        return code_choice(code, snapshot=read_code_set(code, self.snapshot, V=V, centre=centre))

    def _part_loc(self, name: str, part: str) -> tuple[int, int]:
        if self.version >= FORMAT_VERSION_20:
            self.entry(name)
            return self._v2_part_offsets[name][part]
        off, nb = self.entry(name)["parts"][part]
        return int(off), int(nb)

    def _raw(self, name: str, part: str) -> np.ndarray:
        """A copy of the part's bytes (uint8)."""
        mm, base = self._part_buf(name)
        off, nb = self._part_loc(name, part)
        return np.frombuffer(mm, np.uint8, nb, base + off).copy()

    def _streams_u32_rowmajor(self, name: str) -> np.ndarray:
        """Packed matrix streams as flat little-endian uint32 in row-major tile order ``[N/16, K/16, W]``."""
        e = self.entry(name)
        raw = self._raw(name, "streams").view("<u4")
        if e["kind"] == "packed" and (self.version >= FORMAT_VERSION_20 or e.get("tile_order") == TILE_ORDER_V2):
            N, K = e["shape"]
            _, _, kS_e, V_e, _ = self.code_params(e)
            W = words_per_stream(V_e, kS_e)
            return transpose_tile_words_from_input_major(raw, N, K, W).reshape(-1)
        return raw

    def _fp16(self, name: str, part: str) -> torch.Tensor:
        return torch.from_numpy(self._raw(name, part).view("<f2"))

    def _fp32(self, name: str, part: str) -> torch.Tensor:
        return torch.from_numpy(self._raw(name, part).view("<f4"))

    def code_params(self, e: dict) -> tuple[Any, int, int, int, float]:
        """Resolve ``(cc, L, kS, V, centre)`` for a ``packed`` / ``packedrow`` entry (supports compact v2 headers)."""
        return entry_code_params(e, snapshot=self.snapshot, version=self.version)

    def _s_row(self, name: str) -> torch.Tensor:
        e = self.entry(name)
        return (
            self._fp32(name, "s_row")
            if (self.version >= FORMAT_VERSION_20 or e.get("s_row_dtype") == "fp32")
            else self._fp16(name, "s_row")
        )

    def signs(self, key: str) -> torch.Tensor:
        """bool [n] (True = multiply by -1) of a stored sign vector."""
        e = self.entry(key)
        if e["kind"] != "signs":
            raise KeyError(f"{key!r} is a {e['kind']} tensor, not a sign vector")
        return unpack_signs(self._raw(key, "bits"), e["n"], key)

    def states(self, name: str, *, device=None) -> torch.Tensor:
        e = self.entry(name)
        if e["kind"] != "packed":
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not packed")
        N, K = e["shape"]
        cc, L_e, kS_e, V_e, _ = self.code_params(e)
        raw = self._streams_u32_rowmajor(name)
        if cc.pm.is_split:
            return split_streams_to_states(raw, cc, N, K, name, device=device)
        return streams_to_states(raw, L_e, kS_e, V_e, N, K, device=device)

    def u8(self, name: str) -> torch.Tensor:
        e = self.entry(name)
        if e["kind"] not in ("plain8", "int8row"):
            raise KeyError(f"{name!r} is a {e['kind']} tensor, it has no u8 part")
        return torch.from_numpy(self._raw(name, "u8")).reshape(e["shape"])

    def u6(self, name: str) -> torch.Tensor:
        """u6 values uint8 [N, K] (0..63) of a plain 6-bit matrix."""
        e = self.entry(name)
        if e["kind"] != "plain6":
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not plain 6-bit")
        N, K = e["shape"]
        return unpack_u6(torch.from_numpy(self._raw(name, "u6")).reshape(N, K // 16 * 12), K)

    def table(self, name: str) -> dict:
        """The raw stored fields of a table (int8row / int6row / packed4row / packedrow): scale fp16 [R] and data =
        u8 [R, d] (int8row), u6 values uint8 [R, d] (int6row) or states int64 [R, d / V] (packed4row / packedrow), plus
        the header fields."""
        e = self.entry(name)
        if e["kind"] not in TABLE_KINDS:
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not a table")
        R, d = e["shape"]
        out = {k: v for k, v in e.items() if k != "parts"}
        out["scale"] = self._fp16(name, "scale")
        if e["kind"] == "int8row":
            out["data"] = self.u8(name)
        elif e["kind"] == "int6row":
            out["data"] = unpack_u6(torch.from_numpy(self._raw(name, "u6")).reshape(R, d // 16 * 12), d)
        else:
            cc, L_e, kS_e, V_e, centre_e = self.code_params(e)
            out.setdefault("L", L_e)
            out.setdefault("kS", kS_e)
            out.setdefault("V", V_e)
            out.setdefault("centre", centre_e)
            raw = self._raw(name, "streams").view("<u4")
            out["data"] = (split_rows_to_states(raw, cc, R, d, name) if cc.pm.is_split
                           else rows_to_states(raw, L_e, kS_e, V_e, R, d))
        return out

    def table_values(self, name: str) -> torch.Tensor:
        """fp32 [R, d] values of a table (CPU, pure torch)."""
        t = self.table(name)
        if t["kind"] == "int8row":
            return dequant_u8(t["data"], t["scale"], 128)
        if t["kind"] == "int6row":
            return dequant_u8(t["data"], t["scale"], 32)
        cc, _, _, _, centre_e = self.code_params(t)
        q = packed_row_qvalues(cc, t["data"], t["shape"][1])
        return dequant_packed(q, centre_e, t["unit"], t["scale"])

    def table_rows(self, name: str, idx) -> torch.Tensor:
        """fp32 [len(idx), d] values of the selected rows of a table (CPU, pure torch), bit-equal to
        table_values(name)[idx]: only those rows' bytes are read and decoded (every stored row is self-contained:
        its own scale and, for packed4row / packedrow, its own tail-biting rings). idx: int sequence / tensor, any order,
        repeats allowed."""
        e = self.entry(name)
        if e["kind"] not in TABLE_KINDS:
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not a table")
        R, d = e["shape"]
        ix = torch.as_tensor(idx, dtype=torch.int64).reshape(-1)
        if ix.numel() and (int(ix.min()) < 0 or int(ix.max()) >= R):
            raise IndexError(f"{name}: row index out of range [0, {R})")
        if not ix.numel():
            return torch.zeros(0, d)
        if e["kind"] in PACKED_ROW_KINDS:
            cc, L_e, kS_e, V_e, centre_e = self.code_params(e)
            rb = 4 * row_words(d, V_e, kS_e)
        else:
            cc = None
            L_e = kS_e = V_e = 0
            centre_e = 0.0
            rb = {"int8row": d, "int6row": d // 16 * 12}[e["kind"]]
        part = {"int8row": "u8", "int6row": "u6"}.get(e["kind"], "streams")
        mm, buf_base = self._part_buf(name)
        off, _ = self._part_loc(name, part)
        soff, _ = self._part_loc(name, "scale")
        base = np.frombuffer(mm, np.uint8, R * rb, buf_base + off).reshape(R, rb)
        sc = np.frombuffer(mm, "<f2", R, buf_base + soff)
        n = ix.numpy()
        raw, scale = np.ascontiguousarray(base[n]), torch.from_numpy(sc[n].copy())
        del base, sc   # views of the map: release them, or close() cannot unmap
        if e["kind"] == "int8row":
            return dequant_u8(torch.from_numpy(raw), scale, 128)
        if e["kind"] == "int6row":
            return dequant_u8(unpack_u6(torch.from_numpy(raw), d), scale, 32)
        raw_u32 = raw.reshape(-1).view("<u4")
        st = (split_rows_to_states(raw_u32, cc, len(n), d, name) if cc.pm.is_split
              else rows_to_states(raw_u32, L_e, kS_e, V_e, len(n), d))
        return dequant_packed(packed_row_qvalues(cc, st, d), centre_e, e["unit"], scale)

    def packed(self, name: str) -> dict:
        """The raw stored fields of a packed or plain tensor: states (packed), u8 (plain8) or u6 values (plain6),
        s_row, in_signs (bool [K] or None), out_signs (bool [N] or None) and the header entry's fields."""
        e = self.entry(name)
        if e["kind"] not in MATRIX_KINDS:
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not packed / plain")
        d = {k: v for k, v in e.items() if k != "parts"}
        d["s_row"] = self._s_row(name)
        d["in_signs"] = self.signs(e["sign_in"]) if e["sign_in"] is not None else None
        d["out_signs"] = unpack_signs(self._raw(name, "out_signs"), e["shape"][0], name) if e["rot_out"] > 1 \
            else None
        if e["kind"] == "packed":
            _, L_e, kS_e, V_e, centre_e = self.code_params(e)
            d.setdefault("L", L_e)
            d.setdefault("kS", kS_e)
            d.setdefault("V", V_e)
            d.setdefault("centre", centre_e)
            d["states"] = self.states(name)
        elif e["kind"] == "plain8":
            d["u8"] = self.u8(name)
        else:
            d["u6"] = self.u6(name)
        return d

    def qvalues(self, name: str, *, device=None) -> torch.Tensor:
        """u8 code values q [N, K] (int64) of a packed tensor (CodeChoice.qbytes_cpu, rotated basis)."""
        e = self.entry(name)
        cc = self._cc(e["code"], V=e.get("V"), centre=e.get("centre"))
        st = self.states(name, device=device)
        return untile(cc.qbytes_cpu(st))

    def _block_raw(self, name: str) -> tuple:
        """(element bytes [N, K/2 | K], scale bytes [N, K/16 | K/32], tensor_scale | None, elem | None) of an nvfp4 /
        mxfp8 record (uint8 copies)"""
        e = self.entry(name)
        if e["kind"] not in BLOCK_KINDS:
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not nvfp4 / mxfp8")
        N, K = e["shape"]
        nv = e["kind"] == "nvfp4"
        d = self._raw(name, "fp4" if nv else "fp8").reshape(N, K // 2 if nv else K)
        s = self._raw(name, "scale").reshape(N, K // (16 if nv else 32))
        return d, s, e.get("tensor_scale"), e.get("elem")

    def blocks(self, name: str) -> dict:
        """The stored fields of an nvfp4 / mxfp8 record (SPEC §5.10 / §5.11): data (uint8 [N, K/2] two E2M1 a byte, low
        nibble first | uint8 [N, K] elem bytes), scale (uint8 E4M3 [N, K/16] | E8M0 [N, K/32]) as torch tensors, plus
        the header entry's fields (tensor_scale | elem)."""
        d, s, _, _ = self._block_raw(name)
        out = {k: v for k, v in self.entry(name).items() if k != "parts"}
        out.update(data=torch.from_numpy(d), scale=torch.from_numpy(s))
        return out

    def rotated(self, name: str, *, device=None) -> torch.Tensor:
        """W~ fp32 [N, K] (rotated basis) of a packed / plain 8-bit / plain 6-bit tensor (CPU by default, or on
        ``device`` when specified for fast GPU decode); for nvfp4 / mxfp8 its decoded values (SPEC §5.10 / §5.11)."""
        e = self.entry(name)
        dev = torch.device(device) if device is not None else None
        if e["kind"] == "packed":
            _, _, _, _, centre_e = self.code_params(e)
            s_row = self._s_row(name)
            if dev is not None and dev.type != "cpu":
                s_row = s_row.to(dev)
            return dequant_packed(self.qvalues(name, device=dev), centre_e, e["unit"], s_row)
        if e["kind"] == "plain8":
            u = self.u8(name)
            s_row = self._s_row(name)
            if dev is not None and dev.type != "cpu":
                u, s_row = u.to(dev), s_row.to(dev)
            return dequant_u8(u, s_row)
        if e["kind"] == "plain6":
            u = self.u6(name)
            s_row = self._s_row(name)
            if dev is not None and dev.type != "cpu":
                u, s_row = u.to(dev), s_row.to(dev)
            return dequant_u8(u, s_row, 32)
        if e["kind"] in BLOCK_KINDS:
            d, s, ts, elem = self._block_raw(name)
            t = torch.from_numpy(blockfp.values(e["kind"], d, s, ts, elem))
            return t.to(dev) if (dev is not None and dev.type != "cpu") else t
        raise KeyError(f"{name!r} is a {e['kind']} tensor, not packed / plain / nvfp4 / mxfp8")

    def weight(self, name: str) -> torch.Tensor:
        """W fp32 in the ORIGINAL basis on self.device (packed / plain 8-bit: V^T W~ U [N, K]; tables: their values
        [R, d]; exact: as shipped)."""
        e = self.entry(name)
        if e["kind"] in TABLE_KINDS:
            return self.table_values(name).to(self.device)
        if e["kind"] == "exact":
            return self.exact_tensor(name).to(self.device)
        if e["kind"] == "signs":
            raise KeyError(f"{name!r} is a sign vector, not a weight")
        if e["kind"] in BLOCK_KINDS:   # stored in the original basis
            return self.rotated(name).to(self.device)
        N, K = e["shape"]
        U = rht_from_signs(K, e["rot_in"], self.signs(e["sign_in"]) if e["sign_in"] is not None else None,
                           self.device)
        neg = unpack_signs(self._raw(name, "out_signs"), N, name) if e["rot_out"] > 1 else None
        if N * K <= ROW_CHUNK_ABOVE:
            Wr = self.rotated(name, device=self.device)
            return unrotate_weight(Wr, U, rht_from_signs(N, e["rot_out"], neg, self.device))
        # large matrices (the output layer): blocks of `step` rows (ROW_CHUNK = the converter's head_chunk, or rot_out
        # if larger: both powers of two, so the output rotation stays inside a block); bounded fp64 memory on a card
        Wr = self.rotated(name)
        out = torch.empty(N, K, dtype=torch.float32, device=self.device)
        step = max(ROW_CHUNK, e["rot_out"])
        for a in range(0, N, step):
            b = min(N, a + step)
            V = rht_from_signs(b - a, e["rot_out"], neg[a:b] if neg is not None else None, self.device)
            out[a:b] = unrotate_weight(Wr[a:b].to(self.device), U, V)
        return out

    def exact_tensor(self, name: str) -> torch.Tensor:
        """An exact tensor as shipped (CPU)."""
        e = self.entry(name)
        dt = _dtypes()[e["dtype"]]
        raw = torch.from_numpy(self._raw(name, "data"))
        return raw.view(dt).reshape(e["shape"])

    # ---------------------------------------------------------------------------------------------- bench API
    def _index(self):
        self._lin: dict = {}      # (layer, short name) -> tensor name
        self._experts: dict = {}  # layer (int) or 'mtp.<i>' -> {e: {'gate_up': name, 'down': name}}
        for name, e in self.tensors.items():
            if e["kind"] in ("signs", "exact") or name in self.skipped:
                continue
            m = self.names.expert_re.match(name)
            mt = self.names.mtp_expert_re.match(name)
            if m or mt:
                if e["kind"] not in MATRIX_KINDS + BLOCK_KINDS:
                    raise HxFormatError(f"{name}: an expert must be packed / plain / nvfp4 / mxfp8, got {e['kind']}")
                key = int(m.group(1)) if m else f"mtp.{int(mt.group(1))}"
                g = m or mt
                self._experts.setdefault(key, {}).setdefault(int(g.group(2)), {})[g.group(3)] = name
                continue
            if name == self.names.head:
                key = (-1, "lm_head")
            elif name == self.names.embedding:
                key = (-1, "embed_tokens")
            else:
                m = self.names.lin_re.match(name)
                key = (int(m.group(1)), m.group(2)) if m else (e["layer"], name[:-7] if name.endswith(".weight")
                                                               else name)
            if key in self._lin:
                raise HxFormatError(f"{name} and {self._lin[key]} both map to linear {key}")
            self._lin[key] = name
        for l, ex in self._experts.items():
            if sorted(ex) != list(range(len(ex))):
                raise HxFormatError(f"layer {l}: experts must be 0..E-1, each with gate_up (or up) and down")
            kind_sets = {frozenset(v) for v in ex.values()}
            if len(kind_sets) != 1 or next(iter(kind_sets)) not in (
                frozenset({"gate_up", "down"}),
                frozenset({"up", "down"}),
            ):
                raise HxFormatError(f"layer {l}: experts must be 0..E-1, each with gate_up (or up) and down")

    def linears(self):
        """(layer, name, W fp32 original basis) of every packed / plain 8-bit matrix and table, in (layer, name)
        order, then (-1, 'lm_head') and (-1, 'embed_tokens'). Names: 'mlp.down_proj' for decoder layers, the
        checkpoint name without '.weight' otherwise (MTP: layer -1, 'mtp.fc', 'mtp.layers.0.self_attn.q_proj').
        Routed experts: experts(layer)."""
        tail = [(-1, "lm_head"), (-1, "embed_tokens")]
        keys = sorted(k for k in self._lin if k not in tail) + [k for k in tail if k in self._lin]
        for k in keys:
            yield k[0], k[1], self.weight(self._lin[k])

    def linear_names(self) -> dict:
        """{(layer, short name): tensor name} of every linear linears() yields."""
        return dict(self._lin)

    def experts(self, layer):
        """{'gate_up_proj': [E, 2I, D], 'down_proj': [E, D, I]} fp32 original basis on self.device, or None.
        layer: a decoder layer (int), or 'mtp' / 'mtp.<i>' for the routed experts of MTP block 0 / i."""
        key = "mtp.0" if layer == "mtp" else layer
        if not (_int(key) or (isinstance(key, str) and re.fullmatch(r"mtp\.\d+", key))):
            raise KeyError(f"experts({layer!r}): a decoder layer int, 'mtp' or 'mtp.<i>'")
        ex = self._experts.get(key)
        if ex is None:
            return None
        E = len(ex)
        up_key = "gate_up" if "gate_up" in ex[0] else "up"
        return {"gate_up_proj": torch.stack([self.weight(ex[e][up_key]) for e in range(E)]),
                "down_proj": torch.stack([self.weight(ex[e]["down"]) for e in range(E)])}

    def input_rotation(self, layer, name: str):
        """(signs float32 +-1 [in], block) of a matrix's input rotation, or None (rot_in = 1). name: a linear's short
        name, or '<experts>.<e>.gate_up' / '<experts>.<e>.down' (the file's experts module, 'mlp.experts' by
        default) for a routed expert of `layer` (an int, or 'mtp' / 'mtp.<i>' for the MTP block's experts)."""
        m = self.names.short_expert_re.fullmatch(name)
        if m:
            ex = self._experts.get("mtp.0" if layer == "mtp" else layer, {}).get(int(m.group(1)))
            if ex is None or m.group(2) not in ex:
                raise KeyError(f"{self.path}: no routed expert {m.group(1)}.{m.group(2)} in layer {layer!r}")
            e = self.tensors[ex[m.group(2)]]
        elif (layer, name) in self._lin:
            e = self.tensors[self._lin[(layer, name)]]
        else:
            raise KeyError(f"{self.path}: no linear ({layer}, {name!r})")
        if e["kind"] not in MATRIX_KINDS or e["rot_in"] == 1:
            return None
        return 1.0 - 2.0 * self.signs(e["sign_in"]).float(), e["rot_in"]

    def exact(self) -> dict:
        """{checkpoint name: tensor as shipped} of every exact tensor (excluding skipped unknown records)."""
        return {
            n: self.exact_tensor(n)
            for n in sorted(self.tensors)
            if self.tensors[n]["kind"] == "exact" and n not in self.skipped
        }


def read(path, device="cpu", need=None) -> HxFile:
    """Parses and validates the whole file (layout, sizes, hashes, signature, scales, sign padding); reads complete
    and layer-set (meta partial) files."""
    return HxFile(path, device, need)


def load(path, device="cpu", allow_partial: bool = False, need=None, *, allow_trim: bool = False) -> HxFile:
    """The bench's entry point: read(path, device); meta, linears(), experts(layer), input_rotation(layer, name),
    exact(), packed(name), table(name). A layer-set file (meta.partial not None) is refused unless
    allow_partial=True; a trimmed engine-check file (meta.trim not None) is refused unless
    allow_trim=True (or allow_partial=True)."""
    f = HxFile(path, device, need)
    if f.partial is not None and not allow_partial:
        f.close()
        raise HxFormatError(f"{path}: a layer-set file (meta partial {f.partial!r}), not a complete model; "
                            f"load(..., allow_partial=True) to read it")
    if f.trim is not None and not (allow_trim or allow_partial):
        f.close()
        raise HxFormatError(f"{path}: a trimmed engine-check file (meta trim {f.trim!r}), not a complete model; "
                            f"load(..., allow_trim=True) to read it")
    return f


# Canonical FITQ 1.0 aliases (HxFile / HxFormatError / DirectWriter retained for 1-release compatibility)
FitqFile = HxFile
