# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 safetensors container reader and validator (``HxFile``, ``FitqFile``, ``read``, ``load``)."""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from fitq.format import block_float
from fitq.format.decode_cpu import decode_full_tiles
from fitq.format.hadamard import RHT, unrotate_weight
from fitq.format.header import (
    COMMON_KEYS,
    DTYPE_ITEMSIZE,
    FORMAT_VERSION_20,
    KIND_KEYS_V2,
    MANIFEST_NAME,
    MATRIX_KINDS,
    RAGGED_BLOCK,
    RAGGED_FEATURE,
    RETIRED_10,
    ROW_CHUNK,
    ROW_CHUNK_ABOVE,
    TILE_ORDER_V2,
    WRITE_SNAPSHOTS,
    WRITER_META_KEYS_10,
    HxFormatError,
    Names,
    _check_little_endian,
    _check_scale,
    _check_shape16,
    _dtypes,
    _int,
    _pow2,
    _ragged_summary,
    check_partial,
    check_ragged_experts,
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
    header_weights_sha256,
    index_name_for_shards,
    is_pad_tensor_name,
    is_v2_manifest_path,
    read_manifest_text,
    read_safetensors_header,
    resolve_weights_path,
    rht_from_signs,
    rows_to_states,
    safetensors_part_map_for_entry,
    safetensors_part_spec,
    split_rows_to_states,
    split_streams_to_states,
    stored_signature10,
    streams_to_states,
    torch,
    transpose_tile_words_from_input_major,
    unpack_signs,
    untile,
    words_per_stream,
)
from fitq.format.tables import (
    PACKED_ROW_KINDS,
    PIECE,
    TABLE_KINDS,
    check_packedrow_pad_bits,
    packed_row_qvalues,
    pieces,
    row_words,
)


class HxUnknownRecord(HxFormatError):
    """A record this reader does not know (unknown kind, code type, dtype, key, or part): skipped unless needed."""

    def __init__(self, name: str, field: str, reason: str):
        super().__init__(f"tensors[{name!r}].{field}: {reason}")
        self.name, self.field, self.reason = name, field, reason


def _check_common(name: str, e, *, version: int = FORMAT_VERSION_20) -> None:
    """Common keys required on every FITQ 2.0 record: kind, shape, layer, role, parts."""
    if not isinstance(e, dict) or not isinstance(e.get("kind"), str):
        raise HxFormatError(f"{name}: entry without a kind string")
    if not (isinstance(e.get("shape"), list) and all(_int(x) and x >= 0 for x in e["shape"])):
        raise HxFormatError(f"{name}: bad shape {e.get('shape')!r}")
    if not _int(e.get("layer")) or not isinstance(e.get("role"), str):
        raise HxFormatError(f"{name}: layer must be an int and role a string")
    if not isinstance(e.get("parts"), dict):
        raise HxFormatError(f"{name}: parts must be an object")
    for p, v in e["parts"].items():
        if not (isinstance(v, str) and v):
            raise HxFormatError(f"{name}.{p}: v2 part must be a non-empty safetensors tensor name, got {v!r}")


def _check_entry(
    name: str,
    e: dict,
    tensors: dict,
    snapshot: str = "2.0",
    *,
    legacy: bool = False,
    version: int = FORMAT_VERSION_20,
):
    """Validate every normative rule of a FITQ 2.0 tensor record.

    Raises ``HxUnknownRecord`` for unknown kinds/codes/dtypes/extra keys/parts; ``HxFormatError`` for invalid records.
    """
    from fitq.format.codes import is_code_20, is_legacy_10_code, read_code_set
    if legacy or int(version) != FORMAT_VERSION_20:
        raise HxFormatError(
            f"{name}: unsupported container version {version} / legacy={legacy} (FITQ 1.0 is archived separately)"
        )
    _check_common(name, e, version=version)
    kind = e["kind"]
    if kind in RETIRED_10:
        raise HxFormatError(f"{name}: retired kind {kind!r} is illegal in FITQ 2.0")
    if kind not in KIND_KEYS_V2:
        raise HxUnknownRecord(name, "kind", f"unknown kind {kind!r}")
    want = set(COMMON_KEYS) | set(KIND_KEYS_V2[kind]) | {"shard"}
    if not want <= set(e):
        raise HxFormatError(f"{name}: keys {sorted(e)}, kind {kind} has exactly {sorted(want)}")
    extra = set(e) - want - ({block_float.KEY} if kind == "exact" else set())
    if extra:
        raise HxUnknownRecord(name, sorted(extra)[0], f"key not defined for kind {kind}")
    if not (_int(e["shard"]) and e["shard"] >= 0):
        raise HxFormatError(f"{name}: shard must be a non-negative int, got {e['shard']!r}")
    if kind == "packed" and e.get("tile_order") != TILE_ORDER_V2:
        raise HxFormatError(f"{name}: tile_order {e.get('tile_order')!r}, expected {TILE_ORDER_V2!r}")
    if "code" in e:
        if not isinstance(e["code"], str):
            raise HxFormatError(f"{name}: code must be a string")
        if is_legacy_10_code(e["code"]):
            raise HxFormatError(
                f"{name}: FITQ 1.0 code {e['code']!r} is forbidden in FITQ 2.0 (use fq0p5..fq6; FITQ 1.0 is archived separately)"
            )
        if not is_code_20(e["code"]):
            raise HxUnknownRecord(name, "code", f"unknown FITQ 2.0 code type {e['code']!r}")
        snapshot = read_code_set(e["code"], snapshot)
    if kind == "exact":
        if not isinstance(e["dtype"], str):
            raise HxFormatError(f"{name}: dtype must be a string")
        if e["dtype"] not in DTYPE_ITEMSIZE:
            raise HxUnknownRecord(name, "dtype", f"unknown dtype {e['dtype']!r}")
    if kind in MATRIX_KINDS:
        N, K = _check_shape16(name, e["shape"])
        if not (_pow2(e["rot_in"]) and K % e["rot_in"] == 0 and _pow2(e["rot_out"]) and N % e["rot_out"] == 0):
            raise HxFormatError(
                f"{name}: rot_in {e['rot_in']} / rot_out {e['rot_out']} not powers of two dividing K {K} / N {N}"
            )
        if (e["sign_in"] is None) != (e["rot_in"] == 1):
            raise HxFormatError(f"{name}: sign_in {e['sign_in']!r} with rot_in {e['rot_in']}")
        if e["sign_in"] is not None:
            s = tensors.get(e["sign_in"])
            if not isinstance(s, dict) or s.get("kind") != "signs" or s.get("n") != K or s.get("block") != e["rot_in"]:
                raise HxFormatError(
                    f"{name}: sign_in {e['sign_in']!r} is not a stored sign vector of n = {K}, block = {e['rot_in']}"
                )
    cc = None
    L_e = V_e = 0
    if kind == "packed" or kind in PACKED_ROW_KINDS:
        if not (isinstance(e["code"], str) and isinstance(e["effort"], str)):
            raise HxFormatError(f"{name}: code / effort must be strings")
        cc = code_choice(e["code"], snapshot=snapshot)
        L_e, V_e = int(cc.L), int(cc.V)
        check_stored_unit(name, e["unit"])
    if kind in TABLE_KINDS:
        if len(e["shape"]) != 2 or min(e["shape"]) <= 0:
            raise HxFormatError(f"{name}: {kind} shape {e['shape']} must be [R, d] of positive ints")
        if kind == "packedrow":
            if e["shape"][1] % 32:
                raise HxFormatError(f"{name}: packedrow shape {e['shape']}: row width d must be a multiple of 32")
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
    if kind == "signs":
        if not _int(e["n"]) or e["shape"] != [e["n"]] or not (e["n"] > 0 and _pow2(e["block"]) and e["n"] % e["block"] == 0):
            raise HxFormatError(f"{name}: signs n {e['n']} block {e['block']} shape {e['shape']}")
    want_pmap = safetensors_part_map_for_entry(name, e, snapshot=snapshot)
    if not set(want_pmap) <= set(e["parts"]):
        raise HxFormatError(f"{name}: parts {sorted(e['parts'])}, kind {kind} needs {sorted(want_pmap)}")
    if set(e["parts"]) != set(want_pmap):
        raise HxUnknownRecord(
            name, f"parts[{sorted(set(e['parts']) - set(want_pmap))[0]!r}]", f"part not defined for kind {kind}"
        )
    for p, want_st in want_pmap.items():
        if e["parts"][p] != want_st:
            raise HxFormatError(f"{name}.{p}: safetensors name {e['parts'][p]!r}, expected {want_st!r}")


from fitq.format.verified import FRESH_S, verified_dir, identity, receipt as scan_receipt

_PACKED_TABLE_CHUNK_VALUES = 1 << 19


def _decode_packed_table_rows(name, e, code_params, raw, scale):
    cc, L, kS, V, centre = code_params
    d = e["shape"][1]
    rows = scale.shape[0]
    full, tail = pieces(d)
    raw_u32 = raw.view("<u4").reshape(rows, row_words(d, V, kS))
    full_words = full * words_per_stream(V, kS)
    q = None
    if full:
        decoded = decode_full_tiles(raw_u32[:, :full_words], cc, name)
        q = torch.from_numpy(decoded).reshape(rows, full * PIECE)
    if tail:
        tail_words = raw_u32[:, full_words:]
        if cc.pm.is_split:
            states = split_rows_to_states(tail_words, cc, rows, tail, name)
        else:
            states = rows_to_states(tail_words, L, kS, V, rows, tail)
        tail_q = packed_row_qvalues(cc, states, tail)
        q = tail_q if q is None else torch.cat((q, tail_q.to(torch.uint8)), dim=1)
    return dequant_packed(q, centre, e["unit"], scale)


def hash_threads() -> int:
    """Threads for payload hashing: HXFILE_HASH_THREADS, else min(8, available CPU count)."""
    if os.environ.get("HXFILE_HASH_THREADS"):
        return max(1, int(os.environ["HXFILE_HASH_THREADS"]))
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(8, cores))


class HxFile:
    """A validated FITQ 2.0 safetensors checkpoint (``read(path)`` / ``load(path, device)``)."""

    def __init__(self, path, device="cpu", need=None):
        _check_little_endian()
        self.path = resolve_weights_path(path)
        if not is_v2_manifest_path(self.path):
            raise HxFormatError(
                f"{self.path}: expected a FITQ 2.0 model folder or {MANIFEST_NAME} "
                f"(legacy FITQ 1.0 .fitq binaries are archived separately)"
            )
        self.folder = self.path.parent
        self.device = torch.device(device)
        what = str(self.path)
        self._shard_fs: list = []
        self._shard_mms: list = []
        self._shard_st_headers: list[dict] = []
        self._shard_data_offsets: list[int] = []
        self._v2_part_offsets: dict[str, dict[str, tuple[int, int]]] = {}
        self.shards: list[dict] = []
        self.tile_order: str = TILE_ORDER_V2
        self._f = open(self.path, "rb")
        try:
            self._init_opened_v2_safetensors(what, need)
        except BaseException:
            self.close()
            raise

    def _init_opened_v2_safetensors(self, what: str, need) -> None:
        files = {self.path: identity(self.path, self._f)}
        size = os.fstat(self._f.fileno()).st_size
        H, hdr, text = read_manifest_text(self.path)
        self.header_len, self.header = H, hdr
        self.version = FORMAT_VERSION_20
        self.tile_order = str(hdr["tile_order"])
        self.base = 0
        self.tensors = tensors = hdr["tensors"]
        meta = hdr["meta"]
        self.legacy = False
        self.required_features = check_required_features(meta, what, version=self.version)
        self.snapshot = meta.get("snapshot", "2.0")
        if self.snapshot not in WRITE_SNAPSHOTS:
            raise HxFormatError(
                f"{what}: unsupported snapshot {self.snapshot!r} (expected one of {WRITE_SNAPSHOTS}; "
                f"FITQ 1.0 is archived separately)"
            )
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
        block_float.check(tensors, meta, what, skipped=self.skipped)
        for name, why in sorted(self.skipped.items()):
            print(f"{what}: skipped record {name!r} (not needed; unknown to this reader: {why})", file=sys.stderr)

        exp_shard_sizes = expected_shard_sizes(hdr) if not self.skipped else []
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
            files[sp] = identity(sp, sf)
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

        cached = scan_receipt(files, meta["signature"], text)
        if not cached:
            names = sorted(tensors)
            from concurrent.futures import ThreadPoolExecutor
            from fitq.format.hash_scan import hash_ranges

            groups = [{} for _ in self.shards]
            for name in names:
                locs = self._v2_part_offsets[name]
                groups[int(tensors[name]["shard"])][name] = [locs[p] for p in sorted(locs)]
            workers = hash_threads()
            outer = min(workers, max(1, len(groups)))

            def scan(i):
                return hash_ranges(self._shard_mms[i], groups[i], workers=max(1, workers // outer))

            with ThreadPoolExecutor(max_workers=outer) as pool:
                scans = list(pool.map(scan, range(len(groups))))
            got_shards = [digest for digest, _ in scans]
            got_tensors = [scans[int(tensors[name]["shard"])][1][name] for name in names]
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
                    if pieces(d)[1]:
                        cc, _, kS_e, V_e, _ = entry_code_params(e, snapshot=self.snapshot, version=self.version)
                        off, _ = self._part_loc(name, "streams")
                        rw = row_words(d, V_e, kS_e)
                        buf_mm, buf_base = self._part_buf(name)
                        arr = np.frombuffer(buf_mm, "<u4", R * rw, buf_base + off).reshape(R, rw)
                        cbad, fbad = check_packedrow_pad_bits(arr, d, cc, V=V_e, kS=kS_e)
                        del arr
                        if cbad or fbad:
                            raise HxFormatError(
                                f"{what}: {name}: {cbad + fbad} row(s) with non-zero pad bits after the tail piece"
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
        self.ragged_experts = check_ragged_experts(meta, {n: e for n, e in tensors.items() if n not in self.skipped},
                                                   what, self.names)
        for (path, saved), f in zip(files.items(), [self._f, *self._shard_fs], strict=True):
            if identity(path, f) != saved or identity(path) != saved:
                raise HxFormatError(f"{path}: file changed during read")
        if not cached and not self.skipped:
            scan_receipt(files, meta["signature"], text, publish=True)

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
        f = getattr(self, "_f", None)
        if f is not None and not f.closed:
            f.close()

    def _part_fd(self, name: str) -> int | None:
        e = self.entry(name)
        si = int(e["shard"])
        sfs = getattr(self, "_shard_fs", None)
        if not sfs or si < 0 or si >= len(sfs):
            return None
        sf = sfs[si]
        if sf is None or getattr(sf, "closed", True):
            return None
        try:
            return int(sf.fileno())
        except (OSError, ValueError):
            return None

    def _part_buf(self, name: str):
        e = self.entry(name)
        si = int(e["shard"])
        if si >= len(self._shard_mms):
            raise HxFormatError(f"{self.path}: HxFile is closed")
        mm = self._shard_mms[si]
        if isinstance(mm, mmap.mmap) and mm.closed:
            raise HxFormatError(f"{self.path}: HxFile is closed")
        return mm, 0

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
        from fitq.format.codes import read_code_set
        return code_choice(code, snapshot=read_code_set(code, self.snapshot, V=V, centre=centre))

    def _part_loc(self, name: str, part: str) -> tuple[int, int]:
        self.entry(name)
        return self._v2_part_offsets[name][part]

    def _raw(self, name: str, part: str) -> np.ndarray:
        """A copy of the part's bytes (uint8)."""
        mm, base = self._part_buf(name)
        off, nb = self._part_loc(name, part)
        return np.frombuffer(mm, np.uint8, nb, base + off).copy()

    def _copy_part_into(self, name: str, part: str, dst: np.ndarray) -> None:
        """Copy ``name.part`` directly from mmap into ``dst`` (zero intermediate copy, releases mmap view immediately)."""
        mm, base = self._part_buf(name)
        off, nb = self._part_loc(name, part)
        dst_u8 = dst.view(np.uint8).reshape(-1)
        if dst_u8.size != nb:
            raise ValueError(f"{name}.{part}: dst size {dst_u8.size} != part size {nb}")
        with memoryview(mm) as mv:
            with mv[base + off : base + off + nb] as sl:
                dst_u8[:] = np.frombuffer(sl, dtype=np.uint8)

    def _prefetch_parts(self, names: list[str], part: str) -> None:
        """Best-effort ``MADV_WILLNEED`` prefetch for upcoming mmap tensor parts (overlaps NVMe I/O with GPU decode)."""
        if not names or not hasattr(mmap, "MADV_WILLNEED") or not getattr(self, "_shard_mms", None):
            return
        page = mmap.PAGESIZE
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for tn in names:
            ent = self.tensors.get(tn)
            if ent is None:
                continue
            parts = self._v2_part_offsets.get(tn)
            if not parts or part not in parts:
                continue
            si = int(ent["shard"])
            off, nb = parts[part]
            if nb > 0:
                by_shard.setdefault(si, []).append((off, off + nb))
        for si, spans in by_shard.items():
            if si < 0 or si >= len(self._shard_mms):
                continue
            mm = self._shard_mms[si]
            if not hasattr(mm, "madvise"):
                continue
            mm_len = len(mm)
            spans.sort()
            merged: list[list[int]] = []
            for s, e in spans:
                if merged and s <= merged[-1][1] + 4 * page:
                    if e > merged[-1][1]:
                        merged[-1][1] = e
                else:
                    merged.append([s, e])
            for s, e in merged:
                ps = (s // page) * page
                pe = min(mm_len, ((e + page - 1) // page) * page)
                if pe > ps:
                    try:
                        mm.madvise(mmap.MADV_WILLNEED, ps, pe - ps)
                    except OSError:
                        pass

    def drop_layer_streams_cache(self, layer_idx: int) -> int:
        """Best-effort ``MADV_DONTNEED`` on interior pages of layer ``layer_idx`` packed/plain8 weight streams.

        Only advises complete interior OS pages so neighboring tensors, headers, and ``s_row`` scales sharing
        boundary pages are never evicted. Returns total bytes advised.
        """
        if not hasattr(mmap, "MADV_DONTNEED"):
            return 0
        if not getattr(self, "_shard_mms", None):
            return 0
        page = mmap.PAGESIZE
        by_shard: dict[int, list[tuple[int, int]]] = {}
        li_target = int(layer_idx)
        for tn, ent in self.tensors.items():
            if int(ent.get("layer", -1)) != li_target:
                continue
            kind = ent.get("kind")
            part = "streams" if kind == "packed" else ("u8" if kind == "plain8" else None)
            if part is None:
                continue
            parts = self._v2_part_offsets.get(tn)
            if not parts or part not in parts:
                continue
            si = int(ent["shard"])
            off, nb = parts[part]
            if nb >= 2 * page:
                by_shard.setdefault(si, []).append((off, off + nb))
        advised = 0
        has_fadvise = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
        sfs = getattr(self, "_shard_fs", None) or ()
        for si, spans in by_shard.items():
            if si < 0 or si >= len(self._shard_mms):
                continue
            mm = self._shard_mms[si]
            if not hasattr(mm, "madvise"):
                continue
            mm_len = len(mm)
            fd: int | None = None
            if has_fadvise and si < len(sfs) and sfs[si] is not None and not getattr(sfs[si], "closed", True):
                try:
                    fd = int(sfs[si].fileno())
                except (OSError, ValueError):
                    fd = None
            spans.sort()
            # Merge adjacent/contiguous spans before rounding strictly inward to page boundaries.
            merged: list[list[int]] = []
            for s, e in spans:
                if merged and s <= merged[-1][1]:
                    if e > merged[-1][1]:
                        merged[-1][1] = e
                else:
                    merged.append([s, e])
            for s, e in merged:
                ps = ((s + page - 1) // page) * page
                pe = (min(e, mm_len) // page) * page
                if pe > ps:
                    length = pe - ps
                    try:
                        mm.madvise(mmap.MADV_DONTNEED, ps, length)
                        advised += length
                    except OSError:
                        pass
                    if fd is not None:
                        try:
                            os.posix_fadvise(fd, ps, length, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
        return advised

    def _streams_u32_rowmajor(self, name: str) -> np.ndarray:
        """Packed matrix streams as flat little-endian uint32 in row-major tile order ``[N/16, K/16, W]``."""
        e = self.entry(name)
        raw = self._raw(name, "streams").view("<u4")
        if e["kind"] == "packed":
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
        """Resolve ``(cc, L, kS, V, centre)`` for a FITQ 2.0 ``packed`` / ``packedrow`` entry."""
        return entry_code_params(e, snapshot=self.snapshot, version=self.version)

    def _s_row(self, name: str) -> torch.Tensor:
        return self._fp32(name, "s_row")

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

    def table(self, name: str) -> dict:
        """Raw stored fields of a table (``int8row`` / ``packedrow``)."""
        e = self.entry(name)
        if e["kind"] not in TABLE_KINDS:
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not a table")
        R, d = e["shape"]
        out = {k: v for k, v in e.items() if k != "parts"}
        out["scale"] = self._fp16(name, "scale")
        if e["kind"] == "int8row":
            out["data"] = self.u8(name)
        else:
            cc, L_e, kS_e, V_e, centre_e = self.code_params(e)
            out.setdefault("L", L_e)
            out.setdefault("kS", kS_e)
            out.setdefault("V", V_e)
            out.setdefault("centre", centre_e)
            raw = self._raw(name, "streams").view("<u4")
            out["data"] = (
                split_rows_to_states(raw, cc, R, d, name)
                if cc.pm.is_split
                else rows_to_states(raw, L_e, kS_e, V_e, R, d)
            )
        return out

    def table_values(self, name: str) -> torch.Tensor:
        """fp32 [R, d] values of a table (CPU)."""
        e = self.entry(name)
        if e["kind"] not in TABLE_KINDS:
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not a table")
        scale = self._fp16(name, "scale")
        if e["kind"] == "int8row":
            return dequant_u8(self.u8(name), scale, 128)

        R, d = e["shape"]
        params = self.code_params(e)
        _, _, kS, V, _ = params
        rb = 4 * row_words(d, V, kS)
        mm, base = self._part_buf(name)
        off, _ = self._part_loc(name, "streams")

        def decode(a, b):
            raw = np.frombuffer(mm, np.uint8, (b - a) * rb, base + off + a * rb).copy()
            return _decode_packed_table_rows(name, e, params, raw, scale[a:b])

        # Bound decoder scratch and keep the FP32 output in one preallocated tensor.
        step = max(1, _PACKED_TABLE_CHUNK_VALUES // d)
        if R <= step:
            return decode(0, R)
        out = scale.new_empty((R, d), dtype=torch.float32)
        for a in range(0, R, step):
            b = min(a + step, R)
            out[a:b] = decode(a, b)
        return out

    def table_rows(self, name: str, idx) -> torch.Tensor:
        """fp32 [len(idx), d] values of selected rows of a table (CPU)."""
        e = self.entry(name)
        exact_table = e["kind"] == "exact" and e.get("role") == "table" and len(e["shape"]) == 2
        bf = e.get(block_float.KEY)
        if not exact_table and e["kind"] not in TABLE_KINDS:
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not a table")
        R, d = block_float.shape_of(e)
        ix = torch.as_tensor(idx, dtype=torch.int64).reshape(-1)
        if ix.numel() and (int(ix.min()) < 0 or int(ix.max()) >= R):
            raise IndexError(f"{name}: row index out of range [0, {R})")
        if not ix.numel():
            return torch.zeros(0, d)
        if exact_table:
            # Gather raw rows before interpreting the dtype. This keeps large tables
            # memory mapped and works even without native float8 advanced indexing.
            from fitq.convert.mapped_rows import gather_mmap_rows_raw

            def gather(n: str, count: int, at: np.ndarray) -> np.ndarray:
                mm, buf_base = self._part_buf(n)
                off, nb = self._part_loc(n, "data")
                return gather_mmap_rows_raw(mm, buf_base + off, count, nb // count, at, fd=self._part_fd(n))

            at = ix.cpu().numpy()
            rows = gather(name, R, at)
            if bf is not None:
                br = bf["block"][0]
                return torch.from_numpy(block_float.values(
                    name, e, self.tensors[bf["scale"]], rows, gather(bf["scale"], -(-R // br), at // br)))
            return torch.from_numpy(rows).view(_dtypes()[e["dtype"]]).reshape(-1, d).float()
        if e["kind"] in PACKED_ROW_KINDS:
            params = self.code_params(e)
            _, _, kS_e, V_e, _ = params
            rb = 4 * row_words(d, V_e, kS_e)
            part = "streams"
        else:
            rb = d
            part = "u8"
        mm, buf_base = self._part_buf(name)
        off, _ = self._part_loc(name, part)
        soff, _ = self._part_loc(name, "scale")
        from fitq.convert.mapped_rows import gather_mmap_rows_raw
        n = ix.cpu().numpy()
        raw = gather_mmap_rows_raw(mm, buf_base + off, R, rb, n, fd=self._part_fd(name))
        sc = np.frombuffer(mm, "<f2", R, buf_base + soff)
        scale = torch.from_numpy(sc[n].copy())
        del sc
        if e["kind"] == "int8row":
            return dequant_u8(torch.from_numpy(raw), scale, 128)
        return _decode_packed_table_rows(name, e, params, raw, scale)

    def packed(self, name: str) -> dict:
        """Raw stored fields of a ``packed`` or ``plain8`` matrix."""
        e = self.entry(name)
        if e["kind"] not in MATRIX_KINDS:
            raise KeyError(f"{name!r} is a {e['kind']} tensor, not packed / plain8")
        d = {k: v for k, v in e.items() if k != "parts"}
        d["s_row"] = self._s_row(name)
        d["in_signs"] = self.signs(e["sign_in"]) if e["sign_in"] is not None else None
        d["out_signs"] = unpack_signs(self._raw(name, "out_signs"), e["shape"][0], name) if e["rot_out"] > 1 else None
        if e["kind"] == "packed":
            _, L_e, kS_e, V_e, centre_e = self.code_params(e)
            d.setdefault("L", L_e)
            d.setdefault("kS", kS_e)
            d.setdefault("V", V_e)
            d.setdefault("centre", centre_e)
            d["states"] = self.states(name)
        else:
            d["u8"] = self.u8(name)
        return d

    def qvalues(self, name: str, *, device=None) -> torch.Tensor:
        """u8 code values q [N, K] (int64) of a packed tensor (rotated basis)."""
        return self._qvalues(name, device=device).to(torch.int64)

    def _qvalues(self, name: str, *, device=None) -> torch.Tensor:
        e = self.entry(name)
        if e["kind"] == "packed" and (device is None or torch.device(device).type == "cpu"):
            cc, _, _, _, _ = self.code_params(e)
            n, k = e["shape"]
            raw = self._streams_u32_rowmajor(name)
            q = torch.from_numpy(decode_full_tiles(raw, cc, name)).reshape(n // 16, k // 16, 16, 16)
            return untile(q).long()
        cc = self._cc(e["code"], V=e.get("V"), centre=e.get("centre"))
        if device is not None and torch.device(device).type == "mps" and e["kind"] == "packed":
            from fitq.convert.enc.metal import decode_packed_matrix, packed_decode_kernel

            kernel = packed_decode_kernel()
            if kernel is not None:
                return decode_packed_matrix(kernel, self._raw(name, "streams"), cc, e["shape"], device)
        st = self.states(name, device=device)
        return untile(cc.qbytes_cpu(st))

    def rotated(self, name: str, *, device=None) -> torch.Tensor:
        """W~ fp32 [N, K] (rotated basis) of a ``packed`` or ``plain8`` tensor."""
        e = self.entry(name)
        dev = torch.device(device) if device is not None else None
        if e["kind"] == "packed":
            _, _, _, _, centre_e = self.code_params(e)
            s_row = self._s_row(name)
            if dev is not None and dev.type != "cpu":
                s_row = s_row.to(dev)
            return dequant_packed(self._qvalues(name, device=dev), centre_e, e["unit"], s_row)
        if e["kind"] == "plain8":
            u = self.u8(name)
            s_row = self._s_row(name)
            if dev is not None and dev.type != "cpu":
                u, s_row = u.to(dev), s_row.to(dev)
            return dequant_u8(u, s_row)
        raise KeyError(f"{name!r} is a {e['kind']} tensor, not packed / plain8")

    def _rotated_rows(self, name, e, scales, a, b):
        """Decode complete tile rows into owned CPU storage."""
        n, k = e["shape"]
        mm, base = self._part_buf(name)
        if e["kind"] == "plain8":
            off, _ = self._part_loc(name, "u8")
            u = np.frombuffer(mm, np.uint8, (b-a)*k, base+off+a*k).copy()
            return dequant_u8(torch.from_numpy(u).view(b-a, k), scales[a:b])
        cc, _, bits, width, centre = self.code_params(e)
        words = words_per_stream(width, bits)
        off, nb = self._part_loc(name, "streams")
        tiles = np.frombuffer(mm, "<u4", nb//4, base+off).reshape(k//16, n//16, words)
        raw = tiles[:, a//16:b//16].transpose(1, 0, 2).copy().reshape(-1)
        del tiles
        q = torch.from_numpy(decode_full_tiles(raw, cc, name)).reshape((b-a) // 16, k // 16, 16, 16)
        return dequant_packed(untile(q), centre, e["unit"], scales[a:b])

    def weight(self, name: str) -> torch.Tensor:
        """W fp32 in the ORIGINAL basis on self.device."""
        e = self.entry(name)
        if e["kind"] in TABLE_KINDS:
            return self.table_values(name).to(self.device)
        if e["kind"] == "exact":
            return self.exact_tensor(name).to(self.device)
        if e["kind"] == "signs":
            raise KeyError(f"{name!r} is a sign vector, not a weight")
        N, K = e["shape"]
        U = rht_from_signs(K, e["rot_in"], self.signs(e["sign_in"]) if e["sign_in"] is not None else None, self.device)
        neg = unpack_signs(self._raw(name, "out_signs"), N, name) if e["rot_out"] > 1 else None
        if N * K <= ROW_CHUNK_ABOVE:
            Wr = self.rotated(name, device=self.device)
            return unrotate_weight(Wr, U, rht_from_signs(N, e["rot_out"], neg, self.device))
        scales = self._s_row(name)
        out = torch.empty(N, K, dtype=torch.float32, device=self.device)
        step = max(ROW_CHUNK, e["rot_out"])
        for a in range(0, N, step):
            b = min(N, a + step)
            V = rht_from_signs(b - a, e["rot_out"], neg[a:b] if neg is not None else None, self.device)
            out[a:b] = unrotate_weight(self._rotated_rows(name, e, scales, a, b).to(self.device), U, V)
        return out

    def exact_tensor(self, name: str) -> torch.Tensor:
        """An exact tensor as shipped (CPU); of a block-scaled one (``block_float``) the fp32 values, scale applied."""
        e = self.entry(name)
        if block_float.KEY in e:
            s = e[block_float.KEY]["scale"]
            return torch.from_numpy(
                block_float.decode(name, e, self.entry(s), self._raw(name, "data"), self._raw(s, "data")))
        dt = _dtypes()[e["dtype"]]
        raw = torch.from_numpy(self._raw(name, "data"))
        return raw.view(dt).reshape(e["shape"])

    # ---------------------------------------------------------------------------------------------- bench API
    def _index(self):
        self._lin: dict = {}
        self._experts: dict = {}
        for name, e in self.tensors.items():
            if e["kind"] in ("signs", "exact") or name in self.skipped:
                continue
            m = self.names.expert_re.match(name)
            mt = self.names.mtp_expert_re.match(name)
            if m or mt:
                if e["kind"] not in MATRIX_KINDS:
                    raise HxFormatError(f"{name}: an expert must be packed / plain8, got {e['kind']}")
                key = int(m.group(1)) if m else f"mtp.{int(mt.group(1))}"
                g = m or mt
                proj = self.names.canon_expert_proj(g.group(3))
                slot = self._experts.setdefault(key, {}).setdefault(int(g.group(2)), {})
                if proj in slot:
                    raise HxFormatError(
                        f"{name} and {slot[proj]} both map to expert {g.group(2)}.{proj} in layer {key}"
                    )
                slot[proj] = name
                continue
            if name == self.names.head:
                key = (-1, "lm_head")
            elif name == self.names.embedding:
                key = (-1, "embed_tokens")
            else:
                m = self.names.lin_re.match(name)
                key = (int(m.group(1)), m.group(2)) if m else (e["layer"], name[:-7] if name.endswith(".weight") else name)
            if key in self._lin:
                raise HxFormatError(f"{name} and {self._lin[key]} both map to linear {key}")
            self._lin[key] = name
        for l, ex in self._experts.items():
            if sorted(ex) != list(range(len(ex))):
                raise HxFormatError(
                    f"layer {l}: experts must be 0..E-1, each with gate_up (or gate+up, or up) and down"
                )
            kind_sets = {frozenset(v) for v in ex.values()}
            if len(kind_sets) != 1 or next(iter(kind_sets)) not in (
                frozenset({"gate_up", "down"}),
                frozenset({"gate", "up", "down"}),
                frozenset({"up", "down"}),
            ):
                raise HxFormatError(
                    f"layer {l}: experts must be 0..E-1, each with gate_up (or gate+up, or up) and down"
                )

    def linears(self):
        """(layer, name, W fp32 original basis) of every packed / plain8 matrix and table."""
        tail = [(-1, "lm_head"), (-1, "embed_tokens")]
        keys = sorted(k for k in self._lin if k not in tail) + [k for k in tail if k in self._lin]
        for k in keys:
            yield k[0], k[1], self.weight(self._lin[k])

    def linear_names(self) -> dict:
        """{(layer, short name): tensor name} of every linear linears() yields."""
        return dict(self._lin)

    def experts(self, layer):
        """{'gate_up_proj': [E, 2I, D], 'down_proj': [E, D, I]} fp32 original basis on self.device, or None.

        Experts of different widths come padded to the layer's full width I with zero neurons."""
        key = "mtp.0" if layer == "mtp" else layer
        if not (_int(key) or (isinstance(key, str) and re.fullmatch(r"mtp\.[0-9]+", key))):
            raise KeyError(f"experts({layer!r}): a decoder layer int, 'mtp' or 'mtp.<i>'")
        ex = self._experts.get(key)
        if ex is None:
            return None
        E = len(ex)
        if str(key) in self.ragged_experts:
            I = RAGGED_BLOCK * self.ragged_experts[str(key)]["full_blocks"]
            gu, dn = zip(*(self._padded_expert(ex[e], I) for e in range(E)))
            return {"gate_up_proj": torch.stack(gu), "down_proj": torch.stack(dn)}
        if "gate_up" in ex[0]:
            gu = torch.stack([self.weight(ex[e]["gate_up"]) for e in range(E)])
        elif "gate" in ex[0]:
            gu = torch.stack(
                [torch.cat([self.weight(ex[e]["gate"]), self.weight(ex[e]["up"])], dim=0) for e in range(E)]
            )
        else:
            gu = torch.stack([self.weight(ex[e]["up"]) for e in range(E)])
        return {
            "gate_up_proj": gu,
            "down_proj": torch.stack([self.weight(ex[e]["down"]) for e in range(E)]),
        }

    def _padded_expert(self, pr: dict, I: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(gate_up, down) of one expert with zero neurons added up to width I: zero columns of ``down``, zero rows
        at the end of the gate half and of the up half."""
        down = self.weight(pr["down"])
        n = down.shape[1]
        rows = torch.cat([self.weight(pr[p]) for p in ("gate_up", "gate", "up") if p in pr])
        pad = torch.nn.functional.pad
        return torch.cat([pad(half, (0, 0, 0, I - n)) for half in rows.split(n)]), pad(down, (0, I - n))

    def input_rotation(self, layer, name: str):
        """(signs float32 +-1 [in], block) of a matrix's input rotation, or None (rot_in = 1)."""
        m = self.names.short_expert_re.fullmatch(name)
        if m:
            ex = self._experts.get("mtp.0" if layer == "mtp" else layer, {}).get(int(m.group(1)))
            proj = self.names.canon_expert_proj(m.group(2))
            if ex is None:
                raise KeyError(f"{self.path}: no routed expert {m.group(1)}.{m.group(2)} in layer {layer!r}")
            if proj == "gate_up" and proj not in ex and "gate" in ex and "up" in ex:
                eg, eu = self.tensors[ex["gate"]], self.tensors[ex["up"]]
                if (eg.get("rot_in"), eg.get("sign_in")) != (eu.get("rot_in"), eu.get("sign_in")):
                    raise HxFormatError(
                        f"{self.path}: unfused expert {m.group(1)} gate/up have mismatched input rotations"
                    )
                e = eg
            elif proj in ex:
                e = self.tensors[ex[proj]]
            else:
                raise KeyError(f"{self.path}: no routed expert {m.group(1)}.{m.group(2)} in layer {layer!r}")
        elif (layer, name) in self._lin:
            e = self.tensors[self._lin[(layer, name)]]
        else:
            raise KeyError(f"{self.path}: no linear ({layer}, {name!r})")
        if e["kind"] not in MATRIX_KINDS or e["rot_in"] == 1:
            return None
        return 1.0 - 2.0 * self.signs(e["sign_in"]).float(), e["rot_in"]

    def exact(self) -> dict:
        """{checkpoint name: :meth:`exact_tensor`} of every exact tensor (excluding skipped unknown records and the
        scales of block-scaled tensors, whose values have them applied)."""
        scales = block_float.scales(self.tensors, self.skipped)
        return {
            n: self.exact_tensor(n)
            for n in sorted(self.tensors)
            if self.tensors[n]["kind"] == "exact" and n not in self.skipped and n not in scales
        }


_DECODER_LAYER_KEY_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")


def _ragged_decoder_layers(ragged: dict | None) -> list[int]:
    """Sorted decoder-layer indices listed in ``ragged`` (ignoring drafting ``mtp.*`` layers)."""
    if not isinstance(ragged, dict):
        return []
    out: list[int] = []
    for k in ragged:
        if isinstance(k, str) and _DECODER_LAYER_KEY_RE.fullmatch(k):
            out.append(int(k))
        elif _int(k) and k >= 0:
            out.append(int(k))
    return sorted(out)


def refuse_ragged_experts(f, layer, what: str) -> None:
    """Raise for a consumer that needs every routed expert of ``layer`` stored at the layer's full width."""
    key = "mtp.0" if layer == "mtp" else str(layer)
    if key in (getattr(f, "ragged_experts", None) or {}):
        raise HxFormatError(
            f"{getattr(f, 'path', '?')}: layer {key} has routed experts of different widths "
            f"(meta.{RAGGED_FEATURE}), which {what} does not support"
        )


def refuse_ragged_decoder_layers(target, what: str) -> None:
    """Fail-fast check for consumers that cannot run a checkpoint with ragged decoder-layer routed experts.

    ``target`` may be an open ``HxFile`` or a checkpoint path (folder / ``fitq_manifest.json``).
    For a path, reads only the manifest JSON (zero full-shard hashing) and ignores drafting-only
    ``mtp.*`` entries.
    """
    if isinstance(target, (str, os.PathLike)):
        path = resolve_weights_path(target)
        if not path.is_file():
            return
        try:
            hdr = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(hdr, dict):
            return
        meta = hdr.get("meta")
        tensors = hdr.get("tensors")
        if not isinstance(meta, dict):
            return
        if RAGGED_FEATURE in (meta.get("required_features") or []) or RAGGED_FEATURE in meta:
            ragged = _ragged_summary(meta, str(path))
        elif isinstance(tensors, dict) and meta.get("names") is not None:
            ragged = check_ragged_experts(meta, tensors, str(path))
        else:
            ragged = {}
    else:
        path = getattr(target, "path", "?")
        ragged = getattr(target, "ragged_experts", None) or {}
    layers = _ragged_decoder_layers(ragged)
    if layers:
        label = f"layer {layers[0]}" if len(layers) == 1 else f"layers {layers}"
        verb = "has" if len(layers) == 1 else "have"
        raise HxFormatError(
            f"{path}: {label} {verb} routed experts of different widths "
            f"(meta.{RAGGED_FEATURE}), which {what} does not support"
        )


def read(path, device="cpu", need=None) -> HxFile:
    """Parse and validate a FITQ 2.0 checkpoint (reads complete and layer-set partial checkpoints)."""
    return HxFile(path, device, need)


def load(path, device="cpu", allow_partial: bool = False, need=None, *, allow_trim: bool = False) -> HxFile:
    """Load a complete FITQ 2.0 checkpoint (refuses partial/trimmed checkpoints unless explicitly allowed)."""
    f = HxFile(path, device, need)
    if f.partial is not None and not allow_partial:
        f.close()
        raise HxFormatError(
            f"{path}: a layer-set file (meta partial {f.partial!r}), not a complete model; "
            f"load(..., allow_partial=True) to read it"
        )
    if f.trim is not None and not (allow_trim or allow_partial):
        f.close()
        raise HxFormatError(
            f"{path}: a trimmed engine-check file (meta trim {f.trim!r}), not a complete model; "
            f"load(..., allow_trim=True) to read it"
        )
    return f


FitqFile = HxFile
