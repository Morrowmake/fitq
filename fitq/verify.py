# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 model folder verifier (``fitq verify DIR``).

Verifies:
  1. ``model.fitq`` header syntax, signature, ``weights_sha256``, exact file size, and non-overlapping payload offsets.
  2. Per-tensor payload SHA-256 hashes (every tensor byte checked against ``meta.tensor_sha256``).
  3. Whole-file SHA-256 sidecar (``<fitq file>.sha256``): checked if present (a digest-matching sidecar whose
     embedded filename differs from the verified file warns instead of passing silently), written or refreshed
     if ``--write-sha256``.
  4. Strict FITQ format & code allow-list (6 kinds: ``packed, plain8, int8row, packedrow, exact, signs``;
     7 codes: ``t2, t2p5, t3, t3p5, t4, t5, t6``; explicit ``meta.names`` required; ``packedrow`` ``d % 32 == 0`` &
     zero tail pad bits; unified ``int8row`` ``u in [0..255]``; refuses retired kinds and legacy snapshots).
  5. Zero NaN / Inf values in every FP16 row scale (``s_row`` / ``scale``) across all quantized tensors.
  6. Native Tensor Parallelism (TP) compatibility computed from stored column-sharded ``(K, rot_in)``.
  7. Model folder completeness: ``config.json`` + tokenizer files + ``meta.source_files`` byte-exact hashes.

Exits 0 on PASS and 1 on any integrity / conformance failure (never silently skips).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from fitq.budget import memory as mem
from fitq.convert.a8 import a8_block_size_for
from fitq.convert.runtime.atomic import atomic_write_text
from fitq.format import codes as fitq_codes
from fitq.format import container as hx
from fitq.format import reader as hx_reader
from fitq.format.hadamard import (
    TP_COL_SHARDED_SUFFIXES,
    TP_ROW_SHARDED_SUFFIXES,
    is_fused_gate_up_name,
    native_tp_compatibility,
)

VALID_FITQ10_KINDS = frozenset({"packed", "plain8", "int8row", "packedrow", "exact", "signs"})
VALID_FITQ10_CODES = frozenset(fitq_codes.CODES_10.keys())
VALID_FITQ20_CODES = frozenset(fitq_codes.CODES_20.keys())
V2_SNAPSHOTS = frozenset({"2.0-dev", "2.0"})
VALID_VERIFY_SNAPSHOTS = frozenset({"1.0", "2.0-dev", "2.0"})
RETIRED_KINDS = frozenset({"plain6", "int6row", "packed4row", "nvfp4", "mxfp8"})
TOKENIZER_CANDIDATES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "spiece.model",
    "tekken.json",
    "tiktoken.model",
)


class VerifyError(ValueError):
    """Hard integrity or conformance failure."""


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_sha256_sidecar(path: Path) -> tuple[str, str | None]:
    """Return ``(digest, filename)`` from a ``sha256sum``-style sidecar.

    ``filename`` is the optional second field (leading ``*`` binary-mode marker stripped),
    or ``None`` when the sidecar carries only the digest. The digest is always validated.
    """
    txt = path.read_text(encoding="utf-8").strip()
    if not txt:
        raise VerifyError(f"{path}: empty sha256 sidecar")
    parts = txt.splitlines()[0].strip().split(None, 1)
    digest = parts[0].lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise VerifyError(f"{path}: malformed SHA-256 digest {digest!r}")
    name: str | None = None
    if len(parts) > 1:
        name = parts[1].strip().lstrip("*").strip() or None
    return digest, name


def _is_col_sharded_tensor(name: str) -> bool:
    stem = name[:-len(".weight")] if name.endswith(".weight") else name
    return stem.endswith(TP_COL_SHARDED_SUFFIXES)


def _is_row_sharded_tensor(name: str) -> bool:
    stem = name[:-len(".weight")] if name.endswith(".weight") else name
    return stem.endswith(TP_ROW_SHARDED_SUFFIXES)


def _is_fused_gate_up_tensor(name: str, shape: list, tensors: dict) -> bool:
    """True when a row-sharded tensor is a fused ``[gate; up]`` matrix (both halves TP-sharded individually)."""
    if not is_fused_gate_up_name(name):
        return False
    stem = name[:-len(".weight")] if name.endswith(".weight") else name
    if stem.endswith(".gate_up"):
        down_name = (
            name[: -len(".gate_up")] + ".down"
            if name.endswith(".gate_up")
            else stem[: -len(".gate_up")] + ".down.weight"
        )
        down_e = tensors.get(down_name)
        if isinstance(down_e, dict):
            dsh = down_e.get("shape")
            if isinstance(dsh, list) and len(dsh) >= 2 and int(dsh[-1]) == int(shape[-2]):
                return False
    return True


def verify_target(
    target: Path | str,
    *,
    write_sha256: bool = False,
    check_payloads: bool = True,
    require_folder_files: bool | None = None,
    allow_trim: bool = False,
    workers: int | None = None,
) -> dict:
    """Verify a FITQ 1.0 model folder (containing ``model.fitq``) or standalone ``.fitq`` file.

    Returns a structured receipt dictionary (``ok: True`` on pass); raises ``VerifyError`` on any failure.
    """
    p = Path(target)
    if p.is_dir():
        folder = p
        try:
            fitq_path = hx.resolve_weights_path(p)
        except hx.HxFormatError as e:
            raise VerifyError(str(e)) from None
        is_folder = True
    else:
        fitq_path = p
        folder = p.parent
        is_folder = False

    if require_folder_files is None:
        require_folder_files = is_folder

    if not fitq_path.is_file():
        raise VerifyError(f"{fitq_path}: FITQ file not found")

    errors: list[str] = []
    warnings: list[str] = []

    file_size = fitq_path.stat().st_size
    try:
        hdr_len, hdr, raw_text = hx.read_header_text(fitq_path)
    except (hx.HxFormatError, ValueError, OSError) as e:
        raise VerifyError(f"{fitq_path}: unreadable FITQ header: {e}") from None

    meta = hdr.get("meta") or {}
    tensors = hdr.get("tensors") or {}
    hdr_ver = int(hdr.get("version", hx.FORMAT_VERSION))
    is_v2 = hdr_ver >= hx.FORMAT_VERSION_20
    if not isinstance(tensors, dict) or not tensors:
        raise VerifyError(f"{fitq_path}: header contains no tensors")
    if is_v2 and hdr.get("tile_order") != hx.TILE_ORDER_V2:
        errors.append(f"tile_order {hdr.get('tile_order')!r} != expected {hx.TILE_ORDER_V2!r}")

    # 1. Strict FITQ 1.0 / 2.0-dev header, explicit meta.names, forbidden keys & signature checks
    snap = meta.get("snapshot")
    if fitq_codes.is_legacy(meta) or snap not in VALID_VERIFY_SNAPSHOTS:
        errors.append(f"unsupported FITQ snapshot {snap!r} (expected one of {sorted(VALID_VERIFY_SNAPSHOTS)})")
    valid_codes = VALID_FITQ20_CODES if (is_v2 or snap in V2_SNAPSHOTS) else VALID_FITQ10_CODES
    rf: list[str] = []
    if is_v2 or snap in V2_SNAPSHOTS:
        try:
            rf = hx.check_required_features(meta, str(fitq_path), version=hdr_ver)
        except hx.HxFormatError as e:
            errors.append(str(e))
    if "sizes" in meta:
        errors.append(f"meta.sizes: forbidden in a FITQ {snap} header (SPEC §4.2.1 / §11.1)")
    if "stats" in meta:
        errors.append(f"meta.stats: forbidden in a FITQ {snap} header (store in fitq_stats.json; SPEC §4.2.1 / §11.1)")
    if is_v2:
        try:
            hx.check_partial(meta, tensors, str(fitq_path))
        except hx.HxFormatError as e:
            errors.append(str(e))
    if meta.get("trim") is not None and not allow_trim:
        errors.append(
            f"meta.trim: trimmed engine-check checkpoint ({meta['trim']!r}) is not a complete model"
        )

    try:
        hx.Names.of_meta(meta)
    except hx.HxFormatError as e:
        errors.append(str(e))

    shards_meta: list[dict] = []
    try:
        shards_meta = hx.check_shards_meta(meta, tensors, str(fitq_path), required_features=rf, version=hdr_ver)
    except hx.HxFormatError as e:
        errors.append(str(e))
    is_sharded = bool(shards_meta)
    shard_sizes_actual: list[int] = []
    shard_paths: list[Path] = []
    shard_st_headers: list[dict | None] = []
    shard_data_offsets: list[int] = []
    shard_pad_spans: list[list[tuple[int, int, str]]] = []
    if is_sharded:
        try:
            exp_shard_sizes = hx.expected_shard_sizes(hdr)
        except Exception as e:
            errors.append(f"expected_shard_sizes check failed: {e}")
            exp_shard_sizes = []
        for si, sm in enumerate(shards_meta):
            sp = fitq_path.parent / sm["file"]
            shard_paths.append(sp)
            if not sp.is_file():
                errors.append(f"missing shard file {sm['file']!r}")
                shard_sizes_actual.append(0)
                shard_st_headers.append(None)
                shard_data_offsets.append(0)
                shard_pad_spans.append([])
            else:
                sz_s = sp.stat().st_size
                shard_sizes_actual.append(sz_s)
                if sz_s != sm["bytes"]:
                    errors.append(f"shard {sm['file']!r}: file size {sz_s} B != header declared {sm['bytes']} B")
                if si < len(exp_shard_sizes) and sz_s < exp_shard_sizes[si]:
                    errors.append(
                        f"shard {sm['file']!r}: file size {sz_s} B < format-rule minimum {exp_shard_sizes[si]} B"
                    )
                if is_v2:
                    try:
                        with open(sp, "rb") as sf_hdr:
                            doff, st_hdr, pspans = hx.read_safetensors_header(sf_hdr, sz_s, sm["file"])
                        if doff != sm.get("data_offset"):
                            errors.append(
                                f"shard {sm['file']!r}: data_offset {doff} != manifest {sm.get('data_offset')}"
                            )
                        shard_st_headers.append(st_hdr)
                        shard_data_offsets.append(doff)
                        shard_pad_spans.append(pspans)
                    except hx.HxFormatError as e:
                        errors.append(str(e))
                        shard_st_headers.append(None)
                        shard_data_offsets.append(0)
                        shard_pad_spans.append([])
                else:
                    shard_st_headers.append(None)
                    shard_data_offsets.append(0)
                    shard_pad_spans.append([])

    try:
        exp_size = hx.expected_size(hdr)
        if file_size != exp_size:
            errors.append(f"file size mismatch: actual {file_size} B != header expected {exp_size} B")
    except Exception as e:
        errors.append(f"expected_size check failed: {e}")

    try:
        stored_sig, comp_sig = hx.stored_signature10(raw_text)
        if stored_sig != comp_sig:
            errors.append(f"header signature mismatch: stored {stored_sig[:16]} != computed {comp_sig[:16]}")
        comp_wsha = hx.header_weights_sha256(hdr, raw_text)
        if meta.get("weights_sha256") != comp_wsha:
            errors.append(
                f"weights_sha256 mismatch: stored {str(meta.get('weights_sha256'))[:16]} != computed {comp_wsha[:16]}"
            )
    except Exception as e:
        errors.append(f"header signature check failed: {e}")
        comp_wsha = None

    # 2. Check FITQ 1.0 record invariants, strict sorted 64B-aligned layout + zero gaps, and windowed parallel mmap SHA-256 + scales
    data_base = hx.PREFIX_BYTES + hdr_len
    kind_counts: Counter[str] = Counter()
    code_counts: Counter[str] = Counter()
    role_bytes: Counter[str] = Counter()
    col_sharded: list[tuple[int, int]] = []
    row_sharded: list[tuple[int, int]] = []
    fused_gate_up: list[tuple[int, int]] = []
    scales_checked = 0
    nan_inf_scales: list[str] = []
    zero_scales: list[str] = []
    payloads_checked = 0

    tsha_map = meta.get("tensor_sha256")
    if check_payloads:
        if not isinstance(tsha_map, dict):
            errors.append("meta.tensor_sha256: missing or not an object")
            tsha_map = {}
        else:
            extra_sha = sorted(set(tsha_map) - set(tensors))
            if extra_sha:
                errors.append(f"meta.tensor_sha256 has {len(extra_sha)} extra key(s) not in tensors: {extra_sha[:5]}")
    else:
        tsha_map = tsha_map if isinstance(tsha_map, dict) else {}

    # Pre-validate metadata, entry schemas, and strict layout order/alignment
    tensor_jobs_by_shard: dict[int, list[tuple[str, str, list[tuple[str, int, int, bool]], str | None]]] = {}
    gap_spans_by_shard: dict[int, list[tuple[int, int, str]]] = {}
    pos_rel_by_shard: dict[int, int] = {}
    layout_ok_by_shard: dict[int, bool] = {}
    per_shard_expected_st_keys: dict[int, set[str]] = {}
    expected_weight_map: dict[str, str] = {}
    st_name_owner: dict[str, str] = {}
    if is_v2 and is_sharded:
        for si in range(len(shards_meta)):
            gap_spans_by_shard[si] = list(shard_pad_spans[si])
            tensor_jobs_by_shard[si] = []
            per_shard_expected_st_keys[si] = set()
            layout_ok_by_shard[si] = True
            pos_rel_by_shard[si] = 0
    for name, e in sorted(tensors.items()):
        kind = e.get("kind")
        kind_s = str(kind or "")
        kind_counts[kind_s] += 1
        s_key = int(e["shard"]) if (is_sharded and hx._int(e.get("shard")) and 0 <= int(e["shard"]) < len(shards_meta)) else -1
        if s_key not in pos_rel_by_shard:
            pos_rel_by_shard[s_key] = 0
            layout_ok_by_shard[s_key] = True
            tensor_jobs_by_shard[s_key] = []
            gap_spans_by_shard[s_key] = []
        if not isinstance(kind, str) or kind in RETIRED_KINDS or kind not in VALID_FITQ10_KINDS:
            errors.append(f"tensor {name!r}: invalid or retired FITQ 1.0 kind {kind!r}")
            layout_ok_by_shard[s_key] = False
        else:
            if kind in ("packed", "packedrow"):
                code_raw = e.get("code")
                if not isinstance(code_raw, str) or code_raw not in valid_codes:
                    errors.append(f"tensor {name!r}: invalid or non-string {kind} code {code_raw!r} for snapshot {snap!r}")
                else:
                    code_counts[code_raw] += 1
            if not is_v2 and e.get("s_row_dtype") == "fp32":
                if snap not in V2_SNAPSHOTS:
                    errors.append(f"tensor {name!r}: s_row_dtype='fp32' requires snapshot '2.0-dev' or '2.0' (got {snap!r})")
                elif "fp32_scales" not in rf:
                    errors.append(f"tensor {name!r}: s_row_dtype='fp32' requires 'fp32_scales' in meta.required_features")
            try:
                hx_reader._check_entry(
                    name, e, tensors, snap if snap in VALID_VERIFY_SNAPSHOTS else "1.0", legacy=False, version=hdr_ver
                )
            except (hx.HxFormatError, hx.HxUnknownRecord, KeyError, TypeError, ValueError) as exc:
                errors.append(f"tensor {name!r}: {exc}")

        shape = e.get("shape") or []
        if kind in ("packed", "plain8") and isinstance(shape, list) and len(shape) >= 2:
            if _is_col_sharded_tensor(name):
                col_sharded.append((int(shape[-1]), int(e.get("rot_in") or 1)))
            if _is_fused_gate_up_tensor(name, shape, tensors):
                fused_gate_up.append((int(shape[-2]), int(e.get("rot_out") or 1)))
            elif _is_row_sharded_tensor(name):
                row_sharded.append((int(shape[-2]), int(e.get("rot_out") or 1)))

        parts = e.get("parts") or {}
        role = str(e.get("role") or "other")
        part_bytes_sum = 0
        part_list: list[tuple[str, int, int, bool]] = []
        if is_v2:
            st_hdr = shard_st_headers[s_key] if (0 <= s_key < len(shard_st_headers)) else None
            doff = shard_data_offsets[s_key] if (0 <= s_key < len(shard_data_offsets)) else 0
            fname_s = shards_meta[s_key]["file"] if (0 <= s_key < len(shards_meta)) else ""
            if isinstance(parts, dict) and st_hdr is not None:
                for pname, st_name in sorted(parts.items()):
                    if not isinstance(st_name, str) or not st_name or hx.is_pad_tensor_name(st_name):
                        errors.append(f"tensor {name!r} part {pname!r}: invalid safetensors name {st_name!r}")
                        continue
                    st_ent = st_hdr.get(st_name)
                    if not isinstance(st_ent, dict):
                        errors.append(f"tensor {name!r} part {pname!r}: safetensors tensor {st_name!r} missing in {fname_s!r}")
                        continue
                    s0, s1 = int(st_ent["data_offsets"][0]), int(st_ent["data_offsets"][1])
                    nbytes = s1 - s0
                    abs_start = doff + s0
                    try:
                        want_nm, want_dt, want_sh, want_nb, _ = hx.safetensors_part_spec(
                            name, e, pname, snapshot=snap if snap in VALID_VERIFY_SNAPSHOTS else "2.0-dev"
                        )
                        if st_name != want_nm or st_ent["dtype"] != want_dt or st_ent["shape"] != want_sh or nbytes != want_nb:
                            errors.append(
                                f"tensor {name!r} part {pname!r} ({st_name!r}): shard has dtype={st_ent['dtype']} "
                                f"shape={st_ent['shape']} bytes={nbytes}, expected dtype={want_dt} shape={want_sh} bytes={want_nb}"
                            )
                    except Exception as exc:
                        errors.append(
                            f"tensor {name!r} part {pname!r} ({st_name!r}): part spec validation failed: {exc}"
                        )
                    per_shard_expected_st_keys[s_key].add(st_name)
                    if st_name in expected_weight_map:
                        errors.append(
                            f"tensor {name!r} part {pname!r}: duplicate safetensors tensor name {st_name!r} "
                            f"(already claimed by {st_name_owner[st_name]})"
                        )
                    else:
                        st_name_owner[st_name] = f"{name}.{pname}"
                        expected_weight_map[st_name] = fname_s
                    part_bytes_sum += nbytes
                    is_scale = (
                        (kind in ("packed", "plain8") and pname == "s_row")
                        or (kind in ("int8row", "packedrow") and pname == "scale")
                    )
                    part_list.append((pname, abs_start, nbytes, is_scale))
        else:
            buf_base = 0 if is_sharded else data_base
            buf_limit = shard_sizes_actual[s_key] if (is_sharded and s_key >= 0) else file_size
            if isinstance(parts, dict):
                for pname, pv in sorted(parts.items()):
                    if not isinstance(pv, list) or len(pv) != 2 or not (hx._int(pv[0]) and hx._int(pv[1])):
                        errors.append(f"tensor {name!r} part {pname!r}: invalid [offset, nbytes] {pv!r}")
                        layout_ok_by_shard[s_key] = False
                        continue
                    off, nbytes = int(pv[0]), int(pv[1])
                    abs_start = buf_base + off
                    abs_end = abs_start + nbytes
                    if off < 0 or nbytes < 0 or abs_end > buf_limit:
                        errors.append(f"tensor {name!r} part {pname!r}: out-of-bounds [{abs_start}, {abs_end}) > {buf_limit}")
                        layout_ok_by_shard[s_key] = False
                        continue
                    if layout_ok_by_shard[s_key]:
                        pos_rel = pos_rel_by_shard[s_key]
                        if off % hx.ALIGN != 0:
                            errors.append(f"tensor {name!r} part {pname!r}: offset {off} is not {hx.ALIGN}-byte aligned (SPEC §4.3)")
                            layout_ok_by_shard[s_key] = False
                        elif off < pos_rel:
                            errors.append(f"tensor {name!r} part {pname!r}: offset {off} overlaps previous part (ends at {pos_rel})")
                            layout_ok_by_shard[s_key] = False
                        elif off != hx._align(pos_rel):
                            errors.append(f"tensor {name!r} part {pname!r}: offset {off} != expected aligned offset {hx._align(pos_rel)} (SPEC §4.3)")
                            layout_ok_by_shard[s_key] = False
                        else:
                            if off > pos_rel:
                                gap_spans_by_shard[s_key].append((buf_base + pos_rel, buf_base + off, f"{name}.{pname}"))
                            pos_rel_by_shard[s_key] = off + nbytes
                    part_bytes_sum += nbytes
                    is_scale = (
                        (kind in ("packed", "plain8") and pname == "s_row")
                        or (kind in ("int8row", "packedrow") and pname == "scale")
                    )
                    part_list.append((pname, abs_start, nbytes, is_scale))

        role_bytes[role] += part_bytes_sum
        want_tsha = tsha_map.get(name) if check_payloads else None
        if check_payloads and name not in tsha_map:
            errors.append(f"tensor {name!r}: missing from meta.tensor_sha256")
        tensor_jobs_by_shard[s_key].append((name, kind_s, part_list, want_tsha))

    if is_v2 and is_sharded:
        for si, sm in enumerate(shards_meta):
            st_hdr = shard_st_headers[si]
            if st_hdr is not None:
                actual_keys = {k for k in st_hdr if k != "__metadata__" and not hx.is_pad_tensor_name(k)}
                extra_st = sorted(actual_keys - per_shard_expected_st_keys.get(si, set()))
                if extra_st:
                    errors.append(f"shard {sm['file']!r}: unlisted safetensors tensor(s): {extra_st[:5]}")
        if shards_meta:
            try:
                idx_p = fitq_path.parent / hx.index_name_for_shards(shards_meta)
                hx.check_safetensors_index(idx_p, expected_weight_map, str(fitq_path))
            except hx.HxFormatError as e:
                errors.append(str(e))
    elif is_sharded:
        for si, sm in enumerate(shards_meta):
            if layout_ok_by_shard.get(si, True) and shard_paths[si].is_file():
                if pos_rel_by_shard.get(si, 0) != shard_sizes_actual[si]:
                    errors.append(f"shard {sm['file']!r}: size {shard_sizes_actual[si]} B != end of payload {pos_rel_by_shard.get(si, 0)} B")
    elif layout_ok_by_shard.get(-1, True) and data_base + pos_rel_by_shard.get(-1, 0) != file_size:
        errors.append(f"file size {file_size} B != end of payload {data_base + pos_rel_by_shard.get(-1, 0)} B")

    # Lockstep windowed mmap verification: hashes payloads & scales in parallel across shards/tensors
    # (hashlib.sha256 releases the GIL in C) with deterministic error & receipt ordering.
    n_workers = max(1, min(8, os.cpu_count() or 4)) if workers is None else max(1, int(workers))

    def _check_one_tensor(job: tuple[str, str, list[tuple[str, int, int, bool]], str | None], mm_buf):
        name, _kind, part_list, want_tsha = job
        t_errors: list[str] = []
        t_scales = 0
        has_nan_inf = False
        has_zero = False
        thash = hashlib.sha256() if check_payloads else None
        rec_e = tensors[name]
        with memoryview(mm_buf) as mv:
            for pname, abs_start, nbytes, is_scale in part_list:
                with mv[abs_start : abs_start + nbytes] as buf:
                    if is_scale:
                        is_fp32_scale = (
                            _kind in ("packed", "plain8")
                            and pname == "s_row"
                            and (is_v2 or rec_e.get("s_row_dtype") == "fp32")
                        )
                        elem_sz = 4 if is_fp32_scale else 2
                        scale_dt = "<f4" if is_fp32_scale else "<f2"
                        if len(buf) != nbytes or nbytes % elem_sz != 0:
                            t_errors.append(
                                f"tensor {name!r} part {pname!r}: truncated or misaligned {'fp32' if is_fp32_scale else 'fp16'} scale ({len(buf)} B)"
                            )
                        else:
                            arr = np.frombuffer(buf, dtype=scale_dt)
                            t_scales += int(arr.size)
                            if not bool(np.isfinite(arr).all()):
                                has_nan_inf = True
                            if bool((arr == 0).any()):
                                has_zero = True
                            if is_fp32_scale and bool((np.abs(arr) < hx.FP32_NORMAL_MIN).any()):
                                has_zero = True
                            del arr
                        if thash is not None:
                            thash.update(buf)
                    elif thash is not None:
                        step = 1 << 24
                        for p0 in range(0, nbytes, step):
                            with buf[p0 : min(nbytes, p0 + step)] as sl:
                                thash.update(sl)
                    if (_kind == "signs" and pname == "bits") or (_kind in ("packed", "plain8") and pname == "out_signs"):
                        if _kind == "signs":
                            raw_n = rec_e.get("n")
                            nbits = raw_n if (isinstance(raw_n, int) and not isinstance(raw_n, bool)) else 0
                        else:
                            sh_s = rec_e.get("shape")
                            raw_m = sh_s[0] if (isinstance(sh_s, list) and len(sh_s) >= 1) else 0
                            nbits = raw_m if (isinstance(raw_m, int) and not isinstance(raw_m, bool)) else 0
                        if nbits > 0 and (nbits % 32) != 0 and nbytes >= 4:
                            if (int.from_bytes(buf[-4:], "little") >> (nbits % 32)) != 0:
                                t_errors.append(f"tensor {name!r} part {pname!r}: non-zero unused sign pad bits (SPEC §5.5)")
                    elif _kind == "exact" and pname == "data" and rec_e.get("dtype") == "BOOL" and nbytes > 0:
                        arr_b = np.frombuffer(buf, dtype=np.uint8)
                        if bool((arr_b > 1).any()):
                            t_errors.append(f"tensor {name!r}: BOOL exact tensor contains byte > 1 (SPEC §5.4)")
                        del arr_b
                    elif _kind == "packedrow" and pname == "streams":
                        sh_e = rec_e.get("shape") or []
                        cname_e = rec_e.get("code")
                        if (isinstance(sh_e, list) and len(sh_e) == 2
                                and hx._int(sh_e[0]) and sh_e[0] > 0
                                and hx._int(sh_e[1]) and sh_e[1] > 0 and sh_e[1] % 32 == 0
                                and cname_e in valid_codes):
                            R_e, d_e = int(sh_e[0]), int(sh_e[1])
                            nf_e, r_e = hx.pieces(d_e)
                            if r_e:
                                cc_e, _, kS_e, V_e, _ = hx.entry_code_params(
                                    rec_e, snapshot=snap if snap in VALID_VERIFY_SNAPSHOTS else "1.0"
                                )
                                if cc_e.pm.is_split:
                                    n_st = r_e // V_e
                                    W_c, W_f = hx.split_ring_words(n_st, cc_e.pm.kS_c, cc_e.pm.f_bits)
                                    W_full = hx.words_per_stream(V_e, kS_e)
                                    rw_e = nf_e * W_full + W_c + W_f
                                    if nbytes == 4 * R_e * rw_e:
                                        arr_u4 = np.frombuffer(buf, dtype="<u4").reshape(R_e, rw_e)
                                        cpad = 32 * W_c - n_st * cc_e.pm.kS_c
                                        if cpad and int(np.count_nonzero(arr_u4[:, nf_e * W_full + W_c - 1] & np.uint32((1 << cpad) - 1))):
                                            t_errors.append(f"tensor {name!r}: non-zero coarse pad bits in packedrow tail piece (SPEC §5.6)")
                                        if cc_e.pm.f_bits == 3 and (n_st % 8 == 4):
                                            if int(np.count_nonzero((arr_u4[:, -2] | arr_u4[:, -1]) & np.uint32(0xC0C0C0C0))):
                                                t_errors.append(f"tensor {name!r}: non-zero fine pad bits in packedrow tail piece")
                                        elif cc_e.pm.f_bits == 1 and (n_st % 8) != 0:
                                            rem_f = n_st % 8
                                            fpad_byte = (~((1 << rem_f) - 1)) & 0xFF
                                            fpad_mask = np.uint32(fpad_byte * 0x01010101)
                                            if int(np.count_nonzero(arr_u4[:, -1] & fpad_mask)):
                                                t_errors.append(f"tensor {name!r}: non-zero fine pad bits in packedrow tail piece")
                                        del arr_u4
                                else:
                                    rw_e = hx.row_words(d_e, V_e, kS_e)
                                    if nbytes == 4 * R_e * rw_e:
                                        arr_u4 = np.frombuffer(buf, dtype="<u4").reshape(R_e, rw_e)
                                        pad = -(r_e // V_e * kS_e) % 32
                                        if pad and int(np.count_nonzero(arr_u4[:, -1] & np.uint32((1 << pad) - 1))):
                                            t_errors.append(f"tensor {name!r}: non-zero pad bits in packedrow tail piece (SPEC §5.6)")
                                        del arr_u4
        checked = False
        if thash is not None and want_tsha is not None:
            checked = True
            got_sha = thash.hexdigest()
            if got_sha != want_tsha:
                t_errors.append(
                    f"tensor {name!r}: payload SHA-256 mismatch "
                    f"(computed {got_sha[:16]} != header {str(want_tsha)[:16]})"
                )
        return name, t_errors, t_scales, has_nan_inf, has_zero, checked

    def _verify_mmap_file(
        target_p: Path,
        target_size: int,
        hdr_prefix_end: int,
        jobs_in: list,
        gaps_in: list,
        *,
        need_whole_sha: bool = True,
        pool_workers: int = n_workers,
    ) -> tuple[str, list, list[str]]:
        jobs_io = sorted(jobs_in, key=lambda jb: (jb[2][0][1] if jb[2] else 0, jb[0]))
        gaps_io = sorted(gaps_in, key=lambda g: g[0])
        win_bytes = 128 << 20  # 128 MiB lockstep window
        page_sz = mmap.PAGESIZE
        out_res = []
        gap_errors: list[str] = []
        with open(target_p, "rb") as f_v:
            with mmap.mmap(f_v.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                if hasattr(mm, "madvise") and hasattr(mmap, "MADV_SEQUENTIAL"):
                    try:
                        mm.madvise(mmap.MADV_SEQUENTIAL)
                    except OSError:
                        pass
                whole_h = hashlib.sha256() if need_whole_sha else None
                with memoryview(mm) as mv:
                    hdr_end = min(target_size, hdr_prefix_end)
                    if whole_h is not None:
                        for p0 in range(0, hdr_end, 1 << 24):
                            with mv[p0 : min(hdr_end, p0 + (1 << 24))] as sl:
                                whole_h.update(sl)
                    gap_idx = 0
                    job_idx = 0
                    n_jobs = len(jobs_io)
                    eff_pw = max(1, int(pool_workers))
                    pool = ThreadPoolExecutor(max_workers=eff_pw, thread_name_prefix="fitq-verify") if eff_pw > 1 else None
                    try:
                        win_pos = hdr_end
                        while win_pos < target_size or job_idx < n_jobs:
                            batch = []
                            batch_end = min(target_size, win_pos + win_bytes)
                            while job_idx < n_jobs:
                                jb = jobs_io[job_idx]
                                jb_start = jb[2][0][1] if jb[2] else win_pos
                                jb_end = max((s + nb for _, s, nb, _ in jb[2]), default=jb_start)
                                if batch and jb_start >= batch_end:
                                    break
                                batch.append(jb)
                                if jb_end > batch_end:
                                    batch_end = min(target_size, jb_end)
                                job_idx += 1
                            if not batch and win_pos < target_size:
                                batch_end = min(target_size, win_pos + win_bytes)
                            while gap_idx < len(gaps_io) and gaps_io[gap_idx][0] < batch_end:
                                gs, ge, glbl = gaps_io[gap_idx]
                                if any(mv[gs:ge]):
                                    gap_errors.append(f"non-zero padding gap before {glbl} [{gs}, {ge}) (SPEC §4.3)")
                                gap_idx += 1
                            if pool is not None:
                                futs = [pool.submit(_check_one_tensor, jb, mm) for jb in batch]
                                if whole_h is not None:
                                    for p0 in range(win_pos, batch_end, 1 << 24):
                                        with mv[p0 : min(batch_end, p0 + (1 << 24))] as sl:
                                            whole_h.update(sl)
                                for fut in futs:
                                    out_res.append(fut.result())
                            else:
                                if whole_h is not None:
                                    for p0 in range(win_pos, batch_end, 1 << 24):
                                        with mv[p0 : min(batch_end, p0 + (1 << 24))] as sl:
                                            whole_h.update(sl)
                                for jb in batch:
                                    out_res.append(_check_one_tensor(jb, mm))
                            if hasattr(mm, "madvise") and hasattr(mmap, "MADV_DONTNEED") and target_size > (256 << 20):
                                adv_start = (win_pos // page_sz) * page_sz
                                adv_len = ((batch_end - adv_start) // page_sz) * page_sz
                                if adv_len > 0:
                                    try:
                                        mm.madvise(mmap.MADV_DONTNEED, adv_start, adv_len)
                                    except OSError:
                                        pass
                            win_pos = batch_end
                    finally:
                        if pool is not None:
                            pool.shutdown(wait=True)
                return (whole_h.hexdigest() if whole_h is not None else ""), out_res, gap_errors

    file_sha: str
    results = []
    if is_sharded:
        file_sha = _file_sha256(fitq_path)
        active_shards = [
            (si, shard_paths[si], shard_sizes_actual[si], shard_data_offsets[si] if is_v2 else 0)
            for si in range(len(shards_meta))
            if shard_paths[si].is_file() and shard_sizes_actual[si] > 0
        ]
        want_shard_sha = is_v2 and check_payloads
        if len(active_shards) > 1 and n_workers > 1:
            shard_workers = min(n_workers, len(active_shards))
            inner_workers = max(1, n_workers // shard_workers)
            with ThreadPoolExecutor(max_workers=shard_workers, thread_name_prefix="fitq-verify-shard") as spool:
                sfuts = [
                    (
                        si,
                        spool.submit(
                            _verify_mmap_file,
                            sp, sz_s, doff_s,
                            tensor_jobs_by_shard.get(si, []),
                            gap_spans_by_shard.get(si, []),
                            need_whole_sha=want_shard_sha,
                            pool_workers=inner_workers,
                        ),
                    )
                    for si, sp, sz_s, doff_s in active_shards
                ]
                for si, sfut in sfuts:
                    got_ssha, s_res, s_gaps = sfut.result()
                    if want_shard_sha and got_ssha != shards_meta[si].get("sha256"):
                        errors.append(
                            f"shard {shards_meta[si]['file']!r}: whole-shard SHA-256 mismatch "
                            f"(computed {got_ssha[:16]} != manifest {str(shards_meta[si].get('sha256'))[:16]})"
                        )
                    errors.extend(s_gaps)
                    results.extend(s_res)
        else:
            for si, sp, sz_s, doff_s in active_shards:
                got_ssha, s_res, s_gaps = _verify_mmap_file(
                    sp, sz_s, doff_s,
                    tensor_jobs_by_shard.get(si, []),
                    gap_spans_by_shard.get(si, []),
                    need_whole_sha=want_shard_sha,
                    pool_workers=n_workers,
                )
                if want_shard_sha and got_ssha != shards_meta[si].get("sha256"):
                    errors.append(
                        f"shard {shards_meta[si]['file']!r}: whole-shard SHA-256 mismatch "
                        f"(computed {got_ssha[:16]} != manifest {str(shards_meta[si].get('sha256'))[:16]})"
                    )
                errors.extend(s_gaps)
                results.extend(s_res)
    elif file_size > 0:
        file_sha, results, single_gaps = _verify_mmap_file(
            fitq_path, file_size, data_base, tensor_jobs_by_shard.get(-1, []), gap_spans_by_shard.get(-1, []),
            need_whole_sha=True, pool_workers=n_workers,
        )
        errors.extend(single_gaps)
    else:
        file_sha = _file_sha256(fitq_path)

    if results:
        results.sort(key=lambda r: r[0])
        for name, t_errors, t_scales, has_nan_inf, has_zero, checked in results:
            errors.extend(t_errors)
            scales_checked += t_scales
            if has_nan_inf:
                nan_inf_scales.append(name)
            if has_zero:
                zero_scales.append(name)
            if checked:
                payloads_checked += 1

    if nan_inf_scales:
        sample = ", ".join(nan_inf_scales[:5])
        errors.append(f"non-finite (NaN/Inf) row scales in {len(nan_inf_scales)} tensor(s): {sample}")
    if zero_scales:
        sample = ", ".join(zero_scales[:5])
        errors.append(f"zero (0.0) row scales in {len(zero_scales)} tensor(s): {sample}")

    # 3. Drafter target metadata check (SPEC §4.2.4) & model folder completeness (checked BEFORE writing sidecar!)
    is_drafter = bool(meta.get("drafter"))
    if is_drafter:
        dmeta = meta.get("drafter")
        dtgt = dmeta.get("target") if isinstance(dmeta, dict) else None
        if not isinstance(dtgt, dict):
            errors.append("meta.drafter.target: missing or not an object (SPEC §4.2.4)")
        else:
            mtype = dtgt.get("model_type")
            csha = dtgt.get("config_sha256")
            if not isinstance(mtype, str) or not mtype:
                errors.append("meta.drafter.target.model_type: missing or empty (required by SPEC §4.2.4)")
            if not isinstance(csha, str) or not hx._HEX64_RE.match(csha):
                errors.append(
                    "meta.drafter.target.config_sha256: missing or not 64 lowercase hex digits (required by SPEC §4.2.4)"
                )
            if "weights_sha256" in dtgt:
                wsha = dtgt["weights_sha256"]
                if not isinstance(wsha, str) or not hx._HEX64_RE.match(wsha):
                    errors.append("meta.drafter.target.weights_sha256: not 64 lowercase hex digits (SPEC §4.2.4)")
    folder_checks: dict[str, str] = {}
    cfg_file = folder / "config.json"
    if is_v2 and not is_drafter and cfg_file.is_file():
        try:
            cfg_doc = json.loads(cfg_file.read_text(encoding="utf-8"))
            if not isinstance(cfg_doc, dict):
                errors.append(f"{cfg_file}: root must be a JSON object")
            elif "quantization_config" in cfg_doc:
                qc = cfg_doc["quantization_config"]
                want_qc = hx.quantization_config_dict(snapshot=str(snap), manifest=fitq_path.name)
                if qc != want_qc:
                    errors.append(f"{cfg_file}: quantization_config {qc!r} != expected {want_qc!r}")
        except Exception as e:
            errors.append(f"{cfg_file}: invalid JSON ({e})")
    if require_folder_files and not is_drafter:
        if not cfg_file.is_file():
            errors.append(f"{folder}: missing config.json")
            folder_checks["config.json"] = "missing"
        else:
            try:
                json.loads(cfg_file.read_text(encoding="utf-8"))
                folder_checks["config.json"] = "ok"
            except Exception as e:
                if not is_v2:
                    errors.append(f"{cfg_file}: invalid JSON ({e})")
                folder_checks["config.json"] = "invalid"

        tok_present = [f for f in TOKENIZER_CANDIDATES if (folder / f).is_file()]
        if not tok_present:
            errors.append(f"{folder}: missing tokenizer files (expected at least one of {', '.join(TOKENIZER_CANDIDATES)})")
            folder_checks["tokenizer"] = "missing"
        else:
            folder_checks["tokenizer"] = f"ok ({', '.join(tok_present)})"

    # Always validate meta.source_files schema (SPEC §4.2.5); verify sibling file hashes in folder mode (including drafters)
    if "source_files" in meta:
        check_folder = folder if require_folder_files else None
        try:
            hx.check_source_files(meta, str(fitq_path), check_folder)
            if check_folder is not None and isinstance(meta.get("source_files"), dict) and meta["source_files"]:
                folder_checks["source_files"] = f"verified ({len(meta['source_files'])} files)"
        except hx.HxFormatError as e:
            errors.append(str(e))
            folder_checks["source_files"] = "mismatch"

    # 4. Whole-file SHA-256 sidecar check / write (file_sha already computed in parallel over mmap; written only if 0 errors!)
    sidecar_path = fitq_path.with_name(fitq_path.name + ".sha256")
    sidecar_status = "absent"
    if sidecar_path.is_file():
        try:
            want_sha, sidecar_name = _parse_sha256_sidecar(sidecar_path)
            if want_sha != file_sha:
                errors.append(
                    f"{sidecar_path.name} mismatch: file {file_sha[:16]} != sidecar {want_sha[:16]}"
                )
                sidecar_status = "mismatch"
            elif sidecar_name is not None and sidecar_name != fitq_path.name:
                # Digest matches but the sidecar names another file (e.g. a renamed/branded
                # copy kept the original sidecar): warn instead of passing silently —
                # sha256sum -c would fail on the filename even though the bytes match.
                warnings.append(
                    f"{sidecar_path.name}: digest matches but the sidecar names {sidecar_name!r}, "
                    f"not {fitq_path.name!r} (sha256sum -c would fail); re-run with --write-sha256 to refresh it"
                )
                sidecar_status = "verified (stale name)"
                if write_sha256 and not errors:
                    atomic_write_text(sidecar_path, f"{file_sha}  {fitq_path.name}\n")
                    sidecar_status = "rewritten"
            else:
                sidecar_status = "verified"
        except VerifyError as e:
            errors.append(str(e))
            sidecar_status = "invalid"
    elif write_sha256 and not errors:
        atomic_write_text(sidecar_path, f"{file_sha}  {fitq_path.name}\n")
        sidecar_status = "written"

    try:
        a8_blk = a8_block_size_for(snap, meta=meta)
    except ValueError as exc:
        errors.append(str(exc))
        a8_blk = None
    native_tp = native_tp_compatibility(
        col_sharded, row_sharded=row_sharded, fused_gate_up=fused_gate_up, a8_block_size=a8_blk,
    )

    # Compute on-disk GB vs text-only GPU VRAM GiB summary
    vision_b = float(role_bytes.get("vision", 0))
    table_b = float(role_bytes.get("table", 0))
    mtp_b = float(sum(role_bytes.get(r, 0) for r in ("mtp", "mtp_experts", "mtp_fc")))
    text_vram_b = max(0.0, float(sum(role_bytes.values())) - vision_b - table_b - mtp_b)

    total_disk_bytes = file_size + sum(shard_sizes_actual)
    receipt = {
        "ok": len(errors) == 0,
        "path": str(fitq_path),
        "folder": str(folder),
        "version": hdr_ver,
        "snapshot": snap,
        "tile_order": (str(hdr.get("tile_order")) if is_v2 else "row_major"),
        "is_drafter": is_drafter,
        "file_bytes": file_size,
        "total_bytes": total_disk_bytes,
        "shards": len(shards_meta),
        "disk_gb": round(total_disk_bytes / float(mem.GB), 4),
        "text_gpu_vram_gib": round(text_vram_b / float(mem.GIB), 4),
        "file_sha256": file_sha,
        "weights_sha256": comp_wsha,
        "sha256_sidecar": sidecar_status,
        "tensors_total": len(tensors),
        "payloads_verified": payloads_checked,
        "scales_verified": scales_checked,
        "kinds": dict(sorted(kind_counts.items())),
        "codes": dict(sorted(code_counts.items())),
        "native_tp": native_tp,
        "folder_checks": folder_checks,
        "warnings": warnings,
        "errors": errors,
    }
    if errors:
        raise VerifyError("FITQ verification failed:\n  - " + "\n  - ".join(errors))
    return receipt


def format_receipt(r: dict) -> str:
    """Format a human-readable verification receipt."""
    tp_str = ", ".join(f"TP={n}" for n in r["native_tp"])
    codes_str = ", ".join(f"{k}:{v}" for k, v in r["codes"].items()) or "none"
    kinds_str = ", ".join(f"{k}:{v}" for k, v in r["kinds"].items())
    weights_label = "Drafter GPU weights:" if r["is_drafter"] else "Text GPU weights:"
    tot_b = int(r.get("total_bytes", r["file_bytes"]))
    n_sh = int(r.get("shards", 0))
    shard_note = f", {n_sh} shards" if n_sh else ""
    scale_label = "FP32/FP16 scales finite" if int(r.get("version", 1)) >= 2 else "FP16 scales finite"
    lines = [
        "FITQ Verification Receipt — PASS",
        f"  File:              {r['path']}",
        f"  Format:            FITQ {r['snapshot']} (v{r.get('version', 1)}{shard_note})" + (" (drafter)" if r["is_drafter"] else ""),
        f"  On-disk size:      {r['disk_gb']:.3f} GB ({tot_b:,} B)",
        f"  {weights_label:18s} {r['text_gpu_vram_gib']:.3f} GiB",
        f"  SHA-256:           {r['file_sha256']} ({r['sha256_sidecar']})",
        f"  Weights SHA-256:   {r['weights_sha256']}",
        f"  Tensors checked:   {r['tensors_total']:,} ({r['payloads_verified']:,} payload hashes, {r['scales_verified']:,} {scale_label})",
        f"  Storage kinds:     {kinds_str}",
        f"  Trellis codes:     {codes_str}",
        f"  Native TP compat:  {tp_str}",
    ]
    if r["folder_checks"]:
        fc = ", ".join(f"{k}={v}" for k, v in sorted(r["folder_checks"].items()))
        lines.append(f"  Folder files:      {fc}")
    for w in r.get("warnings") or ():
        lines.append(f"  WARNING:           {w}")
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fitq verify", description=__doc__.split("\n")[0])
    ap.add_argument("target", help="FITQ 2.0 model folder (containing fitq_manifest.json)")
    ap.add_argument(
        "--write-sha256",
        action="store_true",
        help="Write the .sha256 sidecar if absent, or refresh one whose embedded filename is stale (digest must match), when verification passes",
    )
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print verification receipt as JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        rec = verify_target(a.target, write_sha256=a.write_sha256)
    except (VerifyError, OSError) as e:
        if a.as_json:
            print(json.dumps({"ok": False, "error": str(e)}, indent=2))
        else:
            print(f"fitq verify: FAIL\n{e}", file=sys.stderr)
        return 1
    if a.as_json:
        print(json.dumps(rec, indent=2))
    else:
        print(format_receipt(rec))
    return 0


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main

    run_stage_main(main)   # ensure a failed stage exits even if a worker thread is blocked
